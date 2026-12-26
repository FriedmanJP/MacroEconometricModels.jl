# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Unified solver bridge, steady-state & calibration engine, Implicit Function
Theorem parameter sensitivities, shock covariance propagation, unified
`@constraints` routing, direct Bellman VFI lowering, and automatic LQG Rational
Inattention extraction for [`Economy`](@ref) (`DSL-02`, #998).
"""

# =============================================================================
# Compiled Economy Helper & Scalar Expression Evaluator (Zero eval)
# =============================================================================

function _ensure_compiled(econ::Economy)::CompiledEconomy{TapeKernel}
    return econ.compiled === nothing ? compile(econ) : econ.compiled
end

function _eval_param_symexpr(se::SymExpr, ce::CompiledEconomy, θ_full::AbstractVector{Float64})::Float64
    se.kind === :const && return Float64(se.val)
    if (se.kind === :param || se.kind === :ident) && haskey(ce.param_index, se.val::Symbol)
        return @inbounds Float64(θ_full[ce.param_index[se.val::Symbol]])
    end
    cache = ce.ss_plan_cache
    k = lock(cache.lock) do
        get!(cache.param_tapes, se) do
            se_p = _ident_to_param_symexpr(se, ce.param_index)
            compile_tape(SymExpr[se_p], Dict{Symbol,Int}(), Dict{Symbol,Int}(), ce.param_index;
                         n_endog=0, n_exog=0, n_params=length(ce.param_index))
        end
    end
    F = Vector{Float64}(undef, 1)
    residual!(F, k, _EMPTY_FLOAT64_VEC, _EMPTY_FLOAT64_VEC, _EMPTY_FLOAT64_VEC, _EMPTY_FLOAT64_VEC, θ_full)
    return @inbounds F[1]
end

# =============================================================================
# Shock Covariance Σ_ε & Cholesky Factor L_ε
# =============================================================================

"""
    shock_covariance(econ::Economy; θ_free=nothing) -> NamedTuple{(:Sigma, :L), Tuple{Matrix{Float64}, Matrix{Float64}}}

Evaluate the structural shock covariance matrix ``\\Sigma_\\varepsilon(\\theta)``
and its lower-triangular (or symmetric positive-semidefinite) square-root factor
``L_\\varepsilon`` satisfying ``L_\\varepsilon L_\\varepsilon' = \\Sigma_\\varepsilon``
from `@shocks` standard deviations and `corr(ε1, ε2)` declarations.

# Arguments
- `econ::Economy`: structural economy whose compiled shock declarations are evaluated.

# Keyword Arguments
- `θ_free::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional vector of free parameter values overriding baseline values when evaluating parameter-linked shock standard deviations or correlations.

# Returns
- `NamedTuple{(:Sigma, :L)}`: shock covariance matrix `Sigma` and square-root factor `L` (`0 × 0` matrices when the economy has no shocks).

# Throws
- `ArgumentError`: if any shock standard deviation is negative, any correlation lies outside `[-1, 1]`, or `Sigma` is not positive semidefinite.

# See Also
[`ShockDecl`](@ref), [`linearize`](@ref), [`Economy`](@ref)
"""
function shock_covariance(
    econ::Economy;
    θ_free::Union{Nothing,AbstractVector{<:Real}}=nothing,
)
    ce = _ensure_compiled(econ)
    n_e = length(ce.exog)
    n_e == 0 && return (zeros(Float64, 0, 0), zeros(Float64, 0, 0))

    θ_in = θ_free === nothing ? ce.param_values[1:length(ce.partition.free_params)] : Float64.(θ_free)
    θ_full = Float64.(_build_full_params(ce, θ_in))

    shocks = ce.lowered_ir.blocks[1].shocks
    stds = Vector{Float64}(undef, n_e)
    for i in 1:n_e
        sh = shocks[i]
        stds[i] = sh.std_param === nothing ? sh.std : θ_full[ce.param_index[sh.std_param]]
        stds[i] >= 0.0 || throw(ArgumentError(
            "shock_covariance: standard deviation for shock `:$(sh.name)` must be non-negative, got $(stds[i])."))
    end

    Sigma = Matrix{Float64}(Diagonal(stds .^ 2))
    for (s1, s2, val) in ce.lowered_ir.shock_correlations
        i1 = ce.exog_index[s1]
        i2 = ce.exog_index[s2]
        rho = val isa SymExpr ? _eval_param_symexpr(val, ce, θ_full) : Float64(val)
        abs(rho) <= 1.0 + 1e-12 || throw(ArgumentError(
            "shock_covariance: correlation ($s1, $s2) = $rho must lie in [-1, 1]."))
        rho = clamp(rho, -1.0, 1.0)
        cov12 = rho * stds[i1] * stds[i2]
        Sigma[i1, i2] = cov12
        Sigma[i2, i1] = cov12
    end

    # Cholesky when strictly PD; symmetric eigen square root when any shock has std == 0
    L = Matrix{Float64}(undef, n_e, n_e)
    if all(>(0.0), stds)
        F_chol = cholesky(Symmetric(Sigma); check=false)
        if issuccess(F_chol)
            L .= Matrix(F_chol.L)
            return (Sigma=Sigma, L=L)
        end
    end
    eig = eigen(Symmetric(Sigma))
    min_ev = minimum(eig.values)
    min_ev >= -1e-10 || throw(ArgumentError(
        "shock_covariance: shock covariance matrix is not positive semidefinite (min eigenvalue = $min_ev)."))
    sv = sqrt.(max.(eig.values, 0.0))
    L .= eig.vectors * Diagonal(sv) * eig.vectors'
    return (Sigma=Sigma, L=L)
end

# =============================================================================
# EconomySteadyState & steady_state(::Economy)
# =============================================================================

"""
    EconomySteadyState{T<:AbstractFloat} <: AbstractSteadyState

Deterministic steady-state equilibrium of an [`Economy`](@ref), carrying both
the full solver-scale steady state `values` (including compiler auxiliaries and
log-transformed coordinates) and user-level `original` variable values alongside
any `@calibrate`-solved free parameter values `params`.

# Fields
- `values::Vector{T}`: full solver-scale steady-state vector aligned with `CompiledEconomy.endog`.
- `original::Vector{T}`: natural-level steady-state values for user-declared non-auxiliary variables (`CompiledEconomy.original_endog`).
- `params::Vector{T}`: free parameter vector at steady state (including any `@calibrate`-solved parameters).
- `residual_norm::T`: sup-norm of the steady-state residual system at convergence.
- `converged::Bool`: `true` if the steady-state solver converged within tolerance.
- `economy::Economy`: reference to the parent [`Economy`](@ref).

# See Also
[`steady_state`](@ref), [`steady_state_sensitivity`](@ref), [`MultiBlockSteadyState`](@ref)
"""
struct EconomySteadyState{T<:AbstractFloat} <: AbstractSteadyState
    values::Vector{T}
    original::Vector{T}
    params::Vector{T}
    residual_norm::T
    converged::Bool
    economy::Economy
end

function Base.show(io::IO, ss::EconomySteadyState)
    ce = _ensure_compiled(ss.economy)
    print(io, "EconomySteadyState(:", ss.economy.name, ", n_vars=", length(ce.original_endog),
          ", residual_norm=", Printf.@sprintf("%.2e", ss.residual_norm),
          ", converged=", ss.converged, ")")
end

function _extract_original_levels(ce::CompiledEconomy, y_full::AbstractVector{T}) where {T<:AbstractFloat}
    ny = length(ce.is_auxiliary)
    length(y_full) >= ny || throw(DimensionMismatch(
        "_extract_original_levels: y_full length $(length(y_full)) < n_endog $ny."))
    n_orig = length(ce.original_endog)
    out = Vector{T}(undef, n_orig)
    k = 0
    @inbounds for i in 1:ny
        if !ce.is_auxiliary[i]
            k += 1
            out[k] = ce.scale[k] === :log ? exp(y_full[i]) : y_full[i]
        end
    end
    return out
end

function _extract_original_levels(
    plan::CompiledSSPlan,
    ce::CompiledEconomy,
    y_full::Vector{Float64},
)
    plan.all_level_no_aux && return copy(y_full)
    orig_idx = plan.orig_indices
    n_orig = length(orig_idx)
    out = Vector{Float64}(undef, n_orig)
    @inbounds for k in 1:n_orig
        idx = orig_idx[k]
        out[k] = ce.scale[k] === :log ? exp(y_full[idx]) : y_full[idx]
    end
    return out
end

function _default_ss_guess(ce::CompiledEconomy)
    vars = ce.lowered_ir.blocks[1].variables
    ny = length(vars)
    x0 = Vector{Float64}(undef, ny)
    @inbounds for i in 1:ny
        v = vars[i]
        if !isnan(v.init)
            x0[i] = v.scale === :log ? log(max(v.init, 1e-8)) : v.init
        elseif v.scale === :log
            x0[i] = 0.0
        elseif v.bounds[1] >= 0.0 && isfinite(v.bounds[1])
            x0[i] = v.bounds[1] + 1.0
        else
            x0[i] = 1.0
        end
    end
    return x0
end

function _constraints_to_dsge(
    ce::CompiledEconomy,
    θ_full::Vector{Float64};
    include_complementarity_as_bound::Bool=true,
)
    cons_ir = ce.lowered_ir.blocks[1].constraints
    out = DSGEConstraint[]
    ny = length(ce.endog)
    ne = length(ce.exog)
    np = length(θ_full)
    for c in cons_ir
        if c.kind === :complementarity && !include_complementarity_as_bound
            continue
        end
        if c.kind === :box || (c.kind === :complementarity &&
                               c.lhs.kind === :var && (c.lhs.val::Tuple{Symbol,Int})[2] == 0 &&
                               !_has_var_ref(c.rhs))
            vname = (c.lhs.val::Tuple{Symbol,Int})[1]
            # Handle log-scaled box bound: if c.lhs was transformed to exp(v[t]), check below
            bval = _eval_param_symexpr(c.rhs, ce, θ_full)
            teq = c.target_eq
            if c.op === :>=
                push!(out, variable_bound(vname; lower=bval, target_eq=teq))
            elseif c.op === :<=
                push!(out, variable_bound(vname; upper=bval, target_eq=teq))
            end
        elseif c.lhs.kind === :call && c.lhs.val === :exp && length(c.lhs.args) == 1 &&
               c.lhs.args[1].kind === :var && (c.lhs.args[1].val::Tuple{Symbol,Int})[2] == 0 &&
               !_has_var_ref(c.rhs) && (c.kind === :box || c.kind === :complementarity)
            # Log-scaled variable box bound: exp(v[t]) >= b  <=>  v[t] >= log(b)
            vname = (c.lhs.args[1].val::Tuple{Symbol,Int})[1]
            bval = _eval_param_symexpr(c.rhs, ce, θ_full)
            teq = c.target_eq
            if bval > 0.0
                lb = log(bval)
                if c.op === :>=
                    push!(out, variable_bound(vname; lower=lb, target_eq=teq))
                elseif c.op === :<=
                    push!(out, variable_bound(vname; upper=lb, target_eq=teq))
                end
            end
        else
            # Nonlinear inequality normalized as g(y, y_lag, y_lead, ε, θ) <= 0
            g_expr = c.op === :<= ? sym_call(:-, c.lhs, c.rhs) : sym_call(:-, c.rhs, c.lhs)
            k_c = compile_tape(SymExpr[g_expr], ce.endog_index, ce.exog_index, ce.param_index;
                               n_endog=ny, n_exog=ne, n_params=np)
            θ_const = copy(θ_full)
            fn_c = (y_t, y_lag, y_lead, ε, _θ) -> residual(k_c, y_t, y_lag, y_lead, ε, θ_const)[1]
            push!(out, nonlinear_constraint(fn_c; label=String(c.label)))
        end
    end
    return out
end

function _eval_ss_override(ce::CompiledEconomy, θ_full::Vector{Float64})
    k_ss = ce.ss_override_kernel
    k_ss === nothing && return nothing
    ny = length(ce.endog)
    vars = ce.lowered_ir.blocks[1].variables
    y_nat = Float64[isnan(vars[i].init) ? 0.0 : vars[i].init for i in 1:ny]
    empty_e = Float64[]
    regs = Vector{Float64}(undef, k_ss.n_regs)
    ops = k_ss.ops
    consts = k_ss.consts
    t_idx = ce.ss_override_var_indices
    @inbounds for op in ops
        if op.op == OP_STORE_OUT
            y_nat[t_idx[op.arg1]] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, y_nat, y_nat, y_nat, empty_e, θ_full)
        end
    end
    # Apply log transform to :log-scaled original variables
    y_sol = copy(y_nat)
    orig_idx = Int[i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i]]
    for (k, idx) in enumerate(orig_idx)
        if ce.scale[k] === :log
            y_sol[idx] > 0.0 || throw(DSGESolveError(
                "steady_state: analytical @steady_state for log-scaled variable `:$(ce.endog[idx])` must be positive, got $(y_sol[idx])."))
            y_sol[idx] = log(y_sol[idx])
        end
    end
    return y_sol
end

function _economy_has_agents(econ::Economy)::Bool
    return any(b -> b isa AbstractAgentBlock, econ.blocks)
end

function _economy_is_multi_block_dag(econ::Economy)::Bool
    isempty(econ.blocks) && return false
    _economy_has_agents(econ) && return true
    any(b -> !(b isa EquationBlock), econ.blocks) && return true
    if length(econ.blocks) > 1 && any(b -> !isempty(block_ports(b).inputs) || !isempty(block_ports(b).outputs), econ.blocks)
        return true
    end
    return false
end

function _is_linear_economy(econ::Economy)::Bool
    for (k, v) in econ.ir.metadata
        k === :linear && return v === true
    end
    return false
end

function _is_linear_ir(ir::EconomyIR)::Bool
    for (k, v) in ir.metadata
        k === :linear && return v === true
    end
    return false
end

# =============================================================================
# Block-Triangular (Dulmage-Mendelsohn / Tarjan SCC) Steady-State Engine (#1051)
# =============================================================================

"""
    _ss_sparse_jacobian(ce, y, ε0, θ_full; S=ce.sparsity.S_ss) -> Union{Nothing,SparseMatrixCSC{Float64,Int}}

Compute the steady-state Jacobian `∂F(y, y, y, 0, θ)/∂y` as a sparse matrix using
distance-2 column coloring of `S` (default `ce.sparsity.S_ss`). Returns `nothing` on
domain errors or non-finite entries.
"""
function _ss_sparse_jacobian(
    ce::CompiledEconomy,
    y::AbstractVector{Float64},
    ε0::AbstractVector{Float64},
    θ_full::AbstractVector{Float64};
    S::BitMatrix=ce.sparsity.S_ss,
)
    n = length(ce.endog)
    colors, n_colors = _greedy_column_coloring(S)
    n_colors == 0 && return spzeros(Float64, n, n)
    kernel = ce.kernel
    J_comp = try
        ForwardDiff.jacobian(zeros(Float64, n_colors)) do t
            D = eltype(t)
            yv = Vector{D}(undef, n)
            @inbounds for j in 1:n
                c = colors[j]
                yv[j] = c == 0 ? D(y[j]) : y[j] + t[c]
            end
            residual(kernel, yv, yv, yv, ε0, θ_full)
        end
    catch e
        (e isa DomainError || e isa InexactError || e isa MethodError) && return nothing
        rethrow(e)
    end
    all(isfinite, J_comp) || return nothing

    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    @inbounds for j in 1:n
        c = colors[j]
        c == 0 && continue
        for i in 1:n
            if S[i, j]
                v = Float64(J_comp[i, c])
                if !iszero(v)
                    push!(I_idx, i)
                    push!(J_idx, j)
                    push!(V_val, v)
                end
            end
        end
    end
    return sparse(I_idx, J_idx, V_val, n, n)
end

"""
    _ss_sparse_newton_step(ce, x0, ε0, θ_full, tol; max_steps=1) -> Union{Nothing,Tuple{Vector{Float64},Float64}}

Attempt up to `max_steps` sparse-LU Newton steps on the full steady-state system.
For linear/affine models declared without `linear=true`, a single step solves an
`n = 400+` model to machine precision in milliseconds (#1051).
"""
function _ss_sparse_newton_step(
    ce::CompiledEconomy,
    x0::AbstractVector{Float64},
    ε0::AbstractVector{Float64},
    θ_full::AbstractVector{Float64},
    tol::Float64;
    max_steps::Int=3,
)
    y = copy(x0)
    F = try
        residual(ce.kernel, y, y, y, ε0, θ_full)
    catch e
        (e isa DomainError || e isa InexactError) && return nothing
        rethrow(e)
    end
    all(isfinite, F) || return nothing
    rnorm = isempty(F) ? 0.0 : maximum(abs, F)
    rnorm <= tol && return (y, rnorm)

    for step in 1:max_steps
        J_sp = _ss_sparse_jacobian(ce, y, ε0, θ_full)
        J_sp === nothing && return nothing
        FJ = lu(J_sp; check=false)
        issuccess(FJ) || return nothing
        dy = try
            FJ \ F
        catch
            return nothing
        end
        all(isfinite, dy) || return nothing
        y_new = y .- dy
        F_new = try
            residual(ce.kernel, y_new, y_new, y_new, ε0, θ_full)
        catch e
            (e isa DomainError || e isa InexactError) && return nothing
            rethrow(e)
        end
        all(isfinite, F_new) || return nothing
        rnorm_new = maximum(abs, F_new)
        rnorm_new <= tol && return (y_new, rnorm_new)
        # Only continue sparse Newton if it is contracting rapidly (affine / near-linear basin)
        if rnorm_new > 0.1 * rnorm
            return nothing
        end
        y = y_new
        F = F_new
        rnorm = rnorm_new
    end
    return nothing
end

"""
    _ss_effective_incidence(ce, ε0, θ_full) -> BitMatrix

Prune structural edges in `ce.sparsity.S_ss` that identically cancel in steady state
(e.g. `C[t+1] / C[t] == 1` or `(I[t]/I[t-1] - 1)^2 == 0`) by evaluating the colored
steady-state Jacobian at two generic strictly-positive probe points (#1051).
"""
function _ss_effective_incidence(
    ce::CompiledEconomy,
    ε0::AbstractVector{Float64},
    θ_full::AbstractVector{Float64},
)::BitMatrix
    S_ss = ce.sparsity.S_ss
    n = length(ce.endog)
    n <= 1 && return copy(S_ss)
    vars = ce.lowered_ir.blocks[1].variables

    # Probe points safely inside (0.25, 0.75) for level vars (avoids domain errors in both
    # x^α and (1 - L)^(-η)) and exp ∈ (0.45, 0.70) for :log-scaled vars.
    function _make_probes(hi::Bool)
        y1 = Vector{Float64}(undef, n)
        y2 = Vector{Float64}(undef, n)
        @inbounds for j in 1:n
            v = vars[j]
            if v.scale === :log
                y1[j] = hi ? (0.23 + 0.09 * abs(sin(1.3 * j))) : (-0.71 + 0.09 * sin(1.3 * j))
                y2[j] = hi ? (0.51 + 0.11 * abs(cos(1.7 * j))) : (-0.43 + 0.07 * cos(1.7 * j))
            else
                lb, ub = v.bounds
                if isfinite(lb) && isfinite(ub) && ub > lb
                    y1[j] = lb + (0.31 + 0.07 * abs(sin(1.3 * j))) * (ub - lb)
                    y2[j] = lb + (0.59 + 0.07 * abs(cos(1.7 * j))) * (ub - lb)
                elseif isfinite(lb) && lb > 0.0
                    y1[j] = lb + 0.31 + 0.07 * abs(sin(1.3 * j))
                    y2[j] = lb + 0.67 + 0.09 * abs(cos(1.7 * j))
                elseif hi
                    y1[j] = 1.27 + 0.13 * abs(sin(1.3 * j))
                    y2[j] = 1.83 + 0.17 * abs(cos(1.7 * j))
                else
                    y1[j] = 0.31 + 0.07 * abs(sin(1.3 * j))
                    y2[j] = 0.53 + 0.09 * abs(cos(1.7 * j))
                end
            end
        end
        return (y1, y2)
    end

    J1 = nothing
    J2 = nothing
    for hi in (false, true)
        p1, p2 = _make_probes(hi)
        t1 = _ss_sparse_jacobian(ce, p1, ε0, θ_full; S=S_ss)
        t2 = _ss_sparse_jacobian(ce, p2, ε0, θ_full; S=S_ss)
        if t1 !== nothing && t2 !== nothing
            J1 = t1
            J2 = t2
            break
        end
    end
    (J1 === nothing || J2 === nothing) && return copy(S_ss)

    S_eff = falses(n, n)
    # Row-scale relative cutoff so genuine tiny entries aren't dropped while exact cancellations are
    row_max = zeros(Float64, n)
    for J in (J1, J2)
        rows = rowvals(J)
        vals = nonzeros(J)
        for col in 1:n
            for idx in nzrange(J, col)
                r = rows[idx]
                av = abs(vals[idx])
                av > row_max[r] && (row_max[r] = av)
            end
        end
    end
    for J in (J1, J2)
        rows = rowvals(J)
        vals = nonzeros(J)
        for col in 1:n
            for idx in nzrange(J, col)
                r = rows[idx]
                cutoff = 1e-13 * max(1.0, row_max[r])
                if S_ss[r, col] && abs(vals[idx]) > cutoff
                    S_eff[r, col] = true
                end
            end
        end
    end
    # Preserve any row that had zero nonzero Jacobian entries at both probes (e.g. quadratic at vertex)
    @inbounds for i in 1:n
        if !any(view(S_eff, i, :))
            for j in 1:n
                S_eff[i, j] = S_ss[i, j]
            end
        end
    end
    return S_eff
end

"""
    _dm_scc_pairs(S::BitMatrix) -> Vector{Tuple{Vector{Int}, Vector{Int}}}

Compute paired `(v_blk, e_blk)` Dulmage-Mendelsohn / Tarjan SCC blocks in exact reverse
topological (bottom-up solve) order from square incidence matrix `S` (`n × n`).
Falls back to a single monolithic `(1:n, 1:n)` block if `S` has no perfect matching.
"""
function _dm_scc_pairs(S::BitMatrix)::Vector{Tuple{Vector{Int}, Vector{Int}}}
    n_eq, n_var = size(S)
    n_var == 0 && return Tuple{Vector{Int}, Vector{Int}}[]
    n_eq == n_var || return [(collect(1:n_var), collect(1:n_eq))]

    match_var = _bipartite_match(S)
    if any(==(0), match_var)
        return [(collect(1:n_var), collect(1:n_var))]
    end

    deps = [Int[] for _ in 1:n_var]
    @inbounds for v in 1:n_var
        eq = match_var[v]
        for u in 1:n_var
            if u != v && S[eq, u]
                push!(deps[v], u)
            end
        end
    end

    index_counter = Ref(0)
    indices = zeros(Int, n_var)
    lowlink = zeros(Int, n_var)
    on_stack = fill(false, n_var)
    stack = Int[]
    pairs = Tuple{Vector{Int}, Vector{Int}}[]

    function strongconnect(v::Int)
        index_counter[] += 1
        indices[v] = index_counter[]
        lowlink[v] = index_counter[]
        push!(stack, v)
        on_stack[v] = true

        for w in deps[v]
            if indices[w] == 0
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elseif on_stack[w]
                lowlink[v] = min(lowlink[v], indices[w])
            end
        end

        if lowlink[v] == indices[v]
            v_blk = Int[]
            e_blk = Int[]
            while true
                w = pop!(stack)
                on_stack[w] = false
                push!(v_blk, w)
                push!(e_blk, match_var[w])
                w == v && break
            end
            sort!(v_blk)
            sort!(e_blk)
            push!(pairs, (v_blk, e_blk))
        end
    end

    for v in 1:n_var
        if indices[v] == 0
            strongconnect(v)
        end
    end
    return pairs
end

"""Safeguarded scalar solver for a `1 × 1` SCC block (`f(x) = 0`) with linear check,
native Newton, log-space positive Newton, and adaptive bracketed bisection/secant (#1051)."""
function _solve_ss_block_1d(
    k_blk::TapeKernel,
    y_work::Vector{Float64},
    vi::Int,
    x_init::Float64,
    is_log_var::Bool,
    bounds::Tuple{Float64,Float64},
    ε0::Vector{Float64},
    θ_full::Vector{Float64},
    tol::Float64,
)::Tuple{Float64, Bool}
    n = length(y_work)
    F_buf = Vector{Float64}(undef, 1)

    function eval_f(x::Float64)::Float64
        isfinite(x) || return NaN
        y_work[vi] = x
        try
            residual!(F_buf, k_blk, y_work, y_work, y_work, ε0, θ_full)
            return F_buf[1]
        catch e
            (e isa DomainError || e isa InexactError) && return NaN
            rethrow(e)
        end
    end

    function eval_f_df(x::Float64)::Tuple{Float64,Float64}
        isfinite(x) || return (NaN, NaN)
        D = ForwardDiff.Dual{Nothing,Float64,1}
        p1 = ForwardDiff.Partials{1,Float64}((1.0,))
        p0 = ForwardDiff.Partials{1,Float64}((0.0,))
        yd = Vector{D}(undef, n)
        @inbounds for j in 1:n
            yd[j] = j == vi ? D(x, p1) : D(y_work[j], p0)
        end
        try
            res = residual(k_blk, yd, yd, yd, ε0, θ_full)[1]
            return (ForwardDiff.value(res), ForwardDiff.partials(res, 1))
        catch e
            (e isa DomainError || e isa InexactError) && return (NaN, NaN)
            rethrow(e)
        end
    end

    # Check whether variable is domain-positive (negative probe invalid) or (0, 1)-bounded
    pos_only = !is_log_var && ((isfinite(bounds[1]) && bounds[1] >= 0.0) ||
                               (!isfinite(eval_f(-0.5)) && isfinite(eval_f(0.5))))
    unit_only = pos_only && ((isfinite(bounds[2]) && bounds[2] <= 1.0) ||
                             (!isfinite(eval_f(1.5)) && isfinite(eval_f(0.5))))

    # 1. Fast linear / initial check
    starts = Float64[]
    isfinite(x_init) && push!(starts, x_init)
    if unit_only
        append!(starts, (0.33, 0.5, 0.25, 0.7))
    elseif pos_only
        append!(starts, (1.0, 0.5, 2.0, 0.1, 10.0))
    else
        append!(starts, (0.0, 1.0, 0.5, -0.5))
    end

    for x0 in starts
        f0, df0 = eval_f_df(x0)
        if isfinite(f0) && abs(f0) <= tol
            return (x0, true)
        end
        if isfinite(f0) && isfinite(df0) && abs(df0) > 1e-14
            x_lin = x0 - f0 / df0
            if (!pos_only || x_lin > 0.0) && (!unit_only || (0.0 < x_lin < 1.0))
                f_lin = eval_f(x_lin)
                if isfinite(f_lin) && abs(f_lin) <= tol
                    return (x_lin, true)
                end
            end
        end
    end

    # 2. Safeguarded Newton in transformed space (logistic for (0,1), log for (0,∞), native otherwise)
    function _newton_1d(mode::Symbol, u0::Float64)
        u = u0
        to_x(z) = mode === :unit ? (1.0 / (1.0 + exp(-clamp(z, -35.0, 35.0)))) :
                  mode === :log  ? exp(clamp(z, -35.0, 35.0)) : z
        dx_du(z, xv) = mode === :unit ? (xv * (1.0 - xv)) :
                       mode === :log  ? xv : 1.0
        x = to_x(u)
        f, df = eval_f_df(x)
        (isfinite(f) && isfinite(df)) || return (x, false)
        abs(f) <= tol && return (x, true)

        for _ in 1:50
            gprime = df * dx_du(u, x)
            if !(isfinite(gprime) && abs(gprime) > 1e-15)
                return (x, abs(f) <= tol)
            end
            step = clamp(-f / gprime, -8.0, 8.0)
            α = 1.0
            accepted = false
            while α >= 2.0^(-12)
                u_try = u + α * step
                x_try = to_x(u_try)
                f_try = eval_f(x_try)
                if isfinite(f_try) && (abs(f_try) < abs(f) || abs(f_try) <= tol)
                    u = u_try
                    x = x_try
                    f = f_try
                    accepted = true
                    break
                end
                α *= 0.5
            end
            accepted || return (x, abs(f) <= tol)
            abs(f) <= tol && return (x, true)
            _, df = eval_f_df(x)
        end
        return (x, isfinite(f) && abs(f) <= tol)
    end

    if unit_only
        u_starts = (0.0, -0.7, 0.7, -2.0, 2.0)
        for u0 in u_starts
            x_sol, ok = _newton_1d(:unit, u0)
            ok && return (x_sol, true)
        end
    elseif pos_only
        u_starts = Float64[]
        (isfinite(x_init) && x_init > 0.0) && push!(u_starts, log(x_init))
        append!(u_starts, (0.0, -1.0, 1.0, -3.0, 3.0))
        for u0 in u_starts
            x_sol, ok = _newton_1d(:log, u0)
            ok && return (x_sol, true)
        end
    else
        for x0 in starts
            x_sol, ok = _newton_1d(:native, x0)
            ok && return (x_sol, true)
        end
        # Also try log-space in case variable has an implicit positive branch
        for u0 in (0.0, -1.0, 1.0, 3.0)
            x_sol, ok = _newton_1d(:log, u0)
            ok && return (x_sol, true)
        end
    end

    # 3. Bracket scan + safeguarded secant/bisection fallback
    grid = if unit_only
        Float64[1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0 - 1e-5]
    elseif pos_only
        Float64[1e-8, 1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 25.0, 100.0, 1e3, 1e5]
    else
        Float64[-1e3, -100.0, -10.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1e3]
    end
    prev_x = NaN
    prev_f = NaN
    for gx in grid
        gf = eval_f(gx)
        isfinite(gf) || continue
        abs(gf) <= tol && return (gx, true)
        if isfinite(prev_f) && sign(gf) != sign(prev_f)
            a, fa = prev_x, prev_f
            b, fb = gx, gf
            for _ in 1:100
                # Secant candidate safeguarded inside (a, b)
                mid = 0.5 * (a + b)
                c = if abs(fb - fa) > 1e-15
                    s = b - fb * (b - a) / (fb - fa)
                    (min(a, b) < s < max(a, b)) ? s : mid
                else
                    mid
                end
                fc = eval_f(c)
                if !isfinite(fc)
                    c = mid
                    fc = eval_f(c)
                    isfinite(fc) || break
                end
                abs(fc) <= tol && return (c, true)
                if sign(fc) == sign(fa)
                    a, fa = c, fc
                else
                    b, fb = c, fc
                end
                abs(b - a) <= 1e-14 * (1.0 + abs(c)) && return (c, abs(fc) <= max(tol, 1e-9))
            end
        end
        prev_x = gx
        prev_f = gf
    end
    return (x_init, false)
end

"""Solve a coupled `k × k` (`k >= 2`) SCC block in native space and, if needed, under
automatic domain-preserving transforms (`exp(u)` for positive vars, `logistic(u)` for `(0,1)` vars) (#1051)."""
function _solve_ss_block_nd(
    k_blk::TapeKernel,
    y_work::Vector{Float64},
    v_blk::Vector{Int},
    x_init::Vector{Float64},
    vars,
    S_sub::BitMatrix,
    ε0::Vector{Float64},
    θ_full::Vector{Float64},
    tol::Float64,
)::Tuple{Vector{Float64}, Bool}
    k = length(v_blk)
    n = length(y_work)

    # Use colored sparse ForwardDiff when block is large and sparse
    use_colored = k > 24
    colors_sub, n_colors_sub = use_colored ? _greedy_column_coloring(S_sub) : (Int[], 0)
    use_colored = use_colored && n_colors_sub > 0 && n_colors_sub < k

    function eval_blk!(F::AbstractVector{Float64}, x::AbstractVector{Float64})
        @inbounds for j in 1:k
            y_work[v_blk[j]] = x[j]
        end
        residual!(F, k_blk, y_work, y_work, y_work, ε0, θ_full)
        return F
    end

    function eval_blk_ad(x::AbstractVector{D}) where {D<:Real}
        yd = Vector{D}(undef, n)
        @inbounds for i in 1:n
            yd[i] = D(y_work[i])
        end
        @inbounds for j in 1:k
            yd[v_blk[j]] = x[j]
        end
        return residual(k_blk, yd, yd, yd, ε0, θ_full)
    end

    function jac_blk!(J::AbstractMatrix{Float64}, x::AbstractVector{Float64})
        if use_colored
            J_comp = ForwardDiff.jacobian(zeros(Float64, n_colors_sub)) do t
                D = eltype(t)
                xd = Vector{D}(undef, k)
                @inbounds for j in 1:k
                    c = colors_sub[j]
                    xd[j] = c == 0 ? D(x[j]) : x[j] + t[c]
                end
                eval_blk_ad(xd)
            end
            fill!(J, 0.0)
            @inbounds for j in 1:k
                c = colors_sub[j]
                c == 0 && continue
                for i in 1:k
                    S_sub[i, j] && (J[i, j] = Float64(J_comp[i, c]))
                end
            end
        else
            J .= ForwardDiff.jacobian(eval_blk_ad, x)
        end
        return J
    end

    # 1. Fast 1-step linear check
    F_try = Vector{Float64}(undef, k)
    J_try = Matrix{Float64}(undef, k, k)
    try
        eval_blk!(F_try, x_init)
        if all(isfinite, F_try)
            maximum(abs, F_try) <= tol && return (copy(x_init), true)
            jac_blk!(J_try, x_init)
            if all(isfinite, J_try)
                FJ = lu(J_try; check=false)
                if issuccess(FJ)
                    x_lin = x_init .- (FJ \ F_try)
                    if all(isfinite, x_lin)
                        eval_blk!(F_try, x_lin)
                        if all(isfinite, F_try) && maximum(abs, F_try) <= tol
                            return (x_lin, true)
                        end
                    end
                end
            end
        end
    catch e
        (e isa DomainError || e isa InexactError) || rethrow(e)
    end

    # 2. Native Dogleg Trust-Region from x_init
    res = _solve_nonlinear_dogleg(eval_blk!, x_init; jac! = jac_blk!, abstol=tol, maxiters=300)
    res.converged && return (res.u, true)

    # 3. Auto-detect domain-positive (0, ∞) and unit-interval (0, 1) variables in this block
    # Probe around a safe positive baseline x_base (0.5 where init isn't valid)
    x_base = Float64[(isfinite(x_init[j]) && x_init[j] > 0.0 && x_init[j] < 1.0) ? x_init[j] : 0.5 for j in 1:k]
    function _probe_ok(x_vec::Vector{Float64})::Bool
        try
            eval_blk!(F_try, x_vec)
            return all(isfinite, F_try)
        catch e
            (e isa DomainError || e isa InexactError) && return false
            rethrow(e)
        end
    end
    base_ok = _probe_ok(x_base)
    if !base_ok
        x_base .= 1.0
        base_ok = _probe_ok(x_base)
    end

    modes = fill(:native, k) # :native, :log, or :unit
    if base_ok
        x_probe = copy(x_base)
        for j in 1:k
            v = vars[v_blk[j]]
            v.scale === :log && continue  # already log-transformed by DSL
            lb, ub = v.bounds
            x_probe[j] = -0.5
            neg_ok = _probe_ok(x_probe)
            x_probe[j] = 1.5
            hi_ok = _probe_ok(x_probe)
            x_probe[j] = x_base[j]
            if (isfinite(lb) && lb >= 0.0 && isfinite(ub) && ub <= 1.0) || (!neg_ok && !hi_ok)
                modes[j] = :unit
            elseif (isfinite(lb) && lb >= 0.0) || !neg_ok
                modes[j] = :log
            end
        end
    end

    if any(!=(:native), modes)
        @inline function _u_to_x(u::AbstractVector{D}) where {D<:Real}
            x = Vector{D}(undef, k)
            @inbounds for j in 1:k
                m = modes[j]
                if m === :log
                    x[j] = exp(clamp(u[j], -30.0, 30.0))
                elseif m === :unit
                    x[j] = inv(one(D) + exp(-clamp(u[j], -30.0, 30.0)))
                else
                    x[j] = u[j]
                end
            end
            return x
        end
        function _x_to_u(x::AbstractVector{Float64})
            u = Vector{Float64}(undef, k)
            @inbounds for j in 1:k
                m = modes[j]
                if m === :log
                    u[j] = log(max(x[j], 1e-4))
                elseif m === :unit
                    xc = clamp(x[j], 1e-4, 1.0 - 1e-4)
                    u[j] = log(xc / (1.0 - xc))
                else
                    u[j] = x[j]
                end
            end
            return u
        end
        f_u! = (F, u) -> eval_blk!(F, _u_to_x(u))
        t_u_zeros = use_colored ? zeros(Float64, n_colors_sub) : _EMPTY_FLOAT64_VEC
        J_u_comp = use_colored ? Matrix{Float64}(undef, k, n_colors_sub) : Matrix{Float64}(undef, 0, 0)
        u_blk_ref = Vector{Float64}(undef, k)
        function _eval_blk_u_colored(t)
            D = eltype(t)
            xd = Vector{D}(undef, k)
            @inbounds for j in 1:k
                c = colors_sub[j]
                m = modes[j]
                uj = c == 0 ? D(u_blk_ref[j]) : u_blk_ref[j] + t[c]
                if m === :log
                    xd[j] = exp(clamp(uj, -22.0, 22.0))
                elseif m === :unit
                    xd[j] = inv(one(D) + exp(-clamp(uj, -22.0, 22.0)))
                else
                    xd[j] = uj
                end
            end
            return eval_blk_ad(xd)
        end
        function _eval_blk_u_dense(uv)
            return eval_blk_ad(_u_to_x(uv))
        end
        cfg_blk_u_col = use_colored ? ForwardDiff.JacobianConfig(_eval_blk_u_colored, t_u_zeros) : nothing
        cfg_blk_u_den = !use_colored ? ForwardDiff.JacobianConfig(_eval_blk_u_dense, u_blk_ref) : nothing
        function j_u!(J::AbstractMatrix{Float64}, u::AbstractVector{Float64})
            if use_colored && cfg_blk_u_col !== nothing
                copyto!(u_blk_ref, u)
                ForwardDiff.jacobian!(J_u_comp, _eval_blk_u_colored, t_u_zeros, cfg_blk_u_col)
                fill!(J, 0.0)
                @inbounds for j in 1:k
                    c = colors_sub[j]
                    c == 0 && continue
                    for i in 1:k
                        S_sub[i, j] && (J[i, j] = J_u_comp[i, c])
                    end
                end
            elseif cfg_blk_u_den !== nothing
                ForwardDiff.jacobian!(J, _eval_blk_u_dense, u, cfg_blk_u_den)
            end
            return J
        end

        for u_start in (_x_to_u(x_base), zeros(Float64, k), fill(-0.5, k))
            res_u = _solve_nonlinear_dogleg(f_u!, u_start; jac! = j_u!, abstol=tol, maxiters=400)
            if res_u.converged
                return (_u_to_x(res_u.u), true)
            end
        end
    end

    # 4. Native multi-start retry (zeros for linear deviation blocks, 0.5 for interior blocks)
    for x_alt in (zeros(Float64, k), fill(0.5, k))
        res_a = _solve_nonlinear_dogleg(eval_blk!, x_alt; jac! = jac_blk!, abstol=tol, maxiters=300)
        if res_a.converged
            return (res_a.u, true)
        end
        if res_a.resnorm < res.resnorm
            res = res_a
        end
    end
    return (res.u, false)
end

"""
    _solve_steady_state_dm(ce, x0, ε0, θ_full, tol) -> Union{Nothing,Tuple{Vector{Float64},Float64}}

Block-triangular Dulmage-Mendelsohn + Tarjan SCC steady-state solver (#1051):
1. Fast 1-step sparse-LU affine solve (handles large linear/affine models without `linear=true`).
2. 2-probe steady-state cancellation pruning on `ce.sparsity.S_ss`.
3. Paired Tarjan SCC bottom-up decomposition `(v_blk, e_blk)` with compact per-block
   `TapeKernel`, scalar 1D Newton/log-Newton/bisection for `1 × 1` blocks, and
   native + domain-transformed Dogleg Trust-Region for coupled `k × k` blocks.
4. Full-system residual verification with optional sparse Newton polish.
"""
function _solve_steady_state_dm(
    ce::CompiledEconomy,
    x0::Vector{Float64},
    ε0::Vector{Float64},
    θ_full::Vector{Float64},
    tol::Float64;
    prefer_initial_guess::Bool=false,
)
    ny = length(ce.endog)
    ny == 0 && return (Float64[], 0.0)

    # Step 1: Fast 1-step sparse-LU affine check (tries x0, and zeros when no user guess)
    r_lin = _ss_sparse_newton_step(ce, x0, ε0, θ_full, tol; max_steps=3)
    r_lin !== nothing && return r_lin
    if !prefer_initial_guess && any(!iszero, x0)
        r_lin0 = _ss_sparse_newton_step(ce, zeros(Float64, ny), ε0, θ_full, tol; max_steps=3)
        r_lin0 !== nothing && return r_lin0
    end

    # Step 2: Steady-state cancellation pruning + paired Tarjan SCC decomposition
    S_eff = _ss_effective_incidence(ce, ε0, θ_full)
    pairs = _dm_scc_pairs(S_eff)
    if length(pairs) == 1 && length(pairs[1][1]) == ny && S_eff != ce.sparsity.S_ss
        pairs_raw = _dm_scc_pairs(ce.sparsity.S_ss)
        if length(pairs_raw) > 1
            pairs = pairs_raw
            S_eff = ce.sparsity.S_ss
        end
    end

    # If the system is a single monolithic block and no user guess failed, skip per-block
    # recompilation overhead if ny <= 12 (let block_nd run for positivity transform when ny > 0).
    eqs_ir = ce.lowered_ir.blocks[1].equations
    vars = ce.lowered_ir.blocks[1].variables
    ne = length(ce.exog)
    np = length(ce.param_index)
    y_work = copy(x0)
    blk_tol = min(tol, 1e-11)

    all_ok = true
    for (v_blk, e_blk) in pairs
        k = length(v_blk)
        k_blk = if k == ny
            ce.kernel
        else
            exprs_blk = SymExpr[residual_expr(eqs_ir[ei]) for ei in e_blk]
            compile_tape(exprs_blk, ce.endog_index, ce.exog_index, ce.param_index;
                         n_endog=ny, n_exog=ne, n_params=np)
        end
        if k == 1
            vi = v_blk[1]
            v = vars[vi]
            x_sol, ok = _solve_ss_block_1d(k_blk, y_work, vi, y_work[vi],
                                           v.scale === :log, v.bounds, ε0, θ_full, blk_tol)
            y_work[vi] = x_sol
            ok || (all_ok = false)
        else
            S_sub = BitMatrix(S_eff[e_blk, v_blk])
            x_sol, ok = _solve_ss_block_nd(k_blk, y_work, v_blk, y_work[v_blk],
                                           vars, S_sub, ε0, θ_full, blk_tol)
            @inbounds for j in 1:k
                y_work[v_blk[j]] = x_sol[j]
            end
            ok || (all_ok = false)
        end
        all_ok || break
    end

    # Step 4: Verify full-system residual (with optional sparse Newton polish)
    F_chk = try
        residual(ce.kernel, y_work, y_work, y_work, ε0, θ_full)
    catch e
        (e isa DomainError || e isa InexactError) && return nothing
        rethrow(e)
    end
    all(isfinite, F_chk) || return nothing
    rnorm = maximum(abs, F_chk)
    rnorm <= tol && return (y_work, rnorm)

    if rnorm <= 1e-3
        r_pol = _ss_sparse_newton_step(ce, y_work, ε0, θ_full, tol; max_steps=6)
        r_pol !== nothing && return r_pol
    end
    return nothing
end

# =============================================================================
# Compiled Symbolic Steady-State Plan Executor & Domain-Aware Block Solvers
# =============================================================================

const _SS_DOMAIN_EPS = 1e-12
const _SS_TRANSFORM_CLAMP = 22.0

function _get_or_build_ss_plan(ce::CompiledEconomy)::CompiledSSPlan
    cache = ce.ss_plan_cache
    p = @atomic :acquire cache.plan
    if p !== nothing
        return p::CompiledSSPlan
    end
    @lock cache.lock begin
        p2 = @atomic :acquire cache.plan
        if p2 !== nothing
            return p2::CompiledSSPlan
        end
        plan = build_ss_plan(ce)
        @atomic :release cache.plan = plan
        return plan
    end
end

@inline function _domain_point_ok(d::VarDomain, x::Float64)::Bool
    isfinite(x) || return false
    d.is_log && return true
    if d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        return (x > lo + _SS_DOMAIN_EPS) && (x < hi - _SS_DOMAIN_EPS)
    elseif d.kind === :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        if isfinite(d.upper) && x >= d.upper - _SS_DOMAIN_EPS
            return false
        end
        return x > lo + _SS_DOMAIN_EPS
    else
        if isfinite(d.lower) && x < d.lower - 1e-9
            return false
        end
        if isfinite(d.upper) && x > d.upper + 1e-9
            return false
        end
        return true
    end
end

@inline function _domain_interior_start(d::VarDomain)::Float64
    if !isnan(d.init)
        val = d.is_log ? log(max(d.init, 1e-8)) : d.init
        if _domain_point_ok(d, val)
            return val
        end
    end
    d.is_log && return 0.0
    if d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        return hi > lo ? (lo + 0.35 * (hi - lo)) : 0.35
    elseif d.kind === :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        if isfinite(d.upper) && d.upper > lo
            return lo + 0.5 * (d.upper - lo)
        end
        return lo > 0.0 ? (lo + 1.0) : 1.0
    else
        if isfinite(d.lower) && isfinite(d.upper) && d.upper > d.lower
            return 0.5 * (d.lower + d.upper)
        elseif isfinite(d.lower) && d.lower > 0.0
            return d.lower + 1.0
        elseif isfinite(d.upper) && d.upper < 0.0
            return d.upper - 1.0
        end
        return 0.0
    end
end

@inline function _u_to_x_scalar(d::VarDomain, u::T) where {T<:Real}
    if d.is_log || d.kind === :free
        return u
    elseif d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        span = hi > lo ? (hi - lo) : 1.0
        uc = clamp(u, -_SS_TRANSFORM_CLAMP, _SS_TRANSFORM_CLAMP)
        sig = inv(one(T) + exp(-uc))
        return lo + span * sig
    else  # :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        uc = clamp(u, -_SS_TRANSFORM_CLAMP, _SS_TRANSFORM_CLAMP)
        if isfinite(d.upper) && d.upper > lo
            sig = inv(one(T) + exp(-uc))
            return lo + (d.upper - lo) * sig
        end
        return lo > 0.0 ? (lo + exp(uc)) : exp(uc)
    end
end

@inline function _dx_du_scalar(d::VarDomain, x::Float64)::Float64
    if d.is_log || d.kind === :free
        return 1.0
    elseif d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        span = hi > lo ? (hi - lo) : 1.0
        p = (x - lo) / span
        return span * p * (1.0 - p)
    else  # :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        if isfinite(d.upper) && d.upper > lo
            span = d.upper - lo
            p = (x - lo) / span
            return span * p * (1.0 - p)
        end
        return x - lo
    end
end

@inline function _x_to_u_scalar(d::VarDomain, x::Float64)::Float64
    if d.is_log || d.kind === :free
        return isfinite(x) ? x : 0.0
    elseif d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        span = hi > lo ? (hi - lo) : 1.0
        p = clamp((x - lo) / span, 1e-6, 1.0 - 1e-6)
        return log(p / (1.0 - p))
    else  # :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        if isfinite(d.upper) && d.upper > lo
            p = clamp((x - lo) / (d.upper - lo), 1e-6, 1.0 - 1e-6)
            return log(p / (1.0 - p))
        end
        return log(max(x - lo, 1e-6))
    end
end

function _ss_override_covers_originals(ce::CompiledEconomy)::Bool
    ce.ss_override_kernel === nothing && return false
    ov = ce.ss_override_var_indices
    ny = length(ce.is_auxiliary)
    seen = falses(ny)
    @inbounds for idx in ov
        if 1 <= idx <= ny
            seen[idx] = true
        end
    end
    @inbounds for i in 1:ny
        if !ce.is_auxiliary[i] && !seen[i]
            return false
        end
    end
    return true
end

"""Safeguarded row-equilibrated Marquardt Levenberg–Marquardt solver via stacked (2m × m) column-pivoted QR."""
function _solve_ss_lm_polish(
    eval_f!::FF,
    jac_f!::JJ,
    x0::Vector{Float64},
    tol::Float64;
    maxiters::Int=50,
    max_step::Float64=Inf,
    check_state::CS=nothing,
)::Tuple{Vector{Float64}, Float64, Bool} where {FF, JJ, CS}
    m = length(x0)
    x = copy(x0)
    F = Vector{Float64}(undef, m)
    F_try = Vector{Float64}(undef, m)
    x_try = Vector{Float64}(undef, m)
    J = Matrix{Float64}(undef, m, m)
    Js = Matrix{Float64}(undef, m, m)
    Fs = Vector{Float64}(undef, m)
    Fs_try = Vector{Float64}(undef, m)
    J_fac = Matrix{Float64}(undef, m, m)
    δ = Vector{Float64}(undef, m)
    A_aug = Matrix{Float64}(undef, 2m, m)
    b_aug = Vector{Float64}(undef, 2m)
    rscale = ones(Float64, m)
    col_scale = ones(Float64, m)

    _safe_eval_residual!(eval_f!, F, x) || return (x, Inf, false)
    rnorm = maximum(abs, F)
    dom_init = (check_state === nothing) ? true : check_state(x)
    if rnorm <= tol
        return (x, rnorm, dom_init)
    end
    enforce_dom = (check_state !== nothing) && dom_init
    best_x = copy(x)
    best_rn = rnorm
    best_valid = dom_init
    rn_ref = rnorm
    stall_iters = 0
    high_λ_hits = 0
    λ = 1e-3

    for _ in 1:maxiters
        ok_j = try
            jac_f!(J, x)
            all(isfinite, J)
        catch e
            (e isa DomainError || e isa InexactError) ? false : rethrow(e)
        end
        ok_j || break

        # Row equilibration: rscale[i] = 1 / max_j |J[i, j]| (neutralizes 1e-5..1e4 scale span)
        @inbounds for i in 1:m
            rmax = 0.0
            for j in 1:m
                aij = abs(J[i, j])
                aij > rmax && (rmax = aij)
            end
            rscale[i] = (isfinite(rmax) && rmax > 1e-15) ? inv(rmax) : 1.0
        end
        @inbounds for j in 1:m
            for i in 1:m
                Js[i, j] = rscale[i] * J[i, j]
            end
        end
        @inbounds for i in 1:m
            Fs[i] = rscale[i] * F[i]
        end
        fn2_s = dot(Fs, Fs)
        fn2_raw = dot(F, F)

        @inbounds for j in 1:m
            cn = norm(@view Js[:, j])
            col_scale[j] = (isfinite(cn) && cn > 1e-12) ? clamp(cn, 1e-6, 1e6) : 1.0
        end

        accepted = false

        # Fast equilibrated pure Newton check when damping is already small
        if λ <= 1e-5
            copyto!(J_fac, Js)
            @inbounds for i in 1:m
                δ[i] = -Fs[i]
            end
            F_lu = lu!(J_fac; check=false)
            if issuccess(F_lu)
                ldiv!(F_lu, δ)
                max_d = maximum(abs, δ)
                if isfinite(max_d) && max_d > 0.0
                    if isfinite(max_step) && max_d > max_step
                        sc = max_step / max_d
                        @inbounds for i in 1:m
                            δ[i] *= sc
                        end
                    end
                    @inbounds for i in 1:m
                        x_try[i] = x[i] + δ[i]
                    end
                    if _safe_eval_residual!(eval_f!, F_try, x_try)
                        dom_ok = (check_state === nothing) ? true : check_state(x_try)
                        if !enforce_dom || dom_ok
                            @inbounds for i in 1:m
                                Fs_try[i] = rscale[i] * F_try[i]
                            end
                            fn2_s_try = dot(Fs_try, Fs_try)
                            rn_try = maximum(abs, F_try)
                            if isfinite(fn2_s_try) && (fn2_s_try < fn2_s || rn_try <= tol)
                                copyto!(x, x_try)
                                copyto!(F, F_try)
                                rnorm = rn_try
                                if dom_ok
                                    enforce_dom = (check_state !== nothing)
                                    if rn_try < best_rn || !best_valid
                                        best_rn = rn_try
                                        copyto!(best_x, x_try)
                                        best_valid = true
                                    end
                                elseif !best_valid && rn_try < best_rn
                                    best_rn = rn_try
                                    copyto!(best_x, x_try)
                                end
                                λ = max(1e-12, λ * 0.25)
                                accepted = true
                            end
                        end
                    end
                end
            end
        end

        if !accepted
            for _lm in 1:8
                sλ = sqrt(λ)
                @inbounds for j in 1:m
                    for i in 1:m
                        A_aug[i, j] = Js[i, j]
                        A_aug[m + i, j] = 0.0
                    end
                    A_aug[m + j, j] = sλ * col_scale[j]
                end
                @inbounds for i in 1:m
                    b_aug[i] = -Fs[i]
                    b_aug[m + i] = 0.0
                end
                δ_sol = LinearAlgebra.qr!(A_aug, LinearAlgebra.ColumnNorm()) \ b_aug
                if all(isfinite, δ_sol)
                    copyto!(δ, δ_sol)
                    max_d = maximum(abs, δ)
                    if isfinite(max_d) && max_d > 0.0
                        if isfinite(max_step) && max_d > max_step
                            sc = max_step / max_d
                            @inbounds for i in 1:m
                                δ[i] *= sc
                            end
                        end
                        α = 1.0
                        for _ls in 1:6
                            @inbounds for i in 1:m
                                x_try[i] = x[i] + α * δ[i]
                            end
                            if _safe_eval_residual!(eval_f!, F_try, x_try)
                                dom_ok = (check_state === nothing) ? true : check_state(x_try)
                                if !enforce_dom || dom_ok
                                    @inbounds for i in 1:m
                                        Fs_try[i] = rscale[i] * F_try[i]
                                    end
                                    fn2_s_try = dot(Fs_try, Fs_try)
                                    fn2_raw_try = dot(F_try, F_try)
                                    rn_try = maximum(abs, F_try)
                                    if isfinite(fn2_s_try) && (fn2_s_try < fn2_s || fn2_raw_try < fn2_raw || (rn_try <= tol && dom_ok))
                                        copyto!(x, x_try)
                                        copyto!(F, F_try)
                                        rnorm = rn_try
                                        if dom_ok
                                            enforce_dom = (check_state !== nothing)
                                            if rn_try < best_rn || !best_valid
                                                best_rn = rn_try
                                                copyto!(best_x, x_try)
                                                best_valid = true
                                            end
                                        elseif !best_valid && rn_try < best_rn
                                            best_rn = rn_try
                                            copyto!(best_x, x_try)
                                        end
                                        λ = max(1e-12, λ * 0.25)
                                        accepted = true
                                        break
                                    end
                                end
                            end
                            α *= 0.5
                        end
                    end
                end
                accepted && break
                λ = min(1e8, λ * 10.0)
            end
        end

        accepted || break
        if rnorm <= tol && (check_state === nothing || check_state(x))
            return (x, rnorm, true)
        end
        if rnorm <= 0.99 * rn_ref
            rn_ref = rnorm
            stall_iters = 0
        else
            stall_iters += 1
        end
        if λ >= 1e7
            high_λ_hits += 1
        else
            high_λ_hits = 0
        end
        (stall_iters >= 8 || high_λ_hits >= 2) && break
    end
    return (best_x, best_rn, best_valid && isfinite(best_rn) && best_rn <= tol)
end

"""Safeguarded backtracking damped Newton (plain unscaled or row-equilibrated) with LU + column-pivoted QR fallback, early stall bailout, and optional state guard."""
function _solve_ss_damped_newton(
    eval_f!::FF,
    jac_f!::JJ,
    x0::Vector{Float64},
    tol::Float64;
    maxiters::Int=40,
    max_step::Float64=Inf,
    equilibrate::Bool=false,
    check_state::CS=nothing,
)::Tuple{Vector{Float64}, Float64, Bool} where {FF, JJ, CS}
    m = length(x0)
    x = copy(x0)
    F = Vector{Float64}(undef, m)
    F_try = Vector{Float64}(undef, m)
    x_try = Vector{Float64}(undef, m)
    δ = Vector{Float64}(undef, m)
    J = Matrix{Float64}(undef, m, m)
    J_fac = Matrix{Float64}(undef, m, m)
    rscale = equilibrate ? ones(Float64, m) : _EMPTY_FLOAT64_VEC
    Fs = equilibrate ? Vector{Float64}(undef, m) : _EMPTY_FLOAT64_VEC
    Fs_try = equilibrate ? Vector{Float64}(undef, m) : _EMPTY_FLOAT64_VEC

    _safe_eval_residual!(eval_f!, F, x) || return (x, Inf, false)
    rnorm = maximum(abs, F)
    dom_init = (check_state === nothing) ? true : check_state(x)
    if rnorm <= tol
        return (x, rnorm, dom_init)
    end
    enforce_dom = (check_state !== nothing) && dom_init
    fn2 = dot(F, F)
    best_x = copy(x)
    best_rn = rnorm
    best_valid = dom_init
    rn_ref = rnorm
    stall_iters = 0
    nonmono_used = 0

    for _ in 1:maxiters
        ok_j = try
            jac_f!(J, x)
            all(isfinite, J)
        catch e
            (e isa DomainError || e isa InexactError) ? false : rethrow(e)
        end
        ok_j || break

        fn2_s = fn2
        if equilibrate
            @inbounds for i in 1:m
                rmax = 0.0
                for j in 1:m
                    aij = abs(J[i, j])
                    aij > rmax && (rmax = aij)
                end
                rscale[i] = (isfinite(rmax) && rmax > 1e-15) ? inv(rmax) : 1.0
            end
            @inbounds for j in 1:m
                for i in 1:m
                    J_fac[i, j] = rscale[i] * J[i, j]
                end
            end
            @inbounds for i in 1:m
                Fs[i] = rscale[i] * F[i]
                δ[i] = -Fs[i]
            end
            fn2_s = dot(Fs, Fs)
        else
            copyto!(J_fac, J)
            @inbounds for i in 1:m
                δ[i] = -F[i]
            end
        end

        F_lu = lu!(J_fac; check=false)
        solved = false
        if issuccess(F_lu)
            ldiv!(F_lu, δ)
            solved = all(isfinite, δ)
        end
        if !solved
            if equilibrate
                @inbounds for j in 1:m
                    for i in 1:m
                        J_fac[i, j] = rscale[i] * J[i, j]
                    end
                end
                @inbounds for i in 1:m
                    δ[i] = -Fs[i]
                end
            else
                copyto!(J_fac, J)
                @inbounds for i in 1:m
                    δ[i] = -F[i]
                end
            end
            δ_qr = LinearAlgebra.qr!(J_fac, LinearAlgebra.ColumnNorm()) \ δ
            all(isfinite, δ_qr) || break
            copyto!(δ, δ_qr)
        end

        max_d = maximum(abs, δ)
        (isfinite(max_d) && max_d > 0.0) || break
        if isfinite(max_step) && max_d > max_step
            sc = max_step / max_d
            @inbounds for i in 1:m
                δ[i] *= sc
            end
        end

        accepted = false
        best_bt_merit = Inf
        best_bt_α = 0.0
        α = 1.0
        for _bt in 1:15
            @inbounds for i in 1:m
                x_try[i] = x[i] + α * δ[i]
            end
            if _safe_eval_residual!(eval_f!, F_try, x_try)
                dom_ok = (check_state === nothing) ? true : check_state(x_try)
                if !enforce_dom || dom_ok
                    rn_try = maximum(abs, F_try)
                    fn2_try = dot(F_try, F_try)
                    fn2_s_try = fn2_try
                    if equilibrate
                        @inbounds for i in 1:m
                            Fs_try[i] = rscale[i] * F_try[i]
                        end
                        fn2_s_try = dot(Fs_try, Fs_try)
                    end
                    if isfinite(fn2_try) && isfinite(fn2_s_try)
                        if rn_try <= tol && dom_ok
                            copyto!(x, x_try)
                            return (x, rn_try, true)
                        end
                        improved = if equilibrate
                            fn2_try < (1.0 - 1e-4 * α) * fn2 ||
                            fn2_s_try < (1.0 - 1e-4 * α) * fn2_s ||
                            (rn_try < 0.9 * rnorm && fn2_try <= 1.25 * fn2)
                        else
                            fn2_try < (1.0 - 1e-4 * α) * fn2 ||
                            (rn_try < 0.9 * rnorm && fn2_try <= 1.15 * fn2)
                        end
                        if improved
                            copyto!(x, x_try)
                            copyto!(F, F_try)
                            fn2 = fn2_try
                            rnorm = rn_try
                            if dom_ok
                                enforce_dom = (check_state !== nothing)
                                if rn_try < best_rn || !best_valid
                                    best_rn = rn_try
                                    copyto!(best_x, x_try)
                                    best_valid = true
                                end
                            elseif !best_valid && rn_try < best_rn
                                best_rn = rn_try
                                copyto!(best_x, x_try)
                            end
                            accepted = true
                            break
                        end
                        merit_try = equilibrate ? fn2_s_try : fn2_try
                        if merit_try < best_bt_merit
                            best_bt_merit = merit_try
                            best_bt_α = α
                        end
                    end
                end
            end
            α *= 0.5
        end

        merit_ref = equilibrate ? fn2_s : fn2
        if !accepted && nonmono_used < 2 && best_bt_α > 0.0 && best_bt_merit < 4.0 * merit_ref
            @inbounds for i in 1:m
                x_try[i] = x[i] + best_bt_α * δ[i]
            end
            if _safe_eval_residual!(eval_f!, F_try, x_try)
                copyto!(x, x_try)
                copyto!(F, F_try)
                fn2 = dot(F, F)
                rnorm = maximum(abs, F)
                nonmono_used += 1
                accepted = true
            end
        end
        accepted || break
        if rnorm <= tol && (check_state === nothing || check_state(x))
            return (x, rnorm, true)
        end
        if rnorm <= 0.99 * rn_ref
            rn_ref = rnorm
            stall_iters = 0
        else
            stall_iters += 1
        end
        stall_iters >= 8 && break
    end
    return (best_x, best_rn, best_valid && isfinite(best_rn) && best_rn <= tol)
end

"""Verify original unsimplified equations `check_eqs` on `ce.kernel` for a converged block candidate."""
function _verify_step_orig_eqs!(
    y_cand::Vector{Float64},
    y_chk::Vector{Float64},
    F_full::Vector{Float64},
    ce::CompiledEconomy,
    plan::CompiledSSPlan,
    step_idx::Int,
    check_eqs::Vector{Int},
    tail_cf_only::Bool,
    θ_full::Vector{Float64},
    orig_tol::Float64,
    regs::Vector{Float64},
)::Bool
    isempty(check_eqs) && return true
    y_ev = if tail_cf_only && step_idx < length(plan.steps)
        copyto!(y_chk, y_cand)
        for tidx in (step_idx + 1):length(plan.steps)
            tstep = plan.steps[tidx]
            try
                _eval_ssa_tape!(y_chk, tstep.res_tape, tstep.vars, θ_full;
                                regs=regs, ε0=_EMPTY_FLOAT64_VEC)
            catch e
                (e isa DomainError || e isa InexactError) && return false
                rethrow(e)
            end
            @inbounds for vi in tstep.vars
                isfinite(y_chk[vi]) || return false
            end
        end
        y_chk
    else
        y_cand
    end
    ok_ev = try
        residual!(F_full, ce.kernel, y_ev, y_ev, y_ev, plan.ε0, θ_full; regs=regs)
        true
    catch e
        if e isa DomainError || e isa InexactError
            # When downstream non-CF blocks are still unsolved, a DomainError may originate
            # from an unsolved equation; defer full check to end of plan rather than false-rejecting.
            return !tail_cf_only
        end
        rethrow(e)
    end
    ok_ev || return false
    nf = length(F_full)
    @inbounds for ei in check_eqs
        (1 <= ei <= nf) || throw(BoundsError(F_full, ei))
        v = F_full[ei]
        (isfinite(v) && abs(v) <= orig_tol) || return false
    end
    return true
end

"""Fast single-solve executor for an affine `:linear_block` step (`A * x + b = 0`)."""
function _solve_ss_linear_block!(
    y_work::Vector{Float64},
    step::SSBlockStep,
    domains::Vector{VarDomain},
    θ_full::Vector{Float64},
    tol::Float64,
    regs::Vector{Float64},
)::Bool
    vars = step.vars
    k = length(vars)
    ny = length(y_work)
    k == 0 && return true
    @inbounds for j in 1:k
        (1 <= vars[j] <= ny) || throw(BoundsError(y_work, vars[j]))
    end

    if step.is_homogeneous
        @inbounds for j in 1:k
            y_work[vars[j]] = 0.0
        end
        return true
    end

    @inbounds for j in 1:k
        y_work[vars[j]] = 0.0
    end

    all_free = true
    @inbounds for j in 1:k
        d = domains[vars[j]]
        if !d.is_log && d.kind !== :free
            all_free = false
            break
        end
    end

    j_tape = step.jac_nz_tape
    if j_tape !== nothing
        colptr = step.csc_colptr
        rowval = step.csc_rowval
        nnz = length(rowval)
        (length(colptr) == k + 1 && colptr[1] == 1 && colptr[k + 1] - 1 == nnz &&
         j_tape.n_out == nnz + k) || return false
        @inbounds for p in 1:nnz
            (1 <= rowval[p] <= k) || return false
        end

        out_buf = Vector{Float64}(undef, nnz + k)
        ok_eval = try
            residual!(out_buf, j_tape, y_work, y_work, y_work, _EMPTY_FLOAT64_VEC, θ_full; regs=regs)
            all(isfinite, out_buf)
        catch e
            (e isa DomainError || e isa InexactError) ? false : rethrow(e)
        end
        ok_eval || return false

        if k == 1 && nnz == 1
            a11 = @inbounds out_buf[1]
            b1 = @inbounds out_buf[2]
            if isfinite(a11) && abs(a11) > 1e-15 && isfinite(b1)
                x1 = -b1 / a11
                if isfinite(x1)
                    @inbounds y_work[vars[1]] = x1
                    return true
                end
            end
            return false
        end

        rhs = Vector{Float64}(undef, k)
        max_b = 0.0
        @inbounds for i in 1:k
            bi = out_buf[nnz + i]
            rhs[i] = -bi
            abi = abs(bi)
            abi > max_b && (max_b = abi)
        end
        if all_free && max_b <= tol
            return true
        end

        if k <= 48
            A_mat = zeros(Float64, k, k)
            @inbounds for col in 1:k
                for p in colptr[col]:(colptr[col + 1] - 1)
                    A_mat[rowval[p], col] = out_buf[p]
                end
            end
            F_lu = lu!(A_mat; check=false)
            if issuccess(F_lu)
                ldiv!(F_lu, rhs)
                if all(isfinite, rhs)
                    @inbounds for j in 1:k
                        y_work[vars[j]] = rhs[j]
                    end
                    return true
                end
            end
            # Singular / near-singular linear block fallback via column-pivoted QR
            fill!(A_mat, 0.0)
            @inbounds for col in 1:k
                for p in colptr[col]:(colptr[col + 1] - 1)
                    A_mat[rowval[p], col] = out_buf[p]
                end
            end
            @inbounds for i in 1:k
                rhs[i] = -out_buf[nnz + i]
            end
            x_qr = LinearAlgebra.qr!(A_mat, LinearAlgebra.ColumnNorm()) \ rhs
            all(isfinite, x_qr) || return false
            @inbounds for j in 1:k
                y_work[vars[j]] = x_qr[j]
            end
            F_chk = Vector{Float64}(undef, k)
            residual!(F_chk, step.res_tape, y_work, y_work, y_work, _EMPTY_FLOAT64_VEC, θ_full; regs=regs)
            return all(isfinite, F_chk) && maximum(abs, F_chk) <= max(tol, 1e-10)
        else
            nzval = out_buf[1:nnz]
            A_sp = SparseMatrixCSC(k, k, colptr, rowval, nzval)
            F_lu = lu(A_sp; check=false)
            issuccess(F_lu) || return false
            x_sol = try
                F_lu \ rhs
            catch
                return false
            end
            all(isfinite, x_sol) || return false
            @inbounds for j in 1:k
                y_work[vars[j]] = x_sol[j]
            end
            return true
        end
    end

    # Fallback affine solve via res_tape + precomputed coloring
    k_res = step.res_tape
    F0 = Vector{Float64}(undef, k)
    ok0 = try
        residual!(F0, k_res, y_work, y_work, y_work, _EMPTY_FLOAT64_VEC, θ_full; regs=regs)
        all(isfinite, F0)
    catch e
        (e isa DomainError || e isa InexactError) ? false : rethrow(e)
    end
    ok0 || return false
    if all_free && maximum(abs, F0) <= tol
        return true
    end

    S_sub = step.S_sub
    colors = step.colors
    n_colors = step.n_colors
    use_colored = (k > 16) && size(S_sub) == (k, k) && length(colors) == k && (0 < n_colors < k) &&
                  all(c -> 0 <= c <= n_colors, colors)

    function eval_lin_ad(x::AbstractVector{D}) where {D<:Real}
        yd = Vector{D}(undef, ny)
        @inbounds for i in 1:ny
            yd[i] = D(y_work[i])
        end
        @inbounds for j in 1:k
            yd[vars[j]] = x[j]
        end
        F_d = Vector{D}(undef, k)
        regs_d = Vector{D}(undef, k_res.n_regs)
        residual!(F_d, k_res, yd, yd, yd, _EMPTY_FLOAT64_VEC, θ_full; regs=regs_d)
        return F_d
    end

    if k <= 48
        J_mat = Matrix{Float64}(undef, k, k)
        ok_j = try
            if use_colored
                J_comp = ForwardDiff.jacobian(zeros(Float64, n_colors)) do t
                    D = eltype(t)
                    xd = Vector{D}(undef, k)
                    @inbounds for j in 1:k
                        c = colors[j]
                        xd[j] = c == 0 ? zero(D) : t[c]
                    end
                    eval_lin_ad(xd)
                end
                fill!(J_mat, 0.0)
                @inbounds for j in 1:k
                    c = colors[j]
                    c == 0 && continue
                    for i in 1:k
                        S_sub[i, j] && (J_mat[i, j] = Float64(J_comp[i, c]))
                    end
                end
            else
                ForwardDiff.jacobian!(J_mat, eval_lin_ad, zeros(Float64, k))
            end
            all(isfinite, J_mat)
        catch e
            (e isa DomainError || e isa InexactError) ? false : rethrow(e)
        end
        ok_j || return false
        rhs = -F0
        F_lu = lu!(J_mat; check=false)
        issuccess(F_lu) || return false
        ldiv!(F_lu, rhs)
        all(isfinite, rhs) || return false
        @inbounds for j in 1:k
            y_work[vars[j]] = rhs[j]
        end
        return true
    else
        J_comp = try
            ForwardDiff.jacobian(zeros(Float64, use_colored ? n_colors : k)) do t
                D = eltype(t)
                if use_colored
                    xd = Vector{D}(undef, k)
                    @inbounds for j in 1:k
                        c = colors[j]
                        xd[j] = c == 0 ? zero(D) : t[c]
                    end
                    return eval_lin_ad(xd)
                else
                    return eval_lin_ad(t)
                end
            end
        catch e
            (e isa DomainError || e isa InexactError) && return false
            rethrow(e)
        end
        all(isfinite, J_comp) || return false
        I_idx = Int[]; J_idx = Int[]; V_val = Float64[]
        @inbounds for j in 1:k
            c = use_colored ? colors[j] : j
            c == 0 && continue
            for i in 1:k
                if !use_colored || S_sub[i, j]
                    v = Float64(J_comp[i, c])
                    if !iszero(v)
                        push!(I_idx, i); push!(J_idx, j); push!(V_val, v)
                    end
                end
            end
        end
        A_sp = sparse(I_idx, J_idx, V_val, k, k)
        F_lu = lu(A_sp; check=false)
        issuccess(F_lu) || return false
        x_sol = try
            F_lu \ (-F0)
        catch
            return false
        end
        all(isfinite, x_sol) || return false
        @inbounds for j in 1:k
            y_work[vars[j]] = x_sol[j]
        end
        return true
    end
end

const _SS_D1 = ForwardDiff.Dual{Nothing,Float64,1}
const _SS_P0 = ForwardDiff.Partials{1,Float64}((0.0,))
const _SS_P1 = ForwardDiff.Partials{1,Float64}((1.0,))

struct _SSOrigStepChecker <: Function
    y_chk_buf::Vector{Float64}
    F_full_chk::Vector{Float64}
    ce::CompiledEconomy{TapeKernel}
    plan::CompiledSSPlan
    sidx::Int
    ceq::Vector{Int}
    tail_cf_only::Bool
    θ_full::Vector{Float64}
    orig_tol::Float64
    regs::Vector{Float64}
end

@inline function (chk::_SSOrigStepChecker)(yc::Vector{Float64})::Bool
    return _verify_step_orig_eqs!(
        yc, chk.y_chk_buf, chk.F_full_chk, chk.ce, chk.plan, chk.sidx,
        chk.ceq, chk.tail_cf_only, chk.θ_full, chk.orig_tol, chk.regs,
    )
end

struct _SSScalar1DWorkspace{KSLV<:Union{Nothing,TapeKernel}, OC}
    y_work::Vector{Float64}
    y_tmp::Vector{Float64}
    vi::Int
    k_res::TapeKernel
    k_slv::KSLV
    slave_vars::Vector{Int}
    has_slaves::Bool
    domains::Vector{VarDomain}
    d::VarDomain
    θ_full::Vector{Float64}
    tol::Float64
    regs::Vector{Float64}
    F_buf::Vector{Float64}
    yd::Vector{_SS_D1}
    regs_d::Vector{_SS_D1}
    F_buf_d::Vector{_SS_D1}
    orig_checker::OC
end

function _ss_1d_eval_f(ws::_SSScalar1DWorkspace, x::Float64)::Float64
    isfinite(x) || return NaN
    @inbounds ws.y_tmp[ws.vi] = x
    try
        if ws.has_slaves
            _eval_ssa_tape!(ws.y_tmp, ws.k_slv, ws.slave_vars, ws.θ_full;
                            regs=ws.regs, ε0=_EMPTY_FLOAT64_VEC)
            @inbounds for sv in ws.slave_vars
                isfinite(ws.y_tmp[sv]) || return NaN
            end
        end
        residual!(ws.F_buf, ws.k_res, ws.y_tmp, ws.y_tmp, ws.y_tmp,
                  _EMPTY_FLOAT64_VEC, ws.θ_full; regs=ws.regs)
        return @inbounds ws.F_buf[1]
    catch e
        (e isa DomainError || e isa InexactError) && return NaN
        rethrow(e)
    end
end

function _ss_1d_eval_f_df(ws::_SSScalar1DWorkspace, x::Float64)::Tuple{Float64,Float64}
    isfinite(x) || return (NaN, NaN)
    @inbounds ws.yd[ws.vi] = _SS_D1(x, _SS_P1)
    try
        if ws.has_slaves
            _eval_ssa_tape!(ws.yd, ws.k_slv, ws.slave_vars, ws.θ_full;
                            regs=ws.regs_d, ε0=_EMPTY_FLOAT64_VEC)
        end
        residual!(ws.F_buf_d, ws.k_res, ws.yd, ws.yd, ws.yd,
                  _EMPTY_FLOAT64_VEC, ws.θ_full; regs=ws.regs_d)
        r = @inbounds ws.F_buf_d[1]
        return (ForwardDiff.value(r), ForwardDiff.partials(r, 1))
    catch e
        (e isa DomainError || e isa InexactError) && return (NaN, NaN)
        rethrow(e)
    end
end

function _ss_1d_accept_and_commit!(ws::_SSScalar1DWorkspace, x::Float64)::Bool
    _domain_point_ok(ws.d, x) || return false
    fx = _ss_1d_eval_f(ws, x)
    (isfinite(fx) && abs(fx) <= ws.tol) || return false
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            _domain_point_ok(ws.domains[sv], ws.y_tmp[sv]) || return false
        end
    end
    if ws.orig_checker !== nothing && !ws.orig_checker(ws.y_tmp)
        return false
    end
    @inbounds ws.y_work[ws.vi] = x
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            ws.y_work[sv] = ws.y_tmp[sv]
        end
    end
    return true
end

function _ss_1d_newton!(ws::_SSScalar1DWorkspace, dom::VarDomain, u0::Float64)::Tuple{Float64,Bool}
    tol = ws.tol
    u = u0
    x = _u_to_x_scalar(dom, u)
    f, df = _ss_1d_eval_f_df(ws, x)
    (isfinite(f) && isfinite(df)) || return (x, false)
    if abs(f) <= tol && _ss_1d_accept_and_commit!(ws, x)
        return (x, true)
    end

    for _ in 1:60
        gprime = df * _dx_du_scalar(dom, x)
        if !(isfinite(gprime) && abs(gprime) > 1e-15)
            break
        end
        max_step = (dom.is_log || dom.kind === :free) ? max(100.0, 10.0 * abs(u)) : 6.0
        step_u = clamp(-f / gprime, -max_step, max_step)
        α = 1.0
        accepted = false
        while α >= 2.0^(-12)
            u_try = u + α * step_u
            x_try = _u_to_x_scalar(dom, u_try)
            f_try = _ss_1d_eval_f(ws, x_try)
            if isfinite(f_try) && (abs(f_try) < abs(f) || abs(f_try) <= tol)
                u = u_try
                x = x_try
                f = f_try
                accepted = true
                break
            end
            α *= 0.5
        end
        accepted || break
        if abs(f) <= tol && _ss_1d_accept_and_commit!(ws, x)
            return (x, true)
        end
        _, df = _ss_1d_eval_f_df(ws, x)
        isfinite(df) || break
    end
    return (x, isfinite(f) && abs(f) <= tol && _ss_1d_accept_and_commit!(ws, x))
end

"""Type-specialized safeguarded 1D solver handling both `:scalar_1d` and 1-tear `:torn_nonlinear`."""
function _solve_ss_step_1d_typed!(
    y_work::Vector{Float64},
    vi::Int,
    k_res::TapeKernel,
    k_slv::KSLV,
    slave_vars::Vector{Int},
    domains::Vector{VarDomain},
    θ_full::Vector{Float64},
    x_init_val::Float64,
    prefer_initial_guess::Bool,
    tol::Float64,
    regs::Vector{Float64};
    orig_checker::OC=nothing,
)::Bool where {KSLV<:Union{Nothing,TapeKernel}, OC}
    ny = length(y_work)
    (1 <= vi <= ny) || throw(BoundsError(y_work, vi))
    has_slaves = (KSLV !== Nothing) && !isempty(slave_vars)
    if has_slaves
        @inbounds for sv in slave_vars
            (1 <= sv <= ny) || throw(BoundsError(y_work, sv))
        end
    end

    d = domains[vi]
    y_tmp = copy(y_work)
    F_buf = Vector{Float64}(undef, 1)
    yd = Vector{_SS_D1}(undef, ny)
    @inbounds for j in 1:ny
        yd[j] = _SS_D1(y_work[j], _SS_P0)
    end
    n_regs_d = max(k_res.n_regs, KSLV === Nothing ? 0 : k_slv.n_regs)
    regs_d = Vector{_SS_D1}(undef, n_regs_d)
    F_buf_d = Vector{_SS_D1}(undef, 1)
    ws = _SSScalar1DWorkspace{KSLV,OC}(
        y_work, y_tmp, vi, k_res, k_slv, slave_vars, has_slaves,
        domains, d, θ_full, tol, regs, F_buf, yd, regs_d, F_buf_d, orig_checker,
    )

    # 1. Fast initial & 1-step linear check
    x_start = (prefer_initial_guess && _domain_point_ok(d, x_init_val)) ?
              x_init_val : _domain_interior_start(d)
    starts = Float64[x_start]
    if d.is_log || d.kind === :free
        append!(starts, (0.0, 1.0, 0.5, -0.5, 2.0))
    elseif d.kind === :unit
        append!(starts, (0.35, 0.5, 0.2, 0.7, 0.1))
    else
        append!(starts, (1.0, 0.5, 2.0, 0.2, 5.0, 10.0))
    end

    for x0 in starts
        _domain_point_ok(d, x0) || continue
        f0, df0 = _ss_1d_eval_f_df(ws, x0)
        if isfinite(f0) && abs(f0) <= tol && _ss_1d_accept_and_commit!(ws, x0)
            return true
        end
        if isfinite(f0) && isfinite(df0) && abs(df0) > 1e-14
            x_lin = x0 - f0 / df0
            if _domain_point_ok(d, x_lin) && _ss_1d_accept_and_commit!(ws, x_lin)
                return true
            end
        end
    end

    # 2. Safeguarded Newton in domain-transformed (or native) coordinates
    if !d.is_log && d.kind === :unit
        u0_init = _x_to_u_scalar(d, x_start)
        for u0 in (u0_init, 0.0, -0.7, 0.7, -2.0, 2.0, -4.0, 4.0)
            _, ok = _ss_1d_newton!(ws, d, u0)
            ok && return true
        end
    elseif !d.is_log && d.kind === :positive
        u0_init = _x_to_u_scalar(d, x_start)
        for u0 in (u0_init, 0.0, -1.0, 1.0, -2.5, 2.5, 4.5, -4.5)
            _, ok = _ss_1d_newton!(ws, d, u0)
            ok && return true
        end
    else
        for x0 in starts
            _, ok = _ss_1d_newton!(ws, d, x0)
            ok && return true
        end
        if !d.is_log
            d_pos = VarDomain(:positive, 0.0, Inf, false, NaN)
            for u0 in (0.0, -1.0, 1.0, 3.0)
                _, ok = _ss_1d_newton!(ws, d_pos, u0)
                ok && return true
            end
        end
    end

    # 3. Domain-respecting bracket scan + safeguarded secant/bisection fallback
    grid = if !d.is_log && d.kind === :unit
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        hi = isfinite(d.upper) ? min(1.0, d.upper) : 1.0
        span = hi > lo ? (hi - lo) : 1.0
        Float64[lo + span * t for t in (1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0 - 1e-5)]
    elseif !d.is_log && d.kind === :positive
        lo = isfinite(d.lower) ? max(0.0, d.lower) : 0.0
        Float64[lo + t for t in (1e-8, 1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 25.0, 100.0, 1e3, 1e5)]
    else
        Float64[-1e4, -1e3, -100.0, -10.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1e3, 1e4]
    end

    prev_x = NaN
    prev_f = NaN
    for gx in grid
        _domain_point_ok(d, gx) || continue
        gf = _ss_1d_eval_f(ws, gx)
        isfinite(gf) || continue
        if abs(gf) <= tol && _ss_1d_accept_and_commit!(ws, gx)
            return true
        end
        if isfinite(prev_f) && sign(gf) != sign(prev_f)
            a, fa = prev_x, prev_f
            b, fb = gx, gf
            for _ in 1:100
                mid = 0.5 * (a + b)
                c = if abs(fb - fa) > 1e-15
                    s = b - fb * (b - a) / (fb - fa)
                    (min(a, b) < s < max(a, b)) ? s : mid
                else
                    mid
                end
                fc = _ss_1d_eval_f(ws, c)
                if !isfinite(fc)
                    c = mid
                    fc = _ss_1d_eval_f(ws, c)
                    isfinite(fc) || break
                end
                if abs(fc) <= tol && _ss_1d_accept_and_commit!(ws, c)
                    return true
                end
                if sign(fc) == sign(fa)
                    a, fa = c, fc
                else
                    b, fb = c, fc
                end
                if abs(b - a) <= 1e-14 * (1.0 + abs(c))
                    _ss_1d_accept_and_commit!(ws, c) && return true
                    break
                end
            end
        end
        prev_x = gx
        prev_f = gf
    end
    return false
end

struct _SSTearADCore{KSLV<:Union{Nothing,TapeKernel}}
    y_work::Vector{Float64}
    tear_vars::Vector{Int}
    m::Int
    ny::Int
    k_res::TapeKernel
    k_slv::KSLV
    slave_vars::Vector{Int}
    has_slaves::Bool
    colors::Vector{Int}
    θ_full::Vector{Float64}
    n_regs_blk::Int
end

function _ss_tear_eval_ad(core::_SSTearADCore, x::AbstractVector{D}) where {D<:Real}
    ny = core.ny
    m = core.m
    yd = Vector{D}(undef, ny)
    y_work = core.y_work
    @inbounds for i in 1:ny
        yd[i] = D(y_work[i])
    end
    tear_vars = core.tear_vars
    @inbounds for j in 1:m
        yd[tear_vars[j]] = x[j]
    end
    regs_d = Vector{D}(undef, core.n_regs_blk)
    if core.has_slaves
        _eval_ssa_tape!(yd, core.k_slv, core.slave_vars, core.θ_full;
                        regs=regs_d, ε0=_EMPTY_FLOAT64_VEC)
    end
    F_d = Vector{D}(undef, m)
    residual!(F_d, core.k_res, yd, yd, yd, _EMPTY_FLOAT64_VEC, core.θ_full; regs=regs_d)
    return F_d
end

struct _SSTearWorkspace{KSLV<:Union{Nothing,TapeKernel}, OC}
    ad_core::_SSTearADCore{KSLV}
    y_work::Vector{Float64}
    y_tmp::Vector{Float64}
    tear_vars::Vector{Int}
    m::Int
    k_res::TapeKernel
    k_slv::KSLV
    slave_vars::Vector{Int}
    has_slaves::Bool
    S_sub::BitMatrix
    colors::Vector{Int}
    n_colors::Int
    use_colored::Bool
    domains::Vector{VarDomain}
    tear_domains::Vector{VarDomain}
    θ_full::Vector{Float64}
    tol::Float64
    regs_f::Vector{Float64}
    F_chk_blk::Vector{Float64}
    t_zeros::Vector{Float64}
    J_comp::Matrix{Float64}
    orig_checker::OC
end

function _ss_tear_eval!(ws::_SSTearWorkspace, F::AbstractVector{Float64}, x::AbstractVector{Float64})
    y_tmp = ws.y_tmp
    tear_vars = ws.tear_vars
    @inbounds for j in 1:ws.m
        y_tmp[tear_vars[j]] = x[j]
    end
    if ws.has_slaves
        _eval_ssa_tape!(y_tmp, ws.k_slv, ws.slave_vars, ws.θ_full;
                        regs=ws.regs_f, ε0=_EMPTY_FLOAT64_VEC)
    end
    residual!(F, ws.k_res, y_tmp, y_tmp, y_tmp, _EMPTY_FLOAT64_VEC, ws.θ_full; regs=ws.regs_f)
    return F
end

function _ss_tear_accept_and_commit!(ws::_SSTearWorkspace, x_sol::Vector{Float64})::Bool
    m = ws.m
    tear_domains = ws.tear_domains
    @inbounds for j in 1:m
        _domain_point_ok(tear_domains[j], x_sol[j]) || return false
    end
    ok_ev = try
        _ss_tear_eval!(ws, ws.F_chk_blk, x_sol)
        all(isfinite, ws.F_chk_blk)
    catch e
        (e isa DomainError || e isa InexactError) ? false : rethrow(e)
    end
    ok_ev || return false
    maximum(abs, ws.F_chk_blk) <= ws.tol || return false
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            _domain_point_ok(ws.domains[sv], ws.y_tmp[sv]) || return false
        end
    end
    if ws.orig_checker !== nothing && !ws.orig_checker(ws.y_tmp)
        return false
    end
    @inbounds for j in 1:m
        ws.y_work[ws.tear_vars[j]] = x_sol[j]
    end
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            ws.y_work[sv] = ws.y_tmp[sv]
        end
    end
    return true
end

struct _SSTearNativeRes{W<:_SSTearWorkspace} <: Function
    ws::W
end
@inline (f::_SSTearNativeRes)(F::AbstractVector{Float64}, x::AbstractVector{Float64}) =
    _ss_tear_eval!(f.ws, F, x)

struct _SSTearNativeCheck{W<:_SSTearWorkspace} <: Function
    ws::W
end
function (chk::_SSTearNativeCheck)(xv::Vector{Float64})::Bool
    ws = chk.ws
    @inbounds for j in 1:ws.m
        _domain_point_ok(ws.tear_domains[j], xv[j]) || return false
    end
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            _domain_point_ok(ws.domains[sv], ws.y_tmp[sv]) || return false
        end
    end
    return true
end

struct _SSTearNativeDenseAD{KSLV<:Union{Nothing,TapeKernel}} <: Function
    core::_SSTearADCore{KSLV}
end
@inline (f::_SSTearNativeDenseAD)(x::AbstractVector) = _ss_tear_eval_ad(f.core, x)

struct _SSTearNativeColoredAD{KSLV<:Union{Nothing,TapeKernel}} <: Function
    core::_SSTearADCore{KSLV}
    x_ad_ref::Vector{Float64}
end
function (f::_SSTearNativeColoredAD)(t::AbstractVector)
    D = eltype(t)
    m = f.core.m
    colors = f.core.colors
    xref = f.x_ad_ref
    xd = Vector{D}(undef, m)
    @inbounds for j in 1:m
        c = colors[j]
        xd[j] = c == 0 ? D(xref[j]) : xref[j] + t[c]
    end
    return _ss_tear_eval_ad(f.core, xd)
end

struct _SSTearNativeJac{W<:_SSTearWorkspace, KSLV<:Union{Nothing,TapeKernel}, CCol, CDen} <: Function
    ws::W
    f_col::_SSTearNativeColoredAD{KSLV}
    f_den::_SSTearNativeDenseAD{KSLV}
    cfg_col::CCol
    cfg_den::CDen
end
function (jf::_SSTearNativeJac)(J::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    ws = jf.ws
    if ws.use_colored && jf.cfg_col !== nothing
        copyto!(jf.f_col.x_ad_ref, x)
        ForwardDiff.jacobian!(ws.J_comp, jf.f_col, ws.t_zeros, jf.cfg_col)
        fill!(J, 0.0)
        m = ws.m
        colors = ws.colors
        S_sub = ws.S_sub
        J_comp = ws.J_comp
        @inbounds for j in 1:m
            c = colors[j]
            c == 0 && continue
            for i in 1:m
                S_sub[i, j] && (J[i, j] = J_comp[i, c])
            end
        end
    elseif jf.cfg_den !== nothing
        ForwardDiff.jacobian!(J, jf.f_den, x, jf.cfg_den)
    end
    return J
end

function _ss_tear_make_native_bundle(ws::_SSTearWorkspace{KSLV}) where {KSLV}
    x_ad_ref = Vector{Float64}(undef, ws.m)
    f_col = _SSTearNativeColoredAD{KSLV}(ws.ad_core, x_ad_ref)
    f_den = _SSTearNativeDenseAD{KSLV}(ws.ad_core)
    cfg_col = ws.use_colored ? ForwardDiff.JacobianConfig(f_col, ws.t_zeros) : nothing
    cfg_den = !ws.use_colored ? ForwardDiff.JacobianConfig(f_den, x_ad_ref) : nothing
    f_res = _SSTearNativeRes(ws)
    j_nat = _SSTearNativeJac(ws, f_col, f_den, cfg_col, cfg_den)
    chk_nat = _SSTearNativeCheck(ws)
    return (f_res, j_nat, chk_nat)
end

struct _SSTearTransRes{W<:_SSTearWorkspace} <: Function
    ws::W
    doms::Vector{VarDomain}
    x_buf::Vector{Float64}
end
function (f::_SSTearTransRes)(F::AbstractVector{Float64}, u::AbstractVector{Float64})
    @inbounds for j in 1:f.ws.m
        f.x_buf[j] = _u_to_x_scalar(f.doms[j], u[j])
    end
    return _ss_tear_eval!(f.ws, F, f.x_buf)
end

struct _SSTearTransCheck{W<:_SSTearWorkspace} <: Function
    ws::W
    x_buf::Vector{Float64}
end
function (chk::_SSTearTransCheck)(::Vector{Float64})::Bool
    ws = chk.ws
    @inbounds for j in 1:ws.m
        _domain_point_ok(ws.tear_domains[j], chk.x_buf[j]) || return false
    end
    if ws.has_slaves
        @inbounds for sv in ws.slave_vars
            _domain_point_ok(ws.domains[sv], ws.y_tmp[sv]) || return false
        end
    end
    return true
end

struct _SSTearTransDenseAD{KSLV<:Union{Nothing,TapeKernel}} <: Function
    core::_SSTearADCore{KSLV}
    doms::Vector{VarDomain}
end
function (f::_SSTearTransDenseAD)(uv::AbstractVector)
    D = eltype(uv)
    m = f.core.m
    doms = f.doms
    xd = Vector{D}(undef, m)
    @inbounds for j in 1:m
        xd[j] = _u_to_x_scalar(doms[j], uv[j])
    end
    return _ss_tear_eval_ad(f.core, xd)
end

struct _SSTearTransColoredAD{KSLV<:Union{Nothing,TapeKernel}} <: Function
    core::_SSTearADCore{KSLV}
    doms::Vector{VarDomain}
    u_ad_ref::Vector{Float64}
end
function (f::_SSTearTransColoredAD)(t::AbstractVector)
    D = eltype(t)
    m = f.core.m
    colors = f.core.colors
    doms = f.doms
    uref = f.u_ad_ref
    xd = Vector{D}(undef, m)
    @inbounds for j in 1:m
        c = colors[j]
        dj = doms[j]
        xd[j] = c == 0 ? D(_u_to_x_scalar(dj, uref[j])) : _u_to_x_scalar(dj, uref[j] + t[c])
    end
    return _ss_tear_eval_ad(f.core, xd)
end

struct _SSTearTransJac{W<:_SSTearWorkspace, KSLV<:Union{Nothing,TapeKernel}, CCol, CDen} <: Function
    ws::W
    f_col::_SSTearTransColoredAD{KSLV}
    f_den::_SSTearTransDenseAD{KSLV}
    cfg_col::CCol
    cfg_den::CDen
end
function (jf::_SSTearTransJac)(J::AbstractMatrix{Float64}, u::AbstractVector{Float64})
    ws = jf.ws
    if ws.use_colored && jf.cfg_col !== nothing
        copyto!(jf.f_col.u_ad_ref, u)
        ForwardDiff.jacobian!(ws.J_comp, jf.f_col, ws.t_zeros, jf.cfg_col)
        fill!(J, 0.0)
        m = ws.m
        colors = ws.colors
        S_sub = ws.S_sub
        J_comp = ws.J_comp
        @inbounds for j in 1:m
            c = colors[j]
            c == 0 && continue
            for i in 1:m
                S_sub[i, j] && (J[i, j] = J_comp[i, c])
            end
        end
    elseif jf.cfg_den !== nothing
        ForwardDiff.jacobian!(J, jf.f_den, u, jf.cfg_den)
    end
    return J
end

function _ss_tear_make_trans_bundle(ws::_SSTearWorkspace{KSLV}, doms::Vector{VarDomain}) where {KSLV}
    x_buf = Vector{Float64}(undef, ws.m)
    u_ad_ref = Vector{Float64}(undef, ws.m)
    f_u = _SSTearTransRes(ws, doms, x_buf)
    chk_u = _SSTearTransCheck(ws, x_buf)
    f_col = _SSTearTransColoredAD{KSLV}(ws.ad_core, doms, u_ad_ref)
    f_den = _SSTearTransDenseAD{KSLV}(ws.ad_core, doms)
    cfg_col = ws.use_colored ? ForwardDiff.JacobianConfig(f_col, ws.t_zeros) : nothing
    cfg_den = !ws.use_colored ? ForwardDiff.JacobianConfig(f_den, u_ad_ref) : nothing
    j_u = _SSTearTransJac(ws, f_col, f_den, cfg_col, cfg_den)
    return (f_u, j_u, chk_u)
end

function _ss_tear_u_to_x_vec(doms::Vector{VarDomain}, u::AbstractVector{Float64}, m::Int)::Vector{Float64}
    xc = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        xc[j] = _u_to_x_scalar(doms[j], u[j])
    end
    return xc
end

function _ss_tear_x_to_u_vec(doms::Vector{VarDomain}, xs::Vector{Float64}, m::Int)::Vector{Float64}
    uc = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        uc[j] = _x_to_u_scalar(doms[j], xs[j])
    end
    return uc
end

function _ss_tear_make_start(
    tear_domains::Vector{VarDomain},
    pos_s::Float64,
    unit_s::Float64,
    free_s::Float64,
)::Vector{Float64}
    m = length(tear_domains)
    xs = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        dj = tear_domains[j]
        xs[j] = if dj.is_log
            log(pos_s)
        elseif dj.kind === :unit
            unit_s
        elseif dj.kind === :positive
            pos_s
        else
            free_s
        end
    end
    return xs
end

function _ss_has_transformed_domain(doms::Vector{VarDomain})::Bool
    @inbounds for d in doms
        (!d.is_log && d.kind !== :free) && return true
    end
    return false
end

function _ss_has_free_unlogged_domain(doms::Vector{VarDomain})::Bool
    @inbounds for d in doms
        (!d.is_log && d.kind === :free) && return true
    end
    return false
end

function _ss_valid_colors(colors::Vector{Int}, n_colors::Int)::Bool
    @inbounds for c in colors
        (0 <= c <= n_colors) || return false
    end
    return true
end

function _ss_contains_vec(list::Vector{Vector{Float64}}, v::Vector{Float64})::Bool
    for x in list
        x == v && return true
    end
    return false
end

function _ss_tear_run_transformed!(
    ws::_SSTearWorkspace,
    doms::Vector{VarDomain},
    bundle,
    u_candidates::Vector{Vector{Float64}};
    newton_only::Bool=false,
    dogleg_only::Bool=false,
    equilibrate::Bool=false,
    lm_only::Bool=false,
    dl_maxiters::Int=150,
)
    m = ws.m
    tol = ws.tol
    isempty(u_candidates) && return (false, zeros(Float64, m), Inf)
    f_u, j_u, chk_u = bundle

    best_u = u_candidates[1]
    best_rn = Inf
    F_probe = Vector{Float64}(undef, m)
    for u0 in u_candidates
        _safe_eval_residual!(f_u, F_probe, u0) || continue
        rn0 = maximum(abs, F_probe)
        if rn0 <= tol
            x_cand = _ss_tear_u_to_x_vec(doms, u0, m)
            _ss_tear_accept_and_commit!(ws, x_cand) && return (true, u0, rn0)
        end

        u_for_dl = u0
        rn_for_dl = rn0
        if !dogleg_only && !lm_only
            u_nt, rn_nt, ok_nt = _solve_ss_damped_newton(
                f_u, j_u, u0, tol;
                maxiters=40, max_step=8.0, equilibrate=equilibrate, check_state=chk_u,
            )
            if ok_nt
                x_cand = _ss_tear_u_to_x_vec(doms, u_nt, m)
                _ss_tear_accept_and_commit!(ws, x_cand) && return (true, u_nt, rn_nt)
            end
            if isfinite(rn_nt) && rn_nt < best_rn
                best_rn = rn_nt
                best_u = u_nt
            end
            if isfinite(rn_nt) && rn_nt < rn_for_dl
                u_for_dl = u_nt
                rn_for_dl = rn_nt
            end
        end
        newton_only && continue

        # Row-equilibrated Marquardt LM (primary for lm_only or multi-scale m > 8)
        if lm_only || m > 8
            u_lm, rn_lm, ok_lm = _solve_ss_lm_polish(
                f_u, j_u, u_for_dl, tol;
                maxiters=55, max_step=8.0, check_state=chk_u,
            )
            if ok_lm
                x_cand = _ss_tear_u_to_x_vec(doms, u_lm, m)
                _ss_tear_accept_and_commit!(ws, x_cand) && return (true, u_lm, rn_lm)
            end
            if isfinite(rn_lm) && rn_lm < best_rn
                best_rn = rn_lm
                best_u = u_lm
            end
            if isfinite(rn_lm) && rn_lm < rn_for_dl
                u_for_dl = u_lm
                rn_for_dl = rn_lm
            end
            lm_only && continue
        end

        res_u = _solve_nonlinear_dogleg(f_u, u_for_dl; jac! = j_u, abstol=tol, maxiters=dl_maxiters)
        if res_u.converged
            x_cand = _ss_tear_u_to_x_vec(doms, res_u.u, m)
            _ss_tear_accept_and_commit!(ws, x_cand) && return (true, res_u.u, res_u.resnorm)
        end
        if res_u.resnorm < best_rn
            best_rn = res_u.resnorm
            best_u = res_u.u
        end
        if isfinite(res_u.resnorm) && res_u.resnorm < 10.0
            u_pol, _, ok_pol = _solve_ss_lm_polish(
                f_u, j_u, res_u.u, tol;
                maxiters=45, max_step=8.0, check_state=chk_u,
            )
            if ok_pol
                x_cand = _ss_tear_u_to_x_vec(doms, u_pol, m)
                _ss_tear_accept_and_commit!(ws, x_cand) && return (true, u_pol, 0.0)
            end
        end
    end
    return (false, best_u, best_rn)
end

"""Type-specialized multi-strategy solver for coupled `:torn_nonlinear` blocks (`m >= 2`)."""
function _solve_ss_step_nd_typed!(
    y_work::Vector{Float64},
    tear_vars::Vector{Int},
    k_res::TapeKernel,
    k_slv::KSLV,
    slave_vars::Vector{Int},
    S_sub::BitMatrix,
    colors::Vector{Int},
    n_colors::Int,
    domains::Vector{VarDomain},
    θ_full::Vector{Float64},
    x0_opt::Union{Nothing,Vector{Float64}},
    prefer_initial_guess::Bool,
    tol::Float64,
    regs::Vector{Float64};
    orig_checker::OC=nothing,
)::Bool where {KSLV<:Union{Nothing,TapeKernel}, OC}
    m = length(tear_vars)
    ny = length(y_work)
    m == 0 && return true
    @inbounds for j in 1:m
        (1 <= tear_vars[j] <= ny) || throw(BoundsError(y_work, tear_vars[j]))
    end
    has_slaves = (KSLV !== Nothing) && !isempty(slave_vars)
    if has_slaves
        @inbounds for sv in slave_vars
            (1 <= sv <= ny) || throw(BoundsError(y_work, sv))
        end
    end

    tear_domains = Vector{VarDomain}(undef, m)
    @inbounds for j in 1:m
        tear_domains[j] = domains[tear_vars[j]]
    end
    has_transformed = _ss_has_transformed_domain(tear_domains)
    use_colored = (m > 8) && size(S_sub) == (m, m) && length(colors) == m && (0 < n_colors < m) &&
                  _ss_valid_colors(colors, n_colors)

    y_tmp = copy(y_work)
    F_chk_blk = Vector{Float64}(undef, m)
    n_regs_blk = max(k_res.n_regs, KSLV === Nothing ? 0 : k_slv.n_regs)
    regs_f = length(regs) >= n_regs_blk ? regs : Vector{Float64}(undef, n_regs_blk)
    t_zeros = use_colored ? zeros(Float64, n_colors) : _EMPTY_FLOAT64_VEC
    J_comp = use_colored ? Matrix{Float64}(undef, m, n_colors) : Matrix{Float64}(undef, 0, 0)

    ad_core = _SSTearADCore{KSLV}(
        y_work, tear_vars, m, ny, k_res, k_slv, slave_vars, has_slaves,
        colors, θ_full, n_regs_blk,
    )
    ws = _SSTearWorkspace{KSLV,OC}(
        ad_core, y_work, y_tmp, tear_vars, m, k_res, k_slv, slave_vars, has_slaves,
        S_sub, colors, n_colors, use_colored, domains, tear_domains,
        θ_full, tol, regs_f, F_chk_blk, t_zeros, J_comp, orig_checker,
    )

    # Initial domain-interior starting vector
    x_start = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        vi = tear_vars[j]
        dj = tear_domains[j]
        if prefer_initial_guess && x0_opt !== nothing && _domain_point_ok(dj, x0_opt[vi])
            x_start[j] = x0_opt[vi]
        else
            x_start[j] = _domain_interior_start(dj)
        end
    end

    # Fast zero-AD check when x_start is already a steady state (common on warm starts / parameter sweeps)
    F_try = Vector{Float64}(undef, m)
    start_eval_ok = try
        _ss_tear_eval!(ws, F_try, x_start)
        all(isfinite, F_try)
    catch e
        (e isa DomainError || e isa InexactError) ? false : rethrow(e)
    end
    if start_eval_ok && maximum(abs, F_try) <= tol && _ss_tear_accept_and_commit!(ws, x_start)
        return true
    end

    eval_tear, jac_native, chk_native = _ss_tear_make_native_bundle(ws)

    # Strategy 1: Fast 1-step linear / Newton check from x_start
    if start_eval_ok
        J_try = Matrix{Float64}(undef, m, m)
        try
            jac_native(J_try, x_start)
            if all(isfinite, J_try)
                FJ = lu!(J_try; check=false)
                if issuccess(FJ)
                    x_lin = x_start .- (FJ \ F_try)
                    if all(isfinite, x_lin) && _ss_tear_accept_and_commit!(ws, x_lin)
                        return true
                    end
                end
            end
        catch e
            (e isa DomainError || e isa InexactError) || rethrow(e)
        end
    end

    best_nat_x = x_start
    best_nat_rn = Inf

    x_pos1 = _ss_tear_make_start(tear_domains, 1.0, 0.35, 1.0)
    x_pos05 = _ss_tear_make_start(tear_domains, 0.5, 0.35, 0.5)
    x_pos2 = _ss_tear_make_start(tear_domains, 2.0, 0.35, 2.0)
    x_pos03 = _ss_tear_make_start(tear_domains, 0.3, 0.3, 0.3)
    x_pos01 = _ss_tear_make_start(tear_domains, 0.1, 0.2, 0.1)

    # Strategy 2a: Fast native damped Newton sweep FIRST — row-equilibrated (gnss_2010 ~1.8 ms,
    # nawm_2008) followed by plain unscaled (sw07_nonlinear ~80 µs) before transformed/LM/Dogleg sweeps.
    nat_fast_starts = Vector{Float64}[x_start]
    if !prefer_initial_guess
        for xc in (x_pos1, x_pos05, x_pos2)
            _ss_contains_vec(nat_fast_starts, xc) || push!(nat_fast_starts, xc)
        end
    end
    for equil in (true, false)
        for xs_cand in nat_fast_starts
            x_nt, rn_nt, ok_nt = _solve_ss_damped_newton(
                eval_tear, jac_native, xs_cand, tol;
                maxiters=55, equilibrate=equil, check_state=chk_native,
            )
            ok_nt && _ss_tear_accept_and_commit!(ws, x_nt) && return true
            if isfinite(rn_nt) && rn_nt < best_nat_rn
                best_nat_rn = rn_nt
                best_nat_x = x_nt
            end
        end
    end

    if !has_transformed
        if !prefer_initial_guess
            for xs_alt in (x_pos03, x_pos01, zeros(Float64, m))
                _ss_contains_vec(nat_fast_starts, xs_alt) && continue
                x_na, rn_na, ok_na = _solve_ss_damped_newton(
                    eval_tear, jac_native, xs_alt, tol;
                    maxiters=35, equilibrate=false, check_state=chk_native,
                )
                ok_na && _ss_tear_accept_and_commit!(ws, x_na) && return true
                if isfinite(rn_na) && rn_na < best_nat_rn
                    best_nat_rn = rn_na
                    best_nat_x = x_na
                end
            end
        end
        if m > 8
            x_lm, rn_lm, ok_lm = _solve_ss_lm_polish(
                eval_tear, jac_native, isfinite(best_nat_rn) ? best_nat_x : x_start, tol;
                maxiters=55, check_state=chk_native,
            )
            ok_lm && _ss_tear_accept_and_commit!(ws, x_lm) && return true
            if isfinite(rn_lm) && rn_lm < best_nat_rn
                best_nat_rn = rn_lm
                best_nat_x = x_lm
            end
        end
        res_n = _solve_nonlinear_dogleg(eval_tear, isfinite(best_nat_rn) ? best_nat_x : x_start;
                                        jac! = jac_native, abstol=tol, maxiters=150)
        if res_n.converged && _ss_tear_accept_and_commit!(ws, res_n.u)
            return true
        end
        if res_n.resnorm < best_nat_rn
            best_nat_rn = res_n.resnorm
            best_nat_x = res_n.u
        end
        if isfinite(res_n.resnorm) && res_n.resnorm < 10.0
            x_pol, _, ok_pol = _solve_ss_lm_polish(
                eval_tear, jac_native, res_n.u, tol; maxiters=45, check_state=chk_native
            )
            ok_pol && _ss_tear_accept_and_commit!(ws, x_pol) && return true
        end
    end

    if has_transformed
        trans_bundle = _ss_tear_make_trans_bundle(ws, tear_domains)
        u0_start = _ss_tear_x_to_u_vec(tear_domains, x_start, m)
        fast_u_cands = Vector{Float64}[u0_start]
        for xs in (x_pos1, x_pos05, x_pos03, x_pos01)
            uc = _ss_tear_x_to_u_vec(tear_domains, xs, m)
            _ss_contains_vec(fast_u_cands, uc) || push!(fast_u_cands, uc)
        end

        # Strategy 2b: Fast domain-transformed damped Newton across (dom_init, all_1.0, all_0.5, all_0.3, all_0.1)
        # BEFORE any expensive Dogleg/LM retries (e.g. gnss_2010 all_0.5 in ~30 iters / < 1 ms)
        ok_tr_nt, best_u, best_u_rn = _ss_tear_run_transformed!(
            ws, tear_domains, trans_bundle, fast_u_cands; newton_only=true, equilibrate=false
        )
        ok_tr_nt && return true

        # For multi-scale blocks (m > 8), try row-equilibrated damped Newton + Marquardt LM before Dogleg
        if m > 8
            eq_u_cands = Vector{Float64}[u0_start]
            if isfinite(best_u_rn) && best_u != u0_start
                pushfirst!(eq_u_cands, best_u)
            end
            for uc in fast_u_cands
                length(eq_u_cands) >= 3 && break
                _ss_contains_vec(eq_u_cands, uc) || push!(eq_u_cands, uc)
            end
            ok_eq_nt, best_u_eq, best_u_eq_rn = _ss_tear_run_transformed!(
                ws, tear_domains, trans_bundle, eq_u_cands; newton_only=true, equilibrate=true
            )
            ok_eq_nt && return true
            if best_u_eq_rn < best_u_rn
                best_u = best_u_eq
                best_u_rn = best_u_eq_rn
            end

            lm_u_cands = isfinite(best_u_rn) ? Vector{Float64}[best_u] : Vector{Float64}[u0_start]
            for uc in fast_u_cands
                length(lm_u_cands) >= 3 && break
                _ss_contains_vec(lm_u_cands, uc) || push!(lm_u_cands, uc)
            end
            ok_lm, best_u_lm, best_u_lm_rn = _ss_tear_run_transformed!(
                ws, tear_domains, trans_bundle, lm_u_cands; lm_only=true
            )
            ok_lm && return true
            if best_u_lm_rn < best_u_rn
                best_u = best_u_lm
                best_u_rn = best_u_lm_rn
            end
        end

        # Strategy 2c: Fast damped Newton sweep across extended scaled starts BEFORE Dogleg-TR
        extra_u = Vector{Float64}[]
        for (pos_s, unit_s, free_s) in (
            (2.0, 0.5, 0.0),
            (0.5, 0.25, 0.0),
            (5.0, 0.35, 1.0),
            (0.2, 0.65, 0.0),
            (10.0, 0.35, 0.5),
            (0.05, 0.5, 0.05),
            (50.0, 0.35, 0.0),
        )
            uc = _ss_tear_x_to_u_vec(tear_domains, _ss_tear_make_start(tear_domains, pos_s, unit_s, free_s), m)
            (_ss_contains_vec(fast_u_cands, uc) || _ss_contains_vec(extra_u, uc)) || push!(extra_u, uc)
        end
        ok_ex_nt, best_u_ex, best_u_ex_rn = _ss_tear_run_transformed!(
            ws, tear_domains, trans_bundle, extra_u; newton_only=true, equilibrate=(m > 8)
        )
        ok_ex_nt && return true
        if best_u_ex_rn < best_u_rn
            best_u = best_u_ex
            best_u_rn = best_u_ex_rn
        end

        # Strategy 3: Capped Dogleg-TR + equilibrated LM polish from best transformed & native iterates
        dl_u_cands = Vector{Float64}[]
        isfinite(best_u_rn) && push!(dl_u_cands, best_u)
        _ss_contains_vec(dl_u_cands, u0_start) || push!(dl_u_cands, u0_start)
        for uc in fast_u_cands
            length(dl_u_cands) >= 3 && break
            _ss_contains_vec(dl_u_cands, uc) || push!(dl_u_cands, uc)
        end
        ok_tr_dl, best_u_dl, best_u_dl_rn = _ss_tear_run_transformed!(
            ws, tear_domains, trans_bundle, dl_u_cands; dogleg_only=true, dl_maxiters=150
        )
        ok_tr_dl && return true
        if best_u_dl_rn < best_u_rn
            best_u = best_u_dl
            best_u_rn = best_u_dl_rn
        end

        if m > 8
            x_lm, rn_lm, ok_lm = _solve_ss_lm_polish(
                eval_tear, jac_native, isfinite(best_nat_rn) ? best_nat_x : x_start, tol;
                maxiters=55, check_state=chk_native,
            )
            ok_lm && _ss_tear_accept_and_commit!(ws, x_lm) && return true
            if isfinite(rn_lm) && rn_lm < best_nat_rn
                best_nat_rn = rn_lm
                best_nat_x = x_lm
            end
        end
        res_n = _solve_nonlinear_dogleg(eval_tear, isfinite(best_nat_rn) ? best_nat_x : x_start;
                                        jac! = jac_native, abstol=tol, maxiters=150)
        if res_n.converged && _ss_tear_accept_and_commit!(ws, res_n.u)
            return true
        end
        if res_n.resnorm < best_nat_rn
            best_nat_rn = res_n.resnorm
            best_nat_x = res_n.u
        end

        # Strategy 4: Deterministic seeded log-space perturbations around best point / origin
        start_rng = Random.Xoshiro(0x5eed_a170_0001_0001)
        u_anchor = isfinite(best_u_rn) ? best_u : zeros(Float64, m)
        pert_u = Vector{Float64}[]
        for trial in 1:8
            amp = trial <= 4 ? 0.5 : 1.5
            up = Vector{Float64}(undef, m)
            @inbounds for j in 1:m
                up[j] = u_anchor[j] + amp * randn(start_rng)
            end
            push!(pert_u, up)
        end
        ok_pt_nt, best_pt, best_pt_rn = _ss_tear_run_transformed!(
            ws, tear_domains, trans_bundle, pert_u; newton_only=true, equilibrate=(m > 8)
        )
        ok_pt_nt && return true
        if isfinite(best_pt_rn)
            ok_pt_dl, _, _ = _ss_tear_run_transformed!(
                ws, tear_domains, trans_bundle, Vector{Float64}[best_pt];
                dogleg_only=true, dl_maxiters=150,
            )
            ok_pt_dl && return true
        end
    end

    # Strategy 5: Native multi-start (damped Newton + capped Dogleg-TR) + runtime domain-probe fallback
    for x_alt in (ones(Float64, m), fill(0.5, m), fill(0.3, m), fill(0.1, m), zeros(Float64, m), fill(2.0, m))
        _safe_eval_residual!(eval_tear, F_try, x_alt) || continue
        x_nt, rn_nt, ok_nt = _solve_ss_damped_newton(
            eval_tear, jac_native, x_alt, tol;
            maxiters=35, equilibrate=(m > 8), check_state=chk_native,
        )
        ok_nt && _ss_tear_accept_and_commit!(ws, x_nt) && return true
        if isfinite(rn_nt) && rn_nt < best_nat_rn
            best_nat_rn = rn_nt
            best_nat_x = x_nt
        end
        x_dl0 = (isfinite(rn_nt) && rn_nt < maximum(abs, F_try)) ? x_nt : x_alt
        res_a = _solve_nonlinear_dogleg(eval_tear, x_dl0; jac! = jac_native, abstol=tol, maxiters=150)
        if res_a.converged && _ss_tear_accept_and_commit!(ws, res_a.u)
            return true
        end
        if res_a.resnorm < best_nat_rn
            best_nat_rn = res_a.resnorm
            best_nat_x = res_a.u
        end
    end

    if isfinite(best_nat_rn) && best_nat_rn < 10.0
        x_pol, _, ok_pol = _solve_ss_lm_polish(
            eval_tear, jac_native, best_nat_x, tol; maxiters=50, check_state=chk_native
        )
        ok_pol && _ss_tear_accept_and_commit!(ws, x_pol) && return true
    end

    # Probe whether any :free tear variable actually fails at negative or >1 inputs
    if _ss_has_free_unlogged_domain(tear_domains)
        x_base = _ss_tear_make_start(tear_domains, 0.5, 0.35, 0.5)
        base_ok = _safe_eval_residual!(eval_tear, F_try, x_base)
        if !base_ok
            x_base = _ss_tear_make_start(tear_domains, 0.3, 0.3, 0.3)
            base_ok = _safe_eval_residual!(eval_tear, F_try, x_base)
        end
        if !base_ok
            x_base = _ss_tear_make_start(tear_domains, 1.0, 0.35, 1.0)
            base_ok = _safe_eval_residual!(eval_tear, F_try, x_base)
        end
        if base_ok
            probed_doms = copy(tear_domains)
            x_probe = copy(x_base)
            upgraded = false
            for j in 1:m
                dj = tear_domains[j]
                (dj.is_log || dj.kind !== :free) && continue
                x_probe[j] = -0.5
                neg_ok = _safe_eval_residual!(eval_tear, F_try, x_probe)
                x_probe[j] = 1.5
                hi_ok = _safe_eval_residual!(eval_tear, F_try, x_probe)
                x_probe[j] = x_base[j]
                if !neg_ok && !hi_ok
                    probed_doms[j] = VarDomain(:unit, 0.0, 1.0, false, dj.init)
                    upgraded = true
                elseif !neg_ok
                    probed_doms[j] = VarDomain(:positive, 0.0, Inf, false, dj.init)
                    upgraded = true
                end
            end
            if upgraded
                probed_bundle = _ss_tear_make_trans_bundle(ws, probed_doms)
                u_p0 = _ss_tear_x_to_u_vec(probed_doms, x_base, m)
                ok_pr, _, _ = _ss_tear_run_transformed!(
                    ws, probed_doms, probed_bundle,
                    Vector{Float64}[u_p0, zeros(Float64, m), fill(-0.5, m), fill(-1.2, m)];
                    dl_maxiters=150,
                )
                ok_pr && return true
            end
        end
    end

    # Final deterministic native perturbations
    if !has_transformed
        start_rng = Random.Xoshiro(0x5eed_a170_0002_0002)
        x_anc = isfinite(best_nat_rn) ? best_nat_x : x_start
        for trial in 1:6
            amp = trial <= 3 ? 0.5 : 2.0
            xp = Vector{Float64}(undef, m)
            @inbounds for j in 1:m
                xp[j] = x_anc[j] + amp * randn(start_rng)
            end
            _safe_eval_residual!(eval_tear, F_try, xp) || continue
            x_nt, _, ok_nt = _solve_ss_damped_newton(
                eval_tear, jac_native, xp, tol;
                maxiters=35, equilibrate=(m > 8), check_state=chk_native,
            )
            ok_nt && _ss_tear_accept_and_commit!(ws, x_nt) && return true
            res_p = _solve_nonlinear_dogleg(eval_tear, xp; jac! = jac_native, abstol=tol, maxiters=150)
            if res_p.converged && _ss_tear_accept_and_commit!(ws, res_p.u)
                return true
            end
        end
    end

    return false
end

"""Fallback: compile and solve an untorn SCC block if tearing hit a singularity."""
function _solve_ss_untorn_scc_fallback!(
    y_work::Vector{Float64},
    step::SSBlockStep,
    ce::CompiledEconomy,
    domains::Vector{VarDomain},
    θ_full::Vector{Float64},
    x0_opt::Union{Nothing,Vector{Float64}},
    prefer_initial_guess::Bool,
    tol::Float64,
    regs::Vector{Float64},
)::Bool
    v_blk = step.vars
    e_blk = step.eqs
    k = length(v_blk)
    k == length(e_blk) || return false
    k == 0 && return true

    eqs_ir = ce.lowered_ir.blocks[1].equations
    ny = length(ce.endog)
    np = length(ce.param_index)
    exprs_blk = SymExpr[_collapse_to_ss(residual_expr(eqs_ir[ei])) for ei in e_blk]
    k_full = compile_tape(exprs_blk, ce.endog_index, Dict{Symbol,Int}(), ce.param_index;
                          n_endog=ny, n_exog=0, n_params=np)
    S_full = BitMatrix(ce.sparsity.S_ss[e_blk, v_blk])
    colors_f, n_colors_f = k > 16 ? _greedy_column_coloring(S_full) : (Int[], 0)
    if k == 1
        x_init_val = x0_opt === nothing ? y_work[v_blk[1]] : x0_opt[v_blk[1]]
        return _solve_ss_step_1d_typed!(y_work, v_blk[1], k_full, nothing, Int[],
                                        domains, θ_full, x_init_val,
                                        prefer_initial_guess, tol, regs)
    end
    return _solve_ss_step_nd_typed!(y_work, v_blk, k_full, nothing, Int[],
                                    S_full, colors_f, n_colors_f,
                                    domains, θ_full, x0_opt,
                                    prefer_initial_guess, tol, regs)
end

"""
    _exec_ss_plan(plan, ce, θ_full, x0_opt, tol; prefer_initial_guess=false)
        -> Union{Nothing,Tuple{Vector{Float64},Float64}}

Execute a cached [`CompiledSSPlan`](@ref) with zero tape recompilation, then
validate the resulting steady state against the original unsimplified `ce.kernel`.
Returns `nothing` on any domain error, non-convergence, or residual mismatch so
callers can fall back cleanly.
"""
function _exec_ss_plan(
    plan::CompiledSSPlan,
    ce::CompiledEconomy,
    θ_full::Vector{Float64},
    x0_opt::Union{Nothing,Vector{Float64}},
    tol::Float64;
    prefer_initial_guess::Bool=false,
)
    ny = plan.ny
    ny == 0 && return (Float64[], 0.0)
    domains = plan.domains

    y_work = if x0_opt !== nothing
        copy(x0_opt)
    elseif plan.all_closed_form
        zeros(Float64, ny)
    else
        yw = Vector{Float64}(undef, ny)
        @inbounds for i in 1:ny
            yw[i] = _domain_interior_start(domains[i])
        end
        yw
    end

    regs = Vector{Float64}(undef, max(plan.max_regs, ce.kernel.n_regs))
    blk_tol = min(tol, 1e-11)
    orig_tol = max(tol * 100.0, 1e-8)

    steps = plan.steps
    n_steps = length(steps)
    has_nl_steps = !plan.all_closed_form && any(s -> s.kind === :scalar_1d || s.kind === :torn_nonlinear, steps)
    solved_mask = has_nl_steps ? fill(false, ny) : Bool[]
    step_mask = has_nl_steps ? fill(false, ny) : Bool[]
    F_full_chk = has_nl_steps ? Vector{Float64}(undef, ny) : _EMPTY_FLOAT64_VEC
    y_chk_buf = has_nl_steps ? Vector{Float64}(undef, ny) : _EMPTY_FLOAT64_VEC
    S_ss = ce.sparsity.S_ss

    for sidx in 1:n_steps
        step = steps[sidx]
        skind = step.kind
        if skind === :closed_form_tape
            ok_cf = try
                _eval_ssa_tape!(y_work, step.res_tape, step.vars, θ_full;
                                regs=regs, ε0=_EMPTY_FLOAT64_VEC)
                true
            catch e
                (e isa DomainError || e isa InexactError) ? false : rethrow(e)
            end
            ok_cf || return nothing
            @inbounds for vi in step.vars
                isfinite(y_work[vi]) || return nothing
            end
        elseif skind === :linear_block
            ok_lin = _solve_ss_linear_block!(y_work, step, domains, θ_full, blk_tol, regs)
            if !ok_lin
                ok_lin = _solve_ss_untorn_scc_fallback!(
                    y_work, step, ce, domains, θ_full, x0_opt, prefer_initial_guess, blk_tol, regs
                )
            end
            ok_lin || return nothing
        elseif skind === :scalar_1d
            vi = step.vars[1]
            x_init_val = x0_opt === nothing ? y_work[vi] : x0_opt[vi]
            ok_1d = _solve_ss_step_1d_typed!(
                y_work, vi, step.res_tape, nothing, Int[],
                domains, θ_full, x_init_val, prefer_initial_guess, blk_tol, regs,
            )
            ok_1d || return nothing
        elseif skind === :torn_nonlinear
            # Mid-step original-equation check ONLY when slaves exist and every variable in row ei
            # of ce.sparsity.S_ss is guaranteed ready (solved upstream, in step.vars, or in pure CF tail).
            step_orig_chk = if !isempty(step.slave_vars) && size(S_ss) == (ny, ny)
                tail_cf_only = true
                for tidx in (sidx + 1):n_steps
                    if steps[tidx].kind !== :closed_form_tape
                        tail_cf_only = false
                        break
                    end
                end
                copyto!(step_mask, solved_mask)
                @inbounds for vi in step.vars
                    (1 <= vi <= ny) && (step_mask[vi] = true)
                end
                if tail_cf_only
                    for tidx in (sidx + 1):n_steps
                        @inbounds for vi in steps[tidx].vars
                            (1 <= vi <= ny) && (step_mask[vi] = true)
                        end
                    end
                end
                ceq = Int[]
                for ei in step.eqs
                    (1 <= ei <= ny) || continue
                    all_ready = true
                    @inbounds for j in 1:ny
                        if S_ss[ei, j] && !step_mask[j]
                            all_ready = false
                            break
                        end
                    end
                    all_ready && push!(ceq, ei)
                end
                isempty(ceq) ? nothing : _SSOrigStepChecker(
                    y_chk_buf, F_full_chk, ce, plan, sidx, ceq, tail_cf_only,
                    θ_full, orig_tol, regs,
                )
            else
                nothing
            end

            m = length(step.tear_vars)
            ok_nl = if m == 1
                vi = step.tear_vars[1]
                x_init_val = x0_opt === nothing ? y_work[vi] : x0_opt[vi]
                _solve_ss_step_1d_typed!(
                    y_work, vi, step.res_tape, step.slave_tape, step.slave_vars,
                    domains, θ_full, x_init_val, prefer_initial_guess, blk_tol, regs;
                    orig_checker=step_orig_chk,
                )
            else
                _solve_ss_step_nd_typed!(
                    y_work, step.tear_vars, step.res_tape, step.slave_tape, step.slave_vars,
                    step.S_sub, step.colors, step.n_colors,
                    domains, θ_full, x0_opt, prefer_initial_guess, blk_tol, regs;
                    orig_checker=step_orig_chk,
                )
            end
            if !ok_nl && step.slave_tape !== nothing && !isempty(step.slave_vars)
                ok_nl = _solve_ss_untorn_scc_fallback!(
                    y_work, step, ce, domains, θ_full, x0_opt, prefer_initial_guess, blk_tol, regs
                )
            end
            ok_nl || return nothing
        else
            return nothing
        end

        if has_nl_steps
            @inbounds for vi in step.vars
                solved_mask[vi] = true
            end
        end
    end

    # Mandatory final validation on original unsimplified ce.kernel
    F_chk = Vector{Float64}(undef, ny)
    ok_chk = try
        residual!(F_chk, ce.kernel, y_work, y_work, y_work, plan.ε0, θ_full; regs=regs)
        all(isfinite, F_chk)
    catch e
        (e isa DomainError || e isa InexactError) ? false : rethrow(e)
    end
    ok_chk || return nothing
    rnorm = maximum(abs, F_chk)
    rnorm <= tol && return (y_work, rnorm)

    # Scale-relative IEEE-754 acceptance for stiff equations where 1 ULP of y_j exceeds tol
    # (e.g. exp(s) - V^(1-γ) at V^(-39) ≈ 2.27e6 where 1 ULP of s shifts exp(s) by ~4e-9).
    if rnorm <= SS_RESIDUAL_TOL
        J_sp = _ss_sparse_jacobian(ce, y_work, plan.ε0, θ_full)
        if J_sp !== nothing && size(J_sp) == (ny, ny)
            row_scale = zeros(Float64, ny)
            rows = rowvals(J_sp)
            vals = nonzeros(J_sp)
            @inbounds for j in 1:ny
                yj_scale = max(1.0, abs(y_work[j]))
                for p in nzrange(J_sp, j)
                    row_scale[rows[p]] += abs(vals[p]) * yj_scale
                end
            end
            rel_norm = 0.0
            @inbounds for i in 1:ny
                r_i = abs(F_chk[i]) / max(1.0, row_scale[i])
                r_i > rel_norm && (rel_norm = r_i)
            end
            if isfinite(rel_norm) && rel_norm <= tol
                dom_ok = true
                @inbounds for i in 1:ny
                    if !_domain_point_ok(domains[i], y_work[i])
                        dom_ok = false
                        break
                    end
                end
                dom_ok && return (y_work, rnorm)
            end
        end
    end

    if rnorm <= 1e-3
        r_pol = _ss_sparse_newton_step(ce, y_work, plan.ε0, θ_full, tol; max_steps=6)
        if r_pol !== nothing
            y_pol, rn_pol = r_pol
            # Guard polish against drifting onto a spurious boundary root
            dom_ok = true
            @inbounds for i in 1:ny
                if !_domain_point_ok(domains[i], y_pol[i])
                    dom_ok = false
                    break
                end
            end
            dom_ok && return (y_pol, rn_pol)
        end
    end
    return nothing
end

# Read-only compiler firewall for steady_state(::Economy): keeps pre-linearized
# zero-SS fast path decoupled from multi-block HA and nonlinear root-finding / MadNLP.
function _econ_ss_multi_block(econ::Economy, initial_guess, solver, tol::Real, kwargs)
    return _multi_block_steady_state(econ;
        initial_guess=initial_guess, solver=solver, tol=tol, kwargs...)
end

function _econ_ss_nonlinear(
    econ::Economy, ce, ny::Int, ne::Int, θ_free, θ_full, cals,
    has_noncomp_cons::Bool, has_explicit_solver::Bool,
    initial_guess, solver_sym, constraints, algorithm, validate::Bool, tol::Real,
)
    # Case 1: Analytical @steady_state override covering all original variables (and no @calibrate or constrained solver)
    if isempty(cals) && !has_explicit_solver && !has_noncomp_cons && _ss_override_covers_originals(ce)
        ε0 = zeros(Float64, ne)
        y_ss = _eval_ss_override(ce, θ_full)
        aux_idx = Int[i for i in 1:ny if ce.is_auxiliary[i]]
        if !isempty(aux_idx)
            # Solve auxiliary variables (lags/leads/expectations/multipliers) holding originals fixed
            aux_eq_idx = Int[]
            for (ei, eq) in enumerate(ce.lowered_ir.blocks[1].equations)
                if eq.auxiliary || (eq.label in ce.foc_labels)
                    push!(aux_eq_idx, ei)
                end
            end
            if length(aux_eq_idx) == length(aux_idx)
                y_work = copy(y_ss)
                f_aux! = (F, xa) -> begin
                    @inbounds for (k, ai) in enumerate(aux_idx)
                        y_work[ai] = xa[k]
                    end
                    F_all = residual(ce.kernel, y_work, y_work, y_work, ε0, θ_full)
                    @inbounds for (k, ei) in enumerate(aux_eq_idx)
                        F[k] = F_all[ei]
                    end
                    F
                end
                res_aux = _solve_nonlinear_dogleg(f_aux!, y_ss[aux_idx]; abstol=tol)
                @inbounds for (k, ai) in enumerate(aux_idx)
                    y_ss[ai] = res_aux.u[k]
                end
            else
                # Fallback: polish auxiliary entries on full system with originals fixed via least squares
                res_full = _solve_nonlinear_dogleg(
                    (F, y) -> residual!(F, ce.kernel, y, y, y, ε0, θ_full),
                    y_ss; abstol=tol,
                )
                @inbounds for ai in aux_idx
                    y_ss[ai] = res_full.u[ai]
                end
            end
        end
        F_chk = residual(ce.kernel, y_ss, y_ss, y_ss, ε0, θ_full)
        rnorm = isempty(F_chk) ? 0.0 : maximum(abs, F_chk)
        if validate && (!isfinite(rnorm) || rnorm > SS_RESIDUAL_TOL)
            throw(DSGESolveError(
                "steady_state: analytical @steady_state override failed equilibrium validation " *
                "(‖F‖∞ = $rnorm > $(SS_RESIDUAL_TOL))."))
        end
        return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, rnorm, true, econ)
    end

    # Validate explicit initial_guess early if provided
    x0_user = if initial_guess !== nothing
        length(initial_guess) == ny || throw(DimensionMismatch(
            "steady_state: initial_guess length $(length(initial_guess)) != n_endog $ny."))
        Float64.(initial_guess)
    else
        nothing
    end

    # Case 2: Joint steady-state + @calibrate targeting
    if !isempty(cals)
        x0 = x0_user !== nothing ? x0_user :
             (ce.ss_override_kernel !== nothing ? _eval_ss_override(ce, θ_full) : _default_ss_guess(ce))
        n_cal = length(cals)
        cal_pidx = Int[]
        for cal in cals
            pi = findfirst(==(cal.param), ce.partition.free_params)
            pi === nothing && throw(SpecificationError(
                "@calibrate target parameter `:$(cal.param)` must be a free parameter.";
                context="steady_state"))
            push!(cal_pidx, pi)
        end
        cal_kernel = compile_tape(
            SymExpr[c.expr for c in cals],
            ce.endog_index,
            ce.exog_index,
            ce.param_index;
            n_endog=ny,
            n_exog=ne,
            n_params=length(ce.param_index),
        )
        z0 = vcat(x0, θ_free[cal_pidx])

        function _cal_res_vec(z)
            T = eltype(z)
            yv = @view z[1:ny]
            θf = Vector{T}(θ_free)
            @inbounds for k in 1:n_cal
                θf[cal_pidx[k]] = z[ny + k]
            end
            θfull_z = _build_full_params(ce, θf)
            εz = zeros(T, ne)
            F1 = residual(ce.kernel, yv, yv, yv, εz, θfull_z)
            F2 = residual(cal_kernel, yv, yv, yv, εz, θfull_z)
            return vcat(F1, F2)
        end

        f_cal! = (F, z) -> (F .= _cal_res_vec(z); F)
        j_cal! = (J, z) -> (J .= ForwardDiff.jacobian(_cal_res_vec, z); J)
        res = _solve_nonlinear_dogleg(f_cal!, z0; jac! = j_cal!, abstol=tol)
        if !res.converged
            # Retry with FD fallback if domain hit boundary during AD
            res = _solve_nonlinear_dogleg(f_cal!, z0; abstol=tol)
        end
        y_ss = res.u[1:ny]
        @inbounds for k in 1:n_cal
            θ_free[cal_pidx[k]] = res.u[ny + k]
        end
        rnorm = res.resnorm
        if validate && (!isfinite(rnorm) || rnorm > SS_RESIDUAL_TOL)
            throw(DSGESolveError(
                "steady_state: joint @calibrate steady-state solve did not converge (‖F‖∞ = $rnorm)."))
        end
        return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, rnorm, res.converged, econ)
    end

    # Case 3: Constrained / explicit-solver steady state (box bounds / nonlinear inequalities / extension solvers)
    if has_noncomp_cons || has_explicit_solver
        ε0 = zeros(Float64, ne)
        x0 = x0_user !== nothing ? x0_user :
             (ce.ss_override_kernel !== nothing ? _eval_ss_override(ce, θ_full) : _default_ss_guess(ce))
        cons_dsge = constraints !== nothing ? constraints :
            _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=false)
        if !isempty(cons_dsge) || has_explicit_solver
            tmp_ss = EconomySteadyState(x0, _extract_original_levels(ce, x0), θ_free, Inf, false, econ)
            spec = _economy_to_compiled_spec(econ, tmp_ss; include_steady_state=false)
            spec_ss = compute_steady_state(spec; initial_guess=x0, constraints=cons_dsge,
                                           solver=solver_sym, algorithm=algorithm)
            y_ss = spec_ss.steady_state
            F_chk = residual(ce.kernel, y_ss, y_ss, y_ss, ε0, θ_full)
            rnorm = isempty(F_chk) ? 0.0 : maximum(abs, F_chk)
            return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, rnorm, true, econ)
        end
    end

    # Case 4: Unconstrained Auto-NSSS via cached CompiledSSPlan (symbolic peeling + tearing)
    # with Dulmage-Mendelsohn & monolithic Dogleg-TR fallbacks
    tol_f = Float64(tol)
    y_ss = Float64[]
    rnorm = Inf
    converged = false

    # When the caller passed an explicit initial_guess for a small model, try local Dogleg
    # first to preserve explicit branch selection before symbolic decomposition.
    if x0_user !== nothing && ny <= 40
        ε0_g = zeros(Float64, ne)
        f_g! = (F, y) -> residual!(F, ce.kernel, y, y, y, ε0_g, θ_full)
        j_g! = (J, y) -> (ForwardDiff.jacobian!(J, yv -> residual(ce.kernel, yv, yv, yv, ε0_g, θ_full), y); J)
        res_g = _solve_nonlinear_dogleg(f_g!, x0_user; jac! = j_g!, abstol=tol_f)
        if res_g.converged
            return EconomySteadyState(
                res_g.u, _extract_original_levels(ce, res_g.u), θ_free, res_g.resnorm, true, econ
            )
        end
    end

    plan = _get_or_build_ss_plan(ce)
    if plan.valid
        # Ultra-fast homogeneous zero-steady-state shortcut (symbolically certified, all :free)
        if plan.all_zero_homogeneous && x0_user === nothing && ce.ss_override_kernel === nothing
            y_z = zeros(Float64, ny)
            F_z = Vector{Float64}(undef, ny)
            regs_z = Vector{Float64}(undef, ce.kernel.n_regs)
            ok_z = try
                residual!(F_z, ce.kernel, y_z, y_z, y_z, plan.ε0, θ_full; regs=regs_z)
                all(isfinite, F_z)
            catch e
                (e isa DomainError || e isa InexactError) ? false : rethrow(e)
            end
            if ok_z
                rn_z = isempty(F_z) ? 0.0 : maximum(abs, F_z)
                if rn_z <= tol_f
                    return EconomySteadyState(
                        y_z, _extract_original_levels(plan, ce, y_z), θ_free, rn_z, true, econ
                    )
                end
            end
        end

        x0_plan = x0_user !== nothing ? x0_user :
                  (ce.ss_override_kernel !== nothing ? _eval_ss_override(ce, θ_full) : nothing)
        plan_res = _exec_ss_plan(plan, ce, θ_full, x0_plan, tol_f;
                                 prefer_initial_guess=(x0_user !== nothing))
        if plan_res !== nothing
            y_ss, rnorm = plan_res
            return EconomySteadyState(
                y_ss, _extract_original_levels(plan, ce, y_ss), θ_free, rnorm, true, econ
            )
        end
    end

    # Fallback 1: Legacy Dulmage-Mendelsohn numeric-probe solver
    ε0 = plan.ε0
    x0 = x0_user !== nothing ? x0_user :
         (ce.ss_override_kernel !== nothing ? _eval_ss_override(ce, θ_full) : _default_ss_guess(ce))
    dm_res = _solve_steady_state_dm(ce, x0, ε0, θ_full, tol_f;
                                    prefer_initial_guess=(x0_user !== nothing))
    if dm_res !== nothing
        y_ss, rnorm = dm_res
        converged = true
    end

    # Fallback 2: Monolithic Powell Dogleg-TR
    if !converged
        f_ss! = (F, y) -> residual!(F, ce.kernel, y, y, y, ε0, θ_full)
        j_ss! = (J, y) -> (ForwardDiff.jacobian!(J, yv -> residual(ce.kernel, yv, yv, yv, ε0, θ_full), y); J)
        res = _solve_nonlinear_dogleg(f_ss!, x0; jac! = j_ss!, abstol=tol_f)
        if !res.converged
            # Retry with zeros guess (common for linear deviation models) and safe FD Jacobian
            res0 = _solve_nonlinear_dogleg(f_ss!, zeros(Float64, ny); abstol=tol_f)
            if res0.resnorm < res.resnorm
                res = res0
            end
        end
        y_ss = res.u
        rnorm = res.resnorm
        converged = res.converged
    end

    if validate && (!isfinite(rnorm) || rnorm > SS_RESIDUAL_TOL)
        throw(DSGESolveError(
            "steady_state: numerical solve did not converge for `:$(econ.name)` (‖F‖∞ = $rnorm > $(SS_RESIDUAL_TOL))."))
    end
    return EconomySteadyState(y_ss, _extract_original_levels(plan, ce, y_ss), θ_free, rnorm, converged, econ)
end

const _ECON_SS_DISPATCH = Dict{Symbol,Function}(
    :multi_block => _econ_ss_multi_block,
    :nonlinear   => _econ_ss_nonlinear,
)

@noinline function _steady_state_economy_impl(
    econ::Economy,
    initial_guess,
    solver,
    constraints,
    algorithm,
    validate::Bool,
    tol::Real,
    kwargs,
)
    if _economy_is_multi_block_dag(econ)
        return _ECON_SS_DISPATCH[:multi_block](econ, initial_guess, solver, tol, kwargs)
    end
    solver_sym = solver isa Symbol || solver === nothing ? solver :
        throw(ArgumentError("steady_state: RA residual model expects Symbol solver (:native, :madnlp, :optim, :nlopt, :ipopt, :path, :nonlinearsolve), got $(typeof(solver))."))
    ce = _ensure_compiled(econ)
    ny = length(ce.endog)
    n_eq = length(ce.lowered_ir.blocks[1].equations)
    n_eq == ny || throw(SpecificationError(
        "steady_state: equation count ($n_eq) does not match endogenous variable count ($ny) for `:$(econ.name)`.";
        context="steady_state"))
    ne = length(ce.exog)
    n_free = length(ce.partition.free_params)
    θ_free = ce.param_values[1:n_free]
    θ_full = length(ce.param_values) == length(ce.partition.all_params) ?
             ce.param_values : Float64.(_build_full_params(ce, θ_free))

    cals = ce.lowered_ir.blocks[1].calibrations
    cons_ir = ce.lowered_ir.blocks[1].constraints
    has_noncomp_cons = !isempty(cons_ir) && any(c -> c.kind !== :complementarity, cons_ir)
    has_explicit_solver = (constraints !== nothing && !isempty(constraints)) ||
                          algorithm !== nothing ||
                          (solver_sym !== nothing && solver_sym !== :native)

    # Case 0: Pre-linearized model (`@model Name linear=true`) with no explicit @steady_state, @calibrate, or constrained solver
    if _is_linear_economy(econ) && isempty(cals) && ce.ss_override_kernel === nothing && initial_guess === nothing && !has_explicit_solver && !has_noncomp_cons
        y_ss = zeros(Float64, ny)
        return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, 0.0, true, econ)
    end

    return (_ECON_SS_DISPATCH[:nonlinear](
        econ, ce, ny, ne, θ_free, θ_full, cals,
        has_noncomp_cons, has_explicit_solver,
        initial_guess, solver_sym, constraints, algorithm, validate, tol,
    ))::EconomySteadyState{Float64}
end

"""
    steady_state(econ::Economy; initial_guess=nothing, solver=nothing,
                 constraints=nothing, algorithm=nothing, validate=true,
                 tol=1e-10, kwargs...) -> EconomySteadyState

Compute and validate the deterministic steady state of `econ`.

Supports analytical `@steady_state` overrides validated against `SS_RESIDUAL_TOL`,
joint `@calibrate` parameter targeting, unified `@constraints` via built-in
`MadNLPCore` / `Optim` / `NLopt`, multi-block heterogeneous-agent DAG closing,
and pure-Julia Powell Dogleg Trust-Region with exact `ForwardDiff` Jacobians.

# Arguments
- `econ::Economy`: Compiled structural economy specification.

# Keyword Arguments
- `initial_guess::Union{Nothing,AbstractVector{<:Real}}=nothing`: Optional initial steady-state guess.
- `solver::Union{Nothing,Symbol,AbstractSolver}=nothing`: Solver backend (`:native`, `:madnlp`, `:optim`, `:nlopt`, `:ipopt`, `:path`, `:nonlinearsolve`, or multi-block solver object).
- `constraints=nothing`: Optional additional equilibrium constraints.
- `algorithm=nothing`: Optional solver-specific algorithm forwarded to an extension backend.
- `validate::Bool=true`: Validate analytical or solved steady-state residuals against `tol`.
- `tol::Real=1e-10`: Residual convergence tolerance.

# Returns
- `EconomySteadyState` (or `HASteadyState` for heterogeneous-agent economies): Converged deterministic steady state.

# Throws
- `SpecificationError`: If the equation count does not match the endogenous variable count.
- `DSGESolveError`: If analytical steady-state validation or root finding fails.

# See Also
[`solve`](@ref), [`transition`](@ref), [`Economy`](@ref)
"""
function steady_state(
    econ::Economy;
    initial_guess::Union{Nothing,AbstractVector{<:Real}}=nothing,
    solver::Union{Nothing,Symbol,AbstractSolver}=nothing,
    constraints=nothing,
    algorithm=nothing,
    validate::Bool=true,
    tol::Real=1e-10,
    kwargs...,
)
    return (Base.inferencebarrier(_steady_state_economy_impl))(
        econ, initial_guess, solver, constraints, algorithm, validate, tol, kwargs
    )::Union{EconomySteadyState{Float64},MultiBlockSteadyState}
end

compute_steady_state(econ::Economy; kwargs...) = steady_state(econ; kwargs...)
compute_steady_state(ss::EconomySteadyState; kwargs...) = steady_state(ss.economy; kwargs...)

# =============================================================================
# Exact Implicit Function Theorem Steady-State Parameter Sensitivities
# =============================================================================

"""
    steady_state_sensitivity(econ::Economy, ss::EconomySteadyState=steady_state(econ)) -> Matrix{Float64}

Compute exact steady-state sensitivities ``\\partial y_{\\text{ss}} / \\partial \\theta_{\\text{free}}``
via the Implicit Function Theorem:

```math
\\frac{\\partial y_{\\text{ss}}}{\\partial \\theta} = -(J_{\\text{lag}} + J_{\\text{cur}} + J_{\\text{lead}})^{-1} J_\\theta
```

using single-pass `ForwardDiff` `MacroEconometricModels.kernel_jacobians`.
"""
function steady_state_sensitivity(
    econ::Economy,
    ss::EconomySteadyState=steady_state(econ),
)
    ce = _ensure_compiled(econ)
    ε0 = zeros(Float64, length(ce.exog))
    jacs = kernel_jacobians(ce, ss.values, ε0, ss.params)
    J_y = jacs.J_lag .+ jacs.J_cur .+ jacs.J_lead
    return -(J_y \ jacs.J_param)
end

# =============================================================================
# Zero-eval TapeKernel Adapter: Economy / EconomyIR -> _CompiledSpec{Float64,_NoAgents}
# =============================================================================

function _shock_covariance_from_ce(ce::CompiledEconomy, θ_full::Vector{Float64})
    n_e = length(ce.exog)
    n_e == 0 && return (zeros(Float64, 0, 0), zeros(Float64, 0, 0))
    shocks = ce.lowered_ir.blocks[1].shocks
    stds = Vector{Float64}(undef, n_e)
    for i in 1:n_e
        sh = shocks[i]
        stds[i] = sh.std_param === nothing ? sh.std : θ_full[ce.param_index[sh.std_param]]
        stds[i] >= 0.0 || throw(ArgumentError(
            "shock_covariance: standard deviation for shock `:$(sh.name)` must be non-negative, got $(stds[i])."))
    end
    Sigma = Matrix{Float64}(Diagonal(stds .^ 2))
    for (s1, s2, val) in ce.lowered_ir.shock_correlations
        i1 = ce.exog_index[s1]
        i2 = ce.exog_index[s2]
        rho = val isa SymExpr ? _eval_param_symexpr(val, ce, θ_full) : Float64(val)
        rho = clamp(rho, -1.0, 1.0)
        cov12 = rho * stds[i1] * stds[i2]
        Sigma[i1, i2] = cov12
        Sigma[i2, i1] = cov12
    end
    L = Matrix{Float64}(undef, n_e, n_e)
    if all(>(0.0), stds)
        F_chol = cholesky(Symmetric(Sigma); check=false)
        if issuccess(F_chol)
            L .= Matrix(F_chol.L)
            return (Sigma=Sigma, L=L)
        end
    end
    eig = eigen(Symmetric(Sigma))
    sv = sqrt.(max.(eig.values, 0.0))
    L .= eig.vectors * Diagonal(sv) * eig.vectors'
    return (Sigma=Sigma, L=L)
end

function _rebind_compiled_economy_params(
    ce::CompiledEconomy{TapeKernel},
    θ_full::Vector{Float64},
)::CompiledEconomy{TapeKernel}
    θ_full == ce.param_values && return ce
    return CompiledEconomy{TapeKernel}(
        ce.ir, ce.lowered_ir, ce.original_endog, ce.endog, ce.exog,
        ce.is_auxiliary, ce.scale, ce.forward_indices, ce.max_lag, ce.max_lead,
        ce.partition, ce.sparsity, θ_full, ce.param_index, ce.endog_index,
        ce.exog_index, ce.information, ce.expectation_aux, ce.kernel,
        ce.derived_kernel, ce.derived_target_indices, ce.ss_override_kernel,
        ce.ss_override_var_indices, ce.optimize, ce.foc_labels,
        ce.ss_plan_cache,
    )
end

function _build_comp_binding_regime(
    eq_label::Symbol,
    cc::ConstraintIR,
    ce::CompiledEconomy{TapeKernel},
    θ_full::Vector{Float64},
)::Union{Nothing,_NamedEquation}
    vname = if cc.lhs.kind === :var
        (cc.lhs.val::Tuple{Symbol,Int})[1]
    elseif cc.lhs.kind === :call && cc.lhs.val === :exp && cc.lhs.args[1].kind === :var
        (cc.lhs.args[1].val::Tuple{Symbol,Int})[1]
    else
        nothing
    end
    vname === nothing && return nothing
    vidx = ce.endog_index[vname]
    bval_raw = _eval_param_symexpr(cc.rhs, ce, θ_full)
    is_log_v = cc.lhs.kind === :call && cc.lhs.val === :exp
    bval = _transform_occbin_bound(vname, Float64(bval_raw), is_log_v)
    bind_fn = (y_t, y_lag, y_lead, ε, _θ) -> y_t[vidx] - bval
    bind_ex = Expr(:(=), Expr(:ref, vname, :t), bval)
    return _NamedEquation(eq_label, vname, bind_ex, bind_fn)
end

function _compiled_spec_from_ir(
    ir::EconomyIR,
    ce::CompiledEconomy{TapeKernel},
    θ_free::AbstractVector{<:Real},
    y_ss_in::AbstractVector{<:Real};
    linear::Bool=_is_linear_ir(ir),
    include_steady_state::Bool=true,
    varnames::Union{Nothing,Vector{String}}=nothing,
    bellman_utility=nothing,
    bellman_beta=nothing,
    bellman_consumption::Union{Nothing,Symbol}=nothing,
    bellman_controls::AbstractVector=Symbol[],
)
    ny = length(ce.endog)
    θ_free_f = Float64[Float64(x) for x in θ_free]
    θ_full = Float64.(_build_full_params(ce, θ_free_f))
    ce_bound = _rebind_compiled_economy_params(ce, θ_full)
    _, L_ε = _shock_covariance_from_ce(ce_bound, θ_full)
    L_const = Matrix{Float64}(L_ε)

    eqs_ir = ce_bound.lowered_ir.blocks[1].equations
    named_eqs = Vector{_NamedEquation}(undef, ny)

    comp_by_eq = Dict{Symbol,ConstraintIR}()
    for c in ce_bound.lowered_ir.blocks[1].constraints
        if c.kind === :complementarity && c.target_eq !== nothing
            comp_by_eq[c.target_eq] = c
        end
    end

    for i in 1:ny
        eq_i = eqs_ir[i]
        fn_i = _CompiledEqResidual(ce_bound, i)

        regimes = Dict{Symbol,_NamedEquation}()
        if haskey(comp_by_eq, eq_i.label)
            bind_reg = _build_comp_binding_regime(eq_i.label, comp_by_eq[eq_i.label], ce_bound, θ_full)
            bind_reg !== nothing && (regimes[:binding] = bind_reg)
        end

        has_l = any(@view ce_bound.sparsity.S_lead[i, :])
        timing = _TimingInfo(any(@view ce_bound.sparsity.S_lag[i, :]) ? 1 : 0, has_l ? 1 : 0, has_l)
        ex_i = residual_expr(eq_i)
        named_eqs[i] = _NamedEquation(eq_i.label, eq_i.defines, ex_i, fn_i;
                                      timing=timing, regimes=regimes)
    end

    orig_set = Set{Int}(i for i in eachindex(ce_bound.is_auxiliary) if !ce_bound.is_auxiliary[i])
    ov_set = Set{Int}(ce_bound.ss_override_var_indices)
    ss_fn_use = if ce_bound.ss_override_kernel !== nothing && issubset(orig_set, ov_set)
        let ce_c = ce_bound
            θ_dict -> begin
                n_fr = length(ce_c.partition.free_params)
                θ_fr = Float64[haskey(θ_dict, ce_c.partition.free_params[j]) ?
                               Float64(θ_dict[ce_c.partition.free_params[j]]) :
                               ce_c.param_values[j] for j in 1:n_fr]
                θ_fl = Float64.(_build_full_params(ce_c, θ_fr))
                y_s = _eval_ss_override(ce_c, θ_fl)
                aux_idx = Int[j for j in eachindex(ce_c.is_auxiliary) if ce_c.is_auxiliary[j]]
                if !isempty(aux_idx)
                    ε0 = zeros(Float64, length(ce_c.exog))
                    res_f = _solve_nonlinear_dogleg(
                        (F, y) -> residual!(F, ce_c.kernel, y, y, y, ε0, θ_fl), y_s; abstol=1e-10)
                    @inbounds for ai in aux_idx
                        y_s[ai] = res_f.u[ai]
                    end
                end
                return y_s
            end
        end
    else
        nothing
    end

    p_dict = Dict{Symbol,Float64}(ce_bound.partition.all_params[i] => θ_full[i] for i in eachindex(θ_full))
    y_ss_vec = include_steady_state ? Float64[Float64(x) for x in y_ss_in] : Float64[]
    non_aux_idx = Int[i for i in 1:ny if !eqs_ir[i].auxiliary]
    raw_eqs = (!isempty(ir.blocks) && length(ir.blocks[1].equations) == length(non_aux_idx)) ?
              ir.blocks[1].equations : nothing
    orig_eqs = if raw_eqs !== nothing
        _NamedEquation[
            let neq = named_eqs[non_aux_idx[k]], req = raw_eqs[k]
                _NamedEquation(neq.name, neq.defines, residual_expr(req),
                               neq.residual; timing=neq.timing, regimes=neq.regimes)
            end
            for k in eachindex(non_aux_idx)
        ]
    else
        _NamedEquation[named_eqs[i] for i in non_aux_idx]
    end

    return _CompiledSpec{Float64}(
        copy(ce_bound.endog),
        copy(ce_bound.exog),
        copy(ce_bound.partition.all_params),
        p_dict,
        named_eqs,
        length(ce_bound.forward_indices),
        copy(ce_bound.forward_indices),
        y_ss_vec,
        ss_fn_use;
        original_endog=copy(ce_bound.original_endog),
        original_equations=orig_eqs,
        augmented=any(ce_bound.is_auxiliary),
        max_lag=max(1, ce_bound.max_lag),
        max_lead=max(1, ce_bound.max_lead),
        linear=linear,
        bellman_utility=bellman_utility,
        bellman_beta=bellman_beta,
        bellman_consumption=bellman_consumption,
        bellman_controls=bellman_controls,
        ir=ir,
        shock_L=L_const,
        compiled=ce_bound,
        varnames=varnames,
    )
end

function _economy_to_compiled_spec(
    econ::Economy,
    ss::Union{Nothing,EconomySteadyState}=nothing;
    include_steady_state::Bool=true,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    return _compiled_spec_from_ir(
        econ.ir, ce, ss_use.params, ss_use.values;
        linear=_is_linear_economy(econ),
        include_steady_state=include_steady_state,
    )
end

function _respec_from_ir(spec::_CompiledSpec{T,A}, new_pv) where {T<:AbstractFloat,A<:NamedTuple}
    ir = spec.ir::EconomyIR
    ce_opt = spec.compiled
    if ce_opt === nothing
        ce = compile(ir)
        n_free = length(ce.partition.free_params)
        θ_free = Float64[
            haskey(new_pv, ce.partition.free_params[j]) ?
                Float64(new_pv[ce.partition.free_params[j]]) :
                ce.param_values[j]
            for j in 1:n_free
        ]
        return _compiled_spec_from_ir(
            ir, ce, θ_free, Float64[];
            linear=spec.linear,
            include_steady_state=false,
            varnames=spec.varnames,
            bellman_utility=spec.bellman_utility,
            bellman_beta=spec.bellman_beta,
            bellman_consumption=spec.bellman_consumption,
            bellman_controls=spec.bellman_controls,
        )
    end

    ce = ce_opt::CompiledEconomy{TapeKernel}
    free_p = ce.partition.free_params
    n_free = length(free_p)
    θ_free = Vector{Float64}(undef, n_free)
    @inbounds for j in 1:n_free
        pn = free_p[j]
        θ_free[j] = haskey(new_pv, pn) ? Float64(new_pv[pn]) : ce.param_values[j]
    end
    θ_full = Float64.(_build_full_params(ce, θ_free))
    ce_bound = _rebind_compiled_economy_params(ce, θ_full)
    _, L_ε = _shock_covariance_from_ce(ce_bound, θ_full)
    L_const = Matrix{T}(L_ε)
    all_p = ce_bound.partition.all_params
    p_dict = Dict{Symbol,T}(all_p[i] => T(θ_full[i]) for i in eachindex(θ_full))

    eqs_use = spec.equations
    orig_eqs_use = spec.original_equations
    cons_ir = ce_bound.lowered_ir.blocks[1].constraints
    if !isempty(cons_ir)
        has_comp = false
        for c in cons_ir
            if c.kind === :complementarity && c.target_eq !== nothing
                has_comp = true
                break
            end
        end
        if has_comp
            comp_by_eq = Dict{Symbol,ConstraintIR}()
            for c in cons_ir
                if c.kind === :complementarity && c.target_eq !== nothing
                    comp_by_eq[c.target_eq] = c
                end
            end
            eqs_use = copy(spec.equations)
            for i in eachindex(eqs_use)
                eq_old = eqs_use[i]
                if haskey(comp_by_eq, eq_old.name)
                    bind_reg = _build_comp_binding_regime(eq_old.name, comp_by_eq[eq_old.name], ce_bound, θ_full)
                    if bind_reg !== nothing
                        new_reg = copy(eq_old.regimes)
                        new_reg[:binding] = bind_reg
                        eqs_use[i] = _NamedEquation(eq_old.name, eq_old.defines, eq_old.expr,
                                                    eq_old.residual; timing=eq_old.timing, regimes=new_reg)
                    end
                end
            end
            orig_eqs_use = copy(spec.original_equations)
            for k in eachindex(orig_eqs_use)
                oq_old = orig_eqs_use[k]
                if haskey(comp_by_eq, oq_old.name)
                    bind_reg = _build_comp_binding_regime(oq_old.name, comp_by_eq[oq_old.name], ce_bound, θ_full)
                    if bind_reg !== nothing
                        new_reg = copy(oq_old.regimes)
                        new_reg[:binding] = bind_reg
                        orig_eqs_use[k] = _NamedEquation(oq_old.name, oq_old.defines, oq_old.expr,
                                                         oq_old.residual; timing=oq_old.timing, regimes=new_reg)
                    end
                end
            end
        end
    end

    return _CompiledSpec{T,A}(
        spec.endog, spec.exog, spec.params, p_dict,
        spec.n_endog, spec.n_exog, spec.n_params,
        eqs_use, spec.n_expect, spec.forward_indices,
        spec.original_endog, orig_eqs_use,
        spec.n_original_endog, spec.n_original_eq,
        spec.augmented, spec.max_lag, spec.max_lead, spec.linear,
        spec.ss_fn, T[], spec.varnames,
        spec.bellman_utility, spec.bellman_beta,
        spec.bellman_consumption, spec.bellman_controls,
        spec.agents, ir, L_const, ce_bound,
    )
end

"""
    update_params(econ::Economy, updates::AbstractDict{Symbol,<:Real}) -> Economy
    update_params(econ::Economy, pairs::Pair{Symbol,<:Real}...) -> Economy
    update_params(econ::Economy; kwargs...) -> Economy

Return a freshly compiled copy of `econ` with updated free parameter values
(automatically recomputing all `:=` derived parameters and shock covariances).
"""
function update_params(econ::Economy, updates::AbstractDict{Symbol,<:Real})
    upd = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in updates)
    new_blocks = AbstractBlock[]
    new_blk_irs = BlockIR[]
    for blk in econ.blocks
        if blk isa EquationBlock
            bir = blk.ir
            new_ps = ParameterDecl[
                (p.derived_expr === nothing && haskey(upd, p.name)) ?
                    ParameterDecl(p.name, upd[p.name]; bounds=p.bounds, role=p.role, description=p.description) :
                    p
                for p in bir.parameters
            ]
            new_bir = BlockIR(
                bir.name;
                inputs=copy(bir.inputs), outputs=copy(bir.outputs),
                parameters=new_ps, variables=copy(bir.variables),
                shocks=copy(bir.shocks), information=copy(bir.information),
                equations=copy(bir.equations), constraints=copy(bir.constraints),
                steady_state_exprs=copy(bir.steady_state_exprs),
                calibrations=copy(bir.calibrations), optimize=bir.optimize,
            )
            push!(new_blocks, EquationBlock(new_bir, blk.kernel_cache))
            push!(new_blk_irs, new_bir)
        else
            push!(new_blocks, blk)
        end
    end
    new_ir_params = ParameterDecl[
        (p.derived_expr === nothing && haskey(upd, p.name)) ?
            ParameterDecl(p.name, upd[p.name]; bounds=p.bounds, role=p.role, description=p.description) :
            p
        for p in econ.ir.parameters
    ]
    new_ir = EconomyIR(
        econ.ir.name;
        blocks=isempty(new_blk_irs) ? econ.ir.blocks : new_blk_irs,
        agents=econ.ir.agents,
        parameters=new_ir_params,
        variables=econ.ir.variables,
        shocks=econ.ir.shocks,
        shock_correlations=econ.ir.shock_correlations,
        information=econ.ir.information,
        constraints=econ.ir.constraints,
        steady_state_exprs=econ.ir.steady_state_exprs,
        calibrations=econ.ir.calibrations,
        metadata=econ.ir.metadata,
    )
    ce_new = if isempty(econ.ir.agents) && all(b -> b isa EquationBlock, new_blocks)
        if econ.compiled !== nothing && !isempty(econ.compiled.lowered_ir.blocks)
            ce = econ.compiled
            θ_free = ce.param_values[1:length(ce.partition.free_params)]
            for (i, pn) in enumerate(ce.partition.free_params)
                if haskey(upd, pn)
                    θ_free[i] = upd[pn]
                end
            end
            θ_full = Float64.(_build_full_params(ce, θ_free))
            lb = ce.lowered_ir.blocks[1]
            new_lb_ps = ParameterDecl[
                (p.derived_expr === nothing && haskey(upd, p.name)) ?
                    ParameterDecl(p.name, upd[p.name]; bounds=p.bounds, role=p.role, description=p.description) :
                    p
                for p in lb.parameters
            ]
            new_lb = BlockIR(
                lb.name;
                inputs=lb.inputs, outputs=lb.outputs,
                parameters=new_lb_ps, variables=lb.variables,
                shocks=lb.shocks, information=lb.information,
                equations=lb.equations, constraints=lb.constraints,
                steady_state_exprs=lb.steady_state_exprs,
                calibrations=lb.calibrations, optimize=lb.optimize,
            )
            new_lowered_ir = EconomyIR(
                ce.lowered_ir.name;
                blocks=BlockIR[new_lb],
                agents=ce.lowered_ir.agents,
                shock_correlations=ce.lowered_ir.shock_correlations,
                metadata=ce.lowered_ir.metadata,
            )
            CompiledEconomy{TapeKernel}(
                new_ir, new_lowered_ir, ce.original_endog, ce.endog, ce.exog,
                ce.is_auxiliary, ce.scale, ce.forward_indices, ce.max_lag, ce.max_lead,
                ce.partition, ce.sparsity, θ_full, ce.param_index, ce.endog_index,
                ce.exog_index, ce.information, ce.expectation_aux, ce.kernel,
                ce.derived_kernel, ce.derived_target_indices, ce.ss_override_kernel,
                ce.ss_override_var_indices, ce.optimize, ce.foc_labels,
                ce.ss_plan_cache,
            )
        else
            compile(new_ir)
        end
    else
        nothing
    end
    return Economy(econ.name, new_blocks, new_ir, ce_new)
end

update_params(econ::Economy, pairs::Pair{Symbol,<:Real}...) =
    update_params(econ, Dict{Symbol,Float64}(pairs...))
update_params(econ::Economy; kwargs...) =
    update_params(econ, Dict{Symbol,Float64}(k => Float64(v) for (k, v) in kwargs))

# =============================================================================
# Exact AD linearize(::Economy)
# =============================================================================

function _linearize_with_lead(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_compiled_spec(econ, ss_use)
    _, L_ε = shock_covariance(econ; θ_free=ss_use.params)
    ε0 = zeros(Float64, length(ce.exog))
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)

    f_0 = Matrix{Float64}(jacs.J_cur)
    f_1 = Matrix{Float64}(jacs.J_lag)
    f_lead = Matrix{Float64}(jacs.J_lead)
    f_ε = isempty(L_ε) ? zeros(Float64, length(ce.endog), 0) : Matrix{Float64}(jacs.J_shock * L_ε)
    C_raw = if _is_linear_economy(econ)
        -Float64.(residual(ce.kernel, ss_use.values, ss_use.values, ss_use.values, ε0, θ_full))
    else
        zeros(Float64, length(ce.endog))
    end
    ld = _build_sims_linear_dsge(f_0, f_1, f_lead, f_ε, C_raw, spec)
    return ld, f_lead
end

"""
    linearize(econ::Economy; ss=nothing) -> LinearDSGE{Float64}

Linearize `econ` around its steady state in a single `ForwardDiff` pass over
its compiled `MacroEconometricModels.TapeKernel`, propagating non-unit and correlated
`@shocks` covariance ``\\Sigma_\\varepsilon`` into `Psi`.

# Arguments
- `econ::Economy`: structural economy to linearize.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically via [`steady_state`](@ref) when `nothing`.

# Returns
- `LinearDSGE{Float64}`: canonical linear rational-expectations system ``\\Gamma_0 y_t = \\Gamma_1 y_{t-1} + C + \\Psi \\varepsilon_t + \\Pi \\eta_t``.

# See Also
[`steady_state`](@ref), [`shock_covariance`](@ref), [`Perturbation`](@ref)
"""
function linearize(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing)
    return first(_linearize_with_lead(econ; ss=ss))
end

# =============================================================================
# LQG Rational Inattention Extraction (Sims / Luo / MWY B_u ≠ 0 / MW Multi-Block)
# =============================================================================
# Uses shared `_solve_control_dare` from `src/math/ri_utils.jl`.

function _eval_shannon_decl(inf::InformationDecl, ce::CompiledEconomy, θ_full::Vector{Float64})
    cap = nothing
    cost = nothing
    units = :bits
    if inf.structure isa Shannon
        cap = inf.structure.capacity
        cost = inf.structure.cost
        units = inf.structure.units
    end
    for (k, se) in inf.param_bindings
        if k === :capacity
            cap = _eval_param_symexpr(se, ce, θ_full)
        elseif k === :cost
            cost = _eval_param_symexpr(se, ce, θ_full)
        elseif k === :__units
            units = _eval_param_symexpr(se, ce, θ_full) >= 0.5 ? :bits : :nats
        end
    end
    return (capacity=cap, cost=cost, units=units)
end

function _has_ri_spec(econ::Economy)::Bool
    ce = _ensure_compiled(econ)
    if ce.optimize !== nothing && ce.optimize.info !== nothing
        return any(i -> i.name === ce.optimize.info && i.kind === :shannon, ce.information)
    end
    return any(i -> i.kind === :shannon && !isempty(i.blocks), ce.information)
end

"""
    extract_lqg_ri(econ::Economy; ss=nothing) -> NamedTuple

Automatically extract LQG Rational Inattention matrices
`(A, B_u, B, Q_x, N_xu, R_u, H, M, beta)` via exact `ForwardDiff` Jacobians and
Hessians at steady state from an [`@model`](@ref) containing either:
1. `@optimize` with `@information Shannon(...)` (solving the exact
   Miao–Wu–Young 2022 Theorem 1 control DARE separation principle whenever
   ``B_u \\neq 0``), or
2. multi-block `@information :name begin channel = Shannon(...); ... end`.

# Arguments
- `econ::Economy`: structural economy carrying a [`Shannon`](@ref) rational inattention specification.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `NamedTuple`: extracted single-block (`kind = :single_lqg`) or multi-block (`kind = :multiblock`) LQG rational inattention specification.

# Throws
- `SpecificationError`: if no valid [`Shannon`](@ref) information structure or matching state equations are found.

# See Also
[`RationalInattention`](@ref), [`HasRationalInattention`](@ref), [`steady_state`](@ref)
"""
function extract_lqg_ri(
    econ::Economy;
    ss::Union{Nothing,EconomySteadyState}=nothing,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    _, L_ε = shock_covariance(econ; θ_free=ss_use.params)
    ε0 = zeros(Float64, length(ce.exog))

    # Case A: Single-channel @optimize + @information Shannon(...)
    if ce.optimize !== nothing && ce.optimize.info !== nothing
        opt = ce.optimize
        inf_idx = findfirst(i -> i.name === opt.info, ce.information)
        inf_idx === nothing && throw(SpecificationError(
            "extract_lqg_ri: information channel `:$(opt.info)` not found.";
            context="extract_lqg_ri"))
        inf = ce.information[inf_idx]
        sh = _eval_shannon_decl(inf, ce, θ_full)
        β = _eval_param_symexpr(opt.discount, ce, θ_full)

        u_idx = Int[ce.endog_index[c] for c in opt.choices]
        u_set = Set{Int}(u_idx)
        x_idx = Int[i for i in eachindex(ce.endog) if !(i in u_set) && !ce.is_auxiliary[i]]
        state_eq_idx = Int[
            i for (i, eq) in enumerate(ce.lowered_ir.blocks[1].equations)
            if !(eq.label in ce.foc_labels) && !eq.auxiliary
        ]
        length(state_eq_idx) == length(x_idx) || throw(SpecificationError(
            "extract_lqg_ri: expected $(length(x_idx)) state equations for states $(ce.endog[x_idx]), found $(length(state_eq_idx)).";
            context="extract_lqg_ri"))

        jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)
        J_xt = jacs.J_cur[state_eq_idx, x_idx]
        J_xl = jacs.J_lag[state_eq_idx, x_idx]
        J_ul = jacs.J_lag[state_eq_idx, u_idx]
        J_e  = jacs.J_shock[state_eq_idx, :]

        A = -(J_xt \ J_xl)
        B_u_raw = -(J_xt \ J_ul)
        has_Bu = maximum(abs, B_u_raw; init=0.0) > 1e-14
        B_u = has_Bu ? Matrix{Float64}(B_u_raw) : nothing
        B = isempty(L_ε) ? zeros(Float64, length(x_idx), 0) : Matrix{Float64}(-(J_xt \ (J_e * L_ε)))

        # Compile -flow(x, u) to TapeKernel and compute exact ForwardDiff Hessian at (x_ss, u_ss)
        nx = length(x_idx)
        nu = length(u_idx)
        loss_k = compile_tape(SymExpr[sym_call(:-, opt.flow)],
                              ce.endog_index, ce.exog_index, ce.param_index;
                              n_endog=length(ce.endog), n_exog=length(ce.exog),
                              n_params=length(ce.param_index))
        zu0 = vcat(ss_use.values[x_idx], ss_use.values[u_idx])
        H_loss = ForwardDiff.hessian(zu0) do zu
            T = eltype(zu)
            y_full = Vector{T}(ss_use.values)
            @inbounds for k in 1:nx
                y_full[x_idx[k]] = zu[k]
            end
            @inbounds for k in 1:nu
                y_full[u_idx[k]] = zu[nx + k]
            end
            residual(loss_k, y_full, y_full, y_full, zeros(T, length(ce.exog)), θ_full)[1]
        end
        H_loss = 0.5 .* (H_loss .+ H_loss')
        Q_x  = 0.5 .* H_loss[1:nx, 1:nx]
        N_xu = 0.5 .* H_loss[1:nx, (nx + 1):(nx + nu)]
        R_u  = 0.5 .* H_loss[(nx + 1):(nx + nu), (nx + 1):(nx + nu)]
        R_u  = 0.5 .* (R_u .+ R_u')

        local H_mat, M_mat, P_dare, F_lqr
        if B_u !== nothing
            # Miao-Wu-Young (2022) Theorem 1 LQG Separation Principle
            P_dare, F_lqr, M_eff = _solve_control_dare(A, B_u, Q_x, N_xu, R_u, β)
            rho_cl = maximum(abs, eigvals(A + B_u * F_lqr))
            rho_cl < 1.0 || throw(DSGESolveError(
                "extract_lqg_ri: closed-loop matrix A + B_u * F_LQR is unstable (ρ = $rho_cl ≥ 1)."))
            H_mat = Matrix{Float64}(F_lqr')
            M_mat = Matrix{Float64}(M_eff)
        else
            P_dare = Q_x
            F_lqr = -(R_u \ N_xu')
            H_mat = Matrix{Float64}(F_lqr')
            M_mat = Matrix{Float64}(R_u)
        end

        prob = RationalInattentionProblem(
            A, B, H_mat;
            M=M_mat,
            B_u=B_u,
            Q_x=Q_x,
            N_xu=N_xu,
            R_u=R_u,
            beta=β,
            capacity=sh.capacity,
            omega=sh.cost,
            units=sh.units,
            state_names=[string(ce.endog[i]) for i in x_idx],
            action_names=[string(ce.endog[i]) for i in u_idx],
            shock_names=[string(s) for s in ce.exog],
        )
        return (
            kind=:single_lqg,
            problem=prob,
            A=A, B_u=B_u, B=B,
            Q_x=Q_x, N_xu=N_xu, R_u=R_u,
            H=H_mat, M=M_mat, P=P_dare, F_LQR=F_lqr, beta=β,
        )
    end

    # Case B: Multi-block @information :firms begin channel = Shannon(...); :agg => track(...); ... end
    mb_idx = findfirst(i -> i.kind === :shannon && !isempty(i.blocks), ce.information)
    mb_idx === nothing && throw(SpecificationError(
        "extract_lqg_ri: economy `:$(econ.name)` has no Shannon rational inattention declaration.";
        context="extract_lqg_ri"))
    inf = ce.information[mb_idx]
    sh = _eval_shannon_decl(inf, ce, θ_full)
    β = inf.discount === nothing ? 0.99 : _eval_param_symexpr(inf.discount, ce, θ_full)

    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)
    A_all = -(jacs.J_cur \ jacs.J_lag)
    B_all = isempty(L_ε) ? zeros(Float64, length(ce.endog), 0) : Matrix{Float64}(-(jacs.J_cur \ (jacs.J_shock * L_ε)))

    block_specs = NamedTuple[]
    for (bname, target_se) in inf.blocks
        # Compile target_se and differentiate w.r.t. endogenous state vector
        tk = compile_tape(SymExpr[target_se], ce.endog_index, ce.exog_index, ce.param_index;
                          n_endog=length(ce.endog), n_exog=length(ce.exog),
                          n_params=length(ce.param_index))
        h_full = ForwardDiff.gradient(ss_use.values) do yv
            residual(tk, yv, ss_use.values, ss_use.values, ε0, θ_full)[1]
        end
        # Restrict to the connected subsystem of states appearing in this block
        active = findall(x -> abs(x) > 1e-12, h_full)
        # Close under A_all transitions
        changed = true
        while changed
            changed = false
            for i in copy(active), j in 1:length(ce.endog)
                if !(j in active) && abs(A_all[i, j]) > 1e-12
                    push!(active, j)
                    changed = true
                end
            end
        end
        sort!(active)
        A_k = Matrix{Float64}(A_all[active, active])
        B_k_raw = B_all[active, :]
        nz_shocks = findall(j -> any(x -> abs(x) > 1e-12, @view B_k_raw[:, j]), 1:size(B_k_raw, 2))
        B_k = isempty(nz_shocks) ? zeros(Float64, length(active), 1) : Matrix{Float64}(B_k_raw[:, nz_shocks])
        H_k = reshape(Float64.(h_full[active]), :, 1)
        w_key = Symbol("__weight_", bname)
        w_val = 1.0
        for (pk, pse) in inf.param_bindings
            if pk === w_key
                w_val = _eval_param_symexpr(pse, ce, θ_full)
            end
        end
        M_k = fill(w_val, 1, 1)
        push!(block_specs, (name=bname, A=A_k, B=B_k, H=H_k, M=M_k, beta=β, units=sh.units))
    end

    return (
        kind=:multiblock,
        channel=sh,
        beta=β,
        blocks=block_specs,
    )
end

# =============================================================================
# Unified Solver Verbs on Economy: solve, transition, occbin_solve, vfi_solver
# =============================================================================

# Read-only compiler firewall for solve(::Economy): keeps default RA linear/gensys
# path direct while decoupling multi-block HA, sticky/dispersed/RI, VFI, and perturbation.
const _StrategicCompArg = Union{Real,AbstractVector{<:Real}}

_econ_solve_multi_block(econ::Economy, method::Symbol, _order::Int, ss, _sc::_StrategicCompArg, _horizon::Int, kwargs) =
    _multi_block_solve(econ; method=method, ss=ss, kwargs...)

function _econ_solve_sticky_info(econ::Economy, _method::Symbol, order::Int, ss, _sc::_StrategicCompArg, _horizon::Int, kwargs)
    if order > 1
        econ_tr = lower_sticky_truncation(econ; trunc=40)
        return solve(econ_tr; method=:perturbation, order=order, kwargs...)
    end
    return solve_sticky_info(econ, StickyInfo(); ss=ss)
end

_econ_solve_ge_ri(econ::Economy, _method::Symbol, _order::Int, ss, sc::_StrategicCompArg, horizon::Int, _kwargs) =
    solve_ge_ri(econ, RationalInattention(; strategic_complementarity=sc, horizon=horizon); ss=ss)

_econ_solve_dispersed_info(econ::Economy, _method::Symbol, _order::Int, ss, _sc::_StrategicCompArg, _horizon::Int, _kwargs) =
    solve_dispersed_info(econ, DispersedInfo(); ss=ss)

function _econ_solve_ri(econ::Economy, _method::Symbol, _order::Int, ss, sc::_StrategicCompArg, horizon::Int, kwargs)
    ri = extract_lqg_ri(econ; ss=ss)
    if ri.kind === :single_lqg
        return solve_ri_kalman(ri.problem; kwargs...)
    else
        length(ri.blocks) >= 2 || throw(SpecificationError(
            "solve: multi-block RI requires at least 2 blocks, got $(length(ri.blocks)).";
            context="solve"))
        block_pairs = Pair{Symbol,RationalInattentionProblem{Float64}}[
            b.name => RationalInattentionProblem(
                b.A, b.B, b.H;
                M=b.M, beta=b.beta, omega=1.0, units=b.units,
                action_names=[string("p_", b.name)],
            ) for b in ri.blocks
        ]
        mb_prob = MultiBlockRIProblem(
            block_pairs;
            capacity=ri.channel.capacity,
            omega=ri.channel.cost,
            units=ri.channel.units,
            strategic_complementarity=sc,
            horizon=horizon,
        )
        return solve(mb_prob; kwargs...)
    end
end

_econ_solve_vfi(econ::Economy, ss_use, kwargs) = vfi_solver(econ; ss=ss_use, kwargs...)
_econ_solve_perturbation(spec::_CompiledSpec, order::Int, kwargs) = perturbation_solver(spec; order=order, kwargs...)

const _ECON_SOLVE_DISPATCH = Dict{Symbol,Function}(
    :multi_block    => _econ_solve_multi_block,
    :sticky_info    => _econ_solve_sticky_info,
    :ge_ri          => _econ_solve_ge_ri,
    :dispersed_info => _econ_solve_dispersed_info,
    :ri             => _econ_solve_ri,
    :vfi            => _econ_solve_vfi,
    :perturbation   => _econ_solve_perturbation,
)

_solve_single_custom_block(::AbstractBlock; kwargs...) = nothing

@noinline function _solve_economy_impl(
    econ::Economy,
    method::Symbol,
    order::Int,
    ss,
    strategic_complementarity::_StrategicCompArg,
    horizon::Int,
    kwargs,
)
    if length(econ.blocks) == 1 && method === :auto && !(econ.blocks[1] isa EquationBlock)
        custom_sol = _solve_single_custom_block(econ.blocks[1]; kwargs...)
        custom_sol !== nothing && return custom_sol
    end
    special = if _economy_is_multi_block_dag(econ)
        :multi_block
    elseif (method === :auto || method === :sticky_info) && _has_sticky_info_spec(econ)
        :sticky_info
    elseif (method === :auto || method === :ri) && _has_ge_ri_spec(econ)
        :ge_ri
    elseif (method === :auto || method === :dispersed_info) && _has_dispersed_info_spec(econ)
        :dispersed_info
    elseif (method === :auto || method === :ri) && _has_ri_spec(econ)
        :ri
    else
        :none
    end
    if special !== :none
        return _ECON_SOLVE_DISPATCH[special](
            econ, method, order, ss, strategic_complementarity, horizon, kwargs)
    end

    ss_use = ss === nothing ? steady_state(econ) : ss
    if method === :vfi
        return _ECON_SOLVE_DISPATCH[:vfi](econ, ss_use, kwargs)
    end
    spec = _economy_to_compiled_spec(econ, ss_use)
    eff_method = method === :auto ? (order > 1 ? :perturbation : :gensys) : method
    if eff_method === :perturbation
        return _ECON_SOLVE_DISPATCH[:perturbation](spec, order, kwargs)
    end
    return solve(spec; method=eff_method, kwargs...)
end

"""
    solve(econ::Economy;
          method=:auto, order=1, ss=nothing,
          strategic_complementarity=0.85, horizon=40, kwargs...)

Solve a structural [`Economy`](@ref) using automatic dispatch across
multi-block DAGs, LQG rational inattention, local perturbation (`:gensys`,
`:klein`, `:blanchard_kahn`, `:perturbation`), and global nonlinear solvers
(`:projection`, `:pfi`, `:vfi`).

# Arguments
- `econ::Economy`: assembled single-block or multi-block macroeconomic model.

# Keyword Arguments
- `method::Symbol=:auto`: solver backend selector (`:auto`, `:gensys`, `:klein`, `:blanchard_kahn`, `:perturbation`, `:projection`, `:pfi`, `:vfi`, `:ri`, or `:ssj`).
- `order::Int=1`: perturbation approximation order (`1`, `2`, or `3`); when `method === :auto` and `order > 1`, dispatches to `:perturbation`.
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); computed automatically when `nothing`.
- `strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85`: scalar or length-`K` vector of general-equilibrium strategic complementarity parameters ``r_k \\in [0, 1)`` for multi-block LQG rational inattention models.
- `horizon::Int=40`: impulse-response horizon passed to multi-block rational inattention solvers.

# Returns
- Solution container matching the selected backend (`DSGESolution`, `PerturbationSolution`, `ProjectionSolution`, `VFISolution`, `SSJEconomySolution`, `SimsKalmanSolution`, or `MultiBlockRISolution`).

# Throws
- `SpecificationError`: if a multi-block rational inattention specification has fewer than 2 blocks or the economy lacks required solver capabilities.

# See Also
[`steady_state`](@ref), [`transition`](@ref), [`Perturbation`](@ref), [`SSJ`](@ref), [`RationalInattention`](@ref)
"""
function solve(
    econ::Economy;
    method::Symbol=:auto,
    order::Int=1,
    ss=nothing,
    strategic_complementarity::_StrategicCompArg=0.85,
    horizon::Int=40,
    kwargs...,
)
    return (Base.inferencebarrier(_solve_economy_impl))(
        econ, method, order, ss, strategic_complementarity, horizon, kwargs)
end

"""
    transition(econ::Economy, shock_path;
               ss=nothing, n_periods=size(shock_path, 1), solver=nothing, kwargs...)

Compute a deterministic perfect-foresight or MIT-shock transition path of
`econ` (or an Afrouzi–Yang dynamic Rational Inattention transition from initial
prior covariance `Sigma_init` when `econ` carries `@optimize` + `@information Shannon(...)`),
automatically enforcing all unified `@constraints` (box bounds with parameter
expressions, nonlinear inequalities, and complementarity bounds).

# Arguments
- `econ::Economy`: single-block or multi-block macroeconomic model.
- `shock_path::AbstractVecOrMat{<:Real}`: exogenous shock sequence (`T` vector or `T × n_shocks` matrix) in units of each shock's declared standard deviation (`1.0` = `1σ` when declared `ε ~ Normal(0, σ)`), or initial `n × n` prior error covariance `Sigma_init` on LQG Rational Inattention models.

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); solved automatically when `nothing`.
- `n_periods::Union{Nothing,Int}=nothing`: number of transition periods (`size(shock_path, 1)` by default, or `100` on dynamic Rational Inattention dispatches).
- `solver::Union{Nothing,Symbol}=nothing`: nonlinear perfect-foresight backend selector forwarded to `perfect_foresight`.
- `initial_state=nothing`: optional initial boundary state `y_0` (vector or [`EconomySteadyState`](@ref)) at `t = 0`.
- `terminal_state=nothing`: optional terminal boundary state `y_{T+1}` (vector or [`EconomySteadyState`](@ref)) at `t = T + 1` for permanent-shift transitions.
- `omega_path=nothing`: time-varying shadow-cost path on dynamic Rational Inattention dispatches.
- `capacity_path=nothing`: time-varying information-capacity path on dynamic Rational Inattention dispatches.
- `tol::Real=1e-10`: convergence tolerance forwarded via `kwargs...` to iterative transition solvers (including `RationalInattentionProblem` dispatches).
- `max_iter::Int=500`: maximum iteration count forwarded via `kwargs...` to iterative transition solvers (including `RationalInattentionProblem` dispatches).
- `damping::Real=0.7`: relaxation weight in `(0, 1]` forwarded via `kwargs...` to iterative transition solvers (including `RationalInattentionProblem` dispatches).

# Returns
- `PerfectForesightPath` or [`EconomyTransition`](@ref) (or `DynamicRISolution` for LQG Rational Inattention dispatches).

# See Also
[`EconomyTransition`](@ref), [`solve_ri_transition`](@ref), [`steady_state`](@ref), [`solve`](@ref)
"""
function transition(
    econ::Economy,
    shock_path::AbstractVecOrMat{<:Real};
    ss=nothing,
    n_periods::Union{Nothing,Int}=nothing,
    solver::Union{Nothing,Symbol}=nothing,
    initial_state=nothing,
    terminal_state=nothing,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        n_per = something(n_periods, size(shock_path, 1))
        return _multi_block_transition(econ, shock_path; ss=ss, n_periods=n_per, kwargs...)
    end
    if shock_path isa AbstractMatrix{<:Real} && _has_ri_spec(econ)
        return solve_ri_transition(
            econ, shock_path;
            ss=ss, n_periods=something(n_periods, 100), kwargs...,
        )
    end
    n_per = something(n_periods, size(shock_path, 1))
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_compiled_spec(econ, ss_use)
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    cons = _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=true)
    sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
    y_init_arg = initial_state isa EconomySteadyState ? initial_state.values : initial_state
    y_term_arg = terminal_state isa EconomySteadyState ? terminal_state.values : terminal_state
    return perfect_foresight(spec; n_periods=n_per, shock_path=sp,
                             constraints=cons, solver=solver,
                             initial_state=y_init_arg, terminal_state=y_term_arg,
                             kwargs...)
end

"""
    occbin_solve(econ::Economy, shock_path::AbstractVecOrMat{<:Real};
                 ss=nothing, n_periods=size(shock_path, 1), max_iter=100, kwargs...)
    occbin_solve(econ::Economy, constraint, [alt_econ]; ss=nothing, kwargs...)

Solve a piecewise-linear occasionally binding constraint (OccBin) transition
for an [`Economy`](@ref), lowering unified `@constraints` or explicit
`OccBinConstraint` / `Expr` specifications onto the compiled model.

# Arguments
- `econ::Economy`: baseline structural economy.
- `shock_path::AbstractVecOrMat{<:Real}`: exogenous shock path (`T` vector or `T × n_shocks` matrix) in units of each shock's declared standard deviation (`1.0` = `1σ` when declared `ε ~ Normal(0, σ)`) when inferring constraints from `@constraints`.

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); computed automatically when `nothing`.
- `n_periods::Int=size(shock_path, 1)`: simulation horizon in periods.
- `max_iter::Int=100`: maximum OccBin regime-guessing iterations.

# Returns
- `OccBinSolution` (or `EconomyTransition` for multi-block heterogeneous-agent DAG economies).

# Throws
- `SpecificationError`: if `econ` has no complementarity or box constraints in `@constraints` when called with `shock_path`.

# See Also
[`transition`](@ref), [`steady_state`](@ref), [`ConstraintIR`](@ref)
"""
function occbin_solve(
    econ::Economy,
    shock_path::AbstractVecOrMat{<:Real};
    ss=nothing,
    n_periods::Int=size(shock_path, 1),
    max_iter::Int=100,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        return _multi_block_occbin_solve(econ, shock_path; ss=ss, n_periods=n_periods, max_iter=max_iter, kwargs...)
    end
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_compiled_spec(econ, ss_use)
    θ_full = Float64.(_build_full_params(ce, ss_use.params))

    comp_cons = ConstraintIR[c for c in ce.lowered_ir.blocks[1].constraints
                             if c.kind === :complementarity || c.kind === :box]
    isempty(comp_cons) && throw(SpecificationError(
        "occbin_solve: economy `:$(econ.name)` has no complementarity or box constraints in `@constraints`.";
        context="occbin_solve"))

    # Prefer explicit complementarity constraints; fall back to box constraints
    chosen = [c for c in comp_cons if c.kind === :complementarity]
    isempty(chosen) && (chosen = comp_cons)

    ob_cons = OccBinConstraint{Float64}[]
    for c in chosen
        vname = if c.lhs.kind === :var
            (c.lhs.val::Tuple{Symbol,Int})[1]
        elseif c.lhs.kind === :call && c.lhs.val === :exp && c.lhs.args[1].kind === :var
            (c.lhs.args[1].val::Tuple{Symbol,Int})[1]
        else
            throw(SpecificationError(
                "occbin_solve: constraint `:$(c.label)` LHS must be a variable reference `v[t]`.";
                context="occbin_solve"))
        end
        bval_raw = _eval_param_symexpr(c.rhs, ce, θ_full)
        is_log_v = (c.lhs.kind === :call && c.lhs.val === :exp) || _is_log_scaled_var(spec, vname)
        bval = _transform_occbin_bound(vname, Float64(bval_raw), is_log_v)
        dir = c.op === :>= ? :geq : :leq
        ex = Expr(:call, c.op, Expr(:ref, vname, :t), bval)
        bind_ex = Expr(:(=), Expr(:ref, vname, :t), bval)
        push!(ob_cons, OccBinConstraint{Float64}(ex, vname, bval, dir, bind_ex))
    end

    sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
    if length(ob_cons) == 1
        return occbin_solve(spec, ob_cons[1]; shock_path=sp, n_periods=n_periods, max_iter=max_iter, kwargs...)
    end
    return occbin_solve(spec, ob_cons[1], ob_cons[2]; shock_path=sp, n_periods=n_periods, max_iter=max_iter, kwargs...)
end

"""
    vfi_solver(econ::Economy;
               ss=nothing, utility=nothing, beta=nothing, consumption=nothing,
               controls=nothing, transition=nothing, constraints=nothing, kwargs...)

Solve an [`Economy`](@ref) globally via Bellman Value Function Iteration,
automatically lowering `@optimize` objectives, discount factors, controls,
direct Bellman transitions, and `@constraints` into zero-`eval` kernels when
omitted.

# Arguments
- `econ::Economy`: structural economy (carrying `@optimize` or explicit `utility` and `beta` overrides).

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); computed automatically when `nothing`.
- `utility=nothing`: optional reward function `(y, y_lag, ε, θ) -> Real` overriding `@optimize` flow utility.
- `beta=nothing`: optional scalar discount factor overriding `@optimize` discount expression.
- `consumption=nothing`: optional consumption variable symbol forwarded to the core VFI solver.
- `controls=nothing`: optional vector of control variable symbols overriding `@optimize` choices.
- `transition=nothing`: optional direct state-transition callable `(x, a, ε, θ) -> x_next`.
- `constraints=nothing`: optional constraint list overriding compiled `@constraints`.

# Returns
- `VFISolution`: global value-function and policy-function solution.

# Throws
- `ArgumentError`: if neither `@optimize` nor explicit `utility` / `beta` keywords are supplied.

# See Also
[`VFI`](@ref), [`steady_state`](@ref), [`OptimizeIR`](@ref)
"""
function vfi_solver(
    econ::Economy;
    ss::Union{Nothing,EconomySteadyState}=nothing,
    utility=nothing,
    beta=nothing,
    consumption=nothing,
    controls=nothing,
    transition=nothing,
    outcome=nothing,
    constraints=nothing,
    kwargs...,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_compiled_spec(econ, ss_use)
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    _, L_ε = shock_covariance(econ; θ_free=ss_use.params)
    L_const = Matrix{Float64}(L_ε)
    is_id_L = isempty(L_const) || (L_const == Matrix{Float64}(I, size(L_const, 1), size(L_const, 2)))

    # Automatically derive utility, beta, controls, direct Bellman transition, and box constraints
    u_fn = utility
    β_val = beta
    ctrl_list = controls
    trans_fn = transition
    out_fn = outcome
    cons_use = constraints === nothing ? _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=true) : constraints

    if ce.optimize !== nothing
        opt = ce.optimize
        if β_val === nothing
            β_val = _eval_param_symexpr(opt.discount, ce, θ_full)
        end
        if u_fn === nothing
            # Compile opt.flow directly to a zero-eval TapeKernel reward function u(y, y_lag, ε, θ)
            flow_eval = opt.flow
            log_vars = Set{Symbol}(v.name for v in ce.lowered_ir.blocks[1].variables if v.scale === :log)
            if !isempty(log_vars)
                flow_eval = _apply_log_scale(flow_eval, log_vars)
            end
            k_flow = compile_tape(SymExpr[flow_eval], ce.endog_index, ce.exog_index, ce.param_index;
                                  n_endog=length(ce.endog), n_exog=length(ce.exog),
                                  n_params=length(ce.param_index))
            θ_c = copy(θ_full)
            n_regs_u = k_flow.n_regs
            u_fn = (y, y_lag, ε, _θ) -> begin
                F_u = Vector{Float64}(undef, 1)
                regs_u = Vector{Float64}(undef, n_regs_u)
                try
                    residual!(F_u, k_flow, y, y_lag, y, ε, θ_c; regs=regs_u)
                    return F_u[1]
                catch e
                    (e isa DomainError || e isa InexactError) && return -Inf
                    rethrow(e)
                end
            end
        end

        ld = linearize(spec)
        state_idx, _ = _state_control_indices(ld)
        state_set = Set{Int}(state_idx)
        part = _partition_state_indices(spec, ld, state_idx)

        if ctrl_list === nothing
            non_state_choices = Symbol[c for c in opt.choices if !(ce.endog_index[c] in state_set)]
            ctrl_list = isempty(non_state_choices) ? copy(opt.choices) : non_state_choices
        end

        if trans_fn === nothing
            # Direct Bellman transition from non-FOC structural equations with exact TapeKernel AD
            # Newton (+ AD Dogleg fallback), convergence check, and post-shock (k_{t-1}, a_t)
            # exogenous state timing (#1059, #1060).
            eqs_ir = ce.lowered_ir.blocks[1].equations
            keep_eq_indices = Int[i for (i, eq) in enumerate(eqs_ir) if !(eq.label in ce.foc_labels) && !eq.auxiliary]
            keep_eqs = EquationIR[eqs_ir[i] for i in keep_eq_indices]
            ctrl_idx = Int[ce.endog_index[c] for c in ctrl_list]
            ctrl_set = Set{Int}(ctrl_idx)
            free_idx = Int[i for i in eachindex(ce.endog) if !ce.is_auxiliary[i] && !(i in ctrl_set)]

            if length(keep_eqs) == length(free_idx) && !isempty(keep_eqs)
                if any(i -> any(@view ce.sparsity.S_lead[i, :]), keep_eq_indices)
                    @warn "vfi_solver(::Economy): non-FOC transition equation(s) contain forward-looking " *
                          "lead variables (approximated at y_lead = y); pass an explicit `transition=` " *
                          "or use `pfi_solver` for forward-looking transitions."
                end

                # Pure thread-safe TapeKernel AD Newton helper with AD Dogleg fallback
                function _solve_sub_ad!(k_sub::TapeKernel, y_cur::Vector{Float64},
                                        y_lag::Vector{Float64}, ε_eff::Vector{Float64},
                                        θ_c::Vector{Float64}, fr_idx::Vector{Int})
                    nf = length(fr_idx)
                    nf == 0 && return true
                    ny = length(y_cur)
                    F = Vector{Float64}(undef, nf)
                    F_try = Vector{Float64}(undef, nf)
                    regs = Vector{Float64}(undef, k_sub.n_regs)
                    y_try = copy(y_cur)

                    function _eval_f!(F_out::Vector{Float64}, y_pt::Vector{Float64})
                        try
                            residual!(F_out, k_sub, y_pt, y_lag, y_pt, ε_eff, θ_c; regs=regs)
                            return all(isfinite, F_out)
                        catch e
                            (e isa DomainError || e isa InexactError) && return false
                            rethrow(e)
                        end
                    end

                    function _eval_jac(y_pt::Vector{Float64})
                        xf0 = Float64[y_pt[fi] for fi in fr_idx]
                        try
                            J = ForwardDiff.jacobian(xf0) do xf
                                D = eltype(xf)
                                yc = Vector{D}(undef, ny)
                                @inbounds for i in 1:ny
                                    yc[i] = D(y_pt[i])
                                end
                                @inbounds for (j, fi) in enumerate(fr_idx)
                                    yc[fi] = xf[j]
                                end
                                residual(k_sub, yc, y_lag, yc, ε_eff, θ_c)
                            end
                            return all(isfinite, J) ? J : nothing
                        catch e
                            (e isa DomainError || e isa InexactError) && return nothing
                            rethrow(e)
                        end
                    end

                    if _eval_f!(F, y_cur)
                        maximum(abs, F) <= 1e-10 && return true
                        curr_norm = norm(F)
                        for _ in 1:30
                            J = _eval_jac(y_cur)
                            J === nothing && break
                            delta = if nf == 1
                                abs(J[1, 1]) > eps(Float64) || break
                                Float64[-F[1] / J[1, 1]]
                            else
                                F_lu = lu(J; check=false)
                                issuccess(F_lu) ? -(F_lu \ F) : -(qr(J, ColumnNorm()) \ F)
                            end
                            all(isfinite, delta) || break
                            alpha = 1.0
                            accepted = false
                            for _ls in 1:10
                                copyto!(y_try, y_cur)
                                @inbounds for (j, fi) in enumerate(fr_idx)
                                    y_try[fi] = y_cur[fi] + alpha * delta[j]
                                end
                                if _eval_f!(F_try, y_try)
                                    t_norm = norm(F_try)
                                    if isfinite(t_norm) && t_norm < curr_norm
                                        copyto!(y_cur, y_try)
                                        copyto!(F, F_try)
                                        curr_norm = t_norm
                                        accepted = true
                                        break
                                    end
                                end
                                alpha *= 0.5
                            end
                            accepted || break
                            maximum(abs, F) <= 1e-10 && return true
                        end
                    end

                    # AD-Jacobian Dogleg fallback
                    x0_f = Float64[y_cur[fi] for fi in fr_idx]
                    f_sub! = (F_out, xf) -> begin
                        @inbounds for (k, fi) in enumerate(fr_idx)
                            y_cur[fi] = xf[k]
                        end
                        residual!(F_out, k_sub, y_cur, y_lag, y_cur, ε_eff, θ_c; regs=regs)
                    end
                    jac_sub! = (J_out, xf) -> begin
                        @inbounds for (k, fi) in enumerate(fr_idx)
                            y_cur[fi] = xf[k]
                        end
                        J_ad = _eval_jac(y_cur)
                        J_ad === nothing && throw(DomainError(xf, "AD Jacobian failed"))
                        copyto!(J_out, J_ad)
                    end
                    res_tr = _solve_nonlinear_dogleg(f_sub!, x0_f; jac! = jac_sub!,
                                                     abstol=1e-10, maxiters=60)
                    @inbounds for (k, fi) in enumerate(fr_idx)
                        y_cur[fi] = res_tr.u[k]
                    end
                    return res_tr.converged && all(isfinite, res_tr.u)
                end

                y_ss_base = copy(ss_use.values)
                θ_c = copy(θ_full)
                st_idx_c = copy(state_idx)
                ct_idx_c = copy(ctrl_idx)
                n_exog_shk = length(ce.exog)
                ε_zero_c = zeros(Float64, n_exog_shk)

                can_split = !isempty(part.exog_idx) &&
                            all(r -> r in keep_eq_indices, part.exog_eq_idx) &&
                            all(v -> v in free_idx, part.exog_idx) &&
                            length(keep_eq_indices) > length(part.exog_eq_idx) &&
                            length(free_idx) > length(part.exog_idx)

                if can_split
                    exog_eq_set = Set{Int}(part.exog_eq_idx)
                    exog_var_set = Set{Int}(part.exog_idx)
                    endo_keep_eqs = EquationIR[eqs_ir[i] for i in keep_eq_indices if !(i in exog_eq_set)]
                    endo_free_c = Int[i for i in free_idx if !(i in exog_var_set)]
                    exog_keep_eqs = EquationIR[eqs_ir[i] for i in part.exog_eq_idx]
                    exog_free_c = copy(part.exog_idx)
                    endo_pos_c = copy(part.endo_pos)
                    endo_idx_c = copy(part.endo_idx)
                    exog_pos_c = copy(part.exog_pos)
                    exog_idx_c = copy(part.exog_idx)

                    k_endo = compile_tape(
                        SymExpr[residual_expr(eq) for eq in endo_keep_eqs],
                        ce.endog_index, ce.exog_index, ce.param_index;
                        n_endog=length(ce.endog), n_exog=n_exog_shk,
                        n_params=length(ce.param_index),
                    )
                    k_exog = compile_tape(
                        SymExpr[residual_expr(eq) for eq in exog_keep_eqs],
                        ce.endog_index, ce.exog_index, ce.param_index;
                        n_endog=length(ce.endog), n_exog=n_exog_shk,
                        n_params=length(ce.param_index),
                    )

                    # Period-t endogenous outcome (k_t given k_{t-1}, realized a_t, control c_t)
                    if out_fn === nothing
                        out_fn = (x, a, _θ) -> begin
                            y_lag = copy(y_ss_base)
                            y_cur = copy(y_ss_base)
                            @inbounds for (r, ii) in enumerate(endo_pos_c)
                                y_lag[endo_idx_c[r]] = x[ii]
                                y_cur[endo_idx_c[r]] = x[ii]
                            end
                            @inbounds for (r, ii) in enumerate(exog_pos_c)
                                y_cur[exog_idx_c[r]] = x[ii]
                            end
                            @inbounds for (k, ci) in enumerate(ct_idx_c)
                                y_cur[ci] = a[k]
                            end
                            ok = _solve_sub_ad!(k_endo, y_cur, y_lag, ε_zero_c, θ_c, endo_free_c)
                            return ok ? y_cur : fill(NaN, length(y_ss_base))
                        end
                    end

                    trans_fn = (x, a, ε, _θ) -> begin
                        # Step 1: period-t endogenous state transition k_t(k_{t-1}, a_t, c_t)
                        y_lag = copy(y_ss_base)
                        y_cur = copy(y_ss_base)
                        @inbounds for (r, ii) in enumerate(endo_pos_c)
                            y_lag[endo_idx_c[r]] = x[ii]
                            y_cur[endo_idx_c[r]] = x[ii]
                        end
                        @inbounds for (r, ii) in enumerate(exog_pos_c)
                            y_cur[exog_idx_c[r]] = x[ii]
                        end
                        @inbounds for (k, ci) in enumerate(ct_idx_c)
                            y_cur[ci] = a[k]
                        end
                        ok_endo = _solve_sub_ad!(k_endo, y_cur, y_lag, ε_zero_c, θ_c, endo_free_c)
                        ok_endo || return fill(NaN, length(st_idx_c))

                        # Step 2: period-(t+1) exogenous state transition a_{t+1}(a_t, ε_{t+1})
                        y_lag_ex = copy(y_ss_base)
                        y_next_ex = copy(y_ss_base)
                        @inbounds for (r, ii) in enumerate(exog_pos_c)
                            y_lag_ex[exog_idx_c[r]] = x[ii]
                            y_next_ex[exog_idx_c[r]] = x[ii]
                        end
                        ε_eff = isempty(ε) ? Float64[] : (is_id_L ? Float64.(ε) : (L_const * Float64.(ε)))
                        ok_exog = _solve_sub_ad!(k_exog, y_next_ex, y_lag_ex, ε_eff, θ_c, exog_free_c)
                        ok_exog || return fill(NaN, length(st_idx_c))

                        x_next = Vector{Float64}(undef, length(st_idx_c))
                        @inbounds for (r, ii) in enumerate(endo_pos_c)
                            x_next[ii] = y_cur[endo_idx_c[r]]
                        end
                        @inbounds for (r, ii) in enumerate(exog_pos_c)
                            x_next[ii] = y_next_ex[exog_idx_c[r]]
                        end
                        return x_next
                    end
                else
                    k_tr = compile_tape(
                        SymExpr[residual_expr(eq) for eq in keep_eqs],
                        ce.endog_index, ce.exog_index, ce.param_index;
                        n_endog=length(ce.endog), n_exog=n_exog_shk,
                        n_params=length(ce.param_index),
                    )
                    fr_idx_c = copy(free_idx)
                    trans_fn = (x, a, ε, _θ) -> begin
                        y_lag = copy(y_ss_base)
                        y_cur = copy(y_ss_base)
                        @inbounds for (k, si) in enumerate(st_idx_c)
                            y_lag[si] = x[k]
                            y_cur[si] = x[k]
                        end
                        @inbounds for (k, ci) in enumerate(ct_idx_c)
                            y_cur[ci] = a[k]
                        end
                        ε_eff = isempty(ε) ? Float64[] : (is_id_L ? Float64.(ε) : (L_const * Float64.(ε)))
                        ok = _solve_sub_ad!(k_tr, y_cur, y_lag, ε_eff, θ_c, fr_idx_c)
                        return ok ? y_cur[st_idx_c] : fill(NaN, length(st_idx_c))
                    end
                end
            end
        end
    end

    u_fn === nothing && throw(ArgumentError(
        "vfi_solver(::Economy): provide `@optimize` in `@model` or pass `utility=` explicitly (for Euler-only models without an explicit objective, use `pfi_solver`)."))
    β_val === nothing && throw(ArgumentError(
        "vfi_solver(::Economy): provide `@optimize` in `@model` or pass `beta=` explicitly."))

    return vfi_solver(spec;
                      utility=u_fn,
                      beta=β_val,
                      consumption=consumption,
                      controls=ctrl_list,
                      transition=trans_fn,
                      outcome=out_fn,
                      constraints=cons_use,
                      kwargs...)
end

# =============================================================================
# Public EconomySteadyState & Economy Convenience Dispatches
# =============================================================================

solve(ss::EconomySteadyState; kwargs...) = solve(ss.economy; ss=ss, kwargs...)
linearize(ss::EconomySteadyState) = linearize(ss.economy; ss=ss)
perturbation_solver(ss::EconomySteadyState; kwargs...) = perturbation_solver(ss.economy; ss=ss, kwargs...)
collocation_solver(ss::EconomySteadyState; kwargs...) = collocation_solver(ss.economy; ss=ss, kwargs...)
pfi_solver(ss::EconomySteadyState; kwargs...) = pfi_solver(ss.economy; ss=ss, kwargs...)
vfi_solver(ss::EconomySteadyState; kwargs...) = vfi_solver(ss.economy; ss=ss, kwargs...)
perfect_foresight(ss::EconomySteadyState; kwargs...) = perfect_foresight(ss.economy; ss=ss, kwargs...)
transition(ss::EconomySteadyState, shock_path::AbstractVecOrMat{<:Real}; kwargs...) =
    transition(ss.economy, shock_path; ss=ss, kwargs...)
parse_constraint(expr::Expr, ss::EconomySteadyState) =
    parse_constraint(expr, _economy_to_compiled_spec(ss.economy, ss))
occbin_solve(ss::EconomySteadyState, args...; kwargs...) =
    occbin_solve(ss.economy, args...; ss=ss, kwargs...)
occbin_irf(ss::EconomySteadyState, args...; kwargs...) =
    occbin_irf(ss.economy, args...; ss=ss, kwargs...)
determinacy_region(ss::EconomySteadyState, args...; kwargs...) =
    determinacy_region(ss.economy, args...; ss=ss, kwargs...)
estimate_dsge(ss::EconomySteadyState, args...; kwargs...) =
    estimate_dsge(ss.economy, args...; kwargs...)
estimate_dsge_bayes(ss::EconomySteadyState, args...; kwargs...) =
    estimate_dsge_bayes(ss.economy, args...; kwargs...)
estimate_mode(ss::EconomySteadyState, args...; kwargs...) =
    estimate_mode(ss.economy, args...; kwargs...)
prior_predictive(ss::EconomySteadyState, args...; kwargs...) =
    prior_predictive(ss.economy, args...; kwargs...)
identification_diagnostics(ss::EconomySteadyState, args...; kwargs...) =
    identification_diagnostics(ss.economy, args...; kwargs...)
estimate_dsge_var(ss::EconomySteadyState, args...; kwargs...) =
    estimate_dsge_var(ss.economy, args...; kwargs...)
select_dsge_var_lambda(ss::EconomySteadyState, args...; kwargs...) =
    select_dsge_var_lambda(ss.economy, args...; kwargs...)

"""
    parse_constraint(expr::Expr, econ::Economy; ss=nothing) -> OccBinConstraint

Parse a Julia inequality expression into an `OccBinConstraint` bound to the
compiled variable ordering of [`Economy`](@ref) `econ`.

# Arguments
- `expr::Expr`: inequality expression referencing a model variable (e.g., `:(i[t] >= 0)`).
- `econ::Economy`: structural economy supplying variable indices and steady state.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref) used when compiling the specification.

# Returns
- `OccBinConstraint`: parsed constraint ready for `occbin_solve` and `occbin_irf`.

# See Also
[`Economy`](@ref), [`EconomySteadyState`](@ref)
"""
parse_constraint(expr::Expr, econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing) =
    parse_constraint(expr, _economy_to_compiled_spec(econ, ss))

"""
    perturbation_solver(econ::Economy; ss=nothing, kwargs...)

Compute a local higher-order perturbation approximation of [`Economy`](@ref)
`econ` around its steady state.

# Arguments
- `econ::Economy`: structural economy to perturb.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `PerturbationSolution`: first-, second-, or third-order state-space perturbation solution.

# See Also
[`Perturbation`](@ref), [`linearize`](@ref), [`steady_state`](@ref)
"""
perturbation_solver(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    perturbation_solver(_economy_to_compiled_spec(econ, ss); kwargs...)

"""
    collocation_solver(econ::Economy; ss=nothing, kwargs...)

Solve [`Economy`](@ref) `econ` globally via Chebyshev projection collocation.

# Arguments
- `econ::Economy`: structural economy to solve.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `ProjectionSolution`: global collocation policy approximation.

# See Also
[`Projection`](@ref), [`steady_state`](@ref)
"""
collocation_solver(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    collocation_solver(_economy_to_compiled_spec(econ, ss); kwargs...)

"""
    pfi_solver(econ::Economy; ss=nothing, kwargs...)

Solve [`Economy`](@ref) `econ` globally via Policy Function Iteration (time
iteration).

# Arguments
- `econ::Economy`: structural economy to solve.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `ProjectionSolution`: converged global policy-function approximation.

# See Also
[`PFI`](@ref), [`steady_state`](@ref)
"""
pfi_solver(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    pfi_solver(_economy_to_compiled_spec(econ, ss); kwargs...)

"""
    perfect_foresight(econ::Economy; ss=nothing, constraints=nothing, kwargs...)

Compute a deterministic nonlinear perfect-foresight path for [`Economy`](@ref)
`econ`, automatically lowering unified `@constraints` when `constraints=nothing`.

# Arguments
- `econ::Economy`: structural economy to simulate.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.
- `constraints=nothing`: optional constraint list overriding compiled `@constraints`.

# Returns
- `PerfectForesightPath`: deterministic equilibrium trajectory and convergence diagnostics.

# See Also
[`transition`](@ref), [`steady_state`](@ref)
"""
function perfect_foresight(
    econ::Economy;
    ss::Union{Nothing,EconomySteadyState}=nothing,
    constraints=nothing,
    kwargs...,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_compiled_spec(econ, ss_use)
    cons_use = if constraints === nothing
        θ_full = Float64.(_build_full_params(ce, ss_use.params))
        _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=true)
    else
        constraints
    end
    return perfect_foresight(spec; constraints=cons_use, kwargs...)
end

function _alt_economy_to_compiled_spec(alt_econ::Economy, ss_ref::EconomySteadyState)
    ce_alt = _ensure_compiled(alt_econ)
    ref_spec = _economy_to_compiled_spec(ss_ref.economy, ss_ref)
    ref_endog = ref_spec.endog
    # Match alternative regime steady-state vector to the reference steady state
    # (OccBin linearizes the binding regime around the reference steady state so d_alt != 0)
    y_ss_alt = if ce_alt.endog == ref_endog
        copy(ss_ref.values)
    else
        val_map = Dict{Symbol,Float64}(zip(ref_endog, ss_ref.values))
        Float64[get(val_map, v, 0.0) for v in ce_alt.endog]
    end
    alt_spec_raw = _compiled_spec_from_ir(
        alt_econ.ir, ce_alt, ce_alt.param_values, y_ss_alt;
        linear=_is_linear_economy(alt_econ),
        include_steady_state=true,
    )
    # Align alt_econ onto ref_spec.endog (permuting variables/shocks and restoring any
    # lead/lag >= 2 auxiliary state equations dropped by alt_econ).
    return _align_alt_spec(alt_spec_raw, ref_spec)
end

occbin_solve(econ::Economy, constraint::OccBinConstraint;
             ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_solve(_economy_to_compiled_spec(econ, ss), constraint; kwargs...)

"""
    occbin_solve(econ::Economy, shock_path::AbstractVecOrMat{<:Real};
                 ss=nothing, n_periods=size(shock_path, 1), max_iter=100, kwargs...)
    occbin_solve(econ::Economy, constraint, [alt_econ]; ss=nothing, kwargs...)

Solve a piecewise-linear occasionally binding constraint (OccBin) transition
for an [`Economy`](@ref), lowering unified `@constraints` or explicit
`OccBinConstraint` / `Expr` specifications onto the compiled model.

# Arguments
- `econ::Economy`: baseline structural economy.
- `shock_path::AbstractVecOrMat{<:Real}`: exogenous shock path (`T` vector or `T × n_shocks` matrix) in units of each shock's declared standard deviation (`1.0` = `1σ` when declared `ε ~ Normal(0, σ)`) when inferring constraints from `@constraints`.

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); computed automatically when `nothing`.
- `n_periods::Int=size(shock_path, 1)`: simulation horizon in periods.
- `max_iter::Int=100`: maximum OccBin regime-guessing iterations.

# Returns
- `OccBinSolution` (or `EconomyTransition` for multi-block heterogeneous-agent DAG economies).

# Throws
- `SpecificationError`: if `econ` has no complementarity or box constraints in `@constraints` when called with `shock_path`.

# See Also
[`transition`](@ref), [`steady_state`](@ref), [`ConstraintIR`](@ref)
"""
function occbin_solve(econ::Economy, constraint::OccBinConstraint, alt_econ::Economy;
                      ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...)
    ss_use = ss === nothing ? steady_state(econ) : ss
    return occbin_solve(_economy_to_compiled_spec(econ, ss_use), constraint,
                        _alt_economy_to_compiled_spec(alt_econ, ss_use); kwargs...)
end

occbin_solve(econ::Economy, constraint::OccBinConstraint, alt_ss::EconomySteadyState;
             kwargs...) =
    occbin_solve(econ, constraint, alt_ss.economy; kwargs...)

occbin_solve(econ::Economy, expr::Expr;
             ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_solve(_economy_to_compiled_spec(econ, ss), expr; kwargs...)

"""
    occbin_solve(econ::Economy, shock_path::AbstractVecOrMat{<:Real};
                 ss=nothing, n_periods=size(shock_path, 1), max_iter=100, kwargs...)
    occbin_solve(econ::Economy, constraint, [alt_econ]; ss=nothing, kwargs...)

Solve a piecewise-linear occasionally binding constraint (OccBin) transition
for an [`Economy`](@ref), lowering unified `@constraints` or explicit
`OccBinConstraint` / `Expr` specifications onto the compiled model.

# Arguments
- `econ::Economy`: baseline structural economy.
- `shock_path::AbstractVecOrMat{<:Real}`: exogenous shock path (`T` vector or `T × n_shocks` matrix) in units of each shock's declared standard deviation (`1.0` = `1σ` when declared `ε ~ Normal(0, σ)`) when inferring constraints from `@constraints`.

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); computed automatically when `nothing`.
- `n_periods::Int=size(shock_path, 1)`: simulation horizon in periods.
- `max_iter::Int=100`: maximum OccBin regime-guessing iterations.

# Returns
- `OccBinSolution` (or `EconomyTransition` for multi-block heterogeneous-agent DAG economies).

# Throws
- `SpecificationError`: if `econ` has no complementarity or box constraints in `@constraints` when called with `shock_path`.

# See Also
[`transition`](@ref), [`steady_state`](@ref), [`ConstraintIR`](@ref)
"""
function occbin_solve(econ::Economy, expr::Expr, alt_econ::Economy;
                      ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...)
    ss_use = ss === nothing ? steady_state(econ) : ss
    return occbin_solve(_economy_to_compiled_spec(econ, ss_use), expr,
                        _alt_economy_to_compiled_spec(alt_econ, ss_use); kwargs...)
end

occbin_solve(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint;
             ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_solve(_economy_to_compiled_spec(econ, ss), c1, c2; kwargs...)

"""
    occbin_solve(econ::Economy, shock_path::AbstractVecOrMat{<:Real};
                 ss=nothing, n_periods=size(shock_path, 1), max_iter=100, kwargs...)
    occbin_solve(econ::Economy, constraint, [alt_econ]; ss=nothing, kwargs...)

Solve a piecewise-linear occasionally binding constraint (OccBin) transition
for an [`Economy`](@ref), lowering unified `@constraints` or explicit
`OccBinConstraint` / `Expr` specifications onto the compiled model.

# Arguments
- `econ::Economy`: baseline structural economy.
- `shock_path::AbstractVecOrMat{<:Real}`: exogenous shock path (`T` vector or `T × n_shocks` matrix) in units of each shock's declared standard deviation (`1.0` = `1σ` when declared `ε ~ Normal(0, σ)`) when inferring constraints from `@constraints`.

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) or [`MultiBlockSteadyState`](@ref); computed automatically when `nothing`.
- `n_periods::Int=size(shock_path, 1)`: simulation horizon in periods.
- `max_iter::Int=100`: maximum OccBin regime-guessing iterations.

# Returns
- `OccBinSolution` (or `EconomyTransition` for multi-block heterogeneous-agent DAG economies).

# Throws
- `SpecificationError`: if `econ` has no complementarity or box constraints in `@constraints` when called with `shock_path`.

# See Also
[`transition`](@ref), [`steady_state`](@ref), [`ConstraintIR`](@ref)
"""
function occbin_solve(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint,
                      alt_econs::Dict;
                      ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...)
    ss_use = ss === nothing ? steady_state(econ) : ss
    alt_specs = Dict(
        k => (v isa Economy ? _alt_economy_to_compiled_spec(v, ss_use) : v)
        for (k, v) in alt_econs
    )
    return occbin_solve(_economy_to_compiled_spec(econ, ss_use), c1, c2, alt_specs; kwargs...)
end

occbin_solve(econ::Economy, e1::Expr, e2::Expr;
             ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_solve(_economy_to_compiled_spec(econ, ss), e1, e2; kwargs...)

"""
    occbin_irf(econ::Economy, constraint::OccBinConstraint, shock, horizon::Int; ss=nothing, kwargs...)
    occbin_irf(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint, shock, horizon::Int; ss=nothing, kwargs...)

Compute piecewise-linear OccBin impulse responses of [`Economy`](@ref) `econ`
under one or two occasionally binding constraints.

# Arguments
- `econ::Economy`: structural economy.
- `constraint` (or `c1`, `c2`): one or two `OccBinConstraint` specifications.
- `shock::Union{Int,Symbol,String}`: shock index or identifier.
- `horizon::Int`: impulse-response horizon in periods.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `OccBinIRF`: linear and piecewise-linear impulse response paths.

# See Also
[`occbin_solve`](@ref), [`steady_state`](@ref)
"""
occbin_irf(econ::Economy, constraint::OccBinConstraint, shock::Union{Int,Symbol,String}, horizon::Int;
           ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_irf(_economy_to_compiled_spec(econ, ss), constraint, shock, horizon; kwargs...)

occbin_irf(econ::Economy, c1::OccBinConstraint, c2::OccBinConstraint, shock::Union{Int,Symbol,String}, horizon::Int;
           ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    occbin_irf(_economy_to_compiled_spec(econ, ss), c1, c2, shock, horizon; kwargs...)

"""
    determinacy_region(econ::Economy, theta_base=nothing; ss=nothing, kwargs...)

Map Blanchard–Kahn determinacy, indeterminacy, and instability regions over a
parameter grid for [`Economy`](@ref) `econ`.

# Arguments
- `econ::Economy`: structural economy to analyze.
- `theta_base::Union{Nothing,AbstractDict{Symbol,<:Real}}=nothing`: optional baseline parameter values (`nothing` uses compiled economy defaults).

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `DeterminacyRegion`: gridded stability classifications across the swept parameter axes.

# See Also
[`linearize`](@ref), [`steady_state`](@ref)
"""
function determinacy_region(
    econ::Economy,
    theta_base::Union{Nothing,AbstractDict{Symbol,<:Real}}=nothing;
    ss::Union{Nothing,EconomySteadyState}=nothing,
    kwargs...,
)
    spec = _economy_to_compiled_spec(econ, ss)
    return determinacy_region(spec, theta_base === nothing ? spec.param_values : theta_base; kwargs...)
end

"""
    blanchard_kahn(ld::LinearDSGE, econ::Economy; ss=nothing, kwargs...)

Solve a linearized [`Economy`](@ref) using the Blanchard–Kahn (1980)
eigendecomposition method.

# Arguments
- `ld::LinearDSGE`: linearized structural system from [`linearize`](@ref).
- `econ::Economy`: parent structural economy.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `DSGESolution`: first-order rational-expectations state-space solution.

# See Also
[`linearize`](@ref), [`klein`](@ref), [`Perturbation`](@ref)
"""
blanchard_kahn(ld::LinearDSGE, econ::Economy;
               ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    blanchard_kahn(ld, _economy_to_compiled_spec(econ, ss); kwargs...)

"""
    klein(ld::LinearDSGE, econ::Economy; ss=nothing, kwargs...)

Solve a linearized [`Economy`](@ref) using Klein's (2000) generalized Schur
(QZ) decomposition method.

# Arguments
- `ld::LinearDSGE`: linearized structural system from [`linearize`](@ref).
- `econ::Economy`: parent structural economy.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed [`EconomySteadyState`](@ref); solved automatically when `nothing`.

# Returns
- `DSGESolution`: first-order rational-expectations state-space solution.

# See Also
[`linearize`](@ref), [`blanchard_kahn`](@ref), [`Perturbation`](@ref)
"""
klein(ld::LinearDSGE, econ::Economy;
      ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...) =
    klein(ld, _economy_to_compiled_spec(econ, ss); kwargs...)

function irf(econ::Economy, horizon::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return irf(solve(econ; sk...), horizon; rest...)
end

function fevd(econ::Economy, horizon::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return fevd(solve(econ; sk...), horizon; rest...)
end

function simulate(econ::Economy, T_periods::Int; kwargs...)
    sk, rest = _split_solve_kwargs(kwargs)
    return simulate(solve(econ; sk...), T_periods; rest...)
end

function _require_estimable_economy(fn::Symbol, econ::Economy)
    for b in econ.blocks
        if b isa DiscreteHAAgentBlock
            fn === :estimate_dsge_bayes || throw(ArgumentError(
                "HA $fn is not supported; use estimate_dsge_bayes or EstimationProblem for heterogeneous-agent economies."))
        elseif b isa DCEGMAgentBlock
            throw(ArgumentError(
                "$fn has no Kalman / particle-filter likelihood for DCEGM / empty-residual economies (#649)."))
        elseif b isa LifeCycleAgentBlock
            throw(ArgumentError(
                "$fn has no Kalman / particle-filter likelihood for life-cycle OLG / empty-residual economies (#649)."))
        elseif b isa ContinuousTimeAgentBlock
            throw(ArgumentError(
                "$fn has no Kalman / particle-filter likelihood for continuous-time / empty-residual economies (#649)."))
        elseif b isa LumpyFirmAgentBlock
            throw(ArgumentError(
                "$fn has no estimation support for FirmSystem (LumpyFirmAgentBlock) economies (#649)."))
        elseif b isa IntermediaryAgentBlock
            throw(ArgumentError(
                "$fn has no estimation support for IntermediarySystem (IntermediaryAgentBlock) economies (#649)."))
        end
    end
    return nothing
end

@noinline function _estimate_dsge_economy_impl(econ::Economy, data::AbstractMatrix, args, kwargs)
    _require_estimable_economy(:estimate_dsge, econ)
    return estimate_dsge(_economy_to_compiled_spec(econ), data, args...; kwargs...)
end

function estimate_dsge(econ::Economy, data::AbstractMatrix, args...; kwargs...)
    return (Base.inferencebarrier(_estimate_dsge_economy_impl))(
        econ, data, args, kwargs)::DSGEEstimation{Float64}
end

@noinline function _estimate_dsge_bayes_economy_impl(econ::Economy, data::AbstractMatrix, args, kwargs)
    _require_estimable_economy(:estimate_dsge_bayes, econ)
    return estimate_dsge_bayes(_economy_to_compiled_spec(econ), data, args...; kwargs...)
end

function estimate_dsge_bayes(econ::Economy, data::AbstractMatrix, args...; kwargs...)
    return (Base.inferencebarrier(_estimate_dsge_bayes_economy_impl))(
        econ, data, args, kwargs)::BayesianDSGE{Float64}
end

@noinline function _estimate_mode_economy_impl(econ::Economy, data::AbstractMatrix, args, kwargs)
    _require_estimable_economy(:estimate_mode, econ)
    return estimate_mode(_economy_to_compiled_spec(econ), data, args...; kwargs...)
end

function estimate_mode(econ::Economy, data::AbstractMatrix, args...; kwargs...)
    return (Base.inferencebarrier(_estimate_mode_economy_impl))(
        econ, data, args, kwargs)::PosteriorMode{Float64}
end

@noinline function _prior_predictive_economy_impl(econ::Economy, args, kwargs)
    _require_estimable_economy(:prior_predictive, econ)
    return prior_predictive(_economy_to_compiled_spec(econ), args...; kwargs...)
end

function prior_predictive(econ::Economy, args...; kwargs...)
    return (Base.inferencebarrier(_prior_predictive_economy_impl))(
        econ, args, kwargs)::PriorPredictiveResult{Float64}
end

@noinline function _identification_diagnostics_economy_impl(
    econ::Economy, param_names::Vector{Symbol}, kwargs,
)
    _require_estimable_economy(:identification_diagnostics, econ)
    return identification_diagnostics(_economy_to_compiled_spec(econ), param_names; kwargs...)
end

function identification_diagnostics(econ::Economy, param_names::Vector{Symbol}; kwargs...)
    return (Base.inferencebarrier(_identification_diagnostics_economy_impl))(
        econ, param_names, kwargs)::IdentificationDiagnostics{Float64}
end

to_abcd(econ::Economy, args...; kwargs...) = to_abcd(solve(econ), args...; kwargs...)
check_invertibility(econ::Economy, args...; kwargs...) = check_invertibility(solve(econ), args...; kwargs...)
innovations_representation(econ::Economy; kwargs...) = innovations_representation(to_abcd(econ); kwargs...)
shock_recoverability(econ::Economy; kwargs...) = shock_recoverability(to_abcd(econ); kwargs...)
search_invertible_observables(econ::Economy, args...; kwargs...) =
    search_invertible_observables(solve(econ), args...; kwargs...)
estimate_dsge_var(econ::Economy, Y::AbstractMatrix, p::Int; kwargs...) =
    estimate_dsge_var(_economy_to_compiled_spec(econ), Y, p; kwargs...)
select_dsge_var_lambda(econ::Economy, Y::AbstractMatrix, p::Int; kwargs...) =
    select_dsge_var_lambda(solve(econ), Y, p; kwargs...)
_dsgevar_to_abcd(econ::Economy; kwargs...) =
    _dsgevar_to_abcd(_economy_to_compiled_spec(econ); kwargs...)
dsge_var_prior(econ::Economy, p::Int, lambda::Real, T_obs::Int; kwargs...) =
    dsge_var_prior(solve(econ), p, lambda, T_obs; kwargs...)
marginal_likelihood(econ::Economy, Y::AbstractMatrix, p::Int, lambda::Real; kwargs...) =
    marginal_likelihood(solve(econ), Y, p, lambda; kwargs...)
_build_observation_equation(econ::Economy, observables, me) =
    _build_observation_equation(_economy_to_compiled_spec(econ), observables, me)
_build_observation_equation(ss::EconomySteadyState, observables, me) =
    _build_observation_equation(_economy_to_compiled_spec(ss.economy, ss), observables, me)

const _EconOrSS = Union{Economy,EconomySteadyState}
_as_compiled_spec(s::_CompiledSpec) = s
_as_compiled_spec(e::Economy) = _economy_to_compiled_spec(e)
_as_compiled_spec(ss::EconomySteadyState) = _economy_to_compiled_spec(ss.economy, ss)

_build_likelihood_fn(x::_EconOrSS, args...; kwargs...) =
    _build_likelihood_fn(_as_compiled_spec(x), args...; kwargs...)
_build_pf_likelihood_fn(x::_EconOrSS, args...; kwargs...) =
    _build_pf_likelihood_fn(_as_compiled_spec(x), args...; kwargs...)
_build_solution_at_theta(x::_EconOrSS, args...; kwargs...) =
    _build_solution_at_theta(_as_compiled_spec(x), args...; kwargs...)
_build_solution_mean_or_hpd(x::_EconOrSS, args...; kwargs...) =
    _build_solution_mean_or_hpd(_as_compiled_spec(x), args...; kwargs...)
_smc_sample(x::_EconOrSS, args...; kwargs...) =
    _smc_sample(_as_compiled_spec(x), args...; kwargs...)
_smc2_sample(x::_EconOrSS, args...; kwargs...) =
    _smc2_sample(_as_compiled_spec(x), args...; kwargs...)
_smc2_init_likelihoods!(log_liks::Vector, sol_cache::Vector, thetas::AbstractMatrix,
                        x::_EconOrSS, args...; kwargs...) =
    _smc2_init_likelihoods!(log_liks, sol_cache, thetas, _as_compiled_spec(x), args...; kwargs...)
_mh_sample(x::_EconOrSS, args...; kwargs...) =
    _mh_sample(_as_compiled_spec(x), args...; kwargs...)
_exchange_step!(state::SMCState, x::_EconOrSS, args...; kwargs...) =
    _exchange_step!(state, _as_compiled_spec(x), args...; kwargs...)
_pf_estimator_variance(x::_EconOrSS, args...; kwargs...) =
    _pf_estimator_variance(_as_compiled_spec(x), args...; kwargs...)
_solve_and_run_pf(x::_EconOrSS, args...; kwargs...) =
    _solve_and_run_pf(_as_compiled_spec(x), args...; kwargs...)
_mh_to_bayesian_dsge(draws::Matrix, log_posterior::Vector, acceptance_rate,
                     prior::DSGEPrior, param_names::Vector{Symbol},
                     x::_EconOrSS, args...; kwargs...) =
    _mh_to_bayesian_dsge(draws, log_posterior, acceptance_rate, prior, param_names,
                         _as_compiled_spec(x), args...; kwargs...)
_validate_trend_params(tr::Union{Nothing,ObservationTrends}, x::_EconOrSS) =
    _validate_trend_params(tr, _as_compiled_spec(x))
