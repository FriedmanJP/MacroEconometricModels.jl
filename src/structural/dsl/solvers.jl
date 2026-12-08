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

function _ensure_compiled(econ::Economy)
    return econ.compiled === nothing ? compile(econ) : econ.compiled
end

function _eval_param_symexpr(se::SymExpr, ce::CompiledEconomy, θ_full::AbstractVector{Float64})::Float64
    k = compile_tape(SymExpr[se], Dict{Symbol,Int}(), Dict{Symbol,Int}(), ce.param_index;
                     n_endog=0, n_exog=0, n_params=length(ce.param_index))
    F = Vector{Float64}(undef, 1)
    empty_v = Float64[]
    residual!(F, k, empty_v, empty_v, empty_v, empty_v, θ_full)
    return F[1]
end

# =============================================================================
# Shock Covariance Σ_ε & Cholesky Factor L_ε
# =============================================================================

"""
    shock_covariance(econ::Economy; θ_free=nothing) -> (Sigma::Matrix{Float64}, L::Matrix{Float64})

Evaluate the structural shock covariance matrix ``\\Sigma_\\varepsilon(\\theta)``
and its lower-triangular (or symmetric PSD) square-root factor ``L_\\varepsilon``
satisfying ``L_\\varepsilon L_\\varepsilon' = \\Sigma_\\varepsilon`` from `@shocks`
standard deviations and `corr(ε1, ε2)` declarations.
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
    EconomySteadyState{T<:AbstractFloat}

Deterministic steady-state equilibrium of an [`Economy`](@ref), carrying both
the full solver-scale steady state `values` (including compiler auxiliaries and
log-transformed coordinates) and user-level `original` variable values alongside
any `@calibrate`-solved free parameter values `params`.
"""
struct EconomySteadyState{T<:AbstractFloat, E<:Economy}
    values::Vector{T}
    original::Vector{T}
    params::Vector{T}
    residual_norm::T
    converged::Bool
    economy::E
end

function Base.show(io::IO, ss::EconomySteadyState)
    ce = _ensure_compiled(ss.economy)
    print(io, "EconomySteadyState(:", ss.economy.name, ", n_vars=", length(ce.original_endog),
          ", residual_norm=", round(ss.residual_norm; sigdigits=3),
          ", converged=", ss.converged, ")")
end

function _extract_original_levels(ce::CompiledEconomy, y_full::AbstractVector{T}) where {T<:AbstractFloat}
    orig_idx = Int[i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i]]
    out = Vector{T}(undef, length(orig_idx))
    @inbounds for (k, idx) in enumerate(orig_idx)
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
            if c.op === :>=
                push!(out, variable_bound(vname; lower=bval))
            elseif c.op === :<=
                push!(out, variable_bound(vname; upper=bval))
            end
        elseif c.lhs.kind === :call && c.lhs.val === :exp && length(c.lhs.args) == 1 &&
               c.lhs.args[1].kind === :var && (c.lhs.args[1].val::Tuple{Symbol,Int})[2] == 0 &&
               !_has_var_ref(c.rhs) && (c.kind === :box || c.kind === :complementarity)
            # Log-scaled variable box bound: exp(v[t]) >= b  <=>  v[t] >= log(b)
            vname = (c.lhs.args[1].val::Tuple{Symbol,Int})[1]
            bval = _eval_param_symexpr(c.rhs, ce, θ_full)
            if bval > 0.0
                lb = log(bval)
                if c.op === :>=
                    push!(out, variable_bound(vname; lower=lb))
                elseif c.op === :<=
                    push!(out, variable_bound(vname; upper=lb))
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
    y_nat = zeros(Float64, ny)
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

"""
    steady_state(econ::Economy; initial_guess=nothing, solver=nothing,
                 validate=true, tol=1e-10) -> EconomySteadyState

Compute and validate the deterministic steady state of `econ`.

Supports:
- analytical `@steady_state` overrides in original user variables (always
  validated against `SS_RESIDUAL_TOL`, throwing `DSGESolveError` on mismatch),
- joint `@calibrate` parameter targeting (`K / Y = 10.0 => β`),
- unified `@constraints` (box bounds with parameter expressions and nonlinear
  inequalities via built-in `MadNLPCore` / `Optim.Fminbox` / `NLopt`),
- pure-Julia Powell Dogleg Trust-Region with exact `ForwardDiff` Jacobians.
"""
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

function steady_state(
    econ::Economy;
    initial_guess::Union{Nothing,AbstractVector{<:Real}}=nothing,
    solver::Union{Nothing,Symbol,AbstractSolver}=nothing,
    validate::Bool=true,
    tol::Real=1e-10,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        return _multi_block_steady_state(econ;
            initial_guess=initial_guess, solver=solver, tol=tol, kwargs...)
    end
    solver_sym = solver isa Symbol || solver === nothing ? solver :
        throw(ArgumentError("steady_state: RA residual model expects Symbol solver (:native, :madnlp, :optim, :nlopt), got $(typeof(solver))."))
    ce = _ensure_compiled(econ)
    ny = length(ce.endog)
    ne = length(ce.exog)
    n_free = length(ce.partition.free_params)
    θ_free = copy(ce.param_values[1:n_free])
    θ_full = Float64.(_build_full_params(ce, θ_free))
    ε0 = zeros(Float64, ne)

    cals = ce.lowered_ir.blocks[1].calibrations
    cons_ir = ce.lowered_ir.blocks[1].constraints
    has_noncomp_cons = any(c -> c.kind !== :complementarity, cons_ir)

    # Case 1: Analytical @steady_state override covering all original variables (and no @calibrate)
    orig_set = Set{Int}(i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i])
    ov_set = Set{Int}(ce.ss_override_var_indices)
    if isempty(cals) && ce.ss_override_kernel !== nothing && issubset(orig_set, ov_set)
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

    # Initial guess
    x0 = if initial_guess !== nothing
        length(initial_guess) == ny || throw(DimensionMismatch(
            "steady_state: initial_guess length $(length(initial_guess)) != n_endog $ny."))
        Float64.(initial_guess)
    elseif ce.ss_override_kernel !== nothing
        _eval_ss_override(ce, θ_full)
    else
        _default_ss_guess(ce)
    end

    # Case 2: Joint steady-state + @calibrate targeting
    if !isempty(cals)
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

    # Case 3: Constrained steady state (box bounds / nonlinear inequalities via MadNLPCore / Optim / NLopt)
    if has_noncomp_cons || solver_sym !== nothing
        cons_dsge = _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=false)
        if !isempty(cons_dsge)
            tmp_ss = EconomySteadyState(x0, _extract_original_levels(ce, x0), θ_free, Inf, false, econ)
            spec = _economy_to_modelspec(econ, tmp_ss; include_steady_state=false)
            spec_ss = compute_steady_state(spec; initial_guess=x0, constraints=cons_dsge, solver=solver_sym)
            y_ss = spec_ss.steady_state
            F_chk = residual(ce.kernel, y_ss, y_ss, y_ss, ε0, θ_full)
            rnorm = isempty(F_chk) ? 0.0 : maximum(abs, F_chk)
            return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, rnorm, true, econ)
        end
    end

    # Case 4: Unconstrained steady state via pure-Julia Dogleg-TR + exact ForwardDiff Jacobian
    f_ss! = (F, y) -> residual!(F, ce.kernel, y, y, y, ε0, θ_full)
    j_ss! = (J, y) -> (J .= ForwardDiff.jacobian(yv -> residual(ce.kernel, yv, yv, yv, ε0, θ_full), y); J)

    res = _solve_nonlinear_dogleg(f_ss!, x0; jac! = j_ss!, abstol=tol)
    if !res.converged
        # Retry with zeros guess (common for linear deviation models) and safe FD Jacobian
        res0 = _solve_nonlinear_dogleg(f_ss!, zeros(Float64, ny); abstol=tol)
        if res0.resnorm < res.resnorm
            res = res0
        end
    end
    y_ss = res.u
    rnorm = res.resnorm
    if validate && (!isfinite(rnorm) || rnorm > SS_RESIDUAL_TOL)
        throw(DSGESolveError(
            "steady_state: numerical solve did not converge for `:$(econ.name)` (‖F‖∞ = $rnorm > $(SS_RESIDUAL_TOL))."))
    end
    return EconomySteadyState(y_ss, _extract_original_levels(ce, y_ss), θ_free, rnorm, res.converged, econ)
end

compute_steady_state(econ::Economy; kwargs...) = steady_state(econ; kwargs...)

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

using single-pass `ForwardDiff` [`kernel_jacobians`](@ref).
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
# Zero-eval TapeKernel Adapter: Economy -> ModelSpec{Float64,NoAgents}
# =============================================================================

function _economy_to_modelspec(
    econ::Economy,
    ss::EconomySteadyState;
    include_steady_state::Bool=true,
)
    ce = _ensure_compiled(econ)
    ny = length(ce.endog)
    ne = length(ce.exog)
    θ_full = Float64.(_build_full_params(ce, ss.params))
    _, L_ε = shock_covariance(econ; θ_free=ss.params)
    L_const = Matrix{Float64}(L_ε)
    k = ce.kernel
    is_identity_L = (ne == 0) || (L_const == Matrix{Float64}(I, ne, ne))

    # Build zero-eval Dual-safe residual_fns backed by TapeKernel
    eqs_ir = ce.lowered_ir.blocks[1].equations
    named_eqs = Vector{NamedEquation}(undef, ny)
    rfns = Vector{Function}(undef, ny)

    # Index complementarity constraints by target_eq label so OccBin finds :binding regimes automatically
    comp_by_eq = Dict{Symbol,ConstraintIR}()
    for c in ce.lowered_ir.blocks[1].constraints
        if c.kind === :complementarity && c.target_eq !== nothing
            comp_by_eq[c.target_eq] = c
        end
    end

    for i in 1:ny
        eq_i = eqs_ir[i]
        fn_i = let ki = k, idx = i, θc = θ_full, Lc = L_const, idL = is_identity_L
            (y_t, y_lag, y_lead, ε, _θ) -> begin
                ε_eff = idL ? ε : (Lc * ε)
                residual(ki, y_t, y_lag, y_lead, ε_eff, θc)[idx]
            end
        end
        rfns[i] = fn_i

        regimes = Dict{Symbol,NamedEquation}()
        if haskey(comp_by_eq, eq_i.label)
            cc = comp_by_eq[eq_i.label]
            vname = if cc.lhs.kind === :var
                (cc.lhs.val::Tuple{Symbol,Int})[1]
            elseif cc.lhs.kind === :call && cc.lhs.val === :exp && cc.lhs.args[1].kind === :var
                (cc.lhs.args[1].val::Tuple{Symbol,Int})[1]
            else
                nothing
            end
            if vname !== nothing
                vidx = ce.endog_index[vname]
                bval_raw = _eval_param_symexpr(cc.rhs, ce, θ_full)
                is_log_v = cc.lhs.kind === :call && cc.lhs.val === :exp
                bval = is_log_v ? log(bval_raw) : bval_raw
                bind_fn = (y_t, y_lag, y_lead, ε, _θ) -> y_t[vidx] - bval
                bind_ex = Expr(:(=), Expr(:ref, vname, :t), bval)
                regimes[:binding] = NamedEquation(eq_i.label, vname, bind_ex, bind_fn)
            end
        end

        has_l = any(@view ce.sparsity.S_lead[i, :])
        timing = TimingInfo(any(@view ce.sparsity.S_lag[i, :]) ? 1 : 0, has_l ? 1 : 0, has_l)
        ex_i = Expr(:call, :-, to_expr(eq_i.lhs), to_expr(eq_i.rhs))
        named_eqs[i] = NamedEquation(eq_i.label, eq_i.defines, ex_i, fn_i;
                                     timing=timing, regimes=regimes)
    end

    p_dict = Dict{Symbol,Float64}(ce.partition.all_params[i] => θ_full[i] for i in eachindex(θ_full))
    y_ss_vec = include_steady_state ? copy(ss.values) : Float64[]
    orig_eqs = NamedEquation[named_eqs[i] for i in 1:ny if !eqs_ir[i].auxiliary]

    return ModelSpec{Float64}(
        copy(ce.endog),
        copy(ce.exog),
        copy(ce.partition.all_params),
        p_dict,
        named_eqs,
        rfns,
        length(ce.forward_indices),
        copy(ce.forward_indices),
        y_ss_vec,
        nothing;
        original_endog=copy(ce.original_endog),
        original_equations=orig_eqs,
        augmented=any(ce.is_auxiliary),
        max_lag=max(1, ce.max_lag),
        max_lead=max(1, ce.max_lead),
        linear=false,
    )
end

# =============================================================================
# Exact AD linearize(::Economy)
# =============================================================================

function _linearize_with_lead(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_modelspec(econ, ss_use)
    _, L_ε = shock_covariance(econ; θ_free=ss_use.params)
    ε0 = zeros(Float64, length(ce.exog))
    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)

    Gamma0 = Matrix{Float64}(jacs.J_cur)
    Gamma1 = Matrix{Float64}(-jacs.J_lag)
    f_lead = Matrix{Float64}(jacs.J_lead)
    Psi = isempty(L_ε) ? zeros(Float64, length(ce.endog), 0) : Matrix{Float64}(-jacs.J_shock * L_ε)
    C = zeros(Float64, length(ce.endog))
    fwd_idx = _forward_variable_indices(spec, f_lead)
    Pi = isempty(fwd_idx) ? zeros(Float64, length(ce.endog), 0) : Matrix{Float64}(-f_lead[:, fwd_idx])
    return LinearDSGE{Float64}(Gamma0, Gamma1, C, Psi, Pi, spec), f_lead
end

"""
    linearize(econ::Economy; ss=nothing) -> LinearDSGE{Float64}

Linearize `econ` around its steady state in a single `ForwardDiff` pass over
its compiled [`TapeKernel`](@ref), propagating non-unit and correlated
`@shocks` covariance ``\\Sigma_\\varepsilon`` into `Psi`.
"""
function linearize(econ::Economy; ss::Union{Nothing,EconomySteadyState}=nothing)
    return first(_linearize_with_lead(econ; ss=ss))
end

# =============================================================================
# LQG Rational Inattention Extraction (Sims / Luo / MWY B_u ≠ 0 / MW Multi-Block)
# =============================================================================

function _solve_control_dare(
    A::Matrix{Float64},
    B_u::Matrix{Float64},
    Q_x::Matrix{Float64},
    N_xu::Matrix{Float64},
    R_u::Matrix{Float64},
    beta::Float64;
    tol::Float64=1e-12,
    max_iter::Int=2000,
)
    P = 0.5 .* (Q_x .+ Q_x')
    local F_lqr
    for _ in 1:max_iter
        S = R_u .+ beta .* (B_u' * P * B_u)
        S = 0.5 .* (S .+ S')
        K_rhs = N_xu' .+ beta .* (B_u' * P * A)
        F_lqr = -(S \ K_rhs)
        P_new = Q_x .+ beta .* (A' * P * A) .+ K_rhs' * F_lqr
        P_new = 0.5 .* (P_new .+ P_new')
        if maximum(abs, P_new .- P) < tol
            P = P_new
            break
        end
        P = P_new
    end
    S_final = R_u .+ beta .* (B_u' * P * B_u)
    S_final = 0.5 .* (S_final .+ S_final')
    F_final = -(S_final \ (N_xu' .+ beta .* (B_u' * P * A)))
    return P, F_final, S_final
end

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
Hessians at steady state from an `@model` containing either:
1. `@optimize` with `@information Shannon(...)` (solving the exact Miao–Wu–Young
   2022 Theorem 1 control DARE separation principle whenever `B_u ≠ 0`), or
2. multi-block `@information :name begin channel = Shannon(...); ... end`.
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

function solve(
    econ::Economy;
    method::Symbol=:auto,
    order::Int=1,
    ss=nothing,
    strategic_complementarity::Real=0.85,
    horizon::Int=40,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        return _multi_block_solve(econ; method=method, ss=ss, kwargs...)
    end
    # Automatic LQG RI dispatch when @optimize + @information Shannon or multi-block Shannon is present
    if (method === :auto || method === :ri) && _has_ri_spec(econ)
        ri = extract_lqg_ri(econ; ss=ss)
        if ri.kind === :single_lqg
            return solve_ri_kalman(ri.problem; kwargs...)
        else
            length(ri.blocks) == 2 || throw(SpecificationError(
                "solve: multi-block RI with $(length(ri.blocks)) blocks requires DSL-07 K-block solver; 2 blocks supported now.";
                context="solve"))
            b1, b2 = ri.blocks[1], ri.blocks[2]
            return solve_mw_attention(
                (A=b1.A, B=b1.B, H=b1.H, M=b1.M, beta=b1.beta, units=b1.units),
                (A=b2.A, B=b2.B, H=b2.H, M=b2.M, beta=b2.beta, units=b2.units);
                capacity=ri.channel.capacity,
                omega=ri.channel.cost,
                strategic_complementarity=strategic_complementarity,
                horizon=horizon,
                kwargs...,
            )
        end
    end

    ss_use = ss === nothing ? steady_state(econ) : ss
    if method === :vfi
        return vfi_solver(econ; ss=ss_use, kwargs...)
    end
    spec = _economy_to_modelspec(econ, ss_use)
    eff_method = method === :auto ? (order > 1 ? :perturbation : :gensys) : method
    if eff_method === :perturbation
        return perturbation_solver(spec; order=order, kwargs...)
    end
    return solve(spec; method=eff_method, kwargs...)
end

"""
    transition(econ::Economy, shock_path; T_periods=..., ss=nothing, solver=nothing, kwargs...) -> PerfectForesightPath

Compute a deterministic perfect-foresight transition path of `econ`,
automatically enforcing all unified `@constraints` (box bounds with parameter
expressions, nonlinear inequalities via `MadNLPCore`, and complementarity bounds).
"""
function transition(
    econ::Economy,
    shock_path::AbstractVecOrMat{<:Real};
    ss=nothing,
    T_periods::Int=size(shock_path, 1),
    solver::Union{Nothing,Symbol}=nothing,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        return _multi_block_transition(econ, shock_path; ss=ss, T_periods=T_periods, kwargs...)
    end
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_modelspec(econ, ss_use)
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    cons = _constraints_to_dsge(ce, θ_full; include_complementarity_as_bound=true)
    sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
    return perfect_foresight(spec; T_periods=T_periods, shock_path=sp,
                             constraints=cons, solver=solver, kwargs...)
end

function occbin_solve(
    econ::Economy,
    shock_path::AbstractVecOrMat{<:Real};
    ss=nothing,
    nperiods::Int=size(shock_path, 1),
    maxiter::Int=100,
    kwargs...,
)
    if _economy_is_multi_block_dag(econ)
        return _multi_block_occbin_solve(econ, shock_path; ss=ss, nperiods=nperiods, maxiter=maxiter, kwargs...)
    end
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_modelspec(econ, ss_use)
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
        is_log_v = c.lhs.kind === :call && c.lhs.val === :exp
        bval = is_log_v ? log(bval_raw) : bval_raw
        dir = c.op === :>= ? :geq : :leq
        ex = Expr(:call, c.op, Expr(:ref, vname, :t), bval)
        bind_ex = Expr(:(=), Expr(:ref, vname, :t), bval)
        push!(ob_cons, OccBinConstraint{Float64}(ex, vname, bval, dir, bind_ex))
    end

    sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
    if length(ob_cons) == 1
        return occbin_solve(spec, ob_cons[1]; shock_path=sp, nperiods=nperiods, maxiter=maxiter)
    end
    return occbin_solve(spec, ob_cons[1], ob_cons[2]; shock_path=sp, nperiods=nperiods, maxiter=maxiter)
end

function vfi_solver(
    econ::Economy;
    ss::Union{Nothing,EconomySteadyState}=nothing,
    utility=nothing,
    beta=nothing,
    consumption=nothing,
    controls=nothing,
    transition=nothing,
    constraints=nothing,
    kwargs...,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    spec = _economy_to_modelspec(econ, ss_use)
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    _, L_ε = shock_covariance(econ; θ_free=ss_use.params)
    L_const = Matrix{Float64}(L_ε)
    is_id_L = isempty(L_const) || (L_const == Matrix{Float64}(I, size(L_const, 1), size(L_const, 2)))

    # Automatically derive utility, beta, controls, direct Bellman transition, and box constraints
    u_fn = utility
    β_val = beta
    ctrl_list = controls
    trans_fn = transition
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
            u_fn = (y, y_lag, ε, _θ) -> residual(k_flow, y, y_lag, y, ε, θ_c)[1]
        end

        ld = linearize(spec)
        state_idx, _ = _state_control_indices(ld)
        state_set = Set{Int}(state_idx)

        if ctrl_list === nothing
            non_state_choices = Symbol[c for c in opt.choices if !(ce.endog_index[c] in state_set)]
            ctrl_list = isempty(non_state_choices) ? copy(opt.choices) : non_state_choices
        end

        if trans_fn === nothing
            # Direct Bellman transition from non-FOC structural equations (zero Euler-deletion hack)
            eqs_ir = ce.lowered_ir.blocks[1].equations
            keep_eqs = EquationIR[eq for eq in eqs_ir if !(eq.label in ce.foc_labels) && !eq.auxiliary]
            ctrl_idx = Int[ce.endog_index[c] for c in ctrl_list]
            ctrl_set = Set{Int}(ctrl_idx)
            free_idx = Int[i for i in eachindex(ce.endog) if !ce.is_auxiliary[i] && !(i in ctrl_set)]
            if length(keep_eqs) == length(free_idx) && !isempty(keep_eqs)
                k_tr = compile_tape(
                    SymExpr[residual_expr(eq) for eq in keep_eqs],
                    ce.endog_index, ce.exog_index, ce.param_index;
                    n_endog=length(ce.endog), n_exog=length(ce.exog),
                    n_params=length(ce.param_index),
                )
                y_ss_base = copy(ss_use.values)
                θ_c = copy(θ_full)
                st_idx_c = copy(state_idx)
                ct_idx_c = copy(ctrl_idx)
                fr_idx_c = copy(free_idx)
                trans_fn = (x, a, ε, _θ) -> begin
                    y_lag = copy(y_ss_base)
                    @inbounds for (k, si) in enumerate(st_idx_c)
                        y_lag[si] = x[k]
                    end
                    y_cur = copy(y_ss_base)
                    @inbounds for (k, ci) in enumerate(ct_idx_c)
                        y_cur[ci] = a[k]
                    end
                    ε_eff = is_id_L ? Float64.(ε) : (L_const * Float64.(ε))
                    x0_f = y_cur[fr_idx_c]
                    f_tr! = (F, xf) -> begin
                        @inbounds for (k, fi) in enumerate(fr_idx_c)
                            y_cur[fi] = xf[k]
                        end
                        residual!(F, k_tr, y_cur, y_lag, y_cur, ε_eff, θ_c)
                    end
                    res_tr = _solve_nonlinear_dogleg(f_tr!, x0_f; abstol=1e-10, maxiters=80)
                    @inbounds for (k, fi) in enumerate(fr_idx_c)
                        y_cur[fi] = res_tr.u[k]
                    end
                    return y_cur[st_idx_c]
                end
            end
        end
    end

    u_fn === nothing && throw(ArgumentError(
        "vfi_solver(::Economy): provide `@optimize` in `@model` or pass `utility=` explicitly."))
    β_val === nothing && throw(ArgumentError(
        "vfi_solver(::Economy): provide `@optimize` in `@model` or pass `beta=` explicitly."))

    return vfi_solver(spec;
                      utility=u_fn,
                      beta=β_val,
                      consumption=consumption,
                      controls=ctrl_list,
                      transition=trans_fn,
                      constraints=cons_use,
                      kwargs...)
end
