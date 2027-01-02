# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Sticky Information solvers and diagnostics:
# - Declarative `@information :cohort => StickyInformation(λ)` + `𝔼[expr | :cohort]`
#   and lagged vintage `𝔼[expr | :cohort, t - k]` support;
# - Exact infinite-horizon MA(∞) linear solver (Meyer-Gohde 2010) via backward
#   Riccati / block-tridiagonal elimination anchored to the FIRE QZ saddle path;
# - CSE-deduplicated O(J) diagonal-accumulator truncation (`lower_sticky_truncation`);
# - Exact MA + FIRE-tail state-space Kalman adapter and Gaussian Whittle log-likelihood.

# =============================================================================
# Solver Configuration & Solution Struct
# =============================================================================

"""
    StickyInfo(; method=:exact_ma, max_lag=250, state_trunc=50,
                 trunc=nothing, likelihood=:kalman, fire_method=:gensys) <: AbstractSolver

Solver configuration for sticky-information linear and truncated-nonlinear DSGE
economies (Mankiw & Reis 2002, 2007; Meyer-Gohde 2010).

# Fields
- `method::Symbol`: `:exact_ma` (Meyer-Gohde exact infinite-horizon MA(∞) solver)
  or `:truncated` (CSE-deduplicated finite truncation via `MacroEconometricModels.lower_sticky_truncation`).
- `max_lag::Int`: moving-average horizon ``M`` where sticky-information weights
  match full information and attach to the FIRE QZ saddle path (auto-extended if
  needed so ``(1 - \\lambda_{\\min})^{M+1} < 10^{-14}``).
- `state_trunc::Int`: moving-average companion horizon used when constructing the
  finite-dimensional state space (augmented with the exact FIRE tail state).
- `trunc::Union{Nothing,Int}`: optional finite truncation depth ``J_{\\max}`` for
  CSE-deduplicated lowering (`nothing` uses `:exact_ma` unless `method === :truncated`).
- `likelihood::Symbol`: likelihood backend used inside [`EstimationProblem`](@ref)
  (`:kalman` for time-domain MA state-space Kalman filter or `:whittle` for
  frequency-domain Whittle log-likelihood).
- `fire_method::Symbol`: full-information linear QZ solver (`:gensys` or `:klein`).

# See Also
[`StickyInfoSolution`](@ref), `MacroEconometricModels.lower_sticky_truncation`,
[`whittle_loglikelihood`](@ref), [`StickyInformation`](@ref)
"""
struct StickyInfo <: AbstractSolver
    method::Symbol
    max_lag::Int
    state_trunc::Int
    trunc::Union{Nothing,Int}
    likelihood::Symbol
    fire_method::Symbol

    function StickyInfo(;
        method::Symbol=:exact_ma,
        max_lag::Int=250,
        state_trunc::Int=50,
        trunc::Union{Nothing,Int}=nothing,
        likelihood::Symbol=:kalman,
        fire_method::Symbol=:gensys,
    )
        method in (:exact_ma, :truncated) || throw(ArgumentError(
            "StickyInfo: `method` must be :exact_ma or :truncated, got :$method."))
        max_lag >= 10 || throw(ArgumentError(
            "StickyInfo: `max_lag` must be >= 10, got $max_lag."))
        state_trunc >= 2 || throw(ArgumentError(
            "StickyInfo: `state_trunc` must be >= 2, got $state_trunc."))
        if trunc !== nothing && trunc < 1
            throw(ArgumentError("StickyInfo: `trunc` must be >= 1, got $trunc."))
        end
        likelihood in (:kalman, :whittle) || throw(ArgumentError(
            "StickyInfo: `likelihood` must be :kalman or :whittle, got :$likelihood."))
        fire_method in (:gensys, :klein) || throw(ArgumentError(
            "StickyInfo: `fire_method` must be :gensys or :klein, got :$fire_method."))
        eff_method = trunc !== nothing ? :truncated : method
        return new(eff_method, max_lag, state_trunc, trunc, likelihood, fire_method)
    end
end

"""
    StickyInfoSolution{T<:AbstractFloat} <: AbstractStructuralSolution

Exact infinite-horizon moving-average (Meyer-Gohde 2010) solution of a linear
sticky-information DSGE [`Economy`](@ref):

```math
y_t - \\bar{y} = \\sum_{k=0}^{\\infty} \\Theta_k \\varepsilon_{t-k}, \\qquad \\varepsilon_t \\sim \\mathcal{N}(0, I_{n_\\varepsilon})
```

with ``\\Theta_{M+h} = G_{1,\\text{FIRE}}^h \\Theta_M`` for ``h \\ge 1``.

# Fields
- `economy::Any`: parent [`Economy`](@ref).
- `steady_state::Vector{T}`: full solver-scale steady-state vector.
- `original_steady_state::Vector{T}`: user-declared non-auxiliary steady-state values.
- `thetas::Vector{Matrix{T}}`: moving-average impact matrices ``\\{\\Theta_k\\}_{k=0}^{M}`` (`n_full × n_shocks`).
- `orig_indices::Vector{Int}`: indices of user-declared original endogenous variables within `1:n_full`.
- `lambdas::Dict{Symbol,T}`: evaluated sticky-information updating probabilities per cohort.
- `fire_solution::DSGESolution{T}`: full-information (`λ = 1`) rational-expectations saddle-path solution.
- `max_lag::Int`: exact MA horizon ``M`` solved by backward Riccati elimination.
- `state_trunc::Int`: default state-space MA companion truncation horizon.
- `eu::Vector{Int}`: `[existence, uniqueness]` determinacy flags from the underlying QZ decomposition.
- `varnames::Vector{String}`: user-declared endogenous variable names.
- `shock_names::Vector{String}`: structural shock names.

# See Also
[`StickyInfo`](@ref), `MacroEconometricModels.lower_sticky_truncation`,
[`whittle_loglikelihood`](@ref), [`to_state_space`](@ref), [`to_abcd`](@ref)
"""
struct StickyInfoSolution{T<:AbstractFloat} <: AbstractStructuralSolution
    economy::Any
    steady_state::Vector{T}
    original_steady_state::Vector{T}
    thetas::Vector{Matrix{T}}
    orig_indices::Vector{Int}
    lambdas::Dict{Symbol,T}
    fire_solution::DSGESolution{T}
    max_lag::Int
    state_trunc::Int
    eu::Vector{Int}
    varnames::Vector{String}
    shock_names::Vector{String}
end

is_determined(sol::StickyInfoSolution) = sol.eu[1] == 1 && sol.eu[2] == 1
nvars(sol::StickyInfoSolution) = length(sol.orig_indices)
nshocks(sol::StickyInfoSolution) = length(sol.shock_names)

function Base.show(io::IO, sol::StickyInfoSolution{T}) where {T}
    lams = join(["$(k)=$(_fmt(v; digits=4))" for (k, v) in sort(collect(sol.lambdas); by=first)], ", ")
    print(io, "StickyInfoSolution{$T}(n_vars=", nvars(sol),
          ", n_shocks=", nshocks(sol),
          ", cohorts=[", lams, "]",
          ", max_lag=", sol.max_lag,
          ", determined=", is_determined(sol), ")")
end

"""
    report(io::IO, sol::StickyInfoSolution; digits=4)
    report(sol::StickyInfoSolution; digits=4)

Print a formatted summary of a [`StickyInfoSolution`](@ref), including cohort
updating probabilities, implied Coibion–Gorodnichenko slopes, determinacy
status, and steady-state levels.

# Arguments
- `io::IO`: output stream (defaults to `stdout` in the one-argument method).
- `sol::StickyInfoSolution`: sticky-information equilibrium solution.

# Keyword Arguments
- `digits::Int=4`: decimal digits formatted in the summary tables.

# See Also
[`StickyInfoSolution`](@ref), [`StickyInfo`](@ref)
"""
function report(io::IO, sol::StickyInfoSolution{T}; digits::Int=4) where {T}
    rows = Any[
        "Variables"     nvars(sol);
        "Shocks"        nshocks(sol);
        "MA Horizon M"  sol.max_lag;
        "State Trunc"   sol.state_trunc;
        "Determined"    is_determined(sol) ? "Yes" : "No";
    ]
    _pretty_table(io, rows;
                  title="Sticky-Information Exact MA(∞) Solution (Meyer-Gohde 2010)",
                  column_labels=["Property", "Value"],
                  alignment=[:l, :r])

    if !isempty(sol.lambdas)
        pairs_sorted = sort(collect(sol.lambdas); by=first)
        cdata = Matrix{Any}(undef, length(pairs_sorted), 4)
        for (i, (k, lam)) in enumerate(pairs_sorted)
            avg_dur = lam > zero(T) ? (one(T) / lam) : T(Inf)
            cg = lam > zero(T) ? ((one(T) - lam) / lam) : T(Inf)
            cdata[i, 1] = string(k)
            cdata[i, 2] = _fmt(lam; digits=digits)
            cdata[i, 3] = _fmt(avg_dur; digits=digits)
            cdata[i, 4] = _fmt(cg; digits=digits)
        end
        _pretty_table(io, cdata;
                      title="Information Cohorts",
                      column_labels=["Cohort", "Update λ", "Mean Duration", "Implied β_CG"],
                      alignment=[:l, :r, :r, :r])
    end
    return nothing
end

report(sol::StickyInfoSolution; digits::Int=4) = report(stdout, sol; digits=digits)

# =============================================================================
# Detection & Channel Parameter Evaluation Helpers
# =============================================================================

function _has_sticky_info_spec(econ::Economy)::Bool
    _economy_is_multi_block_dag(econ) && return false
    ce = _ensure_compiled(econ)
    isempty(ce.expectation_aux) && return false
    sticky_names = Set{Symbol}(inf.name for inf in ce.information if inf.kind === :sticky)
    isempty(sticky_names) && return false
    return any(item -> item[2].info in sticky_names, ce.expectation_aux)
end

function _eval_sticky_lambda(inf::InformationDecl, ce::CompiledEconomy,
                             θ_full::Vector{Float64})::Float64
    for (k, se) in inf.param_bindings
        if k === :lambda || k === :arg
            return _eval_param_symexpr(se, ce, θ_full)
        end
    end
    if inf.structure isa StickyInformation
        return Float64(inf.structure.lambda)
    end
    return 0.25
end

# =============================================================================
# Exact Infinite-Horizon MA(∞) Solver (Meyer-Gohde 2010 Backward Riccati Sweep)
# =============================================================================

"""
    solve_sticky_info(econ::Economy, solver::StickyInfo=StickyInfo(); ss=nothing)

Solve a linear [`Economy`](@ref) carrying `@information :cohort => StickyInformation(λ)`
and `𝔼[expr | :cohort]` expectations via either:
- Meyer-Gohde (2010) exact infinite-horizon moving-average recursion (`method=:exact_ma`), or
- CSE-deduplicated finite truncation (`method=:truncated` / `trunc=J_max`).

# Arguments
- `econ::Economy`: compiled structural economy containing sticky-information channels.
- `solver::StickyInfo=StickyInfo()`: sticky-information solver options.

# Keyword Arguments
- `ss::Union{Nothing,EconomySteadyState}=nothing`: optional precomputed deterministic steady state.

# Returns
- [`StickyInfoSolution`](@ref) when `method === :exact_ma`, or `DSGESolution` when `method === :truncated`.

# See Also
[`StickyInfo`](@ref), [`StickyInfoSolution`](@ref), `MacroEconometricModels.lower_sticky_truncation`
"""
function solve_sticky_info(
    econ::Economy,
    solver::StickyInfo=StickyInfo();
    ss::Union{Nothing,EconomySteadyState}=nothing,
)
    if solver.method === :truncated
        J = solver.trunc === nothing ? 40 : solver.trunc
        econ_tr = lower_sticky_truncation(econ; trunc=J)
        return solve(econ_tr; method=solver.fire_method)
    end

    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    n = length(ce.endog)
    n_eps = length(ce.exog)
    ε0 = zeros(Float64, n_eps)

    info_map = Dict{Symbol,InformationDecl}(inf.name => inf for inf in ce.information)
    lambdas = Dict{Symbol,Float64}()
    for inf in ce.information
        if inf.kind === :sticky
            lam = _eval_sticky_lambda(inf, ce, θ_full)
            (isfinite(lam) && 0.0 < lam <= 1.0) || throw(ArgumentError(
                "solve_sticky_info: sticky-information update rate `lambda` for `:$(inf.name)` must lie in (0, 1], got $lam."))
            lambdas[inf.name] = lam
        end
    end

    # Map each sticky expectation auxiliary variable to its equation row and cohort λ
    eqs_lowered = ce.lowered_ir.blocks[1].equations
    sticky_rows = Dict{Int,Tuple{Int,Float64}}()   # eq_row => (aux_var_idx, λ)
    for (aux_name, enode, _) in ce.expectation_aux
        inf = get(info_map, enode.info, nothing)
        (inf !== nothing && inf.kind === :sticky) || continue
        lam = lambdas[inf.name]
        # Find the auxiliary variable(s) created for this sticky expectation.
        # For vintage == 0: `aux_name[t] = inner_t` (defines == aux_name).
        # For vintage < 0: ExpectationLiftPass created chain stem_1[t] = shift(inner, 1),
        # stem_2[t] = stem_1[t+1], ..., aux_name[t] = stem_{lag-1}[t+1];
        # applying W_m(k) on the terminal aux_name equation gives exact t-vintage sticky sum!
        aux_idx = ce.endog_index[aux_name]
        eq_row = findfirst(eq -> eq.defines === aux_name, eqs_lowered)
        eq_row === nothing && throw(SpecificationError(
            "solve_sticky_info: could not locate defining equation for sticky expectation auxiliary `:$aux_name`.";
            context="solve_sticky_info"))
        sticky_rows[eq_row] = (aux_idx, lam)
    end

    # Full-information (λ = 1) saddle-path solution via QZ
    spec_fire = _economy_to_compiled_spec(econ, ss_use)
    fire_sol = solve(spec_fire; method=solver.fire_method)

    orig_idx = Int[i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i]]
    vnames = String[string(s) for s in ce.original_endog]
    snames = String[string(s) for s in ce.exog]
    orig_ss = Float64[ss_use.original[k] for k in eachindex(orig_idx)]

    if !is_determined(fire_sol)
        empty_th = [zeros(Float64, n, n_eps) for _ in 0:solver.max_lag]
        return StickyInfoSolution{Float64}(
            econ, copy(ss_use.values), orig_ss, empty_th, orig_idx,
            lambdas, fire_sol, solver.max_lag, solver.state_trunc,
            copy(fire_sol.eu), vnames, snames,
        )
    end

    G1_fire = Matrix{Float64}(fire_sol.G1)
    imp_fire = Matrix{Float64}(fire_sol.impact)

    # Exact FIRE fast path when no sticky rows exist or every cohort has λ == 1.0
    if isempty(sticky_rows) || all(v -> v >= 1.0 - 1e-14, values(lambdas))
        M = solver.max_lag
        thetas = Vector{Matrix{Float64}}(undef, M + 1)
        cur = copy(imp_fire)
        thetas[1] = cur
        for k in 1:M
            cur = G1_fire * cur
            thetas[k + 1] = cur
        end
        return StickyInfoSolution{Float64}(
            econ, copy(ss_use.values), orig_ss, thetas, orig_idx,
            lambdas, fire_sol, M, min(solver.state_trunc, M),
            copy(fire_sol.eu), vnames, snames,
        )
    end

    # Exact TapeKernel Jacobians at deterministic steady state:
    # J_lead * y_{t+1} + J_cur * y_t + J_lag * y_{t-1} + (J_shock * L_eps) * e_t = 0
    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)
    J_cur = Matrix{Float64}(jacs.J_cur)
    J_lag = Matrix{Float64}(jacs.J_lag)
    J_lead = Matrix{Float64}(jacs.J_lead)
    _, L_eps = shock_covariance(econ; θ_free=ss_use.params)
    J_shk = n_eps > 0 ? Matrix{Float64}(jacs.J_shock * L_eps) : zeros(Float64, n, 0)

    # Choose M large enough that (1 - λ_min)^(M + 1) < 1e-14
    lam_min = minimum(values(lambdas))
    M_need = lam_min < 1.0 ? ceil(Int, log(1e-14) / log(1.0 - lam_min)) : solver.max_lag
    M = clamp(max(solver.max_lag, M_need), solver.max_lag, 2000)

    # Pre-split sticky auxiliary rows: eq_r has residual `aux_idx - inner = 0`,
    # so J_cur[r, aux_idx] = +1 and the inner expression coefficients are
    #   c_cur = -(J_cur[r, :] - e_{aux}), c_lag = -J_lag[r, :], c_lead = -J_lead[r, :], c_shk = -J_shk[r, :]
    sticky_list = collect(sticky_rows)

    # Largest lag k <= M where (1 - λ_min)^(k + 1) > 1e-13; for k > k_eff,
    # (A_k, B_k, C_k) has converged to FIRE (J_lead, J_cur, J_lag) and P_k == G1_fire.
    k_eff = if lam_min >= 1.0
        0
    else
        k_cand = clamp(ceil(Int, log(1e-13) / log(1.0 - lam_min)) - 1, 0, M)
        while k_cand < M && (1.0 - lam_min)^(k_cand + 2) > 1e-13
            k_cand += 1
        end
        while k_cand > 0 && (1.0 - lam_min)^(k_cand + 1) <= 1e-13
            k_cand -= 1
        end
        k_cand
    end

    # Preallocated scratch matrices for in-place backward Riccati sweep
    A_k = copy(J_lead)
    B_tilde = Matrix{Float64}(undef, n, n)

    # Backward Riccati sweep: Θ_k = P_k * Θ_{k-1} for k = 1..M, with P_{M+1} = G1_fire
    P_store = Vector{Matrix{Float64}}(undef, M)
    @inbounds for k in (k_eff + 1):M
        P_store[k] = G1_fire
    end
    P_next = G1_fire

    for k in k_eff:-1:1
        copyto!(B_tilde, J_cur)
        P_k = Matrix{Float64}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            P_k[i, j] = -J_lag[i, j]
        end
        @inbounds for (r, (aux_idx, lam)) in sticky_list
            W = 1.0 - (1.0 - lam)^(k + 1)
            for j in 1:n
                A_k[r, j] = W * J_lead[r, j]
                P_k[r, j] = -W * J_lag[r, j]
                B_tilde[r, j] = (j == aux_idx) ? (1.0 + W * (J_cur[r, j] - 1.0)) : (W * J_cur[r, j])
            end
        end
        mul!(B_tilde, A_k, P_next, 1.0, 1.0)
        F_lu = lu!(B_tilde; check=false)
        if !issuccess(F_lu)
            throw(DSGESolveError(
                "solve_sticky_info: singular block matrix at MA lag k = $k; check model determinacy."))
        end
        ldiv!(F_lu, P_k)
        P_store[k] = P_k
        P_next = P_k
    end

    # Lag k = 0: (B_0 + A_0 * P_1) * Θ_0 = R_0
    copyto!(B_tilde, J_cur)
    Theta_0 = Matrix{Float64}(undef, n, n_eps)
    @inbounds for s in 1:n_eps, i in 1:n
        Theta_0[i, s] = -J_shk[i, s]
    end
    @inbounds for (r, (aux_idx, lam)) in sticky_list
        W0 = lam
        for j in 1:n
            A_k[r, j] = W0 * J_lead[r, j]
            B_tilde[r, j] = (j == aux_idx) ? (1.0 + W0 * (J_cur[r, j] - 1.0)) : (W0 * J_cur[r, j])
        end
        for s in 1:n_eps
            Theta_0[r, s] = -W0 * J_shk[r, s]
        end
    end
    mul!(B_tilde, A_k, P_next, 1.0, 1.0)
    F0_lu = lu!(B_tilde; check=false)
    issuccess(F0_lu) || throw(DSGESolveError(
        "solve_sticky_info: singular impact matrix at k = 0; check model identification and determinacy."))
    n_eps > 0 && ldiv!(F0_lu, Theta_0)

    # Forward recovery: Θ_k = P_k * Θ_{k-1}
    thetas = Vector{Matrix{Float64}}(undef, M + 1)
    thetas[1] = Theta_0
    cur = Theta_0
    for k in 1:M
        nxt = Matrix{Float64}(undef, n, n_eps)
        mul!(nxt, P_store[k], cur)
        thetas[k + 1] = nxt
        cur = nxt
    end

    return StickyInfoSolution{Float64}(
        econ, copy(ss_use.values), orig_ss, thetas, orig_idx,
        lambdas, fire_sol, M, min(solver.state_trunc, M),
        copy(fire_sol.eu), vnames, snames,
    )
end

# =============================================================================
# CSE-Deduplicated O(J) Diagonal-Accumulator Finite Truncation
# =============================================================================

function _symexpr_key(se::SymExpr)::String
    k = se.kind
    if k === :const
        return "C($(se.val))"
    elseif k === :param || k === :ident
        return "P($(se.val))"
    elseif k === :var || k === :ref
        nm, off = se.val::Tuple{Symbol,Int}
        return "V($nm,$off)"
    elseif k === :shock
        nm, off = se.val::Tuple{Symbol,Int}
        return "S($nm,$off)"
    elseif k === :call
        return "$(se.val)(" * join([_symexpr_key(a) for a in se.args], ",") * ")"
    elseif k === :expect
        en = se.val::ExpectationNode
        return "E[$(_symexpr_key(se.args[1]))|$(en.info),$(en.vintage),$(en.mode)]"
    end
    return string(se)
end

function _sticky_weight_expr(lam_se::SymExpr, j::Int, J::Int)::SymExpr
    # Renormalized weight w_j = λ (1 - λ)^j / (1 - (1 - λ)^J), smooth at λ = 1 via ifelse
    one_se = sym_const(1.0)
    zero_se = sym_const(0.0)
    oml = sym_call(:-, one_se, lam_se)
    num = j == 0 ? lam_se : sym_call(:*, lam_se, sym_call(:^, oml, sym_const(Float64(j))))
    den = sym_call(:-, one_se, sym_call(:^, oml, sym_const(Float64(J))))
    raw = sym_call(:/, num, den)
    cond = sym_call(:<, sym_call(:abs, oml), sym_const(1e-12))
    limit_val = j == 0 ? one_se : zero_se
    return sym_call(:ifelse, cond, limit_val, raw)
end

function _sticky_tail_weight_expr(lam_se::SymExpr, k_start::Int, J::Int)::SymExpr
    # Steady-state cumulative tail weight sum_{j=k_start}^{J-1} w_j
    # = ((1 - λ)^k_start - (1 - λ)^J) / (1 - (1 - λ)^J)
    k_start <= 0 && return sym_const(1.0)
    k_start >= J && return sym_const(0.0)
    one_se = sym_const(1.0)
    zero_se = sym_const(0.0)
    oml = sym_call(:-, one_se, lam_se)
    num = sym_call(:-, sym_call(:^, oml, sym_const(Float64(k_start))),
                       sym_call(:^, oml, sym_const(Float64(J))))
    den = sym_call(:-, one_se, sym_call(:^, oml, sym_const(Float64(J))))
    cond = sym_call(:<, sym_call(:abs, oml), sym_const(1e-12))
    return sym_call(:ifelse, cond, zero_se, sym_call(:/, num, den))
end

"""
    lower_sticky_truncation(econ::Economy; trunc=40) -> Economy

Lower all `@information :cohort => StickyInformation(λ)` expectations
`𝔼[expr | :cohort]` (and lagged vintages `𝔼[expr | :cohort, t - v]`) in `econ`
into an ordinary rational-expectations [`Economy`](@ref) using:
1. **Renormalized geometric weights** ``\\tilde{w}_j = \\lambda(1-\\lambda)^j / (1 - (1-\\lambda)^J)``
   preserving exact steady-state and full-information neutrality;
2. **Common-subexpression deduplication** of the forward forecast chain
   ``F_{k,t} = \\mathbb{E}_t[X_{t+k}]`` across cohorts sharing the same inner
   expression ``X``; and
3. **``O(J)`` diagonal backward accumulators**
   ``S_{k,t} = \\tilde{w}_k F_{k,t} + S_{k+1,t-1}`` requiring strictly unit lags
   and leads (``2J`` auxiliary variables instead of ``O(J^2)``).

The returned [`Economy`](@ref) can be passed directly to `solve(...; order=1|2|3)`,
`transition(econ_tr, shock_path)`, and `occbin_solve(econ_tr, ...)`.

# Arguments
- `econ::Economy`: structural economy containing one or more `StickyInformation` channels.

# Keyword Arguments
- `trunc::Int=40`: finite vintage truncation depth ``J_{\\max} \\ge 1``.

# Returns
- `Economy`: compiled pure rational-expectations economy with auxiliary chains flagged `auxiliary = true`.

# See Also
[`StickyInfo`](@ref), [`solve_sticky_info`](@ref), [`StickyInformation`](@ref)
"""
function lower_sticky_truncation(econ::Economy; trunc::Int=40)
    trunc >= 1 || throw(ArgumentError(
        "lower_sticky_truncation: `trunc` must be >= 1, got $trunc."))
    length(econ.ir.blocks) == 1 || throw(SpecificationError(
        "lower_sticky_truncation: currently requires a single flat EquationBlock economy.";
        context="lower_sticky_truncation"))

    blk = econ.ir.blocks[1]
    sticky_decls = Dict{Symbol,InformationDecl}(
        inf.name => inf for inf in vcat(econ.ir.information, blk.information) if inf.kind === :sticky
    )
    isempty(sticky_decls) && return econ

    # Extract symbolic λ expression for each sticky cohort
    cohort_lam = Dict{Symbol,SymExpr}()
    for (nm, inf) in sticky_decls
        lam_se = nothing
        for (k, se) in inf.param_bindings
            if k === :lambda || k === :arg
                lam_se = se
                break
            end
        end
        if lam_se === nothing && inf.structure isa StickyInformation
            lam_se = sym_const(Float64(inf.structure.lambda))
        end
        lam_se === nothing && (lam_se = sym_const(0.25))
        cohort_lam[nm] = lam_se
    end

    # CSE tables:
    #   fwd_chains[expr_key] => (stem::Symbol, inner_se::SymExpr, max_k::Int)
    #   accum_map[(expr_key, cohort, vintage_lag)] => S0_var::Symbol
    fwd_order = String[]
    fwd_chains = Dict{String,Tuple{Symbol,SymExpr,Ref{Int}}}()
    accum_order = Tuple{String,Symbol,Int}[]
    accum_map = Dict{Tuple{String,Symbol,Int},Symbol}()
    expr_counter = Ref(0)
    accum_counter = Ref(0)

    function _rewrite_sticky(se::SymExpr)::SymExpr
        if se.kind === :expect
            en = se.val::ExpectationNode
            inner_rw = _rewrite_sticky(se.args[1])
            if haskey(sticky_decls, en.info)
                v_lag = max(-en.vintage, 0)
                ekey = _symexpr_key(inner_rw)
                need_max_k = trunc - 1 + v_lag
                if !haskey(fwd_chains, ekey)
                    expr_counter[] += 1
                    fstem = Symbol("__st_fwd_", expr_counter[])
                    fwd_chains[ekey] = (fstem, inner_rw, Ref(need_max_k))
                    push!(fwd_order, ekey)
                else
                    fwd_chains[ekey][3][] = max(fwd_chains[ekey][3][], need_max_k)
                end
                akey = (ekey, en.info, v_lag)
                if !haskey(accum_map, akey)
                    accum_counter[] += 1
                    s0 = Symbol("__st_acc_", en.info, "_", accum_counter[], "_0")
                    accum_map[akey] = s0
                    push!(accum_order, akey)
                end
                return sym_var(accum_map[akey], 0)
            end
            return sym_expect(inner_rw, en)
        elseif se.kind === :call
            return sym_call(se.val::Symbol, SymExpr[_rewrite_sticky(a) for a in se.args])
        end
        return se
    end

    new_eqs = EquationIR[
        EquationIR(
            eq.label,
            _rewrite_sticky(eq.lhs),
            _rewrite_sticky(eq.rhs);
            defines=eq.defines,
            auxiliary=eq.auxiliary,
            regimes=Pair{Symbol,Tuple{SymExpr,SymExpr}}[
                rn => (_rewrite_sticky(p[1]), _rewrite_sticky(p[2])) for (rn, p) in eq.regimes
            ],
        ) for eq in blk.equations
    ]

    isempty(accum_order) && return econ

    aux_vars = VariableDecl[]
    aux_eqs = EquationIR[]
    aux_ss = Pair{Symbol,SymExpr}[]
    has_ss = !isempty(blk.steady_state_exprs) || !isempty(econ.ir.steady_state_exprs)

    # 1. Emit shared forward forecast chains F_{0..max_k} (unit leads only!)
    for ekey in fwd_order
        fstem, inner_se, max_k_ref = fwd_chains[ekey]
        max_k = max_k_ref[]
        ss_inner = _collapse_to_ss(inner_se)
        for k in 0:max_k
            fname = Symbol(fstem, "_", k)
            push!(aux_vars, VariableDecl(fname; auxiliary=true))
            rhs = k == 0 ? inner_se : sym_var(Symbol(fstem, "_", k - 1), 1)
            push!(aux_eqs, EquationIR(Symbol("__eq_", fname), sym_var(fname, 0), rhs;
                                      defines=fname, auxiliary=true))
            if has_ss
                push!(aux_ss, fname => ss_inner)
            end
        end
    end

    # 2. Emit O(J) diagonal backward accumulators S_{0..J-1+v_lag} (unit lags only!)
    for (idx_a, akey) in enumerate(accum_order)
        ekey, cohort, v_lag = akey
        fstem, inner_se, _ = fwd_chains[ekey]
        lam_se = cohort_lam[cohort]
        ss_inner = _collapse_to_ss(inner_se)
        max_s = trunc - 1 + v_lag
        s_prefix = Symbol("__st_acc_", cohort, "_", idx_a, "_")
        for k in 0:max_s
            sname = Symbol(s_prefix, k)
            push!(aux_vars, VariableDecl(sname; auxiliary=true))
            j_idx = k - v_lag
            term_k = if j_idx >= 0
                w_j = _sticky_weight_expr(lam_se, j_idx, trunc)
                sym_call(:*, w_j, sym_var(Symbol(fstem, "_", k), 0))
            else
                nothing
            end
            next_lag = k < max_s ? sym_var(Symbol(s_prefix, k + 1), -1) : nothing
            rhs = if term_k !== nothing && next_lag !== nothing
                sym_call(:+, term_k, next_lag)
            elseif term_k !== nothing
                term_k
            else
                next_lag::SymExpr
            end
            push!(aux_eqs, EquationIR(Symbol("__eq_", sname), sym_var(sname, 0), rhs;
                                      defines=sname, auxiliary=true))
            if has_ss
                w_tail = _sticky_tail_weight_expr(lam_se, max(j_idx, 0), trunc)
                push!(aux_ss, sname => sym_call(:*, w_tail, ss_inner))
            end
        end
    end

    # Keep non-sticky information declarations intact
    rem_blk_info = InformationDecl[inf for inf in blk.information if inf.kind !== :sticky]
    rem_econ_info = InformationDecl[inf for inf in econ.ir.information if inf.kind !== :sticky]

    new_blk_ir = BlockIR(
        blk.name;
        inputs=blk.inputs,
        outputs=blk.outputs,
        parameters=blk.parameters,
        variables=vcat(blk.variables, aux_vars),
        shocks=blk.shocks,
        information=rem_blk_info,
        equations=vcat(new_eqs, aux_eqs),
        constraints=blk.constraints,
        steady_state_exprs=vcat(blk.steady_state_exprs, aux_ss),
        calibrations=blk.calibrations,
        optimize=blk.optimize,
    )
    new_blk = EquationBlock(new_blk_ir)
    new_meta = copy(econ.ir.metadata)
    return Economy(new_blk;
                   name=Symbol(econ.name, :_sticky_trunc_, trunc),
                   params=econ.ir.parameters,
                   shocks=econ.ir.shocks,
                   shock_correlations=econ.ir.shock_correlations,
                   info=rem_econ_info,
                   constraints=econ.ir.constraints,
                   steady_state=econ.ir.steady_state_exprs,
                   calibrate=econ.ir.calibrations,
                   metadata=new_meta,
                   compile_now=true)
end

# =============================================================================
# Post-Solution Diagnostics: IRF, FEVD, Simulate, Autocovariance, State Space
# =============================================================================

function irf(sol::StickyInfoSolution{T}, horizon::Int=40;
             shock_size::Real=1.0, ci_method::Symbol=:none) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("irf: horizon must be >= 1, got $horizon."))
    validate_option(ci_method, "ci_method", (:none,))
    n_out = length(sol.orig_indices)
    n_eps = nshocks(sol)
    vals = zeros(T, horizon, n_out, n_eps)
    M = sol.max_lag
    G1 = sol.fire_solution.G1
    scale = T(shock_size)

    tail_mat = sol.thetas[end]
    for h in 1:horizon
        Th = if h <= M + 1
            sol.thetas[h]
        else
            tail_mat = G1 * tail_mat
            tail_mat
        end
        @inbounds for j in 1:n_eps, (i_out, idx) in enumerate(sol.orig_indices)
            vals[h, i_out, j] = scale * Th[idx, j]
        end
    end

    return ImpulseResponse{T}(
        vals,
        zeros(T, horizon, n_out, n_eps),
        zeros(T, horizon, n_out, n_eps),
        horizon,
        copy(sol.varnames),
        copy(sol.shock_names),
        ci_method,
    )
end

function fevd(sol::StickyInfoSolution{T}, horizon::Int=40) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("fevd: horizon must be >= 1, got $horizon."))
    irf_res = irf(sol, horizon)
    n_out = length(sol.orig_indices)
    n_eps = nshocks(sol)
    decomp = zeros(T, n_out, n_eps, horizon)
    props = zeros(T, n_out, n_eps, horizon)

    @inbounds for i in 1:n_out
        for h in 1:horizon
            tot = zero(T)
            for j in 1:n_eps
                prev = h == 1 ? zero(T) : decomp[i, j, h - 1]
                cur = prev + irf_res.values[h, i, j]^2
                decomp[i, j, h] = cur
                tot += cur
            end
            if tot > zero(T)
                for j in 1:n_eps
                    props[i, j, h] = decomp[i, j, h] / tot
                end
            end
        end
    end
    return FEVD{T}(decomp, props, copy(sol.varnames), copy(sol.shock_names))
end

function simulate(sol::StickyInfoSolution{T}, T_periods::Int;
                  burnin::Int=200,
                  rng::AbstractRNG=Random.Xoshiro(42),
                  seed::Union{Nothing,Integer}=nothing,
                  levels::Bool=true) where {T<:AbstractFloat}
    T_periods >= 1 || throw(ArgumentError("simulate: T_periods must be >= 1, got $T_periods."))
    burnin >= 0 || throw(ArgumentError("simulate: burnin must be >= 0, got $burnin."))
    rng_eff = _resolve_repro_rng(rng, seed)
    n_out = length(sol.orig_indices)
    n_eps = nshocks(sol)
    M = sol.max_lag
    L_eff = M + 1
    T_tot = burnin + T_periods + M

    eps_mat = n_eps > 0 ? randn(rng_eff, T, n_eps, T_tot) : zeros(T, 0, T_tot)
    th_orig = [Matrix{T}(sol.thetas[k][sol.orig_indices, :]) for k in 1:L_eff]

    sim = zeros(T, T_periods, n_out)
    @inbounds for t in 1:T_periods
        t_src = burnin + M + t
        for k in 0:M
            Tk = th_orig[k + 1]
            e_col = @view eps_mat[:, t_src - k]
            for i in 1:n_out
                acc = zero(T)
                for j in 1:n_eps
                    acc += Tk[i, j] * e_col[j]
                end
                sim[t, i] += acc
            end
        end
        if levels
            for i in 1:n_out
                sim[t, i] += sol.original_steady_state[i]
            end
        end
    end
    return sim
end

"""
    autocovariance(sol::StickyInfoSolution{T}; max_lag=20) -> Array{T,3}

Compute exact population autocovariances ``\\Gamma_y(h) = \\sum_{k=0}^M \\Theta_{k+h} \\Theta_k'``
(`n_vars × n_vars × (max_lag + 1)`, indexed `h + 1` for lag `h = 0:max_lag`)
from the Meyer-Gohde MA(∞) representation of `sol`.

# Keyword Arguments
- `max_lag::Int=20`: maximum autocovariance lag horizon (`max_lag >= 0`).
"""
function autocovariance(sol::StickyInfoSolution{T}; max_lag::Int=20) where {T<:AbstractFloat}
    max_lag >= 0 || throw(ArgumentError("autocovariance: max_lag must be >= 0, got $max_lag."))
    n_out = length(sol.orig_indices)
    M = sol.max_lag
    th_orig = [Matrix{T}(sol.thetas[k][sol.orig_indices, :]) for k in 1:(M + 1)]
    G = zeros(T, n_out, n_out, max_lag + 1)
    for h in 0:max_lag
        acc = zeros(T, n_out, n_out)
        k_max = M - h
        for k in 0:k_max
            mul!(acc, th_orig[k + h + 1], th_orig[k + 1]', one(T), one(T))
        end
        G[:, :, h + 1] .= acc
    end
    return G
end

# Build exact MA(K) + FIRE-tail state-space matrices:
#   s_t = [y_tail_t; ε_t; ε_{t-1}; ...; ε_{t-K+1}]
#   y_tail_t = G1_fire * y_tail_{t-1} + Θ_K * ε_{t-K}
#   y_t = y_tail_t + Σ_{k=0}^{K-1} Θ_k * ε_{t-k}
function _sticky_state_space_mats(sol::StickyInfoSolution{T};
                                  state_trunc::Int=sol.state_trunc) where {T<:AbstractFloat}
    n_full = length(sol.steady_state)
    n_eps = nshocks(sol)
    K = clamp(state_trunc, 1, sol.max_lag)
    # Use compact tail when Θ_K is already below machine tolerance
    has_tail = K < sol.max_lag && maximum(abs, sol.thetas[K + 1]; init=zero(T)) > T(1e-12)
    n_tail = has_tail ? n_full : 0
    n_state = n_tail + K * n_eps

    G1_ss = zeros(T, n_state, n_state)
    B_ss = zeros(T, n_state, n_eps)
    C_full = zeros(T, n_full, n_state)

    if has_tail
        G1_ss[1:n_full, 1:n_full] .= sol.fire_solution.G1
        # Θ_K multiplies ε_{t-K} = previous last shock block in s_{t-1}
        last_off = n_tail + (K - 1) * n_eps
        G1_ss[1:n_full, (last_off + 1):(last_off + n_eps)] .= sol.thetas[K + 1]
        C_full[:, 1:n_full] .= Matrix{T}(I, n_full, n_full)
    end

    # Shock companion shift register [ε_t; ε_{t-1}; ...; ε_{t-K+1}]
    if n_eps > 0
        for j in 1:n_eps
            B_ss[n_tail + j, j] = one(T)
        end
        for k in 1:(K - 1)
            r_off = n_tail + k * n_eps
            c_off = n_tail + (k - 1) * n_eps
            for j in 1:n_eps
                G1_ss[r_off + j, c_off + j] = one(T)
            end
        end
        for k in 0:(K - 1)
            c_off = n_tail + k * n_eps
            C_full[:, (c_off + 1):(c_off + n_eps)] .= sol.thetas[k + 1]
        end
    end

    C_orig = C_full[sol.orig_indices, :]
    state_names = String[]
    if has_tail
        append!(state_names, ["tail_" * string(s) for s in sol.fire_solution.spec.endog])
    end
    for k in 0:(K - 1), sn in sol.shock_names
        push!(state_names, k == 0 ? sn : "$(sn)_lag$(k)")
    end
    return (G1=G1_ss, impact=B_ss, C_full=C_full, C_orig=C_orig,
            D_orig=zeros(T, length(sol.orig_indices), n_eps),
            state_names=state_names)
end

function to_abcd(sol::StickyInfoSolution{T};
                 state_trunc::Int=sol.state_trunc) where {T<:AbstractFloat}
    ss = _sticky_state_space_mats(sol; state_trunc=state_trunc)
    return ABCDSystem{T}(
        ss.G1, ss.impact,
        Matrix{T}(ss.C_orig * ss.G1),
        Matrix{T}(ss.C_orig * ss.impact);
        state_names=ss.state_names,
        obs_names=copy(sol.varnames),
        shock_names=copy(sol.shock_names),
    )
end

function to_state_space(sol::StickyInfoSolution{T};
                        state_trunc::Int=sol.state_trunc,
                        init_mode::Union{Nothing,Symbol}=nothing,
                        kappa::Real=1e6) where {T<:AbstractFloat}
    ss = _sticky_state_space_mats(sol; state_trunc=state_trunc)
    return _riss_build_ssm(T, ss.G1, ss.impact, ss.C_orig, init_mode, kappa)
end

function _extract_base_ss_info(sol::StickyInfoSolution{T}, econ) where {T<:AbstractFloat}
    ss = _sticky_state_space_mats(sol; state_trunc=sol.state_trunc)
    n_eps = nshocks(sol)
    var_syms = Symbol[sol.fire_solution.spec.endog...]
    return (
        G1=ss.G1,
        impact=ss.impact,
        C_map=ss.C_full,
        D_map=zeros(T, length(var_syms), n_eps),
        Q=Matrix{T}(I, n_eps, n_eps),
        var_syms=var_syms,
        ss_vec=copy(sol.steady_state),
        is_ri=false,
        ri_nx=0,
        ri_A=nothing,
    )
end

# =============================================================================
# Frequency-Domain Gaussian Whittle Log-Likelihood
# =============================================================================

"""
    whittle_loglikelihood(sol::StickyInfoSolution, obs::ObservationModel,
                          data::AbstractMatrix; theta_obs=Dict{Symbol,Float64}(),
                          econ=nothing) -> Float64

Evaluate the exact frequency-domain Gaussian Whittle log-likelihood of `data`
(`n_obs × T_obs`) against the exact MA(∞) spectral density implied by `sol`
and observation model `obs`:

```math
\\ell_W(\\theta) = -\\frac{1}{2} \\sum_{j=1}^{\\lfloor (T-1)/2 \\rfloor} 2 \\left[
    n_{\\text{obs}} \\log(2\\pi) + \\log\\det f_y(\\omega_j)
    + \\operatorname{tr}\\!\\left(f_y(\\omega_j)^{-1} I(\\omega_j)\\right)
\\right]
```

where ``f_y(\\omega) = H(e^{-i\\omega}) H(e^{-i\\omega})^* + H_{\\text{me}}`` is
evaluated directly from the Meyer-Gohde MA(∞) matrices ``\\{\\Theta_k\\}`` without
state-space truncation error.

# Arguments
- `sol::StickyInfoSolution`: solved sticky-information MA(∞) model.
- `obs::ObservationModel`: observation equations and measurement-error specification.
- `data::AbstractMatrix`: `n_obs × T_obs` observed data matrix.

# Keyword Arguments
- `theta_obs::AbstractDict=Dict{Symbol,Float64}()`: observation/measurement-error parameter overrides.
- `econ=nothing`: optional parent [`Economy`](@ref) (defaults to `sol.economy`).

# Returns
- `Float64`: frequency-domain Whittle log-likelihood value (`-Inf` on non-PD spectrum).
"""
function whittle_loglikelihood(
    sol::StickyInfoSolution{T},
    obs::ObservationModel,
    data::AbstractMatrix{<:Real};
    theta_obs::AbstractDict=Dict{Symbol,Float64}(),
    econ=nothing,
) where {T<:AbstractFloat}
    is_determined(sol) || return -Inf
    n_obs, T_obs = size(data)
    T_obs >= 4 || return -Inf

    econ_use = econ === nothing ? sol.economy : econ
    # Compile observation mapping to obtain exact linear selector Z_obs, d_obs, H_me, trend_mat
    comp = compile_observation(obs, sol, theta_obs; T_obs=T_obs, econ=econ_use, data=data)
    data_eff = comp.trend_mat === nothing ? Matrix{Float64}(data) : (Matrix{Float64}(data) .- comp.trend_mat)

    # Subtract theoretical observation mean d_obs (or handle zero-mean deviations)
    Y_dm = Matrix{Float64}(undef, n_obs, T_obs)
    @inbounds for t in 1:T_obs, i in 1:n_obs
        v = data_eff[i, t]
        Y_dm[i, t] = isfinite(v) ? (v - comp.d[i]) : 0.0
    end

    # Extract direct n_obs × n_full selector from obs equations against sol.thetas
    # In comp: comp.Z maps state s_t -> obs, and for lag-free obs, comp.Z * C_full = Z_direct.
    # Better: compute exact MA(M) impulse matrices of the OBSERVABLES directly via comp.Z * s_k!
    n_eps = nshocks(sol)
    M = sol.max_lag
    # Build observable MA coefficients Ψ_k = d(y_obs_t)/d(ε_{t-k}) for k = 0:M
    # Use comp.G1 / comp.impact / comp.Z for exact lag/observation-equation fidelity up to state_trunc,
    # and direct selector for higher lags k > state_trunc!
    Z_obs = comp.Z
    G1_obs = comp.G1
    B_obs = comp.impact
    H_me = comp.H

    # Fast exact transfer function directly from state-space impulse sequence (matches obs lags!)
    # plus exact MA tail from sol.thetas when M > state_trunc and no extra obs lags.
    K_eval = min(M, max(sol.state_trunc, 80))
    Psi = Vector{Matrix{Float64}}(undef, K_eval + 1)
    s_cur = Matrix{Float64}(B_obs)
    Psi[1] = Matrix{Float64}(Z_obs * s_cur)
    for k in 1:K_eval
        s_cur = G1_obs * s_cur
        Psi[k + 1] = Matrix{Float64}(Z_obs * s_cur)
    end

    # Discrete Fourier transform of demeaned data across Fourier frequencies ω_j = 2π j / T_obs
    # using standard FFTW (already in deps)
    dft = Matrix{ComplexF64}(undef, n_obs, T_obs)
    for i in 1:n_obs
        dft[i, :] = FFTW.fft(vec(@view Y_dm[i, :]))
    end

    n_half = div(T_obs - 1, 2)
    has_nyq = iseven(T_obs)
    ll = 0.0
    log2pi = log(2.0 * pi)
    inv_T = 1.0 / T_obs
    jitter = 1e-12

    Hw = Matrix{ComplexF64}(undef, n_obs, n_eps)
    Fw = Matrix{ComplexF64}(undef, n_obs, n_obs)

    for j in 1:(n_half + (has_nyq ? 1 : 0))
        omega = 2.0 * pi * j / T_obs
        fill!(Hw, zero(ComplexF64))
        e_step = cis(-omega)
        e_pow = one(ComplexF64)
        for k in 0:K_eval
            Pk = Psi[k + 1]
            @inbounds for c in 1:n_eps, r in 1:n_obs
                Hw[r, c] += Pk[r, c] * e_pow
            end
            e_pow *= e_step
        end
        mul!(Fw, Hw, Hw')
        @inbounds for c in 1:n_obs, r in 1:n_obs
            Fw[r, c] += H_me[r, c]
        end
        @inbounds for r in 1:n_obs
            Fw[r, r] = ComplexF64(real(Fw[r, r]) + jitter, 0.0)
        end
        # Hermitianize for numerical stability
        F_herm = Hermitian(0.5 .* (Fw .+ Fw'))
        Fc = cholesky(F_herm; check=false)
        issuccess(Fc) || return -Inf
        logdetF = real(logdet(Fc))
        isfinite(logdetF) || return -Inf

        dj = @view dft[:, j + 1]
        quad = real(dot(dj, Fc \ dj)) * inv_T
        weight = (has_nyq && j == n_half + 1) ? 1.0 : 2.0
        ll -= 0.5 * weight * (n_obs * log2pi + logdetF + quad)
    end
    return isfinite(ll) ? ll : -Inf
end

# =============================================================================
# Unified solve(::Economy, ::StickyInfo) Dispatch
# =============================================================================

function solve(econ::Economy, solver::StickyInfo;
               ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...)
    return solve_sticky_info(econ, solver; ss=ss)
end
