# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Sims (2002) gensys solver for linear rational expectations models.

Solves: Gamma0 * y_t = Gamma1 * y_{t-1} + C + Psi * eps_t + Pi * eta_t
Returns: y_t = G1 * y_{t-1} + impact * eps_t + C_sol

Solution approach in `solve(:gensys)`: QZ core (`_solve_qz_quadratic`) supplies both
determinacy (`eu`) and the certified stable solvent `(G1, impact)`, with undetermined
coefficients retained strictly as a fallback when QZ does not certify (#1054).
"""

"""
    gensys(Gamma0, Gamma1, C, Psi, Pi; div=1.0+1e-8, cluster_tol=1e-6,
           rank_rtol=1e-8, f_lead=nothing) -> NamedTuple

Solve the linear rational expectations system via generalized Schur (QZ) decomposition (Sims 2002).

# Arguments
- `Gamma0::AbstractMatrix{T}`: contemporaneous coefficient matrix ``\\Gamma_0``.
- `Gamma1::AbstractMatrix{T}`: lagged coefficient matrix ``\\Gamma_1``.
- `C::AbstractVector{T}`: constant vector ``C``.
- `Psi::AbstractMatrix{T}`: exogenous shock impact matrix ``\\Psi``.
- `Pi::AbstractMatrix{T}`: expectational error loading matrix ``\\Pi``.

# Keyword Arguments
- `div::Real=1.0 + 1e-8`: dividing line between stable (``|\\lambda| < \\text{div}``) and unstable generalized eigenvalues.
- `cluster_tol::Real=1e-6`: tolerance for separating eigenvalues clustered near the unit circle.
- `rank_rtol::Real=1e-8`: relative singular-value tolerance for the Sims (2002) existence and uniqueness rank/span conditions.
- `f_lead::Union{Nothing,AbstractMatrix{T}}=nothing`: optional lead Jacobian matrix added back to ``\\Gamma_0 - \\Gamma_1`` when computing the steady-state constant `C_sol`.
- `warn_cluster::Bool=true`: emit a warning when generalized eigenvalues cluster near the unit circle within `cluster_tol`.

# Returns
- `NamedTuple`: `(G1, impact, C_sol, eu, eigenvalues)` where `eu = [exist, unique]` reports the Sims (2002) rank conditions (`1` = yes, `0` = no): existence checks `col span(Q₂Ψ) ⊆ col span(Q₂Π)` and uniqueness checks `row span(Q₁Π) ⊆ row span(Q₂Π)`.

# References
- Sims, C. A. (2002). Solving Linear Rational Expectations Models. *Computational Economics*, 20(1–2), 1–20.
"""
function gensys(Gamma0::AbstractMatrix{T}, Gamma1::AbstractMatrix{T},
                C::AbstractVector{T}, Psi::AbstractMatrix{T}, Pi::AbstractMatrix{T};
                div::Real=_qz_default_div(T),
                cluster_tol::Real=_qz_default_cluster_tol(T),
                rank_rtol::Real=_qz_default_rank_rtol(T),
                f_lead::Union{Nothing,AbstractMatrix{T}}=nothing,
                warn_cluster::Bool=true) where {T<:AbstractFloat}
    n = size(Gamma0, 1)

    # QZ (generalized Schur) decomposition for eigenvalue analysis
    F = schur(complex(Gamma0), complex(Gamma1))
    S = F.S; TT = F.T

    gev_mag = zeros(n)
    for i in 1:n
        gev_mag[i] = abs(S[i,i]) > eps(T) ? abs(TT[i,i] / S[i,i]) : Inf
    end

    divhat = _place_divhat(gev_mag, div, cluster_tol; warn_cluster=warn_cluster)
    stable_select = BitVector(gev_mag .< divhat)
    F_ordered = ordschur(F, stable_select)
    S = F_ordered.S; TT = F_ordered.T
    Q = F_ordered.Q; Z = F_ordered.Z
    nstab = count(stable_select)
    nunstab = n - nstab

    eigenvalues = Vector{ComplexF64}(undef, n)
    for i in 1:n
        eigenvalues[i] = abs(S[i,i]) > eps(T) ? TT[i,i] / S[i,i] : complex(T(Inf))
    end

    Qp = Q'

    # Existence/uniqueness via the Sims (2002) rank conditions ([T267]).
    sims = _sims_rank_eu(Qp, nstab, complex(Psi), complex(Pi); rank_rtol=rank_rtol)
    eu = copy(sims.eu)
    n_fwd = size(Pi, 2)

    # Build solution via QZ stable block following Sims (2002) Eq. (45):
    #   G1     = Z1 * S11^{-1} * (Q1 - Φ Q2) * Γ1
    #   impact = Z1 * S11^{-1} * (Q1 - Φ Q2) * Ψ
    # where Φ = (Q1 Π)(Q2 Π)^+. Including the (T12 - Φ T22) block makes auxiliary
    # expectation-state columns vanish identically on Sims-expanded systems so
    # G1[1:n_endog, 1:n_endog] and impact[1:n_endog, :] match solve(:gensys) to < 1e-12.
    if nstab > 0
        Z1 = Z[:, 1:nstab]
        S11 = S[1:nstab, 1:nstab]
        Q1 = Qp[1:nstab, :]

        if nunstab > 0 && n_fwd > 0
            Q2 = Qp[nstab+1:n, :]
            Q2Pi = Q2 * complex(Pi)
            Q1Pi = Q1 * complex(Pi)
            Q2Pi_pinv = pinv(Q2Pi; rtol=rank_rtol)
            Q1_adj = Q1 - Q1Pi * Q2Pi_pinv * Q2
        else
            Q1_adj = Q1
        end

        G1_c = Z1 * (S11 \ (Q1_adj * complex(Gamma1)))
        impact_c = Z1 * (S11 \ (Q1_adj * complex(Psi)))

        G1 = Matrix{T}(real(G1_c))
        impact = Matrix{T}(real(impact_c))
    else
        G1 = zeros(T, n, n)
        impact = zeros(T, n, size(Psi, 2))
    end

    # Compute solution constant: y_t = G1*y_{t-1} + impact*eps + C_sol.
    # For Sims state-expanded LinearDSGE, (Γ0 - Γ1) already contains the lead block via
    # ξ_t = E_t[y_{t+1,fwd}]; for legacy unaugmented n×n calls, f_lead adds it back.
    if norm(C) > eps(T)
        A_ss = (f_lead !== nothing && size(f_lead) == size(Gamma0)) ?
               (complex(Gamma0) - complex(Gamma1) + complex(f_lead)) :
               (complex(Gamma0) - complex(Gamma1))
        y_bar = real(Vector{T}(A_ss \ complex(C)))
        C_sol = (I - G1) * y_bar
    else
        C_sol = zeros(T, n)
    end

    (G1=G1, impact=impact, C_sol=C_sol, eu=eu, eigenvalues=eigenvalues)
end

"""
    gensys(ld::LinearDSGE{T}; kwargs...) -> NamedTuple

Solve a [`LinearDSGE`](@ref) via Sims (2002) `gensys`, slicing the Sims state-expanded
solution back to the `spec.n_endog` model variables.
"""
function gensys(ld::LinearDSGE{T}; kwargs...) where {T<:AbstractFloat}
    res = gensys(ld.Gamma0, ld.Gamma1, ld.C, ld.Psi, ld.Pi; kwargs...)
    n = ld.spec.n_endog
    G1_n = Matrix{T}(res.G1[1:n, 1:n])
    impact_n = Matrix{T}(res.impact[1:n, :])
    C_sol_n = Vector{T}(res.C_sol[1:n])
    ev_n = all(isfinite, G1_n) ? Vector{ComplexF64}(eigvals(G1_n)) : fill(ComplexF64(NaN), n)
    return (G1=G1_n, impact=impact_n, C_sol=C_sol_n, eu=res.eu, eigenvalues=ev_n)
end

function gensys(ld::LinearDSGE{T}, spec::_CompiledSpec{T}; kwargs...) where {T<:AbstractFloat}
    res = gensys(ld; kwargs...)
    return DSGESolution{T}(res.G1, res.impact, res.C_sol, res.eu, :gensys, res.eigenvalues, spec, ld)
end

"""
    _solve_undetermined_coefficients(spec::_CompiledSpec{T}) -> (G1, impact, eigenvalues)

Solve the first-order DSGE system via iterative undetermined coefficients.

From the linearized system: f₀·ŷ_t + f₁·ŷ_{t-1} + f_lead·E_t[ŷ_{t+1}] + f_ε·ε_t = 0

Guessing ŷ_t = G1·ŷ_{t-1} + M·ε_t and matching coefficients:
- G1 satisfies: (f₀ + f_lead·G1)·G1 + f₁ = 0 (quadratic matrix equation)
- M satisfies: (f₀ + f_lead·G1)·M + f_ε = 0

The iteration G1_{k+1} = -(f₀ + f_lead·G1_k)⁻¹·f₁ converges to the unique stable
solution. This method is robust to models with many static variables.
"""
function _solve_undetermined_coefficients(spec::_CompiledSpec{T};
        maxiter::Int=10000,
        tol::Real=(T === Float64 ? 1e-13 : max(T(1e-13), T(100) * eps(T))),
        f_0::Union{Nothing,AbstractMatrix{T}}=nothing,
        f_1::Union{Nothing,AbstractMatrix{T}}=nothing,
        f_lead::Union{Nothing,AbstractMatrix{T}}=nothing,
        f_eps::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    y_ss = spec.steady_state
    # Reuse caller-supplied Jacobians when given (avoids recomputing them a second time in the
    # perturbation path, now that #212 makes each _dsge_jacobian an exact AD pass); #225.
    f_0 = f_0 === nothing ? _dsge_jacobian(spec, y_ss, :current) : f_0
    f_1 = f_1 === nothing ? _dsge_jacobian(spec, y_ss, :lag) : f_1
    f_lead = f_lead === nothing ? _dsge_jacobian(spec, y_ss, :lead) : f_lead
    f_eps = f_eps === nothing ? _dsge_jacobian_shocks(spec, y_ss) : f_eps
    n = spec.n_endog

    # Iterative solution: G1_{k+1} = -(f_0 + f_lead * G1_k)^{-1} * f_1
    G1 = zeros(T, n, n)
    converged = false
    for iter in 1:maxiter
        A = f_0 + f_lead * G1
        G1_new = -(A \ f_1)
        diff = maximum(abs.(G1_new - G1))
        G1 = G1_new
        if diff < tol
            converged = true
            break
        end
    end

    # Impact: M = -(f_0 + f_lead * G1)^{-1} * f_eps
    A = f_0 + f_lead * G1
    impact = -(A \ f_eps)

    ev = eigvals(G1)
    (G1=G1, impact=impact, eigenvalues=ev, converged=converged)
end

# Read-only compiler firewall for solve(::_CompiledSpec): keeps the default RA
# linear :gensys path direct while decoupling HA, nonlinear SS, MadNLP perfect
# foresight, higher-order perturbation, projection, PFI, and VFI solvers.
function _compiled_solve_ha(spec::_CompiledSpec, method::Symbol, kwargs)
    ha_method = method === :gensys ? :ssj : method
    return _ha_solve(spec; method=ha_method, kwargs...)
end
_compiled_solve_compute_ss(spec::_CompiledSpec) = compute_steady_state(spec)
const _SILENT_DETERMINACY_WARN = Base.ScopedValues.ScopedValue(false)

# Compiler firewall (#1116/#1132): reuse `_UnspecializedLogThunk` so `ScopedValues.with`
# never specializes per internal estimation/MCMC/FD closure.
function _with_silent_determinacy(@nospecialize(f))
    return Base.ScopedValues.with(_UnspecializedLogThunk(f), _SILENT_DETERMINACY_WARN => true)
end

function _enforce_linear_determinacy(sol::DSGESolution, method::Symbol, kwargs)
    is_determined(sol) && return sol
    allow_indet = Bool(get(kwargs, :allow_indeterminate, false))
    check_det = Bool(get(kwargs, :check_determinacy, false)) || Bool(get(kwargs, :strict, false))
    silent = Bool(get(kwargs, :silent, false)) || _SILENT_DETERMINACY_WARN[]
    if check_det && !allow_indet
        reason = sol.eu[1] == 0 ?
            "no stable rational-expectations equilibrium exists (eu = $(sol.eu))" :
            "equilibrium is indeterminate / non-unique sunspot continuum (eu = $(sol.eu))"
        throw(DSGESolveError(
            "solve(method=:$method): $reason. " *
            "Check Blanchard–Kahn / Sims determinacy conditions (or pass allow_indeterminate=true to accept the particular QZ solution)."))
    elseif !allow_indet && !silent
        msg = sol.eu[1] == 0 ?
            "solve(method=:$method): no stable rational-expectations equilibrium exists (eu = $(sol.eu)); " *
            "irf/fevd/simulate will throw DSGESolveError unless allow_indeterminate=true." :
            "solve(method=:$method): equilibrium is indeterminate (eu = $(sol.eu), sunspot continuum); " *
            "returning the particular QZ representation. Pass allow_indeterminate=true to silence or check_determinacy=true (or strict=true) to error."
        @warn msg
    end
    return sol
end

function _compiled_solve_blanchard_kahn(spec::_CompiledSpec{T}, kwargs) where {T<:AbstractFloat}
    ld, f_lead = _linearize_with_lead(spec)
    sol = blanchard_kahn(ld, spec; div=get(kwargs, :div, _qz_default_div(T)),
                         cluster_tol=get(kwargs, :cluster_tol, _qz_default_cluster_tol(T)),
                         rank_rtol=get(kwargs, :rank_rtol, _qz_default_rank_rtol(T)),
                         sparse=get(kwargs, :sparse, :auto),
                         warn_cluster=Bool(get(kwargs, :warn_cluster, true)),
                         f_lead=f_lead)
    return _enforce_linear_determinacy(sol, :blanchard_kahn, kwargs)
end
_compiled_solve_perfect_foresight(spec::_CompiledSpec, kwargs) = perfect_foresight(spec; kwargs...)
function _compiled_solve_klein(spec::_CompiledSpec{T}, kwargs) where {T<:AbstractFloat}
    ld, f_lead = _linearize_with_lead(spec)
    sol = klein(ld, spec; div=get(kwargs, :div, _qz_default_div(T)),
                cluster_tol=get(kwargs, :cluster_tol, _qz_default_cluster_tol(T)),
                rank_rtol=get(kwargs, :rank_rtol, _qz_default_rank_rtol(T)),
                sparse=get(kwargs, :sparse, :auto),
                warn_cluster=Bool(get(kwargs, :warn_cluster, true)),
                f_lead=f_lead)
    return _enforce_linear_determinacy(sol, :klein, kwargs)
end
function _compiled_solve_perturbation(spec::_CompiledSpec{T}, kwargs) where {T<:AbstractFloat}
    # Forward the Sylvester-solver knobs and determinacy guard too.
    return perturbation_solver(spec;
        order=get(kwargs, :order, 2),
        gmres_tol=T(get(kwargs, :gmres_tol, default_abstol(T))),
        gmres_max_outer=get(kwargs, :gmres_max_outer, 20),
        sylvester_method=get(kwargs, :sylvester_method, :auto),
        sylvester_tol=T(get(kwargs, :sylvester_tol, default_abstol(T))),
        allow_indeterminate=Bool(get(kwargs, :allow_indeterminate, false)))
end
_compiled_solve_projection(spec::_CompiledSpec, kwargs) = collocation_solver(spec; kwargs...)
_compiled_solve_pfi(spec::_CompiledSpec, kwargs) = pfi_solver(spec; kwargs...)
_compiled_solve_vfi(spec::_CompiledSpec, kwargs) = vfi_solver(spec; kwargs...)

const _COMPILED_SOLVE_HOOKS = Dict{Symbol,Function}(
    :ha         => _compiled_solve_ha,
    :compute_ss => _compiled_solve_compute_ss,
)

const _COMPILED_SOLVE_DISPATCH = Dict{Symbol,Function}(
    :blanchard_kahn    => _compiled_solve_blanchard_kahn,
    :perfect_foresight => _compiled_solve_perfect_foresight,
    :klein             => _compiled_solve_klein,
    :perturbation      => _compiled_solve_perturbation,
    :projection        => _compiled_solve_projection,
    :pfi               => _compiled_solve_pfi,
    :vfi               => _compiled_solve_vfi,
)

function solve(spec::_CompiledSpec{T}; method::Symbol=:gensys, kwargs...) where {T<:AbstractFloat}
    if _spec_has_household(spec)
        if any(a -> !(a isa HouseholdSystem), values(spec.agents))
            throw(ArgumentError(
                "solve: mixed agent kinds (" *
                join(string.(keys(spec.agents)), ", ") *
                ") should be composed in a multi-block Economy."))
        end
        return _COMPILED_SOLVE_HOOKS[:ha](spec, method, kwargs)
    end
    if !isempty(spec.agents)
        throw(ArgumentError(
            "solve: unsupported non-household agent payload on internal _CompiledSpec; " *
            "solve the domain model or multi-block Economy directly."))
    end
    if isempty(spec.steady_state)
        if spec.linear
            # Linear models: steady state is all zeros (variables are deviations)
            spec = _update_steady_state(spec, zeros(T, spec.n_endog))
        else
            spec = (_COMPILED_SOLVE_HOOKS[:compute_ss](spec))::_CompiledSpec{T}
        end
    end

    if method === :gensys
        # Compute f_0, f_1, f_lead, f_ε exactly once and reuse across QZ + UC (#947).
        ld, f_lead = _linearize_with_lead(spec)

        f_0, f_1, f_ε, C_raw = _extract_raw_jacobians(ld)

        div = T(get(kwargs, :div, _qz_default_div(T)))
        cluster_tol = T(get(kwargs, :cluster_tol, _qz_default_cluster_tol(T)))
        rank_rtol = get(kwargs, :rank_rtol, _qz_default_rank_rtol(T))
        warn_cluster = Bool(get(kwargs, :warn_cluster, true))

        # QZ core supplies determinacy and the primary stable solvent (#1054).
        qz_core = _solve_qz_quadratic(f_0, f_1, f_lead, f_ε; div=div, cluster_tol=cluster_tol,
                                      rank_rtol=rank_rtol,
                                      sparse=get(kwargs, :sparse, :auto),
                                      warn_cluster=warn_cluster)

        scale = max(norm(f_0, Inf), norm(f_1, Inf), norm(f_lead, Inf), one(T))
        resid_tol = default_abstol(T)
        g_finite = all(isfinite, qz_core.G)
        ev_qz = g_finite ? Vector{ComplexF64}(eigvals(qz_core.G)) :
                           fill(ComplexF64(NaN), spec.n_endog)
        qz_ok = g_finite && all(isfinite, qz_core.impact) &&
                qz_core.residual < resid_tol * scale &&
                maximum(abs, ev_qz; init=zero(T)) < div

        # Undetermined coefficients fallback ONLY when QZ fails to certify a determinate
        # equilibrium (skips the 10,000-iter dense LU loop on already-certified solves,
        # non-existent equilibria, and indeterminate [1, 0] equilibria; #1054, #1084, #1085).
        uc_ok = false
        local uc_result
        if !qz_ok && qz_core.eu[1] == 1 && qz_core.eu[2] == 1
            try
                uc_result = _solve_undetermined_coefficients(spec; f_0=f_0, f_1=f_1,
                                                             f_lead=f_lead, f_eps=f_ε)
                resid = (f_0 + f_lead * uc_result.G1) * uc_result.G1 + f_1
                uc_ok = maximum(abs.(resid); init=zero(T)) < resid_tol * scale && uc_result.converged &&
                        maximum(abs.(uc_result.eigenvalues); init=zero(T)) < div
            catch
                # UC failed (SingularException or non-convergence) — fall through to qz_core
            end
        end

        G1 = uc_ok ? uc_result.G1 : qz_core.G
        impact = uc_ok ? uc_result.impact : qz_core.impact
        eigenvalues = uc_ok ? Vector{ComplexF64}(uc_result.eigenvalues) : ev_qz

        # Constants: C_sol = (I - G1)·y_ss, y_ss = (f₀+f₁+f_lead)⁻¹·C_raw.
        if norm(C_raw) > eps(T)
            y_bar = real(Vector{T}(complex(f_0 + f_1 + f_lead) \ complex(C_raw)))
            C_sol = (I - G1) * y_bar
        else
            C_sol = zeros(T, spec.n_endog)
        end

        sol = DSGESolution{T}(
            G1, impact, Vector{T}(C_sol), qz_core.eu,
            :gensys, eigenvalues, spec, ld
        )
        return _enforce_linear_determinacy(sol, :gensys, kwargs)
    else
        handler = get(_COMPILED_SOLVE_DISPATCH, method, nothing)
        handler === nothing && throw(ArgumentError(
            "method must be :gensys, :blanchard_kahn, :klein, :perturbation, :projection, :pfi, :vfi, or :perfect_foresight"))
        return handler(spec, kwargs)
    end
end
