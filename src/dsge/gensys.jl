# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Sims (2002) gensys solver for linear rational expectations models.

Solves: Gamma0 * y_t = Gamma1 * y_{t-1} + C + Psi * eps_t + Pi * eta_t
Returns: y_t = G1 * y_{t-1} + impact * eps_t + C_sol

Solution approach in `solve(:gensys)`: undetermined coefficients (primary G1/impact,
robust to many static variables), with the companion-QZ core (`_solve_qz_quadratic`)
supplying determinacy (`eu`) and a fallback G1/impact when UC does not converge.
"""

"""
    gensys(Gamma0, Gamma1, C, Psi, Pi; div=1.0+1e-8) -> NamedTuple

Solve the linear RE system via QZ decomposition (Sims 2002).

Returns `(G1, impact, C_sol, eu, eigenvalues)` where:
- `eu = [exist, unique]`: 1=yes, 0=no, from the **Sims (2002) rank conditions**
  (`_sims_rank_eu`) — existence is `col span(Q₂Ψ) ⊆ col span(Q₂Π)`, uniqueness is
  `row span(Q₁Π) ⊆ row span(Q₂Π)`. Neither is a root count.
- `div` is the dividing line between stable (|lambda| < div) and unstable eigenvalues.
- `rank_rtol` is the relative tolerance for those rank/span tests.
"""
function gensys(Gamma0::AbstractMatrix{T}, Gamma1::AbstractMatrix{T},
                C::AbstractVector{T}, Psi::AbstractMatrix{T}, Pi::AbstractMatrix{T};
                div::Real=1.0 + 1e-8, cluster_tol::Real=1e-6, rank_rtol::Real=1e-8,
                f_lead::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n = size(Gamma0, 1)

    # QZ (generalized Schur) decomposition for eigenvalue analysis
    F = schur(complex(Gamma0), complex(Gamma1))
    S = F.S; TT = F.T

    gev_mag = zeros(n)
    for i in 1:n
        gev_mag[i] = abs(S[i,i]) > eps(T) ? abs(TT[i,i] / S[i,i]) : Inf
    end

    divhat = _place_divhat(gev_mag, div, cluster_tol)   # exact |λ|=1 → unstable (shared with QZ core)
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

    # Existence/uniqueness via the Sims (2002) rank conditions ([T267]). This replaces the
    # former mixture of a span check for eu[1] with a Blanchard-Kahn root count
    # (`n_finite_unstable == n_fwd`) for eu[2] — the count is not Sims's uniqueness condition
    # and disagrees with it whenever an expectational error is redundant or unconstrained.
    sims = _sims_rank_eu(Qp, nstab, complex(Psi), complex(Pi); rank_rtol=rank_rtol)
    eu = copy(sims.eu)
    n_fwd = size(Pi, 2)

    # Build solution via QZ stable block
    if nstab > 0
        Z1 = Z[:, 1:nstab]
        S11 = S[1:nstab, 1:nstab]
        T11 = TT[1:nstab, 1:nstab]
        Q1 = Qp[1:nstab, :]

        G1_c = Z1 * (S11 \ T11) * Z1'

        if nunstab > 0 && n_fwd > 0
            Q2 = Qp[nstab+1:n, :]
            Q2Pi = Q2 * complex(Pi)
            Q1Pi = Q1 * complex(Pi)
            Q2Pi_pinv = pinv(Q2Pi)
            Q1_adj = Q1 - Q1Pi * Q2Pi_pinv * Q2
            impact_c = Z1 * (S11 \ (Q1_adj * complex(Psi)))
        else
            impact_c = Z1 * (S11 \ (Q1 * complex(Psi)))
        end

        G1 = Matrix{T}(real(G1_c))
        impact = Matrix{T}(real(impact_c))
    else
        G1 = zeros(T, n, n)
        impact = zeros(T, n, size(Psi, 2))
    end

    # Compute solution constant: y_t = G1*y_{t-1} + impact*eps + C_sol
    # Static SS relation is (f₀+f₁+f_lead)·y = C. In the pencil Γ₀-Γ₁ = f₀+f₁; f_lead was
    # folded into Π, so add it back when supplied (audit S-06 / #114) — without it the SS
    # constant is wrong for forward-looking models with a constant.
    if norm(C) > eps(T)
        A_ss = f_lead === nothing ? (complex(Gamma0) - complex(Gamma1)) :
                                    (complex(Gamma0) - complex(Gamma1) + complex(f_lead))
        y_bar = real(Vector{T}(A_ss \ complex(C)))
        C_sol = (I - G1) * y_bar
    else
        C_sol = zeros(T, n)
    end

    (G1=G1, impact=impact, C_sol=C_sol, eu=eu, eigenvalues=eigenvalues)
end

"""
    _solve_undetermined_coefficients(spec::ModelSpec{T}) -> (G1, impact, eigenvalues)

Solve the first-order DSGE system via iterative undetermined coefficients.

From the linearized system: f₀·ŷ_t + f₁·ŷ_{t-1} + f_lead·E_t[ŷ_{t+1}] + f_ε·ε_t = 0

Guessing ŷ_t = G1·ŷ_{t-1} + M·ε_t and matching coefficients:
- G1 satisfies: (f₀ + f_lead·G1)·G1 + f₁ = 0 (quadratic matrix equation)
- M satisfies: (f₀ + f_lead·G1)·M + f_ε = 0

The iteration G1_{k+1} = -(f₀ + f_lead·G1_k)⁻¹·f₁ converges to the unique stable
solution. This method is robust to models with many static variables.
"""
function _solve_undetermined_coefficients(spec::ModelSpec{T};
        maxiter::Int=10000, tol::Real=1e-13,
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

"""
    _solve_by_agent_kind(spec; kwargs...)

Route `solve` / `compute_steady_state` to a family solver when `spec` carries a
known non-HA [`AbstractAgentSystem`](@ref). Returns `nothing` for `NoAgents`
(RA / Blanchard residuals) and for any [`HouseholdSystem`](@ref) (the caller
uses `_ha_solve` / `_ha_compute_steady_state`, including several households).
Several non-household populations error naming `#651` and [`agents_of`](@ref);
an unknown kind errors naming the type.
"""
function _solve_by_agent_kind(spec::ModelSpec; kwargs...)
    n_agents = length(spec.agents)
    n_agents == 0 && return nothing
    # Household GE (one or many) is `_ha_solve`, never this dispatcher.
    has_kind(spec, HouseholdSystem) && return nothing
    if n_agents > 1
        throw(ArgumentError(
            "solve: multiple agent populations (" *
            join(string.(keys(spec.agents)), ", ") *
            ") are not supported yet (#651). " *
            "Use agents_of(spec, S) to address each kind."))
    end
    if has_kind(spec, DCEGMSystem)
        return dcegm_solve(only(agents_of(spec, DCEGMSystem)).problem; kwargs...)
    elseif has_kind(spec, LifeCycleSystem)
        return lifecycle_steady_state(only(agents_of(spec, LifeCycleSystem)).model; kwargs...)
    elseif has_kind(spec, ContinuousHouseholdSystem)
        m = only(agents_of(spec, ContinuousHouseholdSystem)).model
        return m isa CTTwoAsset ? ct_two_asset_ge(m; kwargs...) : ct_steady_state(m; kwargs...)
    end
    kind = typeof(only(values(spec.agents)))
    throw(ArgumentError("solve: no solver for agent kind $kind"))
end

"""
    solve(spec::ModelSpec{T}; method=:gensys, kwargs...) -> DSGESolution or PerfectForesightPath or PerturbationSolution

Solve a DSGE model. Dispatch is by `has_kind`, never by the agent key
name: one or more `HouseholdSystem`s → `_ha_solve` (SSJ DAG via
[`combine_blocks`](@ref); agent FOCs never enter gensys),
`DCEGMSystem` → `dcegm_solve`, `LifeCycleSystem` → `lifecycle_steady_state`,
`ContinuousHouseholdSystem` → `ct_steady_state` / `ct_two_asset_ge`.
`NoAgents` (including Blanchard residuals from [`to_spec`](@ref)) uses
the linear / global methods below.

# Methods
- `:gensys` -- Sims (2002) QZ decomposition (default)
- `:blanchard_kahn` -- Blanchard-Kahn (1980) eigenvalue counting
- `:klein` -- Klein (2000) generalized Schur decomposition
- `:perturbation` -- Higher-order perturbation (Schmitt-Grohe & Uribe 2004); pass `order=2` for second-order
- `:projection` -- Chebyshev collocation (Judd 1998); pass `degree=5` for polynomial degree
- `:pfi` -- Policy Function Iteration / Time Iteration (Coleman 1990); pass `degree=5`, `damping=1.0`
- `:vfi` -- Bellman value-function iteration (Howard 1960); requires `utility` and `beta` (from `@dsge` or keywords). `transition` / `control_bounds` are inferred when omitted.
- `:perfect_foresight` -- deterministic Newton solver
"""
function solve(spec::ModelSpec{T}; method::Symbol=:gensys, kwargs...) where {T<:AbstractFloat}
    if has_kind(spec, HouseholdSystem)
        if any(a -> !(a isa HouseholdSystem), values(spec.agents))
            throw(ArgumentError(
                "solve: mixed agent kinds (" *
                join(string.(keys(spec.agents)), ", ") *
                ") are not supported yet (#651). " *
                "Use agents_of(spec, HouseholdSystem) to address household " *
                "populations; agent FOCs never enter gensys."))
        end
        ha_method = method === :gensys ? :ssj : method
        return _ha_solve(spec; method=ha_method, kwargs...)
    end
    kind_sol = _solve_by_agent_kind(spec; kwargs...)
    kind_sol !== nothing && return kind_sol
    if isempty(spec.steady_state)
        if spec.linear
            # Linear models: steady state is all zeros (variables are deviations)
            spec = _update_steady_state(spec, zeros(T, spec.n_endog))
        else
            spec = compute_steady_state(spec)
        end
    end

    if method == :gensys
        # Compute f_0, f_1, f_lead, f_ε exactly once and reuse across QZ + UC (#947).
        ld, f_lead = _linearize_with_lead(spec)

        f_0 = ld.Gamma0
        f_1 = -ld.Gamma1
        f_ε = -ld.Psi

        div = T(get(kwargs, :div, 1 + 1e-8))
        cluster_tol = T(get(kwargs, :cluster_tol, 1e-6))

        # Companion-QZ for correct determinacy + a robust solution fallback
        qz_core = _solve_qz_quadratic(f_0, f_1, f_lead, f_ε; div=div, cluster_tol=cluster_tol,
                                      rank_rtol=get(kwargs, :rank_rtol, 1e-8),
                                      sparse=get(kwargs, :sparse, :auto))

        # Primary solution via undetermined coefficients (robust to many static vars). Accept
        # it only if the residual/convergence AND stability hold: a converged-but-explosive
        # solvent (max|eigvals(G1)| ≥ div) must fall back to the stable QZ solvent (#213).
        uc_ok = false
        local uc_result
        try
            uc_result = _solve_undetermined_coefficients(spec; f_0=f_0, f_1=f_1,
                                                         f_lead=f_lead, f_eps=f_ε)
            resid = (f_0 + f_lead * uc_result.G1) * uc_result.G1 + f_1
            uc_ok = maximum(abs.(resid)) < T(1e-8) && uc_result.converged &&
                    maximum(abs.(eigvals(uc_result.G1)); init=zero(T)) < div
        catch
            # UC failed (SingularException or non-convergence) — fall through to qz_core
        end

        G1 = uc_ok ? uc_result.G1 : qz_core.G
        impact = uc_ok ? uc_result.impact : qz_core.impact

        # Constants: C_sol = (I - G1)·y_ss, y_ss = (f₀+f₁+f_lead)⁻¹·C. Include the lead
        # block (Γ0-Γ1 = f₀+f₁ omits it) or the SS is wrong for forward models (S-06 / #114).
        if norm(ld.C) > eps(T)
            y_bar = real(Vector{T}(complex(f_0 + f_1 + f_lead) \ complex(ld.C)))
            C_sol = (I - G1) * y_bar
        else
            C_sol = zeros(T, spec.n_endog)
        end

        eigenvalues = Vector{ComplexF64}(eigvals(G1))
        return DSGESolution{T}(
            G1, impact, Vector{T}(C_sol), qz_core.eu,
            :gensys, eigenvalues, spec, ld
        )
    elseif method == :blanchard_kahn
        ld, f_lead = _linearize_with_lead(spec)
        return blanchard_kahn(ld, spec; div=get(kwargs, :div, 1.0 + 1e-8),
                              cluster_tol=get(kwargs, :cluster_tol, 1e-6),
                              sparse=get(kwargs, :sparse, :auto),
                              f_lead=f_lead)
    elseif method == :perfect_foresight
        return perfect_foresight(spec; kwargs...)
    elseif method == :klein
        ld, f_lead = _linearize_with_lead(spec)
        return klein(ld, spec; div=get(kwargs, :div, 1.0 + 1e-8),
                     cluster_tol=get(kwargs, :cluster_tol, 1e-6),
                     sparse=get(kwargs, :sparse, :auto),
                     f_lead=f_lead)
    elseif method == :perturbation
        # Forward the Sylvester-solver knobs too; before [T266] every kwarg but `order` was
        # silently dropped here, so `solve(spec; method=:perturbation, gmres_tol=…)` was a no-op.
        return perturbation_solver(spec;
            order=get(kwargs, :order, 2),
            gmres_tol=T(get(kwargs, :gmres_tol, 1e-8)),
            gmres_max_outer=get(kwargs, :gmres_max_outer, 20),
            sylvester_method=get(kwargs, :sylvester_method, :auto),
            sylvester_tol=T(get(kwargs, :sylvester_tol, 1e-8)))
    elseif method == :projection
        return collocation_solver(spec; kwargs...)
    elseif method == :pfi
        return pfi_solver(spec; kwargs...)
    elseif method == :vfi
        return vfi_solver(spec; kwargs...)
    else
        throw(ArgumentError("method must be :gensys, :blanchard_kahn, :klein, :perturbation, :projection, :pfi, :vfi, or :perfect_foresight"))
    end
end
