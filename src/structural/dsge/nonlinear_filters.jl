# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Modern nonlinear DSGE likelihood filters:
- `InversionFilter` / `inversion_filter_loglik` — exact deterministic,
  differentiable, zero-measurement-error inversion filter for `PerturbationSolution`
  (order 1/2/3) and `ProjectionSolution` when `n_obs == n_shocks`.
- `QuadraticKalmanFilter` / `quadratic_kalman_loglik` — exact Gaussian-closure
  Kalman filter on the compressed order-2 pruned augmented state
  `[x_f; x_s; vech(x_f x_f')]` (Andreasen 2013; Kollmann 2017).
- `CubicKalmanFilter` / `cubic_kalman_loglik` — exact Gaussian-closure Kalman
  filter on the compressed order-3 pruned augmented state
  `[x_f; x_s; vech(x_f x_f'); x_r; vec(x_f ⊗ x_s); vech3(x_f^{⊗3})]`.
- `TemperedParticleFilter` / `tempered_particle_filter_loglik` — Herbst &
  Schorfheide (2019) adaptive within-period likelihood-tempering particle filter
  with RWMH shock mutation.

References:
- Guerrieri, L. & Iacoviello, M. (2017). Collateral constraints and macroeconomic
  asymmetries. *Journal of Monetary Economics*, 90, 28–49.
- Andreasen, M. M. (2013). Non-linear DSGE models and the central difference
  Kalman filter. *Journal of Applied Econometrics*, 28(6), 929–955.
- Kollmann, R. (2017). A tractable approach to estimating nonlinear DSGE models.
  *Journal of Economic Dynamics and Control*, 85, 59–74.
- Herbst, E. & Schorfheide, F. (2019). Tempered particle filtering.
  *Journal of Econometrics*, 210(1), 26–44.
"""

# =============================================================================
# Filter Configuration Structs
# =============================================================================

"""
    InversionFilter(; tol=1e-10, max_iter=50, damping=1.0, init_state=:steady_state)

Deterministic, differentiable nonlinear filter that inverts `y_t = h(x_{t-1}, ε_t)`
for the structural shock vector `ε_t` at each period `t = 1..T` using damped
Newton's method with the exact analytical Jacobian `J_t = ∂y_t/∂ε_t`.

Requires `n_obs == n_shocks` and zero measurement error (`H == 0`).

# Fields
- `tol::Float64`: Newton convergence tolerance on the observation residual.
- `max_iter::Int`: maximum damped Newton iterations per period.
- `damping::Float64`: initial Newton step damping factor in `(0, 1]`.
- `init_state::Symbol`: initial state specification (`:steady_state` or `:zero`).
"""
struct InversionFilter
    tol::Float64
    max_iter::Int
    damping::Float64
    init_state::Symbol

    function InversionFilter(; tol::Real=1e-10, max_iter::Int=50,
                             damping::Real=1.0, init_state::Symbol=:steady_state)
        tol > 0 || throw(ArgumentError("InversionFilter: tol must be > 0, got $tol."))
        max_iter >= 1 || throw(ArgumentError("InversionFilter: max_iter must be >= 1, got $max_iter."))
        0 < damping <= 1 || throw(ArgumentError("InversionFilter: damping must lie in (0, 1], got $damping."))
        init_state in (:steady_state, :zero) || throw(ArgumentError(
            "InversionFilter: init_state must be :steady_state or :zero, got :$init_state."))
        new(Float64(tol), max_iter, Float64(damping), init_state)
    end
end

"""
    QuadraticKalmanFilter(; init=:stationary, jitter=1e-10)

Gaussian-closure Kalman filter for order-2 pruned perturbation models on the
compressed augmented state `z_t = [x_f; x_s; vech(x_f x_f')]` with exact
analytical conditional mean, innovation covariance, and state-observation
cross-covariance propagation (Andreasen 2013; Kollmann 2017).

# Fields
- `init::Symbol`: initial augmented-state covariance mode (`:stationary` or `:steady_state`).
- `jitter::Float64`: non-negative diagonal regularization added to ill-conditioned covariances.
"""
struct QuadraticKalmanFilter
    init::Symbol
    jitter::Float64

    function QuadraticKalmanFilter(; init::Symbol=:stationary, jitter::Real=1e-10)
        init in (:stationary, :steady_state) || throw(ArgumentError(
            "QuadraticKalmanFilter: init must be :stationary or :steady_state, got :$init."))
        jitter >= 0 || throw(ArgumentError("QuadraticKalmanFilter: jitter must be >= 0."))
        new(init, Float64(jitter))
    end
end

"""
    CubicKalmanFilter(; init=:stationary, n_gh=4, jitter=1e-10)

Gaussian-closure Kalman filter for order-3 pruned perturbation models on the
compressed augmented state
`z_t = [x_f; x_s; vech(x_f x_f'); x_r; vec(x_f ⊗ x_s); vech3(x_f^{⊗3})]`
with exact conditional mean and covariance propagation via positive-weight
Gauss–Hermite integration over the period-t shocks.

# Fields
- `init::Symbol`: initial augmented-state covariance mode (`:stationary` or `:steady_state`).
- `n_gh::Int`: univariate Gauss–Hermite quadrature order (`>= 2`).
- `jitter::Float64`: non-negative diagonal regularization added to ill-conditioned covariances.
"""
struct CubicKalmanFilter
    init::Symbol
    n_gh::Int
    jitter::Float64

    function CubicKalmanFilter(; init::Symbol=:stationary, n_gh::Int=4, jitter::Real=1e-10)
        init in (:stationary, :steady_state) || throw(ArgumentError(
            "CubicKalmanFilter: init must be :stationary or :steady_state, got :$init."))
        n_gh >= 2 || throw(ArgumentError("CubicKalmanFilter: n_gh must be >= 2, got $n_gh."))
        jitter >= 0 || throw(ArgumentError("CubicKalmanFilter: jitter must be >= 0."))
        new(init, n_gh, Float64(jitter))
    end
end

"""
    TemperedParticleFilter(; n_particles=200, r_star=2.0, n_mh_steps=1,
                             c_init=0.3, target_acc=0.4, max_stages=50)

Herbst & Schorfheide (2019) adaptive within-period tempered particle filter.
Smoothly bridges the state-transition prior (`φ_0 = 0`) to the full observation
likelihood (`φ_M = 1`) inside each period `t` via ESS-targeted tempering stages
with RWMH mutation on structural shocks `ε_t`, drastically reducing the particle
count `n_particles` needed on informative macro data.

# Fields
- `n_particles::Int`: number of particles per period (`>= 2`).
- `r_star::Float64`: target inefficiency ratio `1 / ESS_frac` controlling tempering step size (`> 1`).
- `n_mh_steps::Int`: RWMH shock-mutation steps per tempering stage (`>= 1`).
- `c_init::Float64`: initial shock-proposal scaling factor (`> 0`).
- `target_acc::Float64`: target Metropolis–Hastings acceptance rate in `(0, 1)`.
- `max_stages::Int`: maximum tempering stages per observation period (`>= 1`).
"""
struct TemperedParticleFilter
    n_particles::Int
    r_star::Float64
    n_mh_steps::Int
    c_init::Float64
    target_acc::Float64
    max_stages::Int

    function TemperedParticleFilter(; n_particles::Int=200, r_star::Real=2.0,
                                    n_mh_steps::Int=1, c_init::Real=0.3,
                                    target_acc::Real=0.4, max_stages::Int=50)
        n_particles >= 2 || throw(ArgumentError("TemperedParticleFilter: n_particles must be >= 2."))
        r_star > 1 || throw(ArgumentError("TemperedParticleFilter: r_star must be > 1, got $r_star."))
        n_mh_steps >= 1 || throw(ArgumentError("TemperedParticleFilter: n_mh_steps must be >= 1."))
        c_init > 0 || throw(ArgumentError("TemperedParticleFilter: c_init must be > 0."))
        0 < target_acc < 1 || throw(ArgumentError("TemperedParticleFilter: target_acc must lie in (0, 1)."))
        max_stages >= 1 || throw(ArgumentError("TemperedParticleFilter: max_stages must be >= 1."))
        new(n_particles, Float64(r_star), n_mh_steps, Float64(c_init),
            Float64(target_acc), max_stages)
    end
end

# =============================================================================
# Shared Symmetric Indexing Helpers (vech and vech3)
# =============================================================================

function _sym2_pairs(n::Int)
    m = n * (n + 1) ÷ 2
    pi_vec = Vector{Int}(undef, m)
    pj_vec = Vector{Int}(undef, m)
    idx_mat = zeros(Int, n, n)
    k = 0
    @inbounds for i in 1:n, j in i:n
        k += 1
        pi_vec[k] = i
        pj_vec[k] = j
        idx_mat[i, j] = k
        idx_mat[j, i] = k
    end
    return pi_vec, pj_vec, idx_mat
end

function _sym3_triples(n::Int)
    m = n * (n + 1) * (n + 2) ÷ 6
    ti = Vector{Int}(undef, m)
    tj = Vector{Int}(undef, m)
    tl = Vector{Int}(undef, m)
    idx_arr = zeros(Int, n, n, n)
    k = 0
    @inbounds for i in 1:n, j in i:n, l in j:n
        k += 1
        ti[k] = i
        tj[k] = j
        tl[k] = l
        idx_arr[i, j, l] = k
        idx_arr[i, l, j] = k
        idx_arr[j, i, l] = k
        idx_arr[j, l, i] = k
        idx_arr[l, i, j] = k
        idx_arr[l, j, i] = k
    end
    return ti, tj, tl, idx_arr
end

# Ensure symmetric positive semidefinite matrix after numerical update
function _enforce_psd(P::Matrix{T}, jitter::T=zero(T)) where {T<:AbstractFloat}
    Ps = T(0.5) .* (P .+ P')
    if isposdef(Hermitian(Ps))
        return Ps
    end
    E = eigen(Symmetric(Ps))
    vals = max.(E.values, jitter)
    out = E.vectors * Diagonal(vals) * E.vectors'
    return T(0.5) .* (out .+ out')
end

@inline function _safe_logabsdet_generic(J::AbstractMatrix{S}) where {S<:Real}
    if S <: AbstractFloat
        F = lu(Matrix{S}(J); check=false)
        issuccess(F) || return S(-Inf), false
        lad, _ = logabsdet(F)
        return isfinite(lad) ? (S(lad), true) : (S(-Inf), false)
    else
        F = lu(J; check=false)
        issuccess(F) || return S(-Inf), false
        lad = zero(S)
        @inbounds for i in 1:size(J, 1)
            u_ii = F.U[i, i]
            abs(ForwardDiff.value(u_ii)) > 0 || return S(-Inf), false
            lad += log(abs(u_ii))
        end
        return lad, true
    end
end

# =============================================================================
# 1. Inversion Filter (Perturbation order 1/2/3 & Projection)
# =============================================================================

# Evaluate pruned perturbation endogenous vector w(ε) and exact Jacobian ∂w/∂ε
function _inv_pert_eval_and_jac(nlss::NonlinearStateSpace{T},
                                xf::Vector{T}, xs::Vector{T}, xr::Vector{T},
                                eps::Vector{T}) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_endog = nx + ny
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    ord = nlss.order

    hx_state = nx > 0 ? @view(nlss.hx[:, 1:nx]) : zeros(T, 0, 0)
    eta_x = nx > 0 ? @view(nlss.hx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)
    gx_state = ny > 0 ? @view(nlss.gx[:, 1:nx]) : zeros(T, 0, nx)
    eta_y = ny > 0 ? @view(nlss.gx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)

    vf = Vector{T}(undef, nv)
    @inbounds for i in 1:nx
        vf[i] = xf[i]
    end
    @inbounds for i in 1:n_eps
        vf[nx + i] = eps[i]
    end

    xf_new = nx > 0 ? (hx_state * xf .+ eta_x * eps) : zeros(T, 0)
    y_val = ny > 0 ? ((nx > 0 ? gx_state * xf : zeros(T, ny)) .+ eta_y * eps) : zeros(T, 0)
    xs_new = zeros(T, nx)
    xr_new = zeros(T, nx)

    dx_deps = nx > 0 ? Matrix{T}(eta_x) : zeros(T, 0, n_eps)
    dy_deps = ny > 0 ? Matrix{T}(eta_y) : zeros(T, 0, n_eps)

    if ord >= 2
        kvf = kron(vf, vf)
        if nx > 0
            xs_new = hx_state * xs
            if nlss.hxx !== nothing
                mul!(xs_new, nlss.hxx, kvf, T(0.5), one(T))
                # ∂(0.5 * hxx * (vf ⊗ vf)) / ∂eps_m
                @inbounds for m in 1:n_eps
                    p = nx + m
                    for j in 1:nv
                        vj = vf[j]
                        c1 = (p - 1) * nv + j
                        c2 = (j - 1) * nv + p
                        @simd for i in 1:nx
                            dx_deps[i, m] += T(0.5) * (nlss.hxx[i, c1] + nlss.hxx[i, c2]) * vj
                        end
                    end
                end
            end
            if nlss.hsigmasigma !== nothing
                xs_new .+= T(0.5) .* nlss.hsigmasigma
            end
        end
        if ny > 0
            if nx > 0
                mul!(y_val, gx_state, xs, one(T), one(T))
            end
            if nlss.gxx !== nothing
                mul!(y_val, nlss.gxx, kvf, T(0.5), one(T))
                @inbounds for m in 1:n_eps
                    p = nx + m
                    for j in 1:nv
                        vj = vf[j]
                        c1 = (p - 1) * nv + j
                        c2 = (j - 1) * nv + p
                        @simd for i in 1:ny
                            dy_deps[i, m] += T(0.5) * (nlss.gxx[i, c1] + nlss.gxx[i, c2]) * vj
                        end
                    end
                end
            end
            if nlss.gsigmasigma !== nothing
                y_val .+= T(0.5) .* nlss.gsigmasigma
            end
        end

        if ord >= 3
            vs = zeros(T, nv)
            @inbounds for i in 1:nx
                vs[i] = xs[i]
            end
            kvfvs = kron(vf, vs)
            k3 = kron(vf, kvf)
            nv2 = nv * nv
            inv6 = one(T) / T(6)

            if nx > 0
                xr_new = hx_state * xr
                if nlss.hxx !== nothing
                    mul!(xr_new, nlss.hxx, kvfvs, one(T), one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        for j in 1:nx
                            xsj = xs[j]
                            c = (p - 1) * nv + j
                            @simd for i in 1:nx
                                dx_deps[i, m] += nlss.hxx[i, c] * xsj
                            end
                        end
                    end
                end
                if nlss.hxxx !== nothing
                    mul!(xr_new, nlss.hxxx, k3, inv6, one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        for j in 1:nv, l in 1:nv
                            vjl = vf[j] * vf[l]
                            c1 = (p - 1) * nv2 + (j - 1) * nv + l
                            c2 = (j - 1) * nv2 + (p - 1) * nv + l
                            c3 = (j - 1) * nv2 + (l - 1) * nv + p
                            @simd for i in 1:nx
                                dx_deps[i, m] += inv6 * (nlss.hxxx[i, c1] + nlss.hxxx[i, c2] + nlss.hxxx[i, c3]) * vjl
                            end
                        end
                    end
                end
                if nlss.hsigmax !== nothing
                    mul!(xr_new, nlss.hsigmax, vf, T(0.5), one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        @simd for i in 1:nx
                            dx_deps[i, m] += T(0.5) * nlss.hsigmax[i, p]
                        end
                    end
                end
                if nlss.hsigmasigmasigma !== nothing
                    xr_new .+= inv6 .* nlss.hsigmasigmasigma
                end
            end

            if ny > 0
                if nx > 0
                    mul!(y_val, gx_state, xr, one(T), one(T))
                end
                if nlss.gxx !== nothing
                    mul!(y_val, nlss.gxx, kvfvs, one(T), one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        for j in 1:nx
                            xsj = xs[j]
                            c = (p - 1) * nv + j
                            @simd for i in 1:ny
                                dy_deps[i, m] += nlss.gxx[i, c] * xsj
                            end
                        end
                    end
                end
                if nlss.gxxx !== nothing
                    mul!(y_val, nlss.gxxx, k3, inv6, one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        for j in 1:nv, l in 1:nv
                            vjl = vf[j] * vf[l]
                            c1 = (p - 1) * nv2 + (j - 1) * nv + l
                            c2 = (j - 1) * nv2 + (p - 1) * nv + l
                            c3 = (j - 1) * nv2 + (l - 1) * nv + p
                            @simd for i in 1:ny
                                dy_deps[i, m] += inv6 * (nlss.gxxx[i, c1] + nlss.gxxx[i, c2] + nlss.gxxx[i, c3]) * vjl
                            end
                        end
                    end
                end
                if nlss.gsigmax !== nothing
                    mul!(y_val, nlss.gsigmax, vf, T(0.5), one(T))
                    @inbounds for m in 1:n_eps
                        p = nx + m
                        @simd for i in 1:ny
                            dy_deps[i, m] += T(0.5) * nlss.gsigmax[i, p]
                        end
                    end
                end
                if nlss.gsigmasigmasigma !== nothing
                    y_val .+= inv6 .* nlss.gsigmasigmasigma
                end
            end
        end
    end

    w = zeros(T, n_endog)
    dw_deps = zeros(T, n_endog, n_eps)
    @inbounds for (k, si) in enumerate(nlss.state_indices)
        w[si] = xf_new[k] + xs_new[k] + xr_new[k]
        for m in 1:n_eps
            dw_deps[si, m] = dx_deps[k, m]
        end
    end
    @inbounds for (k, ci) in enumerate(nlss.control_indices)
        w[ci] = y_val[k]
        for m in 1:n_eps
            dw_deps[ci, m] = dy_deps[k, m]
        end
    end
    return w, dw_deps, xf_new, xs_new, xr_new
end

"""
    inversion_filter_loglik(nlss::NonlinearStateSpace{T}, data::AbstractMatrix;
                            filter::InversionFilter=InversionFilter()) -> T
    inversion_filter_loglik(sol::PerturbationSolution{T}, data::AbstractMatrix,
                            observables::Vector{Symbol};
                            filter::InversionFilter=InversionFilter()) -> T
    inversion_filter_loglik(pss::ProjectionStateSpace{T}, data::AbstractMatrix;
                            filter::InversionFilter=InversionFilter()) -> T
    inversion_filter_loglik(sol::ProjectionSolution{T}, data::AbstractMatrix,
                            observables::Vector{Symbol};
                            filter::InversionFilter=InversionFilter()) -> T

Compute the exact deterministic log-likelihood via the nonlinear Inversion
Filter (Guerrieri & Iacoviello 2017). At each period `t`, inverts
`y_t = h(x_{t-1}, ε_t)` for `ε_t` using damped Newton's method with the exact
Jacobian `J_t = ∂y_t/∂ε_t` and accumulates
`-0.5 * (n_eps * log(2π) + dot(ε_t, ε_t)) - log|det(J_t)|`.

Requires `n_obs == n_shocks` and zero measurement error (`H == 0`). State-space
methods expect `data` as `n_obs × T_obs`; solution methods accept `T_obs × n_obs`
or `n_obs × T_obs`.

# Keyword Arguments
- `filter::InversionFilter=InversionFilter()`: inversion filter tolerances and initial-state configuration.
"""
function inversion_filter_loglik(nlss::NonlinearStateSpace{T},
                                 data::AbstractMatrix;
                                 filter::InversionFilter=InversionFilter()) where {T<:AbstractFloat}
    data_m = Matrix{T}(data)
    n_obs, T_obs = size(data_m)
    n_eps = size(nlss.eta, 2)
    size(nlss.Z, 1) == n_obs || throw(DimensionMismatch(
        "inversion_filter_loglik: data has $n_obs rows, expected $(size(nlss.Z, 1))."))
    n_obs == n_eps || throw(ArgumentError(
        "inversion_filter_loglik: requires square system n_obs == n_shocks (got n_obs=$n_obs, n_shocks=$n_eps)."))
    all(iszero, nlss.H) || throw(ArgumentError(
        "inversion_filter_loglik: requires zero measurement error (H == 0)."))

    nx = length(nlss.state_indices)
    # Honor filter.init_state (:steady_state -> zero deviation; :zero -> physical level 0, i.e. -ss; H4)
    xf = filter.init_state === :zero ?
         T[-nlss.steady_state[si] for si in nlss.state_indices] :
         zeros(T, nx)
    xs = zeros(T, nx)
    xr = zeros(T, nx)

    ll = zero(T)
    log2pi = T(log(2 * T(pi)))
    tol = T(filter.tol)
    damp0 = T(filter.damping)

    for t in 1:T_obs
        y_t = Vector{T}(@view data_m[:, t])
        any(isnan, y_t) && return T(-Inf)

        eps = zeros(T, n_eps)
        w, dw, xf_n, xs_n, xr_n = _inv_pert_eval_and_jac(nlss, xf, xs, xr, eps)
        r = nlss.Z * w .+ nlss.d .- y_t
        J = nlss.Z * dw
        res_inf = maximum(abs, r)
        res_2 = norm(r)

        converged = res_inf <= tol
        for _ in 1:filter.max_iter
            converged && break
            F_lu = lu(J; check=false)
            issuccess(F_lu) || return T(-Inf)
            step = -(F_lu \ r)
            all(isfinite, step) || return T(-Inf)

            # Backtracking line search
            alpha = damp0
            accepted = false
            for _ in 1:14
                eps_try = eps .+ alpha .* step
                w_try, dw_try, xf_try, xs_try, xr_try = _inv_pert_eval_and_jac(nlss, xf, xs, xr, eps_try)
                r_try = nlss.Z * w_try .+ nlss.d .- y_t
                r2_try = norm(r_try)
                if isfinite(r2_try) && (r2_try < res_2 || maximum(abs, r_try) <= tol)
                    eps = eps_try
                    w, dw, xf_n, xs_n, xr_n = w_try, dw_try, xf_try, xs_try, xr_try
                    r = r_try
                    J = nlss.Z * dw_try
                    res_inf = maximum(abs, r)
                    res_2 = r2_try
                    accepted = true
                    break
                end
                alpha *= T(0.5)
            end
            accepted || break
            converged = res_inf <= tol
        end

        converged || return T(-Inf)

        lad, ok_det = _safe_logabsdet_generic(J)
        ok_det || return T(-Inf)

        ll += -T(0.5) * (n_eps * log2pi + dot(eps, eps)) - lad
        isfinite(ll) || return T(-Inf)

        xf, xs, xr = xf_n, xs_n, xr_n
    end

    return ll
end

function inversion_filter_loglik(sol::PerturbationSolution{T},
                                 data::AbstractMatrix,
                                 observables::Vector{Symbol};
                                 filter::InversionFilter=InversionFilter()) where {T<:AbstractFloat}
    data_m = _orient_data(data, length(observables), T)
    Z, d, H = _build_observation_equation(sol.spec, observables, nothing)
    nlss = _build_nonlinear_state_space(sol, Z, d, H)
    return inversion_filter_loglik(nlss, data_m; filter=filter)
end

function inversion_filter_loglik(pss::ProjectionStateSpace{T},
                                 data::AbstractMatrix;
                                 filter::InversionFilter=InversionFilter()) where {T<:AbstractFloat}
    data_m = Matrix{T}(data)
    n_obs, T_obs = size(data_m)
    n_eps = size(pss.impact, 2)
    size(pss.Z, 1) == n_obs || throw(DimensionMismatch(
        "inversion_filter_loglik: data has $n_obs rows, expected $(size(pss.Z, 1))."))
    n_obs == n_eps || throw(ArgumentError(
        "inversion_filter_loglik: requires square system n_obs == n_shocks (got n_obs=$n_obs, n_shocks=$n_eps)."))
    all(iszero, pss.H) || throw(ArgumentError(
        "inversion_filter_loglik: requires zero measurement error (H == 0)."))

    J = pss.Z * pss.impact
    F_lu = lu(J; check=false)
    issuccess(F_lu) || return T(-Inf)
    lad, ok_det = _safe_logabsdet_generic(J)
    ok_det || return T(-Inf)

    nx = length(pss.state_indices)
    # Honor filter.init_state (:steady_state -> physical SS; :zero -> physical level 0 clamped to bounds; H4)
    x_state = filter.init_state === :zero ?
              T[clamp(zero(T), pss.state_bounds[ii, 1], pss.state_bounds[ii, 2]) for ii in 1:nx] :
              T[pss.steady_state[si] for si in pss.state_indices]
    ll = zero(T)
    log2pi = T(log(2 * T(pi)))

    for t in 1:T_obs
        y_t = Vector{T}(@view data_m[:, t])
        any(isnan, y_t) && return T(-Inf)

        # Evaluate zero-shock Chebyshev policy in levels (pss.d carries any extra offset)
        w_levels0 = _proj_eval(pss.coefficients, pss.multi_indices, pss.state_bounds,
                               pss.steady_state, x_state)
        y_pred0 = pss.Z * w_levels0 .+ pss.d
        eps = F_lu \ (y_t .- y_pred0)
        all(isfinite, eps) || return T(-Inf)

        ll += -T(0.5) * (n_eps * log2pi + dot(eps, eps)) - lad
        isfinite(ll) || return T(-Inf)

        # Advance physical state levels
        w_next = w_levels0 .+ pss.impact * eps
        @inbounds for ii in 1:nx
            si = pss.state_indices[ii]
            x_state[ii] = clamp(w_next[si], pss.state_bounds[ii, 1], pss.state_bounds[ii, 2])
        end
    end

    return ll
end

function inversion_filter_loglik(sol::ProjectionSolution{T},
                                 data::AbstractMatrix,
                                 observables::Vector{Symbol};
                                 filter::InversionFilter=InversionFilter()) where {T<:AbstractFloat}
    data_m = _orient_data(data, length(observables), T)
    Z, d, H = _build_observation_equation(sol.spec, observables, nothing)
    d = _effective_obs_offset(d, sol.spec, sol, observables)
    d_proj = Vector{T}(d) .- Z * sol.steady_state
    pss = _build_projection_state_space(sol, Z, d_proj, H)
    return inversion_filter_loglik(pss, data_m; filter=filter)
end

# =============================================================================
# 2. Quadratic Kalman Filter (Order-2 Pruned Gaussian Closure)
# =============================================================================

# Extract compressed symmetric 2nd-order blocks from nv^2-column matrix M (nrow × nv^2)
function _qkf_split_xx(::Type{T}, M::Union{Nothing,Matrix{T}}, nrow::Int, nx::Int, n_eps::Int,
                       pi_x::Vector{Int}, pj_x::Vector{Int}) where {T<:AbstractFloat}
    nv = nx + n_eps
    n_xx = length(pi_x)
    M_xx = zeros(T, nrow, n_xx)
    M_xe = zeros(T, nrow, nx * n_eps)
    M_ee = zeros(T, nrow, n_eps * n_eps)
    M_ee_mean = zeros(T, nrow)
    (M === nothing || nrow == 0) && return M_xx, M_xe, M_ee, M_ee_mean

    @inbounds for k in 1:n_xx
        i = pi_x[k]
        j = pj_x[k]
        if i == j
            col = (i - 1) * nv + i
            for r in 1:nrow
                M_xx[r, k] = M[r, col]
            end
        else
            c1 = (i - 1) * nv + j
            c2 = (j - 1) * nv + i
            for r in 1:nrow
                M_xx[r, k] = M[r, c1] + M[r, c2]
            end
        end
    end

    @inbounds for a in 1:nx, p in 1:n_eps
        col_out = (a - 1) * n_eps + p
        c1 = (a - 1) * nv + (nx + p)
        c2 = (nx + p - 1) * nv + a
        for r in 1:nrow
            M_xe[r, col_out] = M[r, c1] + M[r, c2]
        end
    end

    @inbounds for p in 1:n_eps, q in 1:n_eps
        col_out = (p - 1) * n_eps + q
        c = (nx + p - 1) * nv + (nx + q)
        for r in 1:nrow
            M_ee[r, col_out] = M[r, c]
        end
        if p == q
            for r in 1:nrow
                M_ee_mean[r] += M[r, c]
            end
        end
    end

    return M_xx, M_xe, M_ee, M_ee_mean
end

function _gauss_eta2_cov(::Type{T}, n_eps::Int) where {T<:AbstractFloat}
    ne2 = n_eps * n_eps
    Sig = zeros(T, ne2, ne2)
    @inbounds for p1 in 1:n_eps, q1 in 1:n_eps
        i1 = (p1 - 1) * n_eps + q1
        for p2 in 1:n_eps, q2 in 1:n_eps
            i2 = (p2 - 1) * n_eps + q2
            val = zero(T)
            (p1 == p2 && q1 == q2) && (val += one(T))
            (p1 == q2 && q1 == p2) && (val += one(T))
            Sig[i1, i2] = val
        end
    end
    return Sig
end

# Exact Koopman–Durbin (2003) correlated diffuse update step for QKF/CKF (A17)
function _nl_diffuse_correlated_step(z_cur::Vector{T}, P_star::Matrix{T}, P_inf::Matrix{T},
                                     c_z::Vector{T}, A_z::Matrix{T},
                                     d_y::Vector{T}, C_y::Matrix{T},
                                     Q_xx::Matrix{T}, Q_yy_H::Matrix{T}, Q_xy::Matrix{T},
                                     y_t::AbstractVector{T}, has_nan::Bool,
                                     jitter::T) where {T<:AbstractFloat}
    n_obs = length(y_t)
    nz = length(z_cur)
    half_T = T(0.5)
    log2pi = T(log(2 * T(pi)))

    obs_idx = has_nan ? findall(i -> !isnan(y_t[i]), 1:n_obs) : collect(1:n_obs)
    k = length(obs_idx)
    a = copy(z_cur)
    Pi = copy(P_inf)
    Ps = copy(P_star)
    _symmetrize!(Pi)
    _symmetrize!(Ps)

    if k == 0
        z_next = c_z .+ A_z * a
        Pi_next = A_z * Pi * A_z'
        Ps_next = A_z * Ps * A_z' .+ Q_xx
        _symmetrize!(Pi_next)
        _symmetrize!(Ps_next)
        return zero(T), z_next, _enforce_psd(Ps_next, zero(T)), Pi_next
    end

    C_t = C_y[obs_idx, :]
    y_diff = T[y_t[i] - d_y[i] for i in obs_idx]
    R_t = Matrix{T}(half_T .* (Q_yy_H[obs_idx, obs_idx] .+ Q_yy_H[obs_idx, obs_idx]'))
    G_t = Q_xy[:, obs_idx]

    local C_tilde::Matrix{T}, y_tilde::Vector{T}, h_tilde::Vector{T}, G_tilde::Matrix{T}
    if _is_diag_matrix(R_t)
        C_tilde = C_t
        y_tilde = y_diff
        h_tilde = T[max(R_t[i, i], zero(T)) for i in 1:k]
        G_tilde = G_t
    else
        E_r = eigen(Symmetric(R_t))
        U_r = Matrix{T}(E_r.vectors)
        C_tilde = U_r' * C_t
        y_tilde = U_r' * y_diff
        h_tilde = T[max(ev, zero(T)) for ev in E_r.values]
        G_tilde = G_t * U_r
    end

    x_eta_shift = zeros(T, nz)
    RQR_rem = copy(Q_xx)
    C_cov = zeros(T, nz, nz)
    ll_t = zero(T)
    pi_scale = maximum(abs, Pi; init=zero(T))

    for i in 1:k
        z_i = Vector{T}(@view C_tilde[i, :])
        h_i = h_tilde[i]
        v_i = y_tilde[i] - dot(z_i, a)
        M_inf = Pi * z_i
        F_inf = dot(z_i, M_inf)
        M_star = Ps * z_i
        F_star = dot(z_i, M_star) + h_i
        tol_F = max(T(1e-12) * max(pi_scale, one(T)) * max(dot(z_i, z_i), one(T)), T(1e-14))

        if F_inf > tol_F
            K0 = M_inf ./ F_inf
            c_i = C_cov * z_i .+ Vector{T}(@view G_tilde[:, i])
            C_cov = C_cov .- c_i * K0'
            a = a .+ K0 .* v_i
            Pi = Pi .- K0 * M_inf'
            _symmetrize!(Pi)
            Ps = Ps .- K0 * M_star' .- M_star * K0' .+ F_star .* (K0 * K0')
            _symmetrize!(Ps)
            ll_t += -half_T * (log2pi + log(F_inf))
        else
            if F_star <= zero(T)
                F_star = max(F_star, max(jitter, T(1e-8)))
            end
            K_r = M_star ./ F_star
            c_i = C_cov * z_i .+ Vector{T}(@view G_tilde[:, i])
            L_i = c_i ./ F_star
            x_eta_shift = x_eta_shift .+ L_i .* v_i
            RQR_rem = RQR_rem .- L_i * c_i'
            _symmetrize!(RQR_rem)
            C_cov = C_cov .- c_i * K_r'
            a = a .+ K_r .* v_i
            A_j = Ps .- K_r * M_star'
            w_j = A_j * z_i
            Ps = A_j .- half_T .* (w_j * K_r' .+ K_r * w_j') .+ h_i .* (K_r * K_r')
            _symmetrize!(Ps)
            ll_t += -half_T * (log2pi + log(F_star) + (v_i * v_i) / F_star)
        end
    end

    rem_inf = maximum(abs, Pi; init=zero(T))
    if rem_inf <= T(1e-10) * max(pi_scale, one(T)) && rem_inf <= T(1e-8)
        fill!(Pi, zero(T))
    end

    z_next = c_z .+ A_z * a .+ x_eta_shift
    Pi_next = A_z * Pi * A_z'
    Ps_next = A_z * Ps * A_z' .+ RQR_rem .+ A_z * C_cov' .+ C_cov * A_z'
    _symmetrize!(Pi_next)
    _symmetrize!(Ps_next)
    return ll_t, z_next, _enforce_psd(Ps_next, zero(T)), Pi_next
end

"""
    quadratic_kalman_loglik(nlss::NonlinearStateSpace{T}, data::AbstractMatrix;
                            filter::QuadraticKalmanFilter=QuadraticKalmanFilter(),
                            kappa::Real=1e6) -> T
    quadratic_kalman_loglik(sol::PerturbationSolution{T}, data::AbstractMatrix,
                            observables::Vector{Symbol};
                            measurement_error=nothing,
                            filter::QuadraticKalmanFilter=QuadraticKalmanFilter(),
                            kappa::Real=1e6) -> T

Compute the deterministic log-likelihood of a 2nd-order pruned perturbation
model via the Quadratic Kalman Filter (Gaussian closure on the compressed
augmented state `z_t = [x_f; x_s; vech(x_f x_f')]`).

Supports zero or positive measurement error `H`, handles `NaN` missing
observations, and collapses identically to the exact linear Gaussian Kalman
filter when second-order terms vanish.

# Keyword Arguments
- `filter::QuadraticKalmanFilter=QuadraticKalmanFilter()`: quadratic Kalman filter initialization and jitter configuration.
- `measurement_error=nothing`: optional observation measurement-error specification (scalar, standard-deviation vector, or covariance matrix) for solution dispatches.
- `kappa::Real=1e6`: diffuse prior variance scale when `filter.init === :diffuse`.
"""
function quadratic_kalman_loglik(nlss::NonlinearStateSpace{T},
                                 data::AbstractMatrix;
                                 filter::QuadraticKalmanFilter=QuadraticKalmanFilter(),
                                 kappa::Real=1e6) where {T<:AbstractFloat}
    data_m = Matrix{T}(data)
    n_obs, T_obs = size(data_m)
    size(nlss.Z, 1) == n_obs || throw(DimensionMismatch(
        "quadratic_kalman_loglik: data has $n_obs rows, expected $(size(nlss.Z, 1))."))

    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_endog = nx + ny
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps

    hx_state = nx > 0 ? Matrix{T}(nlss.hx[:, 1:nx]) : zeros(T, 0, 0)
    eta_x = nx > 0 ? Matrix{T}(nlss.hx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)
    gx_state = ny > 0 ? Matrix{T}(nlss.gx[:, 1:nx]) : zeros(T, 0, nx)
    eta_y = ny > 0 ? Matrix{T}(nlss.gx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)

    pi_x, pj_x, idx_x = _sym2_pairs(nx)
    n_xx = length(pi_x)
    nz = 2 * nx + n_xx

    hxx_in = nlss.order >= 2 ? nlss.hxx : nothing
    gxx_in = nlss.order >= 2 ? nlss.gxx : nothing
    hss = (nlss.order >= 2 && nlss.hsigmasigma !== nothing) ? nlss.hsigmasigma : zeros(T, nx)
    gss = (nlss.order >= 2 && nlss.gsigmasigma !== nothing) ? nlss.gsigmasigma : zeros(T, ny)

    hxx_xx, hxx_xe, hxx_ee, hxx_ee_mean = _qkf_split_xx(T, hxx_in, nx, nx, n_eps, pi_x, pj_x)
    gxx_xx, gxx_xe, gxx_ee, gxx_ee_mean = _qkf_split_xx(T, gxx_in, ny, nx, n_eps, pi_x, pj_x)

    r1 = 1:nx
    r2 = (nx + 1):(2 * nx)
    r3 = (2 * nx + 1):nz

    # Augmented state transition: z_t = c_z + A_z z_{t-1} + B_1 ε + B_xe (x_f ⊗ ε) + B_2 η^(2)
    A_z = zeros(T, nz, nz)
    c_z = zeros(T, nz)
    B_1 = zeros(T, nz, n_eps)
    B_xe = zeros(T, nz, nx * n_eps)
    B_2 = zeros(T, nz, n_eps * n_eps)

    if nx > 0
        A_z[r1, r1] .= hx_state
        B_1[r1, :] .= eta_x

        A_z[r2, r2] .= hx_state
        A_z[r2, r3] .= T(0.5) .* hxx_xx
        c_z[r2] .= T(0.5) .* (hss .+ hxx_ee_mean)
        B_xe[r2, :] .= T(0.5) .* hxx_xe
        B_2[r2, :] .= T(0.5) .* hxx_ee

        @inbounds for k in 1:n_xx
            i = pi_x[k]
            j = pj_x[k]
            row = 2 * nx + k
            # x_f ⊗ x_f propagation into vech
            for m in 1:n_xx
                a = pi_x[m]
                b = pj_x[m]
                if a == b
                    A_z[row, 2 * nx + m] = hx_state[i, a] * hx_state[j, a]
                else
                    A_z[row, 2 * nx + m] = hx_state[i, a] * hx_state[j, b] +
                                           hx_state[i, b] * hx_state[j, a]
                end
            end
            # x_f ⊗ ε cross terms
            for a in 1:nx, p in 1:n_eps
                col = (a - 1) * n_eps + p
                B_xe[row, col] = hx_state[i, a] * eta_x[j, p] + hx_state[j, a] * eta_x[i, p]
            end
            # ε ⊗ ε quadratic terms and mean
            c_val = zero(T)
            for p in 1:n_eps, q in 1:n_eps
                col = (p - 1) * n_eps + q
                val = eta_x[i, p] * eta_x[j, q]
                B_2[row, col] = val
                p == q && (c_val += val)
            end
            c_z[row] = c_val
        end
    end

    # Observation map: y_obs_t = d_y + C_y z_{t-1} + D_1 ε + D_xe (x_f ⊗ ε) + D_2 η^(2) + v_t
    C_full = zeros(T, n_endog, nz)
    d_full = zeros(T, n_endog)
    D1_full = zeros(T, n_endog, n_eps)
    Dxe_full = zeros(T, n_endog, nx * n_eps)
    D2_full = zeros(T, n_endog, n_eps * n_eps)

    @inbounds for (k, si) in enumerate(nlss.state_indices)
        if nx > 0
            C_full[si, r1] .= @view hx_state[k, :]
            C_full[si, r2] .= @view hx_state[k, :]
            C_full[si, r3] .= T(0.5) .* @view hxx_xx[k, :]
            Dxe_full[si, :] .= T(0.5) .* @view hxx_xe[k, :]
        end
        d_full[si] = T(0.5) * (hss[k] + hxx_ee_mean[k])
        D1_full[si, :] .= @view eta_x[k, :]
        D2_full[si, :] .= T(0.5) .* @view hxx_ee[k, :]
    end
    @inbounds for (k, ci) in enumerate(nlss.control_indices)
        if nx > 0
            C_full[ci, r1] .= @view gx_state[k, :]
            C_full[ci, r2] .= @view gx_state[k, :]
            C_full[ci, r3] .= T(0.5) .* @view gxx_xx[k, :]
            Dxe_full[ci, :] .= T(0.5) .* @view gxx_xe[k, :]
        end
        d_full[ci] = T(0.5) * (gss[k] + gxx_ee_mean[k])
        D1_full[ci, :] .= @view eta_y[k, :]
        D2_full[ci, :] .= T(0.5) .* @view gxx_ee[k, :]
    end

    C_y = nlss.Z * C_full
    d_y = nlss.d .+ nlss.Z * d_full
    D_1 = nlss.Z * D1_full
    D_xe = nlss.Z * Dxe_full
    D_2 = nlss.Z * D2_full

    B_tilde = hcat(B_1, B_xe)
    D_tilde = hcat(D_1, D_xe)
    Sig_eta2 = _gauss_eta2_cov(T, n_eps)
    B2_S_B2 = B_2 * Sig_eta2 * B_2'
    D2_S_D2 = D_2 * Sig_eta2 * D_2'
    B2_S_D2 = B_2 * Sig_eta2 * D_2'
    I_ne = Matrix{T}(I, n_eps, n_eps)

    # Initialization
    z_cur = zeros(T, nz)
    P_cur = zeros(T, nz, nz)
    P_inf_cur = zeros(T, nz, nz)
    if nx > 0 && filter.init === :stationary
        is_stat = maximum(abs, eigvals(hx_state)) < one(T) - T(1e-6)
        if is_stat
            z_cur = (Matrix{T}(I, nz, nz) - A_z) \ c_z
            Var_xf = _dlyap(hx_state, eta_x * eta_x')
            Var_xf = T(0.5) .* (Var_xf .+ Var_xf')
            G_block0 = zeros(T, 1 + nx, 1 + nx)
            G_block0[1, 1] = one(T)
            G_block0[2:end, 2:end] .= Var_xf
            G_0 = kron(G_block0, I_ne)
            Q_0 = B_tilde * G_0 * B_tilde' .+ B2_S_B2
            Q_0 = T(0.5) .* (Q_0 .+ Q_0')
            P_cur = _dlyap(A_z, Q_0)
            P_cur = _enforce_psd(P_cur, zero(T))
        else
            Q_0 = B_1 * B_1' .+ B2_S_B2
            Q_0 = T(0.5) .* (Q_0 .+ Q_0')
            _, P_inf_cur, P_cur = _diffuse_partition(A_z, Q_0; tol=T(1e-6))
            P_cur = _enforce_psd(P_cur, zero(T))
        end
    end

    has_nan = any(isnan, data_m)
    ll = zero(T)
    log2pi = T(log(2 * T(pi)))
    G_block = zeros(T, 1 + nx, 1 + nx)
    G_block[1, 1] = one(T)

    for t in 1:T_obs
        if nx > 0
            x_hat = @view z_cur[1:nx]
            P_ff = @view P_cur[1:nx, 1:nx]
            G_block[1, 2:end] .= x_hat
            G_block[2:end, 1] .= x_hat
            G_block[2:end, 2:end] .= P_ff .+ x_hat * x_hat'
        end
        G_t = kron(G_block, I_ne)

        Q_xx = B_tilde * G_t * B_tilde' .+ B2_S_B2
        Q_yy = D_tilde * G_t * D_tilde' .+ D2_S_D2
        Q_xy = B_tilde * G_t * D_tilde' .+ B2_S_D2

        y_t = @view data_m[:, t]
        if maximum(abs, P_inf_cur; init=zero(T)) > T(1e-10)
            ll_t, z_cur, P_cur, P_inf_cur = _nl_diffuse_correlated_step(
                z_cur, P_cur, P_inf_cur, c_z, A_z, d_y, C_y,
                Q_xx, Q_yy .+ nlss.H, Q_xy, y_t, has_nan, T(filter.jitter))
            ll += ll_t
            isfinite(ll) || return T(-Inf)
            continue
        end

        z_pred = c_z .+ A_z * z_cur
        y_pred = d_y .+ C_y * z_cur
        P_pred = A_z * P_cur * A_z' .+ Q_xx
        P_pred = T(0.5) .* (P_pred .+ P_pred')

        if has_nan && any(isnan, y_t)
            obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
            k_obs = length(obs_idx)
            if k_obs == 0
                z_cur = z_pred
                P_cur = P_pred
                continue
            end
            C_t = C_y[obs_idx, :]
            v_t = T[y_t[i] - y_pred[i] for i in obs_idx]
            F_t = C_t * P_cur * C_t' .+ Q_yy[obs_idx, obs_idx] .+ nlss.H[obs_idx, obs_idx]
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(max(filter.jitter, 1e-8)) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf)
            end
            alpha_t = F_chol \ v_t
            ll += -T(0.5) * (k_obs * log2pi + T(logdet(F_chol)) + dot(v_t, alpha_t))
            S_zy = A_z * P_cur * C_t' .+ Q_xy[:, obs_idx]
            K_t = (F_chol \ S_zy')'
            z_cur = z_pred .+ K_t * v_t
            P_cur = _enforce_psd(P_pred .- K_t * S_zy', zero(T))
        else
            v_t = Vector{T}(y_t) .- y_pred
            F_t = C_y * P_cur * C_y' .+ Q_yy .+ nlss.H
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(max(filter.jitter, 1e-8)) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf)
            end
            alpha_t = F_chol \ v_t
            ll += -T(0.5) * (n_obs * log2pi + T(logdet(F_chol)) + dot(v_t, alpha_t))
            S_zy = A_z * P_cur * C_y' .+ Q_xy
            K_t = (F_chol \ S_zy')'
            z_cur = z_pred .+ K_t * v_t
            P_cur = _enforce_psd(P_pred .- K_t * S_zy', zero(T))
        end
        isfinite(ll) || return T(-Inf)
    end

    return ll
end

function quadratic_kalman_loglik(sol::PerturbationSolution{T},
                                 data::AbstractMatrix,
                                 observables::Vector{Symbol};
                                 measurement_error=nothing,
                                 filter::QuadraticKalmanFilter=QuadraticKalmanFilter(),
                                 kappa::Real=1e6) where {T<:AbstractFloat}
    data_m = _orient_data(data, length(observables), T)
    Z, d, H = _build_observation_equation(sol.spec, observables, measurement_error)
    nlss = _build_nonlinear_state_space(sol, Z, d, H)
    return quadratic_kalman_loglik(nlss, data_m; filter=filter, kappa=kappa)
end

# =============================================================================
# 3. Cubic Kalman Filter (Order-3 Pruned Gaussian Closure)
# =============================================================================

# Positive-weight Gaussian shock quadrature rule scaling gracefully with n_eps
function _ckf_shock_quadrature(::Type{T}, n_eps::Int, n_gh::Int) where {T<:AbstractFloat}
    if n_eps == 0
        return zeros(T, 1, 0), T[one(T)]
    elseif n_eps <= 3
        return _gauss_hermite_scaled(n_gh, Matrix{T}(I, n_eps, n_eps))
    elseif n_eps == 4
        return _gauss_hermite_scaled(min(n_gh, 3), Matrix{T}(I, n_eps, n_eps))
    else
        # Positive-weight symmetric cubature: origin + 2*n_eps axial + 4*C(n_eps,2) pair nodes
        # Matches E[ε] = 0, E[ε ε'] = I, all odd moments = 0 with strictly non-negative weights
        n_pairs = 2 * n_eps * (n_eps - 1)
        n_pts = 1 + 2 * n_eps + n_pairs
        nodes = zeros(T, n_pts, n_eps)
        weights = Vector{T}(undef, n_pts)
        w_ax_eff = one(T) / T(4 * n_eps)
        w_pair_eff = one(T) / T(4 * n_eps * (n_eps - 1))
        w_0 = max(zero(T), one(T) - T(2 * n_eps) * w_ax_eff - T(n_pairs) * w_pair_eff)
        r_eff = sqrt(one(T) / (T(2) * w_ax_eff + T(4 * (n_eps - 1)) * w_pair_eff))
        weights[1] = w_0
        row = 1
        @inbounds for i in 1:n_eps
            row += 1
            nodes[row, i] = r_eff
            weights[row] = w_ax_eff
            row += 1
            nodes[row, i] = -r_eff
            weights[row] = w_ax_eff
        end
        @inbounds for i in 1:n_eps, j in (i + 1):n_eps
            for s1 in (-one(T), one(T)), s2 in (-one(T), one(T))
                row += 1
                nodes[row, i] = s1 * r_eff
                nodes[row, j] = s2 * r_eff
                weights[row] = w_pair_eff
            end
        end
        weights ./= sum(weights)
        return nodes, weights
    end
end

# Build exact affine matrices Φ(ε) (nz × (1+nz)) and Ψ(ε) (n_obs × (1+nz)) for order-3 pruned system
function _ckf_affine_node(nlss::NonlinearStateSpace{T},
                          hx_state::Matrix{T}, eta_x::Matrix{T},
                          gx_state::Matrix{T}, eta_y::Matrix{T},
                          hxx_xx::Matrix{T}, hxx_xe::Matrix{T}, hxx_ee::Matrix{T},
                          gxx_xx::Matrix{T}, gxx_xe::Matrix{T}, gxx_ee::Matrix{T},
                          eps::Vector{T},
                          pi2::Vector{Int}, pj2::Vector{Int}, idx2::Matrix{Int},
                          ti3::Vector{Int}, tj3::Vector{Int}, tl3::Vector{Int}, idx3::Array{Int,3}) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_endog = nx + ny
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    nv2 = nv * nv
    n_xx = length(pi2)
    n_xxx = length(ti3)
    nz = 3 * nx + n_xx + nx * nx + n_xxx
    inv6 = one(T) / T(6)

    # Row ranges in z
    r1 = 1:nx
    r2 = (nx + 1):(2 * nx)
    r3 = (2 * nx + 1):(2 * nx + n_xx)
    r4 = (2 * nx + n_xx + 1):(3 * nx + n_xx)
    r5 = (3 * nx + n_xx + 1):(3 * nx + n_xx + nx * nx)
    r6 = (3 * nx + n_xx + nx * nx + 1):nz

    # Column ranges in z̃ = [1; z]
    c0 = 1
    c1 = (first(r1) + 1):(last(r1) + 1)
    c2 = (first(r2) + 1):(last(r2) + 1)
    c3 = (first(r3) + 1):(last(r3) + 1)
    c4 = (first(r4) + 1):(last(r4) + 1)
    c5 = (first(r5) + 1):(last(r5) + 1)
    c6 = (first(r6) + 1):(last(r6) + 1)

    Phi = zeros(T, nz, 1 + nz)
    W_endog = zeros(T, n_endog, 1 + nz)

    u = nx > 0 ? eta_x * eps : zeros(T, 0)
    ee = kron(eps, eps)
    hss = nlss.hsigmasigma !== nothing ? nlss.hsigmasigma : zeros(T, nx)
    gss = nlss.gsigmasigma !== nothing ? nlss.gsigmasigma : zeros(T, ny)
    hsss = nlss.hsigmasigmasigma !== nothing ? nlss.hsigmasigmasigma : zeros(T, nx)
    gsss = nlss.gsigmasigmasigma !== nothing ? nlss.gsigmasigmasigma : zeros(T, ny)

    # Helper: accumulate 3rd-order tensor term (1/6) * M3 * (vf ⊗ vf ⊗ vf) into affine row block
    function _accum_cubic_tensor!(dest::AbstractMatrix{T}, rows_dest, M3::Union{Nothing,Matrix{T}}, nrow::Int)
        (M3 === nothing || nrow == 0) && return nothing
        @inbounds for a in 1:nv, b in 1:nv, c in 1:nv
            col3 = (a - 1) * nv2 + (b - 1) * nv + c
            n_x_cnt = (a <= nx ? 1 : 0) + (b <= nx ? 1 : 0) + (c <= nx ? 1 : 0)
            if n_x_cnt == 3
                tc = c6[idx3[a, b, c]]
                for r in 1:nrow
                    dest[rows_dest[r], tc] += inv6 * M3[r, col3]
                end
            elseif n_x_cnt == 2
                # Identify the two state indices and one shock index
                if a > nx
                    sc = eps[a - nx] * inv6
                    tc = c3[idx2[b, c]]
                elseif b > nx
                    sc = eps[b - nx] * inv6
                    tc = c3[idx2[a, c]]
                else
                    sc = eps[c - nx] * inv6
                    tc = c3[idx2[a, b]]
                end
                for r in 1:nrow
                    dest[rows_dest[r], tc] += sc * M3[r, col3]
                end
            elseif n_x_cnt == 1
                if a <= nx
                    sc = eps[b - nx] * eps[c - nx] * inv6
                    tc = c1[a]
                elseif b <= nx
                    sc = eps[a - nx] * eps[c - nx] * inv6
                    tc = c1[b]
                else
                    sc = eps[a - nx] * eps[b - nx] * inv6
                    tc = c1[c]
                end
                for r in 1:nrow
                    dest[rows_dest[r], tc] += sc * M3[r, col3]
                end
            else
                sc = eps[a - nx] * eps[b - nx] * eps[c - nx] * inv6
                for r in 1:nrow
                    dest[rows_dest[r], c0] += sc * M3[r, col3]
                end
            end
        end
        return nothing
    end

    # Helper: accumulate hxx * (vf ⊗ vs) for xs terms
    function _accum_cross_xs!(dest::AbstractMatrix{T}, rows_dest, M2::Union{Nothing,Matrix{T}}, nrow::Int)
        (M2 === nothing || nrow == 0) && return nothing
        @inbounds for a in 1:nx, b in 1:nx
            col2 = (a - 1) * nv + b
            tc = c5[(a - 1) * nx + b]
            for r in 1:nrow
                dest[rows_dest[r], tc] += M2[r, col2]
            end
        end
        @inbounds for p in 1:n_eps, b in 1:nx
            col2 = (nx + p - 1) * nv + b
            ep = eps[p]
            tc = c2[b]
            for r in 1:nrow
                dest[rows_dest[r], tc] += ep * M2[r, col2]
            end
        end
        return nothing
    end

    # Block 1: xf' = hx * xf + u
    if nx > 0
        Phi[r1, c1] .= hx_state
        Phi[r1, c0] .= u

        # Block 2: xs' = hx * xs + 0.5 * hxx_xx * vech(xf^2) + As_xf * xf + cs
        As_xf = zeros(T, nx, nx)
        @inbounds for a in 1:nx, p in 1:n_eps
            col_xe = (a - 1) * n_eps + p
            ep = T(0.5) * eps[p]
            for i in 1:nx
                As_xf[i, a] += hxx_xe[i, col_xe] * ep
            end
        end
        cs = T(0.5) .* hss .+ T(0.5) .* (hxx_ee * ee)
        Phi[r2, c2] .= hx_state
        Phi[r2, c3] .= T(0.5) .* hxx_xx
        Phi[r2, c1] .= As_xf
        Phi[r2, c0] .= cs

        # Block 3: vech(xf' * xf'')
        @inbounds for k in 1:n_xx
            i = pi2[k]
            j = pj2[k]
            row = r3[k]
            Phi[row, c0] = u[i] * u[j]
            for a in 1:nx
                Phi[row, c1[a]] = hx_state[i, a] * u[j] + hx_state[j, a] * u[i]
            end
            for m in 1:n_xx
                a = pi2[m]
                b = pj2[m]
                Phi[row, c3[m]] = a == b ? (hx_state[i, a] * hx_state[j, a]) :
                                  (hx_state[i, a] * hx_state[j, b] + hx_state[i, b] * hx_state[j, a])
            end
        end

        # Block 4: xr'
        Phi[r4, c4] .= hx_state
        Phi[r4, c0] .+= inv6 .* hsss
        if nlss.hsigmax !== nothing
            Phi[r4, c1] .+= T(0.5) .* @view(nlss.hsigmax[:, 1:nx])
            Phi[r4, c0] .+= T(0.5) .* (@view(nlss.hsigmax[:, (nx + 1):nv]) * eps)
        end
        _accum_cross_xs!(Phi, r4, nlss.hxx, nx)
        _accum_cubic_tensor!(Phi, r4, nlss.hxxx, nx)

        # Block 5: vec(xf' ⊗ xs') = vec((hx * xf + u) ⊗ (hx * xs + 0.5*hxx_xx*vech(xf^2) + As_xf*xf + cs))
        @inbounds for i in 1:nx, j in 1:nx
            row = r5[(i - 1) * nx + j]
            ui = u[i]
            csj = cs[j]
            # Constant: u_i * cs_j
            Phi[row, c0] += ui * csj
            # Linear in xf: hx[i,a]*cs_j + ui*As_xf[j,a]
            for a in 1:nx
                Phi[row, c1[a]] += hx_state[i, a] * csj + ui * As_xf[j, a]
            end
            # Linear in xs: ui * hx[j, b]
            for b in 1:nx
                Phi[row, c2[b]] += ui * hx_state[j, b]
            end
            # Quadratic in xf (vech): hx[i,a]*As_xf[j,b] + ui * 0.5 * hxx_xx[j, m]
            for a in 1:nx, b in 1:nx
                Phi[row, c3[idx2[a, b]]] += hx_state[i, a] * As_xf[j, b]
            end
            for m in 1:n_xx
                Phi[row, c3[m]] += ui * T(0.5) * hxx_xx[j, m]
            end
            # Bilinear xf ⊗ xs: hx[i, a] * hx[j, b]
            for a in 1:nx, b in 1:nx
                Phi[row, c5[(a - 1) * nx + b]] += hx_state[i, a] * hx_state[j, b]
            end
            # Cubic in xf (vech3): hx[i, a] * 0.5 * hxx_xx[j, m] where m = (b, c)
            for a in 1:nx, m in 1:n_xx
                b = pi2[m]
                c = pj2[m]
                Phi[row, c6[idx3[a, b, c]]] += hx_state[i, a] * T(0.5) * hxx_xx[j, m]
            end
        end

        # Block 6: vech3((xf')^3)
        @inbounds for k in 1:n_xxx
            i = ti3[k]
            j = tj3[k]
            l = tl3[k]
            row = r6[k]
            ui, uj, ul = u[i], u[j], u[l]
            Phi[row, c0] = ui * uj * ul
            for a in 1:nx
                Phi[row, c1[a]] += hx_state[i, a] * uj * ul +
                                   ui * hx_state[j, a] * ul +
                                   ui * uj * hx_state[l, a]
            end
            for a in 1:nx, b in 1:nx
                m = idx2[a, b]
                Phi[row, c3[m]] += hx_state[i, a] * hx_state[j, b] * ul +
                                   hx_state[i, a] * uj * hx_state[l, b] +
                                   ui * hx_state[j, a] * hx_state[l, b]
            end
            for a in 1:nx, b in 1:nx, c in 1:nx
                Phi[row, c6[idx3[a, b, c]]] += hx_state[i, a] * hx_state[j, b] * hx_state[l, c]
            end
        end

        # Endogenous state rows = xf' + xs' + xr'
        @inbounds for (k, si) in enumerate(nlss.state_indices)
            for col in 1:(1 + nz)
                W_endog[si, col] = Phi[r1[k], col] + Phi[r2[k], col] + Phi[r4[k], col]
            end
        end
    end

    # Endogenous control rows
    if ny > 0
        Ag_xf = zeros(T, ny, nx)
        @inbounds for a in 1:nx, p in 1:n_eps
            col_xe = (a - 1) * n_eps + p
            ep = T(0.5) * eps[p]
            for i in 1:ny
                Ag_xf[i, a] += gxx_xe[i, col_xe] * ep
            end
        end
        cg = eta_y * eps .+ T(0.5) .* gss .+ T(0.5) .* (gxx_ee * ee) .+ inv6 .* gsss
        @inbounds for (k, ci) in enumerate(nlss.control_indices)
            W_endog[ci, c0] += cg[k]
            if nx > 0
                for a in 1:nx
                    W_endog[ci, c1[a]] += gx_state[k, a] + Ag_xf[k, a]
                    W_endog[ci, c2[a]] += gx_state[k, a]
                    W_endog[ci, c4[a]] += gx_state[k, a]
                end
                for m in 1:n_xx
                    W_endog[ci, c3[m]] += T(0.5) * gxx_xx[k, m]
                end
            end
        end
        if nlss.gsigmax !== nothing
            @inbounds for (k, ci) in enumerate(nlss.control_indices)
                for a in 1:nx
                    W_endog[ci, c1[a]] += T(0.5) * nlss.gsigmax[k, a]
                end
                for p in 1:n_eps
                    W_endog[ci, c0] += T(0.5) * nlss.gsigmax[k, nx + p] * eps[p]
                end
            end
        end
        _accum_cross_xs!(W_endog, nlss.control_indices, nlss.gxx, ny)
        _accum_cubic_tensor!(W_endog, nlss.control_indices, nlss.gxxx, ny)
    end

    Psi = nlss.Z * W_endog
    Psi[:, c0] .+= nlss.d
    return Phi, Psi
end

"""
    cubic_kalman_loglik(nlss::NonlinearStateSpace{T}, data::AbstractMatrix;
                        filter::CubicKalmanFilter=CubicKalmanFilter()) -> T
    cubic_kalman_loglik(sol::PerturbationSolution{T}, data::AbstractMatrix,
                        observables::Vector{Symbol};
                        measurement_error=nothing,
                        filter::CubicKalmanFilter=CubicKalmanFilter()) -> T

Compute the deterministic log-likelihood of a 3rd-order pruned perturbation
model via the Cubic Kalman Filter (Gaussian closure on the compressed order-3
pruned augmented state). Delegates directly to [`quadratic_kalman_loglik`](@ref)
when `nlss.order <= 2`.

# Keyword Arguments
- `filter::CubicKalmanFilter=CubicKalmanFilter()`: cubic Kalman filter initialization, quadrature order, and jitter configuration.
- `measurement_error=nothing`: optional observation measurement-error specification for solution dispatches.
- `kappa::Real=1e6`: diffuse prior variance scale when `filter.init === :diffuse`.
"""
function cubic_kalman_loglik(nlss::NonlinearStateSpace{T},
                             data::AbstractMatrix;
                             filter::CubicKalmanFilter=CubicKalmanFilter(),
                             kappa::Real=1e6) where {T<:AbstractFloat}
    if nlss.order <= 2
        return quadratic_kalman_loglik(nlss, data;
            filter=QuadraticKalmanFilter(init=filter.init, jitter=filter.jitter),
            kappa=kappa)
    end
    data_m = Matrix{T}(data)
    n_obs, T_obs = size(data_m)
    size(nlss.Z, 1) == n_obs || throw(DimensionMismatch(
        "cubic_kalman_loglik: data has $n_obs rows, expected $(size(nlss.Z, 1))."))

    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps

    hx_state = nx > 0 ? Matrix{T}(nlss.hx[:, 1:nx]) : zeros(T, 0, 0)
    eta_x = nx > 0 ? Matrix{T}(nlss.hx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)
    gx_state = ny > 0 ? Matrix{T}(nlss.gx[:, 1:nx]) : zeros(T, 0, nx)
    eta_y = ny > 0 ? Matrix{T}(nlss.gx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)

    pi2, pj2, idx2 = _sym2_pairs(nx)
    ti3, tj3, tl3, idx3 = _sym3_triples(nx)
    n_xx = length(pi2)
    n_xxx = length(ti3)
    nz = 3 * nx + n_xx + nx * nx + n_xxx

    hxx_xx, hxx_xe, hxx_ee, _ = _qkf_split_xx(T, nlss.hxx, nx, nx, n_eps, pi2, pj2)
    gxx_xx, gxx_xe, gxx_ee, _ = _qkf_split_xx(T, nlss.gxx, ny, nx, n_eps, pi2, pj2)

    nodes, weights = _ckf_shock_quadrature(T, n_eps, filter.n_gh)
    n_q = length(weights)

    Phi_list = Vector{Matrix{T}}(undef, n_q)
    Psi_list = Vector{Matrix{T}}(undef, n_q)
    Phi_bar = zeros(T, nz, 1 + nz)
    Psi_bar = zeros(T, n_obs, 1 + nz)

    for q in 1:n_q
        eps_q = n_eps > 0 ? Vector{T}(@view nodes[q, :]) : zeros(T, 0)
        Phi_q, Psi_q = _ckf_affine_node(nlss, hx_state, eta_x, gx_state, eta_y,
                                        hxx_xx, hxx_xe, hxx_ee, gxx_xx, gxx_xe, gxx_ee,
                                        eps_q, pi2, pj2, idx2, ti3, tj3, tl3, idx3)
        Phi_list[q] = Phi_q
        Psi_list[q] = Psi_q
        Phi_bar .+= weights[q] .* Phi_q
        Psi_bar .+= weights[q] .* Psi_q
    end

    dPhi_list = [Phi_list[q] .- Phi_bar for q in 1:n_q]
    dPsi_list = [Psi_list[q] .- Psi_bar for q in 1:n_q]

    A_eff = Phi_bar[:, 2:end]
    c_eff = Phi_bar[:, 1]
    C_eff = Psi_bar[:, 2:end]
    d_eff = Psi_bar[:, 1]

    # Stationary initialization via exact fixed-point Lyapunov
    z_cur = zeros(T, nz)
    P_cur = zeros(T, nz, nz)
    P_inf_cur = zeros(T, nz, nz)
    if nx > 0 && filter.init === :stationary
        is_stat = maximum(abs, eigvals(hx_state)) < one(T) - T(1e-6)
        if is_stat
            z_cur = (Matrix{T}(I, nz, nz) - A_eff) \ c_eff
            M_zt = zeros(T, 1 + nz, 1 + nz)
            M_zt[1, 1] = one(T)
            M_zt[1, 2:end] .= z_cur
            M_zt[2:end, 1] .= z_cur
            P_fp = zeros(T, nz, nz)
            for _ in 1:40
                M_zt[2:end, 2:end] .= P_fp .+ z_cur * z_cur'
                Q_fp = zeros(T, nz, nz)
                for q in 1:n_q
                    Q_fp .+= weights[q] .* (dPhi_list[q] * M_zt * dPhi_list[q]')
                end
                Q_fp = T(0.5) .* (Q_fp .+ Q_fp')
                P_new = _dlyap(A_eff, Q_fp)
                P_new = _enforce_psd(P_new, zero(T))
                delta = maximum(abs, P_new .- P_fp) / max(one(T), maximum(abs, P_new))
                P_fp = P_new
                delta < T(1e-10) && break
            end
            P_cur = _enforce_psd(P_fp, zero(T))
        else
            Q_0 = zeros(T, nz, nz)
            M0 = zeros(T, 1 + nz, 1 + nz)
            M0[1, 1] = one(T)
            for q in 1:n_q
                Q_0 .+= weights[q] .* (dPhi_list[q] * M0 * dPhi_list[q]')
            end
            Q_0 = T(0.5) .* (Q_0 .+ Q_0')
            _, P_inf_cur, P_cur = _diffuse_partition(A_eff, Q_0; tol=T(1e-6))
            P_cur = _enforce_psd(P_cur, zero(T))
        end
    end

    has_nan = any(isnan, data_m)
    ll = zero(T)
    log2pi = T(log(2 * T(pi)))
    M_zt = zeros(T, 1 + nz, 1 + nz)
    M_zt[1, 1] = one(T)

    for t in 1:T_obs
        if nz > 0
            M_zt[1, 2:end] .= z_cur
            M_zt[2:end, 1] .= z_cur
            M_zt[2:end, 2:end] .= P_cur .+ z_cur * z_cur'
        end

        Q_xx = zeros(T, nz, nz)
        Q_yy = zeros(T, n_obs, n_obs)
        Q_xy = zeros(T, nz, n_obs)
        for q in 1:n_q
            wq = weights[q]
            dPhi_M = dPhi_list[q] * M_zt
            dPsi_M = dPsi_list[q] * M_zt
            Q_xx .+= wq .* (dPhi_M * dPhi_list[q]')
            Q_yy .+= wq .* (dPsi_M * dPsi_list[q]')
            Q_xy .+= wq .* (dPhi_M * dPsi_list[q]')
        end

        y_t = @view data_m[:, t]
        if maximum(abs, P_inf_cur; init=zero(T)) > T(1e-10)
            ll_t, z_cur, P_cur, P_inf_cur = _nl_diffuse_correlated_step(
                z_cur, P_cur, P_inf_cur, c_eff, A_eff, d_eff, C_eff,
                Q_xx, Q_yy .+ nlss.H, Q_xy, y_t, has_nan, T(filter.jitter))
            ll += ll_t
            isfinite(ll) || return T(-Inf)
            continue
        end

        z_pred = c_eff .+ A_eff * z_cur
        y_pred = d_eff .+ C_eff * z_cur
        P_pred = A_eff * P_cur * A_eff' .+ Q_xx
        P_pred = T(0.5) .* (P_pred .+ P_pred')

        if has_nan && any(isnan, y_t)
            obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
            k_obs = length(obs_idx)
            if k_obs == 0
                z_cur = z_pred
                P_cur = P_pred
                continue
            end
            C_t = C_eff[obs_idx, :]
            v_t = T[y_t[i] - y_pred[i] for i in obs_idx]
            F_t = C_t * P_cur * C_t' .+ Q_yy[obs_idx, obs_idx] .+ nlss.H[obs_idx, obs_idx]
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(max(filter.jitter, 1e-8)) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf)
            end
            alpha_t = F_chol \ v_t
            ll += -T(0.5) * (k_obs * log2pi + T(logdet(F_chol)) + dot(v_t, alpha_t))
            S_zy = A_eff * P_cur * C_t' .+ Q_xy[:, obs_idx]
            K_t = (F_chol \ S_zy')'
            z_cur = z_pred .+ K_t * v_t
            P_cur = _enforce_psd(P_pred .- K_t * S_zy', zero(T))
        else
            v_t = Vector{T}(y_t) .- y_pred
            F_t = C_eff * P_cur * C_eff' .+ Q_yy .+ nlss.H
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(max(filter.jitter, 1e-8)) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf)
            end
            alpha_t = F_chol \ v_t
            ll += -T(0.5) * (n_obs * log2pi + T(logdet(F_chol)) + dot(v_t, alpha_t))
            S_zy = A_eff * P_cur * C_eff' .+ Q_xy
            K_t = (F_chol \ S_zy')'
            z_cur = z_pred .+ K_t * v_t
            P_cur = _enforce_psd(P_pred .- K_t * S_zy', zero(T))
        end
        isfinite(ll) || return T(-Inf)
    end

    return ll
end

function cubic_kalman_loglik(sol::PerturbationSolution{T},
                             data::AbstractMatrix,
                             observables::Vector{Symbol};
                             measurement_error=nothing,
                             filter::CubicKalmanFilter=CubicKalmanFilter(),
                             kappa::Real=1e6) where {T<:AbstractFloat}
    data_m = _orient_data(data, length(observables), T)
    Z, d, H = _build_observation_equation(sol.spec, observables, measurement_error)
    nlss = _build_nonlinear_state_space(sol, Z, d, H)
    return cubic_kalman_loglik(nlss, data_m; filter=filter, kappa=kappa)
end

# =============================================================================
# 4. Tempered Particle Filter (Herbst & Schorfheide 2019)
# =============================================================================

# Compute quadratic form q[k] = (y_t - Z * s_k - d)' H_inv (y_t - Z * s_k - d) for all N particles
function _tpf_quad_forms!(q_vec::Vector{T}, innovations::Matrix{T}, tmp_obs::Matrix{T},
                          S::Matrix{T}, y_t::AbstractVector{T},
                          Z::Matrix{T}, d::Vector{T}, H_inv::Matrix{T}) where {T<:AbstractFloat}
    n_obs = length(y_t)
    N = size(S, 2)
    @inbounds for k in 1:N
        @simd for i in 1:n_obs
            innovations[i, k] = y_t[i] - d[i]
        end
    end
    mul!(innovations, Z, S, -one(T), one(T))
    mul!(tmp_obs, H_inv, innovations)
    @inbounds for k in 1:N
        s = zero(T)
        @simd for i in 1:n_obs
            s += innovations[i, k] * tmp_obs[i, k]
        end
        q_vec[k] = s
    end
    return q_vec
end

# Single-particle quadratic form (y_t - Z * s - d)' H_inv (y_t - Z * s - d)
@inline function _tpf_quad_single(s::AbstractVector{T}, y_t::AbstractVector{T},
                                  Z::Matrix{T}, d::Vector{T}, H_inv::Matrix{T}) where {T<:AbstractFloat}
    inn = y_t .- Z * s .- d
    return dot(inn, H_inv * inn)
end

# Bisect next within-period tempering parameter phi_new ∈ (phi_old, 1] targeting InEff <= r_star
function _tpf_next_phi(q_vec::Vector{T}, phi_old::T, r_star::T) where {T<:AbstractFloat}
    N = length(q_vec)
    lw = Vector{T}(undef, N)
    function _ineff(phi_cand::T)
        dphi = phi_cand - phi_old
        @inbounds for k in 1:N
            lw[k] = -T(0.5) * dphi * q_vec[k]
        end
        a = _logsumexp(lw)
        isfinite(a) || return T(Inf)
        b = _logsumexp(T(2) .* lw)
        ess = exp(T(2) * a - b)
        return ess > zero(T) ? T(N) / ess : T(Inf)
    end

    if _ineff(one(T)) <= r_star
        return one(T)
    end
    lo = phi_old
    hi = one(T)
    mid = T(0.5) * (lo + hi)
    for _ in 1:40
        mid = T(0.5) * (lo + hi)
        if _ineff(mid) <= r_star
            lo = mid
        else
            hi = mid
        end
        (hi - lo) < T(1e-10) && break
    end
    return min(one(T), max(lo, phi_old + T(1e-6)))
end

# Single-particle transition helpers for TPF shock mutation
function _tpf_step_one(ss::DSGEStateSpace{T}, s_prev::AbstractVector{T},
                       eps::AbstractVector{T}) where {T<:AbstractFloat}
    return ss.G1 * s_prev .+ ss.impact * eps
end

function _tpf_step_one_nl(nlss::NonlinearStateSpace{T},
                          xf_prev::AbstractVector{T}, xs_prev::AbstractVector{T},
                          xr_prev::AbstractVector{T}, eps::AbstractVector{T}) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_endog = nx + ny
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    ord = nlss.order

    hx_state = nx > 0 ? @view(nlss.hx[:, 1:nx]) : zeros(T, 0, 0)
    eta_x = nx > 0 ? @view(nlss.hx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)
    gx_state = ny > 0 ? @view(nlss.gx[:, 1:nx]) : zeros(T, 0, nx)
    eta_y = ny > 0 ? @view(nlss.gx[:, (nx + 1):nv]) : zeros(T, 0, n_eps)

    xf_new = nx > 0 ? (hx_state * xf_prev .+ eta_x * eps) : zeros(T, 0)
    y_val = ny > 0 ? ((nx > 0 ? gx_state * xf_prev : zeros(T, ny)) .+ eta_y * eps) : zeros(T, 0)
    xs_new = zeros(T, nx)
    xr_new = zeros(T, nx)

    if ord >= 2
        vf = vcat(xf_prev, eps)
        kvf = kron(vf, vf)
        if nx > 0
            xs_new = hx_state * xs_prev
            nlss.hxx !== nothing && mul!(xs_new, nlss.hxx, kvf, T(0.5), one(T))
            nlss.hsigmasigma !== nothing && (xs_new .+= T(0.5) .* nlss.hsigmasigma)
        end
        if ny > 0
            nx > 0 && mul!(y_val, gx_state, xs_prev, one(T), one(T))
            nlss.gxx !== nothing && mul!(y_val, nlss.gxx, kvf, T(0.5), one(T))
            nlss.gsigmasigma !== nothing && (y_val .+= T(0.5) .* nlss.gsigmasigma)
        end
        if ord >= 3
            vs = vcat(xs_prev, zeros(T, n_eps))
            kvfvs = kron(vf, vs)
            k3 = kron(vf, kvf)
            inv6 = one(T) / T(6)
            if nx > 0
                xr_new = hx_state * xr_prev
                nlss.hxx !== nothing && mul!(xr_new, nlss.hxx, kvfvs, one(T), one(T))
                nlss.hxxx !== nothing && mul!(xr_new, nlss.hxxx, k3, inv6, one(T))
                nlss.hsigmax !== nothing && mul!(xr_new, nlss.hsigmax, vf, T(0.5), one(T))
                nlss.hsigmasigmasigma !== nothing && (xr_new .+= inv6 .* nlss.hsigmasigmasigma)
            end
            if ny > 0
                nx > 0 && mul!(y_val, gx_state, xr_prev, one(T), one(T))
                nlss.gxx !== nothing && mul!(y_val, nlss.gxx, kvfvs, one(T), one(T))
                nlss.gxxx !== nothing && mul!(y_val, nlss.gxxx, k3, inv6, one(T))
                nlss.gsigmax !== nothing && mul!(y_val, nlss.gsigmax, vf, T(0.5), one(T))
                nlss.gsigmasigmasigma !== nothing && (y_val .+= inv6 .* nlss.gsigmasigmasigma)
            end
        end
    end

    w = zeros(T, n_endog)
    @inbounds for (k, si) in enumerate(nlss.state_indices)
        w[si] = xf_new[k] + xs_new[k] + xr_new[k]
    end
    @inbounds for (k, ci) in enumerate(nlss.control_indices)
        w[ci] = y_val[k]
    end
    return w, xf_new, xs_new, xr_new
end

function _tpf_step_one_proj(pss::ProjectionStateSpace{T},
                            s_prev::AbstractVector{T},
                            eps::AbstractVector{T}) where {T<:AbstractFloat}
    nx = length(pss.state_indices)
    x_prev = T[clamp(s_prev[pss.state_indices[i]], pss.state_bounds[i, 1], pss.state_bounds[i, 2])
               for i in 1:nx]
    w = _proj_eval(pss.coefficients, pss.multi_indices, pss.state_bounds, pss.steady_state, x_prev)
    w .+= pss.impact * eps
    @inbounds for i in 1:nx
        si = pss.state_indices[i]
        w[si] = clamp(w[si], pss.state_bounds[i, 1], pss.state_bounds[i, 2])
    end
    return w
end

"""
    tempered_particle_filter_loglik(ss, data; filter=TemperedParticleFilter(), rng=Random.default_rng(), seed=nothing) -> T
    tempered_particle_filter_loglik(sol, data, observables; measurement_error, filter=TemperedParticleFilter(), rng=Random.default_rng(), seed=nothing) -> T

Compute an unbiased log-likelihood estimate via the Herbst & Schorfheide (2019)
adaptive Tempered Particle Filter for `DSGEStateSpace`, `NonlinearStateSpace`,
`ProjectionStateSpace`, or solved DSGE models (`DSGESolution`, `PerturbationSolution`,
`ProjectionSolution`).

Requires strictly positive-definite measurement error `H`.

# Keyword Arguments
- `filter::TemperedParticleFilter=TemperedParticleFilter()`: particle count, tempering ratio, and RWMH mutation settings.
- `measurement_error=nothing`: observation measurement-error specification for solution dispatches.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for particle resampling and shock mutation.
- `seed::Union{Nothing,Integer}=nothing`: optional integer seed overriding `rng` for deterministic replay.
"""
function tempered_particle_filter_loglik(ss::Union{DSGEStateSpace{T}, NonlinearStateSpace{T}, ProjectionStateSpace{T}},
                                         data::AbstractMatrix;
                                         filter::TemperedParticleFilter=TemperedParticleFilter(),
                                         rng::AbstractRNG=Random.default_rng(),
                                         seed::Union{Nothing,Integer}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    data_m = Matrix{T}(data)
    n_obs, T_obs = size(data_m)
    size(ss.Z, 1) == n_obs || throw(DimensionMismatch(
        "tempered_particle_filter_loglik: data has $n_obs rows, expected $(size(ss.Z, 1))."))
    (!all(iszero, ss.H) && isfinite(ss.log_det_H)) || throw(ArgumentError(
        "tempered_particle_filter_loglik: requires strictly positive-definite measurement error H."))

    N = filter.n_particles
    n_states = size(ss.Z, 2)
    n_shocks = ss isa DSGEStateSpace ? size(ss.impact, 2) :
               (ss isa NonlinearStateSpace ? size(ss.eta, 2) : size(ss.impact, 2))
    nx = ss isa NonlinearStateSpace ? length(ss.state_indices) : 0
    nv = ss isa NonlinearStateSpace ? (nx + n_shocks) : 0
    ord = ss isa NonlinearStateSpace ? ss.order : 1

    ws = if ss isa NonlinearStateSpace
        _allocate_pf_workspace(T, n_states, n_obs, n_shocks, N;
                               nv=nv, nx=nx, order=ord, compressed=true)
    elseif ss isa ProjectionStateSpace
        _allocate_pf_workspace(T, n_states, n_obs, n_shocks, N;
                               proj_nx=length(ss.state_indices),
                               proj_n_basis=size(ss.multi_indices, 1),
                               proj_max_degree=ss.max_degree,
                               proj_n_vars=length(ss.steady_state))
    else
        _allocate_pf_workspace(T, n_states, n_obs, n_shocks, N)
    end

    # Initialize particles from stationary distribution
    if ss isa DSGEStateSpace
        _pf_initialize_stationary!(ws, ss; rng=rng)
    elseif ss isa NonlinearStateSpace
        _pf_initialize_nonlinear!(ws, ss; rng=rng)
    else
        _pf_initialize_projection!(ws, ss; rng=rng)
    end

    sym_coeffs = ss isa NonlinearStateSpace ? _build_sym_nl_coeffs(ss) : nothing

    # Ancestor state snapshots (for shock mutation conditional on s_{t-1}^{(k)})
    s_prev = Matrix{T}(undef, n_states, N)
    xf_prev = ss isa NonlinearStateSpace ? Matrix{T}(undef, nx, N) : zeros(T, 0, 0)
    xs_prev = (ss isa NonlinearStateSpace && ord >= 2) ? Matrix{T}(undef, nx, N) : zeros(T, 0, 0)
    xr_prev = (ss isa NonlinearStateSpace && ord >= 3) ? Matrix{T}(undef, nx, N) : zeros(T, 0, 0)
    s_prev_tmp = similar(s_prev)
    xf_prev_tmp = similar(xf_prev)
    xs_prev_tmp = similar(xs_prev)
    xr_prev_tmp = similar(xr_prev)
    shocks_tmp = similar(ws.shocks)

    q_vec = Vector{T}(undef, N)
    inc_lw = Vector{T}(undef, N)
    log_N = log(T(N))
    log2pi = T(log(2 * T(pi)))
    r_star = T(filter.r_star)
    c_scale = T(filter.c_init)
    target_acc = T(filter.target_acc)
    has_nan = any(isnan, data_m)
    ll = zero(T)

    for t in 1:T_obs
        # Snapshot incoming s_{t-1}
        copyto!(s_prev, ws.particles)
        if ss isa NonlinearStateSpace
            copyto!(xf_prev, ws.particles_fo)
            ord >= 2 && copyto!(xs_prev, ws.particles_so)
            ord >= 3 && copyto!(xr_prev, ws.particles_to)
        end

        # Initial shock draw and batch propagation
        randn!(rng, ws.shocks)
        if ss isa DSGEStateSpace
            _pf_transition_linear!(ws.particles_new, ws.particles, ws.shocks, ss.G1, ss.impact)
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
        elseif ss isa NonlinearStateSpace
            _pf_transition_pruned!(ws, ss; sym_coeffs=sym_coeffs)
        else
            _pf_transition_projection!(ws, ss)
        end

        y_t = @view data_m[:, t]
        # Handle missing observations cleanly
        if has_nan && any(isnan, y_t)
            obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
            k_obs = length(obs_idx)
            k_obs == 0 && continue
            Z_t = ss.Z[obs_idx, :]
            d_t = ss.d[obs_idx]
            H_t = ss.H[obs_idx, obs_idx]
            H_inv_t = Matrix{T}(robust_inv(H_t))
            log_det_H_t = T(logdet(H_t))
            y_obs = T[y_t[i] for i in obs_idx]
        else
            k_obs = n_obs
            Z_t = ss.Z
            d_t = ss.d
            H_inv_t = ss.H_inv
            log_det_H_t = ss.log_det_H
            y_obs = Vector{T}(y_t)
        end

        # Compute quadratic forms q_t^{(k)}
        if k_obs == n_obs
            _tpf_quad_forms!(q_vec, ws.innovations, ws.tmp_obs, ws.particles, y_obs, Z_t, d_t, H_inv_t)
        else
            @inbounds for k in 1:N
                q_vec[k] = _tpf_quad_single(@view(ws.particles[:, k]), y_obs, Z_t, d_t, H_inv_t)
            end
        end

        phi_old = zero(T)
        stage = 0
        while phi_old < one(T)
            stage += 1
            phi_new = stage >= filter.max_stages ? one(T) : _tpf_next_phi(q_vec, phi_old, r_star)
            dphi = phi_new - phi_old

            # Exact telescoping incremental log-weights
            const_inc = if stage == 1
                -T(0.5) * (k_obs * log2pi + log_det_H_t - k_obs * log(phi_new))
            else
                T(0.5) * k_obs * log(phi_new / phi_old)
            end
            @inbounds for k in 1:N
                inc_lw[k] = const_inc - T(0.5) * dphi * q_vec[k]
            end

            lse = _logsumexp(inc_lw)
            isfinite(lse) || return T(-Inf)
            ll += lse - log_N

            # Normalize weights & systematic resample of BOTH current and lagged states + shocks
            _normalize_log_weights!(ws.weights, inc_lw)
            _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)

            _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
            _resample_particles!(s_prev_tmp, s_prev, ws.ancestors)
            s_prev, s_prev_tmp = s_prev_tmp, s_prev
            _resample_particles!(shocks_tmp, ws.shocks, ws.ancestors)
            ws.shocks, shocks_tmp = shocks_tmp, ws.shocks

            if ss isa NonlinearStateSpace
                _pf_resample_pruned!(ws, N, nx, ord)
                _resample_particles!(xf_prev_tmp, xf_prev, ws.ancestors)
                xf_prev, xf_prev_tmp = xf_prev_tmp, xf_prev
                if ord >= 2
                    _resample_particles!(xs_prev_tmp, xs_prev, ws.ancestors)
                    xs_prev, xs_prev_tmp = xs_prev_tmp, xs_prev
                end
                if ord >= 3
                    _resample_particles!(xr_prev_tmp, xr_prev, ws.ancestors)
                    xr_prev, xr_prev_tmp = xr_prev_tmp, xr_prev
                end
            end

            q_new = similar(q_vec)
            @inbounds for k in 1:N
                q_new[k] = q_vec[ws.ancestors[k]]
            end
            copyto!(q_vec, q_new)

            # Shock RWMH mutation when multi-stage tempering is active (or before final stage)
            if phi_new < one(T) || stage > 1
                n_acc = 0
                n_prop = 0
                for _ in 1:filter.n_mh_steps
                    for k in 1:N
                        eps_k = Vector{T}(@view ws.shocks[:, k])
                        eps_star = eps_k .+ c_scale .* randn(rng, T, n_shocks)

                        local s_star::Vector{T}, xf_s, xs_s, xr_s
                        if ss isa DSGEStateSpace
                            s_star = _tpf_step_one(ss, @view(s_prev[:, k]), eps_star)
                        elseif ss isa NonlinearStateSpace
                            xf_p = @view xf_prev[:, k]
                            xs_p = ord >= 2 ? @view(xs_prev[:, k]) : zeros(T, nx)
                            xr_p = ord >= 3 ? @view(xr_prev[:, k]) : zeros(T, nx)
                            s_star, xf_s, xs_s, xr_s = _tpf_step_one_nl(ss, xf_p, xs_p, xr_p, eps_star)
                        else
                            s_star = _tpf_step_one_proj(ss, @view(s_prev[:, k]), eps_star)
                        end

                        q_star = _tpf_quad_single(s_star, y_obs, Z_t, d_t, H_inv_t)
                        log_alpha = (-T(0.5) * dot(eps_star, eps_star) - T(0.5) * phi_new * q_star) -
                                    (-T(0.5) * dot(eps_k, eps_k) - T(0.5) * phi_new * q_vec[k])
                        n_prop += 1
                        if isfinite(log_alpha) && log(rand(rng, T)) < log_alpha
                            n_acc += 1
                            ws.shocks[:, k] .= eps_star
                            ws.particles[:, k] .= s_star
                            q_vec[k] = q_star
                            if ss isa NonlinearStateSpace
                                ws.particles_fo[:, k] .= xf_s
                                ord >= 2 && (ws.particles_so[:, k] .= xs_s)
                                ord >= 3 && (ws.particles_to[:, k] .= xr_s)
                            end
                        end
                    end
                end
                # Adapt shock mutation scale (Herbst & Schorfheide 2019)
                acc_rate = n_prop > 0 ? T(n_acc) / T(n_prop) : zero(T)
                factor = T(0.95) + T(0.10) / (one(T) + exp(-T(16) * (acc_rate - target_acc)))
                c_scale = clamp(c_scale * factor, T(0.02), T(3.0))
            end

            phi_old = phi_new
        end
    end

    return ll
end

function tempered_particle_filter_loglik(sol::Union{DSGESolution{T}, PerturbationSolution{T}, ProjectionSolution{T}},
                                         data::AbstractMatrix,
                                         observables::Vector{Symbol};
                                         measurement_error,
                                         filter::TemperedParticleFilter=TemperedParticleFilter(),
                                         rng::AbstractRNG=Random.default_rng(),
                                         seed::Union{Nothing,Integer}=nothing) where {T<:AbstractFloat}
    data_m = _orient_data(data, length(observables), T)
    me = _resolve_measurement_error(measurement_error, data_m, observables)
    Z, d, H = _build_observation_equation(sol.spec, observables, me)
    d = _effective_obs_offset(d, sol.spec, sol, observables)
    ss = if sol isa PerturbationSolution
        _build_nonlinear_state_space(sol, Z, d, H)
    elseif sol isa ProjectionSolution
        d_proj = Vector{T}(d) .- Z * sol.steady_state
        _build_projection_state_space(sol, Z, d_proj, H)
    else
        _build_state_space(sol, Z, d, H)
    end
    return tempered_particle_filter_loglik(ss, data_m; filter=filter, rng=rng, seed=seed)
end
