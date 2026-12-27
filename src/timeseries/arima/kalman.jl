# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
State-space representation and Kalman filter for ARMA models.

Uses Harvey's (1993) state-space form for exact MLE.
"""


# =============================================================================
# State-Space Matrices (Harvey's Form)
# =============================================================================

"""
    _arma_state_space(c, phi, theta, sigma2, p, q) -> (Z, T, R, Q, H, state_dim)

Build state-space matrices for ARMA(p,q) model using Harvey's representation.

The state-space form is:
- Observation: yₜ = c + Z αₜ
- State: αₜ₊₁ = T αₜ + R ηₜ, ηₜ ~ N(0, Q)

where the state vector αₜ = [aₜ, aₜ₋₁, ..., aₜ₋ᵣ₊₁]' has dimension r = max(p, q+1).

# Arguments
- `c`: Intercept
- `phi`: AR coefficients [φ₁, ..., φₚ]
- `theta`: MA coefficients [θ₁, ..., θq]
- `sigma2`: Innovation variance

# Returns
Tuple (Z, T, R, Q, H, state_dim) of state-space matrices and state dimension.
"""
function _arma_state_space(c::Real, phi::AbstractVector{<:Real}, theta::AbstractVector{<:Real},
                           sigma2::Real, p::Int, q::Int)
    T = float(promote_type(typeof(c), eltype(phi), eltype(theta), typeof(sigma2)))
    r = max(p, q + 1)

    # Observation matrix: Z = [1, θ₁, ..., θ_{r-1}]
    Z = zeros(T, 1, r)
    Z[1, 1] = one(T)
    for j in 1:min(q, r-1)
        Z[1, j+1] = theta[j]
    end

    # Transition matrix: companion form with AR coefficients
    T_mat = zeros(T, r, r)
    for i in 1:min(p, r)
        T_mat[1, i] = phi[i]
    end
    if r > 1
        for i in 2:r
            T_mat[i, i - 1] = one(T)
        end
    end

    # Selection matrix: R = [1, 0, ..., 0]'
    R = zeros(T, r, 1)
    R[1, 1] = one(T)

    # State innovation variance
    Q = fill(T(sigma2), 1, 1)

    # Observation noise (zero for pure ARMA)
    H = zeros(T, 1, 1)

    Z, T_mat, R, Q, H, r
end

# =============================================================================
# Stationarity and Invertibility Checks
# =============================================================================

"""
    _roots_inside_unit_circle(coeffs) -> Bool

Check if all eigenvalues of the companion matrix have modulus < 1.
Used for both stationarity (AR) and invertibility (MA) checks.
"""
function _roots_inside_unit_circle(coeffs::AbstractVector{T}) where {T<:Real}
    isempty(coeffs) && return true
    vals = Float64[Float64(ForwardDiff.value(x)) for x in coeffs]
    all(isfinite, vals) || return false
    n = length(vals)
    n == 1 && return abs(vals[1]) < 1.0
    F = zeros(Float64, n, n)
    F[1, :] = vals
    F[2:n, 1:n-1] = I(n - 1)
    maximum(abs.(eigvals(F))) < 1.0
end

"""Check if AR polynomial is stationary (all roots outside unit circle)."""
_is_stationary(phi::AbstractVector{<:Real}) = _roots_inside_unit_circle(phi)

"""Check if MA polynomial `1 + Σ θ_j L^j` is invertible (all roots outside unit circle)."""
_is_invertible(theta::AbstractVector{<:Real}) = _roots_inside_unit_circle(-theta)

"""Maximum eigenvalue modulus of the companion matrix for polynomial coefficients."""
function _max_companion_modulus(coeffs::AbstractVector{T}) where {T<:AbstractFloat}
    isempty(coeffs) && return zero(T)
    all(isfinite, coeffs) || return T(Inf)
    n = length(coeffs)
    n == 1 && return abs(coeffs[1])
    F = zeros(T, n, n)
    F[1, :] = coeffs
    F[2:n, 1:n-1] = I(n - 1)
    return maximum(abs.(eigvals(F)))
end

"""Emit boundary / unit-root warning when any AR or MA root satisfies |λ| >= 0.999."""
function _check_arima_boundary_roots(fn::AbstractString, phi::AbstractVector{T},
                                      theta::AbstractVector{T};
                                      Phi::AbstractVector{T}=T[],
                                      Theta::AbstractVector{T}=T[]) where {T<:AbstractFloat}
    if !isempty(phi)
        mod_ar = _max_companion_modulus(phi)
        if !isfinite(mod_ar) || mod_ar >= T(0.999)
            @warn "$fn: AR polynomial has a root on or near the unit circle (max |λ| = $(round(mod_ar; digits=4)) >= 0.999); model may be non-stationary."
        end
    end
    if !isempty(Phi)
        mod_sar = _max_companion_modulus(Phi)
        if !isfinite(mod_sar) || mod_sar >= T(0.999)
            @warn "$fn: seasonal AR polynomial has a root on or near the unit circle (max |λ| = $(round(mod_sar; digits=4)) >= 0.999); model may be non-stationary."
        end
    end
    if !isempty(theta)
        mod_ma = _max_companion_modulus(-theta)
        if !isfinite(mod_ma) || mod_ma >= T(0.999)
            @warn "$fn: MA polynomial has a root on or near the unit circle (max |λ| = $(round(mod_ma; digits=4)) >= 0.999); model may be non-invertible."
        end
    end
    if !isempty(Theta)
        mod_sma = _max_companion_modulus(-Theta)
        if !isfinite(mod_sma) || mod_sma >= T(0.999)
            @warn "$fn: seasonal MA polynomial has a root on or near the unit circle (max |λ| = $(round(mod_sma; digits=4)) >= 0.999); model may be non-invertible."
        end
    end
    return nothing
end

# =============================================================================
# Kalman Filter for Log-Likelihood
# =============================================================================

"""
    _kalman_filter_arma(y, c, phi, theta, sigma2) -> (loglik, residuals, fitted)

Compute log-likelihood and residuals for ARMA model via Kalman filter.

Uses the exact likelihood based on prediction error decomposition.
Initializes with unconditional (stationary) distribution when possible,
falls back to diffuse initialization for non-stationary parameters.

# Arguments
- `y`: Observed time series
- `c`: Intercept
- `phi`: AR coefficients
- `theta`: MA coefficients
- `sigma2`: Innovation variance

# Returns
- `loglik`: Log-likelihood value
- `residuals`: One-step-ahead prediction errors
- `fitted`: One-step-ahead predictions
"""
function _kalman_filter_arma(y::Vector{T}, c::T, phi::Vector{T}, theta::Vector{T}, sigma2::T) where {T<:AbstractFloat}
    n = length(y)
    p, q = length(phi), length(theta)

    # Handle edge case: white noise
    if p == 0 && q == 0
        residuals = y .- c
        fitted = fill(c, n)
        ss = sum(abs2, residuals)
        loglik = -T(n/2) * log(T(2π)) - T(n/2) * log(sigma2) - ss / (2 * sigma2)
        return loglik, residuals, fitted
    end

    # Route the recursion through the consolidated Kalman kernel (T147/#246) scalar
    # rank-1 path. The observation intercept is `c` (the ARMA state carries none), and
    # the init is the unconditional (stationary) covariance from `_initialize_state` —
    # identical to the pre-#246 filter, so loglik/residuals/fitted are byte-stable up to
    # Joseph-vs-shorthand roundoff (≈1e-10). Predicted state `a_{t|t-1}` = `store.a_pred`,
    # innovations `v = y - c - Z a_{t|t-1}` = residuals, fitted = one-step predictions.
    ym, Z, T_mat, RQR, H, a0, P0, r = _arma_kernel_setup(y, c, phi, theta, sigma2, p, q, n)
    store = KalmanFilterStore{T}(r, n; innovations=true)
    loglik = _kalman_filter!(store, ym, Z, T_mat, RQR, H; d=T[c], a0=a0, P0=P0, scalar=true)
    residuals = T[store.v[t][1] for t in 1:n]
    fitted = y .- residuals
    return loglik, residuals, fitted
end

"""
    _arma_kernel_setup(y, c, phi, theta, sigma2, p, q, n)
        -> (ym, Z, T_mat, RQR, H, a0, P0, r)

Build the (row-matrix data, state-space, pre-formed state-noise cov, unconditional init)
shared by the ARMA log-likelihood/residual entry points that route through the kernel.
"""
function _arma_kernel_setup(y::AbstractVector{T}, c::Real, phi::AbstractVector{<:Real},
                            theta::AbstractVector{<:Real}, sigma2::Real,
                            p::Int, q::Int, n::Int) where {T<:AbstractFloat}
    R = float(promote_type(T, typeof(c), eltype(phi), eltype(theta), typeof(sigma2)))
    Z, T_mat, R_mat, Q, H, r = _arma_state_space(R(c), Vector{R}(phi), Vector{R}(theta), R(sigma2), p, q)
    RQR = R_mat * Q * R_mat'
    a0, P0 = _initialize_state(T_mat, R_mat, Q, r, R)
    return reshape(y, 1, n), Z, T_mat, RQR, H, a0, P0, r
end

"""
    _arma_dlyap(T_mat, RQR; tol=1e-12, warn_label="") -> Matrix

Discrete Lyapunov solver for ARMA stationary state initialization, supporting both
`AbstractFloat` (via `_dlyap`) and `ForwardDiff.Dual` (via exact implicit differentiation
`_dlyap_generic`, with a Kronecker fallback for nested Duals).
"""
@inline function _arma_dlyap(T_mat::Matrix{T}, RQR::Matrix{T};
                             tol::Real=1e-12, warn_label::AbstractString="") where {T<:AbstractFloat}
    eff_tol = max(T(tol), T(100) * eps(T))
    return Matrix{T}(_dlyap(T_mat, RQR; tol=eff_tol, warn_label=warn_label))
end

function _arma_dlyap(T_mat::Matrix{D}, RQR::Matrix{D};
                     tol::Real=1e-12, warn_label::AbstractString="") where {D<:ForwardDiff.Dual}
    if ForwardDiff.valtype(D) <: AbstractFloat
        return _dlyap_generic(T_mat, RQR)
    end
    r = size(T_mat, 1)
    return reshape((Matrix{D}(I, r * r, r * r) - kron(T_mat, T_mat)) \ vec(RQR), r, r)
end

"""
    _arma_loglik(y, c, phi, theta, sigma2) -> loglik

Log-likelihood-only ARMA(p,q) exact Kalman filter for the MLE hot loop.
Uses the Morf–Sidhu–Kailath / Pearlman (1980) Chandrasekhar recursion in O(n·r)
with pre-allocated length-r vectors and `_arma_dlyap` stationary initialization
(closed-form `σ²·I` for pure MA), supporting both `AbstractFloat` and `ForwardDiff.Dual`
parameters, and falling back to `_kalman_filter!` when non-stationary or containing `NaN`s.
"""
function _arma_loglik(y::AbstractVector{T}, c::Real, phi::AbstractVector{<:Real},
                      theta::AbstractVector{<:Real}, sigma2::Real) where {T<:AbstractFloat}
    R = float(promote_type(T, typeof(c), eltype(phi), eltype(theta), typeof(sigma2)))
    V = _kalman_valtype(R)
    n = length(y)
    p, q = length(phi), length(theta)
    c_R = R(c)
    sigma2_R = R(sigma2)
    if p == 0 && q == 0
        ss = zero(R)
        @inbounds for i in 1:n
            ss += abs2(y[i] - c_R)
        end
        return -V(n / 2) * log(V(2π)) - V(n / 2) * log(sigma2_R) - ss / (2 * sigma2_R)
    end
    sigma2_val = _kalman_val(sigma2_R)
    if !(sigma2_val > zero(V)) || !isfinite(sigma2_val) || any(isnan, y) || !_is_stationary(phi)
        ym, Z, T_mat, RQR, H, a0, P0, _ = _arma_kernel_setup(y, c_R, phi, theta, sigma2_R, p, q, n)
        return _kalman_filter!(nothing, ym, Z, T_mat, RQR, H; d=R[c_R], a0=a0, P0=P0, scalar=true)
    end

    r = max(p, q + 1)
    # Initial stationary covariance P1 = T P1 T' + R Q R'
    # For pure MA (p == 0), T is nilpotent shift so P1 = sigma2 * I_r in closed form.
    P1_ok = true
    m = Vector{R}(undef, r)
    f = zero(R)
    if p == 0
        # P1 = sigma2 * I_r, so P1 * Z' = sigma2 * [1, θ_1, ..., θ_{r-1}]'
        # f_1 = Z * P1 * Z' = sigma2 * (1 + ∑ θ_j^2)
        # m_1 = T * P1 * Z' = sigma2 * [0, 1, θ_1, ..., θ_{r-2}]'
        z2 = one(R)
        @inbounds for j in 1:q
            tj = R(theta[j])
            z2 += tj * tj
        end
        f = sigma2_R * z2
        @inbounds m[1] = zero(R)
        if r >= 2
            @inbounds m[2] = sigma2_R
            @inbounds for j in 3:r
                m[j] = (j - 2 <= q) ? sigma2_R * R(theta[j - 2]) : zero(R)
            end
        end
    else
        T_mat = zeros(R, r, r)
        @inbounds for i in 1:p
            T_mat[1, i] = phi[i]
        end
        if r > 1
            @inbounds for i in 2:r
                T_mat[i, i - 1] = one(R)
            end
        end
        RQR = zeros(R, r, r)
        @inbounds RQR[1, 1] = sigma2_R
        tol_dlyap = max(V(1e-12), V(100) * eps(V))
        tol_lyap_chk = max(V(1e-9), V(1000) * eps(V))
        P1 = _arma_dlyap(T_mat, RQR; tol=tol_dlyap, warn_label="_arma_loglik")
        # Verify Lyapunov fixed point on primal values (required for rank-1 Chandrasekhar P_2 - P_1)
        if R <: AbstractFloat
            resid_lyap = norm(T_mat * P1 * T_mat' + RQR - P1)
            p1_ok_val = isfinite(resid_lyap) && resid_lyap <= R(tol_lyap_chk) * max(norm(P1), one(R))
        else
            T0 = V[_kalman_val(x) for x in T_mat]
            P0_val = V[_kalman_val(x) for x in P1]
            Q0 = V[_kalman_val(x) for x in RQR]
            resid_lyap = norm(T0 * P0_val * T0' + Q0 - P0_val)
            p1_finite = all(x -> isfinite(ForwardDiff.value(x)) && all(isfinite, ForwardDiff.partials(x)), P1)
            p1_ok_val = p1_finite && isfinite(resid_lyap) && resid_lyap <= tol_lyap_chk * max(norm(P0_val), one(V))
        end
        if !p1_ok_val
            P1_ok = false
        else
            # Pz = P1 * Z' where Z = [1, θ_1, ..., θ_q, 0, ...]
            Pz = Vector{R}(undef, r)
            @inbounds for i in 1:r
                s = P1[i, 1]
                for j in 1:q
                    s += P1[i, j + 1] * theta[j]
                end
                Pz[i] = s
            end
            # f_1 = Z * Pz
            f = @inbounds Pz[1]
            @inbounds for j in 1:q
                f += theta[j] * Pz[j + 1]
            end
            # m_1 = T * Pz (companion matvec)
            m1 = zero(R)
            @inbounds for i in 1:p
                m1 += phi[i] * Pz[i]
            end
            @inbounds m[1] = m1
            @inbounds for i in 2:r
                m[i] = Pz[i - 1]
            end
        end
    end

    if !P1_ok || !(_kalman_val(f) > zero(V))
        ym, Z, T_mat, RQR, H, a0, P0, _ = _arma_kernel_setup(y, c_R, phi, theta, sigma2_R, p, q, n)
        return _kalman_filter!(nothing, ym, Z, T_mat, RQR, H; d=R[c_R], a0=a0, P0=P0, scalar=true)
    end

    # Pre-allocated length-r Chandrasekhar vectors: O(n·r), zero inner allocations.
    # Disable steady-state freezing under ForwardDiff.Dual so partials keep propagating
    # even when primal `w` hits zero (e.g., at `phi = 0` or `theta = 0`).
    a = zeros(R, r)
    w = copy(m)
    log2pi = V(log(2π))
    ll = zero(R)
    eps_V = _kalman_eps(R)
    allow_freeze = R <: AbstractFloat
    chand_done = false

    @inbounds for t in 1:n
        # Innovation: v_t = y_t - c - Z * a_t
        za = a[1]
        for j in 1:q
            za += theta[j] * a[j + 1]
        end
        v = y[t] - c_R - za
        inv_f = one(R) / f
        ll += -V(0.5) * (log2pi + log(f) + (v * v) * inv_f)

        # State prediction: a_{t+1} = T * a_t + (v / f) * m_t
        vf = v * inv_f
        a1_new = zero(R)
        for i in 1:p
            a1_new += phi[i] * a[i]
        end
        for j in r:-1:2
            a[j] = a[j - 1] + vf * m[j]
        end
        a[1] = a1_new + vf * m[1]

        # Chandrasekhar update for (f, m, w) using λ_t ≡ f_t
        if !chand_done && t < n
            zw = w[1]
            for j in 1:q
                zw += theta[j] * w[j + 1]
            end
            ratio = zw * inv_f
            f_next = f - ratio * zw
            if !(_kalman_val(f_next) > eps_V)
                # Degenerate cancellation guard: fall back cleanly to exact Joseph Kalman
                ym, Z, T_mat, RQR, H, a0, P0, _ = _arma_kernel_setup(y, c_R, phi, theta, sigma2_R, p, q, n)
                return _kalman_filter!(nothing, ym, Z, T_mat, RQR, H; d=R[c_R], a0=a0, P0=P0, scalar=true)
            end
            # Tw = T * w (companion shift); update m and w in reverse order without scratch vector
            tw1 = zero(R)
            for i in 1:p
                tw1 += phi[i] * w[i]
            end
            if allow_freeze
                max_w = zero(V)
                for j in r:-1:2
                    twj = w[j - 1]
                    mj_old = m[j]
                    m[j] = mj_old - ratio * twj
                    wj_new = twj - ratio * mj_old
                    w[j] = wj_new
                    aw = abs(wj_new)
                    aw > max_w && (max_w = aw)
                end
                m1_old = m[1]
                m[1] = m1_old - ratio * tw1
                w1_new = tw1 - ratio * m1_old
                w[1] = w1_new
                aw1 = abs(w1_new)
                aw1 > max_w && (max_w = aw1)
                f = f_next
                if max_w <= eps_V * sqrt(f)
                    chand_done = true
                end
            else
                for j in r:-1:2
                    twj = w[j - 1]
                    mj_old = m[j]
                    m[j] = mj_old - ratio * twj
                    w[j] = twj - ratio * mj_old
                end
                m1_old = m[1]
                m[1] = m1_old - ratio * tw1
                w[1] = tw1 - ratio * m1_old
                f = f_next
            end
        end
    end
    return ll
end

"""
    _initialize_state(T_mat, R, Q, r, ::Type{T}) -> (a, P)

Initialize Kalman filter state using unconditional distribution.
Falls back to diffuse initialization if system is non-stationary.
"""
function _initialize_state(T_mat::Matrix{T}, R::Matrix{T}, Q::Matrix{T}, r::Int, ::Type{T}) where {T<:Real}
    # Initial state mean
    a = zeros(T, r)

    # Pure MA(q): top row of T_mat is identically zero, so T_mat is nilpotent shift
    # and the stationary Lyapunov solution is Q[1,1] * I_r in closed form.
    # Restrict the numerical-zero shortcut to AbstractFloat so Dual partials w.r.t.
    # phi at phi = 0 still differentiate P = T P T' + R Q R' via _arma_dlyap.
    if T <: AbstractFloat && all(iszero, @view(T_mat[1, :]))
        P = Matrix{T}(Q[1, 1] * I, r, r)
        return a, P
    end

    # Check if stationary (use primal values so Dual matrices work cleanly)
    V = _kalman_valtype(T)
    T_val = T <: AbstractFloat ? T_mat : V[_kalman_val(x) for x in T_mat]
    max_eig = maximum(abs.(eigvals(T_val)))
    if !isfinite(max_eig) || max_eig >= one(V)
        # Diffuse initialization for non-stationary
        P = Matrix{T}(T(1e6) * I(r))
        return a, P
    end

    # Solve discrete Lyapunov equation: P = T P T' + R Q R'
    RQR = R * Q * R'
    P = _arma_dlyap(T_mat, RQR; tol=max(V(1e-12), V(100) * eps(V)), warn_label="_initialize_state")
    P = T(0.5) * (P + P')

    a, P
end

"""
    _solve_lyapunov(T_mat, Q, n; max_iter=1000, tol=1e-10)

Solve discrete Lyapunov equation P = T P T' + Q by iteration.
"""
function _solve_lyapunov(T_mat::Matrix{T}, Q::Matrix{T}, n::Int; max_iter::Int=1000, tol::T=T(1e-10)) where {T<:AbstractFloat}
    # Delegate to shared discrete Lyapunov solver
    P = _solve_discrete_lyapunov(T_mat, Q; max_iter=max_iter, tol=tol)
    return Symmetric(Matrix{T}(P))
end

# =============================================================================
# Negative Log-Likelihood for Optimization
# =============================================================================

"""
    _unpack_arma_params(params, p, q; include_intercept=true, has_log_sigma2=false)

Unpack a parameter vector into (c, phi, theta, sigma2_or_nothing).

When `has_log_sigma2=true`, the last element is treated as log(σ²) and
the returned fourth element is `exp(log_sigma2)`. Otherwise the fourth
element is `nothing`.
"""
function _unpack_arma_params(params::AbstractVector{T}, p::Int, q::Int;
                              include_intercept::Bool=true,
                              has_log_sigma2::Bool=false) where {T}
    idx = 1
    if include_intercept
        c = params[idx]
        idx += 1
    else
        c = zero(T)
    end

    phi = p > 0 ? Vector{T}(params[idx:idx+p-1]) : T[]
    idx += p

    theta = q > 0 ? Vector{T}(params[idx:idx+q-1]) : T[]
    idx += q

    sigma2 = has_log_sigma2 ? exp(params[idx]) : nothing

    (c, phi, theta, sigma2)
end

"""
    _arma_negloglik(params, y, p, q; include_intercept=true) -> T

Compute negative log-likelihood for optimization.

Parameters are packed as [c, φ₁, ..., φₚ, θ₁, ..., θq, log(σ²)].
Uses log(σ²) for unconstrained optimization of variance.

Returns large penalty for non-stationary/non-invertible parameters.
"""
function _arma_negloglik(params::AbstractVector{P}, y::AbstractVector{T}, p::Int, q::Int;
                         include_intercept::Bool=true) where {P<:Real, T<:AbstractFloat}
    R = float(promote_type(P, T))
    c, phi, theta, sigma2 = _unpack_arma_params(params, p, q;
                                                  include_intercept=include_intercept,
                                                  has_log_sigma2=true)

    # Penalty for non-stationarity, non-invertibility, or degenerate variance
    penalty = R(1e10)
    !_is_stationary(phi) && return penalty
    !_is_invertible(theta) && return penalty
    sigma2_val = _kalman_val(sigma2)
    (!isfinite(sigma2_val) || !(sigma2_val > zero(typeof(sigma2_val)))) && return penalty

    # Compute log-likelihood via the consolidated Kalman kernel (loglik-only fast path)
    loglik = _arma_loglik(y, c, phi, theta, sigma2)

    # Handle numerical issues
    (isnan(loglik) || isinf(loglik)) && return penalty

    return R(-loglik)
end

# =============================================================================
# Residuals Computation
# =============================================================================

"""
    _compute_arma_residuals(y, c, phi, theta) -> residuals

Compute conditional ARMA residuals conditioned on pre-sample observations `y₁, …, yₚ`
with pre-sample innovations set to zero (`ε₁ = … = εₚ = 0`):
εₜ = yₜ - c - Σᵢ₌₁ᵖ φᵢ yₜ₋ᵢ - Σⱼ₌₁^q θⱼ εₜ₋ⱼ  for t = p+1, …, n.

Conditioning on `y₁..yₚ` guarantees exact location equivariance under level shifts
`y ↦ y + Δ, c ↦ c + Δ(1 - Σφᵢ)`.
"""
function _compute_arma_residuals(y::AbstractVector{T}, c::P,
                                 phi::AbstractVector{P},
                                 theta::AbstractVector{P}) where {T<:AbstractFloat, P<:Real}
    R = promote_type(T, P)
    n = length(y)
    p, q = length(phi), length(theta)

    residuals = zeros(R, n)
    p >= n && return residuals

    @inbounds for t in (p + 1):n
        # AR component (all p lags are observed since t >= p + 1)
        ar_part = zero(R)
        for i in 1:p
            ar_part += phi[i] * y[t - i]
        end

        # MA component (pre-sample innovations ε₁..εₚ are zero)
        ma_part = zero(R)
        for j in 1:min(q, t - p - 1)
            ma_part += theta[j] * residuals[t - j]
        end

        residuals[t] = y[t] - c - ar_part - ma_part
    end

    residuals
end
