# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Kalman smoother and particle smoother for DSGE models.

Provides:
- `KalmanSmootherResult` — result type storing smoothed/filtered/predicted states, covariances, and shocks
- `smoother` — Durbin-Koopman fixed-interval state and disturbance smoother for linear DSGE models
- `particle_smoother` — FFBSi particle smoother for nonlinear DSGE models

References:
- Durbin, J. & Koopman, S. J. (2012). Time Series Analysis by State Space Methods (2nd ed.).
  Oxford University Press. Ch. 4.
- Rauch, H. E., Tung, F., & Striebel, C. T. (1965). Maximum likelihood estimates of linear
  dynamic systems. AIAA Journal, 3(8), 1445-1450.
- Godsill, S. J., Doucet, A., & West, M. (2004). Monte Carlo smoothing for nonlinear
  time series. Journal of the American Statistical Association, 99(465), 156-168.
- Herbst, E. & Schorfheide, F. (2015). Bayesian Estimation of DSGE Models. Princeton University Press.
"""


# =============================================================================
# Result type
# =============================================================================

"""
    KalmanSmootherResult{T<:AbstractFloat} <: AbstractAnalysisResult

Result of a Kalman smoother (or particle smoother) applied to a DSGE model.

# Fields
- `smoothed_states::Matrix{T}` — smoothed state means (n_states × T_obs)
- `smoothed_covariances::Array{T,3}` — smoothed state covariances (n_states × n_states × T_obs)
- `smoothed_shocks::Matrix{T}` — smoothed structural shocks (n_shocks × T_obs)
- `filtered_states::Matrix{T}` — filtered state means (n_states × T_obs)
- `filtered_covariances::Array{T,3}` — filtered state covariances (n_states × n_states × T_obs)
- `predicted_states::Matrix{T}` — one-step-ahead predicted state means (n_states × T_obs)
- `predicted_covariances::Array{T,3}` — one-step-ahead predicted state covariances (n_states × n_states × T_obs)
- `log_likelihood::T` — log-likelihood from the forward pass (prediction error decomposition)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct KalmanSmootherResult{T<:AbstractFloat} <: AbstractAnalysisResult
    smoothed_states::Matrix{T}
    smoothed_covariances::Array{T,3}
    smoothed_shocks::Matrix{T}
    filtered_states::Matrix{T}
    filtered_covariances::Array{T,3}
    predicted_states::Matrix{T}
    predicted_covariances::Array{T,3}
    log_likelihood::T
    dates::Union{Nothing,Vector{String}}
end

KalmanSmootherResult{T}(
    smoothed_states::Matrix{T}, smoothed_covariances::Array{T,3}, smoothed_shocks::Matrix{T},
    filtered_states::Matrix{T}, filtered_covariances::Array{T,3},
    predicted_states::Matrix{T}, predicted_covariances::Array{T,3},
    log_likelihood::T,
) where {T<:AbstractFloat} = KalmanSmootherResult{T}(
    smoothed_states, smoothed_covariances, smoothed_shocks,
    filtered_states, filtered_covariances,
    predicted_states, predicted_covariances,
    log_likelihood, nothing,
)

KalmanSmootherResult(
    smoothed_states::Matrix{T}, smoothed_covariances::Array{T,3}, smoothed_shocks::Matrix{T},
    filtered_states::Matrix{T}, filtered_covariances::Array{T,3},
    predicted_states::Matrix{T}, predicted_covariances::Array{T,3},
    log_likelihood::T,
) where {T<:AbstractFloat} = KalmanSmootherResult{T}(
    smoothed_states, smoothed_covariances, smoothed_shocks,
    filtered_states, filtered_covariances,
    predicted_states, predicted_covariances,
    log_likelihood, nothing,
)

# =============================================================================
# Smoother — Public API (T_obs × n_obs) & internal RTS kernel (n_obs × T_obs)
# =============================================================================

"""
    smoother(ss::DSGEStateSpace{T}, data::AbstractMatrix) -> KalmanSmootherResult{T}
    smoother(sol::DSGESolution{T}, data::AbstractMatrix, observables::Vector{Symbol};
             measurement_error=nothing) -> KalmanSmootherResult{T}

Rauch-Tung-Striebel (RTS) fixed-interval smoother for linear DSGE state space models.

Runs a forward Kalman filter pass followed by a backward smoothing pass to produce
optimal state estimates conditional on the full sample.

# Arguments
- `ss` — [`DSGEStateSpace`](@ref) with transition/observation matrices (or a [`DSGESolution`](@ref) with `observables`)
- `data` — `T_obs × n_obs` matrix of observables (each row is one time period; deviations from steady state when passing `DSGEStateSpace`, levels when passing `DSGESolution`)
- `observables::Vector{Symbol}` — endogenous variable names observed in `data` (for the `DSGESolution` method)

# Keyword Arguments
- `measurement_error=nothing`: optional measurement-error specification (scalar standard deviation, vector, covariance matrix, or `nothing` for zero measurement error; used by the `DSGESolution` method).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
A [`KalmanSmootherResult`](@ref) containing smoothed states, covariances, shocks,
filtered quantities, predicted quantities, and log-likelihood.
"""
function smoother(ss::DSGEStateSpace{T}, data::AbstractMatrix;
                  dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    n_obs = size(ss.Z, 1)
    size(data, 2) == n_obs || throw(DimensionMismatch(
        "smoother: expected T_obs × n_obs data with $n_obs columns (matching ss.Z), got $(size(data))"))
    data_nt = Matrix{T}(permutedims(data))
    res = _dsge_smoother_core(ss, data_nt)
    return _attach_dates(res, _coerce_model_dates(dates; len=size(data, 1)))
end

function smoother(sol::DSGESolution{T}, data::AbstractMatrix,
                  observables::Vector{Symbol};
                  measurement_error=nothing,
                  dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    spec = sol.spec
    T_obs, n_cols = size(data)
    n_obs = length(observables)
    obs_indices = Int[]
    for obs in observables
        idx = findfirst(==(obs), spec.endog)
        idx === nothing && throw(ArgumentError(
            "smoother: observable :$obs not found in model endogenous variables $(spec.endog)"))
        push!(obs_indices, idx)
    end

    # Extract raw observable levels (n_obs × T_obs); ss.d subtracts steady state /
    # effective constant offset once inside _dsge_smoother_core (#1065).
    data_levels = zeros(T, n_obs, T_obs)
    if n_cols == n_obs
        for i in 1:n_obs
            for t in 1:T_obs
                data_levels[i, t] = T(data[t, i])
            end
        end
    elseif n_cols == spec.n_endog
        for (i, idx) in enumerate(obs_indices)
            for t in 1:T_obs
                data_levels[i, t] = T(data[t, idx])
            end
        end
    else
        throw(DimensionMismatch(
            "smoother: data has $n_cols columns; expected n_obs=$n_obs or n_endog=$(spec.n_endog)"))
    end

    measurement_error = _resolve_measurement_error(measurement_error, data_levels, observables)
    Z, d, H = _build_observation_equation(spec, observables, measurement_error)
    d = _effective_obs_offset(d, spec, sol, observables)
    ss = _build_state_space(sol, Z, d, H)
    res = _dsge_smoother_core(ss, data_levels)
    return _attach_dates(res, _coerce_model_dates(dates; len=T_obs))
end

function _dsge_smoother_core(ss::DSGEStateSpace{T}, data::Matrix{T};
                             kappa::Real=1e6) where {T<:AbstractFloat}
    n_obs, T_obs = size(data)
    n_states = size(ss.G1, 1)
    n_shocks = size(ss.impact, 2)

    # =====================================================================
    # Initialization
    # =====================================================================
    x = zeros(T, n_states)  # initial state mean (deviation from SS = 0)

    # Stationary covariance via Lyapunov equation; eigenvalue-partitioned diffuse
    # initialization for unit roots (exact κ-invariant diffuse log-likelihood; A17).
    RQR = ss.impact * ss.Q * ss.impact'
    is_diffuse = n_states > 0 && maximum(abs, eigvals(ss.G1)) >= one(T) - T(1e-6)
    P = if is_diffuse
        _diffuse_initial_covariance(ss.G1, RQR; kappa=T(kappa), warn=false)
    else
        _dlyap(ss.G1, RQR)
    end

    # =====================================================================
    # Storage arrays for smoother
    # =====================================================================
    x_pred_store = zeros(T, n_states, T_obs)             # predicted states x_{t|t-1}
    P_pred_store = zeros(T, n_states, n_states, T_obs)   # predicted covariances P_{t|t-1}
    x_filt_store = zeros(T, n_states, T_obs)             # filtered states x_{t|t}
    P_filt_store = zeros(T, n_states, n_states, T_obs)   # filtered covariances P_{t|t}

    # Durbin-Koopman disturbance smoother forward storage (zero-padded on missing rows)
    F_inv_v_store = zeros(T, n_obs, T_obs)               # F_t^{-1} v_t (0 at missing obs)
    F_inv_store   = zeros(T, n_obs, n_obs, T_obs)        # F_t^{-1} (0 outside obs_idx)
    K_store       = zeros(T, n_states, n_obs, T_obs)     # K_t = P_{t|t-1} Z_t' F_t^{-1}
    has_obs_t     = fill(false, T_obs)                   # true if >= 1 finite observation at t

    # =====================================================================
    # Pre-allocate workspace (same pattern as _kalman_loglikelihood)
    # =====================================================================
    x_pred = zeros(T, n_states)
    P_pred = zeros(T, n_states, n_states)
    G1P    = zeros(T, n_states, n_states)

    v = zeros(T, n_obs)
    Zx = zeros(T, n_obs)

    F = zeros(T, n_obs, n_obs)
    F_work = zeros(T, n_obs, n_obs)
    ZP = zeros(T, n_obs, n_states)
    PZ = zeros(T, n_states, n_obs)

    K = zeros(T, n_states, n_obs)
    F_inv = zeros(T, n_obs, n_obs)
    F_inv_v = zeros(T, n_obs)

    Kv = zeros(T, n_states)
    KZP = zeros(T, n_states, n_states)

    has_nan = any(isnan, data)

    ll = zero(T)
    log2pi = T(log(2 * T(pi)))

    # =====================================================================
    # Forward pass (Kalman filter) — mirrors _kalman_loglikelihood exactly
    # =====================================================================
    @inbounds for t in 1:T_obs
        # --- Prediction step ---
        mul!(x_pred, ss.G1, x)
        mul!(G1P, ss.G1, P)
        mul!(P_pred, G1P, ss.G1')
        for j in 1:n_states, i in 1:n_states
            P_pred[i, j] += RQR[i, j]
        end
        # Symmetrize P_pred
        for j in 1:n_states, i in 1:j-1
            avg = (P_pred[i, j] + P_pred[j, i]) / 2
            P_pred[i, j] = avg
            P_pred[j, i] = avg
        end

        for i in 1:n_states
            x_pred_store[i, t] = x_pred[i]
        end
        for j in 1:n_states, i in 1:n_states
            P_pred_store[i, j, t] = P_pred[i, j]
        end

        y_t = @view data[:, t]

        if has_nan && any(isnan, y_t)
            obs_mask = .!isnan.(y_t)
            n_obs_t = count(obs_mask)

            if n_obs_t == 0
                copyto!(x, x_pred)
                copyto!(P, P_pred)
                for i in 1:n_states
                    x_filt_store[i, t] = x_pred[i]
                end
                for j in 1:n_states, i in 1:n_states
                    P_filt_store[i, j, t] = P_pred[i, j]
                end
                continue
            end

            has_obs_t[t] = true
            obs_idx = findall(obs_mask)
            Z_t = ss.Z[obs_idx, :]
            d_t = ss.d[obs_idx]
            H_t = ss.H[obs_idx, obs_idx]
            y_obs = y_t[obs_idx]

            v_t = y_obs - Z_t * x_pred - d_t
            F_t = Z_t * P_pred * Z_t' + H_t
            F_t = (F_t + F_t') / 2

            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t += T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t))
            end
            log_det_F = logdet(F_chol)
            F_inv_v_t = F_chol \ v_t
            F_inv_t = F_chol \ Matrix{T}(I, n_obs_t, n_obs_t)

            ll += -T(0.5) * (n_obs_t * log2pi + log_det_F + dot(v_t, F_inv_v_t))

            K_t = P_pred * Z_t' * F_inv_t

            # Store zero-padded DK quantities for partial observations
            for (ii, oi) in enumerate(obs_idx)
                F_inv_v_store[oi, t] = F_inv_v_t[ii]
                for s in 1:n_states
                    K_store[s, oi, t] = K_t[s, ii]
                end
                for (jj, oj) in enumerate(obs_idx)
                    F_inv_store[oi, oj, t] = F_inv_t[ii, jj]
                end
            end

            x .= x_pred .+ K_t * v_t
            P .= P_pred .- K_t * Z_t * P_pred
            P .= (P .+ P') ./ 2

            for i in 1:n_states
                x_filt_store[i, t] = x[i]
            end
            for j in 1:n_states, i in 1:n_states
                P_filt_store[i, j, t] = P[i, j]
            end
        else
            has_obs_t[t] = true

            # Innovation: v = y_t - Z * x_pred - d
            mul!(Zx, ss.Z, x_pred)
            for i in 1:n_obs
                v[i] = y_t[i] - Zx[i] - ss.d[i]
            end

            # Innovation covariance: F = Z * P_pred * Z' + H
            mul!(ZP, ss.Z, P_pred)
            mul!(F, ZP, ss.Z')
            for j in 1:n_obs, i in 1:n_obs
                F[i, j] += ss.H[i, j]
            end
            for j in 1:n_obs, i in 1:j-1
                avg = (F[i, j] + F[j, i]) / 2
                F[i, j] = avg
                F[j, i] = avg
            end

            # In-place Cholesky of F
            copyto!(F_work, F)
            F_chol = cholesky!(Hermitian(F_work); check=false)
            if !issuccess(F_chol)
                for i in 1:n_obs
                    F[i, i] += T(1e-8)
                end
                copyto!(F_work, F)
                F_chol = cholesky!(Hermitian(F_work))
            end
            log_det_F = logdet(F_chol)

            # Triangular solves: F_inv_v = F^{-1} v and F_inv = F^{-1} I (no inv(F_chol) alloc)
            copyto!(F_inv_v, v)
            ldiv!(F_chol, F_inv_v)
            fill!(F_inv, zero(T))
            for i in 1:n_obs
                F_inv[i, i] = one(T)
            end
            ldiv!(F_chol, F_inv)

            ll += -T(0.5) * (n_obs * log2pi + log_det_F + dot(v, F_inv_v))

            # Kalman gain: K = P_pred * Z' * F^{-1}
            mul!(PZ, P_pred, ss.Z')
            mul!(K, PZ, F_inv)

            # Store DK quantities
            for i in 1:n_obs
                F_inv_v_store[i, t] = F_inv_v[i]
            end
            for j in 1:n_obs, i in 1:n_obs
                F_inv_store[i, j, t] = F_inv[i, j]
            end
            for j in 1:n_obs, i in 1:n_states
                K_store[i, j, t] = K[i, j]
            end

            # State update: x = x_pred + K * v
            mul!(Kv, K, v)
            for i in 1:n_states
                x[i] = x_pred[i] + Kv[i]
            end

            # Covariance update: P = P_pred - K * Z * P_pred
            mul!(KZP, K, ZP)
            for j in 1:n_states, i in 1:n_states
                P[i, j] = P_pred[i, j] - KZP[i, j]
            end
            for j in 1:n_states, i in 1:j-1
                avg = (P[i, j] + P[j, i]) / 2
                P[i, j] = avg
                P[j, i] = avg
            end

            for i in 1:n_states
                x_filt_store[i, t] = x[i]
            end
            for j in 1:n_states, i in 1:n_states
                P_filt_store[i, j, t] = P[i, j]
            end
        end
    end

    # =====================================================================
    # Backward pass: Durbin-Koopman (2012, Ch. 4.3-4.5) disturbance smoother
    #   r_{t-1} = Z_t' F_t^{-1} v_t + L_t' r_t,     L_t = G1 (I - K_t Z_t),  r_T = 0
    #   N_{t-1} = Z_t' F_t^{-1} Z_t + L_t' N_t L_t,                          N_T = 0
    #   x_{t|T} = x_{t|t-1} + P_{t|t-1} r_{t-1}
    #   P_{t|T} = P_{t|t-1} - P_{t|t-1} N_{t-1} P_{t|t-1}
    #   ε_{t|T} = Q R' r_{t-1}   (exact MMSE shocks for all t = 1..T, H >= 0, singular P)
    # Zero inversion of P_{t+1|t}, zero pinv(impact), exact x_{0|T} (#1072).
    # =====================================================================
    x_smooth = zeros(T, n_states, T_obs)
    P_smooth = zeros(T, n_states, n_states, T_obs)
    smoothed_shocks = zeros(T, n_shocks, T_obs)

    r = zeros(T, n_states)                     # holds r_t entering step t, updated to r_{t-1}
    r_next = zeros(T, n_states)
    g_vec = zeros(T, n_states)                 # G1' * r_t
    obs_buf = zeros(T, n_obs)                  # F_t^{-1} v_t - K_t' G1' r_t
    Pr_vec = zeros(T, n_states)                # P_{t|t-1} * r_{t-1}

    N_mat = zeros(T, n_states, n_states)       # holds N_t entering step t, updated to N_{t-1}
    N_next = zeros(T, n_states, n_states)
    L_t = zeros(T, n_states, n_states)         # G1 - G1 * K_t * Z
    G1K = zeros(T, n_states, n_obs)            # G1 * K_t
    NL = zeros(T, n_states, n_states)          # N_t * L_t
    FinvZ = zeros(T, n_obs, n_states)          # F_t^{-1} * Z
    PN = zeros(T, n_states, n_states)          # P_{t|t-1} * N_{t-1}
    PNP = zeros(T, n_states, n_states)         # P_{t|t-1} * N_{t-1} * P_{t|t-1}

    QRt = ss.Q * ss.impact'                    # n_shocks × n_states

    @inbounds for t in T_obs:-1:1
        if !has_obs_t[t]
            # All observations missing at t: L_t = G1, no observation innovation term
            mul!(r_next, ss.G1', r)
            copyto!(r, r_next)

            mul!(NL, N_mat, ss.G1)
            mul!(N_next, ss.G1', NL)
            for j in 1:n_states, i in 1:j-1
                avg = (N_next[i, j] + N_next[j, i]) / 2
                N_next[i, j] = avg
                N_next[j, i] = avg
            end
            copyto!(N_mat, N_next)
        else
            K_t = @view K_store[:, :, t]
            Finv_v_t = @view F_inv_v_store[:, t]
            Finv_t = @view F_inv_store[:, :, t]

            # r_{t-1} = G1' r_t + Z' (F_t^{-1} v_t - K_t' G1' r_t)  [O(n_states^2)]
            mul!(g_vec, ss.G1', r)
            mul!(obs_buf, K_t', g_vec)
            for i in 1:n_obs
                obs_buf[i] = Finv_v_t[i] - obs_buf[i]
            end
            mul!(r_next, ss.Z', obs_buf)
            for i in 1:n_states
                r[i] = g_vec[i] + r_next[i]
            end

            # L_t = G1 - (G1 * K_t) * Z
            mul!(G1K, ss.G1, K_t)
            copyto!(L_t, ss.G1)
            mul!(L_t, G1K, ss.Z, -one(T), one(T))

            # N_{t-1} = L_t' N_t L_t + Z' F_t^{-1} Z
            mul!(NL, N_mat, L_t)
            mul!(N_next, L_t', NL)
            mul!(FinvZ, Finv_t, ss.Z)
            mul!(N_next, ss.Z', FinvZ, one(T), one(T))
            for j in 1:n_states, i in 1:j-1
                avg = (N_next[i, j] + N_next[j, i]) / 2
                N_next[i, j] = avg
                N_next[j, i] = avg
            end
            copyto!(N_mat, N_next)
        end

        P_pred_t = @view P_pred_store[:, :, t]

        # Smoothed state: x_{t|T} = x_{t|t-1} + P_{t|t-1} * r_{t-1}
        mul!(Pr_vec, P_pred_t, r)
        for i in 1:n_states
            x_smooth[i, t] = x_pred_store[i, t] + Pr_vec[i]
        end

        # Smoothed covariance: P_{t|T} = P_{t|t-1} - P_{t|t-1} * N_{t-1} * P_{t|t-1}
        mul!(PN, P_pred_t, N_mat)
        mul!(PNP, PN, P_pred_t)
        for j in 1:n_states, i in 1:n_states
            P_smooth[i, j, t] = P_pred_t[i, j] - PNP[i, j]
        end
        for j in 1:n_states, i in 1:j-1
            avg = (P_smooth[i, j, t] + P_smooth[j, i, t]) / 2
            P_smooth[i, j, t] = avg
            P_smooth[j, i, t] = avg
        end

        # Exact MMSE smoothed structural shock: ε_{t|T} = Q * R' * r_{t-1}
        if n_shocks > 0
            mul!(@view(smoothed_shocks[:, t]), QRt, r)
        end
    end

    ll_out = is_diffuse ?
        _kalman_loglikelihood(ss, data; is_stationary=false, kappa=kappa) : ll

    return KalmanSmootherResult{T}(
        x_smooth, P_smooth, smoothed_shocks,
        x_filt_store, P_filt_store,
        x_pred_store, P_pred_store,
        ll_out
    )
end

# =============================================================================
# Helper: single-particle nonlinear (pruned) transition
# =============================================================================

"""
    _nonlinear_transition(nss::NonlinearStateSpace{T}, xf_prev::AbstractVector{T},
                           xs_prev::AbstractVector{T}, xrd_prev::AbstractVector{T},
                           eps_t::AbstractVector{T}) where {T}

Evaluate one step of the pruned nonlinear transition for a single particle.

Returns `(xf_new, xs_new, xrd_new, x_total, y_t)` — the updated first-order state,
second-order correction, third-order correction, total state, and control vector.

Uses the same formulas as `simulate(::PerturbationSolution, ...)` in pruning.jl.
"""
function _nonlinear_transition(nss::NonlinearStateSpace{T},
                                xf_prev::AbstractVector{T},
                                xs_prev::AbstractVector{T},
                                xrd_prev::AbstractVector{T},
                                eps_t::AbstractVector{T}) where {T<:AbstractFloat}
    nx = length(nss.state_indices)
    ny = length(nss.control_indices)
    n_eps = size(nss.eta, 2)
    nv = nx + n_eps

    # Extract first-order blocks
    hx_state = @view nss.hx[:, 1:nx]       # nx x nx
    eta_x = @view nss.hx[:, nx+1:nv]       # nx x n_eps
    gx_state = @view nss.gx[:, 1:nx]       # ny x nx
    eta_y = @view nss.gx[:, nx+1:nv]       # ny x n_eps

    # First-order state and control (evaluated on LAGGED state + current shock, matching _pss_step; S-01 / #949)
    xf_new = hx_state * xf_prev + eta_x * eps_t
    y_t = ny > 0 ? (gx_state * xf_prev + eta_y * eps_t) : zeros(T, 0)

    # Build augmented vector vf = [xf_prev; eps_t]
    vf = zeros(T, nv)
    if nx > 0
        vf[1:nx] = xf_prev
    end
    vf[nx+1:nv] = eps_t

    xs_new = zeros(T, nx)
    xrd_new = zeros(T, nx)

    if nss.order >= 2
        kron_vf = kron(vf, vf)

        # Second-order state correction
        xs_new = hx_state * xs_prev
        if nss.hxx !== nothing && !isempty(kron_vf)
            xs_new += T(0.5) * nss.hxx * kron_vf
        end
        if nss.hsigmasigma !== nothing
            xs_new += T(0.5) * nss.hsigmasigma
        end

        # Second-order control terms on lagged xs_prev and vf = [xf_prev; eps_t]
        if ny > 0
            y_t += gx_state * xs_prev
            if nss.gxx !== nothing && !isempty(kron_vf)
                y_t += T(0.5) * nss.gxx * kron_vf
            end
            if nss.gsigmasigma !== nothing
                y_t += T(0.5) * nss.gsigmasigma
            end
        end

        if nss.order >= 3
            # Build vs = [xs_prev; 0]
            vs = zeros(T, nv)
            if nx > 0
                vs[1:nx] = xs_prev
            end
            kron_vf_vs = kron(vf, vs)
            kron3_vf = kron(vf, kron_vf)

            xrd_new = hx_state * xrd_prev
            if nss.hxx !== nothing && !isempty(kron_vf_vs)
                xrd_new += nss.hxx * kron_vf_vs
            end
            if nss.hxxx !== nothing && !isempty(kron3_vf)
                xrd_new += (one(T) / T(6)) * nss.hxxx * kron3_vf
            end
            if nss.hsigmax !== nothing
                xrd_new += T(0.5) * nss.hsigmax * vf
            end
            if nss.hsigmasigmasigma !== nothing
                xrd_new += (one(T) / T(6)) * nss.hsigmasigmasigma
            end

            # Third-order control terms on lagged (xrd_prev, xs_prev, vf)
            if ny > 0
                y_t += gx_state * xrd_prev
                if nss.gxx !== nothing && !isempty(kron_vf_vs)
                    y_t += nss.gxx * kron_vf_vs
                end
                if nss.gxxx !== nothing && !isempty(kron3_vf)
                    y_t += (one(T) / T(6)) * nss.gxxx * kron3_vf
                end
                if nss.gsigmax !== nothing
                    y_t += T(0.5) * nss.gsigmax * vf
                end
                if nss.gsigmasigmasigma !== nothing
                    y_t += (one(T) / T(6)) * nss.gsigmasigmasigma
                end
            end
        end
    end

    # Total state
    x_total = xf_new + xs_new + xrd_new

    return xf_new, xs_new, xrd_new, x_total, y_t
end

"""
    _nonlinear_transition_full(nss::NonlinearStateSpace{T}, xf_prev, xs_prev, xrd_prev,
                                eps_t) -> full_state_vector

Evaluate one step and return the full endogenous vector (states + controls) assembled
at the correct indices.
"""
function _nonlinear_transition_full(nss::NonlinearStateSpace{T},
                                     xf_prev::AbstractVector{T},
                                     xs_prev::AbstractVector{T},
                                     xrd_prev::AbstractVector{T},
                                     eps_t::AbstractVector{T}) where {T<:AbstractFloat}
    xf_new, xs_new, xrd_new, x_total, y_t = _nonlinear_transition(nss, xf_prev, xs_prev, xrd_prev, eps_t)
    nx = length(nss.state_indices)
    ny = length(nss.control_indices)
    n_endog = nx + ny
    full = zeros(T, n_endog)
    for (k, si) in enumerate(nss.state_indices)
        full[si] = x_total[k]
    end
    for (k, ci) in enumerate(nss.control_indices)
        full[ci] = y_t[k]
    end
    return full, xf_new, xs_new, xrd_new
end

# =============================================================================
# Helper: categorical draw
# =============================================================================

"""
    _categorical_draw(w::AbstractVector{T}, rng::AbstractRNG) where {T}

Draw one index from a categorical distribution with weights `w` (must sum to 1).
Uses a simple linear scan.
"""
function _categorical_draw(w::AbstractVector{T}, rng::AbstractRNG) where {T<:AbstractFloat}
    u = rand(rng, T)
    cumw = zero(T)
    @inbounds for i in eachindex(w)
        cumw += w[i]
        if u <= cumw
            return i
        end
    end
    return length(w)  # fallback for floating-point edge case
end

# =============================================================================
# FFBSi particle smoother
# =============================================================================

"""
    particle_smoother(nss::NonlinearStateSpace{T}, data::AbstractMatrix;
                      n_particles::Int=1000, n_back::Int=100,
                      rng::AbstractRNG=Random.default_rng(),
                      seed::Union{Integer,Nothing}=nothing,
                      threaded::Bool=true) -> KalmanSmootherResult{T}

Forward-filtering backward-simulation (FFBSi) particle smoother for nonlinear DSGE models.

Uses a bootstrap particle filter forward pass followed by Godsill-Doucet-West (2004)
backward simulation to produce smoothed state trajectories for higher-order perturbation
solutions.

# Arguments
- `nss` — [`NonlinearStateSpace`](@ref) from a higher-order perturbation solution
- `data` — `T_obs × n_obs` matrix of observables (each row is one time period, deviations from steady state)
- `n_particles` — number of forward particles (default: 1000)
- `n_back` — number of backward trajectories (default: 100)
- `rng` — random number generator (default: `Random.default_rng()`)
- `seed` — optional integer seed for reproducibility
- `threaded` — parallelize the backward simulation pass across threads with
  per-trajectory RNG streams (default: `true`; bit-identical to `threaded=false`)

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
A [`KalmanSmootherResult`](@ref) with smoothed states and shocks (covariances from particle
approximation).

# References
- Godsill, S. J., Doucet, A., & West, M. (2004). Monte Carlo smoothing for nonlinear
  time series. JASA, 99(465), 156-168.
"""
function particle_smoother(nss::NonlinearStateSpace{T}, data::AbstractMatrix;
                           n_particles::Int=1000, n_back::Int=100,
                           rng::AbstractRNG=Random.default_rng(),
                           seed::Union{Integer,Nothing}=nothing,
                           threaded::Bool=true,
                           dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    n_obs = size(nss.Z, 1)
    size(data, 2) == n_obs || throw(DimensionMismatch(
        "particle_smoother: expected T_obs × n_obs data with $n_obs columns (matching nss.Z), got $(size(data))"))
    data_nt = Matrix{T}(permutedims(data))
    res = _dsge_particle_smoother_core(nss, data_nt; n_particles=n_particles, n_back=n_back,
                                       rng=rng, seed=seed, threaded=threaded)
    return _attach_dates(res, _coerce_model_dates(dates; len=size(data, 1)))
end

function _dsge_particle_smoother_core(nss::NonlinearStateSpace{T}, data::Matrix{T};
                                      n_particles::Int=1000, n_back::Int=100,
                                      rng::AbstractRNG=Random.default_rng(),
                                      seed::Union{Integer,Nothing}=nothing,
                                      threaded::Bool=true) where {T<:AbstractFloat}
    n_particles >= 1 || throw(ArgumentError(
        "particle_smoother: n_particles must be >= 1, got $n_particles."))
    n_back >= 1 || throw(ArgumentError(
        "particle_smoother: n_back must be >= 1, got $n_back."))
    N = n_particles
    N_back = n_back
    rng = _resolve_repro_rng(rng, seed)
    n_obs, T_obs = size(data)
    nx = length(nss.state_indices)
    ny = length(nss.control_indices)
    n_endog = nx + ny
    n_eps = size(nss.eta, 2)
    nv = nx + n_eps

    # Extract first-order blocks for impact matrix
    eta_x = @view nss.hx[:, nx+1:nv]       # nx x n_eps
    eta_y = @view nss.gx[:, nx+1:nv]       # ny x n_eps

    # Build the full impact matrix (n_endog x n_eps)
    impact_full = zeros(T, n_endog, n_eps)
    for (k, si) in enumerate(nss.state_indices)
        impact_full[si, :] = eta_x[k, :]
    end
    for (k, ci) in enumerate(nss.control_indices)
        impact_full[ci, :] = eta_y[k, :]
    end
    impact_pinv = pinv(impact_full)

    # =====================================================================
    # Forward pass — Bootstrap Particle Filter with storage
    # =====================================================================

    # Allocate PF workspace
    ws = _allocate_pf_workspace(T, n_endog, n_obs, n_eps, N;
                                 nv=nv, nx=nx, order=nss.order)

    # Storage for all particles and weights at each time step (for backward pass)
    # Store full endogenous particles and pruned components
    particles_store = zeros(T, n_endog, N, T_obs)
    weights_store = zeros(T, N, T_obs)
    # Also store pruned state components for each particle at each t
    xf_store = zeros(T, nx, N, T_obs)
    xs_store = zeros(T, nx, N, T_obs)
    xrd_store = nss.order >= 3 ? zeros(T, nx, N, T_obs) : nothing

    # Initialize particles at zero (deviation from SS)
    fill!(ws.particles, zero(T))
    fill!(ws.particles_fo, zero(T))
    if ws.particles_so !== nothing
        fill!(ws.particles_so, zero(T))
    end
    if ws.particles_to !== nothing
        fill!(ws.particles_to, zero(T))
    end
    inv_N = one(T) / N
    fill!(ws.weights, inv_N)
    fill!(ws.log_weights, -log(T(N)))

    log_lik = zero(T)
    log_N = log(T(N))

    # Genuine 1-step-ahead predictive moments E[x_t | y_{1:t-1}] & Cov(x_t | y_{1:t-1}) (H4)
    predicted_states = zeros(T, n_endog, T_obs)
    predicted_cov = zeros(T, n_endog, n_endog, T_obs)
    pred_diff = zeros(T, n_endog)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate through pruned nonlinear transition (x_{t|t-1}^{(k)})
        _pf_transition_pruned!(ws, nss)

        # Record genuine 1-step-ahead predictive mean & covariance using pre-update weights w_{t-1}
        for k in 1:N
            wk = ws.weights[k]
            for s in 1:n_endog
                predicted_states[s, t] += wk * ws.particles[s, k]
            end
        end
        for k in 1:N
            wk = ws.weights[k]
            for s in 1:n_endog
                pred_diff[s] = ws.particles[s, k] - predicted_states[s, t]
            end
            for j in 1:n_endog, i in 1:n_endog
                predicted_cov[i, j, t] += wk * pred_diff[i] * pred_diff[j]
            end
        end

        # Compute log weights into scratch buffer so carried non-uniform weights are preserved (#128 / #949)
        y_t = @view data[:, t]
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,
                          ws.particles, y_t, nss.Z, nss.d, nss.H_inv, nss.log_det_H)

        # Accumulate log-likelihood (ratio-form increment, unbiased when adaptive resampling skips)
        log_lik += _pf_increment!(ws)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # Store particles and weights BEFORE resampling
        for k in 1:N
            weights_store[k, t] = ws.weights[k]
            for s in 1:n_endog
                particles_store[s, k, t] = ws.particles[s, k]
            end
            for i in 1:nx
                xf_store[i, k, t] = ws.particles_fo[i, k]
            end
            if ws.particles_so !== nothing
                for i in 1:nx
                    xs_store[i, k, t] = ws.particles_so[i, k]
                end
            end
            if xrd_store !== nothing && ws.particles_to !== nothing
                for i in 1:nx
                    xrd_store[i, k, t] = ws.particles_to[i, k]
                end
            end
        end

        # ESS-based adaptive resampling
        ess = zero(T)
        for k in 1:N
            ess += ws.weights[k] * ws.weights[k]
        end
        ess = one(T) / ess

        if ess < T(0.5) * N
            _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
            _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
            _pf_resample_pruned!(ws, N, nx, nss.order)
            fill!(ws.weights, inv_N)
            fill!(ws.log_weights, -log_N)
        end
    end

    # =====================================================================
    # Backward simulation (Godsill-Doucet-West 2004)
    # =====================================================================

    # For transition density evaluation: first-order hx_state block
    hx_state = nx > 0 ? Matrix{T}(nss.hx[:, 1:nx]) : zeros(T, 0, 0)

    # Pre-compute transition impact pseudo-inverse (for shock extraction from state only)
    # The first-order impact on states: eta_x (nx x n_eps)
    eta_x_mat = Matrix{T}(eta_x)
    eta_x_pinv = pinv(eta_x_mat)

    # Backward trajectories: store full states
    back_states = zeros(T, n_endog, N_back, T_obs)
    back_shocks = zeros(T, n_eps, N_back, T_obs)

    # Pre-generate per-trajectory seeds so threaded=false and threaded=true
    # (and any thread count) produce bit-identical backward trajectories.
    back_seeds = rand(rng, UInt64, N_back)
    zero_eps = zeros(T, n_eps)

    use_threads = _should_thread(threaded) && N_back > 1
    n_workers = use_threads ? min(Threads.nthreads(), N_back) : 1
    use_small_gemv = (nx <= 16 && n_eps <= 16)

    # Per-worker scratch buffers indexed by worker ID w ∈ 1:n_workers (never threadid())
    bw_ws = [zeros(T, N) for _ in 1:n_workers]
    pred_ws = [zeros(T, nx) for _ in 1:n_workers]
    res_bw_ws = [zeros(T, nx) for _ in 1:n_workers]
    imp_sh_ws = [zeros(T, n_eps) for _ in 1:n_workers]
    det_ws = [zeros(T, n_endog) for _ in 1:n_workers]
    x_tp1_ws = [zeros(T, nx) for _ in 1:n_workers]
    res_buf_ws = [zeros(T, n_endog) for _ in 1:n_workers]
    imp_eps_ws = [zeros(T, n_eps) for _ in 1:n_workers]

    function _run_backward_traj!(b::Int, w::Int)
        local_rng = Xoshiro(back_seeds[b])
        bw = bw_ws[w]
        predicted = pred_ws[w]
        residual_bw = res_bw_ws[w]
        implied_shock = imp_sh_ws[w]
        det_full = det_ws[w]
        x_tp1_states = x_tp1_ws[w]
        resid_buf = res_buf_ws[w]
        implied_eps = imp_eps_ws[w]

        # Draw x_T from final weights
        idx_T = _categorical_draw(@view(weights_store[:, T_obs]), local_rng)
        @inbounds for s in 1:n_endog
            back_states[s, b, T_obs] = particles_store[s, idx_T, T_obs]
        end

        # Backward pass: t = T_obs-1 down to 1
        for t in (T_obs - 1):-1:1
            # Extract the state part of x_{t+1}
            @inbounds for (k, si) in enumerate(nss.state_indices)
                x_tp1_states[k] = back_states[si, b, t + 1]
            end

            # Compute backward weights: w_tilde_k = w_t^k * p(x_{t+1} | x_t^k)
            # Transition density approximation: first-order
            # x_{t+1}_states approx = hx_state * xf_t^k + eta_x * eps
            # implied_shock = eta_x_pinv * (x_{t+1}_states - hx_state * xf_t^k)
            # log p = -0.5 * ||implied_shock||^2 (standard normal prior on shocks)
            max_log_bw = T(-Inf)
            if use_small_gemv
                @inbounds for k in 1:N
                    for i in 1:nx
                        acc = zero(T)
                        for j in 1:nx
                            acc += hx_state[i, j] * xf_store[j, k, t]
                        end
                        residual_bw[i] = x_tp1_states[i] - acc
                    end
                    sq_norm = zero(T)
                    for i in 1:n_eps
                        acc = zero(T)
                        for j in 1:nx
                            acc += eta_x_pinv[i, j] * residual_bw[j]
                        end
                        sq_norm += acc * acc
                    end
                    log_trans = -T(0.5) * sq_norm
                    bw_k = log(max(weights_store[k, t], T(1e-300))) + log_trans
                    bw[k] = bw_k
                    if bw_k > max_log_bw
                        max_log_bw = bw_k
                    end
                end
            else
                @inbounds for k in 1:N
                    xf_k_view = @view xf_store[:, k, t]
                    mul!(predicted, hx_state, xf_k_view)
                    for i in 1:nx
                        residual_bw[i] = x_tp1_states[i] - predicted[i]
                    end
                    mul!(implied_shock, eta_x_pinv, residual_bw)
                    log_trans = -T(0.5) * dot(implied_shock, implied_shock)
                    bw_k = log(max(weights_store[k, t], T(1e-300))) + log_trans
                    bw[k] = bw_k
                    if bw_k > max_log_bw
                        max_log_bw = bw_k
                    end
                end
            end

            # Normalize backward weights (in log space then exponentiate)
            bw_sum = zero(T)
            @inbounds for k in 1:N
                bw[k] = exp(bw[k] - max_log_bw)
                bw_sum += bw[k]
            end
            if bw_sum > zero(T)
                inv_bw_sum = one(T) / bw_sum
                @inbounds for k in 1:N
                    bw[k] *= inv_bw_sum
                end
            else
                # Fallback: uniform
                fill!(bw, inv_N)
            end

            # Draw ancestor
            idx = _categorical_draw(bw, local_rng)
            @inbounds for s in 1:n_endog
                back_states[s, b, t] = particles_store[s, idx, t]
            end
        end

        # Extract shocks from backward trajectory
        # eps_t = impact_pinv * (full_state_t - f(full_state_{t-1}, 0))
        # For t=1: x_prev = 0
        prev_xf = zeros(T, nx)
        prev_xs = zeros(T, nx)
        prev_xrd = zeros(T, nx)

        for t in 1:T_obs
            # Get the deterministic prediction (zero shocks) from previous state
            fill!(det_full, zero(T))
            _, _, _, x_total_det, y_det = _nonlinear_transition(nss, prev_xf, prev_xs, prev_xrd, zero_eps)
            @inbounds for (k, si) in enumerate(nss.state_indices)
                det_full[si] = x_total_det[k]
            end
            @inbounds for (k, ci) in enumerate(nss.control_indices)
                det_full[ci] = y_det[k]
            end

            # Implied shock: resid_buf = x_t - det_full, implied_eps = impact_pinv * resid_buf
            @inbounds for i in 1:n_endog
                resid_buf[i] = back_states[i, b, t] - det_full[i]
            end
            mul!(implied_eps, impact_pinv, resid_buf)
            @inbounds for i in 1:n_eps
                back_shocks[i, b, t] = implied_eps[i]
            end

            # Update previous states for next step
            # Recover pruned components from the shock we just extracted
            xf_new, xs_new, xrd_new, _, _ = _nonlinear_transition(nss, prev_xf, prev_xs, prev_xrd, implied_eps)
            prev_xf = xf_new
            prev_xs = xs_new
            prev_xrd = xrd_new
        end
        return nothing
    end

    _with_single_blas_thread() do
        if use_threads
            _parallel_for_worksteal(_run_backward_traj!, N_back; n_workers=n_workers)
        else
            for b in 1:N_back
                _run_backward_traj!(b, 1)
            end
        end
    end

    # =====================================================================
    # Aggregate: posterior mean of smoothed states and shocks
    # =====================================================================
    smoothed_states = zeros(T, n_endog, T_obs)
    smoothed_shocks = zeros(T, n_eps, T_obs)

    for t in 1:T_obs
        for b in 1:N_back
            for s in 1:n_endog
                smoothed_states[s, t] += back_states[s, b, t]
            end
            for j in 1:n_eps
                smoothed_shocks[j, t] += back_shocks[j, b, t]
            end
        end
        smoothed_states[:, t] ./= N_back
        smoothed_shocks[:, t] ./= N_back
    end

    # =====================================================================
    # Compute covariances from particle approximation
    # =====================================================================
    smoothed_cov = zeros(T, n_endog, n_endog, T_obs)
    if N_back > 1
        for t in 1:T_obs
            for b in 1:N_back
                diff = back_states[:, b, t] - smoothed_states[:, t]
                for j in 1:n_endog, i in 1:n_endog
                    smoothed_cov[i, j, t] += diff[i] * diff[j]
                end
            end
            smoothed_cov[:, :, t] ./= (N_back - 1)
        end
    end

    # Use weighted forward filter means as filtered quantities (predicted already computed pre-update)
    filtered_states = zeros(T, n_endog, T_obs)
    filtered_cov = zeros(T, n_endog, n_endog, T_obs)

    for t in 1:T_obs
        for k in 1:N
            w = weights_store[k, t]
            for s in 1:n_endog
                filtered_states[s, t] += w * particles_store[s, k, t]
            end
        end
    end
    # Approximate filtered covariance
    for t in 1:T_obs
        for k in 1:N
            w = weights_store[k, t]
            diff = particles_store[:, k, t] - filtered_states[:, t]
            for j in 1:n_endog, i in 1:n_endog
                filtered_cov[i, j, t] += w * diff[i] * diff[j]
            end
        end
    end

    return KalmanSmootherResult{T}(
        smoothed_states, smoothed_cov, smoothed_shocks,
        filtered_states, filtered_cov,
        predicted_states, predicted_cov,
        log_lik
    )
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::KalmanSmootherResult{T}) where {T}
    n_states, T_obs = size(r.smoothed_states)
    n_shocks = size(r.smoothed_shocks, 1)
    if get(io, :compact, false)
        print(io, "KalmanSmootherResult{$T}(states=$n_states, shocks=$n_shocks, T=$T_obs, loglik=$(_fmt(r.log_likelihood)))")
        return
    end
    spec = Any[
        "States"         n_states;
        "Shocks"         n_shocks;
        "Periods"        T_obs;
        "Log-likelihood" _fmt(r.log_likelihood);
    ]
    _pretty_table(io, spec;
        title="Kalman Smoother Result",
        column_labels=["", ""],
        alignment=[:l, :r])
end
report(r::KalmanSmootherResult) = report(stdout, r)
report(io::IO, r::KalmanSmootherResult) = (show(io, r); nothing)
