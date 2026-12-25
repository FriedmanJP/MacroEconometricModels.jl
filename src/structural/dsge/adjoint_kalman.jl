# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Exact reverse-mode adjoint differentiation for the linear Gaussian Kalman filter
and implicit first-order rational-expectations (RE) DSGE solutions.

Cost is O(1) in parameter dimension `d` (one forward Kalman sweep, one backward
adjoint Kalman sweep, one discrete Lyapunov adjoint solve, one Sylvester adjoint
solve, one steady-state adjoint linear solve, and `O(n_colors)` sparse-colored
reverse-over-forward `TapeKernel` passes).

Provides:
- `_kalman_loglikelihood_adjoint` — exact reverse-mode sensitivities w.r.t.
  `(G1, impact, Z, d, H, Q, data)`
- `_economy_adjoint_gradient` — O(1)-in-d exact log-likelihood and gradient for
  flat first-order RA `Economy` models in `EstimationProblem`
- `_compiled_spec_adjoint_gradient` — O(1)-in-d exact log-likelihood and gradient
  for compiled `_CompiledSpec` models
- `kalman_loglik_gradient` — unified log-likelihood + gradient entry point for
  `PartitionedLikelihood` (exact reverse adjoint with ForwardDiff / FD fallback)
"""

# =============================================================================
# Reverse-mode adjoint of the linear Gaussian Kalman filter
# =============================================================================

"""
    _kalman_loglikelihood_adjoint(G1, impact, Z, d, H, Q, data)
        -> (ll::T, adj::Union{Nothing, NamedTuple})

Compute the linear Gaussian Kalman log-likelihood `ll` together with exact
reverse-mode sensitivities `adj = (G1, impact, Z, d, H, Q, data)` in a single
O(T) forward pass, O(T) backward pass, and one discrete Lyapunov adjoint solve.

Handles both full observations and `NaN` missing entries, and both stationary
Lyapunov initialization and unit-root diffuse initialization. Returns
`(T(-Inf), nothing)` on numerical failure (e.g., singular innovation covariance).
"""
# Exact reverse-mode adjoint for the Koopman–Durbin (2003) diffuse Kalman filter (A17)
function _kalman_loglikelihood_adjoint_diffuse(G1_m::Matrix{T},
                                               R_m::Matrix{T},
                                               Z_m::Matrix{T},
                                               d_v::Vector{T},
                                               H_m::Matrix{T},
                                               Q_m::Matrix{T},
                                               RQR::Matrix{T},
                                               data::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_obs, T_obs = size(data)
    n_states = size(G1_m, 1)
    half_T = T(0.5)
    log2pi = T(log(2 * T(pi)))
    tol_inf = T(1e-10)

    dp = _diffuse_partition_full(G1_m, RQR; tol=T(1e-6))
    x_cur = zeros(T, n_states)
    P_inf_cur = copy(dp.P_inf)
    P_star_cur = copy(dp.P_star)

    # Phase 1: exact Koopman–Durbin diffuse forward pass (t = 1..t_end)
    diff_tapes = Any[]
    ll = zero(T)
    t_end = 0

    for t in 1:T_obs
        maximum(abs, P_inf_cur; init=zero(T)) <= tol_inf && break
        t_end = t

        x_prev = copy(x_cur)
        Pi_prev = copy(P_inf_cur)
        Ps_prev = copy(P_star_cur)

        x_pred = G1_m * x_prev
        Pi_pred = G1_m * Pi_prev * G1_m'
        Ps_pred = G1_m * Ps_prev * G1_m' .+ RQR
        _symmetrize!(Pi_pred)
        _symmetrize!(Ps_pred)

        y_t = @view data[:, t]
        obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
        k = length(obs_idx)

        a = copy(x_pred)
        Pi = copy(Pi_pred)
        Ps = copy(Ps_pred)

        steps = Any[]
        whiten_mode = :none
        L_H = zeros(T, 0, 0)
        U_H = zeros(T, 0, 0)
        eig_H = zeros(T, 0)
        Z_tilde = zeros(T, 0, 0)
        y_tilde = zeros(T, 0)

        if k > 0
            Z_t = Z_m[obs_idx, :]
            y_diff = T[y_t[i] - d_v[i] for i in obs_idx]
            H_t = H_m[obs_idx, obs_idx]

            local h_tilde::Vector{T}
            if _is_diag_matrix(H_t)
                whiten_mode = :diag
                Z_tilde = Z_t
                y_tilde = y_diff
                h_tilde = T[H_t[i, i] for i in 1:k]
            else
                H_sym = Matrix{T}(half_T .* (H_t .+ H_t'))
                C_h = cholesky(Hermitian(H_sym); check=false)
                if issuccess(C_h)
                    whiten_mode = :chol
                    L_H = Matrix{T}(C_h.L)
                    Z_tilde = LowerTriangular(L_H) \ Z_t
                    y_tilde = LowerTriangular(L_H) \ y_diff
                    h_tilde = ones(T, k)
                    for i in 1:k
                        ll -= log(L_H[i, i])
                    end
                else
                    whiten_mode = :eig
                    E_h = eigen(Symmetric(H_sym))
                    U_H = Matrix{T}(E_h.vectors)
                    eig_H = Vector{T}(E_h.values)
                    Z_tilde = U_H' * Z_t
                    y_tilde = U_H' * y_diff
                    h_tilde = T[max(ev, zero(T)) for ev in eig_H]
                end
            end

            pi_scale = maximum(abs, Pi; init=zero(T))
            for i in 1:k
                z_i = Vector{T}(@view Z_tilde[i, :])
                h_i = h_tilde[i]
                a_in = copy(a)
                Pi_in = copy(Pi)
                Ps_in = copy(Ps)
                v_i = y_tilde[i] - dot(z_i, a_in)
                M_inf = Pi_in * z_i
                F_inf = dot(z_i, M_inf)
                M_star = Ps_in * z_i
                F_star = dot(z_i, M_star) + h_i
                tol_F = max(T(1e-12) * max(pi_scale, one(T)) * max(dot(z_i, z_i), one(T)), T(1e-14))

                if F_inf > tol_F
                    K0 = M_inf ./ F_inf
                    a = a_in .+ K0 .* v_i
                    Pi = Pi_in .- K0 * M_inf'
                    _symmetrize!(Pi)
                    Ps = Ps_in .- K0 * M_star' .- M_star * K0' .+ F_star .* (K0 * K0')
                    _symmetrize!(Ps)
                    ll += -half_T * (log2pi + log(F_inf))
                    push!(steps, (is_diff=true, a_in=a_in, Pi_in=Pi_in, Ps_in=Ps_in,
                                  z_i=z_i, v_i=v_i, M_inf=M_inf, F_inf=F_inf,
                                  M_star=M_star, F_star=F_star, K=K0))
                else
                    if F_star <= zero(T)
                        F_star = max(F_star, T(1e-8))
                    end
                    K_r = M_star ./ F_star
                    a = a_in .+ K_r .* v_i
                    Ps = Ps_in .- K_r * M_star'
                    _symmetrize!(Ps)
                    ll += -half_T * (log2pi + log(F_star) + (v_i * v_i) / F_star)
                    push!(steps, (is_diff=false, a_in=a_in, Pi_in=Pi_in, Ps_in=Ps_in,
                                  z_i=z_i, v_i=v_i, M_inf=M_inf, F_inf=F_inf,
                                  M_star=M_star, F_star=F_star, K=K_r))
                end
            end
            rem_inf = maximum(abs, Pi; init=zero(T))
            if rem_inf <= T(1e-10) * max(pi_scale, one(T)) && rem_inf <= T(1e-8)
                fill!(Pi, zero(T))
            end
        end

        push!(diff_tapes, (x_prev=x_prev, Pi_prev=Pi_prev, Ps_prev=Ps_prev,
                           obs_idx=obs_idx, whiten_mode=whiten_mode,
                           L_H=L_H, U_H=U_H, eig_H=eig_H,
                           Z_tilde=Z_tilde, y_tilde=y_tilde, steps=steps))
        x_cur = a
        P_inf_cur = Pi
        P_star_cur = Ps
    end

    # Phase 2: standard forward pass for t = (t_end + 1)..T_obs
    n_rem = T_obs - t_end
    x_filt_hist = Vector{Vector{T}}(undef, n_rem + 1)
    P_filt_hist = Vector{Matrix{T}}(undef, n_rem + 1)
    x_pred_hist = Vector{Vector{T}}(undef, n_rem)
    P_pred_hist = Vector{Matrix{T}}(undef, n_rem)
    v_hist = Vector{Vector{T}}(undef, n_rem)
    F_inv_hist = Vector{Matrix{T}}(undef, n_rem)
    alpha_hist = Vector{Vector{T}}(undef, n_rem)
    K_hist = Vector{Matrix{T}}(undef, n_rem)
    obs_idx_hist = Vector{Union{Nothing,Vector{Int}}}(undef, n_rem)

    P_cur = copy(P_star_cur)
    x_filt_hist[1] = copy(x_cur)
    P_filt_hist[1] = copy(P_cur)
    has_nan = any(isnan, data)
    I_obs = Matrix{T}(I, n_obs, n_obs)

    @inbounds for j in 1:n_rem
        t = t_end + j
        x_pred = G1_m * x_cur
        P_pred = G1_m * P_cur * G1_m' .+ RQR
        _symmetrize!(P_pred)
        x_pred_hist[j] = x_pred
        P_pred_hist[j] = P_pred

        y_t = @view data[:, t]
        if has_nan && any(isnan, y_t)
            obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
            obs_idx_hist[j] = obs_idx
            k_obs = length(obs_idx)
            if k_obs == 0
                v_hist[j] = zeros(T, 0)
                F_inv_hist[j] = zeros(T, 0, 0)
                alpha_hist[j] = zeros(T, 0)
                K_hist[j] = zeros(T, n_states, 0)
                x_cur = copy(x_pred)
                P_cur = copy(P_pred)
                x_filt_hist[j + 1] = copy(x_cur)
                P_filt_hist[j + 1] = copy(P_cur)
                continue
            end
            Z_t = Z_m[obs_idx, :]
            d_t = d_v[obs_idx]
            H_t = H_m[obs_idx, obs_idx]
            y_obs = T[y_t[i] for i in obs_idx]
            v_t = y_obs .- Z_t * x_pred .- d_t
            F_t = Z_t * P_pred * Z_t' .+ H_t
            _symmetrize!(F_t)
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf), nothing
            end
            log_det_F = T(logdet(F_chol))
            F_inv_t = Matrix{T}(F_chol \ Matrix{T}(I, k_obs, k_obs))
            _symmetrize!(F_inv_t)
            alpha_t = F_inv_t * v_t
            ll += -half_T * (k_obs * log2pi + log_det_F + dot(v_t, alpha_t))
            K_t = (P_pred * Z_t') * F_inv_t
            x_cur = x_pred .+ K_t * v_t
            P_cur = P_pred .- K_t * (Z_t * P_pred)
            _symmetrize!(P_cur)
            v_hist[j] = v_t; F_inv_hist[j] = F_inv_t; alpha_hist[j] = alpha_t; K_hist[j] = K_t
        else
            obs_idx_hist[j] = nothing
            v_t = Vector{T}(y_t) .- Z_m * x_pred .- d_v
            F_t = Z_m * P_pred * Z_m' .+ H_m
            _symmetrize!(F_t)
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf), nothing
            end
            log_det_F = T(logdet(F_chol))
            F_inv_t = Matrix{T}(F_chol \ I_obs)
            _symmetrize!(F_inv_t)
            alpha_t = F_inv_t * v_t
            ll += -half_T * (n_obs * log2pi + log_det_F + dot(v_t, alpha_t))
            K_t = (P_pred * Z_m') * F_inv_t
            x_cur = x_pred .+ K_t * v_t
            P_cur = P_pred .- K_t * (Z_m * P_pred)
            _symmetrize!(P_cur)
            v_hist[j] = v_t; F_inv_hist[j] = F_inv_t; alpha_hist[j] = alpha_t; K_hist[j] = K_t
        end
        x_filt_hist[j + 1] = copy(x_cur)
        P_filt_hist[j + 1] = copy(P_cur)
    end

    isfinite(ll) || return T(-Inf), nothing

    # Backward adjoint pass
    x_bar = zeros(T, n_states)
    P_star_bar = zeros(T, n_states, n_states)
    P_inf_bar = zeros(T, n_states, n_states)

    G1_bar = zeros(T, n_states, n_states)
    SigmaR_bar = zeros(T, n_states, n_states)
    Z_bar = zeros(T, n_obs, n_states)
    d_bar = zeros(T, n_obs)
    H_bar = zeros(T, n_obs, n_obs)
    data_bar = zeros(T, n_obs, T_obs)

    # Phase 2 reverse (t = T_obs down to t_end + 1)
    @inbounds for j in n_rem:-1:1
        t = t_end + j
        x_pred = x_pred_hist[j]
        P_pred = P_pred_hist[j]
        oidx = obs_idx_hist[j]

        local x_pred_bar::Vector{T}, P_pred_bar::Matrix{T}
        if oidx !== nothing && isempty(oidx)
            x_pred_bar = copy(x_bar)
            P_pred_bar = copy(P_star_bar)
        else
            Z_t = oidx === nothing ? Z_m : Z_m[oidx, :]
            v_t = v_hist[j]
            F_inv_t = F_inv_hist[j]
            alpha_t = alpha_hist[j]
            K_t = K_hist[j]

            K_bar = x_bar * v_t' .- (P_star_bar * P_pred) * Z_t'
            v_bar = K_t' * x_bar .- alpha_t
            KF_bar = (K_t' * K_bar) * F_inv_t
            F_bar = half_T .* (alpha_t * alpha_t' .- F_inv_t .- KF_bar .- KF_bar')
            _symmetrize!(F_bar)
            x_pred_bar = x_bar .- Z_t' * v_bar
            M_P = (K_bar * F_inv_t .- P_star_bar * K_t) * Z_t
            P_pred_bar = P_star_bar .+ half_T .* (M_P .+ M_P') .+ Z_t' * F_bar * Z_t
            _symmetrize!(P_pred_bar)
            Z_t_bar = ((-K_t' * P_star_bar) .+ F_inv_t * K_bar' .+ T(2) .* (F_bar * Z_t)) * P_pred .-
                      v_bar * x_pred'

            if oidx === nothing
                Z_bar .+= Z_t_bar
                d_bar .-= v_bar
                H_bar .+= F_bar
                data_bar[:, t] .= v_bar
            else
                for (a_i, ia) in enumerate(oidx)
                    d_bar[ia] -= v_bar[a_i]
                    data_bar[ia, t] = v_bar[a_i]
                    for col in 1:n_states
                        Z_bar[ia, col] += Z_t_bar[a_i, col]
                    end
                    for (b_i, ib) in enumerate(oidx)
                        H_bar[ia, ib] += F_bar[a_i, b_i]
                    end
                end
            end
        end

        x_prev = x_filt_hist[j]
        P_prev = P_filt_hist[j]
        G1_bar .+= x_pred_bar * x_prev' .+ T(2) .* (P_pred_bar * (G1_m * P_prev))
        SigmaR_bar .+= P_pred_bar
        x_bar = G1_m' * x_pred_bar
        P_star_bar = G1_m' * P_pred_bar * G1_m
        _symmetrize!(P_star_bar)
    end

    # Phase 1 reverse (t = t_end down to 1)
    @inbounds for t in t_end:-1:1
        tp = diff_tapes[t]
        obs_idx = tp.obs_idx
        k = length(obs_idx)
        if k > 0
            Z_tilde_bar = zeros(T, k, n_states)
            y_tilde_bar = zeros(T, k)
            h_tilde_bar = zeros(T, k)

            for i in k:-1:1
                st = tp.steps[i]
                z_i = st.z_i
                a_in = st.a_in
                Pi_in = st.Pi_in
                Ps_in = st.Ps_in
                v_i = st.v_i
                M_star = st.M_star
                F_star = st.F_star
                if st.is_diff
                    K0 = st.K
                    M_inf = st.M_inf
                    F_inf = st.F_inf
                    v_bar = dot(K0, x_bar)
                    Ps_K0 = P_star_bar * K0
                    K0_bar = x_bar .* v_i .- P_inf_bar * M_inf .-
                             T(2) .* (P_star_bar * M_star) .+ (T(2) * F_star) .* Ps_K0
                    F_star_bar = dot(K0, Ps_K0)
                    M_star_bar = -T(2) .* Ps_K0 .+ F_star_bar .* z_i
                    F_inf_bar = -half_T / F_inf - dot(K0_bar, K0) / F_inf
                    M_inf_bar = -(P_inf_bar * K0) .+ K0_bar ./ F_inf .+ F_inf_bar .* z_i
                    y_tilde_bar[i] = v_bar
                    h_tilde_bar[i] = F_star_bar
                    z_bar = (-v_bar) .* a_in .+ F_star_bar .* M_star .+ Ps_in * M_star_bar .+
                            F_inf_bar .* M_inf .+ Pi_in * M_inf_bar
                    for col in 1:n_states
                        Z_tilde_bar[i, col] = z_bar[col]
                    end
                    x_bar = x_bar .- v_bar .* z_i
                    P_star_bar = P_star_bar .+ half_T .* (M_star_bar * z_i' .+ z_i * M_star_bar')
                    _symmetrize!(P_star_bar)
                    P_inf_bar = P_inf_bar .+ half_T .* (M_inf_bar * z_i' .+ z_i * M_inf_bar')
                    _symmetrize!(P_inf_bar)
                else
                    K_r = st.K
                    v_bar = dot(K_r, x_bar) - v_i / F_star
                    K_bar = x_bar .* v_i .- P_star_bar * M_star
                    F_star_bar = -half_T / F_star + half_T * (v_i / F_star)^2 - dot(K_bar, K_r) / F_star
                    M_star_bar = -(P_star_bar * K_r) .+ K_bar ./ F_star .+ F_star_bar .* z_i
                    y_tilde_bar[i] = v_bar
                    h_tilde_bar[i] = F_star_bar
                    z_bar = (-v_bar) .* a_in .+ F_star_bar .* M_star .+ Ps_in * M_star_bar
                    for col in 1:n_states
                        Z_tilde_bar[i, col] = z_bar[col]
                    end
                    x_bar = x_bar .- v_bar .* z_i
                    P_star_bar = P_star_bar .+ half_T .* (M_star_bar * z_i' .+ z_i * M_star_bar')
                    _symmetrize!(P_star_bar)
                end
            end

            # Pullback through whitening of H_t
            local Z_t_bar::Matrix{T}, y_diff_bar::Vector{T}, H_t_bar::Matrix{T}
            if tp.whiten_mode === :diag
                Z_t_bar = Z_tilde_bar
                y_diff_bar = y_tilde_bar
                H_t_bar = Matrix{T}(Diagonal(h_tilde_bar))
            elseif tp.whiten_mode === :chol
                L_H = tp.L_H
                Z_t_bar = LowerTriangular(L_H)' \ Z_tilde_bar
                y_diff_bar = LowerTriangular(L_H)' \ y_tilde_bar
                L_bar = -(Z_t_bar * tp.Z_tilde' .+ y_diff_bar * tp.y_tilde')
                for i in 1:k
                    L_bar[i, i] -= one(T) / L_H[i, i]
                end
                # Exact lower-Cholesky pullback: H_bar = sym(L^{-T} Φ(L' L_bar) L^{-1})
                Phi = tril(L_H' * L_bar)
                for i in 1:k
                    Phi[i, i] *= half_T
                end
                G_raw = (LowerTriangular(L_H)' \ Phi) / LowerTriangular(L_H)
                H_t_bar = half_T .* (G_raw .+ G_raw')
            else # :eig (singular PSD non-diagonal H_t)
                U_H = tp.U_H
                ev = tp.eig_H
                Z_t_bar = U_H * Z_tilde_bar
                y_diff_bar = U_H * y_tilde_bar
                U_bar = (Z_m[obs_idx, :] * Z_tilde_bar') .+
                        (T[data[ia, t] - d_v[ia] for ia in obs_idx] * y_tilde_bar')
                UtUbar = U_H' * U_bar
                F_eig = zeros(T, k, k)
                for b_i in 1:k, a_i in 1:k
                    if a_i != b_i
                        denom = ev[b_i] - ev[a_i]
                        if abs(denom) > T(1e-12)
                            F_eig[a_i, b_i] = UtUbar[a_i, b_i] / denom
                        end
                    end
                end
                lam_bar = T[ev[i] > zero(T) ? h_tilde_bar[i] : zero(T) for i in 1:k]
                H_t_bar = U_H * (Diagonal(lam_bar) .+ F_eig) * U_H'
                _symmetrize!(H_t_bar)
            end

            for (a_i, ia) in enumerate(obs_idx)
                d_bar[ia] -= y_diff_bar[a_i]
                data_bar[ia, t] = y_diff_bar[a_i]
                for col in 1:n_states
                    Z_bar[ia, col] += Z_t_bar[a_i, col]
                end
                for (b_i, ib) in enumerate(obs_idx)
                    H_bar[ia, ib] += H_t_bar[a_i, b_i]
                end
            end
        end

        # Reverse prediction step at diffuse period t
        G1_bar .+= x_bar * tp.x_prev' .+
                   T(2) .* (P_star_bar * (G1_m * tp.Ps_prev)) .+
                   T(2) .* (P_inf_bar * (G1_m * tp.Pi_prev))
        SigmaR_bar .+= P_star_bar
        x_bar = G1_m' * x_bar
        P_star_bar = G1_m' * P_star_bar * G1_m
        _symmetrize!(P_star_bar)
        P_inf_bar = G1_m' * P_inf_bar * G1_m
        _symmetrize!(P_inf_bar)
    end

    # Reverse Schur-partitioned diffuse initialization at t = 0
    if dp.d > 0 && dp.d < n_states
        U1, U2 = dp.U1, dp.U2
        S11, S12, S22, P22 = dp.S11, dp.S12, dp.S22, dp.P22
        m = n_states - dp.d
        P22_bar = U2' * P_star_bar * U2
        _symmetrize!(P22_bar)
        Lambda22 = _dlyap(Matrix{T}(S22'), P22_bar)
        _symmetrize!(Lambda22)
        SigmaR_bar .+= U2 * Lambda22 * U2'
        G1_bar .+= T(2) .* (U2 * (Lambda22 * (S22 * P22)) * U2')

        # Exact invariant-subspace Sylvester pullback: S22' Y - Y S11' = -R_X
        R_X = T(2) .* (U2' * P_inf_bar * U1 .- P22 * (U2' * P_star_bar * U1) .-
                       Lambda22 * (U2' * RQR * U1) .- Lambda22 * (S22 * (P22 * S12')))
        if !all(iszero, R_X)
            K_syl = kron(Matrix{T}(I, dp.d, dp.d), Matrix{T}(S22')) -
                    kron(S11, Matrix{T}(I, m, m))
            K_lu = lu(K_syl; check=false)
            if issuccess(K_lu)
                Y_syl = reshape(K_lu \ (-vec(R_X)), m, dp.d)
                G1_bar .+= U2 * Y_syl * U1'
            end
        end
    end

    _symmetrize!(SigmaR_bar)
    impact_bar = T(2) .* (SigmaR_bar * (R_m * Q_m))
    Q_bar = R_m' * SigmaR_bar * R_m
    _symmetrize!(Q_bar)
    _symmetrize!(H_bar)
    return ll, (G1=G1_bar, impact=impact_bar, Z=Z_bar, d=d_bar, H=H_bar, Q=Q_bar, data=data_bar)
end

function _kalman_loglikelihood_adjoint(G1::AbstractMatrix{T},
                                       impact::AbstractMatrix{T},
                                       Z::AbstractMatrix{T},
                                       d::AbstractVector{T},
                                       H::AbstractMatrix{T},
                                       Q::AbstractMatrix{T},
                                       data::AbstractMatrix{T};
                                       kappa::Real=1e6) where {T<:AbstractFloat}
    n_obs, T_obs = size(data)
    n_states = size(G1, 1)
    n_shocks = size(impact, 2)

    size(G1, 2) == n_states || throw(DimensionMismatch("G1 must be square, got $(size(G1))"))
    size(impact, 1) == n_states || throw(DimensionMismatch("impact rows $(size(impact, 1)) != $n_states"))
    size(Z) == (n_obs, n_states) || throw(DimensionMismatch("Z size $(size(Z)) != ($n_obs, $n_states)"))
    length(d) == n_obs || throw(DimensionMismatch("d length $(length(d)) != $n_obs"))
    size(H) == (n_obs, n_obs) || throw(DimensionMismatch("H size $(size(H)) != ($n_obs, $n_obs)"))
    size(Q) == (n_shocks, n_shocks) || throw(DimensionMismatch("Q size $(size(Q)) != ($n_shocks, $n_shocks)"))

    G1_m = Matrix{T}(G1)
    R_m = Matrix{T}(impact)
    Z_m = Matrix{T}(Z)
    d_v = Vector{T}(d)
    H_m = Matrix{T}(H)
    Q_m = Matrix{T}(Q)

    RQR = R_m * Q_m * R_m'
    RQR = T(0.5) .* (RQR .+ RQR')

    is_diffuse = n_states > 0 && maximum(abs, eigvals(G1_m)) >= one(T) - T(1e-6)
    if is_diffuse
        return _kalman_loglikelihood_adjoint_diffuse(G1_m, R_m, Z_m, d_v, H_m, Q_m, RQR, data)
    end
    P0 = n_states == 0 ? zeros(T, 0, 0) : _dlyap(G1_m, RQR)
    P0 = T(0.5) .* (P0 .+ P0')

    # Forward pass storage
    x_filt_hist = Vector{Vector{T}}(undef, T_obs + 1)
    P_filt_hist = Vector{Matrix{T}}(undef, T_obs + 1)
    x_pred_hist = Vector{Vector{T}}(undef, T_obs)
    P_pred_hist = Vector{Matrix{T}}(undef, T_obs)
    v_hist = Vector{Vector{T}}(undef, T_obs)
    F_inv_hist = Vector{Matrix{T}}(undef, T_obs)
    alpha_hist = Vector{Vector{T}}(undef, T_obs)
    K_hist = Vector{Matrix{T}}(undef, T_obs)
    obs_idx_hist = Vector{Union{Nothing,Vector{Int}}}(undef, T_obs)

    x_cur = zeros(T, n_states)
    P_cur = copy(P0)
    x_filt_hist[1] = copy(x_cur)
    P_filt_hist[1] = copy(P_cur)

    has_nan = any(isnan, data)
    ll = zero(T)
    log2pi = T(log(2 * T(pi)))
    I_obs = Matrix{T}(I, n_obs, n_obs)

    @inbounds for t in 1:T_obs
        x_pred = G1_m * x_cur
        P_pred = G1_m * P_cur * G1_m' .+ RQR
        P_pred = T(0.5) .* (P_pred .+ P_pred')

        x_pred_hist[t] = x_pred
        P_pred_hist[t] = P_pred

        y_t = @view data[:, t]
        if has_nan && any(isnan, y_t)
            obs_idx = findall(i -> !isnan(y_t[i]), 1:n_obs)
            obs_idx_hist[t] = obs_idx
            k_obs = length(obs_idx)
            if k_obs == 0
                v_hist[t] = zeros(T, 0)
                F_inv_hist[t] = zeros(T, 0, 0)
                alpha_hist[t] = zeros(T, 0)
                K_hist[t] = zeros(T, n_states, 0)
                x_cur = copy(x_pred)
                P_cur = copy(P_pred)
                x_filt_hist[t + 1] = copy(x_cur)
                P_filt_hist[t + 1] = copy(P_cur)
                continue
            end
            Z_t = Z_m[obs_idx, :]
            d_t = d_v[obs_idx]
            H_t = H_m[obs_idx, obs_idx]
            y_obs = T[y_t[i] for i in obs_idx]

            v_t = y_obs .- Z_t * x_pred .- d_t
            F_t = Z_t * P_pred * Z_t' .+ H_t
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf), nothing
            end
            log_det_F = T(logdet(F_chol))
            F_inv_t = Matrix{T}(F_chol \ Matrix{T}(I, k_obs, k_obs))
            F_inv_t = T(0.5) .* (F_inv_t .+ F_inv_t')
            alpha_t = F_inv_t * v_t
            ll += -T(0.5) * (k_obs * log2pi + log_det_F + dot(v_t, alpha_t))

            K_t = (P_pred * Z_t') * F_inv_t
            x_cur = x_pred .+ K_t * v_t
            P_cur = P_pred .- K_t * (Z_t * P_pred)
            P_cur = T(0.5) .* (P_cur .+ P_cur')

            v_hist[t] = v_t
            F_inv_hist[t] = F_inv_t
            alpha_hist[t] = alpha_t
            K_hist[t] = K_t
        else
            obs_idx_hist[t] = nothing
            v_t = Vector{T}(y_t) .- Z_m * x_pred .- d_v
            F_t = Z_m * P_pred * Z_m' .+ H_m
            F_t = T(0.5) .* (F_t .+ F_t')
            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t = F_t + T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t); check=false)
                issuccess(F_chol) || return T(-Inf), nothing
            end
            log_det_F = T(logdet(F_chol))
            F_inv_t = Matrix{T}(F_chol \ I_obs)
            F_inv_t = T(0.5) .* (F_inv_t .+ F_inv_t')
            alpha_t = F_inv_t * v_t
            ll += -T(0.5) * (n_obs * log2pi + log_det_F + dot(v_t, alpha_t))

            K_t = (P_pred * Z_m') * F_inv_t
            x_cur = x_pred .+ K_t * v_t
            P_cur = P_pred .- K_t * (Z_m * P_pred)
            P_cur = T(0.5) .* (P_cur .+ P_cur')

            v_hist[t] = v_t
            F_inv_hist[t] = F_inv_t
            alpha_hist[t] = alpha_t
            K_hist[t] = K_t
        end

        x_filt_hist[t + 1] = copy(x_cur)
        P_filt_hist[t + 1] = copy(P_cur)
    end

    isfinite(ll) || return T(-Inf), nothing

    # Backward adjoint sweep: t = T_obs down to 1
    x_bar = zeros(T, n_states)
    P_bar = zeros(T, n_states, n_states)

    G1_bar = zeros(T, n_states, n_states)
    SigmaR_bar = zeros(T, n_states, n_states)
    Z_bar = zeros(T, n_obs, n_states)
    d_bar = zeros(T, n_obs)
    H_bar = zeros(T, n_obs, n_obs)
    data_bar = zeros(T, n_obs, T_obs)

    @inbounds for t in T_obs:-1:1
        x_pred = x_pred_hist[t]
        P_pred = P_pred_hist[t]
        oidx = obs_idx_hist[t]

        local x_pred_bar::Vector{T}, P_pred_bar::Matrix{T}
        if oidx !== nothing && isempty(oidx)
            x_pred_bar = copy(x_bar)
            P_pred_bar = copy(P_bar)
        else
            Z_t = oidx === nothing ? Z_m : Z_m[oidx, :]
            v_t = v_hist[t]
            F_inv_t = F_inv_hist[t]
            alpha_t = alpha_hist[t]
            K_t = K_hist[t]

            # Reverse state & covariance updates:
            #   x_t = x_pred + K v,  P_t = P_pred - K Z_t P_pred,  K = P_pred Z_t' F^{-1}
            K_bar = x_bar * v_t' .- (P_bar * P_pred) * Z_t'
            v_bar = K_t' * x_bar .- alpha_t

            KF_bar = (K_t' * K_bar) * F_inv_t
            F_bar = T(0.5) .* (alpha_t * alpha_t' .- F_inv_t .- KF_bar .- KF_bar')
            F_bar = T(0.5) .* (F_bar .+ F_bar')

            x_pred_bar = x_bar .- Z_t' * v_bar

            M_P = (K_bar * F_inv_t .- P_bar * K_t) * Z_t
            P_pred_bar = P_bar .+ T(0.5) .* (M_P .+ M_P') .+ Z_t' * F_bar * Z_t
            P_pred_bar = T(0.5) .* (P_pred_bar .+ P_pred_bar')

            Z_t_bar = ((-K_t' * P_bar) .+ F_inv_t * K_bar' .+ T(2) .* (F_bar * Z_t)) * P_pred .-
                      v_bar * x_pred'

            if oidx === nothing
                Z_bar .+= Z_t_bar
                d_bar .-= v_bar
                H_bar .+= F_bar
                data_bar[:, t] .= v_bar
            else
                for (a, ia) in enumerate(oidx)
                    d_bar[ia] -= v_bar[a]
                    data_bar[ia, t] = v_bar[a]
                    for j in 1:n_states
                        Z_bar[ia, j] += Z_t_bar[a, j]
                    end
                    for (b, ib) in enumerate(oidx)
                        H_bar[ia, ib] += F_bar[a, b]
                    end
                end
            end
        end

        # Reverse prediction step:
        #   x_pred = G1 * x_prev,  P_pred = G1 * P_prev * G1' + RQR
        x_prev = x_filt_hist[t]
        P_prev = P_filt_hist[t]
        G1_bar .+= x_pred_bar * x_prev' .+ T(2) .* (P_pred_bar * (G1_m * P_prev))
        SigmaR_bar .+= P_pred_bar

        x_bar = G1_m' * x_pred_bar
        P_bar = G1_m' * P_pred_bar * G1_m
        P_bar = T(0.5) .* (P_bar .+ P_bar')
    end

    # Reverse stationary Lyapunov initialization: P0 = G1 * P0 * G1' + RQR
    if !is_diffuse && n_states > 0
        Lambda = _dlyap(Matrix{T}(G1_m'), P_bar)
        Lambda = T(0.5) .* (Lambda .+ Lambda')
        SigmaR_bar .+= Lambda
        G1_bar .+= T(2) .* (Lambda * (G1_m * P0))
    end

    # Reverse SigmaR = R * Q * R'
    SigmaR_bar = T(0.5) .* (SigmaR_bar .+ SigmaR_bar')
    impact_bar = T(2) .* (SigmaR_bar * (R_m * Q_m))
    Q_bar = R_m' * SigmaR_bar * R_m
    Q_bar = T(0.5) .* (Q_bar .+ Q_bar')
    H_bar = T(0.5) .* (H_bar .+ H_bar')

    return ll, (G1=G1_bar, impact=impact_bar, Z=Z_bar, d=d_bar, H=H_bar, Q=Q_bar, data=data_bar)
end

function _kalman_loglikelihood_adjoint(ss::DSGEStateSpace{T},
                                       data::AbstractMatrix{T};
                                       kappa::Real=1e6) where {T<:AbstractFloat}
    return _kalman_loglikelihood_adjoint(ss.G1, ss.impact, ss.Z, ss.d, ss.H, ss.Q, data; kappa=kappa)
end

# =============================================================================
# Reverse-mode TapeKernel pullback (generic in Real / ForwardDiff.Dual)
# =============================================================================

@inline function _expm1_div_dp(x::T, p::T) where {T<:Real}
    u = p * x
    if abs(_primal_float(u)) < 1e-4
        # Taylor series for ((u - 1)*exp(u) + 1) / u^2 = sum_{k=0}^inf (k+1)/(k+2)! * u^k
        c5 = one(T) / T(840)
        c4 = one(T) / T(144) + u * c5
        c3 = one(T) / T(30) + u * c4
        c2 = one(T) / T(8) + u * c3
        c1 = one(T) / T(3) + u * c2
        c0 = one(T) / T(2) + u * c1
        return x * x * c0
    else
        eu = exp(u)
        return (u * eu - expm1(u)) / (p * p)
    end
end

@inline function _exec_tape_rev_op!(
    reg_bar::AbstractVector{T},
    regs::AbstractVector{T},
    op::TapeOp,
    gy_t::AbstractVector{T},
    gy_lag::AbstractVector{T},
    gy_lead::AbstractVector{T},
    ge::AbstractVector{T},
    gth::AbstractVector{T},
) where {T<:Real}
    code = op.op
    @inbounds begin
        rb = reg_bar[op.dst]
        a1 = op.arg1
        a2 = op.arg2
        a3 = op.arg3
        if code == OP_LOAD_CONST
            return nothing
        elseif code == OP_LOAD_CUR
            gy_t[a1] += rb
        elseif code == OP_LOAD_LAG
            gy_lag[a1] += rb
        elseif code == OP_LOAD_LEAD
            gy_lead[a1] += rb
        elseif code == OP_LOAD_SHOCK
            ge[a1] += rb
        elseif code == OP_LOAD_PARAM
            gth[a1] += rb
        elseif code == OP_ADD
            reg_bar[a1] += rb
            reg_bar[a2] += rb
        elseif code == OP_SUB
            reg_bar[a1] += rb
            reg_bar[a2] -= rb
        elseif code == OP_MUL
            reg_bar[a1] += rb * regs[a2]
            reg_bar[a2] += rb * regs[a1]
        elseif code == OP_DIV
            inv_b = one(T) / regs[a2]
            reg_bar[a1] += rb * inv_b
            reg_bar[a2] -= rb * (regs[a1] * inv_b) * inv_b
        elseif code == OP_POW
            x = regs[a1]
            y = regs[a2]
            z = regs[op.dst]
            yv = _primal_float(y)
            if yv == 1.0
                reg_bar[a1] += rb
            elseif yv == 2.0
                reg_bar[a1] += rb * (T(2) * x)
            elseif yv != 0.0
                reg_bar[a1] += rb * (y * (x ^ (y - one(T))))
            end
            if _primal_float(x) > 0.0
                reg_bar[a2] += rb * (z * log(x))
            end
        elseif code == OP_POW_INT
            n = Int(a2)
            if n == 1
                reg_bar[a1] += rb
            elseif n == 2
                reg_bar[a1] += rb * (T(2) * regs[a1])
            elseif n != 0
                reg_bar[a1] += rb * (T(n) * (regs[a1] ^ (n - 1)))
            end
        elseif code == OP_NEG
            reg_bar[a1] -= rb
        elseif code == OP_EXP
            reg_bar[a1] += rb * regs[op.dst]
        elseif code == OP_LOG
            reg_bar[a1] += rb / regs[a1]
        elseif code == OP_SQRT
            if _primal_float(regs[op.dst]) > 0.0
                reg_bar[a1] += rb / (T(2) * regs[op.dst])
            end
        elseif code == OP_ABS
            s = _primal_float(regs[a1]) >= 0.0 ? one(T) : -one(T)
            reg_bar[a1] += rb * s
        elseif code == OP_SIN
            reg_bar[a1] += rb * cos(regs[a1])
        elseif code == OP_COS
            reg_bar[a1] -= rb * sin(regs[a1])
        elseif code == OP_TANH
            t = regs[op.dst]
            reg_bar[a1] += rb * (one(T) - t * t)
        elseif code == OP_SINH
            reg_bar[a1] += rb * cosh(regs[a1])
        elseif code == OP_COSH
            reg_bar[a1] += rb * sinh(regs[a1])
        elseif code == OP_EXPM1_DIV
            x = regs[a1]
            p = regs[a2]
            reg_bar[a1] += rb * exp(p * x)
            reg_bar[a2] += rb * _expm1_div_dp(x, p)
        elseif code == OP_MAX
            if _primal_float(regs[a1]) >= _primal_float(regs[a2])
                reg_bar[a1] += rb
            else
                reg_bar[a2] += rb
            end
        elseif code == OP_MIN
            if _primal_float(regs[a1]) <= _primal_float(regs[a2])
                reg_bar[a1] += rb
            else
                reg_bar[a2] += rb
            end
        elseif code == OP_IFELSE
            if _primal_float(regs[a1]) != 0.0
                reg_bar[a2] += rb
            else
                reg_bar[a3] += rb
            end
        elseif code == OP_CLAMP
            vx = _primal_float(regs[a1])
            vlo = _primal_float(regs[a2])
            vhi = _primal_float(regs[a3])
            if vx < vlo
                reg_bar[a2] += rb
            elseif vx > vhi
                reg_bar[a3] += rb
            else
                reg_bar[a1] += rb
            end
        end
    end
    return nothing
end

"""
    _tape_vjp!(gy_t, gy_lag, gy_lead, ge, gth, k::TapeKernel,
               y_t, y_lag, y_lead, ε, θ, u; regs, reg_bar)

Exact reverse-mode vector-Jacobian product of `TapeKernel` `k`: computes
`u' * ∂F/∂(y_t, y_lag, y_lead, ε, θ)` in O(|ops|) operations, fully generic
over `Float64` and `ForwardDiff.Dual` (enabling O(1)-in-d reverse-over-forward
contraction of second derivatives).
"""
function _tape_vjp!(
    gy_t::AbstractVector{T},
    gy_lag::AbstractVector{T},
    gy_lead::AbstractVector{T},
    ge::AbstractVector{T},
    gth::AbstractVector{T},
    k::TapeKernel,
    y_t::AbstractVector{T},
    y_lag::AbstractVector{T},
    y_lead::AbstractVector{T},
    ε::AbstractVector{T},
    θ::AbstractVector{T},
    u::AbstractVector{T};
    regs::AbstractVector{T}=Vector{T}(undef, k.n_regs),
    reg_bar::AbstractVector{T}=Vector{T}(undef, k.n_regs),
) where {T<:Real}
    fill!(gy_t, zero(T))
    fill!(gy_lag, zero(T))
    fill!(gy_lead, zero(T))
    fill!(ge, zero(T))
    fill!(gth, zero(T))
    fill!(reg_bar, zero(T))

    ops = k.ops
    consts = k.consts
    # Forward sweep populates registers
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op != OP_STORE_OUT
            _exec_tape_op!(regs, op, consts, y_t, y_lag, y_lead, ε, θ)
        end
    end
    # Reverse sweep pulls back output cotangent u
    @inbounds for idx in length(ops):-1:1
        op = ops[idx]
        if op.op == OP_STORE_OUT
            reg_bar[op.dst] += u[op.arg1]
        else
            _exec_tape_rev_op!(reg_bar, regs, op, gy_t, gy_lag, gy_lead, ge, gth)
        end
    end
    return nothing
end

"""
    _derived_tape_pullback!(g_free, ce::CompiledEconomy, θ_free, g_full)

Pull back full-parameter cotangents `g_full` through topologically ordered `:=`
derived parameters (`ce.derived_kernel`) into free-parameter cotangents `g_free`.
"""
function _derived_tape_pullback!(g_free::Vector{Float64},
                                 ce::CompiledEconomy,
                                 θ_free::Vector{Float64},
                                 g_full::Vector{Float64})
    n_free = length(ce.partition.free_params)
    n_all = length(ce.partition.all_params)
    if n_all == n_free || ce.derived_kernel.n_out == 0
        @inbounds for i in 1:n_free
            g_free[i] = g_full[i]
        end
        return g_free
    end

    k = ce.derived_kernel
    target_indices = ce.derived_target_indices
    θ_full = Vector{Float64}(undef, n_all)
    @inbounds for i in 1:n_free
        θ_full[i] = θ_free[i]
    end
    regs = Vector{Float64}(undef, k.n_regs)
    empty_vec = Float64[]
    ops = k.ops
    consts = k.consts

    # Forward evaluation of derived parameters (storing register tape)
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            θ_full[target_indices[op.arg1]] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, empty_vec, empty_vec, empty_vec, empty_vec, θ_full)
        end
    end

    # Reverse sweep (clearing target_p after its OP_STORE_OUT consumes it)
    θ_bar = copy(g_full)
    reg_bar = zeros(Float64, k.n_regs)
    @inbounds for idx in length(ops):-1:1
        op = ops[idx]
        if op.op == OP_STORE_OUT
            tp = target_indices[op.arg1]
            reg_bar[op.dst] += θ_bar[tp]
            θ_bar[tp] = 0.0
        else
            _exec_tape_rev_op!(reg_bar, regs, op, empty_vec, empty_vec, empty_vec, empty_vec, θ_bar)
        end
    end

    @inbounds for i in 1:n_free
        g_free[i] = θ_bar[i]
    end
    return g_free
end

# =============================================================================
# Adjoint Sylvester solver & sparse-colored reverse-over-forward contraction
# =============================================================================

"""
    _solve_adjoint_sylvester(P, F_lead, G1, R) -> Matrix{Float64}

Solve `P * X + F_lead * X * G1 = R` once for the reverse-mode RE adjoint.
Uses Kronecker LU for tiny systems (`n <= 12`) and complex Schur triangular
back-substitution (`O(n³)`) for larger systems.
"""
function _solve_adjoint_sylvester(P::Matrix{Float64},
                                  F_lead::Matrix{Float64},
                                  G1::Matrix{Float64},
                                  R::Matrix{Float64})
    n = size(P, 1)
    n == 0 && return zeros(Float64, 0, 0)
    P_fact = lu(P; check=false)
    issuccess(P_fact) || return nothing
    A = P_fact \ F_lead
    C = P_fact \ R
    if n <= 12
        M = Matrix{Float64}(I, n * n, n * n) + kron(Matrix{Float64}(G1'), A)
        Mf = lu(M; check=false)
        issuccess(Mf) || return nothing
        return reshape(Mf \ vec(C), n, n)
    end
    SA = schur(ComplexF64.(A))
    SB = schur(ComplexF64.(G1))
    TA, UA = SA.T, SA.Z
    TB, UB = SB.T, SB.Z
    RHS = UA' * ComplexF64.(C) * UB
    Y = zeros(ComplexF64, n, n)
    rhs_col = Vector{ComplexF64}(undef, n)
    In = Matrix{ComplexF64}(I, n, n)
    for j in 1:n
        copyto!(rhs_col, @view RHS[:, j])
        for k in 1:(j - 1)
            bkj = TB[k, j]
            iszero(bkj) && continue
            rhs_col .-= bkj .* (TA * @view(Y[:, k]))
        end
        U_mat = UpperTriangular(In + TB[j, j] * TA)
        @inbounds for i in 1:n
            abs(U_mat[i, i]) < 1e-14 && return nothing
        end
        Y[:, j] = U_mat \ rhs_col
    end
    return real.(UA * Y * UB')
end

"""
    _tape_jacobian_adj_contract!(y_ss_bar, theta_full_bar, ce, y_ss0, ε0, θ_full0,
                                 J_cur_bar, J_lag_bar, J_lead_bar, J_shk_bar)

Exact O(1)-in-d contraction of dynamic-Jacobian adjoints
`S(y, θ) = ⟨J̄_cur, J_cur⟩ + ⟨J̄_lag, J_lag⟩ + ⟨J̄_lead, J_lead⟩ + ⟨J̄_shk, J_shk⟩`
with respect to `(y_ss, θ_full)` using sparse-colored reverse-over-forward AD
on `ce.kernel` (`TapeKernel`).
"""
function _tape_jacobian_adj_contract!(y_ss_bar::Vector{Float64},
                                      theta_full_bar::Vector{Float64},
                                      ce::CompiledEconomy{TapeKernel},
                                      y_ss0::Vector{Float64},
                                      ε0::Vector{Float64},
                                      θ_full0::Vector{Float64},
                                      J_cur_bar::Matrix{Float64},
                                      J_lag_bar::Matrix{Float64},
                                      J_lead_bar::Matrix{Float64},
                                      J_shk_bar::Matrix{Float64})
    ny = length(y_ss0)
    ne = length(ε0)
    n_all = length(θ_full0)
    sp = ce.sparsity

    # Dynamic sparsity pattern aligned with [y_cur; y_lag; y_lead; ε]
    S_dyn = hcat(sp.S_cur, sp.S_lag, sp.S_lead, sp.S_shock)
    J_bar_all = hcat(J_cur_bar, J_lag_bar, J_lead_bar, J_shk_bar)
    colors, n_colors = _greedy_column_coloring(S_dyn)
    n_colors == 0 && return nothing

    D1 = ForwardDiff.Dual{Nothing,Float64,1}
    p0 = ForwardDiff.Partials((0.0,))
    p1 = ForwardDiff.Partials((1.0,))
    z_cur = Vector{D1}(undef, ny)
    z_lag = Vector{D1}(undef, ny)
    z_lead = Vector{D1}(undef, ny)
    z_eps = Vector{D1}(undef, ne)
    θ_d = D1[D1(θ_full0[p], p0) for p in 1:n_all]

    gy_t = Vector{D1}(undef, ny)
    gy_lag = Vector{D1}(undef, ny)
    gy_lead = Vector{D1}(undef, ny)
    ge = Vector{D1}(undef, ne)
    gth = Vector{D1}(undef, n_all)
    u_d = Vector{D1}(undef, ny)
    regs = Vector{D1}(undef, ce.kernel.n_regs)
    reg_bar = Vector{D1}(undef, ce.kernel.n_regs)

    # Group columns by color
    color_cols = [Int[] for _ in 1:n_colors]
    @inbounds for (col, c) in enumerate(colors)
        c > 0 && push!(color_cols[c], col)
    end

    @inbounds for c in 1:n_colors
        cols = color_cols[c]
        any_nz = false
        for i in 1:ny
            u_val = 0.0
            for col in cols
                if S_dyn[i, col]
                    u_val = J_bar_all[i, col]
                    break
                end
            end
            if u_val != 0.0
                any_nz = true
            end
            u_d[i] = D1(u_val, p0)
        end
        any_nz || continue

        # Reset primal Dual vectors
        for j in 1:ny
            v = y_ss0[j]
            z_cur[j] = D1(v, p0)
            z_lag[j] = D1(v, p0)
            z_lead[j] = D1(v, p0)
        end
        for j in 1:ne
            z_eps[j] = D1(ε0[j], p0)
        end

        # Seed unit tangent along all columns in color c
        for col in cols
            if col <= ny
                z_cur[col] = D1(y_ss0[col], p1)
            elseif col <= 2 * ny
                idx = col - ny
                z_lag[idx] = D1(y_ss0[idx], p1)
            elseif col <= 3 * ny
                idx = col - 2 * ny
                z_lead[idx] = D1(y_ss0[idx], p1)
            else
                idx = col - 3 * ny
                z_eps[idx] = D1(ε0[idx], p1)
            end
        end

        _tape_vjp!(gy_t, gy_lag, gy_lead, ge, gth, ce.kernel,
                   z_cur, z_lag, z_lead, z_eps, θ_d, u_d;
                   regs=regs, reg_bar=reg_bar)

        for q in 1:ny
            y_ss_bar[q] += ForwardDiff.partials(gy_t[q], 1) +
                           ForwardDiff.partials(gy_lag[q], 1) +
                           ForwardDiff.partials(gy_lead[q], 1)
        end
        for p in 1:n_all
            theta_full_bar[p] += ForwardDiff.partials(gth[p], 1)
        end
    end
    return nothing
end

# Reverse-mode pullback of lower-triangular Cholesky L = cholesky(Symmetric(Sig)).L
function _cholesky_pullback(L::Matrix{Float64}, L_bar::Matrix{Float64})
    n = size(L, 1)
    M = L' * L_bar
    # Phi(M): lower triangle with 0.5 on diagonal
    Phi = zeros(Float64, n, n)
    @inbounds for j in 1:n
        Phi[j, j] = 0.5 * M[j, j]
        for i in (j + 1):n
            Phi[i, j] = M[i, j]
        end
    end
    S = 0.5 .* (Phi .+ Phi')
    Lt = LowerTriangular(L)
    # Sigma_bar = L' \ (S / L) = (L' \ S) / L
    tmp = Lt' \ S
    Sig_bar = (Lt' \ tmp')'
    return 0.5 .* (Sig_bar .+ Sig_bar')
end

# Collect parameter names referenced in a SymExpr tree
function _collect_symexpr_idents!(out::Set{Symbol}, se::SymExpr)
    if se.kind === :ident || se.kind === :param
        push!(out, se.val::Symbol)
    elseif se.kind === :call || se.kind === :expect
        for a in se.args
            _collect_symexpr_idents!(out, a)
        end
    end
    return out
end

function _obs_referenced_param_indices(obs::ObservationModel,
                                       param_names::Vector{Symbol})
    syms = Set{Symbol}()
    for eq in obs.equations
        _collect_symexpr_idents!(syms, eq.expr)
        eq.noise_sd !== nothing && _collect_symexpr_idents!(syms, eq.noise_sd)
    end
    for se in obs.cov_exprs
        _collect_symexpr_idents!(syms, se)
    end
    return Int[i for (i, pn) in enumerate(param_names) if pn in syms]
end

# Pull back reverse Kalman sensitivities through implicit first-order RE equations
function _implicit_re_adjoint!(theta_free_bar::Vector{Float64},
                               ce_val::CompiledEconomy{TapeKernel},
                               y_ss0::Vector{Float64},
                               G1_0::Matrix{Float64},
                               G1_bar::Matrix{Float64},
                               impact_bar::Matrix{Float64},
                               y_ss_bar::Vector{Float64},
                               θ_free0::Vector{Float64};
                               shock_L::Union{Nothing,Matrix{Float64}}=nothing,
                               use_economy_shocks::Bool=true)
    ny = length(y_ss0)
    ne = length(ce_val.exog)
    n_all = length(ce_val.partition.all_params)
    ε0 = zeros(Float64, ne)
    θ_full0 = Float64.(_build_full_params(ce_val, θ_free0))

    # Dynamic Jacobians at primal (y_ss0, θ_full0) via sparse-colored TapeKernel
    J_lag0, J_cur0, J_lead0, J_shk0 = _colored_kernel_jacobians_dyn(ce_val, y_ss0, ε0, θ_full0)
    J_ss0 = J_cur0 + J_lag0 + J_lead0
    P0 = J_lead0 * G1_0 + J_cur0
    # Verify primal G1_0 satisfies the FIRE first-order equilibrium condition
    # (guards non-FIRE behavioral/sticky-info models so they fall back cleanly)
    if ny > 0 && maximum(abs, P0 * G1_0 .+ J_lag0) > 1e-5
        return false
    end

    P0_fact = lu(P0; check=false)
    issuccess(P0_fact) || return false
    J_ss_fact = lu(J_ss0; check=false)
    issuccess(J_ss_fact) || return false
    M_unit0 = -(P0_fact \ J_shk0)

    # Step R1: Reverse impact = M_unit * L_eps
    shocks = use_economy_shocks ? ce_val.lowered_ir.blocks[1].shocks : ShockDecl[]
    theta_full_bar = zeros(Float64, n_all)

    local L_eps::Matrix{Float64}
    if use_economy_shocks && ne > 0
        stds0 = Float64[
            sh.std_param === nothing ? Float64(sh.std) : θ_full0[ce_val.param_index[sh.std_param]]
            for sh in shocks
        ]
        if isempty(ce_val.lowered_ir.shock_correlations)
            L_eps = Matrix{Float64}(Diagonal(stds0))
            L_bar = M_unit0' * impact_bar
            @inbounds for j in 1:ne
                sp_sym = shocks[j].std_param
                if sp_sym !== nothing
                    theta_full_bar[ce_val.param_index[sp_sym]] += L_bar[j, j]
                end
            end
        else
            Sig0 = Matrix{Float64}(Diagonal(stds0 .^ 2))
            pdict_all = Dict{Symbol,Float64}(
                ce_val.partition.all_params[i] => θ_full0[i] for i in 1:n_all)
            for (s1, s2, val) in ce_val.lowered_ir.shock_correlations
                i1 = ce_val.exog_index[s1]
                i2 = ce_val.exog_index[s2]
                rho0 = val isa SymExpr ? Float64(_eval_obs_scalar(val, pdict_all)) : Float64(val)
                c12 = rho0 * stds0[i1] * stds0[i2]
                Sig0[i1, i2] = c12
                Sig0[i2, i1] = c12
            end
            C_sig = cholesky(Symmetric(Sig0); check=false)
            issuccess(C_sig) || return false
            L_eps = Matrix{Float64}(C_sig.L)
            L_bar = M_unit0' * impact_bar
            Sig_bar = _cholesky_pullback(L_eps, L_bar)
            # Contract Sig_bar with stds and correlations
            std_bar = zeros(Float64, ne)
            @inbounds for j in 1:ne
                std_bar[j] += 2.0 * stds0[j] * Sig_bar[j, j]
            end
            for (s1, s2, val) in ce_val.lowered_ir.shock_correlations
                i1 = ce_val.exog_index[s1]
                i2 = ce_val.exog_index[s2]
                rho0 = val isa SymExpr ? Float64(_eval_obs_scalar(val, pdict_all)) : Float64(val)
                w12 = Sig_bar[i1, i2] + Sig_bar[i2, i1]
                std_bar[i1] += w12 * rho0 * stds0[i2]
                std_bar[i2] += w12 * rho0 * stds0[i1]
                if val isa SymExpr
                    corr_syms = Set{Symbol}()
                    _collect_symexpr_idents!(corr_syms, val)
                    c_idx = Int[ce_val.param_index[s] for s in corr_syms if haskey(ce_val.param_index, s)]
                    if !isempty(c_idx)
                        g_rho = ForwardDiff.gradient(Float64[θ_full0[k] for k in c_idx]) do sub
                            pd_d = Dict{Symbol,eltype(sub)}(
                                ce_val.partition.all_params[i] => eltype(sub)(θ_full0[i]) for i in 1:n_all)
                            for (m, k) in enumerate(c_idx)
                                pd_d[ce_val.partition.all_params[k]] = sub[m]
                            end
                            _eval_obs_scalar(val, pd_d)
                        end
                        for (m, k) in enumerate(c_idx)
                            theta_full_bar[k] += w12 * stds0[i1] * stds0[i2] * g_rho[m]
                        end
                    end
                end
            end
            @inbounds for j in 1:ne
                sp_sym = shocks[j].std_param
                if sp_sym !== nothing
                    theta_full_bar[ce_val.param_index[sp_sym]] += std_bar[j]
                end
            end
        end
    else
        L_eps = shock_L === nothing ? Matrix{Float64}(I, ne, ne) : Matrix{Float64}(shock_L)
    end

    M_unit_bar = ne > 0 ? impact_bar * L_eps' : zeros(Float64, ny, 0)

    # Step R2: Reverse P0 * M_unit + J_shk = 0
    V = ne > 0 ? -(P0_fact' \ M_unit_bar) : zeros(Float64, ny, 0)
    J_shk_bar = V
    VMt = ne > 0 ? V * M_unit0' : zeros(Float64, ny, ny)
    J_cur_bar = copy(VMt)
    J_lead_bar = VMt * G1_0'
    G1_tot_bar = G1_bar .+ J_lead0' * VMt

    # Step R3: Reverse (J_lead * G1 + J_cur) * G1 + J_lag = 0
    # Solve P0' * W + J_lead0' * W * G1_0' = -G1_tot_bar
    W = _solve_adjoint_sylvester(Matrix{Float64}(P0'), Matrix{Float64}(J_lead0'),
                                 Matrix{Float64}(G1_0'), -G1_tot_bar)
    W === nothing && return false

    J_lag_bar = W
    J_cur_bar .+= W * G1_0'
    J_lead_bar .+= W * (G1_0' * G1_0')

    # Step R4: O(1)-in-d sparse-colored reverse-over-forward contraction of J_bar
    y_ss_tot_bar = copy(y_ss_bar)
    _tape_jacobian_adj_contract!(y_ss_tot_bar, theta_full_bar, ce_val, y_ss0, ε0, θ_full0,
                                 J_cur_bar, J_lag_bar, J_lead_bar, J_shk_bar)

    # Step R5: Reverse steady state F(y_ss, y_ss, y_ss, 0, θ_full) = 0
    lambda_ss = -(J_ss_fact' \ y_ss_tot_bar)
    gy_t_ss = zeros(Float64, ny)
    gy_lag_ss = zeros(Float64, ny)
    gy_lead_ss = zeros(Float64, ny)
    ge_ss = zeros(Float64, ne)
    gth_ss = zeros(Float64, n_all)
    _tape_vjp!(gy_t_ss, gy_lag_ss, gy_lead_ss, ge_ss, gth_ss, ce_val.kernel,
               y_ss0, y_ss0, y_ss0, ε0, θ_full0, lambda_ss)
    theta_full_bar .+= gth_ss

    # Step R6: Reverse derived parameters θ_free -> θ_full
    _derived_tape_pullback!(theta_free_bar, ce_val, θ_free0, theta_full_bar)
    return true
end

# Reverse-mode pullback of matrix power G1^h contracted against U = e_{vi} * w'
function _accumulate_matpow_adjoint!(G1_bar::Matrix{Float64},
                                     G1::Matrix{Float64},
                                     h::Int,
                                     vi::Int,
                                     w::AbstractVector{Float64})
    h <= 0 && return nothing
    n = size(G1, 1)
    # Precompute powers G1^0, ..., G1^(h-1)
    pows = Vector{Matrix{Float64}}(undef, h)
    pows[1] = Matrix{Float64}(I, n, n)
    for m in 2:h
        pows[m] = pows[m - 1] * G1
    end
    # d(G1^h) contracted with U = e_vi * w':
    # sum_{r=0}^{h-1} (G1^r)' * (e_vi * w') * (G1^(h-1-r))'
    # = sum_{r=0}^{h-1} (G1^r)[vi, :]' * (G1^(h-1-r) * w)' ... wait:
    # Check: ((G1^r)' * e_vi) is column vec (G1^r)[vi, :],
    # and (w' * (G1^(h-1-r))') is row vec ((G1^(h-1-r)) * w)'!
    w_vec = Vector{Float64}(w)
    for r in 0:(h - 1)
        left_col = vec(pows[r + 1][vi, :])
        right_col = pows[h - r] * w_vec
        G1_bar .+= left_col * right_col'
    end
    return nothing
end

# =============================================================================
# Full O(1)-in-d Adjoint Gradient for Flat RA Economy & CompiledSpec
# =============================================================================

"""
    _economy_adjoint_gradient(prob::EstimationProblem, theta; cached_ss=nothing, cached_sol=nothing)
        -> (ll::Float64, grad::Vector{Float64})

Compute exact log-likelihood and gradient w.r.t. `theta` for a flat first-order
RA [`Economy`](@ref) in [`EstimationProblem`](@ref) using reverse-mode Kalman
and implicit RE adjoints (cost O(1) in parameter dimension `d`).

Returns `(NaN, Float64[])` if the model requires a fallback path (e.g., sticky-info
observations or `PackedKernel`), or `(-Inf, zeros(d))` on indeterminacy / solve failure.
"""
function _economy_adjoint_gradient(prob::EstimationProblem,
                                   theta::AbstractVector{<:Real};
                                   cached_ss=nothing,
                                   cached_sol=nothing)
    pnames = prob.param_names
    d_p = length(pnames)
    theta_f = Float64[Float64(x) for x in theta]
    pdict = Dict{Symbol,Float64}(pnames[i] => theta_f[i] for i in 1:d_p)

    econ_val = _economy_with_params(prob.model, pdict)
    ce_val = _ensure_compiled(econ_val)
    ce_val.kernel isa TapeKernel || return NaN, Float64[]
    isempty(ce_val.lowered_ir.blocks[1].calibrations) || return NaN, Float64[]

    ss_obj = cached_ss !== nothing ? cached_ss : steady_state(econ_val)
    sol_obj = cached_sol !== nothing ? cached_sol :
              solve(econ_val, Perturbation(; order=1); ss=ss_obj)
    if !(sol_obj isa DSGESolution && is_determined(sol_obj))
        return -Inf, zeros(Float64, d_p)
    end

    ny = length(ce_val.endog)
    ne = length(ce_val.exog)
    T_obs = size(prob.data, 2)
    y_ss0 = Float64.(ss_obj.values)
    G1_0 = Matrix{Float64}(sol_obj.G1)
    impact_0 = Matrix{Float64}(sol_obj.impact)

    base0 = (G1=G1_0, impact=impact_0, C_map=Matrix{Float64}(I, ny, ny),
             D_map=zeros(Float64, ny, ne), Q=Matrix{Float64}(I, ne, ne),
             var_syms=Symbol[ce_val.endog...], ss_vec=y_ss0,
             is_ri=false, ri_nx=0, ri_A=nothing)
    comp0 = compile_observation(prob.observation, base0, pdict;
                                T_obs=T_obs, econ=econ_val, data=prob.data)

    # Guard: if sticky-info consensus states were augmented, signal clean ForwardDiff fallback
    n_total = size(comp0.G1, 1)
    n_total % ny == 0 || return NaN, Float64[]

    # Check if any survey expectations require non-FIRE handling
    var_set = Set{Symbol}(base0.var_syms)
    var_idx = Dict{Symbol,Int}(v => i for (i, v) in enumerate(base0.var_syms))
    pvals_obs = Dict{Symbol,Float64}()
    for p in econ_val.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            pvals_obs[p.name] = Float64(p.value)
        end
    end
    for b in econ_val.blocks
        for (k, v) in block_parameters(b)
            pvals_obs[Symbol(k)] = Float64(v)
        end
    end
    for p in prob.observation.params
        if !isnan(p.value)
            pvals_obs[p.name] = Float64(p.value)
        end
    end
    for (k, v) in pdict
        pvals_obs[k] = v
    end
    affines0 = [_extract_obs_affine(eq.expr, pvals_obs, var_set) for eq in prob.observation.equations]
    for aff in affines0
        for (en, _, _, _) in aff.exps
            info = _resolve_channel_info(econ_val, en.info, pvals_obs)
            if info isa StickyInformation || info isa Shannon
                return NaN, Float64[]
            end
        end
    end
    if any(decl -> !isempty(decl.param_bindings), econ_val.ir.information)
        return NaN, Float64[]
    end

    data_eff = comp0.trend_mat === nothing ? Matrix{Float64}(prob.data) :
               Matrix{Float64}(prob.data .- comp0.trend_mat)
    ll, adj = _kalman_loglikelihood_adjoint(comp0.G1, comp0.impact, comp0.Z, comp0.d,
                                            comp0.H, comp0.Q, data_eff)
    if adj === nothing || !isfinite(ll)
        return -Inf, zeros(Float64, d_p)
    end

    # Pull back Kalman adjoints through compile_observation
    G1_bar = Matrix{Float64}(adj.G1[1:ny, 1:ny])
    impact_bar = Matrix{Float64}(adj.impact[1:ny, :])
    y_ss_bar = zeros(Float64, ny)

    for (i, aff) in enumerate(affines0)
        di_bar = adj.d[i]
        for ((vn, _), coeff) in aff.vars
            y_ss_bar[var_idx[vn]] += di_bar * coeff
        end
        for (en, vn, off, coeff) in aff.exps
            vi = var_idx[vn]
            y_ss_bar[vi] += di_bar * coeff
            info = _resolve_channel_info(econ_val, en.info, pvals_obs)
            lag_k = -en.vintage
            h_eff = max(off + lag_k, 0)
            if h_eff > 0
                c_sl = (lag_k * ny + 1):((lag_k + 1) * ny)
                m_disc = info isa CognitiveDiscounting ? Float64(info.m) : 1.0
                w_bar = (coeff * (m_disc ^ h_eff)) .* vec(@view adj.Z[i, c_sl])
                _accumulate_matpow_adjoint!(G1_bar, G1_0, h_eff, vi, w_bar)
            end
        end
    end

    # Implicit RE adjoint: (G1_bar, impact_bar, y_ss_bar) -> free parameters
    n_free = length(ce_val.partition.free_params)
    θ_free0 = Float64[Float64(ce_val.param_values[i]) for i in 1:n_free]
    theta_free_bar = zeros(Float64, n_free)
    ok = _implicit_re_adjoint!(theta_free_bar, ce_val, y_ss0, G1_0,
                               G1_bar, impact_bar, y_ss_bar, θ_free0;
                               use_economy_shocks=true)
    ok || return NaN, Float64[]

    grad = zeros(Float64, d_p)
    free_idx = Dict{Symbol,Int}(pn => i for (i, pn) in enumerate(ce_val.partition.free_params))
    for (k, pn) in enumerate(pnames)
        fi = get(free_idx, pn, 0)
        fi > 0 && (grad[k] += theta_free_bar[fi])
    end

    # Direct observation-equation parameter derivatives (only over parameters appearing in obs)
    obs_p_idx = _obs_referenced_param_indices(prob.observation, pnames)
    if !isempty(obs_p_idx)
        sub0 = Float64[theta_f[k] for k in obs_p_idx]
        g_obs = ForwardDiff.gradient(sub0) do sub
            R_el = eltype(sub)
            pd_sub = Dict{Symbol,R_el}(pnames[i] => R_el(theta_f[i]) for i in 1:d_p)
            for (m, k) in enumerate(obs_p_idx)
                pd_sub[pnames[k]] = sub[m]
            end
            base_sub = (G1=R_el.(G1_0), impact=R_el.(impact_0),
                        C_map=Matrix{R_el}(I, ny, ny), D_map=zeros(R_el, ny, ne),
                        Q=Matrix{R_el}(I, ne, ne), var_syms=base0.var_syms,
                        ss_vec=R_el.(y_ss0), is_ri=false, ri_nx=0, ri_A=nothing)
            c_sub = compile_observation(prob.observation, base_sub, pd_sub;
                                        T_obs=T_obs, econ=econ_val, data=prob.data)
            val = zero(R_el)
            @inbounds for j in eachindex(adj.Z)
                val += adj.Z[j] * c_sub.Z[j]
            end
            @inbounds for j in eachindex(adj.d)
                val += adj.d[j] * c_sub.d[j]
            end
            @inbounds for j in eachindex(adj.H)
                val += adj.H[j] * c_sub.H[j]
            end
            if c_sub.trend_mat !== nothing
                @inbounds for j in eachindex(adj.data)
                    val -= adj.data[j] * c_sub.trend_mat[j]
                end
            end
            return val
        end
        for (m, k) in enumerate(obs_p_idx)
            grad[k] += g_obs[m]
        end
    end

    all(isfinite, grad) || return NaN, Float64[]
    return ll, grad
end

"""
    _compiled_spec_adjoint_gradient(spec, param_names, theta, data, observables,
                                    measurement_error, solver, solver_kwargs; trends=nothing)
        -> (ll::Float64, grad::Vector{Float64})

Compute exact O(1)-in-d log-likelihood and gradient for a `_CompiledSpec` model
backed by a `CompiledEconomy{TapeKernel}` (when `!spec.linear` and `trends === nothing`
and linear solver `:gensys`/`:klein`/`:blanchard_kahn`). Returns `(NaN, Float64[])`
when the spec requires finite-difference fallback.
"""
function _compiled_spec_adjoint_gradient(spec::_CompiledSpec{T},
                                         param_names::Vector{Symbol},
                                         theta::AbstractVector{<:Real},
                                         data::Matrix{T},
                                         observables::Vector{Symbol},
                                         measurement_error,
                                         solver::Symbol,
                                         solver_kwargs::NamedTuple;
                                         trends=nothing) where {T<:AbstractFloat}
    (_can_use_compiled_kernel(spec) && !spec.linear && trends === nothing &&
     solver in (:gensys, :klein, :blanchard_kahn)) || return T(NaN), T[]
    ce_base = spec.compiled
    ce_base isa CompiledEconomy{TapeKernel} || return T(NaN), T[]

    d_p = length(param_names)
    theta_f = Float64[Float64(x) for x in theta]
    new_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        new_pv[pn] = T(theta_f[i])
    end
    new_spec = _respec(spec, new_pv)
    new_spec = compute_steady_state(new_spec)
    sol = _with_silent_determinacy() do
        solve(new_spec; method=solver, solver_kwargs...)
    end
    if !(sol isa DSGESolution && is_determined(sol))
        return T(-Inf), zeros(T, d_p)
    end

    Z, d_vec, H = _build_observation_equation(new_spec, observables, measurement_error)
    d_vec = _effective_obs_offset(d_vec, new_spec, sol, observables)
    ne = size(sol.impact, 2)
    Q_m = Matrix{Float64}(I, ne, ne)

    ll, adj = _kalman_loglikelihood_adjoint(Matrix{Float64}(sol.G1),
                                            Matrix{Float64}(sol.impact),
                                            Matrix{Float64}(Z),
                                            Vector{Float64}(d_vec),
                                            Matrix{Float64}(H),
                                            Q_m,
                                            Matrix{Float64}(data))
    if adj === nothing || !isfinite(ll)
        return T(-Inf), zeros(T, d_p)
    end

    ny = new_spec.n_endog
    y_ss0 = Float64.(new_spec.steady_state)
    G1_0 = Matrix{Float64}(sol.G1)
    y_ss_bar = Matrix{Float64}(Z)' * adj.d

    # Build θ_free0 aligned with ce_base.partition.free_params
    n_free = length(ce_base.partition.free_params)
    θ_free0 = Float64[
        haskey(new_pv, pn) ? Float64(new_pv[pn]) : Float64(ce_base.param_values[i])
        for (i, pn) in enumerate(ce_base.partition.free_params)
    ]
    shock_L_m = new_spec.shock_L === nothing ? nothing : Matrix{Float64}(new_spec.shock_L)
    theta_free_bar = zeros(Float64, n_free)
    ok = _implicit_re_adjoint!(theta_free_bar, ce_base, y_ss0, G1_0,
                               adj.G1, adj.impact, y_ss_bar, θ_free0;
                               shock_L=shock_L_m, use_economy_shocks=false)
    ok || return T(NaN), T[]

    grad = zeros(T, d_p)
    free_idx = Dict{Symbol,Int}(pn => i for (i, pn) in enumerate(ce_base.partition.free_params))
    for (k, pn) in enumerate(param_names)
        fi = get(free_idx, pn, 0)
        fi > 0 && (grad[k] = T(theta_free_bar[fi]))
    end
    all(isfinite, grad) || return T(NaN), T[]
    return T(ll), grad
end

# =============================================================================
# Public / Unified Gradient Entry Point
# =============================================================================

"""
    kalman_loglik_gradient(pl::PartitionedLikelihood, theta::AbstractVector{<:Real})
        -> (ll::Float64, grad::Vector{Float64})

Evaluate the log-likelihood `ll = pl(theta)` and its exact gradient `∇_θ ll(theta)`.

Uses the O(1)-in-d reverse-mode Kalman + implicit RE adjoint for flat first-order
RA [`Economy`](@ref) models, falling back seamlessly to `ForwardDiff.gradient`
and central finite differences for HA, RI, sticky-info, or nonlinear models.
"""
function kalman_loglik_gradient(pl::PartitionedLikelihood,
                                theta::AbstractVector{<:Real})
    prob = pl.prob
    d_p = length(prob.param_names)
    theta_f = Float64[Float64(x) for x in theta]

    # Fast exact O(1)-in-d reverse-mode adjoint path for flat 1st-order RA Economy
    if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model) &&
       !_has_ri_spec(prob.model) && (prob.solver isa Perturbation && prob.solver.order == 1)
        try
            ll, g = _economy_adjoint_gradient(prob, theta_f)
            if isfinite(ll) && length(g) == d_p && all(isfinite, g)
                Threads.atomic_add!(pl.total_evals, 1)
                return ll, g
            elseif ll == -Inf
                Threads.atomic_add!(pl.total_evals, 1)
                Threads.atomic_add!(pl.failures, 1)
                return -Inf, zeros(Float64, d_p)
            end
        catch e
            _benign_solve_error(e) || e isa DomainError || e isa SpecificationError || rethrow(e)
            Threads.atomic_add!(pl.total_evals, 1)
            Threads.atomic_add!(pl.failures, 1)
            return -Inf, zeros(Float64, d_p)
        end
    end

    # ForwardDiff fallback (e.g., sticky-info observation, PackedKernel)
    if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model) &&
       !_has_ri_spec(prob.model) && (prob.solver isa Perturbation && prob.solver.order == 1)
        try
            res = ForwardDiff.DiffResults.GradientResult(theta_f)
            ForwardDiff.gradient!(res, pl, theta_f)
            ll = Float64(ForwardDiff.DiffResults.value(res))
            g = Float64.(ForwardDiff.DiffResults.gradient(res))
            if isfinite(ll) && all(isfinite, g)
                return ll, g
            end
        catch
        end
    end

    # Central finite-difference fallback (HA / RI / nonlinear / _CompiledSpec without tape)
    ll0 = Float64(pl(theta_f))
    isfinite(ll0) || return -Inf, zeros(Float64, d_p)
    grad = zeros(Float64, d_p)
    th_p = copy(theta_f)
    th_m = copy(theta_f)
    @inbounds for i in 1:d_p
        h = max(1e-5 * abs(theta_f[i]), 1e-6)
        th_p[i] = theta_f[i] + h
        th_m[i] = theta_f[i] - h
        lp = Float64(pl(th_p))
        lm = Float64(pl(th_m))
        th_p[i] = theta_f[i]
        th_m[i] = theta_f[i]
        if isfinite(lp) && isfinite(lm)
            grad[i] = (lp - lm) / (2.0 * h)
        elseif isfinite(lp)
            grad[i] = (lp - ll0) / h
        elseif isfinite(lm)
            grad[i] = (ll0 - lm) / h
        else
            return -Inf, zeros(Float64, d_p)
        end
    end
    return ll0, grad
end
