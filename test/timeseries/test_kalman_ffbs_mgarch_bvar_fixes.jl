# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics
using StatsAPI
import ForwardDiff

const _KF = MacroEconometricModels

# Helper: central finite-difference gradient oracle for AD verification
function _fd_grad(f, x::Vector{Float64}; h::Float64=1e-6)
    g = similar(x)
    xp = copy(x)
    xm = copy(x)
    for i in eachindex(x)
        xp[i] = x[i] + h
        xm[i] = x[i] - h
        g[i] = (f(xp) - f(xm)) / (2 * h)
        xp[i] = x[i]
        xm[i] = x[i]
    end
    return g
end

# Helper: exact stacked-Gaussian posterior (mean, cov) for linear Gaussian state space
#   s_t = d_t + T s_{t-1} + η_t,  s_0 ~ N(a0, P0),  η_t ~ N(0, Q)
#   y_t = Z s_t + e_t,            e_t ~ N(0, H)
function _stacked_gaussian_oracle(y::Matrix{Float64}, Z::Matrix{Float64},
                                  Tt::Matrix{Float64}, Q::Matrix{Float64},
                                  H::Matrix{Float64}, P0::Matrix{Float64};
                                  drift::Union{Nothing,Matrix{Float64}}=nothing,
                                  a0::Vector{Float64}=zeros(size(Tt, 1)))
    n_obs, T_obs = size(y)
    ns = size(Tt, 1)
    Na = ns * T_obs
    Ny = n_obs * T_obs
    mu_a = zeros(Na)
    mu_y = zeros(Ny)
    mc = copy(a0)
    for t in 1:T_obs
        mc = Tt * mc
        if drift !== nothing
            mc = mc + drift[:, t]
        end
        mu_a[(t - 1) * ns + 1 : t * ns] = mc
        mu_y[(t - 1) * n_obs + 1 : t * n_obs] = Z * mc
    end
    nu = ns + T_obs * ns + T_obs * n_obs
    Su = zeros(nu, nu)
    Su[1:ns, 1:ns] = P0
    for t in 1:T_obs
        Su[ns + (t - 1) * ns + 1 : ns + t * ns,
           ns + (t - 1) * ns + 1 : ns + t * ns] = Q
        Su[ns + T_obs * ns + (t - 1) * n_obs + 1 : ns + T_obs * ns + t * n_obs,
           ns + T_obs * ns + (t - 1) * n_obs + 1 : ns + T_obs * ns + t * n_obs] = H
    end
    Ma = zeros(Na, nu)
    My = zeros(Ny, nu)
    Ma[1:ns, 1:ns] = Tt
    Ma[1:ns, ns + 1 : 2 * ns] = I(ns)
    for t in 2:T_obs
        Ma[(t - 1) * ns + 1 : t * ns, :] = Tt * Ma[(t - 2) * ns + 1 : (t - 1) * ns, :]
        Ma[(t - 1) * ns + 1 : t * ns, ns + (t - 1) * ns + 1 : ns + t * ns] = I(ns)
    end
    for t in 1:T_obs
        My[(t - 1) * n_obs + 1 : t * n_obs, :] = Z * Ma[(t - 1) * ns + 1 : t * ns, :]
        My[(t - 1) * n_obs + 1 : t * n_obs,
           ns + T_obs * ns + (t - 1) * n_obs + 1 : ns + T_obs * ns + t * n_obs] = I(n_obs)
    end
    Mz = vcat(Ma, My)
    Sz = Mz * Su * Mz'
    obs_idx = findall(!isnan, vec(y))
    Saa = Sz[1:Na, 1:Na]
    Say = Sz[1:Na, Na .+ obs_idx]
    Syy = Sz[Na .+ obs_idx, Na .+ obs_idx]
    mu_post = mu_a + Say * (Syy \ (vec(y)[obs_idx] - mu_y[obs_idx]))
    P_post = Saa - Say * (Syy \ Say')
    P_post = 0.5 * (P_post + P_post')
    return mu_post, P_post
end

@testset "Kalman, FFBS, MGARCH & BVAR Fixes (#1072, #1073, #1074, #1078, #1080, #1082)" begin

    # =========================================================================
    # 1. #1073 Core Kalman Kernel: diag-H sequential, Riccati freeze, AD, Lyapunov
    # =========================================================================
    @testset "#1073 Diagonal-H sequential fast path & NaN parity" begin
        rng = Xoshiro(107301)
        n_state = 3
        n_obs = 15
        T_obs = 40
        Tt = [0.6 0.1 0.0; -0.05 0.5 0.1; 0.0 -0.1 0.4]
        RQR = [0.3 0.05 0.0; 0.05 0.25 0.02; 0.0 0.02 0.2]
        Z = randn(rng, n_obs, n_state)
        h_diag = 0.1 .+ 0.4 .* rand(rng, n_obs)
        H_mat = Matrix(Diagonal(h_diag))
        H_diag = Diagonal(h_diag)
        b = [0.05, -0.02, 0.03]
        d = 0.1 .* randn(rng, n_obs)
        a0, P0 = _KF._kalman_init(:stationary, Tt, RQR, n_state)

        y = zeros(n_obs, T_obs)
        x = copy(a0)
        Lq = cholesky(Symmetric(RQR)).L
        for t in 1:T_obs
            x = b + Tt * x + Lq * randn(rng, n_state)
            y[:, t] = d + Z * x + sqrt.(h_diag) .* randn(rng, n_obs)
        end

        # Compare sequential diag-H (store with innovations=false) against dense multivariate (innovations=true)
        st_seq = _KF.KalmanFilterStore{Float64}(n_state, T_obs; innovations=false)
        st_seq_diag = _KF.KalmanFilterStore{Float64}(n_state, T_obs; innovations=false)
        st_dense = _KF.KalmanFilterStore{Float64}(n_state, T_obs; innovations=true)
        ll_seq = _KF._kalman_filter!(st_seq, y, Z, Tt, RQR, H_mat; d=d, b=b, a0=a0, P0=P0, scalar=false)
        ll_seq_diag = _KF._kalman_filter!(st_seq_diag, y, Z, Tt, RQR, H_diag; d=d, b=b, a0=a0, P0=P0, scalar=false)
        ll_dense = _KF._kalman_filter!(st_dense, y, Z, Tt, RQR, H_mat; d=d, b=b, a0=a0, P0=P0, scalar=false)

        @test ll_seq ≈ ll_dense rtol=1e-11
        @test ll_seq_diag ≈ ll_dense rtol=1e-11
        @test st_seq.a_filt ≈ st_dense.a_filt atol=1e-11
        @test st_seq.P_filt ≈ st_dense.P_filt atol=1e-11
        @test st_seq.a_pred ≈ st_dense.a_pred atol=1e-11
        @test st_seq.P_pred ≈ st_dense.P_pred atol=1e-11

        # Partial and all-NaN missingness parity
        y_nan = copy(y)
        y_nan[[1, 4, 9, 12], 5] .= NaN
        y_nan[:, 12] .= NaN
        y_nan[3:10, 25] .= NaN
        st_seq_nan = _KF.KalmanFilterStore{Float64}(n_state, T_obs; innovations=false)
        st_dense_nan = _KF.KalmanFilterStore{Float64}(n_state, T_obs; innovations=true)
        ll_seq_nan = _KF._kalman_filter!(st_seq_nan, y_nan, Z, Tt, RQR, H_mat; d=d, b=b, a0=a0, P0=P0, scalar=false)
        ll_dense_nan = _KF._kalman_filter!(st_dense_nan, y_nan, Z, Tt, RQR, H_mat; d=d, b=b, a0=a0, P0=P0, scalar=false)
        @test ll_seq_nan ≈ ll_dense_nan rtol=1e-11
        @test st_seq_nan.a_filt ≈ st_dense_nan.a_filt atol=1e-11
        @test st_seq_nan.P_filt ≈ st_dense_nan.P_filt atol=1e-11
    end

    @testset "#1073 Steady-state Riccati freeze & ForwardDiff Dual AD" begin
        rng = Xoshiro(107302)
        T_obs = 250
        # 1. Local level AD gradient parity
        y_ll = cumsum(0.4 .* randn(rng, T_obs)) .+ 0.8 .* randn(rng, T_obs)
        ykern_ll = reshape(y_ll, 1, T_obs)
        build_ll = θ -> (Z=reshape([1.0], 1, 1), H=reshape([exp(θ[1])], 1, 1),
                         T=reshape([1.0], 1, 1), Q=reshape([exp(θ[2])], 1, 1))
        f_ll = θ -> -_KF._ss_loglik_from_build(build_ll, θ, ykern_ll; init_mode=:kappa, kappa=1e6)
        θ_test = [log(0.64), log(0.16)]
        g_ad = ForwardDiff.gradient(f_ll, θ_test)
        g_fd = _fd_grad(f_ll, θ_test)
        @test all(isfinite, g_ad)
        @test g_ad ≈ g_fd rtol=1e-5

        # 2. Stationary & diffuse init AD gradient parity (AR(1) state)
        build_ar = θ -> (Z=reshape([1.0], 1, 1), H=reshape([exp(θ[3])], 1, 1),
                         T=reshape([tanh(θ[1])], 1, 1), Q=reshape([exp(θ[2])], 1, 1))
        for imode in (:stationary, :diffuse, :kappa)
            f_ar = θ -> -_KF._ss_loglik_from_build(build_ar, θ, ykern_ll; init_mode=imode, kappa=1e6)
            θ_ar = [0.6, log(0.5), log(0.3)]
            @test ForwardDiff.gradient(f_ar, θ_ar) ≈ _fd_grad(f_ar, θ_ar) rtol=1e-5
        end

        # 3. Correlated G !== nothing AD gradient parity
        Z_c = [1.0 0.3]
        T_c = [0.65 0.1; 0.0 0.5]
        R_c = reshape([1.0, 0.4], 2, 1)
        build_corr = θ -> (Z=Z_c, H=reshape([exp(θ[1])], 1, 1), T=T_c,
                           Q=reshape([exp(θ[2])], 1, 1), R=R_c,
                           G=reshape([0.8 * sqrt(exp(θ[1]) * exp(θ[2])) * tanh(θ[3])], 1, 1))
        f_corr = θ -> -_KF._ss_loglik_from_build(build_corr, θ, ykern_ll; init_mode=:stationary, kappa=1e6)
        θ_c = [log(0.5), log(0.8), 0.4]
        @test ForwardDiff.gradient(f_corr, θ_c) ≈ _fd_grad(f_corr, θ_c) rtol=1e-5

        # 4. _tvp_loglik AD gradient parity
        X_tvp = hcat(ones(T_obs), randn(rng, T_obs))
        Tt_tvp = Matrix{Float64}(I, 2, 2)
        f_tvp = θ -> -_KF._tvp_loglik(y_ll, X_tvp, θ, Tt_tvp, Tt_tvp; kappa=1e6)
        θ_tvp = [log(0.5), log(0.05), log(0.02)]
        @test ForwardDiff.gradient(f_tvp, θ_tvp) ≈ _fd_grad(f_tvp, θ_tvp) rtol=1e-5

        # 5. Diagonal-H sequential AD gradient parity (n_obs > n_state)
        Z_d = randn(rng, 6, 2)
        y_d = randn(rng, 6, 30)
        f_diag = θ -> _KF._kalman_filter!(nothing, y_d, Z_d,
            [tanh(θ[1]) 0.0; 0.0 tanh(θ[2])],
            Matrix(Diagonal([exp(θ[3]), exp(θ[4])])),
            Matrix(Diagonal(fill(exp(θ[5]), 6)));
            a0=zeros(2), P0=Matrix{Float64}(I, 2, 2), scalar=false)
        θ_d = [0.5, 0.4, log(0.3), log(0.2), log(0.4)]
        @test ForwardDiff.gradient(f_diag, θ_d) ≈ _fd_grad(f_diag, θ_d) rtol=1e-5

        # 6. _solve_discrete_lyapunov delegated to _dlyap (near unit root ρ = 0.995)
        F_nu = 0.995 * Matrix{Float64}(I, 3, 3)
        Q_nu = 0.1 * Matrix{Float64}(I, 3, 3)
        P_nu = _KF._solve_discrete_lyapunov(F_nu, Q_nu)
        @test Matrix(P_nu) ≈ (0.1 / (1.0 - 0.995^2)) * Matrix{Float64}(I, 3, 3) rtol=1e-10

        # 7. DFM & Nowcast smoothers (diag-H sequential + Cholesky RTS) vs exact stacked-Gaussian oracle
        r_dfm, p_dfm, N_dfm, T_dfm = 2, 2, 12, 10
        sd_dfm = r_dfm * p_dfm
        Lam_dfm = randn(rng, N_dfm, r_dfm)
        A_dfm = [[0.45 0.05; -0.05 0.40], [0.20 0.0; 0.0 0.15]]
        Seta_dfm = [0.25 0.04; 0.04 0.20]
        Se_dfm = Matrix(Diagonal(0.2 .+ 0.3 .* rand(rng, N_dfm)))
        Y_dfm = randn(rng, T_dfm, N_dfm)
        a_sm_dfm, P_sm_dfm, _, _ = _KF._kalman_smoother_dfm(Y_dfm, Lam_dfm, A_dfm, Seta_dfm, Se_dfm, r_dfm, p_dfm)
        T_dfm_mat = zeros(sd_dfm, sd_dfm)
        T_dfm_mat[1:r_dfm, 1:r_dfm] = A_dfm[1]
        T_dfm_mat[1:r_dfm, (r_dfm + 1):sd_dfm] = A_dfm[2]
        T_dfm_mat[(r_dfm + 1):sd_dfm, 1:r_dfm] = I(r_dfm)
        Q_dfm = zeros(sd_dfm, sd_dfm); Q_dfm[1:r_dfm, 1:r_dfm] = Seta_dfm
        Z_dfm = zeros(N_dfm, sd_dfm); Z_dfm[:, 1:r_dfm] = Lam_dfm
        P0_dfm = _KF._compute_unconditional_covariance(T_dfm_mat, Q_dfm, sd_dfm)
        mu_dfm, P_dfm_or = _stacked_gaussian_oracle(Matrix(permutedims(Y_dfm)), Z_dfm, T_dfm_mat, Q_dfm, Se_dfm, P0_dfm)
        @test vec(permutedims(a_sm_dfm)) ≈ mu_dfm atol=1e-10
        for t in 1:T_dfm
            idx_t = ((t - 1) * sd_dfm + 1):(t * sd_dfm)
            @test P_sm_dfm[t, :, :] ≈ P_dfm_or[idx_t, idx_t] atol=1e-10
        end

        # Nowcast smoother with NaN missingness on diag-H N > state_dim
        y_nc = Matrix(permutedims(Y_dfm))
        y_nc[[2, 5, 9], 3] .= NaN
        y_nc[:, 6] .= NaN
        x_nc, P_nc, PP_nc, _ = _KF._kalman_smoother_missing(y_nc, T_dfm_mat, Z_dfm, Q_dfm, Se_dfm, zeros(sd_dfm), P0_dfm)
        mu_nc, P_nc_or = _stacked_gaussian_oracle(y_nc, Z_dfm, T_dfm_mat, Q_dfm, Se_dfm, P0_dfm)
        @test vec(x_nc) ≈ mu_nc atol=1e-10
        @test all(isfinite, PP_nc)
    end

    # =========================================================================
    # 2. #1080 part 3 _solve_dare Householder lmul! on Van Dooren extended pencil
    # =========================================================================
    @testset "#1080 part 3 _solve_dare Van Dooren Householder lmul!" begin
        rng = Xoshiro(108003)
        n, m = 4, 2
        M = randn(rng, n, n)
        A = 0.75 * M / maximum(abs, eigvals(M))
        C = [1.0 0.2 0.0 -0.1; 0.0 0.5 1.0 0.3]
        Q = Matrix{Float64}(I, n, n) * 0.4
        R_zero = zeros(m, m)   # singular R forces Van Dooren extended pencil (r_eff == m)
        P, K, F_inn, res = _KF._solve_dare(A, Q, C, R_zero)
        @test res < 1e-12
        @test minimum(eigvals(Symmetric(P))) >= -1e-12
        @test maximum(abs, eigvals(A - K * C)) < 1.0
        @test F_inn ≈ C * P * C' + R_zero atol=1e-12

        # Ill-conditioned tiny R triggering Van Dooren branch with nonzero S
        R_ill = [1e-14 0.0; 0.0 1.0]
        S_corr = [0.0 0.1; 0.0 -0.05; 0.0 0.08; 0.0 0.02]
        P2, K2, _, res2 = _KF._solve_dare(A, Q, C, R_ill; S=S_corr)
        @test res2 < 1e-11
        @test minimum(eigvals(Symmetric(P2))) >= -1e-11
        @test maximum(abs, eigvals(A - K2 * C)) < 1.0
    end

    # =========================================================================
    # 3. #1072 part 1 & #1074 part 1 FAVAR FFBS (exact p >= 2 posterior + speedup)
    # =========================================================================
    @testset "#1072 & #1074 FAVAR FFBS exact posterior for p = 2 and p = 3" begin
        for p_lag in (2, 3)
            rng = Xoshiro(107200 + p_lag)
            r = 2
            N = 18
            T_obs = 8
            sd = r * p_lag
            A_lags = p_lag == 2 ?
                [[0.45 0.10; -0.05 0.40], [0.25 -0.08; 0.12 0.22]] :
                [[0.35 0.08; -0.04 0.30], [0.22 -0.06; 0.10 0.20], [0.15 0.05; -0.07 0.14]]
            Sigma_eta = [0.30 0.06; 0.06 0.25]
            Lambda = randn(rng, N, r)
            Lambda[1:r, 1:r] = Matrix{Float64}(I, r, r)
            sigma2_e = 0.2 .+ 0.5 .* rand(rng, N)
            drift = 0.15 .* randn(rng, T_obs, r)
            X_obs = randn(rng, T_obs, N)

            # Build exact companion stacked-Gaussian oracle
            T_mat = zeros(sd, sd)
            for l in 1:p_lag
                T_mat[1:r, ((l - 1) * r + 1):(l * r)] = A_lags[l]
            end
            T_mat[(r + 1):sd, 1:(sd - r)] = Matrix{Float64}(I, sd - r, sd - r)
            Q = zeros(sd, sd)
            Q[1:r, 1:r] = Sigma_eta
            Z = zeros(N, sd)
            Z[:, 1:r] = Lambda
            H = Matrix(Diagonal(sigma2_e))
            P0 = _KF._compute_unconditional_covariance(T_mat, Q, sd)
            drift_full = zeros(sd, T_obs)
            drift_full[1:r, :] = permutedims(drift)

            mu_full, P_full = _stacked_gaussian_oracle(Matrix(permutedims(X_obs)), Z, T_mat, Q, H, P0;
                                                       drift=drift_full)
            # Extract top-r factor indices from stacked companion vector
            f_idx = Int[]
            for t in 1:T_obs
                append!(f_idx, ((t - 1) * sd + 1):((t - 1) * sd + r))
            end
            mu_F_oracle = mu_full[f_idx]
            P_F_oracle = P_full[f_idx, f_idx]

            S_mc = 2500
            draws = Matrix{Float64}(undef, r * T_obs, S_mc)
            for s in 1:S_mc
                F_s = _KF._favar_ffbs(X_obs, Lambda, A_lags, Sigma_eta, sigma2_e, r, p_lag, drift, rng)
                draws[:, s] = vec(permutedims(F_s))
            end
            mc_mean = vec(mean(draws; dims=2))
            mc_cov = cov(draws; dims=2)
            @test maximum(abs, mc_mean - mu_F_oracle) < 0.08
            @test maximum(abs, mc_cov - P_F_oracle) < 0.08

            # Also verify banded precision-matrix fallback matches the exact same oracle
            inv_s2 = 1.0 ./ sigma2_e
            Lam_inve = Lambda .* inv_s2
            M_obs = Matrix(0.5 * (Lambda' * Lam_inve + (Lambda' * Lam_inve)'))
            draws_prec = Matrix{Float64}(undef, r * T_obs, S_mc)
            for s in 1:S_mc
                F_s = _KF._favar_precision_sample(X_obs, Lam_inve, M_obs, A_lags,
                                                  Sigma_eta, P0, r, p_lag, drift, rng)
                draws_prec[:, s] = vec(permutedims(F_s))
            end
            @test maximum(abs, vec(mean(draws_prec; dims=2)) - mu_F_oracle) < 0.08
            @test maximum(abs, cov(draws_prec; dims=2) - P_F_oracle) < 0.08
        end

        # Rank-deficient and zero-loading edge cases
        rng = Xoshiro(107299)
        F_zero = _KF._favar_ffbs(zeros(12, 5), zeros(5, 2), [[0.5 0.0; 0.0 0.5]],
                                 0.1 * Matrix{Float64}(I, 2, 2), ones(5), 2, 1,
                                 fill(1.0, 12, 2), rng)
        @test size(F_zero) == (12, 2) && all(isfinite, F_zero)
    end

    # =========================================================================
    # 4. #1072 part 2 Leverage SV FFBS (Omori et al. 2007 bivariate mixture)
    # =========================================================================
    @testset "#1072 part 2 Omori et al. (2007) exact bivariate mixture SV FFBS" begin
        rng = Xoshiro(107202)
        n = 10
        mu = -0.8
        phi = 0.90
        sigma_eta = 0.30
        rho = -0.70
        y = randn(rng, n)
        y_star = log.(y .^ 2 .+ 1e-5)
        s = rand(rng, 1:10, n)

        # 1. Exact parity with standard _ksc_ffbs when rho = 0
        h_std = _KF._ksc_ffbs(y_star, s, mu, phi, sigma_eta, Xoshiro(999))
        h_lev0 = _KF._ksc_ffbs_leverage(y_star, y, s, mu, phi, sigma_eta, 0.0, Xoshiro(999))
        @test h_lev0 ≈ h_std atol=1e-12

        # 2. Exact stacked-Gaussian posterior oracle for Omori et al. (2007) bivariate mixture at rho = -0.7
        # Conditional on s and d_t = sign(y_t):
        #   y*_t - m_{s_t} = h_t + δ_t,                      δ_t ~ N(0, v_{s_t}²)
        #   h_{t+1} = μ(1-φ) + α_t + φ h_t + β_t δ_t + σ_η√(1-ρ²) u_t
        # Joint precision of h_{1:n} from log p(h_1) + ∑ log p(y*_t | h_t) + ∑ log p(h_{t+1} | h_t, y*_t)
        P1_prior = sigma_eta^2 / (1.0 - phi^2)
        s2_cond = sigma_eta^2 * (1.0 - rho^2)
        K_prec = zeros(n, n)
        rhs = zeros(n)
        K_prec[1, 1] += 1.0 / P1_prior
        rhs[1] += mu / P1_prior
        for t in 1:n
            st = s[t]
            m_st = _KF._KSC_MEANS[st]
            v_st = _KF._KSC_VARIANCES[st]
            # Observation likelihood: y*_t - m_st ~ N(h_t, v_st)
            K_prec[t, t] += 1.0 / v_st
            rhs[t] += (y_star[t] - m_st) / v_st
            if t < n
                d_t = y[t] >= 0.0 ? 1.0 : -1.0
                sc = d_t * rho * sigma_eta * exp(m_st / 2)
                alpha_t = sc * _KF._OMORI_A[st]
                beta_t = sc * _KF._OMORI_B[st]
                phi_eff = phi - beta_t
                c_eff = mu * (1.0 - phi) + alpha_t + beta_t * (y_star[t] - m_st)
                # Transition: h_{t+1} - phi_eff * h_t = c_eff + N(0, s2_cond)
                inv_q = 1.0 / s2_cond
                K_prec[t + 1, t + 1] += inv_q
                K_prec[t, t] += inv_q * phi_eff^2
                K_prec[t, t + 1] -= inv_q * phi_eff
                K_prec[t + 1, t] -= inv_q * phi_eff
                rhs[t + 1] += inv_q * c_eff
                rhs[t] -= inv_q * phi_eff * c_eff
            end
        end
        P_oracle = inv(Symmetric(K_prec))
        mu_oracle = P_oracle * rhs

        S_mc = 3000
        draws = Matrix{Float64}(undef, n, S_mc)
        for draw in 1:S_mc
            draws[:, draw] = _KF._ksc_ffbs_leverage(y_star, y, s, mu, phi, sigma_eta, rho, rng)
        end
        @test maximum(abs, vec(mean(draws; dims=2)) - mu_oracle) < 0.08
        @test maximum(abs, cov(draws; dims=2) - P_oracle) < 0.08

        # 3. Indicator draw parity at rho = 0
        h_ref = fill(-0.5, n)
        s1 = Vector{Int}(undef, n); lp1 = Vector{Float64}(undef, 10)
        s2 = Vector{Int}(undef, n); lp2 = Vector{Float64}(undef, 10)
        _KF._ksc_draw_indicators!(s1, lp1, y_star, h_ref, Xoshiro(777))
        _KF._ksc_draw_indicators_leverage!(s2, lp2, y_star, y, h_ref, mu, phi, sigma_eta, 0.0, Xoshiro(777))
        @test s1 == s2
    end

    # =========================================================================
    # 5. #1074 TVP-VAR FFBS, ARMA Chandrasekhar MLE, StateSpace O(1) forecast
    # =========================================================================
    @testset "#1074 part 2 TVP-VAR FFBS exact posterior & workspace reuse" begin
        rng = Xoshiro(107402)
        T_eff, k, m = 8, 3, 2
        Xt = [randn(rng, m, k) for _ in 1:T_eff]
        Rt = [let B = randn(rng, m, m); Matrix(Symmetric(0.2 * B * B' + 0.1 * I)) end for _ in 1:T_eff]
        Q = [0.08 0.01 0.0; 0.01 0.06 -0.01; 0.0 -0.01 0.05]
        b0 = [0.2, -0.1, 0.3]
        P0 = 0.5 * Matrix{Float64}(I, k, k)
        y = randn(rng, T_eff, m)

        # Exact precision oracle for random-walk state b_t = b_{t-1} + v_t
        N_b = T_eff * k
        K_prec = zeros(N_b, N_b)
        rhs = zeros(N_b)
        P1_inv = inv(Symmetric(P0 + Q))
        K_prec[1:k, 1:k] += P1_inv
        rhs[1:k] += P1_inv * b0
        Qinv = inv(Symmetric(Q))
        for t in 1:T_eff
            idx = ((t - 1) * k + 1):(t * k)
            Rinv = inv(Symmetric(Rt[t]))
            K_prec[idx, idx] += Xt[t]' * Rinv * Xt[t]
            rhs[idx] += Xt[t]' * (Rinv * y[t, :])
            if t < T_eff
                idx2 = (t * k + 1):((t + 1) * k)
                K_prec[idx, idx] += Qinv
                K_prec[idx2, idx2] += Qinv
                K_prec[idx, idx2] -= Qinv
                K_prec[idx2, idx] -= Qinv
            end
        end
        P_oracle = inv(Symmetric(K_prec))
        mu_oracle = P_oracle * rhs

        ws = _KF._TVPFFBSWorkspace{Float64}(T_eff, k, m)
        # Workspace reuse produces bit-identical output to standalone allocation
        p1 = _KF._tvp_ffbs_rw(y, Xt, Rt, Q, b0, P0, Xoshiro(321))
        p2 = _KF._tvp_ffbs_rw(y, Xt, Rt, Q, b0, P0, Xoshiro(321); ws=ws)
        @test p1 == p2

        S_mc = 2500
        draws = Matrix{Float64}(undef, N_b, S_mc)
        for s in 1:S_mc
            path = _KF._tvp_ffbs_rw(y, Xt, Rt, Q, b0, P0, rng; ws=ws)
            draws[:, s] = vec(permutedims(path))
        end
        @test maximum(abs, vec(mean(draws; dims=2)) - mu_oracle) < 0.07
        @test maximum(abs, cov(draws; dims=2) - P_oracle) < 0.07

        # _tvp_sv_ffbs! workspace reuse & positive variance
        y_sv = randn(rng, 25)
        s_sv = rand(rng, 1:10, 25)
        h_out1 = zeros(25); hf1 = zeros(25); Pf1 = zeros(25)
        h_out2 = zeros(25); hf2 = zeros(25); Pf2 = zeros(25); Pp2 = zeros(25)
        _KF._tvp_sv_ffbs!(h_out1, hf1, Pf1, y_sv, s_sv, 0.04, -1.0, 4.0, Xoshiro(444))
        _KF._tvp_sv_ffbs!(h_out2, hf2, Pf2, y_sv, s_sv, 0.04, -1.0, 4.0, Xoshiro(444); P_pred_store=Pp2)
        @test h_out1 == h_out2
        @test all(isfinite, h_out2)
    end

    @testset "#1074 part 3 ARMA Chandrasekhar _arma_loglik exact parity" begin
        rng = Xoshiro(107403)
        y = zeros(200)
        for t in 2:200
            y[t] = 0.5 * y[t - 1] + randn(rng)
        end
        cases = [
            (0.1, Float64[], Float64[], 1.2),                   # white noise
            (0.0, [0.75], Float64[], 0.9),                      # AR(1)
            (0.2, [0.4, -0.25, 0.15], Float64[], 1.1),          # AR(3)
            (-0.1, Float64[], [0.5], 0.8),                      # MA(1)
            (0.05, Float64[], [0.4, -0.2, 0.15], 1.3),          # MA(3)
            (0.1, [0.6], [0.35], 1.0),                          # ARMA(1,1)
            (-0.05, [0.5, -0.2], [0.3, 0.15], 0.85),            # ARMA(2,2)
            (0.0, [0.3, 0.2, -0.15], [0.4], 0.95),              # ARMA(3,1)
            (0.0, [0.45], [0.3, -0.2, 0.1], 1.05),              # ARMA(1,3)
            (0.0, [0.4], [0.0, 0.5], 1.0),                      # sparse MA lag (tests freeze guard)
        ]
        for (c, phi, theta, sigma2) in cases
            ll_fast = _KF._arma_loglik(y, c, phi, theta, sigma2)
            ll_ref, _, _ = _KF._kalman_filter_arma(y, c, phi, theta, sigma2)
            @test ll_fast ≈ ll_ref rtol=1e-11
        end
    end

    @testset "#1074 part 4 StateSpaceModel O(1) correlated forecast with partial & all-NaN terminal obs" begin
        rng = Xoshiro(107404)
        ns, no, r_s, T_f, h_f = 3, 2, 2, 20, 4
        Z = [1.0 0.2 0.0; 0.0 1.0 -0.3]
        Tt = [0.65 0.1 0.0; 0.0 0.55 0.1; -0.05 0.0 0.45]
        R = [1.0 0.0; 0.4 1.0; 0.0 0.6]
        B = randn(rng, r_s + no, r_s + no)
        Sig = B * B' / 4 + 0.1 * I
        Q = Sig[1:r_s, 1:r_s]
        G = Sig[1:r_s, (r_s + 1):end]
        H = Sig[(r_s + 1):end, (r_s + 1):end]
        d = [0.05, -0.03]; c = [0.1, -0.05, 0.02]
        a1 = [0.2, -0.1, 0.05]; P1 = [0.8 0.1 0.0; 0.1 0.6 0.05; 0.0 0.05 0.5]
        y_base = randn(rng, T_f, no)

        for variant in (:complete, :partial_nan, :all_nan)
            y_v = copy(y_base)
            if variant === :partial_nan
                y_v[end, 1] = NaN
            elseif variant === :all_nan
                y_v[end, :] .= NaN
            end
            ss = StateSpaceModel(Z, H, Tt, Q; d=d, c=c, R=R, G=G, a1=a1, P1=P1)
            fit = estimate_statespace(y_v, ss)
            fc = forecast(fit, h_f)

            # Reference: T_f + 1 kernel pass
            ykern = hcat(Matrix(permutedims(y_v)), fill(NaN, no, 1))
            RQR = Matrix(Hermitian(R * Q * R'))
            G_kern = Matrix(R * G)
            st_ref = _KF.KalmanFilterStore{Float64}(ns, T_f + 1; innovations=false)
            _KF._kalman_filter!(st_ref, ykern, Z, Tt, RQR, Matrix(Hermitian(H));
                                d=d, b=c, a0=a1, P0=P1, scalar=false, predict_first=false, G=G_kern)
            @test fc.state[1, :] ≈ st_ref.a_pred[:, end] atol=1e-12
            @test fc.state_cov[:, :, 1] ≈ 0.5 * (st_ref.P_pred[:, :, end] + st_ref.P_pred[:, :, end]') atol=1e-12
        end
    end

    # =========================================================================
    # 6. #1078 DCC & BEKK MGARCH single Cholesky + ForwardDiff L-BFGS
    # =========================================================================
    @testset "#1078 DCC & BEKK single-Cholesky parity, ForwardDiff gradients & L-BFGS" begin
        rng = Xoshiro(107801)
        Tn, n = 600, 3
        Qbar_true = [1.0 0.4 -0.2; 0.4 1.0 0.3; -0.2 0.3 1.0]
        Q = copy(Qbar_true)
        Y = zeros(Tn, n)
        h = ones(n)
        for t in 1:Tn
            d_s = sqrt.(diag(Q))
            R_t = Q ./ (d_s * d_s'); R_t = 0.5 * (R_t + R_t')
            zt = cholesky(Symmetric(R_t)).L * randn(rng, n)
            e = sqrt.(h) .* zt
            Y[t, :] = e
            Q = 0.05 * Qbar_true + 0.05 * (zt * zt') + 0.90 * Q
            Q = 0.5 * (Q + Q')
            for i in 1:n
                h[i] = 0.03 + 0.08 * e[i]^2 + 0.89 * h[i]
            end
        end

        # DCC scalar NLL == -sum(contribs) and ForwardDiff == FD for both :none and :aielli
        z_std = Y ./ std(Y; dims=1)
        Qbar = _KF._uncentered_Q(z_std)
        for corr in (:none, :aielli)
            ab = [0.05, 0.90]
            nll_sc = _KF._dcc_neg_corr_loglik(ab, z_std, Qbar, corr)
            contribs = _KF._dcc_corr_contribs(ab, z_std, Qbar, corr)
            @test nll_sc ≈ -sum(contribs) rtol=1e-12

            f_dcc = th -> begin
                a_t, b_t = _KF._dcc_ab(th)
                _KF._dcc_neg_corr_loglik(a_t, b_t, z_std, Qbar, corr)
            end
            th0 = _KF._dcc_theta0(0.05, 0.90)
            @test ForwardDiff.gradient(f_dcc, th0) ≈ _fd_grad(f_dcc, th0) rtol=1e-5
        end

        # BEKK scalar NLL (zero 3D alloc) == -sum(_bekk_contribs) and ForwardDiff == FD
        resid = Y .- mean(Y; dims=1)
        Sigbar = Matrix(cov(resid; corrected=false))
        Sigbar = 0.5 * (Sigbar + Sigbar')
        for kind in (:scalar, :diagonal)
            nat = kind === :scalar ? [0.05, 0.90] : vcat(fill(0.22, n), fill(0.92, n))
            nll_sc = _KF._bekk_negloglik(nat, resid, Sigbar, kind, n)
            contribs = _KF._bekk_contribs(nat, resid, Sigbar, kind, n)
            @test nll_sc ≈ -sum(contribs) rtol=1e-12

            th0 = kind === :scalar ? _KF._dcc_theta0(0.05, 0.90) :
                  vcat(fill(_KF._dcc_theta0(0.05, 0.90)[1], n),
                       fill(_KF._dcc_theta0(0.05, 0.90)[2], n))
            f_bekk = th -> _KF._bekk_negloglik(
                kind === :scalar ? _KF._bekk_scalar_ab(th) : _KF._bekk_diag_ab(th, n),
                resid, Sigbar, kind, n)
            @test ForwardDiff.gradient(f_bekk, th0) ≈ _fd_grad(f_bekk, th0) rtol=1e-5
        end

        # End-to-end L-BFGS estimation convergence & validity
        m_dcc = estimate_dcc(Y)
        @test m_dcc.converged && m_dcc.params[1] >= 0 && m_dcc.params[2] >= 0 && sum(m_dcc.params) < 1
        m_cdcc = estimate_dcc(Y; correction=:aielli)
        @test m_cdcc.converged && sum(m_cdcc.params) < 1
        m_bs = estimate_bekk(Y; kind=:scalar)
        @test m_bs.converged && sum(m_bs.params) < 1
        m_bd = estimate_bekk(Y; kind=:diagonal)
        @test m_bd.converged && length(m_bd.params) == 2 * n && all(m_bd.params .>= 0)
    end

    # =========================================================================
    # 7. #1082 BVAR Inverse-Wishart from Cholesky & sampler caching
    # =========================================================================
    @testset "#1082 BVAR _draw_inverse_wishart_from_chol & sampler consistency" begin
        rng = Xoshiro(108201)
        n = 4
        nu = 25
        B_s = randn(rng, n, n)
        S = Matrix(Symmetric(B_s * B_s' + 2.0 * I))
        L_S = Matrix(_KF.safe_cholesky(S))
        A_buf = Matrix{Float64}(undef, n, n)
        Z_buf = Matrix{Float64}(undef, n, n)

        # Exact factor identity Z * Z' == Sigma, symmetric PD
        Sigma1, Z1 = _KF._draw_inverse_wishart_from_chol(nu, L_S, rng; A_buf=A_buf, Z_buf=Z_buf)
        @test Z1 * Z1' ≈ Sigma1 atol=1e-12
        @test Sigma1 ≈ Sigma1' atol=1e-13
        @test minimum(eigvals(Symmetric(Sigma1))) > 0

        # Exact theoretical mean E[IW(nu, S)] = S / (nu - n - 1)
        S_mc = 4000
        acc = zeros(n, n)
        for _ in 1:S_mc
            Sig_d, _ = _KF._draw_inverse_wishart_from_chol(nu, L_S, rng; A_buf=A_buf, Z_buf=Z_buf)
            acc .+= Sig_d
        end
        mean_mc = acc ./ S_mc
        mean_exact = S ./ (nu - n - 1)
        @test maximum(abs, mean_mc - mean_exact) / maximum(abs, mean_exact) < 0.05

        # Direct vs Gibbs BVAR posterior agreement & seed reproducibility
        Y_var = dgp_var(rng; A=[0.5 0.1; -0.05 0.4], B0=[1.0 0.0; 0.2 0.8], T=150).Y
        p_dir1 = estimate_bvar(Y_var, 1; n_draws=300, sampler=:direct, seed=1082)
        p_dir2 = estimate_bvar(Y_var, 1; n_draws=300, sampler=:direct, seed=1082)
        @test p_dir1.B_draws == p_dir2.B_draws
        @test p_dir1.Sigma_draws == p_dir2.Sigma_draws

        p_gib1 = estimate_bvar(Y_var, 1; n_draws=300, burnin=150, sampler=:gibbs, seed=1082)
        p_gib2 = estimate_bvar(Y_var, 1; n_draws=300, burnin=150, sampler=:gibbs, seed=1082)
        @test p_gib1.B_draws == p_gib2.B_draws
        @test p_gib1.Sigma_draws == p_gib2.Sigma_draws

        B_dir = dropdims(mean(p_dir1.B_draws; dims=1); dims=1)
        B_gib = dropdims(mean(p_gib1.B_draws; dims=1); dims=1)
        S_dir = dropdims(mean(p_dir1.Sigma_draws; dims=1); dims=1)
        S_gib = dropdims(mean(p_gib1.Sigma_draws; dims=1); dims=1)
        @test B_dir ≈ B_gib atol=0.05
        @test S_dir ≈ S_gib rtol=0.10 atol=0.08
    end
end
