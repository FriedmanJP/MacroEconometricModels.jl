# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using Statistics
using Distributions
using ForwardDiff
using MacroEconometricModels

const M = MacroEconometricModels

@testset "DSGE Estimation, Smoother, Kalman AD & Partitioning Fixes (#1063, #1065, #1066, #1067, #1072)" begin

    # =========================================================================
    # 1. #1065 part 1: smoother(sol::DSGESolution, ...) single SS subtraction
    # =========================================================================
    @testset "1. smoother(::DSGESolution) single steady-state subtraction (#1065)" begin
        econ_nz = @model SmootherNonZeroSS begin
            @parameters begin
                mu = 3.5
                rho = 0.75
                sigma = 0.1
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                (y[t] - mu) = rho * (y[t - 1] - mu) + eps[t]
            end
            @steady_state begin
                y = mu
            end
        end
        sol = solve(econ_nz, Perturbation(; order=1))
        @test sol.spec.steady_state[1] ≈ 3.5 atol=1e-10

        rng = Random.Xoshiro(10651)
        sim_data = simulate(sol, 60; rng=rng)  # T × 1 in levels around 3.5

        Z, d, H = M._build_observation_equation(sol.spec, [:y], nothing)
        ss = M._build_state_space(sol, Z, d, H)
        kf_ll = M._kalman_loglikelihood(ss, Matrix{Float64}(permutedims(sim_data)))

        sm_sol = smoother(sol, sim_data, [:y])
        sm_ss = smoother(ss, sim_data)

        # Log-likelihood must match _kalman_loglikelihood (no double subtraction of d!)
        @test sm_sol.log_likelihood ≈ kf_ll atol=1e-10
        @test sm_sol.log_likelihood ≈ sm_ss.log_likelihood atol=1e-12
        @test sm_sol.smoothed_states ≈ sm_ss.smoothed_states atol=1e-12
        # Smoothed state deviations must be centered near 0, NOT shifted by -3.5!
        @test abs(mean(sm_sol.smoothed_states[1, :])) < 0.5

        # Pre-linearized model with non-zero constant C_sol: _effective_obs_offset applied once
        econ_lin = @model SmootherLinConst linear=true begin
            @parameters c0 = 1.2 rho = 0.6
            @variables y
            @shocks eps
            @equations begin
                y[t] = c0 + rho * y[t - 1] + eps[t]
            end
        end
        sol_lin = solve(econ_lin)
        rng = Random.Xoshiro(10652)
        sim_lin = simulate(sol_lin, 50; rng=rng)
        Z_l, d_l, H_l = M._build_observation_equation(sol_lin.spec, [:y], nothing)
        d_l = M._effective_obs_offset(d_l, sol_lin.spec, sol_lin, [:y])
        ss_l = M._build_state_space(sol_lin, Z_l, d_l, H_l)
        kf_ll_l = M._kalman_loglikelihood(ss_l, Matrix{Float64}(permutedims(sim_lin)))
        sm_lin = smoother(sol_lin, sim_lin, [:y])
        @test sm_lin.log_likelihood ≈ kf_ll_l atol=1e-10
        @test abs(mean(sm_lin.smoothed_states[1, :])) < 1.0
    end

    # =========================================================================
    # 2. #1072 part 3: Durbin-Koopman disturbance smoother oracle verification
    # =========================================================================
    @testset "2. Durbin-Koopman disturbance smoother: singular P, H > 0, exact x0|T & NaN (#1072)" begin
        # 2a. Singular P_{t+1|t} (n_shocks = 1 < n_states = 3) with H > 0 and non-identity Q
        G1 = [0.8 0.0 0.0;
              1.2 0.0 0.0;
              0.4 0.0 0.0]
        R = reshape([0.2, 0.3, 0.1], 3, 1)
        Z = [0.0 1.0 0.0;
             0.0 0.0 1.0]
        d = [0.5, -0.2]
        H = [0.04 0.0; 0.0 0.09]
        Q = [2.25;;]
        ss = M.DSGEStateSpace{Float64}(G1, R, Z, d, H, Q)

        # Build exact joint Gaussian oracle for T = 8 periods:
        #   x_0 ~ N(0, P0), x_t = G1 x_{t-1} + R ε_t, y_t = Z x_t + d + u_t
        T_obs = 8
        P0 = M._dlyap(G1, R * Q * R')
        rng = Random.Xoshiro(10721)
        y_mat = zeros(T_obs, 2)
        x_sim = zeros(3)
        for t in 1:T_obs
            eps_t = sqrt(Q[1, 1]) * randn(rng, 1)
            x_sim = G1 * x_sim + R * eps_t
            y_mat[t, :] = Z * x_sim .+ d .+ sqrt.(diag(H)) .* randn(rng, 2)
        end

        # Helper computing exact joint Gaussian conditional mean & covariance for arbitrary observed mask
        function batch_gaussian_oracle(Y_Tn::Matrix{Float64})
            n_st = size(G1, 1)
            n_sh = size(R, 2)
            n_o = size(Z, 1)
            # Build linear map from stacked latent z = [x_0; ε_1; ...; ε_T] to x_{1:T}
            dim_z = n_st + T_obs * n_sh
            Sig_z = zeros(dim_z, dim_z)
            Sig_z[1:n_st, 1:n_st] = P0
            for t in 1:T_obs
                sl = (n_st + (t - 1) * n_sh + 1):(n_st + t * n_sh)
                Sig_z[sl, sl] = Q
            end
            M_x = zeros(T_obs * n_st, dim_z)
            for t in 1:T_obs
                row_t = ((t - 1) * n_st + 1):(t * n_st)
                M_x[row_t, 1:n_st] = G1^t
                for s in 1:t
                    sl = (n_st + (s - 1) * n_sh + 1):(n_st + s * n_sh)
                    M_x[row_t, sl] = (G1^(t - s)) * R
                end
            end
            # Select finite observations
            obs_rows = Int[]
            y_obs = Float64[]
            M_y_rows = Matrix{Float64}[]
            H_diag = Float64[]
            for t in 1:T_obs, i in 1:n_o
                if !isnan(Y_Tn[t, i])
                    row_t = ((t - 1) * n_st + 1):(t * n_st)
                    push!(M_y_rows, Z[i:i, :] * M_x[row_t, :])
                    push!(y_obs, Y_Tn[t, i] - d[i])
                    push!(H_diag, H[i, i])
                end
            end
            M_y = reduce(vcat, M_y_rows)
            Sig_yy = M_y * Sig_z * M_y' + Diagonal(H_diag)
            # Exact MMSE E[z | Y] and Var(z | Y)
            gain_z = (Sig_z * M_y') / Sig_yy
            z_hat = gain_z * y_obs
            Sig_z_post = Sig_z - gain_z * M_y * Sig_z
            x_hat = reshape(M_x * z_hat, n_st, T_obs)
            eps_hat = reshape(z_hat[(n_st + 1):end], n_sh, T_obs)
            P_hat = zeros(n_st, n_st, T_obs)
            for t in 1:T_obs
                row_t = ((t - 1) * n_st + 1):(t * n_st)
                P_hat[:, :, t] = M_x[row_t, :] * Sig_z_post * M_x[row_t, :]'
            end
            return x_hat, P_hat, eps_hat
        end

        # Full observations oracle check
        sm_full = smoother(ss, y_mat)
        x_ora, P_ora, eps_ora = batch_gaussian_oracle(y_mat)
        @test sm_full.smoothed_states ≈ x_ora atol=1e-10
        @test sm_full.smoothed_covariances ≈ P_ora atol=1e-10
        @test sm_full.smoothed_shocks ≈ eps_ora atol=1e-10

        # State transition consistency for all t >= 2
        for t in 2:T_obs
            @test sm_full.smoothed_states[:, t] ≈
                  G1 * sm_full.smoothed_states[:, t - 1] + R * sm_full.smoothed_shocks[:, t] atol=1e-10
        end

        # Terminal identity: smoothed == filtered at t = T_obs
        @test sm_full.smoothed_states[:, T_obs] ≈ sm_full.filtered_states[:, T_obs] atol=1e-12
        @test sm_full.smoothed_covariances[:, :, T_obs] ≈ sm_full.filtered_covariances[:, :, T_obs] atol=1e-12

        # Partial-NaN and all-NaN periods oracle check
        y_nan = copy(y_mat)
        y_nan[3, 1] = NaN        # partial missing at t = 3
        y_nan[5, 1] = NaN
        y_nan[5, 2] = NaN        # all missing at t = 5
        y_nan[T_obs, 2] = NaN    # partial missing at terminal period
        sm_nan = smoother(ss, y_nan)
        x_ora_n, P_ora_n, eps_ora_n = batch_gaussian_oracle(y_nan)
        @test sm_nan.smoothed_states ≈ x_ora_n atol=1e-10
        @test sm_nan.smoothed_covariances ≈ P_ora_n atol=1e-10
        @test sm_nan.smoothed_shocks ≈ eps_ora_n atol=1e-10

        # 2b. Exact t = 1 MMSE shock on scalar AR(1) with H = 0: E[ε_1 | y_1] = (1 - ρ²) y_1
        rho_s = 0.8
        ss_ar = M.DSGEStateSpace{Float64}([rho_s;;], [1.0;;], [1.0;;], [0.0], [0.0;;], [1.0;;])
        y_ar = reshape([2.0, 2.5, 1.8, 1.0], 4, 1)
        sm_ar = smoother(ss_ar, y_ar)
        @test sm_ar.smoothed_shocks[1, 1] ≈ (1.0 - rho_s^2) * y_ar[1, 1] atol=1e-12
        for t in 2:4
            @test sm_ar.smoothed_shocks[1, t] ≈ y_ar[t, 1] - rho_s * y_ar[t - 1, 1] atol=1e-12
        end
    end

    # =========================================================================
    # 3. #1066: Single-Schur Lyapunov/Sylvester, sparse AD, minimal Kalman & Chandrasekhar
    # =========================================================================
    @testset "3. Single-Schur _dlyap_generic, real Bartels-Stewart Sylvester & sparse AD (#1066)" begin
        # 3a. _dlyap_generic with complex conjugate eigenvalues (2×2 real Schur blocks!)
        function lyap_test_fn(th)
            r = th[1]
            om = th[2]
            s = th[3]
            A = [r * cos(om)  -r * sin(om)  0.1          0.0;
                 r * sin(om)   r * cos(om)  0.0          0.05;
                 0.0           0.0          0.6 * r      0.0;
                 0.0           0.0          0.2          0.4 * r]
            Qm = [s^2       0.1 * s^2  0.0    0.0;
                  0.1 * s^2 1.2 * s^2  0.0    0.0;
                  0.0       0.0        0.5    0.05;
                  0.0       0.0        0.05   0.8]
            return vec(M._dlyap_generic(A, Qm))
        end
        th_l = [0.75, 0.6, 0.3]
        J_ad = ForwardDiff.jacobian(lyap_test_fn, th_l)
        eps_fd = 1e-6
        J_fd = zeros(length(lyap_test_fn(th_l)), length(th_l))
        for j in 1:length(th_l)
            tp = copy(th_l); tp[j] += eps_fd
            tm = copy(th_l); tm[j] -= eps_fd
            J_fd[:, j] = (lyap_test_fn(tp) - lyap_test_fn(tm)) ./ (2 * eps_fd)
        end
        @test J_ad ≈ J_fd rtol=1e-6 atol=1e-8

        # 3b. Real Bartels-Stewart _sylvester_general_factors with 2×2 Schur blocks in both A and G1
        rng = Random.Xoshiro(10661)
        P_s = Matrix{Float64}(I, 5, 5) + 0.2 * randn(rng, 5, 5)
        F_l = [0.3 -0.4 0.1 0.0 0.0;
               0.4  0.3 0.0 0.1 0.0;
               0.0  0.0 0.2 -0.25 0.05;
               0.0  0.0 0.25 0.2  0.0;
               0.05 0.0 0.0  0.0  0.4]
        G1_s = [0.5 -0.35 0.0 0.0 0.0;
                0.35 0.5  0.1 0.0 0.0;
                0.0  0.0  0.6 0.0 0.0;
                0.0  0.0  0.1 0.4 -0.3;
                0.0  0.0  0.0 0.3  0.4]
        fac = M._sylvester_general_factors(P_s, F_l, G1_s)
        for _ in 1:3
            R_s = randn(rng, 5, 5)
            X_s = M._solve_sylvester_general_factored(fac, R_s)
            @test norm(P_s * X_s + F_l * X_s * G1_s - R_s) < 1e-11
        end

        # 3c. Minimal state reduction, BLAS triangular solves, Riccati freeze & Chandrasekhar parity
        nk_econ = @model KalmanPerfNK begin
            @parameters begin
                beta = 0.99
                kappa = 0.15
                phi_pi = 1.5
                rho_a = 0.8
                sigma_a = 0.01
            end
            @variables y, pi, r, a
            @shocks eps_a ~ Normal(0, sigma_a)
            @equations begin
                :is     => y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t]
                :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t]
                :taylor => r[t] = phi_pi * pi[t]
                :tfp    => a[t] = rho_a * a[t - 1] + eps_a[t]
            end
        end
        sol_nk = solve(nk_econ, Perturbation(; order=1))
        Z_nk, d_nk, H_nk = M._build_observation_equation(sol_nk.spec, [:y, :pi], [0.005, 0.005])
        ss_nk = M._build_state_space(sol_nk, Z_nk, d_nk, H_nk)
        ss_red = M._reduce_state_space_minimal(ss_nk)
        # Only `a` appears with a lag -> minimal state space shrinks from 4 states to 1!
        @test size(ss_red.G1, 1) == 1

        rng = Random.Xoshiro(10662)
        sim_nk = simulate(sol_nk, 80; rng=rng)
        data_nk = Matrix{Float64}(permutedims(sim_nk[:, [1, 2]]))
        ll_full = M._kalman_loglikelihood(ss_nk, data_nk; reduce_state=false)
        ll_red = M._kalman_loglikelihood(ss_nk, data_nk; reduce_state=true)
        ll_cached = M._kalman_loglikelihood(ss_nk, data_nk; is_stationary=true, reduce_state=true)
        @test ll_red ≈ ll_full atol=1e-12
        @test ll_cached ≈ ll_full atol=1e-12

        # Large system (n_states = 20 > _KALMAN_SMALL_DIM = 16): BLAS path + Riccati freeze + Chandrasekhar
        n_big = 20
        n_obs_big = 3
        rng = Random.Xoshiro(10663)
        M_rand = randn(rng, n_big, n_big)
        G1_big = 0.75 .* M_rand ./ maximum(abs, eigvals(M_rand))
        R_big = 0.1 * randn(rng, n_big, 4)
        Z_big = randn(rng, n_obs_big, n_big)
        d_big = zeros(n_obs_big)
        H_big = Matrix{Float64}(0.05 * I, n_obs_big, n_obs_big)
        Q_big = Matrix{Float64}(I, 4, 4)
        ss_big = M.DSGEStateSpace{Float64}(G1_big, R_big, Z_big, d_big, H_big, Q_big)

        T_big = 120
        Y_big = zeros(n_obs_big, T_big)
        xb = zeros(n_big)
        for t in 1:T_big
            xb = G1_big * xb + R_big * randn(rng, 4)
            Y_big[:, t] = Z_big * xb + sqrt(0.05) * randn(rng, n_obs_big)
        end
        ll_blas = M._kalman_loglikelihood(ss_big, Y_big; reduce_state=false, chandrasekhar=false)
        ll_chan = M._kalman_loglikelihood(ss_big, Y_big; reduce_state=false, chandrasekhar=true)
        @test ll_chan ≈ ll_blas atol=1e-10

        # Dual Cholesky Kalman path (_kalman_loglikelihood_generic) with and without NaN
        Y_nk_nan = copy(data_nk)
        Y_nk_nan[1, 10] = NaN
        Y_nk_nan[1, 20] = NaN
        Y_nk_nan[2, 20] = NaN
        obs_nk = @observe NKObs1066 begin
            @parameters sigma_me = 0.005
            y_obs[t] ~ y[t] + Normal(0, sigma_me)
            pi_obs[t] ~ pi[t] + Normal(0, sigma_me)
        end
        prob_nk_nan = EstimationProblem(nk_econ, obs_nk, Matrix{Float64}(Y_nk_nan');
                                        param_names=[:kappa, :rho_a, :sigma_a, :sigma_me])
        pl_nk = PartitionedLikelihood(prob_nk_nan)
        th_nk = [0.15, 0.8, 0.01, 0.005]
        g_ad = ForwardDiff.gradient(th -> pl_nk(th), th_nk)
        @test all(isfinite, g_ad)
        g_fd = Float64[]
        for j in 1:4
            h = 1e-6 * max(1.0, abs(th_nk[j]))
            tp = copy(th_nk); tp[j] += h
            tm = copy(th_nk); tm[j] -= h
            push!(g_fd, (pl_nk(tp) - pl_nk(tm)) / (2h))
        end
        @test g_ad ≈ g_fd rtol=1e-4

        # estimate_mode uses threaded FD of exact AD gradient (no triple-nested Dual)
        prob_nk_mode = EstimationProblem(nk_econ, obs_nk, Matrix{Float64}(data_nk');
                                         priors=@priors begin
                                             rho_a ~ BetaMS(0.75, 0.1)
                                             sigma_a ~ InvGamma1MS(0.01, 0.02)
                                         end)
        pm_nk = estimate_mode(prob_nk_mode; max_iter=100)
        @test pm_nk isa PosteriorMode{Float64}
        @test all(isfinite, pm_nk.hessian)
        @test isfinite(pm_nk.laplace_log_ml)
    end

    # =========================================================================
    # 4. #1063 & #1065 part 2: Euler GMM fast path, SMM AD + burn-in, valid HAC/sandwich GMM
    # =========================================================================
    @testset "4. Euler GMM TapeKernel, SMM AD & valid HAC/sandwich GMM (#1063, #1065)" begin
        # 4a. Legacy Euler GMM TapeKernel fast path
        rng = Random.Xoshiro(10631)
        T_e = 250
        y_e = zeros(T_e)
        for t in 2:T_e
            y_e[t] = 0.7 * y_e[t - 1] + 0.1 * randn(rng)
        end
        spec_e = @model EulerFastAR begin
            @parameters rho = 0.5
            @variables y
            @shocks eps
            @equations begin
                y[t] = rho * y[t - 1] + 0.1 * eps[t]
            end
        end
        est_e = M._suppress_warnings() do
            estimate_dsge(spec_e, reshape(y_e, :, 1), [:rho];
                          method=:euler_gmm, n_lags_instruments=3)
        end
        @test est_e isa DSGEEstimation{Float64}
        @test abs(est_e.theta[1] - 0.7) < 0.15

        # 4b. _sample_autocov_contributions matches _sample_autocov_moments identically
        rng = Random.Xoshiro(10632)
        Y_c = randn(rng, 2, 100)
        m_c = M._sample_autocov_moments(Y_c, 2)
        H_c = M._sample_autocov_contributions(Y_c, 2)
        @test size(H_c) == (100, length(m_c))
        @test vec(mean(H_c; dims=1)) ≈ m_c atol=1e-12

        # 4c. AnalyticalGMM sandwich VCV scale invariance & valid χ² J-stat policy (#1065)
        ar_e = @model GMMScaleAR begin
            @parameters begin
                rho = 0.7
                sigma = 0.1
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t - 1] + eps[t]
            end
        end
        rng = Random.Xoshiro(10633)
        T_g = 300
        yg = zeros(T_g)
        for t in 2:T_g
            yg[t] = 0.7 * yg[t - 1] + 0.1 * randn(rng)
        end
        prob_g1 = EstimationProblem(ar_e, [:y], reshape(yg, :, 1); param_names=[:rho, :sigma])
        # Identity weighting: valid sandwich VCV, NaN J-stat (non-efficient W = I)
        res_id = estimate(prob_g1, AnalyticalGMM(; n_lags=3, weighting=:identity, max_iter=100))
        @test res_id isa DSGEEstimation{Float64}
        @test all(isfinite, res_id.vcov) && res_id.vcov[1, 1] > 0 && res_id.vcov[2, 2] > 0
        @test isnan(res_id.J_stat) && isnan(res_id.J_pvalue)

        # Two-step efficient weighting: valid finite χ² J-stat & J-pvalue (m_dim = 4 > d = 2)
        res_2s = estimate(prob_g1, AnalyticalGMM(; n_lags=3, weighting=:two_step, max_iter=100))
        @test all(isfinite, res_2s.vcov) && res_2s.vcov[1, 1] > 0
        @test isfinite(res_2s.J_stat) && res_2s.J_stat >= 0.0
        @test isfinite(res_2s.J_pvalue) && 0.0 <= res_2s.J_pvalue <= 1.0

        # Scale invariance of sandwich VCV for rho when data is rescaled by c = 10
        ar_e10 = @model GMMScaleAR10 begin
            @parameters begin
                rho = 0.7
                sigma = 1.0
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t - 1] + eps[t]
            end
        end
        prob_g10 = EstimationProblem(ar_e10, [:y], reshape(10.0 .* yg, :, 1); param_names=[:rho, :sigma])
        res_id10 = estimate(prob_g10, AnalyticalGMM(; n_lags=3, weighting=:identity, max_iter=100))
        @test res_id10.vcov[1, 1] ≈ res_id.vcov[1, 1] rtol=0.05

        # 4d. EstimationProblem SMM with L-BFGS exact AD, stationary init / burn, & two-step weighting
        rng = Random.Xoshiro(10634)
        res_smm = estimate(prob_g1, SMM(; n_sim=3, T_sim=120, n_lags=2, burn=40,
                                        weighting=:two_step, optimizer=:lbfgs, max_iter=60);
                           rng=rng)
        @test res_smm isa DSGEEstimation{Float64}
        @test all(isfinite, res_smm.theta)
        @test all(isfinite, res_smm.vcov) && res_smm.vcov[1, 1] > 0
        @test isfinite(res_smm.J_stat) && isfinite(res_smm.J_pvalue)
    end

    # =========================================================================
    # 5. #1067 & #1065 part 4: Lock-free PartitionedLikelihood, SMC blocks, HA cache & Economy DSGEVAR/SMC2
    # =========================================================================
    @testset "5. Lock-free PartitionedLikelihood, SMC blocks, Economy DSGEVAR/SMC2 & HA caching (#1067)" begin
        ar_p = @model PartPerfAR begin
            @parameters begin
                mu = 1.0
                rho = 0.7
                sigma = 0.1
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                (y[t] - mu) = rho * (y[t - 1] - mu) + eps[t]
            end
            @steady_state begin
                y = mu
            end
        end
        rng = Random.Xoshiro(10671)
        T_p = 60
        yp = zeros(T_p)
        yp[1] = 1.0
        for t in 2:T_p
            yp[t] = 1.0 + 0.7 * (yp[t - 1] - 1.0) + 0.1 * randn(rng)
        end
        obs_p = @observe PartObs begin
            @parameters sigma_me = 0.05
            y_obs[t] ~ y[t] + Normal(0, sigma_me)
        end
        pr_p = @priors begin
            rho ~ BetaMS(0.7, 0.1)
            sigma ~ InvGamma1MS(0.1, 0.05)
            sigma_me ~ InvGamma1MS(0.05, 0.03)
        end
        prob_p = EstimationProblem(ar_p, obs_p, reshape(yp, :, 1); priors=pr_p)

        # 5a. Partition-aligned SMC blocks separate structural (rho) from fast-path (sigma, sigma_me)
        strat, blks = M._prob_smc_partition_blocks(prob_p, 2)
        @test strat === :partitioned
        @test length(blks) == 2
        @test blks[1] == [1]      # rho (dyn)
        @test blks[2] == [2, 3]   # sigma (shock), sigma_me (obs)

        # Parallel lock-free slot calls produce identical results with zero contention
        pl_p = PartitionedLikelihood(prob_p; n_slots=4)
        th_base = [0.7, 0.1, 0.05]
        ll_ref = pl_p(th_base; slot=1)
        lls_par = Vector{Float64}(undef, 4)
        M._parallel_for(4) do w
            lls_par[w] = pl_p(th_base; slot=w)
        end
        @test all(v -> isapprox(v, ll_ref; atol=1e-12), lls_par)

        # SMC with n_blocks=2 uses partition-aligned blocking seamlessly
        rng = Random.Xoshiro(10672)
        res_smc_b = estimate(prob_p, SMC(; n_smc=24, n_mh_steps=1, n_blocks=2); rng=rng)
        @test res_smc_b isa BayesianDSGE{Float64}
        @test res_smc_b.spec === ar_p
        @test isfinite(res_smc_b.log_marginal_likelihood)

        # 5b. Economy DSGEVAR keeps Economy directly (no _CompiledSpec downgrade)
        prob_dv = EstimationProblem(ar_p, [:y], reshape(yp, :, 1);
                                    priors=@priors begin
                                        rho ~ BetaMS(0.7, 0.1)
                                        sigma ~ InvGamma1MS(0.1, 0.05)
                                    end)
        rng = Random.Xoshiro(10673)
        res_dv = estimate(prob_dv, DSGEVAR(; p=2, lambda=1.5, n_draws=20, burnin=10); rng=rng)
        @test res_dv isa DSGEVARPosterior{Float64}
        @test isfinite(res_dv.log_marginal_likelihood)

        # 5c. Economy SMC² keeps Economy directly (res.spec === ar_p, no _CompiledSpec downgrade)
        rng = Random.Xoshiro(10674)
        res_smc2 = estimate(prob_p, SMC2(; n_smc=16, n_particles=24, n_mh_steps=1, n_blocks=2); rng=rng)
        @test res_smc2 isa BayesianDSGE{Float64}
        @test res_smc2.spec === ar_p
        @test res_smc2.method === :smc2
        @test isfinite(res_smc2.log_marginal_likelihood)

        # 5d. HA parameter partitioning, SSJ HetBlock Jacobian cache hits & proposal=:mode
        @test !M._ha_param_affects_hh_ss(:rho_z)
        @test !M._ha_param_affects_hh_ss(:sigma_z)
        @test !M._ha_param_affects_hh_ss(:phi_pi)
        @test M._ha_param_affects_hh_ss(:beta)
        @test M._ha_param_affects_hh_ss(:alpha)
        @test M._ha_param_affects_hh_ss(:rho_e)

        # Compact Aiyagari/KS HA spec (n_a=30, 3 income states) where rho_z & sigma_z enter dZ
        spec_ks_sm = M._wrap_ha_spec(
            M.HouseholdSystem{Float64}(
                M.IndividualProblem{Float64}(M._crra_utility(2.0)..., 0.985, M._ks_budget, [0.0], nothing, 1),
                M._unit_mean_lognormal_income(0.95, 0.4, 3),
                HAGrid(; assets=(0.0, 200.0, 30), income_states=3, grid_type=:geometric),
                Pair{Symbol,Function}[:K => M._agg_var1],
                Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0, :rho_z => 0.9, :sigma_z => 0.007));
            params=[:alpha, :delta, :rho_z, :sigma_z],
            param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.9, :sigma_z => 0.007))
        ss_ks_sm = compute_steady_state(spec_ks_sm; max_iter=50, tol=1e-3)
        K_ss_sm = ss_ks_sm.aggregates[:K]
        rng = Random.Xoshiro(10675)
        y_ks = reshape(K_ss_sm .+ 0.05 .* randn(rng, 14), 1, :)
        hits = Threads.Atomic{Int}(0)
        ll_ha = M._build_ha_likelihood_fn(
            spec_ks_sm, [:rho_z, :sigma_z], y_ks, [:K], nothing, :ssj,
            (T_horizon=80, n_reduced=3, max_iter=50, tol=1e-3); cache_hits=hits)
        ll1 = ll_ha([0.85, 0.007])
        ll2 = ll_ha([0.92, 0.012])
        @test isfinite(ll1) && isfinite(ll2) && ll1 != ll2
        @test hits[] == 1  # second call reused cached (ss, cached_block_jacs)!

        # Verify cached evaluation matches a fresh uncached evaluation
        ll_ha_fresh = M._build_ha_likelihood_fn(
            spec_ks_sm, [:rho_z, :sigma_z], y_ks, [:K], nothing, :ssj,
            (T_horizon=80, n_reduced=3, max_iter=50, tol=1e-3))
        @test ll_ha_fresh([0.92, 0.012]) ≈ ll2 atol=1e-10

        # EstimationProblem HA partitioning skips SS solve when only rho_z/sigma_z move
        prob_ha = EstimationProblem(spec_ks_sm, [:K], Matrix{Float64}(y_ks');
                                    param_names=[:rho_z, :sigma_z], theta0=[0.85, 0.007],
                                    solver=SSJ(; T_horizon=80, n_reduced=3))
        @test isempty(prob_ha.partition.ss_idx)
        @test prob_ha.partition.dyn_idx == [1, 2]
        pl_ha = PartitionedLikelihood(prob_ha)
        ll_p1 = pl_ha([0.85, 0.007])
        ll_p2 = pl_ha([0.92, 0.012])
        @test isfinite(ll_p1) && isfinite(ll_p2) && ll_p1 != ll_p2
        @test pl_ha.ss_solves[] == 1

        # HA RWMH with proposal=:mode via public estimate_dsge_bayes
        spec_hug = M._huggett_example(; n_a=30, a_max=4.0)
        rng = Random.Xoshiro(10676)
        y_hug = reshape(0.01 .+ 0.003 .* randn(rng, 14), :, 1)
        res_ha_mode = estimate_dsge_bayes(
            spec_hug, y_hug, Dict(:sigma_z => 0.01);
            priors=Dict(:sigma_z => InvGamma1MS(0.01, 0.02)),
            method=:rwmh, proposal=:mode, observables=[:r],
            n_draws=6, burnin=2, ha_kwargs=(T_horizon=80, n_reduced=3),
            rng=rng)
        @test res_ha_mode isa BayesianDSGE{Float64}
        @test size(res_ha_mode.theta_draws) == (4, 1)
    end

    # =========================================================================
    # 6. #1086 & #1088: QZ thread cap, SMC slot=w reuse & zero-Distributed core guard
    # =========================================================================
    @testset "6. QZ thread cap, SMC slot=w reuse & zero-Distributed core guard (#1086, #1088)" begin
        # 6a. _default_qz_threads() honors ENV["MEM_QZ_MAX_THREADS"] and bounds to [1, nthreads]
        qz_t = M._default_qz_threads()
        @test 1 <= qz_t <= max(Threads.nthreads(), 1)
        @test withenv("MEM_QZ_MAX_THREADS" => "1") do
            M._default_qz_threads()
        end == 1
        @test withenv("MEM_QZ_MAX_THREADS" => "999") do
            M._default_qz_threads()
        end == max(Threads.nthreads(), 1)

        # 6b. _parallel_for max_threads validation and bounded execution
        @test_throws ArgumentError M._parallel_for(_ -> nothing, 4; max_threads=0)
        seen = zeros(Int, 12)
        M._parallel_for(12; max_threads=2) do k
            seen[k] = k * k
        end
        @test seen == [k * k for k in 1:12]
        out_map = M._parallel_map_backend(k -> k + 1, [1, 2, 3]; parallel=:threads, max_threads=1)
        @test out_map == [2, 3, 4]

        # 6c. SMC threads stable slot=w ∈ 1:nw into PartitionedLikelihood with zero slot=0 churn
        nk_s = @model SlotNK1086 begin
            @parameters β = 0.99 κ = 0.15 φ_π = 1.5 ρ_a = 0.80 σ_a = 0.015
            @variables y, pi, r, a
            @shocks eps_a ~ Normal(0, σ_a)
            @equations begin
                y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t]
                pi[t] = β * 𝔼[pi[t + 1]] + κ * y[t]
                r[t] = φ_π * pi[t]
                a[t] = ρ_a * a[t - 1] + eps_a[t]
            end
            @steady_state begin
                y = 0.0; pi = 0.0; r = 0.0; a = 0.0
            end
        end
        sol_s = solve(nk_s, Perturbation(; order=1))
        rng = Random.Xoshiro(10861)
        sim_s = simulate(sol_s, 36; rng=rng)
        obs_s = @observe SlotObs1086 begin
            @parameters sigma_me = 0.01
            y[t] ~ y[t] + Normal(0, sigma_me)
            pi[t] ~ pi[t] + Normal(0, sigma_me)
        end
        pr_s = @priors begin
            ρ_a ~ BetaMS(0.75, 0.10)
            σ_a ~ InvGamma1MS(0.015, 0.01)
        end
        prob_s = EstimationProblem(nk_s, obs_s, TimeSeriesData(sim_s[:, 1:2]; varnames=["y", "pi"]);
                                   priors=pr_s)

        pl_s = PartitionedLikelihood(prob_s; n_slots=max(M._default_qz_threads(), Threads.nthreads(), 1))
        zero_slot_calls = Threads.Atomic{Int}(0)
        slotted_ll = M._SlottedLikelihood((th, slot) -> begin
            slot == 0 && Threads.atomic_add!(zero_slot_calls, 1)
            pl_s(th; slot=slot)
        end)
        dp_s = M.to_dsge_prior(pr_s)
        rng = Random.Xoshiro(10862)
        st_s = M._smc_from_likelihood(slotted_ll, copy(prob_s.param_names), dp_s, copy(prob_s.theta0);
                                      n_smc=24, n_mh_steps=1, rng=rng)
        @test zero_slot_calls[] == 0
        @test pl_s.total_evals[] >= 24
        @test any(c -> c.last_sol !== nothing, pl_s.caches)
        @test isfinite(st_s.log_marginal_likelihood)

        # 6d. Bit-identical 1T == NT parity for SMC and multi-chain RWMH
        res_smc_def = estimate(prob_s, SMC(; n_smc=24, n_mh_steps=1); seed=10863)
        res_smc_1t = withenv("MEM_QZ_MAX_THREADS" => "1") do
            estimate(prob_s, SMC(; n_smc=24, n_mh_steps=1); seed=10863)
        end
        @test res_smc_def.theta_draws == res_smc_1t.theta_draws
        @test res_smc_def.log_marginal_likelihood == res_smc_1t.log_marginal_likelihood

        res_rwmh_def = estimate(prob_s, RWMH(; n_draws=30, burnin=10, n_chains=2); seed=10864)
        res_rwmh_1t = withenv("MEM_QZ_MAX_THREADS" => "1") do
            estimate(prob_s, RWMH(; n_draws=30, burnin=10, n_chains=2); seed=10864)
        end
        @test res_rwmh_def.theta_draws == res_rwmh_1t.theta_draws

        # 6e. Parallel backend validation (ParallelTestRunner workers load Distributed via Malt)
        @test_throws ArgumentError estimate(prob_s, SMC(; n_smc=16); seed=1, parallel=:bogus)
        @test_throws ArgumentError estimate(prob_s, SMC(; n_smc=16); seed=1, workers=Int[])
        if !M._distributed_available()
            @test Base.get_extension(MacroEconometricModels, :MacroEconometricModelsDistributedExt) === nothing
            @test_throws ArgumentError estimate(prob_s, SMC(; n_smc=16); seed=1, parallel=:distributed)
            @test_throws ArgumentError estimate(prob_s, RWMH(; n_draws=20, burnin=5, n_chains=2); seed=1, parallel=:distributed)
            @test_throws ArgumentError estimate(prob_s, SMC2(; n_smc=8, n_particles=10); seed=1, parallel=:distributed)
            @test_throws ArgumentError estimate(prob_s, HMC(; n_draws=6, burnin=2, n_chains=2); seed=1, parallel=:distributed)
            @test_throws ArgumentError estimate(prob_s, NUTS(; n_draws=6, burnin=2, n_chains=2); seed=1, parallel=:distributed)
        else
            res_smc_d = estimate(prob_s, SMC(; n_smc=24, n_mh_steps=1); seed=10863, parallel=:distributed)
            @test res_smc_d.theta_draws == res_smc_def.theta_draws
            res_rwmh_d = estimate(prob_s, RWMH(; n_draws=30, burnin=10, n_chains=2); seed=10864, parallel=:distributed)
            @test res_rwmh_d.theta_draws == res_rwmh_def.theta_draws
        end
        res_smc_auto = estimate(prob_s, SMC(; n_smc=24, n_mh_steps=1); seed=10863, parallel=:auto)
        @test res_smc_auto.theta_draws == res_smc_def.theta_draws

        # 6f. #1091: Scoped _IN_PARALLEL_REGION => true gates scratch pools to 1 & preserves bit-exact parity
        Base.ScopedValues.with(M._IN_PARALLEL_REGION => true) do
            @test !M._should_thread()
            @test !M._should_thread(true)
            res_smc_in = estimate(prob_s, SMC(; n_smc=24, n_mh_steps=1); seed=10863)
            @test res_smc_in.theta_draws == res_smc_def.theta_draws
            res_rwmh_in = estimate(prob_s, RWMH(; n_draws=30, burnin=10, n_chains=2); seed=10864)
            @test res_rwmh_in.theta_draws == res_rwmh_def.theta_draws
        end

        # Economy SMC² with compressed=true & T_obs=0 under both outer and nested parallel regions
        res_smc2_out = estimate(prob_s, SMC2(; n_smc=12, n_particles=16, n_mh_steps=1); seed=10911)
        res_smc2_in = Base.ScopedValues.with(M._IN_PARALLEL_REGION => true) do
            estimate(prob_s, SMC2(; n_smc=12, n_particles=16, n_mh_steps=1); seed=10911)
        end
        @test res_smc2_in.theta_draws == res_smc2_out.theta_draws
        @test res_smc2_in.log_marginal_likelihood == res_smc2_out.log_marginal_likelihood

        # Direct compressed PFWorkspace check: order-3 compressed kron3 is ~6x smaller & T_obs=0 omits trajectory
        ws_c = M._allocate_pf_workspace(Float64, 4, 2, 2, 16; nv=6, nx=4, order=3, T_obs=0, compressed=true)
        @test size(ws_c.kron_buffer) == (6 * 7 ÷ 2, 16)
        @test size(ws_c.kron3_buffer) == (6 * 7 * 8 ÷ 6, 16)
        @test ws_c.reference_trajectory === nothing
        @test ws_c.csmc_particles_hist === nothing

        # BVAR direct sampler bit-exact parity under _IN_PARALLEL_REGION => true (#1091)
        rng = Random.Xoshiro(10912)
        Y_bv = randn(rng, 50, 2)
        bv_out = estimate_bvar(Y_bv, 2; n_draws=64, seed=10913)
        bv_in = Base.ScopedValues.with(M._IN_PARALLEL_REGION => true) do
            estimate_bvar(Y_bv, 2; n_draws=64, seed=10913)
        end
        @test bv_in.B_draws == bv_out.B_draws
        @test bv_in.Sigma_draws == bv_out.Sigma_draws
    end

end
