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

const _M = MacroEconometricModels

@testset "AUD-W1 Part B (#1108): DSGE Estimation, Diffuse Kalman, H4, J2 & H6" begin

    # =========================================================================
    # 1. A13: SMC2 on _CompiledSpec, Economy DA + terminal resample, Projection SS offset
    # =========================================================================
    @testset "A13: SMC2 _CompiledSpec, Economy DA, and Projection double-SS fix" begin
        rng = Xoshiro(1301)

        # Linear non-zero-SS model (y_ss = 3.0) with pure @observe intercept c0 = 0.7
        econ_nz = @model LinNZ begin
            @parameters begin
                rho = 0.7
                sigma = 0.2
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = (1 - rho) * 3.0 + rho * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 3.0
            end
        end
        spec_nz = compute_steady_state(_M._economy_to_compiled_spec(econ_nz))
        @test spec_nz.steady_state[1] ≈ 3.0 atol=1e-10

        T_obs = 50
        y_lat = zeros(T_obs)
        y_lat[1] = 3.0 + 0.2 * randn(rng)
        for t in 2:T_obs
            y_lat[t] = 0.3 * 3.0 + 0.7 * y_lat[t-1] + 0.2 * randn(rng)
        end
        y_obs_data = reshape(0.7 .+ y_lat .+ 0.1 .* randn(rng, T_obs), T_obs, 1)

        obs_nz = @observe begin
            @parameters sigma_me = 0.1
            y_obs[t] ~ 0.7 + y[t] + Normal(0, sigma_me)
        end
        pr_nz = @priors begin
            (rho, sigma) ~ MvNormal([0.65, 0.22], [0.02 0.002; 0.002 0.01]) in ([0.05, 0.03], [0.95, 0.8])
        end

        # 1a. SMC2 on _CompiledSpec (previously crashed with MethodError on n_smc vs n_draws
        #     and dropped JointPrior + @observe intercept)
        prob_sp = EstimationProblem(spec_nz, obs_nz, y_obs_data;
                                    priors=pr_nz, theta0=[0.65, 0.22])
        res_sp = estimate(prob_sp, SMC2(; n_smc=16, n_particles=24, n_mh_steps=1); seed=1302)
        @test res_sp isa BayesianDSGE{Float64}
        @test size(res_sp.theta_draws) == (16, 2)
        @test isfinite(res_sp.log_marginal_likelihood)
        @test res_sp.manifest !== nothing
        @test reproduce(res_sp).matched

        # 1b. Projection double-SS subtraction oracle: PF on ProjectionStateSpace with non-zero SS
        #     AND non-zero @observe intercept c0 must agree with exact linear Kalman log-likelihood
        #     (double-SS bug produced ~ -1000+ loglik error!).
        prob_lin = EstimationProblem(econ_nz, obs_nz, y_obs_data;
                                     priors=pr_nz, solver=Perturbation(; order=1), theta0=[0.7, 0.2])
        prob_prj = EstimationProblem(econ_nz, obs_nz, y_obs_data;
                                     priors=pr_nz, solver=Projection(; degree=3), theta0=[0.7, 0.2])
        ll_kal = PartitionedLikelihood(prob_lin)([0.7, 0.2])
        pl_prj = PartitionedLikelihood(prob_prj)
        ws_pf = _M._allocate_pf_workspace(Float64, 1, 1, 1, 1200;
                                          proj_nx=1, proj_n_basis=4, proj_max_degree=3,
                                          proj_n_vars=1, compressed=true)
        ll_pf_proj = _M._smc2_eval_pf_at_theta(prob_prj, pl_prj, [0.7, 0.2], ws_pf, Xoshiro(1303), 1)
        @test isfinite(ll_kal) && isfinite(ll_pf_proj)
        @test abs(ll_pf_proj - ll_kal) < 2.5

        # 1c. Economy SMC2 with delayed_acceptance=true + terminal resampling + reproduce
        res_da = estimate(prob_lin, SMC2(; n_smc=16, n_particles=24, n_mh_steps=1,
                                         delayed_acceptance=true, n_screen=10); seed=1304)
        @test res_da isa BayesianDSGE{Float64}
        @test isfinite(res_da.log_marginal_likelihood)
        @test std(res_da.theta_draws[:, 1]) > 0.0
        @test res_da.manifest !== nothing
        @test reproduce(res_da).matched
    end

    # =========================================================================
    # 2. A14: DSGEVAR samples deep θ on RI & multi-block Economy (never frozen)
    # =========================================================================
    @testset "A14: DSGEVAR samples deep parameters on RI and multi-block Economy" begin
        rng = Xoshiro(1401)

        # 2a. RationalInattentionProblem: sample deep capacity κ ~ p(κ | Y, λ)
        rp = RationalInattentionProblem([0.8;;], [0.5;;], [1.0;;];
                                        beta=0.99, capacity=1.0, units=:bits,
                                        state_names=["x"])
        sol_rp = solve_ri_kalman(rp)
        jm = _M._riss_joint_matrices(sol_rp)
        T_ri = 80
        n_aug = size(jm.T_joint, 1)
        n_shk = size(jm.R_joint, 2)
        s = zeros(n_aug)
        Y_ri = zeros(T_ri, 1)
        for t in 1:T_ri
            s = jm.T_joint * s + jm.R_joint * randn(rng, n_shk)
            Y_ri[t, 1] = s[1]
        end
        obs_ri = @observe begin
            x_obs[t] ~ x[t]
        end
        pr_ri = @priors begin
            kappa ~ GammaMS(1.0, 0.4) in (0.1, 5.0)
        end
        prob_ri = EstimationProblem(rp, obs_ri, Y_ri; priors=pr_ri, theta0=[1.0])
        dv_ri = estimate(prob_ri, DSGEVAR(; p=2, lambda=1.0, n_draws=30, burnin=15, step_scale=0.15);
                         seed=1402)
        @test dv_ri isa DSGEVARPosterior
        @test dv_ri.theta_draws !== nothing
        @test size(dv_ri.theta_draws) == (30, 1)
        @test all(isfinite, dv_ri.theta_draws)
        @test std(dv_ri.theta_draws[:, 1]) > 0.0
        @test isfinite(dv_ri.log_marginal_likelihood)

        # 2b. HA _CompiledSpec (SSJ): sample deep aggregate persistence ρ_z ~ p(ρ_z | Y, λ)
        spec_ks_dv = _M._wrap_ha_spec(
            HouseholdSystem{Float64}(
                IndividualProblem{Float64}(_M._crra_utility(2.0)..., 0.985, _M._ks_budget, [0.0], nothing, 1),
                _M._unit_mean_lognormal_income(0.9, 0.2, 2),
                HAGrid(; assets=(0.0, 60.0, 20), income_states=2, grid_type=:geometric),
                Pair{Symbol,Function}[:K => _M._agg_var1],
                Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0, :rho_z => 0.85, :sigma_z => 0.01));
            params=[:alpha, :delta, :rho_z, :sigma_z],
            param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.85, :sigma_z => 0.01))
        Y_ha = zeros(50, 1)
        k_cur = 0.0
        for t in 1:50
            k_cur = 0.85 * k_cur + 0.05 * randn(rng)
            Y_ha[t, 1] = k_cur
        end
        pr_ha = @priors begin
            rho_z ~ BetaMS(0.80, 0.08) in (0.3, 0.96)
        end
        prob_ha = EstimationProblem(spec_ks_dv, [:K], Y_ha;
                                    priors=pr_ha, theta0=[0.82],
                                    solver=SSJ(; T_horizon=50, n_reduced=3))
        dv_ha = estimate(prob_ha, DSGEVAR(; p=2, lambda=1.0, n_draws=20, burnin=10, step_scale=0.15);
                         seed=1403)
        @test dv_ha isa DSGEVARPosterior
        @test dv_ha.theta_draws !== nothing
        @test size(dv_ha.theta_draws) == (20, 1)
        @test std(dv_ha.theta_draws[:, 1]) > 0.0
        @test isfinite(dv_ha.log_marginal_likelihood)
    end

    # =========================================================================
    # 3. A15: IRFMatching (LPImpulseResponse, BayesianIRF, moments_vcov, H_use) & GMM/SMM fn
    # =========================================================================
    @testset "A15: IRFMatching LP/Bayes/H_use & custom moments::Function in GMM/SMM" begin
        rng = Xoshiro(1501)
        econ_irf = @model SimpleIRF begin
            @parameters begin
                rho = 0.75
                phi = 0.40
                sigma = 0.25
            end
            @variables x, z
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                x[t] = rho * x[t-1] + eps[t]
                z[t] = phi * x[t]
            end
        end
        obs_irf = @observe begin
            x_o[t] ~ x[t]
            z_o[t] ~ z[t]
        end
        pr_irf = @priors begin
            rho ~ BetaMS(0.65, 0.12) in (0.05, 0.95)
            phi ~ NormalMS(0.35, 0.2) in (0.05, 1.5)
        end
        # True IRFs at (rho=0.75, phi=0.40, sigma=0.25) for h = 0..7 (8 rows)
        H_lp = 7
        vals_lp = zeros(H_lp + 1, 2)
        for h in 0:H_lp
            vals_lp[h + 1, 1] = 0.25 * 0.75^h
            vals_lp[h + 1, 2] = 0.40 * vals_lp[h + 1, 1]
        end
        # Mimic LP-IV h=0 unit normalization with exact SE = 0.0 at [1, 1]
        se_lp = fill(0.02, H_lp + 1, 2)
        se_lp[1, 1] = 0.0
        lp_irf = LPImpulseResponse{Float64}(
            vals_lp, vals_lp .- 1.96 .* se_lp, vals_lp .+ 1.96 .* se_lp,
            se_lp, H_lp, ["x_o", "z_o"], "eps", :nw, 0.95)

        Y_dummy = randn(rng, 40, 2)
        # 3a. moments === nothing throws ArgumentError (never silently runs autocovariance GMM)
        prob_none = EstimationProblem(econ_irf, obs_irf, Y_dummy; priors=pr_irf, theta0=[0.6, 0.3])
        @test_throws ArgumentError estimate(prob_none, IRFMatching(; horizon=6))

        # 3b. LPImpulseResponse with horizon > size(values,1) tests H_use alignment & zero-SE handling
        prob_lp = EstimationProblem(econ_irf, obs_irf, Y_dummy;
                                    priors=pr_irf, moments=lp_irf, theta0=[0.6, 0.3])
        fit_diag = estimate(prob_lp, IRFMatching(; horizon=12, weighting=:diagonal, max_iter=200))
        @test fit_diag.theta[1] ≈ 0.75 atol=1e-2
        @test fit_diag.theta[2] ≈ 0.40 atol=1e-2
        se_diag = sqrt.(diag(fit_diag.vcov))
        @test all(isfinite, se_diag) && all(>(0.0), se_diag)
        @test isnan(fit_diag.J_stat)

        fit_opt = estimate(prob_lp, IRFMatching(; horizon=12, weighting=:two_step, max_iter=200))
        @test fit_opt.theta[1] ≈ 0.75 atol=1e-2
        @test fit_opt.theta[2] ≈ 0.40 atol=1e-2
        se_opt = sqrt.(diag(fit_opt.vcov))
        @test all(isfinite, se_opt) && all(>(0.0), se_opt)
        @test isfinite(fit_opt.J_stat) && fit_opt.J_stat >= 0.0 && 0.0 <= fit_opt.J_pvalue <= 1.0

        # 3c. BayesianImpulseResponse with draws
        pt_b = reshape(vals_lp, H_lp + 1, 2, 1)
        draws_b = Array{Float64,4}(undef, 40, H_lp + 1, 2, 1)
        for r in 1:40
            draws_b[r, :, :, 1] .= vals_lp .+ 0.015 .* randn(rng, H_lp + 1, 2)
        end
        birf = BayesianImpulseResponse{Float64}(
            zeros(H_lp + 1, 2, 1, 3), pt_b, H_lp + 1, ["x_o", "z_o"], ["eps"],
            [0.16, 0.5, 0.84], draws_b, 40, 40, 0)
        prob_birf = EstimationProblem(econ_irf, obs_irf, Y_dummy;
                                      priors=pr_irf, moments=birf, theta0=[0.6, 0.3])
        fit_birf = estimate(prob_birf, IRFMatching(; horizon=8, weighting=:optimal, max_iter=200))
        @test fit_birf.theta[1] ≈ 0.75 atol=2e-2
        @test all(isfinite, diag(fit_birf.vcov)) && isfinite(fit_birf.J_stat)

        # 3d. AnalyticalGMM with custom moments::Function + moments_vcov
        g_fn = (th, _Y) -> [th[1] - 0.72, th[2] - 0.38, (th[1] + th[2]) - 1.10]
        Om_g = Matrix{Float64}(Diagonal([0.01, 0.02, 0.03]))
        prob_gfn = EstimationProblem(econ_irf, obs_irf, Y_dummy;
                                     priors=pr_irf, moments=g_fn, moments_vcov=Om_g,
                                     theta0=[0.5, 0.25])
        fit_gfn = estimate(prob_gfn, AnalyticalGMM(; weighting=:two_step, max_iter=150))
        @test fit_gfn.theta[1] ≈ 0.72 atol=1e-3
        @test fit_gfn.theta[2] ≈ 0.38 atol=1e-3
        @test all(isfinite, diag(fit_gfn.vcov)) && isfinite(fit_gfn.J_stat)

        # Matrix-only data-moment function rejected cleanly by AnalyticalGMM with guidance to SMM()
        mat_only(Y::Matrix{Float64}) = [mean(Y[1, :]), var(Y[1, :])]
        prob_mat = EstimationProblem(econ_irf, obs_irf, Y_dummy; priors=pr_irf, moments=mat_only)
        @test_throws ArgumentError estimate(prob_mat, AnalyticalGMM())

        # 3e. SMM with custom moments::Function(Y -> Vector) + moments_vcov
        Y_smm = zeros(80, 2)
        xc = 0.0
        for t in 1:80
            xc = 0.75 * xc + 0.25 * randn(rng)
            Y_smm[t, 1] = xc
            Y_smm[t, 2] = 0.40 * xc
        end
        smm_fn(Y::AbstractMatrix) = [var(Y[1, :]), cov(Y[1, :], Y[2, :]), var(Y[2, :])]
        prob_sfn = EstimationProblem(econ_irf, obs_irf, Y_smm;
                                     priors=pr_irf, moments=smm_fn,
                                     moments_vcov=Matrix{Float64}(Diagonal([0.01, 0.01, 0.01])),
                                     theta0=[0.65, 0.35])
        fit_sfn = estimate(prob_sfn, SMM(; n_sim=3, T_sim=80, max_iter=40); seed=1502)
        @test fit_sfn isa DSGEEstimation{Float64}
        @test all(isfinite, fit_sfn.theta) && all(isfinite, diag(fit_sfn.vcov))
    end

    # =========================================================================
    # 4. A16: Non-PD Hessian returns NaN SE (never 1.0) & bound-clamped FD Hessian
    # =========================================================================
    @testset "A16: Non-PD Hessian NaN fallback & boundary-clamped FD Hessian" begin
        rng = Xoshiro(1601)

        # 4a. _bounded_numerical_hessian on tiny parameter x1 = 1e-4 near lb = 0.0
        #     Standard _numerical_hessian steps to x1 - 1e-4 = 0 -> penalty 1e10!
        lb_b = [0.0, 0.0]
        ub_b = [Inf, 1.0]
        x_star = [1e-4, 0.5]
        H_true = [1.0e8 2.0e2; 2.0e2 20.0]
        f_wall = x -> begin
            (x[1] <= 0.0 || x[2] <= 0.0 || x[2] >= 1.0) && return 1e10
            dx = x .- x_star
            0.5 * dot(dx, H_true * dx)
        end
        H_num = _M._bounded_numerical_hessian(f_wall, x_star, lb_b, ub_b; eps_step=1e-4, threaded=false)
        @test H_num ≈ H_true rtol=1e-4

        # 4b. Unidentified flat-prior parameter in estimate_mode yields NaN SE (NEVER 1.0!)
        econ_unid = @model UnidAR begin
            @parameters begin
                rho = 0.7
                sigma = 0.2
                psi_dead = 0.5
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t-1] + psi_dead * 0.0 * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        Y_u = zeros(60, 1)
        for t in 2:60
            Y_u[t, 1] = 0.7 * Y_u[t-1, 1] + 0.2 * randn(rng)
        end
        pr_unid = @priors begin
            rho ~ BetaMS(0.7, 0.1) in (0.05, 0.95)
            psi_dead ~ UniformMS(0.1, 0.9)
        end
        prob_unid = EstimationProblem(econ_unid, [:y], Y_u; priors=pr_unid, theta0=[0.7, 0.5])
        pm_u = _M._suppress_warnings() do
            estimate_mode(prob_unid; max_iter=100)
        end
        @test isnan(pm_u.laplace_log_ml)
        @test isnan(pm_u.inv_hessian[2, 2])
        @test isfinite(pm_u.inv_hessian[1, 1]) && pm_u.inv_hessian[1, 1] > 0.0
        txt_u = sprint(show, pm_u)
        @test !occursin("1.0000", txt_u)
    end

    # =========================================================================
    # 5. A17: Diffuse Kalman κ-invariance + exact adjoint, keep_burnin, posterior_predictive
    # =========================================================================
    @testset "A17: Diffuse Kalman κ-invariance, exact adjoint, keep_burnin, posterior_predictive" begin
        rng = Xoshiro(1701)

        # 5a. Rotated non-diagonal 2D unit-root + stationary state space with non-diagonal H
        theta_rot = 0.35
        Q_rot = [cos(theta_rot) -sin(theta_rot); sin(theta_rot) cos(theta_rot)]
        G1_tri = [1.0 0.25; 0.0 0.65]
        G1_d = Q_rot * G1_tri * Q_rot'
        R_d = [0.6 0.1; -0.2 0.5]
        Z_d = [1.1 0.35; -0.25 0.9]
        d_d = [0.1, -0.05]
        H_d = [0.25 0.06; 0.06 0.18]
        Q_d = [1.2 0.15; 0.15 0.8]
        y_d = cumsum(0.4 .* randn(rng, 2, 35); dims=2)
        y_d[2, 3] = NaN

        ss_d = _M.DSGEStateSpace{Float64}(G1_d, R_d, Z_d, d_d, H_d, Q_d)
        ll_5 = @test_logs _M._kalman_loglikelihood(ss_d, y_d; kappa=1e5)
        ll_7 = @test_logs _M._kalman_loglikelihood(ss_d, y_d; kappa=1e7)
        @test isfinite(ll_5) && abs(ll_5 - ll_7) < 1e-12

        ll_g5 = @test_logs _M._kalman_loglikelihood_generic(G1_d, R_d, Z_d, d_d, H_d, Q_d, y_d; kappa=1e5)
        ll_g7 = @test_logs _M._kalman_loglikelihood_generic(G1_d, R_d, Z_d, d_d, H_d, Q_d, y_d; kappa=1e7)
        @test abs(ll_g5 - ll_5) < 1e-12 && abs(ll_g5 - ll_g7) < 1e-12

        ll_a5, adj5 = @test_logs _M._kalman_loglikelihood_adjoint(G1_d, R_d, Z_d, d_d, H_d, Q_d, y_d; kappa=1e5)
        ll_a7, _ = @test_logs _M._kalman_loglikelihood_adjoint(G1_d, R_d, Z_d, d_d, H_d, Q_d, y_d; kappa=1e7)
        @test abs(ll_a5 - ll_5) < 1e-12 && abs(ll_a5 - ll_a7) < 1e-12

        sm_5 = @test_logs _M._dsge_smoother_core(ss_d, y_d; kappa=1e5)
        sm_7 = @test_logs _M._dsge_smoother_core(ss_d, y_d; kappa=1e7)
        @test abs(sm_5.log_likelihood - ll_5) < 1e-12
        @test abs(sm_5.log_likelihood - sm_7.log_likelihood) < 1e-12

        # Reverse-mode adjoint & ForwardDiff exactness against central finite differences
        # Parameterize (rot_angle, rho_stat, r11, z12, d1, h12, q11) preserving unit root
        function _eval_diff_vec(p)
            Qr = [cos(p[1]) -sin(p[1]); sin(p[1]) cos(p[1])]
            G_p = Qr * [1.0 0.25; 0.0 p[2]] * Qr'
            R_p = [p[3] 0.1; -0.2 0.5]
            Z_p = [1.1 p[4]; -0.25 0.9]
            d_p = [p[5], -0.05]
            H_p = [0.25 p[6]; p[6] 0.18]
            Q_p = [p[7] 0.15; 0.15 0.8]
            return _M._kalman_loglikelihood_generic(G_p, R_p, Z_p, d_p, H_p, Q_p, y_d)
        end
        p0 = [theta_rot, 0.65, 0.6, 0.35, 0.1, 0.06, 1.2]
        g_ad = ForwardDiff.gradient(_eval_diff_vec, p0)
        eps_fd = 1e-6
        g_fd = Float64[(_eval_diff_vec(p0 .+ eps_fd .* (1:7 .== k)) -
                        _eval_diff_vec(p0 .- eps_fd .* (1:7 .== k))) / (2 * eps_fd) for k in 1:7]
        @test g_ad ≈ g_fd rtol=1e-5

        # Check adjoint partials directly against FD on Z, d, H, impact, Q, and rotated G1
        dQ_rot = [-sin(theta_rot) -cos(theta_rot); cos(theta_rot) -sin(theta_rot)]
        dG1_drot = dQ_rot * G1_tri * Q_rot' + Q_rot * G1_tri * dQ_rot'
        dG1_drho = Q_rot * [0.0 0.0; 0.0 1.0] * Q_rot'
        g_adj = [
            dot(adj5.G1, dG1_drot),
            dot(adj5.G1, dG1_drho),
            adj5.impact[1, 1],
            adj5.Z[1, 2],
            adj5.d[1],
            adj5.H[1, 2] + adj5.H[2, 1],
            adj5.Q[1, 1],
        ]
        @test g_adj ≈ g_fd rtol=1e-5

        # 5b. Diffuse QKF & CKF zero-warning + κ-invariance
        hx_u = [1.0 0.3]
        gx_u = zeros(0, 2)
        nlss_u2 = _M.NonlinearStateSpace{Float64}(
            hx_u, gx_u, reshape([0.3], 1, 1), [0.0], [1], Int[], 2,
            zeros(1, 4), nothing, zeros(1), nothing,
            nothing, nothing, nothing, nothing, nothing, nothing,
            reshape([1.0], 1, 1), [0.0], reshape([0.2], 1, 1))
        y_u1 = reshape(cumsum(0.3 .* randn(rng, 25)), 1, 25)
        qkf5 = @test_logs quadratic_kalman_loglik(nlss_u2, y_u1; kappa=1e5)
        qkf7 = @test_logs quadratic_kalman_loglik(nlss_u2, y_u1; kappa=1e7)
        @test isfinite(qkf5) && abs(qkf5 - qkf7) < 1e-12
        nlss_u3 = _M.NonlinearStateSpace{Float64}(
            hx_u, gx_u, reshape([0.3], 1, 1), [0.0], [1], Int[], 3,
            zeros(1, 4), nothing, zeros(1), nothing,
            zeros(1, 8), nothing, zeros(1, 2), nothing, zeros(1), nothing,
            reshape([1.0], 1, 1), [0.0], reshape([0.2], 1, 1))
        ckf5 = @test_logs cubic_kalman_loglik(nlss_u3, y_u1; kappa=1e5)
        ckf7 = @test_logs cubic_kalman_loglik(nlss_u3, y_u1; kappa=1e7)
        @test isfinite(ckf5) && abs(ckf5 - ckf7) < 1e-12

        # 5c. keep_burnin=true excludes warmup from log_marginal_likelihood & solution (RWMH, HMC, NUTS)
        econ_kb = @model KeepBurnAR begin
            @parameters begin
                rho = 0.7
                sigma = 0.2
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        Y_kb = zeros(60, 1)
        for t in 2:60
            Y_kb[t, 1] = 0.7 * Y_kb[t-1, 1] + 0.2 * randn(rng)
        end
        pr_kb = @priors begin
            rho ~ BetaMS(0.65, 0.1) in (0.05, 0.95)
        end
        prob_kb = EstimationProblem(econ_kb, [:y], Y_kb; priors=pr_kb, theta0=[0.65])

        r_drop = estimate(prob_kb, RWMH(; n_draws=60, burnin=20, keep_burnin=false); seed=1702)
        r_keep = estimate(prob_kb, RWMH(; n_draws=60, burnin=20, keep_burnin=true); seed=1702)
        @test size(r_drop.theta_draws, 1) == 40 && size(r_keep.theta_draws, 1) == 60
        @test r_keep.log_marginal_likelihood === r_drop.log_marginal_likelihood ||
              isapprox(r_keep.log_marginal_likelihood, r_drop.log_marginal_likelihood; atol=1e-12)
        @test r_keep.solution.G1 ≈ r_drop.solution.G1 atol=1e-12

        h_drop = estimate(prob_kb, HMC(; n_draws=30, burnin=10, n_leapfrog=3, keep_burnin=false); seed=1703)
        h_keep = estimate(prob_kb, HMC(; n_draws=30, burnin=10, n_leapfrog=3, keep_burnin=true); seed=1703)
        @test size(h_drop.theta_draws, 1) == 20 && size(h_keep.theta_draws, 1) == 30
        @test h_keep.solution.G1 ≈ h_drop.solution.G1 atol=1e-12
        @test (isnan(h_drop.log_marginal_likelihood) && isnan(h_keep.log_marginal_likelihood)) ||
              isapprox(h_keep.log_marginal_likelihood, h_drop.log_marginal_likelihood; atol=1e-12)

        # 5d. posterior_predictive uses per-draw (Q_s, H_s) and stationary initial state
        obs_pp = @observe begin
            @parameters sigma_me = 0.05
            y_o[t] ~ y[t] + Normal(0, sigma_me)
        end
        pr_pp = @priors begin
            sigma_me ~ GammaMS(0.3, 0.15) in (0.01, 2.0)
        end
        prob_pp = EstimationProblem(econ_kb, obs_pp, Y_kb; priors=pr_pp, theta0=[0.05])
        res_pp_base = estimate(prob_pp, SMC(; n_smc=20, n_mh_steps=1); seed=1704)
        # Replace draws with huge sigma_me = 1.5 while ss_ref had small sigma_me ~ 0.05
        res_pp_big = _M.BayesianDSGE{Float64}(
            fill(1.5, 40, 1), zeros(40), res_pp_base.param_names, res_pp_base.priors,
            0.0, :smc, 0.3, Float64[], Float64[], res_pp_base.spec,
            res_pp_base.solution, res_pp_base.state_space, 0, 1, :posterior_mean,
            res_pp_base.data, res_pp_base.observables, res_pp_base.measurement_error,
            res_pp_base.solver, res_pp_base.solver_kwargs, res_pp_base.prefilter,
            res_pp_base.trends)
        pp_big = posterior_predictive(res_pp_big; n_draws=40, h=20, seed=1705)
        # Per-draw H_s = 1.5^2 = 2.25 => marginal Var(y) ≈ 0.04/(1-0.49) + 2.25 ≈ 2.33 >> 0.08
        @test var(vec(pp_big.all_paths[:, 1, 1])) > 1.0
        @test var(vec(pp_big.all_paths)) > 1.0

        # 5e. RWMH throws ConvergenceError when no finite posterior point exists
        econ_bad = @model AlwaysIndet begin
            @parameters phi = 0.5
            @variables x
            @shocks eps ~ Normal(0, 0.1)
            @equations begin
                x[t] = phi * 𝔼[x[t + 1]] + eps[t]
            end
        end
        pr_bad = @priors begin
            phi ~ UniformMS(2.0, 3.0)
        end
        prob_bad = EstimationProblem(econ_bad, [:x], Y_kb; priors=pr_bad, theta0=[2.5])
        @test_throws ConvergenceError estimate(prob_bad, RWMH(; n_draws=10, burnin=2); seed=1706)
    end

    # =========================================================================
    # 6. H4: Truncated JointPrior.logprior, particle_smoother, InversionFilter.init_state
    # =========================================================================
    @testset "H4: Truncated JointPrior, particle_smoother, and InversionFilter.init_state" begin
        rng = Xoshiro(1801)

        # 6a. Exact Sheppard (1899) analytical oracle for 2D bivariate Normal quadrant probability:
        #     P(X1 > 0, X2 > 0) = 1/4 + arcsin(ρ)/(2π) = 1/3 at ρ = 0.5!
        mv2 = MvNormal([0.0, 0.0], [1.0 0.5; 0.5 1.0])
        ps_tr2 = @priors begin
            (a, b) ~ MvNormal([0.0, 0.0], [1.0 0.5; 0.5 1.0]) in ([0.0, 0.0], [Inf, Inf])
        end
        lp_tr2 = logprior(ps_tr2, [0.4, 0.7])
        lp_raw2 = logpdf(mv2, [0.4, 0.7])
        @test (lp_tr2 - lp_raw2) ≈ log(3.0) atol=1e-5
        # Dual gradient exactness
        @test ForwardDiff.gradient(th -> logprior(ps_tr2, th), [0.4, 0.7]) ≈
              ForwardDiff.gradient(th -> logpdf(mv2, th), [0.4, 0.7]) atol=1e-12

        # Diagonal 3D box exact product oracle
        mv3d = MvNormal([0.0, 0.0, 0.0], Diagonal([1.0, 4.0, 9.0]))
        ps_tr3d = @priors begin
            (x1, x2, x3) ~ MvNormal([0.0, 0.0, 0.0], Diagonal([1.0, 4.0, 9.0])) in
                           ([-1.0, 0.0, -Inf], [1.0, 2.0, 0.0])
        end
        p_exact3 = (cdf(Normal(0, 1), 1.0) - cdf(Normal(0, 1), -1.0)) *
                   (cdf(Normal(0, 2), 2.0) - cdf(Normal(0, 2), 0.0)) * 0.5
        @test (logprior(ps_tr3d, [0.2, 0.5, -0.3]) - logpdf(mv3d, [0.2, 0.5, -0.3])) ≈ -log(p_exact3) atol=1e-12

        # 6b. particle_smoother: n_back == 1 finite zero cov & genuine 1-step predicted_states
        econ_ps = @model PartSmoothAR begin
            @parameters begin
                rho = 0.75
                sigma = 0.2
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec_ps = compute_steady_state(_M._economy_to_compiled_spec(econ_ps))
        sol_p2 = solve(spec_ps; method=:perturbation, order=2)
        Z_ps, d_ps, H_ps = _M._build_observation_equation(spec_ps, [:y], [0.15])
        nss_ps = _M._build_nonlinear_state_space(sol_p2, Z_ps, d_ps, H_ps)
        Y_ps = zeros(20, 1)
        for t in 2:20
            Y_ps[t, 1] = 0.75 * Y_ps[t-1, 1] + 0.2 * randn(rng)
        end
        @test_throws ArgumentError particle_smoother(nss_ps, Y_ps; n_particles=30, n_back=0)
        sm_b1 = particle_smoother(nss_ps, Y_ps; n_particles=40, n_back=1, seed=1802)
        @test all(isfinite, sm_b1.smoothed_covariances) && all(iszero, sm_b1.smoothed_covariances)
        sm_b8 = particle_smoother(nss_ps, Y_ps; n_particles=60, n_back=8, seed=1803)
        @test sm_b8.predicted_states != sm_b8.filtered_states
        @test sm_b8.predicted_covariances != sm_b8.filtered_covariances

        # 6c. InversionFilter.init_state (:steady_state vs :zero) matches Perturbation & Projection
        #     Use y_ss = 0.2 so physical level 0.0 lies strictly inside Projection state_bounds.
        econ_inv = @model InvInitAR begin
            @parameters begin
                rho = 0.65
                sigma = 0.15
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = (1 - rho) * 0.2 + rho * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 0.2
            end
        end
        spec_inv = compute_steady_state(_M._economy_to_compiled_spec(econ_inv))
        sol_inv_pert = solve(spec_inv; method=:perturbation, order=1)
        sol_inv_proj = solve(spec_inv; method=:projection, degree=3)
        Y_inv = zeros(1, 20)
        Y_inv[1, 1] = 0.2 + 0.15 * randn(rng)
        for t in 2:20
            Y_inv[1, t] = 0.35 * 0.2 + 0.65 * Y_inv[1, t-1] + 0.15 * randn(rng)
        end
        ll_p_ss = inversion_filter_loglik(sol_inv_pert, Y_inv, [:y];
                                          filter=InversionFilter(init_state=:steady_state))
        ll_p_z  = inversion_filter_loglik(sol_inv_pert, Y_inv, [:y];
                                          filter=InversionFilter(init_state=:zero))
        ll_c_ss = inversion_filter_loglik(sol_inv_proj, Y_inv, [:y];
                                          filter=InversionFilter(init_state=:steady_state))
        ll_c_z  = inversion_filter_loglik(sol_inv_proj, Y_inv, [:y];
                                          filter=InversionFilter(init_state=:zero))
        @test ll_p_ss != ll_p_z
        @test ll_c_ss != ll_c_z
        @test ll_p_ss ≈ ll_c_ss atol=1e-5
        @test ll_p_z ≈ ll_c_z atol=1e-5
    end

    # =========================================================================
    # 7. J2 (ReproManifest on EstimationProblem & KrusellSmith) & H6 (catch narrowing)
    # =========================================================================
    @testset "J2: ReproManifest & reproduce for SMC/RWMH/HMC/NUTS/KS & H6 propagation" begin
        rng = Xoshiro(1901)
        econ_j2 = @model ReproAR begin
            @parameters begin
                rho = 0.7
                sigma = 0.2
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                y[t] = rho * y[t-1] + eps[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        Y_j2 = zeros(50, 1)
        for t in 2:50
            Y_j2[t, 1] = 0.7 * Y_j2[t-1, 1] + 0.2 * randn(rng)
        end
        pr_j2 = @priors begin
            rho ~ BetaMS(0.65, 0.1) in (0.05, 0.95)
        end
        prob_j2 = EstimationProblem(econ_j2, [:y], Y_j2; priors=pr_j2, theta0=[0.65])

        for algo in (SMC(; n_smc=20, n_mh_steps=1),
                     RWMH(; n_draws=30, burnin=10),
                     HMC(; n_draws=20, burnin=8, n_leapfrog=3),
                     NUTS(; n_draws=20, burnin=8, max_tree_depth=4))
            res = estimate(prob_j2, algo; seed=1902)
            @test res.manifest !== nothing
            @test reproduce(res).matched
        end

        # KrusellSmithSolution manifest records rho_e, sigma_e, n_z, n_K and reproduces
        spec_ks = _M._wrap_ha_spec(
            HouseholdSystem{Float64}(
                IndividualProblem{Float64}(_M._crra_utility(2.0)..., 0.985, _M._ks_budget, [0.0], nothing, 1),
                _M._unit_mean_lognormal_income(0.9, 0.2, 2),
                HAGrid(; assets=(0.0, 50.0, 15), income_states=2, grid_type=:geometric),
                Pair{Symbol,Function}[:K => _M._agg_var1],
                Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0, :rho_z => 0.95, :sigma_z => 0.007));
            params=[:alpha, :delta, :rho_z, :sigma_z],
            param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.95, :sigma_z => 0.007))
        ss_ks = compute_steady_state(spec_ks; max_iter=40, tol=1e-2)
        ks_sol = solve(spec_ks; method=:krusell_smith, ss=ss_ks,
                       T_sim=50, T_burn=10, max_outer=1,
                       rho_e=0.85, sigma_e=0.15, n_z=3, n_K=3, seed=1903)
        @test ks_sol.manifest !== nothing
        @test ks_sol.manifest.settings["rho_e"] == 0.85
        @test ks_sol.manifest.settings["sigma_e"] == 0.15
        @test ks_sol.manifest.settings["n_z"] == 3
        @test ks_sol.manifest.settings["n_K"] == 3
        @test reproduce(ks_sol).matched

        # H6: programming bugs (BoundsError) in custom callbacks propagate immediately
        buggy_gmm(th, _Y) = [th[99]]
        prob_bug_gmm = EstimationProblem(econ_j2, [:y], Y_j2; priors=pr_j2, moments=buggy_gmm)
        @test_throws BoundsError estimate(prob_bug_gmm, AnalyticalGMM())

        buggy_smm(Y::AbstractMatrix) = size(Y, 2) == 20 ? [Y[999, 1]] : [mean(Y)]
        prob_bug_smm = EstimationProblem(econ_j2, [:y], Y_j2; priors=pr_j2, moments=buggy_smm)
        @test_throws BoundsError estimate(prob_bug_smm, SMM(; n_sim=2, T_sim=20); seed=1904)
    end
end
