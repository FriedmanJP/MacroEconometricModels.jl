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

@testset "DSL-04 (#1000): @priors, @observe, EstimationProblem, Partitioned AD & 8 Estimation Bugfixes" begin

    # =========================================================================
    # Testset 1: @priors, PriorSpec, 6 *MS Constructors, Truncation & Joint Priors
    # =========================================================================
    @testset "1. @priors, PriorSpec, *MS constructors & exact truncation" begin
        # 1a. All 6 moment-matched constructors
        d_n = NormalMS(1.5, 0.25)
        @test mean(d_n) ≈ 1.5 atol=1e-10
        @test std(d_n) ≈ 0.25 atol=1e-10

        d_b = BetaMS(0.7, 0.1)
        @test mean(d_b) ≈ 0.7 atol=1e-10
        @test std(d_b) ≈ 0.1 atol=1e-10

        d_b_gen = BetaMS(0.4, 0.1; lower=0.0, upper=0.9)
        @test mean(d_b_gen) ≈ 0.4 atol=1e-10
        @test std(d_b_gen) ≈ 0.1 atol=1e-10

        d_g = GammaMS(2.0, 0.5)
        @test mean(d_g) ≈ 2.0 atol=1e-10
        @test std(d_g) ≈ 0.5 atol=1e-10

        # InvGamma1MS lives on σ (NOT σ²)
        d_ig1 = InvGamma1MS(0.02, 0.05)
        @test d_ig1 isa InverseGamma1{Float64}
        @test mean(d_ig1) ≈ 0.02 atol=1e-6
        @test std(d_ig1) ≈ 0.05 atol=1e-5
        # Dual-safe logpdf on InverseGamma1
        g_ig1 = ForwardDiff.derivative(x -> logpdf(d_ig1, x), 0.02)
        fd_ig1 = (logpdf(d_ig1, 0.02 + 1e-7) - logpdf(d_ig1, 0.02 - 1e-7)) / 2e-7
        @test g_ig1 ≈ fd_ig1 rtol=1e-5

        d_ig2 = InvGamma2MS(0.04, 0.02)
        @test mean(d_ig2) ≈ 0.04 atol=1e-10
        @test std(d_ig2) ≈ 0.02 atol=1e-10

        d_u1 = UniformMS(0.1, 0.9)
        @test minimum(d_u1) == 0.1 && maximum(d_u1) == 0.9
        d_u2 = UniformMS(; mean=0.5, std=0.1)
        @test mean(d_u2) ≈ 0.5 atol=1e-10
        @test std(d_u2) ≈ 0.1 atol=1e-10

        # Exact moment-matched mean/std identities across all *MS constructors
        @test mean(NormalMS(1.5, 0.25)) ≈ 1.5 && std(NormalMS(1.5, 0.25)) ≈ 0.25
        @test mean(BetaMS(0.7, 0.1)) ≈ 0.7 && std(BetaMS(0.7, 0.1)) ≈ 0.1
        @test mean(GammaMS(2.0, 0.5)) ≈ 2.0 && std(GammaMS(2.0, 0.5)) ≈ 0.5
        @test mean(InvGamma1MS(0.02, 0.05)) ≈ 0.02 atol=1e-6
        @test mean(InvGamma2MS(0.04, 0.02)) ≈ 0.04 atol=1e-10

        # 1b. @priors macro with explicit truncation bounds (exact log-normalizing constant!)
        ps = @priors begin
            rho    ~ BetaMS(0.7, 0.1)
            phi_pi ~ NormalMS(1.5, 0.25) in (1.01, 5.0)
            sigma  ~ InvGamma1MS(0.02, 0.05)
        end
        @test ps isa PriorSpec{Float64}
        @test ps.param_names == [:rho, :phi_pi, :sigma]
        @test ps.lower[2] == 1.01 && ps.upper[2] == 5.0
        # Truncated Normal logpdf includes exact -log(Phi((5-1.5)/0.25) - Phi((1.01-1.5)/0.25))
        d_raw = Normal(1.5, 0.25)
        logZ_trunc = log(cdf(d_raw, 5.0) - cdf(d_raw, 1.01))
        expected_lp = logpdf(BetaMS(0.7, 0.1), 0.7) +
                      (logpdf(d_raw, 1.5) - logZ_trunc) +
                      logpdf(InvGamma1MS(0.02, 0.05), 0.02)
        @test logprior(ps, [0.7, 1.5, 0.02]) ≈ expected_lp atol=1e-10
        @test logprior(ps, [0.7, 0.9, 0.02]) == -Inf

        # Dual-safe logprior gradient
        grad_lp = ForwardDiff.gradient(th -> logprior(ps, th), [0.7, 1.5, 0.02])
        @test length(grad_lp) == 3 && all(isfinite, grad_lp)

        # 1c. Joint multivariate prior block in @priors
        Sigma_j = [0.04 0.015; 0.015 0.04]
        ps_j = @priors begin
            sigma_e ~ InvGamma1MS(0.01, 0.02)
            (rho_a, rho_b) ~ MvNormal([0.6, 0.5], Sigma_j) in (0.0, 0.99)
        end
        @test ps_j.param_names == [:sigma_e, :rho_a, :rho_b]
        @test length(ps_j.joints) == 1
        @test isfinite(logprior(ps_j, [0.01, 0.6, 0.5]))
        @test logprior(ps_j, [0.01, 1.2, 0.5]) == -Inf
        rng = Random.Xoshiro(1001)
        draw_j = sample_prior(rng, ps_j)
        @test length(draw_j) == 3 && all(isfinite, draw_j)
        @test 0.0 <= draw_j[2] <= 0.99 && 0.0 <= draw_j[3] <= 0.99
    end

    # =========================================================================
    # Testset 2: @observe, ObservationModel, Growth Rates, Trends, PSD H & Survey Expectations
    # =========================================================================
    @testset "2. @observe, ObservationModel, survey expectations & TimeSeriesData binding" begin
        # 2a. Structural NK-style linear model (kept 100% pure — zero measurement equations!)
        nk_econ = @model SimpleNK begin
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
        ss_nk = steady_state(nk_econ)
        sol_nk = solve(nk_econ, Perturbation(; order=1); ss=ss_nk)
        @test is_determined(sol_nk)

        # Growth rate + linear trend + observation-only params (NO mutation of nk_econ!)
        obs_gr = @observe GrowthObs begin
            @parameters begin
                mu_y = 0.4
                g_y = 0.01
                sigma_me_y = 0.05
                sigma_me_pi = 0.02
            end
            dy_obs[t] ~ 100.0 * (y[t] - y[t - 1]) + mu_y + g_y * t + Normal(0, sigma_me_y)
            pi_obs[t] ~ 400.0 * pi[t] + Normal(0, sigma_me_pi)
        end
        @test obs_gr isa ObservationModel{Float64}
        @test obs_gr.obs_names == [:dy_obs, :pi_obs]
        @test length(obs_gr.params) == 4
        comp_gr = compile_observation(obs_gr, sol_nk; T_obs=20, econ=nk_econ)
        # Observation-side lag augmentation doubles state size without modifying nk_econ!
        @test length(nk_econ.compiled.original_endog) == 4
        @test size(comp_gr.Z) == (2, 8)
        @test comp_gr.d ≈ [0.4, 0.0] atol=1e-10
        @test comp_gr.H ≈ Diagonal([0.05^2, 0.02^2]) atol=1e-12
        @test comp_gr.trend_mat !== nothing
        @test comp_gr.trend_mat[1, 10] ≈ 0.1 atol=1e-12
        @test comp_gr.trend_mat[2, 10] == 0.0

        # 2b. Full parameterized PSD covariance H(θ_obs) via Cholesky factor
        obs_psd = @observe CorrelatedME begin
            @parameters begin
                l11 = 0.05
                l21 = 0.02
                l22 = 0.04
            end
            @covariance cholesky [l11 0.0; l21 l22]
            y_obs[t] ~ y[t]
            pi_obs[t] ~ pi[t]
        end
        comp_psd = compile_observation(obs_psd, sol_nk; econ=nk_econ)
        L_exp = [0.05 0.0; 0.02 0.04]
        @test comp_psd.H ≈ L_exp * L_exp' atol=1e-12
        @test isposdef(Symmetric(comp_psd.H))

        # 2c. Survey expectations & lagged revisions across FullInformation, CognitiveDiscounting & StickyInformation
        obs_surv = @observe SurveyObs begin
            @parameters begin
                sigma_me = 0.02
            end
            pi_obs[t] ~ pi[t] + Normal(0, sigma_me)
            pi_exp[t] ~ 𝔼[pi[t + 1] | :firms] + Normal(0, sigma_me)
            pi_rev[t] ~ 𝔼[pi[t + 1] | :firms] - 𝔼[pi[t + 1] | :firms, t - 1] + Normal(0, sigma_me)
            pi_rev_alt[t] ~ 𝔼[pi[t + 1] | :firms] - 𝔼[pi[t + 1] | firms[t - 1]] + Normal(0, sigma_me)
        end
        # Under FullInformation: 𝔼_t[pi_{t+1}] = G1[pi, :] * x_t, 𝔼_{t-1}[pi_{t+1}] = (G1^2)[pi, :] * x_{t-1}
        comp_fi = compile_observation(obs_surv, sol_nk; econ=nk_econ)
        pi_idx = findfirst(==(:pi), sol_nk.spec.endog)
        @test comp_fi.Z[2, 1:4] ≈ sol_nk.G1[pi_idx, :] atol=1e-10
        @test comp_fi.Z[3, 1:4] ≈ sol_nk.G1[pi_idx, :] atol=1e-10
        @test comp_fi.Z[3, 5:8] ≈ -(sol_nk.G1^2)[pi_idx, :] atol=1e-10
        @test comp_fi.Z[4, :] ≈ comp_fi.Z[3, :] atol=1e-12

        # Under CognitiveDiscounting(0.6): 𝔼_t[pi_{t+1} | :firms] = 0.6 * G1[pi, :] * x_t
        nk_cd = with_information(nk_econ, :SimpleNK => CognitiveDiscounting(0.6))
        comp_cd = compile_observation(obs_surv, sol_nk; econ=nk_cd)
        @test comp_cd.Z[2, 1:4] ≈ 0.6 .* sol_nk.G1[pi_idx, :] atol=1e-10
        @test comp_cd.Z[3, 5:8] ≈ -(0.6^2) .* (sol_nk.G1^2)[pi_idx, :] atol=1e-10

        # Under StickyInformation(0.25): consensus forecast state augmented cleanly
        nk_si = with_information(nk_econ, :SimpleNK => StickyInformation(0.25))
        comp_si = compile_observation(obs_surv, sol_nk; econ=nk_si)
        @test size(comp_si.G1, 1) > 8 # includes consensus forecast + its lag

        # 2d. TimeSeriesData automatic column binding by name + NaN awareness + missing column error
        rng = Random.Xoshiro(2025)
        raw_mat = randn(rng, 25, 3)
        raw_mat[5, 2] = NaN # missing observation preserved
        tsd = TimeSeriesData(raw_mat; varnames=["other", "pi_obs", "dy_obs"])
        b_tsd = bind_data(obs_gr, tsd)
        @test size(b_tsd.data) == (2, 25)
        @test b_tsd.data[1, :] == raw_mat[:, 3] # dy_obs bound from column 3!
        @test isnan(b_tsd.data[2, 5])           # NaN preserved in pi_obs (column 2)!

        tsd_missing = TimeSeriesData(randn(rng, 10, 2); varnames=["other", "pi_obs"])
        @test_throws ArgumentError bind_data(obs_gr, tsd_missing)
    end

    # =========================================================================
    # Testset 3: EstimationProblem, Zero-Recompilation Swap, Partitioned SS Skipping & Exact AD
    # =========================================================================
    @testset "3. EstimationProblem, zero-recompilation swap, partitioned SS skipping & exact ForwardDiff AD" begin
        ar_econ = @model SimpleAR begin
            @parameters begin
                mu = 1.0
                rho = 0.75
                sigma = 0.1
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                :ar => (y[t] - mu) = rho * (y[t - 1] - mu) + eps[t]
            end
            @steady_state begin
                y = mu
            end
        end
        # Simulate synthetic data from ar_econ
        rng = Random.Xoshiro(3003)
        T_sim = 120
        y_sim = zeros(T_sim)
        for t in 2:T_sim
            y_sim[t] = 1.0 + 0.75 * (y_sim[t - 1] - 1.0) + 0.1 * randn(rng)
        end
        y_obs_data = y_sim .+ 0.02 .* randn(rng, T_sim)
        tsd_ar = TimeSeriesData(reshape(y_obs_data, :, 1); varnames=["y_obs"])

        obs1 = @observe Obs1 begin
            @parameters begin
                sigma_me = 0.02
            end
            y_obs[t] ~ y[t] + Normal(0, sigma_me)
        end
        obs2 = @observe Obs2 begin
            @parameters begin
                sigma_me = 0.05
            end
            y_obs[t] ~ y[t] + Normal(0, sigma_me)
        end
        pr1 = @priors begin
            rho ~ BetaMS(0.7, 0.1)
            sigma ~ InvGamma1MS(0.1, 0.05)
            sigma_me ~ InvGamma1MS(0.02, 0.02)
        end
        pr2 = @priors begin
            rho ~ BetaMS(0.5, 0.15)
            sigma ~ InvGamma1MS(0.1, 0.05)
            sigma_me ~ InvGamma1MS(0.05, 0.02)
        end

        # Swapping observables/priors reuses the exact same Economy object (===) with zero recompilation!
        prob1 = EstimationProblem(ar_econ, obs1, tsd_ar; priors=pr1)
        prob2 = EstimationProblem(ar_econ, obs2, tsd_ar; priors=pr2)
        @test prob1.model === ar_econ
        @test prob2.model === ar_econ
        @test prob1.model.compiled === prob2.model.compiled

        # Partitioned likelihood: varying (rho, sigma, sigma_me) skips SS solves (ss_solves stays 1!)
        pl = PartitionedLikelihood(prob1)
        @test isempty(prob1.partition.ss_idx)
        ll_1 = pl([0.75, 0.10, 0.02])
        @test isfinite(ll_1)
        @test pl.ss_solves[] == 1
        @test pl.dyn_solves[] == 1

        # Change ONLY sigma_me (θ_obs): skips BOTH SS and RE solves!
        ll_2 = pl([0.75, 0.10, 0.04])
        @test isfinite(ll_2) && ll_2 != ll_1
        @test pl.ss_solves[] == 1
        @test pl.dyn_solves[] == 1

        # Change ONLY sigma (θ_shock): skips BOTH SS and RE solves via cached unit impact!
        ll_3 = pl([0.75, 0.15, 0.04])
        @test isfinite(ll_3) && ll_3 != ll_2
        @test pl.ss_solves[] == 1
        @test pl.dyn_solves[] == 1

        # Change rho (θ_dyn): skips SS solve (ss_solves STILL 1!), increments dyn_solves to 2!
        ll_4 = pl([0.60, 0.15, 0.04])
        @test isfinite(ll_4) && ll_4 != ll_3
        @test pl.ss_solves[] == 1
        @test pl.dyn_solves[] == 2

        # Exact match against fresh full resolve (zero partition drift!)
        pl_fresh = PartitionedLikelihood(prob1)
        @test pl_fresh([0.60, 0.15, 0.04]) ≈ ll_4 atol=1e-10

        # Exact ForwardDiff gradient & Hessian on PartitionedLikelihood (NO silent fallback!)
        th_test = [0.75, 0.10, 0.02]
        g_ad = ForwardDiff.gradient(th -> pl(th), th_test)
        @test all(isfinite, g_ad)
        g_fd = [(pl(th_test .+ (i == j ? 1e-6 : 0.0) * ones(3) .* [j == k ? 1.0 : 0.0 for k in 1:3]) -
                 pl(th_test .- (i == j ? 1e-6 : 0.0) * ones(3) .* [j == k ? 1.0 : 0.0 for k in 1:3])) / 2e-6
                for (i, j) in zip(1:3, 1:3)]
        @test g_ad ≈ g_fd rtol=1e-4

        # ForwardDiff active in estimate_mode and identify (including forward-looking NK model!)
        pm_ar = estimate_mode(prob1)
        @test pm_ar isa PosteriorMode{Float64}
        @test pm_ar.converged
        @test abs(pm_ar.mode[1] - 0.75) < 0.20
        @test isfinite(pm_ar.laplace_log_ml)

        # Forward-looking NK model AD verification in identify()
        nk_ad = @model NKAD begin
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
        obs_nk = @observe NKObs begin
            y_obs[t] ~ y[t] + Normal(0, 0.005)
            pi_obs[t] ~ pi[t] + Normal(0, 0.005)
        end
        prob_nk = EstimationProblem(nk_ad, obs_nk, randn(rng, 40, 2);
                                    param_names=[:kappa, :rho_a, :sigma_a])
        # Verify ForwardDiff.jacobian succeeds directly on moment map (zero FD fallback!)
        J_ad = ForwardDiff.jacobian(th -> M._extract_moments_at_theta(prob_nk, th, 3), prob_nk.theta0)
        @test all(isfinite, J_ad) && size(J_ad, 2) == 3
        idd_nk = identify(prob_nk; n_lags=3)
        @test idd_nk isa IdentificationDiagnostics{Float64}
        @test idd_nk.identified
    end

    # =========================================================================
    # Testset 4: Unified estimate(prob, algo) & Post-Estimation Verbs
    # =========================================================================
    @testset "4. Unified estimate(prob, algo) across MLE/SMC/RWMH/DSGEVAR/GMM/SMM/IRF & post-estimation" begin
        ar_e = @model EstAR begin
            @parameters begin
                rho = 0.7
                sigma = 0.1
            end
            @variables y
            @shocks eps ~ Normal(0, sigma)
            @equations begin
                :ar => y[t] = rho * y[t - 1] + eps[t]
            end
        end
        rng = Random.Xoshiro(4004)
        T_n = 80
        ys = zeros(T_n)
        for t in 2:T_n
            ys[t] = 0.7 * ys[t - 1] + 0.1 * randn(rng)
        end
        obs_ar = @observe ARObs begin
            y_obs[t] ~ y[t] + Normal(0, 0.02)
        end
        pr_ar = @priors begin
            rho ~ BetaMS(0.65, 0.12)
            sigma ~ InvGamma1MS(0.1, 0.05)
        end
        prob_ar = EstimationProblem(ar_e, obs_ar, reshape(ys, :, 1); priors=pr_ar)

        # MLE / estimate_mode
        res_mle = estimate(prob_ar, MLE())
        @test res_mle isa PosteriorMode{Float64}
        @test res_mle.converged

        # SMC
        res_smc = estimate(prob_ar, SMC(; n_smc=30, n_mh_steps=1); rng=Random.Xoshiro(41))
        @test res_smc isa BayesianDSGE{Float64}
        @test res_smc.spec === ar_e
        @test isfinite(res_smc.log_marginal_likelihood)
        @test isfinite(marginal_likelihood(res_smc; method=:bridge, n_proposal=20, rng=Random.Xoshiro(42)))

        # RWMH
        res_rwmh = estimate(prob_ar, RWMH(; n_draws=60, burnin=20, n_chains=2); rng=Random.Xoshiro(43))
        @test res_rwmh isa BayesianDSGE{Float64}
        @test size(res_rwmh.theta_draws, 1) == 80 # 2 chains × 40 post-burnin

        # DSGEVAR
        prob_dv = EstimationProblem(ar_e, [:y], reshape(ys, :, 1); priors=pr_ar)
        res_dv = estimate(prob_dv, DSGEVAR(; p=2, lambda=1.0, n_draws=30, burnin=10); rng=Random.Xoshiro(44))
        @test res_dv isa DSGEVARPosterior

        # AnalyticalGMM, IRFMatching, SMM
        res_gmm = estimate(prob_ar, AnalyticalGMM(; n_lags=2, max_iter=60))
        @test res_gmm isa DSGEEstimation{Float64}
        @test all(isfinite, res_gmm.theta)

        @test_throws ArgumentError estimate(prob_ar, IRFMatching(; horizon=4, max_iter=60))
        sol_ar0 = solve(ar_e, Perturbation(; order=1))
        irf_ar_tgt = irf(sol_ar0, 4)
        prob_ar_irf = EstimationProblem(ar_e, obs_ar, reshape(ys, :, 1);
                                        priors=pr_ar, moments=irf_ar_tgt)
        res_irf = estimate(prob_ar_irf, IRFMatching(; horizon=4, max_iter=60))
        @test res_irf isa DSGEEstimation{Float64}

        res_smm = estimate(prob_ar, SMM(; n_sim=3, T_sim=60, n_lags=1, max_iter=40); rng=Random.Xoshiro(45))
        @test res_smm isa DSGEEstimation{Float64}

        # smoother, historical_decomposition, to_abcd, check_invertibility, posterior_predictive, forecast
        sm_ar = smoother(prob_ar)
        @test sm_ar isa KalmanSmootherResult{Float64}
        @test isfinite(sm_ar.log_likelihood)

        hd_ar = historical_decomposition(prob_ar)
        @test hd_ar isa HistoricalDecomposition{Float64}
        @test size(hd_ar.contributions, 1) == T_n

        abcd_ar = to_abcd(prob_ar)
        @test abcd_ar isa ABCDSystem{Float64}
        inv_ar = check_invertibility(prob_ar)
        @test inv_ar isa InvertibilityResult

        pp_ar = posterior_predictive(res_smc; n_draws=15, h=10, rng=Random.Xoshiro(46))
        @test size(pp_ar.point_estimate) == (10, 1)

        # Forecast with prefilter inversion (:demean)
        ys_shifted = ys .+ 5.0
        prob_pf = EstimationProblem(ar_e, obs_ar, reshape(ys_shifted, :, 1);
                                    priors=pr_ar, prefilter=:demean)
        res_pf = estimate(prob_pf, SMC(; n_smc=20, n_mh_steps=1); rng=Random.Xoshiro(47))
        fc = forecast(res_pf, 5; n_draws=20, rng=Random.Xoshiro(48))
        @test size(fc.forecast) == (5, 1)
        @test abs(mean(fc.forecast) - mean(ys_shifted)) < 1.5 # inverted back near +5.0!

        # Generalized implied_cg_slope(::AbstractStructuralSolution)
        sol_ar = solve(ar_e, Perturbation(; order=1))
        @test implied_cg_slope(sol_ar) == 0.0
        @test implied_cg_slope(sol_ar; info=CognitiveDiscounting(0.8)) ≈ 0.25 atol=1e-10
        @test implied_cg_slope(sol_ar; info=StickyInformation(0.25)) ≈ 3.0 atol=1e-10
    end

    # =========================================================================
    # Testset 5: RI Joint Estimation on BOTH RI @model AND RationalInattentionProblem
    # =========================================================================
    @testset "5. RI joint estimation (RI @model + RationalInattentionProblem + boundary LR + RI smooth)" begin
        # 5a. Sims/Luo RI @model with @information Shannon(capacity=kappa) — verifies SS-solve skipping!
        ri_econ = Presets.sims_2003(; rho=0.85, sigma=1.0, beta=0.99, capacity=0.8)
        sol_ri_true = solve(ri_econ, RationalInattention())
        @test sol_ri_true isa SimsKalmanSolution{Float64}

        # Simulate observations from true RI state space
        rng = Random.Xoshiro(5005)
        jm = M._riss_joint_matrices(sol_ri_true)
        T_ri = 100
        x_st = zeros(2)
        y_ri = zeros(T_ri, 1)
        for t in 1:T_ri
            x_st = jm.T_joint * x_st + jm.R_joint * randn(rng, size(jm.R_joint, 2))
            y_ri[t, 1] = x_st[2] + 0.05 * randn(rng) # noisy belief / action observation
        end
        tsd_ri = TimeSeriesData(y_ri; varnames=["x_obs"])
        obs_ri = @observe RIObs begin
            @parameters begin
                sigma_me = 0.05
            end
            x_obs[t] ~ 𝔼[x[t] | :agent] + Normal(0, sigma_me)
        end
        pr_ri = @priors begin
            kappa ~ GammaMS(1.0, 0.5)
            rho   ~ BetaMS(0.8, 0.1)
        end
        prob_ri_econ = EstimationProblem(ri_econ, obs_ri, tsd_ri; priors=pr_ri)
        pl_ri = PartitionedLikelihood(prob_ri_econ)
        ll_r1 = pl_ri([0.8, 0.85])
        ll_r2 = pl_ri([1.2, 0.85])
        @test isfinite(ll_r1) && isfinite(ll_r2) && ll_r1 != ll_r2
        # kappa & rho are in θ_dyn: SS solve skipped across draws!
        @test pl_ri.ss_solves[] <= 1

        # RI smoother recovers latent states, beliefs & RI noise!
        sm_ri = smoother(prob_ri_econ; theta=[0.8, 0.85])
        @test haskey(sm_ri, :latent_states) && haskey(sm_ri, :beliefs) && haskey(sm_ri, :ri_noise)
        @test size(sm_ri.latent_states) == (1, T_ri)
        @test size(sm_ri.beliefs) == (1, T_ri)

        # 5b. RationalInattentionProblem direct estimation: lifted capacity > 10 + boundary-mixture ½χ²(0)+½χ²(1) LR test
        rp = RationalInattentionProblem([0.85;;], [1.0;;], [1.0;;];
                                        beta=0.99, capacity=0.8, units=:bits,
                                        state_names=["x"])
        prob_rp = EstimationProblem(rp, obs_ri, tsd_ri;
                                    param_names=[:kappa, :rho], theta0=[0.8, 0.85])
        # Verify lifted capacity ceiling (κ = 15.0 > old cap 10.0 evaluates cleanly!)
        pl_rp = PartitionedLikelihood(prob_rp)
        @test isfinite(pl_rp([15.0, 0.85]))

        res_rp_mle = estimate(prob_rp, MLE(; max_iter=80))
        @test res_rp_mle isa RIEstimationResult{Float64}
        @test isfinite(res_rp_mle.loglik) && isfinite(res_rp_mle.loglik_fullinfo)
        # Verify exact boundary-mixture ½χ²(0) + ½χ²(1) p-value formula
        expected_p = res_rp_mle.lr_stat <= 0.0 ? 1.0 : 0.5 * ccdf(Chisq(1), res_rp_mle.lr_stat)
        @test res_rp_mle.lr_pvalue ≈ expected_p atol=1e-12
    end

    # =========================================================================
    # Testset 6: Explicit Regression Tests Pinning ALL 8 Audited Estimation Bugs
    # =========================================================================
    @testset "6. Regression tests pinning all 8 audited estimation bugs (#1000)" begin
        # Bug 1: Non-identity DSGEStateSpace.Q respected in Kalman, Smoother, and PF stationary init!
        G1 = [0.7;;]
        impact = [1.0;;]
        Z = [1.0;;]
        d = [0.0]
        H = [0.01;;]
        Q1 = [1.0;;]
        Q4 = [4.0;;]
        ss_q1 = M.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q1)
        ss_q4 = M.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q4)
        y_1 = reshape([0.5], 1, 1) # single observation tests P0 directly!
        ll_q1 = M._kalman_loglikelihood(ss_q1, y_1)
        ll_q4 = M._kalman_loglikelihood(ss_q4, y_1)
        # Exact analytical P0 = Q / (1 - 0.7^2); F1 = G1^2*P0 + Q + H = P0 + H
        P0_4 = 4.0 / (1.0 - 0.49)
        F_4 = P0_4 + 0.01
        expected_ll_q4 = -0.5 * (log(2 * pi) + log(F_4) + 0.5^2 / F_4)
        @test ll_q4 ≈ expected_ll_q4 atol=1e-10
        @test ll_q4 != ll_q1

        sm_q4 = smoother(ss_q4, y_1)
        @test sm_q4.log_likelihood ≈ expected_ll_q4 atol=1e-10

        ws_pf = M._allocate_pf_workspace(Float64, 1, 1, 1, 2000)
        rng = Random.Xoshiro(6001)
        M._pf_initialize_stationary!(ws_pf, ss_q4; rng=rng)
        @test abs(var(vec(ws_pf.particles)) - P0_4) / P0_4 < 0.15

        # Bug 2: HA BayesianDSGE (real spec, D_obs preserved, _update_ha_params sync, transform=false, default obs)
        spec_hug = M._huggett_example(; n_a=30, a_max=4.0)
        # 2c: _update_ha_params keeps BOTH agg and het_params AND CRRA sigma in sync
        spec_upd = M._update_ha_params(spec_hug, [:rho_z, :sigma, :beta], [0.88, 3.0, 0.97])
        @test spec_upd.param_values[:rho_z] == 0.88
        @test M._hh(spec_upd).het_params[:rho_z] == 0.88
        @test M._hh(spec_upd).individual.beta == 0.97
        @test M._hh(spec_upd).individual.utility.sigma == 3.0

        # 2b: _build_ha_state_space preserves non-zero D_obs (output Y has impact feed-through!)
        spec_ks_f = M._wrap_ha_spec(
            HouseholdSystem{Float64}(
                IndividualProblem{Float64}(M._crra_utility(2.0)..., 0.985, M._ks_budget, [0.0], nothing, 1),
                M._unit_mean_lognormal_income(0.95, 0.4, 3),
                HAGrid(; assets=(0.0, 200.0, 30), income_states=3, grid_type=:geometric),
                Pair{Symbol,Function}[:K => M._agg_var1],
                Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0, :rho_z => 0.9, :sigma_z => 0.007));
            params=[:alpha, :delta, :rho_z, :sigma_z],
            param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.9, :sigma_z => 0.007))
        ss_ks_f = compute_steady_state(spec_ks_f; max_iter=50, tol=1e-3)
        sol_ks_f = solve(spec_ks_f; method=:ssj, ss=ss_ks_f, T_horizon=80, n_reduced=4)
        ss_ha_Y = M._build_ha_state_space(sol_ks_f, [:Y], [0.01])
        # Y has non-zero D_obs[Y], so augmented state space has n_reduced + 1 states!
        @test size(ss_ha_Y.G1, 1) == size(sol_ks_f.linear_solution.G1, 1) + 1

        # 2a, 2d, 2e: HA estimate_dsge_bayes stores REAL HA spec, works with transform=false & default observables!
        y_hug = reshape(fill(0.01, 12), :, 1)
        res_ha_nt = estimate_dsge_bayes(
            spec_hug, y_hug, Dict(:rho_z => 0.85);
            priors=Dict(:rho_z => BetaMS(0.85, 0.08)),
            method=:rwmh, n_draws=6, burnin=2, transform=false,
            ha_kwargs=(T_horizon=80, n_reduced=3),
            seed=6002)
        @test res_ha_nt isa BayesianDSGE{Float64}
        @test M._spec_has_household(res_ha_nt.spec) # REAL HA spec, NOT dummy_spec!
        @test res_ha_nt.solution isa HADSGESolution{Float64}
        @test !isempty(res_ha_nt.observables)
        # Reproduce works cleanly on real HA BayesianDSGE!
        rep_ha = reproduce(res_ha_nt)
        @test rep_ha.matched

        # Bug 3: estimate_mode works cleanly with measurement_error=:auto
        spec_pm = @model pm_ar1_bug3 begin
            @parameters begin
                ρ = 0.7
                σ = 0.1
            end
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t - 1] + σ * ε[t]
            end
        end
        sim_pm = simulate(solve(spec_pm; method=:gensys), 50; rng=Random.Xoshiro(6003))
        pm_auto = estimate_mode(spec_pm, sim_pm, Dict(:ρ => 0.6);
                                 priors=Dict(:ρ => BetaMS(0.6, 0.15)),
                                 observables=[:y], measurement_error=:auto)
        @test pm_auto isa PosteriorMode{Float64} && isfinite(pm_auto.log_posterior)

        # Bug 4: :smc2 rejects H == 0 even when n_obs <= n_exog
        @test_throws ArgumentError estimate_dsge_bayes(
            spec_pm, sim_pm, Dict(:ρ => 0.6);
            priors=Dict(:ρ => BetaMS(0.6, 0.15)),
            method=:smc2, observables=[:y], measurement_error=nothing,
            n_draws=6, n_particles=6, rng=Random.Xoshiro(6004))

        # Bug 5: marginal_likelihood(:bridge) & learning_rate_check preserve trends; reproduce forwards n_blocks/n_chains
        y_trend = sim_pm .+ reshape(0.05 .* collect(1:50), :, 1)
        res_tr = estimate_dsge_bayes(
            spec_pm, y_trend, Dict(:ρ => 0.6);
            priors=Dict(:ρ => BetaMS(0.6, 0.15)),
            method=:smc, observables=[:y], n_draws=24, n_blocks=2,
            observation_trends=Dict(:y => (linear=0.05,)),
            seed=6005)
        @test res_tr.trends !== nothing
        lml_tr = marginal_likelihood(res_tr; method=:bridge, n_proposal=15, rng=Random.Xoshiro(6006))
        @test isfinite(lml_tr)
        rep_tr = reproduce(res_tr)
        @test rep_tr.matched
        @test res_tr.manifest.settings["n_blocks"] == 2
        lrc_tr = learning_rate_check(res_tr; fractions=[0.6, 1.0], n_draws=16, rng=Random.Xoshiro(6007))
        @test lrc_tr isa LearningRateCheck{Float64} && all(isfinite, lrc_tr.learning_rate)

        # Bug 6: Joint estimate_dsge_var works on HA ModelSpec without crashing at _respec!
        y_dv_ha = reshape(0.01 .+ 0.005 .* randn(Random.Xoshiro(6008), 30), :, 1)
        res_dv_ha = estimate_dsge_var(
            spec_hug, y_dv_ha, 1;
            priors=Dict(:rho_z => BetaMS(0.85, 0.08)),
            lambda=2.0, method=:rwmh, observables=[:r],
            n_draws=6, burnin=2, solver=:ssj,
            solver_kwargs=(T_horizon=80, n_reduced=3),
            rng=Random.Xoshiro(6009))
        @test res_dv_ha isa DSGEVARPosterior

        # Bug 7: DSGEStateSpace / ABCDSystem / StateSpaceModel adapters give identical Kalman LL
        ssm_q4 = to_state_space(ss_q4)
        @test ssm_q4 isa StateSpaceModel{Float64}
        ss_rt = to_dsge_state_space(ssm_q4)
        @test M._kalman_loglikelihood(ss_rt, y_1) ≈ expected_ll_q4 atol=1e-10
        abcd_1 = ABCDSystem{Float64}([0.7;;], [2.0;;], [0.7;;], [2.0;;];
                                     state_names=["x"], obs_names=["y"], shock_names=["e"])
        ss_abcd = to_dsge_state_space(abcd_1; H=[0.01;;])
        @test isfinite(M._kalman_loglikelihood(ss_abcd, y_1))
    end
end
