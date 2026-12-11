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
using Distributions
using ForwardDiff

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Adjoints, HMC/NUTS, Nonlinear Filters & SMC Upgrades (#1064/#1065/#1067)" begin

    # =========================================================================
    # Helper Models
    # =========================================================================
    function _make_rbc_economy()
        return @model RBCAdjointTest begin
            @parameters begin
                beta  = 0.99
                alpha = 0.36
                delta = 0.025
                rho_a = 0.90
                sig_a = 0.01
                r_ss := 1.0 / beta - 1.0 + delta
            end
            @variables y, c, k, a
            @shocks eps_a ~ Normal(0, sig_a)
            @equations begin
                :euler => c[t]^(-1) = beta * c[t + 1]^(-1) * (alpha * exp(a[t + 1]) * k[t]^(alpha - 1) + 1 - delta)
                :prod  => y[t] = exp(a[t]) * k[t - 1]^alpha
                :res   => k[t] = y[t] - c[t] + (1 - delta) * k[t - 1]
                :tfp   => a[t] = rho_a * a[t - 1] + eps_a[t]
            end
            @steady_state begin
                a = 0.0
                k = (alpha / r_ss)^(1.0 / (1.0 - alpha))
                y = k^alpha
                c = y - delta * k
            end
        end
    end

    function _make_ar1_economy()
        return @model AR1BayesAdvTest begin
            @parameters begin
                mu    = 0.5
                rho   = 0.75
                sigma = 0.10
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
    end

    # =========================================================================
    # 1. Reverse-mode Kalman filter adjoint
    # =========================================================================
    @testset "1. Reverse-mode Kalman log-likelihood adjoint" begin
        rng = Random.Xoshiro(106401)
        n_s, n_o, n_e, T_obs = 3, 2, 2, 25
        G1 = [0.65 0.12 -0.05; -0.08 0.55 0.10; 0.04 -0.06 0.45]
        R = [0.15 0.03; -0.02 0.12; 0.05 -0.04]
        Z = [1.0 0.3 -0.2; -0.1 0.8 0.5]
        d = [0.25, -0.15]
        H = [0.04 0.008; 0.008 0.03]
        Q = [1.0 0.2; 0.2 0.9]

        # Simulate synthetic observations
        data = zeros(Float64, n_o, T_obs)
        x = zeros(Float64, n_s)
        L_Q = cholesky(Symmetric(Q)).L
        L_H = cholesky(Symmetric(H)).L
        for t in 1:T_obs
            x = G1 * x + R * (L_Q * randn(rng, n_e))
            data[:, t] = Z * x + d + L_H * randn(rng, n_o)
        end

        ll_adj, adj = M._kalman_loglikelihood_adjoint(G1, R, Z, d, H, Q, data)
        ll_ref = M._kalman_loglikelihood_generic(G1, R, Z, d, H, Q, data)
        @test isfinite(ll_adj)
        @test ll_adj ≈ ll_ref atol=1e-11

        # Exact ForwardDiff comparison w.r.t. every matrix parameter
        g_G1 = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(reshape(v, n_s, n_s), R, Z, d, H, Q, data), vec(G1))
        g_R  = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(G1, reshape(v, n_s, n_e), Z, d, H, Q, data), vec(R))
        g_Z  = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(G1, R, reshape(v, n_o, n_s), d, H, Q, data), vec(Z))
        g_d  = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(G1, R, Z, v, H, Q, data), d)
        g_H  = ForwardDiff.gradient(v -> begin
            Hm = reshape(v, n_o, n_o)
            M._kalman_loglikelihood_generic(G1, R, Z, d, 0.5 .* (Hm .+ Hm'), Q, data)
        end, vec(H))
        g_Q  = ForwardDiff.gradient(v -> begin
            Qm = reshape(v, n_e, n_e)
            M._kalman_loglikelihood_generic(G1, R, Z, d, H, 0.5 .* (Qm .+ Qm'), data)
        end, vec(Q))

        @test vec(adj.G1) ≈ g_G1 rtol=1e-8 atol=1e-9
        @test vec(adj.impact) ≈ g_R rtol=1e-8 atol=1e-9
        @test vec(adj.Z) ≈ g_Z rtol=1e-8 atol=1e-9
        @test adj.d ≈ g_d rtol=1e-8 atol=1e-9
        @test vec(adj.H) ≈ g_H rtol=1e-8 atol=1e-9
        @test vec(adj.Q) ≈ g_Q rtol=1e-8 atol=1e-9

        # Missing data (partial-NaN and all-NaN periods)
        data_nan = copy(data)
        data_nan[1, 4] = NaN
        data_nan[2, 11] = NaN
        data_nan[:, 17] .= NaN

        ll_nan, adj_nan = M._kalman_loglikelihood_adjoint(G1, R, Z, d, H, Q, data_nan)
        ll_nan_ref = M._kalman_loglikelihood_generic(G1, R, Z, d, H, Q, data_nan)
        @test ll_nan ≈ ll_nan_ref atol=1e-11
        g_G1_nan = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(reshape(v, n_s, n_s), R, Z, d, H, Q, data_nan), vec(G1))
        g_Z_nan  = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(G1, R, reshape(v, n_o, n_s), d, H, Q, data_nan), vec(Z))
        g_d_nan  = ForwardDiff.gradient(v -> M._kalman_loglikelihood_generic(G1, R, Z, v, H, Q, data_nan), d)
        @test vec(adj_nan.G1) ≈ g_G1_nan rtol=1e-8 atol=1e-9
        @test vec(adj_nan.Z) ≈ g_Z_nan rtol=1e-8 atol=1e-9
        @test adj_nan.d ≈ g_d_nan rtol=1e-8 atol=1e-9
    end

    # =========================================================================
    # 2. Reverse-mode Implicit RE Adjoint (Economy & CompiledSpec)
    # =========================================================================
    @testset "2. Reverse-mode implicit RE adjoint vs ForwardDiff (< 1e-8)" begin
        _suppress_warnings() do
            rng = Random.Xoshiro(106402)
            rbc = _make_rbc_economy()
            sol0 = solve(rbc, Perturbation(; order=1))
            sim = simulate(sol0, 45; rng=rng)
            y_idx = findfirst(==(:y), sol0.spec.endog)
            c_idx = findfirst(==(:c), sol0.spec.endog)
            y_lvl = sim[:, y_idx] .+ 0.005 .* randn(rng, 45)
            dc_lvl = vcat([0.0], diff(sim[:, c_idx])) .+ 0.005 .* randn(rng, 45)
            tsd = TimeSeriesData(hcat(y_lvl, dc_lvl); varnames=["y_obs", "dc_obs"])

            obs = @observe RBCObsAdj begin
                @parameters begin
                    sig_y = 0.01
                    sig_c = 0.01
                end
                y_obs[t]  ~ y[t] + Normal(0, sig_y)
                dc_obs[t] ~ c[t] - c[t - 1] + Normal(0, sig_c)
            end
            pr = @priors begin
                beta  ~ BetaMS(0.985, 0.005)
                alpha ~ BetaMS(0.35, 0.04)
                delta ~ BetaMS(0.025, 0.005)
                rho_a ~ BetaMS(0.88, 0.05)
                sig_a ~ InvGamma1MS(0.01, 0.01)
                sig_y ~ InvGamma1MS(0.01, 0.01)
                sig_c ~ InvGamma1MS(0.01, 0.01)
            end
            prob = EstimationProblem(rbc, obs, tsd; priors=pr)
            pl = PartitionedLikelihood(prob)
            theta_test = [0.988, 0.35, 0.026, 0.89, 0.012, 0.008, 0.009]

            evals_before = pl.total_evals[]
            ll_adj, g_adj = kalman_loglik_gradient(pl, theta_test)
            @test pl.total_evals[] == evals_before + 1
            @test isfinite(ll_adj)
            @test length(g_adj) == length(theta_test)
            @test all(isfinite, g_adj)

            ll_fd_val = pl(theta_test)
            g_fd = ForwardDiff.gradient(pl, theta_test)
            @test ll_adj ≈ ll_fd_val atol=1e-10
            @test g_adj ≈ g_fd rtol=1e-8 atol=1e-8

            # Correlated shocks adjoint pullback check
            corr_econ = @model CorrShocksAdjoint begin
                @parameters begin
                    rho1 = 0.70
                    rho2 = 0.60
                    s1   = 0.05
                    s2   = 0.04
                    r12  = 0.30
                end
                @variables x1, x2
                @shocks begin
                    e1 ~ Normal(0, s1)
                    e2 ~ Normal(0, s2)
                    corr(e1, e2) = r12
                end
                @equations begin
                    :eq1 => x1[t] = rho1 * x1[t - 1] + 0.2 * x2[t - 1] + e1[t]
                    :eq2 => x2[t] = rho2 * x2[t - 1] + e2[t]
                end
                @steady_state begin
                    x1 = 0.0
                    x2 = 0.0
                end
            end
            sol_c = solve(corr_econ, Perturbation(; order=1))
            sim_c = simulate(sol_c, 35; rng=rng)
            tsd_c = TimeSeriesData(sim_c .+ 0.01 .* randn(rng, 35, 2); varnames=["x1_obs", "x2_obs"])
            obs_c = @observe CorrObs begin
                x1_obs[t] ~ x1[t] + Normal(0, 0.02)
                x2_obs[t] ~ x2[t] + Normal(0, 0.02)
            end
            pr_c = @priors begin
                rho1 ~ BetaMS(0.7, 0.1)
                rho2 ~ BetaMS(0.6, 0.1)
                s1   ~ InvGamma1MS(0.05, 0.02)
                s2   ~ InvGamma1MS(0.04, 0.02)
                r12  ~ UniformMS(-0.8, 0.8)
            end
            prob_c = EstimationProblem(corr_econ, obs_c, tsd_c; priors=pr_c)
            pl_c = PartitionedLikelihood(prob_c)
            th_c = [0.68, 0.58, 0.052, 0.038, 0.25]
            ll_c_adj, g_c_adj = kalman_loglik_gradient(pl_c, th_c)
            g_c_fd = ForwardDiff.gradient(pl_c, th_c)
            @test ll_c_adj ≈ pl_c(th_c) atol=1e-10
            @test g_c_adj ≈ g_c_fd rtol=1e-7 atol=1e-7

            # _CompiledSpec reverse-mode adjoint vs central finite differences
            spec_rbc = M._economy_to_compiled_spec(rbc)
            data_spec = Matrix{Float64}(hcat(y_lvl)')
            pnames_s = [:alpha, :rho_a]
            th_s = [0.35, 0.89]
            ll_s, g_s = M._compiled_spec_adjoint_gradient(
                spec_rbc, pnames_s, th_s, data_spec, [:y], [0.01], :gensys, NamedTuple())
            ll_fn_s = M._build_likelihood_fn(
                spec_rbc, pnames_s, data_spec, [:y], [0.01], :gensys, NamedTuple())
            @test ll_s ≈ ll_fn_s(th_s) atol=1e-10
            for k in eachindex(th_s)
                h = 1e-6
                tp = copy(th_s); tp[k] += h
                tm = copy(th_s); tm[k] -= h
                fd_k = (ll_fn_s(tp) - ll_fn_s(tm)) / (2h)
                @test g_s[k] ≈ fd_k rtol=1e-5 atol=1e-5
            end
        end
    end

    # =========================================================================
    # 3. Pure-Julia HMC & NUTS Samplers
    # =========================================================================
    @testset "3. Pure-Julia HMC & NUTS samplers" begin
        # 3a. Struct validation & aliases
        h_def = HMC()
        @test h_def isa AbstractEstimator
        @test h_def.n_draws == 1000 && h_def.burnin == 500 && h_def.n_leapfrog == 10
        h_alias = HMC(n_draws=200, n_warmup=80, mass_matrix=:dense)
        @test h_alias.burnin == 80 && h_alias.mass_matrix === :dense
        @test_throws ArgumentError HMC(n_draws=10, burnin=10)
        @test_throws ArgumentError HMC(adapt_delta=1.2)
        @test_throws ArgumentError HMC(mass_matrix=:bad)

        n_def = NUTS()
        @test n_def isa AbstractEstimator
        @test n_def.n_draws == 1000 && n_def.burnin == 500 && n_def.max_tree_depth == 10
        n_alias = NUTS(n_draws=200, n_warmup=60, mass_matrix=:dense, max_tree_depth=6)
        @test n_alias.burnin == 60 && n_alias.max_tree_depth == 6
        @test_throws ArgumentError NUTS(n_draws=10, burnin=10)
        @test_throws ArgumentError NUTS(max_tree_depth=0)
        @test_throws ArgumentError NUTS(mass_matrix=:invalid)

        # 3b. Exact conjugate correlated 2D Gaussian recovery (unconstrained + bounded)
        mu_true = [1.5, -0.8]
        Sigma_true = [0.25 0.14; 0.14 0.36]
        Prec_true = inv(Sigma_true)
        ll_gauss(th::Vector{Float64}) = begin
            diff_v = th .- mu_true
            (-0.5 * dot(diff_v, Prec_true * diff_v), -(Prec_true * diff_v))
        end
        zero_prior(th::Vector{Float64}) = (0.0, zeros(Float64, length(th)))
        pt_unc = ParameterTransform([-Inf, -Inf], [Inf, Inf])

        rng = Random.Xoshiro(106403)
        draws_nuts, lp_nuts, acc_nuts, diag_nuts = M._nuts_sample(
            ll_gauss, zero_prior, pt_unc, [0.0, 0.0];
            n_draws=900, burnin=300, mass_matrix=:dense, rng=rng)
        post_nuts = draws_nuts[301:end, :]
        @test size(post_nuts) == (600, 2)
        @test all(isfinite, lp_nuts)
        @test 0.5 < acc_nuts <= 1.0
        @test diag_nuts.n_divergent == 0
        @test vec(mean(post_nuts; dims=1)) ≈ mu_true atol=0.12
        @test cov(post_nuts) ≈ Sigma_true atol=0.12

        rng = Random.Xoshiro(106404)
        draws_hmc, lp_hmc, acc_hmc, diag_hmc = M._hmc_sample(
            ll_gauss, zero_prior, pt_unc, [0.0, 0.0];
            n_draws=800, burnin=250, n_leapfrog=6, mass_matrix=:diagonal, rng=rng)
        post_hmc = draws_hmc[251:end, :]
        @test all(isfinite, lp_hmc)
        @test 0.3 < acc_hmc <= 1.0
        @test vec(mean(post_hmc; dims=1)) ≈ mu_true atol=0.15

        # Bounded transform Jacobian test: Beta(4, 2) on (0, 1) has exact mean 4/6, var 8/252
        pt_beta = ParameterTransform([0.0], [1.0])
        d_beta = Beta(4.0, 2.0)
        beta_prior(th::Vector{Float64}) = (logpdf(d_beta, th[1]), [ForwardDiff.derivative(x -> logpdf(d_beta, x), th[1])])
        rng = Random.Xoshiro(106405)
        draws_b, _, _, _ = M._nuts_sample(
            th -> (0.0, [0.0]), beta_prior, pt_beta, [0.5];
            n_draws=700, burnin=200, mass_matrix=:diagonal, rng=rng)
        post_b = draws_b[201:end, 1]
        @test all(x -> 0.0 < x < 1.0, post_b)
        @test mean(post_b) ≈ mean(d_beta) atol=0.05
        @test std(post_b) ≈ std(d_beta) atol=0.05

        # 3c. Unified estimate(::EstimationProblem, ::NUTS / ::HMC) + multi-chain reproducibility
        _suppress_warnings() do
            ar_econ = _make_ar1_economy()
            rng = Random.Xoshiro(106406)
            T_sim = 70
            y_s = zeros(T_sim)
            for t in 2:T_sim
                y_s[t] = 0.5 + 0.75 * (y_s[t - 1] - 0.5) + 0.10 * randn(rng)
            end
            y_obs = y_s .+ 0.02 .* randn(rng, T_sim)
            tsd_ar = TimeSeriesData(reshape(y_obs, :, 1); varnames=["y_obs"])
            obs_ar = @observe ARObsHMC begin
                @parameters begin
                    sigma_me = 0.02
                end
                y_obs[t] ~ y[t] + Normal(0, sigma_me)
            end
            pr_ar = @priors begin
                rho      ~ BetaMS(0.70, 0.10)
                sigma    ~ InvGamma1MS(0.10, 0.05)
                sigma_me ~ InvGamma1MS(0.02, 0.02)
            end
            prob_ar = EstimationProblem(ar_econ, obs_ar, tsd_ar; priors=pr_ar)

            res_nuts1 = estimate(prob_ar, NUTS(n_draws=100, burnin=40, n_chains=2, max_tree_depth=5); seed=777)
            res_nuts2 = estimate(prob_ar, NUTS(n_draws=100, burnin=40, n_chains=2, max_tree_depth=5); seed=777)
            @test res_nuts1 isa BayesianDSGE{Float64}
            @test res_nuts1.method === :nuts
            @test res_nuts1.n_chains == 2
            @test size(res_nuts1.theta_draws) == (120, 3)
            @test res_nuts1.theta_draws == res_nuts2.theta_draws  # strict seed reproducibility
            @test isfinite(res_nuts1.log_marginal_likelihood)
            @test 0.3 < mean(res_nuts1.theta_draws[:, 1]) < 0.95

            res_hmc = estimate(prob_ar, HMC(n_draws=80, burnin=30, n_leapfrog=4, n_chains=1); seed=778)
            @test res_hmc isa BayesianDSGE{Float64}
            @test res_hmc.method === :hmc
            @test size(res_hmc.theta_draws) == (50, 3)
            @test all(isfinite, res_hmc.log_posterior)

            # 3d. estimate_dsge_bayes dispatch for :nuts and :hmc + reproduce
            res_legacy_nuts = estimate_dsge_bayes(
                ar_econ, reshape(y_obs, :, 1), Dict(:rho => 0.72, :sigma => 0.10);
                priors=Dict(:rho => BetaMS(0.7, 0.1), :sigma => InvGamma1MS(0.10, 0.05)),
                method=:nuts, observables=[:y], measurement_error=[0.02],
                n_draws=70, burnin=30, max_tree_depth=5, seed=779)
            @test res_legacy_nuts.method === :nuts
            @test size(res_legacy_nuts.theta_draws) == (40, 2)
            rep_nuts = reproduce(res_legacy_nuts)
            @test rep_nuts.matched
            diag_nuts = mcmc_diagnostics(res_legacy_nuts)
            @test length(diag_nuts.ess_bulk) == 2
            ps_nuts = posterior_summary(res_legacy_nuts)
            @test haskey(ps_nuts, :rho) && haskey(ps_nuts, :sigma)

            res_legacy_hmc = estimate_dsge_bayes(
                ar_econ, reshape(y_obs, :, 1), Dict(:rho => 0.72, :sigma => 0.10);
                priors=Dict(:rho => BetaMS(0.7, 0.1), :sigma => InvGamma1MS(0.10, 0.05)),
                method=:hmc, observables=[:y], measurement_error=[0.02],
                n_draws=60, burnin=25, n_leapfrog=4, seed=780)
            @test res_legacy_hmc.method === :hmc
            @test size(res_legacy_hmc.theta_draws) == (35, 2)
        end
    end

    # =========================================================================
    # 4. Inversion Filter
    # =========================================================================
    @testset "4. Nonlinear Inversion Filter" begin
        _suppress_warnings() do
            @test_throws ArgumentError InversionFilter(tol=-1.0)
            @test_throws ArgumentError InversionFilter(max_iter=0)
            @test_throws ArgumentError InversionFilter(damping=1.5)
            @test_throws ArgumentError InversionFilter(init_state=:bad)

            # 4a. Order-1 AR(1) exact conditional log-likelihood match
            ar_spec = @model InvAR1 begin
                @parameters rho = 0.85 sigma = 0.02
                @variables y
                @shocks e
                @equations begin
                    y[t] = rho * y[t - 1] + sigma * e[t]
                end
                @steady_state begin
                    y = 0.0
                end
            end
            ar_ss = compute_steady_state(ar_spec)
            sol1 = solve(ar_ss; method=:perturbation, order=1)
            rng = Random.Xoshiro(106407)
            T_obs = 40
            eps_true = randn(rng, T_obs, 1)
            y_sim = zeros(T_obs, 1)
            for t in 1:T_obs
                y_prev = t == 1 ? 0.0 : y_sim[t - 1, 1]
                y_sim[t, 1] = 0.85 * y_prev + 0.02 * eps_true[t, 1]
            end
            ll_inv1 = inversion_filter_loglik(sol1, y_sim, [:y])
            ll_exact1 = -0.5 * (T_obs * log(2 * pi) + sum(abs2, eps_true)) - T_obs * log(0.02)
            @test ll_inv1 ≈ ll_exact1 atol=1e-10

            # Error guards: non-square & nonzero H
            Z_nz, d_nz, H_nz = M._build_observation_equation(sol1.spec, [:y], [0.01])
            nlss_nz = M._build_nonlinear_state_space(sol1, Z_nz, d_nz, H_nz)
            @test_throws ArgumentError inversion_filter_loglik(nlss_nz, Matrix(y_sim'))
            Z_rect = [1.0; 1.0]
            nlss_rect = M._build_nonlinear_state_space(sol1, reshape(Z_rect, 2, 1), zeros(2), zeros(2, 2))
            @test_throws ArgumentError inversion_filter_loglik(nlss_rect, zeros(2, T_obs))

            # 4b. Order-2 & Order-3 nonlinear RBC inversion filter
            rbc = _make_rbc_economy()
            rbc_spec = M._economy_to_compiled_spec(rbc)
            rbc_spec = compute_steady_state(rbc_spec)
            sol2 = solve(rbc_spec; method=:perturbation, order=2)
            sol3 = solve(rbc_spec; method=:perturbation, order=3)

            rng = Random.Xoshiro(106408)
            shk_rbc = randn(rng, 30, 1)
            sim2 = simulate(sol2, 30; shock_draws=shk_rbc)
            y_idx2 = findfirst(==(:y), sol2.spec.endog)
            ll_inv2 = inversion_filter_loglik(sol2, sim2[:, y_idx2:y_idx2], [:y])
            @test isfinite(ll_inv2)
            @test inversion_filter_loglik(sol2, sim2[:, y_idx2:y_idx2], [:y]) == ll_inv2  # deterministic

            sim3 = simulate(sol3, 30; shock_draws=shk_rbc)
            ll_inv3 = inversion_filter_loglik(sol3, sim3[:, y_idx2:y_idx2], [:y])
            @test isfinite(ll_inv3)

            # 4c. ProjectionSolution inversion filter
            sol_proj = solve(ar_ss; method=:projection, degree=3, scale=5.0)
            ll_inv_proj = inversion_filter_loglik(sol_proj, y_sim, [:y])
            @test isfinite(ll_inv_proj)
            @test ll_inv_proj ≈ ll_exact1 atol=1e-4
        end
    end

    # =========================================================================
    # 5. Quadratic & Cubic Kalman Filters
    # =========================================================================
    @testset "5. Quadratic & Cubic Kalman Filters" begin
        _suppress_warnings() do
            @test_throws ArgumentError QuadraticKalmanFilter(init=:bad)
            @test_throws ArgumentError CubicKalmanFilter(n_gh=1)

            # 5a. Exact agreement (< 1e-10) with linear Kalman on linear AR(1) (H > 0, H == 0, NaN)
            ar_spec = @model QKFLinearTest begin
                @parameters rho = 0.85 sigma = 0.03
                @variables y
                @shocks e
                @equations begin
                    y[t] = rho * y[t - 1] + sigma * e[t]
                end
                @steady_state begin
                    y = 0.0
                end
            end
            ar_ss = compute_steady_state(ar_spec)
            sol_lin = solve(ar_ss; method=:gensys)
            sol2_lin = solve(ar_ss; method=:perturbation, order=2)
            sol3_lin = solve(ar_ss; method=:perturbation, order=3)

            rng = Random.Xoshiro(106409)
            sim_lin = simulate(sol_lin, 40; rng=rng)
            data_lin = Matrix(sim_lin')

            for me in ([0.015], nothing)
                Z, d, H = M._build_observation_equation(sol_lin.spec, [:y], me)
                ss_lin = M._build_state_space(sol_lin, Z, d, H)
                ll_kf = M._kalman_loglikelihood(ss_lin, data_lin)
                ll_qkf = quadratic_kalman_loglik(sol2_lin, sim_lin, [:y]; measurement_error=me)
                ll_ckf = cubic_kalman_loglik(sol3_lin, sim_lin, [:y]; measurement_error=me)
                @test ll_qkf ≈ ll_kf atol=1e-10
                @test ll_ckf ≈ ll_kf atol=1e-10
            end

            # NaN missing-data parity
            sim_nan = copy(sim_lin)
            sim_nan[7, 1] = NaN
            sim_nan[22, 1] = NaN
            Z_m, d_m, H_m = M._build_observation_equation(sol_lin.spec, [:y], [0.015])
            ll_kf_nan = M._kalman_loglikelihood(M._build_state_space(sol_lin, Z_m, d_m, H_m), Matrix(sim_nan'))
            @test quadratic_kalman_loglik(sol2_lin, sim_nan, [:y]; measurement_error=[0.015]) ≈ ll_kf_nan atol=1e-10
            @test cubic_kalman_loglik(sol3_lin, sim_nan, [:y]; measurement_error=[0.015]) ≈ ll_kf_nan atol=1e-10

            # 5b. Nonlinear RBC order 2 (QKF) and order 3 (CKF)
            rbc = _make_rbc_economy()
            rbc_spec = compute_steady_state(M._economy_to_compiled_spec(rbc))
            sol2_rbc = solve(rbc_spec; method=:perturbation, order=2)
            sol3_rbc = solve(rbc_spec; method=:perturbation, order=3)

            rng = Random.Xoshiro(106410)
            sim_rbc = simulate(sol3_rbc, 35; rng=rng)
            y_idx = findfirst(==(:y), sol3_rbc.spec.endog)
            c_idx = findfirst(==(:c), sol3_rbc.spec.endog)
            obs_mat = sim_rbc[:, [y_idx, c_idx]]

            ll_qkf_rbc = quadratic_kalman_loglik(sol2_rbc, obs_mat, [:y, :c]; measurement_error=[0.01, 0.01])
            ll_ckf_rbc = cubic_kalman_loglik(sol3_rbc, obs_mat, [:y, :c]; measurement_error=[0.01, 0.01])
            @test isfinite(ll_qkf_rbc)
            @test isfinite(ll_ckf_rbc)
            # CKF delegates to QKF for order <= 2
            @test cubic_kalman_loglik(sol2_rbc, obs_mat, [:y, :c]; measurement_error=[0.01, 0.01]) ≈ ll_qkf_rbc atol=1e-12
            # Zero ME with single observable
            @test isfinite(quadratic_kalman_loglik(sol2_rbc, obs_mat[:, 1:1], [:y]; measurement_error=nothing))
            @test isfinite(cubic_kalman_loglik(sol3_rbc, obs_mat[:, 1:1], [:y]; measurement_error=nothing))
        end
    end

    # =========================================================================
    # 6. Tempered Particle Filter
    # =========================================================================
    @testset "6. Tempered Particle Filter (Herbst & Schorfheide 2019)" begin
        _suppress_warnings() do
            @test_throws ArgumentError TemperedParticleFilter(n_particles=1)
            @test_throws ArgumentError TemperedParticleFilter(r_star=1.0)
            @test_throws ArgumentError TemperedParticleFilter(target_acc=1.0)

            ar_spec = @model TPFTestMod begin
                @parameters rho = 0.85 sigma = 0.05
                @variables y
                @shocks e
                @equations begin
                    y[t] = rho * y[t - 1] + sigma * e[t]
                end
                @steady_state begin
                    y = 0.0
                end
            end
            ar_ss = compute_steady_state(ar_spec)
            sol_lin = solve(ar_ss; method=:gensys)
            sol2 = solve(ar_ss; method=:perturbation, order=2)
            sol_proj = solve(ar_ss; method=:projection, degree=3, scale=5.0)

            rng = Random.Xoshiro(106411)
            sim_tpf = simulate(sol_lin, 25; rng=rng)
            data_tpf = Matrix(sim_tpf')

            # Small ME forces multi-stage within-period tempering; TPF tracks exact Kalman accurately
            me_small = [0.005]
            Z, d, H = M._build_observation_equation(sol_lin.spec, [:y], me_small)
            ll_exact = M._kalman_loglikelihood(M._build_state_space(sol_lin, Z, d, H), data_tpf)

            rng = Random.Xoshiro(106412)
            ll_tpf_lin = tempered_particle_filter_loglik(
                sol_lin, sim_tpf, [:y]; measurement_error=me_small,
                filter=TemperedParticleFilter(n_particles=150, r_star=2.0, n_mh_steps=1), rng=rng)
            @test isfinite(ll_tpf_lin)
            @test abs(ll_tpf_lin - ll_exact) < 5.0

            # Missing data (NaN) handled cleanly
            sim_tpf_nan = copy(sim_tpf)
            sim_tpf_nan[5, 1] = NaN
            rng = Random.Xoshiro(106413)
            ll_tpf_nan = tempered_particle_filter_loglik(
                sol_lin, sim_tpf_nan, [:y]; measurement_error=me_small,
                filter=TemperedParticleFilter(n_particles=100), rng=rng)
            @test isfinite(ll_tpf_nan)

            # Perturbation order 2 & ProjectionSolution
            rng = Random.Xoshiro(106414)
            ll_tpf_p2 = tempered_particle_filter_loglik(
                sol2, sim_tpf, [:y]; measurement_error=[0.01],
                filter=TemperedParticleFilter(n_particles=100), rng=rng)
            @test isfinite(ll_tpf_p2)

            rng = Random.Xoshiro(106415)
            ll_tpf_proj = tempered_particle_filter_loglik(
                sol_proj, sim_tpf, [:y]; measurement_error=[0.01],
                filter=TemperedParticleFilter(n_particles=80), rng=rng)
            @test isfinite(ll_tpf_proj)

            # Zero ME guard
            Z0, d0, H0 = M._build_observation_equation(sol_lin.spec, [:y], nothing)
            ss0 = M._build_state_space(sol_lin, Z0, d0, H0)
            @test_throws ArgumentError tempered_particle_filter_loglik(ss0, data_tpf)
        end
    end

    # =========================================================================
    # 7. Compressed Symmetric Kronecker Buffers & CSMC Workspace Reuse
    # =========================================================================
    @testset "7. Compressed symmetric Kronecker buffers & CSMC reuse" begin
        nv = 5
        N = 32
        nsym2 = nv * (nv + 1) ÷ 2          # 15 vs 25
        nsym3 = nv * (nv + 1) * (nv + 2) ÷ 6  # 35 vs 125 (~3.6x here, ~6x for large nv)

        # Workspace allocation & resize with compressed=true
        ws_c = M._allocate_pf_workspace(Float64, 4, 2, 2, N; nv=nv, nx=3, order=3, compressed=true)
        @test size(ws_c.kron_buffer) == (nsym2, N)
        @test size(ws_c.kron3_buffer) == (nsym3, N)
        @test ws_c.reference_trajectory === nothing
        M._resize_pf_workspace!(ws_c, 64)
        @test size(ws_c.kron_buffer) == (nsym2, 64)
        @test size(ws_c.kron3_buffer) == (nsym3, 64)

        # Exact mathematical equivalence against full Kronecker (even on asymmetric M2/M3)
        rng = Random.Xoshiro(106416)
        V = randn(rng, nv, N)
        M2 = randn(rng, 3, nv^2)
        M3 = randn(rng, 3, nv^3)

        kb_full2 = zeros(Float64, nv^2, N)
        kb_full3 = zeros(Float64, nv^3, N)
        M._fill_kron_buffer!(kb_full2, V, nv)
        M._fill_kron3_buffer!(kb_full3, V, nv)

        kb_sym2 = zeros(Float64, nsym2, N)
        kb_sym3 = zeros(Float64, nsym3, N)
        M._fill_kron_sym2!(kb_sym2, V, nv)
        M._fill_kron_sym3!(kb_sym3, V, nv)

        M2_sym = M._fold_sym2_matrix(M2, nv)
        M3_sym = M._fold_sym3_matrix(M3, nv)
        @test size(M2_sym) == (3, nsym2)
        @test size(M3_sym) == (3, nsym3)
        @test M2_sym * kb_sym2 ≈ M2 * kb_full2 atol=1e-13
        @test M3_sym * kb_sym3 ≈ M3 * kb_full3 atol=1e-13

        # Pruned Order-2 & Order-3 transition with compressed workspace matches simulate()
        _suppress_warnings() do
            rbc = _make_rbc_economy()
            rbc_spec = compute_steady_state(M._economy_to_compiled_spec(rbc))
            for ord in (2, 3)
                sol_o = solve(rbc_spec; method=:perturbation, order=ord)
                Z_o, d_o, H_o = M._build_observation_equation(sol_o.spec, [:y], [0.01])
                nlss_o = M._build_nonlinear_state_space(sol_o, Z_o, d_o, H_o)
                nx_o = length(sol_o.state_indices)
                n_endog_o = sol_o.spec.n_endog
                n_eps_o = sol_o.spec.n_exog
                nv_o = nx_o + n_eps_o
                ws_o = M._allocate_pf_workspace(Float64, n_endog_o, 1, n_eps_o, 1;
                                                nv=nv_o, nx=nx_o, order=ord, compressed=true)
                fill!(ws_o.particles_fo, 0.0)
                ws_o.particles_so !== nothing && fill!(ws_o.particles_so, 0.0)
                ws_o.particles_to !== nothing && fill!(ws_o.particles_to, 0.0)
                sc_o = M._build_sym_nl_coeffs(nlss_o)

                rng = Random.Xoshiro(106417 + ord)
                shocks_o = randn(rng, 10, n_eps_o)
                sim_o = simulate(sol_o, 10; shock_draws=shocks_o)
                for t in 1:10
                    ws_o.shocks[:, 1] .= shocks_o[t, :]
                    M._pf_transition_pruned!(ws_o, nlss_o; sym_coeffs=sc_o)
                    @test ws_o.particles[:, 1] .+ sol_o.steady_state ≈ sim_o[t, :] atol=1e-11
                end
            end

            # CSMC history buffer reuse across repeated calls
            ar_spec = compute_steady_state(M._economy_to_compiled_spec(_make_ar1_economy()))
            sol_ar = solve(ar_spec; method=:gensys)
            Z_a, d_a, H_a = M._build_observation_equation(sol_ar.spec, [:y], [0.05])
            ss_a = M._build_state_space(sol_ar, Z_a, d_a, H_a)
            rng = Random.Xoshiro(106420)
            data_a = Matrix(simulate(sol_ar, 15; rng=rng)')
            ws_cs = M._allocate_pf_workspace(Float64, 1, 1, 1, 30; T_obs=15)
            M._bootstrap_particle_filter!(ws_cs, ss_a, data_a, 15; store_trajectory=true, rng=rng)
            ll_c1 = M._conditional_smc!(ws_cs, ss_a, data_a, 15; rng=rng)
            p_ref = ws_cs.csmc_particles_hist
            a_ref = ws_cs.csmc_ancestors_hist
            @test isfinite(ll_c1) && p_ref !== nothing && a_ref !== nothing
            ll_c2 = M._conditional_smc!(ws_cs, ss_a, data_a, 15; rng=rng)
            @test isfinite(ll_c2)
            @test ws_cs.csmc_particles_hist === p_ref
            @test ws_cs.csmc_ancestors_hist === a_ref
        end
    end

    # =========================================================================
    # 8. SMC / SMC² Upgrades (#1064, #1067) & Bridge Guard (#1065 part 3)
    # =========================================================================
    @testset "8. SMC partitioning, MALA/HMC mutation, Kalman DA & SMC² bridge guard" begin
        # 8a. Partition-aware _build_block_proposals + Cholesky conditional covariance accuracy
        Sigma = [1.0 0.4 0.2; 0.4 0.8 -0.1; 0.2 -0.1 0.6]
        rng = Random.Xoshiro(106421)
        fixed_b = [[1, 2], [3]]
        blks, bLs = M._build_block_proposals(Sigma, 2, rng;
                                             block_strategy=:partitioned,
                                             fixed_blocks=fixed_b)
        @test blks == fixed_b
        # Verify exact Schur complement Σ_{b|-b} = Σ_{bb} - Σ_{b,-b} Σ_{-b,-b}^{-1} Σ_{-b,b}
        for (b, I_b) in enumerate(blks)
            I_neg = setdiff(1:3, I_b)
            S_cond = Sigma[I_b, I_b] - Sigma[I_b, I_neg] * (Sigma[I_neg, I_neg] \ Sigma[I_neg, I_b])
            @test Matrix(bLs[b] * bLs[b]') ≈ S_cond atol=1e-12
        end

        # 8b. Gradient-based SMC mutation (:mala and :hmc) on Gaussian target
        mu_g = [0.6, -0.4]
        Sig_g = [0.04 0.01; 0.01 0.04]
        Prec_g = inv(Sig_g)
        ll_g(th::Vector{Float64}) = -0.5 * dot(th .- mu_g, Prec_g * (th .- mu_g)) - 0.5 * (2 * log(2π) + logdet(Sig_g))
        grad_g(th::Vector{Float64}) = (ll_g(th), -(Prec_g * (th .- mu_g)))
        prior_g = M._build_bayes_prior(Dict(:a => Normal(0.0, 1.0), :b => Normal(0.0, 1.0)))

        for mut in (:mala, :hmc)
            rng = Random.Xoshiro(106422)
            st_g = M._smc_from_likelihood(ll_g, prior_g.param_names, prior_g, [0.0, 0.0];
                                          n_smc=120, n_mh_steps=1, mutation=mut,
                                          grad_fn=grad_g, hmc_n_leapfrog=3, rng=rng)
            @test isfinite(st_g.log_marginal_likelihood)
            @test length(st_g.acceptance_rates) >= 1
            pmean = vec(mean(st_g.theta_particles; dims=2))
            @test pmean ≈ mu_g atol=0.15
        end

        # 8c. End-to-end estimate_dsge_bayes: filter=:inversion/:qkf/:ckf/:tpf,
        #     delayed_acceptance=:kalman, and #1065 bridge-sampling guard on :smc2
        _suppress_warnings() do
            ar_econ = _make_ar1_economy()
            rng = Random.Xoshiro(106423)
            sol_ar = solve(ar_econ, Perturbation(; order=1))
            sim_ar = simulate(sol_ar, 25; rng=rng)
            data_ar = sim_ar[:, 1:1]
            priors_ar = Dict(:rho => BetaMS(0.75, 0.08))

            # Deterministic nonlinear filters in estimate_dsge_bayes
            res_inv = estimate_dsge_bayes(ar_econ, data_ar, Dict(:rho => 0.75);
                priors=priors_ar, method=:smc, filter=:inversion,
                observables=[:y], measurement_error=nothing,
                n_draws=40, seed=106424)
            @test isfinite(res_inv.log_marginal_likelihood)

            res_qkf = estimate_dsge_bayes(ar_econ, data_ar, Dict(:rho => 0.75);
                priors=priors_ar, method=:smc, filter=:qkf,
                observables=[:y], measurement_error=[0.02],
                n_draws=40, seed=106425)
            @test isfinite(res_qkf.log_marginal_likelihood)
            # Bridge sampling on deterministic QKF posterior succeeds (dispatches to QKF)
            lml_qkf_bridge = marginal_likelihood(res_qkf; method=:bridge, seed=106426)
            @test isfinite(lml_qkf_bridge)

            res_ckf = estimate_dsge_bayes(ar_econ, data_ar, Dict(:rho => 0.75);
                priors=priors_ar, method=:smc, filter=:ckf,
                observables=[:y], measurement_error=[0.02],
                n_draws=30, seed=106427)
            @test isfinite(res_ckf.log_marginal_likelihood)

            # 1st-order Kalman Stage-1 delayed acceptance in SMC² + compressed workspace check
            spec_ar = compute_steady_state(M._economy_to_compiled_spec(ar_econ))
            prior_ar = M._build_bayes_prior(priors_ar)
            rng = Random.Xoshiro(106428)
            st_da_k = M._smc2_sample(spec_ar, Matrix(data_ar'), prior_ar.param_names, prior_ar, [0.75];
                n_smc=30, n_particles=40, n_mh_steps=1,
                observables=[:y], measurement_error=[0.05],
                solver=:perturbation, solver_kwargs=(order=2,),
                delayed_acceptance=:kalman, rng=rng)
            @test isfinite(st_da_k.log_marginal_likelihood)
            @test st_da_k.n_lik_evals >= 30
            # Dead CSMC trajectory buffer eliminated & compressed Kronecker buffers active
            @test all(ws -> ws.reference_trajectory === nothing, st_da_k.pf_workspace_pool)
            @test all(ws -> ws.kron_buffer !== nothing && size(ws.kron_buffer, 1) == 3, st_da_k.pf_workspace_pool)

            # SMC² via estimate_dsge_bayes with delayed_acceptance=:kalman & filter=:tpf
            res_smc2 = estimate_dsge_bayes(ar_econ, data_ar, Dict(:rho => 0.75);
                priors=priors_ar, method=:smc2, filter=:tpf,
                observables=[:y], measurement_error=[0.05],
                solver=:perturbation, solver_kwargs=(order=2,),
                delayed_acceptance=:kalman,
                n_draws=25, n_particles=30, seed=106429)
            @test res_smc2.method === :smc2
            @test isfinite(res_smc2.log_marginal_likelihood)
            @test marginal_likelihood(res_smc2) == res_smc2.log_marginal_likelihood

            # #1065 part 3: bridge sampling on :smc2 throws actionable ArgumentError
            @test_throws ArgumentError marginal_likelihood(res_smc2; method=:bridge)
        end
    end

end
