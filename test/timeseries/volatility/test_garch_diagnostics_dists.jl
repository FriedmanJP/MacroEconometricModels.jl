# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using LinearAlgebra
using StatsAPI

# Helper: standardized innovation draw (unit variance): Gaussian or Student-t(5)
_std_innov(rng, innov) = innov === :t5 ?
    (randn(rng) / sqrt(sum(abs2, randn(rng, 5)) / 5)) / sqrt(5 / 3) :
    randn(rng)

# rng-controllable GARCH(1,1) simulator with selectable innovation distribution
function _sim_garch11_innov(rng, n; omega=0.01, alpha1=0.05, beta1=0.90, mu=0.0, innov=:gauss)
    y = zeros(n); h = zeros(n)
    h[1] = omega / (1.0 - alpha1 - beta1)
    y[1] = mu + sqrt(h[1]) * _std_innov(rng, innov)
    for t in 2:n
        h[t] = omega + alpha1 * (y[t-1] - mu)^2 + beta1 * h[t-1]
        y[t] = mu + sqrt(h[t]) * _std_innov(rng, innov)
    end
    y
end

# =============================================================================
# Volatility Diagnostics Tests
# =============================================================================

@testset "Volatility Diagnostics" begin
    @testset "ARCH-LM on white noise, ARCH data & fitted model" begin
        rng = Xoshiro(606)
        res_wn = test_arch_lm(randn(rng, 500), 5)
        @test res_wn.pvalue > 0.01
        @test res_wn.q == 5
        @test res_wn.statistic >= 0

        y_arch = simulate_arch1(; n=1000, omega=0.1, alpha1=0.5, seed=607)
        res_arch = test_arch_lm(y_arch, 5)
        @test res_arch.pvalue < 0.05

        y_fit = simulate_arch1(; n=500, omega=0.1, alpha1=0.3, seed=608)
        m = estimate_arch(y_fit, 1)
        res_m = test_arch_lm(m, 5)
        @test res_m.statistic >= 0
        @test 0 <= res_m.pvalue <= 1

        @test_throws ArgumentError test_arch_lm(randn(Xoshiro(13), 5), 10)
        @test_throws ArgumentError test_arch_lm(randn(Xoshiro(14), 100), 0)
    end

    @testset "Ljung-Box squared on white noise, ARCH data & fitted model" begin
        rng = Xoshiro(609)
        res_wn = test_ljung_box_squared(randn(rng, 500); lags=10)
        @test res_wn.pvalue > 0.01
        @test res_wn.lags == 10
        @test res_wn.statistic >= 0

        y_arch = simulate_arch1(; n=1000, omega=0.1, alpha1=0.5, seed=610)
        z = y_arch ./ std(y_arch)
        @test test_ljung_box_squared(z; lags=10).pvalue < 0.05

        y_g = simulate_garch11(; n=500, omega=0.01, alpha1=0.05, beta1=0.90, seed=611)
        m = estimate_garch(y_g, 1, 1)
        res_m = test_ljung_box_squared(m; lags=10)
        @test res_m.statistic >= 0
        @test 0 <= res_m.pvalue <= 1
    end
end

# =============================================================================
# News Impact Curve Tests
# =============================================================================

@testset "News impact curve" begin
    y = simulate_garch11(; n=500, omega=0.01, alpha1=0.05, beta1=0.90, seed=707)

    @testset "GARCH NIC symmetry & custom range" begin
        m = estimate_garch(y, 1, 1)
        nic = news_impact_curve(m)
        @test length(nic.shocks) == 200
        @test length(nic.variance) == 200
        @test all(nic.variance .> 0)
        @test abs(nic.variance[1] - nic.variance[end]) / nic.variance[1] < 0.1

        nic_c = news_impact_curve(m; range=(-5.0, 5.0), n_points=100)
        @test length(nic_c.shocks) == 100
    end

    @testset "GJR-GARCH NIC asymmetry" begin
        rng = Xoshiro(708)
        y_gjr = dgp_garch_family(rng; kind=:gjr, omega=0.01, alpha=0.03,
                                 gamma=0.1, beta=0.85, T=1000).y
        m = estimate_gjr_garch(y_gjr, 1, 1)
        nic = news_impact_curve(m)
        @test nic.variance[1] > nic.variance[end]
    end

    @testset "EGARCH NIC" begin
        m = estimate_egarch(y, 1, 1)
        nic = news_impact_curve(m)
        @test length(nic.shocks) == 200
        @test all(nic.variance .> 0)
    end
end

# =============================================================================
# GARCH-family QMLE sandwich SEs (Bollerslev–Wooldridge 1992) — T074 / #173
# =============================================================================

@testset "GARCH QMLE sandwich SEs (BW 1992) & covariance cache" begin
    Mod = MacroEconometricModels

    # (a) Backward-compat: cov_type=:hessian reproduces the inverse-Hessian formula
    yg = _sim_garch11_innov(Xoshiro(11), 1500)
    mg = estimate_garch(yg, 1, 1)
    params_opt = vcat(mg.mu, log(mg.omega), log.(mg.alpha), log.(mg.beta))
    Hn = Mod._numerical_hessian(p -> Mod._garch_negloglik(p, mg.y, 1, 1), params_opt)
    Cn = Mod.robust_inv(Hn)
    se_h = stderror(mg; cov_type=:hessian)
    @test se_h[1] ≈ sqrt(max(Cn[1, 1], 0.0)) rtol=1e-8
    @test se_h[2] ≈ mg.omega   * sqrt(max(Cn[2, 2], 0.0)) rtol=1e-8
    @test se_h[3] ≈ mg.alpha[1] * sqrt(max(Cn[3, 3], 0.0)) rtol=1e-8
    @test se_h[4] ≈ mg.beta[1]  * sqrt(max(Cn[4, 4], 0.0)) rtol=1e-8

    # (b) Structural: default == :robust; transform-space sandwich is symmetric & PSD
    @test stderror(mg) ≈ stderror(mg; cov_type=:robust)
    se_r = stderror(mg; cov_type=:robust)
    @test all(isfinite, se_r) && all(se_r .> 0)
    S = Mod.ForwardDiff.jacobian(θ -> Mod._garch_loglik_contribs(θ, mg.y, 1, 1), params_opt)
    V = Mod._qmle_sandwich_cov(Hn, S)
    @test V ≈ V' rtol=1e-8
    @test all(diag(V) .>= 0)
    @test_throws ArgumentError stderror(mg; cov_type=:bogus)

    # (c) Correct-spec (Gaussian, large n): robust ≈ hessian up to sampling noise
    mg2 = estimate_garch(_sim_garch11_innov(Xoshiro(77), 4000), 1, 1)
    sr2 = stderror(mg2; cov_type=:robust)
    sh2 = stderror(mg2; cov_type=:hessian)
    @test all(0.6 .<= sr2 ./ sh2 .<= 1.6)

    # (d) Fat-tail divergence: t(5) innovations inflate OPG meat relative to H
    mt = estimate_garch(_sim_garch11_innov(Xoshiro(2024), 3000;
                                           omega=0.02, alpha1=0.08, beta1=0.90, innov=:t5), 1, 1)
    srt = stderror(mt; cov_type=:robust)
    sht = stderror(mt; cov_type=:hessian)
    @test all(isfinite, srt) && all(srt .> 0)
    @test max(abs(srt[3] - sht[3]) / sht[3], abs(srt[4] - sht[4]) / sht[4]) > 0.05
    @test srt[3] > sht[3]
    @test srt[4] > sht[4]
    @test srt[2] > sht[2]

    # (e) Monte-Carlo dispersion oracle under t(5) misspecification
    R = 120; nrep = 1200
    ahat = Float64[]; ser = Float64[]; seh = Float64[]
    for r in 1:R
        yr = _sim_garch11_innov(Xoshiro(3000 + r), nrep;
                                omega=0.02, alpha1=0.08, beta1=0.90, innov=:t5)
        mr = try; estimate_garch(yr, 1, 1); catch; continue; end
        mr.converged || continue
        a = stderror(mr; cov_type=:robust); b = stderror(mr; cov_type=:hessian)
        (all(isfinite, a) && all(isfinite, b)) || continue
        push!(ahat, mr.alpha[1]); push!(ser, a[3]); push!(seh, b[3])
    end
    @test length(ahat) >= 25
    sigma_mc = std(ahat)
    @test mean(seh) < sigma_mc
    @test mean(ser) - mean(seh) > 0.5 * (sigma_mc - mean(seh))

    # EGARCH / GJR sandwich smoke
    ye = _sim_garch11_innov(Xoshiro(303), 1200)
    me = estimate_egarch(ye, 1, 1)
    se_e = stderror(me; cov_type=:robust)
    se_eh = stderror(me; cov_type=:hessian)
    @test length(se_e) == 5 && all(isfinite, se_e) && all(se_e .> 0)
    @test all(0.6 .<= se_e ./ se_eh .<= 1.6)
    @test any(se_e .!= se_eh)

    mj = estimate_gjr_garch(ye, 1, 1)
    se_j = stderror(mj; cov_type=:robust)
    se_jh = stderror(mj; cov_type=:hessian)
    @test length(se_j) == 5 && all(isfinite, se_j) && all(se_j .> 0)
    @test all(0.6 .<= se_j ./ se_jh .<= 1.6)
    @test any(se_j .!= se_jh)

    # T090 SUB-5: GARCH/EGARCH/GJR covariance cache
    @testset "T090 SUB-5: GARCH/EGARCH/GJR covariance cache" begin
        yv = simulate_garch11(; n=400, omega=0.05, alpha1=0.10, beta1=0.80, seed=19005)
        for (est, kfun) in ((y -> estimate_garch(y, 1, 1), m -> 2 + m.q + m.p),
                            (y -> estimate_egarch(y, 1, 1), m -> 2 + 2m.q + m.p),
                            (y -> estimate_gjr_garch(y, 1, 1), m -> 2 + 2m.q + m.p))
            m = est(yv)
            k = kfun(m)
            @test size(m.param_vcov) == (k, k)
            @test all(isfinite, m.param_vcov)

            se_cached = stderror(m)
            @test se_cached == stderror(m)

            nan_vcov = fill(NaN, k, k)
            m_nocache = if m isa GARCHModel
                GARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.beta,
                           m.conditional_variance, m.standardized_residuals,
                           m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                           m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            elseif m isa EGARCHModel
                EGARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.gamma, m.beta,
                            m.conditional_variance, m.standardized_residuals,
                            m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                            m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            else
                GJRGARCHModel(m.y, m.p, m.q, m.mu, m.omega, m.alpha, m.gamma, m.beta,
                              m.conditional_variance, m.standardized_residuals,
                              m.residuals, m.fitted, m.loglik, m.aic, m.bic,
                              m.method, m.converged, m.iterations, nan_vcov, m.dist, m.shape)
            end
            @test all(isnan, m_nocache.param_vcov)
            @test se_cached == stderror(m_nocache)
            @test length(stderror(m; cov_type=:hessian)) == k
        end
    end
end

# =============================================================================
# Student-t and GED GARCH likelihoods (#363/T264)
# =============================================================================

@testset "Student-t and GED GARCH likelihoods (#363/T264)" begin
    M = MacroEconometricModels
    nrm(z) = -(log(2π) + z^2) / 2

    @testset "densities are standardized to unit variance" begin
        function moments(f; bound=400.0, N=400001)
            a, b = -bound, bound
            h = (b - a) / (N - 1)
            xs = [a + i * h for i in 0:(N - 1)]
            fx = [exp(f(x)) for x in xs]
            w = [i == 0 || i == N - 1 ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0) for i in 0:(N - 1)]
            (sum(w .* fx) * h / 3, sum(w .* xs .^ 2 .* fx) * h / 3)
        end
        for nu in (5.0, 10.0, 50.0)
            m0, m2 = moments(z -> M._std_t_logpdf(z, nu))
            @test m0 ≈ 1.0 atol = 1e-6
            @test m2 ≈ 1.0 atol = 1e-3
        end
        for nu in (1.0, 1.5, 2.0, 4.0)
            m0, m2 = moments(z -> M._std_ged_logpdf(z, nu))
            @test m0 ≈ 1.0 atol = 1e-5
            @test m2 ≈ 1.0 atol = 1e-6
        end
    end

    @testset "known limiting cases" begin
        for z in -5.0:0.25:5.0
            @test M._std_ged_logpdf(z, 2.0) ≈ nrm(z) atol = 1e-12
            @test M._std_ged_logpdf(z, 1.0) ≈ log(1 / sqrt(2)) - sqrt(2) * abs(z) atol = 1e-12
            @test M._std_t_logpdf(z, 1e7) ≈ nrm(z) atol = 1e-4
            @test M._vol_innov_logpdf(z, :normal, 0.0) ≈ nrm(z) atol = 1e-14
        end
        @test M._std_t_logpdf(5.0, 4.0) > nrm(5.0)
        @test M._std_ged_logpdf(5.0, 1.0) > nrm(5.0)
        @test M._std_t_logpdf(0.0, 4.0) > M._std_t_logpdf(0.0, 1e7)
        @test M._std_ged_logpdf(0.0, 1.0) > M._std_ged_logpdf(0.0, 2.0)
    end

    @testset "shape transforms respect their constraints" begin
        for nu in (2.5, 5.0, 30.0)
            @test M._vol_shape_transform(M._vol_shape_inverse(nu, :student_t), :student_t) ≈ nu atol = 1e-10
        end
        for nu in (0.5, 1.0, 2.0, 5.0)
            @test M._vol_shape_transform(M._vol_shape_inverse(nu, :ged), :ged) ≈ nu atol = 1e-10
        end
        for x in (-500.0, -50.0, -5.0, 0.0, 5.0, 500.0)
            @test M._vol_shape_transform(x, :student_t) > 2
            @test isfinite(M._vol_shape_transform(x, :student_t))
            @test M._vol_shape_transform(x, :ged) > 0
            @test isfinite(M._vol_shape_transform(x, :ged))
        end
        @test M._vol_dist_nparams(:normal) == 0
        @test M._vol_dist_nparams(:student_t) == 1
        @test M._vol_dist_nparams(:ged) == 1
        @test_throws ArgumentError M._vol_dist_check(:bogus)
    end

    @testset "the dist-aware likelihood reduces to the Gaussian one" begin
        rng = Random.Xoshiro(9); n = 500
        h = 0.5 .+ rand(rng, n)
        rsq = (h .* randn(rng, n) .^ 2)
        @test M._vol_negloglik_dist(h, rsq, n, :normal, 0.0) ≈
              M._volatility_negloglik(h, rsq, n) rtol = 1e-12
        @test M._vol_loglik_contribs_dist(h, rsq, :normal, 0.0) ≈
              M._volatility_loglik_contribs(h, rsq) rtol = 1e-12
    end

    @testset "recovers a known shape on simulated fat-tailed returns" begin
        function sim_t(n, om, al, be, nu; burn=2000, seed=4)
            rng = Random.Xoshiro(seed)
            N = n + burn; h = zeros(N); r = zeros(N)
            h[1] = om / (1 - al - be); sc = sqrt((nu - 2) / nu)
            for t in 2:N
                h[t] = om + al * r[t-1]^2 + be * h[t-1]
                r[t] = sqrt(h[t]) * (rand(rng, M.Distributions.TDist(nu)) * sc)
            end
            r[(burn + 1):end]
        end
        y = sim_t(2500, 0.05, 0.10, 0.85, 5.0)
        mn = estimate_garch(y, 1, 1)
        mt = estimate_garch(y, 1, 1; dist=:student_t)
        mg = estimate_garch(y, 1, 1; dist=:ged)

        @test mt.dist === :student_t && mg.dist === :ged && mn.dist === :normal
        @test isnan(mn.shape)
        @test mt.shape > 2 && isfinite(mt.shape)
        @test mg.shape > 0 && isfinite(mg.shape)
        @test isapprox(mt.shape, 5.0; atol=1.5)
        @test mg.shape < 2
        @test mt.loglik > mn.loglik && mg.loglik > mn.loglik
        @test mt.aic < mn.aic && mg.aic < mn.aic
        @test mt.aic ≈ -2 * mt.loglik + 2 * (2 + 1 + 1 + 1) rtol = 1e-10
        @test mn.aic ≈ -2 * mn.loglik + 2 * (2 + 1 + 1) rtol = 1e-10
        for m in (mn, mt, mg)
            @test m.omega > 0 && m.alpha[1] > 0 && m.beta[1] > 0
            @test m.alpha[1] + m.beta[1] < 1
            @test all(m.conditional_variance .> 0)
        end
    end

    @testset "EGARCH and GJR accept the same distributions" begin
        rng = Random.Xoshiro(21); n = 1200
        y = randn(rng, n) .* 0.5
        for f in (estimate_egarch, estimate_gjr_garch)
            mn = f(y, 1, 1)
            mt = f(y, 1, 1; dist=:student_t)
            @test mn.dist === :normal && isnan(mn.shape)
            @test mt.dist === :student_t
            @test isfinite(mt.shape) && mt.shape > 30
            @test isfinite(mt.loglik) && mt.loglik < 0
            @test mt.aic ≈ -2 * mt.loglik + 2 * dof(mt) atol = 1e-8
            @test mt.bic ≈ -2 * mt.loglik + dof(mt) * log(nobs(mt)) atol = 1e-8
            @test_throws ArgumentError f(y, 1, 1; dist=:bogus)
        end
    end

    @testset "C-06: non-Gaussian confint, vcov, Hessian SE, Nyblom & forecast" begin
        rng = Xoshiro(202606)
        # Simulate fat-tailed Student-t(5) GARCH(1,1) returns
        y_t = _sim_garch11_innov(rng, 1000; omega=0.02, alpha1=0.08, beta1=0.86, innov=:t5)

        for (est, name) in ((estimate_garch, :garch),
                            (estimate_egarch, :egarch),
                            (estimate_gjr_garch, :gjr))
            for dist in (:student_t, :ged)
                m = est(y_t, 1, 1; dist=dist)
                c = coef(m)
                se_r = stderror(m; cov_type=:robust)
                se_h = stderror(m; cov_type=:hessian)
                V = vcov(m)
                @test length(se_r) == length(c)
                @test length(se_h) == length(c)
                @test size(V) == (length(c), length(c))
                @test all(isfinite, se_r) && all(se_r .> 0)
                @test all(isfinite, se_h) && all(se_h .> 0)
                # confint MUST NOT throw DimensionMismatch (C-06 EGARCH(:student_t) crash!)
                ci = confint(m; level=0.95)
                @test size(ci) == (length(c), 2)
                @test all(ci[:, 1] .< c .< ci[:, 2])
                # AIC/BIC exact consistency with dof(m) including shape parameter
                @test aic(m) ≈ -2 * loglikelihood(m) + 2 * dof(m) atol=1e-8
                @test bic(m) ≈ -2 * loglikelihood(m) + dof(m) * log(nobs(m)) atol=1e-8
            end
        end

        # Hessian SE under :student_t uses the actual Student-t log-likelihood (not Gaussian)
        mt = estimate_garch(y_t, 1, 1; dist=:student_t)
        se_h_t = stderror(mt; cov_type=:hessian)
        p_gauss = vcat(mt.mu, log(mt.omega), log.(mt.alpha), log.(mt.beta))
        H_gauss = M._numerical_hessian(p -> M._garch_negloglik(p, mt.y, 1, 1), p_gauss)
        C_gauss = M.robust_inv(H_gauss)
        se_gauss_omega = mt.omega * sqrt(max(C_gauss[2, 2], 0.0))
        @test !isapprox(se_h_t[2], se_gauss_omega; rtol=1e-3)

        # Nyblom scores under Student-t sum near zero at the Student-t MLE (valid Brownian bridge)
        S_t = M._volatility_nyblom_scores(mt)
        @test size(S_t, 2) == dof(mt)
        @test norm(vec(sum(S_t; dims=1))) < 0.5
        ny_t = test_nyblom(mt)
        @test ny_t.k == dof(mt)
        @test isfinite(ny_t.joint) && ny_t.joint >= 0.0
        @test ny_t.joint < ny_t.cv_joint * 2.0

        # Non-Gaussian forecast draws genuine fat-tailed innovations (wider bands than Gaussian)
        m_t4 = GARCHModel(mt.y, 1, 1, 0.0, 0.02, [0.08], [0.86],
                          mt.conditional_variance, mt.standardized_residuals,
                          mt.residuals, mt.fitted, mt.loglik, mt.aic, mt.bic,
                          mt.method, true, 1, mt.param_vcov, :student_t, 4.0)
        m_n = GARCHModel(mt.y, 1, 1, 0.0, 0.02, [0.08], [0.86],
                         mt.conditional_variance, mt.standardized_residuals,
                         mt.residuals, mt.fitted, mt.loglik, mt.aic, mt.bic,
                         mt.method, true, 1, mt.param_vcov, :normal, NaN)
        fc_t4 = forecast(m_t4, 5; n_sim=1500, conf_level=0.95, rng=Xoshiro(202607))
        fc_n = forecast(m_n, 5; n_sim=1500, conf_level=0.95, rng=Xoshiro(202607))
        @test (fc_t4.ci_upper[5] - fc_t4.ci_lower[5]) > (fc_n.ci_upper[5] - fc_n.ci_lower[5])
    end

    @testset "H-01: EGARCH exact E|z| for Student-t and GED" begin
        # Exact closed-form E|z| matches Simpson numerical integration of |z| f(z)
        function num_abs_moment(logf; bound=100.0, N=100001)
            h = 2 * bound / (N - 1)
            acc = 0.0
            for i in 0:(N - 1)
                z = -bound + i * h
                w = (i == 0 || i == N - 1) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
                acc += w * abs(z) * exp(logf(z))
            end
            acc * h / 3.0
        end
        for nu in (4.0, 6.0, 15.0)
            @test M._vol_expected_abs_z(:student_t, nu) ≈
                  num_abs_moment(z -> M._std_t_logpdf(z, nu)) rtol=1e-4
            @test M._vol_expected_abs_z(:student_t, nu) < sqrt(2 / π)
        end
        for nu in (1.0, 1.5, 2.0, 3.0)
            @test M._vol_expected_abs_z(:ged, nu) ≈
                  num_abs_moment(z -> M._std_ged_logpdf(z, nu)) rtol=1e-4
        end
        @test M._vol_expected_abs_z(:ged, 2.0) ≈ sqrt(2 / π) rtol=1e-12
        @test M._vol_expected_abs_z(:ged, 1.0) ≈ 1 / sqrt(2) rtol=1e-12
    end

    @testset "H-09: news_impact_curve CGARCH φ, q>1 lags & non-stationary guard" begin
        y_nic = simulate_garch11(; n=600, omega=0.02, alpha1=0.08, beta1=0.85, seed=202609)
        # 1. CGARCH NIC must include m.phi: ω + (α + φ)(ε² - ω)
        mc = estimate_cgarch(y_nic)
        nic_c = news_impact_curve(mc; range=(-3.0, 3.0), n_points=51)
        expected_c = [max(mc.omega + (mc.alpha + mc.phi) * (e^2 - mc.omega), eps()) for e in nic_c.shocks]
        @test nic_c.variance ≈ expected_c rtol=1e-10

        # 2. GARCH(1, 2) NIC includes α₂ * h̄
        m12 = estimate_garch(y_nic, 1, 2)
        nic_12 = news_impact_curve(m12; range=(-2.0, 2.0), n_points=21)
        hbar = unconditional_variance(m12)
        expected_12 = [m12.omega + m12.alpha[1] * e^2 + (m12.alpha[2] + m12.beta[1]) * hbar for e in nic_12.shocks]
        @test nic_12.variance ≈ expected_12 rtol=1e-10

        # 3. Non-stationary GARCH model produces finite positive NIC (never NaN)
        m_ns = GARCHModel(m12.y, 1, 1, m12.mu, m12.omega, [0.5], [0.6],
                          m12.conditional_variance, m12.standardized_residuals,
                          m12.residuals, m12.fitted, m12.loglik, m12.aic, m12.bic,
                          m12.method, true, 1, m12.param_vcov[1:4, 1:4], :normal, NaN)
        nic_ns = news_impact_curve(m_ns; n_points=25)
        @test all(isfinite, nic_ns.shocks) && all(isfinite, nic_ns.variance) && all(nic_ns.variance .> 0)
    end

    @testset "dist=:normal is unchanged" begin
        rng = Random.Xoshiro(77); n = 1500
        y = randn(rng, n)
        m = estimate_garch(y, 1, 1)
        @test m.dist === :normal
        @test isnan(m.shape)
        @test m.aic ≈ -2 * m.loglik + 2 * 4 rtol = 1e-10
        @test_throws ArgumentError estimate_garch(y, 1, 1; dist=:bogus)
    end

    @testset "Wave 4B D6 & F5: test_sign_bias & test_nyblom zero-lag / floatmin guards" begin
        rng = Xoshiro(20410)
        y_sb = randn(rng, 200)
        z_sb = randn(rng, 200)
        z_nan = copy(z_sb); z_nan[5] = NaN
        @test_throws DataValidationError test_sign_bias(z_nan)
        # Constant-squared standardized residuals (|z| ≡ 1) -> ss_tot == 0, handled cleanly (no NaN)
        z_pm1 = [isodd(t) ? 1.0 : -1.0 for t in 1:80]
        sb_deg = test_sign_bias(z_pm1)
        @test isfinite(sb_deg.joint_statistic) && isfinite(sb_deg.joint_pvalue)

        # Nyblom-Hansen on a GARCH model with a zero alpha lag parameter does not produce NaN/Inf
        m_g = estimate_garch(y_sb, 1, 1)
        m_zero = GARCHModel(m_g.y, 1, 1, m_g.mu, m_g.omega, [0.0], [0.8],
                            m_g.conditional_variance, m_g.standardized_residuals,
                            m_g.residuals, m_g.fitted, m_g.loglik, m_g.aic, m_g.bic,
                            m_g.method, true, 1, m_g.param_vcov, :normal, NaN)
        nyb = test_nyblom(m_zero)
        @test isfinite(nyb.joint) && all(isfinite, nyb.individual)
    end
end
