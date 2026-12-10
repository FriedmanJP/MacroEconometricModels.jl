# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
using Distributions

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "SMM Estimation" begin

@testset "autocovariance_moments" begin
    rng = Random.Xoshiro(123)
    data = randn(rng, 500, 2)
    m = autocovariance_moments(data; lags=1)
    # k=2, lags=1: k*(k+1)/2 + k*lags = 3 + 2 = 5 moments
    @test length(m) == 5
    # First element: var(y1) — using 1/n divisor
    @test m[1] ≈ sum((data[:,1] .- mean(data[:,1])).^2) / 500 atol=1e-10
end

@testset "autocovariance_moments match VAR(1) population moments" begin
    # DGP-08 (#797): all five entries against closed-form truth — Γ₀ from the
    # Lyapunov equation, Γ₁ = A·Γ₀. T = 20000 keeps MC noise (≈6%) well inside
    # the 0.15 bound; the 1/n divisor + demeaning bias is O(1/T).
    A = [0.6 0.2; 0.1 0.5]
    S = [1.0 0.3; 0.3 0.8]
    Y = dgp_var(Random.Xoshiro(11); A=A, Sigma=S, T=20000).Y
    G0 = true_lyapunov_gamma0(A, S)
    G1 = A * G0
    m = autocovariance_moments(Y; lags=1)
    truth = [G0[1, 1], G0[1, 2], G0[2, 2], G1[1, 1], G1[2, 2]]
    @test length(m) == 5
    for i in 1:5
        @test isapprox(m[i], truth[i]; rtol=0.15)
    end
end

@testset "SMMModel construction and interface" begin
    theta = [0.5, 0.3]
    vcov_mat = [0.01 0.0; 0.0 0.02]
    n_moments = 5
    W = Matrix{Float64}(I, n_moments, n_moments)
    g_bar = zeros(n_moments)
    weighting = MacroEconometricModels.GMMWeighting{Float64}(:two_step, 100, 1e-8)

    smm = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, n_moments, 2, 200, weighting, W, g_bar,
        0.5, 0.48, true, 10, 5
    )

    @test coef(smm) == theta
    @test nobs(smm) == 200
    @test stderror(smm) ≈ sqrt.(diag(vcov_mat))
    @test smm.sim_ratio == 5

    io = IOBuffer()
    show(io, smm)
    str = String(take!(io))
    @test occursin("SMM", str)
end

@testset "SMMModel test_hansen_j" begin
    # DGP-08 (#797): test_hansen_j COMPUTES the χ² tail from the stored J — it never
    # echoes a stored p-value (the old 0.47 fabrication is gone).
    # 1 - cdf(Chisq(3), 2.5) = 0.4753 (verified against Distributions).
    theta = [0.5, 0.3]
    vcov_mat = [0.01 0.0; 0.0 0.02]
    n_moments = 5
    W = Matrix{Float64}(I, n_moments, n_moments)
    g_bar = zeros(n_moments)
    weighting = MacroEconometricModels.GMMWeighting{Float64}(:two_step, 100, 1e-8)

    # Overidentified case
    smm = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, n_moments, 2, 200, weighting, W, g_bar,
        2.5, 0.47, true, 10, 5
    )
    jt = test_hansen_j(smm)
    @test jt isa HansenJTestResult
    @test jt.df == 3  # 5 moments - 2 params
    @test jt.statistic == 2.5
    @test jt.pvalue ≈ 0.4753 atol=1e-4

    # Identity weighting: no valid χ² p-value (M-29 policy, mirrors GMMModel)
    weighting_id = MacroEconometricModels.GMMWeighting{Float64}(:identity, 100, 1e-8)
    smm_id = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, n_moments, 2, 200, weighting_id, W, g_bar,
        2.5, NaN, true, 10, 5
    )
    jt_id = test_hansen_j(smm_id)
    @test jt_id.statistic == 2.5
    @test isnan(jt_id.pvalue)
    @test jt_id.reject_05 == false
    @test hasproperty(jt_id, :message)

    # Just-identified case
    smm_just = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, 2, 2, 200, weighting,
        Matrix{Float64}(I, 2, 2), zeros(2),
        0.0, 1.0, true, 10, 5
    )
    jt_just = test_hansen_j(smm_just)
    @test jt_just.df == 0
    @test jt_just.statistic == 0.0
end

@testset "SMMModel is_overidentified and overid_df" begin
    theta = [0.5]
    vcov_mat = reshape([0.01], 1, 1)
    W = Matrix{Float64}(I, 3, 3)
    g_bar = zeros(3)
    weighting = MacroEconometricModels.GMMWeighting{Float64}(:identity, 100, 1e-8)

    smm = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, 3, 1, 100, weighting, W, g_bar,
        1.0, 0.6, true, 5, 3
    )
    @test MacroEconometricModels.is_overidentified(smm) == true
    @test MacroEconometricModels.overid_df(smm) == 2
end

@testset "SMMModel confint" begin
    theta = [0.5, 0.3]
    vcov_mat = [0.01 0.0; 0.0 0.04]
    n_moments = 5
    W = Matrix{Float64}(I, n_moments, n_moments)
    g_bar = zeros(n_moments)
    weighting = MacroEconometricModels.GMMWeighting{Float64}(:two_step, 100, 1e-8)

    smm = MacroEconometricModels.SMMModel{Float64}(
        theta, vcov_mat, n_moments, 2, 200, weighting, W, g_bar,
        0.5, 0.48, true, 10, 5
    )
    ci = confint(smm)
    @test size(ci) == (2, 2)
    # Default 90% CI (DEFAULT_CI_MICRO): se = (0.1, 0.2), z_0.95 ≈ 1.64485
    z90 = quantile(Normal(), 0.95)
    @test ci[1, :] ≈ [0.5 - z90 * 0.1, 0.5 + z90 * 0.1] atol=1e-4
    @test ci[2, :] ≈ [0.3 - z90 * 0.2, 0.3 + z90 * 0.2] atol=1e-4
    # Explicit 95% CI: z_0.975 = 1.9599…
    ci95 = confint(smm; level=0.95)
    @test ci95[1, :] ≈ [0.5 - 1.96 * 0.1, 0.5 + 1.96 * 0.1] atol=1e-4
    @test ci95[2, :] ≈ [0.3 - 1.96 * 0.2, 0.3 + 1.96 * 0.2] atol=1e-4
end

@testset "autocovariance_moment_contributions — mean identity" begin
    # HARD deterministic oracle: the per-observation contributions decompose the mean
    # moments exactly (vec(mean(H)) == autocovariance_moments) to machine precision.
    for lags in (1, 2)
        data = randn(Random.Xoshiro(11), 300, 2)
        H = autocovariance_moment_contributions(data; lags=lags)
        k = 2
        @test size(H) == (300, k*(k+1)÷2 + k*lags)
        @test vec(mean(H, dims=1)) ≈ autocovariance_moments(data; lags=lags) atol=1e-12
    end
    # Real-input conversion method
    Hi = autocovariance_moment_contributions(randn(Random.Xoshiro(3), 50, 1) .|> Float32 .|> Float64; lags=1)
    @test eltype(Hi) == Float64
end

@testset "smm_weighting_matrix" begin
    rng = Random.Xoshiro(42)
    data = randn(rng, 200, 2)
    cfn = d -> autocovariance_moment_contributions(d; lags=1)
    W = MacroEconometricModels.smm_weighting_matrix(data, cfn; hac=false)
    @test size(W) == (5, 5)
    @test issymmetric(round.(W, digits=10))  # approximately symmetric

    # Automatic bandwidth is now well-defined with genuine contributions (no NaN)
    W2 = MacroEconometricModels.smm_weighting_matrix(data, cfn; hac=true)
    @test size(W2) == (5, 5)
    # T159: kept — well-defined-bandwidth no-NaN IS the contract (stated above).
    @test all(isfinite, W2)
end

@testset "smm Ω full-rank, W ≠ identity" begin
    rng = Random.Xoshiro(42)
    data = randn(rng, 200, 2)
    cfn = d -> autocovariance_moment_contributions(d; lags=1)
    n_moments = 5
    Omega = MacroEconometricModels.smm_data_covariance(data, cfn; hac=false)
    # Ω is a genuine full-rank moment covariance, NOT the old ~1e-8·I fallback
    @test rank(Omega) == n_moments
    @test opnorm(Omega) > 1e-4
    W = MacroEconometricModels.smm_weighting_matrix(data, cfn; hac=false)
    # W is a genuine inverse (W·Ω ≈ I), not a scalar multiple of the identity
    @test maximum(abs, W - Diagonal(diag(W))) > 1e-6
    @test W * Omega ≈ Matrix(I, n_moments, n_moments) atol=1e-6
end

@testset "Ω magnitude analytic oracle (iid Gaussian)" begin
    # For iid N(0,σ²), the variance-moment contribution (x-μ)² has long-run variance
    # Var[(X-μ)²] = E[(X-μ)⁴] - σ⁴ = 3σ⁴ - σ⁴ = 2σ⁴ = 2.0 (σ=1). iid ⇒ bandwidth irrelevant.
    x = randn(Random.Xoshiro(2024), 4000, 1)
    cfn = d -> autocovariance_moment_contributions(d; lags=1)
    Omega = MacroEconometricModels.smm_data_covariance(x, cfn; hac=false)
    @test isapprox(Omega[1, 1], 2.0; rtol=0.15)
end

# Shared bounded two-step fit (#318): computed ONCE here and referenced by both
# the "AR(1) recovery" anchor and the "with bounds" testset — one n=500
# estimation instead of two near-identical ones.
_shared_bounded_fit = _suppress_warnings() do
    # DGP-08: data from the shared AR(1) simulator (was: bespoke zero-init loop).
    true_rho = 0.8
    true_sigma = 0.5
    T_obs = 500
    y = dgp_arima(Random.Xoshiro(42); phi=[true_rho], sigma=true_sigma,
                  T=T_obs).y
    data = reshape(y, :, 1)

    function sim_ar1(theta, T_periods, burn; rng=Random.default_rng())
        rho, sigma = theta
        sim = zeros(T_periods + burn)
        for t in 2:(T_periods + burn)
            sim[t] = rho * sim[t-1] + abs(sigma) * randn(rng)
        end
        reshape(sim[(burn+1):end], :, 1)
    end

    my_moments(d) = autocovariance_moments(d; lags=1)

    # Use bounds to properly constrain the parameter space:
    # rho in (-1, 1), sigma in (0, Inf)
    bounds = ParameterTransform([-1.0, 0.0], [1.0, Inf])
    estimate_smm(sim_ar1, my_moments, [0.5, 0.3], data;
                 sim_ratio=5, burn=100, weighting=:two_step,
                 contributions_fn=d -> autocovariance_moment_contributions(d; lags=1),
                 bounds=bounds,
                 rng=Random.Xoshiro(123))
end

@testset "estimate_smm — AR(1) recovery" begin
    true_rho = 0.8
    true_sigma = 0.5
    result = _shared_bounded_fit

    @test result isa SMMModel{Float64}
    @test result.converged
    @test abs(result.theta[1] - true_rho) < 0.15
    @test abs(result.theta[2] - true_sigma) < 0.15
    @test result.sim_ratio == 5
    @test length(stderror(result)) == 2
    @test all(stderror(result) .> 0)
    # Two-step W is a genuine Ω⁻¹, not the old 1e8·I fallback
    @test maximum(abs, result.W - Diagonal(diag(result.W))) > 1e-6
    # Folded from the "with bounds" testset (structural bound assertions)
    @test -1.0 < result.theta[1] < 1.0
    @test result.theta[2] > 0.0
end

@testset "estimate_smm — SE vs Monte-Carlo dispersion" begin
    # Statistical oracle: the reported two-step SMM SE must track the Monte-Carlo
    # dispersion of the point estimate across independent samples (loose rtol).
    _suppress_warnings() do
        true_rho = 0.7
        true_sigma = 0.5
        T_obs = 400
        cfn = d -> autocovariance_moment_contributions(d; lags=1)

        function sim_ar1(theta, T_periods, burn; rng=Random.default_rng())
            rho, sigma = theta
            sim = zeros(T_periods + burn)
            for t in 2:(T_periods + burn)
                sim[t] = rho * sim[t-1] + abs(sigma) * randn(rng)
            end
            reshape(sim[(burn+1):end], :, 1)
        end

        bounds = ParameterTransform([-1.0, 0.0], [1.0, Inf])
        R = 160
        rho_hat = Float64[]
        se_rho = Float64[]
        for r in 1:R
            # DGP-08: shared AR(1) data (was: bespoke loop).
            y = dgp_arima(Random.Xoshiro(5000 + r); phi=[true_rho],
                          sigma=true_sigma, T=T_obs).y
            res = estimate_smm(sim_ar1, d -> autocovariance_moments(d; lags=1),
                               [0.5, 0.4], reshape(y, :, 1);
                               sim_ratio=5, burn=100, weighting=:two_step,
                               contributions_fn=cfn, bounds=bounds,
                               rng=Random.Xoshiro(9000 + r))
            push!(rho_hat, res.theta[1])
            push!(se_rho, stderror(res)[1])
        end
        mc_std = std(rho_hat)
        mean_se = mean(se_rho)
        @test isapprox(mc_std, mean_se; rtol=0.35)
        # DGP-08 (#797, :300): the Monte-Carlo mean itself must be unbiased.
        @test abs(mean(rho_hat) - 0.7) < 0.02
    end
end

@testset "estimate_smm with bounds" begin
    # References the shared bounded two-step fit (#318): the two_step-without-
    # contributions_fn fallback branch it used to exercise stays covered by the
    # test_hansen_j and show/refs default-:two_step fits below.
    result = _shared_bounded_fit
    @test result.converged
    @test -1.0 < result.theta[1] < 1.0
    @test result.theta[2] > 0.0
end

@testset "estimate_smm — identity weighting" begin
    # DGP-08 (#797, :352 fix): the simulator takes σ as a parameter (it used
    # to hard-wire innov sd 1 against data with σ = 0.4) and data comes from
    # the shared AR(1) simulator. Both parameters must recover. T = 500: the
    # identity-weighted just-identified SMM needs it (drho 0.14 → 0.05 → 0.03
    # at T = 300/500/800; bound 0.1).
    _suppress_warnings() do
        y = dgp_arima(Random.Xoshiro(99); phi=[0.6], sigma=0.4, T=500).y
        data = reshape(y, :, 1)

        function sim_fn_identity(theta, T_periods, burn; rng=Random.default_rng())
            rho, sigma = theta[1], abs(theta[2])
            sim = zeros(T_periods + burn)
            for t in 2:(T_periods + burn)
                sim[t] = rho * sim[t-1] + sigma * randn(rng)
            end
            reshape(sim[(burn+1):end], :, 1)
        end

        result = estimate_smm(sim_fn_identity, d -> autocovariance_moments(d; lags=1),
                              [0.3, 1.0], data;
                              sim_ratio=5, burn=50, weighting=:identity,
                              rng=Random.Xoshiro(42))
        @test result isa SMMModel{Float64}
        @test abs(result.theta[1] - 0.6) < 0.1
        @test abs(result.theta[2] - 0.4) < 0.1
    end
end

@testset "test_hansen_j on SMMModel from estimate_smm" begin
    # DGP-08 (#797, :378): two-step WITHOUT contributions_fn falls back to
    # identity weighting (warns) — so the stored method is :identity and
    # test_hansen_j reports the M-29 NaN policy, not a χ² p-value.
    _suppress_warnings() do
        y = dgp_arima(Random.Xoshiro(42); phi=[0.7], sigma=0.5, T=300).y
        data = reshape(y, :, 1)

        function sim_fn_jtest(theta, T_periods, burn; rng=Random.default_rng())
            rho, sigma = theta
            sim = zeros(T_periods + burn)
            for t in 2:(T_periods + burn)
                sim[t] = rho * sim[t-1] + sigma * randn(rng)
            end
            reshape(sim[(burn+1):end], :, 1)
        end

        result = estimate_smm(sim_fn_jtest, d -> autocovariance_moments(d; lags=2),
                              [0.5, 0.3], data;
                              sim_ratio=5, burn=100, weighting=:two_step,
                              rng=Random.Xoshiro(55))
        # k=1 variable, lags=2: k*(k+1)/2 + k*lags = 1 + 2 = 3 moments, 2 params → overid
        @test result.weighting.method == :identity
        jt = test_hansen_j(result)
        @test jt.df == result.n_moments - result.n_params
        @test jt.statistic >= 0
        @test isnan(jt.pvalue)
        @test jt.reject_05 == false
        @test hasproperty(jt, :message)
    end
end

@testset "test_hansen_j valid p-value on an efficient fitted model" begin
    # Companion to the fallback testset above: WITH contributions_fn the
    # two-step fit is genuinely efficient, so test_hansen_j returns a computed χ²
    # p-value in [0, 1] (k=1, lags=2 → 3 moments, 2 params, df=1).
    _suppress_warnings() do
        y = dgp_arima(Random.Xoshiro(43); phi=[0.7], sigma=0.5, T=300).y
        data = reshape(y, :, 1)

        function sim_fn_eff(theta, T_periods, burn; rng=Random.default_rng())
            rho, sigma = theta
            sim = zeros(T_periods + burn)
            for t in 2:(T_periods + burn)
                sim[t] = rho * sim[t-1] + sigma * randn(rng)
            end
            reshape(sim[(burn+1):end], :, 1)
        end

        result = estimate_smm(sim_fn_eff, d -> autocovariance_moments(d; lags=2),
                              [0.5, 0.3], data;
                              sim_ratio=5, burn=100, weighting=:two_step,
                              contributions_fn=d -> autocovariance_moment_contributions(d; lags=2),
                              rng=Random.Xoshiro(56))
        @test result.weighting.method == :two_step
        jt = test_hansen_j(result)
        @test jt.df == 1
        @test jt.statistic >= 0
        @test 0 <= jt.pvalue <= 1
    end
end

# Shared display fit (#318): one default-:two_step estimate reused by both the
# show and refs testsets (they asserted only on display output).
_display_fit = _suppress_warnings() do
    # DGP-08: shared AR(1) data (was: bespoke loop).
    y = dgp_arima(Random.Xoshiro(42); phi=[0.7], sigma=1.0, T=200).y
    data = reshape(y, :, 1)

    function sim_fn_display(theta, T_periods, burn; rng=Random.default_rng())
        rho = theta[1]
        sim = zeros(T_periods + burn)
        for t in 2:(T_periods + burn); sim[t] = rho * sim[t-1] + randn(rng); end
        reshape(sim[(burn+1):end], :, 1)
    end

    estimate_smm(sim_fn_display, d -> autocovariance_moments(d; lags=1),
                 [0.5], data; sim_ratio=3, burn=50, max_iter=200,
                 rng=Random.Xoshiro(42))
end

@testset "SMMModel report and show" begin
    result = _display_fit
    io = IOBuffer()
    show(io, result)
    str = String(take!(io))
    @test occursin("SMM", str)
    @test occursin("Sim ratio", str)
    @test occursin("Converged", str)
    @test occursin("90% CI Low", str)
    @test occursin("95% CI Low", sprint(io2 -> show(io2, result; conf_level=0.95)))
    @test redirect_stdout(devnull) do; report(result) end === nothing  # should not error

    smm_nc = SMMModel{Float64}(
        result.theta, result.vcov, result.n_moments, result.n_params, result.n_obs,
        result.weighting, result.W, result.g_bar, result.J_stat, result.J_pvalue,
        false, 50, result.sim_ratio,
    )
    s_nc = @test_logs min_level=Test.Logging.Warn sprint(show, smm_nc)
    @test occursin("Warning: Convergence not achieved", s_nc)
    @test occursin("No", s_nc)

    for be in (:text, :latex, :html)
        with_display_backend(be) do
            @test !isempty(strip(sprint(show, result)))
        end
    end
end

@testset "SMM refs()" begin
    result = _display_fit
    io = IOBuffer()
    refs(io, result)
    str = String(take!(io))
    @test occursin("Ruge-Murcia", str) || occursin("Lee", str) || occursin("Hansen", str)
end


@testset "SMM identity weighting coverage" begin
    @testset "estimate_smm — identity weighting with overidentification" begin
        # Exercises the weighting=:identity path with sandwich vcov computation
        # (lines 463-467 in smm.jl) and ensures J-stat is computed correctly
        _suppress_warnings() do
            rng = Random.Xoshiro(9006)
            true_rho = 0.7
            true_sigma = 0.4
            T_obs = 400
            y = zeros(T_obs)
            for t in 2:T_obs
                y[t] = true_rho * y[t-1] + true_sigma * randn(rng)
            end
            data = reshape(y, :, 1)

            function sim_ar1(theta, T_periods, burn; rng=Random.default_rng())
                rho, sigma = theta
                sim = zeros(T_periods + burn)
                for t in 2:(T_periods + burn)
                    sim[t] = rho * sim[t-1] + abs(sigma) * randn(rng)
                end
                reshape(sim[(burn+1):end], :, 1)
            end

            # Use 2 lags for overidentification: 1*(1+1)/2 + 1*2 = 3 moments for 2 params
            result = estimate_smm(sim_ar1, d -> autocovariance_moments(d; lags=2),
                                  [0.5, 0.3], data;
                                  sim_ratio=3, burn=50, weighting=:identity,
                                  max_iter=200,
                                  rng=Random.Xoshiro(42))

            @test result isa SMMModel{Float64}
            @test result.weighting.method == :identity
            @test result.n_moments == 3  # overidentified
            @test result.n_params == 2
            @test size(result.vcov) == (2, 2)
            @test all(isfinite, result.vcov)
            @test all(diag(result.vcov) .>= 0)  # T159: sandwich variances (exact, by construction)

            # J-test should be available for overidentified model.
            # Identity weighting: J is not χ²-distributed, so p_value is
            # deliberately NaN (source contract since DGP-08).
            jt = test_hansen_j(result)
            @test jt.df == 1
            @test jt.statistic >= 0
            @test isnan(jt.pvalue)
            @test jt.reject_05 == false
            @test occursin("not χ²-distributed", jt.message)
        end
    end

    @testset "estimate_smm — identity weighting just-identified" begin
        # Just-identified identity weighting: sandwich formula with Omega computation
        _suppress_warnings() do
            rng = Random.Xoshiro(123)
            y = zeros(300)
            for t in 2:300
                y[t] = 0.5 * y[t-1] + randn(rng)
            end
            data = reshape(y, :, 1)

            function sim_fn(theta, T_periods, burn; rng=Random.default_rng())
                rho = theta[1]
                sim = zeros(T_periods + burn)
                for t in 2:(T_periods + burn)
                    sim[t] = rho * sim[t-1] + randn(rng)
                end
                reshape(sim[(burn+1):end], :, 1)
            end

            # 1 variable, 1 lag: k*(k+1)/2 + k*lags = 1 + 1 = 2 moments for 1 param
            # This is overidentified (2 > 1), but identity weighting takes the sandwich path
            result = estimate_smm(sim_fn, d -> autocovariance_moments(d; lags=1),
                                  [0.3], data;
                                  sim_ratio=3, burn=25, weighting=:identity,
                                  max_iter=200,
                                  rng=Random.Xoshiro(55))
            @test result isa SMMModel{Float64}
            @test result.weighting.method == :identity
            @test all(isfinite, stderror(result))
            @test all(stderror(result) .>= 0)  # T159: standard errors (exact, by construction)
        end
    end
end

end  # outer testset
