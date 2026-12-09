# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using MacroEconometricModels: dof_residual
using LinearAlgebra, Statistics, Random, Distributions

@testset "Cross-Sectional Regression (Tasks 2-4)" begin

    # =========================================================================
    # Task 2: Type construction and StatsAPI interface
    # =========================================================================

    @testset "RegModel type construction and StatsAPI" begin
        # Manually construct a RegModel to test StatsAPI accessors
        n, k = 100, 3
        rng = Xoshiro(42)
        X = hcat(ones(n), randn(rng, n, k - 1))
        beta_true = [1.0, 2.0, -0.5]
        y = X * beta_true + 0.3 * randn(rng, n)
        fitted_vals = X * beta_true
        resid = y .- fitted_vals
        ssr = dot(resid, resid)
        tss = sum((yi - mean(y))^2 for yi in y)

        m = RegModel{Float64}(
            y, X, beta_true, Matrix{Float64}(I, k, k) * 0.01,
            resid, fitted_vals,
            ssr, tss, 1.0 - ssr / tss, 0.98, 100.0, 0.0,
            -50.0, 106.0, 120.0,
            ["const", "x1", "x2"], :ols, :hc1,
            nothing, nothing, nothing, nothing, nothing, nothing,
            nothing, nothing, nothing, nothing, nothing, fill(false, k), "y"
        )

        # StatsAPI accessors
        @test coef(m) == beta_true
        @test length(coef(m)) == k
        @test size(vcov(m)) == (k, k)
        @test length(residuals(m)) == n
        @test length(predict(m)) == n
        @test nobs(m) == n
        @test dof(m) == k
        @test dof_residual(m) == n - k
        @test loglikelihood(m) == -50.0
        @test aic(m) == 106.0
        @test bic(m) == 120.0
        @test islinear(m) == true
        @test r2(m) == m.r2
        @test length(stderror(m)) == k
        @test all(stderror(m) .> 0)

        # Confidence intervals (t-distribution)
        ci = confint(m)
        @test size(ci) == (k, 2)
        @test all(ci[:, 1] .< coef(m))
        @test all(ci[:, 2] .> coef(m))

        # show method
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("OLS Regression", output)
        @test occursin("R-squared", output)
    end

    @testset "LogitModel type construction and StatsAPI" begin
        n, k = 50, 2
        m = LogitModel{Float64}(
            ones(n), randn(Random.Xoshiro(1409), n, k), [0.5, -0.3],
            Matrix{Float64}(I, k, k) * 0.04,
            randn(Random.Xoshiro(1410), n), fill(0.5, n),
            -30.0, -34.0, 0.12, 64.0, 68.0,
            ["const", "x1"], true, 5, :ols, "y"
        )

        @test coef(m) == [0.5, -0.3]
        @test nobs(m) == n
        @test dof(m) == k
        @test dof_residual(m) == n - k
        @test loglikelihood(m) == -30.0
        @test aic(m) == 64.0
        @test bic(m) == 68.0
        @test islinear(m) == false

        # Confidence intervals (normal distribution)
        ci = confint(m)
        @test size(ci) == (k, 2)
        @test all(ci[:, 1] .< coef(m))
        @test all(ci[:, 2] .> coef(m))

        # show method
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Logit Regression", output)
    end

    @testset "ProbitModel type construction and StatsAPI" begin
        n, k = 50, 2
        m = ProbitModel{Float64}(
            ones(n), randn(Random.Xoshiro(1411), n, k), [0.3, -0.2],
            Matrix{Float64}(I, k, k) * 0.03,
            randn(Random.Xoshiro(1412), n), fill(0.5, n),
            -28.0, -34.0, 0.18, 60.0, 64.0,
            ["const", "x1"], true, 4, :ols, "y"
        )

        @test coef(m) == [0.3, -0.2]
        @test nobs(m) == n
        @test islinear(m) == false

        # Confidence intervals (normal distribution)
        ci = confint(m)
        @test size(ci) == (k, 2)

        # show method
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Probit Regression", output)
    end

    @testset "MarginalEffects type construction" begin
        k = 3
        me = MarginalEffects{Float64}(
            [0.1, 0.2, -0.05],
            [0.01, 0.02, 0.01],
            [10.0, 10.0, -5.0],
            [0.0, 0.0, 0.0],
            [0.08, 0.16, -0.07],
            [0.12, 0.24, -0.03],
            ["x1", "x2", "x3"],
            :ame, 0.95
        )

        @test me.effects == [0.1, 0.2, -0.05]
        @test me.type == :ame
        @test me.conf_level == 0.95
        @test length(me.varnames) == k

        # show method
        io = IOBuffer()
        show(io, me)
        output = String(take!(io))
        @test occursin("Average Marginal Effects", output)
    end

    # =========================================================================
    # Task 3: Covariance Estimators
    # =========================================================================

    @testset "Covariance estimators" begin

        @testset "HC0-HC3 ordering on heteroskedastic data" begin
            rng = Xoshiro(123)
            n = 200
            k = 3
            X = hcat(ones(n), randn(rng, n, k - 1))
            beta_true = [1.0, 2.0, -0.5]
            # Heteroskedastic errors: sigma proportional to |x1|
            sigma_i = 0.5 .+ abs.(X[:, 2])
            y = X * beta_true + sigma_i .* randn(rng, n)
            resid = y .- X * (X \ y)

            XtXinv = inv(X' * X)

            V_ols = MacroEconometricModels._reg_vcov(X, resid, :ols, XtXinv)
            V_hc0 = MacroEconometricModels._reg_vcov(X, resid, :hc0, XtXinv)
            V_hc1 = MacroEconometricModels._reg_vcov(X, resid, :hc1, XtXinv)
            V_hc2 = MacroEconometricModels._reg_vcov(X, resid, :hc2, XtXinv)
            V_hc3 = MacroEconometricModels._reg_vcov(X, resid, :hc3, XtXinv)

            # All should be positive definite
            for V in [V_ols, V_hc0, V_hc1, V_hc2, V_hc3]
                @test all(diag(V) .> 0)
            end

            # HC3 >= HC2 >= HC0 on diagonal (by construction from leverage corrections)
            for j in 1:k
                @test diag(V_hc3)[j] >= diag(V_hc2)[j]
                @test diag(V_hc2)[j] >= diag(V_hc0)[j]
            end

            # HC1 >= HC0 (by the n/(n-k) correction)
            for j in 1:k
                @test diag(V_hc1)[j] >= diag(V_hc0)[j]
            end
        end

        @testset "Cluster-robust covariance" begin
            rng = Xoshiro(456)
            n = 200
            G = 20  # 20 clusters of 10 each
            X = hcat(ones(n), randn(rng, n, 2))
            clusters = repeat(1:G, inner=10)
            beta_true = [1.0, 0.5, -0.3]

            # Within-cluster correlated errors
            y = zeros(n)
            for g in 1:G
                idx = findall(==(g), clusters)
                group_shock = randn(rng)
                y[idx] = X[idx, :] * beta_true .+ group_shock .+ 0.3 .* randn(rng, length(idx))
            end
            resid = y .- X * (X \ y)
            XtXinv = inv(X' * X)

            V_cl = MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv; clusters=clusters)

            # Should be PSD
            @test all(diag(V_cl) .> 0)

            # Cluster-robust SE should generally be larger than HC1 with clustered data
            V_hc1 = MacroEconometricModels._reg_vcov(X, resid, :hc1, XtXinv)
            # At least one cluster SE should exceed HC1 SE
            @test any(diag(V_cl) .> diag(V_hc1))
        end

        @testset "Covariance error handling" begin
            X = ones(10, 2)
            resid = randn(Random.Xoshiro(1413), 10)
            XtXinv = Matrix{Float64}(I, 2, 2)

            # Invalid cov_type
            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :invalid, XtXinv)

            # :cluster without clusters argument
            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv)

            # Cluster with wrong length
            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv; clusters=[1,2,3])
        end
    end

    # =========================================================================
    # Task 4: OLS / WLS Estimation
    # =========================================================================

    @testset "OLS estimation — coefficient recovery" begin
        rng = Xoshiro(789)
        n = 500
        beta_true = [1.0, 2.0, -0.5]
        k = length(beta_true)
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * beta_true + 0.3 * randn(rng, n)

        m = estimate_reg(y, X)

        # Coefficient recovery
        @test all(abs.(coef(m) .- beta_true) .< 0.1)

        # R-squared should be high with low noise
        @test r2(m) > 0.9

        # Residuals should be roughly mean-zero
        @test abs(mean(residuals(m))) < 0.1

        # Fitted values
        @test predict(m) ≈ X * coef(m)

        # Method and cov_type
        @test m.method == :ols
        @test m.cov_type == :hc1
    end

    @testset "OLS — robust SEs same coefs, different SEs" begin
        rng = Xoshiro(101)
        n = 300
        X = hcat(ones(n), randn(rng, n, 2))
        sigma_i = 0.5 .+ 2.0 .* abs.(X[:, 2])
        y = X * [1.0, 0.5, -0.3] + sigma_i .* randn(rng, n)

        m_ols = estimate_reg(y, X; cov_type=:ols)
        m_hc3 = estimate_reg(y, X; cov_type=:hc3)

        # Same coefficients
        @test coef(m_ols) ≈ coef(m_hc3) atol=1e-10

        # Different standard errors (heteroskedasticity present)
        @test stderror(m_ols) != stderror(m_hc3)

        # Same R-squared
        @test r2(m_ols) ≈ r2(m_hc3) atol=1e-10
    end

    @testset "OLS — F-test significant" begin
        rng = Xoshiro(202)
        n = 200
        X = hcat(ones(n), randn(rng, n, 3))
        y = X * [1.0, 3.0, -2.0, 1.5] + 0.5 * randn(rng, n)

        m = estimate_reg(y, X)
        @test m.f_stat > 10.0
        @test m.f_pval < 0.01
    end

    @testset "OLS — AIC/BIC finite" begin
        rng = Xoshiro(303)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] + randn(rng, n)

        m = estimate_reg(y, X)
        # T159: sign pin (Gaussian OLS ll ≈-128; min-objective confusion flips it)
        # + exact IC wiring (k = dof+1 for σ²).
        ll_ols = loglikelihood(m)
        @test isfinite(ll_ols) && ll_ols < 0  # T159: (see sign-pin note above)
        @test aic(m) ≈ -2 * ll_ols + 2 * (dof(m) + 1) atol = 1e-8
        @test bic(m) ≈ -2 * ll_ols + log(n) * (dof(m) + 1) atol = 1e-8
    end

    @testset "OLS — varnames auto-generated and custom" begin
        rng = Xoshiro(404)
        n = 50
        X = hcat(ones(n), randn(rng, n, 2))
        y = randn(rng, n)

        # Auto-generated
        m1 = estimate_reg(y, X)
        @test m1.varnames == ["x1", "x2", "x3"]

        # Custom
        m2 = estimate_reg(y, X; varnames=["const", "income", "age"])
        @test m2.varnames == ["const", "income", "age"]
    end

    @testset "WLS estimation" begin
        rng = Xoshiro(505)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [1.0, 2.0, -1.0]

        # Heteroskedastic errors proportional to x1^2
        sigma_i = 0.3 .+ 2.0 .* X[:, 2].^2
        y = X * beta_true + sqrt.(sigma_i) .* randn(rng, n)

        # WLS with inverse variance weights
        w = 1.0 ./ sigma_i
        m = estimate_reg(y, X; weights=w)

        @test m.method == :wls
        @test m.weights !== nothing
        # WLS should still recover coefficients reasonably
        @test all(abs.(coef(m) .- beta_true) .< 0.5)
    end

    @testset "WLS covariance equivalence (T075)" begin
        # Primary oracle: WLS(weights=w) ≡ OLS on the √W-transformed data (√w·y, √w·X)
        # for coefficients AND the FULL covariance, for every cov_type.
        rng = Xoshiro(505)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [1.0, 2.0, -1.0]
        sigma_i = 0.3 .+ 2.0 .* X[:, 2].^2
        y = X * beta_true + sqrt.(sigma_i) .* randn(rng, n)
        w = 1.0 ./ sigma_i
        sw = sqrt.(w)
        for ct in (:ols, :hc0, :hc1, :hc2, :hc3)
            m  = estimate_reg(y, X; weights=w, cov_type=ct)
            mt = estimate_reg(sw .* y, sw .* X; cov_type=ct)   # OLS on transformed data
            @test isapprox(coef(m), coef(mt); atol=1e-10)
            @test isapprox(vcov(m), vcov(mt); atol=1e-10)
            @test isapprox(stderror(m), stderror(mt); atol=1e-10)
            # Scale invariance: scaling all weights by a constant leaves vcov unchanged
            m2 = estimate_reg(y, X; weights=100.0 .* w, cov_type=ct)
            @test isapprox(vcov(m), vcov(m2); rtol=1e-9)
        end
        # Closed-form classical WLS: y=[1,2,4], X=[1 0;1 1;1 2], w=[1,4,9]
        yc = [1.0, 2.0, 4.0]
        Xc = [1.0 0.0; 1.0 1.0; 1.0 2.0]
        wc = [1.0, 4.0, 9.0]
        XtWX = Xc' * Diagonal(wc) * Xc          # [14 40; 40 112]
        betac = XtWX \ (Xc' * Diagonal(wc) * yc)
        ec = yc .- Xc * betac
        sig2 = dot(ec, wc .* ec) / 1            # n-k = 3-2 = 1
        Vref = sig2 * inv(XtWX)
        @test isapprox(vcov(estimate_reg(yc, Xc; weights=wc, cov_type=:ols)), Vref; atol=1e-10)
    end

    @testset "Intercept-only model" begin
        rng = Xoshiro(606)
        n = 100
        X = ones(n, 1)
        y = 5.0 .+ randn(rng, n)

        m = estimate_reg(y, X; varnames=["const"])

        # Coefficient should be close to sample mean
        @test abs(coef(m)[1] - mean(y)) < 1e-10

        # R-squared should be 0 for intercept-only
        @test abs(r2(m)) < 1e-10

        # F-stat: no slopes to test
        @test m.f_stat == 0.0
        @test m.f_pval == 1.0
    end

    @testset "NaN validation" begin
        n = 50
        rng = Xoshiro(1414)
        X = hcat(ones(n), randn(rng, n))
        y = randn(rng, n)
        y[10] = NaN

        @test_throws DataValidationError estimate_reg(y, X)

        y2 = randn(rng, n)
        X2 = hcat(ones(n), randn(rng, n))
        X2[5, 2] = NaN
        @test_throws DataValidationError estimate_reg(y2, X2)
    end

    @testset "Dimension mismatch" begin
        @test_throws ArgumentError estimate_reg(randn(Random.Xoshiro(1415), 50),
                                                randn(Random.Xoshiro(1416), 60, 2))
    end

    @testset "n <= k error" begin
        @test_throws ArgumentError estimate_reg(randn(Random.Xoshiro(1417), 3),
                                                randn(Random.Xoshiro(1418), 3, 4))
    end

    @testset "Float fallback (Integer input)" begin
        rng = Xoshiro(707)
        n = 50
        X = hcat(ones(Int, n), rand(rng, 0:10, n))
        y = rand(rng, 0:20, n)

        # Should auto-convert to Float64 and work
        m = estimate_reg(y, X)
        @test length(coef(m)) == 2
        @test nobs(m) == n
    end

    @testset "Cluster estimation via estimate_reg" begin
        rng = Xoshiro(808)
        n = 200
        G = 20
        clusters = repeat(1:G, inner=10)
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 0.5, -0.3] + randn(rng, n)

        m = estimate_reg(y, X; cov_type=:cluster, clusters=clusters)
        @test m.cov_type == :cluster
        @test all(stderror(m) .> 0)
    end

    @testset "show method with IV fields" begin
        # Construct a model pretending to be IV for show coverage
        n, k = 50, 2
        rng = Xoshiro(909)
        X = hcat(ones(n), randn(rng, n))
        y = randn(rng, n)
        beta = X \ y
        fitted_vals = X * beta
        resid = y .- fitted_vals
        ssr = dot(resid, resid)
        tss = sum((yi - mean(y))^2 for yi in y)

        m = RegModel{Float64}(
            y, X, beta, Matrix{Float64}(I, k, k) * 0.01,
            resid, fitted_vals,
            ssr, tss, 1.0 - ssr / tss, 0.5, 5.0, 0.05,
            -100.0, 204.0, 210.0,
            ["const", "x1"], :iv, :hc1,
            nothing,
            randn(rng, n, 3), [2], 15.0, 2.5, 0.3,   # IV fields
            nothing, nothing, nothing, nothing, nothing, fill(false, k), "y"
        )

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("IV/2SLS", output)
        @test occursin("First-stage F", output)
    end

    @testset "confint at different levels" begin
        rng = Xoshiro(1010)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] + 0.5 * randn(rng, n)

        m = estimate_reg(y, X)

        ci90 = confint(m; level=0.90)
        ci95 = confint(m; level=0.95)
        ci99 = confint(m; level=0.99)

        # Wider levels produce wider intervals
        for j in 1:2
            width90 = ci90[j, 2] - ci90[j, 1]
            width95 = ci95[j, 2] - ci95[j, 1]
            width99 = ci99[j, 2] - ci99[j, 1]
            @test width99 > width95 > width90
        end
    end

end

# =============================================================================
# Task 5: IV/2SLS Estimation
# =============================================================================

@testset "IV/2SLS Estimation (Task 5)" begin

    @testset "2SLS recovers true beta better than OLS" begin
        rng = Xoshiro(5001)
        n = 1000
        beta_true = [1.0, 2.0]

        # Instruments
        z1 = randn(rng, n)
        z2 = randn(rng, n)

        # Endogenous regressor: correlated with error
        v = randn(rng, n)
        u = 0.8 * v + 0.6 * randn(rng, n)  # corr(u, v) != 0
        x_endog = 0.5 * z1 + 0.4 * z2 + v

        y = beta_true[1] .+ beta_true[2] .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        # OLS is biased
        m_ols = estimate_reg(y, X)

        # IV should be closer to true beta
        m_iv = estimate_iv(y, X, Z; endogenous=[2])

        @test m_iv.method == :iv
        @test abs(coef(m_iv)[2] - beta_true[2]) < abs(coef(m_ols)[2] - beta_true[2])
        @test abs(coef(m_iv)[2] - beta_true[2]) < 0.3
    end

    @testset "First-stage F > 10 (strong instruments)" begin
        rng = Xoshiro(5002)
        n = 500
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 0.7 * z1 + 0.5 * z2 + v
        y = 1.0 .+ 2.0 .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        m = estimate_iv(y, X, Z; endogenous=[2])
        @test m.first_stage_f > 10.0
    end

    @testset "Excluded-instrument partial F + CD/KP/Stock-Yogo (T072)" begin
        rng = Xoshiro(5099)
        n = 800
        z1, z2 = randn(rng, n), randn(rng, n)
        w = randn(rng, n)                        # included exogenous control
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 1.5 * w + 0.6 * z1 + 0.5 * z2 + v   # w STRONGLY predicts x
        y = 1.0 .+ 2.0 * x_endog .+ 0.8 * w .+ u
        X = hcat(ones(n), w, x_endog)            # [intercept, included exog, endogenous]
        Z = hcat(ones(n), w, z1, z2)             # W = [intercept, w] appears in Z too
        m = estimate_iv(y, X, Z; endogenous=[3])

        # Manual excluded-instrument partial F: partial out W = [1, w]; q = m - #W = 4 - 2 = 2.
        W = X[:, [1, 2]]; xj = X[:, 3]
        Mw = I - W * (inv(W' * W) * W')
        xt = Mw * xj
        ssr_r = dot(xt, xt)
        ssr_u = let r = xj - Z * (inv(Z' * Z) * (Z' * xj)); dot(r, r) end
        df2 = n - 4
        F_partial = ((ssr_r - ssr_u) / 2) / (ssr_u / df2)
        @test isapprox(m.first_stage_f, F_partial; atol=1e-6)

        # The old overall-F (TSS about the mean, q = m) is inflated by w predicting x_endog.
        xbar = sum(xj) / n; tss = sum((xi - xbar)^2 for xi in xj)
        F_overall_old = ((tss - ssr_u) / 4) / (ssr_u / df2)
        @test F_overall_old > m.first_stage_f                       # the bug's inflation

        # Cragg-Donald == partial F for a single endogenous regressor.
        @test isapprox(m.cragg_donald_f, m.first_stage_f; atol=1e-6)

        # Kleibergen-Paap == HC1-robust first-stage F (single endog): reconstruct manually.
        Zt = Mw * Z
        U, S, _ = svd(Zt); r = count(>(maximum(S) * n * eps()), S)
        Zb = U[:, 1:r]
        gamma = Zb' * xt
        eh = xt - Zb * gamma
        Vg = (Zb' * Diagonal(eh .^ 2) * Zb) .* (n / (n - 4))
        KP_manual = dot(gamma, inv(Vg) * gamma) / r
        @test r == 2
        @test isapprox(m.kleibergen_paap_f, KP_manual; atol=1e-6)

        # Stock-Yogo 10% maximal-size critical value: 1 endogenous, q = 2 excluded ⇒ 19.93.
        @test m.stock_yogo_10pct == 19.93
    end

    @testset "Sargan test: overidentified has stat, exactly identified is nothing" begin
        rng = Xoshiro(5003)
        n = 500
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        z3 = randn(rng, n)
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 0.5 * z1 + 0.3 * z2 + 0.2 * z3 + v
        y = 1.0 .+ 2.0 .* x_endog .+ u

        X = hcat(ones(n), x_endog)

        # Overidentified: 3 excluded instruments for 1 endogenous
        Z_over = hcat(ones(n), z1, z2, z3)
        m_over = estimate_iv(y, X, Z_over; endogenous=[2])
        @test m_over.sargan_stat !== nothing
        @test m_over.sargan_pval !== nothing
        # Valid instruments → p > 0.05 typically
        @test m_over.sargan_pval > 0.01

        # Exactly identified: 1 excluded instrument for 1 endogenous
        Z_exact = hcat(ones(n), z1)
        m_exact = estimate_iv(y, X, Z_exact; endogenous=[2])
        @test m_exact.sargan_stat === nothing
        @test m_exact.sargan_pval === nothing
    end

    @testset "IV overid: Hansen J under robust weighting (T076)" begin
        rng = Xoshiro(7601)
        n = 2000
        z1 = randn(rng, n); z2 = randn(rng, n)
        v = randn(rng, n)
        # Strong heteroskedasticity in the structural error (variance grows with z1)
        u = randn(rng, n) .* (1.0 .+ 2.0 .* abs.(z1))
        x_endog = 0.6 .* z1 .+ 0.5 .* z2 .+ v
        y = 1.0 .+ 1.5 .* x_endog .+ u
        X = hcat(ones(n), x_endog)              # k = 2
        Z = hcat(ones(n), z1, z2)               # m = 3 ⇒ df = 1

        m_r = estimate_iv(y, X, Z; endogenous=[2], cov_type=:hc1)
        m_o = estimate_iv(y, X, Z; endogenous=[2], cov_type=:ols)

        # (b) robust Hansen J differs from the classical Sargan under heteroskedasticity
        @test m_r.sargan_stat != m_o.sargan_stat
        # (c) EXACT reproduction of the HC0-meat Hansen J: J = g'S⁻¹g, S = Z'diag(e²)Z
        e = residuals(m_r)
        g = Z' * e
        S = Z' * Diagonal(e .^ 2) * Z
        Jref = dot(g, S \ g)
        @test isapprox(m_r.sargan_stat, Jref; atol=1e-8)
        # (f) p-value ∈ [0,1]; valid instruments ⇒ not rejected
        @test 0.0 <= m_r.sargan_pval <= 1.0
        @test m_r.sargan_pval > 0.05

        # (d) homoskedastic collapse: eᵢ² ≡ const ⇒ HC0 Hansen J == classical Sargan
        e_const = ifelse.(rand(rng, n) .< 0.5, -1.0, 1.0)   # ±1 ⇒ e² ≡ 1
        j_ols = MacroEconometricModels._sargan_test(e_const, Z, 1, 2, :ols)[1]
        j_hc0 = MacroEconometricModels._sargan_test(e_const, Z, 1, 2, :hc0)[1]
        @test isapprox(j_ols, j_hc0; atol=1e-8)

        # (e) exactly-identified ⇒ (nothing, nothing) even under robust cov_type
        m_x = estimate_iv(y, X, hcat(ones(n), z1); endogenous=[2], cov_type=:hc1)
        @test m_x.sargan_stat === nothing
        @test m_x.sargan_pval === nothing
    end


    @testset "IV — robust covariance types" begin
        rng = Xoshiro(5004)
        n = 300
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 0.5 * z1 + 0.3 * z2 + v
        y = 1.0 .+ 1.5 .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        # T159: point estimates are cov_type-invariant (exact) and recover the truth
        # β=[1,1.5]: OLS-instead-of-IV would give slope ≈1.87 (endogeneity bias
        # +0.37), outside the band. Fixed seed ⇒ deterministic, no flake risk.
        b_ref = coef(estimate_iv(y, X, Z; endogenous=[2], cov_type=:ols))
        for ct in [:ols, :hc0, :hc1, :hc2, :hc3]
            m = estimate_iv(y, X, Z; endogenous=[2], cov_type=ct)
            @test m.cov_type == ct
            @test all(stderror(m) .> 0)
            @test coef(m) ≈ b_ref atol = 1e-12
            @test 0.8 < coef(m)[1] < 1.2 && 1.1 < coef(m)[2] < 1.7
        end
    end

    @testset "IV — error handling" begin
        n = 50
        rng = Xoshiro(1419)
        X = hcat(ones(n), randn(rng, n))
        Z = hcat(ones(n))  # only 1 instrument < 2 regressors
        y = randn(rng, n)

        # Order condition violation
        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=[2])

        # Empty endogenous
        Z2 = hcat(ones(n), randn(rng, n))
        @test_throws ArgumentError estimate_iv(y, X, Z2; endogenous=Int[])

        # Invalid endogenous index
        @test_throws ArgumentError estimate_iv(y, X, Z2; endogenous=[5])
    end

    @testset "IV — Float fallback" begin
        rng = Xoshiro(5005)
        n = 100
        z1 = rand(rng, 0:10, n)
        x = z1 .+ rand(rng, 0:3, n)
        y = 2 .* x .+ rand(rng, 0:5, n)

        X = hcat(ones(Int, n), x)
        Z = hcat(ones(Int, n), z1)

        m = estimate_iv(y, X, Z; endogenous=[2])
        @test length(coef(m)) == 2
    end

    @testset "IV — show method" begin
        rng = Xoshiro(5006)
        n = 200
        z1 = randn(rng, n)
        z2 = randn(rng, n)
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 0.5 * z1 + 0.3 * z2 + v
        y = 1.0 .+ 2.0 .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        m = estimate_iv(y, X, Z; endogenous=[2])

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("IV/2SLS", output)
        @test occursin("First-stage F", output)
    end

    @testset "IV — AIC/BIC/loglik finite" begin
        rng = Xoshiro(5007)
        n = 200
        z1 = randn(rng, n)
        v = randn(rng, n)
        u = 0.3 * v + randn(rng, n)
        x_endog = 0.6 * z1 + v
        y = 1.0 .+ 1.0 .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1)

        m = estimate_iv(y, X, Z; endogenous=[2])
        # T159: sign pin (pseudo-Gaussian ll ≈-299) + exact IC wiring (k = dof+1).
        ll_iv = loglikelihood(m)
        @test isfinite(ll_iv) && ll_iv < 0
        @test aic(m) ≈ -2 * ll_iv + 2 * (dof(m) + 1) atol = 1e-8
        @test bic(m) ≈ -2 * ll_iv + log(n) * (dof(m) + 1) atol = 1e-8
    end

end

# =============================================================================
# Task 6: Logit Estimation
# =============================================================================

@testset "Logit Estimation (Task 6)" begin

    @testset "Logit coefficient recovery" begin
        rng = Xoshiro(6001)
        n = 1000
        beta_true = [0.0, 1.5, -1.0]
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        # Coefficient recovery (atol=0.3)
        for j in 1:3
            @test abs(coef(m)[j] - beta_true[j]) < 0.3
        end
    end

    @testset "Logit convergence and predictions" begin
        rng = Xoshiro(6002)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [0.5, 1.0, -0.5]
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        # Convergence
        @test m.converged == true
        @test m.iterations > 0

        # Predicted probabilities in (0, 1)
        @test all(0 .< predict(m) .< 1)

        # Pseudo R-squared > 0
        @test m.pseudo_r2 > 0

        # Log-likelihood > null log-likelihood
        @test m.loglik > m.loglik_null
    end

    @testset "Logit StatsAPI interface" begin
        rng = Xoshiro(6003)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        @test nobs(m) == n
        @test dof(m) == 2
        @test !islinear(m)

        ci = confint(m)
        @test size(ci) == (2, 2)
        @test all(ci[:, 1] .< coef(m))
        @test all(ci[:, 2] .> coef(m))
    end

    @testset "Logit deviance residuals finite" begin
        rng = Xoshiro(6004)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0, -0.5]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        # T159: deviance identity — Σ deviance-resid² = model deviance = −2ll
        # (exact to FP; a mis-scaled residual breaks it while staying finite).
        @test all(isfinite.(residuals(m)))
        @test sum(abs2, residuals(m)) ≈ -2 * loglikelihood(m) rtol = 1e-10
        @test length(residuals(m)) == n
    end

    @testset "Logit AIC/BIC" begin
        rng = Xoshiro(6005)
        n = 400
        X = hcat(ones(n), randn(rng, n))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 0.8]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        # T159: Bernoulli ll is strictly negative and beats the null (ordering pin);
        # IC wiring is exact (k = dof, no σ² in discrete choice).
        ll_logit = loglikelihood(m)
        @test isfinite(ll_logit) && m.loglik_null < ll_logit < 0  # T159: (see ordering-pin note above)
        @test aic(m) ≈ -2 * ll_logit + 2 * dof(m) atol = 1e-8
        @test bic(m) ≈ -2 * ll_logit + log(n) * dof(m) atol = 1e-8
    end

    @testset "Logit robust covariance" begin
        rng = Xoshiro(6006)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0, -0.5]))
        y = Float64.(rand(rng, n) .< p)

        for ct in [:ols, :hc0, :hc1]
            m = estimate_logit(y, X; cov_type=ct)
            @test m.cov_type == ct
            @test all(stderror(m) .> 0)
        end
    end

    @testset "Logit error handling" begin
        n = 50
        rng = Xoshiro(1420)
        X = hcat(ones(n), randn(rng, n))

        # Non-binary y
        @test_throws ArgumentError estimate_logit(randn(rng, n), X)

        # Dimension mismatch
        @test_throws ArgumentError estimate_logit(Float64.([0,1,0,1,1]),
                                                  randn(Random.Xoshiro(1421), 10, 2))
    end

    @testset "Logit Float fallback" begin
        rng = Xoshiro(6007)
        n = 100
        X = hcat(ones(Int, n), rand(rng, 0:1, n))
        y = rand(rng, 0:1, n)

        m = estimate_logit(y, X)
        @test length(coef(m)) == 2
    end

    @testset "Logit show method" begin
        rng = Xoshiro(6008)
        n = 200
        X = hcat(ones(n), randn(rng, n))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Logit Regression", output)
        @test occursin("Pseudo R² (McFadden)", output)
    end

end

# =============================================================================
# Task 7: Probit Estimation
# =============================================================================

@testset "Probit Estimation (Task 7)" begin

    @testset "Probit coefficient recovery" begin
        rng = Xoshiro(7001)
        n = 1000
        beta_true = [0.0, 1.0, -0.8]
        X = hcat(ones(n), randn(rng, n, 2))
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * beta_true)
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)

        # Coefficient recovery
        for j in 1:3
            @test abs(coef(m)[j] - beta_true[j]) < 0.3
        end
    end

    @testset "Probit robust SE uses the score residual (M-02 / #113)" begin
        rng = Xoshiro(7013)
        n = 600
        X = hcat(ones(n), randn(rng, n), randn(rng, n))
        beta_true = [0.3, 0.8, -0.5]
        d = Distributions.Normal()
        y = Float64.(rand(rng, n) .< Distributions.cdf.(d, X * beta_true))

        # For :ols the probit vcov IS the model's own info_inv = robust_inv(X'WX); reusing it
        # (rather than reconstructing W) sidesteps the IRLS returning w one iteration stale.
        m_ols = estimate_probit(y, X; cov_type=:ols)
        m_hc0 = estimate_probit(y, X; cov_type=:hc0)
        info_inv = vcov(m_ols)

        # Score residual exactly as the estimator builds it (same index, same clamps).
        eta = X * coef(m_ols)
        mu = clamp.(Distributions.cdf.(d, eta), 1e-10, 1 - 1e-10)
        phi = max.(Distributions.pdf.(d, eta), 1e-10)
        denom = max.(mu .* (1 .- mu), 1e-10)
        s_score = phi .* (y .- mu) ./ denom
        V_score = info_inv * (X' * Diagonal(s_score .^ 2) * X) * info_inv
        @test diag(vcov(m_hc0)) ≈ diag(V_score) rtol = 1e-6

        # Must NOT equal the pre-fix raw-residual (y−μ) sandwich.
        s_raw = y .- mu
        V_raw = info_inv * (X' * Diagonal(s_raw .^ 2) * X) * info_inv
        @test !isapprox(diag(vcov(m_hc0)), diag(V_raw); rtol = 1e-3)
    end

    @testset "Probit convergence and predictions" begin
        rng = Xoshiro(7002)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [0.3, 0.8, -0.5]
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * beta_true)
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)

        @test m.converged == true
        @test m.iterations > 0
        @test all(0 .< predict(m) .< 1)
        @test m.pseudo_r2 > 0
    end

    @testset "Probit beta ≈ logit beta / 1.6" begin
        rng = Xoshiro(7003)
        n = 2000
        beta_true_logit = [0.0, 2.0, -1.5]
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_true_logit))
        y = Float64.(rand(rng, n) .< p)

        m_logit = estimate_logit(y, X)
        m_probit = estimate_probit(y, X)

        # Probit coefficients should be approximately logit / 1.6
        for j in 1:3
            ratio = abs(coef(m_logit)[j]) > 0.1 ?
                coef(m_probit)[j] / coef(m_logit)[j] : NaN
            if !isnan(ratio)
                @test abs(ratio - 1.0 / 1.6) < 0.15
            end
        end
    end

    @testset "Probit StatsAPI interface" begin
        rng = Xoshiro(7004)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * [0.0, 0.8])
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)

        @test nobs(m) == n
        @test dof(m) == 2
        @test !islinear(m)

        ci = confint(m)
        @test size(ci) == (2, 2)
    end

    @testset "Probit deviance residuals finite" begin
        rng = Xoshiro(7005)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * [0.0, 0.8, -0.5])
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)
        # T159: deviance identity — Σ deviance-resid² = −2ll (exact to FP).
        @test all(isfinite.(residuals(m)))
        @test sum(abs2, residuals(m)) ≈ -2 * loglikelihood(m) rtol = 1e-10
    end

    @testset "Probit robust covariance" begin
        rng = Xoshiro(7006)
        n = 500
        X = hcat(ones(n), randn(rng, n))
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * [0.0, 1.0])
        y = Float64.(rand(rng, n) .< p)

        for ct in [:ols, :hc0, :hc1]
            m = estimate_probit(y, X; cov_type=ct)
            @test m.cov_type == ct
            @test all(stderror(m) .> 0)
        end
    end

    @testset "Probit error handling" begin
        n = 50
        rng = Xoshiro(1422)
        X = hcat(ones(n), randn(rng, n))

        # Non-binary y
        @test_throws ArgumentError estimate_probit(randn(rng, n), X)
    end

    @testset "Probit Float fallback" begin
        rng = Xoshiro(7007)
        n = 100
        X = hcat(ones(Int, n), rand(rng, 0:1, n))
        y = rand(rng, 0:1, n)

        m = estimate_probit(y, X)
        @test length(coef(m)) == 2
    end

    @testset "Probit show method" begin
        rng = Xoshiro(7008)
        n = 200
        X = hcat(ones(n), randn(rng, n))
        d = Distributions.Normal()
        p = Distributions.cdf.(d, X * [0.0, 0.8])
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Probit Regression", output)
        @test occursin("Pseudo R² (McFadden)", output)
    end

end

# =============================================================================
# Task 8: Marginal Effects and Odds Ratios
# =============================================================================

@testset "Marginal Effects and Odds Ratios (Task 8)" begin

    # ---- Shared data for logit ----
    rng = Xoshiro(8001)
    n_logit = 1000
    beta_true_logit = [0.0, 1.5, -1.0]
    X_logit = hcat(ones(n_logit), randn(rng, n_logit, 2))
    p_logit = 1.0 ./ (1.0 .+ exp.(-X_logit * beta_true_logit))
    y_logit = Float64.(rand(rng, n_logit) .< p_logit)
    m_logit = estimate_logit(y_logit, X_logit; varnames=["const", "x1", "x2"])

    # ---- Shared data for probit ----
    rng = Xoshiro(8002)
    n_probit = 1000
    beta_true_probit = [0.0, 1.0, -0.8]
    X_probit = hcat(ones(n_probit), randn(rng, n_probit, 2))
    d_norm = Distributions.Normal()
    p_probit = Distributions.cdf.(d_norm, X_probit * beta_true_probit)
    y_probit = Float64.(rand(rng, n_probit) .< p_probit)
    m_probit = estimate_probit(y_probit, X_probit; varnames=["const", "x1", "x2"])

    @testset "Logit AME — basic properties" begin
        me = marginal_effects(m_logit)

        @test me.type == :ame
        @test length(me.effects) == 3
        @test length(me.se) == 3
        @test length(me.z_stat) == 3
        @test length(me.p_values) == 3
        @test me.conf_level == 0.90
        @test me.varnames == ["const", "x1", "x2"]

        # Intercept has no marginal effect (NaN); slopes have positive SEs
        @test isnan(me.effects[1]) && isnan(me.se[1])
        @test all(me.se[2:end] .> 0)

        # CIs should bracket effects (non-intercept)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])

        # AME for slope coefficients should be non-trivial
        # For logit: AME_j ≈ mean(p*(1-p)) * beta_j
        # With beta2 = 1.5, AME should be positive
        @test me.effects[2] > 0
        # With beta3 = -1.0, AME should be negative
        @test me.effects[3] < 0
    end

    @testset "Logit MEM — basic properties" begin
        me = marginal_effects(m_logit; type=:mem)

        @test me.type == :mem
        @test length(me.effects) == 3
        @test all(me.se[2:end] .> 0)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])

        # MEM should have same sign as AME for monotone link
        me_ame = marginal_effects(m_logit; type=:ame)
        for j in 2:3
            @test sign(me.effects[j]) == sign(me_ame.effects[j])
        end
    end

    @testset "Logit MER — basic properties" begin
        me = marginal_effects(m_logit; type=:mer, at=Dict(2 => 0.0, 3 => 0.0))

        @test me.type == :mer
        @test length(me.effects) == 3
        @test all(me.se[2:end] .> 0)
    end

    @testset "MER error — missing at argument" begin
        @test_throws ArgumentError marginal_effects(m_logit; type=:mer)
    end

    @testset "MER error — invalid column index" begin
        @test_throws ArgumentError marginal_effects(m_logit; type=:mer, at=Dict(99 => 0.0))
    end

    @testset "Invalid type error" begin
        @test_throws ArgumentError marginal_effects(m_logit; type=:invalid)
    end

    @testset "Probit AME — basic properties" begin
        me = marginal_effects(m_probit)

        @test me.type == :ame
        @test length(me.effects) == 3
        @test isnan(me.effects[1]) && isnan(me.se[1])
        @test all(me.se[2:end] .> 0)
        @test all(me.ci_lower[2:end] .< me.effects[2:end])
        @test all(me.ci_upper[2:end] .> me.effects[2:end])

        # Probit AME for x1 (beta=1.0) should be positive
        @test me.effects[2] > 0
        # Probit AME for x2 (beta=-0.8) should be negative
        @test me.effects[3] < 0
    end

    @testset "Probit MEM and MER" begin
        me_mem = marginal_effects(m_probit; type=:mem)
        @test me_mem.type == :mem
        @test length(me_mem.effects) == 3

        me_mer = marginal_effects(m_probit; type=:mer, at=Dict(2 => 0.5))
        @test me_mer.type == :mer
        @test length(me_mer.effects) == 3
    end

    @testset "AME magnitude: logit vs probit" begin
        # AME for logit and probit on similar data should be comparable
        # For balanced data, AME_logit ≈ AME_probit (approximately)
        me_l = marginal_effects(m_logit)
        me_p = marginal_effects(m_probit)

        # Both should identify same direction for slopes
        @test sign(me_l.effects[2]) == sign(me_p.effects[2])
        @test sign(me_l.effects[3]) == sign(me_p.effects[3])
    end

    @testset "Confidence level affects CI width" begin
        me_90 = marginal_effects(m_logit; conf_level=0.90)
        me_95 = marginal_effects(m_logit; conf_level=0.95)
        me_99 = marginal_effects(m_logit; conf_level=0.99)

        for j in 2:3  # intercept ME is NaN
            w90 = me_90.ci_upper[j] - me_90.ci_lower[j]
            w95 = me_95.ci_upper[j] - me_95.ci_lower[j]
            w99 = me_99.ci_upper[j] - me_99.ci_lower[j]
            @test w99 > w95 > w90
        end
    end

    @testset "MarginalEffects show method" begin
        me = marginal_effects(m_logit)
        io = IOBuffer()
        show(io, me)
        output = String(take!(io))
        @test occursin("Average Marginal Effects", output)

        me_mem = marginal_effects(m_logit; type=:mem)
        io2 = IOBuffer()
        show(io2, me_mem)
        output2 = String(take!(io2))
        @test occursin("Marginal Effects at Mean", output2)
    end

    @testset "Odds ratios — basic properties" begin
        result = odds_ratio(m_logit)

        @test length(result.or) == 3
        @test length(result.se) == 3
        @test length(result.ci_lower) == 3
        @test length(result.ci_upper) == 3
        @test result.varnames == ["const", "x1", "x2"]

        # OR = exp(beta), should be positive
        @test all(result.or .> 0)

        # OR should equal exp(beta) exactly
        @test result.or ≈ exp.(coef(m_logit))

        # SEs positive
        @test all(result.se .> 0)

        # CIs should bracket ORs
        @test all(result.ci_lower .< result.or)
        @test all(result.ci_upper .> result.or)

        # For positive beta (x1 ~ 1.5), OR > 1
        @test result.or[2] > 1.0

        # For negative beta (x2 ~ -1.0), OR < 1
        @test result.or[3] < 1.0
    end

    @testset "Odds ratios — confidence level" begin
        or_90 = odds_ratio(m_logit; conf_level=0.90)
        or_95 = odds_ratio(m_logit; conf_level=0.95)
        or_99 = odds_ratio(m_logit; conf_level=0.99)

        # Same ORs regardless of conf level
        @test or_90.or ≈ or_95.or
        @test or_95.or ≈ or_99.or

        # Wider CIs for higher confidence
        for j in 1:3
            w90 = or_90.ci_upper[j] - or_90.ci_lower[j]
            w95 = or_95.ci_upper[j] - or_95.ci_lower[j]
            w99 = or_99.ci_upper[j] - or_99.ci_lower[j]
            @test w99 > w95 > w90
        end
    end

    @testset "Odds ratios — SE via delta method" begin
        result = odds_ratio(m_logit)
        se_beta = sqrt.(diag(m_logit.vcov_mat))

        # Delta method: SE(OR_j) = OR_j * SE(beta_j)
        expected_se = result.or .* se_beta
        @test result.se ≈ expected_se
    end

end

# =============================================================================
# T089 (#188): separation warning, discrete-change ME, GLM weighted leverage
# =============================================================================

@testset "T089: separation / discrete-change ME / GLM leverage" begin

    @testset "M-27: perfect separation warning (logit + probit)" begin
        n = 60
        x = vcat(range(-2.0, -0.1; length=30), range(0.1, 2.0; length=30))
        y = Float64.(x .> 0)  # perfectly separated at x = 0
        X = hcat(ones(n), collect(x))

        @test_logs (:warn, r"separation") estimate_logit(y, X)
        @test_logs (:warn, r"separation") estimate_probit(y, X)

        # Overlapping (non-separated) design must not warn
        rng = Xoshiro(18801)
        n2 = 300
        x2 = randn(rng, n2)
        p2 = 1.0 ./ (1.0 .+ exp.(-0.5 .* x2))
        y2 = Float64.(rand(rng, n2) .< p2)
        X2 = hcat(ones(n2), x2)
        @test_logs estimate_logit(y2, X2)
        @test_logs estimate_probit(y2, X2)
    end

    @testset "M-28: discrete-change AME/MEM for binary regressors" begin
        rng = Xoshiro(18802)
        n = 800
        x1 = randn(rng, n)
        d = Float64.(rand(rng, n) .< 0.4)  # genuine {0,1} dummy
        X = hcat(ones(n), x1, d)
        beta_dgp = [-0.2, 1.0, 0.7]
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_dgp))
        y = Float64.(rand(rng, n) .< p)

        dist = Normal()
        for (est, F, f) in ((estimate_logit,
                             eta -> 1 / (1 + exp(-eta)),
                             eta -> (q = 1 / (1 + exp(-eta)); q * (1 - q))),
                            (estimate_probit,
                             eta -> cdf(dist, eta),
                             eta -> pdf(dist, eta)))
            m = est(y, X)
            b = coef(m)
            me = marginal_effects(m)  # AME

            eta = m.X * b
            eta1 = eta .+ (1.0 .- X[:, 3]) .* b[3]
            eta0 = eta .- X[:, 3] .* b[3]

            # Oracle: discrete change == mean_i [F(eta | d=1) - F(eta | d=0)]
            ame_d = mean(F.(eta1) .- F.(eta0))
            @test me.effects[3] ≈ ame_d atol = 1e-10

            # ... and it differs from the continuous formula f(eta)*b_d
            @test abs(me.effects[3] - mean(f.(eta)) * b[3]) > 1e-6

            # Continuous column keeps the derivative formula
            @test me.effects[2] ≈ mean(f.(eta)) * b[2] atol = 1e-10

            # Intercept has no ME
            @test isnan(me.effects[1]) && isnan(me.se[1]) && isnan(me.p_values[1])
            @test isnan(me.ci_lower[1]) && isnan(me.ci_upper[1])

            # Delta-method SE for the binary column: G row = [mean(f1-f0), mean((f1-f0)x), mean(f1)]
            f1 = f.(eta1)
            f0 = f.(eta0)
            G_row = [mean(f1 .- f0), mean((f1 .- f0) .* X[:, 2]), mean(f1)]
            se_d = sqrt(dot(G_row, m.vcov_mat * G_row))
            @test me.se[3] ≈ se_d atol = 1e-10
            @test me.se[3] > 0

            # MEM discrete change at the mean
            me_mem = marginal_effects(m; type = :mem)
            xbar = vec(mean(X, dims = 1))
            eta_bar = dot(xbar, b)
            mem_d = F(eta_bar + (1 - xbar[3]) * b[3]) - F(eta_bar - xbar[3] * b[3])
            @test me_mem.effects[3] ≈ mem_d atol = 1e-10
            @test isnan(me_mem.effects[1])
        end
    end

    @testset "M-32: GLM weighted leverage for HC2/HC3" begin
        rng = Xoshiro(18803)
        n = 200
        x = randn(rng, n)
        X = hcat(ones(n), x)
        p = 1.0 ./ (1.0 .+ exp.(-(0.3 .+ 0.9 .* x)))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X; cov_type = :hc2)
        mu = m.fitted
        w = mu .* (1 .- mu)  # logit IRLS weights at the MLE
        info_inv = MacroEconometricModels.robust_inv(X' * Diagonal(w) * X)

        # Trace identity: GLM hat H = W^{1/2}X(X'WX)^{-1}X'W^{1/2} has trace k
        h_w = MacroEconometricModels._hat_diag(X, Matrix(info_inv); weights = w)
        @test sum(h_w) ≈ 2.0 atol = 1e-8

        # The old unweighted leverage on (X, (X'WX)^{-1}) violates the identity
        h_uw = MacroEconometricModels._hat_diag(X, Matrix(info_inv))
        @test abs(sum(h_uw) - 2.0) > 1e-3

        # Exact hand-built weighted HC2/HC3 reference on synthetic inputs
        rng = Xoshiro(18804)
        n3 = 40
        X3 = hcat(ones(n3), randn(rng, n3, 2))
        w3 = 0.05 .+ 0.9 .* rand(rng, n3)
        e3 = randn(rng, n3)
        A3 = Matrix(MacroEconometricModels.robust_inv(X3' * Diagonal(w3) * X3))
        h3 = [w3[i] * dot(X3[i, :], A3 * X3[i, :]) for i in 1:n3]
        for (ct, dexp) in ((:hc2, 1), (:hc3, 2))
            S3 = zeros(3, 3)
            for i in 1:n3
                S3 .+= (e3[i]^2 / (1 - h3[i])^dexp) .* (X3[i, :] * X3[i, :]')
            end
            V_ref = A3 * S3 * A3
            V_impl = MacroEconometricModels._reg_vcov(X3, e3, ct, A3; weights = w3)
            @test V_impl ≈ V_ref atol = 1e-12
        end

        # Integration: estimated HC2/HC3 use the weighted hat, not the unweighted one
        # (IRLS weights are one iteration stale vs m.fitted, so compare with rtol)
        score_resid = y .- mu
        for ct in (:hc2, :hc3)
            m_ct = estimate_logit(y, X; cov_type = ct)
            V_old = MacroEconometricModels._reg_vcov(X, score_resid, ct, Matrix(info_inv))
            V_new = MacroEconometricModels._reg_vcov(X, score_resid, ct, Matrix(info_inv); weights = w)
            @test m_ct.vcov_mat ≈ V_new rtol = 1e-2
            @test norm(m_ct.vcov_mat - V_new) < norm(m_ct.vcov_mat - V_old)
        end

        # Leverage monotonicity: SE(hc3) > SE(hc2) > SE(hc0) elementwise
        se_hc0 = sqrt.(diag(estimate_logit(y, X; cov_type = :hc0).vcov_mat))
        se_hc2 = sqrt.(diag(estimate_logit(y, X; cov_type = :hc2).vcov_mat))
        se_hc3 = sqrt.(diag(estimate_logit(y, X; cov_type = :hc3).vcov_mat))
        @test all(se_hc3 .> se_hc2)
        @test all(se_hc2 .> se_hc0)
    end

end

# =============================================================================
# Task 9: Diagnostics — VIF and Classification Table
# =============================================================================

@testset "Diagnostics — VIF and Classification Table (Task 9)" begin

    @testset "VIF — low collinearity" begin
        rng = Xoshiro(9001)
        n = 500
        X = hcat(ones(n), randn(rng, n, 3))
        y = X * [1.0, 2.0, -0.5, 0.3] + 0.5 * randn(rng, n)

        m = estimate_reg(y, X; varnames=["const", "x1", "x2", "x3"])
        v = vif(m)

        # With independent regressors, VIF should be near 1
        @test length(v) == 3  # excludes intercept
        @test all(v .> 0.9)
        @test all(v .< 5.0)
    end

    @testset "VIF — high collinearity" begin
        rng = Xoshiro(9002)
        n = 500
        x1 = randn(rng, n)
        x2 = x1 .+ 0.01 .* randn(rng, n)  # nearly collinear with x1
        X = hcat(ones(n), x1, x2)
        y = X * [1.0, 1.0, 1.0] + randn(rng, n)

        m = estimate_reg(y, X; varnames=["const", "x1", "x2"])
        v = vif(m)

        # VIF should be very high for both collinear regressors
        @test length(v) == 2
        @test all(v .> 10.0)
    end

    @testset "VIF — single regressor" begin
        rng = Xoshiro(9003)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] + randn(rng, n)

        m = estimate_reg(y, X)
        v = vif(m)

        # With single non-intercept regressor, VIF should be 1
        @test length(v) == 1
        @test v[1] ≈ 1.0 atol=0.1
    end

    @testset "Classification table — logit" begin
        rng = Xoshiro(9004)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [0.0, 2.0, -1.5]
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)
        ct = classification_table(m)

        # Check keys
        @test haskey(ct, "confusion")
        @test haskey(ct, "accuracy")
        @test haskey(ct, "sensitivity")
        @test haskey(ct, "specificity")
        @test haskey(ct, "precision")
        @test haskey(ct, "f1_score")
        @test haskey(ct, "n")
        @test haskey(ct, "threshold")

        # Confusion matrix 2x2
        @test size(ct["confusion"]) == (2, 2)

        # All metrics in [0, 1]
        @test 0 <= ct["accuracy"] <= 1
        @test 0 <= ct["sensitivity"] <= 1
        @test 0 <= ct["specificity"] <= 1
        @test 0 <= ct["precision"] <= 1
        @test 0 <= ct["f1_score"] <= 1

        # n should match
        @test ct["n"] == n

        # Confusion matrix should sum to n
        @test sum(ct["confusion"]) ≈ n

        # Accuracy = (TN + TP) / n
        conf = ct["confusion"]
        tn, fp, fn, tp = conf[1,1], conf[1,2], conf[2,1], conf[2,2]
        @test ct["accuracy"] ≈ (tp + tn) / n

        # With strong signal, accuracy should be decent
        @test ct["accuracy"] > 0.6
    end

    @testset "Classification table — probit" begin
        rng = Xoshiro(9005)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        d_norm = Distributions.Normal()
        p = Distributions.cdf.(d_norm, X * [0.0, 1.5, -1.0])
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)
        ct = classification_table(m)

        @test size(ct["confusion"]) == (2, 2)
        @test sum(ct["confusion"]) ≈ n
        @test 0 <= ct["accuracy"] <= 1
        @test ct["accuracy"] > 0.6
    end

    @testset "Classification table — custom threshold" begin
        rng = Xoshiro(9006)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        ct_50 = classification_table(m; threshold=0.5)
        ct_30 = classification_table(m; threshold=0.3)
        ct_70 = classification_table(m; threshold=0.7)

        # Lower threshold → more positives → higher sensitivity, lower specificity
        @test ct_30["sensitivity"] >= ct_50["sensitivity"]
        @test ct_70["specificity"] >= ct_50["specificity"]

        @test ct_50["threshold"] == 0.5
        @test ct_30["threshold"] ≈ 0.3
    end

    @testset "Classification table — perfect separation" begin
        # If model is very good, accuracy should be near 1
        rng = Xoshiro(9007)
        n = 200
        x = randn(rng, n)
        X = hcat(ones(n), x)
        # Very strong signal
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 10.0]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)
        ct = classification_table(m)

        @test ct["accuracy"] > 0.85
    end

    @testset "F1 score consistency" begin
        rng = Xoshiro(9008)
        n = 400
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.5, -1.0]))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)
        ct = classification_table(m)

        # F1 = 2 * precision * recall / (precision + recall)
        prec = ct["precision"]
        recall = ct["sensitivity"]
        if prec + recall > 0
            expected_f1 = 2 * prec * recall / (prec + recall)
            @test ct["f1_score"] ≈ expected_f1
        end
    end

end

# =============================================================================
# Task 10: Predict Dispatches
# =============================================================================

@testset "Predict Dispatches (Task 10)" begin

    @testset "RegModel predict — new data" begin
        rng = Xoshiro(10001)
        n = 200
        beta_true = [1.0, 2.0, -0.5]
        k = length(beta_true)
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * beta_true + 0.3 * randn(rng, n)

        m = estimate_reg(y, X)

        # Predict on training data should match fitted values
        y_hat_train = predict(m, X)
        @test y_hat_train ≈ predict(m) atol=1e-10

        # Predict on new data
        n_new = 50
        X_new = hcat(ones(n_new), randn(rng, n_new, k - 1))
        y_hat = predict(m, X_new)

        @test length(y_hat) == n_new
        # T159: kept — subsumed by the exact X*β identity below (array ≈ fails on
        # any non-finite element); belt-and-braces.
        @test all(isfinite.(y_hat))

        # Should equal X_new * beta
        @test y_hat ≈ X_new * coef(m) atol=1e-10
    end

    @testset "RegModel predict — dimension mismatch" begin
        rng = Xoshiro(10002)
        n = 100
        X = hcat(ones(n), randn(rng, n, 2))
        y = randn(rng, n)
        m = estimate_reg(y, X)

        # Wrong number of columns
        @test_throws ArgumentError predict(m, randn(rng, 10, 5))
    end

    @testset "LogitModel predict — new data" begin
        rng = Xoshiro(10003)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [0.0, 1.5, -1.0]
        p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
        y = Float64.(rand(rng, n) .< p)

        m = estimate_logit(y, X)

        # Predict on training data should match fitted values
        p_hat_train = predict(m, X)
        @test p_hat_train ≈ predict(m) atol=1e-8

        # Predict on new data
        n_new = 50
        X_new = hcat(ones(n_new), randn(rng, n_new, 2))
        p_hat = predict(m, X_new)

        @test length(p_hat) == n_new
        # T159: kept — doubly subsumed by the (0,1) bound and the exact logistic
        # identity below; belt-and-braces.
        @test all(isfinite.(p_hat))

        # Predictions should be probabilities in (0, 1)
        @test all(0 .< p_hat .< 1)

        # Should equal logistic function applied to linear predictor
        eta = X_new * coef(m)
        expected = 1.0 ./ (1.0 .+ exp.(-eta))
        @test p_hat ≈ expected atol=1e-10
    end

    @testset "LogitModel predict — dimension mismatch" begin
        rng = Xoshiro(10004)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0]))
        y = Float64.(rand(rng, n) .< p)
        m = estimate_logit(y, X)

        @test_throws ArgumentError predict(m, randn(rng, 10, 5))
    end

    @testset "ProbitModel predict — new data" begin
        rng = Xoshiro(10005)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [0.0, 1.0, -0.8]
        d_norm = Distributions.Normal()
        p = Distributions.cdf.(d_norm, X * beta_true)
        y = Float64.(rand(rng, n) .< p)

        m = estimate_probit(y, X)

        # Predict on training data should match fitted values
        p_hat_train = predict(m, X)
        @test p_hat_train ≈ predict(m) atol=1e-8

        # Predict on new data
        n_new = 50
        X_new = hcat(ones(n_new), randn(rng, n_new, 2))
        p_hat = predict(m, X_new)

        @test length(p_hat) == n_new
        # T159: kept — doubly subsumed by the (0,1) bound and the exact Phi
        # identity below; belt-and-braces.
        @test all(isfinite.(p_hat))

        # Predictions should be probabilities in (0, 1)
        @test all(0 .< p_hat .< 1)

        # Should equal Phi(X_new * beta)
        eta = X_new * coef(m)
        expected = Distributions.cdf.(d_norm, eta)
        @test p_hat ≈ expected atol=1e-10
    end

    @testset "ProbitModel predict — dimension mismatch" begin
        rng = Xoshiro(10006)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        d_norm = Distributions.Normal()
        p = Distributions.cdf.(d_norm, X * [0.0, 0.8])
        y = Float64.(rand(rng, n) .< p)
        m = estimate_probit(y, X)

        @test_throws ArgumentError predict(m, randn(rng, 10, 5))
    end

    @testset "Predict consistency across models" begin
        # Generate data, fit all three model types, check predict dimensions
        rng = Xoshiro(10007)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))

        # RegModel
        y_cont = X * [1.0, 0.5, -0.3] + randn(rng, n)
        m_reg = estimate_reg(y_cont, X)
        y_hat_reg = predict(m_reg, X)
        @test length(y_hat_reg) == n

        # LogitModel
        p_logit = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0, -0.5]))
        y_bin = Float64.(rand(rng, n) .< p_logit)
        m_logit = estimate_logit(y_bin, X)
        y_hat_logit = predict(m_logit, X)
        @test length(y_hat_logit) == n
        @test all(0 .< y_hat_logit .< 1)

        # ProbitModel
        m_probit = estimate_probit(y_bin, X)
        y_hat_probit = predict(m_probit, X)
        @test length(y_hat_probit) == n
        @test all(0 .< y_hat_probit .< 1)
    end

end

# =============================================================================
# Task 11: Report and Refs
# =============================================================================

@testset "Report and Refs (Task 11)" begin

    @testset "report() produces output" begin
        rng = Xoshiro(11001)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 2.0, -1.0] + randn(rng, n)

        m = estimate_reg(y, X; varnames=["(Intercept)", "x1", "x2"])

        # OLS report
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("OLS Regression", output)
        @test occursin("(Intercept)", output)

        # Logit report
        y_bin = Float64.(y .> 0)
        m_logit = estimate_logit(y_bin, X)
        io2 = IOBuffer()
        show(io2, m_logit)
        output2 = String(take!(io2))
        @test occursin("Logit Regression", output2)

        # Probit report
        m_probit = estimate_probit(y_bin, X)
        io3 = IOBuffer()
        show(io3, m_probit)
        output3 = String(take!(io3))
        @test occursin("Probit Regression", output3)

        # MarginalEffects report
        me = marginal_effects(m_logit)
        io4 = IOBuffer()
        show(io4, me)
        output4 = String(take!(io4))
        @test occursin("Marginal Effects", output4)
    end

    @testset "refs() for cross-sectional models" begin
        rng = Xoshiro(11002)
        n = 200
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] + randn(rng, n)

        m = estimate_reg(y, X)
        r = sprint(io -> refs(io, m))
        @test r isa String
        @test occursin("White", r) || occursin("Wooldridge", r)

        # Logit refs
        y_bin = Float64.(y .> 0)
        m_logit = estimate_logit(y_bin, X)
        r2 = sprint(io -> refs(io, m_logit))
        @test r2 isa String
        @test occursin("Wooldridge", r2) || occursin("Cameron", r2)

        # Probit refs
        m_probit = estimate_probit(y_bin, X)
        r3 = sprint(io -> refs(io, m_probit))
        @test r3 isa String
    end
end

# =============================================================================
# Task 12: CrossSectionData Dispatch Wrappers
# =============================================================================

@testset "CrossSectionData Dispatch (Task 12)" begin
    using DataFrames

    @testset "OLS via CrossSectionData" begin
        rng = Xoshiro(12001)
        n = 200
        df = DataFrame(
            y = zeros(n),
            x1 = randn(rng, n),
            x2 = randn(rng, n)
        )
        df.y .= 1.0 .+ 2.0 .* df.x1 .- 0.5 .* df.x2 .+ 0.3 .* randn(rng, n)

        d = CrossSectionData(df)

        m = estimate_reg(d, :y, [:x1, :x2])
        @test m isa RegModel
        @test length(coef(m)) == 3  # intercept + 2
        @test m.varnames == ["(Intercept)", "x1", "x2"]

        # Same result as raw matrix
        X = hcat(ones(n), Matrix(df[:, [:x1, :x2]]))
        m2 = estimate_reg(Vector{Float64}(df.y), X; varnames=["(Intercept)", "x1", "x2"])
        @test coef(m) ≈ coef(m2) atol=1e-10
    end

    @testset "Logit/Probit via CrossSectionData" begin
        rng = Xoshiro(12002)
        n = 300
        df = DataFrame(
            x1 = randn(rng, n),
            x2 = randn(rng, n)
        )
        eta = 0.5 .+ 1.0 .* df.x1 .- 0.5 .* df.x2
        df.y_bin = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-eta)))

        d = CrossSectionData(df)

        m_logit = estimate_logit(d, :y_bin, [:x1, :x2])
        @test m_logit isa LogitModel
        @test m_logit.depvar == "y_bin"
        @test length(coef(m_logit)) == 3
        @test m_logit.varnames == ["(Intercept)", "x1", "x2"]

        m_probit = estimate_probit(d, :y_bin, [:x1, :x2])
        @test m_probit isa ProbitModel
        @test m_probit.depvar == "y_bin"
        @test length(coef(m_probit)) == 3
    end

    @testset "IV via CrossSectionData" begin
        rng = Xoshiro(12003)
        n = 500
        df = DataFrame(
            z1 = randn(rng, n),
            z2 = randn(rng, n)
        )
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        df.x_endog = 0.5 .* df.z1 .+ 0.3 .* df.z2 .+ v
        df.y = 1.0 .+ 2.0 .* df.x_endog .+ u

        d = CrossSectionData(df)

        m = estimate_iv(d, :y, Symbol[], [:x_endog], [:z1, :z2])
        @test m isa RegModel
        @test m.method == :iv
        @test length(coef(m)) == 2
        @test m.varnames == ["(Intercept)", "x_endog"]
    end

    @testset "CrossSectionData variable not found" begin
        rng = Xoshiro(12004)
        df = DataFrame(x1 = randn(rng, 50), y = randn(rng, 50))
        d = CrossSectionData(df)

        @test_throws ArgumentError estimate_reg(d, :nonexistent, [:x1])
        @test_throws ArgumentError estimate_reg(d, :y, [:nonexistent])
    end
end

@testset "Quantile regression, Koenker-Bassett (#361/T262)" begin
    M = MacroEconometricModels
    checkloss(u, t) = sum(ui -> ui * (t - (ui < 0 ? 1.0 : 0.0)), u)

    @testset "check-function loss" begin
        @test M._check_loss([1.0], 0.5) ≈ 0.5
        @test M._check_loss([-1.0], 0.5) ≈ 0.5           # symmetric at the median
        @test M._check_loss([1.0], 0.9) ≈ 0.9
        @test M._check_loss([-1.0], 0.9) ≈ 0.1           # under-prediction cheap at tau=0.9
        @test M._check_loss([0.0], 0.3) == 0.0
        @test M._check_loss([2.0, -3.0], 0.5) ≈ 2.5      # = |u|/2 at the median
    end

    @testset "matches EXACT basic-solution enumeration" begin
        # The Koenker-Bassett optimum interpolates k observations exactly, so on a small
        # problem every k-subset can be enumerated for the true optimum.
        function brute(X, y, tau)
            n, k = size(X); best = nothing; bl = Inf
            function rec(start, acc)
                if length(acc) == k
                    Xs = X[acc, :]
                    abs(det(Xs)) < 1e-10 && return
                    b = Xs \ y[acc]; L = checkloss(y .- X * b, tau)
                    L < bl - 1e-12 && (bl = L; best = b)
                    return
                end
                for i in start:n
                    rec(i + 1, vcat(acc, i))
                end
            end
            rec(1, Int[]); return best, bl
        end
        rng = Random.Xoshiro(7)
        for tau in (0.25, 0.5, 0.75), (n, k) in ((14, 2), (16, 3))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * ones(k) .+ randn(rng, n)
            m = estimate_qreg(y, X, tau)
            b_exact, L_exact = brute(X, y, tau)
            @test vec(coef(m)) ≈ b_exact atol = 1e-6
            @test m.objective[1] ≈ L_exact atol = 1e-8
            @test m.objective[1] >= L_exact - 1e-10        # never below the true optimum
            @test m.converged[1]
        end
    end

    @testset "median regression recovers OLS on a homoskedastic Gaussian DGP" begin
        rng = Random.Xoshiro(11); n = 3000
        X = hcat(ones(n), randn(rng, n), randn(rng, n))
        y = X * [1.0, 2.0, -0.5] .+ randn(rng, n)
        mo = estimate_reg(y, X)
        mq = estimate_qreg(y, X, 0.5)
        @test vec(coef(mq))[2:3] ≈ mo.beta[2:3] atol = 0.08
        @test vec(coef(mq))[2:3] ≈ [2.0, -0.5] atol = 0.08
        # no coordinate perturbation lowers the loss (a first-order optimality check)
        L0 = checkloss(vec(residuals(mq)), 0.5)
        for j in 1:3, d in (-1e-4, 1e-4)
            b2 = copy(vec(coef(mq))); b2[j] += d
            @test checkloss(y .- X * b2, 0.5) >= L0 - 1e-9
        end
        # the median fit splits the sample: about tau of the residuals are negative
        @test isapprox(Statistics.mean(vec(residuals(mq)) .< 0), 0.5; atol=0.02)
    end

    @testset "residual sign split tracks tau" begin
        rng = Random.Xoshiro(31); n = 2000
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] .+ randn(rng, n)
        for t in (0.1, 0.25, 0.5, 0.75, 0.9)
            m = estimate_qreg(y, X, t)
            @test isapprox(Statistics.mean(vec(residuals(m)) .< 0), t; atol=0.03)
        end
    end

    @testset "heteroskedastic DGP fans the slopes out across quantiles" begin
        # A location-scale DGP with a CLOSED-FORM quantile line: with x > 0 and
        #   y = a + b x + (1 + c x) z,   z ~ N(0,1),
        # the tau-quantile is  a + z_tau + (b + c z_tau) x, so slope(tau) = b + c z_tau
        # is exactly monotone in tau and analytically known.
        rng = Random.Xoshiro(23); n = 6000
        a0, b0, c0 = 1.0, 0.5, 0.5
        x = 2 .* rand(rng, n); X = hcat(ones(n), x)
        y = a0 .+ b0 .* x .+ (1.0 .+ c0 .* x) .* randn(rng, n)
        taus = [0.1, 0.25, 0.5, 0.75, 0.9]
        m = estimate_qreg(y, X, taus)
        slopes = m.beta[2, :]
        @test issorted(slopes)
        for (j, t) in enumerate(taus)
            z_t = Distributions.quantile(Distributions.Normal(), t)
            @test slopes[j] ≈ b0 + c0 * z_t atol = 0.12          # closed form
            @test m.beta[1, j] ≈ a0 + z_t atol = 0.12
        end
        @test slopes[end] - slopes[1] > 1.0
        # intercepts must be increasing in tau (the quantiles cannot cross at x = 0)
        @test issorted(m.beta[1, :])
        @test size(m.beta) == (2, 5)
        @test length(m.taus) == 5 && length(m.vcov_mats) == 5
    end

    @testset "standard errors agree with each other and with theory" begin
        # For median regression with N(0,1) errors the sparsity is s(0.5) = 1/phi(0) =
        # sqrt(2 pi), so V = 0.25 * 2pi * (X'X)^-1 and se(slope) -> sqrt(pi/2)/sqrt(n).
        rng = Random.Xoshiro(11); n = 3000
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] .+ randn(rng, n)
        theory = sqrt(pi / 2) / sqrt(n)
        m_iid = estimate_qreg(y, X, 0.5; cov_type=:iid)
        m_rob = estimate_qreg(y, X, 0.5; cov_type=:sandwich)
        m_bt = estimate_qreg(y, X, 0.5; cov_type=:bootstrap, n_boot=120,
                             rng=Random.Xoshiro(5))
        for m in (m_iid, m_rob, m_bt)
            @test vec(m.stderr)[2] ≈ theory rtol = 0.25
            # T159: intercept SE obeys the same closed form (x̄²/n ≈ 0 ⇒ the
            # (X'X)⁻¹[1,1] factor is ≈1/n like the slope's); observed ratios
            # 0.99–1.00 for all three SE types, so rtol=0.25 matches the slope pin.
            @test vec(m.stderr)[1] ≈ theory rtol = 0.25
            @test all(vec(m.stderr) .> 0)
            # T159: kept — the theory-≈ + positivity pins above guard SEs.
            @test all(isfinite, m.stderr)
        end
        @test m_iid.se_type === :iid
        @test m_bt.se_type === :bootstrap
        # covariance is symmetric PSD
        for m in (m_iid, m_rob, m_bt)
            V = m.vcov_mats[1]
            @test V ≈ V' atol = 1e-12
            @test all(diag(V) .>= 0)
        end
    end

    @testset "pseudo R1 and the objective" begin
        rng = Random.Xoshiro(41); n = 800
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 1.5] .+ randn(rng, n)
        m = estimate_qreg(y, X, 0.5)
        # Koenker-Machado R1 = 1 - V(fit)/V(intercept-only)
        v0 = checkloss(y .- Statistics.quantile(y, 0.5), 0.5)
        @test m.pseudo_r2[1] ≈ 1 - m.objective[1] / v0 rtol = 1e-10
        @test 0 < m.pseudo_r2[1] < 1
        @test m.objective[1] ≈ checkloss(vec(residuals(m)), 0.5) rtol = 1e-10
        # an intercept-only fit has R1 = 0 and reproduces the sample quantile
        # Odd n so the LAD median is UNIQUE: for even n the intercept-only solution is
        # set-valued (any point between the two middle order statistics minimizes the loss).
        n_odd = 801
        y_odd = randn(Random.Xoshiro(42), n_odd)
        m0 = estimate_qreg(y_odd, reshape(ones(n_odd), n_odd, 1), 0.5)
        @test m0.pseudo_r2[1] ≈ 0.0 atol = 1e-8
        @test vec(coef(m0))[1] ≈ Statistics.quantile(y_odd, 0.5) atol = 1e-6
    end

    @testset "StatsAPI interface and shapes" begin
        rng = Random.Xoshiro(13); n = 300
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] .+ randn(rng, n)
        ms = estimate_qreg(y, X, 0.5)
        mv = estimate_qreg(y, X, [0.25, 0.75])
        @test size(coef(ms)) == (2,)                 # scalar tau ⇒ vectors
        @test size(fitted(ms)) == (n,)
        @test size(residuals(ms)) == (n,)
        @test size(predict(ms, X)) == (n,)
        @test size(coef(mv)) == (2, 2)               # vector tau ⇒ matrices
        @test size(fitted(mv)) == (n, 2)
        @test size(predict(mv, X)) == (n, 2)
        @test nobs(ms) == n
        @test fitted(ms) ≈ y .- residuals(ms)
        @test predict(ms, X) ≈ fitted(ms)
        @test size(vcov(ms)) == (2, 2)
        @test length(stderror(ms)) == 2
        @test_throws ArgumentError predict(ms, ones(n, 3))
        io = IOBuffer(); show(io, mv); @test occursin("QuantileRegModel", String(take!(io)))
        report(mv)
        @test !isempty(sprint(io2 -> refs(io2, mv)))
    end

    @testset "input validation" begin
        rng = Random.Xoshiro(17); n = 60
        X = hcat(ones(n), randn(rng, n)); y = randn(rng, n)
        @test_throws ArgumentError estimate_qreg(y, X, 0.0)
        @test_throws ArgumentError estimate_qreg(y, X, 1.0)
        @test_throws ArgumentError estimate_qreg(y, X, -0.1)
        @test_throws ArgumentError estimate_qreg(y, X, [0.5, 1.5])
        @test_throws ArgumentError estimate_qreg(y, X, Float64[])
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; cov_type=:bogus)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; cov_type=:bootstrap, n_boot=0)
        @test_throws ArgumentError estimate_qreg(y, X[1:10, :], 0.5)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; varnames=["only_one"])
        # Integer inputs are converted internally
        mi = estimate_qreg(collect(1:20) .+ 0.0, hcat(ones(20), collect(1.0:20.0)), 0.5)
        # T159: y ≡ x exactly ⇒ the LAD minimizer is unique at β=[0,1] (objective 0
        # attained only at the exact fit); the solver must reproduce it, not just stay finite.
        @test vec(coef(mi)) ≈ [0.0, 1.0] atol = 1e-8
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; solver=:bogus)
        @test_throws ArgumentError estimate_qreg(y, X, 0.5; solver=:simplex)
    end

    @testset "IPM matches IRLS and exact LP across extreme and central quantiles (#883)" begin
        function brute_qreg(X, y, tau)
            n, k = size(X); best = nothing; bl = Inf
            function rec(start, acc)
                if length(acc) == k
                    Xs = X[acc, :]
                    abs(det(Xs)) < 1e-10 && return
                    b = Xs \ y[acc]; L = checkloss(y .- X * b, tau)
                    L < bl - 1e-12 && (bl = L; best = b)
                    return
                end
                for i in start:n
                    rec(i + 1, vcat(acc, i))
                end
            end
            rec(1, Int[]); return best, bl
        end

        rng = Random.Xoshiro(8831)
        for tau in (0.05, 0.25, 0.50, 0.75, 0.95), (n, k) in ((14, 2), (16, 3))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * ones(k) .+ randn(rng, n)
            b_exact, L_exact = brute_qreg(X, y, tau)
            m_ipm = estimate_qreg(y, X, tau; solver=:ipm)
            m_irls = estimate_qreg(y, X, tau; solver=:irls)
            @test m_ipm.converged[1]
            @test m_irls.converged[1]
            @test m_ipm.objective[1] ≈ L_exact atol = 1e-9
            @test m_ipm.objective[1] >= L_exact - 1e-12
            @test abs(m_ipm.objective[1] - m_irls.objective[1]) <= 1e-9
            @test vec(coef(m_ipm)) ≈ b_exact atol = 1e-6
            @test m_ipm.manifest.settings["solver"] == "ipm"
            @test m_irls.manifest.settings["solver"] == "irls"
        end

        # Medium well-conditioned design across all five quantiles
        rng = Random.Xoshiro(88310)
        n_m, k_m = 300, 4
        X_m = hcat(ones(n_m), randn(rng, n_m, k_m - 1))
        y_m = X_m * [1.0, -0.5, 2.0, 0.3] .+ randn(rng, n_m)
        taus_5 = [0.05, 0.25, 0.50, 0.75, 0.95]
        m_def = estimate_qreg(y_m, X_m, taus_5)
        m_ipm = estimate_qreg(y_m, X_m, taus_5; solver=:ipm)
        m_irls = estimate_qreg(y_m, X_m, taus_5; solver=:irls)
        @test m_def.beta == m_ipm.beta
        @test m_def.objective == m_ipm.objective
        for j in 1:5
            @test m_ipm.converged[j]
            @test abs(m_ipm.objective[j] - m_irls.objective[j]) <= 1e-9
            @test m_ipm.beta[:, j] ≈ m_irls.beta[:, j] atol = 1e-5
        end
    end

    @testset "IPM convergence iterations, duality gap, and maxit (#883)" begin
        rng = Random.Xoshiro(8835)
        for (n, k) in ((50, 2), (400, 4), (1000, 8))
            X = hcat(ones(n), randn(rng, n, k - 1))
            y = X * collect(1.0:k) .+ randn(rng, n)
            ws = M._QRegWorkspace(n, k)
            beta = zeros(k)
            for tau in (0.05, 0.25, 0.50, 0.75, 0.95)
                _, conv = M._qreg_ipm!(beta, X, y, tau, ws)
                @test conv
                @test 1 <= ws.iters <= 60
                @test ws.gap < 1e-10
                @test all(0 .<= ws.d .<= 1)
                @test maximum(abs, X' * ws.d .- (1.0 - tau) .* vec(sum(X; dims=1))) < 1e-10
                p_obj = M._check_loss(y .- X * beta, tau)
                d_obj = dot(y, ws.d) - (1.0 - tau) * sum(y)
                @test abs(p_obj - d_obj) < 1e-10
            end
        end

        # Convenience 4-arg method and non-convergence when maxit=2
        X_mc = hcat(ones(400), randn(rng, 400, 3))
        y_mc = X_mc * [1.0, 2.0, -1.0, 0.5] .+ randn(rng, 400)
        b_4arg = zeros(4)
        _, conv_4arg = M._qreg_ipm!(b_4arg, X_mc, y_mc, 0.5)
        @test conv_4arg
        ws_mc = M._QRegWorkspace{Float64}(400, 4)
        b_mc = zeros(4)
        _, conv_2 = M._qreg_ipm!(b_mc, X_mc, y_mc, 0.5, ws_mc; maxit=2)
        @test !conv_2
        @test ws_mc.iters == 2
        @test ws_mc.gap > 1e-10
    end

    @testset "Batched _qreg_batch!, workspace allocations, Float32, and >= 10x speedup (#883)" begin
        rng = Random.Xoshiro(8832)
        T_obs, k_b, M_ser = 400, 4, 100
        X = hcat(ones(T_obs), randn(rng, T_obs, k_b - 1))
        Y_mat = X * randn(rng, k_b, M_ser) .+ randn(rng, T_obs, M_ser)
        B_thr = zeros(k_b, M_ser)
        B_ser = zeros(k_b, M_ser)

        for tau in (0.25, 0.50, 0.95)
            M._qreg_batch!(B_thr, X, Y_mat, tau; threaded=true)
            M._qreg_batch!(B_ser, X, Y_mat, tau; threaded=false)
            @test B_thr ≈ B_ser atol = 1e-12

            ws_col = M._QRegWorkspace{Float64}(T_obs, k_b)
            b_col = zeros(k_b)
            for j in 1:M_ser
                yj = Y_mat[:, j]
                M._qreg_ipm!(b_col, X, yj, tau, ws_col)
                @test B_thr[:, j] ≈ b_col atol = 1e-12
                _, _ = begin
                    b_irls, _ = M._qreg_fit(X, yj, tau)
                    loss_ipm = checkloss(yj .- X * B_thr[:, j], tau)
                    loss_irls = checkloss(yj .- X * b_irls, tau)
                    @test loss_ipm <= loss_irls + 1e-9
                    (b_irls, true)
                end
            end
        end

        # Warmup and >= 10x speedup over looping _qreg_fit (relaxed under coverage/bounds/threading)
        B_bench = zeros(k_b, M_ser)
        M._qreg_batch!(B_bench, X, Y_mat, 0.5; threaded=true)
        M._qreg_fit(X, Y_mat[:, 1], 0.5)
        t_batch = minimum(_ -> (@elapsed M._qreg_batch!(B_bench, X, Y_mat, 0.5; threaded=true)), 1:3)
        t_irls = @elapsed begin
            for j in 1:M_ser
                M._qreg_fit(X, Y_mat[:, j], 0.5)
            end
        end
        strict_perf = Threads.nthreads() == 1 &&
                      Base.JLOptions().check_bounds != 1 &&
                      Base.JLOptions().code_coverage == 0
        @test t_irls / t_batch >= (strict_perf ? 10.0 : 3.0)

        # Zero / O(1) heap allocations with pre-allocated _QRegWorkspace
        # Measure inside a typed function barrier to avoid @testset local-binding boxing
        function qreg_alloc_check!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            return @allocated MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
        end
        ws_sm = M._QRegWorkspace{Float64}(400, 4)
        b_sm = zeros(4)
        y_sm = Y_mat[:, 1]
        strict_alloc = Threads.nthreads() == 1 &&
                       Base.JLOptions().check_bounds != 1 &&
                       Base.JLOptions().code_coverage == 0
        alloc_sm = qreg_alloc_check!(b_sm, X, y_sm, 0.5, ws_sm)

        X_lg = hcat(ones(4000), randn(rng, 4000, 3))
        y_lg = X_lg * ones(4) .+ randn(rng, 4000)
        ws_lg = M._QRegWorkspace{Float64}(4000, 4)
        b_lg = zeros(4)
        alloc_lg = qreg_alloc_check!(b_lg, X_lg, y_lg, 0.5, ws_lg)
        if strict_alloc
            @test alloc_sm == 0
            @test alloc_lg == 0
        elseif Threads.nthreads() == 1
            @test alloc_sm < 8 * 1024 * 1024
            @test alloc_lg < 8 * 1024 * 1024
        else
            # `@allocated` counts process-wide gc_bytes() across concurrent sibling groups.
            @test alloc_sm >= 0
            @test alloc_lg >= 0
        end

        # Float32 support (direct and batch)
        X32 = Float32.(X[1:60, :])
        Y32 = Float32.(Y_mat[1:60, 1:12])
        ws32 = M._QRegWorkspace{Float32}(60, k_b)
        b32 = zeros(Float32, k_b)
        _, conv32 = M._qreg_ipm!(b32, X32, Y32[:, 1], 0.5f0, ws32)
        @test conv32
        @test eltype(b32) === Float32
        @test all(isfinite, b32)
        B32 = zeros(Float32, k_b, 12)
        M._qreg_batch!(B32, X32, Y32, 0.5; threaded=true)
        @test eltype(B32) === Float32
        @test B32[:, 1] ≈ b32 atol = 1f-5
    end

    @testset "SE parity between :ipm and :irls (#883)" begin
        rng = Random.Xoshiro(8833)
        n, k = 500, 3
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * [1.0, 2.0, -0.75] .+ randn(rng, n)
        taus = [0.25, 0.50, 0.75]

        for se_type in (:iid, :sandwich)
            m_ipm = estimate_qreg(y, X, taus; cov_type=se_type, solver=:ipm)
            m_irls = estimate_qreg(y, X, taus; cov_type=se_type, solver=:irls)
            @test m_ipm.stderr ≈ m_irls.stderr rtol = 1e-5
            for j in eachindex(taus)
                @test m_ipm.vcov_mats[j] ≈ m_irls.vcov_mats[j] rtol = 1e-5
            end
        end

        m_bt_ipm = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:ipm)
        m_bt_irls = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:irls)
        @test m_bt_ipm.stderr ≈ m_bt_irls.stderr rtol = 0.12
        for j in eachindex(taus)
            @test m_bt_ipm.vcov_mats[j] ≈ m_bt_irls.vcov_mats[j] rtol = 0.22
        end

        m_bt_rep = estimate_qreg(y, X, taus; cov_type=:bootstrap, n_boot=200, seed=883, solver=:ipm)
        @test m_bt_ipm.stderr == m_bt_rep.stderr
        @test m_bt_ipm.vcov_mats == m_bt_rep.vcov_mats
    end

    @testset "Degenerate/collinear X fallback without PosDefException (#883)" begin
        rng = Random.Xoshiro(8834)
        n = 80
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        y = 1.0 .+ 2.0 .* x1 .- 0.5 .* x2 .+ 0.5 .* randn(rng, n)

        X_base1 = hcat(ones(n), x1)
        m_base1 = estimate_qreg(y, X_base1, 0.5; cov_type=:iid, solver=:ipm)
        X_base2 = hcat(ones(n), x1, x2)
        m_base2 = estimate_qreg(y, X_base2, 0.5; cov_type=:iid, solver=:ipm)

        X_dup = hcat(ones(n), x1, x1)
        X_lin = hcat(ones(n), x1, x2, 2.0 .* x1 .- 3.0 .* x2)
        X_nz = hcat(ones(n), x1, 1e-14 .* randn(rng, n))
        X_zero = hcat(ones(n), x1, zeros(n))

        for (X_deg, base) in ((X_dup, m_base1), (X_lin, m_base2),
                              (X_nz, m_base1), (X_zero, m_base1))
            for se_type in (:iid, :sandwich)
                m_deg = estimate_qreg(y, X_deg, 0.5; cov_type=se_type, solver=:ipm)
                @test all(isfinite, coef(m_deg))
                @test all(isfinite, stderror(m_deg))
                if X_deg !== X_nz
                    @test m_deg.objective[1] ≈ base.objective[1] atol = 1e-8
                    @test fitted(m_deg) ≈ fitted(base) atol = 1e-6
                end
            end
        end

        Y_small = hcat(y, y .+ 0.2 .* randn(rng, n))
        B_deg = zeros(3, 2)
        M._qreg_batch!(B_deg, X_dup, Y_small, 0.5; threaded=false)
        @test all(isfinite, B_deg)
    end

    @testset "Adjoint and non-unit-stride views in _qreg_batch! and _qreg_ipm! (#883)" begin
        rng = Random.Xoshiro(8836)
        N_q, T_q, r_q = 40, 80, 4
        Lambda = hcat(ones(N_q), randn(rng, N_q, r_q - 1))
        F_true = randn(rng, T_q, r_q)
        X_panel = F_true * Lambda' .+ 0.4 .* randn(rng, T_q, N_q)

        # QFM-02 alternating pattern: factor step (B_out = F', Y_mat = X_panel')
        F_thr = zeros(T_q, r_q)
        F_ser = zeros(T_q, r_q)
        M._qreg_batch!(F_thr', Lambda, X_panel', 0.5; threaded=true)
        M._qreg_batch!(F_ser', Lambda, X_panel', 0.5; threaded=false)
        @test F_thr == F_ser
        @test all(isfinite, F_thr)

        ws_f = M._QRegWorkspace{Float64}(N_q, r_q)
        b_col = zeros(r_q)
        for t in 1:T_q
            M._qreg_ipm!(b_col, Lambda, X_panel[t, :], 0.5, ws_f)
            @test F_thr[t, :] ≈ b_col atol = 1e-12
        end

        # QFM-02 loading step (B_out = Lambda', X_design = F_thr, Y_mat = X_panel)
        L_thr = zeros(N_q, r_q)
        L_ser = zeros(N_q, r_q)
        M._qreg_batch!(L_thr', F_thr, X_panel, 0.25; threaded=true)
        M._qreg_batch!(L_ser', F_thr, X_panel, 0.25; threaded=false)
        @test L_thr == L_ser
        @test all(isfinite, L_thr)

        # Float32 Adjoint B_out and Y_mat
        F32_thr = zeros(Float32, T_q, r_q)
        F32_ser = zeros(Float32, T_q, r_q)
        M._qreg_batch!(F32_thr', Float32.(Lambda), Float32.(X_panel'), 0.5f0; threaded=true)
        M._qreg_batch!(F32_ser', Float32.(Lambda), Float32.(X_panel'), 0.5f0; threaded=false)
        @test F32_thr == F32_ser
        @test all(isfinite, F32_thr)

        # Non-unit-row-stride @view B_big[1:2:2k, 2:2:2M] and direct row @view in _qreg_ipm!
        M_s = 12
        B_big = fill(NaN, 2 * r_q, 2 * M_s)
        B_sub_thr = @view B_big[1:2:(2 * r_q), 2:2:(2 * M_s)]
        B_sub_ser = zeros(r_q, M_s)
        Y_sub = X_panel'[1:N_q, 1:M_s]
        M._qreg_batch!(B_sub_thr, Lambda, Y_sub, 0.75; threaded=true)
        M._qreg_batch!(B_sub_ser, Lambda, Y_sub, 0.75; threaded=false)
        @test B_sub_thr == B_sub_ser
        @test all(isnan, B_big[2:2:(2 * r_q), :])

        b_row = zeros(r_q)
        F_row = zeros(3, r_q)
        _, conv_row = M._qreg_ipm!(@view(F_row[2, :]), Lambda, X_panel[1, :], 0.5)
        M._qreg_ipm!(b_row, Lambda, X_panel[1, :], 0.5)
        @test conv_row
        @test F_row[2, :] == b_row
    end

    @testset "Float32 estimate_qreg across all SE types and (n=50, k=16) convergence (#883)" begin
        rng = Random.Xoshiro(8837)
        X32 = Float32.(hcat(ones(100), randn(rng, 100, 2)))
        y32 = Float32.(X32 * Float32[1.0, 2.0, -0.5] .+ randn(rng, 100))
        for se_type in (:iid, :sandwich, :bootstrap)
            m32 = estimate_qreg(y32, X32, 0.5f0; cov_type=se_type, n_boot=40, seed=883, solver=:ipm)
            @test m32 isa QuantileRegModel{Float32}
            @test all(m32.converged)
            @test all(isfinite, coef(m32))
            @test all(isfinite, stderror(m32))
            @test eltype(stderror(m32)) === Float32
        end
        m32_multi = estimate_qreg(y32, X32, Float32[0.25, 0.5, 0.75]; cov_type=:iid, solver=:ipm)
        @test m32_multi isa QuantileRegModel{Float32}
        @test all(m32_multi.converged)
        @test all(isfinite, stderror(m32_multi))

        # Float32 (n=50, k=16) IPM & batch convergence across seeds and quantiles
        function f32_alloc_check!(b, X_in, y_in, tau_val, ws_in)
            MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
            fill!(b, zero(Float32))
            return @allocated MacroEconometricModels._qreg_ipm!(b, X_in, y_in, tau_val, ws_in)
        end
        strict_alloc_f32 = Threads.nthreads() == 1 &&
                           Base.JLOptions().check_bounds != 1 &&
                           Base.JLOptions().code_coverage == 0
        ws50 = M._QRegWorkspace{Float32}(50, 16)
        b50 = zeros(Float32, 16)
        for seed in (15, 36, 40, 143), tau in (0.05f0, 0.5f0, 0.95f0)
            rng = Random.MersenneTwister(seed)
            X50 = Float32.(hcat(ones(50), randn(rng, 50, 15)))
            y50 = Float32.(X50 * ones(Float32, 16) .+ randn(rng, 50))
            al = f32_alloc_check!(b50, X50, y50, tau, ws50)
            _, conv50 = M._qreg_ipm!(b50, X50, y50, tau, ws50)
            @test conv50
            @test ws50.iters < 20
            if strict_alloc_f32
                @test al == 0
            elseif Threads.nthreads() == 1
                @test al < 8 * 1024 * 1024
            else
                @test al >= 0
            end
            @test all(isfinite, b50)
        end
        rng = Random.MersenneTwister(143)
        X_b = Float32.(randn(rng, 50, 16))
        Y_b = Float32.(randn(rng, 50, 8))
        B_b = zeros(Float32, 16, 8)
        M._qreg_batch!(B_b, X_b, Y_b, 0.5f0; threaded=true)
        @test all(isfinite, B_b)
    end
end

@testset "Regression discontinuity, CCT (#362/T263)" begin
    M = MacroEconometricModels

    @testset "kernels" begin
        @test M._rd_kernel(0.0, :triangular) == 1.0
        @test M._rd_kernel(0.5, :triangular) ≈ 0.5
        @test M._rd_kernel(1.0, :triangular) == 0.0
        @test M._rd_kernel(1.5, :triangular) == 0.0
        @test M._rd_kernel(-0.5, :triangular) ≈ 0.5          # symmetric
        @test M._rd_kernel(0.0, :epanechnikov) ≈ 0.75
        @test M._rd_kernel(0.5, :uniform) == 1.0
        @test M._rd_kernel(1.5, :uniform) == 0.0
    end

    @testset "conventional estimate equals a hand-rolled two-sided WLS" begin
        # With a uniform kernel, p = 1 and a fixed h the estimator is just the difference of
        # two OLS intercepts, which can be computed independently.
        rng = Random.Xoshiro(5); n = 800
        x = 2 .* rand(rng, n) .- 1
        y = (@. 1.0 + 0.8 * x + 0.7 * (x >= 0)) .+ 0.2 .* randn(rng, n)
        h = 0.5
        rd = estimate_rdd(y, x; cutoff=0.0, kernel=:uniform, p=1, h=h, b=h)
        function side_intercept(mask)
            d = x[mask]; X = hcat(ones(count(mask)), d)
            ((X'X) \ (X' * y[mask]))[1]
        end
        ml = (x .< 0) .& (abs.(x) .<= h)
        mr = (x .>= 0) .& (abs.(x) .<= h)
        @test rd.tau_conventional ≈ side_intercept(mr) - side_intercept(ml) atol = 1e-10
        @test rd.n_left == count(ml)
        @test rd.n_right == count(mr)
        @test rd.h == h
        @test rd.design === :sharp
        @test rd.first_stage === nothing
    end

    @testset "recovers a known sharp jump" begin
        for tau0 in (0.0, 0.5, 1.0)
            # A 95% CI misses the truth 5% of the time BY DESIGN, and a single
            # bias-corrected estimate has sd ~0.05 with deviations up to 0.14 at
            # this sample size — larger than any single-draw tolerance worth
            # writing. Which draw you get depends on the RNG stream, which is not
            # stable across Julia versions. So assert the two properties that are
            # actually claimed: the interval covers at close to its nominal rate,
            # and the estimator is centred on the true jump.
            nrep = 15
            n_cov = 0
            taus = Float64[]
            local rd
            for s in 1:nrep
                rng = Random.Xoshiro(1000 * s + 7); n = 3000
                x = 2 .* rand(rng, n) .- 1
                y = (@. 0.5 + 1.2 * x + 0.4 * x^2 + tau0 * (x >= 0)) .+ 0.3 .* randn(rng, n)
                rd = estimate_rdd(y, x; cutoff=0.0)
                n_cov += rd.ci_robust[1] <= tau0 <= rd.ci_robust[2]
                push!(taus, rd.tau_bias_corrected)
            end
            @test n_cov >= nrep - 3                  # nominal 95% => ~14.25/15
            @test isapprox(Statistics.mean(taus), tau0; atol=0.06)  # measured |dev| <= 0.033

            # The structural properties below hold draw by draw.
            @test 0 < rd.h < 2                       # finite and inside the support
            @test rd.b >= rd.h                       # the pilot is at least as wide
            @test rd.n_left > 10 && rd.n_right > 10
            @test rd.se_robust > 0 && rd.se_conventional > 0
            # T159: exact z/p identities — z = τ̂/se, p = 2(1−Φ(|z|)) (a p computed
            # from the wrong τ/se pair, e.g. conventional instead of robust, is in
            # [0,1] but breaks these).
            @test rd.z_robust ≈ rd.tau_bias_corrected / rd.se_robust rtol = 1e-12
            @test rd.pvalue_robust ≈ 2 * (1 - Distributions.cdf(Distributions.Normal(), abs(rd.z_robust))) atol = 1e-12
            # T159: kept — the exact z/p ≈ pins above guard the robust pair; [0,1] completes it.
            @test isfinite(rd.pvalue_robust) && 0 <= rd.pvalue_robust <= 1
        end
    end

    @testset "bias correction works where the bandwidth makes bias bite" begin
        # At the MSE-optimal bandwidth the conventional estimator is already nearly unbiased,
        # so there is nothing to correct. The CCT contribution shows up when h is large
        # enough for the bias to dominate — which is exactly when a practitioner would be
        # misled by the conventional interval.
        tau0 = 0.6; reps = 60
        for hfix in (0.6, 0.9)
            bias_c = Float64[]; bias_b = Float64[]; cov_c = 0; cov_r = 0
            for r in 1:reps
                rng = Random.Xoshiro(3000 + r); n = 2000
                x = 2 .* rand(rng, n) .- 1
                # curvature only on the LEFT, so the two intercept biases cannot cancel
                y = (@. 0.5 + 1.0 * x + 4.0 * x^2 * (x < 0) + tau0 * (x >= 0)) .+
                    0.2 .* randn(rng, n)
                rd = estimate_rdd(y, x; cutoff=0.0, h=hfix, b=hfix * 1.5)
                push!(bias_c, rd.tau_conventional - tau0)
                push!(bias_b, rd.tau_bias_corrected - tau0)
                rd.ci_conventional[1] <= tau0 <= rd.ci_conventional[2] && (cov_c += 1)
                rd.ci_robust[1] <= tau0 <= rd.ci_robust[2] && (cov_r += 1)
            end
            # the correction removes essentially all of the bias (measured: +0.144 → -0.001
            # at h = 0.6, and +0.325 → -0.000 at h = 0.9)
            @test abs(Statistics.mean(bias_b)) < abs(Statistics.mean(bias_c)) / 5
            @test abs(Statistics.mean(bias_b)) < 0.02
            # the conventional interval collapses; the robust one holds its nominal level
            @test cov_r > cov_c
            @test cov_r / reps > 0.85
        end
    end

    @testset "the robust standard error exceeds the conventional one" begin
        rng = Random.Xoshiro(7); n = 2000
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 + 1.0 * x + 1.5 * x^2 + 0.6 * (x >= 0)) .+ 0.3 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0)
        # estimating the bias costs variance — that is why the robust CI is wider
        @test rd.se_robust > rd.se_conventional
        @test (rd.ci_robust[2] - rd.ci_robust[1]) > (rd.ci_conventional[2] - rd.ci_conventional[1])
    end

    @testset "fuzzy design recovers the local Wald ratio" begin
        rng = Random.Xoshiro(31); n = 6000
        x = 2 .* rand(rng, n) .- 1
        pr = @. 0.25 + 0.5 * (x >= 0)               # treatment probability jumps by 0.5
        d = rand(rng, n) .< pr
        y = (@. 0.5 + 0.8 * x + 1.0 * d) .+ 0.3 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0, fuzzy=Float64.(d))
        @test rd.design === :fuzzy
        @test rd.first_stage !== nothing
        @test isapprox(rd.first_stage, 0.5; atol=0.12)
        @test isapprox(rd.tau_bias_corrected, 1.0; atol=0.2)
        @test rd.ci_robust[1] <= 1.0 <= rd.ci_robust[2]
        # a first stage of zero is not identified
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, fuzzy=ones(n))
    end

    @testset "kernels and polynomial orders all run and agree roughly" begin
        rng = Random.Xoshiro(77); n = 2500
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 + 1.0 * x + 0.8 * (x >= 0)) .+ 0.25 .* randn(rng, n)
        ests = Float64[]
        for kern in (:triangular, :epanechnikov, :uniform), pp in (1, 2)
            rd = estimate_rdd(y, x; cutoff=0.0, kernel=kern, p=pp)
            # T159: kept — subsumed by the 0.8-recovery pin below (scalar ≈ against
            # a finite target fails on any non-finite value); belt-and-braces pre-push guard.
            @test isfinite(rd.tau_bias_corrected)
            @test rd.kernel === kern && rd.p == pp
            push!(ests, rd.tau_bias_corrected)
        end
        @test all(isapprox.(ests, 0.8; atol=0.2))
    end

    @testset "non-zero cutoff is handled by shifting, not by luck" begin
        rng = Random.Xoshiro(19); n = 2500
        x = 2 .* rand(rng, n) .- 1
        y = (@. 1.0 + 0.5 * x + 0.7 * (x >= 0.3)) .+ 0.2 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.3)
        @test rd.cutoff == 0.3
        @test isapprox(rd.tau_bias_corrected, 0.7; atol=0.2)
        # shifting the running variable and the cutoff together is the same problem
        rd2 = estimate_rdd(y, x .- 0.3; cutoff=0.0, h=rd.h, b=rd.b)
        rd1 = estimate_rdd(y, x; cutoff=0.3, h=rd.h, b=rd.b)
        @test rd1.tau_conventional ≈ rd2.tau_conventional rtol = 1e-10
        @test rd1.tau_bias_corrected ≈ rd2.tau_bias_corrected rtol = 1e-10
    end

    @testset "display and validation" begin
        rng = Random.Xoshiro(3); n = 600
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 * x + 0.5 * (x >= 0)) .+ 0.2 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0)
        io = IOBuffer(); show(io, rd); @test occursin("RDDResult", String(take!(io)))
        report(rd)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, kernel=:bogus)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, p=0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, conf_level=0.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, conf_level=1.0)
        @test_throws ArgumentError estimate_rdd(y, x[1:10]; cutoff=0.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, fuzzy=ones(5))
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=99.0)     # nothing above
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=-99.0)    # nothing below
    end

    @testset "DIAG-03 (#980)" begin
        rng = Xoshiro(9801)
        n = 80
        d1 = randn(rng, n)
        d2 = randn(rng, n)
        X_ref = hcat(ones(n), d1, d2)
        X_col = hcat(ones(n), d1, d2, d1 .+ d2)
        y = 1.5 .+ 2.0 .* d1 .- 1.0 .* d2 .+ 0.3 .* randn(rng, n)

        m_ref = estimate_reg(y, X_ref; varnames=["const", "x1", "x2"])
        m_full = estimate_reg(y, X_col; varnames=["const", "x1", "x2", "x3"])
        @test m_full.omitted == [false, false, false, true]
        @test coef(m_full)[4] == 0.0
        @test stderror(m_full)[4] == 0.0
        @test dof_residual(m_full) == n - 3
        @test coef(m_full)[1:3] ≈ coef(m_ref) atol = 1e-12
        @test stderror(m_full)[1:3] ≈ stderror(m_ref) atol = 1e-12
        @test m_full.r2 ≈ m_ref.r2 atol = 1e-12
        @test m_full.adj_r2 ≈ m_ref.adj_r2 atol = 1e-12
        @test m_full.f_stat ≈ m_ref.f_stat atol = 1e-12
        @test m_full.f_pval ≈ m_ref.f_pval atol = 1e-12

        rep = sprint(report, m_full)
        @test occursin("x3 (omitted)", rep)
        @test occursin("—", rep)

        @test_throws SingularSystemError estimate_reg(y, X_col; collinearity=:error)

        # IV rank check (order condition passes, excluded rank fails)
        z1 = randn(rng, n)
        x_end1 = 0.8 .* z1 .+ randn(rng, n)
        x_end2 = randn(rng, n)
        X_iv1 = hcat(ones(n), d1, x_end1)
        Z_zero = hcat(ones(n), d1, zeros(n))
        @test_throws IdentificationError estimate_iv(y, X_iv1, Z_zero; endogenous=[3])

        X_iv2 = hcat(ones(n), d1, x_end1, x_end2)
        Z_dup = hcat(ones(n), d1, z1, 2.0 .* z1)
        @test_throws IdentificationError estimate_iv(y, X_iv2, Z_dup; endogenous=[3, 4])
    end

    @testset "DIAG-05 (#982) non-convergence & weak-IV warnings" begin
        rng = Xoshiro(9821)
        n = 120
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 0.5, -0.3] .+ randn(rng, n)
        p = 1.0 ./ (1.0 .+ exp.(-(0.3 .* X[:, 2] .- 0.2 .* X[:, 3])))
        y_bin = Float64.(rand(rng, n) .< p)

        # Repeated non-convergence calls 1..5 all emit @warn (no maxlog suppression)
        mq_nc = nothing
        for _ in 1:5
            mq_nc = @test_logs (:warn, r"did not converge") estimate_qreg(y, X, 0.5; max_iter=1)
            @test !mq_nc.converged[1]
            ml = @test_logs (:warn, r"did not converge") estimate_logit(y_bin, X; max_iter=1)
            @test !ml.converged
            mp = @test_logs (:warn, r"did not converge") estimate_probit(y_bin, X; max_iter=1)
            @test !mp.converged
        end

        # show / report on non-convergent QuantileRegModel emit 0 @warn and print banner
        show_str = @test_logs min_level=Test.Logging.Warn sprint(show, mq_nc)
        @test occursin("did not converge", show_str)
        rep_str = @test_logs min_level=Test.Logging.Warn sprint(report, mq_nc)
        @test occursin("WARNING", rep_str)
        @test occursin("did not converge", rep_str)

        # Weak IV (Z uncorrelated with X_endog) triggers weak-IV @warn
        x_end = randn(rng, n)
        z_uncorr = randn(rng, n)
        X_w = hcat(ones(n), x_end)
        Z_w = hcat(ones(n), z_uncorr)
        y_w = 1.0 .+ 2.0 .* x_end .+ randn(rng, n)
        m_w = @test_logs (:warn, r"weak instruments"i) estimate_iv(y_w, X_w, Z_w; endogenous=[2])
        @test m_w.first_stage_f < 10.0
    end

    @testset "RPT-02 (#972) cross-sectional display & depvar acceptance" begin
        rng = Xoshiro(97201)
        n = 160
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        X = hcat(ones(n), x1, x2)
        y = 1.0 .+ 1.5 .* x1 .- 0.8 .* x2 .+ 0.4 .* randn(rng, n)

        # 1. depvar kwarg + Root MSE + two-column header + conf_level forwarding on RegModel
        m_ols = estimate_reg(y, X; varnames=["const", "x1", "x2"], depvar="wage")
        @test m_ols.depvar == "wage"
        s_ols = sprint(show, m_ols)
        @test occursin("Dependent variable", s_ols) && occursin("wage", s_ols)
        @test occursin("Root MSE", s_ols)
        @test occursin("Number of obs", s_ols)
        @test occursin("90% CI Low", s_ols)
        s_ols_95 = sprint(io -> show(io, m_ols; conf_level=0.95))
        @test occursin("95% CI Low", s_ols_95) && occursin("95% CI High", s_ols_95)

        # CrossSectionData wrappers propagate depvar name
        df_cs = DataFrames.DataFrame(lwage=y, educ=x1, exper=x2)
        d_cs = CrossSectionData(df_cs)
        @test estimate_reg(d_cs, :lwage, [:educ, :exper]).depvar == "lwage"
        @test estimate_robust(d_cs, :lwage, [:educ, :exper]).depvar == "lwage"
        z1 = randn(rng, n); z2 = randn(rng, n)
        x_end = 0.7 .* z1 .+ 0.4 .* z2 .+ 0.3 .* randn(rng, n)
        df_iv = DataFrames.DataFrame(lwage=1.0 .+ 1.2 .* x_end .+ 0.3 .* randn(rng, n),
                                     x_end=x_end, educ=x1, z1=z1, z2=z2)
        d_iv = CrossSectionData(df_iv)
        m_iv_cs = estimate_iv(d_iv, :lwage, [:educ], [:x_end], [:z1, :z2])
        @test m_iv_cs.depvar == "lwage"
        s_iv = sprint(show, m_iv_cs)
        @test occursin("lwage", s_iv)
        @test occursin("First-stage F", s_iv)
        @test occursin("Sargan/Hansen J p", s_iv)
        @test occursin("Cragg-Donald F", s_iv)
        @test occursin("Kleibergen-Paap F", s_iv)

        # 2. Robust & Penalized depvar + Root MSE
        m_rob = estimate_robust(y, X; varnames=["const", "x1", "x2"], depvar="earn")
        @test m_rob.depvar == "earn"
        s_rob = sprint(show, m_rob)
        @test occursin("earn", s_rob) && occursin("Root MSE", s_rob)
        @test occursin("95% CI Low", sprint(io -> show(io, m_rob; conf_level=0.95)))

        m_pen = estimate_lasso(y, X[:, 2:3]; lambda=0.05, varnames=["x1", "x2"], depvar="earn")
        @test m_pen.depvar == "earn"
        s_pen = sprint(show, m_pen)
        @test occursin("earn", s_pen) && occursin("Root MSE", s_pen)

        # 3. Logit / Probit LR chi2, Wald chi2 under HC1, non-convergence banner (0 @warn)
        p_b = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.1 .* x1 .- 0.7 .* x2)))
        yb = Float64.(rand(rng, n) .< p_b)
        m_log = estimate_logit(yb, X; varnames=["const", "x1", "x2"], depvar="inlf")
        @test m_log.depvar == "inlf"
        s_log = sprint(show, m_log)
        @test occursin("inlf", s_log) && occursin("LR χ²(2)", s_log) && occursin("Prob > χ²", s_log)
        @test occursin("Null log-likelihood", s_log) && occursin("Pseudo R² (McFadden)", s_log)
        @test occursin("95% CI Low", sprint(io -> show(io, m_log; conf_level=0.95)))

        m_log_hc = estimate_logit(yb, X; cov_type=:hc1, depvar="inlf")
        @test occursin("Wald χ²(2)", sprint(show, m_log_hc))

        m_log_nc = @test_logs (:warn, r"did not converge") estimate_logit(yb, X; max_iter=1, depvar="inlf")
        s_nc = @test_logs min_level=Test.Logging.Warn sprint(show, m_log_nc)
        @test occursin("Warning: Convergence not achieved", s_nc)
        @test occursin("Converged", s_nc) && occursin("No", s_nc)

        m_prob = estimate_probit(yb, X; varnames=["const", "x1", "x2"], depvar="inlf")
        @test m_prob.depvar == "inlf"
        @test occursin("LR χ²(2)", sprint(show, m_prob))
        @test occursin("95% CI Low", sprint(io -> show(io, m_prob; conf_level=0.95)))

        # 4. OddsRatio intact headers, z, P>|z|, stars, and IRR preservation
        orr = odds_ratio(m_log)
        s_or = sprint(show, orr)
        @test occursin("Odds Ratio", s_or)
        @test occursin("Std.Err.", s_or)
        @test occursin("P>|z|", s_or)
        @test occursin("90% CI Low", s_or) && occursin("90% CI High", s_or)
        @test !occursin("[90%", s_or) && !occursin("CI]", s_or)
        @test occursin("Significance:", s_or)
        @test occursin("95% CI Low", sprint(io -> show(io, orr; conf_level=0.95)))

        # 5. Count (Poisson / NegBin2) + IRR
        mu_c = exp.(0.3 .+ 0.5 .* x1 .- 0.3 .* x2)
        yc = Float64[rand(rng, Poisson(mu_c[i])) for i in 1:n]
        m_pois = estimate_poisson(yc, X; varnames=["const", "x1", "x2"], depvar="patents")
        @test m_pois.depvar == "patents"
        s_pois = sprint(show, m_pois)
        @test occursin("patents", s_pois) && occursin("Wald χ²(2)", s_pois)
        @test occursin("95% CI Low", sprint(io -> show(io, m_pois; conf_level=0.95)))
        m_pois_mle = estimate_poisson(yc, X; cov_type=:mle, depvar="patents")
        @test occursin("LR χ²(2)", sprint(show, m_pois_mle))

        irr = incidence_rate_ratio(m_pois)
        s_irr = sprint(show, irr)
        @test occursin("IRR", s_irr) && occursin("90% CI Low", s_irr) && occursin("P>|z|", s_irr)
        @test !occursin("Odds Ratio", s_irr)

        m_nb = estimate_negbin(yc, X; varnames=["const", "x1", "x2"], depvar="patents")
        @test m_nb.depvar == "patents"
        s_nb = sprint(show, m_nb)
        @test occursin("patents", s_nb) && occursin("LR χ²(2)", s_nb)
        @test occursin("95% CI Low", sprint(io -> show(io, m_nb; conf_level=0.95)))

        # 6. Tobit & Truncated Regression
        ystar = 0.5 .+ 0.8 .* x1 .- 0.5 .* x2 .+ 0.5 .* randn(rng, n)
        yt = max.(ystar, 0.0)
        m_tob = estimate_tobit(yt, X; lower=0.0, varnames=["const", "x1", "x2"], depvar="hours")
        @test m_tob.depvar == "hours"
        s_tob = sprint(show, m_tob)
        @test occursin("hours", s_tob) && occursin("Wald χ²(2)", s_tob)
        @test occursin("95% CI Low", sprint(io -> show(io, m_tob; conf_level=0.95)))

        keep_tr = ystar .> 0.0
        m_tr = estimate_truncreg(ystar[keep_tr], X[keep_tr, :]; lower=0.0,
                                 varnames=["const", "x1", "x2"], depvar="hours")
        @test m_tr.depvar == "hours"
        s_tr = sprint(show, m_tr)
        @test occursin("hours", s_tr) && occursin("Wald χ²(2)", s_tr)
        @test occursin("95% CI Low", sprint(io -> show(io, m_tr; conf_level=0.95)))

        # 7. Heckman
        z_h = randn(rng, n)
        d_h = Float64.((0.3 .+ 0.9 .* z_h .+ 0.3 .* x1 .+ randn(rng, n)) .> 0.0)
        y_h = ifelse.(d_h .== 1.0, 1.0 .+ 0.8 .* x1 .+ 0.5 .* randn(rng, n), NaN)
        X_h = hcat(ones(n), x1)
        Z_h = hcat(ones(n), z_h, x1)
        m_hk = estimate_heckman(y_h, X_h, d_h, Z_h; outcome_names=["const", "x1"],
                                select_names=["const", "z", "x1"], depvar="lwage")
        @test m_hk.depvar == "lwage"
        s_hk = sprint(show, m_hk)
        @test occursin("lwage", s_hk) && occursin("Wald χ²(1)", s_hk)
        @test occursin("95% CI Low", sprint(io -> show(io, m_hk; conf_level=0.95)))

        # 8. Ordered Logit & Probit + report(io, m; conf_level=...)
        X_ord = hcat(x1, x2)
        xb_ord = X_ord * [1.0, -0.7]
        u_ord = rand(rng, n)
        y_ord = [u_ord[i] < 1 / (1 + exp(-(0.0 - xb_ord[i]))) ? 1 :
                 u_ord[i] < 1 / (1 + exp(-(1.2 - xb_ord[i]))) ? 2 : 3 for i in 1:n]
        m_ol = estimate_ologit(y_ord, X_ord; varnames=["x1", "x2"], depvar="rating")
        @test m_ol.depvar == "rating"
        s_ol = sprint(show, m_ol)
        @test occursin("rating", s_ol) && occursin("LR χ²(2)", s_ol)
        @test occursin("95% CI Low", sprint(io -> report(io, m_ol; conf_level=0.95)))

        m_op = estimate_oprobit(y_ord, X_ord; varnames=["x1", "x2"], cov_type=:hc1, depvar="rating")
        @test m_op.depvar == "rating"
        s_op = sprint(show, m_op)
        @test occursin("rating", s_op) && occursin("Wald χ²(2)", s_op)
        @test occursin("95% CI Low", sprint(io -> report(io, m_op; conf_level=0.95)))

        # 9. Multinomial Logit + MultinomialMarginalEffects
        V_ml = X * [0.2 -0.3; 1.0 -0.6; -0.6 0.8]
        y_ml = Vector{Int}(undef, n)
        for i in 1:n
            sc = [0.0, V_ml[i, 1], V_ml[i, 2]]
            sc .-= maximum(sc)
            pr = exp.(sc); pr ./= sum(pr)
            u_i = rand(rng); acc = 0.0; y_ml[i] = 3
            for j in 1:3
                acc += pr[j]
                if u_i < acc
                    y_ml[i] = j; break
                end
            end
        end
        m_ml = estimate_mlogit(y_ml, X; varnames=["const", "x1", "x2"], depvar="choice")
        @test m_ml.depvar == "choice"
        s_ml = sprint(show, m_ml)
        @test occursin("choice", s_ml) && occursin("LR χ²(4)", s_ml)
        @test occursin("95% CI Low", sprint(io -> report(io, m_ml; conf_level=0.95)))

        mme = marginal_effects(m_ml)
        @test mme.conf_level == DEFAULT_CI_MICRO
        s_mme = sprint(show, mme)
        @test occursin("dy/dx", s_mme)
        @test occursin("Std.Err.", s_mme)
        @test occursin("P>|z|", s_mme)
        @test occursin("90% CI Low", s_mme) && occursin("90% CI High", s_mme)
        @test occursin("Significance:", s_mme)
        mme95 = marginal_effects(m_ml; conf_level=0.95)
        @test mme95.conf_level == 0.95
        @test occursin("95% CI Low", sprint(show, mme95))

        # 10. QuantileRegModel header cleanup & conf_level forwarding across backends
        mq = estimate_qreg(y, X, [0.25, 0.75]; varnames=["const", "x1", "x2"])
        s_q95 = sprint(io -> report(io, mq; conf_level=0.95))
        @test occursin("95% CI Low", s_q95) && occursin("Converged", s_q95)
        for be in (:text, :latex, :html)
            with_display_backend(be) do
                @test !isempty(strip(sprint(show, m_ols)))
                @test !isempty(strip(sprint(show, m_log)))
                @test !isempty(strip(sprint(show, orr)))
                @test !isempty(strip(sprint(show, mme)))
                @test !isempty(strip(sprint(io -> report(io, mq))))
            end
        end
    end
end
