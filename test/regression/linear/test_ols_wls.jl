# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using MacroEconometricModels: dof_residual
using LinearAlgebra, Statistics, Random, Distributions, DataFrames

@testset "OLS / WLS Regression" begin

    # =========================================================================
    # RegModel Type Construction and StatsAPI
    # =========================================================================

    @testset "RegModel type construction and StatsAPI" begin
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

    # =========================================================================
    # Covariance Estimators
    # =========================================================================

    @testset "Covariance estimators" begin

        @testset "HC0-HC3 ordering on heteroskedastic data" begin
            rng = Xoshiro(123)
            n = 200
            k = 3
            X = hcat(ones(n), randn(rng, n, k - 1))
            beta_true = [1.0, 2.0, -0.5]
            sigma_i = 0.5 .+ abs.(X[:, 2])
            y = X * beta_true + sigma_i .* randn(rng, n)
            resid = y .- X * (X \ y)

            XtXinv = inv(X' * X)

            V_ols = MacroEconometricModels._reg_vcov(X, resid, :ols, XtXinv)
            V_hc0 = MacroEconometricModels._reg_vcov(X, resid, :hc0, XtXinv)
            V_hc1 = MacroEconometricModels._reg_vcov(X, resid, :hc1, XtXinv)
            V_hc2 = MacroEconometricModels._reg_vcov(X, resid, :hc2, XtXinv)
            V_hc3 = MacroEconometricModels._reg_vcov(X, resid, :hc3, XtXinv)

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
            G = 20
            X = hcat(ones(n), randn(rng, n, 2))
            clusters = repeat(1:G, inner=10)
            beta_true = [1.0, 0.5, -0.3]

            y = zeros(n)
            for g in 1:G
                idx = findall(==(g), clusters)
                group_shock = randn(rng)
                y[idx] = X[idx, :] * beta_true .+ group_shock .+ 0.3 .* randn(rng, length(idx))
            end
            resid = y .- X * (X \ y)
            XtXinv = inv(X' * X)

            V_cl = MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv; clusters=clusters)
            @test all(diag(V_cl) .> 0)

            V_hc1 = MacroEconometricModels._reg_vcov(X, resid, :hc1, XtXinv)
            @test any(diag(V_cl) .> diag(V_hc1))
        end

        @testset "Covariance error handling" begin
            X = ones(10, 2)
            resid = randn(Random.Xoshiro(1413), 10)
            XtXinv = Matrix{Float64}(I, 2, 2)

            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :invalid, XtXinv)
            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv)
            @test_throws ArgumentError MacroEconometricModels._reg_vcov(X, resid, :cluster, XtXinv; clusters=[1, 2, 3])
        end
    end

    # =========================================================================
    # OLS / WLS Estimation
    # =========================================================================

    @testset "OLS estimation — coefficient recovery" begin
        rng = Xoshiro(789)
        n = 500
        beta_true = [1.0, 2.0, -0.5]
        k = length(beta_true)
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * beta_true + 0.3 * randn(rng, n)

        m = estimate_reg(y, X)

        @test all(abs.(coef(m) .- beta_true) .< 0.1)
        @test r2(m) > 0.9
        @test abs(mean(residuals(m))) < 0.1
        @test predict(m) ≈ X * coef(m)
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

        @test coef(m_ols) ≈ coef(m_hc3) atol=1e-10
        @test stderror(m_ols) != stderror(m_hc3)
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
        @test isfinite(ll_ols) && ll_ols < 0
        @test aic(m) ≈ -2 * ll_ols + 2 * (dof(m) + 1) atol = 1e-8
        @test bic(m) ≈ -2 * ll_ols + log(n) * (dof(m) + 1) atol = 1e-8
    end

    @testset "OLS — varnames auto-generated and custom" begin
        rng = Xoshiro(404)
        n = 50
        X = hcat(ones(n), randn(rng, n, 2))
        y = randn(rng, n)

        m1 = estimate_reg(y, X)
        @test m1.varnames == ["x1", "x2", "x3"]

        m2 = estimate_reg(y, X; varnames=["const", "income", "age"])
        @test m2.varnames == ["const", "income", "age"]
    end

    @testset "WLS estimation" begin
        rng = Xoshiro(505)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [1.0, 2.0, -1.0]

        sigma_i = 0.3 .+ 2.0 .* X[:, 2].^2
        y = X * beta_true + sqrt.(sigma_i) .* randn(rng, n)

        w = 1.0 ./ sigma_i
        m = estimate_reg(y, X; weights=w)

        @test m.method == :wls
        @test m.weights !== nothing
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
            mt = estimate_reg(sw .* y, sw .* X; cov_type=ct)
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
        XtWX = Xc' * Diagonal(wc) * Xc
        betac = XtWX \ (Xc' * Diagonal(wc) * yc)
        ec = yc .- Xc * betac
        sig2 = dot(ec, wc .* ec) / 1
        Vref = sig2 * inv(XtWX)
        @test isapprox(vcov(estimate_reg(yc, Xc; weights=wc, cov_type=:ols)), Vref; atol=1e-10)
    end

    @testset "Intercept-only model" begin
        rng = Xoshiro(606)
        n = 100
        X = ones(n, 1)
        y = 5.0 .+ randn(rng, n)

        m = estimate_reg(y, X; varnames=["const"])

        @test abs(coef(m)[1] - mean(y)) < 1e-10
        @test abs(r2(m)) < 1e-10
        @test m.f_stat == 0.0
        @test m.f_pval == 1.0
    end

    @testset "Input validation and Float fallback" begin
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

        @test_throws ArgumentError estimate_reg(randn(Random.Xoshiro(1415), 50),
                                                randn(Random.Xoshiro(1416), 60, 2))
        @test_throws ArgumentError estimate_reg(randn(Random.Xoshiro(1417), 3),
                                                randn(Random.Xoshiro(1418), 3, 4))

        # Integer input auto-converts to Float64
        rng = Xoshiro(707)
        Xi = hcat(ones(Int, n), rand(rng, 0:10, n))
        yi = rand(rng, 0:20, n)
        mi = estimate_reg(yi, Xi)
        @test length(coef(mi)) == 2
        @test nobs(mi) == n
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

    @testset "confint at different levels" begin
        rng = Xoshiro(1010)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 2.0] + 0.5 * randn(rng, n)

        m = estimate_reg(y, X)

        ci90 = confint(m; level=0.90)
        ci95 = confint(m; level=0.95)
        ci99 = confint(m; level=0.99)

        for j in 1:2
            width90 = ci90[j, 2] - ci90[j, 1]
            width95 = ci95[j, 2] - ci95[j, 1]
            width99 = ci99[j, 2] - ci99[j, 1]
            @test width99 > width95 > width90
        end
    end

    # =========================================================================
    # Diagnostics: VIF
    # =========================================================================

    @testset "VIF diagnostics" begin
        @testset "VIF — low collinearity" begin
            rng = Xoshiro(9001)
            n = 500
            X = hcat(ones(n), randn(rng, n, 3))
            y = X * [1.0, 2.0, -0.5, 0.3] + 0.5 * randn(rng, n)

            m = estimate_reg(y, X; varnames=["const", "x1", "x2", "x3"])
            v = vif(m)
            @test length(v) == 3
            @test all(v .> 0.9)
            @test all(v .< 5.0)
        end

        @testset "VIF — high collinearity" begin
            rng = Xoshiro(9002)
            n = 500
            x1 = randn(rng, n)
            x2 = x1 .+ 0.01 .* randn(rng, n)
            X = hcat(ones(n), x1, x2)
            y = X * [1.0, 1.0, 1.0] + randn(rng, n)

            m = estimate_reg(y, X; varnames=["const", "x1", "x2"])
            v = vif(m)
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
            @test length(v) == 1
            @test v[1] ≈ 1.0 atol=0.1
        end
    end

    # =========================================================================
    # Predict Dispatch for RegModel
    # =========================================================================

    @testset "RegModel predict" begin
        rng = Xoshiro(10001)
        n = 200
        beta_true = [1.0, 2.0, -0.5]
        k = length(beta_true)
        X = hcat(ones(n), randn(rng, n, k - 1))
        y = X * beta_true + 0.3 * randn(rng, n)

        m = estimate_reg(y, X)

        y_hat_train = predict(m, X)
        @test y_hat_train ≈ predict(m) atol=1e-10

        n_new = 50
        X_new = hcat(ones(n_new), randn(rng, n_new, k - 1))
        y_hat = predict(m, X_new)

        @test length(y_hat) == n_new
        @test all(isfinite.(y_hat))
        @test y_hat ≈ X_new * coef(m) atol=1e-10

        # Dimension mismatch
        @test_throws ArgumentError predict(m, randn(rng, 10, 5))
    end

    # =========================================================================
    # Report, Refs, and CrossSectionData Dispatch
    # =========================================================================

    @testset "RegModel report and refs" begin
        rng = Xoshiro(11001)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * [1.0, 2.0, -1.0] + randn(rng, n)

        m = estimate_reg(y, X; varnames=["(Intercept)", "x1", "x2"])
        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("OLS Regression", output)
        @test occursin("(Intercept)", output)

        r = sprint(io2 -> refs(io2, m))
        @test r isa String
        @test occursin("White", r) || occursin("Wooldridge", r)
    end

    @testset "CrossSectionData OLS dispatch" begin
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
        @test length(coef(m)) == 3
        @test m.varnames == ["(Intercept)", "x1", "x2"]

        X = hcat(ones(n), Matrix(df[:, [:x1, :x2]]))
        m2 = estimate_reg(Vector{Float64}(df.y), X; varnames=["(Intercept)", "x1", "x2"])
        @test coef(m) ≈ coef(m2) atol=1e-10

        # Variable not found
        @test_throws ArgumentError estimate_reg(d, :nonexistent, [:x1])
        @test_throws ArgumentError estimate_reg(d, :y, [:nonexistent])
    end

    # =========================================================================
    # DIAG-03 (#980) Linear Collinearity & RPT-02 (#972) Linear Display
    # =========================================================================

    @testset "DIAG-03 (#980) linear collinearity" begin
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
    end

    @testset "RPT-02 (#972) linear display & depvar acceptance" begin
        rng = Xoshiro(97201)
        n = 160
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        X = hcat(ones(n), x1, x2)
        y = 1.0 .+ 1.5 .* x1 .- 0.8 .* x2 .+ 0.4 .* randn(rng, n)

        # depvar kwarg + Root MSE + two-column header + conf_level forwarding on RegModel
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

        # Robust & Penalized depvar + Root MSE
        m_rob = estimate_robust(y, X; varnames=["const", "x1", "x2"], depvar="earn")
        @test m_rob.depvar == "earn"
        s_rob = sprint(show, m_rob)
        @test occursin("earn", s_rob) && occursin("Root MSE", s_rob)
        @test occursin("95% CI Low", sprint(io -> show(io, m_rob; conf_level=0.95)))

        m_pen = estimate_lasso(y, X[:, 2:3]; lambda=0.05, varnames=["x1", "x2"], depvar="earn")
        @test m_pen.depvar == "earn"
        s_pen = sprint(show, m_pen)
        @test occursin("earn", s_pen) && occursin("Root MSE", s_pen)

        for be in (:text, :latex, :html)
            with_display_backend(be) do
                @test !isempty(strip(sprint(show, m_ols)))
            end
        end
    end

    # =========================================================================
    # Wave 7A regressions: RL-C5 (WLS fit stats & scale invariance), RL-H12 (QR),
    # RL-M1 (intercept-position / no-intercept F-test).
    # =========================================================================

    @testset "RL-C5: WLS scale invariance of f_stat, r2, adj_r2, loglik, AIC, BIC" begin
        rng = Xoshiro(11039)
        n = 200
        X = hcat(ones(n), randn(rng, n, 2))
        sigma_i = 0.25 .+ 2.0 .* (X[:, 2] .^ 2)
        y = X * [1.0, 2.0, -1.0] .+ sqrt.(sigma_i) .* randn(rng, n)
        w = 1.0 ./ sigma_i

        m1 = estimate_reg(y, X; weights=w, cov_type=:ols)
        m100 = estimate_reg(y, X; weights=100.0 .* w, cov_type=:ols)
        m001 = estimate_reg(y, X; weights=0.01 .* w, cov_type=:ols)

        for ms in (m100, m001)
            @test coef(m1) ≈ coef(ms) atol=1e-10
            @test vcov(m1) ≈ vcov(ms) rtol=1e-10
            @test m1.f_stat ≈ ms.f_stat rtol=1e-10
            @test m1.f_pval ≈ ms.f_pval atol=1e-10
            @test m1.r2 ≈ ms.r2 atol=1e-10
            @test m1.adj_r2 ≈ ms.adj_r2 atol=1e-10
            @test m1.loglik ≈ ms.loglik atol=1e-10
            @test m1.aic ≈ ms.aic atol=1e-10
            @test m1.bic ≈ ms.bic atol=1e-10
        end
        @test 0.0 <= m1.r2 <= 1.0

        # Constant weights w ≡ 100 must reproduce OLS identically on ALL fit statistics
        m_ols = estimate_reg(y, X; cov_type=:ols)
        m_cw = estimate_reg(y, X; weights=fill(100.0, n), cov_type=:ols)
        @test m_cw.f_stat ≈ m_ols.f_stat rtol=1e-10
        @test m_cw.r2 ≈ m_ols.r2 atol=1e-10
        @test m_cw.adj_r2 ≈ m_ols.adj_r2 atol=1e-10
        @test m_cw.loglik ≈ m_ols.loglik atol=1e-10
        @test m_cw.aic ≈ m_ols.aic atol=1e-10
        @test m_cw.bic ≈ m_ols.bic atol=1e-10
    end

    @testset "RL-H12 & RL-M1: QR accuracy on ill-conditioned design & F-test intercept detection" begin
        # Ill-conditioned near-collinear design (κ(X) ≈ 1e7 -> κ(X'X) ≈ 1e14!)
        rng = Xoshiro(11040)
        n = 150
        x1 = randn(rng, n)
        x2 = x1 .+ 1e-7 .* randn(rng, n)
        X_ill = hcat(ones(n), x1, x2)
        b_true = [1.0, 2.0, -1.0]
        y_ill = X_ill * b_true .+ 1e-9 .* randn(rng, n)
        m_ill = estimate_reg(y_ill, X_ill; cov_type=:ols)
        @test coef(m_ill) ≈ b_true atol=1e-2

        # RL-M1: F-test invariant to intercept column position; no-intercept tests all slopes
        x_a = randn(rng, n); x_b = randn(rng, n)
        y_p = 3.0 .+ 2.0 .* x_a .- 1.0 .* x_b .+ 0.5 .* randn(rng, n)
        m_first = estimate_reg(y_p, hcat(ones(n), x_a, x_b); cov_type=:ols)
        m_last  = estimate_reg(y_p, hcat(x_a, x_b, ones(n)); cov_type=:ols)
        @test m_first.f_stat ≈ m_last.f_stat rtol=1e-10
        @test m_first.f_pval ≈ m_last.f_pval atol=1e-10

        y_noint = 2.0 .* x_a .+ 0.5 .* randn(rng, n)
        m_noint = estimate_reg(y_noint, reshape(x_a, n, 1); cov_type=:ols)
        @test m_noint.f_stat > 50.0
        @test m_noint.f_pval < 1e-10
    end

    @testset "EMP-110 & EMP-119: leverage-1 singleton HC2/HC3 & cluster F df display" begin
        rng = Xoshiro(901)
        n = 60
        X = hcat(ones(n), randn(rng, n), vcat(1.0, zeros(n - 1)))
        y_big = X * [1e8, 2.0, 5.0] .+ randn(rng, n)
        m_hc1 = estimate_reg(y_big, X; cov_type=:hc1)
        m_hc2 = estimate_reg(y_big, X; cov_type=:hc2)
        m_hc3 = estimate_reg(y_big, X; cov_type=:hc3)
        @test all(isfinite, stderror(m_hc2))
        @test all(isfinite, stderror(m_hc3))
        @test stderror(m_hc2)[3] < 5.0 * stderror(m_hc1)[3]
        @test stderror(m_hc3)[3] < 5.0 * stderror(m_hc1)[3]

        # Exact mathematical invariance: singleton dummy SE is identical at y_scale = 1 and 1e8
        y_small = X * [1.0, 2.0, 5.0] .+ (y_big .- X * [1e8, 2.0, 5.0])
        m_s3 = estimate_reg(y_small, X; cov_type=:hc3)
        @test stderror(m_hc3)[3] ≈ stderror(m_s3)[3] rtol=1e-6

        # EMP-119: show(::RegModel) prints F(df_m, G - 1) matching cluster m.f_pval
        rng = Xoshiro(902)
        n_c = 200
        G_c = 8
        cl = repeat(1:G_c, inner=div(n_c, G_c))
        Xc = hcat(ones(n_c), randn(rng, n_c, 3))
        yc = Xc * [1.0, 0.8, -0.5, 0.4] .+ repeat(randn(rng, G_c), inner=div(n_c, G_c)) .+ randn(rng, n_c)
        m_cl = estimate_reg(yc, Xc; cov_type=:cluster, clusters=cl)
        s_cl = sprint(show, m_cl)
        @test occursin("F(3, $(G_c - 1))", s_cl)
        @test !occursin("F(3, $(n_c - 4))", s_cl)
        @test m_cl.f_pval ≈ ccdf(FDist(3, G_c - 1), m_cl.f_stat) rtol=1e-10

        # Strong-signal cluster fit (m.f_pval << 1e-12) also recovers exact G - 1 denominator df
        yc_hi = Xc * [1.0, 20.0, -15.0, 12.0] .+ 0.2 .* randn(rng, n_c)
        m_cl_hi = estimate_reg(yc_hi, Xc; cov_type=:cluster, clusters=cl)
        @test m_cl_hi.f_pval < 1e-12
        @test occursin("F(3, $(G_c - 1))", sprint(show, m_cl_hi))
    end

end
