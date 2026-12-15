# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using MacroEconometricModels: dof_residual
using LinearAlgebra, Statistics, Random, Distributions

@testset "Ordered Logit/Probit Regression" begin

    # =========================================================================
    # Helper: generate ordered data
    # =========================================================================

    function _link_cdf(link::Symbol, x::Float64)
        if link == :logit
            return 1.0 / (1.0 + exp(-x))
        else
            return cdf(Normal(), x)
        end
    end

    function generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)
        K = length(beta_true)
        X = randn(rng, n, K)
        xb = X * beta_true
        J = length(cutpoints_true) + 1

        y = Vector{Int}(undef, n)
        u = rand(rng, n)
        for i in 1:n
            assigned = false
            for j in 1:(J-1)
                p_j = _link_cdf(link, cutpoints_true[j] - xb[i])
                if u[i] < p_j
                    y[i] = j
                    assigned = true
                    break
                end
            end
            if !assigned
                y[i] = J
            end
        end
        (y, X)
    end

    # =========================================================================
    # Ordered Logit: 3-category coefficient recovery
    # =========================================================================

    @testset "Ordered Logit 3-category recovery" begin
        rng = Xoshiro(2024)
        n = 5000
        beta_true = [1.0, -0.5]
        cutpoints_true = [0.0, 1.5]

        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2"])

        @test m isa OrderedLogitModel{Float64}
        @test m.converged
        @test length(coef(m)) == 4
        @test length(coef(m; include_thresholds=false)) == 2
        @test length(thresholds(m)) == 2
        @test thresholds(m) == m.cutpoints

        # Coefficient recovery (within ~0.15 of true values for n=5000)
        @test abs(coef(m)[1] - beta_true[1]) < 0.15
        @test abs(coef(m)[2] - beta_true[2]) < 0.15
        @test abs(m.cutpoints[1] - cutpoints_true[1]) < 0.15
        @test abs(m.cutpoints[2] - cutpoints_true[2]) < 0.15

        # Cutpoints are ordered
        @test m.cutpoints[1] < m.cutpoints[2]

        # Categories
        @test length(m.categories) == 3
    end

    # =========================================================================
    # Ordered Logit: 5-category coefficient recovery
    # =========================================================================

    @testset "Ordered Logit 5-category recovery" begin
        rng = Xoshiro(9999)
        n = 8000
        beta_true = [0.8, -0.6, 0.4]
        cutpoints_true = [-1.5, -0.3, 0.8, 2.0]

        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2", "x3"])

        @test m isa OrderedLogitModel{Float64}
        @test m.converged
        @test length(coef(m)) == 7
        @test length(coef(m; include_thresholds=false)) == 3
        @test length(m.cutpoints) == 4

        # Coefficient recovery
        for k in 1:3
            @test abs(coef(m)[k] - beta_true[k]) < 0.15
        end

        # Cutpoints ordered
        for j in 2:4
            @test m.cutpoints[j] > m.cutpoints[j-1]
        end

        # 5 categories
        @test length(m.categories) == 5
    end

    # =========================================================================
    # Ordered Probit: 3-category coefficient recovery
    # =========================================================================

    @testset "Ordered Probit 3-category recovery" begin
        rng = Xoshiro(5678)
        n = 5000
        beta_true = [0.8, -0.5]
        cutpoints_true = [0.0, 1.0]

        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:probit)

        m = estimate_oprobit(y, X; varnames=["x1", "x2"])

        @test m isa OrderedProbitModel{Float64}
        @test m.converged
        @test length(coef(m)) == 4
        @test length(coef(m; include_thresholds=false)) == 2
        @test length(m.cutpoints) == 2

        # Coefficient recovery
        @test abs(coef(m)[1] - beta_true[1]) < 0.15
        @test abs(coef(m)[2] - beta_true[2]) < 0.15
        @test abs(m.cutpoints[1] - cutpoints_true[1]) < 0.15
        @test abs(m.cutpoints[2] - cutpoints_true[2]) < 0.15

        # Cutpoints ordered
        @test m.cutpoints[1] < m.cutpoints[2]
    end

    # =========================================================================
    # StatsAPI interface compliance
    # =========================================================================

    @testset "StatsAPI interface" begin
        rng = Xoshiro(1111)
        n = 1000
        beta_true = [1.0, -0.5]
        cutpoints_true = [0.0, 1.5]
        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2"])

        # coef returns full [beta; cutpoints] matching vcov/stderror/confint/dof (INFRA-04)
        @test length(coef(m)) == 4
        @test length(coef(m; include_thresholds=false)) == 2
        @test coef(m) == vcat(m.beta, m.cutpoints)
        @test length(coef(m) ./ stderror(m)) == 4
        @test coefnames(m) == ["x1", "x2", "cut1", "cut2"]

        # vcov is (K+J-1) x (K+J-1) = 4x4
        @test size(vcov(m)) == (4, 4)
        @test issymmetric(vcov(m)) || norm(vcov(m) - vcov(m)') < 1e-10

        # nobs
        @test nobs(m) == n

        # dof = K + J - 1
        @test dof(m) == 4

        # dof_residual
        @test dof_residual(m) == n - 4

        # loglikelihood
        @test loglikelihood(m) < 0
        @test loglikelihood(m) == m.loglik

        # aic, bic
        @test aic(m) == m.aic
        @test bic(m) == m.bic
        @test aic(m) > 0
        @test bic(m) > 0

        # islinear
        @test islinear(m) == false

        # stderror: length K+J-1
        se = stderror(m)
        @test length(se) == 4
        @test all(se .> 0)

        # confint: (K+J-1) x 2
        ci = confint(m)
        @test size(ci) == (4, 2)
        @test all(ci[:, 1] .< ci[:, 2])

        # predict: n x J matrix
        probs = predict(m)
        @test size(probs) == (n, 3)
        @test all(probs .>= 0)
        @test all(abs.(sum(probs, dims=2) .- 1.0) .< 1e-10)

        # Same tests for ordered probit
        mp = estimate_oprobit(y, X; varnames=["x1", "x2"])
        @test mp isa OrderedProbitModel{Float64}
        @test length(coef(mp)) == 4
        @test length(coef(mp; include_thresholds=false)) == 2
        @test size(vcov(mp)) == (4, 4)
        @test islinear(mp) == false
    end

    # =========================================================================
    # Out-of-sample prediction
    # =========================================================================

    @testset "Out-of-sample prediction" begin
        rng = Xoshiro(3333)
        n = 1000
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        m = estimate_ologit(y, X)

        # New data prediction
        rng = Xoshiro(4444)
        X_new = randn(rng, 50, 2)
        probs_new = predict(m, X_new)
        @test size(probs_new) == (50, 3)
        @test all(probs_new .>= 0)
        @test all(abs.(sum(probs_new, dims=2) .- 1.0) .< 1e-10)

        # Error on wrong dimensions
        @test_throws ArgumentError predict(m, randn(Random.Xoshiro(4445), 10, 5))
    end

    # =========================================================================
    # Robust SEs (cov_type=:hc1 differs from :ols)
    # =========================================================================

    @testset "Robust standard errors" begin
        rng = Xoshiro(7777)
        n = 2000
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        m_ols = estimate_ologit(y, X; cov_type=:ols)
        m_hc1 = estimate_ologit(y, X; cov_type=:hc1)

        # Coefficients should be the same
        @test coef(m_ols) == coef(m_hc1)
        @test m_ols.cutpoints == m_hc1.cutpoints

        # Standard errors should differ
        se_ols = stderror(m_ols)
        se_hc1 = stderror(m_hc1)
        @test se_ols != se_hc1

        # Both should be positive
        @test all(se_ols .> 0)
        @test all(se_hc1 .> 0)

        # Same for probit
        mp_ols = estimate_oprobit(y, X; cov_type=:ols)
        mp_hc1 = estimate_oprobit(y, X; cov_type=:hc1)
        @test stderror(mp_ols) != stderror(mp_hc1)
    end

    @testset "Observed-information Hessian matches numeric (T071)" begin
        # The analytic Hessian must equal the numeric derivative of the (correct) analytic
        # score — at the optimum AND away from it (where -H ≠ OPG, the old BHHH bug).
        for (link, Fc, Fp, Fdp) in (
                (:logit, MacroEconometricModels._logistic_cdf,
                 MacroEconometricModels._logistic_pdf, MacroEconometricModels._logistic_pdf_deriv),
                (:probit, MacroEconometricModels._normal_cdf,
                 MacroEconometricModels._normal_pdf, MacroEconometricModels._normal_pdf_deriv))
            rng = Xoshiro(11)
            n = 400
            y, X = generate_ordered_data(rng, n, [0.8, -0.4], [-0.3, 0.9]; link=link)
            J = 3; K = 2; P = K + (J - 1)
            m = link == :logit ? estimate_ologit(y, X; cov_type=:ols) :
                                  estimate_oprobit(y, X; cov_type=:ols)
            theta_hat = coef(m)

            score_at(th) = MacroEconometricModels._ordered_loglik_score_hessian(
                y, X, th[1:K], th[K+1:end], J, Fc, Fp, Fdp)[2]
            function num_hess(th)
                hh = 1e-5
                Hn = zeros(P, P)
                for p in 1:P
                    ep = zeros(P); ep[p] = hh
                    Hn[:, p] = (score_at(th .+ ep) .- score_at(th .- ep)) ./ (2hh)
                end
                (Hn .+ Hn') ./ 2
            end

            H = MacroEconometricModels._ordered_loglik_score_hessian(
                y, X, m.beta, m.cutpoints, J, Fc, Fp, Fdp)[3]
            @test maximum(abs, H .- num_hess(theta_hat)) < 1e-5      # at the optimum

            theta_p = theta_hat .+ 0.15 .* randn(rng, P)
            theta_p[K+2] = max(theta_p[K+2], theta_p[K+1] + 0.1)     # keep cutpoints ordered
            Hp = MacroEconometricModels._ordered_loglik_score_hessian(
                y, X, theta_p[1:K], theta_p[K+1:end], J, Fc, Fp, Fdp)[3]
            @test maximum(abs, Hp .- num_hess(theta_p)) < 1e-5      # away from the optimum
        end
    end

    @testset "Classical SE = observed information; HC0 robust differs (T071)" begin
        rng = Xoshiro(7777)
        n = 2000
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)
        J = 3
        Fc = MacroEconometricModels._logistic_cdf
        Fp = MacroEconometricModels._logistic_pdf
        Fdp = MacroEconometricModels._logistic_pdf_deriv

        m_ols = estimate_ologit(y, X; cov_type=:ols)
        m_hc0 = estimate_ologit(y, X; cov_type=:hc0)
        # Previously the sandwich collapsed to OPG⁻¹ and was bit-identical to :ols.
        @test maximum(abs.(stderror(m_hc0) .- stderror(m_ols))) > 1e-6

        # Classical vcov is the observed-information inverse (-H)⁻¹ …
        H = MacroEconometricModels._ordered_loglik_score_hessian(
            y, X, m_ols.beta, m_ols.cutpoints, J, Fc, Fp, Fdp)[3]
        @test isapprox(vcov(m_ols), Matrix(MacroEconometricModels.robust_inv(Hermitian(-H)));
                       atol=1e-8)
        # … and NOT the OPG inverse (which is what the BHHH bug produced).
        Sm = MacroEconometricModels._ordered_score_matrix(
            y, X, m_ols.beta, m_ols.cutpoints, J, Fc, Fp)
        @test norm(vcov(m_ols) .- inv(Sm' * Sm)) > 1e-4
    end

    # =========================================================================
    # Category remapping
    # =========================================================================

    @testset "Category remapping" begin
        rng = Xoshiro(5555)
        n = 1000
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        # Remap y to non-standard categories: 10, 20, 30
        y_remapped = [yi == 1 ? 10 : yi == 2 ? 20 : 30 for yi in y]

        m1 = estimate_ologit(y, X)
        m2 = estimate_ologit(y_remapped, X)

        # Same coefficients
        @test coef(m1) ≈ coef(m2)
        @test m1.cutpoints ≈ m2.cutpoints

        # Categories stored correctly
        @test m2.categories == [10, 20, 30]
    end

    # =========================================================================
    # Display output
    # =========================================================================

    @testset "Display output" begin
        rng = Xoshiro(8888)
        n = 500
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2"])

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Ordered Logit", output)
        @test occursin("Categories", output)
        @test occursin("Coefficients", output)
        @test occursin("Cutpoints", output)
        @test occursin("cut1", output)
        @test occursin("cut2", output)

        # Probit display
        mp = estimate_oprobit(y, X; varnames=["x1", "x2"])
        io2 = IOBuffer()
        show(io2, mp)
        output2 = String(take!(io2))
        @test occursin("Ordered Probit", output2)

        # report() dispatches to show(stdout, m) — test it doesn't error
        io3 = IOBuffer()
        show(io3, m)
        @test length(String(take!(io3))) > 0
    end

    # =========================================================================
    # Float64 fallback
    # =========================================================================

    @testset "Float64 fallback" begin
        rng = Xoshiro(6666)
        n = 500
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        # Pass integer X
        X_int = round.(Int, X)
        m = estimate_ologit(y, X_int)
        @test m isa OrderedLogitModel{Float64}

        mp = estimate_oprobit(y, X_int)
        @test mp isa OrderedProbitModel{Float64}
    end

    # =========================================================================
    # McFadden pseudo R-squared
    # =========================================================================

    @testset "Model fit statistics" begin
        rng = Xoshiro(4242)
        n = 2000
        y, X = generate_ordered_data(rng, n, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        m = estimate_ologit(y, X)

        # Pseudo R-squared should be between 0 and 1
        @test 0 < m.pseudo_r2 < 1

        # Log-likelihood should be negative
        @test m.loglik < 0
        @test m.loglik_null < 0

        # Model should fit better than null
        @test m.loglik > m.loglik_null

        # AIC = -2*loglik + 2*K
        @test m.aic ≈ -2 * m.loglik + 2 * dof(m)

        # BIC = -2*loglik + log(n)*K
        @test m.bic ≈ -2 * m.loglik + log(n) * dof(m)
    end

    # =========================================================================
    # Ordered Logit — Marginal Effects
    # =========================================================================

    @testset "Ordered Logit — marginal effects" begin
        rng = Xoshiro(3030)
        n = 3000
        beta_true = [1.0, -0.5]
        cutpoints_true = [0.0, 1.5]
        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2"])
        me = marginal_effects(m)

        # RL-H11: returns MultinomialMarginalEffects honoring conf_level
        @test me isa MacroEconometricModels.MultinomialMarginalEffects
        @test hasproperty(me, :effects) && hasproperty(me, :se)
        @test hasproperty(me, :varnames) && hasproperty(me, :categories)
        @test me.conf_level == DEFAULT_CI_MICRO
        me95 = marginal_effects(m; conf_level=0.95)
        @test me95.conf_level == 0.95
        ci90 = confint(me); ci95 = confint(me95)
        @test all((ci95[:, 2] .- ci95[:, 1]) .> (ci90[:, 2] .- ci90[:, 1]))
        @test occursin("95% CI Low", sprint(show, me95))
        @test size(long_table(me95), 1) == length(m.beta) * length(m.categories)

        # K x J matrix
        K = length(m.beta)
        J = length(m.categories)
        @test size(me.effects) == (K, J)
        @test size(me.se) == (K, J)
        # T159: delta-method SEs must be finite and strictly positive — the old
        # `||` passed for anything but NaN. n=3000 ⇒ SEs are O(1/√n)≈0.02;
        # observed max 0.0074, so 0.1 keeps >10× headroom while a dropped-1/n
        # variance normalization (√n≈55× inflation to O(0.4)) cleanly fails.
        @test all(isfinite, me.se) && all(0 .< me.se .< 0.1)  # T159: (see SE note above)

        # Key property: AMEs sum to ~0 across categories for each variable
        row_sums = sum(me.effects, dims=2)
        for k in 1:K
            @test abs(row_sums[k]) < 1e-10
        end

        # Variable names preserved
        @test me.varnames == ["x1", "x2"]

        # Same test for ordered probit
        mp = estimate_oprobit(y, X; varnames=["x1", "x2"])
        me_p = marginal_effects(mp)
        @test size(me_p.effects) == (K, J)
        @test size(me_p.se) == (K, J)
        @test all(isfinite, me_p.se) && all(0 .< me_p.se .< 0.1)  # T159: same SE pin as ologit (observed max 0.0073)
        row_sums_p = sum(me_p.effects, dims=2)
        for k in 1:K
            @test abs(row_sums_p[k]) < 1e-10
        end
    end

    @testset "Ordered Logit — marginal effects 5-category" begin
        rng = Xoshiro(4040)
        n = 5000
        beta_true = [0.8, -0.6, 0.4]
        cutpoints_true = [-1.5, -0.3, 0.8, 2.0]
        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2", "x3"])
        me = marginal_effects(m)

        K = 3
        J = 5
        @test size(me.effects) == (K, J)

        # Row sums should be ~0
        row_sums = sum(me.effects, dims=2)
        for k in 1:K
            @test abs(row_sums[k]) < 1e-10
        end
    end

    # =========================================================================
    # Brant Test
    # =========================================================================

    @testset "Brant test — structure" begin
        rng = Xoshiro(5050)
        n = 2000
        beta_true = [1.0, -0.5]
        cutpoints_true = [0.0, 1.5]
        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X; varnames=["x1", "x2"])
        bt = test_brant(m)

        # Check structure
        @test bt isa BrantTestResult
        @test hasproperty(bt, :statistic)
        @test hasproperty(bt, :pvalue)
        @test hasproperty(bt, :df)
        @test hasproperty(bt, :per_variable)
        @test hasproperty(bt, :binary_coefs)

        # Types
        @test bt.statistic isa Float64
        @test bt.pvalue isa Float64
        @test bt.df isa Int
        @test length(bt.per_variable) == 2

        # df = K*(J-2): equality of J-1 binary slopes has J-2 free contrasts
        K = length(m.beta)
        J = length(m.categories)
        @test bt.df == K * (J - 2)

        # binary_coefs: K x (J-1)
        @test size(bt.binary_coefs) == (K, J - 1)

        # p-value should be in [0, 1]
        @test 0 <= bt.pvalue <= 1
        for pv in bt.per_variable
            @test 0 <= pv <= 1
        end
    end

    @testset "Brant test — proportional odds data should not reject" begin
        # Data generated from ordered logit (proportional odds holds by construction)
        rng = Xoshiro(6060)
        n = 5000
        beta_true = [1.0, -0.5]
        cutpoints_true = [0.0, 1.5]
        y, X = generate_ordered_data(rng, n, beta_true, cutpoints_true; link=:logit)

        m = estimate_ologit(y, X)
        bt = test_brant(m)

        # Should not reject at 0.01 level (proportional odds holds)
        @test bt.pvalue > 0.01
        # RL-H11: binary split uses y > j so binary_coefs[:, j] shares +m.beta sign!
        for j in 1:size(bt.binary_coefs, 2)
            @test isapprox(bt.binary_coefs[:, j], m.beta; atol=0.3)
        end
    end

    @testset "Brant test — violation of proportional odds" begin
        # Generate data that violates proportional odds
        rng = Xoshiro(7070)
        n = 5000
        K = 2
        X = randn(rng, n, K)

        # Use DIFFERENT slopes for each binary split
        # Split 1 (y <= 1 vs y > 1): beta = [2.0, -1.0]
        # Split 2 (y <= 2 vs y > 2): beta = [0.2, 0.5]
        # This strongly violates proportional odds
        y = Vector{Int}(undef, n)
        u = rand(rng, n)
        for i in 1:n
            p1 = 1.0 / (1.0 + exp(-(0.0 - X[i,:]' * [2.0, -1.0])))
            p2 = 1.0 / (1.0 + exp(-(1.5 - X[i,:]' * [0.2, 0.5])))
            if u[i] < p1
                y[i] = 1
            elseif u[i] < p2
                y[i] = 2
            else
                y[i] = 3
            end
        end

        m = estimate_ologit(y, X)
        bt = test_brant(m)

        # Should reject at 0.05 level
        @test bt.pvalue < 0.05
    end

    @testset "Brant test — location invariance (#547)" begin
        # The binary logits are fit WITH an intercept, so the slope covariance is the
        # slope block of the (K+1)-dimensional sandwich. Building the bread from slope
        # columns only made the statistic depend on the origin of X.
        rng = Xoshiro(8080)
        y, X = generate_ordered_data(rng, 1500, [1.0, -0.5], [0.0, 1.5]; link=:logit)

        bt = test_brant(estimate_ologit(y, X; varnames=["x1", "x2"]))
        bt_shift = test_brant(estimate_ologit(y, X .+ 5; varnames=["x1", "x2"]))

        @test isapprox(bt.statistic, bt_shift.statistic; rtol=1e-6)
        @test isapprox(bt.pvalue, bt_shift.pvalue; rtol=1e-6)
        @test isapprox(bt.per_variable, bt_shift.per_variable; rtol=1e-6)
    end

    # =========================================================================
    # Edge case: exactly 3 categories required
    # =========================================================================

    @testset "Input validation" begin
        rng = Xoshiro(1234)
        X = randn(rng, 100, 2)

        # Only 2 categories should fail
        y_binary = rand(rng, [1, 2], 100)
        @test_throws ArgumentError estimate_ologit(y_binary, X)

        # Mismatched dimensions
        @test_throws ArgumentError estimate_ologit([1, 2, 3, 1], randn(rng, 5, 2))
    end

end

@testset "#507: residuals and generalized residuals for ordered models" begin
    # `residuals` was undefined for the ordered models, so a diagnostic path
    # written against LogitModel died with a MethodError. Two quantities are now
    # exposed, with deliberately different shapes:
    #   residuals(m)              -> n x K response/pearson/deviance matrix
    #   generalized_residuals(m)  -> length-n score residual d(loglik_i)/d(x_i'beta)
    rng = Random.Xoshiro(507)
    n = 500
    X = hcat(randn(rng, n), randn(rng, n))
    ystar = X * [0.8, -0.5] + randn(rng, n)
    y3 = Float64[v < -0.4 ? 1 : (v < 0.7 ? 2 : 3) for v in ystar]

    ol = estimate_ologit(y3, X)
    op = estimate_oprobit(y3, X)

    @testset "$nm" for (nm, m) in (("ologit", ol), ("oprobit", op))
        r = residuals(m)
        @test size(r) == (n, 3)
        @test eltype(r) == Float64
        # Response residuals d_ij - P_ij: rows sum to exactly zero.
        @test maximum(abs, sum(r, dims=2)) < 1e-12
        @test r ≈ [(m.y[i] == j) - m.fitted[i, j] for i in 1:n, j in 1:3] atol = 1e-14

        # Pearson: response scaled by sqrt(p(1-p)).
        rp = residuals(m; kind=:pearson)
        # T159: kept — belt-and-braces alongside the exact-value pin below, which
        # already fails on any non-finite element (array ≈ propagates NaN/Inf).
        @test all(isfinite, rp)
        @test rp ≈ r ./ sqrt.(m.fitted .* (1 .- m.fitted)) rtol = 1e-10

        # Deviance: nonzero only in the observed cell, and the total sum of
        # squares is the model deviance -2*loglik.
        rd = residuals(m; kind=:deviance)
        @test sum(abs2, rd) ≈ -2 * loglikelihood(m) rtol = 1e-10
        observed = [m.y[i] == j for i in 1:n, j in 1:3]
        @test all(rd[.!observed] .== 0.0)         # 0*log0 = 0 off the observed cell
        @test all(rd[observed] .> 0.0)

        @test_throws ArgumentError residuals(m; kind=:nonsense)
    end

    @testset "generalized residuals — $nm" for (nm, m, cdf) in
            (("ologit", ol, MacroEconometricModels._logistic_cdf),
             ("oprobit", op, MacroEconometricModels._normal_cdf))
        e = generalized_residuals(m)
        @test length(e) == n
        # T159: kept — belt-and-braces alongside the score-identity and
        # finite-difference pins below, which fail on any non-finite element.
        @test all(isfinite, e)

        # (1) Exact analytic identity: the ordered-model score with respect to
        #     beta is X'e, so it vanishes at the MLE.
        @test maximum(abs, m.X' * e) < 1e-6

        # (2) e_i is by definition d/d(delta) log P(y_i | x_i'beta + delta).
        #     Checked against a central finite difference, which is an
        #     independent route to the same quantity.
        xb = m.X * m.beta
        J = length(m.cutpoints) + 1
        h = 1e-6
        fd = [(log(MacroEconometricModels._ordered_probs(m.cutpoints, xb[i] + h, J, cdf)[Int(m.y[i])]) -
               log(MacroEconometricModels._ordered_probs(m.cutpoints, xb[i] - h, J, cdf)[Int(m.y[i])])) / (2h)
              for i in 1:n]
        @test maximum(abs, e .- fd) < 1e-7
    end

    @testset "two-category reduction equals the binary score residual" begin
        # With K=2 the generalized residual must collapse to y - p, the familiar
        # binary score residual. `estimate_ologit` requires K>=3, so the model is
        # assembled directly from an equivalent logit fit: the ordered slopes are
        # the logit slopes and the single cutpoint is minus the logit intercept.
        yb = Float64.(y3 .>= 2)
        lg = estimate_logit(yb, hcat(ones(n), X))
        b = lg.beta[2:3]
        c1 = -lg.beta[1]
        xb = X * b
        P = reduce(vcat, (MacroEconometricModels._ordered_probs(
                              [c1], xb[i], 2, MacroEconometricModels._logistic_cdf)'
                          for i in 1:n))
        ol2 = MacroEconometricModels.OrderedLogitModel{Float64}(
            Int.(yb) .+ 1, X, b, [c1], zeros(3, 3), P,
            0.0, 0.0, 0.0, 0.0, 0.0, ["x1", "x2"], [1, 2], true, 1, :ols, "y")

        # The hand-built model reproduces the logit probabilities exactly.
        @test P[:, 2] ≈ lg.fitted atol = 1e-12
        @test generalized_residuals(ol2) ≈ yb .- lg.fitted atol = 1e-12
    end

    @testset "RPT-02 (#972) Ordered Logit/Probit depvar & report conf_level" begin
        rng = Xoshiro(97208)
        n_r = 160
        X_ord = hcat(randn(rng, n_r), randn(rng, n_r))
        xb_ord = X_ord * [1.0, -0.7]
        u_ord = rand(rng, n_r)
        y_ord = [u_ord[i] < 1 / (1 + exp(-(0.0 - xb_ord[i]))) ? 1 :
                 u_ord[i] < 1 / (1 + exp(-(1.2 - xb_ord[i]))) ? 2 : 3 for i in 1:n_r]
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

        # RL-H11: safeguarded NR converges cleanly on imbalanced, high-scale ordinal data
        rng = Xoshiro(11051)
        X_tough = 10.0 .* randn(rng, 600, 2)
        xb_t = X_tough * [0.15, -0.10]
        u_t = rand(rng, 600)
        y_tough = [u_t[i] < 1 / (1 + exp(-(-2.5 - xb_t[i]))) ? 1 :
                   u_t[i] < 1 / (1 + exp(-(2.5 - xb_t[i]))) ? 2 : 3 for i in 1:600]
        m_tough = estimate_ologit(y_tough, X_tough)
        @test m_tough.converged && issorted(m_tough.cutpoints)
        @test all(isfinite, coef(m_tough)) && all(>(0.0), stderror(m_tough))
    end
end
