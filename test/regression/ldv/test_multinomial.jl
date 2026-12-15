# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using MacroEconometricModels: dof_residual
using LinearAlgebra, Statistics, Random, Distributions

@testset "Multinomial Logit Regression" begin

    # =========================================================================
    # Helper: generate multinomial data from known DGP
    # =========================================================================

    function generate_mlogit_data(rng, n, beta_true)
        # beta_true is K x (J-1), base category = 1
        K = size(beta_true, 1)
        Jm1 = size(beta_true, 2)
        J = Jm1 + 1

        X = [ones(n) randn(rng, n, K - 1)]

        # Compute probabilities via softmax
        V = X * beta_true  # n x (J-1)
        probs = zeros(n, J)
        for i in 1:n
            v_max = max(zero(Float64), maximum(V[i, :]))
            denom = exp(-v_max)  # base category
            for j in 1:Jm1
                denom += exp(V[i, j] - v_max)
            end
            probs[i, 1] = exp(-v_max) / denom
            for j in 1:Jm1
                probs[i, j+1] = exp(V[i, j] - v_max) / denom
            end
        end

        # Draw from multinomial
        y = Vector{Int}(undef, n)
        for i in 1:n
            u = rand(rng)
            cumprob = 0.0
            y[i] = J
            for j in 1:J
                cumprob += probs[i, j]
                if u < cumprob
                    y[i] = j
                    break
                end
            end
        end

        (y, X)
    end

    # =========================================================================
    # 3-category coefficient recovery
    # =========================================================================

    @testset "3-category coefficient recovery" begin
        rng = Xoshiro(2024)
        n = 5000
        # K=3 (intercept + 2 vars), J-1=2 alternatives
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])

        @test m isa MultinomialLogitModel{Float64}
        @test m.converged
        @test size(m.beta) == (3, 2)

        # Coefficient recovery (within ~0.15 for n=5000)
        for j in 1:2
            for k in 1:3
                @test abs(m.beta[k, j] - beta_true[k, j]) < 0.2
            end
        end

        # Categories
        @test length(m.categories) == 3
    end

    # =========================================================================
    # 4-category coefficient recovery
    # =========================================================================

    @testset "4-category coefficient recovery" begin
        rng = Xoshiro(9999)
        n = 8000
        # K=3 (intercept + 2 vars), J-1=3 alternatives
        beta_true = [0.3 -0.5  0.2;
                     0.8 -0.3  0.6;
                    -0.4  0.7 -0.2]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])

        @test m isa MultinomialLogitModel{Float64}
        @test m.converged
        @test size(m.beta) == (3, 3)
        @test length(m.categories) == 4

        # Coefficient recovery
        for j in 1:3
            for k in 1:3
                @test abs(m.beta[k, j] - beta_true[k, j]) < 0.2
            end
        end
    end

    # =========================================================================
    # StatsAPI interface compliance
    # =========================================================================

    @testset "StatsAPI interface" begin
        rng = Xoshiro(1111)
        n = 1000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])

        K = 3
        J = 3
        Jm1 = 2
        P = K * Jm1  # 6

        # coef returns vec(beta) of length K*(J-1)
        @test length(coef(m)) == P
        @test coef(m) == vec(m.beta)

        # vcov is K(J-1) x K(J-1) = 6x6
        @test size(vcov(m)) == (P, P)
        @test issymmetric(vcov(m)) || norm(vcov(m) - vcov(m)') < 1e-10

        # nobs
        @test nobs(m) == n

        # dof = K*(J-1)
        @test dof(m) == P

        # dof_residual
        @test dof_residual(m) == n - P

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

        # stderror: length K*(J-1)
        se = stderror(m)
        @test length(se) == P
        @test all(se .> 0)

        # confint: K*(J-1) x 2
        ci = confint(m)
        @test size(ci) == (P, 2)
        @test all(ci[:, 1] .< ci[:, 2])

        # predict: n x J matrix
        probs = predict(m)
        @test size(probs) == (n, J)
        @test all(probs .>= 0)
        @test all(abs.(sum(probs, dims=2) .- 1.0) .< 1e-10)
    end

    # =========================================================================
    # Predict: n x J matrix, rows sum to 1, all probs >= 0
    # =========================================================================

    @testset "Out-of-sample prediction" begin
        rng = Xoshiro(3333)
        n = 1000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X)

        # New data prediction
        rng = Xoshiro(4444)
        X_new = [ones(50) randn(rng, 50, 2)]
        probs_new = predict(m, X_new)
        @test size(probs_new) == (50, 3)
        @test all(probs_new .>= 0)
        @test all(abs.(sum(probs_new, dims=2) .- 1.0) .< 1e-10)

        # Error on wrong dimensions
        @test_throws ArgumentError predict(m, randn(Random.Xoshiro(4445), 10, 5))
    end

    # =========================================================================
    # Robust SEs (:hc1 differs from :ols)
    # =========================================================================

    @testset "Robust standard errors" begin
        rng = Xoshiro(7777)
        n = 2000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m_ols = estimate_mlogit(y, X; cov_type=:ols)
        m_hc1 = estimate_mlogit(y, X; cov_type=:hc1)

        # Coefficients should be the same
        @test coef(m_ols) == coef(m_hc1)

        # Standard errors should differ
        se_ols = stderror(m_ols)
        se_hc1 = stderror(m_hc1)
        @test se_ols != se_hc1

        # Both should be positive
        @test all(se_ols .> 0)
        @test all(se_hc1 .> 0)

        # HC0 should also work
        m_hc0 = estimate_mlogit(y, X; cov_type=:hc0)
        @test all(stderror(m_hc0) .> 0)
    end

    # =========================================================================
    # Category remapping
    # =========================================================================

    @testset "Category remapping" begin
        rng = Xoshiro(5555)
        n = 1000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        # Remap y to non-standard categories: 10, 20, 30
        y_remapped = [yi == 1 ? 10 : yi == 2 ? 20 : 30 for yi in y]

        m1 = estimate_mlogit(y, X)
        m2 = estimate_mlogit(y_remapped, X)

        # Same coefficients
        @test coef(m1) ≈ coef(m2)

        # Categories stored correctly
        @test m2.categories == [10, 20, 30]
    end

    # =========================================================================
    # Display output
    # =========================================================================

    @testset "Display output" begin
        rng = Xoshiro(8888)
        n = 500
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("Multinomial Logit", output)
        @test occursin("Categories", output)
        @test occursin("Alternative", output)
        @test occursin("(Intercept)", output)
        @test occursin("x1", output)
        @test occursin("x2", output)

        # report() dispatches to show(stdout, m) -- test it doesn't error
        io2 = IOBuffer()
        show(io2, m)
        @test length(String(take!(io2))) > 0
    end

    # =========================================================================
    # Float64 fallback
    # =========================================================================

    @testset "Float64 fallback" begin
        rng = Xoshiro(6666)
        n = 500
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        # Pass integer X
        X_int = round.(Int, X)
        m = estimate_mlogit(y, X_int)
        @test m isa MultinomialLogitModel{Float64}
    end

    # =========================================================================
    # Model fit statistics
    # =========================================================================

    @testset "Model fit statistics" begin
        rng = Xoshiro(4242)
        n = 2000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]

        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X)

        # Pseudo R-squared should be between 0 and 1
        @test 0 < m.pseudo_r2 < 1

        # Log-likelihood should be negative
        @test m.loglik < 0
        @test m.loglik_null < 0

        # Model should fit better than null
        @test m.loglik > m.loglik_null

        # Null log-likelihood = constants-only baseline Σⱼ nⱼ·log(nⱼ/n)
        J = length(m.categories)
        nj = [count(==(c), y) for c in m.categories]
        ll0 = sum(nj[j] > 0 ? nj[j] * log(nj[j] / n) : 0.0 for j in 1:J)
        @test m.loglik_null ≈ ll0
        # Empirical-share null strictly dominates the old uniform 1/J null
        @test m.loglik_null > n * log(1.0 / J)
        # Analytic identity: the intercept-only fit reproduces the constants-only null
        m0 = estimate_mlogit(y, ones(n, 1))
        @test m0.loglik ≈ m.loglik_null atol=1e-6
        # Reported pseudo-R² is below the value the (biased) uniform null would give
        @test m.pseudo_r2 < 1 - m.loglik / (n * log(1.0 / J))

        # AIC = -2*loglik + 2*K
        @test m.aic ≈ -2 * m.loglik + 2 * dof(m)

        # BIC = -2*loglik + log(n)*K
        @test m.bic ≈ -2 * m.loglik + log(n) * dof(m)
    end

    # =========================================================================
    # Multinomial Logit — Marginal Effects
    # =========================================================================

    @testset "Multinomial Logit — marginal effects" begin
        rng = Xoshiro(3030)
        n = 5000
        beta_true = [0.5 -0.3;
                     1.0 -0.5;
                    -0.5  0.8]
        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])
        me = marginal_effects(m)

        # Returns a MultinomialMarginalEffects display type (S3/T167)
        @test me isa MultinomialMarginalEffects
        @test me.effects isa AbstractMatrix
        @test me.varnames isa Vector{String}
        @test me.categories isa Vector{String}

        # Intercept column is dropped from AME (#544); slopes remain
        J = length(m.categories)
        @test me.varnames == ["x1", "x2"]
        @test size(me.effects) == (2, J)
        @test me.se !== nothing
        @test size(me.se) == (2, J)

        # Key property: AMEs sum to ~0 across categories for each variable
        row_sums = sum(me.effects, dims=2)
        for k in 1:2
            @test abs(row_sums[k]) < 1e-10
        end
    end

    @testset "Multinomial Logit — marginal effects 4-category" begin
        rng = Xoshiro(4040)
        n = 8000
        beta_true = [0.3 -0.5  0.2;
                     0.8 -0.3  0.6;
                    -0.4  0.7 -0.2]
        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])
        me = marginal_effects(m)

        K = 2   # intercept dropped from AME
        J = 4
        @test size(me.effects) == (K, J)

        # Row sums should be ~0
        row_sums = sum(me.effects, dims=2)
        for k in 1:K
            @test abs(row_sums[k]) < 1e-10
        end
    end

    # =========================================================================
    # Hausman IIA Test
    # =========================================================================

    @testset "Hausman IIA test — structure" begin
        rng = Xoshiro(5050)
        n = 5000
        # Use 4-category model so omitting one leaves 3 categories
        beta_true = [0.3 -0.5  0.2;
                     0.8 -0.3  0.6;
                    -0.4  0.7 -0.2]
        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])
        ht = test_hausman_iia(m; omit_category=4)

        # Check structure
        @test ht isa HausmanIIAResult
        @test hasproperty(ht, :statistic)
        @test hasproperty(ht, :pvalue)
        @test hasproperty(ht, :df)
        @test hasproperty(ht, :omitted_category)

        # Types
        @test ht.statistic isa Float64
        @test ht.pvalue isa Float64
        @test ht.df isa Int
        @test ht.statistic >= 0

        # p-value should be in [0, 1]
        @test 0 <= ht.pvalue <= 1

        # Omitted category label
        @test ht.omitted_category == m.categories[4]

        # df = K * (J_new - 1) where J_new = 3
        K = size(m.X, 2)
        @test ht.df == K * 2
    end

    @testset "Hausman IIA test — different omit categories" begin
        rng = Xoshiro(6060)
        n = 5000
        # 4-category model to ensure enough categories after omission
        beta_true = [0.3 -0.5  0.2;
                     0.8 -0.3  0.6;
                    -0.4  0.7 -0.2]
        y, X = generate_mlogit_data(rng, n, beta_true)

        m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])

        # Omit different categories
        ht2 = test_hausman_iia(m; omit_category=2)
        @test ht2.statistic >= 0
        @test 0 <= ht2.pvalue <= 1

        ht4 = test_hausman_iia(m; omit_category=4)
        @test ht4.statistic >= 0
        @test 0 <= ht4.pvalue <= 1

        # Invalid omit_category
        @test_throws ArgumentError test_hausman_iia(m; omit_category=0)
        @test_throws ArgumentError test_hausman_iia(m; omit_category=5)
    end

    @testset "RL-H9: 3-category Hausman IIA, robust SUEST & IIA violation power" begin
        rng = Xoshiro(11049)
        n3 = 3000
        beta3 = [0.2 -0.3; 0.9 -0.5; -0.4 0.7]
        y3, X3 = generate_mlogit_data(rng, n3, beta3)
        m3 = estimate_mlogit(y3, X3; varnames=["const", "x1", "x2"])

        # 1. 3-category MNL works for ALL omitted categories (1, 2, 3) via binary logit restricted fit
        for omit_c in (1, 2, 3)
            ht3 = test_hausman_iia(m3; omit_category=omit_c)
            @test ht3 isa HausmanIIAResult
            @test ht3.df == 3
            @test ht3.statistic >= 0.0 && isfinite(ht3.statistic)
            @test 0.0 <= ht3.pvalue <= 1.0
            @test ht3.omitted_category == m3.categories[omit_c]
        end

        # 2. Respects model cov_type (:hc1 and :cluster via PSD SUEST)
        m3_hc1 = estimate_mlogit(y3, X3; cov_type=:hc1, varnames=["const", "x1", "x2"])
        ht_hc1 = test_hausman_iia(m3_hc1; omit_category=3)
        @test ht_hc1.statistic >= 0.0 && isfinite(ht_hc1.statistic)
        @test 0.0 <= ht_hc1.pvalue <= 1.0

        cl3 = repeat(1:30, inner=100)
        m3_cl = estimate_mlogit(y3, X3; cov_type=:cluster, clusters=cl3, varnames=["const", "x1", "x2"])
        @test_throws ArgumentError test_hausman_iia(m3_cl; omit_category=3)
        ht_cl = test_hausman_iia(m3_cl; omit_category=3, clusters=cl3)
        @test ht_cl.statistic >= 0.0 && isfinite(ht_cl.statistic)

        # 3. IIA violation DGP (nested / correlated alternatives 2 & 3) -> test rejects IIA
        rng = Xoshiro(11050)
        nv = 4000
        Xv = hcat(ones(nv), randn(rng, nv))
        yv = Vector{Int}(undef, nv)
        for i in 1:nv
            x = Xv[i, 2]
            # Nest {2, 3} shares strong common unobserved taste shock e_nest -> violates IIA!
            e_nest = 2.5 * randn(rng)
            u1 = 0.0 + randn(rng)
            u2 = 1.0 * x + e_nest + 0.3 * randn(rng)
            u3 = -1.0 * x + e_nest + 0.3 * randn(rng)
            yv[i] = argmax((u1, u2, u3))
        end
        mv = estimate_mlogit(yv, Xv; varnames=["const", "x1"])
        ht_v = test_hausman_iia(mv; omit_category=3)
        @test ht_v.pvalue < 0.05

        # 4. Pillar 2: Covariate scale invariance & zero-warning equilibrated generalized Wald
        S_cov = Diagonal([1.0, 20.0, 0.05])
        X3_sc = X3 * S_cov
        m3_sc = estimate_mlogit(y3, X3_sc; varnames=["const", "x1_big", "x2_small"])
        ht_base = @test_nowarn test_hausman_iia(m3; omit_category=2)
        ht_sc   = @test_nowarn test_hausman_iia(m3_sc; omit_category=2)
        @test ht_sc.df == ht_base.df == 3
        @test ht_sc.statistic ≈ ht_base.statistic rtol = 1e-4
        @test ht_sc.pvalue ≈ ht_base.pvalue atol = 1e-4

        # 5. Pillar 3: Rank-deficient cluster SUEST covariance (G=3 clusters < n_params=6)
        # yields exact rank-adjusted df <= G < n_params without near-singular warnings
        rng = Xoshiro(11051)
        beta4 = [0.2 -0.3 0.1; 0.7 -0.4 0.5; -0.3 0.6 -0.2]
        y4, X4 = generate_mlogit_data(rng, 900, beta4)
        cl_few = repeat(1:3, inner=300)
        m4_cl = estimate_mlogit(y4, X4; cov_type=:cluster, clusters=cl_few,
                                varnames=["const", "x1", "x2"])
        ht_rd = @test_nowarn test_hausman_iia(m4_cl; omit_category=4, clusters=cl_few)
        @test 1 <= ht_rd.df <= 3 && ht_rd.df < 6   # rank(V_suest) <= G = 3 < full K*(J_new-1) = 6
        @test isfinite(ht_rd.statistic) && ht_rd.statistic >= 0.0
        @test 0.0 <= ht_rd.pvalue <= 1.0
    end

    # =========================================================================
    # Input validation
    # =========================================================================

    @testset "Input validation" begin
        rng = Xoshiro(1234)
        X = randn(rng, 100, 2)

        # Only 2 categories should fail
        y_binary = rand(rng, [1, 2], 100)
        @test_throws ArgumentError estimate_mlogit(y_binary, X)

        # Mismatched dimensions
        @test_throws ArgumentError estimate_mlogit([1, 2, 3, 1], randn(rng, 5, 2))

        # Invalid cov_type
        y3 = rand(rng, [1, 2, 3], 100)
        @test_throws ArgumentError estimate_mlogit(y3, X; cov_type=:hc2)
    end

end

@testset "#507: residuals for multinomial logit" begin
    rng = Random.Xoshiro(5072)
    n = 600
    X = hcat(ones(n), randn(rng, n), randn(rng, n))
    beta_true = [0.0 0.5; 1.0 -0.8; -0.5 0.6]        # K x (J-1), base category 1
    eta = hcat(zeros(n), X * beta_true)
    P_true = exp.(eta) ./ sum(exp.(eta), dims=2)
    y = [findfirst(cumsum(P_true[i, :]) .>= rand(rng)) for i in 1:n]
    m = estimate_mlogit(Float64.(y), X)
    J = length(m.categories)

    r = residuals(m)
    @test size(r) == (n, J)
    @test maximum(abs, sum(r, dims=2)) < 1e-12
    @test r ≈ [(m.y[i] == j) - m.fitted[i, j] for i in 1:n, j in 1:J] atol = 1e-14

    rp = residuals(m; kind=:pearson)
    @test rp ≈ r ./ sqrt.(m.fitted .* (1 .- m.fitted)) rtol = 1e-10

    rd = residuals(m; kind=:deviance)
    @test sum(abs2, rd) ≈ -2 * loglikelihood(m) rtol = 1e-10

    # For an unordered response the response residuals ARE the generalized
    # residuals: the score for alternative j is X'(d_j - P_j), so each
    # non-base column must be orthogonal to X at the MLE.
    for j in 2:J
        @test maximum(abs, X' * r[:, j]) < 1e-5
    end

    @test_throws ArgumentError residuals(m; kind=:nonsense)
    # generalized_residuals is deliberately NOT defined for the unordered model:
    # there is no length-n scalar score residual for a multinomial response.
    @test !hasmethod(generalized_residuals, Tuple{typeof(m)})
end

@testset "RPT-02 (#972) Multinomial Logit & MarginalEffects display" begin
    rng = Xoshiro(97209)
    n = 160
    x1 = randn(rng, n); x2 = randn(rng, n)
    X = hcat(ones(n), x1, x2)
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
    # RL-H8: ALL 1:J categories including base category 1 must be shown!
    @test occursin("Marginal Effects — 1", s_mme)
    @test occursin("Marginal Effects — 2", s_mme)
    @test occursin("Marginal Effects — 3", s_mme)
    @test occursin("dy/dx", s_mme)
    @test occursin("Std.Err.", s_mme)
    @test occursin("P>|z|", s_mme)
    @test occursin("90% CI Low", s_mme) && occursin("90% CI High", s_mme)
    @test occursin("Significance:", s_mme)
    mme95 = marginal_effects(m_ml; conf_level=0.95)
    @test mme95.conf_level == 0.95
    @test occursin("95% CI Low", sprint(show, mme95))

    for be in (:text, :latex, :html)
        with_display_backend(be) do
            @test !isempty(strip(sprint(show, mme)))
        end
    end
end
