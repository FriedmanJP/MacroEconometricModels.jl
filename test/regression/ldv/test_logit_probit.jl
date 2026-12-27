# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using MacroEconometricModels: dof_residual
using LinearAlgebra, Statistics, Random, Distributions, DataFrames

@testset "Logit and Probit Regression" begin

    # =========================================================================
    # Type Construction and StatsAPI
    # =========================================================================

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

        ci = confint(m)
        @test size(ci) == (k, 2)
        @test all(ci[:, 1] .< coef(m))
        @test all(ci[:, 2] .> coef(m))

        io = IOBuffer()
        show(io, m)
        @test occursin("Logit Regression", String(take!(io)))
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
        @test size(confint(m)) == (k, 2)

        io = IOBuffer()
        show(io, m)
        @test occursin("Probit Regression", String(take!(io)))
    end

    # =========================================================================
    # Logit Estimation
    # =========================================================================

    @testset "Logit Estimation" begin

        @testset "Logit coefficient recovery" begin
            rng = Xoshiro(6001)
            n = 1000
            beta_true = [0.0, 1.5, -1.0]
            X = hcat(ones(n), randn(rng, n, 2))
            p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
            y = Float64.(rand(rng, n) .< p)

            m = estimate_logit(y, X)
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
            @test m.converged == true
            @test m.iterations > 0
            @test all(0 .< predict(m) .< 1)
            @test m.pseudo_r2 > 0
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
            ll_logit = loglikelihood(m)
            @test isfinite(ll_logit) && m.loglik_null < ll_logit < 0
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

        @testset "Logit error handling and Float fallback" begin
            n = 50
            rng = Xoshiro(1420)
            X = hcat(ones(n), randn(rng, n))

            @test_throws ArgumentError estimate_logit(randn(rng, n), X)
            @test_throws ArgumentError estimate_logit(Float64.([0, 1, 0, 1, 1]),
                                                      randn(Random.Xoshiro(1421), 10, 2))

            rng = Xoshiro(6007)
            n2 = 100
            Xi = hcat(ones(Int, n2), rand(rng, 0:1, n2))
            yi = rand(rng, 0:1, n2)
            @test length(coef(estimate_logit(yi, Xi))) == 2
        end

        @testset "Logit show and refs" begin
            rng = Xoshiro(6008)
            n = 200
            X = hcat(ones(n), randn(rng, n))
            p = 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0]))
            y = Float64.(rand(rng, n) .< p)

            m = estimate_logit(y, X)
            output = sprint(show, m)
            @test occursin("Logit Regression", output)
            @test occursin("Pseudo R² (McFadden)", output)

            r = sprint(io -> refs(io, m))
            @test r isa String
            @test occursin("Wooldridge", r) || occursin("Cameron", r)
        end
    end

    # =========================================================================
    # Probit Estimation
    # =========================================================================

    @testset "Probit Estimation" begin

        @testset "Probit coefficient recovery" begin
            rng = Xoshiro(7001)
            n = 1000
            beta_true = [0.0, 1.0, -0.8]
            X = hcat(ones(n), randn(rng, n, 2))
            d = Distributions.Normal()
            p = Distributions.cdf.(d, X * beta_true)
            y = Float64.(rand(rng, n) .< p)

            m = estimate_probit(y, X)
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

            m_ols = estimate_probit(y, X; cov_type=:ols)
            m_hc0 = estimate_probit(y, X; cov_type=:hc0)
            info_inv = vcov(m_ols)

            eta = X * coef(m_ols)
            mu = clamp.(Distributions.cdf.(d, eta), 1e-10, 1 - 1e-10)
            phi = max.(Distributions.pdf.(d, eta), 1e-10)
            denom = max.(mu .* (1 .- mu), 1e-10)
            s_score = phi .* (y .- mu) ./ denom
            V_score = info_inv * (X' * Diagonal(s_score .^ 2) * X) * info_inv
            @test diag(vcov(m_hc0)) ≈ diag(V_score) rtol = 1e-6

            # Must NOT equal the pre-fix raw-residual (y - mu) sandwich.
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

            for j in 1:3
                ratio = abs(coef(m_logit)[j]) > 0.1 ?
                    coef(m_probit)[j] / coef(m_logit)[j] : NaN
                if !isnan(ratio)
                    @test abs(ratio - 1.0 / 1.6) < 0.15
                end
            end
        end

        @testset "Probit StatsAPI, deviance residuals, and robust covariance" begin
            rng = Xoshiro(7004)
            n = 300
            X = hcat(ones(n), randn(rng, n))
            d = Distributions.Normal()
            y = Float64.(rand(rng, n) .< Distributions.cdf.(d, X * [0.0, 0.8]))

            m = estimate_probit(y, X)
            @test nobs(m) == n
            @test dof(m) == 2
            @test !islinear(m)
            @test size(confint(m)) == (2, 2)

            rng = Xoshiro(7005)
            n2 = 500
            X2 = hcat(ones(n2), randn(rng, n2, 2))
            y2 = Float64.(rand(rng, n2) .< Distributions.cdf.(d, X2 * [0.0, 0.8, -0.5]))
            m2 = estimate_probit(y2, X2)
            @test all(isfinite.(residuals(m2)))
            @test sum(abs2, residuals(m2)) ≈ -2 * loglikelihood(m2) rtol = 1e-10

            for ct in [:ols, :hc0, :hc1]
                mc = estimate_probit(y2, X2; cov_type=ct)
                @test mc.cov_type == ct
                @test all(stderror(mc) .> 0)
            end
        end

        @testset "Probit error handling, Float fallback, show, and refs" begin
            n = 50
            rng = Xoshiro(1422)
            X = hcat(ones(n), randn(rng, n))
            @test_throws ArgumentError estimate_probit(randn(rng, n), X)

            rng = Xoshiro(7007)
            n2 = 100
            Xi = hcat(ones(Int, n2), rand(rng, 0:1, n2))
            yi = rand(rng, 0:1, n2)
            @test length(coef(estimate_probit(yi, Xi))) == 2

            rng = Xoshiro(7008)
            n3 = 200
            X3 = hcat(ones(n3), randn(rng, n3))
            y3 = Float64.(rand(rng, n3) .< Distributions.cdf.(Distributions.Normal(), X3 * [0.0, 0.8]))
            m3 = estimate_probit(y3, X3)
            output = sprint(show, m3)
            @test occursin("Probit Regression", output)
            @test occursin("Pseudo R² (McFadden)", output)
            @test sprint(io -> refs(io, m3)) isa String
        end
    end

    # =========================================================================
    # T089 (#188): Perfect Separation Warning & GLM Weighted Leverage HC2/HC3
    # =========================================================================

    @testset "T089: separation warning & GLM weighted leverage" begin

        @testset "M-27: perfect separation warning (logit + probit)" begin
            n = 60
            x = vcat(range(-2.0, -0.1; length=30), range(0.1, 2.0; length=30))
            y = Float64.(x .> 0)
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

        @testset "M-32: GLM weighted leverage for HC2/HC3" begin
            rng = Xoshiro(18803)
            n = 200
            x = randn(rng, n)
            X = hcat(ones(n), x)
            p = 1.0 ./ (1.0 .+ exp.(-(0.3 .+ 0.9 .* x)))
            y = Float64.(rand(rng, n) .< p)

            m = estimate_logit(y, X; cov_type = :hc2)
            mu = m.fitted
            w = mu .* (1 .- mu)
            info_inv = MacroEconometricModels.robust_inv(X' * Diagonal(w) * X)

            # Trace identity: GLM hat H = W^{1/2}X(X'WX)^{-1}X'W^{1/2} has trace k
            h_w = MacroEconometricModels._hat_diag(X, Matrix(info_inv); weights = w)
            @test sum(h_w) ≈ 2.0 atol = 1e-8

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

            score_resid = y .- mu
            for ct in (:hc2, :hc3)
                m_ct = estimate_logit(y, X; cov_type = ct)
                V_old = MacroEconometricModels._reg_vcov(X, score_resid, ct, Matrix(info_inv))
                V_new = MacroEconometricModels._reg_vcov(X, score_resid, ct, Matrix(info_inv); weights = w)
                @test m_ct.vcov_mat ≈ V_new rtol = 1e-10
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

    # =========================================================================
    # Classification Table
    # =========================================================================

    @testset "Classification Table" begin

        @testset "Classification table — logit" begin
            rng = Xoshiro(9004)
            n = 500
            X = hcat(ones(n), randn(rng, n, 2))
            beta_true = [0.0, 2.0, -1.5]
            p = 1.0 ./ (1.0 .+ exp.(-X * beta_true))
            y = Float64.(rand(rng, n) .< p)

            m = estimate_logit(y, X)
            ct = classification_table(m)

            for key in ("confusion", "accuracy", "sensitivity", "specificity",
                        "precision", "f1_score", "n", "threshold")
                @test haskey(ct, key)
            end
            @test size(ct["confusion"]) == (2, 2)
            @test 0 <= ct["accuracy"] <= 1
            @test 0 <= ct["sensitivity"] <= 1
            @test 0 <= ct["specificity"] <= 1
            @test 0 <= ct["precision"] <= 1
            @test 0 <= ct["f1_score"] <= 1
            @test ct["n"] == n
            @test sum(ct["confusion"]) ≈ n

            conf = ct["confusion"]
            tn, fp, fn, tp = conf[1, 1], conf[1, 2], conf[2, 1], conf[2, 2]
            @test ct["accuracy"] ≈ (tp + tn) / n
            @test ct["accuracy"] > 0.6
        end

        @testset "Classification table — probit" begin
            rng = Xoshiro(9005)
            n = 500
            X = hcat(ones(n), randn(rng, n, 2))
            p = Distributions.cdf.(Distributions.Normal(), X * [0.0, 1.5, -1.0])
            y = Float64.(rand(rng, n) .< p)

            m = estimate_probit(y, X)
            ct = classification_table(m)
            @test size(ct["confusion"]) == (2, 2)
            @test sum(ct["confusion"]) ≈ n
            @test 0 <= ct["accuracy"] <= 1
            @test ct["accuracy"] > 0.6
        end

        @testset "Classification table — custom threshold, strong signal, F1" begin
            rng = Xoshiro(9006)
            n = 300
            X = hcat(ones(n), randn(rng, n))
            y = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.0])))
            m = estimate_logit(y, X)

            ct_50 = classification_table(m; threshold=0.5)
            ct_30 = classification_table(m; threshold=0.3)
            ct_70 = classification_table(m; threshold=0.7)
            @test ct_30["sensitivity"] >= ct_50["sensitivity"]
            @test ct_70["specificity"] >= ct_50["specificity"]
            @test ct_50["threshold"] == 0.5
            @test ct_30["threshold"] ≈ 0.3

            # Strong signal -> high accuracy
            rng = Xoshiro(9007)
            n2 = 200
            X2 = hcat(ones(n2), randn(rng, n2))
            y2 = Float64.(rand(rng, n2) .< 1.0 ./ (1.0 .+ exp.(-X2 * [0.0, 10.0])))
            @test classification_table(estimate_logit(y2, X2))["accuracy"] > 0.85

            # F1 score consistency
            rng = Xoshiro(9008)
            n3 = 400
            X3 = hcat(ones(n3), randn(rng, n3, 2))
            y3 = Float64.(rand(rng, n3) .< 1.0 ./ (1.0 .+ exp.(-X3 * [0.0, 1.5, -1.0])))
            ct3 = classification_table(estimate_logit(y3, X3))
            prec = ct3["precision"]
            recall = ct3["sensitivity"]
            if prec + recall > 0
                @test ct3["f1_score"] ≈ 2 * prec * recall / (prec + recall)
            end
        end
    end

    # =========================================================================
    # Predict & CrossSectionData Dispatches
    # =========================================================================

    @testset "Logit and Probit predict dispatches" begin
        rng = Xoshiro(10003)
        n = 500
        X = hcat(ones(n), randn(rng, n, 2))
        y_l = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-X * [0.0, 1.5, -1.0])))
        ml = estimate_logit(y_l, X)

        @test predict(ml, X) ≈ predict(ml) atol=1e-8
        X_new = hcat(ones(50), randn(rng, 50, 2))
        p_hat = predict(ml, X_new)
        @test length(p_hat) == 50
        @test all(isfinite.(p_hat))
        @test all(0 .< p_hat .< 1)
        @test p_hat ≈ 1.0 ./ (1.0 .+ exp.(-X_new * coef(ml))) atol=1e-10
        @test_throws ArgumentError predict(ml, randn(rng, 10, 5))

        rng = Xoshiro(10005)
        Xp = hcat(ones(n), randn(rng, n, 2))
        d_norm = Distributions.Normal()
        y_p = Float64.(rand(rng, n) .< Distributions.cdf.(d_norm, Xp * [0.0, 1.0, -0.8]))
        mp = estimate_probit(y_p, Xp)

        @test predict(mp, Xp) ≈ predict(mp) atol=1e-8
        Xp_new = hcat(ones(50), randn(rng, 50, 2))
        pp_hat = predict(mp, Xp_new)
        @test length(pp_hat) == 50
        @test all(isfinite.(pp_hat))
        @test all(0 .< pp_hat .< 1)
        @test pp_hat ≈ Distributions.cdf.(d_norm, Xp_new * coef(mp)) atol=1e-10
        @test_throws ArgumentError predict(mp, randn(rng, 10, 5))
    end

    @testset "CrossSectionData Logit/Probit dispatch" begin
        rng = Xoshiro(12002)
        n = 300
        df = DataFrame(x1 = randn(rng, n), x2 = randn(rng, n))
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

    # =========================================================================
    # DIAG-05 (#982) Non-Convergence & RPT-02 (#972) Display Backends
    # =========================================================================

    @testset "DIAG-05 (#982) & RPT-02 (#972) Logit/Probit warnings and display" begin
        rng = Xoshiro(9821)
        n = 120
        X = hcat(ones(n), randn(rng, n, 2))
        p = 1.0 ./ (1.0 .+ exp.(-(0.3 .* X[:, 2] .- 0.2 .* X[:, 3])))
        y_bin = Float64.(rand(rng, n) .< p)

        # Repeated non-convergence calls 1..5 all emit @warn (no maxlog suppression)
        for _ in 1:5
            ml = @test_logs (:warn, r"did not converge") estimate_logit(y_bin, X; max_iter=1)
            @test !ml.converged
            mp = @test_logs (:warn, r"did not converge") estimate_probit(y_bin, X; max_iter=1)
            @test !mp.converged
        end

        # RPT-02 (#972): LR chi2, Wald chi2 under HC1, non-convergence banner (0 @warn)
        rng = Xoshiro(97201)
        n2 = 160
        x1 = randn(rng, n2)
        x2 = randn(rng, n2)
        X2 = hcat(ones(n2), x1, x2)
        yb = Float64.(rand(rng, n2) .< 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.1 .* x1 .- 0.7 .* x2))))

        m_log = estimate_logit(yb, X2; varnames=["const", "x1", "x2"], depvar="inlf")
        @test m_log.depvar == "inlf"
        s_log = sprint(show, m_log)
        @test occursin("inlf", s_log) && occursin("LR χ²(2)", s_log) && occursin("Prob > χ²", s_log)
        @test occursin("Null log-likelihood", s_log) && occursin("Pseudo R² (McFadden)", s_log)
        @test occursin("95% CI Low", sprint(io -> show(io, m_log; conf_level=0.95)))

        m_log_hc = estimate_logit(yb, X2; cov_type=:hc1, depvar="inlf")
        @test occursin("Wald χ²(2)", sprint(show, m_log_hc))

        m_log_nc = @test_logs (:warn, r"did not converge") estimate_logit(yb, X2; max_iter=1, depvar="inlf")
        s_nc = @test_logs min_level=Test.Logging.Warn sprint(show, m_log_nc)
        @test occursin("Warning: Convergence not achieved", s_nc)
        @test occursin("Converged", s_nc) && occursin("No", s_nc)

        m_prob = estimate_probit(yb, X2; varnames=["const", "x1", "x2"], depvar="inlf")
        @test m_prob.depvar == "inlf"
        @test occursin("LR χ²(2)", sprint(show, m_prob))
        @test occursin("95% CI Low", sprint(io -> show(io, m_prob; conf_level=0.95)))

        for be in (:text, :latex, :html)
            with_display_backend(be) do
                @test !isempty(strip(sprint(show, m_log)))
            end
        end
    end

    @testset "RL-M9, RL-H12, RL-M16: IRLS weight sync, line search, & separation specificity" begin
        rng = Xoshiro(11052)
        n = 300
        X = hcat(ones(n), randn(rng, n, 2))
        y = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.0 .* X[:, 2] .- 0.6 .* X[:, 3]))))

        # RL-M9: Even at loose tol=1e-4, vcov(m) uses exact weights at final beta (not stale!)
        m_loose = estimate_logit(y, X; cov_type=:ols, tol=1e-4)
        mu_f = 1.0 ./ (1.0 .+ exp.(-(X * coef(m_loose))))
        w_f = mu_f .* (1.0 .- mu_f)
        V_exact = inv(X' * Diagonal(w_f) * X)
        @test vcov(m_loose) ≈ V_exact rtol=1e-10

        # Non-converged max_iter=1 also returns synchronized fitted & loglik for final beta
        m_nc = @test_logs (:warn, r"did not converge") estimate_logit(y, X; max_iter=1)
        eta_nc = X * coef(m_nc)
        @test m_nc.fitted ≈ 1.0 ./ (1.0 .+ exp.(-eta_nc)) atol=1e-10

        # RL-M16: Strong-signal well-identified probit with tail |η| > 5.5 emits NO false separation @warn
        rng = Xoshiro(11053)
        np = 500
        xp = randn(rng, np)
        xp[1] = 3.2   # ensures |η| > 6 at true beta=[0, 2] while bulk has clear overlap!
        Xp = hcat(ones(np), xp)
        yp = Float64.(rand(rng, np) .< Distributions.cdf.(Distributions.Normal(), Xp * [0.0, 2.0]))
        mp_strong = @test_logs min_level=Test.Logging.Warn estimate_probit(yp, Xp)
        @test mp_strong.converged
        @test isapprox(coef(mp_strong)[2], 2.0; atol=0.4)

        # EMP-129: constant y (all 1s / all 0s) triggers separation warning & converged == false
        Xc = hcat(ones(80), randn(rng, 80))
        for y_const in (ones(80), zeros(80))
            ml_c = @test_logs (:warn, r"separation") estimate_logit(y_const, Xc)
            @test !ml_c.converged
            mp_c = @test_logs (:warn, r"separation") estimate_probit(y_const, Xc)
            @test !mp_c.converged
        end
    end

end
