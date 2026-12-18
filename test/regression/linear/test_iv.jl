# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra, Statistics, Random, Distributions, DataFrames

@testset "IV/2SLS Estimation" begin

    @testset "show method with IV fields" begin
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
            randn(rng, n, 3), [2], 15.0, 2.5, 0.3,
            nothing, nothing, nothing, nothing, nothing, fill(false, k), "y"
        )

        io = IOBuffer()
        show(io, m)
        output = String(take!(io))
        @test occursin("IV/2SLS", output)
        @test occursin("First-stage F", output)
    end

    @testset "2SLS recovers true beta better than OLS" begin
        rng = Xoshiro(5001)
        n = 1000
        beta_true = [1.0, 2.0]

        z1 = randn(rng, n)
        z2 = randn(rng, n)
        v = randn(rng, n)
        u = 0.8 * v + 0.6 * randn(rng, n)
        x_endog = 0.5 * z1 + 0.4 * z2 + v
        y = beta_true[1] .+ beta_true[2] .* x_endog .+ u

        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        m_ols = estimate_reg(y, X)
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
        w = randn(rng, n)
        v = randn(rng, n)
        u = 0.5 * v + randn(rng, n)
        x_endog = 1.5 * w + 0.6 * z1 + 0.5 * z2 + v
        y = 1.0 .+ 2.0 * x_endog .+ 0.8 * w .+ u
        X = hcat(ones(n), w, x_endog)
        Z = hcat(ones(n), w, z1, z2)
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
        @test F_overall_old > m.first_stage_f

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

        # Stock-Yogo 10% maximal-size critical value: 1 endogenous, q = 2 excluded => 19.93.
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
        u = randn(rng, n) .* (1.0 .+ 2.0 .* abs.(z1))
        x_endog = 0.6 .* z1 .+ 0.5 .* z2 .+ v
        y = 1.0 .+ 1.5 .* x_endog .+ u
        X = hcat(ones(n), x_endog)
        Z = hcat(ones(n), z1, z2)

        m_r = estimate_iv(y, X, Z; endogenous=[2], cov_type=:hc1)
        m_o = estimate_iv(y, X, Z; endogenous=[2], cov_type=:ols)

        # Robust Hansen J differs from classical Sargan under heteroskedasticity
        @test m_r.sargan_stat != m_o.sargan_stat
        # Exact reproduction of 2-step efficient GMM Hansen J:
        # W = (Z'diag(e_2sls²)Z)⁻¹, β_gmm = (X'Z W Z'X)⁻¹ X'Z W Z'y, J = g(β_gmm)' W g(β_gmm)
        e1 = residuals(m_r)
        W_hat = inv(Z' * Diagonal(e1 .^ 2) * Z)
        beta_gmm = (X' * Z * W_hat * Z' * X) \ (X' * Z * W_hat * Z' * y)
        g_gmm = Z' * (y .- X * beta_gmm)
        Jref = dot(g_gmm, W_hat * g_gmm)
        @test isapprox(m_r.sargan_stat, Jref; atol=1e-8)
        # Efficient GMM minimizes g'Wg, so J_gmm <= naive 2SLS-residual quadratic form
        g1 = Z' * e1
        @test m_r.sargan_stat <= dot(g1, W_hat * g1) + 1e-10
        @test 0.0 <= m_r.sargan_pval <= 1.0
        @test m_r.sargan_pval > 0.05

        # Homoskedastic collapse: e_i² == const => HC0 Hansen J == classical Sargan
        e_const = ifelse.(rand(rng, n) .< 0.5, -1.0, 1.0)
        j_ols = MacroEconometricModels._sargan_test(e_const, Z, 1, 2, :ols)[1]
        j_hc0 = MacroEconometricModels._sargan_test(e_const, Z, 1, 2, :hc0)[1]
        @test isapprox(j_ols, j_hc0; atol=1e-8)

        # Exactly-identified => (nothing, nothing) even under robust cov_type
        m_x = estimate_iv(y, X, hcat(ones(n), z1); endogenous=[2], cov_type=:hc1)
        @test m_x.sargan_stat === nothing
        @test m_x.sargan_pval === nothing
    end

    @testset "RL-C3: Robust Hansen J null size calibration under heteroskedasticity" begin
        rng = Xoshiro(11033)
        R_mc = 100
        n_mc = 400
        j_stats = Vector{Float64}(undef, R_mc)
        rej_5pct = 0
        for r in 1:R_mc
            z1 = randn(rng, n_mc); z2 = randn(rng, n_mc)
            v = randn(rng, n_mc)
            # Strong heteroskedasticity in z1 (where naive 2SLS-residual J over-rejected 65%!)
            sig_i = 0.5 .+ 3.0 .* (z1 .^ 2)
            u = sig_i .* (0.5 .* v .+ sqrt(0.75) .* randn(rng, n_mc))
            x_e = 0.8 .* z1 .+ 0.7 .* z2 .+ v
            y_mc = 1.0 .+ 2.0 .* x_e .+ u
            X_mc = hcat(ones(n_mc), x_e)
            Z_mc = hcat(ones(n_mc), z1, z2)
            m_mc = estimate_iv(y_mc, X_mc, Z_mc; endogenous=[2], cov_type=:hc0)
            j_stats[r] = m_mc.sargan_stat
            rej_5pct += (m_mc.sargan_pval < 0.05)
        end
        emp_size = rej_5pct / R_mc
        @test 0.0 <= emp_size <= 0.14          # Nominal 5% (vs 65.5% before RL-C3 fix)
        @test 0.5 <= mean(j_stats) <= 1.7      # Theoretical E[χ²(1)] = 1.0

        # RL-M1: IV F-test is invariant to intercept column position
        z1 = randn(rng, 200); z2 = randn(rng, 200)
        x_e = 0.8 .* z1 .+ 0.6 .* z2 .+ randn(rng, 200)
        y_p = 1.0 .+ 2.0 .* x_e .+ randn(rng, 200)
        m_c1 = estimate_iv(y_p, hcat(ones(200), x_e), hcat(ones(200), z1, z2); endogenous=[2])
        m_c2 = estimate_iv(y_p, hcat(x_e, ones(200)), hcat(z1, z2, ones(200)); endogenous=[1])
        @test m_c1.f_stat ≈ m_c2.f_stat rtol=1e-10
        @test m_c1.f_pval ≈ m_c2.f_pval atol=1e-10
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
        Z = hcat(ones(n))
        y = randn(rng, n)

        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=[2])

        Z2 = hcat(ones(n), randn(rng, n))
        @test_throws ArgumentError estimate_iv(y, X, Z2; endogenous=Int[])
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

    @testset "IV — non-MLE loglik/AIC/BIC are NaN and omitted in show (D6)" begin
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
        @test isnan(loglikelihood(m))
        @test isnan(aic(m))
        @test isnan(bic(m))
        out = sprint(show, m)
        @test !occursin("Log-likelihood", out)
        @test !occursin("AIC / BIC", out)
    end

    @testset "IV via CrossSectionData and RPT-02 display" begin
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

        # RPT-02 (#972): CrossSectionData IV depvar propagation & full IV display header
        rng = Xoshiro(97201)
        n2 = 160
        x1 = randn(rng, n2)
        z1 = randn(rng, n2); z2 = randn(rng, n2)
        x_end = 0.7 .* z1 .+ 0.4 .* z2 .+ 0.3 .* randn(rng, n2)
        df_iv = DataFrame(lwage=1.0 .+ 1.2 .* x_end .+ 0.3 .* randn(rng, n2),
                          x_end=x_end, educ=x1, z1=z1, z2=z2)
        d_iv = CrossSectionData(df_iv)
        m_iv_cs = estimate_iv(d_iv, :lwage, [:educ], [:x_end], [:z1, :z2])
        @test m_iv_cs.depvar == "lwage"
        s_iv = sprint(show, m_iv_cs)
        @test occursin("lwage", s_iv)
        @test occursin("First-stage F", s_iv)
        @test occursin("Hansen J p", s_iv)
        @test !occursin("Sargan/Hansen", s_iv)
        @test occursin("Cragg-Donald F", s_iv)
        @test occursin("Kleibergen-Paap F", s_iv)

        m_iv_ols = estimate_iv(d_iv, :lwage, [:educ], [:x_end], [:z1, :z2]; cov_type=:ols)
        s_iv_ols = sprint(show, m_iv_ols)
        @test occursin("Sargan p", s_iv_ols)
        @test !occursin("Hansen J", s_iv_ols)
    end

    @testset "DIAG-03 (#980) IV rank check & DIAG-05 (#982) weak-IV warning" begin
        rng = Xoshiro(9801)
        n = 80
        d1 = randn(rng, n)
        d2 = randn(rng, n)
        y = 1.5 .+ 2.0 .* d1 .- 1.0 .* d2 .+ 0.3 .* randn(rng, n)
        z1 = randn(rng, n)
        x_end1 = 0.8 .* z1 .+ randn(rng, n)
        x_end2 = randn(rng, n)

        X_iv1 = hcat(ones(n), d1, x_end1)
        Z_zero = hcat(ones(n), d1, zeros(n))
        @test_throws IdentificationError estimate_iv(y, X_iv1, Z_zero; endogenous=[3])

        X_iv2 = hcat(ones(n), d1, x_end1, x_end2)
        Z_dup = hcat(ones(n), d1, z1, 2.0 .* z1)
        @test_throws IdentificationError estimate_iv(y, X_iv2, Z_dup; endogenous=[3, 4])

        # Weak IV (Z uncorrelated with X_endog) triggers weak-IV @warn
        rng = Xoshiro(9821)
        nw = 120
        x_end = randn(rng, nw)
        z_uncorr = randn(rng, nw)
        X_w = hcat(ones(nw), x_end)
        Z_w = hcat(ones(nw), z_uncorr)
        y_w = 1.0 .+ 2.0 .* x_end .+ randn(rng, nw)
        m_w = @test_logs (:warn, r"weak instruments"i) estimate_iv(y_w, X_w, Z_w; endogenous=[2])
        @test m_w.first_stage_f < 10.0
    end

    @testset "AUD-W2: IV cluster SEs, Hansen J, KP F, matrix-free I1, n > m guard" begin
        rng = Xoshiro(110901)
        G = 25
        n_per = 12
        n = G * n_per
        cl = repeat(1:G, inner=n_per)
        z_cl = repeat(randn(rng, G), inner=n_per)
        z1 = 0.8 .* z_cl .+ 0.6 .* randn(rng, n)
        z2 = randn(rng, n)
        g_shock = repeat(randn(rng, G), inner=n_per)
        v = 0.5 .* g_shock .+ randn(rng, n)
        u = 0.6 .* v .+ 1.2 .* g_shock .+ randn(rng, n)
        x_e = 0.8 .* z1 .+ 0.6 .* z2 .+ v
        y = 1.0 .+ 2.0 .* x_e .+ u
        X = hcat(ones(n), x_e)
        Z = hcat(ones(n), z1, z2)

        m_cl = estimate_iv(y, X, Z; endogenous=[2], cov_type=:cluster, clusters=cl)
        m_hc1 = estimate_iv(y, X, Z; endogenous=[2], cov_type=:hc1)
        @test m_cl.cov_type === :cluster
        @test coef(m_cl) ≈ coef(m_hc1) atol=1e-12

        # Exact hand-computed cluster-robust 2SLS sandwich & cluster F-test (df2 = G - 1)
        X_hat = Z * (inv(Z' * Z) * (Z' * X))
        XhXinv = inv(X_hat' * X_hat)
        e = y .- X * coef(m_cl)
        B_cl = zeros(2, 2)
        for g in 1:G
            idx = findall(==(g), cl)
            sg = X_hat[idx, :]' * e[idx]
            B_cl .+= sg * sg'
        end
        B_cl .*= (G / (G - 1)) * ((n - 1) / (n - 2))
        V_cl_hand = XhXinv * B_cl * XhXinv
        @test vcov(m_cl) ≈ V_cl_hand rtol=1e-10
        @test stderror(m_cl)[2] > stderror(m_hc1)[2]
        f_hand = coef(m_cl)[2]^2 / V_cl_hand[2, 2]
        @test m_cl.f_stat ≈ f_hand rtol=1e-10
        @test m_cl.f_pval ≈ ccdf(FDist(1, G - 1), f_hand) atol=1e-12
        @test m_cl.sargan_stat !== nothing && isfinite(m_cl.sargan_stat) && m_cl.sargan_stat >= 0
        @test m_cl.kleibergen_paap_f !== nothing && isfinite(m_cl.kleibergen_paap_f) && m_cl.kleibergen_paap_f > 0

        # Validation guards: missing clusters, G < 2, and underdetermined n <= m (G5)
        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=[2], cov_type=:cluster)
        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=[2], cov_type=:cluster, clusters=ones(Int, n))
        @test_throws ArgumentError estimate_iv(y[1:3], X[1:3, :], Z[1:3, :]; endogenous=[2])
        @test_throws ArgumentError estimate_iv(y[1:3], X[1:3, :], Z[1:3, :]; endogenous=[2], method=:fuller)

        # I1: Matrix-free O(n m k) projection avoids dense n×n P_Z (~32 MB at n = 2000)
        rng = Xoshiro(110902)
        n_big = 2000
        z1b = randn(rng, n_big); z2b = randn(rng, n_big); x2b = randn(rng, n_big)
        vb = randn(rng, n_big)
        xeb = 0.7 .* z1b .+ 0.5 .* z2b .+ vb
        yb = 1.0 .+ 1.5 .* xeb .- 0.5 .* x2b .+ 0.4 .* vb .+ randn(rng, n_big)
        Xb = hcat(ones(n_big), x2b, xeb)
        Zb = hcat(ones(n_big), x2b, z1b, z2b)
        # Warm up once then measure allocations
        m_big = estimate_iv(yb, Xb, Zb; endogenous=[3], cov_type=:hc1)
        alloc_bytes = @allocated estimate_iv(yb, Xb, Zb; endogenous=[3], cov_type=:hc1)
        @test alloc_bytes < 10_000_000   # Dense n×n P_Z alone would exceed 32 MB
        Xh_ref = Zb * (inv(Zb' * Zb) * (Zb' * Xb))
        @test coef(m_big) ≈ (Xh_ref' * Xh_ref) \ (Xh_ref' * yb) rtol=1e-10
    end

end
