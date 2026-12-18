# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using StatsAPI
using LinearAlgebra
using Statistics
using DataFrames
using Random

@testset "Core VAR & Estimation" begin
    # Non-diagonal A + non-identity B0 (DGP-02 #791): identification schemes
    # face genuine dynamics and shock correlation. (The BQ triangularity
    # check below holds by estimator construction on any data.)
    rng = Xoshiro(12345)  # DGP-02: explicit rng

    # 1. Generate Synthetic Data
    T = 200
    n = 2
    p = 1

    d = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T)
    Y = d.Y

    # 2. Estimate
    model = estimate_var(Y, p)

    # 6. Identification (Cholesky)
    Q_chol_id = identify_cholesky(model)
    @test Q_chol_id ≈ I(n)
    L = cholesky_factor(model)
    @test istriu(L')

    # 7. Sign Restrictions
    # We want to identify a "positive shock" to variable 1
    # Restriction: Response of Var 1 to Shock 1 at h=0 is positive (> 0)

    horizon = 10
    check_func(irf) = irf[1, 1, 1] > 0

    Q_sign, irf_sign = identify_sign(model, check_func, horizon)
    @test irf_sign[1, 1, 1] > 0
    @test isapprox(Q_sign * Q_sign', I(n), atol=1e-10) # Q is orthogonal

    # 8. Narrative Restrictions
    # Assume we know that at t=5, the shock 1 was positive.
    narrative_check(shocks) = shocks[5, 1] > 0

    Q_nar, irf_nar, shocks_nar = identify_narrative(model, check_func, narrative_check, horizon)
    @test irf_nar[1, 1, 1] > 0
    @test shocks_nar[5, 1] > 0

    # 9. Long Run Identification (Blanchard-Quah)
    Q_lr = identify_long_run(model)
    @test isapprox(Q_lr * Q_lr', I(n), atol=1e-10)

    B = model.B
    A_sum = zeros(n, n)
    for i in 1:p
        start_row = 1 + (i - 1) * n + 1
        end_row = 1 + i * n
        A_sum += B[start_row:end_row, :]'
    end
    inv_lag = inv(I(n) - A_sum)
    L_chol = cholesky_factor(model)
    P = L_chol * Q_lr
    LR_Matrix = inv_lag * P

    # Check lower triangularity of LR_Matrix
    @test abs(LR_Matrix[1, 2]) < 1e-8 # Upper right element should be 0

    @testset "Higher Order Lag (VAR(12))" begin
        T_large = 2000
        n = 2
        p = 12

        Y = zeros(T_large, n)

        A1 = [0.4 0.0; 0.0 0.4]
        A12 = [0.2 0.0; 0.0 0.2]
        Sigma_true = [1.0 0.0; 0.0 1.0]

        rng = Xoshiro(42) # Ensure reproducibility (DGP-02: explicit rng)
        for t in p+1:T_large
            u = randn(rng, n)
            Y[t, :] = A1 * Y[t-1, :] + A12 * Y[t-12, :] + u
        end

        model = estimate_var(Y, p)

        # B structure: [Intercept; A_1'; A_2'; ... A_p']
        @test norm(model.B[1, :]) < 0.2

        est_A1 = model.B[2:3, :]'
        @test isapprox(est_A1, A1, atol=0.1)

        est_A12 = model.B[end-1:end, :]'
        @test isapprox(est_A12, A12, atol=0.1)

        est_A6 = model.B[12:13, :]'
        @test norm(est_A6) < 0.1

        @test isapprox(model.Sigma, Sigma_true, atol=0.1)
    end

    @testset "Reproducibility" begin
        rng = Xoshiro(99999)  # DGP-02: explicit rng
        Y1 = zeros(100, 2)
        for t in 2:100
            Y1[t, :] = 0.5 * Y1[t-1, :] + randn(rng, 2)
        end
        model1 = estimate_var(Y1, 1)

        rng = Xoshiro(99999)  # DGP-02: explicit rng
        Y2 = zeros(100, 2)
        for t in 2:100
            Y2[t, :] = 0.5 * Y2[t-1, :] + randn(rng, 2)
        end
        model2 = estimate_var(Y2, 1)

        @test model1.B ≈ model2.B
        @test model1.Sigma ≈ model2.Sigma
        @test model1.U ≈ model2.U
    end

    @testset "Stability Check" begin
        rng = Xoshiro(11111)  # DGP-02: explicit rng
        T_stab = 200
        n_stab = 2
        p_stab = 1

        Y_stable = zeros(T_stab, n_stab)
        A_stable = [0.3 0.1; 0.1 0.3]  # All eigenvalues < 1
        for t in 2:T_stab
            Y_stable[t, :] = A_stable * Y_stable[t-1, :] + randn(rng, n_stab)
        end
        model_stable = estimate_var(Y_stable, p_stab)

        F = companion_matrix(model_stable.B, n_stab, p_stab)
        eigenvalues = eigvals(F)
        @test maximum(abs.(eigenvalues)) < 1.0  # Stable
    end

    @testset "Numerical Stability - Near-Collinear Data" begin
        rng = Xoshiro(22222)  # DGP-02: explicit rng
        T_nc = 200
        n_nc = 3

        Y_nc = randn(rng, T_nc, n_nc)
        Y_nc[:, 3] = Y_nc[:, 1] + 0.01 * randn(rng, T_nc)  # Variable 3 ≈ Variable 1

        model_nc = estimate_var(Y_nc, 1)
        @test model_nc isa VARModel
        # T159: OLS fits at least as well as the equation means — exact even when
        # near-singular X'X sends individual coefficients to ±8.
        @test sum(abs2, model_nc.U) <= sum(abs2, Y_nc[2:end, :] .- mean(Y_nc[2:end, :]; dims=1))
        # T159: near-unit correlation survives in second moments (observed diffs 4e-4/7e-4).
        @test model_nc.Sigma[1, 3] ≈ model_nc.Sigma[1, 1] rtol = 0.01
        @test model_nc.Sigma[3, 3] ≈ model_nc.Sigma[1, 1] rtol = 0.01
    end

    @testset "Basic Edge Cases" begin
        rng = Xoshiro(33333)  # DGP-02: explicit rng

        # Single variable VAR
        Y_single = randn(rng, 100, 1)
        model_single = estimate_var(Y_single, 1)
        @test size(model_single.B) == (2, 1)  # intercept + 1 lag
        @test size(model_single.Sigma) == (1, 1)

        # Minimum viable sample size (T just larger than p*n + 1)
        n_min = 2
        p_min = 2
        T_min = p_min * n_min + 10
        Y_min = randn(rng, T_min, n_min)
        model_min = estimate_var(Y_min, p_min)
        @test model_min isa VARModel

        # VAR(1) - simplest case
        Y_var1 = randn(rng, 50, 2)
        model_var1 = estimate_var(Y_var1, 1)
        @test model_var1.p == 1
    end

    @testset "Orthogonality of Q Matrices" begin
        rng = Xoshiro(44444)  # DGP-02: explicit rng
        T_q = 150
        n_q = 3
        Y_q = randn(rng, T_q, n_q)
        model_q = estimate_var(Y_q, 1)

        Q_chol = I(n_q)
        @test norm(Q_chol' * Q_chol - I(n_q)) < 1e-10

        check_func_q(irf) = irf[1, 1, 1] > 0
        Q_sign_q, _ = identify_sign(model_q, check_func_q, 5)
        @test norm(Q_sign_q' * Q_sign_q - I(n_q)) < 1e-10
        @test norm(Q_sign_q * Q_sign_q' - I(n_q)) < 1e-10

        for j in 1:n_q
            @test abs(norm(Q_sign_q[:, j]) - 1.0) < 1e-10
        end
    end

    @testset "Input Validation" begin
        rng = Xoshiro(55555)  # DGP-02: explicit rng
        Y_val = randn(rng, 100, 2)

        @test_throws Exception estimate_var(Y_val, 0)

        @test_throws ArgumentError estimate_var(Y_val, 40)

        model_large_p = estimate_var(Y_val, 32)
        @test model_large_p isa VARModel

        @test_throws Exception estimate_var(zeros(0, 2), 1)
    end

    @testset "VARModel Variable Names" begin
        rng = Xoshiro(42)  # DGP-02: explicit rng
        Y = randn(rng, 100, 3)

        m1 = estimate_var(Y, 2)
        @test m1.varnames == ["y1", "y2", "y3"]

        m2 = estimate_var(Y, 2; varnames=["GDP", "CPI", "FFR"])
        @test m2.varnames == ["GDP", "CPI", "FFR"]

        irf_result = irf(m2, 10)
        @test irf_result.variables == ["GDP", "CPI", "FFR"]
        @test irf_result.shocks == ["GDP", "CPI", "FFR"]

        fevd_result = fevd(m2, 10)
        @test !any(isnan, fevd_result.proportions)
    end

    @testset "VAR forecast parameter uncertainty (#208)" begin
        rng = Random.Xoshiro(2208)
        n = 2
        Atrue = [0.5 0.1; 0.0 0.4]
        Lσ = cholesky([1.0 0.2; 0.2 1.0]).L
        Tn = 60
        Y = zeros(Tn, n)
        for t in 2:Tn
            Y[t, :] = Atrue * Y[t-1, :] + Lσ * randn(rng, n)
        end
        m = estimate_var(Y, 1)
        H = 6
        A1 = MacroEconometricModels.extract_ar_coefficients(m.B, n, 1)[1]

        # :analytic exact MSE cross-check (Lütkepohl §3.5; VAR(1) ⇒ Φ_i = A^i)
        z90 = 1.6448536269514722          # quantile(Normal(), 0.95)
        fa = forecast(m, H; ci_method=:analytic, conf_level=0.90)
        @test fa.ci_method == :analytic
        @test point_forecast(fa) === fa.forecast
        @test lower_bound(fa) === fa.ci_lower
        @test upper_bound(fa) === fa.ci_upper
        @test forecast_horizon(fa) == fa.horizon == H
        mse = copy(m.Sigma); Φ = Matrix{Float64}(I, n, n)
        for hi in 1:H
            if hi > 1
                Φ = A1 * Φ                 # Φ = A^{hi-1}
                mse = mse .+ Φ * m.Sigma * Φ'
            end
            for j in 1:n
                hw = z90 * sqrt(mse[j, j])
                @test isapprox(fa.ci_upper[hi, j] - fa.forecast[hi, j], hw; rtol=1e-10)
                @test isapprox(fa.forecast[hi, j] - fa.ci_lower[hi, j], hw; rtol=1e-10)
            end
        end
        for j in 1:n
            @test isapprox(fa.ci_upper[1, j] - fa.forecast[1, j], z90 * sqrt(m.Sigma[j, j]); rtol=1e-10)
        end

        # bootstrap-B reproducibility under a fixed rng
        fb1 = forecast(m, H; ci_method=:bootstrap, n_boot=800, rng=Random.Xoshiro(7))
        fb2 = forecast(m, H; ci_method=:bootstrap, n_boot=800, rng=Random.Xoshiro(7))
        @test fb1.ci_lower == fb2.ci_lower
        @test fb1.ci_upper == fb2.ci_upper

        # bootstrap-B adds coefficient uncertainty ⇒ wider than innovation-only analytic
        fa95 = forecast(m, H; ci_method=:analytic)
        fb95 = forecast(m, H; ci_method=:bootstrap, n_boot=4000, rng=Random.Xoshiro(11))
        @test sum(fb95.ci_upper .- fb95.ci_lower) > sum(fa95.ci_upper .- fa95.ci_lower)

        # stationary_only, :none, and validation
        fs = forecast(m, H; ci_method=:bootstrap, n_boot=300, stationary_only=true,
                      rng=Random.Xoshiro(3))
        @test all(fs.ci_upper .>= fs.ci_lower)
        fn = forecast(m, 3; ci_method=:none)
        @test all(fn.ci_lower .== 0) && all(fn.ci_upper .== 0)
        @test_throws ArgumentError forecast(m, 3; ci_method=:bogus)
    end

    @testset "RPT-03 VAR dates propagation, conf_level forwarding, and canonical labels" begin
        rng = Xoshiro(9731)
        A_var = [0.5 0.1; 0.0 0.4]
        Y = zeros(80, 2)
        for t in 2:80
            Y[t, :] = A_var * Y[t - 1, :] + 0.3 .* randn(rng, 2)
        end
        dates_vec = ["$(2000 + div(t - 1, 4))Q$(mod1(t, 4))" for t in 1:80]
        ts = TimeSeriesData(Y; varnames=["GDP", "INF"], dates=dates_vec)
        m = estimate_var(ts, 2)
        @test m.dates == dates_vec
        s_show = sprint(show, m)
        @test occursin("VAR(2) Model", s_show)
        @test occursin("Sample (adjusted)", s_show)
        @test occursin("2000Q3 – 2019Q4", s_show)

        hd = historical_decomposition(m)
        @test hd.dates == dates_vec[3:end]
        s_hd = sprint(show, hd)
        @test occursin("2000Q3 – 2019Q4", s_hd)

        hd_10 = historical_decomposition(m, 10)
        @test hd_10.T_eff == 10
        @test hd_10.dates == dates_vec[(end - 9):end]

        rpt90 = sprint(io -> report(io, m; conf_level=0.90))
        @test occursin("90% CI Low", rpt90)
        @test occursin("90% CI High", rpt90)
        @test occursin("S.E. of eq. (dfk)", rpt90)
        @test occursin("Log-likelihood", rpt90)
        @test occursin("L1.GDP", rpt90)
        @test occursin("2000Q3 – 2019Q4", rpt90)

        fc = forecast(m, 4; ci_method=:analytic, conf_level=0.90)
        s_fc = sprint(show, fc)
        @test occursin("90% Lower", s_fc)
        @test occursin("90% Upper", s_fc)

        @test "L1.GDP" in MacroEconometricModels._coef_nt(m).term
    end
end

@testset "VAR predict in-place history ring (#210 box C)" begin
    rng = Random.Xoshiro(7)
    n, p, Tn = 3, 2, 120
    A1 = [0.4 0.1 0.0; 0.0 0.3 0.1; 0.1 0.0 0.2]
    Y = zeros(Tn, n)
    for t in 3:Tn
        Y[t, :] = A1 * Y[t-1, :] .+ 0.5 .* A1 * Y[t-2, :] .+ randn(rng, n)
    end
    model = estimate_var(Y, p)
    steps = 15
    fc = predict(model, steps)

    # naive vcat reference (pre-refactor algorithm)
    B = model.B
    A = MacroEconometricModels.extract_ar_coefficients(B, n, p)
    intercept = B[1, :]
    hist = copy(model.Y[(end-p+1):end, :])
    ref = Matrix{Float64}(undef, steps, n)
    for h in 1:steps
        y_hat = copy(intercept)
        for lag in 1:p
            y_hat .+= A[lag] * hist[end-lag+1, :]
        end
        ref[h, :] = y_hat
        hist = vcat(hist[2:end, :], y_hat')
    end

    @test fc == ref              # bit-identical to the vcat recursion
end

@testset "StatsAPI Compatibility" begin
    rng = Xoshiro(42)
    T, n, p = 100, 2, 1
    Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.5], B0=[0.1 0.0; 0.05 0.1],
                c=[0.1, 0.1], T=T).Y

    model = StatsAPI.fit(VARModel, Y, p)

    @test StatsAPI.coef(model) isa Matrix
    @test StatsAPI.residuals(model) isa Matrix
    @test size(StatsAPI.coef(model)) == (1 + n * p, n)

    @test StatsAPI.nobs(model) == T
    @test StatsAPI.dof(model) == (1 + n * p) * n

    V = StatsAPI.vcov(model)
    @test size(V) == ((1 + n * p) * n, (1 + n * p) * n)
    @test issymmetric(V) || norm(V - V') < 1e-10

    y_hat = StatsAPI.predict(model)
    @test size(y_hat) == (T - p, n)
    @test maximum(abs, y_hat .- (Y[(p + 1):end, :] .- model.U)) < 1e-12

    steps = 5
    y_fcast = StatsAPI.predict(model, steps)
    @test size(y_fcast) == (steps, n)
    @test maximum(abs, vec(y_fcast[1:1, :]) .- vec([1.0 Y[end, 1] Y[end, 2]] * model.B)) < 1e-12

    ll = StatsAPI.loglikelihood(model)
    @test ll isa Float64
    @test ll ≈ -((T - p) * n / 2) * log(2pi) - ((T - p) / 2) * logdet(model.Sigma) - (T - p) * n / 2 atol = 1e-8

    se = StatsAPI.stderror(model)
    @test length(se) == length(vec(StatsAPI.coef(model)))
    @test all(se .> 0)
    @test se ≈ sqrt.(diag(V)) rtol = 1e-12

    ci = StatsAPI.confint(model; level=0.95)
    @test size(ci) == (length(se), 2)
    @test all(ci[:, 1] .< ci[:, 2])

    ci_widths = ci[:, 2] - ci[:, 1]
    @test all(ci_widths .> 0)
    @test all(ci_widths .< 10)

    # F-01 regression: vcov/stderror must use dof-adjusted residual covariance
    _, Xd = MacroEconometricModels.construct_var_matrices(model.Y, model.p)
    Teff, kk = size(Xd, 1), size(Xd, 2)
    XtXi = MacroEconometricModels.robust_inv(Xd' * Xd)
    V_dof = kron((model.U' * model.U) / (Teff - kk), XtXi)
    @test isapprox(StatsAPI.vcov(model), V_dof; rtol=1e-10)
    se_ml = sqrt.(diag(kron((model.U' * model.U) / Teff, XtXi)))
    @test all(StatsAPI.stderror(model) .> se_ml)
    @test isapprox(StatsAPI.stderror(model) ./ se_ml, fill(sqrt(Teff / (Teff - kk)), length(se_ml)); rtol=1e-10)

    @test StatsAPI.islinear(model)
end

@testset "StatsAPI r2 for VARModel" begin
    rng = Xoshiro(123)
    T, n, p = 10000, 2, 1
    A_ref = [0.5 0.1; 0.0 0.5]
    B0_ref = [0.3 0.0; 0.1 0.2]
    sim = dgp_var(rng; A=A_ref, B0=B0_ref, T=T)
    model = estimate_var(sim.Y, p)

    r2_val = StatsAPI.r2(model)
    @test r2_val isa AbstractVector
    @test length(r2_val) == n
    @test all(x -> 0 <= x <= 1, r2_val)

    G0 = true_lyapunov_gamma0(Matrix(A_ref), sim.Sigma)
    r2_pop = [1 - sim.Sigma[i, i] / G0[i, i] for i in 1:n]
    @test r2_val ≈ r2_pop atol = 0.05
end

@testset "VAR Edge Cases" begin
    rng = Xoshiro(12345)  # DGP-02: explicit rng

    @testset "Univariate VAR" begin
        Y = randn(rng, 100, 1)
        model = estimate_var(Y, 2)

        @test nvars(model) == 1
        @test size(model.Sigma) == (1, 1)

        irf_result = irf(model, 10)
        @test size(irf_result.values) == (10, 1, 1)

        fevd_result = fevd(model, 10)
        @test size(fevd_result.proportions) == (1, 1, 10)
        @test all(fevd_result.proportions .≈ 1.0)

        hd = historical_decomposition(model, 98)
        @test size(hd.contributions) == (98, 1, 1)
        @test verify_decomposition(hd)
    end

    @testset "Boundary Horizons" begin
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        irf1 = irf(model, 1)
        @test size(irf1.values, 1) == 1

        fevd1 = fevd(model, 1)
        @test size(fevd1.proportions, 3) == 1
        for i in 1:2
            @test sum(fevd1.proportions[i, :, 1]) ≈ 1.0 atol=1e-10
        end

        irf100 = irf(model, 100)
        @test size(irf100.values, 1) == 100
        companion = companion_matrix(model.B, 2, 2)
        max_eig = maximum(abs.(eigvals(companion)))
        if max_eig < 1.0
            @test maximum(abs.(irf100.values[100, :, :])) < maximum(abs.(irf100.values[1, :, :]))
        end

        fevd100 = fevd(model, 100)
        @test size(fevd100.proportions, 3) == 100
        for h in [1, 50, 100]
            for i in 1:2
                @test sum(fevd100.proportions[i, :, h]) ≈ 1.0 atol=1e-10
            end
        end
    end

    @testset "Very Short Horizon for HD" begin
        Y = randn(rng, 50, 2)
        model = estimate_var(Y, 1)

        hd = historical_decomposition(model, 10)
        @test verify_decomposition(hd)
    end

    @testset "Near-Collinear Variables" begin
        Y = randn(rng, 100, 3)
        Y[:, 3] = Y[:, 1] + 0.001 * randn(rng, 100)

        model = estimate_var(Y, 1)
        irf_result = irf(model, 10)
        @test size(irf_result.values) == (10, 3, 3)
    end

    @testset "Near Unit Root" begin
        Y_persistent = dgp_var(rng; A=[0.99 0.0; 0.0 0.99],
                               B0=0.1 * Matrix{Float64}(I, 2, 2), T=200).Y

        model_persistent = estimate_var(Y_persistent, 1)
        companion = companion_matrix(model_persistent.B, 2, 1)
        max_eig = maximum(abs.(eigvals(companion)))
        @test max_eig < 1.05

        fevd_result = fevd(model_persistent, 20)
        for h in 1:20
            for i in 1:2
                @test sum(fevd_result.proportions[i, :, h]) ≈ 1.0 atol=1e-8
            end
        end
    end

    @testset "Zero Residual Variance" begin
        Y_det = zeros(100, 2)
        Y_det[1, :] = [1.0, 1.0]
        for t in 2:100
            Y_det[t, :] = 0.5 * Y_det[t-1, :] + 1e-10 * randn(rng, 2)
        end

        model = estimate_var(Y_det, 1)
        irf_result = irf(model, 10)
        # T159: kept — near-zero-variance jitter smoke; finiteness is the contract.
        @test all(isfinite.(irf_result.values))
    end

    @testset "Unified Interface" begin
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        irf_result = irf(model, 10)
        @test point_estimate(irf_result) === irf_result.values

        fevd_result = fevd(model, 10)
        @test point_estimate(fevd_result) === fevd_result.proportions

        hd = historical_decomposition(model, 98)
        @test point_estimate(hd) === hd.contributions

        @test has_uncertainty(irf_result) == (irf_result.ci_type != :none)
        @test has_uncertainty(fevd_result) == false
        @test has_uncertainty(hd) == false

        if !has_uncertainty(irf_result)
            @test uncertainty_bounds(irf_result) === nothing
        end
        @test uncertainty_bounds(fevd_result) === nothing
        @test uncertainty_bounds(hd) === nothing
    end

    @testset "Sign Restrictions Empty" begin
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        r = SVARRestrictions(2; signs=SignRestriction[], zeros=ZeroRestriction[])
        result = identify_arias(model, r, 10; n_draws=50, check_id=false)

        @test length(result.Q_draws) >= 1
        @test result.acceptance_rate > 0.0
    end

    @testset "LOW-01 & MED-10: DataFrame varname preservation & Stine bootstrap forecast rescaling" begin
        rng = Xoshiro(11061)
        Y_df = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.2 1.0], T=120).Y
        df_named = DataFrame(gdp = Y_df[:, 1], infl = Y_df[:, 2])
        m_all = estimate_var(df_named, 1)
        @test m_all.varnames == ["gdp", "infl"]
        m_sub = estimate_var(df_named, 1; vars=[:infl, :gdp])
        @test m_sub.varnames == ["infl", "gdp"]

        # Stine-rescaled VAR bootstrap forecast produces finite, ordered bands wider than analytic
        fc_b = forecast(m_all, 6; ci_method=:bootstrap, n_boot=120, conf_level=0.90, seed=11062)
        fc_a = forecast(m_all, 6; ci_method=:analytic, conf_level=0.90)
        @test all(isfinite, fc_b.forecast)
        @test all(fc_b.ci_lower .<= fc_b.forecast .<= fc_b.ci_upper)
        @test mean(fc_b.ci_upper .- fc_b.ci_lower) > 0.9 * mean(fc_a.ci_upper .- fc_a.ci_lower)
    end
end
