# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Statistics
using Random
using StatsAPI
using LinearAlgebra

@testset "Type Accessors & fit Interface" begin
    rng = Xoshiro(480)
    y = randn(rng, 200)

    ar = estimate_ar(y, 2)
    @test ar_order(ar) == 2
    @test ma_order(ar) == 0
    @test diff_order(ar) == 0

    ma = estimate_ma(y, 3)
    @test ar_order(ma) == 0
    @test ma_order(ma) == 3
    @test diff_order(ma) == 0

    arma = estimate_arma(y, 2, 1)
    @test ar_order(arma) == 2
    @test ma_order(arma) == 1
    @test diff_order(arma) == 0

    y_rw = dgp_arima(rng; d=1, T=200).y
    arima = estimate_arima(y_rw, 1, 1, 1)
    @test ar_order(arima) == 1
    @test ma_order(arima) == 1
    @test diff_order(arima) == 1

    @testset "fit Interface" begin
        @test isa(fit(ARModel, y, 2), ARModel)
        @test isa(fit(MAModel, y, 1), MAModel)
        @test isa(fit(ARMAModel, y, 1, 1), ARMAModel)
        @test isa(fit(ARIMAModel, y_rw, 1, 1, 0), ARIMAModel)
    end

    @testset "arima/types.jl — order accessors & StatsAPI (vcov/confint)" begin
        y1 = make_ar1_data(; n=300, seed=7051)
        ar1 = estimate_ar(y1, 2)
        @test ar_order(ar1) == 2 && ma_order(ar1) == 0 && diff_order(ar1) == 0
        @test nobs(ar1) == 300
        @test length(coef(ar1)) == 3
        @test residuals(ar1) isa Vector
        @test predict(ar1) isa Vector
        @test loglikelihood(ar1) < 0
        @test isfinite(aic(ar1)) && isfinite(bic(ar1))
        @test bic(ar1) > aic(ar1)
        @test dof(ar1) == 4
        @test StatsAPI.dof_residual(ar1) > 0
        @test islinear(ar1) == true
        @test 0.0 <= r2(ar1) <= 1.0

        V = vcov(ar1)
        @test size(V, 1) == length(coef(ar1))
        ci = confint(ar1)
        @test size(ci, 2) == 2
        @test all(ci[:, 1] .<= ci[:, 2])

        ma1 = estimate_ma(y1, 1; method=:css)
        @test ar_order(ma1) == 0 && ma_order(ma1) == 1 && diff_order(ma1) == 0
        @test length(coef(ma1)) == 2 && nobs(ma1) == 300

        arma1 = estimate_arma(y1, 1, 1; method=:css)
        @test ar_order(arma1) == 1 && ma_order(arma1) == 1 && diff_order(arma1) == 0
        @test length(coef(arma1)) == 3

        arima1 = estimate_arima(y1, 1, 1, 1; method=:css)
        @test ar_order(arima1) == 1 && ma_order(arima1) == 1 && diff_order(arima1) == 1
        @test length(coef(arima1)) == 3
    end
end

# =============================================================================
# StatsAPI Interface Tests for MA, ARMA, ARIMA
# =============================================================================

@testset "StatsAPI Interface - MA Model" begin
    rng = Xoshiro(7000)
    n = 300
    theta_true = 0.6
    y = dgp_arima(rng; theta=[theta_true], T=n).y

    model = estimate_ma(y, 1)

    @test nobs(model) == n
    @test nobs(model) == length(model.y)
    @test dof(model) == 3
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1

    c = coef(model)
    @test length(c) == 2
    @test c[1] ≈ model.c
    @test c[2] ≈ model.theta[1]

    r = residuals(model)
    @test length(r) == length(model.residuals)
    @test r == model.residuals

    f = predict(model)
    @test length(f) == length(model.fitted)
    @test f == model.fitted

    y_eff = model.y[end-length(r)+1:end]
    @test isapprox(f + r, y_eff, atol=1e-8)

    ll = loglikelihood(model)
    @test !isnan(ll)
    @test isfinite(ll)
    @test ll == model.loglik
    @test ll < 0

    @test !isnan(aic(model))
    @test !isnan(bic(model))
    @test aic(model) == model.aic
    @test bic(model) == model.bic
    @test aic(model) ≈ -2 * ll + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll + dof(model) * log(length(r)) atol = 1e-8

    r2_val = r2(model)
    @test 0 <= r2_val <= 1 || r2_val ≈ 0

    @test islinear(model) == true
    @test MacroEconometricModels.ar_order(model) == 0
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 0
end

@testset "StatsAPI Interface - MA(2) Model" begin
    rng = Xoshiro(7100)
    n = 300
    y = dgp_arima(rng; theta=[0.5, -0.3], T=n).y

    model = estimate_ma(y, 2)

    @test nobs(model) == n
    @test dof(model) == 4
    c = coef(model)
    @test length(c) == 3
    @test islinear(model)
end

@testset "StatsAPI Interface - ARMA Model" begin
    rng = Xoshiro(7200)
    n = 400
    phi_true = 0.5
    theta_true = 0.3
    y = dgp_arima(rng; phi=[phi_true], theta=[theta_true], T=n).y

    model = estimate_arma(y, 1, 1)

    @test nobs(model) == n
    @test dof(model) == 4
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1

    c = coef(model)
    @test length(c) == 3

    r = residuals(model)
    f = predict(model)
    @test length(r) > 0
    @test length(f) > 0
    @test length(r) == length(f)
    y_eff = model.y[end-length(r)+1:end]
    @test isapprox(f + r, y_eff, atol=1e-8)

    ll_arma = loglikelihood(model)
    @test isfinite(ll_arma) && ll_arma < 0
    @test aic(model) ≈ -2 * ll_arma + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll_arma + dof(model) * log(length(r)) atol = 1e-8

    @test r2(model) >= 0
    @test islinear(model)
    @test MacroEconometricModels.ar_order(model) == 1
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 0
end

@testset "StatsAPI Interface - ARMA(2,1) Model" begin
    rng = Xoshiro(7300)
    n = 400
    y = dgp_arima(rng; phi=[0.4, 0.2], theta=[0.3], T=n).y

    model = estimate_arma(y, 2, 1)

    @test nobs(model) == n
    @test dof(model) == 5
    @test length(coef(model)) == 4
end

@testset "StatsAPI Interface - ARIMA Model" begin
    rng = Xoshiro(7400)
    n = 300
    y = dgp_arima(rng; phi=[0.5], theta=[0.3], d=1, T=n).y

    model = estimate_arima(y, 1, 1, 1)

    @test nobs(model) == n
    @test dof(model) == 4
    @test StatsAPI.dof_residual(model) == length(model.residuals) - dof(model) + 1
    @test length(coef(model)) == 3

    r = residuals(model)
    f = predict(model)
    @test length(r) > 0
    @test length(f) > 0

    ll_arima = loglikelihood(model)
    @test isfinite(ll_arima) && ll_arima < 0
    @test aic(model) ≈ -2 * ll_arima + 2 * dof(model) atol = 1e-8
    @test bic(model) ≈ -2 * ll_arima + dof(model) * log(length(r)) atol = 1e-8

    @test r2(model) >= 0
    @test islinear(model)
    @test MacroEconometricModels.ar_order(model) == 1
    @test MacroEconometricModels.ma_order(model) == 1
    @test MacroEconometricModels.diff_order(model) == 1
    @test length(model.y_diff) == n - 1
    @test model.d == 1 && model.p == 1 && model.q == 1
end

@testset "StatsAPI Interface - ARIMA(2,1,0) and ARIMA(0,1,2)" begin
    rng = Xoshiro(7500)
    n = 300
    y1 = dgp_arima(rng; phi=[0.4, 0.2], d=1, T=n).y
    m1 = estimate_arima(y1, 2, 1, 0)
    @test nobs(m1) == n
    @test dof(m1) == 4
    @test length(coef(m1)) == 3
    @test MacroEconometricModels.diff_order(m1) == 1

    y2 = dgp_arima(Xoshiro(7600); theta=[0.4, -0.2], d=1, T=n).y
    m2 = estimate_arima(y2, 0, 1, 2)
    @test nobs(m2) == n
    @test dof(m2) == 4
    @test length(coef(m2)) == 3
end

@testset "StatsAPI consistency checks" begin
    rng = Xoshiro(7700)
    y = randn(rng, 300)

    for (ModelType, args) in [
        (MAModel, (y, 2)),
        (ARMAModel, (y, 1, 1)),
    ]
        model = fit(ModelType, args...)
        @test StatsAPI.dof_residual(model) == length(residuals(model)) - dof(model) + 1
    end

    y_rw = dgp_arima(rng; d=1, T=300).y
    model_arima = fit(ARIMAModel, y_rw, 1, 1, 1)
    @test StatsAPI.dof_residual(model_arima) == length(residuals(model_arima)) - dof(model_arima) + 1
end

# =============================================================================
# Display Methods & RPT-03 Dates Propagation
# =============================================================================

@testset "ARIMA Display Methods" begin
    rng = Xoshiro(7800)
    y = randn(rng, 200)
    y_rw = dgp_arima(rng; d=1, T=200).y

    ar = estimate_ar(y, 2)
    @test contains(repr(ar), "AR(2)")
    s_ar = sprint(show, ar)
    @test occursin("AR(2)", s_ar) && occursin("φ[1]", s_ar) && occursin("φ[2]", s_ar)

    ma = estimate_ma(y, 1)
    @test contains(repr(ma), "MA(1)")
    s_ma = sprint(show, ma)
    @test occursin("MA(1)", s_ma) && occursin("θ[1]", s_ma)

    arma = estimate_arma(y, 1, 1)
    @test contains(repr(arma), "ARMA(1,1)")
    s_arma = sprint(show, arma)
    @test occursin("ARMA(1,1)", s_arma) && occursin("φ[1]", s_arma) && occursin("θ[1]", s_arma)

    arima = estimate_arima(y_rw, 1, 1, 1)
    @test contains(repr(arima), "ARIMA(1,1,1)")
    @test occursin("ARIMA(1,1,1)", sprint(show, arima))

    fc_short = forecast(ar, 5)
    s_fc_short = sprint(show, fc_short)
    @test occursin("Forecast", s_fc_short)
    @test !occursin("...", s_fc_short)

    fc_12 = forecast(ar, 12)
    s_fc12 = sprint(show, fc_12)
    @test occursin("ARIMA Forecast", s_fc12)
    @test occursin("h=12", s_fc12)

    fc_long = forecast(ar, 15)
    s_fc_long = sprint(show, fc_long)
    @test occursin("...", s_fc_long)
    @test occursin("5 more", s_fc_long)

    sel = select_arima_order(y, 2, 2)
    s_sel = sprint(show, sel)
    @test occursin("ARIMA Order Selection", s_sel)
    @test occursin("AIC", s_sel)
    @test occursin("BIC", s_sel)

    @testset "RPT-03 ARIMA dates propagation and header" begin
        rng = Xoshiro(9735)
        y_d = zeros(150)
        for t in 2:150
            y_d[t] = 0.6 * y_d[t - 1] + 0.4 * randn(rng)
        end
        dates_vec = ["$(1985 + div(t - 1, 4))Q$(mod1(t, 4))" for t in 1:150]
        ts = TimeSeriesData(y_d; varname="gdp", dates=dates_vec)

        m = estimate_ar(ts, 2)
        @test m.dates == dates_vec
        s = sprint(show, m)
        @test occursin("Sample (adjusted)", s)
        @test occursin("1985Q3 – 2022Q2", s)
        @test !occursin(r"\b(true|false)\b", s)

        m_i = estimate_arima(ts, 1, 1, 0)
        @test m_i.dates == dates_vec
        @test occursin("1985Q2 – 2022Q2", sprint(show, m_i))

        fc = forecast(m, 5)
        s_fc = sprint(show, fc)
        @test occursin("Std.Err.", s_fc)
        ci_pct = round(Int, 100 * fc.conf_level)
        @test occursin("$(ci_pct)% Lower", s_fc)
        @test occursin("$(ci_pct)% Upper", s_fc)
    end
end

# =============================================================================
# ARIMA Internal Helpers (folded from test_internal_helpers.jl)
# =============================================================================

@testset "ARIMA Internal Helpers" begin
    M = MacroEconometricModels

    @testset "_count_params" begin
        @test M._count_params(1, 0) == 3   # intercept + 1 AR + sigma2
        @test M._count_params(2, 1) == 5   # intercept + 2 AR + 1 MA + sigma2
        @test M._count_params(0, 0) == 2   # intercept + sigma2
        @test M._count_params(1, 0; include_intercept=false) == 2
    end

    @testset "pack/unpack roundtrip" begin
        c = 0.5
        phi = [0.7, -0.2]
        theta = [0.3]

        packed = M._pack_arma_params(c, phi, theta)
        @test packed == [0.5, 0.7, -0.2, 0.3]

        packed_no = M._pack_arma_params(c, phi, theta; include_intercept=false)
        @test packed_no == [0.7, -0.2, 0.3]

        packed_s = M._pack_arma_params(c, phi, theta; log_sigma2=log(0.5))
        @test length(packed_s) == 5
    end

    @testset "_compute_aic_bic" begin
        loglik = -100.0
        k = 3
        n = 100
        aic_v, bic_v = M._compute_aic_bic(loglik, k, n)
        @test aic_v ≈ 206.0
        @test bic_v ≈ -2 * loglik + k * log(100.0)
    end

    @testset "_roots_inside_unit_circle & aliases" begin
        @test M._roots_inside_unit_circle(Float64[]) == true
        @test M._roots_inside_unit_circle([0.5]) == true
        @test M._roots_inside_unit_circle([1.5]) == false
        @test M._roots_inside_unit_circle([0.5, 0.3]) == true
        @test M._roots_inside_unit_circle([1.5, 0.0]) == false

        @test M._is_stationary([0.5]) == true
        @test M._is_stationary([1.5]) == false
        @test M._is_invertible([0.3, 0.2]) == true
        @test M._is_invertible([0.6, 0.6]) == true
        @test M._is_invertible([0.6, -0.6]) == false
        @test M._is_invertible([1.2]) == false
    end

    @testset "_truncate_to_stable & _truncate_to_invertible" begin
        stable = [0.5, 0.2]
        @test M._truncate_to_stable(stable) ≈ stable

        unstable = [1.5, 0.0]
        truncated = M._truncate_to_stable(unstable)
        @test M._roots_inside_unit_circle(truncated)

        inv_ok = [0.6, 0.6]
        @test M._truncate_to_invertible(inv_ok) ≈ inv_ok atol=1e-12
        inv_fixed = M._truncate_to_invertible([0.6, -0.6])
        @test M._is_invertible(inv_fixed)
    end

    @testset "_white_noise_fit" begin
        rng = Xoshiro(9001)
        y = randn(rng, 100) .+ 2.0
        c, sigma2, loglik, res, fitted = M._white_noise_fit(y)
        @test c ≈ mean(y)
        @test sigma2 ≈ var(y; corrected=false) atol = 1e-10
        @test loglik < 0
        @test length(res) == 100
        @test all(fitted .≈ c)

        c0, s2_0, _, _, _ = M._white_noise_fit(y; include_intercept=false)
        @test c0 == 0.0
        @test s2_0 ≈ mean(abs2, y) atol = 1e-10
    end

    @testset "_confidence_band" begin
        forecasts = [1.0, 2.0, 3.0]
        se = [0.5, 0.6, 0.7]
        lower, upper = M._confidence_band(forecasts, se, 0.95)
        @test length(lower) == 3
        @test length(upper) == 3
        @test all(lower .< forecasts)
        @test all(upper .> forecasts)
        lower99, upper99 = M._confidence_band(forecasts, se, 0.99)
        @test all(upper99 .- lower99 .> upper .- lower)
    end

    @testset "state space construction & Kalman filter" begin
        c = 0.5
        phi = [0.7]
        theta = Float64[]
        sigma2 = 1.0
        Z, T_mat, R, Q, H, r = M._arma_state_space(c, phi, theta, sigma2, 1, 0)
        @test r == 1
        @test Z[1, 1] == 1.0
        @test T_mat[1, 1] == 0.7

        theta_11 = [0.3]
        Z2, T2, R2, Q2, H2, r2 = M._arma_state_space(c, phi, theta_11, sigma2, 1, 1)
        @test r2 == 2
        @test Z2[1, 2] == 0.3

        rng = Xoshiro(9020)
        y = randn(rng, 100)
        ll, res, fitted = M._kalman_filter_arma(y, 0.0, [0.5], Float64[], 1.0)
        @test ll < 0
        @test length(res) == 100
        @test length(fitted) == 100
    end

    @testset "Wave 2 H11: full vcov symmetry/PSD, no-intercept StatsAPI & differenced r2" begin
        rng = Xoshiro(20280)
        y = dgp_arima(rng; phi=[0.6], theta=[0.3], c=4.0, T=300).y
        for m in (estimate_ar(y, 2; method=:ols),
                  estimate_ar(y, 1; method=:mle),
                  estimate_ma(y, 2; method=:css_mle),
                  estimate_arma(y, 1, 1; method=:css_mle))
            V = vcov(m)
            se = stderror(m)
            @test size(V) == (length(coef(m)), length(coef(m)))
            @test V ≈ V' atol=1e-12
            @test sqrt.(max.(diag(V), 0.0)) ≈ se atol=1e-12
            @test all(isfinite, se) && all(se .> 0)
        end

        # include_intercept=false across MA, ARMA, ARIMA
        rng = Xoshiro(20281)
        y_z = dgp_arima(rng; phi=[0.5], theta=[0.3], T=250).y
        m_ma0 = estimate_ma(y_z, 1; method=:css_mle, include_intercept=false)
        @test length(coef(m_ma0)) == 1 && dof(m_ma0) == 2 && size(vcov(m_ma0)) == (1, 1)
        m_arma0 = estimate_arma(y_z, 1, 1; method=:css_mle, include_intercept=false)
        @test length(coef(m_arma0)) == 2 && dof(m_arma0) == 3 && size(vcov(m_arma0)) == (2, 2)
        m_arima0 = estimate_arima(cumsum(y_z), 1, 1, 1; method=:css_mle, include_intercept=false)
        @test length(coef(m_arima0)) == 2 && dof(m_arima0) == 3 && size(vcov(m_arima0)) == (2, 2)
        @test 0.0 <= r2(m_arima0) <= 1.0
    end
end
