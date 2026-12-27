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
using Dates

const M_SEATS = MacroEconometricModels.X13

@testset "X-13ARIMA-SEATS — SEATS, RegARIMA & Internals" begin

    rng = Xoshiro(42)
    n = 120
    trend_c = cumsum(randn(rng, n) .* 0.1)
    seasonal_c = 10.0 .* sin.(2π .* (1:n) ./ 12) .+ 5.0 .* cos.(2π .* (1:n) ./ 6)
    y_monthly = 100.0 .+ trend_c .+ seasonal_c .+ randn(rng, n)
    y_pos = exp.(3.0 .+ 0.01 .* (1:n) .+ 0.3 .* sin.(2π .* (1:n) ./ 12) .+ 0.1 .* randn(rng, n))

    nq = 80
    y_quarterly = 100.0 .+ cumsum(randn(rng, nq) .* 0.1) .+ 5.0 .* sin.(2π .* (1:nq) ./ 4) .+ randn(rng, nq)

    @testset "basic SEATS public API" begin
        r = filter_x13(y_monthly; frequency=12, method=:seats)
        @test r isa X13FilterResult{Float64}
        @test r.method == :seats
        @test r.T_obs == n
        @test length(r.trend) == n
        @test length(r.seasonal) == n
        @test length(r.adjusted) == n
    end

    @testset "Polynomials" begin
        @test M_SEATS._x13_poly_multiply([1.0, -0.5], [1.0, 0.3]) ≈ [1.0, -0.2, -0.15]
        @test M_SEATS._x13_poly_multiply([1.0], [1.0]) == [1.0]
        @test M_SEATS._x13_poly_multiply([1.0, 0.0, -1.0], [1.0, 1.0]) ≈ [1.0, 1.0, -1.0, -1.0]

        @test M_SEATS._x13_poly_mod2([1.0], 0.0) ≈ 1.0
        @test M_SEATS._x13_poly_mod2([1.0, -1.0], 0.0) ≈ 0.0
        @test M_SEATS._x13_poly_mod2([1.0, -1.0], Float64(π)) ≈ 4.0 atol=1e-10

        # Coprime trend (1-B) and seasonal S(B) = 1+B+B²+B³ partial-fraction canonical split (TS1-C5)
        t_pf, s_pf, irr_pf = M_SEATS._x13_partial_fractions(ones(50), [1.0, -1.0], [1.0, 1.0, 1.0, 1.0], 1.0)
        @test length(t_pf) == 50 && length(s_pf) == 50 && length(irr_pf) == 50
        @test all(isfinite, t_pf) && all(isfinite, s_pf) && all(isfinite, irr_pf)
        @test all(t_pf .>= 0) && all(s_pf .>= 0) && all(irr_pf .> 0)
        # Exact canonical irregular white noise = (3/32) * σ²/(2π) for constant numerator 1
        @test all(v -> isapprox(v, (3.0 / 32.0) / (2π); rtol=1e-6), irr_pf)
    end

    @testset "Spectral density" begin
        freqs = range(0.01, π, length=100)
        sd = M_SEATS._x13_spectral_density(Float64[], Float64[], freqs, 1.0)
        @test all(sd .≈ 1.0 / (2π))

        sd_ar = M_SEATS._x13_spectral_density([0.5], Float64[], freqs, 1.0)
        @test all(isfinite, sd_ar) && all(sd_ar .> 0)
        @test sd_ar[1] > sd_ar[end]   # AR(1) has more power at low frequencies

        sd_ma = M_SEATS._x13_spectral_density(Float64[], [0.5], freqs, 1.0)
        @test all(isfinite, sd_ma) && all(sd_ma .> 0)
    end

    @testset "ARMA filter" begin
        @testset "differencing" begin
            v = collect(1.0:10.0)
            d = M_SEATS._x13_difference!(copy(v), 1)
            @test all(d .≈ 1.0)
            @test length(d) == 9

            v2 = collect(1.0:20.0)
            d2 = M_SEATS._x13_difference!(copy(v2), 1, 0, 12)
            @test length(d2) == 19
        end

        @testset "expand polynomial" begin
            c, l = M_SEATS._x13_expand_arma_polynomial([0.5], Float64[], 12)
            @test length(c) == 1 && l == [1]

            c2, l2 = M_SEATS._x13_expand_arma_polynomial([0.5], [0.3], 12)
            @test 12 in l2

            c0, _ = M_SEATS._x13_expand_arma_polynomial(Float64[], Float64[], 12)
            @test isempty(c0)
        end

        @testset "check roots" begin
            @test M_SEATS._x13_check_roots([0.5], :ar) == true
            @test M_SEATS._x13_check_roots([1.5], :ar) == false
            @test M_SEATS._x13_check_roots(Float64[], :ar) == true
        end

        @testset "full filter" begin
            spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
            model = M_SEATS._X13ARIMAModel(spec)
            X = Matrix{Float64}(undef, n, 0)
            fy, _, na, _, info = M_SEATS._x13_armafl!(copy(y_monthly), model, X)
            @test na > 0 && na < n
            @test info == 0
            @test length(fy) == na

            # Identity filter
            spec0 = M_SEATS._X13ARIMASpec(0, 0, 0, 0, 0, 0, 12)
            model0 = M_SEATS._X13ARIMAModel(spec0)
            fy0, _, na0, _, _ = M_SEATS._x13_armafl!(copy(y_monthly), model0, X)
            @test na0 == n
            @test fy0 ≈ y_monthly

            # With regressors
            Xr = randn(rng, n, 2)
            _, fXr, na_r, _, _ = M_SEATS._x13_armafl!(copy(y_monthly), model, copy(Xr))
            @test size(fXr) == (na_r, 2)
        end
    end

    @testset "Linear algebra & likelihood utilities" begin
        @test M_SEATS._x13_enorm(3, [3.0, 4.0, 0.0]) ≈ 5.0

        A = [4.0, 2.0, 5.0]
        info = M_SEATS._x13_dppfa!(copy(A), 2)
        @test info == 0 || info == 2

        m, nn = 4, 3
        a = randn(rng, m, nn)
        ipvt = zeros(Int, nn)
        rdiag = zeros(nn)
        acnorm = zeros(nn)
        wa = zeros(nn)
        M_SEATS._x13_qrfac!(m, nn, copy(a), m, true, ipvt, nn, rdiag, acnorm, wa)
        @test all(ipvt .> 0)

        @test M_SEATS._x13_yprmy([3.0, 4.0]) ≈ 25.0

        Xy = randn(rng, 20, 3)
        b = zeros(2)
        pxpx = 3 * 4 ÷ 2
        chl = zeros(pxpx)
        info_ols = M_SEATS._x13_olsreg!(copy(Xy), 20, 3, 3, b, chl, pxpx)
        @test info_ols == 0

        rsd = zeros(20)
        M_SEATS._x13_compute_residuals!(Xy, 20, 3, 3, 1, 2, -1.0, b, rsd)
        @test length(rsd) == 20
    end

    @testset "ARIMA estimation & Levenberg-Marquardt" begin
        X = Matrix{Float64}(undef, n, 0)

        spec_011 = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec_011)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)
        @test isfinite(model.sigma2) && model.sigma2 > 0
        @test isfinite(model.aic)
        @test isfinite(model.aicc)
        @test model.aicc > model.aic
        @test model.niter >= 0

        spec_ar = M_SEATS._X13ARIMASpec(1, 1, 0, 0, 0, 0, 12)
        model_ar = M_SEATS._X13ARIMAModel(spec_ar)
        M_SEATS._x13_estimate!(model_ar, copy(y_monthly), X)
        @test model_ar.sigma2 > 0
        @test length(model_ar.ar) == 1

        spec_none = M_SEATS._X13ARIMASpec(0, 0, 0, 0, 0, 0, 12)
        model_none = M_SEATS._X13ARIMAModel(spec_none)
        M_SEATS._x13_estimate!(model_none, copy(y_monthly), X)
        @test model_none.sigma2 > 0

        # Higher-order model exercises Levenberg-Marquardt iterations
        spec_lm = M_SEATS._X13ARIMASpec(2, 1, 1, 1, 1, 1, 12)
        model_lm = M_SEATS._X13ARIMAModel(spec_lm)
        M_SEATS._x13_estimate!(model_lm, copy(y_monthly), X)
        @test model_lm.niter > 0
        @test model_lm.sigma2 > 0
    end

    @testset "Auto model" begin
        best, _ = M_SEATS._x13_auto_model(copy(y_monthly), 12)
        @test best isa M_SEATS._X13ARIMAModel
        @test best.spec.frequency == 12
        @test isfinite(best.aicc)
        air = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12))
        M_SEATS._x13_estimate!(air, copy(y_monthly), Matrix{Float64}(undef, n, 0))
        # Common-window AICc comparison (TS1-C7): auto-selected model ≤ (0,d,1)(0,D,1) baseline on common window
        base_spec = M_SEATS._X13ARIMASpec(0, best.spec.d, 1, 0, best.spec.D, 1, 12)
        base_m = M_SEATS._X13ARIMAModel(base_spec)
        X_empty = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(base_m, copy(y_monthly), X_empty)
        res_best, _, _ = M_SEATS._x13_filtered_gls(best, y_monthly, X_empty; drop_ma=true)
        res_base, _, _ = M_SEATS._x13_filtered_gls(base_m, y_monthly, X_empty; drop_ma=true)
        n_common = min(length(res_best), length(res_base))
        k_best = best.spec.p + best.spec.q + best.spec.P + best.spec.Q + 1
        k_base = base_spec.p + base_spec.q + base_spec.P + base_spec.Q + 1
        @test M_SEATS._x13_common_aicc(res_best, n_common, k_best) <=
              M_SEATS._x13_common_aicc(res_base, n_common, k_base) + 1e-6

        best_q, _ = M_SEATS._x13_auto_model(copy(y_quarterly), 4)
        @test best_q.spec.frequency == 4

        cands = M_SEATS._x13_build_candidates(1, 1, 12, 3, 2)
        @test length(cands) > 10
        @test all(c -> c[1] + c[2] <= 3, cands)

        cands_ns = M_SEATS._x13_build_candidates(1, 0, 1, 3, 0)
        @test all(c -> c[3] == 0 && c[4] == 0, cands_ns)
    end

    @testset "Regression effects" begin
        @testset "Easter date & period to daterange" begin
            @test M_SEATS._x13_easter_date(2024) == Date(2024, 3, 31)
            @test M_SEATS._x13_easter_date(2025) == Date(2025, 4, 20)

            d1, d2 = M_SEATS._x13_period_to_daterange((2020, 1), 1, 12)
            @test d1 == Date(2020, 1, 1) && d2 == Date(2020, 1, 31)

            d1q, d2q = M_SEATS._x13_period_to_daterange((2020, 1), 1, 4)
            @test d1q == Date(2020, 1, 1) && month(d2q) == 3

            @test_throws ArgumentError M_SEATS._x13_period_to_daterange((2020, 1), 1, 7)
        end

        @testset "trading day, Easter, and user regressors" begin
            ts = M_SEATS._X13TimeSeries(copy(y_monthly), (2010, 1), 12)

            spec_td = M_SEATS._X13RegressionSpec(trading_day=true, easter=false, easter_window=8,
                                                 user=Matrix{Float64}(undef, 0, 0))
            X_td = M_SEATS._x13_build_regressors(ts, spec_td)
            @test size(X_td) == (n, 6)
            @test all(isfinite, X_td)
            @test all(-1 .<= X_td .<= 1)

            spec_ea = M_SEATS._X13RegressionSpec(trading_day=false, easter=true, easter_window=8,
                                                 user=Matrix{Float64}(undef, 0, 0))
            X_ea = M_SEATS._x13_build_regressors(ts, spec_ea)
            @test size(X_ea) == (n, 1)
            @test any(X_ea .> 0)

            ur = randn(rng, n, 3)
            spec_u = M_SEATS._X13RegressionSpec(trading_day=false, easter=false, easter_window=8, user=ur)
            @test size(M_SEATS._x13_build_regressors(ts, spec_u)) == (n, 3)

            ur2 = randn(rng, n, 2)
            spec_c = M_SEATS._X13RegressionSpec(trading_day=true, easter=true, easter_window=15, user=ur2)
            @test size(M_SEATS._x13_build_regressors(ts, spec_c), 2) == 9

            spec_empty = M_SEATS._X13RegressionSpec()
            @test size(M_SEATS._x13_build_regressors(ts, spec_empty), 2) == 0

            ts_q = M_SEATS._X13TimeSeries(copy(y_quarterly), (2010, 1), 4)
            spec_q = M_SEATS._X13RegressionSpec(trading_day=true, easter=true, easter_window=8,
                                                user=Matrix{Float64}(undef, 0, 0))
            @test size(M_SEATS._x13_build_regressors(ts_q, spec_q)) == (nq, 7)
        end
    end

    @testset "Outlier detection" begin
        ao = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_AO, 5, 20)
        @test ao[5] == 1.0 && sum(ao) == 1.0

        ls = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_LS, 5, 20)
        @test ls[4] == 0.0 && all(ls[5:end] .== 1.0)

        tc = M_SEATS._x13_make_outlier_regressor(M_SEATS._X13_TC, 5, 20; tc_rate=0.7)
        @test tc[5] == 1.0 && tc[6] ≈ 0.7 && tc[7] ≈ 0.49

        @test M_SEATS._x13_default_critical_value(30) == 3.0
        @test M_SEATS._x13_default_critical_value(100) == 3.5
        @test M_SEATS._x13_default_critical_value(300) == 3.8
        @test M_SEATS._x13_default_critical_value(500) == 4.0

        y_ol = copy(y_monthly)
        y_ol[30] += 50.0
        y_ol[60] += 40.0

        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_ol), X)

        outliers = M_SEATS._x13_detect_outliers!(model, copy(y_ol), X;
            types=[M_SEATS._X13_AO, M_SEATS._X13_LS], critical_value=3.0)
        @test outliers isa Vector{M_SEATS._X13Outlier}
        @test length(outliers) >= 2
        @test any(o -> o.type == M_SEATS._X13_AO && o.position == 30, outliers)
        @test any(o -> o.type == M_SEATS._X13_AO && o.position == 60, outliers)
    end

    @testset "Forecast and backcast" begin
        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)

        fc = M_SEATS._x13_forecast(model, y_monthly, 12)
        @test length(fc) == 12
        @test all(isfinite, fc)
        @test all(50 .< fc .< 150)

        fc24 = M_SEATS._x13_forecast(model, y_monthly, 24)
        @test length(fc24) == 24

        bc = M_SEATS._x13_backcast(model, y_monthly, 12)
        @test length(bc) == 12
        @test all(isfinite, bc)
        @test all(50 .< bc .< 150)

        spec_ns = M_SEATS._X13ARIMASpec(1, 1, 0, 0, 0, 0, 1)
        model_ns = M_SEATS._X13ARIMAModel(spec_ns)
        model_ns.ar[1] = 0.5
        fc_ns = M_SEATS._x13_forecast(model_ns, randn(rng, 50), 10)
        @test length(fc_ns) == 10 && all(isfinite, fc_ns)
        @test all(abs.(fc_ns) .< 10)
    end

    @testset "SEATS decomposition" begin
        spec = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
        model = M_SEATS._X13ARIMAModel(spec)
        X = Matrix{Float64}(undef, n, 0)
        M_SEATS._x13_estimate!(model, copy(y_monthly), X)

        seats_spec = M_SEATS._X13SEATSSpec()
        result = M_SEATS._x13_seats(model, copy(y_monthly), 12, seats_spec)
        @test result isa M_SEATS._X13SEATSResult
        @test length(result.trend) == n
        @test length(result.seasonal) == n
        @test length(result.irregular) == n
        @test all(isfinite, result.trend)
        @test result.trend + result.seasonal + result.irregular ≈ y_monthly atol = 1e-8

        # Quarterly
        spec_q = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 4)
        model_q = M_SEATS._X13ARIMAModel(spec_q)
        M_SEATS._x13_estimate!(model_q, copy(y_quarterly), Matrix{Float64}(undef, nq, 0))
        result_q = M_SEATS._x13_seats(model_q, copy(y_quarterly), 4, seats_spec)
        @test length(result_q.trend) == nq
    end

    @testset "API RegARIMA & SEATS full pipeline" begin
        r_td = filter_x13(y_pos; frequency=12, trading_day=true, easter=true)
        @test r_td isa X13FilterResult{Float64}
        @test length(r_td.trend) == n

        y_ol = copy(y_monthly)
        y_ol[50] += 100.0
        r_ol = filter_x13(y_ol; frequency=12, outliers=true, critical_value=2.5)
        @test r_ol isa X13FilterResult{Float64}

        r_sq = filter_x13(y_quarterly; frequency=4, method=:seats)
        @test r_sq.frequency == 4

        r_qtd = filter_x13(y_quarterly; frequency=4, trading_day=true, easter=true)
        @test r_qtd isa X13FilterResult{Float64}
    end

    @testset "Wave 2 Econometric Rigor: TS1-C5, C6, C7 & H7" begin
        @testset "TS1-C5: SEATS canonical decomposition (MA/SMA sensitivity & zero DC leak)" begin
            # 1. Changing MA/SMA parameters (-0.8 vs +0.8) MUST substantially alter SEATS trend & seasonal
            spec4 = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 4)
            m_pos = M_SEATS._X13ARIMAModel(spec4); m_pos.ma .= 0.8; m_pos.sma .= 0.8; m_pos.sigma2 = 1.0
            m_neg = M_SEATS._X13ARIMAModel(spec4); m_neg.ma .= -0.8; m_neg.sma .= -0.8; m_neg.sigma2 = 1.0
            s_pos = M_SEATS._x13_seats(m_pos, copy(y_quarterly), 4, M_SEATS._X13SEATSSpec())
            s_neg = M_SEATS._x13_seats(m_neg, copy(y_quarterly), 4, M_SEATS._X13SEATSSpec())
            @test maximum(abs, s_pos.trend .- s_neg.trend) > 1.0
            @test maximum(abs, s_pos.seasonal .- s_neg.seasonal) > 0.5
            @test s_pos.trend .+ s_pos.seasonal .+ s_pos.irregular ≈ y_quarterly atol=1e-10
            @test s_neg.trend .+ s_neg.seasonal .+ s_neg.irregular ≈ y_quarterly atol=1e-10

            # 2. Exact Wiener-Kolmogorov pole limits: W_T(0) = 1, W_S(0) = 0, W_S(π) = 1
            _, ma_p = M_SEATS._x13_build_full_polynomials(m_pos, 4)
            td, sd = M_SEATS._x13_build_component_denominators(m_pos, 4)
            freqs = range(0.0, Float64(π), length=241)
            _, _, _, w_t, w_s = M_SEATS._x13_canonical_decomposition(ma_p, td, sd, 1.0, freqs)
            @test w_t[1] == 1.0 && w_s[1] == 0.0
            @test w_t[end] == 0.0 && w_s[end] == 1.0

            # 3. Zero DC leak on constant series y ≡ 100 under BOTH d=0,D=1 and d=1,D=1
            y_const = fill(100.0, 80)
            for (d_ord, D_ord) in ((0, 1), (1, 1))
                sp_c = M_SEATS._X13ARIMASpec(0, d_ord, 1, 0, D_ord, 1, 4)
                mc = M_SEATS._X13ARIMAModel(sp_c); mc.ma .= 0.4; mc.sma .= 0.5; mc.sigma2 = 1.0
                sc = M_SEATS._x13_seats(mc, copy(y_const), 4, M_SEATS._X13SEATSSpec())
                @test maximum(abs, sc.trend .- 100.0) < 1e-8
                @test maximum(abs, sc.seasonal) < 1e-8
                @test maximum(abs, sc.irregular) < 1e-8
            end
        end

        @testset "TS1-C6 & H7: Auto-model outlier linearization & calendar regressors" begin
            # Inject massive +500 AO at t=50; model=:auto with outliers=true must detect & linearize
            y_spike = copy(y_monthly)
            y_spike[50] += 500.0
            r_clean = filter_x13(y_monthly; frequency=12, method=:seats, transform=:none, outliers=false)
            r_with = filter_x13(y_spike; frequency=12, method=:seats, transform=:none, outliers=true)
            r_without = filter_x13(y_spike; frequency=12, method=:seats, transform=:none, outliers=false)

            @test r_with.n_outliers >= 1
            @test r_without.n_outliers == 0
            # Linearized trend & seasonal at t=50 stay uncorrupted; irregular absorbs the +500 AO
            @test abs(r_with.trend[50] - r_clean.trend[50]) < 15.0
            @test abs(r_with.seasonal[50] - r_clean.seasonal[50]) < 15.0
            @test r_with.irregular[50] > 400.0
            @test r_with.trend .+ r_with.seasonal .+ r_with.irregular ≈ y_spike atol=1e-8
            # Without outlier linearization, the +500 spike massively inflates innovation variance
            # and distorts the estimated decomposition across the series
            @test r_without.sigma2 > 50.0 * r_with.sigma2
            @test maximum(abs, r_with.trend .- r_without.trend) > 1.0 ||
                  maximum(abs, r_with.seasonal .- r_without.seasonal) > 1.0

            # Calendar effects (trading_day & easter) visibly alter adjusted series & populate reg_coefs
            res_cal = M_SEATS._x13_run(copy(y_monthly); frequency=12, start=(2010, 1),
                                       transform=:none, trading_day=true, easter=true, outliers=false)
            res_nocal = M_SEATS._x13_run(copy(y_monthly); frequency=12, start=(2010, 1),
                                         transform=:none, trading_day=false, easter=false, outliers=false)
            @test haskey(res_cal.regression_coefficients, "TD1")
            @test haskey(res_cal.regression_coefficients, "Easter")
            @test maximum(abs, res_cal.seats.seasonal .- res_nocal.seats.seasonal) > 1e-3

            # TS1-H7: Filtered outlier detection on 48-month series with +500 AO at t=35 and LS at t=30
            y48 = copy(y_monthly[1:48]); y48[35] += 500.0
            m48 = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12))
            M_SEATS._x13_estimate!(m48, copy(y48), Matrix{Float64}(undef, 48, 0))
            o48 = M_SEATS._x13_detect_outliers!(m48, copy(y48), Matrix{Float64}(undef, 48, 0);
                                                types=[M_SEATS._X13_AO, M_SEATS._X13_LS])
            @test any(o -> o.type == M_SEATS._X13_AO && o.position == 35, o48)

            y_ls = copy(y_monthly); y_ls[65:end] .+= 80.0
            m_ls = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12))
            M_SEATS._x13_estimate!(m_ls, copy(y_ls), Matrix{Float64}(undef, n, 0))
            o_ls = M_SEATS._x13_detect_outliers!(m_ls, copy(y_ls), Matrix{Float64}(undef, n, 0);
                                                 types=[M_SEATS._X13_AO, M_SEATS._X13_LS])
            @test any(o -> o.type == M_SEATS._X13_LS && o.position == 65, o_ls)
        end

        @testset "TS1-C7: Forecast MA/SMA innovations, root check & common-window auto-model" begin
            # _x13_forecast must depend on MA and SMA coefficients (previously ignored!)
            sp_f = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 4)
            mf1 = M_SEATS._X13ARIMAModel(sp_f); mf1.ma .= 0.8; mf1.sma .= 0.8
            mf2 = M_SEATS._X13ARIMAModel(sp_f); mf2.ma .= -0.8; mf2.sma .= -0.8
            fc1 = M_SEATS._x13_forecast(mf1, y_quarterly, 8)
            fc2 = M_SEATS._x13_forecast(mf2, y_quarterly, 8)
            @test maximum(abs, fc1 .- fc2) > 0.5

            # _x13_armafl! invokes _x13_check_roots and rejects non-invertible MA/non-stationary AR
            m_bad = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 0, 1, 0, 0, 0, 4))
            m_bad.ma .= 1.5
            _, _, _, _, info_bad = M_SEATS._x13_armafl!(copy(y_quarterly), m_bad, Matrix{Float64}(undef, nq, 0))
            @test info_bad != 0
            @test M_SEATS._x13_check_roots([NaN], :ma) == false

            # Pillar 3: scale invariance of _x13_auto_model order selection
            b1, _ = M_SEATS._x13_auto_model(copy(y_quarterly), 4; outliers=false)
            b2, _ = M_SEATS._x13_auto_model(100.0 .* copy(y_quarterly), 4; outliers=false)
            @test (b1.spec.p, b1.spec.d, b1.spec.q, b1.spec.P, b1.spec.D, b1.spec.Q) ==
                  (b2.spec.p, b2.spec.d, b2.spec.q, b2.spec.P, b2.spec.D, b2.spec.Q)
        end

        @testset "Wave 4B G6 & D7: _x13_armafl! short-series guard & (d, D) auto-differencing intercept" begin
            # G6: nelta <= mxlag_scaled returns (empty, 0, info=1) instead of negative Vector(undef, -3)
            spec_big = M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12)
            m_big = M_SEATS._X13ARIMAModel(spec_big)
            fy_s, fX_s, na_s, _, info_s = M_SEATS._x13_armafl!(randn(Xoshiro(20421), 5), m_big,
                                                               Matrix{Float64}(undef, 5, 0))
            @test isempty(fy_s) && size(fX_s, 1) == 0 && na_s == 0 && info_s == 1
            # Also guard short series failing at AR lag stage (n=14 > 1+12, then AR(2) needs 2 > 1)
            spec_ar = M_SEATS._X13ARIMASpec(2, 1, 0, 0, 1, 0, 12)
            m_ar = M_SEATS._X13ARIMAModel(spec_ar); m_ar.ar .= [0.3, -0.1]
            _, _, na_ar, _, info_ar = M_SEATS._x13_armafl!(randn(Xoshiro(20422), 14), m_ar,
                                                           Matrix{Float64}(undef, 14, 0))
            @test na_ar == 0 && info_ar == 1

            # D7: stationary non-zero-mean series selects d == 0, D == 0 (location-invariant!)
            rng = Xoshiro(20423)
            y_stat = randn(rng, 120)
            b_stat0, _ = M_SEATS._x13_auto_model(copy(y_stat), 4; outliers=false)
            b_stat100, _ = M_SEATS._x13_auto_model(y_stat .+ 100.0, 4; outliers=false)
            b_stat1k, _ = M_SEATS._x13_auto_model(y_stat .+ 1000.0, 4; outliers=false)
            @test b_stat0.spec.d == 0 && b_stat0.spec.D == 0
            @test b_stat100.spec.d == 0 && b_stat100.spec.D == 0
            @test b_stat1k.spec.d == 0 && b_stat1k.spec.D == 0
            @test b_stat100.sigma2 ≈ b_stat0.sigma2 rtol=1e-4
        end

        @testset "v2.2.2 regressions: EMP-020, 021, 022, 027, 028, 029, 035" begin
            # EMP-020: immutable base snapshot in _x13_expand_arma_polynomial
            c_p3, l_p3 = M_SEATS._x13_expand_arma_polynomial(Float64[], [0.5, 0.3, 0.1], 4)
            @test l_p3 == [4, 8, 12]
            @test c_p3 ≈ [0.5, 0.3, 0.1] atol=1e-12
            c_pp, l_pp = M_SEATS._x13_expand_arma_polynomial([0.1, 0.1, 0.1, 0.2], [0.5, 0.3], 4)
            idx12 = findfirst(==(12), l_pp)
            @test idx12 !== nothing
            @test c_pp[idx12] ≈ -0.06 atol=1e-12

            # EMP-021: _x13_armafl! returns info=1 when drop >= nelta; deterministic structural lags
            c_z, l_z = M_SEATS._x13_expand_arma_polynomial([0.0], [0.3], 12)
            @test l_z == [1, 12, 13]
            @test c_z ≈ [0.0, 0.3, 0.0] atol=1e-12
            rng = Xoshiro(222021)
            y36 = 100.0 .+ cumsum(randn(rng, 36))
            m_short = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(2, 1, 1, 1, 1, 1, 12))
            m_short.ar .= [0.2, -0.1]; m_short.sar .= [0.3]; m_short.ma .= [0.4]; m_short.sma .= [0.4]
            fy_sh, _, na_sh, _, info_sh = M_SEATS._x13_armafl!(copy(y36), m_short, Matrix{Float64}(undef, 36, 0))
            @test info_sh == 1
            @test na_sh == 0
            @test isempty(fy_sh)

            # EMP-022 & EMP-028: stationary d=0, D=0 intercept & SEATS mean centering
            rng = Xoshiro(222022)
            eps_stat = randn(rng, 120)
            y_stat100 = fill(100.0, 120)
            for t in 1:120
                y_stat100[t] += eps_stat[t] + (t > 1 ? 0.3 * eps_stat[t - 1] : 0.0)
            end
            y_stat100_ao = copy(y_stat100)
            y_stat100_ao[60] += 10.0
            res_ao = M_SEATS._x13_run(y_stat100_ao; frequency=12, transform=:none,
                                      model=M_SEATS._X13ARIMASpec(0, 0, 1, 0, 0, 1, 12),
                                      outliers=true, seats=true, x11=true)
            @test !any(o -> o.type == M_SEATS._X13_LS && o.position == 1, res_ao.outliers)
            @test haskey(res_ao.regression_coefficients, "Constant")
            @test isapprox(res_ao.regression_coefficients["Constant"], 100.0; atol=1.5)
            @test any(o -> o.type == M_SEATS._X13_AO && o.position == 60, res_ao.outliers)
            res_auto_ao = M_SEATS._x13_run(y_stat100_ao; frequency=12, transform=:none,
                                           model=:auto, outliers=true, seats=true, x11=true)
            @test !any(o -> o.type == M_SEATS._X13_LS && o.position == 1, res_auto_ao.outliers)

            # EMP-028: pure MA(0,0,1)(0,0,1)_12 places mean level in trend, zero mean in irregular
            m_ma = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 0, 1, 0, 0, 1, 12))
            m_ma.ma .= 0.3; m_ma.sma .= 0.2; m_ma.sigma2 = 1.0
            sr_ma = M_SEATS._x13_seats(m_ma, y_stat100, 12, M_SEATS._X13SEATSSpec())
            @test isapprox(mean(sr_ma.trend), mean(y_stat100); atol=1e-10)
            @test maximum(abs, sr_ma.seasonal) < 1e-10
            @test abs(mean(sr_ma.irregular)) < 1e-10

            # EMP-027: SEATS non-admissibility detection & X-11 fallback
            mp_adm = M_SEATS._x13_poly_multiply([1.0, -0.4], vcat(1.0, zeros(11), -0.6))
            mp_bad = M_SEATS._x13_poly_multiply([1.0, -0.4], vcat(1.0, zeros(11), 0.6))
            freqs_chk = range(0.0, Float64(π), length=2401)
            _, _, _, _, _, adm_ok = M_SEATS._x13_canonical_decomposition_checked(
                mp_adm, [1.0, -2.0, 1.0], ones(12), 1.0, freqs_chk)
            _, _, _, _, _, adm_bad = M_SEATS._x13_canonical_decomposition_checked(
                mp_bad, [1.0, -2.0, 1.0], ones(12), 1.0, freqs_chk)
            @test adm_ok == true
            @test adm_bad == false
            m_nonadm = M_SEATS._X13ARIMAModel(M_SEATS._X13ARIMASpec(0, 1, 1, 0, 1, 1, 12))
            m_nonadm.ma .= 0.4; m_nonadm.sma .= -0.6; m_nonadm.sigma2 = 1.0
            @test_throws MacroEconometricModels.SpecificationError M_SEATS._x13_seats(
                m_nonadm, copy(y_monthly), 12, M_SEATS._X13SEATSSpec(); strict_admissible=true)
            # Build a series driven by negative SMA = -0.75 so filter_x13 falls back to :x11
            rng = Xoshiro(222027)
            e_na = randn(rng, 180)
            w_na = [e_na[t] + (t > 12 ? 0.75 * e_na[t - 12] : 0.0) for t in 1:180]
            y_na = zeros(180)
            for t in 1:180
                y_na[t] = (t > 1 ? y_na[t - 1] : 0.0) + (t > 12 ? y_na[t - 12] : 0.0) -
                          (t > 13 ? y_na[t - 13] : 0.0) + w_na[t]
            end
            r_fb = @test_logs (:warn,) match_mode = :any filter_x13(
                y_na; frequency=12, method=:seats, model=(0, 1, 1, 0, 1, 1),
                transform=:none, outliers=false)
            @test r_fb.method == :x11
            @test r_fb.trend .+ r_fb.seasonal .+ r_fb.irregular ≈ y_na atol=1e-8

            # EMP-029: centered Easter regressor has zero annual mean (monthly & quarterly)
            ea_m = M_SEATS._x13_easter_regressor((2010, 1), 120, 8, 12)
            ea_q = M_SEATS._x13_easter_regressor((2010, 1), 80, 8, 4)
            @test abs(mean(ea_m)) < 1e-12
            @test abs(mean(ea_q)) < 1e-12
            @test all(yr -> abs(sum(ea_m[((yr - 1) * 12 + 1):(yr * 12)])) < 1e-12, 1:10)

            # EMP-035: _x13_enorm exact zero test & _x13_auto_model (d=1,D=1) at min n=36, s=12
            @test isapprox(M_SEATS._x13_enorm(2, [1e-11, 1e-21]), 1e-11; rtol=1e-12)
            @test M_SEATS._x13_enorm(2, [0.0, 0.0]) == 0.0
            @test isapprox(M_SEATS._x13_enorm(2, [1e-250, 1e-250]), sqrt(2.0) * 1e-250; rtol=1e-12)
            # Strong trend + strong seasonal random walk at documented min n = 36, s = 12
            rng = Xoshiro(222035)
            e36 = randn(rng, 36)
            y36_air = zeros(36)
            for t in 1:36
                y36_air[t] = (t > 1 ? y36_air[t - 1] : 0.0) +
                             (t > 12 ? y36_air[t - 12] : 0.0) -
                             (t > 13 ? y36_air[t - 13] : 0.0) + 10.0 * sin(2π * t / 12) + 0.5 * e36[t]
            end
            m36_auto, _ = M_SEATS._x13_auto_model(y36_air, 12; outliers=false, maxdiff=(1, 1))
            @test m36_auto.spec.d == 1
            @test m36_auto.spec.D == 1
        end
    end
end
