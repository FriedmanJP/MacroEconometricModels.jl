# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using StatsAPI

@testset "Unit Root Tests — ADF, KPSS & Phillips-Perron" begin

    rng = Random.Xoshiro(12345)

    function _gen_stationary(n::Int; rho::Float64=0.5, rng::AbstractRNG=rng)
        y = zeros(n)
        y[1] = randn(rng)
        for t in 2:n
            y[t] = rho * y[t-1] + randn(rng)
        end
        y
    end

    _gen_random_walk(n::Int; rng::AbstractRNG=rng) = cumsum(randn(rng, n))
    _gen_trend_stationary(n::Int; rng::AbstractRNG=rng) = 0.5 .+ 0.02 .* (1:n) .+ randn(rng, n)

    # ==========================================================================
    # ADF Test
    # ==========================================================================

    @testset "ADF Test" begin
        y_stationary = _gen_stationary(200; rho=0.5)
        result_stat = test_adf(y_stationary; trend=:constant)

        @test result_stat isa ADFResult
        @test hasfield(ADFResult, :statistic)
        @test hasfield(ADFResult, :pvalue)
        @test hasfield(ADFResult, :lags)
        @test hasfield(ADFResult, :regression)
        @test hasfield(ADFResult, :critical_values)
        @test hasfield(ADFResult, :nobs)

        @test result_stat.regression == :constant
        @test result_stat.nobs > 0
        @test haskey(result_stat.critical_values, 1)
        @test haskey(result_stat.critical_values, 5)
        @test haskey(result_stat.critical_values, 10)
        @test result_stat.pvalue < 0.50

        y_rw = _gen_random_walk(200)
        result_rw = test_adf(y_rw; trend=:constant)
        @test result_rw isa ADFResult
        @test result_rw.pvalue > 0.01

        @test test_adf(y_rw; trend=:none).regression == :none
        @test test_adf(y_rw; trend=:trend).regression == :trend

        @test test_adf(y_stationary; lags=:aic).lags >= 0
        @test test_adf(y_stationary; lags=:bic).lags >= 0
        @test test_adf(y_stationary; lags=2).lags == 2

        # HQIC lag selection criterion
        r_hqic = test_adf(cumsum(randn(Random.Xoshiro(111), 200)); lags=:hqic)
        @test r_hqic isa ADFResult
        @test r_hqic.lags >= 0 && r_hqic.pvalue >= 0.0

        # Error handling
        @test_throws ArgumentError test_adf(randn(Random.Xoshiro(71), 10); trend=:invalid)
        @test_throws ArgumentError test_adf(randn(Random.Xoshiro(72), 5))
        @test_throws ArgumentError test_adf(y_stationary; lags=:bogus)
        @test_throws ArgumentError test_adf(y_stationary; lags=-1)
        @test_throws ArgumentError test_adf(y_stationary; max_lags=-1)

        # Pillar 2: scale invariance (0.01y vs 100y)
        r_lo = test_adf(0.01 .* y_stationary; trend=:constant, lags=:aic)
        r_hi = test_adf(100.0 .* y_stationary; trend=:constant, lags=:aic)
        @test r_lo.lags == r_hi.lags
        @test r_lo.statistic ≈ r_hi.statistic atol=1e-8
        @test r_lo.pvalue ≈ r_hi.pvalue atol=1e-8

        # Integer input fallback
        @test test_adf(round.(Int, y_stationary * 10)) isa ADFResult

        # Critical values differ when lag count changes (Cheung & Lai 1995)
        cv_p0 = MacroEconometricModels.adf_critical_values(:constant, 200, 0)
        cv_p8 = MacroEconometricModels.adf_critical_values(:constant, 200, 8)
        @test cv_p0[5] != cv_p8[5]
        @test cv_p8[5] > cv_p0[5]
    end

    @testset "MacKinnon ADF p-values (T078)" begin
        ap = MacroEconometricModels.adf_pvalue
        @test isapprox(ap(-3.4335, :constant, 200, 0), 0.0100; atol=0.005)
        @test isapprox(ap(-2.8621, :constant, 200, 0), 0.0500; atol=0.005)
        @test isapprox(ap(-2.5671, :constant, 200, 0), 0.0999; atol=0.005)
        @test isapprox(ap(-2.0,    :constant, 200, 0), 0.2866; atol=0.006)
        @test isapprox(ap(-1.61,   :constant, 200, 0), 0.478;  atol=0.006)
        # Asymptotic convergence to MacKinnon (1996) surface at large T
        @test isapprox(ap(-3.4335, :constant, 100_000, 0), 0.0100; atol=0.001)
        @test isapprox(ap(-2.8621, :constant, 100_000, 0), 0.0500; atol=0.001)
        @test isapprox(ap(-2.5671, :constant, 100_000, 0), 0.0999; atol=0.001)
        @test isapprox(ap(-2.0,    :constant, 100_000, 0), 0.2866; atol=0.001)
        @test isapprox(ap(-1.61,   :constant, 100_000, 0), 0.478;  atol=0.002)
        # W4 (C5): Exact finite-sample CV / p-value parity across (reg, nobs, lags, α)
        for reg in (:none, :constant, :trend), n_cv in (30, 100, 200, 1000), l_cv in (0, 4, 8)
            cv_fs = MacroEconometricModels.adf_critical_values(reg, n_cv, l_cv)
            for (lvl, alpha) in ((1, 0.01), (5, 0.05), (10, 0.10))
                @test ap(cv_fs[lvl], reg, n_cv, l_cv) ≈ alpha atol=1e-12
                @test ap(cv_fs[lvl] - 1e-6, reg, n_cv, l_cv) < alpha
                @test ap(cv_fs[lvl] + 1e-6, reg, n_cv, l_cv) > alpha
            end
        end
        for (cvs, reg) in (((-2.5658, -1.9393, -1.6156), :none),
                           ((-3.9638, -3.4126, -3.1279), :trend))
            @test isapprox(ap(cvs[1], reg, 200, 0), 0.01; atol=0.006)
            @test isapprox(ap(cvs[2], reg, 200, 0), 0.05; atol=0.006)
            @test isapprox(ap(cvs[3], reg, 200, 0), 0.10; atol=0.006)
        end
        grid = collect(-6.0:0.25:2.0)
        pv = [ap(t, :constant, 200, 0) for t in grid]
        @test all(diff(pv) .> 0)
        @test all(0.0 .<= pv .<= 1.0)
        @test ap(-2.0, :constant, 200, 0) > 0.25
        @test !isapprox(ap(-1.94, :constant, 200, 0), 0.1236; atol=0.05)
        @test ap(0.0, :constant, 200, 0) > 0.95
        @test ap(1.0, :constant, 200, 0) > 0.99
        @test_throws ArgumentError MacroEconometricModels._mackinnon_pvalue(-2.0, :bogus)

        # TC-C01 Pillar 1: exact MacKinnon (1996, 2010) large-p continuity across tau*
        # and exact parity with N=1 cointegration response surface across all 3 cases
        mp = MacroEconometricModels._mackinnon_pvalue
        mcp = MacroEconometricModels._mackinnon_coint_pvalue
        for (reg, tstar) in ((:none, -1.04), (:constant, -1.61), (:trend, -2.89))
            p_lo = mp(tstar - 0.01, reg)
            p_hi = mp(tstar + 0.01, reg)
            @test p_lo < p_hi
            @test abs(p_hi - p_lo) < 0.025
            for tau in (-5.0, -3.5, tstar - 0.01, tstar + 0.01, -0.5, 0.0)
                @test mp(tau, reg) ≈ mcp(tau, reg, 1) atol=1e-12
            end
            # Monotone across full domain for each deterministic case
            pv_reg = [mp(x, reg) for x in -6.0:0.1:0.5]
            @test all(diff(pv_reg) .>= -1e-12)
        end
        # Regression guard for TC-C01: previously returned 0.00039 instead of 0.1691
        @test isapprox(mp(-2.88, :trend), 0.1691; atol=0.005)
        @test isapprox(mp(-1.03, :none), 0.2730; atol=0.01)
    end

    @testset "M-12 ADF fixed-sample lag selection (Ng-Perron 1995)" begin
        A = MacroEconometricModels
        rng = Xoshiro(2079)
        n = 120; max_p = 8
        e = randn(rng, n)
        y = zeros(n)
        for t in 3:n
            y[t] = 0.6 * y[t-1] + 0.3 * y[t-2] + e[t]
        end
        y[1:15] .+= 8.0
        dy = diff(y)

        # (a) Identity oracle: independent fixed-sample MLE IC (2k AIC penalty, D1)
        Yfix = dy[(max_p+1):end]; Nfix = n - 1 - max_p
        fixed_ic = function (p, crit)
            Xf = A._build_adf_matrix(y, dy, p, :constant)
            X = Xf[(max_p - p + 1):end, :]
            k = size(X, 2)
            B = X \ Yfix
            r = Yfix - X * B
            s2 = sum(abs2, r) / Nfix
            ll = -Nfix / 2 * (log(2π) + log(s2) + 1)
            crit == :aic ? -2ll + 2k : crit == :bic ? -2ll + k * log(Nfix) : -2ll + 2k * log(log(Nfix))
        end
        exp_aic = argmin([fixed_ic(p, :aic) for p in 0:max_p]) - 1
        exp_bic = argmin([fixed_ic(p, :bic) for p in 0:max_p]) - 1
        exp_hqic = argmin([fixed_ic(p, :hqic) for p in 0:max_p]) - 1
        @test A.adf_select_lags(y, max_p, :constant, :aic) == exp_aic
        @test A.adf_select_lags(y, max_p, :constant, :bic) == exp_bic
        @test A.adf_select_lags(y, max_p, :constant, :hqic) == exp_hqic

        # (b) Bug exposure: variable-sample argmin picks a different lag
        var_ic = function (p, crit)
            Xf = A._build_adf_matrix(y, dy, p, :constant)
            Yv = dy[(p+1):end]; m = length(Yv); k = size(Xf, 2)
            B = Xf \ Yv; r = Yv - Xf * B; s2 = sum(abs2, r) / m
            ll = -m / 2 * (log(2π) + log(s2) + 1)
            crit == :aic ? -2ll + 2k : -2ll + k * log(m)
        end
        var_aic = argmin([var_ic(p, :aic) for p in 0:max_p]) - 1
        @test exp_aic != var_aic

        # (c) D1: Scale-invariant QR rank check (no det(XtX) underflow at 1e-16) & criterion validation
        @test A.adf_select_lags(1e-16 .* y, 12, :constant, :aic) == A.adf_select_lags(y, 12, :constant, :aic)
        @test_throws ArgumentError A.adf_select_lags(y, 5, :constant, :bogus)

        # (d) Sanity on a pure AR(1)
        ys = _gen_stationary(200; rho=0.5, rng=Random.Xoshiro(778))
        lag = A.adf_select_lags(ys, 12, :constant, :aic)
        @test 0 <= lag <= 3
    end

    # ==========================================================================
    # KPSS Test
    # ==========================================================================

    @testset "KPSS Test" begin
        y_stationary = _gen_stationary(200; rho=0.3)
        result_stat = test_kpss(y_stationary; trend=:constant)

        @test result_stat isa KPSSResult
        @test hasfield(KPSSResult, :statistic)
        @test hasfield(KPSSResult, :pvalue)
        @test hasfield(KPSSResult, :regression)
        @test hasfield(KPSSResult, :bandwidth)

        @test result_stat.regression == :constant
        @test result_stat.bandwidth > 0
        @test result_stat.nobs > 0
        @test result_stat.pvalue > 0.01

        y_rw = _gen_random_walk(200)
        result_rw = test_kpss(y_rw; trend=:constant)
        @test result_rw isa KPSSResult
        @test result_rw.pvalue < 0.50

        y_trend = _gen_trend_stationary(200)
        @test test_kpss(y_trend; trend=:trend).regression == :trend
        @test test_kpss(y_stationary; bandwidth=5).bandwidth == 5

        @test_throws ArgumentError test_kpss(randn(Random.Xoshiro(73), 100); trend=:none)
        @test_throws ArgumentError test_kpss(randn(Random.Xoshiro(74), 5))
        @test_throws ArgumentError test_kpss(y_stationary; bandwidth=:bogus)
        @test_throws ArgumentError test_kpss(y_stationary; bandwidth=-1)
        @test_throws ArgumentError test_kpss(y_stationary; bandwidth=length(y_stationary))

        # TC-C02 Pillar 1/3: KPSS :auto uses Schwert/NW O(n^{2/9}), NOT O(n) collapse to 0.50
        r_lin = test_kpss(collect(1.0:100.0); trend=:constant, bandwidth=:auto)
        @test r_lin.bandwidth == floor(Int, 4 * (100 / 100)^(2 / 9))
        @test r_lin.statistic > 1.5
        @test r_lin.pvalue <= 0.01

        r_rw100 = test_kpss(cumsum(randn(Random.Xoshiro(1), 100)); trend=:constant, bandwidth=:auto)
        @test r_rw100.bandwidth == 4
        @test r_rw100.statistic > r_rw100.critical_values[5]
        @test r_rw100.pvalue < 0.05

        # Pillar 2: KPSS scale invariance
        rk_lo = test_kpss(0.01 .* y_stationary; trend=:constant)
        rk_hi = test_kpss(100.0 .* y_stationary; trend=:constant)
        @test rk_lo.bandwidth == rk_hi.bandwidth
        @test rk_lo.statistic ≈ rk_hi.statistic atol=1e-10

        # Pillar 4: Compact deterministic MC size (H0 stationary) & power (H1 RW)
        rng = Random.Xoshiro(202601)
        kpss_rej_h0 = 0
        for _ in 1:100
            y_h0 = _gen_stationary(150; rho=0.2, rng=rng)
            test_kpss(y_h0; trend=:constant).pvalue < 0.05 && (kpss_rej_h0 += 1)
        end
        @test 0.01 <= kpss_rej_h0 / 100 <= 0.13
        kpss_rej_h1 = 0
        for _ in 1:50
            y_h1 = cumsum(randn(rng, 150))
            test_kpss(y_h1; trend=:constant).pvalue < 0.05 && (kpss_rej_h1 += 1)
        end
        @test kpss_rej_h1 / 50 >= 0.70

        # KPSS show: <0.01 p-value on strong deterministic trend
        res_det = test_kpss(cumsum(ones(300)); trend=:constant)
        s_det = sprint(show, res_det)
        @test occursin("KPSS", s_det)
        @test occursin("<0.01", s_det) || occursin("0.01", s_det)
        @test occursin("Reject", s_det)
    end

    # ==========================================================================
    # Phillips-Perron Test
    # ==========================================================================

    @testset "Phillips-Perron Test" begin
        y_stationary = _gen_stationary(200; rho=0.5)
        result_stat = test_pp(y_stationary; trend=:constant)

        @test result_stat isa PPResult
        @test hasfield(PPResult, :statistic)
        @test hasfield(PPResult, :pvalue)
        @test hasfield(PPResult, :bandwidth)
        @test result_stat.regression == :constant
        @test result_stat.bandwidth > 0

        y_rw = _gen_random_walk(200)
        @test test_pp(y_rw; trend=:constant) isa PPResult
        @test test_pp(y_rw; trend=:none).regression == :none
        @test test_pp(y_rw; trend=:trend).regression == :trend
        @test test_pp(y_stationary; bandwidth=10).bandwidth == 10

        # PP with trend on white noise rejects decisively
        y_wn = randn(Random.Xoshiro(15004), 100)
        r_tr = test_pp(y_wn; trend=:trend)
        @test r_tr isa PPResult
        @test isfinite(r_tr.statistic) && r_tr.statistic < r_tr.critical_values[5]
        @test r_tr.regression == :trend

        # Pillar 2 & 6: PP scale invariance & bandwidth validation
        rp_lo = test_pp(0.01 .* y_stationary; trend=:constant)
        rp_hi = test_pp(100.0 .* y_stationary; trend=:constant)
        @test rp_lo.bandwidth == rp_hi.bandwidth
        @test rp_lo.statistic ≈ rp_hi.statistic atol=1e-8
        @test_throws ArgumentError test_pp(y_stationary; bandwidth=:bogus)
        @test_throws ArgumentError test_pp(y_stationary; bandwidth=-1)
    end

    # ==========================================================================
    # Critical Values, Helpers & StatsAPI Coverage
    # ==========================================================================

    @testset "Critical Values Ordering" begin
        y = randn(Random.Xoshiro(15003), 100)
        r_adf = test_adf(y)
        @test r_adf.critical_values[1] < r_adf.critical_values[5] < r_adf.critical_values[10]

        r_kpss = test_kpss(y)
        @test r_kpss.critical_values[1] > r_kpss.critical_values[5] > r_kpss.critical_values[10]

        r_pp = test_pp(y)
        @test r_pp.critical_values[1] < r_pp.critical_values[5] < r_pp.critical_values[10]
    end

    @testset "ADF / KPSS / PP StatsAPI" begin
        rng = Xoshiro(7010)
        y_s = randn(rng, 200)

        r_a = test_adf(y_s)
        @test StatsAPI.nobs(r_a) == r_a.nobs && StatsAPI.nobs(r_a) > 0
        @test StatsAPI.pvalue(r_a) == r_a.pvalue && 0.0 <= StatsAPI.pvalue(r_a) <= 1.0
        r_ac = test_adf(y_s; trend=:constant)
        @test StatsAPI.dof(r_ac) == r_ac.lags + 2
        r_an = test_adf(y_s; trend=:none)
        @test StatsAPI.dof(r_an) == r_an.lags + 1
        r_at = test_adf(y_s; trend=:trend)
        @test StatsAPI.dof(r_at) == r_at.lags + 3

        r_k = test_kpss(y_s)
        @test StatsAPI.nobs(r_k) > 0 && StatsAPI.pvalue(r_k) == r_k.pvalue
        @test StatsAPI.dof(test_kpss(y_s; trend=:constant)) == 1
        @test StatsAPI.dof(test_kpss(y_s; trend=:trend)) == 2

        r_p = test_pp(y_s)
        @test StatsAPI.nobs(r_p) > 0 && StatsAPI.pvalue(r_p) == r_p.pvalue
        @test StatsAPI.dof(test_pp(y_s; trend=:constant)) == 2
        @test StatsAPI.dof(test_pp(y_s; trend=:none)) == 1
        @test StatsAPI.dof(test_pp(y_s; trend=:trend)) == 3
    end

    @testset "Unit-Root Helper Functions (CVs, p-values, matrices, LRV)" begin
        # adf_critical_values across regression types + Float32
        for reg in (:none, :constant, :trend)
            cv = MacroEconometricModels.adf_critical_values(reg, 100)
            @test haskey(cv, 1) && haskey(cv, 5) && haskey(cv, 10)
            @test cv[1] < cv[5] < cv[10]
        end
        @test MacroEconometricModels.adf_critical_values(:constant, 200, 0, Float32)[1] isa Float32

        # adf_pvalue regions
        @test MacroEconometricModels.adf_pvalue(-10.0, :constant, 100) < 1e-6
        cv = MacroEconometricModels.adf_critical_values(:constant, 100)
        @test 0.01 < MacroEconometricModels.adf_pvalue((cv[1] + cv[5]) / 2, :constant, 100) < 0.05
        @test 0.05 < MacroEconometricModels.adf_pvalue((cv[5] + cv[10]) / 2, :constant, 100) < 0.10
        @test 0.90 < MacroEconometricModels.adf_pvalue(0.0, :constant, 100) <= 1.0
        @test MacroEconometricModels.adf_pvalue(0.0, :constant, 300) > 0.10
        @test MacroEconometricModels.adf_pvalue(5.0, :constant, 100) == 1.0
        @test MacroEconometricModels.adf_pvalue(-30.0, :trend, 100) == 0.0

        # kpss_pvalue: continuous strictly-monotone over (0, 1) (W4 C7)
        kpss_cv = MacroEconometricModels.KPSS_CRITICAL_VALUES[:constant]
        @test 0.0 <= MacroEconometricModels.kpss_pvalue(5.0, :constant) < 0.01
        @test 0.0 < MacroEconometricModels.kpss_pvalue(kpss_cv[1] + 0.1, :constant) < 0.01
        @test 0.0 <= MacroEconometricModels.kpss_pvalue(2.0, :trend) < 0.01
        @test MacroEconometricModels.kpss_pvalue(kpss_cv[1], :constant) ≈ 0.01 atol=1e-12
        @test MacroEconometricModels.kpss_pvalue(kpss_cv[5], :constant) ≈ 0.05 atol=1e-12
        @test MacroEconometricModels.kpss_pvalue(kpss_cv[10], :constant) ≈ 0.10 atol=1e-12
        @test 0.01 < MacroEconometricModels.kpss_pvalue((kpss_cv[1] + kpss_cv[5]) / 2, :constant) < 0.05
        @test 0.05 < MacroEconometricModels.kpss_pvalue((kpss_cv[5] + kpss_cv[10]) / 2, :constant) < 0.10
        @test MacroEconometricModels.kpss_pvalue(0.001, :constant) > 0.50
        @test MacroEconometricModels.kpss_pvalue(0.0, :constant) == 1.0
        @test MacroEconometricModels.kpss_pvalue(0.001, :trend) > 0.50
        kpss_ps = [MacroEconometricModels.kpss_pvalue(s, :constant) for s in 0.0:0.05:1.2]
        @test all(diff(kpss_ps) .< 0)

        # adf_select_lags all criteria
        rng = Random.Xoshiro(4242)
        y_l = cumsum(randn(rng, 200))
        for criterion in (:aic, :bic, :hqic)
            lag = MacroEconometricModels.adf_select_lags(y_l, 5, :constant, criterion)
            @test 0 <= lag <= 5
        end
        @test MacroEconometricModels.adf_select_lags(y_l, 5, :none, :bic) >= 0
        @test MacroEconometricModels.adf_select_lags(y_l, 5, :trend, :aic) >= 0

        # _build_adf_matrix
        rng = Random.Xoshiro(1111)
        y_m = cumsum(randn(rng, 100)); dy_m = diff(y_m)
        for reg in (:none, :constant, :trend), lags in (0, 1, 3)
            X = MacroEconometricModels._build_adf_matrix(y_m, dy_m, lags, reg)
            @test size(X, 1) == length(dy_m) - lags
            expected_cols = (reg == :none ? 1 : reg == :constant ? 2 : 3) + lags
            @test size(X, 2) == expected_cols
        end

        # _nw_bandwidth & _long_run_variance
        rng = Random.Xoshiro(2222)
        resid = randn(rng, 200)
        bw = MacroEconometricModels._nw_bandwidth(resid)
        @test 1 <= bw < 200
        @test MacroEconometricModels._long_run_variance(resid, bw) > 0.0
        @test MacroEconometricModels._long_run_variance(resid, 1) > 0.0

        ar_resid = zeros(200); ar_resid[1] = randn(rng)
        for t in 2:200; ar_resid[t] = 0.9 * ar_resid[t-1] + 0.1 * randn(rng); end
        @test MacroEconometricModels._nw_bandwidth(ar_resid) >= 1

        # _regression_name all branches
        @test MacroEconometricModels._regression_name(:none) == "None"
        @test MacroEconometricModels._regression_name(:constant) == "Constant"
        @test MacroEconometricModels._regression_name(:trend) == "Constant + Trend"
        @test MacroEconometricModels._regression_name(:both) == "Constant + Trend"
        @test MacroEconometricModels._regression_name(:custom) == "custom"

        # EMP-140 sibling audit: extreme scale invariance (1e-12..1e12) for ADF & PP
        rng = Random.Xoshiro(14001)
        y_ur_sc = cumsum(randn(rng, 120))
        adf_b = test_adf(y_ur_sc; trend=:trend, lags=:aic)
        pp_b = test_pp(y_ur_sc; trend=:trend)
        for sc in (1e-12, 1e12)
            adf_s = test_adf(sc .* y_ur_sc; trend=:trend, lags=:aic)
            @test adf_s.lags == adf_b.lags
            @test adf_s.statistic ≈ adf_b.statistic atol=1e-8
            @test adf_s.pvalue ≈ adf_b.pvalue atol=1e-8
            pp_s = test_pp(sc .* y_ur_sc; trend=:trend)
            @test pp_s.statistic ≈ pp_b.statistic atol=1e-8
            @test pp_s.pvalue ≈ pp_b.pvalue atol=1e-8
        end
    end

    @testset "MacKinnon (2010) cv_method vs Cheung-Lai (1995) default (#1182)" begin
        M = MacroEconometricModels
        nile = vec(load_example(:nile).data)
        r_cl = test_adf(nile; lags=1, trend=:constant)
        r_cl_explicit = test_adf(nile; lags=1, trend=:constant, cv_method=:cheung_lai)
        r_mk = test_adf(nile; lags=1, trend=:constant, cv_method=:mackinnon2010)

        # Default is 100% identical to explicit :cheung_lai
        @test r_cl.statistic == r_cl_explicit.statistic
        @test r_cl.pvalue == r_cl_explicit.pvalue
        @test r_cl.critical_values == r_cl_explicit.critical_values

        # Test statistic is invariant to cv_method; Nile T_eff = 98 benchmark matches MacKinnon (2010) Tables 2-3
        @test r_mk.nobs == 98
        @test r_mk.statistic ≈ r_cl.statistic atol=1e-12
        @test isapprox(r_mk.critical_values[1], -3.4989; atol=1e-4)
        @test isapprox(r_mk.critical_values[5], -2.8915; atol=1e-4)
        @test isapprox(r_mk.critical_values[10], -2.5828; atol=1e-4)
        @test isapprox(r_mk.pvalue, 0.001176; atol=1e-5)
        @test r_mk.critical_values[5] != r_cl.critical_values[5]
        @test r_mk.pvalue != r_cl.pvalue

        # Exact polynomial formula and ordering across all deterministic specs and sample sizes
        for reg in (:none, :constant, :trend), n_cv in (25, 98, 500)
            cv10 = M.adf_critical_values(reg, n_cv, 3; cv_method=:mackinnon2010)
            @test cv10[1] < cv10[5] < cv10[10]
            for lvl in (1, 5, 10)
                c = M.MACKINNON_2010_ADF_COEFS[reg][lvl]
                expected = c[1] + c[2] / n_cv + c[3] / n_cv^2 + c[4] / n_cv^3
                @test cv10[lvl] ≈ expected atol=1e-12
            end
            # Lag-invariant under :mackinnon2010, lag-dependent under :cheung_lai
            @test M.adf_critical_values(reg, n_cv, 0; cv_method=:mackinnon2010) == cv10
        end

        # Float32 type preservation & PP parity with lags=0
        cv_f32 = M.adf_critical_values(:constant, 98, 1, Float32; cv_method=:mackinnon2010)
        @test cv_f32[5] isa Float32
        pp_cl = test_pp(nile; trend=:constant)
        pp_mk = test_pp(nile; trend=:constant, cv_method=:mackinnon2010)
        @test pp_mk.statistic ≈ pp_cl.statistic atol=1e-12
        @test pp_mk.critical_values == M.adf_critical_values(:constant, pp_mk.nobs, 0; cv_method=:mackinnon2010)
        @test pp_mk.pvalue ≈ M._mackinnon_pvalue(pp_mk.statistic, :constant) atol=1e-12
        @test pp_mk.critical_values[5] != pp_cl.critical_values[5]

        # Scale invariance under :mackinnon2010
        r_mk_sc = test_adf(100.0 .* nile; lags=1, trend=:constant, cv_method=:mackinnon2010)
        @test r_mk_sc.statistic ≈ r_mk.statistic atol=1e-8
        @test r_mk_sc.pvalue ≈ r_mk.pvalue atol=1e-8

        # Invalid cv_method rejected everywhere
        @test_throws ArgumentError test_adf(nile; cv_method=:banana)
        @test_throws ArgumentError test_pp(nile; cv_method=:banana)
        @test_throws ArgumentError M.adf_critical_values(:constant, 100, 0; cv_method=:banana)
        @test_throws ArgumentError M.adf_pvalue(-2.5, :constant, 100, 0; cv_method=:banana)
    end
end
