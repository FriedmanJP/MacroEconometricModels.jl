# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Wave 1 (#1118) Calendar Time-Index Propagation & Frequency-Aware Date Extrapolation Suite:
- `Frequency` (`Weekly`, `SemiAnnual`), `_format_date`, numeric/fractional period vectors,
  in-place `set_dates!` `String[] -> Vector{Date}` upgrade, `xtset`, and `group_data`
- Exact analytical lag / difference / lead / `valid_range` date trimming across all
  timeseries, volatility, factor, FAVAR, LP, VAR/BVAR/SVAR, nowcast, teststat & DSGE pillars
- `forecast_dates(fc)` across Quarterly, SemiAnnual, Yearly, Monthly, Weekly & Daily
- Break/episode calendar date display (`"1898 (obs 28)"`) & `Tables.jl` / `long_table`
  `:date` / `:break_date` columns
- JLD2 v2 `save_model` / `load_model` round-trip & missing-field `serial_field_default`
"""

using Test, Random, LinearAlgebra, Dates, DataFrames, Tables, JLD2
using MacroEconometricModels
const M = MacroEconometricModels

@testset "Wave 1 (#1118) Calendar Time-Index Propagation & Forecast Extrapolation" begin
    rng = Xoshiro(111810)

    @testset "1. Frequency enum, _format_date, numeric periods, set_dates!, xtset & group_data" begin
        @test Weekly isa Frequency && SemiAnnual isa Frequency
        @test Int(Weekly) == 6 && Int(SemiAnnual) == 7

        # Quarterly unifies quarter-start (01-01) and end-of-quarter month (03-01) into YYYYQ1
        @test M._format_date(Date(1959, 1, 1), Quarterly) == "1959Q1"
        @test M._format_date(Date(1959, 3, 1), Quarterly) == "1959Q1"
        @test M._format_date(Date(1959, 6, 1), Quarterly) == "1959Q2"
        @test M._format_date(Date(1959, 10, 15), Quarterly) == "1959Q4"
        @test M._format_date(Date(2024, 2, 1), SemiAnnual) == "2024H1"
        @test M._format_date(Date(2024, 9, 1), SemiAnnual) == "2024H2"
        @test M._format_date(Date(2024, 7, 1), Monthly) == "2024-07"
        @test M._format_date(Date(1871, 1, 1), Yearly) == "1871"
        @test M._format_date(Date(2024, 7, 19), Weekly) == "2024-07-19"
        @test M._format_date(Date(2024, 7, 19), Daily) == "2024-07-19"

        # Fractional and integer numeric period vectors in TimeSeriesData, with_dates & set_dates!
        frac_q = [1960.0 + 0.25 * k for k in 0:7]
        ts_fq = TimeSeriesData(randn(rng, 8, 2); frequency=Quarterly, dates=frac_q)
        @test M._ts_dates(ts_fq) == ["1960Q1", "1960Q2", "1960Q3", "1960Q4",
                                     "1961Q1", "1961Q2", "1961Q3", "1961Q4"]
        frac_h = [2020.0, 2020.5, 2021.0, 2021.5]
        ts_fh = TimeSeriesData(randn(rng, 4, 1); frequency=SemiAnnual, dates=frac_h)
        @test M._ts_dates(ts_fh) == ["2020H1", "2020H2", "2021H1", "2021H2"]

        ts_yr = TimeSeriesData(randn(rng, 5, 1); frequency=Yearly, dates=collect(1990:1994))
        @test M._ts_dates(ts_yr) == ["1990", "1991", "1992", "1993", "1994"]

        # Undated container creates String[] dates, then set_dates! upgrades in-place to Vector{Date}
        ts_mut = TimeSeriesData(randn(rng, 6, 2); varnames=["a", "b"], frequency=Quarterly)
        @test M._ts_dates(ts_mut) === nothing
        d_Typed = [Date(2022, 1, 1) + Month(3 * k) for k in 0:5]
        set_dates!(ts_mut, d_Typed)
        @test ts_mut.dates isa Vector{Date}
        @test ts_mut.dates == d_Typed
        @test M._ts_dates(ts_mut) == ["2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2"]
        @test ts_mut["2022Q3", "a"] == ts_mut.data[3, 1]

        ts_wd = with_dates(TimeSeriesData(randn(rng, 4, 1); frequency=Quarterly), [1999.0, 1999.25, 1999.5, 1999.75])
        @test ts_wd.dates == ["1999Q1", "1999Q2", "1999Q3", "1999Q4"]

        # xtset with fractional periods & group_data on integer-year :pwt panel
        df_frac = DataFrame(id=["A", "A", "B", "B"], t=[2010.0, 2010.25, 2010.0, 2010.25], y=[1.0, 2.0, 3.0, 4.0])
        pd_frac = xtset(df_frac, :id, :t; frequency=Quarterly)
        @test pd_frac.time_labels == ["2010Q1", "2010Q2", "2010Q1", "2010Q2"]

        pwt = load_example(:pwt)
        usa = group_data(pwt, "USA")
        @test !isempty(usa.dates)
        @test usa.dates[1] == "1950" && usa.dates[end] == "2023"
        @test M._ts_dates(usa) == String[string(y) for y in 1950:2023]
    end

    @testset "2. Exact analytical date endpoints across Filters, ARIMA, Nonlinear, MIDAS & Volatility" begin
        T_obs = 80
        dts_q = [Date(2005, 1, 1) + Month(3 * k) for k in 0:(T_obs - 1)]
        exp_q = String["$(2005 + fld(k, 4))Q$(mod(k, 4) + 1)" for k in 0:(T_obs - 1)]
        y_vec = cumsum(0.3 .* randn(rng, T_obs))
        ts1 = TimeSeriesData(y_vec; varname="GDP", frequency=Quarterly, dates=dts_q)

        # Filters: full-sample vs valid_range trimmed
        r_hp = filter_hp(ts1)
        @test r_hp.dates == exp_q
        r_ham = filter_hamilton(ts1; h=8, p=4)
        @test r_ham.valid_range == 12:T_obs
        @test r_ham.dates == exp_q[12:T_obs]
        r_bk = filter_baxter_king(ts1; pl=6, pu=32, K=12)
        @test r_bk.valid_range == 13:(T_obs - 12)
        @test r_bk.dates == exp_q[13:(T_obs - 12)]
        @test filter_beveridge_nelson(ts1).dates == exp_q
        @test filter_boosted_hp(ts1).dates == exp_q
        @test filter_bandpass(ts1, 2π / 32, 2π / 6).dates == exp_q

        # ARIMA(2,1,1)
        ar = estimate_arima(ts1, 2, 1, 1)
        @test ar.dates == exp_q

        # Nonlinear models: effective post-lag sample [(max(p, d) + 1):end]
        ret_vec = diff(y_vec)
        ts_ret = TimeSeriesData(ret_vec; varname="dGDP", frequency=Quarterly, dates=dts_q[2:end])
        exp_ret = exp_q[2:end]
        m_setar = estimate_setar(ts_ret, 2; d=1)
        @test length(m_setar.dates) == m_setar.n == length(exp_ret) - 2
        @test m_setar.dates == exp_ret[3:end]
        m_thr = estimate_threshold(ts_ret, hcat(ones(length(ret_vec)), randn(rng, length(ret_vec))), ret_vec)
        @test length(m_thr.dates) == m_thr.n && m_thr.dates == exp_ret
        m_star = estimate_star(ts_ret, 2; d=1)
        @test length(m_star.dates) == m_star.n == length(exp_ret) - 2
        @test m_star.dates == exp_ret[3:end]
        m_ms = estimate_ms_ar(ts_ret, 2; k_regimes=2, max_iter=35)
        @test length(m_ms.dates) == m_ms.n == length(exp_ret) - 2
        @test m_ms.dates == exp_ret[3:end]

        # MIDAS (monthly HF -> quarterly LF)
        n_lf = 30
        dts_lf = [Date(2015, 1, 1) + Month(3 * k) for k in 0:(n_lf - 1)]
        exp_lf = String["$(2015 + fld(k, 4))Q$(mod(k, 4) + 1)" for k in 0:(n_lf - 1)]
        ts_lf = TimeSeriesData(randn(rng, n_lf); varname="GDP", frequency=Quarterly, dates=dts_lf)
        ts_hf = TimeSeriesData(randn(rng, n_lf * 3); varname="IP", frequency=Monthly,
                               dates=[Date(2015, 1, 1) + Month(k) for k in 0:(n_lf * 3 - 1)])
        mid_m = estimate_midas(ts_lf, ts_hf; m=3, K=6, p_ar=1)
        @test mid_m.dates !== nothing && length(mid_m.dates) == length(mid_m.y)
        @test mid_m.dates[end] == exp_lf[end]

        # All 12 Volatility models
        @test estimate_arch(ts_ret, 1).dates == exp_ret
        @test estimate_garch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_egarch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_gjr_garch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_figarch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_fiegarch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_igarch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_aparch(ts_ret, 1, 1).dates == exp_ret
        @test estimate_cgarch(ts_ret).dates == exp_ret
        @test estimate_sv(ts_ret; n_draws=20, burnin=10, seed=111811).dates == exp_ret

        ts_gm_hf = TimeSeriesData(0.5 .* randn(rng, 90); frequency=Monthly,
                                  dates=[Date(2017, 1, 1) + Month(k) for k in 0:89])
        gm_m = estimate_garch_midas(ts_gm_hf, randn(rng, 30); m=3, K=3)
        @test gm_m.dates !== nothing && length(gm_m.dates) == length(gm_m.ret_idx) == length(gm_m.conditional_variance)
        @test gm_m.dates[1] == "2017-10" && gm_m.dates[end] == "2024-06"

        ts_mg = TimeSeriesData(0.5 .* randn(rng, 70, 2); varnames=["r1", "r2"],
                               frequency=Quarterly, dates=dts_q[1:70])
        for est_fn in (estimate_dcc, estimate_ccc, estimate_bekk)
            mg = est_fn(ts_mg)
            @test mg.dates == exp_q[1:70]
        end
    end

    @testset "3. VAR/BVAR/SVAR (narrative calendar dates), Factor, FAVAR, LP, PVAR, Nowcast & DSGE" begin
        T_obs = 72
        dts_q = [Date(2006, 1, 1) + Month(3 * k) for k in 0:(T_obs - 1)]
        exp_q = String["$(2006 + fld(k, 4))Q$(mod(k, 4) + 1)" for k in 0:(T_obs - 1)]
        Y = randn(rng, T_obs, 3)
        for t in 2:T_obs
            Y[t, :] .+= 0.45 .* Y[t - 1, :]
        end
        ts3 = TimeSeriesData(Y; varnames=["Y", "PI", "R"], frequency=Quarterly, dates=dts_q)

        # VAR(p=3) + HD
        vm = estimate_var(ts3, 3)
        @test vm.dates == exp_q
        hd_v = historical_decomposition(vm, T_obs - 3)
        @test hd_v.dates == exp_q[4:end]

        # BVAR(p=2) + HD + Arias narrative_shock_restriction with calendar string & Date!
        bpost = estimate_bvar(ts3, 2; n_draws=30, seed=111812)
        @test bpost.dates == exp_q
        bhd = historical_decomposition(bpost; horizon=T_obs - 2)
        @test bhd.dates == exp_q[3:end]

        # Post-lag index of "2008Q3" (obs 11 in full sample => obs 9 in p=2 effective sample)
        nsr_str = narrative_shock_restriction(1, "2008Q3", :positive; model=bpost)
        nsr_dt = narrative_shock_restriction(1, Date(2008, 7, 1), :positive; model=bpost)
        @test nsr_str.dates == [9]
        @test nsr_dt.dates == [9]
        @test_throws ArgumentError narrative_shock_restriction(1, "1999Q1", :positive; model=bpost)

        # SVARModel (AB), TVPVAR, MFVAR
        sv_ab = estimate_svar(vm, recursive_pattern(3))
        @test sv_ab.dates == exp_q
        tvp = estimate_tvpvar(ts3, 1; n_draws=12, burnin=8, n_train=15, seed=111813)
        @test tvp.dates == exp_q
        Y_mf = copy(Y); Y_mf[1:3:end, 3] .= Y_mf[1:3:end, 3]; Y_mf[2:3:end, 3] .= NaN; Y_mf[3:3:end, 3] .= NaN
        ts_mf = TimeSeriesData(Y_mf; varnames=["M1", "M2", "Q1"], frequency=Monthly,
                               dates=[Date(2018, 1, 1) + Month(k) for k in 0:(T_obs - 1)])
        mfp = estimate_mfvar(ts_mf, 1; low_freq=[3], n_draws=12, burnin=8, seed=111814)
        @test mfp.dates !== nothing && mfp.dates[1] == "2018-01"

        # Factor, GDFM, SDFM, FAVAR, BayesianFAVAR, GaR
        @test estimate_factors(ts3, 2).dates == exp_q
        @test estimate_dynamic_factors(ts3, 1, 1).dates == exp_q
        @test estimate_gdfm(ts3, 1; r=2).dates == exp_q
        @test estimate_structural_dfm(ts3, 1; r=2, p=1, H=6).dates == exp_q
        @test estimate_favar(ts3, [3], 1, 1).dates == exp_q
        @test estimate_favar(ts3, [3], 1, 1; method=:bayesian, n_draws=15, burnin=10, seed=111815).dates == exp_q
        gar = growth_at_risk(ts3, 1, 2; r=1, seed=111816)
        @test gar.dates !== nothing && length(gar.dates) == gar.n_eff && gar.dates[end] == exp_q[end]

        # LP family + StructuralLP HD
        @test estimate_lp(ts3, 1, 4; lags=2).dates == exp_q
        @test estimate_smooth_lp(ts3, 1, 4; lags=2).dates == exp_q
        @test estimate_state_lp(ts3, 1, ts3.data[:, 3], 4; lags=2).dates == exp_q
        Z_iv = ts3.data[:, 1:1] .+ 0.2 .* randn(rng, T_obs, 1)
        @test estimate_lp_iv(ts3, 1, Z_iv, 4; lags=2).dates == exp_q
        trt = collect(ts3.data[:, 1] .> 0.0)
        @test estimate_propensity_lp(ts3, trt, ts3.data[:, 2:3], 4).dates == exp_q
        @test estimate_doubly_robust_lp(ts3, trt, ts3.data[:, 2:3], 4).dates == exp_q
        slp = estimate_structural_lp(ts3, 4; lags=2, var_lags=2)
        @test slp.dates == exp_q
        hd_slp = historical_decomposition(slp)
        @test hd_slp.dates !== nothing && length(hd_slp.dates) == hd_slp.T_eff
        @test hd_slp.dates[end] == exp_q[end]

        # PVAR
        grun = load_example(:grunfeld)
        pvm = estimate_pvar(grun, 1; dependent_vars=grun.varnames[1:2], transformation=:fd)
        @test pvm.dates !== nothing && pvm.dates[1] == "1935" && pvm.dates[end] == "1954"

        # NowcastNews with TimeSeriesData & calendar-stamped release names
        dts_m = [Date(2020, 1, 1) + Month(k) for k in 0:35]
        X_new = randn(rng, 36, 4)
        X_old = copy(X_new)
        X_old[35, 2] = NaN
        X_old[36, 1:3] .= NaN
        X_new[36, 4] = NaN
        X_old[36, 4] = NaN
        ts_old = TimeSeriesData(X_old; varnames=["IP", "EMP", "SALES", "GDP"], frequency=Monthly, dates=dts_m)
        ts_new = TimeSeriesData(X_new; varnames=["IP", "EMP", "SALES", "GDP"], frequency=Monthly, dates=dts_m)
        nc_dfm = estimate_nowcast_dfm(ts_old, 3, 1; r=1, p=1)
        nn = nowcast_news(nc_dfm, ts_old, ts_new, "2022-12")
        @test any(s -> occursin("2022-11", s) || occursin("2022-12", s), nn.variable_names)
        @test any(s -> occursin("IP", s) || occursin("EMP", s), nn.variable_names)

        # StateSpace & DSGE smoother + bind_data prefilter trim + DSGE/DSGE-VAR HD
        ts1_ss = TimeSeriesData(ts3.data[:, 1]; varname="Y", frequency=Quarterly, dates=dts_q)
        ssm = estimate_local_level(ts1_ss)
        @test ssm.dates == exp_q
        @test estimate_local_linear_trend(ts1_ss).dates == exp_q

        spec_ar = M._suppress_warnings() do
            @model W1TimePropAR1 linear=true begin
                @parameters rho = 0.7
                @variables y
                @shocks eps_y
                @equations begin
                    y[t] = rho * y[t - 1] + eps_y[t]
                end
            end
        end
        sol_ar = solve(spec_ar)
        ts_dsge = TimeSeriesData(ts3.data[:, 1:1]; varnames=["y"], frequency=Quarterly, dates=dts_q)
        hd_dsge = historical_decomposition(sol_ar, ts_dsge, [:y])
        @test hd_dsge.dates == exp_q
        ks_dsge = smoother(sol_ar, ts_dsge, [:y])
        @test ks_dsge.dates == exp_q

        obs_ar = @observe W1TimePropObs begin
            y[t] ~ y[t]
        end
        bound_fd = bind_data(obs_ar, ts_dsge; prefilter=:first_difference)
        @test bound_fd.dates == exp_q[2:end]

        dv_post = estimate_dsge_var(sol_ar, ts_dsge, 1; lambda=2.0, observables=[:y], n_draws=15, seed=111817)
        @test dv_post.dates == exp_q
        hd_dv = historical_decomposition(dv_post)
        @test hd_dv.dates == exp_q[2:end]
    end

    @testset "4. forecast_dates(fc) across Q, H, Y, M, W, D & cadence-inferred ISO dates" begin
        fqd = load_example(:fred_qd)
        ts_q = TimeSeriesData(randn(rng, 20, 2); varnames=["a", "b"], frequency=Quarterly,
                              dates=fqd.dates[(end - 19):end])
        fc_q = forecast(estimate_var(ts_q, 1), 4)
        @test forecast_dates(fc_q) == ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]

        nile = load_example(:nile)
        fc_y = forecast(estimate_arima(nile, 1, 0, 0), 3)
        @test forecast_dates(fc_y) == ["1971", "1972", "1973"]

        ts_h = TimeSeriesData(randn(rng, 16, 1); frequency=SemiAnnual,
                              dates=[Date(2017, 1, 1) + Month(6 * k) for k in 0:15])
        fc_h = forecast(estimate_arima(ts_h, 1, 0, 0), 3)
        @test forecast_dates(fc_h) == ["2025H1", "2025H2", "2026H1"]

        ts_m = TimeSeriesData(randn(rng, 24, 1); frequency=Monthly,
                              dates=[Date(2023, 1, 1) + Month(k) for k in 0:23])
        fc_m = forecast(estimate_arima(ts_m, 1, 0, 0), 3)
        @test forecast_dates(fc_m) == ["2025-01", "2025-02", "2025-03"]

        ts_w = TimeSeriesData(randn(rng, 30, 1); frequency=Weekly,
                              dates=[Date(2024, 1, 7) + Week(k) for k in 0:29])
        fc_w = forecast(estimate_arima(ts_w, 1, 0, 0), 2)
        @test forecast_dates(fc_w) == [Dates.format(ts_w.dates[end] + Week(1), "yyyy-mm-dd"),
                                       Dates.format(ts_w.dates[end] + Week(2), "yyyy-mm-dd")]

        ts_d = TimeSeriesData(randn(rng, 30, 1); frequency=Daily,
                              dates=[Date(2024, 5, 1) + Day(k) for k in 0:29])
        fc_d = forecast(estimate_arima(ts_d, 1, 0, 0), 2)
        @test forecast_dates(fc_d) == ["2024-05-31", "2024-06-01"]

        # Undated forecast returns nothing
        fc_undated = forecast(estimate_arima(randn(rng, 30), 1, 0, 0), 4)
        @test forecast_dates(fc_undated) === nothing
    end

    @testset "5. Break/episode show display, Tables.jl / long_table :date & :break_date, JLD2 v2 compat" begin
        nile = load_example(:nile)
        za_nile = test_za(nile)
        @test za_nile.break_index == 27
        @test occursin("1897 (obs 27)", sprint(show, za_nile))
        cols_za = Tables.columns(za_nile)
        @test haskey(cols_za, :break_date)
        @test cols_za.break_date == ["1897"]
        @test :break_date in propertynames(DataFrame(za_nile))
        # Undated ZAResult omits :break_date
        za_raw = test_za(nile.data[:, 1])
        @test !haskey(Tables.columns(za_raw), :break_date)

        # LMUnitRootResult, ADF2BreakResult, FactorBreakResult, BubbleResult show & tables
        lm_n = test_lm_unitroot(nile; breaks=1)
        @test lm_n.dates !== nothing
        @test occursin("(obs $(lm_n.break_dates[1]))", sprint(show, lm_n))
        @test haskey(Tables.columns(lm_n), :break_date)

        a2_n = test_adf_2break(nile; trend=:level, max_lags=1)
        @test occursin("(obs $(a2_n.break1))", sprint(show, a2_n))
        @test haskey(Tables.columns(a2_n), :break_date_1)
        @test haskey(Tables.columns(a2_n), :break_date_2)

        ts_fb = TimeSeriesData(randn(rng, 50, 4); frequency=Yearly, dates=collect(1971:2020))
        fb_r = test_factor_break(ts_fb, 2)
        @test fb_r.dates == String[string(y) for y in 1971:2020]
        if fb_r.break_date !== nothing
            @test occursin("$(fb_r.dates[fb_r.break_date]) (obs $(fb_r.break_date))", sprint(show, fb_r))
        end
        @test haskey(Tables.columns(fb_r), :break_date)

        bub = BubbleResult(:gsadf, 2.5, 0.01, Dict(1 => 2.2, 5 => 1.5, 10 => 1.2),
                           fill(0.5, 10), fill(1.5, 10),
                           collect(11:20), Tuple{Int,Int}[(12, 15)], 0.2, 1, :asymptotic, 25, 20,
                           String[string(1980 + k) for k in 1:20])
        @test occursin("1992 (obs 12) – 1995 (obs 15)", sprint(show, bub))
        @test haskey(Tables.columns(bub), :break_date)

        # Tables.jl & long_table :date on TimeSeriesData, FilterResult, Forecast & HD
        @test haskey(Tables.columns(nile), :date)
        @test DataFrame(nile).date[1] == Date(1871, 1, 1)
        @test DataFrame(group_data(load_example(:pwt), "USA")).date[1] == "1950"
        @test !haskey(Tables.columns(TimeSeriesData(randn(rng, 10, 2))), :date)
        hp_n = filter_hp(nile)
        @test haskey(Tables.columns(hp_n), :date) && DataFrame(hp_n).date[1] == "1871"
        fc_n = forecast(estimate_arima(nile, 1, 0, 0), 3)
        @test long_table(fc_n).date == ["1971", "1972", "1973"]
        @test Tables.columns(fc_n).date == ["1971", "1972", "1973"]

        # JLD2 v2 save_model / load_model round-trip + legacy v2 payload missing "dates"
        ts_b = TimeSeriesData(randn(rng, 32, 2); varnames=["x", "y"], frequency=Quarterly,
                              dates=[Date(2016, 1, 1) + Month(3 * k) for k in 0:31])
        bp = estimate_bvar(ts_b, 1; n_draws=15, seed=111818)
        g_mod = estimate_garch(TimeSeriesData(ts_b.data[:, 1]; frequency=Quarterly, dates=ts_b.dates), 1, 1)
        mktempdir() do dir
            p_bp = joinpath(dir, "bp_dated.jld2")
            save_model(bp, p_bp)
            bp_loaded = load_model(p_bp)
            @test bp_loaded.dates == bp.dates
            @test reproduce(bp_loaded).matched

            # Simulate legacy v2 payload dictionary stripped of "dates"
            c_legacy = M._build_container(g_mod)
            delete!(c_legacy["payload"], "dates")
            g_legacy = M._from_serializable(GARCHModel, c_legacy["payload"], M.SERIALIZATION_FORMAT_VERSION)
            @test g_legacy isa GARCHModel{Float64}
            @test g_legacy.dates === nothing
            @test g_legacy.omega == g_mod.omega
        end
    end
end
