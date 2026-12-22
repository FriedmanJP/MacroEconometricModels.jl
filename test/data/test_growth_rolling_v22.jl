# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using MacroEconometricModels
using Random
using Statistics
using Test

@testset "Growth, Lag/Lead/Diff & Rolling Operators (v2.2)" begin

    # =========================================================================
    # Shared Deterministic Fixtures
    # =========================================================================
    ts_simple = TimeSeriesData(
        hcat(collect(1.0:10.0), [10.0 + 2.0 * t + 0.5 * t^2 for t in 1:10]);
        varnames=["x", "y"],
        frequency=Quarterly,
        tcode=[5, 2],
        dates=["2020Q1", "2020Q2", "2020Q3", "2020Q4",
               "2021Q1", "2021Q2", "2021Q3", "2021Q4",
               "2022Q1", "2022Q2"],
        desc="Quarterly test fixture",
        vardesc=Dict("x" => "Linear index", "y" => "Quadratic series"),
        source_refs=[:test_ref],
    )

    df_dec = DataFrame(
        id = ["A", "A", "A", "A", "B", "B", "B"],
        yr = [1970, 1975, 1985, 1990, 1970, 1975, 1980],
        y  = [10.0, 20.0, 40.0, 50.0, 100.0, 110.0, 121.0],
        z  = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    )
    pd_dec = xtset(df_dec, :id, :yr; frequency=Yearly, tcode=[5, 1], desc="Decadal panel")

    # =========================================================================
    # 1. Pillar 1 — lag_data & lead_data Oracles + Round-Trip
    # =========================================================================
    @testset "lag_data and lead_data exact identities" begin
        l1 = lag_data(ts_simple, 1)
        @test varnames(l1) == ["x", "y"]
        @test isnan(l1[1, :x]) && isnan(l1[1, :y])
        @test l1[2:10, :x] == ts_simple[1:9, :x]
        @test l1[2:10, :y] == ts_simple[1:9, :y]
        @test l1.tcode == [5, 2]
        @test l1.dates == ts_simple.dates
        @test l1.frequency == Quarterly
        @test desc(l1) == "Quarterly test fixture"
        @test l1.source_refs == [:test_ref]

        # k = 0 identity (non-aliasing copy)
        l0 = lag_data(ts_simple, 0)
        @test l0.data == ts_simple.data
        l0.data[1, 1] = -999.0
        @test ts_simple.data[1, 1] == 1.0

        # Multi-lag + keep_original + custom suffix + vardesc
        lm = lag_data(ts_simple, [1, 3]; vars=[:x], keep_original=true)
        @test varnames(lm) == ["x", "y", "x_lag1", "x_lag3"]
        @test lm[4:10, :x_lag3] == ts_simple[1:7, :x]
        @test all(isnan, lm[1:3, :x_lag3])
        @test occursin("Lag 3 of x", vardesc(lm, :x_lag3))
        @test occursin("Linear index", vardesc(lm, :x_lag3))

        lsuf = lag_data(ts_simple, 2; vars="y", suffix="_L2")
        @test varnames(lsuf) == ["y_L2"]
        @test lsuf[3:10, 1] == ts_simple[1:8, :y]

        # lead_data & exact inverse pairs lag(lead(x, k), k) and lead(lag(x, k), k)
        f2 = lead_data(ts_simple, 2)
        @test all(isnan, f2[9:10, :x])
        @test f2[1:8, :x] == ts_simple[3:10, :x]
        rt = lag_data(f2, 2)
        @test all(isnan, rt[1:2, :x])
        @test rt[3:10, :x] == ts_simple[3:10, :x]
        rt_sym = lead_data(lag_data(ts_simple, 2), 2)
        @test all(isnan, rt_sym[9:10, :x])
        @test rt_sym[1:8, :x] == ts_simple[1:8, :x]

        fm = lead_data(ts_simple, [1, 2]; vars=:y, keep_original=true)
        @test varnames(fm) == ["x", "y", "y_lead1", "y_lead2"]
        @test occursin("Lead 2 of y", vardesc(fm, :y_lead2))
        @test fm[1:8, :y_lead2] == ts_simple[3:10, :y]

        # drop_na trims leading NaNs and keeps aligned dates/time_index
        ld = lag_data(ts_simple, 2; vars=:x, drop_na=true)
        @test nobs(ld) == 8
        @test ld.dates == ts_simple.dates[3:10]
        @test ld.time_index == ts_simple.time_index[3:10]
        @test ld[:, :x] == ts_simple[1:8, :x]

        # Multi-lag vector with keep_original=false & custom suffix
        lvec = lag_data(ts_simple, [1, 2]; vars=[:x], suffix="_p")
        @test varnames(lvec) == ["x_p1", "x_p2"]
    end

    # =========================================================================
    # 2. Pillar 1 — diff_data & Base.diff
    # =========================================================================
    @testset "diff_data and Base.diff exact identities" begin
        d1 = diff_data(ts_simple)
        @test d1.tcode == [1, 1]
        @test isnan(d1[1, :x])
        @test d1[2:10, :x] == fill(1.0, 9)
        @test d1.data !== ts_simple.data

        # Second difference of quadratic 10 + 2t + 0.5t^2 is identically 1.0
        d2 = diff_data(ts_simple; k=1, order=2, vars=:y)
        @test all(isnan, d2[1:2, :y])
        @test isapprox(d2[3:10, :y], fill(1.0, 8); atol=1e-12)
        @test d2.tcode == [1]

        # Seasonal lag-4 difference: y_{t} - y_{t-4} = 8 + 4t - 8 = 4t
        d4 = diff_data(ts_simple; k=4, vars=:x)
        @test all(isnan, d4[1:4, :x])
        @test d4[5:10, :x] == fill(4.0, 6)

        # Base.diff parity
        bd = diff(ts_simple; dims=1, k=2, order=1)
        dd = diff_data(ts_simple; k=2, order=1)
        @test isequal(bd.data, dd.data)
        @test bd.tcode == [1, 1]

        # Log difference on exact exponential path
        ts_exp = TimeSeriesData(
            exp.(1.5 .+ 0.03 .* collect(1.0:12.0));
            varname="gdp", frequency=Quarterly, tcode=[5],
        )
        dlog = diff_data(ts_exp; log_diff=true)
        @test isnan(dlog[1, 1])
        @test isapprox(dlog[2:12, 1], fill(0.03, 11); atol=1e-12)
        dlog2 = diff_data(ts_exp; log_diff=true, order=2, drop_na=true)
        @test nobs(dlog2) == 10
        @test isapprox(dlog2[:, 1], zeros(10); atol=1e-12)
    end

    # =========================================================================
    # 3. Pillar 1 — compute_growth (All 6 Kinds & Frequencies)
    # =========================================================================
    @testset "compute_growth exact formulas and seasonal inference" begin
        g_true = 0.02
        y_q = 100.0 .* ((1.0 + g_true) .^ collect(0:15))
        ts_q = TimeSeriesData(y_q; varname="y", frequency=Quarterly, tcode=[5])

        gp = compute_growth(ts_q; kind=:pct)
        gl = compute_growth(ts_q; kind=:log)
        gal = compute_growth(ts_q; kind=:ann_log)
        gap = compute_growth(ts_q; kind=:ann_pct)
        gyl = compute_growth(ts_q; kind=:yoy_log)
        gyp = compute_growth(ts_q; kind=:yoy_pct)

        @test gp.tcode == [1] && gal.tcode == [1] && gyp.tcode == [1]
        @test isnan(gp[1, 1]) && all(isnan, gyp[1:4, 1])
        @test isapprox(gp[2:16, 1], fill(2.0, 15); atol=1e-12)
        @test isapprox(gl[2:16, 1], fill(100.0 * log(1.02), 15); atol=1e-12)
        @test isapprox(gal[2:16, 1], fill(400.0 * log(1.02), 15); atol=1e-12)
        @test isapprox(gap[2:16, 1], fill(100.0 * (1.02^4 - 1.0), 15); atol=1e-12)
        @test isapprox(gyl[5:16, 1], fill(400.0 * log(1.02), 12); atol=1e-12)
        @test isapprox(gyp[5:16, 1], fill(100.0 * (1.02^4 - 1.0), 12); atol=1e-12)

        # Compounding identity: (1 + g_pct/100)^(m/s) - 1 == g_ann_pct/100
        @test isapprox((1.0 .+ gp[2:16, 1] ./ 100.0) .^ 4 .- 1.0, gap[2:16, 1] ./ 100.0; atol=1e-12)
        @test isapprox(4.0 .* gl[2:16, 1], gal[2:16, 1]; atol=1e-12)

        # Auto-inferred seasonal factor across every supported Frequency
        for (freq, m_exp) in ((Yearly, 1), (SemiAnnual, 2), (Quarterly, 4),
                              (Monthly, 12), (Weekly, 52), (Daily, 252))
            y_f = 50.0 .* (1.001 .^ collect(0:(m_exp + 2)))
            ts_f = TimeSeriesData(y_f; varname="v", frequency=freq)
            ga = compute_growth(ts_f; kind=:ann_log, scale=1.0)
            @test isapprox(ga[2, 1], m_exp * log(1.001); atol=1e-12)
            gy = compute_growth(ts_f; kind=:yoy_pct, scale=1.0)
            @test all(isnan, gy[1:m_exp, 1])
            @test isapprox(gy[m_exp + 1, 1], 1.001^m_exp - 1.0; atol=1e-12)
        end

        # Explicit span, scale, annualize_factor overrides + drop_na
        g_ovr = compute_growth(ts_q; kind=:ann_log, span=2, scale=1.0,
                               annualize_factor=8.0, drop_na=true)
        @test nobs(g_ovr) == 14
        @test isapprox(g_ovr[:, 1], fill(4.0 * 2.0 * log(1.02), 14); atol=1e-12)
    end

    # =========================================================================
    # 4. Pillar 1 — rolling_stats & rolling_corr Oracles
    # =========================================================================
    @testset "rolling_stats and rolling_corr exact oracles" begin
        vals = [2.0, 4.0, NaN, 8.0, 10.0, 14.0, 16.0, 20.0]
        ts_r = TimeSeriesData(vals; varname="v", frequency=Quarterly)

        # Trailing window W=4, min_obs=2 oracle against Statistics
        for st in (:mean, :std, :var, :median, :quantile, :min, :max, :sum, :iqr)
            out = rolling_stats(ts_r, 4; stat=st, q=0.25, min_obs=2, align=:right)
            @test out.tcode == [1]
            for i in 1:length(vals)
                w = filter(isfinite, vals[max(1, i - 3):i])
                expected = if length(w) < 2
                    NaN
                elseif st === :mean
                    mean(w)
                elseif st === :std
                    std(w)
                elseif st === :var
                    var(w)
                elseif st === :median
                    median(w)
                elseif st === :quantile
                    quantile(w, 0.25)
                elseif st === :min
                    minimum(w)
                elseif st === :max
                    maximum(w)
                elseif st === :sum
                    sum(w)
                else
                    quantile(w, 0.75) - quantile(w, 0.25)
                end
                if isnan(expected)
                    @test isnan(out[i, 1])
                else
                    @test isapprox(out[i, 1], expected; atol=1e-12)
                end
            end
        end

        # Custom function oracle
        r_rng = rolling_stats(ts_r, 3; stat=v -> maximum(v) - minimum(v), min_obs=2)
        @test isapprox(r_rng[2, 1], 2.0; atol=1e-12)
        @test isapprox(r_rng[4, 1], 4.0; atol=1e-12)  # [4, NaN, 8] -> 8 - 4

        # Center alignment: odd W=3 symmetric & even W=4 [i-2..i+1]
        r_c3 = rolling_stats(ts_r, 3; stat=:mean, min_obs=3, align=:center)
        @test isnan(r_c3[1, 1]) && isnan(r_c3[3, 1]) && isnan(r_c3[8, 1])
        @test isapprox(r_c3[6, 1], mean([10.0, 14.0, 16.0]); atol=1e-12)
        r_c4 = rolling_stats(ts_r, 4; stat=:sum, min_obs=4, align=:center)
        @test isapprox(r_c4[6, 1], sum([8.0, 10.0, 14.0, 16.0]); atol=1e-12)
        @test isnan(r_c4[8, 1])

        # rolling_corr exact +1, -1, constant NaN, symmetry, and huge-offset stability
        xx = collect(1.0:12.0)
        ts_c = TimeSeriesData(
            hcat(1e8 .+ xx, 1e8 .+ 3.0 .* xx .- 5.0, 1e8 .- 2.0 .* xx, fill(7.0, 12));
            varnames=["a", "pos", "neg", "cst"],
        )
        rc_pos = rolling_corr(ts_c, :a, :pos, 5)
        rc_neg = rolling_corr(ts_c, :a, :neg, 5)
        rc_cst = rolling_corr(ts_c, :a, :cst, 5)
        rc_sym = rolling_corr(ts_c, :pos, :a, 5; name="my_corr")
        @test varnames(rc_pos) == ["corr_a_pos"]
        @test varnames(rc_sym) == ["my_corr"]
        @test all(isnan, rc_pos[1:4, 1])
        @test isapprox(rc_pos[5:12, 1], ones(8); atol=1e-10)
        @test isapprox(rc_neg[5:12, 1], -ones(8); atol=1e-10)
        @test all(isnan, rc_cst[:, 1])
        @test isapprox(rc_pos[5:12, 1], rc_sym[5:12, 1]; atol=1e-12)

        # Oracle check against Statistics.cor on noisy series + missing pair
        rng = Xoshiro(202612)
        xa = randn(rng, 20)
        ya = 0.6 .* xa .+ 0.8 .* randn(rng, 20)
        xa[7] = NaN
        ts_cn = TimeSeriesData(hcat(xa, ya); varnames=["x", "y"])
        rc_n = rolling_corr(ts_cn, :x, :y, 6; min_obs=3, align=:center)
        for i in 1:20
            lo, hi = max(1, i - 3), min(20, i + 2)
            idx = [p for p in lo:hi if isfinite(xa[p]) && isfinite(ya[p])]
            if length(idx) < 3
                @test isnan(rc_n[i, 1])
            else
                @test isapprox(rc_n[i, 1], cor(xa[idx], ya[idx]); atol=1e-12)
                @test -1.0 <= rc_n[i, 1] <= 1.0
            end
        end
    end

    # =========================================================================
    # 5. Pillar 1 — cumulate_data & compute_ratio (All 3 Containers)
    # =========================================================================
    @testset "cumulate_data and compute_ratio identities" begin
        # cumulate_data(:sum) inverts diff_data
        d1 = diff_data(ts_simple; vars=:y, drop_na=true)
        cs_y = cumulate_data(d1; op=:sum)
        @test cs_y.tcode == [1]
        @test isapprox(cs_y[:, 1] .+ ts_simple[1, :y], ts_simple[2:10, :y]; atol=1e-12)

        # skip_nan=true vs skip_nan=false
        ts_nan = TimeSeriesData([1.0, NaN, 2.0, 3.0]; varname="v")
        c_skip = cumulate_data(ts_nan; op=:sum, skip_nan=true)
        c_prop = cumulate_data(ts_nan; op=:sum, skip_nan=false)
        @test c_skip[1, 1] == 1.0 && isnan(c_skip[2, 1]) && c_skip[3, 1] == 3.0 && c_skip[4, 1] == 6.0
        @test c_prop[1, 1] == 1.0 && all(isnan, c_prop[2:4, 1])

        # :prod vs :log_return exact compounding identity + log1p precision
        rets = [0.05, -0.02, 0.04, 0.01]
        ts_ret = TimeSeriesData(hcat(rets, 1.0 .+ rets); varnames=["r", "gross"])
        c_logr = cumulate_data(ts_ret; op=:log_return, vars=:r)
        c_prod = cumulate_data(ts_ret; op=:prod, vars=:gross)
        @test isapprox(exp.(c_logr[:, 1]), c_prod[:, 1]; atol=1e-12)
        @test isapprox(c_prod[:, 1], cumprod(1.0 .+ rets); atol=1e-12)

        ts_tiny = TimeSeriesData(fill(1e-10, 5); varname="r")
        c_tiny = cumulate_data(ts_tiny; op=:log_return)
        @test isapprox(c_tiny[5, 1], 5.0 * log1p(1e-10); atol=1e-22)

        # compute_ratio across TimeSeriesData, PanelData, and CrossSectionData
        r_ts = compute_ratio(ts_simple, :y, :x; scale=100.0, name="yx_pct")
        @test varnames(r_ts) == ["x", "y", "yx_pct"]
        @test isapprox(r_ts[:, :yx_pct], 100.0 .* ts_simple[:, :y] ./ ts_simple[:, :x]; atol=1e-12)
        @test r_ts.tcode == [5, 2, 1]

        r_log = compute_ratio(ts_simple, :y, :x; log_scale=true, scale=1.0, append=false)
        @test varnames(r_log) == ["log_y_to_x"]
        @test isapprox(r_log[:, 1], log.(ts_simple[:, :y] ./ ts_simple[:, :x]); atol=1e-12)

        r_pd = compute_ratio(pd_dec, :y, :z; append=true)
        @test varnames(r_pd) == ["y", "z", "y_to_z"]
        @test isapprox(r_pd[:, :y_to_z], pd_dec[:, :y] ./ pd_dec[:, :z]; atol=1e-12)
        @test r_pd.group_names == pd_dec.group_names

        cs = CrossSectionData(
            [10.0 2.0; 15.0 0.0; 20.0 5.0];
            varnames=["debt", "gdp"],
            obs_labels=["USA", "JPN", "DEU"],
            weights=[0.5, 0.3, 0.2],
        )
        r_cs = compute_ratio(cs, :debt, :gdp; scale=100.0, name="d_g")
        @test varnames(r_cs) == ["debt", "gdp", "d_g"]
        @test r_cs.obs_labels == ["USA", "JPN", "DEU"]
        @test r_cs.weights == [0.5, 0.3, 0.2]
        @test r_cs[1, :d_g] ≈ 500.0 && isnan(r_cs[2, :d_g]) && r_cs[3, :d_g] ≈ 400.0
        r_cs_only = compute_ratio(cs, :debt, :gdp; append=false)
        @test r_cs_only.n_vars == 1 && r_cs_only.obs_labels == ["USA", "JPN", "DEU"]
        @test r_cs_only.weights == [0.5, 0.3, 0.2]
    end

    # =========================================================================
    # 6. Pillar 2 — Scale Invariance, Equivariance & Panel Row-Order Invariance
    # =========================================================================
    @testset "Invariance, equivariance and kwarg sensitivity" begin
        c_scale = 50.0
        ts_sc = TimeSeriesData(c_scale .* ts_simple.data;
                               varnames=copy(ts_simple.varnames),
                               frequency=Quarterly, dates=copy(ts_simple.dates))

        for knd in (:log, :pct, :ann_log, :ann_pct, :yoy_log, :yoy_pct)
            g1 = compute_growth(ts_simple; kind=knd)
            g2 = compute_growth(ts_sc; kind=knd)
            @test isapprox(g1.data, g2.data; atol=1e-10, nans=true)
        end
        @test isapprox(rolling_corr(ts_simple, :x, :y, 4).data,
                       rolling_corr(ts_sc, :x, :y, 4).data; atol=1e-11, nans=true)
        @test isapprox(compute_ratio(ts_simple, :y, :x; append=false).data,
                       compute_ratio(ts_sc, :y, :x; append=false).data; atol=1e-12)
        @test isapprox(lag_data(ts_sc, 2).data, c_scale .* lag_data(ts_simple, 2).data;
                       atol=1e-12, nans=true)
        @test isapprox(diff_data(ts_sc; order=2).data, c_scale .* diff_data(ts_simple; order=2).data;
                       atol=1e-12, nans=true)
        @test isapprox(rolling_stats(ts_sc, 3; stat=:mean).data,
                       c_scale .* rolling_stats(ts_simple, 3; stat=:mean).data; atol=1e-12, nans=true)
        @test isapprox(rolling_stats(ts_sc, 3; stat=:var).data,
                       (c_scale^2) .* rolling_stats(ts_simple, 3; stat=:var).data; atol=1e-10, nans=true)

        # Panel row-permutation invariance (shuffled rows yield identical values per (g, t))
        perm = [7, 2, 5, 1, 6, 4, 3]
        pd_perm = PanelData{Float64}(
            pd_dec.data[perm, :], copy(pd_dec.varnames), pd_dec.frequency, copy(pd_dec.tcode),
            pd_dec.group_id[perm], pd_dec.time_id[perm], nothing, copy(pd_dec.group_names),
            pd_dec.n_groups, pd_dec.n_vars, pd_dec.T_obs, pd_dec.balanced,
            pd_dec.desc, copy(pd_dec.vardesc), copy(pd_dec.source_refs), nothing,
        )
        inv_perm = invperm(perm)
        for op_fn in (d -> lag_data(d, 1),
                      d -> lead_data(d, 1),
                      d -> diff_data(d),
                      d -> compute_growth(d; kind=:pct),
                      d -> rolling_stats(d, 2; stat=:mean),
                      d -> rolling_corr(d, :y, :z, 2),
                      d -> cumulate_data(d; op=:sum))
            r_orig = op_fn(pd_dec).data
            r_shuf = op_fn(pd_perm).data[inv_perm, :]
            @test isequal(isnan.(r_orig), isnan.(r_shuf))
            @test isapprox(r_orig, r_shuf; atol=1e-12, nans=true)
        end
    end

    # =========================================================================
    # 7. Pillar 3 — Calendar Gaps, Decadal Panels, Unsorted TS & Real Data
    # =========================================================================
    @testset "Adversarial calendar gaps and entity boundaries" begin
        # 5-year decadal panel with irregular gap 1975 -> 1985 in group A
        # step=:auto infers 5-yr cadence, still inserts NaN across 1975->1985
        lp_auto = lag_data(pd_dec, 1; step=:auto)
        # Sorted rows: A=(1970,1975,1985,1990) [1:4], B=(1970,1975,1980) [5:7]
        @test isnan(lp_auto[1, :y])
        @test lp_auto[2, :y] == 10.0
        @test isnan(lp_auto[3, :y])        # irregular 10-yr gap 1975->1985
        @test lp_auto[4, :y] == 40.0       # 1990 lags to 1985
        @test isnan(lp_auto[5, :y])        # zero bleed from A(1990) into B(1970)
        @test lp_auto[6, :y] == 100.0
        @test lp_auto[7, :y] == 110.0

        # step=:unit requires exact t - 1 (all NaN on 5-yr panel)
        lp_unit = lag_data(pd_dec, 1; step=:unit)
        @test all(isnan, lp_unit.data)

        # Panel lead, diff, growth, rolling, cumulate never bleed across groups
        fp_auto = lead_data(pd_dec, 1; step=:auto)
        @test fp_auto[1, :y] == 20.0 && isnan(fp_auto[2, :y]) && fp_auto[3, :y] == 50.0 && isnan(fp_auto[4, :y])
        @test fp_auto[5, :y] == 110.0 && fp_auto[6, :y] == 121.0 && isnan(fp_auto[7, :y])

        gp_dec = compute_growth(pd_dec; kind=:pct, vars=:y, step=:auto)
        @test isnan(gp_dec[1, 1]) && gp_dec[2, 1] ≈ 100.0 && isnan(gp_dec[3, 1]) && gp_dec[4, 1] ≈ 25.0
        @test isnan(gp_dec[5, 1]) && gp_dec[6, 1] ≈ 10.0 && gp_dec[7, 1] ≈ 10.0

        rp_dec = rolling_stats(pd_dec, 2; stat=:sum, vars=:z)
        @test isnan(rp_dec[1, 1]) && rp_dec[4, 1] == 7.0
        @test isnan(rp_dec[5, 1]) && rp_dec[6, 1] == 11.0  # resets at group B!

        cp_dec = cumulate_data(pd_dec; op=:sum, vars=:z)
        @test cp_dec[1:4, 1] == [1.0, 3.0, 6.0, 10.0]
        @test cp_dec[5:7, 1] == [5.0, 11.0, 18.0]

        # String date gaps on TimeSeriesData (Quarterly, SemiAnnual, Monthly, Yearly)
        ts_qgap = TimeSeriesData([10.0, 20.0, 40.0, 50.0];
                                 varname="x", frequency=Quarterly,
                                 dates=["2020Q1", "2020Q2", "2020Q4", "2021Q1"])
        @test isnan(lag_data(ts_qgap, 1)[3, 1])
        @test lag_data(ts_qgap, 1)[4, 1] == 40.0
        @test isnan(diff_data(ts_qgap)[3, 1])
        @test diff_data(ts_qgap)[4, 1] == 10.0

        ts_hgap = TimeSeriesData([1.0, 2.0, 4.0]; varname="x", frequency=SemiAnnual,
                                 dates=["2020H1", "2020H2", "2021H2"])
        @test isnan(lag_data(ts_hgap, 1)[3, 1])

        ts_mgap = TimeSeriesData([1.0, 2.0, 4.0]; varname="x", frequency=Monthly,
                                 dates=["2020-01", "2020-02", "2020-04"])
        @test isnan(lag_data(ts_mgap, 1)[3, 1])

        # Typed Date gaps: business-day contiguous vs skipped Wednesday
        bd_ok = [Date(2024, 1, 4), Date(2024, 1, 5), Date(2024, 1, 8), Date(2024, 1, 9)]  # Thu, Fri, Mon, Tue
        ts_bd = TimeSeriesData([1.0, 2.0, 3.0, 4.0]; varname="x", frequency=Daily, dates=bd_ok)
        @test lag_data(ts_bd, 1)[3, 1] == 2.0  # Fri -> Mon contiguous business day

        bd_gap = [Date(2024, 1, 8), Date(2024, 1, 9), Date(2024, 1, 11)]  # Mon, Tue, Thu (missing Wed)
        ts_bdg = TimeSeriesData([1.0, 2.0, 4.0]; varname="x", frequency=Daily, dates=bd_gap)
        @test isnan(lag_data(ts_bdg, 1)[3, 1])

        # Weekly ISO-week Date gap
        wk_gap = [Date(2024, 1, 1), Date(2024, 1, 8), Date(2024, 1, 22)]  # missing Jan 15
        ts_wk = TimeSeriesData([10.0, 20.0, 40.0]; varname="x", frequency=Weekly, dates=wk_gap)
        @test lag_data(ts_wk, 1)[2, 1] == 10.0 && isnan(lag_data(ts_wk, 1)[3, 1])

        # Regression #33.1: default frequency=Other must infer calendar cadence on Date/ISO strings
        q_dates = collect(Date(2020, 1, 1):Month(3):Date(2021, 10, 1))
        ts_q_other = TimeSeriesData(collect(1.0:8.0); varname="x", dates=q_dates)
        lq_other = lag_data(ts_q_other, 1)
        @test isnan(lq_other[1, 1]) && lq_other[2:8, 1] == collect(1.0:7.0)
        @test diff_data(ts_q_other)[2:8, 1] == ones(7)

        ts_q_other_sub = ts_q_other[2:8, :]  # non-default time_index=2:8 with frequency=Other
        @test lag_data(ts_q_other_sub, 1)[2:7, 1] == collect(2.0:7.0)

        m_eom = [Date(2020, 1, 31), Date(2020, 2, 29), Date(2020, 3, 31), Date(2020, 4, 30)]
        ts_m_other = TimeSeriesData(collect(1.0:4.0); varname="x", dates=m_eom)
        @test lag_data(ts_m_other, 1)[2:4, 1] == [1.0, 2.0, 3.0]

        y_leap = [Date(2019, 1, 1), Date(2020, 1, 1), Date(2021, 1, 1), Date(2022, 1, 1)]
        ts_y_other = TimeSeriesData(collect(10.0:13.0); varname="x", dates=y_leap)
        @test lag_data(ts_y_other, 1)[2:4, 1] == [10.0, 11.0, 12.0]

        q_iso = string.(q_dates)
        ts_iso_other = TimeSeriesData(collect(1.0:8.0); varname="x", dates=q_iso)
        @test lag_data(ts_iso_other, 1)[2:8, 1] == collect(1.0:7.0)

        q_dates_gap = [Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 10, 1), Date(2021, 1, 1)]
        ts_q_other_gap = TimeSeriesData([10.0, 20.0, 40.0, 50.0]; varname="x", dates=q_dates_gap)
        lq_og = lag_data(ts_q_other_gap, 1)
        @test lq_og[2, 1] == 10.0 && isnan(lq_og[3, 1]) && lq_og[4, 1] == 40.0

        # Regression #33.2: dated PanelData with missing period across ALL entities (dense time_id=[1,2,3])
        df_pgap = DataFrame(
            id = repeat(["A", "B"]; inner=3),
            qdate = repeat([Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 10, 1)], 2),
            y = [10.0, 20.0, 40.0, 100.0, 200.0, 400.0],
        )
        pd_qgap = xtset(df_pgap, :id, :qdate; frequency=Quarterly)
        @test sort(unique(pd_qgap.time_id)) == [1, 2, 3]
        lp_qgap = lag_data(pd_qgap, 1; vars=:y)
        @test isnan(lp_qgap[1, 1]) && lp_qgap[2, 1] == 10.0 && isnan(lp_qgap[3, 1])
        @test isnan(lp_qgap[4, 1]) && lp_qgap[5, 1] == 100.0 && isnan(lp_qgap[6, 1])
        @test isequal(lp_qgap[1:3, 1], lag_data(group_data(pd_qgap, 1), 1; vars=:y)[:, 1])
        @test isnan(diff_data(pd_qgap; vars=:y)[3, 1])
        @test isnan(compute_growth(pd_qgap; kind=:pct, vars=:y)[3, 1])
        @test isnan(lead_data(pd_qgap, 1; vars=:y)[2, 1])

        df_pgap_str = DataFrame(
            id = repeat(["A", "B"]; inner=3),
            qstr = repeat(["2020Q1", "2020Q2", "2020Q4"], 2),
            y = [10.0, 20.0, 40.0, 100.0, 200.0, 400.0],
        )
        pd_qgap_str = xtset(df_pgap_str, :id, :qstr)
        lp_qgap_str = lag_data(pd_qgap_str, 1; vars=:y)
        @test lp_qgap_str[2, 1] == 10.0 && isnan(lp_qgap_str[3, 1]) && isnan(lp_qgap_str[6, 1])

        # Non-consecutive integer time_index with empty dates
        ts_ti = TimeSeriesData([1.0, 2.0, 4.0, 5.0]; varname="x", time_index=[1, 2, 4, 5])
        @test isnan(lag_data(ts_ti, 1)[3, 1]) && lag_data(ts_ti, 1)[4, 1] == 4.0

        # Unsorted TimeSeriesData aligns by time coordinate, not row adjacency
        ts_uns = TimeSeriesData([30.0, 10.0, 20.0]; varname="x", time_index=[3, 1, 2])
        luns = lag_data(ts_uns, 1)
        @test luns[1, 1] == 20.0 && isnan(luns[2, 1]) && luns[3, 1] == 10.0
        cuns = cumulate_data(ts_uns; op=:sum)
        @test cuns[2, 1] == 10.0 && cuns[3, 1] == 30.0 && cuns[1, 1] == 60.0

        # Non-positive & zero-denominator handling: strict=false vs strict=true
        ts_bad = TimeSeriesData([10.0, 0.0, -5.0, 8.0]; varname="v", frequency=Quarterly)
        @test isnan(compute_growth(ts_bad; kind=:log)[3, 1])
        @test isnan(compute_growth(ts_bad; kind=:pct)[3, 1])
        @test isnan(compute_growth(ts_bad; kind=:ann_pct)[4, 1])
        @test isnan(diff_data(ts_bad; log_diff=true)[2, 1])
        @test_throws DataValidationError compute_growth(ts_bad; kind=:log, strict=true)
        @test_throws DataValidationError compute_growth(ts_bad; kind=:pct, strict=true)
        @test_throws DataValidationError compute_growth(ts_bad; kind=:ann_pct, strict=true)
        @test_throws DataValidationError diff_data(ts_bad; log_diff=true, strict=true)
        @test_throws DataValidationError cumulate_data(TimeSeriesData([0.1, -1.5]; varname="r");
                                                       op=:log_return, strict=true)
        @test_throws DataValidationError compute_ratio(
            TimeSeriesData([1.0 0.0; 2.0 1.0]; varnames=["a", "b"]), :a, :b; strict=true)
        @test_throws DataValidationError compute_ratio(
            TimeSeriesData([1.0 -2.0; 2.0 1.0]; varnames=["a", "b"]), :a, :b;
            log_scale=true, strict=true)

        # Float32 element-type preservation
        ts32 = TimeSeriesData(Float32[10.0, 11.0, 12.1, 13.31]; varname="x", frequency=Quarterly)
        @test eltype(lag_data(ts32, 1).data) === Float32
        @test eltype(lead_data(ts32, 1).data) === Float32
        @test eltype(diff_data(ts32).data) === Float32
        @test eltype(compute_growth(ts32; kind=:ann_pct).data) === Float32
        @test eltype(rolling_stats(ts32, 2).data) === Float32
        @test eltype(cumulate_data(ts32).data) === Float32
        ts32_2 = TimeSeriesData(Float32[1 2; 2 4; 3 5; 4 8]; varnames=["a", "b"])
        @test eltype(rolling_corr(ts32_2, :a, :b, 3).data) === Float32
        @test eltype(compute_ratio(ts32_2, :a, :b).data) === Float32

        # Real bundled panel dataset (:ddcg) zero cross-entity bleed spot check
        pd_ddcg = load_example(:ddcg)
        l_ddcg = lag_data(pd_ddcg, 1; vars=:y)
        first_rows = Int[]
        for g in 1:pd_ddcg.n_groups
            gidx = findall(==(g), pd_ddcg.group_id)
            isempty(gidx) && continue
            _, pos = findmin(pd_ddcg.time_id[gidx])
            push!(first_rows, gidx[pos])
        end
        @test all(r -> isnan(l_ddcg[r, 1]), first_rows)
    end

    # =========================================================================
    # 8. Pillar 4 — Deterministic Rolling Moments Scaling Check
    # =========================================================================
    @testset "Deterministic rolling variance and smoothing calibration" begin
        rng = Xoshiro(111902)
        T_sim = 4000
        σ = 2.5
        eps_s = σ .* randn(rng, T_sim)
        ts_wn = TimeSeriesData(eps_s; varname="e")
        W = 10
        rv = rolling_stats(ts_wn, W; stat=:var)
        rm = rolling_stats(ts_wn, W; stat=:mean)
        valid = W:T_sim
        @test isapprox(mean(rv[valid, 1]), σ^2; rtol=0.10)
        @test isapprox(var(rm[valid, 1]), (σ^2) / W; rtol=0.20)
    end

    # =========================================================================
    # 9. Pillar 5 & 6 — Input Validation & Error-Branch Sweep
    # =========================================================================
    @testset "Input validation and error guards" begin
        @test_throws ArgumentError lag_data(ts_simple, -1)
        @test_throws ArgumentError lag_data(ts_simple, Int[])
        @test_throws ArgumentError lag_data(ts_simple, 1; step=:bogus)
        @test_throws ArgumentError lag_data(ts_simple, [1, 1]; vars=:x)
        @test_throws ArgumentError lag_data(ts_simple, 1; vars=:x, keep_original=true, suffix="")
        @test_throws DataValidationError lag_data(ts_simple, 20; drop_na=true)
        @test_throws DataValidationError lag_data(
            TimeSeriesData([1.0, 2.0, 3.0]; varname="x", time_index=[1, 1, 2]), 1)

        @test_throws ArgumentError lead_data(ts_simple, -2)
        @test_throws ArgumentError diff_data(ts_simple; k=0)
        @test_throws ArgumentError diff_data(ts_simple; order=0)
        @test_throws ArgumentError diff_data(ts_simple; step=:bogus)
        @test_throws ArgumentError diff(ts_simple; dims=2)

        @test_throws ArgumentError compute_growth(ts_simple; kind=:bogus)
        @test_throws ArgumentError compute_growth(ts_simple; span=0)
        @test_throws ArgumentError compute_growth(ts_simple; scale=NaN)
        @test_throws ArgumentError compute_growth(ts_simple; annualize_factor=0.0)
        @test_throws ArgumentError compute_growth(ts_simple; kind=:yoy_pct, annualize_factor=2.5)
        @test_throws ArgumentError compute_growth(ts_simple; step=:bogus)

        @test_throws ArgumentError rolling_stats(ts_simple, 0)
        @test_throws ArgumentError rolling_stats(ts_simple, 3; min_obs=0)
        @test_throws ArgumentError rolling_stats(ts_simple, 3; min_obs=4)
        @test_throws ArgumentError rolling_stats(ts_simple, 3; align=:left)
        @test_throws ArgumentError rolling_stats(ts_simple, 3; stat=:bogus)
        @test_throws ArgumentError rolling_stats(ts_simple, 3; stat=:quantile, q=1.5)

        @test_throws ArgumentError rolling_corr(ts_simple, :x, :y, 1)
        @test_throws ArgumentError rolling_corr(ts_simple, :x, :y, 3; min_obs=1)
        @test_throws ArgumentError rolling_corr(ts_simple, :x, :y, 3; align=:left)
        @test_throws ArgumentError rolling_corr(ts_simple, true, :y, 3)

        @test_throws ArgumentError cumulate_data(ts_simple; op=:bogus)
        @test_throws ArgumentError compute_ratio(ts_simple, :x, :y; name="x", append=true)
        @test_throws ArgumentError compute_ratio(ts_simple, :x, :y; scale=Inf)
        @test_throws ArgumentError compute_ratio(ts_simple, true, :y)
        @test_throws ArgumentError lag_data(ts_simple, 1; vars=:missing_var)
        @test_throws ArgumentError lag_data(ts_simple, 1; vars=true)
        @test_throws ArgumentError lag_data(ts_simple, true)
        @test_throws ArgumentError lag_data(ts_simple, 1; vars=[:x, :x])
        @test_throws ArgumentError diff_data(ts_simple; vars=[:x, :x])
        @test_throws ArgumentError compute_growth(ts_simple; vars=[:x, :x])
        @test_throws ArgumentError rolling_stats(ts_simple, 2; vars=[:x, :x])
        @test_throws ArgumentError cumulate_data(ts_simple; vars=[:x, :x])
    end
end
