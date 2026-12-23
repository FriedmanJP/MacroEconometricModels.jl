# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_DT = MacroEconometricModels

@testset "DataTransform v2.2 & Gap-Aware tcode (#1119)" begin

    # =========================================================================
    # Shared deterministic read-only fixtures
    # =========================================================================
    rng = Xoshiro(111902)
    T_ts = 60
    t_grid = collect(1:T_ts)
    dts_q = ["$(2010 + fld(i - 1, 4))Q$(mod(i - 1, 4) + 1)" for i in 1:T_ts]
    X_ts = hcat(
        exp.(0.02 .* t_grid .+ 0.05 .* sin.(t_grid ./ 5.0) .+ 0.01 .* randn(rng, T_ts) .+ 4.0),
        10.0 .+ 0.3 .* t_grid .+ 1.5 .* randn(rng, T_ts),
        Float64.(rand(rng, Bool, T_ts)),
    )
    ts = TimeSeriesData(X_ts; varnames=["gdp", "rate", "dum"], frequency=Quarterly,
                        tcode=[5, 2, 1], time_index=t_grid, dates=dts_q,
                        desc="Fixture TS", vardesc=Dict("gdp" => "Real GDP"))

    # Unbalanced multi-entity panel with distinct entity levels & decade shifts
    rows_id = Int[]
    rows_t = Int[]
    rows_lbl = String[]
    rows_y = Float64[]
    rows_x = Float64[]
    rows_bin = Float64[]
    for (g, ts_g) in enumerate((2011:2020, 2012:2020, 2010:2019))
        for yr in ts_g
            push!(rows_id, g)
            push!(rows_t, yr)
            push!(rows_lbl, string(yr))
            push!(rows_y, exp(3.0 + 0.4 * g + 0.03 * (yr - 2010) + 0.02 * randn(rng)))
            push!(rows_x, 5.0 * g + 2.0 * (yr - 2010) + randn(rng))
            push!(rows_bin, (g + yr) % 2 == 0 ? 1.0 : 0.0)
        end
    end
    df_pd = DataFrame(id=rows_id, t=rows_t, y=rows_y, x=rows_x, b=rows_bin)
    pd = xtset(df_pd, :id, :t; frequency=Yearly, desc="Fixture panel")
    pd_lbl = PanelData{Float64}(pd.data, copy(pd.varnames), Yearly, copy(pd.tcode),
                                copy(pd.group_id), copy(pd.time_id), nothing,
                                copy(pd.group_names), pd.n_groups, pd.n_vars,
                                pd.T_obs, pd.balanced, pd.desc, copy(pd.vardesc),
                                copy(pd.source_refs), rows_lbl)

    N_cs = 40
    X_cs = hcat(100.0 .+ 15.0 .* randn(rng, N_cs),
                5.0 .+ 2.0 .* rand(rng, N_cs),
                Float64.(rand(rng, Bool, N_cs)))
    w_cs = 0.5 .+ 4.5 .* rand(rng, N_cs)
    lbls_cs = ["obs_$i" for i in 1:N_cs]
    cs_w = CrossSectionData(X_cs; varnames=["inc", "edu", "emp"],
                            obs_labels=lbls_cs, weights=w_cs, desc="Weighted CS")

    # =========================================================================
    # 1. Pillar 1 & 2: scale_data & demean_data (5 methods, weights, skip_binary)
    # =========================================================================
    @testset "scale_data & demean_data round-trips and moments" begin
        for method in (:zscore, :demean, :minmax, :iqr, :mad)
            d_sc, tr = scale_data(ts; method=method)
            @test d_sc.data[:, 3] == ts.data[:, 3]  # binary protected
            @test !tr.active_masks[1][3]
            d_rec = invert_transform(d_sc, tr)
            @test d_rec.data ≈ ts.data atol = 1e-12
            @test apply_transform(ts, tr).data ≈ d_sc.data atol = 1e-12

            # Matrix forward & inverse parity
            M_sc = apply_transform(ts.data, tr)
            @test M_sc ≈ d_sc.data atol = 1e-12
            @test invert_transform(M_sc, tr) ≈ ts.data atol = 1e-12

            # Verify defining moment identity per method
            c = d_sc.data[:, 2]
            if method == :zscore
                @test abs(mean(c)) < 1e-12
                @test abs(std(c) - 1.0) < 1e-12
            elseif method == :demean
                @test abs(mean(c)) < 1e-12
                @test tr.scales[1][1, 2] == 1.0
            elseif method == :minmax
                @test minimum(c) ≈ 0.0 atol = 1e-12
                @test maximum(c) ≈ 1.0 atol = 1e-12
            elseif method == :iqr
                @test abs(median(c)) < 1e-12
                @test (quantile(c, 0.75) - quantile(c, 0.25)) ≈ 1.0 atol = 1e-12
            elseif method == :mad
                @test abs(median(c)) < 1e-12
                @test 1.482602218505602 * median(abs.(c .- median(c))) ≈ 1.0 atol = 1e-12
            end
        end

        # demean_data & skip_binary=false & vars/exclude masking
        d_dm, tr_dm = demean_data(ts; skip_binary=false, exclude=["gdp"])
        @test d_dm.data[:, 1] == ts.data[:, 1]
        @test abs(mean(d_dm.data[:, 3])) < 1e-12
        @test invert_transform(d_dm, tr_dm).data ≈ ts.data atol = 1e-12

        # Location/scale invariance of :zscore
        ts_shift = TimeSeriesData(1000.0 .+ 50.0 .* ts.data[:, 1:2]; varnames=["gdp", "rate"])
        s1, _ = scale_data(ts[:, 1:2]; method=:zscore)
        s2, _ = scale_data(ts_shift; method=:zscore)
        @test s1.data ≈ s2.data atol = 1e-12

        # Non-mutation isolation
        d_sc_iso, _ = scale_data(ts)
        @test d_sc_iso.data !== ts.data
        d_sc_iso.data[1, 1] = -999.0
        @test ts.data[1, 1] != -999.0

        # Weighted CrossSectionData preserves obs_labels & weights; explicit weights override
        cs_sc_w, tr_w = scale_data(cs_w; method=:zscore)
        cs_sc_u, tr_u = scale_data(cs_w; method=:zscore, weights=ones(N_cs))
        @test cs_sc_w.obs_labels == lbls_cs
        @test cs_sc_w.weights == w_cs
        @test !(tr_w.centers[1][1, 1] ≈ tr_u.centers[1][1, 1])
        w_norm = w_cs ./ sum(w_cs)
        @test tr_w.centers[1][1, 1] ≈ sum(w_norm .* X_cs[:, 1]) atol = 1e-12
        @test invert_transform(cs_sc_w, tr_w).data ≈ cs_w.data atol = 1e-12
        @test invert_transform(cs_sc_w, tr_w).obs_labels == lbls_cs
        @test invert_transform(cs_sc_w, tr_w).weights == w_cs

        # Weighted :iqr, :mad, :minmax round-trip
        for m in (:iqr, :mad, :minmax)
            csm, trm = scale_data(cs_w; method=m)
            @test invert_transform(csm, trm).data ≈ cs_w.data atol = 1e-12
        end

        # PanelData by_group=true & by_time=true (unbalanced!)
        pd_bg, tr_bg = scale_data(pd; method=:zscore, by_group=true)
        @test size(tr_bg.centers[1]) == (3, 3)
        for g in 1:3
            gd_bg = group_data(pd_bg, g)
            @test abs(mean(gd_bg.data[:, 2])) < 1e-12
            @test abs(std(gd_bg.data[:, 2]) - 1.0) < 1e-12
        end
        @test invert_transform(pd_bg, tr_bg).data ≈ pd.data atol = 1e-12
        @test apply_transform(pd, tr_bg).data ≈ pd_bg.data atol = 1e-12

        pd_bt, tr_bt = scale_data(pd; method=:zscore, by_time=true)
        @test size(tr_bt.centers[1]) == (length(unique(pd.time_id)), 3)
        for tv in (2012, 2015, 2019)
            rows = findall(==(tv), pd_bt.time_id)
            @test abs(mean(pd_bt.data[rows, 2])) < 1e-12
            @test abs(std(pd_bt.data[rows, 2]) - 1.0) < 1e-12
        end
        @test invert_transform(pd_bt, tr_bt).data ≈ pd.data atol = 1e-12
        @test apply_transform(pd, tr_bt).data ≈ pd_bt.data atol = 1e-12
    end

    # =========================================================================
    # 2. Pillar 1: detrend_data & apply_filter(:polynomial / :linear)
    # =========================================================================
    @testset "detrend_data & polynomial/linear filters" begin
        # Exact noiseless quadratic trend recovery
        tv = collect(1:40)
        y_quad = 3.0 .+ 0.5 .* tv .- 0.02 .* tv .^ 2
        ts_q = TimeSeriesData(reshape(y_quad, :, 1); varnames=["q"],
                              dates=["$(2000 + i)" for i in 1:40], frequency=Yearly)
        dt_q, tr_q = detrend_data(ts_q; degree=2)
        @test maximum(abs, dt_q.data) < 1e-12
        @test invert_transform(dt_q, tr_q).data ≈ ts_q.data atol = 1e-12
        @test apply_transform(ts_q, tr_q).data ≈ dt_q.data atol = 1e-12

        # Exact broken linear trend recovery (level + slope shift at t = 21)
        y_brk = [t < 21 ? (2.0 + 0.5 * t) : (10.0 - 0.3 * t) for t in tv]
        ts_brk = TimeSeriesData(reshape(y_brk, :, 1); varnames=["b"],
                                dates=["$(2000 + i)" for i in 1:40], frequency=Yearly)
        dt_brk, tr_brk = detrend_data(ts_brk; degree=1, breaks=["2021"])
        @test maximum(abs, dt_brk.data) < 1e-12
        @test tr_brk.trend_breaks[1] == [21]
        @test invert_transform(dt_brk, tr_brk).data ≈ ts_brk.data atol = 1e-12

        # Out-of-sample matrix/container trend continuation
        ts_oos = TimeSeriesData(reshape([10.0 - 0.3 * t for t in 41:45], :, 1);
                                varnames=["b"], time_index=collect(41:45))
        @test maximum(abs, apply_transform(ts_oos, tr_brk).data) < 1e-12

        # PanelData detrend with calendar string break on stacked time_labels
        pd_dt, tr_pdt = detrend_data(pd_lbl; degree=1, breaks=["2015"], vars=["x"])
        @test tr_pdt.trend_breaks[1] == [2015]
        @test pd_dt.data[:, 1] == pd_lbl.data[:, 1]
        @test invert_transform(pd_dt, tr_pdt).data ≈ pd_lbl.data atol = 1e-12

        # apply_filter :polynomial & :linear on TS and Panel
        f_lin = apply_filter(ts_q, :linear; component=:cycle)
        f_quad_c = apply_filter(ts_q, :polynomial; degree=2, component=:cycle)
        f_quad_t = apply_filter(ts_q, :polynomial; degree=2, component=:trend)
        @test maximum(abs, f_quad_c.data) < 1e-12
        @test f_quad_t.data ≈ ts_q.data atol = 1e-12
        @test maximum(abs, f_lin.data) > 0.1
        pd_f = apply_filter(pd, :polynomial; degree=1, component=:trend, vars=["x"])
        pd_fc = apply_filter(pd, :polynomial; degree=1, component=:cycle, vars=["x"])
        @test (pd_f.data[:, 2] .+ pd_fc.data[:, 2]) ≈ pd.data[:, 2] atol = 1e-12
    end

    # =========================================================================
    # 3. Pillar 1 & 2: rebase_index
    # =========================================================================
    @testset "rebase_index single date, Pair window & PanelData" begin
        d_rb1, tr_rb1 = rebase_index(ts, "2019Q4"; base_value=100.0, vars=["gdp", "rate"])
        idx19q4 = findfirst(==("2019Q4"), ts.dates)
        @test d_rb1.data[idx19q4, 1] ≈ 100.0 atol = 1e-12
        @test d_rb1.data[idx19q4, 2] ≈ 100.0 atol = 1e-12
        @test d_rb1.data[:, 3] == ts.data[:, 3]
        @test invert_transform(d_rb1, tr_rb1).data ≈ ts.data atol = 1e-12

        # Inclusive Pair window average == 100.0
        d_rbw, tr_rbw = rebase_index(ts, "2019Q1" => "2019Q4"; base_value=100.0, vars=["gdp"])
        wrows = findall(dt -> startswith(dt, "2019"), ts.dates)
        @test mean(d_rbw.data[wrows, 1]) ≈ 100.0 atol = 1e-12
        @test invert_transform(d_rbw, tr_rbw).data ≈ ts.data atol = 1e-12

        # Integer base row
        d_rbi, tr_rbi = rebase_index(ts, 1; base_value=1.0, vars=["gdp"])
        @test d_rbi.data[1, 1] ≈ 1.0 atol = 1e-12
        @test invert_transform(d_rbi, tr_rbi).data ≈ ts.data atol = 1e-12

        # PanelData per-entity rebasing
        pd_rb, tr_prb = rebase_index(pd, 2015 => 2016; base_value=100.0, vars=["y"])
        for g in 1:3
            rows = findall(i -> pd_rb.group_id[i] == g && pd_rb.time_id[i] in (2015, 2016), 1:pd_rb.T_obs)
            @test mean(pd_rb.data[rows, 1]) ≈ 100.0 atol = 1e-12
        end
        @test invert_transform(pd_rb, tr_prb).data ≈ pd.data atol = 1e-12

        # Defect #3 regression: unbalanced PanelData missing integer base period/window must throw
        df_rb_gap = DataFrame(id=[1, 1, 1, 1, 2, 2, 2, 2],
                              t=[1, 2, 3, 4, 1, 2, 5, 6],
                              y=[10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 50.0, 60.0])
        pd_rb_gap = xtset(df_rb_gap, :id, :t)
        @test_throws DataValidationError rebase_index(pd_rb_gap, 3)
        @test_throws DataValidationError rebase_index(pd_rb_gap, 3 => 4)
    end

    # =========================================================================
    # 4. Pillar 1 & 3: Gap-aware apply_tcode, strict=true & transform_tcode
    # =========================================================================
    @testset "Gap-aware apply_tcode, strict mode & transform_tcode" begin
        # Non-unit time_index gap on TimeSeriesData
        Xg = hcat([10.0, 12.0, 15.0, 19.0], [100.0, 110.0, 121.0, 133.1])
        ts_gap = TimeSeriesData(Xg; varnames=["a", "b"], time_index=[1, 2, 4, 5])
        dg = apply_tcode(ts_gap, [2, 5])
        @test dg.tcode == [1, 1]
        @test dg.data[1, 1] ≈ 2.0 && isnan(dg.data[2, 1]) && dg.data[3, 1] ≈ 4.0
        @test dg.data[1, 2] ≈ log(1.1) && isnan(dg.data[2, 2]) && dg.data[3, 2] ≈ log(133.1 / 121.0)
        # Idempotence: second call is exact no-op
        @test isequal(apply_tcode(dg).data, dg.data)

        # Calendar hole in Monthly dates even when time_index is default 1:T or shifted unit steps
        dts_hole = ["2020-01", "2020-02", "2020-04", "2020-05"]
        ts_hole = TimeSeriesData(Xg; varnames=["a", "b"], frequency=Monthly, dates=dts_hole)
        dh = apply_tcode(ts_hole, [2, 5])
        @test isnan(dh.data[2, 1]) && isnan(dh.data[2, 2])
        @test dh.data[1, 1] ≈ 2.0 && dh.data[3, 1] ≈ 4.0

        # Defect #5a regression: shifted unit time_index & dated PanelData with missing 2020Q3
        ts_shifted = TimeSeriesData(Xg; varnames=["a", "b"], frequency=Monthly,
                                    dates=dts_hole, time_index=[10, 11, 12, 13])
        dsh = apply_tcode(ts_shifted, [2, 5])
        @test isnan(dsh.data[2, 1]) && isnan(dsh.data[2, 2])
        @test dsh.data[1, 1] ≈ 2.0 && dsh.data[3, 1] ≈ 4.0
        df_qgap = DataFrame(id=vcat(fill(1, 3), fill(2, 3)),
                            q=vcat(["2020Q1", "2020Q2", "2020Q4"], ["2020Q1", "2020Q2", "2020Q4"]),
                            x=[10.0, 12.0, 19.0, 20.0, 25.0, 35.0])
        pd_qgap = apply_tcode(xtset(df_qgap, :id, :q; frequency=Quarterly), [2])
        @test isnan(group_data(pd_qgap, 1).data[1, 1]) == false
        @test isnan(group_data(pd_qgap, 1).data[2, 1])
        @test isnan(group_data(pd_qgap, 2).data[2, 1])

        # PanelData entity-specific hole produces NaN only in gapped entity
        df_pg = DataFrame(id=[1, 1, 1, 1, 2, 2, 2, 2],
                          t=[1, 2, 4, 5, 1, 2, 3, 4],
                          x=[10.0, 12.0, 15.0, 19.0, 10.0, 12.0, 15.0, 19.0])
        pd_pg = apply_tcode(xtset(df_pg, :id, :t), [2])
        g1 = group_data(pd_pg, 1).data[:, 1]
        g2 = group_data(pd_pg, 2).data[:, 1]
        @test g1[1] ≈ 2.0 && isnan(g1[2]) && g1[3] ≈ 4.0
        @test g2 ≈ [2.0, 3.0, 4.0]

        # strict=true throws DataValidationError instead of demoting
        ts_neg = TimeSeriesData(hcat([10.0, -1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]))
        @test_throws DataValidationError apply_tcode(ts_neg, [5, 1]; strict=true)
        ts_z7 = TimeSeriesData(hcat([10.0, 0.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]))
        @test_throws DataValidationError apply_tcode(ts_z7, [7, 1]; strict=true)
        pd_neg = xtset(DataFrame(id=[1, 1, 2, 2], t=[1, 2, 1, 2], x=[10.0, -1.0, 5.0, 6.0]), :id, :t)
        @test_throws DataValidationError apply_tcode(pd_neg, [5]; strict=true)

        # transform_tcode round-trip for ALL codes 1..7 (including negative tcode 7)
        y_all = hcat(
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 11.0, 13.0, 12.0, 15.0, 16.0],
            [10.0, 5.0, -2.0, -4.0, -3.0, -1.0],
        )
        ts_all = TimeSeriesData(y_all; varnames=["c$k" for k in 1:7])
        d_tr, tr_tc = transform_tcode(ts_all; tcodes=collect(1:7), strict=true)
        @test d_tr.tcode == ones(Int, 7)
        @test invert_transform(d_tr, tr_tc).data ≈ y_all[3:end, :] atol = 1e-11
        @test apply_transform(ts_all, tr_tc).data ≈ d_tr.data atol = 1e-12

        # Out-of-sample continuation on TimeSeriesData & PanelData (contiguous + gapped boundary)
        ts_train = ts[1:50, 1:2]
        ts_oos = ts[51:60, 1:2]
        d1_tr, tr1 = transform_tcode(ts_train; tcodes=[5, 2])
        oos_tr = apply_transform(ts_oos, tr1)
        @test nobs(oos_tr) == 10
        @test invert_transform(oos_tr, tr1).data ≈ ts_oos.data atol = 1e-11
        # Defect #5b regression: gap between train end (50) and OOS start (52) must emit NaN
        ts_oos_gap = ts[52:60, 1:2]
        oos_gap_tr = apply_transform(ts_oos_gap, tr1)
        @test isnan(oos_gap_tr.data[1, 1]) && isnan(oos_gap_tr.data[1, 2])
        @test oos_gap_tr.data[2, 2] ≈ ts_oos_gap.data[2, 2] - ts_oos_gap.data[1, 2] atol = 1e-12

        pd_tr_sub = xtset(filter(:t => <(2018), df_pd), :id, :t)
        pd_oos_sub = xtset(filter(:t => >=(2018), df_pd), :id, :t)
        p1_tr, ptr1 = transform_tcode(pd_tr_sub; tcodes=[5, 2, 1])
        @test invert_transform(p1_tr, ptr1).data[1:end, :] ≈
              pd_tr_sub.data[[!(pd_tr_sub.time_id[i] == minimum(pd_tr_sub.time_id[pd_tr_sub.group_id .== pd_tr_sub.group_id[i]])) for i in 1:pd_tr_sub.T_obs], :] atol = 1e-11
        p_oos_tr = apply_transform(pd_oos_sub, ptr1)
        @test nobs(p_oos_tr) == nobs(pd_oos_sub)
        @test invert_transform(p_oos_tr, ptr1).data ≈ pd_oos_sub.data atol = 1e-11
    end

    # =========================================================================
    # 5. Pillar 1: compose_transforms full pipeline (tcode+detrend+scale+rebase)
    # =========================================================================
    @testset "compose_transforms full 4-stage pipeline" begin
        d_s1, t1 = rebase_index(ts[:, 1:2], "2015Q1" => "2015Q4"; base_value=100.0)
        d_s2, t2 = transform_tcode(d_s1; tcodes=[5, 2])
        d_s3, t3 = detrend_data(d_s2; degree=1)
        d_s4, t4 = scale_data(d_s3; method=:zscore)
        tr_all = compose_transforms(t1, t2, t3, t4)
        @test length(tr_all.stage_kinds) == 4
        @test apply_transform(ts[:, 1:2], tr_all).data ≈ d_s4.data atol = 1e-12
        @test invert_transform(d_s4, tr_all).data ≈ ts.data[2:end, 1:2] atol = 1e-11

        # Panel composed pipeline (tcode + detrend + by_group zscore)
        p_s1, pt1 = transform_tcode(pd; tcodes=[5, 2, 1])
        p_s2, pt2 = detrend_data(p_s1; degree=1, vars=["y", "x"])
        p_s3, pt3 = scale_data(p_s2; method=:iqr, by_group=true)
        ptr_all = compose_transforms(pt1, pt2, pt3)
        @test apply_transform(pd, ptr_all).data ≈ p_s3.data atol = 1e-12
        keep = [pd.time_id[i] != minimum(pd.time_id[pd.group_id .== pd.group_id[i]]) for i in 1:pd.T_obs]
        @test invert_transform(p_s3, ptr_all).data ≈ pd.data[keep, :] atol = 1e-11

        # Float32 preservation & Float32 + Float64 promotion
        ts32 = TimeSeriesData(Float32.(X_ts[:, 1:2]); varnames=["gdp", "rate"])
        d32_t, t32_tc = transform_tcode(ts32; tcodes=[5, 2])
        d32_s, t32_sc = scale_data(d32_t; method=:zscore)
        tr32 = compose_transforms(t32_tc, t32_sc)
        @test tr32 isa DataTransform{Float32}
        @test eltype(d32_s.data) == Float32
        @test eltype(invert_transform(d32_s, tr32).data) == Float32
        @test invert_transform(d32_s, tr32).data ≈ ts32.data[2:end, :] rtol = 1f-5
        _, t64 = scale_data(ts[:, 1:2]; method=:demean)
        @test compose_transforms(tr32, t64) isa DataTransform{Float64}
    end

    # =========================================================================
    # 6. Pillar 1 & 2: AbstractForecastResult & AbstractImpulseResponse inversion
    # =========================================================================
    @testset "Forecast & IRF inversion (levels vs irf Jacobian)" begin
        ts2 = ts[:, 1:2]
        d_dt, tr_dt = detrend_data(ts2; degree=1)
        d_sc, tr_sc = scale_data(d_dt; method=:zscore)
        tr_fc = compose_transforms(tr_dt, tr_sc)
        H = 4
        fc_raw = reshape([0.2, 0.4, -0.1, 0.3, -0.5, 0.1, 0.2, -0.2], H, 2)
        lo_raw = fc_raw .- 0.3
        hi_raw = fc_raw .+ 0.3
        se_raw = fill(0.15, H, 2)
        draws_raw = cat(fc_raw .- 0.2, fc_raw .+ 0.2; dims=3) |> x -> permutedims(x, (3, 1, 2))

        # Analytical expected level forecast: mu + sigma * fc + X(T+1..T+H) * coef
        meta = tr_dt.trend_meta[1]["__ts__"]
        t_oos = collect((T_ts + 1):(T_ts + H))
        X_oos = _MEM_DT._trend_basis(t_oos, 1, Int[], Float64(meta[1]), Float64(meta[2]))
        trend_oos = X_oos * tr_dt.trend_coefs[1]["__ts__"]
        exp_fc = tr_sc.centers[1] .+ tr_sc.scales[1] .* fc_raw .+ trend_oos
        exp_lo = tr_sc.centers[1] .+ tr_sc.scales[1] .* lo_raw .+ trend_oos
        exp_hi = tr_sc.centers[1] .+ tr_sc.scales[1] .* hi_raw .+ trend_oos
        exp_se = abs.(tr_sc.scales[1]) .* se_raw

        vf = VARForecast{Float64}(fc_raw, lo_raw, hi_raw, H, :bootstrap, 0.9, ["gdp", "rate"], draws_raw, nothing)
        vf_inv = invert_transform(vf, tr_fc)
        @test vf_inv.forecast ≈ exp_fc atol = 1e-12
        @test vf_inv.ci_lower ≈ exp_lo atol = 1e-12
        @test vf_inv.ci_upper ≈ exp_hi atol = 1e-12
        @test vf_inv._draws[1, :, :] ≈ (tr_sc.centers[1] .+ tr_sc.scales[1] .* draws_raw[1, :, :] .+ trend_oos) atol = 1e-12

        # BVAR, VECM, Factor, StateSpace, LP (reordered subset!), Conditional, Nowcast
        bvf = BVARForecast{Float64}(fc_raw, lo_raw, hi_raw, H, 0.68, :mean, ["gdp", "rate"], draws_raw, nothing)
        @test invert_transform(bvf, tr_fc).forecast ≈ exp_fc atol = 1e-12

        vecf = VECMForecast{Float64}(fc_raw, fc_raw, lo_raw, hi_raw, H, :simulation, 0.9, ["gdp", "rate"], nothing)
        @test invert_transform(vecf, tr_fc).levels ≈ exp_fc atol = 1e-12

        ff = FactorForecast{Float64}(fc_raw, fc_raw, lo_raw, hi_raw, lo_raw, hi_raw, se_raw, se_raw, H, 0.9, :theoretical, nothing)
        ff_inv = invert_transform(ff, tr_fc)
        @test ff_inv.observables ≈ exp_fc atol = 1e-12
        @test ff_inv.observables_se ≈ exp_se atol = 1e-12

        ssf = StateSpaceForecast{Float64}(fc_raw, se_raw, lo_raw, hi_raw, fc_raw, zeros(2, 2, H), zeros(2, 2, H), H, 0.9, nothing)
        ssf_inv = invert_transform(ssf, tr_fc)
        @test ssf_inv.mean ≈ exp_fc atol = 1e-12
        @test ssf_inv.se ≈ exp_se atol = 1e-12

        lpf = LPForecast{Float64}(fc_raw[:, 2:2], lo_raw[:, 2:2], hi_raw[:, 2:2], se_raw[:, 2:2],
                                  H, [2], 1, ones(H), 0.9, :analytical, ["gdp", "rate"], nothing)
        lpf_inv = invert_transform(lpf, tr_fc)
        @test lpf_inv.forecast ≈ exp_fc[:, 2:2] atol = 1e-12
        @test lpf_inv.se ≈ exp_se[:, 2:2] atol = 1e-12

        cf = ConditionalForecast{Float64}(fc_raw, lo_raw, hi_raw, H, 0.68, ["gdp", "rate"],
                                          ForecastCondition{Float64}[], fc_raw, zeros(H, 2),
                                          :cholesky, 10, [1, 2], NaN, NaN, nothing)
        cf_inv = invert_transform(cf, tr_fc)
        @test cf_inv.forecast ≈ exp_fc atol = 1e-12
        @test cf_inv.unconditional ≈ exp_fc atol = 1e-12

        nf = NowcastForecast{Float64}(fc_raw, H, nothing, ["gdp", "rate"], nothing, Quarterly)
        @test invert_transform(nf, tr_fc).values ≈ exp_fc atol = 1e-12

        # Forecast inversion with tcode = 5 uses __tail__ anchor, tcode = 4 scales SE by exp(z)
        d_tc5, tr_tc5 = transform_tcode(ts2; tcodes=[5, 4])
        d_tc5_s, tr_tc5_s = scale_data(d_tc5; method=:zscore)
        tr_tc5_all = compose_transforms(tr_tc5, tr_tc5_s)
        vf5 = VARForecast{Float64}(fill(0.0, H, 2), fill(-0.1, H, 2), fill(0.1, H, 2),
                                   H, :bootstrap, 0.9, ["gdp", "rate"], nothing, nothing)
        vf5_inv = invert_transform(vf5, tr_tc5_all)
        z_lvl = tr_tc5_s.centers[1] .+ tr_tc5_s.scales[1] .* fill(0.0, H, 2)
        @test vf5_inv.forecast[:, 1] ≈ inverse_tcode(z_lvl[:, 1], 5; x_prev=[ts2.data[end, 1]]) atol = 1e-11
        @test vf5_inv.forecast[:, 2] ≈ exp.(z_lvl[:, 2]) atol = 1e-11
        @test all(vf5_inv.ci_lower .<= vf5_inv.forecast .<= vf5_inv.ci_upper)

        # Univariate forecasts & tcode = 4 delta-method SE
        ts1 = ts[:, 1:1]
        d1_l, t1_l = transform_tcode(ts1; tcodes=[4])
        _, t1_s = scale_data(d1_l; method=:zscore)
        tr1_all = compose_transforms(t1_l, t1_s)
        af = ARIMAForecast{Float64}([0.1, 0.2], [-0.1, 0.0], [0.3, 0.4], [0.1, 0.1], 2, 0.95, nothing)
        af_inv = invert_transform(af, tr1_all)
        z1 = t1_s.centers[1][1, 1] .+ t1_s.scales[1][1, 1] .* af.forecast
        @test af_inv.forecast ≈ exp.(z1) atol = 1e-12
        @test af_inv.se ≈ exp.(z1) .* (t1_s.scales[1][1, 1] .* af.se) atol = 1e-12
        @test invert_transform(ThresholdForecast{Float64}(af.forecast, af.ci_lower, af.ci_upper, af.se, 2, 0.95, 50), tr1_all).forecast ≈ af_inv.forecast atol = 1e-12
        @test invert_transform(STARForecast{Float64}(af.forecast, af.ci_lower, af.ci_upper, af.se, 2, 0.95, 50), tr1_all).forecast ≈ af_inv.forecast atol = 1e-12
        @test invert_transform(MSForecast{Float64}(af.forecast, af.ci_lower, af.ci_upper, af.se, fill(0.5, 2, 2), 2, 0.95, 50), tr1_all).forecast ≈ af_inv.forecast atol = 1e-12
        @test invert_transform(MIDASForecast{Float64}(af.forecast, af.ci_lower, af.ci_upper, af.se, 2, 0.95), tr1_all).forecast ≈ af_inv.forecast atol = 1e-12
        @test invert_transform(VolatilityForecast{Float64}(af.forecast, af.ci_lower, af.ci_upper, af.se, 2, 0.95, :garch), tr1_all).forecast ≈ af_inv.forecast atol = 1e-12

        # Impulse responses: kind=:irf default applies Jacobian scale ONLY (no center, no trend!)
        ir_vals = zeros(H, 2, 2)
        ir_vals[:, 1, 1] .= [1.0, 0.5, 0.25, 0.1]
        ir_vals[:, 2, 1] .= [0.4, 0.2, 0.1, 0.05]
        ir_obj = ImpulseResponse{Float64}(ir_vals, ir_vals .- 0.1, ir_vals .+ 0.1, H,
                                          ["gdp", "rate"], ["s1", "s2"], :theoretical, nothing, 0.9)
        ir_inv = invert_transform(ir_obj, tr_fc)
        @test ir_inv.values[:, 1, 1] ≈ tr_sc.scales[1][1, 1] .* ir_vals[:, 1, 1] atol = 1e-12
        @test ir_inv.values[:, 2, 1] ≈ tr_sc.scales[1][1, 2] .* ir_vals[:, 2, 1] atol = 1e-12
        # Contrasting kind=:levels adds center & trend
        ir_lvl = invert_transform(ir_obj, tr_fc; kind=:levels)
        @test !(ir_lvl.values[:, 1, 1] ≈ ir_inv.values[:, 1, 1])

        # tcode=5 cumsum integration under kind=:irf
        ir_tc_inv = invert_transform(ir_obj, tr_tc5_all)
        @test ir_tc_inv.values[:, 1, 1] ≈ cumsum(tr_tc5_s.scales[1][1, 1] .* ir_vals[:, 1, 1]) atol = 1e-12
        @test ir_tc_inv.values[:, 2, 1] ≈ tr_tc5_s.scales[1][1, 2] .* ir_vals[:, 2, 1] atol = 1e-12

        # BayesianImpulseResponse, LPImpulseResponse (_cross_cov * sigma^2), QIRF, OccBinIRF
        qs_arr = cat(ir_vals .- 0.1, ir_vals, ir_vals .+ 0.1; dims=4)
        bir = BayesianImpulseResponse{Float64}(qs_arr, ir_vals, H, ["gdp", "rate"], ["s1", "s2"],
                                                 [0.16, 0.5, 0.84], nothing, 10, 10, 0)
        @test invert_transform(bir, tr_fc).point_estimate[:, 1, 1] ≈ ir_inv.values[:, 1, 1] atol = 1e-12

        cc = [Matrix{Float64}(I, H, H), 2.0 .* Matrix{Float64}(I, H, H)]
        lpir = LPImpulseResponse{Float64}(ir_vals[:, :, 1], ir_vals[:, :, 1] .- 0.1,
                                          ir_vals[:, :, 1] .+ 0.1, fill(0.05, H, 2),
                                          H - 1, ["gdp", "rate"], "s1", :newey_west, 0.9, cc)
        lpir_inv = invert_transform(lpir, tr_fc)
        @test lpir_inv._cross_cov[1] ≈ cc[1] .* (tr_sc.scales[1][1, 1]^2) atol = 1e-12
        @test lpir_inv.se[:, 2] ≈ fill(sqrt(2.0) * tr_sc.scales[1][1, 2], H) atol = 1e-12

        # Defect #4 regression: LPImpulseResponse tcode integration uses L*Sigma*L' (and L2 for tcode=6)
        _, tr_lp_tc = transform_tcode(ts2; tcodes=[5, 6])
        L1 = Matrix(LowerTriangular(ones(Float64, H, H)))
        L2 = L1 * L1
        lpir_tc = invert_transform(lpir, tr_lp_tc)
        @test lpir_tc._cross_cov[1] ≈ L1 * cc[1] * L1' atol = 1e-12
        @test lpir_tc._cross_cov[2] ≈ L2 * cc[2] * L2' atol = 1e-12
        @test lpir_tc.se[:, 1] ≈ sqrt.(diag(L1 * cc[1] * L1')) atol = 1e-12
        @test lpir_tc.se[:, 2] ≈ sqrt.(diag(L2 * cc[2] * L2')) atol = 1e-12
        lpir_nocov = LPImpulseResponse{Float64}(ir_vals[:, :, 1], ir_vals[:, :, 1] .- 0.1,
                                                ir_vals[:, :, 1] .+ 0.1, fill(0.05, H, 2),
                                                H - 1, ["gdp", "rate"], "s1", :newey_west, 0.9, nothing)
        lpir_nocov_tc = invert_transform(lpir_nocov, tr_lp_tc)
        @test all(isnan, lpir_nocov_tc.se)

        qir = QuantileImpulseResponse{Float64}(ir_vals, ir_vals .- 0.1, ir_vals .+ 0.1, H,
                                               [0.2, 0.5, 0.8], 0.5, 1.0, :analytical,
                                               :bootstrap, 0.9, ["gdp", "rate"], ["s1", "s2"])
        @test invert_transform(qir, tr_fc).values[:, 1, 1] ≈ ir_inv.values[:, 1, 1] atol = 1e-12

        oir = OccBinIRF{Float64}(ir_vals[:, :, 1], ir_vals[:, :, 1] .* 0.8, zeros(Int, H, 1), ["gdp", "rate"], "s1")
        @test invert_transform(oir, tr_fc).linear[:, 1] ≈ ir_inv.values[:, 1, 1] atol = 1e-12

        # Negative rebase scale swaps ci_lower & ci_upper cleanly
        ts_neg_rb = TimeSeriesData(reshape([-10.0, -20.0, -30.0, -40.0], :, 1); varnames=["n"])
        _, tr_neg_rb = rebase_index(ts_neg_rb, 2; base_value=100.0)
        vf_n = VARForecast{Float64}([50.0;;], [40.0;;], [60.0;;], 1, :bootstrap, 0.9, ["n"], nothing, nothing)
        vf_n_inv = invert_transform(vf_n, tr_neg_rb)
        @test vf_n_inv.ci_lower[1, 1] <= vf_n_inv.forecast[1, 1] <= vf_n_inv.ci_upper[1, 1]
        @test vf_n_inv.ci_lower[1, 1] ≈ -12.0 atol = 1e-12
    end

    # =========================================================================
    # 7. Pillar 3, 5 & 6: Degenerate corners, display/report & error paths
    # =========================================================================
    @testset "Degenerate corners, report() & validation errors" begin
        # Zero-dispersion, zero-IQR tie, all-NaN, and interior NaN safety
        X_deg = hcat(
            fill(5.0, 8),
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0],
            fill(NaN, 8),
            [1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        ts_deg = TimeSeriesData(X_deg; varnames=["cst", "tie", "allnan", "gap"])
        for m in (:zscore, :demean, :minmax, :iqr, :mad)
            d_m, tr_m = scale_data(ts_deg; method=m)
            @test all(isfinite, d_m.data[:, 1:2])
            @test all(isnan, d_m.data[:, 3])
            @test isnan(d_m.data[2, 4])
            r_m = invert_transform(d_m, tr_m)
            @test r_m.data[:, 1:2] ≈ X_deg[:, 1:2] atol = 1e-12
            @test all(isnan, r_m.data[:, 3])
            @test isnan(r_m.data[2, 4])
            @test r_m.data[[1; 3:8], 4] ≈ X_deg[[1; 3:8], 4] atol = 1e-12
        end

        # Base.show & report across :text, :latex, :html backends
        _, t1 = transform_tcode(ts[:, 1:2]; tcodes=[5, 2])
        _, t2 = detrend_data(ts[:, 1:2]; degree=1, breaks=["2015Q1"])
        _, t3 = scale_data(ts[:, 1:2]; method=:zscore)
        tr_show = compose_transforms(t1, t2, t3)
        @test occursin("DataTransform", sprint(show, tr_show; context=:compact => true))
        for be in (:text, :latex, :html)
            out = with_display_backend(be) do
                sprint(io -> report(io, tr_show))
            end
            @test occursin("DataTransform", out)
            @test occursin("Stage 1", out) && occursin("Stage 3", out)
        end
        _, tr_bg = scale_data(pd; method=:zscore, by_group=true)
        @test occursin("3 groups", sprint(io -> report(io, tr_bg)))

        # Validation / @test_throws sweep
        @test_throws ArgumentError scale_data(ts; method=:bogus)
        @test_throws ArgumentError scale_data(pd; by_group=true, by_time=true)
        @test_throws ArgumentError scale_data(ts; by_group=true)
        @test_throws ArgumentError scale_data(cs_w; by_time=true)
        @test_throws ArgumentError scale_data(ts; weights=ones(5))
        @test_throws DataValidationError scale_data(ts; weights=fill(-1.0, T_ts))
        @test_throws DataValidationError scale_data(ts; weights=zeros(T_ts))
        @test_throws ArgumentError detrend_data(ts; degree=-1)
        @test_throws ArgumentError detrend_data(ts; breaks=["1900Q1"])
        @test_throws ArgumentError rebase_index(ts, 1; base_value=0.0)
        @test_throws ArgumentError rebase_index(ts, "1900Q1")
        @test_throws DataValidationError rebase_index(TimeSeriesData(zeros(5, 1)), 1)
        @test_throws ArgumentError compose_transforms()
        @test_throws ArgumentError compose_transforms(t1, tr_bg)
        @test_throws ArgumentError invert_transform(ts[:, 1:2], tr_show; kind=:bogus)
        @test_throws ArgumentError invert_transform(randn(rng, 5, 2), tr_bg)
        @test_throws ArgumentError invert_transform(ARIMAForecast{Float64}([0.1], [0.0], [0.2], [0.1], 1, 0.9, nothing), tr_show)
        @test_throws ArgumentError apply_filter(ts, :polynomial; degree=-1)
    end
end
