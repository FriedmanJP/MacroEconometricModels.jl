# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Distributions
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using StatsAPI
using Tables
using Test

const _MEM_OM = MacroEconometricModels

@testset "Outliers, Validation v2.2 & Missing-Data Diagnostics (#1119, #1125)" begin

    # =========================================================================
    # 1. Validation v2.2: obs_labels, weights, drop_constant, preserve_binary
    # =========================================================================
    @testset "Validation metadata & binary/constant guards" begin
        rng = Xoshiro(111901)

        # CrossSectionData obs_labels & weights preserved through fix/dropna/keeprows
        X_cs = [1.0 10.0; NaN 20.0; 3.0 30.0; 4.0 Inf; 5.0 50.0;
                6.0 60.0; 7.0 70.0; 8.0 80.0; 9.0 90.0; 10.0 100.0]
        lbls = ["c$i" for i in 1:10]
        wts = Float64.(1:10)
        cs = CrossSectionData(X_cs; varnames=["a", "b"], obs_id=collect(101:110),
                              obs_labels=lbls, weights=wts)

        cs_lw = fix(cs; method=:listwise)
        keep_idx = [1, 3, 5, 6, 7, 8, 9, 10]
        @test cs_lw.obs_labels == lbls[keep_idx]
        @test cs_lw.weights == wts[keep_idx]
        @test cs_lw.obs_id == collect(101:110)[keep_idx]

        cs_mn = fix(cs; method=:mean)
        @test cs_mn.obs_labels == lbls
        @test cs_mn.weights == wts
        @test cs_mn.data[2, 1] ≈ mean([1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        @test cs_mn.data[4, 2] ≈ mean([10.0, 20.0, 30.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
        @test cs_mn.obs_labels !== cs.obs_labels
        @test cs_mn.weights !== cs.weights

        cs_ip = fix(cs; method=:interpolate)
        @test cs_ip.obs_labels == lbls && cs_ip.weights == wts

        cs_dn = dropna(cs)
        @test cs_dn.obs_labels == lbls[keep_idx] && cs_dn.weights == wts[keep_idx]

        cs_kr = keeprows(cs, [2, 5, 9])
        @test cs_kr.obs_labels == ["c2", "c5", "c9"] && cs_kr.weights == [2.0, 5.0, 9.0]

        # drop_constant=false keeps intercept/constant columns across all 3 containers
        ts_c = TimeSeriesData(hcat(ones(12), Float64.(1:12)); varnames=["const", "x"])
        @test nvars(fix(ts_c; method=:mean, drop_constant=false)) == 2
        @test varnames(fix(ts_c; method=:mean, drop_constant=false)) == ["const", "x"]
        _MEM_OM._suppress_warnings() do
            @test nvars(fix(ts_c; method=:mean, drop_constant=true)) == 1
        end

        cs_c = CrossSectionData(hcat(fill(7.0, 10), randn(rng, 10));
                                varnames=["c", "x"], obs_labels=lbls, weights=wts)
        cs_cf = fix(cs_c; method=:mean, drop_constant=false)
        @test nvars(cs_cf) == 2 && cs_cf.data[:, 1] == fill(7.0, 10)
        @test cs_cf.obs_labels == lbls && cs_cf.weights == wts

        df_pc = DataFrame(g=repeat(1:2; inner=6), t=repeat(1:6, 2),
                          c=ones(12), x=Float64.(1:12))
        pd_c = xtset(df_pc, :g, :t)
        @test nvars(fix(pd_c; method=:mean, drop_constant=false)) == 2

        # preserve_binary=true vs false on CrossSectionData (logit compatibility!)
        n_bin = 60
        x_cov = randn(rng, n_bin)
        y_bin = Float64.(x_cov .+ 0.8 .* randn(rng, n_bin) .> 0.0)
        # Force majority 1s with fractional mean != 0, 1
        y_bin_na = copy(y_bin)
        y_bin_na[1] = 1.0; y_bin_na[2] = 1.0; y_bin_na[3] = 0.0
        y_bin_na[[5, 12, 25]] .= NaN
        cs_bin = CrossSectionData(hcat(y_bin_na, x_cov); varnames=["y", "x"])
        cs_bin_keep = fix(cs_bin; method=:interpolate, preserve_binary=true)
        @test all(v -> v == 0.0 || v == 1.0, cs_bin_keep.data[:, 1])
        m_logit = estimate_logit(cs_bin_keep.data[:, 1], hcat(ones(n_bin), cs_bin_keep.data[:, 2]))
        @test length(coef(m_logit)) == 2 && all(isfinite, coef(m_logit))

        cs_bin_raw = fix(cs_bin; method=:interpolate, preserve_binary=false)
        @test any(v -> 0.0 < v < 1.0, cs_bin_raw.data[:, 1])

        # TimeSeriesData binary preservation under :interpolate and :mean
        ts_bin = TimeSeriesData(hcat([0.0, NaN, NaN, 1.0, 1.0, 1.0, 0.0, NaN, 0.0, 1.0],
                                     Float64.(1:10)); varnames=["ind", "x"])
        ts_bi = fix(ts_bin; method=:interpolate, preserve_binary=true)
        @test ts_bi.data[[2, 3, 8], 1] == [0.0, 1.0, 0.0]
        @test all(v -> v == 0.0 || v == 1.0, ts_bi.data[:, 1])
        ts_bm = fix(ts_bin; method=:mean, preserve_binary=true)
        @test all(v -> v == 0.0 || v == 1.0, ts_bm.data[:, 1])
        ts_bi_raw = fix(ts_bin; method=:interpolate, preserve_binary=false)
        @test ts_bi_raw.data[2, 1] ≈ 1.0 / 3.0 atol = 1e-12

        # PanelData binary preservation including entirely-missing entity fallback
        df_pb = DataFrame(
            g=repeat(1:2; inner=5), t=repeat(1:5, 2),
            dem=[0.0, NaN, 1.0, 1.0, 1.0, NaN, NaN, NaN, NaN, NaN],
            x=Float64.(1:10),
        )
        pd_b = xtset(df_pb, :g, :t)
        pd_bi = @test_logs (:warn, r"entirely missing") match_mode=:any fix(pd_b; method=:interpolate, preserve_binary=true)
        @test all(v -> v == 0.0 || v == 1.0, pd_bi.data[:, 1])
        @test pd_bi.data[2, 1] == 1.0
        @test all(==(1.0), pd_bi.data[6:10, 1])

        pd_bm = @test_logs (:warn, r"entirely missing") match_mode=:any fix(pd_b; method=:mean, preserve_binary=true)
        @test all(v -> v == 0.0 || v == 1.0, pd_bm.data[:, 1])
        @test all(==(1.0), pd_bm.data[6:10, 1])
    end

    # =========================================================================
    # 2. detect_outliers: 10xIQR tie safety, MAD, z-score, slicing & Tables
    # =========================================================================
    @testset "detect_outliers" begin
        # Exact IQR oracle: 1..19 + extreme 500
        x = vcat(collect(1.0:19.0), [500.0])
        q25, q50, q75 = quantile(x, 0.25), median(x), quantile(x, 0.75)
        iqr_x = q75 - q25
        ts_o = TimeSeriesData(hcat(x, vcat(fill(0.0, 10), fill(1.0, 10)));
                              varnames=["val", "bin"])
        od_iqr = detect_outliers(ts_o; method=:iqr, threshold=10.0)
        @test od_iqr isa OutlierDiagnostic{Float64}
        @test od_iqr.n_outliers == [1, 0]
        @test od_iqr.mask[20, 1] && count(@view od_iqr.mask[:, 1]) == 1
        @test od_iqr.pct_outliers[1] ≈ 5.0 atol = 1e-12
        @test od_iqr.lower_bounds[1] ≈ q50 - 10.0 * iqr_x atol = 1e-12
        @test od_iqr.upper_bounds[1] ≈ q50 + 10.0 * iqr_x atol = 1e-12
        @test od_iqr.lower_bounds[2] == -Inf && od_iqr.upper_bounds[2] == Inf

        # Zero-IQR tie protection: mostly tied sparse values must NOT divide by 0 or flag non-ties
        x_tied = vcat(fill(0.0, 16), [1.0, 2.0, 3.0, 4.0])
        od_tied = detect_outliers(TimeSeriesData(x_tied; varname="sparse");
                                  method=:iqr, threshold=10.0)
        @test od_tied.n_outliers == [0]
        @test !any(od_tied.mask)
        @test od_tied.lower_bounds == [-Inf] && od_tied.upper_bounds == [Inf]

        # Constant column protection across all three methods
        d_const = TimeSeriesData(fill(5.0, 15))
        for m in (:iqr, :mad, :zscore)
            od_k = detect_outliers(d_const; method=m, threshold=3.0)
            @test od_k.n_outliers == [0] && !any(od_k.mask)
        end

        # MAD exact oracle
        mad_x = 1.4826 * median(abs.(x .- q50))
        od_mad = detect_outliers(ts_o; method=:mad, threshold=5.0)
        @test od_mad.lower_bounds[1] ≈ q50 - 5.0 * mad_x atol = 1e-12
        @test od_mad.upper_bounds[1] ≈ q50 + 5.0 * mad_x atol = 1e-12
        @test od_mad.mask[20, 1]

        # Z-score exact oracle + NaN/Inf excluded from mask and pct denominator
        x_ni = copy(x)
        x_ni[2] = NaN
        x_ni[3] = Inf
        fv_ni = filter(isfinite, x_ni)
        od_z = detect_outliers(TimeSeriesData(x_ni; varname="z"); method=:zscore, threshold=3.0)
        @test !od_z.mask[2, 1] && !od_z.mask[3, 1]
        @test od_z.mask[20, 1]
        @test od_z.lower_bounds[1] ≈ mean(fv_ni) - 3.0 * std(fv_ni) atol = 1e-12
        @test od_z.upper_bounds[1] ≈ mean(fv_ni) + 3.0 * std(fv_ni) atol = 1e-12
        @test od_z.pct_outliers[1] ≈ 100.0 / length(fv_ni) atol = 1e-12

        # skip_binary=false actually inspects binary column
        x_bin_skew = vcat(fill(0.0, 12), fill(1.0, 8))
        od_bs_skip = detect_outliers(TimeSeriesData(x_bin_skew); method=:zscore, threshold=1.0, skip_binary=true)
        od_bs_noskip = detect_outliers(TimeSeriesData(x_bin_skew); method=:zscore, threshold=1.0, skip_binary=false)
        @test od_bs_skip.n_outliers == [0]
        @test od_bs_noskip.n_outliers == [8]

        # PanelData by_group vs by_time vs both
        df_op = DataFrame(
            g=repeat(1:2; inner=10),
            t=repeat(1:10, 2),
            x=vcat(collect(1.0:9.0), [200.0], collect(1001.0:1010.0)),
        )
        pd_o = xtset(df_op, :g, :t)
        od_pg = detect_outliers(pd_o; method=:iqr, threshold=5.0, by_group=true)
        @test od_pg.mask[10, 1] && count(od_pg.mask) == 1
        # Global pooling misses nothing on g=1 (200 looks moderate vs 1000 scale), catches g=1 under by_group
        od_pglob = detect_outliers(pd_o; method=:iqr, threshold=5.0)
        @test !od_pglob.mask[10, 1]

        # by_time flags cross-sectional spike at t=5 only
        df_ot = DataFrame(
            g=repeat(1:10, 3),
            t=repeat(1:3; inner=10),
            x=vcat(fill(1.0, 10), [10.0, 10.1, 10.2, 9.9, 10.0, 9.8, 10.1, 10.0, 9.9, 500.0], fill(100.0, 10)),
        )
        pd_ot = xtset(df_ot, :g, :t)
        od_pt = detect_outliers(pd_ot; method=:iqr, threshold=5.0, by_time=true)
        spike_row = findfirst(i -> pd_ot.group_id[i] == 10 && pd_ot.time_id[i] == 2, 1:nobs(pd_ot))
        @test spike_row !== nothing
        @test od_pt.n_outliers == [1] && od_pt.mask[spike_row, 1]
        @test detect_outliers(pd_ot; method=:iqr, threshold=5.0, by_group=true, by_time=true).n_outliers == [0]

        # Float32 preservation, vars subsetting, report/show & Tables.jl
        od_f32 = detect_outliers(TimeSeriesData(Float32.(x)))
        @test od_f32 isa OutlierDiagnostic{Float32}
        od_sub = detect_outliers(ts_o; vars=["bin"], skip_binary=false, method=:zscore, threshold=0.5)
        @test od_sub.n_outliers[1] == 0 && od_sub.n_outliers[2] > 0

        rep = sprint(report, od_iqr)
        @test occursin("Outlier Diagnostic", rep) && occursin("val", rep) && occursin("5.0%", rep)
        @test occursin("Outlier Diagnostic", sprint(show, od_iqr))
        @test Tables.istable(typeof(od_iqr))
        df_od = DataFrame(od_iqr)
        @test names(df_od) == ["variable", "n_outliers", "pct_outliers", "lower_bound", "upper_bound"]
        @test df_od.n_outliers == [1, 0]

        # Invalid arguments
        @test_throws ArgumentError detect_outliers(ts_o; method=:bogus)
        @test_throws ArgumentError detect_outliers(ts_o; threshold=0.0)
        @test_throws ArgumentError detect_outliers(ts_o; threshold=-1.0)
        @test_throws ArgumentError detect_outliers(ts_o; threshold=NaN)
        @test_throws ArgumentError detect_outliers(ts_o; by_group=true)
        @test_throws ArgumentError detect_outliers(ts_o; by_time=true)
    end

    # =========================================================================
    # 3. clean_outliers, winsorize_data & trim_data
    # =========================================================================
    @testset "clean_outliers, winsorize_data & trim_data" begin
        # clean_outliers: :nan, :clip, :median, :local_median
        y_trend = collect(1.0:15.0)
        y_spike = copy(y_trend)
        y_spike[8] = 500.0
        ts_sp = TimeSeriesData(y_spike; varname="y", dates=["d$i" for i in 1:15])

        c_nan = clean_outliers(ts_sp; method=:iqr, threshold=5.0, action=:nan)
        @test isnan(c_nan.data[8, 1]) && c_nan.data[1, 1] == 1.0 && ts_sp.data[8, 1] == 500.0
        @test c_nan.dates == ts_sp.dates && c_nan.dates !== ts_sp.dates

        c_clip = clean_outliers(ts_sp; method=:iqr, threshold=5.0, action=:clip)
        od_sp = detect_outliers(ts_sp; method=:iqr, threshold=5.0)
        @test c_clip.data[8, 1] ≈ od_sp.upper_bounds[1] atol = 1e-12

        c_med = clean_outliers(ts_sp; method=:iqr, threshold=5.0, action=:median)
        @test c_med.data[8, 1] ≈ median(y_spike) atol = 1e-12

        c_loc = clean_outliers(ts_sp; method=:iqr, threshold=5.0, action=:local_median, window=5)
        @test c_loc.data[8, 1] ≈ median([6.0, 7.0, 9.0, 10.0]) atol = 1e-12

        # PanelData :local_median MUST NOT bleed across entity boundaries
        df_loc = DataFrame(
            g=repeat(1:2; inner=8), t=repeat(1:8, 2),
            x=vcat([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 900.0],
                   [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
        )
        pd_loc = xtset(df_loc, :g, :t)
        pd_cl = clean_outliers(pd_loc; method=:zscore, threshold=2.0, action=:local_median,
                               window=5, by_group=true)
        @test pd_cl.data[8, 1] ≈ 1.0 atol = 1e-12

        # winsorize_data unweighted oracle & binary skip
        v_w = vcat(collect(1.0:99.0), [1000.0])
        cs_w = CrossSectionData(hcat(v_w, vcat(fill(0.0, 50), fill(1.0, 50)));
                                varnames=["x", "bin"], obs_labels=["r$i" for i in 1:100])
        dw = winsorize_data(cs_w; limits=(0.05, 0.95))
        @test dw.data[1, 1] ≈ quantile(v_w, 0.05) atol = 1e-12
        @test dw.data[100, 1] ≈ quantile(v_w, 0.95) atol = 1e-12
        @test dw.data[:, 2] == cs_w.data[:, 2]
        @test dw.obs_labels == cs_w.obs_labels
        @test cs_w.data[100, 1] == 1000.0

        # Weighted quantile symmetry Q_{-x}(p) = -Q_x(1-p), scale invariance & zero-weight exclusion
        xw = [1.0, 2.0, 3.0, 4.0, 100.0]
        wt = [10.0, 1.0, 1.0, 1.0, 0.0]
        cs_wt = CrossSectionData(reshape(xw, :, 1); varnames=["x"], weights=wt)
        dw_wt = winsorize_data(cs_wt; limits=(0.2, 0.8))
        dw_wt_scaled = winsorize_data(cs_wt; limits=(0.2, 0.8), weights=100.0 .* wt)
        @test dw_wt.data ≈ dw_wt_scaled.data atol = 1e-12
        @test dw_wt.data[5, 1] < 4.0 # zero-weight 100.0 excluded from cutoff!
        cs_neg = CrossSectionData(reshape(-xw, :, 1); varnames=["x"], weights=wt)
        dw_neg = winsorize_data(cs_neg; limits=(0.2, 0.8))
        @test dw_neg.data ≈ -dw_wt.data atol = 1e-12

        # PanelData by_time winsorization isolates each cross-section
        df_wt = DataFrame(
            g=repeat(1:5, 2), t=repeat(1:2; inner=5),
            x=[1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        )
        pd_wt = xtset(df_wt, :g, :t)
        pd_w = winsorize_data(pd_wt; limits=(0.25, 0.75), by_time=true)
        @test pd_w.data[pd_w.time_id .== 1, 1] ≈ [2.0, 2.0, 3.0, 4.0, 4.0] atol = 1e-12
        @test pd_w.data[pd_w.time_id .== 2, 1] ≈ [200.0, 200.0, 300.0, 400.0, 400.0] atol = 1e-12

        # trim_data: drop_rows=false (NaN mask) vs drop_rows=true (drops rows + metadata)
        cs_tr_nan = trim_data(cs_w; limits=(0.05, 0.95), drop_rows=false)
        @test nobs(cs_tr_nan) == 100
        @test count(isnan, cs_tr_nan.data[:, 1]) == 10
        @test isnan(cs_tr_nan.data[100, 1]) && !any(isnan, cs_tr_nan.data[:, 2])

        cs_tr_drop = trim_data(cs_w; limits=(0.05, 0.95), drop_rows=true)
        @test nobs(cs_tr_drop) == 90
        @test cs_tr_drop.obs_labels == ["r$i" for i in 6:95]

        # Invalid option sweep
        @test_throws ArgumentError clean_outliers(ts_sp; action=:bogus)
        @test_throws ArgumentError clean_outliers(ts_sp; window=0)
        @test_throws ArgumentError winsorize_data(ts_sp; limits=(0.8, 0.2))
        @test_throws ArgumentError winsorize_data(ts_sp; limits=(-0.1, 0.9))
        @test_throws ArgumentError trim_data(ts_sp; limits=(0.5, 0.5))
        @test_throws ArgumentError winsorize_data(ts_sp; weights=[1.0, 2.0])
        @test_throws DataValidationError winsorize_data(ts_sp; weights=fill(-1.0, 15))
        @test_throws DataValidationError winsorize_data(ts_sp; weights=zeros(15))
        @test_throws ArgumentError winsorize_data(ts_sp; by_group=true)
    end

    # =========================================================================
    # 4. diagnose_missing: taxonomy, panels, real bundled datasets & Tables
    # =========================================================================
    @testset "diagnose_missing" begin
        # All 5 pattern tags + Inf treated as missing + exact sum identity
        mat = ones(40, 5)
        # col 1: :complete
        # col 2: :leading_inception (5 leading)
        mat[1:5, 2] .= NaN
        # col 3: :monotone_ragged (2 leading, 4 trailing)
        mat[1:2, 3] .= NaN; mat[37:40, 3] .= NaN
        # col 4: :block_missing (6 contiguous interior)
        mat[15:20, 4] .= NaN
        # col 5: :arbitrary (scattered interior incl. Inf)
        mat[10, 5] = NaN; mat[20, 5] = Inf; mat[25, 5] = NaN

        ts_m = TimeSeriesData(mat; varnames=["comp", "lead", "rag", "blk", "arb"],
                              dates=["t$i" for i in 1:40])
        md = diagnose_missing(ts_m)
        @test md isa MissingDiagnostic{Float64}
        @test md.n_leading == [0, 5, 2, 0, 0]
        @test md.n_interior == [0, 0, 0, 6, 3]
        @test md.max_interior_gap == [0, 0, 0, 6, 1]
        @test md.n_trailing == [0, 0, 4, 0, 0]
        @test md.n_total_missing == [0, 5, 6, 6, 3]
        @test md.n_leading .+ md.n_interior .+ md.n_trailing == md.n_total_missing
        @test md.pct_missing ≈ 100.0 .* md.n_total_missing ./ 40.0 atol = 1e-12
        @test md.patterns == [:complete, :leading_inception, :monotone_ragged, :block_missing, :arbitrary]
        @test md.overall_pattern == :arbitrary
        @test md.co_missing == md.co_missing'
        @test diag(md.co_missing) == md.n_total_missing
        @test md.co_missing[2, 3] == 2  # rows 1:2
        @test md.co_missing[4, 5] == 1  # row 20
        @test md.row_labels == ["t$i" for i in 1:40]
        @test isempty(md.entity_names) && size(md.entity_pct_missing) == (0, 0)

        # Pure :complete, :leading_inception & :monotone_ragged overall tags
        @test diagnose_missing(TimeSeriesData(ones(10, 2))).overall_pattern == :complete
        @test diagnose_missing(ts_m[:, ["comp", "lead"]]).overall_pattern == :leading_inception
        @test diagnose_missing(ts_m[:, ["comp", "lead", "rag"]]).overall_pattern == :monotone_ragged
        @test diagnose_missing(ts_m[:, ["comp", "blk"]]).overall_pattern == :block_missing

        # PanelData time-ordered per-entity decomposition & full-entity :block_missing
        df_mp = DataFrame(
            g=repeat(["A", "B"]; inner=5),
            t=repeat(1:5, 2),
            x=[NaN, 1.0, 2.0, 3.0, NaN, 1.0, NaN, 3.0, 4.0, 5.0],
            y=[1.0, 2.0, 3.0, 4.0, 5.0, NaN, NaN, NaN, NaN, NaN],
        )
        # Shuffle rows to prove time sorting
        perm = [10, 3, 1, 7, 5, 2, 8, 4, 9, 6]
        pd_m = xtset(df_mp[perm, :], :g, :t)
        md_p = diagnose_missing(pd_m)
        @test md_p.n_leading[1] == 1 && md_p.n_interior[1] == 1 && md_p.n_trailing[1] == 1
        @test md_p.max_interior_gap[1] == 1
        @test md_p.patterns[2] == :block_missing
        @test md_p.entity_names == ["A", "B"]
        @test md_p.entity_pct_missing ≈ [40.0 0.0; 20.0 100.0] atol = 1e-12

        # CrossSectionData row_labels from obs_labels
        cs_m = CrossSectionData([1.0 NaN; 2.0 3.0]; varnames=["a", "b"], obs_labels=["USA", "JPN"])
        md_cs = diagnose_missing(cs_m)
        @test md_cs.row_labels == ["USA", "JPN"]

        # Bundled real datasets smoke + exact totals
        for ds in (:fred_md, :mroz, :ddcg)
            d_ex = load_example(ds)
            md_ex = diagnose_missing(d_ex)
            @test sum(md_ex.n_total_missing) == count(!isfinite, d_ex.data)
            @test md_ex.n_leading .+ md_ex.n_interior .+ md_ex.n_trailing == md_ex.n_total_missing
        end
        @test sum(diagnose_missing(load_example(:fred_md)).n_total_missing) == 798
        @test sum(diagnose_missing(load_example(:mroz)).n_total_missing) == 650

        # report, show & Tables.jl
        rep_md = sprint(report, md)
        @test occursin("Missing-Data Diagnostic", rep_md) && occursin("arbitrary", rep_md)
        @test occursin("Missing-Data Diagnostic", sprint(show, md))
        @test Tables.istable(typeof(md))
        df_md = DataFrame(md)
        @test nrow(df_md) == 5 && df_md.n_total_missing == [0, 5, 6, 6, 3]
    end

    # =========================================================================
    # 5. _em_mvn_fit & test_mcar (Little 1988) — oracle, affine, EM, MC
    # =========================================================================
    @testset "test_mcar (Little 1988) & Gaussian EM" begin
        rng = Xoshiro(112501)

        # Complete data fast path: df=0, d²=0, pvalue=1, exact MLE
        X_full = randn(rng, 120, 3) .+ [5.0 -2.0 10.0]
        r_full = test_mcar(CrossSectionData(X_full))
        @test r_full.df == 0 && r_full.statistic == 0.0 && r_full.pvalue == 1.0
        @test r_full.n_patterns == 1 && r_full.pattern_counts == [120] && r_full.converged
        @test r_full.mu_hat ≈ vec(mean(X_full; dims=1)) atol = 1e-12
        @test r_full.sigma_hat ≈ cov(X_full; corrected=false) atol = 1e-12
        @test StatsAPI.pvalue(r_full) == 1.0

        # Correlated 3-var data with missingness + all-NaN row dropped
        mu_true = [10.0, -3.0, 5.0]
        Sig_true = [1.0 0.6 0.3; 0.6 1.0 0.5; 0.3 0.5 1.0]
        L_true = cholesky(Symmetric(Sig_true)).L
        X_base = randn(rng, 250, 3) * L_true' .+ mu_true'
        X_miss = copy(X_base)
        for i in 1:250
            rand(rng) < 0.25 && (X_miss[i, 2] = NaN)
            rand(rng) < 0.20 && (X_miss[i, 3] = NaN)
        end
        X_with_empty = vcat(X_miss, fill(NaN, 1, 3))

        # EM log-likelihood monotonicity & max_iter=1 honesty
        fit_em = _MEM_OM._em_mvn_fit(X_miss; max_iter=200, tol=1e-12, ridge=1e-8)
        @test fit_em.converged
        @test all(diff(fit_em.loglik_history) .>= -1e-9)
        fit_1 = _MEM_OM._em_mvn_fit(X_miss; max_iter=1, tol=1e-12, ridge=1e-8)
        @test !fit_1.converged && fit_1.iterations == 1

        # Independent closed-form Little (1988) d² oracle from (res.mu_hat, res.sigma_hat)
        cs_mcar = CrossSectionData(X_with_empty; varnames=["y1", "y2", "y3"])
        r_mcar = test_mcar(cs_mcar; max_iter=500, tol=1e-11)
        @test r_mcar.n_obs == 250
        @test r_mcar.converged
        pats = Dict{Vector{Int},Vector{Int}}()
        for i in 1:250
            oc = findall(isfinite, @view X_miss[i, :])
            push!(get!(pats, oc, Int[]), i)
        end
        d2_oracle = 0.0
        df_oracle = -3
        for (oc, rows) in pats
            ybar = vec(mean(X_miss[rows, oc]; dims=1))
            diff_p = ybar .- r_mcar.mu_hat[oc]
            Sig_oo = (250 / 249) .* r_mcar.sigma_hat[oc, oc]
            d2_oracle += length(rows) * dot(diff_p, Sig_oo \ diff_p)
            df_oracle += length(oc)
        end
        @test r_mcar.statistic ≈ d2_oracle atol = 1e-9
        @test r_mcar.df == df_oracle
        @test r_mcar.pvalue ≈ ccdf(Chisq(df_oracle), d2_oracle) atol = 1e-10

        # Scale & invertible affine invariance on identical observation pattern
        # Diagonal scale/shift preserves missingness patterns verbatim
        scales = [100.0, 0.01, 25.0]
        shifts = [1000.0, -500.0, 42.0]
        X_scaled = X_miss .* scales' .+ shifts'
        r_sc = test_mcar(CrossSectionData(X_scaled); max_iter=500, tol=1e-11)
        @test r_sc.statistic ≈ r_mcar.statistic atol = 1e-6
        @test r_sc.pvalue ≈ r_mcar.pvalue atol = 1e-6
        @test r_sc.df == r_mcar.df
        @test r_sc.mu_hat ≈ r_mcar.mu_hat .* scales .+ shifts atol = 1e-5

        # Full non-diagonal invertible affine invariance on complete subset
        A_aff = [10.0 0.5 -2.0; 0.0 0.05 1.0; -1.0 0.2 5.0]
        r_aff0 = test_mcar(CrossSectionData(X_base))
        r_aff1 = test_mcar(CrossSectionData(X_base * A_aff .+ shifts'))
        @test r_aff1.sigma_hat ≈ A_aff' * r_aff0.sigma_hat * A_aff atol = 1e-6

        # TimeSeriesData, PanelData, Float32 & report/show
        ts_mc = TimeSeriesData(X_miss)
        r_ts = test_mcar(ts_mc; tol=1e-10)
        @test r_ts.statistic ≈ r_mcar.statistic atol = 1e-7
        pd_mc = xtset(DataFrame(g=repeat(1:10; inner=25), t=repeat(1:25, 10),
                                y1=X_miss[:, 1], y2=X_miss[:, 2], y3=X_miss[:, 3]), :g, :t)
        r_pd = test_mcar(pd_mc; tol=1e-10)
        @test r_pd.statistic ≈ r_mcar.statistic atol = 1e-7
        r_f32 = test_mcar(CrossSectionData(Float32.(X_miss)))
        @test r_f32 isa MCARTestResult{Float32} && r_f32.converged

        rep_mc = sprint(report, r_mcar)
        @test occursin("Little's (1988) MCAR Test", rep_mc)
        @test occursin("H₀", rep_mc) && occursin("d² statistic", rep_mc)
        @test occursin("χ²($(r_mcar.df))", rep_mc)
        @test occursin("Little's (1988) MCAR Test", sprint(show, r_mcar))

        # Input validation throws
        @test_throws DataValidationError test_mcar(TimeSeriesData(randn(rng, 20, 1)))
        @test_throws DataValidationError test_mcar(CrossSectionData(fill(NaN, 10, 2)))
        @test_throws DataValidationError test_mcar(CrossSectionData(hcat(randn(rng, 10), fill(NaN, 10))))
        @test_throws ArgumentError test_mcar(cs_mcar; max_iter=0)
        @test_throws ArgumentError test_mcar(cs_mcar; tol=0.0)
        @test_throws ArgumentError test_mcar(cs_mcar; ridge=-1e-4)

        # Pillar 4: Compact deterministic Monte Carlo size (MCAR) & power (MAR)
        R_null = 120
        rej_null = 0
        for _ in 1:R_null
            X = randn(rng, 200, 3) * L_true' .+ mu_true'
            for i in 1:200
                rand(rng) < 0.25 && (X[i, 2] = NaN)
                rand(rng) < 0.25 && (X[i, 3] = NaN)
            end
            test_mcar(CrossSectionData(X); max_iter=200, tol=1e-7).pvalue < 0.05 && (rej_null += 1)
        end
        size_hat = rej_null / R_null
        @test 0.01 <= size_hat <= 0.125

        R_alt = 80
        rej_alt = 0
        for _ in 1:R_alt
            X = randn(rng, 200, 3) * L_true' .+ mu_true'
            for i in 1:200
                p_mar = 1.0 / (1.0 + exp(-2.5 * (X[i, 1] - mu_true[1])))
                rand(rng) < p_mar && (X[i, 2] = NaN)
            end
            test_mcar(CrossSectionData(X); max_iter=200, tol=1e-7).pvalue < 0.05 && (rej_alt += 1)
        end
        power_hat = rej_alt / R_alt
        @test power_hat >= 0.85
    end
end
