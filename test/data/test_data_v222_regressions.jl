# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using Distributions
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_DV222 = MacroEconometricModels

@testset "Data & Imputation v2.2.2 Regressions (EMP-001..005, 009..016, 018, 133)" begin

    # =========================================================================
    # EMP-001: impute_multiple(:kalman_arima, d_ar=0) uses unconditional mean
    # =========================================================================
    @testset "EMP-001: :kalman_arima d_ar=0 level mean" begin
        rng = Xoshiro(22201)
        y = zeros(200)
        y[1] = 10.0
        for t in 2:200
            y[t] = 2.0 + 0.8 * y[t - 1] + 0.5 * randn(rng) # mu = 10.0, c = 2.0
        end
        gap = 100:112
        true_mean = mean(y[gap])
        y[gap] .= NaN
        ts = TimeSeriesData(y; varname="y")
        mi = impute_multiple(ts; M=12, method=:kalman_arima, p_ar=1, d_ar=0, q_ar=0, seed=42)
        mi_mean = mean(mean(mi[m].data[gap, 1]) for m in 1:12)
        @test abs(mi_mean - true_mean) < 1.5
        @test mi_mean > 7.5
    end

    # =========================================================================
    # EMP-002 & EMP-003: Calendar-spaced xtset grid & calendar cadence
    # =========================================================================
    @testset "EMP-002 & EMP-003: Calendar gaps in xtset and lag_data" begin
        df = DataFrame(
            id = repeat(["A", "B"]; inner=3),
            q = repeat([Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 10, 1)], 2),
            y = [10.0, 20.0, 40.0, 1.0, 2.0, 4.0],
        )
        pd = xtset(df, :id, :q; frequency=Quarterly)
        @test sort(unique(pd.time_id)) == [1, 2, 4]
        pl = panel_lag(pd, :y, 1)
        ld = vec(lag_data(pd, 1).data)
        @test isequal(pl, [NaN, 10.0, NaN, NaN, 1.0, NaN])
        @test isequal(pl, ld)
        @test isequal(panel_lead(pd, :y, 1), [20.0, NaN, NaN, 2.0, NaN, NaN])
        @test isequal(panel_diff(pd, :y, 1), [NaN, 10.0, NaN, NaN, 1.0, NaN])

        # String quarterly panel with missing 2020Q3
        df_s = DataFrame(
            id = repeat(["A", "B"]; inner=3),
            q = repeat(["2020Q1", "2020Q2", "2020Q4"], 2),
            y = [10.0, 20.0, 40.0, 1.0, 2.0, 4.0],
        )
        pd_s = xtset(df_s, :id, :q; frequency=Quarterly)
        @test sort(unique(pd_s.time_id)) == [1, 2, 4]

        # Non-calendar string labels still dense-rank cleanly
        df_nc = DataFrame(id=["A", "A", "A"], lbl=["p1", "p2", "p9"], y=[1.0, 2.0, 3.0])
        @test xtset(df_nc, :id, :lbl).time_id == [1, 2, 3]

        # EMP-003: majority gaps must not flip calendar cadence to 2Q
        ts_gap = TimeSeriesData([10.0, 20.0, 40.0, 60.0];
                                dates=["2020Q1", "2020Q2", "2020Q4", "2021Q2"],
                                frequency=Quarterly)
        @test isequal(vec(lag_data(ts_gap, 1).data), [NaN, 10.0, NaN, NaN])
        @test isequal(vec(lead_data(ts_gap, 1).data), [20.0, NaN, NaN, NaN])
        @test isequal(vec(diff_data(ts_gap).data), [NaN, 10.0, NaN, NaN])
    end

    # =========================================================================
    # EMP-004 & EMP-133: CrossSectionData validation in convert.jl
    # =========================================================================
    @testset "EMP-004 & EMP-133: convert.jl validation & fuzzy RDD selector" begin
        rng = Xoshiro(22204)
        n = 40
        x = randn(rng, n)
        d_bin = Float64.(x .> 0)
        d_nan = copy(d_bin); d_nan[3] = NaN
        d_bad = copy(d_bin); d_bad[5] = 2.0
        cs_nan = CrossSectionData(hcat(d_nan, x); varnames=["d", "x"])
        cs_bad = CrossSectionData(hcat(d_bad, x); varnames=["d", "x"])
        @test_throws DataValidationError estimate_propensity_score(cs_nan, :d, [:x])
        @test_throws DataValidationError estimate_propensity_score(cs_bad, :d, [:x])

        # EMP-133: fuzzy::Symbol / String / Int column selector forwarding
        r_var = rand(rng, 120) .* 2.0 .- 1.0
        z_f = Float64.(r_var .>= 0.0)
        d_f = Float64.((0.7 .* z_f .+ 0.3 .* rand(rng, 120)) .> 0.5)
        y_f = 1.0 .+ 0.5 .* r_var .+ 2.0 .* d_f .+ 0.3 .* randn(rng, 120)
        cs_rdd = CrossSectionData(hcat(y_f, r_var, d_f); varnames=["y", "r", "treat"])
        rd_ref = estimate_rdd(y_f, r_var; cutoff=0.0, fuzzy=d_f)
        rd_sym = estimate_rdd(cs_rdd, :y, :r; cutoff=0.0, fuzzy=:treat)
        rd_str = estimate_rdd(cs_rdd, "y", "r"; cutoff=0.0, fuzzy="treat")
        rd_idx = estimate_rdd(cs_rdd, 1, 2; cutoff=0.0, fuzzy=3)
        @test isapprox(rd_sym.tau_bias_corrected, rd_ref.tau_bias_corrected; atol=1e-12)
        @test isapprox(rd_str.tau_bias_corrected, rd_ref.tau_bias_corrected; atol=1e-12)
        @test isapprox(rd_idx.tau_bias_corrected, rd_ref.tau_bias_corrected; atol=1e-12)
        @test_throws ArgumentError estimate_rdd(cs_rdd, :y, :r; fuzzy=true)
        @test_throws ArgumentError estimate_rdd(cs_rdd, :y, :r; fuzzy=:no_such_col)
    end

    # =========================================================================
    # EMP-005: :mice count heuristic & tcode positivity priority
    # =========================================================================
    @testset "EMP-005: :mice large integer continuous vs count & log tcode" begin
        rng = Xoshiro(22205)
        n = 40
        x = collect(1.0:Float64(n)) .+ 0.1 .* randn(rng, n)
        y = round.(200_000.0 .+ 5_000.0 .* x)
        gap = [5, 15, 25]
        y_true = y[gap]
        y_m = copy(y); y_m[gap] .= NaN
        cs = CrossSectionData(hcat(x, y_m); varnames=["x", "y"])
        meta = _MEM_DV222._mi_col_metadata(cs, copy(cs.data))
        @test !meta.is_count[2]
        @test !meta.is_int[2]

        mi = impute_multiple(cs; M=6, method=:mice, max_cycles=3, k_donors=3, seed=42)
        imp_mean = vec(mean(hcat((mi[m].data[gap, 2] for m in 1:6)...); dims=2))
        @test maximum(abs, imp_mean .- y_true) < 15_000.0

        # tcode in (4,5,6) enforces strict positivity BEFORE integer rounding
        col_log = [999.0, -2.0, 0.2, 999.0]
        _MEM_DV222._mi_apply_domain!(col_log, [1.0, NaN, NaN, 2.0], 5, false, true, true, 0.5)
        @test col_log[2] == 0.5
        @test col_log[3] == 0.2
    end

    # =========================================================================
    # EMP-009 & EMP-010: invert_transform alignment, SE-derived CIs, VECM & tcode 7
    # =========================================================================
    @testset "EMP-009 & EMP-010: invert_transform alignment & CI coherence" begin
        # EMP-009: composed detrend -> tcode=2 on Matrix input
        t_grid = collect(1.0:30.0)
        Y = reshape(3.0 .* t_grid .+ 10.0 .+ 0.2 .* sin.(t_grid), :, 1)
        ts = TimeSeriesData(Y; varnames=["y"], frequency=Quarterly,
                            dates=[Date(2010, 1, 1) + Month(3 * (i - 1)) for i in 1:30])
        d1, tr_dt = detrend_data(ts; degree=1)
        d2, tr_tc = transform_tcode(d1; tcodes=[2])
        tr = compose_transforms(tr_dt, tr_tc)
        rec_ts = invert_transform(d2, tr)
        rec_mat = invert_transform(Matrix(d2.data), tr)
        @test maximum(abs, rec_ts.data .- Y[2:end, :]) < 1e-10
        @test maximum(abs, rec_mat .- Y[2:end, :]) < 1e-10

        # OOS dated TimeSeriesData with default time_index=1:10 aligns by date offset
        y_oos = 3.0 .* collect(31.0:35.0) .+ 10.0
        dts_oos = [Date(2010, 1, 1) + Month(3 * (i - 1)) for i in 31:35]
        ts_oos = TimeSeriesData(reshape(y_oos, :, 1); varnames=["y"],
                                frequency=Quarterly, dates=dts_oos)
        oos_dt = apply_transform(ts_oos, tr_dt)
        @test maximum(abs, invert_transform(oos_dt, tr_dt).data .- reshape(y_oos, :, 1)) < 1e-10

        # EMP-010: LPImpulseResponse cumulative tcode=2 recomputes CIs from exact se_out
        H = 8
        H1 = H + 1
        vals = reshape(fill(0.5, H1), :, 1)
        se_raw = fill(0.2, H1, 1)
        z68 = quantile(Normal(), 0.84)
        cc = [Matrix{Float64}(I, H1, H1) .* 0.04]
        lpir = LPImpulseResponse{Float64}(vals, vals .- z68 .* se_raw, vals .+ z68 .* se_raw,
                                          se_raw, H, ["y"], "s", :newey_west, 0.68, cc)
        lpir_inv = invert_transform(lpir, tr_tc)
        hw = lpir_inv.ci_upper[:, 1] .- lpir_inv.values[:, 1]
        @test isapprox(hw ./ lpir_inv.se[:, 1], fill(z68, H1); atol=1e-12)
        @test isapprox(lpir_inv.values[:, 1] .- lpir_inv.ci_lower[:, 1], hw; atol=1e-12)

        # LPImpulseResponse without _cross_cov sets cumulative CI bounds to NaN
        lpir_nc = LPImpulseResponse{Float64}(vals, vals .- 0.2, vals .+ 0.2,
                                             se_raw, H, ["y"], "s", :newey_west, 0.68, nothing)
        lpir_nc_inv = invert_transform(lpir_nc, tr_tc)
        @test all(isnan, lpir_nc_inv.ci_lower)
        @test all(isnan, lpir_nc_inv.ci_upper)

        # tcode == 7 under kind=:irf applies double cumsum and L2 * cc * L2'
        _, tr_tc7 = transform_tcode(ts; tcodes=[7])
        L1 = Matrix(LowerTriangular(ones(Float64, H1, H1)))
        L2 = L1 * L1
        lpir_7 = invert_transform(lpir, tr_tc7; kind=:irf)
        @test isapprox(lpir_7.values[:, 1], cumsum(cumsum(vals[:, 1])); atol=1e-12)
        @test isapprox(lpir_7._cross_cov[1], L2 * cc[1] * L2'; atol=1e-12)

        # VECMForecast.differences scales under :scale and matches diff(levels) under tcode=2
        ts2 = TimeSeriesData(hcat(Y[:, 1], 2.0 .* Y[:, 1]); varnames=["y1", "y2"])
        _, tr_sc2 = scale_data(ts2; method=:zscore)
        lv_f = [0.2 0.3; 0.5 0.1; 0.7 -0.2]
        df_f = [0.2 0.3; 0.3 -0.2; 0.2 -0.3]
        vf = VECMForecast{Float64}(lv_f, df_f, lv_f .- 0.1, lv_f .+ 0.1,
                                   3, :simulation, 0.9, ["y1", "y2"], nothing)
        vf_inv = invert_transform(vf, tr_sc2)
        @test isapprox(vf_inv.differences, df_f .* tr_sc2.scales[1]; atol=1e-12)

        # VARForecast with _draws recomputes CIs from transformed draws under cumulative tcode
        rng = Xoshiro(22210)
        draws_raw = randn(rng, 200, 4, 1)
        fc_m = dropdims(mean(draws_raw; dims=1); dims=1)
        vf_dr = VARForecast{Float64}(fc_m, fc_m .- 1.0, fc_m .+ 1.0, 4, :bootstrap, 0.9,
                                     ["y"], draws_raw, nothing)
        vf_dr_inv = invert_transform(vf_dr, tr_tc)
        for h in 1:4
            @test isapprox(vf_dr_inv.ci_lower[h, 1], quantile(vf_dr_inv._draws[:, h, 1], 0.05); atol=1e-12)
            @test isapprox(vf_dr_inv.ci_upper[h, 1], quantile(vf_dr_inv._draws[:, h, 1], 0.95); atol=1e-12)
        end
    end

    # =========================================================================
    # EMP-011: Unsorted PanelData in group_data, apply_tcode, inverse_tcode, apply_filter
    # =========================================================================
    @testset "EMP-011: Unsorted PanelData chronological ordering" begin
        gid = [1, 1, 1, 2, 2, 2]
        tid = [3, 2, 1, 1, 2, 3] # group 1 reversed
        x = [30.0, 20.0, 10.0, 100.0, 110.0, 130.0]
        pd_uns = PanelData{Float64}(reshape(x, :, 1), ["x"], Yearly, [1], gid, tid,
                                    nothing, ["A", "B"], 2, 1, 6, true, "", Dict{String,String}(),
                                    Symbol[], nothing)
        g1 = group_data(pd_uns, 1)
        @test g1.time_index == [1, 2, 3]
        @test g1.data[:, 1] == [10.0, 20.0, 30.0]

        pd_dt = apply_tcode(pd_uns, [2])
        @test all(isfinite, pd_dt.data)
        @test length(pd_dt.data) == 4
        # Original row order preserved for surviving rows: (g1,t=3), (g1,t=2), (g2,t=2), (g2,t=3)
        @test pd_dt.time_id == [3, 2, 2, 3]
        @test pd_dt.data[:, 1] == [10.0, 10.0, 10.0, 20.0]

        pd_inv = inverse_tcode(pd_dt, [2]; x_prev=Dict("A" => [10.0;;], "B" => [100.0;;]))
        @test pd_inv.time_id == [3, 2, 2, 3]
        @test isapprox(pd_inv.data[:, 1], [30.0, 20.0, 110.0, 130.0]; atol=1e-12)

        perm_s = sortperm(collect(zip(gid, tid)))
        pd_sorted = PanelData{Float64}(reshape(x[perm_s], :, 1), ["x"], Yearly, [1],
                                       gid[perm_s], tid[perm_s], nothing, ["A", "B"],
                                       2, 1, 6, true, "", Dict{String,String}(),
                                       Symbol[], nothing)
        pd_hp = apply_filter(pd_uns, :hp; component=:trend)
        pd_hp_s = apply_filter(pd_sorted, :hp; component=:trend)
        @test pd_hp.time_id == tid
        @test isapprox(pd_hp.data[:, 1], pd_hp_s.data[invperm(perm_s), 1]; atol=1e-12)
    end

    # =========================================================================
    # EMP-012: rename_vars! swap preservation & duplicate guard
    # =========================================================================
    @testset "EMP-012: rename_vars! swaps & duplicates" begin
        cs = CrossSectionData([1.0 2.0; 3.0 4.0]; varnames=["a", "b"],
                              vardesc=Dict("a" => "desc A", "b" => "desc B"))
        rename_vars!(cs, [:b, :a])
        @test varnames(cs) == ["b", "a"]
        @test cs.vardesc == Dict("b" => "desc A", "a" => "desc B")
        @test_throws ArgumentError rename_vars!(cs, [:x, :x])
        @test varnames(cs) == ["b", "a"]
        @test cs.vardesc == Dict("b" => "desc A", "a" => "desc B")
        @test_throws ArgumentError rename_vars!(cs, :b => :a)
        @test varnames(cs) == ["b", "a"]
    end

    # =========================================================================
    # EMP-013 & EMP-015: Scalar vars across panel_ops & negative cohort_id
    # =========================================================================
    @testset "EMP-013 & EMP-015: panel_ops scalar vars & negative cohorts" begin
        df = DataFrame(
            id = repeat(1:3; inner=5),
            t = repeat(-2:2, 3),
            y = Float64.(1:15),
            x = Float64.(15:-1:1),
            g = repeat([0, -2, 1]; inner=5),
        )
        pd = _MEM_DV222._suppress_warnings() do
            xtset(df, :id, :t; cohort=:g)
        end
        @test nvars(cross_section_at(pd, 1; vars=:y)) == 1
        @test nvars(collapse_panel(pd; by=:group, stats=[:mean], vars=:y)) == 1
        @test transform_within(pd; effect=:group, vars=:y).data[:, 2] == pd.data[:, 2]
        @test nvars(transform_between(pd; vars="y")) == 1
        @test transform_fod(pd; vars=:y).data[:, 2] == pd.data[pd.time_id .< 2, 2]
        @test nvars(add_mundlak_means(pd; vars=:y)) == 3

        # EMP-015: cohort_id == -2 is a treated cohort, only 0 is never-treated
        pd_et = add_event_time(pd)
        et = pd_et.data[:, end]
        @test all(isnan, et[pd.cohort_id .== 0])
        @test et[pd.cohort_id .== -2] == Float64.(pd.time_id[pd.cohort_id .== -2] .- (-2))
        @test et[pd.cohort_id .== 1] == Float64.(pd.time_id[pd.cohort_id .== 1] .- 1)

        pd_ev = make_event_indicators(pd; window=-1:2, ref=-1, bin_endpoints=true)
        ev_mat = pd_ev.data[:, (nvars(pd) + 1):end]
        @test all(iszero, ev_mat[pd.cohort_id .== 0, :])
        @test any(==(1.0), ev_mat[pd.cohort_id .== -2, :])
    end

    # =========================================================================
    # EMP-014: pool_mi fmi == 0.0 when B == 0
    # =========================================================================
    @testset "EMP-014: pool_mi fmi == 0 when B == 0" begin
        rng = Xoshiro(22214)
        X = hcat(ones(40), randn(rng, 40))
        y = X * [1.0, 2.0] .+ 0.5 .* randn(rng, 40)
        m = estimate_reg(y, X)
        p = pool_mi([m, m, m])
        @test all(==(0.0), p.riv)
        @test all(==(0.0), p.fmi)
        p5 = pool_mi([m, m, m, m, m])
        @test all(==(0.0), p5.riv)
        @test all(==(0.0), p5.fmi)
    end

    # =========================================================================
    # EMP-016: impute_data :em_mvn all-NaN rows & Family C fill_edges=false
    # =========================================================================
    @testset "EMP-016: :em_mvn all-NaN rows & Family C fill_edges" begin
        X = [1.0 10.0; 2.0 20.0; 3.0 30.0; NaN NaN; 4.0 40.0]
        imp_em = impute_data(CrossSectionData(X); method=:em_mvn)
        @test all(isfinite, imp_em.data)
        @test isapprox(imp_em.data[4, :], [2.5, 25.0]; atol=1e-6)

        ts_e = TimeSeriesData([NaN, 1.0, NaN, 3.0, NaN]; varname="y")
        imp_ne = impute_data(ts_e; method=:mean, fill_edges=false)
        @test isnan(imp_ne.data[1, 1])
        @test isnan(imp_ne.data[5, 1])
        @test imp_ne.data[3, 1] == 2.0
        imp_fe = impute_data(ts_e; method=:mean, fill_edges=true)
        @test isapprox(imp_fe.data[:, 1], [2.0, 1.0, 2.0, 3.0, 2.0]; atol=1e-12)
    end

    # =========================================================================
    # EMP-018: test_mcar constant-column df & Little (1988) unbiased scaling
    # =========================================================================
    @testset "EMP-018: test_mcar constant column & unbiased scaling" begin
        rng = Xoshiro(22218)
        n = 60
        x1 = randn(rng, n)
        x2 = fill(5.0, n)
        x1[1:10] .= NaN
        x2[41:50] .= NaN
        res = test_mcar(CrossSectionData(hcat(x1, x2); varnames=["x1", "x2"]))
        @test res.df == 1
        @test isfinite(res.statistic)

        # Non-dyadic IEEE-754 constant column (fill(0.1, n)) must also be excluded
        x2_nd = fill(0.1, n)
        x2_nd[41:50] .= NaN
        res_nd = test_mcar(CrossSectionData(hcat(x1, x2_nd); varnames=["x1", "x2"]))
        @test res_nd.df == 1
        @test isfinite(res_nd.statistic)
        @test isapprox(res_nd.statistic, res.statistic; atol=1e-12)

        # Verify Little (1988) unbiased (n-1)/n scaling explicitly
        X = randn(rng, 80, 2)
        X[1:15, 1] .= NaN
        X[61:70, 2] .= NaN
        r2 = test_mcar(CrossSectionData(X); tol=1e-11)
        d2_mle = 0.0
        for (oc, rows) in (([2], 1:15), ([1], 61:70), ([1, 2], vcat(16:60, 71:80)))
            yb = vec(mean(X[rows, oc]; dims=1))
            dv = yb .- r2.mu_hat[oc]
            d2_mle += length(rows) * dot(dv, r2.sigma_hat[oc, oc] \ dv)
        end
        @test isapprox(r2.statistic, (79 / 80) * d2_mle; atol=1e-9)
    end
end
