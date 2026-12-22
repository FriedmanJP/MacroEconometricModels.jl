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
using Tables
using Test

@testset "Cross-Section Preprocessing, Ergonomics & Tables Integration" begin
    # =========================================================================
    # 1. CrossSectionData labels, weights & Tables.jl non-breaking contract
    # =========================================================================
    @testset "1. obs_labels, with_obs_labels, with_weights & Tables.jl" begin
        rng = Xoshiro(22101)
        mat = randn(rng, 5, 2)
        cs = CrossSectionData(mat; varnames=["y", "x"], obs_id=collect(10:14),
                              desc="sample", vardesc=Dict("y" => "outcome"))
        @test isempty(obs_labels(cs))
        @test cs.weights === nothing
        @test Tables.schema(cs) == Tables.Schema((:y, :x), (Float64, Float64))
        @test names(DataFrame(cs)) == ["y", "x"]

        lbls = ["USA", "JPN", "DEU", "GBR", "FRA"]
        wts = [2.0, 1.5, 1.0, 0.5, 3.0]
        cs_lw = with_weights(with_obs_labels(cs, lbls), wts)
        @test obs_labels(cs_lw) == lbls
        @test cs_lw.weights == wts
        @test cs_lw.data !== cs.data
        @test cs_lw.obs_id == collect(10:14)
        @test cs_lw.desc == "sample"
        @test cs_lw.vardesc == Dict("y" => "outcome")
        @test isempty(obs_labels(cs))
        @test cs.weights === nothing

        # Tables.jl exposes metadata only when present, and handles name collisions
        @test Tables.schema(cs_lw) == Tables.Schema((:obs_label, :weight, :y, :x),
                                                    (String, Float64, Float64, Float64))
        df_lw = DataFrame(cs_lw)
        @test names(df_lw) == ["obs_label", "weight", "y", "x"]
        cs_rt = CrossSectionData(df_lw; id_col=:obs_label, weight_col=:weight)
        @test obs_labels(cs_rt) == lbls
        @test cs_rt.weights == wts
        @test cs_rt.data == mat

        cs_l = with_obs_labels(cs, lbls)
        @test Tables.schema(cs_l) == Tables.Schema((:obs_label, :y, :x), (String, Float64, Float64))
        cs_w = with_weights(cs, wts)
        @test Tables.schema(cs_w) == Tables.Schema((:weight, :y, :x), (Float64, Float64, Float64))

        cs_col = CrossSectionData(mat; varnames=["obs_label", "weight"],
                                  obs_labels=lbls, weights=wts)
        @test Tables.schema(cs_col) == Tables.Schema((:_obs_label, :_weight, :obs_label, :weight),
                                                     (String, Float64, Float64, Float64))
        @test Tables.columns(cs_col)._obs_label == lbls
        @test Tables.columns(cs_col)._weight == wts

        # Clear labels and weights
        cs_cleared = with_weights(with_obs_labels(cs_lw, String[]), nothing)
        @test isempty(obs_labels(cs_cleared))
        @test cs_cleared.weights === nothing

        # Validation guards
        @test_throws ArgumentError with_obs_labels(cs, ["USA", "JPN"])
        @test_throws ArgumentError with_weights(cs, [1.0, 2.0])
        @test_throws ArgumentError with_weights(cs, [true, true, false, true, true])
        @test_throws DataValidationError with_weights(cs, [-1.0, 1.0, 1.0, 1.0, 1.0])
        @test_throws DataValidationError with_weights(cs, zeros(5))
        @test_throws DataValidationError with_weights(cs, [NaN, 1.0, 1.0, 1.0, 1.0])

        # Float32 precision preservation
        cs32 = CrossSectionData(Float32.(mat); varnames=["y", "x"])
        cs32_w = with_weights(cs32, Float32.(wts))
        @test cs32_w isa CrossSectionData{Float32}
        @test eltype(cs32_w.weights) === Float32
    end

    # =========================================================================
    # 2. Pair calendar interval windowing & zero-copy Base.view
    # =========================================================================
    @testset "2. Pair window getindex & Base.view" begin
        rng = Xoshiro(22102)
        mat_q = randn(rng, 12, 2)
        q_strs = ["2018Q1", "2018Q2", "2018Q3", "2018Q4",
                  "2019Q1", "2019Q2", "2019Q3", "2019Q4",
                  "2020Q1", "2020Q2", "2020Q3", "2020Q4"]
        q_dates = collect(Date(2018, 1, 1):Month(3):Date(2020, 10, 1))
        ts_str = TimeSeriesData(mat_q; varnames=["GDP", "CPI"], frequency=Quarterly,
                                dates=q_strs, time_index=collect(101:112))
        ts_dt = TimeSeriesData(mat_q; varnames=["GDP", "CPI"], frequency=Quarterly,
                               dates=q_dates)

        # String calendar interval on string & typed Date containers
        w1 = ts_str["2018Q3" => "2019Q2", :]
        @test w1 isa TimeSeriesData{Float64}
        @test nobs(w1) == 4
        @test dates(w1) == q_strs[3:6]
        @test w1.data == mat_q[3:6, :]
        @test ts_str["2018Q3" => "2019Q2"].data == mat_q[3:6, :]
        @test ts_str["2018Q3" => "2019Q2", :GDP] == mat_q[3:6, 1]

        w2 = ts_dt["2019Q1" => "2019Q4", ["CPI"]]
        @test dates(w2) == q_dates[5:8]
        @test w2.data == mat_q[5:8, 2:2]

        # Date endpoints across string quarterly dates (incl. period-start end & hyphenated Q/H)
        w3 = ts_str[Date(2019, 1, 1) => Date(2019, 12, 31), :]
        @test dates(w3) == q_strs[5:8]
        @test dates(ts_str[Date(2019, 1, 1) => Date(2019, 10, 1), :]) == q_strs[5:8]
        @test dates(ts_str["2019-Q1" => "2019-Q4", :]) == q_strs[5:8]
        w4 = ts_str[105 => 108, :]
        @test w4.time_index == [105, 106, 107, 108]
        @test w4.data == mat_q[5:8, :]

        # Monthly series queried by quarterly interval, period-start Dates, hyphenated H & DateTime
        m_strs = ["2020-" * lpad(m, 2, '0') for m in 1:12]
        ts_m = TimeSeriesData(randn(rng, 12, 1); varnames=["ip"], frequency=Monthly, dates=m_strs)
        @test dates(ts_m["2020Q2" => "2020Q2", :]) == ["2020-04", "2020-05", "2020-06"]
        @test dates(ts_m[Date(2020, 1, 1) => Date(2020, 3, 1), :]) == ["2020-01", "2020-02", "2020-03"]
        @test dates(ts_m["2020-H1" => "2020-H1", :]) == m_strs[1:6]

        dts_t = [DateTime(2020, 1, 1, h, 0) for h in 0:5]
        ts_h = TimeSeriesData(collect(1.0:6.0); varname="r", dates=dts_t)
        @test ts_h[DateTime(2020, 1, 1, 2, 0) => DateTime(2020, 1, 1, 4, 0), :r] == [3.0, 4.0, 5.0]

        # Opaque non-calendar string labels fallback
        ts_op = TimeSeriesData(randn(rng, 4, 1); varnames=["z"], dates=["t1", "t2", "t3", "t4"])
        @test dates(ts_op["t2" => "t3", :]) == ["t2", "t3"]

        # Undated error & invalid/inverted/empty windows
        ts_nd = TimeSeriesData(randn(rng, 5, 2); varnames=["a", "b"])
        @test_throws ArgumentError ts_nd["2020Q1" => "2020Q4", :]
        @test_throws ArgumentError ts_str["2019Q4" => "2018Q1", :]
        @test_throws ArgumentError ts_str["2025Q1" => "2025Q4", :]
        @test_throws ArgumentError ts_str[true => 105, :]

        # PanelData group + calendar window (unbalanced with cohorts)
        df_p = DataFrame(
            iso=vcat(fill("USA", 4), fill("JPN", 4), fill("DEU", 3)),
            yr=vcat(2017:2020, 2017:2020, 2018:2020),
            cohort=vcat(fill(2019, 4), fill(0, 4), fill(2020, 3)),
            y=randn(rng, 11),
            x=randn(rng, 11),
        )
        pd = xtset(df_p, :iso, :yr; frequency=Yearly, cohort=:cohort)
        sub_p = pd[["USA", "DEU"], 2018 => 2019, :]
        @test sub_p isa PanelData{Float64}
        @test isbalanced(sub_p)
        @test groups(sub_p) == ["DEU", "USA"]
        @test sub_p.time_id == [2018, 2019, 2018, 2019]
        @test sub_p.cohort_id == [2020, 2020, 2019, 2019]
        @test length(pd["JPN", "2018" => "2020", :y]) == 3
        @test length(pd["JPN", Date(2018, 1, 1) => Date(2020, 1, 1), :y]) == 3
        @test nobs(pd["2019" => "2020", :]) == 6
        @test_throws ArgumentError pd["NOPE", 2018 => 2019, :]
        @test_throws ArgumentError pd["DEU", 2017 => 2017, :]

        # Real bundled FRED-QD calendar windowing
        fq = load_example(:fred_qd)
        fq_sub = fq["2000Q1" => "2001Q4", ["GDPC1"]]
        @test nobs(fq_sub) == 8
        @test Dates.year(dates(fq_sub)[1]) == 2000 && Dates.quarterofyear(dates(fq_sub)[1]) == 1
        @test Dates.year(dates(fq_sub)[end]) == 2001 && Dates.quarterofyear(dates(fq_sub)[end]) == 4

        # Zero-copy Base.view
        v_ts = view(ts_str, "2018Q2" => "2018Q4", :GDP)
        @test v_ts isa SubArray
        orig_val = ts_str.data[2, 1]
        v_ts[1] = 42.5
        @test ts_str.data[2, 1] === 42.5
        ts_str.data[2, 1] = orig_val

        v_pd = view(pd, "USA", 2018 => 2019, [:y, :x])
        @test v_pd isa SubArray
        @test size(v_pd) == (2, 2)

        cs_v = CrossSectionData(randn(rng, 4, 2); varnames=["a", "b"])
        va = view(cs_v, 2:3, :b)
        @test va isa SubArray
        va[2] = -99.0
        @test cs_v.data[3, 2] === -99.0
    end

    # =========================================================================
    # 3. drop_missing, subset_data & immutable column operators
    # =========================================================================
    @testset "3. drop_missing, subset_data, with_vars, keep_vars, drop_vars, rename_vars" begin
        cs = CrossSectionData(
            [1.0 10.0; NaN 20.0; 3.0 Inf; 4.0 40.0; 5.0 50.0];
            varnames=["a", "b"], obs_id=[10, 20, 30, 40, 50],
            obs_labels=["u1", "u2", "u3", "u4", "u5"],
            weights=[1.0, 2.0, 3.0, 4.0, 5.0],
            desc="cs", vardesc=Dict("a" => "var a", "b" => "var b"),
        )
        cs_dm = drop_missing(cs)
        @test cs_dm.data == [1.0 10.0; 4.0 40.0; 5.0 50.0]
        @test obs_labels(cs_dm) == ["u1", "u4", "u5"]
        @test cs_dm.weights == [1.0, 4.0, 5.0]
        @test cs_dm.obs_id == [10, 40, 50]
        @test cs_dm.data !== cs.data

        cs_dma = drop_missing(cs; vars=:a)
        @test nobs(cs_dma) == 4
        @test_throws DataValidationError drop_missing(
            CrossSectionData([NaN 1.0; Inf 2.0]; varnames=["a", "b"]))

        # Panel drop_missing recomputes balanced flag & preserves metadata
        df_pm = DataFrame(
            g=repeat(["A", "B"]; inner=3),
            t=repeat([2000, 2001, 2002], 2),
            c=repeat([2001, 0]; inner=3),
            x=[1.0, NaN, 3.0, 4.0, 5.0, 6.0],
        )
        pd_m = xtset(df_pm, :g, :t; cohort=:c)
        @test isbalanced(pd_m)
        pd_dm = drop_missing(pd_m)
        @test !isbalanced(pd_dm)
        @test nobs(pd_dm) == 5
        @test pd_dm.cohort_id == [2001, 2001, 0, 0, 0]

        # subset_data across Bool mask, indices, Pair window, predicate
        s_bool = subset_data(cs_dm, [true, false, true]; vars=[:b])
        @test varnames(s_bool) == ["b"]
        @test obs_labels(s_bool) == ["u1", "u5"]
        @test s_bool.weights == [1.0, 5.0]

        s_pred = subset_data(cs_dm, r -> r.a >= 4.0 && r.weight >= 4.5)
        @test obs_labels(s_pred) == ["u5"]
        @test s_pred.data == [5.0 50.0]
        @test_throws ArgumentError subset_data(cs_dm, r -> r.a)
        @test_throws ArgumentError subset_data(cs_dm, r -> false)
        @test_throws ArgumentError subset_data(cs_dm, 1 => 2)

        # Panel predicate sees group, time, cohort
        sp = subset_data(pd_m, r -> r.group == "B" && r.time >= 2001 && r.cohort == 0)
        @test groups(sp) == ["B"]
        @test sp.time_id == [2001, 2002]

        # with_vars (add, replace, NamedTuple, callable, missing->NaN, Bool->0/1)
        cs_wv = with_vars(cs_dm, :a => [2.0, 4.0, 6.0], :sum_ab => r -> r.a + r.b,
                          (; flag=[true, false, true], mcol=[1.0, missing, 3.0]);
                          vardesc=Dict("sum_ab" => "a plus b"))
        @test cs_dm.data == [1.0 10.0; 4.0 40.0; 5.0 50.0]
        @test cs_wv[:, :a] == [2.0, 4.0, 6.0]
        @test cs_wv[:, :sum_ab] == [12.0, 44.0, 56.0]
        @test cs_wv[:, :flag] == [1.0, 0.0, 1.0]
        @test isnan(cs_wv.data[2, 5])
        @test vardesc(cs_wv, "sum_ab") == "a plus b"
        @test obs_labels(cs_wv) == ["u1", "u4", "u5"]
        @test cs_wv.weights == [1.0, 4.0, 5.0]
        @test_throws ArgumentError with_vars(cs_dm, :bad => [1.0, 2.0])

        # keep_vars, drop_vars, rename_vars (including simultaneous swap!)
        cs_k = keep_vars(cs_wv, [:flag, :a])
        @test varnames(cs_k) == ["flag", "a"]
        @test_throws ArgumentError keep_vars(cs_wv, [:a, :a])

        cs_d = drop_vars(cs_wv, [:flag, :mcol, :sum_ab])
        @test varnames(cs_d) == ["a", "b"]
        @test_throws ArgumentError drop_vars(cs_d, [:a, :b])

        cs_sw = rename_vars(cs_dm, :a => :b, :b => :a)
        @test varnames(cs_dm) == ["a", "b"]
        @test varnames(cs_sw) == ["b", "a"]
        @test cs_sw[:, :b] == cs_dm[:, :a]
        @test cs_sw[:, :a] == cs_dm[:, :b]
        @test vardesc(cs_sw, "b") == "var a"
        @test vardesc(cs_sw, "a") == "var b"
        @test_throws ArgumentError rename_vars(cs_dm, :a => :b)
        @test_throws ArgumentError rename_vars(cs_dm, ["x", "x"])

        cs_rn = rename_vars(cs_dm, ["alpha", "beta"])
        @test varnames(cs_rn) == ["alpha", "beta"]
        @test vardesc(cs_rn, "alpha") == "var a"
    end

    # =========================================================================
    # 4. encode_dummies (rank, ref, missing propagation, DataFrame/Panel/CS)
    # =========================================================================
    @testset "4. encode_dummies" begin
        df = DataFrame(
            id=["c1", "c2", "c3", "c4", "c5", "c6"],
            wt=[1.0, 2.0, 1.5, 0.5, 2.0, 1.0],
            y=[10.0, 12.0, 15.0, 11.0, 18.0, 20.0],
            reg=["South", "North", missing, "West", "North", "South"],
        )
        cs_d = encode_dummies(df, :reg; drop_first=true, id_col=:id, weight_col=:wt)
        @test cs_d isa CrossSectionData{Float64}
        @test obs_labels(cs_d) == df.id
        @test cs_d.weights == df.wt
        # Sorted levels: North (ref), South, West
        @test varnames(cs_d) == ["y", "reg_South", "reg_West"]
        # Row 3 had missing reg -> NaN propagated to EVERY dummy column (never 0.0!)
        @test all(isnan, cs_d.data[3, 2:3])
        @test cs_d.data[[1, 2, 4, 5, 6], 2:3] == [1.0 0.0; 0.0 0.0; 0.0 1.0; 0.0 0.0; 1.0 0.0]

        # Full column rank with intercept on complete rows (no dummy-variable trap)
        complete = drop_missing(cs_d)
        X_dum = hcat(ones(nobs(complete)), complete.data[:, 2:3])
        @test rank(X_dum) == 3

        # Explicit ref level & drop_first=false & prefix=false
        cs_ref = encode_dummies(df, :reg; ref="South", id_col=:id, weight_col=:wt)
        @test varnames(cs_ref) == ["y", "reg_North", "reg_West"]
        @test_throws ArgumentError encode_dummies(df, :reg; ref="Unknown")
        @test_throws ArgumentError encode_dummies(df, :reg; keep_original=true)

        cs_all = encode_dummies(df, :reg; drop_first=false, prefix=false, weight_col=:wt)
        @test varnames(cs_all) == ["y", "North", "South", "West"]
        for r in [1, 2, 4, 5, 6]
            @test sum(cs_all.data[r, 2:4]) == 1.0
        end

        # Numeric CrossSectionData with NaN and integer-formatted labels + OLS integration
        rng = Xoshiro(22104)
        cat_num = vcat(fill(1.0, 20), fill(2.0, 20), fill(3.0, 20))
        y_sim = 2.0 .+ 3.0 .* (cat_num .== 2.0) .- 1.5 .* (cat_num .== 3.0) .+ 0.01 .* randn(rng, 60)
        cs_num = CrossSectionData(hcat(y_sim, cat_num); varnames=["y", "grp"],
                                  obs_labels=["i$i" for i in 1:60], weights=ones(60))
        cs_num.data[5, 2] = NaN
        cs_enc = encode_dummies(cs_num, :grp; drop_first=true)
        @test varnames(cs_enc) == ["y", "grp_2", "grp_3"]
        @test all(isnan, cs_enc.data[5, 2:3])
        cs_reg = drop_missing(cs_enc)
        reg = estimate_reg(cs_reg, :y, ["grp_2", "grp_3"])
        @test isapprox(coef(reg), [2.0, 3.0, -1.5]; atol=0.05)

        # PanelData preservation
        df_p = DataFrame(g=repeat(["A", "B"], inner=3), t=repeat(1:3, 2),
                         s=[1.0, 2.0, 3.0, 2.0, NaN, 1.0], y=randn(rng, 6))
        pd_e = encode_dummies(xtset(df_p, :g, :t), :s; drop_first=true, keep_original=true)
        @test pd_e isa PanelData{Float64}
        @test varnames(pd_e) == ["s", "y", "s_2", "s_3"]
        @test all(isnan, pd_e.data[5, 3:4])
    end

    # =========================================================================
    # 5. add_interactions & add_polynomials
    # =========================================================================
    @testset "5. add_interactions & add_polynomials" begin
        cs = CrossSectionData(
            [1.0 10.0 2.0; 2.0 20.0 3.0; 3.0 30.0 4.0; 4.0 NaN 5.0];
            varnames=["x1", "x2", "x3"],
            weights=[4.0, 1.0, 1.0, 2.0],
        )
        # Uncentered 2-way and 3-way
        ci = add_interactions(cs, [:x1 => :x2, (:x1, :x2, :x3)]; center=false)
        @test varnames(ci) == ["x1", "x2", "x3", "x1:x2", "x1:x2:x3"]
        @test ci[:, "x1:x2"][1:3] ≈ [10.0, 40.0, 90.0]
        @test isnan(ci[:, "x1:x2"][4])
        @test ci[:, "x1:x2:x3"][1:3] ≈ [20.0, 120.0, 360.0]
        @test haskey(vardesc(ci), "x1:x2")

        # Weighted vs unweighted centering oracle
        mu1_w = sum([4.0, 1.0, 1.0, 2.0] .* [1.0, 2.0, 3.0, 4.0]) / 8.0
        mu2_w = sum([4.0, 1.0, 1.0] .* [10.0, 20.0, 30.0]) / 6.0
        ci_cw = add_interactions(cs, :x1 => :x2; center=true, weighted=true)
        @test ci_cw[:, "x1:x2"][1:3] ≈ ([1.0, 2.0, 3.0] .- mu1_w) .* ([10.0, 20.0, 30.0] .- mu2_w)
        @test isnan(ci_cw[:, "x1:x2"][4])

        mu1_u = mean([1.0, 2.0, 3.0, 4.0])
        mu2_u = mean([10.0, 20.0, 30.0])
        ci_cu = add_interactions(cs, :x1 => :x2; center=true, weighted=false)
        @test ci_cu[:, "x1:x2"][1:3] ≈ ([1.0, 2.0, 3.0] .- mu1_u) .* ([10.0, 20.0, 30.0] .- mu2_u)
        @test_throws ArgumentError add_interactions(ci, :x1 => :x2)

        # Raw polynomials on CrossSectionData with NaN propagation
        cp = add_polynomials(cs, :x1; degree=3, orthogonal=false)
        @test varnames(cp) == ["x1", "x2", "x3", "x1^2", "x1^3"]
        @test cp[:, "x1^2"] == [1.0, 4.0, 9.0, 16.0]
        @test cp[:, "x1^3"] == [1.0, 8.0, 27.0, 64.0]
        @test_throws ArgumentError add_polynomials(cs, :x1; degree=1)

        # Orthogonal polynomials: unit-norm, orthogonal to 1, x, and each other
        years = collect(1950.0:2020.0)
        y_poly = 1.0 .+ 0.5 .* (years .- 1985.0) .- 0.02 .* (years .- 1985.0).^2 .+
                 0.001 .* (years .- 1985.0).^3
        ts_y = TimeSeriesData(hcat(y_poly, years); varnames=["y", "yr"], frequency=Yearly)
        ts_y.data[10, 2] = NaN
        ts_o = add_polynomials(ts_y, :yr; degree=4, orthogonal=true)
        @test varnames(ts_o) == ["y", "yr", "yr^2", "yr^3", "yr^4"]
        @test all(isnan, ts_o.data[10, 3:5])
        frows = setdiff(1:length(years), [10])
        Xp = ts_o.data[frows, 3:5]
        @test isapprox(Xp' * Xp, Matrix{Float64}(I, 3, 3); atol=1e-12)
        @test maximum(abs.(ones(length(frows))' * Xp)) < 1e-12
        @test maximum(abs.(ts_o.data[frows, 2]' * Xp)) / norm(ts_o.data[frows, 2]) < 1e-14

        # Identical OLS fit, far better conditioning than raw large-year monomials
        ts_raw = add_polynomials(ts_y, :yr; degree=4, orthogonal=false)
        X_raw = hcat(ones(length(frows)), ts_raw.data[frows, [2, 3, 4, 5]])
        X_ort = hcat(ones(length(frows)), ts_o.data[frows, [2, 3, 4, 5]])
        @test isapprox(X_ort * (X_ort \ ts_y.data[frows, 1]), ts_y.data[frows, 1]; atol=1e-10)
        @test cond(X_ort) < cond(X_raw) / 1e8

        # Degenerate binary orthogonal polynomial throws DataValidationError
        cs_bin = CrossSectionData(hcat([0.0, 1.0, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0]);
                                  varnames=["b", "z"])
        @test_throws DataValidationError add_polynomials(cs_bin, :b; degree=2, orthogonal=true)
    end

    # =========================================================================
    # 6. bin_quantiles (weights, ties, NaN, midpoints & PanelData by=:time)
    # =========================================================================
    @testset "6. bin_quantiles" begin
        cs_q = CrossSectionData(reshape(collect(1.0:10.0), :, 1); varnames=["x"])
        b_idx = bin_quantiles(cs_q, :x, 5; labels=:index)
        @test varnames(b_idx) == ["x", "x_q5"]
        @test b_idx[:, "x_q5"] == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0]

        b_mid = bin_quantiles(cs_q, :x, 5; labels=:midpoint, name="x_mid")
        @test b_mid[:, "x_mid"] == [1.5, 1.5, 3.5, 3.5, 5.5, 5.5, 7.5, 7.5, 9.5, 9.5]

        # Survey weights + NaN + ties
        cs_w = CrossSectionData(reshape([10.0, 20.0, 30.0, NaN], :, 1);
                                varnames=["inc"], weights=[5.0, 1.0, 4.0, 100.0])
        bw = bin_quantiles(cs_w, :inc, 2; labels=:index)
        @test bw[:, "inc_q2"][1:3] == [1.0, 2.0, 2.0]
        @test isnan(bw[:, "inc_q2"][4])
        bw_m = bin_quantiles(cs_w, :inc, 2; labels=:midpoint)
        @test bw_m[:, "inc_q2"][1] ≈ 10.0
        @test bw_m[:, "inc_q2"][2] ≈ (1.0 * 20.0 + 4.0 * 30.0) / 5.0

        # Ties remain in a single bin
        cs_tie = CrossSectionData(reshape([0.0, 0.0, 0.0, 0.0, 1.0, 2.0], :, 1); varnames=["z"])
        bt = bin_quantiles(cs_tie, :z, 3; labels=:index)
        @test all(==(bt[1, "z_q3"]), bt[1:4, "z_q3"])
        @test bt[1, "z_q3"] == 1.0

        # PanelData within-period cross-sectional binning (by=:time)
        df_pq = DataFrame(
            id=repeat(1:4, inner=2),
            t=repeat([2000, 2001], 4),
            x=[10.0, 400.0, 20.0, 300.0, 30.0, 200.0, 40.0, 100.0],
        )
        pd_q = xtset(df_pq, :id, :t)
        pd_bt = bin_quantiles(pd_q, :x, 2; by=:time)
        @test pd_bt[:, "x_q2"] == [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0]

        # Real bundled dataset :mroz round-trip
        mroz = load_example(:mroz)
        mroz_b = bin_quantiles(mroz, :wage, 4; labels=:midpoint)
        @test count(isnan, mroz_b[:, "wage_q4"]) == count(isnan, mroz[:, :wage])

        # Error contracts
        @test_throws ArgumentError bin_quantiles(cs_q, :x, 1)
        @test_throws ArgumentError bin_quantiles(cs_q, :x, 3; labels=:bogus)
        @test_throws ArgumentError bin_quantiles(cs_q, :x, 3; by=:time)
        @test_throws ArgumentError bin_quantiles(b_idx, :x, 5)
        @test_throws ArgumentError bin_quantiles(cs_q, :x, 2; weights=trues(10))
    end
end
