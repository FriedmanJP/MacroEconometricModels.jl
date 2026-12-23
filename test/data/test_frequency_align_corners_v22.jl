# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# 6-pillar corner and branch verification for `src/data/frequency.jl`:
# calendar date parsing, step inference, label extrapolation, panel/undated
# aggregation, disaggregation edge solvers, mixed/undated alignment, vcat,
# and ragged-edge helper contracts.

using Test, Random, LinearAlgebra, Statistics, Dates, DataFrames, Tables, SparseArrays
using MacroEconometricModels
const M = MacroEconometricModels

@testset "Frequency Conversion & Alignment Corners (v2.2)" begin
    @testset "1. Calendar Parsing, Ordinals, Bounds & Bucket Completeness" begin
        # Exact type-dispatched period parsing (Date, DateTime, Bool, Integer, Real)
        @test M._parse_period_date(Date(2020, 3, 15)) == Date(2020, 3, 15)
        @test M._parse_period_date(DateTime(2020, 3, 15, 14, 30)) == Date(2020, 3, 15)
        @test M._parse_period_date(true, Yearly) === nothing
        @test M._parse_period_date(false, Other) === nothing
        @test M._parse_period_date(2020, Other) == Date(2020, 1, 1)
        @test M._parse_period_date(5, Yearly) == Date(5, 1, 1)
        @test M._parse_period_date(5, Other) === nothing
        @test M._parse_period_date(NaN, Quarterly) === nothing
        @test M._parse_period_date(Inf, Monthly) === nothing
        @test M._parse_period_date(500.5, Quarterly) === nothing
        @test M._parse_period_date(2020.25, Quarterly) == Date(2020, 4, 1)
        @test M._parse_period_date(2020.5, SemiAnnual) == Date(2020, 7, 1)
        @test M._parse_period_date(2020.25, Monthly) == Date(2020, 4, 1)
        @test M._parse_period_date(2020.0, Yearly) == Date(2020, 1, 1)
        @test M._parse_period_date(2020.5, Other) == Date(2020, 7, 1)

        # String formats: Q, H, M, Y, ISO, slash MM/DD/YYYY & malformed rejections
        @test M._parse_period_date("") === nothing
        @test M._parse_period_date("   ") === nothing
        @test M._parse_period_date("2020Q3", Quarterly) == Date(2020, 7, 1)
        @test M._parse_period_date("2020-q4", Quarterly) == Date(2020, 10, 1)
        @test M._parse_period_date("2020H1", SemiAnnual) == Date(2020, 1, 1)
        @test M._parse_period_date("2020-h2", SemiAnnual) == Date(2020, 7, 1)
        @test M._parse_period_date("2020-03", Monthly) == Date(2020, 3, 1)
        @test M._parse_period_date("2020M05", Monthly) == Date(2020, 5, 1)
        @test M._parse_period_date("2020m12", Monthly) == Date(2020, 12, 1)
        @test M._parse_period_date("2020-13", Monthly) === nothing
        @test M._parse_period_date("2020", Yearly) == Date(2020, 1, 1)
        @test M._parse_period_date("2020-03-15", Daily) == Date(2020, 3, 15)
        @test M._parse_period_date("03/15/2020", Daily) == Date(2020, 3, 15)
        @test M._parse_period_date("02/30/2020", Daily) === nothing
        @test M._parse_period_date("13/01/2020", Daily) === nothing
        @test M._parse_period_date("aa/bb/cccc", Daily) === nothing
        @test M._parse_period_date("not-a-date", Monthly) === nothing

        # Ordinal round-trips, period bounds, and anchoring across Other/SemiAnnual/Weekly/Daily
        dt0 = Date(2020, 8, 15)
        @test M._ordinal_to_date(M._bucket_ordinal(dt0, Other), Other) == dt0
        @test M._ordinal_to_date(M._bucket_ordinal(dt0, Daily), Daily) == dt0
        @test M._ordinal_to_date(M._bucket_ordinal(Date(2020, 7, 1), SemiAnnual), SemiAnnual) == Date(2020, 7, 1)
        @test M._period_bounds(dt0, Yearly) == (Date(2020, 1, 1), Date(2020, 12, 31))
        @test M._period_bounds(Date(2020, 2, 10), SemiAnnual) == (Date(2020, 1, 1), Date(2020, 6, 30))
        @test M._period_bounds(dt0, SemiAnnual) == (Date(2020, 7, 1), Date(2020, 12, 31))
        @test M._period_bounds(Date(2024, 1, 3), Weekly) == (Date(2024, 1, 1), Date(2024, 1, 7))
        @test M._period_bounds(dt0, Daily) == (dt0, dt0)
        @test M._anchor_date_to_target(dt0, Monthly, Quarterly, :end) == dt0
        @test M._anchor_date_to_target(Date(2020, 7, 1), Quarterly, Monthly, :end) == Date(2020, 9, 30)
        @test M._anchor_date_to_target(Date(2020, 7, 1), Quarterly, Monthly, :start) == Date(2020, 7, 1)

        # Bucket completeness for Daily weekday-only, Daily 7-day, Weekly & Other
        bd_2020 = [d for d in Date(2020, 1, 1):Day(1):Date(2020, 12, 31) if dayofweek(d) <= 5]
        bd_h1 = filter(<=(Date(2020, 6, 30)), bd_2020)
        @test M._is_bucket_complete(Date[], Daily, Weekly, false) == false
        @test M._is_bucket_complete(collect(Date(2020, 1, 6):Day(1):Date(2020, 1, 10)), Daily, Weekly, false) == true
        @test M._is_bucket_complete(collect(Date(2020, 1, 6):Day(1):Date(2020, 1, 8)), Daily, Weekly, false) == false
        @test M._is_bucket_complete(bd_h1, Daily, SemiAnnual, false) == true
        @test M._is_bucket_complete(bd_h1[1:(end - 20)], Daily, SemiAnnual, false) == false
        @test M._is_bucket_complete(bd_2020, Daily, Yearly, false) == true
        @test M._is_bucket_complete(collect(Date(2020, 1, 1):Day(1):Date(2020, 6, 30)), Daily, SemiAnnual, true) == true
        w_h1 = [Date(2020, 1, 6) + Week(k) for k in 0:25]
        @test M._is_bucket_complete(w_h1[1:13], Weekly, Quarterly, false) == true
        @test M._is_bucket_complete(w_h1[1:10], Weekly, Quarterly, false) == false
        @test M._is_bucket_complete(w_h1, Weekly, SemiAnnual, false) == true
        @test M._is_bucket_complete(w_h1[1:20], Weekly, SemiAnnual, false) == false
        @test M._is_bucket_complete(bd_h1[1:3], Other, Quarterly, false) == false
    end

    @testset "2. Date-Step Inference & Label Extrapolation Oracles" begin
        @test M._infer_date_step([Date(2020, 1, 1)]) == Month(1)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 1, 1)]) == Month(1)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2021, 1, 1)]) == Year(1)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 7, 1), Date(2021, 1, 1)]) == Month(6)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 7, 1)]) == Month(3)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 2, 1), Date(2020, 3, 1)]) == Month(1)
        @test M._infer_date_step([Date(2020, 1, 6), Date(2020, 1, 13), Date(2020, 1, 20)]) == Week(1)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 1, 2), Date(2020, 1, 3)]) == Day(1)
        @test M._infer_date_step([Date(2020, 1, 1), Date(2020, 1, 15), Date(2020, 1, 29)]) == Day(14)

        # Direct extrapolation across Date, DateTime & String patterns
        biw = [Date(2020, 1, 1), Date(2020, 1, 15), Date(2020, 1, 29)]
        @test M._extrapolate_date_labels(biw, 2, Other) == [Date(2020, 2, 12), Date(2020, 2, 26)]
        @test M._extrapolate_date_labels([Date(2020, 1, 1)], 2, Yearly) == [Date(2021, 1, 1), Date(2022, 1, 1)]
        @test M._extrapolate_date_labels([Date(2020, 1, 1)], 2, SemiAnnual) == [Date(2020, 7, 1), Date(2021, 1, 1)]
        @test M._extrapolate_date_labels([Date(2020, 1, 1)], 2, Weekly) == [Date(2020, 1, 8), Date(2020, 1, 15)]
        @test M._extrapolate_date_labels([Date(2020, 1, 1)], 2, Daily) == [Date(2020, 1, 2), Date(2020, 1, 3)]
        dts_other = [DateTime(2020, 1, 1, 12, 0), DateTime(2020, 2, 1, 12, 0), DateTime(2020, 3, 1, 12, 0)]
        @test M._extrapolate_date_labels(dts_other, 2, Other) == [DateTime(2020, 4, 1, 12, 0), DateTime(2020, 5, 1, 12, 0)]
        @test M._extrapolate_date_labels(["2024-Q3", "2024-Q4"], 2, Quarterly) == ["2025-Q1", "2025-Q2"]
        @test M._extrapolate_date_labels(["2024-H1", "2024-H2"], 2, SemiAnnual) == ["2025-H1", "2025-H2"]
        @test M._extrapolate_date_labels(["2024M11", "2024M12"], 2, Monthly) == ["2025M01", "2025M02"]
        @test M._extrapolate_date_labels(["2020-01-01", "2020-01-15", "2020-01-29"], 2, Other) ==
              ["2020-02-12", "2020-02-26"]
        @test M._extrapolate_date_labels(["2020-01-01", "2020-01-02"], 2, Daily) == ["2020-01-03", "2020-01-04"]
        @test M._extrapolate_date_labels(["t1", "t2"], 2, Other) == ["+1", "+2"]

        # End-to-end pad_horizon on ISO string & Other biweekly containers
        ts_iso = TimeSeriesData(Float64[10, 20, 30]; varname="y", frequency=Other,
                                dates=["2020-01-01", "2020-01-15", "2020-01-29"])
        pi = pad_horizon(ts_iso, 2)
        @test pi.dates == ["2020-01-01", "2020-01-15", "2020-01-29", "2020-02-12", "2020-02-26"]
        @test pi.data[1:3, 1] == [10.0, 20.0, 30.0]
        @test all(isnan, pi.data[4:5, 1])
    end

    @testset "3. Helper Contracts & Panel / Undated Frequency Aggregation" begin
        # _resolve_freq_vars, _dedup_varnames!, _normalize_agg_methods & _apply_agg_op
        ts_rv = TimeSeriesData(Float64[1 2 3; 4 5 6]; varnames=["a", "b", "c"], frequency=Monthly)
        @test M._resolve_freq_vars(ts_rv, :b) == [2]
        @test M._resolve_freq_vars(ts_rv, "c") == [3]
        @test M._resolve_freq_vars(ts_rv, 1) == [1]
        @test M._resolve_freq_vars(ts_rv, [:c, :a]) == [3, 1]

        used = Set{String}()
        @test M._dedup_varnames!(used, ["x", "x", "x"], true) == ["x", "x_2", "x_3"]
        @test_throws ArgumentError M._normalize_agg_methods(["a", "b"], [:mean])
        @test_throws ArgumentError M._normalize_agg_methods(["a", "b"], [:mean, :bogus])
        @test_throws ArgumentError M._normalize_agg_methods(["a", "b"], Dict("a" => :bogus))
        @test_throws ArgumentError M._normalize_agg_methods(["a", "b"], 123)

        @test isnan(M._apply_agg_op(Float64[], :mean, false))
        @test M._apply_agg_op([NaN, 3.0, NaN], :first, false) == 3.0
        @test M._apply_agg_op([NaN, 4.0, NaN], :last, false) == 4.0
        @test isnan(M._apply_agg_op([NaN, NaN], :first, false))
        @test isnan(M._apply_agg_op([NaN, NaN], :last, false))
        @test isnan(M._apply_agg_op([NaN, NaN], :median, false))
        @test isnan(M._apply_agg_op([NaN, NaN], :min, false))
        @test isnan(M._apply_agg_op([NaN, NaN], :max, false))
        @test isnan(M._apply_agg_op([1.0, 2.0], :unknown, true))

        # TimeSeriesData string date formats, undated complete_only=false & error paths
        ts_str_m = TimeSeriesData(Float64.(1:6); varname="m", frequency=Monthly,
                                  dates=["2020M01", "2020M02", "2020M03", "2020M04", "2020M05", "2020M06"])
        @test aggregate_frequency(ts_str_m, Quarterly; agg=:sum).data[:, 1] ≈ [6.0, 15.0] atol=1e-12
        ts_slash = TimeSeriesData(Float64.(1:4); varname="q", frequency=Quarterly,
                                  dates=["01/01/2020", "04/01/2020", "07/01/2020", "10/01/2020"])
        @test aggregate_frequency(ts_slash, Yearly; agg=:sum).data[:, 1] ≈ [10.0] atol=1e-12
        ts_un_inc = TimeSeriesData(Float64.(1:4); varname="u", frequency=Monthly)
        qu_inc = aggregate_frequency(ts_un_inc, Quarterly; agg=:sum, complete_only=false)
        @test qu_inc.data[:, 1] ≈ [6.0, 4.0] atol=1e-12
        @test_throws DataValidationError aggregate_frequency(
            TimeSeriesData(Float64[1, 2]; varname="s", frequency=Monthly, dates=["2020-01", "2020-02"]),
            Quarterly; complete_only=true)
        @test_throws DataValidationError aggregate_frequency(
            TimeSeriesData(Float64[1, 2]; varname="s", frequency=Monthly),
            Quarterly; complete_only=true)
        @test_throws DataValidationError aggregate_frequency(
            TimeSeriesData(Float64[1, 2]; varname="s", frequency=Monthly, dates=["bad1", "bad2"]),
            Quarterly)

        # PanelData with String time_labels, cohort_id=nothing, NaN skipping & complete_only=false
        lbl_str = vcat(["2020-01", "2020-02", "2020-03", "2020-04", "2020-05", "2020-06"],
                       ["2020-01", "2020-02", "2020-03", "2020-04"])
        p_mat_s = hcat(Float64[1, NaN, 3, 4, 5, 6, 10, 20, 30, 40])
        pd_str = PanelData{Float64}(
            p_mat_s, ["flow"], Monthly, [1],
            vcat(fill(1, 6), fill(2, 4)), vcat(1:6, 1:4), nothing,
            ["A", "B"], 2, 1, 10, false, "str", Dict{String,String}(), Symbol[], lbl_str,
        )
        pd_str_q = aggregate_frequency(pd_str, Quarterly; agg=:mean, complete_only=false)
        @test pd_str_q.data[pd_str_q.group_id .== 1, 1] ≈ [2.0, 5.0] atol=1e-12
        @test pd_str_q.data[pd_str_q.group_id .== 2, 1] ≈ [20.0, 40.0] atol=1e-12
        @test pd_str_q.cohort_id === nothing
        @test isbalanced(pd_str_q)

        # PanelData with Date time_labels, external cohort_id (parseable year vs raw int) & empty group slot
        p_dts = repeat([Date(2020, 1, 1) + Month(k) for k in 0:5], 2)
        pd_extc = PanelData{Float64}(
            reshape(Float64.(1:12), :, 1), ["v"], Monthly, [1],
            vcat(fill(1, 6), fill(2, 6)), repeat(1:6, 2),
            vcat(fill(2020, 6), fill(20200701, 6)),
            ["A", "B", "Empty"], 3, 1, 12, false, "", Dict{String,String}(), Symbol[], p_dts,
        )
        pd_extc_q = aggregate_frequency(pd_extc, Quarterly; agg=:sum, complete_only=true)
        @test ngroups(pd_extc_q) == 2 && pd_extc_q.group_names == ["A", "B"]
        @test pd_extc_q.cohort_id[pd_extc_q.group_id .== 1] == fill(M._bucket_ordinal(Date(2020, 1, 1), Quarterly), 2)
        @test pd_extc_q.cohort_id[pd_extc_q.group_id .== 2] == fill(20200701, 2)

        # Undated PanelData fixed-ratio integer aggregation (cohort_id + complete_only true/false + ghost group)
        pd_und = PanelData{Float64}(
            reshape(Float64[1, 2, 3, 4, 5, 6, 10, 20, 30, 40], :, 1), ["flow"], Monthly, [1],
            vcat(fill(1, 6), fill(2, 4)), vcat(1:6, 1:4),
            vcat(fill(4, 6), fill(0, 4)),
            ["A", "B", "Empty"], 3, 1, 10, false, "und", Dict{String,String}(), Symbol[], nothing,
        )
        pd_und_c = aggregate_frequency(pd_und, Quarterly; agg=:sum, complete_only=true)
        @test pd_und_c.time_labels === nothing
        @test pd_und_c.data[pd_und_c.group_id .== 1, 1] ≈ [6.0, 15.0] atol=1e-12
        @test pd_und_c.data[pd_und_c.group_id .== 2, 1] ≈ [60.0] atol=1e-12
        @test pd_und_c.cohort_id[pd_und_c.group_id .== 1] == [2, 2]
        @test pd_und_c.cohort_id[pd_und_c.group_id .== 2] == [0]
        @test !isbalanced(pd_und_c)

        pd_und_f = aggregate_frequency(pd_und, Quarterly; agg=:sum, complete_only=false)
        @test pd_und_f.data[pd_und_f.group_id .== 2, 1] ≈ [60.0, 40.0] atol=1e-12
        @test isbalanced(pd_und_f)

        # PanelData error contracts
        @test_throws ArgumentError aggregate_frequency(pd_und, Monthly)
        @test_throws ArgumentError aggregate_frequency(
            PanelData{Float64}(reshape([1.0, 2.0], :, 1), ["x"], Other, [1], [1, 1], [1, 2],
                               nothing, ["A"], 1, 1, 2, true, "", Dict{String,String}(), Symbol[], nothing),
            Quarterly)
        @test_throws DataValidationError aggregate_frequency(
            PanelData{Float64}(reshape([1.0, 2.0], :, 1), ["x"], Monthly, [1], [1, 1], [1, 2],
                               nothing, ["A"], 1, 1, 2, true, "", Dict{String,String}(), Symbol[], ["bad1", "bad2"]),
            Quarterly)
        @test_throws DataValidationError aggregate_frequency(
            PanelData{Float64}(reshape([1.0, 2.0], :, 1), ["x"], Monthly, [1], [1, 1], [1, 2],
                               nothing, ["A"], 1, 1, 2, true, "", Dict{String,String}(), Symbol[], nothing),
            Quarterly; complete_only=true)
    end

    @testset "4. Temporal Disaggregation Edge Solvers & Error Contracts" begin
        rng = Xoshiro(20261224)
        @test size(M._build_diff_sparse(1, true)) == (0, 1)

        # Denton zero y_L & zero indicator & rank-deficient / negative Cholesky fallback
        C_sp = M._build_sparse_agg_matrix(4, 12, 3, :sum)
        D_sp = M._build_diff_sparse(12, true)
        @test M._solve_denton_col(zeros(4), nothing, C_sp, D_sp, true) == zeros(12)
        @test_throws DataValidationError M._solve_denton_col(ones(4), zeros(12), C_sp, D_sp, true)

        F_psd = M._safe_cholesky_spd([1.0 1.0; 1.0 1.0])
        @test F_psd.L * F_psd.U ≈ [1.0 1.0; 1.0 1.0] atol=1e-10
        @test_throws SingularSystemError M._safe_cholesky_spd([-1.0 0.0; 0.0 -1.0])

        # Multi-column Denton matching n_vars + signed classical Denton exact recovery
        T_Q = 8
        T_M = 24
        q_dts = [Date(2020, 1, 1) + Month(3 * k) for k in 0:(T_Q - 1)]
        m_dts = [Date(2020, 1, 1) + Month(k) for k in 0:(T_M - 1)]
        p_pos = 10.0 .+ 0.5 .* (1:T_M)
        p_sgn = 8.0 .* sin.(2π .* (1:T_M) ./ 7.0)
        C_sum = M._build_aggregation_matrix(T_Q, T_M, 3, :sum)
        ts_ind2 = TimeSeriesData(hcat(p_pos, p_sgn); varnames=["i1", "i2"], frequency=Monthly, dates=m_dts)
        y_q2 = TimeSeriesData(hcat(C_sum * p_pos, C_sum * p_sgn); varnames=["y1", "y2"], frequency=Quarterly, dates=q_dts)
        yh_dc2 = disaggregate_frequency(y_q2, Monthly; indicators=ts_ind2, method=:denton_cholette, conversion=:sum)
        @test maximum(abs.(yh_dc2.data .- ts_ind2.data)) < 1e-10
        yh_dn_sgn = disaggregate_frequency(
            TimeSeriesData(reshape(C_sum * p_sgn, :, 1); varnames=["y2"], frequency=Quarterly, dates=q_dts),
            Monthly; indicators=TimeSeriesData(reshape(p_sgn, :, 1); varnames=["i2"], frequency=Monthly, dates=m_dts),
            method=:denton, conversion=:sum)
        @test maximum(abs.(yh_dn_sgn.data[:, 1] .- p_sgn)) < 1e-10

        # include_intercept=false noiseless slope recovery across all 3 GLS methods
        x_lin = 5.0 .+ 1.2 .* (1:T_M) .+ 3.0 .* cos.(0.5 .* (1:T_M))
        y_lin_m = 2.5 .* x_lin
        ts_xlin = TimeSeriesData(reshape(x_lin, :, 1); varnames=["x"], frequency=Monthly, dates=m_dts)
        ts_ylin_q = TimeSeriesData(reshape(C_sum * y_lin_m, :, 1); varnames=["y"], frequency=Quarterly, dates=q_dts)
        for meth in (:chow_lin, :fernandez, :litterman)
            yh = disaggregate_frequency(ts_ylin_q, Monthly; indicators=ts_xlin,
                                        method=meth, conversion=:sum, include_intercept=false)
            @test maximum(abs.(yh.data[:, 1] .- y_lin_m)) < 1e-10
        end

        # Undated d_low + undated indicators AND dated d_low + undated indicators
        y_q_und = TimeSeriesData(reshape(C_sum * y_lin_m, :, 1); varnames=["y"], frequency=Quarterly)
        x_m_und = TimeSeriesData(reshape(x_lin, :, 1); varnames=["x"], frequency=Monthly)
        yh_uu = disaggregate_frequency(y_q_und, Monthly; indicators=x_m_und, method=:chow_lin, include_intercept=false)
        @test maximum(abs.(yh_uu.data[:, 1] .- y_lin_m)) < 1e-10
        @test isempty(yh_uu.dates)
        yh_du = disaggregate_frequency(ts_ylin_q, Monthly; indicators=x_m_und, method=:chow_lin, include_intercept=false)
        @test maximum(abs.(yh_du.data[:, 1] .- y_lin_m)) < 1e-10
        @test yh_du.dates == m_dts
        yh_un_noind = disaggregate_frequency(y_q_und, Monthly; method=:denton_cholette, conversion=:sum)
        @test maximum(abs.(C_sum * yh_un_noind.data[:, 1] .- y_q_und.data[:, 1])) < 1e-11

        # Strong negative & positive AR(1) disturbances exercise profiled rho bracket ends
        for rho_t in (-0.92, 0.96)
            u = zeros(T_M)
            for t in 2:T_M
                u[t] = rho_t * u[t - 1] + 0.5 * randn(rng)
            end
            y_ar = 2.0 .+ 1.5 .* x_lin .+ u
            yq_ar = TimeSeriesData(reshape(C_sum * y_ar, :, 1); varnames=["y"], frequency=Quarterly, dates=q_dts)
            yh_ar = disaggregate_frequency(yq_ar, Monthly; indicators=ts_xlin, method=:chow_lin, conversion=:sum)
            @test maximum(abs.(C_sum * yh_ar.data[:, 1] .- yq_ar.data[:, 1])) < 1e-10
        end

        # Disaggregation validation & alignment error paths
        ts_ind3 = TimeSeriesData(hcat(p_pos, p_pos, p_pos); varnames=["a", "b", "c"], frequency=Monthly, dates=m_dts)
        @test_throws ArgumentError disaggregate_frequency(y_q2, Monthly; indicators=ts_ind3, method=:denton_cholette)
        @test_throws ArgumentError disaggregate_frequency(
            TimeSeriesData(reshape([1.0], :, 1); varnames=["y"], frequency=Quarterly, dates=[Date(2020, 1, 1)]),
            Monthly; indicators=TimeSeriesData(reshape(x_lin[1:3], :, 1); varnames=["x"], frequency=Monthly, dates=m_dts[1:3]),
            method=:chow_lin, include_intercept=true)
        @test_throws ArgumentError disaggregate_frequency(ts_ylin_q, Monthly; indicators=ts_ylin_q, method=:chow_lin)
        q_gap = TimeSeriesData(Float64[1, 2]; varname="y", frequency=Quarterly, dates=[Date(2020, 1, 1), Date(2020, 7, 1)])
        @test_throws DataValidationError disaggregate_frequency(q_gap, Monthly; indicators=ts_xlin)
        m_late = TimeSeriesData(x_lin[4:end]; varname="x", frequency=Monthly, dates=m_dts[4:end])
        @test_throws DataValidationError disaggregate_frequency(ts_ylin_q, Monthly; indicators=m_late)
        m_gap_d = [Date(2020, 1, 1) + Month(k) for k in setdiff(0:T_M, [5])]
        m_gap = TimeSeriesData(Float64.(1:T_M); varname="x", frequency=Monthly, dates=m_gap_d)
        @test_throws DataValidationError disaggregate_frequency(ts_ylin_q, Monthly; indicators=m_gap)
        x_nan = copy(x_lin); x_nan[3] = NaN
        ts_xnan = TimeSeriesData(reshape(x_nan, :, 1); varnames=["x"], frequency=Monthly, dates=m_dts)
        @test_throws DataValidationError disaggregate_frequency(ts_ylin_q, Monthly; indicators=ts_xnan)
    end

    @testset "5. Alignment, vcat & Ragged-Edge Corner Paths" begin
        # Empty & single-dataset align_data (non-aliasing copy + explicit target_frequency)
        @test_throws ArgumentError align_data(TimeSeriesData[])
        m_dts = [Date(2020, 1, 1) + Month(k) for k in 0:5]
        ts_m = TimeSeriesData(reshape(Float64.(1:6), :, 1); varnames=["x"], frequency=Monthly,
                              dates=m_dts, desc="SrcA")
        al_1 = align_data([ts_m]; target_frequency=Quarterly)
        @test frequency(al_1) == Quarterly && al_1.data == ts_m.data && al_1.data !== ts_m.data

        # 3-way duplicate renaming + desc joining ("SrcA | SrcB", single, empty)
        ts_m2 = TimeSeriesData(reshape(Float64.(11:16), :, 1); varnames=["x"], frequency=Monthly,
                               dates=m_dts, desc="SrcB")
        ts_m3 = TimeSeriesData(reshape(Float64.(21:26), :, 1); varnames=["x"], frequency=Monthly,
                               dates=m_dts, desc="")
        al_3 = align_data(ts_m, ts_m2, ts_m3)
        @test varnames(al_3) == ["x", "x_2", "x_3"]
        @test al_3.desc == "SrcA | SrcB"
        @test align_data(ts_m, ts_m3).desc == "SrcA"
        @test align_data(ts_m3, TimeSeriesData(ts_m3.data; varnames=["y"], frequency=Monthly, dates=m_dts)).desc == ""

        # Aggregating finer Monthly series onto coarser target_frequency=Quarterly (:end vs :start)
        ts_q = TimeSeriesData(reshape(Float64[100, 200], :, 1); varnames=["q"], frequency=Quarterly,
                              dates=[Date(2020, 1, 1), Date(2020, 4, 1)])
        al_ce = align_data(ts_m, ts_q; target_frequency=Quarterly, low_freq_anchor=:end)
        al_cs = align_data(ts_m, ts_q; target_frequency=Quarterly, low_freq_anchor=:start)
        @test al_ce.data ≈ [3.0 100.0; 6.0 200.0] atol=1e-12
        @test al_cs.data ≈ [1.0 100.0; 4.0 200.0] atol=1e-12
        @test_throws ArgumentError align_data(ts_m, ts_q; target_frequency=Other)

        # Dated Other + Other alignment (Dates.days ordinal) & mixed Other + Monthly error
        o1 = TimeSeriesData(Float64[1, 2]; varname="a", frequency=Other, dates=["2020-01-01", "2020-01-10"])
        o2 = TimeSeriesData(Float64[3, 4]; varname="b", frequency=Other, dates=["2020-01-10", "2020-01-20"])
        ao = align_data(o1, o2; join=:outer)
        @test frequency(ao) == Other && nobs(ao) == 3
        @test ao.data[2, :] == [2.0, 3.0] && isnan(ao.data[1, 2]) && isnan(ao.data[3, 1])
        @test_throws ArgumentError align_data(o1, ts_m)
        o_dup = TimeSeriesData(Float64[1, 2]; varname="a", frequency=Other, dates=["2020-01-01", "2020-01-01"])
        @test_throws DataValidationError align_data(o_dup, o2)

        # Undated integer time_index align_data (:outer, :inner, :left, :right, promotion & errors)
        u1 = TimeSeriesData(Float32[1, 2, 3]; varname="a", frequency=Monthly, time_index=[1, 2, 3])
        u2 = TimeSeriesData(Float64[10, 20, 30]; varname="b", frequency=Monthly, time_index=[2, 3, 4])
        au_out = align_data(u1, u2; join=:outer)
        @test eltype(au_out.data) === Float64 && au_out.time_index == [1, 2, 3, 4]
        @test au_out.data[2, :] == [2.0, 10.0] && isnan(au_out.data[1, 2]) && isnan(au_out.data[4, 1])
        @test align_data(u1, u2; join=:inner).time_index == [2, 3]
        @test align_data(u1, u2; join=:left).time_index == [1, 2, 3]
        @test align_data(u1, u2; join=:right).time_index == [2, 3, 4]
        u_q = TimeSeriesData(Float64[1, 2]; varname="q", frequency=Quarterly, time_index=[1, 2])
        @test_throws ArgumentError align_data(u1, u_q)
        u_dup = TimeSeriesData(Float64[1, 2]; varname="a", frequency=Monthly, time_index=[1, 1])
        @test_throws DataValidationError align_data(u_dup, u2)
        u_dis = TimeSeriesData(Float64[1, 2]; varname="c", frequency=Monthly, time_index=[10, 11])
        @test_throws DataValidationError align_data(u1, u_dis; join=:inner)

        # vcat corners: single-arg copy, mixed dated/undated, Other ISO, overlapping undated time_index
        vc1 = vcat(ts_m)
        @test vc1.data == ts_m.data && vc1.data !== ts_m.data
        @test_throws ArgumentError vcat(ts_m, u1)
        o_a = TimeSeriesData(Float64[1, 2]; varname="a", frequency=Other, dates=["2020-01-01", "2020-01-15"])
        o_b = TimeSeriesData(Float64[3, 4]; varname="a", frequency=Other, dates=["2020-02-01", "2020-02-15"])
        vc_o = vcat(o_b, o_a)
        @test vc_o.time_index == [1, 2, 3, 4] && vc_o.data[:, 1] == [1.0, 2.0, 3.0, 4.0]
        vc_ov = vcat(u1, u1)
        @test vc_ov.time_index == [1, 2, 3, 4, 5, 6] && vc_ov.data[:, 1] == Float64[1, 2, 3, 1, 2, 3]

        # Undated ragged-edge show ("Balanced core: none", "-") + Tables.schema/rows + vars subsets
        ts_re_u = TimeSeriesData(Float64[NaN NaN; 1.0 NaN; 2.0 NaN; NaN NaN];
                                 varnames=["a", "b"], frequency=Monthly)
        re_u = inspect_ragged_edge(ts_re_u)
        @test re_u.first_dates == ["", ""] && re_u.balanced_start == 0
        io = IOBuffer()
        report(io, re_u)
        rep = String(take!(io))
        @test occursin("Balanced core: none", rep)
        @test occursin("-", rep)
        @test length(Tables.schema(re_u).names) == 9
        @test length(collect(Tables.rows(re_u))) == 2
        @test nobs(trim_ragged_edge(ts_re_u; mode=:balanced_core, vars=:a)) == 2
        @test nobs(extract_balanced(ts_re_u; vars="a")) == 2
        @test isempty(extract_balanced(ts_re_u; vars=1).dates)
    end
end
