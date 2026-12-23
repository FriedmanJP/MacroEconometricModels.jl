# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Wave Batch 2 (#1119) 6-pillar verification suite for `src/data/frequency.jl`:
- `aggregate_frequency` (TimeSeriesData & PanelData, 7 agg ops, `complete_only`)
- `disaggregate_frequency` (`:denton_cholette`, `:denton`, `:chow_lin`, `:fernandez`, `:litterman`)
- `align_data` (same- & mixed-frequency joins, `:end`/`:start` anchors), `merge`, `hcat`, `vcat`
- `inspect_ragged_edge`, `report`, `Tables.jl`, `trim_ragged_edge`, `extract_balanced`, `pad_horizon`
"""

using Test, Random, LinearAlgebra, Statistics, Dates, DataFrames, Tables
using MacroEconometricModels
const M = MacroEconometricModels

@testset "Wave 2 (#1119) Frequency Conversion, Alignment & Ragged Edge" begin
    rng = Xoshiro(111904)

    @testset "1. Frequency Aggregation (TimeSeriesData & PanelData)" begin
        # Exact Monthly -> Quarterly hand oracle with partial trailing quarter (10 months)
        m_dates = [Date(2020, 1, 1) + Month(k) for k in 0:9]
        x1 = Float64[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        x2 = Float64[10, 30, 20, 40, 60, 50, 70, 90, 80, 100]
        ts_m = TimeSeriesData(hcat(x1, x2); varnames=["flow", "stock"],
                              frequency=Monthly, tcode=[5, 1], dates=m_dates,
                              vardesc=Dict("flow" => "Monthly flow"))

        q_mean = aggregate_frequency(ts_m, Quarterly; agg=:mean, complete_only=true)
        @test frequency(q_mean) == Quarterly
        @test nobs(q_mean) == 3
        @test M._ts_dates(q_mean) == ["2020Q1", "2020Q2", "2020Q3"]
        @test q_mean.data[:, 1] ≈ [2.0, 5.0, 8.0] atol=1e-12
        @test q_mean.data[:, 2] ≈ [20.0, 50.0, 80.0] atol=1e-12
        @test vardesc(q_mean, "flow") == "Monthly flow"
        @test q_mean.tcode == [5, 1]

        q_inc = aggregate_frequency(ts_m, Quarterly; agg=:mean, complete_only=false)
        @test nobs(q_inc) == 4
        @test q_inc.data[4, 1] ≈ 10.0 atol=1e-12

        # All 7 aggregation operators & per-variable Dict / Vector specifications
        @test aggregate_frequency(ts_m, Quarterly; agg=:sum).data[:, 1] ≈ [6.0, 15.0, 24.0] atol=1e-12
        @test aggregate_frequency(ts_m, Quarterly; agg=:first).data[:, 2] ≈ [10.0, 40.0, 70.0] atol=1e-12
        @test aggregate_frequency(ts_m, Quarterly; agg=:last).data[:, 2] ≈ [20.0, 50.0, 80.0] atol=1e-12
        @test aggregate_frequency(ts_m, Quarterly; agg=:median).data[:, 2] ≈ [20.0, 50.0, 80.0] atol=1e-12
        @test aggregate_frequency(ts_m, Quarterly; agg=:min).data[:, 2] ≈ [10.0, 40.0, 70.0] atol=1e-12
        @test aggregate_frequency(ts_m, Quarterly; agg=:max).data[:, 2] ≈ [30.0, 60.0, 90.0] atol=1e-12

        q_dict = aggregate_frequency(ts_m, Quarterly; agg=Dict("flow" => :sum, :stock => :last))
        @test q_dict.data[:, 1] ≈ [6.0, 15.0, 24.0] atol=1e-12
        @test q_dict.data[:, 2] ≈ [20.0, 50.0, 80.0] atol=1e-12
        q_vec = aggregate_frequency(ts_m, Quarterly; agg=[:sum, :first])
        @test q_vec.data[:, 1] ≈ [6.0, 15.0, 24.0] atol=1e-12
        @test q_vec.data[:, 2] ≈ [10.0, 40.0, 70.0] atol=1e-12

        # NaN propagation under complete_only=true vs finite skip under complete_only=false
        x_nan = copy(x1); x_nan[2] = NaN
        ts_mn = TimeSeriesData(reshape(x_nan, :, 1); varnames=["y"], frequency=Monthly, dates=m_dates)
        @test isnan(aggregate_frequency(ts_mn, Quarterly; agg=:sum, complete_only=true).data[1, 1])
        @test isnan(aggregate_frequency(ts_mn, Quarterly; agg=:mean, complete_only=true).data[1, 1])
        @test aggregate_frequency(ts_mn, Quarterly; agg=:first, complete_only=true).data[1, 1] == 1.0
        @test aggregate_frequency(ts_mn, Quarterly; agg=:last, complete_only=true).data[1, 1] == 3.0
        @test aggregate_frequency(ts_mn, Quarterly; agg=:mean, complete_only=false).data[1, 1] ≈ 2.0 atol=1e-12
        @test aggregate_frequency(ts_mn, Quarterly; agg=:sum, complete_only=false).data[1, 1] ≈ 4.0 atol=1e-12

        # SemiAnnual & Yearly rollups + undated fixed-ratio aggregation
        m24 = [Date(2020, 1, 1) + Month(k) for k in 0:23]
        ts_m24 = TimeSeriesData(reshape(Float64.(1:24), :, 1); varnames=["y"],
                                frequency=Monthly, dates=m24)
        sa = aggregate_frequency(ts_m24, SemiAnnual; agg=:sum)
        @test M._ts_dates(sa) == ["2020H1", "2020H2", "2021H1", "2021H2"]
        @test sa.data[:, 1] ≈ [sum(1:6), sum(7:12), sum(13:18), sum(19:24)] atol=1e-12
        yr = aggregate_frequency(sa, Yearly; agg=:sum)
        @test M._ts_dates(yr) == ["2020", "2021"]
        @test yr.data[:, 1] ≈ [sum(1:12), sum(13:24)] atol=1e-12
        @test aggregate_frequency(aggregate_frequency(ts_m24, Quarterly; agg=:sum), Yearly; agg=:sum).data ≈ yr.data atol=1e-12

        ts_undated = TimeSeriesData(reshape(Float64.(1:10), :, 1); varnames=["y"], frequency=Monthly)
        qu = aggregate_frequency(ts_undated, Quarterly; agg=:sum, complete_only=true)
        @test nobs(qu) == 3
        @test qu.data[:, 1] ≈ [6.0, 15.0, 24.0] atol=1e-12

        # Daily 7-day calendar (with leap Feb 2020 & partial April) -> Weekly / Monthly / Quarterly
        d_dates = collect(Date(2020, 1, 1):Day(1):Date(2020, 4, 10))
        ts_d7 = TimeSeriesData(reshape(Float64.(1:length(d_dates)), :, 1); varnames=["d"],
                               frequency=Daily, dates=d_dates)
        dm = aggregate_frequency(ts_d7, Monthly; agg=:sum, complete_only=true)
        @test nobs(dm) == 3
        @test M._ts_dates(dm) == ["2020-01", "2020-02", "2020-03"]
        @test dm.data[1, 1] ≈ sum(1:31) atol=1e-12
        @test dm.data[2, 1] ≈ sum(32:60) atol=1e-12
        dq = aggregate_frequency(ts_d7, Quarterly; agg=:sum, complete_only=true)
        @test nobs(dq) == 1
        @test dq.data[1, 1] ≈ sum(1:91) atol=1e-12
        dw = aggregate_frequency(ts_d7, Weekly; agg=:mean, complete_only=true)
        @test all(dt -> dayofweek(dt) == 1, dw.dates) # exact ISO Monday round-trip
        @test M._ordinal_to_date(M._bucket_ordinal(Date(2024, 1, 1), Weekly), Weekly) == Date(2024, 1, 1)
        @test M._ordinal_to_date(M._bucket_ordinal(Date(2024, 1, 7), Weekly), Weekly) == Date(2024, 1, 1)

        # Weekly -> Monthly / Quarterly / Yearly (52 full Mondays in 2020 + partial 2021)
        w_dates = [Date(2020, 1, 6) + Week(k) for k in 0:54]
        ts_w = TimeSeriesData(reshape(Float64.(1:length(w_dates)), :, 1); varnames=["w"],
                              frequency=Weekly, dates=w_dates)
        wm = aggregate_frequency(ts_w, Monthly; agg=:mean, complete_only=true)
        @test nobs(wm) == 12
        wy = aggregate_frequency(ts_w, Yearly; agg=:sum, complete_only=true)
        @test nobs(wy) == 1
        @test M._ts_dates(wy) == ["2020"]
        @test wy.data[1, 1] ≈ sum(1:52) atol=1e-12

        # PanelData within-entity aggregation, cohort mapping & entity isolation
        p_dates = repeat([Date(2020, 1, 1) + Month(k) for k in 0:5], 2)
        df_p = DataFrame(
            entity = vcat(fill("A", 6), fill("B", 6)),
            date   = p_dates,
            flow   = vcat(Float64[1, 2, 3, 4, 5, 6], Float64[10, 20, 30, 40, 50, 60]),
            stock  = vcat(Float64[10, 11, 12, 13, 14, 15], Float64[1, 2, 3, 4, 5, 6]),
        )
        # Build PanelData directly so cohort_id holds exact integer time_id encoding
        t_ids = repeat(1:6, 2)
        pd = PanelData{Float64}(
            hcat(df_p.flow, df_p.stock), ["flow", "stock"], Monthly, [1, 1],
            vcat(fill(1, 6), fill(2, 6)), t_ids, vcat(fill(4, 6), fill(0, 6)),
            ["A", "B"], 2, 2, 12, true, "test", Dict{String,String}(), Symbol[], p_dates,
        )
        pd_q = aggregate_frequency(pd, Quarterly; agg=Dict("flow" => :sum, "stock" => :last))
        @test frequency(pd_q) == Quarterly
        @test isbalanced(pd_q)
        @test pd_q.group_names == ["A", "B"]
        @test pd_q.T_obs == 4
        @test pd_q.data[pd_q.group_id .== 1, 1] ≈ [6.0, 15.0] atol=1e-12
        @test pd_q.data[pd_q.group_id .== 2, 1] ≈ [60.0, 150.0] atol=1e-12
        @test pd_q.data[pd_q.group_id .== 1, 2] ≈ [12.0, 15.0] atol=1e-12
        # Entity A adopted in 2020Q2; entity B is never-treated (0)
        @test pd_q.cohort_id[pd_q.group_id .== 1] == fill(pd_q.time_id[2], 2)
        @test pd_q.cohort_id[pd_q.group_id .== 2] == [0, 0]

        # Entity isolation: mutating entity B leaves entity A bit-identical
        pd_mut_mat = copy(pd.data); pd_mut_mat[7:12, :] .*= 99.0
        pd_mut = PanelData{Float64}(
            pd_mut_mat, pd.varnames, pd.frequency, pd.tcode, pd.group_id, pd.time_id,
            pd.cohort_id, pd.group_names, pd.n_groups, pd.n_vars, pd.T_obs, pd.balanced,
            pd.desc, pd.vardesc, pd.source_refs, pd.time_labels,
        )
        pd_qm = aggregate_frequency(pd_mut, Quarterly; agg=Dict("flow" => :sum, "stock" => :last))
        @test pd_qm.data[pd_qm.group_id .== 1, :] == pd_q.data[pd_q.group_id .== 1, :]

        # Unbalanced panel keeps balanced == false after dropping partial entity quarter
        keep_u = setdiff(1:12, [12]) # drop 2020-06 for entity B
        pd_u = PanelData{Float64}(
            pd.data[keep_u, :], pd.varnames, pd.frequency, pd.tcode,
            pd.group_id[keep_u], pd.time_id[keep_u], pd.cohort_id[keep_u],
            pd.group_names, 2, 2, 11, false, "", Dict{String,String}(), Symbol[], p_dates[keep_u],
        )
        pd_uq = aggregate_frequency(pd_u, Quarterly; agg=:mean, complete_only=true)
        @test !isbalanced(pd_uq)
        @test pd_uq.T_obs == 3

        # Ghost-group regression: entity with 0 complete quarters is densely dropped
        keep_g = [1, 2, 3, 4, 5, 6, 7] # Entity A: 6 months (2 Qs); Entity B: 1 month (0 complete Qs)
        pd_ghost = PanelData{Float64}(
            pd.data[keep_g, :], pd.varnames, pd.frequency, pd.tcode,
            pd.group_id[keep_g], pd.time_id[keep_g], pd.cohort_id[keep_g],
            pd.group_names, 2, 2, length(keep_g), false, "", Dict{String,String}(),
            Symbol[], p_dates[keep_g],
        )
        pd_gq = aggregate_frequency(pd_ghost, Quarterly; agg=:sum, complete_only=true)
        @test ngroups(pd_gq) == 1
        @test pd_gq.group_names == ["A"]
        @test sort(unique(pd_gq.group_id)) == [1]
        @test isbalanced(pd_gq)
        @test pd_gq.data[:, 1] ≈ [6.0, 15.0] atol=1e-12

        # When first entity drops out, surviving entity B is densely remapped to group_id == 1
        keep_g2 = [1, 7, 8, 9, 10, 11, 12] # Entity A: 1 month (0 Qs); Entity B: 6 months (2 Qs)
        pd_ghost2 = PanelData{Float64}(
            pd.data[keep_g2, :], pd.varnames, pd.frequency, pd.tcode,
            pd.group_id[keep_g2], pd.time_id[keep_g2], pd.cohort_id[keep_g2],
            pd.group_names, 2, 2, length(keep_g2), false, "", Dict{String,String}(),
            Symbol[], p_dates[keep_g2],
        )
        pd_gq2 = aggregate_frequency(pd_ghost2, Quarterly; agg=:sum, complete_only=true)
        @test ngroups(pd_gq2) == 1
        @test pd_gq2.group_names == ["B"]
        @test sort(unique(pd_gq2.group_id)) == [1]
        @test pd_gq2.cohort_id == [0, 0]
        @test pd_gq2.data[:, 1] ≈ [60.0, 150.0] atol=1e-12
    end

    @testset "2. Econometric Temporal Disaggregation (5 Methods × 4 Conversions)" begin
        T_Q = 16
        s = 3
        T_M = T_Q * s
        m_dates = [Date(2018, 1, 1) + Month(k) for k in 0:(T_M - 1)]
        q_dates = [Date(2018, 1, 1) + Month(3 * k) for k in 0:(T_Q - 1)]

        # True high-frequency DGP driven by positive indicator + AR(1) disturbance
        x_m = 100.0 .+ 0.6 .* (1:T_M) .+ 8.0 .* sin.(2π .* (1:T_M) ./ 12.0)
        u_m = zeros(T_M)
        rho_true = 0.85
        for t in 2:T_M
            u_m[t] = rho_true * u_m[t - 1] + 0.8 * randn(rng)
        end
        y_m_true = 15.0 .+ 1.2 .* x_m .+ u_m
        ts_ind = TimeSeriesData(reshape(x_m, :, 1); varnames=["ind"], frequency=Monthly, dates=m_dates)
        ts_true_m = TimeSeriesData(reshape(y_m_true, :, 1); varnames=["y"], frequency=Monthly, dates=m_dates)

        # Accounting constraint C * y_hat ≈ y_low for all 5 methods × 4 conversions
        conv_to_agg = Dict(:sum => :sum, :mean => :mean, :first => :first, :last => :last)
        for conv in (:sum, :mean, :first, :last)
            y_q = aggregate_frequency(ts_true_m, Quarterly; agg=conv_to_agg[conv])
            C = M._build_aggregation_matrix(T_Q, T_M, s, conv)
            for meth in (:denton_cholette, :denton, :chow_lin, :fernandez, :litterman)
                yh = disaggregate_frequency(y_q, Monthly; indicators=ts_ind,
                                            method=meth, conversion=conv)
                @test frequency(yh) == Monthly
                @test nobs(yh) == T_M
                @test maximum(abs.(C * yh.data[:, 1] .- y_q.data[:, 1])) < 1e-11
                yh_reagg = aggregate_frequency(yh, Quarterly; agg=conv_to_agg[conv])
                @test maximum(abs.(yh_reagg.data[:, 1] .- y_q.data[:, 1])) < 1e-11
            end
        end

        # All 6 fixed-ratio frequency pairs satisfy exact constraint C * y_hat ≈ y_low
        pairs = [(Yearly, SemiAnnual, 2), (Yearly, Quarterly, 4), (Yearly, Monthly, 12),
                 (SemiAnnual, Quarterly, 2), (SemiAnnual, Monthly, 6), (Quarterly, Monthly, 3)]
        for (fl, fh, fac) in pairs
            tl = 4
            th = tl * fac
            yl_d = [fl == Yearly ? Date(2015 + k, 1, 1) :
                    fl == SemiAnnual ? Date(2015, 1, 1) + Month(6 * k) :
                    Date(2015, 1, 1) + Month(3 * k) for k in 0:(tl - 1)]
            dl = TimeSeriesData(reshape(10.0 .+ 2.0 .* (1:tl), :, 1);
                                varnames=["z"], frequency=fl, dates=yl_d)
            dh = disaggregate_frequency(dl, fh; method=:denton_cholette, conversion=:sum)
            @test nobs(dh) == th && frequency(dh) == fh
            C_p = M._build_aggregation_matrix(tl, th, fac, :sum)
            @test maximum(abs.(C_p * dh.data[:, 1] .- dl.data[:, 1])) < 1e-11
        end

        # Textbook Denton-Cholette vs classical Denton t=1 initial jump on constant series
        y_const = TimeSeriesData(fill(10.0, 4, 1); varnames=["c"], frequency=Quarterly, dates=q_dates[1:4])
        dc_flat = disaggregate_frequency(y_const, Monthly; method=:denton_cholette, conversion=:mean)
        dn_jump = disaggregate_frequency(y_const, Monthly; method=:denton, conversion=:mean)
        @test maximum(abs.(dc_flat.data[:, 1] .- 10.0)) < 1e-12
        @test abs(dn_jump.data[1, 1] - 10.0) > 0.5 # classical Denton t=1 transient toward zero

        # Exact indicator recovery when y_low == C * x_ind (proportional & signed additive)
        y_exact_q = aggregate_frequency(ts_ind, Quarterly; agg=:sum)
        @test maximum(abs.(disaggregate_frequency(y_exact_q, Monthly; indicators=ts_ind,
                           method=:denton_cholette, conversion=:sum).data[:, 1] .- x_m)) < 1e-11
        @test maximum(abs.(disaggregate_frequency(y_exact_q, Monthly; indicators=ts_ind,
                           method=:denton, conversion=:sum).data[:, 1] .- x_m)) < 1e-11

        x_signed = 10.0 .* sin.(2π .* (1:T_M) ./ 9.0) # crosses zero / negative -> additive branch
        ts_sig_m = TimeSeriesData(reshape(x_signed, :, 1); varnames=["s"], frequency=Monthly, dates=m_dates)
        y_sig_q = aggregate_frequency(ts_sig_m, Quarterly; agg=:mean)
        @test maximum(abs.(disaggregate_frequency(y_sig_q, Monthly; indicators=ts_sig_m,
                           method=:denton_cholette, conversion=:mean).data[:, 1] .- x_signed)) < 1e-11

        # Exact Litterman(rho=0) == Fernandez equivalence identity
        y_q_sum = aggregate_frequency(ts_true_m, Quarterly; agg=:sum)
        y_fern = disaggregate_frequency(y_q_sum, Monthly; indicators=ts_ind,
                                        method=:fernandez, conversion=:sum)
        y_lit0 = disaggregate_frequency(y_q_sum, Monthly; indicators=ts_ind,
                                        method=:litterman, conversion=:sum, rho=0.0)
        @test maximum(abs.(y_fern.data .- y_lit0.data)) < 1e-11

        # Exact noiseless linear recovery + trailing ragged-edge extrapolation (T_H > s * T_L)
        T_ext = T_M + 4
        m_dates_ext = [Date(2018, 1, 1) + Month(k) for k in 0:(T_ext - 1)]
        x_ext = 50.0 .+ 1.5 .* (1:T_ext) .+ 5.0 .* cos.(0.4 .* (1:T_ext))
        y_ext_true = 4.0 .+ 2.5 .* x_ext
        ts_ind_ext = TimeSeriesData(reshape(x_ext, :, 1); varnames=["x"], frequency=Monthly, dates=m_dates_ext)
        y_lin_q = aggregate_frequency(
            TimeSeriesData(reshape(y_ext_true[1:T_M], :, 1); varnames=["y"], frequency=Monthly, dates=m_dates),
            Quarterly; agg=:sum)
        for meth in (:chow_lin, :fernandez, :litterman)
            yh_ext = disaggregate_frequency(y_lin_q, Monthly; indicators=ts_ind_ext,
                                            method=meth, conversion=:sum)
            @test nobs(yh_ext) == T_ext
            @test maximum(abs.(yh_ext.data[:, 1] .- y_ext_true)) < 1e-10
        end

        # Chow-Lin with profiled rho improves recovery vs indicator-free Denton-Cholette
        # and matches the closed-form Bayes-optimal Chow-Lin BLUP oracle at true (beta, rho)
        y_cl = disaggregate_frequency(y_q_sum, Monthly; indicators=ts_ind,
                                      method=:chow_lin, conversion=:sum)
        y_dc0 = disaggregate_frequency(y_q_sum, Monthly; method=:denton_cholette, conversion=:sum)
        rmse_cl = sqrt(mean(abs2, y_cl.data[:, 1] .- y_m_true))
        rmse_dc0 = sqrt(mean(abs2, y_dc0.data[:, 1] .- y_m_true))
        C_sum = M._build_aggregation_matrix(T_Q, T_M, s, :sum)
        X_cl = hcat(ones(T_M), x_m)
        Sigma_true = [rho_true^abs(i - j) for i in 1:T_M, j in 1:T_M]
        V_L_true = C_sum * Sigma_true * C_sum'
        beta_true = [15.0, 1.2]
        y_oracle = X_cl * beta_true .+
                   Sigma_true * C_sum' * (V_L_true \ (y_q_sum.data[:, 1] .- C_sum * (X_cl * beta_true)))
        rmse_oracle = sqrt(mean(abs2, y_oracle .- y_m_true))
        @test rmse_cl < 0.5 * rmse_dc0
        @test abs(rmse_cl - rmse_oracle) < 0.05

        # Chow-Lin with trailing ragged-edge extrapolation on fred_qd-style end-of-quarter dates
        q_dates_eoq = [Date(2018, 3, 1) + Month(3 * k) for k in 0:(T_Q - 1)]
        y_q_eoq = TimeSeriesData(y_q_sum.data; varnames=["gdp"], frequency=Quarterly, dates=q_dates_eoq)
        y_cl_eoq = disaggregate_frequency(y_q_eoq, Monthly; indicators=ts_ind_ext,
                                          method=:chow_lin, conversion=:sum, rho=0.8)
        @test nobs(y_cl_eoq) == T_ext
        C_ext = M._build_aggregation_matrix(T_Q, T_ext, s, :sum)
        @test maximum(abs.(C_ext * y_cl_eoq.data[:, 1] .- y_q_eoq.data[:, 1])) < 1e-11
        @test all(isfinite, y_cl_eoq.data[(T_M + 1):T_ext, 1])

        # Chow-Lin without indicators (intercept-only) still satisfies exact accounting constraint
        y_cl_noind = disaggregate_frequency(y_q_sum, Monthly; method=:chow_lin, conversion=:sum)
        @test maximum(abs.(C_ext[:, 1:T_M] * y_cl_noind.data[:, 1] .- y_q_sum.data[:, 1])) < 1e-11
    end

    @testset "3. Calendar & Mixed-Frequency Alignment, merge, hcat & vcat" begin
        d_m_dates = [Date(2020, 1, 1) + Month(k) for k in 0:5] # Jan..Jun 2020
        d_q_dates = [Date(2020, 3, 1), Date(2020, 6, 1), Date(2020, 9, 1)] # Q1..Q3 (FRED-QD style)
        ts_m = TimeSeriesData(reshape(Float64.(1:6), :, 1); varnames=["INDPRO"],
                              frequency=Monthly, tcode=[5], dates=d_m_dates,
                              vardesc=Dict("INDPRO" => "Monthly IP"), source_refs=[:src_m])
        ts_q = TimeSeriesData(reshape(Float64[100, 200, 300], :, 1); varnames=["INDPRO"],
                              frequency=Quarterly, tcode=[1], dates=d_q_dates,
                              vardesc=Dict("INDPRO" => "Quarterly IP"), source_refs=[:src_q])

        # :outer with :end anchor (months 3, 6, 9) and duplicate renaming
        al_out = align_data(ts_m, ts_q; join=:outer, low_freq_anchor=:end)
        @test frequency(al_out) == Monthly
        @test nobs(al_out) == 7
        @test varnames(al_out) == ["INDPRO", "INDPRO_2"]
        @test vardesc(al_out, "INDPRO_2") == "Quarterly IP"
        @test al_out.source_refs == [:src_m, :src_q]
        @test al_out.data[:, 2] |> x -> (isnan(x[1]) && isnan(x[2]) && x[3] == 100.0 &&
                                         isnan(x[4]) && isnan(x[5]) && x[6] == 200.0 &&
                                         x[7] == 300.0)
        @test isnan(al_out.data[7, 1])

        # :start anchor places Q1/Q2/Q3 in Jan/Apr/Jul
        al_st = align_data(ts_m, ts_q; join=:left, low_freq_anchor=:start)
        @test nobs(al_st) == 6
        @test al_st.data[1, 2] == 100.0 && al_st.data[4, 2] == 200.0
        @test all(isnan, al_st.data[[2, 3, 5, 6], 2])

        # :inner & :right joins
        al_in = align_data(ts_m, ts_q; join=:inner, low_freq_anchor=:end)
        @test nobs(al_in) == 2 && M._ts_dates(al_in) == ["2020-03", "2020-06"]
        @test al_in.data ≈ [3.0 100.0; 6.0 200.0] atol=1e-12
        al_rt = align_data(ts_m, ts_q; join=:right, low_freq_anchor=:end)
        @test nobs(al_rt) == 3 && M._ts_dates(al_rt) == ["2020-03", "2020-06", "2020-09"]

        # merge, hcat, and element-type promotion (Float32 + Float64 -> Float64)
        ts_m32 = TimeSeriesData(Float32.(ts_m.data); varnames=["x"], frequency=Monthly, dates=d_m_dates)
        ts_m64 = TimeSeriesData(Float64.(10:15); varname="y", frequency=Monthly, dates=d_m_dates)
        mg = merge(ts_m32, ts_m64; join=:outer)
        @test eltype(mg.data) === Float64
        @test nvars(mg) == 2 && nobs(mg) == 6
        hc = hcat(ts_m32, ts_m64)
        @test hc.data == mg.data && varnames(hc) == ["x", "y"]

        # vcat sorts chronologically even when passed in reverse order
        ts_a = TimeSeriesData(Float64[1 2; 3 4]; varnames=["a", "b"], frequency=Quarterly,
                              dates=["2021Q1", "2021Q2"])
        ts_b = TimeSeriesData(Float64[5 6; 7 8]; varnames=["a", "b"], frequency=Quarterly,
                              dates=["2021Q3", "2021Q4"])
        vc = vcat(ts_b, ts_a)
        @test nobs(vc) == 4
        @test M._ts_dates(vc) == ["2021Q1", "2021Q2", "2021Q3", "2021Q4"]
        @test vc.data[:, 1] == [1.0, 3.0, 5.0, 7.0]

        # Undated hcat / vcat
        u1 = TimeSeriesData(Float64[1.0, 2.0, 3.0]; varname="u", time_index=[1, 2, 3])
        u2 = TimeSeriesData(Float64[4.0, 5.0]; varname="u", time_index=[4, 5])
        uv = vcat(u2, u1)
        @test uv.time_index == [1, 2, 3, 4, 5] && uv.data[:, 1] == [1.0, 2.0, 3.0, 4.0, 5.0]
        u_def1 = TimeSeriesData(Float64[1.0, 2.0]; varname="u")
        u_def2 = TimeSeriesData(Float64[3.0, 4.0]; varname="u")
        @test vcat(u_def1, u_def2).data[:, 1] == [1.0, 2.0, 3.0, 4.0]
    end

    @testset "4. Ragged-Edge Diagnostics, Trimming, Balanced Core & pad_horizon" begin
        mat = Float64[
            NaN   1.0   NaN;
            1.0   2.0   NaN;
            2.0   3.0   NaN;
            3.0   NaN   NaN;  # interior gap in col 2 breaks run
            4.0   5.0   NaN;
            5.0   6.0   NaN;
            6.0   7.0   NaN;
            NaN   Inf   NaN;  # trailing missing + Inf counted as non-finite
        ]
        dts = [Date(2020, 1, 1) + Month(3 * k) for k in 0:7]
        ts_re = TimeSeriesData(mat; varnames=["a", "b", "all_na"],
                               frequency=Quarterly, dates=dts)
        re = inspect_ragged_edge(ts_re)
        @test re isa RaggedEdgeSummary{Float64}
        @test re.first_obs == [2, 1, 0]
        @test re.last_obs == [7, 7, 0]
        @test re.first_dates == ["2020Q2", "2020Q1", ""]
        @test re.last_dates == ["2021Q3", "2021Q3", ""]
        @test re.n_leading == [1, 0, 8]
        @test re.n_trailing == [1, 1, 0]
        @test re.n_interior == [0, 1, 0]
        @test re.pct_observed ≈ [75.0, 75.0, 0.0] atol=1e-12
        @test re.balanced_start == 0 && re.balanced_end == 0 # col 3 all NaN

        # Subset without all_na column: rows 5:7 (len 3) beats 2:3 (len 2)
        re2 = inspect_ragged_edge(TimeSeriesData(mat[:, 1:2]; varnames=["a", "b"],
                                                 frequency=Quarterly, dates=dts))
        @test re2.balanced_start == 5 && re2.balanced_end == 7

        # report/show fixed-decimal formatting + Tables.jl conformance
        io = IOBuffer()
        report(io, re2)
        rep_str = String(take!(io))
        @test occursin("Balanced core: rows 5:7", rep_str)
        @test occursin("75.0%", rep_str)
        @test !occursin(r"\d\.\d+e[+-]\d+", rep_str)
        @test Tables.istable(RaggedEdgeSummary)
        @test Tables.columnaccess(RaggedEdgeSummary) && Tables.rowaccess(RaggedEdgeSummary)
        df_re = DataFrame(re2)
        @test size(df_re) == (2, 9)
        @test df_re.variable == ["a", "b"] && df_re.pct_observed ≈ [75.0, 75.0]

        # trim_ragged_edge (:all_missing vs :balanced_core) preserves interior holes
        ts_12 = TimeSeriesData(mat[:, 1:2]; varnames=["a", "b"], frequency=Quarterly, dates=dts)
        tr_all = trim_ragged_edge(ts_12; mode=:all_missing)
        @test nobs(tr_all) == 7 && M._ts_dates(tr_all)[1] == "2020Q1" && M._ts_dates(tr_all)[end] == "2021Q3"
        tr_bc = trim_ragged_edge(ts_12; mode=:balanced_core)
        @test nobs(tr_bc) == 6 && M._ts_dates(tr_bc)[1] == "2020Q2" && M._ts_dates(tr_bc)[end] == "2021Q3"
        @test isnan(tr_bc.data[3, 2]) # interior hole preserved!

        # extract_balanced picks longest contiguous hole-free subperiod (tie-break: earliest)
        eb = extract_balanced(ts_12)
        @test nobs(eb) == 3 && M._ts_dates(eb) == ["2021Q1", "2021Q2", "2021Q3"]
        @test all(isfinite, eb.data)

        # pad_horizon across Date, DateTime, String (Q/H/M/Y), and undated containers + non-aliasing
        ts_p0 = pad_horizon(eb, 0)
        @test nobs(ts_p0) == 3 && ts_p0.data !== eb.data
        ts_pq = pad_horizon(eb, 3)
        @test nobs(ts_pq) == 6
        @test M._ts_dates(ts_pq) == ["2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1", "2022Q2"]
        @test all(isnan, ts_pq.data[4:6, :])
        @test ts_pq.data[1:3, :] == eb.data

        ts_sh = TimeSeriesData(Float64[1, 2]; varname="x", frequency=SemiAnnual, dates=["2024H1", "2024H2"])
        @test pad_horizon(ts_sh, 2).dates == ["2024H1", "2024H2", "2025H1", "2025H2"]
        ts_sm = TimeSeriesData(Float64[1, 2]; varname="x", frequency=Monthly, dates=["2024-11", "2024-12"])
        @test pad_horizon(ts_sm, 2).dates == ["2024-11", "2024-12", "2025-01", "2025-02"]
        ts_sy = TimeSeriesData(Float64[1, 2]; varname="x", frequency=Yearly, dates=["2023", "2024"])
        @test pad_horizon(ts_sy, 2).dates == ["2023", "2024", "2025", "2026"]
        ts_dt = TimeSeriesData(Float64[1, 2]; varname="x", frequency=Quarterly,
                               dates=[DateTime(2024, 1, 1, 9, 0), DateTime(2024, 4, 1, 9, 0)])
        @test pad_horizon(ts_dt, 1).dates[3] == DateTime(2024, 7, 1, 9, 0)
        ts_un = TimeSeriesData(Float64[1, 2]; varname="x", time_index=[10, 11])
        @test pad_horizon(ts_un, 2).time_index == [10, 11, 12, 13]
    end

    @testset "5. Adversarial Boundaries & Error Contracts" begin
        q_ts = TimeSeriesData(Float64.(1:8); varname="y", frequency=Quarterly,
                              dates=[Date(2020, 1, 1) + Month(3 * k) for k in 0:7])
        m_ts = TimeSeriesData(Float64.(1:8); varname="y", frequency=Monthly,
                              dates=[Date(2020, 1, 1) + Month(k) for k in 0:7])

        @test_throws ArgumentError aggregate_frequency(q_ts, Monthly)
        @test_throws ArgumentError aggregate_frequency(q_ts, Quarterly)
        @test_throws ArgumentError aggregate_frequency(q_ts, Yearly; agg=:bogus)
        @test_throws ArgumentError aggregate_frequency(q_ts, Yearly; agg=Dict("missing" => :sum))
        @test_throws ArgumentError aggregate_frequency(
            TimeSeriesData(Float64.(1:4); varname="x", frequency=Other), Yearly)

        @test_throws ArgumentError disaggregate_frequency(m_ts, Quarterly)
        @test_throws ArgumentError disaggregate_frequency(q_ts, Monthly; method=:bogus)
        @test_throws ArgumentError disaggregate_frequency(q_ts, Monthly; conversion=:bogus)
        @test_throws ArgumentError disaggregate_frequency(q_ts, Monthly; method=:chow_lin, rho=1.0)
        @test_throws ArgumentError disaggregate_frequency(q_ts, Monthly; method=:chow_lin, rho=-1.0)
        @test_throws ArgumentError disaggregate_frequency(q_ts, Monthly; method=:chow_lin,
                                                          include_intercept=false)
        q_nan = TimeSeriesData(vcat(NaN, Float64.(2:8)); varname="y", frequency=Quarterly, dates=q_ts.dates)
        @test_throws DataValidationError disaggregate_frequency(q_nan, Monthly)
        @test_throws DataValidationError disaggregate_frequency(q_ts, Monthly; indicators=m_ts) # too short
        @test_throws ArgumentError disaggregate_frequency(
            TimeSeriesData(Float64.(1:4); varname="w", frequency=Weekly,
                           dates=[Date(2020, 1, 6) + Week(k) for k in 0:3]), Daily)

        @test_throws ArgumentError align_data(q_ts, m_ts; join=:outer_left)
        @test_throws ArgumentError align_data(q_ts, m_ts; low_freq_anchor=:middle)
        @test_throws ArgumentError align_data(q_ts, m_ts; rename_duplicates=false)
        @test_throws ArgumentError align_data(q_ts, TimeSeriesData(Float64.(1:4); varname="z", frequency=Quarterly))
        q_disjoint = TimeSeriesData(Float64.(1:2); varname="z", frequency=Quarterly,
                                    dates=[Date(2030, 1, 1), Date(2030, 4, 1)])
        @test_throws DataValidationError align_data(q_ts, q_disjoint; join=:inner)

        @test_throws ArgumentError vcat(q_ts, m_ts)
        @test_throws ArgumentError vcat(q_ts, TimeSeriesData(q_ts.data; varnames=["other"], frequency=Quarterly, dates=[Date(2025, 1, 1) + Month(3 * k) for k in 0:7]))
        @test_throws DataValidationError vcat(q_ts, q_ts) # overlapping dates rejected

        all_na = TimeSeriesData(fill(NaN, 4, 2); varnames=["a", "b"], frequency=Quarterly)
        @test_throws DataValidationError trim_ragged_edge(all_na; mode=:balanced_core)
        @test_throws DataValidationError extract_balanced(all_na)
        @test_throws ArgumentError trim_ragged_edge(q_ts; mode=:invalid)
        @test_throws ArgumentError pad_horizon(q_ts, -1)
    end

    @testset "6. Real Bundled Datasets (:fred_md, :fred_qd, :frb_daily)" begin
        fred_md = load_example(:fred_md)
        fred_qd = load_example(:fred_qd)
        frb_d = load_example(:frb_daily)

        # 1-line mixed-frequency FRED-MD + FRED-QD assembly
        mf = align_data(fred_md[:, ["INDPRO", "UNRATE"]],
                        fred_qd[:, ["GDPC1", "PAYEMS"]];
                        join=:left, low_freq_anchor=:end)
        @test frequency(mf) == Monthly
        @test nobs(mf) == nobs(fred_md)
        @test nvars(mf) == 4
        # Quarterly GDPC1 lands in months 3, 6, 9, 12 and is NaN in months 1, 2, 4, 5
        @test isfinite(mf.data[3, 3]) && isfinite(mf.data[6, 3])
        @test isnan(mf.data[1, 3]) && isnan(mf.data[2, 3]) && isnan(mf.data[4, 3])

        # FRED-MD Monthly -> Quarterly & Yearly aggregation (UNRATE has NaN in 2025-10)
        md_sub = fred_md[:, ["INDPRO", "UNRATE", "FEDFUNDS"]]
        md_q = aggregate_frequency(md_sub, Quarterly; agg=:mean, complete_only=true)
        @test nobs(md_q) == div(nobs(fred_md), 3)
        @test all(isfinite, md_q.data[:, [1, 3]])
        @test isnan(md_q.data[end, 2])
        md_q_inc = aggregate_frequency(md_sub, Quarterly; agg=:mean, complete_only=false)
        @test isfinite(md_q_inc.data[end, 2])
        md_y = aggregate_frequency(md_sub, Yearly; agg=:mean, complete_only=true)
        @test nobs(md_y) == div(nobs(fred_md), 12)
        @test all(isfinite, md_y.data[:, [1, 3]])
        @test isnan(md_y.data[end, 2])

        # FRB Daily (business days with US holidays) -> Weekly / Monthly / Quarterly / Yearly
        fd_m = aggregate_frequency(frb_d, Monthly; agg=:mean, complete_only=true)
        @test nobs(fd_m) == 84 # 7 full years (2019-2025) × 12 months
        fd_q = aggregate_frequency(frb_d, Quarterly; agg=:last, complete_only=true)
        @test nobs(fd_q) == 28 # 7 full years × 4 quarters
        fd_y = aggregate_frequency(frb_d, Yearly; agg=:mean, complete_only=true)
        @test nobs(fd_y) == 7

        # FRED-QD ragged-edge inspection & balanced extraction (check subset guaranteed to have core)
        re_qd = inspect_ragged_edge(fred_qd)
        @test re_qd.T_obs == nobs(fred_qd)
        @test length(re_qd.first_obs) == nvars(fred_qd)
        qd_sub = fred_qd[:, ["GDPC1", "PAYEMS", "INDPRO", "UNRATE"]]
        re_qds = inspect_ragged_edge(qd_sub)
        @test re_qds.balanced_start >= 1 && re_qds.balanced_end <= nobs(fred_qd)
        qd_bal = extract_balanced(qd_sub)
        @test all(isfinite, qd_bal.data)
        @test nobs(qd_bal) == re_qds.balanced_end - re_qds.balanced_start + 1
        @test nobs(trim_ragged_edge(qd_sub; mode=:balanced_core)) >= nobs(qd_bal)
    end
end
