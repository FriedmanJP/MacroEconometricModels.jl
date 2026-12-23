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

@testset "Panel Operators & Global Balancing v2.2 (#1119, #1125)" begin

    # =========================================================================
    # Block A: Shared Deterministic Fixtures
    # =========================================================================
    # Unbalanced 2-way panel with non-zero means and varying entity spans
    rng = Xoshiro(20261119)
    unb_ids = vcat(fill(1, 5), fill(2, 4), fill(3, 5), fill(4, 3), fill(5, 4), fill(6, 5))
    unb_ts = vcat(1:5, [1, 2, 4, 5], [2, 3, 4, 5, 6], [1, 3, 6], [2, 3, 5, 6], 1:5)
    unb_n = length(unb_ids)
    unb_x = 10.0 .+ 2.0 .* unb_ids .+ 0.5 .* unb_ts .+ randn(rng, unb_n)
    unb_y = 5.0 .+ 1.5 .* unb_x .- 3.0 .* sin.(unb_ts) .+ randn(rng, unb_n)
    unb_w = 0.5 .+ abs.(randn(rng, unb_n))
    df_unb = DataFrame(id=unb_ids, t=unb_ts, x=unb_x, y=unb_y)
    pd_unb = xtset(df_unb, :id, :t;
                   tcode=[5, 4],
                   desc="Unbalanced test panel",
                   vardesc=Dict("x" => "Regressor", "y" => "Outcome"))

    # Staggered adoption panel with integer calendar years and never-treated cohort=0
    st_ids = repeat(1:6; inner=9)
    st_ts = repeat(collect(2000:2008), 6)
    st_cohorts = vcat(fill(2003, 9), fill(2003, 9), fill(2005, 9),
                      fill(2005, 9), fill(0, 9), fill(0, 9))
    st_y = 20.0 .+ randn(rng, length(st_ids))
    st_x = 3.0 .+ randn(rng, length(st_ids))
    df_stag = DataFrame(id=st_ids, year=st_ts, cohort=st_cohorts, y=st_y, x=st_x)
    pd_stag = xtset(df_stag, :id, :year; cohort=:cohort, frequency=Yearly,
                    vardesc=Dict("y" => "Log GDP", "x" => "Control"))

    # Date-labeled quarterly panel
    q_dates = [Dates.Date(2000, 1, 1) + Dates.Month(3 * k) for k in 0:5]
    df_q = DataFrame(
        entity=repeat(["US", "JP", "DE"]; inner=6),
        date=repeat(q_dates, 3),
        gdp=100.0 .+ randn(rng, 18),
        cpi=2.0 .+ randn(rng, 18),
    )
    pd_q = xtset(df_q, :entity, :date; frequency=Quarterly)

    # =========================================================================
    # Block B: Pillar 1 — Analytical, Oracle & Exact Identities
    # =========================================================================
    @testset "Global factor balance_panel oracle recovery (#1125)" begin
        rng = Xoshiro(112501)
        G, Tp = 15, 40
        lam1 = randn(rng, G) .+ 1.2
        lam2 = randn(rng, G) .- 0.8
        F1 = sin.(range(0, 4pi; length=Tp)) .+ 0.5 .* randn(rng, Tp)
        F2 = cos.(range(0, 3pi; length=Tp)) .+ 0.5 .* randn(rng, Tp)
        Y1 = lam1 * F1'
        Y2 = lam2 * F2'
        true_val = Y1[5, 20]

        ids = repeat(1:G; inner=Tp)
        ts = repeat(collect(1:Tp), G)
        y1_obs = vec(permutedims(Y1))
        y2_obs = vec(permutedims(Y2))
        df_gf = DataFrame(id=ids, t=ts, y1=y1_obs, y2=y2_obs)
        # Punch missing values across entities (including target cell (5, 20))
        miss_rows = [((5 - 1) * Tp + 20), ((2 - 1) * Tp + 10), ((10 - 1) * Tp + 35),
                     ((13 - 1) * Tp + 15)]
        df_gf.y1[miss_rows] .= NaN
        df_gf.y2[[((3 - 1) * Tp + 8), ((8 - 1) * Tp + 25), ((14 - 1) * Tp + 30)]] .= NaN
        pd_gf = xtset(df_gf, :id, :t)

        # Default scope=:global recovers exact cross-entity global factor structure
        pd_bal_g = balance_panel(pd_gf; method=:dfm, r=1, p=1)
        @test isbalanced(pd_bal_g)
        @test all(isfinite, pd_bal_g.data)
        @test abs(pd_bal_g.data[miss_rows[1], 1] - true_val) < 1e-10
        @test abs(pd_bal_g.data[miss_rows[2], 1] - Y1[2, 10]) < 1e-10
        @test abs(pd_bal_g.data[miss_rows[3], 1] - Y1[10, 35]) < 1e-10
        @test abs(pd_bal_g.data[miss_rows[4], 1] - Y1[13, 15]) < 1e-10
        # Observed cells remain bit-exact
        obs_mask = isfinite.(pd_gf.data)
        @test pd_bal_g.data[obs_mask] == pd_gf.data[obs_mask]

        # Compare against within-entity DFM: global scope strictly dominates
        pd_bal_w = balance_panel(pd_gf; method=:dfm, scope=:within_entity, r=1, p=1)
        @test all(isfinite, pd_bal_w.data)
        @test abs(pd_bal_g.data[miss_rows[1], 1] - true_val) <
              abs(pd_bal_w.data[miss_rows[1], 1] - true_val)

        # Two-way FE + rank-1 interactive factor panel (exact recovery)
        alpha = randn(rng, G) .* 5.0
        gamma = randn(rng, Tp) .* 3.0
        Y_tw = alpha .+ gamma' .+ lam1 * F1'
        df_tw = DataFrame(id=ids, t=ts, y=vec(permutedims(Y_tw)))
        miss_tw = [((1 - 1) * Tp + 5), ((7 - 1) * Tp + 22), ((12 - 1) * Tp + 38)]
        df_tw.y[miss_tw] .= NaN
        pd_tw = xtset(df_tw, :id, :t)
        # Also exercises 1-variable global panel balancing
        pd_tw_bal = balance_panel(pd_tw; method=:dfm, r=1, p=1)
        @test isbalanced(pd_tw_bal)
        @test all(isfinite, pd_tw_bal.data)
        @test maximum(abs.(pd_tw_bal.data[miss_tw, 1] .-
                           [Y_tw[1, 5], Y_tw[7, 22], Y_tw[12, 38]])) < 1e-10

        # Rank-2 global factor panel
        Y_r2 = lam1 * F1' .+ 0.7 .* (lam2 * F2')
        df_r2 = DataFrame(id=ids, t=ts, y=vec(permutedims(Y_r2)))
        df_r2.y[miss_tw] .= NaN
        pd_r2_bal = balance_panel(xtset(df_r2, :id, :t); method=:dfm, r=2, p=1)
        @test maximum(abs.(pd_r2_bal.data[miss_tw, 1] .-
                           [Y_r2[1, 5], Y_r2[7, 22], Y_r2[12, 38]])) < 1e-9
    end

    @testset "Univariate balance_series Kalman trend routing (#1125)" begin
        # Exact noiseless linear trend [1..10] with interior NaN at t=5
        y_lin = Float64[1, 2, 3, 4, NaN, 6, 7, 8, 9, 10]
        ts_lin = TimeSeriesData(y_lin; varname="trend")
        ts_bal = balance_series(ts_lin; method=:dfm)
        @test abs(ts_bal.data[5, 1] - 5.0) < 1e-8
        @test ts_bal.data[[1:4; 6:10], 1] == y_lin[[1:4; 6:10]]

        # Non-unit gap time index preserves slope spacing
        ts_gap = TimeSeriesData(Float64[2, 4, NaN, 10, 12, 14];
                                varname="gapped", time_index=[1, 2, 4, 5, 6, 7])
        ts_gap_b = balance_series(ts_gap; method=:dfm)
        @test abs(ts_gap_b.data[3, 1] - 8.0) < 1e-7

        # Binary 1-var series preserves {0, 1}
        ts_bin = TimeSeriesData(Float64[0, 0, 0, NaN, 1, 1, 1, 1]; varname="bin")
        ts_bin_b = balance_series(ts_bin; method=:dfm, preserve_binary=true)
        @test all(v -> v == 0.0 || v == 1.0, ts_bin_b.data)

        # Multivariate balance_series with a constant binary column does not crash
        rng = Xoshiro(112502)
        z = randn(rng, 25)
        Z = hcat(zeros(25), z)
        Z[12, 1] = NaN
        Z[15, 2] = NaN
        ts_mix_b = balance_series(TimeSeriesData(Z); r=1, p=1)
        @test all(isfinite, ts_mix_b.data)
        @test ts_mix_b.data[12, 1] == 0.0
    end

    @testset "transform_within unbalanced HDFE & weighted WLS oracle" begin
        pd_w2 = transform_within(pd_unb; effect=:twoway)
        res_fe = absorb_fe(pd_unb.data[:, 1], pd_unb.data[:, 2:2],
                           [pd_unb.group_id, pd_unb.time_id];
                           drop_singletons=false, tol=1e-12, max_iter=2000)
        @test pd_w2.data[:, 1] ≈ res_fe.y atol=1e-11
        @test pd_w2.data[:, 2] ≈ res_fe.X[:, 1] atol=1e-11
        # Both entity and time means are zero within relative-scaled absorb_fe tolerance (unb_y is O(30))
        for g in 1:pd_w2.n_groups
            @test maximum(abs.(mean(pd_w2.data[pd_w2.group_id .== g, :]; dims=1))) < 1e-11
        end
        for t in unique(pd_w2.time_id)
            @test maximum(abs.(mean(pd_w2.data[pd_w2.time_id .== t, :]; dims=1))) < 1e-11
        end
        # Strictly differs from naive balanced double-demeaning x_it - x_i - x_t + x
        xcol = pd_unb.data[:, 1]
        gmean = [mean(xcol[pd_unb.group_id .== pd_unb.group_id[i]]) for i in 1:unb_n]
        tmean = [mean(xcol[pd_unb.time_id .== pd_unb.time_id[i]]) for i in 1:unb_n]
        naive_dd = xcol .- gmean .- tmean .+ mean(xcol)
        @test maximum(abs.(pd_w2.data[:, 1] .- naive_dd)) > 1e-2

        # One-way :group and :time exactness
        pd_wg = transform_within(pd_unb; effect=:group, vars=[:x])
        @test pd_wg.data[:, 2] == pd_unb.data[:, 2]
        @test pd_wg.tcode == [1, pd_unb.tcode[2]]
        for g in 1:pd_wg.n_groups
            @test abs(mean(pd_wg.data[pd_wg.group_id .== g, 1])) < 1e-12
        end
        pd_wt = transform_within(pd_unb; effect=:time, vars=[:y])
        @test pd_wt.data[:, 1] == pd_unb.data[:, 1]
        for t in unique(pd_wt.time_id)
            @test abs(mean(pd_wt.data[pd_wt.time_id .== t, 2])) < 1e-12
        end

        # Weighted two-way within matches exact WLS dummy regression residuals
        pd_wls = transform_within(pd_unb; effect=:twoway, weights=unb_w)
        ug = sort(unique(pd_unb.group_id))
        ut = sort(unique(pd_unb.time_id))
        D = zeros(unb_n, length(ug) + length(ut) - 1)
        for i in 1:unb_n
            D[i, findfirst(==(pd_unb.group_id[i]), ug)] = 1.0
            ti = findfirst(==(pd_unb.time_id[i]), ut)
            ti > 1 && (D[i, length(ug) + ti - 1] = 1.0)
        end
        W = Diagonal(unb_w)
        X_obs = pd_unb.data
        R_wls = X_obs .- D * ((D' * W * D) \ (D' * W * X_obs))
        @test pd_wls.data ≈ R_wls atol=1e-11
        for g in ug
            idx = pd_wls.group_id .== g
            @test maximum(abs.(sum(unb_w[idx] .* pd_wls.data[idx, :]; dims=1) ./ sum(unb_w[idx]))) < 1e-12
        end
        for t in ut
            idx = pd_wls.time_id .== t
            @test maximum(abs.(sum(unb_w[idx] .* pd_wls.data[idx, :]; dims=1) ./ sum(unb_w[idx]))) < 1e-12
        end

        # Weighted one-way :group and :time exactness
        pd_wlg = transform_within(pd_unb; effect=:group, weights=unb_w)
        for g in ug
            idx = pd_wlg.group_id .== g
            @test maximum(abs.(sum(unb_w[idx] .* pd_wlg.data[idx, :]; dims=1) ./ sum(unb_w[idx]))) < 1e-12
        end
        pd_wlt = transform_within(pd_unb; effect=:time, weights=unb_w)
        for t in ut
            idx = pd_wlt.time_id .== t
            @test maximum(abs.(sum(unb_w[idx] .* pd_wlt.data[idx, :]; dims=1) ./ sum(unb_w[idx]))) < 1e-12
        end
    end

    @testset "Mundlak (1978) equivalence & transform_between" begin
        rng = Xoshiro(111902)
        G, T_p = 12, 8
        ids = repeat(1:G; inner=T_p)
        ts = repeat(1:T_p, G)
        ai = randn(rng, G) .* 2.0
        x = repeat(randn(rng, G); inner=T_p) .+ randn(rng, G * T_p)
        y = ai[ids] .+ 2.5 .* x .+ randn(rng, G * T_p) .* 0.5
        pd_bal = xtset(DataFrame(id=ids, t=ts, y=y, x=x), :id, :t)

        pd_m = add_mundlak_means(pd_bal; vars=[:x])
        @test varnames(pd_m) == ["y", "x", "mean_x"]
        @test occursin("Entity mean", vardesc(pd_m, "mean_x"))
        X_m = hcat(ones(nobs(pd_m)), pd_m.data[:, 2:3])
        reg_m = estimate_reg(pd_m.data[:, 1], X_m)

        pd_fe = transform_within(pd_bal; effect=:group)
        reg_fe = estimate_reg(pd_fe.data[:, 1], pd_fe.data[:, 2:2])
        @test coef(reg_m)[2] ≈ coef(reg_fe)[1] atol=1e-10

        cs_b = transform_between(pd_bal)
        @test cs_b isa CrossSectionData{Float64}
        @test obs_labels(cs_b) == groups(pd_bal)
        for g in 1:G
            @test cs_b.data[g, :] ≈ vec(mean(pd_bal.data[pd_bal.group_id .== g, :]; dims=1)) atol=1e-13
        end
    end

    @testset "Arellano-Bover (1995) transform_fod orthonormality" begin
        pd_fod = transform_fod(pd_unb)
        # Group counts drop by 1 per entity
        @test nobs(pd_fod) == nobs(pd_unb) - ngroups(pd_unb)
        for (gi, g) in enumerate(1:ngroups(pd_unb))
            rows = sort(findall(==(g), pd_unb.group_id); by = i -> pd_unb.time_id[i])
            Tg = length(rows)
            F = zeros(Tg - 1, Tg)
            for k in 1:(Tg - 1)
                m = Tg - k
                c = sqrt(m / (m + 1))
                F[k, k] = c
                F[k, (k + 1):Tg] .= -c / m
            end
            # Exact algebra: F * 1 = 0 and F * F' = I
            @test maximum(abs.(F * ones(Tg))) < 1e-14
            @test F * F' ≈ I(Tg - 1) atol=1e-13
            # Matches transform_fod output exactly
            frows = findall(==(gi), pd_fod.group_id)
            @test pd_fod.data[frows, :] ≈ F * pd_unb.data[rows, :] atol=1e-13
            @test pd_fod.time_id[frows] == pd_unb.time_id[rows[1:(Tg - 1)]]
        end
        @test pd_fod.tcode == [1, 1]

        # Partial vars keeps unselected column aligned on kept rows
        pd_fod_x = transform_fod(pd_unb; vars=[:x])
        @test pd_fod_x.tcode == [1, pd_unb.tcode[2]]
        frows1 = findall(==(1), pd_fod_x.group_id)
        orows1 = sort(findall(==(1), pd_unb.group_id); by = i -> pd_unb.time_id[i])
        @test pd_fod_x.data[frows1, 2] == pd_unb.data[orows1[1:end-1], 2]

        # Compact MC orthogonality under i.i.d. N(0, 1) disturbances (R=100)
        rng = Xoshiro(111903)
        R_mc, T_mc = 100, 5
        S = zeros(T_mc - 1, T_mc - 1)
        for _ in 1:R_mc
            u = randn(rng, T_mc)
            pm = xtset(DataFrame(id=fill(1, T_mc), t=1:T_mc, u=u), :id, :t)
            uf = transform_fod(pm).data[:, 1]
            S .+= uf * uf'
        end
        S ./= R_mc
        @test maximum(abs.(S .- I(T_mc - 1))) < 0.35

        # NaN handling and singleton entity dropping in transform_fod
        df_fod_edge = DataFrame(id=[1, 1, 1, 1, 2], t=[1, 2, 3, 4, 1],
                                x=[1.0, NaN, 4.0, 7.0, 9.0])
        pd_fod_e = transform_fod(xtset(df_fod_edge, :id, :t))
        @test ngroups(pd_fod_e) == 1 && nobs(pd_fod_e) == 3
        @test isnan(pd_fod_e.data[2, 1])
        @test pd_fod_e.data[1, 1] ≈ sqrt(2 / 3) * (1.0 - 5.5) atol=1e-13
        @test pd_fod_e.data[3, 1] ≈ sqrt(1 / 2) * (4.0 - 7.0) atol=1e-13
    end

    @testset "collapse_panel across :group, :time, :cohort & all 11 stats" begin
        all_stats = [:mean, :median, :std, :var, :iqr, :p10, :p90, :min, :max, :sum, :count]
        cs_all = collapse_panel(pd_unb; by=:group, stats=all_stats, vars=[:x])
        @test cs_all isa CrossSectionData{Float64}
        @test obs_labels(cs_all) == groups(pd_unb)
        @test length(varnames(cs_all)) == length(all_stats)
        r1 = pd_unb.data[pd_unb.group_id .== 1, 1]
        @test cs_all.data[1, 1] ≈ mean(r1) atol=1e-13
        @test cs_all.data[1, 2] ≈ median(r1) atol=1e-13
        @test cs_all.data[1, 3] ≈ std(r1) atol=1e-13
        @test cs_all.data[1, 4] ≈ var(r1) atol=1e-13
        @test cs_all.data[1, 5] ≈ quantile(r1, 0.75) - quantile(r1, 0.25) atol=1e-13
        @test cs_all.data[1, 6] ≈ quantile(r1, 0.1) atol=1e-13
        @test cs_all.data[1, 7] ≈ quantile(r1, 0.9) atol=1e-13
        @test cs_all.data[1, 8] ≈ minimum(r1) atol=1e-13
        @test cs_all.data[1, 9] ≈ maximum(r1) atol=1e-13
        @test cs_all.data[1, 10] ≈ sum(r1) atol=1e-13
        @test cs_all.data[1, 11] == length(r1)

        # by=:time returns TimeSeriesData preserving frequency & date labels
        ts_t = collapse_panel(pd_q; by=:time, stats=[:mean, :median], vars=[:gdp])
        @test ts_t isa TimeSeriesData{Float64}
        @test frequency(ts_t) == Quarterly
        @test nobs(ts_t) == 6
        @test dates(ts_t) == q_dates
        t1_vals = pd_q.data[pd_q.time_id .== 1, 1]
        @test ts_t.data[1, 1] ≈ mean(t1_vals) atol=1e-13
        @test ts_t.data[1, 2] ≈ median(t1_vals) atol=1e-13

        # Single non-mean symbol names column with suffix
        ts_med = collapse_panel(pd_q; by=:time, stats=:median, vars=[:gdp])
        @test varnames(ts_med) == ["gdp_median"]

        # by=:cohort returns cohort-time PanelData
        pd_c = collapse_panel(pd_stag; by=:cohort, stats=[:mean], vars=[:y])
        @test pd_c isa PanelData{Float64}
        @test isbalanced(pd_c)
        @test ngroups(pd_c) == 3
        @test groups(pd_c) == ["never_treated", "2003", "2005"]
        @test nobs(pd_c) == 27
        c2003_2005 = pd_stag.data[(pd_stag.cohort_id .== 2003) .& (pd_stag.time_id .== 2005), 1]
        row_c = findfirst((pd_c.cohort_id .== 2003) .& (pd_c.time_id .== 2005))
        @test pd_c.data[row_c, 1] ≈ mean(c2003_2005) atol=1e-13

        # Weighted collapse (reliability-weights variance formula + exact weighted quantiles + col weight)
        cs_w = collapse_panel(pd_unb; by=:group,
                              stats=[:mean, :var, :std, :sum, :min, :max, :p10, :median, :p90, :iqr, :count],
                              vars=[:x], weights=unb_w)
        idx1 = pd_unb.group_id .== 1
        v1, w1 = pd_unb.data[idx1, 1], unb_w[idx1]
        wmu = dot(w1, v1) / sum(w1)
        wvar = sum(w1 .* (v1 .- wmu) .^ 2) / (sum(w1) - sum(abs2, w1) / sum(w1))
        @test cs_w.data[1, 1:6] ≈ [wmu, wvar, sqrt(wvar), dot(w1, v1), minimum(v1), maximum(v1)] atol=1e-13
        @test cs_w.data[1, 11] == length(v1)
        df_wq = DataFrame(id=[1, 1, 1, 1, 1, 2], t=[1, 2, 3, 4, 5, 1],
                          x=[10.0, 20.0, 40.0, 999.0, NaN, 5.0],
                          wt=[1.0, 3.0, 1.0, 0.0, 10.0, 2.0])
        pd_wq = xtset(df_wq, :id, :t)
        w_stats = [:mean, :sum, :min, :max, :var, :std, :p10, :median, :p90, :iqr, :count]
        cs_wq = collapse_panel(pd_wq; by=:group, stats=w_stats, vars=[:x], weights=:wt)
        cs_wq_v = collapse_panel(pd_wq; by=:group, stats=w_stats, vars=[:x], weights=pd_wq.data[:, 2])
        @test isequal(cs_wq.data, cs_wq_v.data)
        @test cs_wq.data[1, [1, 2, 3, 4, 7, 8, 9, 10, 11]] ≈
              [22.0, 110.0, 10.0, 40.0, 10.0, 20.0, 40.0, 18.75, 3.0] atol=1e-12
        @test isnan(cs_wq.data[2, 5]) && isnan(cs_wq.data[2, 6]) && cs_wq.data[2, 11] == 1.0

        # by=:cohort preserves time_labels when populated
        df_qc = copy(df_q)
        df_qc.cohort = repeat([2001, 0, 2002]; inner=6)
        pd_qc = xtset(df_qc, :entity, :date; frequency=Quarterly, cohort=:cohort)
        pd_qcc = collapse_panel(pd_qc; by=:cohort, stats=[:mean], vars=[:gdp])
        @test groups(pd_qcc) == ["never_treated", "2001", "2002"]
        @test isbalanced(pd_qcc) && sort(unique(pd_qcc.time_labels)) == q_dates
        for r in 1:nobs(pd_qcc)
            @test pd_qcc.time_labels[r] == q_dates[pd_qcc.time_id[r]]
            mask = (pd_qc.cohort_id .== pd_qcc.cohort_id[r]) .& (pd_qc.time_id .== pd_qcc.time_id[r])
            @test pd_qcc.data[r, 1] ≈ mean(pd_qc.data[mask, 1]) atol=1e-13
        end
    end

    # =========================================================================
    # Block C: Pillar 2 — Scale Equivariance & Permutation Invariance
    # =========================================================================
    @testset "Scale equivariance & row-permutation invariance" begin
        scale_f = 100.0
        pd_sc = PanelData{Float64}(scale_f .* pd_unb.data, copy(pd_unb.varnames),
                                   pd_unb.frequency, copy(pd_unb.tcode),
                                   copy(pd_unb.group_id), copy(pd_unb.time_id),
                                   nothing, copy(pd_unb.group_names),
                                   pd_unb.n_groups, pd_unb.n_vars, pd_unb.T_obs,
                                   pd_unb.balanced, pd_unb.desc, copy(pd_unb.vardesc),
                                   copy(pd_unb.source_refs), nothing)
        @test transform_within(pd_sc; effect=:twoway).data ≈
              scale_f .* transform_within(pd_unb; effect=:twoway).data atol=1e-9
        @test transform_between(pd_sc).data ≈
              scale_f .* transform_between(pd_unb).data atol=1e-9
        @test transform_fod(pd_sc).data ≈
              scale_f .* transform_fod(pd_unb).data atol=1e-9
        c0 = collapse_panel(pd_unb; by=:group, stats=[:mean, :var, :iqr, :count], vars=[:x])
        c1 = collapse_panel(pd_sc; by=:group, stats=[:mean, :var, :iqr, :count], vars=[:x])
        @test c1.data[:, 1] ≈ scale_f .* c0.data[:, 1] atol=1e-9
        @test c1.data[:, 2] ≈ scale_f^2 .* c0.data[:, 2] atol=1e-7
        @test c1.data[:, 3] ≈ scale_f .* c0.data[:, 3] atol=1e-9
        @test c1.data[:, 4] == c0.data[:, 4]

        # Row-permutation invariance for transform_within and collapse_panel
        rng = Xoshiro(111904)
        perm = randperm(rng, unb_n)
        pd_perm = PanelData{Float64}(pd_unb.data[perm, :], copy(pd_unb.varnames),
                                     pd_unb.frequency, copy(pd_unb.tcode),
                                     pd_unb.group_id[perm], pd_unb.time_id[perm],
                                     nothing, copy(pd_unb.group_names),
                                     pd_unb.n_groups, pd_unb.n_vars, pd_unb.T_obs,
                                     pd_unb.balanced, pd_unb.desc, copy(pd_unb.vardesc),
                                     copy(pd_unb.source_refs), nothing)
        invp = invperm(perm)
        @test transform_within(pd_perm; effect=:twoway).data[invp, :] ≈
              transform_within(pd_unb; effect=:twoway).data atol=1e-11
        @test collapse_panel(pd_perm; by=:group, stats=[:mean, :std]).data ≈
              collapse_panel(pd_unb; by=:group, stats=[:mean, :std]).data atol=1e-12
    end

    # =========================================================================
    # Block D: Pillar 3 — Structural balance_panel, cross_section_at, Events & :ddcg
    # =========================================================================
    @testset "Structural balance_panel (:intersect, :complete_groups, :pad_nan)" begin
        df_s = DataFrame(
            id=vcat(fill(1, 5), fill(2, 4), fill(3, 3)),
            t=vcat(2000:2004, 2000:2003, 2000:2002),
            cohort=vcat(fill(2002, 5), fill(2003, 4), fill(0, 3)),
            x=Float64[1, NaN, 3, 4, 5, 10, 11, 12, 13, 20, 21, 22],
        )
        pd_s = xtset(df_s, :id, :t; cohort=:cohort)

        # :intersect / :inner are strictly non-imputing
        pd_int = balance_panel(pd_s; method=:intersect)
        pd_inn = balance_panel(pd_s; method=:inner)
        @test isbalanced(pd_int) && ngroups(pd_int) == 3 && nobs(pd_int) == 9
        @test any(isnan, pd_int.data)
        @test isequal(pd_int.data, pd_inn.data)

        # min_periods filters out short entity 3
        pd_mp = balance_panel(pd_s; method=:intersect, min_periods=4)
        @test isbalanced(pd_mp) && ngroups(pd_mp) == 2 && nobs(pd_mp) == 8

        # :complete_groups keeps only entities spanning full grid or window
        pd_cg_all = balance_panel(pd_s; method=:complete_groups)
        @test isbalanced(pd_cg_all) && ngroups(pd_cg_all) == 1 && groups(pd_cg_all) == ["1"]
        pd_cg_win = balance_panel(pd_s; method=:complete_groups, window=2000 => 2003)
        @test isbalanced(pd_cg_win) && ngroups(pd_cg_win) == 2 && nobs(pd_cg_win) == 8

        # :pad_nan expands to full G × T Cartesian grid and propagates cohort_id
        pd_pad = balance_panel(pd_s; method=:pad_nan)
        @test isbalanced(pd_pad) && ngroups(pd_pad) == 3 && nobs(pd_pad) == 15
        @test count(isnan, pd_pad.data) == 4  # 1 original + 3 padded
        @test pd_pad.cohort_id[pd_pad.group_id .== 2] == fill(2003, 5)
        @test pd_pad.cohort_id[pd_pad.group_id .== 3] == fill(0, 5)

        # Date-labeled :pad_nan propagates time_labels (xtset sorts entities alphabetically: DE, JP, US)
        df_ql = df_q[1:17, :]  # drop last quarter of DE
        pd_q_pad = balance_panel(xtset(df_ql, :entity, :date; frequency=Quarterly); method=:pad_nan)
        @test isbalanced(pd_q_pad) && nobs(pd_q_pad) == 18
        de_gid = findfirst(==("DE"), groups(pd_q_pad))
        de_last = findfirst((pd_q_pad.group_id .== de_gid) .& (pd_q_pad.time_id .== 6))
        @test pd_q_pad.time_labels[de_last] == q_dates[end]
        @test all(isnan, pd_q_pad.data[de_last, :])

        # String/Date Pair windowing works
        pd_qw = balance_panel(pd_q; method=:complete_groups,
                              window=Dates.Date(2000, 4, 1) => Dates.Date(2000, 10, 1))
        @test isbalanced(pd_qw) && nobs(pd_qw) == 9
    end

    @testset "cross_section_at & event-time builders" begin
        cs_2004 = cross_section_at(pd_stag, 2004; vars=[:y])
        @test cs_2004 isa CrossSectionData{Float64}
        @test nobs(cs_2004) == 6 && nvars(cs_2004) == 1
        @test obs_labels(cs_2004) == groups(pd_stag)
        @test cs_2004.data[:, 1] == pd_stag.data[pd_stag.time_id .== 2004, 1]

        cs_q2 = cross_section_at(pd_q, Dates.Date(2000, 4, 1))
        @test obs_labels(cs_q2) == ["DE", "JP", "US"]
        cs_q2_str = cross_section_at(pd_q, "2000Q2")
        @test cs_q2_str.data == cs_q2.data
        @test cross_section_at(pd_stag, "2004"; vars=[:y]).data == cs_2004.data
        pd_qs = xtset(DataFrame(entity=repeat(["DE", "JP"]; inner=2),
                                q=repeat(["2000Q1", "2000Q2"], 2),
                                gdp=[1.0, 2.0, 3.0, 4.0]), :entity, :q; frequency=Quarterly)
        @test cross_section_at(pd_qs, Dates.Date(2000, 4, 1)).data[:, 1] == [2.0, 4.0]
        @test cross_section_at(pd_qs, "2000Q2").data[:, 1] == [2.0, 4.0]
        @test_throws ArgumentError cross_section_at(pd_q, Dates.Date(1999, 1, 1))
        @test_throws ArgumentError cross_section_at(pd_qs, "2099Q1")
        @test_throws ArgumentError cross_section_at(pd_stag, 2.5)

        pd_et = add_event_time(pd_stag)
        et_col = pd_et.data[:, end]
        @test all(isnan, et_col[pd_stag.cohort_id .== 0])
        treated = pd_stag.cohort_id .> 0
        @test et_col[treated] == Float64.(pd_stag.time_id[treated] .- pd_stag.cohort_id[treated])

        pd_ev = make_event_indicators(pd_stag; window=-2:2, ref=-1, bin_endpoints=true)
        ev_names = varnames(pd_ev)[(nvars(pd_stag) + 1):end]
        @test ev_names == ["event_m2", "event_0", "event_1", "event_2"]
        ev_mat = pd_ev.data[:, (nvars(pd_stag) + 1):end]
        # Never-treated rows are identically zero
        @test all(iszero, ev_mat[pd_stag.cohort_id .== 0, :])
        # Treated rows with et == -1 are reference (all zero); all others sum to 1
        for i in 1:nobs(pd_stag)
            cid = pd_stag.cohort_id[i]
            cid == 0 && continue
            et = pd_stag.time_id[i] - cid
            if et == -1
                @test sum(ev_mat[i, :]) == 0.0
            else
                @test sum(ev_mat[i, :]) == 1.0
            end
        end
        # Endpoint binning captures et <= -2 and et >= 2
        row_early = findfirst((pd_stag.cohort_id .== 2005) .& (pd_stag.time_id .== 2000))
        row_late = findfirst((pd_stag.cohort_id .== 2003) .& (pd_stag.time_id .== 2008))
        @test ev_mat[row_early, 1] == 1.0
        @test ev_mat[row_late, 4] == 1.0

        # Without endpoint binning, out-of-window rows are all zero
        pd_ev_nobin = make_event_indicators(pd_stag; window=-2:2, ref=-1, bin_endpoints=false)
        @test all(iszero, pd_ev_nobin.data[row_early, (nvars(pd_stag) + 1):end])
        @test all(iszero, pd_ev_nobin.data[row_late, (nvars(pd_stag) + 1):end])
    end

    @testset "Adversarial real-data :ddcg balancing & binary preservation (#1125)" begin
        ddcg = load_example(:ddcg)
        dem_col = findfirst(==("dem"), varnames(ddcg))

        # Default global scope succeeds with zero SingularSystemError and keeps dem binary
        ddcg_g = balance_panel(ddcg; method=:dfm, r=1, p=1)
        @test isbalanced(ddcg_g)
        @test all(isfinite, ddcg_g.data)
        @test all(v -> v == 0.0 || v == 1.0, ddcg_g.data[:, dem_col])
        obs_m = isfinite.(ddcg.data)
        @test ddcg_g.data[obs_m] == ddcg.data[obs_m]

        # Within-entity scope also succeeds on constant-dem / sparse-y countries
        ddcg_w = balance_panel(ddcg; method=:dfm, scope=:within_entity, r=1, p=1)
        @test isbalanced(ddcg_w)
        @test all(isfinite, ddcg_w.data)
        @test all(v -> v == 0.0 || v == 1.0, ddcg_w.data[:, dem_col])
    end

    # =========================================================================
    # Block E: Pillar 5 — Algorithmic & Edge Contracts
    # =========================================================================
    @testset "Edge cases, NaN isolation & DIAG-04 preservation" begin
        # Direct estimate_nowcast_dfm still enforces DIAG-04 SingularSystemError
        err = try
            estimate_nowcast_dfm(zeros(40, 4), 4, 0; r=2, p=1, max_iter=5)
            nothing
        catch e
            e
        end
        @test err isa SingularSystemError && err.cond !== nothing

        # All-missing entity & all-missing period handled cleanly in scope=:global
        df_am = DataFrame(id=repeat(1:4; inner=5), t=repeat(1:5, 4),
                          y=Float64[1, 2, 3, 4, 5, 2, 4, 6, 8, 10,
                                    3, 6, 9, 12, 15, NaN, NaN, NaN, NaN, NaN])
        df_am.y[[3, 8, 13]] .= NaN  # period 3 entirely missing
        pd_am_b = balance_panel(xtset(df_am, :id, :t); method=:dfm, r=1, p=1)
        @test all(isfinite, pd_am_b.data)

        # NaN isolation across :group, :time & :twoway (unweighted & weighted) + unique-id/time zero identities
        d_nan = copy(pd_unb.data)
        d_nan[1, 1] = NaN
        pd_nan = PanelData{Float64}(d_nan, copy(pd_unb.varnames), pd_unb.frequency,
                                    copy(pd_unb.tcode), copy(pd_unb.group_id),
                                    copy(pd_unb.time_id), nothing, copy(pd_unb.group_names),
                                    pd_unb.n_groups, pd_unb.n_vars, pd_unb.T_obs,
                                    pd_unb.balanced, "", Dict{String,String}(), Symbol[], nothing)
        ok1 = 2:unb_n
        for eff in (:group, :time, :twoway)
            pw = transform_within(pd_nan; effect=eff)
            @test isnan(pw.data[1, 1]) && all(isfinite, pw.data[:, 2])
            @test pw.data[:, 2] ≈ transform_within(pd_unb; effect=eff).data[:, 2] atol=1e-11
            pww = transform_within(pd_nan; effect=eff, weights=unb_w)
            @test isnan(pww.data[1, 1]) && all(isfinite, pww.data[:, 2])
            @test pww.data[:, 2] ≈ transform_within(pd_unb; effect=eff, weights=unb_w).data[:, 2] atol=1e-11
            if eff in (:group, :twoway)
                for g in 1:pd_unb.n_groups
                    ig = filter(i -> pd_unb.group_id[i] == g, ok1)
                    @test abs(mean(pw.data[ig, 1])) < 1e-11
                    @test abs(dot(unb_w[ig], pww.data[ig, 1]) / sum(unb_w[ig])) < 1e-11
                end
            end
            if eff in (:time, :twoway)
                for t in unique(pd_unb.time_id)
                    it = filter(i -> pd_unb.time_id[i] == t, ok1)
                    @test abs(mean(pw.data[it, 1])) < 1e-11
                    @test abs(dot(unb_w[it], pww.data[it, 1]) / sum(unb_w[it])) < 1e-11
                end
            end
        end
        pd_uniq = xtset(DataFrame(id=[1, 2, 3], t=[1, 2, 3], x=[10.0, 20.0, 30.0]), :id, :t)
        @test transform_within(pd_uniq; effect=:twoway).data == zeros(3, 1)
        pd_uniq_n = xtset(DataFrame(id=[1, 2, 3], t=[1, 2, 3], x=[10.0, NaN, 30.0]), :id, :t)
        unw = transform_within(pd_uniq_n; effect=:twoway).data[:, 1]
        @test unw[1] == 0.0 && isnan(unw[2]) && unw[3] == 0.0
        pd_allnan = xtset(DataFrame(id=[1, 1, 2, 2], t=[1, 2, 1, 2], x=fill(NaN, 4)), :id, :t)
        for eff in (:group, :time, :twoway)
            @test all(isnan, transform_within(pd_allnan; effect=eff).data)
        end
    end

    # =========================================================================
    # Block F: Pillar 6 — Exhaustive Validation Sweep
    # =========================================================================
    @testset "Input validation error sweep" begin
        @test_throws ArgumentError balance_panel(pd_unb; method=:invalid)
        @test_throws ArgumentError balance_panel(pd_unb; scope=:invalid)
        @test_throws ArgumentError balance_panel(pd_unb; min_periods=0)
        @test_throws ArgumentError balance_panel(pd_unb; method=:dfm, r=0)
        @test_throws ArgumentError balance_panel(pd_unb; method=:dfm, p=0)
        @test_throws ArgumentError balance_panel(pd_unb; method=:dfm, tol=0.0)
        @test_throws ArgumentError balance_panel(pd_unb; method=:dfm, max_iter=0)
        @test_throws ArgumentError balance_panel(pd_unb; method=:pad_nan, window=5 => 1)
        @test_throws ArgumentError balance_panel(pd_unb; method=:pad_nan, window="bad")
        @test_throws DataValidationError balance_panel(pd_unb; method=:complete_groups, min_periods=100)
        @test_throws DataValidationError balance_panel(
            xtset(DataFrame(id=[1, 1, 2, 2], t=[1, 2, 1, 2], y=[NaN, NaN, NaN, NaN]), :id, :t);
            method=:dfm)
        @test_throws DataValidationError balance_series(TimeSeriesData([NaN, NaN, NaN]))

        @test_throws ArgumentError cross_section_at(pd_stag, 1990)
        @test_throws ArgumentError cross_section_at(pd_stag, true)
        @test_throws ArgumentError cross_section_at(pd_stag, 2004; vars=Int[])

        @test_throws ArgumentError collapse_panel(pd_unb; by=:invalid)
        @test_throws ArgumentError collapse_panel(pd_unb; by=:cohort)
        @test_throws ArgumentError collapse_panel(pd_unb; stats=Symbol[])
        @test_throws ArgumentError collapse_panel(pd_unb; stats=[:bogus])
        @test_throws ArgumentError collapse_panel(pd_unb; stats=123)
        @test_throws ArgumentError collapse_panel(pd_unb; weights=ones(2))
        @test_throws ArgumentError collapse_panel(pd_unb; weights=trues(unb_n))
        @test_throws DataValidationError collapse_panel(pd_unb; weights=-ones(unb_n))
        @test_throws DataValidationError collapse_panel(pd_unb; weights=zeros(unb_n))

        @test_throws ArgumentError transform_within(pd_unb; effect=:invalid)
        @test_throws ArgumentError transform_within(pd_unb; tol=-1.0)
        @test_throws ArgumentError transform_within(pd_unb; max_iter=0)
        @test_throws ArgumentError transform_within(pd_unb; vars=Int[])

        @test_throws DataValidationError transform_fod(
            xtset(DataFrame(id=[1, 2], t=[1, 1], x=[1.0, 2.0]), :id, :t))
        @test_throws ArgumentError transform_fod(pd_unb; vars=Int[])

        @test_throws ArgumentError add_mundlak_means(pd_unb; prefix="")
        @test_throws ArgumentError add_mundlak_means(pd_unb; vars=Int[])

        @test_throws ArgumentError add_event_time(pd_unb)
        @test_throws ArgumentError make_event_indicators(pd_unb)
        @test_throws ArgumentError make_event_indicators(pd_stag; window=-1:-1, ref=-1)
    end

    @testset "Legacy panel_lag/lead/diff & add_panel_* (#1119 Sharp Edge #3)" begin
        # Decadal 5-year panel with an irregular gap (1975 -> 1985)
        df_dec = DataFrame(
            id=repeat(1:2; inner=4),
            year=[1970, 1975, 1985, 1990, 1970, 1975, 1985, 1990],
            y=Float64[10, 20, 40, 50, 100, 120, 160, 180],
        )
        pd_dec = xtset(df_dec, :id, :year; frequency=Yearly, vardesc=Dict("y" => "GDP"))

        # Default step=:unit preserves strict t - k (all NaN on 5-year spacing for k=1)
        @test all(isnan, panel_lag(pd_dec, :y, 1))
        @test all(isnan, panel_lead(pd_dec, :y, 1))
        @test all(isnan, panel_diff(pd_dec, :y))

        # step=:auto infers 5-year cadence while flagging irregular 1975->1985 hole as NaN
        l_auto = panel_lag(pd_dec, :y, 1; step=:auto)
        @test isnan(l_auto[1]) && l_auto[2] == 10.0 && isnan(l_auto[3]) && l_auto[4] == 40.0
        @test isnan(l_auto[5]) && l_auto[6] == 100.0 && isnan(l_auto[7]) && l_auto[8] == 160.0
        f_auto = panel_lead(pd_dec, :y, 1; step=:auto)
        @test f_auto[1] == 20.0 && isnan(f_auto[2]) && f_auto[3] == 50.0 && isnan(f_auto[4])
        d_auto = panel_diff(pd_dec, :y; step=:auto)
        @test isnan(d_auto[1]) && d_auto[2] == 10.0 && isnan(d_auto[3]) && d_auto[4] == 10.0

        # Multi-period k in panel_diff & add_panel_diff naming + vardesc + duplicate guard
        d2 = panel_diff(pd_unb, :x, 2)
        @test d2[3] ≈ pd_unb.data[3, 1] - pd_unb.data[1, 1]
        @test isnan(d2[1]) && isnan(d2[2])

        pd_l = add_panel_lag(pd_dec, :y, 1; step=:auto)
        @test varnames(pd_l)[end] == "lag1_y"
        @test occursin("Lag 1 (auto step)", vardesc(pd_l, "lag1_y")) && occursin("GDP", vardesc(pd_l, "lag1_y"))
        @test_throws ArgumentError add_panel_lag(pd_l, :y, 1)

        pd_f = add_panel_lead(pd_dec, :y, 1; step=:auto)
        @test varnames(pd_f)[end] == "lead1_y"
        @test occursin("Lead 1 (auto step)", vardesc(pd_f, "lead1_y"))
        @test_throws ArgumentError add_panel_lead(pd_f, :y, 1)

        pd_d1 = add_panel_diff(pd_dec, :y; step=:auto)
        @test varnames(pd_d1)[end] == "d_y"
        @test occursin("Difference lag 1 (auto step)", vardesc(pd_d1, "d_y"))
        @test_throws ArgumentError add_panel_diff(pd_d1, :y)

        pd_d2 = add_panel_diff(pd_unb, :x, 2)
        @test varnames(pd_d2)[end] == "d2_x"
        @test occursin("Difference lag 2", vardesc(pd_d2, "d2_x"))
        @test isequal(pd_d2.data[:, end], d2)
        @test_throws ArgumentError add_panel_diff(pd_d2, :x, 2)

        # Validation sweeps on new kwargs
        @test_throws ArgumentError panel_lag(pd_dec, :y, 1; step=:bogus)
        @test_throws ArgumentError panel_lead(pd_dec, :y, 1; step=:bogus)
        @test_throws ArgumentError panel_diff(pd_dec, :y, 0)
        @test_throws ArgumentError panel_diff(pd_dec, :y, 1; step=:bogus)
    end
end
