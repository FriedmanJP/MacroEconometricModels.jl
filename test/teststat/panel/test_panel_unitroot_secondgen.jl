# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using StatsAPI
using DataFrames
using Random
using Statistics

@testset "Second-Generation Panel Unit Root Tests (PANIC, CIPS, Moon-Perron)" begin

    # =========================================================================
    # Result Types & Pesaran CIPS Critical-Value Table
    # =========================================================================

    @testset "Result type constructors & PESARAN_CIPS_CV table" begin
        rp = PANICResult([-3.5], [0.01], 2.1, 0.03,
            fill(-2.0, 10), fill(0.1, 10), 1, :pooled, 100, 10)
        @test rp isa PANICResult{Float64}
        @test rp.n_factors == 1 && rp.method == :pooled && rp.n_units == 10
        @test length(rp.factor_adf_stats) == 1 && length(rp.individual_stats) == 10
        @test rp.pooled_statistic == 2.1
        @test StatsAPI.nobs(rp) == 100 && StatsAPI.pvalue(rp) == 0.03 && StatsAPI.dof(rp) == 1

        rc = PesaranCIPSResult(-2.5, 0.04, fill(-1.8, 5),
            Dict(1 => -2.88, 5 => -2.32, 10 => -2.07), 1, :constant, 50, 5)
        @test rc isa PesaranCIPSResult{Float64}
        @test rc.cips_statistic == -2.5 && rc.lags == 1 && rc.deterministic == :constant && rc.n_units == 5
        @test length(rc.individual_cadf_stats) == 5
        @test StatsAPI.nobs(rc) == 50 && StatsAPI.pvalue(rc) == 0.04 && StatsAPI.dof(rc) == 3

        rm = MoonPerronResult(-2.1, -1.9, 0.02, 0.03, 2, 100, 20)
        @test rm isa MoonPerronResult{Float64}
        @test rm.t_a_statistic == -2.1 && rm.t_b_statistic == -1.9
        @test rm.pvalue_a == 0.02 && rm.pvalue_b == 0.03
        @test rm.n_factors == 2 && rm.n_units == 20
        @test StatsAPI.nobs(rm) == 100 && StatsAPI.pvalue(rm) == 0.02 && StatsAPI.dof(rm) == 2

        rm32 = MoonPerronResult(Float32(-2.1), Float32(-1.9), Float32(0.02), Float32(0.03), 2, 100, 20)
        @test rm32 isa MoonPerronResult{Float32}

        # Pesaran CIPS CV table completeness & ordering
        @test haskey(MacroEconometricModels.PESARAN_CIPS_CV, :constant)
        @test haskey(MacroEconometricModels.PESARAN_CIPS_CV, :trend)
        @test haskey(MacroEconometricModels.PESARAN_CIPS_CV, :none)
        @test MacroEconometricModels.PESARAN_CIPS_CV[:constant][(10, 20)][5] == -2.32
        @test MacroEconometricModels.PESARAN_CIPS_CV[:trend][(10, 20)][5] == -2.82
        for det in (:constant, :trend, :none), N in (10, 20, 30, 50, 100), T in (20, 30, 50, 70, 100)
            cv = MacroEconometricModels.PESARAN_CIPS_CV[det][(N, T)]
            @test cv[1] <= cv[5] <= cv[10]
        end
    end

    # =========================================================================
    # Moon-Perron (2004)
    # =========================================================================

    @testset "Moon-Perron" begin
        rng = Random.Xoshiro(4001)
        X = randn(rng, 80, 15)

        r1 = test_moon_perron(X; r=1)
        @test r1 isa MoonPerronResult{Float64}
        @test r1.n_factors == 1 && r1.nobs == 80 && r1.n_units == 15
        @test 0.0 <= r1.pvalue_a <= 1.0 && 0.0 <= r1.pvalue_b <= 1.0

        @test test_moon_perron(X; r=2).n_factors == 2
        @test test_moon_perron(X; r=:auto).n_factors >= 1

        # Float64 fallback
        X_int = round.(Int, randn(Random.Xoshiro(4002), 80, 15) .* 10)
        @test test_moon_perron(X_int; r=1) isa MoonPerronResult{Float64}

        # PanelData dispatch
        rng = Random.Xoshiro(4003)
        df = DataFrame(group=repeat(1:10, inner=30), time=repeat(1:30, 10), y=randn(rng, 300))
        pd = xtset(df, :group, :time)
        r_pd = test_moon_perron(pd; r=1)
        @test r_pd isa MoonPerronResult{Float64} && r_pd.n_units == 10

        # Error handling
        @test_throws ArgumentError test_moon_perron(randn(Random.Xoshiro(1461), 5, 3); r=1)
        @test_throws ArgumentError test_moon_perron(randn(Random.Xoshiro(1462), 80, 15); r=0)
        @test_throws ArgumentError test_moon_perron(randn(Random.Xoshiro(1463), 80, 15); r=100)
        @test_throws ArgumentError test_moon_perron(randn(Random.Xoshiro(1464), 80, 15); r=1, trend=:invalid)

        # RP-H10: Moon-Perron handles nonzero entity means (default :constant), linear trends (:trend),
        # and uses pooled AR(1) residuals (NOT over-differenced Δx*)
        rng = Random.Xoshiro(4020)
        Tobs, N = 100, 20
        alpha = repeat(10.0 .+ 5.0 .* randn(rng, 1, N), Tobs, 1)
        X_wn = randn(rng, Tobs, N)
        X_fe = alpha .+ X_wn
        r_fe = test_moon_perron(X_fe; r=1)
        r_wn = test_moon_perron(X_wn; r=1)
        @test r_fe.pvalue_a < 0.01 && r_fe.pvalue_b < 0.01
        @test r_fe.t_a_statistic ≈ r_wn.t_a_statistic atol=1e-9
        @test r_fe.t_b_statistic ≈ r_wn.t_b_statistic atol=1e-9

        # :trend rejects white noise + strong linear trends and is invariant to δ_i * t
        X_tr = [X_wn[t, i] + (0.5 * i) * t for t in 1:Tobs, i in 1:N]
        r_tr = test_moon_perron(X_tr; r=1, trend=:trend)
        r_tr0 = test_moon_perron(X_wn; r=1, trend=:trend)
        @test r_tr.pvalue_a < 0.01 && r_tr.pvalue_b < 0.01
        @test r_tr.t_a_statistic ≈ r_tr0.t_a_statistic atol=1e-8

        # :none still works cleanly when no deterministic adjustment is requested
        r_none = test_moon_perron(X_wn; r=1, trend=:none)
        @test r_none.pvalue_a < 0.01 && r_none.pvalue_b < 0.01

        # Compact MC null calibration under factor-contaminated RW + entity means (R=40)
        rej_a = 0; rej_b = 0
        for _ in 1:40
            f = cumsum(randn(rng, 80))
            lam = randn(rng, 1, 15)
            e = cumsum(randn(rng, 80, 15); dims=1)
            X_h0 = repeat(10.0 .* randn(rng, 1, 15), 80, 1) .+ f * lam .+ e
            rm_h0 = test_moon_perron(X_h0; r=1, trend=:constant)
            rm_h0.pvalue_a < 0.05 && (rej_a += 1)
            rm_h0.pvalue_b < 0.05 && (rej_b += 1)
        end
        @test rej_a / 40 <= 0.175
        @test rej_b / 40 <= 0.175

        # Show: all 3 conclusion branches
        X_stat = randn(Random.Xoshiro(4010), 100, 20)
        s1 = sprint(show, test_moon_perron(X_stat; r=1))
        @test occursin("Moon-Perron", s1) && occursin("t*_a", s1) && occursin("t*_b", s1)

        s2 = sprint(show, MoonPerronResult(-2.0, 0.5, 0.02, 0.80, 1, 100, 20))
        @test occursin("One statistic rejects", s2) || occursin("moderate evidence", s2)

        s3 = sprint(show, MoonPerronResult(0.5, 0.5, 0.80, 0.80, 1, 100, 20))
        @test occursin("Fail to reject", s3)
    end

    # =========================================================================
    # PANIC (Bai & Ng 2004)
    # =========================================================================

    @testset "PANIC" begin
        rng = Random.Xoshiro(5001)
        T_obs, N = 80, 15
        F = cumsum(randn(rng, T_obs))
        Lambda = randn(rng, N)
        e = randn(rng, T_obs, N)
        X = F * Lambda' + e

        r_p = test_panic(X; r=1, method=:pooled)
        @test r_p isa PANICResult{Float64}
        @test r_p.method == :pooled && r_p.n_factors == 1 && r_p.nobs == T_obs && r_p.n_units == N
        @test length(r_p.factor_adf_stats) == 1 && length(r_p.individual_stats) == N
        @test 0.0 <= r_p.pooled_pvalue <= 1.0

        r_i = test_panic(X; r=1, method=:individual)
        @test r_i.method == :individual && length(r_i.individual_pvalues) == N
        # RP-H15: :pooled (Bai-Ng Fisher Pa, right-tailed) vs :individual (Choi Z, left-tailed) are distinct
        @test r_p.pooled_statistic != r_i.pooled_statistic
        @test r_p.pooled_statistic > 0 && r_i.pooled_statistic < 0
        @test r_p.pooled_pvalue < 0.01 && r_i.pooled_pvalue < 0.01

        # RP-H15: lags & trend kwargs respected; default lags=:auto handles MA(1) I(1) idiosyncratic errors
        rng = Random.Xoshiro(5005)
        Tm, Nm = 100, 20
        Fm = cumsum(randn(rng, Tm))
        Lm = randn(rng, Nm)
        em = zeros(Tm, Nm)
        for i in 1:Nm
            u = randn(rng, Tm + 1)
            de = [u[t + 1] - 0.5 * u[t] for t in 1:Tm]
            em[:, i] = cumsum(de)
        end
        Xm_ma = Fm * Lm' .+ em
        r_ma_auto = test_panic(Xm_ma; r=1, method=:pooled, lags=:auto)
        r_ma_4 = test_panic(Xm_ma; r=1, method=:pooled, lags=4)
        r_ma_0 = test_panic(Xm_ma; r=1, method=:pooled, lags=0)
        @test r_ma_4.pooled_pvalue > 0.05
        @test r_ma_auto.pooled_pvalue > 0.01
        @test r_ma_0.pooled_pvalue < 1e-4
        @test r_ma_0.pooled_pvalue < r_ma_auto.pooled_pvalue
        @test r_ma_0.pooled_pvalue < r_ma_4.pooled_pvalue

        # trend=:trend invariant to heterogeneous linear trends δ_i * t
        X_tr = [X[t, i] + (0.8 * i) * t for t in 1:T_obs, i in 1:N]
        r_tr1 = test_panic(X; r=1, trend=:trend, lags=1)
        r_tr2 = test_panic(X_tr; r=1, trend=:trend, lags=1)
        @test r_tr1.pooled_statistic ≈ r_tr2.pooled_statistic atol=1e-8
        @test_throws ArgumentError test_panic(X; r=1, lags=-1)
        @test_throws ArgumentError test_panic(X; r=1, trend=:invalid)

        # Auto factor selection & Float64 fallback
        r_auto = test_panic(randn(Random.Xoshiro(5002), 80, 15); r=:auto, method=:pooled)
        @test r_auto isa PANICResult{Float64} && r_auto.n_factors >= 1

        X_int = round.(Int, randn(Random.Xoshiro(5003), 80, 15) .* 10)
        @test test_panic(X_int; r=1) isa PANICResult{Float64}

        # PanelData dispatch
        rng = Random.Xoshiro(5004)
        df = DataFrame(group=repeat(1:8, inner=25), time=repeat(1:25, 8), y=randn(rng, 200))
        pd = xtset(df, :group, :time)
        r_pd = test_panic(pd; r=1)
        @test r_pd isa PANICResult{Float64} && r_pd.n_units == 8

        # Error handling
        @test_throws ArgumentError test_panic(randn(Random.Xoshiro(1465), 5, 3); r=1)
        @test_throws ArgumentError test_panic(randn(Random.Xoshiro(1466), 80, 15); r=1, method=:invalid)
        @test_throws ArgumentError test_panic(randn(Random.Xoshiro(1467), 80, 15); r=0)
        @test_throws ArgumentError test_panic(randn(Random.Xoshiro(1468), 80, 15); r=100)

        # Show: reject, fail-to-reject, individual, multi-factor
        X_stat = randn(Random.Xoshiro(5010), 100, 20)
        s1 = sprint(show, test_panic(X_stat; r=1, method=:pooled))
        @test occursin("PANIC", s1) && occursin("Bai-Ng", s1) && occursin("Factor", s1) && occursin("Pooled", s1)

        X_ur = cumsum(randn(Random.Xoshiro(5011), 100, 20), dims=1)
        @test occursin("PANIC", sprint(show, test_panic(X_ur; r=1, method=:pooled)))
        @test occursin("Individual", sprint(show, test_panic(X_stat; r=1, method=:individual)))

        s4 = sprint(show, test_panic(X_stat; r=3, method=:pooled))
        @test occursin("Factor 1", s4) && occursin("Factor 2", s4) && occursin("Factor 3", s4)

        # _panel_to_matrix (balanced & unbalanced)
        rng = Random.Xoshiro(5020)
        df_b = DataFrame(group=repeat(1:5, inner=20), time=repeat(1:20, 5), y=randn(rng, 100))
        Xb = MacroEconometricModels._panel_to_matrix(xtset(df_b, :group, :time))
        @test size(Xb) == (20, 5) && !any(isnan, Xb)

        df_u = DataFrame(
            group=vcat(repeat(1:3, inner=20), repeat([4], 15)),
            time=vcat(repeat(1:20, 3), collect(1:15)),
            y=randn(rng, 75),
        )
        Xu = MacroEconometricModels._panel_to_matrix(xtset(df_u, :group, :time))
        @test size(Xu) == (15, 4) && !any(isnan, Xu)

        # RP-H11: _panel_to_matrix aligns strictly by calendar time_id intersection (staggered entry)
        df_stag = DataFrame(
            group=vcat(fill(1, 50), fill(2, 40)),
            time=vcat(collect(1:50), collect(11:50)),
            y=vcat(Float64.(1:50), Float64.(11:50)),
            x2=vcat(Float64.(101:150), Float64.(111:150)),
        )
        pd_stag = xtset(df_stag, :group, :time)
        Xs = MacroEconometricModels._panel_to_matrix(pd_stag)
        @test size(Xs) == (40, 2)
        @test Xs[1, :] == [11.0, 11.0]
        @test Xs[end, :] == [50.0, 50.0]
        # Optional var selector extracts the chosen column aligned by time_id
        Xs2 = MacroEconometricModels._panel_to_matrix(pd_stag; var=:x2)
        @test Xs2[1, :] == [111.0, 111.0] && Xs2[end, :] == [150.0, 150.0]
    end

    # =========================================================================
    # Pesaran (2007) CIPS
    # =========================================================================

    @testset "Pesaran CIPS" begin
        rng = Random.Xoshiro(6001)
        X = randn(rng, 60, 15)

        for det in (:none, :constant, :trend)
            r = test_pesaran_cips(X; lags=1, trend=det)
            @test r isa PesaranCIPSResult{Float64}
            @test r.deterministic == det && r.lags == 1 && r.nobs == 60 && r.n_units == 15
            @test 0.0 <= r.pvalue <= 1.0 && length(r.individual_cadf_stats) == 15
            @test haskey(r.critical_values, 1) && haskey(r.critical_values, 5) && haskey(r.critical_values, 10)
        end

        # Auto lags & Float64 fallback
        r_auto = test_pesaran_cips(randn(Random.Xoshiro(6002), 60, 15); lags=:auto, trend=:constant)
        @test r_auto.lags == max(1, floor(Int, 60^(1/3)))

        X_int = round.(Int, randn(Random.Xoshiro(6003), 60, 15) .* 10)
        @test test_pesaran_cips(X_int; lags=1) isa PesaranCIPSResult{Float64}

        # PanelData dispatch
        rng = Random.Xoshiro(6004)
        df = DataFrame(group=repeat(1:10, inner=30), time=repeat(1:30, 10), y=randn(rng, 300))
        r_pd = test_pesaran_cips(xtset(df, :group, :time); lags=1, trend=:constant)
        @test r_pd isa PesaranCIPSResult{Float64} && r_pd.n_units == 10

        # Error handling (including RP-H16 DoF guard for large lags relative to T)
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1469), 5, 3); lags=1)
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1470), 50, 10); trend=:invalid)
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1471), 20, 10); lags=8, trend=:trend)
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1472), 40, 10); lags=-1)

        # RP-H16: Pesaran (2007) asymmetric truncation bounds [-K1, K2] & bilinear CV interpolation
        cv_10_50 = MacroEconometricModels.PESARAN_CIPS_CV[:constant][(10, 50)][5]
        cv_20_50 = MacroEconometricModels.PESARAN_CIPS_CV[:constant][(20, 50)][5]
        cv_15, _ = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-2.0, 15, 50, :constant, Float64)
        cv_16, _ = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-2.0, 16, 50, :constant, Float64)
        @test cv_15[5] ≈ 0.5 * (cv_10_50 + cv_20_50) atol=1e-12
        @test cv_16[5] ≈ 0.4 * cv_10_50 + 0.6 * cv_20_50 atol=1e-12
        # Smooth variation across N=15 -> N=16 (no nearest-neighbor step jump)
        @test abs(cv_16[5] - cv_15[5]) ≈ 0.1 * abs(cv_20_50 - cv_10_50) atol=1e-12

        # _pesaran_cips_critical_values_and_pvalue: exact anchors & smooth probit tails
        cv_dict = MacroEconometricModels.PESARAN_CIPS_CV[:constant][(20, 30)]
        cv1, cv5, cv10 = Float64(cv_dict[1]), Float64(cv_dict[5]), Float64(cv_dict[10])
        _, p_at1  = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv1,  20, 30, :constant, Float64)
        _, p_at5  = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv5,  20, 30, :constant, Float64)
        _, p_at10 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv10, 20, 30, :constant, Float64)
        @test p_at1  ≈ 0.01 atol=1e-10
        @test p_at5  ≈ 0.05 atol=1e-10
        @test p_at10 ≈ 0.10 atol=1e-10

        _, p1 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv1 - 1.0, 20, 30, :constant, Float64)
        _, p1_far = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv1 - 2.0, 20, 30, :constant, Float64)
        @test 0.0 < p1_far < p1 < 0.01
        _, p2 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue((cv1 + cv5) / 2, 20, 30, :constant, Float64)
        @test 0.01 < p2 < 0.05
        _, p3 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue((cv5 + cv10) / 2, 20, 30, :constant, Float64)
        @test 0.05 < p3 < 0.10
        _, p4 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(0.0, 20, 30, :constant, Float64)
        @test p4 > 0.95 && p4 <= 1.0
        for det in (:trend, :none)
            _, p_d = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-5.0, 20, 30, det, Float64)
            @test 0.0 <= p_d < 0.01
        end
        _, p_nn = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-5.0, 25, 45, :constant, Float64)
        @test 0.0 <= p_nn < 0.01

        # Show
        X_stat = randn(Random.Xoshiro(6010), 60, 15)
        s1 = sprint(show, test_pesaran_cips(X_stat; lags=1, trend=:constant))
        @test occursin("Pesaran", s1) && occursin("CIPS", s1) && occursin("Critical Values", s1) && occursin("Constant", s1)
        s2 = sprint(show, test_pesaran_cips(X_stat; lags=1, trend=:trend))
        @test occursin("Constant + Trend", s2) || occursin("Trend", s2)
        @test occursin("None", sprint(show, test_pesaran_cips(X_stat; lags=1, trend=:none)))
        X_ur = cumsum(randn(Random.Xoshiro(6011), 60, 15), dims=1)
        @test occursin("Pesaran", sprint(show, test_pesaran_cips(X_ur; lags=1, trend=:constant)))
    end

    # =========================================================================
    # panel_unit_root_summary
    # =========================================================================

    @testset "panel_unit_root_summary" begin
        X = randn(Random.Xoshiro(7001), 80, 15)
        io = IOBuffer()
        panel_unit_root_summary(io, X; r=1, lags=1)
        s = String(take!(io))
        @test occursin("Panel Unit Root Test Battery", s)
        @test occursin("PANIC", s) || occursin("panic", s) || occursin("Bai-Ng", s)
        @test occursin("Pesaran", s) || occursin("CIPS", s)
        @test occursin("Moon-Perron", s) || occursin("Moon", s)

        io2 = IOBuffer()
        panel_unit_root_summary(io2, randn(Random.Xoshiro(7003), 80, 15); r=:auto, lags=:auto)
        @test occursin("Panel Unit Root", String(take!(io2)))

        rng = Random.Xoshiro(7004)
        df = DataFrame(group=repeat(1:8, inner=25), time=repeat(1:25, 8), y=randn(rng, 200))
        pd = xtset(df, :group, :time)
        io3 = IOBuffer()
        panel_unit_root_summary(io3, MacroEconometricModels._panel_to_matrix(pd); r=1, lags=1)
        @test occursin("Panel Unit Root", String(take!(io3)))
        @test panel_unit_root_summary(pd; r=1, lags=1) isa PanelUnitRootSummary
    end
end
