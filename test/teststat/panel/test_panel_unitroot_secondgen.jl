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
        @test size(Xu, 2) == 4 && size(Xu, 1) <= 20 && !any(isnan, Xu)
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

        # Error handling
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1469), 5, 3); lags=1)
        @test_throws ArgumentError test_pesaran_cips(randn(Random.Xoshiro(1470), 50, 10); trend=:invalid)

        # _nearest_val
        vals = [10, 20, 30, 50, 100]
        @test MacroEconometricModels._nearest_val(10, vals) == 10
        @test MacroEconometricModels._nearest_val(15, vals) == 10
        @test MacroEconometricModels._nearest_val(16, vals) == 20
        @test MacroEconometricModels._nearest_val(100, vals) == 100
        @test MacroEconometricModels._nearest_val(75, vals) == 50
        @test MacroEconometricModels._nearest_val(76, vals) == 100
        @test MacroEconometricModels._nearest_val(1, vals) == 10
        @test MacroEconometricModels._nearest_val(200, vals) == 100

        # _pesaran_cips_critical_values_and_pvalue: all 4 branches
        cv_dict = MacroEconometricModels.PESARAN_CIPS_CV[:constant][(20, 30)]
        cv1, cv5, cv10 = Float64(cv_dict[1]), Float64(cv_dict[5]), Float64(cv_dict[10])
        _, p1 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(cv1 - 1.0, 20, 30, :constant, Float64)
        @test p1 == 0.001
        _, p2 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue((cv1 + cv5) / 2, 20, 30, :constant, Float64)
        @test 0.01 < p2 < 0.05
        _, p3 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue((cv5 + cv10) / 2, 20, 30, :constant, Float64)
        @test 0.05 < p3 < 0.10
        _, p4 = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(0.0, 20, 30, :constant, Float64)
        @test 0.10 < p4 <= 1.0
        for det in (:trend, :none)
            _, p_d = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-5.0, 20, 30, det, Float64)
            @test p_d == 0.001
        end
        _, p_nn = MacroEconometricModels._pesaran_cips_critical_values_and_pvalue(-5.0, 25, 45, :constant, Float64)
        @test p_nn == 0.001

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
