# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using DelimitedFiles
using LinearAlgebra
using MacroEconometricModels
using Random
using StatsAPI
using Tables
using Test


@testset "Tables.jl — Tests Battery & Data Containers" begin
    # ── Test battery, single-hypothesis rows (#860) ─────────────────────────────
    @testset "DataFrame(unit-root tests) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(26)
        y = randn(rng, 200)
        ur_cases = (
            (test_adf(y), "ADF"),
            (test_kpss(y), "KPSS"),
            (test_pp(y), "Phillips-Perron"),
        )
        for (res, label) in ur_cases
            df = DataFrame(res)
            @test names(df) == [
                "test", "statistic", "p_value", "decision",
                "cv_1pct", "cv_5pct", "cv_10pct",
            ]
            @test df.test == [label]
            @test all(isfinite, [df.cv_1pct[1], df.cv_5pct[1], df.cv_10pct[1]])
            @test df.decision[1] in ("reject", "fail to reject")
        end
        za = MEM.ZAResult{Float64}(-4.5, 0.04, 50, 0.5, :both,
            Dict(1 => -5.0, 5 => -4.4, 10 => -4.1), 2, 100)
        dz = DataFrame(za)
        @test dz.decision == ["reject"]                     # -4.5 < -4.4 (left)
        @test (dz.break_index, dz.break_fraction) == ([50], [0.5])
        aw = MEM.AndrewsResult{Float64}(15.0, 0.01, 60, 0.6, :supwald,
            Dict(1 => 20.0, 5 => 15.5, 10 => 13.0), [1.0, 2.0], 0.15, 100, 3)
        da = DataFrame(aw)
        @test da.test == ["Andrews supwald"]
        @test da.decision == ["reject"]                     # p-based, like show()
        @test all(isfinite, [da.cv_1pct[1], da.cv_5pct[1], da.cv_10pct[1]])
        b2 = MEM.ADF2BreakResult{Float64}(-5.0, 0.02, 30, 70, 0.3, 0.7, 2, :level,
            Dict(1 => -5.5, 5 => -4.8, 10 => -4.5), 100)
        db2 = DataFrame(b2)
        @test db2.decision == ["reject"]
        @test (db2.break_1, db2.break_2) == ([30], [70])
        lm = MEM.LMUnitRootResult{Float64}(-3.0, 0.08, 1, [40], [0.4], 2, :constant,
            Dict(1 => -3.5, 5 => -2.8, 10 => -2.5), 100)
        dlm = DataFrame(lm)
        @test dlm.decision == ["reject"]                    # -3.0 < -2.8
        @test ismissing(dlm.break_2[1])                     # one break: padded
        fb = MEM.FactorBreakResult{Float64}(
            -2.0, 0.03, nothing, :han_inoue, 2, 100, 10, nothing, nothing)
        dfb = DataFrame(fb)
        @test dfb.test == ["Factor break han_inoue"]
        @test ismissing(dfb.break_index[1])
        ers = MEM.ERSResult{Float64}(
            2.5, 0.03, :constant, Dict(1 => 1.9, 5 => 2.9, 10 => 3.9), 100)
        @test DataFrame(ers).decision == ["reject"]         # 2.5 < 2.9 (left)
    end

    @testset "DataFrame(panel unit-root tests) (#860)" begin
        MEM = MacroEconometricModels
        llc = MEM.LLCResult{Float64}(
            -2.0, 0.023, -1.5, -0.05, 1.1, 0.5, 1.0, 95.5, [1, 1], :constant, 100, 2)
        dll = DataFrame(llc)
        @test dll.test == ["Levin-Lin-Chu"]
        @test dll.cv_5pct ≈ [-1.645]                        # N(0,1) CVs, like show()
        @test dll.decision == ["reject"]
        ips = MEM.IPSResult{Float64}(
            -1.0, 0.16, -1.8, [-1.7, -1.9], 0.0, 1.0, [1, 1], :constant, 100, 2)
        @test DataFrame(ips).decision == ["fail to reject"]
        br = MEM.BreitungPanelResult{Float64}(-2.5, 0.006, 1, :constant, 100, 2)
        @test DataFrame(br).decision == ["reject"]
        ha = MEM.HadriResult{Float64}(2.0, 0.023, 5.0, 1.0, 2.0, false, :constant, 100, 2)
        dh = DataFrame(ha)
        @test dh.cv_5pct ≈ [1.645]                          # right-tailed
        @test dh.decision == ["reject"]
        cips = MEM.PesaranCIPSResult{Float64}(-2.5, 0.01, [-2.4, -2.6],
            Dict(1 => -2.6, 5 => -2.2, 10 => -2.0), 1, :constant, 100, 2)
        dc = DataFrame(cips)
        @test dc.test == ["Pesaran CIPS"]
        @test dc.statistic == [-2.5]
        @test dc.decision == ["reject"]
    end

    @testset "DataFrame(serial, causality, model comparison) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(27)
        y = randn(rng, 200)
        @test DataFrame(test_ljung_box(y)).test == ["Ljung-Box"]
        @test DataFrame(test_box_pierce(y)).test == ["Box-Pierce"]
        @test DataFrame(test_durbin_watson(y)).test == ["Durbin-Watson"]
        @test DataFrame(test_fisher(y)).test == ["Fisher periodicity"]
        @test isfinite(DataFrame(test_fisher(y)).peak_freq[1])
        @test DataFrame(test_bartlett_white_noise(y)).test == ["Bartlett white noise"]
        vm = estimate_var(randn(rng, 60, 2), 1)
        g = test_granger(vm, 1, 2)
        dg = DataFrame(g)
        @test dg.cause == ["1"] && dg.effect == [2]
        lrt = MEM.LRTestResult{Float64}(5.0, 0.08, 2, -100.0, -97.5, 3, 5, 100, 100)
        @test DataFrame(lrt).decision == ["fail to reject"]
        lmt = MEM.LMTestResult{Float64}(7.0, 0.03, 2, 100, 2.6)
        @test DataFrame(lmt).decision == ["reject"]
    end

    @testset "DataFrame(cointegration stability tests) (#860)" begin
        MEM = MacroEconometricModels
        eg = MEM.EngleGrangerResult{Float64}(-3.5, 0.02, 2, :constant, 1, 2, 100)
        @test DataFrame(eg).decision == ["reject"]
        hi = MEM.HansenInstabilityResult{Float64}(0.8, 0.01, :constant, :none, 3, 1, 100)
        @test DataFrame(hi).test == ["Hansen instability"]
        pa = MEM.ParkAddedResult{Float64}(9.0, 0.03, 2, 1, :constant, :constant, 1, 100)
        @test DataFrame(pa).decision == ["reject"]
    end

    @testset "DataFrame(test-battery singles) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(28)
        bub = MEM.BubbleResult{Float64}(
            :gsadf, 2.5, 0.01, Dict(1 => 2.0, 5 => 1.5, 10 => 1.2),
            [1.0, 2.0], [1.0, 1.5], [1, 2], [(5, 9)], 0.1, 1, :mc, 2000, 100)
        db = DataFrame(bub)
        @test db.test == ["GSADF"]
        @test db.decision == ["reject"]                     # 2.5 > 1.5 (right)
        ed = MEM.EDFTestResult{Float64}(:ad, :normal, :estimate, 1.2, 1.1, 0.04, 100,
            [0.0, 1.0], Dict(1 => 1.5, 5 => 1.0, 10 => 0.8), "case A")
        de = DataFrame(ed)
        @test de.decision == ["reject"]                     # p-based
        @test de.raw_statistic == [1.1]
        ed2 = MEM.EDFTestResult{Float64}(:ks, :normal, :specified, 0.5, 0.5, NaN, 100,
            Float64[], Dict{Int,Float64}(), "case B")
        de2 = DataFrame(ed2)
        @test ismissing(de2.p_value[1]) &&
            ismissing(de2.decision[1]) &&
            ismissing(de2.cv_5pct[1])
        y = randn(rng, 100)
        g = vcat(fill(1, 50), fill(2, 50))
        @test DataFrame(test_equality(y, g; test=:t)).test == ["Two-Sample t-Test (pooled)"]
        @test DataFrame(test_cor(y, randn(rng, 100))).test == ["Correlation (Pearson)"]
        @test isfinite(DataFrame(test_cor(y, randn(rng, 100))).ci_lower[1])
        X = hcat(ones(100), randn(rng, 100, 2))
        w = test_white(randn(rng, 100), X)
        dw = DataFrame(w)
        @test dw.aux_r2[1] >= 0.0
        dm = test_diebold_mariano(randn(rng, 100), randn(rng, 100))
        dd = DataFrame(dm)
        @test dd.test == ["Diebold-Mariano"]
        @test isfinite(dd.dbar[1]) && isfinite(dd.lrvar[1])
        pt = MEM.PanelTestResult{Float64}("Hausman test", 12.0, 0.01, 3, "reject RE")
        @test DataFrame(pt).decision == ["reject"]
        pv = MEM.PVARTestResult{Float64}("Hansen J-test", 5.0, 0.2, 4, 10, 6)
        @test DataFrame(pv).decision == ["fail to reject"]
        nt = MEM.NormalityTestResult{Float64}(
            :jarque_bera, 8.0, 0.02, 2, 3, 200, nothing, nothing)
        @test endswith(DataFrame(nt).test[1], "(multivariate)")
        cw = MEM.ClarkWestResult{Float64}(1.8, 0.036, 0.05, 0.001, 1, :greater, 200)
        dcw = DataFrame(cw)
        @test dcw.decision == ["reject"] && dcw.fbar == [0.05]
        fe = MEM.ForecastEncompassingResult{Float64}(
            0.7, 0.3, 0.1, 3.0, 0.003, 2, :bartlett, 200)
        dfe = DataFrame(fe)
        @test dfe.statistic == [3.0] && dfe.b1 == [0.7]
    end

    # ── Test battery, multi-hypothesis rows (#860) ──────────────────────────────
    @testset "DataFrame(named panel-cointegration tests) (#860)" begin
        MEM = MacroEconometricModels
        kao = MEM.KaoResult{Float64}(["DFrho", "ADF"], [-1.0, -2.0], [0.16, 0.02],
            -0.05, -1.0, -2.0, 1.0, 1.2, 1, 2, 1, 100, 5)
        dk = DataFrame(kao)
        @test dk.test == ["Kao DFrho", "Kao ADF"]
        @test dk.decision == ["fail to reject", "reject"]
        ped = MEM.PedroniResult{Float64}(["panel-v", "panel-ADF"], [1.5, -2.0], [1.8, -2.5],
            [0.04, 0.006], [0.0, 0.0], [1.0, 1.0], :constant, 1, 3, 1, 100, 5)
        dp = DataFrame(ped)
        @test dp.raw ≈ [1.5, -2.0]
        @test dp.decision == ["reject", "reject"]
        wes = MEM.WesterlundResult{Float64}(
            ["Gt", "Pt"], [0.0, 0.0], [-2.0, -1.0], [0.02, 0.16],
            [0.03, 0.2], :constant, 1, 1, 1, 3, 100, 1, 100, 5)
        dw = DataFrame(wes)
        @test dw.bootstrap_p ≈ [0.03, 0.2]
        wes0 = MEM.WesterlundResult{Float64}(
            ["Gt", "Pt"], [0.0, 0.0], [-2.0, -1.0], [0.02, 0.16],
            Float64[], :constant, 1, 1, 1, 3, 0, 1, 100, 5)
        @test all(ismissing, DataFrame(wes0).bootstrap_p)
    end

    @testset "DataFrame(small multi-stat tests) (#860)" begin
        MEM = MacroEconometricModels
        fp = MEM.FisherPanelResult{Float64}(25.0, 0.01, 25.0, 0.01, -2.0, 0.02, -1.5, 0.07,
            3.0, 0.001, [0.1, 0.2], :adf, :mw, 100, 2)
        dfp = DataFrame(fp)
        @test dfp.test == ["P (Maddala-Wu)", "Z (Choi)", "L* (Choi)", "Pm (Choi)"]
        @test dfp.decision == ["reject", "reject", "fail to reject", "reject"]
        mp = MEM.MoonPerronResult{Float64}(-2.5, -1.0, 0.006, 0.16, 2, 100, 5)
        @test DataFrame(mp).decision == ["reject", "fail to reject"]
        po = MEM.PhillipsOuliarisResult{Float64}(
            -3.0, 0.02, -15.0, 0.08, :constant, :bartlett, 3.0, 1, 2, 100)
        dpo = DataFrame(po)
        @test dpo.test == ["Phillips-Ouliaris Zt", "Phillips-Ouliaris Za"]
        @test dpo.decision == ["reject", "fail to reject"]
        dh = MEM.DumitrescuHurlinResult{Float64}(
            4.0, 2.5, 0.006, 2.0, 0.023, [4.0, 4.0], 1, 2,
            100, 0, 0, 1, NaN, :x, :y)
        ddh = DataFrame(dh)
        @test ddh.Wbar == [4.0, 4.0]
        @test all(ismissing, ddh.boot_p)
        @test ddh.cause == ["x", "x"] && ddh.effect == ["y", "y"]
        mz = MEM.MincerZarnowitzResult{Float64}(
            0.1, 0.95, [0.05, 0.03], 8.0, 0.018, 4.0, 0.02, 2, :bartlett, 100)
        dmz = DataFrame(mz)
        @test dmz.test == ["Mincer-Zarnowitz Wald", "Mincer-Zarnowitz F"]
        @test dmz.a == [0.1, 0.1] && dmz.se_b ≈ [0.03, 0.03]
    end

    @testset "DataFrame(Fourier/GH/Ng-Perron/DF-GLS) (#860)" begin
        MEM = MacroEconometricModels
        fa = MEM.FourierADFResult{Float64}(-4.0, 0.01, 1, 8.0, 0.001, 2, :constant,
            Dict(1 => -4.5, 5 => -3.8, 10 => -3.4),
            Dict(1 => 9.0, 5 => 7.0, 10 => 5.8), 100)
        dfa = DataFrame(fa)
        @test dfa.test == ["Fourier ADF", "Fourier ADF F"]
        @test dfa.decision == ["reject", "reject"]          # -4.0 < -3.8; 8.0 > 7.0
        @test dfa.frequency == [1, 1]
        fk = MEM.FourierKPSSResult{Float64}(0.2, 0.02, 1, 3.0, 0.2, :constant,
            Dict(1 => 0.25, 5 => 0.15, 10 => 0.1),
            Dict(1 => 9.0, 5 => 7.0, 10 => 5.8), 4, 100)
        dfk = DataFrame(fk)
        @test dfk.decision == ["reject", "fail to reject"]  # 0.2 > 0.15; 3.0 < 7.0
        gh = MEM.GregoryHansenResult{Float64}(-5.0, 0.01, -4.5, 0.02, -40.0, 0.03,
            30, 32, 31, :C, 1,
            Dict(1 => -5.5, 5 => -4.8, 10 => -4.5),
            Dict(1 => -45.0, 5 => -38.0, 10 => -33.0), 100)
        dgh = DataFrame(gh)
        @test dgh.test ==
            ["Gregory-Hansen ADF*", "Gregory-Hansen Zt*", "Gregory-Hansen Za*"]
        @test dgh.decision == ["reject", "fail to reject", "reject"]
        @test dgh.break_index == [30, 32, 31]
        @test dgh.cv_5pct[2] ≈ -4.8                            # Zt* shares ADF CVs
        npcv = Dict(:MZa => Dict(1 => -13.8, 5 => -8.1, 10 => -5.7),
            :MZt => Dict(1 => -2.58, 5 => -1.98, 10 => -1.62),
            :MSB => Dict(1 => 0.174, 5 => 0.233, 10 => 0.275),
            :MPT => Dict(1 => 1.78, 5 => 3.17, 10 => 4.45))
        ng = MEM.NgPerronResult{Float64}(-10.0, -2.2, 0.2, 2.5, :constant, npcv, 100)
        dng = DataFrame(ng)
        @test dng.test ==
            ["Ng-Perron MZa", "Ng-Perron MZt", "Ng-Perron MSB", "Ng-Perron MPT"]
        @test all(p -> !ismissing(p) && isfinite(p) && 0.0 <= p <= 1.0, dng.p_value)
        @test dng.p_value[1] < 0.05  # -10.0 < -8.1 (MZa left-tail)
        @test dng.p_value[2] < 0.05  # -2.2 < -1.98 (MZt left-tail)
        @test dng.p_value[3] < 0.05  # 0.2 < 0.233 (MSB left-tail)
        @test dng.p_value[4] < 0.05  # 2.5 < 3.17 (MPT left-tail)
        @test dng.decision == ["reject", "reject", "reject", "reject"]
        dg = MEM.DFGLSResult{Float64}(
            -2.5, 0.01, 2.0, 0.02, -10.0, -2.2, 0.2, 2.5, 2, :constant,
            Dict(1 => -2.6, 5 => -1.9, 10 => -1.6),
            Dict(1 => 1.9, 5 => 2.9, 10 => 3.9), npcv, 100)
        ddg = DataFrame(dg)
        @test nrow(ddg) == 6
        @test ddg.test[1:2] == ["DF-GLS τ", "ERS Pt"]
        @test ddg.decision[1:2] == ["reject", "reject"]        # -2.5 < -1.9; 2.0 < 2.9
        @test all(p -> !ismissing(p) && isfinite(p) && 0.0 <= p <= 1.0, ddg.p_value[3:6])
        @test all(p -> p < 0.05, ddg.p_value[3:6])
    end

    @testset "DataFrame(Johansen/Fisher-Johansen/PANIC/HEGY) (#860)" begin
        MEM = MacroEconometricModels
        jo = MEM.JohansenResult{Float64}(
            [20.0, 3.0], [0.01, 0.4], [17.0, 3.0], [0.02, 0.4], 1,
            Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 2, 2), [0.5, 0.05],
            [9.0 12.0 15.0; 2.0 3.0 4.0], [8.0 11.0 14.0; 2.0 3.0 4.0], :constant, 2, 100)
        dj = DataFrame(jo)
        @test dj.test == ["Johansen trace (rank ≤ 0)", "Johansen max (rank = 0)",
            "Johansen trace (rank ≤ 1)", "Johansen max (rank = 1)"]
        @test dj.decision == ["reject", "reject", "fail to reject", "fail to reject"]
        @test dj.rank == [0, 0, 1, 1] && dj.kind == ["trace", "max", "trace", "max"]
        @test dj.cv_5pct[1] ≈ 12.0
        fj = MEM.FisherJohansenResult{Float64}(
            [0, 1], [25.0, 8.0], [0.001, 0.3], [20.0, 8.0],
            [0.005, 0.3], [0.01 0.2; 0.05 0.4], [0.02 0.25; 0.06 0.45],
            :mw, :constant, 1, 1, 3, 2)
        dfj = DataFrame(fj)
        @test nrow(dfj) == 4
        @test dfj.decision == ["reject", "reject", "fail to reject", "fail to reject"]
        @test dfj.rank == [0, 0, 1, 1]
        pa = MEM.PANICResult{Float64}([-2.5, -1.0], [0.01, 0.3], -3.0, 0.001,
            [-2.0, -1.5], [0.05, 0.1], 2, :pooled, 100, 2)
        dpa = DataFrame(pa)
        @test dpa.test == ["PANIC factor 1", "PANIC factor 2", "PANIC pooled"]
        @test dpa.decision == ["reject", "fail to reject", "reject"]
        he = MEM.HEGYResult{Float64}(4, :const, 1, [0.1, 0.2, 0.3, 0.4], -3.0, -1.0,
            Dict(1 => -3.5, 5 => -2.9, 10 => -2.6), Dict(1 => -3.5, 5 => -2.9, 10 => -2.6),
            [pi / 2], [8.0], Dict(1 => 9.0, 5 => 6.5, 10 => 5.5), 7.0, 6.0, 100)
        dhe = DataFrame(he)
        @test dhe.test[1:2] == ["HEGY t(0)", "HEGY t(π)"]
        @test dhe.decision[1:2] == ["reject", "fail to reject"]
        @test dhe.decision[3] == "reject"                      # 8.0 > 6.5 (right)
        @test all(p -> !ismissing(p) && isfinite(p) && 0.0 <= p <= 1.0, dhe.p_value[1:3])
        @test dhe.p_value[1] < 0.05 && dhe.p_value[2] > 0.05 && dhe.p_value[3] < 0.05
        @test ismissing(dhe.p_value[4]) && ismissing(dhe.p_value[5])
        @test ismissing(dhe.decision[4]) && ismissing(dhe.decision[5])
    end

    @testset "DataFrame(VR/BDS/Bai-Perron) (#860)" begin
        MEM = MacroEconometricModels
        vr = MEM.VarianceRatioResult{Float64}([2, 4], [1.1, 0.9], [1.0, -0.8], [0.9, -0.7],
            [0.32, 0.42], [0.37, 0.48], 1.2, 0.5, 1.1, 0.55, :lomackinlay, true, false,
            Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
            0, :rademacher, 1, Float64[], NaN, 200)
        dv = DataFrame(vr)
        @test dv.test == ["VR Z(q=2)", "VR Z*(q=2)", "VR Z(q=4)", "VR Z*(q=4)",
            "Chow-Denning CD", "Chow-Denning CD*"]
        @test all(ismissing, dv.boot_p)
        @test dv.q[5] |> ismissing
        vrw = MEM.VarianceRatioResult{Float64}([2], [1.1], [1.0], [0.9], [0.32], [0.37],
            1.2, 0.5, 1.1, 0.55, :wright, true, true,
            [0.5], [0.6], [0.4], [0.6], [0.55], [0.7],
            0, :rademacher, 1, Float64[], NaN, 200)
        @test nrow(DataFrame(vrw)) == 2 + 3 + 2
        @test DataFrame(vrw).test[3:5] ==
            ["Wright R1(q=2)", "Wright R2(q=2)", "Wright S1(q=2)"]
        bds = MEM.BDSResult{Float64}([2, 3], [0.5, 1.0], [0.5, 1.0], 1.0,
            [1.0 2.0; 0.5 3.0], [0.3 0.04; 0.6 0.003], fill(NaN, 2, 2), ones(2, 2),
            500, false, 0, 1)
        dbds = DataFrame(bds)
        @test nrow(dbds) == 4
        @test dbds.decision == ["fail to reject", "reject", "fail to reject", "reject"]
        @test dbds.m == [2, 2, 3, 3] && dbds.eps == [0.5, 1.0, 0.5, 1.0]
        @test all(ismissing, dbds.boot_p)
        bp = MEM.BaiPerronResult{Float64}(
            1, [50], [(45, 55)], [[1.0], [2.0]], [[0.1], [0.1]],
            [12.0, 8.0], [0.001, 0.02], [5.0], [0.1], [100.0, 90.0, 92.0],
            [101.0, 92.0, 95.0], 0.15, 100, 0.95, nothing)
        dbp = DataFrame(bp)
        @test dbp.test ==
            ["Bai-Perron sup-F(1)", "Bai-Perron sup-F(2)", "Bai-Perron seq(2|1)"]
        @test dbp.decision == ["reject", "reject", "fail to reject"]
    end

    @testset "DataFrame(test suites and stability paths) (#860)" begin
        MEM = MacroEconometricModels
        rng = Xoshiro(29)
        U = randn(rng, 200, 3)
        suite = normality_summary(U)
        ds = DataFrame(suite)
        @test nrow(ds) == length(suite.results)
        @test ds.test == MEM._normality_test_label.(suite.results)
        @test all(in(("reject", "fail to reject")), skipmissing(ds.decision))
        llc = MEM.LLCResult{Float64}(
            -2.0, 0.023, -1.5, -0.05, 1.1, 0.5, 1.0, 95.5, [1, 1], :constant, 100, 2)
        had = MEM.HadriResult{Float64}(2.0, 0.023, 5.0, 1.0, 2.0, false, :constant, 100, 2)
        summ = MEM.PanelUnitRootSummary(
            nothing, nothing, nothing, llc, nothing, nothing, nothing, had, String[])
        dsum = DataFrame(summ)
        @test dsum.test == ["Levin-Lin-Chu", "Hadri"]
        @test dsum.decision == ["reject", "reject"]
        X = hcat(ones(80), randn(rng, 80, 2))
        m = estimate_reg(randn(rng, 80), X)
        cu = test_cusum(m)
        dcu = DataFrame(cu)
        @test names(dcu) == ["period", "kind", "stat", "upper", "lower", "breached"]
        @test dcu.period == cu.tindex
        @test dcu.breached ==
            [!(lo <= s <= up) for (s, lo, up) in zip(cu.stat_path, cu.lower, cu.upper)]
        @test cu.crossed == any(dcu.breached)
        vm = estimate_var(randn(rng, 80, 2), 1)
        st = stationarity_summary(vm)
        dst = DataFrame(st)
        @test nrow(dst) == length(st.eigenvalues)
        @test dst.modulus ≈ abs.(st.eigenvalues)
        @test dst.is_stationary == fill(st.is_stationary, nrow(dst))
        @test st.is_stationary == all(dst.modulus .< 1)
    end


    @testset "v1.1.0 Tables.istable, long_table & write_csv across all 48 structs" begin
        rng = Xoshiro(9910)
        v110_types = (
            QuantileFactorModel, QFMICResult, QuantileFactorGrid, QFMSpanningResult,
            QFMLoadingConstancyTest, QuantileFactorPanelModel, GrowthAtRiskResult,
            QuantileVARModel, QuantileImpulseResponse, QuantileFAVAR, VBQuantileFAVARPosterior,
            FHLZModel, OnatskiQTestResult, AhnHorensteinResult, OnatskiEDResult,
            CointegratedGDFM, BandPassGDFMResult, EurocoinResult, SpectralFEVDResult,
            TimeVaryingGDFM, GDFMNowcastResult,
            LMSSVARResult, SVARHypothesisTest, NonGaussianDiagnostics,
            LanneLuotoGMMResult, GMMMomentSelectionResult, SVARMAModel,
            FundamentalnessTestResult, SufficientInformationTestResult,
            ABCDSystem, InvertibilityResult, InnovationsRepresentation,
            ShockRecoverabilityResult, ObservableSearchResult, DSGEVARIRFAudit,
            DSGEVARPrior, DSGEVARLambdaProfile, DSGEVARPosterior,
            SteadyStateKalman, RationalInattentionProblem, SimsKalmanSolution,
            DynamicRISolution, RIEstimationResult, CGTestResult,
            MultiBlockRIProblem, MultiBlockRISolution, MWAttentionResult,
            RIDiscreteChoiceSolution, RIIIADiagnostic, RILogitModel,
        )
        for T in v110_types
            @test Tables.istable(T)
        end

        # Live fixtures from every series (all RNG separated onto its own line)
        sim_q = dgp_quantile_factors(rng; T=80, N=15)
        qfm = estimate_qfm(sim_q.X, 2, 0.25; cov_type=:none, n_starts=1, max_iter=30, seed=11)
        qfm_ic = select_qfm_factors(sim_q.X, 3, 0.25; n_starts=1, max_iter=30, seed=11)
        qfm_grid = estimate_qfm(sim_q.X, 2, [0.25, 0.5, 0.75]; n_starts=1, max_iter=30, seed=11)
        qfm_span = test_qfm_spanning(qfm_grid, sim_q.X)
        qfm_const = test_qfm_loading_constancy(qfm_grid, 0.25, 0.75; n_boot=5, seed=11)
        Y_qp = randn(rng, 12, 15)
        W_qp = randn(rng, 12, 15, 1)
        qpan = estimate_panel_qfm(Y_qp, W_qp, 1, 0.5; max_iter=15, seed=11)
        gar = growth_at_risk(qfm_grid, 1, 1; density=:normal, seed=11)

        Y_qv = randn(rng, 80, 2)
        qvar = estimate_qvar(Y_qv, 1, [0.25, 0.75]; cov_type=:asymptotic)
        qr = irf(qvar, 4; ci_method=:none)
        dq_fv = dgp_qfavar(rng; T=60, N=8, r=1, p=1)
        qfavar = estimate_qfavar(dq_fv.X_panel, 1:dq_fv.n_key, dq_fv.r, dq_fv.p, [0.5];
                                 method=:two_step, seed=11)
        vb_qfavar = estimate_qfavar(dq_fv.X_panel, 1:dq_fv.n_key, dq_fv.r, dq_fv.p, [0.5];
                                    method=:vb, vb_maxiter=10, n_draws=10, seed=11)

        sim_g = dgp_infinite_gdfm(rng; T=100, N=12, q=2)
        fhlz = estimate_gdfm_fhlz(sim_g.X, 2; p_max=2, n_perm=4, bandwidth=3, seed=11)
        on_q = test_onatski_q(sim_g.X, 1, 3)
        ah = ahn_horenstein(sim_g.X, 4)
        ed = onatski_ed(sim_g.X, 4)
        sim_i1 = dgp_infinite_gdfm(rng; T=100, N=12, q=2, n_permanent=1)
        cgdfm = estimate_gdfm_i1(sim_i1.X, 2; n_permanent=1, n_perm=4, p_max=2, irf_horizon=6, seed=11)
        gdfm_base = estimate_gdfm(sim_g.X, 2; r=3)
        bp = bandpass_gdfm(gdfm_base, (0.0, π / 4))
        eur = eurocoin_indicator(sim_g.X, vec(sim_g.X[:, 1]), 2; cutoff=π / 4, r=3)
        sdfm_g = estimate_structural_dfm(gdfm_base; method=:fglr, r=3, p=1, H=8)
        sf = fevd(sdfm_g; view=:spectral, include_idiosyncratic=true)
        tvg = estimate_tv_gdfm(sim_g.X, 2; n_grid=4)
        X_nan = copy(sim_g.X); X_nan[end, 1] = NaN
        nc = nowcast(gdfm_base, X_nan, 0)

        sim_svarma = dgp_ssvarma(rng; T=120, Phi=[0.35 0.0; 0.0 0.3], Theta=zeros(2, 2, 0),
                                 C=[1.0 0.2; -0.15 0.9], dist=:student_t, nu=5.0)
        var_ng = estimate_var(sim_svarma.Y, 1)
        lms = estimate_lms_svar(var_ng; distributions=[:student_t, :student_t],
                                method=:three_step, n_starts=1, max_iter=60, seed=11)
        ht = test_svar_hypothesis(lms, recursiveness_hypothesis(2); method=:wald)
        nd = diagnose_nongaussian_svar(lms; lags=2)
        gmm_res = estimate_lanne_luoto_gmm(sim_svarma.Y, 1; moment_selection=:msc_rmsc,
                                           n_starts=1, max_iter=60, seed=11)
        sel_res = gmm_res.selection
        sim_svarma2 = dgp_ssvarma(rng; T=120, Phi=[0.35 0.0; 0.0 0.3],
                                  Theta=[-0.4 0.0; 0.0 0.3], C=[1.0 0.2; -0.15 0.9],
                                  dist=:student_t, nu=5.0)
        ssv = estimate_svarma(sim_svarma2.Y, 1, 1; method=:gmm, seed=11)
        fund = test_fundamentalness(var_ng; max_lag=3, n_boot=19, seed=11)
        X_si = randn(rng, 120, 6)
        si_res = test_sufficient_information(var_ng, X_si; r_max=2, p_f=2)

        A_ab = [0.7 0.0; 0.0 0.5]; B_ab = [1.0 0.0; 0.0 1.0]
        C_ab = [1.0 0.3; 0.0 0.8]; D_ab = [1.0 0.1; 0.0 1.0]
        sys_ab = ABCDSystem(A_ab, B_ab, C_ab, D_ab)
        inv_res = check_invertibility(sys_ab)
        inn_res = innovations_representation(sys_ab)
        rec_res = shock_recoverability(sys_ab; max_lead=3)
        srch_res = search_invertible_observables(sys_ab, 2)
        aud_res = compare_dsge_svar_irf(sys_ab, 2, 6)
        Y_dv = randn(rng, 60, 2)
        dv_prior = dsge_var_prior(sys_ab, 1, 1.0, 59)
        dv_prof = select_dsge_var_lambda(sys_ab, Y_dv, 1; lambda_grid=[0.5, 2.0, Inf])
        dv_post = estimate_dsge_var(sys_ab, Y_dv, 1; lambda=1.0, n_draws=20, seed=11)

        A_ri = [0.85;;]; B_ri = [1.0;;]; H_ri = [1.0;;]
        prob_ri = RationalInattentionProblem(A_ri, B_ri, H_ri; capacity=1.0)
        sol_ri = solve_ri_kalman(prob_ri)
        ssk_ri = SteadyStateKalman(sol_ri.Sigma_prior, sol_ri.Sigma_post, sol_ri.K_gain,
                                   A_ri - sol_ri.K_gain * [1.0;;], ComplexF64[0.3 + 0.0im])
        d_ri = solve_ri_transition(prob_ri, [2.0;;]; n_periods=4)
        U_ri = randn(rng, 2, 4) # S > J regression test (Bug 4a)
        dc_ri = solve_ri_discrete(U_ri, [0.25, 0.25, 0.25, 0.25]; omega=1.0)
        iia_ri = test_ri_iia([1.0 0.0; 0.0 1.0], [0.5, 0.5], [1.0, 0.0]; omega=0.8)
        bp_ri = randn(rng, 2, 2, 2)
        m_ri = estimate_ri_logit([1, 2, 1, 2], bp_ri, [1, 1, 2, 2])
        f_now = randn(rng, 50)
        f_lag = vcat(0.0, f_now[1:end-1])
        noise_cg = randn(rng, 50)
        real_cg = f_now .+ 0.5 .* noise_cg
        cg_ri = test_coibion_gorodnichenko(real_cg, f_now, f_lag)
        # Bug 6b: CGTestResult table p_value uses TDist(n_obs - 2)
        df_cg = DataFrame(cg_ri)
        t_alpha_cg = cg_ri.alpha / cg_ri.se_alpha
        @test isapprox(
            df_cg.p_value[1],
            2 * MacroEconometricModels.Distributions.ccdf(
                MacroEconometricModels.Distributions.TDist(cg_ri.n_obs - 2),
                abs(t_alpha_cg),
            );
            atol=1e-12,
        )
        agg_mw = RationalInattentionProblem(reshape([0.9], 1, 1), reshape([1.0], 1, 1), reshape([1.0], 1, 1); omega=0.2)
        idio_mw = RationalInattentionProblem(reshape([0.7], 1, 1), reshape([1.5], 1, 1), reshape([1.0], 1, 1); omega=0.2)
        mw_ri = solve_mw_attention(agg_mw, idio_mw; capacity=1.5, strategic_complementarity=0.0, horizon=6)
        sim_rie = simulate(sol_ri, 50; rng=rng)
        rie_ri = estimate_ri(prob_ri, sim_rie.actions; method=:mle, estimate_param=:capacity)

        samples = (
            qfm, qfm_ic, qfm_grid, qfm_span, qfm_const, qpan, gar, qvar, qr, qfavar, vb_qfavar,
            fhlz, on_q, ah, ed, cgdfm, bp, eur, sf, tvg, nc,
            lms, ht, nd, gmm_res, sel_res, ssv, fund, si_res,
            sys_ab, inv_res, inn_res, rec_res, srch_res, aud_res, dv_prior, dv_prof, dv_post,
            ssk_ri, prob_ri, sol_ri, d_ri, rie_ri, cg_ri, mw_ri, dc_ri, iia_ri, m_ri,
        )
        for obj in samples
            @test Tables.istable(typeof(obj))
            df = DataFrame(obj)
            @test df isa DataFrame
            @test ncol(df) >= 2
            p = tempname() * ".csv"
            @test write_csv(obj, p) == p
            @test isfile(p) && filesize(p) > 0
        end

        for lobj in (qr, qfm, qfm_grid, gar, qfavar, vb_qfavar, fhlz, cgdfm, bp, sf, tvg, aud_res, rec_res, d_ri, dc_ri)
            ldf = long_table(lobj)
            @test ldf isa DataFrame
            @test nrow(ldf) >= 1
        end
        # API-06 (#1028): GrowthAtRiskResult uses :time (not :period), QuantileImpulseResponse uses 0-based horizons
        df_gar = long_table(gar)
        @test "time" in names(df_gar)
        @test !("period" in names(df_gar))
        @test minimum(long_table(qr).horizon) == 0
    end

    # =========================================================================
    # INFRA-03 (#1010): Data Containers, O(1) Schema, Expanded Models, RFC-4180
    # =========================================================================
    @testset "INFRA-03: Data containers Tables.jl round-trip & rowaccess" begin
        rng = Xoshiro(10101)
        # 1. TimeSeriesData without dates
        mat = randn(rng, 12, 2)
        ts0 = TimeSeriesData(mat; varnames=["GDP", "CPI"])
        @test Tables.istable(ts0)
        @test Tables.columnaccess(typeof(ts0))
        @test Tables.rowaccess(typeof(ts0))
        @test Tables.schema(ts0) == Tables.Schema((:GDP, :CPI), (Float64, Float64))
        df_ts0 = DataFrame(ts0)
        @test names(df_ts0) == ["GDP", "CPI"]
        @test TimeSeriesData(df_ts0).data == mat
        @test length(collect(Tables.rows(ts0))) == 12

        # 2. TimeSeriesData with typed Date
        dts = collect(Date(2020, 1, 1):Month(3):Date(2022, 10, 1))
        ts1 = TimeSeriesData(mat; varnames=["GDP", "CPI"], dates=dts)
        @test Tables.schema(ts1) == Tables.Schema((:date, :GDP, :CPI), (Date, Float64, Float64))
        df_ts1 = DataFrame(ts1)
        @test names(df_ts1) == ["date", "GDP", "CPI"]
        ts1_rt = TimeSeriesData(df_ts1)
        @test dates(ts1_rt) == dts
        @test ts1_rt.data == mat

        # 3. CrossSectionData
        cs = CrossSectionData(mat; varnames=["y", "x"])
        @test Tables.istable(cs) && Tables.rowaccess(typeof(cs))
        @test Tables.schema(cs) == Tables.Schema((:y, :x), (Float64, Float64))
        df_cs = DataFrame(cs)
        @test names(df_cs) == ["y", "x"]
        @test CrossSectionData(df_cs).data == mat

        # 4. PanelData (with time_labels & cohort)
        df_p = DataFrame(
            firm=repeat(["A", "B"]; inner=4),
            qdate=repeat(dts[1:4], 2),
            cohort=repeat([2, 0]; inner=4),
            x=randn(rng, 8),
        )
        pd = xtset(df_p, :firm, :qdate; cohort=:cohort)
        @test Tables.istable(pd) && Tables.rowaccess(typeof(pd))
        @test Tables.schema(pd) == Tables.Schema((:group, :time, :cohort, :x), (String, Date, Int, Float64))
        df_pd = DataFrame(pd)
        @test names(df_pd) == ["group", "time", "cohort", "x"]
        pd_rt = xtset(df_pd, :group, :time; cohort=:cohort)
        @test time_labels(pd_rt) == time_labels(pd)
        @test pd_rt.data == pd.data

        # 5. IOData
        io_d = load_example(:wiot)
        @test Tables.istable(io_d) && Tables.rowaccess(typeof(io_d))
        @test Tables.schema(io_d) !== nothing
        df_io = DataFrame(io_d)
        @test names(df_io) == ["sector", "intermediate_sales", "final_demand",
                               "intermediate_purchases", "value_added", "gross_output"]
        @test df_io.gross_output ≈ io_d.x

        # 6. DataSummary & DataDiagnostic
        ds = describe_data(ts0)
        dd = diagnose(ts0)
        @test Tables.istable(ds) && Tables.rowaccess(typeof(ds))
        @test Tables.istable(dd) && Tables.rowaccess(typeof(dd))
        @test nrow(DataFrame(ds)) == 2
        @test nrow(DataFrame(dd)) == 2
    end

    @testset "INFRA-03: O(1) Tables.schema on VARModel & newly wired v2 result types" begin
        rng = Xoshiro(10102)
        Y = randn(rng, 100, 3)
        vm = estimate_var(Y, 2)
        # Warm up then verify O(1) schema (zero matrix allocations!)
        sch = Tables.schema(vm)
        @test sch == Tables.schema(Tables.columns(vm))
        allocs = @allocated Tables.schema(vm)
        @test allocs <= 256
        @test Tables.rowaccess(typeof(vm))
        @test length(collect(Tables.rows(vm))) == nrow(DataFrame(vm))

        # Newly wired array/forecast/filter/spectral/estimator types
        ir = irf(vm, 6; method=:cholesky)
        fv = fevd(vm, 6)
        fc = forecast(vm, 4)
        hp = filter_hp(Y[:, 1])
        ac = acf(Y[:, 1]; lags=8)
        sd = spectral_density(Y[:, 1])
        ar = estimate_ar(Y[:, 1], 2)
        gm = estimate_garch(Y[:, 1], 1, 1)
        bv = estimate_bvar(Y, 1; n_draws=20, rng=rng)
        lp = estimate_lp(Y, 1, 4)
        fm = estimate_factors(Y, 2)
        kd = estimate_kde(Y[:, 1])
        rob = estimate_robust(Y[:, 1], hcat(ones(100), Y[:, 2:3]))
        for obj in (ir, fv, fc, hp, ac, sd, ar, gm, bv, lp, fm, kd, rob)
            @test Tables.istable(typeof(obj))
            @test Tables.columnaccess(typeof(obj))
            @test Tables.rowaccess(typeof(obj))
            df = DataFrame(obj)
            @test nrow(df) >= 1
            @test ncol(df) >= 2
            @test length(collect(Tables.rows(obj))) == nrow(df)
        end
    end

    @testset "INFRA-03: RFC-4180 write_csv quoting (headers & cells)" begin
        tbl = (
            var"col,1" = ["plain", "has,comma", "has \"quote\"", "line1\nline2", "cr\rhere"],
            var"hdr\"2" = [1.0, missing, 3.5, nothing, 5.0],
        )
        p = tempname() * ".csv"
        write_csv(tbl, p)
        txt = read(p, String)
        lines = split(txt, '\n')
        @test lines[1] == "\"col,1\",\"hdr\"\"2\""
        @test occursin("\"has,comma\",", txt)
        @test occursin("\"has \"\"quote\"\"\",3.5", txt)
        @test occursin("\"line1\nline2\",", txt)
        @test occursin("\"cr\rhere\",5.0", txt)
    end

end
