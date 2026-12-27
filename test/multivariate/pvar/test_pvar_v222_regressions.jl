# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# v2.2.2 regression tests for Panel VAR:
# - EMP-070: calendar time_id grid expansion across interior gaps & staggered panels
# - EMP-071: active_groups alignment in bootstrap IRF & test_arellano_bond_ar(::PVARModel)
# - EMP-076: H-horizon parity for irf(::PVARModel, H) and fevd(::PVARModel, H)

using Test
using MacroEconometricModels
using DataFrames
using LinearAlgebra
using Random
using Statistics

const _PVAR_MEM = MacroEconometricModels

@testset "PVAR v2.2.2 Regressions (EMP-070, EMP-071, EMP-076)" begin
    @testset "EMP-070: interior calendar gaps in FD/FOD/System GMM and FE-OLS" begin
        rng = Xoshiro(601)
        N = 35
        ids = Int[]
        ts = Int[]
        y1 = Float64[]
        y2 = Float64[]
        for g in 1:N
            a1 = randn(rng)
            a2 = randn(rng)
            u1 = a1
            u2 = a2
            for t in 1:10
                u1 = 0.65 * u1 + a1 + 0.5 * randn(rng)
                u2 = 0.65 * u2 + a2 + 0.5 * randn(rng)
                if !(t in (4, 5))
                    push!(ids, g)
                    push!(ts, t)
                    push!(y1, u1)
                    push!(y2, u2)
                end
            end
        end
        pd_gap = xtset(DataFrame(id=ids, t=ts, y1=y1, y2=y2), :id, :t)
        pd_con = xtset(DataFrame(id=ids, t=repeat(1:8, N), y1=y1, y2=y2), :id, :t)

        # FD-GMM: t=[1,2,3,6..10] has only 4 valid consecutive FD rows (t=3,8,9,10) per group
        m_gap_fd = estimate_pvar(pd_gap, 1; transformation=:fd, steps=:one_step)
        m_con_fd = estimate_pvar(pd_con, 1; transformation=:fd, steps=:one_step)
        @test m_gap_fd.n_obs == N * 4
        @test m_con_fd.n_obs == N * 6
        @test !isapprox(m_gap_fd.Phi, m_con_fd.Phi; atol=1e-6)
        @test all(isfinite, m_gap_fd.Phi)

        # MA(1) H matrix across calendar gap [3, 8, 9, 10] has H[1,2] == 0 (uncorrelated)
        H_gap = _PVAR_MEM._ab_h_matrix(Float64, [3, 8, 9, 10])
        @test H_gap[1, 1] == 2.0
        @test H_gap[1, 2] == 0.0
        @test H_gap[2, 3] == -1.0
        @test H_gap[3, 4] == -1.0

        # FOD-GMM: gap drops t=6 (missing y_5 lag) so valid FOD rows < consecutive 6/group
        m_gap_fod = estimate_pvar(pd_gap, 1; transformation=:fod, steps=:one_step)
        m_con_fod = estimate_pvar(pd_con, 1; transformation=:fod, steps=:one_step)
        @test m_gap_fod.n_obs == N * 5
        @test m_con_fod.n_obs == N * 6
        @test !isapprox(m_gap_fod.Phi, m_con_fod.Phi; atol=1e-6)

        # System GMM: respects calendar gaps on both FD and level blocks
        m_gap_sys = estimate_pvar(pd_gap, 1; transformation=:fd, system_instruments=true,
                                  collapse=true, steps=:one_step)
        m_con_sys = estimate_pvar(pd_con, 1; transformation=:fd, system_instruments=true,
                                  collapse=true, steps=:one_step)
        @test m_gap_sys.n_obs < m_con_sys.n_obs
        @test !isapprox(m_gap_sys.Phi, m_con_sys.Phi; atol=1e-6)

        # FE-OLS: t=6 dropped due to missing y_5 lag => 6 valid rows/group vs 7 consecutive
        m_gap_fe = estimate_pvar_feols(pd_gap, 1)
        m_con_fe = estimate_pvar_feols(pd_con, 1)
        @test m_gap_fe.n_obs == N * 6
        @test m_con_fe.n_obs == N * 7
        @test !isapprox(m_gap_fe.Phi, m_con_fe.Phi; atol=1e-6)

        # Direct _panel_expand_calendar NaN placement & unsorted input handling
        Y_uns = [10.0 1.0; 30.0 3.0; 20.0 2.0]
        empty0 = zeros(Float64, 3, 0)
        Yc, _, _, tg, has_g = _PVAR_MEM._panel_expand_calendar(Y_uns, empty0, empty0, [1, 5, 2])
        @test has_g
        @test tg == [1, 2, 3, 4, 5]
        @test Yc[1, :] == [10.0, 1.0]
        @test Yc[2, :] == [20.0, 2.0]
        @test all(isnan, Yc[3, :])
        @test all(isnan, Yc[4, :])
        @test Yc[5, :] == [30.0, 3.0]
        @test_throws ArgumentError _PVAR_MEM._panel_expand_calendar(
            [1.0 2.0; 3.0 4.0], zeros(2, 0), zeros(2, 0), [2, 2])
    end

    @testset "EMP-071: active_groups bootstrap alignment & test_arellano_bond_ar(::PVARModel)" begin
        rng = Xoshiro(710)
        # Put 3 short groups (Ti = 2 < p + 2 = 3) at the FRONT so naive 1:N_active fails
        ids = Int[]
        ts = Int[]
        y1 = Float64[]
        y2 = Float64[]
        for g in 1:3
            for t in 1:2
                push!(ids, g)
                push!(ts, t)
                push!(y1, randn(rng))
                push!(y2, randn(rng))
            end
        end
        N_long = 50
        T_long = 10
        A1 = [0.45 0.05; 0.05 0.40]
        for g in 4:(3 + N_long)
            mu = randn(rng, 2)
            y = copy(mu)
            for t in 1:T_long
                y = mu + A1 * (y - mu) + 0.3 * randn(rng, 2)
                push!(ids, g)
                push!(ts, t)
                push!(y1, y[1])
                push!(y2, y[2])
            end
        end
        pd = xtset(DataFrame(id=ids, t=ts, y1=y1, y2=y2), :id, :t)
        m_gmm = _PVAR_MEM._suppress_warnings() do
            estimate_pvar(pd, 1; transformation=:fd, steps=:two_step, collapse=true)
        end
        @test m_gmm.n_groups == N_long
        @test m_gmm.active_groups == collect(4:(3 + N_long))

        # Bootstrap IRF resamples strictly surviving groups 4..53 (no dropped short groups!)
        ir_b = irf(m_gmm, 4; ci_method=:bootstrap, n_boot=16, seed=711)
        @test size(ir_b.values) == (4, 2, 2)
        @test size(ir_b._draws, 1) == 16
        @test all(isfinite, ir_b._draws)

        # FE-OLS also tracks active_groups and n_groups == length(active_groups)
        m_fe = estimate_pvar_feols(pd, 1)
        @test m_fe.n_groups == N_long
        @test m_fe.active_groups == collect(4:(3 + N_long))

        # test_arellano_bond_ar(::PVARModel) works on valid GMM models with dropped groups
        ar1 = test_arellano_bond_ar(m_gmm; order=1)
        ar2 = test_arellano_bond_ar(m_gmm; order=2)
        @test ar1 isa ArellanoBondARTestResult{Float64}
        @test ar2 isa ArellanoBondARTestResult{Float64}
        @test ar1.order == 1 && ar2.order == 2
        @test isfinite(ar1.statistic) && isfinite(ar2.statistic)
        # Correctly specified iid level errors => negative AR(1), non-rejecting AR(2)
        @test ar1.statistic < -1.5
        @test ar2.pvalue > 0.05
        @test_throws ArgumentError test_arellano_bond_ar(m_gmm; order=3)
        @test_throws ArgumentError test_arellano_bond_ar(m_fe; order=2)
    end

    @testset "EMP-071: test_arellano_bond_ar respects interior calendar gaps" begin
        rng = Xoshiro(712)
        ids = Int[]
        ts = Int[]
        y1 = Float64[]
        y2 = Float64[]
        N = 45
        for g in 1:N
            u = zeros(2)
            for t in 1:10
                u = 0.4 .* u .+ 0.4 .* randn(rng, 2)
                if !(t in (4, 5))
                    push!(ids, g); push!(ts, t); push!(y1, u[1]); push!(y2, u[2])
                end
            end
        end
        pd_gap = xtset(DataFrame(id=ids, t=ts, y1=y1, y2=y2), :id, :t)
        m_gap = estimate_pvar(pd_gap, 1; transformation=:fd, steps=:two_step, collapse=true)
        ar1_g = test_arellano_bond_ar(m_gap; order=1)
        ar2_g = test_arellano_bond_ar(m_gap; order=2)
        @test isfinite(ar1_g.statistic) && isfinite(ar2_g.statistic)
        @test ar1_g.statistic < 0
        @test ar2_g.pvalue > 0.01
    end

    @testset "EMP-076: H-horizon parity across PVARModel and VARModel" begin
        rng = Xoshiro(760)
        d = dgp_panel_var(rng; A1=[0.5 0.1; 0.0 0.4], N=25, T=16, mu_sd=0.5,
                          Sigma=Matrix(0.05 * I, 2, 2))
        df = DataFrame(d.Y, ["y1", "y2"])
        df.id = d.id
        df.time = d.time
        pd = xtset(df, :id, :time)
        mp = estimate_pvar(pd, 1; steps=:one_step, collapse=true)
        mv = estimate_var(d.Y[1:16, :], 1)
        H = 10
        @test size(irf(mp, H).values) == size(irf(mv, H).values) == (H, 2, 2)
        @test size(fevd(mp, H).proportions) == size(fevd(mv, H).proportions) == (2, 2, H)
        @test irf(mp, H).horizon == H
        @test maximum(long_table(fevd(mp, H)).horizon) == H
        @test_throws ArgumentError irf(mp, 0)
        @test_throws ArgumentError fevd(mp, 0)
    end
end
