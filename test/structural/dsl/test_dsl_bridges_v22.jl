# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using MacroEconometricModels

const M = MacroEconometricModels

@testset "Wave 4 (#1121 Section B & #1124): 6 Domain-Agnostic DSL Lowering Bridges" begin
    @test isconcretetype(Economy)

    # Pillar 1: Discrete 1D/2D @agent EGM Fast-Path, ss.block_states, SSJ, Reiter, KS, diagnostics
    @testset "1. Discrete 1D/2D @agent EGM fast-path, Reiter, KrusellSmith & diagnostics" begin
        hh_ks = @agent Bridge1KSHousehold begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.98
                sigma = 1.0
            end
            @states begin
                @state a ∈ [0.0, 600.0] grid=GeometricGrid(60)
            end
            @shocks begin
                e ~ Rouwenhorst(0.90, 0.20, 5; sigma_is=:unconditional)
            end
            @controls c
            @objective discount=beta flow=log(c)
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        @test has_capability(hh_ks, HasFakeNewsSSJ) && has_capability(hh_ks, HasReiter) && has_capability(hh_ks, HasWinberry)

        firms_ks = @block Bridge1KSFirms begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters begin
                alpha = 0.36
                delta = 0.025
            end
            @equations begin
                :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
                :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
                :Y => Y[t] = Z[t] * K[t - 1]^alpha
            end
        end
        mkt_ks = @block Bridge1KSMarket begin
            @inputs A, K
            @outputs asset_mkt
            @equations begin
                :asset_mkt => asset_mkt[t] = A[t] - K[t]
            end
        end
        econ_ks = Economy(firms_ks, hh_ks, mkt_ks; name=:bridge1_ks, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
            :ge_exogenous => Dict(:Z => 1.0), :ge_bounds => (5.0, 80.0),
            :shock_rho => 0.95, :shock_sigma => 0.007])
        ref_ks = Presets.krusell_smith(; alpha=0.36, beta=0.98, delta=0.025, sigma=1.0,
            rho_e=0.90, sd_log_e=0.20, n_e=5, n_a=60, a_min=0.0, a_max=600.0, rho_z=0.95, sigma_z=0.007)

        ss_ks = steady_state(econ_ks; tol=1e-10, max_iter=80)
        ref_ss_ks = steady_state(ref_ks; tol=1e-10, max_iter=80)
        @test ss_ks.converged
        @test abs(ss_ks[:asset_mkt]) < 1e-9
        @test haskey(ss_ks.block_states, :Bridge1KSHousehold)
        ha_bs = ss_ks.block_states[:Bridge1KSHousehold]
        @test ha_bs isa HASteadyState{Float64}
        @test isapprox(ss_ks[:K], ref_ss_ks[:K]; atol=1e-7, rtol=1e-8)
        @test isapprox(ss_ks[:r], ref_ss_ks[:r]; atol=1e-9)
        @test isapprox(ss_ks[:C], ref_ss_ks[:C]; atol=1e-7, rtol=1e-8)

        # Fake-news SSJ parity
        sol_ssj = solve(econ_ks, SSJ(; T_horizon=35, n_reduced=8); ss=ss_ks)
        ref_ssj = solve(ref_ks, SSJ(; T_horizon=35, n_reduced=8); ss=ref_ss_ks)
        @test maximum(abs, sol_ssj.G_U .- ref_ssj.G_U) < 1e-7
        @test maximum(abs, irf(sol_ssj, 15).values .- irf(ref_ssj, 15).values) < 1e-7

        # Reiter (:young & :winberry) parity
        sol_reit = solve(econ_ks, Reiter(; n_reduced=12, distribution=:young); ss=ss_ks)
        ref_reit = solve(ref_ks, Reiter(; n_reduced=12, distribution=:young); ss=ref_ss_ks)
        @test sol_reit isa HADSGESolution
        @test maximum(abs, irf(sol_reit, 15).values .- irf(ref_reit, 15).values) < 1e-8

        sol_win = solve(econ_ks, Reiter(; distribution=:winberry, n_moments=2, n_quad=4); ss=ss_ks)
        @test sol_win isa HADSGESolution
        @test all(isfinite, irf(sol_win, 10).values)

        # KrusellSmith simulation PLM parity
        sol_kss = solve(econ_ks, KrusellSmith(; T_sim=300, T_burn=80, max_outer=4, seed=77); ss=ss_ks)
        ref_kss = solve(ref_ks, KrusellSmith(; T_sim=300, T_burn=80, max_outer=4, seed=77); ss=ref_ss_ks)
        @test sol_kss isa KrusellSmithSolution
        @test keys(sol_kss.plm_coefficients) == keys(ref_kss.plm_coefficients)
        @test all(k -> maximum(abs, sol_kss.plm_coefficients[k] .- ref_kss.plm_coefficients[k]) < 1e-7,
                  keys(ref_kss.plm_coefficients))

        # Diagnostics & panel simulation directly on MultiBlockSteadyState
        diag_ks = ha_grid_diagnostics(ss_ks)
        diag_raw = ha_grid_diagnostics(ha_bs)
        @test diag_ks.assets_held == diag_raw.assets_held
        @test diag_ks.ceiling_mass == diag_raw.ceiling_mass

        rng = Xoshiro(2026)
        pan_mb = simulate_panel(ss_ks; N_agents=64, n_periods=20, rng=rng)
        rng = Xoshiro(2026)
        pan_ha = simulate_panel(ha_bs; N_agents=64, n_periods=20, rng=rng)
        @test pan_mb == pan_ha
        @test size(pan_mb) == (64, 20) && all(isfinite, pan_mb)
        @test estimate_winberry(ss_ks; n_moments=2) isa WinberryFamily

        # 1b. Huggett pure-exchange @agent (unknowns=[:r]) vs Presets.huggett
        inc_hug = M._huggett_income()
        hh_hug = @agent Bridge1HuggettHH begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.99322
                sigma = 1.5
            end
            @states begin
                @state a ∈ [-2.0, 6.0] grid=DoubleExpGrid(60)
            end
            @shocks begin
                e ~ DiscreteMarkov(inc_hug.states, inc_hug.transition)
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        mkt_hug = @block Bridge1BondMkt begin
            @inputs A
            @outputs bond_mkt
            @equations begin
                :bond_mkt => bond_mkt[t] = A[t]
            end
        end
        econ_hug = Economy(hh_hug, mkt_hug; name=:bridge1_huggett, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:r], :ge_targets => [:bond_mkt], :ge_shocks => [:w],
            :ge_exogenous => Dict(:w => 1.0), :shock_rho => 0.90, :shock_sigma => 0.01])
        ref_hug = Presets.huggett(; credit_limit=-2.0, a_max=6.0, n_a=60)
        ss_hug = steady_state(econ_hug; tol=1e-9, max_iter=80)
        ref_ss_hug = steady_state(ref_hug; tol=1e-9, max_iter=80)
        @test ss_hug.converged
        @test isapprox(ss_hug[:r], ref_ss_hug[:r]; atol=1e-8)

        # 1c. Endogenous-Markov TwoStateEmployment @agent O(T) fake-news Jacobian parity
        proc_emp = TwoStateEmployment(; u_income=0.4, e_income=1.0, s_ss=0.05, f_ss=0.45)
        hh_sam = @agent Bridge1SAMHH begin
            @time discrete infinite
            @inputs r, w, f
            @outputs A, C, U_rate
            @parameters begin
                beta = 0.98
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 40.0] grid=DoubleExpGrid(35)
            end
            @shocks begin
                e ~ proc_emp
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
                U_rate := ∫((1.0 - e) / 0.6)
            end
        end
        u_fn, up_fn, upi_fn = M._crra_utility(2.0)
        grid_sam = HAGrid(; assets=(0.0, 40.0, 35), income_states=2, grid_type=:double_exp)
        ip_sam = IndividualProblem{Float64}(u_fn, up_fn, upi_fn, 0.98, M._ks_budget, [0.0], nothing, 1)
        ref_sam_blk = EndogenousMarkovHAAgentBlock(
            :Bridge1SAMHH, [:r, :w, :f], [:A, :C, :U_rate],
            ip_sam, grid_sam, proc_emp, Dict(:beta => 0.98, :sigma => 2.0), FullInformation(), 1e-4,
        )
        in_sam = Dict(:r => 0.01, :w => 1.0, :f => 0.45)
        @test block_steady_state(hh_sam, in_sam, Dict{Symbol,Float64}())[:A] ≈
              block_steady_state(ref_sam_blk, in_sam, Dict{Symbol,Float64}())[:A] atol=1e-10
        J_sam_ag = block_jacobian(hh_sam, 16; inputs=in_sam, eps=1e-4)
        J_sam_ref = block_jacobian(ref_sam_blk, 16; inputs=in_sam, eps=1e-4)
        for k in keys(J_sam_ref)
            @test maximum(abs, J_sam_ag[k] .- J_sam_ref[k]) < 1e-10
        end

        # 1d. Discrete 2-asset @agent nested-EGM parity vs DiscreteHAAgentBlock
        inc_2d = M._unit_mean_lognormal_income(0.85, 0.2, 2)
        hh_2d = @agent Bridge1TwoAssetHH begin
            @time discrete infinite
            @inputs r_a, r_b, w, tau
            @outputs A, B, C
            @parameters begin
                beta = 0.96
                sigma = 1.5
                chi = 0.25
            end
            @states begin
                @state b ∈ [-1.0, 20.0] grid=DoubleExpGrid(12)
                @state a ∈ [0.0, 40.0] grid=DoubleExpGrid(12)
            end
            @shocks begin
                e ~ DiscreteMarkov(inc_2d.states, inc_2d.transition)
            end
            @controls c, d
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                b' = (1.0 + r_b) * b + w * e - tau - d - 0.5 * chi * d^2 - c
                a' = (1.0 + r_a) * a + d
            end
            @aggregate begin
                A := ∫(a)
                B := ∫(b)
                C := ∫(c)
            end
        end
        u2, up2, upi2 = M._crra_utility(1.5)
        grid_2d = HAGrid(; liquid=(-1.0, 20.0, 12), illiquid=(0.0, 40.0, 12), income_states=2)
        ip_2d = IndividualProblem{Float64}(
            u2, up2, upi2, 0.96,
            (bv, av, ev, pr) -> (1.0 + pr[:r_b]) * bv + pr[:w] * ev - get(pr, :tau, 0.0),
            [-1.0, 0.0], (dv, _av) -> 0.5 * 0.25 * dv^2, 2,
        )
        ref_2d_blk = DiscreteHAAgentBlock(
            :Bridge1TwoAssetHH, [:r_a, :r_b, :w, :tau], [:A, :B, :C],
            ip_2d, grid_2d, inc_2d, Dict(:beta => 0.96), :two_asset, :young, FullInformation(), 1e-4,
        )
        in_2d = Dict(:r_a => 0.03, :r_b => 0.01, :w => 1.0, :tau => 0.02)
        pe_2d_ag = block_steady_state(hh_2d, in_2d, Dict{Symbol,Float64}())
        pe_2d_ref = block_steady_state(ref_2d_blk, in_2d, Dict{Symbol,Float64}())
        @test isapprox(pe_2d_ag[:A], pe_2d_ref[:A]; atol=1e-10)
        @test isapprox(pe_2d_ag[:B], pe_2d_ref[:B]; atol=1e-10)
        @test isapprox(pe_2d_ag[:C], pe_2d_ref[:C]; atol=1e-10)
    end

    # =========================================================================
    # Pillar 2: Continuous-Time @agent (1-Asset Achdou et al. & 2-Asset KMV)
    # =========================================================================
    @testset "2. Continuous-time @agent 1-asset & 2-asset KMV HJB-KFE + transition" begin
        # 2a. 1-Asset Continuous-Time Aiyagari @agent vs CTAiyagari
        ct1_hh = @agent Bridge2CT1HH begin
            @time continuous infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                rho = 0.05
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 30.0] grid=UniformGrid(100)
            end
            @shocks begin
                z ~ PoissonJump([0.1, 0.2], [0.5, 0.5])
            end
            @controls c
            @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @drift begin
                ∂(a) = w * z + r * a - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        ct1_firms = @block Bridge2CT1Firms begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters begin
                alpha = 0.36
                delta = 0.05
                L_bar = 0.15
            end
            @equations begin
                :r => r[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta
                :w => w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha
                :Y => Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)
            end
        end
        ct1_mkt = @block Bridge2CT1Mkt begin
            @inputs A, K
            @outputs asset_mkt
            @equations begin
                :asset_mkt => asset_mkt[t] = A[t] - K[t]
            end
        end
        econ_ct1 = Economy(ct1_firms, ct1_hh, ct1_mkt; name=:bridge2_ct1, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
            :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.9, :shock_sigma => 0.01])
        m_ct1 = CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
                             z=[0.1, 0.2], lambda=[0.5, 0.5], a_min=0.0, a_max=30.0, I=100)
        ss_ct1 = steady_state(econ_ct1; tol=1e-10, max_iter=100)
        ref_ct1 = ct_steady_state(m_ct1; tol=1e-10, max_iter=100, hjb_tol=1e-12)
        @test ss_ct1.converged
        @test abs(ss_ct1[:asset_mkt]) < 1e-10
        ct_bs = ss_ct1.block_states[:Bridge2CT1HH]::CTSteadyState{Float64}
        da_ct1 = ct_bs.a[2] - ct_bs.a[1]
        @test isapprox(sum(ct_bs.g) * da_ct1, 1.0; atol=1e-12)
        @test all(j -> ct_bs.s[1, j] >= -1e-12 && ct_bs.s[end, j] <= 1e-12, 1:2)
        @test isapprox(ss_ct1[:r], ref_ct1.r; atol=1e-10)
        @test isapprox(ss_ct1[:K], ref_ct1.K; atol=1e-10)

        z_ct = [1.0 + 0.01 * exp(-0.25 * (t - 1)) for t in 1:25]
        z_ct[end] = 1.0
        tr_ct1 = transition(econ_ct1, z_ct; ss=ss_ct1, dt=0.25, tol=1e-8)
        ref_tr_ct1 = ct_mit_shock(m_ct1, ref_ct1, z_ct; dt=0.25, tol=1e-8)
        @test tr_ct1.converged
        @test maximum(abs, tr_ct1.paths[:K] .- ref_tr_ct1.K) < 1e-10
        @test maximum(abs, tr_ct1.paths[:C] .- ref_tr_ct1.C) < 1e-10

        J_ct1 = block_jacobian(ct1_hh, 20; inputs=Dict(:r => ref_ct1.r, :w => ref_ct1.w))
        J_ct1_ref = block_jacobian(MitBlock(m_ct1, ref_ct1; inputs=[:r, :w], outputs=[:A, :C]), 20)
        for k in keys(J_ct1_ref)
            @test maximum(abs, J_ct1[k] .- J_ct1_ref[k]) < 1e-10
        end
        sol_ct1_ssj = solve(econ_ct1, SSJ(; T_horizon=24, n_reduced=6); ss=ss_ct1)
        @test sol_ct1_ssj isa SSJEconomySolution && all(isfinite, irf(sol_ct1_ssj, 12).values)

        # 2b. 2-Asset Continuous-Time @agent GE + MIT + SSJ & KMV Kinked Adjustment Cost
        ct2_hh = @agent Bridge2CT2HH begin
            @time continuous infinite
            @inputs r_a, r_b, w, tau
            @outputs B, A, C
            @parameters begin
                rho = 0.06
                sigma = 2.0
                chi = 2.0
            end
            @states begin
                @state b ∈ [0.0, 5.0] grid=PowerGrid(20)
                @state a ∈ [0.0, 6.0] grid=PowerGrid(20)
            end
            @shocks begin
                z ~ PoissonJump([0.6, 1.4], [0.4, 0.4])
            end
            @controls c, d
            @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @drift begin
                ∂(b) = w * z - tau + r_b * b - d - 0.5 * chi * d^2 - c
                ∂(a) = r_a * a + d
            end
            @aggregate begin
                B := ∫(b)
                A := ∫(a)
                C := ∫(c)
            end
        end
        ct2_firms = @block Bridge2CT2Firms begin
            @inputs K, r_b, Z
            @outputs r_a, w, Y, tau
            @parameters begin
                alpha = 0.36
                delta = 0.05
                L_bar = 1.0
                B_supply = 0.69
            end
            @equations begin
                :r_a => r_a[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta
                :w   => w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha
                :Y   => Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)
                :tau => tau[t] = r_b[t] * B_supply
            end
        end
        ct2_mkt = @block Bridge2CT2Mkt begin
            @inputs A, K, B
            @outputs asset_mkt, bond_mkt
            @parameters begin
                B_supply = 0.69
            end
            @equations begin
                :asset_mkt => asset_mkt[t] = A[t] - K[t]
                :bond_mkt  => bond_mkt[t] = B[t] - B_supply
            end
        end
        econ_ct2 = Economy(ct2_firms, ct2_hh, ct2_mkt; name=:bridge2_ct2, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:K, :r_b], :ge_targets => [:asset_mkt, :bond_mkt], :ge_shocks => [:Z],
            :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.9, :shock_sigma => 0.01])
        m_ct2 = CTTwoAsset(;
            Ib=20, Ia=20, a_max=6.0, b_max=5.0, rho=0.06, sigma=2.0,
            z=[0.6, 1.4], lambda=[0.4, 0.4], alpha=0.36, delta=0.05, Z=1.0,
            B_supply=0.69, chi=2.0, a_power=0.5, b_power=0.5,
        )
        ss_ct2 = steady_state(econ_ct2; tol=1e-3, max_iter=80)
        ref_ct2 = ct_two_asset_ge(m_ct2; tol=1e-3, max_iter=80)
        @test ss_ct2.converged
        ge_bs = ss_ct2.block_states[:Bridge2CT2HH]::CTTwoAssetGE{Float64}
        @test ge_bs.markets_cleared
        mass_2d = sum(ge_bs.solution.g[i, j, k] * ge_bs.solution.bdelta[i] * ge_bs.solution.adelta[j]
                      for i in 1:20, j in 1:20, k in 1:2)
        @test isapprox(mass_2d, 1.0; atol=1e-12)
        @test isapprox(ss_ct2[:K], ref_ct2.K; atol=1e-10)
        @test isapprox(ss_ct2[:r_b], ref_ct2.r_b; atol=1e-10)
        @test isapprox(ss_ct2[:B], ref_ct2.B; atol=1e-10)
        @test hand_to_mouth(ss_ct2) == hand_to_mouth(ref_ct2.solution)
        @test ceiling_mass(ss_ct2) == ceiling_mass(ref_ct2.solution)

        z_ct2 = [1.0 + 0.02 * 0.6^(n - 1) for n in 1:17]; z_ct2[1] = 1.0
        tr_ct2 = transition(econ_ct2, z_ct2; ss=ss_ct2, dt=0.5, tol=2e-3, max_iter=60)
        ref_tr_ct2 = ct_two_asset_mit(m_ct2, ref_ct2, z_ct2; dt=0.5, tol=2e-3, max_iter=60)
        @test maximum(abs, tr_ct2.paths[:K] .- ref_tr_ct2.K) < 1e-10
        @test maximum(abs, tr_ct2.paths[:B] .- ref_tr_ct2.B) < 1e-10
        sol_ct2_ssj = solve(econ_ct2, SSJ(; T_horizon=10, n_reduced=4); ss=ss_ct2)
        @test sol_ct2_ssj isa SSJEconomySolution && all(isfinite, irf(sol_ct2_ssj, 8).values)

        # KMV kinked adjustment-cost @agent lowering: wealthy HtM + inaction band parity
        kmv_hh = @agent Bridge2KMVHH begin
            @time continuous infinite
            @inputs r_a, r_b, w, tau
            @outputs B, A, C
            @parameters begin
                rho = 0.07
                sigma = 2.0
                chi0 = 0.04383
                chi1 = 0.9
                chi2 = 0.5
                a_kink = 0.05
            end
            @states begin
                @state b ∈ [0.0, 5.0] grid=PowerGrid(20)
                @state a ∈ [0.0, 10.0] grid=PowerGrid(20)
            end
            @shocks begin
                z ~ PoissonJump([0.5, 1.5], [0.3, 0.3])
            end
            @controls c, d
            @objective discount=rho flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @drift begin
                ∂(b) = w * z - tau + r_b * b - d - (chi0 * abs(d) + (abs(d) / max(a, a_kink))^(1.0 + chi2) * chi1^(-chi2) / (1.0 + chi2) * max(a, a_kink)) - c
                ∂(a) = r_a * a + d
            end
            @aggregate begin
                B := ∫(b)
                A := ∫(a)
                C := ∫(c)
            end
        end
        in_kmv = Dict(:r_a => 0.05, :r_b => 0.01, :w => 1.0, :tau => 0.01)
        fss_kmv = M._agent_full_steady_state(kmv_hh, in_kmv, Dict{Symbol,Float64}())
        ref_kmv_sol = ct_two_asset_solve(CTTwoAsset(;
            Ib=20, Ia=20, r_a=0.05, r_b=0.01, w=1.0, tau=0.01, rho=0.07, sigma=2.0,
            a_max=10.0, b_max=5.0, z=[0.5, 1.5], lambda=[0.3, 0.3], cost=:kinked,
            chi0=0.04383, chi1=0.9, chi2=0.5, a_kink=0.05, a_power=0.5, b_power=0.5,
        ); tol=1e-7, max_iter=200, check_stationarity=false)
        @test isapprox(fss_kmv.outputs[:A], ref_kmv_sol.A; atol=1e-10)
        @test isapprox(fss_kmv.outputs[:B], ref_kmv_sol.B; atol=1e-10)
        @test count(iszero, fss_kmv.ct2_sol.d) > 0
        @test hand_to_mouth(fss_kmv.ct2_sol).wealthy > 0.0
    end

    # =========================================================================
    # Pillar 3: Finite-Cohort Life-Cycle @agent (ages=1:20 & ages=1:60)
    # =========================================================================
    @testset "3. Finite-cohort life-cycle @agent (ages=1:20 & ages=1:60) backward-EGM & transition" begin
        # 3a. 20-cohort OLG with accidental bequests (annuities=false) + PAYG replacement=0.4
        inc_lc20 = lifecycle_income(0.90, 0.15, 3)
        surv20 = lifecycle_survival(20; age0=25, growth=0.11)
        hh_lc20 = @agent Bridge3OLG20 begin
            @time discrete ages=1:20
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.97
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 40.0] grid=DoubleExpGrid(50)
            end
            @shocks begin
                e ~ inc_lc20
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                a' = (1.0 + r) * a + (1.0 - tau) * w * e * kappa_age * working + pension * retired + transfer - c
            end
            @demographics begin
                survival = surv20
                retire_age = 15
                n_pop = 0.01
                replacement = 0.4
                annuities = false
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        m_lc20 = LifeCycleOLG(;
            J=20, J_retire=15, survival=surv20, income=inc_lc20,
            a_max=40.0, n_a=50, beta=0.97, sigma=2.0,
            alpha=0.36, delta=0.06, Z=1.0, n_pop=0.01,
            replacement=0.4, annuities=false,
        )
        L_lc20 = M._lc_labor(m_lc20, M._lc_cohort_mass(m_lc20))
        firms_lc20 = Presets.cobb_douglas_firm_block(; alpha=0.36, delta=0.06, L=L_lc20)
        mkt_lc = Presets.asset_market_block()
        econ_lc20 = Economy(firms_lc20, hh_lc20, mkt_lc; name=:bridge3_olg20, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z],
            :ge_exogenous => Dict(:Z => 1.0), :shock_rho => 0.9, :shock_sigma => 0.01])
        ss_lc20 = steady_state(econ_lc20; r_bounds=(-0.02, 0.20), tol=1e-9, max_iter=60)
        ref_lc20 = lifecycle_steady_state(m_lc20; r_bounds=(-0.02, 0.20), tol=1e-9, max_iter=60)
        @test ss_lc20.converged
        @test abs(ss_lc20[:asset_mkt]) < 1e-8
        lc_bs20 = ss_lc20.block_states[:Bridge3OLG20]::LifeCycleSteadyState{Float64}
        @test lc_bs20.transfer > 0.0
        @test isapprox(lc_bs20.transfer, ref_lc20.transfer; atol=1e-9)
        @test isapprox(ss_lc20[:K], ref_lc20.K; atol=1e-9)
        @test isapprox(ss_lc20[:r], ref_lc20.r; atol=1e-10)

        z_lc = [1.0 + 0.01 * (0.85^(t - 1)) for t in 1:25]
        z_lc[end] = 1.0
        tr_lc20 = transition(econ_lc20, z_lc; ss=ss_lc20, tol=1e-6)
        ref_tr_lc20 = lifecycle_transition(m_lc20, z_lc; ss=ref_lc20, tol=1e-6)
        @test tr_lc20.converged
        @test maximum(abs, tr_lc20.paths[:K] .- ref_tr_lc20.K) < 1e-9
        @test maximum(abs, tr_lc20.paths[:C] .- ref_tr_lc20.C) < 1e-9

        sol_lc20_ssj = solve(econ_lc20, SSJ(; T_horizon=14, n_reduced=4); ss=ss_lc20)
        @test sol_lc20_ssj isa SSJEconomySolution && all(isfinite, irf(sol_lc20_ssj, 10).values)

        # 3b. Full 60-cohort (ages=1:60, n_a=100, n_e=5) Auerbach-Kotlikoff economy
        inc_lc60 = lifecycle_income(0.95, 0.20, 5)
        surv60 = lifecycle_survival(60)
        hh_lc60 = @agent Bridge3OLG60 begin
            @time discrete ages=1:60
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.97
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 60.0] grid=DoubleExpGrid(100)
            end
            @shocks begin
                e ~ inc_lc60
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                a' = (1.0 + r) * a + (1.0 - tau) * w * e * kappa_age * working + pension * retired - c
            end
            @demographics begin
                survival = surv60
                retire_age = 45
                n_pop = 0.01
                replacement = 0.4
                annuities = true
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        m_lc60 = LifeCycleOLG(;
            J=60, J_retire=45, survival=surv60, income=inc_lc60,
            a_max=60.0, n_a=100, beta=0.97, sigma=2.0,
            alpha=0.36, delta=0.06, Z=1.0, n_pop=0.01,
            replacement=0.4, annuities=true,
        )
        L_lc60 = M._lc_labor(m_lc60, M._lc_cohort_mass(m_lc60))
        firms_lc60 = Presets.cobb_douglas_firm_block(; alpha=0.36, delta=0.06, L=L_lc60)
        econ_lc60 = Economy(firms_lc60, hh_lc60, mkt_lc; name=:bridge3_olg60, metadata=Pair{Symbol,Any}[
            :ge_unknowns => [:K], :ge_targets => [:asset_mkt], :ge_shocks => [:Z], :ge_exogenous => Dict(:Z => 1.0)])
        ss_lc60 = steady_state(econ_lc60; r_bounds=(-0.02, 0.12), tol=1e-9, max_iter=60)
        ref_lc60 = lifecycle_steady_state(m_lc60; r_bounds=(-0.02, 0.12), tol=1e-9, max_iter=60)
        @test ss_lc60.converged
        @test ss_lc60.block_states[:Bridge3OLG60] isa LifeCycleSteadyState{Float64}
        @test isapprox(ss_lc60[:K], ref_lc60.K; atol=1e-9)
        @test isapprox(ss_lc60[:r], ref_lc60.r; atol=1e-10)
    end

    # =========================================================================
    # Pillar 4: estimate_ri(econ::Economy, data; ...) Overload
    # =========================================================================
    @testset "4. estimate_ri(econ::Economy, data) on TimeSeriesData, Matrix & Vector" begin
        econ_ri = @model Bridge4LQGRI begin
            @parameters begin
                rho = 0.85
                sig_e = 0.50
                beta = 0.99
                kap = 0.85
            end
            @variables x, a
            @shocks eps ~ Normal(0, sig_e)
            @equations begin
                :state => x[t] = rho * x[t - 1] + eps[t]
            end
            @optimize begin
                @information Shannon(capacity=kap, units=:bits)
                @objective discount=beta flow=(-(a[t] - x[t])^2)
                @choose a
            end
        end
        prob_ri = extract_lqg_ri(econ_ri).problem
        sol_ri = solve(econ_ri)

        # Simulate genuine DGP state & action series from the solved Sims-Kalman filter
        T_obs = 200
        rng = Xoshiro(11214)
        sim_ri = simulate(sol_ri, T_obs; burn=50, rng=rng)
        D_sim = randn(rng, T_obs)
        X_sim = vec(sim_ri.states)
        A_sim = vec(sim_ri.actions)
        mat_xa = hcat(X_sim, A_sim)

        est_econ_mat = estimate_ri(econ_ri, mat_xa; estimate_param=:capacity)
        est_prob_mat = estimate_ri(prob_ri, mat_xa; estimate_param=:capacity)
        @test est_econ_mat isa RIEstimationResult
        @test isapprox(est_econ_mat.capacity, est_prob_mat.capacity; atol=1e-12)
        @test isapprox(est_econ_mat.loglik, est_prob_mat.loglik; atol=1e-12)
        @test 0.25 < est_econ_mat.capacity < 2.0 && all(isfinite, est_econ_mat.stderr)

        # TimeSeriesData with column slicing (`vars`) and automatic column matching
        dates_str = ["2000-Q$i" for i in 1:T_obs]
        ts_multi = TimeSeriesData(hcat(D_sim, X_sim, A_sim); varnames=["distractor", "x", "a"], dates=dates_str)
        est_ts_vars = estimate_ri(econ_ri, ts_multi; vars=["x", "a"], estimate_param=:capacity)
        @test isapprox(est_ts_vars.capacity, est_prob_mat.capacity; atol=1e-12)

        est_ts_auto = estimate_ri(econ_ri, ts_multi; estimate_param=:capacity)
        @test isapprox(est_ts_auto.capacity, est_prob_mat.capacity; atol=1e-12)

        # Vector input + joint structural parameter estimation (`extra_params_init` / `extra_param_names`)
        est_vec = estimate_ri(econ_ri, A_sim; estimate_param=:omega)
        @test est_vec isa RIEstimationResult && est_vec.omega > 0.0

        est_joint = estimate_ri(
            econ_ri, mat_xa;
            estimate_param=:capacity,
            extra_params_init=[0.80], extra_param_names=["rho"],
        )
        @test length(est_joint.params) == 2 && est_joint.param_names == ["capacity", "rho"]
        @test isfinite(est_joint.params[2]) && abs(est_joint.params[2] - 0.85) < 0.25
    end

    # =========================================================================
    # Pillar 5: Vector strategic_complementarity (K >= 3 Blocks) on Economy
    # =========================================================================
    @testset "5. Vector strategic_complementarity on 3-block equilibrium attention Economy" begin
        econ_mmw3 = @model Bridge5MMW3Block begin
            @parameters begin
                rho_agg = 0.90
                sig_agg = 0.015
                rho_sec = 0.75
                sig_sec = 0.030
                rho_idi = 0.55
                sig_idi = 0.060
                kap_tot = 1.60
                beta = 0.99
            end
            @variables q_agg, q_sec, q_idi
            @shocks e_agg, e_sec, e_idi
            @equations begin
                :agg_law => q_agg[t] = rho_agg * q_agg[t - 1] + sig_agg * e_agg[t]
                :sec_law => q_sec[t] = rho_sec * q_sec[t - 1] + sig_sec * e_sec[t]
                :idi_law => q_idi[t] = rho_idi * q_idi[t - 1] + sig_idi * e_idi[t]
            end
            @information :firm begin
                channel = Shannon(capacity=kap_tot, units=:bits)
                noise = :idiosyncratic
                discount = beta
                :agg  => track(q_agg[t], weight=1.0)
                :sec  => track(q_sec[t], weight=1.0)
                :idio => track(q_idi[t], weight=1.0)
            end
        end

        r_vec = [0.70, 0.35, 0.0]
        sol_kw = solve(econ_mmw3; strategic_complementarity=r_vec, horizon=35, tol=1e-10)
        sol_ty = solve(econ_mmw3, RationalInattention(; strategic_complementarity=r_vec, horizon=35); tol=1e-10)

        mb_oracle = MultiBlockRIProblem(
            [
                :agg  => (rho=0.90, sigma=0.015, beta=0.99, units=:bits),
                :sec  => (rho=0.75, sigma=0.030, beta=0.99, units=:bits),
                :idio => (rho=0.55, sigma=0.060, beta=0.99, units=:bits),
            ];
            capacity=1.60,
            units=:bits,
            strategic_complementarity=r_vec,
            horizon=35,
        )
        sol_ref = solve(mb_oracle; tol=1e-10)

        @test sol_kw isa MultiBlockRISolution
        @test sol_ty isa MultiBlockRISolution
        @test sol_kw.strategic_complementarities == r_vec
        @test maximum(abs, sol_kw.block_capacities .- sol_ref.block_capacities) < 1e-10
        @test maximum(abs, sol_ty.block_capacities .- sol_ref.block_capacities) < 1e-10
        @test isapprox(sum(sol_kw.block_capacities), 1.60; atol=1e-8)
        @test abs(sol_kw.omega - sol_ref.omega) < 1e-10

        @test_throws ArgumentError solve(econ_mmw3; strategic_complementarity=[0.70, 0.35])
    end

    # =========================================================================
    # Pillar 6: Dynamic RI solve_ri_transition(::Economy, Sigma_init) & #1124
    # =========================================================================
    @testset "6. Dynamic RI solve_ri_transition / transition(::Economy) & %.2e format" begin
        econ_dyn = @model Bridge6DynRI begin
            @parameters begin
                rho1 = 0.90
                rho2 = 0.60
                s1 = 0.40
                s2 = 0.25
                beta = 0.98
                om = 0.08
            end
            @variables x1, x2, a1
            @shocks begin
                e1 ~ Normal(0, s1)
                e2 ~ Normal(0, s2)
            end
            @equations begin
                :s1_eq => x1[t] = rho1 * x1[t - 1] + e1[t]
                :s2_eq => x2[t] = rho2 * x2[t - 1] + e2[t]
            end
            @optimize begin
                @information Shannon(cost=om, units=:nats)
                @objective discount=beta flow=(-(a1[t] - (x1[t] + 0.5 * x2[t]))^2)
                @choose a1
            end
        end

        prob_dyn = extract_lqg_ri(econ_dyn).problem
        Sigma_init = [0.60 0.05; 0.05 0.30]
        om_path = [0.08 * (1.0 + 0.5 * exp(-0.15 * (t - 1))) for t in 1:35]
        cap_path = [0.90 - 0.30 * exp(-0.20 * (t - 1)) for t in 1:30]

        tr_econ = solve_ri_transition(econ_dyn, Sigma_init; n_periods=35, omega_path=om_path, tol=1e-11)
        tr_prob = solve_ri_transition(prob_dyn, Sigma_init; n_periods=35, omega_path=om_path, tol=1e-11)
        @test tr_econ isa DynamicRISolution
        @test tr_econ.converged && tr_prob.converged
        @test maximum(abs, tr_econ.capacity_nats_path .- tr_prob.capacity_nats_path) < 1e-12
        @test maximum(abs, tr_econ.Sigma_prior_path .- tr_prob.Sigma_prior_path) < 1e-12
        @test maximum(abs, tr_econ.Sigma_post_path .- tr_prob.Sigma_post_path) < 1e-12
        @test maximum(abs, tr_econ.K_gain_path .- tr_prob.K_gain_path) < 1e-12

        # Unified `transition(econ, Sigma_init; ...)` verb alias
        tr_verb = transition(econ_dyn, Sigma_init; n_periods=30, capacity_path=cap_path, tol=1e-11)
        tr_cap_ref = solve_ri_transition(prob_dyn, Sigma_init; n_periods=30, capacity_path=cap_path, tol=1e-11)
        @test tr_verb isa DynamicRISolution
        @test maximum(abs, tr_verb.capacity_nats_path .- tr_cap_ref.capacity_nats_path) < 1e-12
        @test_throws SpecificationError solve_ri_transition(
            @model(Bridge6BadMB, begin
                @parameters rho_a = 0.8 sig_a = 0.1 rho_i = 0.5 sig_i = 0.2 kap = 1.0
                @variables xa, xi
                @shocks ea, ei
                @equations begin
                    xa[t] = rho_a * xa[t - 1] + sig_a * ea[t]
                    xi[t] = rho_i * xi[t - 1] + sig_i * ei[t]
                end
                @information :f begin
                    channel = Shannon(capacity=kap, units=:bits)
                    :agg => track(xa[t], weight=1.0)
                    :idio => track(xi[t], weight=1.0)
                end
            end),
            Sigma_init,
        )

        # Uniform "%.2e" residual diagnostic formatting (#1124)
        ss_dyn = steady_state(econ_dyn)
        @test occursin(r"residual_norm=[0-9]\.[0-9]{2}e[+-][0-9]{2}", sprint(show, ss_dyn))

        mb_econ = Presets.huggett(; n_a=30)
        mb_ss = steady_state(mb_econ; tol=1e-6)
        mb_tr = transition(mb_econ, [1.0 + 0.005 * 0.5^(t - 1) for t in 1:6]; ss=mb_ss)
        @test occursin(r"residual_norm=[0-9]\.[0-9]{2}e[+-][0-9]{2}", sprint(show, mb_ss))
        @test occursin(r"max_residual=[0-9]\.[0-9]{2}e[+-][0-9]{2}", sprint(show, mb_tr))
    end
end
