# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using Statistics
using MacroEconometricModels

@testset "Sovereign Default & Endogenous Bond Pricing (Open-World AbstractBlock)" begin

    # ── 1. Open-World AbstractBlock & Economy Composition ────────────────────
    @testset "Open-World EndogenousPricingBlock & Multi-Block Economy Lifecycle" begin
        blk = EndogenousPricingBlock(;
            name=:sov_open, n_b=31, b_min=-0.40, b_max=0.05, n_y=7,
            max_iter=120, tol=1e-5, howard_steps=5,
        )
        @test blk isa AbstractBlock
        @test block_name(blk) === :sov_open
        @test block_ports(blk) == (inputs=[:r_f], outputs=[:spread, :default_prob, :debt_to_gdp, :q_mean])
        @test has_capability(blk, HasMITTransition)
        @test has_capability(blk, HasGlobalVFI)
        @test haskey(block_parameters(blk), :beta) && haskey(block_parameters(blk), :r_f)

        # Single-block Economy lifecycle: steady_state, solve, solve(..., HowardVFI()), transition
        econ = Economy(blk; name=:sov_single, metadata=Pair{Symbol,Any}[:ge_exogenous => Dict(:r_f => 0.017)])
        ss_e = steady_state(econ)
        @test ss_e isa MultiBlockSteadyState
        @test ss_e.converged && isfinite(ss_e.aggregates[:spread])

        sol_e = solve(econ)
        sol_hv = solve(econ, HowardVFI(; max_iter=120, tol=1e-5, howard_steps=5))
        @test sol_e isa SovereignDefaultSolution && sol_e.converged
        @test sol_hv isa SovereignDefaultSolution && sol_hv.converged
        @test maximum(abs.(sol_e.q .- sol_hv.q)) < 1e-10

        # Deterministic MIT transition to a global risk-free rate spike
        rf_shock = [0.017 + 0.01 * 0.7^(t - 1) for t in 1:8]
        tr = transition(econ, Dict(:r_f => rf_shock); ss=ss_e, n_periods=8)
        @test tr isa EconomyTransition
        @test length(tr.paths[:spread]) == 8
        @test all(isfinite, tr.paths[:q_mean])

        # Multi-block Economy composition: sovereign block feeding downstream fiscal-spread block
        bank_blk = EquationBlock(
            :domestic_bank;
            inputs=Symbol[:spread, :q_mean],
            outputs=Symbol[:funding_cost],
            params=Any[:pass_through => 0.6],
            variables=Symbol[:spread, :q_mean, :funding_cost],
            equations=Any[:pass => :(funding_cost[t] = pass_through * spread[t] + 0.01 * (1.0 - q_mean[t]))],
        )
        econ_multi = Economy(blk, bank_blk; name=:sovereign_bank_loop,
                             metadata=Pair{Symbol,Any}[:ge_exogenous => Dict(:r_f => 0.017)])
        ss_m = steady_state(econ_multi)
        @test ss_m.converged && isfinite(ss_m.aggregates[:funding_cost])
        @test ss_m.aggregates[:funding_cost] >= 0.0
    end

    # ── 2. Arellano (2008) Canonical 1-Period Debt Calibration & Diagnostics ─
    @testset "Presets.arellano_2008 Canonical Moments, Laffer Curve & Event Study" begin
        econ_ar = Presets.arellano_2008(; n_b=121, n_y=21, tol=1e-6, max_iter=400)
        sol_ar = solve(econ_ar)
        @test sol_ar.converged
        @test sol_ar.residual < 1e-6
        @test all(x -> 0.0 <= x <= 1.0 / (1.0 + 0.017) + 1e-10, sol_ar.q)

        # Bond price increases with output (countercyclical default risk) and decreases with debt
        ny_ar = length(sol_ar.block.income.states)
        ib_debt = findfirst(x -> x <= -0.15, sol_ar.block.b_grid)
        @test sol_ar.q[ib_debt, end] >= sol_ar.q[ib_debt, 1] - 1e-12
        @test sol_ar.q[end, cld(ny_ar, 2)] >= sol_ar.q[1, cld(ny_ar, 2)] - 1e-12

        mom = sovereign_moments(sol_ar; T_sim=25_000, burnin=1_000, n_paths=4, seed=2026)
        @test 0.005 < mom.default_rate_ann < 0.08
        @test mom.mean_spread_bps > 50.0
        @test mom.std_spread_bps > 20.0
        @test mom.mean_debt_to_gdp > 0.02
        @test mom.corr_spread_y < 0.0
        @test mom.corr_tby_y < 0.0
        @test mom.rel_std_c_y > 1.0

        # Debt Laffer curve: hump-shaped revenue with wrong-side rollover-risk region
        lc = debt_laffer_curve(sol_ar, cld(ny_ar, 2))
        @test lc isa DebtLafferCurve
        @test lc.peak_b < 0.0 && lc.peak_revenue > 0.0
        @test any(lc.laffer_region)

        # Default event study: output depressed at t = 0 and spread elevated pre-default
        ev = default_event_study(sol_ar; pre_window=8, post_window=6, T_sim=40_000, burnin=1_000, seed=2026)
        @test ev isa SovereignEventStudy
        @test ev.n_events >= 10
        i0 = findfirst(==(0), ev.horizons)
        im1 = findfirst(==(-1), ev.horizons)
        @test ev.output[i0] < ev.output[1]
        @test isfinite(ev.spread_bps[im1]) && ev.spread_bps[im1] > mom.mean_spread_bps

        # Symmetric 1-arg / 2-arg publication report rendering
        for obj in (sol_ar, mom, lc, ev)
            s = sprint(report, obj)
            @test !isempty(s)
        end
    end

    # ── 3. Chatterjee & Eyigungor (2012) Long-Term Debt & 1T == NT Simulation ─
    @testset "Presets.chatterjee_eyigungor_2012 Long-Term Debt Convergence & 1T == NT" begin
        econ_ce = Presets.chatterjee_eyigungor_2012(; n_b=101, n_y=15, tol=1e-5, max_iter=500, damping=0.25)
        sol_ce = solve(econ_ce)
        @test sol_ce.converged
        @test sol_ce.residual < 1e-5
        # Monotone / smooth tail convergence without limit-cycle blowup
        @test sol_ce.residual_history[end] < 0.1 * sol_ce.residual_history[1]

        mom_ce = sovereign_moments(sol_ce; T_sim=20_000, burnin=1_000, n_paths=4, seed=1006)
        # Long-term debt sustains dramatically higher debt-to-quarterly-GDP (~40-80%) than 1-period debt
        @test 0.35 < mom_ce.mean_debt_to_gdp < 0.90
        @test mom_ce.mean_spread_bps > 100.0
        @test mom_ce.std_spread_bps > 50.0
        @test mom_ce.corr_spread_y < 0.0
        @test mom_ce.default_rate_ann > 0.005

        # 1T == NT RNG-invariant simulation check (seed reproducibility & path-stream invariance)
        sim_a = simulate(sol_ce; T_sim=500, burnin=100, n_paths=4, seed=777)
        sim_b = simulate(sol_ce; T_sim=500, burnin=100, n_paths=4, seed=777)
        @test sim_a.y == sim_b.y
        @test sim_a.b == sim_b.b
        @test isequal(sim_a.q, sim_b.q)
        @test isequal(sim_a.spread, sim_b.spread)
        @test sim_a.default_event == sim_b.default_event

        # Verify path 1 of multi-path simulation equals single-path simulation seeded identically
        sim_1 = simulate(sol_ce; T_sim=500, burnin=100, n_paths=1, seed=777)
        @test size(sim_a.y) == (500, 4)
        @test sim_a.y[:, 1] == sim_1.y
        @test sim_a.b[:, 1] == sim_1.b
    end

    # ── 4. Hatchondo-Martinez-Sapriza (2010) Interpolation vs Discrete Sawtooth
    @testset "Hatchondo-Martinez :interpolated Sawtooth Elimination, Taste Shocks & Primitives" begin
        # Compare coarse :discrete vs :interpolated on the exact same coarse grid (n_b=35, n_y=9)
        econ_hm_interp = Presets.hatchondo_martinez_2009(;
            n_b=35, n_y=9, mode=:interpolated, init_horizon=25, damping=0.25, max_iter=300, tol=1e-5,
        )
        econ_hm_disc = Presets.hatchondo_martinez_2009(;
            n_b=35, n_y=9, mode=:discrete, init_horizon=25, damping=0.25, max_iter=300, tol=1e-5,
        )
        sol_interp = solve(econ_hm_interp)
        sol_disc = solve(econ_hm_disc)
        @test sol_interp.converged
        @test sol_disc.converged

        # Quantify sawtooth roughness of q(b', y) at median income via max step jump max |Δq|
        iy_mid = cld(9, 2)
        q_interp_mid = sol_interp.q[:, iy_mid]
        q_disc_mid = sol_disc.q[:, iy_mid]
        max_jump_interp = maximum(abs.(diff(q_interp_mid)))
        max_jump_disc = maximum(abs.(diff(q_disc_mid)))
        # Continuous-y' cutoff integration eliminates discrete step-function jumps
        @test max_jump_interp < max_jump_disc

        # Mode 4: Dvorkin et al. (2021) extreme-value Logit taste shocks
        blk_ts = EndogenousPricingBlock(;
            name=:sov_ts, n_b=41, b_min=-0.60, b_max=0.05, n_y=9,
            delta=0.05, coupon=0.03, default_cost=ProportionalCost(0.08),
            lender=RiskNeutralLender(0.01), mode=:taste_shocks,
            sigma_b=0.01, sigma_d=0.01, damping=0.5, max_iter=300, tol=1e-5,
        )
        sol_ts = solve(blk_ts)
        @test sol_ts.converged && sol_ts.residual < 1e-5
        mom_ts = sovereign_moments(sol_ts; T_sim=4_000, burnin=500, n_paths=2, seed=99)
        @test isfinite(mom_ts.mean_spread_bps) && mom_ts.mean_spread_bps > 0.0

        # Risk-averse lender kernel produces strictly higher default-risk spreads than risk-neutral
        blk_rn = EndogenousPricingBlock(;
            name=:sov_rn, n_b=41, b_min=-0.45, b_max=0.05, n_y=11,
            default_cost=ArellanoCost(0.969), lender=RiskNeutralLender(0.017),
            mode=:interpolated, max_iter=250, tol=1e-5,
        )
        blk_ra = EndogenousPricingBlock(;
            name=:sov_ra, n_b=41, b_min=-0.45, b_max=0.05, n_y=11,
            default_cost=ArellanoCost(0.969), lender=RiskAverseLender(0.017, 12.0),
            mode=:interpolated, max_iter=250, tol=1e-5,
        )
        sol_rn = solve(blk_rn)
        sol_ra = solve(blk_ra)
        @test sol_rn.converged && sol_ra.converged
        # Lower bond prices (higher risk premia) in the risky debt region under risk-averse lenders
        @test mean(sol_ra.q[1:25, :]) < mean(sol_rn.q[1:25, :])

        # Modular default costs: ArellanoCost, QuadraticCost, ProportionalCost, CallableDefaultCost
        @test default_output(ArellanoCost(0.95), 1.05) == 0.95
        @test default_output(ArellanoCost(0.95), 0.90) == 0.90
        @test default_output(ProportionalCost(0.05), 1.0) ≈ 0.95
        @test default_output(QuadraticCost(-0.18819, 0.24558), 1.0) ≈ 1.0 - (-0.18819 + 0.24558)
        @test default_output(CallableDefaultCost(y -> 0.92 * y), 1.0) ≈ 0.92
    end
end
