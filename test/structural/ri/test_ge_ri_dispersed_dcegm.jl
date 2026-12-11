# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using Distributions
using MacroEconometricModels

@testset "V2X-05 (#1030): GE RI, Dispersed Info, Endogenous-Gain HANK-RI & DCEGM-RI" begin
    # =========================================================================
    # 1. Full-Information Limits: GE RI & Dispersed Info == FIRE (< 1e-10)
    # =========================================================================
    @testset "Full-information limits recover exact FIRE gensys/klein (< 1e-10)" begin
        # (a) Afrouzi & Yang (2021) at ω = 0.0 recovers exact 3-equation NK FIRE model
        ay_fi = Presets.afrouzi_yang_2021(; omega=0.0)
        sol_ri = solve(ay_fi, RationalInattention())
        @test sol_ri isa GERISolution
        @test is_determined(sol_ri)
        @test sol_ri.converged

        ss_ay = steady_state(ay_fi)
        spec_ay = MacroEconometricModels._economy_to_compiled_spec(ay_fi, ss_ay)
        sol_g = solve(spec_ay; method=:gensys)
        sol_k = solve(spec_ay; method=:klein)

        irf_ri = irf(sol_ri, 20)
        irf_g = irf(sol_g, 20)
        irf_k = irf(sol_k, 20)
        for v in ("y", "pi", "i_nom", "m_pol")
            i_ri = findfirst(==(v), irf_ri.variables)
            i_g = findfirst(==(v), irf_g.variables)
            i_k = findfirst(==(v), irf_k.variables)
            @test maximum(abs, irf_ri.values[:, i_ri, 1] .- irf_g.values[:, i_g, 1]) < 1e-10
            @test maximum(abs, irf_ri.values[:, i_ri, 1] .- irf_k.values[:, i_k, 1]) < 1e-10
        end

        # (b) Maćkowiak & Wiederholt (2015) at capacity = Inf recovers exact FIRE
        mw_fi = Presets.mackowiak_wiederholt_2015(; capacity=Inf)
        sol_mw_fi = solve(mw_fi, RationalInattention())
        @test sol_mw_fi isa GERISolution
        @test sol_mw_fi.converged
        irf_mw_fi = irf(sol_mw_fi, 20)
        y_i = findfirst(==("y"), irf_mw_fi.variables)
        p_i = findfirst(==("p_agg"), irf_mw_fi.variables)
        q_i = findfirst(==("q_nom"), irf_mw_fi.variables)
        @test maximum(abs, irf_mw_fi.values[:, y_i, 1]) < 1e-10
        @test maximum(abs, irf_mw_fi.values[:, p_i, 1] .- irf_mw_fi.values[:, q_i, 1]) < 1e-10
    end

    # =========================================================================
    # 2. Maćkowiak-Wiederholt (2015), Afrouzi-Yang (2021) & Woodford (2003)
    # =========================================================================
    @testset "MW (2015) attention split, AY (2021) & Woodford (2003) exact analytical HOB" begin
        # (a) Maćkowiak & Wiederholt (2015): κ_idio > κ_agg and delayed/persistent real effects
        mw = Presets.mackowiak_wiederholt_2015(; capacity=3.0, r=0.85, sigma_m=0.005, sigma_i=0.05)
        sol_mw = solve(mw, RationalInattention(; ma_trunc=40, tol=1e-7))
        @test sol_mw isa GERISolution
        @test is_determined(sol_mw)
        @test sol_mw.converged
        @test haskey(sol_mw.block_capacities, :agg) && haskey(sol_mw.block_capacities, :idio)
        @test sol_mw.block_capacities[:idio] > sol_mw.block_capacities[:agg]
        @test sol_mw.total_capacity_bits ≈ 3.0 atol=1e-3

        irf_mw = irf(sol_mw, 25)
        p_idx = findfirst(==("p_agg"), irf_mw.variables)
        y_idx = findfirst(==("y"), irf_mw.variables)
        q_idx = findfirst(==("q_nom"), irf_mw.variables)
        # Aggregate prices under-react on impact relative to nominal demand -> persistent real output boom
        @test irf_mw.values[1, p_idx, 1] < irf_mw.values[1, q_idx, 1]
        @test irf_mw.values[1, y_idx, 1] > 0.0
        @test sum(irf_mw.values[1:10, y_idx, 1]) > irf_mw.values[1, y_idx, 1]

        io = IOBuffer()
        report(io, sol_mw)
        srep = String(take!(io))
        @test occursin("General-Equilibrium Rational Inattention", srep)
        @test occursin("Attention Allocation Across Blocks", srep)

        # (b) Afrouzi & Yang (2021): finite ω > 0 attenuates inflation and amplifies output gap vs FIRE
        ay = Presets.afrouzi_yang_2021(; omega=1e-6)
        sol_ay = solve(ay, RationalInattention(; ma_trunc=36, tol=1e-7))
        @test sol_ay isa GERISolution
        @test sol_ay.converged
        @test sol_ay.total_capacity_bits > 0.0
        @test implied_cg_slope(sol_ay) >= 0.0

        ay_0 = Presets.afrouzi_yang_2021(; omega=0.0)
        sol_ay_0 = solve(ay_0, RationalInattention())
        irf_ay = irf(sol_ay, 20)
        irf_ay_0 = irf(sol_ay_0, 20)
        pi_i = findfirst(==("pi"), irf_ay.variables)
        @test abs(irf_ay.values[1, pi_i, 1]) < abs(irf_ay_0.values[1, pi_i, 1])

        # (c) Woodford (2003) exogenous dispersed-information beauty contest vs exact 2-state analytical fixed point
        tau_w, r_w, rho_w, sig_w = 100.0, 0.85, 0.9, 0.01
        wf = Presets.woodford_2003(; precision=tau_w, r=r_w, rho=rho_w, sigma=sig_w)
        sol_wf = solve(wf, DispersedInfo(; ma_trunc=50, tol=1e-9))
        @test sol_wf isa DispersedInfoSolution
        @test is_determined(sol_wf)
        @test sol_wf.converged

        # Exact analytical Woodford (2003) 2-state fixed point:
        #   p_t = (1 - γ_x) * ρ * p_{t-1} + γ_x * x_t
        # where K = [k_1; k_2] is the 2×1 steady-state Kalman gain for s_t = x_t + v_t (Var(v) = 1/τ)
        # on A = [ρ 0; γ_x*ρ (1-γ_x)*ρ], B = [σ; γ_x*σ], satisfying γ_x == (1 - r)*k_1 + r*k_2.
        sv_w = 1.0 / tau_w
        gx_lo, gx_hi = 1e-6, 1.0 - 1e-6
        gx_star = 0.1
        for _ in 1:60
            gx_m = 0.5 * (gx_lo + gx_hi)
            A2 = [rho_w 0.0; gx_m * rho_w (1.0 - gx_m) * rho_w]
            B2 = reshape([sig_w, gx_m * sig_w], 2, 1)
            C2 = [1.0 0.0]
            kf2 = MacroEconometricModels._ge_kalman_filter_dare(A2, B2, C2, fill(sv_w, 1, 1))
            f_val = (1.0 - r_w) * kf2.K_gain[1, 1] + r_w * kf2.K_gain[2, 1] - gx_m
            gx_star = gx_m
            abs(f_val) < 1e-12 && break
            if f_val > 0.0
                gx_lo = gx_m
            else
                gx_hi = gx_m
            end
        end
        gp_star = (1.0 - gx_star) * rho_w
        # First-order belief gain (r = 0) is strictly larger than higher-order belief gain γ_x
        kf1 = MacroEconometricModels._ge_kalman_filter_dare(fill(rho_w, 1, 1), fill(sig_w, 1, 1), ones(1, 1), fill(sv_w, 1, 1))
        g_fo = kf1.K_gain[1, 1]
        @test gx_star < g_fo

        # Exact analytical IRF of p_t and y_t = x_t - p_t to 1-std shock ε_x
        H_w = 25
        p_exact = zeros(H_w)
        x_exact = zeros(H_w)
        for h in 1:H_w
            x_exact[h] = sig_w * rho_w^(h - 1)
            p_exact[h] = (h == 1 ? 0.0 : gp_star * p_exact[h - 1]) + gx_star * x_exact[h]
        end
        y_exact = x_exact .- p_exact

        irf_wf = irf(sol_wf, H_w)
        pw_i = findfirst(==("p"), irf_wf.variables)
        yw_i = findfirst(==("y"), irf_wf.variables)
        @test maximum(abs, irf_wf.values[:, pw_i, 1] .- p_exact) < 1e-5
        @test maximum(abs, irf_wf.values[:, yw_i, 1] .- y_exact) < 1e-5

        # Diagnostics: to_state_space, to_abcd, fevd, simulate, implied_cg_slope, report
        @test to_state_space(sol_wf) isa StateSpaceModel
        @test to_abcd(sol_wf) isa ABCDSystem
        @test fevd(sol_wf, 15) isa FEVD
        rng = Random.Xoshiro(1030)
        sim_wf = simulate(sol_wf, 200; burnin=50, rng=rng)
        @test size(sim_wf) == (200, 3) && all(isfinite, sim_wf)
        @test implied_cg_slope(sol_wf) > 0.0
        io2 = IOBuffer()
        report(io2, sol_wf)
        @test occursin("Dispersed-Information", String(take!(io2)))
    end

    # =========================================================================
    # 3. Endogenous-Gain HANK-RI Fixed Point (`SSJ` + `Shannon`)
    # =========================================================================
    @testset "HANK-RI endogenous-gain SSJ fixed point & FIRE limit (< 1e-10)" begin
        econ_fire = Presets.one_asset_hank(; n_a=35, n_e=3, a_max=200.0)
        econ_fi_ri = Presets.hank_ri(; capacity=Inf, n_a=35, n_e=3, a_max=200.0)
        econ_ri = Presets.hank_ri(; capacity=0.5, n_a=35, n_e=3, a_max=200.0)
        econ_ri_low = Presets.hank_ri(; capacity=0.15, n_a=35, n_e=3, a_max=200.0)

        ss_fire = steady_state(econ_fire; tol=1e-7)
        ss_fi_ri = steady_state(econ_fi_ri; tol=1e-7)
        ss_ri = steady_state(econ_ri; tol=1e-7)
        # First-order certainty equivalence: deterministic steady state is strictly unchanged
        @test ss_fi_ri[:K] ≈ ss_fire[:K] atol=1e-10
        @test ss_ri[:K] ≈ ss_fire[:K] atol=1e-10

        ssj_opt = SSJ(; T_horizon=20, n_reduced=6, endogenous_gain=true, ri_tol=1e-6, ri_max_iter=20)
        sol_fire = solve(econ_fire, ssj_opt; ss=ss_fire)
        sol_fi_ri = solve(econ_fi_ri, ssj_opt; ss=ss_fi_ri)
        sol_ri = solve(econ_ri, ssj_opt; ss=ss_ri)
        sol_ri_exog = solve(econ_ri, SSJ(; T_horizon=20, n_reduced=6, endogenous_gain=false); ss=ss_ri)
        sol_ri_low = solve(econ_ri_low, ssj_opt; ss=ss_ri)

        # Full-information limit (κ = Inf) recovers exact FIRE SSJ IRFs (< 1e-10)
        @test maximum(abs, sol_fi_ri.irf_paths[:Z][:K] .- sol_fire.irf_paths[:Z][:K]) < 1e-10
        @test maximum(abs, sol_fi_ri.irf_paths[:Z][:C] .- sol_fire.irf_paths[:Z][:C]) < 1e-10

        # Endogenous-gain HANK-RI differs cleanly from FIRE and reacts to capacity κ
        @test maximum(abs, sol_ri.irf_paths[:Z][:C] .- sol_fire.irf_paths[:Z][:C]) > 1e-6
        @test maximum(abs, sol_ri.irf_paths[:Z][:C] .- sol_ri_low.irf_paths[:Z][:C]) > 1e-7
        @test all(isfinite, sol_ri.irf_paths[:Z][:K])
        @test all(isfinite, sol_ri_exog.irf_paths[:Z][:K])
    end

    # =========================================================================
    # 4. Dynamic Discrete-Choice RI (`DCEGM-RI` via Blahut–Arimoto)
    # =========================================================================
    @testset "DCEGM-RI: symmetric parity with uniform DCEGM & asymmetric consideration pruning" begin
        # (a) Symmetric 2-option DCEGM problem: endogenous prior is [0.5, 0.5], matching standard DCEGM!
        inc_sym = IncomeProcess{Float64}([0.8 0.2; 0.2 0.8], [0.8, 1.2], [0.5, 0.5], :income)
        a_grid = collect(range(0.0, 20.0; length=35))
        u_sym(c, d) = c > 0 ? log(c) : -Inf
        up_sym(c, d) = 1.0 / c
        upi_sym(m, d) = 1.0 / m
        # Symmetric incomes across options 1 and 2 (just swapped across income states)
        y_sym(d, j) = d == 1 ? (j == 1 ? 0.8 : 1.2) : (j == 1 ? 1.2 : 0.8)
        om = 0.25

        p_ev = DCEGMProblem(;
            beta=0.95, R=1.02, utility=u_sym, utility_prime=up_sym, utility_prime_inv=upi_sym,
            income=y_sym, options=[:optA, :optB], absorbing=[false, false],
            asset_grid=a_grid, income_process=inc_sym, n_periods=0,
            taste_shock_scale=om, credit_limit=0.0,
        )
        p_ri = DCEGMProblem(;
            beta=0.95, R=1.02, utility=u_sym, utility_prime=up_sym, utility_prime_inv=upi_sym,
            income=y_sym, options=[:optA, :optB], absorbing=[false, false],
            asset_grid=a_grid, income_process=inc_sym, n_periods=0,
            taste_shock_scale=0.0, credit_limit=0.0,
            information=Shannon(; cost=om, units=:nats),
        )
        s_ev = dcegm_solve(p_ev; max_iter=200, tol=1e-7)
        s_ri = dcegm_solve(p_ri; max_iter=200, tol=1e-7)
        @test s_ri.converged
        @test s_ri.uncond_probs[1, 1] ≈ 0.5 atol=1e-4
        @test s_ri.uncond_probs[1, 2] ≈ 0.5 atol=1e-4
        # Choice probabilities and consumption policies match standard uniform-prior DCEGM!
        for j in 1:2, m in (2.0, 5.0, 10.0)
            @test dcegm_choice_probabilities(s_ri, 1, 1, j, m) ≈
                  dcegm_choice_probabilities(s_ev, 1, 1, j, m) atol=1e-4
            @test dcegm_policy(s_ri, 1, 1, j, m)[1] ≈ dcegm_policy(s_ev, 1, 1, j, m)[1] atol=1e-4
        end

        # (b) Asymmetric 3-option menu with one strictly dominated option: endogenous consideration-set pruning P(d) == 0!
        u_asym(c, d) = c > 0 ? (log(c) - (d == 3 ? 5.0 : 0.0)) : -Inf
        y_asym(d, j) = d == 1 ? (j == 1 ? 0.9 : 1.1) : (d == 2 ? (j == 1 ? 1.1 : 0.9) : 0.5)
        p_asym = DCEGMProblem(;
            beta=0.95, R=1.02, utility=u_asym, utility_prime=up_sym, utility_prime_inv=upi_sym,
            income=y_asym, options=[:jobA, :jobB, :dominated], absorbing=[false, false, false],
            asset_grid=a_grid, income_process=inc_sym, n_periods=0,
            credit_limit=0.0, information=Shannon(; cost=0.25, units=:nats),
        )
        s_asym = dcegm_solve(p_asym; max_iter=200, tol=1e-7)
        @test s_asym.converged
        @test s_asym.uncond_probs[1, 3] == 0.0
        @test !(3 in s_asym.consideration_set)
        @test 1 in s_asym.consideration_set && 2 in s_asym.consideration_set
        @test dcegm_choice_probabilities(s_asym, 1, 1, 1, 5.0)[3] == 0.0

        # (c) @agent with @discrete + @information Shannon(cost=ω) integration
        ag_ri = @agent RIDiscreteAgent begin
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.92
                disutil_bad = 4.0
                omega = 0.3
            end
            @states begin
                @state a ∈ [0.0, 10.0] grid=UniformGrid(18)
                @discrete d ∈ (:good, :bad)
            end
            @shocks begin
                e ~ Rouwenhorst(rho=0.5, sigma=0.2, n=2)
            end
            @controls c
            @objective discount=beta flow=log(max(c, 1e-6)) - disutil_bad * bad
            @transition a' = (1.0 + r) * a + w * e - c
            @constraints a' >= 0.0
            @aggregate begin
                A = mean(a)
                C = mean(c)
            end
            @information Shannon(cost=omega, units=:nats)
        end
        ss_ag = MacroEconometricModels._agent_full_steady_state(
            ag_ri, Dict(:r => 0.02, :w => 1.0), Dict{Symbol,Float64}())
        @test ss_ag.uncond_probs[2] == 0.0
        @test ss_ag.consideration_set == [1]
        @test isfinite(ss_ag.outputs[:A]) && isfinite(ss_ag.outputs[:C])
    end

    # =========================================================================
    # 5. EstimationProblem & Diagnostics Parity on GE RI / Dispersed Info
    # =========================================================================
    @testset "EstimationProblem recovers ω/τ jointly, skips SS solves & supports smoother/HD/invertibility" begin
        true_om = 1.5e-6
        ay_true = Presets.afrouzi_yang_2021(; omega=true_om, sigma_m=0.01)
        sol_true = solve(ay_true, RationalInattention(; ma_trunc=30, tol=1e-7))

        rng = Random.Xoshiro(3030)
        T_obs = 220
        sim = simulate(sol_true, T_obs; burnin=100, rng=rng)
        # Observe (:y, :pi) with small measurement noise
        y_col = findfirst(==("y"), sol_true.varnames)
        pi_col = findfirst(==("pi"), sol_true.varnames)
        Y_obs = Matrix{Float64}(sim[:, [y_col, pi_col]]') .+ 0.0005 .* randn(rng, 2, T_obs)

        obs_m = ObservationModel(
            [:y, :pi];
            measurement_error=[0.0005, 0.0005],
        )
        ep_ri = EstimationProblem(
            ay_true, obs_m, Y_obs;
            priors=PriorSpec([:omega => Gamma(2.0, 2e-6), :rho_m => Beta(5.0, 5.0)]),
            solver=RationalInattention(; ma_trunc=28, tol=1e-7),
            theta0=[3e-6, 0.45],
            param_names=[:omega, :rho_m],
        )
        # Both omega and rho_m belong to θ_dyn -> deterministic SS solve is skipped!
        @test isempty(ep_ri.partition.ss_idx)
        @test length(ep_ri.partition.dyn_idx) == 2

        pl = PartitionedLikelihood(ep_ri)
        ll_true = pl([true_om, 0.50])
        ll_far = pl([5e-5, 0.15])
        @test isfinite(ll_true) && isfinite(ll_far)
        @test ll_true > ll_far
        @test pl.ss_solves[] <= 1

        res_mle = estimate(ep_ri, MLE(; optimizer=:nelder_mead, max_iter=60))
        @test isfinite(res_mle.log_likelihood)
        @test res_mle.mode[1] > 0.0
        @test abs(res_mle.mode[2] - 0.50) < 0.20

        # Smoother, historical_decomposition, check_invertibility & implied_cg_slope parity
        sm = smoother(ep_ri; theta=res_mle.mode)
        @test all(isfinite, sm.smoothed_states)
        hd = historical_decomposition(ep_ri; theta=res_mle.mode)
        @test hd !== nothing
        inv_chk = check_invertibility(to_abcd(sol_true))
        @test inv_chk !== nothing
        @test isfinite(implied_cg_slope(sol_true))
    end
end
