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

@testset "Search and Matching (DMP, NK-SAM) & HANK-SAM Endogenous Markov SSJ" begin

    # ── 1. Shimer (2005) vs Hagedorn-Manovskii (2008) Amplification Puzzle ────
    @testset "Shimer (2005) vs Hagedorn-Manovskii (2008) Volatility Puzzle" begin
        e_sh = Presets.dmp_shimer_2005()
        e_hm = Presets.dmp_hagedorn_manovskii_2008()

        ss_sh = steady_state(e_sh)
        ss_hm = steady_state(e_hm)
        @test ss_sh.converged && ss_sh.residual_norm < 1e-12
        @test ss_hm.converged && ss_hm.residual_norm < 1e-12

        # Both steady states have interior job-finding/filling probabilities in (0, 1)
        idx_sh = Dict(s => i for (i, s) in enumerate(e_sh.compiled.original_endog))
        idx_hm = Dict(s => i for (i, s) in enumerate(e_hm.compiled.original_endog))
        @test 0.0 < ss_sh.original[idx_sh[:f]] < 1.0
        @test 0.0 < ss_sh.original[idx_sh[:q]] < 1.0
        @test 0.0 < ss_hm.original[idx_hm[:f]] < 1.0
        @test 0.0 < ss_hm.original[idx_hm[:q]] < 1.0
        @test 0.02 < ss_sh.original[idx_sh[:u]] < 0.15
        @test 0.02 < ss_hm.original[idx_hm[:u]] < 0.15

        sol_sh = solve(e_sh, Perturbation(; order=1))
        sol_hm = solve(e_hm, Perturbation(; order=1))
        @test is_determined(sol_sh)
        @test is_determined(sol_hm)

        # Compute unconditional log-approximated volatility ratio σ(θ/θ*)/σ(z/z*)
        std_sh = sqrt.(max.(diag(solve_lyapunov(sol_sh.G1, sol_sh.impact)), 0.0))
        std_hm = sqrt.(max.(diag(solve_lyapunov(sol_hm.G1, sol_hm.impact)), 0.0))
        ith_sh = findfirst(==("theta"), sol_sh.spec.varnames)
        iz_sh = findfirst(==("z"), sol_sh.spec.varnames)
        ith_hm = findfirst(==("theta"), sol_hm.spec.varnames)
        iz_hm = findfirst(==("z"), sol_hm.spec.varnames)

        th_ss_sh = ss_sh.original[idx_sh[:theta]]
        th_ss_hm = ss_hm.original[idx_hm[:theta]]
        amp_sh = (std_sh[ith_sh] / th_ss_sh) / std_sh[iz_sh]
        amp_hm = (std_hm[ith_hm] / th_ss_hm) / std_hm[iz_hm]

        @test isfinite(amp_sh) && 0.5 < amp_sh < 4.0
        @test isfinite(amp_hm) && amp_hm > 10.0
        @test amp_hm >= 4.0 * amp_sh

        # Positive productivity shock raises tightness and lowers unemployment
        irf_hm = irf(sol_hm, 20)
        iu_hm = findfirst(==("u"), sol_hm.spec.varnames)
        @test irf_hm.values[1, ith_hm, 1] > 0.0
        @test irf_hm.values[2, iu_hm, 1] < 0.0
    end

    # ── 2. Modular DMP Blocks: Matching, Wage Swaps, Endog Sep & Vacancy ZLB ──
    @testset "Modular Matching, Wage-Block Swapping & Vacancy ZLB Complementarity" begin
        # DRW bounded matching & check_matching_probabilities
        chk_ok = check_matching_probabilities([0.2, 0.5, 0.8], [0.4, 0.6, 0.9]; warn=false)
        @test chk_ok.valid && chk_ok.n_f_violations == 0 && chk_ok.n_q_violations == 0
        chk_bad = check_matching_probabilities([0.2, 1.15], [-0.05, 0.5]; warn=false)
        @test !chk_bad.valid && chk_bad.n_f_violations == 1 && chk_bad.n_q_violations == 1

        # Build modular DMP economy and swap all 4 wage blocks cleanly
        base_prod = EquationBlock(
            :production;
            params=Any[:rho_z => 0.95, :sigma_z => 0.007],
            variables=Symbol[:z, :mpl, :y, :n],
            shocks=Any[:eps_z => :sigma_z],
            equations=Any[
                :tfp     => :(z[t] = (1.0 - rho_z) + rho_z * z[t - 1] + eps_z[t]),
                :mpl_def => :(mpl[t] = z[t]),
                :output  => :(y[t] = z[t] * n[t]),
            ],
        )

        # Hall (2005) wage norm vs Nash: wage stickiness amplifies tightness volatility
        e_nash = Economy(
            drw_matching_block(; nu=1.27),
            dmp_labor_flow_block(; s_bar=0.034),
            dmp_job_creation_block(; kappa_v=0.40, beta=0.99),
            nash_wage_block(; eta=0.50, b_ui=0.70, kappa_v=0.40),
            base_prod;
            name=:dmp_nash_cmp, compile_now=true,
        )
        e_hall = Economy(
            drw_matching_block(; nu=1.27),
            dmp_labor_flow_block(; s_bar=0.034),
            dmp_job_creation_block(; kappa_v=0.40, beta=0.99),
            hall_wage_norm_block(; gamma_w=0.85, eta=0.50, b_ui=0.70, kappa_v=0.40),
            base_prod;
            name=:dmp_hall_cmp, compile_now=true,
        )
        e_gt = Economy(
            drw_matching_block(; nu=1.27),
            dmp_labor_flow_block(; s_bar=0.034),
            dmp_job_creation_block(; kappa_v=0.40, beta=0.99),
            gertler_trigari_wage_block(; lambda_w=0.75, eta=0.50, b_ui=0.70, beta=0.99, s_bar=0.034, kappa_v=0.40),
            base_prod;
            name=:dmp_gt_cmp, compile_now=true,
        )
        e_endog_sep = Economy(
            drw_matching_block(; nu=1.27),
            dmp_labor_flow_block(; s_bar=0.034, endogenous_separation=true, sep_elasticity=2.0),
            dmp_job_creation_block(; kappa_v=0.40, beta=0.99),
            nash_wage_block(; eta=0.50, b_ui=0.70, kappa_v=0.40),
            base_prod;
            name=:dmp_endog_sep, compile_now=true,
        )

        # Analytical initial guess close to equilibrium for clean Dogleg convergence
        guess_base = Dict(
            :z => 1.0, :mpl => 1.0, :s => 0.034, :theta => 1.0, :q => 0.58, :f => 0.58,
            :u => 0.056, :n => 0.944, :v => 0.056, :m => 0.032, :J => 0.69,
            :w => 0.95, :w_star => 0.95, :y => 0.944,
        )
        for econ in (e_nash, e_hall, e_gt, e_endog_sep)
            ig = Float64[get(guess_base, s, 0.5) for s in econ.compiled.endog]
            ss = steady_state(econ; initial_guess=ig)
            @test ss.converged && ss.residual_norm < 1e-10
            sol = solve(econ, Perturbation(; order=1); ss=ss)
            @test is_determined(sol)
        end

        ig_n = Float64[get(guess_base, s, 0.5) for s in e_nash.compiled.endog]
        ig_h = Float64[get(guess_base, s, 0.5) for s in e_hall.compiled.endog]
        sol_n = solve(e_nash, Perturbation(; order=1); ss=steady_state(e_nash; initial_guess=ig_n))
        sol_h = solve(e_hall, Perturbation(; order=1); ss=steady_state(e_hall; initial_guess=ig_h))
        irf_n = irf(sol_n, 15)
        irf_h = irf(sol_h, 15)
        ith_n = findfirst(==("theta"), sol_n.spec.varnames)
        ith_h = findfirst(==("theta"), sol_h.spec.varnames)
        @test irf_h.values[1, ith_h, 1] > irf_n.values[1, ith_n, 1]

        # Vacancy ZLB complementarity `(v[t] >= 0) ⟂ :free_entry` via OccBin
        e_zlb = Presets.dmp_hagedorn_manovskii_2008(; vacancy_zlb=true)
        ss_zlb = steady_state(e_zlb)
        @test any(c -> c.label === :vacancy_zlb && c.kind === :complementarity && c.target_eq === :free_entry,
                  e_zlb.compiled.lowered_ir.blocks[1].constraints)
        shocks_crisis = zeros(25, 1)
        shocks_crisis[1, 1] = -8.0
        ob = occbin_solve(e_zlb, shocks_crisis; ss=ss_zlb, n_periods=25)
        iv_zlb = findfirst(==(:v), e_zlb.compiled.endog)
        v_lin_levels = ss_zlb.values[iv_zlb] .+ ob.linear_path[:, iv_zlb]
        v_pw_levels = ss_zlb.values[iv_zlb] .+ ob.piecewise_path[:, iv_zlb]
        @test ob.converged
        @test sum(ob.regime_history) > 0
        @test minimum(v_lin_levels) < 0.0
        @test minimum(v_pw_levels) >= -1e-9
    end

    # ── 3. Endogenous-Transition Fake-News SSJ vs Nonlinear FD (< 1e-7) ───────
    @testset "Endogenous Markov Fake-News SSJ Equivalence (T = 200) & @agent Integration" begin
        hh_blk = Presets.hank_sam_gkn(; endogenous_risk=true, n_a=35, block_only=true)
        ss_inputs = Dict{Symbol,Float64}(
            :r   => hh_blk.params[:r_ss],
            :w   => 1.0,
            :tau => hh_blk.params[:r_ss] * hh_blk.params[:b_supply],
            :f   => hh_blk.process.f_ss,
            :s   => hh_blk.process.s_ss,
        )
        T_h = 200
        dx = 1e-4
        J_fn = block_jacobian(hh_blk, T_h; inputs=ss_inputs, params=hh_blk.params, eps=dx)

        # Verify fake-news Jacobian columns match brute-force nonlinear central-FD `block_transition`
        check_cols = (1, 2, 10, 40, 100)
        for inp in (:f, :s, :r, :w)
            for s_col in check_cols
                p_plus = Dict{Symbol,Vector{Float64}}(k => fill(v, T_h) for (k, v) in ss_inputs)
                p_minus = Dict{Symbol,Vector{Float64}}(k => fill(v, T_h) for (k, v) in ss_inputs)
                p_plus[inp][s_col] += dx
                p_minus[inp][s_col] -= dx
                out_p = block_transition(hh_blk, p_plus, ss_inputs, hh_blk.params, T_h)
                out_m = block_transition(hh_blk, p_minus, ss_inputs, hh_blk.params, T_h)
                for o in (:A, :C)
                    fd_col = (out_p[o] .- out_m[o]) ./ (2.0 * dx)
                    fn_col = J_fn[(o, inp)][:, s_col]
                    err = maximum(abs.(fn_col .- fd_col))
                    @test err < 1e-7
                end
            end
        end

        # Precautionary-savings signs: lower job-finding f raises desired savings A (J_{A,f} < 0) and cuts C (J_{C,f} > 0)
        @test J_fn[(:A, :f)][1, 1] < 0.0
        @test J_fn[(:C, :f)][1, 1] > 0.0
        # Higher separation risk s raises desired savings A (J_{A,s} > 0) and cuts C (J_{C,s} < 0)
        @test J_fn[(:A, :s)][1, 1] > 0.0
        @test J_fn[(:C, :s)][1, 1] < 0.0

        # Declarative `@agent` with `TwoStateEmployment` and 3-state job-ladder `MarkovTransition`
        proc_emp = TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034, u_income=0.4, e_income=1.0)
        @test size(evaluate_transition(proc_emp, Dict(:f => 0.30, :s => 0.05))) == (2, 2)
        @test all(isapprox.(sum(evaluate_transition(proc_emp, Dict(:f => 0.30, :s => 0.05)); dims=2), 1.0; atol=1e-12))

        ladder = MarkovTransition(
            [0.4, 1.0, 1.5],
            inp -> begin
                f = clamp(get(inp, :f, 0.4), 1e-4, 0.99)
                s = clamp(get(inp, :s, 0.04), 1e-4, 0.99)
                p_up = 0.25 * f
                Float64[
                    1.0 - f  f                  0.0
                    s        1.0 - s - p_up     p_up
                    s        0.05               0.95 - s
                ]
            end;
            inputs=[:f, :s],
            default_inputs=Dict(:f => 0.4, :s => 0.04),
        )
        Pi_lad = evaluate_transition(ladder, Dict(:f => 0.3, :s => 0.05))
        @test size(Pi_lad) == (3, 3)
        @test all(isapprox.(sum(Pi_lad; dims=2), 1.0; atol=1e-12))
        @test length(discretize_process(ladder).states) == 3

        sam_hh = @agent SamHousehold begin
            @time discrete infinite
            @inputs r, w, f, s
            @outputs A, C
            @parameters begin
                beta = 0.96
                gamma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 12.0] grid=UniformGrid(18)
            end
            @shocks begin
                e ~ TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034, u_income=0.4, e_income=1.0)
            end
            @controls c
            @objective discount=beta flow=((c^(1.0 - gamma) - 1.0) / (1.0 - gamma))
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @constraints begin
                a >= 0.0
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        in_ag = Dict(:r => 0.015, :w => 1.0, :f => 0.45, :s => 0.034)
        ss_ag = block_steady_state(sam_hh, in_ag, block_parameters(sam_hh))
        @test isfinite(ss_ag[:A]) && isfinite(ss_ag[:C]) && ss_ag[:C] > 0.0
        paths_ag = Dict(
            :r => fill(0.015, 6), :w => fill(1.0, 6),
            :f => [0.35, 0.40, 0.45, 0.45, 0.45, 0.45], :s => fill(0.034, 6),
        )
        tr_ag = block_transition(sam_hh, paths_ag, in_ag, block_parameters(sam_hh), 6)
        @test length(tr_ag[:A]) == 6 && tr_ag[:C][1] < ss_ag[:C]
    end

    # ── 4. HANK-SAM Endogenous Precautionary-Savings Amplification ────────────
    @testset "Presets.hank_sam_gkn Precautionary-Savings Amplification" begin
        econ_endo = Presets.hank_sam_gkn(; endogenous_risk=true, n_a=40)
        econ_fixed = Presets.hank_sam_gkn(; endogenous_risk=false, n_a=40)

        ss_endo = steady_state(econ_endo)
        ss_fixed = steady_state(econ_fixed)
        @test ss_endo.converged && ss_fixed.converged
        # Exact steady-state invariance between endogenous-risk and fixed-risk benchmarks
        @test isapprox(ss_endo.aggregates[:C], ss_fixed.aggregates[:C]; atol=1e-10)
        @test isapprox(ss_endo.aggregates[:A], ss_fixed.aggregates[:A]; atol=1e-10)
        @test isapprox(ss_endo.prices[:r], ss_fixed.prices[:r]; atol=1e-10)

        sol_endo = solve(econ_endo, SSJ(; T_horizon=60, n_reduced=12); ss=ss_endo)
        sol_fixed = solve(econ_fixed, SSJ(; T_horizon=60, n_reduced=12); ss=ss_fixed)

        dC_endo = sol_endo.irf_paths[:m_shock][:C]
        dC_fixed = sol_fixed.irf_paths[:m_shock][:C]
        df_endo = sol_endo.irf_paths[:m_shock][:f]

        # Contractionary monetary shock reduces job-finding rate and lowers consumption
        @test df_endo[1] < 0.0
        @test dC_fixed[1] < 0.0
        @test dC_endo[1] < 0.0
        # Endogenous job-loss risk strictly amplifies the consumption drop via precautionary saving
        @test abs(dC_endo[1]) > abs(dC_fixed[1])
        @test abs(sum(dC_endo[1:12])) > abs(sum(dC_fixed[1:12]))

        # Nonlinear MIT transition path converges cleanly
        m_path = [0.0025 * 0.75^(t - 1) for t in 1:16]
        tr_endo = transition(econ_endo, Dict(:m_shock => m_path); ss=ss_endo, max_iter=12, tol=1e-5)
        @test tr_endo.converged
        @test tr_endo.paths[:C][1] < ss_endo.aggregates[:C]
    end

    # ── 5. CET (2016) Alternating-Offer NK-SAM: Determinacy, IRFs & SMC ───────
    @testset "Presets.cet_2016_sam Determinacy, IRFs & SMC Estimation Smoke" begin
        econ_cet = Presets.cet_2016_sam()
        ss_cet = steady_state(econ_cet)
        @test ss_cet.converged && ss_cet.residual_norm < 1e-12

        sol_cet = solve(econ_cet, Perturbation(; order=1); ss=ss_cet)
        @test is_determined(sol_cet)

        irf_cet = irf(sol_cet, 20)
        iy = findfirst(==("y"), sol_cet.spec.varnames)
        iu = findfirst(==("u"), sol_cet.spec.varnames)
        ipi = findfirst(==("pi"), sol_cet.spec.varnames)
        iz_s = findfirst(==(:eps_z), sol_cet.spec.exog)
        im_s = findfirst(==(:eps_m), sol_cet.spec.exog)

        # Positive TFP raises output and lowers inflation; contractionary monetary lowers y, pi and raises u
        @test irf_cet.values[1, iy, iz_s] > 0.0
        @test irf_cet.values[1, ipi, iz_s] < 0.0
        @test irf_cet.values[1, iy, im_s] < 0.0
        @test irf_cet.values[1, ipi, im_s] < 0.0
        @test irf_cet.values[2, iu, im_s] > 0.0

        # Synthetic data + EstimationProblem SMC smoke test
        rng = Random.Xoshiro(202604)
        sim_cet = simulate(sol_cet, 80; rng=rng)
        Y_obs = hcat(sim_cet[:, iy], sim_cet[:, ipi]) .+ 0.0005 .* randn(rng, 80, 2)
        obs = ObservationModel(
            [:y, :pi];
            measurement_error=[0.0005, 0.0005],
        )
        priors = PriorSpec([
            :kappa_p => BetaMS(0.08, 0.02),
            :phi_pi  => NormalMS(1.50, 0.15; lower=1.05, upper=3.0),
        ])
        ep = EstimationProblem(econ_cet, obs, Y_obs; priors=priors, param_names=[:kappa_p, :phi_pi])
        res_smc = estimate(ep, SMC(; n_smc=30, n_mh_steps=1); rng=rng)
        @test res_smc isa BayesianDSGE
        @test all(isfinite, res_smc.theta_draws)
        @test isfinite(res_smc.log_marginal_likelihood)
    end
end
