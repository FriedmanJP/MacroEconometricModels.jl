# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Random
using Statistics
using Distributions
using MacroEconometricModels

const M = MacroEconometricModels

@testset "RA Evaluation v2.2.1 Fixes (#1130, #1131, #1132, #1134, #1135)" begin

    # =========================================================================
    # #1130: Perturbation(order>=2), Projection & lagged @observe estimation
    # =========================================================================
    @testset "#1130: Order>=2 Perturbation, Projection, SSJ & Lagged @observe Estimation" begin
        # 1a. Exact linear AR(1) oracle: 2nd-order perturbation PF matches 1st-order Kalman LL
        #     (verifies hx[:, n_s+1:end] shock loading is not zeroed or double-scaled by Q = I)
        ar1 = @model EvalAR1_1130 begin
            @parameters begin
                ρ = 0.80
                σ = 0.05
            end
            @variables y
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :ar => y[t] = ρ * y[t - 1] + ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end

        sol1 = solve(ar1, Perturbation(; order=1))
        sol2 = solve(ar1, Perturbation(; order=2))
        @test sol1 isa DSGESolution{Float64}
        @test sol2 isa PerturbationSolution{Float64}

        obs_lvl = @observe EvalAR1ObsLvl begin
            @parameters σ_me = 0.02
            y_obs[t] ~ y[t] + Normal(0, σ_me)
        end

        comp1 = compile_observation(obs_lvl, sol1; T_obs=25, econ=ar1)
        comp2 = compile_observation(obs_lvl, sol2; T_obs=25, econ=ar1)
        @test size(comp2.Z) == size(comp1.Z) == (1, 1)
        @test comp2.Z ≈ comp1.Z atol=1e-12
        @test comp2.d ≈ comp1.d atol=1e-12
        @test comp2.H ≈ comp1.H atol=1e-12
        @test comp2.impact ≈ comp1.impact atol=1e-10
        @test comp2.G1 ≈ comp1.G1 atol=1e-10
        @test comp2.Q ≈ Matrix{Float64}(I, 1, 1) atol=1e-12

        # Simulate deterministic data from true AR(1) + measurement noise
        rng = Xoshiro(11301)
        T_sim = 30
        sim_y = simulate(sol1, T_sim; rng=rng)
        Y_lvl = sim_y .+ 0.02 .* randn(rng, T_sim, 1)
        Y_diff = vcat(zeros(1, 1), diff(sim_y; dims=1)) .+ 0.02 .* randn(rng, T_sim, 1)

        # Direct exact Kalman LL vs 2nd-order Pruned PF LL (level observation)
        nss_lvl = M._build_nonlinear_state_space(sol2, comp2.Z, comp2.d, comp2.H)
        ll_kf_lvl = M._kalman_loglikelihood(comp1.state_space, Matrix{Float64}(Y_lvl'))
        ws_lvl = M._allocate_pf_workspace(Float64, size(comp2.Z, 2), 1, 1, 1500;
                                          nv=size(sol2.hx, 2), nx=length(sol2.state_indices),
                                          order=2)
        ll_pf_lvl = M._bootstrap_particle_filter!(ws_lvl, nss_lvl, Matrix{Float64}(Y_lvl'),
                                                  T_sim; rng=Xoshiro(11302))
        @test isfinite(ll_kf_lvl)
        @test isfinite(ll_pf_lvl)
        @test abs(ll_pf_lvl - ll_kf_lvl) < 0.75

        # 1b. Lagged @observe (dy[t] ~ y[t] - y[t-1]) on Perturbation(order=2):
        #     PF lag-block shifting [y_t; y_{t-1}] must match exact augmented Kalman LL!
        obs_lag = @observe EvalAR1ObsLag begin
            @parameters σ_me = 0.02
            dy_obs[t] ~ (y[t] - y[t - 1]) + Normal(0, σ_me)
        end
        comp1_lag = compile_observation(obs_lag, sol1; T_obs=T_sim, econ=ar1)
        comp2_lag = compile_observation(obs_lag, sol2; T_obs=T_sim, econ=ar1)
        @test size(comp2_lag.Z) == size(comp1_lag.Z) == (1, 2)
        @test comp2_lag.Z ≈ [1.0 -1.0] atol=1e-12
        @test comp2_lag.G1 ≈ comp1_lag.G1 atol=1e-10
        @test comp2_lag.impact ≈ comp1_lag.impact atol=1e-10

        nss_lag = M._build_nonlinear_state_space(sol2, comp2_lag.Z, comp2_lag.d, comp2_lag.H)
        ll_kf_lag = M._kalman_loglikelihood(comp1_lag.state_space, Matrix{Float64}(Y_diff'))
        ws_lag = M._allocate_pf_workspace(Float64, size(comp2_lag.Z, 2), 1, 1, 1500;
                                          nv=size(sol2.hx, 2), nx=length(sol2.state_indices),
                                          order=2)
        ll_pf_lag = M._bootstrap_particle_filter!(ws_lag, nss_lag, Matrix{Float64}(Y_diff'),
                                                  T_sim; rng=Xoshiro(11303))
        @test isfinite(ll_kf_lag)
        @test isfinite(ll_pf_lag)
        @test abs(ll_pf_lag - ll_kf_lag) < 0.75

        # 1c. End-to-end nonlinear RBC Perturbation(order=2) + lagged @observe + SMC2
        rbc_nl = @model EvalRBC_1130 begin
            @parameters begin
                β = 0.98
                α = 0.36
                δ = 0.10
                ρ = 0.85
                σ = 0.02
            end
            @variables c, k, a
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(a[t + 1]) * k[t]^(α - 1) + 1 - δ)]
                :res   => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
                :tfp   => a[t] = ρ * a[t - 1] + ε[t]
            end
            @steady_state begin
                local rk = 1 / β - 1 + δ
                k = (α / rk)^(1 / (1 - α))
                a = 0.0
                c = k^α - δ * k
            end
        end

        sol2_rbc = solve(rbc_nl, Perturbation(; order=2))
        sim_rbc = simulate(sol2_rbc, 25; rng=Xoshiro(11304))
        c_idx = findfirst(==("c"), sol2_rbc.spec.varnames)
        dc_data = vcat(zeros(1, 1), diff(sim_rbc[:, c_idx:c_idx]; dims=1)) .+
                  0.005 .* randn(Xoshiro(11305), 25, 1)

        obs_rbc_lag = @observe EvalRBCLagObs begin
            @parameters σ_me = 0.005
            dc_obs[t] ~ (c[t] - c[t - 1]) + Normal(0, σ_me)
        end
        pr_rbc = @priors begin
            ρ ~ BetaMS(0.80, 0.08) in (0.2, 0.96)
        end

        prob_smc2 = EstimationProblem(rbc_nl, obs_rbc_lag, dc_data;
                                      priors=pr_rbc, solver=Perturbation(; order=2))
        res_smc2 = estimate(prob_smc2, SMC2(; n_smc=16, n_particles=40, n_mh_steps=1);
                            rng=Xoshiro(11306))
        @test res_smc2 isa BayesianDSGE{Float64}
        @test isfinite(res_smc2.log_marginal_likelihood)
        @test size(res_smc2.theta_draws) == (16, 1)
        @test all(isfinite, res_smc2.theta_draws)
        @test all(0.2 .<= res_smc2.theta_draws .<= 0.96)

        # 1d. compile_observation on ProjectionSolution (with lagged @observe) & SSJEconomySolution
        proj_rbc = collocation_solver(rbc_nl; grid=:tensor, degree=2, n_quad=3, max_iter=60)
        comp_proj = compile_observation(obs_rbc_lag, proj_rbc; T_obs=15, econ=rbc_nl)
        @test size(comp_proj.Z) == (1, 2 * length(proj_rbc.steady_state))
        @test comp_proj.Z[1, c_idx] ≈ 1.0 atol=1e-12
        @test comp_proj.Z[1, length(proj_rbc.steady_state) + c_idx] ≈ -1.0 atol=1e-12
        @test all(isfinite, comp_proj.H)

        # ProjectionSolution PF with lagged @observe runs cleanly without DimensionMismatch
        pss_lag = M._build_projection_state_space(proj_rbc, comp_proj.Z, comp_proj.d, comp_proj.H)
        ws_proj = M._allocate_pf_workspace(
            Float64, size(comp_proj.Z, 2), 1, 1, 40;
            proj_nx=length(proj_rbc.state_indices),
            proj_n_basis=proj_rbc.n_basis,
            proj_max_degree=maximum(proj_rbc.multi_indices),
            proj_n_vars=length(proj_rbc.steady_state))
        ll_proj = M._bootstrap_particle_filter!(ws_proj, pss_lag, Matrix{Float64}(dc_data[1:15, :]'),
                                                15; rng=Xoshiro(11307))
        @test isfinite(ll_proj)

        # SSJEconomySolution compile_observation uses sol.impact (not removed .B field)
        hh_1130 = @agent HH1130 begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters β = 0.96 γ = 2.0
            @states begin
                @state a ∈ [0.0, 30.0] grid=DoubleExpGrid(30)
            end
            @shocks begin
                e ~ Rouwenhorst(0.9, 0.2, 2)
            end
            @controls c
            @objective discount=β flow=(c^(1.0 - γ) / (1.0 - γ))
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        firms_1130 = @block Firms1130 begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters α = 0.36 δ = 0.08 L_bar = 1.0
            @equations begin
                :r => r[t] = α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0) - δ
                :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
                :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
            end
        end
        clear_1130 = @block Clear1130 begin
            @inputs A, K
            @outputs K_mkt
            @equations begin
                :K_mkt => K_mkt[t] = A[t] - K[t]
            end
        end
        econ_ha_1130 = Economy(firms_1130, hh_1130, clear_1130;
                               name=:EvalHA1130,
                               unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                               exogenous=(Z=1.0,),
                               shock_rho=0.9, shock_sigma=0.01)
        ss_ha_1130 = steady_state(econ_ha_1130; tol=1e-6)
        sol_ssj_1130 = solve(econ_ha_1130, SSJ(; T_horizon=40, n_reduced=4); ss=ss_ha_1130)
        obs_ssj = @observe SSJObs1130 begin
            @parameters σ_y = 0.01
            Y_obs[t] ~ Y[t] + Normal(0, σ_y)
        end
        comp_ssj = compile_observation(obs_ssj, sol_ssj_1130; T_obs=10, econ=econ_ha_1130)
        n_ssj_st = size(sol_ssj_1130.impact, 1)
        @test size(comp_ssj.impact, 2) == size(sol_ssj_1130.impact, 2)
        y_ssj_idx = findfirst(==("Y"), sol_ssj_1130.variables)
        # Augmented SSJ state [x_t; ε_t]: h=0 impact is D_obs, h=1 impact is C_obs * impact
        @test comp_ssj.Z * comp_ssj.impact ≈
              sol_ssj_1130.D_obs[y_ssj_idx:y_ssj_idx, :] atol=1e-12
        @test comp_ssj.Z * comp_ssj.G1 * comp_ssj.impact ≈
              sol_ssj_1130.C_obs[y_ssj_idx:y_ssj_idx, :] * sol_ssj_1130.impact atol=1e-12
    end

    # =========================================================================
    # #1131: occbin_solve(...; anticipated=true) matches perfect-foresight news
    # =========================================================================
    @testset "#1131: OccBin anticipated=true vs transition & unanticipated" begin
        # 2a. Linear forward-looking NK model with ZLB constraint
        nk_zlb = @model EvalNKZLB_1131 begin
            @parameters begin
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                ρ_d = 0.80
                σ_d = 0.01
                r_min = -0.02
            end
            @variables y, π, R, d
            @shocks ε_d ~ Normal(0, σ_d)
            @equations begin
                :is     => y[t] = 𝔼[y[t + 1]] - (R[t] - 𝔼[π[t + 1]]) + d[t]
                :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                :taylor => R[t] = φ_π * π[t]
                :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
            end
            @constraints begin
                :zlb => R[t] >= r_min
            end
            @steady_state begin
                y = 0.0; π = 0.0; R = 0.0; d = 0.0
            end
        end

        T_p = 100
        # Case 1: Small future news shock at t = 5 (never binds ZLB)
        shocks_slack = zeros(T_p, 1)
        shocks_slack[5, 1] = 0.5  # small positive demand news

        occ_ant_slack = occbin_solve(nk_zlb, shocks_slack; n_periods=T_p, anticipated=true)
        occ_unant_slack = occbin_solve(nk_zlb, shocks_slack; n_periods=T_p, anticipated=false)
        pf_slack = transition(nk_zlb, shocks_slack; n_periods=T_p)

        @test occ_ant_slack.converged
        @test occ_unant_slack.converged
        @test sum(occ_ant_slack.regime_history) == 0

        # Exact linear news-shock identity: anticipated OccBin == perfect-foresight transition!
        @test occ_ant_slack.linear_path[1:12, :] ≈ pf_slack.path[1:12, :] atol=1e-10
        @test occ_ant_slack.piecewise_path[1:12, :] ≈ pf_slack.path[1:12, :] atol=1e-10

        # Pillar 2 option sensitivity: anticipated=false has ZERO pre-shock anticipation at t=1..4,
        # whereas anticipated=true has strictly nonzero forward-looking y, π, R at t=1..4
        @test maximum(abs, occ_unant_slack.piecewise_path[1:4, :]) < 1e-14
        @test maximum(abs, occ_ant_slack.piecewise_path[1:4, 1:3]) > 1e-3

        # Case 2: Large negative future shock at t = 4 that triggers ZLB at t = 1 via anticipation!
        shocks_bind = zeros(T_p, 1)
        shocks_bind[4, 1] = -8.0

        occ_ant_bind = occbin_solve(nk_zlb, shocks_bind; n_periods=T_p, anticipated=true)
        occ_unant_bind = occbin_solve(nk_zlb, shocks_bind; n_periods=T_p, anticipated=false)
        pf_bind = transition(nk_zlb, shocks_bind; n_periods=T_p)

        @test occ_ant_bind.converged
        @test occ_unant_bind.converged
        # Under anticipation, ZLB binds BEFORE t = 4 (in fact at t = 1..3), while unanticipated is 0 at t = 1..3
        @test any(==(1), occ_ant_bind.regime_history[1:3, 1])
        @test all(==(0), occ_unant_bind.regime_history[1:3, 1])
        @test maximum(abs, occ_unant_bind.piecewise_path[1:3, :]) < 1e-14
        # ZLB respected everywhere and closely matches constrained nonlinear perfect-foresight transition
        r_idx = findfirst(==("R"), occ_ant_bind.varnames)
        @test minimum(occ_ant_bind.piecewise_path[:, r_idx]) >= -0.02 - 1e-10
        @test occ_ant_bind.piecewise_path[1:12, :] ≈ pf_bind.path[1:12, :] atol=1e-7

        # Case 3: 2-constraint OccBin with anticipated=true (ZLB + borrowing ceiling)
        nk_2c = @model EvalNK2C_1131 begin
            @parameters begin
                β = 0.99
                κ = 0.08
                φ_π = 1.5
                φ_y = 0.125
                ρ_d = 0.80
                ρ_b = 0.80
                ψ_b = 0.50
                ω_b = 0.35
                r_min = -0.01
                b_max = 0.02
            end
            @variables y, π, R, b, d
            @shocks ε_d ~ Normal(0, 0.01)
            @equations begin
                :is     => y[t] = 𝔼[y[t + 1]] - (R[t] - 𝔼[π[t + 1]]) +
                                  ω_b * (b[t] - ρ_b * b[t - 1]) + d[t]
                :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                :taylor => R[t] = φ_π * π[t] + φ_y * y[t]
                :credit => b[t] = ρ_b * b[t - 1] - ψ_b * y[t]
                :demand => d[t] = ρ_d * d[t - 1] + ε_d[t]
            end
            @constraints begin
                :zlb    => (R[t] >= r_min) ⟂ :taylor
                :borrow => (b[t] <= b_max) ⟂ :credit
            end
            @steady_state begin
                y = 0.0; π = 0.0; R = 0.0; b = 0.0; d = 0.0
            end
        end
        shocks_2c = zeros(T_p, 1)
        shocks_2c[4, 1] = -3.0
        occ_2c = occbin_solve(nk_2c, shocks_2c; n_periods=T_p, curb_retrench=true, anticipated=true)
        pf_2c = transition(nk_2c, shocks_2c; n_periods=T_p)
        @test occ_2c.converged
        @test size(occ_2c.regime_history, 2) == 2
        @test any(==(1), occ_2c.regime_history[1:5, 1])
        @test any(==(1), occ_2c.regime_history[:, 2])
        @test occ_2c.piecewise_path[1:16, :] ≈ pf_2c.path[1:16, :] atol=1e-6
    end

    # =========================================================================
    # #1132: Linear determinacy warnings, strict/check_determinacy & post-solve guards
    # =========================================================================
    @testset "#1132: Determinacy Warnings, Strict Mode & irf/fevd/simulate Guards" begin
        nk_indet = @model EvalNKIndet_1132 begin
            @parameters begin
                β = 0.99
                κ = 0.10
                φ = 0.50
            end
            @variables y, π, R
            @shocks ε ~ Normal(0, 1.0)
            @equations begin
                :is     => y[t] = 𝔼[y[t + 1]] - (R[t] - 𝔼[π[t + 1]])
                :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                :taylor => R[t] = φ * π[t] + ε[t]
            end
            @steady_state begin
                y = 0.0; π = 0.0; R = 0.0
            end
        end

        ar_expl = @model EvalExpl_1132 begin
            @parameters ρ = 1.5
            @variables a
            @shocks ε ~ Normal(0, 0.01)
            @equations begin
                :expl => a[t] = ρ * a[t - 1] + ε[t]
            end
            @steady_state begin
                a = 0.0
            end
        end

        nk_det = update_params(nk_indet, :φ => 1.5)

        # 3a. Default solve warns for indeterminate & explosive across all 3 linear solvers
        for meth in (:gensys, :blanchard_kahn, :klein)
            sol_i = @test_logs (:warn, r"indeterminate|no stable") solve(nk_indet; method=meth)
            @test !is_determined(sol_i)
            @test sol_i.eu == [1, 0]

            sol_e = @test_logs (:warn, r"no stable") solve(ar_expl; method=meth)
            @test !is_determined(sol_e)
            @test sol_e.eu[1] == 0

            # allow_indeterminate=true and silent=true silence the warning
            sol_i_ok = @test_logs solve(nk_indet; method=meth, allow_indeterminate=true)
            @test sol_i_ok.eu == [1, 0]
            sol_i_sil = @test_logs solve(nk_indet; method=meth, silent=true)
            @test sol_i_sil.eu == [1, 0]

            # check_determinacy=true and strict=true throw DSGESolveError
            @test_throws DSGESolveError solve(nk_indet; method=meth, check_determinacy=true)
            @test_throws DSGESolveError solve(nk_indet; method=meth, strict=true)
            @test_throws DSGESolveError solve(ar_expl; method=meth, check_determinacy=true)
            @test_throws DSGESolveError solve(ar_expl; method=meth, strict=true)
        end

        # 3b. Determinate solve emits zero warnings and works without allow_indeterminate
        sol_good = @test_logs solve(nk_det)
        @test is_determined(sol_good)
        @test size(irf(sol_good, 6).values) == (6, 3, 1)
        @test size(fevd(sol_good, 6).proportions) == (3, 1, 6)
        @test size(simulate(sol_good, 5; rng=Xoshiro(11321))) == (5, 3)

        # 3c. Post-solve irf / fevd / simulate reject indeterminate & explosive DSGESolution by default
        sol_ind = solve(nk_indet; silent=true)
        sol_exp = solve(ar_expl; silent=true)
        for sol_bad in (sol_ind, sol_exp)
            @test_throws DSGESolveError irf(sol_bad, 6)
            @test_throws DSGESolveError fevd(sol_bad, 6)
            @test_throws DSGESolveError simulate(sol_bad, 5; rng=Xoshiro(11322))

            # Opt-in allow_indeterminate=true permits post-solve inspection
            ir_ok = irf(sol_bad, 6; allow_indeterminate=true)
            @test all(isfinite, ir_ok.values)
            sim_ok = simulate(sol_bad, 5; rng=Xoshiro(11323), allow_indeterminate=true)
            @test all(isfinite, sim_ok)
        end
        fv_ind = fevd(sol_ind, 6; allow_indeterminate=true)
        @test all(isfinite, fv_ind.proportions)

        # 3d. determinacy_region sweeps indeterminate & determinate cells with zero warning spam
        dm = @test_logs determinacy_region(nk_indet; params=(:φ,), grids=(range(0.5, 1.5; length=5),))
        @test dm.verdict[1, 1] == DETERMINACY_CODES.indeterminate
        @test dm.verdict[end, 1] == DETERMINACY_CODES.determinate
    end

    # =========================================================================
    # #1134 & #1135: Smooth Cubic B-Spline VFI, Exact Multipliers & State Timing
    # =========================================================================
    @testset "#1134 & #1135: Brock-Mirman VFI Accuracy, Euler Error & State Timing" begin
        # Exact closed-form Brock-Mirman (δ = 1, log utility):
        #   k_{t} = α β exp(a_t) k_{t-1}^α
        #   c_{t} = (1 - α β) exp(a_t) k_{t-1}^α
        #   λ_budget = 1 / c_t
        bm = @model EvalBrockMirman_1134 begin
            @parameters begin
                β = 0.96
                α = 0.36
                ρ = 0.80
                σ = 0.02
            end
            @variables c, k, a
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :tfp => a[t] = ρ * a[t - 1] + ε[t]
            end
            @optimize begin
                @objective discount = β flow = log(c[t])
                @choose c, k
                @subject_to begin
                    :budget => c[t] + k[t] = exp(a[t]) * k[t - 1]^α
                end
            end
        end

        ss_bm = steady_state(bm)
        α_v, β_v = 0.36, 0.96
        k_ss_exact = (α_v * β_v)^(1 / (1 - α_v))
        c_ss_exact = (1 - α_v * β_v) * k_ss_exact^α_v

        # 4a. Resolution convergence: (3, 7) -> (4, 9) -> (5, 11)
        vfi_lo = solve(bm, VFI(; max_iter=300, tol=1e-9, howard_steps=20);
                       ss=ss_bm, degree=3, n_grid=7, n_quad=5, n_choice=31)
        vfi_md = solve(bm, VFI(; max_iter=300, tol=1e-9, howard_steps=20);
                       ss=ss_bm, degree=4, n_grid=9, n_quad=5, n_choice=31)
        vfi_hi = solve(bm, VFI(; max_iter=300, tol=1e-9, howard_steps=20);
                       ss=ss_bm, degree=5, n_grid=11, n_quad=5, n_choice=31)

        @test vfi_lo.converged
        @test vfi_md.converged
        @test vfi_hi.converged

        c_i = findfirst(==("c"), vfi_hi.spec.varnames)
        k_i = findfirst(==("k"), vfi_hi.spec.varnames)
        a_i = findfirst(==("a"), vfi_hi.spec.varnames)
        lam_i = findfirst(n -> startswith(n, "λ_"), vfi_hi.spec.varnames)
        @test lam_i !== nothing

        # Evaluate max relative error vs closed-form Brock-Mirman oracle across 5x5 interior grid
        function _bm_max_relerr(sol)
            lo_k, hi_k = sol.state_bounds[1, 1], sol.state_bounds[1, 2]
            lo_a, hi_a = sol.state_bounds[2, 1], sol.state_bounds[2, 2]
            ks = range(lo_k + 0.1 * (hi_k - lo_k), hi_k - 0.1 * (hi_k - lo_k); length=5)
            as = range(lo_a + 0.1 * (hi_a - lo_a), hi_a - 0.1 * (hi_a - lo_a); length=5)
            err_c = 0.0
            err_k = 0.0
            err_lam = 0.0
            for kv in ks, av in as
                y = evaluate_policy(sol, [kv, av])
                c_true = (1 - α_v * β_v) * exp(av) * kv^α_v
                k_true = (α_v * β_v) * exp(av) * kv^α_v
                err_c = max(err_c, abs(y[c_i] - c_true) / c_true)
                err_k = max(err_k, abs(y[k_i] - k_true) / k_true)
                # Static FOC multiplier must equal 1 / c(k, a) to high accuracy (not frozen at SS!)
                err_lam = max(err_lam, abs(y[lam_i] - 1.0 / y[c_i]) / (1.0 / y[c_i]))
            end
            return (err_c=err_c, err_k=err_k, err_lam=err_lam)
        end

        e_lo = _bm_max_relerr(vfi_lo)
        e_md = _bm_max_relerr(vfi_md)
        e_hi = _bm_max_relerr(vfi_hi)

        # Pillar 1: Exact analytical Brock-Mirman recovery (< 1e-3 at (4, 9) and < 2e-4 at (5, 11))
        @test e_md.err_c < 1e-3
        @test e_md.err_k < 1e-3
        @test e_hi.err_c < 2e-4
        @test e_hi.err_k < 2e-4
        # Exact static FOC multiplier accuracy (λ_budget ≈ 1/c across off-SS states)
        @test e_hi.err_lam < 1e-3
        # Monotone accuracy gain across resolutions (3,7) -> (4,9) -> (5,11)
        @test e_hi.err_c < e_md.err_c < e_lo.err_c
        @test e_hi.err_k < e_md.err_k < e_lo.err_k

        # Pillar 5: Post-shock Euler error is small (relative residual < 1e-3; previously > 1.0!)
        ee_hi = max_euler_error(vfi_hi; n_test=100, rng=Xoshiro(11341))
        @test isfinite(ee_hi)
        @test ee_hi / (1.0 / c_ss_exact) < 1e-3

        # 4b. #1135: state_timing field and cross-solver timing alignment
        proj_bm = solve(bm, Projection(; degree=4, max_iter=100, tol=1e-9); ss=ss_bm, n_quad=5)
        pfi_bm = solve(bm, PFI(; degree=4, damping=0.8, max_iter=200, tol=1e-8); ss=ss_bm, n_quad=5)

        @test proj_bm.state_timing === :pre_shock
        @test pfi_bm.state_timing === :pre_shock
        @test vfi_hi.state_timing === :post_shock

        # Off-steady-state point (k_ss, a_off = +0.05): pre_shock state has E[a_t] = ρ * 0.05 = 0.04,
        # whereas post_shock state evaluates at a_t = 0.05 -> native policies MUST differ,
        # while converted timing=:pre_shock on VFI MUST match PFI/Projection!
        x_off = [k_ss_exact, 0.05]
        y_proj = evaluate_policy(proj_bm, x_off)
        y_pfi = evaluate_policy(pfi_bm, x_off)
        y_vfi_post = evaluate_policy(vfi_hi, x_off; timing=:native)
        y_vfi_pre = evaluate_policy(vfi_hi, x_off; timing=:pre_shock)
        y_pfi_post = evaluate_policy(pfi_bm, x_off; timing=:post_shock)

        # Native VFI (post_shock) vs native PFI (pre_shock) differ by ~ (1 - ρ) * 0.05 = 1% on c & k
        @test abs(y_vfi_post[c_i] - y_pfi[c_i]) / c_ss_exact > 5e-3
        # Converted VFI timing=:pre_shock matches PFI & Projection!
        @test abs(y_vfi_pre[c_i] - y_pfi[c_i]) / c_ss_exact < 2e-3
        @test abs(y_vfi_pre[k_i] - y_pfi[k_i]) / k_ss_exact < 2e-3
        @test abs(y_vfi_pre[c_i] - y_proj[c_i]) / c_ss_exact < 2e-3
        # Conversely, PFI converted to timing=:post_shock matches native VFI!
        @test abs(y_pfi_post[c_i] - y_vfi_post[c_i]) / c_ss_exact < 2e-3

        # Matrix evaluation (rows = states, N × nx -> N × n_vars) supports timing kwarg as well
        X_mat = vcat(reshape([k_ss_exact, 0.0], 1, 2), reshape(x_off, 1, 2))
        Y_mat_pre = evaluate_policy(vfi_hi, X_mat; timing=:pre_shock)
        @test size(Y_mat_pre) == (2, length(vfi_hi.steady_state))
        @test Y_mat_pre[2, :] ≈ y_vfi_pre atol=1e-12

        # Pillar 6: invalid timing kwarg throws ArgumentError
        @test_throws ArgumentError evaluate_policy(vfi_hi, x_off; timing=:bogus)
        @test_throws ArgumentError evaluate_policy(pfi_bm, X_mat; timing=:bogus)
    end
end
