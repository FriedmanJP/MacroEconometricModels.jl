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

@testset "DSL, Counterfactual, DSGE-VAR & Display v2.2.1 Fixes (#1136, #1138-#1144)" begin

    # =========================================================================
    # #1136: DSGE-VAR marginal_likelihood dispatches (Matrix, TimeSeriesData, Economy, SSJ)
    # =========================================================================
    @testset "#1136: marginal_likelihood DSGE-VAR dispatches & exact parity" begin
        nk_dv = @model EvalNK_1136 begin
            @parameters begin
                β = 0.99
                κ = 0.15
                φ_π = 1.5
                ρ_d = 0.80
                σ_d = 0.01
                ρ_m = 0.50
                σ_m = 0.01
            end
            @variables y, π, R, d, m
            @shocks begin
                ε_d ~ Normal(0, σ_d)
                ε_m ~ Normal(0, σ_m)
            end
            @equations begin
                :is     => y[t] = 𝔼[y[t + 1]] - (R[t] - 𝔼[π[t + 1]]) + d[t]
                :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
                :taylor => R[t] = φ_π * π[t] + m[t]
                :dem    => d[t] = ρ_d * d[t - 1] + ε_d[t]
                :mon    => m[t] = ρ_m * m[t - 1] + ε_m[t]
            end
            @steady_state begin
                y = 0.0; π = 0.0; R = 0.0; d = 0.0; m = 0.0
            end
        end

        sol_dv = solve(nk_dv)
        rng = Xoshiro(11361)
        sim_dv = simulate(sol_dv, 60; rng=rng)
        Y_mat = sim_dv[:, 1:2]  # y, π
        ts_dv = TimeSeriesData(Y_mat; varnames=["y", "π"])

        # Pillar 1: Matrix, TimeSeriesData, Economy, and estimate_dsge_var agree to machine precision
        lml_sol = marginal_likelihood(sol_dv, Y_mat, 2, 1.5; observables=[:y, :π], include_intercept=false)
        lml_ts  = marginal_likelihood(sol_dv, ts_dv, 2, 1.5; include_intercept=false)
        lml_eco = marginal_likelihood(nk_dv, ts_dv, 2, 1.5; include_intercept=false)
        post_dv = estimate_dsge_var(sol_dv, Y_mat, 2; lambda=1.5, observables=[:y, :π],
                                    include_intercept=false, n_draws=4, rng=Xoshiro(11362))
        @test isfinite(lml_sol)
        @test lml_ts ≈ lml_sol atol=1e-12
        @test lml_eco ≈ lml_sol atol=1e-12
        @test post_dv.log_marginal_likelihood ≈ lml_sol atol=1e-12

        # Pillar 2: Option sensitivity (changing lambda or include_intercept changes log-ML)
        lml_lam_hi = marginal_likelihood(sol_dv, Y_mat, 2, 5.0; observables=[:y, :π], include_intercept=false)
        lml_int    = marginal_likelihood(sol_dv, Y_mat, 2, 1.5; observables=[:y, :π], include_intercept=true)
        @test lml_lam_hi != lml_sol
        @test lml_int != lml_sol

        # SSJEconomySolution dispatch via to_abcd
        hh_dv = @agent HHDV1136 begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters β = 0.96 γ = 2.0
            @states begin
                @state a ∈ [0.0, 25.0] grid=DoubleExpGrid(20)
            end
            @shocks begin
                e ~ Rouwenhorst(0.85, 0.15, 2)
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
        firms_dv = @block FirmsDV1136 begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters α = 0.36 δ = 0.08 L_bar = 1.0
            @equations begin
                :r => r[t] = α * Z[t] * (K[t - 1] / L_bar)^(α - 1.0) - δ
                :w => w[t] = (1.0 - α) * Z[t] * (K[t - 1] / L_bar)^α
                :Y => Y[t] = Z[t] * K[t - 1]^α * L_bar^(1.0 - α)
            end
        end
        clear_dv = @block ClearDV1136 begin
            @inputs A, K
            @outputs K_mkt
            @equations begin
                :K_mkt => K_mkt[t] = A[t] - K[t]
            end
        end
        econ_ha_dv = Economy(firms_dv, hh_dv, clear_dv;
                             name=:EvalHADV1136,
                             unknowns=[:K], targets=[:K_mkt], ge_shocks=[:Z],
                             exogenous=(Z=1.0,), shock_rho=0.85, shock_sigma=0.01)
        ss_ha_dv = steady_state(econ_ha_dv; tol=1e-6)
        sol_ssj_dv = solve(econ_ha_dv, SSJ(; T_horizon=30, n_reduced=4); ss=ss_ha_dv)
        Y_ha = randn(Xoshiro(11363), 40, 1) .* 0.01
        ts_ha = TimeSeriesData(Y_ha; varnames=["Y"])
        lml_ssj_mat = marginal_likelihood(sol_ssj_dv, Y_ha, 1, 2.0; observables=[:Y])
        lml_ssj_ts  = marginal_likelihood(sol_ssj_dv, ts_ha, 1, 2.0)
        @test isfinite(lml_ssj_mat)
        @test lml_ssj_ts ≈ lml_ssj_mat atol=1e-12
    end

    # =========================================================================
    # #1138 & #1139: Zero outcome weights in optimal_policy / OPP + 1/2 loss convention
    # =========================================================================
    @testset "#1138 & #1139: Zero outcome weights, strict targeting oracle & loss convention" begin
        nk_cf = @model EvalNKCF_1138 begin
            @parameters β = 0.99 κ = 0.05 σ = 1.0 φπ = 1.5 ρd = 0.70
            @variables π, y, i, d
            @shocks begin
                eps_i ~ Normal(0, 1.0)
                eps_d ~ Normal(0, 1.0)
            end
            @equations begin
                :nkpc => π[t] = β * 𝔼[π[t + 1]] + 4.0 * κ * y[t]
                :is   => y[t] = 𝔼[y[t + 1]] - (1.0 / (4.0 * σ)) * (i[t] - 𝔼[π[t + 1]]) + d[t]
                :tr   => i[t] = φπ * π[t] + eps_i[t]
                :dem  => d[t] = ρd * d[t - 1] + eps_d[t]
            end
            @steady_state begin
                π = 0.0; y = 0.0; i = 0.0; d = 0.0
            end
        end

        H = 24
        sol_cf = solve(nk_cf)
        base = baseline_path(sol_cf, :eps_d, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)
        ce   = policy_news_matrix(nk_cf, :eps_i, [:infl => :π, :ygap => :y], [:rate => :i]; H=H)

        # Pillar 1: Exact strict-inflation targeting (lambda = [1.0, 0.0]) equals inflation_target_rule!
        loss_strict = policy_loss([:infl, :ygap], H; lambda=[1.0, 0.0], beta=0.99)
        pc_opt  = optimal_policy(base, ce, loss_strict)
        pc_rule = counterfactual_rule(base, ce, inflation_target_rule(H; outcomes=[:infl, :ygap], instruments=[:rate]))
        @test maximum(abs, pc_opt.x_cf[1]) < 1e-10
        @test pc_opt.foc_norm < 1e-12
        @test pc_opt.x_cf[1] ≈ pc_rule.x_cf[1] atol=1e-9
        @test pc_opt.z_cf[1] ≈ pc_rule.z_cf[1] atol=1e-8

        # Reverse zero-weight corner (lambda = [0.0, 1.0]): strict output-gap targeting
        loss_ygap = policy_loss([:infl, :ygap], H; lambda=[0.0, 1.0], beta=0.99)
        pc_ygap = optimal_policy(base, ce, loss_ygap)
        @test maximum(abs, pc_ygap.x_cf[2]) < 1e-10
        @test pc_ygap.foc_norm < 1e-12

        # Pillar 1 (#1139): Verify exact 1/2 quadratic loss formula independently
        w_disc = [0.99^(h - 1) for h in 1:H]
        manual_loss_base = 0.5 * sum(w_disc .* (base.x[1] .^ 2))
        manual_loss_cf   = 0.5 * sum(w_disc .* (pc_opt.x_cf[1] .^ 2))
        @test pc_opt.loss_base ≈ manual_loss_base atol=1e-12
        @test pc_opt.loss_cf   ≈ manual_loss_cf   atol=1e-12

        # Pillar 3: Zero outcome weights with positive instrument smoothing penalty W_z works
        sp_z = smoothing_penalty(H; lambda=0.5, beta=0.99)
        loss_only_z = policy_loss([:infl, :ygap], H; lambda=[0.0, 0.0], beta=0.99,
                                  instruments=[:rate], W_z=[sp_z.W_z])
        pc_only_z = optimal_policy(base, ce, loss_only_z)
        @test isfinite(pc_only_z.loss_cf)
        @test pc_only_z.foc_norm < 1e-10

        # OPP and constrained_opp also accept zero outcome weight cleanly
        rng = Xoshiro(1138)
        fc_1138 = policy_forecast([:infl, :ygap], [base.x[1], base.x[2]];
                                  sd=[fill(0.05, H), fill(0.05, H)],
                                  n_draws=20, rng=rng, H=H)
        ce_thin = PolicyCausalEffects(
            outcomes=ce.outcomes, instruments=ce.instruments,
            Theta_x=[M[:, 1:3] for M in ce.Theta_x],
            Theta_z=[M[:, 1:3] for M in ce.Theta_z],
            shock_labels=ce.shock_labels[1:3])
        r_opp = opp(fc_1138, ce_thin, loss_strict)
        @test all(isfinite, r_opp.delta)
        @test r_opp.loss_opp <= r_opp.loss_base + 1e-12
        out_copp = constrained_opp(fc_1138, ce_thin, loss_strict,
                                   [zlb_constraint(; floor=-0.5, instrument=:rate)];
                                   instrument_path=[:rate => base.z[1]])
        @test all(isfinite, out_copp.result.delta)

        # Pillar 6: Negative weights and all-zero weights (with no W_z) throw clear ArgumentError
        @test_throws ArgumentError policy_loss([:infl, :ygap], H; lambda=[-1.0, 1.0])
        @test_throws ArgumentError policy_loss([:infl, :ygap], H; lambda=[0.0, 0.0])
        loss_all_zero_direct = PolicyLoss(outcomes=[:infl, :ygap],
                                          W_x=[zeros(H, H), zeros(H, H)],
                                          lambda=[0.0, 0.0])
        @test_throws ArgumentError optimal_policy(base, ce, loss_all_zero_direct)
        @test_throws ArgumentError opp(fc_1138, ce_thin, loss_all_zero_direct)
    end

    # =========================================================================
    # #1140 & #1141: Duplicate labels, out-of-bounds parameter defaults & @parameters syntax
    # =========================================================================
    @testset "#1140 & #1141: Duplicate labels, bounds validation & comma-separated @parameters" begin
        # 3a. #1140: Duplicate equation label rejected with SpecificationError
        @test_throws SpecificationError @model EvalDupEq_1140 begin
            @parameters ρ = 0.8
            @variables x, y
            @shocks ε ~ Normal(0, 0.01)
            @equations begin
                :dup => x[t] = ρ * x[t - 1] + ε[t]
                :dup => y[t] = x[t]
            end
        end

        # Duplicate constraint label rejected with SpecificationError
        @test_throws SpecificationError @model EvalDupCon_1140 begin
            @parameters ρ = 0.8
            @variables x
            @shocks ε ~ Normal(0, 0.01)
            @equations begin
                :ar => x[t] = ρ * x[t - 1] + ε[t]
            end
            @constraints begin
                :bnd => x[t] >= -1.0
                :bnd => x[t] <= 1.0
            end
        end

        # 3b. #1140: Default parameter value outside declared ∈ (lo, hi) rejected with SpecificationError
        @test_throws SpecificationError @model EvalOutOfBoundsHi_1140 begin
            @parameters a = 1.5 ∈ (0.0, 1.0)
            @variables x
            @shocks e ~ Normal(0, 1.0)
            @equations begin
                :same => x[t] = 0.5 * x[t - 1] + e[t]
            end
        end
        @test_throws SpecificationError @model EvalOutOfBoundsLo_1140 begin
            @parameters a = -0.1 ∈ (0.0, 1.0)
            @variables x
            @shocks e ~ Normal(0, 1.0)
            @equations begin
                :same => x[t] = 0.5 * x[t - 1] + e[t]
            end
        end
        # Pillar 5 double-sided boundary: in-bounds default succeeds cleanly
        m_ok_bnd = @model EvalInBounds_1140 begin
            @parameters a = 0.5 ∈ (0.0, 1.0)
            @variables x
            @shocks e ~ Normal(0, 1.0)
            @equations begin
                :same => x[t] = a * x[t - 1] + e[t]
            end
        end
        @test solve(m_ok_bnd).eu == [1, 1]

        # 3c. #1141: Space-separated @parameters works in @observe AND @model
        obs_space = @observe EvalObsSpace_1141 begin
            @parameters mu_y = 0.4 sigma_me = 0.01
            dy_obs[t] ~ y[t] + mu_y + Normal(0, sigma_me)
        end
        @test obs_space isa ObservationModel{Float64}
        @test length(obs_space.params) == 2
        @test obs_space.params[1].name === :mu_y
        @test obs_space.params[1].value == 0.4
        @test obs_space.params[2].name === :sigma_me
        @test obs_space.params[2].value == 0.01

        # Comma-separated @parameters gives clear SpecificationError (not raw syntax error!)
        err_model_comma = try
            macroexpand(@__MODULE__, :(
                @model EvalCommaModel_1141 begin
                    @parameters α = 0.36, β = 0.96
                    @variables y
                    @shocks e ~ Normal(0, 1.0)
                    @equations begin
                        :y => y[t] = α * y[t - 1] + e[t]
                    end
                end
            ))
            nothing
        catch e
            e
        end
        @test err_model_comma isa SpecificationError
        @test occursin("space-separated", err_model_comma.msg)

        err_obs_comma = try
            macroexpand(@__MODULE__, :(
                @observe EvalCommaObs_1141 begin
                    @parameters mu_y = 0.4, sigma_me = 0.01
                    dy_obs[t] ~ y[t] + mu_y + Normal(0, sigma_me)
                end
            ))
            nothing
        catch e
            e
        end
        @test err_obs_comma isa SpecificationError
        @test occursin("space-separated", err_obs_comma.msg)
    end

    # =========================================================================
    # #1142: Shock-unit 1σ parity across simulate, transition & occbin_solve
    # =========================================================================
    @testset "#1142: Unit-sigma shock convention consistency across simulate & transition" begin
        ar_sig = @model EvalSig_1142 begin
            @parameters ρ = 0.80 σ = 0.02
            @variables a
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :tfp => a[t] = ρ * a[t - 1] + ε[t]
            end
            @steady_state begin
                a = 0.0
            end
        end
        sol_sig = solve(ar_sig)
        z = zeros(20, 1)
        z[1, 1] = 1.0  # 1σ unit impulse -> 0.02 level impact
        sim_1s = simulate(sol_sig, 20; shock_draws=z)
        pf_1s  = transition(ar_sig, z; n_periods=20)
        @test sim_1s[1, 1] ≈ 0.02 atol=1e-12
        @test pf_1s.path[1, 1] ≈ 0.02 atol=1e-12
        @test sim_1s[1:10, 1] ≈ pf_1s.path[1:10, 1] atol=1e-10
    end

    # =========================================================================
    # #1144: PosteriorMode MLE vs Laplace display & scale=:log steady-state display
    # =========================================================================
    @testset "#1144: MLE report labels & scale=:log steady-state display" begin
        ar_mle = @model EvalARMLE_1144 begin
            @parameters ρ = 0.70 σ = 0.05
            @variables y
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :ar => y[t] = ρ * y[t - 1] + ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        sol_mle = solve(ar_mle)
        sim_mle = simulate(sol_mle, 50; rng=Xoshiro(11441))
        obs_mle = @observe EvalARObs_1144 begin
            @parameters σ_me = 0.01
            y_obs[t] ~ y[t] + Normal(0, σ_me)
        end

        # Pure MLE (no priors) -> is_mle == true and Maximum Likelihood labels
        prob_mle = EstimationProblem(ar_mle, obs_mle, sim_mle; param_names=[:ρ, :σ])
        pm_mle = estimate(prob_mle, MLE())
        @test pm_mle.is_mle === true
        txt_mle = sprint(show, pm_mle)
        @test occursin("DSGE Maximum Likelihood", txt_mle)
        @test occursin("Std (inverse Hessian)", txt_mle)
        @test !occursin("Laplace log-ML", txt_mle)
        @test !occursin("Log posterior", txt_mle)

        # Posterior mode (with priors) -> is_mle == false and Laplace labels
        pr_map = @priors begin
            ρ ~ BetaMS(0.7, 0.1)
            σ ~ InvGamma1MS(0.05, 0.05)
        end
        prob_map = EstimationProblem(ar_mle, obs_mle, sim_mle; priors=pr_map)
        pm_map = estimate(prob_map, MLE())
        @test pm_map.is_mle === false
        txt_map = sprint(show, pm_map)
        @test occursin("DSGE Posterior Mode (Laplace)", txt_map)
        @test occursin("Laplace log-ML", txt_map)
        @test occursin("Std (Laplace)", txt_map)

        # Backward-compatible 9-arg constructor defaults is_mle == false
        pm_9 = PosteriorMode{Float64}([0.5], [0.01;;], [100.0;;], -1.0, -0.8, -2.0, [:ρ], true, 5)
        @test pm_9.is_mle === false

        # scale=:log steady-state display shows natural level AND solver log coordinate
        bm_log = @model EvalBMLog_1144 begin
            @parameters α = 0.36 β = 0.96 ρ = 0.80 σ = 0.01
            @variables begin
                @var Y scale=:log
                @var C scale=:log
                @var K scale=:log
                @var A scale=:level
            end
            @shocks ε ~ Normal(0, σ)
            @equations begin
                :prod  => Y[t] = exp(A[t]) * K[t - 1]^α
                :res   => C[t] + K[t] = Y[t]
                :euler => 1 / C[t] = β * 𝔼[(1 / C[t + 1]) * α * exp(A[t + 1]) * K[t]^(α - 1)]
                :tfp   => A[t] = ρ * A[t - 1] + ε[t]
            end
            @steady_state begin
                A = 0.0
                K = (α * β)^(1 / (1 - α))
                Y = K^α
                C = Y - K
            end
        end
        sol_log = solve(bm_log)
        txt_log = sprint(show, sol_log)
        @test occursin("Level", txt_log)
        @test occursin("Solver Coord", txt_log)
        @test occursin("Scale", txt_log)
        @test occursin("log", txt_log)
        # Natural level K_ss ≈ 0.190159 AND log coord ≈ -1.659894 both appear in report(sol_log)
        K_ss = (0.36 * 0.96)^(1 / 0.64)
        @test occursin(string(round(K_ss; digits=4)), txt_log)
        @test occursin(string(round(log(K_ss); digits=4)), txt_log)

        # All-level model keeps compact 2-column Steady State table
        txt_lvl = sprint(show, sol_mle)
        @test !occursin("Solver Coord", txt_lvl)
    end
end
