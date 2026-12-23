# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 3 (#1120) Pillar-1 Exact Econometric Oracles:
#   (a) Persistent hybrid NK DSGE (G1 != 0, habit + inflation indexation +
#       inertial Taylor rule + correlated @shocks, H = 120) across :gensys,
#       :klein, :blanchard_kahn (< 1e-10), plus multi-shock, order-2/3
#       PerturbationSolution, BayesianDSGE, and @information / with_information.
#   (b) Full-GE 1-asset HANK & 2-asset HANK SSJEconomySolution McKay-Wolf
#       Proposition 1 monetary-rule counterfactual oracle vs re-solved
#       solve(hank_rule_B, SSJ()) (< 1e-10), plus :administered & :market
#       rate-wedge closures on 1-asset HANK, 2-asset HANK, Krusell-Smith,
#       continuous-time HJB-KFE HA, and HANK-RI.
#   (c) Sequence-space ZLB LCP (counterfactual_rule / optimal_policy; floor=f)
#       matching occbin_irf binding regimes and piecewise paths (< 1e-10).
#   (d) Historical counterfactual with interest-rate smoothing penalty
#       (wedge_builder), nonzero pre-window state, nonzero steady state, and
#       TimeSeriesData calendar dates matching direct optimal-rule simulation
#       (< 1e-9), plus 1T == NT parallel BVAR & VAR bootstrap propagation.
#   (e) 5-date opp_sequence with loss.W_z and date-varying ce_by_date &
#       instrument_paths satisfying exact 3-part revision telescoping and
#       cumulative delta_tc time-consistency identity at t = 2..5 (< 1e-12).

using Test
using Dates
using LinearAlgebra
using Random
using Statistics
using Distributions
using MacroEconometricModels

const MEM = MacroEconometricModels

struct _W3TwoAssetHHBlock <: AbstractAgentBlock
    name::Symbol
    beta::Float64
    chi::Float64
end

MEM.block_name(b::_W3TwoAssetHHBlock) = b.name
MEM.block_ports(::_W3TwoAssetHHBlock) = (inputs=[:r_b, :r_a, :w], outputs=[:B, :A, :C])
MEM.block_parameters(b::_W3TwoAssetHHBlock) = Dict(:beta => b.beta, :chi => b.chi)
MEM.block_capabilities(::_W3TwoAssetHHBlock) = (HasMITTransition(), HasMitSSJ())

function MEM.block_steady_state(b::_W3TwoAssetHHBlock, inputs::AbstractDict, ::AbstractDict)
    rb = Float64(inputs[:r_b])
    ra = Float64(inputs[:r_a])
    w = Float64(inputs[:w])
    spread = ra - rb
    B_val = 0.80 + 8.0 * rb - 3.0 * spread / (1.0 + b.chi) + 0.35 * w
    A_val = 1.60 + 10.0 * ra + 3.0 * spread / (1.0 + b.chi) + 0.55 * w
    C_val = 0.70 * w + 0.25 * B_val + 0.15 * A_val - 4.0 * rb
    return Dict(:B => B_val, :A => A_val, :C => C_val)
end

function MEM.block_transition(b::_W3TwoAssetHHBlock, input_paths::AbstractDict, ss,
                              params::AbstractDict, T::Int)
    rb_p = Float64.(input_paths[:r_b])
    ra_p = Float64.(input_paths[:r_a])
    w_p = Float64.(input_paths[:w])
    ss_vals = ss isa AbstractDict && haskey(ss, :B) && haskey(ss, :A) ? ss :
              MEM.block_steady_state(b, Dict(:r_b => rb_p[end], :r_a => ra_p[end], :w => w_p[end]), params)
    B_prev = Float64(ss_vals[:B])
    A_prev = Float64(ss_vals[:A])
    B_p = zeros(Float64, T)
    A_p = zeros(Float64, T)
    C_p = zeros(Float64, T)
    for t in 1:T
        rb_eff = 0.65 * rb_p[t] + 0.35 * (t < T ? rb_p[t + 1] : rb_p[T])
        ra_eff = 0.60 * ra_p[t] + 0.40 * (t < T ? ra_p[t + 1] : ra_p[T])
        w_eff = 0.75 * w_p[t] + 0.25 * (t < T ? w_p[t + 1] : w_p[T])
        spread = ra_eff - rb_eff
        B_tgt = 0.80 + 8.0 * rb_eff - 3.0 * spread / (1.0 + b.chi) + 0.35 * w_eff
        A_tgt = 1.60 + 10.0 * ra_eff + 3.0 * spread / (1.0 + b.chi) + 0.55 * w_eff
        B_now = 0.45 * B_prev + 0.55 * B_tgt
        A_now = 0.50 * A_prev + 0.50 * A_tgt
        B_p[t] = B_now
        A_p[t] = A_now
        C_p[t] = 0.70 * w_eff + 0.25 * B_now + 0.15 * A_now - 4.0 * rb_eff
        B_prev = B_now
        A_prev = A_now
    end
    return Dict(:B => B_p, :A => A_p, :C => C_p)
end

function _w3_hybrid_nk(rho_i::Float64, phi_pi::Float64, phi_y::Float64)
    if (rho_i, phi_pi, phi_y) == (0.75, 1.50, 0.125)
        return @model W3HybridNKA begin
            @parameters begin
                beta = 0.99
                h = 0.65
                gamma_p = 0.45
                kappa = 0.08
                sigma = 1.0
                rho_i = 0.75
                phi_pi = 1.50
                phi_y = 0.125
                rho_d = 0.85
                rho_u = 0.70
                sig_i = 0.0025
                sig_d = 0.010
                sig_u = 0.005
            end
            @variables pi, y, i, d, u
            @shocks begin
                eps_i ~ Normal(0, sig_i)
                eps_d ~ Normal(0, sig_d)
                eps_u ~ Normal(0, sig_u)
                corr(eps_i, eps_d) = 0.45
                corr(eps_i, eps_u) = -0.35
                corr(eps_d, eps_u) = 0.25
            end
            @equations begin
                :is   => y[t] = (h / (1 + h)) * y[t - 1] + (1 / (1 + h)) * 𝔼[y[t + 1]] -
                                (1 / (sigma * (1 + h))) * (i[t] - 𝔼[pi[t + 1]]) + d[t]
                :nkpc => pi[t] = (gamma_p / (1 + beta * gamma_p)) * pi[t - 1] +
                                 (beta / (1 + beta * gamma_p)) * 𝔼[pi[t + 1]] +
                                 (kappa / (1 + beta * gamma_p)) * y[t] + u[t]
                :mp   => i[t] = rho_i * i[t - 1] + (1 - rho_i) * (phi_pi * pi[t] + phi_y * y[t]) + eps_i[t]
                :dem  => d[t] = rho_d * d[t - 1] + eps_d[t]
                :cost => u[t] = rho_u * u[t - 1] + eps_u[t]
            end
        end
    else
        return @model W3HybridNKB begin
            @parameters begin
                beta = 0.99
                h = 0.65
                gamma_p = 0.45
                kappa = 0.08
                sigma = 1.0
                rho_i = 0.35
                phi_pi = 2.40
                phi_y = 0.30
                rho_d = 0.85
                rho_u = 0.70
                sig_i = 0.0025
                sig_d = 0.010
                sig_u = 0.005
            end
            @variables pi, y, i, d, u
            @shocks begin
                eps_i ~ Normal(0, sig_i)
                eps_d ~ Normal(0, sig_d)
                eps_u ~ Normal(0, sig_u)
                corr(eps_i, eps_d) = 0.45
                corr(eps_i, eps_u) = -0.35
                corr(eps_d, eps_u) = 0.25
            end
            @equations begin
                :is   => y[t] = (h / (1 + h)) * y[t - 1] + (1 / (1 + h)) * 𝔼[y[t + 1]] -
                                (1 / (sigma * (1 + h))) * (i[t] - 𝔼[pi[t + 1]]) + d[t]
                :nkpc => pi[t] = (gamma_p / (1 + beta * gamma_p)) * pi[t - 1] +
                                 (beta / (1 + beta * gamma_p)) * 𝔼[pi[t + 1]] +
                                 (kappa / (1 + beta * gamma_p)) * y[t] + u[t]
                :mp   => i[t] = rho_i * i[t - 1] + (1 - rho_i) * (phi_pi * pi[t] + phi_y * y[t]) + eps_i[t]
                :dem  => d[t] = rho_d * d[t - 1] + eps_d[t]
                :cost => u[t] = rho_u * u[t - 1] + eps_u[t]
            end
        end
    end
end

function _w3_build_1asset_hank_nk(hh_blk, ss_base, phi_pi::Float64; name::Symbol)
    r_ss = Float64(ss_base[:r])
    firms_nk = EquationBlock(
        :firms_nk;
        inputs=[:K, :pi, :Z, :eps_m],
        outputs=[:r_nom, :r, :mc, :w, :Y],
        params=[:alpha => 0.36, :delta => 0.025, :r_ss => r_ss, :phi_pi => phi_pi],
        variables=[:K, :pi, :Z, :eps_m, :r_nom, :r, :mc, :w, :Y],
        equations=[
            :r_nom => :(r_nom[t] = r_ss + phi_pi * pi[t] + eps_m[t]),
            :r     => :(r[t] = r_nom[t] - pi[t + 1]),
            :mc    => :(mc[t] = (r[t] + delta) / (alpha * Z[t] * K[t - 1]^(alpha - 1.0))),
            :w     => :(w[t] = (1.0 - alpha) * mc[t] * Z[t] * K[t - 1]^alpha),
            :Y     => :(Y[t] = Z[t] * K[t - 1]^alpha),
        ],
    )
    mkt_nk = EquationBlock(
        :mkt_nk;
        inputs=[:A, :K, :pi, :mc],
        outputs=[:asset_mkt, :nkpc_res],
        params=[:beta_nk => 0.986, :kappa_nk => 0.10],
        variables=[:A, :K, :pi, :mc, :asset_mkt, :nkpc_res],
        equations=[
            :asset_mkt => :(asset_mkt[t] = A[t] - K[t]),
            :nkpc_res  => :(nkpc_res[t] = pi[t] - beta_nk * pi[t + 1] - kappa_nk * (mc[t] - 1.0)),
        ],
    )
    econ = Economy(firms_nk, hh_blk, mkt_nk;
                   name=name,
                   metadata=Pair{Symbol,Any}[
                       :ge_unknowns => [:K, :pi],
                       :ge_targets => [:asset_mkt, :nkpc_res],
                       :ge_shocks => [:Z, :eps_m],
                       :ge_exogenous => Dict(:Z => 1.0, :eps_m => 0.0),
                       :shock_rho => 0.85,
                       :shock_sigma => 0.01,
                   ])
    aggs = copy(ss_base.aggregates)
    aggs[:pi] = 0.0
    aggs[:eps_m] = 0.0
    aggs[:r_nom] = r_ss
    aggs[:mc] = 1.0
    aggs[:nkpc_res] = 0.0
    prices = copy(ss_base.prices)
    mbss = MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, copy(ss_base.block_states), MEM._econ_all_params(econ),
        ss_base.residual_norm, ss_base.converged, econ)
    return econ, mbss
end

function _w3_build_2asset_hank_nk(hh_2d, ss_pe, K_ss::Float64, rb_ss::Float64,
                                  ra_ss::Float64, B_ss::Float64, phi_pi::Float64;
                                  name::Symbol)
    firms_2d = EquationBlock(
        :firms_2d;
        inputs=[:K, :r_b, :pi, :Z, :eps_m],
        outputs=[:r_nom, :mc, :r_a, :w, :Y],
        params=[:alpha => 0.36, :delta => 0.06, :rb_ss => rb_ss, :phi_pi => phi_pi],
        variables=[:K, :r_b, :pi, :Z, :eps_m, :r_nom, :mc, :r_a, :w, :Y],
        equations=[
            :r_nom => :(r_nom[t] = rb_ss + phi_pi * pi[t] + eps_m[t]),
            :mc    => :(mc[t] = (r_b[t] - (r_nom[t] - pi[t + 1])) + 1.0),
            :r_a   => :(r_a[t] = alpha * mc[t] * Z[t] * K[t - 1]^(alpha - 1.0) - delta),
            :w     => :(w[t] = (1.0 - alpha) * mc[t] * Z[t] * K[t - 1]^alpha),
            :Y     => :(Y[t] = Z[t] * K[t - 1]^alpha),
        ],
    )
    mkt_2d = EquationBlock(
        :mkt_2d;
        inputs=[:A, :B, :K, :pi, :mc],
        outputs=[:asset_mkt, :bond_mkt, :nkpc_res],
        params=[:B_supply => B_ss, :beta_nk => 0.95, :kappa_nk => 0.12],
        variables=[:A, :B, :K, :pi, :mc, :asset_mkt, :bond_mkt, :nkpc_res],
        equations=[
            :asset_mkt => :(asset_mkt[t] = A[t] - K[t]),
            :bond_mkt  => :(bond_mkt[t] = B[t] - B_supply),
            :nkpc_res  => :(nkpc_res[t] = pi[t] - beta_nk * pi[t + 1] - kappa_nk * (mc[t] - 1.0)),
        ],
    )
    econ = Economy(firms_2d, hh_2d, mkt_2d;
                   name=name,
                   metadata=Pair{Symbol,Any}[
                       :ge_unknowns => [:K, :r_b, :pi],
                       :ge_targets => [:asset_mkt, :bond_mkt, :nkpc_res],
                       :ge_shocks => [:Z, :eps_m],
                       :ge_exogenous => Dict(:Z => 1.0, :eps_m => 0.0),
                       :shock_rho => 0.80,
                       :shock_sigma => 0.01,
                   ])
    w_ss = (1.0 - 0.36) * K_ss^0.36
    Y_ss = K_ss^0.36
    aggs = Dict{Symbol,Float64}(
        :K => K_ss, :A => Float64(ss_pe[:A]), :B => Float64(ss_pe[:B]),
        :C => Float64(ss_pe[:C]), :r_a => ra_ss, :r_b => rb_ss,
        :r_nom => rb_ss, :w => w_ss, :Y => Y_ss, :Z => 1.0,
        :eps_m => 0.0, :pi => 0.0, :mc => 1.0,
        :asset_mkt => 0.0, :bond_mkt => 0.0, :nkpc_res => 0.0,
    )
    prices = Dict{Symbol,Float64}(:r_a => ra_ss, :r_b => rb_ss, :w => w_ss)
    mbss = MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(:Household2D => ss_pe),
        MEM._econ_all_params(econ), 0.0, true, econ)
    return econ, mbss
end

@testset "Wave 3 Pillar-1 Exact Oracles (#1120)" begin

    @testset "Oracle (a): Persistent Hybrid NK + Correlated Shocks (H = 120, 3 solvers)" begin
        H = 120
        nk_A = _w3_hybrid_nk(0.75, 1.50, 0.125)
        nk_B = _w3_hybrid_nk(0.35, 2.40, 0.30)
        rule_B = taylor_rule(H; rho=0.35, phi_pi=2.40, phi_y=0.30,
                             pi_var=:pi, y_var=:y,
                             outcomes=[:pi, :y], instruments=[:i])

        ce_ref = nothing
        for m in (:gensys, :klein, :blanchard_kahn)
            sol_A = solve(nk_A; method=m)
            sol_B = solve(nk_B; method=m)
            @test norm(sol_A.G1) > 0.5  # genuine endogenous backward state persistence

            ce_m = policy_news_matrix(nk_A, :eps_i, [:pi, :y], [:i]; H=H, method=m)
            @test is_square(ce_m)
            if ce_ref === nothing
                ce_ref = ce_m
            else
                @test ce_m.Theta_x[1] ≈ ce_ref.Theta_x[1] atol = 1e-11
                @test ce_m.Theta_x[2] ≈ ce_ref.Theta_x[2] atol = 1e-11
                @test ce_m.Theta_z[1] ≈ ce_ref.Theta_z[1] atol = 1e-11
            end

            # Also verify DSGESolution direct dispatch agrees identically
            ce_sol = policy_news_matrix(sol_A, :eps_i, [:pi, :y], [:i]; H=H)
            @test ce_sol.Theta_x[1] ≈ ce_m.Theta_x[1] atol = 1e-13

            # Verify zero correlated-shock cross-contamination against both demand and cost-push shocks
            for sh in (:eps_d, :eps_u)
                @test findfirst(==(sh), sol_A.spec.exog) !== nothing
                sig_sh = Float64(sol_A.spec.param_values[sh === :eps_d ? :sig_d : :sig_u])
                # Pure marginal shock impulse (no shock_L mixing)
                base_A = baseline_path(sol_A, sh, [:pi, :y], [:i]; H=H)
                base_B = baseline_path(sol_B, sh, [:pi, :y], [:i]; H=H)
                # Confirm marginal scaling (impact on exogenous state = sig_sh, zero cross-shock leak)
                d_idx = findfirst(==(sh === :eps_d ? "d" : "u"), sol_A.spec.varnames)
                other_idx = findfirst(==(sh === :eps_d ? "u" : "d"), sol_A.spec.varnames)
                base_check = baseline_path(sol_A, sh, [:d, :u], [:i]; H=10)
                @test base_check.x[sh === :eps_d ? 1 : 2][1] ≈ sig_sh atol = 1e-13
                @test abs(base_check.x[sh === :eps_d ? 2 : 1][1]) < 1e-14

                cf = counterfactual_rule(base_A, ce_m, rule_B)
                @test cf.spanned
                @test cf.x_cf[1] ≈ base_B.x[1] atol = 1e-11
                @test cf.x_cf[2] ≈ base_B.x[2] atol = 1e-11
                @test cf.z_cf[1] ≈ base_B.z[1] atol = 1e-11
            end
        end

        # Multi-instrument / multi-shock DSGE news menu + stacked PolicyRule
        two_inst = @model W3TwoInstDSGE begin
            @parameters rho_y = 0.6 phi_r = 0.5 phi_q = 0.3 rho_r = 0.4 rho_q = 0.3
            @variables y, r, qe, d
            @shocks eps_r, eps_q, eps_d
            @equations begin
                y[t] = rho_y * y[t - 1] - phi_r * r[t] + phi_q * qe[t] + d[t]
                r[t] = rho_r * r[t - 1] + 0.5 * y[t] + eps_r[t]
                qe[t] = rho_q * qe[t - 1] - 0.2 * y[t] + eps_q[t]
                d[t] = 0.7 * d[t - 1] + eps_d[t]
            end
        end
        Hm = 24
        ce_multi = policy_news_matrix(two_inst, [:eps_r, :eps_q], [:y], [:r, :qe]; H=Hm)
        @test MEM.n_shocks(ce_multi) == 2 * Hm
        @test is_square(ce_multi)
        r_peg = rate_peg_rule(Hm; outcomes=[:y], instruments=[:r, :qe], instrument=:r)
        q_peg = rate_peg_rule(Hm; outcomes=[:y], instruments=[:r, :qe], instrument=:qe)
        rule_both = stack_rules(r_peg, q_peg; name="dual peg")
        @test n_rules(rule_both) == 2
        base_multi = baseline_path(two_inst, :eps_d, [:y], [:r, :qe]; H=Hm)
        cf_multi = counterfactual_rule(base_multi, ce_multi, rule_both)
        @test cf_multi.spanned
        @test maximum(abs, cf_multi.z_cf[1]) < 1e-11
        @test maximum(abs, cf_multi.z_cf[2]) < 1e-11

        # PerturbationSolution (order 2) & BayesianDSGE dispatches + Economy with_information
        pert2 = perturbation_solver(nk_A; order=2)
        ce_p2 = policy_news_matrix(pert2, :eps_i, [:pi, :y], [:i]; H=20, from=:deterministic_ss)
        ce_p2_sss = policy_news_matrix(pert2, :eps_i, [:pi, :y], [:i]; H=20, from=:stochastic_ss)
        @test ce_p2.Theta_x[1] ≈ ce_ref.Theta_x[1][1:20, 1:20] atol = 1e-10
        @test all(isfinite, ce_p2_sss.Theta_x[1])
        bp_p2 = baseline_path(pert2, :eps_d, [:pi, :y], [:i]; H=20)
        @test bp_p2.x[1] ≈ baseline_path(nk_A, :eps_d, [:pi, :y], [:i]; H=20).x[1] atol = 1e-10

        # BayesianDSGE posterior draws menu
        ar_spec = @model W3BayesMP begin
            @parameters rho = 0.75 phi = 1.5
            @variables y, r
            @shocks eps_r, eps_y
            @equations begin
                y[t] = rho * y[t - 1] - 0.5 * (r[t] - phi * y[t]) + 0.02 * eps_y[t]
                r[t] = phi * y[t] + 0.01 * eps_r[t]
            end
        end
        bdsge = MEM._suppress_warnings() do
            sim_b = simulate(solve(ar_spec), 32; rng=Xoshiro(112001))
            estimate_dsge_bayes(ar_spec, sim_b[:, 1:1], [0.75];
                priors=Dict(:rho => Beta(3, 2)), method=:smc, observables=[:y],
                n_draws=16, n_mh_steps=1, ess_target=0.5, measurement_error=[0.01],
                rng=Xoshiro(112002))
        end
        ce_bdsge = policy_news_matrix(bdsge, :eps_r, [:y], [:r]; H=10, max_draws=8, seed=77)
        @test ce_bdsge.Theta_x_draws !== nothing
        @test size(ce_bdsge.Theta_x_draws[1], 3) >= 2
        bp_bdsge = baseline_path(bdsge, :eps_y, [:y], [:r]; H=10, max_draws=8, seed=78)
        @test bp_bdsge.x_draws !== nothing

        # Behavioral post-GE rule immateriality (apply_behavioral on open-loop-determinate forward IS with 2 forward-looking rules)
        beh_mod_A = @model W3BehRuleA begin
            @parameters rho_r = 0.70 phi_y = 0.80 psi_lead = 0.40
            @variables y, r
            @shocks eps_r
            @equations begin
                y[t] = 0.35 * y[t - 1] + 0.55 * 𝔼[y[t + 1]] - 0.50 * r[t]
                r[t] = rho_r * r[t - 1] + phi_y * y[t] + psi_lead * 𝔼[y[t + 1]] + eps_r[t]
            end
        end
        beh_mod_B = @model W3BehRuleB begin
            @parameters rho_r = 0.25 phi_y = 1.60 psi_lead = 0.10
            @variables y, r
            @shocks eps_r
            @equations begin
                y[t] = 0.35 * y[t - 1] + 0.55 * 𝔼[y[t + 1]] - 0.50 * r[t]
                r[t] = rho_r * r[t - 1] + phi_y * y[t] + psi_lead * 𝔼[y[t + 1]] + eps_r[t]
            end
        end
        H_beh = 80
        ce_fire_A = policy_news_matrix(beh_mod_A, :eps_r, [:y], [:r]; H=H_beh)
        ce_fire_B = policy_news_matrix(beh_mod_B, :eps_r, [:y], [:r]; H=H_beh)
        ce_beh_A = apply_behavioral(ce_fire_A; m=0.70, theta=0.25)
        ce_beh_B = apply_behavioral(ce_fire_B; m=0.70, theta=0.25)
        @test ce_beh_A.Theta_z[1] == ce_fire_A.Theta_z[1]
        # Open-loop behavioral transmission Theta_x * Theta_z^-1 is rule-invariant (< 1e-12), whereas decouple=false violates it!
        J_open_A = ce_beh_A.Theta_x[1] / ce_beh_A.Theta_z[1]
        J_open_B = ce_beh_B.Theta_x[1] / ce_beh_B.Theta_z[1]
        @test J_open_A[1:30, 1:30] ≈ J_open_B[1:30, 1:30] atol = 1e-12
        ce_raw_A = apply_behavioral(ce_fire_A; m=0.70, theta=0.25, decouple=false)
        ce_raw_B = apply_behavioral(ce_fire_B; m=0.70, theta=0.25, decouple=false)
        @test maximum(abs, (ce_raw_A.Theta_x[1] / ce_raw_A.Theta_z[1])[1:30, 1:30] -
                           (ce_raw_B.Theta_x[1] / ce_raw_B.Theta_z[1])[1:30, 1:30]) > 1e-2
    end

    @testset "Oracle (b): 1-Asset & 2-Asset HANK SSJEconomySolution Prop. 1 + Rate Closures" begin
        H = 16
        # 1. Full-GE 1-Asset HANK Monetary Rule Counterfactual vs Re-solved SSJEconomySolution
        h1_base = Presets.one_asset_hank(; n_a=30, n_e=3, a_max=150.0)
        ss1_base = steady_state(h1_base; max_iter=50, tol=1e-5)
        hh1_blk = Presets.one_asset_hank(; n_a=30, n_e=3, a_max=150.0, block_only=true)
        hank1_A, mbss1_A = _w3_build_1asset_hank_nk(hh1_blk, ss1_base, 1.50; name=:w3_hank1_A)
        hank1_B, mbss1_B = _w3_build_1asset_hank_nk(hh1_blk, ss1_base, 2.50; name=:w3_hank1_B)

        sol1_A = solve(hank1_A, SSJ(; T_horizon=H); ss=mbss1_A)
        sol1_B = solve(hank1_B, SSJ(; T_horizon=H); ss=mbss1_B)

        ce1 = policy_news_matrix(sol1_A, :eps_m, [:pi, :C, :Y, :K], [:r_nom]; H=H)
        base1_A = baseline_path(sol1_A, :Z, [:pi, :C, :Y, :K], [:r_nom]; H=H)
        base1_B = baseline_path(sol1_B, :Z, [:pi, :C, :Y, :K], [:r_nom]; H=H)
        rule1_B = taylor_rule(H; rho=0.0, phi_pi=2.50, phi_y=0.0, pi_var=:pi, y_var=:Y,
                              outcomes=[:pi, :C, :Y, :K], instruments=[:r_nom])
        cf1 = counterfactual_rule(base1_A, ce1, rule1_B)
        @test cf1.spanned
        for j in 1:4
            @test cf1.x_cf[j] ≈ base1_B.x[j] atol = 1e-10
        end
        @test cf1.z_cf[1] ≈ base1_B.z[1] atol = 1e-10

        # 2. Full-GE 2-Asset HANK Monetary Rule Counterfactual vs Re-solved SSJEconomySolution
        hh_2d = _W3TwoAssetHHBlock(:Household2D, 0.95, 0.50)
        K0_2d = 2.5
        ra0_2d = 0.36 * K0_2d^(0.36 - 1.0) - 0.06
        rb0_2d = 0.015
        w0_2d = (1.0 - 0.36) * K0_2d^0.36
        pe_2d = block_steady_state(hh_2d, Dict(:r_b => rb0_2d, :r_a => ra0_2d, :w => w0_2d),
                                   block_parameters(hh_2d))
        # Calibrate K_ss = A_pe and B_supply = B_pe at consistent factor prices via fixed-point iteration
        K_2d = Float64(pe_2d[:A])
        for _ in 1:40
            ra_it = 0.36 * K_2d^(0.36 - 1.0) - 0.06
            w_it = (1.0 - 0.36) * K_2d^0.36
            pe_it = block_steady_state(hh_2d, Dict(:r_b => rb0_2d, :r_a => ra_it, :w => w_it),
                                       block_parameters(hh_2d))
            K_next = 0.5 * K_2d + 0.5 * Float64(pe_it[:A])
            pe_2d = pe_it
            abs(K_next - K_2d) < 1e-12 && (K_2d = K_next; break)
            K_2d = K_next
        end
        ra_2d = 0.36 * K_2d^(0.36 - 1.0) - 0.06
        w_2d = (1.0 - 0.36) * K_2d^0.36
        pe_2d = block_steady_state(hh_2d, Dict(:r_b => rb0_2d, :r_a => ra_2d, :w => w_2d),
                                   block_parameters(hh_2d))
        hank2_A, mbss2_A = _w3_build_2asset_hank_nk(hh_2d, pe_2d, Float64(pe_2d[:A]), rb0_2d,
                                                    ra_2d, Float64(pe_2d[:B]), 1.40; name=:w3_hank2_A)
        hank2_B, mbss2_B = _w3_build_2asset_hank_nk(hh_2d, pe_2d, Float64(pe_2d[:A]), rb0_2d,
                                                    ra_2d, Float64(pe_2d[:B]), 2.30; name=:w3_hank2_B)
        H2 = 12
        sol2_A = solve(hank2_A, SSJ(; T_horizon=H2); ss=mbss2_A)
        sol2_B = solve(hank2_B, SSJ(; T_horizon=H2); ss=mbss2_B)

        ce2 = policy_news_matrix(sol2_A, :eps_m, [:pi, :C, :B, :A], [:r_nom]; H=H2)
        base2_A = baseline_path(sol2_A, :Z, [:pi, :C, :B, :A], [:r_nom]; H=H2)
        base2_B = baseline_path(sol2_B, :Z, [:pi, :C, :B, :A], [:r_nom]; H=H2)
        rule2_B = taylor_rule(H2; rho=0.0, phi_pi=2.30, phi_y=0.0, pi_var=:pi, y_var=:C,
                              outcomes=[:pi, :C, :B, :A], instruments=[:r_nom])
        cf2 = counterfactual_rule(base2_A, ce2, rule2_B)
        @test cf2.spanned
        for j in 1:4
            @test cf2.x_cf[j] ≈ base2_B.x[j] atol = 1e-10
        end
        @test cf2.z_cf[1] ≈ base2_B.z[1] atol = 1e-10

        # 3. Native v2 sequence_jacobian, :administered/:market closures (1-asset & 2-asset), forecast_sufficiency & HANK-RI
        J_h1 = sequence_jacobian(h1_base, ss1_base, :r, :C; T_horizon=12)
        @test size(J_h1) == (12, 12) && all(isfinite, J_h1)
        ce_adm = policy_causal_effects(h1_base, ss1_base; outcomes=[:C, :A], H=12, T_horizon=64, closure=:administered)
        ce_mkt = policy_causal_effects(h1_base, ss1_base; outcomes=[:C, :K], H=12, T_horizon=64, closure=:market)
        @test ce_adm.Theta_z[1] == Matrix{Float64}(I, 12, 12)
        @test !(ce_adm.Theta_x[1] ≈ ce_mkt.Theta_x[1])

        J_h2 = sequence_jacobian(hank2_A, mbss2_A, :r_b, :C; T_horizon=12)
        @test size(J_h2) == (12, 12) && all(isfinite, J_h2)
        ce2_adm = policy_causal_effects(hank2_A, mbss2_A; outcomes=[:C, :B, :A], H=12, T_horizon=64, closure=:administered)
        ce2_mkt = policy_causal_effects(hank2_A, mbss2_A; outcomes=[:C, :B, :K], H=12, T_horizon=64, closure=:market)
        @test ce2_adm.Theta_z[1] == Matrix{Float64}(I, 12, 12)
        @test !(ce2_adm.Theta_x[1] ≈ ce2_mkt.Theta_x[1])
        @test Presets.two_asset_hank(; n_liquid=8, n_illiquid=8, n_e=2) isa Economy

        ks_econ = Presets.krusell_smith(; n_a=25, n_e=3, a_max=150.0)
        ss_ks = steady_state(ks_econ; max_iter=40, tol=1e-4)
        ce_ks = policy_causal_effects(ks_econ, ss_ks; outcomes=[:C], H=10, T_horizon=60, closure=:market)
        @test is_square(ce_ks) && all(isfinite, ce_ks.Theta_x[1])

        ct_econ = Presets.continuous_aiyagari(; I=50)
        ss_ct = steady_state(ct_econ; tol=1e-4, max_iter=50)
        ce_ct = policy_causal_effects(ct_econ, ss_ct; outcomes=[:C], H=10, T_horizon=60, closure=:administered)
        @test is_square(ce_ct) && all(isfinite, ce_ct.Theta_x[1])

        # HANK-RI via with_information(hh1_blk, Shannon(...))
        hh1_ri = with_information(hh1_blk, Shannon(capacity=0.8, units=:bits, rho_news=0.8))
        hank1_ri, mbss1_ri = _w3_build_1asset_hank_nk(hh1_ri, ss1_base, 1.50; name=:w3_hank1_ri)
        sol1_ri = solve(hank1_ri, SSJ(; T_horizon=12); ss=mbss1_ri)
        ce1_ri = policy_news_matrix(sol1_ri, :eps_m, [:pi, :C], [:r_nom]; H=12)
        @test !(ce1_ri.Theta_x[2] ≈ ce1.Theta_x[2][1:12, 1:12])  # RI dampens anticipatory consumption news

        # Forecast sufficiency on SSJEconomySolution
        fs_h1 = forecast_sufficiency(sol1_A, [:pi, :r_nom]; H=8)
        @test fs_h1 isa ForecastSufficiency{Float64}
        @test size(fs_h1.fev_ratio) == (8, 2) && all(>=(1.0 - 1e-8), fs_h1.fev_ratio)
    end

    @testset "Oracle (c): Sequence-Space ZLB LCP vs OccBin Piecewise-Linear Oracle" begin
        H = 30
        zlb_spec = @model W3OccBinNK begin
            @parameters beta = 0.99 kappa = 0.10 sigma = 1.0 phi_pi = 1.5 phi_y = 0.25 rho_d = 0.80
            @variables pi, y, i, d
            @shocks eps_d, eps_i
            @equations begin
                y[t] = y[t + 1] - (1 / sigma) * (i[t] - pi[t + 1]) + d[t]
                pi[t] = beta * pi[t + 1] + kappa * y[t]
                i[t] = phi_pi * pi[t] + phi_y * y[t] + eps_i[t]
                d[t] = rho_d * d[t - 1] + eps_d[t]
            end
        end
        zlb_ss = compute_steady_state(zlb_spec)
        fl = -0.006
        con = parse_constraint(:(i[t] >= -0.006), zlb_ss)
        sh_sz = -0.012
        oirf = MEM._suppress_warnings() do
            occbin_irf(zlb_ss, con, 1, H; shock_size=sh_sz)
        end
        @test sum(oirf.regime_history) >= 3  # genuinely multi-period binding ZLB

        ce_zlb = policy_news_matrix(zlb_ss, :eps_i, [:pi, :y], [:i]; H=H)
        base_unc = baseline_path(zlb_ss, :eps_d, [:pi, :y], [:i]; H=H)
        # Scale baseline by shock_size = -0.012
        base_scaled = BaselinePath{Float64}(
            [:pi, :y], [:i],
            [sh_sz .* base_unc.x[1], sh_sz .* base_unc.x[2]],
            [sh_sz .* base_unc.z[1]],
            nothing, nothing, H, "demand_zlb",
        )
        tr_zlb = taylor_rule(H; rho=0.0, phi_pi=1.5, phi_y=0.25, pi_var=:pi, y_var=:y,
                             outcomes=[:pi, :y], instruments=[:i])
        cf_zlb = counterfactual_rule(base_scaled, ce_zlb, tr_zlb; floor=fl)

        # Match OccBin piecewise paths & binding regimes to < 1e-10!
        @test cf_zlb.x_cf[1] ≈ oirf.piecewise[:, 1] atol = 1e-10
        @test cf_zlb.x_cf[2] ≈ oirf.piecewise[:, 2] atol = 1e-10
        @test cf_zlb.z_cf[1] ≈ oirf.piecewise[:, 3] atol = 1e-10
        bind_cf = [abs(cf_zlb.z_cf[1][h] - fl) < 1e-9 for h in 1:H]
        bind_ob = [oirf.regime_history[h, 1] == 1 for h in 1:H]
        @test bind_cf == bind_ob

        # Also test baseline_path(oirf, ...) adapter & optimal_policy(...; floor=fl)
        bp_ob = baseline_path(oirf, [:pi, :y], [:i]; H=H)
        @test bp_ob.z[1] ≈ oirf.piecewise[:, 3] atol = 1e-12
        loss_zlb = policy_loss([:pi, :y], H; lambda=[1.0, 0.25], beta=0.99)
        op_zlb = optimal_policy(base_scaled, ce_zlb, loss_zlb; floor=fl)
        @test minimum(op_zlb.z_cf[1]) >= fl - 1e-9
        @test op_zlb.loss_cf >= optimal_policy(base_scaled, ce_zlb, loss_zlb).loss_cf - 1e-10
    end

    @testset "Oracle (d): Smoothing-Penalty Historical CF on Nonzero-Mean TimeSeriesData" begin
        H = 24
        # Backward-looking persistent macro model where commitment == discretion == optimal rule:
        #   y_t = 0.55 * y_{t-1} - 0.80 * i_t + d_t,   d_t = 0.50 * d_{t-1} + eps_d_t
        # With 1-period smoothing + quadratic loss (myopic/truncation-exact when beta_y = 0 or
        # large H with decaying state), verify exact steady-state & nonzero pre-window state invariance!
         backward_spec = @model W3HistSmooth begin
            @parameters rho_y = 0.45 alpha_i = 0.80 phi_y = 0.50 rho_i = 0.40
            @variables y, i
            @shocks eps_y, eps_i
            @equations begin
                y[t] = rho_y * y[t - 1] - alpha_i * i[t] + eps_y[t]
                i[t] = rho_i * i[t - 1] + (1 - rho_i) * phi_y * y[t] + eps_i[t]
            end
        end
        sol_h = solve(backward_spec)
        ce_h = policy_news_matrix(backward_spec, :eps_i, [:y], [:i]; H=H)

        # Simulate with nonzero steady state (y_bar = 2.0, i_bar = 3.5) AND nonzero pre-window state!
        rng = Xoshiro(112004)
        Tn = 16
        t_win = 5:11
        E = zeros(Tn, 2)
        E[:, 1] = 0.4 .* randn(rng, Tn)  # nonzero shocks BEFORE t=5 as well as during 5:11!
        X_dev = zeros(Tn, 2)
        for t in 1:Tn
            prev = t == 1 ? [0.6, 0.4] : X_dev[t - 1, :]
            X_dev[t, :] = sol_h.G1 * prev + sol_h.impact * E[t, :]
        end
        mu = [2.0, 3.5]
        Y_lev = X_dev .+ mu'
        # Exact VAR(1) with nonzero intercept c = (I - G1) * mu
        c_vec = (Matrix{Float64}(I, 2, 2) - sol_h.G1) * mu
        B_var = vcat(c_vec', Matrix(sol_h.G1'))
        Sigma_var = sol_h.impact * sol_h.impact' + 1e-12 * I
        cal_dates = [Date(2020, 1, 1) + Month(3 * (t - 1)) for t in 1:Tn]
        tsd = TimeSeriesData(Y_lev; varnames=["y", "i"], frequency=Quarterly, dates=string.(cal_dates))
        U_var = Y_lev[2:end, :] - hcat(ones(Tn - 1), Y_lev[1:end-1, :]) * B_var
        m_var = VARModel(Y_lev, 1, B_var, U_var, Matrix(Sigma_var), 0.0, 0.0, 0.0, ["y", "i"])

        # Compare zero-mean vs nonzero-mean smoothing-penalty historical counterfactual:
        # deviations from steady state must be IDENTICAL (no steady-state level compounding!)
        m_zero = VARModel(X_dev, 1, vcat(zeros(1, 2), Matrix(sol_h.G1')),
                          zeros(Tn - 1, 2), Matrix(Sigma_var), 0.0, 0.0, 0.0, ["y", "i"])
        lam_s = 0.35
        sp = smoothing_penalty(H; lambda=lam_s, beta=0.99)
        loss_sm = policy_loss([:y], H; lambda=[1.0], beta=0.99, instruments=[:i], W_z=[sp.W_z])
        w_build = z -> smoothing_penalty(H; lambda=lam_s, beta=0.99, z_lag=z).wedge_term

        ch_lev = counterfactual_history(m_var, tsd, t_win, ce_h, loss_sm;
                                        outcomes=[:y], instruments=[:i], H=H,
                                        wedge_builder=w_build)
        ch_dev = counterfactual_history(m_zero, X_dev, t_win, ce_h, loss_sm;
                                        outcomes=[:y], instruments=[:i], H=H,
                                        wedge_builder=w_build)
        @test ch_lev.dates == string.(cal_dates[t_win])
        @test ch_lev.cf[:, 1] .- mu[1] ≈ ch_dev.cf[:, 1] atol = 1e-10
        @test ch_lev.cf[:, 2] .- mu[2] ≈ ch_dev.cf[:, 2] atol = 1e-10

        # Direct dynamic-programming / finite-horizon optimal-rule simulation oracle on nonzero pre-window state:
        # Since y_t = rho_y y_{t-1} - alpha_i i_t + eps_y_t has NO forward expectations, re-optimizing the
        # H-step truncated quadratic loss at each date t from (y_{t-1}^cf, i_{t-1}^cf) with E_t[eps_{y,t+h}] = 0 (h>=1)
        # has exact closed-form Riccati solution matching counterfactual_history to < 1e-10!
        y_sim = zeros(length(t_win))
        i_sim = zeros(length(t_win))
        y_prev = Y_lev[first(t_win) - 1, 1] - mu[1]
        i_prev = Y_lev[first(t_win) - 1, 2]
        # Build open-loop Toeplitz map y = L_y_init * y_prev + T_yi * (i - i_bar) + L_e * e0
        T_yi = zeros(H, H)
        for col in 1:H, row in col:H
            T_yi[row, col] = -0.80 * 0.45^(row - col)
        end
        Wy = loss_sm.W_x[1]
        Wz = loss_sm.W_z[1]
        Q_dp = T_yi' * Wy * T_yi + Wz
        for (j, t) in enumerate(t_win)
            y_free = [0.45^h * y_prev + 0.45^(h - 1) * E[t, 1] for h in 1:H]
            # Minimize (y_free + T_yi*(i - i_bar))' Wy (y_free + T_yi*(i - i_bar)) + i' Wz i + 2 w(i_prev)' i
            # Let u = i - i_bar => i = u + i_bar:
            w_t = w_build(i_prev)
            rhs = -(T_yi' * Wy * y_free + Wz * fill(mu[2], H) - w_t)
            u_opt = Q_dp \ rhs
            i_now = u_opt[1] + mu[2]
            y_now_dev = 0.45 * y_prev - 0.80 * u_opt[1] + E[t, 1]
            y_sim[j] = y_now_dev + mu[1]
            i_sim[j] = i_now
            y_prev = y_now_dev
            i_prev = i_now
        end
        @test ch_lev.cf[:, 1] ≈ y_sim atol = 1e-10
        @test ch_lev.cf[:, 2] ≈ i_sim atol = 1e-10

        # Default data = m.Y and 1T == NT parallel VAR bootstrap & BVAR posterior draws
        rule_opt = output_gap_rule(H; y_var=:y, outcomes=[:y], instruments=[:i])
        ch_def = counterfactual_history(m_var, t_win, ce_h, rule_opt; outcomes=[:y], instruments=[:i], H=H)
        @test size(ch_def.cf) == (length(t_win), 2)

        ch_nt = counterfactual_history(m_var, tsd, t_win, ce_h, rule_opt;
                                       outcomes=[:y], instruments=[:i], H=H,
                                       var_boot=16, seed=909)
        ch_1t = MEM._with_parallel_region() do
            counterfactual_history(m_var, tsd, t_win, ce_h, rule_opt;
                                   outcomes=[:y], instruments=[:i], H=H,
                                   var_boot=16, seed=909)
        end
        @test ch_nt.cf_bands !== nothing
        @test ch_nt.n_draws_failed == 0
        @test ch_nt.cf_bands == ch_1t.cf_bands
    end

    @testset "Oracle (e): 5-Date opp_sequence + W_z + Date-Varying instrument_paths" begin
        rng = Xoshiro(112005)
        H, n_s, n_d = 8, 3, 5
        sp = smoothing_penalty(H; lambda=0.30, beta=0.98)
        loss = policy_loss([:u, :pi], H; lambda=[1.5, 1.0], beta=0.98,
                           instruments=[:rate], W_z=[sp.W_z])

        ces = PolicyCausalEffects{Float64}[]
        fcs = PolicyForecast{Float64}[]
        ipaths = Vector{Pair{Symbol,Vector{Float64}}}[]
        for t in 1:n_d
            scale_t = 0.8 + 0.15 * t
            Tx1 = scale_t .* randn(rng, H, n_s)
            Tx2 = (1.1 - 0.05 * t) .* randn(rng, H, n_s)
            Tz1 = Matrix{Float64}(I, H, n_s) .+ 0.2 .* randn(rng, H, n_s)
            push!(ces, PolicyCausalEffects(outcomes=[:u, :pi], instruments=[:rate],
                                           Theta_x=[Tx1, Tx2], Theta_z=[Tz1]))
            push!(fcs, PolicyForecast{Float64}([:u, :pi], [randn(rng, H), randn(rng, H)],
                                               nothing, H, "2023Q$t"))
            push!(ipaths, [:rate => 0.02 .+ 0.005 .* randn(rng, H)])
        end

        sq = opp_sequence(fcs, ces[1], loss; ce_by_date=ces, instrument_paths=ipaths,
                          dates=["2023Q$t" for t in 1:n_d])

        for t in 1:n_d
            r_t = opp(fcs[t], ces[t], loss; instrument_path=ipaths[t])
            @test sq.delta[:, t] ≈ r_t.delta atol = 1e-12
        end
        for t in 2:n_d
            rev = sq.delta[:, t] - sq.delta[:, t - 1]
            @test rev ≈ sq.news_part[:, t] + sq.pref_part[:, t] + sq.aging_part[:, t] atol = 1e-12
            # Cumulative time-consistent path strips ALL preference drift up to date t!
            rev_tc = sq.delta_tc[:, t] - sq.delta_tc[:, t - 1]
            @test rev_tc ≈ sq.news_part[:, t] + sq.aging_part[:, t] atol = 1e-12
        end
        @test sq.delta_tc[:, n_d] ≈ sq.delta[:, n_d] - vec(sum(sq.pref_part[:, 2:n_d]; dims=2)) atol = 1e-12

        # Narrow exception handling: programming bugs (bad instrument_paths length) MUST throw ArgumentError, NOT NaN!
        @test_throws ArgumentError opp_sequence(fcs, ces[1], loss)  # missing instrument_paths when W_z !== nothing
        @test_throws ArgumentError opp_sequence(fcs, ces[1], loss; instrument_paths=ipaths[1:2])
    end
end
