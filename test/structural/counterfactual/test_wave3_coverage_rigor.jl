# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 3 (#1120) 6-pillar coverage & rigor suite for `src/structural/counterfactual/`:
#   - `model_ha_v2.jl`: `_v2_default_rate_symbol`, `_ssj_ge_shock_jacobian`,
#     `_ssj_shock_irf_vec`, `sequence_jacobian`, `SSJImpulseResponse`, `OccBinIRF`,
#     `forecast_sufficiency` and error contracts on lightweight analytical blocks.
#   - `lcp_zlb.jl`: `_cf_mode_transform`, `_cf_surprise_cols`, `_cf_lower_toeplitz`,
#     `_cf_normalize_rule_weights`, `_cf_normalize_floors`, `_cf_curb_retrench!`,
#     `_cf_rule_lcp_mapping`, `_cf_solve_floor_qp`, `_cf_solve_rule_with_floor`,
#     `lucas_wedge_decomposition` (complementarity, collapse to unconstrained, KKT).
#   - `modesty.jl`: `_modesty_forecast_se_from_{wold,dsge,ssj}`, `_modesty_resolve_se`
#     across all benchmark types, zero/2x scaling, zero-SE edges, `shock_cov` checks.
#   - Targeted rigor checks for uncovered branches in `empirical.jl`, `model_dsge.jl`,
#     `behavioral.jl`, `historical.jl`, `constrained.jl`, `kernel.jl`, `opp.jl`,
#     and `optimal_policy.jl`.

using Test
using Dates
using Distributions
using LinearAlgebra
using Random
using Statistics
using StatsAPI
using MacroEconometricModels

const MEM = MacroEconometricModels

# Minimal custom agent block reading `:R` (verifies `:R` default-rate fallback).
struct _CovStubAgentR <: AbstractAgentBlock
    name::Symbol
end
MEM.block_name(b::_CovStubAgentR) = b.name
MEM.block_ports(::_CovStubAgentR) = (inputs=[:R], outputs=[:C])
MEM.block_parameters(::_CovStubAgentR) = Dict{Symbol,Float64}()
MEM.block_capabilities(::_CovStubAgentR) = (HasMITTransition(), HasMitSSJ())
MEM.block_steady_state(::_CovStubAgentR, inputs::AbstractDict, ::AbstractDict) =
    Dict(:C => 1.0 - 0.5 * Float64(inputs[:R]))
function MEM.block_transition(::_CovStubAgentR, input_paths::AbstractDict, ss, ::AbstractDict, T::Int)
    R_p = Float64.(input_paths[:R])
    return Dict(:C => [1.0 - 0.5 * R_p[t] - 0.2 * (t < T ? R_p[t + 1] : R_p[T]) + 0.2 * R_p[T] for t in 1:T])
end

# Minimal linear 1-asset agent block with exact closed-form SS and forward anticipation.
struct _CovStubAgent1A <: AbstractAgentBlock
    name::Symbol
    a0::Float64
end
MEM.block_name(b::_CovStubAgent1A) = b.name
MEM.block_ports(::_CovStubAgent1A) = (inputs=[:r, :w], outputs=[:A, :C])
MEM.block_parameters(b::_CovStubAgent1A) = Dict(:a0 => b.a0)
MEM.block_capabilities(::_CovStubAgent1A) = (HasMITTransition(), HasMitSSJ())
function MEM.block_steady_state(b::_CovStubAgent1A, inputs::AbstractDict, ::AbstractDict)
    r = Float64(inputs[:r])
    w = Float64(inputs[:w])
    A = b.a0 + 10.0 * r + 0.5 * w
    C = 0.8 * w - 2.0 * r
    return Dict(:A => A, :C => C)
end
function MEM.block_transition(b::_CovStubAgent1A, input_paths::AbstractDict, ss, ::AbstractDict, T::Int)
    r_p = Float64.(input_paths[:r])
    w_p = Float64.(input_paths[:w])
    A_p = Vector{Float64}(undef, T)
    C_p = Vector{Float64}(undef, T)
    @inbounds for t in 1:T
        r_e = 0.7 * r_p[t] + 0.3 * (t < T ? r_p[t + 1] : r_p[T])
        w_e = 0.8 * w_p[t] + 0.2 * (t < T ? w_p[t + 1] : w_p[T])
        A_p[t] = b.a0 + 10.0 * r_e + 0.5 * w_e
        C_p[t] = 0.8 * w_e - 2.0 * r_e
    end
    return Dict(:A => A_p, :C => C_p)
end

struct _CovOnlyQ
    Q::Matrix{Float64}
    shock_names::Vector{String}
end
struct _CovEmptyIdent end

function _cov_build_tiny_ssj(; T_h::Int=10)
    K_ss = 2.5
    alpha = 0.36
    delta = 0.025
    r_ss = alpha * K_ss^(alpha - 1.0) - delta
    w_ss = (1.0 - alpha) * K_ss^alpha
    Y_ss = K_ss^alpha
    a0 = K_ss - 10.0 * r_ss - 0.5 * w_ss
    hh = _CovStubAgent1A(:CovHH, a0)
    firms = EquationBlock(
        :cov_firms;
        inputs=[:K, :pi, :Z, :eps_m],
        outputs=[:r_nom, :r, :mc, :w, :Y],
        params=[:alpha => alpha, :delta => delta, :r_ss => r_ss, :phi_pi => 1.5],
        variables=[:K, :pi, :Z, :eps_m, :r_nom, :r, :mc, :w, :Y],
        equations=[
            :r_nom => :(r_nom[t] = r_ss + phi_pi * pi[t] + eps_m[t]),
            :r     => :(r[t] = r_nom[t] - pi[t + 1]),
            :mc    => :(mc[t] = (r[t] + delta) / (alpha * Z[t] * K[t - 1]^(alpha - 1.0))),
            :w     => :(w[t] = (1.0 - alpha) * mc[t] * Z[t] * K[t - 1]^alpha),
            :Y     => :(Y[t] = Z[t] * K[t - 1]^alpha),
        ],
    )
    mkt = EquationBlock(
        :cov_mkt;
        inputs=[:A, :K, :pi, :mc],
        outputs=[:asset_mkt, :nkpc_res],
        params=[:beta_nk => 0.985, :kappa_nk => 0.12],
        variables=[:A, :K, :pi, :mc, :asset_mkt, :nkpc_res],
        equations=[
            :asset_mkt => :(asset_mkt[t] = A[t] - K[t]),
            :nkpc_res  => :(nkpc_res[t] = pi[t] - beta_nk * pi[t + 1] - kappa_nk * (mc[t] - 1.0)),
        ],
    )
    econ = Economy(firms, hh, mkt;
                   name=:cov_tiny_hank,
                   metadata=Pair{Symbol,Any}[
                       :ge_unknowns => [:K, :pi],
                       :ge_targets => [:asset_mkt, :nkpc_res],
                       :ge_shocks => [:Z, :eps_m],
                       :ge_exogenous => Dict(:Z => 1.0, :eps_m => 0.0),
                       :shock_rho => 0.75,
                       :shock_sigma => 0.01,
                   ])
    pe = block_steady_state(hh, Dict(:r => r_ss, :w => w_ss), block_parameters(hh))
    aggs = Dict{Symbol,Float64}(
        :K => K_ss, :A => pe[:A], :C => pe[:C], :r => r_ss, :r_nom => r_ss,
        :w => w_ss, :Y => Y_ss, :Z => 1.0, :eps_m => 0.0, :pi => 0.0, :mc => 1.0,
        :asset_mkt => 0.0, :nkpc_res => 0.0,
    )
    mbss = MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, Dict{Symbol,Float64}(:r => r_ss, :w => w_ss),
        Dict{Symbol,Any}(:CovHH => pe), MEM._econ_all_params(econ), 0.0, true, econ)
    sol = solve(econ, SSJ(; T_horizon=T_h); ss=mbss)
    return econ, mbss, sol
end

@testset "Wave 3 Coverage & 6-Pillar Rigor (#1120)" begin
    # Shared compact fixtures (estimated/solved once)
    nk_cov = @model W3CovNK begin
        @parameters beta = 0.99 kappa = 0.12 sigma = 1.0 phi_pi = 1.5 phi_y = 0.2 rho_d = 0.75
        @variables pi, y, i, d
        @shocks eps_d, eps_i
        @equations begin
            y[t] = y[t + 1] - (1 / sigma) * (i[t] - pi[t + 1]) + d[t]
            pi[t] = beta * pi[t + 1] + kappa * y[t]
            i[t] = phi_pi * pi[t] + phi_y * y[t] + eps_i[t]
            d[t] = rho_d * d[t - 1] + eps_d[t]
        end
    end
    sol_nk = solve(nk_cov)
    econ_1a, mbss_1a, sol_1a = _cov_build_tiny_ssj(; T_h=10)

    Y_var = dgp_var(Xoshiro(112081); A=[0.55 0.12; -0.08 0.50], B0=[1.0 0.0; 0.35 0.85], T=90).Y
    m_var = estimate_var(Y_var, 1; varnames=["y", "i"])
    post_bvar = estimate_bvar(Y_var, 1; n_draws=20, varnames=["y", "i"], seed=112082)
    Y_vecm = dgp_vecm(Xoshiro(112083); alpha=[0.0; 0.35], beta=[1.0; -1.0],
                      Gamma=Matrix(0.15 * I, 2, 2), T=90).Y
    m_vecm = estimate_vecm(Y_vecm, 2; rank=1, varnames=["y", "i"])

    @testset "1. model_ha_v2.jl: default rate symbols, SSJ Jacobians, IRF fallback & adapters" begin
        b_R = _CovStubAgentR(:HhR)
        e_R = Economy(b_R; name=:e_R)
        @test MEM._v2_default_rate_symbol(e_R) === :R

        b_eq_rb = EquationBlock(:eq_rb; inputs=[:r_b], outputs=[:x], variables=[:r_b, :x],
                                equations=[:x => :(x[t] = r_b[t])])
        b_eq_r = EquationBlock(:eq_r; inputs=[:r], outputs=[:x], variables=[:r, :x],
                               equations=[:x => :(x[t] = r[t])])
        b_eq_i = EquationBlock(:eq_i; inputs=[:x], outputs=[:i], variables=[:x, :i],
                               equations=[:i => :(i[t] = x[t])])
        b_eq_none = EquationBlock(:eq_n; inputs=[:x], outputs=[:y], variables=[:x, :y],
                                  equations=[:y => :(y[t] = x[t])])
        @test MEM._v2_default_rate_symbol(Economy(b_eq_rb; name=:e_rb)) === :r_b
        @test MEM._v2_default_rate_symbol(Economy(b_eq_r; name=:e_r)) === :r
        @test MEM._v2_default_rate_symbol(Economy(b_eq_i; name=:e_i)) === :i
        @test MEM._v2_default_rate_symbol(Economy(b_eq_none; name=:e_none)) === :r

        # _ssj_ge_shock_jacobian identities & error contracts
        J_self = MEM._ssj_ge_shock_jacobian(sol_1a, :eps_m, :eps_m)
        @test J_self == Matrix{Float64}(I, sol_1a.T_horizon, sol_1a.T_horizon)
        J_A = MEM._ssj_ge_shock_jacobian(sol_1a, :eps_m, :A)
        J_K = MEM._ssj_ge_shock_jacobian(sol_1a, :eps_m, :K)
        @test J_A ≈ J_K atol = 1e-10 # asset_mkt = A - K = 0 in GE!
        @test_throws ArgumentError MEM._ssj_ge_shock_jacobian(sol_1a, :no_shock, :K)
        @test_throws ArgumentError MEM._ssj_ge_shock_jacobian(sol_1a, :eps_m, :no_var)

        # sequence_jacobian on SSJEconomySolution & Economy
        @test sequence_jacobian(sol_1a, :eps_m, :K) ≈ J_K atol = 1e-12
        @test haskey(sol_1a.total_J, (:A, :K))
        @test sequence_jacobian(sol_1a, :K, :A) ≈ sol_1a.total_J[(:A, :K)] atol = 1e-12
        # Fallback to open-loop Economy Jacobian when neither shock nor cached total_J key
        @test !haskey(sol_1a.total_J, (:C, :r))
        J_fallback = sequence_jacobian(sol_1a, :r, :C)
        J_open = sequence_jacobian(econ_1a, mbss_1a, :r, :C; T_horizon=sol_1a.T_horizon)
        @test J_fallback ≈ J_open atol = 1e-12
        @test J_fallback[1, 1] ≈ -1.4 atol = 1e-8
        @test J_fallback[1, 2] ≈ -0.6 atol = 1e-8
        @test_throws ArgumentError sequence_jacobian(econ_1a, mbss_1a, :r, :C; T_horizon=0)
        @test_throws ArgumentError sequence_jacobian(econ_1a, mbss_1a, :bad_in, :C; T_horizon=6)
        @test_throws ArgumentError sequence_jacobian(econ_1a, mbss_1a, :r, :bad_out; T_horizon=6)

        # policy_causal_effects & policy_news_matrix alias & error guards
        ce_sol = policy_news_matrix(sol_1a, :eps_m, [:C, :K], [:r_nom]; H=6)
        ce_sol2 = policy_causal_effects(sol_1a, :eps_m, [:C, :K], [:r_nom]; H=6)
        @test ce_sol.Theta_x[1] == ce_sol2.Theta_x[1]
        @test_throws ArgumentError policy_causal_effects(sol_1a, :eps_m, [:C]; H=0)
        @test_throws ArgumentError policy_causal_effects(sol_1a, :eps_m, [:C]; H=15)
        @test_throws ArgumentError policy_causal_effects(sol_1a, :eps_m, Pair{Symbol,Symbol}[]; H=4)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], H=4, T_horizon=10, rule_closure=:bogus)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], H=0, T_horizon=10)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], H=12, T_horizon=10)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], instruments=[:a => :r, :b => :w], H=4, T_horizon=10)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=Pair{Symbol,Symbol}[], H=4, T_horizon=10)
        @test_throws ArgumentError policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], instruments=[:rate => :no_rate], H=4, T_horizon=10, rule_closure=:market)
        e_noge = Economy(b_eq_r; name=:noge)
        mb_noge = MultiBlockSteadyState{Float64,typeof(e_noge)}(
            Dict(:r => 0.01, :x => 0.01), Dict{Symbol,Float64}(), Dict{Symbol,Any}(), Dict{Symbol,Float64}(), 0.0, true, e_noge)
        @test_throws ArgumentError policy_causal_effects(e_noge, mb_noge; outcomes=[:x], H=4, T_horizon=10, rule_closure=:market)
        ce_sol_mkt = policy_causal_effects(sol_1a; outcomes=[:C], H=6, rule_closure=:market)
        @test ce_sol_mkt.Theta_x[1] ≈ policy_causal_effects(econ_1a, mbss_1a; outcomes=[:C], H=6, T_horizon=10, rule_closure=:market).Theta_x[1] atol = 1e-12

        # _ssj_shock_irf_vec fallback: stored z_vec reconstruction vs unit-impulse e_1
        z_custom = [0.75^(t - 1) * 0.02 for t in 1:sol_1a.T_horizon]
        sol_partial_irf = SSJEconomySolution{Float64,typeof(econ_1a)}(
            sol_1a.economy, sol_1a.steady_state, sol_1a.unknowns, sol_1a.targets, sol_1a.shocks,
            sol_1a.T_horizon, sol_1a.H_U, sol_1a.H_Z, sol_1a.G_U, sol_1a.total_J,
            sol_1a.G1, sol_1a.impact, sol_1a.C_obs, sol_1a.D_obs, sol_1a.obs_names,
            sol_1a.shock_names, sol_1a.eigenvalues, sol_1a.eu, sol_1a.explained_variance,
            Dict{Symbol,Dict{Symbol,Vector{Float64}}}(:eps_m => Dict(:eps_m => z_custom)),
        )
        v_rec = MEM._ssj_shock_irf_vec(sol_partial_irf, :eps_m, :K, 6)
        @test v_rec ≈ (J_K[1:6, :] * z_custom) atol = 1e-12
        sol_empty_irf = SSJEconomySolution{Float64,typeof(econ_1a)}(
            sol_1a.economy, sol_1a.steady_state, sol_1a.unknowns, sol_1a.targets, sol_1a.shocks,
            sol_1a.T_horizon, sol_1a.H_U, sol_1a.H_Z, sol_1a.G_U, sol_1a.total_J,
            sol_1a.G1, sol_1a.impact, sol_1a.C_obs, sol_1a.D_obs, sol_1a.obs_names,
            sol_1a.shock_names, sol_1a.eigenvalues, sol_1a.eu, sol_1a.explained_variance,
            Dict{Symbol,Dict{Symbol,Vector{Float64}}}(),
        )
        v_unit = MEM._ssj_shock_irf_vec(sol_empty_irf, :eps_m, :K, 6)
        @test v_unit ≈ J_K[1:6, 1] atol = 1e-12
        bp_int = baseline_path(sol_1a, 2, [:C], [:r_nom]; H=6, negate=true)
        bp_sym = baseline_path(sol_1a, :eps_m, [:C], [:r_nom]; H=6)
        @test bp_int.x[1] ≈ -bp_sym.x[1] atol = 1e-13
        @test_throws ArgumentError baseline_path(sol_1a, :eps_m, [:C]; H=0)
        @test_throws ArgumentError baseline_path(sol_1a, :bad_sh, [:C]; H=4)

        # SSJImpulseResponse baseline_path adapter
        p_y = [0.6^(t - 1) for t in 1:6]
        p_i = [0.4^(t - 1) for t in 1:6]
        ssj_ir = SSJImpulseResponse{Float64}(
            Dict(:y => p_y, :i => p_i), Dict(:y => p_y, :i => p_i),
            Dict(:y => zeros(6), :i => zeros(6)), Dict(:eps => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            [:y], [:mkt], 1, 6, Dict(:mkt => 0.0),
        )
        bp_ir = baseline_path(ssj_ir, :eps, [:y], [:i]; H=5, negate=true)
        @test bp_ir.x[1] ≈ -p_y[1:5] atol = 1e-14
        @test bp_ir.z[1] ≈ -p_i[1:5] atol = 1e-14
        @test bp_ir.label == "eps (negated)"
        @test_throws ArgumentError baseline_path(ssj_ir, [:y]; H=9)
        @test_throws ArgumentError baseline_path(ssj_ir, [:missing]; H=4)

        # OccBinIRF adapters (instrument_impact normalization & error contracts)
        mat_ob = [1.0 0.5 2.0; 0.6 0.3 1.0; 0.3 0.15 0.5; 0.1 0.05 0.2]
        occ_ok = OccBinIRF{Float64}(mat_ob, mat_ob, zeros(Int, 4, 1), ["pi", "y", "i"], "eps_d")
        ce_ob = policy_causal_effects(occ_ok, [:pi, :y], [:i]; H=4, normalize=:instrument_impact)
        @test ce_ob.Theta_z[1][1, 1] ≈ 1.0 atol = 1e-14
        @test ce_ob.Theta_x[1][:, 1] ≈ mat_ob[:, 1] ./ 2.0 atol = 1e-14
        @test baseline_path(occ_ok, :eps_d, [:pi], [:i]; H=3, negate=true).z[1] ≈ -mat_ob[1:3, 3] atol = 1e-14
        @test_throws ArgumentError policy_causal_effects(occ_ok, [:pi], [:i]; H=5)
        @test_throws ArgumentError policy_causal_effects(occ_ok, [:pi], [:i]; normalize=:bad)
        @test_throws ArgumentError policy_causal_effects(occ_ok, Symbol[], [:i])
        @test_throws ArgumentError policy_causal_effects(occ_ok, [:pi]; normalize=:instrument_impact)
        occ_z0 = OccBinIRF{Float64}(zeros(4, 3), zeros(4, 3), zeros(Int, 4, 1), ["pi", "y", "i"], "eps_d")
        @test_throws ArgumentError policy_causal_effects(occ_z0, [:pi], [:i]; normalize=:instrument_impact)
        @test_throws ArgumentError baseline_path(occ_ok, [:pi]; H=0)

        # forecast_sufficiency guards
        @test_throws ArgumentError forecast_sufficiency(sol_1a, [:pi]; H=0)
        @test_throws ArgumentError forecast_sufficiency(sol_1a, Symbol[]; H=4)
        @test_throws ArgumentError forecast_sufficiency(sol_1a, [:no_obs]; H=4)
    end

    @testset "2. lcp_zlb.jl: mode transform, weights, floor specs, curb retrench, QP & LCP" begin
        H = 5
        rng = Xoshiro(112084)
        # _cf_lower_toeplitz & _cf_surprise_cols (1-inst, 2-inst square, 2-inst thin)
        col = [1.0, 0.5, 0.25, 0.1]
        T_mat = MEM._cf_lower_toeplitz(col)
        @test T_mat == [1.0 0.0 0.0 0.0; 0.5 1.0 0.0 0.0; 0.25 0.5 1.0 0.0; 0.1 0.25 0.5 1.0]

        Tx2 = randn(rng, H, 2 * H)
        Tz2a = randn(rng, H, 2 * H)
        Tz2b = randn(rng, H, 2 * H)
        Dx2 = cat((Tx2 .+ 0.05 * d for d in -1:1)...; dims=3)
        Dz2a = cat((Tz2a .+ 0.05 * d for d in -1:1)...; dims=3)
        Dz2b = cat((Tz2b .+ 0.05 * d for d in -1:1)...; dims=3)
        ce_2sq = PolicyCausalEffects(outcomes=[:y], instruments=[:i, :qe],
                                     Theta_x=[Tx2], Theta_z=[Tz2a, Tz2b],
                                     Theta_x_draws=[Dx2], Theta_z_draws=[Dz2a, Dz2b])
        @test MEM._cf_surprise_cols(ce_2sq) == [1, H + 1]
        @test MEM._cf_mode_transform(ce_2sq, :news) === ce_2sq
        ce_2s = MEM._cf_mode_transform(ce_2sq, :surprise)
        @test ce_2s.Theta_x[1][:, 1:H] == MEM._cf_lower_toeplitz(Tx2[:, 1])
        @test ce_2s.Theta_x[1][:, (H + 1):(2 * H)] == MEM._cf_lower_toeplitz(Tx2[:, H + 1])
        @test ce_2s.Theta_x_draws[1][:, 1:H, 2] == MEM._cf_lower_toeplitz(Dx2[:, 1, 2])
        @test ce_2s.Theta_z_draws[2][:, (H + 1):(2 * H), 3] == MEM._cf_lower_toeplitz(Dz2b[:, H + 1, 3])
        @test endswith(ce_2s.shock_labels[1], "_surprise_t1")
        @test_throws ArgumentError MEM._cf_mode_transform(ce_2sq, :anticipate)

        ce_2thin = PolicyCausalEffects(outcomes=[:y], instruments=[:i, :qe],
                                       Theta_x=[randn(rng, H, 2)], Theta_z=[randn(rng, H, 2), randn(rng, H, 2)])
        @test MEM._cf_surprise_cols(ce_2thin) == [1, 2]

        # _cf_normalize_rule_weights
        @test MEM._cf_normalize_rule_weights(Float64, 2 * H, H, nothing) === nothing
        @test MEM._cf_normalize_rule_weights(Float64, 2 * H, H, collect(1.0:H)) == Diagonal(repeat(collect(1.0:H), 2))
        W_asym = [2.0 0.4; 0.0 3.0]
        @test MEM._cf_normalize_rule_weights(Float64, 2, 2, W_asym) == [2.0 0.2; 0.2 3.0]
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2 * H, H, [1.0, 2.0])
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2, 2, [-1.0, 1.0])
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2, 2, [0.0, 0.0])
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2, 2, ones(3, 3))
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2, 2, [1.0 NaN; 0.0 1.0])
        @test_throws ArgumentError MEM._cf_normalize_rule_weights(Float64, 2, 2, "bad")

        # _cf_normalize_floors (every container form, merge logic & error contract)
        @test isempty(MEM._cf_normalize_floors(Float64, [:i], H, nothing))
        @test isempty(MEM._cf_normalize_floors(Float64, [:i], H, -Inf))
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, Symbol[], H, 0.0)
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i, :qe], H, 0.0)
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, NaN)
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, Inf)
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i, :qe], H, zeros(H))
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, zeros(H - 1))
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, [0.0, NaN, 0.0, 0.0, 0.0])

        fv = [-Inf, 0.0, -0.5, -Inf, 0.2]
        nf_vec = MEM._cf_normalize_floors(Float64, [:i], H, fv)
        @test length(nf_vec) == 1 && nf_vec[1].active_h == [2, 3, 5] && nf_vec[1].bound == fv

        c1 = MEM.PathFloorConstraint{Float64}(:i, -0.2, 1:3)
        c2 = MEM.PathFloorConstraint{Float64}(:i, 0.1, 2:4)
        nf_single = MEM._cf_normalize_floors(Float64, [:i], H, c1)
        @test nf_single[1].active_h == [1, 2, 3]
        nf_merge = MEM._cf_normalize_floors(Float64, [:i], H, [c1, c2])
        @test nf_merge[1].bound[1:4] ≈ [-0.2, 0.1, 0.1, 0.1] atol = 1e-14
        @test nf_merge[1].active_h == [1, 2, 3, 4]

        nf_pair = MEM._cf_normalize_floors(Float64, [:i, :qe], H, [:i => 0.0, :qe => [-Inf, -1.0, -1.0, -Inf, -Inf]])
        @test length(nf_pair) == 2 && nf_pair[2].active_h == [2, 3]
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, [:nope => 0.0])
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, [:i => zeros(2)])
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, [:i => "bad"])
        @test_throws ArgumentError MEM._cf_normalize_floors(Float64, [:i], H, "bad")

        # _cf_curb_retrench! exact reverse-scan relaxation rule
        old_a = [true, true, true, false]
        new_a = [false, true, false, false]
        MEM._cf_curb_retrench!(new_a, old_a)
        @test new_a == [true, true, false, false]
        single_a = [false, false, false, false]
        MEM._cf_curb_retrench!(single_a, [true, false, false, false])
        @test single_a == [false, false, false, false]

        # _cf_rule_lcp_mapping edge cases
        r_peg1 = rate_peg_rule(H; outcomes=[:y], instruments=[:i])
        r_zero_az = PolicyRule{Float64}([:y], [:i], [Matrix{Float64}(I, H, H)], [zeros(H, H)], zeros(H), "no_az")
        @test MEM._cf_rule_lcp_mapping(r_peg1, [:i], nf_single, H, H - 1) === nothing
        @test MEM._cf_rule_lcp_mapping(r_peg1, [:qe], [MEM._NormalizedFloor{Float64}(1, :qe, zeros(H), [1])], H, H) === nothing
        @test MEM._cf_rule_lcp_mapping(r_zero_az, [:i], nf_single, H, H) === nothing

        # _cf_solve_floor_qp: empty, feasible warm-start, binding complementarity & infeasible error
        A_q = Matrix{Float64}(I, 3, 3)
        b_q = [2.0, -0.5, 1.0] # unconstrained nu* = [-2.0, 0.5, -1.0]
        Tz_q = [Matrix{Float64}(I, 3, 3)]
        zb_q = [zeros(3)]
        qp_empty = MEM._cf_solve_floor_qp(A_q, b_q, nothing, Tz_q, zb_q, MEM._NormalizedFloor{Float64}[], -b_q)
        @test qp_empty.nu == -b_q && qp_empty.kkt == 0.0 && isempty(qp_empty.binding_mask)

        nf_feas = [MEM._NormalizedFloor{Float64}(1, :i, [-5.0, -5.0, -5.0], [1, 2, 3])]
        qp_ws = MEM._cf_solve_floor_qp(A_q, b_q, nothing, Tz_q, zb_q, nf_feas, -b_q)
        @test qp_ws.nu == -b_q && qp_ws.kkt < 1e-13 && !any(qp_ws.binding_mask)

        nf_bind = [MEM._NormalizedFloor{Float64}(1, :i, [0.0, 0.0, -0.5], [1, 2, 3])]
        qp_b = MEM._cf_solve_floor_qp(A_q, b_q, nothing, Tz_q, zb_q, nf_bind, -b_q)
        @test qp_b.nu ≈ [0.0, 0.5, -0.5] atol = 1e-7
        @test qp_b.binding_mask == [true, false, true]
        @test qp_b.kkt < 1e-6
        slacks_b = Tz_q[1] * qp_b.nu - nf_bind[1].bound
        lam_b = max.(A_q' * (A_q * qp_b.nu + b_q), 0.0)
        @test all(>=(-1e-8), slacks_b)
        @test abs(dot(slacks_b, lam_b)) < 1e-7

        nf_infeas = [MEM._NormalizedFloor{Float64}(1, :i, [1.0, 0.0, -0.5], [1, 2, 3])]
        err_qp = try
            MEM._cf_solve_floor_qp(A_q, b_q, nothing, [zeros(3, 3)], zb_q, nf_infeas, zeros(3))
            nothing
        catch e
            e
        end
        @test err_qp isa ArgumentError
        @test occursin("infeasible", lowercase(err_qp.msg))

        # _cf_solve_rule_with_floor: unconstrained collapse, LCP complementarity, maxiter=1 QP fallback & ridge
        H_z = 12
        ce_z = policy_news_matrix(sol_nk, :eps_i, [:pi, :y], [:i]; H=H_z)
        bp_raw = baseline_path(sol_nk, :eps_d, [:pi, :y], [:i]; H=H_z)
        bp_z = BaselinePath{Float64}([:pi, :y], [:i], [-0.015 .* bp_raw.x[1], -0.015 .* bp_raw.x[2]],
                                     [-0.015 .* bp_raw.z[1]], nothing, nothing, H_z, "zlb_shock")
        tr_z = taylor_rule(H_z; rho=0.0, phi_pi=1.5, phi_y=0.2, pi_var=:pi, y_var=:y,
                           outcomes=[:pi, :y], instruments=[:i])
        cf_unc = counterfactual_rule(bp_z, ce_z, tr_z)
        cf_bigfl = counterfactual_rule(bp_z, ce_z, tr_z; floor=-1e6)
        @test cf_bigfl.x_cf[1] ≈ cf_unc.x_cf[1] atol = 1e-10
        @test cf_bigfl.z_cf[1] ≈ cf_unc.z_cf[1] atol = 1e-10

        fl_z = -0.005
        cf_fl = counterfactual_rule(bp_z, ce_z, tr_z; floor=fl_z)
        z_rule_imp = 1.5 .* cf_fl.x_cf[1] .+ 0.2 .* cf_fl.x_cf[2]
        @test all(>=(fl_z - 1e-10), cf_fl.z_cf[1])
        @test any(h -> abs(cf_fl.z_cf[1][h] - fl_z) < 1e-9, 1:H_z)
        @test abs(dot(cf_fl.z_cf[1] .- fl_z, max.(cf_fl.z_cf[1] .- z_rule_imp, 0.0))) < 1e-10

        # Direct maxiter=1 forces non-converged LCP fallback into :floor_qp
        M_z, b_z = MEM._mw_assemble(bp_z, ce_z, tr_z)
        nf_z = MEM._cf_normalize_floors(Float64, [:i], H_z, fl_z)
        res_qp_fb = MEM._cf_solve_rule_with_floor(M_z, b_z, tr_z, [:i], ce_z.Theta_z, bp_z.z, nf_z; maxiter=1)
        @test res_qp_fb.method_used === :floor_qp
        @test all(>=(fl_z - 1e-6), bp_z.z[1] + ce_z.Theta_z[1] * res_qp_fb.nu)

        # Ridge + floor routes directly through :floor_qp + lucas_wedge_decomposition with floor
        res_qp_r = MEM._cf_solve_rule_with_floor(M_z, b_z, tr_z, [:i], ce_z.Theta_z, bp_z.z, nf_z;
                                                 ridge=0.05, ridge_weights=fill(1.0, H_z))
        @test res_qp_r.method_used === :floor_qp
        @test all(>=(fl_z - 1e-6), bp_z.z[1] + ce_z.Theta_z[1] * res_qp_r.nu)

        lw_fl = lucas_wedge_decomposition(bp_z, ce_z, tr_z; floor=fl_z, ridge=0.01)
        @test lw_fl.x_news[1] ≈ lw_fl.x_surprise[1] + lw_fl.x_wedge[1] atol = 1e-12
        # Zero intervention -> exact zero wedge share
        bp_zero = BaselinePath{Float64}([:pi, :y], [:i], [zeros(H_z), zeros(H_z)], [zeros(H_z)], nothing, nothing, H_z, "z0")
        lw_zero = lucas_wedge_decomposition(bp_zero, ce_z, tr_z)
        @test all(iszero, lw_zero.wedge_l2_share)
    end

    @testset "3. modesty.jl: all SE benchmarks, zero/2x scaling, zero-SE & shock_cov" begin
        H_m = 6
        rng = Xoshiro(112085)
        Tx = Matrix{Float64}(I, H_m, H_m) .+ 0.2 .* tril(ones(H_m, H_m), -1)
        Tz = Matrix{Float64}(I, H_m, H_m)
        ce_m = PolicyCausalEffects(outcomes=[:y], instruments=[:i], Theta_x=[Tx], Theta_z=[Tz])
        bp_m = BaselinePath{Float64}([:y], [:i], [fill(0.4, H_m)], [fill(0.2, H_m)], nothing, nothing, H_m, "m")
        rule_peg = rate_peg_rule(H_m; outcomes=[:y], instruments=[:i])
        pc_m = counterfactual_rule(bp_m, ce_m, rule_peg)

        # Zero intervention -> exact 0 modesty statistic & p-value = 1.0
        bp_0 = BaselinePath{Float64}([:y], [:i], [zeros(H_m)], [zeros(H_m)], nothing, nothing, H_m, "z")
        pc_0 = counterfactual_rule(bp_0, ce_m, rule_peg)
        md_0 = test_modesty(pc_0, ones(H_m, 2))
        @test md_0.overall_max_eta == 0.0
        @test md_0.mahalanobis == 0.0
        @test md_0.mahalanobis_pvalue == 1.0
        @test md_0.modest

        # 2x intervention scaling -> exact 2x eta and 4x Mahalanobis
        bp_2 = BaselinePath{Float64}([:y], [:i], [2.0 .* bp_m.x[1]], [2.0 .* bp_m.z[1]], nothing, nothing, H_m, "m2")
        pc_2 = counterfactual_rule(bp_2, ce_m, rule_peg)
        se_2 = hcat(fill(0.5, H_m), fill(0.25, H_m))
        md_1 = test_modesty(pc_m, se_2)
        md_2 = test_modesty(pc_2, se_2)
        @test md_2.eta ≈ 2.0 .* md_1.eta atol = 1e-12
        @test md_2.overall_max_eta ≈ 2.0 * md_1.overall_max_eta atol = 1e-12
        @test md_2.mahalanobis ≈ 4.0 * md_1.mahalanobis atol = 1e-12

        # Outcomes-only matrix & vector SE (exact sqrt(h) scaling!)
        md_mat_x = test_modesty(pc_m, fill(0.5, H_m, 1))
        @test isempty(md_mat_x.instruments) && size(md_mat_x.eta) == (H_m, 1)
        md_vec_x = test_modesty(pc_m, [0.5])
        @test md_vec_x.forecast_se[:, 1] ≈ [0.5 * sqrt(Float64(h)) for h in 1:H_m] atol = 1e-13
        md_vec_all = test_modesty(pc_m, [0.5, 0.25])
        @test md_vec_all.forecast_se[:, 2] ≈ [0.25 * sqrt(Float64(h)) for h in 1:H_m] atol = 1e-13

        # Zero SE boundary: dx=0 -> 0.0, dx>0 -> +Inf, dx<0 -> -Inf
        pc_sgn = PolicyCounterfactual{Float64}(
            [:y], [:i], [zeros(2)], [zeros(2)], [[0.0, 1.0]], [[-1.0, 0.0]],
            nothing, nothing, zeros(2), ["s1", "s2"], zeros(2), 0.0, nothing, true, "sgn", 2,
            [0.16, 0.84], 0, 0, NaN, NaN, NaN)
        md_zse = test_modesty(pc_sgn, zeros(2, 2))
        @test md_zse.eta[1, 1] == 0.0 && md_zse.eta[2, 1] == Inf && md_zse.eta[1, 2] == -Inf

        # Empirical VAR, BVAR, VECM & WoldRepresentation (Float64 + Float32) + var_map
        wr_var = wold_representation(m_var; H=H_m)
        wr_f32 = WoldRepresentation{Float32}(Float32.(wr_var.Theta), Float32.(wr_var.Sigma_u), wr_var.varnames, nothing)
        md_var = test_modesty(pc_m, m_var)
        md_wr = test_modesty(pc_m, wr_var)
        md_wr32 = test_modesty(pc_m, wr_f32)
        @test md_var.forecast_se ≈ md_wr.forecast_se atol = 1e-13
        @test md_wr32.forecast_se ≈ md_wr.forecast_se atol = 1e-5
        expected_se_y = [sqrt(sum(abs2, wr_var.Theta[1:h, 1, :])) for h in 1:H_m]
        @test md_wr.forecast_se[:, 1] ≈ expected_se_y atol = 1e-13

        md_vmap = test_modesty(pc_m, wr_var; var_map=[:y => "i", :i => "y"])
        @test md_vmap.forecast_se[:, 1] ≈ md_wr.forecast_se[:, 2] atol = 1e-13
        @test_throws ArgumentError test_modesty(pc_m, wr_var; var_map=[:y => "y"])
        @test_throws ArgumentError test_modesty(pc_m, wold_representation(m_var; H=H_m - 1))

        md_bvar = test_modesty(pc_m, post_bvar)
        md_bvar_ref = test_modesty(pc_m, wold_representation(post_bvar; H=H_m, max_draws=0))
        @test md_bvar.forecast_se ≈ md_bvar_ref.forecast_se atol = 1e-13

        md_vecm = test_modesty(pc_m, m_vecm)
        md_vecm_ref = test_modesty(pc_m, wold_representation(to_var(m_vecm); H=H_m))
        @test md_vecm.forecast_se ≈ md_vecm_ref.forecast_se atol = 1e-13

        # DSGE var_map exact algebraic check
        md_dsge_m = test_modesty(pc_m, sol_nk; var_map=[:y => :pi, :i => :i])
        n_d = size(sol_nk.G1, 1)
        Q_d = sol_nk.impact * sol_nk.impact'
        acc_d = zeros(n_d, n_d)
        Al_d = Matrix{Float64}(I, n_d, n_d)
        pi_idx = findfirst(==(:pi), sol_nk.spec.endog)
        se_pi_ref = zeros(H_m)
        for h in 1:H_m
            acc_d .+= Al_d * Q_d * Al_d'
            se_pi_ref[h] = sqrt(acc_d[pi_idx, pi_idx])
            Al_d = sol_nk.G1 * Al_d
        end
        @test md_dsge_m.forecast_se[:, 1] ≈ se_pi_ref atol = 1e-13
        @test_throws ArgumentError test_modesty(pc_m, sol_nk; var_map=[:y => :pi])

        # Single-shock & multi-shock SSJEconomySolution exact cumulative variance additivity
        sol_1s = SSJEconomySolution{Float64,typeof(econ_1a)}(
            sol_1a.economy, sol_1a.steady_state, sol_1a.unknowns, sol_1a.targets, [:eps_m],
            sol_1a.T_horizon, sol_1a.H_U, sol_1a.H_Z, sol_1a.G_U, sol_1a.total_J,
            sol_1a.G1, sol_1a.impact, sol_1a.C_obs, sol_1a.D_obs, sol_1a.obs_names,
            ["eps_m"], sol_1a.eigenvalues, sol_1a.eu, sol_1a.explained_variance, sol_1a.irf_paths,
        )
        pc_ha = PolicyCounterfactual{Float64}(
            [:C], [:r_nom], [zeros(H_m)], [zeros(H_m)], [[0.01 * h for h in 1:H_m]], [zeros(H_m)],
            nothing, nothing, zeros(H_m), ["s$h" for h in 1:H_m], zeros(H_m), 0.0, nothing, true, "ha", H_m,
            [0.16, 0.84], 0, 0, NaN, NaN, NaN)
        md_ssj = test_modesty(pc_ha, sol_1s; var_map=[:C => :C, :r_nom => :r_nom])
        J_cm = MEM._ssj_ge_shock_jacobian(sol_1s, :eps_m, :C)
        @test md_ssj.forecast_se[:, 1] ≈ sqrt.(cumsum(abs2.(J_cm[1:H_m, 1]))) atol = 1e-13
        md_ssj_multi = test_modesty(pc_ha, sol_1a; var_map=[:C => :C, :r_nom => :r_nom])
        var_multi_ref = sum(cumsum(abs2.(MEM._ssj_ge_shock_jacobian(sol_1a, z, :C)[1:H_m, 1])) for z in sol_1a.shocks)
        @test md_ssj_multi.forecast_se[:, 1] ≈ sqrt.(var_multi_ref) atol = 1e-13
        @test_throws ArgumentError test_modesty(pc_ha, sol_1s; var_map=[:C => :C])
        @test_throws ArgumentError test_modesty(
            PolicyCounterfactual{Float64}([:C], Symbol[], [zeros(12)], Vector{Float64}[], [zeros(12)],
                Vector{Float64}[], nothing, nothing, zeros(12), ["s$h" for h in 1:12], zeros(12), 0.0,
                nothing, true, "h12", 12, [0.16, 0.84], 0, 0, NaN, NaN, NaN), sol_1s)

        # PolicyCausalEffects benchmark (square & thin) + missing var errors
        md_pce_sq = test_modesty(pc_m, ce_m)
        @test md_pce_sq.forecast_se[:, 1] ≈ sqrt.(cumsum(abs2.(Tx[:, 1]))) atol = 1e-13
        ce_thin_b = PolicyCausalEffects(outcomes=[:y], instruments=[:i],
                                        Theta_x=[randn(rng, H_m, 2)], Theta_z=[randn(rng, H_m, 2)])
        md_pce_th = test_modesty(pc_m, ce_thin_b)
        @test md_pce_th.forecast_se[:, 1] ≈ sqrt.(cumsum(sum(abs2, ce_thin_b.Theta_x[1]; dims=2)[:])) atol = 1e-13
        @test_throws ArgumentError test_modesty(pc_m, PolicyCausalEffects(outcomes=[:other], instruments=[:i],
                                                                          Theta_x=[Tx], Theta_z=[Tz]))
        @test_throws ArgumentError test_modesty(pc_m, PolicyCausalEffects(outcomes=[:y], instruments=[:other],
                                                                          Theta_x=[Tx], Theta_z=[Tz]))

        # Custom shock_cov Mahalanobis formula & 4-arg dispatch (PolicyRule & PolicyLoss)
        Z_c = randn(rng, H_m, H_m)
        S_cov = Z_c' * Z_c + 0.5 * Matrix{Float64}(I, H_m, H_m)
        md_cov = test_modesty(pc_m, ones(H_m, 2); shock_cov=S_cov)
        @test md_cov.mahalanobis ≈ dot(pc_m.nu, S_cov \ pc_m.nu) atol = 1e-11
        @test md_cov.mahalanobis_pvalue ≈ ccdf(Chisq(H_m), md_cov.mahalanobis) atol = 1e-12
        @test test_modesty(bp_m, ce_m, rule_peg).mahalanobis ≈ test_modesty(pc_m, ce_m).mahalanobis atol = 1e-12
        loss_m = policy_loss([:y], H_m; lambda=[1.0])
        @test test_modesty(bp_m, ce_m, loss_m).overall_max_eta ≈ test_modesty(optimal_policy(bp_m, ce_m, loss_m), ce_m).overall_max_eta atol = 1e-12

        # Validation error matrix
        @test_throws ArgumentError test_modesty(pc_m, ones(H_m, 2); threshold=0.0)
        @test_throws ArgumentError test_modesty(pc_m, ones(H_m, 2); shock_cov=ones(2, 2))
        @test_throws ArgumentError test_modesty(pc_m, ones(H_m, 2); shock_cov=-Matrix{Float64}(I, H_m, H_m))
        @test_throws ArgumentError test_modesty(pc_m, ones(H_m - 1, 2))
        @test_throws ArgumentError test_modesty(pc_m, [1.0, -0.1])
        @test_throws ArgumentError test_modesty(pc_m, [1.0, 1.0, 1.0])
        @test_throws ArgumentError test_modesty(pc_m, [1.0 NaN; 1.0 1.0; 1.0 1.0; 1.0 1.0; 1.0 1.0; 1.0 1.0])
        @test_throws ArgumentError test_modesty(pc_m, "bogus")
    end

    @testset "4. Targeted Counterfactual Seams: empirical, dsge, behavioral, historical, kernel, opp" begin
        rng = Xoshiro(112086)
        # empirical.jl: selectors, SVARModel(model=nothing), _extract_ident_impact, HC0-HC3 LP corr
        @test MEM._cf_normalize_var_pairs(["y", :i]) == [:y => "y", :i => "i"]
        @test_throws ArgumentError MEM._cf_normalize_var_pairs([123])
        @test_throws ArgumentError MEM._cf_normalize_shocks(3.14)
        svar_base = estimate_svar(m_var, recursive_pattern(2); rng=Xoshiro(112087))
        svar_nom = SVARModel{Float64}(svar_base.A, svar_base.B, svar_base.Q, svar_base.vcov, svar_base.se,
                                      svar_base.loglik, svar_base.lr_stat, svar_base.lr_df, svar_base.lr_pvalue,
                                      svar_base.pattern, svar_base.identification, svar_base.varnames,
                                      svar_base.shock_names, nothing, nothing)
        @test_throws ArgumentError policy_causal_effects(svar_nom, 1, [:y], [:i]; H=4)
        @test_throws ArgumentError baseline_path(svar_nom, 1, [:y], [:i]; H=4)
        @test policy_causal_effects(svar_nom, 1, [:y], [:i]; H=4, var_model=m_var).Theta_x[1] ≈
              policy_causal_effects(svar_base, 1, [:y], [:i]; H=4).Theta_x[1] atol = 1e-12
        @test baseline_path(svar_nom, 1, [:y], [:i]; H=4, var_model=m_var).x[1] ≈
              baseline_path(svar_base, 1, [:y], [:i]; H=4).x[1] atol = 1e-12
        B0_q, sn_q, _ = MEM._extract_ident_impact(m_var, _CovOnlyQ(Matrix{Float64}(I, 2, 2), ["s1", "s2"]))
        @test B0_q ≈ Matrix{Float64}(cholesky(Symmetric(m_var.Sigma)).L) atol = 1e-12
        @test sn_q == ["s1", "s2"]
        @test_throws ArgumentError MEM._extract_ident_impact(m_var, _CovEmptyIdent())
        mlp_base = estimate_lp(Y_var, 1, 3; varnames=["y", "i"])
        for est_cov in (WhiteEstimator(:hc0), WhiteEstimator(:hc1), WhiteEstimator(:hc2), WhiteEstimator(:hc3), DriscollKraayEstimator())
            mlp_hc = LPModel{Float64}(mlp_base.Y, mlp_base.shock_var, mlp_base.response_vars,
                                      mlp_base.horizon, mlp_base.lags, mlp_base.B, mlp_base.residuals,
                                      mlp_base.vcov, mlp_base.T_eff, est_cov, mlp_base.varnames, mlp_base.dates)
            R_hc = MEM._lp_joint_influence_corr(mlp_hc, 4)
            @test R_hc ≈ R_hc' atol = 1e-12
            @test all(≈(1.0), diag(R_hc))
        end

        # model_dsge.jl: String selectors, Integer shock index & validation
        @test MEM._cf_normalize_dsge_pairs(["pi", :y]) == [:pi => :pi, :y => :y]
        @test_throws ArgumentError MEM._cf_normalize_dsge_pairs([42])
        @test MEM._cf_resolve_dsge_shocks(2, [:eps_d, :eps_i]) == ([:eps_i], [2])
        @test_throws ArgumentError MEM._cf_resolve_dsge_shocks(9, [:eps_d, :eps_i])
        @test_throws ArgumentError MEM._cf_resolve_dsge_shocks(Symbol[], [:eps_d, :eps_i])
        @test_throws ArgumentError MEM._cf_resolve_dsge_shocks(3.14, [:eps_d, :eps_i])

        # behavioral.jl: Shannon cost mode (0, Inf, finite), NoisyChannel & decoupled multi-inst
        J_b = [t <= s ? 0.8^(s - t) : 0.4^(t - s) for t in 1:4, s in 1:4]
        @test apply_information(J_b, Shannon(cost=0.0)) == J_b
        J_sh_inf = apply_information(J_b, Shannon(cost=Inf))
        @test triu(J_sh_inf, 1) == zeros(4, 4)
        @test tril(J_sh_inf, 0) ≈ tril(J_b, 0) atol = 1e-14
        @test !(apply_information(J_b, Shannon(cost=0.4)) ≈ J_b)
        @test !(apply_information(J_b, NoisyChannel(precision=2.0)) ≈ J_b)
        J_nc_zero = apply_information(J_b, NoisyChannel(zeros(1, 1), ones(1, 1)))
        @test triu(J_nc_zero, 1) == zeros(4, 4)
        @test tril(J_nc_zero, 0) ≈ tril(J_b, 0) atol = 1e-14
        @test rational_inattention_jacobian(J_b, Inf; mode=:capacity, units=:nats) == J_b
        @test !(rational_inattention_jacobian(J_b, 0.5; mode=:capacity, units=:nats) ≈ J_b)
        @test MEM._cf_decoupled_behavioral_matrix(J_b, Matrix{Float64}[], 4, m -> 2 .* m) == 2 .* J_b
        # Singular Tz falls back cleanly without crashing
        @test MEM._cf_decoupled_behavioral_matrix(J_b, [zeros(4, 4)], 4, m -> 0.5 .* m) == 0.5 .* J_b
        # 2-instrument decoupled block transform preserves exact open-loop identity
        Tz_2a = Matrix{Float64}(I, 8, 8)[1:4, :]
        Tz_2b = Matrix{Float64}(I, 8, 8)[5:8, :]
        M_8 = hcat(J_b, 0.5 .* J_b)
        @test MEM._cf_decoupled_behavioral_matrix(M_8, [Tz_2a, Tz_2b], 4, m -> m) ≈ M_8 atol = 1e-13

        # historical.jl: unit-root mean fallback, TimeSeriesData extraction, targets, short bootstrap
        B_ur = vcat([1.0 1.0], Matrix{Float64}(I, 2, 2))
        @test MEM._var_unconditional_mean(B_ur, 1) == zeros(2)
        tsd_h = TimeSeriesData(Y_var[1:6, :]; varnames=["y", "i"], frequency=Quarterly)
        dat_h, dts_h, vn_h = MEM._cf18_extract_data_and_dates(Float64, tsd_h, 2:4, nothing)
        @test size(dat_h) == (6, 2) && dts_h == ["t2", "t3", "t4"] && vn_h == ["y", "i"]
        @test MEM._cf18_extract_data_and_dates(Float64, Y_var[1:6, :], 1:2, ["d1", "d2"])[2] == ["d1", "d2"]
        @test_throws ArgumentError MEM._cf18_extract_data_and_dates(Float64, "bad", 1:2, nothing)
        tsd_d = TimeSeriesData(Y_var[1:4, :]; varnames=["y", "i"], dates=["2020Q1", "2020Q2", "2020Q3", "2020Q4"])
        @test_throws ArgumentError MEM._cf18_extract_data_and_dates(Float64, tsd_d, 1:6, nothing)
        @test MEM._cf18_resolve_targets(Float64, nothing, [:y], [1], [1.5, 2.5]) == [1.5]
        @test MEM._cf18_resolve_targets(Float64, [:y => 3.0], [:y, :i], [1, 2], [1.5, 2.5]) == [3.0, 2.5]
        @test MEM._cf18_resolve_targets(Float64, [2.0], [:y], [1], [1.5, 2.5]) == [2.0]
        @test_throws ArgumentError MEM._cf18_resolve_targets(Float64, [1.0, 2.0], [:y], [1], [1.5, 2.5])
        @test_throws ArgumentError MEM._cf18_resolve_targets(Float64, "bad", [:y], [1], [1.5, 2.5])
        @test MEM._cf18_bootstrap_var_B(m_var, Y_var[1:4, :], Xoshiro(112088)) == m_var.B

        # kernel.jl: _pp_ridge_factor all branches & exact/minnorm guards
        @test MEM._pp_ridge_factor(Float64, 2, 4.0) == 2.0 * I
        @test MEM._pp_ridge_factor(Float64, 2, [4.0, 9.0]) == Diagonal([2.0, 3.0])
        @test size(MEM._pp_ridge_factor(Float64, 2, [1.0 1.0; 1.0 1.0]), 1) == 1
        @test size(MEM._pp_ridge_factor(Float64, 2, zeros(2, 2)), 1) == 0
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, -1.0)
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, [1.0])
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, [-1.0, 1.0])
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, ones(3, 3))
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, [1.0 0.0; 0.0 -1.0])
        @test_throws ArgumentError MEM._pp_ridge_factor(Float64, 2, "bad")
        @test_throws ArgumentError MEM._prepare_projection(Matrix{Float64}(I, 2, 2); method=:exact, ridge=0.1)

        # optimal_policy.jl & opp.jl: ridge+floor, z_wedge optimal_rule, manifest ridge_weights, degenerate Wald
        H_o = 4
        Tx_o = randn(rng, H_o, 2)
        Tz_o = hcat(ones(H_o), fill(0.5, H_o))
        ce_o = PolicyCausalEffects(outcomes=[:y], instruments=[:i], Theta_x=[Tx_o], Theta_z=[Tz_o])
        bp_o = BaselinePath{Float64}([:y], [:i], [-Tx_o * [-2.0, 0.5]], [fill(0.2, H_o)], nothing, nothing, H_o, "o")
        sp_o = smoothing_penalty(H_o; lambda=0.25, z_lag=0.1)
        loss_o = policy_loss([:y], H_o; lambda=[1.0], instruments=[:i], W_z=[sp_o.W_z])
        op_rf = optimal_policy(bp_o, ce_o, loss_o; z_wedge=[sp_o.wedge_term], floor=0.0, ridge=0.1, ridge_weights=[1.0, 2.0])
        @test all(>=(-1e-6), op_rf.z_cf[1]) && isfinite(op_rf.foc_norm)
        op_r = optimal_policy(bp_o, ce_o, loss_o; z_wedge=[sp_o.wedge_term], ridge=0.1, ridge_weights=[1.0, 2.0])
        g_ref = Tx_o' * op_r.x_cf[1] + Tz_o' * (sp_o.W_z * op_r.z_cf[1] - sp_o.wedge_term) + 0.1 .* ([1.0, 2.0] .* op_r.nu)
        @test op_r.foc_norm ≈ norm(g_ref) atol = 1e-11
        @test_throws ArgumentError optimal_rule(ce_o, loss_o)
        ce_sq_o = PolicyCausalEffects(outcomes=[:y], instruments=[:i], Theta_x=[randn(rng, H_o, H_o)], Theta_z=[Matrix{Float64}(I, H_o, H_o)])
        r_opt_w = optimal_rule(ce_sq_o, loss_o; z_wedge=[sp_o.wedge_term])
        @test r_opt_w.wedge ≈ sp_o.wedge_term atol = 1e-13
        @test_throws ArgumentError optimal_rule(ce_sq_o, policy_loss([:other], H_o; lambda=[1.0]))
        @test_throws ArgumentError optimal_rule(ce_sq_o, policy_loss([:y], H_o + 1; lambda=[1.0]))
        @test_throws ArgumentError optimal_rule(ce_sq_o, policy_loss([:y], H_o; lambda=[1.0], instruments=[:other], W_z=[sp_o.W_z]))

        fc_o = PolicyForecast{Float64}([:y], [bp_o.x[1]], [hcat((bp_o.x[1] .* (1 + 0.05 * d) for d in -2:2)...)], H_o, "t")
        for rw_opt in (2.0, [1.0, 2.0], [1.0 0.1; 0.1 2.0])
            ro = estimate_opp(fc_o, ce_o, loss_o; instrument_path=[:i => bp_o.z[1]],
                              z_wedge=[sp_o.wedge_term], ridge=0.05, ridge_weights=rw_opt,
                              n_sim=8, seed=112089)
            @test ro.manifest isa ReproManifest
        end
        r_const = OPPResult{Float64}([1.0, 2.0], [1.0, 2.0], ["s1", "s2"], zeros(2),
                                     0.0, 0.0, [zeros(H_o)], [zeros(H_o)],
                                     [bp_o.z[1]], [bp_o.z[1]], [:y], [:i], H_o, "c",
                                     repeat([1.0, 2.0], 1, 4), Dict{Float64,Matrix{Float64}}(),
                                     Dict{Float64,Vector{Bool}}(), 0, nothing)
        @test r_const.wald_stat == 0.0 && r_const.wald_df == 0 && r_const.pvalue == 1.0
        r_1d_n = OPPResult{Float64}([1.0, 2.0], [1.0, 2.0], ["s1", "s2"], zeros(2),
                                    0.0, 0.0, [zeros(H_o)], [zeros(H_o)],
                                    [bp_o.z[1]], [bp_o.z[1]], [:y], [:i], H_o, "1",
                                    reshape([1.0, 2.0], 2, 1), Dict{Float64,Matrix{Float64}}(),
                                    Dict{Float64,Vector{Bool}}(), 0, nothing)
        @test isnan(r_1d_n.wald_stat) && r_1d_n.wald_df == 0 && isnan(r_1d_n.pvalue)

        # constrained.jl: :projection dropping all offending shocks to zero
        ce_neg1 = PolicyCausalEffects(outcomes=[:y], instruments=[:i], Theta_x=[ones(H_o, 1)], Theta_z=[-ones(H_o, 1)])
        fc_neg1 = PolicyForecast{Float64}([:y], [-ones(H_o)], nothing, H_o, "t")
        cr_drop = MEM._suppress_warnings() do
            constrained_opp(fc_neg1, ce_neg1, policy_loss([:y], H_o; lambda=[1.0]),
                            [zlb_constraint(floor=0.0, instrument=:i)];
                            instrument_path=[:i => zeros(H_o)], method=:projection)
        end
        @test cr_drop.method_used === :projection
        @test !cr_drop.warm_start_feasible
        @test cr_drop.result.delta == [0.0]
        @test cr_drop.result.P_opp[1] == zeros(H_o)
    end
end
