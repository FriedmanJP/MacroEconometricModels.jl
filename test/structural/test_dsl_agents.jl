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

# =============================================================================
# External Custom AbstractAgentBlock Subtype (Open-World Extensibility Test)
# =============================================================================

struct _TestSearchAgentBlock <: AbstractAgentBlock
    name::Symbol
    beta::Float64
    phi::Float64
    eta::Float64
end

M.block_name(b::_TestSearchAgentBlock) = b.name
M.block_ports(::_TestSearchAgentBlock) = (inputs=[:r, :w], outputs=[:A, :U])
M.block_parameters(b::_TestSearchAgentBlock) = Dict(:beta => b.beta, :phi => b.phi, :eta => b.eta)
M.block_capabilities(::_TestSearchAgentBlock) = (HasMITTransition(), HasMitSSJ())

function M.block_steady_state(b::_TestSearchAgentBlock, inputs::AbstractDict, params::AbstractDict)
    r = Float64(inputs[:r])
    w = Float64(inputs[:w])
    # Smooth concave asset supply increasing in r and w, unemployment decreasing in w
    A_val = 2.0 + 18.0 * max(r + 0.02, 1e-4) + 1.5 * w
    U_val = clamp(0.15 / (1.0 + b.phi * max(w, 0.1)^b.eta), 0.01, 0.5)
    return Dict(:A => A_val, :U => U_val)
end

function M.block_transition(b::_TestSearchAgentBlock, input_paths::AbstractDict, ss,
                            params::AbstractDict, T::Int)
    r_p = Float64.(input_paths[:r])
    w_p = Float64.(input_paths[:w])
    A_p = zeros(Float64, T)
    U_p = zeros(Float64, T)
    # Forward-looking anticipation: asset supply depends on current AND next-period interest rate
    for t in 1:T
        r_lead = t < T ? r_p[t + 1] : r_p[T]
        r_eff = 0.65 * r_p[t] + 0.35 * r_lead
        A_p[t] = 2.0 + 18.0 * max(r_eff + 0.02, 1e-4) + 1.5 * w_p[t]
        U_p[t] = clamp(0.15 / (1.0 + b.phi * max(w_p[t], 0.1)^b.eta), 0.01, 0.5)
    end
    return Dict(:A => A_p, :U => U_p)
end

# Reference O(T^3) Sims RI sequence-space Jacobian for cross-checking O(T^2) optimization
function _ref_ri_jacobian_o3(J::AbstractMatrix{Float64}, G::Float64, rho_news::Float64)
    n = size(J, 1)
    G == 1.0 && return copy(Matrix{Float64}(J))
    omG = 1.0 - G
    out = zeros(Float64, n, n)
    for s in 1:n
        dw = Vector{Float64}(undef, s)
        w_prev = 0.0
        omG_tau = 1.0
        for tau in 1:s
            w_cur = if tau >= s
                1.0
            else
                omG_tau *= omG
                (1.0 - omG_tau) * (G + omG * (rho_news^(s - tau)))
            end
            dw[tau] = w_cur - w_prev
            w_prev = w_cur
        end
        for t in 1:n
            acc = 0.0
            for tau in 1:min(t, s)
                acc += dw[tau] * J[t - tau + 1, s - tau + 1]
            end
            out[t, s] = acc
        end
    end
    return out
end

@testset "DSL-03 (#999): Unified @agent, Traits, Pre-GE Information, Presets & HA/SSJ Bugfixes" begin

    # =========================================================================
    # Testset 1: Unified @agent Grammar Across All 5 Archetypes + Non-Convex
    # =========================================================================
    @testset "1. Unified @agent grammar across 5 archetypes + generic non-convex" begin
        # 1a. Discrete 1-asset infinite-horizon HA composed with @block Firms & AssetMarket
        hh_1d = @agent Household1D begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.96
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 20.0] grid=DoubleExpGrid(25)
            end
            @shocks begin
                e ~ Rouwenhorst(0.85, 0.3, 3)
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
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
        @test hh_1d isa AgentBlock
        @test hh_1d isa AbstractAgentBlock
        @test block_name(hh_1d) === :Household1D
        @test block_ports(hh_1d) == (inputs=[:r, :w], outputs=[:A, :C])
        @test has_capability(hh_1d, HasFakeNewsSSJ)
        @test has_capability(hh_1d, HasMITTransition)
        @test has_capability(hh_1d, HasGlobalVFI)

        firms_blk = @block Firms1D begin
            @inputs K, Z
            @outputs r, w, Y
            @parameters begin
                alpha = 0.36
                delta = 0.06
            end
            @equations begin
                :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
                :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
                :Y => Y[t] = Z[t] * K[t - 1]^alpha
            end
        end
        mkt_blk = @block AssetMkt1D begin
            @inputs A, K
            @outputs asset_mkt
            @equations begin
                :asset_mkt => asset_mkt[t] = A[t] - K[t]
            end
        end
        econ_1d = Economy(firms_blk, hh_1d, mkt_blk;
                          name=:agent_aiyagari,
                          metadata=Pair{Symbol,Any}[
                              :ge_unknowns => [:K],
                              :ge_targets => [:asset_mkt],
                              :ge_shocks => [:Z],
                              :ge_exogenous => Dict(:Z => 1.0),
                              :ge_bounds => (0.5, 12.0),
                              :shock_rho => 0.85,
                              :shock_sigma => 0.01,
                          ])
        ss_1d = steady_state(econ_1d; tol=1e-3, max_iter=25)
        @test ss_1d isa MultiBlockSteadyState
        @test isfinite(ss_1d[:K]) && ss_1d[:K] > 0.0
        @test isfinite(ss_1d[:r]) && isfinite(ss_1d[:w]) && isfinite(ss_1d[:C])
        @test abs(ss_1d[:asset_mkt]) < 5e-2

        sol_1d = solve(econ_1d, SSJ(; T_horizon=10, n_reduced=4); ss=ss_1d)
        @test sol_1d isa SSJEconomySolution
        @test "K" in sol_1d.variables && "r" in sol_1d.variables && "Y" in sol_1d.variables
        ir_1d = irf(sol_1d, 8)
        @test ir_1d isa ImpulseResponse
        @test all(isfinite, ir_1d.values)

        z_mit = [1.0 + 0.01 * 0.8^(t - 1) for t in 1:6]
        tr_1d = transition(econ_1d, z_mit; ss=ss_1d, max_iter=4, tol=1e-2)
        @test tr_1d isa EconomyTransition
        @test all(isfinite, tr_1d.paths[:K])

        # 1b. Discrete 2-asset infinite-horizon HA @agent
        hh_2d = @agent Household2D begin
            @time discrete infinite
            @inputs r_b, r_a, w
            @outputs B, A, C
            @parameters begin
                beta = 0.95
                sigma = 2.0
                chi = 0.5
            end
            @states begin
                @state b ∈ [0.0, 4.0] grid=:uniform n=5
                @state a ∈ [0.0, 6.0] grid=:uniform n=5
            end
            @shocks begin
                e ~ Rouwenhorst(0.8, 0.2, 2)
            end
            @controls c, d
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                b' = (1.0 + r_b) * b + w * e - d - 0.5 * chi * d^2 - c
                a' = (1.0 + r_a) * a + d
            end
            @aggregate begin
                B := ∫(b)
                A := ∫(a)
                C := ∫(c)
            end
        end
        @test length(hh_2d.ir.states) == 2
        pe_2d = block_steady_state(hh_2d, Dict(:r_b => 0.01, :r_a => 0.03, :w => 1.0), block_parameters(hh_2d))
        @test isfinite(pe_2d[:A]) && isfinite(pe_2d[:B]) && pe_2d[:C] > 0.0

        # 1c. Continuous-time HJB-KFE @agent
        ct_ag = @agent CTAgent begin
            @time continuous infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                rho = 0.05
                sigma = 2.0
            end
            @states begin
                @state a ∈ [0.0, 20.0] grid=:uniform n=40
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
        @test ct_ag.ir.clock === :continuous
        @test has_capability(ct_ag, HasMitSSJ)
        pe_ct = block_steady_state(ct_ag, Dict(:r => 0.03, :w => 1.0), block_parameters(ct_ag))
        @test isfinite(pe_ct[:A]) && pe_ct[:A] > 0.0 && pe_ct[:C] > 0.0

        # 1d. Finite-age OLG @agent
        olg_ag = @agent FiniteOLG begin
            @time discrete ages=1:8
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.96
                sigma = 2.0
                pension = 0.3
            end
            @states begin
                @state a ∈ [0.0, 15.0] grid=DoubleExpGrid(20)
            end
            @shocks begin
                e ~ Rouwenhorst(0.8, 0.2, 2)
            end
            @controls c
            @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
            @transition begin
                a' = (1.0 + r) * a + w * e * kappa_age * working + pension * retired - c
            end
            @terminal 0.0
            @demographics begin
                survival = 0.98
                retire_age = 6
                n_pop = 0.01
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        @test olg_ag.ir.horizon === :finite && olg_ag.ir.ages == 1:8
        pe_olg = block_steady_state(olg_ag, Dict(:r => 0.03, :w => 1.0), block_parameters(olg_ag))
        @test isfinite(pe_olg[:A]) && pe_olg[:A] >= 0.0 && pe_olg[:C] > 0.0

        # 1e. Discrete-continuous choice (DCEGM) @agent
        dc_ag = @agent RetireAgent begin
            @time discrete ages=1:6
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.96
                disutil = 0.4
                pension = 0.4
            end
            @states begin
                @state a ∈ [0.0, 10.0] grid=:power n=15
                @discrete d ∈ (:work, :retire) absorbing=(:retire,) taste_scale=0.0
            end
            @shocks begin
                e ~ DiscreteMarkov([0.8, 1.2], [0.8 0.2; 0.2 0.8])
            end
            @controls c
            @objective discount=beta flow=(log(c) - disutil * work)
            @transition begin
                a' = (1.0 + r) * a + w * e * work + pension * retire - c
            end
            @aggregate begin
                A := ∫(a)
                C := ∫(c)
            end
        end
        @test has_capability(dc_ag, HasMITTransition)
        @test !has_capability(dc_ag, HasFakeNewsSSJ)
        @test !has_capability(dc_ag, HasMitSSJ)
        pe_dc = block_steady_state(dc_ag, Dict(:r => 0.03, :w => 1.0), block_parameters(dc_ag))
        @test isfinite(pe_dc[:A]) && pe_dc[:C] > 0.0
        econ_dc = Economy(firms_blk, dc_ag, mkt_blk;
                          name=:agent_dcegm,
                          metadata=Pair{Symbol,Any}[
                              :ge_unknowns => [:K],
                              :ge_targets => [:asset_mkt],
                              :ge_shocks => [:Z],
                              :ge_exogenous => Dict(:Z => 1.0),
                          ])
        @test_throws SpecificationError solve(econ_dc, SSJ(; T_horizon=6))

        # 1f. Generic non-convex firm @agent solved via Howard VFI
        nc_firm = @agent NonConvexFirm begin
            @time discrete infinite
            @inputs w, Z
            @outputs K, Y
            @parameters begin
                beta = 0.96
                alpha = 0.35
                delta = 0.08
                kappa_adj = 0.25
            end
            @states begin
                @state k ∈ [0.2, 6.0] grid=:uniform n=16
            end
            @shocks begin
                z ~ Tauchen(0.8, 0.2, 3)
            end
            @controls kp
            @objective discount=beta flow=(Z * z * k^alpha - (kp - (1.0 - delta) * k) - kappa_adj * abs(kp - (1.0 - delta) * k) / max(k, 0.1) - 0.1 * w)
            @transition begin
                k' = kp
            end
            @aggregate begin
                K := ∫(k)
                Y := ∫(Z * z * k^alpha)
            end
        end
        pe_nc = block_steady_state(nc_firm, Dict(:w => 1.0, :Z => 1.0), block_parameters(nc_firm))
        @test isfinite(pe_nc[:K]) && pe_nc[:K] > 0.2 && pe_nc[:Y] > 0.0
    end

    # =========================================================================
    # Testset 2: Open-World Custom External AbstractAgentBlock
    # =========================================================================
    @testset "2. Open-world custom external AbstractAgentBlock in Economy" begin
        search_blk = _TestSearchAgentBlock(:search_hh, 0.98, 2.0, 1.0)
        firms = Presets.cobb_douglas_firm_block(; alpha=0.36, delta=0.05)
        mkt = Presets.asset_market_block()
        econ = Economy(firms, search_blk, mkt;
                       name=:custom_search_econ,
                       metadata=Pair{Symbol,Any}[
                           :ge_unknowns => [:K],
                           :ge_targets => [:asset_mkt],
                           :ge_shocks => [:Z],
                           :ge_exogenous => Dict(:Z => 1.0),
                           :ge_bounds => (0.5, 20.0),
                           :shock_rho => 0.9,
                           :shock_sigma => 0.01,
                       ])

        ss = steady_state(econ; tol=1e-8)
        @test ss.converged
        @test abs(ss[:asset_mkt]) < 1e-7
        @test ss[:K] ≈ ss[:A] atol=1e-7
        @test 0.01 <= ss[:U] <= 0.5

        sol = solve(econ, SSJ(; T_horizon=16, n_reduced=6); ss=ss)
        @test sol isa SSJEconomySolution
        @test "K" in sol.variables && "U" in sol.variables && "Y" in sol.variables
        ir = irf(sol, 12)
        @test all(isfinite, ir.values)
        fv = fevd(sol, 12)
        @test all(isfinite, fv.proportions)
        rng = Random.Xoshiro(123)
        sim = simulate(sol, 20; rng=rng)
        @test size(sim) == (20, length(sol.variables))
        @test all(isfinite, sim)

        z_path = [1.0 + 0.01 * 0.9^(t - 1) for t in 1:10]
        tr = transition(econ, z_path; ss=ss, tol=1e-6)
        @test tr.converged
        @test tr.max_residual < 1e-5
    end

    # =========================================================================
    # Testset 3: Polymorphic O(T^2) apply_information & Pre-GE SSJ
    # =========================================================================
    @testset "3. Polymorphic O(T^2) apply_information & pre-GE SSJ" begin
        # 3a. Cross-check O(T^2) rational_inattention_jacobian against naive O(T^3) reference
        rng = Random.Xoshiro(42)
        J_rand = randn(rng, 25, 25)
        for G in (0.0, 0.25, 0.6, 1.0), rn in (0.0, 0.5, 0.8, 0.95)
            J_fast = rational_inattention_jacobian(J_rand, G; mode=:gain, rho_news=rn)
            J_ref = _ref_ri_jacobian_o3(J_rand, G, rn)
            @test J_fast ≈ J_ref atol=1e-12 rtol=1e-12
        end
        # :bits vs :nats unit consistency
        J_bits = rational_inattention_jacobian(J_rand, 0.5; mode=:capacity, units=:bits)
        J_nats = rational_inattention_jacobian(J_rand, 0.5 * log(2); mode=:capacity, units=:nats)
        @test J_bits ≈ J_nats atol=1e-13
        @test rational_inattention_jacobian(J_rand, Inf; mode=:capacity) == J_rand

        # 3b. Polymorphic apply_information across all AbstractInformationStructure subtypes
        @test apply_information(J_rand, FullInformation()) == J_rand
        @test apply_information(J_rand, CognitiveDiscounting(0.7)) ≈ cognitive_discounting(J_rand, 0.7) atol=1e-13
        @test apply_information(J_rand, StickyInformation(0.25)) ≈ sticky_expectations(J_rand, 0.75) atol=1e-13
        @test apply_information(J_rand, StickyInformation(1.0)) == J_rand
        @test apply_information(J_rand, Shannon(capacity=0.5)) ≈ J_bits atol=1e-13
        @test apply_information(J_rand, Shannon(cost=0.0)) == J_rand
        J_cost = apply_information(J_rand, Shannon(cost=0.25))
        @test size(J_cost) == size(J_rand) && all(isfinite, J_cost)
        J_nc = apply_information(J_rand, NoisyChannel(precision=2.0))
        @test size(J_nc) == size(J_rand) && all(isfinite, J_nc)

        # 3c. Pre-GE SSJ attenuation via with_information (leaves steady_state bit-identical!)
        search_blk = _TestSearchAgentBlock(:search_hh, 0.98, 2.0, 1.0)
        firms = Presets.cobb_douglas_firm_block(; alpha=0.36, delta=0.05)
        mkt = Presets.asset_market_block()
        meta = Pair{Symbol,Any}[
            :ge_unknowns => [:K],
            :ge_targets => [:asset_mkt],
            :ge_shocks => [:Z],
            :ge_exogenous => Dict(:Z => 1.0),
            :ge_bounds => (0.5, 20.0),
            :shock_rho => 0.9,
            :shock_sigma => 0.01,
        ]
        econ_fire = Economy(firms, search_blk, mkt; name=:search_fire, metadata=meta)
        econ_ri = with_information(econ_fire, :search_hh => Shannon(capacity=0.3))
        econ_cd = with_information(econ_fire, :search_hh => CognitiveDiscounting(0.5))
        econ_si = with_information(econ_fire, :search_hh => StickyInformation(0.25))

        @test has_capability(with_information(search_blk, Shannon(capacity=0.3)), HasRationalInattention)
        @test with_information(search_blk, Shannon(capacity=0.3)) isa AbstractAgentBlock

        ss_fire = steady_state(econ_fire; tol=1e-9)
        ss_ri = steady_state(econ_ri; tol=1e-9)
        ss_cd = steady_state(econ_cd; tol=1e-9)
        ss_si = steady_state(econ_si; tol=1e-9)
        # First-order certainty equivalence: steady state is strictly unchanged
        @test ss_ri[:K] ≈ ss_fire[:K] atol=1e-12
        @test ss_cd[:K] ≈ ss_fire[:K] atol=1e-12
        @test ss_si[:K] ≈ ss_fire[:K] atol=1e-12

        # Pre-GE block_jacobian & GE SSJ solution strictly differ from FIRE (anticipation attenuated)
        sol_fire = solve(econ_fire, SSJ(; T_horizon=14, n_reduced=5); ss=ss_fire)
        sol_ri = solve(econ_ri, SSJ(; T_horizon=14, n_reduced=5); ss=ss_ri)
        sol_cd = solve(econ_cd, SSJ(; T_horizon=14, n_reduced=5); ss=ss_cd)
        sol_si = solve(econ_si, SSJ(; T_horizon=14, n_reduced=5); ss=ss_si)
        @test maximum(abs, sol_ri.irf_paths[:Z][:K] .- sol_fire.irf_paths[:Z][:K]) > 1e-6
        @test maximum(abs, sol_cd.irf_paths[:Z][:K] .- sol_fire.irf_paths[:Z][:K]) > 1e-6
        @test maximum(abs, sol_si.irf_paths[:Z][:K] .- sol_fire.irf_paths[:Z][:K]) > 1e-6

        # 3d. Inline @information on @block applies pre-GE apply_information in block_jacobian
        fwd_blk_fire = @block FwdFire begin
            @inputs x
            @outputs y
            @equations begin
                :eq => y[t] = 0.5 * x[t] + 0.5 * x[t + 1]
            end
        end
        fwd_blk_cd = @block FwdCD begin
            @inputs x
            @outputs y
            @information CognitiveDiscounting(0.5)
            @equations begin
                :eq => y[t] = 0.5 * x[t] + 0.5 * x[t + 1]
            end
        end
        J_ff = block_jacobian(fwd_blk_fire, 8; inputs=Dict(:x => 1.0))[(:y, :x)]
        J_fc = block_jacobian(fwd_blk_cd, 8; inputs=Dict(:x => 1.0))[(:y, :x)]
        @test J_fc ≈ apply_information(J_ff, CognitiveDiscounting(0.5)) atol=1e-10
        @test J_fc[1, 2] ≈ 0.25 atol=1e-8  # 0.5 * 0.5^1
    end

    # =========================================================================
    # Testset 4: Strict Lifecycle Verbs, Sequence-Space HA OccBin, Zero has_kind
    # =========================================================================
    @testset "4. Strict lifecycle verbs, sequence-space HA OccBin & zero has_kind switches" begin
        # 4a. Strict verb separation on MIT-only DCEGM preset
        dc_econ = Presets.dcegm_retirement(; n_a=25, n_periods=5)
        @test_throws SpecificationError solve(dc_econ, SSJ(; T_horizon=8))
        @test_throws SpecificationError solve(dc_econ)
        @test_throws SpecificationError solve(dc_econ, Perturbation(; order=1))
        ss_dc = steady_state(dc_econ; tol=1e-2, max_iter=15)
        @test ss_dc isa MultiBlockSteadyState && isfinite(ss_dc[:K])
        tr_dc = transition(dc_econ, [1.01, 1.005, 1.0, 1.0]; ss=ss_dc)
        @test tr_dc isa EconomyTransition && length(tr_dc.paths[:K]) == 4

        # 4b. True sequence-space HA OccBin (keeps heterogeneous-agent block_jacobian intact!)
        ha_hh = _TestSearchAgentBlock(:hh, 0.98, 2.0, 1.0)
        nk_agg = @block NKPolicy begin
            @inputs A, i, eps_d
            @outputs asset_mkt, taylor_res
            @parameters begin
                i_bar = 0.01
                phi_y = 0.4
                K_bar = 4.04
            end
            @equations begin
                :asset_mkt  => asset_mkt[t] = A[t] - K_bar - eps_d[t]
                :taylor_res => taylor_res[t] = i[t] - i_bar - phi_y * (A[t] - K_bar)
            end
        end
        # Simple bridge mapping nominal rate i -> real rate r and fixed wage w
        bridge = @block FisherBridge begin
            @inputs i
            @outputs r, w
            @equations begin
                :r => r[t] = i[t]
                :w => w[t] = 1.0
            end
        end
        ha_nk_econ = Economy(bridge, ha_hh, nk_agg;
                             name=:ha_nk_zlb,
                             constraints=[ConstraintIR(:zlb, :complementarity,
                                                       sym_var(:i, 0), :>=, sym_const(0.0);
                                                       target_eq=:taylor_res)],
                             metadata=Pair{Symbol,Any}[
                                 :ge_unknowns => [:i],
                                 :ge_targets => [:taylor_res],
                                 :ge_shocks => [:eps_d],
                                 :ge_exogenous => Dict(:eps_d => 0.0),
                                 :ge_bounds => (-0.01, 0.2),
                             ])
        # Build a clean 2-unknown HA+NK economy with ZLB on i >= 0
        fisher2_blk = @block Fisher2 begin
            @inputs i, Y
            @outputs r, w
            @equations begin
                :r => r[t] = i[t]
                :w => w[t] = 0.5 + 0.5 * Y[t]
            end
        end
        clearing2_blk = @block Clearing2 begin
            @inputs A, Y, i, eps_d
            @outputs goods_mkt, taylor_res
            @parameters begin
                i_bar = 0.02
                phi_y = 0.5
                Y_ss = 1.0
            end
            @equations begin
                :goods_mkt  => goods_mkt[t] = 0.1 * (A[t] - 4.22) + (Y[t] - Y_ss) - eps_d[t]
                :taylor_res => taylor_res[t] = i[t] - i_bar - phi_y * (Y[t] - Y_ss)
            end
        end
        ha_nk2 = Economy(
            fisher2_blk,
            ha_hh,
            clearing2_blk;
            name=:ha_nk_zlb2,
            constraints=[ConstraintIR(:zlb, :complementarity,
                                      sym_var(:i, 0), :>=, sym_const(0.0);
                                      target_eq=:taylor_res)],
            metadata=Pair{Symbol,Any}[
                :ge_unknowns => [:Y, :i],
                :ge_targets => [:goods_mkt, :taylor_res],
                :ge_shocks => [:eps_d],
                :ge_exogenous => Dict(:eps_d => 0.0),
                :ge_guess => [1.0, 0.02],
            ],
        )
        shk_zlb = zeros(12, 1)
        shk_zlb[1, 1] = -0.20
        shk_zlb[2, 1] = -0.10
        ob_sol = occbin_solve(ha_nk2, shk_zlb; n_periods=12)
        @test ob_sol isa OccBinSolution{Float64}
        @test ob_sol.converged
        i_col = findfirst(==("i"), ob_sol.varnames)
        @test i_col !== nothing
        i_lin = ob_sol.linear_path[:, i_col] .+ ob_sol.steady_state[i_col]
        i_pw = ob_sol.piecewise_path[:, i_col] .+ ob_sol.steady_state[i_col]
        @test minimum(i_lin) < 0.0
        @test minimum(i_pw) >= -1e-8
        @test any(ob_sol.regime_history[:, 1] .== 1)

        # 4c. Static code hygiene: zero has_kind switches across all 7 audited files & zero Core.eval in DSL/Presets
        root = dirname((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end))
        audited_7 = [
            "src/structural/dsge/gensys.jl",
            "src/structural/dsge/steady_state.jl",
            "src/structural/dsge/family_facades.jl",
            "src/structural/dsge/bayes_estimation.jl",
            "src/structural/dsge/occbin.jl",
            "src/structural/abcd/dsge_var.jl",
            "src/structural/dsge/heterogeneous/intermediary.jl",
        ]
        strip_docs_comments(s) = replace(replace(s, r"\"\"\"[\s\S]*?\"\"\"" => ""), r"#[^\n]*" => "")
        for rel in audited_7
            code = strip_docs_comments(read(joinpath(root, rel), String))
            @test !occursin("has_kind(", code)
        end
        for dir in ("src/structural/dsl", "src/structural/presets")
            for f in readdir(joinpath(root, dir); join=true)
                endswith(f, ".jl") || continue
                code = strip_docs_comments(read(f, String))
                @test !occursin("Core.eval", code)
                @test !occursin("invokelatest", code)
            end
        end
    end

    # =========================================================================
    # Testset 5: All 15 Presets.* Benchmark Parity
    # =========================================================================
    @testset "5. All 15 Presets.* archetype benchmark parity" begin
        # 5.1 Huggett
        hug_econ = Presets.huggett(; credit_limit=-2.0, a_max=6.0, n_a=50)
        ss_hug = steady_state(hug_econ; max_iter=80, tol=1e-3)
        ref_hug = compute_steady_state(M._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=50); max_iter=80, tol=1e-3)
        @test ss_hug[:r] ≈ ref_hug.prices[:r] atol=1e-6
        sol_hug = solve(hug_econ, SSJ(; T_horizon=12, n_reduced=4); ss=ss_hug)
        @test sol_hug isa SSJEconomySolution && all(isfinite, irf(sol_hug, 8).values)

        # 5.2 Krusell-Smith
        ks_econ = Presets.krusell_smith(; n_a=40, n_e=3, a_max=200.0)
        ss_ks = steady_state(ks_econ; max_iter=60, tol=1e-3)
        @test ss_ks.converged && ss_ks[:K] > 0.0 && isfinite(ss_ks[:r])

        # 5.3 One-Asset HANK
        h1_econ = Presets.one_asset_hank(; n_a=40, n_e=3, a_max=200.0)
        ss_h1 = steady_state(h1_econ; max_iter=60, tol=1e-3)
        @test ss_h1[:K] > 0.0 && isfinite(ss_h1[:r])

        # 5.4 Two-Asset HANK (construction + block_only + coarse GE)
        h2_blk = Presets.two_asset_hank(; n_liquid=8, n_illiquid=8, n_e=2, block_only=true)
        @test h2_blk isa DiscreteHAAgentBlock && h2_blk.grid.n_dims == 2
        h2_econ = Presets.two_asset_hank(; n_liquid=8, n_illiquid=8, n_e=2)
        @test h2_econ isa Economy

        # 5.5 Khan-Thomas
        kt_econ = Presets.khan_thomas(; n_k=10, n_eps=2)
        ss_kt = steady_state(kt_econ; tol=5e-3, max_iter=15)
        ref_kt = khan_thomas_steady_state(khan_thomas_example(; n_k=10, n_eps=2); tol=5e-3, max_iter=15)
        @test ss_kt[:w] ≈ ref_kt.w atol=1e-5
        @test ss_kt[:K] ≈ ref_kt.K atol=1e-5

        # 5.6 Bewley Banks
        bk_econ = Presets.bewley_banks(; n_n=14, n_xi=2)
        ss_bk = steady_state(bk_econ; tol=5e-3, max_iter=14)
        ref_bk = intermediary_steady_state(IntermediarySystem(; n_n=14, n_xi=2); tol=5e-3, max_iter=14)
        @test ss_bk[:rk] ≈ ref_bk.prices[:rk] atol=1e-5
        @test ss_bk[:L] ≈ ref_bk.aggregates[:L] atol=1e-5

        # 5.7 Continuous-Time Aiyagari
        ct_econ = Presets.continuous_aiyagari(; I=80)
        ss_ct = steady_state(ct_econ; tol=1e-4, max_iter=60)
        ref_ct = ct_steady_state(CTAiyagari(; I=80); tol=1e-4, max_iter=60)
        @test ss_ct[:r] ≈ ref_ct.r atol=1e-5
        @test ss_ct[:K] ≈ ref_ct.K atol=1e-4

        # 5.8 KMV Two-Asset Continuous Time (construction + block_only)
        kmv_blk = Presets.kmv_two_asset(; Ib=12, Ia=12, block_only=true)
        @test kmv_blk isa ContinuousTimeAgentBlock
        kmv_econ = Presets.kmv_two_asset(; Ib=12, Ia=12)
        @test kmv_econ isa Economy

        # 5.9 Blanchard OLG (exact steady state + saddle-path eigenvalue parity!)
        bl_econ = Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.1)
        ss_bl = steady_state(bl_econ)
        sol_bl = solve(bl_econ, Perturbation(; order=1); ss=ss_bl)
        ref_bl_m = BlanchardOLG(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98, Z=1.0, b=0.1)
        ref_bl_ss = blanchard_steady_state(ref_bl_m)
        ref_bl_sol = blanchard_solve(ref_bl_m, ref_bl_ss)
        @test ss_bl.original[1] ≈ ref_bl_ss.k atol=1e-8
        @test ss_bl.original[2] ≈ ref_bl_ss.C atol=1e-8
        @test ss_bl.original[3] ≈ ref_bl_ss.r atol=1e-8
        @test is_determined(sol_bl)
        # Stable non-TFP eigenvalue matches Blanchard saddle-path eigenvalue
        eigs_real = sort(abs.(sol_bl.eigenvalues))
        @test any(e -> abs(e - ref_bl_sol.stable_eig) < 1e-6, eigs_real)

        # 5.10 Life-Cycle OLG
        lc_econ = Presets.lifecycle_olg(; J=12, J_retire=9, n_a=30, income=lifecycle_income(0.9, 0.2, 3))
        ss_lc = steady_state(lc_econ; r_bounds=(-0.01, 0.12), tol=1e-4, max_iter=35)
        ref_lc = lifecycle_steady_state(
            LifeCycleOLG(; J=12, J_retire=9, n_a=30, income=lifecycle_income(0.9, 0.2, 3));
            r_bounds=(-0.01, 0.12), tol=1e-4, max_iter=35)
        @test ss_lc[:r] ≈ ref_lc.r atol=1e-6
        @test ss_lc[:K] ≈ ref_lc.K atol=1e-5

        # 5.11 DCEGM Retirement (tested in Testset 4 too)
        @test Presets.dcegm_retirement(; n_a=20, n_periods=4, block_only=true) isa DCEGMAgentBlock

        # 5.12 Smets-Wouters (2007)
        sw_econ = Presets.smets_wouters_2007()
        ss_sw = steady_state(sw_econ)
        sol_sw = solve(sw_econ, Perturbation(; order=1); ss=ss_sw)
        @test is_determined(sol_sw)
        @test is_stable(sol_sw)
        @test length(sol_sw.spec.endog) == 40
        @test length(sol_sw.spec.exog) == 7
        sw_core = Presets.smets_wouters_2007(; include_observables=false)
        sol_sw_core = solve(sw_core, Perturbation(; order=1))
        @test is_determined(sol_sw_core)
        @test length(sol_sw_core.spec.endog) == 33

        # 5.13 Sims (2003) & 5.14 Luo (2008) exact closed-form gain 1 - 2^(-2*kappa)
        sims_econ = Presets.sims_2003(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.5)
        sol_sims = solve(sims_econ, RationalInattention())
        @test sol_sims isa SimsKalmanSolution
        @test sol_sims.K_gain[1, 1] ≈ (1.0 - 2.0^(-2 * 0.5)) atol=1e-8

        luo_econ = Presets.luo_2008(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.75)
        sol_luo = solve(luo_econ, RationalInattention())
        @test sol_luo isa SimsKalmanSolution
        @test sol_luo.K_gain[1, 1] ≈ (1.0 - 2.0^(-2 * 0.75)) atol=1e-8

        # 5.15 Mackowiak-Wiederholt (2009)
        mw_econ = Presets.mackowiak_wiederholt_2009(; capacity=1.0)
        sol_mw = solve(mw_econ, RationalInattention())
        @test sol_mw.kappa_agg >= 0.0 && sol_mw.kappa_idio >= 0.0
        @test (sol_mw.kappa_agg + sol_mw.kappa_idio) ≈ 1.0 atol=1e-4
    end

    # =========================================================================
    # Testset 6: All 5 Audited HA / SSJ / Multi-Pop Bugfix Regression Tests
    # =========================================================================
    @testset "6. Audited HA/SSJ/multi-pop bugfix regressions" begin
        # Bug 1: 2-asset HetBlock construction + _block_evaluate + block_jacobian
        spec2 = M._two_asset_hank_example(; n_liquid=8, n_illiquid=8, n_e=2)
        hh2 = M._hh(spec2)
        prices2 = Dict(:r => 0.02, :r_a => 0.03, :r_b => 0.01, :w => 1.0, :div => 0.0, :tau => 0.02)
        c2, b2, a2, _, V2, conv2 = M._two_asset_hh_solve(
            hh2.individual, hh2.grid, hh2.income, prices2;
            hh_solver=:egm, max_iter=60, tol=1e-5, howard_steps=5, return_conv=true)
        Lam2 = M._build_transition_matrix(b2, a2, hh2.grid, hh2.income)
        D2, _ = M._stationary_dist_young(Lam2; max_iter=5000, tol=1e-10)
        D2_r = reshape(D2, 8, 8, 2)
        ss2 = HASteadyState{Float64}(
            Dict{Symbol,Array{Float64}}(:consumption => c2, :liquid_savings => b2, :illiquid_savings => a2),
            D2_r, V2, prices2, Dict(:A => 1.0, :B => 1.0, :K => 1.0),
            hh2.grid, hh2.income, conv2, 1, 0.0, 0.0)
        hb2 = HetBlock(spec2, ss2; inputs=[:r_a, :r_b, :w], outputs=[:A, :B, :C], name=:hh2)
        @test hb2 isa HetBlock{Float64}
        @test isfinite(hb2.ss_outputs[:A]) && isfinite(hb2.ss_outputs[:B]) && hb2.ss_outputs[:C] > 0.0
        Th2 = 5
        in2 = Dict(:r_a => fill(0.03, Th2), :r_b => fill(0.01, Th2), :w => fill(1.0, Th2))
        ev2 = M._block_evaluate(hb2, in2, Th2)
        @test length(ev2[:A]) == Th2 && all(isfinite, ev2[:A]) && all(isfinite, ev2[:B])
        @test ev2[:A][1] ≈ hb2.ss_outputs[:A] atol=1e-3
        J2 = block_jacobian(hb2, Th2)
        @test haskey(J2, (:A, :r_a)) && haskey(J2, (:B, :r_b)) && all(isfinite, J2[(:A, :r_a)])

        # Bug 2: Endogenous-labor _egm_backward_step fixed-point (GHH & separable) + :L in production SSJ
        for kind in (:ghh, :separable)
            spec_l = M._endogenous_labor_example(; kind=kind, n_a=40, a_max=500.0)
            hh_l = M._hh(spec_l)
            p_l = Dict(:r => 0.008, :w => 1.5)
            c_ss, a_ss, conv_l = M._egm_solve(hh_l.individual, hh_l.grid, hh_l.income, p_l;
                                              max_iter=2500, tol=1e-10)
            @test conv_l
            c_step, a_step = M._egm_backward_step(hh_l.individual, hh_l.grid, hh_l.income, p_l, c_ss;
                                                  prices_next=p_l)
            @test maximum(abs, c_step .- c_ss) < 1e-7
            @test maximum(abs, a_step .- a_ss) < 1e-7
        end
        spec_el = M._endogenous_labor_example(; kind=:ghh, n_a=40, a_max=500.0)
        ss_el = compute_steady_state(spec_el; max_iter=50, tol=1e-3)
        sol_el = solve(spec_el; method=:ssj, ss=ss_el, T_horizon=12, n_reduced=4)
        @test sol_el isa HADSGESolution
        @test size(sol_el.jacobians[:H_U]) == (24, 24)  # 2 unknowns (:K, :L) × T=12
        @test "K" in sol_el.variables && "L" in sol_el.variables && "Y" in sol_el.variables

        # Bugs 3 & 4: Multi-variable Ho-Kalman + real sigma_z scaling on production SSJ
        spec_ks = load_ha_example(:krusell_smith)
        hh_ks = M._hh(spec_ks)
        # Compact grid for fast verification
        g_fast = HAGrid(; assets=(0.0, 300.0, 40), income_states=3, grid_type=:geometric)
        inc_fast = M._unit_mean_lognormal_income(0.95, 0.4, 3)
        ip_fast = IndividualProblem{Float64}(hh_ks.individual.utility, hh_ks.individual.utility_prime,
                                             hh_ks.individual.utility_prime_inv, 0.985,
                                             M._ks_budget, [0.0], nothing, 1)
        hh_f1 = HouseholdSystem{Float64}(ip_fast, inc_fast, g_fast,
                                         Pair{Symbol,Function}[:K => M._agg_var1],
                                         Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0,
                                              :rho_z => 0.9, :sigma_z => 0.007))
        sp_s1 = M._wrap_ha_spec(hh_f1; params=[:alpha, :delta, :rho_z, :sigma_z],
                                param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.9, :sigma_z => 0.007))
        sp_s2 = M._wrap_ha_spec(hh_f1; params=[:alpha, :delta, :rho_z, :sigma_z],
                                param_values=Dict(:alpha => 0.36, :delta => 0.025, :rho_z => 0.9, :sigma_z => 0.014))
        ss_f = compute_steady_state(sp_s1; max_iter=60, tol=1e-3)
        sol_s1 = solve(sp_s1; method=:ssj, ss=ss_f, T_horizon=14, n_reduced=5)
        sol_s2 = solve(sp_s2; method=:ssj, ss=ss_f, T_horizon=14, n_reduced=5)
        @test sol_s1.variables == ["K", "r", "w", "Y"]
        @test size(sol_s1.C_obs, 1) == 4
        ir1 = irf(sol_s1, 8)
        ir2 = irf(sol_s2, 8)
        @test ir1.variables == ["K", "r", "w", "Y"]
        # Doubling sigma_z doubles the IRF exactly
        @test ir2.values ≈ 2.0 .* ir1.values rtol=1e-5

        # Bug 5: Mixed-agent Economy DAG (Household + Firm + Bank in one Economy!)
        hh_mix = _TestSearchAgentBlock(:households, 0.98, 2.0, 1.0)
        firm_mix = Presets.khan_thomas(; n_k=8, n_eps=2, block_only=true)
        bank_mix = Presets.bewley_banks(; n_n=10, n_xi=2, block_only=true)
        mkt_mix = @block MixedClearing begin
            @inputs A, K, L, Y, r, w, rk, Z
            @outputs asset_mkt, wage_mkt, credit_mkt
            @parameters begin
                phi = 2.4
                alpha = 0.33
            end
            @equations begin
                :asset_mkt  => asset_mkt[t] = A[t] - K[t] - L[t] - 3.0
                :wage_mkt   => wage_mkt[t] = w[t] - 0.5 * Y[t]
                :credit_mkt => credit_mkt[t] = L[t] - (alpha * Z[t] / rk[t])^(1.0 / (1.0 - alpha))
            end
        end
        mixed_econ = Economy(hh_mix, firm_mix, bank_mix, mkt_mix;
                             name=:hh_firm_bank,
                             metadata=Pair{Symbol,Any}[
                                 :ge_unknowns => [:r, :w, :rk],
                                 :ge_targets => [:asset_mkt, :wage_mkt, :credit_mkt],
                                 :ge_shocks => [:Z],
                                 :ge_exogenous => Dict(:Z => 0.25, :R => 1.01),
                                 :ge_guess => [0.02, 1.2, 0.05],
                                 :shock_rho => 0.8,
                                 :shock_sigma => 0.01,
                             ])
        ss_mix = steady_state(mixed_econ; tol=1e-2, max_iter=20)
        @test ss_mix isa MultiBlockSteadyState
        @test isfinite(ss_mix[:A]) && isfinite(ss_mix[:K]) && isfinite(ss_mix[:L])
        sol_mix = solve(mixed_econ, SSJ(; T_horizon=6, n_reduced=2, eps=1e-3); ss=ss_mix)
        @test sol_mix isa SSJEconomySolution
        @test size(sol_mix.H_U) == (18, 18)  # 3 unknowns × T=6
        @test all(isfinite, irf(sol_mix, 6).values)
    end
end
