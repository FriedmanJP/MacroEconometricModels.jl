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
                                                       MacroEconometricModels.sym_var(:i, 0), :>=, MacroEconometricModels.sym_const(0.0);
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
                                      MacroEconometricModels.sym_var(:i, 0), :>=, MacroEconometricModels.sym_const(0.0);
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
        root = dirname(TEST_ROOT)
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

end
