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

@testset "DSL-03 (#999): Presets.* Benchmark Parity & HA/SSJ Bugfix Regressions" begin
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

    @testset "_block_with_params & _economy_with_params on multi-block Economy (#1046)" begin
        hug = Presets.huggett(; n_a=15)
        hug_orig_b = hug.blocks[2].ir.parameters[1].value
        hug_new = MacroEconometricModels._economy_with_params(hug, Dict(:B_supply => 0.25))
        @test hug_new isa Economy
        @test hug_new.blocks[2].ir.parameters[1].value == 0.25
        @test hug_new.ir.blocks[1].parameters[1].value == 0.25
        @test hug.blocks[2].ir.parameters[1].value == hug_orig_b  # original not mutated
    end

    @testset "Economy first-class GE kwargs, NamedTuple metadata/steady_state, and SteadyStateKalman report" begin
        blk_ge = @block TinyGeMkt begin
            @inputs K, Z
            @outputs asset_mkt
            @equations begin
                :asset_mkt => asset_mkt[t] = K[t] - Z[t]
            end
        end

        econ_legacy = Economy(blk_ge;
            name=:ge_ergonomics,
            metadata=Pair{Symbol,Any}[
                :ge_unknowns => [:K],
                :ge_targets => [:asset_mkt],
                :ge_shocks => [:Z],
                :ge_exogenous => Dict{Symbol,Float64}(:Z => 1.0),
                :ge_bounds => (5.0, 80.0),
                :ge_guess => [10.0],
                :shock_rho => 0.95,
                :shock_sigma => 0.01,
            ],
        )
        econ_new = Economy(blk_ge;
            name=:ge_ergonomics,
            unknowns=[:K],
            targets=[:asset_mkt],
            ge_shocks=[:Z],
            exogenous=(Z=1.0,),
            bounds=(5.0, 80.0),
            initial_guess=[10.0],
            shock_rho=0.95,
            shock_sigma=0.01,
        )
        @test econ_new.ir.metadata == econ_legacy.ir.metadata
        d_legacy = M._econ_ge_defaults(econ_legacy)
        d_new = M._econ_ge_defaults(econ_new)
        @test d_new.unknowns == d_legacy.unknowns == [:K]
        @test d_new.targets == d_legacy.targets == [:asset_mkt]
        @test d_new.shocks == d_legacy.shocks == [:Z]
        @test d_new.exogenous == d_legacy.exogenous == Dict{Symbol,Float64}(:Z => 1.0)
        @test d_new.guess == d_legacy.guess == [10.0]
        @test d_new.bounds == d_legacy.bounds == (5.0, 80.0)
        @test d_new.meta == d_legacy.meta

        # Explicit kwargs override metadata cleanly without duplicate keys; Int/Float32 normalize to Float64
        econ_override = Economy(blk_ge;
            name=:ge_override,
            metadata=(ge_unknowns=[:Old], ge_exogenous=[:Z => 2], custom_tag=:ok),
            unknowns=[:K],
            exogenous=Dict(:Z => 1),
            shock_rho=1,
            shock_sigma=0.02f0,
        )
        keys_ov = first.(econ_override.ir.metadata)
        @test length(keys_ov) == length(unique(keys_ov))
        d_ov = M._econ_ge_defaults(econ_override)
        @test d_ov.unknowns == [:K]
        @test d_ov.exogenous == Dict{Symbol,Float64}(:Z => 1.0)
        @test d_ov.meta[:custom_tag] === :ok
        @test d_ov.meta[:shock_rho] === 1.0
        @test d_ov.meta[:shock_sigma] === Float64(0.02f0)

        # NamedTuple, Pair-vector, Dict metadata & nothing + invalid-type guards
        econ_meta_nt = Economy(blk_ge; name=:nt_meta, metadata=(ge_exogenous=(r_f=0.017,),))
        econ_meta_vec = Economy(blk_ge; name=:nt_meta, metadata=[:ge_exogenous => [:r_f => 0.017]])
        econ_meta_dict = Economy(blk_ge; name=:nt_meta, metadata=Dict(:ge_exogenous => (r_f=0.017,)))
        @test econ_meta_nt.ir.metadata == Pair{Symbol,Any}[:ge_exogenous => Dict{Symbol,Float64}(:r_f => 0.017)]
        @test econ_meta_vec.ir.metadata == econ_meta_nt.ir.metadata
        @test econ_meta_dict.ir.metadata == econ_meta_nt.ir.metadata
        @test isempty(Economy(blk_ge; name=:nil_meta, metadata=nothing).ir.metadata)
        @test_throws SpecificationError Economy(blk_ge; name=:bad_meta, metadata=42)
        @test_throws SpecificationError Economy(blk_ge; name=:bad_exog, exogenous=42)

        # NamedTuple and Dict steady_state match Pair-vector form
        econ_ss_nt = Economy(blk_ge; name=:ss_nt, steady_state=(z=1.0, y=1.0))
        econ_ss_dict = Economy(blk_ge; name=:ss_nt, steady_state=Dict(:z => 1.0, :y => 1.0))
        econ_ss_pair = Economy(blk_ge; name=:ss_nt, steady_state=[:z => 1.0, :y => 1.0])
        @test econ_ss_nt.ir.steady_state_exprs == econ_ss_pair.ir.steady_state_exprs
        @test Dict(econ_ss_dict.ir.steady_state_exprs) == Dict(econ_ss_pair.ir.steady_state_exprs)
        @test_throws SpecificationError Economy(blk_ge; name=:bad_ss, steady_state=[1 => 2.0])

        # SteadyStateKalman report(): 1-obs, multi-obs, and 0-obs unstable boundary
        ssk1 = steady_state_kalman([1.0;;], [0.5;;], [0.9;;], [0.2;;])
        txt1 = sprint(report, ssk1)
        @test occursin("Steady-State Kalman Filter (DARE)", txt1)
        @test occursin("Stable", txt1) && occursin("Yes", txt1)
        @test occursin("Gain K[i,1]", txt1)
        @test occursin(M._fmt(maximum(abs, ssk1.closed_loop_eigs); digits=4), txt1)
        @test occursin(M._fmt(ssk1.P_pred[1, 1]; digits=4), txt1)
        @test occursin(M._fmt(ssk1.P_filt[1, 1]; digits=4), txt1)
        @test occursin(M._fmt(ssk1.K_gain[1, 1]; digits=4), txt1)
        @test occursin(M._fmt(ssk1.F_innov[1, 1]; digits=4), txt1)
        @test count(==('\n'), txt1) >= 8
        @test sprint(show, MIME"text/plain"(), ssk1) == txt1
        compact1 = sprint(io -> show(IOContext(io, :compact => true), MIME"text/plain"(), ssk1))
        @test compact1 == sprint(show, ssk1)
        @test count(==('\n'), compact1) == 0

        ssk2 = steady_state_kalman([1.0 0.0; 0.0 1.0], [0.4 0.0; 0.0 0.6],
                                   [0.8 0.1; 0.0 0.7], [0.2 0.0; 0.0 0.3])
        txt2 = sprint(report, ssk2)
        @test occursin("Gain ||K[i,:]||_2", txt2)
        @test occursin("State 2", txt2) && occursin("Obs 2", txt2)
        @test occursin(M._fmt(norm(ssk2.K_gain[1, :]); digits=4), txt2)
        @test occursin(M._fmt(norm(ssk2.K_gain[2, :]); digits=4), txt2)
        @test occursin(M._fmt(ssk2.F_innov[2, 2]; digits=4), txt2)
        @test !occursin(r"\.\d{3,}[eE][-+]?\d", txt2)
        @test !occursin(r"\b(?:true|false)\b", txt2)

        ssk0 = M.SteadyStateKalman{Float64}(fill(1.0, 1, 1), fill(1.0, 1, 1),
                                            zeros(1, 0), zeros(0, 0), ComplexF64[1.05 + 0.0im])
        txt0 = sprint(report, ssk0)
        @test occursin("No", txt0)
        @test occursin("—", txt0)
        @test !occursin("Innovation Variance", txt0)

        # unit_root_summary NamedTuple report() (ADF/KPSS/PP + Ng-Perron/DF-GLS + empty boundary)
        rng = Xoshiro(2026)
        y_ur = cumsum(randn(rng, 120))
        urs = unit_root_summary(y_ur; tests=[:pp, :kpss, :adf], trend=:constant)
        txt_ur = sprint(report, urs)
        @test occursin("Unit Root Test Battery Summary", txt_ur)
        @test !occursin("Dict{Symbol", txt_ur)
        @test !occursin(r"\.\d{3,}[eE][-+]?\d", txt_ur)
        @test !occursin(r"\b(?:true|false)\b", txt_ur)
        pos_adf = findfirst("ADF", txt_ur)
        pos_kpss = findfirst("KPSS", txt_ur)
        pos_pp = findfirst("PP", txt_ur)
        @test pos_adf !== nothing && pos_kpss !== nothing && pos_pp !== nothing
        @test first(pos_adf) < first(pos_kpss) < first(pos_pp)
        @test occursin(M._fmt(urs.results[:adf].statistic), txt_ur)
        @test occursin(M._format_pvalue(urs.results[:adf].pvalue), txt_ur)
        @test occursin(M._fmt(urs.results[:kpss].statistic), txt_ur)
        @test occursin(M._fmt(urs.results[:pp].statistic), txt_ur)
        @test occursin("Constant", txt_ur)
        @test occursin("Conclusion: $(urs.conclusion)", txt_ur)

        urs_ng = unit_root_summary(y_ur; tests=[:ng_perron, :dfgls], trend=:trend)
        txt_ng = sprint(report, urs_ng)
        @test occursin("Ng-Perron (MZt)", txt_ng)
        @test occursin("DF-GLS", txt_ng)
        @test occursin(M._fmt(urs_ng.results[:ng_perron].MZt), txt_ng)
        @test occursin("—", txt_ng)
        @test occursin("Trend", txt_ng)

        urs_empty = (results=Dict{Symbol,AbstractUnitRootTest}(), conclusion="None run")
        txt_empty = sprint(report, urs_empty)
        @test !occursin("Unit Root Test Battery Summary", txt_empty)
        @test occursin("Conclusion: None run", txt_empty)
    end
end
