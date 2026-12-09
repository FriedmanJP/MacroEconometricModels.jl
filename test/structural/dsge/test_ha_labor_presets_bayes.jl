# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
const _hh = MacroEconometricModels._hh
using LinearAlgebra
using Statistics
using Random
using Distributions

@testset "HA Endogenous Labor, Presets & Multi-Chain Bayes" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 18c: Endogenous labor supply (GHH / separable) — [T256] #355
# ─────────────────────────────────────────────────────────────────────────────

@testset "Endogenous labor supply" begin
    _ha_ip(base, ls) = IndividualProblem{Float64}(
        _hh(base).individual.utility, _hh(base).individual.utility_prime,
        _hh(base).individual.utility_prime_inv, _hh(base).individual.beta,
        _hh(base).individual.budget_fn, _hh(base).individual.borrowing_constraint,
        nothing, 1; labor=ls)

    @testset "LaborSupply construction" begin
        ls = LaborSupply(; kind=:ghh, psi=2.0, frisch=0.5)
        @test ls isa LaborSupply{Float64}
        @test ls.kind === :ghh && ls.psi ≈ 2.0 && ls.frisch ≈ 0.5 && ls.n_max == Inf
        @test_throws ArgumentError LaborSupply(; kind=:bogus)
        @test_throws ArgumentError LaborSupply(; psi=0.0)
        @test_throws ArgumentError LaborSupply(; frisch=-1.0)
        @test_throws ArgumentError LaborSupply(; n_max=0.0)

        # ORACLE (closed form): ψ n^{1/φ} = w·e ⟹ n = (w e/ψ)^φ
        for (psi, phi, we) in ((2.0, 0.5, 3.0), (1.0, 1.0, 0.4), (3.5, 0.25, 7.0))
            l = LaborSupply(; kind=:ghh, psi=psi, frisch=phi)
            @test labor_supply(l, we) ≈ (we / psi)^phi
            # the separable form multiplies the effective wage by u'(c)
            @test labor_supply(l, we, 2.0) ≈ (2we / psi)^phi
        end
        @test labor_supply(LaborSupply(; psi=1.0, frisch=1.0, n_max=0.75), 10.0) ≈ 0.75
        @test labor_supply(LaborSupply(), -1.0) == 0.0        # non-positive wage ⟹ no work

        # Endogenous labor is one-asset only.
        base = load_ha_example(:krusell_smith)
        @test_throws ArgumentError IndividualProblem{Float64}(
            _hh(base).individual.utility, _hh(base).individual.utility_prime,
            _hh(base).individual.utility_prime_inv, _hh(base).individual.beta,
            _hh(base).individual.budget_fn, [0.0, 0.0], nothing, 2; labor=LaborSupply())
    end

    @testset "exogenous-labor paths are untouched" begin
        base = load_ha_example(:krusell_smith)
        @test _hh(base).individual.labor === nothing
        # `labor_policy` returns ones, so ∫e·n dμ reduces to ∫e dμ.
        ss = compute_steady_state(base)
        n = labor_policy(_hh(base).individual, _hh(base).grid, _hh(base).income, ss.prices,
                         ss.policies[:consumption])
        @test all(==(1.0), n)
        @test !haskey(ss.policies, :labor)
        @test !haskey(ss.aggregates, :L)
        # The three-argument `_ssj_outcome_vector` form still dispatches as before.
        cpol = Float64[1 4; 2 5; 3 6]; apol = Float64[11 14; 12 15; 13 16]
        @test MacroEconometricModels._ssj_outcome_vector(:C, cpol, apol) == vec(cpol)
        @test MacroEconometricModels._ssj_outcome_vector(:K, cpol, apol) == vec(apol)
        # Labor outputs require an hours policy and say so.
        @test_throws ArgumentError MacroEconometricModels._ssj_outcome_vector(:N, cpol, apol)
        @test_throws ArgumentError MacroEconometricModels._ssj_outcome_vector(
            :L, cpol, apol, cpol)      # hours given, income missing
    end

    @testset "intratemporal FOC holds at every grid point" begin
        # ORACLE (analytic, exact): the household's static first-order condition
        # for hours. GHH: ψ n^{1/φ} = w·e — no wealth effect, so hours depend on
        # the income state alone. Separable: ψ n^{1/φ} = w·e·u'(c), which couples
        # hours to consumption. Both must hold at EVERY (a, e), including the
        # constrained cells where `_egm_solve` runs a joint root-find.
        base = load_ha_example(:krusell_smith)
        prices = Dict(:r => 0.0077, :w => 2.467)
        for kind in (:ghh, :separable)
            ls = LaborSupply(; kind=kind, psi=1.5, frisch=0.5)
            ip = _ha_ip(base, ls)
            c, a, conv = MacroEconometricModels._egm_solve(ip, _hh(base).grid, _hh(base).income,
                                                            prices; max_iter=3000, tol=1e-12)
            @test conv
            n = labor_policy(ip, _hh(base).grid, _hh(base).income, prices, c)
            ag = _hh(base).grid.grids[1]
            foc_err = 0.0; budget_err = 0.0
            for j in eachindex(_hh(base).income.states), i in eachindex(ag)
                we = prices[:w] * _hh(base).income.states[j]
                rhs = kind === :ghh ? we : we * ip.utility_prime(c[i, j])
                foc_err = max(foc_err, abs(ls.psi * n[i, j]^(1 / ls.frisch) - rhs))
                # budget identity: c + a' = (1+r)a + w·e·n
                budget_err = max(budget_err, abs((c[i, j] + a[i, j]) -
                                    ((1 + prices[:r]) * ag[i] + we * n[i, j])))
            end
            @test foc_err < 1e-10
            @test budget_err < 1e-9
            @test all(n .> 0)
            # GHH hours are a function of the income state alone (no wealth effect);
            # separable hours must actually vary with assets, or the wealth effect
            # this preference class exists to deliver would be missing.
            spread = maximum(j -> maximum(n[:, j]) - minimum(n[:, j]),
                             eachindex(_hh(base).income.states))
            kind === :ghh ? (@test spread < 1e-12) : (@test spread > 1e-3)
        end
    end

    @testset "steady state clears with endogenous labor" begin
        # ORACLE: with Cobb-Douglas production the firm FOC pins K/L given r —
        # k = (α Z /(r+δ))^{1/(1-α)} — independent of the household side. So the
        # REALIZED K/L from the distribution must reproduce it exactly, and it is
        # aggregate LABOR (∫e·n dμ), not the params[:L] placeholder, that has to
        # enter. Getting this wrong leaves a K/L that misses by the labor gap.
        for (kind, psi) in ((:ghh, 3.0), (:separable, 1.0))
            spec = MacroEconometricModels._endogenous_labor_example(; kind=kind, psi=psi)
            ss = compute_steady_state(spec)
            al = _hh(spec).het_params[:alpha]; de = _hh(spec).het_params[:delta]
            k_foc = (al / (ss.prices[:r] + de))^(1 / (1 - al))
            # rtol is set by the bisection's own clearing tolerance, not by the
            # identity: K_d = k·L holds exactly, but the solver stops once
            # |K_s − K_d| ≤ rtol·K (≈4.5e-7 here), so K_s/L inherits that slack.
            # 1e-6 still catches a labor gap of any economic size.
            @test ss.aggregates[:K] / ss.aggregates[:L] ≈ k_foc rtol=1e-6
            @test abs(ss.excess_demand) < 1e-6 * max(1.0, ss.aggregates[:K])
            @test ss.converged
            @test ha_grid_diagnostics(ss).adequate
            # Both labor aggregates are reported and are distinct concepts.
            @test haskey(ss.policies, :labor)
            @test ss.aggregates[:L] ≈ dot(vec(ss.policies[:labor] .*
                    reshape(_hh(spec).income.states, 1, :)), vec(ss.distribution)) rtol=1e-12
            @test ss.aggregates[:N] ≈ dot(vec(ss.policies[:labor]),
                                          vec(ss.distribution)) rtol=1e-12
            @test ss.aggregates[:L] != ss.aggregates[:N]
            # Y must be built from realized labor, not the params[:L] = 1 default.
            @test ss.aggregates[:Y] ≈ ss.aggregates[:K]^al *
                                      ss.aggregates[:L]^(1 - al) rtol=1e-6
            # Aiyagari existence still holds at the equilibrium.
            @test _hh(spec).individual.beta * (1 + ss.prices[:r]) < 1
        end
    end

    @testset "wage shock moves hours the right way (SSJ)" begin
        # ORACLE (analytic): under GHH, n = (w e/ψ)^φ is PURELY STATIC, so
        #   (i) dN/dw = φ·N/w exactly, and
        #   (ii) the sequence-space Jacobian of hours w.r.t. the wage is DIAGONAL —
        #        there is no anticipation, because hours never depend on the
        #        continuation value.
        spec = load_ha_example(:endogenous_labor)
        ss = compute_steady_state(spec)
        hh = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A, :C, :N, :L])
        @test hh.ss_outputs[:A] ≈ ss.aggregates[:K] rtol=1e-10
        @test hh.ss_outputs[:N] ≈ ss.aggregates[:N] rtol=1e-10
        @test hh.ss_outputs[:L] ≈ ss.aggregates[:L] rtol=1e-10

        Th = 10
        J = block_jacobian(hh, Th)
        ls = _hh(spec).individual.labor
        dN_dw = ls.frisch * ss.aggregates[:N] / ss.prices[:w]
        @test J[(:N, :w)][1, 1] ≈ dN_dw rtol=1e-4          # correct sign AND magnitude
        @test J[(:N, :w)][1, 1] > 0                        # hours rise with the wage
        @test maximum(abs, [J[(:N, :w)][t, s] for t in 1:Th for s in 1:Th if t != s]) < 1e-9
        # A labor output must be rejected on an exogenous-labor block.
        @test_throws ArgumentError HetBlock(load_ha_example(:krusell_smith),
            compute_steady_state(load_ha_example(:krusell_smith)); outputs=[:bogus_output])
    end

    @testset "built-in :endogenous_labor example" begin
        spec = load_ha_example(:endogenous_labor)
        @test spec isa MacroEconometricModels._CompiledSpec
        @test _hh(spec).individual.labor isa LaborSupply{Float64}
        @test _hh(spec).individual.labor.kind === :ghh
        @test _hh(spec).grid.bounds[1] == (0.0, 2000.0)
        @test _hh(spec).n_assets == 1
        @test_throws ArgumentError load_ha_example(:not_a_model)
        # ψ = 3 is calibrated so efficiency units land on the L = 1 normalization
        # the exogenous-labor examples impose, making the two comparable.
        ss = compute_steady_state(spec)
        @test ss.aggregates[:L] ≈ 1.0 atol=0.05
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 19: Plotting
# ─────────────────────────────────────────────────────────────────────────────

@testset "Plotting" begin
    grid = HAGrid(assets=(0.0, 200.0, 80), income_states=3)
    inc = rouwenhorst(0.966, 0.5, 3)
    ip = IndividualProblem{Float64}(
        c -> log(c), c -> 1.0/c, m -> 1.0/m, 0.99,
        (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
        [0.0], nothing, 1
    )
    function price_fn_plot(K, params)
        r = 0.36 * K^(0.36-1) - 0.025; w = 0.64 * K^0.36
        Dict(:r => r, :w => w)
    end
    params = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
    ss = MacroEconometricModels._ha_steady_state(ip, grid, inc, price_fn_plot, params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)

    # Distribution plot (default view)
    p = plot_result(ss)
    @test p isa PlotOutput
    @test !isempty(p.html)
    @test contains(p.html, "Wealth Distribution")

    # Explicit :distribution view
    p1b = plot_result(ss; view=:distribution)
    @test p1b isa PlotOutput

    # Lorenz curve
    p2 = plot_result(ss; view=:lorenz)
    @test p2 isa PlotOutput
    @test contains(p2.html, "Lorenz")

    # Policy function plot
    p3 = plot_result(ss; view=:policy)
    @test p3 isa PlotOutput
    @test contains(p3.html, "Policy")

    # Invalid view
    @test_throws ArgumentError plot_result(ss; view=:invalid)

    # Custom title
    p4 = plot_result(ss; title="Custom Title")
    @test contains(p4.html, "Custom Title")
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 20: v2 @agent & Presets heterogeneous-agent economies
# ─────────────────────────────────────────────────────────────────────────────

@testset "v2 @agent & Presets heterogeneous economies" begin
    @testset "Krusell-Smith preset & DiscreteHAAgentBlock" begin
        econ = Presets.krusell_smith(; n_a=100, a_max=200.0, n_e=5, rho_e=0.966, sd_log_e=0.5,
                                     sigma=1.0, beta=0.99, alpha=0.36, delta=0.025)
        @test econ isa Economy
        blk = only(b for b in econ.blocks if b isa DiscreteHAAgentBlock)
        @test blk.grid.n_dims == 1
        @test blk.grid.n_points == [100]
        @test blk.grid.bounds[1] == (0.0, 200.0)
        @test blk.grid.n_income == 5
        @test blk.individual.beta ≈ 0.99
        @test blk.individual.borrowing_constraint[1] ≈ 0.0
        @test blk.individual.n_asset_dims == 1
        @test length(blk.income.states) == 5
        @test size(blk.income.transition) == (5, 5)
    end

    @testset "Tauchen income process in @agent" begin
        hh = @agent TauchenHH begin
            @time discrete infinite
            @inputs r, w
            @outputs A, C
            @parameters begin
                beta = 0.99
            end
            @states begin
                @state a ∈ [0.0, 150.0] grid=DoubleExpGrid(80)
            end
            @shocks begin
                e ~ Tauchen(0.9, 0.3, 7)
            end
            @controls c
            @objective discount=beta flow=log(c)
            @transition begin
                a' = (1.0 + r) * a + w * e - c
            end
            @constraints begin
                a' >= 0.0
            end
            @aggregate begin
                A = mean(a)
                C = mean(c)
            end
        end
        @test hh isa AgentBlock
        @test hh.ir.states[1].n_points == 80
        @test hh.ir.states[1].bounds == (0.0, 150.0)
        @test any(p -> p[2] isa MacroEconometricModels.TauchenProcess && p[2].n == 7,
                  hh.ir.processes)
    end

    @testset "Standard RA @model unaffected" begin
        econ_std = @model HaTestStdRA linear=true begin
            @parameters rho = 0.9 sigma = 0.01
            @variables Y, A
            @shocks eps_A
            @equations begin
                Y[t] = A[t]
                A[t] = rho * A[t - 1] + sigma * eps_A[t]
            end
        end
        @test econ_std isa Economy
        @test !any(b -> b isa AbstractAgentBlock, econ_std.blocks)
    end

    @testset "CRRA curvature and Huggett preset (#239/T140)" begin
        econ_ks = Presets.krusell_smith(; n_a=60, a_max=200.0, sigma=1.5, beta=0.99)
        blk_ks = only(b for b in econ_ks.blocks if b isa DiscreteHAAgentBlock)
        @test blk_ks.individual.utility_prime(2.0) ≈ 2.0^(-1.5)
        @test blk_ks.individual.utility(2.0) ≈ 2.0^(1 - 1.5) / (1 - 1.5)
        @test blk_ks.model === :aiyagari

        econ_h = Presets.huggett(; credit_limit=-2.0, a_max=4.0, n_a=80,
                                 sigma=1.5, beta=0.99322)
        blk_h = only(b for b in econ_h.blocks if b isa DiscreteHAAgentBlock)
        @test blk_h.model === :huggett
        @test blk_h.grid.bounds[1] == (-2.0, 4.0)
        @test blk_h.individual.borrowing_constraint[1] ≈ -2.0
        @test blk_h.individual.beta ≈ 0.99322
        @test blk_h.individual.utility_prime(2.0) ≈ 2.0^(-1.5)

        ss = steady_state(econ_h; max_iter=80, tol=1e-3)
        sol = solve(econ_h; ss=ss, T_horizon=24, n_reduced=8)
        @test sol isa SSJEconomySolution
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 21: solve dispatch
# ─────────────────────────────────────────────────────────────────────────────

@testset "solve dispatch" begin
    spec = load_ha_example(:krusell_smith)
    @test hasmethod(solve, Tuple{Economy})
    @test any(a -> a isa HouseholdSystem, values(spec.agents))

    # Verify unknown method raises error
    ss = MacroEconometricModels._ha_steady_state(
        _hh(spec).individual, _hh(spec).grid, _hh(spec).income,
        MacroEconometricModels._default_cobb_douglas_price_fn, _hh(spec).het_params;
        K_init=10.0, r_bounds=(-0.02, 0.04), max_iter=30, tol=1e-2
    )
    @test_throws ArgumentError solve(spec; method=:nonexistent, ss=ss)

    # KS / one-asset production GE goes through combine_blocks (#636)
    sol = solve(spec; method=:ssj, ss=ss, T_horizon=16, n_reduced=6)
    @test sol.method === :ssj
    @test haskey(sol.jacobians, :H_U)
    @test haskey(sol.jacobians, :H_Z)
    @test size(sol.jacobians[:H_U], 1) == 16
end

@testset "HA multi-chain MH and blocked SMC (#948, #951)" begin
    spec_h = MacroEconometricModels._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=40)
    ss_h = compute_steady_state(spec_h; max_iter=80, tol=1e-3)
    sol_h = solve(spec_h; method=:ssj, ss=ss_h, T_horizon=16, n_reduced=6)
    sim_h = simulate(sol_h, 15; rng=Random.Xoshiro(94830)) .+ sol_h.steady_state.prices[:r]
    priors_h = Dict(:rho_z => Uniform(0.75, 0.95), :sigma_z => Uniform(0.005, 0.02))
    th0_h = Dict(:rho_z => 0.9, :sigma_z => 0.01)
    ha_kw = (T_horizon=16, n_reduced=6)

    # Validation guards
    @test_throws ArgumentError estimate_dsge_bayes(spec_h, sim_h, th0_h;
        priors=priors_h, observables=[:r], method=:smc, n_chains=2, n_draws=6, ha_kwargs=ha_kw)
    @test_throws ArgumentError estimate_dsge_bayes(spec_h, sim_h, th0_h;
        priors=priors_h, observables=[:r], method=:rwmh, n_blocks=2, n_draws=4, burnin=1, ha_kwargs=ha_kw)

    # Multi-chain HA RWMH
    res_ha_mc = MacroEconometricModels._suppress_warnings() do
        estimate_dsge_bayes(spec_h, sim_h, th0_h;
            priors=priors_h, observables=[:r], measurement_error=[0.01],
            method=:rwmh, n_draws=6, burnin=2, n_chains=2, ha_kwargs=ha_kw,
            rng=Random.Xoshiro(94831))
    end
    @test res_ha_mc.n_chains == 2
    @test size(res_ha_mc.theta_draws) == (8, 2)

    # Blocked HA SMC
    res_ha_smc = MacroEconometricModels._suppress_warnings() do
        estimate_dsge_bayes(spec_h, sim_h, th0_h;
            priors=priors_h, observables=[:r], measurement_error=[0.01],
            method=:smc, n_draws=6, n_mh_steps=1, n_blocks=2, ha_kwargs=ha_kw,
            rng=Random.Xoshiro(94832))
    end
    @test isfinite(res_ha_smc.log_marginal_likelihood)
    @test size(res_ha_smc.theta_draws) == (6, 2)
end

end # @testset "HA Endogenous Labor, Presets & Multi-Chain Bayes"
