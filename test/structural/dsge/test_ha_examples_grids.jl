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

# Shared coarse Huggett VFI SS — reused by Den Haan guard and adapt_ha_grid tests.
const _VFI_HUG_SPEC = MacroEconometricModels._huggett_example(; n_a=40)
const _VFI_HUG_SS = compute_steady_state(_VFI_HUG_SPEC; hh_solver=:vfi, max_iter=50,
                                         tol=5e-3, grid_check=:none)

@testset "HA Examples, Grids & Den Haan" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 18: Built-in examples
# ─────────────────────────────────────────────────────────────────────────────

@testset "Built-in examples" begin
    @testset "Krusell-Smith" begin
        spec = load_ha_example(:krusell_smith)
        @test spec isa MacroEconometricModels._CompiledSpec
        @test _hh(spec).grid.n_dims == 1
        @test _hh(spec).grid.n_income == 7
        @test _hh(spec).individual.beta ≈ 0.99
        @test length(_hh(spec).income.states) == 7
        @test _hh(spec).individual.borrowing_constraint[1] ≈ 0.0
        @test _hh(spec).grid.n_points == [200]
        @test _hh(spec).grid.bounds[1] == (0.0, 1000.0)
        @test _hh(spec).het_params[:alpha] ≈ 0.36
        @test _hh(spec).het_params[:delta] ≈ 0.025
        @test _hh(spec).n_assets == 1
        @test _hh(spec).n_income == 7
        # Aggregate spec is a valid DSGESpec
        @test :Y in spec.endog
        @test :K in spec.endog
    end

    @testset "One-asset HANK" begin
        spec = load_ha_example(:one_asset_hank)
        @test spec isa MacroEconometricModels._CompiledSpec
        @test _hh(spec).grid.n_dims == 1
        @test _hh(spec).individual.borrowing_constraint[1] ≈ -2.0
        @test _hh(spec).individual.beta ≈ 0.986
        @test _hh(spec).grid.bounds[1][1] ≈ -2.0
        @test _hh(spec).grid.bounds[1][2] ≈ 1000.0
        @test _hh(spec).grid.n_points == [200]
        @test _hh(spec).grid.n_income == 7
        @test _hh(spec).het_params[:sigma_c] ≈ 1.0
        @test _hh(spec).n_assets == 1
    end

    @testset "Two-asset HANK" begin
        spec = load_ha_example(:two_asset_hank)
        @test spec isa MacroEconometricModels._CompiledSpec
        @test _hh(spec).grid.n_dims == 2
        @test _hh(spec).individual.adjustment_cost !== nothing
        @test _hh(spec).individual.n_asset_dims == 2
        @test _hh(spec).individual.borrowing_constraint[1] ≈ -2.0
        @test _hh(spec).individual.borrowing_constraint[2] ≈ 0.0
        @test _hh(spec).grid.labels == [:liquid, :illiquid]
        @test _hh(spec).grid.n_points == [50, 50]
        @test _hh(spec).grid.bounds[1] == (-2.0, 50.0)
        @test _hh(spec).grid.bounds[2] == (0.0, 100.0)
        @test _hh(spec).n_assets == 2
        @test _hh(spec).n_income == 7
        # Adjustment cost should return a positive value for nonzero deposit
        chi = _hh(spec).individual.adjustment_cost(1.0, 10.0)
        @test chi > 0.0
        @test isfinite(chi)
        @test chi ≈ 0.05  # T159: quadratic cost χ(1, 10) = 0.05 closed form (observed to fp)
    end

    @testset "Invalid example" begin
        @test_throws ArgumentError load_ha_example(:nonexistent)
    end

    @testset "Income normalization (#231/T132)" begin
        # All four examples must ship a strictly positive income multiplier e
        # (the raw log grid gives half the states negative labor income).
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank, :huggett)
            spec = load_ha_example(name)
            @test all(_hh(spec).income.states .> 0)
        end

        # The three Rouwenhorst examples must have unit-mean income E[e] = 1.
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank)
            spec = load_ha_example(name)
            @test dot(_hh(spec).income.stationary_dist, _hh(spec).income.states) ≈ 1.0 atol=1e-10
        end

        # Huggett keeps its bespoke {1.0, 0.1} endowment (mean ≈ 0.8826), NOT normalized.
        spec_h = load_ha_example(:huggett)
        @test dot(_hh(spec_h).income.stationary_dist, _hh(spec_h).income.states) ≈ 0.8826 atol=1e-3

        # rouwenhorst/tauchen direct calls must still return the symmetric log grid.
        inc = rouwenhorst(0.966, 0.5, 7)
        @test inc.states[1] ≈ -inc.states[end] atol=1e-12
    end

    @testset "Income dispersion units" begin
        # ORACLE (analytic): Rouwenhorst's stationary law is Binomial(n-1, 1/2) on an
        # equispaced grid of half-width ψ = √(n-1)·σ_y, so the state sd is EXACTLY σ_y
        # and the first autocorrelation is EXACTLY ρ. The exp/E[exp] normalization is a
        # pure location shift in logs, so sd(log e) survives it unchanged.
        #
        # This is the detector for the units bug the examples shipped with: `sigma` is
        # the AR(1) INNOVATION sd, but the literal 0.5 in the calibration is the
        # UNCONDITIONAL sd (the Python sequence-jacobian convention). Read the wrong
        # way it gives sd(log e) = 0.5/√(1-0.966²) = 1.9339 — 3.87× too dispersed in
        # logs, 15× in variance — which pinned 5.6% of KS mass on the grid ceiling.
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank)
            spec = load_ha_example(name)
            p = _hh(spec).income.stationary_dist
            z = log.(_hh(spec).income.states)
            mu = dot(p, z)
            var_z = dot(p, (z .- mu) .^ 2)
            @test sqrt(var_z) ≈ 0.5 atol=1e-8
            # first autocorrelation of the discretized chain == ρ exactly
            @test (dot(p .* z, _hh(spec).income.transition * z) - mu^2) / var_z ≈ 0.966 atol=1e-10
            # top/bottom ratio = exp(2ψ) with ψ = √6 · 0.5
            @test maximum(_hh(spec).income.states) / minimum(_hh(spec).income.states) ≈
                  exp(2 * sqrt(6) * 0.5) rtol=1e-10
        end
    end

    @testset "sigma_is convention (rouwenhorst / tauchen)" begin
        # Default must be bitwise unchanged from the pre-`sigma_is` implementation.
        for f in (rouwenhorst, tauchen)
            a = f(0.966, 0.5, 7)
            b = f(0.966, 0.5, 7; sigma_is=:innovation)
            @test a.states == b.states
            @test a.transition == b.transition
            @test_throws ArgumentError f(0.9, 0.2, 5; sigma_is=:bogus)
        end

        # :innovation ⇒ half-width √(n-1)·σ/√(1-ρ²);  :unconditional ⇒ √(n-1)·σ.
        @test rouwenhorst(0.966, 0.5, 7).states[end] ≈
              sqrt(6) * 0.5 / sqrt(1 - 0.966^2) atol=1e-12
        @test rouwenhorst(0.9, 0.2, 7; sigma_is=:unconditional).states[end] ≈
              sqrt(6) * 0.2 atol=1e-12
        @test tauchen(0.9, 0.2, 7; sigma_is=:unconditional).states[end] ≈
              3 * 0.2 atol=1e-12

        # The two conventions must agree after the σ_y ↔ σ_ε change of variables.
        # For `tauchen` this also pins the transition matrix, whose CDF is scaled by
        # the INNOVATION sd — passing sd(y) there would silently mis-scale it.
        for (rho, sig) in ((0.9, 0.2), (0.966, 0.13), (0.5, 0.4))
            inn = tauchen(rho, sig, 7)
            unc = tauchen(rho, sig / sqrt(1 - rho^2), 7; sigma_is=:unconditional)
            @test maximum(abs, unc.states .- inn.states) < 1e-12
            @test maximum(abs, unc.transition .- inn.transition) < 1e-12
        end
    end

    @testset ":geometric asset grid" begin
        # ORACLE (analytic): a pivot-geometric grid is equidistant in log(a + piv),
        # so every consecutive ratio equals q = ((a_max+piv)/(a_min+piv))^(1/(n-1)).
        for (lo, hi, n) in ((0.0, 1000.0, 200), (-2.0, 1000.0, 200), (0.0, 200.0, 50))
            g = MacroEconometricModels._make_asset_grid(lo, hi, n, :geometric)
            piv = abs(lo) + 0.25
            q = ((hi + piv) / (lo + piv))^(1 / (n - 1))
            @test all(i -> isapprox((g[i+1] + piv) / (g[i] + piv), q; rtol=1e-12), 1:n-1)
            @test g[1] == lo && g[end] == hi
            @test all(diff(g) .> 0)
        end
        @test_throws ArgumentError MacroEconometricModels._make_asset_grid(
            0.0, 10.0, 5, :nonexistent)

        # The property the shape buys, and the reason the examples use it: raising
        # a_max 5× costs `:double_exp` exactly 5× the bottom spacing (it is a fixed
        # curve rescaled by (a_max - a_min)), but costs `:geometric` only ~1.25×.
        de200 = MacroEconometricModels._make_asset_grid(0.0, 200.0, 200, :double_exp)
        de1000 = MacroEconometricModels._make_asset_grid(0.0, 1000.0, 200, :double_exp)
        gm200 = MacroEconometricModels._make_asset_grid(0.0, 200.0, 200, :geometric)
        gm1000 = MacroEconometricModels._make_asset_grid(0.0, 1000.0, 200, :geometric)
        @test (de1000[2] - de1000[1]) ≈ 5 * (de200[2] - de200[1]) rtol=1e-12
        @test (gm1000[2] - gm1000[1]) < 1.5 * (gm200[2] - gm200[1])
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 18b: Asset-grid adequacy / asset-market clearing
# ─────────────────────────────────────────────────────────────────────────────

@testset "Grid adequacy" begin
    @testset "shipped examples clear the asset market" begin
        # An HA steady state can be EXACTLY stationary and still fail to clear:
        # `_build_transition_matrix` clamps the savings policy at a_max, which
        # conserves mass but destroys assets, and `excess_demand` cannot see it
        # because it is measured on the already-clamped aggregate ∫a dμ.
        #
        # ORACLE: for a stationary Young histogram whose policy never leaves the
        # grid, ∫a'dμ == ∫a dμ is FORCED — stationarity says next period's
        # holdings integrate to ∫a dμ, and with no clamping those holdings ARE a'.
        names = (:krusell_smith, :one_asset_hank, :huggett)
        for name in names
            ss = compute_steady_state(load_ha_example(name))
            d = ha_grid_diagnostics(ss)
            scale = max(1.0, abs(ss.aggregates[:K]))
            @test d.adequate
            @test d.ceiling_mass < 1e-10
            @test d.n_cells_below == 0
            @test abs(d.clearing_residual) < 1e-8 * scale
            @test abs(ss.aggregates[:A_policy] - ss.aggregates[:K]) < 1e-8 * scale
            @test abs(ss.excess_demand) < 1e-6 * scale
            # NB not `maximum(a_pol) < a_grid[end]`: at a_max = 1000 exactly one
            # cell still overshoots, but it carries zero mass. The measure-zero
            # form is what the theorem requires; the strict-max form is spurious.
        end
    end

    @testset "steady state is invariant to the bisection bracket" begin
        # ORACLE: the market-clearing rate is a property of the model, not of the
        # interval it is searched over. Any bracket containing the root must give
        # the same answer.
        #
        # It did not. A trial rate with β(1+r) ≥ 1 has no stationary distribution:
        # wealth diverges and every household saves to a_max, so the computed K_s
        # is a pure grid artifact — and that divergent policy was then reused as
        # the EGM warm start (#238), corrupting the excess-demand values at the
        # NEXT, admissible rates and collapsing the bracket on a spurious sign
        # change. On one-asset HANK, r_bounds=(-0.02, 0.04) returned r = 0.010469
        # with excess = -13.2 (converged=false) while (-0.01, 0.04) returned the
        # true r = 0.011523. Raising a_max amplified it: the artifact K_s is a_max.
        spec = load_ha_example(:one_asset_hank)
        beta = _hh(spec).individual.beta
        sss = [compute_steady_state(spec; r_bounds=rb)
               for rb in ((-0.01, 0.04), (-0.02, 0.04), (-0.005, 0.05))]
        rs = [ss.prices[:r] for ss in sss]
        Ks = [ss.aggregates[:K] for ss in sss]
        @test maximum(rs) - minimum(rs) < 1e-6
        @test (maximum(Ks) - minimum(Ks)) / minimum(Ks) < 1e-4
        for ss in sss
            @test ss.converged
            @test abs(ss.excess_demand) < 1e-6 * max(1.0, ss.aggregates[:K])
            # ...and the equilibrium must satisfy Aiyagari's existence condition,
            # which is what rules out the divergent branch in the first place.
            @test beta * (1 + ss.prices[:r]) < 1
        end
    end

    @testset "truncation identity (exact)" begin
        # ORACLE: ∫a'dμ − ∫a dμ == ∫max(a'−a_max,0)dμ − ∫max(a_min−a',0)dμ for ANY
        # stationary histogram. Tested on synthetic policies, so no solver is
        # involved and the identity is checked in isolation.
        base = load_ha_example(:krusell_smith)
        ev = _hh(base).income.states
        for (amax, n, gt) in ((5.0, 60, :geometric), (20.0, 80, :geometric),
                              (200.0, 200, :double_exp), (50.0, 100, :linear))
            g = HAGrid(; assets=(0.0, amax, n), income_states=7, grid_type=gt)
            ag = g.grids[1]
            # affine policy with fixed point a*_j = 1.5·a_max·e_j ⇒ states truncate
            # differentially (e spans ≈0.3–3.0)
            apol = [max(0.0, 0.15 * amax * ev[j] + 0.9 * ag[i]) for i in 1:n, j in 1:7]
            L = MacroEconometricModels._build_transition_matrix(apol, g, _hh(base).income)
            dist, _ = MacroEconometricModels._stationary_dist_young(L; max_iter=100_000,
                                                                    tol=1e-14)
            d = MacroEconometricModels._ha_grid_diagnostics(apol, dist, g)
            @test maximum(abs.(L * dist .- dist)) < 1e-12        # stationary
            @test d.clearing_residual ≈ d.truncation_flux_up - d.truncation_flux_down atol =
                  1e-9 * max(1.0, abs(d.assets_held))
            @test d.n_cells_above > 0
            @test !d.adequate
        end
    end

    @testset "detects the historical Krusell-Smith defect" begin
        # Rebuild EXACTLY the pre-fix KS spec: sigma = 0.5 read as the INNOVATION
        # sd, on the old [0, 200] :double_exp grid. The diagnostics must catch what
        # `excess_demand` could not.
        base = load_ha_example(:krusell_smith)
        raw = rouwenhorst(0.966, 0.5, 7)                       # old (buggy) convention
        e = exp.(raw.states); e ./= dot(raw.stationary_dist, e)
        old_inc = IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
        old = MacroEconometricModels._replace_household(base; income=old_inc,
            grid=HAGrid(; assets=(0.0, 200.0, 200), income_states=7))
        ss_old = compute_steady_state(old; grid_check=:none)
        d = ha_grid_diagnostics(ss_old)
        @test !d.adequate
        @test d.ceiling_mass > 0.05              # measured 5.574343%
        @test d.relative_residual > 0.015        # measured 1.6843%
        @test abs(ss_old.excess_demand) < 1e-6   # ...and excess_demand is blind to it
        @test d.clearing_residual ≈ d.truncation_flux_up - d.truncation_flux_down atol=1e-9

        logs, _ = Test.collect_test_logs() do
            compute_steady_state(old; grid_check=:warn)
        end
        @test any(l -> occursin("truncates the stationary distribution",
                                string(l.message)), logs)
        @test_throws ArgumentError compute_steady_state(old; grid_check=:error)
    end

    @testset "emitter (synthetic fixture)" begin
        # Hand-computed: a = [0,1,2,3], n_e = 2, a' = [0,1,2,5] in both income
        # states, uniform mass 1/8 ⇒ ∫a dμ = 1.5, ∫a'dμ = 2.0, flux_up = 0.5,
        # ceiling mass = 0.25, 2 cells above. Synthetic on purpose, so this test
        # never needs rewriting when a calibration moves.
        g = HAGrid(; assets=(0.0, 3.0, 4), income_states=2, grid_type=:linear)
        apol = [0.0 0.0; 1.0 1.0; 2.0 2.0; 5.0 5.0]
        d = MacroEconometricModels._ha_grid_diagnostics(apol, fill(1 / 8, 8), g)
        @test d.assets_held ≈ 1.5
        @test d.assets_desired ≈ 2.0
        @test d.truncation_flux_up ≈ 0.5
        @test d.truncation_flux_down ≈ 0.0
        @test d.ceiling_mass ≈ 0.25
        @test d.n_cells_above == 2
        @test d.n_cells_below == 0
        @test !d.adequate

        @test MacroEconometricModels._check_grid_adequacy(d, :none) === d
        @test_throws ArgumentError MacroEconometricModels._check_grid_adequacy(d, :error)
        @test_throws ArgumentError MacroEconometricModels._check_grid_adequacy(d, :bogus)
        logs, _ = Test.collect_test_logs() do
            MacroEconometricModels._check_grid_adequacy(d, :warn)
        end
        @test length(logs) == 1
        msg = string(logs[1].message)
        @test occursin("a_max", msg)                   # message must be actionable
        @test occursin("grid_type=:geometric", msg)
        @test occursin("grid_check=:none", msg)

        # Mirror case: a policy below the grid floor CREATES assets.
        g2 = HAGrid(; assets=(-2.0, 3.0, 4), income_states=2, grid_type=:linear)
        apol2 = [-5.0 -5.0; 0.0 0.0; 1.0 1.0; 2.0 2.0]
        d2 = MacroEconometricModels._ha_grid_diagnostics(apol2, fill(1 / 8, 8), g2)
        @test d2.n_cells_below == 2
        @test d2.truncation_flux_down ≈ 0.75
        @test !d2.adequate

        # Two-asset grids are refused outright.
        g3 = HAGrid(; liquid=(0.0, 5.0, 4), illiquid=(0.0, 5.0, 4), income_states=2)
        @test_throws ArgumentError MacroEconometricModels._ha_grid_diagnostics(
            apol, fill(1 / 8, 8), g3)
    end

    @testset "spec validation: borrowing constraint vs grid floor" begin
        base = load_ha_example(:krusell_smith)
        ip = _hh(base).individual
        mk(bc) = IndividualProblem{Float64}(ip.utility, ip.utility_prime,
            ip.utility_prime_inv, ip.beta, ip.budget_fn, [bc], nothing, 1)
        g = HAGrid(; assets=(0.0, 200.0, 50), income_states=7)
        # Below the floor: the Young clamp would create assets out of nothing.
        @test_throws ArgumentError HouseholdSystem{Float64}(mk(-1.0),
            _hh(base).income, g, _hh(base).aggregation, _hh(base).het_params)
        # Above the floor: merely wasteful, so warn.
        logs, _ = Test.collect_test_logs() do
            HouseholdSystem{Float64}(mk(5.0), _hh(base).income, g,
                                     _hh(base).aggregation, _hh(base).het_params)
        end
        @test any(l -> occursin("unreachable", string(l.message)), logs)
        # All shipped examples satisfy the check.
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank, :huggett)
            @test load_ha_example(name) isa MacroEconometricModels._CompiledSpec
        end
    end

end

@testset "Den Haan (2010) accuracy beyond Huggett (#359/T260)" begin
    M = MacroEconometricModels

    @testset "price conventions are provably distinct" begin
        par = Dict(:alpha => 0.36, :delta => 0.025, :Z => 1.0, :L => 1.0)
        p0 = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, 0.0, par, :effective_capital)
        # z = 0 must agree across conventions
        @test p0 == M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, 0.0, par, :tfp)
        z = 0.02
        pe = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, z, par, :effective_capital)
        pt = M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, z, par, :tfp)
        # Effective capital: dlog(r+delta)/dz = alpha-1, dlog w/dz = alpha.
        @test log((pe[:r] + 0.025) / (p0[:r] + 0.025)) / z ≈ 0.36 - 1 rtol = 1e-10
        @test log(pe[:w] / p0[:w]) / z ≈ 0.36 rtol = 1e-10
        # TFP: both elasticities are exactly 1.
        @test log((pt[:r] + 0.025) / (p0[:r] + 0.025)) / z ≈ 1.0 rtol = 1e-10
        @test log(pt[:w] / p0[:w]) / z ≈ 1.0 rtol = 1e-10
        # ⇒ NOT related by rescaling z: r rises under TFP and falls under effective capital
        @test pt[:r] > p0[:r]
        @test pe[:r] < p0[:r]
        # the default must be the Krusell-Smith convention (unchanged behaviour)
        @test M._ks_prices(M._default_cobb_douglas_price_fn, 40.0, z, par, :effective_capital) ==
              M._default_cobb_douglas_price_fn(40.0 * exp(z), par)
    end

    @testset "DenHaanAccuracy carries its source" begin
        dh = M.DenHaanAccuracy{Float64}(:K, 0.5, 0.2, 0.01, 0.011,
                                        [1.0, 2.0], [1.0, 2.1], 100, 10)
        @test dh.source === :plm                      # 9-positional contract preserved
        dh2 = M.DenHaanAccuracy{Float64}(:K, 0.5, 0.2, 0.01, 0.011,
                                         [1.0, 2.0], [1.0, 2.1], 100, 10; source=:linear)
        @test dh2.source === :linear
    end

    @testset "Huggett is refused with an informative message" begin
        # Build the solution struct directly: the guard fires on `_hh(spec).model`, so running
        # the (expensive) Krusell-Smith PLM fixed point just to reach it wastes ~4 minutes.
        ks_h = M.KrusellSmithSolution{Float64}(
            _VFI_HUG_SS, Dict(:K => [0.0, 0.95, 0.0]), Dict(:K => 0.99),
            _VFI_HUG_SPEC, true, 1)
        err = try
            test_den_haan(ks_h); nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        @test occursin("aiyagari", err)
        @test occursin("distribution-augmented", err)
    end
end

@testset "Adaptive distribution grid (#357/T258)" begin
    M = MacroEconometricModels

    # A Gaussian density on [0, 40] with an analytically known second derivative, sampled
    # finely enough that the discretization is not the binding error.
    a_lo, a_hi, μ0, s0 = 0.0, 40.0, 12.0, 2.0
    xf = collect(range(a_lo, a_hi; length=2001))
    pf = @. exp(-0.5 * ((xf - μ0) / s0)^2) / (s0 * sqrt(2π))
    d2f = @. pf * (((xf - μ0)^2 - s0^2) / s0^4)

    @testset "curvature=0 returns an exactly uniform grid" begin
        x0 = M._make_asset_grid(0.0, 100.0, 60, :double_exp)
        mass = exp.(-((x0 .- 20.0) ./ 3.0) .^ 2); mass ./= sum(mass)
        g0 = adaptive_asset_grid(x0, mass; curvature=0.0)
        @test length(g0) == 60
        @test g0 ≈ collect(range(0.0, 100.0; length=60)) atol = 1e-10
        # ... on any density at all, since the monitor no longer sees it
        g1 = adaptive_asset_grid(xf, pf; curvature=0.0, is_density=true, n=25)
        @test g1 ≈ collect(range(a_lo, a_hi; length=25)) atol = 1e-10
    end

    @testset "equidistribution identity: equal ∫M per cell" begin
        # With curvature=1, no cap and no smoothing the monitor is exactly q/∫q,
        # q = |p''|^{1/2}, so every returned cell must carry the same ∫q.
        q = sqrt.(abs.(d2f))
        h = xf[2] - xf[1]
        C = cumsum(vcat(0.0, (q[1:(end - 1)] .+ q[2:end]) ./ 2 .* h))
        g = adaptive_asset_grid(xf, pf; n=41, curvature=1.0, monitor_cap=Inf,
                                smoothing=0, is_density=true)
        Cg = [(j = searchsortedlast(xf, a); C[j] + (a - xf[j]) * q[j]) for a in g]
        Cg[end] = C[end]
        inc = diff(Cg)
        @test (maximum(inc) - minimum(inc)) / mean(inc) < 1e-2
    end

    @testset "concentration is monotone in `curvature`" begin
        counts = Int[]
        spacings = Float64[]
        for κ in (0.0, 0.5, 0.9, 1.0)
            g = adaptive_asset_grid(xf, pf; n=41, curvature=κ, monitor_cap=Inf,
                                    smoothing=0, is_density=true)
            push!(counts, count(a -> abs(a - μ0) <= 2 * s0, g))
            push!(spacings, minimum(diff(g)))
            @test all(diff(g) .> 0)
            @test g[1] == a_lo && g[end] == a_hi
        end
        @test issorted(counts)                    # more nodes at the peak as κ rises
        @test issorted(spacings; rev=true)        # and finer cells there
        @test counts[end] > 3 * counts[1]         # 27 vs 8
    end

    @testset "beats a uniform grid on piecewise-linear interpolation error" begin
        function pw_lin_err(nodes)
            p_at = [exp(-0.5 * ((a - μ0) / s0)^2) / (s0 * sqrt(2π)) for a in nodes]
            err = 0.0
            for (i, x) in enumerate(xf)
                j = clamp(searchsortedlast(nodes, x), 1, length(nodes) - 1)
                w = (x - nodes[j]) / (nodes[j + 1] - nodes[j])
                err = max(err, abs((1 - w) * p_at[j] + w * p_at[j + 1] - pf[i]))
            end
            return err
        end
        for n in (21, 41, 81)
            e_uni = pw_lin_err(collect(range(a_lo, a_hi; length=n)))
            e_ad = pw_lin_err(adaptive_asset_grid(xf, pf; n=n, curvature=0.9,
                                                  monitor_cap=Inf, smoothing=0, is_density=true))
            @test e_ad < e_uni / 5                # measured 12.5x / 19.1x / 21.0x
        end
    end

    @testset "monitor_cap defuses the borrowing-constraint atom" begin
        # A histogram atom in a cell of width w reports |p''| ~ 1/w², which is a
        # discretization artifact, not curvature. Uncapped it swallows the whole grid.
        x = M._make_asset_grid(0.0, 200.0, 200, :geometric)
        w = M._node_widths(x)
        mass = exp.(-((x .- 30.0) ./ 10.0) .^ 2) .* w
        mass[1] += 0.05 * sum(mass)                       # the atom at the constraint
        mass ./= sum(mass)
        g_cap = adaptive_asset_grid(x, mass; monitor_cap=3.0)
        g_unc = adaptive_asset_grid(x, mass; monitor_cap=Inf)
        @test minimum(diff(g_cap)) > 100 * minimum(diff(g_unc))
        # the capped grid resolves the actual peak; the uncapped one collapses onto the atom
        @test count(a -> 20 <= a <= 40, g_cap) > 4 * count(a -> 20 <= a <= 40, g_unc)  # 65 vs 14
        @test count(<=(1.0), g_unc) > 100      # 153 of 200 nodes inside the bottom 0.5%
        @test count(<=(1.0), g_cap) <= 5       # 1
        @test all(diff(g_cap) .> 0) && all(diff(g_unc) .> 0)
    end

    @testset "structural invariants and input validation" begin
        x = M._make_asset_grid(0.0, 50.0, 40, :geometric)
        mass = fill(1 / 40, 40)
        for n in (3, 17, 40, 97)
            g = adaptive_asset_grid(x, mass; n=n)
            @test length(g) == n
            @test g[1] == 0.0 && g[end] == 50.0
            @test all(diff(g) .> 0)
        end
        @test_throws ArgumentError adaptive_asset_grid(x[1:2], mass[1:2])
        @test_throws ArgumentError adaptive_asset_grid(x, mass[1:39])
        @test_throws ArgumentError adaptive_asset_grid(x, mass; n=2)
        @test_throws ArgumentError adaptive_asset_grid(x, mass; curvature=1.5)
        @test_throws ArgumentError adaptive_asset_grid(x, mass; curvature=-0.1)
        @test_throws ArgumentError adaptive_asset_grid(x, mass; monitor_cap=0.0)
        @test_throws ArgumentError adaptive_asset_grid(x, mass; smoothing=-1)
        @test_throws ArgumentError adaptive_asset_grid(reverse(x), mass)
        # a degenerate (all-zero) density falls back to uniform rather than dividing by zero
        g0 = adaptive_asset_grid(x, zeros(40))
        @test all(isfinite, g0) && all(diff(g0) .> 0)
        @test g0 ≈ collect(range(0.0, 50.0; length=40))  # T159: degenerate density ⇒ uniform fallback (observed to fp)
    end

    @testset "adapt_ha_grid preserves the grid contract" begin
        spec = _VFI_HUG_SPEC
        ss = _VFI_HUG_SS
        g_new = adapt_ha_grid(_hh(spec).grid, ss.distribution)
        @test g_new isa MacroEconometricModels.HAGrid{Float64}
        @test g_new.n_dims == _hh(spec).grid.n_dims
        @test g_new.n_income == _hh(spec).grid.n_income
        @test g_new.n_points == _hh(spec).grid.n_points
        @test g_new.bounds == _hh(spec).grid.bounds
        @test g_new.labels == _hh(spec).grid.labels
        @test g_new.grids[1][1] == _hh(spec).grid.grids[1][1]        # borrowing constraint intact
        @test g_new.grids[1][end] == _hh(spec).grid.grids[1][end]
        @test all(diff(g_new.grids[1]) .> 0)
        @test g_new.grids[1] != _hh(spec).grid.grids[1]              # nodes actually moved

        # curvature=0 reproduces a uniform grid through the wrapper too
        g_uni = adapt_ha_grid(_hh(spec).grid, ss.distribution; curvature=0.0)
        lo, hi = _hh(spec).grid.bounds[1]
        @test g_uni.grids[1] ≈ collect(range(lo, hi; length=_hh(spec).grid.n_points[1])) atol = 1e-10

        # a coarser grid is allowed
        g_small = adapt_ha_grid(_hh(spec).grid, ss.distribution; n_points=[50])
        @test g_small.n_points == [50]
        @test length(g_small.grids[1]) == 50
        @test g_small.total_individual_states == 50 * _hh(spec).grid.n_income

        @test_throws ArgumentError adapt_ha_grid(_hh(spec).grid, ss.distribution; n_points=[50, 50])
        @test_throws ArgumentError adapt_ha_grid(_hh(spec).grid, ss.distribution[1:10])
        @test_throws ArgumentError adapt_ha_grid(_hh(spec).grid, zeros(size(ss.distribution)))

        # spec method returns a solvable specification
        spec2 = adapt_ha_grid(spec, ss)
        @test spec2 isa MacroEconometricModels._CompiledSpec
        @test _hh(spec2).model == _hh(spec).model
        @test _hh(spec2).distribution == _hh(spec).distribution
        @test _hh(spec2).grid.grids[1] == g_new.grids[1]
        ss2 = compute_steady_state(spec2; max_iter=200, tol=5e-4)
        # T159: kept — the adapted-vs-original rate agreement below guards re-solvability.
        @test isfinite(ss2.prices[:r])
        @test isapprox(ss2.prices[:r], ss.prices[:r]; atol=2e-3)
    end

    @testset "two asset dimensions are adapted independently" begin
        grid = MacroEconometricModels.HAGrid(; liquid=(0.0, 20.0, 25), illiquid=(0.0, 60.0, 30),
                                              income_states=3)
        b = grid.grids[1]; a = grid.grids[2]
        dist = [exp(-((bi - 4.0) / 2.0)^2 - ((ai - 25.0) / 6.0)^2) for bi in b, ai in a, _ in 1:3]
        dist ./= sum(dist)
        g2 = adapt_ha_grid(grid, dist)
        @test g2.n_points == [25, 30]
        @test g2.bounds == grid.bounds
        for d in 1:2
            @test all(diff(g2.grids[d]) .> 0)
            @test g2.grids[d][1] == grid.grids[d][1]
            @test g2.grids[d][end] == grid.grids[d][end]
        end
        # nodes cluster on each dimension's own peak
        @test count(x -> abs(x - 4.0) <= 4.0, g2.grids[1]) >
              count(x -> abs(x - 4.0) <= 4.0, collect(range(0.0, 20.0; length=25)))
        @test count(x -> abs(x - 25.0) <= 12.0, g2.grids[2]) >
              count(x -> abs(x - 25.0) <= 12.0, collect(range(0.0, 60.0; length=30)))
    end

    @testset "internal monitor helpers" begin
        # nonuniform second derivative reproduces the uniform formula and is exact on x²
        x = collect(range(0.0, 2.0; length=9))
        @test M._second_derivative_nonuniform(x, x .^ 2)[2:(end - 1)] ≈ fill(2.0, 7) atol = 1e-10
        xn = [0.0, 0.1, 0.3, 0.7, 1.5, 2.0]
        @test M._second_derivative_nonuniform(xn, xn .^ 2)[2:(end - 1)] ≈ fill(2.0, 4) atol = 1e-10
        @test M._second_derivative_nonuniform(x, 3 .* x .+ 1) ≈ zeros(9) atol = 1e-10
        # widths partition the domain
        w = M._node_widths(x)
        @test sum(w) ≈ x[end] - x[1]
        wn = M._node_widths(xn)
        @test sum(wn) ≈ xn[end] - xn[1]
        # the smoother preserves a constant and is a contraction on the range
        rng = Random.Xoshiro(258)
        v = randn(rng, 20)
        @test M._smooth3(ones(20)) ≈ ones(20)
        sv = M._smooth3(v)
        @test minimum(sv) >= minimum(v) && maximum(sv) <= maximum(v)
    end
end

end # @testset "HA Examples, Grids & Den Haan"
