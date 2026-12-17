# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "DSGE OccBin Core Solver & Constraints" begin

@testset "OccBin: types" begin
    # OccBinConstraint
    oc = MacroEconometricModels.OccBinConstraint{Float64}(
        :(R >= 0.0), :R, 0.0, :geq, :(R = 0.0)
    )
    @test oc.variable == :R
    @test oc.bound == 0.0
    @test oc.direction == :geq
    @test oc.expr == :(R >= 0.0)
    @test oc.bind_expr == :(R = 0.0)

    # OccBinRegime
    A = [1.0 0.0; 0.0 1.0]
    B = [0.5 0.1; 0.2 0.6]
    C = [0.3 0.0; 0.0 0.4]
    D = [1.0 0.0; 0.0 1.0]
    regime = MacroEconometricModels.OccBinRegime{Float64}(A, B, C, D)
    @test size(regime.A) == (2, 2)
    @test size(regime.B) == (2, 2)
    @test size(regime.C) == (2, 2)
    @test size(regime.D) == (2, 2)
    @test regime.B[1, 1] == 0.5

    # OccBinSolution
    spec = @model DSGEMod88 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(spec, compute_steady_state(spec))

    T_periods = 20
    n_endog = 1
    n_constraints = 1
    rng = Random.Xoshiro(1408)
    linear_path = randn(rng, T_periods, n_endog)
    piecewise_path = randn(rng, T_periods, n_endog)
    ss = zeros(n_endog)
    regime_hist = zeros(Int, T_periods, n_constraints)
    regime_hist[5:8, 1] .= 1  # binding in periods 5-8

    sol = MacroEconometricModels.OccBinSolution{Float64}(
        linear_path, piecewise_path, ss, regime_hist,
        true, 7, spec, ["y"],
        MacroEconometricModels.OccBinConstraint{Float64}[]
    )
    @test sol.converged == true
    @test sol.iterations == 7
    @test size(sol.piecewise_path) == (20, 1)
    @test sum(sol.regime_history .> 0) == 4

    # show method
    io = IOBuffer()
    show(io, sol)
    str = String(take!(io))
    @test occursin("OccBin Piecewise-Linear Solution", str)
    @test occursin("Converged", str)
    @test occursin("Yes", str)

    # report dispatches to show (test that it doesn't error)
    @test report(devnull, sol) === nothing

    # OccBinIRF
    H = 20
    linear_irf = randn(rng, H, n_endog)
    pw_irf = randn(rng, H, n_endog)
    regime_irf = zeros(Int, H, n_constraints)
    regime_irf[1:3, 1] .= 1

    oirf = MacroEconometricModels.OccBinIRF{Float64}(
        linear_irf, pw_irf, regime_irf, ["y"], "e"
    )
    @test oirf.shock_name == "e"
    @test size(oirf.piecewise) == (20, 1)
    @test size(oirf.linear) == (20, 1)

    # show method
    io3 = IOBuffer()
    show(io3, oirf)
    str3 = String(take!(io3))
    @test occursin("OccBin IRF Comparison", str3)
    @test occursin("e", str3)
    @test occursin("Binding periods", str3)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 16: OccBin Constraint Parsing & Regime Derivation
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: parse_constraint" begin
    spec = @model DSGEMod89 begin
        @parameters rho = 0.5 phi = 1.5 sigma = 0.01
        @variables y, pi_var, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            pi_var[t] = 0.5 * y[t]
            i[t] = phi * pi_var[t]
        end
    end

    c = parse_constraint(:(i[t] >= 0), spec)
    @test c.variable == :i
    @test c.bound == 0.0
    @test c.direction == :geq

    c2 = parse_constraint(:(y[t] <= 1.0), spec)
    @test c2.variable == :y
    @test c2.bound == 1.0
    @test c2.direction == :leq

    @test_throws ArgumentError parse_constraint(:(z[t] >= 0), spec)
end

@testset "OccBin: _derive_alternative_regime" begin
    spec = @model DSGEMod90 begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)

    c = parse_constraint(:(i[t] >= 0), cspec)
    alt_spec = MacroEconometricModels._derive_alternative_regime(cspec, c)

    @test alt_spec.n_endog == cspec.n_endog
    @test alt_spec.endog == cspec.endog

    y_ss = alt_spec.steady_state
    theta = alt_spec.param_values
    eps_zero = zeros(cspec.n_exog)
    resid = MacroEconometricModels._eval_spec_residual(alt_spec, 2, y_ss, y_ss, y_ss, eps_zero, theta)
    @test abs(resid) < 1e-10
end

@testset "OccBin: _extract_regime" begin
    spec = @model DSGEMod91 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)

    regime = MacroEconometricModels._extract_regime(cspec)
    @test isa(regime, OccBinRegime{Float64})
    @test size(regime.A) == (1, 1)
    @test size(regime.B) == (1, 1)
    @test size(regime.C) == (1, 1)
    @test size(regime.D) == (1, 1)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 17: OccBin One-Constraint Solver
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: _map_regime" begin
    violvec = BitVector([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
    regimes, starts = MacroEconometricModels._map_regime(violvec)
    @test regimes == [0, 1, 0, 1, 0]
    @test starts == [1, 3, 6, 8, 9]

    # All zeros
    v0 = falses(5)
    r0, s0 = MacroEconometricModels._map_regime(v0)
    @test r0 == [0]
    @test s0 == [1]

    # All ones
    v1 = trues(4)
    r1, s1 = MacroEconometricModels._map_regime(v1)
    @test r1 == [1]
    @test s1 == [1]

    # Empty
    ve = BitVector([])
    re, se = MacroEconometricModels._map_regime(ve)
    @test isempty(re)
    @test isempty(se)

    # Single element
    vs = BitVector([1])
    rs, ss = MacroEconometricModels._map_regime(vs)
    @test rs == [1]
    @test ss == [1]
end

@testset "OccBin: one-constraint ZLB" begin
    _suppress_warnings() do
    spec = @model DSGEMod92 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(i[t] >= 0), spec)

    shock_path = zeros(40, 1)
    shock_path[1, 1] = -2.0

    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=40)
    @test isa(sol, OccBinSolution{Float64})
    @test sol.converged
    @test size(sol.piecewise_path) == (40, 2)
    @test size(sol.linear_path) == (40, 2)

    # The linear path should violate the ZLB (i goes negative)
    i_idx = 2
    @test minimum(sol.linear_path[:, i_idx]) < 0.0

    # The piecewise path should respect the ZLB (i >= 0, up to numerical tolerance)
    @test minimum(sol.piecewise_path[:, i_idx]) >= -1e-8

    # There should be some binding periods
    @test sum(sol.regime_history[:, 1]) > 0
    end
end

@testset "OccBin: no-binding case" begin
    _suppress_warnings() do
    spec = @model DSGEMod93 begin
        @parameters rho = 0.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 0.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(i[t] >= -100.0), spec)

    shock_path = zeros(20, 1)
    shock_path[1, 1] = 0.01
    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)
    @test sol.converged
    @test sum(sol.regime_history) == 0
    # When no binding, piecewise should equal linear
    @test sol.piecewise_path ≈ sol.linear_path atol=1e-10
    end
end

@testset "OccBin: explicit alt_spec variant" begin
    _suppress_warnings() do
    spec = @model DSGEMod94 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)
    constraint = parse_constraint(:(i[t] >= 0), cspec)
    alt_spec = MacroEconometricModels._derive_alternative_regime(cspec, constraint)

    shock_path = zeros(40, cspec.n_exog)
    shock_path[1, 1] = -2.0

    sol = occbin_solve(cspec, constraint, alt_spec;
                       shock_path=shock_path, n_periods=40)
    @test isa(sol, OccBinSolution{Float64})
    @test sol.converged
    end
end

@testset "OccBin: leq constraint" begin
    _suppress_warnings() do
    spec = @model DSGEMod95 begin
        @parameters rho = 0.9
        @variables y, cap
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            cap[t] = y[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(cap[t] <= 0.5), spec)

    shock_path = zeros(30, 1)
    shock_path[1, 1] = 2.0  # large positive shock pushes above cap

    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=30)
    @test sol.converged
    cap_idx = 2
    ss_cap = spec.values[cap_idx]
    # Linear path should violate the cap (in levels)
    @test maximum(sol.linear_path[:, cap_idx] .+ ss_cap) > 0.5
    # Piecewise path should respect the cap in levels (up to numerical tolerance)
    @test maximum(sol.piecewise_path[:, cap_idx] .+ ss_cap) <= 0.5 + 1e-4
    end
end

@testset "OccBin: show and report on solution" begin
    _suppress_warnings() do
    spec = @model DSGEMod96 begin
        @parameters rho = 0.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 0.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(i[t] >= -100.0), spec)
    shock_path = zeros(10, 1)
    shock_path[1, 1] = 0.1
    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=10)

    io = IOBuffer()
    show(io, sol)
    str = String(take!(io))
    @test occursin("OccBin Piecewise-Linear Solution", str)
    @test occursin("Converged", str)
    @test report(devnull, sol) === nothing
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 18: OccBin Two-Constraint Solver
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: two-constraint" begin
    _suppress_warnings() do
    spec = @model DSGEMod97 begin
        @parameters rho = 0.8 phi = 1.5
        @variables y, i, c
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
            c[t] = 0.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    c1 = parse_constraint(:(i[t] >= 0), spec)
    c2 = parse_constraint(:(c[t] >= 0), spec)

    shock_path = zeros(30, 1)
    shock_path[1, 1] = -3.0

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=30)
    @test isa(sol, OccBinSolution{Float64})
    @test sol.converged
    @test size(sol.regime_history, 2) == 2

    # Both constraints should bind for some periods
    @test sum(sol.regime_history[:, 1]) > 0
    @test sum(sol.regime_history[:, 2]) > 0

    # Piecewise should respect both constraints
    i_idx = findfirst(==(:i), spec.economy.compiled.endog)
    c_idx = findfirst(==(:c), spec.economy.compiled.endog)
    @test minimum(sol.piecewise_path[:, i_idx]) >= -1e-8
    @test minimum(sol.piecewise_path[:, c_idx]) >= -1e-8
    end
end

@testset "OccBin defining equation by name (#635)" begin
    spec = @model DSGEMod98 begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)
    M = MacroEconometricModels
    @test M._defining_equation_index(cspec, :y) == 1
    @test M._defining_equation_index(cspec, :i) == 2
    # uniquely defined y and i no longer collide (the Jacobian heuristic is gone)
    c_y = parse_constraint(:(y[t] >= -10.0), spec_ss)
    c_i = parse_constraint(:(i[t] >= 0.0), spec_ss)
    sol = occbin_solve(spec_ss, c_y, c_i; shock_path=zeros(10, 1), n_periods=10)
    @test sol isa OccBinSolution{Float64}
end

@testset "OccBin same defining equation collision (#635)" begin
    spec = @model DSGEMod99 begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec = compute_steady_state(spec)
    c1 = parse_constraint(:(i[t] >= 0.0), spec)
    c2 = parse_constraint(:(i[t] <= 1.0), spec)
    @test_throws ArgumentError occbin_solve(spec, c1, c2; shock_path=zeros(10, 1), n_periods=10)
end

@testset "OccBin no defining equation throws (#635)" begin
    spec = @model DSGEMod100 begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            0 = i[t] - phi * y[t]
        end
    end
    spec = compute_steady_state(spec)
    c = parse_constraint(:(i[t] >= 0), spec)
    @test_throws ArgumentError occbin_solve(spec, c; shock_path=zeros(10, 1), n_periods=10)
end

@testset "OccBin several defining equations throws (#635)" begin
    spec = @model DSGEMod101 begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            :taylor => i[t] = phi * y[t]
            :shadow => i[t] = 0.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)
    c = parse_constraint(:(i[t] >= 0), spec)
    @test_throws ArgumentError occbin_solve(spec, c; shock_path=zeros(10, 1), n_periods=10)
end

@testset "OccBin: Expr constraint and @constraints complementarity (#635)" begin
    _suppress_warnings() do
    spec = @model DSGEMod102 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            :taylor => i[t] = phi * y[t]
        end
        @constraints begin
            (i[t] >= 0) ⟂ :taylor
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)
    shock_path = zeros(40, 1)
    shock_path[1, 1] = -2.0
    sol = occbin_solve(spec_ss, :(i[t] >= 0); shock_path=shock_path, n_periods=40)
    @test sol.converged
    @test minimum(sol.piecewise_path[:, 2]) >= -1e-8
    @test haskey(cspec.equations[2].regimes, :binding)
    end
end

@testset "OccBin: two-constraint no-binding" begin
    _suppress_warnings() do
    spec = @model DSGEMod103 begin
        @parameters rho = 0.5
        @variables y, i, c
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 0.5 * y[t]
            c[t] = 0.3 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    c1 = parse_constraint(:(i[t] >= -100.0), spec)
    c2 = parse_constraint(:(c[t] >= -100.0), spec)

    shock_path = zeros(20, 1)
    shock_path[1, 1] = 0.01

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=20)
    @test sol.converged
    @test sum(sol.regime_history) == 0
    @test sol.piecewise_path ≈ sol.linear_path atol=1e-10
    end
end

@testset "OccBin: two-constraint with explicit alt_specs" begin
    _suppress_warnings() do
    spec = @model DSGEMod104 begin
        @parameters rho = 0.8 phi = 1.5
        @variables y, i, c
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
            c[t] = 0.5 * y[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(spec, compute_steady_state(spec))

    c1 = parse_constraint(:(i[t] >= 0), spec)
    c2 = parse_constraint(:(c[t] >= 0), spec)

    alt1 = MacroEconometricModels._derive_alternative_regime(spec, c1)
    alt2 = MacroEconometricModels._derive_alternative_regime(spec, c2)
    alt12 = MacroEconometricModels._derive_alternative_regime(alt1, c2)

    alt_specs = Dict((1, 0) => alt1, (0, 1) => alt2, (1, 1) => alt12)

    shock_path = zeros(30, 1)
    shock_path[1, 1] = -3.0

    sol = occbin_solve(spec, c1, c2, alt_specs; shock_path=shock_path, n_periods=30)
    @test isa(sol, OccBinSolution{Float64})
    @test sol.converged
    @test size(sol.regime_history, 2) == 2
    end
end

@testset "OccBin: two-constraint curb_retrench" begin
    _suppress_warnings() do
    spec = @model DSGEMod105 begin
        @parameters rho = 0.8 phi = 1.5
        @variables y, i, c
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
            c[t] = 0.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    c1 = parse_constraint(:(i[t] >= 0), spec)
    c2 = parse_constraint(:(c[t] >= 0), spec)

    shock_path = zeros(30, 1)
    shock_path[1, 1] = -3.0

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=30,
                       curb_retrench=true)
    @test isa(sol, OccBinSolution{Float64})
    @test sol.converged
    end
end

@testset "OccBin: _find_last_binding_two" begin
    violvec = falses(10, 2)
    @test MacroEconometricModels._find_last_binding_two(violvec) == 0

    violvec[3, 1] = true
    @test MacroEconometricModels._find_last_binding_two(violvec) == 3

    violvec[7, 2] = true
    @test MacroEconometricModels._find_last_binding_two(violvec) == 7

    violvec[10, 1] = true
    @test MacroEconometricModels._find_last_binding_two(violvec) == 10
end

@testset "OccBin: two-constraint show/report" begin
    _suppress_warnings() do
    spec = @model DSGEMod106 begin
        @parameters rho = 0.5
        @variables y, i, c
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 0.5 * y[t]
            c[t] = 0.3 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    c1 = parse_constraint(:(i[t] >= -100.0), spec)
    c2 = parse_constraint(:(c[t] >= -100.0), spec)

    shock_path = zeros(10, 1)
    shock_path[1, 1] = 0.1
    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=10)

    io = IOBuffer()
    show(io, sol)
    str = String(take!(io))
    @test occursin("OccBin Piecewise-Linear Solution", str)
    @test occursin("Converged", str)
    @test report(devnull, sol) === nothing
    end
end


@testset "occbin.jl: two-constraint solver" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage32 begin
            @parameters rho = 0.9 phi = 1.5
            @variables y, i, cap
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
                i[t] = phi * y[t]
                cap[t] = y[t]
            end
        end
        spec = compute_steady_state(spec)

        c1 = parse_constraint(:(i[t] >= 0), spec)
        c2 = parse_constraint(:(cap[t] <= 0.5), spec)

        shock_path = zeros(30, 1)
        shock_path[1, 1] = -2.0  # negative shock to trigger ZLB

        sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=30)
        @test sol isa OccBinSolution{Float64}
        @test size(sol.regime_history, 2) == 2
        @test size(sol.piecewise_path, 1) == 30
    end
end

@testset "occbin.jl: constraint parsing edge cases" begin
    spec = @model testdsgecoverage34 begin
        @parameters rho = 0.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = y[t]
        end
    end

    # LEQ constraint
    c = parse_constraint(:(y[t] <= 1.0), spec)
    @test c.direction == :leq
    @test c.bound == 1.0

    # Invalid operator
    @test_throws ArgumentError parse_constraint(:(y[t] == 0), spec)

    # Invalid LHS (not var[t])
    @test_throws ArgumentError parse_constraint(:(y >= 0), spec)

    # Invalid bound (symbol not number)
    @test_throws ArgumentError parse_constraint(:(y[t] >= x), spec)
end

@testset "occbin.jl: two-constraint with curb_retrench" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage35 begin
            @parameters rho = 0.9 phi = 1.5
            @variables y, i, cap
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
                i[t] = phi * y[t]
                cap[t] = y[t]
            end
        end
        spec = compute_steady_state(spec)

        c1 = parse_constraint(:(i[t] >= 0), spec)
        c2 = parse_constraint(:(cap[t] <= 0.5), spec)

        shock_path = zeros(30, 1)
        shock_path[1, 1] = -2.0

        sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=30,
                           curb_retrench=true)
        @test sol isa OccBinSolution{Float64}
    end
end

@testset "occbin.jl: _find_last_binding_two" begin
    vm = BitMatrix([false false; false false; true false; false true; false false])
    @test MacroEconometricModels._find_last_binding_two(vm) == 4

    vm_none = falses(5, 2)
    @test MacroEconometricModels._find_last_binding_two(vm_none) == 0
end
end
