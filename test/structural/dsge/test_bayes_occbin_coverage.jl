# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Derivatives and OccBin Coverage" begin

function _make_rbc_spec()
    spec = @model testdsgebayescoverage1 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    compute_steady_state(spec)
end

# =====================================================================
# 5. derivatives.jl — uncovered paths
# =====================================================================

@testset "derivatives: _slot_dim all 4 which values" begin
    spec = @model testdsgebayescoverage10 begin
        @parameters rho = 0.9
        @variables y, k
        @shocks e1, e2
        @equations begin
            y[t] = rho * y[t-1] + e1[t]
            k[t] = y[t] + e2[t]
        end
    end
    spec = M._economy_to_compiled_spec(spec, compute_steady_state(spec))

    @test M._slot_dim(spec, :current) == 2
    @test M._slot_dim(spec, :lag) == 2
    @test M._slot_dim(spec, :lead) == 2
    @test M._slot_dim(spec, :shock) == 2
end

@testset "derivatives: step sizes for hessian and third" begin
    y_ss = [0.0, 1.5, -0.5]

    # Hessian step sizes
    h_shock = M._step_size_hessian(Float64, y_ss, :shock, 1)
    @test h_shock == 1e-5
    h_var1 = M._step_size_hessian(Float64, y_ss, :current, 1)
    @test h_var1 == 1e-5  # y_ss[1] == 0
    h_var2 = M._step_size_hessian(Float64, y_ss, :lag, 2)
    @test h_var2 ≈ 1e-5 * abs(1.5) atol=1e-15  # adaptive

    # Third derivative step sizes
    h3_shock = M._step_size_third(Float64, y_ss, :shock, 1)
    @test h3_shock == 1e-4
    h3_var = M._step_size_third(Float64, y_ss, :current, 2)
    @test h3_var ≈ 1e-4 * abs(1.5) atol=1e-15
    h3_zero = M._step_size_third(Float64, y_ss, :lead, 1)
    @test h3_zero == 1e-4  # y_ss[1] == 0 so max(1e-4, 0) = 1e-4
end

@testset "derivatives: _compute_hessian" begin
    spec = @model testdsgebayescoverage11 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = M._economy_to_compiled_spec(spec, spec_ss)
    y_ss = cspec.steady_state

    H_cc = M._compute_hessian(cspec, y_ss, :current, :current)
    @test size(H_cc) == (1, 1, 1)
    # Linear model => Hessians should be ~0
    @test abs(H_cc[1, 1, 1]) < 1e-4

    H_cs = M._compute_hessian(cspec, y_ss, :current, :shock)
    @test size(H_cs) == (1, 1, 1)
    @test abs(H_cs[1, 1, 1]) < 1e-4
end

@testset "derivatives: _compute_all_hessians" begin
    spec = @model testdsgebayescoverage12 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = M._economy_to_compiled_spec(spec, spec_ss)
    y_ss = cspec.steady_state

    all_H = M._compute_all_hessians(cspec, y_ss)

    # Should have 10 unique pairs (4 choose 2 with replacement)
    @test length(all_H) == 10
    @test haskey(all_H, (:current, :current))
    @test haskey(all_H, (:current, :lag))
    @test haskey(all_H, (:current, :lead))
    @test haskey(all_H, (:current, :shock))
    @test haskey(all_H, (:lag, :lag))
    @test haskey(all_H, (:lag, :lead))
    @test haskey(all_H, (:lag, :shock))
    @test haskey(all_H, (:lead, :lead))
    @test haskey(all_H, (:lead, :shock))
    @test haskey(all_H, (:shock, :shock))
end

@testset "derivatives: _third_derivative" begin
    spec = @model testdsgebayescoverage13 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = M._economy_to_compiled_spec(spec, spec_ss)
    y_ss = cspec.steady_state

    D3 = M._third_derivative(cspec, y_ss, :current, :current, :current)
    @test size(D3) == (1, 1, 1, 1)
    # Linear model => third derivatives should be ~0
    @test abs(D3[1, 1, 1, 1]) < 1e-2

    # Mixed slots
    D3_mixed = M._third_derivative(cspec, y_ss, :current, :lag, :shock)
    @test size(D3_mixed) == (1, 1, 1, 1)
    @test abs(D3_mixed[1, 1, 1, 1]) < 1e-2
end

@testset "derivatives: _make_args and _make_args_two" begin
    y_ss = [1.0, 2.0]
    eps_zero = [0.0]

    # _make_args: perturb current
    y_t, y_lag, y_lead, eps = M._make_args(y_ss, eps_zero, :current, 1, 0.1)
    @test y_t[1] ≈ 1.1
    @test y_lag == y_ss
    @test y_lead == y_ss
    @test eps == eps_zero

    # _make_args: perturb shock
    y_t2, y_lag2, y_lead2, eps2 = M._make_args(y_ss, eps_zero, :shock, 1, 0.5)
    @test y_t2 == y_ss
    @test eps2[1] ≈ 0.5

    # _make_args_two: perturb current and lag
    y_t3, y_lag3, y_lead3, eps3 = M._make_args_two(y_ss, eps_zero, :current, 1, 0.1, :lag, 2, -0.2)
    @test y_t3[1] ≈ 1.1
    @test y_lag3[2] ≈ 1.8
    @test y_lead3 == y_ss
    @test eps3 == eps_zero
end

@testset "derivatives: _make_args_three" begin
    y_ss = [1.0, 2.0]
    eps_zero = [0.0]

    y_t, y_lag, y_lead, eps = M._make_args_three(y_ss, eps_zero,
        :current, 1, 0.1, :lag, 2, -0.2, :shock, 1, 0.3)
    @test y_t[1] ≈ 1.1
    @test y_lag[2] ≈ 1.8
    @test eps[1] ≈ 0.3
    @test y_lead == y_ss
end

# =====================================================================
# 6. occbin.jl — uncovered paths
# =====================================================================

@testset "occbin: parse_constraint GEQ and LEQ" begin
    spec = _make_rbc_spec()

    # GEQ constraint
    c_geq = parse_constraint(:(i[t] >= 0), spec)
    @test c_geq.variable == :i
    @test c_geq.bound == 0.0
    @test c_geq.direction == :geq

    # LEQ constraint
    c_leq = parse_constraint(:(y[t] <= 1.0), spec)
    @test c_leq.variable == :y
    @test c_leq.bound == 1.0
    @test c_leq.direction == :leq

    # Negative bound
    c_neg = parse_constraint(:(i[t] >= -0.5), spec)
    @test c_neg.bound ≈ -0.5

    # Expression bound
    c_expr = parse_constraint(:(y[t] <= 1/400), spec)
    @test c_expr.bound ≈ 1.0/400.0
end

@testset "occbin: _parse_constraint_expr errors" begin
    # Not a comparison
    @test_throws ArgumentError M._parse_constraint_expr(:(begin end), Float64)

    # Wrong operator
    @test_throws ArgumentError M._parse_constraint_expr(:(y[t] == 0), Float64)

    # Invalid LHS (no time index)
    @test_throws ArgumentError M._parse_constraint_expr(:(y >= 0), Float64)

    # Invalid bound (non-numeric symbol)
    @test_throws ArgumentError M._parse_constraint_expr(:(y[t] >= x), Float64)
end

@testset "occbin: _extract_constrained_var" begin
    # Valid
    lhs = :(y[t])
    @test M._extract_constrained_var(lhs) == :y

    # Invalid (not a ref)
    @test_throws ArgumentError M._extract_constrained_var(:y)

    # Invalid (wrong subscript)
    @test_throws ArgumentError M._extract_constrained_var(:(y[t-1]))
end

@testset "occbin: _eval_bound" begin
    # Number
    @test M._eval_bound(0.5, Float64) ≈ 0.5
    @test M._eval_bound(0, Float64) ≈ 0.0
    @test M._eval_bound(-1, Float64) ≈ -1.0

    # Expression
    @test M._eval_bound(:(1/400), Float64) ≈ 1.0/400.0
    @test M._eval_bound(:(-(1/400)), Float64) ≈ -1.0/400.0
    # Int ^ negative-Int would DomainError at runtime; leaf-to-T makes it 2.0^-3.0.
    @test M._eval_bound(:(2^-3), Float64) == 0.125
    @test M._eval_bound(:(2 * 3), Float64) ≈ 6.0
    @test M._eval_bound(:(1 - 0.25), Float64) ≈ 0.75

    # Symbol (should error)
    @test_throws ArgumentError M._eval_bound(:x, Float64)
    # Symbol operand inside an expression
    @test_throws ArgumentError M._eval_bound(:(a + 1), Float64)
    # Arbitrary function calls are rejected (runtime eval would have returned sin(1))
    @test_throws ArgumentError M._eval_bound(:(sin(1)), Float64)
    # Indexing (:ref) is rejected
    @test_throws ArgumentError M._eval_bound(:(x[1]), Float64)
end

@testset "occbin: _derive_alternative_regime" begin
    _suppress_warnings() do
        spec_ss = _make_rbc_spec()
        spec = M._economy_to_compiled_spec(spec_ss.economy, spec_ss)
        constraint = parse_constraint(:(i[t] >= 0), spec)

        alt_spec = M._derive_alternative_regime(spec, constraint)

        # The alternative regime should have i[t] = 0
        @test alt_spec.n_endog == spec.n_endog
        @test alt_spec.n_exog == spec.n_exog

        # Test residual for the binding equation
        var_idx = findfirst(==(:i), spec.endog)
        y_test = [1.0, 0.0]  # [y, i]
        resid_val = M._eval_spec_residual(alt_spec, var_idx, y_test, y_test, y_test, [0.0], spec.param_values)
        @test resid_val ≈ 0.0  # i[t] - bound = 0 - 0 = 0
    end
end

@testset "occbin: occbin_solve single constraint" begin
    _suppress_warnings() do
        spec = _make_rbc_spec()
        constraint = parse_constraint(:(i[t] >= 0), spec)

        shock_path = zeros(20, 1)
        shock_path[1, 1] = -2.0

        sol = occbin_solve(spec, constraint;
                           shock_path=shock_path, n_periods=20)
        @test sol isa OccBinSolution{Float64}
        @test size(sol.linear_path, 1) == 20
        @test size(sol.piecewise_path, 1) == 20
        @test sol.converged

        # Linear path should differ from piecewise when constraint binds
        if any(sol.regime_history .== 1)
            @test sol.linear_path != sol.piecewise_path
        end
    end
end

@testset "occbin: occbin_solve with explicit alt_spec" begin
    _suppress_warnings() do
        spec_ss = _make_rbc_spec()
        spec = M._economy_to_compiled_spec(spec_ss.economy, spec_ss)
        constraint = parse_constraint(:(i[t] >= 0), spec)

        alt_spec = M._derive_alternative_regime(spec, constraint)

        shock_path = zeros(20, 1)
        shock_path[1, 1] = -2.0

        sol = occbin_solve(spec, constraint, alt_spec;
                           shock_path=shock_path, n_periods=20)
        @test sol isa OccBinSolution{Float64}
        @test sol.converged
    end
end

@testset "occbin: _map_regime" begin
    violvec = BitVector([0, 0, 1, 1, 1, 0, 0, 1, 0, 0])
    regimes, starts = M._map_regime(violvec)
    @test regimes == [0, 1, 0, 1, 0]
    @test starts == [1, 3, 6, 8, 9]

    # All false
    regimes2, starts2 = M._map_regime(falses(5))
    @test regimes2 == [0]
    @test starts2 == [1]

    # All true
    regimes3, starts3 = M._map_regime(trues(5))
    @test regimes3 == [1]
    @test starts3 == [1]

    # Empty
    regimes4, starts4 = M._map_regime(BitVector())
    @test isempty(regimes4)
    @test isempty(starts4)
end

@testset "occbin: _backward_iteration no binding periods" begin
    n = 2
    n_shocks = 1
    T_max = 5

    ref = M.OccBinRegime{Float64}(
        zeros(n, n), Matrix{Float64}(I, n, n),
        zeros(n, n), ones(n, n_shocks))
    alt = M.OccBinRegime{Float64}(
        zeros(n, n), Matrix{Float64}(I, n, n),
        zeros(n, n), ones(n, n_shocks))
    d_ref = zeros(n)
    d_alt = zeros(n)
    P = 0.5 * Matrix{Float64}(I, n, n)
    Q = ones(n, n_shocks)

    violvec = falses(T_max)
    shock_path = zeros(T_max, n_shocks)

    P_tv, D_tv, E = M._backward_iteration(ref, alt, d_ref, d_alt, P, Q, violvec, shock_path)

    # No binding periods => empty arrays
    @test size(P_tv, 3) == 0
    @test size(D_tv, 2) == 0
end

@testset "occbin: occbin_irf single constraint (various magnitudes)" begin
    _suppress_warnings() do
        spec = _make_rbc_spec()
        constraint = parse_constraint(:(i[t] >= 0), spec)

        # Large negative shock to trigger binding
        oirf = occbin_irf(spec, constraint, 1, 20; shock_size=-3.0)
        @test oirf isa OccBinIRF{Float64}
        @test size(oirf.linear, 1) == 20
        @test size(oirf.piecewise, 1) == 20

        # Small shock that might not trigger binding
        oirf_small = occbin_irf(spec, constraint, 1, 20; shock_size=-0.01)
        @test oirf_small isa OccBinIRF{Float64}
    end
end

@testset "occbin: two-constraint with both LEQ and GEQ" begin
    _suppress_warnings() do
        spec = @model testdsgebayescoverage14 begin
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

        c1 = parse_constraint(:(i[t] >= 0), spec)  # GEQ
        c2 = parse_constraint(:(cap[t] <= 0.5), spec)  # LEQ

        shock_path = zeros(25, 1)
        shock_path[1, 1] = -2.5

        sol = occbin_solve(spec, c1, c2; shock_path=shock_path, n_periods=25)
        @test sol isa OccBinSolution{Float64}
        @test size(sol.regime_history, 2) == 2

        # Two-constraint IRF
        oirf = occbin_irf(spec, c1, c2, 1, 20; shock_size=-3.0)
        @test oirf isa OccBinIRF{Float64}
        @test size(oirf.regime_history, 2) == 2
    end
end

@testset "occbin: _find_last_binding_two additional" begin
    vm = falses(10, 2)
    @test M._find_last_binding_two(BitMatrix(vm)) == 0

    vm2 = falses(10, 2)
    vm2[3, 1] = true
    @test M._find_last_binding_two(BitMatrix(vm2)) == 3

    vm3 = falses(10, 2)
    vm3[7, 2] = true
    @test M._find_last_binding_two(BitMatrix(vm3)) == 7

    vm4 = trues(5, 2)
    @test M._find_last_binding_two(BitMatrix(vm4)) == 5
end

@testset "occbin: OccBinSolution show" begin
    _suppress_warnings() do
        spec = _make_rbc_spec()
        constraint = parse_constraint(:(i[t] >= 0), spec)

        shock_path = zeros(20, 1)
        shock_path[1, 1] = -2.0
        sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)

        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test !isempty(output)
    end
end

@testset "occbin: OccBinConstraint show" begin
    spec = _make_rbc_spec()
    c = parse_constraint(:(i[t] >= 0), spec)

    io = IOBuffer()
    show(io, c)
    output = String(take!(io))
    @test !isempty(output)
end

@testset "occbin: _regime_constant" begin
    _suppress_warnings() do
        spec_ss = _make_rbc_spec()
        spec = M._economy_to_compiled_spec(spec_ss.economy, spec_ss)

        # Reference regime constant should be ~0 at steady state
        d_ref = M._regime_constant(spec)
        @test all(abs.(d_ref) .< 1e-10)

        # Alternative regime constant may be nonzero
        constraint = parse_constraint(:(i[t] >= 0.5), spec)
        alt_spec = M._derive_alternative_regime(spec, constraint)
        d_alt = M._regime_constant(alt_spec)
        # d_alt may be nonzero since the bound (0.5) differs from steady state (0.0)
        @test all(isfinite, d_alt)
        # T159: regime constant = bound − SS (observed [1.8e-11, -0.5]).
        @test abs(d_alt[1]) < 1e-8
        @test d_alt[2] ≈ -0.5
    end
end

@testset "occbin: _extract_regime" begin
    _suppress_warnings() do
        spec_ss = _make_rbc_spec()
        spec = M._economy_to_compiled_spec(spec_ss.economy, spec_ss)
        regime = M._extract_regime(spec)

        @test size(regime.A) == (2, 2)
        @test size(regime.B) == (2, 2)
        @test size(regime.C) == (2, 2)
        @test size(regime.D) == (2, 1)
    end
end

@testset "occbin: _extract_regime without steady state errors" begin
    spec = @model testdsgebayescoverage15 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    # Do NOT compute steady state
    cspec = M._economy_to_compiled_spec(spec; include_steady_state=false)
    @test_throws ArgumentError M._extract_regime(cspec)
end

end
