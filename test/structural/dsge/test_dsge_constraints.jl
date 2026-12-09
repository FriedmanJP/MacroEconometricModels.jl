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

@testset "DSGE Constraints, Constrained Solvers & GPL-3.0 Defaults" begin

@testset "DSGE Constraint Types" begin

@testset "VariableBound" begin
    vb = variable_bound(:i, lower=0.0)
    @test vb isa VariableBound{Float64}
    @test vb.var_name == :i
    @test vb.lower == 0.0
    @test vb.upper === nothing

    vb2 = variable_bound(:h, lower=0.0, upper=1.0)
    @test vb2.lower == 0.0
    @test vb2.upper == 1.0

    vb3 = variable_bound(:c, upper=10.0)
    @test vb3.lower === nothing
    @test vb3.upper == 10.0

    # Error: no bounds specified
    @test_throws ArgumentError variable_bound(:x)

    # Error: lower > upper
    @test_throws ArgumentError variable_bound(:x, lower=2.0, upper=1.0)
end

@testset "NonlinearConstraint" begin
    fn = (y, y_lag, y_lead, e, theta) -> y[1] - 0.8
    nc = nonlinear_constraint(fn; label="test")
    @test nc isa NonlinearConstraint{Float64}
    @test nc.label == "test"
    @test nc.fn([1.0], [1.0], [1.0], [0.0], Dict()) ≈ 0.2

    nc2 = nonlinear_constraint(fn)
    @test nc2.label == "constraint"
end

@testset "Constraint validation" begin
    spec = @model DSGEMod219 begin
        @parameters rho = 0.9 sigma = 0.01
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec, spec_ss)

    # Valid constraint
    MacroEconometricModels._validate_constraints(cspec, [variable_bound(:y, lower=-1.0)])

    # Invalid variable name
    @test_throws ArgumentError MacroEconometricModels._validate_constraints(
        cspec, [variable_bound(:z, lower=0.0)])
end

@testset "Backward compatibility" begin
    spec = @model DSGEMod220 begin
        @parameters rho = 0.9 sigma = 0.01
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    @test length(spec.values) == 1
    @test abs(spec.values[1]) < 1e-6

    pf = solve(spec; method=:perfect_foresight, n_periods=10)
    @test pf isa PerfectForesightPath
    @test pf.converged
end

@testset "Box-constrained SS via Optim.jl" begin
    spec = @model DSGEMod221 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    # SS is 0; lower=0.5 forces Optim to find constrained minimum
    spec_c = compute_steady_state(spec;
        constraints=[variable_bound(:y, lower=0.5)], solver=:optim)
    @test spec_c.values[1] >= 0.5 - 1e-4
end

@testset "Box-constrained SS via NLopt" begin
    spec = @model DSGEMod222 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    spec_c = compute_steady_state(spec;
        constraints=[variable_bound(:y, lower=0.5)], solver=:nlopt)
    @test spec_c.values[1] >= 0.5 - 1e-4
end

@testset "Nonlinear-constrained SS via NLopt" begin
    spec = @model DSGEMod223 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    # Box bound + nonlinear constraint: y >= 0.3 AND (y - 0.5) <= 0 → y <= 0.5
    constraints = [
        variable_bound(:y, lower=0.3),
        nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 0.5; label="upper_nl")
    ]
    spec_c = compute_steady_state(spec; constraints=constraints, solver=:nlopt)
    @test spec_c.values[1] >= 0.3 - 1e-4
    @test spec_c.values[1] <= 0.5 + 1e-4
end

@testset "SS escalation: native → Optim.jl" begin
    spec = @model DSGEMod224 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    # SS is 0; lower=0.5 should trigger escalation from native to Optim
    spec_c = compute_steady_state(spec;
        constraints=[variable_bound(:y, lower=0.5)], solver=:native)
    @test spec_c.values[1] >= 0.5 - 1e-3
end

@testset "Box-constrained PF via projected Newton" begin
    spec = @model DSGEMod225 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    shocks = zeros(30, 1)
    shocks[1, 1] = -3.0
    # Binding: unconstrained goes below 0; projected Newton should enforce y >= 0
    pf = solve(spec; method=:perfect_foresight, n_periods=30, shock_path=shocks,
               constraints=[variable_bound(:y, lower=0.0)])
    @test pf isa PerfectForesightPath
    @test pf.converged
    @test all(pf.path[:, 1] .>= -1e-4)
end

@testset "PF escalation: native → projected Newton" begin
    _suppress_warnings() do
    spec = @model DSGEMod226 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    shocks = zeros(20, 1)
    shocks[1, 1] = -3.0
    # Escalation path: native unconstrained → bounds violated → projected Newton
    pf = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks,
               constraints=[variable_bound(:y, lower=0.0)], solver=:native)
    @test pf isa PerfectForesightPath
    @test pf.converged
    @test all(pf.path[:, 1] .>= -1e-4)
    end
end

@testset "NLopt PF with mixed constraints" begin
    spec = @model DSGEMod227 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    # Small problem (5 periods) — NLopt SLSQP can handle this
    shocks = zeros(5, 1)
    shocks[1, 1] = -0.5
    # Box bound + nonlinear constraint: -1.0 <= y <= 1.0
    constraints = [
        variable_bound(:y, lower=-1.0),
        nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 1.0; label="cap_y")
    ]
    pf = solve(spec; method=:perfect_foresight, n_periods=5, shock_path=shocks,
               constraints=constraints, solver=:nlopt)
    @test pf isa PerfectForesightPath
    @test all(pf.path[:, 1] .>= -1.0 - 1e-3)
    @test all(pf.path[:, 1] .<= 1.0 + 1e-3)
end

@testset "Constrained SS & PF via built-in MadNLPCore (#930, #944)" begin
    _suppress_warnings() do
    # Verify MadCoreSuiteSparseExt activated automatically and UmfpackSolver is available
    @test Base.get_extension(MacroEconometricModels.MadNLPCore.MadCore, :MadCoreSuiteSparseExt) !== nothing
    @test MacroEconometricModels.MadNLPCore.is_supported(
        MacroEconometricModels.MadNLPCore.UmfpackSolver, Float64)

    spec = @model DSGEMod228 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)

    # Binding lower bound SS
    spec_b = compute_steady_state(spec; constraints=[variable_bound(:y, lower=0.5)], solver=:madnlp)
    @test spec_b.values[1] ≈ 0.5 atol=1e-4

    # Fixed-variable bound (lower == upper) with NonlinearConstraint exercises
    # MadCore MakeParameter + NLPModels.jtprod!
    nlc_nb = nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 1.5; label="cap_y")
    nlc_bind = nonlinear_constraint((y, yl, yld, e, th) -> -(y[1] - 0.3); label="floor_y")
    spec_fix = compute_steady_state(spec;
        constraints=[variable_bound(:y, lower=0.25, upper=0.25), nlc_nb], solver=:madnlp)
    @test spec_fix.values[1] ≈ 0.25 atol=1e-6

    # NonlinearConstraint auto-selects :madnlp
    spec_nb = compute_steady_state(spec; constraints=[nlc_nb])
    @test abs(spec_nb.values[1]) < 1e-4
    spec_fl = compute_steady_state(spec; constraints=[nlc_bind])
    @test spec_fl.values[1] ≈ 0.3 atol=1e-4

    # Non-binding NL constraint PF (auto-routes to :madnlp)
    shocks = zeros(20, 1)
    shocks[1, 1] = 1.0
    pf_unc = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks)
    pf_nl = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks,
                  constraints=[nlc_nb])
    @test pf_nl isa PerfectForesightPath
    @test pf_nl.converged
    @test maximum(abs.(pf_nl.path .- pf_unc.path)) < 1e-4

    # Infeasible binding box + hard equality PF via explicit solver=:madnlp
    shocks_inf = zeros(10, 1)
    shocks_inf[1, 1] = -3.0
    pf_inf = solve(spec; method=:perfect_foresight, n_periods=10, shock_path=shocks_inf,
                   constraints=[variable_bound(:y, lower=0.0)], solver=:madnlp)
    @test pf_inf isa PerfectForesightPath
    @test !pf_inf.converged

    # Multi-equation nonlinear RBC model constrained SS & PF via MadNLPCore
    spec_rbc = @model DSGEMod229 begin
        @parameters begin
            alpha = 0.36
            beta_disc = 0.99
            delta = 0.025
            gamma = 2.0
            sigma_e = 0.01
        end
        @variables k, c
        @shocks epsilon
        @equations begin
            c[t]^(-gamma) - beta_disc * c[t+1]^(-gamma) * (alpha * k[t]^(alpha - 1) + 1 - delta) = 0
            k[t] - k[t-1]^alpha - (1 - delta) * k[t-1] + c[t] - sigma_e * epsilon[t] = 0
        end
        @steady_state begin
            local k_ss = (alpha / (1 / beta_disc - 1 + delta))^(1 / (1 - alpha))
            local c_ss = k_ss^alpha - delta * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec_rbc = compute_steady_state(spec_rbc)
    k_ss, c_ss = spec_rbc.values
    nlc_rbc = nonlinear_constraint((y, yl, yld, e, th) -> y[2] / y[1] - 0.5; label="c_k_ratio")
    spec_rbc_c = compute_steady_state(spec_rbc;
        constraints=[variable_bound(:k, lower=0.1), variable_bound(:c, lower=0.1), nlc_rbc])
    @test spec_rbc_c.values[1] ≈ k_ss rtol=1e-4
    @test spec_rbc_c.values[2] ≈ c_ss rtol=1e-4

    shocks_rbc = zeros(15, 1)
    shocks_rbc[1, 1] = 1.0
    pf_rbc_unc = solve(spec_rbc; method=:perfect_foresight, n_periods=15, shock_path=shocks_rbc)
    pf_rbc_nl = solve(spec_rbc; method=:perfect_foresight, n_periods=15, shock_path=shocks_rbc,
                      constraints=[variable_bound(:k, lower=0.1), variable_bound(:c, lower=0.1), nlc_rbc])
    @test pf_rbc_nl.converged
    @test maximum(abs.(pf_rbc_nl.path .- pf_rbc_unc.path)) < 1e-4

    # Direct jtprod! accuracy & dimension-check verification on SS and PF NLPModels
    NLPModels = MacroEconometricModels.NLPModels
    cspec_rbc = MacroEconometricModels._economy_to_compiled_spec(spec_rbc.economy, spec_rbc)
    cspec_ar = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec)
    ss_nlp = MacroEconometricModels._DSGESSNLPModel(
        cspec_rbc, [nlc_rbc], copy(cspec_rbc.steady_state), [0.1, 0.1], [Inf, Inf])
    jtv_ss = zeros(2)
    NLPModels.jtprod!(ss_nlp, cspec_rbc.steady_state, [2.0], jtv_ss)
    @test jtv_ss ≈ [2.0 * (-c_ss / k_ss^2), 2.0 * (1.0 / k_ss)] rtol=1e-6
    @test_throws DimensionMismatch NLPModels.jtprod!(ss_nlp, [1.0], [1.0], jtv_ss)

    pf_nlp = MacroEconometricModels._DSGEPFNLPModel(cspec_ar, 3, zeros(3, 1), [nlc_nb])
    jtv_pf = zeros(3)
    v_pf = [1.0, 2.0, 3.0, 0.5, -0.5, 1.5]
    NLPModels.jtprod!(pf_nlp, [0.1, 0.2, 0.3], v_pf, jtv_pf)
    # Equations: y_1 - 0 = 0, y_2 - 0.9 y_1 = 0, y_3 - 0.9 y_2 = 0; NL cons: y_t - 1.5 <= 0
    @test jtv_pf ≈ [1.0 - 0.9 * 2.0 + 0.5, 2.0 - 0.9 * 3.0 - 0.5, 3.0 + 1.5] atol=1e-10
    @test_throws DimensionMismatch NLPModels.jtprod!(pf_nlp, [0.1, 0.2], v_pf, jtv_pf)

    # BLAS thread count is preserved across MadNLPCore.madnlp calls (#944)
    prev_blas = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(2)
        target_blas = BLAS.get_num_threads()
        compute_steady_state(spec; constraints=[nlc_nb])
        @test BLAS.get_num_threads() == target_blas
    finally
        BLAS.set_num_threads(prev_blas)
    end
    end
end

@testset "Explicit solver=:ipopt/:path errors without optional weakdeps" begin
    spec = @model DSGEMod230 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    constraints = [variable_bound(:y, lower=0.0)]
    # Core test suite runs with zero weakdeps installed (#1022): optional solver extensions
    # must stay unloaded and throw actionable ArgumentErrors when explicitly requested.
    @test !MacroEconometricModels._ipopt_available()
    @test !MacroEconometricModels._path_available()
    @test !MacroEconometricModels._nonlinearsolve_available()
    @test_throws ArgumentError compute_steady_state(spec;
        constraints=constraints, solver=:ipopt)
    @test_throws ArgumentError compute_steady_state(spec;
        constraints=constraints, solver=:path)
    @test_throws ArgumentError compute_steady_state(spec;
        constraints=constraints, solver=:nonlinearsolve)
    @test !any(k -> k.name in ("Ipopt", "PATHSolver", "JuMP", "NonlinearSolve",
                               "LinearSolve", "MKL_jll", "XLSX", "ZipFile"),
               keys(Base.loaded_modules))
end

@testset "Solver auto-detection" begin
    bounds_only = [variable_bound(:y, lower=0.0)]
    mixed = [variable_bound(:y, lower=0.0),
             nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 1.0; label="test")]

    # Bounds-only → :native (default)
    @test MacroEconometricModels._select_solver(bounds_only, nothing) == :native

    # With NonlinearConstraints → built-in GPL-compatible :madnlp (#930)
    @test MacroEconometricModels._select_solver(mixed, nothing) == :madnlp

    # User override always wins
    @test MacroEconometricModels._select_solver(bounds_only, :madnlp) == :madnlp
    @test MacroEconometricModels._select_solver(bounds_only, :ipopt) == :ipopt
    @test MacroEconometricModels._select_solver(mixed, :path) == :path
    @test MacroEconometricModels._select_solver(bounds_only, :optim) == :optim
    @test MacroEconometricModels._select_solver(mixed, :nlopt) == :nlopt
end

@testset "GPL-3.0 Linear Algebra & FFTW Defaults (#931)" begin
    # FFTW must default to GPL-2.0+ FFTW, never proprietary Intel MKL
    @test MacroEconometricModels.FFTW.fftw_provider == "fftw"

    # Steady-state TrustRegion default uses explicit OpenBLAS column-pivoted QRFactorization
    # (never MKLLUFactorization; works on both square Dogleg and rectangular 2n×n MoreTrustRegion)
    spec_rbc = @model DSGEMod231 begin
        @parameters α = 0.36 β = 0.99 δ = 0.025 ρ = 0.95
        @variables y, c, k, a
        @shocks ε
        @equations begin
            y[t] = exp(a[t]) * k[t-1]^α
            c[t] + k[t] - (1 - δ) * k[t-1] = y[t]
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            a[t] = ρ * a[t-1] + ε[t]
        end
    end
    ss_spec = compute_steady_state(spec_rbc)
    @test all(isfinite.(ss_spec.values))
    @test ss_spec.values[3] > 0.0

    # 1-equation nonlinear steady state (exercises 2×1 augmented system under LinearSolve v5+)
    spec_1d = @model DSGEMod232 begin
        @parameters ρ = 0.8
        @variables x
        @shocks ε
        @equations begin
            x[t] = ρ * x[t-1] + ε[t]
        end
    end
    ss_1d = compute_steady_state(spec_1d)
    @test abs(ss_1d.values[1]) < 1e-8
end

# NOTE: JuMP/Ipopt and PATHSolver weakdep-extension testsets were moved to
# test/ext/test_constrained_ext.jl (issue #309/T210) so the ~1-3 min weakdep
# cold-load is paid once in a dedicated Extensions group rather than twice.

end # DSGE Constraint Types

@testset "constraints.jl: VariableBound construction and edge cases" begin
    # Lower bound only
    vb1 = variable_bound(:i, lower=0.0)
    @test vb1.var_name == :i
    @test vb1.lower == 0.0
    @test vb1.upper === nothing

    # Upper bound only
    vb2 = variable_bound(:h, upper=1.0)
    @test vb2.var_name == :h
    @test vb2.lower === nothing
    @test vb2.upper == 1.0

    # Both bounds
    vb3 = variable_bound(:h, lower=0.0, upper=1.0)
    @test vb3.lower == 0.0
    @test vb3.upper == 1.0

    # Error: no bounds
    @test_throws ArgumentError variable_bound(:x)

    # Error: lower > upper
    @test_throws ArgumentError variable_bound(:x, lower=2.0, upper=1.0)

    # sprint should work (even if no custom show, uses default)
    s = sprint(show, vb1)
    @test !isempty(s)
end

@testset "constraints.jl: NonlinearConstraint" begin
    nc = nonlinear_constraint((y, yl, yle, e, theta) -> y[1] - 0.8 * y[2]; label="collateral")
    @test nc.label == "collateral"
    @test nc.fn([1.0, 1.0], [0.0], [0.0], [0.0], Dict()) ≈ 0.2

    # Default label
    nc2 = nonlinear_constraint((y, yl, yle, e, theta) -> y[1])
    @test nc2.label == "constraint"

    # sprint should work
    s = sprint(show, nc)
    @test !isempty(s)
end

@testset "constraints.jl: _validate_constraints" begin
    spec = @model testdsgecoverage4 begin
        @parameters rho = 0.5
        @variables y, k
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            k[t] = y[t]
        end
    end

    spec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)

    # Valid variable bound
    vb = variable_bound(:y, lower=0.0)
    MacroEconometricModels._validate_constraints(spec, [vb])

    # Invalid variable name
    vb_bad = variable_bound(:z, lower=0.0)
    @test_throws ArgumentError MacroEconometricModels._validate_constraints(spec, [vb_bad])

    # Valid nonlinear constraint
    nc = nonlinear_constraint((y, yl, yle, e, theta) -> y[1] - 0.5; label="test")
    MacroEconometricModels._validate_constraints(spec, [nc])
end

@testset "constraints.jl: _select_solver" begin
    # With override
    @test MacroEconometricModels._select_solver([], :ipopt) == :ipopt
    @test MacroEconometricModels._select_solver([], :path) == :path

    # Without override, no NonlinearConstraint → :native
    vb = variable_bound(:y, lower=0.0)
    result = MacroEconometricModels._select_solver([vb], nothing)
    @test result == :native

    # With NonlinearConstraint -> built-in :madnlp (#930)
    nc = nonlinear_constraint((y, yl, yle, e, theta) -> y[1]; label="test")
    @test MacroEconometricModels._select_solver([nc], nothing) == :madnlp
    @test MacroEconometricModels._select_solver([], :madnlp) == :madnlp
end

@testset "constraints.jl: _extract_bounds" begin
    spec = @model testdsgecoverage5 begin
        @parameters rho = 0.5
        @variables y, k
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            k[t] = y[t]
        end
    end

    spec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)

    vb1 = variable_bound(:y, lower=0.0)
    vb2 = variable_bound(:k, lower=-1.0, upper=2.0)
    lower, upper = MacroEconometricModels._extract_bounds(spec, [vb1, vb2])
    @test lower[1] == 0.0
    @test upper[1] == Inf
    @test lower[2] == -1.0
    @test upper[2] == 2.0
end

@testset "constraints.jl: _check_jump_loaded & _path_available (zero-weakdep core, #1022)" begin
    @test_throws ArgumentError MacroEconometricModels._check_jump_loaded()
    @test MacroEconometricModels._path_available() === false
end
end
