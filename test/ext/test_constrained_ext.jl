# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Constrained-DSGE weakdep extension tests (JuMP/Ipopt + PATHSolver + NonlinearSolve).

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
using StatsAPI

Random.seed!(9006)

const _suppress_warnings = MacroEconometricModels._suppress_warnings

# JuMP + Ipopt availability (single consolidated guard)
_jump_available = try
    @eval import JuMP
    @eval import Ipopt
    true
catch
    false
end

# PATHSolver availability (single consolidated guard — needs JuMP + PATHSolver)
_path_available = try
    @eval import JuMP
    @eval import PATHSolver
    true
catch
    false
end

# NonlinearSolve availability (optional weakdep extension #987)
_nlsolve_available = try
    @eval import NonlinearSolve
    true
catch
    false
end

function _ext_ar1(σ_val::Float64=0.01)
    econ = @model ConstrainedExtAR1 linear=true begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
    end
    return σ_val == 0.01 ? econ : update_params(econ, :σ => σ_val)
end

@testset "Constrained Extensions (JuMP/Ipopt/PATH)" begin

if _jump_available

@testset "Constrained Steady State (JuMP)" begin
    _suppress_warnings() do
    econ = _ext_ar1(0.01)
    ss_unc = steady_state(econ)

    # Non-binding: SS is 0, lower=-1 doesn't bind (explicit Ipopt for JuMP test)
    ss_c = steady_state(econ; constraints=[variable_bound(:y, lower=-1.0)], solver=:ipopt)
    @test abs(ss_c.values[1]) < 0.01

    # Growth model with positivity constraints (non-binding at true SS)
    econ2 = @model ConstrainedExtGrowth begin
        @parameters alpha = 0.36 beta_disc = 0.99 delta = 0.025 gamma = 2.0 sigma_e = 0.01
        @variables k, c
        @shocks epsilon
        @equations begin
            c[t]^(-gamma) - beta_disc * 𝔼[c[t + 1]^(-gamma)] * (alpha * k[t]^(alpha - 1) + 1 - delta) = 0
            k[t] - k[t - 1]^alpha - (1 - delta) * k[t - 1] + c[t] - sigma_e * epsilon[t] = 0
        end
        @steady_state begin
            k = (alpha / (1 / beta_disc - 1 + delta))^(1 / (1 - alpha))
            c = k^alpha - delta * k
        end
    end
    ss2 = steady_state(econ2)
    k_ss = ss2.values[1]
    c_ss = ss2.values[2]

    ss2_c = steady_state(econ2;
        constraints=[variable_bound(:k, lower=0.1), variable_bound(:c, lower=0.1)], solver=:ipopt)
    @test abs(ss2_c.values[1] - k_ss) / k_ss < 0.05
    @test abs(ss2_c.values[2] - c_ss) / c_ss < 0.05
    end # _suppress_warnings
end

@testset "Constrained Perfect Foresight (JuMP)" begin
    _suppress_warnings() do
    econ = _ext_ar1(1.0)
    ss = steady_state(econ)

    shocks = zeros(20, 1)
    shocks[1, 1] = -1.0

    pf_unc = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks)
    @test pf_unc.converged

    pf_con = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks,
                   constraints=[variable_bound(:y, lower=-5.0)], solver=:ipopt)
    @test pf_con isa PerfectForesightPath
    @test pf_con.converged
    @test all(pf_con.path[:, 1] .>= -5.0 - 1e-4)
    @test size(pf_con.path) == (20, 1)
    @test maximum(abs.(pf_con.path .- pf_unc.path)) < 0.01
    @test abs(pf_con.path[end, 1]) < 0.5

    shocks2 = zeros(20, 1)
    shocks2[1, 1] = 2.0
    pf_upper = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks2,
                     constraints=[variable_bound(:y, upper=5.0)], solver=:ipopt)
    @test pf_upper isa PerfectForesightPath
    @test pf_upper.converged
    @test all(pf_upper.path[:, 1] .<= 5.0 + 1e-4)
    end # _suppress_warnings
end

@testset "Binding Steady-State Constraint (JuMP)" begin
    _suppress_warnings() do
    econ = _ext_ar1(0.01)
    ss = steady_state(econ)
    @test abs(ss.values[1]) < 1e-8

    ss_bound = steady_state(econ; constraints=[variable_bound(:y, lower=0.5)], solver=:ipopt)
    @test ss_bound.values[1] ≈ 0.5 atol=0.01

    shocks = zeros(10, 1)
    shocks[1, 1] = -3.0
    pf = solve(ss; method=:perfect_foresight, T_periods=10, shock_path=shocks,
               constraints=[variable_bound(:y, lower=0.0)], solver=:ipopt)
    @test pf isa PerfectForesightPath
    @test !pf.converged
    end # _suppress_warnings
end

@testset "NonlinearConstraint Integration (JuMP)" begin
    _suppress_warnings() do
    econ = _ext_ar1(0.01)
    ss = steady_state(econ)

    nlc_nb = nonlinear_constraint(
        (y, y_lag, y_lead, e, theta) -> y[1] - 1.5;
        label="cap_y"
    )
    ss_c = steady_state(econ; constraints=[nlc_nb], solver=:ipopt)
    ss_c_mad = steady_state(econ; constraints=[nlc_nb])
    @test abs(ss_c.values[1]) < 0.01
    @test abs(ss_c_mad.values[1]) < 0.01
    @test ss_c_mad.values ≈ ss_c.values atol=1e-4

    nlc_bind = nonlinear_constraint(
        (y, y_lag, y_lead, e, theta) -> -(y[1] - 0.3);
        label="floor_y"
    )
    ss_floor = steady_state(econ; constraints=[nlc_bind], solver=:ipopt)
    ss_floor_mad = steady_state(econ; constraints=[nlc_bind])
    @test ss_floor.values[1] ≈ 0.3 atol=0.01
    @test ss_floor_mad.values[1] ≈ 0.3 atol=0.01
    @test ss_floor_mad.values ≈ ss_floor.values atol=1e-4

    shocks = zeros(20, 1)
    shocks[1, 1] = 1.0
    pf = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks,
               constraints=[nlc_nb], solver=:ipopt)
    pf_mad = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks,
                   constraints=[nlc_nb])
    @test pf isa PerfectForesightPath
    @test pf.converged
    @test pf_mad.converged
    @test all(pf.path[:, 1] .<= 1.5 + 1e-3)
    @test maximum(abs.(pf_mad.path .- pf.path)) < 1e-4
    end # _suppress_warnings
end

@testset "JuMP Extension coverage" begin
    @testset "Constrained SS with initial_guess kwarg" begin
        _suppress_warnings() do
            econ = _ext_ar1(0.01)
            ss_c = steady_state(econ;
                constraints=[variable_bound(:y, lower=-1.0)],
                initial_guess=[0.5])
            @test abs(ss_c.values[1]) < 0.1
        end
    end

    @testset "Constrained SS with only upper bound" begin
        _suppress_warnings() do
            econ = _ext_ar1(0.01)
            ss_c = steady_state(econ; constraints=[variable_bound(:y, upper=1.0)])
            @test ss_c.values[1] <= 1.0 + 1e-4
        end
    end

    @testset "Constrained PF with both bounds and NL constraint" begin
        _suppress_warnings() do
            econ = _ext_ar1(1.0)
            ss = steady_state(econ)
            shocks = zeros(10, 1)
            shocks[1, 1] = 2.0
            nlc = nonlinear_constraint(
                (y, y_lag, y_lead, e, theta) -> y[1] - 5.0;
                label="cap_y")
            pf = solve(ss; method=:perfect_foresight, T_periods=10,
                       shock_path=shocks,
                       constraints=[variable_bound(:y, lower=-1.0), nlc])
            @test pf isa PerfectForesightPath
            @test size(pf.path) == (10, 1)
        end
    end

    @testset "Constrained PF with upper-only variable bound" begin
        _suppress_warnings() do
            econ = _ext_ar1(1.0)
            ss = steady_state(econ)
            shocks = zeros(15, 1)
            shocks[1, 1] = 3.0
            pf = solve(ss; method=:perfect_foresight, T_periods=15,
                       shock_path=shocks,
                       constraints=[variable_bound(:y, upper=5.0)])
            @test pf isa PerfectForesightPath
            @test pf.converged
            @test all(pf.path[:, 1] .<= 5.0 + 1e-4)
        end
    end
end

end # _jump_available

if _path_available

@testset "MCP Steady State (PATH)" begin
    _suppress_warnings() do
    econ = _ext_ar1(0.01)
    ss_mcp = steady_state(econ; constraints=[variable_bound(:y, lower=-1.0)], solver=:path)
    @test abs(ss_mcp.values[1]) < 0.01

    ss_bind = steady_state(econ; constraints=[variable_bound(:y, lower=0.5)], solver=:path)
    @test ss_bind.values[1] ≈ 0.5 atol=0.01

    ss_upper = steady_state(econ; constraints=[variable_bound(:y, upper=-0.5)], solver=:path)
    @test ss_upper.values[1] ≈ -0.5 atol=0.01

    econ2 = @model ConstrainedExt2Var linear=true begin
        @parameters ρ1 = 0.9 ρ2 = 0.9 σ1 = 0.01 σ2 = 0.01
        @variables y1, y2
        @shocks ε1, ε2
        @equations begin
            y1[t] = ρ1 * y1[t - 1] + σ1 * ε1[t]
            y2[t] = ρ2 * y2[t - 1] + σ2 * ε2[t]
        end
    end
    ss2_mcp = steady_state(econ2;
        constraints=[variable_bound(:y1, lower=0.3), variable_bound(:y2, lower=-1.0)],
        solver=:path)
    @test ss2_mcp.values[1] ≈ 0.3 atol=0.01
    @test abs(ss2_mcp.values[2]) < 0.01
    end # _suppress_warnings
end

@testset "MCP Perfect Foresight (PATH)" begin
    _suppress_warnings() do
    econ = _ext_ar1(1.0)
    ss = steady_state(econ)

    shocks = zeros(20, 1)
    shocks[1, 1] = -1.0
    pf_unc = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks)
    pf_mcp = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks,
                   constraints=[variable_bound(:y, lower=-5.0)], solver=:path)
    @test pf_mcp isa PerfectForesightPath
    @test pf_mcp.converged
    @test maximum(abs.(pf_mcp.path .- pf_unc.path)) < 0.1

    shocks_big = zeros(30, 1)
    shocks_big[1, 1] = -3.0
    pf_unc2 = solve(ss; method=:perfect_foresight, T_periods=30, shock_path=shocks_big)
    @test minimum(pf_unc2.path[:, 1]) < -0.5

    pf_zlb = solve(ss; method=:perfect_foresight, T_periods=30, shock_path=shocks_big,
                   constraints=[variable_bound(:y, lower=0.0)], solver=:path)
    @test pf_zlb isa PerfectForesightPath
    @test pf_zlb.converged
    @test all(pf_zlb.path[:, 1] .>= -1e-6)
    @test pf_zlb.path[1, 1] ≈ 0.0 atol=1e-3
    @test size(pf_zlb.path) == (30, 1)
    @test abs(pf_zlb.path[end, 1]) < 0.5

    shocks_pos = zeros(20, 1)
    shocks_pos[1, 1] = 3.0
    pf_cap = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks_pos,
                   constraints=[variable_bound(:y, upper=0.5)], solver=:path)
    @test pf_cap isa PerfectForesightPath
    @test pf_cap.converged
    @test all(pf_cap.path[:, 1] .<= 0.5 + 1e-4)
    end # _suppress_warnings
end

@testset "Auto-detection defaults to :native (#987)" begin
    bounds_only = [variable_bound(:y, lower=0.0)]
    @test MacroEconometricModels._select_solver(bounds_only, nothing) == :native
    @test MacroEconometricModels._select_solver(bounds_only, :path) == :path
end

@testset "PATH rejects NonlinearConstraint" begin
    econ = _ext_ar1(0.01)
    ss = steady_state(econ)

    mixed = [variable_bound(:y, lower=0.0),
             nonlinear_constraint((y, yl, yld, e, th) -> y[1] - 1.0; label="cap")]
    @test_throws ArgumentError steady_state(econ; constraints=mixed, solver=:path)

    shocks = zeros(10, 1)
    @test_throws ArgumentError solve(ss; method=:perfect_foresight,
        T_periods=10, shock_path=shocks, constraints=mixed, solver=:path)
end

@testset "PATH Extension coverage" begin
    @testset "MCP SS with initial_guess kwarg" begin
        _suppress_warnings() do
            econ = _ext_ar1(0.01)
            ss_c = steady_state(econ;
                constraints=[variable_bound(:y, lower=-1.0)],
                solver=:path, initial_guess=[0.2])
            @test abs(ss_c.values[1]) < 0.1
        end
    end

    @testset "MCP SS with upper-only bound" begin
        _suppress_warnings() do
            econ = _ext_ar1(0.01)
            ss_c = steady_state(econ;
                constraints=[variable_bound(:y, upper=1.0)], solver=:path)
            @test ss_c.values[1] <= 1.0 + 1e-4
        end
    end

    @testset "MCP PF single-period (t==1 && t==T_periods)" begin
        _suppress_warnings() do
            econ = _ext_ar1(1.0)
            ss = steady_state(econ)
            shocks = zeros(1, 1)
            shocks[1, 1] = 0.5
            pf = solve(ss; method=:perfect_foresight, T_periods=1,
                       shock_path=shocks,
                       constraints=[variable_bound(:y, lower=-5.0)],
                       solver=:path)
            @test pf isa PerfectForesightPath
            @test size(pf.path) == (1, 1)
        end
    end

    @testset "MCP PF with upper bound" begin
        _suppress_warnings() do
            econ = _ext_ar1(1.0)
            ss = steady_state(econ)
            shocks = zeros(10, 1)
            shocks[1, 1] = 3.0
            pf = solve(ss; method=:perfect_foresight, T_periods=10,
                       shock_path=shocks,
                       constraints=[variable_bound(:y, upper=0.5)],
                       solver=:path)
            @test pf isa PerfectForesightPath
            @test pf.converged
            @test all(pf.path[:, 1] .<= 0.5 + 1e-4)
        end
    end
end

end # _path_available

if _nlsolve_available

@testset "NonlinearSolve Extension (#987)" begin
    @test MacroEconometricModels._nonlinearsolve_available()

    @testset "Steady state: NonlinearSolve algorithm kwarg & solver=:nonlinearsolve" begin
        econ = _ext_ar1(0.01)
        ss_nat = steady_state(econ)
        ss_alg = steady_state(econ; algorithm=NonlinearSolve.NewtonRaphson())
        ss_sym = steady_state(econ; solver=:nonlinearsolve)
        @test ss_alg.values[1] ≈ 0.0 atol=1e-6
        @test ss_sym.values[1] ≈ ss_nat.values[1] atol=1e-6
    end

    @testset "Perfect foresight: NonlinearSolve algorithm kwarg & solver=:nonlinearsolve" begin
        econ = _ext_ar1(1.0)
        ss = steady_state(econ)
        shocks = zeros(30, 1)
        shocks[1, 1] = 1.0
        pf_alg = solve(ss; method=:perfect_foresight, T_periods=30, shock_path=shocks,
                       algorithm=NonlinearSolve.NewtonRaphson())
        pf_sym = solve(ss; method=:perfect_foresight, T_periods=30, shock_path=shocks,
                       solver=:nonlinearsolve)
        @test pf_alg isa PerfectForesightPath{Float64}
        @test pf_alg.converged
        @test pf_alg.deviations[1, 1] ≈ 1.0 atol=1e-8
        @test pf_sym.converged
        @test pf_sym.deviations[1, 1] ≈ 1.0 atol=1e-8
    end

    @testset "SS & PF escalation with explicit solver=:nonlinearsolve" begin
        _suppress_warnings() do
            econ = _ext_ar1(1.0)
            ss = steady_state(econ)
            ss_c = steady_state(econ;
                constraints=[variable_bound(:y, lower=0.5)], solver=:nonlinearsolve)
            @test ss_c.values[1] >= 0.5 - 1e-3

            shocks = zeros(20, 1)
            shocks[1, 1] = -3.0
            pf = solve(ss; method=:perfect_foresight, T_periods=20, shock_path=shocks,
                       constraints=[variable_bound(:y, lower=0.0)], solver=:nonlinearsolve)
            @test pf.converged
            @test all(pf.path[:, 1] .>= -1e-4)
        end
    end
end

end # _nlsolve_available

end # Constrained Extensions
