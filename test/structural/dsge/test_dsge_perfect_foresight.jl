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

const AR1_SPEC = @model DSGEMod1 begin
    @parameters ρ = 0.9 σ = 1.0
    @variables y
    @shocks ε
    @equations begin
        y[t] = ρ * y[t-1] + σ * ε[t]
    end
end
const AR1_SPEC_SS = compute_steady_state(AR1_SPEC)
const AR1_SOL = solve(AR1_SPEC_SS)  # default gensys DSGESolution{Float64}
const AR1_SPEC_SIGMA_LOW = @model DSGEMod2 begin
    @parameters ρ = 0.9 σ = 0.01
    @variables y
    @shocks ε
    @equations begin
        y[t] = ρ * y[t-1] + σ * ε[t]
    end
end

@testset "DSGE Perfect Foresight, Simulate, IRF/FEVD Bridges & Workflows" begin

@testset "Perfect foresight: AR(1) impulse" begin
    spec = @model DSGEMod57 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    T_periods = 50
    shocks = zeros(T_periods, 1)
    shocks[1, 1] = 1.0  # unit shock at t=1
    pf = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks)
    @test pf isa PerfectForesightPath{Float64}
    @test pf.converged
    @test size(pf.path) == (T_periods, 1)
    # y_1 = 0.9*0 + 1.0*1.0 = 1.0
    @test pf.deviations[1, 1] ≈ 1.0 atol=0.1
    # y_2 = 0.9*1.0 = 0.9
    @test pf.deviations[2, 1] ≈ 0.9 atol=0.1
    # Converges to SS
    @test abs(pf.deviations[end, 1]) < 0.01
end

@testset "Perfect foresight: zero shocks = steady state" begin
    spec = @model DSGEMod58 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    T_periods = 20
    pf = solve(spec; method=:perfect_foresight, n_periods=T_periods)
    @test pf.converged
    # With no shocks, path should stay at steady state
    @test all(abs.(pf.deviations) .< 1e-6)
end

@testset "Perfect foresight: multi-variable" begin
    spec = @model DSGEMod59 begin
        @parameters ρ = 0.8 σ_y = 1.0 σ_k = 0.5
        @variables y, k
        @shocks ε_y, ε_k
        @equations begin
            y[t] = ρ * y[t-1] + σ_y * ε_y[t]
            k[t] = 0.5 * y[t] + σ_k * ε_k[t]
        end
    end
    spec = compute_steady_state(spec)
    T_periods = 30
    shocks = zeros(T_periods, 2)
    shocks[1, 1] = 1.0  # shock to y only
    pf = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks)
    @test pf isa PerfectForesightPath{Float64}
    @test pf.converged
    @test size(pf.path) == (T_periods, 2)
    @test size(pf.deviations) == (T_periods, 2)
    # y responds, k responds through y
    @test abs(pf.deviations[1, 1]) > 0.5
    @test abs(pf.deviations[1, 2]) > 0.1  # k = 0.5*y
end

@testset "Perfect foresight: convergence diagnostics" begin
    spec = @model DSGEMod60 begin
        @parameters ρ = 0.5 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    shocks = zeros(20, 1)
    shocks[1, 1] = 1.0
    pf = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks)
    @test pf.converged
    @test pf.iterations >= 1
    @test pf.iterations <= 100
end

@testset "Perfect foresight: persistent shocks" begin
    spec = @model DSGEMod61 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    T_periods = 40
    shocks = zeros(T_periods, 1)
    shocks[1:5, 1] .= 1.0  # sustained shock for 5 periods
    pf = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks)
    @test pf.converged
    # After persistent shocks, deviation should be larger than single-period
    @test abs(pf.deviations[5, 1]) > abs(pf.deviations[1, 1]) * 0.5
end

@testset "Perfect foresight: requires steady state" begin
    spec = @model DSGEMod62 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    # solve() auto-computes SS, so this should work
    pf = solve(spec; method=:perfect_foresight, n_periods=10)
    @test pf isa PerfectForesightPath{Float64}
    @test pf.converged
end

@testset "Perfect foresight: show method" begin
    spec = @model DSGEMod63 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    pf = solve(spec; method=:perfect_foresight, n_periods=10)
    io = IOBuffer()
    show(io, pf)
    s = String(take!(io))
    @test occursin("Perfect Foresight Path", s)
    @test occursin("Converged", s)
end

@testset "Perfect foresight: native damped Newton solver (#987)" begin
    spec = @model DSGEMod64 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    shocks = zeros(30, 1)
    shocks[1, 1] = 1.0
    pf = solve(spec; method=:perfect_foresight, n_periods=30, shock_path=shocks,
               solver=:native)
    @test pf isa PerfectForesightPath{Float64}
    @test pf.converged
    @test pf.deviations[1, 1] ≈ 1.0 atol=0.1
    if !MacroEconometricModels._nonlinearsolve_available()
        @test_throws ArgumentError solve(spec; method=:perfect_foresight, n_periods=10,
            shock_path=zeros(10, 1), solver=:nonlinearsolve)
    end
end

@testset "Perfect foresight: NonlinearSolve box-constrained (non-binding)" begin
    spec = @model DSGEMod65 begin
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
    shocks[1, 1] = -1.0
    # Non-binding lower bound: unconstrained path stays above -5
    pf = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks,
               constraints=[variable_bound(:y, lower=-5.0)])
    @test pf isa PerfectForesightPath
    @test pf.converged
    @test all(pf.path[:, 1] .>= -5.0 - 1e-4)
    # Matches unconstrained
    pf_unc = solve(spec; method=:perfect_foresight, n_periods=20, shock_path=shocks)
    @test maximum(abs.(pf.path .- pf_unc.path)) < 1e-6
end

@testset "Perfect foresight: box-constrained binding (escalation)" begin
    _suppress_warnings() do
    spec = @model DSGEMod66 begin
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
    # Binding: unconstrained goes below 0; without JuMP loaded, returns unconstrained
    # When JuMP is loaded, auto-escalates to Ipopt/PATH
    pf = solve(spec; method=:perfect_foresight, n_periods=30, shock_path=shocks,
               constraints=[variable_bound(:y, lower=0.0)])
    @test pf isa PerfectForesightPath
    @test pf.converged  # unconstrained solve converges
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 8: Simulation & IRF/FEVD Bridge
# ─────────────────────────────────────────────────────────────────────────────

@testset "Simulate: stochastic" begin
    spec = AR1_SPEC_SIGMA_LOW
    sol = solve(spec)
    sim = simulate(sol, 200; seed=42)
    @test size(sim) == (200, 1)
    @test std(sim[:, 1]) > 0  # not all zeros
    @test std(sim[:, 1]) < 1  # bounded
end

@testset "Simulate: deterministic (given shocks)" begin
    sol = AR1_SOL
    shocks = zeros(10, 1)
    shocks[1, 1] = 1.0
    sim = simulate(sol, 10; shock_draws=shocks)
    @test sim[1, 1] ≈ 1.0 atol=1e-4
    @test sim[2, 1] ≈ 0.9 atol=1e-4
end

@testset "IRF bridge to ImpulseResponse" begin
    sol = AR1_SOL
    irf_result = irf(sol, 20)
    @test irf_result isa ImpulseResponse{Float64}
    @test irf_result.horizon == 20
    @test irf_result.values[1, 1, 1] ≈ 1.0 atol=1e-4  # impact
    @test irf_result.values[2, 1, 1] ≈ 0.9 atol=1e-4  # h=2
    @test length(irf_result.variables) == 1
    @test length(irf_result.shocks) == 1
end

@testset "FEVD bridge to FEVD type" begin
    sol = AR1_SOL
    fevd_result = fevd(sol, 20)
    @test fevd_result isa FEVD{Float64}
    # Single shock -> 100% variance explained at all horizons
    for h in 1:20
        @test fevd_result.proportions[1, 1, h] ≈ 1.0 atol=1e-6
    end
end

@testset "FEVD with n_endog > n_shocks" begin
    # 2 endogenous variables, 1 shock — tests non-square FEVD
    spec = @model DSGEMod67 begin
        @parameters ρ = 0.8 α = 0.5
        @variables y, c
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
            c[t] = α * y[t]
        end
    end
    sol = solve(spec)
    @test nvars(sol) == 2
    @test nshocks(sol) == 1

    # IRF shape: (horizon, n_endog, n_exog)
    irf_result = irf(sol, 10)
    @test size(irf_result.values) == (10, 2, 1)

    # FEVD should not error with non-square dimensions
    fevd_result = fevd(sol, 10)
    @test fevd_result isa FEVD{Float64}
    @test size(fevd_result.proportions) == (2, 1, 10)
    # Single shock → 100% variance for both variables
    for h in 1:10, i in 1:2
        @test fevd_result.proportions[i, 1, h] ≈ 1.0 atol=1e-6
    end

    # Simulate also works
    sim = simulate(sol, 50; seed=42)
    @test size(sim) == (50, 2)
end

@testset "plot_result works with DSGE IRF" begin
    spec = @model DSGEMod68 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    sol = solve(spec)
    irf_result = irf(sol, 20)
    p = plot_result(irf_result)
    @test p isa PlotOutput
end


@testset "Full workflow: specify → solve → analyze" begin
    spec = AR1_SPEC_SIGMA_LOW

    # Solve
    sol = solve(spec)
    @test is_determined(sol)

    # IRF
    irf_result = irf(sol, 40)
    @test irf_result isa ImpulseResponse
    @test irf_result.values[1, 1, 1] ≈ 0.01 atol=1e-3

    # FEVD
    fevd_result = fevd(sol, 40)
    @test fevd_result isa FEVD

    # Simulate
    sim = simulate(sol, 200; seed=42)
    @test size(sim) == (200, 1)

    # Plot (smoke test)
    p = plot_result(irf_result)
    @test p isa PlotOutput

    # Display
    io = IOBuffer()
    show(io, sol)
    @test occursin("DSGE Solution", String(take!(io)))
end

@testset "Full workflow: forward-looking model" begin
    spec = @model DSGEMod76 begin
        @parameters β = 0.5 σ = 1.0
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + σ * ε[t]
        end
    end

    # Solve with both methods
    sol_g = solve(spec; method=:gensys)
    sol_bk = solve(spec; method=:blanchard_kahn)
    @test is_determined(sol_g)
    # Companion-QZ BK agrees with gensys on the determinate solution.
    @test is_determined(sol_bk)
    @test sol_g.G1 ≈ sol_bk.G1 atol=1e-4
    @test sol_g.impact ≈ sol_bk.impact atol=1e-4

    # IRF and simulation
    irf_result = irf(sol_g, 20)
    @test irf_result isa ImpulseResponse
    sim = simulate(sol_g, 100)
    @test size(sim) == (100, 1)
end

@testset "Full workflow: perfect foresight" begin
    spec = AR1_SPEC
    shocks = zeros(50, 1)
    shocks[1, 1] = 1.0
    pf = solve(spec; method=:perfect_foresight, n_periods=50, shock_path=shocks)
    @test pf isa PerfectForesightPath
    @test pf.converged
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 11: refs() for DSGE
# ─────────────────────────────────────────────────────────────────────────────

@testset "refs() for DSGE" begin
    spec = @model DSGEMod77 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    sol = solve(spec)

    # refs for DSGESolution
    r = sprint(io -> refs(io, sol))
    @test occursin("Sims", r)
    @test occursin("Blanchard", r)

    # refs for DSGESpec
    r_spec = sprint(io -> refs(io, spec))
    @test occursin("Sims", r_spec)

    # Symbol dispatch
    r_sym = sprint(io -> refs(io, :gensys))
    @test occursin("Sims", r_sym)
    r_bk = sprint(io -> refs(io, :blanchard_kahn))
    @test occursin("Blanchard", r_bk)

    # BibTeX format
    r_bib = sprint(io -> refs(io, sol; format=:bibtex))
    @test occursin("@article{sims2002", r_bib)

    # Symbol dispatch for solver methods
    r_klein = sprint(io -> refs(io, :klein))
    @test occursin("Klein", r_klein)
    @test occursin("2000", r_klein)
    r_pert = sprint(io -> refs(io, :perturbation_solver))
    @test occursin("Schmitt", r_pert)
    @test occursin("Kim", r_pert)
    r_coll = sprint(io -> refs(io, :collocation_solver))
    @test occursin("Judd", r_coll)
    r_pfi = sprint(io -> refs(io, :pfi_solver))
    @test occursin("Coleman", r_pfi)
    @test occursin("Judd", r_pfi)

    # LinearDSGE refs
    spec_ss = compute_steady_state(spec)
    lin = linearize(spec_ss)
    r_lin = sprint(io -> refs(io, lin))
    @test occursin("Sims", r_lin)

    # DSGEEstimation includes Smets-Wouters
    r_est = sprint(io -> refs(io, :irf_matching))
    @test occursin("Christiano", r_est)
end

end
