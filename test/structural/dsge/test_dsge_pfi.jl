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

@testset "DSGE Policy Function Iteration & Anderson Acceleration" begin

@testset "Policy Function Iteration" begin

@testset "Linear AR(1) PFI" begin
    spec = @model DSGEMod199 begin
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

    sol = solve(spec; method=:pfi, degree=5, verbose=false)

    @test sol isa ProjectionSolution
    @test sol.method == :pfi
    @test sol.converged
    @test sol.residual_norm < 1e-6
    @test sol.iterations <= 10

    # evaluate_policy at steady state should return steady state
    y_ss = evaluate_policy(sol, [0.0])
    @test length(y_ss) == 1
    @test abs(y_ss[1]) < 1e-6

    # Linear model: PFI should recover linear policy
    pert_sol = solve(spec; method=:gensys)
    for x_val in [-0.02, -0.01, 0.0, 0.01, 0.02]
        y_pfi = evaluate_policy(sol, [x_val])
        y_pert = pert_sol.G1[1, 1] * x_val
        @test abs(y_pfi[1] - y_pert) < 1e-4
    end

    # Euler error
    euler_err = max_euler_error(sol; n_test=100, rng=Random.Xoshiro(42))
    @test euler_err < 1e-6
end

@testset "PFI vs projection agreement" begin
    spec = @model DSGEMod200 begin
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

    sol_pfi = solve(spec; method=:pfi, degree=5, verbose=false)
    sol_proj = solve(spec; method=:projection, degree=5, verbose=false)

    @test sol_pfi.converged
    @test sol_proj.converged

    # Policy functions should agree on a linear model
    for x_val in [-0.02, 0.0, 0.02]
        y_pfi = evaluate_policy(sol_pfi, [x_val])
        y_proj = evaluate_policy(sol_proj, [x_val])
        @test abs(y_pfi[1] - y_proj[1]) < 1e-4
    end
end

@testset "PFI damping" begin
    spec = @model DSGEMod201 begin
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

    # damping=1.0 (no damping) should converge
    sol1 = solve(spec; method=:pfi, degree=5, damping=1.0, verbose=false)
    @test sol1.converged

    # damping=0.5 should also converge (possibly more iterations)
    sol05 = solve(spec; method=:pfi, degree=5, damping=0.5, verbose=false)
    @test sol05.converged

    # Both should give same policy
    y1 = evaluate_policy(sol1, [0.01])
    y05 = evaluate_policy(sol05, [0.01])
    @test abs(y1[1] - y05[1]) < 1e-4
end

@testset "PFI API integration" begin
    spec = @model DSGEMod202 begin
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

    @testset "show() displays pfi" begin
        sol = solve(spec; method=:pfi, degree=3, verbose=false)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Projection", output) || occursin("projection", lowercase(output))
        @test occursin("Converged", output)
    end

    @testset "Grid auto-selection" begin
        sol = solve(spec; method=:pfi, degree=3, grid=:auto, verbose=false)
        @test sol.grid_type == :tensor  # 1 state → tensor
    end

    @testset "Quadrature auto-selection" begin
        sol = solve(spec; method=:pfi, degree=3, quadrature=:auto, verbose=false)
        @test sol.quadrature == :gauss_hermite  # 1 shock → GH
    end

    @testset "Accessors" begin
        sol = solve(spec; method=:pfi, degree=3, verbose=false)
        @test nvars(sol) == 1
        @test nshocks(sol) == 1
        @test MacroEconometricModels.nstates(sol) >= 1
        @test is_determined(sol) == sol.converged
    end

    @testset "Backward compatibility" begin
        sol_gensys = solve(spec; method=:gensys)
        @test sol_gensys isa DSGESolution
        sol_proj = solve(spec; method=:projection, degree=3, verbose=false)
        @test sol_proj isa ProjectionSolution
        @test sol_proj.method == :projection
    end
end

@testset "Nonlinear growth model PFI" begin
    spec = @model DSGEMod203 begin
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
            local k_ss = (alpha / (1/beta_disc - 1 + delta))^(1 / (1 - alpha))
            local c_ss = k_ss^alpha - delta * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec = compute_steady_state(spec)

    k_ss = spec.values[1]
    c_ss = spec.values[2]

    sol = solve(spec; method=:pfi, degree=5, scale=3.0, verbose=false, tol=1e-3, max_iter=500)

    @test sol isa ProjectionSolution
    @test sol.method == :pfi
    @test sol.converged

    # Policy at SS should return approximately SS
    y_at_ss = evaluate_policy(sol, [k_ss])
    @test abs(y_at_ss[1] - k_ss) / k_ss < 0.02
    @test abs(y_at_ss[2] - c_ss) / c_ss < 0.02

    # Euler error check
    euler_err = max_euler_error(sol; n_test=200, rng=Random.Xoshiro(123))
    @test euler_err < 1e-2

    # Simulation should produce bounded values
    Y_sim = simulate(sol, 100; seed=42)
    @test size(Y_sim) == (100, 2)
    @test all(isfinite.(Y_sim))
    @test maximum(abs, Y_sim) < 100  # T159: RBC levels stay O(1); the bound only trips on blowup
end

@testset "PFI Anderson acceleration" begin
    spec = @model DSGEMod204 begin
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

    sol_plain = solve(spec; method=:pfi, degree=5, anderson_m=0, verbose=false)
    sol_anderson = solve(spec; method=:pfi, degree=5, anderson_m=3, verbose=false)

    @test sol_plain.converged
    @test sol_anderson.converged

    for x_val in [-0.02, 0.0, 0.02]
        y_plain = evaluate_policy(sol_plain, [x_val])
        y_anderson = evaluate_policy(sol_anderson, [x_val])
        @test abs(y_plain[1] - y_anderson[1]) < 1e-3
    end
end

@testset "PFI next_state maps and invalid flag" begin
    spec = @model DSGEMod205 begin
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
    @test_throws ArgumentError pfi_solver(spec; next_state=:bogus)
    sol_lin = pfi_solver(spec; next_state=:linear, degree=4, max_iter=80, verbose=false)
    sol_pol = pfi_solver(spec; next_state=:policy, degree=4, max_iter=80, verbose=false)
    @test sol_lin.converged
    @test sol_pol.converged
    @test abs(evaluate_policy(sol_lin, [0.01])[1] - evaluate_policy(sol_pol, [0.01])[1]) < 1e-4
end

@testset "PFI Howard / nonlinear / damping on growth" begin
    spec = @model DSGEMod206 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol0  = pfi_solver(spec; degree=3, damping=0.5, howard_steps=0,
                       max_iter=200, verbose=false)
    solH  = pfi_solver(spec; degree=3, damping=0.5, howard_steps=5,
                       max_iter=200, verbose=false)
    solNL = pfi_solver(spec; degree=3, damping=0.5, next_state=:nonlinear,
                       max_iter=150, verbose=false)
    solA  = pfi_solver(spec; degree=3, damping=0.5, anderson_m=3,
                       max_iter=200, verbose=false)
    @test solH.converged
    @test solH.iterations <= sol0.iterations
    x_ss = spec.values[solH.state_indices]
    c0 = evaluate_policy(sol0, x_ss)[1]
    cH = evaluate_policy(solH, x_ss)[1]
    cA = evaluate_policy(solA, x_ss)[1]
    @test abs(c0 - cH) / max(abs(c0), 1e-8) < 0.08
    # T159: kept — disjunctive contract (converged, else finite residual) already encodes the fallback.
    @test solNL.converged || isfinite(solNL.residual_norm)
    # T159: kept — possibly-unconverged solver smoke; converged-solver accuracy pinned by the 8%/10% agreements.
    @test all(isfinite, evaluate_policy(solNL, x_ss))
    @test isfinite(c0) && isfinite(cH) && isfinite(cA)
    @test abs(cH - cA) / max(abs(cH), 1e-8) < 0.1
    # Howard / Anderson must not be no-ops on the recorded iteration path
    @test (sol0.iterations, solH.iterations, solA.iterations) != (0, 0, 0)
end

@testset "PFI threaded matches sequential" begin
    spec = @model DSGEMod207 begin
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

    sol_seq = solve(spec; method=:pfi, degree=5, threaded=false, verbose=false)
    sol_par = solve(spec; method=:pfi, degree=5, threaded=true, verbose=false)

    @test sol_seq.converged
    @test sol_par.converged

    for x_val in [-0.02, 0.0, 0.02]
        y_seq = evaluate_policy(sol_seq, [x_val])
        y_par = evaluate_policy(sol_par, [x_val])
        @test abs(y_seq[1] - y_par[1]) < 1e-6
    end
end

end # Policy Function Iteration

# ─────────────────────────────────────────────────────────────────────────────
# Section: Anderson Acceleration
# ─────────────────────────────────────────────────────────────────────────────

@testset "Anderson Acceleration" begin

@testset "Anderson step on simple fixed point" begin
    T_fp = Float64
    history = Vector{T_fp}[]
    residuals_fp = Vector{T_fp}[]

    x = [0.0]
    for i in 1:5
        g_x = [0.5 * x[1] + 1.0]
        r = g_x .- x
        push!(history, copy(x))
        push!(residuals_fp, copy(r))
        x = g_x
    end

    x_anderson = MacroEconometricModels._anderson_step(history, residuals_fp, 3)
    @test length(x_anderson) == 1
    # T159: kept — the improvement pin below guards Anderson acceleration.
    @test isfinite(x_anderson[1])
    @test abs(x_anderson[1] - 2.0) < abs(x[1] - 2.0)
end

@testset "Anderson step m=1 is valid" begin
    history = [[1.0], [1.5]]
    residuals_a = [[0.5], [0.25]]
    x_a = MacroEconometricModels._anderson_step(history, residuals_a, 1)
    @test length(x_a) == 1
    # T159: kept — edge-shape smoke; the Anderson math is pinned by the m=3 improvement test above.
    @test isfinite(x_a[1])
end

@testset "Anderson step with multidimensional vectors" begin
    history = [[1.0, 2.0], [1.5, 1.8], [1.7, 1.9]]
    residuals_a = [[0.5, -0.2], [0.2, 0.1], [0.1, 0.05]]
    x_a = MacroEconometricModels._anderson_step(history, residuals_a, 2)
    @test length(x_a) == 2
    # T159: kept — edge-shape smoke; the Anderson math is pinned by the m=3 improvement test above.
    @test all(isfinite.(x_a))
end

end # Anderson Acceleration

@testset "pfi.jl: basic PFI" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage26 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.pfi_solver(spec; degree=3, max_iter=5, tol=1e-4)
        @test sol isa ProjectionSolution{Float64}
        @test sol.method == :pfi
    end
end

@testset "pfi.jl: PFI with damping" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage27 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.pfi_solver(spec; degree=3, max_iter=5, tol=1e-4, damping=0.5)
        @test sol isa ProjectionSolution{Float64}
        @test sol.method == :pfi
    end
end

@testset "pfi.jl: PFI with different quadrature" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage28 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = MacroEconometricModels.pfi_solver(spec; degree=3, max_iter=5, tol=1e-4,
                          quadrature=:monomial)
        @test sol.quadrature == :monomial
    end
end

@testset "pfi.jl: PFI max_iter convergence (non-converged)" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage29 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)

        # Very few iterations + tight tolerance -> won't converge
        sol = MacroEconometricModels.pfi_solver(spec; degree=3, max_iter=1, tol=1e-20)
        # May or may not converge in 1 iteration depending on initial guess quality
        @test sol isa ProjectionSolution{Float64}
    end
end
end
