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

@testset "DSGE OccBin IRFs, Diagnostics & Plotting" begin

@testset "OccBin: refs()" begin
    _suppress_warnings() do
    spec = @model DSGEMod107 begin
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
    shock_path = zeros(20, 1)
    shock_path[1, 1] = -1.0
    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)

    r = sprint(io -> refs(io, sol))
    @test occursin("Guerrieri", r)
    @test occursin("Iacoviello", r)
    @test occursin("2015", r)

    # Symbol dispatch
    r2 = sprint(io -> refs(io, :occbin))
    @test occursin("Guerrieri", r2)
    end # _suppress_warnings
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 20: OccBin IRF
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: occbin_irf one-constraint" begin
    _suppress_warnings() do
    spec = @model DSGEMod108 begin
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

    # Large negative shock triggers ZLB
    oirf = occbin_irf(spec, constraint, 1, 30; shock_size=-2.0)
    @test isa(oirf, OccBinIRF{Float64})
    @test size(oirf.linear, 1) == 30
    @test size(oirf.piecewise, 1) == 30
    @test oirf.shock_name == "e"

    # Linear should go negative for i, piecewise should be clamped
    i_idx = 2
    @test minimum(oirf.linear[:, i_idx]) < 0.0
    @test minimum(oirf.piecewise[:, i_idx]) >= -1e-8

    # Some binding periods
    @test sum(oirf.regime_history) > 0
    end
end

@testset "OccBin: occbin_irf no-binding" begin
    _suppress_warnings() do
    spec = @model DSGEMod109 begin
        @parameters rho = 0.5 phi = 1.0
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(i[t] >= -100.0), spec)

    oirf = occbin_irf(spec, constraint, 1, 20; shock_size=0.5)
    @test oirf.linear ≈ oirf.piecewise atol=1e-10
    @test sum(oirf.regime_history) == 0
    end
end

@testset "OccBin: occbin_irf two-constraint" begin
    _suppress_warnings() do
    spec = @model DSGEMod110 begin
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

    oirf = occbin_irf(spec, c1, c2, 1, 30; shock_size=-3.0)
    @test isa(oirf, OccBinIRF{Float64})
    @test size(oirf.regime_history, 2) == 2
    @test oirf.shock_name == "e"
    end
end

@testset "OccBin: occbin_irf invalid shock_idx" begin
    spec = @model DSGEMod111 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    constraint = parse_constraint(:(y[t] >= -10.0), spec)

    @test_throws ArgumentError occbin_irf(spec, constraint, 0, 20)
    @test_throws ArgumentError occbin_irf(spec, constraint, 2, 20)
end

@testset "OccBin: occbin_irf show" begin
    _suppress_warnings() do
    spec = @model DSGEMod112 begin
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
    oirf = occbin_irf(spec, constraint, 1, 20; shock_size=-2.0)

    io = IOBuffer()
    show(io, oirf)
    output = String(take!(io))
    @test occursin("OccBin IRF", output)
    @test occursin("e", output)
    end # _suppress_warnings
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 21: OccBin Edge Cases
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: explicit alternative spec" begin
    _suppress_warnings() do
    spec = @model DSGEMod113 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = phi * y[t]
        end
    end
    spec = compute_steady_state(spec)

    # Explicit alternative: i[t] = 0 (ZLB)
    alt_spec = @model DSGEMod114 begin
        @parameters rho = 0.9 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 0.0
        end
    end
    alt_spec = compute_steady_state(alt_spec)

    constraint = parse_constraint(:(i[t] >= 0), spec)

    shock_path = zeros(30, 1)
    shock_path[1, 1] = -2.0
    sol = occbin_solve(spec, constraint, alt_spec; shock_path=shock_path, n_periods=30)
    @test sol.converged
    @test minimum(sol.piecewise_path[:, 2]) >= -1e-8
    end
end

@testset "OccBin: <= constraint direction" begin
    _suppress_warnings() do
    spec = @model DSGEMod115 begin
        @parameters rho = 0.5
        @variables y, debt
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            debt[t] = 0.8 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    constraint = parse_constraint(:(debt[t] <= 1.0), spec)
    @test constraint.direction == :leq
    @test constraint.bound == 1.0

    shock_path = zeros(20, 1)
    shock_path[1, 1] = 3.0  # positive shock pushes debt above bound

    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)
    @test sol.converged
    debt_idx = 2
    @test maximum(sol.piecewise_path[:, debt_idx]) <= 1.0 + 1e-8
    end
end

@testset "OccBin: maxiter warning" begin
    spec = @model DSGEMod116 begin
        @parameters rho = 0.99
        @variables y, i
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            i[t] = 1.5 * y[t]
        end
    end
    spec = compute_steady_state(spec)

    constraint = parse_constraint(:(i[t] >= 0), spec)
    shock_path = zeros(5, 1)
    shock_path[1, 1] = -5.0

    # With max_iter=1, should warn about not converging
    sol = @test_warn r"did not converge" occbin_solve(spec, constraint;
        shock_path=shock_path, n_periods=5, max_iter=1)
    @test !sol.converged
end

@testset "OccBin: show/report for OccBinSolution" begin
    _suppress_warnings() do
    spec = @model DSGEMod117 begin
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
    shock_path = zeros(20, 1)
    shock_path[1, 1] = -2.0
    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)

    io = IOBuffer()
    show(io, sol)
    output = String(take!(io))
    @test occursin("OccBin", output)
    @test occursin("Converged", output)
    @test occursin("Yes", output)

    # report should not error
    @test report(devnull, sol) === nothing
    end  # _suppress_warnings
end

@testset "OccBin: constraint parsing edge cases" begin
    spec = @model DSGEMod118 begin
        @parameters rho = 0.5
        @variables y, z
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
            z[t] = y[t]
        end
    end

    # Invalid variable
    @test_throws ArgumentError parse_constraint(:(w[t] >= 0), spec)

    # Invalid operator
    @test_throws ArgumentError parse_constraint(:(y[t] > 0), spec)

    # Missing time index
    @test_throws ArgumentError parse_constraint(:(y >= 0), spec)
end

@testset "OccBin equation ordering independence" begin
    nk_swap = @model DSGEMod119 begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            σ_d = 0.01
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            π[t] = β * π[t+1] + κ * y[t]
            d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
        end
    end

    nk_std = @model DSGEMod120 begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            σ_d = 0.01
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
            π[t] = β * π[t+1] + κ * y[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
        end
    end

    nk_swap_ss = compute_steady_state(nk_swap)
    nk_std_ss = compute_steady_state(nk_std)

    M = MacroEconometricModels
    nk_swap_cs = M._economy_to_compiled_spec(nk_swap, nk_swap_ss)
    nk_std_cs = M._economy_to_compiled_spec(nk_std, nk_std_ss)
    # Taylor is the unique `defines === :R` equation even when it is not row 3.
    # (This NK has SS R=0, so a full OccBin path with R[t]>=0 is singular;
    #  path equality is covered by the simple ZLB specs above.)
    @test M._defining_equation_index(nk_swap_cs, :R) == 2
    @test M._defining_equation_index(nk_std_cs, :R) == 3
    @test nk_swap_cs.equations[2].defines === :R
    @test nk_std_cs.equations[3].defines === :R
end

@testset "OccBin divergence detection" begin
    # Directly test _backward_iteration with a pathological regime
    # that has large A matrix entries, causing P_tv to diverge
    n = 2
    # Reference regime: well-behaved
    ref = OccBinRegime{Float64}(
        zeros(n, n),          # A (no forward terms)
        Matrix{Float64}(I, n, n),  # B = I
        -0.5 * Matrix{Float64}(I, n, n),  # C
        zeros(n, 1)           # D
    )
    # Alternative regime: unstable — large A causes P_tv > 1e10
    alt = OccBinRegime{Float64}(
        1e12 * Matrix{Float64}(I, n, n),  # A very large → P_tv explodes
        Matrix{Float64}(I, n, n),
        -0.5 * Matrix{Float64}(I, n, n),
        zeros(n, 1)
    )
    d_ref = zeros(n)
    d_alt = zeros(n)
    P = 0.5 * Matrix{Float64}(I, n, n)
    Q = zeros(n, 1)
    violvec = falses(10)
    violvec[5:8] .= true  # binding in periods 5-8
    shock_path = zeros(10, 1)

    @test_throws ConvergenceError MacroEconometricModels._backward_iteration(
        ref, alt, d_ref, d_alt, P, Q, violvec, shock_path)
end

@testset "OccBin constraints stored in solution" begin
    nk = @model DSGEMod121 begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            σ_d = 0.01
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
            π[t] = β * π[t+1] + κ * y[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
        end
    end
    nk = compute_steady_state(nk)
    constraint = parse_constraint(:(R[t] >= 0), nk)

    shocks = zeros(40, 1)
    shocks[1, 1] = -1.0
    sol = occbin_solve(nk, constraint; shock_path=shocks)
    @test length(sol.constraints) == 1
    @test sol.constraints[1].variable == :R
end

@testset "OccBin: irf(OccBinSolution) dispatch" begin
    nk = @model DSGEMod122 begin
        @parameters begin
            β = 0.99
            σ_c = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ_d = 0.8
            σ_d = 0.01
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
            π[t] = β * π[t+1] + κ * y[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
        end
    end
    nk = compute_steady_state(nk)
    constraint = parse_constraint(:(R[t] >= 0), nk)

    shocks = zeros(40, 1)
    shocks[1, 1] = -1.0
    sol = occbin_solve(nk, constraint; shock_path=shocks)

    # Simple API — constraint comes from sol
    result = irf(sol, 40)
    @test result isa OccBinIRF{Float64}
    @test size(result.piecewise, 1) >= 40
    # T159: kept — API-shape smoke for the OccBin IRF path; regime-path accuracy is #257 territory.
    @test all(isfinite.(result.piecewise))

    # With custom shock
    result2 = irf(sol, 40; shock=1, shock_size=-0.5)
    @test result2 isa OccBinIRF{Float64}
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 22: OccBin Plotting
# ─────────────────────────────────────────────────────────────────────────────

@testset "OccBin: plot_result OccBinIRF" begin
    _suppress_warnings() do
    spec = @model DSGEMod123 begin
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
    oirf = occbin_irf(spec, constraint, 1, 30; shock_size=-2.0)

    p = plot_result(oirf)
    @test isa(p, PlotOutput)
    @test occursin("OccBin", p.html)
    @test occursin("d3", p.html)
    end # _suppress_warnings
end

@testset "OccBin: plot_result OccBinSolution" begin
    _suppress_warnings() do
    spec = @model DSGEMod124 begin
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
    shock_path = zeros(30, 1)
    shock_path[1, 1] = -2.0
    sol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=30)

    p = plot_result(sol)
    @test isa(p, PlotOutput)
    @test occursin("OccBin", p.html)
    end # _suppress_warnings
end

@testset "occbin.jl: occbin_irf one-constraint" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage30 begin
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

        oirf = occbin_irf(spec, constraint, 1, 30; shock_size=-2.0)
        @test oirf isa OccBinIRF{Float64}
        @test size(oirf.linear) == (30, 2)
        @test size(oirf.piecewise) == (30, 2)
        @test oirf.shock_name == "e"

        # Show method
        s = sprint(show, oirf)
        @test occursin("OccBin IRF", s)
    end
end

@testset "occbin.jl: occbin_irf invalid shock_idx" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage31 begin
            @parameters rho = 0.9
            @variables y, i
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
                i[t] = y[t]
            end
        end
        spec = compute_steady_state(spec)
        constraint = parse_constraint(:(i[t] >= 0), spec)
        @test_throws ArgumentError occbin_irf(spec, constraint, 5, 20)
    end
end

@testset "occbin.jl: two-constraint IRF" begin
    _suppress_warnings() do
        spec = @model testdsgecoverage33 begin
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

        oirf = occbin_irf(spec, c1, c2, 1, 20; shock_size=-2.0)
        @test oirf isa OccBinIRF{Float64}
        @test size(oirf.regime_history, 2) == 2
    end
end
end
