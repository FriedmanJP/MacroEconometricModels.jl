# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using StatsAPI
using LinearAlgebra
using Random
using Statistics
import Logging
import Distributions   # qualified: `quantile` would clash with Statistics

if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

const _suppress_warnings = MacroEconometricModels._suppress_warnings

# ─────────────────────────────────────────────────────────────────────────────
# Shared canonical AR(1) fixtures (T211 / #310).
# Boilerplate display/accessor/bridge testsets repoint to these instead of
# re-parsing the same @dsge spec ~dozens of times. Kept UNCONDITIONAL (outside
# any FAST guard) so #328-gated blocks still compile. DSGESpec is immutable, so
# sharing a single parsed spec/solution is safe — repointing changes only WHERE
# the model comes from, never any downstream numerical resolution.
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

@testset "DSGE Module" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 1: Types
# ─────────────────────────────────────────────────────────────────────────────

@testset "Type hierarchy" begin
    @test AbstractDSGEModel <: StatsAPI.StatisticalModel
end

@testset "_CompiledSpec construction" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K], [:ε_A], [:α, :β],
        Dict(:α => 0.33, :β => 0.99),
        [:(C[t] + K[t]), :(K[t] - C[t])], [identity, identity],
        0, Int[], Float64[]
    )
    @test spec.n_endog == 2
    @test spec.n_exog == 1
    @test spec.n_params == 2
    @test spec.n_expect == 0
    @test length(spec.varnames) == 2
    @test spec.varnames == ["C", "K"]
    @test spec.endog == [:C, :K]
    @test spec.exog == [:ε_A]
    @test spec.params == [:α, :β]
    @test spec.param_values[:α] ≈ 0.33
    @test spec.param_values[:β] ≈ 0.99
end

@testset "_CompiledSpec validation" begin
    # Too few equations for endog count
    @test_throws ArgumentError MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K], [:ε_A], [:α],
        Dict(:α => 0.33),
        [:(C[t])], [identity],  # only 1 equation for 2 endog
        0, Int[], Float64[]
    )
    # Mismatched residual_fns count
    @test_throws ArgumentError MacroEconometricModels._CompiledSpec{Float64}(
        [:C], [:ε_A], [:α],
        Dict(:α => 0.33),
        [:(C[t])], [identity, identity],  # 2 fns for 1 equation
        0, Int[], Float64[]
    )
end

@testset "_CompiledSpec show" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K], [:ε_A], [:α, :β],
        Dict(:α => 0.33, :β => 0.99),
        [:(C[t] + K[t]), :(K[t] - C[t])], [identity, identity],
        0, Int[], Float64[]
    )
    io = IOBuffer()
    show(io, spec)
    s = String(take!(io))
    @test occursin("DSGE Model Specification", s)
    @test occursin("Endogenous", s)
    @test occursin("Exogenous", s)
    @test occursin("Parameters", s)
end

@testset "_CompiledSpec with forward-looking variables" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K, :R], [:ε_A], [:α, :β, :δ],
        Dict(:α => 0.33, :β => 0.99, :δ => 0.025),
        [:(C[t]), :(K[t]), :(R[t])], [identity, identity, identity],
        2, [1, 3], Float64[]
    )
    @test spec.n_expect == 2
    @test spec.forward_indices == [1, 3]
    @test spec.n_endog == 3
end

@testset "LinearDSGE construction" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    @test size(ld.Gamma0) == (2, 2)
    @test size(ld.Gamma1) == (2, 2)
    @test size(ld.Psi) == (2, 1)
    @test size(ld.Pi) == (2, 0)
    @test length(ld.C) == 2
end

@testset "LinearDSGE validation" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    # Wrong Gamma0 size
    @test_throws DimensionMismatch LinearDSGE{Float64}(
        Matrix{Float64}(I, 3, 3), Matrix{Float64}(I, 2, 2),
        zeros(2), ones(2, 1), zeros(2, 0), spec
    )
    # Wrong C length
    @test_throws DimensionMismatch LinearDSGE{Float64}(
        Matrix{Float64}(I, 2, 2), Matrix{Float64}(I, 2, 2),
        zeros(3), ones(2, 1), zeros(2, 0), spec
    )
end

@testset "LinearDSGE show" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    io = IOBuffer()
    show(io, ld)
    s = String(take!(io))
    @test occursin("Linearized DSGE", s)
    @test occursin("State dimension", s)
end

@testset "DSGESolution construction and accessors" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    @test nvars(sol) == 2
    @test nshocks(sol) == 1
    @test is_determined(sol)
    @test is_stable(sol)

    # Non-determined case
    sol_nd = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [0, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    @test !is_determined(sol_nd)

    # Unstable case
    sol_unstable = DSGESolution{Float64}(
        2.0 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :blanchard_kahn, [2.0+0.0im, 2.0+0.0im], spec, ld
    )
    @test !is_stable(sol_unstable)
end

@testset "DSGESolution show" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    io = IOBuffer()
    show(io, sol)
    s = String(take!(io))
    @test occursin("DSGE Solution", s)
    @test occursin("Existence", s)
    @test occursin("Uniqueness", s)
    @test occursin("Method", s)
end

@testset "PerfectForesightPath construction" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K], [:ε_A], [:α],
        Dict(:α => 0.33),
        [:(C[t]), :(K[t])], [identity, identity],
        0, Int[], [1.0, 4.0]
    )
    T_periods = 50
    path = rand(Random.Xoshiro(1402), T_periods, 2)
    devs = path .- [1.0 4.0]
    pf = PerfectForesightPath{Float64}(path, devs, true, 12, spec)
    @test size(pf.path) == (50, 2)
    @test pf.converged
    @test pf.iterations == 12
end

@testset "PerfectForesightPath show" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:C, :K], [:ε_A], [:α],
        Dict(:α => 0.33),
        [:(C[t]), :(K[t])], [identity, identity],
        0, Int[], [1.0, 4.0]
    )
    pf = PerfectForesightPath{Float64}(rand(Random.Xoshiro(1403), 50, 2),
                                      rand(Random.Xoshiro(1404), 50, 2), true, 8, spec)
    io = IOBuffer()
    show(io, pf)
    s = String(take!(io))
    @test occursin("Perfect Foresight Path", s)
    @test occursin("Converged", s)
    @test occursin("Iterations", s)
end

@testset "DSGEEstimation construction" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ, :σ],
        Dict(:ρ => 0.9, :σ => 0.01),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    est = DSGEEstimation{Float64}(
        [0.85, 0.02], [0.01 0.0; 0.0 0.001], [:ρ, :σ],
        :irf_matching, 3.5, 0.12, sol, true, spec
    )
    @test coef(est) == [0.85, 0.02]
    @test size(vcov(est)) == (2, 2)
    @test dof(est) == 2
    @test islinear(est) == false
    @test length(stderror(est)) == 2
    @test stderror(est)[1] ≈ sqrt(0.01)
    @test est.converged
    @test est.J_stat ≈ 3.5
end

@testset "DSGEEstimation validation" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y1[t])], [identity],
        0, Int[], Float64[]
    )
    n = 1
    ld = LinearDSGE{Float64}(
        ones(n, n), 0.5 * ones(n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * ones(n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im], spec, ld
    )
    # Wrong method
    @test_throws ArgumentError DSGEEstimation{Float64}(
        [0.9], [0.01;;], [:ρ], :invalid_method, 0.0, 1.0, sol, true, spec
    )
    # Mismatched theta/param_names length
    @test_throws DimensionMismatch DSGEEstimation{Float64}(
        [0.9, 0.1], [0.01;;], [:ρ], :irf_matching, 0.0, 1.0, sol, true, spec
    )
end

@testset "DSGEEstimation show" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ, :σ],
        Dict(:ρ => 0.9, :σ => 0.01),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    est = DSGEEstimation{Float64}(
        [0.85, 0.02], [0.01 0.0; 0.0 0.001], [:ρ, :σ],
        :irf_matching, 3.5, 0.12, sol, true, spec
    )
    io = IOBuffer()
    show(io, est)
    s = String(take!(io))
    @test occursin("DSGE Estimation", s)
    @test occursin("GMM", s)
    @test occursin("J-statistic", s)
    @test occursin("Estimated Parameters", s)
    @test occursin("Significance", s)
end

@testset "DSGEEstimation report" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y1, :y2], [:ε], [:ρ, :σ],
        Dict(:ρ => 0.9, :σ => 0.01),
        [:(y1[t]), :(y2[t])], [identity, identity],
        0, Int[], Float64[]
    )
    n = 2
    ld = LinearDSGE{Float64}(
        Matrix{Float64}(I, n, n), 0.5 * Matrix{Float64}(I, n, n),
        zeros(n), ones(n, 1), zeros(n, 0), spec
    )
    sol = DSGESolution{Float64}(
        0.5 * Matrix{Float64}(I, n, n), ones(n, 1), zeros(n),
        [1, 1], :gensys, [0.5+0.0im, 0.5+0.0im], spec, ld
    )
    est = DSGEEstimation{Float64}(
        [0.85, 0.02], [0.01 0.0; 0.0 0.001], [:ρ, :σ],
        :euler_gmm, 2.1, 0.35, sol, true, spec
    )
    # report() writes to io — route to devnull, just verify no error
    @test report(devnull, est) === nothing
    @test report(devnull, sol) === nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 2: v2 @model Parser & Compiler
# ─────────────────────────────────────────────────────────────────────────────

@testset "Parser: simple AR(1)" begin
    econ = @model DSGEMod3 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
    end
    @test econ isa Economy
    spec = MacroEconometricModels._economy_to_compiled_spec(econ)
    @test spec.endog == [:y]
    @test spec.exog == [:ε]
    @test spec.params == [:ρ, :σ]
    @test spec.param_values[:ρ] ≈ 0.9
    @test spec.param_values[:σ] ≈ 0.01
    @test spec.n_endog == 1
    @test spec.n_exog == 1
    @test spec.n_expect == 0  # no forward-looking
end

@testset "Parser: multi-variable" begin
    econ = @model DSGEMod4 begin
        @parameters α = 0.33 ρ = 0.9
        @variables y, k, a
        @shocks ε_a
        @equations begin
            y[t] = k[t - 1]^α
            k[t] = y[t] - 0.5 * y[t]
            a[t] = ρ * a[t - 1] + ε_a[t]
        end
    end
    ce = econ.compiled
    @test length(ce.endog) == 3
    @test length(ce.exog) == 1
    @test length(ce.partition.free_params) == 2
end

@testset "Parser: endogenous E is a variable" begin
    econ = @model DSGEMod5 begin
        @parameters ρ = 0.9
        @variables E
        @shocks ε
        @equations begin
            E[t] = ρ * E[t - 1] + ε[t]
        end
    end
    @test econ isa Economy
    @test econ.compiled.endog == [:E]
    @test econ.ir.blocks[1].equations[1].defines === :E
end

@testset "Parser: named equation" begin
    econ = @model DSGEMod6 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            :euler => x[t] = β * 𝔼[x[t + 1]] + ε[t]
        end
    end
    @test econ.ir.blocks[1].equations[1].label === :euler
    @test econ.ir.blocks[1].equations[1].defines === :x
    @test solve(econ).spec.n_expect == 1
end

@testset "Parser: @constraints box & complementarity (#635)" begin
    econ = @model DSGEMod8 linear=true begin
        @parameters rho = 0.5 phi = 1.5
        @variables y, i
        @shocks e
        @equations begin
            :y_eq   => y[t] = rho * y[t - 1] + e[t]
            :taylor => i[t] = phi * y[t]
        end
        @constraints begin
            :zlb => i[t] >= 0.0
        end
    end
    @test length(econ.ir.blocks[1].constraints) == 1
    @test econ.ir.blocks[1].constraints[1].label === :zlb
    @test econ.ir.blocks[1].equations[2].label === :taylor
end

@testset "Parser: implicit forward (lead is RE)" begin
    econ = @model DSGEMod10 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t + 1] + ε[t]
        end
    end
    @test solve(econ).spec.n_expect == 1
end

@testset "Parser: shared lead catalogued once (#223)" begin
    econ = @model DSGEMod11 begin
        @parameters a = 0.5 b = 0.8 c = 0.2
        @variables y, pi
        @shocks e
        @equations begin
            y[t] = a * pi[t + 1] + e[t]
            pi[t] = b * pi[t + 1] + c * y[t]
        end
    end
    sol = solve(econ; method=:gensys)
    @test sol.spec.n_expect == 1
    @test sol.spec.forward_indices == [2]   # pi only
    @test size(sol.linear.Pi, 2) == sol.spec.n_expect == 1
    @test sol.eu == [1, 1]

    econ_flip = @model DSGEMod12 begin
        @parameters a = 0.5 b = 1.0 c = 0.2
        @variables y, pi
        @shocks e
        @equations begin
            y[t] = a * pi[t + 1] + e[t]
            pi[t] = b * pi[t + 1] + c * y[t]
        end
    end
    sol_flip = solve(econ_flip; method=:gensys)
    @test sol_flip.spec.n_expect == 1
    @test sol_flip.spec.forward_indices == [2]
    @test sol_flip.eu == [1, 0]

    econ2 = @model DSGEMod13 begin
        @parameters β = 0.5 ρ = 0.9
        @variables x, z
        @shocks e
        @equations begin
            x[t] = β * x[t + 1] + β * z[t + 1] + e[t]
            z[t] = ρ * z[t - 1]
        end
    end
    sol2 = solve(econ2; method=:gensys)
    @test sol2.spec.n_expect == 2
    @test sol2.spec.forward_indices == [1, 2]
    @test size(sol2.linear.Pi, 2) == sol2.spec.n_expect == 2
end

@testset "Parser: residual functions" begin
    spec = MacroEconometricModels._economy_to_compiled_spec(AR1_SPEC)
    fn = spec.residual_fns[1]
    @test fn([0.0], [0.0], [0.0], [0.0], spec.param_values) ≈ 0.0 atol=1e-12
    @test fn([1.0], [0.0], [0.0], [0.0], spec.param_values) ≈ 1.0 atol=1e-12
    @test fn([0.9], [1.0], [0.0], [0.0], spec.param_values) ≈ 0.0 atol=1e-12
end

@testset "Parser: equation count mismatch" begin
    @test_throws SpecificationError begin
        econ_mis = @model DSGEModMismatch begin
            @parameters ρ = 0.9
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t - 1] + ε[t]
            end
        end
        steady_state(econ_mis)
    end
end

@testset "Parser: @steady_state single-line" begin
    econ = @model DSGEMod14 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    @test econ isa Economy
    @test econ.compiled.ss_override_kernel !== nothing
    @test steady_state(econ).values == [0.0]
end

@testset "Parser: @steady_state multi-line with locals" begin
    econ = @model DSGEMod15 begin
        @parameters α = 0.33 δ = 0.025
        @variables y, k
        @shocks ε
        @equations begin
            y[t] = k[t - 1]^α + ε[t]
            k[t] = y[t] + (1 - δ) * k[t - 1]
        end
        @steady_state begin
            local k_ss = (1.0 / δ)^(1 / (1 - α))
            local y_ss = k_ss^α
            y = y_ss
            k = k_ss
        end
    end
    @test econ.compiled.ss_override_kernel !== nothing
    ss = steady_state(econ)
    @test length(ss.values) == 2
    @test ss.values[2] ≈ (1.0 / 0.025)^(1 / (1 - 0.33)) atol=1e-6
end

@testset "Parser: @steady_state auto-detected by steady_state" begin
    econ = @model DSGEMod16 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ss2 = steady_state(econ)
    @test ss2.values[1] ≈ 0.0
end

@testset "Parser: no @steady_state block → ss_override_kernel is nothing" begin
    econ = @model DSGEMod17 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + ε[t]
        end
    end
    @test econ.compiled.ss_override_kernel === nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 3: Steady State
# ─────────────────────────────────────────────────────────────────────────────

@testset "Steady state: AR(1)" begin
    spec = AR1_SPEC_SIGMA_LOW
    ss2 = steady_state(spec)
    @test ss2 isa EconomySteadyState
    @test length(ss2.values) == 1
    @test ss2.values[1] ≈ 0.0 atol=1e-6  # AR(1) SS = 0
end

@testset "Steady state: simple production" begin
    econ = @model DSGEMod18 begin
        @parameters α = 0.33 s = 0.3
        @variables y, k
        @shocks ε
        @equations begin
            y[t] = k[t - 1]^α + ε[t]
            k[t] = s * y[t]
        end
    end
    ss2 = steady_state(econ; initial_guess=[1.0, 0.3])
    @test length(ss2.values) == 2
    y_ss, k_ss = ss2.values
    @test y_ss ≈ k_ss^0.33 atol=1e-4
    @test k_ss ≈ 0.3 * y_ss atol=1e-4
end

@testset "Steady state: analytical" begin
    econ = @model DSGEMod19 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ss2 = steady_state(econ)
    @test ss2.values[1] ≈ 0.0
end

@testset "Steady state: ss_fn field on _CompiledSpec" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[]
    )
    @test spec.ss_fn === nothing

    my_ss = (θ) -> [0.0]
    spec2 = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[], my_ss
    )
    @test spec2.ss_fn === my_ss
    @test spec2.ss_fn(spec2.param_values) == [0.0]
end

@testset "Steady state: auto-detect ss_fn on _CompiledSpec" begin
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:ε], [:ρ],
        Dict(:ρ => 0.9),
        [:(y[t])], [identity],
        0, Int[], Float64[], (θ) -> [0.0]
    )
    spec2 = compute_steady_state(spec)
    @test spec2.steady_state[1] ≈ 0.0
    @test spec2.ss_fn !== nothing
end

@testset "Steady state: native Dogleg-TR solver (#987)" begin
    econ = AR1_SPEC_SIGMA_LOW
    ss2 = steady_state(econ)
    @test ss2.values[1] ≈ 0.0 atol=1e-6

    ss3 = steady_state(econ; solver=:native)
    @test ss3.values[1] ≈ 0.0 atol=1e-6

    # Hard nonlinear DSGE stress tests (CRRA γ=5, singular NK, domain boundary, infeasible)
    econ_crra = @model DSGEMod20 begin
        @parameters α = 0.36 β = 0.99 δ = 0.025 γ = 5.0
        @variables y, c, k
        @shocks ε
        @equations begin
            y[t] = k[t - 1]^α
            c[t] + k[t] - (1 - δ) * k[t - 1] = y[t]
            c[t]^(-γ) = β * c[t + 1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ)
        end
    end
    ss_crra = steady_state(econ_crra; initial_guess=[1.0, 1.0, 1.0])
    k_true = (0.36 / (1 / 0.99 - 1 + 0.025))^(1 / (1 - 0.36))
    y_true = k_true^0.36
    c_true = y_true - 0.025 * k_true
    @test ss_crra.values ≈ [y_true, c_true, k_true] rtol=1e-7

    ss_bndry = steady_state(econ_crra; initial_guess=[0.5, 0.4, 0.05])
    @test ss_bndry.values ≈ [y_true, c_true, k_true] rtol=1e-6

    # Singular Jacobian (NK determinacy boundary φ_π = 1, φ_y = 0)
    econ_sing = @model DSGEMod21 begin
        @parameters begin
            β = 0.99
            κ = 0.1
            φ_π = 1.0
            φ_y = 0.0
            σ = 1.0
        end
        @variables y, π, i
        @shocks ε
        @equations begin
            y[t] = y[t + 1] - (1 / σ) * (i[t] - π[t + 1])
            π[t] = β * π[t + 1] + κ * y[t]
            i[t] = φ_π * π[t] + φ_y * y[t] + ε[t]
        end
    end
    ss_sing = steady_state(econ_sing; initial_guess=[0.2, 0.1, 0.1])
    @test all(isfinite, ss_sing.values)
    @test ss_sing.residual_norm < 1e-10
    @test ss_sing.values[3] ≈ ss_sing.values[2] atol=1e-10
    @test ss_sing.values[1] ≈ (0.01 / 0.1) * ss_sing.values[2] atol=1e-10

    # Infeasible system throws DSGESolveError cleanly
    econ_inf = @model DSGEMod22 begin
        @parameters c0 = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = y[t - 1] + c0 + ε[t]
        end
    end
    _suppress_warnings() do
        @test_throws DSGESolveError steady_state(econ_inf)
    end

    if !MacroEconometricModels._nonlinearsolve_available()
        @test_throws ArgumentError steady_state(econ; solver=:nonlinearsolve)
    end
end

@testset "Steady state: box-constrained" begin
    econ = @model DSGEMod23 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t - 1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ss_bound = steady_state(econ; constraints=[variable_bound(:y, lower=0.5)])
    @test ss_bound.values[1] ≈ 0.5 atol=0.05
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 4: Linearization
# ─────────────────────────────────────────────────────────────────────────────

@testset "Linearize: AR(1)" begin
    spec = @model DSGEMod24 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    @test ld isa LinearDSGE{Float64}
    # For y_t = ρ*y_{t-1} + σ*ε_t → Γ₀ = [1], Γ₁ = [ρ], Ψ = [σ], Π = empty
    @test ld.Gamma0[1,1] ≈ 1.0 atol=1e-4
    @test ld.Gamma1[1,1] ≈ 0.9 atol=1e-4
    @test ld.Psi[1,1] ≈ 1.0 atol=1e-4
    @test size(ld.Pi, 2) == 0  # no forward-looking variables
end

@testset "Linearize: forward-looking" begin
    # x_t = 0.5 * E_t[x_{t+1}] + ε_t
    spec = @model DSGEMod25 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    @test size(ld.Pi, 2) == 1  # 1 expectation error
    @test abs(ld.Pi[1,1]) > 0.1  # non-zero Π entry
end

@testset "LinearDSGE show from linearize" begin
    spec = @model DSGEMod26 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    ld = linearize(spec)
    io = IOBuffer()
    show(io, ld)
    s = String(take!(io))
    @test occursin("Linearized DSGE", s)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 5: Gensys Solver
# ─────────────────────────────────────────────────────────────────────────────

@testset "Gensys: AR(1) model" begin
    spec = @model DSGEMod27 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test sol isa DSGESolution{Float64}
    @test is_determined(sol)
    @test sol.G1[1,1] ≈ 0.9 atol=1e-4
    @test sol.impact[1,1] ≈ 1.0 atol=1e-4
end

@testset "Gensys: forward-looking model" begin
    # x_t = 0.5 * E_t[x_{t+1}] + ε_t
    # Forward iteration (iid shock): x_t = Σ_{j=0}^∞ 0.5^j E_t[ε_{t+j}] = ε_t
    # So G1 = 0 (no state persistence), impact = 1.0
    spec = @model DSGEMod28 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    # G1 should be 0 (no state persistence), impact should be 1.0
    @test abs(sol.G1[1,1]) < 0.1
    @test sol.impact[1,1] ≈ 1.0 atol=0.1
end

@testset "Gensys: existence/uniqueness flags" begin
    spec = @model DSGEMod29 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test sol.eu[1] == 1  # exists
    @test sol.eu[2] == 1  # unique
end

@testset "Exposed div/cluster_tol + UC stability gate (#222/#213)" begin
    M = MacroEconometricModels
    d = 1.0 + 1e-8
    # --- _place_divhat: nominal div preserved (Sims convention); warn only on clustering (#222) ---
    @test M._place_divhat([0.5, 1.5], d, 1e-6) == d          # well-separated → nominal
    @test M._place_divhat([0.3, 0.9], d, 1e-6) == d          # all stable → nominal
    @test M._place_divhat(Float64[], d, 1e-6) == d           # empty → nominal
    @test M._place_divhat([0.5, 1.0, 2.0], d, 1e-6) == d     # a lone unit root is left to div
    for m in (1.0, 1.0 - 1e-12, 1.0 + 1e-12)                 # isolated near-unit root: no warn, nominal
        @test M._place_divhat([0.5, m], d, 1e-6) == d
    end
    @test_logs (:warn,) match_mode = :any M._place_divhat([1.0, 1.0 - 5e-7, 0.5], d, 1e-6)  # cluster → warn

    # --- div forwarding flips the stable-root count (#222) ---
    # scalar quadratic G² - 1.5G + 0.5 = (G-0.5)(G-1.0): companion roots {0.5, 1.0}
    args = (reshape([-1.5], 1, 1), reshape([0.5], 1, 1), reshape([1.0], 1, 1), reshape([1.0], 1, 1))
    @test M._solve_qz_quadratic(args...; div=1.5).n_stable == 2   # both roots below 1.5
    @test M._solve_qz_quadratic(args...; div=0.9).n_stable == 1   # only 0.5 below 0.9

    # --- solve() forwards div; klein and gensys agree ---
    spec = @model DSGEMod30 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    @test solve(spec; method=:gensys).eu == solve(spec; method=:klein).eu == [1, 1]
    @test solve(spec; method=:gensys, div=0.5).eu == [0, 0]  # custom div excludes the 0.9 root

    # --- #213: any accepted first-order G1 is stable (max|eigvals| < div) ---
    sol = solve(spec; method=:gensys)
    @test maximum(abs.(eigvals(sol.G1))) < d
    @test is_determined(sol)
end

@testset "Pruned state-space object (#368, T269)" begin
    M = MacroEconometricModels

    # An EXACTLY linear model with a genuine control. Every derivative above first order is
    # zero, so perturbation at orders 2 and 3 must reproduce the first-order / gensys solution
    # to machine precision. That makes this an oracle, not an approximation check — and it is
    # what exposed the control map being time-shifted at orders ≥ 2 (S-01 / #119).
    lin = @model DSGEMod31 begin
        @parameters ρ = 0.8 κ = 0.5 σ = 1.0
        @variables x, y
        @shocks ε
        @equations begin
            x[t] = ρ * x[t-1] + σ * ε[t]
            y[t] = κ * x[t-1]
        end
    end
    lin = compute_steady_state(lin)
    sg = solve(lin; method=:gensys)

    @testset "orders 2 and 3 reproduce the linear solution exactly" begin
        @test maximum(abs, perturbation_solver(lin; order=2).hxx) < 1e-8   # the premise
        Tn = 12
        rng = Random.Xoshiro(269)
        e = randn(rng, Tn, 1)
        # Ground truth: iterate y_t = G1·y_{t-1} + impact·ε_t directly.
        truth = zeros(Tn, 2)
        yv = zeros(2)
        for t in 1:Tn
            yv = sg.G1 * yv + sg.impact * e[t, :]
            truth[t, :] = yv
        end
        for order in 1:3
            sim = simulate(perturbation_solver(lin; order=order), Tn; shock_draws=e)
            @test sim ≈ truth atol = 1e-8
        end
    end

    @testset "the control map reads the LAGGED state" begin
        # One step from a known lagged state with no shock: y must be gx_state·x_lag, NOT
        # gx_state·x_new. With rho=0.8, kappa=0.5 those differ by a factor of 0.8.
        for order in 1:3
            pss = pruned_state_space(perturbation_solver(lin; order=order))
            xf = [1.0]; z = zeros(1)
            xf_new, xs_new, xrd_new, x_obs, y_obs =
                M._pss_step(pss, xf, z, z, [0.0])
            @test x_obs[1] ≈ 0.8 rtol = 1e-8              # x_t = ρ·x_{t-1}
            @test y_obs[1] ≈ 0.5 rtol = 1e-8              # y_t = κ·x_{t-1}, NOT κ·x_t = 0.4
        end
    end

    @testset "irf reduces to the first-order solution at every order" begin
        ig = irf(sg, 15)
        for order in 1:3
            @test irf(perturbation_solver(lin; order=order), 15).values ≈ ig.values atol = 1e-10
        end
    end

    @testset "object structure, show and report" begin
        pss = pruned_state_space(perturbation_solver(lin; order=3))
        @test pss isa PrunedStateSpace
        @test pss.order == 3
        @test pss.nx == 1 && pss.ny == 1 && pss.n_eps == 1 && pss.n == 2
        @test pss.nv == pss.nx + pss.n_eps
        @test size(pss.hxx) == (pss.nx, pss.nv^2)
        @test size(pss.hxxx) == (pss.nx, pss.nv^3)
        @test length(pss.hss) == pss.nx && length(pss.gss) == pss.ny
        @test sort(vcat(pss.state_indices, pss.control_indices)) == 1:2
        s = sprint(show, pss)
        @test occursin("PrunedStateSpace", s) && occursin("order 3", s)
        r = sprint(report, pss)
        @test occursin("Pruned State-Space System", r) && occursin("hxxx", r)
        # order 1 keeps the higher blocks as empty zeros, not `nothing`
        p1 = pruned_state_space(perturbation_solver(lin; order=1))
        @test all(iszero, p1.hxx) && all(iszero, p1.hsss)
        @test !occursin("hxxx", sprint(report, p1))
    end

    @testset "closed-form order-2 moments are exact on the linear model" begin
        # var(x) = σ²/(1−ρ²) = 2.7777…, cov(x,y) = κ·ρ·var(x), var(y) = κ²·var(x),
        # acov₁(x) = ρ·var(x), acov₁(y) = κ²·ρ·var(x).
        vx = 1 / (1 - 0.8^2)
        expected = [vx, 0.5 * 0.8 * vx, 0.25 * vx, 0.8 * vx, 0.25 * 0.8 * vx]
        s2 = perturbation_solver(lin; order=2)
        @test analytical_moments(s2; lags=1) ≈ expected rtol = 1e-10
        # the full moment Dict agrees, including the cross-autocovariances
        d = M._augmented_moments_2nd(s2; lags=[1])
        @test d[:Var_y] ≈ [vx 0.5*0.8*vx; 0.5*0.8*vx 0.25*vx] rtol = 1e-10
        @test d[:Cov_y][2, 1, 1] ≈ 0.5 * vx rtol = 1e-10          # cov(y_t, x_{t-1})
        @test d[:Cov_y][1, 2, 1] ≈ 0.5 * 0.8^2 * vx rtol = 1e-10  # cov(x_t, y_{t-1})
        @test all(iszero, d[:E_y])                                 # linear ⇒ no σ² shift
    end

    @testset "order-3 moments are exact and simulation-free" begin
        # Andreasen et al.'s own reference code gives the observation map as
        #   D = [gx + 3/6·gssx, gx, ½·gxx, gx, 2·½·gxx, ⅙·gxxx],  d = ½·gss + ⅙·gsss
        # i.e. the state map with h → g — NOT `gx·C_state`, which is what this package used.
        # On the exactly-linear model the corrected order-3 machinery must reproduce the
        # analytic moments to machine precision, including both autocovariance lags.
        vx = 1 / (1 - 0.8^2)
        sol3 = perturbation_solver(lin; order=3)
        d3 = M._augmented_moments_3rd(sol3; lags=[1, 2])
        @test d3[:Var_y] ≈ [vx 0.5*0.8*vx; 0.5*0.8*vx 0.25*vx] atol = 1e-9
        @test d3[:Cov_y][:, :, 1] ≈ [0.8*vx 0.5*0.64*vx; 0.5*vx 0.25*0.8*vx] atol = 1e-9
        @test d3[:Cov_y][:, :, 2] ≈ [0.64*vx 0.5*0.8^3*vx; 0.5*0.8*vx 0.25*0.64*vx] atol = 1e-9
        @test all(iszero, d3[:E_y])
        @test abs(d3[:Var_y][1, 2] - 0.5 * vx) > 0.2      # not the old, wrong value
        # `analytical_moments` at order 3 now routes here rather than simulating
        @test analytical_moments(sol3; lags=1) ≈
              [vx, 0.5 * 0.8 * vx, 0.25 * vx, 0.8 * vx, 0.25 * 0.8 * vx] atol = 1e-9
    end

    @testset "order-3 moments carry no Monte Carlo" begin
        rbc = @model DSGEMod32 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.03
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=3)
        # Repeated calls are BIT-identical — there is no RNG left in this path.
        @test M._augmented_moments_3rd(sol; lags=[1])[:Var_y] ==
              M._augmented_moments_3rd(sol; lags=[1])[:Var_y]

        # The shock integral is exact at 4 Gauss-Hermite nodes: the integrand is degree 6 in ε
        # and an m-node rule is exact through degree 2m−1 = 7. More nodes must change nothing.
        pss = pruned_state_space(sol)
        hxx_xx = M._extract_xx_block(pss.hxx, pss.nx, pss.nv)
        nz = 3 * pss.nx + 2 * pss.nx^2 + pss.nx^3
        Ez = zeros(nz)
        Vz = Matrix{Float64}(0.01I, nz, nz)
        ref = M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx; n_gh=4)[1]
        for m in (6, 8)
            @test M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx; n_gh=m)[1] ≈ ref atol = 1e-12
        end
        # The Cov(ξ,z) cross term is genuinely nonzero at third order — omitting it (as this
        # package did) biases the variance.
        _, BCov, Xbar, _ = M._pss_inov_moments_3rd(pss, Ez, Vz, hxx_xx)
        @test maximum(abs, Xbar) > 0
        @test maximum(abs, BCov) > 0
    end

    @testset "pruning prevents the explosion it exists to prevent" begin
        # The three pre-T269 pruning testsets all used `y[t] = ρ·y[t-1] + σ·ε[t]` — a linear
        # AR(1) with no control, where hxx = gxx = hxxx = 0 exactly and pruning is a no-op.
        # They would pass with the pruning recursion deleted. This is the missing test: run the
        # SAME policy functions with the Kronecker terms fed the TOTAL state (what pruning
        # removes) and show the unpruned path diverges where the pruned one stays bounded.
        function simulate_unpruned(sol, e)
            p = pruned_state_space(sol)
            dev = zeros(size(e, 1), p.n)
            x = zeros(p.nx)
            for t in 1:size(e, 1)
                v = vcat(x, e[t, :])
                kv = kron(v, v)
                xn = p.hx_state * x + p.eta_x * e[t, :] + 0.5 * (p.hxx * kv) + 0.5 * p.hss
                yv = p.gx_state * x + p.eta_y * e[t, :] + 0.5 * (p.gxx * kv) + 0.5 * p.gss
                if p.order >= 3
                    k3 = kron(v, kv)
                    xn += (1 / 6) * (p.hxxx * k3) + 0.5 * (p.hssx * v) + (1 / 6) * p.hsss
                    yv += (1 / 6) * (p.gxxx * k3) + 0.5 * (p.gssx * v) + (1 / 6) * p.gsss
                end
                for (k, si) in enumerate(p.state_indices); dev[t, si] = xn[k]; end
                for (k, ci) in enumerate(p.control_indices); dev[t, ci] = yv[k]; end
                x = xn
            end
            return dev
        end
        function cubic_spec(a2_val, a3_val, sig)
            sp = @model DSGEMod33 begin
                @parameters begin
                    ρ = 0.7
                    a2 = 0.15
                    a3 = 0.05
                    κ = 0.5
                    σ = 0.3
                end
                @variables x, y
                @shocks ε
                @equations begin
                    x[t] = ρ * x[t-1] + a2 * x[t-1]^2 + a3 * x[t-1]^3 + σ * ε[t]
                    y[t] = κ * x[t-1] + 0.2 * x[t-1]^2
                end
            end
            sp = update_params(sp, :a2 => a2_val, :a3 => a3_val, :σ => sig)
            return compute_steady_state(sp)
        end

        # Mild nonlinearity. Starting from the steady state the second-order component is zero
        # at t=1 and only feeds back from t=3, so the two recursions coincide exactly through
        # t=2 and separate after — pruning is a genuinely different recursion, not a filter
        # that only engages near blow-up. Over the full path both stay bounded here, so the
        # divergence below is about stability, not about the paths differing at all.
        mild = cubic_spec(0.15, 0.05, 0.3)
        for order in (2, 3)
            sol = perturbation_solver(mild; order=order)
            e = randn(Random.Xoshiro(4), 2000, 1)
            sp = simulate(sol, 2000; shock_draws=e) .- sol.steady_state'
            su = simulate_unpruned(sol, e)
            @test sp[1:2, :] ≈ su[1:2, :] rtol = 1e-10
            @test !isapprox(sp, su; rtol=1e-8)
            # T159: kept — pruned≈unpruned + divergence pins above guard both paths.
            @test all(isfinite, sp) && all(isfinite, su)
            @test maximum(abs, sp) < 5 && maximum(abs, su) < 5
        end

        # Strong nonlinearity: the unpruned Kronecker terms compound and blow up, at BOTH
        # orders and every seed, while the pruned path stays bounded.
        strong = cubic_spec(0.4, 0.2, 0.6)
        for order in (2, 3), seed in (1, 2, 3, 4)
            sol = perturbation_solver(strong; order=order)
            e = randn(Random.Xoshiro(seed), 2000, 1)
            sp = simulate(sol, 2000; shock_draws=e) .- sol.steady_state'
            # T159: kept — the < 50 boundedness pin below guards the pruned path.
            @test all(isfinite, sp)
            @test maximum(abs, sp) < 50
            # T159: kept — negative assertion (unpruned path explodes) is already the strong form.
            @test !all(isfinite, simulate_unpruned(sol, e))     # the premise of pruning
        end
    end

    @testset "order-3 σ² state correction is live in both paths" begin
        # `hσσx`/`gσσx` are exactly zero on the cubic fixture above, so nothing there exercises
        # the σ²·state term. A CRRA model with a risky return makes them large (‖hσσx‖ ≈ 0.55
        # versus 0.028 for the plain RBC), and both the closed form and the pruned simulation
        # must respond to them.
        risky = @model DSGEMod34 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.05
                γ = 5.0
            end
            @variables k, c, z, r
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                c[t]^(-γ) = β * c[t+1]^(-γ) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
                r[t] = α * exp(z[t]) * k[t-1]^(α - 1) - δ
            end
        end
        risky = compute_steady_state(risky)
        sol = perturbation_solver(risky; order=3)
        pss = pruned_state_space(sol)
        @test maximum(abs, pss.hssx) > 0.4        # the premise: a genuinely live correction
        @test maximum(abs, pss.gssx) > 0.4

        # A solution with the σ² state corrections switched off, to measure their effect.
        sol0 = perturbation_solver(risky; order=3)
        sol0.hσσx .= 0.0
        sol0.gσσx .= 0.0

        m1 = M._augmented_moments_3rd(sol; lags=[1])
        m0 = M._augmented_moments_3rd(sol0; lags=[1])
        # The closed-form VARIANCE moves substantially (with the exact SGU eq. 22
        # H_{lead,lead} f_sigma_sigma contraction in perturbation.jl, capital variance
        # shifts by ~4.6% analytically / ~14.7% in simulation and consumption by >20%)...
        @test abs(m1[:Var_y][1, 1] - m0[:Var_y][1, 1]) / m1[:Var_y][1, 1] > 0.03
        @test abs(m1[:Var_y][2, 2] - m0[:Var_y][2, 2]) / m1[:Var_y][2, 2] > 0.2
        # ... while the MEAN does not, and that is correct rather than a dropped term:
        # hσσx multiplies xf, and E[xf] = 0 exactly, so the σ²·state term is mean-zero.
        @test m1[:E_y] ≈ m0[:E_y] atol = 1e-12

        # The pruned simulation responds the same way — the correction is not merely in the
        # moment formula. Same seed, so the difference is the coefficient, not the draws.
        v1 = var(simulate(sol, 200_000; rng=Random.Xoshiro(9))[:, 1])
        v0 = var(simulate(sol0, 200_000; rng=Random.Xoshiro(9))[:, 1])
        @test abs(v1 - v0) / v1 > 0.03
        @test sign(m1[:Var_y][1, 1] - m0[:Var_y][1, 1]) == sign(v1 - v0)
    end

    @testset "order-3 closed form matches simulation when hxx has no shock blocks" begin
        # Nonlinear in the STATE but linear in the shock, so hxx/hxxx carry only x⊗x blocks —
        # exactly what the augmented state can represent. The closed form must then land
        # inside Monte-Carlo scatter, which pins that the machinery itself is exact.
        nl = @model DSGEMod35 begin
            @parameters begin
                ρ = 0.7
                a2 = 0.15
                a3 = 0.05
                κ = 0.5
                σ = 0.3
            end
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + a2 * x[t-1]^2 + a3 * x[t-1]^3 + σ * ε[t]
                y[t] = κ * x[t-1] + 0.2 * x[t-1]^2
            end
        end
        nl = compute_steady_state(nl)
        sol = perturbation_solver(nl; order=3)
        pss = pruned_state_space(sol)
        hxx_xx = M._extract_xx_block(pss.hxx, pss.nx, pss.nv)
        @test maximum(abs, pss.hxx) ≈ maximum(abs, hxx_xx)    # the premise: no shock blocks
        d = M._augmented_moments_3rd(sol; lags=[1])
        dev = simulate(sol, 1_000_000; rng=Random.Xoshiro(11)) .- sol.steady_state'
        @test d[:Var_y] ≈ cov(dev) rtol = 0.02
        @test d[:E_y] ≈ vec(mean(dev; dims=1)) rtol = 0.05
    end

    @testset "closed-form moments match a pruned simulation (nonlinear)" begin
        rbc = @model DSGEMod36 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.02
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=2)
        d = M._augmented_moments_2nd(sol; lags=[1])
        dev = simulate(sol, 400_000; rng=Random.Xoshiro(11)) .- sol.steady_state'
        V = cov(dev)
        @test d[:Var_y] ≈ V rtol = 0.05
        @test vec(d[:E_y]) ≈ vec(mean(dev; dims=1)) atol = 0.05 * maximum(abs, d[:E_y])
        # The σ² correction is real: consumption's mean is shifted off the deterministic SS.
        @test abs(d[:E_y][2]) > 1e-3
    end

    @testset "simulate, moments and FEVD share one observation map" begin
        rbc = @model DSGEMod37 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.9
                σ = 0.02
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        sol = perturbation_solver(rbc; order=2)
        pss = pruned_state_space(sol)
        C, noise, d = M._pss_obs_map_2nd(pss)
        A, c, Var_z, E_z, Mx = M._pss_augmented_2nd(pss)

        # The linear-in-z map reproduces the pruned step exactly up to the bilinear x⊗ε term
        # that no C·z + noise·ε form can represent. Assert BOTH halves of that claim: the gap
        # is exactly the omitted second-order shock blocks, not an unexplained residual.
        rng = Random.Xoshiro(3)
        e = randn(rng, 40, 1)
        dev = M._pss_simulate_dev(pss, e)
        nv, nx = pss.nv, pss.nx
        xf = zeros(nx); xs = zeros(nx); zr = zeros(nx)
        gaps = Float64[]
        for t in 1:40
            zvec = vcat(xf, xs, vec(kron(xf, xf)))
            pred = C * zvec + noise * e[t, :] + d
            # the terms the augmented state cannot carry: ½·Hxx·(v⊗v) minus its x⊗x and the
            # (already-folded-in) mean of its ε⊗ε block
            vf = vcat(xf, e[t, :])
            kvf = kron(vf, vf)
            full = zeros(pss.n)
            for (k, si) in enumerate(pss.state_indices)
                full[si] = 0.5 * (pss.hxx[k, :]' * kvf)
            end
            for (k, ci) in enumerate(pss.control_indices)
                full[ci] = 0.5 * (pss.gxx[k, :]' * kvf)
            end
            xxonly = zeros(pss.n)
            hxx_xx = M._extract_xx_block(pss.hxx, nx, nv)
            gxx_xx = M._extract_xx_block(pss.gxx, nx, nv)
            kxx = vec(kron(xf, xf))
            for (k, si) in enumerate(pss.state_indices)
                xxonly[si] = 0.5 * (hxx_xx[k, :]' * kxx) +
                             0.5 * M._pss_ee_mean(pss.hxx, nx, nv, pss.n_eps)[k]
            end
            for (k, ci) in enumerate(pss.control_indices)
                xxonly[ci] = 0.5 * (gxx_xx[k, :]' * kxx) +
                             0.5 * M._pss_ee_mean(pss.gxx, nx, nv, pss.n_eps)[k]
            end
            @test pred + (full - xxonly) ≈ dev[t, :] atol = 1e-10
            push!(gaps, maximum(abs, dev[t, :] - pred))
            xf, xs, zr, _, _ = M._pss_step(pss, xf, xs, zr, e[t, :])
        end
        @test maximum(gaps) > 0            # this model DOES have shock blocks in hxx

        # A model whose shocks enter linearly has no such blocks, and the map is then exact.
        lin2 = @model DSGEMod38 begin
            @parameters ρ = 0.7 κ = 0.4 σ = 1.0
            @variables x, y
            @shocks ε
            @equations begin
                x[t] = ρ * x[t-1] + σ * ε[t]
                y[t] = κ * x[t-1]
            end
        end
        lin2 = compute_steady_state(lin2)
        pl = pruned_state_space(perturbation_solver(lin2; order=2))
        Cl, nl, dl = M._pss_obs_map_2nd(pl)
        devl = M._pss_simulate_dev(pl, e)
        xf = zeros(pl.nx); xs = zeros(pl.nx); zr = zeros(pl.nx)
        for t in 1:40
            @test Cl * vcat(xf, xs, vec(kron(xf, xf))) + nl * e[t, :] + dl ≈
                  devl[t, :] atol = 1e-10
            xf, xs, zr, _, _ = M._pss_step(pl, xf, xs, zr, e[t, :])
        end

        # With one shock, the unconditional FEVD attributes everything to it, and its variance
        # equals the total closed-form variance — i.e. FEVD and moments agree.
        fv = fevd(sol, 1; unconditional=true)
        @test all(≈(1.0; atol=1e-10), fv.proportions[:, 1, 1])
        mom = M._augmented_moments_2nd(sol; lags=[1])
        @test fv.decomposition[:, 1, 1] ≈ diag(mom[:Var_y]) rtol = 1e-8
    end
end

@testset "Determinacy-region mapping (#367, T268)" begin
    M = MacroEconometricModels

    # Textbook 3-equation NK model. Its determinacy frontier is analytic:
    #   determinate  ⇔  κ·(φ_π − 1) + (1 − β)·φ_y > 0
    # (Woodford's "generalized Taylor principle"), which is what every check below is
    # measured against rather than against the code's own output.
    nk = @model DSGEMod39 begin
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
    nk = compute_steady_state(nk)
    frontier(pp, py; beta=0.99, kappa=0.3) = kappa * (pp - 1) + (1 - beta) * py

    @testset "1-D sweep reproduces the Taylor-principle boundary" begin
        grid = range(0.0, 3.0; length=FAST ? 21 : 61)
        m = determinacy_region(nk; params=:φ_π, grids=grid)
        @test m isa DeterminacyMap
        @test m.params == [:φ_π]
        @test size(m.verdict) == (length(grid), 1)
        @test isempty(m.failures)
        # Every cell matches the closed-form frontier (φ_y = 0.5 held at its base value).
        for (i, pp) in enumerate(grid)
            abs(frontier(pp, 0.5)) < 1e-8 && continue      # skip the frontier itself
            @test m.verdict[i, 1] == (frontier(pp, 0.5) > 0 ? 1 : 0)
        end
        # ... and the located boundary sits within half a grid step of the analytic one.
        b = determinacy_boundary(m)
        @test length(b) == 1
        analytic = 1 - (1 - 0.99) * 0.5 / 0.3
        @test abs(b[1] - analytic) <= step(grid)
        # eu is the raw Sims pair, consistent with the verdict code
        @test m.eu[end, 1, :] == [1, 1]                     # φ_π = 3 ⇒ determinate
        @test m.eu[1, 1, :] == [1, 0]                       # φ_π = 0 ⇒ indeterminate
    end

    @testset "2-D sweep matches the analytic frontier cell by cell" begin
        g1 = range(0.0, 2.0; length=FAST ? 7 : 11)
        g2 = range(0.0, 4.0; length=FAST ? 5 : 9)
        m = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2))
        @test size(m.verdict) == (length(g1), length(g2))
        @test sort(unique(m.verdict)) == [0, 1]
        bad = 0
        for (i, pp) in enumerate(g1), (j, py) in enumerate(g2)
            abs(frontier(pp, py)) < 1e-8 && continue
            m.verdict[i, j] == (frontier(pp, py) > 0 ? 1 : 0) || (bad += 1)
        end
        @test bad == 0
        # The frontier slopes: a larger output response lowers the inflation response needed.
        imid = findmin(abs.(collect(g1) .- 1.0))[2]
        @test m.verdict[imid, 1] == 0 && m.verdict[imid, end] == 1
        @test_throws ArgumentError determinacy_boundary(m)   # a curve, not points
    end

    @testset "no stable solution is a distinct region" begin
        # div below the largest stable root leaves too few stable roots.
        m = determinacy_region(nk; params=:φ_π, grids=[1.5], div=0.5)
        @test m.verdict[1, 1] == DETERMINACY_CODES.no_solution
        @test m.eu[1, 1, 1] == 0
    end

    @testset "solve failures are marked, not fatal" begin
        # Nonlinear RBC: the steady state is solved numerically, so invalid capital shares
        # genuinely fail instead of merely changing the verdict.
        rbc = @model DSGEMod40 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.01
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        rbc = compute_steady_state(rbc)
        m = determinacy_region(rbc; params=:α, grids=[-0.5, 0.0, 0.36, 0.9, 1.0, 1.5])
        @test m.verdict[3, 1] == DETERMINACY_CODES.determinate    # the valid calibration
        @test count(==(DETERMINACY_CODES.failed), m.verdict) >= 3
        @test length(m.failures) == count(==(DETERMINACY_CODES.failed), m.verdict)
        @test all(k -> m.verdict[k...] == DETERMINACY_CODES.failed, keys(m.failures))
        @test all(!isempty, values(m.failures))
        @test m.eu[1, 1, :] == [-1, -1]                            # sentinel at failed cells
        # A failed cell is missing information, not a region: the step from "failed" to
        # "determinate" must not be reported as a determinacy boundary.
        @test isempty(determinacy_boundary(m))
        @test !isempty(sprint(report, m))
    end

    FAST || @testset "threaded equals serial" begin
        g1 = range(0.5, 2.0; length=7)
        g2 = range(0.0, 3.0; length=5)
        ms = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2))
        mt = determinacy_region(nk; params=(:φ_π, :φ_y), grids=(g1, g2), threaded=true)
        @test mt.verdict == ms.verdict
        @test mt.eu == ms.eu
    end

    @testset "argument validation and accessors" begin
        @test_throws ArgumentError determinacy_region(nk; params=:nope, grids=[1.0])
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_π),
                                                      grids=([1.0], [1.0]))
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_y, :κ),
                                                      grids=([1.0], [1.0], [1.0]))
        @test_throws ArgumentError determinacy_region(nk; params=:φ_π, grids=Float64[])
        @test_throws ArgumentError determinacy_region(nk; params=(:φ_π, :φ_y), grids=([1.0],))
        @test_throws ArgumentError determinacy_region(nk; params=:φ_π, grids=[1.0],
                                                      method=:bogus)
        @test determinacy_label(1) == "determinate"
        @test determinacy_label(0) == "indeterminate"
        @test determinacy_label(-1) == "no stable solution"
        @test determinacy_label(-2) == "solve failed"
        @test_throws ArgumentError determinacy_label(7)
        @test DETERMINACY_CODES.determinate == 1
    end

    @testset "base parameter vector is respected" begin
        # Holding φ_y at 0 moves the frontier to exactly φ_π = 1.
        nk_cs = MacroEconometricModels._economy_to_compiled_spec(nk.economy, nk)
        base = copy(nk_cs.param_values)
        base[:φ_y] = 0.0
        m = determinacy_region(nk, base; params=:φ_π, grids=[0.9, 0.99, 1.01, 1.1])
        @test vec(m.verdict) == [0, 0, 1, 1]
        @test m.base_values[:φ_y] == 0.0
        # and the default base reproduces the model's own values
        m2 = determinacy_region(nk; params=:φ_π, grids=[1.5])
        @test m2.base_values[:φ_y] == nk_cs.param_values[:φ_y]
    end

    @testset "report and show" begin
        m = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=FAST ? 11 : 21))
        s = sprint(show, m)
        @test occursin("DeterminacyMap", s) && occursin("determinate", s)
        r = sprint(report, m)
        @test occursin("Determinacy Region", r)
        @test occursin("Boundary at", r)
        @test occursin("D", r) && occursin("I", r)        # the ASCII map
        m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                grids=(range(0.0, 2.0; length=5), range(0.0, 2.0; length=4)))
        r2 = sprint(report, m2)
        @test occursin("rows:", r2) && occursin("cols:", r2)
    end

    @testset "plot_result renders both shapes" begin
        m1 = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=FAST ? 11 : 21))
        p1 = plot_result(m1)
        @test p1 isa MacroEconometricModels.PlotOutput
        @test occursin("dsge_determinacy", p1.html)
        m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                grids=(range(0.0, 2.0; length=6), range(0.0, 3.0; length=5)))
        p2 = plot_result(m2; title="NK determinacy")
        @test occursin("NK determinacy", p2.html)
        @test occursin("φ_y", p2.html)                     # second parameter labels the x axis
    end
end

@testset "Sparse/structured linear solution (#369, T270)" begin
    M = MacroEconometricModels

    # Multi-sector linear RE system: each sector carries a predetermined capital-like state and
    # a forward-looking price, coupled to a couple of neighbours. Sparse by construction.
    function multisector(ns; couple=2)
        n = 2ns
        f0 = zeros(n, n); f1 = zeros(n, n); fl = zeros(n, n); fe = zeros(n, 1)
        for i in 1:ns
            ki, pk = i, ns + i
            f0[ki, ki] = 1.0; f1[ki, ki] = -0.9; f0[ki, pk] = 0.1
            f0[pk, pk] = 1.0; fl[pk, pk] = -0.95; f1[pk, ki] = -0.3
            for j in 1:couple
                nb = mod1(i + j, ns)
                f1[ki, nb] = -0.02
                fl[pk, ns+nb] = -0.01
            end
        end
        fe[1, 1] = -1.0
        return (f0, f1, fl, fe)
    end

    @testset "sparse route reproduces the dense route" begin
        # The whole point: this is a performance path, not a semantics change. G, impact and
        # the determinacy verdict must all match the dense companion-QZ core.
        for ns in (5, 25, 60)
            f0, f1, fl, fe = multisector(ns)
            d = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false)
            s = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=true)
            @test s.G ≈ d.G atol = 1e-9
            @test s.impact ≈ d.impact atol = 1e-9
            @test s.eu == d.eu
            @test s.n_stable == d.n_stable
            @test s.residual < 1e-9
            @test s.sparse.reason == :converged
            @test s.sparse.iterations <= 15          # Newton converges quadratically
            @test s.sparse.spectral_radius < 1.0
        end
    end

    @testset "sparse route agrees on the package's own small models" begin
        # Forced onto the sparse path, the standard fixtures must come out identical — the
        # routing heuristic would send them to the dense core, so this checks the path itself
        # rather than the heuristic.
        for (f0, f1, fl, fe) in (
            (reshape([1.0], 1, 1), reshape([-0.9], 1, 1), reshape([0.0], 1, 1),
             reshape([-1.0], 1, 1)),                                     # backward AR(1)
            (reshape([1.0], 1, 1), reshape([0.0], 1, 1), reshape([-0.5], 1, 1),
             reshape([1.0], 1, 1)),                                      # pure forward
            ([0.5 1.0; 1.0 1.0], [-0.5 0.0; -1.5 0.0], [0.0 -1.0; 0.0 0.0],
             reshape([-0.01, -0.01], 2, 1)))                             # double unit root
            d = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false, cluster_tol=1e-12)
            s = M._solve_qz_quadratic(f0, f1, fl, fe; sparse=true, cluster_tol=1e-12)
            @test s.eu == d.eu
            @test s.G ≈ d.G atol = 1e-9
        end
    end

    @testset "routing sends small or dense models to the dense core" begin
        # Small and sparse → dense (the QZ is faster there; measured 0.21× at n = 100).
        for ns in (5, 25, 50)
            f0, f1, fl, fe = multisector(ns)
            @test !M._should_use_sparse_klein(f0, f1, fl)
            @test M._solve_qz_quadratic(f0, f1, fl, fe).sparse === nothing
        end
        # Large and sparse → sparse.
        f0, f1, fl, fe = multisector(250)
        @test M._should_use_sparse_klein(f0, f1, fl)
        @test M._solve_qz_quadratic(f0, f1, fl, fe).sparse !== nothing
        # Large but DENSE → dense, because the advantage vanishes without sparsity.
        rng = Random.Xoshiro(270)
        nd = 420
        f0d = Matrix{Float64}(4.0I, nd, nd) .+ 0.02 .* randn(rng, nd, nd)
        @test M._sparse_density(f0d, f0d, f0d) > 0.9
        @test !M._should_use_sparse_klein(f0d, 0.02 .* randn(rng, nd, nd),
                                          0.02 .* randn(rng, nd, nd))
    end

    @testset "an unstable solvent is rejected, not returned" begin
        # Newton finds A solvent, not necessarily the stable one. An explosive purely backward
        # model has no stable solvent, so the sparse route must decline and hand over.
        f0 = reshape([1.0], 1, 1); f1 = reshape([-1.5], 1, 1)
        fl = reshape([0.0], 1, 1); fe = reshape([-1.0], 1, 1)
        G, info = M._newton_solvent(f0, f1, fl; div=1.0 + 1e-8)
        @test G === nothing
        @test !info.ok
        @test info.reason == :unstable_solvent
        @test info.spectral_radius >= 1.0
        # Forcing sparse=true still yields the dense answer, with a warning.
        s = @test_logs (:warn,) match_mode = :any M._solve_qz_quadratic(
            f0, f1, fl, fe; sparse=true)
        @test s.eu == M._solve_qz_quadratic(f0, f1, fl, fe; sparse=false).eu
        @test s.sparse === nothing               # fell through to the dense core
    end

    @testset "argument validation and density helper" begin
        f0, f1, fl, fe = multisector(5)
        @test_throws ArgumentError M._solve_qz_quadratic(f0, f1, fl, fe; sparse=:bogus)
        @test M._sparse_density(zeros(4, 4)) == 0.0
        @test M._sparse_density(ones(4, 4)) == 1.0
        @test M._sparse_density(Matrix{Float64}(I, 4, 4)) == 0.25
        @test M._sparse_density() == 1.0                       # degenerate input is not "sparse"
        @test M._newton_solvent(zeros(0, 0), zeros(0, 0), zeros(0, 0))[2].reason == :empty
    end
end

@testset "Sims (2002) existence/uniqueness rank test (#366, T267)" begin
    M = MacroEconometricModels

    # The Blanchard-Kahn root count, reproduced verbatim from the pre-T267 implementation, so
    # the knife-edge tests below DEMONSTRATE the disagreement rather than merely asserting it.
    function bk_count_eu(Gamma0, Gamma1, Psi, Pi; div=1.0 + 1e-8)
        n = size(Gamma0, 1)
        F = schur(complex(Gamma0), complex(Gamma1))
        gev = [abs(F.S[i, i]) > eps(Float64) ? abs(F.T[i, i] / F.S[i, i]) : Inf for i in 1:n]
        sel = BitVector(gev .< div)
        Fo = ordschur(F, sel)
        nstab = count(sel); nunstab = n - nstab; Qp = Fo.Q'
        ev = [abs(Fo.S[i, i]) > eps(Float64) ? Fo.T[i, i] / Fo.S[i, i] : complex(Inf) for i in 1:n]
        eu = [0, 0]; n_fwd = size(Pi, 2)
        if n_fwd > 0 && nunstab > 0
            Q2Pi = Qp[nstab+1:n, :] * complex(Pi)
            Q2Psi = Qp[nstab+1:n, :] * complex(Psi)
            sv = svd(Q2Pi)
            rank_Q2Pi = count(s -> s > eps(Float64) * 1e6 * maximum(sv.S), sv.S)
            consistent = maximum(abs.(Q2Psi - Q2Pi * pinv(Q2Pi) * Q2Psi)) < 1e-8
            (consistent || rank_Q2Pi >= nunstab) && (eu[1] = 1)
            nfu = count(i -> !isinf(abs(ev[i])) && abs(ev[i]) >= div, 1:n)
            (nfu == n_fwd || (consistent && nfu <= n_fwd)) && (eu[2] = 1)
        elseif nunstab == 0
            eu = [1, 1]
        end
        return eu
    end
    sims_eu(G0, G1, Psi, Pi) = M.gensys(G0, G1, zeros(size(G0, 1)), Psi, Pi).eu

    # Textbook 3-equation New Keynesian model, written directly in Jacobian form.
    function nk_jacobians(phi_pi; beta=0.99, kappa=0.3)
        f0 = zeros(3, 3); fl = zeros(3, 3); f1 = zeros(3, 3); fe = zeros(3, 1)
        f0[1, 1] = 1.0; f0[1, 3] = 1.0; fl[1, 1] = -1.0; fl[1, 2] = -1.0   # IS
        f0[2, 2] = -1.0; f0[2, 1] = kappa; fl[2, 2] = beta                  # Phillips
        f0[3, 3] = -1.0; f0[3, 2] = phi_pi; fe[3, 1] = 1.0                  # Taylor rule
        return (f0, f1, fl, fe)
    end

    @testset "Taylor principle: determinate iff phi_pi > 1" begin
        for phi in (0.0, 0.5, 0.9, 1.01, 1.5, 3.0)
            r = M._solve_qz_quadratic(nk_jacobians(phi)...)
            @test r.eu == (phi > 1 ? [1, 1] : [1, 0])
            @test r.sims.n_expect == 2          # only pi and x carry leads; i does not
        end
        # The mechanism, not just the verdict: below the Taylor principle one expectational
        # error is left unconstrained by the unstable block.
        @test M._solve_qz_quadratic(nk_jacobians(0.5)...).sims.n_loose == 1
        @test M._solve_qz_quadratic(nk_jacobians(1.5)...).sims.n_loose == 0
    end

    @testset "pure forward model: determinate iff |a| < 1" begin
        # y_t = a·E_t[y_{t+1}] + e_t. Roots of -a·mu^2 + mu = 0 are 0 and 1/a, so the forward
        # root is stable exactly when |a| > 1 — and a stable forward root IS indeterminacy.
        for a in (0.5, 0.9, 1.5, 3.0)
            r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([0.0], 1, 1),
                                      reshape([-a], 1, 1), reshape([1.0], 1, 1))
            @test r.eu == (abs(a) < 1 ? [1, 1] : [1, 0])
        end
    end

    @testset "backward-looking model and existence failure" begin
        for rho in (0.5, 0.95)
            r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([-rho], 1, 1),
                                      reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
            @test r.eu == [1, 1]
            @test r.sims.n_expect == 0          # no leads ⇒ no expectational errors at all
            @test r.G[1, 1] ≈ rho rtol = 1e-10
        end
        # Explosive and purely backward: the shock drives the unstable block and there is no
        # expectational error to absorb it, so no bounded solution exists.
        r = M._solve_qz_quadratic(reshape([1.0], 1, 1), reshape([-1.5], 1, 1),
                                  reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test r.eu[1] == 0
        @test r.sims.existence_residual ≈ 1.0 rtol = 1e-10   # Q2·Psi entirely outside the span
    end

    @testset "knife edge: root count claims uniqueness that does not hold" begin
        # s1_t = 0.5·s1_{t-1} + Psi1·e + eta2   (stable block)
        # s2_t = 2.0·s2_{t-1} + Psi2·e + eta1   (unstable block)
        # Killing the unstable block pins eta1. eta2 is untouched by it yet moves s1 — a
        # sunspot. The root count sees one unstable root and two error columns and calls it
        # determinate; Sims's row-span condition catches the free direction.
        G0 = Matrix{Float64}(I, 2, 2); G1 = [0.5 0.0; 0.0 2.0]
        Pi = [0.0 1.0; 1.0 0.0]; Psi = reshape([1.0, 1.0], 2, 1)
        @test bk_count_eu(G0, G1, Psi, Pi) == [1, 1]      # the OLD verdict — wrong
        @test sims_eu(G0, G1, Psi, Pi) == [1, 0]          # the NEW verdict — correct
        s = M._sims_rank_eu(ordschur(schur(complex(G0), complex(G1)),
                                     BitVector([true, false])).Q', 1, complex(Psi), complex(Pi))
        @test s.n_loose == 1 && s.rank_Q2Pi == 1 && s.rank_Q1Pi == 1

        # Pi loads only on the stable row, Psi only on the unstable row: nothing can absorb the
        # shock. The old rule returned the incoherent [0,1] — "unique" but non-existent.
        Pi2 = reshape([1.0, 0.0], 2, 1); Psi2 = reshape([0.0, 1.0], 2, 1)
        @test bk_count_eu(G0, G1, Psi2, Pi2) == [0, 1]
        @test sims_eu(G0, G1, Psi2, Pi2) == [0, 0]
    end

    @testset "span condition is weaker than Sims's own full-row-rank test" begin
        # gensys.m tests rank(Q2·Pi) >= nunstab, which is sufficient but NOT necessary: with a
        # rank-deficient Q2·Pi a solution still exists whenever Q2·Psi lands inside the span.
        G0 = Matrix{Float64}(I, 3, 3); G1 = [0.5 0 0; 0 2.0 0; 0 0 3.0]
        Qp = ordschur(schur(complex(G0), complex(G1)), BitVector([true, false, false])).Q'
        Pi = reshape([0.0, 1.0, 1.0], 3, 1)
        inside = M._sims_rank_eu(Qp, 1, complex(reshape([0.0, 2.0, 2.0], 3, 1)), complex(Pi))
        @test inside.rank_Q2Pi == 1 && !inside.full_row_rank    # gensys.m would say "no"
        @test inside.eu[1] == 1                                  # the span condition says "yes"
        @test inside.existence_residual < 1e-12
        outside = M._sims_rank_eu(Qp, 1, complex(reshape([0.0, 1.0, -1.0], 3, 1)), complex(Pi))
        @test outside.eu[1] == 0
        @test outside.existence_residual > 0.1
    end

    @testset "agrees with the root count on generic models" begin
        # The count is a theorem under a rank condition; where the rank condition holds — i.e.
        # essentially always for randomly drawn systems — the two verdicts must coincide.
        rng = Random.Xoshiro(267)
        agree = 0; total = 0
        for _ in 1:300
            n = rand(rng, 1:4)
            f0 = Matrix{Float64}(I, n, n) .+ 0.3 .* randn(rng, n, n)
            r = try
                M._solve_qz_quadratic(f0, 0.3 .* randn(rng, n, n),
                                      0.3 .* randn(rng, n, n), randn(rng, n, 1))
            catch
                continue
            end
            total += 1
            agree += (r.eu == r.eu_count)
        end
        @test total > 250
        @test agree == total
    end

    @testset "scale-relative tolerances" begin
        # Rescaling equations by a diagonal matrix leaves the model unchanged, so the verdict
        # must not move. An absolute rank cutoff would fail this.
        for s in (1e-6, 1.0, 1e6)
            f0, f1, fl, fe = nk_jacobians(1.5)
            D = Diagonal([s, 1.0, 1 / s])
            @test M._solve_qz_quadratic(D * f0, D * f1, D * fl, D * fe).eu == [1, 1]
            f0i, f1i, fli, fei = nk_jacobians(0.5)
            @test M._solve_qz_quadratic(D * f0i, D * f1i, D * fli, D * fei).eu == [1, 0]
        end
        # _orth_basis cuts relative to the largest singular value, not an absolute floor.
        A = Diagonal([1.0, 1e-14]) * ones(2, 2)
        @test M._orth_basis(A, -1)[3] == 1
        @test M._orth_basis(1e-12 .* A, -1)[3] == 1          # same rank after uniform scaling
        @test M._orth_basis(Matrix(Diagonal([1.0, 0.5])), -1)[3] == 2
        @test M._orth_basis(zeros(0, 3), -1)[3] == 0
        # the returned bases really are orthonormal spans of the column/row spaces
        U, V, r = M._orth_basis([1.0 2.0; 2.0 4.0; 0.0 0.0], -1)
        @test r == 1                                          # rank-1 by construction
        @test U' * U ≈ Matrix{Float64}(I, 1, 1) atol = 1e-12
        @test V' * V ≈ Matrix{Float64}(I, 1, 1) atol = 1e-12
    end

    @testset "augmented Sims form matches the quadratic" begin
        f0, f1, fl, fe = nk_jacobians(1.5)
        G0, G1, Psi, Pi, fwd = M._sims_augmented_system(f0, f1, fl, fe)
        @test fwd == [1, 2]                       # only x and pi appear with a lead
        @test size(Pi, 2) == 2 && size(G0, 1) == 5
        # det(Gamma1 - mu*Gamma0) has the same finite roots as det(f_lead*mu^2 + f0*mu + f1)
        quad_roots = sort(filter(isfinite, abs.(
            M._solve_qz_quadratic(f0, f1, fl, fe).eigenvalues)))
        aug = eigvals(complex(G1), complex(G0))
        aug_roots = sort(filter(isfinite, abs.(aug)))
        @test length(aug_roots) >= 3
        for r in aug_roots
            @test minimum(abs.(quad_roots .- r)) < 1e-8
        end
        # a variable with no lead contributes no expectational error
        fl_none = zeros(3, 3)
        @test size(M._sims_augmented_system(f0, f1, fl_none, fe)[4], 2) == 0
    end

    @testset "defective double unit root resolves consistently" begin
        # det(f_lead·mu^2 + f0·mu + f1) = mu·(mu-1)^2 — a double root sitting exactly ON the
        # unit circle. The companion QZ splits such a root by about sqrt(eps) ~ 1e-8, which
        # straddles the default div = 1 + 1e-8 and makes the ROOT COUNT report a spurious
        # `n_stable == n`. The verdict must not depend on that accident.
        f0 = [0.5 1.0; 1.0 1.0]; f1 = [-0.5 0.0; -1.5 0.0]
        fl = [0.0 -1.0; 0.0 0.0]; fe = reshape([-0.01, -0.01], 2, 1)
        @test det(fl .* 1.0^2 .+ f0 .* 1.0 .+ f1) ≈ 0 atol = 1e-14   # mu = 1 is a root
        @test det(fl .* 0.0 .+ f1) ≈ 0 atol = 1e-14                   # mu = 0 is a root
        @test det(fl .* 4.0 .+ f0 .* 2.0 .+ f1) ≈ 2.0 rtol = 1e-12    # ... and only those

        # Not determinate on EITHER side of the knife edge.
        @test M._solve_qz_quadratic(f0, f1, fl, fe; div=0.99, cluster_tol=1e-12).eu == [0, 0]
        @test M._solve_qz_quadratic(f0, f1, fl, fe; div=1.01, cluster_tol=1e-12).eu == [1, 0]
        # ... and so also at the default div, where the root count is fooled into [1,1].
        r = M._solve_qz_quadratic(f0, f1, fl, fe; cluster_tol=1e-12)
        @test r.eu == [1, 0]
        @test r.eu_count == [1, 1]              # the artifact this test pins down
        @test r.sims.n_loose == 1               # eta is unconstrained: a sunspot
    end

    @testset "div is honored by the rank test" begin
        # y_t = 0.9·y_{t-1}: determinate at the default div, no stable solution once div < 0.9.
        args = (reshape([1.0], 1, 1), reshape([-0.9], 1, 1),
                reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test M._solve_qz_quadratic(args...).eu == [1, 1]
        @test M._solve_qz_quadratic(args...; div=0.5).eu == [0, 0]
    end

    @testset "solve() forwards div and rank_rtol to the rank test" begin
        spec = @model DSGEMod41 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        @test solve(spec; method=:gensys).eu == [1, 1]
        @test solve(spec; method=:gensys, div=0.5).eu == [0, 0]
        @test solve(spec; method=:gensys, rank_rtol=1e-6).eu == [1, 1]

        # rank_rtol reaches the rank test: an absurd tolerance accepts a span that the default
        # rejects. Asserted on the rank test itself, because `_solve_qz_quadratic` additionally
        # forces eu = [0,0] whenever n_stable < n — no stable solvent can be built at all then,
        # whatever the canonical form's rank conditions say — and that guard would mask this.
        explosive = (reshape([1.0], 1, 1), reshape([-1.5], 1, 1),
                     reshape([0.0], 1, 1), reshape([-1.0], 1, 1))
        @test M._sims_existence_uniqueness(explosive...; divhat=1.0 + 1e-8).eu[1] == 0
        @test M._sims_existence_uniqueness(explosive...; divhat=1.0 + 1e-8,
                                           rank_rtol=2.0).eu[1] == 1
        @test M._solve_qz_quadratic(explosive...; rank_rtol=2.0).eu == [0, 0]   # guard wins
    end
end

@testset "Exact AD derivative tensors (#212)" begin
    M = MacroEconometricModels
    # residual f = y_t - y_lag² - a·e  ⇒ ∂²f/∂y_lag² = -2 exactly; all other 2nd/3rd derivs 0
    spec = @model DSGEMod42 begin
        @parameters a = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = y[t-1]^2 + a * e[t]
        end
    end
    spec_ss = compute_steady_state(spec)
    cspec = M._economy_to_compiled_spec(spec, spec_ss)
    y_ss = cspec.steady_state
    @test M._compute_hessian(cspec, y_ss, :lag, :lag)[1, 1, 1] ≈ -2.0 atol = 1e-10
    @test abs(M._compute_hessian(cspec, y_ss, :current, :current)[1, 1, 1]) < 1e-12
    @test abs(M._compute_hessian(cspec, y_ss, :current, :lag)[1, 1, 1]) < 1e-12
    @test abs(M._third_derivative(cspec, y_ss, :lag, :lag, :lag)[1, 1, 1, 1]) < 1e-10
    # symmetry of the full Hessian tensor in its last two axes
    Hfull = M._full_hessian(cspec, y_ss)
    @test Hfull ≈ permutedims(Hfull, (1, 3, 2)) atol = 1e-12
    # build-once path returns all 10 blocks, consistent with the single-block slice
    allH = M._compute_all_hessians(cspec, y_ss)
    @test length(allH) == 10
    @test allH[(:lag, :lag)] ≈ M._compute_hessian(cspec, y_ss, :lag, :lag)
end

@testset "GMRES Sylvester residual guard (#215)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(215)
    n = 80
    nvd = 80                                   # total = 6400 > 5000 → matrix-free GMRES branch
    f_c = Matrix{Float64}(3.0I, n, n) .+ 0.02 .* randn(rng, n, n)   # diagonally dominant
    f_f = 0.02 .* randn(rng, n, n)
    Mkd = 0.02 .* randn(rng, n, n)
    RHS = randn(rng, n, nvd)
    # Default solve satisfies the Sylvester equation f_c·X + f_f·X·Mkd = -RHS
    X = M._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd)
    @test norm(f_c * X + f_f * (X * Mkd) + RHS) / norm(RHS) < 1e-6
    # The GMRES path is a FALLBACK since [T266] — :auto now solves this directly and never
    # reaches GMRES, so the guard is exercised by forcing the path. An unreachable tolerance
    # must still warn rather than silently return the last iterate.
    @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
        f_c, f_f, Mkd, RHS, n, nvd; sylvester_method=:gmres,
        gmres_max_outer=1, gmres_tol=1e-18)
    Xg = M._solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd; sylvester_method=:gmres)
    @test norm(f_c * Xg + f_f * (Xg * Mkd) + RHS) / norm(RHS) < 1e-6
    # rhs = 0 → zeros, not 0/0 = NaN (on both the default and the GMRES path)
    Z = M._solve_kronecker_sylvester(f_c, f_f, Mkd, zeros(n, nvd), n, nvd)
    @test all(iszero, Z)
    Zg = M._solve_kronecker_sylvester(f_c, f_f, Mkd, zeros(n, nvd), n, nvd;
                                      sylvester_method=:gmres)
    @test all(iszero, Zg)
end

@testset "Matrix-free Kronecker power (#225 part 1)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(1225)

    # _kron_power reproduces Julia's left-associative kron exactly.
    A = randn(rng, 4, 4)
    @test M._kron_power(A, 1) == A
    @test M._kron_power(A, 2) == kron(A, A)
    @test M._kron_power(A, 3) == kron(kron(A, A), A)

    # _apply_kron_power(X, M, d) == X * kron(M,…,M) to fp tol, for orders 1–3, without ever
    # forming the nv^d × nv^d Kronecker operator.
    for (nv, nrow) in ((3, 5), (6, 7), (8, 4))
        Mm = 0.2 .* randn(rng, nv, nv)
        for d in 1:3
            X = randn(rng, nrow, nv^d)
            ref = X * M._kron_power(Mm, d)
            got = M._apply_kron_power(X, Mm, d)
            @test size(got) == (nrow, nv^d)
            @test got ≈ ref rtol = 1e-10
        end
    end

    # The order-aware Sylvester solve equals the general method with an explicit Kronecker
    # power on the dense (small) branch — bit-identical, since both build the same operator.
    n, nv = 4, 3
    nv2 = nv^2                                    # total = 36 ≤ 5000 → dense
    f_c = Matrix{Float64}(3.0I, n, n) .+ 0.05 .* randn(rng, n, n)
    f_f = 0.05 .* randn(rng, n, n)
    Mm = 0.2 .* randn(rng, nv, nv)
    RHS = randn(rng, n, nv2)
    X_gen = M._solve_kronecker_sylvester(f_c, f_f, kron(Mm, Mm), RHS, n, nv2)
    X_ord = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nv2, 2)
    @test X_ord ≈ X_gen rtol = 1e-12

    # Large system (total > 5000) exercises the matrix-free GMRES matvec on a Kronecker power.
    n2, nvL = 80, 9
    nvL2 = nvL^2                                  # total = 6480 > 5000 → GMRES
    f_cL = Matrix{Float64}(3.0I, n2, n2) .+ 0.02 .* randn(rng, n2, n2)
    f_fL = 0.02 .* randn(rng, n2, n2)
    MmL = 0.1 .* randn(rng, nvL, nvL)
    RHSL = randn(rng, n2, nvL2)
    X_ordL = M._solve_kronecker_sylvester(f_cL, f_fL, MmL, RHSL, n2, nvL2, 2)
    resid = f_cL * X_ordL + f_fL * (X_ordL * kron(MmL, MmL)) + RHSL
    @test norm(resid) / norm(RHSL) < 1e-6
end

@testset "Generalized-Schur Sylvester solver (#365, T266)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(266)

    # Dense-Kronecker reference: [(I ⊗ A) + (C^{⊗d}' ⊗ B)] vec(X) = vec(D).
    function sylv_dense(A, B, C, D, d)
        nvd = size(C, 1)^d
        LHS = kron(Matrix{Float64}(I, nvd, nvd), A) + kron(M._kron_power(C, d)', B)
        return reshape(LHS \ vec(D), size(A, 1), nvd)
    end

    @testset "matches the dense Kronecker solve, orders 1-3" begin
        for (n, nv, d) in ((4, 3, 1), (4, 3, 2), (5, 3, 3), (6, 4, 2), (3, 5, 2), (7, 2, 3))
            A = Matrix{Float64}(3.0I, n, n) .+ 0.2 .* randn(rng, n, n)
            B = 0.3 .* randn(rng, n, n)
            C = 0.25 .* randn(rng, nv, nv)
            D = randn(rng, n, nv^d)
            X, info = M._kamenik_sylvester(A, B, C, D, d)
            @test info.ok
            @test info.residual < 1e-12
            @test X ≈ sylv_dense(A, B, C, D, d) rtol = 1e-9
        end
    end

    @testset "complex spectra in both factors" begin
        # Rotation blocks give purely complex eigenvalues — the 2×2 blocks that the REAL Schur
        # form of Kamenik (2005) has to special-case. The complex Schur form used here has no
        # 2×2 blocks at all, so this must be as accurate as the real-spectrum case above.
        rot(th, r) = r .* [cos(th) -sin(th); sin(th) cos(th)]
        C = [rot(0.7, 0.5) zeros(2, 2); zeros(2, 2) rot(1.3, 0.4)]
        B = [rot(0.9, 0.6) zeros(2, 2); zeros(2, 2) rot(2.1, 0.3)]
        A = Matrix{Float64}(I, 4, 4)
        @test all(!isreal, eigvals(C))       # the premise: no real eigenvalue anywhere
        @test all(!isreal, eigvals(B))
        for d in 1:3
            D = randn(rng, 4, 4^d)
            X, info = M._kamenik_sylvester(A, B, C, D, d)
            @test info.ok
            @test X ≈ sylv_dense(A, B, C, D, d) rtol = 1e-9
        end
    end

    @testset "singular A — the QZ pencil solves what A\\B cannot" begin
        # Kamenik's published algorithm forms A⁻¹B, so a singular A kills it outright. Working
        # on the (A, B) pencil instead keeps the solve exact even at rank(A) = 0, and f_c IS
        # singular for any model with a purely static or purely forward-looking equation.
        Bs = Matrix{Float64}(I, 3, 3)
        Cs = 0.3 .* Matrix{Float64}(I, 2, 2)
        for As in (Float64[1 0 0; 0 0 0; 0 0 0], zeros(3, 3), Float64[1 2 0; 2 4 0; 0 0 1])
            @test det(As) == 0                        # the premise
            for d in (1, 2)
                D = randn(rng, 3, 2^d)
                X, info = M._kamenik_sylvester(As, Bs, Cs, D, d)
                @test info.ok
                @test X ≈ sylv_dense(As, Bs, Cs, D, d) rtol = 1e-9
            end
        end
    end

    @testset "singular equation is reported, not returned" begin
        # A = I, B = μI, C = λI  ⇒  (1 + μλᵈ)·X = D, singular exactly at μ = -λ^{-d}.
        lam, d = 0.5, 2
        A = Matrix{Float64}(I, 3, 3)
        C = lam .* Matrix{Float64}(I, 2, 2)
        D = randn(rng, 3, 4)
        Xs, infos = M._kamenik_sylvester(A, (-1 / lam^d) .* Matrix{Float64}(I, 3, 3), C, D, d)
        @test Xs === nothing
        @test !infos.ok
        @test infos.reason == :near_singular
        # Just off the singularity it solves, and matches the closed form.
        mu = -0.5 / lam^d
        X2, info2 = M._kamenik_sylvester(A, mu .* Matrix{Float64}(I, 3, 3), C, D, d)
        @test info2.ok
        @test X2 ≈ D ./ (1 + mu * lam^d) rtol = 1e-12
        # A wholly singular pencil is reported rather than throwing.
        Xn, infon = M._kamenik_sylvester(zeros(2, 2), zeros(2, 2), C, randn(rng, 2, 4), 2)
        @test Xn === nothing && !infon.ok
    end

    @testset "all four _solve_kronecker_sylvester paths agree" begin
        n, nv, order = 4, 3, 2
        nvd = nv^order
        f_c = Matrix{Float64}(3.0I, n, n) .+ 0.05 .* randn(rng, n, n)
        f_f = 0.05 .* randn(rng, n, n)
        Mm = 0.2 .* randn(rng, nv, nv)
        RHS = randn(rng, n, nvd)
        ref = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nvd, order;
                                           sylvester_method=:dense)
        for meth in (:auto, :kamenik, :gmres)
            X = M._solve_kronecker_sylvester(f_c, f_f, Mm, RHS, n, nvd, order;
                                             sylvester_method=meth)
            @test X ≈ ref rtol = 1e-8
            @test norm(f_c * X + f_f * (X * kron(Mm, Mm)) + RHS) / norm(RHS) < 1e-8
        end
        @test_throws ArgumentError M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:bogus)

        # An unreachable acceptance tolerance forces the certify-or-fall-back branch on a
        # perfectly well-conditioned system: :auto must warn and hand off, :kamenik must warn
        # and keep its own answer, and BOTH must still return the right solution.
        Xa = @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:auto, sylvester_tol=1e-30)
        @test Xa ≈ ref rtol = 1e-8
        Xk = @test_logs (:warn,) match_mode = :any M._solve_kronecker_sylvester(
            f_c, f_f, Mm, RHS, n, nvd, order; sylvester_method=:kamenik, sylvester_tol=1e-30)
        @test Xk ≈ ref rtol = 1e-8
    end

    @testset "n > 50 where the dense form is infeasible" begin
        # n·nv³ = 60·1000 = 60000 ⇒ the vectorized operator is 60000² Float64 = 28.8 GB.
        # The direct solve runs in milliseconds and certifies its own residual.
        n, nv, order = 60, 10, 3
        nvd = nv^order
        f_c = Matrix{Float64}(3.0I, n, n) .+ 0.02 .* randn(rng, n, n)
        f_f = 0.02 .* randn(rng, n, n)
        Mm = 0.1 .* randn(rng, nv, nv)
        RHS = randn(rng, n, nvd)
        X, info = M._kamenik_sylvester(f_c, f_f, Mm, -RHS, order)
        @test info.ok
        @test info.residual < 1e-10
        @test size(X) == (n, nvd)
        # Verified matrix-free — kron(Mm,Mm,Mm) is 1000×1000 here, but X·(·) never forms it.
        @test norm(f_c * X + f_f * M._apply_kron_power(X, Mm, order) + RHS) / norm(RHS) < 1e-10
    end

    @testset "Bartels-Stewart Lyapunov" begin
        for n in (1, 2, 5, 12, 30)
            Araw = randn(rng, n, n)
            A = 0.7 .* Araw ./ maximum(abs.(eigvals(Araw)))     # spectral radius exactly 0.7
            Bm = randn(rng, n, 3)
            Qm = Bm * Bm'
            P, info = M._bartels_stewart_dlyap(A, Qm)
            @test info.ok
            @test info.residual < 1e-12
            @test P == P'                                        # exactly symmetric
            @test minimum(eigvals(Symmetric(P))) > -1e-10        # PSD
            # matches BOTH the doubling solver and the dense Kronecker solve
            @test P ≈ M._dlyap_doubling(A, Qm) rtol = 1e-8
            Pk = reshape((Matrix{Float64}(I, n * n, n * n) - kron(A, A)) \ vec(Qm), n, n)
            @test P ≈ Pk rtol = 1e-8
        end
    end

    @testset "Lyapunov: closed forms" begin
        # scalar AR(1): σ² / (1 - ρ²)
        P, info = M._bartels_stewart_dlyap(reshape([0.9], 1, 1), reshape([1.0], 1, 1))
        @test info.ok
        @test P[1, 1] ≈ 1 / (1 - 0.81) rtol = 1e-12
        # complex-conjugate pair: a rotation of radius r has P = Q/(1-r²) when Q = I
        r, th = 0.8, 0.6
        A = r .* [cos(th) -sin(th); sin(th) cos(th)]
        P2, info2 = M._bartels_stewart_dlyap(A, Matrix{Float64}(I, 2, 2))
        @test info2.ok
        @test P2 ≈ Matrix{Float64}(I, 2, 2) ./ (1 - r^2) rtol = 1e-12
        # zero driving term ⇒ zero covariance
        P3, _ = M._bartels_stewart_dlyap(A, zeros(2, 2))
        @test all(iszero, P3)
        @test size(M._bartels_stewart_dlyap(zeros(0, 0), zeros(0, 0))[1]) == (0, 0)
    end

    @testset "_dlyap agrees with doubling and survives a near unit root" begin
        for rho in (0.5, 0.99, 0.9999)
            n = 6
            Araw = randn(rng, n, n)
            A = rho .* Araw ./ maximum(abs.(eigvals(Araw)))
            Bm = randn(rng, n, 2)
            Qm = Bm * Bm'
            P = M._dlyap(A, Qm)
            @test norm(A * P * A' + Qm - P) / norm(Qm) < 1e-8
            @test P ≈ M._dlyap_doubling(A, Qm) rtol = 1e-6
        end
    end

    @testset "solve_lyapunov unchanged through the new path" begin
        @test M.solve_lyapunov(reshape([0.9], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈
              1 / (1 - 0.81) rtol = 1e-10
        G1 = [0.5 0.1; -0.2 0.6]
        imp = randn(Random.Xoshiro(2661), 2, 2)
        Sig = M.solve_lyapunov(G1, imp)
        @test Sig ≈ G1 * Sig * G1' + imp * imp' rtol = 1e-10
        @test Sig == Sig'
        @test_throws ArgumentError M.solve_lyapunov(reshape([1.0], 1, 1), reshape([1.0], 1, 1))
    end

    @testset "order-2/3 perturbation coefficients are solver-independent" begin
        # The regression that matters: a real model solved through :kamenik and through the
        # historical :dense path must give the same policy tensors, hence the same IRFs.
        spec = @model DSGEMod43 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.01
            end
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t-1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
            end
        end
        spec = compute_steady_state(spec)
        for order in (2, 3)
            sk = perturbation_solver(spec; order=order, sylvester_method=:kamenik)
            sd = perturbation_solver(spec; order=order, sylvester_method=:dense)
            @test sk.hxx ≈ sd.hxx rtol = 1e-7
            @test sk.gxx ≈ sd.gxx rtol = 1e-7
            @test sk.hσσ ≈ sd.hσσ rtol = 1e-7
            if order == 3
                @test sk.hxxx ≈ sd.hxxx rtol = 1e-7
                @test sk.gxxx ≈ sd.gxxx rtol = 1e-7
            end
            @test irf(sk, 12).values ≈ irf(sd, 12).values rtol = 1e-7
        end
        # and reachable through solve(), which used to drop every kwarg but `order`
        ss = solve(spec; method=:perturbation, order=2, sylvester_method=:kamenik)
        @test ss.hxx ≈ perturbation_solver(spec; order=2).hxx rtol = 1e-7
    end
end

@testset "Smolyak grid unisolvency (#218)" begin
    M = MacroEconometricModels
    # nodes and polynomial multi-index set come from the SAME combination loop ⇒ square
    for (nx, mu) in ((2, 1), (2, 2), (2, 3), (3, 2))
        nodes, mi = M._smolyak_grid(nx, mu)
        @test size(mi, 1) == size(nodes, 1)
    end
    # d=2, μ=1 index pin: the collinear (1,1) is absent; (2,0)/(0,2) are present
    _, mi = M._smolyak_grid(2, 1)
    rows = [mi[i, :] for i in 1:size(mi, 1)]
    @test [1, 1] ∉ rows
    @test [2, 0] ∈ rows
    @test [0, 2] ∈ rows
end

@testset "Anisotropic + adaptive Smolyak (#357/T258)" begin
    M = MacroEconometricModels

    @testset "isotropic regression: node/basis counts unchanged" begin
        # Pinned against the pre-#357 builder (verified bit-identical on nodes AND
        # multi-indices for nx=1..4, mu=0..4).
        expected = Dict((1, 0) => 1, (1, 1) => 3, (1, 2) => 5, (1, 3) => 9, (1, 4) => 17,
                        (2, 0) => 1, (2, 1) => 5, (2, 2) => 13, (2, 3) => 29, (2, 4) => 65,
                        (3, 0) => 1, (3, 1) => 7, (3, 2) => 25, (3, 3) => 69, (3, 4) => 177,
                        (4, 0) => 1, (4, 1) => 9, (4, 2) => 41, (4, 3) => 137)
        for ((nx, mu), n_exp) in expected
            nodes, mi = M._smolyak_grid(nx, mu)
            @test size(nodes, 1) == n_exp
            @test size(mi, 1) == n_exp        # square by construction (#218)
            @test size(nodes, 2) == nx
        end
        # a scalar mu and the equivalent constant vector are the same grid
        for (nx, mu) in ((2, 3), (3, 2))
            ns, ms = M._smolyak_grid(nx, mu)
            nv, mv = M._smolyak_grid(nx, fill(mu, nx))
            @test ns == nv
            @test ms == mv
        end
    end

    @testset "admissible level set == the |α|₁/anisotropic rule (brute force)" begin
        # isotropic: |l|₁ ≤ μ
        for nx in 1:3, mu in 0:3
            lv = M._smolyak_admissible_levels(fill(mu, nx))
            brute = sort([collect(t) for t in vec(collect(Iterators.product(ntuple(_ -> 0:mu, nx)...)))
                          if sum(t) <= mu])
            @test lv == brute
        end
        # anisotropic: Σ l_k/μ_k ≤ 1, tested in exact rational arithmetic
        for muv in ([1, 3], [3, 1], [2, 4], [1, 2, 4], [0, 3])
            nx = length(muv)
            lv = M._smolyak_admissible_levels(muv)
            brute = Vector{Vector{Int}}()
            for t in Iterators.product(ntuple(k -> 0:muv[k], nx)...)
                l = collect(t)
                any(k -> muv[k] == 0 && l[k] > 0, 1:nx) && continue
                s = sum(muv[k] == 0 ? 0 // 1 : l[k] // muv[k] for k in 1:nx)
                s <= 1 && push!(brute, l)
            end
            @test lv == sort(brute)
        end
        # the set is downward closed — the property the combination technique needs
        for muv in ([1, 3], [2, 4], [1, 2, 4])
            lv = M._smolyak_admissible_levels(muv)
            S = Set(lv)
            for l in lv, k in eachindex(l)
                l[k] == 0 && continue
                b = copy(l); b[k] -= 1
                @test b in S
            end
        end
        @test_throws ArgumentError M._smolyak_level_vector(2, -1)
        @test_throws ArgumentError M._smolyak_level_vector(3, [1, 2])
        @test_throws ArgumentError M._smolyak_level_vector(2, [1, -2])
    end

    @testset "combination coefficients (Gerstner-Griebel == closed form)" begin
        for nx in 1:4, mu in 0:4
            lv = M._smolyak_admissible_levels(fill(mu, nx))
            c = M._smolyak_combination_coefficients(lv)
            @test sum(c) == 1
            for (i, l) in enumerate(lv)
                k = mu - sum(l)
                @test c[i] == (-1)^k * binomial(nx - 1, k)
            end
        end
        # the general rule still sums to 1 on anisotropic (and hence adaptive) sets
        for muv in ([1, 3], [3, 1], [2, 4], [1, 2, 4])
            lv = M._smolyak_admissible_levels(muv)
            @test sum(M._smolyak_combination_coefficients(lv)) == 1
        end
    end

    @testset "anisotropic grids stay unisolvent" begin
        for muv in ([1, 3], [3, 1], [2, 4], [1, 2, 3])
            nodes, mi = M._smolyak_grid(length(muv), muv)
            B = M._chebyshev_basis_multi(nodes, mi)
            @test size(B, 1) == size(B, 2)
            @test cond(B) < 1e3
        end
    end

    @testset "resolution lands in the requested dimension" begin
        _, mi31 = M._smolyak_grid(2, [3, 1])
        _, mi13 = M._smolyak_grid(2, [1, 3])
        @test vec(maximum(mi31; dims=1)) == [8, 2]
        @test vec(maximum(mi13; dims=1)) == [2, 8]
        nodes31, _ = M._smolyak_grid(2, [3, 1])
        @test length(unique(round.(nodes31[:, 1]; digits=12))) == 9
        @test length(unique(round.(nodes31[:, 2]; digits=12))) == 3
    end

    @testset "anisotropic beats isotropic per node on anisotropic curvature" begin
        # f is sharp in x and near-linear in y
        f(x, y) = exp(-(2.5x)^2) * (1 + 0.05y)
        tp = vec([[x y] for x in range(-1, 1; length=41), y in range(-1, 1; length=41)])
        Xt = reduce(vcat, tp)
        ft = [f(Xt[i, 1], Xt[i, 2]) for i in 1:size(Xt, 1)]
        function interp_err(muv)
            nodes, mi = M._smolyak_grid(2, muv)
            B = M._chebyshev_basis_multi(nodes, mi)
            c = B \ [f(nodes[i, 1], nodes[i, 2]) for i in 1:size(nodes, 1)]
            return maximum(abs.(M._chebyshev_basis_multi(Xt, mi) * c .- ft)), size(nodes, 1)
        end
        e_iso, n_iso = interp_err([3, 3])
        e_ani, n_ani = interp_err([4, 2])
        @test n_ani == n_iso == 29          # matched node budget
        @test e_ani < e_iso                 # 1.14e-2 vs 2.97e-2
        # and a *cheaper* anisotropic grid still beats a coarser isotropic one
        e_small, n_small = interp_err([3, 1])
        e_iso2, n_iso2 = interp_err([2, 2])
        @test n_small < n_iso2              # 11 < 13
        @test e_small < e_iso2              # 6.4e-2 vs 2.5e-1
    end

    @testset "forward neighbours keep the set downward closed" begin
        lv = M._smolyak_admissible_levels([1, 1])
        cands = M._smolyak_forward_neighbours(lv)
        @test !isempty(cands)
        @test all(c -> !(c in Set(lv)), cands)
        for c in cands
            grown = sort(vcat(lv, [c]))
            S = Set(grown)
            for l in grown, k in eachindex(l)
                l[k] == 0 && continue
                b = copy(l); b[k] -= 1
                @test b in S
            end
        end
        # every candidate adds at least one genuinely new node
        existing = Set(round.(Vector{Float64}(M._smolyak_grid(2, [1, 1])[1][j, :]); digits=14)
                       for j in 1:size(M._smolyak_grid(2, [1, 1])[1], 1))
        for c in cands
            @test any(p -> !(p in existing), M._smolyak_block_nodes(c))
        end
    end

    @testset "_pad_coefficients is an exact carry-over" begin
        _, mi_small = M._smolyak_grid(2, [1, 1])
        _, mi_big = M._smolyak_grid(2, [2, 2])
        rows_small = Set(mi_small[i, :] for i in 1:size(mi_small, 1))
        @test all(r in Set(mi_big[i, :] for i in 1:size(mi_big, 1)) for r in rows_small)
        old = randn(Random.Xoshiro(258), 3, size(mi_small, 1))
        new = M._pad_coefficients(old, mi_small, mi_big)
        @test size(new) == (3, size(mi_big, 1))
        lookup = Dict(mi_big[i, :] => i for i in 1:size(mi_big, 1))
        for k in 1:size(mi_small, 1)
            @test new[:, lookup[mi_small[k, :]]] == old[:, k]
        end
        @test sum(abs, new) ≈ sum(abs, old)   # zeros everywhere else
    end

    @testset "solver: anisotropic keyword and reported level set" begin
        spec = @model DSGEMod44 begin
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

        sol_iso = collocation_solver(spec; grid=:smolyak, smolyak_mu=2, max_iter=60)
        @test sol_iso.converged
        @test size(sol_iso.smolyak_levels, 2) == 2
        @test vec(maximum(sol_iso.smolyak_levels; dims=1)) == [2, 2]
        @test sol_iso.refinements == 0
        @test isnan(sol_iso.euler_error)          # not measured unless adaptive

        sol_ani = collocation_solver(spec; grid=:smolyak, smolyak_mu=[3, 1], max_iter=60)
        @test sol_ani.converged
        @test vec(maximum(sol_ani.smolyak_levels; dims=1)) == [3, 1]
        @test size(sol_ani.collocation_nodes, 1) == sol_ani.n_basis

        # tensor grids report no level set
        sol_ten = collocation_solver(spec; grid=:tensor, degree=3, max_iter=60)
        @test size(sol_ten.smolyak_levels) == (0, 0)
        @test isnan(sol_ten.euler_error)
    end

    @testset "adaptive refinement reduces the reported Euler error" begin
        spec = @model DSGEMod45 begin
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

        base = collocation_solver(spec; grid=:smolyak, smolyak_mu=1, max_iter=60)
        e_base = max_euler_error(base; n_test=200, rng=Random.Xoshiro(7))

        sol = @test_logs (:warn, r"Adaptive refinement finished") match_mode = :any (
            collocation_solver(spec; grid=:smolyak, smolyak_mu=1, adaptive=true,
                               euler_tol=1e-8, max_nodes=200, max_refinements=6,
                               n_euler_test=100, max_iter=60,
                               rng=Random.Xoshiro(7)))
        @test sol.converged
        @test sol.refinements > 0
        @test size(sol.collocation_nodes, 1) > size(base.collocation_nodes, 1)
        # T159: kept — beats-base + ≈ max_euler_error pins guard the reported accuracy.
        @test isfinite(sol.euler_error)
        @test sol.euler_error < e_base                       # 1.3e-4 vs 1.2e-2

        # the reported accuracy is the same statistic `max_euler_error` computes
        e_ind = max_euler_error(sol; n_test=200, rng=Random.Xoshiro(7))
        @test isapprox(e_ind, sol.euler_error; rtol=0.5)

        # beats the isotropic grid it would otherwise have to pay for
        iso3 = collocation_solver(spec; grid=:smolyak, smolyak_mu=3, max_iter=60)
        e_iso3 = max_euler_error(iso3; n_test=200, rng=Random.Xoshiro(7))
        @test size(sol.collocation_nodes, 1) <= size(iso3.collocation_nodes, 1)
        @test sol.euler_error < e_iso3                       # 1.3e-4 vs 2.1e-4

        # honest stop: the node budget is respected
        capped = collocation_solver(spec; grid=:smolyak, smolyak_mu=1, adaptive=true,
                                    euler_tol=1e-14, max_nodes=15, max_refinements=10,
                                    n_euler_test=40, max_iter=40,
                                    rng=Random.Xoshiro(7))
        @test size(capped.collocation_nodes, 1) <= 15
    end

    @testset "refinement adds nodes only where the residual is large" begin
        # `z` appears in no equation but its own law of motion, so the equilibrium residuals
        # are exactly flat in z and no refinement should ever buy resolution there.
        spec = @model DSGEMod46 begin
            @parameters begin
                β = 0.99
                α = 0.36
                δ = 0.025
                ρ = 0.95
                σ = 0.007
                ρz = 0.8
                σz = 0.01
            end
            @variables c, k, a, z
            @shocks ε, εz
            @equations begin
                1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
                c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
                a[t] = ρ * a[t-1] + σ * ε[t]
                z[t] = ρz * z[t-1] + σz * εz[t]
            end
        end
        spec = compute_steady_state(spec)

        sol = collocation_solver(spec; grid=:smolyak, smolyak_mu=1, adaptive=true,
                                 euler_tol=1e-10, max_nodes=120, max_refinements=6,
                                 n_euler_test=60, max_iter=60,
                                 rng=Random.Xoshiro(11))
        names = string.(spec.economy.compiled.endog)[sol.state_indices]
        zi = findfirst(==("z"), names)
        @test zi !== nothing
        lv = vec(maximum(sol.smolyak_levels; dims=1))
        others = lv[setdiff(1:length(lv), zi)]
        @test sol.refinements > 0
        @test lv[zi] == 1                    # unchanged from the isotropic μ=1 start
        @test maximum(others) > lv[zi]       # every refinement went into (k, a)
        @test length(unique(round.(sol.collocation_nodes[:, zi]; digits=12))) == 3
    end

    @testset "adaptive requires a Smolyak grid" begin
        spec = @model DSGEMod47 begin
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
        @test_throws ArgumentError collocation_solver(spec; grid=:tensor, adaptive=true)
        # grid=:auto upgrades to Smolyak when adaptivity is requested
        sol = collocation_solver(spec; adaptive=true, euler_tol=1e-6, max_refinements=1,
                                 n_euler_test=20, max_iter=30, rng=Random.Xoshiro(1))
        @test sol.grid_type == :smolyak
    end

    @testset "pfi accepts the anisotropic level vector" begin
        spec = @model DSGEMod48 begin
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
        s = pfi_solver(spec; grid=:smolyak, smolyak_mu=[2, 1], max_iter=40)
        @test vec(maximum(s.smolyak_levels; dims=1)) == [2, 1]
        @test s.degree == 2
        s_iso = pfi_solver(spec; grid=:smolyak, smolyak_mu=2, max_iter=40)
        @test s_iso.degree == 2
        @test size(s_iso.smolyak_levels, 2) == 2
    end
end

@testset "Lyapunov doubling (#220)" begin
    M = MacroEconometricModels
    # scalar AR(1): Σ = s²/(1-a²)
    @test M.solve_lyapunov(reshape([0.9], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈ 1 / (1 - 0.81) rtol = 1e-10
    # near-unit-root does NOT throw (a=0.999 → ≈500.25)
    @test M.solve_lyapunov(reshape([0.999], 1, 1), reshape([1.0], 1, 1))[1, 1] ≈ 1 / (1 - 0.999^2) rtol = 1e-8
    # matrix case: doubling matches the dense kron solution
    rng = Random.Xoshiro(220)
    n = 6
    G = randn(rng, n, n)
    G ./= (2 * opnorm(G))                       # spectral radius ≤ 0.5 < 1
    Bm = randn(rng, n, 2)
    Sig = M.solve_lyapunov(G, Bm)
    Q = Bm * Bm'
    Sig_ref = reshape((Matrix{Float64}(I, n * n, n * n) - kron(G, G)) \ vec(Q), n, n)
    @test Sig ≈ (Sig_ref + Sig_ref') / 2 rtol = 1e-8
    @test issymmetric(Sig)
    # genuine unit root → throw (no unconditional covariance)
    @test_throws ArgumentError M.solve_lyapunov(reshape([1.0], 1, 1), reshape([1.0], 1, 1))
end

@testset "Steady-state residual guard + cached eigenvalues (#214/#224)" begin
    M = MacroEconometricModels
    # #214: a nonlinear model with NO real steady state (y = y² + 1) must be rejected, not
    # returned as a silently-wrong SS.
    spec_bad = @model DSGEMod49 begin
        @parameters c = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = y[t-1]^2 + c + ε[t]
        end
    end
    @test_throws M.DSGESolveError compute_steady_state(spec_bad)

    # #816: infeasible SS must be DSGESolveError, not LinearSolve world-age MethodError
    spec_816 = @model DSGEMod50 begin
        @parameters sigma = 0.01
        @variables Y
        @shocks e
        @equations begin
            Y[t] = Y[t-1]^2 + 2 + sigma * e[t]
        end
    end
    err816 = try
        compute_steady_state(spec_816)
        nothing
    catch e
        e
    end
    @test err816 isa M.DSGESolveError
    @test occursin("did not converge", sprint(showerror, err816)) ||
          occursin("equilibrium conditions", sprint(showerror, err816))
    @test !(err816 isa MethodError)

    # S-17 (#224): is_stable / show read the cached eigenvalues, equal to recomputing eigvals(G1)
    spec = @model DSGEMod51 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    @test maximum(abs.(sol.eigenvalues)) ≈ maximum(abs.(eigvals(sol.G1)))
    @test M.is_stable(sol) == (maximum(abs.(eigvals(sol.G1))) < 1.0)
    @test M.is_stable(sol)
end

@testset "Solvers route through companion-QZ core (T112 #211)" begin
    # For a forward-looking model the raw gensys pencil drops the lead Jacobian and mis-counts
    # determinacy; the perturbation/projection solvers now route through _solve_qz_quadratic, so
    # their determinacy flag matches solve(:gensys).
    spec = @model DSGEMod52 begin
        @parameters β = 0.5
        @variables x
        @shocks ε
        @equations begin
            x[t] = β * x[t+1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sg = solve(spec; method=:gensys)
    sp = solve(spec; method=:perturbation)
    @test sp.eu == sg.eu
    @test sp.eu == [1, 1]

    # a persistent forward+backward model exercises a nonzero routed solution
    spec2 = @model DSGEMod53 begin
        @parameters ρ = 0.7 β = 0.3
        @variables y
        @shocks e
        @equations begin
            y[t] = ρ * y[t-1] + β * y[t+1] + e[t]
        end
    end
    spec2 = compute_steady_state(spec2)
    @test solve(spec2; method=:perturbation).eu == solve(spec2; method=:gensys).eu == [1, 1]
end

@testset "Gensys: default method" begin
    spec = @model DSGEMod54 begin
        @parameters ρ = 0.9
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec)  # should default to :gensys
    @test sol.method == :gensys
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 6: Blanchard-Kahn
# ─────────────────────────────────────────────────────────────────────────────

@testset "BK: AR(1) model" begin
    spec = @model DSGEMod55 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:blanchard_kahn)
    @test sol isa DSGESolution{Float64}
    @test is_determined(sol)
    @test sol.G1[1,1] ≈ 0.9 atol=1e-4
    @test sol.method == :blanchard_kahn
end

@testset "BK: agrees with gensys" begin
    spec = @model DSGEMod56 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol_g = solve(spec; method=:gensys)
    sol_bk = solve(spec; method=:blanchard_kahn)
    @test sol_g.G1 ≈ sol_bk.G1 atol=1e-4
    @test sol_g.impact ≈ sol_bk.impact atol=1e-4
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 7: Perfect Foresight
# ─────────────────────────────────────────────────────────────────────────────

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
    pf = solve(spec; method=:perfect_foresight, T_periods=T_periods, shock_path=shocks)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=T_periods)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=T_periods, shock_path=shocks)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=T_periods, shock_path=shocks)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=10)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=10)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=30, shock_path=shocks,
               solver=:native)
    @test pf isa PerfectForesightPath{Float64}
    @test pf.converged
    @test pf.deviations[1, 1] ≈ 1.0 atol=0.1
    if !MacroEconometricModels._nonlinearsolve_available()
        @test_throws ArgumentError solve(spec; method=:perfect_foresight, T_periods=10,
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
    pf = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks,
               constraints=[variable_bound(:y, lower=-5.0)])
    @test pf isa PerfectForesightPath
    @test pf.converged
    @test all(pf.path[:, 1] .>= -5.0 - 1e-4)
    # Matches unconstrained
    pf_unc = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=30, shock_path=shocks,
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

# ─────────────────────────────────────────────────────────────────────────────
# Section 9: GMM Estimation
# ─────────────────────────────────────────────────────────────────────────────

@testset "IRF matching: recover AR(1) parameter" begin
    _suppress_warnings() do
    # True model: y_t = 0.8 * y_{t-1} + ε_t
    rng = Random.Xoshiro(42)
    T_obs = FAST ? 300 : 500
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.8 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod69 begin
        @parameters begin
            ρ = 0.5  # starting guess
        end
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching, irf_horizon=10,
                        n_boot = FAST ? 20 : 40)
    @test est isa DSGEEstimation{Float64}
    @test est.converged
    @test est.theta[1] ≈ 0.8 atol=0.15
    @test est.method == :irf_matching
    @test is_determined(est.solution)
    end
end

@testset "Euler GMM: basic" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(123)
    T_obs = FAST ? 200 : 300
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.7 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod70 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:euler_gmm, n_lags_instruments=4)
    @test est isa DSGEEstimation{Float64}
    @test est.method == :euler_gmm
    @test est.theta[1] ≈ 0.7 atol=0.2
    end
end

@testset "estimate_dsge: invalid method" begin
    spec = @model DSGEMod71 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end
    Y = randn(Random.Xoshiro(1405), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:ρ]; method=:invalid)
end

@testset "IRF matching: pre-computed target IRFs" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(99)
    T_obs = FAST ? 200 : 400
    y_true = zeros(T_obs)
    for t in 2:T_obs
        y_true[t] = 0.85 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    # Pre-compute target IRFs from VAR
    var_model = estimate_var(Y, 2)
    target = irf(var_model, 10; method=:cholesky)

    spec = @model DSGEMod72 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                         target_irfs=target, irf_horizon=10)
    @test est isa DSGEEstimation{Float64}
    @test est.converged
    end
end

@testset "IRF matching: SEs respond to target IRF covariance Ω (T039)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(2039)
        T_obs = 300; y = zeros(T_obs)
        for t in 2:T_obs; y[t] = 0.8*y[t-1] + randn(rng); end
        Y = reshape(y, :, 1)
        spec = @model DSGEMod73 begin
            @parameters ρ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
            end
        end
        H = 10
        vm = estimate_var(Y, 4)
        base = irf(vm, H; method=:cholesky, ci_type=:bootstrap, reps=200, seed=7)
        vals = base.values; d = base._draws
        dev  = d .- reshape(vals, 1, size(vals)...)
        # Two targets with IDENTICAL point IRFs but bootstrap draws scaled by 0.5 vs 2.0.
        function mk(scale)
            return MacroEconometricModels.ImpulseResponse{Float64}(
                vals, base.ci_lower, base.ci_upper, H,
                base.variables, base.shocks, base.ci_type,
                reshape(vals, 1, size(vals)...) .+ scale .* dev, base._conf_level,
            )
        end
        est_t = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                              target_irfs=mk(0.5), irf_horizon=H, weighting=:efficient)
        est_w = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                              target_irfs=mk(2.0), irf_horizon=H, weighting=:efficient)
        # Identical point IRFs ⇒ identical θ̂ and G; only Ω differs.
        @test est_t.theta[1] ≈ est_w.theta[1] atol=1e-6
        se_t = stderror(est_t)[1]; se_w = stderror(est_w)[1]
        @test se_w > se_t
        @test se_w/se_t ≈ 4.0 rtol=0.05   # Ω scales by (2/0.5)²=16 ⇒ SE by 4
    end
end

@testset "IRF matching: J is Ω-weighted χ² with correct dof (T039)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(4039)
        T_obs = 400; y = zeros(T_obs)
        for t in 2:T_obs; y[t] = 0.8*y[t-1] + randn(rng); end
        Y = reshape(y, :, 1)
        spec = @model DSGEMod74 begin
            @parameters ρ = 0.5
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + ε[t]
            end
        end
        # Global seed stays: _estimate_irf_matching does not forward rng/seed to
        # its internal VAR bootstrap, so this is the only reproducibility handle.
        H = 10; Random.seed!(11)
        est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching,
                            irf_horizon=H, weighting=:efficient, n_boot=300)
        dof = H - 1
        # T159: kept — nonnegativity + χ²-scaled bound below guard J.
        @test isfinite(est.J_stat)
        @test est.J_stat >= 0
        @test 0.0 <= est.J_pvalue <= 1.0
        @test est.J_stat < 5*dof   # χ²(9)-scaled J is O(dof); P(χ²(9)>45)≈9e-7
    end
end

@testset "DSGEEstimation show and report" begin
    rng = Random.Xoshiro(42)
    y_true = zeros(200)
    for t in 2:200
        y_true[t] = 0.8 * y_true[t-1] + randn(rng)
    end
    Y = reshape(y_true, :, 1)

    spec = @model DSGEMod75 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
    end

    est = estimate_dsge(spec, Y, [:ρ]; method=:irf_matching, irf_horizon=10)
    io = IOBuffer()
    show(io, est)
    s = String(take!(io))
    @test occursin("DSGE Estimation", s)
    @test occursin("Estimated Parameters", s)
    @test occursin("irf_matching", s)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 10: Full Workflow Integration
# ─────────────────────────────────────────────────────────────────────────────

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
    pf = solve(spec; method=:perfect_foresight, T_periods=50, shock_path=shocks)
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

# ─────────────────────────────────────────────────────────────────────────────
# Section 12: SMM Estimation
# ─────────────────────────────────────────────────────────────────────────────

@testset "DSGE SMM Estimation" begin
    _suppress_warnings() do
    # Simple AR(1): y_t = rho * y_{t-1} + sigma * e_t
    rng = Random.Xoshiro(42)
    spec = @model DSGEMod78 begin
        @parameters rho = 0.7 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Simulate data from the model
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, FAST ? 200 : 500; rng=rng)

    # Estimate via SMM (only rho, hold sigma fixed)
    # Use bounds to keep rho in stationary region (-1, 1)
    bounds = ParameterTransform([-0.99], [0.99])
    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:smm, sim_ratio=FAST ? 2 : 5, burn=FAST ? 40 : 100,
                        bounds=bounds,
                        rng=Random.Xoshiro(123))

    @test est isa DSGEEstimation{Float64}
    @test est.method == :smm
    @test est.converged
    @test abs(est.theta[1] - 0.7) < 0.25  # reasonable recovery
    @test is_determined(est.solution)
    # Corrected two-step weighting (#172): valid Ω⁻¹ ⇒ finite, positive-variance vcov
    # T159: kept — positive-variance pin below guards vcov.
    @test all(isfinite, est.vcov)
    @test all(diag(est.vcov) .> 0)
    end
end

@testset "DSGE SMM: invalid method still errors" begin
    spec = @model DSGEMod79 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    Y = randn(Random.Xoshiro(1406), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:rho]; method=:invalid)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 13: Analytical Moments
# ─────────────────────────────────────────────────────────────────────────────

@testset "solve_lyapunov: 1D AR(1)" begin
    # y_t = rho * y_{t-1} + sigma * e_t => Sigma = sigma^2 / (1 - rho^2)
    rho = 0.9
    sigma = 1.0
    G1 = fill(rho, 1, 1)
    impact = fill(sigma, 1, 1)
    Sigma = solve_lyapunov(G1, impact)
    @test size(Sigma) == (1, 1)
    @test Sigma[1, 1] ≈ sigma^2 / (1 - rho^2) atol=1e-10
end

@testset "solve_lyapunov: 2D VAR(1)" begin
    G1 = [0.8 0.1; 0.0 0.5]
    impact = [1.0 0.0; 0.0 1.0]
    Sigma = solve_lyapunov(G1, impact)
    @test size(Sigma) == (2, 2)
    @test issymmetric(Sigma)
    @test all(eigvals(Sigma) .> 0)
    # Verify Sigma = G1 * Sigma * G1' + impact * impact'
    residual = Sigma - G1 * Sigma * G1' - impact * impact'
    @test norm(residual) < 1e-10
end

@testset "solve_lyapunov: unstable system errors" begin
    G1 = fill(1.5, 1, 1)
    impact = fill(1.0, 1, 1)
    @test_throws ArgumentError solve_lyapunov(G1, impact)
end

@testset "analytical_moments: AR(1) matches theory" begin
    spec = @model DSGEMod80 begin
        @parameters rho = 0.9 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    m = analytical_moments(sol; lags=1)
    expected_var = 1.0 / (1 - 0.81)
    expected_autocov = 0.9 * expected_var
    @test length(m) == 2
    @test m[1] ≈ expected_var atol=1e-10
    @test m[2] ≈ expected_autocov atol=1e-10
end

@testset "analytical_moments: 2D matches simulation" begin
    spec = @model DSGEMod81 begin
        @parameters rho = 0.8 sigma = 1.0
        @variables y, x
        @shocks e_y, e_x
        @equations begin
            y[t] = rho * y[t-1] + sigma * e_y[t]
            x[t] = 0.5 * y[t-1] + 0.5 * x[t-1] + e_x[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    m_analytical = analytical_moments(sol; lags=2)
    # k=2, lags=2: k*(k+1)/2 + k*lags = 3 + 4 = 7 moments
    @test length(m_analytical) == 7

    # Cross-check with long simulation
    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, 30_000; rng=rng)
    m_simulated = autocovariance_moments(sim_data; lags=2)
    for i in eachindex(m_analytical)
        @test m_analytical[i] ≈ m_simulated[i] rtol=0.10
    end
end

@testset "analytical_moments: order-1 control moments are contemporaneous (#607)" begin
    # y is an exact scaling of an AR(1) state, so every moment is known in closed
    # form: corr(z,y) = 1 and autocorr(y,k) = ρᵏ. The order-1 branch used to lag
    # the state↔control covariance one period (corr = ρ) and double-apply hx in
    # the autocovariance transition (autocorr(y,k) = ρ^(k+2)).
    rho, sig, alp = 0.7, 0.02, 0.4
    spec = @model DSGEMod82 begin
        @parameters rho_z = 0.7 sigma_z = 0.02 alpha = 0.4
        @variables z, y
        @shocks eps_z
        @equations begin
            z[t] = rho_z * z[t-1] + sigma_z * eps_z[t]
            y[t] = alpha * z[t]
        end
    end
    spec = compute_steady_state(spec)
    sol1 = perturbation_solver(spec; order=1)
    vz = sig^2 / (1 - rho^2)

    # :covariance layout — upper triangle (zz, zy, yy), then diag autocovariances
    mc = analytical_moments(sol1; lags=2)
    @test mc[1] ≈ vz rtol = 1e-10
    @test mc[2] ≈ alp * vz rtol = 1e-10          # contemporaneous, NOT alp*rho*vz
    @test mc[3] ≈ alp^2 * vz rtol = 1e-10
    @test mc[5] / mc[3] ≈ rho rtol = 1e-10       # autocorr(y,1), NOT rho^3
    @test mc[7] / mc[3] ≈ rho^2 rtol = 1e-10     # autocorr(y,2), NOT rho^4

    # :gmm layout agrees, and order 2 (exact for a linear model) matches order 1
    mg = analytical_moments(sol1; lags=2, format=:gmm)
    @test mg ≈ analytical_moments(perturbation_solver(spec; order=2);
                                  lags=2, format=:gmm) atol = 1e-9

    # A control reading the LAGGED state stays correct: y[t] = κ·x[t-1]
    lin = @model DSGEMod83 begin
        @parameters ρ = 0.8 κ = 0.5 σ = 1.0
        @variables x, y
        @shocks ε
        @equations begin
            x[t] = ρ * x[t-1] + σ * ε[t]
            y[t] = κ * x[t-1]
        end
    end
    lin = compute_steady_state(lin)
    vx = 1 / (1 - 0.8^2)
    ml = analytical_moments(perturbation_solver(lin; order=1); lags=2)
    @test ml ≈ [vx, 0.5 * 0.8 * vx, 0.25 * vx,
                0.8 * vx, 0.25 * 0.8 * vx,
                0.64 * vx, 0.25 * 0.64 * vx] rtol = 1e-10
end

@testset "analytical_moments: lags=0" begin
    spec = @model DSGEMod84 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    m = analytical_moments(sol; lags=0)
    @test length(m) == 1
    @test m[1] ≈ 1.0 / (1 - 0.25) atol=1e-10
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 14: Analytical GMM Estimation
# ─────────────────────────────────────────────────────────────────────────────

@testset "DSGE Analytical GMM Estimation" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model DSGEMod85 begin
        @parameters rho = 0.7 sigma = 1.0
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Simulate data
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 500; rng=rng)

    # Estimate rho via analytical GMM
    bounds = ParameterTransform([-0.99], [0.99])
    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:analytical_gmm,
                        bounds=bounds)

    @test est isa DSGEEstimation{Float64}
    @test est.method == :analytical_gmm
    @test est.converged
    @test abs(est.theta[1] - 0.7) < 0.2  # reasonable recovery
    @test is_determined(est.solution)
    end
end

@testset "DSGE Analytical GMM: lags kwarg" begin
    _suppress_warnings() do
    spec = @model DSGEMod86 begin
        @parameters rho = 0.8
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 300; rng=Random.Xoshiro(99))

    est = estimate_dsge(spec, sim_data, [:rho];
                        method=:analytical_gmm, lags=2)
    @test est isa DSGEEstimation{Float64}
    @test est.method == :analytical_gmm
    end
end

@testset "DSGE estimate_dsge: invalid method error includes analytical_gmm" begin
    spec = @model DSGEMod87 begin
        @parameters rho = 0.5
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    Y = randn(Random.Xoshiro(1407), 100, 1)
    @test_throws ArgumentError estimate_dsge(spec, Y, [:rho]; method=:invalid)
end

# Section 15: OccBin Types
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
    resid = alt_spec.residual_fns[2](y_ss, y_ss, y_ss, eps_zero, theta)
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

    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=40)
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
    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=20)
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
                       shock_path=shock_path, nperiods=40)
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

    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=30)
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
    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=10)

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

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, nperiods=30)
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
    sol = occbin_solve(spec_ss, c_y, c_i; shock_path=zeros(10, 1), nperiods=10)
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
    @test_throws ArgumentError occbin_solve(spec, c1, c2; shock_path=zeros(10, 1), nperiods=10)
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
    @test_throws ArgumentError occbin_solve(spec, c; shock_path=zeros(10, 1), nperiods=10)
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
    @test_throws ArgumentError occbin_solve(spec, c; shock_path=zeros(10, 1), nperiods=10)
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
    sol = occbin_solve(spec_ss, :(i[t] >= 0); shock_path=shock_path, nperiods=40)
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

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, nperiods=20)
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

    sol = occbin_solve(spec, c1, c2, alt_specs; shock_path=shock_path, nperiods=30)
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

    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, nperiods=30,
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
    sol = occbin_solve(spec, c1, c2; shock_path=shock_path, nperiods=10)

    io = IOBuffer()
    show(io, sol)
    str = String(take!(io))
    @test occursin("OccBin Piecewise-Linear Solution", str)
    @test occursin("Converged", str)
    @test report(devnull, sol) === nothing
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 19: OccBin refs()
# ─────────────────────────────────────────────────────────────────────────────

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
    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=20)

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
    oirf = occbin_irf(spec, constraint, 1, 30; magnitude=-2.0)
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

    oirf = occbin_irf(spec, constraint, 1, 20; magnitude=0.5)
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

    oirf = occbin_irf(spec, c1, c2, 1, 30; magnitude=-3.0)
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
    oirf = occbin_irf(spec, constraint, 1, 20; magnitude=-2.0)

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
    sol = occbin_solve(spec, constraint, alt_spec; shock_path=shock_path, nperiods=30)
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

    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=20)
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

    # With maxiter=1, should warn about not converging
    sol = @test_warn r"did not converge" occbin_solve(spec, constraint;
        shock_path=shock_path, nperiods=5, maxiter=1)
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
    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=20)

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
    result2 = irf(sol, 40; shock_idx=1, magnitude=-0.5)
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
    oirf = occbin_irf(spec, constraint, 1, 30; magnitude=-2.0)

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
    sol = occbin_solve(spec, constraint; shock_path=shock_path, nperiods=30)

    p = plot_result(sol)
    @test isa(p, PlotOutput)
    @test occursin("OccBin", p.html)
    end # _suppress_warnings
end

@testset "DSGE Display (#57)" begin
    spec = @model DSGEMod125 begin
        @parameters begin
            β = 0.99
            σ = 1.0
            κ = 0.3
            φ_π = 1.5
            φ_y = 0.5
            ρ = 0.8
        end
        @variables y, π, R, d
        @shocks ε_d
        @equations begin
            y[t] = y[t+1] - (1 / σ) * (R[t] - π[t+1]) + d[t]
            π[t] = β * π[t+1] + κ * y[t]
            R[t] = φ_π * π[t] + φ_y * y[t]
            d[t] = ρ * d[t-1] + σ * ε_d[t]
        end
    end

    cspec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)

    # ── _sym_to_latex ──
    @testset "_sym_to_latex" begin
        @test MacroEconometricModels._sym_to_latex(:β) == "\\beta"
        @test MacroEconometricModels._sym_to_latex(:σ) == "\\sigma"
        @test MacroEconometricModels._sym_to_latex(:φ_π) == "\\phi_{\\pi}"
        @test MacroEconometricModels._sym_to_latex(:σ_c) == "\\sigma_{c}"
        @test MacroEconometricModels._sym_to_latex(:A) == "A"
        @test MacroEconometricModels._sym_to_latex(:ρ_d) == "\\rho_{d}"
    end

    # ── _format_num_display ──
    @testset "_format_num_display" begin
        @test MacroEconometricModels._format_num_display(1) == "1"
        @test MacroEconometricModels._format_num_display(1.0) == "1"
        @test MacroEconometricModels._format_num_display(0.99) == "0.99"
        @test MacroEconometricModels._format_num_display(0.3) == "0.3"
    end

    # ── _expr_to_text ──
    @testset "_expr_to_text" begin
        endog = [:y, :π, :R, :d]
        exog = [:ε_d]
        params = [:β, :σ, :κ, :φ_π, :φ_y, :ρ]

        # Simple ref
        @test MacroEconometricModels._expr_to_text(:(y[t]), endog, exog, params) == "y_t"
        @test occursin("t-1", MacroEconometricModels._expr_to_text(:(y[t-1]), endog, exog, params))

        # Forward-looking → E_t
        txt = MacroEconometricModels._expr_to_text(:(y[t+1]), endog, exog, params)
        @test occursin("E_t", txt)
        @test occursin("t+1", txt)

        # Shock with subscript
        txt_shock = MacroEconometricModels._expr_to_text(:(ε_d[t]), endog, exog, params)
        @test occursin("ε", txt_shock)
        @test occursin("d", txt_shock)

        # Full equation (RHS only — = sign rendered by _equation_to_display)
        eq_text = MacroEconometricModels._expr_to_text(cspec.equations[2], endog, exog, params)
        @test occursin("β", eq_text) || occursin("π", eq_text)
        @test occursin("κ", eq_text)
    end

    # ── _expr_to_latex ──
    @testset "_expr_to_latex" begin
        endog = [:y, :π, :R, :d]
        exog = [:ε_d]
        params = [:β, :σ, :κ, :φ_π, :φ_y, :ρ]

        @test MacroEconometricModels._expr_to_latex(:(y[t]), endog, exog, params) == "y_{t}"

        # Forward-looking → \mathbb{E}_t
        latex = MacroEconometricModels._expr_to_latex(:(y[t+1]), endog, exog, params)
        @test occursin("\\mathbb{E}_t", latex)

        # Greek parameter
        @test MacroEconometricModels._expr_to_latex(:β, endog, exog, params) == "\\beta"

        # Division → \frac
        latex_div = MacroEconometricModels._expr_to_latex(:(1 / σ), endog, exog, params)
        @test occursin("\\frac", latex_div)

        # Subscripted shock
        eq_latex = MacroEconometricModels._expr_to_latex(cspec.equations[4], endog, exog, params)
        @test occursin("\\rho", eq_latex)
        @test occursin("\\varepsilon", eq_latex)
    end

    # ── show() text backend ──
    @testset "show text backend" begin
        with_display_backend(:text) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("DSGE Model", output)
            @test occursin("4", output)  # 4 equations
            @test occursin("Calibration", output)
            @test occursin("β", output)
            @test occursin("Equations", output)
            @test occursin("(1)", output)
            @test occursin("(4)", output)
            @test occursin("E_t", output)

            # report() should not error
            @test report(devnull, cspec) === nothing
        end
    end

    # ── show() LaTeX backend ──
    @testset "show latex backend" begin
        with_display_backend(:latex) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("\\begin{align}", output)
            @test occursin("\\end{align}", output)
            @test occursin("\\mathbb{E}_t", output)
            @test occursin("\\beta", output)
            @test occursin("\\frac", output)
            @test occursin("\\begin{tabular}", output)
        end
    end

    # ── show() HTML backend ──
    @testset "show html backend" begin
        with_display_backend(:html) do
            io = IOBuffer()
            show(io, cspec)
            output = String(take!(io))

            @test occursin("<div", output)
            @test occursin("\\begin{align}", output)
            @test occursin("<table>", output)
            @test occursin("\\mathbb{E}_t", output)
        end
    end

    # ── Spec without steady state ──
    @testset "show without steady state" begin
        spec_noss = @model DSGEMod126 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        cspec_noss = MacroEconometricModels._economy_to_compiled_spec(spec_noss; include_steady_state=false)
        io = IOBuffer()
        show(io, cspec_noss)
        output = String(take!(io))
        @test occursin("1", output)  # 1 equation
        @test !occursin("Steady State", output)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 23: Augmentation — Deep Lags, Deep Leads, News Shocks (#54)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Augmentation: @model with news shock (#54)" begin
    econ = @model DSGEMod127 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.original_endog == [:y]
    @test spec.n_endog == 4  # y + 3 news auxiliaries
    @test spec.max_lag == 3
    @test length(spec.original_equations) == 1
    @test length(spec.equations) == 4  # 1 user + 3 identity
end

@testset "Augmentation: @model with deep endogenous lag (#54)" begin
    econ = @model DSGEMod128 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.n_endog == 2  # y + 1 lag auxiliary
    @test spec.max_lag == 2
end

@testset "Augmentation: backward compat — no augmentation needed (#54)" begin
    econ = @model DSGEMod129 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == false
    @test spec.n_original_endog == spec.n_endog
    @test spec.original_endog == spec.endog
    @test spec.max_lag == 1
    @test spec.max_lead == 1
end

@testset "Augmentation: @model with deep lead (#54)" begin
    econ = @model DSGEMod130 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)
    @test spec.augmented == true
    @test spec.n_original_endog == 1
    @test spec.n_endog == 2  # y + 1 fwd auxiliary
    @test spec.max_lead == 2
end

@testset "Augmentation: solve and simulate AR(2) (#54)" begin
    spec = @model DSGEMod131 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    # IRF should only show original variable 'y'
    ir = irf(sol, 20)
    @test length(ir.variables) == 1
    @test ir.variables == ["y"]
    @test size(ir.values, 2) == 1  # only 1 variable

    # FEVD should only show original variable
    fv = fevd(sol, 20)
    @test length(fv.variables) == 1
    @test fv.variables == ["y"]

    # Simulate should return only original variable
    sim = simulate(sol, 100; shock_draws=zeros(100, 1))
    @test size(sim, 2) == 1  # only 'y' column
end

@testset "Augmentation: news shock IRF timing (#54)" begin
    # Pure news shock model: y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
    # No persistence (no y[t-1] term), so shock effects are isolated
    spec = @model DSGEMod132 begin
        @parameters σ_0 = 1.0 σ_3 = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    ir = irf(sol, 10)
    @test length(ir.variables) == 1  # only 'y'
    @test ir.variables == ["y"]

    # At h=1: immediate impact σ_0 = 1.0
    @test abs(ir.values[1, 1, 1] - 1.0) < 0.05
    # At h=4: delayed news impact σ_3 = 0.5
    # ε drawn at t=1 feeds __news_ε_3 at t=4, which enters y via the lag chain
    @test abs(ir.values[4, 1, 1] - 0.5) < 0.05
end

@testset "Augmentation: display shows original equations (#54)" begin
    econ = @model DSGEMod133 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_3 * ε[t-3]
        end
    end
    spec = MacroEconometricModels._economy_to_compiled_spec(econ; include_steady_state=false)

    # Text display
    io = IOBuffer()
    show(io, spec)
    output = String(take!(io))

    # Should show original equation count (1), not augmented (4)
    @test occursin("Equations:             1", output)
    # Should show original variable (y), not auxiliaries
    @test occursin("(y)", output)
    @test !occursin("__news", output)
    # Should show augmented state dim
    @test occursin("Augmented state dim", output)

    # LaTeX display
    latex_output = with_display_backend(:latex) do
        io2 = IOBuffer()
        show(io2, spec)
        String(take!(io2))
    end
    @test occursin("Augmented state dimension", latex_output)
    @test !occursin("__news", latex_output)

    # HTML display
    html_output = with_display_backend(:html) do
        io3 = IOBuffer()
        show(io3, spec)
        String(take!(io3))
    end
    @test occursin("Augmented state dim", html_output)
    @test !occursin("__news", html_output)

    # Non-augmented model should NOT show augmented state dim
    econ2 = @model DSGEMod134 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec2 = MacroEconometricModels._economy_to_compiled_spec(econ2; include_steady_state=false)
    io4 = IOBuffer()
    show(io4, spec2)
    output2 = String(take!(io4))
    @test !occursin("Augmented state dim", output2)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Full Integration Tests for News Shocks and Augmentation (#54)
# ─────────────────────────────────────────────────────────────────────────────

@testset "News Shocks: Full Pipeline (#54)" begin
    # Beaudry-Portier style: technology with news component
    spec = @model DSGEMod135 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_4 = 0.007
        @variables A, Y
        @shocks ε_A
        @equations begin
            A[t] = ρ * A[t-1] + σ_0 * ε_A[t] + σ_4 * ε_A[t-4]
            Y[t] = A[t]
        end
        @steady_state begin
            A = 0.0
            Y = 0.0
        end
    end
    spec_ss = compute_steady_state(spec)
    sol = solve(spec_ss; method=:gensys)

    @test is_determined(sol)
    @test sol.spec.augmented
    @test sol.spec.n_original_endog == 2

    # IRF: only A and Y shown
    ir = irf(sol, 20)
    @test length(ir.variables) == 2
    @test ir.variables == ["A", "Y"]

    # News shock timing: impact at h=1 from σ_0
    @test abs(ir.values[1, 1, 1]) > 0  # immediate impact on A

    # FEVD
    fv = fevd(sol, 20)
    @test length(fv.variables) == 2

    # Simulate
    sim = simulate(sol, 50; shock_draws=zeros(50, 1))
    @test size(sim, 2) == 2

    # Display
    io = IOBuffer()
    show(io, sol.spec)
    output = String(take!(io))
    @test occursin("Augmented state dim", output)
    @test !occursin("__news", output)
end

@testset "Higher-Order Lead: y[t+2] (#54)" begin
    econ = @model DSGEMod136 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ss = compute_steady_state(econ)
    cspec = MacroEconometricModels._economy_to_compiled_spec(econ, spec_ss)
    @test cspec.augmented
    @test cspec.max_lead == 2
    @test cspec.n_endog == 2

    # y[t] = a*y[t+2] may be indeterminate — test what gensys reports
    sol = solve(spec_ss; method=:gensys)

    # Whether determined or not, IRF filtering should work
    ir = irf(sol, 10)
    @test length(ir.variables) == 1
    @test ir.variables == ["y"]
end

@testset "Mixed: deep lag + news shock (#54)" begin
    econ = @model DSGEMod137 begin
        @parameters a1 = 0.4 a2 = 0.2 σ_0 = 1.0 σ_2 = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ_0 * ε[t] + σ_2 * ε[t-2]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ss = compute_steady_state(econ)
    cspec = MacroEconometricModels._economy_to_compiled_spec(econ, spec_ss)
    @test cspec.augmented
    @test cspec.n_original_endog == 1
    @test cspec.n_endog == 4  # y + __lag_y_1 + __news_ε_1 + __news_ε_2

    sol = solve(spec_ss; method=:gensys)
    @test is_determined(sol)

    ir = irf(sol, 20)
    @test length(ir.variables) == 1
end

@testset "Augmentation: analytical_moments with news (#54)" begin
    spec = @model DSGEMod138 begin
        @parameters ρ = 0.9 σ_0 = 0.01 σ_2 = 0.005
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ_0 * ε[t] + σ_2 * ε[t-2]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)

    @test is_determined(sol)

    # analytical_moments should work on augmented system (uses Lyapunov)
    # Returns Vector{T} — length = k*(k+1)/2 + k*lags where k = n_endog (augmented)
    moments = analytical_moments(sol)
    k = sol.spec.n_endog  # 3 (augmented)
    expected_len = div(k * (k + 1), 2) + k  # upper-tri variance + 1 lag autocov
    @test length(moments) == expected_len
    # T159: kept — analytic-vs-theory/simulation siblings (AR(1), 2D testsets) guard the values.
    @test all(isfinite, moments)
end

@testset "Augmentation: metadata correctness (#54)" begin
    # No augmentation needed
    econ1 = @model DSGEMod139 begin
        @parameters ρ = 0.9 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec1 = MacroEconometricModels._economy_to_compiled_spec(econ1; include_steady_state=false)
    @test !spec1.augmented
    @test spec1.n_original_endog == spec1.n_endog
    @test spec1.original_endog == spec1.endog
    @test spec1.max_lag == 1
    @test spec1.max_lead == 1

    # Deep lag only
    econ2 = @model DSGEMod140 begin
        @parameters a1 = 0.5 a2 = 0.3 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
        end
    end
    spec2 = MacroEconometricModels._economy_to_compiled_spec(econ2; include_steady_state=false)
    @test spec2.augmented
    @test spec2.max_lag == 2
    @test spec2.max_lead == 1
    @test spec2.n_original_endog == 1
    @test spec2.n_endog == 2

    # News shock only
    econ3 = @model DSGEMod141 begin
        @parameters σ_0 = 0.01 σ_3 = 0.007
        @variables y
        @shocks ε
        @equations begin
            y[t] = σ_0 * ε[t] + σ_3 * ε[t-3]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec3 = MacroEconometricModels._economy_to_compiled_spec(econ3; include_steady_state=false)
    @test spec3.augmented
    @test spec3.max_lag == 3
    @test spec3.n_original_endog == 1
    @test spec3.n_endog == 4  # y + 3 news aux

    # Deep lead only
    econ4 = @model DSGEMod142 begin
        @parameters a = 0.3 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * y[t+2] + σ * ε[t]
        end
    end
    spec4 = MacroEconometricModels._economy_to_compiled_spec(econ4; include_steady_state=false)
    @test spec4.augmented
    @test spec4.max_lead == 2
    @test spec4.n_endog == 2  # y + 1 fwd aux
end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Klein (2000) Solver (#49)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Klein (2000) Solver (#49)" begin
    @testset "Predetermined variable detection" begin
        # AR(1): y[t] = ρ*y[t-1] + σ*ε[t] — 1 predetermined
        spec = @model DSGEMod143 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        ld = linearize(spec)
        @test MacroEconometricModels._count_predetermined(ld) == 1

        # Purely forward-looking: x[t] = β*x[t+1] + ε[t] — 0 predetermined
        spec2 = @model DSGEMod144 begin
            @parameters β = 0.5 σ = 1.0
            @variables x
            @shocks ε
            @equations begin
                x[t] = β * x[t+1] + σ * ε[t]
            end
        end
        spec2 = compute_steady_state(spec2)
        ld2 = linearize(spec2)
        @test MacroEconometricModels._count_predetermined(ld2) == 0

        # NK model: 2 equations, 1 predetermined (y[t-1])
        spec3 = @model DSGEMod145 begin
            @parameters begin
                β = 0.99
                κ = 0.5
                φ_π = 1.5
                ρ = 0.8
                σ = 0.01
            end
            @variables π, y
            @shocks ε
            @equations begin
                π[t] = β * π[t+1] + κ * y[t] + σ * ε[t]
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec3 = compute_steady_state(spec3)
        ld3 = linearize(spec3)
        @test MacroEconometricModels._count_predetermined(ld3) == 1
    end

    @testset "Equivalence with gensys — AR(1)" begin
        spec = @model DSGEMod146 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        @test sol_k.method == :klein
        @test is_determined(sol_k)
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8
        @test sol_k.C_sol ≈ sol_g.C_sol atol=1e-8
    end

    @testset "Equivalence with gensys — forward-looking" begin
        spec = @model DSGEMod147 begin
            @parameters β = 0.5 σ = 1.0
            @variables x
            @shocks ε
            @equations begin
                x[t] = β * x[t+1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        # Companion-QZ Klein is determinate here (unique bounded solution), agreeing
        # with gensys; the stable solvent is G = 0 (no state persistence).
        @test is_determined(sol_k)
        @test is_determined(sol_g)
        @test sol_k.eu == sol_g.eu
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8
    end

    @testset "Equivalence with gensys — NK 3-equation" begin
        spec = @model DSGEMod148 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                ρ_v = 0.5
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t] + ρ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        # Determinate NK model: Klein and gensys agree on solution and determinacy.
        @test is_determined(sol_k)
        @test sol_k.eu == sol_g.eu
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-6
        @test sol_k.impact ≈ sol_g.impact atol=1e-6
    end

    @testset "BK condition — eu flags" begin
        # Determined model
        spec = @model DSGEMod149 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)
        @test sol.eu == [1, 1]

        # Explosive model: ρ > 1 with no forward-looking vars
        spec2 = @model DSGEMod150 begin
            @parameters ρ = 1.5 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec2 = compute_steady_state(spec2)
        sol2 = solve(spec2; method=:klein)
        @test sol2.eu[1] == 0  # no stable solution
    end

    @testset "Downstream: simulate, irf, fevd" begin
        spec = @model DSGEMod151 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)

        # Simulate
        sim = simulate(sol, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)
        @test all(abs.(sim) .< 1e-10)  # zero shocks → stays at SS (≈ 0)

        # IRF
        ir = irf(sol, 20)
        @test length(ir.variables) == 1
        @test ir.variables == ["y"]
        @test ir.values[1, 1, 1] ≈ 1.0 atol=0.01  # σ=1 impact

        # FEVD
        fv = fevd(sol, 20)
        @test length(fv.variables) == 1
        @test all(fv.proportions[:, 1, :] .≈ 1.0)  # single shock = 100%
    end

    @testset "Augmented model compatibility (#54)" begin
        econ = @model DSGEMod152 begin
            @parameters a1 = 0.5 a2 = 0.3 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = a1 * y[t-1] + a2 * y[t-2] + σ * ε[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = compute_steady_state(econ)
        @test MacroEconometricModels._economy_to_compiled_spec(econ, spec).augmented

        sol_g = solve(spec; method=:gensys)
        sol_k = solve(spec; method=:klein)

        @test is_determined(sol_k)
        @test sol_k.G1 ≈ sol_g.G1 atol=1e-8
        @test sol_k.impact ≈ sol_g.impact atol=1e-8

        # IRF should show only original variable
        ir = irf(sol_k, 20)
        @test length(ir.variables) == 1
        @test ir.variables == ["y"]
    end

    @testset "Display shows :klein method" begin
        spec = @model DSGEMod153 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:klein)

        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("klein", output)
    end
end

@testset "Higher-Order Perturbation (#48)" begin
    @testset "Order 1 equivalence with gensys" begin
        spec = @model DSGEMod154 begin
            @parameters ρ = 0.9 σ = 1.0
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_p = solve(spec; method=:perturbation, order=1)

        @test sol_p isa MacroEconometricModels.PerturbationSolution
        @test sol_p.order == 1
        @test sol_p.method == :perturbation
        @test is_determined(sol_p)
        # First-order coefficients should match gensys
        # gensys G1[1,1] should equal hx[1,1] (state transition)
        @test sol_p.hx[1,1] ≈ sol_g.G1[1,1] atol=1e-6
    end

    @testset "Second-order AR(1)" begin
        spec = @model DSGEMod155 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol2 = solve(spec; method=:perturbation, order=2)

        @test sol2.order == 2
        @test is_determined(sol2)
        @test sol2.gxx !== nothing || sol2.hxx !== nothing
        @test sol2.hσσ !== nothing
        # For linear AR(1), second-order terms should be ~zero
        if sol2.hxx !== nothing
            @test maximum(abs.(sol2.hxx)) < 0.01
        end
    end

    @testset "State/control partition" begin
        spec = @model DSGEMod156 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                ρ_v = 0.5
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t] + ρ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)
        ld = linearize(spec)
        s_idx, c_idx = MacroEconometricModels._state_control_indices(ld)
        # NK model: no predetermined variables (all forward-looking)
        @test length(s_idx) == 0
        @test length(c_idx) == 3
    end

    @testset "Display" begin
        spec = @model DSGEMod157 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Perturbation", output) || occursin("perturbation", output)
        @test occursin("2", output)  # order 2
    end

    @testset "Pruned simulation" begin
        spec = @model DSGEMod158 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        # Zero-shock simulation stays near SS
        sim = simulate(sol, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)

        # Stochastic simulation doesn't explode
        sim2 = simulate(sol, 10000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 1 bound below guards non-explosion.
        @test all(isfinite.(sim2))
        @test std(sim2[:, 1]) < 1.0

        # Antithetic shocks
        sim_anti = simulate(sol, 1000; antithetic=true, rng=Random.Xoshiro(42))
        @test size(sim_anti) == (1000, 1)
        @test all(isfinite.(sim_anti))
        @test abs(mean(sim_anti[:, 1]) - sol.steady_state[1]) < 0.005  # T159: antithetic mean ≈ SS (observed 2e-4)

        # IRF works
        ir = irf(sol, 20)
        @test length(ir.variables) == 1
        @test size(ir.values) == (20, 1, 1)

        # GIRF
        ir_g = irf(sol, 20; irf_type=:girf, n_draws=100)
        @test size(ir_g.values) == (20, 1, 1)

        # FEVD works
        fv = fevd(sol, 20)
        @test all(fv.proportions[:, 1, :] .≈ 1.0)  # single shock = 100%
    end

    @testset "Perturbation control IRF matches gensys at order 1 (S-01 / #119)" begin
        # Model WITH a control: a_t = ρ·a_{t-1} + σ·ε_t (state), c_t = α·a_t (control).
        # gx_state = G1[c,a] loads the LAGGED state, so the control impact must be α·σ,
        # not α·σ·(1+ρ) (double-counting the state channel).
        rho, sigma, alpha = 0.8, 0.5, 2.0
        spec = @model DSGEMod159 begin
            @parameters rho = 0.8 sigma = 0.5 alpha = 2.0
            @variables a, c
            @shocks eps
            @equations begin
                a[t] = rho * a[t-1] + sigma * eps[t]
                c[t] = alpha * a[t]
            end
            @steady_state begin
                a = 0.0
                c = 0.0
            end
        end
        spec = compute_steady_state(spec)
        psol = MacroEconometricModels.perturbation_solver(spec; order=1)
        gsol = solve(spec; method=:gensys)
        ir_p = irf(psol, 12)
        ir_g = irf(gsol, 12)
        c_idx = findfirst(==(:c), spec.economy.compiled.endog)
        @test ir_p.values[1, c_idx, 1] ≈ alpha * sigma atol=1e-10
        @test !isapprox(ir_p.values[1, c_idx, 1], alpha * sigma * (1 + rho); atol=1e-6)
        @test ir_p.values ≈ ir_g.values atol=1e-10   # full agreement, all vars & horizons
    end

    @testset "Collocation integrates next-period shocks, matching PFI (S-02 / #120)" begin
        # Nonlinear control policy c(y)=exp(y); w_t = β·E_t[c_{t+1}]. The precautionary effect
        # (E[c'] > c(E[y'])) enters only if the solver integrates over next-period shocks.
        # Pre-fix the collocation ignored its quadrature nodes and returned the certainty-
        # equivalent w = β, disagreeing with PFI (which the audit confirmed correct).
        rho, beta, sigma = 0.5, 0.95, 0.3
        spec = @model DSGEMod160 begin
            @parameters rho = 0.5 beta = 0.95 sigma = 0.3
            @variables y, c, w
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + sigma * e[t]
                c[t] = exp(y[t])
                w[t] = beta * c[t+1]
            end
            @steady_state begin
                y = 0.0
                c = 1.0
                w = beta
            end
        end
        spec = compute_steady_state(spec)
        wi = findfirst(==(:w), spec.economy.compiled.endog)
        solc = collocation_solver(spec; degree=6, grid=:tensor, quadrature=:gauss_hermite,
                                  n_quad=9, scale=4, max_iter=100, tol=1e-11)
        solp = pfi_solver(spec; degree=6, quadrature=:gauss_hermite, n_quad=9, scale=4,
                          max_iter=100, tol=1e-11)
        wc = MacroEconometricModels.evaluate_policy(solc, [0.0])[wi]
        wp = MacroEconometricModels.evaluate_policy(solp, [0.0])[wi]
        @test wc ≈ wp rtol=1e-3          # fixed collocation now agrees with the correct PFI
        @test wp > beta + 5e-3           # PFI reference has a genuine precautionary component
        @test wc > beta + 5e-3           # collocation captures it (pre-fix returned exactly β)
    end

    @testset "Closed-form moments" begin
        spec = @model DSGEMod161 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Compare first-order perturbation moments with existing analytical_moments
        sol1 = solve(spec; method=:gensys)
        sol_p1 = solve(spec; method=:perturbation, order=1)

        mom1 = analytical_moments(sol1; lags=1)
        mom_p1 = analytical_moments(sol_p1; lags=1)

        # Both should have same length: k*(k+1)/2 + k*lags = 1 + 1 = 2
        @test length(mom_p1) == length(mom1)

        # Variance should match: σ²/(1-ρ²) = 0.01²/(1-0.81) ≈ 5.2632e-4
        theoretical_var = 0.01^2 / (1 - 0.9^2)
        @test mom_p1[1] ≈ theoretical_var atol=1e-8
        @test mom_p1[1] ≈ mom1[1] atol=1e-8

        # Autocovariance at lag 1: ρ * variance
        theoretical_autocov = 0.9 * theoretical_var
        @test mom_p1[2] ≈ theoretical_autocov atol=1e-8
        @test mom_p1[2] ≈ mom1[2] atol=1e-8

        # Multiple lags
        mom_p1_3 = analytical_moments(sol_p1; lags=3)
        @test length(mom_p1_3) == 1 + 3  # k*(k+1)/2 + k*lags = 1 + 3

        # Second-order moments (simulation-based for order >= 2)
        sol2 = solve(spec; method=:perturbation, order=2)
        mom2 = analytical_moments(sol2; lags=1)
        # T159: kept — the ≈ 1st-order pin below guards 2nd-order moments on linear models.
        @test all(isfinite.(mom2))
        @test length(mom2) == length(mom1)
        # For a linear model, 2nd-order moments should be close to 1st-order
        @test mom2[1] ≈ mom1[1] atol=1e-3  # relaxed tolerance for simulation-based

        # Test _dlyap_doubling directly
        A = [0.9;;]  # 1x1 matrix
        B = [0.01^2;;]
        Sigma = MacroEconometricModels._dlyap_doubling(A, B)
        @test Sigma[1,1] ≈ theoretical_var atol=1e-10

        # Test _dlyap_doubling matches solve_lyapunov for multivariate case
        G1_test = [0.8 0.1; 0.05 0.7]
        impact_test = [0.01 0.0; 0.0 0.02]
        Sigma_kron = solve_lyapunov(G1_test, impact_test)
        Sigma_doub = MacroEconometricModels._dlyap_doubling(G1_test, impact_test * impact_test')
        @test Sigma_doub ≈ Sigma_kron atol=1e-10
    end

    @testset "Third-order AR(1) solver" begin
        spec = @model DSGEMod162 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol3 = solve(spec; method=:perturbation, order=3)

        @test sol3 isa MacroEconometricModels.PerturbationSolution
        @test sol3.order == 3
        @test is_determined(sol3)
        @test is_stable(sol3)

        # 3rd-order fields should be populated
        @test sol3.hxxx !== nothing
        @test sol3.hσσx !== nothing

        # Dimensions: nx=1, n_eps=1, nv=2 → nv³=8
        nx = length(sol3.state_indices)
        nv = nx + 1  # n_eps=1
        @test size(sol3.hxxx) == (nx, nv^3)
        @test size(sol3.hσσx) == (nx, nv)

        # For linear AR(1), 3rd-order terms should be ~zero
        @test maximum(abs.(sol3.hxxx)) < 0.01
        # σ³ correction is zero for Gaussian shocks
        @test sol3.hσσσ !== nothing
        # First-order part should match order-1
        sol1 = solve(spec; method=:perturbation, order=1)
        @test sol3.hx ≈ sol1.hx atol=1e-10
        @test sol3.gx ≈ sol1.gx atol=1e-10
    end

    @testset "Third-order NK3 model" begin
        spec = @model DSGEMod163 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                ρ = 0.8
                σ_v = 0.01
            end
            @variables π, x, v
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * x[t]
                x[t] = x[t+1] - (φ_π * π[t] - π[t+1]) + v[t]
                v[t] = ρ * v[t-1] + σ_v * ε_v[t]
            end
            @steady_state begin
                π = 0.0
                x = 0.0
                v = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol3 = solve(spec; method=:perturbation, order=3)

        @test sol3.order == 3
        @test is_determined(sol3)

        n = sol3.spec.n_endog    # 3
        nx = length(sol3.state_indices)
        ny = length(sol3.control_indices)
        n_eps = sol3.spec.n_exog  # 1
        nv = nx + n_eps

        # Check dimensions
        @test nx + ny == n
        if nx > 0
            @test size(sol3.hxxx) == (nx, nv^3)
            @test size(sol3.hσσx) == (nx, nv)
            @test length(sol3.hσσσ) == nx
        end
        if ny > 0
            @test size(sol3.gxxx) == (ny, nv^3)
            @test size(sol3.gσσx) == (ny, nv)
            @test length(sol3.gσσσ) == ny
        end

        # σ³ = 0 for Gaussian shocks
        @test all(abs.(sol3.hσσσ) .< 1e-8)
        @test all(abs.(sol3.gσσσ) .< 1e-8)

        # 2nd-order fields should also be present
        @test sol3.hxx !== nothing || sol3.gxx !== nothing
    end

    @testset "Third-order pruned simulation" begin
        spec = @model DSGEMod164 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        # Zero-shock simulation stays near SS
        sim = simulate(sol3, 100; shock_draws=zeros(100, 1))
        @test size(sim) == (100, 1)
        @test all(isfinite.(sim))
        @test maximum(abs, sim .- sol3.steady_state') == 0  # T159: zero-shock path sits exactly on SS (observed bit-exact)

        # Stochastic simulation doesn't explode
        sim2 = simulate(sol3, 10000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 1 bound below guards non-explosion.
        @test all(isfinite.(sim2))
        @test std(sim2[:, 1]) < 1.0

        # Antithetic shocks
        sim_anti = simulate(sol3, 1000; antithetic=true, rng=Random.Xoshiro(42))
        @test size(sim_anti) == (1000, 1)
        @test all(isfinite.(sim_anti))
        @test abs(mean(sim_anti[:, 1]) - sol3.steady_state[1]) < 0.005  # T159: antithetic mean ≈ SS (observed 2e-4)

        # IRF works with order 3
        ir = irf(sol3, 20)
        @test size(ir.values) == (20, 1, 1)

        # GIRF captures higher-order effects
        ir_g = irf(sol3, 20; irf_type=:girf, n_draws=100)
        @test size(ir_g.values) == (20, 1, 1)
        @test all(isfinite.(ir_g.values))
        @test maximum(abs, ir_g.values .- ir.values) < 1e-10  # T159: on a linear model every GIRF draw equals the IRF (observed 1e-17; RNG-free by linearity)

        # For linear model, order 3 sim should be very close to order 2
        sol2 = solve(spec; method=:perturbation, order=2)
        shocks = randn(Random.Xoshiro(99), 5000, 1)
        sim2_data = simulate(sol2, 5000; shock_draws=shocks)
        sim3_data = simulate(sol3, 5000; shock_draws=shocks)
        @test sim2_data ≈ sim3_data atol=1e-6
    end

    @testset "Third-order analytical moments" begin
        spec = @model DSGEMod165 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        # GMM format moments
        mom3 = analytical_moments(sol3; lags=1, format=:gmm)
        # T159: kept — the ≈ simulation pins below guard GMM moments.
        @test all(isfinite.(mom3))
        @test length(mom3) == 3  # 1 mean + 1 product moment + 1 autocov

        # Compare with simulation-based moments
        # full-size anchor (T215) — do not shrink
        sim = simulate(sol3, 500_000; rng=Random.Xoshiro(99))
        sim_dev = sim .- mean(sim, dims=1)
        m_mean = vec(mean(sim, dims=1)) .- sol3.steady_state'
        m_var = var(sim[:, 1])
        m_autocov = sum(sim_dev[2:end, 1] .* sim_dev[1:end-1, 1]) / (size(sim, 1) - 1)
        m_sim = [m_mean[1], m_var, m_autocov]
        for i in eachindex(mom3)
            @test mom3[i] ≈ m_sim[i] atol=max(abs(m_sim[i]) * 0.3, 1e-3)
        end

        # Covariance format also works
        mom3_cov = analytical_moments(sol3; lags=1)
        @test all(isfinite.(mom3_cov))
        @test mom3_cov == mom3[2:3]  # T159: covariance format is exactly the GMM vector minus the mean (observed bit-exact)
    end

    @testset "Third-order moments multi-variable" begin
        spec = @model DSGEMod166 begin
            @parameters ρ₁ = 0.8 ρ₂ = 0.7 σ₁ = 0.01 σ₂ = 0.02
            @variables x, y
            @shocks ε₁, ε₂
            @equations begin
                x[t] = ρ₁ * x[t-1] + σ₁ * ε₁[t]
                y[t] = ρ₂ * y[t-1] + σ₂ * ε₂[t]
            end
        end
        spec = compute_steady_state(spec)
        sol3 = solve(spec; method=:perturbation, order=3)

        mom = analytical_moments(sol3; lags=2, format=:gmm)
        # ny=2: 2 means + 3 product moments + 2*2 autocov = 9
        @test length(mom) == 9
        # T159: kept — the ≈ order-2 pin below guards multi-variable moments.
        @test all(isfinite.(mom))

        # For linear model, should be close to 2nd-order
        sol2 = solve(spec; method=:perturbation, order=2)
        mom2 = analytical_moments(sol2; lags=2, format=:gmm)
        @test mom ≈ mom2 atol=1e-4
    end

    @testset "Extract xxx block" begin
        # nx=1, n_eps=1, nv=2 → nv³=8, nx³=1
        M = reshape(collect(1.0:16.0), 2, 8)
        Mxxx = MacroEconometricModels._extract_xxx_block(M, 1, 2)
        @test size(Mxxx) == (2, 1)
        # Column (1,1,1) of v⊗v⊗v = column 1 of M
        @test Mxxx[:, 1] == M[:, 1]

        # nx=2, n_eps=1, nv=3 → nv³=27, nx³=8
        M2 = reshape(collect(1.0:54.0), 2, 27)
        Mxxx2 = MacroEconometricModels._extract_xxx_block(M2, 2, 3)
        @test size(Mxxx2) == (2, 8)
        # Column (1,1,1) in v³ = column 1, in x³ = column 1
        @test Mxxx2[:, 1] == M2[:, 1]
        # Column (1,1,2) in v³ = ((1-1)*3 + 1-1)*3 + 2 = 2, in x³ = ((1-1)*2 + 1-1)*2 + 2 = 2
        @test Mxxx2[:, 2] == M2[:, 2]
        # Column (2,2,2) in v³ = ((2-1)*3 + 2-1)*3 + 2 = (3+1)*3 + 2 = 14, in x³ = ((1)*2+1)*2+2 = 8
        @test Mxxx2[:, 8] == M2[:, 14]
    end

    # =====================================================================
    # Additional comprehensive tests (Task 6)
    # =====================================================================

    @testset "Two-variable model (RBC-like)" begin
        spec = @model DSGEMod167 begin
            @parameters ρ = 0.95 σ = 0.01 α = 0.5
            @variables k, c
            @shocks ε
            @equations begin
                c[t] = c[t+1] - α * (k[t] - k[t-1]) + σ * ε[t]
                k[t] = (1 + α) * k[t-1] - c[t] + σ * ε[t]
            end
            @steady_state begin
                k = 0.0
                c = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol2 = solve(spec; method=:perturbation, order=2)
        @test sol2 isa MacroEconometricModels.PerturbationSolution
        @test sol2.order == 2
        # NOT determinate, and it never was. The characteristic polynomial of this model is
        # det(f_lead·μ² + f₀·μ + f₁) = μ(μ−1)², i.e. μ = 0 plus a DEFECTIVE DOUBLE ROOT at
        # exactly 1. Breaking the knife edge either way rejects determinacy: with div < 1 both
        # unit roots are unstable and too few stable roots remain ([0,0]); with div > 1 both are
        # stable, leaving no unstable block to pin down the expectational error ([1,0], a
        # sunspot). This assertion used to read `is_determined(sol2)` and passed only because
        # the companion QZ resolves the double root as 1 ± 1.05e-8, which straddles the default
        # div = 1 + 1e-8 and yields a spurious stable-root count of exactly n. The [T267] rank
        # test resolves the same root to 1 ± 2e-16 and is not fooled. `_place_divhat` already
        # warns on this model.
        @test !is_determined(sol2)
        @test sol2.eu == [1, 0]
        @test nvars(sol2) == 2
        @test nshocks(sol2) == 1
        @test MacroEconometricModels.nstates(sol2) + MacroEconometricModels.ncontrols(sol2) == 2

        # Simulation
        sim = simulate(sol2, 1000; rng=Random.Xoshiro(42))
        @test size(sim, 2) == 2
        @test all(isfinite.(sim))
        @test maximum(abs, sim[:, 1] .- sim[1, 1]) == 0  # T159: k has zero shock response ⇒ frozen at its start (observed bit-exact)

        # IRF — 2 variables, 1 shock
        ir = irf(sol2, 40)
        @test size(ir.values) == (40, 2, 1)
        @test all(isfinite.(ir.values))
        @test maximum(abs, ir.values[:, 2, 1]) > 1e-6  # T159: c responds to the shock (k does not; observed 0.01)

        # FEVD — single shock. c (variable 2) responds to the shock, so it explains 100% of c's
        # variance. k (variable 1) is a unit-root state whose ε-response cancels in equilibrium
        # (c_t = 0.5·k_{t-1} + σε exactly offsets the σε in the k equation), so k has ~zero shock
        # variance and its single-shock FEVD is the degenerate 0/0 case. This is the correct RE
        # solution via the companion-QZ core (T112 #211): the old raw-gensys solver dropped the
        # lead term, wrongly giving k no persistence (hx=0) so its FEVD spuriously read 1.0.
        fv = fevd(sol2, 40)
        # T159: kept — zero-impact + 100%-share pins guard the degenerate FEVD.
        @test all(isfinite.(fv.proportions))
        @test maximum(abs, ir.values[:, 1, 1]) < 1e-8        # k has ~zero shock impact (correct)
        for h in 1:40
            @test fv.proportions[2, 1, h] ≈ 1.0 atol=1e-8    # c: single shock explains 100%
        end

        # Unconditional FEVD (order=2 augmented Lyapunov). Only c has nonzero shock variance;
        # k is the degenerate zero-variance case (see above).
        fv_uc = fevd(sol2, 1; unconditional=true)
        # T159: kept — 100%-share + sums-to-1 pins below guard the unconditional FEVD.
        @test all(isfinite.(fv_uc.proportions))
        @test size(fv_uc.proportions, 3) == 1
        @test fv_uc.proportions[2, 1, 1] ≈ 1.0 atol=1e-6
        @test sum(fv_uc.proportions[2, :, 1]) ≈ 1.0 atol=1e-6

        # Moments
        mom = analytical_moments(sol2; lags=2)
        @test all(isfinite.(mom))
        # T159: k frozen ⇒ all k-moments vanish; c is white noise σ·ε (observed [0,0,1e-4,0,0,0,0]).
        @test maximum(abs, mom[[1, 2, 4, 5, 6, 7]]) == 0
        @test mom[3] ≈ 1e-4 rtol = 1e-8
    end

    @testset "Order=2 unconditional FEVD multi-shock" begin
        spec = _suppress_warnings() do
            @model DSGEMod168 begin
                @parameters rho_y = 0.8 rho_z = 0.5 sigma_y = 0.01 sigma_z = 0.02
                @variables y, z
                @shocks eps_y, eps_z
                @equations begin
                    y[t] = rho_y * y[t-1] + 0.3 * z[t-1] + sigma_y * eps_y[t]
                    z[t] = rho_z * z[t-1] + sigma_z * eps_z[t]
                end
                @steady_state begin
                    y = 0.0
                    z = 0.0
                end
            end
        end
        spec = compute_steady_state(spec)
        sol2 = _suppress_warnings() do
            solve(spec; method=:perturbation, order=2)
        end

        fv = fevd(sol2, 1; unconditional=true)
        @test size(fv.proportions) == (2, 2, 1)
        # T159: kept — the ≈1/≈0 share pins below guard shock attribution.
        @test all(isfinite.(fv.proportions))
        # z is driven only by eps_z
        @test fv.proportions[2, 2, 1] ≈ 1.0 atol=1e-6
        @test fv.proportions[2, 1, 1] ≈ 0.0 atol=1e-6
        # y is driven by both shocks
        @test fv.proportions[1, 1, 1] > 0.1
        @test fv.proportions[1, 2, 1] > 0.1
        # Rows sum to 1
        @test sum(fv.proportions[1, :, 1]) ≈ 1.0 atol=1e-6
        @test sum(fv.proportions[2, :, 1]) ≈ 1.0 atol=1e-6
    end

    @testset "Pruning stability — long simulation" begin
        spec = @model DSGEMod169 begin
            @parameters ρ = 0.95 σ = 0.1
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol2 = solve(spec; method=:perturbation, order=2)
        # Long simulation should not explode — key pruning stability test
        sim = simulate(sol2, 30000; rng=Random.Xoshiro(42))
        # T159: kept — the std < 10 bound below guards pruning stability.
        @test all(isfinite.(sim))
        @test std(sim[:, 1]) < 10.0  # bounded variance
    end

    @testset "Order 1 downstream equivalence" begin
        spec = @model DSGEMod170 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        sol_g = solve(spec; method=:gensys)
        sol_p = solve(spec; method=:perturbation, order=1)

        # Same simulation with same shocks
        shocks = randn(Random.Xoshiro(42), 100, 1)
        sim_g = simulate(sol_g, 100; shock_draws=shocks)
        sim_p = simulate(sol_p, 100; shock_draws=shocks)
        @test sim_g ≈ sim_p atol=1e-6

        # Same IRF
        ir_g = irf(sol_g, 20)
        ir_p = irf(sol_p, 20)
        @test ir_g.values ≈ ir_p.values atol=1e-6

        # Same FEVD
        fv_g = fevd(sol_g, 20)
        fv_p = fevd(sol_p, 20)
        @test fv_g.proportions ≈ fv_p.proportions atol=1e-6

        # Same moments
        mom_g = analytical_moments(sol_g; lags=1)
        mom_p = analytical_moments(sol_p; lags=1)
        @test mom_g ≈ mom_p atol=1e-6
    end

    @testset "Display — comprehensive" begin
        spec = @model DSGEMod171 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Perturbation", output) || occursin("perturbation", output)
        @test occursin("2", output)  # order 2
        @test occursin("States", output) || occursin("state", output)
        @test occursin("Controls", output) || occursin("control", output)
        @test occursin("Stable", output) || occursin("stable", output)

        # Order 1 display also works
        sol1 = solve(spec; method=:perturbation, order=1)
        io1 = IOBuffer()
        show(io1, sol1)
        out1 = String(take!(io1))
        @test occursin("1", out1)  # order 1
        @test occursin("Perturbation", out1) || occursin("perturbation", out1)
    end

    @testset "Edge cases — invalid order" begin
        spec = @model DSGEMod172 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        # Order 3 is now supported — verify it works
        sol3 = solve(spec; method=:perturbation, order=3)
        @test sol3.order == 3
        # Order 4 is out of valid range
        @test_throws ArgumentError solve(spec; method=:perturbation, order=4)
        # Order 0 is invalid
        @test_throws ArgumentError solve(spec; method=:perturbation, order=0)
    end

    @testset "GIRF vs analytical IRF" begin
        spec = @model DSGEMod173 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        ir_a = irf(sol, 20; irf_type=:analytical)
        ir_g = irf(sol, 20; irf_type=:girf, n_draws=100)

        # For a linear model, GIRF and analytical should agree closely
        @test size(ir_a.values) == size(ir_g.values)
        @test ir_a.values ≈ ir_g.values atol=0.01

        # Invalid irf_type raises
        @test_throws ArgumentError irf(sol, 20; irf_type=:invalid)
    end

    @testset "Zero-shock simulation stays at steady state" begin
        spec = @model DSGEMod174 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Order 1
        sol1 = solve(spec; method=:perturbation, order=1)
        sim1 = simulate(sol1, 50; shock_draws=zeros(50, 1))
        @test all(abs.(sim1) .< 1e-10)

        # Order 2 — should also stay near SS (hσσ correction may shift mean slightly)
        sol2 = solve(spec; method=:perturbation, order=2)
        sim2 = simulate(sol2, 50; shock_draws=zeros(50, 1))
        @test all(abs.(sim2) .< 0.1)  # relaxed: 2nd-order constant correction
    end

    @testset "Multiple shocks — FEVD sums to 1" begin
        # Use the NK model spec which has forward-looking variables only
        spec = @model DSGEMod175 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                σ_d = 0.01
                σ_s = 0.01
            end
            @variables π, y, i
            @shocks ε_d, ε_s
            @equations begin
                π[t] = β * π[t+1] + κ * y[t] + σ_s * ε_s[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_d * ε_d[t]
                i[t] = φ_π * π[t] + φ_y * y[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec = compute_steady_state(spec)

        sol = solve(spec; method=:perturbation, order=2)
        @test nshocks(sol) == 2
        @test nvars(sol) == 3

        fv = fevd(sol, 30)
        # FEVD proportions should sum to 1 across shocks for each variable/horizon
        for h in 1:30, i in 1:3
            total = sum(fv.proportions[i, :, h])
            @test total ≈ 1.0 atol=1e-6
        end
    end

    @testset "Blanchard-Kahn first-order solver in perturbation" begin
        spec = @model DSGEMod176 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # perturbation_solver can use blanchard_kahn as the first-order solver
        sol_bk = MacroEconometricModels.perturbation_solver(spec; order=2, method=:blanchard_kahn)
        sol_gs = MacroEconometricModels.perturbation_solver(spec; order=2, method=:gensys)

        @test sol_bk isa MacroEconometricModels.PerturbationSolution
        @test sol_gs isa MacroEconometricModels.PerturbationSolution

        # Both should produce same first-order coefficients
        @test sol_bk.hx ≈ sol_gs.hx atol=1e-6
        @test sol_bk.gx ≈ sol_gs.gx atol=1e-6

        # Second-order terms should also match
        if sol_bk.hxx !== nothing && sol_gs.hxx !== nothing
            @test sol_bk.hxx ≈ sol_gs.hxx atol=1e-6
        end
        if sol_bk.hσσ !== nothing && sol_gs.hσσ !== nothing
            @test sol_bk.hσσ ≈ sol_gs.hσσ atol=1e-6
        end
    end

    @testset "Antithetic simulation reduces variance" begin
        spec = @model DSGEMod177 begin
            @parameters ρ = 0.9 σ = 0.1
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:perturbation, order=2)

        # Antithetic simulation should have lower mean absolute value
        # (variance reduction technique)
        rng1 = Random.Xoshiro(123)
        sim_anti = simulate(sol, 2000; antithetic=true, rng=rng1)
        @test size(sim_anti) == (2000, 1)
        # T159: kept — the mean < 1 pin below guards variance reduction.
        @test all(isfinite.(sim_anti))

        # Mean should be closer to zero than raw simulation (on average)
        # Just verify it's finite and reasonable
        @test abs(mean(sim_anti[:, 1])) < 1.0
    end

    @testset "is_stable check" begin
        # Stable AR(1)
        spec_stable = @model DSGEMod178 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec_stable = compute_steady_state(spec_stable)
        sol_stable = solve(spec_stable; method=:perturbation, order=2)
        @test is_stable(sol_stable)

        # Pure forward-looking model (no states) is trivially stable
        spec_fwd = @model DSGEMod179 begin
            @parameters begin
                β = 0.99
                κ = 0.3
                φ_π = 1.5
                φ_y = 0.125
                σ_v = 0.25
            end
            @variables π, y, i
            @shocks ε_v
            @equations begin
                π[t] = β * π[t+1] + κ * y[t]
                y[t] = y[t+1] - (i[t] - π[t+1]) + σ_v * ε_v[t]
                i[t] = φ_π * π[t] + φ_y * y[t]
            end
            @steady_state begin
                π = 0.0
                y = 0.0
                i = 0.0
            end
        end
        spec_fwd = compute_steady_state(spec_fwd)
        sol_fwd = solve(spec_fwd; method=:perturbation, order=2)
        @test is_stable(sol_fwd)  # nx=0 => trivially stable
    end
end

@testset "GMM Higher-Order Moments" begin

    @testset "DSGEEstimation with PerturbationSolution" begin
        spec = @model DSGEMod180 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol_p = solve(spec; method=:perturbation, order=2)

        # Should be able to construct DSGEEstimation with PerturbationSolution
        est = MacroEconometricModels.DSGEEstimation{Float64}(
            [0.9], [0.01;;], [:ρ], :analytical_gmm,
            0.0, 1.0, sol_p, true, sol_p.spec
        )
        @test est.theta == [0.9]
        @test est.method == :analytical_gmm
        @test est.solution isa MacroEconometricModels.PerturbationSolution

        # show() should work without error
        io = IOBuffer()
        show(io, est)
        output = String(take!(io))
        @test occursin("DSGE Estimation", output)
        @test occursin("analytical_gmm", output)
    end

    @testset "GMM moment format" begin
        spec = @model DSGEMod181 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Order 1: GMM format includes means (should be zero)
        sol1 = solve(spec; method=:perturbation, order=1)
        mom_gmm1 = analytical_moments(sol1; lags=1, format=:gmm)
        # ny=1: 1 mean + 1 product moment + 1 autocov = 3
        @test length(mom_gmm1) == 3
        @test abs(mom_gmm1[1]) < 1e-10  # mean ≈ 0 for order 1

        # Product moment E[y²] = Var(y) + E[y]² ≈ Var(y)
        theoretical_var = 0.01^2 / (1 - 0.9^2)
        @test mom_gmm1[2] ≈ theoretical_var atol=1e-8

        # Autocov: E[y_t * y_{t-1}] = Cov(y_t,y_{t-1}) + E[y]²
        # For AR(1): Cov(lag=1) = ρ * Var(y)
        @test mom_gmm1[3] ≈ 0.9 * theoretical_var atol=1e-8

        # Order 2: GMM format — mean may be non-zero
        sol2 = solve(spec; method=:perturbation, order=2)
        mom_gmm2 = analytical_moments(sol2; lags=1, format=:gmm)
        @test length(mom_gmm2) == 3
        @test all(isfinite.(mom_gmm2))
        @test mom_gmm2 ≈ mom_gmm1 atol = 1e-4  # T159: on a linear model order-2 = order-1 (precedes the multi-var 1e-4 pin)

        # Default format (:covariance) still works and is backward-compatible
        mom_cov = analytical_moments(sol1; lags=1)
        @test length(mom_cov) == 2  # k*(k+1)/2 + k*lags = 1 + 1

        # Invalid format throws
        @test_throws ArgumentError analytical_moments(sol1; format=:invalid)
    end

    @testset "Data moments computation" begin
        rng = Random.Xoshiro(42)
        data = randn(rng, 500, 1)
        m_data = MacroEconometricModels._compute_data_moments(data; lags=[1])
        # 1 mean + 1 product moment + 1 autocov = 3
        @test length(m_data) == 3
        @test m_data[1] ≈ sum(data[:, 1]) / 500 atol=1e-10
        @test m_data[2] ≈ dot(data[:, 1], data[:, 1]) / 500 atol=1e-10

        # Multi-variable data moments
        data2 = randn(rng, 500, 2)
        m_data2 = MacroEconometricModels._compute_data_moments(data2; lags=[1, 3])
        # ny=2: 2 means + 3 product moments + 2*2 autocov = 2 + 3 + 4 = 9
        @test length(m_data2) == 9

        # observable_indices filtering
        data3 = randn(rng, 500, 3)
        m_sub = MacroEconometricModels._compute_data_moments(data3; lags=[1], observable_indices=[1, 3])
        # 2 means + 3 product moments + 2 autocov = 7
        @test length(m_sub) == 7
    end

    @testset "Perturbation-order analytical GMM" begin
        spec = @model DSGEMod182 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Generate data from known parameters
        sol_true = solve(spec; method=:perturbation, order=2)
        data = simulate(sol_true, 500; rng=Random.Xoshiro(42))

        # Estimate with perturbation order 2
        bounds = ParameterTransform{Float64}([0.01], [0.999])
        est = estimate_dsge(spec, data, [:ρ];
                             method=:analytical_gmm,
                             solve_method=:perturbation,
                             solve_order=2,
                             auto_lags=[1],
                             bounds=bounds)

        @test est.converged
        @test est.method == :analytical_gmm
        @test est.solution isa MacroEconometricModels.PerturbationSolution
        # Parameter should be recovered within CI
        @test abs(est.theta[1] - 0.85) < 0.15
        @test est.J_stat >= 0.0
        @test isnan(est.J_pvalue)  # identity weighting: J not chi-squared (T089 M-29)
    end

    @testset "Innovation variance 2nd order" begin
        hx_s = [0.9;;]
        eta_x = [0.01;;]
        Var_xf = MacroEconometricModels._dlyap_doubling(hx_s, eta_x * eta_x')

        Var_inov = MacroEconometricModels._innovation_variance_2nd(
            hx_s, eta_x, Var_xf, 1, 1)

        # nz = 2*1 + 1 = 3
        @test size(Var_inov) == (3, 3)
        # Block (1,1) = eta_x * eta_x' = 0.0001
        @test Var_inov[1, 1] ≈ 0.01^2 atol=1e-12
        # Symmetric
        @test Var_inov ≈ Var_inov' atol=1e-15
        # Positive semi-definite
        @test all(eigvals(Symmetric(Var_inov)) .>= -1e-12)
    end

    @testset "Extract xx block" begin
        # nx=2, n_eps=1, nv=3 → nv²=9, nx²=4
        M = reshape(collect(1.0:18.0), 2, 9)
        Mxx = MacroEconometricModels._extract_xx_block(M, 2, 3)
        @test size(Mxx) == (2, 4)
        # Column (1,1) of v⊗v = column 1 of M → column 1 of Mxx
        @test Mxx[:, 1] == M[:, 1]
        # Column (1,2) of v⊗v = column 2 of M → column 2 of Mxx
        @test Mxx[:, 2] == M[:, 2]
        # Column (2,1) of v⊗v = column 4 of M (=(2-1)*3+1) → column 3 of Mxx
        @test Mxx[:, 3] == M[:, 4]
        # Column (2,2) of v⊗v = column 5 of M (=(2-1)*3+2) → column 4 of Mxx
        @test Mxx[:, 4] == M[:, 5]
    end

    @testset "2nd-order risk correction: non-zero mean" begin
        spec = @model DSGEMod183 begin
            @parameters ρ = 0.9 σ = 0.1
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol2 = solve(spec; method=:perturbation, order=2)

        result = MacroEconometricModels._augmented_moments_2nd(sol2; lags=[1])

        # Mean exists and is finite
        @test all(isfinite.(result[:E_y]))
        @test result[:E_y] == [0.0]  # T159: linear model ⇒ zero 2nd-order mean correction (observed bit-exact)
        # Variance is positive
        @test all(diag(result[:Var_y]) .> 0)
    end

    @testset "Data moments match analytical for generated data" begin
        spec = @model DSGEMod184 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol1 = solve(spec; method=:perturbation, order=1)

        # Generate long simulation
        data = simulate(sol1, 30_000; rng=Random.Xoshiro(123))

        # Data moments should converge to model moments
        m_model = analytical_moments(sol1; lags=1, format=:gmm)
        m_data = MacroEconometricModels._compute_data_moments(data; lags=[1])

        @test length(m_model) == length(m_data)
        # Mean ≈ 0 for order 1
        @test abs(m_data[1]) < 0.01
        # Product moment ≈ theoretical variance
        theoretical_var = 0.01^2 / (1 - 0.9^2)
        @test m_data[2] ≈ theoretical_var atol=0.10 * theoretical_var
    end

    @testset "Closed-form 2nd-order matches simulation" begin
        spec = @model DSGEMod185 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol2 = solve(spec; method=:perturbation, order=2)

        # Closed-form moments
        mom_cf = analytical_moments(sol2; lags=1, format=:gmm)

        # Simulation-based moments (long run). Shocks are inverse-CDF
        # normals from a uniform stream: `randn` streams diverge between Julia
        # 1.10 and 1.12 past ~10⁴ draws (ziggurat change), but the uniform
        # `rand` stream is bit-identical, so these shocks — and this seed —
        # reproduce exactly on every CI version. (`simulate` with
        # `shock_draws` is pure deterministic recursion.)
        su = rand(Random.Xoshiro(7), 500_000, 1)
        e = Distributions.quantile.(Distributions.Normal(),
                                    clamp.(su, eps(), 1 - eps()))
        sim = simulate(sol2, 500_000; shock_draws=e)
        m_sim = MacroEconometricModels._compute_data_moments(sim; lags=[1])

        @test length(mom_cf) == length(m_sim)
        # Should match within sampling error (generous tolerance for mean near zero)
        for i in eachindex(mom_cf)
            @test mom_cf[i] ≈ m_sim[i] atol=max(abs(m_sim[i]) * 0.15, 2e-4)
        end
    end

    @testset "Multi-variable model moments" begin
        spec = @model DSGEMod186 begin
            @parameters ρ₁ = 0.8 ρ₂ = 0.7 σ₁ = 0.01 σ₂ = 0.02
            @variables x, y
            @shocks ε₁, ε₂
            @equations begin
                x[t] = ρ₁ * x[t-1] + σ₁ * ε₁[t]
                y[t] = ρ₂ * y[t-1] + σ₂ * ε₂[t]
            end
        end
        spec = compute_steady_state(spec)
        sol2 = solve(spec; method=:perturbation, order=2)

        mom = analytical_moments(sol2; lags=2, format=:gmm)
        # ny=2: 2 means + 3 product moments + 2*2 autocov = 2 + 3 + 4 = 9
        @test length(mom) == 9
        @test all(isfinite.(mom))
        # T159: closed-form AR(1) theory (Lyapunov matches to fp; rtol=1e-10).
        @test mom[1:2] == [0.0, 0.0]
        @test mom[3] ≈ 0.01^2 / (1 - 0.8^2) rtol = 1e-10
        @test mom[4] == 0.0
        @test mom[5] ≈ 0.02^2 / (1 - 0.7^2) rtol = 1e-10
        @test mom[6] ≈ 0.8 * mom[3] rtol = 1e-10
        @test mom[7] ≈ 0.7 * mom[5] rtol = 1e-10
        @test mom[8] ≈ 0.8 * mom[6] rtol = 1e-10
        @test mom[9] ≈ 0.7 * mom[7] rtol = 1e-10
    end

    @testset "Backward compatibility: default format unchanged" begin
        spec = @model DSGEMod187 begin
            @parameters ρ = 0.9 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Order 1: default format matches existing behavior
        sol1 = solve(spec; method=:perturbation, order=1)
        sol_g = solve(spec; method=:gensys)
        mom_p = analytical_moments(sol1; lags=1)
        mom_g = analytical_moments(sol_g; lags=1)
        @test length(mom_p) == length(mom_g)
        @test mom_p ≈ mom_g atol=1e-8

        # Order 2: default format uses simulation (backward compatible)
        sol2 = solve(spec; method=:perturbation, order=2)
        mom_sim = analytical_moments(sol2; lags=1)
        @test length(mom_sim) == length(mom_g)  # same format
    end

    @testset "Existing analytical_gmm still works" begin
        spec = @model DSGEMod188 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:gensys)
        data = simulate(sol, 200; rng=Random.Xoshiro(42))

        # Old API: estimate_dsge with analytical_gmm, no perturbation kwargs
        bounds = ParameterTransform{Float64}([0.01], [0.999])
        est = estimate_dsge(spec, data, [:ρ];
                             method=:analytical_gmm,
                             bounds=bounds)
        @test est.converged
        @test est.method == :analytical_gmm
        @test est.solution isa MacroEconometricModels.DSGESolution
    end

    @testset "Round-trip perturbation GMM estimation" begin
        _suppress_warnings() do
        spec = @model DSGEMod189 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Generate data from known model
        sol_true = solve(spec; method=:perturbation, order=2)
        data = simulate(sol_true, 1000; rng=Random.Xoshiro(7777))

        # Estimate ρ with perturbation order 2, multiple autocov lags
        bounds = ParameterTransform{Float64}([0.01], [0.999])
        est = estimate_dsge(spec, data, [:ρ];
                             method=:analytical_gmm,
                             solve_method=:perturbation,
                             solve_order=2,
                             auto_lags=[1, 3],
                             bounds=bounds)

        @test est.converged
        @test abs(est.theta[1] - 0.85) < 0.2
        @test est.J_stat >= 0.0

        # Show works
        io = IOBuffer()
        show(io, est)
        output = String(take!(io))
        @test occursin("analytical_gmm", output)
        end
    end

    @testset "GMM estimation of order-2 model on 3rd-order data" begin
        _suppress_warnings() do
        spec = @model DSGEMod190 begin
            @parameters ρ = 0.85 σ = 0.01
            @variables y
            @shocks ε
            @equations begin
                y[t] = ρ * y[t-1] + σ * ε[t]
            end
        end
        spec = compute_steady_state(spec)

        # Generate data from 3rd-order solution
        sol_true = solve(spec; method=:perturbation, order=3)
        data = simulate(sol_true, 500; rng=Random.Xoshiro(42))

        # Estimate with perturbation order 2 (order-2/order-3 divergence is O(σ²) here)
        bounds = ParameterTransform{Float64}([0.01], [0.999])
        est = estimate_dsge(spec, data, [:ρ];
                             method=:analytical_gmm,
                             solve_method=:perturbation,
                             solve_order=2,
                             auto_lags=[1],
                             bounds=bounds)

        @test est.converged
        @test est.method == :analytical_gmm
        @test est.solution isa MacroEconometricModels.PerturbationSolution
        @test est.solution.order == 2
        @test abs(est.theta[1] - 0.85) < 0.15
        @test est.J_stat >= 0.0
        end
    end

end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Projection Methods (Chebyshev Collocation)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Projection Methods" begin

@testset "ProjectionSolution type" begin
    @test isdefined(MacroEconometricModels, :ProjectionSolution)
    @test ProjectionSolution <: Any
end

@testset "Quadrature" begin
    @testset "Gauss-Hermite nodes and weights" begin
        for n in [3, 5, 7]
            nodes, weights = MacroEconometricModels._gauss_hermite_nodes_weights(n)
            @test length(nodes) == n
            @test length(weights) == n
            # Weights sum to √π
            @test sum(weights) ≈ sqrt(π) atol=1e-12
            # Nodes are symmetric around 0
            @test sort(nodes) ≈ sort(-reverse(nodes)) atol=1e-12
        end
        # Error for n < 1
        @test_throws ArgumentError MacroEconometricModels._gauss_hermite_nodes_weights(0)
    end

    @testset "Gauss-Hermite polynomial exactness" begin
        nodes5, w5 = MacroEconometricModels._gauss_hermite_nodes_weights(5)
        # ∫ exp(-x²) dx = √π
        @test dot(w5, ones(5)) ≈ sqrt(π) atol=1e-12
        # ∫ x² exp(-x²) dx = √π/2
        @test dot(w5, nodes5.^2) ≈ sqrt(π) / 2 atol=1e-12
        # ∫ x⁴ exp(-x²) dx = 3√π/4
        @test dot(w5, nodes5.^4) ≈ 3 * sqrt(π) / 4 atol=1e-12
        # ∫ x⁸ exp(-x²) dx = 105√π/16 (degree 8 ≤ 2*5-1=9)
        @test dot(w5, nodes5.^8) ≈ 105 * sqrt(π) / 16 atol=1e-10
    end

    @testset "Gauss-Hermite scaled" begin
        Σ = [1.0 0.0; 0.0 1.0]
        nodes, weights = MacroEconometricModels._gauss_hermite_scaled(3, Σ)
        @test size(nodes) == (9, 2)
        @test length(weights) == 9
        # Weights sum to 1 (probability measure)
        @test sum(weights) ≈ 1.0 atol=1e-12
        # E[x_i] = 0
        for j in 1:2
            @test abs(dot(weights, nodes[:, j])) < 1e-12
        end
        # E[x_i²] = 1 (unit variance)
        for j in 1:2
            @test dot(weights, nodes[:, j].^2) ≈ 1.0 atol=1e-10
        end

        # Non-identity covariance
        Σ2 = [2.0 0.5; 0.5 1.0]
        nodes2, w2 = MacroEconometricModels._gauss_hermite_scaled(3, Σ2)
        @test sum(w2) ≈ 1.0 atol=1e-12
        # E[x₁²] = Σ₁₁ = 2
        @test dot(w2, nodes2[:, 1].^2) ≈ 2.0 atol=1e-10
        # E[x₂²] = Σ₂₂ = 1
        @test dot(w2, nodes2[:, 2].^2) ≈ 1.0 atol=1e-10
        # E[x₁ x₂] = Σ₁₂ = 0.5
        @test dot(w2, nodes2[:, 1] .* nodes2[:, 2]) ≈ 0.5 atol=1e-10
    end

    @testset "Monomial rule" begin
        for n_eps in [1, 2, 3, 5]
            nodes, weights = MacroEconometricModels._monomial_nodes_weights(n_eps)
            @test size(nodes, 1) == 2 * n_eps + 1
            @test size(nodes, 2) == n_eps
            @test length(weights) == 2 * n_eps + 1
            # Weights sum to 1
            @test sum(weights) ≈ 1.0 atol=1e-12
            # E[x_j] = 0
            for j in 1:n_eps
                @test dot(weights, nodes[:, j]) ≈ 0.0 atol=1e-12
            end
            # E[x_j²] = 1
            for j in 1:n_eps
                @test dot(weights, nodes[:, j].^2) ≈ 1.0 atol=1e-12
            end
        end
        # Error for n_eps < 1
        @test_throws ArgumentError MacroEconometricModels._monomial_nodes_weights(0)
    end
end

@testset "Chebyshev basis" begin
    @testset "Chebyshev nodes" begin
        nodes = MacroEconometricModels._chebyshev_nodes(5)
        @test length(nodes) == 5
        @test nodes[1] ≈ 1.0 atol=1e-14
        @test nodes[5] ≈ -1.0 atol=1e-14
        @test nodes[3] ≈ 0.0 atol=1e-14
        @test all(-1 .<= nodes .<= 1)
        # Error for n < 2
        @test_throws ArgumentError MacroEconometricModels._chebyshev_nodes(1)
    end

    @testset "Chebyshev polynomial evaluation" begin
        x = 0.5
        vals = MacroEconometricModels._chebyshev_eval(x, 4)
        @test vals[1] ≈ 1.0 atol=1e-14       # T_0
        @test vals[2] ≈ 0.5 atol=1e-14       # T_1
        @test vals[3] ≈ 2*0.25 - 1 atol=1e-14 # T_2 = -0.5
        @test vals[4] ≈ 4*0.125 - 3*0.5 atol=1e-14  # T_3 = 4x^3-3x
        @test length(vals) == 5  # T_0 through T_4

        # Boundary values: T_n(1) = 1 for all n
        vals1 = MacroEconometricModels._chebyshev_eval(1.0, 5)
        @test all(v -> v ≈ 1.0, vals1)

        # Boundary values: T_n(-1) = (-1)^n
        valsm1 = MacroEconometricModels._chebyshev_eval(-1.0, 5)
        for k in 0:5
            @test valsm1[k + 1] ≈ (-1.0)^k atol=1e-14
        end
    end

    @testset "Scale/unscale round-trip" begin
        bounds = [1.0 5.0; -2.0 3.0]
        x_phys = [3.0, 0.5]
        z = MacroEconometricModels._scale_to_unit(x_phys, bounds)
        @test all(-1 .<= z .<= 1)
        x_back = MacroEconometricModels._scale_from_unit(z, bounds)
        @test x_back ≈ x_phys atol=1e-14

        # Boundary checks
        x_lo = [1.0, -2.0]
        @test MacroEconometricModels._scale_to_unit(x_lo, bounds) ≈ [-1.0, -1.0] atol=1e-14
        x_hi = [5.0, 3.0]
        @test MacroEconometricModels._scale_to_unit(x_hi, bounds) ≈ [1.0, 1.0] atol=1e-14

        # Matrix versions
        X_phys = [3.0 0.5; 1.0 -2.0; 5.0 3.0]
        Z = MacroEconometricModels._scale_to_unit(X_phys, bounds)
        @test size(Z) == (3, 2)
        X_back = MacroEconometricModels._scale_from_unit(Z, bounds)
        @test X_back ≈ X_phys atol=1e-14
    end

    @testset "Tensor-product basis matrix" begin
        nodes1d = MacroEconometricModels._chebyshev_nodes(3)
        X = reshape(nodes1d, 3, 1)
        mi = reshape([0; 1; 2], 3, 1)
        B = MacroEconometricModels._chebyshev_basis_multi(X, mi)
        @test size(B) == (3, 3)
        @test cond(B) < 100

        # 2D test
        nodes2d, mi2d = MacroEconometricModels._tensor_grid(2, 2)
        B2d = MacroEconometricModels._chebyshev_basis_multi(nodes2d, mi2d)
        @test size(B2d) == (9, 9)
        @test cond(B2d) < 1e6  # should be reasonably conditioned
    end
end

@testset "Grid construction" begin
    @testset "Tensor grid" begin
        for nx in [1, 2, 3]
            degree = 3
            nodes, mi = MacroEconometricModels._tensor_grid(nx, degree)
            expected_nodes = (degree + 1)^nx
            @test size(nodes, 1) == expected_nodes
            @test size(nodes, 2) == nx
            @test size(mi, 1) == expected_nodes
            @test size(mi, 2) == nx
            @test all(-1 .<= nodes .<= 1)
            @test all(0 .<= mi .<= degree)
        end
    end

    @testset "Smolyak grid" begin
        for (nx, mu) in [(2, 2), (2, 3), (3, 2)]
            nodes, mi = MacroEconometricModels._smolyak_grid(nx, mu)
            tensor_nodes, _ = MacroEconometricModels._tensor_grid(nx, mu + nx)
            # Smolyak grid should have fewer points than the full tensor grid
            @test size(nodes, 1) < size(tensor_nodes, 1)
            @test size(nodes, 2) == nx
            @test all(-1 .<= nodes .<= 1)
        end

        # 2D mu=1: known node count
        nodes_21, mi_21 = MacroEconometricModels._smolyak_grid(2, 1)
        @test size(nodes_21, 2) == 2
        @test size(nodes_21, 1) >= 5  # at least the cross pattern
    end
end

@testset "Linear AR(1) projection" begin
    spec = @model DSGEMod191 begin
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

    sol = solve(spec; method=:projection, degree=5, verbose=false)

    @test sol isa MacroEconometricModels.ProjectionSolution
    @test sol.converged
    @test sol.residual_norm < 1e-8
    @test sol.method == :projection
    @test sol.iterations <= 10

    # evaluate_policy at steady state should return steady state
    y_ss = evaluate_policy(sol, [0.0])
    @test length(y_ss) == 1
    @test abs(y_ss[1]) < 1e-6

    # Linear model: projection should recover linear policy
    pert_sol = solve(spec; method=:gensys)
    for x_val in [-0.02, -0.01, 0.0, 0.01, 0.02]
        y_proj = evaluate_policy(sol, [x_val])
        y_pert = pert_sol.G1[1, 1] * x_val  # linear: y = G1 * x (deviation)
        @test abs(y_proj[1] - y_pert) < 1e-4
    end

    # max_euler_error should be small
    euler_err = max_euler_error(sol; n_test=100, rng=Random.Xoshiro(42))
    @test euler_err < 1e-6
end

@testset "Projection simulate and irf" begin
    spec = @model DSGEMod192 begin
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
    sol = solve(spec; method=:projection, degree=5, verbose=false)

    # simulate returns T × n matrix (one shared rng ⇒ same stream as the old seed!(42))
    rng = Random.Xoshiro(42)
    Y_sim = simulate(sol, 100; rng=rng)
    @test size(Y_sim) == (100, 1)
    @test all(abs.(Y_sim) .< 1.0)

    # simulate with explicit shock_draws
    shocks = zeros(50, 1)
    shocks[1, 1] = 1.0
    Y_det = simulate(sol, 50; shock_draws=shocks)
    @test size(Y_det) == (50, 1)

    # irf returns ImpulseResponse
    irfs = irf(sol, 20; n_sim=200, rng=rng)
    @test irfs isa ImpulseResponse
    @test size(irfs.values) == (20, 1, 1)
    # First period: should be close to σ = 0.01 (impact of unit shock)
    @test abs(irfs.values[1, 1, 1] - 0.01) < 0.005
    # IRF should decay
    @test abs(irfs.values[20, 1, 1]) < abs(irfs.values[1, 1, 1])
end

@testset "Projection GIRF reproducibility (#217)" begin
    spec = @model DSGEMod193 begin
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
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    # GIRF is reproducible for a fixed rng (per-rep Xoshiro seeds derive from it)
    ir1 = irf(sol, 15; n_sim=100, rng=Random.Xoshiro(217))
    ir2 = irf(sol, 15; n_sim=100, rng=Random.Xoshiro(217))
    @test ir1.values == ir2.values
    # h=0 (t=1) response is deterministic — independent of n_sim / rng (no future shock yet)
    ir3 = irf(sol, 15; n_sim=300, rng=Random.Xoshiro(999))
    @test ir1.values[1, 1, 1] ≈ ir3.values[1, 1, 1] atol = 1e-12
end

@testset "ProjectionSolution.impact cached (#225)" begin
    M = MacroEconometricModels
    spec = @model DSGEMod194 begin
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
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    # the cached field equals a fresh companion-QZ solve (what irf/simulate used to recompute)
    @test sol.impact ≈ M._gensys_qz(sol.spec, sol.linear).impact
    @test size(sol.impact) == (nvars(sol), nshocks(sol))
    # simulate/irf now read sol.impact; zero shocks ⇒ stay at steady state
    @test all(abs.(simulate(sol, 30; shock_draws=zeros(30, 1))) .< 1e-8)
end

@testset "Collocation QR step == normal equations (#225 part 2)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(2252)
    # For the same well-conditioned Jacobian and residual, the column-pivoted QR least-squares
    # step equals the former J'J normal-equations step to tight tolerance (the collocation
    # Newton solver now uses the QR form to avoid squaring cond(J)).
    m = 20
    J = Matrix{Float64}(2.0I, m, m) .+ 0.3 .* randn(rng, m, m)   # well-conditioned, square
    R = randn(rng, m)
    delta_qr = -(qr(J, ColumnNorm()) \ R)
    delta_ne = -(M.robust_inv(J' * J) * (J' * R))
    @test delta_qr ≈ delta_ne rtol = 1e-8

    # End-to-end: the reused-Jacobian + QR solver still converges to a small residual.
    spec = @model DSGEMod195 begin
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
    sol = solve(spec; method=:projection, degree=5, verbose=false)
    @test sol.converged
    @test sol.residual_norm < 1e-8
end

@testset "API integration" begin
    spec = @model DSGEMod196 begin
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

    @testset "show() works" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        io = IOBuffer()
        show(io, sol)
        output = String(take!(io))
        @test occursin("Projection", output)
        @test occursin("Chebyshev", output) || occursin("projection", lowercase(output))
        @test occursin("Converged", output)
    end

    @testset "Grid auto-selection" begin
        sol = solve(spec; method=:projection, degree=3, grid=:auto, verbose=false)
        @test sol.grid_type == :tensor  # 1 state → tensor
    end

    @testset "Quadrature auto-selection" begin
        sol = solve(spec; method=:projection, degree=3, quadrature=:auto, verbose=false)
        @test sol.quadrature == :gauss_hermite  # 1 shock → GH
    end

    @testset "Accessors" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        @test nvars(sol) == 1
        @test nshocks(sol) == 1
        @test MacroEconometricModels.nstates(sol) >= 1
        @test MacroEconometricModels.ncontrols(sol) >= 0
        @test is_determined(sol) == sol.converged
        @test is_stable(sol) == sol.converged
    end

    @testset "evaluate_policy matrix input" begin
        sol = solve(spec; method=:projection, degree=3, verbose=false)
        X_mat = reshape([-0.02, -0.01, 0.0, 0.01, 0.02], 5, 1)
        Y = evaluate_policy(sol, X_mat)
        @test size(Y) == (5, 1)
        # Each row should match single-point evaluation
        for i in 1:5
            y_single = evaluate_policy(sol, [X_mat[i, 1]])
            @test Y[i, 1] ≈ y_single[1] atol=1e-14
        end
    end

    @testset "Backward compatibility" begin
        sol_gensys = solve(spec; method=:gensys)
        @test sol_gensys isa DSGESolution
        sol_bk = solve(spec; method=:blanchard_kahn)
        @test sol_bk isa DSGESolution
        sol_pert = solve(spec; method=:perturbation, order=2)
        @test sol_pert isa PerturbationSolution
    end

    @testset "Projection threaded matches sequential" begin
        sol_seq = solve(spec; method=:projection, degree=3, threaded=false, verbose=false)
        sol_par = solve(spec; method=:projection, degree=3, threaded=true, verbose=false)

        @test sol_seq.converged
        @test sol_par.converged

        for x_val in [-0.02, 0.0, 0.02]
            y_seq = evaluate_policy(sol_seq, [x_val])
            y_par = evaluate_policy(sol_par, [x_val])
            @test abs(y_seq[1] - y_par[1]) < 1e-6
        end
    end
end

@testset "Nonlinear growth model" begin
    # Neoclassical growth model (standard timing: k[t-1] is beginning-of-period capital)
    # Euler: c[t]^(-γ) = β * c[t+1]^(-γ) * (α * k[t]^(α-1) + 1 - δ)
    # Resource: k[t] = k[t-1]^α + (1-δ)*k[t-1] - c[t] + σ_e*ε[t]
    spec = @model DSGEMod197 begin
        @parameters begin
            α = 0.36
            β = 0.99
            δ = 0.025
            γ = 2.0
            σ_e = 0.01
        end
        @variables k, c
        @shocks ε
        @equations begin
            c[t]^(-γ) - β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ) = 0
            k[t] - k[t-1]^α - (1 - δ) * k[t-1] + c[t] - σ_e * ε[t] = 0
        end
        @steady_state begin
            local k_ss = (α / (1/β - 1 + δ))^(1 / (1 - α))
            local c_ss = k_ss^α - δ * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec = compute_steady_state(spec)
    k_ss = spec.values[1]
    c_ss = spec.values[2]

    sol = solve(spec; method=:projection, degree=5, scale=3.0, verbose=false, tol=1e-3)

    @test sol isa ProjectionSolution
    @test sol.converged
    @test sol.residual_norm < 1e-3

    # Policy at SS should return approximately SS
    y_at_ss = evaluate_policy(sol, [k_ss])
    @test abs(y_at_ss[1] - k_ss) / k_ss < 0.01  # within 1%
    @test abs(y_at_ss[2] - c_ss) / c_ss < 0.01

    # Euler error check
    euler_err = max_euler_error(sol; n_test=200, rng=Random.Xoshiro(123))
    @test euler_err < 1e-2
end

@testset "Projection vs perturbation accuracy" begin
    spec = @model DSGEMod198 begin
        @parameters begin
            α = 0.36
            β = 0.99
            δ = 0.025
            γ = 2.0
            σ_e = 0.05
        end
        @variables k, c
        @shocks ε
        @equations begin
            c[t]^(-γ) - β * c[t+1]^(-γ) * (α * k[t]^(α - 1) + 1 - δ) = 0
            k[t] - k[t-1]^α - (1 - δ) * k[t-1] + c[t] - σ_e * ε[t] = 0
        end
        @steady_state begin
            local k_ss = (α / (1/β - 1 + δ))^(1 / (1 - α))
            local c_ss = k_ss^α - δ * k_ss
            k = k_ss
            c = c_ss
        end
    end
    spec = compute_steady_state(spec)

    sol_proj = solve(spec; method=:projection, degree=5, scale=3.0, verbose=false, tol=1e-3)
    sol_pert = solve(spec; method=:gensys)

    k_ss = spec.values[1]
    c_ss = spec.values[2]

    # Both agree near steady state
    y_proj_ss = evaluate_policy(sol_proj, [k_ss])
    @test abs(y_proj_ss[1] - k_ss) / k_ss < 0.01
    @test abs(y_proj_ss[2] - c_ss) / c_ss < 0.01

    # At state bounds, projection and perturbation should both produce valid values
    k_low = sol_proj.state_bounds[1, 1]
    y_proj_low = evaluate_policy(sol_proj, [k_low])

    # Perturbation: G1 maps full y_{t-1} deviations to y_t deviations
    state_idx = sol_proj.state_indices
    y_lag_dev = zeros(length(spec.values))
    y_lag_dev[state_idx[1]] = k_low - k_ss
    y_pert_low = sol_pert.G1 * y_lag_dev .+ [k_ss, c_ss]

    # Both should produce valid (finite) values
    # T159: kept — state-bounds smoke (approximations diverge off-SS by design); near-SS agreement pinned above at 1%.
    @test all(isfinite.(y_proj_low))
    @test all(isfinite.(y_pert_low))
    @test length(y_proj_low) == 2
    @test length(y_pert_low) == 2
end

end # Projection Methods

# ─────────────────────────────────────────────────────────────────────────────
# Section: Policy Function Iteration (PFI / Time Iteration)
# ─────────────────────────────────────────────────────────────────────────────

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

FAST || @testset "PFI threaded matches sequential" begin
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

# ─────────────────────────────────────────────────────────────────────────────
# Section: Value Function Iteration (VFI) — genuine Bellman iteration
# ─────────────────────────────────────────────────────────────────────────────

# Shared RBC / stochastic-growth spec and Bellman primitives for the VFI suite.
# State x = [k_{t-1}, a_t] (matches linearization state_indices = [:k, :a]).
# Control is consumption. Next capital is residual from the resource constraint.
function _vfi_rbc_spec()
    spec = @model DSGEMod208 begin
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
    return compute_steady_state(spec)
end

function _vfi_rbc_bellman(spec)
    function transition(x, ctrl, ε, θ)
        k, a = x[1], x[2]
        c = ctrl[1]
        k_next = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k - c
        a_next = θ[:ρ] * a + θ[:σ] * ε[1]
        return [k_next, a_next]
    end
    function control_bounds(x, θ)
        k, a = x[1], x[2]
        y = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k
        lo = max(y * T_lo(θ), 1e-8)
        hi = max(y - 1e-8, lo + 1e-8)
        return ([lo], [hi])
    end
    function outcome(x, ctrl, θ)
        k, a = x[1], x[2]
        c = ctrl[1]
        k_next = exp(a) * k^θ[:α] + (1 - θ[:δ]) * k - c
        return [c, k_next, a]
    end
    return (
        utility = log,
        beta = :β,
        consumption = :c,
        controls = [:c],
        transition = transition,
        control_bounds = control_bounds,
        outcome = outcome,
    )
end

T_lo(::Dict) = 1e-4

# Two-control RA fixture for the #818 multi-control optimizer tests: RBC with
# variable labor (states [k, a], controls [c, l]).
function _vfi_labor_spec()
    spec = @model DSGEMod209 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
            ψ = 1.5
        end
        @variables c, l, k, a
        @shocks ε
        @equations begin
            :euler => 1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) * l[t+1]^(1 - α) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α * l[t]^(1 - α) + (1 - δ) * k[t-1]
            ψ * c[t] / (1 - l[t]) = (1 - α) * exp(a[t]) * k[t-1]^α * l[t]^(-α)
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    return compute_steady_state(spec; initial_guess=[1.0, 0.36, 13.9, 0.0])
end

function _vfi_labor_bellman(spec)
    function transition(x, ctrl, ε, θ)
        k, a = x[1], x[2]
        c, l = ctrl[1], ctrl[2]
        k_next = exp(a) * k^θ[:α] * l^(1 - θ[:α]) + (1 - θ[:δ]) * k - c
        a_next = θ[:ρ] * a + θ[:σ] * ε[1]
        return [k_next, a_next]
    end
    function control_bounds(x, θ)
        k, a = x[1], x[2]
        y = exp(a) * k^θ[:α] * 0.3^(1 - θ[:α]) + (1 - θ[:δ]) * k
        return ([1e-8, 1e-4], [max(y - 1e-8, 2e-8), 1 - 1e-4])
    end
    function outcome(x, ctrl, θ)
        k, a = x[1], x[2]
        c, l = ctrl[1], ctrl[2]
        k_next = exp(a) * k^θ[:α] * l^(1 - θ[:α]) + (1 - θ[:δ]) * k - c
        return [c, l, k_next, a]
    end
    util(y, y_lag, ε, θ) = log(y[1]) + θ[:ψ] * log(max(1 - y[2], 1e-12))
    return (
        utility = util,
        beta = :β,
        controls = [:c, :l],
        transition = transition,
        control_bounds = control_bounds,
        outcome = outcome,
    )
end

# Nested 1-control restriction of the labor model (labor pinned at lbar) for
# the #818 Euler-error comparison. `lbar` enters as a parameter pinned via
# `update_params`.
function _vfi_nested_spec(lbar_val::Real, guess::AbstractVector)
    spec = @model DSGEMod210 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
            lbar = 0.3
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) * lbar^(1 - α) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α * lbar^(1 - α) + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    spec = update_params(spec, :lbar => Float64(lbar_val))
    return compute_steady_state(spec; initial_guess=collect(Float64, guess))
end

function _vfi_nested_bellman(spec, lbar::Real)
    lb = Float64(lbar)
    function transition(x, ctrl, ε, θ)
        k, a = x[1], x[2]
        k_next = exp(a) * k^θ[:α] * lb^(1 - θ[:α]) + (1 - θ[:δ]) * k - ctrl[1]
        return [k_next, θ[:ρ] * a + θ[:σ] * ε[1]]
    end
    function control_bounds(x, θ)
        k, a = x[1], x[2]
        y = exp(a) * k^θ[:α] * lb^(1 - θ[:α]) + (1 - θ[:δ]) * k
        lo = max(y * 1e-4, 1e-8)
        return ([lo], [max(y - 1e-8, lo + 1e-8)])
    end
    function outcome(x, ctrl, θ)
        k, a = x[1], x[2]
        k_next = exp(a) * k^θ[:α] * lb^(1 - θ[:α]) + (1 - θ[:δ]) * k - ctrl[1]
        return [ctrl[1], k_next, a]
    end
    return (
        utility = log,
        beta = :β,
        consumption = :c,
        controls = [:c],
        transition = transition,
        control_bounds = control_bounds,
        outcome = outcome,
    )
end

# Four-state RA fixture for the #819 Smolyak routing tests: stochastic growth
# with three independent AR(1) components (intractable on a tensor grid).
function _vfi_4state_spec()
    spec = @model DSGEMod211 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ1 = 0.95
            ρ2 = 0.9
            ρ3 = 0.5
            σ = 0.007
        end
        @variables c, k, a1, a2, a3
        @shocks ε1, ε2, ε3
        @equations begin
            1 / c[t] = β * (1 / c[t+1]) * (α * exp(a1[t+1] + a2[t+1] + a3[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a1[t] + a2[t] + a3[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a1[t] = ρ1 * a1[t-1] + σ * ε1[t]
            a2[t] = ρ2 * a2[t-1] + σ * ε2[t]
            a3[t] = ρ3 * a3[t-1] + σ * ε3[t]
        end
    end
    return compute_steady_state(spec; initial_guess=[2.78, 37.7, 0.0, 0.0, 0.0])
end

function _vfi_4state_bellman(spec)
    θ = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec).param_values
    ρs = Float64[θ[:ρ1], θ[:ρ2], θ[:ρ3]]
    function transition(x, ctrl, ε, θ)
        k_next = exp(sum(x[2:4])) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1] - ctrl[1]
        return [k_next, [ρs[i] * x[1 + i] + θ[:σ] * ε[i] for i in 1:3]...]
    end
    function control_bounds(x, θ)
        y = exp(sum(x[2:4])) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1]
        lo = max(y * 1e-4, 1e-8)
        return ([lo], [max(y - 1e-8, lo + 1e-8)])
    end
    function outcome(x, ctrl, θ)
        k_next = exp(sum(x[2:4])) * x[1]^θ[:α] + (1 - θ[:δ]) * x[1] - ctrl[1]
        return [ctrl[1], k_next, x[2], x[3], x[4]]
    end
    return (
        utility = log,
        beta = :β,
        consumption = :c,
        controls = [:c],
        transition = transition,
        control_bounds = control_bounds,
        outcome = outcome,
    )
end

# Max consumption-Euler error of a 4-state solution over three capital points
# (x_ss[1] is capital). Shared by the #819 convergence and #821 anisotropic tests.
function _vfi_4state_maxeuler(sol, spec, x_ss)
    M = MacroEconometricModels
    qn4, qw4 = M._monomial_nodes_weights(3)
    θ4 = M._economy_to_compiled_spec(spec.economy, spec).param_values
    ρs = Float64[θ4[:ρ1], θ4[:ρ2], θ4[:ρ3]]
    worst = 0.0
    k4 = x_ss[1]
    for x in ([k4, 0, 0, 0], [0.95 * k4, 0, 0, 0], [1.05 * k4, 0, 0, 0])
        y = evaluate_policy(sol, x)
        k1 = exp(sum(x[2:4])) * x[1]^θ4[:α] + (1 - θ4[:δ]) * x[1] - y[1]
        acc = 0.0
        for q in eachindex(qw4)
            iszero(qw4[q]) && continue
            ap = [ρs[i] * x[1 + i] + θ4[:σ] * qn4[q, i] for i in 1:3]
            R = θ4[:α] * exp(sum(ap)) * k1^(θ4[:α] - 1) + 1 - θ4[:δ]
            acc += qw4[q] * (1 / evaluate_policy(sol, [k1, ap...])[1]) * R
        end
        worst = max(worst, abs(1 - θ4[:β] * acc * y[1]))
    end
    return worst
end

@testset "Value Function Iteration" begin

    spec = _vfi_rbc_spec()
    kw = _vfi_rbc_bellman(spec)
    sol = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=200, howard_steps=10,
                     n_choice=17, verbose=false)
    x_ss = spec.values[sol.state_indices]

@testset "@model @optimize Bellman fields fill vfi_solver kwargs" begin
    econ_opt = @model DSGEMod212 begin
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
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    @test econ_opt.compiled.optimize !== nothing
    @test econ_opt.compiled.optimize.choices == [:c, :k]
    econ_opt2 = update_params(econ_opt, :β => 0.985)
    @test econ_opt2.compiled.optimize !== nothing
    @test econ_opt2.compiled.optimize.choices == [:c, :k]
end

@testset "@model @optimize compound utility: CRRA (MSR-12)" begin
    # @testset is a soft local scope: `sol =` / `spec =` would clobber the
    # hoisted log-utility solve used by the rest of this file.
    econ_crra = @model DSGEMod213 begin
        @parameters begin
            β = 0.99
            α = 0.36
            δ = 0.025
            ρ = 0.95
            σ = 0.007
            γ = 1.01
        end
        @variables c, k, a
        @shocks ε
        @equations begin
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=(c[t]^(1 - γ) / (1 - γ))
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    ss_crra = compute_steady_state(econ_crra)
    sol_crra = solve(econ_crra; ss=ss_crra, method=:vfi, degree=3, n_grid=8,
                     max_iter=200, howard_steps=10, n_choice=17, verbose=false)
    @test sol_crra.converged
    x_ss_crra = ss_crra.values[sol_crra.state_indices]
    @test isfinite(evaluate_policy(sol_crra, x_ss_crra)[1])
    @test evaluate_policy(sol_crra, x_ss_crra)[1] > 0  # T159: CRRA consumption is positive at an interior SS (exact)
end

@testset "@model @optimize utility: unknown symbol (MSR-12)" begin
    err = try
        @eval @model DSGEMod214 begin
            @parameters β = 0.99
            @variables c, k
            @shocks ε
            @equations begin
                k[t] = 0.9 * k[t-1] + ε[t]
            end
            @optimize begin
                @objective discount=β flow=log(Q[t])
                @choose c
                @subject_to begin
                    :budget => c[t] + k[t] = k[t-1]
                end
            end
        end
        error("should have thrown")
    catch e
        e
    end
    @test occursin("Q", sprint(showerror, err))
end

@testset "Euler-only spec errors and names pfi_solver" begin
    spec_ar = @model DSGEMod215 begin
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
    spec_ar = compute_steady_state(spec_ar)
    err = try
        vfi_solver(spec_ar)
        error("vfi_solver should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("pfi_solver", sprint(showerror, err))
    @test occursin("utility", sprint(showerror, err))
    err2 = try
        solve(spec_ar; method=:vfi)
        error("solve(:vfi) should have thrown")
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("pfi_solver", sprint(showerror, err2))
end

@testset "Smolyak VFI solves the RBC (#819)" begin
    # Supersedes the pre-#819 guard (grid=:smolyak threw ArgumentError).
    sol_s = vfi_solver(spec; kw..., degree=3, n_grid=8, grid=:smolyak, smolyak_mu=2,
                       max_iter=200, howard_steps=10, n_choice=17, tol=1e-6,
                       verbose=false)
    @test sol_s.converged
    @test sol_s.grid_type == :smolyak
    @test size(sol_s.collocation_nodes, 1) == 13       # N(2,2)
    @test sol_s.n_basis == 13
    @test size(sol_s.smolyak_levels) == (6, 2)
    @test size(sol_s.value_fn) == (13, 1)
    # T159: kept — converged-solver smoke; grid dims pinned above.
    @test all(isfinite, sol_s.value_fn)
    v_ss = evaluate_value(sol_s, x_ss)
    @test isfinite(v_ss)
    # T159: Smolyak vs tensor VFI agree at SS (observed 4.9% — different grids, same Bellman problem).
    @test abs(v_ss - evaluate_value(sol, x_ss)) / abs(evaluate_value(sol, x_ss)) < 0.10
    nodes_s = physical_nodes(sol_s)
    @test size(nodes_s) == size(sol_s.collocation_nodes)
    @test all(-1 .<= sol_s.collocation_nodes .<= 1)
    # T159: kept — collocation-node smoke; the SS agreement above guards accuracy.
    @test isfinite(evaluate_value(sol_s, nodes_s[1, :]))
    y_ss = evaluate_policy(sol_s, x_ss)
    # T159: kept — the 0 < c < 10 pin below guards policy sanity.
    @test all(isfinite, y_ss)
    @test 0 < y_ss[1] < 10
end

@testset "Growth model stores V and converges" begin
    @test sol isa MacroEconometricModels.ProjectionSolution
    @test sol.converged
    @test sol.method == :vfi
    @test !isempty(sol.value_fn)
    @test !isempty(sol.value_coefficients)
    @test all(isfinite, sol.value_fn)
    @test !all(iszero, sol.value_fn)
    @test all(sol.value_fn .> 0)  # T159: log-utility RBC with c_ss > 1 ⇒ V > 0 everywhere (observed range [77, 112])
end

@testset "evaluate_value and V increasing in capital" begin
    v_ss = evaluate_value(sol, x_ss)
    # T159: kept — the monotonicity + lower-bound pins below guard V shape.
    @test isfinite(v_ss)
    k_ss = x_ss[1]
    v_lo = evaluate_value(sol, [0.95 * k_ss, 0.0])
    v_hi = evaluate_value(sol, [1.05 * k_ss, 0.0])
    @test v_hi > v_lo
    cspec_vfi = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec)
    @test v_ss > log(spec.values[1]) / (1 - cspec_vfi.param_values[:β]) * 0.25
end

@testset "#829 collocation_nodes are Chebyshev coords; physical_nodes are levels" begin
    nodes_u = sol.collocation_nodes
    @test all(-1 .<= nodes_u .<= 1)
    nodes_p = physical_nodes(sol)
    @test size(nodes_p) == size(nodes_u)
    lo = sol.state_bounds[:, 1]
    hi = sol.state_bounds[:, 2]
    for j in 1:size(nodes_p, 1)
        for d in 1:size(nodes_p, 2)
            @test lo[d] - 1e-10 <= nodes_p[j, d] <= hi[d] + 1e-10
        end
        # T159: kept — per-node smoke; the coordinate-mapping ≈ below is the test's real pin.
        @test isfinite(evaluate_value(sol, nodes_p[j, :]))
    end
    @test nodes_p ≈ MacroEconometricModels._scale_from_unit(nodes_u, sol.state_bounds)
end

@testset "Bellman residual is small after Howard PE" begin
    cspec_vfi = MacroEconometricModels._economy_to_compiled_spec(spec.economy, spec)
    β = cspec_vfi.param_values[:β]
    θ = cspec_vfi.param_values
    n_eps = cspec_vfi.n_exog
    Sigma_e = Matrix{Float64}(I, n_eps, n_eps)
    qn, qw = MacroEconometricModels._gauss_hermite_scaled(5, Sigma_e)
    max_res = 0.0
    for j in 1:size(sol.collocation_nodes, 1)
        z = sol.collocation_nodes[j, :]
        x = MacroEconometricModels._scale_from_unit(reshape(z, 1, :), sol.state_bounds)[1, :]
        y = evaluate_policy(sol, x)
        c = y[1]
        ev = 0.0
        for q in 1:length(qw)
            iszero(qw[q]) && continue
            ε = qn[q, :]
            xp = kw.transition(x, [c], ε, θ)
            ev += qw[q] * evaluate_value(sol, xp)
        end
        max_res = max(max_res, abs(evaluate_value(sol, x) - (log(c) + β * ev)))
    end
    # Residual uses the exported Chebyshev policy, not the native grid policy,
    # so it is larger than the iteration tolerance on V.
    @test max_res < 0.03
end

@testset "VFI policy agrees with PFI near SS (a = 0)" begin
    sol_p = pfi_solver(spec; degree=3, damping=0.5, max_iter=200, verbose=false)
    @test sol.converged
    k_ss = x_ss[1]
    for k in (0.97 * k_ss, k_ss, 1.03 * k_ss)
        y_v = evaluate_policy(sol, [k, 0.0])
        y_p = evaluate_policy(sol_p, [k, 0.0])
        @test abs(y_v[1] - y_p[1]) / max(abs(y_p[1]), 1e-8) < 0.08
    end
end

@testset "Howard PE reduces iteration count" begin
    sol0 = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=0,
                      n_choice=17, verbose=false)
    @test sol.converged
    @test sol.iterations < sol0.iterations
    @test abs(evaluate_policy(sol0, x_ss)[1] - evaluate_policy(sol, x_ss)[1]) /
          evaluate_policy(sol0, x_ss)[1] < 0.05
end

@testset "solve(; method=:vfi) forwards Bellman kwargs" begin
    sol_solve = solve(spec; method=:vfi, kw..., degree=3, n_grid=8, max_iter=200,
                      howard_steps=10, n_choice=17, verbose=false)
    @test sol_solve isa ProjectionSolution
    @test sol_solve.method == :vfi
    @test sol_solve.converged
end

@testset "VFI show() and simulate/irf" begin
    io = IOBuffer()
    show(io, sol)
    output = String(take!(io))
    @test occursin("Converged", output)
    @test occursin("Value", output) || occursin("VFI", output) || occursin("value", output)

    # One shared rng ⇒ same stream as the old seed!(42)
    rng = Random.Xoshiro(42)
    Y_sim = simulate(sol, 40; rng=rng)
    @test size(Y_sim) == (40, 3)
    # T159: kept — the c > 0 pin below guards simulation sanity.
    @test all(isfinite, Y_sim)
    @test all(Y_sim[:, 1] .> 0)   # consumption

    irfs = irf(sol, 6; n_sim=8, rng=rng)
    @test irfs isa ImpulseResponse
    @test size(irfs.values, 1) == 6
    @test size(irfs.values, 2) == 3
end

@testset "VFI infers transition and bounds from @model @optimize (#658)" begin
    econ_inf = @model DSGEMod216 begin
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
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :budget => c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            end
        end
    end
    ss_inf = compute_steady_state(econ_inf)
    sol_def = solve(econ_inf; ss=ss_inf, method=:vfi, degree=3, n_grid=8, max_iter=200,
                    howard_steps=10, n_choice=17, verbose=false)
    @test sol_def isa ProjectionSolution
    @test sol_def.method == :vfi
    @test sol_def.converged

    # Also test internal _CompiledSpec next_state=:residual inference path
    econ_res = @model DSGEMod216Res begin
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
            :euler => 1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    ss_res = compute_steady_state(econ_res)
    ce_res = MacroEconometricModels._ensure_compiled(econ_res)
    cspec_res = MacroEconometricModels._compiled_spec_from_ir(
        econ_res.ir, ce_res, ss_res.params, ss_res.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    sol_res = vfi_solver(cspec_res; next_state=:residual, degree=3, n_grid=8,
                         max_iter=200, howard_steps=10, n_choice=17, verbose=false)
    @test sol_res.converged
    @test sol_res.method == :vfi
    x_ss_i = ss_res.values[sol_res.state_indices]
    c_res = evaluate_policy(sol_res, x_ss_i)[1]
    c_def = evaluate_policy(sol_def, ss_inf.values[sol_def.state_indices])[1]
    c_pfi = evaluate_policy(pfi_solver(ss_res; degree=3, max_iter=80, verbose=false),
                            ss_res.values[sol_res.state_indices])[1]
    @test abs(c_def - c_pfi) / max(abs(c_pfi), 1e-8) < 0.05
    c_exp = evaluate_policy(sol, x_ss)[1]
    @test abs(c_res - c_exp) / max(abs(c_exp), 1e-8) < 0.15
    x_hi = copy(x_ss_i); x_hi[1] *= 1.1
    x_hi_inf = copy(ss_inf.values[sol_def.state_indices]); x_hi_inf[1] *= 1.1
    @test abs(evaluate_policy(sol_def, x_hi_inf)[1] - evaluate_policy(sol_res, x_hi)[1]) /
          max(abs(evaluate_policy(sol_res, x_hi)[1]), 1e-8) < 0.10
end

@testset "VFI :linear throws when G1 ignores controls (MSR-01)" begin
    econ_lin = @model DSGEMod217 begin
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
            :euler => 1 / c[t] = β * (1 / c[t+1]) * (α * exp(a[t+1]) * k[t]^(α - 1) + 1 - δ)
            c[t] + k[t] = exp(a[t]) * k[t-1]^α + (1 - δ) * k[t-1]
            a[t] = ρ * a[t-1] + σ * ε[t]
        end
    end
    ss_lin = compute_steady_state(econ_lin)
    ce_lin = MacroEconometricModels._ensure_compiled(econ_lin)
    spec_lin = MacroEconometricModels._compiled_spec_from_ir(
        econ_lin.ir, ce_lin, ss_lin.params, ss_lin.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    err = try
        vfi_solver(spec_lin; next_state=:linear, degree=3, n_grid=6, max_iter=2)
        error("should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(":residual", sprint(showerror, err)) ||
          occursin("transition=", sprint(showerror, err))
end

@testset "VFI NaN value cannot converge (MSR-15)" begin
    spec_nan = _vfi_rbc_spec()
    kw_nan = _vfi_rbc_bellman(spec_nan)
    sol_nan = vfi_solver(spec_nan; kw_nan..., utility = c -> NaN, degree=3, n_grid=6,
                         max_iter=3, howard_steps=0, n_choice=5, verbose=false)
    @test sol_nan.converged == false
end

@testset "VFI :residual without defines throws (#658)" begin
    econ_nd = @model DSGEMod218 begin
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
    ss_nd = compute_steady_state(econ_nd)
    ce_nd = MacroEconometricModels._ensure_compiled(econ_nd)
    spec_nd = MacroEconometricModels._compiled_spec_from_ir(
        econ_nd.ir, ce_nd, ss_nd.params, ss_nd.values;
        bellman_utility=log, bellman_beta=:β, bellman_consumption=:c, bellman_controls=[:c])
    err = try
        vfi_solver(spec_nd; next_state=:residual, degree=3, n_grid=6, max_iter=2)
        error("vfi_solver should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("defines", sprint(showerror, err))
end

FAST || @testset "VFI threaded matches sequential" begin
    # Same budget as the hoisted solve. 150/8 misses ||ΔV||_∞ < 1e-8 on
    # Ubuntu OpenBLAS (macOS/Windows still converge).
    sol_seq = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=10,
                         n_choice=17, threaded=false, verbose=false)
    sol_par = vfi_solver(spec; kw..., degree=3, n_grid=8, max_iter=250, howard_steps=10,
                         n_choice=17, threaded=true, verbose=false)
    @test sol_seq.converged
    @test sol_par.converged
    @test abs(evaluate_policy(sol_seq, x_ss)[1] - evaluate_policy(sol_par, x_ss)[1]) < 1e-6
    @test abs(evaluate_value(sol_seq, x_ss) - evaluate_value(sol_par, x_ss)) < 1e-6
end

@testset "VFI Smolyak node counts match PFI construction (#817)" begin
    M = MacroEconometricModels
    for (d, mu, expect) in ((2, 2, 13), (3, 3, 69), (4, 2, 41), (4, 3, 137))
        n, mi = M._smolyak_grid(d, mu)
        @test size(n, 1) == expect
        @test size(mi, 1) == expect
    end
    bounds = [0.5 2.0; -0.1 0.1]
    cache = M._vfi_build_smolyak_grid(bounds, 2, 2)
    nu, mmi = M._smolyak_grid_from_levels(
        M._smolyak_admissible_levels(M._smolyak_level_vector(2, 2)))
    @test size(cache.nodes, 1) == 13
    @test sortslices(Matrix(cache.nodes); dims=1) ≈
          sortslices(Matrix(M._scale_from_unit(nu, bounds)); dims=1) atol=1e-12
    @test cache.multi_indices == mmi
    @test size(cache.levels, 2) == 2
end

@testset "VSmolyakInterpolant exactness and boundary penalty (#817)" begin
    M = MacroEconometricModels
    bounds = [0.5 2.0; -0.1 0.1]
    cache = M._vfi_build_smolyak_grid(bounds, 2, 2)
    itp_c = M.build_V_interpolant(cache, fill(2.5, 13))
    @test itp_c([1.0, 0.0]) ≈ 2.5 atol=1e-10
    Vlin = [3.0 * cache.nodes[j, 1] - 2.0 * cache.nodes[j, 2] + 1.0 for j in 1:13]
    itp_l = M.build_V_interpolant(cache, Vlin)
    for s in ([1.0, 0.0], [0.7, 0.05], [1.8, -0.08])
        @test itp_l(s) ≈ 3.0 * s[1] - 2.0 * s[2] + 1.0 atol=1e-10
    end
    # Out-of-box at 2x the box corner: clamp + penalty, no NaN, no throw.
    @test isfinite(itp_l([4.0, 0.2]))
    # T159: the penalty strictly worsens out-of-box value vs the clamped corner (observed -84.9 vs 6.8).
    @test itp_l([4.0, 0.2]) < itp_l([2.0, 0.1])
    @test_throws ArgumentError M.build_V_interpolant(cache, ones(12))
end

@testset "m==1 optimizer=:auto is bit-identical to :grid1d (#818)" begin
    base_kw = (; kw..., degree=3, n_grid=6, max_iter=60, howard_steps=5,
               n_choice=17, tol=1e-6, verbose=false)
    sol_auto = vfi_solver(spec; base_kw...)
    sol_g1d = vfi_solver(spec; base_kw..., optimizer=:grid1d)
    @test sol_auto.value_fn == sol_g1d.value_fn
    @test sol_auto.coefficients == sol_g1d.coefficients
    sol_nm = vfi_solver(spec; base_kw..., optimizer=:fminbox_nm)
    @test abs(evaluate_value(sol_nm, x_ss) - evaluate_value(sol_auto, x_ss)) < 0.05
    sol_lb = vfi_solver(spec; base_kw..., optimizer=:fminbox_lbfgs)
    @test abs(evaluate_value(sol_lb, x_ss) - evaluate_value(sol_auto, x_ss)) < 0.05
end

@testset "VFI optimizer error contract (#818)" begin
    spec_labor = _vfi_labor_spec()
    kw_labor = _vfi_labor_bellman(spec_labor)
    # :grid1d is legal on one control (smoke check); m>1 + :grid1d throws.
    sol_g1 = vfi_solver(spec; kw..., optimizer=:grid1d, degree=3, n_grid=6,
                        max_iter=2, howard_steps=0, n_choice=9, verbose=false)
    @test sol_g1 isa ProjectionSolution
    @test_throws ArgumentError vfi_solver(
        spec_labor; kw_labor..., degree=3, n_grid=6, max_iter=2, optimizer=:grid1d)
    @test_throws ArgumentError vfi_solver(
        spec; kw..., optimizer=:bogus, degree=3, n_grid=6, max_iter=2)
    @test_throws ArgumentError vfi_solver(
        spec; kw..., optimizer=:fminbox_nm, optimizer_opts=(; bogus=1),
        degree=3, n_grid=6, max_iter=2)
    @test_throws ArgumentError vfi_solver(
        spec; kw..., grid=:bogus, degree=3, n_grid=6, max_iter=2)
end

@testset "Two-control VFI converges under :fminbox_nm (#818)" begin
    spec_labor = _vfi_labor_spec()
    kw_labor = _vfi_labor_bellman(spec_labor)
    sol_2 = vfi_solver(spec_labor; kw_labor..., degree=3, n_grid=6,
                       max_iter=200, howard_steps=5, tol=1e-5, n_choice=9,
                       verbose=false)
    @test sol_2.converged
    x_2ss = spec_labor.values[sol_2.state_indices]
    y_2ss = evaluate_policy(sol_2, x_2ss)
    # T159: kept — the 5% SS pins below guard two-control policy accuracy.
    @test all(isfinite, y_2ss)
    @test abs(y_2ss[1] - spec_labor.values[1]) / spec_labor.values[1] < 0.05
    @test abs(y_2ss[2] - spec_labor.values[2]) < 0.05
    # Euler errors vs the nested 1-control restriction (labor pinned at SS).
    l_ss = spec_labor.values[2]
    k_ss = spec_labor.values[3]
    spec_n = _vfi_nested_spec(l_ss, [spec_labor.values[1], k_ss, 0.0])
    kw_n = _vfi_nested_bellman(spec_n, l_ss)
    sol_1 = vfi_solver(spec_n; kw_n..., degree=3, n_grid=6,
                       max_iter=200, howard_steps=5, tol=1e-5, n_choice=9,
                       verbose=false)
    @test sol_1.converged
    # Consumption-Euler errors, reusing each model's own transition closure.
    M = MacroEconometricModels
    qn, qw = M._gauss_hermite_scaled(5, Matrix{Float64}(I, 1, 1))
    function c_euler_2c(sol_x, bl, θ, x)
        y = evaluate_policy(sol_x, x)
        c, l = y[1], y[2]
        acc = 0.0
        for q in eachindex(qw)
            iszero(qw[q]) && continue
            ε = [qn[q, 1]]
            xp = bl.transition(x, [c, l], ε, θ)
            yp = evaluate_policy(sol_x, xp)
            R = θ[:α] * exp(xp[2]) * xp[1]^(θ[:α] - 1) * yp[2]^(1 - θ[:α]) +
                1 - θ[:δ]
            acc += qw[q] * (1 / yp[1]) * R
        end
        return abs(1 - θ[:β] * acc * c)
    end
    function c_euler_1c(sol_x, bl, θ, lbar, x)
        y = evaluate_policy(sol_x, x)
        c = y[1]
        acc = 0.0
        for q in eachindex(qw)
            iszero(qw[q]) && continue
            ε = [qn[q, 1]]
            xp = bl.transition(x, [c], ε, θ)
            yp = evaluate_policy(sol_x, xp)
            R = θ[:α] * exp(xp[2]) * xp[1]^(θ[:α] - 1) * lbar^(1 - θ[:α]) +
                1 - θ[:δ]
            acc += qw[q] * (1 / yp[1]) * R
        end
        return abs(1 - θ[:β] * acc * c)
    end
    p2 = M._economy_to_compiled_spec(spec_labor.economy, spec_labor).param_values
    xs2 = [[k_ss, 0.0], [0.95 * k_ss, 0.0], [1.05 * k_ss, 0.0]]
    e2 = maximum(c_euler_2c(sol_2, kw_labor, p2, x) for x in xs2)
    p1 = M._economy_to_compiled_spec(spec_n.economy, spec_n).param_values
    k1ss = spec_n.values[2]
    xs1 = [[k1ss, 0.0], [0.95 * k1ss, 0.0], [1.05 * k1ss, 0.0]]
    e1 = maximum(c_euler_1c(sol_1, kw_n, p1, l_ss, x) for x in xs1)
    @test e2 < 0.05
    @test e2 <= 2 * e1 + 1e-3
end

@testset "Smolyak vs tensor agreement improves with μ (#819)" begin
    sol_m2 = vfi_solver(spec; kw..., degree=3, n_grid=8, grid=:smolyak, smolyak_mu=2,
                        max_iter=200, howard_steps=10, n_choice=17, tol=1e-6,
                        verbose=false)
    sol_m3 = vfi_solver(spec; kw..., degree=3, n_grid=8, grid=:smolyak, smolyak_mu=3,
                        max_iter=200, howard_steps=10, n_choice=17, tol=1e-6,
                        verbose=false)
    @test sol_m2.converged && sol_m3.converged
    # sol (hoisted tensor baseline) vs sparse grids at SS. μ=2 is coarse on the
    # wide RBC box (collocation error amplified 1/(1-β)); μ=3 halves nodes gap.
    e2 = abs(evaluate_value(sol_m2, x_ss) - evaluate_value(sol, x_ss))
    e3 = abs(evaluate_value(sol_m3, x_ss) - evaluate_value(sol, x_ss))
    @test e3 < 2.0
    @test e3 < e2
end

@testset "VFI grid=:auto routing (#819)" begin
    sol_t = vfi_solver(spec; kw..., degree=3, n_grid=8, grid=:auto,
                       max_iter=2, howard_steps=0, n_choice=9, tol=1e-12,
                       verbose=false)
    @test sol_t.grid_type == :tensor
    @test size(sol_t.value_fn, 1) == 8^2
    @test isempty(sol_t.smolyak_levels)
    spec_4 = _vfi_4state_spec()
    kw_4 = _vfi_4state_bellman(spec_4)
    sol_s = vfi_solver(spec_4; kw_4..., n_grid=6, grid=:auto,
                       max_iter=2, howard_steps=0, n_choice=9, tol=1e-12,
                       verbose=false)
    @test sol_s.grid_type == :smolyak
    @test size(sol_s.value_fn, 1) == 41       # N(4,2) vs 6^4 = 1296 tensor
    @test size(sol_s.smolyak_levels) == (15, 4)
end

@testset "Four-state Smolyak VFI converges (#819)" begin
    spec_4 = _vfi_4state_spec()
    kw_4 = _vfi_4state_bellman(spec_4)
    sol_4 = vfi_solver(spec_4; kw_4..., n_grid=6,
                       max_iter=200, howard_steps=5, tol=1e-6, n_choice=9,
                       verbose=false)
    @test sol_4.converged
    @test sol_4.grid_type == :smolyak
    x_4ss = spec_4.values[sol_4.state_indices]
    # T159: kept — the Euler < 0.05 pin below guards 4-state accuracy.
    @test isfinite(evaluate_value(sol_4, x_4ss))
    y_4ss = evaluate_policy(sol_4, x_4ss)
    @test all(isfinite, y_4ss)  # T159: kept (see Euler note above)
    # Consumption-Euler errors via the solver's monomial quadrature.
    @test _vfi_4state_maxeuler(sol_4, spec_4, x_4ss) < 0.05
end

@testset "Anisotropic Smolyak VFI (#821)" begin
    M = MacroEconometricModels
    # Vector smolyak_mu matches PFI's construction exactly.
    sb = [30.0 46.0; -0.1 0.1; -0.1 0.1; -0.05 0.05]
    cache = M._vfi_build_smolyak_grid(Matrix{Float64}(sb), 4, [3, 2, 2, 1])
    nu, mmi = M._smolyak_grid_from_levels(
        M._smolyak_admissible_levels(M._smolyak_level_vector(4, [3, 2, 2, 1])))
    @test size(cache.nodes, 1) == 31
    @test sortslices(Matrix(cache.nodes); dims=1) ≈
          sortslices(Matrix(M._scale_from_unit(nu, sb)); dims=1) atol=1e-12
    @test cache.multi_indices == mmi
    # Heterogeneous persistence ([k, a1, a2, a3] with ρ = 0.95/0.9/0.5):
    # extra resolution on capital, less on the fast shock — fewer nodes at
    # equal-or-better Euler error than isotropic μ=2 (41 nodes).
    spec_4 = _vfi_4state_spec()
    kw_4 = _vfi_4state_bellman(spec_4)
    sol_iso = vfi_solver(spec_4; kw_4..., n_grid=6, grid=:smolyak, smolyak_mu=2,
                         max_iter=200, howard_steps=5, tol=1e-6, n_choice=9,
                         verbose=false)
    sol_ani = vfi_solver(spec_4; kw_4..., n_grid=6, grid=:smolyak,
                         smolyak_mu=[3, 2, 2, 1], max_iter=300, howard_steps=5,
                         tol=1e-6, n_choice=9, verbose=false)
    @test sol_iso.converged
    @test sol_ani.converged
    @test size(sol_ani.collocation_nodes, 1) < size(sol_iso.collocation_nodes, 1)
    x_4ss = spec_4.values[sol_ani.state_indices]
    e_iso = _vfi_4state_maxeuler(sol_iso, spec_4, x_4ss)
    e_ani = _vfi_4state_maxeuler(sol_ani, spec_4, x_4ss)
    @test e_ani < e_iso
    @test e_ani < 0.005
    # T159: kept — the e_ani < e_iso / < 0.005 pins above guard anisotropic accuracy.
    @test isfinite(evaluate_value(sol_ani, x_4ss))
    @test all(isfinite, evaluate_policy(sol_ani, x_4ss))
end

@testset "Two-control Smolyak VFI converges (#819)" begin
    spec_labor = _vfi_labor_spec()
    kw_labor = _vfi_labor_bellman(spec_labor)
    sol_2s = vfi_solver(spec_labor; kw_labor..., grid=:smolyak, smolyak_mu=2,
                        degree=3, n_grid=6, max_iter=200, howard_steps=5,
                        tol=1e-5, n_choice=9, verbose=false)
    @test sol_2s.converged
    @test sol_2s.grid_type == :smolyak
    x_2ss = spec_labor.values[sol_2s.state_indices]
    # T159: kept — tensor reference is out of scope here; the 30% SS pin below guards policy sanity.
    @test isfinite(evaluate_value(sol_2s, x_2ss))
    y_2ss = evaluate_policy(sol_2s, x_2ss)
    @test all(isfinite, y_2ss)  # T159: kept (see 30% note above)
    @test abs(y_2ss[1] - spec_labor.values[1]) / spec_labor.values[1] < 0.30
end

@testset "Smolyak VFI threaded determinism" begin
    det_kw = (; kw..., degree=3, n_grid=6, grid=:smolyak, smolyak_mu=2,
              max_iter=30, howard_steps=2, n_choice=9, tol=1e-12,
              threaded=true, verbose=false)
    sol_a = vfi_solver(spec; det_kw...)
    sol_b = vfi_solver(spec; det_kw...)
    @test sol_a.value_fn == sol_b.value_fn
end

end # Value Function Iteration

# ─────────────────────────────────────────────────────────────────────────────
# Section: DSGE Constraint Types
# ─────────────────────────────────────────────────────────────────────────────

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

    pf = solve(spec; method=:perfect_foresight, T_periods=10)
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
    pf = solve(spec; method=:perfect_foresight, T_periods=30, shock_path=shocks,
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
    pf = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks,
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
    pf = solve(spec; method=:perfect_foresight, T_periods=5, shock_path=shocks,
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
    pf_unc = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks)
    pf_nl = solve(spec; method=:perfect_foresight, T_periods=20, shock_path=shocks,
                  constraints=[nlc_nb])
    @test pf_nl isa PerfectForesightPath
    @test pf_nl.converged
    @test maximum(abs.(pf_nl.path .- pf_unc.path)) < 1e-4

    # Infeasible binding box + hard equality PF via explicit solver=:madnlp
    shocks_inf = zeros(10, 1)
    shocks_inf[1, 1] = -3.0
    pf_inf = solve(spec; method=:perfect_foresight, T_periods=10, shock_path=shocks_inf,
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
    pf_rbc_unc = solve(spec_rbc; method=:perfect_foresight, T_periods=15, shock_path=shocks_rbc)
    pf_rbc_nl = solve(spec_rbc; method=:perfect_foresight, T_periods=15, shock_path=shocks_rbc,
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
    # Ipopt is an optional weakdep (#930): throws ArgumentError unless `import Ipopt` loaded
    if !MacroEconometricModels._ipopt_available()
        @test_throws ArgumentError compute_steady_state(spec;
            constraints=constraints, solver=:ipopt)
    end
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

# ─────────────────────────────────────────────────────────────────────────────
# Section: linear: true (pre-linearized models)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Linear model support" begin

@testset "Simple 3-equation NK (linear)" begin
    spec = @model DSGEMod233 linear=true begin
        @parameters rho = 0.9 sigma_y = 0.5 kappa = 0.3 phi_pi = 1.5
        @variables y, pi_v, i_rate
        @shocks eps_y
        @equations begin
            y[t] = y[t+1] - sigma_y * (i_rate[t] - pi_v[t+1])
            pi_v[t] = 0.99 * pi_v[t+1] + kappa * y[t]
            i_rate[t] = phi_pi * pi_v[t] + eps_y[t]
        end
    end

    @test MacroEconometricModels._is_linear_economy(spec) == true
    cspec = MacroEconometricModels._economy_to_compiled_spec(spec; include_steady_state=false)
    @test cspec.linear == true
    @test isempty(cspec.steady_state)

    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    @test all(sol.spec.steady_state .== 0.0)
    @test all(sol.C_sol .== 0.0)  # no constants in pure linear model
end

@testset "Linear NK with persistence" begin
    spec = @model DSGEMod234 linear=true begin
        @parameters begin
            rho = 0.9
            sigma_y = 0.5
            kappa = 0.3
            phi_pi = 1.5
            rho_r = 0.7
        end
        @variables y, pi_v, i_rate, a
        @shocks eps_y
        @equations begin
            y[t] = y[t+1] - sigma_y * (i_rate[t] - pi_v[t+1])
            pi_v[t] = 0.99 * pi_v[t+1] + kappa * y[t]
            i_rate[t] = rho_r * i_rate[t-1] + (1.0 - rho_r) * phi_pi * pi_v[t] + a[t]
            a[t] = rho * a[t-1] + eps_y[t]
        end
    end

    @test MacroEconometricModels._is_linear_economy(spec) == true
    sol = solve(spec; method=:gensys)
    @test is_determined(sol)
    @test is_stable(sol)
    @test all(sol.spec.steady_state .== 0.0)

    # IRF should be non-trivial
    ir = irf(sol, 20)
    @test size(ir.values) == (20, 4, 1)
    @test ir.values[1, 4, 1] ≈ 1.0  # AR(1) shock: unit impact
    @test abs(ir.values[1, 1, 1]) > 0.1  # output responds
end

@testset "Linear model with observation constants" begin
    # Test model with measurement equations that add constants
    # (like SW07's dy = y - y(-1) + ctrend)
    ctrend = 0.5
    spec_obs = @model DSGEMod234Obs linear=true begin
        @parameters rho = 0.9 ctrend_p = 0.5
        @variables y, dy, a
        @shocks eps
        @equations begin
            y[t] = rho * y[t-1] + eps[t]
            dy[t] = y[t] - y[t-1] + ctrend_p
            a[t] = rho * a[t-1] + eps[t]
        end
    end

    sol_obs = solve(spec_obs; method=:gensys)
    @test is_determined(sol_obs)
    @test all(sol_obs.spec.steady_state .== 0.0)

    # C_sol should be nonzero for measurement equations
    @test norm(sol_obs.C_sol) > 0

    # Effective SS: y_ss = (I-G1)^{-1} * C_sol
    eff_ss = (I - sol_obs.G1) \ sol_obs.C_sol
    @test eff_ss[1] ≈ 0.0 atol=1e-8  # model var y: SS = 0
    @test eff_ss[2] ≈ ctrend atol=1e-8  # obs var dy: SS = ctrend
    @test eff_ss[3] ≈ 0.0 atol=1e-8  # model var a: SS = 0
end

@testset "Linear model C_sol includes the lead block (S-06 / #114)" begin
    # Pre-linearized forward-looking model with a constant:
    #   y_t = a·E[y_{t+1}] + b·y_{t-1} + c + eps  ⇒  SS: (1-a-b)·y = c.
    # Dropping f_lead gives the wrong SS c/(1-b); the correct SS is c/(1-a-b).
    a, b, c = 0.5, 0.3, 1.0
    spec_fwd = @model DSGEMod234Fwd linear=true begin
        @parameters a = 0.5 b = 0.3 c = 1.0
        @variables y
        @shocks eps
        @equations begin
            y[t] = a * y[t+1] + b * y[t-1] + c + eps[t]
        end
    end
    y_ss_correct = c / (1 - a - b)   # 5.0     = (f₀+f₁+f_lead)⁻¹C
    y_ss_wrong   = c / (1 - b)       # ≈1.4286 = (f₀+f₁)⁻¹C  (pre-fix, drops f_lead)
    @test !isapprox(y_ss_correct, y_ss_wrong; atol=1e-6)

    for method in (:gensys, :klein, :blanchard_kahn)
        sol = solve(spec_fwd; method=method)
        @test is_determined(sol)
        eff_ss = ((I - sol.G1) \ sol.C_sol)[1]
        @test eff_ss ≈ y_ss_correct atol=1e-8
        @test !isapprox(eff_ss, y_ss_wrong; atol=1e-6)
    end
end

@testset "Nonlinear model: linear field is false" begin
    spec = @model DSGEMod235 begin
        @parameters begin
            alpha = 0.36
            beta = 0.99
            delta = 0.025
            rho = 0.95
            sigma = 0.01
        end
        @variables Y, C, K, A
        @shocks eps
        @equations begin
            1/C[t] = beta * (1/C[t+1]) * (alpha * A[t+1] * K[t]^(alpha-1) + 1 - delta)
            Y[t] = A[t] * K[t-1]^alpha
            Y[t] = C[t] + K[t] - (1-delta)*K[t-1]
            log(A[t]) = rho * log(A[t-1]) + sigma * eps[t]
        end
        @steady_state begin
            local A_ss = 1.0
            local rk = 1.0/beta - 1.0 + delta
            local K_ss = (alpha * A_ss / rk)^(1/(1-alpha))
            local Y_ss = A_ss * K_ss^alpha
            local C_ss = Y_ss - delta * K_ss
            Y = Y_ss
            C = C_ss
            K = K_ss
            A = A_ss
        end
    end
    @test MacroEconometricModels._is_linear_economy(spec) == false
end

end # Linear model support

@testset "DIAG-05 logging, non-convergence & extrapolation warnings" begin
    M = MacroEconometricModels
    spec_ar = compute_steady_state(@model DSGEMod236 begin
        @parameters ρ = 0.9 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end)

    # 1. Non-convergence @warn decoupled from verbose in PFI and Projection
    logs_pfi_nc, _ = Test.collect_test_logs() do
        pfi_solver(spec_ar; degree=3, max_iter=1, tol=1e-20, verbose=false)
    end
    @test any(l -> l.level == Logging.Warn && occursin("did not converge", string(l.message)), logs_pfi_nc)

    logs_proj_nc, _ = Test.collect_test_logs() do
        collocation_solver(spec_ar; degree=3, max_iter=0, tol=1e-20, verbose=false)
    end
    @test any(l -> l.level == Logging.Warn && occursin("did not converge", string(l.message)), logs_proj_nc)

    # 2. Per-iteration traces use @debug (even when verbose=true under Info min_level)
    logs_pfi_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        pfi_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=true)
    end
    @test !isempty(logs_pfi_v)
    @test all(l -> l.level == Logging.Debug, logs_pfi_v)

    logs_pfi_q, _ = Test.collect_test_logs(min_level=Logging.Info) do
        pfi_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=false)
    end
    @test isempty(logs_pfi_q)

    logs_proj_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        collocation_solver(spec_ar; degree=3, max_iter=5, tol=1e-4, verbose=true)
    end
    @test !isempty(logs_proj_v)
    @test all(l -> l.level == Logging.Debug, logs_proj_v)

    # VFI verbose=true emits @debug (no @info) and non-convergence warns via _warn_nonconvergence
    spec_vfi = _vfi_rbc_spec()
    kw_vfi = _vfi_rbc_bellman(spec_vfi)
    logs_vfi_v, _ = Test.collect_test_logs(min_level=Logging.Info) do
        vfi_solver(spec_vfi; kw_vfi..., degree=3, n_grid=5, max_iter=2, howard_steps=0,
                   n_choice=9, tol=1e-20, verbose=true)
    end
    @test any(l -> l.level == Logging.Debug && occursin("VFI iteration", string(l.message)), logs_vfi_v)
    @test any(l -> l.level == Logging.Warn && occursin("vfi_solver did not converge", string(l.message)), logs_vfi_v)
    @test !any(l -> l.level == Logging.Info, logs_vfi_v)

    # 3. Extrapolation warning: no maxlog=1 on single calls, once per matrix/simulate/irf call
    sol_proj = collocation_solver(spec_ar; degree=3, max_iter=10, tol=1e-6, verbose=false)
    big_x = [sol_proj.state_bounds[1, 2] * 2.0]
    X_big = repeat(reshape(big_x, 1, 1), 4, 1)

    logs_2x, _ = Test.collect_test_logs() do
        evaluate_policy(sol_proj, big_x)
        evaluate_policy(sol_proj, big_x)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_2x) == 2

    logs_mat, _ = Test.collect_test_logs() do
        evaluate_policy(sol_proj, X_big)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_mat) == 1

    # Shifted state_bounds so initial steady state is out of domain: simulate and irf warn at most once per call
    shifted_bounds = sol_proj.state_bounds .+ 100.0
    sol_shifted = M.ProjectionSolution{Float64}(
        sol_proj.coefficients, shifted_bounds, sol_proj.grid_type, sol_proj.degree,
        sol_proj.collocation_nodes, sol_proj.residual_norm, sol_proj.n_basis,
        sol_proj.multi_indices, sol_proj.quadrature, sol_proj.spec, sol_proj.linear,
        sol_proj.impact, sol_proj.steady_state, sol_proj.state_indices,
        sol_proj.control_indices, sol_proj.converged, sol_proj.iterations, sol_proj.method
    )
    rng = Random.Xoshiro(98201)
    logs_sim, _ = Test.collect_test_logs() do
        simulate(sol_shifted, 10; rng=rng)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_sim) == 1

    logs_irf, _ = Test.collect_test_logs() do
        irf(sol_shifted, 5; n_sim=10, rng=rng)
    end
    @test count(l -> l.level == Logging.Warn && occursin("extrapolating", string(l.message)), logs_irf) == 1
end

end # top-level @testset
