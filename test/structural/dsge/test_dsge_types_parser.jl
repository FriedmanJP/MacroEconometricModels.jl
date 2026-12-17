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

const AR1_SPEC = @model DSGEMod1 begin
    @parameters ρ = 0.9 σ = 1.0
    @variables y
    @shocks ε
    @equations begin
        y[t] = ρ * y[t-1] + σ * ε[t]
    end
end

@testset "DSGE Types & Parser" begin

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
    @test !(:residual_fns in fieldnames(MacroEconometricModels._CompiledSpec))
    @test MacroEconometricModels._eval_spec_residual(spec, 1, [0.0], [0.0], [0.0], [0.0], spec.param_values) ≈ 0.0 atol=1e-12
    @test MacroEconometricModels._eval_spec_residual(spec, 1, [1.0], [0.0], [0.0], [0.0], spec.param_values) ≈ 1.0 atol=1e-12
    @test MacroEconometricModels._eval_spec_residual(spec, 1, [0.9], [1.0], [0.0], [0.0], spec.param_values) ≈ 0.0 atol=1e-12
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

end
