# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random

@testset "v2 AbstractAgentBlock hierarchy (#631 / #999)" begin
    @test DiscreteHAAgentBlock <: AbstractAgentBlock
    @test ContinuousTimeAgentBlock <: AbstractAgentBlock
    @test LifeCycleAgentBlock <: AbstractAgentBlock
    @test DCEGMAgentBlock <: AbstractAgentBlock
    @test LumpyFirmAgentBlock <: AbstractAgentBlock
    @test IntermediaryAgentBlock <: AbstractAgentBlock

    econ = Presets.dcegm_retirement(; n_a=20, n_periods=4)
    @test econ isa Economy
    blk = only(b for b in econ.blocks if b isa DCEGMAgentBlock)
    @test blk.problem isa DCEGMProblem
end

@testset "G-05: domain solvers & Presets parity (#642)" begin
    @testset "DCEGM" begin
        prob = dcegm_retirement_model(; n_a=20, n_periods=4)
        econ = Presets.dcegm_retirement(; n_a=20, n_periods=4)
        blk = only(b for b in econ.blocks if b isa DCEGMAgentBlock)
        sol = dcegm_solve(blk.problem)
        ref = dcegm_solve(prob)
        @test sol isa DCEGMSolution
        @test sol.n_periods == ref.n_periods
        @test sol.converged && ref.converged
        c1, v1 = dcegm_policy(sol, 1, 1, 1, 20.0)
        c2, v2 = dcegm_policy(ref, 1, 1, 1, 20.0)
        @test c1 ≈ c2 atol=0 rtol=0
        @test v1 ≈ v2 atol=0 rtol=0
    end

    @testset "LifeCycleOLG" begin
        inc = lifecycle_income(0.95, 0.2, 3)
        m = LifeCycleOLG(; J=40, J_retire=31, survival=0.995,
                         income=inc, a_max=50.0, n_a=80,
                         beta=0.97, sigma=2.0, replacement=0.4)
        econ = Presets.lifecycle_olg(; J=40, J_retire=31, survival=0.995,
                                     income=inc, a_max=50.0, n_a=80,
                                     beta=0.97, sigma=2.0, replacement=0.4)
        ref = lifecycle_steady_state(m; r_bounds=(-0.01, 0.10), tol=1e-5, max_iter=40)
        ss_e = steady_state(econ; tol=1e-4, max_iter=40)
        @test ss_e isa MultiBlockSteadyState
        @test ss_e.prices[:r] ≈ ref.r atol=5e-3
    end

    @testset "CTAiyagari" begin
        m = CTAiyagari(; I=50)
        econ = Presets.continuous_aiyagari(; I=50)
        ref = ct_steady_state(m; tol=1e-5)
        ss_e = steady_state(econ; tol=1e-4)
        @test ss_e isa MultiBlockSteadyState
        @test ss_e.prices[:r] ≈ ref.r atol=2e-3
    end
end

@testset "G-13a / G-14: Blanchard Economy solve, irf, fevd, simulate (#647a / #648)" begin
    m = BlanchardOLG(; gamma=0.98, beta=0.96)
    econ = Presets.blanchard_olg(; gamma=0.98, beta=0.96, rho_z=0.9, sigma_z=0.01)
    sol = solve(econ)
    @test sol isa DSGESolution
    @test is_determined(sol)
    @test sol.eu == [1, 1]
    ss = blanchard_steady_state(m)
    @test sol.spec.steady_state[1] ≈ ss.k atol=1e-8
    @test sol.spec.steady_state[2] ≈ ss.C atol=1e-8
    @test sol.spec.steady_state[3] ≈ ss.r atol=1e-8
    fam = blanchard_solve(m, ss)
    @test any(λ -> isapprox(abs(λ), fam.stable_eig; atol=1e-6), sol.eigenvalues)

    resp = irf(econ, 12)
    @test resp isa ImpulseResponse
    @test all(isfinite, resp.values)
    @test maximum(abs, resp.values) > 0
    @test resp.variables == ["k", "C", "r", "w", "z"]
    @test resp.values[1, 5, 1] ≈ 0.01 atol=1e-8
    @test resp.values[2, 5, 1] ≈ 0.009 atol=1e-8

    fv = fevd(econ, 12)
    @test fv isa FEVD
    @test all(isfinite, fv.proportions)
    @test all(0 .<= fv.proportions .<= 1)

    rng = Xoshiro(1)
    path = simulate(sol, 20; rng=rng)
    @test size(path) == (20, 5)
    @test all(isfinite, path)
    @test maximum(abs, path) < 100

    pe = dcegm_solve(dcegm_retirement_model(; n_a=20, n_periods=4))
    @test_throws ArgumentError irf(pe, 8)
end

@testset "agent-kind aggregation interface (MSR-20)" begin
    hh = only(values(MacroEconometricModels._huggett_example(; n_a=20).agents))
    @test MacroEconometricModels.aggregation(hh) isa Vector{<:Pair}
    fs = khan_thomas_example()
    @test MacroEconometricModels.aggregation(fs) isa Vector{<:Pair}
    @test !hasmethod(MacroEconometricModels.ssj_inputs, Tuple{typeof(fs)})
end

@testset "family façade kwarg contract & @model validation (MSR-21)" begin
    econ = @model KwargContractAR1 linear=true begin
        @parameters ρ = 0.8 σ = 0.01
        @variables y
        @shocks ε ~ Normal(0, σ)
        @equations begin
            y[t] = ρ * y[t - 1] + ε[t]
        end
    end
    ss = steady_state(econ)
    @test ss isa EconomySteadyState
    ir = irf(econ, 4; method=:klein)
    @test ir isa ImpulseResponse
    @test_throws Exception fevd(econ, 4; bogus=1)

    ha = MacroEconometricModels._huggett_example(; n_a=20)
    err = try
        compute_steady_state(ha; initial_guess=[0.0])
        error("should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("initial_guess", sprint(showerror, err))
end
