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
import Distributions   # qualified: `quantile` would clash with Statistics

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "DSGE Higher-Order Perturbation GMM & Moments" begin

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


@testset "pruning.jl: analytical_moments covariance format" begin
    spec = @model testdsgecoverage16 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Order 1: Lyapunov approach
    sol1 = perturbation_solver(spec; order=1)
    m1 = analytical_moments(sol1; lags=2)
    @test length(m1) > 0
    @test all(isfinite, m1)
    # T159: AR(1) closed form var·[1, ρ, ρ²] (observed [5.263, 4.737, 4.263]).
    @test m1[1] ≈ 1 / (1 - 0.9^2) rtol = 1e-10
    @test m1[2] ≈ 0.9 * m1[1] rtol = 1e-10
    @test m1[3] ≈ 0.9 * m1[2] rtol = 1e-10

    # Order 2: simulation-based moments
    sol2 = perturbation_solver(spec; order=2)
    m2 = analytical_moments(sol2; lags=1)
    @test length(m2) > 0
    @test all(isfinite, m2)
    # T159: order-2 = order-1 on a linear model (observed [5.263, 4.737]).
    @test m2[1] ≈ 1 / (1 - 0.9^2) rtol = 1e-10
    @test m2[2] ≈ 0.9 * m2[1] rtol = 1e-10
end

@testset "pruning.jl: analytical_moments GMM format" begin
    spec = @model testdsgecoverage17 begin
        @parameters rho = 0.9
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + e[t]
        end
    end
    spec = compute_steady_state(spec)

    # Order 1: GMM format (means are zero)
    sol1 = perturbation_solver(spec; order=1)
    m1 = analytical_moments(sol1; format=:gmm, lags=3)
    @test length(m1) > 0
    @test all(isfinite, m1)
    # T159: [mean 0, var·(1, ρ, ρ², ρ³)] (observed [0, 5.263, 4.737, 4.263, 3.837]).
    @test m1[1] == 0.0
    @test m1[2] ≈ 1 / (1 - 0.9^2) rtol = 1e-10
    @test m1[3] ≈ 0.9 * m1[2] rtol = 1e-10
    @test m1[4] ≈ 0.9 * m1[3] rtol = 1e-10
    @test m1[5] ≈ 0.9 * m1[4] rtol = 1e-10

    # Order 2: GMM format with closed-form augmented Lyapunov
    sol2 = perturbation_solver(spec; order=2)
    m2 = analytical_moments(sol2; format=:gmm, lags=3)
    @test length(m2) > 0
    @test all(isfinite, m2)
    # T159: order-2 = order-1 on a linear model (same closed form).
    @test m2[1] == 0.0
    @test m2[2] ≈ 1 / (1 - 0.9^2) rtol = 1e-10
    @test m2[3] ≈ 0.9 * m2[2] rtol = 1e-10
    @test m2[4] ≈ 0.9 * m2[3] rtol = 1e-10
    @test m2[5] ≈ 0.9 * m2[4] rtol = 1e-10
end
end
