# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Projection Particle Filter and Delayed Acceptance" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 7: Projection Particle Filter
# ─────────────────────────────────────────────────────────────────────────────

@testset "ProjectionStateSpace construction" begin
    _suppress_warnings() do
    spec = @model BayesMod65 begin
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
    sol = solve(spec; method=:projection, degree=3, scale=5.0)
    @test sol isa MacroEconometricModels.ProjectionSolution

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.01 * I, 1, 1)

    pss = MacroEconometricModels._build_projection_state_space(sol, Z, d, H)
    @test pss isa MacroEconometricModels.ProjectionStateSpace{Float64}
    @test size(pss.coefficients, 1) == 1  # n_vars
    @test size(pss.coefficients, 2) == size(pss.multi_indices, 1)  # n_basis
    @test pss.max_degree == maximum(pss.multi_indices)
    @test length(pss.state_indices) == 1
    @test length(pss.steady_state) == 1
    @test size(pss.impact) == (1, 1)
    @test length(pss.scale) == 1
    @test length(pss.shift) == 1
    @test size(pss.Z) == (1, 1)
    @test size(pss.H_inv) == (1, 1)
    @test pss.log_det_H isa Float64
    end
end

@testset "Projection PF: transition kernel matches evaluate_policy" begin
    _suppress_warnings() do
    spec = @model BayesMod66 begin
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
    sol = solve(spec; method=:projection, degree=3, scale=5.0)

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.01 * I, 1, 1)
    pss = MacroEconometricModels._build_projection_state_space(sol, Z, d, H)

    nx = length(pss.state_indices)
    n_vars = size(pss.coefficients, 1)
    n_basis = size(pss.coefficients, 2)
    N = 50
    n_shocks = size(pss.impact, 2)
    n_endog = length(pss.steady_state)

    # Allocate workspace with projection buffers
    ws = MacroEconometricModels._allocate_pf_workspace(
        Float64, n_endog, 1, n_shocks, N;
        proj_nx=nx, proj_n_basis=n_basis,
        proj_max_degree=pss.max_degree, proj_n_vars=n_vars)

    # Set particles to known states and zero shocks
    rng = Random.Xoshiro(42)
    states_before = zeros(N)
    for k in 1:N
        x_k = 0.001 * randn(rng)
        ws.particles[1, k] = x_k
        states_before[k] = x_k
    end
    fill!(ws.shocks, zero(Float64))

    # Run transition kernel
    MacroEconometricModels._pf_transition_projection!(ws, pss)

    # Compare with point-by-point evaluate_policy for each particle
    for k in 1:N
        y_ref = evaluate_policy(sol, [states_before[k]])
        @test isapprox(ws.particles[1, k], y_ref[1]; atol=1e-10)
    end

    # All particles should be finite
    # T159: kept — per-particle ≈ policy (1e-10) above guards the values.
    @test all(isfinite, ws.particles)

    # Zero-allocation check (warmup + measure)
    # Restore particles for another run
    for k in 1:N
        ws.particles[1, k] = states_before[k]
    end
    MacroEconometricModels._pf_transition_projection!(ws, pss)  # warmup
    for k in 1:N
        ws.particles[1, k] = states_before[k]
    end
    allocs = @allocated MacroEconometricModels._pf_transition_projection!(ws, pss)
    # `@allocated` uses process-wide `gc_bytes()`. The kernel is written
    # zero-alloc; Julia 1.12 still reports a tiny GEMM sliver on one thread.
    # The threaded CI runner (Ubuntu Julia 1) inflates the count with sibling
    # groups (7648 vs 2048, run 33538397252). Keep a tight bound only when
    # this task owns the GC counter.
    if Threads.nthreads() == 1
        @test allocs <= 2048
    else
        @test allocs < 64 * 1024
    end
    end
end

@testset "Projection bootstrap PF: finite log-likelihood (collocation)" begin
    _suppress_warnings() do
    spec = @model BayesMod67 begin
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
    sol = solve(spec; method=:projection, degree=3, scale=5.0)

    # Generate synthetic data
    sim_data = simulate(sol, 50; rng=Random.Xoshiro(42))
    data = reshape(sim_data[:, 1], 1, :)  # 1 × T_obs

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.01 * I, 1, 1)
    pss = MacroEconometricModels._build_projection_state_space(sol, Z, d, H)

    nx = length(pss.state_indices)
    n_vars = size(pss.coefficients, 1)
    n_basis = size(pss.coefficients, 2)
    N = 200
    n_shocks = size(pss.impact, 2)
    n_endog = length(pss.steady_state)
    T_obs = size(data, 2)

    ws = MacroEconometricModels._allocate_pf_workspace(
        Float64, n_endog, 1, n_shocks, N;
        proj_nx=nx, proj_n_basis=n_basis,
        proj_max_degree=pss.max_degree, proj_n_vars=n_vars,
        T_obs=T_obs)

    rng = Random.Xoshiro(123)
    ll = MacroEconometricModels._bootstrap_particle_filter!(
        ws, pss, data, T_obs; rng=rng)

    # T159: kept — the > −1e6 no-divergence bound below guards the likelihood.
    @test isfinite(ll)
    @test ll > -1e6  # not absurdly negative
    end
end

@testset "Projection bootstrap PF: finite log-likelihood (PFI)" begin
    _suppress_warnings() do
    spec = @model BayesMod68 begin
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
    sol = solve(spec; method=:pfi, degree=3, scale=5.0)
    @test sol isa MacroEconometricModels.ProjectionSolution
    @test sol.method == :pfi

    sim_data = simulate(sol, 50; rng=Random.Xoshiro(42))
    data = reshape(sim_data[:, 1], 1, :)

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.01 * I, 1, 1)
    pss = MacroEconometricModels._build_projection_state_space(sol, Z, d, H)

    nx = length(pss.state_indices)
    n_vars = size(pss.coefficients, 1)
    n_basis = size(pss.coefficients, 2)
    N = 200
    n_shocks = size(pss.impact, 2)
    n_endog = length(pss.steady_state)
    T_obs = size(data, 2)

    ws = MacroEconometricModels._allocate_pf_workspace(
        Float64, n_endog, 1, n_shocks, N;
        proj_nx=nx, proj_n_basis=n_basis,
        proj_max_degree=pss.max_degree, proj_n_vars=n_vars,
        T_obs=T_obs)

    rng = Random.Xoshiro(123)
    ll = MacroEconometricModels._bootstrap_particle_filter!(
        ws, pss, data, T_obs; rng=rng)

    # T159: kept — the > −1e6 no-divergence bound below guards the likelihood.
    @test isfinite(ll)
    @test ll > -1e6
    end
end

@testset "Projection CSMC: conditional SMC with reference trajectory" begin
    _suppress_warnings() do
    spec = @model BayesMod69 begin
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
    sol = solve(spec; method=:projection, degree=3, scale=5.0)

    sim_data = simulate(sol, 30; rng=Random.Xoshiro(42))
    data = reshape(sim_data[:, 1], 1, :)

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.01 * I, 1, 1)
    pss = MacroEconometricModels._build_projection_state_space(sol, Z, d, H)

    nx = length(pss.state_indices)
    n_vars = size(pss.coefficients, 1)
    n_basis = size(pss.coefficients, 2)
    N = 100
    n_shocks = size(pss.impact, 2)
    n_endog = length(pss.steady_state)
    T_obs = size(data, 2)

    ws = MacroEconometricModels._allocate_pf_workspace(
        Float64, n_endog, 1, n_shocks, N;
        proj_nx=nx, proj_n_basis=n_basis,
        proj_max_degree=pss.max_degree, proj_n_vars=n_vars,
        T_obs=T_obs)

    rng = Random.Xoshiro(456)
    ll = MacroEconometricModels._conditional_smc!(
        ws, pss, data, T_obs; rng=rng)

    # T159: kept — the > −1e6 no-divergence bound below guards the likelihood.
    @test isfinite(ll)
    @test ll > -1e6
    end
end

@testset "Projection PF vs Kalman: linear model comparison" begin
    _suppress_warnings() do
    spec = @model BayesMod70 begin
        @parameters ρ = 0.5 σ = 0.5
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

    # Generate data from linear model
    sol_lin = solve(spec; method=:gensys)
    sim = simulate(sol_lin, 50; rng=Random.Xoshiro(42))
    data = reshape(sim[:, 1], 1, :)

    Z = ones(Float64, 1, 1)
    d = zeros(Float64, 1)
    H = Matrix{Float64}(0.1 * I, 1, 1)

    # Kalman log-likelihood
    ss = MacroEconometricModels._build_state_space(sol_lin, Z, d, H)
    ll_kalman = MacroEconometricModels._kalman_loglikelihood(ss, data)

    # Projection PF log-likelihood (average over multiple runs for stability)
    sol_proj = solve(spec; method=:projection, degree=5, scale=5.0)
    pss = MacroEconometricModels._build_projection_state_space(sol_proj, Z, d, H)

    nx = length(pss.state_indices)
    n_vars = size(pss.coefficients, 1)
    n_basis = size(pss.coefficients, 2)
    N = 500
    n_shocks = size(pss.impact, 2)
    n_endog = length(pss.steady_state)
    T_obs = size(data, 2)

    lls = Float64[]
    for seed in 1:10
        ws = MacroEconometricModels._allocate_pf_workspace(
            Float64, n_endog, 1, n_shocks, N;
            proj_nx=nx, proj_n_basis=n_basis,
            proj_max_degree=pss.max_degree, proj_n_vars=n_vars)
        rng = Random.Xoshiro(seed)
        ll = MacroEconometricModels._bootstrap_particle_filter!(
            ws, pss, data, T_obs; rng=rng)
        push!(lls, ll)
    end
    ll_pf_mean = mean(lls)

    # PF should be in the right ballpark (within 5% of Kalman; observed 0.15%)
    @test isfinite(ll_pf_mean)
    @test abs(ll_pf_mean - ll_kalman) / abs(ll_kalman) < 0.05  # T159: tightened from the too-loose 0.3 (spec archetype; observed 0.0015)
    end
end

@testset "_build_solution_at_theta: ProjectionSolution dispatch" begin
    _suppress_warnings() do
    spec = @model BayesMod71 begin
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

    # Projection solver → ProjectionStateSpace
    sol_proj, ss_proj = MacroEconometricModels._build_solution_at_theta(
        spec, [:ρ], [0.9], [:y], nothing, :projection, (degree=3, scale=5.0))
    @test sol_proj isa MacroEconometricModels.ProjectionSolution
    @test ss_proj isa MacroEconometricModels.ProjectionStateSpace

    # PFI solver → ProjectionStateSpace
    sol_pfi, ss_pfi = MacroEconometricModels._build_solution_at_theta(
        spec, [:ρ], [0.9], [:y], nothing, :pfi, (degree=3, scale=5.0))
    @test sol_pfi isa MacroEconometricModels.ProjectionSolution
    @test ss_pfi isa MacroEconometricModels.ProjectionStateSpace
    @test sol_pfi.method == :pfi
    end
end

@testset "MH mutation dispatch for projection solver" begin
    _suppress_warnings() do
    spec = @model BayesMod72 begin
        @parameters ρ = 0.5 σ = 0.01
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
    data_obs = randn(Xoshiro(42), 1, 30) .* 0.02
    priors = Dict(:ρ => Normal(0.5, 0.2))
    θ0 = [0.5]

    result = estimate_dsge_bayes(
        spec, data_obs, θ0;
        priors=priors, method=:smc2, observables=[:y],
        n_draws=10, n_particles=25, n_mh_steps=3,
        ess_target=0.5, measurement_error=[0.005],
        solver=:projection, solver_kwargs=(degree=3, scale=5.0),
        rng=Xoshiro(123))
    @test result isa MacroEconometricModels.BayesianDSGE
    @test isfinite(result.log_marginal_likelihood)
    # T159 [reworked for cross-platform CI]: SMC² log-ML sign is
    # sampling-path-dependent (ubuntu CI gives +55..+74 at identical
    # seeds); the isfinite pin above is the portable contract.
    @test any(r -> r > 0, result.ess_history)
    end
end

@testset "Collocation solver warm-starting with initial_coeffs" begin
    _suppress_warnings() do
    spec = @model BayesMod73 begin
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

    # Solve once to get reference coefficients
    sol1 = solve(spec; method=:projection, degree=3, scale=5.0)
    coeffs1 = sol1.coefficients

    # Solve again with warm-starting — should produce same result
    sol2 = solve(spec; method=:projection, degree=3, scale=5.0,
                 initial_coeffs=copy(coeffs1))
    @test sol2 isa MacroEconometricModels.ProjectionSolution
    @test isapprox(sol2.coefficients, coeffs1, atol=1e-6)

    # Solve at slightly different parameter — warm-start should still converge
    spec2 = @model BayesMod74 begin
        @parameters ρ = 0.85 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec2 = compute_steady_state(spec2)
    sol3 = solve(spec2; method=:projection, degree=3, scale=5.0,
                 initial_coeffs=copy(coeffs1))
    @test sol3 isa MacroEconometricModels.ProjectionSolution
    @test isfinite(MacroEconometricModels.max_euler_error(sol3))
    @test MacroEconometricModels.max_euler_error(sol3) < 1e-10  # T159: linear model ⇒ exact recovery (observed 3e-17)
    end
end

@testset "PFI solver warm-starting with initial_coeffs" begin
    _suppress_warnings() do
    spec = @model BayesMod75 begin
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

    sol1 = solve(spec; method=:pfi, degree=3, scale=5.0)
    coeffs1 = sol1.coefficients

    # Warm-start with own coefficients → same result
    sol2 = solve(spec; method=:pfi, degree=3, scale=5.0,
                 initial_coeffs=copy(coeffs1))
    @test sol2 isa MacroEconometricModels.ProjectionSolution
    @test isapprox(sol2.coefficients, coeffs1, atol=1e-6)

    # Warm-start at nearby parameter
    spec2 = @model BayesMod76 begin
        @parameters ρ = 0.85 σ = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec2 = compute_steady_state(spec2)
    sol3 = solve(spec2; method=:pfi, degree=3, scale=5.0,
                 initial_coeffs=copy(coeffs1))
    @test sol3 isa MacroEconometricModels.ProjectionSolution
    @test isfinite(MacroEconometricModels.max_euler_error(sol3))
    @test MacroEconometricModels.max_euler_error(sol3) < 1e-10  # T159: linear model ⇒ exact recovery (observed 3e-17)
    end
end

@testset "SMC² per-particle solution storage" begin
    _suppress_warnings() do
    spec = @model BayesMod77 begin
        @parameters ρ = 0.5 σ = 0.01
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
    data_obs = randn(Xoshiro(42), 1, 30) .* 0.02
    priors = Dict(:ρ => Normal(0.5, 0.2))
    θ0 = [0.5]

    # Standard SMC² still works after adding solution storage
    result = estimate_dsge_bayes(
        spec, data_obs, θ0;
        priors=priors, method=:smc2, observables=[:y],
        n_draws=10, n_particles=25, n_mh_steps=2,
        ess_target=0.5, measurement_error=[0.005],
        solver=:projection, solver_kwargs=(degree=3, scale=5.0),
        rng=Xoshiro(999))
    @test result isa MacroEconometricModels.BayesianDSGE
    @test isfinite(result.log_marginal_likelihood)
    # T159 [reworked for cross-platform CI]: SMC² log-ML sign is
    # sampling-path-dependent (ubuntu CI gives +55..+74 at identical
    # seeds); the isfinite pin above is the portable contract.
    end
end

@testset "Delayed acceptance kwarg passthrough" begin
    _suppress_warnings() do
    spec = @model BayesMod78 begin
        @parameters ρ = 0.5 σ = 0.01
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
    data_obs = randn(Xoshiro(42), 1, 30) .* 0.02
    priors = Dict(:ρ => Normal(0.5, 0.2))
    θ0 = [0.5]

    # delayed_acceptance kwarg should be accepted and produce valid result
    result = estimate_dsge_bayes(
        spec, data_obs, θ0;
        priors=priors, method=:smc2, observables=[:y],
        n_draws=10, n_particles=25, n_mh_steps=2,
        ess_target=0.5, measurement_error=[0.005],
        solver=:projection, solver_kwargs=(degree=3, scale=5.0),
        delayed_acceptance=true, n_screen=15,
        rng=Xoshiro(555))
    @test result isa MacroEconometricModels.BayesianDSGE
    @test isfinite(result.log_marginal_likelihood)
    # T159 [reworked for cross-platform CI]: SMC² log-ML sign is
    # sampling-path-dependent (ubuntu CI gives +55..+74 at identical
    # seeds); the isfinite pin above is the portable contract.
    end
end

@testset "Two-stage delayed acceptance MH correctness" begin
    _suppress_warnings() do
    spec = @model BayesMod79 begin
        @parameters ρ = 0.5 σ = 0.01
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
    data_obs = randn(Xoshiro(42), 1, 50) .* 0.02
    priors = Dict(:ρ => Normal(0.5, 0.2))
    θ0 = [0.5]

    # Run standard SMC²
    result_std = estimate_dsge_bayes(
        spec, data_obs, θ0;
        priors=priors, method=:smc2, observables=[:y],
        n_draws=20, n_particles=50, n_mh_steps=2,
        ess_target=0.5, measurement_error=[0.005],
        solver=:projection, solver_kwargs=(degree=3, scale=5.0),
        rng=Xoshiro(777))

    # Run delayed acceptance SMC²
    result_da = estimate_dsge_bayes(
        spec, data_obs, θ0;
        priors=priors, method=:smc2, observables=[:y],
        n_draws=20, n_particles=50, n_mh_steps=2,
        ess_target=0.5, measurement_error=[0.005],
        solver=:projection, solver_kwargs=(degree=3, scale=5.0),
        delayed_acceptance=true, n_screen=30,
        rng=Xoshiro(777))

    @test result_da isa MacroEconometricModels.BayesianDSGE
    @test isfinite(result_da.log_marginal_likelihood)
    # T159 [reworked for cross-platform CI]: SMC² log-ML sign is
    # sampling-path-dependent (ubuntu CI gives +55..+74 at identical
    # seeds); the isfinite pin above is the portable contract.

    # Posterior means should be in same ballpark (both target same posterior)
    rho_std = mean(result_std.theta_draws[:, 1])
    rho_da = mean(result_da.theta_draws[:, 1])
    @test abs(rho_std - rho_da) < 0.5  # same ballpark, Monte Carlo variance
    end
end

end
