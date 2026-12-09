# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Test DSGE Historical Decomposition
using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics: cor

@testset "DSGE Historical Decomposition" begin

@testset "KalmanSmootherResult type exists" begin
    # Verify the type is exported and has correct supertype
    @test KalmanSmootherResult <: MacroEconometricModels.AbstractAnalysisResult

    # Verify constructor works
    n_s, n_sh, T_obs = 3, 2, 10
    r = KalmanSmootherResult{Float64}(
        zeros(n_s, T_obs), zeros(n_s, n_s, T_obs), zeros(n_sh, T_obs),
        zeros(n_s, T_obs), zeros(n_s, n_s, T_obs),
        zeros(n_s, T_obs), zeros(n_s, n_s, T_obs), -100.0
    )
    @test r isa KalmanSmootherResult{Float64}
    @test size(r.smoothed_states) == (3, 10)
    @test size(r.smoothed_shocks) == (2, 10)
    @test r.log_likelihood == -100.0
end

@testset "RTS smoother log-likelihood matches _kalman_loglikelihood" begin
    econ = @model HD3Var1 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)
    observables = [:y, :pi_var, :r]
    Z, d, H = MacroEconometricModels._build_observation_equation(sol.spec, observables, nothing)
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H)

    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, 50; rng=rng)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    smoother_result = smoother(ss, Matrix(data_matrix'))
    kf_ll = MacroEconometricModels._kalman_loglikelihood(ss, data_matrix)
    @test smoother_result.log_likelihood ≈ kf_ll atol=1e-8
end

@testset "RTS smoother recovers known shocks — univariate" begin
    econ = @model HD1Var1 linear=true begin
        @parameters rho = 0.5
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)

    T_obs = 100
    rng = Random.Xoshiro(123)
    true_shocks = randn(rng, T_obs)
    shock_matrix = reshape(true_shocks, T_obs, 1)
    sim_data = simulate(sol, T_obs; shock_draws=shock_matrix)

    observables = [:y]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, observables, [1e-6])
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    result = smoother(ss, Matrix(data_matrix'))
    recovered = result.smoothed_shocks[1, :]
    @test cor(recovered, true_shocks) > 0.95
end

@testset "RTS smoother recovers known shocks — 3-variable" begin
    econ = @model HD3Var2 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)

    T_obs = 100
    rng = Random.Xoshiro(99)
    true_shocks = randn(rng, T_obs, 3)
    sim_data = simulate(sol, T_obs; shock_draws=true_shocks)

    observables = [:y, :pi_var, :r]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, observables, [1e-6, 1e-6, 1e-6])
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    result = smoother(ss, Matrix(data_matrix'))
    for j in 1:3
        @test cor(result.smoothed_shocks[j, :], true_shocks[:, j]) > 0.90
    end
end

@testset "Linear DSGE historical decomposition" begin
    econ = @model HD3Var3 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)

    T_obs = 80
    rng = Random.Xoshiro(55)
    sim_data = simulate(sol, T_obs; rng=rng)
    observables = [:y, :pi_var, :r]

    hd = historical_decomposition(sol, sim_data, observables)

    @test hd isa HistoricalDecomposition{Float64}
    @test size(hd.contributions) == (T_obs, 3, 3)
    @test size(hd.initial_conditions) == (T_obs, 3)
    @test size(hd.actual) == (T_obs, 3)
    @test hd.method == :dsge_linear
    @test verify_decomposition(hd; tol=0.1)
end

@testset "Linear DSGE HD — single variable" begin
    econ = @model HD1Var2 linear=true begin
        @parameters rho = 0.9
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)

    T_obs = 60
    rng = Random.Xoshiro(77)
    sim_data = simulate(sol, T_obs; rng=rng)
    hd = historical_decomposition(sol, sim_data, [:y])
    @test size(hd.contributions, 3) == 1
    @test verify_decomposition(hd; tol=0.05)
end

@testset "Linear DSGE HD — states=:all" begin
    econ = @model HD2Var1 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5
        @variables y, pi_var
        @shocks eps_y, eps_pi
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
        end
    end
    sol = solve(econ)

    T_obs = 40
    rng = Random.Xoshiro(33)
    sim_data = simulate(sol, T_obs; rng=rng)
    hd = historical_decomposition(sol, sim_data, [:y, :pi_var]; states=:all)
    @test size(hd.contributions, 2) == 2
end

# =============================================================================
# Particle smoother tests
# =============================================================================

@testset "Particle smoother helper — _categorical_draw" begin
    rng = Random.Xoshiro(42)
    w = [0.1, 0.3, 0.6]
    counts = zeros(Int, 3)
    for _ in 1:10000
        idx = MacroEconometricModels._categorical_draw(w, rng)
        counts[idx] += 1
    end
    # Should roughly match the weights
    @test counts[3] > counts[2] > counts[1]
    @test counts[3] / 10000 > 0.5
end

@testset "Particle smoother helper — _nonlinear_transition" begin
    econ = @model HDNL1 linear=true begin
        @parameters rho = 0.7
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    ss_e = steady_state(econ)
    psol = perturbation_solver(ss_e; order=1)

    # Build NSS
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(psol.spec, [:y], [1e-4])
    nss = MacroEconometricModels._build_nonlinear_state_space(psol, Z, d, H_mat)

    nx = length(nss.state_indices)
    xf_prev = [0.5]
    xs_prev = zeros(nx)
    xrd_prev = zeros(nx)
    eps_t = [0.3]

    xf_new, xs_new, xrd_new, x_total, y_t = MacroEconometricModels._nonlinear_transition(
        nss, xf_prev, xs_prev, xrd_prev, eps_t)

    # For order 1: xf_new = 0.7 * 0.5 + 0.3 = 0.65
    @test xf_new[1] ≈ 0.65 atol=1e-10
    @test x_total[1] ≈ 0.65 atol=1e-10
end

@testset "Particle smoother — linear DGP matches RTS" begin
    econ = @model HDNL2 linear=true begin
        @parameters rho = 0.7
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    ss_e = steady_state(econ)
    sol = solve(ss_e)

    T_obs = 30
    rng = Random.Xoshiro(88)
    sim_data = simulate(sol, T_obs; rng=rng)
    observables = [:y]

    # Build nonlinear state space (order 1 perturbation)
    psol = perturbation_solver(ss_e; order=1)
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(psol.spec, observables, [1e-4])
    nss = MacroEconometricModels._build_nonlinear_state_space(psol, Z, d, H_mat)

    # Build linear for comparison
    Z2, d2, H2 = MacroEconometricModels._build_observation_equation(sol.spec, observables, [1e-4])
    ss = MacroEconometricModels._build_state_space(sol, Z2, d2, H2)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    rts_result = smoother(ss, Matrix(data_matrix'))
    pf_result = particle_smoother(nss, Matrix(data_matrix'); n_particles=2000, n_back=200,
                                  rng=Random.Xoshiro(42))

    @test pf_result isa KalmanSmootherResult{Float64}
    @test size(pf_result.smoothed_states, 1) == 1
    @test size(pf_result.smoothed_states, 2) == T_obs
    @test size(pf_result.smoothed_shocks) == (1, T_obs)

    # Correlation between particle smoother and RTS smoother should be high
    @test cor(vec(pf_result.smoothed_states), vec(rts_result.smoothed_states)) > 0.85
end

@testset "Particle smoother — 2-variable linear DGP" begin
    econ = @model HDNL3 linear=true begin
        @parameters rho_y = 0.7 rho_pi = 0.5
        @variables y, pi_var
        @shocks eps_y, eps_pi
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
        end
    end
    ss_e = steady_state(econ)
    sol = solve(ss_e)

    T_obs = 30
    rng = Random.Xoshiro(101)
    sim_data = simulate(sol, T_obs; rng=rng)

    psol = perturbation_solver(ss_e; order=1)
    observables = [:y, :pi_var]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(psol.spec, observables, [1e-4, 1e-4])
    nss = MacroEconometricModels._build_nonlinear_state_space(psol, Z, d, H_mat)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    pf_result = particle_smoother(nss, Matrix(data_matrix'); n_particles=1500, n_back=150,
                                  rng=Random.Xoshiro(55))

    @test size(pf_result.smoothed_states) == (2, T_obs)
    @test size(pf_result.smoothed_shocks) == (2, T_obs)
    # Smoothed states should be non-trivial (not all zero)
    @test norm(pf_result.smoothed_states) > 0.1
end

# =============================================================================
# Nonlinear DSGE HD tests
# =============================================================================

@testset "Nonlinear DSGE HD — 1st-order perturbation" begin
    econ = @model HDNL4 linear=true begin
        @parameters rho = 0.7
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    psol = perturbation_solver(steady_state(econ); order=1)

    T_obs = 25
    rng = Random.Xoshiro(44)
    sim_data = simulate(psol, T_obs; rng=rng)
    observables = [:y]

    hd = historical_decomposition(psol, sim_data, observables;
                                   n_particles=1000, n_back=100,
                                   rng=Random.Xoshiro(42))

    @test hd isa HistoricalDecomposition{Float64}
    @test size(hd.contributions) == (T_obs, 1, 1)
    @test hd.method == :dsge_nonlinear

    # Approximate identity: total contributions + IC should correlate with actual
    total = sum(hd.contributions[:, 1, :]; dims=2)[:, 1] .+ hd.initial_conditions[:, 1]
    @test cor(total, hd.actual[:, 1]) > 0.85
end

@testset "Nonlinear DSGE HD — 2nd-order perturbation" begin
    econ = @model HDNL5 linear=true begin
        @parameters rho_y = 0.7 rho_pi = 0.5
        @variables y, pi_var
        @shocks eps_y, eps_pi
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
        end
    end
    psol = perturbation_solver(steady_state(econ); order=2)

    T_obs = 30
    rng = Random.Xoshiro(66)
    sim_data = simulate(psol, T_obs; rng=rng)
    observables = [:y, :pi_var]

    hd = historical_decomposition(psol, sim_data, observables;
                                   n_particles=500, n_back=50,
                                   rng=Random.Xoshiro(42))

    @test hd isa HistoricalDecomposition{Float64}
    @test size(hd.contributions) == (T_obs, 2, 2)
    @test hd.method == :dsge_nonlinear

    # Approximate identity for each variable
    for i in 1:2
        total = sum(hd.contributions[:, i, :]; dims=2)[:, 1] .+ hd.initial_conditions[:, i]
        @test cor(total, hd.actual[:, i]) > 0.85
    end
end

# =============================================================================
# Bayesian DSGE HD tests
# =============================================================================

@testset "Bayesian DSGE HD — mode_only" begin
    econ = @model HDBayes1 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)
    observables = [:y, :pi_var, :r]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, observables, nothing)
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)

    n_draws = 10
    param_names = [:rho_y, :rho_pi, :rho_r]
    theta_draws = repeat([0.8, 0.5, 0.6]', n_draws, 1)
    theta_draws .+= 0.01 * randn(Random.Xoshiro(1), n_draws, 3)
    theta_draws = clamp.(theta_draws, 0.01, 0.99)

    prior = MacroEconometricModels.DSGEPrior{Float64}(
        param_names,
        [MacroEconometricModels.Distributions.Uniform(0.0, 1.0) for _ in 1:3],
        zeros(3), ones(3)
    )

    post = BayesianDSGE{Float64}(
        theta_draws, zeros(n_draws), param_names, prior,
        0.0, :smc, 0.5, Float64[], Float64[],
        sol.spec, sol, ss, 0, 0, :posterior_mean
    )

    T_obs = 40
    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, T_obs; rng=rng)

    hd = historical_decomposition(post, sim_data, observables; mode_only=true)
    @test hd isa HistoricalDecomposition{Float64}
    @test hd.method == :dsge_bayes_mode
    @test verify_decomposition(hd; tol=0.1)
end

@testset "Bayesian DSGE HD — full posterior" begin
    econ = @model HDBayes2 linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)
    observables = [:y, :pi_var, :r]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, observables, nothing)
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)

    n_draws = 20
    param_names = [:rho_y, :rho_pi, :rho_r]
    theta_draws = repeat([0.8, 0.5, 0.6]', n_draws, 1)
    theta_draws .+= 0.02 * randn(Random.Xoshiro(2), n_draws, 3)
    theta_draws = clamp.(theta_draws, 0.01, 0.99)

    prior = MacroEconometricModels.DSGEPrior{Float64}(
        param_names,
        [MacroEconometricModels.Distributions.Uniform(0.0, 1.0) for _ in 1:3],
        zeros(3), ones(3)
    )

    post = BayesianDSGE{Float64}(
        theta_draws, zeros(n_draws), param_names, prior,
        0.0, :smc, 0.5, Float64[], Float64[],
        sol.spec, sol, ss, 0, 0, :posterior_mean
    )

    T_obs = 30
    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, T_obs; rng=rng)

    hd = historical_decomposition(post, sim_data, observables;
                                   n_draws=10, quantiles=[0.16, 0.5, 0.84])
    @test hd isa BayesianHistoricalDecomposition{Float64}
    @test size(hd.quantiles, 4) == 3
    @test hd.method == :dsge_bayes
    @test length(hd.quantile_levels) == 3
    # Point estimate dimensions
    @test size(hd.point_estimate) == (T_obs, 3, 3)
    @test size(hd.initial_point_estimate) == (T_obs, 3)
    @test size(hd.shocks_point_estimate) == (T_obs, 3)
    @test size(hd.actual) == (T_obs, 3)
end

# =============================================================================
# Missing data & edge case tests
# =============================================================================

@testset "RTS smoother — missing data handling" begin
    econ = @model HDMiss linear=true begin
        @parameters rho = 0.8
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)

    T_obs = 50
    rng = Random.Xoshiro(44)
    sim_data = simulate(sol, T_obs; rng=rng)
    observables = [:y]
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, observables, nothing)
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    data_nan = copy(data_matrix)
    data_nan[1, 10] = NaN
    data_nan[1, 20] = NaN
    data_nan[1, 30] = NaN

    result = smoother(ss, Matrix(data_nan'))
    @test isfinite(result.log_likelihood)
    @test all(isfinite, result.smoothed_states)
    @test all(isfinite, result.smoothed_shocks)
end

@testset "HD — short sample (T=5)" begin
    econ = @model HDShort linear=true begin
        @parameters rho = 0.5
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)

    rng = Random.Xoshiro(11)
    sim_data = simulate(sol, 5; rng=rng)
    hd = historical_decomposition(sol, sim_data, [:y])
    @test size(hd.contributions, 1) == 5
    @test verify_decomposition(hd; tol=0.05)
end

@testset "HD — single shock, single observable" begin
    econ = @model HDSingle linear=true begin
        @parameters rho = 0.9
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)

    rng = Random.Xoshiro(22)
    sim_data = simulate(sol, 30; rng=rng)
    hd = historical_decomposition(sol, sim_data, [:y])
    @test size(hd.contributions) == (30, 1, 1)
    @test length(hd.shock_names) == 1
end

# =============================================================================
# Integration test
# =============================================================================

@testset "Integration: smoother → HD → accessors → report" begin
    econ = @model HDInteg linear=true begin
        @parameters rho_y = 0.8 rho_pi = 0.5 rho_r = 0.6
        @variables y, pi_var, r
        @shocks eps_y, eps_pi, eps_r
        @equations begin
            y[t] = rho_y * y[t - 1] + eps_y[t]
            pi_var[t] = rho_pi * pi_var[t - 1] + eps_pi[t]
            r[t] = rho_r * r[t - 1] + eps_r[t]
        end
    end
    sol = solve(econ)

    T_obs = 50
    rng = Random.Xoshiro(99)
    sim_data = simulate(sol, T_obs; rng=rng)
    observables = [:y, :pi_var, :r]

    hd = historical_decomposition(sol, sim_data, observables)

    # Accessor functions
    c = contribution(hd, 1, 1)
    @test length(c) == T_obs
    c_named = contribution(hd, "y", "eps_y")
    @test c_named == c

    ts = total_shock_contribution(hd, 1)
    @test length(ts) == T_obs

    @test verify_decomposition(hd; tol=0.1)

    # Report
    io = IOBuffer()
    show(io, hd)
    output = String(take!(io))
    @test occursin("Historical Decomposition", output)

    # point_estimate interface
    pe = point_estimate(hd)
    @test size(pe) == (T_obs, 3, 3)
    @test has_uncertainty(hd) == false
end

@testset "KalmanSmootherResult show method" begin
    econ = @model HDShow linear=true begin
        @parameters rho = 0.8
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    sol = solve(econ)
    rng = Random.Xoshiro(42)
    sim_data = simulate(sol, 30; rng=rng)
    Z, d, H_mat = MacroEconometricModels._build_observation_equation(sol.spec, [:y], nothing)
    ss = MacroEconometricModels._build_state_space(sol, Z, d, H_mat)
    data_matrix = Matrix{Float64}(sim_data' .- sol.spec.steady_state)

    result = smoother(ss, Matrix(data_matrix'))
    io = IOBuffer()
    show(io, result)
    output = String(take!(io))
    @test occursin("Kalman Smoother Result", output)
    @test occursin("Log-likelihood", output)
    @test occursin("States", output)
end

@testset "HA historical decomposition via C_obs (#655)" begin
    spec = MacroEconometricModels._huggett_example(; credit_limit=-2.0, a_max=8.0, n_a=60)
    ss = compute_steady_state(spec; max_iter=100, tol=1e-3)
    sol = solve(spec; method=:ssj, ss=ss, T_horizon=24, n_reduced=8)
    T_obs = 30
    sim = simulate(sol, T_obs; rng=Random.Xoshiro(7))
    r_ss = sol.steady_state.prices[:r]
    data = sim .+ r_ss
    hd = historical_decomposition(sol, data, [:r])
    @test hd isa HistoricalDecomposition
    @test hd.variables == ["r"]
    @test hd.method === :ha_dsge
    @test size(hd.contributions) == (T_obs, 1, 1)
    @test verify_decomposition(hd; tol=1e-5)
    # T159: kept — verify_decomposition above is the strong pin (additivity).
    @test all(isfinite, hd.contributions)
    err = try
        historical_decomposition(sol, data, [:not_a_price])
        error("should have thrown")
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("not_a_price", msg)
    @test occursin("aggregates", msg) || occursin("prices", msg)
end

@testset "Particle smoother and BayesianDSGE HD threaded parity (#948)" begin
    M = MacroEconometricModels
    econ = @model HDThreadPar linear=true begin
        @parameters rho = 0.75 sig = 0.02
        @variables y, z
        @shocks eps
        @equations begin
            z[t] = rho * z[t - 1] + sig * eps[t]
            y[t] = 1.5 * z[t]
        end
    end
    ss_e = steady_state(econ)
    sol_p2 = solve(ss_e; method=:perturbation, order=2)
    sim = simulate(sol_p2, 25; rng=Random.Xoshiro(94801))
    Z, d, H = M._build_observation_equation(sol_p2.spec, [:y], [0.01])
    nss = M._build_nonlinear_state_space(sol_p2, Z, d, H)
    data_dev = Matrix{Float64}(sim[:, 1:1]')

    ps_s = particle_smoother(nss, Matrix(data_dev'); n_particles=100, n_back=30,
                             rng=Random.Xoshiro(94802), threaded=false)
    ps_t = particle_smoother(nss, Matrix(data_dev'); n_particles=100, n_back=30,
                             rng=Random.Xoshiro(94802), threaded=true)
    @test ps_s.smoothed_states == ps_t.smoothed_states
    @test ps_s.smoothed_shocks == ps_t.smoothed_shocks
    @test ps_s.smoothed_covariances == ps_t.smoothed_covariances

    # BayesianDSGE HD threaded vs serial bit-exact parity
    priors = Dict(:rho => Beta(6, 2))
    bayes = M._suppress_warnings() do
        estimate_dsge_bayes(ss_e, sim[:, 1:1], Dict(:rho => 0.75);
            priors=priors, observables=[:y], measurement_error=[0.01],
            method=:smc, n_draws=24, n_mh_steps=1, rng=Random.Xoshiro(94803))
    end
    hd_s = historical_decomposition(bayes, sim, [:y]; n_draws=16, measurement_error=[0.01],
                                    rng=Random.Xoshiro(94804), threaded=false)
    hd_t = historical_decomposition(bayes, sim, [:y]; n_draws=16, measurement_error=[0.01],
                                    rng=Random.Xoshiro(94804), threaded=true)
    @test hd_s.point_estimate == hd_t.point_estimate
    @test hd_s.quantiles == hd_t.quantiles
    @test hd_s.initial_point_estimate == hd_t.initial_point_estimate
end

@testset "Smoother T×n orientation, TimeSeriesData & abstract supertypes (API-05)" begin
    M = MacroEconometricModels
    econ = @model HDOrient linear=true begin
        @parameters rho = 0.7
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t - 1] + eps[t]
        end
    end
    ss_e = steady_state(econ)
    sol = solve(ss_e)
    psol = perturbation_solver(ss_e; order=1)
    sim = simulate(sol, 20; rng=Random.Xoshiro(1027))
    Z, d, H = M._build_observation_equation(sol.spec, [:y], [1e-4])
    ss = M._build_state_space(sol, Z, d, H)
    nss = M._build_nonlinear_state_space(psol, Z, d, H)

    # Matrix T × n_obs and TimeSeriesData dispatch produce identical results
    ts_y = TimeSeriesData(sim; varnames=["y"])
    r_mat = smoother(ss, sim)
    r_ts = smoother(ss, ts_y)
    @test r_ts.smoothed_states == r_mat.smoothed_states
    @test r_ts.log_likelihood == r_mat.log_likelihood

    p_mat = particle_smoother(nss, sim; n_particles=80, n_back=20, rng=Random.Xoshiro(1027))
    p_ts = particle_smoother(nss, ts_y; n_particles=80, n_back=20, rng=Random.Xoshiro(1027))
    @test p_ts.smoothed_states == p_mat.smoothed_states

    # Passing transposed (n_obs × T) when T != n_obs throws DimensionMismatch
    @test_throws DimensionMismatch smoother(ss, Matrix(sim'))
    @test_throws DimensionMismatch particle_smoother(nss, Matrix(sim'); n_particles=20, n_back=5)

    # Abstract supertypes
    @test CTSteadyState <: AbstractSteadyState
    @test HASteadyState <: AbstractSteadyState
    @test PolicyCounterfactual <: AbstractCounterfactual
end

end  # outer testset
