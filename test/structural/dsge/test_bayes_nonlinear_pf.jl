# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Nonlinear Particle Filter and Pruning" begin

function _make_fwd_spec()
    spec = @model testdsgebayescoverage2b begin
        @parameters beta = 0.99 rho = 0.9
        @variables c, k
        @shocks e
        @equations begin
            c[t] = beta * c[t+1] + e[t]
            k[t] = rho * k[t-1] + c[t]
        end
    end
    compute_steady_state(spec)
end

# =============================================================================
# Nonlinear Particle Filter Tests
# =============================================================================

@testset "PFWorkspace allocation — augmented_buffer and kron_cross_buffer" begin
    n_states = 3
    n_obs = 2
    n_shocks = 1
    N = 30
    nv = n_states + n_shocks

    # Order 2: augmented_buffer allocated, kron_cross_buffer not
    ws2 = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                                          nv=nv, order=2)
    @test ws2.augmented_buffer !== nothing
    @test size(ws2.augmented_buffer) == (nv, N)
    @test ws2.kron_cross_buffer === nothing

    # Order 3: both allocated
    ws3 = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                                          nv=nv, order=3)
    @test ws3.augmented_buffer !== nothing
    @test size(ws3.augmented_buffer) == (nv, N)
    @test ws3.kron_cross_buffer !== nothing
    @test size(ws3.kron_cross_buffer) == (nv * nv, N)
end

@testset "PFWorkspace allocation — nx parameter" begin
    n_states = 5  # n_endog
    n_obs = 2
    n_shocks = 1
    N = 20
    nx = 2  # only 2 state variables out of 5 endogenous
    nv = nx + n_shocks

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                                         nv=nv, nx=nx, order=2)
    @test size(ws.particles) == (n_states, N)       # full endogenous
    @test size(ws.particles_fo) == (nx, N)           # state variables only
    @test size(ws.particles_so) == (nx, N)
    @test ws.particles_to === nothing
    @test size(ws.augmented_buffer) == (nv, N)       # nx + n_shocks
    @test size(ws.kron_buffer) == (nv * nv, N)
end

@testset "PFWorkspace resize — augmented_buffer and kron_cross_buffer" begin
    n_states = 3
    n_obs = 2
    n_shocks = 1
    N = 30
    nv = n_states + n_shocks

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                                         nv=nv, order=3)
    N_new = 60
    MacroEconometricModels._resize_pf_workspace!(ws, N_new)

    @test size(ws.augmented_buffer) == (nv, N_new)
    @test size(ws.kron_cross_buffer) == (nv * nv, N_new)
    @test size(ws.particles_fo) == (n_states, N_new)
    @test size(ws.particles_so) == (n_states, N_new)
    @test size(ws.particles_to) == (n_states, N_new)
end

@testset "Nonlinear PF: _fill_kron_cross_buffer!" begin
    nv = 3
    N = 4
    V1 = Float64[1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0; 9.0 10.0 11.0 12.0]
    V2 = Float64[0.1 0.2 0.3 0.4; 0.5 0.6 0.7 0.8; 0.9 1.0 1.1 1.2]
    buffer = zeros(Float64, nv * nv, N)

    MacroEconometricModels._fill_kron_cross_buffer!(buffer, V1, V2, nv)

    # Check: buffer[(i-1)*nv+j, k] = V1[i,k] * V2[j,k]
    for k in 1:N, i in 1:nv, j in 1:nv
        idx = (i - 1) * nv + j
        @test buffer[idx, k] ≈ V1[i, k] * V2[j, k]
    end
end

@testset "Nonlinear PF: _pf_initialize_nonlinear!" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod58 begin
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
    sol = solve(spec; method=:perturbation, order=2)
    Z, d, H = MacroEconometricModels._build_observation_equation(spec, [:y], nothing)
    nlss = MacroEconometricModels._build_nonlinear_state_space(sol, Z, d, H)

    nx = length(sol.state_indices)
    ny = length(sol.control_indices)
    n_endog = length(spec.economy.compiled.endog)
    n_eps = length(spec.economy.compiled.exog)
    nv = nx + n_eps
    N = 100

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, 1, n_eps, N;
                                                         nv=nv, nx=nx, order=2)
    MacroEconometricModels._pf_initialize_nonlinear!(ws, nlss; rng=rng)

    # particles_fo should have non-zero dispersion from Lyapunov
    @test any(ws.particles_fo .!= 0.0)
    # particles_so should be all zeros (steady state correction)
    @test all(ws.particles_so .== 0.0)
    # particles should have values at state indices
    for (si_idx, si) in enumerate(sol.state_indices)
        @test all(ws.particles[si, :] .== ws.particles_fo[si_idx, :])
    end
    # weights should be uniform
    @test all(ws.weights .≈ 1.0 / N)
    end
end

@testset "Nonlinear PF: _pf_transition_pruned! matches pruning.jl" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod59 begin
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
    sol = solve(spec; method=:perturbation, order=2)

    # Simulate with pruning.jl for reference
    rng_ref = Random.Xoshiro(99)
    ref_data = simulate(sol, 5; rng=rng_ref)

    # Now replicate using the PF transition kernel on a single particle
    Z, d, H = MacroEconometricModels._build_observation_equation(spec, [:y], nothing)
    nlss = MacroEconometricModels._build_nonlinear_state_space(sol, Z, d, H)

    nx = length(sol.state_indices)
    n_endog = length(spec.economy.compiled.endog)
    n_eps = length(spec.economy.compiled.exog)
    nv = nx + n_eps
    N = 1  # single particle for exact comparison

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, 1, n_eps, N;
                                                         nv=nv, nx=nx, order=2)
    # Initialize to zero state (matching pruning.jl initial conditions)
    fill!(ws.particles_fo, 0.0)
    fill!(ws.particles_so, 0.0)
    fill!(ws.particles, 0.0)

    # Replay same shocks as simulate() above (fresh Xoshiro(99) ⇒ identical first draws)
    T_periods = 5
    e = randn(Random.Xoshiro(99), T_periods, n_eps)

    for t in 1:T_periods
        # Set shocks in workspace
        ws.shocks[:, 1] .= e[t, :]
        MacroEconometricModels._pf_transition_pruned!(ws, nlss)

        # Check that particles match simulate() output (in deviations from SS)
        for (si_idx, si) in enumerate(sol.state_indices)
            ref_val = ref_data[t, si] - sol.steady_state[si]
            @test ws.particles[si, 1] ≈ ref_val atol=1e-10
        end
        for (ci_idx, ci) in enumerate(sol.control_indices)
            ref_val = ref_data[t, ci] - sol.steady_state[ci]
            @test ws.particles[ci, 1] ≈ ref_val atol=1e-10
        end
    end
    end
end

@testset "Nonlinear PF: _pf_resample_pruned!" begin
    nx = 2
    N = 5
    n_endog = 3
    n_obs = 1
    n_shocks = 1
    nv = nx + n_shocks

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, n_obs, n_shocks, N;
                                                         nv=nv, nx=nx, order=2)
    # Set up known particles_fo and particles_so
    ws.particles_fo .= reshape(1.0:Float64(nx * N), nx, N)
    ws.particles_so .= reshape(100.0:Float64(99 + nx * N), nx, N)

    # Ancestors: all pick particle 3
    ws.ancestors .= 3

    MacroEconometricModels._pf_resample_pruned!(ws, N, nx, 2)

    # After resampling, all columns of particles_fo and particles_so should equal column 3
    for k in 1:N
        @test ws.particles_fo[:, k] == ws.particles_fo[:, 1]  # all same
    end
    # Verify they came from the original column 3
    expected_fo = Float64[(3 - 1) * nx + i for i in 1:nx] .+ 1.0 .- 1.0
    # Original column 3: indices (2*nx+1):(3*nx) in the 1:nx*N range
    for i in 1:nx
        @test ws.particles_fo[i, 1] ≈ Float64((3 - 1) * nx + i)
    end
end

@testset "Nonlinear bootstrap PF: finite log-likelihood (order 2)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod60 begin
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
    sol = solve(spec; method=:perturbation, order=2)

    # Generate data
    data_sim = simulate(sol, 50; rng=Random.Xoshiro(1))
    data = Matrix{Float64}(data_sim')  # n_obs x T_obs

    # Bootstrap PF needs nonzero measurement error (T042 default is zero ME);
    # [0.01] reproduces the former 1e-4·I default.
    Z, d, H = MacroEconometricModels._build_observation_equation(spec, [:y], [0.01])
    nlss = MacroEconometricModels._build_nonlinear_state_space(sol, Z, d, H)

    nx = length(sol.state_indices)
    n_endog = length(spec.economy.compiled.endog)
    n_eps = length(spec.economy.compiled.exog)
    nv = nx + n_eps
    N = 200

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, 1, n_eps, N;
                                                         nv=nv, nx=nx, order=2)
    ll = MacroEconometricModels._bootstrap_particle_filter!(ws, nlss, data, 50;
                                                              rng=Random.Xoshiro(42))

    # T159: kept — the > −1e6 no-divergence bound below guards the likelihood.
    @test isfinite(ll)
    @test ll > -1e6  # not absurdly large negative
    end
end

@testset "Nonlinear CSMC: finite log-likelihood (order 2)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod61 begin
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
    sol = solve(spec; method=:perturbation, order=2)

    T_obs = 30
    data_sim = simulate(sol, T_obs; rng=Random.Xoshiro(1))
    data = Matrix{Float64}(data_sim')

    # Bootstrap PF/CSMC need nonzero measurement error (T042 default is zero ME).
    Z, d, H = MacroEconometricModels._build_observation_equation(spec, [:y], [0.01])
    nlss = MacroEconometricModels._build_nonlinear_state_space(sol, Z, d, H)

    nx = length(sol.state_indices)
    n_endog = length(spec.economy.compiled.endog)
    n_eps = length(spec.economy.compiled.exog)
    nv = nx + n_eps
    N = 100

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, 1, n_eps, N;
                                                         nv=nv, nx=nx, order=2, T_obs=T_obs)
    # Initialize reference trajectory via a bootstrap PF run
    ll1 = MacroEconometricModels._bootstrap_particle_filter!(ws, nlss, data, T_obs;
                                                               store_trajectory=true,
                                                               rng=Random.Xoshiro(10))
    @test isfinite(ll1)
    @test ll1 > -1e6  # T159: same no-divergence bound as ll2 below

    # Now run CSMC using the stored reference trajectory
    ll2 = MacroEconometricModels._conditional_smc!(ws, nlss, data, T_obs;
                                                      rng=Random.Xoshiro(20))
    # T159: kept — the > −1e6 no-divergence bound below guards the likelihood.
    @test isfinite(ll2)
    @test ll2 > -1e6
    end
end

@testset "Nonlinear PF vs Kalman: order 1 comparison" begin
    _suppress_warnings() do
    # For a linear (order=1) model, the nonlinear PF should give similar results
    # to the exact Kalman filter (within Monte Carlo noise)
    rng = Random.Xoshiro(42)
    spec = @model BayesMod62 begin
        @parameters ρ = 0.9 σ = 0.1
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

    # Solve both ways
    sol_lin = solve(spec; method=:gensys)
    sol_pert = solve(spec; method=:perturbation, order=1)

    T_obs = 50
    data_sim = simulate(sol_lin, T_obs; rng=Random.Xoshiro(1))
    data = Matrix{Float64}(data_sim')

    # Kalman log-likelihood. Bootstrap PF needs nonzero measurement error (T042 default
    # is zero ME); use the same H for both so the PF-vs-Kalman comparison is fair.
    Z, d, H = MacroEconometricModels._build_observation_equation(spec, [:y], [0.01])
    ss = MacroEconometricModels._build_state_space(sol_lin, Z, d, H)
    ll_kalman = MacroEconometricModels._kalman_loglikelihood(ss, data)

    # Nonlinear PF log-likelihood (should approximate Kalman)
    nlss = MacroEconometricModels._build_nonlinear_state_space(sol_pert, Z, d, H)
    nx = length(sol_pert.state_indices)
    n_endog = length(spec.economy.compiled.endog)
    n_eps = length(spec.economy.compiled.exog)
    nv = nx + n_eps
    N = 2000  # many particles for accuracy

    # Average over multiple runs for stability
    ll_pf_runs = Float64[]
    for seed in 1:5
        ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_endog, 1, n_eps, N;
                                                             nv=nv, nx=nx, order=1)
        ll = MacroEconometricModels._bootstrap_particle_filter!(ws, nlss, data, T_obs;
                                                                   rng=Random.Xoshiro(seed))
        push!(ll_pf_runs, ll)
    end
    ll_pf_mean = mean(ll_pf_runs)

    # PF should approximate Kalman — within 10% relative error
    # T159: kept — the 10% PF-vs-Kalman agreement below guards both likelihoods.
    @test isfinite(ll_kalman)
    @test isfinite(ll_pf_mean)
    rel_error = abs(ll_pf_mean - ll_kalman) / abs(ll_kalman)
    @test rel_error < 0.1
    end
end

@testset "Kalman guard: PerturbationSolution order >= 2 returns -Inf" begin
    _suppress_warnings() do
    spec = @model BayesMod63 begin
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

    # Generate data
    sol = solve(spec; method=:gensys)
    data_sim = simulate(sol, 20; rng=Random.Xoshiro(1))
    data = Matrix{Float64}(data_sim')

    # Build Kalman likelihood function with perturbation solver (order=2)
    ll_fn = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], data, [:y], nothing, :perturbation, (order=2,))
    ll = ll_fn([0.9])

    # Should return -Inf since Kalman can't handle order >= 2
    @test ll == -Inf
    end
end

@testset "_build_solution_at_theta dispatches on PerturbationSolution" begin
    _suppress_warnings() do
    spec = @model BayesMod64 begin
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

    # Linear solver → DSGEStateSpace
    sol_lin, ss_lin = MacroEconometricModels._build_solution_at_theta(
        spec, [:ρ], [0.9], [:y], nothing, :gensys, NamedTuple())
    @test sol_lin isa MacroEconometricModels.DSGESolution
    @test ss_lin isa MacroEconometricModels.DSGEStateSpace

    # Perturbation solver → NonlinearStateSpace
    sol_pert, ss_pert = MacroEconometricModels._build_solution_at_theta(
        spec, [:ρ], [0.9], [:y], nothing, :perturbation, (order=2,))
    @test sol_pert isa MacroEconometricModels.PerturbationSolution
    @test ss_pert isa MacroEconometricModels.NonlinearStateSpace
    end
end

# =====================================================================
# 4. pruning.jl — uncovered paths
# =====================================================================

@testset "pruning: simulate order 3 with pruned dynamics" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=3)
        @test sol.order == 3

        sim = simulate(sol, 30; rng=Random.Xoshiro(9001))
        @test all(isfinite, sim)
        @test maximum(abs, sim) < 10  # T159: stationary pruned sim on unit shocks (observed 3.44)
        @test size(sim, 1) == 30
    end
end

@testset "pruning: simulate order 3 with explicit shock_draws" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=3)

        n_eps = nshocks(sol)
        shocks = randn(Random.Xoshiro(9002), 40, n_eps)
        sim = simulate(sol, 40; shock_draws=shocks)
        @test all(isfinite, sim)
        @test maximum(abs, sim) < 10  # T159: stationary pruned sim (observed 3.69)
        @test size(sim, 1) == 40
    end
end

@testset "pruning: simulate order 2 with antithetic=true" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=2)

        sim = simulate(sol, 40; antithetic=true, rng=Random.Xoshiro(9003))
        @test all(isfinite, sim)
        @test maximum(abs, sim) < 10  # T159: stationary pruned sim (observed 4.05)
        @test size(sim, 1) == 40
    end
end

@testset "pruning: simulate order 3 with antithetic=true" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=3)

        sim = simulate(sol, 40; antithetic=true, rng=Random.Xoshiro(9004))
        @test all(isfinite, sim)
        @test maximum(abs, sim) < 10  # T159: stationary pruned sim (observed 2.12)
        @test size(sim, 1) == 40
    end
end

@testset "pruning: irf analytical for perturbation solution" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=2)

        irf_result = irf(sol, 15; irf_type=:analytical)
        @test size(irf_result.values, 1) == 15
        @test all(isfinite, irf_result.values)
        # T159: unit e-shock ⇒ c jumps 1 (forward solution), k = c on impact with k(-1) = 0 (observed bit-exact).
        @test irf_result.values[1, :, :] ≈ [1.0; 1.0;;]
    end
end

@testset "pruning: irf GIRF for order 3" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=3)

        irf_result = irf(sol, 8; irf_type=:girf, n_draws=10)
        @test size(irf_result.values, 1) == 8
        @test all(isfinite, irf_result.values)
        @test maximum(abs, irf_result.values) < 10  # T159: 10-draw MC GIRF on a linear model (observed max 1.0); blowup guard
    end
end

@testset "pruning: fevd for order 3" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=3)

        f = fevd(sol, 10)
        @test size(f.proportions, 3) == 10
        # Proportions at each horizon should sum to ~1
        for h in 1:10
            for i in 1:size(f.proportions, 1)
                total = sum(f.proportions[i, :, h])
                @test total ≈ 1.0 atol=1e-10
            end
        end
    end
end

@testset "pruning: analytical_moments order 2 GMM format" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=2)

        # GMM format: closed-form augmented Lyapunov
        m = analytical_moments(sol; format=:gmm, lags=2)
        @test length(m) > 0
        @test all(isfinite, m)
        # T159: c is white noise (forward solution), k ≈ AR(1) in c (observed [0,0,1,1,5.263,0,4.737,0,4.263]).
        @test m[1:2] == [0.0, 0.0]
        @test m[3] ≈ 1.0  # E[c²] = σ²
        @test m[4] ≈ 1.0  # E[c·k] = E[c²] (c ⊥ past)
        @test m[5] ≈ 1 / (1 - 0.9^2) rtol = 1e-10
        @test m[6] == 0.0 && m[8] == 0.0  # c has no autocovariance
        @test m[7] ≈ 0.9 * m[5] rtol = 1e-10
        @test m[9] ≈ 0.9 * m[7] rtol = 1e-10
    end
end

@testset "pruning: analytical_moments order 3 GMM format" begin
    _suppress_warnings() do
        spec = @model testdsgebayescoverage9 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = perturbation_solver(spec; order=3)

        m = analytical_moments(sol; format=:gmm, lags=1)
        @test length(m) > 0
        @test all(isfinite, m)
        # T159: order-3 = order-1 on a linear model; AR(1) closed form (observed [0, 5.263157894736843, 4.736842105263158]).
        @test m[1] == 0.0
        @test m[2] ≈ 1 / (1 - 0.9^2) rtol = 1e-12
        @test m[3] ≈ 0.9 * m[2] rtol = 1e-12
    end
end

@testset "pruning: _extract_xx_block and _extract_xxx_block" begin
    nx = 2
    nv = 3
    nrows = 2

    # xx block
    Mvv = randn(Random.Xoshiro(9010), nrows, nv * nv)
    Mxx = M._extract_xx_block(Mvv, nx, nv)
    @test size(Mxx) == (nrows, nx * nx)
    for a in 1:nx, b in 1:nx
        col_vv = (a - 1) * nv + b
        col_xx = (a - 1) * nx + b
        @test Mxx[:, col_xx] ≈ Mvv[:, col_vv]
    end

    # xxx block
    Mvvv = randn(Random.Xoshiro(9011), nrows, nv^3)
    Mxxx = M._extract_xxx_block(Mvvv, nx, nv)
    @test size(Mxxx) == (nrows, nx^3)
    for a in 1:nx, b in 1:nx, c in 1:nx
        col_vvv = ((a - 1) * nv + b - 1) * nv + c
        col_xxx = ((a - 1) * nx + b - 1) * nx + c
        @test Mxxx[:, col_xxx] ≈ Mvvv[:, col_vvv]
    end
end

@testset "pruning: _innovation_variance_2nd" begin
    rng = Random.Xoshiro(9012)
    nx = 2
    n_eps = 1
    hx_state = [0.5 0.1; 0.0 0.3]
    eta_x = [0.4; 0.3][:, :]
    Var_xf = M._dlyap_doubling(hx_state, eta_x * eta_x')

    Var_inov = M._innovation_variance_2nd(hx_state, eta_x, Var_xf, nx, n_eps)

    nz = 2 * nx + nx^2
    @test size(Var_inov) == (nz, nz)
    @test all(isfinite, Var_inov)
    # Should be symmetric
    @test norm(Var_inov - Var_inov') < 1e-10
    @test minimum(eigvals(Symmetric(Var_inov))) >= -1e-10  # T159: innovation variance ⇒ PSD up to fp (observed min -1.4e-17)
end

@testset "pruning: _dlyap_doubling convergence" begin
    A = [0.8 0.1; 0.0 0.5]
    B = [1.0 0.2; 0.2 1.0]

    Sigma = M._dlyap_doubling(A, B)
    @test size(Sigma) == (2, 2)
    # Verify: Sigma = A * Sigma * A' + B
    @test norm(Sigma - (A * Sigma * A' + B)) < 1e-8

    # Errors
    @test_throws ArgumentError M._dlyap_doubling(randn(Random.Xoshiro(1441), 2, 3), B)
    @test_throws ArgumentError M._dlyap_doubling(A, randn(Random.Xoshiro(1442), 3, 3))
end

end
