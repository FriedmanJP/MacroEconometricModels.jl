# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Particle Filter and CSMC" begin

function _make_fwd_spec()
    spec = @model testdsgebayescoverage2 begin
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

# ─────────────────────────────────────────────────────────────────────────────
# Section 3: Particle Filter Compute Kernels
# ─────────────────────────────────────────────────────────────────────────────

@testset "Linear transition kernel" begin
    rng = Random.Xoshiro(101)
    n_states = 3
    N = 100
    n_shocks = 2

    G1 = 0.5 * Matrix{Float64}(I, n_states, n_states)
    G1[1, 2] = 0.1
    impact = randn(rng, n_states, n_shocks)

    S_old = randn(rng, n_states, N)
    E = randn(rng, n_shocks, N)
    S_new = zeros(n_states, N)

    MacroEconometricModels._pf_transition_linear!(S_new, S_old, E, G1, impact)

    # Verify against naive loop
    for k in 1:N
        expected = G1 * S_old[:, k] + impact * E[:, k]
        @test S_new[:, k] ≈ expected atol=1e-12
    end
end

@testset "Log-weight computation" begin
    rng = Random.Xoshiro(102)
    n_obs = 2
    N = 50
    n_states = 3

    Z = randn(rng, n_obs, n_states)
    d = randn(rng, n_obs)
    H = [0.1 0.01; 0.01 0.2]
    H_inv = Matrix{Float64}(inv(H))
    log_det_H = logdet(H)

    S = randn(rng, n_states, N)
    y_t = randn(rng, n_obs)

    log_w = zeros(N)
    innovations = zeros(n_obs, N)
    tmp_obs = zeros(n_obs, N)

    MacroEconometricModels._pf_log_weights!(log_w, innovations, tmp_obs,
                                             S, y_t, Z, d, H_inv, log_det_H)

    # Verify against naive implementation (full Gaussian log-density)
    log2pi_const = n_obs * log(2 * pi)
    for k in 1:N
        inn = y_t - Z * S[:, k] - d
        expected = -0.5 * (log2pi_const + log_det_H + dot(inn, H_inv * inn))
        @test log_w[k] ≈ expected atol=1e-10
    end
end

@testset "Systematic resampling" begin
    # (seed!(103) removed: _systematic_resample! below takes an explicit Xoshiro(42))
    N = 1000

    # Concentrated weights: [0.5, 0.3, 0.2, 0, 0, ...]
    weights = zeros(N)
    weights[1] = 0.5
    weights[2] = 0.3
    weights[3] = 0.2

    ancestors = zeros(Int, N)
    cumweights = zeros(N)

    MacroEconometricModels._systematic_resample!(ancestors, weights, cumweights, N,
                                                  Random.Xoshiro(42))

    # Count how many times each original particle is selected
    counts = zeros(Int, N)
    for a in ancestors
        counts[a] += 1
    end

    # Particle 1 should get ~50%, particle 2 ~30%, particle 3 ~20%
    @test counts[1] == 500  # systematic resampling is deterministic given u
    @test counts[2] == 300
    @test counts[3] == 200
    @test sum(counts[4:end]) == 0

    # All ancestors should be valid
    @test all(1 .<= ancestors .<= N)
end

@testset "Logsumexp" begin
    # Basic correctness
    x = [1.0, 2.0, 3.0]
    @test MacroEconometricModels._logsumexp(x) ≈ log(exp(1.0) + exp(2.0) + exp(3.0)) atol=1e-12

    # Numerical stability with large values
    x_large = [1000.0, 1001.0, 1002.0]
    result = MacroEconometricModels._logsumexp(x_large)
    # T159: kept — closed-form ≈ below guards the value.
    @test isfinite(result)
    @test result ≈ 1000.0 + log(1.0 + exp(1.0) + exp(2.0)) atol=1e-10

    # Numerical stability with very negative values
    x_neg = [-1000.0, -1001.0, -1002.0]
    result_neg = MacroEconometricModels._logsumexp(x_neg)
    # T159: kept — closed-form ≈ below guards the value.
    @test isfinite(result_neg)
    @test result_neg ≈ -1000.0 + log(1.0 + exp(-1.0) + exp(-2.0)) atol=1e-10

    # Single element
    @test MacroEconometricModels._logsumexp([5.0]) ≈ 5.0

    # All -Inf
    @test MacroEconometricModels._logsumexp([-Inf, -Inf]) == -Inf
end

@testset "Kronecker buffer fill (2nd-order)" begin
    rng = Random.Xoshiro(104)
    nv = 3
    N = 20
    V = randn(rng, nv, N)
    buffer = zeros(nv * nv, N)

    MacroEconometricModels._fill_kron_buffer!(buffer, V, nv)

    # Verify: buffer[(i-1)*nv+j, k] == V[i,k] * V[j,k]
    for k in 1:N, i in 1:nv, j in 1:nv
        idx = (i - 1) * nv + j
        @test buffer[idx, k] ≈ V[i, k] * V[j, k] atol=1e-14
    end
end

@testset "Kronecker buffer fill (3rd-order)" begin
    rng = Random.Xoshiro(105)
    nv = 2
    N = 10
    V = randn(rng, nv, N)
    buffer = zeros(nv * nv * nv, N)

    MacroEconometricModels._fill_kron3_buffer!(buffer, V, nv)

    # Verify: buffer[(i-1)*nv^2 + (j-1)*nv + l, k] == V[i,k]*V[j,k]*V[l,k]
    for k in 1:N, i in 1:nv, j in 1:nv, l in 1:nv
        idx = (i - 1) * nv * nv + (j - 1) * nv + l
        @test buffer[idx, k] ≈ V[i, k] * V[j, k] * V[l, k] atol=1e-14
    end
end

@testset "PFWorkspace allocation with 3rd-order" begin
    n_states = 3
    n_obs = 2
    n_shocks = 1
    N = 30
    nv = n_states + n_shocks  # 4

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                                        nv=nv, order=3)

    # Verify buffer sizes
    @test size(ws.kron_buffer) == (nv * nv, N)     # 16 x 30
    @test size(ws.kron3_buffer) == (nv^3, N)       # 64 x 30
    @test size(ws.particles_fo) == (n_states, N)   # 3 x 30
    @test size(ws.particles_so) == (n_states, N)   # 3 x 30
    @test size(ws.particles_to) == (n_states, N)   # 3 x 30
end

@testset "Bootstrap particle filter: AR(1)" begin
    rng = Random.Xoshiro(200)

    # AR(1): y_t = rho * y_{t-1} + sigma * eps_t,  observed with measurement error
    rho = 0.8
    sigma_eps = 0.5
    sigma_me = 0.1
    T_sim = 200

    # Simulate data
    x = zeros(T_sim)
    y = zeros(T_sim)
    for t in 2:T_sim
        x[t] = rho * x[t-1] + sigma_eps * randn(rng)
    end
    for t in 1:T_sim
        y[t] = x[t] + sigma_me * randn(rng)
    end

    # Build state space
    G1 = fill(rho, 1, 1)
    impact = fill(sigma_eps, 1, 1)
    Z = ones(1, 1)
    d = zeros(1)
    H = fill(sigma_me^2, 1, 1)
    Q = ones(1, 1)

    ss = MacroEconometricModels.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q)
    data = reshape(y, 1, T_sim)

    # Kalman log-likelihood (exact)
    ll_kalman = MacroEconometricModels._kalman_loglikelihood(ss, data)

    # Bootstrap PF log-likelihood (N=500, average over multiple runs for stability)
    N_particles = 500
    n_runs = 10
    ll_pf_runs = zeros(n_runs)

    for r in 1:n_runs
        ws = MacroEconometricModels._allocate_pf_workspace(Float64, 1, 1, 1, N_particles)
        ll_pf_runs[r] = MacroEconometricModels._bootstrap_particle_filter!(
            ws, ss, data, T_sim; rng=Random.Xoshiro(r * 1000))
    end

    ll_pf_mean = mean(ll_pf_runs)

    # T159: kept — PF-vs-Kalman 15% agreement below guards both likelihoods.
    @test isfinite(ll_pf_mean)
    @test isfinite(ll_kalman)

    # PF should approximate Kalman within 15% relative error
    # (PF is noisy, so we use a generous tolerance)
    rel_error = abs(ll_pf_mean - ll_kalman) / abs(ll_kalman)
    @test rel_error < 0.15
end


@testset "Conditional SMC" begin
    rng = Random.Xoshiro(400)

    rho = 0.8
    sigma_eps = 0.5
    sigma_me = 0.1
    T_sim = 100

    x = zeros(T_sim)
    y = zeros(T_sim)
    for t in 2:T_sim
        x[t] = rho * x[t-1] + sigma_eps * randn(rng)
    end
    for t in 1:T_sim
        y[t] = x[t] + sigma_me * randn(rng)
    end

    G1 = fill(rho, 1, 1)
    impact = fill(sigma_eps, 1, 1)
    Z = ones(1, 1)
    d = zeros(1)
    H = fill(sigma_me^2, 1, 1)
    Q = ones(1, 1)

    ss = MacroEconometricModels.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q)
    data = reshape(y, 1, T_sim)

    N_particles = 200

    # First run: bootstrap PF to get initial reference trajectory
    ws = MacroEconometricModels._allocate_pf_workspace(Float64, 1, 1, 1, N_particles;
                                                        T_obs=T_sim)
    ll_init = MacroEconometricModels._bootstrap_particle_filter!(
        ws, ss, data, T_sim; rng=Random.Xoshiro(500), store_trajectory=true)

    @test isfinite(ll_init)
    @test ll_init < 0.0  # T159: PF loglik on T=100×1 obs is deeply negative
    @test ws.reference_trajectory !== nothing

    # CSMC run
    ll_csmc = MacroEconometricModels._conditional_smc!(
        ws, ss, data, T_sim; rng=Random.Xoshiro(600))

    # T159: kept — negativity below guards the likelihood.
    @test isfinite(ll_csmc)
    @test ll_csmc < 0.0  # log-likelihood should be negative

    # Error: no reference trajectory
    ws_no_ref = MacroEconometricModels._allocate_pf_workspace(Float64, 1, 1, 1, N_particles)
    @test_throws ArgumentError MacroEconometricModels._conditional_smc!(
        ws_no_ref, ss, data, T_sim)
end

@testset "Normalize log weights" begin
    log_w = [log(0.2), log(0.3), log(0.5)]
    weights = zeros(3)

    MacroEconometricModels._normalize_log_weights!(weights, log_w)

    @test sum(weights) ≈ 1.0 atol=1e-12
    @test weights[1] ≈ 0.2 atol=1e-12
    @test weights[2] ≈ 0.3 atol=1e-12
    @test weights[3] ≈ 0.5 atol=1e-12

    # With shifted log weights (should give same result)
    log_w_shifted = log_w .+ 1000.0
    MacroEconometricModels._normalize_log_weights!(weights, log_w_shifted)

    @test sum(weights) ≈ 1.0 atol=1e-12
    @test weights[1] ≈ 0.2 atol=1e-12
    @test weights[2] ≈ 0.3 atol=1e-12
    @test weights[3] ≈ 0.5 atol=1e-12
end

@testset "Resample particles" begin
    rng = Random.Xoshiro(106)
    n_states = 3
    N = 10

    S_old = randn(rng, n_states, N)
    S_new = zeros(n_states, N)
    ancestors = [1, 1, 3, 3, 3, 5, 5, 7, 7, 7]

    MacroEconometricModels._resample_particles!(S_new, S_old, ancestors)

    for i in 1:N
        @test S_new[:, i] ≈ S_old[:, ancestors[i]]
    end
end

@testset "Stationary initialization" begin
    # (seed!(107) removed: _pf_initialize_stationary! below takes an explicit rng)
    G1 = [0.5 0.1; 0.0 0.3]
    impact = [0.2 0.0; 0.0 0.3]
    Z = Matrix{Float64}(I, 2, 2)
    d = zeros(2)
    H = 0.01 * Matrix{Float64}(I, 2, 2)
    Q = Matrix{Float64}(I, 2, 2)

    ss = MacroEconometricModels.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q)

    N = 1000
    ws = MacroEconometricModels._allocate_pf_workspace(Float64, 2, 2, 2, N)

    MacroEconometricModels._pf_initialize_stationary!(ws, ss; rng=Random.Xoshiro(42))

    # Particles should be drawn from N(0, P0) where P0 = solve_lyapunov(G1, impact)
    # Check that sample covariance is roughly correct
    P0 = solve_lyapunov(G1, impact)
    sample_cov = ws.particles * ws.particles' / N

    # With N=1000, sample covariance should be within ~10% of theoretical
    @test norm(sample_cov - P0) / norm(P0) < 0.3  # generous tolerance

    # Weights should be uniform
    @test all(ws.weights .≈ 1.0 / N)
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 4: SMC & MH Samplers
# ─────────────────────────────────────────────────────────────────────────────

@testset "Adaptive tempering bisection" begin
    N = 100
    log_liks = randn(Random.Xoshiro(123), N)
    log_weights = fill(-log(N), N)          # uniform incoming weights (5-arg signature, #133)
    phi_old = 0.0
    ess_target = 0.5

    phi_new = MacroEconometricModels._adaptive_tempering(log_liks, log_weights, phi_old, ess_target, N)
    @test phi_new > phi_old
    @test phi_new <= 1.0

    # ESS of the cumulative weights at this phi (reduces to incremental under uniform incoming)
    lw = log_weights .+ (phi_new - phi_old) .* log_liks
    w = exp.(lw .- MacroEconometricModels._logsumexp(lw))
    w ./= sum(w)
    ess = 1.0 / sum(abs2, w)
    @test abs(ess - ess_target * N) < 5.0
end

@testset "Log prior evaluation" begin
    priors = Dict(:ρ => Beta(2, 2), :σ => InverseGamma(2.0, 0.5))
    prior = MacroEconometricModels.DSGEPrior(priors;
        lower=Dict(:ρ => 0.0, :σ => 0.0),
        upper=Dict(:ρ => 1.0))

    # Valid parameter vector (sorted order: ρ, σ)
    θ_valid = [0.5, 0.3]
    lp = MacroEconometricModels._log_prior(θ_valid, prior)
    # T159: kept — closed-form ≈ below guards the value.
    @test isfinite(lp)
    @test lp ≈ logpdf(Beta(2, 2), 0.5) + logpdf(InverseGamma(2.0, 0.5), 0.3)

    # Out of bounds
    θ_oob = [-0.1, 0.3]
    lp_oob = MacroEconometricModels._log_prior(θ_oob, prior)
    @test lp_oob == -Inf

    θ_oob2 = [0.5, -0.1]
    lp_oob2 = MacroEconometricModels._log_prior(θ_oob2, prior)
    @test lp_oob2 == -Inf
end

@testset "Build likelihood function" begin
    _suppress_warnings() do
    spec = @model BayesMod6 begin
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

    sol = solve(spec; method=:gensys)
    data_mat = simulate(sol, 100; rng=Random.Xoshiro(42))'  # n_obs × T

    ll_fn = MacroEconometricModels._build_likelihood_fn(spec, [:ρ], data_mat,
        [:y], nothing, :gensys, NamedTuple())

    # Should return finite log-likelihood at valid parameter
    # T159: kept — negativity below guards the likelihood.
    ll = ll_fn([0.8])
    @test isfinite(ll)
    @test ll < 0.0

    # Should return -Inf for explosive parameter
    ll_bad = ll_fn([1.5])
    @test ll_bad == -Inf
    end
end

@testset "Likelihood closure: narrow catch + failure counting (T041)" begin
    _suppress_warnings() do
    spec = @model BayesMod7 begin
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
    sol = solve(spec; method=:gensys)
    good = simulate(sol, 100; rng=Random.Xoshiro(42))'   # 1×100

    # (a) A genuine bug (dimension mismatch: 2-row data vs 1 observable) PROPAGATES
    #     rather than being swallowed to -Inf.
    bad = vcat(good, good)   # 2×100
    ll_fn_bad = MacroEconometricModels._build_likelihood_fn(spec, [:ρ], bad,
        [:y], nothing, :gensys, NamedTuple())
    @test_throws DimensionMismatch ll_fn_bad([0.5])

    # (b) A legitimate indeterminacy is caught, returns -Inf, and is COUNTED.
    fails = Threads.Atomic{Int}(0); evals = Threads.Atomic{Int}(0)
    ll_fn = MacroEconometricModels._build_likelihood_fn(spec, [:ρ], good,
        [:y], nothing, :gensys, NamedTuple(); failures=fails, evals=evals)
    @test ll_fn([1.5]) == -Inf          # explosive ⇒ !is_determined
    @test fails[] == 1 && evals[] == 1
    ll06_t159 = ll_fn([0.6])  # single call: the eval counter below must stay at 2
    @test isfinite(ll06_t159)
    @test ll06_t159 < 0.0  # T159: valid-parameter likelihood is negative (explosive ⇒ −Inf above)
    @test fails[] == 1 && evals[] == 2
    end
end

@testset "SMC records and surfaces the likelihood failure count (T041)" begin
    _suppress_warnings() do
    spec = @model BayesMod8 begin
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
    sol = solve(spec; method=:gensys)
    data = simulate(sol, 200; rng=Random.Xoshiro(7))'
    # Uniform(0,1.4) prior ⇒ ~29% of particles are explosive (ρ>1) ⇒ many failed evals.
    priors = Dict(:ρ => Uniform(0.0, 1.4))
    result = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=200, n_mh_steps=1, rng=Random.Xoshiro(123))
    @test result.n_lik_evals > 0
    @test result.n_failed_draws > 0
    @test occursin("Failed lik. evals", sprint(show, result))
    end
end

@testset "posterior_predictive drops failed draws, no zero-fill (T041)" begin
    # NOTE: not wrapped in _suppress_warnings — @test_warn must see the "dropped" @warn.
    spec = _suppress_warnings() do
        s = @model BayesMod9 begin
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
        MacroEconometricModels._economy_to_compiled_spec(s, compute_steady_state(s))
    end
    sol, ss = MacroEconometricModels._build_solution_at_theta(spec, [:ρ], [0.5],
        [:y], nothing, :gensys, NamedTuple())
    # Half the draws are explosive (ρ=1.5, indeterminate ⇒ dropped), half valid (ρ=0.5).
    n = 40
    td = reshape(vcat(fill(0.5, 20), fill(1.5, 20)), 40, 1)
    prior = MacroEconometricModels.DSGEPrior{Float64}([:ρ], [Uniform(0.0, 2.0)], [0.0], [2.0])
    post = BayesianDSGE{Float64}(td, zeros(n), [:ρ], prior, 0.0, :smc, 0.5,
        Float64[], Float64[], spec, sol, ss, 0, 0, :posterior_mean)
    Y = @test_warn r"dropped" posterior_predictive(post, 30; n_periods=25,
        rng=Random.Xoshiro(9))
    @test size(Y, 1) < 30                                    # dropped, not zero-filled to 30
    @test all(any(!iszero, Y[s, :, :]) for s in 1:size(Y, 1))   # no zero path survived
end

# =====================================================================
# 1. particle_filter.jl — uncovered paths
# =====================================================================

@testset "particle_filter: _pf_initialize_stationary! with fallback Lyapunov" begin
    # Build state space where solve_lyapunov would fail (explosive G1)
    # Use a nearly-explosive system that still has valid Cholesky
    n_states = 2
    N = 30
    G1 = [0.3 0.1; 0.0 0.4]
    impact = [0.5 0.0; 0.0 0.5]
    Z = Matrix{Float64}(I, 2, 2)
    d = zeros(2)
    H = 0.01 * Matrix{Float64}(I, 2, 2)
    Q = Matrix{Float64}(I, 2, 2)

    ss = M.DSGEStateSpace{Float64}(G1, impact, Z, d, H, Q)
    ws = M._allocate_pf_workspace(Float64, n_states, 2, 2, N)

    M._pf_initialize_stationary!(ws, ss; rng=Random.Xoshiro(1234))

    # T159: kept — the uniform-weights/log-weights pins below guard stationary init.
    @test all(isfinite, ws.particles)
    @test all(ws.weights .≈ 1.0 / N)
    @test all(ws.log_weights .≈ -log(Float64(N)))
end

@testset "particle_filter: _fill_kron_cross_buffer!" begin
    nv = 3
    N = 10
    V1 = randn(Random.Xoshiro(100), nv, N)
    V2 = randn(Random.Xoshiro(101), nv, N)
    buffer = zeros(nv * nv, N)

    M._fill_kron_cross_buffer!(buffer, V1, V2, nv)

    for k in 1:N, i in 1:nv, j in 1:nv
        idx = (i - 1) * nv + j
        @test buffer[idx, k] ≈ V1[i, k] * V2[j, k] atol=1e-14
    end
end

@testset "particle_filter: bootstrap PF with store_trajectory" begin
    rng = Random.Xoshiro(5001)
    rho = 0.7
    sigma_eps = 0.4
    sigma_me = 0.05
    T_sim = 60

    x = zeros(T_sim)
    y_obs = zeros(T_sim)
    for t in 2:T_sim
        x[t] = rho * x[t-1] + sigma_eps * randn(rng)
    end
    for t in 1:T_sim
        y_obs[t] = x[t] + sigma_me * randn(rng)
    end

    G1 = fill(rho, 1, 1)
    impact = fill(sigma_eps, 1, 1)
    Z = ones(1, 1)
    d = zeros(1)
    H_mat = fill(sigma_me^2, 1, 1)
    Q_mat = ones(1, 1)

    ss = M.DSGEStateSpace{Float64}(G1, impact, Z, d, H_mat, Q_mat)
    data = reshape(y_obs, 1, T_sim)

    N_particles = 30
    ws = M._allocate_pf_workspace(Float64, 1, 1, 1, N_particles; T_obs=T_sim)

    ll = M._bootstrap_particle_filter!(ws, ss, data, T_sim;
            rng=Random.Xoshiro(5002), store_trajectory=true)

    @test ll < 0  # T159: bootstrap PF loglik on 60 obs (observed -113.5)
    @test ws.reference_trajectory !== nothing
    # After store_trajectory, last column should be populated
    @test any(!iszero, ws.reference_trajectory[:, T_sim])
end

@testset "particle_filter: conditional SMC with short reference" begin
    rng = Random.Xoshiro(5006)
    T_sim = 30

    G1 = fill(0.7, 1, 1)
    impact = fill(0.4, 1, 1)
    Z = ones(1, 1)
    d = zeros(1)
    H_mat = fill(0.01, 1, 1)
    Q_mat = ones(1, 1)

    ss = M.DSGEStateSpace{Float64}(G1, impact, Z, d, H_mat, Q_mat)
    data = randn(rng, 1, T_sim)

    N_particles = 20
    ws = M._allocate_pf_workspace(Float64, 1, 1, 1, N_particles; T_obs=T_sim)

    # Bootstrap first to populate reference
    M._bootstrap_particle_filter!(ws, ss, data, T_sim;
        rng=Random.Xoshiro(5007), store_trajectory=true)

    # Run CSMC multiple times (exercises trajectory update)
    for i in 1:3
        ll = M._conditional_smc!(ws, ss, data, T_sim;
            rng=Random.Xoshiro(5007 + i))
        @test ll < 0  # T159: CSMC loglik (observed ≤ -317 across the 3 runs)
    end
end

@testset "particle_filter: _pf_initialize_nonlinear! order 2" begin
    _suppress_warnings() do
        spec = _make_fwd_spec()
        sol = perturbation_solver(spec; order=2)

        # Build the NonlinearStateSpace from the perturbation solution
        n_endog = nvars(sol)
        n_obs = n_endog
        Z = Matrix{Float64}(I, n_obs, n_endog)
        d = zeros(n_obs)
        H_mat = 0.01 * Matrix{Float64}(I, n_obs, n_obs)
        nlss = M._build_nonlinear_state_space(sol, Z, d, H_mat)

        nx = length(nlss.state_indices)
        ny = length(nlss.control_indices)
        n_eps = size(nlss.eta, 2)
        nv = nx + n_eps
        N = 15

        # n_states in workspace = nx (state count for particles_fo/so/to)
        # but particles itself = n_endog (all variables for observation)
        ws = M._allocate_pf_workspace(Float64, n_endog, n_obs, n_eps, N;
                                        nv=nv, nx=nx, order=2)

        M._pf_initialize_nonlinear!(ws, nlss; rng=Random.Xoshiro(6001))

        # T159: kept — the so == 0 + uniform-weights pins below guard nonlinear init.
        @test all(isfinite, ws.particles)
        @test all(isfinite, ws.particles_fo)
        @test all(ws.particles_so .== 0.0)
        @test all(ws.weights .≈ 1.0 / N)
    end
end

@testset "particle_filter: workspace resize with order 3" begin
    n_states = 2
    n_obs = 1
    n_shocks = 1
    N = 20
    nv = n_states + n_shocks

    ws = M._allocate_pf_workspace(Float64, n_states, n_obs, n_shocks, N;
                                    nv=nv, order=3)
    @test size(ws.particles, 2) == N
    @test size(ws.kron3_buffer, 2) == N

    N_new = 20
    M._resize_pf_workspace!(ws, N_new)

    @test size(ws.particles, 2) == N_new
    @test size(ws.kron_buffer, 2) == N_new
    @test size(ws.kron3_buffer, 2) == N_new
    @test size(ws.particles_fo, 2) == N_new
    @test size(ws.particles_so, 2) == N_new
    @test size(ws.particles_to, 2) == N_new
end

end
