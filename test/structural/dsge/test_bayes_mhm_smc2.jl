# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Posterior Summary, MHM, and SMC2 Internals" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 7: Posterior Analysis
# ─────────────────────────────────────────────────────────────────────────────

@testset "posterior_summary" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod33 begin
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
    sim_data = simulate(sol, 200; rng=rng)

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=100, rng=Random.Xoshiro(1))

    ps = posterior_summary(result)
    @test haskey(ps, :ρ)
    @test haskey(ps[:ρ], :mean)
    @test haskey(ps[:ρ], :median)
    @test haskey(ps[:ρ], :std)
    @test haskey(ps[:ρ], :ci_lower)
    @test haskey(ps[:ρ], :ci_upper)
    @test ps[:ρ][:ci_lower] < ps[:ρ][:mean] < ps[:ρ][:ci_upper]
    end
end

@testset "posterior_summary: quantiles equal Statistics.quantile (#144)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod34 begin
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
    sim_data = simulate(solve(spec; method=:gensys), 200; rng=rng)
    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=300, rng=Random.Xoshiro(1))

    ps = posterior_summary(result)
    d = result.theta_draws[:, 1]
    # Reported median/CI bounds are interpolated Statistics.quantile of the (unweighted,
    # post-terminal-resample) draws — the old order-statistic indexing did not match.
    @test ps[:ρ][:median]   ≈ quantile(d, 0.5)
    @test ps[:ρ][:ci_lower] ≈ quantile(d, 0.16)
    @test ps[:ρ][:ci_upper] ≈ quantile(d, 0.84)
    ps95 = posterior_summary(result; conf_level=0.95)
    @test ps95[:ρ][:ci_lower] ≈ quantile(d, 0.025)
    @test ps95[:ρ][:ci_upper] ≈ quantile(d, 0.975)
    end
end

@testset "marginal_likelihood" begin
    _suppress_warnings() do
    spec = @model BayesMod35 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 100; rng=Random.Xoshiro(42))

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=100, rng=Random.Xoshiro(1))

    ml = marginal_likelihood(result)
    # T159: kept — negativity below guards the marginal likelihood.
    @test isfinite(ml)
    @test ml < 0
    end
end

@testset "bayes_factor" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod36 begin
        @parameters ρ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    sim_data = simulate(sol, 100; rng=rng)

    priors = Dict(:ρ => Beta(2, 2))
    r1 = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=100, rng=Random.Xoshiro(1))
    r2 = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=100, rng=Random.Xoshiro(2))

    bf = bayes_factor(r1, r2)
    @test isfinite(bf)
    @test abs(bf) < 2.0  # T159: same model+data ⇒ log-BF is pure cross-seed MC noise (observed −0.48)
    end
end

# ── E-04 / #130: RWMH marginal likelihood = Geweke (1999) modified harmonic mean ──

@testset "_geweke_mhm: recovers analytic Gaussian marginal likelihood" begin
    # If the posterior is exactly N(μ, Σ) and the kernel is c·N(θ;μ,Σ), then the
    # marginal likelihood (integral of the kernel) equals c, so log ML = log c.
    # The MHM estimator applied to draws from N(μ,Σ) must recover log c — this is
    # the precise, deterministic check that the estimator (not just "some finite
    # number") is correct.
    rng = Random.Xoshiro(20260708)
    μ = [0.5, -0.3]
    Σ = [0.04 0.01; 0.01 0.09]
    mvn = MvNormal(μ, Σ)
    S = 20_000
    draws = Matrix(rand(rng, mvn, S)')          # S×d
    log_c = -50.0
    kernel = [log_c + logpdf(mvn, draws[s, :]) for s in 1:S]

    est = MacroEconometricModels._geweke_mhm(draws, kernel)
    # T159: kept — the ≈ log_c pin below guards the estimator.
    @test isfinite(est)
    @test isapprox(est, log_c; atol=0.3)         # observed ≈ -49.99

    # Truncation fraction p should not materially move the estimate (Geweke's point).
    est_p9 = MacroEconometricModels._geweke_mhm(draws, kernel; p=0.9)
    est_p1 = MacroEconometricModels._geweke_mhm(draws, kernel; p=0.1)
    @test isapprox(est_p9, log_c; atol=0.4)
    @test isapprox(est_p1, log_c; atol=0.4)
end

@testset "_geweke_mhm: short-chain / degenerate guards return NaN" begin
    _suppress_warnings() do
        # S < 10·d → NaN, not a silently wrong number.
        short = randn(Random.Xoshiro(1), 5, 2)
        @test isnan(MacroEconometricModels._geweke_mhm(short, fill(-1.0, 5)))
        # No finite kernel value → NaN.
        big = randn(Random.Xoshiro(2), 100, 1)
        @test isnan(MacroEconometricModels._geweke_mhm(big, fill(-Inf, 100)))
    end
end

@testset "marginal_likelihood: :mh MHM agrees with :smc (not max log posterior)" begin
    _suppress_warnings() do
    spec = @model BayesMod37 begin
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
    true_spec = @model BayesMod38 begin
        @parameters ρ = 0.8 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sol_true = solve(true_spec; method=:gensys)
    sim_data = simulate(sol_true, 200; rng=Random.Xoshiro(2024))

    priors = Dict(:ρ => Beta(2, 2))
    r_smc = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=400, rng=Random.Xoshiro(11))
    r_mh = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:rwmh,
        observables=[:y], n_draws=6000, burnin=2000, rng=Random.Xoshiro(12))

    ml_smc = marginal_likelihood(r_smc)
    ml_mh  = marginal_likelihood(r_mh)
    # T159: kept — Occam bound + SMC↔MHM agreement below guard both estimates.
    @test isfinite(ml_smc)
    @test isfinite(ml_mh)
    # Regression against the old behaviour: the estimator is a genuine evidence
    # estimate strictly below the max log posterior kernel (the peaked-posterior
    # Occam factor), NOT `maximum(log_posterior)` (≈ -128.4 here) as before.
    @test ml_mh < maximum(r_mh.log_posterior)
    # SMC (tempering path) and MHM estimate the same log marginal likelihood and
    # agree within a documented Monte Carlo tolerance: the observed gap is ≈ 0.5
    # (within SMC's own ≈ 0.5 cross-seed spread); the old max-log-posterior would
    # miss by ≈ 2.5 and fail this bound.
    @test isapprox(ml_smc, ml_mh; atol=2.0)
    end
end

# ── E-08 / #131: SMC marginal-likelihood increment under non-uniform weights ──

@testset "SMC log marginal likelihood: ratio increment (resample-invariant)" begin
    # The per-stage ML increment must be logsumexp(lw+inc)−logsumexp(lw), the
    # weighted-average tempering factor, NOT logsumexp(inc)−log N (valid only when
    # incoming weights are uniform). A low ess_target takes few, large tempering
    # steps that leave many stages *un*-resampled (non-uniform incoming weights),
    # while a high ess_target resamples almost every stage. Both configurations
    # estimate the *same* marginal likelihood, so their log-ML must agree within
    # Monte Carlo error. Pre-fix (uniform form) the two configs disagreed by ≈0.36;
    # the ratio form brings them to ≈0.05 (well inside MC noise).
    _suppress_warnings() do
    spec = @model BayesMod39 begin
        @parameters ρ = 0.5 σ = 1.0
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
    true_spec = @model BayesMod40 begin
        @parameters ρ = 0.7 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sol_true = solve(true_spec; method=:gensys)
    sim_data = simulate(sol_true, 150; rng=Random.Xoshiro(99))
    priors = Dict(:ρ => Beta(2, 2), :σ => Gamma(2, 0.5))

    run_cfg(ess) = [marginal_likelihood(estimate_dsge_bayes(spec, sim_data, [0.5, 1.0];
                        priors=priors, method=:smc, observables=[:y], n_draws=400,
                        ess_target=ess, rng=Random.Xoshiro(sd)))
                    for sd in 1:6]

    ml_lo = run_cfg(0.50)   # few, large steps → non-resampled stages
    ml_hi = run_cfg(0.90)   # many, small steps → resamples ≈ every stage
    # T159: kept — negativity + resample-invariance below guard the ML vectors.
    @test all(isfinite, ml_lo)
    @test all(isfinite, ml_hi)
    @test all(<(0), ml_lo)
    # Resample-invariance of the marginal-likelihood estimate. Documented MC
    # tolerance 0.3; the pre-fix uniform form biased ml_lo by ≈0.36 and fails this.
    @test isapprox(sum(ml_lo)/6, sum(ml_hi)/6; atol=0.3)
    end
end

# ── E-10 / #133: adaptive tempering targets ESS of the CUMULATIVE weights ──

@testset "_adaptive_tempering: ESS on cumulative weights (no overshoot)" begin
    lse = MacroEconometricModels._logsumexp
    N = 300
    rng = Random.Xoshiro(7)
    log_liks = 1.5 .* randn(rng, N)
    log_weights = 0.7 .* randn(rng, N)      # non-uniform incoming cumulative weights
    phi_old = 0.3
    ess_target = 0.5

    ess_cum(phi) = (lw = log_weights .+ (phi - phi_old) .* log_liks;
                    w = exp.(lw .- lse(lw)); 1.0 / sum(abs2, w))
    ess_inc(phi) = (inc = (phi - phi_old) .* log_liks;
                    w = exp.(inc .- lse(inc)); 1.0 / sum(abs2, w))

    # Valid bracket: cumulative ESS starts above target and drops below it by φ=1.
    @test ess_cum(phi_old) > ess_target * N
    @test ess_cum(1.0) < ess_target * N

    phi_new = MacroEconometricModels._adaptive_tempering(
        log_liks, log_weights, phi_old, ess_target, N)
    @test phi_old < phi_new <= 1.0
    # Realized ESS on the CUMULATIVE weights hits the target (bisection tol ≈1 in ESS units).
    @test isapprox(ess_cum(phi_new), ess_target * N; atol=2.0)
    # The uniform-base (incremental-only) ESS at this φ is materially different — the old
    # computation would have chosen a different φ and overshot the cumulative ESS target.
    @test abs(ess_inc(phi_new) - ess_cum(phi_new)) > 5.0
end

# ── E-09 / #132: terminal resample → stored SMC draws are equal-weighted ──

@testset "_terminal_resample!: unweighted quantiles match weighted pre-resample set" begin
    lse = MacroEconometricModels._logsumexp
    np, Np = 2, 500
    rng = Random.Xoshiro(11)
    theta = randn(rng, np, Np); theta[1, :] .+= 3.0
    lw0 = 1.2 .* randn(rng, Np)              # deliberately non-uniform terminal weights
    state = MacroEconometricModels.SMCState{Float64}(
        copy(theta), copy(lw0), randn(rng, Np), randn(rng, Np),
        Float64[0.0, 1.0], Float64[], Float64[], 0.0,
        MacroEconometricModels.PFWorkspace{Float64}[], Matrix{Float64}(I, np, np),
        0, 0, 2.38 / sqrt(Float64(np)))

    # weighted median of param 1 on the pre-resample particle set
    w = exp.(lw0 .- lse(lw0))
    perm = sortperm(theta[1, :]); cw = cumsum(w[perm]); cw ./= cw[end]
    wq50_before = theta[1, perm][findfirst(>=(0.5), cw)]

    did = MacroEconometricModels._terminal_resample!(state, Np, Random.Xoshiro(123))
    @test did                                                    # non-uniform → resampled
    weights_after = exp.(state.log_weights .- lse(state.log_weights))
    @test all(≈(1 / Np), weights_after)                          # stored weights uniform
    # plain (unweighted) median of resampled draws ≈ weighted median of the original set
    @test isapprox(quantile(state.theta_particles[1, :], 0.5), wq50_before; atol=0.3)

    # No-op when weights are already uniform (e.g. the final stage resampled) — no double resample.
    state_u = MacroEconometricModels.SMCState{Float64}(
        copy(theta), fill(-log(Float64(Np)), Np), zeros(Np), zeros(Np),
        Float64[0.0, 1.0], Float64[], Float64[], 0.0,
        MacroEconometricModels.PFWorkspace{Float64}[], Matrix{Float64}(I, np, np),
        0, 0, 2.38 / sqrt(Float64(np)))
    @test MacroEconometricModels._terminal_resample!(state_u, Np, Random.Xoshiro(1)) == false
end

# ── E-06 / #134: SMC² PMMH mutation (chunked workspaces, unconditional PF) ──

@testset "_chunk_ranges: contiguous non-overlapping partition of 1:N" begin
    _cr = MacroEconometricModels._chunk_ranges
    # Even/uneven splits cover exactly 1:N with no overlap, no threadid() aliasing.
    for (N, k) in ((100, 4), (101, 4), (7, 3), (10, 1), (5, 5))
        rgs = _cr(N, k)
        @test length(rgs) == k
        @test reduce(vcat, collect.(rgs)) == collect(1:N)   # covers 1:N in order, once each
        @test maximum(length.(rgs)) - minimum(length.(rgs)) <= 1   # near-equal
    end
    # N < k → trailing chunks are empty (no phantom particles)
    rgs = _cr(3, 8)
    @test length(rgs) == 8
    @test count(!isempty, rgs) == 3
    @test reduce(vcat, collect.(rgs)) == collect(1:3)
end

@testset "SMC² PMMH recovers the Kalman posterior (linear model)" begin
    # On a linear model the bootstrap PF is a noisy estimator of the exact Kalman
    # likelihood, so the redesigned PMMH SMC² kernel must recover the same posterior
    # as :smc (exact Kalman). Verifies the mutation targets the correct distribution.
    _suppress_warnings() do
    spec = @model BayesMod41 begin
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
    true_spec = @model BayesMod42 begin
        @parameters ρ = 0.7 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sol_true = solve(true_spec; method=:gensys)
    sim_data = simulate(sol_true, 120; rng=Random.Xoshiro(2026))
    priors = Dict(:ρ => Beta(2, 2))
    merr = [0.1]

    r_smc = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=300, measurement_error=merr,
        rng=Random.Xoshiro(1))
    # n_particles=400 puts the bootstrap PF log-likelihood variance in the Doucet et al. (2015)
    # optimal band (Var ≈ 1.6 vs ≈ 4.9 at 200), keeping cross-seed SD ≈ 0.007 across Julia 1.10/1.13.
    r_smc2 = estimate_dsge_bayes(spec, sim_data, [0.5]; priors=priors, method=:smc2,
        observables=[:y], n_draws=200, n_particles=400, n_mh_steps=2,
        measurement_error=merr, solver=:gensys,
        rng=Random.Xoshiro(101))

    ρ_smc = mean(r_smc.theta_draws[:, 1])
    ρ_smc2 = mean(r_smc2.theta_draws[:, 1])
    # Both recover the true ρ region (data posterior ≈ 0.69, well away from prior mean 0.5).
    @test ρ_smc2 > 0.6
    # SMC² PMMH agrees with the exact-Kalman SMC reference within MC error (observed ≈ 0.002).
    @test isapprox(ρ_smc2, ρ_smc; atol=0.05)
    end
end

# ── E-11 / #135: SMC² N_x adaptation on estimator variance + exchange step ──

@testset "_pf_estimator_variance: estimator noise, not posterior spread (#135)" begin
    _suppress_warnings() do
    spec = @model BayesMod43 begin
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
    true_spec = @model BayesMod44 begin
        @parameters ρ = 0.7 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sol_true = solve(true_spec; method=:gensys)
    sim = simulate(sol_true, 80; rng=Random.Xoshiro(7))
    data = Matrix(reshape(sim[:, 1], 1, :))          # n_obs × T_obs
    T_obs = size(data, 2)
    merr = [0.4]
    n_states = length(spec.economy.compiled.endog); n_shocks = length(spec.economy.compiled.exog)
    mkpool(N_x, k=1) = [MacroEconometricModels._allocate_pf_workspace(
        Float64, n_states, 1, n_shocks, N_x; T_obs=T_obs) for _ in 1:k]

    # A DIFFUSE θ-population: ρ ranges widely, so the likelihood level varies a lot
    # across particles ⇒ var(ll across θ) is large (this is what the OLD trigger fired on).
    diffuse = reshape(collect(range(0.2, 0.9; length=40)), 1, 40)
    rng = Random.Xoshiro(123)

    est400 = MacroEconometricModels._pf_estimator_variance(
        spec, [:ρ], diffuse, [:y], merr, :gensys, NamedTuple(), mkpool(400),
        data, T_obs, rng; n_probe=10, n_rep=3)
    est50 = MacroEconometricModels._pf_estimator_variance(
        spec, [:ρ], diffuse, [:y], merr, :gensys, NamedTuple(), mkpool(50),
        data, T_obs, rng; n_probe=10, n_rep=3)

    # var(ll across θ) — the OLD (wrong) trigger quantity — on the same diffuse set.
    ws = mkpool(400)[1]; lls = Float64[]
    for i in 1:size(diffuse, 2)
        rr = Random.Xoshiro(hash((:av, i)))
        ll = MacroEconometricModels._solve_and_run_pf(
            spec, [:ρ], diffuse[:, i], [:y], merr, :gensys, NamedTuple(),
            ws, data, T_obs, rr)
        isfinite(ll) && push!(lls, ll)
    end
    var_across = var(lls)

    @test var_across > 10                 # OLD trigger (threshold 10) would double N_x here
    @test est400 < 3                      # NEW estimator-variance trigger does NOT (Chopin ≈1–3)
    @test est50 > est400                  # estimator variance falls with more inner particles
    # Decision: on this diffuse-but-well-estimated posterior, N_x stays put (no spurious doubling).
    @test MacroEconometricModels._adapt_n_particles(400, est400, 3.0) == 400
    end
end

@testset "_exchange_step!: recomputes all θ-likelihoods at the new N_x (#135)" begin
    _suppress_warnings() do
    spec = @model BayesMod45 begin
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
    true_spec = @model BayesMod46 begin
        @parameters ρ = 0.7 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sim = simulate(solve(true_spec; method=:gensys), 60; rng=Random.Xoshiro(3))
    data = Matrix(reshape(sim[:, 1], 1, :)); T_obs = size(data, 2)
    merr = [0.4]; N = 20; N_x = 200
    n_states = length(spec.economy.compiled.endog); n_shocks = length(spec.economy.compiled.exog)
    npool = max(Threads.nthreads(), 1)
    pool = [MacroEconometricModels._allocate_pf_workspace(
        Float64, n_states, 1, n_shocks, N_x; T_obs=T_obs) for _ in 1:npool]

    thetas = reshape(collect(range(0.55, 0.85; length=N)), 1, N)
    SENTINEL = -1.0e5
    state = MacroEconometricModels.SMCState{Float64}(
        copy(thetas), fill(-log(Float64(N)), N),
        fill(SENTINEL, N), zeros(N),          # stale (old-N_x) sentinel likelihoods
        Float64[0.0, 1.0], Float64[], Float64[], 0.0,
        MacroEconometricModels.PFWorkspace{Float64}[], Matrix{Float64}(I, 1, 1),
        0, 0, 2.38)

    MacroEconometricModels._exchange_step!(
        state, spec, [:ρ], [:y], merr, :gensys, NamedTuple(),
        pool, data, T_obs, Random.Xoshiro(99))

    # T159: kept — the != SENTINEL pin below guards the stale-marker check.
    @test all(isfinite, state.log_likelihoods)          # all recomputed to finite values
    @test all(state.log_likelihoods .!= SENTINEL)       # no stale (old-N_x) estimate remains
    end
end

@testset "SMC² init likelihoods: threaded chunks == serial (#146 #147)" begin
    _suppress_warnings() do
    spec = @model BayesMod47 begin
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
    true_spec = @model BayesMod48 begin
        @parameters ρ = 0.7 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sim = simulate(solve(true_spec; method=:gensys), 60; rng=Random.Xoshiro(3))
    data = Matrix(reshape(sim[:, 1], 1, :)); T_obs = size(data, 2)
    merr = [0.4]; N = 12; N_x = 200
    n_states = length(spec.economy.compiled.endog); n_shocks = length(spec.economy.compiled.exog)
    npool = max(Threads.nthreads(), 1)

    pf_ll_fn = MacroEconometricModels._build_pf_likelihood_fn(spec, [:ρ], data, [:y],
        merr, :gensys, NamedTuple(), N_x)
    thetas = reshape(collect(range(0.55, 0.85; length=N)), 1, N)
    # Fixed per-particle seeds ⇒ threaded and serial must agree exactly.
    seeds = UInt64[hash((j, UInt64(0x5EED))) for j in 1:N]

    # THREADED: chunked helper with one PF workspace per chunk.
    pool = [MacroEconometricModels._allocate_pf_workspace(
        Float64, n_states, 1, n_shocks, N_x; T_obs=T_obs) for _ in 1:npool]
    ll_thr = fill(-Inf, N); sols_thr = Vector{Any}(undef, N); fill!(sols_thr, nothing)
    MacroEconometricModels._smc2_init_likelihoods!(ll_thr, sols_thr, thetas, spec, [:ρ],
        [:y], merr, :gensys, NamedTuple(), pf_ll_fn, pool, data, T_obs, seeds)

    # SERIAL reference: single workspace, same per-particle seeds and closure.
    ws = MacroEconometricModels._allocate_pf_workspace(Float64, n_states, 1, n_shocks, N_x; T_obs=T_obs)
    ll_ser = fill(-Inf, N)
    for j in 1:N
        rr = Random.Xoshiro(seeds[j])
        ll_ser[j] = pf_ll_fn(Vector{Float64}(thetas[:, j]), ws, rr)
    end

    @test ll_thr == ll_ser              # bit-identical, thread-count-independent (#146/#147)
    # T159: kept — bit-identical == above guards threaded determinism.
    @test all(isfinite, ll_thr)
    end
end

end
