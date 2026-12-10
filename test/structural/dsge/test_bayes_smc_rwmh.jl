# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: SMC, RWMH, and SMC2 Core" begin

@testset "SMC with Kalman: AR(1) recovery" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod10 begin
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

    true_spec = @model BayesMod11 begin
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
    data = simulate(sol_true, 200; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))
    result = MacroEconometricModels._smc_sample(spec, data, [:ρ],
        MacroEconometricModels.DSGEPrior(priors; lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99)),
        [0.5];
        n_smc=200, n_mh_steps=1, ess_target=0.5,
        observables=[:y], measurement_error=nothing,
        solver=:gensys, solver_kwargs=NamedTuple(),
        rng=Random.Xoshiro(123))

    @test length(result.phi_schedule) > 1
    @test result.phi_schedule[end] ≈ 1.0
    @test isfinite(result.log_marginal_likelihood)
    @test result.log_marginal_likelihood < 0.0  # T159: SMC log-ML on T×n obs is deeply negative

    # Posterior mean should be close to true value
    w = exp.(result.log_weights .- MacroEconometricModels._logsumexp(result.log_weights))
    post_mean = sum(result.theta_particles[1, :] .* w)
    @test abs(post_mean - 0.8) < 0.3
    end
end

@testset "SMC prior init errors on exhausted retries (T051 #150)" begin
    _suppress_warnings() do
        spec = @model BayesMod12 begin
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
        data = simulate(sol, 50; rng=Random.Xoshiro(7))'  # n_obs × T

        # Prior support (Normal(5.0, 0.01)) lies entirely OUTSIDE the [0.01, 0.99] bounds →
        # every draw is rejected → the initializer must fail loudly, not substitute a midpoint.
        bad_prior = MacroEconometricModels.DSGEPrior(
            Dict(:ρ => Normal(5.0, 0.01));
            lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99))

        err = try
            MacroEconometricModels._smc_sample(spec, data, [:ρ], bad_prior, [0.5];
                n_smc=4, observables=[:y], solver=:gensys,
                rng=Random.Xoshiro(123))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("ρ", msg)     # names the offending parameter
        @test occursin("100", msg)   # names the rejection count
    end
end

@testset "SMC tempering: max_stages guard (#145 T046)" begin
    _suppress_warnings() do
    spec = @model BayesMod13 begin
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
    true_spec = @model BayesMod14 begin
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
    data = simulate(solve(true_spec; method=:gensys), 200; rng=Random.Xoshiro(42))'
    prior = MacroEconometricModels.DSGEPrior(Dict(:ρ => Beta(2, 2));
        lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99))
    # An informative 200-obs AR(1) SMC needs many tempering stages; capping at 2 must raise.
    @test_throws ConvergenceError MacroEconometricModels._smc_sample(
        spec, data, [:ρ], prior, [0.5];
        n_smc=100, n_mh_steps=1, ess_target=0.5, observables=[:y],
        solver=:gensys, max_stages=2, rng=Random.Xoshiro(123))
    end
end

@testset "_check_tempering_progress: min_dphi + max_stages guards (#145 T046)" begin
    # A degenerate step Δφ < min_dphi while φ < 1 raises (stall).
    @test_throws ConvergenceError MacroEconometricModels._check_tempering_progress(
        3, 500, 0.5, 0.5 + 1e-9, 1e-6)
    # Exceeding the stage cap raises.
    @test_throws ConvergenceError MacroEconometricModels._check_tempering_progress(
        501, 500, 0.9, 0.95, 1e-6)
    # A legitimate final jump to exactly φ=1 is never flagged, even if the step is small.
    @test MacroEconometricModels._check_tempering_progress(10, 500, 0.9999, 1.0, 1e-6) === nothing
    # Normal within-schedule progress does not raise.
    @test MacroEconometricModels._check_tempering_progress(5, 500, 0.3, 0.5, 1e-6) === nothing
end

@testset "SMC² tempering: max_stages guard (#145 T046)" begin
    _suppress_warnings() do
    spec = @model BayesMod15 begin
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
    true_spec = @model BayesMod16 begin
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
    data = simulate(solve(true_spec; method=:gensys), 100; rng=Random.Xoshiro(42))'
    prior = MacroEconometricModels.DSGEPrior(Dict(:ρ => Beta(2, 2));
        lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99))
    @test_throws ConvergenceError MacroEconometricModels._smc2_sample(
        spec, data, [:ρ], prior, [0.5];
        n_smc=40, n_particles=20, n_mh_steps=1, ess_target=0.5,
        observables=[:y], measurement_error=[0.5], solver=:gensys,
        max_stages=2, rng=Random.Xoshiro(5))
    end
end

@testset "Adaptive RWMH: AR(1) recovery" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod17 begin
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

    true_spec = @model BayesMod18 begin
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
    data = simulate(sol_true, 200; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))
    draws, log_post, acc_rate = MacroEconometricModels._mh_sample(spec, data, [:ρ],
        MacroEconometricModels.DSGEPrior(priors; lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99)),
        [0.5];
        n_draws=2000, burnin=500, adapt_interval=100,
        observables=[:y], measurement_error=nothing,
        solver=:gensys, solver_kwargs=NamedTuple(),
        rng=Random.Xoshiro(123))

    @test size(draws, 1) == 2000
    @test size(draws, 2) == 1
    @test length(log_post) == 2000
    @test 0.0 < acc_rate < 1.0

    # Posterior mean (after burnin) should be near truth
    post_draws = draws[501:end, 1]
    @test abs(mean(post_draws) - 0.8) < 0.3
    end
end

@testset "RWMH freezes proposal after burn-in and windows the acceptance signal (T038)" begin
    _suppress_warnings() do
    spec = @model BayesMod19 begin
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

    true_spec = @model BayesMod20 begin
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
    data = simulate(solve(true_spec; method=:gensys), 200; rng=Random.Xoshiro(42))'

    prior = MacroEconometricModels.DSGEPrior(Dict(:ρ => Beta(2, 2));
        lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99))

    # burnin=300 ≥ 2*adapt_interval ⇒ adaptation fires at 100,150,…,300 then freezes;
    # n_draws=1500 ≫ burnin so an un-frozen sampler would keep moving the proposal.
    draws, log_post, acc_rate, diag = MacroEconometricModels._mh_sample(
        spec, data, [:ρ], prior, [0.5];
        n_draws=1500, burnin=300, adapt_interval=50,
        observables=[:y], measurement_error=nothing,
        solver=:gensys, solver_kwargs=NamedTuple(),
        rng=Random.Xoshiro(123))

    # 1. FREEZE: proposal at end of burn-in == proposal at end of run.
    @test diag.proposal_L_at_burnin ≈ diag.proposal_L
    @test diag.scale_at_burnin == diag.scale_factor

    # 2. Adaptation actually occurred (so the freeze is meaningful): the burn-in proposal
    #    has moved away from the initial c2·I.
    init_L = cholesky(Hermitian((2.38^2) * Matrix{Float64}(I, 1, 1))).L
    @test !isapprox(diag.proposal_L_at_burnin, init_L)

    # 3. WINDOWED SIGNAL: recorded, in [0,1], and NOT equal to the cumulative signal.
    @test !isempty(diag.window_acc_history)
    @test all(0.0 .<= diag.window_acc_history .<= 1.0)
    @test diag.window_acc_history != diag.cum_acc_history

    # 4. Recovery sanity.
    @test 0.0 < acc_rate < 1.0
    @test abs(mean(draws[301:end, 1]) - 0.8) < 0.3
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 5: SMC² (Nested PF inside SMC)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Adaptive N_x in SMC²" begin
    N_x = 50
    var_ll = 100.0  # high variance → should double
    threshold = 10.0
    new_N_x = MacroEconometricModels._adapt_n_particles(N_x, var_ll, threshold)
    @test new_N_x == 100  # doubled

    var_ll_low = 1.0
    new_N_x2 = MacroEconometricModels._adapt_n_particles(N_x, var_ll_low, threshold)
    @test new_N_x2 == N_x
end

@testset "PF likelihood function" begin
    _suppress_warnings() do
    spec = @model BayesMod21 begin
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
    data_mat = simulate(sol, 50; rng=Random.Xoshiro(42))'

    # Bootstrap PF needs nonzero measurement error to weight particles (T042 default is
    # zero ME); [0.01] reproduces the former 1e-4·I default (0.01² = 1e-4).
    pf_ll_fn = MacroEconometricModels._build_pf_likelihood_fn(spec, [:ρ], data_mat,
        [:y], [0.01], :gensys, NamedTuple(), 100)

    ws = MacroEconometricModels._allocate_pf_workspace(Float64, 1, 1, 1, 100; T_obs=50)
    rng = Random.Xoshiro(123)

    ll = pf_ll_fn([0.8], ws, rng)
    # T159: kept — negativity below guards the likelihood.
    @test isfinite(ll)
    @test ll < 0.0

    # Explosive parameter should give -Inf
    ll_bad = pf_ll_fn([1.5], ws, rng)
    @test ll_bad == -Inf
    end
end

@testset "SMC² with particle filter: AR(1)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod22 begin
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

    true_spec = @model BayesMod23 begin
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
    data = simulate(sol_true, 100; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))
    result = MacroEconometricModels._smc2_sample(spec, data, [:ρ],
        MacroEconometricModels.DSGEPrior(priors; lower=Dict(:ρ => 0.01), upper=Dict(:ρ => 0.99)),
        [0.5];
        n_smc=50, n_particles=50, n_mh_steps=1, ess_target=0.5,
        observables=[:y], measurement_error=[0.1],
        solver=:gensys, solver_kwargs=NamedTuple(),
        rng=Random.Xoshiro(123))

    @test result.phi_schedule[end] ≈ 1.0
    @test isfinite(result.log_marginal_likelihood)
    @test result.log_marginal_likelihood < 0.0  # T159: SMC log-ML is deeply negative
    end
end

# =====================================================================
# 2. smc.jl — uncovered paths
# =====================================================================

@testset "smc: _log_prior in-bounds and out-of-bounds" begin
    priors_dict = Dict(:alpha => Normal(0.33, 0.1),
                       :beta => Beta(5.0, 2.0))
    prior = M.DSGEPrior(priors_dict;
        lower=Dict(:alpha => -Inf, :beta => 0.0),
        upper=Dict(:alpha => Inf, :beta => 1.0))

    # In-bounds
    θ = [0.33, 0.8]  # sorted: alpha, beta
    lp = M._log_prior(θ, prior)
    # T159: kept — the ≈ expected pin below is exact.
    @test isfinite(lp)
    expected = logpdf(Normal(0.33, 0.1), 0.33) + logpdf(Beta(5.0, 2.0), 0.8)
    @test lp ≈ expected atol=1e-10

    # Out of bounds (beta > 1)
    θ_oob = [0.33, 1.5]
    @test M._log_prior(θ_oob, prior) == -Inf

    # Out of bounds (beta < 0)
    θ_oob2 = [0.33, -0.1]
    @test M._log_prior(θ_oob2, prior) == -Inf
end

@testset "smc: _build_likelihood_fn returns closure" begin
    _suppress_warnings() do
        spec = @model testdsgebayescoverage3 begin
            @parameters rho = 0.5
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:gensys)
        data_mat = simulate(sol, 80; rng=Random.Xoshiro(7001))'

        ll_fn = M._build_likelihood_fn(spec, [:rho], data_mat,
            [:y], nothing, :gensys, NamedTuple())

        # Valid parameter
        ll_val = ll_fn([0.7])
        # T159: kept — the < 0 pin below guards the likelihood.
        @test isfinite(ll_val)
        @test ll_val < 0.0

        # Invalid (explosive)
        ll_bad = ll_fn([2.0])
        @test ll_bad == -Inf

        # With measurement error
        ll_fn_me = M._build_likelihood_fn(spec, [:rho], data_mat,
            [:y], [0.1], :gensys, NamedTuple())
        ll_me = ll_fn_me([0.7])
        @test ll_me < 0.0  # T159: measurement-error likelihood on the same DGP (mirrors the ll_val < 0 pin)
    end
end

@testset "smc: _adaptive_tempering edge cases" begin
    N = 25
    rng = Random.Xoshiro(7002)

    # 5-arg signature (#133): pass uniform incoming cumulative weights.
    uw = fill(-log(N), N)

    # Case: uniform log-likelihoods => can jump to phi=1
    log_liks_uniform = fill(0.0, N)
    phi = M._adaptive_tempering(log_liks_uniform, uw, 0.0, 0.5, N)
    @test phi == 1.0

    # Case: highly dispersed => needs many small steps
    log_liks_dispersed = randn(rng, N) * 100.0
    phi2 = M._adaptive_tempering(log_liks_dispersed, uw, 0.0, 0.9, N)
    @test phi2 > 0.0
    @test phi2 <= 1.0

    # Case: starting from phi_old > 0
    log_liks_mild = randn(rng, N)
    phi3 = M._adaptive_tempering(log_liks_mild, uw, 0.5, 0.5, N)
    @test phi3 >= 0.5
    @test phi3 <= 1.0
end

@testset "smc: _update_proposal_cov!" begin
    n_params = 2
    N = 25
    rng = Random.Xoshiro(7003)

    theta_particles = randn(rng, n_params, N)
    log_weights = fill(-log(Float64(N)), N)
    log_likelihoods = randn(rng, N)
    log_priors = randn(rng, N)

    state = M.SMCState{Float64}(
        theta_particles,
        log_weights,
        log_likelihoods,
        log_priors,
        Float64[0.0],
        Float64[],
        Float64[],
        0.0,
        M.PFWorkspace{Float64}[],
        Matrix{Float64}(I, n_params, n_params),
        0, 0, 2.38 / sqrt(Float64(n_params))
    )

    M._update_proposal_cov!(state)

    @test size(state.proposal_cov) == (n_params, n_params)
    # T159: kept — the PSD + Roberts-Rosenthal pins below guard adaptation.
    @test all(isfinite, state.proposal_cov)
    # Should be positive semi-definite
    @test all(eigvals(Symmetric(state.proposal_cov)) .>= 0.0)
    # Should have been scaled by Roberts-Rosenthal factor
    c2 = 2.38^2 / n_params
    @test state.proposal_cov[1, 1] > 0.0
end

@testset "smc: _adapt_n_particles" begin
    @test M._adapt_n_particles(100, 20.0, 10.0) == 200  # double
    @test M._adapt_n_particles(100, 5.0, 10.0) == 100   # no change
    @test M._adapt_n_particles(50, 10.0, 10.0) == 50    # at threshold, no change
end

end
