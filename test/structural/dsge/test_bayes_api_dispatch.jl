# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Public API Dispatch and Orientation" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 6: Public API — estimate_dsge_bayes
# ─────────────────────────────────────────────────────────────────────────────

@testset "estimate_dsge_bayes: SMC + Kalman" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod24 begin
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

    true_spec = @model BayesMod25 begin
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
    sim_data = simulate(sol_true, 200; rng=rng)

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=200, n_mh_steps=1,
        rng=Random.Xoshiro(123))

    @test result isa BayesianDSGE{Float64}
    @test result.method == :smc
    @test size(result.theta_draws, 2) == 1
    @test length(result.param_names) == 1
    @test result.param_names[1] == :ρ
    @test isfinite(result.log_marginal_likelihood)
    @test result.log_marginal_likelihood < 0.0  # T159: SMC log-ML is deeply negative
    @test 0.0 < result.acceptance_rate <= 1.0
    @test result.phi_schedule[end] ≈ 1.0
    end
end

@testset "estimate_dsge_bayes: MH" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod26 begin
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
        priors=priors, method=:rwmh, observables=[:y],
        n_draws=1000, burnin=200,
        rng=Random.Xoshiro(123))

    @test result isa BayesianDSGE{Float64}
    @test result.method == :rwmh
    # Burn-in is discarded (E-03 / #122): stored posterior draws = n_draws - burnin, with
    # log_posterior sliced consistently. Pre-fix this returned all 1000 draws (burnin no-op).
    @test size(result.theta_draws, 1) == 1000 - 200
    @test length(result.log_posterior) == 1000 - 200

    # keep_burnin=true retains the full chain (smaller run to stay fast)
    result_full = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:rwmh, observables=[:y],
        n_draws=300, burnin=100, keep_burnin=true,
        rng=Random.Xoshiro(7))
    @test size(result_full.theta_draws, 1) == 300
    end
end

@testset "estimate_dsge_bayes: auto data transpose" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod27 begin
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
    sim_data = simulate(sol, 100; rng=rng)  # Returns T × 1

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=100, rng=Random.Xoshiro(1))
    @test result isa BayesianDSGE{Float64}
    end
end

@testset "estimate_dsge_bayes: invalid method" begin
    _suppress_warnings() do
    spec = @model BayesMod28 begin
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
    sim_data = randn(Random.Xoshiro(1422), 1, 100)
    priors = Dict(:ρ => Beta(2, 2))
    @test_throws ArgumentError estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:invalid, observables=[:y])
    end
end

# ── E-12 / H-12 / #136: theta0 as Dict/NamedTuple + length validation ──

@testset "_resolve_theta0: order-independent Dict/NamedTuple + length validation" begin
    _rt = MacroEconometricModels._resolve_theta0
    pnames = [:alpha, :rho, :sigma]                        # sorted prior keys

    # Dict / NamedTuple in scrambled order → values land on the RIGHT parameters.
    @test _rt(Dict(:sigma => 0.3, :alpha => 0.1, :rho => 0.9), pnames, Float64) == [0.1, 0.9, 0.3]
    @test _rt((sigma = 0.3, alpha = 0.1, rho = 0.9), pnames, Float64) == [0.1, 0.9, 0.3]
    # Positional vector (must already be in sorted order) passes through.
    @test _rt([0.1, 0.9, 0.3], pnames, Float64) == [0.1, 0.9, 0.3]
    # Type conversion.
    @test _rt(Dict(:alpha => 0.1, :rho => 0.9, :sigma => 0.3), pnames, Float32) isa Vector{Float32}
    # Wrong-length positional vector → informative ArgumentError (was a late opaque failure).
    @test_throws ArgumentError _rt([0.1, 0.9], pnames, Float64)
    # Dict missing a parameter → ArgumentError.
    @test_throws ArgumentError _rt(Dict(:alpha => 0.1, :rho => 0.9), pnames, Float64)
    # Dict with an unknown parameter → ArgumentError.
    @test_throws ArgumentError _rt(
        Dict(:alpha => 0.1, :rho => 0.9, :sigma => 0.3, :bogus => 0.0), pnames, Float64)
end

@testset "estimate_dsge_bayes: accepts Dict theta0, errors on wrong length (#136)" begin
    _suppress_warnings() do
    spec = @model BayesMod29 begin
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
    sim_data = simulate(sol, 100; rng=Random.Xoshiro(42))
    priors = Dict(:ρ => Beta(2, 2), :σ => InverseGamma(3.0, 1.0))

    # Dict theta0 in scrambled order runs end-to-end (order-independent).
    r = estimate_dsge_bayes(spec, sim_data, Dict(:σ => 0.5, :ρ => 0.5);
        priors=priors, method=:smc, observables=[:y], n_draws=100,
        rng=Random.Xoshiro(1))
    @test r isa BayesianDSGE{Float64}
    # Wrong-length positional vector errors before sampling.
    @test_throws ArgumentError estimate_dsge_bayes(spec, sim_data, [0.5];
        priors=priors, method=:smc, observables=[:y], n_draws=100,
        rng=Random.Xoshiro(1))
    end
end

# ── E-18 / #142: data orientation resolved by matching n_obs (T×n convention) ──

@testset "_orient_data: orientation by n_obs, not by size comparison" begin
    _od = MacroEconometricModels._orient_data
    @test size(_od(reshape(collect(1.0:20), 10, 2), 2, Float64)) == (2, 10)   # T×n → n_obs×T_obs
    @test size(_od(reshape(collect(1.0:20), 2, 10), 2, Float64)) == (2, 10)    # n×T → as-is
    A = randn(Random.Xoshiro(1), 40, 3)
    @test _od(A, 3, Float64) == _od(permutedims(A), 3, Float64)                 # same internal matrix
    # Neither dimension equals n_obs → informative ArgumentError (was a silent best-guess).
    @test_throws ArgumentError _od(randn(Random.Xoshiro(1423), 3, 100), 1, Float64)
end

@testset "estimate_dsge_bayes: T×n and n×T give the same likelihood (#142)" begin
    _suppress_warnings() do
    spec = @model BayesMod30 begin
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
    sim = simulate(solve(spec; method=:gensys), 100; rng=Random.Xoshiro(42))  # 100×1 (T×n)
    priors = Dict(:ρ => Beta(2, 2))

    r_tn = estimate_dsge_bayes(spec, sim, [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=100, rng=Random.Xoshiro(5))
    r_nt = estimate_dsge_bayes(spec, permutedims(sim), [0.5]; priors=priors, method=:smc,
        observables=[:y], n_draws=100, rng=Random.Xoshiro(5))
    @test r_tn.log_marginal_likelihood ≈ r_nt.log_marginal_likelihood
    # A shape where neither dimension equals n_obs errors instead of guessing.
    @test_throws ArgumentError estimate_dsge_bayes(spec, randn(Random.Xoshiro(1424), 3, 100), [0.5];
        priors=priors, method=:smc, observables=[:y], n_draws=50)
    end
end

# ── #136 / #142 parity: posterior_mode & posterior_predictive_check route through
#    the shared _resolve_theta0 / _orient_data helpers (previously positional-only
#    theta0 + the best-guess _orient_bayes_data heuristic) ──

@testset "posterior_mode: Dict/NamedTuple theta0 + n_obs orientation (#136/#142)" begin
    _suppress_warnings() do
    spec = @model BayesMod31 begin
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
    data = simulate(solve(spec; method=:gensys), 120; rng=Random.Xoshiro(7))  # 120×1 (T×n)
    priors = Dict(:ρ => Beta(2, 2), :σ => InverseGamma(3.0, 1.0))

    pm_vec  = estimate_mode(spec, data, [0.5, 0.5]; priors=priors, observables=[:y])
    # Scrambled Dict / NamedTuple land on the right parameters → identical mode.
    pm_dict = estimate_mode(spec, data, Dict(:σ => 0.5, :ρ => 0.5); priors=priors, observables=[:y])
    pm_nt   = estimate_mode(spec, data, (σ = 0.5, ρ = 0.5); priors=priors, observables=[:y])
    @test pm_dict.mode ≈ pm_vec.mode
    @test pm_nt.mode ≈ pm_vec.mode
    # n×T data (row count == n_obs) accepted and gives the same mode as T×n.
    pm_nxt = estimate_mode(spec, permutedims(data), [0.5, 0.5]; priors=priors, observables=[:y])
    @test pm_nxt.mode ≈ pm_vec.mode

    # Wrong-length vector, missing/unknown Dict key, and neither-dim-matches shape all error.
    @test_throws ArgumentError estimate_mode(spec, data, [0.5]; priors=priors, observables=[:y])
    @test_throws ArgumentError estimate_mode(spec, data, Dict(:ρ => 0.5); priors=priors, observables=[:y])
    @test_throws ArgumentError estimate_mode(spec, randn(Random.Xoshiro(1425), 3, 120), [0.5, 0.5];
                                              priors=priors, observables=[:y])
    end
end

@testset "posterior_predictive_check: T×n and n×T data agree, bad shape errors (#142)" begin
    _suppress_warnings() do
    spec = @model BayesMod32 begin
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
    data = simulate(solve(spec; method=:gensys), 120; rng=Random.Xoshiro(7))
    priors = Dict(:ρ => Beta(2, 2), :σ => InverseGamma(3.0, 1.0))
    fit = estimate_dsge_bayes(spec, data, [0.5, 0.5]; priors=priors, method=:smc,
                              observables=[:y], n_draws=80, rng=Random.Xoshiro(3))
    ppc_tn = posterior_predictive_check(fit; data=data, n_draws=40, rng=Random.Xoshiro(1))
    ppc_nt = posterior_predictive_check(fit; data=permutedims(data), n_draws=40,
                                        rng=Random.Xoshiro(1))
    @test ppc_tn.p_values ≈ ppc_nt.p_values
    @test_throws ArgumentError posterior_predictive_check(fit; data=randn(Random.Xoshiro(1426), 3, 120), n_draws=10)
    end
end

# =====================================================================
# 3. bayes_estimation.jl — uncovered paths
# =====================================================================

@testset "bayes_estimation: _infer_prior_bounds" begin
    # Beta
    lo, hi = M._infer_prior_bounds(Beta(2, 2))
    @test lo == 0.0
    @test hi == 1.0

    # InverseGamma
    lo, hi = M._infer_prior_bounds(InverseGamma(2.0, 0.5))
    @test lo == 0.0
    @test hi == Inf

    # Gamma
    lo, hi = M._infer_prior_bounds(Gamma(2.0, 1.0))
    @test lo == 0.0
    @test hi == Inf

    # Normal (unbounded)
    lo, hi = M._infer_prior_bounds(Normal(0.0, 1.0))
    @test lo == -Inf
    @test hi == Inf

    # Uniform (finite bounds)
    lo, hi = M._infer_prior_bounds(Uniform(0.0, 1.0))
    @test lo == 0.0
    @test hi == 1.0

    # Truncated Normal (finite bounds)
    lo, hi = M._infer_prior_bounds(truncated(Normal(0.5, 0.1), 0.0, 1.0))
    @test lo ≈ 0.0
    @test hi ≈ 1.0
end

@testset "bayes_estimation: StatsAPI interface" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(8001)
        spec = @model testdsgebayescoverage4 begin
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
        sim_data = simulate(sol, 100; rng=rng)

        priors = Dict(:rho => Beta(2, 2))
        result = estimate_dsge_bayes(spec, sim_data, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=20, rng=Random.Xoshiro(8002))

        # StatsAPI.coef
        c = StatsAPI.coef(result)
        @test length(c) == 1
        @test isfinite(c[1])
        @test 0 < c[1] < 1  # T159: Beta(2,2) prior support ⇒ posterior mean in (0,1) (exact)

        # StatsAPI.islinear
        @test StatsAPI.islinear(result) == false
    end
end

@testset "bayes_estimation: prior_posterior_table" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(8003)
        spec = @model testdsgebayescoverage5 begin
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
        sim_data = simulate(sol, 100; rng=rng)

        priors = Dict(:rho => Beta(2, 2))
        result = estimate_dsge_bayes(spec, sim_data, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=20, rng=Random.Xoshiro(8004))

        pt = prior_posterior_table(result)
        @test length(pt) == 1
        @test pt[1].param == :rho
        @test pt[1].prior_dist == "Beta"
        @test pt[1].prior_mean ≈ 0.5  # T159: Beta(2,2) mean (exact closed form)
        @test pt[1].prior_std ≈ sqrt(0.05)  # T159: Beta(2,2) std = √(4/80) (exact)
        @test 0 < pt[1].post_mean < 1  # T159: posterior on Beta support (exact)
        @test pt[1].post_std >= 0  # T159: std by construction (exact)
        @test pt[1].ci_lower < pt[1].ci_upper
    end
end

@testset "bayes_estimation: show method" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(8005)
        spec = @model testdsgebayescoverage6 begin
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
        sim_data = simulate(sol, 100; rng=rng)

        priors = Dict(:rho => Beta(2, 2))
        result = estimate_dsge_bayes(spec, sim_data, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=20, rng=Random.Xoshiro(8006))

        io = IOBuffer()
        show(io, result)
        output = String(take!(io))

        @test occursin("Bayesian DSGE Estimation", output)
        @test occursin("Method", output)
        @test occursin("Posterior Summary", output)
        @test occursin("Prior vs Posterior", output)
        @test occursin("Tempering stages", output)
    end
end

@testset "bayes_estimation: estimate_dsge_bayes with :mh (small)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(8007)
        spec = @model testdsgebayescoverage7 begin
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
        sim_data = simulate(sol, 80; rng=rng)

        priors = Dict(:rho => Beta(2, 2))
        result = estimate_dsge_bayes(spec, sim_data, [0.5];
            priors=priors, method=:rwmh, observables=[:y],
            n_draws=80, burnin=20,
            rng=Random.Xoshiro(8008))

        @test result isa BayesianDSGE{Float64}
        @test result.method == :rwmh
        # :mh discards burn-in (T023): stored draws = n_draws - burnin
        @test size(result.theta_draws, 1) == 60
        @test isfinite(result.log_marginal_likelihood)  # T159: kept (accessor identity below is exact)
        @test isempty(result.ess_history)
        @test isempty(result.phi_schedule)

        # marginal_likelihood and bayes_factor
        ml = marginal_likelihood(result)
        @test ml == result.log_marginal_likelihood  # T159: accessor identity (exact, src/dsge/bayes_estimation.jl:1221)

        # posterior_summary
        ps = posterior_summary(result)
        @test haskey(ps, :rho)
        @test ps[:rho][:ci_lower] <= ps[:rho][:mean]
    end
end

@testset "bayes_estimation: data transpose (T_obs x n_obs input)" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(8009)
        spec = @model testdsgebayescoverage8 begin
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
        # T_obs x n_obs format
        sim_data = simulate(sol, 80; rng=rng)
        @test size(sim_data, 1) == 80  # T x 1

        priors = Dict(:rho => Beta(2, 2))
        result = estimate_dsge_bayes(spec, sim_data, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=20, rng=Random.Xoshiro(8010))

        @test result isa BayesianDSGE{Float64}
    end
end

end
