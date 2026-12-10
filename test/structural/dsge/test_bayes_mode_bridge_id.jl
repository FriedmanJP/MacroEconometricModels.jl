# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Mode Finding, Bridge Sampling, Diagnostics, and Identification" begin

# ─────────────────────────────────────────────────────────────────────────────
# Posterior mode + Laplace ML + mode-seeded RWMH proposal (T233 / #332)
# ─────────────────────────────────────────────────────────────────────────────

@testset "posterior_mode: mode finding + Laplace ML (#332)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod82 begin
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

    true_spec = @model BayesMod83 begin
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
    data = simulate(sol_true, 300; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))

    pm = estimate_mode(spec, data, [0.5]; priors=priors, observables=[:y])

    @test pm isa PosteriorMode{Float64}
    @test length(pm.mode) == 1
    @test pm.param_names == [:ρ]
    @test pm.converged
    # Mode recovers the true ρ = 0.8 from T=300 simulated observations
    @test abs(pm.mode[1] - 0.8) < 0.15
    # Hessian/inverse-Hessian are PD scalars here
    @test pm.hessian[1, 1] > 0
    @test pm.inv_hessian[1, 1] > 0
    @test pm.inv_hessian[1, 1] ≈ 1 / pm.hessian[1, 1] rtol=1e-6
    # T159: kept — != pin + mode-maximizer below guard posterior and Laplace ML.
    @test isfinite(pm.log_posterior)
    @test isfinite(pm.log_likelihood)
    @test pm.log_likelihood < 0.0  # T159: mode likelihood on T=300×1 obs is deeply negative
    @test isfinite(pm.laplace_log_ml)
    # Laplace ML must be below the log posterior maximum plus the Gaussian volume
    # term only when det H > 1; sanity: it is finite and differs from log posterior
    @test pm.laplace_log_ml != pm.log_posterior

    # Mode is a maximizer: log posterior at the mode ≥ at nearby points
    ll_fn = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], Matrix{Float64}(data), [:y], nothing, :gensys, NamedTuple())
    prior = MacroEconometricModels._build_bayes_prior(priors)
    lp(θ) = ll_fn([θ]) + MacroEconometricModels._log_prior([θ], prior)
    @test pm.log_posterior ≥ lp(pm.mode[1] + 0.05) - 1e-8
    @test pm.log_posterior ≥ lp(pm.mode[1] - 0.05) - 1e-8

    # transform=false path reaches the same interior mode
    pm2 = estimate_mode(spec, data, [0.5]; priors=priors, observables=[:y],
                         transform=false)
    @test abs(pm2.mode[1] - pm.mode[1]) < 0.02

    # Laplace log-ML agrees with the SMC tempering-path log-ML (documented
    # tolerance: 1.0 nat on this 1-parameter linear-Gaussian model)
    smc_fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=300, rng=Random.Xoshiro(11))
    @test abs(pm.laplace_log_ml - marginal_likelihood(smc_fit)) < 1.0

    # show does not error and uses Yes/No via _yesno (no raw true/false)
    io = IOBuffer()
    show(io, pm)
    out = String(take!(io))
    @test occursin("Posterior Mode", out)
    @test occursin("Yes", out)
    @test !occursin(r"\b(?:true|false)\b", out)

    pm_nc = PosteriorMode{Float64}(pm.mode, pm.inv_hessian, pm.hessian,
        pm.log_posterior, pm.log_likelihood, pm.laplace_log_ml,
        pm.param_names, false, 1)
    out_nc = sprint(show, pm_nc)
    @test occursin("No", out_nc)
    @test !occursin(r"\b(?:true|false)\b", out_nc)
    @test occursin(r"\d+\.\d{4}", out_nc)
    end
end

@testset "posterior_mode: RWMH proposal seeding (proposal=:mode)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod84 begin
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

    true_spec = @model BayesMod85 begin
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
    data = simulate(sol_true, 300; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))

    fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, proposal=:mode,
        n_draws=1500, burnin=500, observables=[:y],
        rng=Random.Xoshiro(7))

    @test fit isa BayesianDSGE{Float64}
    # Mode-seeded inverse-Hessian proposal achieves a reasonable acceptance rate
    # (documented target 0.2–0.4; assert a safe envelope)
    @test 0.10 < fit.acceptance_rate < 0.60
    # Posterior mean near truth
    @test abs(mean(fit.theta_draws[:, 1]) - 0.8) < 0.2

    # Invalid proposal symbol throws
    @test_throws ArgumentError estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, proposal=:bogus,
        n_draws=10, burnin=2, observables=[:y])
    end
end

@testset "posterior_mode: non-PD Hessian fallback (flat posterior)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    # κ multiplies a zero regressor: the likelihood is flat in κ, and the
    # Uniform(0,1) prior contributes zero curvature → H ≈ 0 → not PD
    spec = @model BayesMod86 begin
        @parameters ρ = 0.5 σ = 0.5 κ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + κ * 0.0 * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    sol = solve(spec; method=:gensys)
    data = simulate(sol, 100; rng=rng)'

    priors = Dict(:κ => Uniform(0.0, 1.0))
    pm = @test_logs (:warn, r"not finite positive definite") match_mode=:any begin
        estimate_mode(spec, data, [0.5]; priors=priors, observables=[:y])
    end
    @test isnan(pm.laplace_log_ml)
    # Diagonal fallback proposal is still usable
    # T159: kept — the > 0 pin below guards the fallback.
    @test isfinite(pm.inv_hessian[1, 1])
    @test pm.inv_hessian[1, 1] > 0
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# MCMC convergence diagnostics (T234 / #333)
# ─────────────────────────────────────────────────────────────────────────────

@testset "MCMC diagnostics internals: rank-normalized R̂/ESS/Geweke (#333)" begin
    M = MacroEconometricModels
    rng = Random.Xoshiro(2026)

    # Tied ranks average
    @test M._tied_ranks([1.0, 2.0, 2.0, 3.0]) == [1.0, 2.5, 2.5, 4.0]

    # Rank normalization: monotone, mean ≈ 0
    z = M._rank_normalize(reshape(collect(1.0:100.0), 50, 2))
    @test size(z) == (50, 2)
    @test abs(mean(z)) < 1e-10
    @test issorted(vec(z))

    # iid chain: R̂ ≈ 1, ESS ≈ S, Geweke accepts
    x = randn(rng, 4000)
    @test M._rhat_rank(x) < 1.02
    @test 0.5 * 4000 < M._ess_bulk(x) < 2.0 * 4000
    @test M._ess_tail(x) > 400
    @test abs(M._geweke_z(x)) < 3.5

    # Sticky AR(1) chain (φ = 0.99): ESS collapses
    y = zeros(4000)
    for t in 2:4000
        y[t] = 0.99 * y[t-1] + 0.1 * randn(rng)
    end
    @test M._ess_bulk(y) < 0.2 * 4000

    # Drifting chain: Geweke rejects
    drift = collect(range(0.0, 3.0; length=2000)) .+ 0.1 .* randn(rng, 2000)
    @test abs(M._geweke_z(drift)) > 3.0

    # Degenerate constant chain → NaN diagnostics (no crash)
    @test isnan(M._ess_bulk(fill(1.0, 100)))
    @test isnan(M._rhat_rank(fill(1.0, 100)))
    @test isnan(M._ess_tail(fill(1.0, 100)))
end

@testset "mcmc_diagnostics + trace/acf accessors + low-ESS warning (#333)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod87 begin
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

    true_spec = @model BayesMod88 begin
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
    fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, n_draws=2000, burnin=500,
        observables=[:y], rng=Random.Xoshiro(123))

    # mcmc_diagnostics returns per-parameter stats on the retained chain
    d = mcmc_diagnostics(fit)
    @test d isa MCMCDiagnostics{Float64}
    @test d.param_names == [:ρ]
    @test d.n_draws == 1500                    # burnin discarded
    # T159: kept — the < 1.2 pin below guards mixing.
    @test isfinite(d.rhat[1])
    @test d.rhat[1] < 1.2                      # short but reasonably mixed chain
    @test 0 < d.ess_bulk[1] <= 1500 * log10(1500.0)
    @test 0 < d.ess_tail[1]
    # T159: kept — p-value ∈ [0,1] below guards the diagnostic.
    @test isfinite(d.geweke_z[1])
    @test 0 <= d.geweke_p[1] <= 1
    @test abs(d.mean[1] - 0.8) < 0.3

    # show does not error and prints the table
    io = IOBuffer()
    show(io, d)
    out = String(take!(io))
    @test occursin("R-hat", out)
    @test occursin("ESS", out)

    # trace accessor
    tr = mcmc_trace(fit, :ρ)
    @test tr == fit.theta_draws[:, 1]
    @test length(tr) == 1500
    @test_throws ArgumentError mcmc_trace(fit, :bogus)

    # acf accessor dispatches to the spectral acf
    a = acf(fit, :ρ; lags=10)
    @test length(a.acf) == 10
    @test all(abs.(a.acf) .<= 1.0 .+ 1e-12)

    # low-ESS warning path: an impossible threshold forces the flag
    ps = @test_logs (:warn, r"bulk ESS below") match_mode=:any begin
        posterior_summary(fit; min_ess=10^9)
    end
    @test ps[:ρ][:low_ess] == 1.0
    @test haskey(ps[:ρ], :ess_bulk)
    pt = prior_posterior_table(fit; min_ess=10^9)
    @test pt[1].low_ess === true

    # relaxed threshold: no flag
    ps0 = posterior_summary(fit; min_ess=0)
    @test ps0[:ρ][:low_ess] == 0.0

    # SMC results carry no ESS annotation (weighted particles, not a chain)
    smc_fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:smc, n_draws=100,
        observables=[:y], rng=Random.Xoshiro(5))
    pss = posterior_summary(smc_fit)
    @test !haskey(pss[:ρ], :ess_bulk)
    # mcmc_diagnostics on SMC draws warns but still computes
    d2 = @test_logs (:warn, r"not a Markov chain") match_mode=:any begin
        mcmc_diagnostics(smc_fit)
    end
    @test d2 isa MCMCDiagnostics{Float64}
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Bridge sampling marginal likelihood (T235 / #334)
# ─────────────────────────────────────────────────────────────────────────────

@testset "bridge_sampling_ml: agrees with SMC and Laplace (#334)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod89 begin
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

    true_spec = @model BayesMod90 begin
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
    data = simulate(sol_true, 300; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2))

    fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, proposal=:mode,
        n_draws=3000, burnin=1000, observables=[:y],
        rng=Random.Xoshiro(7))

    # Estimation context is now stored on the result
    @test !isempty(fit.data)
    @test size(fit.data, 1) == 1                  # n_obs × T_obs orientation
    @test fit.observables == [:y]
    @test fit.solver == :gensys

    bml = marginal_likelihood(fit; method=:bridge, rng=Random.Xoshiro(3))
    # T159: kept — 1-nat agreement with SMC/Laplace below guards the estimate.
    @test isfinite(bml)

    # Documented tolerance: 1 nat against the SMC tempering path and Laplace
    smc_fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=300, rng=Random.Xoshiro(11))
    @test abs(bml - marginal_likelihood(smc_fit)) < 1.0

    pm = estimate_mode(spec, data, [0.5]; priors=priors, observables=[:y])
    @test abs(bml - pm.laplace_log_ml) < 1.0

    # Student-t proposal agrees closely with the normal proposal
    bml_t = marginal_likelihood(fit; method=:bridge, proposal=:t, df=5, rng=Random.Xoshiro(3))
    # T159: kept — t↔normal agreement below guards the proposal path.
    @test isfinite(bml_t)
    @test abs(bml_t - bml) < 0.5

    # Works on SMC draws too (context stored for all methods)
    bml_smc = marginal_likelihood(smc_fit; method=:bridge, rng=Random.Xoshiro(3))
    # T159: kept — SMC↔MH agreement below guards the context path.
    @test isfinite(bml_smc)
    @test abs(bml_smc - bml) < 0.5

    # Invalid proposal family & invalid method throw
    @test_throws ArgumentError marginal_likelihood(fit; method=:bridge, proposal=:bogus)
    @test_throws ArgumentError marginal_likelihood(fit; method=:invalid)
    end
end

@testset "bridge_sampling_ml: failure paths return NaN + warn (#334)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod91 begin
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
    data = simulate(sol, 100; rng=rng)'
    priors = Dict(:ρ => Beta(2, 2))

    # Chain too short → NaN + warning
    fit_short = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, n_draws=15, burnin=5, observables=[:y],
        rng=Random.Xoshiro(9))
    bml = @test_logs (:warn, r"chain too short") match_mode=:any begin
        marginal_likelihood(fit_short; method=:bridge)
    end
    @test isnan(bml)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Identification diagnostics (T236 / #335)
# ─────────────────────────────────────────────────────────────────────────────

@testset "identification_diagnostics: Iskrev rank test (#335)" begin
    # Well-identified AR(1): ρ and σ identified from mean/variance/autocovariance
    spec_ok = @model BayesMod92 begin
        @parameters ρ = 0.6 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_ok = compute_steady_state(spec_ok)
    idd = identification_diagnostics(spec_ok, [:ρ, :σ]; observables=[:y])
    @test idd isa IdentificationDiagnostics{Float64}
    @test idd.identified
    @test idd.rank == 2
    @test idd.n_params == 2
    @test isempty(idd.null_space) || size(idd.null_space, 2) == 0
    @test minimum(idd.singular_values) > idd.tol

    # Deliberately unidentified: a and b enter only as the product a·b
    spec_bad = @model BayesMod93 begin
        @parameters a = 0.5 b = 0.9 σ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = a * b * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_bad = compute_steady_state(spec_bad)
    idd2 = @test_logs (:warn, r"unidentified") match_mode=:any begin
        identification_diagnostics(spec_bad, [:a, :b]; observables=[:y])
    end
    @test !idd2.identified
    @test idd2.rank == 1
    @test size(idd2.null_space, 2) == 1
    # Null direction ∝ (a, -b) = (0.5, -0.9) up to sign and normalization
    v = idd2.null_space[:, 1]
    v = v / v[1]
    @test v[2] ≈ -0.9 / 0.5 atol=1e-3

    # show names the unidentified combination
    io = IOBuffer()
    show(io, idd2)
    out = String(take!(io))
    @test occursin("Unidentified direction", out)
    @test occursin("NO", out)

    # Input validation
    @test_throws ArgumentError identification_diagnostics(spec_ok, Symbol[])
    @test_throws ArgumentError identification_diagnostics(spec_ok, [:ρ]; observables=[:zzz])
    @test_throws ArgumentError identification_diagnostics(spec_ok, [:ρ]; theta=[0.5, 0.5])
end

@testset "learning_rate_check + prior_posterior_overlap (#335)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    # κ multiplies a zero regressor → data are uninformative about κ
    spec = @model BayesMod94 begin
        @parameters ρ = 0.5 σ = 0.5 κ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + κ * 0.0 * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    true_spec = @model BayesMod95 begin
        @parameters ρ = 0.8 σ = 0.5 κ = 0.5
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + κ * 0.0 * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    data = simulate(solve(true_spec; method=:gensys), 300; rng=rng)'

    priors = Dict(:ρ => Beta(2, 2), :κ => Beta(2, 2))
    fit = estimate_dsge_bayes(spec, data, [0.5, 0.5];
        priors=priors, method=:smc, n_draws=300, observables=[:y],
        rng=Random.Xoshiro(11))

    # Overlap: κ's posterior is essentially the prior; ρ's is not
    ppo = prior_posterior_overlap(fit)
    @test ppo isa PriorPosteriorOverlap{Float64}
    ik = findfirst(==(:κ), ppo.param_names)
    ir = findfirst(==(:ρ), ppo.param_names)
    @test ppo.flagged[ik]
    @test !ppo.flagged[ir]
    @test ppo.overlap[ik] > 0.8
    @test ppo.overlap[ir] < 0.5
    io = IOBuffer()
    show(io, ppo)
    @test occursin("Overlap", String(take!(io)))

    # KPS learning rate: ρ's posterior variance shrinks with T, κ's does not
    lrc = learning_rate_check(fit; fractions=[0.4, 1.0], n_draws=200,
                              rng=Random.Xoshiro(3))
    @test lrc isa LearningRateCheck{Float64}
    @test lrc.flagged[findfirst(==(:κ), lrc.param_names)]
    @test lrc.learning_rate[findfirst(==(:ρ), lrc.param_names)] > 0.2
    @test size(lrc.post_vars) == (2, 2)
    io2 = IOBuffer()
    show(io2, lrc)
    @test occursin("Learning-Rate", String(take!(io2)))

    # Validation
    @test_throws ArgumentError learning_rate_check(fit; fractions=[0.5])
    @test_throws ArgumentError learning_rate_check(fit; fractions=[0.0, 1.0])
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Prior/posterior predictive checks (T237 / #336)
# ─────────────────────────────────────────────────────────────────────────────

@testset "prior_predictive + posterior_predictive_check (#336)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    spec = @model BayesMod96 begin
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
    priors = Dict(:ρ => Beta(2, 2))

    # Prior predictive: draw-level statistic distribution, sensible variance
    ppr = prior_predictive(spec, priors; n_draws=100, n_periods=150,
                           observables=[:y], rng=Random.Xoshiro(1))
    @test ppr isa PriorPredictiveResult{Float64}
    @test ppr.n_draws == 100
    @test 0 < ppr.n_effective <= 100
    @test size(ppr.stats) == (ppr.n_effective, length(ppr.stat_names))
    @test "mean_y" in ppr.stat_names
    @test "var_y" in ppr.stat_names
    @test "ar1_y" in ppr.stat_names
    j = findfirst(==("var_y"), ppr.stat_names)
    # T159: kept — positivity below guards the prior-predictive variance.
    @test isfinite(mean(ppr.stats[:, j]))
    @test mean(ppr.stats[:, j]) > 0
    io = IOBuffer()
    show(io, ppr)
    @test occursin("Prior Predictive", String(take!(io)))

    # Posterior predictive check on a correctly specified model: interior p-values
    true_spec = @model BayesMod97 begin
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
    data = simulate(solve(true_spec; method=:gensys), 300; rng=rng)'
    fit = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:smc, n_draws=200, observables=[:y],
        rng=Random.Xoshiro(11))

    ppc = posterior_predictive_check(fit; n_draws=150, rng=Random.Xoshiro(2))
    @test ppc isa PosteriorPredictiveCheck{Float64}
    @test ppc.n_effective > 0
    @test length(ppc.p_values) == length(ppc.stat_names) == length(ppc.observed)
    @test size(ppc.replicated) == (ppc.n_effective, length(ppc.stat_names))
    jv = findfirst(==("var_y"), ppc.stat_names)
    ja = findfirst(==("ar1_y"), ppc.stat_names)
    @test 0.01 < ppc.p_values[jv] < 0.99      # model reproduces the variance
    @test 0.01 < ppc.p_values[ja] < 0.99      # ... and the persistence
    io2 = IOBuffer()
    show(io2, ppc)
    @test occursin("p-value", String(take!(io2)))

    # Deliberately misspecified: prior pins ρ ≈ 0.2 while the data have ρ = 0.8
    # → replicated persistence is far below observed → extreme p-value
    tight = Dict(:ρ => Beta(60, 240))
    fit_bad = estimate_dsge_bayes(spec, data, [0.2];
        priors=tight, method=:smc, n_draws=200, observables=[:y],
        rng=Random.Xoshiro(12))
    ppc_bad = posterior_predictive_check(fit_bad; n_draws=150,
                                         rng=Random.Xoshiro(3))
    @test ppc_bad.p_values[findfirst(==("ar1_y"), ppc_bad.stat_names)] < 0.05

    # Custom stats via NamedTuple contract
    ppc_c = posterior_predictive_check(fit; n_draws=50, rng=Random.Xoshiro(4),
        stats=Y -> (skew_y = mean(((Y[:, 1] .- mean(Y[:, 1])) ./ std(Y[:, 1])).^3),))
    @test ppc_c.stat_names == ["skew_y"]
    @test length(ppc_c.p_values) == 1

    # Explicit data argument (T_obs × n_obs orientation) matches stored data
    ppc_d = posterior_predictive_check(fit; data=Matrix(data'), n_draws=50,
                                       rng=Random.Xoshiro(5))
    @test ppc_d.observed ≈ ppc.observed

    # Regression: model with MORE endogenous series than observables — the
    # default stats must index by the observables, not by the data columns
    spec2 = @model BayesMod98 begin
        @parameters ρ2 = 0.5 φ2 = 1.5
        @variables y, i
        @shocks e
        @equations begin
            y[t] = ρ2 * y[t-1] + e[t]
            i[t] = φ2 * y[t]
        end
    end
    spec2 = compute_steady_state(spec2)
    data2 = simulate(solve(spec2; method=:gensys), 150; rng=Random.Xoshiro(6))
    # Pass only the observed column (dev convention: data columns == observables, #142)
    fit2 = estimate_dsge_bayes(spec2, data2[:, [1]], [0.5];
        priors=Dict(:ρ2 => Beta(2, 2)), method=:smc, n_draws=100,
        observables=[:y], rng=Random.Xoshiro(13))
    ppc2 = posterior_predictive_check(fit2; n_draws=25,
                                      rng=Random.Xoshiro(14))
    @test ppc2.stat_names == ["mean_y", "var_y", "ar1_y"]   # no phantom cross-corrs
    @test all(isfinite, ppc2.observed)
    @test ppc2.observed[2] > 0  # T159: observed var_y is positive (stat order pinned above)
    end
end

@testset "identification_diagnostics (Iskrev)" begin
    spec = @model testdsgestatidcoverage1 begin
        @parameters rho = 0.8 sigma = 0.1
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sigma * e[t]
        end
    end
    spec = compute_steady_state(spec)
    idd = identification_diagnostics(spec, [:rho, :sigma]; n_lags=2)
    @test idd isa M.IdentificationDiagnostics
    @test idd.n_params == 2
    @test idd.n_lags == 2
    @test length(idd.singular_values) >= 1
    s = sprint(show, idd)
    @test occursin("Iskrev", s)
    @test_throws ArgumentError identification_diagnostics(spec, Symbol[])
    @test_throws ArgumentError identification_diagnostics(spec, [:rho]; theta=[0.1, 0.2])
    @test_throws ArgumentError identification_diagnostics(spec, [:rho]; observables=[:nope])
end

@testset "MCMC diagnostic internals" begin
    rng = Xoshiro(3)
    x = randn(rng, 80)
    x[1:5] .= x[1]                       # ties for _tied_ranks
    r = M._tied_ranks(x)
    @test length(r) == 80
    @test extrema(r)[1] >= 1
    z = M._rank_normalize(reshape(x, 40, 2))
    @test size(z) == (40, 2)
    sc = M._split_chain(x)
    @test size(sc, 2) == 2
    @test M._rhat_rank(x) ≈ 1 atol = 0.05  # T159: iid chain ⇒ R̂ ≈ 1 (observed 1.0097)
    @test M._ess_bulk(x) > 40  # T159: iid ESS ≈ n = 80 (observed 75.0)
    @test M._ess_tail(x) > 40  # T159: (observed 92.1)
    @test 0 <= M._geweke_nse(x) < 0.5  # T159: NSE ≈ σ/√ESS (observed 0.107)
    @test isnan(M._rhat_rank(randn(Random.Xoshiro(1433), 4)))
    @test isnan(M._ess_bulk(randn(Random.Xoshiro(1434), 4)))
    @test isnan(M._rhat_chains(randn(Random.Xoshiro(1435), 3, 2)))
    @test isnan(M._ess_chains(randn(Random.Xoshiro(1436), 3, 2)))
end

end
