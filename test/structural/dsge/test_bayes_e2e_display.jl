# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Display, IRF/FEVD/Simulate, and E2E Pipelines" begin

# ─────────────────────────────────────────────────────────────────────────────
# Section 8: Display, Report, Refs, Plot
# ─────────────────────────────────────────────────────────────────────────────

@testset "BayesianDSGE show" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod49 begin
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

    io = IOBuffer()
    show(io, result)
    output = String(take!(io))

    @test occursin("Bayesian DSGE Estimation", output)
    @test occursin("Method", output)
    @test occursin("Posterior Summary", output)
    @test occursin("Parameter", output)
    @test occursin("Mean", output)
    @test occursin("Std.Dev.", output)
    @test occursin("16%", output)
    @test occursin("50%", output)
    @test occursin("84%", output)
    @test occursin("Prior vs Posterior", output)

    # Canonical column order in Posterior Summary: Parameter | Mean | Std.Dev. | 16% | 50% | 84%
    hdr_lines = filter(l -> occursin("Parameter", l) && occursin("Std.Dev.", l), split(output, '\n'))
    @test !isempty(hdr_lines)
    hdr = first(hdr_lines)
    idxs = [findfirst(tok, hdr).start for tok in ("Parameter", "Mean", "Std.Dev.", "16%", "50%", "84%")]
    @test issorted(idxs)

    # Fixed-decimal _fmt formatting and no raw negative zero
    @test occursin(r"\d+\.\d{4}", output)
    @test !occursin(r"-0\.0+(?![0-9])", output)

    # conf_level=0.95 override via report()
    rep95 = sprint(io -> report(io, result; conf_level=0.95))
    hdr95_lines = filter(l -> occursin("Parameter", l) && occursin("Std.Dev.", l), split(rep95, '\n'))
    @test !isempty(hdr95_lines)
    hdr95 = first(hdr95_lines)
    idxs95 = [findfirst(tok, hdr95).start for tok in ("Parameter", "Mean", "Std.Dev.", "2.5%", "50%", "97.5%")]
    @test issorted(idxs95)
    end
end

@testset "BayesianDSGE report" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod50 begin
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

    # report() calls show(stdout, result); capture stdout
    io = IOBuffer()
    show(io, result)
    output = String(take!(io))
    @test occursin("Bayesian DSGE Estimation", output)
    @test occursin("Log marginal lik.", output)
    end
end

@testset "BayesianDSGE refs" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod51 begin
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

    io = IOBuffer()
    refs(io, result)
    output = String(take!(io))
    @test occursin("Herbst", output)
    @test occursin("Schorfheide", output)
    end
end

@testset "plot_result(BayesianDSGE)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod52 begin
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

    # Default view is :trace (MCMC diagnostics) after the PLT plotting overhaul.
    p = plot_result(result)
    @test p isa PlotOutput
    @test occursin("d3", p.html)
    @test occursin("Bayesian DSGE", p.html)

    # The prior-vs-posterior overlay lives in the :density view.
    pden = plot_result(result; view=:density)
    @test pden isa PlotOutput
    @test occursin("Prior", pden.html)
    @test occursin("Posterior", pden.html)
    end
end

@testset "StatsAPI methods for BayesianDSGE" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod53 begin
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

    c = StatsAPI.coef(result)
    @test length(c) == 1
    # T159: kept — the ≈ draw-mean pin below guards the accessor.
    @test isfinite(c[1])
    @test c[1] ≈ mean(result.theta_draws[:, 1])

    @test StatsAPI.islinear(result) == false
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 9: TimeSeriesData Dispatch
# ─────────────────────────────────────────────────────────────────────────────

@testset "estimate_dsge_bayes with TimeSeriesData" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod54 begin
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
    sim = simulate(sol, 100; rng=rng)

    # Wrap in TimeSeriesData
    ts = TimeSeriesData(sim; varnames=["y"], frequency=Quarterly)

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, ts, [0.5];
        priors=priors, method=:smc, observables=[:y],
        n_draws=100, rng=Random.Xoshiro(1))
    @test result isa BayesianDSGE{Float64}
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 10: End-to-End Integration
# ─────────────────────────────────────────────────────────────────────────────

@testset "E2E: 2-variable model, SMC + Kalman" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    # Simple RBC-like model
    spec = @model BayesMod55 begin
        @parameters ρ = 0.5 α = 0.3
        @variables y, k
        @shocks ε
        @equations begin
            y[t] = α * k[t-1] + ε[t]
            k[t] = ρ * k[t-1] + y[t]
        end
        @steady_state begin
            y = 0.0
            k = 0.0
        end
    end
    spec = compute_steady_state(spec)

    # True: ρ=0.7, α=0.3
    true_spec = @model BayesMod56 begin
        @parameters ρ = 0.7 α = 0.3
        @variables y, k
        @shocks ε
        @equations begin
            y[t] = α * k[t-1] + ε[t]
            k[t] = ρ * k[t-1] + y[t]
        end
        @steady_state begin
            y = 0.0
            k = 0.0
        end
    end
    true_spec = compute_steady_state(true_spec)
    sol_true = solve(true_spec; method=:gensys)
    data = simulate(sol_true, 300; rng=rng)

    priors = Dict(
        :ρ => Beta(2, 2),
        :α => Normal(0.3, 0.1)
    )
    # 1 shock but 2 observables ⇒ n_obs>n_shocks: must supply explicit ME (T042).
    result = estimate_dsge_bayes(spec, data, [0.5, 0.3];
        priors=priors, method=:smc, observables=[:y, :k],
        measurement_error=[0.01, 0.01],
        n_draws=300, n_mh_steps=1,
        rng=Random.Xoshiro(123))

    @test result isa BayesianDSGE{Float64}
    @test length(result.param_names) == 2

    ps = posterior_summary(result)
    # ρ should be recovered within tolerance
    @test abs(ps[:ρ][:mean] - 0.7) < 0.3

    # report should not error
    io = IOBuffer()
    show(io, result)
    s = String(take!(io))
    @test length(s) > 0

    # plot should not error
    p = plot_result(result)
    @test p isa PlotOutput
    end
end

@testset "E2E: MH baseline" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod57 begin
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
    data = simulate(sol, 200; rng=rng)

    priors = Dict(:ρ => Beta(2, 2))
    result = estimate_dsge_bayes(spec, data, [0.5];
        priors=priors, method=:rwmh, observables=[:y],
        n_draws=500, burnin=100,
        rng=Random.Xoshiro(1))

    @test result.method == :rwmh
    @test size(result.theta_draws, 1) == 500 - 100   # burn-in discarded (E-03 / #122)
    @test 0.0 < result.acceptance_rate < 1.0
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Section: Bayesian DSGE IRF / FEVD / Simulate
# ─────────────────────────────────────────────────────────────────────────────

# Build a simple BayesianDSGE result for testing IRF/FEVD/simulate
_bayes_dsge_irf_test_result = _suppress_warnings() do
    spec = @model BayesMod80 begin
        @parameters rho = 0.5 sig = 0.01
        @variables y
        @shocks e
        @equations begin
            y[t] = rho * y[t-1] + sig * e[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    data_obs = randn(Xoshiro(42), 1, 30) .* 0.02
    priors = Dict(:rho => Normal(0.5, 0.2))
    theta0 = [0.5]
    estimate_dsge_bayes(
        spec, data_obs, theta0;
        priors=priors, method=:smc, observables=[:y],
        n_draws=30, n_mh_steps=1, ess_target=0.5,
        measurement_error=[0.01],
        rng=Xoshiro(123))
end

@testset "irf(::BayesianDSGE)" begin
    result = _bayes_dsge_irf_test_result
    _suppress_warnings() do
        birf = irf(result, 10; n_draws=10, rng=Xoshiro(42))
        @test birf isa BayesianImpulseResponse{Float64}
        @test birf.horizon == 10
        @test length(birf.variables) >= 1
        @test length(birf.shocks) >= 1
        @test size(birf.point_estimate) == (10, length(birf.variables), length(birf.shocks))
        @test birf.quantile_levels == Float64[0.16, 0.5, 0.84]
        @test size(birf.quantiles, ndims(birf.quantiles)) == 3  # 3 quantile levels

        # Custom quantiles
        birf2 = irf(result, 5; n_draws=5, quantiles=[0.1, 0.9], rng=Xoshiro(42))
        @test birf2.quantile_levels == Float64[0.1, 0.9]
        @test size(birf2.quantiles, ndims(birf2.quantiles)) == 2

        # show should not error
        io = IOBuffer()
        show(io, birf)
        @test length(take!(io)) > 0
    end
end

@testset "fevd(::BayesianDSGE)" begin
    result = _bayes_dsge_irf_test_result
    _suppress_warnings() do
        bfevd = fevd(result, 10; n_draws=10, rng=Xoshiro(42))
        @test bfevd isa BayesianFEVD{Float64}
        @test bfevd.horizon == 10
        @test length(bfevd.variables) >= 1
        @test length(bfevd.shocks) >= 1
        @test bfevd.quantile_levels == Float64[0.16, 0.5, 0.84]

        # FEVD proportions should be in [0, 1]
        @test all(x -> 0.0 <= x <= 1.0 + 1e-10, bfevd.point_estimate)
    end
end

@testset "simulate(::BayesianDSGE)" begin
    result = _bayes_dsge_irf_test_result
    _suppress_warnings() do
        bsim = simulate(result, 20; n_draws=10, rng=Xoshiro(42))
        @test bsim isa BayesianDSGESimulation{Float64}
        @test bsim.T_periods == 20
        @test length(bsim.variables) >= 1
        @test bsim.quantile_levels == Float64[0.16, 0.5, 0.84]
        @test size(bsim.point_estimate) == (20, length(bsim.variables))
        @test size(bsim.all_paths, 2) == 20
        @test size(bsim.all_paths, 3) == length(bsim.variables)

        # show and report should not error
        io = IOBuffer()
        show(io, bsim)
        @test length(take!(io)) > 0
        report(bsim)

        bsim_seed = simulate(result, 12; n_draws=6, seed=3)
        @test bsim_seed.manifest isa ReproManifest
        @test bsim_seed.manifest.seed == 3
        @test simulate(result, 12; n_draws=6, seed=3).all_paths == bsim_seed.all_paths
    end
end

@testset "_respec + PF effective-SS offset preserve linear=true (E-07 / #115)" begin
    a, b, c = 0.5, 0.3, 1.0
    spec = MacroEconometricModels._CompiledSpec{Float64}(
        [:y], [:eps], [:a, :b, :c], Dict{Symbol,Float64}(:a => a, :b => b, :c => c),
        Expr[:(0 + 0)],
        Function[(yt, yl, yle, eps, th) -> yt[1] - th[:a] * yle[1] - th[:b] * yl[1] - th[:c] - eps[1]],
        1, [1], Float64[], nothing; linear=true,
    )
    # _respec must carry every parse/SS-affecting flag to the rebuilt spec — esp. linear=true,
    # which the hand-written rebuild sites dropped (re-parsing the model as nonlinear).
    new_pv = copy(spec.param_values); new_pv[:a] = 0.4
    re = MacroEconometricModels._respec(spec, new_pv)
    @test re.linear == true
    @test re.n_expect == spec.n_expect
    @test re.forward_indices == spec.forward_indices
    @test re.max_lag == spec.max_lag
    @test re.max_lead == spec.max_lead
    @test re.augmented == spec.augmented
    @test re.param_values[:a] == 0.4

    # Kalman and particle-filter paths share _effective_obs_offset: linear=true constant models
    # get the effective SS (I-G1)⁻¹·C_sol as the observation offset, not the zero raw offset.
    sspec = compute_steady_state(spec)
    sol = solve(sspec; method=:gensys)
    d_eff = MacroEconometricModels._effective_obs_offset(zeros(1), sspec, sol, [:y])
    @test d_eff[1] ≈ c / (1 - a - b) atol=1e-6
    @test !(d_eff[1] ≈ 0.0)
end

@testset "Posterior-mean solve failure falls back to highest-posterior draw (T044)" begin
    _suppress_warnings() do
    # Forward-looking model: a_ ≤ 0.9 determinate, a_ ≥ 1.2 indeterminate (verified).
    spec = @model BayesMod81 begin
        @parameters a_ = 0.5 s = 0.5
        @variables y
        @shocks eps
        @equations begin
            y[t] = a_ * y[t+1] + s * eps[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec = compute_steady_state(spec)
    prior = MacroEconometricModels.DSGEPrior{Float64}([:a_], [Uniform(0.0, 3.0)], [0.0], [3.0])

    # Mean of [0.5, 1.6, 1.7] = 1.27 is INDETERMINATE ⇒ fall back to the highest-posterior
    # draw (argmax log-posterior = index 1 ⇒ a_=0.5, determinate). The whole call must still
    # return a usable BayesianDSGE rather than erroring after sampling.
    result = MacroEconometricModels._mh_to_bayesian_dsge(
        reshape([0.5, 1.6, 1.7], 3, 1), [5.0, 1.0, 0.5], 0.4, prior, [:a_],
        spec, [:y], nothing, :gensys, NamedTuple())
    @test result isa BayesianDSGE{Float64}
    @test result.solved_at == :highest_posterior_draw
    @test is_determined(result.solution)
    @test occursin("Solution built at", sprint(show, result))

    # Control: a determinate mean stays :posterior_mean.
    result2 = MacroEconometricModels._mh_to_bayesian_dsge(
        reshape([0.5, 0.6, 0.7], 3, 1), [1.0, 2.0, 3.0], 0.4, prior, [:a_],
        spec, [:y], nothing, :gensys, NamedTuple())
    @test result2.solved_at == :posterior_mean
    @test is_determined(result2.solution)

    # Shared helper directly (SMC path uses the same seam).
    sol, ss, tag = MacroEconometricModels._build_solution_mean_or_hpd(
        spec, [:a_], [1.5], reshape([0.5, 1.5], 2, 1), [3.0, 0.1],
        [:y], nothing, :gensys, NamedTuple())
    @test tag == :highest_posterior_draw
    @test is_determined(sol)
    end
end

# =============================================================================
# Regression (#139/#141 interaction): posterior-draw irf/fevd/simulate on a
# model with more endogenous variables than shocks must not trip the
# stochastic-singularity guard (the rebuild skips the observation equation)
# =============================================================================

@testset "posterior irf/fevd/simulate with n_endog > n_shocks" begin
    spec = @model BayesMod108 begin
        @parameters ρ = 0.9 α = 0.33
        @variables Y, K, A
        @shocks ε
        @equations begin
            A[t] = ρ * A[t-1] + ε[t]
            Y[t] = A[t] + α * K[t-1]
            K[t] = 0.9 * K[t-1] + 0.1 * Y[t]
        end
    end
    spec2 = compute_steady_state(spec)
    sol = solve(spec2; method=:gensys)
    Y = simulate(sol, 150; rng=Random.Xoshiro(13901))
    b = estimate_dsge_bayes(spec, Y[:, [1]], [0.8];
                            priors=Dict(:ρ => Beta(5, 2)),
                            method=:rwmh, n_draws=200, burnin=80,
                            observables=[:Y],
                            rng=Random.Xoshiro(13902))
    r = irf(b, 8; n_draws=4)
    @test size(r.point_estimate) == (8, 3, 1)
    f = fevd(b, 8; n_draws=4)
    @test f !== nothing
    s = simulate(b, 20; n_draws=4)
    @test s !== nothing
end

# =====================================================================
# 7. Cross-cutting: full pipeline with multi-parameter estimation
# =====================================================================

@testset "full pipeline: estimate_dsge_bayes with 2 params via SMC" begin
    _suppress_warnings() do
        rng = Random.Xoshiro(10001)
        spec = @model testdsgebayescoverage16 begin
            @parameters rho = 0.5 sigma = 0.5
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + sigma * e[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        spec = compute_steady_state(spec)

        true_spec = @model testdsgebayescoverage17 begin
            @parameters rho = 0.8 sigma = 0.3
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + sigma * e[t]
            end
            @steady_state begin
                y = 0.0
            end
        end
        true_spec = compute_steady_state(true_spec)
        sol_true = solve(true_spec; method=:gensys)
        data = simulate(sol_true, 150; rng=rng)

        priors = Dict(:rho => Beta(2, 2),
                      :sigma => InverseGamma(2.0, 0.5))
        result = estimate_dsge_bayes(spec, data, [0.5, 0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=30, n_mh_steps=1,
            rng=Random.Xoshiro(10002))

        @test result isa BayesianDSGE{Float64}
        @test length(result.param_names) == 2
        @test :rho in result.param_names
        @test :sigma in result.param_names
        @test result.phi_schedule[end] ≈ 1.0

        # Posterior summary
        ps = posterior_summary(result)
        @test haskey(ps, :rho)
        @test haskey(ps, :sigma)

        # Prior-posterior table
        pt = prior_posterior_table(result)
        @test length(pt) == 2

        # Show
        io = IOBuffer()
        show(io, result)
        output = String(take!(io))
        @test occursin("Bayesian DSGE Estimation", output)

        # Bayes factor with itself (should be 0)
        bf = bayes_factor(result, result)
        @test bf ≈ 0.0 atol=1e-10
    end
end

end
