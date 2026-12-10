# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, StatsAPI, LinearAlgebra
using Random, Statistics, Distributions, Logging

const M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "Bayesian DSGE: Transforms, Moment-Matched Priors, Prefilters, and Trends" begin

# ─────────────────────────────────────────────────────────────────────────────
# Parameter transformations for samplers (T238 / #337)
# ─────────────────────────────────────────────────────────────────────────────

@testset "sampler transforms: round trip + log-Jacobian (#337)" begin
    # Positive (0,∞), interval (0,1), unbounded, shifted interval (2,5)
    pt = ParameterTransform([0.0, 0.0, -Inf, 2.0], [1.0, Inf, Inf, 5.0])
    theta = [0.3, 1.7, -0.4, 4.2]
    y = to_unconstrained(pt, theta)
    @test to_constrained(pt, y) ≈ theta rtol=1e-12

    # log_jacobian equals the log-abs product of the diagonal Jacobian
    J = transform_jacobian(pt, y)
    @test log_jacobian(pt, y) ≈ sum(log(abs(J[i, i])) for i in 1:4) rtol=1e-10

    # Finite-difference check of log|dθᵢ/dyᵢ| coordinate by coordinate
    h = 1e-6
    for i in 1:4
        yp = copy(y); yp[i] += h
        ym = copy(y); ym[i] -= h
        d_num = (to_constrained(pt, yp)[i] - to_constrained(pt, ym)[i]) / (2h)
        @test log(abs(J[i, i])) ≈ log(abs(d_num)) atol=1e-6
    end

    # Numerically stable at extreme y where naive σ(y)(1-σ(y)) under/overflows
    yext = [-800.0, -800.0, -800.0, 900.0]
    @test isfinite(log_jacobian(pt, yext))
    @test log_jacobian(pt, yext) < 0  # T159: sigmoid derivative < 1 everywhere ⇒ log-Jacobian negative (exact)
end

@testset "RWMH transform=true: boundary-safe walk (#337)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)

    # σ = 0.05 sits near the zero boundary of its positive support
    spec = @model BayesMod99 begin
        @parameters ρ = 0.5 σ = 0.05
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
    true_spec = @model BayesMod100 begin
        @parameters ρ = 0.8 σ = 0.05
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
    priors = Dict(:ρ => Beta(2, 2), :σ => InverseGamma(3.0, 0.2))

    # burnin=2000: dev's burn-in-frozen proposal adaptation (#139) needs enough
    # tuning events before the freeze for the natural-space (transform=false) walk
    # to mix on this near-boundary problem; with burnin=1000 the frozen baseline
    # proposal stays under-scaled and the two parameterizations disagree.
    fit_t = estimate_dsge_bayes(spec, data, [0.5, 0.1];
        priors=priors, method=:rwmh, transform=true,
        n_draws=5000, burnin=2000, observables=[:y],
        rng=Random.Xoshiro(7))
    fit_u = estimate_dsge_bayes(spec, data, [0.5, 0.1];
        priors=priors, method=:rwmh, transform=false,
        n_draws=5000, burnin=2000, observables=[:y],
        rng=Random.Xoshiro(7))

    # Posterior means agree across parameterizations within Monte Carlo error
    mt = vec(mean(fit_t.theta_draws; dims=1))
    mu = vec(mean(fit_u.theta_draws; dims=1))
    @test abs(mt[1] - mu[1]) < 0.1
    @test abs(mt[2] - mu[2]) < 0.05
    # ... and recover the truth (ρ = 0.8, σ = 0.05)
    @test abs(mt[1] - 0.8) < 0.15
    @test abs(mt[2] - 0.05) < 0.05
    @test fit_t.acceptance_rate > 0.1

    # The transformed walk never leaves the support by construction —
    # no proposal is wasted on out-of-bounds values
    @test all(fit_t.theta_draws[:, 2] .> 0)
    @test all(0 .< fit_t.theta_draws[:, 1] .< 1)

    # transform composes with the mode-seeded proposal (Σ mapped through D⁻¹)
    fit_mt = estimate_dsge_bayes(spec, data, [0.5, 0.1];
        priors=priors, method=:rwmh, transform=true, proposal=:mode,
        n_draws=1500, burnin=500, observables=[:y],
        rng=Random.Xoshiro(9))
    @test 0.1 < fit_mt.acceptance_rate < 0.6
    @test abs(mean(fit_mt.theta_draws[:, 1]) - 0.8) < 0.15
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Moment-matched prior constructors (T239 / #338 / #1000)
# ─────────────────────────────────────────────────────────────────────────────

@testset "Moment-matched prior constructors (BetaMS/GammaMS/UniformMS) (#338)" begin
    d = Normal(0.3, 0.05)
    @test d isa Normal
    @test mean(d) ≈ 0.3 && std(d) ≈ 0.05

    g = GammaMS(1.5, 0.25)
    @test g isa Gamma
    @test mean(g) ≈ 1.5 atol=1e-12
    @test std(g) ≈ 0.25 atol=1e-12
    @test g.α ≈ 1.5^2 / 0.25^2 atol=1e-10

    b = BetaMS(0.7, 0.1)
    @test b isa Beta
    @test mean(b) ≈ 0.7 atol=1e-12
    @test std(b) ≈ 0.1 atol=1e-12
    k0 = 0.7 * 0.3 / 0.01 - 1
    @test b.α ≈ 0.7 * k0 atol=1e-10
    @test b.β ≈ 0.3 * k0 atol=1e-10

    bs = BetaMS(0.5, 0.1; lower=0.0, upper=0.9)
    @test mean(bs) ≈ 0.5 atol=1e-10
    @test std(bs) ≈ 0.1 atol=1e-10
    @test minimum(bs) ≈ 0.0 atol=1e-12
    @test maximum(bs) ≈ 0.9 atol=1e-12

    u = UniformMS(; mean=0.5, std=0.1)
    @test u isa Uniform
    @test mean(u) ≈ 0.5 && std(u) ≈ 0.1
    @test UniformMS(1.0, 3.0) == Uniform(1.0, 3.0)

    @test_throws ArgumentError BetaMS(0.5, 0.6)
    @test_throws ArgumentError BetaMS(1.2, 0.1)
    @test_throws ArgumentError GammaMS(-1.0, 1.0)
    @test_throws ArgumentError UniformMS(2.0, 1.0)
end

@testset "InvGamma1MS / InvGamma2MS: inverse gamma on σ (InverseGamma1) (#338)" begin
    ig = InvGamma1MS(0.02, 0.05)
    @test ig isa InverseGamma1
    @test mean(ig) ≈ 0.02 rtol=1e-6
    @test std(ig) ≈ 0.05 rtol=1e-6

    x1, x2 = 0.03, 0.08
    lhs = logpdf(ig, x1) - logpdf(ig, x2)
    rhs = -(ig.nu + 1) * (log(x1) - log(x2)) - ig.s / 2 * (1 / x1^2 - 1 / x2^2)
    @test lhs ≈ rhs rtol=1e-10

    @test cdf(ig, 0.05) ≈ cdf(InverseGamma(ig.nu / 2, ig.s / 2), 0.05^2) rtol=1e-10

    naive = InverseGamma(0.02, 0.05)
    @test !(logpdf(ig, 0.05) ≈ logpdf(naive, 0.05))

    xs = range(1e-6, 2.0; length=200_000)
    @test sum(pdf.(Ref(ig), xs)) * step(xs) ≈ 1.0 atol=5e-3
    @test cdf(ig, quantile(ig, 0.3)) ≈ 0.3 rtol=1e-8
    @test logpdf(ig, -0.1) == -Inf
    @test minimum(ig) == 0.0 && maximum(ig) == Inf

    ig_mild = InvGamma1MS(0.5, 0.1)
    rng = Random.Xoshiro(1)
    draws = [rand(rng, ig_mild) for _ in 1:100_000]
    @test mean(draws) ≈ 0.5 rtol=0.02
    @test std(draws) ≈ 0.1 rtol=0.05

    igv = InvGamma2MS(0.004, 0.002)
    @test igv isa InverseGamma
    @test mean(igv) ≈ 0.004 rtol=1e-12
    @test std(igv) ≈ 0.002 rtol=1e-12

    @test_throws ArgumentError InverseGamma1(-1.0, 3.0)
    @test_throws ArgumentError InverseGamma1(1.0, -3.0)
end

@testset "Moment-matched priors: end-to-end in estimate_dsge_bayes (#338)" begin
    _suppress_warnings() do
    rng = Random.Xoshiro(42)
    spec = @model BayesMod101 begin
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
    spec = steady_state(spec)
    ts = @model BayesMod102 begin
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
    ts = steady_state(ts)
    data = simulate(solve(ts; method=:gensys), 200; rng=rng)'

    priors = Dict{Symbol,Distribution}(
        :ρ => BetaMS(0.5, 0.2),
        :σ => InvGamma1MS(0.5, 0.3))
    fit = estimate_dsge_bayes(spec, data, [0.5, 0.5];
        priors=priors, method=:smc, n_draws=200, observables=[:y],
        rng=Random.Xoshiro(3))
    ps = posterior_summary(fit)
    @test abs(ps[:ρ][:mean] - 0.8) < 0.25
    @test abs(ps[:σ][:mean] - 0.5) < 0.2
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# T240 (#339): estimation on observables with trends — prefilter transforms +
# deterministic trends in the observation equation
# ─────────────────────────────────────────────────────────────────────────────

@testset "T240 apply_prefilter transforms" begin
    # Two constructed series with known structure, in the internal n_obs × T_obs layout
    Tn = 40
    tt = collect(1.0:Tn)
    row1 = 2.0 .+ 3.0 .* tt                    # exact linear trend
    row2 = 5.0 .+ [(-1.0)^t for t in 1:Tn]     # mean 5, zero-mean alternation
    data = permutedims(hcat(row1, row2))
    @test size(data) == (2, Tn)

    @testset ":none is the identity" begin
        f, pf = apply_prefilter(data, :none; observables=[:a, :b])
        @test f == data
        @test pf.transform === :none
        @test pf.n_dropped == 0
        @test all(iszero, pf.removed)
        @test pf.observables == [:a, :b]
    end

    @testset ":demean removes the sample mean" begin
        f, pf = apply_prefilter(data, :demean; observables=[:a, :b])
        @test size(f) == size(data)
        @test isapprox(mean(f[1, :]), 0.0; atol=1e-12)
        @test isapprox(mean(f[2, :]), 0.0; atol=1e-12)
        @test pf.intercepts ≈ [mean(row1), mean(row2)]
        @test pf.n_dropped == 0
    end

    @testset ":first_difference drops one observation" begin
        f, pf = apply_prefilter(data, :first_difference; observables=[:a, :b])
        @test size(f) == (2, Tn - 1)
        @test all(isapprox.(f[1, :], 3.0; atol=1e-12))   # constant growth
        @test f[2, :] ≈ diff(row2)
        @test pf.n_dropped == 1
        @test pf.initial_levels ≈ [row1[1], row2[1]]
        @test pf.final_levels ≈ [row1[end], row2[end]]
    end

    @testset ":linear_detrend recovers the exact trend" begin
        f, pf = apply_prefilter(data, :linear_detrend; observables=[:a, :b])
        @test maximum(abs, f[1, :]) < 1e-8      # exact linear series → zero residual
        @test pf.intercepts[1] ≈ 2.0 atol = 1e-8
        @test pf.slopes[1] ≈ 3.0 atol = 1e-10
        # A mean-reverting series carries no trend (the alternating component is very
        # nearly orthogonal to t; the exact OLS slope here is 20/5330 ≈ 0.0038)
        @test abs(pf.slopes[2]) < 0.01
        @test pf.removed[1, :] ≈ row1 atol = 1e-8
    end

    @testset ":hp splits into trend + cycle" begin
        f, pf = apply_prefilter(data, :hp; observables=[:a, :b], lambda=1600)
        @test size(f) == size(data)
        @test f .+ pf.removed ≈ data          # cycle + trend == data, exactly
        @test pf.lambda == 1600.0
        # An exact linear series is an HP fixed point (zero second difference)
        @test maximum(abs, f[1, :]) < 1e-6
    end

    @testset "argument validation" begin
        @test_throws ArgumentError apply_prefilter(data, :bogus)
        @test_throws ArgumentError apply_prefilter(data, :demean; observables=[:only_one])
        @test_throws ArgumentError apply_prefilter(data[:, 1:1], :first_difference)
        @test_throws ArgumentError apply_prefilter(data[:, 1:2], :linear_detrend)
        @test_throws ArgumentError apply_prefilter(data[:, 1:2], :hp)
    end
end

@testset "T240 invert_prefilter round-trips" begin
    Tn = 30
    tt = collect(1.0:Tn)
    row = 1.5 .+ 0.25 .* tt .+ sin.(tt)
    data = reshape(row, 1, Tn)

    for tf in (:none, :demean, :linear_detrend, :hp)
        f, pf = apply_prefilter(data, tf; observables=[:y])
        @test invert_prefilter(pf, f) ≈ data
    end

    # :first_difference cumulates from a level anchor: y_1 anchors y_2..y_T
    f, pf = apply_prefilter(data, :first_difference; observables=[:y])
    @test invert_prefilter(pf, f; level0=pf.initial_levels) ≈ data[:, 2:end]
    # Default anchor is the final level, which is what a forecast needs
    fcst = reshape([0.25, 0.25], 1, 2)
    @test invert_prefilter(pf, fcst) ≈ reshape([row[end] + 0.25, row[end] + 0.5], 1, 2)

    # Out-of-sample extrapolation of a linear trend is analytic
    _, pfl = apply_prefilter(data, :linear_detrend; observables=[:y])
    out = invert_prefilter(pfl, zeros(1, 3); time_offset=Tn)
    for h in 1:3
        @test out[1, h] ≈ pfl.intercepts[1] + pfl.slopes[1] * (Tn + h)
    end

    # HP extrapolates its trend linearly from the last two points
    _, pfh = apply_prefilter(data, :hp; observables=[:y])
    slope = pfh.removed[1, end] - pfh.removed[1, end-1]
    outh = invert_prefilter(pfh, zeros(1, 2); time_offset=Tn)
    @test outh[1, 1] ≈ pfh.removed[1, end] + slope
    @test outh[1, 2] ≈ pfh.removed[1, end] + 2slope

    @test_throws ArgumentError invert_prefilter(pfl, zeros(2, 3))
    @test_throws ArgumentError invert_prefilter(pfl, zeros(1, 3); time_offset=-1)
    @test occursin("PrefilterSpec(:linear_detrend", sprint(show, pfl))
end

@testset "T240 ObservationTrends construction" begin
    obs = [:y, :c]

    # A bare Real/Symbol specifies the linear (growth) trend term
    tr = observation_trends(Float64, Dict(:y => 0.01, :c => :g), obs)
    @test tr.constants == [0.0, 0.0]
    @test tr.linears == [0.01, :g]
    @test tr.quadratics == [0.0, 0.0]
    # 2-arg form defaults to Float64
    tr_default = observation_trends(Dict(:y => 0.01), obs)
    @test tr_default isa ObservationTrends{Float64}

    # NamedTuple and tuple forms
    tr2 = observation_trends(Float64, Dict(:y => (constant=1.0, linear=:g, quadratic=0.5)), obs)
    @test tr2.constants[1] == 1.0
    @test tr2.linears[1] === :g
    @test tr2.quadratics[1] == 0.5
    @test tr2.linears[2] == 0.0                      # absent observable → zero trend

    tr3 = observation_trends(Float64, Dict(:c => (2.0, 0.3)), obs)
    @test tr3.constants[2] == 2.0
    @test tr3.linears[2] == 0.3
    @test tr3.quadratics[2] == 0.0

    # Re-validating an existing ObservationTrends
    @test observation_trends(Float64, tr, obs).linears == tr.linears
    @test_throws ArgumentError observation_trends(Float64, tr, [:y])

    # Symbol bookkeeping
    @test MacroEconometricModels._trend_param_symbols(tr) == [:g]
    @test MacroEconometricModels._has_estimated_terms(tr)
    @test !MacroEconometricModels._has_estimated_terms(
        observation_trends(Float64, Dict(:y => 0.01), obs))
    @test !MacroEconometricModels._has_estimated_terms(nothing)

    # Error paths
    @test_throws ArgumentError observation_trends(Float64, Dict(:zzz => 1.0), obs)
    @test_throws ArgumentError observation_trends(Float64, Dict(:y => (cubic=1.0,)), obs)
    @test_throws ArgumentError observation_trends(Float64, Dict(:y => (1.0, 2.0, 3.0, 4.0)), obs)
    @test_throws ArgumentError observation_trends(Float64, Dict(:y => "linear"), obs)
    @test_throws ArgumentError observation_trends(Float64, [1.0, 2.0], obs)

    @test occursin("ObservationTrends", sprint(show, tr))
end

@testset "T240 _trend_matrix evaluates c0 + c1 t + c2 t^2" begin
    tr = observation_trends(Float64, Dict(:y => (constant=1.0, linear=:g, quadratic=0.5),
                                          :c => 2.0), [:y, :c])
    M = MacroEconometricModels._trend_matrix(tr, Dict(:g => 0.1), 3, Float64)
    @test size(M) == (2, 3)
    for t in 1:3
        @test M[1, t] ≈ 1.0 + 0.1 * t + 0.5 * t^2
        @test M[2, t] ≈ 2.0 * t
    end
end

@testset "T240 trend parameters must be declared model parameters" begin
    spec = @model BayesMod103 begin
        @parameters ρ = 0.5 σ = 0.5 g = 0.01
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    ok = observation_trends(Float64, Dict(:y => :g), [:y])
    @test MacroEconometricModels._validate_trend_params(ok, spec) === nothing
    bad = observation_trends(Float64, Dict(:y => :not_a_param), [:y])
    err = try
        MacroEconometricModels._validate_trend_params(bad, spec)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("not_a_param", sprint(showerror, err))
    @test MacroEconometricModels._validate_trend_params(nothing, spec) === nothing
end

@testset "T240 detect_trend guidance" begin
    rng = Random.Xoshiro(2401)
    trending = collect(1.0:100.0) .+ 0.1 .* randn(rng, 100)
    noise = randn(rng, 100)

    r1 = detect_trend(trending)
    @test r1.trending
    @test r1.slope ≈ 1.0 atol = 0.05
    @test abs(r1.tstat) > 4

    r2 = detect_trend(noise)
    @test !r2.trending

    # Too short to judge → not flagged
    @test !detect_trend([1.0, 2.0, 3.0]).trending

    # Matrix form works column-wise on the T×n public convention
    flags = detect_trend(hcat(trending, noise); names=[:trend, :noise])
    @test flags == [true, false]

    # warn=true names the trending series
    @test_logs (:warn,) match_mode = :any detect_trend(hcat(trending, noise);
                                                       names=[:trend, :noise], warn=true)
    # Nothing to warn about
    @test_logs detect_trend(hcat(noise, noise); names=[:a, :b], warn=true)
end

@testset "T240 observation trends give the same likelihood as detrended data" begin
    # AC2 oracle: filtering a trending level series through y_t = d + Z s_t + trend_t
    # must reproduce, exactly, the likelihood of the underlying stationary series.
    rng = Random.Xoshiro(2402)
    true_spec = @model BayesMod104 begin
        @parameters ρ = 0.8 σ = 0.5 g = 0.02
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
    sol = solve(true_spec; method=:gensys)
    Tn = 120
    y_stat = vec(simulate(sol, Tn; rng=rng))
    a, b = 1.0, 0.02
    y_level = y_stat .+ a .+ b .* collect(1.0:Tn)

    spec = @model BayesMod105 begin
        @parameters ρ = 0.5 σ = 0.5 g = 0.0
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

    stat_mat = reshape(y_stat, 1, Tn)
    level_mat = reshape(y_level, 1, Tn)

    ll_plain = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], stat_mat, [:y], nothing, :gensys, NamedTuple())

    # Fixed trend coefficients
    tr_fixed = observation_trends(Float64, Dict(:y => (constant=a, linear=b)), [:y])
    ll_trend = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], level_mat, [:y], nothing, :gensys, NamedTuple(); trends=tr_fixed)

    for rho in (0.3, 0.6, 0.8)
        @test ll_trend([rho]) ≈ ll_plain([rho]) atol = 1e-10
    end

    # Ignoring the trend materially changes the likelihood (the test above is not vacuous)
    ll_ignored = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], level_mat, [:y], nothing, :gensys, NamedTuple())
    @test ll_ignored([0.8]) < ll_plain([0.8]) - 1.0

    # Symbolic coefficient: the trend is rebuilt from θ at every evaluation
    tr_est = observation_trends(Float64, Dict(:y => (constant=a, linear=:g)), [:y])
    ll_est = MacroEconometricModels._build_likelihood_fn(
        spec, [:g, :ρ], level_mat, [:y], nothing, :gensys, NamedTuple(); trends=tr_est)
    @test ll_est([b, 0.8]) ≈ ll_plain([0.8]) atol = 1e-10
    @test ll_est([b + 0.05, 0.8]) < ll_est([b, 0.8])       # the truth maximizes over g
    @test ll_est([b - 0.05, 0.8]) < ll_est([b, 0.8])

    # :linear_detrend prefilter is the model-free alternative and lands in the same place
    filtered, pf = apply_prefilter(level_mat, :linear_detrend; observables=[:y])
    ll_pf = MacroEconometricModels._build_likelihood_fn(
        spec, [:ρ], filtered, [:y], nothing, :gensys, NamedTuple())
    @test ll_pf([0.8]) ≈ ll_plain([0.8]) rtol = 0.05
    @test pf.slopes[1] ≈ b atol = 0.02
end

@testset "T240 estimate_dsge_bayes wiring: prefilter, trends, warning" begin
    rng = Random.Xoshiro(2403)
    true_spec = @model BayesMod106 begin
        @parameters ρ = 0.8 σ = 0.5 g = 0.02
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
    sol = solve(true_spec; method=:gensys)
    Tn = 150
    y_stat = vec(simulate(sol, Tn; rng=rng))
    a, b = 1.0, 0.02
    y_level = reshape(y_stat .+ a .+ b .* collect(1.0:Tn), Tn, 1)   # T×n convention

    spec = @model BayesMod107 begin
        @parameters ρ = 0.5 σ = 0.5 g = 0.0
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

    # Fixed observation trend on the level series recovers ρ and is recorded on the result
    res_tr = _suppress_warnings() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=400, burnin=150, observables=[:y],
                            observation_trends=Dict(:y => (constant=a, linear=b)),
                            rng=Random.Xoshiro(11))
    end
    @test res_tr.trends isa ObservationTrends{Float64}
    @test res_tr.prefilter === nothing
    @test abs(mean(res_tr.theta_draws[:, 1]) - 0.8) < 0.2

    # The same data through the :linear_detrend prefilter lands in the same place
    res_pf = _suppress_warnings() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=400, burnin=150, observables=[:y],
                            prefilter=:linear_detrend,
                            rng=Random.Xoshiro(11))
    end
    @test res_pf.prefilter isa PrefilterSpec{Float64}
    @test res_pf.prefilter.transform === :linear_detrend
    @test res_pf.prefilter.slopes[1] ≈ b atol = 0.02
    @test abs(mean(res_pf.theta_draws[:, 1]) - mean(res_tr.theta_draws[:, 1])) < 0.15
    # The stored prefilter inverts a filtered path back to the observed scale
    back = invert_prefilter(res_pf.prefilter, zeros(1, 2); time_offset=Tn)
    @test back[1, 1] ≈ res_pf.prefilter.intercepts[1] + res_pf.prefilter.slopes[1] * (Tn + 1)

    # :first_difference shortens the sample by one observation
    res_fd = _suppress_warnings() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=120, burnin=40, observables=[:y],
                            prefilter=:first_difference,
                            rng=Random.Xoshiro(11))
    end
    @test res_fd.prefilter.n_dropped == 1
    @test size(res_fd.data, 2) == Tn - 1

    # AC3: strongly trending data with neither transform triggers the guidance warning.
    # Match on the message so unrelated numerical warnings (robust_inv pseudo-inverse)
    # neither satisfy nor break the assertion.
    function emits_trend_warning(f)
        logs, _ = Test.collect_test_logs(f)
        return any(r -> occursin("deterministic trend", string(r.message)), logs)
    end

    @test emits_trend_warning() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=30, burnin=10, observables=[:y],
                            rng=Random.Xoshiro(11))
    end

    # ... and is silenced by either remedy, or by warn_trends=false
    @test !emits_trend_warning() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=30, burnin=10, observables=[:y],
                            warn_trends=false, rng=Random.Xoshiro(11))
    end
    @test !emits_trend_warning() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=30, burnin=10, observables=[:y],
                            prefilter=:linear_detrend, rng=Random.Xoshiro(11))
    end
    @test !emits_trend_warning() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5); priors=priors,
                            method=:rwmh, n_draws=30, burnin=10, observables=[:y],
                            observation_trends=Dict(:y => (constant=a, linear=b)),
                            rng=Random.Xoshiro(11))
    end

    # Estimated trend slope: give :g a prior and let the sampler find it
    res_est = _suppress_warnings() do
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5, :g => 0.0);
                            priors=Dict(:ρ => Beta(2, 2), :g => Normal(0.0, 0.1)),
                            method=:rwmh, n_draws=1200, burnin=400, observables=[:y],
                            observation_trends=Dict(:y => (constant=a, linear=:g)),
                            rng=Random.Xoshiro(12))
    end
    g_idx = findfirst(==(:g), res_est.param_names)
    @test abs(mean(res_est.theta_draws[:, g_idx]) - b) < 0.02

    # The particle-filter path cannot re-evaluate a θ-dependent trend → loud error
    err = try
        estimate_dsge_bayes(spec, y_level, Dict(:ρ => 0.5, :g => 0.0);
                            priors=Dict(:ρ => Beta(2, 2), :g => Normal(0.0, 0.1)),
                            method=:smc2, n_draws=4, n_particles=4, observables=[:y],
                            observation_trends=Dict(:y => (constant=a, linear=:g)),
                            rng=Random.Xoshiro(13))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("smc2", sprint(showerror, err))
end

@testset "InverseGamma1 + moment-matched priors" begin
    d = M.InverseGamma1(2.0, 5.0)
    @test minimum(d) == 0.0
    @test isinf(maximum(d))
    @test insupport(d, 0.5) && !insupport(d, -0.1)
    @test pdf(d, -1.0) == 0.0
    @test pdf(d, 1.0) ≈ 0.5534766632274596  # T159: deterministic IG1(2,5) value (replaces bare finiteness)
    @test cdf(d, -1.0) == 0.0
    @test 0 < cdf(d, 1.0) < 1
    q = quantile(d, 0.5)
    @test q > 0
    @test mean(d) ≈ 0.7522527780636751  # T159: deterministic IG1(2,5) moments
    @test var(d) ≈ 0.10078242456214981
    @test std(d) ≈ 0.3174624774081967
    @test rand(Xoshiro(1), d) > 0
    d_nan = M.InverseGamma1(1.0, 0.5)
    @test isnan(mean(d_nan))
    @test isnan(var(M.InverseGamma1(1.0, 1.5)))
    @test_throws ArgumentError M.InverseGamma1(-1.0, 4.0)
    @test_throws ArgumentError M.InverseGamma1(1.0, -4.0)

    @test Normal(0.3, 0.05) isa Normal
    @test GammaMS(1.5, 0.25) isa Gamma
    @test BetaMS(0.7, 0.1) isa Beta
    gb = BetaMS(0.5, 0.1; lower=0.0, upper=0.9)
    @test gb isa Distribution
    ig1 = InvGamma1MS(0.02, 0.05)
    @test ig1 isa M.InverseGamma1
    @test InvGamma2MS(0.04, 0.02) isa InverseGamma
    @test UniformMS(0.0, 0.2) isa Uniform
    @test Uniform(-1.0, 1.0) isa Uniform
    @test_throws ArgumentError GammaMS(-1.0, 0.1)
    @test_throws ArgumentError BetaMS(0.5, 0.1; lower=1.0, upper=0.0)
    @test_throws ArgumentError BetaMS(2.0, 0.1)
    @test_throws ArgumentError InvGamma1MS(-0.02, 0.05)
    @test_throws ArgumentError UniformMS(0.0, -0.1)
end

@testset "detect_trend / PrefilterSpec show" begin
    @test detect_trend(randn(Random.Xoshiro(1437), 5)).trending == false
    tr = collect(0.0:0.5:20.0)
    d = detect_trend(tr)
    @test d.trending
    flags = detect_trend(hcat(tr, randn(Random.Xoshiro(1438), length(tr)));
                         names=[:trend, :noise], warn=true)
    @test flags[1] && flags[2] == false
    Y = randn(Random.Xoshiro(1439), 1, 40)   # n_obs × T (Kalman orientation)
    _, pf = apply_prefilter(Y, :demean; observables=[:y])
    @test occursin("PrefilterSpec", sprint(show, pf))
    @test occursin(":demean", sprint(show, pf))
end

end
