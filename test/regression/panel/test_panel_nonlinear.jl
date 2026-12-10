# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, DataFrames, Distributions, Random, Statistics, LinearAlgebra
using StatsAPI: coef, vcov, predict, nobs, stderror, confint, loglikelihood, aic, bic, dof, islinear

@testset "estimate_panel_logit -- pooled" begin
    rng = Random.Xoshiro(1234)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    x2 = randn(rng, n)

    # True beta = [0, 1.0, -0.8] (intercept, x1, x2)
    eta = 1.0 .* x1 .- 0.8 .* x2
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_logit(pd, :y, [:x1, :x2])

    @test m isa PanelLogitModel{Float64}
    @test m.method == :pooled
    @test m.converged
    @test m.n_obs == n
    @test m.n_groups == N_g

    # Coefficient recovery (pooled, so intercept ~ 0, x1 ~ 1.0, x2 ~ -0.8)
    b = coef(m)
    @test length(b) == 3  # intercept + 2
    @test abs(b[2] - 1.0) < 0.4   # x1
    @test abs(b[3] + 0.8) < 0.4   # x2

    # Clustered SEs should be positive
    se = stderror(m)
    @test all(se .> 0)

    # Predictions in [0, 1]
    yhat = predict(m)
    @test all(0 .<= yhat .<= 1)

    # Log-likelihood
    @test loglikelihood(m) < 0
    @test aic(m) > 0
    @test bic(m) > 0
end

@testset "estimate_panel_logit -- FE (conditional)" begin
    rng = Random.Xoshiro(5678)
    N_g = 100; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    x2 = randn(rng, n)

    # Add entity effects to create variation + ensure some groups have mixed y
    alpha = repeat(randn(rng, N_g), inner=T_p)
    eta = alpha .+ 0.8 .* x1 .- 0.5 .* x2
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_logit(pd, :y, [:x1, :x2]; model=:fe)

    @test m isa PanelLogitModel{Float64}
    @test m.method == :fe
    @test m.converged

    # FE logit has no intercept
    b = coef(m)
    @test length(b) == 2

    # Coefficient recovery (conditional logit)
    @test abs(b[1] - 0.8) < 0.5   # x1
    @test abs(b[2] + 0.5) < 0.5   # x2

    # sigma_u and rho should be nothing for FE
    @test m.sigma_u === nothing
    @test m.rho === nothing

    # SEs positive
    se = stderror(m)
    @test all(se .> 0)

    # Groups with no variation should be dropped
    @test m.n_groups <= N_g
end

@testset "FE clogit log-space DP stability (T088)" begin
    dp = MacroEconometricModels._clogit_dp_logsum
    # (a) OVERFLOW + closed form (T_g=2, s=1): raw exp overflows to Inf; log-space stays finite
    ld, p = dp(reshape([1000.0, 1001.0], 2, 1), [1.0], 1)
    # T159: kept — the logaddexp/softmax ≈ below are exact; this pre-guards overflow.
    @test isfinite(ld)
    @test isapprox(ld, 1001.3132616875182; atol=1e-9)     # logaddexp(1000, 1001)
    @test isapprox(p, [0.2689414213699951, 0.7310585786300049]; atol=1e-8)   # softmax
    @test all(isfinite, p) && isapprox(sum(p), 1.0)  # T159: kept (see above)

    # (b) BRUTE-FORCE cross-check (T_g=5, s=2) against explicit subset enumeration
    rng = Random.Xoshiro(88); eta = randn(rng, 5) .* 0.5
    ld5, p5 = dp(reshape(eta, 5, 1), [1.0], 2)
    subs = [(i, j) for i in 1:5 for j in (i+1):5]
    denom_bf = sum(exp(eta[i] + eta[j]) for (i, j) in subs)
    @test isapprox(ld5, log(denom_bf); atol=1e-10)
    for t in 1:5
        gt = sum(exp(eta[i] + eta[j]) for (i, j) in subs if t == i || t == j)
        @test isapprox(p5[t], gt / denom_bf; atol=1e-10)
    end

    # (c) SCALE-EQUIVARIANCE through _xtlogit_fe: β(50·x) = β(x)/50, equal maximized loglik.
    #     With large |Xβ| the old raw-exp DP overflowed (NaN); the log-space DP stays valid.
    rng = Random.Xoshiro(880); N_g = 60; T_p = 8; nn = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, nn)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, nn) .< 1.0 ./ (1.0 .+ exp.(-(alpha .+ 0.7 .* x1))))
    m1 = estimate_panel_logit(xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t), :y, [:x1]; model=:fe)
    m2 = estimate_panel_logit(xtset(DataFrame(id=ids, t=ts, x1=50.0 .* x1, y=y), :id, :t), :y, [:x1]; model=:fe)
    # T159: kept — the scale-invariance + ll ≈ below guard rescaling.
    @test all(isfinite, coef(m2))
    @test isapprox(coef(m2)[1], coef(m1)[1] / 50.0; rtol=1e-4)
    @test isapprox(loglikelihood(m1), loglikelihood(m2); rtol=1e-5)
end

@testset "RE/CRE logit adaptive-GH + honest convergence (T087)" begin
    FD = MacroEconometricModels.ForwardDiff
    ghnw = MacroEconometricModels._gauss_hermite_nodes_weights
    agh = MacroEconometricModels._re_logit_agh_loglik
    fixed = MacroEconometricModels._re_logit_loglik

    rng = Random.Xoshiro(3071); N = 100; Tp = 8; nn = N * Tp
    ids = repeat(1:N, inner=Tp); ts = repeat(1:Tp, N)
    x1 = randn(rng, nn); alpha = repeat(randn(rng, N) .* 1.0, inner=Tp)
    y = Float64.(rand(rng, nn) .< 1.0 ./ (1.0 .+ exp.(-(alpha .+ 0.7 .* x1))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)
    m = estimate_panel_logit(pd, :y, [:x1]; model=:re)
    @test m.converged
    @test all(stderror(m) .> 0)

    # (1) genuine FOC: the reported optimum has a near-zero gradient of the AGH nll
    X_c = hcat(ones(nn), x1); ug = sort(unique(ids))
    gobs = Dict(g => findall(==(g), ids) for g in ug)
    nodes, weights = ghnw(12)
    nll(th) = -agh(th, y, X_c, ug, gobs, nodes, weights)
    @test norm(FD.gradient(nll, vcat(coef(m), log(m.sigma_u)))) < 1e-4

    # (3) adaptive-vs-fixed accuracy on a large-σ_u (=3) fixture where fixed GH under-resolves
    rng = Random.Xoshiro(3072); N2 = 150; Tp2 = 8; n2 = N2 * Tp2
    ids2 = repeat(1:N2, inner=Tp2)
    x2 = randn(rng, n2); a2 = repeat(randn(rng, N2) .* 3.0, inner=Tp2)
    y2 = Float64.(rand(rng, n2) .< 1.0 ./ (1.0 .+ exp.(-(a2 .+ 0.5 .* x2))))
    Xc2 = hcat(ones(n2), x2); ug2 = sort(unique(ids2))
    gobs2 = Dict(g => findall(==(g), ids2) for g in ug2)
    theta_true = [0.0, 0.5, log(3.0)]
    n12, w12 = ghnw(12); n60, w60 = ghnw(60)
    ll_ref = agh(theta_true, y2, Xc2, ug2, gobs2, n60, w60)         # high-accuracy AGH-60
    ll_agh12 = agh(theta_true, y2, Xc2, ug2, gobs2, n12, w12)
    ll_fix12 = fixed(theta_true, y2, Xc2, ids2, ug2, gobs2, n12, w12)[1]  # old non-adaptive GH-12
    @test abs(ll_agh12 - ll_ref) < 0.05
    @test abs(ll_fix12 - ll_ref) > 10 * abs(ll_agh12 - ll_ref)     # AGH substantially beats fixed GH

    # CRE analog: honest convergence, finite SEs, loglik recomputed at the optimum (not stale)
    mc = estimate_panel_logit(pd, :y, [:x1]; model=:cre)
    @test mc.converged
    @test all(stderror(mc) .> 0)
    @test loglikelihood(mc) < 0  # T159: logit ll = Σ log p < 0 strictly (exact)
end

@testset "#600 AGH loglik is total — no non-finite value or gradient" begin
    FD = MacroEconometricModels.ForwardDiff
    agh = MacroEconometricModels._re_logit_agh_loglik
    ghnw = MacroEconometricModels._gauss_hermite_nodes_weights

    rng = Random.Xoshiro(600); N = 40; Tp = 6; nn = N * Tp
    ids = repeat(1:N, inner=Tp); ts = repeat(1:Tp, N)
    x1 = randn(rng, nn); alpha = repeat(randn(rng, N) .* 0.8, inner=Tp)
    y = Float64.(rand(rng, nn) .< 1.0 ./ (1.0 .+ exp.(-(alpha .+ 0.9 .* x1))))
    X_c = hcat(ones(nn), x1); ug = sort(unique(ids))
    gobs = Dict(g => findall(==(g), ids) for g in ug)
    nodes, weights = ghnw(12)
    nll(th) = -agh(th, y, X_c, ug, gobs, nodes, weights)

    # HagerZhang asserts isfinite on BOTH the trial value and its directional derivative,
    # so a single NaN partial anywhere the line search can probe aborts the whole fit.
    # exp(-eta) used to overflow to Inf (-> Inf/Inf = NaN in the dual) and exp(2 log sigma_u)
    # used to overflow the prior variance.
    for ls in (-1e4, -700.0, -340.0, -20.0, 0.0, 20.0, 340.0, 700.0, 1e4),
        s  in (1.0, 1e2, 1e3, 1e4, 1e6)
        th = [-0.3 * s, 0.9 * s, ls]
        # T159: kept — overflow-robustness over the extreme grid IS the contract (#600).
        @test isfinite(nll(th))
        @test all(isfinite, FD.gradient(nll, th))  # T159: kept (see above)
    end

    # sigma_u -> 0 must land on the pooled logit loglik and stay FLAT. Clamping the prior
    # variance without clamping the -log(sigma_u) normalizer breaks the cancellation against
    # log(sighat) in the quadrature weight and manufactures an optimum at the degenerate point.
    b0 = [-0.3, 0.9]
    eta0 = X_c * b0
    pooled_ll = sum(y .* eta0 .- log1p.(exp.(eta0)))
    @test agh(vcat(b0, -40.0), y, X_c, ug, gobs, nodes, weights) ≈ pooled_ll rtol = 1e-8
    deep = [agh(vcat(b0, ls), y, X_c, ug, gobs, nodes, weights) for ls in (-340.0, -1e3, -1e4)]
    @test all(d -> d ≈ pooled_ll, deep)          # flat, not diverging to +Inf

    # The estimator runs end-to-end on the panel that used to throw from LineSearches.
    ddcg = load_example(:ddcg)
    dfd = DataFrame(ddcg.data, ddcg.varnames)
    dfd.country = ddcg.group_names[ddcg.group_id]
    dfd.year = ddcg.time_id
    dfd = dfd[.!isnan.(dfd.y) .& .!isnan.(dfd.dem), :]
    dfd.lngdppc = dfd.y ./ 100
    pd_ddcg = xtset(dfd, :country, :year)
    m_re = estimate_panel_logit(pd_ddcg, :dem, [:lngdppc]; model=:re, tol=1e-12)
    @test m_re.converged
    @test loglikelihood(m_re) < 0  # T159: logit ll = Σ log p < 0 strictly (exact)
    @test m_re.sigma_u > 0
end

@testset "estimate_panel_logit -- RE" begin
    rng = Random.Xoshiro(9012)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)

    # RE with sigma_u = 1.0
    alpha = repeat(1.0 .* randn(rng, N_g), inner=T_p)
    eta = alpha .+ 0.8 .* x1
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_logit(pd, :y, [:x1]; model=:re, max_iter=300)

    @test m isa PanelLogitModel{Float64}
    @test m.method == :re

    # sigma_u should be estimated (> 0)
    @test m.sigma_u !== nothing
    @test m.sigma_u > 0

    # rho should be between 0 and 1
    @test m.rho !== nothing
    @test 0 < m.rho < 1

    # Coefficients: intercept + x1
    b = coef(m)
    @test length(b) == 2

    # x1 coefficient should be positive
    @test b[2] > 0

    # SEs positive
    se = stderror(m)
    @test all(se .> 0)

    @test m.n_obs == n
    @test m.n_groups == N_g
end

@testset "estimate_panel_logit -- CRE" begin
    rng = Random.Xoshiro(3456)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)

    alpha = repeat(randn(rng, N_g), inner=T_p)
    eta = alpha .+ 1.0 .* x1
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_logit(pd, :y, [:x1]; model=:cre, max_iter=300)

    @test m isa PanelLogitModel{Float64}
    @test m.method == :cre

    # CRE has original + mean variables
    b = coef(m)
    @test length(b) == 3  # intercept + x1 + x1_mean

    # Variable names should include mean
    @test any(contains("_mean"), m.varnames)

    # sigma_u estimated
    @test m.sigma_u !== nothing
    @test m.sigma_u >= 0
end

@testset "estimate_panel_probit -- pooled" begin
    rng = Random.Xoshiro(7890)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    x2 = randn(rng, n)

    d = Normal()
    eta = 0.8 .* x1 .- 0.5 .* x2
    p = cdf.(d, eta)
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_probit(pd, :y, [:x1, :x2])

    @test m isa PanelProbitModel{Float64}
    @test m.method == :pooled
    @test m.converged

    b = coef(m)
    @test length(b) == 3
    @test abs(b[2] - 0.8) < 0.4
    @test abs(b[3] + 0.5) < 0.4

    se = stderror(m)
    @test all(se .> 0)
end

@testset "estimate_panel_probit -- RE" begin
    rng = Random.Xoshiro(1122)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)

    alpha = repeat(0.8 .* randn(rng, N_g), inner=T_p)
    d = Normal()
    eta = alpha .+ 0.6 .* x1
    p = cdf.(d, eta)
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_probit(pd, :y, [:x1]; model=:re, max_iter=300)

    @test m isa PanelProbitModel{Float64}
    @test m.method == :re

    @test m.sigma_u !== nothing
    @test m.sigma_u > 0

    @test m.rho !== nothing
    @test 0 < m.rho < 1

    b = coef(m)
    @test length(b) == 2
    @test b[2] > 0

    se = stderror(m)
    @test all(se .> 0)
end

@testset "estimate_panel_probit -- FE throws" begin
    rng = Random.Xoshiro(3344)
    N_g = 10; T_p = 5; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    y = Float64.(rand(rng, n) .< 0.5)
    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    @test_throws ArgumentError estimate_panel_probit(pd, :y, [:x1]; model=:fe)
end

@testset "Panel nonlinear -- StatsAPI" begin
    rng = Random.Xoshiro(5566)
    N_g = 30; T_p = 8; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    eta = 0.5 .* x1
    p = 1.0 ./ (1.0 .+ exp.(-eta))
    y = Float64.(rand(rng, n) .< p)

    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    m = estimate_panel_logit(pd, :y, [:x1])

    # StatsAPI interface
    @test length(coef(m)) == 2
    @test size(vcov(m)) == (2, 2)
    @test nobs(m) == n
    @test dof(m) == 2
    @test islinear(m) == false
    @test loglikelihood(m) < 0
    @test aic(m) > 0
    @test bic(m) > 0

    se = stderror(m)
    @test length(se) == 2
    @test all(se .> 0)

    ci = confint(m)
    @test size(ci) == (2, 2)
    @test all(ci[:, 1] .< ci[:, 2])

    yhat = predict(m)
    @test length(yhat) == n
end

@testset "Panel marginal effects" begin
    @testset "Pooled logit" begin
        rng = Random.Xoshiro(4001)
        N_g = 50; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        eta = 1.0 .* x1 .- 0.8 .* x2
        p = 1.0 ./ (1.0 .+ exp.(-eta))
        y = Float64.(rand(rng, n) .< p)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_logit(pd, :y, [:x1, :x2])

        me = marginal_effects(m)
        @test me isa MarginalEffects{Float64}
        @test length(me.effects) == 2  # intercept dropped (#544); x1, x2 remain
        @test me.varnames == ["x1", "x2"]
        @test all(me.se .> 0)
        # AME for x1 should be positive, x2 negative
        @test me.effects[1] > 0
        @test me.effects[2] < 0
        # AMEs should be smaller in magnitude than raw coefficients (attenuation by f(eta))
        @test abs(me.effects[1]) < abs(coef(m)[2])
        @test abs(me.effects[2]) < abs(coef(m)[3])
    end

    @testset "RE logit — attenuation" begin
        rng = Random.Xoshiro(4002)
        N_g = 50; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(1.0 .* randn(rng, N_g), inner=T_p)
        eta = alpha .+ 0.8 .* x1
        p = 1.0 ./ (1.0 .+ exp.(-eta))
        y = Float64.(rand(rng, n) .< p)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_logit(pd, :y, [:x1]; model=:re, max_iter=300)

        me = marginal_effects(m)
        @test me isa MarginalEffects{Float64}
        @test length(me.effects) == 1  # intercept dropped; x1 only
        @test me.varnames == ["x1"]
        @test all(me.se .> 0)
        # AME for x1 should be positive
        @test me.effects[1] > 0
        # Effects should be smaller than coefficients (attenuation)
        @test abs(me.effects[1]) < abs(coef(m)[2])
    end

    @testset "FE logit" begin
        rng = Random.Xoshiro(4003)
        N_g = 100; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        eta = alpha .+ 0.8 .* x1 .- 0.5 .* x2
        p = 1.0 ./ (1.0 .+ exp.(-eta))
        y = Float64.(rand(rng, n) .< p)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_logit(pd, :y, [:x1, :x2]; model=:fe)

        me = marginal_effects(m)
        @test me isa MarginalEffects{Float64}
        @test length(me.effects) == 2  # no intercept in FE
        @test all(me.se .> 0)
        @test me.effects[1] > 0  # x1 positive
        @test me.effects[2] < 0  # x2 negative
    end

    @testset "Pooled probit" begin
        rng = Random.Xoshiro(4004)
        N_g = 50; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        d = Normal()
        eta = 0.8 .* x1 .- 0.5 .* x2
        p = cdf.(d, eta)
        y = Float64.(rand(rng, n) .< p)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_probit(pd, :y, [:x1, :x2])

        me = marginal_effects(m)
        @test me isa MarginalEffects{Float64}
        @test length(me.effects) == 2  # intercept dropped; x1, x2
        @test me.varnames == ["x1", "x2"]
        @test all(me.se .> 0)
        @test me.effects[1] > 0
        @test me.effects[2] < 0
        @test abs(me.effects[1]) < abs(coef(m)[2])
    end

    @testset "CRE logit — only original vars" begin
        rng = Random.Xoshiro(4005)
        N_g = 50; T_p = 10; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        x1 = randn(rng, n)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        eta = alpha .+ 1.0 .* x1
        p = 1.0 ./ (1.0 .+ exp.(-eta))
        y = Float64.(rand(rng, n) .< p)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)
        m = estimate_panel_logit(pd, :y, [:x1]; model=:cre, max_iter=300)

        me = marginal_effects(m)
        @test me isa MarginalEffects{Float64}
        # CRE should only report original vars (not _cons and not _mean)
        @test length(me.effects) == 1
        @test all(me.se .> 0)
        @test me.effects[1] > 0
        @test !any(endswith("_mean"), me.varnames)
    end
end

@testset "Panel nonlinear -- display" begin
    rng = Random.Xoshiro(7788)
    N_g = 20; T_p = 5; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    y = Float64.(rand(rng, n) .< 0.5)
    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    m_logit = estimate_panel_logit(pd, :y, [:x1])
    m_probit = estimate_panel_probit(pd, :y, [:x1])

    # show() should work without error
    io = IOBuffer()
    show(io, m_logit)
    s_logit = String(take!(io))
    @test contains(s_logit, "Logit")
    @test contains(s_logit, "Pooled")

    show(io, m_probit)
    s_probit = String(take!(io))
    @test contains(s_probit, "Probit")
    @test contains(s_probit, "Pooled")
end

# =============================================================================
# T089 (#188): M-36 — xtprobit :fe rejected (incidental parameters)
# =============================================================================

@testset "T089 M-36: xtprobit :fe throws (incidental parameters)" begin
    rng = Random.Xoshiro(18936)
    N_g = 10; T_p = 8; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    y = Float64.(x1 .+ 0.5 .* randn(rng, n) .> 0)
    df = DataFrame(id=ids, t=ts, x1=x1, y=y)
    pd = xtset(df, :id, :t)

    err = try
        estimate_panel_probit(pd, :y, [:x1]; model=:fe)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("incidental parameters", err.msg)
end

# =============================================================================
# #543: FE conditional logit — conditional information, not the Bernoulli one
# =============================================================================

@testset "#543 FE conditional logit: invariance, convergence, SEs" begin
    rng = Random.Xoshiro(543543)
    N_g = 40; T_p = 8; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.9 .* x1 .+ alpha))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)
    m = estimate_panel_logit(pd, :y, [:x1]; model=:fe)

    # The conditional likelihood conditions the group level away, so shifting the
    # regressor within every group must leave BOTH the estimate and its SE alone.
    # The independent-Bernoulli Hessian used previously scaled with the level of x.
    pd_shift = xtset(DataFrame(id=ids, t=ts, x1=x1 .+ 8.0, y=y), :id, :t)
    m_shift = estimate_panel_logit(pd_shift, :y, [:x1]; model=:fe)
    @test isapprox(coef(m), coef(m_shift); atol=1e-6)
    @test isapprox(stderror(m), stderror(m_shift); rtol=1e-4)

    # Convergence is reported on the score, and Newton on the conditional
    # information reaches it in a handful of iterations.
    @test m.converged
    @test m.iterations < 50

    # Model-based SEs come from the conditional information; :cluster sandwiches it
    # with the per-group score meat, and the recorded cov_type is the one used.
    @test m.cov_type == :cluster                       # default
    m_ml = estimate_panel_logit(pd, :y, [:x1]; model=:fe, cov_type=:ols)
    @test m_ml.cov_type == :ols
    @test coef(m_ml) ≈ coef(m)
    @test stderror(m_ml)[1] > 0
    @test stderror(m_ml) != stderror(m)
end

# =============================================================================
# #542: RE/CRE cluster sandwich carries the pooled finite-sample correction
# =============================================================================

@testset "#542 RE cluster sandwich finite-sample correction" begin
    rng = Random.Xoshiro(542542)
    N_g = 20; T_p = 6; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(0.8 .* randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.8 .* x1 .+ alpha))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)

    m_cl = estimate_panel_logit(pd, :y, [:x1]; model=:re, cov_type=:cluster)
    m_ml = estimate_panel_logit(pd, :y, [:x1]; model=:re, cov_type=:ols)
    # Correction is G/(G-1)·(n-1)/(n-k) with k = length([β; log σ_u]); it only
    # scales the meat, so the sandwich stays distinct from the pure information
    @test all(stderror(m_cl) .> 0)
    @test stderror(m_cl) != stderror(m_ml)

    m_probit = estimate_panel_probit(pd, :y, [:x1]; model=:re, cov_type=:cluster)
    @test all(stderror(m_probit) .> 0)
end

@testset "#542 Louis information: exact marginal score and sane SEs" begin
    FD = MacroEconometricModels.ForwardDiff
    # (1) Fisher identity: the Louis score equals the AGH objective gradient (to
    # quadrature error) at an arbitrary point, and group scores sum to the total
    rng = Random.Xoshiro(1542)
    N_g = 12; T_p = 5; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    x1 = randn(rng, n)
    alpha = repeat(0.9 .* randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.4 .* x1 .+ alpha))))
    X_c = hcat(ones(n), x1); ug = sort(unique(ids))
    gobs = Dict(g => findall(==(g), ids) for g in ug)
    nodes, weights = MacroEconometricModels._gauss_hermite_nodes_weights(12)
    theta = [0.2, 0.5, -0.1]
    sc, info, Sg = MacroEconometricModels._re_logit_agh_score_info(theta, y, X_c, ug,
                                                                   gobs, nodes, weights)
    ll(th) = MacroEconometricModels._re_logit_agh_loglik(th, y, X_c, ug, gobs, nodes, weights)
    @test isapprox(sc, FD.gradient(ll, theta); atol=1e-4)
    @test vec(sum(Sg; dims=2)) ≈ sc atol=1e-12
    @test norm(info - info') < 1e-10
    @test isposdef(Symmetric((info .+ info') ./ 2))

    # (2) ddcg: SEs must respect the complete-data information bound. The pre-#542
    # AD-through-the-mode-search Hessian carried a spurious O(1e11) eigenvalue and
    # reported a slope SE BELOW the bound (z up to 2674 — mathematically impossible);
    # the truncated 8-iteration mode search also made the loglik jagged, so LBFGS
    # landed on pseudo-optima 20+ loglik units above the true optimum.
    ddcg = load_example(:ddcg)
    dfd = DataFrame(ddcg.data, ddcg.varnames)
    dfd.country = ddcg.group_names[ddcg.group_id]
    dfd.year = ddcg.time_id
    dfd = dfd[.!isnan.(dfd.y) .& .!isnan.(dfd.dem), :]
    dfd.lngdppc = dfd.y ./ 100
    pd2 = xtset(dfd, :country, :year)
    m = estimate_panel_logit(pd2, :dem, [:lngdppc]; model=:re)
    se = stderror(m)
    se_bound = 1 / sqrt(sum(abs2, dfd.lngdppc) / 4)
    @test m.converged
    @test se[2] > se_bound
    @test all(abs.(coef(m) ./ se) .< 50)
    # smooth objective, single optimum (multistart-verified); pin loosely
    @test isapprox(coef(m)[2], 1.85; atol=0.2)
    @test isapprox(m.sigma_u, 4.82; atol=0.3)
end

@testset "RPT-02 (#972): PanelLogitModel / PanelProbitModel header, banners & compat constructors" begin
    rng = Random.Xoshiro(9723)
    N_g = 25; T_p = 6; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    p = 1.0 ./ (1.0 .+ exp.(-(0.8 .* x1)))
    adopted = Float64.(rand(rng, n) .< p)
    df = DataFrame(id=ids, t=ts, x1=x1, adopted=adopted)
    pd = xtset(df, :id, :t)

    # Pooled logit (:cluster => Wald χ²) and (:ols => LR χ²)
    m_log_cl = estimate_panel_logit(pd, :adopted, [:x1]; model=:pooled, cov_type=:cluster)
    m_log_ols = estimate_panel_logit(pd, :adopted, [:x1]; model=:pooled, cov_type=:ols)
    @test m_log_cl.depvar == "adopted"
    @test m_log_ols.depvar == "adopted"

    s_cl = sprint(show, m_log_cl)
    @test occursin("Dependent variable", s_cl)
    @test occursin("adopted", s_cl)
    @test occursin("Sample", s_cl)
    @test occursin("1 – 6", s_cl)
    @test occursin("Obs per group", s_cl)
    @test occursin("6 / 6.0 / 6", s_cl)
    @test occursin("Log-likelihood", s_cl)
    @test occursin("Wald χ²", s_cl)
    @test occursin("Prob > χ²", s_cl)
    @test occursin("Yes", s_cl)
    @test !occursin(r"\b(?:true|false)\b", s_cl)

    s_ols = sprint(show, m_log_ols)
    @test occursin("LR χ²", s_ols)
    @test occursin("Prob > χ²", s_ols)

    # conf_level forwarding via report()
    io_log = IOBuffer()
    report(io_log, m_log_cl; conf_level=0.95)
    s_log_95 = String(take!(io_log))
    @test occursin("95% CI Low", s_log_95)
    @test occursin("95% CI High", s_log_95)

    # Probit with custom depvar + conf_level forwarding + non-convergence warning banner
    m_prob = estimate_panel_probit(pd, :adopted, [:x1]; model=:pooled, cov_type=:cluster)
    @test m_prob.depvar == "adopted"
    io_pr = IOBuffer()
    report(io_pr, m_prob; conf_level=0.95)
    s_pr_95 = String(take!(io_pr))
    @test occursin("Dependent variable", s_pr_95)
    @test occursin("adopted", s_pr_95)
    @test occursin("Log-likelihood", s_pr_95)
    @test occursin("Wald χ²", s_pr_95)
    @test occursin("Prob > χ²", s_pr_95)
    @test occursin("95% CI Low", s_pr_95)

    # Non-convergence banner warning + _yesno "No"
    m_nc_log = @test_logs (:warn, r"did not converge") match_mode=:any estimate_panel_logit(
        pd, :adopted, [:x1]; model=:pooled, max_iter=1, tol=1e-15)
    @test !m_nc_log.converged
    s_nc_log = sprint(show, m_nc_log)
    @test occursin("Warning: Convergence not achieved", s_nc_log)
    @test occursin("No", s_nc_log)

    m_nc_pr = @test_logs (:warn, r"did not converge") match_mode=:any estimate_panel_probit(
        pd, :adopted, [:x1]; model=:pooled, max_iter=1, tol=1e-15)
    @test !m_nc_pr.converged
    s_nc_pr = sprint(show, m_nc_pr)
    @test occursin("Warning: Convergence not achieved", s_nc_pr)
    @test occursin("No", s_nc_pr)

    # Backward-compatible 20-arg positional constructors
    m_log_20 = PanelLogitModel{Float64}(
        m_log_cl.beta, m_log_cl.vcov_mat, m_log_cl.y, m_log_cl.X, m_log_cl.fitted,
        m_log_cl.loglik, m_log_cl.loglik_null, m_log_cl.pseudo_r2, m_log_cl.aic, m_log_cl.bic,
        m_log_cl.sigma_u, m_log_cl.rho, m_log_cl.varnames, m_log_cl.method, m_log_cl.cov_type,
        m_log_cl.converged, m_log_cl.iterations, m_log_cl.n_obs, m_log_cl.n_groups, m_log_cl.data)
    @test m_log_20.depvar == "y"
    @test occursin("Dependent variable", sprint(show, m_log_20))

    m_pr_20 = PanelProbitModel{Float64}(
        m_prob.beta, m_prob.vcov_mat, m_prob.y, m_prob.X, m_prob.fitted,
        m_prob.loglik, m_prob.loglik_null, m_prob.pseudo_r2, m_prob.aic, m_prob.bic,
        m_prob.sigma_u, m_prob.rho, m_prob.varnames, m_prob.method, m_prob.cov_type,
        m_prob.converged, m_prob.iterations, m_prob.n_obs, m_prob.n_groups, m_prob.data)
    @test m_pr_20.depvar == "y"
    @test occursin("Dependent variable", sprint(show, m_pr_20))
end
