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

    b = coef(m)
    @test length(b) == 3
    @test abs(b[2] - 1.0) < 0.4
    @test abs(b[3] + 0.8) < 0.4

    se = stderror(m)
    @test all(se .> 0)
    @test all(0 .<= predict(m) .<= 1)
    @test loglikelihood(m) < 0 && aic(m) > 0 && bic(m) > 0

    # M-8: invalid cov_type rejected cleanly
    @test_throws ArgumentError estimate_panel_logit(pd, :y, [:x1]; cov_type=:bogus)
    @test_throws ArgumentError estimate_panel_logit(pd, :y, [:x1]; cov_type=:twoway)
end

@testset "estimate_panel_logit -- FE (conditional)" begin
    rng = Random.Xoshiro(5678)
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

    @test m isa PanelLogitModel{Float64}
    @test m.method == :fe
    @test m.converged
    b = coef(m)
    @test length(b) == 2
    @test abs(b[1] - 0.8) < 0.5
    @test abs(b[2] + 0.5) < 0.5
    @test m.sigma_u === nothing && m.rho === nothing
    @test all(stderror(m) .> 0)
    @test m.n_groups <= N_g

    # M-8: time-invariant column in FE conditional logit is omitted cleanly (no singular crash / zero beta)
    ti = repeat(randn(rng, N_g), inner=T_p)
    df_ti = DataFrame(id=ids, t=ts, x1=x1, ti=ti, x2=x2, y=y)
    m_ti = estimate_panel_logit(xtset(df_ti, :id, :t), :y, [:x1, :ti, :x2]; model=:fe)
    @test m_ti.converged
    @test coef(m_ti)[2] == 0.0 && stderror(m_ti)[2] == 0.0
    @test coef(m_ti)[[1, 3]] ≈ coef(m) atol=1e-6

    # EMP-137: dropped constant groups excluded from y/X/fitted so length(predict) == nobs
    y_deg = copy(y)
    y_deg[1:T_p] .= 1.0                    # group 1: all 1s
    y_deg[(T_p + 1):(2 * T_p)] .= 0.0      # group 2: all 0s
    m_deg = estimate_panel_logit(xtset(DataFrame(id=ids, t=ts, x1=x1, y=y_deg), :id, :t),
                                 :y, [:x1]; model=:fe)
    @test length(predict(m_deg)) == nobs(m_deg)
    @test size(m_deg.X, 1) == nobs(m_deg)
    @test length(m_deg.y) == nobs(m_deg)
    @test all(0.0 .<= predict(m_deg) .<= 1.0)

    # EMP-137: overflow-free conditional loglik_null at T_g = 1030 (binomial overflows Float64)
    rng = Random.Xoshiro(1370)
    T_big = 1030
    ids_b = repeat(1:2, inner=T_big)
    ts_b = repeat(1:T_big, 2)
    xb = randn(rng, 2 * T_big)
    yb = vcat(repeat([0.0, 1.0], div(T_big, 2)), repeat([1.0, 0.0], div(T_big, 2)))
    m_big = estimate_panel_logit(xtset(DataFrame(id=ids_b, t=ts_b, x1=xb, y=yb), :id, :t),
                                 :y, [:x1]; model=:fe)
    @test isfinite(m_big.loglik_null)
    @test m_big.loglik_null < 0.0
    @test isfinite(m_big.pseudo_r2) && m_big.pseudo_r2 < 1.0
end

@testset "FE clogit log-space DP stability (T088)" begin
    dp = MacroEconometricModels._clogit_dp_logsum
    ld, p = dp(reshape([1000.0, 1001.0], 2, 1), [1.0], 1)
    @test isfinite(ld)
    @test isapprox(ld, 1001.3132616875182; atol=1e-9)
    @test isapprox(p, [0.2689414213699951, 0.7310585786300049]; atol=1e-8)
    @test all(isfinite, p) && isapprox(sum(p), 1.0)

    rng = Random.Xoshiro(88); eta = randn(rng, 5) .* 0.5
    ld5, p5 = dp(reshape(eta, 5, 1), [1.0], 2)
    subs = [(i, j) for i in 1:5 for j in (i+1):5]
    denom_bf = sum(exp(eta[i] + eta[j]) for (i, j) in subs)
    @test isapprox(ld5, log(denom_bf); atol=1e-10)
    for t in 1:5
        gt = sum(exp(eta[i] + eta[j]) for (i, j) in subs if t == i || t == j)
        @test isapprox(p5[t], gt / denom_bf; atol=1e-10)
    end

    rng = Random.Xoshiro(880); N_g = 60; T_p = 8; nn = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, nn)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, nn) .< 1.0 ./ (1.0 .+ exp.(-(alpha .+ 0.7 .* x1))))
    m1 = estimate_panel_logit(xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t), :y, [:x1]; model=:fe)
    m2 = estimate_panel_logit(xtset(DataFrame(id=ids, t=ts, x1=50.0 .* x1, y=y), :id, :t), :y, [:x1]; model=:fe)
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
    @test m.converged && all(stderror(m) .> 0)

    X_c = hcat(ones(nn), x1); ug = sort(unique(ids))
    gobs = Dict(g => findall(==(g), ids) for g in ug)
    nodes, weights = ghnw(12)
    nll(th) = -agh(th, y, X_c, ug, gobs, nodes, weights)
    @test norm(FD.gradient(nll, vcat(coef(m), log(m.sigma_u)))) < 1e-4

    rng = Random.Xoshiro(3072); N2 = 150; Tp2 = 8; n2 = N2 * Tp2
    ids2 = repeat(1:N2, inner=Tp2)
    x2 = randn(rng, n2); a2 = repeat(randn(rng, N2) .* 3.0, inner=Tp2)
    y2 = Float64.(rand(rng, n2) .< 1.0 ./ (1.0 .+ exp.(-(a2 .+ 0.5 .* x2))))
    Xc2 = hcat(ones(n2), x2); ug2 = sort(unique(ids2))
    gobs2 = Dict(g => findall(==(g), ids2) for g in ug2)
    theta_true = [0.0, 0.5, log(3.0)]
    n12, w12 = ghnw(12); n60, w60 = ghnw(60)
    ll_ref = agh(theta_true, y2, Xc2, ug2, gobs2, n60, w60)
    ll_agh12 = agh(theta_true, y2, Xc2, ug2, gobs2, n12, w12)
    ll_fix12 = fixed(theta_true, y2, Xc2, ids2, ug2, gobs2, n12, w12)[1]
    @test abs(ll_agh12 - ll_ref) < 0.05
    @test abs(ll_fix12 - ll_ref) > 10 * abs(ll_agh12 - ll_ref)

    mc = estimate_panel_logit(pd, :y, [:x1]; model=:cre)
    @test mc.converged && all(stderror(mc) .> 0) && loglikelihood(mc) < 0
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

    for ls in (-1e4, -700.0, -340.0, -20.0, 0.0, 20.0, 340.0, 700.0, 1e4),
        s  in (1.0, 1e2, 1e3, 1e4, 1e6)
        th = [-0.3 * s, 0.9 * s, ls]
        @test isfinite(nll(th))
        @test all(isfinite, FD.gradient(nll, th))
    end

    b0 = [-0.3, 0.9]
    eta0 = X_c * b0
    pooled_ll = sum(y .* eta0 .- log1p.(exp.(eta0)))
    @test agh(vcat(b0, -40.0), y, X_c, ug, gobs, nodes, weights) ≈ pooled_ll rtol=1e-8
    deep = [agh(vcat(b0, ls), y, X_c, ug, gobs, nodes, weights) for ls in (-340.0, -1e3, -1e4)]
    @test all(d -> d ≈ pooled_ll, deep)

    ddcg = load_example(:ddcg)
    dfd = DataFrame(ddcg.data, ddcg.varnames)
    dfd.country = ddcg.group_names[ddcg.group_id]
    dfd.year = ddcg.time_id
    dfd = dfd[.!isnan.(dfd.y) .& .!isnan.(dfd.dem), :]
    dfd.lngdppc = dfd.y ./ 100
    pd_ddcg = xtset(dfd, :country, :year)
    m_re = estimate_panel_logit(pd_ddcg, :dem, [:lngdppc]; model=:re, tol=1e-12)
    @test m_re.converged && loglikelihood(m_re) < 0 && m_re.sigma_u > 0
end

@testset "estimate_panel_logit -- RE, CRE, StatsAPI & marginal effects" begin
    rng = Random.Xoshiro(9012)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(1.0 .* randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(alpha .+ 0.8 .* x1))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)

    m_re = estimate_panel_logit(pd, :y, [:x1]; model=:re, max_iter=300)
    @test m_re isa PanelLogitModel{Float64} && m_re.method == :re
    @test m_re.sigma_u > 0 && 0 < m_re.rho < 1
    @test length(coef(m_re)) == 2 && coef(m_re)[2] > 0 && all(stderror(m_re) .> 0)
    @test m_re.n_obs == n && m_re.n_groups == N_g

    m_cre = estimate_panel_logit(pd, :y, [:x1]; model=:cre, max_iter=300)
    @test m_cre.method == :cre && length(coef(m_cre)) == 3
    @test any(contains("_mean"), m_cre.varnames) && m_cre.sigma_u >= 0

    m_p = estimate_panel_logit(pd, :y, [:x1])
    @test size(vcov(m_p)) == (2, 2) && nobs(m_p) == n && dof(m_p) == 2 && !islinear(m_p)
    ci = confint(m_p)
    @test size(ci) == (2, 2) && all(ci[:, 1] .< ci[:, 2])

    # Marginal effects across pooled, RE, FE, CRE
    me_p = marginal_effects(m_p)
    @test me_p isa MarginalEffects{Float64} && me_p.varnames == ["x1"]
    @test me_p.effects[1] > 0 && abs(me_p.effects[1]) < abs(coef(m_p)[2]) && all(me_p.se .> 0)

    me_re = marginal_effects(m_re)
    @test me_re.varnames == ["x1"] && me_re.effects[1] > 0
    @test abs(me_re.effects[1]) < abs(coef(m_re)[2]) && all(me_re.se .> 0)

    m_fe = estimate_panel_logit(pd, :y, [:x1]; model=:fe)
    @test_throws ArgumentError marginal_effects(m_fe)

    me_cre = marginal_effects(m_cre)
    @test length(me_cre.effects) == 1 && !any(endswith("_mean"), me_cre.varnames)
    @test me_cre.effects[1] > 0 && all(me_cre.se .> 0)
end

@testset "#543 FE conditional logit: invariance, convergence, SEs" begin
    rng = Random.Xoshiro(543543)
    N_g = 40; T_p = 8; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.9 .* x1 .+ alpha))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)
    m = estimate_panel_logit(pd, :y, [:x1]; model=:fe)

    pd_shift = xtset(DataFrame(id=ids, t=ts, x1=x1 .+ 8.0, y=y), :id, :t)
    m_shift = estimate_panel_logit(pd_shift, :y, [:x1]; model=:fe)
    @test isapprox(coef(m), coef(m_shift); atol=1e-6)
    @test isapprox(stderror(m), stderror(m_shift); rtol=1e-4)
    @test m.converged && m.iterations < 50 && m.cov_type == :cluster

    m_ml = estimate_panel_logit(pd, :y, [:x1]; model=:fe, cov_type=:ols)
    @test m_ml.cov_type == :ols && coef(m_ml) ≈ coef(m)
    @test stderror(m_ml)[1] > 0 && stderror(m_ml) != stderror(m)
end

@testset "#542 Louis information & RE cluster sandwich" begin
    FD = MacroEconometricModels.ForwardDiff
    rng = Random.Xoshiro(1542)
    N_g = 12; T_p = 5; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(0.9 .* randn(rng, N_g), inner=T_p)
    y = Float64.(rand(rng, n) .< 1 ./ (1 .+ exp.(-(0.4 .* x1 .+ alpha))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)

    m_cl = estimate_panel_logit(pd, :y, [:x1]; model=:re, cov_type=:cluster)
    m_ml = estimate_panel_logit(pd, :y, [:x1]; model=:re, cov_type=:ols)
    @test all(stderror(m_cl) .> 0) && stderror(m_cl) != stderror(m_ml)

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
    @test m.converged && se[2] > se_bound && all(abs.(coef(m) ./ se) .< 50)
    @test isapprox(coef(m)[2], 1.85; atol=0.2)
    @test isapprox(m.sigma_u, 4.82; atol=0.3)
end

@testset "RPT-02 (#972): PanelLogitModel display, banners & compat constructor" begin
    rng = Random.Xoshiro(9723)
    N_g = 25; T_p = 6; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    adopted = Float64.(rand(rng, n) .< 1.0 ./ (1.0 .+ exp.(-(0.8 .* x1))))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, adopted=adopted), :id, :t)

    m_log_cl = estimate_panel_logit(pd, :adopted, [:x1]; model=:pooled, cov_type=:cluster)
    m_log_ols = estimate_panel_logit(pd, :adopted, [:x1]; model=:pooled, cov_type=:ols)
    @test m_log_cl.depvar == "adopted" && m_log_ols.depvar == "adopted"

    s_cl = sprint(show, m_log_cl)
    @test occursin("Logit", s_cl) && occursin("Pooled", s_cl)
    @test occursin("Dependent variable", s_cl) && occursin("adopted", s_cl)
    @test occursin("Sample", s_cl) && occursin("1 – 6", s_cl)
    @test occursin("Obs per group", s_cl) && occursin("6 / 6.0 / 6", s_cl)
    @test occursin("Log-likelihood", s_cl) && occursin("Wald χ²", s_cl) && occursin("Prob > χ²", s_cl)
    @test occursin("Yes", s_cl) && !occursin(r"\b(?:true|false)\b", s_cl)
    @test occursin("LR χ²", sprint(show, m_log_ols))

    io_log = IOBuffer(); report(io_log, m_log_cl; conf_level=0.95)
    s_log_95 = String(take!(io_log))
    @test occursin("95% CI Low", s_log_95) && occursin("95% CI High", s_log_95)

    m_nc_log = @test_logs (:warn, r"did not converge") match_mode=:any estimate_panel_logit(
        pd, :adopted, [:x1]; model=:pooled, max_iter=1, tol=1e-15)
    @test !m_nc_log.converged
    s_nc_log = sprint(show, m_nc_log)
    @test occursin("Warning: Convergence not achieved", s_nc_log) && occursin("No", s_nc_log)

    m_log_20 = PanelLogitModel{Float64}(
        m_log_cl.beta, m_log_cl.vcov_mat, m_log_cl.y, m_log_cl.X, m_log_cl.fitted,
        m_log_cl.loglik, m_log_cl.loglik_null, m_log_cl.pseudo_r2, m_log_cl.aic, m_log_cl.bic,
        m_log_cl.sigma_u, m_log_cl.rho, m_log_cl.varnames, m_log_cl.method, m_log_cl.cov_type,
        m_log_cl.converged, m_log_cl.iterations, m_log_cl.n_obs, m_log_cl.n_groups, m_log_cl.data)
    @test m_log_20.depvar == "y" && occursin("Dependent variable", sprint(show, m_log_20))
end
