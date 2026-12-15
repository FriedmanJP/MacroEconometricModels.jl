# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, DataFrames, Distributions, Random, Statistics, LinearAlgebra
using StatsAPI: coef, vcov, predict, nobs, stderror, confint, loglikelihood, aic, bic, dof, islinear

@testset "estimate_panel_probit -- pooled & exact cluster score (RP-C4)" begin
    rng = Random.Xoshiro(7890)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n); x2 = randn(rng, n)

    d = Normal()
    eta = 0.8 .* x1 .- 0.5 .* x2
    y = Float64.(rand(rng, n) .< cdf.(d, eta))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y), :id, :t)

    m = estimate_panel_probit(pd, :y, [:x1, :x2])
    @test m isa PanelProbitModel{Float64} && m.method == :pooled && m.converged
    b = coef(m)
    @test length(b) == 3 && abs(b[2] - 0.8) < 0.4 && abs(b[3] + 0.5) < 0.4
    @test all(stderror(m) .> 0) && all(0 .<= predict(m) .<= 1)
    @test loglikelihood(m) < 0 && aic(m) > 0 && bic(m) > 0 && !islinear(m)

    # RP-C4: On pure i.i.d. data (zero clustering), cluster SE MUST converge to OLS/info SE
    # (old code omitted φ/(Φ(1-Φ)) and shrunk variance by 4.08x, ratio ≈ 0.50!)
    rng = Random.Xoshiro(7404)
    N_iid = 200; T_iid = 10; n_iid = N_iid * T_iid
    ids_i = repeat(1:N_iid, inner=T_iid); ts_i = repeat(1:T_iid, N_iid)
    x_i = randn(rng, n_iid)
    y_i = Float64.(rand(rng, n_iid) .< cdf.(d, 1.2 .* x_i))
    pd_i = xtset(DataFrame(id=ids_i, t=ts_i, x=x_i, y=y_i), :id, :t)
    m_ols = estimate_panel_probit(pd_i, :y, [:x]; model=:pooled, cov_type=:ols)
    m_cl  = estimate_panel_probit(pd_i, :y, [:x]; model=:pooled, cov_type=:cluster)
    ratio = stderror(m_cl) ./ stderror(m_ols)
    @test all(0.82 .< ratio .< 1.20)

    # Exact algebraic check against manual Probit score sandwich:
    #   s_i = [φ(η_i) / (Φ(η_i)(1 - Φ(η_i)))] * (y_i - Φ(η_i)) * x_i
    X_c = hcat(ones(n_iid), x_i)
    eta_hat = X_c * coef(m_cl)
    mu_hat = clamp.(cdf.(d, eta_hat), 1e-12, 1.0 - 1e-12)
    phi_hat = pdf.(d, eta_hat)
    w_hat = (phi_hat .^ 2) ./ (mu_hat .* (1.0 .- mu_hat))
    bread = inv(X_c' * Diagonal(w_hat) * X_c)
    s_resid = (phi_hat ./ (mu_hat .* (1.0 .- mu_hat))) .* (y_i .- mu_hat)
    meat = zeros(2, 2)
    for g in 1:N_iid
        idx = ((g - 1) * T_iid + 1):(g * T_iid)
        sg = X_c[idx, :]' * s_resid[idx]
        meat .+= sg * sg'
    end
    scale = (N_iid / (N_iid - 1)) * ((n_iid - 1) / (n_iid - 2))
    V_ref = scale .* (bread * meat * bread)
    @test vcov(m_cl) ≈ V_ref rtol=1e-9

    # M-8: invalid cov_type rejected cleanly
    @test_throws ArgumentError estimate_panel_probit(pd_i, :y, [:x]; cov_type=:bogus)
    @test_throws ArgumentError estimate_panel_probit(pd_i, :y, [:x]; cov_type=:twoway)
end

@testset "estimate_panel_probit -- RE & CRE Adaptive GH + Louis info (RP-H3)" begin
    FD = MacroEconometricModels.ForwardDiff
    ghnw = MacroEconometricModels._gauss_hermite_nodes_weights
    agh = MacroEconometricModels._re_probit_agh_loglik
    sc_info = MacroEconometricModels._re_probit_agh_score_info

    # Moderate sigma_u = 0.8 baseline
    rng = Random.Xoshiro(1122)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n)
    alpha = repeat(0.8 .* randn(rng, N_g), inner=T_p)
    d = Normal()
    y = Float64.(rand(rng, n) .< cdf.(d, alpha .+ 0.6 .* x1))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=y), :id, :t)

    m = estimate_panel_probit(pd, :y, [:x1]; model=:re)
    @test m isa PanelProbitModel{Float64} && m.method == :re && m.converged
    @test m.sigma_u > 0 && 0 < m.rho < 1 && coef(m)[2] > 0 && all(stderror(m) .> 0)

    # Fisher identity: Louis score matches ForwardDiff gradient of AGH probit loglik
    X_c = hcat(ones(n), x1); ug = sort(unique(ids))
    gobs = Dict(g => findall(==(g), ids) for g in ug)
    nodes, weights = ghnw(12)
    th0 = [0.1, 0.5, -0.2]
    sc, info, Sg = sc_info(th0, y, X_c, ug, gobs, nodes, weights)
    ll(th) = agh(th, y, X_c, ug, gobs, nodes, weights)
    @test isapprox(sc, FD.gradient(ll, th0); atol=1e-4)
    @test vec(sum(Sg; dims=2)) ≈ sc atol=1e-12
    @test norm(info - info') < 1e-10
    @test isposdef(Symmetric((info .+ info') ./ 2))

    # RP-H3: Large sigma_u = 3.0 where old non-adaptive GH + steepest ascent stalled at 1.84 with ||grad||=0.153!
    rng = Random.Xoshiro(7405)
    N2 = 120; Tp2 = 8; n2 = N2 * Tp2
    ids2 = repeat(1:N2, inner=Tp2); ts2 = repeat(1:Tp2, N2)
    x2 = randn(rng, n2)
    a2 = repeat(3.0 .* randn(rng, N2), inner=Tp2)
    y2 = Float64.(rand(rng, n2) .< cdf.(d, a2 .+ 0.7 .* x2))
    pd2 = xtset(DataFrame(id=ids2, t=ts2, x1=x2, y=y2), :id, :t)

    m2 = estimate_panel_probit(pd2, :y, [:x1]; model=:re)
    @test m2.converged
    @test abs(m2.sigma_u - 3.0) < 0.7
    @test abs(coef(m2)[2] - 0.7) < 0.35
    Xc2 = hcat(ones(n2), x2); ug2 = sort(unique(ids2))
    gobs2 = Dict(g => findall(==(g), ids2) for g in ug2)
    nll2(th) = -agh(th, y2, Xc2, ug2, gobs2, nodes, weights)
    @test norm(FD.gradient(nll2, vcat(coef(m2), log(m2.sigma_u)))) < 1e-4

    # Cluster vs OLS SEs both positive and distinct on RE probit
    m2_ols = estimate_panel_probit(pd2, :y, [:x1]; model=:re, cov_type=:ols)
    @test all(stderror(m2_ols) .> 0) && stderror(m2) != stderror(m2_ols)

    # Honest convergence: max_iter = 1 MUST set converged == false
    m_nc = @test_logs (:warn, r"did not converge") match_mode=:any estimate_panel_probit(
        pd2, :y, [:x1]; model=:re, max_iter=1, tol=1e-12)
    @test !m_nc.converged

    # CRE Probit (Mundlak): converged, FOC tight, includes _mean regressor, margins omit _mean
    mc = estimate_panel_probit(pd, :y, [:x1]; model=:cre)
    @test mc isa PanelProbitModel{Float64} && mc.method == :cre && mc.converged
    @test length(coef(mc)) == 3 && any(contains("_mean"), mc.varnames)
    @test all(stderror(mc) .> 0)
    me_cre = marginal_effects(mc)
    @test length(me_cre.effects) == 1 && !any(endswith("_mean"), me_cre.varnames)
    @test me_cre.effects[1] > 0 && all(me_cre.se .> 0)

    me_re = marginal_effects(m)
    @test length(me_re.effects) == 1 && me_re.effects[1] > 0
    @test abs(me_re.effects[1]) < abs(coef(m)[2]) && all(me_re.se .> 0)
end

@testset "estimate_panel_probit -- pooled marginal effects, FE throws (T089) & display (RPT-02)" begin
    rng = Random.Xoshiro(4004)
    N_g = 50; T_p = 10; n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p); ts = repeat(1:T_p, N_g)
    x1 = randn(rng, n); x2 = randn(rng, n)
    d = Normal()
    adopted = Float64.(rand(rng, n) .< cdf.(d, 0.8 .* x1 .- 0.5 .* x2))
    pd = xtset(DataFrame(id=ids, t=ts, x1=x1, x2=x2, adopted=adopted), :id, :t)

    m = estimate_panel_probit(pd, :adopted, [:x1, :x2])
    me = marginal_effects(m)
    @test me isa MarginalEffects{Float64} && me.varnames == ["x1", "x2"]
    @test all(me.se .> 0) && me.effects[1] > 0 && me.effects[2] < 0
    @test abs(me.effects[1]) < abs(coef(m)[2])

    # T089 M-36: xtprobit :fe rejected (incidental parameters)
    err = try
        estimate_panel_probit(pd, :adopted, [:x1]; model=:fe)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("incidental parameters", err.msg)

    # RPT-02 display, report, non-convergence banner, compat 20-arg constructor
    @test m.depvar == "adopted"
    s_pr = sprint(show, m)
    @test occursin("Probit", s_pr) && occursin("Pooled", s_pr)
    @test occursin("Dependent variable", s_pr) && occursin("adopted", s_pr)
    @test occursin("Log-likelihood", s_pr) && occursin("Wald χ²", s_pr) && occursin("Prob > χ²", s_pr)

    io_pr = IOBuffer(); report(io_pr, m; conf_level=0.95)
    s_95 = String(take!(io_pr))
    @test occursin("95% CI Low", s_95) && occursin("95% CI High", s_95)

    m_nc_pr = @test_logs (:warn, r"did not converge") match_mode=:any estimate_panel_probit(
        pd, :adopted, [:x1]; model=:pooled, max_iter=1, tol=1e-15)
    @test !m_nc_pr.converged
    s_nc = sprint(show, m_nc_pr)
    @test occursin("Warning: Convergence not achieved", s_nc) && occursin("No", s_nc)

    m_pr_20 = PanelProbitModel{Float64}(
        m.beta, m.vcov_mat, m.y, m.X, m.fitted,
        m.loglik, m.loglik_null, m.pseudo_r2, m.aic, m.bic,
        m.sigma_u, m.rho, m.varnames, m.method, m.cov_type,
        m.converged, m.iterations, m.n_obs, m.n_groups, m.data)
    @test m_pr_20.depvar == "y" && occursin("Dependent variable", sprint(show, m_pr_20))
end
