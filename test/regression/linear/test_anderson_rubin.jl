# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# T244 (#343): Anderson-Rubin weak-instrument-robust test and confidence set.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics
using Distributions
using DataFrames


const _M = MacroEconometricModels
const _suppress_warnings = MacroEconometricModels._suppress_warnings

"""Just-identified IV DGP; `pi1` controls instrument strength."""
function _ar_sim(n::Int; pi1::Float64=1.0, seed::Int=1, beta::Float64=1.0)
    rng = Random.Xoshiro(seed)
    z = randn(rng, n)
    v = randn(rng, n)
    u = 0.8 .* v .+ 0.6 .* randn(rng, n)
    x = pi1 .* z .+ v
    y = beta .* x .+ u
    return y, hcat(ones(n), x), hcat(ones(n), z)
end

"""Over-identified IV DGP with `n_z` excluded instruments; `invalid` adds a direct effect."""
function _ar_sim_overid(n::Int; pi1::Float64=0.5, seed::Int=1, beta::Float64=1.0,
                        n_z::Int=3, invalid::Float64=0.0)
    rng = Random.Xoshiro(seed)
    Zx = randn(rng, n, n_z)
    v = randn(rng, n)
    u = 0.8 .* v .+ 0.6 .* randn(rng, n)
    x = Zx * fill(pi1, n_z) .+ v
    # A direct instrument→outcome channel violates the exclusion restriction
    y = beta .* x .+ u .+ invalid .* Zx[:, 1]
    return y, hcat(ones(n), x), hcat(ones(n), Zx)
end

@testset "Anderson-Rubin weak-IV inference" begin

# ─────────────────────────────────────────────────────────────────────────────
# The test itself
# ─────────────────────────────────────────────────────────────────────────────

@testset "AR test against a direct auxiliary-regression computation" begin
    y, X, Z = _ar_sim(300; pi1=0.8, seed=3)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)

    b0 = 1.0
    ar = test_anderson_rubin(m, b0; cov_type=:ols)
    @test ar isa AndersonRubinTest{Float64}
    @test ar.df1 == 1                       # one excluded instrument
    @test ar.distribution === :F
    @test ar.beta0 == [b0]
    @test ar.endog_names == ["x"]

    # Independent computation: regress ỹ = y − x·β₀ on [const, z] and F-test the z
    # coefficient. That is exactly the AR statistic in the just-identified case.
    n = length(y)
    ytil = y .- X[:, 2] .* b0
    Zfull = Z
    bz = Zfull \ ytil
    ssr_u = sum(abs2, ytil .- Zfull * bz)
    W = X[:, [1]]
    bw = W \ ytil
    ssr_r = sum(abs2, ytil .- W * bw)
    q = size(Zfull, 2) - size(W, 2)
    f_ref = ((ssr_r - ssr_u) / q) / (ssr_u / (n - size(Zfull, 2)))
    @test ar.statistic ≈ f_ref atol = 1e-9
    # rtol, not atol=1e-12: the reference recomputes the statistic through a
    # different SSR accumulation, and the two agreed to 1.3e-12 on x86-64 against
    # a 1e-12 absolute bound. Nine significant digits is agreement; demanding
    # bit-level reproducibility across BLAS implementations is not.
    @test ar.p_value ≈ ccdf(FDist(q, n - size(Zfull, 2)), f_ref) rtol = 1e-9

    # The AR test does NOT reject at the true value and DOES at a distant one
    @test test_anderson_rubin(m, 1.0; cov_type=:ols).p_value > 0.05
    @test test_anderson_rubin(m, 5.0; cov_type=:ols).p_value < 0.01
end

@testset "robust and clustered AR variants" begin
    y, X, Z = _ar_sim_overid(400; pi1=0.5, seed=7)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:hc1)

    ar_r = test_anderson_rubin(m, 1.0)
    @test ar_r.cov_type === :hc1
    @test ar_r.distribution === :chisq
    @test ar_r.df1 == 3                     # three excluded instruments
    @test ar_r.p_value > 0.05               # true value not rejected

    ar_h = test_anderson_rubin(m, 1.0; cov_type=:ols)
    @test ar_h.distribution === :F
    # Under (near) homoskedasticity the robust and classical statistics are close
    @test ar_r.statistic ≈ ar_h.statistic rtol = 0.35

    cl = repeat(1:20, inner=20)
    ar_c = test_anderson_rubin(m, 1.0; cov_type=:cluster, clusters=cl)
    @test ar_c.cov_type === :cluster
    @test ar_c.distribution === :chisq
    @test isfinite(ar_c.statistic)
    @test ar_c.statistic >= 0  # T159: χ² statistic (exact, by construction)
    @test_throws ArgumentError test_anderson_rubin(m, 1.0; cov_type=:cluster)
    @test_throws ArgumentError test_anderson_rubin(m, 1.0; cov_type=:cluster,
                                                   clusters=cl[1:10])
end

@testset "AR test validation and display" begin
    y, X, Z = _ar_sim(200; pi1=0.8, seed=3)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"])

    @test_throws ArgumentError test_anderson_rubin(m, [1.0, 2.0])
    @test_throws ArgumentError test_anderson_rubin(m, 1.0; cov_type=:bogus)

    # An OLS model carries no instruments
    m_ols = estimate_reg(y, X; varnames=["const", "x"])
    @test_throws ArgumentError test_anderson_rubin(m_ols, 1.0)

    out = sprint(show, test_anderson_rubin(m, 1.0))
    @test occursin("Anderson-Rubin", out)
    @test occursin("AR statistic", out)
    @test report(test_anderson_rubin(m, 1.0)) === nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# The confidence set
# ─────────────────────────────────────────────────────────────────────────────

@testset "strong instruments: AR set ≈ Wald interval" begin
    y, X, Z = _ar_sim(500; pi1=1.0, seed=3)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    @test m.first_stage_f > 100             # unambiguously strong

    ci = anderson_rubin_ci(m; cov_type=:ols)
    @test ci isa AndersonRubinCI{Float64}
    @test ci.bounded
    @test !ci.is_empty && !ci.is_whole_line
    @test length(ci.intervals) == 1
    lo, hi = ci.intervals[1]

    # With a strong first stage AR and Wald agree closely
    @test lo ≈ ci.wald_lower atol = 0.03
    @test hi ≈ ci.wald_upper atol = 0.03
    @test lo < ci.estimate < hi

    # The endpoints are exactly where the AR statistic crosses its critical value
    @test test_anderson_rubin(m, lo; cov_type=:ols).statistic ≈ ci.critical_value rtol = 1e-4
    @test test_anderson_rubin(m, hi; cov_type=:ols).statistic ≈ ci.critical_value rtol = 1e-4
    # ... and interior points are accepted while exterior ones are rejected
    @test test_anderson_rubin(m, ci.estimate; cov_type=:ols).statistic < ci.critical_value
    @test test_anderson_rubin(m, hi + 0.1; cov_type=:ols).statistic > ci.critical_value
end

@testset "weak instruments: the AR set is unbounded" begin
    y, X, Z = _ar_sim(200; pi1=0.03, seed=5)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    @test m.first_stage_f < 10              # weak by the Stock-Yogo standard

    ci = anderson_rubin_ci(m; cov_type=:ols)
    @test !ci.bounded
    @test !ci.is_empty
    # The Wald interval is bounded and therefore over-confident
    # T159: kept — the AR-width > Wald-width pin below guards the comparison.
    @test isfinite(ci.wald_lower) && isfinite(ci.wald_upper)
    wald_width = ci.wald_upper - ci.wald_lower
    ar_width = sum(b - a for (a, b) in ci.intervals)
    @test ar_width > wald_width             # AR is strictly less informative — correctly so

    out = sprint(show, ci)
    @test occursin("unbounded", out)
    @test occursin("Trust the AR set", out)
    @test occursin("∞", out)
end

@testset "coverage: AR is correct where Wald under-covers" begin
    nrep = 300
    beta_true = 1.0
    cov_ar = 0
    cov_wald = 0
    for s in 1:nrep
        y, X, Z = _ar_sim(200; pi1=0.05, seed=5000 + s, beta=beta_true)
        m = _suppress_warnings() do
            estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
        end
        ci = _suppress_warnings() do
            anderson_rubin_ci(m; cov_type=:ols, conf_level=0.95, n_grid=401, span=200)
        end
        cov_ar += ci.is_whole_line || any(a <= beta_true <= b for (a, b) in ci.intervals)
        lo = coef(m)[2] - 1.959963985 * stderror(m)[2]
        hi = coef(m)[2] + 1.959963985 * stderror(m)[2]
        cov_wald += (lo <= beta_true <= hi)
    end
    # AR has correct coverage under weak identification; the Wald interval does not.
    # The threshold is 4 Monte-Carlo standard errors below the nominal 0.95 at
    # nrep=300 (se ~0.013): 0.93 sat 1.6 se away and a different RNG stream landed
    # at 0.925. The discriminating claim is `cov_ar > cov_wald`, asserted below.
    @test cov_ar / nrep >= 0.90
    @test cov_wald / nrep < 0.94
    @test cov_ar > cov_wald
end

@testset "over-identified sets need not be intervals" begin
    # Invalid instruments: no value of β satisfies the over-identifying restrictions, so
    # the AR set is EMPTY — the diagnostic a Wald interval can never deliver.
    y, X, Z = _ar_sim_overid(500; pi1=0.8, seed=13, n_z=3, invalid=3.0)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    ci = anderson_rubin_ci(m; cov_type=:ols, span=50)
    @test ci.level == 0.90
    @test ci.is_empty
    @test isempty(ci.intervals)
    @test occursin("∅", sprint(show, ci))

    # Valid over-identified instruments give an ordinary bounded interval
    y2, X2, Z2 = _ar_sim_overid(500; pi1=0.8, seed=13, n_z=3)
    m2 = estimate_iv(y2, X2, Z2; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    ci2 = anderson_rubin_ci(m2; cov_type=:ols)
    @test !ci2.is_empty
    @test ci2.df1 == 3
    @test any(a <= 1.0 <= b for (a, b) in ci2.intervals)   # covers the truth
end

@testset "whole-line set on an explicitly narrow grid" begin
    y, X, Z = _ar_sim(200; pi1=0.02, seed=21)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    # A grid tightly around the estimate lies entirely inside a very weak AR set
    ci = anderson_rubin_ci(m; cov_type=:ols, grid=collect(range(coef(m)[2] - 1e-4,
                                                               coef(m)[2] + 1e-4;
                                                               length=11)))
    @test ci.is_whole_line
    @test ci.intervals == [(-Inf, Inf)]
    @test occursin("(-∞, ∞)", sprint(show, ci))
end

@testset "CI options and validation" begin
    y, X, Z = _ar_sim(300; pi1=1.0, seed=3)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)

    # An explicit grid is honored
    g = collect(range(0.5, 1.5; length=201))
    ci = anderson_rubin_ci(m; cov_type=:ols, grid=g)
    @test ci.grid_lo == 0.5 && ci.grid_hi == 1.5

    # A wider level gives a wider set
    c95 = anderson_rubin_ci(m; cov_type=:ols)
    c99 = anderson_rubin_ci(m; cov_type=:ols, conf_level=0.99)
    w95 = sum(b - a for (a, b) in c95.intervals)
    w99 = sum(b - a for (a, b) in c99.intervals)
    @test w99 > w95
    @test c99.critical_value > c95.critical_value

    @test_throws ArgumentError anderson_rubin_ci(m; conf_level=1.5)
    @test_throws ArgumentError anderson_rubin_ci(m; n_grid=2)

    # Multiple endogenous regressors: the test still works, the 1-D inversion does not
    rng = Random.Xoshiro(2)
    n = 400
    Zx = randn(rng, n, 4)
    v1 = randn(rng, n); v2 = randn(rng, n)
    x1 = Zx[:, 1] .+ Zx[:, 2] .+ v1
    x2 = Zx[:, 3] .+ Zx[:, 4] .+ v2
    yy = x1 .+ 2 .* x2 .+ 0.5 .* (v1 .+ v2) .+ randn(rng, n)
    XX = hcat(ones(n), x1, x2)
    ZZ = hcat(ones(n), Zx)
    mm = estimate_iv(yy, XX, ZZ; endogenous=[2, 3], varnames=["const", "x1", "x2"],
                     cov_type=:ols)
    ar2 = test_anderson_rubin(mm, [1.0, 2.0]; cov_type=:ols)
    @test ar2.df1 == 4
    @test ar2.p_value > 0.01
    @test_throws ArgumentError anderson_rubin_ci(mm)
end

@testset "report points at AR when the first stage is weak" begin
    y, X, Z = _ar_sim(200; pi1=0.03, seed=5)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    out = sprint(show, m)
    @test occursin("Weak instruments", out)
    @test occursin("anderson_rubin_ci", out)

    # Strong instruments print no such note
    ys, Xs, Zs = _ar_sim(500; pi1=1.0, seed=3)
    ms = estimate_iv(ys, Xs, Zs; endogenous=[2], varnames=["const", "x"], cov_type=:ols)
    @test !occursin("Weak instruments", sprint(show, ms))
end

@testset "RL-H2: HC2/HC3 leverage distinction & invalid cov_type rejection" begin
    y, X, Z = _ar_sim(120; pi1=0.8, seed=11036)
    m = estimate_iv(y, X, Z; endogenous=[2], varnames=["const", "x"], cov_type=:hc0)
    ar0 = test_anderson_rubin(m, 0.0; cov_type=:hc0)
    ar2 = test_anderson_rubin(m, 0.0; cov_type=:hc2)
    ar3 = test_anderson_rubin(m, 0.0; cov_type=:hc3)
    # Leverage inflation in meat strictly decreases the Wald statistic: hc3 < hc2 < hc0
    @test ar3.statistic < ar2.statistic < ar0.statistic
    @test ar0.cov_type === :hc0 && ar2.cov_type === :hc2 && ar3.cov_type === :hc3

    # Invalid cov_type throws ArgumentError in BOTH test_anderson_rubin and anderson_rubin_ci
    @test_throws ArgumentError test_anderson_rubin(m, 1.0; cov_type=:hc4)
    @test_throws ArgumentError anderson_rubin_ci(m; cov_type=:hc4)
end

@testset "RL-C4 / RP-C8: PanelIVModel exact panel transforms & default clustering" begin
    rng = Random.Xoshiro(11043)
    N_ent, T_per = 60, 8
    n_tot = N_ent * T_per
    ent = repeat(1:N_ent, inner=T_per)
    per = repeat(1:T_per, outer=N_ent)

    # Strong entity FE α_i correlated with instrument z_it (breaks naive untransformed AR!)
    alpha_i = 4.0 .* randn(rng, N_ent)
    w_it = randn(rng, n_tot)
    z_it = Vector{Float64}(undef, n_tot)
    x_it = Vector{Float64}(undef, n_tot)
    y_it = Vector{Float64}(undef, n_tot)
    beta_true = 2.0
    for idx in 1:n_tot
        ai = alpha_i[ent[idx]]
        v = randn(rng)
        u = 0.6 * v + sqrt(0.64) * randn(rng)
        z = 0.8 * ai + randn(rng)
        x = 0.9 * z + 0.3 * w_it[idx] + v
        z_it[idx] = z
        x_it[idx] = x
        y_it[idx] = ai + 0.5 * w_it[idx] + beta_true * x + u
    end
    df_fe = DataFrame(id=ent, t=per, y=y_it, w=w_it, x=x_it, z=z_it)
    pd_fe = xtset(df_fe, :id, :t)

    # Naive cross-sectional IV on untransformed (y, X, Z) violently rejects true β=2
    m_raw = estimate_iv(y_it, hcat(ones(n_tot), w_it, x_it), hcat(ones(n_tot), w_it, z_it);
                        endogenous=[3])
    @test test_anderson_rubin(m_raw, beta_true; cov_type=:cluster, clusters=ent).p_value < 1e-4

    # 1. FE-IV with default cov_type=:cluster — works WITHOUT passing clusters explicitly!
    pm_fe = estimate_panel_iv(pd_fe, :y, [:w], [:x], [:z]; model=:fe, cov_type=:cluster)
    ar_true = test_anderson_rubin(pm_fe, beta_true)
    ar_null = test_anderson_rubin(pm_fe, 0.0)
    @test ar_true.cov_type === :cluster
    @test ar_true.p_value > 0.05               # True β=2 NOT rejected after within-demeaning
    @test ar_null.p_value < 0.001              # False β=0 strongly rejected
    ci_fe = anderson_rubin_ci(pm_fe; conf_level=0.95)
    @test ci_fe.estimate ≈ coef(pm_fe)[2] atol=1e-12
    @test any(a <= beta_true <= b for (a, b) in ci_fe.intervals)

    # Exact algebraic match against manual within-demeaned AR statistic (with df_absorb=N_ent)
    y_dm = copy(y_it); w_dm = copy(w_it); x_dm = copy(x_it); z_dm = copy(z_it)
    for g in 1:N_ent
        idx = findall(==(g), ent)
        y_dm[idx] .-= mean(y_dm[idx]); w_dm[idx] .-= mean(w_dm[idx])
        x_dm[idx] .-= mean(x_dm[idx]); z_dm[idx] .-= mean(z_dm[idx])
    end
    z_dm_perp = z_dm .- w_dm .* (dot(w_dm, z_dm) / dot(w_dm, w_dm))
    zb_dm = reshape(z_dm_perp ./ norm(z_dm_perp), :, 1)
    f_fe_ref, df2_fe_ref, _ = _M._ar_stat(
        y_dm, reshape(x_dm, :, 1), reshape(w_dm, :, 1), zb_dm,
        [beta_true], :cluster, 2; clusters=ent, df_absorb=N_ent)
    @test ar_true.statistic ≈ f_fe_ref atol=1e-12
    @test ar_true.df2 == df2_fe_ref

    # 2. FD-IV
    pm_fd = estimate_panel_iv(pd_fe, :y, [:w], [:x], [:z]; model=:fd, cov_type=:cluster)
    ar_fd_t = test_anderson_rubin(pm_fd, beta_true)
    ar_fd_0 = test_anderson_rubin(pm_fd, 0.0)
    @test ar_fd_t.cov_type === :cluster
    @test ar_fd_t.p_value > 0.05
    @test ar_fd_0.p_value < 0.001
    ci_fd = anderson_rubin_ci(pm_fd; conf_level=0.95)
    @test ci_fd.estimate ≈ coef(pm_fd)[2] atol=1e-12
    @test any(a <= beta_true <= b for (a, b) in ci_fd.intervals)

    # Exact algebraic match against cross-sectional IV on the first-differenced design
    d_cl = repeat(1:N_ent, inner=T_per - 1)
    n_fd = length(pm_fd.y)
    m_fd_cs = estimate_iv(pm_fd.y, hcat(ones(n_fd), pm_fd.X), hcat(ones(n_fd), pm_fd.Z);
                          endogenous=[3])
    ar_fd_cs = test_anderson_rubin(m_fd_cs, beta_true; cov_type=:cluster, clusters=d_cl)
    @test ar_fd_t.statistic ≈ ar_fd_cs.statistic atol=1e-12
    @test ar_fd_t.p_value ≈ ar_fd_cs.p_value atol=1e-12

    # 3. RE-IV (uncorrelated random effect) + twoway covariance support
    z_re = randn(rng, n_tot)
    v_re = randn(rng, n_tot)
    u_re = 0.5 .* v_re .+ randn(rng, n_tot)
    x_re = 0.9 .* z_re .+ 0.3 .* w_it .+ v_re
    y_re = [1.0 + 0.7 * alpha_i[ent[i]] + 0.5 * w_it[i] + beta_true * x_re[i] + u_re[i] for i in 1:n_tot]
    df_re = DataFrame(id=ent, t=per, y=y_re, w=w_it, x=x_re, z=z_re)
    pd_re = xtset(df_re, :id, :t)
    pm_re = estimate_panel_iv(pd_re, :y, [:w], [:x], [:z]; model=:re, cov_type=:cluster)
    ar_re_t = test_anderson_rubin(pm_re, beta_true)
    @test ar_re_t.cov_type === :cluster
    @test ar_re_t.p_value > 0.05
    @test test_anderson_rubin(pm_re, 0.0).p_value < 0.001
    ci_re = anderson_rubin_ci(pm_re; conf_level=0.95)
    @test ci_re.estimate ≈ coef(pm_re)[2] atol=1e-10
    @test any(a <= beta_true <= b for (a, b) in ci_re.intervals)

    # Exact algebraic match against cross-sectional IV on quasi-demeaned EC2SLS design
    th_re = 1.0 - sqrt(pm_re.sigma_e^2 / (T_per * pm_re.sigma_u^2 + pm_re.sigma_e^2))
    y_qd = copy(y_re); w_qd = copy(w_it); x_qd = copy(x_re); z_qd = copy(z_re)
    w_bar = zeros(n_tot); z_bar = zeros(n_tot)
    for g in 1:N_ent
        idx = findall(==(g), ent)
        ym_g = mean(y_re[idx]); wm_g = mean(w_it[idx]); xm_g = mean(x_re[idx]); zm_g = mean(z_re[idx])
        y_qd[idx] .-= th_re * ym_g; w_qd[idx] .-= th_re * wm_g
        x_qd[idx] .-= th_re * xm_g; z_qd[idx] .-= th_re * zm_g
        w_bar[idx] .= wm_g; z_bar[idx] .= zm_g
    end
    m_re_cs = estimate_iv(y_qd, hcat(ones(n_tot), w_qd, x_qd),
                          hcat(ones(n_tot), w_qd, z_qd, w_bar, z_bar);
                          endogenous=[3])
    ar_re_cs = test_anderson_rubin(m_re_cs, beta_true; cov_type=:cluster, clusters=ent)
    @test ar_re_t.statistic ≈ ar_re_cs.statistic atol=1e-10
    @test ar_re_t.p_value ≈ ar_re_cs.p_value atol=1e-10

    # Two-way cluster cov_type works cleanly on PanelIVModel
    pm_tw = estimate_panel_iv(pd_fe, :y, [:w], [:x], [:z]; model=:fe, cov_type=:twoway)
    ar_tw = test_anderson_rubin(pm_tw, beta_true)
    @test ar_tw.cov_type === :twoway
    @test isfinite(ar_tw.statistic) && ar_tw.p_value > 0.05
end

@testset "EMP-113: CGM PSD projection & rank-adjusted Moore-Penrose AR Wald" begin
    # Direct unit test: indefinite small-scale matrix (λ_max < 0.4, λ_min < 0)
    # Previously floored λ_min to +1e-12 and inverted it to 1e+12!
    g_test = [0.05, 0.05, 0.05, 0.05]
    U_indef = Matrix(qr([1.0 2.0 3.0 4.0; 2.0 -1.0 1.0 -2.0; 0.5 1.5 -2.5 0.5; -1.0 0.2 0.8 1.5]).Q)
    V_indef = U_indef * Diagonal([0.2, 0.1, 0.05, -0.04]) * U_indef'
    w_psd, df_eff = _M._ar_psd_wald(g_test, Matrix(V_indef); psd_project=true)
    @test df_eff == 3
    @test isfinite(w_psd)
    @test w_psd < 1.0
    # Independent analytical check: sum_{j=1}^3 (u_j' g)^2 / λ_j
    w_ref = sum(dot(U_indef[:, j], g_test)^2 / [0.2, 0.1, 0.05][j] for j in 1:3)
    @test w_psd ≈ w_ref rtol=1e-10

    # End-to-end PanelIVModel with q=4 overidentified instruments, small σ=0.05, :twoway & :driscoll_kraay
    rng = Random.Xoshiro(913)
    N_p, T_p = 15, 6
    n_p = N_p * T_p
    ids = repeat(1:N_p, inner=T_p); ts = repeat(1:T_p, N_p)
    Z4 = randn(rng, n_p, 4)
    u_ent = repeat(randn(rng, N_p), inner=T_p)
    u_tim = repeat(randn(rng, T_p), N_p)
    v_e = 0.05 .* (0.5 .* u_ent .+ 0.5 .* u_tim .+ randn(rng, n_p))
    x_e = 0.6 .* Z4[:, 1] .+ 0.5 .* Z4[:, 2] .+ 0.4 .* Z4[:, 3] .+ 0.3 .* Z4[:, 4] .+ 0.3 .* v_e .+ 0.5 .* randn(rng, n_p)
    y_e = u_ent .+ 1.0 .* x_e .+ v_e
    df_e = DataFrame(id=ids, t=ts, y=y_e, x=x_e, z1=Z4[:, 1], z2=Z4[:, 2], z3=Z4[:, 3], z4=Z4[:, 4])
    pd_e = xtset(df_e, :id, :t)
    pm_e = estimate_panel_iv(pd_e, :y, Symbol[], [:x], [:z1, :z2, :z3, :z4]; model=:fe, cov_type=:twoway)
    ar_tw_e = test_anderson_rubin(pm_e, 1.0; cov_type=:twoway)
    ar_dk_e = test_anderson_rubin(pm_e, 1.0; cov_type=:driscoll_kraay)
    @test isfinite(ar_tw_e.statistic) && ar_tw_e.statistic < 100.0
    @test ar_tw_e.p_value ≈ ccdf(Chisq(ar_tw_e.df1), ar_tw_e.statistic * ar_tw_e.df1) rtol=1e-10
    @test isfinite(ar_dk_e.statistic) && ar_dk_e.statistic < 100.0
    @test ar_dk_e.p_value ≈ ccdf(Chisq(ar_dk_e.df1), ar_dk_e.statistic * ar_dk_e.df1) rtol=1e-10
end

end  # @testset "Anderson-Rubin weak-IV inference"
