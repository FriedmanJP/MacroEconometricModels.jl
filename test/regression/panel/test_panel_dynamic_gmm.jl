# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, DataFrames, Distributions, Random, Statistics, LinearAlgebra
using StatsAPI: coef, vcov, residuals, predict, nobs, stderror, confint

function _sim_dyn_panel(rng; N=120, Tp=10, rho=0.45, betas=Float64[], c=0.0,
                        sig_a=0.5, sig_e=0.5, ma1=0.0)
    k = length(betas)
    n = N * Tp
    ids = repeat(1:N, inner=Tp)
    ts = repeat(1:Tp, N)
    X = k > 0 ? randn(rng, n, k) : zeros(n, 0)
    y = zeros(n)
    for g in 1:N
        ai = sig_a * randn(rng)
        off = (g - 1) * Tp
        # Stationary burn-in so level-equation moment condition holds for System GMM (:bb)
        y_cur = (c + ai) / (1.0 - rho)
        e_prev = sig_e * randn(rng)
        for _ in 1:15
            e_now = sig_e * randn(rng)
            xb = k > 0 ? dot(betas, randn(rng, k)) : 0.0
            y_cur = c + ai + rho * y_cur + xb + e_now + ma1 * e_prev
            e_prev = e_now
        end
        for t in 1:Tp
            e_now = sig_e * randn(rng)
            xb = k > 0 ? dot(betas, @view(X[off + t, :])) : 0.0
            y_cur = c + ai + rho * y_cur + xb + e_now + ma1 * e_prev
            y[off + t] = y_cur
            e_prev = e_now
        end
    end
    df = DataFrame(id=ids, t=ts, y=y)
    for j in 1:k
        df[!, Symbol("x", j)] = X[:, j]
    end
    return xtset(df, :id, :t)
end

@testset "Dynamic Panel GMM (Arellano-Bond & Blundell-Bond)" begin

    @testset "Arellano-Bond baseline, full vcov & diagnostics (T083, M-3)" begin
        rng = Random.Xoshiro(9001)
        pd = _sim_dyn_panel(rng; N=100, Tp=20, rho=0.3, betas=[0.5], sig_a=0.5, sig_e=0.3)

        m = estimate_panel_reg(pd, :y, [:x1]; model=:ab)
        @test m isa PanelRegModel{Float64}
        @test m.method == :ab
        @test m.varnames == ["L.y", "x1"]
        @test abs(coef(m)[1] - 0.3) < 0.15
        @test abs(coef(m)[2] - 0.5) < 0.15

        # Full GMM covariance (off-diagonals nonzero)
        V = vcov(m)
        @test size(V) == (2, 2) && isapprox(V, V')
        @test isapprox(diag(V), stderror(m) .^ 2)
        @test any(abs.(V - Diagonal(diag(V))) .> 0)
        W_full = coef(m)' * inv(V) * coef(m)
        W_diag = sum(coef(m) .^ 2 ./ diag(V))
        @test !isapprox(W_full, W_diag; rtol=1e-6)

        # M-3: stored residuals / fitted / y / X are real non-zero vectors & test_pesaran_cd works
        @test !all(iszero, residuals(m))
        @test !all(iszero, predict(m))
        @test length(residuals(m)) == nobs(m)
        cd = test_pesaran_cd(m)
        @test cd isa PanelTestResult{Float64} && isfinite(cd.statistic)

        # Arellano-Bond AR(1)/AR(2) & Hansen J diagnostics
        d = m.dynamic_diagnostics
        @test d !== nothing
        @test d.ar1_p < 0.05 && d.ar1 < -2.0
        @test d.ar2_p > 0.05 && abs(d.ar2) < 2.5
        ar2 = test_arellano_bond_ar(m; order=2)
        @test ar2.statistic == d.ar2 && ar2.pvalue == d.ar2_p
        @test test_arellano_bond_ar(m; order=1).statistic == d.ar1

        @test d.hansen_df == d.n_instruments - length(coef(m))
        @test d.hansen_df > 0 && d.hansen_p > 0.01

        io = IOBuffer(); show(io, m); s = String(take!(io))
        @test occursin("AR(2)", s) && occursin("Hansen", s)
    end

    @testset "Exogenous indepvars identification in AB & BB (RP-C2)" begin
        # Exact DGP from dynamic_panel_gmm.md where missing indepvars in Z_g gave SE ≈ 18.8!
        rng = Random.Xoshiro(7201)
        pd = _sim_dyn_panel(rng; N=200, Tp=8, rho=0.45, betas=[0.8, -0.4], sig_a=0.5, sig_e=0.5)

        m_ab = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:ab, collapse=true, max_lag_endo=4)
        @test m_ab.varnames == ["L.y", "x1", "x2"]
        @test abs(coef(m_ab)[1] - 0.45) < 0.12
        @test abs(coef(m_ab)[2] - 0.8) < 0.12
        @test abs(coef(m_ab)[3] - (-0.4)) < 0.12
        @test all(stderror(m_ab) .< 0.15)
        @test m_ab.dynamic_diagnostics.hansen_p > 0.05

        m_bb = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:bb, collapse=true, max_lag_endo=4)
        @test m_bb.varnames == ["L.y", "x1", "x2", "(Intercept)"]
        @test abs(coef(m_bb)[1] - 0.45) < 0.12
        @test abs(coef(m_bb)[2] - 0.8) < 0.12
        @test abs(coef(m_bb)[3] - (-0.4)) < 0.12
        @test all(stderror(m_bb)[1:3] .< 0.15)
        @test m_bb.dynamic_diagnostics.hansen_p > 0.05
    end

    @testset "Blundell-Bond System GMM with nonzero intercept (RP-C9)" begin
        # Stationary AR(1) with nonzero c = 5.0 (old code exploded to rho_hat ≈ 1.0015 & J p ≈ 6.7e-8!)
        rng = Random.Xoshiro(7202)
        pd = _sim_dyn_panel(rng; N=160, Tp=8, rho=0.45, betas=Float64[], c=5.0, sig_a=0.5, sig_e=0.5)

        m_bb = estimate_panel_reg(pd, :y, Symbol[]; model=:bb, collapse=true)
        @test m_bb.method == :bb
        @test m_bb.varnames == ["L.y", "(Intercept)"]
        @test abs(coef(m_bb)[1] - 0.45) < 0.12
        @test abs(coef(m_bb)[2] - 5.0) < 1.2
        @test !all(iszero, residuals(m_bb)) && !all(iszero, predict(m_bb))

        d = m_bb.dynamic_diagnostics
        @test d.hansen_df == d.n_instruments - length(coef(m_bb))
        @test d.hansen_p > 0.05
        @test d.ar1_p < 0.05 && d.ar1 < -2.0
        @test d.ar2_p > 0.05
        @test test_pesaran_cd(m_bb) isa PanelTestResult{Float64}
    end

    @testset "Stacked cross-entity PCA instruments in AB GMM (RP-H13)" begin
        # Old per-entity centered SVD returned rho_hat ≈ 0.08 with SE ≈ 1.01!
        rng = Random.Xoshiro(7203)
        pd = _sim_dyn_panel(rng; N=120, Tp=10, rho=0.60, betas=Float64[], sig_a=0.5, sig_e=0.5)

        m_col = estimate_panel_reg(pd, :y, Symbol[]; model=:ab, collapse=true)
        m_pca = estimate_panel_reg(pd, :y, Symbol[]; model=:ab,
                                   pca_instruments=true, pca_max_components=5)
        @test abs(coef(m_col)[1] - 0.60) < 0.15
        @test abs(coef(m_pca)[1] - 0.60) < 0.15
        @test stderror(m_pca)[1] < 0.15
        @test m_pca.dynamic_diagnostics.n_instruments == 5
    end

    @testset "Arellano-Bond AR(1)/AR(2) test power on MA(1) errors & null size (RP-C6)" begin
        # MA(1) level error u_t = e_t + 0.6 e_{t-1}: FD error has lag-1 AND lag-2 correlation!
        rng = Random.Xoshiro(7204)
        pd_ma = _sim_dyn_panel(rng; N=100, Tp=10, rho=0.4, betas=[0.5],
                               sig_a=0.5, sig_e=0.5, ma1=0.6)
        m_ma = estimate_panel_reg(pd_ma, :y, [:x1]; model=:ab, collapse=true, min_lag_endo=3)
        d_ma = m_ma.dynamic_diagnostics
        @test d_ma.ar1 < -2.5 && d_ma.ar1_p < 0.01
        @test abs(d_ma.ar2) > 2.0 && d_ma.ar2_p < 0.05

        # Compact MC null size of AR(2) under i.i.d. errors (R=35)
        rej_ar2 = 0
        for _ in 1:35
            pd_i = _sim_dyn_panel(rng; N=80, Tp=8, rho=0.4, betas=[0.5], sig_a=0.5, sig_e=0.5)
            mi = estimate_panel_reg(pd_i, :y, [:x1]; model=:ab, collapse=true)
            mi.dynamic_diagnostics.ar2_p < 0.05 && (rej_ar2 += 1)
        end
        @test rej_ar2 <= 6
    end

    @testset "Dynamic panel option validation & warnings (M-8)" begin
        rng = Random.Xoshiro(7205)
        pd = _sim_dyn_panel(rng; N=40, Tp=8, rho=0.4, betas=[0.5])
        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1]; model=:ab, twoway=true)
        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1]; model=:bb, twoway=true)
        @test_logs (:warn, r"cov_type"i) match_mode=:any estimate_panel_reg(
            pd, :y, [:x1]; model=:ab, cov_type=:ols, collapse=true)
    end
end
