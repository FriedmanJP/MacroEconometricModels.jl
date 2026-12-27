# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

function _make_nowcast_data(; T_obs=120, nM=6, nQ=2, r=2, seed=42)
    rng = Random.Xoshiro(seed)
    A = r == 1 ? reshape([0.7], 1, 1) : r == 2 ? [0.7 0.1; 0.05 0.6] :
        0.5 * Matrix{Float64}(I, r, r)
    d = dgp_mixed_frequency_panel(rng; A=A, nM=nM, nQ=nQ, T=T_obs)
    return d.Y, d.F, d.Lambda_M, d.Lambda_Q
end

const _NC_Y, _, _, _ = _make_nowcast_data(T_obs=60, nM=4, nQ=1, r=1, seed=700)
const _NC_M = estimate_nowcast_dfm(_NC_Y, 4, 1; r=1, p=1, max_iter=20, tol=1e-3)
const _NC_MB = estimate_nowcast_bvar(_NC_Y, 4, 1; lags=2, max_iter=30)

# =============================================================================
# 1. DFM News Decomposition (#194, #573)
# =============================================================================

@testset "DFM News Decomposition" begin
    @testset "Basic news, no-news, decomposition identity & group impacts" begin
        Y, m = _NC_Y, _NC_M

        X_old = copy(Y); X_old[58:60, 2] .= NaN
        news = nowcast_news(m, X_old, Y, 58; target_var=5)
        @test news isa NowcastNews{Float64}
        @test isfinite(news.old_nowcast) && isfinite(news.new_nowcast)
        @test length(news.impact_news) == count((isnan.(X_old)) .& (.!isnan.(Y)))

        news0 = nowcast_news(m, Y, Y, 30; target_var=5)
        @test length(news0.impact_news) == 0
        @test news0.old_nowcast ≈ news0.new_nowcast atol=1e-6

        X_old2 = copy(Y); X_old2[55:60, 1:2] .= NaN
        news2 = nowcast_news(m, X_old2, Y, 55; target_var=5)
        @test news2.new_nowcast - news2.old_nowcast ≈
              sum(news2.impact_news) + news2.impact_revision + news2.impact_reestimation atol=1e-8

        # Group impacts & default/explicit group_names
        X_g = copy(Y); X_g[58:60, 1:2] .= NaN
        groups = [1, 1, 2, 2, 3]
        ng = nowcast_news(m, X_g, Y, 58; target_var=5, groups=groups)
        @test length(ng.group_impacts) == 3 && ng.group_names == ["Group 1", "Group 2", "Group 3"]
        ng2 = nowcast_news(m, X_g, Y, 58; target_var=5, groups=groups,
                           group_names=["Ind. Prod.", "Retail", "GDP"])
        @test ng2.group_names == ["Ind. Prod.", "Retail", "GDP"]
        ng_def = nowcast_news(m, X_g, Y, 58; target_var=5)
        @test length(ng_def.group_names) == 5 && ng_def.group_names[1] == "Var1" && ng_def.group_names[5] == "Var5"

        # Input validation (incl. MV5-MED-04 column count & group bounds)
        @test_throws ArgumentError nowcast_news(m, Y[1:50, :], Y, 30)
        @test_throws ArgumentError nowcast_news(m, Y[:, 1:4], Y[:, 1:4], 30; target_var=4)
        @test_throws ArgumentError nowcast_news(m, Y, Y, 0)
        @test_throws ArgumentError nowcast_news(m, Y, Y, 30; target_var=0)
        @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=[1, 1])
        @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=[0, 1, 1, 2, 2])
        @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=groups, group_names=["A", "B"])
    end

    @testset "Joint news explains revision & revisions are not news (#194, #573)" begin
        Y, _, _, _ = _make_nowcast_data(T_obs=80, nM=4, nQ=1, r=1, seed=717)
        m = estimate_nowcast_dfm(Y, 4, 1; r=1, p=1, max_iter=30, tol=1e-4)

        X_old = copy(Y); X_old[74:80, 1:3] .= NaN
        news = nowcast_news(m, X_old, Y, 78; target_var=5)
        @test length(news.impact_news) > 1
        rev = news.new_nowcast - news.old_nowcast
        @test abs(news.impact_reestimation) <= 1e-6 * (abs(rev) + 1)

        # Pure revision lands in impact_revision, not impact_news/reestimation
        X_new = copy(Y); X_new[79, 2] += 0.5
        n_rev = nowcast_news(m, Y, X_new, 79; target_var=5)
        delta = n_rev.new_nowcast - n_rev.old_nowcast
        @test length(n_rev.impact_news) == 0
        @test n_rev.impact_revision ≈ delta atol=1e-10
        @test abs(n_rev.impact_reestimation) <= 1e-10 && abs(delta) > 1e-8

        # Sub-tolerance noise does not register as revision
        @test nowcast_news(m, Y, copy(Y) .+ 1e-13, 79; target_var=5).impact_revision == 0.0

        # Joint news + revision together
        X_old2 = copy(Y); X_old2[76:80, 1:2] .= NaN
        X_new2 = copy(Y); X_new2[60, 3] += 0.3
        news2 = nowcast_news(m, X_old2, X_new2, 78; target_var=5)
        @test length(news2.impact_news) > 1
        decomp2 = sum(news2.impact_news) + news2.impact_revision + news2.impact_reestimation
        @test news2.new_nowcast - news2.old_nowcast ≈ decomp2 atol=1e-8
        @test abs(news2.impact_reestimation) <= 1e-6 * (abs(news2.new_nowcast - news2.old_nowcast) + 1)
    end

    @testset "Kalman lagged smoother cross-covariance recursion (T094 #194)" begin
        rng = Random.Xoshiro(7)
        A = [0.7 0.1; 0.0 0.5]; C = reshape([1.0, 0.5], 1, 2)
        Q = [0.3 0.0; 0.0 0.2]; R = reshape([0.4], 1, 1)
        x0 = [0.2, -0.1]; P0 = [1.0 0.2; 0.2 0.8]
        Tn, sd, N = 6, 2, 1
        y = randn(rng, N, Tn)
        _, _, Plag, _ = MacroEconometricModels._kalman_smoother_lag(y, A, C, Q, R, x0, P0, Tn - 1)

        Vt = Vector{Matrix{Float64}}(undef, Tn); Vt[1] = A * P0 * A' + Q
        for t in 2:Tn; Vt[t] = A * Vt[t-1] * A' + Q; end
        SX = zeros(sd * Tn, sd * Tn)
        for t in 1:Tn, s in 1:Tn
            if t >= s
                Mm = copy(Vt[s]); for _ in 1:(t - s); Mm = A * Mm; end
                SX[(t-1)*sd+1:t*sd, (s-1)*sd+1:s*sd] = Mm
                SX[(s-1)*sd+1:s*sd, (t-1)*sd+1:t*sd] = Mm'
            end
        end
        H = zeros(N * Tn, sd * Tn)
        for t in 1:Tn; H[(t-1)*N+1:t*N, (t-1)*sd+1:t*sd] = C; end
        Rb = zeros(N * Tn, N * Tn)
        for t in 1:Tn; Rb[(t-1)*N+1:t*N, (t-1)*N+1:t*N] = R; end
        Spost = SX - SX * H' * inv(H * SX * H' + Rb) * H * SX
        for j in 1:3, t in (j + 1):Tn
            @test Plag[j][:, :, t] ≈ Spost[(t-1)*sd+1:t*sd, (t-j-1)*sd+1:(t-j)*sd] atol=1e-9
        end
    end
end

# =============================================================================
# 2. BVAR News Decomposition (#868)
# =============================================================================

@testset "BVAR news decomposition (#868)" begin
    Y, m = _NC_Y, _NC_MB

    X_old = copy(Y); X_old[58:60, 2] .= NaN
    news = nowcast_news(m, X_old, Y, 58; target_var=5)
    @test news isa NowcastNews{Float64} && isfinite(news.old_nowcast) && isfinite(news.new_nowcast)
    @test length(news.impact_news) == count((isnan.(X_old)) .& (.!isnan.(Y)))

    news0 = nowcast_news(m, Y, Y, 30; target_var=5)
    @test length(news0.impact_news) == 0
    @test news0.old_nowcast ≈ news0.new_nowcast atol=1e-6

    X_old2 = copy(Y); X_old2[55:60, 1:2] .= NaN
    news2 = nowcast_news(m, X_old2, Y, 55; target_var=5)
    @test news2.new_nowcast - news2.old_nowcast ≈
          sum(news2.impact_news) + news2.impact_revision + news2.impact_reestimation atol=1e-8

    X_old3 = copy(Y); X_old3[54:60, 1:3] .= NaN
    news3 = nowcast_news(m, X_old3, Y, 58; target_var=5)
    @test length(news3.impact_news) > 1
    @test abs(news3.impact_reestimation) <= 1e-6 * (abs(news3.new_nowcast - news3.old_nowcast) + 1)

    # Pure revision & sub-tolerance noise & combined news + revision
    X_rev = copy(Y); X_rev[59, 2] += 0.5
    n_rev = nowcast_news(m, Y, X_rev, 59; target_var=5)
    delta = n_rev.new_nowcast - n_rev.old_nowcast
    @test length(n_rev.impact_news) == 0
    @test n_rev.impact_revision ≈ delta atol=1e-10
    @test abs(n_rev.impact_reestimation) <= 1e-10 && abs(delta) > 1e-8
    @test nowcast_news(m, Y, copy(Y) .+ 1e-13, 59; target_var=5).impact_revision == 0.0

    X_old4 = copy(Y); X_old4[56:60, 1:2] .= NaN
    X_new4 = copy(Y); X_new4[50, 3] += 0.3
    news4 = nowcast_news(m, X_old4, X_new4, 58; target_var=5)
    @test length(news4.impact_news) > 1
    @test news4.new_nowcast - news4.old_nowcast ≈
          sum(news4.impact_news) + news4.impact_revision + news4.impact_reestimation atol=1e-8

    # Group impacts & validation
    X_g = copy(Y); X_g[58:60, 1:2] .= NaN
    groups = [1, 1, 2, 2, 3]
    ng = nowcast_news(m, X_g, Y, 58; target_var=5, groups=groups)
    @test length(ng.group_impacts) == 3 && ng.group_names == ["Group 1", "Group 2", "Group 3"]
    @test nowcast_news(m, X_g, Y, 58; target_var=5, groups=groups,
                       group_names=["Ind. Prod.", "Retail", "GDP"]).group_names == ["Ind. Prod.", "Retail", "GDP"]
    @test_throws ArgumentError nowcast_news(m, Y[1:50, :], Y, 30)
    @test_throws ArgumentError nowcast_news(m, Y[:, 1:4], Y[:, 1:4], 30; target_var=4)
    @test_throws ArgumentError nowcast_news(m, Y, Y, 0)
    @test_throws ArgumentError nowcast_news(m, Y, Y, 30; target_var=0)
    @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=[1, 1])
    @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=[0, 1, 1, 2, 2])
    @test_throws ArgumentError nowcast_news(m, Y, Y, 30; groups=groups, group_names=["A", "B"])

    # MV5-H03: Litterman BVAR produces nonzero contemporaneous news via full residual Sigma
    let rng = Xoshiro(703)
        T_lit = 100
        # u1 = z1, u2 = z2 (independent), u3 = 0.95*z1 + 0.3122*z3 => Corr(u1, u3 | u2) = 0.95
        U = randn(rng, T_lit, 3) * [1.0 0.0 0.95; 0.0 1.0 0.0; 0.0 0.0 0.3122]
        Y_lit = zeros(T_lit, 3)
        for t in 2:T_lit
            Y_lit[t, :] = 0.5 .* Y_lit[t - 1, :] .+ U[t, :]
        end
        # Deterministic +2.5 contemporaneous release surprise on col 1 at t = T_lit (col 3 unreleased)
        Y_new = copy(Y_lit); Y_new[end, 1] = 0.5 * Y_lit[end - 1, 1] + 2.5; Y_new[end, 3] = NaN
        Y_old = copy(Y_new); Y_old[end, 1] = NaN
        m_lit = estimate_nowcast_bvar(Y_new, 2, 1; lags=2, prior=:litterman, max_iter=200)
        news_lit = nowcast_news(m_lit, Y_old, Y_new, T_lit; target_var=3)
        @test length(news_lit.impact_news) == 1
        @test news_lit.impact_news[1] > 0.5
        @test news_lit.new_nowcast - news_lit.old_nowcast ≈
              sum(news_lit.impact_news) + news_lit.impact_revision + news_lit.impact_reestimation atol=1e-8
    end
end

# =============================================================================
# 3. balance_panel / balance_series, Display, Refs, TimeSeriesData & Edge Cases
# =============================================================================

@testset "balance_panel & balance_series" begin
    rng = Random.Xoshiro(1800)
    x_vals = Vector{Union{Missing,Float64}}(randn(rng, 90))
    y_vals = Vector{Union{Missing,Float64}}(randn(rng, 90))
    x_vals[85:90] .= missing; y_vals[28:30] .= missing
    pd = xtset(DataFrame(id=repeat(1:3; inner=30), t=repeat(1:30, 3), x=x_vals, y=y_vals), :id, :t)
    @test any(isnan, pd.data)
    pd_bal = balance_panel(pd; r=1, p=1)
    @test !any(isnan, pd_bal.data) && pd_bal isa PanelData{Float64}

    rng = Random.Xoshiro(1900)
    pd2 = xtset(DataFrame(id=repeat(1:2; inner=20), t=repeat(1:20, 2), x=randn(rng, 40), y=randn(rng, 40)), :id, :t)
    @test balance_panel(pd2; r=1, p=1).data ≈ pd2.data

    Y = randn(Random.Xoshiro(2000), 50, 3); Y[45:50, 2] .= NaN
    ts = TimeSeriesData(Y)
    ts_bal = balance_series(ts; r=1, p=1)
    @test !any(isnan, ts_bal.data) && ts_bal isa TimeSeriesData{Float64}
    @test ts_bal.data[1:44, :] ≈ ts.data[1:44, :] atol=1e-10

    ts_clean = TimeSeriesData(randn(Random.Xoshiro(2100), 30, 2))
    @test balance_series(ts_clean; r=1) === ts_clean

    Y_err = randn(Random.Xoshiro(2101), 30, 3); Y_err[25:30, 1] .= NaN
    @test_throws ArgumentError balance_series(TimeSeriesData(Y_err); method=:foo)
end

@testset "Display, Report, References, TimeSeriesData & Edge Cases" begin
    Y, m = _NC_Y, _NC_M

    s_dfm = sprint(show, m)
    @test contains(s_dfm, "DFM Nowcasting") && contains(s_dfm, "Dynamic Factor Model") && !isempty(s_dfm)
    s_bvar = sprint(show, estimate_nowcast_bvar(randn(Random.Xoshiro(2300), 60, 4), 2, 2; lags=2, max_iter=10))
    @test contains(s_bvar, "BVAR Nowcasting") && contains(s_bvar, "Large BVAR")

    Ybr = randn(Random.Xoshiro(2400), 60, 4)
    for t in 1:60; mod(t, 3) != 0 && (Ybr[t, 4] = NaN); end
    @test contains(sprint(show, estimate_nowcast_bridge(Ybr, 3, 1; lagM=1, lagQ=0, lagY=1)), "Bridge Equation")

    s_res = sprint(show, nowcast(m))
    @test contains(s_res, "Nowcast Result") && contains(s_res, "DFM")

    X_old = copy(Y); X_old[58:60, 1] .= NaN
    @test contains(sprint(show, nowcast_news(m, X_old, Y, 58; target_var=5)), "News Decomposition")

    # References
    for key in (:banbura_modugno2014, :cimadomo2022, :banbura2023, :delle_chiaie2022)
        @test !isempty(sprint(io -> refs(io, [key]; format=:text)))
    end
    s_ref = sprint(io -> refs(io, m))
    @test contains(s_ref, "Modugno") || contains(s_ref, "2014")
    @test !isempty(sprint(io -> refs(io, :nowcast_dfm; format=:text)))
    s_bref = sprint(io -> refs(io, :nowcast_bvar; format=:text))
    @test contains(s_bref, "Cimadomo") || contains(s_bref, "2022")

    # TimeSeriesData dispatch wrappers
    Yd = randn(Random.Xoshiro(2900), 60, 4); Yd[55:60, 3:4] .= NaN
    md = estimate_nowcast_dfm(TimeSeriesData(Yd), 3, 1; r=1, p=1, max_iter=10, tol=1e-2)
    @test md isa NowcastDFM{Float64} && !any(isnan, md.X_sm)
    @test estimate_nowcast_bvar(TimeSeriesData(randn(Random.Xoshiro(3000), 60, 4)), 2, 2; lags=2, max_iter=10) isa NowcastBVAR{Float64}
    Yb3 = randn(Random.Xoshiro(3100), 60, 4)
    for t in 1:60; mod(t, 3) != 0 && (Yb3[t, 4] = NaN); end
    @test estimate_nowcast_bridge(TimeSeriesData(Yb3), 3, 1; lagM=1, lagQ=0, lagY=1) isa NowcastBridge{Float64}

    # Edge cases: high missingness, small sample, two variables, Float32
    rng = Random.Xoshiro(3200)
    Yh = randn(rng, 60, 4)
    for i in 1:60, j in 1:4; rand(rng) < 0.5 && (Yh[i, j] = NaN); end
    @test !any(isnan, estimate_nowcast_dfm(Yh, 4, 0; r=1, p=1, max_iter=20, tol=1e-2).X_sm)

    Ys = randn(Random.Xoshiro(3300), 15, 3); Ys[13:15, 2] .= NaN
    ms = estimate_nowcast_dfm(Ys, 3, 0; r=1, p=1, max_iter=20, tol=1e-2)
    @test size(ms.X_sm) == (15, 3) && !any(isnan, ms.X_sm)

    Y2 = randn(Random.Xoshiro(3400), 40, 2); Y2[35:40, 2] .= NaN
    @test !any(isnan, estimate_nowcast_dfm(Y2, 2, 0; r=1, p=1, max_iter=20, tol=1e-2).X_sm)

    Y32 = Float32.(randn(Random.Xoshiro(3500), 40, 3)); Y32[35:40, 2] .= NaN32
    m32 = estimate_nowcast_dfm(Y32, 3, 0; r=1, p=1, max_iter=10, tol=1e-2)
    @test m32 isa NowcastDFM{Float32} && !any(isnan, m32.X_sm)

    # EMP-109: nowcast_news accepts Symbol varnames on both NowcastDFM and NowcastBVAR
    X_sym_old = copy(_NC_Y); X_sym_old[end, 1] = NaN
    sym_names = [:M1, :M2, :M3, :M4, :GDP]
    ns_dfm = nowcast_news(_NC_M, X_sym_old, _NC_Y, 60; target_var=5, varnames=sym_names)
    ns_bvar = nowcast_news(_NC_MB, X_sym_old, _NC_Y, 60; target_var=5, varnames=sym_names)
    @test ns_dfm.group_names == ["M1", "M2", "M3", "M4", "GDP"]
    @test ns_bvar.group_names == ["M1", "M2", "M3", "M4", "GDP"]
    @test startswith(ns_dfm.variable_names[1], "M1_")
    @test startswith(ns_bvar.variable_names[1], "M1_")
end
