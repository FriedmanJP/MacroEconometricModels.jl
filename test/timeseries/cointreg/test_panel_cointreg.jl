# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-22 (#430): panel cointegrating regression — panel FMOLS / DOLS
# (group-mean between-dimension + pooled within-dimension).
#
# ORACLE DISCIPLINE. All numeric oracles here are in-env ANALYTIC IDENTITIES, no
# invented constants:
#   (1) N=1 degeneracy — pooled DOLS with a single unit reproduces EV-10's
#       single-equation DOLS slope EXACTLY (machine tolerance). Likewise pooled
#       FMOLS with N=1 reproduces the EV-10 FMOLS slope and its covariance.
#   (2) group-mean β̄ equals the hand-computed arithmetic mean of the per-unit
#       EV-10 `estimate_cointreg` coefficient vectors (machine tolerance).
#   (3) the reported group-mean t equals Σᵢ tᵢ / √N exactly, recomputed from the
#       per-unit t-ratios tᵢ = coef_i / se_i.
# The Pedroni (2000/2001) group-mean/pooled CONSTRUCTIONS are the reference; see
# the type docstring for citations. No external software constants are hard-coded
# because the analytic identities pin the estimator to machine precision.

using Test
using MacroEconometricModels
using MacroEconometricModels: estimate_cointreg, estimate_panel_cointreg,
                              PanelCointRegModel, CointRegModel
using LinearAlgebra, Statistics, Random
using DataFrames
import StatsAPI as S

# -----------------------------------------------------------------------------
# Fixed-seed heterogeneous cointegrated panel:
#   y_{it} = a_i + b_i·x_{it} + u_{it},   x_{it} a random walk,
#   u_{it} = ρ_i u_{i,t-1} + e_{it} + φ_i v_{it}   (serial corr + endogeneity).
# Common cointegrating slope b_i ≡ β0 (so the panel long-run coef is well defined),
# heterogeneous intercepts / dynamics / endogeneity across units.
# -----------------------------------------------------------------------------
function coint_panel(; seed::Int=20260716, N::Int=6, T::Int=120, beta0::Float64=1.5)
    rng = Xoshiro(seed)
    yv = Float64[]
    xv = Float64[]
    idv = Int[]
    tv = Int[]
    for i in 1:N
        v = randn(rng, T)
        e = randn(rng, T)
        x = cumsum(v)
        a_i = 1.0 + 0.5 * i
        rho = 0.2 + 0.05 * i
        phi = 0.3 + 0.05 * i
        u = zeros(T)
        for t in 1:T
            ulag = t == 1 ? 0.0 : u[t-1]
            u[t] = rho * ulag + e[t] + phi * v[t]
        end
        y = a_i .+ beta0 .* x .+ u
        append!(yv, y)
        append!(xv, x)
        append!(idv, fill(i, T))
        append!(tv, 1:T)
    end
    return yv, xv, idv, tv
end

# Build the identical per-unit (y_i, x_i) list the panel estimator sees.
function _unit_series(yv, xv, idv, tv)
    ids = sort(unique(idv))
    units = Tuple{Vector{Float64},Vector{Float64}}[]
    for g in ids
        rows = findall(==(g), idv)
        ord = sortperm(tv[rows])
        rr = rows[ord]
        push!(units, (yv[rr], xv[rr]))
    end
    return units
end

@testset "Panel Cointegrating Regression (EV-22)" begin
    yv, xv, idv, tv = coint_panel()
    N = length(unique(idv))
    units = _unit_series(yv, xv, idv, tv)
    bw = 3   # fixed bandwidth for exact reproducibility across paths

    # ---------------------------------------------------------------------
    # (2) group-mean β̄ = arithmetic mean of per-unit EV-10 coefficient vectors
    # (3) Swamy / Pesaran–Smith group-mean covariance V = [N(N-1)]⁻¹ Σ (β̂ᵢ−β̄)(β̂ᵢ−β̄)'
    #     and consistent t = β̄ ./ se (C-05)
    # ---------------------------------------------------------------------
    @testset "group-mean FMOLS ≡ mean of per-unit estimate_cointreg + Swamy vcov" begin
        per = [estimate_cointreg(yi, xi; method=:fmols, trend=:const, bandwidth=bw)
               for (yi, xi) in units]
        Cmat = hcat([S.coef(m) for m in per]...)          # (d+k)×N
        beta_bar = vec(mean(Cmat; dims=2))
        Dmat = Cmat .- beta_bar
        V_swamy = (Dmat * Dmat') ./ (N * (N - 1))
        se_swamy = sqrt.(diag(V_swamy))

        m = estimate_panel_cointreg(yv, xv, idv, tv; method=:fmols, pooling=:group,
                                trend=:const, bandwidth=bw)
        @test m isa PanelCointRegModel
        @test m.N == N
        @test length(S.coef(m)) == 2                       # [const, slope]
        @test S.coef(m) ≈ beta_bar rtol=0 atol=1e-12       # (2) exact mean
        @test S.vcov(m) ≈ V_swamy atol=1e-12               # (3) exact Swamy covariance
        @test m.se ≈ se_swamy atol=1e-12
        @test m.tstats ≈ S.coef(m) ./ m.se rtol=1e-12      # consistent t = β̄ / se
    end

    @testset "group-mean DOLS ≡ mean of per-unit DOLS + Swamy vcov" begin
        per = [estimate_cointreg(yi, xi; method=:dols, trend=:const, bandwidth=bw)
               for (yi, xi) in units]
        Cmat = hcat([S.coef(m) for m in per]...)
        beta_bar = vec(mean(Cmat; dims=2))
        Dmat = Cmat .- beta_bar
        V_swamy = (Dmat * Dmat') ./ (N * (N - 1))

        m = estimate_panel_cointreg(yv, xv, idv, tv; method=:dols, pooling=:group,
                                trend=:const, bandwidth=bw)
        @test S.coef(m) ≈ beta_bar rtol=0 atol=1e-12
        @test S.vcov(m) ≈ V_swamy atol=1e-12
        @test m.tstats ≈ S.coef(m) ./ m.se rtol=1e-12
        # the slope point estimate is near the true β0 = 1.5
        @test isapprox(S.coef(m)[2], 1.5; atol=0.1)

        # N=1 group-mean falls back cleanly to exact single-equation covariance
        yi1, xi1 = units[1]
        m1_single = estimate_cointreg(yi1, xi1; method=:fmols, trend=:const, bandwidth=bw)
        m1_grp = estimate_panel_cointreg(yi1, xi1, ones(Int, length(yi1)), collect(1:length(yi1));
                                         method=:fmols, pooling=:group, trend=:const, bandwidth=bw)
        @test S.coef(m1_grp) ≈ S.coef(m1_single) atol=1e-12
        @test S.vcov(m1_grp) ≈ S.vcov(m1_single) atol=1e-12
    end

    # ---------------------------------------------------------------------
    # (1) N=1 degeneracy: pooled ≡ EV-10 single-equation estimator EXACTLY
    # ---------------------------------------------------------------------
    @testset "N=1 pooled DOLS ≡ EV-10 estimate_cointreg(:dols)" begin
        yi, xi = units[1]
        single = estimate_cointreg(yi, xi; method=:dols, trend=:const, bandwidth=bw)
        slope_single = S.coef(single)[2]                   # [const, slope]

        id1 = ones(Int, length(yi))
        t1 = collect(1:length(yi))
        m = estimate_panel_cointreg(yi, xi, id1, t1; method=:dols, pooling=:pooled,
                                trend=:const, bandwidth=bw)
        @test m.N == 1
        @test length(S.coef(m)) == 1                       # pooled reports slope only
        @test S.coef(m)[1] ≈ slope_single rtol=0 atol=1e-10  # (1) machine tol
    end

    @testset "N=1 pooled FMOLS ≡ EV-10 estimate_cointreg(:fmols) slope + vcov" begin
        yi, xi = units[2]
        single = estimate_cointreg(yi, xi; method=:fmols, trend=:const, bandwidth=bw)
        slope_single = S.coef(single)[2]
        vcov_slope_single = S.vcov(single)[2, 2]           # FMOLS slope variance

        id1 = ones(Int, length(yi))
        t1 = collect(1:length(yi))
        m = estimate_panel_cointreg(yi, xi, id1, t1; method=:fmols, pooling=:pooled,
                                trend=:const, bandwidth=bw)
        @test length(S.coef(m)) == 1
        @test S.coef(m)[1] ≈ slope_single rtol=0 atol=1e-10
        @test S.vcov(m)[1, 1] ≈ vcov_slope_single rtol=0 atol=1e-10
    end

    # ---------------------------------------------------------------------
    # Pooled estimators on the full panel — sanity + covariance structure
    # ---------------------------------------------------------------------
    @testset "pooled FMOLS on full panel" begin
        m = estimate_panel_cointreg(yv, xv, idv, tv; method=:fmols, pooling=:pooled,
                                trend=:const, bandwidth=bw)
        @test m.pooling == :pooled
        @test m.method == :fmols
        @test length(S.coef(m)) == 1
        @test isapprox(S.coef(m)[1], 1.5; atol=0.1)        # near true β0
        # Pedroni (2000) pooled FMOLS covariance is (Σ wᵢ S_xx,i)⁻¹ — SPD, so se > 0.
        @test m.se[1] > 0
        @test isfinite(m.tstats[1])
        @test m.tstats[1] ≈ S.coef(m)[1] / m.se[1]  # T159: t = β̂/se definitional identity (exact)
        @test size(m.unit_coefs) == (1, N)                 # per-unit slopes stored
    end

    @testset "pooled DOLS on full panel" begin
        m = estimate_panel_cointreg(yv, xv, idv, tv; method=:dols, pooling=:pooled,
                                trend=:const, bandwidth=bw)
        @test length(S.coef(m)) == 1
        @test isapprox(S.coef(m)[1], 1.5; atol=0.1)
        @test m.se[1] > 0
        @test m.nobs == sum(m.T_i)
    end

    # ---------------------------------------------------------------------
    # PanelData dispatch matches the long-format dispatch
    # ---------------------------------------------------------------------
    @testset "PanelData dispatch ≡ long-format dispatch" begin
        df = DataFrame(country=idv, year=tv, ly=yv, lx=xv)
        pd = xtset(df, :country, :year)
        mp = estimate_panel_cointreg(pd, :ly, :lx; method=:fmols, pooling=:group,
                                 trend=:const, bandwidth=bw)
        ml = estimate_panel_cointreg(yv, xv, idv, tv; method=:fmols, pooling=:group,
                                 trend=:const, bandwidth=bw)
        @test S.coef(mp) ≈ S.coef(ml) rtol=0 atol=1e-12
        @test mp.tstats ≈ ml.tstats rtol=0 atol=1e-10
        @test S.coefnames(mp) == ["const", "lx"]           # uses panel var names
    end

    # ---------------------------------------------------------------------
    # Display / API smoke tests
    # ---------------------------------------------------------------------
    @testset "report / refs / show" begin
        m = estimate_panel_cointreg(yv, xv, idv, tv; method=:fmols, pooling=:group,
                                trend=:const, bandwidth=bw)
        io = IOBuffer()
        show(io, m)
        s = String(take!(io))
        @test occursin("Panel Cointegrating Regression", s)
        @test occursin("Pedroni", s) || occursin("group-mean", s)

        io2 = IOBuffer()
        refs(io2, m)
        rs = String(take!(io2))
        @test occursin("Pedroni", rs)
        @test S.nobs(m) == length(yv)
        @test S.islinear(m)
        ci = S.confint(m)
        @test size(ci) == (2, 2)
        @test all(ci[:, 1] .<= ci[:, 2])
    end

    # ---------------------------------------------------------------------
    # Argument validation
    # ---------------------------------------------------------------------
    @testset "argument validation" begin
        @test_throws ArgumentError estimate_panel_cointreg(yv, xv, idv, tv; method=:bogus)
        @test_throws ArgumentError estimate_panel_cointreg(yv, xv, idv, tv; pooling=:bogus)
        @test_throws ArgumentError estimate_panel_cointreg(yv, xv, idv, tv; trend=:bogus)
    end

    # ---------------------------------------------------------------------
    # DGP-04 (#793): heterogeneous slopes make group-mean and pooled
    # different estimands. A :group implementation that pooled would return
    # pooled's number. Slopes are deterministic and monotone in i with
    # regressor scales correlated with β_i, so pooled FMOLS (a
    # variance-weighted average) overshoots mean(β_i) BY CONSTRUCTION —
    # random β_i would leave the gap to seed luck (both estimators chase
    # mean(β_i) when weights ⊥ slopes).
    # ---------------------------------------------------------------------
    @testset "heterogeneous slopes: group-mean ≈ mean(β_i) ≠ pooled" begin
        rng = Xoshiro(54)
        N, T = 10, 150
        bi = 1.0 .+ 0.15 .* (1:N)          # 1.15 … 2.50, mean 1.825
        si = 0.5 .+ 0.2 .* (1:N)           # x scales 0.7 … 2.5, ∝ β_i
        hy, hx, hi, ht = Float64[], Float64[], Int[], Int[]
        for i in 1:N
            v = randn(rng, T); e = randn(rng, T)
            x = si[i] .* cumsum(v)
            rho, phi = 0.2 + 0.05 * (i % 6), 0.3 + 0.05 * (i % 6)
            u = zeros(T)
            for t in 1:T
                u[t] = rho * (t == 1 ? 0.0 : u[t-1]) + e[t] + phi * v[t]
            end
            append!(hy, (1.0 + 0.5 * i) .+ bi[i] .* x .+ u)
            append!(hx, x); append!(hi, fill(i, T)); append!(ht, 1:T)
        end
        mg = estimate_panel_cointreg(hy, hx, hi, ht; method=:fmols, pooling=:group,
                                 trend=:const, bandwidth=bw)
        mp = estimate_panel_cointreg(hy, hx, hi, ht; method=:fmols, pooling=:pooled,
                                 trend=:const, bandwidth=bw)
        @test S.coef(mg)[2] ≈ mean(bi) atol=0.1
        # variance weights ∝ s_i² put ≈ 2.10 on β: structural gap ≈ 0.27
        @test abs(S.coef(mg)[2] - S.coef(mp)[1]) > 0.1
    end

    # ---------------------------------------------------------------------
    # Wave 3 regressions: C-05 (β̄=0 heterogeneous panel SE/CI honesty) &
    # M-13 (pooled DOLS honors dols_se=:robust vs Mark–Sul :lrv)
    # ---------------------------------------------------------------------
    @testset "C-05: group-mean SE does not collapse near β̄ = 0 & sign matches show" begin
        rng = Xoshiro(7)
        N_h = 6; T_h = 100
        hy = Float64[]; hx = Float64[]; hi = Int[]; ht = Int[]
        for i in 1:N_h
            scale = i <= 3 ? 5.0 : 0.5
            b = i <= 3 ? 0.05 : -0.05
            x = scale .* cumsum(randn(rng, T_h))
            y = 1.0 .+ b .* x .+ randn(rng, T_h)
            append!(hy, y); append!(hx, x); append!(hi, fill(i, T_h)); append!(ht, 1:T_h)
        end
        m = estimate_panel_cointreg(hy, hx, hi, ht; method=:fmols, pooling=:group, bandwidth=3)
        # True mean slope is 0 with ±0.05 dispersion -> SE ≈ 0.025–0.06, NOT collapsed to 0.0035!
        @test S.stderror(m)[2] > 0.02
        @test m.tstats[2] ≈ S.coef(m)[2] / S.stderror(m)[2] rtol=1e-12
        @test sign(m.tstats[2]) == sign(S.coef(m)[2])
        ci95 = S.confint(m; level=0.95)
        @test ci95[2, 1] < 0.0 < ci95[2, 2]
        # Full covariance has off-diagonals (not diagonal-only)
        @test abs(S.vcov(m)[1, 2]) > 0.0
    end

    @testset "M-13: pooled DOLS honors dols_se=:robust & Mark–Sul heterogeneous :lrv" begin
        rng = Xoshiro(202613)
        N_d = 8; T_d = 120
        dy = Float64[]; dx = Float64[]; di = Int[]; dt = Int[]
        for i in 1:N_d
            # Strongly heterogeneous scales & residual variances correlated across units
            sx = i <= 4 ? 0.5 : 4.0
            su = i <= 4 ? 0.3 : 3.0
            v = randn(rng, T_d); e = randn(rng, T_d)
            x = sx .* cumsum(v)
            u = zeros(T_d)
            for t in 1:T_d
                u[t] = 0.4 * (t == 1 ? 0.0 : u[t - 1]) + su * e[t] + 0.3 * su * v[t]
            end
            append!(dy, (1.0 + i) .+ 1.5 .* x .+ u)
            append!(dx, x); append!(di, fill(i, T_d)); append!(dt, 1:T_d)
        end
        m_lrv = estimate_panel_cointreg(dy, dx, di, dt; method=:dols, pooling=:pooled,
                                        leads=1, lags=1, bandwidth=3, dols_se=:lrv)
        m_rob = estimate_panel_cointreg(dy, dx, di, dt; method=:dols, pooling=:pooled,
                                        leads=1, lags=1, bandwidth=3, dols_se=:robust)
        @test S.coef(m_lrv) ≈ S.coef(m_rob) atol=1e-12
        @test S.stderror(m_lrv)[1] != S.stderror(m_rob)[1]
        @test all(S.stderror(m_lrv) .> 0) && all(S.stderror(m_rob) .> 0)
        # N=1 degeneracy holds for BOTH :lrv and :robust
        yi1, xi1 = units[1]
        id1 = ones(Int, length(yi1)); t1 = collect(1:length(yi1))
        for se_opt in (:lrv, :robust)
            ms = estimate_cointreg(yi1, xi1; method=:dols, leads=1, lags=1, bandwidth=3, dols_se=se_opt)
            mp = estimate_panel_cointreg(yi1, xi1, id1, t1; method=:dols, pooling=:pooled,
                                         leads=1, lags=1, bandwidth=3, dols_se=se_opt)
            @test S.coef(mp)[1] ≈ S.coef(ms)[2] atol=1e-10
            @test S.vcov(mp)[1, 1] ≈ S.vcov(ms)[2, 2] rtol=1e-8
        end
    end

    @testset "Wave 4B G8 & F5: Panel CointReg calendar time-gap detection, biennial grid & _validate_data" begin
        # 1. Interior calendar gap (unit 1 missing t = 15) throws ArgumentError on both paths
        keep_gap = .!((idv .== 1) .& (tv .== 15))
        @test_throws ArgumentError estimate_panel_cointreg(yv[keep_gap], xv[keep_gap],
                                                           idv[keep_gap], tv[keep_gap];
                                                           method=:fmols, pooling=:group, bandwidth=bw)
        df_gap = DataFrame(country=idv[keep_gap], year=tv[keep_gap], ly=yv[keep_gap], lx=xv[keep_gap])
        @test_throws ArgumentError estimate_panel_cointreg(xtset(df_gap, :country, :year), :ly, :lx;
                                                           method=:fmols, pooling=:group, bandwidth=bw)

        # 2. Duplicate timestamp within a unit throws ArgumentError
        tv_dup = copy(tv); tv_dup[10] = tv_dup[9]
        @test_throws ArgumentError estimate_panel_cointreg(yv, xv, idv, tv_dup;
                                                           method=:fmols, pooling=:group, bandwidth=bw)

        # 3. Regular biennial grid (step = 2, no interior gaps) matches unit-step exactly
        m_ref = estimate_panel_cointreg(yv, xv, idv, tv; method=:fmols, pooling=:group, bandwidth=bw)
        m_bi = estimate_panel_cointreg(yv, xv, idv, 2 .* tv; method=:fmols, pooling=:group, bandwidth=bw)
        @test S.coef(m_bi) ≈ S.coef(m_ref) atol=1e-12
        @test S.vcov(m_bi) ≈ S.vcov(m_ref) atol=1e-12

        # 4. NaN / Inf rejected via DataValidationError
        yv_nan = copy(yv); yv_nan[5] = NaN
        xv_inf = copy(xv); xv_inf[5] = Inf
        @test_throws DataValidationError estimate_panel_cointreg(yv_nan, xv, idv, tv; method=:fmols)
        @test_throws DataValidationError estimate_panel_cointreg(yv, xv_inf, idv, tv; method=:dols)
    end
end
