# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# BVAR forecasting, companion/history reuse, posterior MC honesty counts,
# and Bayesian SVAR identification (SID-04/07/18/19).

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random
using StatsAPI

@testset "BVAR Forecasting" begin
    rng = Xoshiro(42)
    true_A = [0.5 0.1; 0.0 0.4]
    B0_true = [1.0 0.0; 0.3 1.0]
    n = 2
    Y = dgp_var(rng; A=true_A, B0=B0_true, T=100).Y

    @testset "Forecast MSE within 20% of truth-implied" begin
        Yf = dgp_var(Xoshiro(4800); A=true_A, B0=B0_true, T=800).Y
        post_f = estimate_bvar(Yf[1:400, :], 1; n_draws=500, sampler=:direct,
                               rng=Xoshiro(4801))
        Bm = dropdims(mean(post_f.B_draws; dims=1); dims=1)
        Stru = B0_true * B0_true'
        for j in 1:n
            mse = sum((Yf[t+1, j] - dot(vcat(1.0, Yf[t, :]), Bm[:, j]))^2
                      for t in 400:799) / 400
            @test mse <= 1.2 * Stru[j, j]
        end
    end

    @testset "forecast(BVARPosterior, h) and accessors" begin
        rng = Xoshiro(50001)
        post = estimate_bvar(Y, 1; n_draws=80, sampler=:direct, rng=rng)

        fc = forecast(post, 4)
        @test fc isa BVARForecast
        @test fc.horizon == 4
        @test size(fc.forecast) == (4, 2)
        @test size(fc.ci_lower) == (4, 2)
        @test size(fc.ci_upper) == (4, 2)
        @test all(isfinite.(fc.forecast))
        @test all(fc.ci_lower .<= fc.forecast .<= fc.ci_upper)
        @test fc.point_estimate == :mean
        @test fc.conf_level == 0.68

        # Forecast accessors
        @test point_forecast(fc) === fc.forecast
        @test lower_bound(fc) === fc.ci_lower
        @test upper_bound(fc) === fc.ci_upper
        @test forecast_horizon(fc) == 4

        fc_mean = forecast(post, 4; point_estimate=:mean)
        @test fc_mean isa BVARForecast
        @test fc_mean.point_estimate == :mean
        @test all(fc_mean.ci_lower .<= fc_mean.forecast .<= fc_mean.ci_upper)

        @test_throws ArgumentError forecast(post, 0)
        @test_throws ArgumentError forecast(post, -1)

        fc_90 = forecast(post, 3; conf_level=0.90, n_draws=10)
        @test fc_90 isa BVARForecast
        @test fc_90.conf_level == Float64(0.90)
        @test fc_90.horizon == 3
    end

    @testset "BVARForecast show with :median and :mean" begin
        Y_sh = randn(Xoshiro(1449), 100, 2)
        post = estimate_bvar(Y_sh, 2; n_draws=50, varnames=["GDP", "INF"], seed=1449)

        fc_med = forecast(post, 5; point_estimate=:median)
        @test fc_med isa BVARForecast
        @test fc_med.point_estimate == :median
        out_med = sprint(show, fc_med)
        @test occursin("Bayesian VAR Forecast", out_med)
        @test occursin("Horizon", out_med)
        @test occursin("Post. Median", out_med)
        @test occursin("GDP", out_med)
        @test occursin("INF", out_med)

        fc_mn = forecast(post, 3; point_estimate=:mean)
        @test fc_mn.point_estimate == :mean
        out_mn = sprint(show, fc_mn)
        @test occursin("Post. Mean", out_mn)
        @test occursin("Credibility", out_mn)
    end
end

@testset "BVAR forecast companion/history reuse (#210 box B, box C)" begin
    n, p = 2, 3
    rng = Random.Xoshiro(101)
    draws = [[0.2 .* randn(rng, n, n) for _ in 1:p] for _ in 1:5]
    comp_reuse = zeros(n * p, n * p)
    if p > 1
        comp_reuse[n+1:end, 1:n*(p-1)] = Matrix{Float64}(I, n*(p-1), n*(p-1))
    end
    for A_list in draws
        comp_fresh = zeros(n * p, n * p)
        for lag in 1:p
            comp_fresh[1:n, (lag-1)*n+1:lag*n] = A_list[lag]
        end
        if p > 1
            comp_fresh[n+1:end, 1:n*(p-1)] = Matrix{Float64}(I, n*(p-1), n*(p-1))
        end
        for lag in 1:p
            comp_reuse[1:n, (lag-1)*n+1:lag*n] = A_list[lag]
        end
        @test comp_reuse == comp_fresh
        @test eigvals(comp_reuse) == eigvals(comp_fresh)
    end

    hist_vcat = randn(rng, p, n)
    hist_inpl = copy(hist_vcat)
    for _ in 1:8
        y_hat = randn(rng, n)
        hist_vcat = vcat(@view(hist_vcat[2:end, :]), y_hat')
        for r in 1:(p - 1)
            @views hist_inpl[r, :] .= hist_inpl[r + 1, :]
        end
        @views hist_inpl[p, :] .= y_hat
        @test hist_inpl == hist_vcat
    end

    Yd = dgp_var(Random.Xoshiro(20210); A=[0.5 0.1; 0.05 0.4],
                 B0=Matrix{Float64}(I, n, n), T=140).Y
    post = estimate_bvar(Yd, 2; n_draws=80, sampler=:direct, rng=Xoshiro(9090))
    fc1 = forecast(post, 6; rng=Xoshiro(31337))
    fc2 = forecast(post, 6; rng=Xoshiro(31337))
    @test fc1.forecast == fc2.forecast
    @test fc1.ci_lower == fc2.ci_lower
    @test fc1.ci_upper == fc2.ci_upper
    @test all(isfinite, fc1.forecast)
    @test all(fc1.ci_upper .>= fc1.ci_lower)
    mm_fc1 = posterior_mean_model(post)
    @test maximum(abs, fc1.forecast[1, :] .- vec(StatsAPI.predict(mm_fc1, 1)[1:1, :])) < 0.5
end

@testset "BVAR IRF MC honesty counts (#244)" begin
    rng = Xoshiro(4244)
    Y = randn(rng, 120, 2)
    post = estimate_bvar(Y, 2; n_draws=80, sampler=:direct, rng=rng)
    b = irf(post, 8; method=:cholesky)
    @test b.n_requested == 80
    @test b.n_effective + b.n_failed == b.n_requested
    @test 0 <= b.n_failed <= b.n_requested

    bc = cumulative_irf(b)
    @test (bc.n_requested, bc.n_effective, bc.n_failed) == (b.n_requested, b.n_effective, b.n_failed)

    q = zeros(8, 2, 2, 3); pe = zeros(8, 2, 2); vars = ["y1", "y2"]; shk = ["s1", "s2"]; ql = [0.16, 0.5, 0.84]
    b_drop = MacroEconometricModels.BayesianImpulseResponse{Float64}(q, pe, 8, vars, shk, ql, nothing, 100, 60, 40)
    s = sprint(show, b_drop)
    @test occursin("Effective draws", s) && occursin("60/100", s) && occursin("40 dropped", s)
    @test !occursin("Effective draws", sprint(show, b))

    f = fevd(post, 8; method=:cholesky)
    @test f.n_requested == 80
    @test f.n_effective + f.n_failed == f.n_requested
    q_fevd = zeros(2, 2, 8, 3); pe_fevd = zeros(2, 2, 8)
    f_drop = MacroEconometricModels.BayesianFEVD{Float64}(q_fevd, pe_fevd, 8, vars, shk, ql, 100, 70, 30)
    sf = sprint(show, f_drop)
    @test occursin("70/100", sf) && occursin("30 dropped", sf)
    @test !occursin("Effective draws", sprint(show, f))

    hd = historical_decomposition(post; method=:cholesky)
    @test hd.n_requested == 80
    @test hd.n_effective + hd.n_failed == hd.n_requested
    Te = hd.T_eff; q4 = zeros(Te, 2, 2, 3); p3 = zeros(Te, 2, 2); q3 = zeros(Te, 2, 3); m2 = zeros(Te, 2)
    hd_drop = MacroEconometricModels.BayesianHistoricalDecomposition{Float64}(
        q4, p3, q3, m2, m2, m2, Te, vars, shk, ql, :cholesky, 100, 70, 30)
    sh = sprint(show, hd_drop)
    @test occursin("70/100", sh) && occursin("30 dropped", sh)
    @test !occursin("Effective draws", sprint(show, hd))
end

@testset "SID-07 IdentificationError in posterior loops" begin
    rng = Xoshiro(736)
    Y = randn(rng, 80, 2)
    post = estimate_bvar(Y, 1; n_draws=40, burnin=10, rng=rng)
    impossible(irf_v) = irf_v[1, 1, 1] > 1e6
    @test_throws IdentificationError irf(post, 5; method=:sign, check_func=impossible, max_draws=3)
    @test_throws IdentificationError historical_decomposition(post; method=:sign, check_func=impossible, max_draws=3)
    pos(irf_v) = irf_v[1, 1, 1] > 0
    r = irf(post, 5; method=:sign, check_func=pos, max_draws=20)
    @test r isa BayesianImpulseResponse
    @test r.n_failed == r.n_requested - r.n_effective
    r1 = irf(post, 5; method=:sign, check_func=pos, max_draws=1)
    @test r1 isa BayesianImpulseResponse
    @test r1.n_failed == r1.n_requested - r1.n_effective
    @test r1.n_failed > 0
    @test r1.n_effective > 0
    hd1 = historical_decomposition(post; method=:sign, check_func=pos, max_draws=1)
    @test hd1 isa BayesianHistoricalDecomposition
    @test hd1.n_failed == hd1.n_requested - hd1.n_effective
    @test hd1.n_failed > 0
    @test hd1.n_effective > 0

    restr = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
    ar1 = identify_arias_bayesian(post, restr, 5; n_rotations=1)
    @test ar1 isa BayesianSetIdentifiedSVAR
    @test ar1.n_unidentified > 0
    @test ar1.total_accepted > 0
    @test ar1.n_degenerate_weights >= 0
    restr_imp = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive),
                                           sign_restriction(1, 1, :negative)])
    @test_throws IdentificationError identify_arias_bayesian(post, restr_imp, 5; n_rotations=3)

    rng_a = Xoshiro(748)
    ir_arias = irf(post, 5; method=:arias, restrictions=restr, max_draws=1, rng=copy(rng_a))
    ar_ref = identify_arias_bayesian(post, restr, 5; n_rotations=1, rng=copy(rng_a))
    @test ir_arias isa BayesianImpulseResponse
    @test ir_arias.quantiles ≈ irf(ar_ref).quantiles
    rng_f = Xoshiro(749)
    fv_arias = fevd(post, 5; method=:arias, restrictions=restr, max_draws=1, rng=copy(rng_f))
    ar_f = identify_arias_bayesian(post, restr, 5; n_rotations=1, rng=copy(rng_f))
    @test fv_arias isa BayesianFEVD
    @test fv_arias.quantiles ≈ fevd(ar_f).quantiles
    err = try
        historical_decomposition(post; method=:arias, restrictions=restr)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("identify_arias_bayesian", err.msg)
end

@testset "SID-04 fallback P_ref when posterior-mean Q unidentified" begin
    n, p, Tobs = 2, 1, 80
    A = [0.5 0.0; 0.0 0.5]
    Y = zeros(Tobs, n)
    Y[1, :] = [2.0, -1.5]
    for t in 2:Tobs
        Y[t, :] = A * Y[t-1, :]
    end
    B_true = [0.0 0.0; 0.5 0.0; 0.0 0.5]
    Δ = [0.0 0.0; 0.0 0.15; 0.15 0.0]
    B_draws = zeros(3, 3, 2)
    B_draws[1, :, :] = B_true
    B_draws[2, :, :] = B_true + Δ
    B_draws[3, :, :] = B_true - Δ
    Sigma_draws = zeros(3, 2, 2)
    for s in 1:3
        Sigma_draws[s, :, :] .= Matrix(1.0I, 2, 2)
    end
    post = BVARPosterior{Float64}(B_draws, Sigma_draws, 3, p, n, Y, :normal, :direct, ["y1", "y2"])
    s = collect(range(-2.0, 2.0; length=Tobs))
    results, ns = @test_logs (:warn, r"reference Q could not be identified") match_mode = :any begin
        MacroEconometricModels.process_posterior_samples(post,
            (m, Q, h) -> MacroEconometricModels.compute_irf(m, Q, h);
            method=:smooth_transition, horizon=4, transition_var=s)
    end
    @test ns >= 2
    @test length(results) == ns
    @test all(r -> size(r) == (4, n, n) && all(isfinite, r), results)
    for r in results
        @test maximum(abs, r[1, :, :] * r[1, :, :]' .- I(2)) < 1e-12
    end
end

@testset "SID-18 identify_robust_bayes on BVARPosterior" begin
    rng = Xoshiro(747)
    Y = randn(rng, 50, 2)
    post = estimate_bvar(Y, 1; n_draws=10, burnin=3, seed=747)
    r = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive),
                                   sign_restriction(2, 1, :positive)])
    nrot = 16
    rng = Xoshiro(747)
    res = identify_robust_bayes(post, r, 2; conf_level=0.68, solver=:optimize,
                                n_rotations=nrot, rng=copy(rng))
    @test res isa RobustBayesResult
    @test res.empty_set_prob == 0
    @test 0 <= res.informativeness <= 1
    rand(rng, UInt64, post.n_draws)
    q_lo = (1 - 0.68) / 2
    arias = identify_arias_bayesian(post, r, 2; n_rotations=nrot,
                                    quantiles=[q_lo, 0.5, 1 - q_lo],
                                    compute_weights=true, rng=rng)
    @test res.single_prior_lower ≈ arias.irf_quantiles[:, :, :, 1]
    @test res.single_prior_upper ≈ arias.irf_quantiles[:, :, :, end]
    w = arias.weights
    n_acc = size(arias.irf_draws, 1)
    H, n, _ = size(res.robust_lower)
    for h in 1:H, i in 1:n, j in 1:n
        cl = res.robust_lower[h, i, j]
        cu = res.robust_upper[h, i, j]
        (isfinite(cl) && isfinite(cu)) || continue
        mass = zero(eltype(w))
        for s in 1:n_acc
            η = arias.irf_draws[s, h, i, j]
            if cl - 1e-10 <= η <= cu + 1e-10
                mass += w[s]
            end
        end
        @test mass >= res.level - 1e-12
    end
end

@testset "BVARPosterior central= keyword support (#1045)" begin
    rng = Xoshiro(1045)
    Y = dgp_var(rng; T=90).Y
    post = estimate_bvar(Y, 2; n_draws=120, burnin=40, rng=rng)

    # irf: central=:median matches point_estimate=:median and differs from :mean
    ir_mean = irf(post, 6; point_estimate=:mean, threaded=false)
    ir_pe   = irf(post, 6; point_estimate=:median, threaded=false)
    ir_cen  = irf(post, 6; central=:median, threaded=false)
    @test ir_cen.point_estimate == ir_pe.point_estimate
    @test maximum(abs.(ir_cen.point_estimate .- ir_mean.point_estimate)) > 0

    # fevd & generalized_fevd
    fv_pe  = fevd(post, 6; point_estimate=:median, threaded=false)
    fv_cen = fevd(post, 6; central=:median, threaded=false)
    @test fv_cen.point_estimate == fv_pe.point_estimate

    gfv_pe  = generalized_fevd(post, 6; point_estimate=:median, threaded=false)
    gfv_cen = generalized_fevd(post, 6; central=:median, threaded=false)
    @test gfv_cen.point_estimate == gfv_pe.point_estimate

    # historical_decomposition
    hd_pe  = historical_decomposition(post; point_estimate=:median, threaded=false, seed=77)
    hd_cen = historical_decomposition(post; central=:median, threaded=false, seed=77)
    @test hd_cen.point_estimate == hd_pe.point_estimate

    # forecast & conditional_forecast
    fc_pe  = forecast(post, 4; point_estimate=:median, seed=88)
    fc_cen = forecast(post, 4; central=:median, seed=88)
    @test fc_cen.forecast == fc_pe.forecast
    @test fc_cen.point_estimate === :median

    conds = [forecast_condition(1, 1, 0.0)]
    cf_pe  = conditional_forecast(post, conds, 4; point_estimate=:median, seed=99)
    cf_cen = conditional_forecast(post, conds, 4; central=:median, seed=99)
    @test cf_cen.forecast == cf_pe.forecast

    # Conflict & invalid token validation
    @test_throws ArgumentError irf(post, 4; central=:mean, point_estimate=:median)
    @test_throws ArgumentError irf(post, 4; central=:mode)
    @test_throws ArgumentError forecast(post, 4; central=:mode)
end
