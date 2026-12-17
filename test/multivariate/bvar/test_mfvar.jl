# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# T251 (#350): Schorfheide-Song mixed-frequency Bayesian VAR.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics


const _M = MacroEconometricModels

# DGP-03 (#792): latent high-frequency VAR(1) path on the shared simulator
# (same design as the GLP file's historical DGP).
const _MF_A = [0.6 0.1; 0.15 0.5]
const _MF_B0 = [0.4 0.0; 0.1 0.3]

"""Latent high-frequency VAR(1) path with known truth."""
function _mf_sim(rng::AbstractRNG, T_hf::Int)
    return dgp_var(rng; A=_MF_A, B0=_MF_B0, T=T_hf).Y
end

"""Aggregate column `col` of `Z` to the low frequency, blanking the other rows."""
function _mf_blank(Z::Matrix{Float64}, col::Int, kind::Symbol, m::Int)
    w = _M._mf_agg_weights(kind, m, Float64)
    T_hf = size(Z, 1)
    data = copy(Z)
    for t in 1:T_hf
        if t % m == 0 && t >= length(w)
            data[t, col] = sum(w[j] * Z[t-j+1, col] for j in eachindex(w))
        else
            data[t, col] = NaN
        end
    end
    return data
end

@testset "Mixed-Frequency VAR" begin

# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

@testset "temporal aggregation weights" begin
    @test _M._mf_agg_weights(:stock, 3, Float64) == [1.0]
    @test _M._mf_agg_weights(:flow, 3, Float64) == [1.0, 1.0, 1.0]
    @test _M._mf_agg_weights(:average, 3, Float64) ≈ fill(1 / 3, 3)
    # Mariano-Murasawa triangular filter [1,2,3,2,1]/3 over 2m-1 = 5 lags
    @test _M._mf_agg_weights(:growth, 3, Float64) ≈ [1, 2, 3, 2, 1] ./ 3
    @test _M._mf_agg_weights(:growth, 4, Float64) ≈ [1, 2, 3, 4, 3, 2, 1] ./ 4
    @test sum(_M._mf_agg_weights(:growth, 3, Float64)) ≈ 3.0
    @test sum(_M._mf_agg_weights(:average, 5, Float64)) ≈ 1.0

    @test_throws ArgumentError _M._mf_agg_weights(:bogus, 3, Float64)
    @test_throws ArgumentError _M._mf_agg_weights(:flow, 0, Float64)
end

@testset "observation rows at reference and non-reference dates" begin
    n, L, m = 2, 3, 3
    is_low = [false, true]
    weights = [[1.0], _M._mf_agg_weights(:flow, m, Float64)]
    data = [1.0 NaN; 2.0 NaN; 3.0 9.0]

    # A non-reference date sees only the high-frequency series
    Z1, y1 = _M._mf_obs_rows(1, data, is_low, weights, n, L)
    @test size(Z1) == (1, n * L)
    @test y1 == [1.0]
    @test Z1[1, 1] == 1.0 && all(Z1[1, 2:end] .== 0.0)

    # A reference date adds the aggregation row spanning the lag blocks
    Z3, y3 = _M._mf_obs_rows(3, data, is_low, weights, n, L)
    @test size(Z3) == (2, n * L)
    @test y3 == [3.0, 9.0]
    @test Z3[1, 1] == 1.0
    # variable 2 at lags 0,1,2 lives at state positions 2, n+2, 2n+2
    @test Z3[2, 2] == 1.0 && Z3[2, n+2] == 1.0 && Z3[2, 2n+2] == 1.0

    # Nothing observed ⇒ empty system
    Ze, ye = _M._mf_obs_rows(1, fill(NaN, 1, 2), is_low, weights, n, L)
    @test isempty(ye) && size(Ze) == (0, n * L)
end

@testset "companion transition, drift and singular state noise" begin
    n, p, L = 2, 1, 3
    B = [0.1 0.2; 0.6 0.15; 0.1 0.5]        # [c'; A1']  (k × n, k = 1 + n p)
    Sigma = [0.16 0.02; 0.02 0.09]
    Tm, drift, Q = _M._mf_companion(B, Sigma, n, p, L)

    @test size(Tm) == (n * L, n * L)
    @test Tm[1:n, 1:n] == Matrix(B[2:3, :]')      # top block is A₁
    @test Tm[(n+1):(2n), 1:n] == Matrix{Float64}(I, n, n)   # shift register
    @test all(Tm[1:n, (n+1):end] .== 0.0)         # p = 1 ⇒ no higher lags
    @test drift[1:n] == B[1, :]
    @test all(drift[(n+1):end] .== 0.0)
    @test Q[1:n, 1:n] == Sigma
    @test all(Q[(n+1):end, :] .== 0.0)            # noise only in the top block
end

# ─────────────────────────────────────────────────────────────────────────────
# The defining property: the aggregation identity
# ─────────────────────────────────────────────────────────────────────────────

@testset "the latent path reproduces the low-frequency observations exactly" begin
    T_hf = 150
    Z = _mf_sim(Random.Xoshiro(4), T_hf)
    for kind in (:flow, :average, :growth, :stock)
        m = 3
        data = _mf_blank(Z, 2, kind, m)
        post = estimate_mfvar(data, 1; low_freq=[2], aggregation=kind, freq_ratio=m,
                              n_draws=80, burnin=80,
                              rng=Random.Xoshiro(3))
        w = _M._mf_agg_weights(kind, m, Float64)
        mu, _ = latent_path(post)

        errs = Float64[]
        for t in 1:T_hf
            isnan(data[t, 2]) && continue
            push!(errs, abs(sum(w[j] * mu[t-j+1, 2] for j in eachindex(w)) - data[t, 2]))
        end
        # The aggregation is noiseless, so the Durbin-Koopman draw satisfies it by
        # construction up to the filter jitter — not merely approximately.
        @test maximum(errs) < 1e-5

        # ... and it holds draw by draw, not just in the posterior mean
        d = 1
        errs_d = Float64[]
        for t in 1:T_hf
            isnan(data[t, 2]) && continue
            push!(errs_d, abs(sum(w[j] * post.Z_draws[d, t-j+1, 2] for j in eachindex(w)) -
                              data[t, 2]))
        end
        @test maximum(errs_d) < 1e-5
    end
end

@testset "high-frequency series pass through untouched" begin
    Z = _mf_sim(Random.Xoshiro(6), 120)
    data = _mf_blank(Z, 2, :flow, 3)
    post = estimate_mfvar(data, 1; low_freq=[2], aggregation=:flow,
                          n_draws=40, burnin=40, rng=Random.Xoshiro(5))
    for d in 1:size(post.Z_draws, 1)
        @test post.Z_draws[d, :, 1] ≈ Z[:, 1] atol = 1e-12
    end
end

@testset "the interpolated path tracks a known latent truth" begin
    T_hf = 240
    Z = _mf_sim(Random.Xoshiro(1), T_hf)
    data = _mf_blank(Z, 2, :flow, 3)
    post = estimate_mfvar(data, 1; low_freq=[2], aggregation=:flow, freq_ratio=3,
                          n_draws=200, burnin=200,
                          varnames=["m", "q"], rng=Random.Xoshiro(3))

    mu, qs = latent_path(post)
    @test size(mu) == (T_hf, 2)
    @test size(qs) == (T_hf, 2, 3)
    @test all(qs[:, :, 1] .<= qs[:, :, 2] .<= qs[:, :, 3])

    truth = Z[4:end, 2]
    est = mu[4:end, 2]
    rmse = sqrt(mean((est .- truth) .^ 2))
    @test rmse < 0.8 * std(truth)          # materially better than the unconditional mean
    @test cor(est, truth) > 0.65

    # The bands cover the truth most of the time
    covered = mean(qs[4:end, 2, 1] .<= truth .<= qs[4:end, 2, 3])
    @test covered > 0.5
end

# ─────────────────────────────────────────────────────────────────────────────
# Reduction to the single-frequency BVAR
# ─────────────────────────────────────────────────────────────────────────────

@testset "no low-frequency series reduces to the conjugate BVAR" begin
    Z = _mf_sim(Random.Xoshiro(9), 180)
    post = estimate_mfvar(Z, 1; n_draws=300, burnin=100,
                          rng=Random.Xoshiro(9))
    bv = estimate_bvar(Z, 1; n_draws=300, rng=Random.Xoshiro(9))

    @test isempty(post.low_freq)
    Bm = dropdims(mean(post.B_draws; dims=1); dims=1)
    Bb = dropdims(mean(bv.B_draws; dims=1); dims=1)
    @test Bm ≈ Bb atol = 0.05
    Sm = dropdims(mean(post.Sigma_draws; dims=1); dims=1)
    Sb = dropdims(mean(bv.Sigma_draws; dims=1); dims=1)
    @test Sm ≈ Sb atol = 0.02

    # With nothing latent the state path is exactly the data at every draw
    for d in 1:size(post.Z_draws, 1)
        @test post.Z_draws[d, :, :] ≈ Z atol = 1e-12
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Downstream analysis
# ─────────────────────────────────────────────────────────────────────────────

@testset "forecasts and IRFs at the high frequency" begin
    Z = _mf_sim(Random.Xoshiro(11), 150)
    data = _mf_blank(Z, 2, :growth, 3)
    post = estimate_mfvar(data, 1; low_freq=[2], aggregation=:growth,
                          n_draws=100, burnin=80, varnames=["m", "q"],
                          rng=Random.Xoshiro(13))

    fc = forecast(post, 6)
    @test size(fc.forecast) == (6, 2)
    # T159: kept — bands-contain-point ordering below guards the forecast level.
    @test all(isfinite, fc.forecast)
    @test all(isfinite, fc.ci_lower) && all(isfinite, fc.ci_upper)
    @test all(fc.ci_lower .<= fc.forecast .<= fc.ci_upper)

    r = irf(post, 8; method=:cholesky)
    @test size(r.point_estimate) == (8, 2, 2)
    @test all(isfinite, r.point_estimate)
    # T159: Cholesky impact diagonals are positive per draw, hence positive in the posterior mean.
    @test r.point_estimate[1, 1, 1] > 0
    @test r.point_estimate[1, 2, 2] > 0
    @test all(isfinite, r.quantiles)
    # T159: per-cell quantiles are sorted by construction.
    @test all(r.quantiles[:, :, :, 1] .<= r.quantiles[:, :, :, end])
end

# ─────────────────────────────────────────────────────────────────────────────
# Interface
# ─────────────────────────────────────────────────────────────────────────────

@testset "frequency ratios, reproducibility, validation and display" begin
    Z = _mf_sim(Random.Xoshiro(17), 160)

    # A 4:1 ratio works as well as 3:1
    d4 = _mf_blank(Z, 2, :flow, 4)
    p4 = estimate_mfvar(d4, 1; low_freq=[2], aggregation=:flow, freq_ratio=4,
                        n_draws=40, burnin=40, rng=Random.Xoshiro(4))
    @test p4.freq_ratio == 4
    w4 = _M._mf_agg_weights(:flow, 4, Float64)
    mu4, _ = latent_path(p4)
    errs = [abs(sum(w4[j] * mu4[t-j+1, 2] for j in eachindex(w4)) - d4[t, 2])
            for t in 1:160 if !isnan(d4[t, 2])]
    @test maximum(errs) < 1e-5

    data = _mf_blank(Z, 2, :flow, 3)
    a = estimate_mfvar(data, 1; low_freq=[2], n_draws=30, burnin=30, aggregation=:flow,
                       rng=Random.Xoshiro(77))
    b = estimate_mfvar(data, 1; low_freq=[2], n_draws=30, burnin=30, aggregation=:flow,
                       rng=Random.Xoshiro(77))
    @test a.B_draws == b.B_draws
    @test a.Z_draws == b.Z_draws
    @test _M.n_draws(a) == 30
    @test size(a.B_draws) == (30, 1 + 2 * 1, 2)
    @test size(a.Z_draws) == (30, 160, 2)

    # Per-series aggregation rules
    two_low = copy(Z)
    two_low[:, 1] = _mf_blank(Z, 1, :stock, 3)[:, 1]
    two_low[:, 2] = _mf_blank(Z, 2, :flow, 3)[:, 2]
    pm = estimate_mfvar(two_low, 1; low_freq=[1, 2], aggregation=[:stock, :flow],
                        n_draws=30, burnin=30, rng=Random.Xoshiro(19))
    @test pm.aggregation == [:stock, :flow]

    @test_throws ArgumentError estimate_mfvar(data, 0; low_freq=[2])
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2], n_draws=0)
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[9])
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2, 2])
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2], prior=:bogus)
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2], freq_ratio=0)
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2],
                                              aggregation=[:flow, :flow])
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=[2], varnames=["only"])
    # A high-frequency series containing NaN is a specification error, not silent latency
    @test_throws ArgumentError estimate_mfvar(data, 1; low_freq=Int[])

    out = sprint(show, a)
    @test occursin("Mixed-Frequency VAR", out)
    @test occursin("Schorfheide-Song", out)
    @test occursin("Interpolated high-frequency path", out)
    @test report(a) === nothing

    single = estimate_mfvar(Z, 1; n_draws=20, burnin=20, rng=Random.Xoshiro(2))
    @test occursin("single frequency", sprint(show, single))
end

@testset "MV1-C03 & MED-01: decimal-scale MF-VAR, large-level equivariance & ragged-edge forecast" begin
    # MV1-C03: decimal-scale (sd = 0.005) growth-rate MF-VAR must preserve data Sigma scale (~2.5e-5),
    # never inflating toward fixed I_n (which previously blew up Sigma by ~1e14×).
    rng = Random.Xoshiro(11021)
    Z_dec = 0.005 .* _mf_sim(rng, 120)
    data_dec = _mf_blank(Z_dec, 2, :growth, 3)
    post_dec = estimate_mfvar(data_dec, 1; low_freq=[2], aggregation=:growth,
                              prior=:minnesota, n_draws=120, burnin=100, rng=Random.Xoshiro(11022))
    S_dec = dropdims(mean(post_dec.Sigma_draws; dims=1); dims=1)
    @test all(isfinite, S_dec)
    @test all(1e-7 .< diag(S_dec) .< 1e-2)

    # Also verify :diffuse prior on decimal-scale MF-VAR stays cleanly scaled
    post_dec_d = estimate_mfvar(data_dec, 1; low_freq=[2], aggregation=:growth,
                                prior=:diffuse, n_draws=100, burnin=80, rng=Random.Xoshiro(11023))
    S_dec_d = dropdims(mean(post_dec_d.Sigma_draws; dims=1); dims=1)
    @test all(1e-7 .< diag(S_dec_d) .< 1e-2)

    # MED-01 (a): large-level series (level ≈ 500) must not pull initial latent states toward zero
    rng = Random.Xoshiro(11024)
    Z_big = 500.0 .+ _mf_sim(rng, 90)
    data_big = _mf_blank(Z_big, 2, :stock, 3)
    post_big = estimate_mfvar(data_big, 1; low_freq=[2], aggregation=:stock,
                              n_draws=80, burnin=80, rng=Random.Xoshiro(11025))
    mu_big, _ = latent_path(post_big)
    @test abs(mu_big[1, 2] - 500.0) < 20.0
    @test abs(mean(mu_big[:, 2]) - 500.0) < 5.0

    # MED-01 (b): ragged-edge forecast(::MFVARPosterior) initializes each draw from its own Z_draws[s],
    # capturing terminal-state uncertainty lost by fixed-Zbar _mf_as_bvar.
    rng = Random.Xoshiro(11026)
    Z_rag = _mf_sim(rng, 120)
    data_rag = _mf_blank(Z_rag, 2, :stock, 3)
    data_rag[(end - 2):end, 2] .= NaN  # 3-month ragged edge on low-frequency series
    post_rag = estimate_mfvar(data_rag, 1; low_freq=[2], aggregation=:stock,
                              n_draws=120, burnin=100, rng=Random.Xoshiro(11027))
    fc_mf = forecast(post_rag, 4; conf_level=0.90, rng=Random.Xoshiro(11028))
    fc_fixed = forecast(_M._mf_as_bvar(post_rag), 4; conf_level=0.90, rng=Random.Xoshiro(11028))
    @test size(fc_mf.forecast) == (4, 2)
    @test all(fc_mf.ci_lower .<= fc_mf.forecast .<= fc_mf.ci_upper)
    # Ragged-edge uncertainty widens h=1 band on the low-frequency series relative to fixed Zbar
    @test (fc_mf.ci_upper[1, 2] - fc_mf.ci_lower[1, 2]) >
          0.95 * (fc_fixed.ci_upper[1, 2] - fc_fixed.ci_lower[1, 2])
    @test fc_mf.forecast != fc_fixed.forecast
end

@testset "n_draws posterior subsampling on BVARPosterior and MFVARPosterior" begin
    rng = Xoshiro(11030)
    Z_sub = _mf_sim(rng, 120)
    data_sub = _mf_blank(Z_sub, 2, :stock, 3)

    mf_post = estimate_mfvar(data_sub, 1; low_freq=[2], aggregation=:stock,
                             n_draws=40, burnin=40, varnames=["m", "q"],
                             rng=Xoshiro(11031))
    _mf_sub_15 = MFVARPosterior{Float64}(
        mf_post.B_draws[1:15, :, :],
        mf_post.Sigma_draws[1:15, :, :],
        mf_post.Z_draws[1:15, :, :],
        mf_post.data, mf_post.p, mf_post.n, mf_post.T_hf,
        mf_post.low_freq, mf_post.freq_ratio, mf_post.aggregation,
        mf_post.varnames, mf_post.manifest,
    )

    r_mf_15 = irf(mf_post, 12; n_draws=15, rng=Xoshiro(11032))
    r_mf_ref = irf(_mf_sub_15, 12; rng=Xoshiro(11032))
    r_mf_all = irf(mf_post, 12; rng=Xoshiro(11032))
    @test r_mf_15.n_requested == 15
    @test r_mf_15.n_effective == r_mf_ref.n_effective
    @test r_mf_15.point_estimate == r_mf_ref.point_estimate
    @test r_mf_15.quantiles == r_mf_ref.quantiles
    @test r_mf_15._draws == r_mf_ref._draws
    @test r_mf_all.n_requested == 40
    @test r_mf_15.point_estimate != r_mf_all.point_estimate

    bvar_post = estimate_bvar(Z_sub, 1; n_draws=30, varnames=["m", "q"],
                              rng=Xoshiro(11033))
    bvar_sub_10 = BVARPosterior{Float64}(
        bvar_post.B_draws[1:10, :, :],
        bvar_post.Sigma_draws[1:10, :, :],
        10, bvar_post.p, bvar_post.n, bvar_post.data,
        bvar_post.prior, bvar_post.sampler, bvar_post.varnames, bvar_post.manifest,
    )

    ir_10 = irf(bvar_post, 8; n_draws=10, rng=Xoshiro(11034))
    ir_ref = irf(bvar_sub_10, 8; rng=Xoshiro(11034))
    ir_cap = irf(bvar_post, 8; n_draws=100, rng=Xoshiro(11034))
    ir_full = irf(bvar_post, 8; rng=Xoshiro(11034))
    @test ir_10.n_requested == 10
    @test ir_10.n_effective == ir_ref.n_effective
    @test ir_10.point_estimate == ir_ref.point_estimate
    @test ir_10.quantiles == ir_ref.quantiles
    @test ir_10._draws == ir_ref._draws
    @test ir_10.point_estimate != ir_full.point_estimate
    @test ir_cap.n_requested == 30
    @test ir_cap.point_estimate == ir_full.point_estimate

    fv_10 = fevd(bvar_post, 8; n_draws=10, rng=Xoshiro(11035))
    fv_ref = fevd(bvar_sub_10, 8; rng=Xoshiro(11035))
    fv_full = fevd(bvar_post, 8; rng=Xoshiro(11035))
    @test fv_10.n_requested == 10
    @test fv_10.n_effective == fv_ref.n_effective
    @test fv_10.point_estimate == fv_ref.point_estimate
    @test fv_10.quantiles == fv_ref.quantiles
    @test fv_10.point_estimate != fv_full.point_estimate

    hd_10 = historical_decomposition(bvar_post, 10; n_draws=10, rng=Xoshiro(11036))
    hd_ref = historical_decomposition(bvar_sub_10, 10; rng=Xoshiro(11036))
    hd_full = historical_decomposition(bvar_post, 10; rng=Xoshiro(11036))
    @test hd_10.n_requested == 10
    @test hd_10.n_effective == hd_ref.n_effective
    @test hd_10.point_estimate == hd_ref.point_estimate
    @test hd_10.quantiles == hd_ref.quantiles
    @test hd_10.initial_point_estimate == hd_ref.initial_point_estimate
    @test hd_10.initial_quantiles == hd_ref.initial_quantiles
    @test hd_10.shocks_point_estimate == hd_ref.shocks_point_estimate
    @test hd_10.point_estimate != hd_full.point_estimate

    @test_throws ArgumentError irf(bvar_post, 8; n_draws=0)
    @test_throws ArgumentError fevd(bvar_post, 8; n_draws=-1)
    @test_throws ArgumentError historical_decomposition(bvar_post, 10; n_draws=0)
    @test_throws ArgumentError irf(mf_post, 12; n_draws=0)
end

end  # @testset "Mixed-Frequency VAR"
