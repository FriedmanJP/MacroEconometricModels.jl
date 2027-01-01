# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Distributions
using Random
using ForwardDiff
using StatsAPI
using MacroEconometricModels

const M = MacroEconometricModels
const qfm_predict = MacroEconometricModels.predict
const qfm_fitted = MacroEconometricModels.fitted
const qfm_residuals = MacroEconometricModels.residuals
const qfm_r2 = MacroEconometricModels.r2
const qfm_nobs = MacroEconometricModels.nobs
const qfm_dof = MacroEconometricModels.dof

function _qfm_trace_r2(A::AbstractMatrix, B::AbstractMatrix)
    QA = Matrix(qr(A).Q)
    QB = Matrix(qr(B).Q)
    size(QA, 2) == size(QB, 2) ||
        throw(DimensionMismatch("_qfm_trace_r2 requires equal column counts"))
    return tr((QA' * QB) * (QB' * QA)) / size(B, 2)
end

function _qfm_chordal_dist(A::AbstractMatrix, B::AbstractMatrix)
    QA = Matrix(qr(A).Q)
    QB = Matrix(qr(B).Q)
    r = size(QA, 2)
    r == size(QB, 2) || throw(DimensionMismatch("_qfm_chordal_dist requires equal column counts"))
    svals = svdvals(QA' * QB)
    return sqrt(max(0.0, r - sum(abs2, svals))), minimum(svals)
end

_qfm_vec_r2(a::AbstractVector, b::AbstractVector) = cor(a, b)^2

function _qfm_check_norm_invariants(m::QuantileFactorModel{T}; tol::Real=1e-10) where {T}
    T_obs, N = size(m.X)
    r = m.r
    F, L = m.factors, m.loadings
    @test size(F) == (T_obs, r)
    @test size(L) == (N, r)
    @test length(m.sigma_sq) == r
    @test norm(F' * F / T(T_obs) - Matrix{T}(I, r, r)) < tol
    @test norm(L' * L / T(N) - Diagonal(m.sigma_sq)) < tol
    @test issorted(m.sigma_sq; rev=true)
    @test all(x -> x >= zero(T), m.sigma_sq)
    for j in 1:r
        col = @view L[:, j]
        idx = findfirst(x -> abs(x) > T(1e-8), col)
        i = idx === nothing ? argmax(abs.(col)) : idx
        if abs(L[i, j]) > zero(T)
            @test L[i, j] > zero(T)
        end
    end
end

@testset "Quantile Factor Model — Estimation & Standard Errors (QFM-02/03)" begin

    @testset "IQR objective monotonicity across iterations" begin
        rng = Random.Xoshiro(88401)
        T_obs, N = 120, 40
        F_true = randn(rng, T_obs, 3)
        L_true = randn(rng, N, 3)
        X = F_true * L_true' .+ 0.5 .* rand(rng, TDist(3), T_obs, N)

        for tau in (0.1, 0.5, 0.9), r in (1, 2, 3), init in (:pca, :quantile_svd, :random)
            m, trace = M._qfm_iqr_trace(X, r, tau; init=init, n_starts=1, seed=42)
            @test m.converged
            @test length(trace) == m.iterations
            @test m.iterations >= 2
            @test trace[end] ≈ m.objective atol=1e-13
            @test maximum(diff(trace)) <= 1e-12
            _qfm_check_norm_invariants(m)
        end

        X_scaled = X .* collect(1.0:N)' .+ collect(-19.5:1.0:20.0)'
        for rob in (true, false)
            m_s, trace_s = M._qfm_iqr_trace(X_scaled, 2, 0.25;
                                            standardize=true, robust_scale=rob,
                                            n_starts=1, seed=99)
            @test m_s.converged && length(trace_s) == m_s.iterations
            @test maximum(diff(trace_s)) <= 1e-12
            _qfm_check_norm_invariants(m_s)
        end
    end

    @testset "CDG normalization helper invariants and exact product preservation" begin
        rng = Random.Xoshiro(88402)
        T_obs, N, r = 80, 30, 3
        F_raw = randn(rng, T_obs, r) * [1.2 -0.5 0.3; 0.0 2.0 0.7; 0.4 -0.3 0.8]
        L_raw = randn(rng, N, r) * [0.8 0.2 -0.4; -0.1 1.5 0.2; 0.3 0.1 0.9]
        L_raw[1, :] .= [-2.5, 0.0, 1.0]
        L_raw[1, 2] = 1e-12

        F_norm, L_norm, sigma_sq = M._qfm_normalize(F_raw, L_raw)
        @test norm(F_norm * L_norm' - F_raw * L_raw') < 1e-13
        @test norm(F_norm' * F_norm / T_obs - I(r)) < 1e-12
        @test norm(L_norm' * L_norm / N - Diagonal(sigma_sq)) < 1e-12
        @test issorted(sigma_sq; rev=true) && all(>(0), sigma_sq)
        for j in 1:r
            idx = findfirst(x -> abs(x) > 1e-8, @view(L_norm[:, j]))
            i = idx === nothing ? argmax(abs.(@view(L_norm[:, j]))) : idx
            @test L_norm[i, j] > 0.0
        end

        F_zero = randn(rng, 40, 2)
        L_zero = hcat(randn(rng, 15), fill(1e-12, 15))
        L_zero[7, 2] = -5e-10
        F_zn, L_zn, _ = M._qfm_normalize(F_zero, L_zero)
        @test norm(F_zn * L_zn' - F_zero * L_zero') < 1e-13
        @test norm(F_zn' * F_zn / 40 - I(2)) < 1e-12
        idx2 = findfirst(x -> abs(x) > 1e-8, @view(L_zn[:, 2]))
        i2 = idx2 === nothing ? argmax(abs.(@view(L_zn[:, 2]))) : idx2
        @test L_zn[i2, 2] >= 0.0
    end

    @testset "CDG (2021) location-scale DGP with t(2) and Cauchy errors" begin
        T_obs, N = 200, 80

        rng = Random.Xoshiro(88403)
        f1_t = randn(rng, T_obs)
        g_t = exp.(0.8 .* randn(rng, T_obs)) .+ 0.2
        lam1_t = randn(rng, N) .* 2.0
        lam2_t = rand(rng, Uniform(0.8, 1.5), N)
        X_t2 = f1_t * lam1_t' .+ (g_t * lam2_t') .* (0.3 .* rand(rng, TDist(2), T_obs, N))

        qfm_t_05 = estimate_qfm(X_t2, 1, 0.5; init=:quantile_svd, n_starts=2, seed=1)
        qfm_t_01 = estimate_qfm(X_t2, 2, 0.1; init=:quantile_svd, n_starts=2, seed=2)
        qfm_t_09 = estimate_qfm(X_t2, 2, 0.9; init=:quantile_svd, n_starts=2, seed=3)
        @test _qfm_vec_r2(vec(qfm_t_05.factors), f1_t) > 0.90
        @test _qfm_trace_r2(qfm_t_01.factors, hcat(f1_t, g_t)) > 0.90
        @test _qfm_trace_r2(qfm_t_09.factors, hcat(f1_t, g_t)) > 0.90
        _qfm_check_norm_invariants(qfm_t_05)
        _qfm_check_norm_invariants(qfm_t_01)
        _qfm_check_norm_invariants(qfm_t_09)

        rng = Random.Xoshiro(2021)
        f1_c = randn(rng, T_obs)
        g_c = exp.(0.8 .* randn(rng, T_obs))
        lam1_c = randn(rng, N) .* 2.0
        lam2_c = rand(rng, Uniform(0.5, 1.5), N)
        X_c = f1_c * lam1_c' .+ (g_c * lam2_c') .* (0.15 .* rand(rng, Cauchy(0, 1), T_obs, N))

        qfm_c_05 = estimate_qfm(X_c, 1, 0.5; init=:quantile_svd, n_starts=2, seed=1)
        qfm_c_01 = estimate_qfm(X_c, 2, 0.1; init=:quantile_svd, n_starts=2, seed=1)
        qfm_c_09 = estimate_qfm(X_c, 2, 0.9; init=:quantile_svd, n_starts=2, seed=1)
        pca_c_raw = estimate_factors(X_c, 2; standardize=false)

        @test _qfm_vec_r2(vec(qfm_c_05.factors), f1_c) > 0.90
        @test _qfm_trace_r2(qfm_c_01.factors, hcat(f1_c, g_c)) > 0.90
        @test _qfm_trace_r2(qfm_c_09.factors, hcat(f1_c, g_c)) > 0.90
        @test _qfm_trace_r2(pca_c_raw.factors, hcat(f1_c, g_c)) < 0.40

        rng = Random.Xoshiro(8841)
        f1_ch = randn(rng, T_obs)
        g_ch = rand(rng, Uniform(0.5, 4.5), T_obs)
        lam1_ch = randn(rng, N) .* 4.0
        lam2_ch = rand(rng, Uniform(0.4, 0.8), N)
        X_ch = f1_ch * lam1_ch' .+ (g_ch * lam2_ch') .* rand(rng, Cauchy(0, 1), T_obs, N)
        pca_ch_def = estimate_factors(X_ch, 2)
        qfm_ch_05 = estimate_qfm(X_ch, 1, 0.5; init=:quantile_svd, n_starts=2, seed=1)
        @test _qfm_trace_r2(pca_ch_def.factors, hcat(f1_ch, g_ch)) < 0.40
        @test _qfm_vec_r2(vec(qfm_ch_05.factors), f1_ch) > 0.90
    end

    @testset "Standardization (robust_scale=true vs false) & scale fallbacks" begin
        rng = Random.Xoshiro(88404)
        T_obs, N, r = 150, 30, 2
        F_true = randn(rng, T_obs, r)
        L_true = randn(rng, N, r)
        scales = exp.(range(-2.0, 3.0; length=N))
        shifts = collect(range(-50.0, 50.0; length=N))
        X = (F_true * L_true' .+ 0.25 .* randn(rng, T_obs, N)) .* scales' .+ shifts'

        m_rob = estimate_qfm(X, r, 0.5; standardize=true, robust_scale=true, seed=11)
        m_sd = estimate_qfm(X, r, 0.5; standardize=true, robust_scale=false, seed=11)
        @test m_rob.standardized == true && m_sd.standardized == true
        @test _qfm_trace_r2(m_rob.factors, F_true) > 0.95
        @test _qfm_trace_r2(m_sd.factors, F_true) > 0.95
        @test isapprox(m_rob.common_component + m_rob.residuals, X; atol=1e-11)
        @test isapprox(m_sd.common_component + m_sd.residuals, X; atol=1e-11)
        @test mean(m_rob.pseudo_r2) > 0.70 && mean(m_sd.pseudo_r2) > 0.70

        X_fb = copy(X)
        n_tail = Int(0.2 * T_obs)
        X_fb[1:n_tail, 3] .= -10.0
        X_fb[(n_tail + 1):(T_obs - n_tail), 3] .= 0.0
        X_fb[(T_obs - n_tail + 1):T_obs, 3] .= 10.0
        X_fb[:, 4] .= 7.5
        X_proc, c_fb, s_fb = M._qfm_standardize(X_fb, true)
        @test all(isfinite, X_proc) && all(isfinite, c_fb) && all(>=(1e-8), s_fb)
        @test s_fb[3] ≈ std(@view(X_fb[:, 3])) atol=1e-12
        @test s_fb[4] == 1e-8 && all(iszero, X_proc[:, 4])

        m_fb = estimate_qfm(X_fb, 2, 0.5; standardize=true, robust_scale=true, seed=5)
        @test all(isfinite, m_fb.factors) && all(isfinite, m_fb.loadings)
        @test all(isfinite, m_fb.common_component) && all(isfinite, m_fb.pseudo_r2)
    end

    @testset "Initializations, Float32/Int Support, Reproducibility & Threading" begin
        rng = Random.Xoshiro(88405)
        T_obs, N, r = 120, 35, 2
        F_true = randn(rng, T_obs, r)
        L_true = randn(rng, N, r)
        X = F_true * L_true' .+ 0.2 .* randn(rng, T_obs, N)

        for init_opt in (:pca, :quantile_svd, :random)
            m = estimate_qfm(X, r, 0.5; init=init_opt, n_starts=2, seed=2025)
            @test m.converged && _qfm_trace_r2(m.factors, F_true) > 0.95
            _qfm_check_norm_invariants(m)
        end

        m1 = estimate_qfm(X, r, 0.25; init=:random, n_starts=1, seed=77)
        m3 = estimate_qfm(X, r, 0.25; init=:random, n_starts=3, seed=77)
        @test m3.objective <= m1.objective + 1e-14

        # Float32, Integer fallback & SubArray view
        rng = Random.Xoshiro(88406)
        F32 = Float32.(randn(rng, 100, 2))
        L32 = Float32.(randn(rng, 25, 2))
        X32 = F32 * L32' .+ 0.2f0 .* Float32.(randn(rng, 100, 25))
        m32, trace32 = M._qfm_iqr_trace(X32, 2, 0.5f0; standardize=true, seed=32)
        @test m32 isa QuantileFactorModel{Float32}
        @test eltype(m32.X) === Float32 && typeof(m32.tau) === Float32
        @test eltype(m32.factors) === Float32 && eltype(m32.loadings) === Float32
        @test eltype(m32.sigma_sq) === Float32 && eltype(m32.common_component) === Float32
        @test eltype(m32.residuals) === Float32 && typeof(m32.objective) === Float32
        @test eltype(m32.pseudo_r2) === Float32 && m32.converged
        @test maximum(diff(trace32)) <= 1f-5
        _qfm_check_norm_invariants(m32; tol=1f-4)
        @test _qfm_trace_r2(m32.factors, F32) > 0.95

        m_int = estimate_qfm(rand(rng, -5:5, 60, 15), 2, 0.5; seed=10)
        @test m_int isa QuantileFactorModel{Float64} && all(isfinite, m_int.factors)
        @test estimate_qfm(@view(X32[1:80, 1:20]), 2, 0.5f0; seed=12) isa QuantileFactorModel{Float32}

        # Seed reproducibility, manifest & threading parity
        rng = Random.Xoshiro(88407)
        X_rep = randn(rng, 80, 20)
        m_a = estimate_qfm(X_rep, 2, 0.75; init=:random, n_starts=3, seed=1234, threaded=true)
        m_b = estimate_qfm(X_rep, 2, 0.75; init=:random, n_starts=3, seed=1234, threaded=true)
        m_c = estimate_qfm(X_rep, 2, 0.75; init=:random, n_starts=3, seed=1234, threaded=false)

        @test m_a.factors == m_b.factors && m_a.loadings == m_b.loadings && m_a.sigma_sq == m_b.sigma_sq
        @test m_a.common_component == m_b.common_component && m_a.objective == m_b.objective
        @test m_a.pseudo_r2 == m_b.pseudo_r2 && m_a.iterations == m_b.iterations
        @test m_a.factors == m_c.factors && m_a.loadings == m_c.loadings && m_a.objective == m_c.objective

        @test m_a.manifest isa ReproManifest && m_a.manifest.seed == 1234
        @test m_a.manifest.settings["r"] == 2 && m_a.manifest.settings["tau"] == 0.75
        @test m_a.manifest.settings["init"] == "random" && m_a.manifest.settings["n_starts"] == 3

        m_noseed = estimate_qfm(X_rep, 2, 0.5; rng=Random.Xoshiro(1))
        @test m_noseed.manifest isa ReproManifest && m_noseed.manifest.seed === nothing
    end

    @testset "StatsAPI, Accessors, Pseudo-R², Display, Constructors & Validation" begin
        rng = Random.Xoshiro(88408)
        T_obs, N, r = 90, 24, 2
        X = randn(rng, T_obs, r) * randn(rng, N, r)' .+ 0.3 .* randn(rng, T_obs, N)
        vnames = ["Series_$i" for i in 1:N]

        m = estimate_qfm(X, r, 0.3; varnames=vnames, seed=9)
        @test m isa AbstractFactorModel
        @test qfm_nobs(m) == T_obs && qfm_dof(m) == N * r + T_obs * r - r^2
        @test qfm_predict(m) === m.common_component && qfm_fitted(m) === m.common_component
        @test qfm_residuals(m) === m.residuals && qfm_r2(m) === m.pseudo_r2
        @test M.factors(m) === m.factors && M.loadings(m) === m.loadings
        @test isapprox(qfm_fitted(m) + qfm_residuals(m), m.X; atol=1e-13)
        @test m.varnames == vnames && m.method === :iqr
        @test m.se_loadings === nothing && m.se_factors === nothing

        for i in 1:N
            v_hat = M._check_loss(X[:, i] .- m.common_component[:, i], 0.3)
            v_tilde = M._check_loss(X[:, i] .- quantile(X[:, i], 0.3), 0.3)
            @test m.pseudo_r2[i] ≈ 1.0 - v_hat / v_tilde atol=1e-12
        end

        s_show = sprint(show, m)
        @test occursin("Quantile Factor Model", s_show) && occursin("Factor Strength", s_show)
        @test occursin("Pseudo-R", s_show) && occursin("Series_", s_show)
        @test !occursin("Reproducibility:", s_show)
        @test sprint(io -> report(io, m)) == s_show
        @test occursin("Reproducibility: seed=9", sprint(io -> report(io, m; repro=true)))
        for be in (:latex, :html)
            @test !isempty(with_display_backend(be) do; sprint(show, m); end)
        end

        m17 = QuantileFactorModel{Float64}(
            m.X, m.tau, m.factors, m.loadings, m.sigma_sq, m.common_component,
            m.residuals, m.objective, m.pseudo_r2, m.r, m.method, m.standardized,
            m.converged, m.iterations, nothing, nothing, m.varnames,
        )
        @test m17.manifest === nothing
        @test_throws MethodError QuantileFactorModel{Float64}(
            m.X, m.tau, m.factors, m.loadings, m.sigma_sq, m.common_component,
            m.residuals, m.objective, m.pseudo_r2, m.r, m.method, m.standardized,
            m.converged, m.iterations, m.varnames,
        )
        m_kw = QuantileFactorModel(
            X=m.X, tau=m.tau, factors=m.factors, loadings=m.loadings,
            sigma_sq=m.sigma_sq, common_component=m.common_component,
            residuals=m.residuals, objective=m.objective, pseudo_r2=m.pseudo_r2, r=m.r,
        )
        @test m_kw.method === :iqr && m_kw.manifest === nothing

        # Validation & edge cases
        rng = Random.Xoshiro(88409)
        Xv = randn(rng, 40, 12)
        X_nan = copy(Xv); X_nan[1, 1] = NaN
        X_inf = copy(Xv); X_inf[2, 2] = Inf
        @test_throws DataValidationError estimate_qfm(X_nan, 2)
        @test_throws DataValidationError estimate_qfm(X_inf, 2)
        for bad_r in (0, -1, 13)
            @test_throws ArgumentError estimate_qfm(Xv, bad_r)
        end
        for bad_tau in (0.0, 1.0, -0.1, 1.1, NaN)
            @test_throws ArgumentError estimate_qfm(Xv, 2, bad_tau)
        end
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; init=:bogus)
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; n_starts=0)
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; max_iter=0)
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; tol=0.0)
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; tol=-1e-5)
        @test_throws ArgumentError estimate_qfm(Xv, 2, 0.5; varnames=["too_few"])

        m1 = estimate_qfm(Xv, 1, 0.5; seed=1)
        @test size(m1.factors) == (40, 1) && size(m1.loadings) == (12, 1)
        _qfm_check_norm_invariants(m1)

        m_max = estimate_qfm(randn(rng, 25, 6), 6, 0.5; seed=1)
        @test size(m_max.factors) == (25, 6)
        _qfm_check_norm_invariants(m_max)

        F_ex = randn(rng, 50, 2); L_ex = randn(rng, 20, 2)
        m_ex = estimate_qfm(F_ex * L_ex', 2, 0.5; seed=3)
        @test m_ex.converged && m_ex.objective < 1e-12 && _qfm_trace_r2(m_ex.factors, F_ex) > 0.9999

        m_zero = estimate_qfm(zeros(30, 10), 2, 0.5; seed=4)
        @test m_zero.objective == 0.0 && all(iszero, m_zero.loadings) && all(iszero, m_zero.pseudo_r2)
        @test norm(m_zero.factors' * m_zero.factors / 30 - I(2)) < 1e-12
    end

    @testset "Convolution-Smoothed QFA & Standard Errors (QFM-03)" begin

        @testset "Analytical gradient vs ForwardDiff.gradient (< 1e-10) for all kernels" begin
            rng = Random.Xoshiro(88501)
            T_obs, N, r = 35, 14, 2
            X = randn(rng, T_obs, N)
            X[1, 1] = 250.0; X[2, 2] = -250.0; X[3, 3] = 0.0
            F0 = randn(rng, T_obs, r)
            L0 = randn(rng, N, r)
            nF = T_obs * r

            for kern in (:gaussian, :logistic, :epanechnikov), tau in (0.1, 0.5, 0.9), h in (0.1, 0.4)
                gf, gl = M._qfm_smooth_grad(X, F0, L0, tau, h, kern)
                g_anal = vcat(vec(gf), vec(gl))
                theta0 = vcat(vec(F0), vec(L0))
                g_fd = ForwardDiff.gradient(theta -> begin
                    Fm = reshape(@view(theta[1:nF]), T_obs, r)
                    Lm = reshape(@view(theta[(nF + 1):end]), N, r)
                    M._qfm_smooth_objective(X, Fm, Lm, tau, h, kern)
                end, theta0)
                @test all(isfinite, g_anal)
                @test maximum(abs.(g_anal .- g_fd)) < 1e-10
            end
        end

        @testset "Smoothed QFA vs IQR subspace agreement & h -> 0+ convergence" begin
            rng = Random.Xoshiro(88502)
            T_obs, N, r = 200, 80, 2
            F_true = sqrt(T_obs) .* Matrix(qr(randn(rng, T_obs, r)).Q)
            L_true = randn(rng, N, r)
            e_base = randn(rng, T_obs, N)

            for tau in (0.2, 0.5, 0.8)
                X = F_true * L_true' .+ 0.5 .* (e_base .- quantile(Normal(), tau))
                m_iqr = estimate_qfm(X, r, tau; method=:iqr, n_starts=2, seed=11)

                for kern in (:gaussian, :logistic, :epanechnikov)
                    bw = tau == 0.5 ? :auto : 0.05
                    m_sm = estimate_qfm(X, r, tau; method=:smoothed_iqr, kernel=kern,
                                        bandwidth=bw, n_starts=2, seed=11)
                    @test m_sm.method === :smoothed_iqr && m_sm.converged
                    _qfm_check_norm_invariants(m_sm; tol=1e-9)
                    @test m_sm.objective ≈ M._qfm_objective(X, m_sm.factors, m_sm.loadings, tau) atol=1e-12
                    d_chord, min_sval = _qfm_chordal_dist(m_iqr.factors, m_sm.factors)
                    @test d_chord < 0.05 && min_sval > 0.995
                    @test _qfm_trace_r2(m_sm.factors, F_true) > 0.95
                end
            end

            X_h = F_true * L_true' .+ 0.5 .* (e_base .- quantile(Normal(), 0.25))
            m_iqr_h = estimate_qfm(X_h, r, 0.25; method=:iqr, n_starts=2, seed=12)
            m_coarse = estimate_qfm(X_h, r, 0.25; method=:smoothed_iqr, bandwidth=0.5, n_starts=2, seed=12)
            m_fine = estimate_qfm(X_h, r, 0.25; method=:smoothed_iqr, bandwidth=0.05, n_starts=2, seed=12)
            d_coarse, _ = _qfm_chordal_dist(m_iqr_h.factors, m_coarse.factors)
            d_fine, _ = _qfm_chordal_dist(m_iqr_h.factors, m_fine.factors)
            @test d_fine < d_coarse && d_fine < 0.05
        end

        @testset "Monte Carlo 95% coverage of CDG asymptotic SEs (N=80, T=200)" begin
            T_mc, N_mc, r_mc, tau = 200, 80, 2, 0.25
            q_shift = quantile(Normal(), tau)
            cov_iqr_L, cov_iqr_F, cov_sm_L = Float64[], Float64[], Float64[]

            for rep in 1:20
                rng = Random.Xoshiro(88510 + rep)
                F0 = sqrt(T_mc) .* Matrix(qr(randn(rng, T_mc, r_mc)).Q)
                L0 = randn(rng, N_mc, r_mc)
                X = F0 * L0' .+ 0.5 .* (randn(rng, T_mc, N_mc) .- q_shift)

                m_iqr = estimate_qfm(X, r_mc, tau; method=:iqr, cov_type=:asymptotic,
                                     hac_bandwidth=:auto, n_starts=1, seed=rep)
                m_sm = estimate_qfm(X, r_mc, tau; method=:smoothed_iqr, cov_type=:asymptotic,
                                    hac_bandwidth=0, n_starts=1, seed=rep)

                @test size(m_iqr.se_loadings) == (N_mc, r_mc) && size(m_iqr.se_factors) == (T_mc, r_mc)
                @test all(x -> isfinite(x) && x > 0, m_iqr.se_loadings)
                @test all(x -> isfinite(x) && x > 0, m_iqr.se_factors)

                H_i = (F0' * m_iqr.factors) / T_mc
                push!(cov_iqr_L, mean(abs.(m_iqr.loadings .- L0 * inv(H_i)') .<= 1.96 .* m_iqr.se_loadings))
                push!(cov_iqr_F, mean(abs.(m_iqr.factors .- F0 * H_i) .<= 1.96 .* m_iqr.se_factors))

                H_s = (F0' * m_sm.factors) / T_mc
                push!(cov_sm_L, mean(abs.(m_sm.loadings .- L0 * inv(H_s)') .<= 1.96 .* m_sm.se_loadings))
            end

            @test 0.88 <= mean(cov_iqr_L) <= 0.99
            @test 0.88 <= mean(cov_iqr_F) <= 0.99
            @test 0.88 <= mean(cov_sm_L) <= 0.99
        end

        @testset "HAC adjustment for serially correlated idiosyncratic errors" begin
            rng = Random.Xoshiro(88530)
            T_obs, N, r = 240, 50, 2
            F_raw = zeros(T_obs, r)
            f_sd = sqrt(1 - 0.75^2)
            F_raw[1, :] = randn(rng, r)
            for t in 2:T_obs
                F_raw[t, :] = 0.75 .* F_raw[t - 1, :] .+ f_sd .* randn(rng, r)
            end
            F0 = sqrt(T_obs) .* Matrix(qr(F_raw).Q)
            L0 = randn(rng, N, r)
            e = zeros(T_obs, N)
            e[1, :] = randn(rng, N)
            for t in 2:T_obs
                e[t, :] = 0.75 .* e[t - 1, :] .+ f_sd .* randn(rng, N)
            end
            X = F0 * L0' .+ 0.5 .* e

            m_white = estimate_qfm(X, r, 0.5; cov_type=:asymptotic, hac_bandwidth=0, n_starts=2, seed=1)
            m_hac_auto = estimate_qfm(X, r, 0.5; cov_type=:asymptotic, hac_bandwidth=:auto, n_starts=2, seed=1)
            m_hac_fixed = estimate_qfm(X, r, 0.5; cov_type=:asymptotic, hac_bandwidth=6, n_starts=2, seed=1)

            @test m_white.se_factors == m_hac_auto.se_factors
            @test median(m_hac_fixed.se_loadings) > median(m_white.se_loadings)
            @test median(m_hac_auto.se_loadings) > median(m_white.se_loadings)
        end

        @testset "Bootstrap SEs, Procrustes alignment, Core.Box & threading parity" begin
            rng = Random.Xoshiro(88540)
            T_obs, N, r = 140, 45, 2
            F0 = sqrt(T_obs) .* Matrix(qr(randn(rng, T_obs, r)).Q)
            L0 = randn(rng, N, r)
            X = F0 * L0' .+ 0.4 .* (randn(rng, T_obs, N) .- quantile(Normal(), 0.3))

            m_asy = estimate_qfm(X, r, 0.3; method=:iqr, cov_type=:asymptotic, hac_bandwidth=0, n_starts=2, seed=42)
            m_boot1 = estimate_qfm(X, r, 0.3; method=:iqr, cov_type=:bootstrap, n_boot=40,
                                   n_starts=2, threaded=true, seed=42)
            m_boot2 = estimate_qfm(X, r, 0.3; method=:iqr, cov_type=:bootstrap, n_boot=40,
                                   n_starts=2, threaded=false, seed=42)
            m_boot2_rep = estimate_qfm(X, r, 0.3; method=:iqr, cov_type=:bootstrap, n_boot=40,
                                       n_starts=2, threaded=false, seed=42)
            m_boot_sm = estimate_qfm(X, r, 0.3; method=:smoothed_iqr, cov_type=:bootstrap, n_boot=30,
                                     n_starts=2, seed=42)

            @test m_boot1.factors == m_asy.factors && m_boot1.loadings == m_asy.loadings
            @test m_boot2.se_loadings == m_boot2_rep.se_loadings
            @test m_boot2.se_factors == m_boot2_rep.se_factors
            @test isapprox(m_boot1.se_loadings, m_boot2.se_loadings; rtol=1e-12)
            @test isapprox(m_boot1.se_factors, m_boot2.se_factors; rtol=1e-12)
            for fn in (:_qfm_se_bootstrap, :_qfm_grid_constancy_core)
                ci = Base.uncompressed_ir(only(methods(getfield(MacroEconometricModels, fn))))
                @test !any(stmt -> occursin("Core.Box", string(stmt)), ci.code)
            end
            @test size(m_boot1.se_loadings) == (N, r) && size(m_boot1.se_factors) == (T_obs, r)
            @test all(x -> isfinite(x) && x > 0, m_boot1.se_loadings)
            @test all(x -> isfinite(x) && x > 0, m_boot1.se_factors)
            @test 0.6 <= median(m_boot1.se_loadings ./ m_asy.se_loadings) <= 1.6
            @test 0.6 <= median(m_boot1.se_factors ./ m_asy.se_factors) <= 1.6
            @test size(m_boot_sm.se_loadings) == (N, r) && all(x -> isfinite(x) && x > 0, m_boot_sm.se_loadings)

            # Epanechnikov bootstrap & logistic asymptotic options on dgp_quantile_factors
            sim_qf = dgp_quantile_factors(Xoshiro(1101); T=70, N=10,
                                          location_factors=1, scale_factors=1, asym_factors=1)
            qfm_ep = estimate_qfm(sim_qf.X, 2, 0.25; method=:smoothed_iqr, kernel=:epanechnikov,
                                  cov_type=:bootstrap, n_boot=6, max_iter=15, seed=11)
            qfm_lg = estimate_qfm(sim_qf.X, 2, 0.75; method=:smoothed_iqr, kernel=:logistic,
                                  cov_type=:asymptotic, max_iter=15, seed=11)
            @test size(qfm_ep.se_loadings) == (10, 2) && size(qfm_lg.se_factors) == (70, 2)
        end

        @testset "Standardization SE invariance, Float32 support, display & validation" begin
            rng = Random.Xoshiro(88550)
            T_obs, N, r = 120, 35, 2
            F0 = sqrt(T_obs) .* Matrix(qr(randn(rng, T_obs, r)).Q)
            L0 = randn(rng, N, r)
            X_base = F0 * L0' .+ 0.3 .* randn(rng, T_obs, N)
            scales = exp.(range(-2.0, 4.0; length=N))
            shifts = collect(range(-100.0, 100.0; length=N))
            X_scaled = X_base .* scales' .+ shifts'

            m_std_1 = estimate_qfm(X_base, r, 0.5; standardize=true, cov_type=:asymptotic, hac_bandwidth=0, n_starts=2, seed=5)
            m_std_2 = estimate_qfm(X_scaled, r, 0.5; standardize=true, cov_type=:asymptotic, hac_bandwidth=0, n_starts=2, seed=5)
            @test isapprox(m_std_1.se_loadings, m_std_2.se_loadings; rtol=1e-10)
            @test isapprox(m_std_1.se_factors, m_std_2.se_factors; rtol=1e-10)
            m_std_a1 = estimate_qfm(X_base, r, 0.5; standardize=true, cov_type=:asymptotic, n_starts=2, seed=5)
            m_std_a2 = estimate_qfm(X_scaled, r, 0.5; standardize=true, cov_type=:asymptotic, n_starts=2, seed=5)
            @test isapprox(m_std_a1.se_loadings, m_std_a2.se_loadings; rtol=0.05)

            s_se = sprint(show, m_std_1)
            @test occursin("Standard Errors Summary", s_se) && occursin("Std.Err.", s_se)
            for be in (:latex, :html)
                @test !isempty(with_display_backend(be) do; sprint(show, m_std_1); end)
            end

            X32 = Float32.(X_base)
            for kern in (:gaussian, :logistic, :epanechnikov)
                m32_sm = estimate_qfm(X32, r, 0.5f0; method=:smoothed_iqr, kernel=kern,
                                      cov_type=:asymptotic, n_starts=2, seed=8)
                @test m32_sm isa QuantileFactorModel{Float32}
                @test eltype(m32_sm.se_loadings) === Float32 && eltype(m32_sm.se_factors) === Float32
                @test all(isfinite, m32_sm.se_loadings) && all(isfinite, m32_sm.se_factors)
                _qfm_check_norm_invariants(m32_sm; tol=1f-4)
            end
            m32_boot = estimate_qfm(X32, r, 0.5f0; method=:smoothed_iqr, cov_type=:bootstrap,
                                    n_boot=20, n_starts=2, seed=8)
            @test m32_boot isa QuantileFactorModel{Float32}
            @test eltype(m32_boot.se_loadings) === Float32 && eltype(m32_boot.se_factors) === Float32

            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; method=:bogus)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; kernel=:bogus)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; cov_type=:bogus)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; bandwidth=:bogus)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; bandwidth=0.0)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; bandwidth=-0.5)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; bandwidth=true)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; hac_bandwidth=:bogus)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; hac_bandwidth=-1)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; n_boot=0)
            @test_throws ArgumentError estimate_qfm(X_base, r, 0.5; cov_type=:bootstrap, n_boot=1)
        end

        @testset "#1169 QFM bootstrap Stine sqrt(T/(T-r)) residual scaling" begin
            rng = Xoshiro(116904)
            T_q, N_q, r_q = 24, 18, 4
            F_q = sqrt(T_q) .* Matrix(qr(randn(rng, T_q, r_q)).Q)
            L_q = randn(rng, N_q, r_q)
            R_q = 0.4 .* randn(rng, T_q, N_q)
            fit_q = F_q * L_q'
            X_full = fit_q .+ R_q
            inv_dof = sqrt((T_q - r_q) / T_q)
            X_pre_shrunk = fit_q .+ inv_dof .* R_q

            # Scaling residuals inside X_proc by sqrt((T-r)/T) cancels the internal Stine factor sqrt(T/(T-r))
            # relative to an identical-seed draw without Stine scaling.
            seL_stine, seF_stine = MacroEconometricModels._qfm_se_bootstrap(
                X_full, F_q, L_q, 0.5, 40, :iqr, 0.0, :gaussian, 80, 1e-6, false, Xoshiro(4242))
            seL_shrunk, seF_shrunk = MacroEconometricModels._qfm_se_bootstrap(
                X_pre_shrunk, F_q, L_q, 0.5, 40, :iqr, 0.0, :gaussian, 80, 1e-6, false, Xoshiro(4242))

            expected_ratio = sqrt(T_q / (T_q - r_q))
            @test isapprox(median(seL_stine ./ seL_shrunk), expected_ratio; rtol=0.05)
            @test isapprox(median(seF_stine ./ seF_shrunk), expected_ratio; rtol=0.05)
            @test median(seL_stine) > median(seL_shrunk)
            @test median(seF_stine) > median(seF_shrunk)
        end
    end
end
