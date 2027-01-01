# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# VECM Johansen & Engle-Granger estimation, rank selection, to_var conversion,
# StatsAPI interface, edge cases, accessors, and DIAG-04 collinearity guards.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics

const _VECM_A1 = [-0.3, 0.1, 0.0]
const _VECM_B1 = [1.0, -1.0, 0.0]

_vecm_dgp(rng::AbstractRNG, T::Int=400; kwargs...) = dgp_vecm(rng; T=T, kwargs...).Y
_vecm_biv(rng::AbstractRNG, T::Int=200) =
    dgp_vecm(rng; alpha=[-0.3, 0.1], beta=[1.0, -1.0],
             Gamma=Matrix(0.2 * I, 2, 2), T=T).Y

const _VECM_A2 = [-0.4 0.0; 0.0 -0.4; 0.2 0.0; 0.0 0.2]
const _VECM_B2 = [1.0 0.0; 0.0 1.0; -1.0 0.0; 0.0 -1.0]
_vecm_dgp2(rng::AbstractRNG, T::Int=400) =
    dgp_vecm(rng; alpha=_VECM_A2, beta=_VECM_B2,
             Gamma=Matrix(0.2 * I, 4, 4), T=T).Y

_vecm_rw(rng::AbstractRNG, T::Int=400) =
    dgp_vecm(rng; alpha=zeros(3, 0), beta=zeros(3, 0),
             Gamma=zeros(3, 3), T=T).Y

_vecm_drift(rng::AbstractRNG, T::Int=400) =
    dgp_vecm(rng; mu=[0.05, 0.05, 0.05], T=T).Y

@testset "VECM Johansen Estimation" begin

    @testset "Basic estimation" begin
        Y = _vecm_dgp(Xoshiro(42), 200)
        m = estimate_vecm(Y, 2)

        @test m isa VECMModel{Float64}
        @test nvars(m) == 3
        @test nlags(m) == 2
        @test m.p == 2
        @test m.method == :johansen
        @test m.deterministic == :constant
        @test effective_nobs(m) > 0
        @test effective_nobs(m) == size(m.U, 1)
        @test size(m.U, 2) == 3
        @test size(m.Sigma) == (3, 3)
        @test issymmetric(round.(m.Sigma, digits=10))

        nn, pp = nvars(m), m.p
        Teff = size(Y, 1) - pp
        kk = (2 * nn * m.rank - m.rank^2) + nn^2 * (pp - 1) + m.rank
        ld = logdet(m.Sigma)
        @test isfinite(m.loglik) && m.loglik < 0
        @test m.loglik ≈ -(Teff * nn / 2) * log(2pi) - (Teff / 2) * ld - Teff * nn / 2 atol = 1e-8
        @test m.aic ≈ ld + 2 * kk / Teff atol = 1e-10
        @test m.bic ≈ ld + kk * log(Teff) / Teff atol = 1e-10
        @test m.hqic ≈ ld + 2 * kk * log(log(Teff)) / Teff atol = 1e-10
    end

    @testset "Rank detection" begin
        Y1 = _vecm_dgp(Xoshiro(11), 400)
        @test select_vecm_rank(Y1, 2; criterion=:trace) == 1
        @test select_vecm_rank(Y1, 2; criterion=:max_eigen) == 1
        Y0 = _vecm_rw(Xoshiro(12), 400)
        @test select_vecm_rank(Y0, 2; criterion=:trace) == 0
        @test select_vecm_rank(Y0, 2; criterion=:max_eigen) == 0
        Y2 = _vecm_dgp2(Xoshiro(14), 400)
        @test select_vecm_rank(Y2, 2; criterion=:trace) == 2
        @test select_vecm_rank(Y2, 2; criterion=:max_eigen) == 2

        m = estimate_vecm(Y1, 2)
        @test m.rank == 1
        @test size(m.alpha) == (3, m.rank)
        @test size(m.beta) == (3, m.rank)
        @test size(m.Pi) == (3, 3)

        m2 = estimate_vecm(Y1, 2; rank=1)
        @test m2.rank == 1
        @test size(m2.alpha) == (3, 1)
        @test size(m2.beta) == (3, 1)
    end

    @testset "(α, β, Γ) recovery on the rank-1 truth" begin
        d = dgp_vecm(Xoshiro(11); T=400)
        m = estimate_vecm(d.Y, 2; rank=1)
        @test maximum(abs, vec(m.beta) - _VECM_B1) < 0.05
        @test maximum(abs, vec(m.alpha) - _VECM_A1) < 0.1
        @test maximum(abs, m.Gamma[1] - 0.2 * I) < 0.15
    end

    @testset "Rank 2 system & (α, β) recovery" begin
        Y = _vecm_dgp2(Xoshiro(14), 400)
        m = estimate_vecm(Y, 2; rank=2)
        @test m.rank == 2
        @test size(m.alpha) == (4, 2)
        @test size(m.beta) == (4, 2)
        @test size(m.Pi) == (4, 4)

        m2 = estimate_vecm(_vecm_dgp2(Xoshiro(13), 400), 2; rank=2)
        @test maximum(abs, m2.beta[3:4, :] - _VECM_B2[3:4, :]) < 0.15
        @test maximum(abs, m2.alpha - _VECM_A2) < 0.15
    end

    @testset "Deterministic specifications" begin
        Y = _vecm_dgp(Xoshiro(42), 200)

        for det in (:none, :constant, :trend)
            joh = test_johansen(Y, 2; trend=det)
            m = estimate_vecm(Y, 2; rank=1, deterministic=det)
            @test m.deterministic == det
            @test m isa VECMModel{Float64}
            @test m.eigenvalues ≈ joh.eigenvalues atol = 1e-12
            @test length(m.eigenvalues) == nvars(m)
            @test all(isfinite, m.eigenvalues)
            @test size(m.beta, 1) == nvars(m)
            @test length(m.mu) == nvars(m)
            @test m.rank == m.johansen_result.rank
        end

        for det in (:unrestricted_constant, :unrestricted_trend)
            joh = test_johansen(Y, 2; trend=det)
            m = estimate_vecm(Y, 2; rank=1, deterministic=det)
            @test m.deterministic == det
            @test m isa VECMModel{Float64}
            @test m.eigenvalues ≈ joh.eigenvalues atol = 1e-12
            @test length(m.eigenvalues) == nvars(m)
            @test all(isfinite, m.eigenvalues)
            @test size(m.beta, 1) == nvars(m)
            @test length(m.mu) == nvars(m)
            @test m.rank == m.johansen_result.rank
            extra_det = det === :unrestricted_trend ? 2 : 1
            nn_d = nvars(m)
            @test dof(m) == (2 * nn_d * m.rank - m.rank^2) + nn_d^2 * (m.p - 1) + extra_det * nn_d
            m0 = estimate_vecm(Y, 2; rank=0, deterministic=det)
            @test m0.rank == 0
            @test dof(m0) == nvars(m0)^2 * (m0.p - 1) + extra_det * nvars(m0)
            @test length(m0.mu) == nvars(m0)
        end

        Yd = _vecm_drift(Xoshiro(16), 400)
        mc = estimate_vecm(Yd, 2; rank=1, deterministic=:constant)
        mn = estimate_vecm(Yd, 2; rank=1, deterministic=:none)
        @test mc.loglik >= mn.loglik
        mc_unr = estimate_vecm(Yd, 2; rank=1, deterministic=:unrestricted_constant)
        @test mc_unr.loglik >= mn.loglik
        @test vec(sum(residuals(mc_unr); dims=1)) ≈ zeros(3) atol = 1e-8
        @test any(abs.(vec(sum(residuals(mn); dims=1))) .> 1e-8)
    end

    @testset "Different lag orders, Pi = alpha * beta', Phillips normalization, Johansen stored" begin
        Y = _vecm_dgp(Xoshiro(42), 200)

        m1 = estimate_vecm(Y, 1; rank=1)
        @test m1.p == 1 && isempty(m1.Gamma)

        m2 = estimate_vecm(Y, 2; rank=1)
        @test m2.p == 2 && length(m2.Gamma) == 1 && size(m2.Gamma[1]) == (3, 3)
        @test m2.Pi ≈ m2.alpha * m2.beta' atol=1e-10
        @test m2.beta[1, 1] ≈ 1.0 atol=1e-10
        @test m2.johansen_result isa JohansenResult
        @test m2.johansen_result.rank >= 0

        m3 = estimate_vecm(Y, 3; rank=1)
        @test m3.p == 3 && length(m3.Gamma) == 2

        Y4 = _vecm_dgp2(Xoshiro(456), 400)
        m_r2 = estimate_vecm(Y4, 2; rank=2)
        @test m_r2.beta[1:2, :] ≈ Matrix{Float64}(I, 2, 2) atol=1e-8
    end
end

@testset "VECM Engle-Granger Estimation" begin

    @testset "Basic bivariate" begin
        Y = _vecm_biv(Xoshiro(42), 200)
        m = estimate_vecm(Y, 2; method=:engle_granger)
        @test m isa VECMModel{Float64}
        @test m.rank == 1
        @test m.method == :engle_granger
        @test m.johansen_result === nothing
        @test size(m.alpha) == (2, 1)
        @test size(m.beta) == (2, 1)
        @test m.beta[1, 1] ≈ 1.0
    end

    @testset "Multivariate" begin
        d = dgp_vecm(Xoshiro(42); T=400)
        m = estimate_vecm(d.Y, 2; method=:engle_granger)
        @test m.rank == 1
        @test size(m.alpha) == (3, 1)
        @test size(m.beta) == (3, 1)
        joh = estimate_vecm(d.Y, 2; rank=1)
        @test maximum(abs, vec(m.beta) - vec(joh.beta)) < 0.1
    end

    @testset "Rank must be 1" begin
        Y = _vecm_dgp(Xoshiro(42), 200)
        @test_throws ArgumentError estimate_vecm(Y, 2; method=:engle_granger, rank=2)
    end
end

@testset "VECM Rank Zero" begin
    Y = _vecm_dgp(Xoshiro(42), 200)
    m = estimate_vecm(Y, 2; rank=0)

    @test m.rank == 0
    @test size(m.alpha) == (3, 0)
    @test size(m.beta) == (3, 0)
    @test m.Pi ≈ zeros(3, 3) atol=1e-15
    @test m isa VECMModel{Float64}
    @test isfinite(m.aic)
    @test m.aic ≈ logdet(m.Sigma) + 2 * (9) / (size(Y, 1) - 2) atol = 1e-10

    Y0 = _vecm_rw(Xoshiro(12), 400)
    m0 = estimate_vecm(Y0, 2; rank=0)
    @test m0.rank == 0
    v0 = to_var(m0)
    ev0 = sort(abs.(eigvals(companion_matrix(v0.B, nvars(v0), v0.p))); rev=true)
    @test all(abs.(ev0[1:3] .- 1.0) .< 0.05)
end

@testset "VECM to VAR Conversion" begin

    @testset "Dimensions" begin
        Y = _vecm_dgp(Xoshiro(42), 200)
        m = estimate_vecm(Y, 2; rank=1)
        v = to_var(m)

        @test v isa VARModel{Float64}
        @test nvars(v) == 3
        @test v.p == 2
        @test size(v.B) == (1 + 3*2, 3)
        @test size(v.Y) == size(Y)
        Teff_v = size(Y, 1) - 2
        @test v.aic ≈ logdet(v.Sigma) + 2 * 21 / Teff_v atol = 1e-10
        @test v.bic ≈ logdet(v.Sigma) + 21 * log(Teff_v) / Teff_v atol = 1e-10
        @test loglikelihood(v) ≈ m.loglik atol = 1e-8
    end

    @testset "VAR(1), VAR(2), VAR(3) coefficient reconstruction" begin
        Y = _vecm_dgp(Xoshiro(42), 200)
        n = 3
        In = Matrix{Float64}(I, n, n)

        m1 = estimate_vecm(Y, 1; rank=1)
        v1 = to_var(m1)
        @test v1.p == 1 && size(v1.B) == (1 + 3, 3)

        m2 = estimate_vecm(Y, 2; rank=1)
        v2 = to_var(m2)
        A2 = MacroEconometricModels.extract_ar_coefficients(v2.B, n, 2)
        @test A2[1] ≈ m2.Pi + In + m2.Gamma[1] atol=1e-10
        @test A2[2] ≈ -m2.Gamma[1] atol=1e-10
        @test v2.B[1, :] ≈ m2.mu atol=1e-10

        m3 = estimate_vecm(Y, 3; rank=1)
        v3 = to_var(m3)
        A3 = MacroEconometricModels.extract_ar_coefficients(v3.B, n, 3)
        @test A3[1] ≈ m3.Pi + In + m3.Gamma[1] atol=1e-10
        @test A3[2] ≈ m3.Gamma[2] - m3.Gamma[1] atol=1e-10
        @test A3[3] ≈ -m3.Gamma[2] atol=1e-10
    end

    @testset "Companion eigenvalues" begin
        Y = _vecm_dgp(Xoshiro(11), 400)
        m = estimate_vecm(Y, 2; rank=1)
        v = to_var(m)
        F = companion_matrix(v.B, nvars(v), v.p)
        ev = sort(abs.(eigvals(F)); rev=true)
        @test all(abs.(ev[1:2] .- 1.0) .< 0.02)
        @test all(ev[3:end] .< 0.9)
    end
end

@testset "VECM Rank Selection, StatsAPI, Accessors & Edge Cases" begin

    @testset "Rank Selection" begin
        Y = _vecm_dgp(Xoshiro(11), 400)
        @test select_vecm_rank(Y, 2; criterion=:trace) == 1
        @test select_vecm_rank(Y, 2; criterion=:max_eigen) == 1
    end

    @testset "StatsAPI & Accessors" begin
        Y = _vecm_dgp(Xoshiro(42), 200)
        m = estimate_vecm(Y, 2; rank=1)

        @test coef(m) isa Vector{Float64}
        @test length(coef(m)) > 0
        @test residuals(m) === m.U
        @test nobs(m) == 200
        @test aic(m) ≈ m.aic
        @test bic(m) ≈ m.bic
        @test loglikelihood(m) ≈ m.loglik
        @test islinear(m) == true
        @test dof(m) > 0
        @test size(predict(m)) == (effective_nobs(m), 3)

        @test nvars(m) == 3
        @test nlags(m) == 2
        @test cointegrating_rank(m) == 1
        @test effective_nobs(m) == size(m.U, 1)
        @test ncoefs(m) > 0
    end

    @testset "Edge Cases" begin
        Y = _vecm_dgp(Xoshiro(7), 20)
        @test_throws ArgumentError estimate_vecm(Y, 2; deterministic=:invalid)
        @test_throws ArgumentError estimate_vecm(Y, 2; method=:invalid)
        @test_throws ArgumentError estimate_vecm(Y, 0)
        @test_throws ArgumentError estimate_vecm(Y, 2; rank=-1)
        @test_throws ArgumentError estimate_vecm(Y, 2; rank=4)
        @test_throws ArgumentError estimate_vecm(_vecm_dgp(Xoshiro(9), 5), 2)

        Y200 = _vecm_dgp(Xoshiro(42), 200)
        m_full = estimate_vecm(Y200, 2; rank=3)
        @test m_full.rank == 3 && size(m_full.alpha) == (3, 3) && size(m_full.beta) == (3, 3)

        m_f32 = estimate_vecm(Float32.(Y200), 2; rank=1)
        @test m_f32 isa VECMModel{Float32}

        m_int = estimate_vecm(round.(Int, Y200 .* 10), 2; rank=1)
        @test m_int isa VECMModel{Float64} && m_int.rank == 1

        Y_biv = _vecm_biv(Xoshiro(42), 200)
        m_biv = estimate_vecm(Y_biv, 2; rank=1)
        @test nvars(m_biv) == 2 && m_biv.rank == 1 && nvars(to_var(m_biv)) == 2
    end
end

@testset "DIAG-04 VECM/SVEC collinearity and singular system guards" begin
    rng = Xoshiro(98101)
    Y_base = _vecm_dgp(rng, 100)
    Y_col = copy(Y_base)
    Y_col[:, 3] .= Y_col[:, 1] .+ Y_col[:, 2]

    for (rk, meth) in ((:auto, :johansen), (1, :johansen), (1, :engle_granger))
        err = try
            estimate_vecm(Y_col, 2; rank=rk, method=meth)
            nothing
        catch e
            e
        end
        @test err isa SingularSystemError
        @test err.cond !== nothing
    end

    Y_aff = copy(Y_base)
    Y_aff[:, 3] .= Y_aff[:, 1] .+ Y_aff[:, 2] .+ 5.0
    err_aff = try; estimate_vecm(Y_aff, 2); nothing; catch e; e; end
    @test err_aff isa SingularSystemError && err_aff.cond !== nothing

    Y_const = copy(Y_base)
    Y_const[:, 3] .= 2.0
    err_const = try; estimate_vecm(Y_const, 2); nothing; catch e; e; end
    @test err_const isa SingularSystemError && err_const.cond !== nothing

    err_rank = try; select_vecm_rank(Y_col, 2); nothing; catch e; e; end
    @test err_rank isa SingularSystemError && err_rank.cond !== nothing

    m_ok = estimate_vecm(Y_base, 2; rank=1)
    m_col = VECMModel{Float64}(
        Y_col, m_ok.p, m_ok.rank, m_ok.alpha, m_ok.beta, m_ok.Pi, m_ok.Gamma,
        m_ok.mu, m_ok.U, m_ok.Sigma, m_ok.aic, m_ok.bic, m_ok.hqic, m_ok.loglik,
        m_ok.deterministic, m_ok.method, m_ok.johansen_result, m_ok.varnames,
    )
    err_svec_col = try; identify_svec(m_col); nothing; catch e; e; end
    @test err_svec_col isa SingularSystemError && err_svec_col.cond !== nothing

    m_zero_sig = VECMModel{Float64}(
        m_ok.Y, m_ok.p, m_ok.rank, m_ok.alpha, m_ok.beta, m_ok.Pi, m_ok.Gamma,
        m_ok.mu, m_ok.U, zeros(3, 3), m_ok.aic, m_ok.bic, m_ok.hqic, m_ok.loglik,
        m_ok.deterministic, m_ok.method, m_ok.johansen_result, m_ok.varnames,
    )
    err_svec_sig = try; identify_svec(m_zero_sig); nothing; catch e; e; end
    @test err_svec_sig isa SingularSystemError && err_svec_sig.cond !== nothing

    m_indef_sig = VECMModel{Float64}(
        m_ok.Y, m_ok.p, m_ok.rank, m_ok.alpha, m_ok.beta, m_ok.Pi, m_ok.Gamma,
        m_ok.mu, m_ok.U, -Matrix{Float64}(I, 3, 3), m_ok.aic, m_ok.bic, m_ok.hqic, m_ok.loglik,
        m_ok.deterministic, m_ok.method, m_ok.johansen_result, m_ok.varnames,
    )
    err_svec_indef = try; identify_svec(m_indef_sig); nothing; catch e; e; end
    @test err_svec_indef isa SingularSystemError && err_svec_indef.cond !== nothing
end

@testset "MV1-C06 & MV1-C07: Engle-Granger intercept & Johansen Cases 4-5 trend preservation" begin
    # MV1-C06: Engle-Granger with non-zero cointegrating intercept (y1 - y2 = 10.0)
    rng = Xoshiro(11041)
    T_eg = 250
    Y_eg = zeros(T_eg, 2)
    Y_eg[1, :] = [10.0, 0.0]
    for t in 2:T_eg
        u2 = randn(rng)
        Y_eg[t, 2] = Y_eg[t - 1, 2] + u2
        ec = (Y_eg[t - 1, 1] - Y_eg[t - 1, 2]) - 10.0
        Y_eg[t, 1] = Y_eg[t - 1, 1] - 0.35 * ec + 0.5 * u2 + 0.3 * randn(rng)
    end
    m_eg = estimate_vecm(Y_eg, 2; rank=1, method=:engle_granger,
                         deterministic=:unrestricted_constant)
    v_eg = to_var(m_eg)
    @test v_eg.U ≈ m_eg.U atol = 1e-12
    @test v_eg.Sigma ≈ m_eg.Sigma atol = 1e-12
    fc_eg = forecast(m_eg, 40; ci_method=:none)
    # Long-horizon forecast must converge back to the equilibrium spread y1 - y2 ≈ 10.0
    @test abs((fc_eg.levels[end, 1] - fc_eg.levels[end, 2]) - 10.0) < 1.5

    # Engle-Granger with deterministic=:none omits Step 1 & Step 2 constants cleanly
    Y_eg0 = copy(Y_eg)
    Y_eg0[:, 1] .-= 10.0
    m_eg0 = estimate_vecm(Y_eg0, 2; rank=1, method=:engle_granger, deterministic=:none)
    @test all(iszero, m_eg0.mu)
    @test to_var(m_eg0).U ≈ m_eg0.U atol = 1e-12

    # MV1-C07 & LOW-06: Johansen Cases 4 (:trend) & 5 (:unrestricted_trend) preserve linear trend
    rng = Xoshiro(11042)
    T_tr = 220
    Y_tr = zeros(T_tr, 2)
    for t in 2:T_tr
        u2 = 0.25 + 0.5 * randn(rng)
        Y_tr[t, 2] = Y_tr[t - 1, 2] + u2
        ec = Y_tr[t - 1, 1] - Y_tr[t - 1, 2] - 0.12 * (t - 1)
        Y_tr[t, 1] = Y_tr[t - 1, 1] + 0.35 - 0.3 * ec + 0.3 * randn(rng)
    end
    for det in (:trend, :unrestricted_trend)
        m_t = estimate_vecm(Y_tr, 2; rank=1, deterministic=det)
        @test any(abs.(m_t.trend) .> 1e-4)
        v_t = to_var(m_t)
        @test v_t.U ≈ m_t.U atol = 1e-12
        @test v_t.Sigma ≈ m_t.Sigma atol = 1e-12
        fc_t = forecast(m_t, 20; ci_method=:none)
        @test fc_t.levels[end, 1] > fc_t.levels[1, 1] + 2.0
        if det === :trend
            # Case 4: restricted trend inside ECM; only constant is unrestricted => 1 + 2*(2-1) + 1 = 4
            @test ncoefs(m_t) == 1 + 2 * (2 - 1) + 1
        else
            # Case 5: unrestricted constant and trend => 1 + 2*(2-1) + 2 = 5
            @test ncoefs(m_t) == 1 + 2 * (2 - 1) + 2
        end
    end
end

@testset "#1170 Engle-Granger Case 5 consistency & Cases 1-5 deterministic DoF" begin
    rng = Xoshiro(11701)
    T_big = 3000
    y2 = 0.2 .* (1:T_big) .+ cumsum(randn(rng, T_big))
    y1 = 1.5 .* y2 .+ 0.1 .* (1:T_big) .+ randn(rng, T_big)
    Y5 = hcat(y1, y2)

    eg5 = estimate_vecm(Y5, 2; rank=1, deterministic=5, method=:engle_granger)
    jh5 = estimate_vecm(Y5, 2; rank=1, deterministic=5, method=:johansen)
    # True beta[2] = -1.5 (old EG Case 5 omitted Step-1 trend and converged to -2.0)
    @test abs(eg5.beta[2, 1] - (-1.5)) < 0.05
    @test abs(jh5.beta[2, 1] - (-1.5)) < 0.05
    @test abs(eg5.beta[2, 1] - jh5.beta[2, 1]) < 0.05
    v_eg5 = to_var(eg5)
    @test v_eg5.U ≈ eg5.U atol = 1e-10
    @test v_eg5.Sigma ≈ eg5.Sigma atol = 1e-12

    # Residual accounting identity for Case 5 EG (verifies -alpha * tau0 adjustment in trend_vec)
    dY5 = diff(Y5; dims=1)
    T_eff5 = T_big - 2
    ecm5 = Y5[2:(end - 1), :] * eg5.beta
    rec5 = ecm5 * eg5.alpha' .+ dY5[1:(end - 1), :] * eg5.Gamma[1]' .+
           eg5.mu' .+ Float64.(1:T_eff5) * eg5.trend'
    @test dY5[2:end, :] - rec5 ≈ eg5.U atol = 1e-11

    # Exact per-equation unrestricted regressor counts across Johansen Cases 1-5
    expected_det = Dict(1 => 0, 2 => 0, 3 => 1, 4 => 1, 5 => 2)
    rng = Xoshiro(11702)
    Y_c = _vecm_biv(rng, 180)
    for c in 1:5
        m_c = estimate_vecm(Y_c, 2; rank=1, deterministic=c)
        @test ncoefs(m_c) == 1 + 2 * (2 - 1) + expected_det[c]
    end

    # Case 2 & Case 4 Granger tests: scale invariance and exact restricted-deterministic fit
    for c in (2, 4)
        m1 = estimate_vecm(Y_c, 2; rank=1, deterministic=c)
        m100 = estimate_vecm(100.0 .* Y_c, 2; rank=1, deterministic=c)
        g1 = test_granger(m1, 2, 1)
        g100 = test_granger(m100, 2, 1)
        @test isapprox(g1.short_run_stat, g100.short_run_stat; rtol=1e-6, atol=1e-8)
        @test isapprox(g1.long_run_stat, g100.long_run_stat; rtol=1e-6, atol=1e-8)
        @test isapprox(g1.strong_stat, g100.strong_stat; rtol=1e-6, atol=1e-8)
    end
end
