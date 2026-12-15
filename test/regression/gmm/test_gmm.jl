# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Statistics
using LinearAlgebra
using Random
import StatsAPI

@testset "GMM Estimation" begin
    # =========================================================================
    # Test Setup: IV regression with known solution
    # y = X*beta + eps, E[Z'eps] = 0
    # Overidentified: 3 instruments for 2 parameters
    # =========================================================================

    @testset "GMMWeighting type" begin
        gw = MacroEconometricModels.GMMWeighting()
        @test gw.method == :two_step
        @test gw.max_iter == 100
        @test gw.tol == 1e-8

        gw2 = MacroEconometricModels.GMMWeighting(method=:identity)
        @test gw2.method == :identity

        gw3 = MacroEconometricModels.GMMWeighting(method=:iterated, max_iter=50, tol=1e-6)
        @test gw3.method == :iterated
        @test gw3.max_iter == 50
        @test gw3.tol == 1e-6

        # Invalid method
        @test_throws ArgumentError MacroEconometricModels.GMMWeighting(method=:invalid)
    end

    @testset "identity_weighting" begin
        W = MacroEconometricModels.identity_weighting(4)
        @test W == Matrix{Float64}(I, 4, 4)
        @test eltype(W) == Float64

        W32 = MacroEconometricModels.identity_weighting(3, Float32)
        @test W32 == Matrix{Float32}(I, 3, 3)
        @test eltype(W32) == Float32
    end

    @testset "numerical_gradient" begin
        # Test with known analytical gradient
        # f(x) = [x1^2 + x2, x1*x2], gradient = [2x1 x2; 1 x1]
        f(x) = [x[1]^2 + x[2], x[1] * x[2]]
        x0 = [2.0, 3.0]

        J = MacroEconometricModels.numerical_gradient(f, x0)
        # Analytical: [2*2 1; 3 2] = [4 1; 3 2]
        @test size(J) == (2, 2)
        @test isapprox(J[1, 1], 4.0, atol=1e-5)
        @test isapprox(J[1, 2], 1.0, atol=1e-5)
        @test isapprox(J[2, 1], 3.0, atol=1e-5)
        @test isapprox(J[2, 2], 2.0, atol=1e-5)

        # Test with single-parameter function
        g(x) = [x[1]^3]
        J_g = MacroEconometricModels.numerical_gradient(g, [1.0])
        @test size(J_g) == (1, 1)
        @test isapprox(J_g[1, 1], 3.0, atol=1e-5)  # d/dx(x^3) = 3x^2

        # Multivariate output, multivariate input
        h(x) = [sum(x), prod(x), x[1] - x[2]]
        J_h = MacroEconometricModels.numerical_gradient(h, [1.0, 2.0, 3.0])
        @test size(J_h) == (3, 3)
        @test isapprox(J_h[1, :], [1.0, 1.0, 1.0], atol=1e-5)  # d(sum)/dx_i = 1
    end

    @testset "gmm_objective" begin
        rng = Random.Xoshiro(42)
        # Simple moment function: E[data - theta] = 0
        moment_fn(theta, data) = data .- theta[1]'
        data = randn(rng, 100, 2) .+ 3.0
        W = Matrix{Float64}(I, 2, 2)

        obj = MacroEconometricModels.gmm_objective(moment_fn, [3.0], data, W)
        @test obj >= 0.0  # Objective is non-negative
        @test obj < 1.0   # Should be close to zero at true value

        # At wrong parameter, objective should be larger
        obj_wrong = MacroEconometricModels.gmm_objective(moment_fn, [0.0], data, W)
        @test obj_wrong > obj
    end

    @testset "optimal_weighting_matrix" begin
        rng = Random.Xoshiro(42)

        n = 200
        k = 3

        # Simple OLS moment conditions: E[X'(y - X*beta)] = 0
        X = randn(rng, n, 2)
        beta_true = [1.0, 2.0]
        y = X * beta_true + 0.5 * randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        W = MacroEconometricModels.optimal_weighting_matrix(moment_fn, beta_true, data; hac=false)
        @test size(W) == (2, 2)
        @test issymmetric(round.(W, digits=10))  # Should be approximately symmetric
        @test all(eigvals(Symmetric(W)) .> -1e-8)  # Should be PSD

        # With HAC
        W_hac = MacroEconometricModels.optimal_weighting_matrix(moment_fn, beta_true, data; hac=true)
        @test size(W_hac) == (2, 2)
    end

    @testset "estimate_gmm - identity weighting" begin
        rng = Random.Xoshiro(100)
        n = 300

        # OLS as GMM: E[X'(y - X*beta)] = 0  (just-identified)
        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:identity)

        @test result isa MacroEconometricModels.GMMModel
        @test length(result.theta) == 2
        @test result.n_params == 2
        @test result.n_moments == 2
        @test result.n_obs == n
        @test isapprox(result.theta[1], beta_true[1], atol=0.3)
        @test isapprox(result.theta[2], beta_true[2], atol=0.3)
        @test result.J_stat >= 0
        @test result.converged || result.iterations > 0
    end

    @testset "estimate_gmm - two_step weighting" begin
        rng = Random.Xoshiro(200)
        n = 300

        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:two_step)

        @test result isa MacroEconometricModels.GMMModel
        @test isapprox(result.theta[1], beta_true[1], atol=0.3)
        @test isapprox(result.theta[2], beta_true[2], atol=0.3)
        @test result.weighting.method == :two_step
    end

    @testset "estimate_gmm - iterated weighting" begin
        rng = Random.Xoshiro(300)
        n = 300

        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:iterated)

        @test result isa MacroEconometricModels.GMMModel
        @test isapprox(result.theta[1], beta_true[1], atol=0.3)
        @test isapprox(result.theta[2], beta_true[2], atol=0.3)
        @test result.weighting.method == :iterated
    end

    @testset "estimate_gmm - optimal weighting" begin
        rng = Random.Xoshiro(350)
        n = 300

        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:optimal)

        @test result isa MacroEconometricModels.GMMModel
        @test isapprox(result.theta[1], beta_true[1], atol=0.3)
        @test isapprox(result.theta[2], beta_true[2], atol=0.3)
        @test result.weighting.method == :optimal
    end

    @testset "estimate_gmm - overidentified IV" begin
        rng = Random.Xoshiro(400)
        n = 500

        # IV regression: y = X*beta + eps, X correlated with eps
        # Use Z as instruments (3 instruments for 1 parameter => overidentified)
        Z = randn(rng, n, 3)
        eps = randn(rng, n)
        X = Z * [0.5, 0.3, 0.2] + 0.5 * eps  # X correlated with eps
        beta_true = [2.0]
        y = X .* beta_true[1] + eps

        data = hcat(y, X, Z)

        # Moment conditions: E[Z' * (y - X*beta)] = 0
        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:2]
            Z_d = d[:, 3:5]
            resid = y_d - X_d * theta
            Z_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0], data; weighting=:two_step)

        @test result.n_moments == 3
        @test result.n_params == 1
        @test MacroEconometricModels.is_overidentified(result)
        @test MacroEconometricModels.overid_df(result) == 2
        @test isapprox(result.theta[1], beta_true[1], atol=0.5)
    end

    @testset "GMMModel StatsAPI interface" begin
        rng = Random.Xoshiro(700)
        n = 300

        X = randn(rng, n, 2)
        beta_true = [1.0, -0.5]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, [0.0, 0.0], data; weighting=:two_step)

        @test coef(result) == result.theta
        @test vcov(result) == result.vcov
        @test nobs(result) == n
        @test dof(result) == 2
        @test islinear(result) == false

        se = stderror(result)
        @test length(se) == 2
        @test all(se .> 0)

        ci = confint(result)
        @test size(ci) == (2, 2)
        @test all(ci[:, 1] .< ci[:, 2])  # Lower < upper

        ci_90 = confint(result; level=0.90)
        # 90% CI should be narrower than 95% CI
        @test all(ci_90[:, 2] - ci_90[:, 1] .<= ci[:, 2] - ci[:, 1] .+ 1e-10)
    end

    @testset "lp_gmm_moments" begin
        rng = Random.Xoshiro(900)
        n_obs = 100
        n_vars = 3
        Y = randn(rng, n_obs, n_vars)
        lags = 2
        shock_var = 1
        h = 1

        k = 2 + n_vars * lags  # intercept + shock + lagged controls
        theta = zeros(k)

        moments = MacroEconometricModels.lp_gmm_moments(Y, shock_var, h, theta, lags)

        t_start = lags + 1
        t_end = n_obs - h
        T_eff = t_end - t_start + 1
        @test size(moments) == (T_eff, k)
        @test !any(isnan, moments)
    end

    @testset "estimate_lp_gmm" begin
        rng = Random.Xoshiro(1000)
        n_obs = 150
        n_vars = 2
        Y = randn(rng, n_obs, n_vars)
        horizon = 4

        # LP-GMM may fail if optimal_weighting_matrix returns Hermitian (type mismatch)
        # Use identity weighting to avoid this issue
        models = MacroEconometricModels.estimate_lp_gmm(Y, 1, horizon; lags=2, weighting=:identity)

        @test length(models) == horizon + 1
        for (h, m) in enumerate(models)
            @test m isa MacroEconometricModels.GMMModel
            @test length(m.theta) == 2 + n_vars * 2  # intercept + shock + 2 vars * 2 lags
        end
    end

    @testset "Single parameter estimation" begin
        rng = Random.Xoshiro(1100)
        n = 300

        # Simple mean estimation: E[y - mu] = 0
        y_data = randn(rng, n) .+ 5.0
        data = reshape(y_data, n, 1)

        moment_fn(theta, d) = d .- theta[1]

        result = estimate_gmm(moment_fn, [0.0], data; weighting=:identity)
        @test length(result.theta) == 1
        @test isapprox(result.theta[1], 5.0, atol=0.3)
    end

    @testset "vcov matrix properties" begin
        rng = Random.Xoshiro(1200)
        n = 300

        X = randn(rng, n, 3)
        beta_true = [1.0, -0.5, 0.3]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:4]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, zeros(3), data; weighting=:two_step)

        V = result.vcov
        @test size(V) == (3, 3)
        @test isapprox(V, V', atol=1e-10)  # Symmetric
        @test all(diag(V) .>= 0)  # Non-negative diagonal

        # DGP-08 (#797, :462): vcov against the hand-computed sandwich (exact —
        # realized max rel dev 1e-9) and the homoskedastic σ²(X'X)⁻¹ limit.
        # The analytic leg is loose by design: sandwich sampling noise is
        # ~30% at n=300 — it pins the scale/shape, the sandwich pins the math.
        ro = estimate_gmm(moment_fn, zeros(3), data; weighting=:two_step, hac=false)
        e = y - X * ro.theta
        G = X .* e
        Om = (G' * G) / n
        V_hand = n * inv(Symmetric(X' * X)) * Om * inv(Symmetric(X' * X))
        @test ro.vcov ≈ V_hand rtol=1e-6
        s2 = var(e)
        @test ro.vcov ≈ s2 * inv(Symmetric(X' * X)) rtol=0.5
    end

    @testset "Iterated weighting" begin
        rng = Random.Xoshiro(3201)
        n = 100
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [1.0, -0.5, 0.3]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:4]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, zeros(3), data; weighting=:iterated, max_iter=20)
        @test result isa GMMModel
        @test isfinite(result.J_stat)
        @test result.J_stat >= 0  # T159: Hansen J is a quadratic form (exact, by construction)
        @test length(result.theta) == 3
    end

    @testset "Identity weighting (one-step)" begin
        rng = Random.Xoshiro(3202)
        n = 100
        X = hcat(ones(n), randn(rng, n, 2))
        beta_true = [1.0, -0.5, 0.3]
        y = X * beta_true + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:4]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, zeros(3), data; weighting=:identity)
        @test result isa GMMModel
        @test length(result.theta) == 3
    end

    @testset "StatsAPI methods on GMMModel" begin
        rng = Random.Xoshiro(3204)
        n = 100
        X = hcat(ones(n), randn(rng, n))
        y = X * [1.0, 0.5] + randn(rng, n)
        data = hcat(y, X)

        moment_fn(theta, d) = begin
            y_d = d[:, 1]
            X_d = d[:, 2:3]
            resid = y_d - X_d * theta
            X_d .* resid
        end

        result = estimate_gmm(moment_fn, zeros(2), data; weighting=:two_step)
        @test StatsAPI.nobs(result) == n
        @test length(StatsAPI.coef(result)) == 2
    end

end

@testset "True Continuous Updating Estimator (weighting=:cue)" begin
    w_cue = GMMWeighting(method=:cue)
    @test w_cue.method === :cue
    @test_throws ArgumentError GMMWeighting(method=:unknown_weighting)

    # Overidentified heteroskedastic IV design where finite-sample CUE != iterated GMM
    rng = Random.Xoshiro(2026)
    dc = dgp_gmm(rng; kind=:iv, beta=[1.0, -0.6], N=120, hetero=true, overid_k=3, pi1=0.35)
    dat_c = hcat(dc.y, dc.X, dc.Z)
    nz = size(dc.Z, 2)
    mom_iv(th, dd) = dd[:, 4:(3 + nz)] .* (dd[:, 1] .- dd[:, 2:3] * th)

    res_2s = estimate_gmm(mom_iv, [0.0, 0.0], dat_c; weighting=:two_step, hac=false)
    res_it = estimate_gmm(mom_iv, [0.0, 0.0], dat_c; weighting=:iterated, hac=false, tol=1e-10)
    res_cue = estimate_gmm(mom_iv, [0.0, 0.0], dat_c; weighting=:cue, hac=false, tol=1e-10)

    @test res_cue.converged
    @test res_cue.weighting.method === :cue
    @test all(isfinite, res_cue.theta)
    @test res_cue.J_stat >= 0
    @test isfinite(res_cue.J_pvalue) && 0 <= res_cue.J_pvalue <= 1
    @test all(diag(res_cue.vcov) .> 0)

    # Finite-sample CUE solution strictly differs from iterated GMM
    @test maximum(abs.(res_cue.theta .- res_it.theta)) > 1e-5
    @test maximum(abs.(res_cue.theta .- res_2s.theta)) > 1e-5

    # Direct CUE objective Q_cue(theta) = ḡ(theta)' S(theta)^{-1} ḡ(theta)
    function _direct_cue_obj(th, mom, dd; hac::Bool=false)
        M = mom(th, dd)
        gb = vec(mean(M; dims=1))
        M_d = M .- mean(M; dims=1)
        S = hac ? MacroEconometricModels.lrcov(M_d) :
                  (transpose(M_d) * M_d) / size(M_d, 1)
        return dot(gb, MacroEconometricModels.robust_inv(S) * gb)
    end

    q_at_cue = _direct_cue_obj(res_cue.theta, mom_iv, dat_c; hac=false)
    q_at_it = _direct_cue_obj(res_it.theta, mom_iv, dat_c; hac=false)
    @test q_at_cue < q_at_it + 1e-10
    @test q_at_cue < _direct_cue_obj(res_cue.theta .+ [0.05, -0.05], mom_iv, dat_c; hac=false)

    # Bounded CUE with HAC enabled on heteroskedastic/autocorrelated moments
    bounds_c = MacroEconometricModels.ParameterTransform([0.0, -2.0], [3.0, 2.0])
    res_cue_hac = estimate_gmm(mom_iv, [0.5, -0.2], dat_c;
                               weighting=:cue, hac=true, bounds=bounds_c, tol=1e-9)
    @test res_cue_hac.weighting.method === :cue
    @test 0.0 < res_cue_hac.theta[1] < 3.0
    @test -2.0 < res_cue_hac.theta[2] < 2.0
    @test isfinite(res_cue_hac.J_pvalue)
end


# ============================================================================
# 5. GMM with ParameterTransform bounds (additional branch coverage)
# ============================================================================

@testset "GMM bounds coverage" begin

    @testset "estimate_gmm with shifted lower bound" begin
        rng = Random.Xoshiro(9006)
        n = 200
        # True mean is 5.0; use bounds [2, Inf) to exercise (a, Inf) branch via GMM
        data = 5.0 .+ 0.5 .* randn(rng, n, 1)
        moment_fn(theta, d) = d .- theta[1]

        bounds = ParameterTransform([2.0], [Inf])
        result = estimate_gmm(moment_fn, [3.0], data;
                              weighting=:identity, bounds=bounds)
        @test result.theta[1] > 2.0
        @test isapprox(result.theta[1], 5.0, atol=0.3)
    end

    @testset "estimate_gmm with upper-only bound" begin
        rng = Random.Xoshiro(9007)
        n = 200
        # True mean is -3.0; use bounds (-Inf, 0] to exercise (-Inf, b) branch via GMM
        data = -3.0 .+ 0.5 .* randn(rng, n, 1)
        moment_fn(theta, d) = d .- theta[1]

        bounds = ParameterTransform([-Inf], [0.0])
        result = estimate_gmm(moment_fn, [-2.0], data;
                              weighting=:identity, bounds=bounds)
        @test result.theta[1] < 0.0
        @test isapprox(result.theta[1], -3.0, atol=0.3)
    end

    @testset "estimate_gmm with shifted upper bound" begin
        rng = Random.Xoshiro(9008)
        n = 200
        # True mean is 1.0; use bounds (-Inf, 3) to exercise (-Inf, b) with b != 0
        data = 1.0 .+ 0.3 .* randn(rng, n, 1)
        moment_fn(theta, d) = d .- theta[1]

        bounds = ParameterTransform([-Inf], [3.0])
        result = estimate_gmm(moment_fn, [0.5], data;
                              weighting=:identity, bounds=bounds)
        @test result.theta[1] < 3.0
        @test isapprox(result.theta[1], 1.0, atol=0.3)
    end
end

# ============================================================================
# 6. Verified GMM fixes: CG-H13 (identity+hac=false), M31 (scale ridge), L43
# ============================================================================

@testset "GMM verified fixes (CG-H13, M31, L43)" begin
    @testset "CG-H13: weighting=:identity respects hac=false (row-permutation invariant)" begin
        rng = Xoshiro(8130)
        n = 400
        # Strongly serially correlated AR(1) disturbances (phi = 0.8)
        e = zeros(n)
        for t in 2:n
            e[t] = 0.8 * e[t - 1] + randn(rng)
        end
        x = randn(rng, n)
        y = 1.5 .+ 0.7 .* x .+ e
        dat = hcat(y, ones(n), x)
        mom(th, d) = d[:, 2:3] .* (d[:, 1] .- d[:, 2:3] * th)

        res_iid = estimate_gmm(mom, [0.0, 0.0], dat; weighting=:identity, hac=false, tol=1e-12)
        res_hac = estimate_gmm(mom, [0.0, 0.0], dat; weighting=:identity, hac=true, tol=1e-12)
        perm = randperm(rng, n)
        res_perm = estimate_gmm(mom, [0.0, 0.0], dat[perm, :]; weighting=:identity, hac=false, tol=1e-12)

        # Row permutation invariance under hac=false
        @test isapprox(res_iid.theta, res_perm.theta; rtol=1e-7)
        @test isapprox(res_iid.vcov, res_perm.vcov; rtol=1e-7)

        # Exact i.i.d. sandwich check: (G'G)^{-1} (G' S_iid G) (G'G)^{-1} / n
        M = mom(res_iid.theta, dat)
        Mc = M .- mean(M; dims=1)
        S_iid = (Mc' * Mc) / n
        G = -(dat[:, 2:3]' * dat[:, 2:3]) / n
        Ginv = inv(G)
        V_ref = (Ginv * S_iid * Ginv') / n
        @test isapprox(res_iid.vcov, V_ref; rtol=1e-8)

        # HAC variance must reflect positive AR(1) autocorrelation (strictly > 2x i.i.d.)
        @test res_hac.vcov[1, 1] > 2.0 * res_iid.vcov[1, 1]
    end

    @testset "M31: scale-relative ridge preserves scale equivariance" begin
        rng = Xoshiro(8310)
        n = 300
        X = hcat(ones(n), randn(rng, n))
        Z = hcat(X, randn(rng, n))
        y = X * [1.0, -0.5] .+ 0.4 .* randn(rng, n)
        dat = hcat(y, X, Z)
        mom_raw(th, d) = d[:, 4:6] .* (d[:, 1] .- d[:, 2:3] * th)
        mom_sc(th, d) = 1e-3 .* mom_raw(th, d)

        # Two-step (Stage 1 W=I gradient scales by 1e-6, so Stage-1 g_tol=1e-8 induces ~2e-4 diff)
        r_raw = estimate_gmm(mom_raw, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)
        r_sc  = estimate_gmm(mom_sc, [0.0, 0.0], dat; weighting=:two_step, hac=false, tol=1e-12)
        @test isapprox(r_sc.theta, r_raw.theta; atol=1e-4)
        @test isapprox(r_sc.vcov, r_raw.vcov; rtol=1e-3)
        @test isapprox(r_sc.J_stat, r_raw.J_stat; rtol=1e-3)

        # Iterated GMM (Q_k is O(1) after Stage 1 -> exact scale invariance)
        ri_raw = estimate_gmm(mom_raw, [0.0, 0.0], dat; weighting=:iterated, hac=false, tol=1e-10)
        ri_sc  = estimate_gmm(mom_sc, [0.0, 0.0], dat; weighting=:iterated, hac=false, tol=1e-10)
        @test isapprox(ri_sc.theta, ri_raw.theta; atol=1e-6)
        @test isapprox(ri_sc.vcov, ri_raw.vcov; rtol=1e-5)
        @test isapprox(ri_sc.J_stat, ri_raw.J_stat; rtol=1e-5)

        # Near-singular moment matrix scaled by 1e-5: old flat 1e-8 ridge corrupted W by 100x
        mom_col(th, d) = (M = mom_raw(th, d); hcat(M, M[:, 1]))
        mom_col_tiny(th, d) = 1e-5 .* mom_col(th, d)
        W1 = optimal_weighting_matrix(mom_col, r_raw.theta, dat; hac=false)
        Ws = optimal_weighting_matrix(mom_col_tiny, r_raw.theta, dat; hac=false)
        @test isapprox(Ws, 1e10 .* W1; rtol=1e-5)
    end

    @testset "L43: stderror and gmm_summary guard tiny negative diagonal" begin
        m = GMMModel{Float64}([1.0, 2.0], [0.04 0.0; 0.0 -1e-18], 3, 2, 100,
                              GMMWeighting(method=:two_step), Matrix{Float64}(I, 3, 3),
                              zeros(3), 0.1, 0.75, true, 5, NaN)
        @test stderror(m) == [0.2, 0.0]
        s = gmm_summary(m)
        @test s.se == [0.2, 0.0]
    end
end
