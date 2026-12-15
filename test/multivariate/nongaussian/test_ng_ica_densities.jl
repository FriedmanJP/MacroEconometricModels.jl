# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
using Distributions

const MEM = MacroEconometricModels

@testset "Non-Gaussian ICA, Densities & Heteroskedastic Internals" begin

    # =========================================================================
    # ICA Internals
    # =========================================================================

    @testset "Whitening" begin
        rng = Xoshiro(7001)
        # Identity-covariance input should yield near-identity output covariance
        U = randn(rng, 200, 3)
        Z, W_white, dewhiten = MEM._whiten(U)
        @test size(Z) == (200, 3)
        @test size(W_white) == (3, 3)
        @test size(dewhiten) == (3, 3)
        cov_Z = Z' * Z / size(Z, 1)
        @test norm(cov_Z - I) < 0.3  # approximately identity

        # Near-zero eigenvalue: rank-deficient input
        U_rank = hcat(randn(rng, 100, 2), zeros(100))
        Z2, W2, dw2 = MEM._whiten(U_rank)
        @test size(Z2, 1) == 100
        @test size(Z2, 2) <= 3  # may drop near-zero eigenvalue component
    end

    @testset "Givens rotation roundtrip" begin
        rng = Xoshiro(7002)
        n = 3
        n_angles = n * (n - 1) ÷ 2
        angles_orig = randn(rng, n_angles)
        Q = MEM._givens_to_orthogonal(angles_orig, n)
        @test size(Q) == (n, n)
        # Q should be orthogonal
        @test norm(Q' * Q - I) < 1e-10
        @test norm(Q * Q' - I) < 1e-10

        # Roundtrip: extract angles and reconstruct (exact for Q ∈ SO(n))
        angles_extracted = MEM._orthogonal_to_givens(Q, n)
        Q_rebuilt = MEM._givens_to_orthogonal(angles_extracted, n)
        @test norm(Q_rebuilt' * Q_rebuilt - I) < 1e-12
        @test norm(Q - Q_rebuilt) < 1e-12

        for ndim in (2, 3, 4)
            Qr = MEM.generate_Q(ndim, Float64; rng=rng)
            if det(Qr) < 0
                Qr[:, ndim] .*= -1.0
            end
            ang_r = MEM._orthogonal_to_givens(Qr, ndim)
            Q_rec = MEM._givens_to_orthogonal(ang_r, ndim)
            @test norm(Qr - Q_rec) < 1e-12
        end

        # n=2 case
        angles2 = [0.5]
        Q2 = MEM._givens_to_orthogonal(angles2, 2)
        @test size(Q2) == (2, 2)
        @test norm(Q2' * Q2 - I) < 1e-10
    end

    @testset "Contrast functions" begin
        x = 1.5

        # logcosh: G(u) = log(cosh(u)), g(u) = tanh(u), g'(u) = 1 - tanh^2(u)
        G, g, gp = MEM._contrast_logcosh(x)
        @test G ≈ log(cosh(x))
        @test g ≈ tanh(x)
        @test gp ≈ 1 - tanh(x)^2

        # exp: G(u) = -exp(-u^2/2), g(u) = u*exp(-u^2/2)
        G_e, g_e, gp_e = MEM._contrast_exp(x)
        @test G_e ≈ -exp(-x^2 / 2)
        @test g_e ≈ x * exp(-x^2 / 2)
        @test gp_e ≈ (1 - x^2) * exp(-x^2 / 2)

        # kurtosis: G(u) = u^4/4, g(u) = u^3, g'(u) = 3u^2
        G_k, g_k, gp_k = MEM._contrast_kurtosis(x)
        @test G_k ≈ x^4 / 4
        @test g_k ≈ x^3
        @test gp_k ≈ 3 * x^2

        # _get_contrast dispatch
        @test MEM._get_contrast(:logcosh) === MEM._contrast_logcosh
        @test MEM._get_contrast(:exp) === MEM._contrast_exp
        @test MEM._get_contrast(:kurtosis) === MEM._contrast_kurtosis
        @test_throws ArgumentError MEM._get_contrast(:unknown)
    end

    @testset "FastICA deflation" begin
        rng = Xoshiro(7003)
        Z = randn(rng, 100, 3)
        Z_w, _, _ = MEM._whiten(Z)
        n = size(Z_w, 2)
        W, iters = MEM._fastica_deflation(Z_w, n; contrast=:logcosh, max_iter=50)
        @test size(W) == (n, n)
        @test iters > 0
        for i in 1:n
            @test abs(norm(W[i, :]) - 1.0) < 0.1
        end
    end

    @testset "FastICA symmetric" begin
        rng = Xoshiro(7004)
        Z = randn(rng, 100, 3)
        Z_w, _, _ = MEM._whiten(Z)
        n = size(Z_w, 2)
        W, iters = MEM._fastica_symmetric(Z_w, n; contrast=:exp, max_iter=50)
        @test size(W) == (n, n)
        @test iters > 0
        @test iters <= 50
    end

    @testset "ICA to SVAR conversion" begin
        rng = Xoshiro(7005)
        Y = randn(rng, 200, 3)
        model = estimate_var(Y, 2)
        n = 3
        W_ica = Matrix{Float64}(I, n, n)
        B0, Q, shocks = MEM._ica_to_svar(W_ica, model)
        @test size(B0) == (n, n)
        @test size(Q) == (n, n)
        @test norm(Q' * Q - I) < 1e-6
        @test all(diag(B0) .>= 0)
    end

    @testset "JADE cumulant matrices" begin
        rng = Xoshiro(7006)
        Z = randn(rng, 100, 3)
        Z_w, _, _ = MEM._whiten(Z)
        mats = MEM._jade_cumulant_matrices(Z_w)
        n = size(Z_w, 2)
        n_mats = n * (n + 1) ÷ 2
        @test length(mats) == n_mats
        @test all(size(m) == (n, n) for m in mats)
    end

    @testset "Joint diagonalization" begin
        n = 3
        D1 = Diagonal([1.0, 2.0, 3.0])
        D2 = Diagonal([4.0, 5.0, 6.0])
        mats = [Matrix(D1), Matrix(D2)]
        V, iters = MEM._joint_diagonalization(mats; max_iter=50, tol=1e-8)
        @test size(V) == (n, n)
        @test iters <= 50
        @test norm(V' * V - I) < 0.1
    end

    @testset "SOBI autocovariance" begin
        rng = Xoshiro(7008)
        Z = randn(rng, 100, 3)
        R = MEM._sobi_autocovariance(Z, 1)
        @test size(R) == (3, 3)
        R0 = MEM._sobi_autocovariance(Z, 0)
        @test size(R0) == (3, 3)
    end

    @testset "Distance covariance" begin
        rng = Xoshiro(7009)
        x = randn(rng, 50)
        y = randn(rng, 50)
        dcov_ind = MEM._distance_covariance(x, y)
        @test dcov_ind >= 0

        dcov_dep = MEM._distance_covariance(x, x .^ 2 .+ 0.01 * randn(rng, 50))
        @test dcov_dep >= 0
    end

    @testset "dCov objective" begin
        rng = Xoshiro(7010)
        Z = randn(rng, 50, 2)
        angles = zeros(1)
        obj = MEM._dcov_objective(angles, Z, 2)
        @test obj >= 0
        @test isfinite(obj)
    end

    @testset "HSIC statistic" begin
        rng = Xoshiro(7011)
        x = randn(rng, 30)
        y = randn(rng, 30)
        hsic_val = MEM._hsic_statistic(x, y; sigma=1.0)
        @test isfinite(hsic_val)
        @test hsic_val >= 0
    end

    @testset "HSIC objective" begin
        rng = Xoshiro(7012)
        Z = randn(rng, 30, 2)
        angles = zeros(1)
        obj = MEM._hsic_objective(angles, Z, 2; sigma=1.0)
        @test isfinite(obj)
        @test obj >= 0
    end

    # =========================================================================
    # ML Density Internals
    # =========================================================================

    @testset "Student-t log-pdf" begin
        val = MEM._student_t_logpdf(0.0, 5.0)
        @test isfinite(val)
        @test val ≈ -0.7132067771717288
        val_boundary = MEM._student_t_logpdf(1.0, 2.01)
        @test isfinite(val_boundary)
        @test val_boundary ≈ -5.333258781178699
        val_large = MEM._student_t_logpdf(0.0, 1000.0)
        normal_val = logpdf(Normal(), 0.0)
        @test abs(val_large - normal_val) < 0.1
    end

    @testset "Mixture normal log-pdf" begin
        val = MEM._mixture_normal_logpdf(0.0, 0.5, 1.0, 1.0)
        @test isfinite(val)
        @test val ≈ logpdf(Normal(), 0.0)
        val_asym = MEM._mixture_normal_logpdf(0.0, 0.8, 0.5, 1.5)
        @test isfinite(val_asym)
        @test val_asym ≈ log(0.8 * pdf(Normal(0, 0.5), 0.0) + 0.2 * pdf(Normal(0, 1.5), 0.0))
        val_low = MEM._mixture_normal_logpdf(0.0, 0.01, 0.5, 1.0)
        @test isfinite(val_low)
        @test val_low ≈ logpdf(Normal(), 0.0) atol = 0.05

        @test MEM._mixture_normal_logpdf(0.0, 0.5, 0.0, 1.0, 0.0, 1.0) ≈ logpdf(Normal(), 0.0)
        val6 = MEM._mixture_normal_logpdf(1.0, 0.3, -0.5, 0.8, 0.7, 1.2)
        @test val6 ≈ log(0.3 * pdf(Normal(-0.5, 0.8), 1.0) + 0.7 * pdf(Normal(0.7, 1.2), 1.0))
        dx_tail = MEM.ForwardDiff.derivative(
            x -> MEM._mixture_normal_logpdf(x, 0.3, -0.5, 0.8, 0.7, 1.2), 20.0)
        @test isfinite(dx_tail) && dx_tail != 0.0
    end

    @testset "Skew-normal log-pdf" begin
        val_normal = MEM._skew_normal_logpdf(0.0, 0.0)
        expected = log(2.0) + logpdf(Normal(), 0.0) + logcdf(Normal(), 0.0)
        @test val_normal ≈ expected
        val_skew = MEM._skew_normal_logpdf(1.0, 2.0)
        @test isfinite(val_skew)
        @test val_skew ≈ log(2.0) + logpdf(Normal(), 1.0) + logcdf(Normal(), 2.0)
    end

    @testset "Pearson IV log-pdf" begin
        val = MEM._pearson_iv_logpdf(0.0, 0.0, 5.0)
        @test isfinite(val)
        @test val ≈ -0.8210027579468608
        val2 = MEM._pearson_iv_logpdf(1.0, 0.5, 10.0)
        @test isfinite(val2)
        @test val2 ≈ -1.439755024852729

        for m in (2.05, 5.0, 15.9999, 16.0001, 40.0), y in (-25.0, 0.0, 25.0)
            ref = MEM._re_loggamma(m, y)
            d_val = MEM.ForwardDiff.value(
                MEM._re_loggamma(MEM.ForwardDiff.Dual(m, 1.0), MEM.ForwardDiff.Dual(y, 0.0)))
            @test abs(d_val - ref) < 1e-13
        end
        ref52 = MEM._re_loggamma(5.0, 2.0)
        @test abs(MEM.ForwardDiff.value(MEM._re_loggamma(MEM.ForwardDiff.Dual(5.0, 1.0), 2.0)) - ref52) < 1e-13
        @test abs(MEM.ForwardDiff.value(MEM._re_loggamma(5.0, MEM.ForwardDiff.Dual(2.0, 1.0))) - ref52) < 1e-13
        @test abs(MEM._re_loggamma(5.0f0, 2.0) - ref52) < 1e-6
        @test abs(MEM._re_loggamma(5, 2.0) - ref52) < 1e-13
        @test abs(MEM._re_loggamma(5, 2) - ref52) < 1e-13
        p_piv = [0.7, 0.4, 5.0]
        f_piv = v -> MEM._pearson_iv_logpdf(v[1], v[2], v[3])
        g_piv = MEM.ForwardDiff.gradient(f_piv, p_piv)
        eps_fd = 1e-6
        g_piv_fd = [(f_piv(p_piv .+ eps_fd .* Matrix(1.0I, 3, 3)[:, i]) -
                     f_piv(p_piv .- eps_fd .* Matrix(1.0I, 3, 3)[:, i])) / (2 * eps_fd) for i in 1:3]
        @test maximum(abs.(g_piv - g_piv_fd)) < 1e-6
    end

    @testset "Gaussian log-likelihood" begin
        rng = Xoshiro(7020)
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 1)
        ll = MEM._gaussian_loglik(model)
        @test isfinite(ll)
        @test ll < 0
    end

    @testset "_n_dist_params" begin
        @test MEM._n_dist_params(:student_t) == 1
        @test MEM._n_dist_params(:mixture_normal) == 2
        @test MEM._n_dist_params(:mixture_normal_asym) == 3
        @test MEM._n_dist_params(:pml) == 2
        @test MEM._n_dist_params(:skew_normal) == 1
        @test_throws ArgumentError MEM._n_dist_params(:unknown)
    end

    @testset "Pack/unpack nongaussian params roundtrip" begin
        angles = [0.1, 0.2, 0.3]
        dp = [1.0, 2.0]
        packed = MEM._pack_nongaussian_params(angles, dp)
        @test packed == [0.1, 0.2, 0.3, 1.0, 2.0]
        angles2, dp2 = MEM._unpack_nongaussian_params(packed, 3, :student_t)
        @test angles2 == angles
        @test dp2 == dp
    end

    @testset "Numerical Hessian" begin
        f(x) = dot(x, x)
        x0 = [1.0, 2.0, 3.0]
        H = MEM._numerical_hessian(f, x0)
        @test size(H) == (3, 3)
        @test norm(H - 2 * I) < 0.01

        g(x) = x[1]^2 + 2 * x[2]^2
        H2 = MEM._numerical_hessian(g, [0.0, 0.0])
        @test abs(H2[1, 1] - 2.0) < 0.01
        @test abs(H2[2, 2] - 4.0) < 0.01
        @test abs(H2[1, 2]) < 0.01
    end

    @testset "Non-Gaussian loglik branches" begin
        rng = Xoshiro(7025)
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 1)
        n = 2
        L = MEM.safe_cholesky(model.Sigma)
        n_angles = n * (n - 1) ÷ 2

        for dist in [:student_t, :mixture_normal, :mixture_normal_asym, :pml, :skew_normal]
            ndp = MEM._n_dist_params(dist) * n
            angles = zeros(n_angles)
            dp = zeros(ndp)
            ll = MEM._nongaussian_loglik(angles, dp, model.U, L, n; distribution=dist)
            @test isfinite(ll)
            @test ll < 0

            p0 = vcat([0.15], fill(0.25, ndp))
            f_ll = p -> begin
                a, d = MEM._unpack_nongaussian_params(p, n, dist)
                MEM._nongaussian_loglik(a, d, model.U, L, n; distribution=dist)
            end
            g_ad = MEM.ForwardDiff.gradient(f_ll, p0)
            h_fd = 1e-6
            g_fd = [begin
                e = zeros(length(p0)); e[i] = h_fd
                (f_ll(p0 + e) - f_ll(p0 - e)) / (2 * h_fd)
            end for i in eachindex(p0)]
            @test maximum(abs.(g_ad - g_fd)) < 1e-5
            H_ad = MEM.ForwardDiff.hessian(f_ll, p0)
            H_fd = MEM._numerical_hessian(f_ll, p0; eps_step=1e-4)
            @test maximum(abs.(H_ad - H_fd)) < 1e-3
        end
    end

    @testset "#566 Pearson IV is a genuine normalized density" begin
        for m in (3.0, 8.0)
            @test maximum(abs(MEM._pearson_iv_logpdf(x, 0.0, m) -
                              MEM._student_t_logpdf(x, 2m - 1)) for x in -6:0.5:6) < 1e-10
        end
        for (v, m) in ((2.0, 3.0), (-4.0, 5.0), (1.0, 2.2))
            ts = range(-15.0, 15.0; length=200_001)
            dt = step(ts)
            Z = m1 = m2 = 0.0
            for t in ts
                x = sinh(t)
                w = exp(MEM._pearson_iv_logpdf(x, v, m)) * cosh(t) * dt
                Z += w; m1 += x * w; m2 += x^2 * w
            end
            @test isapprox(Z, 1.0; atol=1e-6)
            @test isapprox(m1, 0.0; atol=1e-6)
            @test isapprox(m2, 1.0; atol=1e-5)
        end
        @test all(isfinite, [MEM._pearson_iv_logpdf(x, v, m)
                             for x in (-30.0, 0.0, 30.0), v in (-60.0, 0.0, 60.0),
                                 m in (2.05, 5.0, 9912.0)])
    end

    # =========================================================================
    # Heteroskedastic Internals
    # =========================================================================

    @testset "Eigendecomposition identification" begin
        rng = Xoshiro(7030)
        n = 3
        A = randn(rng, n, n)
        Sigma1 = A * A' + I
        B = randn(rng, n, n)
        Sigma2 = B * B' + I

        B0, Q, Lambda = MEM._eigendecomposition_id(Sigma1, Sigma2)
        @test size(B0) == (n, n)
        @test size(Q) == (n, n)
        @test length(Lambda) == n
        @test norm(B0 * B0' - Sigma1) / norm(Sigma1) < 0.5
    end

    @testset "Hamilton filter" begin
        rng = Xoshiro(7031)
        T_obs = 100
        n = 2
        U = randn(rng, T_obs, n)
        Sigma1 = U' * U / T_obs + I
        Sigma2 = 2 * U' * U / T_obs + I
        P = [0.9 0.1; 0.1 0.9]

        filtered, predicted, loglik = MEM._hamilton_filter(U, [Sigma1, Sigma2], P)
        @test size(filtered) == (T_obs, 2)
        @test size(predicted) == (T_obs, 2)
        @test isfinite(loglik)
        @test loglik < 0
        @test all(isapprox.(sum(filtered, dims=2), 1.0, atol=1e-6))
    end

    @testset "Hamilton smoother" begin
        rng = Xoshiro(7032)
        T_obs = 50
        n = 2
        U = randn(rng, T_obs, n)
        Sigma1 = U' * U / T_obs + I
        Sigma2 = 2 * U' * U / T_obs + I
        P = [0.9 0.1; 0.1 0.9]

        filtered, predicted, _ = MEM._hamilton_filter(U, [Sigma1, Sigma2], P)
        smoothed = MEM._hamilton_smoother(filtered, predicted, P)
        @test size(smoothed) == (T_obs, 2)
        @test all(smoothed .>= 0)
        @test all(isapprox.(sum(smoothed, dims=2), 1.0, atol=1e-4))
    end

    @testset "MS EM step" begin
        rng = Xoshiro(7033)
        T_obs = 50
        n = 2
        K = 2
        U = randn(rng, T_obs, n)
        Sigma1 = U' * U / T_obs + I
        Sigma2 = 2 * U' * U / T_obs + I
        P = [0.9 0.1; 0.1 0.9]
        filtered, predicted, _ = MEM._hamilton_filter(U, [Sigma1, Sigma2], P)
        smoothed = MEM._hamilton_smoother(filtered, predicted, P)

        Sigma_new, P_new = MEM._ms_em_step(U, smoothed, filtered, predicted, P, K)
        @test length(Sigma_new) == K
        @test all(size(S) == (n, n) for S in Sigma_new)
        for S in Sigma_new
            @test all(eigvals(Symmetric(S)) .> -1e-10)
        end
        @test all(isapprox.(sum(P_new, dims=2), 1.0, atol=1e-10))
    end

    @testset "MS regime order is increasing trace" begin
        Σq = [1.0 0.2; 0.2 1.0]
        Σl = [4.0 0.5; 0.5 5.0]
        P = [0.8 0.2; 0.3 0.7]
        sm = [0.1 0.9; 0.2 0.8; 0.15 0.85]
        Σo, Po, smo = MEM._ms_order_regimes([Σl, Σq], P, sm)
        @test tr(Σo[1]) < tr(Σo[2])
        @test Σo[1] == Σq && Σo[2] == Σl
        @test Po == [0.7 0.3; 0.2 0.8]
        @test smo == sm[:, [2, 1]]
        Σs, _, _ = MEM._ms_order_regimes([Σq, Σl], P, sm)
        @test Σs[1] === Σq
    end

    @testset "GARCH(1,1) filter" begin
        rng = Xoshiro(7034)
        eps_sq = abs2.(randn(rng, 100))
        h = MEM._garch11_filter(0.01, 0.05, 0.9, eps_sq)
        @test length(h) == 100
        @test all(h .> 0)
        @test h[1] ≈ 0.01 / max(1.0 - 0.05 - 0.9, eps())
    end

    @testset "GARCH(1,1) loglik" begin
        rng = Xoshiro(7035)
        eps_sq = abs2.(randn(rng, 100))
        params = [log(0.01), -2.0, 0.0]
        ll = MEM._garch11_loglik(params, eps_sq)
        @test isfinite(ll)

        # Smooth strictly-stationary parameterization maps extreme inputs into α + β < 0.995
        params_ext = [log(0.01), 5.0, 5.0]
        om_e, al_e, be_e = MEM._garch_unpack_shock(params_ext)
        @test om_e > 0 && al_e > 0 && be_e > 0 && (al_e + be_e) < 0.995
        ll_ext = MEM._garch11_loglik(params_ext, eps_sq)
        @test isfinite(ll_ext)
    end

    @testset "Estimate GARCH(1,1)" begin
        rng = Xoshiro(7036)
        eps_sq = abs2.(randn(rng, 200))
        omega, alpha, beta, h_est = MEM._estimate_garch11(eps_sq)
        @test omega > 0
        @test alpha >= 0
        @test beta >= 0
        @test length(h_est) == 200
        @test all(h_est .> 0)
    end

    @testset "Logistic transition" begin
        @test MEM._logistic_transition(0.0, 1.0, 0.0) ≈ 0.5
        @test MEM._logistic_transition(10.0, 1.0, 0.0) > 0.99
        @test MEM._logistic_transition(-10.0, 1.0, 0.0) < 0.01
        @test MEM._logistic_transition(0.01, 100.0, 0.0) > 0.5
        @test MEM._logistic_transition(-0.01, 100.0, 0.0) < 0.5
    end

    # =========================================================================
    # Tests Internals & Procrustes Greedy Matching (n > 5)
    # =========================================================================

    @testset "Permutations" begin
        p1 = MEM._permutations(1)
        @test p1 == [[1]]
        p2 = MEM._permutations(2)
        @test length(p2) == 2
        @test Set(p2) == Set([[1, 2], [2, 1]])
        p3 = MEM._permutations(3)
        @test length(p3) == 6
    end

    @testset "Procrustes distance & greedy matching (n > 5)" begin
        B = [1.0 0.0; 0.0 1.0]
        @test MEM._procrustes_distance(B, B) ≈ 0.0 atol = 1e-10
        @test MEM._procrustes_distance(B, [1.0 0.0; 0.0 -1.0]) ≈ 0.0 atol = 1e-10

        rng = Xoshiro(9070)
        # 6x6 greedy matching
        B6_1 = randn(rng, 6, 6)
        B6_2 = randn(rng, 6, 6)
        d6 = MEM._procrustes_distance(B6_1, B6_2)
        @test d6 >= 0 && isfinite(d6)

        # 7x7 identity
        B7 = Matrix{Float64}(I, 7, 7)
        d7 = MEM._procrustes_distance(B7, B7)
        @test d7 >= 0 && d7 < 1e-10

        # 8x8 signed permutation
        B8 = randn(rng, 8, 8)
        perm8 = [2, 1, 4, 3, 6, 5, 8, 7]
        signs8 = [1, -1, 1, -1, 1, -1, 1, -1]
        B8_perm = B8[:, perm8] .* signs8'
        d8 = MEM._procrustes_distance(B8, B8_perm)
        @test d8 >= 0 && isfinite(d8)

        # 10x10 orthonormal + 1% perturbation
        B10_1 = Matrix(qr(randn(rng, 10, 10)).Q)
        B10_2 = B10_1 + 0.01 * randn(rng, 10, 10)
        d10 = MEM._procrustes_distance(B10_1, B10_2)
        @test 0 <= d10 < 1.0
    end

    @testset "Cross-correlation test" begin
        rng = Xoshiro(7040)
        shocks = randn(rng, 100, 3)
        stat, pval, df = MEM._cross_correlation_test(shocks, 5)
        @test stat >= 0
        @test 0 <= pval <= 1
        # M-4: symmetric lead-lag cross-correlations (±1..±lags, excluding lag 0)
        @test df == 3 * (3 - 1) ÷ 2 * 2 * 5
    end

    @testset "dCov independence test" begin
        rng = Xoshiro(7041)
        shocks = randn(rng, 50, 2)
        stat, pval = MEM._dcov_independence_test(shocks)
        @test stat >= 0
        @test 0 <= pval <= 1
    end

    @testset "T090 SUB-2: buffered dcov/HSIC == allocating formulas" begin
        rng = Xoshiro(19002)
        n = 40
        x = randn(rng, n)
        y = x .^ 2 .+ 0.3 .* randn(rng, n)

        A = [abs(x[i] - x[j]) for i in 1:n, j in 1:n]
        B = [abs(y[i] - y[j]) for i in 1:n, j in 1:n]
        A_row = mean(A, dims=2); A_col = mean(A, dims=1); A_grand = mean(A)
        B_row = mean(B, dims=2); B_col = mean(B, dims=1); B_grand = mean(B)
        for i in 1:n, j in 1:n
            A[i, j] = A[i, j] - A_row[i] - A_col[j] + A_grand
            B[i, j] = B[i, j] - B_row[i] - B_col[j] + B_grand
        end
        dcov_ref = max(sum(A .* B) / n^2, 0.0)
        @test MEM._distance_covariance(x, y) == dcov_ref

        s2 = 2 * 1.0^2
        K = [exp(-(x[i] - x[j])^2 / s2) for i in 1:n, j in 1:n]
        L = [exp(-(y[i] - y[j])^2 / s2) for i in 1:n, j in 1:n]
        H = I - ones(n, n) / n
        Kc = H * K * H
        Lc = H * L * H
        hsic_ref = tr(Kc * Lc) / (n - 1)^2
        @test MEM._hsic_statistic(x, y; sigma=1.0) == hsic_ref

        Z = randn(rng, 60, 2)
        angles = [0.3]
        @test MEM._dcov_objective(angles, Z, 2) ==
              MEM._dcov_objective(angles, Z, 2,
                                  [Matrix{Float64}(undef, 60, 60) for _ in 1:3]...)
        Hbuf = I - ones(60, 60) / 60
        bufs = ntuple(_ -> Matrix{Float64}(undef, 60, 60), 6)
        @test MEM._hsic_objective(angles, Z, 2; sigma=1.0) ==
              MEM._hsic_objective(angles, Z, 2, bufs..., Hbuf; sigma=1.0)
    end

    @testset "SID-22 Holm adjustment and shock helpers" begin
        p = [0.01, 0.04, 0.03]
        h = MEM._holm_adjust(p)
        @test h[1] ≈ 0.03
        @test h[3] ≈ 0.06
        @test h[2] ≈ 0.06
        @test all(0 .<= h .<= 1)

        B = [1.0 0.25; 0.4 1.2]
        perm, signs = MEM._match_columns(B, B)
        @test perm == [1, 2]
        @test all(==(1), signs)

        shocks = randn(Xoshiro(75190), 40, 2)
        dummy = ICASVARResult{Float64}(B, Matrix{Float64}(I, 2, 2),
                                       Matrix{Float64}(I, 2, 2), shocks,
                                       :fastica, true, 1, 0.0)
        @test MEM._result_shocks(dummy) == shocks
        @test MEM._result_method(dummy) == :fastica

        B0 = [1.0 0.2; 0.3 1.1]
        se = [0.1 0.05; 0.08 0.12]
        mask = BitMatrix([false true; true false])
        V = zeros(4, 4)
        for j in 1:2, i in 1:2
            V[i + (j - 1) * 2, i + (j - 1) * 2] = se[i, j]^2
        end
        w_diag = MEM._wald_B0_zeros(B0, se, mask)
        w_rvr = MEM._wald_B0_zeros(B0, se, mask; vcov_B=V)
        @test w_diag.approximation == :independence
        @test w_rvr.approximation == :rvr
        @test w_rvr.statistic ≈ w_diag.statistic atol=1e-10
        V2 = copy(V)
        i12 = 1 + 1 * 2
        i21 = 2 + 0 * 2
        V2[i12, i21] = V2[i21, i12] = 0.3 * se[1, 2] * se[2, 1]
        w_c = MEM._wald_B0_zeros(B0, se, mask; vcov_B=V2)
        @test w_c.approximation == :rvr
        @test !isapprox(w_c.statistic, w_diag.statistic; rtol=1e-3)
    end

    @testset "LowerTriangular backing store (Julia 1.13)" begin
        rng = Xoshiro(113115)
        U = randn(rng, 50, 2)
        S = Symmetric(cov(U) + 0.1 * I)
        Lm = MEM.safe_cholesky(Matrix(S))
        La = LowerTriangular(Matrix(Matrix(Lm)')')
        @test La isa LowerTriangular{Float64,Adjoint{Float64,Matrix{Float64}}}
        ll_m = MEM._nongaussian_loglik([0.3], [1.0, 1.0], U, Lm, 2; distribution=:student_t)
        ll_a = MEM._nongaussian_loglik([0.3], [1.0, 1.0], U, La, 2; distribution=:student_t)
        @test isfinite(ll_m) && ll_a ≈ ll_m
    end

end
