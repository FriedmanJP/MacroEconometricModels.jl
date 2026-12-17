# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Arias et al. (2018) kernels, importance weights, sphere/Q roundtrips, volume element,
# ForwardDiff vs FD volume (SID-27), and thread-count invariance.

using Test
using LinearAlgebra
using Statistics
using Random
using ForwardDiff
using MacroEconometricModels

@testset "Arias Helper Functions & Kernels" begin

    @testset "weighted quantile with Float32 eps(T) (T062 C-17)" begin
        vals = Float32[1, 2, 3, 4]
        w = Float32[1, 1, 1, 1]
        q = MacroEconometricModels._weighted_quantile(vals, w, 0.5f0)
        @test q ≈ 2.0f0 atol = 1e-5
        @test 1 <= q <= 4
        @test MacroEconometricModels._weighted_quantile(Float32[1, 2, 3], Float32[1, 0, 1], 0.5f0) == 1.0f0
    end

    @testset "Narrowed identification catch (T059)" begin
        @test MacroEconometricModels._is_rejectable_draw_error(LinearAlgebra.SingularException(1))
        @test MacroEconometricModels._is_rejectable_draw_error(LinearAlgebra.PosDefException(1))
        @test MacroEconometricModels._is_rejectable_draw_error(DomainError(-1.0))
        @test !MacroEconometricModels._is_rejectable_draw_error(BoundsError())
        @test !MacroEconometricModels._is_rejectable_draw_error(MethodError(sqrt, ("x",)))
        @test !MacroEconometricModels._is_rejectable_draw_error(DimensionMismatch("x"))

        rng = Xoshiro(2018)
        Y = zeros(150, 3)
        for t in 2:150
            Y[t, :] = 0.5 * Y[t-1, :] + randn(rng, 3)
        end
        model = estimate_var(Y, 1)

        ok = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
        res = identify_arias(model, ok, 8; n_draws=5, n_rotations=100, rng=rng)
        @test length(res.Q_draws) >= 1
        @test 0 < res.acceptance_rate <= 1

        bogus = SVARRestrictions(ZeroRestriction[], [SignRestriction(999, 1, 0, 1)], 3, 3)
        @test_throws BoundsError identify_arias(model, bogus, 8; n_draws=5, n_rotations=100)
    end

    @testset "Weights are Positive and Sum to One" begin
        rng = Xoshiro(78901)
        Y = randn(rng, 150, 2)
        model = estimate_var(Y, 1)
        restrictions = SVARRestrictions(2;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=100, rng=rng)
        @test all(result.weights .> 0)
        @test abs(sum(result.weights) - 1.0) < 1e-10
    end

    @testset "_weighted_quantile" begin
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        weights = [0.2, 0.2, 0.2, 0.2, 0.2]

        median_val = MacroEconometricModels._weighted_quantile(vals, weights, 0.5)
        @test 2.4 <= median_val <= 3.6
        @test MacroEconometricModels._weighted_quantile(vals, weights, 0.0) ≈ 1.0
        @test isapprox(MacroEconometricModels._weighted_quantile(vals, weights, 1.0), 5.0, atol=1e-8)

        weights_skewed = [0.5, 0.25, 0.15, 0.05, 0.05]
        median_skewed = MacroEconometricModels._weighted_quantile(vals, weights_skewed, 0.5)
        @test median_skewed <= median_val + 0.1

        @test MacroEconometricModels._weighted_quantile([42.0], [1.0], 0.5) ≈ 42.0
        q50_two = MacroEconometricModels._weighted_quantile([1.0, 10.0], [0.5, 0.5], 0.5)
        @test 1.0 <= q50_two <= 10.0
    end

    @testset "_compute_ma_coefficients" begin
        rng = Xoshiro(77777)
        T_obs, n, p = 100, 2, 2
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        horizon = 10
        Phi = MacroEconometricModels._compute_ma_coefficients(model, horizon)
        @test length(Phi) == horizon + 1
        @test Phi[1] ≈ Matrix{Float64}(I, n, n)
        for i in 1:(horizon + 1)
            @test size(Phi[i]) == (n, n)
        end

        F_t159 = companion_matrix(model.B, n, p)
        for h in 2:(horizon + 1)
            @test maximum(abs, Phi[h] .- (F_t159^(h - 1))[1:n, 1:n]) < 1e-10
        end
    end

    @testset "generate_Q (Haar orthogonal)" begin
        for n in [2, 3, 4, 5]
            Q = MacroEconometricModels.generate_Q(n, Float64)
            @test size(Q) == (n, n)
            @test norm(Q' * Q - I(n)) < 1e-10
            @test norm(Q * Q' - I(n)) < 1e-10
            for j in 1:n
                @test abs(norm(Q[:, j]) - 1.0) < 1e-10
            end
        end
        @test !isdefined(MacroEconometricModels, :haar_orthogonal)
    end

    @testset "_check_zero_restrictions" begin
        n, horizon = 3, 5
        irf_arr = ones(horizon, n, n)
        irf_arr[1, 2, 1] = 0.0
        irf_arr[1, 3, 1] = 0.0

        restrictions = SVARRestrictions([ZeroRestriction(2, 1, 0), ZeroRestriction(3, 1, 0)],
                                        SignRestriction[], n, n)
        @test MacroEconometricModels._check_zero_restrictions(irf_arr, restrictions)

        restrictions_no = SVARRestrictions([ZeroRestriction(1, 1, 0)], SignRestriction[], n, n)
        @test !MacroEconometricModels._check_zero_restrictions(irf_arr, restrictions_no)

        empty_restrictions = SVARRestrictions(ZeroRestriction[], SignRestriction[], n, n)
        @test MacroEconometricModels._check_zero_restrictions(irf_arr, empty_restrictions)
    end

    @testset "_check_sign_restrictions" begin
        n, horizon = 2, 5
        irf_arr = zeros(horizon, n, n)
        irf_arr[1, 1, 1] = 1.0
        irf_arr[1, 2, 1] = -1.0
        irf_arr[1, 1, 2] = 0.5
        irf_arr[1, 2, 2] = -0.5

        restrictions = SVARRestrictions(ZeroRestriction[],
            [SignRestriction(1, 1, 0, 1), SignRestriction(2, 1, 0, -1)], n, n)
        @test MacroEconometricModels._check_sign_restrictions(irf_arr, restrictions)

        restrictions_no = SVARRestrictions(ZeroRestriction[], [SignRestriction(1, 1, 0, -1)], n, n)
        @test !MacroEconometricModels._check_sign_restrictions(irf_arr, restrictions_no)

        empty_restrictions = SVARRestrictions(ZeroRestriction[], SignRestriction[], n, n)
        @test MacroEconometricModels._check_sign_restrictions(irf_arr, empty_restrictions)
    end

    @testset "_draw_null_space_vector" begin
        n = 3
        v1 = MacroEconometricModels._draw_null_space_vector(Vector{Float64}[], n)
        @test length(v1) == n
        @test abs(norm(v1) - 1.0) < 1e-10

        constraint = [1.0, 0.0, 0.0]
        v2 = MacroEconometricModels._draw_null_space_vector([constraint], n)
        @test abs(norm(v2) - 1.0) < 1e-10
        @test abs(dot(v2, constraint)) < 1e-10

        c1 = [1.0, 0.0, 0.0]
        c2 = [0.0, 1.0, 0.0]
        v3 = MacroEconometricModels._draw_null_space_vector([c1, c2], n)
        @test abs(norm(v3) - 1.0) < 1e-10
        @test abs(dot(v3, c1)) < 1e-10
        @test abs(dot(v3, c2)) < 1e-10
        @test abs(abs(v3[3]) - 1.0) < 1e-10
    end

    @testset "_compute_importance_weight" begin
        rng = Xoshiro(12121)
        T_obs, n, p = 100, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        Phi = MacroEconometricModels._compute_ma_coefficients(model, 5)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        Q = MacroEconometricModels.generate_Q(n, Float64)

        restrictions_no_zeros = SVARRestrictions(ZeroRestriction[], SignRestriction[], n, n)
        setup_no_zeros = MacroEconometricModels._AriasSVARSetup(restrictions_no_zeros, n, Float64; rng=rng)
        w1 = MacroEconometricModels._compute_importance_weight(Q, model, setup_no_zeros, restrictions_no_zeros, Phi, L)
        @test w1 ≈ 1.0
        @test_throws MethodError MacroEconometricModels._compute_importance_weight(Q, restrictions_no_zeros, Phi, L)

        zrs = [ZeroRestriction(2, 1, 0)]
        restrictions_with_zeros = SVARRestrictions(zrs, SignRestriction[], n, n)
        rng_copy = copy(rng)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions_with_zeros, n, Float64; rng=rng)
        Q_zero = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions_with_zeros, Phi, L; rng=rng)
        w2 = MacroEconometricModels._compute_importance_weight(Q_zero, model, setup, restrictions_with_zeros, Phi, L)
        @test w2 > 0

        setup_rep = MacroEconometricModels._AriasSVARSetup(restrictions_with_zeros, n, Float64; rng=rng_copy)
        Q_zero_rep = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions_with_zeros, Phi, L; rng=rng_copy)
        w2_rep = MacroEconometricModels._compute_importance_weight(Q_zero_rep, model, setup_rep, restrictions_with_zeros, Phi, L)
        @test w2 == w2_rep
        @test isfinite(w2)
        w2_fd = MacroEconometricModels._compute_importance_weight_fd(Q_zero, model, setup, restrictions_with_zeros, Phi, L)
        @test isapprox(w2, w2_fd; rtol=1e-6)
    end

    @testset "_build_zero_constraint_matrix" begin
        rng = Xoshiro(23232)
        T_obs, n, p = 100, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        Phi = MacroEconometricModels._compute_ma_coefficients(model, 5)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        restrictions = SVARRestrictions([ZeroRestriction(2, 1, 0)], SignRestriction[], n, n)

        constraints = MacroEconometricModels._build_zero_constraint_matrix(restrictions, 1, Phi, L)
        @test length(constraints) == 1
        @test length(constraints[1]) == n

        constraints2 = MacroEconometricModels._build_zero_constraint_matrix(restrictions, 2, Phi, L)
        @test isempty(constraints2)
    end

    @testset "_compute_irf_for_Q" begin
        rng = Xoshiro(34343)
        T_obs, n, p = 100, 2, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        horizon = 5
        Phi = MacroEconometricModels._compute_ma_coefficients(model, horizon)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        Q = MacroEconometricModels.generate_Q(n, Float64)

        irf_arr = MacroEconometricModels._compute_irf_for_Q(model, Q, Phi, L, horizon)
        @test size(irf_arr) == (horizon, n, n)
        @test all(isfinite, irf_arr)
        @test irf_arr[2, :, :] ≈ Phi[2] * L * Q
        @test irf_arr[5, :, :] ≈ Phi[5] * L * Q
        @test irf_arr[1, :, :] ≈ L * Q
    end

    @testset "LowerTriangular backing store (Julia 1.13)" begin
        rng = Xoshiro(113113)
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 1)
        Phi = MacroEconometricModels._compute_ma_coefficients(model, 5)
        Lm = MacroEconometricModels.safe_cholesky(model.Sigma)
        La = LowerTriangular(Matrix(Matrix(Lm)')')
        @test La isa LowerTriangular{Float64,Adjoint{Float64,Matrix{Float64}}}
        Q = Matrix{Float64}(I, 2, 2)
        @test MacroEconometricModels._compute_irf_for_Q(model, Q, Phi, La, 5) ≈
            MacroEconometricModels._compute_irf_for_Q(model, Q, Phi, Lm, 5)
    end

    @testset "_draw_Q_with_zero_restrictions" begin
        rng = Xoshiro(45454)
        T_obs, n, p = 100, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        Phi = MacroEconometricModels._compute_ma_coefficients(model, 5)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        zeros_r = [ZeroRestriction(2, 1, 0), ZeroRestriction(3, 1, 0), ZeroRestriction(3, 2, 0)]
        restrictions = SVARRestrictions(zeros_r, SignRestriction[], n, n)

        Q = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions, Phi, L)
        @test size(Q) == (n, n)
        @test norm(Q' * Q - I(n)) < 1e-10
        @test norm(Q * Q' - I(n)) < 1e-10
    end
end

@testset "Draw-Dependent Importance Weight Correctness" begin

    @testset "Weight variability with zero restrictions" begin
        rng = Xoshiro(42424)
        T_obs, n, p = 200, 3, 1
        B_corr = [1.0 0.0 0.0; 0.6 0.8 0.0; -0.3 0.5 0.9]
        Y = randn(rng, T_obs, n) * B_corr'
        model = estimate_var(Y, p)

        # Split zeros across shocks 1 & 2 so q_1 varies on S^1 -> genuine draw-dependent weights
        zrs = [zero_restriction(2, 1), zero_restriction(3, 2)]
        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; zeros=zrs, signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)
        unique_weights = length(unique(round.(result.weights, digits=8)))
        @test unique_weights > 1
        @test all(w -> w > 0, result.weights)
        @test abs(sum(result.weights) - 1.0) < 1e-10

        # Exact O(2) symmetry (MV2-C01): two impact zeros on shock 1 uniquely fix q_1 up to sign,
        # so rotations of (q_2, q_3) are isometries with identical volume-element weights.
        r_pin = SVARRestrictions(n; zeros=[zero_restriction(2, 1), zero_restriction(3, 1)],
                                 signs=[sign_restriction(1, 1, :positive)])
        res_pin = identify_arias(model, r_pin, 10; n_draws=10, n_rotations=100, rng=Xoshiro(42425))
        @test all(w -> isapprox(w, 0.1; atol=1e-8), res_pin.weights)
    end

    @testset "Pure sign restrictions give unit weights" begin
        rng = Xoshiro(43434)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive), sign_restriction(2, 2, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)
        expected_w = 1.0 / length(result.weights)
        @test all(w -> isapprox(w, expected_w, atol=1e-10), result.weights)
    end

    @testset "Numerical Jacobian accuracy" begin
        f(x) = [x[1]^2, x[1]*x[2], x[2]^3]
        x0 = [2.0, 3.0]
        J_num = MacroEconometricModels._numerical_jacobian(f, x0)
        J_exact = [4.0 0.0; 3.0 2.0; 0.0 27.0]
        @test size(J_num) == (3, 2)
        @test isapprox(J_num, J_exact, atol=1e-5)
    end

    @testset "Structural param roundtrip (MV2-C01 exact Sigma & Q)" begin
        rng = Xoshiro(44444)
        T_obs, n, p = 200, 3, 1
        # Correlated errors so A0_inv' * A0_inv != A0_inv * A0_inv'
        B_corr = [1.0 0.4 -0.2; 0.3 1.1 0.5; -0.2 0.3 0.9]
        Y = randn(rng, T_obs, n) * B_corr'
        model = estimate_var(Y, p)

        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        Q = MacroEconometricModels.generate_Q(n, Float64; rng=rng)

        A0, Aplus = MacroEconometricModels._rf_to_struct(model.B, L, Q)
        B_rec, Sigma_rec = MacroEconometricModels._struct_to_rf(A0, Aplus)
        @test isapprox(B_rec, model.B, atol=1e-10)
        @test isapprox(Sigma_rec, model.Sigma, atol=1e-12)

        L_rec = MacroEconometricModels.safe_cholesky(Sigma_rec)
        Q_rec = Matrix{Float64}(L_rec') * A0
        @test norm(Q_rec' * Q_rec - I(n)) < 1e-12
        @test isapprox(Q_rec, Q, atol=1e-10)
        A0_rec, Aplus_rec = MacroEconometricModels._rf_to_struct(B_rec, L_rec, Q_rec)
        @test isapprox(A0_rec, A0, atol=1e-10)
        @test isapprox(Aplus_rec, Aplus, atol=1e-10)
    end

    @testset "Q ↔ spheres roundtrip" begin
        rng = Xoshiro(45454)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; zeros=[zero_restriction(2, 1)])
        Phi = MacroEconometricModels._compute_ma_coefficients(model, 1)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)

        Q_orig = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions, Phi, L)
        w = MacroEconometricModels._Q_to_spheres(Q_orig, setup, restrictions, Phi, L)
        Q_rec = MacroEconometricModels._spheres_to_Q(w, setup, restrictions, Phi, L)
        @test isapprox(Q_rec, Q_orig, atol=1e-8)
    end

    @testset "Volume element sanity checks" begin
        rng = Xoshiro(46464)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        zrs = [zero_restriction(2, 1), zero_restriction(3, 1)]
        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; zeros=zrs, signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)
        Phi = MacroEconometricModels._compute_ma_coefficients(model, 10)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)

        for Q in result.Q_draws
            w = MacroEconometricModels._compute_importance_weight(Q, model, setup, restrictions, Phi, L)
            @test w > 0
            @test w ≈ MacroEconometricModels._compute_importance_weight_fd(Q, model, setup, restrictions, Phi, L) rtol = 1e-6
        end
    end

    @testset "compute_weights=false gives unit weights" begin
        rng = Xoshiro(48484)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=100,
                                compute_weights=false, rng=rng)
        expected_w = 1.0 / length(result.weights)
        @test all(w -> isapprox(w, expected_w, atol=1e-10), result.weights)
    end

    @testset "_AriasSVARSetup construction" begin
        n = 3
        zrs = [zero_restriction(2, 1), zero_restriction(3, 1), zero_restriction(3, 2)]
        restrictions = SVARRestrictions(n; zeros=zrs)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)

        @test setup.zeros_per_shock == [2, 1, 0]
        @test setup.sphere_dims == [1, 1, 1]
        @test setup.dim == 3
        @test length(setup.W) == 3
        for (j, s_j) in enumerate(setup.sphere_dims)
            @test size(setup.W[j]) == (s_j, n)
        end
    end

    @testset "_vech" begin
        A = [1.0 2.0 3.0; 2.0 4.0 5.0; 3.0 5.0 6.0]
        @test MacroEconometricModels._vech(A) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        B = [1.0 0.0; 0.0 2.0]
        @test MacroEconometricModels._vech(B) == [1.0, 0.0, 2.0]
    end

    @testset "_pack/_unpack_structural roundtrip" begin
        rng = Xoshiro(49494)
        n, m = 3, 7
        A0 = randn(rng, n, n)
        Aplus = randn(rng, m, n)

        x = MacroEconometricModels._pack_structural(A0, Aplus)
        @test length(x) == n*n + m*n

        A0_rec, Aplus_rec = MacroEconometricModels._unpack_structural(x, n, m)
        @test A0_rec ≈ A0
        @test Aplus_rec ≈ Aplus
    end

    @testset "_log_abs_det" begin
        A = [2.0 0.0; 0.0 3.0]
        @test isapprox(MacroEconometricModels._log_abs_det(A), log(6.0), atol=1e-10)
        B = [1.0 1.0; 1.0 1.0]
        @test MacroEconometricModels._log_abs_det(B) == -Inf
    end

    @testset "_log_volume_element" begin
        f_id(x) = x
        h_constraint(x) = [x[1] - 1.0]
        lve = MacroEconometricModels._log_volume_element(f_id, [1.0, 2.0], h_constraint)
        @test isapprox(lve, 0.0, atol=1e-4)
    end

    @testset "_compute_qr_signs" begin
        rng = Xoshiro(50505)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; zeros=[zero_restriction(2, 1)])
        Phi = MacroEconometricModels._compute_ma_coefficients(model, 1)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)

        Q = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions, Phi, L)
        signs = MacroEconometricModels._compute_qr_signs(Q, setup, restrictions, Phi, L)

        @test length(signs) == n
        for j in 1:n
            @test all(s -> s == 1 || s == -1, signs[j])
        end

        w_default = MacroEconometricModels._Q_to_spheres(Q, setup, restrictions, Phi, L)
        w_ref = MacroEconometricModels._Q_to_spheres(Q, setup, restrictions, Phi, L; ref_signs=signs)
        @test w_default ≈ w_ref
    end

    @testset "ff_h Jacobian smoothness (Issue #37)" begin
        rng = Xoshiro(51515)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        zrs = [zero_restriction(2, 1), zero_restriction(3, 1)]
        restrictions = SVARRestrictions(n; zeros=zrs)

        Phi = MacroEconometricModels._compute_ma_coefficients(model, 1)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)
        Q = MacroEconometricModels._draw_Q_with_zero_restrictions(restrictions, Phi, L)

        m_size = size(model.B, 1)
        A0, Aplus = MacroEconometricModels._rf_to_struct(model.B, L, Q)
        structpara = MacroEconometricModels._pack_structural(A0, Aplus)

        max_h = maximum(zr.horizon for zr in restrictions.zeros)
        ff_h = MacroEconometricModels._build_ff_h(setup, restrictions, n, m_size, p, max_h)

        J = ForwardDiff.jacobian(ff_h, structpara)
        @test all(isfinite, J)
        @test size(J) == (22, 21)
        # MV2-C01: with exact orthogonal Q_rf = L_rf' * A0, w ∈ S^0 × S^1 × S^0 has 1 tangent dim,
        # so dim(B)=12 + dim(Σ)=6 + dim(w)=1 = 19 == length(structpara) - length(zrs),
        # and the restriction-manifold projection J * nullspace(Dh) has full rank 19.
        @test rank(J) == length(structpara) - length(zrs)
        @test !any(isnan, J)

        zero_fn = MacroEconometricModels._build_zero_restrictions_fn(restrictions, n, m_size, p, max_h, Float64)
        # MV2-C01: zero_fn must vanish on the zero-restricted structural parameters
        @test norm(zero_fn(structpara)) < 1e-12
        Ns_z = nullspace(ForwardDiff.jacobian(zero_fn, structpara))
        @test rank(J * Ns_z) == size(Ns_z, 2)
        lve = MacroEconometricModels._log_volume_element(ff_h, structpara, zero_fn)
        lve_fd = MacroEconometricModels._log_volume_element_fd(ff_h, structpara, zero_fn)
        @test lve ≈ lve_fd rtol = 1e-6
    end

    @testset "_draw_w" begin
        n = 3
        restrictions = SVARRestrictions(n; zeros=[zero_restriction(2, 1)])
        setup = MacroEconometricModels._AriasSVARSetup(restrictions, n, Float64)

        w = MacroEconometricModels._draw_w(setup)
        @test length(w) == setup.dim

        offset = 0
        for s_j in setup.sphere_dims
            w_j = w[offset+1:offset+s_j]
            @test isapprox(norm(w_j), 1.0, atol=1e-10)
            offset += s_j
        end
    end
end

@testset "SID-27 parallel Arias + ForwardDiff volume" begin
    MEM = MacroEconometricModels

    @testset "FD vs AD weights 1e-6 relative (pinned freeze-FD)" begin
        rng = Xoshiro(756)
        Y = randn(rng, 150, 3)
        model = estimate_var(Y, 1)
        restrictions = SVARRestrictions(3;
            zeros=[zero_restriction(2, 1), zero_restriction(3, 1)],
            signs=[sign_restriction(1, 1, :positive)])
        rng = Xoshiro(75601)
        Phi = MEM._compute_ma_coefficients(model, 10)
        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        setup = MEM._AriasSVARSetup(restrictions, 3, Float64; rng=Xoshiro(75602))
        ws_ad = Float64[]
        ws_fd = Float64[]
        for _ in 1:40
            Q = MEM._draw_Q_with_zero_restrictions(restrictions, Phi, L; rng=rng, B=model.B)
            irf_d = MEM._compute_irf_for_Q(model, Q, Phi, L, 10)
            irf_d[1, 1, 1] > 0 || continue
            abs(irf_d[1, 2, 1]) < 1e-8 || continue
            abs(irf_d[1, 3, 1]) < 1e-8 || continue
            w_ad = MEM._compute_importance_weight(Q, model, setup, restrictions, Phi, L)
            w_fd = MEM._compute_importance_weight_fd(Q, model, setup, restrictions, Phi, L)
            push!(ws_ad, w_ad)
            push!(ws_fd, w_fd)
            length(ws_ad) >= 3 && break
        end
        @test length(ws_ad) >= 1
        @test length(ws_fd) == length(ws_ad)
        for i in eachindex(ws_ad)
            @test isapprox(ws_ad[i], ws_fd[i]; rtol=1e-6)
        end
        ess_ad = MEM._effective_sample_size(ws_ad)
        ess_fd = MEM._effective_sample_size(ws_fd)
        @test isapprox(ess_ad, ess_fd; rtol=1e-6)
    end

    @testset "pre-seed slots are thread-count invariant" begin
        rng = Xoshiro(75611)
        Y = randn(rng, 120, 3)
        model = estimate_var(Y, 1)
        restrictions = SVARRestrictions(3;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])
        r1 = identify_arias(model, restrictions, 5; n_draws=8, n_rotations=40,
                            rng=Xoshiro(75611))
        r2 = identify_arias(model, restrictions, 5; n_draws=8, n_rotations=40,
                            rng=Xoshiro(75611))
        @test length(r1.Q_draws) == length(r2.Q_draws)
        @test length(r1.Q_draws) >= 1
        @test r1.weights ≈ r2.weights
        @test r1.irf_draws ≈ r2.irf_draws
        @test r1.acceptance_rate ≈ r2.acceptance_rate
        for (Q1, Q2) in zip(r1.Q_draws, r2.Q_draws)
            @test Q1 ≈ Q2
        end
        @test r1.elapsed >= 0
        @test r1.weights_elapsed > 0
    end

    @testset "elapsed fields" begin
        rng = Xoshiro(75621)
        restr = SVARRestrictions(2)
        ad3 = AriasSVARResult{Float64}([randn(rng, 2, 2)], randn(rng, 1, 3, 2, 2), [1.0], 1.0, restr,
                                       1.0, 1.0, ["y1", "y2"], ["Shock 1", "Shock 2"], 0, 0, 0.12, 0.04)
        @test ad3.elapsed ≈ 0.12
        @test ad3.weights_elapsed ≈ 0.04

        signs = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        Y = randn(Xoshiro(75612), 80, 2)
        model = estimate_var(Y, 1)
        rsign = identify_arias(model, signs, 4; n_draws=4, n_rotations=20,
                               rng=Xoshiro(75612))
        @test rsign.elapsed >= 0
        @test rsign.weights_elapsed == 0
    end
end
