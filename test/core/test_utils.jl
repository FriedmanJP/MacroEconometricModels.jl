# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random
using ForwardDiff

@testset "Utility Functions" begin
    rng = Xoshiro(12345)  # DGP-02: explicit rng

    # ==========================================================================
    # Input Validation Tests
    # ==========================================================================

    @testset "VAR Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test MacroEconometricModels.validate_var_inputs(100, 3, 2) == false

        # Invalid lag order (p < 1)
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(100, 3, 0)
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(100, 3, -1)

        # Not enough observations
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(5, 3, 10)
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(3, 3, 2)

        # Invalid number of variables
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(100, 0, 2)
        @test_throws ArgumentError MacroEconometricModels.validate_var_inputs(100, -1, 2)

        # Edge case: minimum valid
        @test MacroEconometricModels.validate_var_inputs(4, 1, 2; min_obs_factor=1) == false
    end

    @testset "Factor Model Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test MacroEconometricModels.validate_factor_inputs(100, 50, 5) == false

        # Invalid r (too small)
        @test_throws ArgumentError MacroEconometricModels.validate_factor_inputs(100, 50, 0)

        # Invalid r (too large)
        @test_throws ArgumentError MacroEconometricModels.validate_factor_inputs(100, 50, 60)
        @test_throws ArgumentError MacroEconometricModels.validate_factor_inputs(50, 100, 60)

        # Edge case: r = min(T, N)
        @test MacroEconometricModels.validate_factor_inputs(100, 50, 50) == false
    end

    @testset "Dynamic Factor Model Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test MacroEconometricModels.validate_dynamic_factor_inputs(100, 50, 5, 2) == false

        # Invalid p (too small)
        @test_throws ArgumentError MacroEconometricModels.validate_dynamic_factor_inputs(100, 50, 5, 0)

        # Invalid p (too large relative to T - r)
        @test_throws ArgumentError MacroEconometricModels.validate_dynamic_factor_inputs(20, 50, 5, 15)
    end

    @testset "Generic Validators" begin
        # validate_positive - returns false when valid (short-circuit && with false condition)
        @test MacroEconometricModels.validate_positive(1.0, "test") == false
        @test MacroEconometricModels.validate_positive(0.001, "test") == false
        @test_throws ArgumentError MacroEconometricModels.validate_positive(0.0, "test")
        @test_throws ArgumentError MacroEconometricModels.validate_positive(-1.0, "test")

        # validate_in_range - returns false when valid
        @test MacroEconometricModels.validate_in_range(0.5, "test", 0.0, 1.0) == false
        @test MacroEconometricModels.validate_in_range(0.0, "test", 0.0, 1.0) == false
        @test MacroEconometricModels.validate_in_range(1.0, "test", 0.0, 1.0) == false
        @test_throws ArgumentError MacroEconometricModels.validate_in_range(-0.1, "test", 0.0, 1.0)
        @test_throws ArgumentError MacroEconometricModels.validate_in_range(1.1, "test", 0.0, 1.0)

        # validate_option - returns false when valid
        @test MacroEconometricModels.validate_option(:foo, "test", (:foo, :bar, :baz)) == false
        @test_throws ArgumentError MacroEconometricModels.validate_option(:invalid, "test", (:foo, :bar))
    end

    # ==========================================================================
    # Matrix Utility Tests
    # ==========================================================================

    @testset "Robust Inverse" begin
        # Regular invertible matrix
        A = [1.0 0.5; 0.5 1.0]
        A_inv = MacroEconometricModels.robust_inv(A)
        @test A * A_inv ≈ I(2) atol=1e-10

        # Near-singular matrix (should use pseudo-inverse)
        B = [1.0 1.0; 1.0 1.0 + 1e-12]
        B_inv = MacroEconometricModels.robust_inv(B)
        # T159: kept — near-singular fallback smoke; exact-inverse pins live in well-conditioned testsets.
        @test all(isfinite.(B_inv))

        # Integer matrix (should convert to float)
        C = [2 1; 1 2]
        C_inv = MacroEconometricModels.robust_inv(C)
        @test C_inv isa Matrix{Float64}
        @test Float64.(C) * C_inv ≈ I(2) atol=1e-10
    end

    @testset "robust_inv near-singular guard + narrowed catch (T056)" begin
        # (1) benign matrix ⇒ returns the raw inverse, emits no warning
        A = [2.0 1.0; 1.0 2.0]
        @test_nowarn MacroEconometricModels.robust_inv(A)
        @test MacroEconometricModels.robust_inv(A) == inv(A)

        # (2) invertible-but-near-singular (κ≈4e14 ≫ 1/sqrt(eps)) ⇒ pinv at rtol=sqrt(eps)
        B = [1.0 1.0; 1.0 1.0 + 1e-14]
        @test MacroEconometricModels.robust_inv(B; silent=true) == pinv(B; rtol=sqrt(eps(Float64)))

        # (3) rcond_tol=0 disables the guard ⇒ raw inverse even when near-singular
        @test MacroEconometricModels.robust_inv(B; rcond_tol=0.0) == inv(B)

        # (4) exactly singular ⇒ narrowed catch path ⇒ finite pinv
        C = [1.0 2.0; 2.0 4.0]
        @test all(isfinite, MacroEconometricModels.robust_inv(C; silent=true))
        @test MacroEconometricModels.robust_inv(C; silent=true) ≈ [0.04 0.08; 0.08 0.16]  # T159: pinv of [1 2; 2 4] = C/25 (exact)
    end

    @testset "Safe Cholesky Decomposition" begin
        # Positive definite matrix
        A_pd = [4.0 2.0; 2.0 3.0]
        L = MacroEconometricModels.safe_cholesky(A_pd)
        @test L * L' ≈ A_pd atol=1e-10
        @test istril(L)

        # Nearly positive semi-definite (needs jitter)
        eigenvals = [1.0, 1e-14]  # One very small eigenvalue
        Q = qr(randn(rng, 2, 2)).Q
        A_npsd = Q * Diagonal(eigenvals) * Q'
        A_npsd = (A_npsd + A_npsd') / 2  # Ensure symmetric
        L_npsd = MacroEconometricModels.safe_cholesky(A_npsd)
        # T159: kept — jitter-path smoke on indefinite input; exact-Cholesky pins in well-conditioned testsets.
        @test all(isfinite.(L_npsd))

        # Custom jitter
        A_custom = [1.0 0.9999; 0.9999 1.0]
        L_custom = MacroEconometricModels.safe_cholesky(A_custom; rel_jitter=1e-6)
        # T159: kept — custom-jitter smoke; see above.
        @test all(isfinite.(L_custom))
    end

    @testset "safe_cholesky scale-relative jitter (T057)" begin
        # (1) small-magnitude rank-1 matrix ⇒ jitter ∝ scale (~1e-16), NOT the old fixed 1e-8
        A = 1e-6 .* [1.0 1.0; 1.0 1.0]
        L, j = MacroEconometricModels.safe_cholesky_jitter(A; silent=true)
        @test 0 < j < 1e-12
        @test j < 1e-8
        @test norm(L * L' - A) < 1e-12
        @test istril(L)

        # (2) PD matrix ⇒ zero jitter, exact factor, wrapper agrees
        B = [4.0 2.0; 2.0 3.0]
        L2, j2 = MacroEconometricModels.safe_cholesky_jitter(B)
        @test j2 == 0.0
        @test L2 == cholesky(Hermitian(B)).L
        @test MacroEconometricModels.safe_cholesky(B) == L2

        # (3) equivariance: applied jitter scales with the matrix, j(c·M) == c·j(M)
        M = [1.0 1.0; 1.0 1.0]
        _, jM = MacroEconometricModels.safe_cholesky_jitter(M; silent=true)
        c = 1e6
        _, jcM = MacroEconometricModels.safe_cholesky_jitter(c .* M; silent=true)
        @test jM > 0
        @test jcM ≈ c * jM rtol = 1e-8
    end

    @testset "Safe Log Determinant" begin
        # Regular positive definite matrix
        A_pd = [4.0 2.0; 2.0 3.0]
        ld = MacroEconometricModels.logdet_safe(A_pd)
        @test ld ≈ log(det(A_pd)) atol=1e-10

        # Nearly singular matrix
        A_sing = [1.0 1.0; 1.0 1.0 + 1e-15]
        ld_sing = MacroEconometricModels.logdet_safe(A_sing)
        # T159: kept — disjunctive contract (finite, else honest -Inf) already encodes the fallback.
        @test isfinite(ld_sing) || ld_sing == -Inf
    end

    @testset "logdet_safe pseudo-fallback warns (T062 C-13)" begin
        # Indefinite matrix: logdet throws (log of negative), fallback keeps only the
        # positive eigenvalue (+1) ⇒ log(1) = 0, and warns that the result is a pseudo-logdet.
        A = [1.0 0.0; 0.0 -1.0]
        @test MacroEconometricModels.logdet_safe(A) == 0.0
        @test_logs (:warn,) match_mode = :any MacroEconometricModels.logdet_safe(A)
        # PD matrix: exact logdet, no warning.
        @test @test_nowarn(MacroEconometricModels.logdet_safe(Matrix{Float64}(I, 3, 3))) == 0.0
    end

    # ==========================================================================
    # VAR Matrix Construction Tests
    # ==========================================================================

    @testset "VAR Matrix Construction" begin
        T_obs = 100
        n = 3
        p = 2
        Y = randn(rng, T_obs, n)

        Y_eff, X = MacroEconometricModels.construct_var_matrices(Y, p)

        # Check dimensions
        T_eff = T_obs - p
        @test size(Y_eff) == (T_eff, n)
        @test size(X) == (T_eff, 1 + n*p)

        # First column should be ones (intercept)
        @test all(X[:, 1] .== 1.0)

        # Check lag structure
        for t in 1:T_eff
            for lag in 1:p
                cols = (2 + (lag-1)*n):(1 + lag*n)
                @test X[t, cols] ≈ Y[p + t - lag, :]
            end
        end

        # Test with non-Float64 input
        Y_int = rand(rng, 1:10, 50, 2)
        Y_eff_int, X_int = MacroEconometricModels.construct_var_matrices(Y_int, 1)
        @test eltype(Y_eff_int) == Float64
        @test eltype(X_int) == Float64

        # Test error for insufficient observations
        @test_throws ArgumentError MacroEconometricModels.construct_var_matrices(Y[1:2, :], 3)
    end

    @testset "AR Coefficient Extraction" begin
        n = 2
        p = 3
        # B matrix: (1 + n*p) x n = 7 x 2, rows = [intercept; A1'; A2'; A3'].
        # DGP-02 #791: build B from KNOWN blocks — extraction must recover them
        # exactly (it is pure slicing; transposed blocks or reversed lag order
        # fail here, while the old shape-only pins passed them).
        A1 = [0.5 0.1; -0.2 0.4]
        A2 = [0.1 0.0; 0.05 -0.1]
        A3 = [0.0 0.05; 0.0 0.0]
        B = vcat([0.1 0.2], A1', A2', A3')

        A_coeffs = MacroEconometricModels.extract_ar_coefficients(B, n, p)

        @test length(A_coeffs) == p
        for i in 1:p
            @test size(A_coeffs[i]) == (n, n)
        end
        @test A_coeffs[1] == A1
        @test A_coeffs[2] == A2
        @test A_coeffs[3] == A3
    end

    @testset "Companion Matrix Construction" begin
        n = 2
        p = 2
        B = [0.1 0.2;    # intercept
             0.5 0.1;    # A1 row 1
             0.1 0.4;    # A1 row 2
             0.2 0.0;    # A2 row 1
             0.0 0.2]    # A2 row 2

        F = MacroEconometricModels.companion_matrix(B, n, p)

        @test size(F) == (n*p, n*p)

        # Check structure: [A1 A2; I 0]
        A1 = B[2:3, :]'
        A2 = B[4:5, :]'
        @test F[1:n, 1:n] ≈ A1
        @test F[1:n, (n+1):(2n)] ≈ A2
        @test F[(n+1):(2n), 1:n] ≈ I(n)
        @test F[(n+1):(2n), (n+1):(2n)] ≈ zeros(n, n)

        # Test VAR(1)
        B1 = [0.1 0.2; 0.5 0.3; 0.2 0.6]
        F1 = MacroEconometricModels.companion_matrix(B1, 2, 1)
        @test size(F1) == (2, 2)
    end

    # ==========================================================================
    # Statistical Utility Tests
    # ==========================================================================

    @testset "Univariate AR Variance" begin
        # Generate AR(1) data with known variance
        T_ar = 500
        rho = 0.7
        sigma = 1.0
        y = dgp_arima(rng; phi=[rho], sigma=sigma, T=T_ar).y  # DGP-02 #791

        ar_std = MacroEconometricModels.univariate_ar_variance(y)
        @test ar_std > 0
        @test isapprox(ar_std, sigma, atol=0.3)  # Should be close to innovation std

        # Short series (< 3 observations) should return std
        y_short = [1.0, 2.0]
        ar_std_short = MacroEconometricModels.univariate_ar_variance(y_short)
        @test ar_std_short ≈ std(y_short)
    end

    # ==========================================================================
    # Name Generation Tests
    # ==========================================================================

    @testset "Default Name Generation" begin
        var_names = MacroEconometricModels.default_var_names(3)
        @test var_names == ["Var 1", "Var 2", "Var 3"]

        var_names_custom = MacroEconometricModels.default_var_names(2; prefix="GDP")
        @test var_names_custom == ["GDP 1", "GDP 2"]

        shock_names = MacroEconometricModels.default_shock_names(2)
        @test shock_names == ["Shock 1", "Shock 2"]

        shock_names_custom = MacroEconometricModels.default_shock_names(3; prefix="MP")
        @test shock_names_custom == ["MP 1", "MP 2", "MP 3"]
    end

    # ==========================================================================
    # Integration Tests
    # ==========================================================================

    @testset "Integration with VAR Estimation" begin
        rng = Xoshiro(54321)  # DGP-02: explicit rng
        T_int = 800
        n_int = 2
        p_int = 2

        # Reference VAR(1) DGP with known A1 (DGP-02 #791)
        A1 = [0.5 0.1; 0.1 0.4]
        Y_int = dgp_var(rng; A=A1, B0=[1.0 0.0; 0.3 1.0], T=T_int).Y

        # The utilities should work correctly within VAR estimation
        model = estimate_var(Y_int, p_int)
        @test model isa VARModel

        # The estimated A1 block recovers the truth: max coefficient error bound
        # 0.15 ≈ 5× the asymptotic SE ≈ 0.03 at T=800 (at T=200 the SE ≈ 0.06
        # made the bound a 2.5σ coin flip); the lag-2 block is ≈ 0 (bound 0.2).
        @test maximum(abs, model.B[2:3, :]' - A1) < 0.15
        @test maximum(abs, model.B[4:5, :]) < 0.2

        # Check that the companion matrix is stable (eigenvalues < 1)
        F = MacroEconometricModels.companion_matrix(model.B, n_int, p_int)
        eigenvalues = eigvals(F)
        @test all(abs.(eigenvalues) .< 1.0)
    end

    @testset "Numerical Stability Edge Cases" begin
        rng = Xoshiro(99999)  # DGP-02: explicit rng

        # Very small values
        Y_small = 1e-10 * randn(rng, 100, 2)
        Y_eff, X = MacroEconometricModels.construct_var_matrices(Y_small, 2)
        @test all(isfinite.(Y_eff))
        @test Y_eff == Y_small[3:end, :]  # T159: p=2 drops exactly 2 rows (exact slice identity)
        @test all(isfinite.(X))  # T159: kept (lag/intercept block; shape covered by the slice identity)

        # Very large values
        Y_large = 1e10 * randn(rng, 100, 2)
        Y_eff_l, X_l = MacroEconometricModels.construct_var_matrices(Y_large, 2)
        @test all(isfinite.(Y_eff_l))
        @test Y_eff_l == Y_large[3:end, :]  # T159: exact slice identity (see above)
        @test all(isfinite.(X_l))  # T159: kept (see above)

        # Mixed scales
        Y_mixed = hcat(1e-8 * randn(rng, 100), 1e8 * randn(rng, 100))
        Y_eff_m, X_m = MacroEconometricModels.construct_var_matrices(Y_mixed, 2)
        @test all(isfinite.(Y_eff_m))
        @test Y_eff_m == Y_mixed[3:end, :]  # T159: exact slice identity (see above)
        @test all(isfinite.(X_m))  # T159: kept (see above)
    end

    # =================================================================
    # NaN/Inf Validation (Issue #22)
    # =================================================================
    @testset "NaN/Inf Validation" begin
        # Matrix with NaN
        Y_nan = [1.0 2.0; NaN 4.0; 5.0 6.0]
        @test_throws DataValidationError MacroEconometricModels._validate_data(Y_nan)

        # Matrix with Inf
        Y_inf = [1.0 2.0; Inf 4.0; 5.0 6.0]
        @test_throws DataValidationError MacroEconometricModels._validate_data(Y_inf)

        # Vector with NaN
        y_nan = [1.0, NaN, 3.0]
        @test_throws DataValidationError MacroEconometricModels._validate_data(y_nan)

        # Vector with Inf
        y_inf = [1.0, Inf, 3.0]
        @test_throws DataValidationError MacroEconometricModels._validate_data(y_inf)

        # Clean data should pass without error
        Y_clean = randn(rng, 10, 3)
        @test MacroEconometricModels._validate_data(Y_clean) === nothing

        y_clean = randn(rng, 10)
        @test MacroEconometricModels._validate_data(y_clean) === nothing
    end

    # =================================================================
    # safe_cholesky Warning (Issue #23)
    # =================================================================
    @testset "safe_cholesky Warning" begin
        # Nearly singular matrix that needs jitter
        A = [1.0 1.0; 1.0 1.0]  # singular, rank-1
        # @test_logs (not @test_warn): the jitter warning carries maxlog=3 on
        # the shared global logger, and earlier warnings from anywhere in the
        # threaded suite exhaust that budget, after which fd-capture sees
        # nothing. @test_logs installs a fresh logger, so it always matches.
        L = @test_logs (:warn, r"required jitter") MacroEconometricModels.safe_cholesky(A)
        @test size(L) == (2, 2)
        # T159: kept — jitter-warning-path smoke; finiteness is the contract.
        @test all(isfinite.(L))

        # Well-conditioned matrix — no warning
        B = [2.0 0.5; 0.5 2.0]
        L2 = MacroEconometricModels.safe_cholesky(B)
        @test size(L2) == (2, 2)
        @test L2 * L2' ≈ B atol=1e-10
    end

    @testset "#758 @float_fallback MethodError instead of StackOverflow" begin
        Y = randn(rng, 50, 2)
        @test_throws MethodError estimate_vecm(Y, 2, 1)
        Yi = Int.(rand(rng, 1:5, 50, 2))
        m = estimate_var(Yi, 1)
        @test m isa VARModel
        @test eltype(m.Y) === Float64
    end

    @testset "DIAG-04 (#981) ForwardDiff Dual safe_cholesky + _validate_nonconstant_series" begin
        # 1. Positive-definite Dual matrix: exact Jacobian vs central finite differences
        f_chol(v) = vec(MacroEconometricModels.safe_cholesky([v[1] v[2]; v[2] v[3]]))
        x0 = [4.0, 1.2, 3.0]
        J_ad = ForwardDiff.jacobian(f_chol, x0)
        h = 1e-6
        J_fd = hcat([(f_chol(x0 .+ h .* e) .- f_chol(x0 .- h .* e)) ./ (2h) for e in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])]...)
        @test J_ad ≈ J_fd atol = 1e-8

        # 2. Rank-deficient PSD Dual matrix succeeds with dual-preserving jitter
        f_psd(v) = MacroEconometricModels.safe_cholesky([v[1]^2 v[1]*v[2]; v[1]*v[2] v[2]^2]; silent=true)
        res_dual = ForwardDiff.jacobian(v -> vec(f_psd(v)), [1.0, 1.0])
        @test all(isfinite, res_dual)
        L_psd = @test_logs (:warn, r"required jitter") MacroEconometricModels.safe_cholesky(
            ForwardDiff.Dual.(Float64[1.0 1.0; 1.0 1.0], Ref(ForwardDiff.Partials((1.0, 0.0)))); silent=false)
        @test all(x -> isfinite(ForwardDiff.value(x)) && all(isfinite, ForwardDiff.partials(x)), L_psd)

        # 3. Indefinite Dual matrix throws SingularSystemError with cond
        A_bad = ForwardDiff.Dual.(Float64[-10.0 0.0; 0.0 -10.0], Ref(ForwardDiff.Partials((1.0,))))
        err = try
            MacroEconometricModels.safe_cholesky(A_bad; silent=true)
            nothing
        catch e
            e
        end
        @test err isa SingularSystemError
        @test err.cond !== nothing && err.cond ≈ 1.0

        # 4. _validate_nonconstant_series
        @test MacroEconometricModels._validate_nonconstant_series([1.0, 2.0, 3.0], "test_fn") === nothing
        @test_throws DataValidationError MacroEconometricModels._validate_nonconstant_series(ones(50), "test_fn")
        @test_throws DataValidationError MacroEconometricModels._validate_nonconstant_series(fill(-3.5, 20), "test_fn")
    end
end
