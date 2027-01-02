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

const _MEM_U = MacroEconometricModels

@testset "Utility Functions" begin
    rng = Xoshiro(12345)  # DGP-02: explicit rng

    # ==========================================================================
    # Input Validation Tests
    # ==========================================================================

    @testset "VAR Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test _MEM_U.validate_var_inputs(100, 3, 2) == false

        # Invalid lag order (p < 1)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(100, 3, 0)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(100, 3, -1)

        # Not enough observations
        @test_throws ArgumentError _MEM_U.validate_var_inputs(5, 3, 10)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(5, 3, 5)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(3, 3, 2)

        # Invalid number of variables
        @test_throws ArgumentError _MEM_U.validate_var_inputs(100, 0, 2)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(100, -1, 2)

        # Edge case: exact underdetermined boundary T - p > 1 + n*p (T_eff = 4 > 3 for n=1, p=2)
        @test_throws ArgumentError _MEM_U.validate_var_inputs(5, 1, 2; min_obs_factor=1)
        @test _MEM_U.validate_var_inputs(6, 1, 2; min_obs_factor=1) == false
        @test _MEM_U.validate_var_inputs(4, 1, 2; min_obs_factor=1, allow_underdetermined=true) == false
    end

    @testset "Factor Model Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test _MEM_U.validate_factor_inputs(100, 50, 5) == false
        @test _MEM_U.validate_factor_inputs(100, 10, 5) == false

        # Invalid r (too small)
        @test_throws ArgumentError _MEM_U.validate_factor_inputs(100, 50, 0)
        @test_throws ArgumentError _MEM_U.validate_factor_inputs(100, 10, 0)

        # Invalid r (too large)
        @test_throws ArgumentError _MEM_U.validate_factor_inputs(100, 50, 60)
        @test_throws ArgumentError _MEM_U.validate_factor_inputs(50, 100, 60)
        @test_throws ArgumentError _MEM_U.validate_factor_inputs(100, 10, 11)

        # Edge case: r = min(T, N)
        @test _MEM_U.validate_factor_inputs(100, 50, 50) == false
    end

    @testset "Dynamic Factor Model Input Validation" begin
        # Valid inputs return false (short-circuit && evaluation)
        @test _MEM_U.validate_dynamic_factor_inputs(100, 50, 5, 2) == false

        # Invalid p (too small)
        @test_throws ArgumentError _MEM_U.validate_dynamic_factor_inputs(100, 50, 5, 0)
        @test_throws ArgumentError _MEM_U.validate_dynamic_factor_inputs(100, 10, 5, 0)

        # Invalid p (too large relative to T - r)
        @test_throws ArgumentError _MEM_U.validate_dynamic_factor_inputs(20, 50, 5, 15)
        @test_throws ArgumentError _MEM_U.validate_dynamic_factor_inputs(100, 10, 5, 96)
    end

    @testset "Generic Validators" begin
        # validate_positive - returns false when valid (short-circuit && with false condition)
        @test _MEM_U.validate_positive(1.0, "test") == false
        @test _MEM_U.validate_positive(0.001, "test") == false
        @test_throws ArgumentError _MEM_U.validate_positive(0.0, "test")
        @test_throws ArgumentError _MEM_U.validate_positive(-1.0, "test")

        # validate_in_range - returns false when valid
        @test _MEM_U.validate_in_range(0.5, "test", 0.0, 1.0) == false
        @test _MEM_U.validate_in_range(0.0, "test", 0.0, 1.0) == false
        @test _MEM_U.validate_in_range(1.0, "test", 0.0, 1.0) == false
        @test_throws ArgumentError _MEM_U.validate_in_range(-0.1, "test", 0.0, 1.0)
        @test_throws ArgumentError _MEM_U.validate_in_range(1.1, "test", 0.0, 1.0)
        @test_throws ArgumentError _MEM_U.validate_in_range(2.0, "test", 0.0, 1.0)

        # validate_option - returns false when valid
        @test _MEM_U.validate_option(:foo, "test", (:foo, :bar, :baz)) == false
        @test_throws ArgumentError _MEM_U.validate_option(:invalid, "test", (:foo, :bar))
        @test_throws ArgumentError _MEM_U.validate_option(:bad, "test", (:a, :b, :c))
    end

    @testset "_validate_var_shock_indices" begin
        vars = ["GDP", "CPI", "FFR"]
        shocks = ["Shock 1", "Shock 2", "Shock 3"]
        vi, si = _MEM_U._validate_var_shock_indices("GDP", "Shock 1", vars, shocks)
        @test vi == 1
        @test si == 1
        @test_throws ArgumentError _MEM_U._validate_var_shock_indices("UNKNOWN", "Shock 1", vars, shocks)
        @test_throws ArgumentError _MEM_U._validate_var_shock_indices("GDP", "UNKNOWN", vars, shocks)
    end

    # ==========================================================================
    # VAR Matrix Construction Tests
    # ==========================================================================

    @testset "VAR Matrix Construction" begin
        T_obs = 100
        n = 3
        p = 2
        Y = randn(rng, T_obs, n)

        Y_eff, X = _MEM_U.construct_var_matrices(Y, p)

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
        Y_eff_int, X_int = _MEM_U.construct_var_matrices(Y_int, 1)
        @test eltype(Y_eff_int) == Float64
        @test eltype(X_int) == Float64

        Y_ones = ones(Int, 50, 3)
        Y_eff_o, _ = _MEM_U.construct_var_matrices(Y_ones, 1)
        @test eltype(Y_eff_o) == Float64

        # Test error for insufficient observations
        @test_throws ArgumentError _MEM_U.construct_var_matrices(Y[1:2, :], 3)
        @test_throws ArgumentError _MEM_U.construct_var_matrices(randn(rng, 3, 2), 5)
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

        A_coeffs = _MEM_U.extract_ar_coefficients(B, n, p)

        @test length(A_coeffs) == p
        for i in 1:p
            @test size(A_coeffs[i]) == (n, n)
        end
        @test A_coeffs[1] == A1
        @test A_coeffs[2] == A2
        @test A_coeffs[3] == A3

        # Estimated 3-variable VAR(2) block recovery
        Y3 = dgp_var(Xoshiro(8041); A=[0.5 0.1 0.0; 0.0 0.5 0.1; 0.0 0.0 0.5],
                     B0=Matrix{Float64}(I, 3, 3), T=200).Y
        m3 = estimate_var(Y3, 2)
        c3 = _MEM_U.extract_ar_coefficients(m3.B, 3, 2)
        @test length(c3) == 2
        @test all(size(A) == (3, 3) for A in c3)
        @test c3[1] == m3.B[2:4, :]'
        @test c3[2] == m3.B[5:7, :]'
    end

    @testset "Companion Matrix Construction" begin
        n = 2
        p = 2
        B = [0.1 0.2;    # intercept
             0.5 0.1;    # A1 row 1
             0.1 0.4;    # A1 row 2
             0.2 0.0;    # A2 row 1
             0.0 0.2]    # A2 row 2

        F = _MEM_U.companion_matrix(B, n, p)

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
        F1 = _MEM_U.companion_matrix(B1, 2, 1)
        @test size(F1) == (2, 2)

        # 3-variable stable VAR(2) and VAR(1)
        Y3 = dgp_var(Xoshiro(8040); A=[0.5 0.1 0.0; 0.0 0.5 0.1; 0.0 0.0 0.5],
                     B0=Matrix{Float64}(I, 3, 3), T=200).Y
        m2 = estimate_var(Y3, 2)
        F2 = _MEM_U.companion_matrix(m2.B, 3, 2)
        @test size(F2) == (6, 6)
        @test all(abs.(eigvals(F2)) .< 1.0)
        m1 = estimate_var(Y3, 1)
        @test size(_MEM_U.companion_matrix(m1.B, 3, 1)) == (3, 3)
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

        ar_std = _MEM_U.univariate_ar_variance(y)
        @test ar_std > 0
        @test isapprox(ar_std, sigma, atol=0.3)  # Should be close to innovation std

        # Short series (< 3 observations) should return std
        y_short = [1.0, 2.0]
        ar_std_short = _MEM_U.univariate_ar_variance(y_short)
        @test ar_std_short ≈ std(y_short)
        @test ar_std_short > 0
    end

    # ==========================================================================
    # Name Generation Tests
    # ==========================================================================

    @testset "Default Name Generation" begin
        @test _MEM_U._default_names(3, "Var") == ["Var 1", "Var 2", "Var 3"]

        var_names = _MEM_U.default_var_names(3)
        @test var_names == ["Var 1", "Var 2", "Var 3"]

        var_names_custom = _MEM_U.default_var_names(2; prefix="GDP")
        @test var_names_custom == ["GDP 1", "GDP 2"]
        @test _MEM_U.default_var_names(2; prefix="X") == ["X 1", "X 2"]

        shock_names = _MEM_U.default_shock_names(2)
        @test shock_names == ["Shock 1", "Shock 2"]

        shock_names_custom = _MEM_U.default_shock_names(3; prefix="MP")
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
        # 0.15 ≈ 5× the asymptotic SE ≈ 0.03 at T=800; lag-2 block is ≈ 0 (bound 0.2).
        @test maximum(abs, model.B[2:3, :]' - A1) < 0.15
        @test maximum(abs, model.B[4:5, :]) < 0.2

        # Check that the companion matrix is stable (eigenvalues < 1)
        F = _MEM_U.companion_matrix(model.B, n_int, p_int)
        eigenvalues = eigvals(F)
        @test all(abs.(eigenvalues) .< 1.0)
    end

    @testset "Numerical Stability Edge Cases" begin
        rng = Xoshiro(99999)  # DGP-02: explicit rng

        # Very small values
        Y_small = 1e-10 * randn(rng, 100, 2)
        Y_eff, X = _MEM_U.construct_var_matrices(Y_small, 2)
        @test all(isfinite.(Y_eff))
        @test Y_eff == Y_small[3:end, :]  # T159: p=2 drops exactly 2 rows (exact slice identity)
        @test all(isfinite.(X))

        # Very large values
        Y_large = 1e10 * randn(rng, 100, 2)
        Y_eff_l, X_l = _MEM_U.construct_var_matrices(Y_large, 2)
        @test all(isfinite.(Y_eff_l))
        @test Y_eff_l == Y_large[3:end, :]
        @test all(isfinite.(X_l))

        # Mixed scales
        Y_mixed = hcat(1e-8 * randn(rng, 100), 1e8 * randn(rng, 100))
        Y_eff_m, X_m = _MEM_U.construct_var_matrices(Y_mixed, 2)
        @test all(isfinite.(Y_eff_m))
        @test Y_eff_m == Y_mixed[3:end, :]
        @test all(isfinite.(X_m))
    end

    # ==========================================================================
    # NaN/Inf & Constant-Series Validation (Issue #22, DIAG-04 #981)
    # ==========================================================================

    @testset "NaN/Inf and Constant-Series Validation" begin
        Y_nan = [1.0 2.0; NaN 4.0; 5.0 6.0]
        @test_throws DataValidationError _MEM_U._validate_data(Y_nan)

        Y_inf = [1.0 2.0; Inf 4.0; 5.0 6.0]
        @test_throws DataValidationError _MEM_U._validate_data(Y_inf)

        y_nan = [1.0, NaN, 3.0]
        @test_throws DataValidationError _MEM_U._validate_data(y_nan)

        y_inf = [1.0, Inf, 3.0]
        @test_throws DataValidationError _MEM_U._validate_data(y_inf)

        Y_clean = randn(rng, 10, 3)
        @test _MEM_U._validate_data(Y_clean) === nothing

        y_clean = randn(rng, 10)
        @test _MEM_U._validate_data(y_clean) === nothing

        # _validate_nonconstant_series (DIAG-04 #981)
        @test _MEM_U._validate_nonconstant_series([1.0, 2.0, 3.0], "test_fn") === nothing
        @test_throws DataValidationError _MEM_U._validate_nonconstant_series(ones(50), "test_fn")
        @test_throws DataValidationError _MEM_U._validate_nonconstant_series(fill(-3.5, 20), "test_fn")
    end

    @testset "#758 @float_fallback MethodError instead of StackOverflow" begin
        Y = randn(rng, 50, 2)
        @test_throws MethodError estimate_vecm(Y, 2, 1)
        Yi = Int.(rand(rng, 1:5, 50, 2))
        m = estimate_var(Yi, 1)
        @test m isa VARModel
        @test eltype(m.Y) === Float64

        Y_int = [1 2; 3 4; 5 6; 7 8; 9 10; 11 12; 13 14; 15 16; 17 18; 19 20]
        Y_big = vcat(Y_int, Y_int, Y_int, Y_int, Y_int)
        m2 = estimate_var(Y_big, 1)
        @test m2 isa VARModel{Float64}
    end

    # ==========================================================================
    # Display Formatting & Backend Helpers (src/core/display.jl)
    # ==========================================================================

    @testset "Display formatting helpers" begin
        # Tier 1: _fmt returns a fixed-decimal String (S2/T163, #1124)
        @test _MEM_U._fmt(3.14159) isa String
        @test _MEM_U._fmt(3.14159) == "3.1416"
        @test _MEM_U._fmt(3.14159; digits=2) == "3.14"
        # fixed decimals + -0.0 & sub-threshold unsigned "0.0000" normalization (#1124)
        @test _MEM_U._fmt(0.0) == "0.0000"
        @test _MEM_U._fmt(-0.0) == "0.0000"
        @test _MEM_U._fmt(1e-9) == "0.0000"
        @test _MEM_U._fmt(-2.3e-7) == "0.0000"
        @test _MEM_U._fmt(4.9e-5) == "0.0000"
        @test _MEM_U._fmt(-4.9e-5) == "0.0000"
        @test _MEM_U._fmt(-4.9999e-5) == "0.0000"
        @test _MEM_U._fmt(5.0e-5) == "0.0001"
        @test _MEM_U._fmt(-5.0e-5) == "-0.0001"
        @test _MEM_U._fmt(1.0) == "1.0000"
        @test _MEM_U._fmt(0.973) == "0.9730"
        @test _MEM_U._fmt(0.07) == "0.0700"
        @test _MEM_U._fmt(-0.001; digits=2) == "0.00"       # signed sub-threshold zero stripped
        @test _MEM_U._fmt(0.4; digits=0) == "0"
        @test _MEM_U._fmt(-0.4; digits=0) == "0"
        @test _MEM_U._fmt(-0.5; digits=0) == "0"
        # 1e6–1e8 macro/IO aggregates stay fixed-decimal; >= 1e9 guards layout via %.2e (#1124)
        @test _MEM_U._fmt(1_250_000.5) == "1250000.5000"
        @test _MEM_U._fmt(-1_250_000.5; digits=2) == "-1250000.50"
        @test _MEM_U._fmt(1e9) == "1.00e+09"
        @test _MEM_U._fmt(-1e9) == "-1.00e+09"
        @test _MEM_U._fmt(4.72533e114) == "4.73e+114"
        # non-finite & invalid digits
        @test _MEM_U._fmt(NaN) == "NaN"
        @test _MEM_U._fmt(Inf) == "Inf"
        @test _MEM_U._fmt(-Inf) == "-Inf"
        @test_throws ArgumentError _MEM_U._fmt(1.0; digits=-1)

        # Tier 2: _fmt_diag uniform scientific formatter for solver residuals & conditioning (#1124)
        @test _MEM_U._fmt_diag(2.3e-7) == "2.30e-07"
        @test _MEM_U._fmt_diag(-1.534e-12) == "-1.53e-12"
        @test _MEM_U._fmt_diag(1.23456e-8; digits=3) == "1.235e-08"
        @test _MEM_U._fmt_diag(0.0) == "0.00e+00"
        @test _MEM_U._fmt_diag(-0.0) == "0.00e+00"
        @test _MEM_U._fmt_diag(NaN) == "NaN"
        @test _MEM_U._fmt_diag(Inf) == "Inf"
        @test _MEM_U._fmt_diag(-Inf) == "-Inf"
        @test_throws ArgumentError _MEM_U._fmt_diag(1.0; digits=-1)

        # _fmt_pct returns a string with %
        @test occursin("%", _MEM_U._fmt_pct(0.5))

        # _format_pvalue (fixed 4-decimal thresholds: <0.0001 and >0.9999)
        @test _MEM_U._format_pvalue(0.00005) == "<0.0001"
        @test _MEM_U._format_pvalue(0.0001) == "0.0001"
        @test _MEM_U._format_pvalue(0.5) == "0.5000"
        @test _MEM_U._format_pvalue(0.9999) == "0.9999"
        @test _MEM_U._format_pvalue(0.99999) == ">0.9999"

        # _significance_stars
        @test _MEM_U._significance_stars(0.001) == "***"
        @test _MEM_U._significance_stars(0.04) == "**"
        @test _MEM_U._significance_stars(0.08) == "*"
        @test _MEM_U._significance_stars(0.5) == ""
    end

    @testset "Display backend management" begin
        orig = _MEM_U.get_display_backend()
        @test orig == :text

        _MEM_U.with_display_backend(:latex) do
            @test _MEM_U.get_display_backend() == :latex
        end
        _MEM_U.with_display_backend(:html) do
            @test _MEM_U.get_display_backend() == :html
        end

        @test _MEM_U.get_display_backend() == :text
    end

    @testset "_select_horizons and _matrix_table" begin
        h_default = _MEM_U._select_horizons(20)
        @test h_default isa Vector{Int}
        @test all(h <= 20 for h in h_default)

        h_small = _MEM_U._select_horizons(3)
        @test h_small == [1, 2, 3]

        h_large = _MEM_U._select_horizons(30)
        @test 24 in h_large
        @test 30 in h_large

        buf = IOBuffer()
        M = [1.0 2.0; 3.0 4.0]
        _MEM_U._matrix_table(buf, M, "Test Matrix")
        output = String(take!(buf))
        @test !isempty(output)
    end

    @testset "_safe_diag_se & equilibrated collinearity detection (#1181)" begin
        # Positive entries match sqrt exactly
        se_pos = _MEM_U._safe_diag_se([4.0, 9.0, 0.0])
        @test se_pos == [2.0, 3.0, 0.0]
        @test _MEM_U._safe_diag_se([4.0 0.5; 0.5 9.0]) == [2.0, 3.0]
        @test _MEM_U._safe_diag_se(Diagonal([16, 25])) == [4.0, 5.0]
        @test _MEM_U._safe_diag_se(Float64[]) == Float64[]

        # Tiny negative round-off clamps to 0 with zero warning (scale-relative)
        se_ro = @test_nowarn _MEM_U._safe_diag_se([1.0, -1e-16]; warn_caller="probe")
        @test se_ro == [1.0, 0.0]
        se_ro_big = @test_nowarn _MEM_U._safe_diag_se([1e6, -1e-9]; warn_caller="probe")
        @test se_ro_big == [1e3, 0.0]

        # Genuine negative variance returns NaN and warns once when warn_caller is set
        se_neg = @test_logs (:warn, r"probe: 1 diagonal variance estimate") _MEM_U._safe_diag_se(
            [1.0, -0.05]; warn_caller="probe")
        @test se_neg[1] == 1.0
        @test isnan(se_neg[2])
        se_neg_quiet = @test_nowarn _MEM_U._safe_diag_se([1.0, -0.05])
        @test isnan(se_neg_quiet[2])

        # Non-finite entries return NaN without negative-variance warning
        se_nf = @test_nowarn _MEM_U._safe_diag_se([4.0, NaN, Inf, -Inf]; warn_caller="probe")
        @test se_nf[1] == 2.0
        @test all(isnan, se_nf[2:4])

        # Float32 element type preservation
        se32 = _MEM_U._safe_diag_se(Float32[4.0f0 0.0f0; 0.0f0 -1.0f-7])
        @test se32 isa Vector{Float32}
        @test se32 == Float32[2.0f0, 0.0f0]
        se32_neg = _MEM_U._safe_diag_se(Float32[4.0f0, -0.1f0])
        @test se32_neg[1] == 2.0f0
        @test isnan(se32_neg[2])

        # Near-singular design from #1181 caught by eff_rtol = max(rtol, sqrt(eps(T)))
        x1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        x2 = [2.0, 4.0, 6.0, 8.0000001, 10.0]
        X_ns = hcat(ones(5), x1, x2)
        @test_throws SingularSystemError _MEM_U._resolve_collinearity(
            X_ns, ["const", "x1", "x2"], :error; caller="unit_probe")
        keep_ns, omit_ns, cond_ns = @test_logs(
            (:warn, r"Collinearity detected in unit_probe: omitted x2 \(equilibrated cond"),
            _MEM_U._resolve_collinearity(X_ns, ["const", "x1", "x2"], :omit; caller="unit_probe"))
        @test keep_ns == [true, true, false]
        @test omit_ns == ["x2"]
        @test cond_ns > 1e7

        # Even if caller passes a tighter rtol=1e-12, sqrt(eps(T)) floor still catches #1181
        @test_throws SingularSystemError _MEM_U._resolve_collinearity(
            X_ns, ["const", "x1", "x2"], :error; caller="unit_probe", rtol=1e-12)

        # Pure unit scaling on orthogonal regressors does NOT false-trigger
        let rng = Xoshiro(1181)
            u1 = randn(rng, 40)
            u1 .-= mean(u1)
            u2 = randn(rng, 40)
            u2 .-= mean(u2)
            u2 .-= (dot(u1, u2) / dot(u1, u1)) .* u1
            X_sc = hcat(ones(40), 1e6 .* u1, 1e-6 .* u2)
            keep_sc, omit_sc, cond_sc = @test_nowarn _MEM_U._resolve_collinearity(
                X_sc, ["const", "big", "small"], :error; caller="scale_probe")
            @test keep_sc == [true, true, true]
            @test isempty(omit_sc)
            @test cond_sc < 10.0
        end

        # Underdetermined matrix reports Inf condition number and invalid mode throws
        @test _MEM_U._equilibrated_cond(randn(Xoshiro(1182), 2, 5)) == Inf
        @test_throws ArgumentError _MEM_U._resolve_collinearity(X_ns, ["c", "x1", "x2"], :invalid)
        _, omit_z, cond_z = _MEM_U._detect_collinear_columns(hcat(ones(5), zeros(5)), ["c", "z"])
        @test omit_z == ["z"]
        @test cond_z == Inf
    end
end
