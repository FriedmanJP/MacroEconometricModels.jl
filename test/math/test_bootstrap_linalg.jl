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

const _MEM_BL = MacroEconometricModels

@testset "Linear Algebra, Bootstrap & Particle-Filter Primitives" begin
    rng = Xoshiro(12345)

    # ==========================================================================
    # Robust Inverse
    # ==========================================================================

    @testset "Robust Inverse" begin
        # Regular invertible matrix
        A = [1.0 0.5; 0.5 1.0]
        A_inv = _MEM_BL.robust_inv(A)
        @test A * A_inv ≈ I(2) atol=1e-10

        # Near-singular matrix (should use pseudo-inverse)
        B = [1.0 1.0; 1.0 1.0 + 1e-12]
        B_inv = _MEM_BL.robust_inv(B)
        @test all(isfinite.(B_inv))

        # Singular diagonal matrix (exact closed-form pinv)
        S = [1.0 0.0; 0.0 0.0]
        S_inv = _MEM_BL.robust_inv(S; silent=true)
        @test size(S_inv) == (2, 2)
        @test isfinite(S_inv[1, 1])
        @test S_inv ≈ [1.0 0.0; 0.0 0.0]

        # Integer matrices (should convert to Float64)
        C = [2 1; 1 2]
        C_inv = _MEM_BL.robust_inv(C)
        @test C_inv isa Matrix{Float64}
        @test Float64.(C) * C_inv ≈ I(2) atol=1e-10

        A_int = [1 2; 3 4]
        @test size(_MEM_BL.robust_inv(A_int)) == (2, 2)
    end

    @testset "robust_inv near-singular guard + narrowed catch (T056)" begin
        # (1) benign matrix ⇒ returns the raw inverse, emits no warning
        A = [2.0 1.0; 1.0 2.0]
        @test_nowarn _MEM_BL.robust_inv(A)
        @test _MEM_BL.robust_inv(A) == inv(A)

        # (2) invertible-but-near-singular (κ≈4e14 ≫ 1/sqrt(eps)) ⇒ pinv at rtol=sqrt(eps)
        B = [1.0 1.0; 1.0 1.0 + 1e-14]
        @test _MEM_BL.robust_inv(B; silent=true) == pinv(B; rtol=sqrt(eps(Float64)))

        # (3) rcond_tol=0 disables the guard ⇒ raw inverse even when near-singular
        @test _MEM_BL.robust_inv(B; rcond_tol=0.0) == inv(B)

        # (4) exactly singular ⇒ narrowed catch path ⇒ finite pinv
        C = [1.0 2.0; 2.0 4.0]
        @test all(isfinite, _MEM_BL.robust_inv(C; silent=true))
        @test _MEM_BL.robust_inv(C; silent=true) ≈ [0.04 0.08; 0.08 0.16]

        # (5) Pure unit-scale mismatch (raw κ > 1e12, equilibrated κ < 10) ⇒ exact equilibrated
        # inverse with zero warning and wrapper preservation (Symmetric/Hermitian)
        A0 = [2.0 0.7 -0.4; 0.7 1.8 0.3; -0.4 0.3 1.5]
        D = Diagonal([1e-3, 1.0, 1e3])
        A_sc = D * A0 * D
        A_sc_inv_exact = inv(D) * inv(A0) * inv(D)
        Ai_gen = @test_nowarn _MEM_BL.robust_inv(A_sc)
        @test Ai_gen ≈ A_sc_inv_exact rtol = 1e-10
        @test A_sc * Ai_gen ≈ I(3) atol = 1e-10

        Ai_sym = @test_nowarn _MEM_BL.robust_inv(Symmetric(A_sc))
        @test Ai_sym isa Symmetric
        @test Matrix(Ai_sym) ≈ A_sc_inv_exact rtol = 1e-10

        Ai_herm = @test_nowarn _MEM_BL.robust_inv(Hermitian(A_sc))
        @test Ai_herm isa Hermitian
        @test Matrix(Ai_herm) ≈ A_sc_inv_exact rtol = 1e-10

        # Genuine collinearity still warns even after equilibration
        @test_logs (:warn, r"near-singular") _MEM_BL.robust_inv(B)

        # (6) Rank-deficient projected Gram matrix with O(eps * amax) null-row round-off noise
        # must NOT scale up noise rows in equilibration; must fall back cleanly to pinv
        let rng = Xoshiro(50021)
            W_p = hcat(ones(200), randn(rng, 200))
            Z_p = hcat(W_p, randn(rng, 200, 2))
            Zt_p = Z_p - W_p * ((W_p' * W_p) \ (W_p' * Z_p))
            G_p = Zt_p' * Zt_p
            Gi_p = _MEM_BL.robust_inv(G_p; silent=true)
            @test Gi_p ≈ pinv(G_p; rtol=eps(Float64)^(3/4)) atol = 1e-12
            @test maximum(abs, Gi_p[1:2, :]) < 1e-12
        end
    end

    # ==========================================================================
    # Safe Cholesky Decomposition
    # ==========================================================================

    @testset "Safe Cholesky Decomposition" begin
        # Positive definite matrix
        A_pd = [4.0 2.0; 2.0 3.0]
        L = _MEM_BL.safe_cholesky(A_pd)
        @test L * L' ≈ A_pd atol=1e-10
        @test istril(L)

        # Nearly positive semi-definite (needs jitter)
        eigenvals = [1.0, 1e-14]
        Q = qr(randn(rng, 2, 2)).Q
        A_npsd = Q * Diagonal(eigenvals) * Q'
        A_npsd = (A_npsd + A_npsd') / 2
        L_npsd = _MEM_BL.safe_cholesky(A_npsd; silent=true)
        @test all(isfinite.(L_npsd))

        # Rank-deficient 3x3 diagonal PSD matrix
        A_psd3 = Diagonal([1.0, 1.0, 0.0]) |> Matrix
        L_psd3 = _MEM_BL.safe_cholesky(A_psd3; silent=true)
        @test size(L_psd3) == (3, 3)
        @test all(isfinite, L_psd3)

        # Custom jitter
        A_custom = [1.0 0.9999; 0.9999 1.0]
        L_custom = _MEM_BL.safe_cholesky(A_custom; rel_jitter=1e-6)
        @test all(isfinite.(L_custom))
    end

    @testset "safe_cholesky scale-relative jitter (T057)" begin
        # (1) small-magnitude rank-1 matrix ⇒ jitter ∝ scale (~1e-16), NOT the old fixed 1e-8
        A = 1e-6 .* [1.0 1.0; 1.0 1.0]
        L, j = _MEM_BL.safe_cholesky_jitter(A; silent=true)
        @test 0 < j < 1e-12
        @test j < 1e-8
        @test norm(L * L' - A) < 1e-12
        @test istril(L)

        # (2) PD matrix ⇒ zero jitter, exact factor, wrapper agrees
        B = [4.0 2.0; 2.0 3.0]
        L2, j2 = _MEM_BL.safe_cholesky_jitter(B)
        @test j2 == 0.0
        @test L2 == cholesky(Hermitian(B)).L
        @test _MEM_BL.safe_cholesky(B) == L2

        # (3) equivariance: applied jitter scales with the matrix, j(c·M) == c·j(M)
        M = [1.0 1.0; 1.0 1.0]
        _, jM = _MEM_BL.safe_cholesky_jitter(M; silent=true)
        c = 1e6
        _, jcM = _MEM_BL.safe_cholesky_jitter(c .* M; silent=true)
        @test jM > 0
        @test jcM ≈ c * jM rtol = 1e-8
    end

    @testset "safe_cholesky Warning (Issue #23)" begin
        A = [1.0 1.0; 1.0 1.0]  # singular, rank-1
        L = @test_logs (:warn, r"required jitter") _MEM_BL.safe_cholesky(A)
        @test size(L) == (2, 2)
        @test all(isfinite.(L))

        B = [2.0 0.5; 0.5 2.0]
        L2 = @test_nowarn _MEM_BL.safe_cholesky(B)
        @test size(L2) == (2, 2)
        @test L2 * L2' ≈ B atol=1e-10
    end

    @testset "DIAG-04 (#981) ForwardDiff Dual safe_cholesky" begin
        # 1. Positive-definite Dual matrix: exact Jacobian vs central finite differences
        f_chol(v) = vec(_MEM_BL.safe_cholesky([v[1] v[2]; v[2] v[3]]))
        x0 = [4.0, 1.2, 3.0]
        J_ad = ForwardDiff.jacobian(f_chol, x0)
        h = 1e-6
        J_fd = hcat([(f_chol(x0 .+ h .* e) .- f_chol(x0 .- h .* e)) ./ (2h) for e in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])]...)
        @test J_ad ≈ J_fd atol = 1e-8

        # 2. Rank-deficient PSD Dual matrix succeeds with dual-preserving jitter
        f_psd(v) = _MEM_BL.safe_cholesky([v[1]^2 v[1]*v[2]; v[1]*v[2] v[2]^2]; silent=true)
        res_dual = ForwardDiff.jacobian(v -> vec(f_psd(v)), [1.0, 1.0])
        @test all(isfinite, res_dual)
        L_psd = @test_logs (:warn, r"required jitter") _MEM_BL.safe_cholesky(
            ForwardDiff.Dual.(Float64[1.0 1.0; 1.0 1.0], Ref(ForwardDiff.Partials((1.0, 0.0)))); silent=false)
        @test all(x -> isfinite(ForwardDiff.value(x)) && all(isfinite, ForwardDiff.partials(x)), L_psd)

        # 3. Indefinite Dual matrix throws SingularSystemError with cond
        A_bad = ForwardDiff.Dual.(Float64[-10.0 0.0; 0.0 -10.0], Ref(ForwardDiff.Partials((1.0,))))
        err = try
            _MEM_BL.safe_cholesky(A_bad; silent=true)
            nothing
        catch e
            e
        end
        @test err isa SingularSystemError
        @test err.cond !== nothing && err.cond ≈ 1.0
    end

    # ==========================================================================
    # Safe Log Determinant
    # ==========================================================================

    @testset "Safe Log Determinant" begin
        # Identity and positive definite matrices
        @test _MEM_BL.logdet_safe([1.0 0.0; 0.0 1.0]) ≈ 0.0
        A_pd = [4.0 2.0; 2.0 3.0]
        ld = _MEM_BL.logdet_safe(A_pd)
        @test ld ≈ log(det(A_pd)) atol=1e-10

        # Nearly singular matrix
        A_sing = [1.0 1.0; 1.0 1.0 + 1e-15]
        ld_sing = _MEM_BL.logdet_safe(A_sing)
        @test isfinite(ld_sing) || ld_sing == -Inf
    end

    @testset "logdet_safe pseudo-fallback warns (T062 C-13)" begin
        A = [1.0 0.0; 0.0 -1.0]
        @test _MEM_BL.logdet_safe(A) == 0.0
        @test_logs (:warn,) match_mode = :any _MEM_BL.logdet_safe(A)
        @test @test_nowarn(_MEM_BL.logdet_safe(Matrix{Float64}(I, 3, 3))) == 0.0
    end

    # ==========================================================================
    # Wild & Block Bootstrap Helpers
    # ==========================================================================

    @testset "wild & BJT (2016) position-centered moving-block bootstrap (TC-M11)" begin
        @test _MEM_BL._default_block_length(1) == 1
        @test _MEM_BL._default_block_length(1000) == ceil(Int, cbrt(1000))
        rng = Xoshiro(7)
        w_r = _MEM_BL._wild_weights(rng, 20, :rademacher, Float64)
        @test length(w_r) == 20 && all(abs.(w_r) .≈ 1)
        w_m = _MEM_BL._wild_weights(Xoshiro(8), 50, :mammen, Float64)
        @test length(w_m) == 50 && isapprox(mean(w_m), 0.0; atol=0.5)
        @test_throws ArgumentError _MEM_BL._wild_weights(rng, 4, :bogus, Float64)

        # Pillar 1 & 3 (TC-M11): Exact BJT (2016) position-wise centering removes O(ℓ/T)
        # endpoint under-sampling bias so E*[U*_t] == mean(U) identically for EVERY row t.
        U_end = randn(Xoshiro(1101), 20, 2)
        U_end[1, :] .= [50.0, -30.0]            # severe endpoint outlier
        U_zero = U_end .- mean(U_end; dims=1)   # exact zero column mean
        ell = 5
        last_start = size(U_zero, 1) - ell + 1  # = 16
        shifts = _MEM_BL._mbb_position_shifts(U_zero, ell)
        @test size(shifts) == (ell, 2)
        # Exact bootstrap expectation over all 16 starts at every position r ∈ 1:ell
        for r in 1:ell, j in 1:2
            exact_e = mean(U_zero[s + r - 1, j] - shifts[r, j] for s in 1:last_start)
            @test isapprox(exact_e, 0.0; atol=1e-12)
        end
        # Uncentered position r=2..5 would have huge bias -50/16 ≈ -3.125; BJT kills it!
        @test abs(shifts[2, 1]) > 1.8

        # Non-zero mean preservation: E*[X*_t] == x_bar exactly
        U_shift = U_zero .+ [7.5 -4.2]
        shifts_s = _MEM_BL._mbb_position_shifts(U_shift, ell)
        for r in 1:ell, j in 1:2
            exact_e = mean(U_shift[s + r - 1, j] - shifts_s[r, j] for s in 1:last_start)
            @test isapprox(exact_e, mean(U_shift[:, j]); atol=1e-12)
        end

        # Pillar 4: Compact MC verification that E*[U*_t] == mean(U) across R = 2000 draws
        # on uncentered _resample_residuals_with_z (center=false, dof_adjust=false)
        R_mc = 2000
        z_end = copy(U_zero[:, 1]) .+ 3.0
        acc_U = zeros(20, 2)
        acc_z = zeros(20)
        let rng = Xoshiro(1102)
            for _ in 1:R_mc
                Ub, zb = _MEM_BL._resample_residuals_with_z(U_shift, z_end, :block, rng;
                                                            block_length=ell, center=false, dof_adjust=false)
                acc_U .+= Ub
                acc_z .+= zb
            end
        end
        mean_U = acc_U ./ R_mc
        mean_z = acc_z ./ R_mc
        @test maximum(abs, mean_U[:, 1] .- 7.5) < 1.2   # uncentered bias would be > 2.5!
        @test abs(mean_U[2, 1] - 7.5) < 0.5 * abs(shifts[2, 1])
        @test maximum(abs, mean_U[:, 2] .- (-4.2)) < 0.9
        @test maximum(abs, mean_z .- 3.0) < 1.2

        # Default center=true centers both U_shift and z_end around zero (Pillar 1 & 4)
        Ub_c, zb_c = _MEM_BL._resample_residuals_with_z(U_shift, z_end, :block, Xoshiro(1108); block_length=ell)
        Ub_z, zb_z = _MEM_BL._resample_residuals_with_z(U_zero, U_zero[:, 1], :block, Xoshiro(1108);
                                                        block_length=ell, center=false, dof_adjust=false)
        @test Ub_c ≈ Ub_z atol = 1e-12
        @test zb_c ≈ zb_z atol = 1e-12
        acc_Uc = zeros(20, 2)
        acc_zc = zeros(20)
        let rng = Xoshiro(1102)
            for _ in 1:R_mc
                Ub, zb = _MEM_BL._resample_residuals_with_z(U_shift, z_end, :block, rng; block_length=ell)
                acc_Uc .+= Ub
                acc_zc .+= zb
            end
        end
        mean_Uc = acc_Uc ./ R_mc
        mean_zc = acc_zc ./ R_mc
        @test maximum(abs, mean_Uc[:, 1]) < 1.2
        @test abs(mean_Uc[2, 1]) < 0.5 * abs(shifts[2, 1])
        @test maximum(abs, mean_Uc[:, 2]) < 0.9
        @test maximum(abs, mean_zc) < 1.2

        # Pillar 2: ell=1 reduces to zero shift (i.i.d.), scale equivariance, Float32 preservation
        @test all(iszero, _MEM_BL._mbb_position_shifts(U_shift, 1))
        Ub1 = _MEM_BL._resample_residuals(U_shift, :block, Xoshiro(1103); block_length=ell)
        Ub100 = _MEM_BL._resample_residuals(100.0 .* U_shift, :block, Xoshiro(1103); block_length=ell)
        @test Ub100 ≈ 100.0 .* Ub1 rtol = 1e-11
        # Within-block autocorrelation preserved on AR(1)
        x_ar = dgp_arima(Xoshiro(1104); phi=[0.85], T=300).y
        Ub_ar = vec(_MEM_BL._resample_residuals(reshape(x_ar, :, 1), :block, Xoshiro(1105); block_length=15))
        @test cor(Ub_ar[2:end], Ub_ar[1:end-1]) > 0.6

        # Float32, _resample_uz, empty matrix & error sweeps (Pillar 6)
        U32 = Float32.(U_shift)
        for sch in (:iid, :wild, :block)
            R32 = _MEM_BL._resample_residuals(U32, sch, Xoshiro(1106); block_length=4)
            @test eltype(R32) == Float32 && size(R32) == size(U32)
            Ru, Rz = _MEM_BL._resample_uz(U_shift, U_zero, sch, Xoshiro(1106); block_length=4)
            @test size(Ru) == size(U_shift) && size(Rz) == size(U_zero)
        end
        @test size(_MEM_BL._resample_residuals(zeros(0, 2), :block, Xoshiro(1107))) == (0, 2)
        @test_throws ArgumentError _MEM_BL._resample_residuals(U_shift, :block, rng; block_length=-1)
        @test_throws ArgumentError _MEM_BL._resample_residuals(U_shift, :bogus, rng)
        @test_throws ArgumentError _MEM_BL._resample_residuals_with_z(U_shift, z_end[1:5], :block, rng)
        @test_throws ArgumentError _MEM_BL._resample_residuals_with_z(U_shift, z_end, :block, rng; block_length=-2)
        @test_throws ArgumentError _MEM_BL._resample_residuals_with_z(U_shift, z_end, :bogus, rng)
        @test_throws ArgumentError _MEM_BL._resample_uz(U_shift, zeros(5, 2), :iid, rng)
    end

    # ==========================================================================
    # Particle-Filter Kron Buffer Bounds Guards (#254 G-19)
    # ==========================================================================

    @testset "particle-filter kron buffer bounds guards (#254 G-19)" begin
        kb  = _MEM_BL._fill_kron_buffer!
        kb3 = _MEM_BL._fill_kron3_buffer!
        V = randn(Xoshiro(1451), 3, 4)  # nv=3, N=4
        # correctly sized buffers do not throw
        @test (kb(zeros(9, 4), V, 3);  true)  # nv^2 = 9
        @test (kb3(zeros(27, 4), V, 3); true) # nv^3 = 27
        # mis-sized buffers raise a clean DimensionMismatch instead of corrupting memory
        @test_throws DimensionMismatch kb(zeros(4, 4), V, 3)     # too few rows
        @test_throws DimensionMismatch kb(zeros(9, 2), V, 3)     # too few cols
        @test_throws DimensionMismatch kb(zeros(9, 4), randn(Xoshiro(1452), 2, 4), 3)  # V too small
        @test_throws DimensionMismatch kb3(zeros(10, 4), V, 3)
    end
end
