# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using Random
using LinearAlgebra
using Statistics

@testset "LP-FEVD (Gorodnichenko & Lee 2019)" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    # Symmetric 2-shock VAR(1): true FEVD of y2 wrt shock 1 is EXACTLY 0.500 at every horizon!
    # (Exact MV2-C06 diagnostic where old :r2 gave 0.329 and :lp_a gave 0.607 / bc 0.758.)
    Y_sym = let rng = Xoshiro(3101)
        dgp_var(rng; A=[0.0 0.0; 0.0 0.9], B0=[1.0 0.0; 1.0 1.0], T=2500).Y
    end
    slp_sym = estimate_structural_lp(Y_sym, 4; method=:cholesky, var_lags=1, lags=2)

    # Asymmetric horizon-varying VAR(1): at h=0 cross-FEVD of y2 wrt shock 1 is 0.0,
    # while at h=1 (2-step f_{t+1|t-1}) true cross-FEVD is 0.8^2 / (1 + 0.8^2 + 0.5^2) = 0.3386!
    # (Catches Bug F3 horizon off-by-one in _var_theoretical_fevd.)
    A_asym = [0.5 0.0; 0.8 0.5]
    B0_asym = [1.0 0.0; 0.0 1.0]
    Y_asym = let rng = Xoshiro(3102)
        dgp_var(rng; A=A_asym, B0=B0_asym, T=1800).Y
    end
    slp_asym = estimate_structural_lp(Y_asym, 4; method=:cholesky, var_lags=1, lags=2)

    # Diagonal 3-var AR(1) for fast branch, reporting & MC honesty checks
    Y_diag = let rng = Xoshiro(42)
        dgp_var(rng; A=0.3 .* Matrix{Float64}(I, 3, 3), B0=Matrix{Float64}(I, 3, 3), T=180).Y
    end
    slp_diag = estimate_structural_lp(Y_diag, 8; method=:cholesky, lags=2)

    # =========================================================================
    # Pillar 1: MV2-C06 Population Consistency Across :r2, :lp_a, :lp_b & Bootstrap
    # =========================================================================
    @testset "1. Symmetric 2-shock VAR(1): :r2, :lp_a, :lp_b all recover 0.500 (MV2-C06)" begin
        f_r2 = fevd(slp_sym, 4; method=:r2, bias_correct=true, n_boot=30, seed=11)
        f_lpa = fevd(slp_sym, 4; method=:lp_a, bias_correct=true, n_boot=30, seed=11)
        f_lpb = fevd(slp_sym, 4; method=:lp_b, bias_correct=true, n_boot=30, seed=11)

        for f in (f_r2, f_lpa, f_lpb)
            @test f isa LPFEVD{Float64}
            @test size(f.proportions) == (2, 2, 4)
            @test all(0 .<= f.proportions .<= 1)
            @test all(0 .<= f.bias_corrected .<= 1)
            # Raw and bias-corrected shares of y2 wrt shock 1 recover 0.500 at h = 1, 2
            @test isapprox(f.proportions[2, 1, 1], 0.5; atol=0.07)
            @test isapprox(f.proportions[2, 1, 2], 0.5; atol=0.08)
            @test isapprox(f.bias_corrected[2, 1, 1], 0.5; atol=0.08)
            # Shares across shock 1 and shock 2 sum close to 1.0 (not 0.71 or 1.29!)
            @test isapprox(f.proportions[2, 1, 1] + f.proportions[2, 2, 1], 1.0; atol=0.10)
            # Ordered valid bootstrap CIs
            @test all(0 .<= f.ci_lower .<= f.ci_upper .<= 1)
            @test all(f.se .>= 0)
        end
    end

    @testset "2. Horizon-aligned VAR bootstrap truth (Bug F3) & 3-var VAR parity" begin
        true_asym = true_var_fevd(A_asym, B0_asym, 5)  # (5, 2, 2); index h+1 is (h+1)-step
        f_a_r2 = fevd(slp_asym, 4; method=:r2, bias_correct=true, n_boot=30, seed=21)
        f_a_lpa = fevd(slp_asym, 4; method=:lp_a, bias_correct=true, n_boot=30, seed=21)
        # At h = 1 (2-step), true cross-FEVD of y2 wrt shock 1 is ~0.3386 (NOT 0.0 at h=0!)
        @test isapprox(f_a_r2.proportions[2, 1, 1], true_asym[2, 2, 1]; atol=0.08)
        @test isapprox(f_a_r2.bias_corrected[2, 1, 1], true_asym[2, 2, 1]; atol=0.09)
        @test isapprox(f_a_lpa.bias_corrected[2, 1, 1], true_asym[2, 2, 1]; atol=0.09)

        # Non-identity 3-var B0 design recovers true_var_fevd across horizons (DGP-05 #794)
        A3 = [0.5 0.1 0.0; 0.1 0.4 0.1; 0.0 0.1 0.3]
        B0_3 = [0.6 0.0 0.0; 0.2 0.5 0.0; 0.1 0.15 0.4]
        Y3 = let rng = Xoshiro(205); dgp_var(rng; A=A3, B0=B0_3, T=1500).Y; end
        slp3 = estimate_structural_lp(Y3, 8; method=:cholesky, lags=2)
        f3 = fevd(slp3, 8; method=:r2, n_boot=0)
        truth3 = true_var_fevd(A3, B0_3, 9)
        @test maximum(abs, f3.proportions - permutedims(truth3[2:9, :, :], (2, 3, 1))) < 0.15
    end

    # =========================================================================
    # Pillar 2 & 3: Scale Invariance, Method Sensitivity & Edge Cases
    # =========================================================================
    @testset "3. Scale invariance, method separation & bootstrap options" begin
        # Rescaling Y -> 50Y leaves FEVD proportions invariant
        slp_scaled = estimate_structural_lp(50.0 .* Y_diag, 6; method=:cholesky, lags=2)
        f_orig = fevd(slp_diag, 6; method=:r2, n_boot=0)
        f_scal = fevd(slp_scaled, 6; method=:r2, n_boot=0)
        @test isapprox(f_orig.proportions, f_scal.proportions; atol=1e-8)

        # Zero-spillover diagonal DGP: own-shock shares high, cross-shock shares low
        f_r2 = fevd(slp_diag, 8; method=:r2, n_boot=0)
        f_lpa = fevd(slp_diag, 8; method=:lp_a, n_boot=0)
        f_lpb = fevd(slp_diag, 8; method=:lp_b, n_boot=0)
        for f in (f_r2, f_lpa, f_lpb)
            @test all(f.proportions[i, i, h] > 0.70 for i in 1:3, h in 1:8)
            @test all(f.proportions[i, j, h] < 0.25 for i in 1:3, j in 1:3, h in 1:8 if i != j)
        end
        @test f_r2.proportions != f_lpa.proportions || f_r2.proportions != f_lpb.proportions

        # No bootstrap: bias_corrected == proportions, se == 0
        @test isapprox(f_r2.bias_corrected, f_r2.proportions)
        @test all(iszero, f_r2.se)

        # bias_correct=false with bootstrap: preserves raw proportions while computing SEs
        f_nbc = fevd(slp_diag, 4; method=:r2, bias_correct=false, n_boot=25, seed=31)
        @test f_nbc.bias_correction == false
        @test isapprox(f_nbc.bias_corrected, f_nbc.proportions)
        @test any(f_nbc.se .> 0)

        # Explicit var_lags, horizon capping, seed reproducibility & conf_level monotonicity
        f_cap = fevd(slp_diag, 20; method=:r2, n_boot=0)
        @test f_cap.horizon == 8
        f_vl = fevd(slp_diag, 4; method=:lp_b, n_boot=25, var_lags=2, seed=32)
        @test f_vl.n_boot == 25 && all(0 .<= f_vl.bias_corrected .<= 1)
        f_90 = fevd(slp_diag, 4; n_boot=35, conf_level=0.90, seed=33)
        f_99 = fevd(slp_diag, 4; n_boot=35, conf_level=0.99, seed=33)
        @test mean(f_99.ci_upper .- f_99.ci_lower) >= mean(f_90.ci_upper .- f_90.ci_lower)
        f_90_dup = fevd(slp_diag, 4; n_boot=35, conf_level=0.90, seed=33)
        @test f_90.ci_lower == f_90_dup.ci_lower
    end

    # =========================================================================
    # Pillar 5 & 6: MC Honesty (#244), Display, Tables & Validation Sweep
    # =========================================================================
    @testset "4. MC honesty (#244), reporting & validation sweep" begin
        Y2 = Y_diag[1:120, 1:2]
        slp2 = estimate_structural_lp(Y2, 4; method=:cholesky, lags=2)
        nb = 25
        fb = fevd(slp2, 4; n_boot=nb, seed=44)
        @test fb.n_requested == nb * 2 * 2
        @test fb.n_effective + fb.n_failed == fb.n_requested
        @test 0 <= fb.n_failed <= fb.n_requested

        f0 = fevd(slp2, 4; n_boot=0)
        @test (f0.n_requested, f0.n_effective, f0.n_failed) == (0, 0, 0)

        # Reporting / show / long_table + dropped-draw display
        @test occursin("LP-FEVD", sprint(show, f0))
        @test occursin("VAR bootstrap", sprint(show, fb))
        buf = IOBuffer(); report(buf, fb)
        @test occursin("LP-FEVD", String(take!(buf)))
        df = long_table(fb)
        @test :lower in propertynames(df) && :upper in propertynames(df)

        z = zeros(2, 2, 3)
        f_drop = M.LPFEVD{Float64}(z, z, z, z, z, :r2, 3, 60, 0.95, true, ["y1", "y2"], ["s1", "s2"], 120, 80, 40)
        s_drop = sprint(show, f_drop)
        @test occursin("Effective draws", s_drop) && occursin("80/120", s_drop) && occursin("40 dropped", s_drop)
        f_clean = M.LPFEVD{Float64}(z, z, z, z, z, :r2, 3, 60, 0.95, true, ["y1", "y2"], ["s1", "s2"], 120, 120, 0)
        @test !occursin("Effective draws", sprint(show, f_clean))

        # Legacy 12-arg constructor removed (#993) & validation errors
        @test_throws MethodError M.LPFEVD{Float64}(z, z, z, z, z, :r2, 4, 50, 0.95, true, ["y1", "y2"], ["s1", "s2"])
        @test_throws ArgumentError fevd(slp2, 4; method=:bogus)
        @test_throws ArgumentError fevd(slp2, 0; n_boot=0)
        @test_throws ArgumentError fevd(slp2, 4; n_boot=-5)
        @test_throws ArgumentError fevd(slp2, 4; conf_level=1.5)
    end

    @testset "5. EMP-104: bias_correct=false centers bootstrap CIs on raw proportions" begin
        rng = Xoshiro(104)
        Y_bc = dgp_var(rng; A=[0.6 0.1 0.0; 0.2 0.5 0.1; 0.0 0.15 0.4],
                       B0=[1.0 0.0 0.0; 0.3 0.8 0.0; 0.1 0.2 0.7], T=120).Y
        slp_bc = estimate_structural_lp(Y_bc, 5; method=:cholesky, lags=2)
        f_bc = fevd(slp_bc, 5; method=:r2, bias_correct=true, n_boot=40, conf_level=0.68, seed=104)
        f_raw = fevd(slp_bc, 5; method=:r2, bias_correct=false, n_boot=40, conf_level=0.68, seed=104)

        @test f_raw.bias_correction == false
        @test f_raw.bias_corrected == f_raw.proportions
        @test f_raw.se == f_bc.se
        # When bias correction shifts point estimates, CIs must shift correspondingly (not be identical)
        @test maximum(abs, f_bc.bias_corrected .- f_raw.proportions) > 1e-4
        @test !(f_raw.ci_lower == f_bc.ci_lower && f_raw.ci_upper == f_bc.ci_upper)
        # Raw proportions should lie inside their own 68% CIs (allowing rare extreme-skew draws)
        inside_raw = count(i -> f_raw.ci_lower[i] <= f_raw.proportions[i] <= f_raw.ci_upper[i],
                           eachindex(f_raw.proportions))
        @test inside_raw >= Int(floor(0.95 * length(f_raw.proportions)))
    end

    @testset "6. #1174 LP-FEVD :lp_b h+2 DoF residual variance & _simulate_from_var DoF" begin
        # Exact Pillar 1 identity: sum(abs2, vtilde) / (T_lp - h - 2) vs biased var(vtilde)
        let rng = Xoshiro(117402)
            T_lp, h_t, t_start = 25, 10, 2
            shock = randn(rng, T_lp + h_t + 3)
            f_hat = randn(rng, T_lp)
            Z = hcat(ones(T_lp), [shock[t_start + i - 1 + h_t - j] for i in 1:T_lp, j in 0:h_t])
            vtilde = f_hat - Z * (Z \ f_hat)
            exact_dof_var = sum(abs2, vtilde) / (T_lp - h_t - 2)
            got_var = M._r2_residual_variance(f_hat, shock, t_start, h_t)
            @test isapprox(got_var, exact_dof_var; atol=1e-12)
            @test got_var > 1.5 * var(vtilde)
        end

        # Pillar 4 finite-sample bias check: bivariate VAR(1), T = 70, H = 12, R = 40
        A_b = [0.6 0.0; 0.5 0.5]
        B0_b = [1.0 0.0; 0.4 0.9]
        true_h12 = true_var_fevd(A_b, B0_b, 13)[13, 2, 1]
        vals_h12 = let rng = Xoshiro(117403)
            [begin
                Y_r = dgp_var(rng; A=A_b, B0=B0_b, T=70).Y
                slp_r = estimate_structural_lp(Y_r, 12; method=:cholesky, var_lags=1, lags=1)
                fevd(slp_r, 12; method=:lp_b, n_boot=0).proportions[2, 1, 12]
            end for _ in 1:40]
        end
        @test abs(mean(vals_h12) - true_h12) < 0.08

        # _simulate_from_var applies T_eff / (T_eff - k) DoF adjustment to model.Sigma
        let rng = Xoshiro(117404)
            Y_sv = dgp_var(rng; A=0.3 .* Matrix{Float64}(I, 2, 2), B0=Matrix{Float64}(I, 2, 2), T=22).Y
            vm_sv = estimate_var(Y_sv, 2)  # T_eff = 20, k = 5 -> dof_factor = 4/3
            k_sv = size(vm_sv.B, 1)
            T_eff_sv = size(vm_sv.U, 1)
            dof_f = T_eff_sv / (T_eff_sv - k_sv)
            W_sim = M._simulate_from_var(vm_sv, 20000; burn=200, rng=Xoshiro(117405))
            # Extract empirical one-step innovations using known vm_sv.B
            X_sim = hcat(ones(20000 - 2), W_sim[2:end-1, :], W_sim[1:end-2, :])
            E_sim = W_sim[3:end, :] - X_sim * vm_sv.B
            cov_sim = (E_sim' * E_sim) / size(E_sim, 1)
            @test isapprox(cov_sim, dof_f .* vm_sv.Sigma; rtol=0.06)
        end
    end
end
