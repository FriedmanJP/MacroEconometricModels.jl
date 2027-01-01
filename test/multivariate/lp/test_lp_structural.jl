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
using Logging

@testset "Structural Local Projections (Plagborg-Møller & Wolf 2021)" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    A2 = [0.5 0.0; 0.2 0.5]
    B0_2 = [1.0 0.0; 0.6 0.8]
    Y_var2 = let rng = Xoshiro(2101)
        dgp_var(rng; A=A2, B0=B0_2, T=1200).Y
    end

    A3 = [0.5 0.1 0.0; 0.1 0.4 0.1; 0.0 0.1 0.3]
    B0_3 = [0.6 0.0 0.0; 0.2 0.5 0.0; 0.1 0.15 0.4]
    Y_var3 = let rng = Xoshiro(2102)
        dgp_var(rng; A=A3, B0=B0_3, T=1200).Y
    end

    Y_med = let rng = Xoshiro(2103)
        dgp_var(rng; A=0.3 .* Matrix{Float64}(I, 3, 3), B0=Matrix{Float64}(I, 3, 3), T=200).Y
    end

    Y_pers = let rng = Xoshiro(1038)
        dgp_var(rng; A=diagm([0.92, 0.85, 0.96]),
                B0=[1.0 0.0 0.0; 0.2 0.8 0.0; 0.1 0.15 0.7], T=240).Y
    end

    # Non-Gaussian VAR(1) for FastICA bootstrap alignment (MV2-H13)
    Y_ng = let rng = Xoshiro(2104)
        T_ng = 350
        # Centered skewed shocks (Exponential(1) - 1) so FastICA identifies Q cleanly
        E = -log.(rand(rng, T_ng, 2)) .- 1.0
        B0_ng = [1.0 0.4; -0.3 0.9]
        A_ng = [0.5 0.1; 0.0 0.4]
        Y_sim = zeros(T_ng, 2)
        for t in 2:T_ng
            Y_sim[t, :] = A_ng * Y_sim[t - 1, :] + B0_ng * E[t, :]
        end
        Y_sim
    end

    slp_var2 = estimate_structural_lp(Y_var2, 6; method=:cholesky, var_lags=1, lags=2)
    slp_med = estimate_structural_lp(Y_med, 10; method=:cholesky, lags=4)

    # =========================================================================
    # Pillar 1: MV2-C05 (h = 0 impact B0 + VAR HD match) & BONUS-SL-01
    # =========================================================================
    @testset "1. h = 0 impact B0, full horizon recovery & HD parity (MV2-C05)" begin
        # Size is (H + 1) × n × n covering h = 0, 1, ..., H
        @test slp_var2 isa StructuralLP{Float64}
        @test size(slp_var2.irf.values) == (7, 2, 2)
        @test size(slp_var2.se) == (7, 2, 2)
        @test slp_var2.irf.horizon == 7
        @test slp_var2.irf.ci_type == :analytical
        @test all(slp_var2.irf.ci_lower .<= slp_var2.irf.values .<= slp_var2.irf.ci_upper)
        @test isapprox(slp_var2.Q, Matrix{Float64}(I, 2, 2); atol=1e-12)

        # Row 1 MUST be impact h = 0 (B0), NOT A * B0!
        B0_hat = cholesky_factor(slp_var2.var_model) * slp_var2.Q
        @test isapprox(slp_var2.irf.values[1, :, :], B0_hat; atol=0.08)
        @test isapprox(slp_var2.irf.values[1, :, :], B0_2; atol=0.12)
        # Row 2 is h = 1 (A * B0)
        @test isapprox(slp_var2.irf.values[2, :, :], A2 * B0_2; atol=0.12)

        # Full horizon match against true_var_irf on 3-var non-identity B0 system
        slp3 = estimate_structural_lp(Y_var3, 10; method=:cholesky, lags=2)
        truth3 = true_var_irf(A3, B0_3, 11)  # (11, 3, 3) covering h = 0:10
        var_ir3 = irf(slp3.var_model, 11; method=:cholesky).values
        @test size(slp3.irf.values) == (11, 3, 3)
        @test maximum(abs, slp3.irf.values - truth3) < 0.12
        @test maximum(abs, slp3.irf.values - var_ir3) < 0.15

        # Historical decomposition matches VAR HD (no 1-period shift / dumped impact!)
        T_hd = 80
        hd_slp = historical_decomposition(slp_var2, T_hd)
        hd_var = historical_decomposition(slp_var2.var_model, T_hd; method=:cholesky)
        @test hd_slp isa HistoricalDecomposition{Float64}
        @test hd_slp.T_eff == T_hd
        @test size(hd_slp.contributions) == (T_hd, 2, 2)
        @test verify_decomposition(hd_slp)
        # Contributions agree tightly with full-sample VAR HD on the shared final window
        # (truncated at LP H = 6 vs VAR MA(∞), max diff ~0.20 vs 2.54 under the old 1-period shift)
        diff_aligned = maximum(abs, hd_slp.contributions[20:T_hd, :, :] - hd_var.contributions[20:T_hd, :, :])
        diff_shifted = maximum(abs, hd_slp.contributions[20:T_hd, :, :] - hd_var.contributions[19:(T_hd - 1), :, :])
        @test diff_aligned < 0.30
        @test diff_aligned < 0.25 * diff_shifted
    end

    @testset "2. BONUS-SL-01: zero collinearity when lags > var_lags" begin
        # Previously stacking Y_aug = hcat(eps, Y_eff) with lags > var_lags gave cond ≈ 1e17
        # and emitted ~40 near-singular warnings on a completely clean VAR(1).
        slp_clean = @test_logs min_level=Logging.Warn estimate_structural_lp(
            Y_var2, 6; method=:cholesky, var_lags=1, lags=4)
        @test slp_clean.lags == 4
        @test slp_clean.var_model.p == 1
        # Regressor count is 2 + n * lags (only Y_eff lagged, NOT eps)
        @test size(slp_clean.lp_models[1].B[1], 1) == 2 + 2 * 4
        @test isapprox(slp_clean.irf.values[1, :, :], B0_2; atol=0.12)

        # Verify design matrix is well-conditioned
        _, X0, _ = M.construct_lp_matrices(slp_clean.lp_models[1].Y, 1, 0, 4;
                                           response_vars=[2, 3], control_vars=[2, 3])
        @test cond(X0' * X0) < 1e4
    end

    # =========================================================================
    # Pillar 2 & 3: Scale Equivariance, Identification Schemes & Options
    # =========================================================================
    @testset "3. Scale equivariance & identification methods" begin
        # Scaling Y -> 50Y scales structural IRF and analytical SE by exact 50x
        slp_50 = estimate_structural_lp(50.0 .* Y_var2, 6; method=:cholesky, var_lags=1, lags=2)
        @test isapprox(slp_50.irf.values, 50.0 .* slp_var2.irf.values; rtol=1e-6)
        @test isapprox(slp_50.se, 50.0 .* slp_var2.se; rtol=1e-5)

        # Long-run identification: diagonal-dominant impact on diagonal AR(1)
        slp_lr = estimate_structural_lp(Y_med, 6; method=:long_run, lags=2)
        @test slp_lr.method == :long_run
        @test size(slp_lr.irf.values) == (7, 3, 3)
        imp_lr = slp_lr.irf.values[1, :, :]
        @test all(diag(imp_lr) .> 0)
        @test maximum(abs, imp_lr - Diagonal(diag(imp_lr))) < minimum(diag(imp_lr))

        # Sign restrictions
        slp_sign = estimate_structural_lp(Y_med, 6; method=:sign, lags=2,
                                          check_func=ir -> ir[1, 1, 1] > 0, rng=Xoshiro(41))
        @test slp_sign.method == :sign
        @test size(slp_sign.irf.values) == (7, 3, 3)
        @test slp_sign.irf.values[1, 1, 1] > 0

        # Non-Gaussian FastICA & White / Driscoll-Kraay cov_type + var_lags > lags
        slp_ica = estimate_structural_lp(Y_ng, 5; method=:fastica, var_lags=1, lags=2, rng=Xoshiro(42))
        @test slp_ica.method == :fastica
        @test size(slp_ica.irf.values) == (6, 2, 2)
        @test all(isfinite, slp_ica.irf.values)

        slp_wh = estimate_structural_lp(Y_med, 6; method=:cholesky, lags=2, var_lags=4, cov_type=:white)
        @test slp_wh.cov_type == :white
        @test slp_wh.lags == 2 && slp_wh.var_model.p == 4
        @test all(slp_wh.se .> 0)

        # Float32 precision preservation & parity (EMP-070 / EMP-102) + large horizon decay
        slp_f32 = estimate_structural_lp(Float32.(Y_med), 5; method=:cholesky, lags=2)
        slp_f64 = estimate_structural_lp(Y_med, 5; method=:cholesky, lags=2)
        @test slp_f32 isa StructuralLP{Float32}
        @test slp_f32.irf.values ≈ Float32.(slp_f64.irf.values) atol=1f-4

        slp_big = estimate_structural_lp(Y_med, 30; method=:cholesky, lags=2)
        @test size(slp_big.irf.values) == (31, 3, 3)
        @test maximum(abs, slp_big.irf.values[end, :, :]) < 0.35
    end

    # =========================================================================
    # Pillar 4 & 5: MV2-H13 Bootstrap SEs, _maybe_match_Q Alignment & MC Honesty
    # =========================================================================
    @testset "4. Bootstrap SEs, _maybe_match_Q alignment & MC honesty (MV2-H13, #1038, #244)" begin
        slp_anal = estimate_structural_lp(Y_pers, 12; method=:cholesky, lags=2, ci_method=:analytical)
        slp_boot = estimate_structural_lp(Y_pers, 12; method=:cholesky, lags=2,
                                          ci_method=:bootstrap, conf_level=0.90,
                                          n_boot=80, rng=Xoshiro(1038))
        @test slp_boot.irf.ci_type == :bootstrap
        @test size(slp_boot.irf.ci_lower) == (13, 3, 3)
        @test size(slp_boot.se) == (13, 3, 3)
        @test all(isfinite, slp_boot.irf.ci_lower)
        @test all(isfinite, slp_boot.irf.ci_upper)
        @test all(slp_boot.irf.ci_lower .<= slp_boot.irf.ci_upper)

        # MV2-H13: bootstrap stores actual bootstrap SEs, NOT analytical HAC SEs
        @test all(slp_boot.se .> 0)
        @test !isapprox(slp_boot.se, slp_anal.se; rtol=1e-6)

        # Bootstrap bands cleanly bracket point estimates across horizons (#1038)
        brack = mean((slp_boot.irf.ci_lower .<= slp_boot.irf.values) .&
                     (slp_boot.irf.values .<= slp_boot.irf.ci_upper))
        @test brack > 0.80
        @test slp_boot.irf.ci_lower[10, 3, 3] > 0.0

        # MV2-H13: statistical ID (:fastica) bootstrap aligns Q columns/signs via _maybe_match_Q
        slp_ica_b = estimate_structural_lp(Y_ng, 4; method=:fastica, var_lags=1, lags=2,
                                           ci_method=:bootstrap, conf_level=0.68,
                                           n_boot=40, rng=Xoshiro(2199))
        @test slp_ica_b.irf.ci_type == :bootstrap
        @test all(isfinite, slp_ica_b.se) && all(slp_ica_b.se .> 0)
        # Aligned impact diagonal should NOT scramble sign so 68% CI preserves dominant sign
        for s in 1:2
            v0 = slp_ica_b.irf.values[1, s, s]
            if abs(v0) > 0.5
                @test sign(slp_ica_b.irf.ci_lower[1, s, s]) == sign(v0) ||
                      sign(slp_ica_b.irf.ci_upper[1, s, s]) == sign(v0)
                @test slp_ica_b.se[1, s, s] < 0.6 * abs(v0)
            end
        end

        # MC honesty counts (#244) & bit-identical reproducibility
        slp_r1 = estimate_structural_lp(Y_med, 5; method=:cholesky, lags=2,
                                        ci_method=:bootstrap, n_boot=25, seed=77)
        slp_r2 = estimate_structural_lp(Y_med, 5; method=:cholesky, lags=2,
                                        ci_method=:bootstrap, n_boot=25, seed=77)
        @test slp_r1.n_requested == 25
        @test slp_r1.n_effective + slp_r1.n_failed == 25
        @test slp_r1.n_failed == slp_r2.n_failed
        @test slp_r1.irf.ci_lower == slp_r2.irf.ci_lower

        # ci_method=:none produces zero bands and zero MC counts
        slp0 = estimate_structural_lp(Y_med, 6; method=:cholesky, lags=2, ci_method=:none)
        @test slp0.irf.ci_type == :none
        @test !has_uncertainty(slp0)
        @test all(iszero, slp0.irf.ci_lower) && all(iszero, slp0.irf.ci_upper)
        @test (slp0.n_requested, slp0.n_effective, slp0.n_failed) == (0, 0, 0)
    end

    # =========================================================================
    # Pillar 6: Accessors, Reporting, Constructor & Validation Sweep
    # =========================================================================
    @testset "5. Accessors, reporting & validation sweep" begin
        @test irf(slp_med) === slp_med.irf
        @test nvars(slp_med) == 3
        @test point_estimate(slp_med) === slp_med.irf.values
        @test has_uncertainty(slp_med) == true
        bnds = uncertainty_bounds(slp_med)
        @test bnds isa Tuple && length(bnds) == 2

        buf = IOBuffer()
        show(buf, slp_med)
        out = String(take!(buf))
        @test occursin("Structural Local Projections", out)
        @test occursin("cholesky", out)

        buf2 = IOBuffer()
        report(buf2, slp_med)
        @test occursin("Structural Local Projections", String(take!(buf2)))
        @test size(long_table(slp_med), 1) == 11 * 3 * 3

        # MV2-H13: tightened T_obs guard rejects short samples cleanly before LP
        @test_throws SpecificationError estimate_structural_lp(Y_med[1:18, :], 8; var_lags=4, lags=4)
        @test_throws ArgumentError estimate_structural_lp(Y_med, 0; lags=2)
        @test_throws ArgumentError estimate_structural_lp(Y_med, 4; lags=-1)
        @test_throws ArgumentError estimate_structural_lp(Y_med, 4; ci_method=:invalid)
        @test_throws ArgumentError estimate_structural_lp(Y_med, 4; conf_level=1.2)
        # Legacy 9-arg constructor removed in v2 (#993)
        @test_throws MethodError M.StructuralLP{Float64}(
            slp_med.irf, slp_med.structural_shocks, slp_med.var_model, slp_med.Q,
            slp_med.method, slp_med.lags, slp_med.cov_type, slp_med.se, slp_med.lp_models)
    end

    @testset "6. #1169 StructuralLP bootstrap Stine DoF scaling on small-T VAR" begin
        Y_sm = let rng = Xoshiro(116907)
            dgp_var(rng; A=[0.4 0.1; 0.0 0.35], B0=[1.0 0.0; 0.4 0.8], T=40).Y
        end
        vm_sm = estimate_var(Y_sm, 2)
        T_eff_sm = size(vm_sm.U, 1)
        k_sm = 1 + 2 * 2
        U_raw_c = vm_sm.U .- mean(vm_sm.U; dims=1)
        U_pool = M._bootstrap_residual_pool(Matrix{Float64}(vm_sm.U), k_sm; center=true, dof_adjust=true)
        @test isapprox(sum(abs2, U_pool) / sum(abs2, U_raw_c), T_eff_sm / (T_eff_sm - k_sm); rtol=1e-12)

        slp_iid = estimate_structural_lp(Y_sm, 4; method=:cholesky, var_lags=2, lags=1,
                                         ci_method=:bootstrap, conf_level=0.68, n_boot=120, seed=1169)
        for i in 1:2
            @test slp_iid.irf.ci_lower[1, i, i] <= slp_iid.irf.values[1, i, i] <= slp_iid.irf.ci_upper[1, i, i]
            @test slp_iid.se[1, i, i] > 0
        end

        # Wild bootstrap branch (:external_volatility) also pools with Stine scaling
        slp_wild = estimate_structural_lp(Y_sm, 3; method=:external_volatility, var_lags=2, lags=1,
                                          regime_indicator=vcat(fill(1, 20), fill(2, 20)),
                                          ci_method=:bootstrap, conf_level=0.68, n_boot=60, seed=1169)
        @test slp_wild.irf.ci_type == :bootstrap
        @test all(isfinite, slp_wild.se) && all(slp_wild.irf.ci_lower .<= slp_wild.irf.ci_upper)
    end
end
