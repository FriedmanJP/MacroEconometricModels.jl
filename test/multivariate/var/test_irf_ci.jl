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
using Distributions


const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "IRF Confidence Intervals" begin
    # Non-diagonal A + non-identity B0 via dgp_var (DGP-02 #791): every CI
    # method faces genuine dynamics and shock correlation.
    T_obs = 200
    n = 3
    p = 1
    rng = Xoshiro(12345)  # DGP-02: explicit rng
    d = dgp_var(rng; T=T_obs)
    Y = d.Y

    model = estimate_var(Y, p)
    H = 10

    # =========================================================================
    # 1. Cholesky Identification
    # =========================================================================

    @testset "Cholesky - Bootstrap CI" begin
        _suppress_warnings() do
            irf_boot = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=200, conf_level=0.90, seed=12346)

            @test irf_boot isa ImpulseResponse
            @test irf_boot.ci_type == :bootstrap
            @test size(irf_boot.values) == (H, n, n)
            @test size(irf_boot.ci_lower) == (H, n, n)
            @test size(irf_boot.ci_upper) == (H, n, n)
            # CI ordering: lower <= upper everywhere
            @test all(irf_boot.ci_lower .<= irf_boot.ci_upper)
            # Point estimate should generally lie within CIs
            frac_inside = mean(irf_boot.ci_lower .<= irf_boot.values .<= irf_boot.ci_upper)
            @test frac_inside > 0.8  # most point estimates should be inside
        end
    end

    @testset "Cholesky - Theoretical CI" begin
        _suppress_warnings() do
            # Full 500 draws: quantile asymmetry is 1/sqrt(reps) Monte Carlo noise.
            irf_theo = irf(model, H; method=:cholesky, ci_method=:theoretical, n_boot=500, conf_level=0.90, seed=12347)

            @test irf_theo isa ImpulseResponse
            @test irf_theo.ci_type == :theoretical
            @test all(irf_theo.ci_lower .<= irf_theo.ci_upper)

            # Symmetricity test: for theoretical (asymptotic normal) CIs,
            # the interval should be symmetric around the point estimate
            width_lower = irf_theo.values .- irf_theo.ci_lower  # distance below
            width_upper = irf_theo.ci_upper .- irf_theo.values  # distance above
            # Both should be non-negative
            @test all(width_lower .>= -1e-10)
            @test all(width_upper .>= -1e-10)
            # Symmetry: |lower_width - upper_width| / max_width should be small
            max_width = max.(width_lower, width_upper, 1e-15)
            asymmetry = abs.(width_lower .- width_upper) ./ max_width
            # Allow some asymmetry due to quantile estimation from finite draws
            @test mean(asymmetry) < 0.3  # average asymmetry should be modest
        end
    end

    @testset "Cholesky - Theoretical vs Bootstrap consistency" begin
        _suppress_warnings() do
            irf_boot = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=500, conf_level=0.90, seed=12348)
            irf_theo = irf(model, H; method=:cholesky, ci_method=:theoretical, n_boot=500, conf_level=0.90, seed=12348)

            # Point estimates should be identical (same model, same Q)
            @test irf_boot.values ≈ irf_theo.values

            # Both bands estimate the same asymptotic variance, so their mean
            # widths agree within 40% (was: order of magnitude — vacuous).
            boot_width = irf_boot.ci_upper .- irf_boot.ci_lower
            theo_width = irf_theo.ci_upper .- irf_theo.ci_lower
            ratio = mean(boot_width) / mean(theo_width)
            @test 0.7 < ratio < 1.4
        end
    end

    @testset "Cholesky - Confidence level affects width" begin
        _suppress_warnings() do
            # Common seed: same bootstrap draws, so the width ordering is exact.
            irf_90 = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=200, conf_level=0.90, seed=12349)
            irf_68 = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=200, conf_level=0.68, seed=12349)

            width_90 = mean(irf_90.ci_upper .- irf_90.ci_lower)
            width_68 = mean(irf_68.ci_upper .- irf_68.ci_lower)
            # 90% CI should be wider than 68% CI
            @test width_90 > width_68
        end
    end

    @testset "Cholesky - No CI" begin
        irf_none = irf(model, H; method=:cholesky, ci_method=:none)
        @test irf_none isa ImpulseResponse
        @test irf_none.ci_type == :none
        @test all(irf_none.ci_lower .== 0)
        @test all(irf_none.ci_upper .== 0)
    end

    # =========================================================================
    # 2. Long-Run Identification (Blanchard-Quah)
    # =========================================================================

    @testset "Long-run - Bootstrap CI" begin
        _suppress_warnings() do
            irf_lr = irf(model, H; method=:long_run, ci_method=:bootstrap, n_boot=100, conf_level=0.90, seed=12350)

            @test irf_lr isa ImpulseResponse
            @test size(irf_lr.values) == (H, n, n)
            @test all(irf_lr.ci_lower .<= irf_lr.ci_upper)
        end
    end

    @testset "Long-run - Theoretical CI" begin
        _suppress_warnings() do
            # 1500 draws: quantile asymmetry is Monte Carlo noise scaling as 1/sqrt(reps).
            irf_lr_theo = irf(model, H; method=:long_run, ci_method=:theoretical, n_boot=1500, conf_level=0.90, seed=12351)

            @test irf_lr_theo isa ImpulseResponse
            @test all(irf_lr_theo.ci_lower .<= irf_lr_theo.ci_upper)

            # Symmetricity test for theoretical CIs
            width_lower = irf_lr_theo.values .- irf_lr_theo.ci_lower
            width_upper = irf_lr_theo.ci_upper .- irf_lr_theo.values
            @test all(width_lower .>= -1e-10)
            @test all(width_upper .>= -1e-10)
            max_width = max.(width_lower, width_upper, 1e-15)
            asymmetry = abs.(width_lower .- width_upper) ./ max_width
            # Symmetry is a property of material cells: for near-zero IRF
            # entries the width itself is Monte Carlo quantile noise, so the
            # relative asymmetry there measures noise, not the method.
            material = max_width .> 0.05
            @test any(material)
            @test mean(asymmetry[material]) < 0.3
        end
    end

    # =========================================================================
    # 3. Sign Restriction Identification
    # =========================================================================

    @testset "Sign restrictions - Bootstrap CI" begin
        _suppress_warnings() do
            # check_func takes a single arg: IRF array (H x n x n)
            # Sign restriction: shock 1 has positive impact on variable 1 at horizon 1
            check_fn = irf_vals -> irf_vals[1, 1, 1] > 0

            irf_sign = irf(model, H; method=:sign, ci_method=:bootstrap, n_boot=50,
                           conf_level=0.90, check_func=check_fn, seed=12352,
                           set_inference=:bootstrap_x_rotations)

            @test irf_sign isa ImpulseResponse
            @test size(irf_sign.values) == (H, n, n)
            @test all(irf_sign.ci_lower .<= irf_sign.ci_upper)
        end
    end

    @testset "Sign restrictions - Theoretical CI" begin
        check_fn = irf_vals -> irf_vals[1, 1, 1] > 0
        @test_throws ArgumentError irf(model, H; method=:sign, ci_method=:theoretical,
                                       n_boot=100, conf_level=0.90,
                                       check_func=check_fn)
    end

    # =========================================================================
    # 4. Non-Gaussian ICA Identification (FastICA)
    # =========================================================================

    @testset "FastICA - Bootstrap CI" begin
        _suppress_warnings() do
            # Non-Gaussian shocks: ICA has something to identify (DGP-02 #791).
            dng = dgp_nongaussian_var(Xoshiro(12354); T=T_obs)
            mng = estimate_var(dng.Y, p)
            irf_ica = irf(mng, H; method=:fastica, ci_method=:bootstrap, n_boot=50, conf_level=0.90, seed=12354)

            @test irf_ica isa ImpulseResponse
            @test size(irf_ica.values) == (H, n, n)
            @test all(irf_ica.ci_lower .<= irf_ica.ci_upper)
        end
    end

    @testset "FastICA - Theoretical CI rejected (SID-06)" begin
        @test_throws ArgumentError irf(model, H; method=:fastica, ci_method=:theoretical, n_boot=10)
    end

    # =========================================================================
    # 5. JADE Identification
    # =========================================================================

    @testset "JADE - Bootstrap CI" begin
        _suppress_warnings() do
            # Non-Gaussian shocks: JADE has something to identify (DGP-02 #791).
            dng = dgp_nongaussian_var(Xoshiro(12356); T=T_obs)
            mng = estimate_var(dng.Y, p)
            irf_jade = irf(mng, H; method=:jade, ci_method=:bootstrap, n_boot=50, conf_level=0.90, seed=12356)

            @test irf_jade isa ImpulseResponse
            @test size(irf_jade.values) == (H, n, n)
            @test all(irf_jade.ci_lower .<= irf_jade.ci_upper)
        end
    end

    # =========================================================================
    # 6. Cross-method point estimate comparison
    # =========================================================================

    @testset "All methods produce valid IRFs" begin
        _suppress_warnings() do
            for method in [:cholesky, :long_run, :fastica, :jade]
                ir = irf(model, H; method=method, ci_method=:none, seed=12357)
                @test ir isa ImpulseResponse
                @test all(isfinite, ir.values)
                # T159: every Q-rotation identification preserves impact Gram = Sigma (observed ≤7e-16).
                @test maximum(abs, ir.values[1, :, :] * ir.values[1, :, :]' .- model.Sigma) < 1e-12
                @test size(ir.values) == (H, n, n)
                # Impact response (h=1) should be non-trivial for at least some entries
                @test any(abs.(ir.values[1, :, :]) .> 1e-10)
                if method == :cholesky  # T159: Cholesky impact is exactly lower-triangular
                    @test maximum(abs, [ir.values[1, 1, 2], ir.values[1, 1, 3], ir.values[1, 2, 3]]) == 0
                end
            end
        end
    end

    # =========================================================================
    # 7. Theoretical CI symmetry - comprehensive test across methods
    # =========================================================================

    @testset "Theoretical CI symmetry - $method" for method in [:cholesky, :long_run]
        _suppress_warnings() do
            ir = irf(model, H; method=method, ci_method=:theoretical, n_boot=500, conf_level=0.90, seed=12358 + (method === :cholesky ? 1 : 2))
            @test ir isa ImpulseResponse

            # Symmetry check
            width_lower = ir.values .- ir.ci_lower
            width_upper = ir.ci_upper .- ir.values
            # Non-negative widths
            @test all(width_lower .>= -1e-10)
            @test all(width_upper .>= -1e-10)
            # Symmetry metric over material cells only (near-zero IRF entries
            # carry only Monte Carlo quantile noise in relative terms).
            max_width = max.(width_lower, width_upper, 1e-15)
            asymmetry = abs.(width_lower .- width_upper) ./ max_width
            material = max_width .> 0.05
            @test any(material)
            @test mean(asymmetry[material]) < 0.3
        end
    end

    # =========================================================================
    # 8. Stationarity Filtering (Issue #45)
    # =========================================================================

    @testset "stationary_only - Bootstrap" begin
        _suppress_warnings() do
            # Standard model should have most draws stationary
            irf_stat = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=50,
                           conf_level=0.90, stationary_only=true, seed=12361)
            @test irf_stat isa ImpulseResponse
            @test size(irf_stat.values) == (H, n, n)
            @test all(irf_stat.ci_lower .<= irf_stat.ci_upper)

            # Draws should be stored and all should be from stationary models
            @test irf_stat._draws !== nothing
            @test size(irf_stat._draws, 1) > 0
        end
    end

    @testset "stationary_only - Theoretical" begin
        _suppress_warnings() do
            irf_stat_theo = irf(model, H; method=:cholesky, ci_method=:theoretical, n_boot=50,
                                conf_level=0.90, stationary_only=true, seed=12362)
            @test irf_stat_theo isa ImpulseResponse
            @test all(irf_stat_theo.ci_lower .<= irf_stat_theo.ci_upper)
        end
    end

    @testset "stationary_only=false is default" begin
        _suppress_warnings() do
            irf_default = irf(model, H; method=:cholesky, ci_method=:bootstrap, n_boot=50, conf_level=0.90, seed=12363)
            @test irf_default isa ImpulseResponse
            # Default behavior should work as before
            @test irf_default._draws !== nothing
            @test size(irf_default._draws, 1) == 50
        end
    end

    # =========================================================================
    # 9. Bayesian IRF with posterior credible intervals
    # =========================================================================

    @testset "Bayesian IRF - Credible Intervals" begin
        _suppress_warnings() do
            post = estimate_bvar(Y, p; n_draws=50, seed=12360)
            irf_bayes = irf(post, H)

            @test size(irf_bayes.quantiles, 4) == 3  # [16th, 50th, 84th percentile]
            # Ordering: 16th <= 50th <= 84th
            @test all(irf_bayes.quantiles[:, :, :, 1] .<= irf_bayes.quantiles[:, :, :, 2])
            @test all(irf_bayes.quantiles[:, :, :, 2] .<= irf_bayes.quantiles[:, :, :, 3])

            # Credible interval width should be positive
            width = irf_bayes.quantiles[:, :, :, 3] .- irf_bayes.quantiles[:, :, :, 1]
            @test all(width .>= 0)
        end
    end

    @testset "Band coverage MC (DGP-02 #791) & MV1-H10 Lütkepohl Prop. 3.6 impact SE" begin
        # Seeded MC: nominal-90% bands contain the TRUE IRF (not the point
        # estimate) — a band 3x too narrow fails. Both bootstrap and Lütkepohl
        # (2005, Prop. 3.6) analytical :theoretical bands cover h in {1, 4, 8},
        # including impact h = 0 (index 1) where Σ uncertainty gives positive width!
        # Nominal 90% with 200 reps: MC se ≈ 0.02; [0.80, 0.97] is safe.
        nrep = 200
        Hmc, Tmc = 8, 200
        hs_boot, hs_theo = [1, 4, 8], [1, 4, 8]
        cover_boot = zeros(length(hs_boot))
        cover_theo = zeros(length(hs_theo))
        for r in 1:nrep
            rng = Xoshiro(7600 + r)
            dmc = dgp_var(rng; T=Tmc)
            mmc = estimate_var(dmc.Y, 1)
            truth = true_var_irf(dmc.A, dmc.B0, Hmc)
            b = irf(mmc, Hmc; method=:cholesky, ci_method=:bootstrap, n_boot=100,
                    conf_level=0.90, seed=7600 + r, stationary_only=true)
            t = irf(mmc, Hmc; method=:cholesky, ci_method=:theoretical, n_boot=300,
                    conf_level=0.90, seed=7600 + r)
            for (k, h) in enumerate(hs_boot)
                cover_boot[k] += mean(b.ci_lower[h, :, :] .<= truth[h, :, :] .<= b.ci_upper[h, :, :])
            end
            for (k, h) in enumerate(hs_theo)
                cover_theo[k] += mean(t.ci_lower[h, :, :] .<= truth[h, :, :] .<= t.ci_upper[h, :, :])
            end
        end
        cover_boot ./= nrep
        cover_theo ./= nrep
        for k in eachindex(hs_boot)
            @test 0.80 <= cover_boot[k] <= 0.97
        end
        for k in eachindex(hs_theo)
            @test 0.80 <= cover_theo[k] <= 0.97
        end

        # MV1-H10 exact analytical Lütkepohl (2005, Prop. 3.6) checks at impact h = 0 (index 1):
        # lower-triangular entries have strictly positive width (Σ uncertainty included),
        # upper-triangular structural zeros stay exact zero, and (1,1) SE equals P[1,1]/√(2·dof).
        t0 = irf(model, Hmc; method=:cholesky, ci_method=:theoretical, conf_level=0.90, seed=1)
        @test all(t0.ci_upper[1, i, j] > t0.ci_lower[1, i, j] for i in 1:n for j in 1:i)
        @test all(t0.ci_upper[1, i, j] == t0.ci_lower[1, i, j] == 0.0 for i in 1:n for j in (i + 1):n)
        @test (t0.ci_upper .- t0.values) ≈ (t0.values .- t0.ci_lower) atol = 1e-12
        dof_m = effective_nobs(model) - ncoefs(model)
        z90 = quantile(Normal(), 0.95)
        se_11_exact = t0.values[1, 1, 1] / sqrt(2.0 * dof_m)
        @test (t0.ci_upper[1, 1, 1] - t0.values[1, 1, 1]) ≈ z90 * se_11_exact rtol = 1e-10

        # Parametric stationary_only=true :theoretical also draws Wishart Σ* -> h = 0 width > 0
        t_stat = irf(model, Hmc; method=:cholesky, ci_method=:theoretical, stationary_only=true,
                     n_boot=200, conf_level=0.90, seed=11065)
        @test t_stat.ci_upper[1, 1, 1] > t_stat.ci_lower[1, 1, 1]
    end
end

@testset "SID-06 theoretical CI vs residual-based ID" begin
    rng = Xoshiro(735)  # DGP-02: explicit rng (throws-only data)
    m = estimate_var(randn(rng, 120, 2), 1)
    chk(irf) = irf[1, 1, 1] > 0
    @test_throws ArgumentError irf(m, 5; method=:fastica, ci_method=:theoretical)
    @test_throws ArgumentError irf(m, 5; method=:student_t, ci_method=:theoretical)
    @test_throws ArgumentError irf(m, 5; method=:markov_switching, ci_method=:theoretical)
    @test_throws ArgumentError irf(m, 5; method=:narrative, ci_method=:theoretical,
                                   check_func=chk, narrative_check=_ -> true)
    r = irf(m, 5; method=:cholesky, ci_method=:theoretical, n_boot=30)
    @test r.ci_type === :theoretical
end

@testset "SID-04 column matching" begin
    # No draws in this testset (pure linear algebra); the old global seed is dropped.
    P = [1.0 0.2; 0.1 1.0]
    P_b = [-P[:, 2] P[:, 1]]          # permutation + sign flip
    perm, signs = MacroEconometricModels._match_columns(P, P_b)
    Q = P_b[:, perm] .* signs'
    @test all(diag(P' * Q) .> 0)
    @test MacroEconometricModels._procrustes_distance(Q, P) < 1e-12
end

@testset "SID-04 FastICA bootstrap bands after matching" begin
    _suppress_warnings() do
        rng = Xoshiro(733)  # DGP-02: explicit rng
        n, p, Tobs, H = 2, 1, 300, 6
        true_A = [0.5 0.1; 0.0 0.4]
        B0 = [1.0 0.3; 0.2 1.0]
        Y = zeros(Tobs, n)
        for t in 2:Tobs
            Y[t, :] = true_A * Y[t-1, :] + B0 * rand(rng, TDist(3), n)
        end
        m = estimate_var(Y, p)
        reps = 100
        ir_ica = irf(m, H; method=:fastica, ci_method=:bootstrap, n_boot=reps, seed=733)
        ir_chol = irf(m, H; method=:cholesky, ci_method=:bootstrap, n_boot=reps, seed=733)
        w_ica = mean(ir_ica.ci_upper[1, :, :] .- ir_ica.ci_lower[1, :, :])
        w_chol = mean(ir_chol.ci_upper[1, :, :] .- ir_chol.ci_lower[1, :, :])
        # ICA bands stay within a sane multiple of Cholesky bands; 2.5
        # keeps the sanity check with margin for bootstrap noise.
        @test w_ica < 2.5 * w_chol
        @test ir_ica.manifest !== nothing
        @test haskey(ir_ica.manifest.settings, "relabeled_fraction")
    end
end

@testset "IRF CI band width diagnostic" begin
    rng = Random.Xoshiro(2024)

    # Persistent 3-variable VAR(1) system
    T_obs = 300
    n = 3
    A = [0.7 0.1 0.0;
         0.1 0.6 0.1;
         0.0 0.1 0.5]

    Y = zeros(T_obs, n)
    for t in 2:T_obs
        Y[t, :] = A * Y[t-1, :] + randn(rng, n)
    end

    H = 30
    n_boot = 150
    n_bvar = 300

    # VAR bootstrap CI
    var_model = estimate_var(Y, 2)
    var_irf = irf(var_model, H; method=:cholesky, ci_method=:bootstrap, n_boot=n_boot, rng=rng)
    var_widths = var_irf.ci_upper .- var_irf.ci_lower
    @test size(var_widths) == (H, n, n)
    @test all(isfinite, var_widths)
    @test all(>=(0.0), var_widths)
    @test var_widths[1, 1, 1] > 0.0

    # BVAR posterior CI
    bvar_post = estimate_bvar(Y, 2; n_draws=n_bvar, rng=rng)
    bvar_irf = irf(bvar_post, H; method=:cholesky)
    bvar_widths = bvar_irf.quantiles[:, :, :, 3] .- bvar_irf.quantiles[:, :, :, 1]
    @test size(bvar_widths) == (H, n, n)
    @test all(isfinite, bvar_widths)
    @test all(>=(0.0), bvar_widths)
    @test bvar_widths[1, 1, 1] > 0.0

    # LP (Newey-West CI with auto bandwidth + h+1 floor)
    lp_model = estimate_lp(Y, 1, H; lags=2, cov_type=:newey_west)
    lp_result = irf(lp_model; conf_level=0.95)
    lp_widths = lp_result.ci_upper .- lp_result.ci_lower
    @test size(lp_widths) == (H + 1, n)
    @test all(isfinite, lp_widths)
    @test all(>=(0.0), lp_widths)
    @test all(>(0.0), @view(lp_widths[1, 2:end]))
    @test all(>(0.0), @view(lp_widths[2:end, :]))
    # Long-horizon LP CI bands should not collapse toward zero relative to h=1
    @test lp_widths[end, 1] > 0.25 * lp_widths[2, 1]
end

@testset "#1169 _bootstrap_residual_pool & VAR/LP/SVAR residual DoF rescaling" begin
    # 1. Core helper contract: non-mutating, centering, scalar/vector k, NaN-safety, guards
    U_raw = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0; 9.0 NaN]
    U_copy = copy(U_raw)
    Up_s = MacroEconometricModels._bootstrap_residual_pool(U_raw, 2)
    @test isequal(U_raw, U_copy)
    @test abs(mean(Up_s[:, 1])) < 1e-12
    @test isnan(Up_s[5, 2])
    @test abs(mean(Up_s[1:4, 2])) < 1e-12
    # Col 1: T_fin=5, k=2 => scale sqrt(5/3); Col 2: T_fin=4, k=2 => scale sqrt(4/2)
    @test Up_s[:, 1] ≈ (U_raw[:, 1] .- 5.0) .* sqrt(5.0 / 3.0) atol = 1e-12
    @test Up_s[1:4, 2] ≈ (U_raw[1:4, 2] .- 5.0) .* sqrt(4.0 / 2.0) atol = 1e-12

    # Per-column k: scale col 1 only (k=2), leave col 2 unscaled (k=0)
    Up_v = MacroEconometricModels._bootstrap_residual_pool(U_raw, [2, 0])
    @test Up_v[:, 1] ≈ Up_s[:, 1] atol = 1e-12
    @test Up_v[1:4, 2] ≈ U_raw[1:4, 2] .- 5.0 atol = 1e-12
    @test isnan(Up_v[5, 2])

    # Vector overload, center=false, dof_adjust=false, T_eff <= k safe guard
    u_vec = [2.0, 4.0, 6.0, 8.0]
    @test MacroEconometricModels._bootstrap_residual_pool(u_vec, 1) ≈ [-3.0, -1.0, 1.0, 3.0] .* sqrt(4.0 / 3.0) atol = 1e-12
    @test MacroEconometricModels._bootstrap_residual_pool(u_vec, 1; center=false, dof_adjust=false) == u_vec
    @test MacroEconometricModels._bootstrap_residual_pool(u_vec, 4) ≈ [-3.0, -1.0, 1.0, 3.0] atol = 1e-12
    @test MacroEconometricModels._bootstrap_residual_pool(u_vec, 10) ≈ [-3.0, -1.0, 1.0, 3.0] atol = 1e-12
    @test_throws ArgumentError MacroEconometricModels._bootstrap_residual_pool(U_raw, -1)
    @test_throws ArgumentError MacroEconometricModels._bootstrap_residual_pool(U_raw, [1, 2, 3])
    @test_throws ArgumentError MacroEconometricModels._bootstrap_residual_pool(U_raw, [1, -1])

    # Proxy z/Z centering without DoF inflation
    rng = Xoshiro(11691)
    U_p = randn(rng, 40, 2) .+ [2.0 -1.0]
    z_p = randn(rng, 40) .+ 3.0
    Ub_z, zb_z = MacroEconometricModels._resample_residuals_with_z(U_p, z_p, :wild, Xoshiro(11692); k=7)
    _, zb_raw = MacroEconometricModels._resample_residuals_with_z(U_p, z_p, :wild, Xoshiro(11692); k=0, dof_adjust=false)
    @test zb_z ≈ zb_raw atol = 1e-12
    @test !(Ub_z ≈ MacroEconometricModels._resample_residuals_with_z(U_p, z_p, :wild, Xoshiro(11692); k=0, dof_adjust=false)[1])

    # 2. Deterministic :denmark VAR(2) (T_eff=53, k=11, sqrt(42/53)=0.890)
    dk = load_example(:denmark)
    Y_dk = Matrix(dk[:, ["LRM", "LRY", "LPY", "IBO", "IDE"]])
    m_dk = estimate_var(Y_dk, 2)
    @test effective_nobs(m_dk) == 53
    @test ncoefs(m_dk) == 11

    for (scheme, wdist) in ((:iid, :rademacher), (:wild, :rademacher), (:wild, :mammen), (:block, :rademacher))
        ir_dk = irf(m_dk, 4; method=:cholesky, ci_method=:bootstrap,
                    bootstrap=scheme, wild_dist=wdist, conf_level=0.68,
                    n_boot=500, seed=1169)
        for i in 1:5
            @test ir_dk.ci_lower[1, i, i] <= ir_dk.values[1, i, i] <= ir_dk.ci_upper[1, i, i]
            med_i = median(@view ir_dk._draws[:, 1, i, i])
            # Account for Bartlett Wishart loss sqrt((df - i + 1) / df) ≈ 0.951 at i=5, df=42
            tol_i = (i == 1 && (scheme === :iid || (scheme === :wild && wdist === :rademacher))) ? 0.04 : 0.12
            @test abs(med_i / ir_dk.values[1, i, i] - 1.0) < tol_i
        end
    end

    # Kwarg sensitivity: dof_adjust=false reproduces the old sqrt((T_eff-k)/T_eff) shrinkage
    ir_on = irf(m_dk, 4; method=:cholesky, ci_method=:bootstrap, bootstrap=:iid,
                conf_level=0.68, n_boot=400, dof_adjust=true, seed=1169)
    ir_off = irf(m_dk, 4; method=:cholesky, ci_method=:bootstrap, bootstrap=:iid,
                 conf_level=0.68, n_boot=400, dof_adjust=false, seed=1169)
    ratios_on = [median(@view ir_on._draws[:, 1, i, i]) / ir_on.values[1, i, i] for i in 1:5]
    ratios_off = [median(@view ir_off._draws[:, 1, i, i]) / ir_off.values[1, i, i] for i in 1:5]
    @test mean(ratios_on) > 0.94
    @test mean(ratios_off) < 0.88
    @test all(ratios_off .< ratios_on)

    # Kilian bias_correct=true also keeps impact diagonals calibrated (Bartlett-aware)
    ir_bc = irf(m_dk, 4; method=:cholesky, ci_method=:bootstrap, bootstrap=:iid,
                bias_correct=true, bias_reps=150, conf_level=0.68, n_boot=300, seed=1169)
    for i in 1:5
        @test ir_bc.ci_lower[1, i, i] <= ir_bc.values[1, i, i] <= ir_bc.ci_upper[1, i, i]
        @test abs(median(@view ir_bc._draws[:, 1, i, i]) / ir_bc.values[1, i, i] - 1.0) < 0.10
    end

    # 3. LP IRF bootstrap pre-pooling across :iid, :wild, :block (horizon-specific k = size(X_h, 2))
    lp_dk = estimate_lp(Y_dk, 1, 6; lags=2, response_vars=[1, 2])
    for scheme in (:iid, :wild, :block)
        lr_on = irf(lp_dk; ci_method=:bootstrap, bootstrap=scheme, n_boot=250,
                    conf_level=0.68, dof_adjust=true, seed=1169)
        lr_off = irf(lp_dk; ci_method=:bootstrap, bootstrap=scheme, n_boot=250,
                     conf_level=0.68, dof_adjust=false, seed=1169)
        w_on = lr_on.ci_upper[end, 1] - lr_on.ci_lower[end, 1]
        w_off = lr_off.ci_upper[end, 1] - lr_off.ci_lower[end, 1]
        # At h=6, T_eff=47, k=12 => exact pool scale sqrt(47/35) ≈ 1.159
        @test w_on > w_off * 1.05
    end

    # 4. SVARModel historical_decomposition bootstrap uses dof_adjust cleanly
    pat_dk = recursive_pattern(5)
    svar_dk = estimate_svar(m_dk, pat_dk)
    hd_pt = historical_decomposition(svar_dk, 20)
    hd_on = historical_decomposition(svar_dk, 20; ci_method=:bootstrap, n_boot=120,
                                     dof_adjust=true, seed=1169)
    hd_off = historical_decomposition(svar_dk, 20; ci_method=:bootstrap, n_boot=120,
                                      dof_adjust=false, seed=1169)
    sd_ratio_on = mean(std(hd_on.shocks_point_estimate[:, i]) / std(hd_pt.shocks[:, i]) for i in 1:5)
    sd_ratio_off = mean(std(hd_off.shocks_point_estimate[:, i]) / std(hd_pt.shocks[:, i]) for i in 1:5)
    @test sd_ratio_on < sd_ratio_off
    @test abs(sd_ratio_on - 1.0) < 0.15
end

@testset "#1180 & #1181: fail-closed ci_method and _safe_diag_se" begin
    rng = Xoshiro(11801)
    Y_s = randn(rng, 80, 2)
    m_s = estimate_var(Y_s, 1; check_stability=false)

    # Unknown / unsupported ci_method must throw ArgumentError (never fall through to zeros)
    for bad in (:banana, :analytical, :credible, :bogus)
        err = try
            irf(m_s, 4; ci_method=bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(bad), sprint(showerror, err))
    end
    # Direct _simulate_irfs guard replaces silent zero-array fallback
    @test_throws ArgumentError MacroEconometricModels._simulate_irfs(
        m_s, :cholesky, 4, nothing, nothing, :banana, 10; rng=Xoshiro(11802))

    # Set-identified default (:none) remains valid and returns :identified_set
    chk_s(ir_arr) = ir_arr[1, 1, 1] > 0
    ir_sign = irf(m_s, 4; method=:sign, check_func=chk_s, max_draws=200, rng=Xoshiro(11803))
    @test ir_sign.ci_type === :identified_set
    @test_throws ArgumentError irf(m_s, 4; method=:sign, check_func=chk_s, ci_method=:banana)

    # VECM SVEC rejects unknown ci_method before rotation extraction
    Y_v = dgp_vecm(Xoshiro(11804); alpha=[0.0; 0.35], beta=[1.0; -1.0],
                   Gamma=Matrix(0.15 * I, 2, 2), T=80).Y
    m_v = estimate_vecm(Y_v, 2; rank=1)
    @test_throws ArgumentError irf(m_v, 4; method=:svec, ci_method=:banana)

    # _safe_diag_se: genuine negative variance -> NaN; tiny negative roundoff -> 0.0
    V_mixed = Diagonal([4.0, -1e-16, -0.05, NaN, Inf]) |> Matrix
    se_m = @test_logs (:warn, r"diagonal variance estimate\(s\) are negative") MacroEconometricModels._safe_diag_se(
        V_mixed; warn_caller="test_probe")
    @test se_m[1] ≈ 2.0 atol = 1e-12
    @test se_m[2] == 0.0
    @test isnan(se_m[3])
    @test isnan(se_m[4])
    @test isnan(se_m[5])

    # Vector method matches matrix diagonal behavior (including Float32 scale tolerance)
    se_v = MacroEconometricModels._safe_diag_se([9.0, -1e-15, -1e-3])
    @test isequal(se_v, [3.0, 0.0, NaN])
    se_v32 = MacroEconometricModels._safe_diag_se(Float32[4.0, -1f-6, -0.1f0])
    @test se_v32 isa Vector{Float32}
    @test se_v32[1] ≈ 2.0f0 atol = 1f-6
    @test se_v32[2] == 0.0f0
    @test isnan(se_v32[3])
end
