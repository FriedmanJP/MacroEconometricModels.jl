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

@testset "Local Projections — Smooth B-Spline LP & B-Spline Basis" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    Y_pers = let rng = Xoshiro(6101)
        dgp_var(rng; A=[0.7 0.1; 0.2 0.65], B0=[1.0 0.0; 0.3 0.8], c=[2.0, -1.0], T=240).Y
    end
    Y_tiny = let rng = Xoshiro(6102)
        dgp_var(rng; A=[0.5 0.0; 0.15 0.5], B0=Matrix{Float64}(I, 2, 2), T=120).Y
    end

    # =========================================================================
    # Pillar 1: CG-H11 Real-Valued B-Spline Basis & Exact Spline Identities
    # =========================================================================
    @testset "1. CG-H11: bspline_basis(Float64 / Int / Float32) & spline identities" begin
        # Float64 grid (CG-H11: previously threw MethodError!)
        bs_f64 = bspline_basis(collect(0.0:0.5:5.0), 3, 2)
        @test bs_f64 isa BSplineBasis{Float64}
        @test M.n_basis(bs_f64) == 2 + 3 + 1
        @test size(bs_f64.basis_matrix) == (11, 6)
        @test all(bs_f64.basis_matrix .>= -1e-14)
        @test all(isapprox.(sum(bs_f64.basis_matrix; dims=2), 1.0; atol=1e-12))
        # Clamped endpoint interpolation: first basis == 1 at left, last basis == 1 at right
        @test bs_f64.basis_matrix[1, 1] == 1.0
        @test bs_f64.basis_matrix[end, end] == 1.0

        # Non-uniform Float64 covariate vector & Float32 precision
        x_nonunif = [-2.5, -0.7, 0.0, 0.3, 1.4, 3.8]
        bs_nu = bspline_basis(x_nonunif, 3, 2)
        @test all(isapprox.(sum(bs_nu.basis_matrix; dims=2), 1.0; atol=1e-12))
        bs_f32 = bspline_basis(Float32.(0.0:0.5:4.0), 2, 2; T=Float32)
        @test bs_f32 isa BSplineBasis{Float32}
        @test all(isapprox.(sum(bs_f32.basis_matrix; dims=2), 1.0f0; atol=1f-5))

        # Integer horizons across degrees 0, 1, 3
        for deg in (0, 1, 3)
            b = bspline_basis(collect(0:10), deg, 2)
            @test b.degree == deg
            @test size(b.basis_matrix) == (11, 2 + deg + 1)
            @test all(isapprox.(sum(b.basis_matrix; dims=2), 1.0; atol=1e-12))
        end

        # Roughness penalty matrix R is symmetric PSD and annihilates constant & linear functions!
        R = M.roughness_penalty_matrix(bs_f64)
        @test issymmetric(R)
        @test minimum(eigvals(Symmetric(R))) >= -1e-10
        @test isapprox(dot(ones(6), R * ones(6)), 0.0; atol=1e-10)
        # Linear function coefficients (Greville abscissae) also have ~0 second derivative
        theta_lin = bs_f64.basis_matrix \ bs_f64.horizons
        @test dot(theta_lin, R * theta_lin) < 1e-6

        # Degenerate constant grid returns zero penalty without NaN
        bs_const = bspline_basis([2.0, 2.0, 2.0], 2, 0)
        @test all(iszero, M.roughness_penalty_matrix(bs_const))
    end

    # =========================================================================
    # Pillar 1 & 2: MV2-H09 Own-Shock Weight Conditioning & PSD Cross-Horizon Cov
    # =========================================================================
    @testset "2. MV2-H09: well-conditioned h = 0 weights & PSD cov_type-aware covariance" begin
        H = 10
        sm_nw = estimate_smooth_lp(Y_pers, 1, H; degree=3, n_knots=4, lambda=1.0, lags=2, cov_type=:newey_west)
        sm_wh = estimate_smooth_lp(Y_pers, 1, H; degree=3, n_knots=4, lambda=1.0, lags=2, cov_type=:white)
        sm_dk = estimate_smooth_lp(Y_pers, 1, H; degree=3, n_knots=4, lambda=1.0, lags=2,
                                   cov_type=:driscoll_kraay, bandwidth=4)

        @test sm_nw isa SmoothLPModel{Float64}
        @test size(sm_nw.irf_values) == (H + 1, 2)
        @test all(isfinite, sm_nw.irf_se) && all(sm_nw.irf_se .>= 0)

        # (a) Own-shock h = 0 weight guard: w[1] no longer explodes to 4.5e15!
        lp_raw = estimate_lp(Y_pers, 1, H; lags=2, cov_type=:newey_west)
        bse1 = irf(lp_raw).se[:, 1]
        w1 = M._smooth_lp_gls_weights(bse1)
        @test maximum(w1) / median(w1[2:end]) <= 1e4 + 1.0
        B_mat = sm_nw.spline_basis.basis_matrix
        R_mat = M.roughness_penalty_matrix(sm_nw.spline_basis)
        @test cond(B_mat' * Diagonal(w1) * B_mat + 1.0 * R_mat) < 1e6
        @test isapprox(sm_nw.irf_values[1, 1], 1.0; atol=1e-2)
        @test issymmetric(sm_nw.vcov_theta)
        @test minimum(eigvals(Symmetric(sm_nw.vcov_theta))) >= -1e-10

        # (b) _lp_shock_irf_covariance is symmetric PSD and honors :newey_west, :white, :driscoll_kraay
        ce_nw = M.create_cov_estimator(:newey_west, Float64; bandwidth=4)
        ce_wh = M.create_cov_estimator(:white, Float64)
        ce_dk = M.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=4)
        for ce in (ce_nw, ce_wh, ce_dk)
            Sig = M._lp_shock_irf_covariance(Y_pers, 1, H, 2, [1, 2], ce, 2)
            @test size(Sig) == (H + 1, H + 1)
            @test issymmetric(Sig)
            @test minimum(eigvals(Symmetric(Sig))) >= -1e-11
        end

        # Fixed bandwidth NW diagonal matches per-horizon LP SE^2 to 1e-10 & has strong off-diagonals
        Sig_nw4 = M._lp_shock_irf_covariance(Y_pers, 1, H, 2, [1, 2], ce_nw, 2)
        lp_nw4 = estimate_lp(Y_pers, 1, H; lags=2, cov_type=:newey_west, bandwidth=4)
        @test isapprox(diag(Sig_nw4), irf(lp_nw4).se[:, 2] .^ 2; atol=1e-10)
        @test maximum(abs, Sig_nw4 - Diagonal(diag(Sig_nw4))) > 0.2 * maximum(diag(Sig_nw4))

        # :white diagonal matches white_vcov SE^2 exactly & differs visibly from :newey_west!
        Sig_wh = M._lp_shock_irf_covariance(Y_pers, 1, H, 2, [1, 2], ce_wh, 2)
        lp_wh = estimate_lp(Y_pers, 1, H; lags=2, cov_type=:white)
        @test isapprox(diag(Sig_wh), irf(lp_wh).se[:, 2] .^ 2; atol=1e-10)
        @test maximum(abs.(sm_nw.irf_se[:, 2] .- sm_wh.irf_se[:, 2]) ./ (sm_wh.irf_se[:, 2] .+ eps())) > 0.05
        @test maximum(abs, sm_nw.irf_se[:, 2] .- sm_wh.irf_se[:, 2]) > 0.005

        # L-01: cov_type labels honored in irf(::SmoothLPModel) + _cross_cov populated
        ir_nw = irf(sm_nw)
        ir_wh = irf(sm_wh)
        ir_dk = irf(sm_dk)
        @test ir_nw.cov_type == :newey_west
        @test ir_wh.cov_type == :white
        @test ir_dk.cov_type == :driscoll_kraay
        @test ir_nw._cross_cov !== nothing && length(ir_nw._cross_cov) == 2
    end

    # =========================================================================
    # Pillar 2 & 3: Gap-Free CV (MV2-H09), degree/n_knots (MV2-M10), Curvature & Scale
    # =========================================================================
    @testset "3. Gap-free blocked CV, degree/n_knots kwargs & scale equivariance" begin
        grid = collect(10.0 .^ (-3:1.0:2))
        errs = M._smooth_lp_cv_errors(Y_pers, 1, 6; lambda_grid=grid, k_folds=4, lags=2)
        @test length(errs) == length(grid)
        @test all(isfinite, errs) && all(errs .>= 0)
        @test length(unique(round.(errs; digits=10))) > 1
        lam = cross_validate_lambda(Y_pers, 1, 6; lambda_grid=grid, k_folds=4, lags=2)
        @test lam == grid[argmin(errs)]

        # MV2-M10: cross_validate_lambda accepts :degree and :n_knots while rejecting bogus kwargs (#697)
        lam_custom = cross_validate_lambda(Y_pers, 1, 6; lambda_grid=[0.1, 1.0, 10.0],
                                           k_folds=3, lags=2, degree=2, n_knots=3)
        @test lam_custom in [0.1, 1.0, 10.0]
        @test_throws ArgumentError cross_validate_lambda(Y_pers, 1, 6; n_folds=3)

        # Higher lambda strictly shrinks second-difference roughness of the smoothed IRF
        sm_lo = estimate_smooth_lp(Y_pers, 1, 10; degree=3, n_knots=4, lambda=0.0, lags=2)
        sm_hi = estimate_smooth_lp(Y_pers, 1, 10; degree=3, n_knots=4, lambda=50.0, lags=2)
        rough_lo = sum(abs2, diff(diff(sm_lo.irf_values[:, 2])))
        rough_hi = sum(abs2, diff(diff(sm_hi.irf_values[:, 2])))
        @test rough_hi < rough_lo

        # Scale equivariance at lambda = 0 (unpenalized B-spline projection)
        sm_100 = estimate_smooth_lp(100.0 .* Y_pers, 1, 10; degree=3, n_knots=4, lambda=0.0, lags=2)
        @test isapprox(sm_100.irf_values, sm_lo.irf_values; rtol=1e-6)
        @test isapprox(sm_100.irf_se, sm_lo.irf_se; rtol=1e-5)

        # compare_smooth_lp reduces variance when penalized
        cmp = compare_smooth_lp(Y_pers, 1, 10; lambda=5.0, lags=2)
        @test cmp.standard_irf isa LPImpulseResponse && cmp.smooth_irf isa LPImpulseResponse
        @test 0 < cmp.variance_reduction < 1.5
    end

    # =========================================================================
    # Pillar 5 & 6: StatsAPI, Predict & Validation Sweep
    # =========================================================================
    @testset "4. StatsAPI, predict & validation sweep" begin
        sm = estimate_smooth_lp(Y_tiny, 1, 5; degree=3, n_knots=3, lambda=1.0, lags=2)
        @test coef(sm) == sm.theta && vcov(sm) == sm.vcov_theta
        @test residuals(sm) == sm.residuals && nobs(sm) == size(Y_tiny, 1) && islinear(sm) == true

        pred = predict(sm)
        Y_pooled = vcat([begin
            ts, te = M.compute_horizon_bounds(size(sm.Y, 1), h, sm.lags)
            M.build_response_matrix(sm.Y, h, ts, te, sm.response_vars)
        end for h in 0:sm.horizon]...)
        @test isapprox(pred + residuals(sm), Y_pooled; atol=1e-10)

        # Too-short sample CV emits warning instead of silent Inf fallback
        @test_logs (:warn, r"insufficient observations") match_mode=:any cross_validate_lambda(
            Y_tiny[1:25, :], 1, 8; lambda_grid=[0.1, 1.0], k_folds=5, lags=4)

        @test_throws ArgumentError bspline_basis(Float64[], 3, 2)
        @test_throws ArgumentError bspline_basis([0.0, NaN, 1.0], 3, 2)
        @test_throws ArgumentError bspline_basis(0:5, -1, 2)
        @test_throws ArgumentError bspline_basis(0:5, 3, -1)
        @test_throws ArgumentError estimate_smooth_lp(Y_tiny, 1, 5; lambda=-1.0, lags=1)
        @test_throws ArgumentError estimate_smooth_lp(Y_tiny, 1, 5; cov_type=:bogus, lags=1)
        @test_throws ArgumentError cross_validate_lambda(Y_tiny, 1, 5; k_folds=1, lags=1)
    end

    @testset "5. EMP-105: Integer lambda & compare_smooth_lp smooth-only kwargs" begin
        sm_int = estimate_smooth_lp(Y_pers, 1, 6; degree=3, n_knots=3, lambda=1, lags=2)
        sm_flt = estimate_smooth_lp(Y_pers, 1, 6; degree=3, n_knots=3, lambda=1.0, lags=2)
        @test isapprox(sm_int.irf_values, sm_flt.irf_values; atol=1e-12)
        @test sm_int.lambda === 1.0

        cmp_kw = compare_smooth_lp(Y_pers, 1, 6; degree=3, n_knots=3, lambda=2, lags=2, response_vars=1:2)
        @test cmp_kw.standard_irf isa LPImpulseResponse
        @test cmp_kw.smooth_irf isa LPImpulseResponse
        @test isapprox(cmp_kw.smooth_irf.values,
                       estimate_smooth_lp(Y_pers, 1, 6; degree=3, n_knots=3, lambda=2.0, lags=2, response_vars=[1, 2]).irf_values;
                       atol=1e-12)
        grid_int = cross_validate_lambda(Y_pers, 1, 6; lambda_grid=[0, 1, 5], k_folds=3, lags=2, degree=2, n_knots=3)
        @test grid_int in [0.0, 1.0, 5.0]
    end
end
