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

@testset "Local Projections — Smooth LP" begin

    @testset "Smooth LP (Barnichon & Brownlees 2019)" begin
        rng = Xoshiro(42)
        T, n = 200, 2
        Y = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=T).Y
        horizon = 15

        std_model = estimate_lp(Y, 1, horizon; lags=4)
        std_irf = irf(std_model)

        smooth_model = estimate_smooth_lp(Y, 1, horizon; degree=3, n_knots=4, lambda=1.0)
        @test smooth_model isa SmoothLPModel
        @test size(smooth_model.irf_values) == (horizon + 1, n)

        basis = smooth_model.spline_basis
        @test basis.degree == 3
        @test size(basis.basis_matrix, 1) == horizon + 1
        @test all(isapprox.(sum(basis.basis_matrix; dims=2), 1.0; atol=1e-12))

        smooth_result = irf(smooth_model)
        @test smooth_result isa LPImpulseResponse
        @test mean(smooth_result.se) <= mean(std_irf.se) * 1.5
    end

    @testset "B-Spline Basis Functions & Accessors" begin
        horizons = collect(0:10)

        basis_d0 = MacroEconometricModels.bspline_basis(horizons, 0, 2; T=Float64)
        @test size(basis_d0.basis_matrix, 1) == 11
        @test basis_d0.degree == 0
        @test all(isapprox.(sum(basis_d0.basis_matrix; dims=2), 1.0; atol=1e-12))

        basis_d1 = MacroEconometricModels.bspline_basis(horizons, 1, 2; T=Float64)
        @test basis_d1.degree == 1
        @test all(isapprox.(sum(basis_d1.basis_matrix; dims=2), 1.0; atol=1e-12))

        basis_d3 = MacroEconometricModels.bspline_basis(horizons, 3, 4; T=Float64)
        @test basis_d3.degree == 3
        @test MacroEconometricModels.n_basis(basis_d3) == 4 + 3 + 1
        @test all(isapprox.(sum(basis_d3.basis_matrix; dims=2), 1.0; atol=1e-12))

        R = MacroEconometricModels.roughness_penalty_matrix(basis_d3)
        @test size(R, 1) == size(R, 2)
        @test issymmetric(R)

        # BSplineBasis accessor
        basis_15 = MacroEconometricModels.bspline_basis(collect(0:15), 3, 4; T=Float64)
        @test MacroEconometricModels.n_basis(basis_15) == 4 + 3 + 1
        @test size(basis_15.basis_matrix, 2) == MacroEconometricModels.n_basis(basis_15)
        @test all(isapprox.(sum(basis_15.basis_matrix; dims=2), 1.0; atol=1e-12))
    end

    @testset "BSpline basis value at boundaries" begin
        knots = Float64[0, 0, 0, 0, 5, 10, 15, 15, 15, 15]
        degree = 3
        # Clamped B-splines interpolate 1 at both the left and right boundaries
        v0 = MacroEconometricModels.bspline_basis_value(0.0, 1, degree, knots)
        @test v0 == 1.0
        v_end = MacroEconometricModels.bspline_basis_value(15.0, 6, degree, knots)
        @test v_end == 1.0
        @test isfinite(v_end)

        basis = MacroEconometricModels.bspline_basis(collect(0:15), degree, 4; T=Float64)
        @test all(isapprox.(sum(basis.basis_matrix; dims=2), 1.0; atol=1e-12))
    end

    @testset "Smooth LP Cross-Validation" begin
        rng = Xoshiro(88888)
        Y_cv = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=200).Y

        lambda_grid = Float64.([0.01, 0.1, 1.0, 10.0])
        optimal_lambda = MacroEconometricModels.cross_validate_lambda(
            Y_cv, 1, 10; lambda_grid=lambda_grid, k_folds=3, lags=2
        )
        @test optimal_lambda in lambda_grid
        @test optimal_lambda > 0

        # Smoke + rejection of unknown kwargs (#697)
        rng = Xoshiro(88920)
        Y_sm = randn(rng, 200, 2)
        best_lambda = cross_validate_lambda(Y_sm, 1, 8; k_folds=3)
        @test best_lambda > 0
        @test_throws ArgumentError cross_validate_lambda(Y_sm, 1, 8; n_folds=3)

        # Higher lambda penalty
        rng = Xoshiro(88921)
        Y_sm2 = randn(rng, 200, 2)
        model_sm = estimate_smooth_lp(Y_sm2, 1, 8; degree=3, n_knots=4, lambda=10.0)
        @test model_sm isa SmoothLPModel
        @test irf(model_sm) isa LPImpulseResponse
    end

    @testset "Smooth LP cross-validation scores held-out data (T092 #191)" begin
        rng = Xoshiro(2718)
        Y_hld = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2), T=220).Y
        grid = collect(10.0 .^ (-4:1.0:2))
        errs = MacroEconometricModels._smooth_lp_cv_errors(Y_hld, 1, 6; lambda_grid=grid, k_folds=5, lags=2)
        @test length(errs) == length(grid)
        @test all(isfinite, errs)
        @test all(errs .>= 0)
        @test maximum(errs) > 0
        @test length(unique(round.(errs, digits=10))) > 1
        lam = cross_validate_lambda(Y_hld, 1, 6; lambda_grid=grid, k_folds=5, lags=2)
        @test lam == grid[argmin(errs)]
    end

    @testset "Smooth LP full cross-horizon covariance (T103 #202)" begin
        rng = Xoshiro(1234)
        Y_sc = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2), T=200).Y
        H = 8
        ce = MacroEconometricModels.create_cov_estimator(:newey_west, Float64)
        Sig = MacroEconometricModels._lp_shock_irf_covariance(Y_sc, 1, H, 2, [1, 2], ce, 1)
        @test size(Sig) == (H + 1, H + 1)
        @test issymmetric(Sig)

        # (1) Diagonal reproduces per-horizon LP beta_se^2
        lp_res = MacroEconometricModels.irf(MacroEconometricModels.estimate_lp(Y_sc, 1, H; lags=2))
        bse = lp_res.se[:, 1]
        @test diag(Sig) ≈ bse .^ 2 atol=1e-10

        # (2) Off-diagonals are non-negligible (overlapping-horizon correlation)
        @test maximum(abs.(Sig - Diagonal(diag(Sig)))) > 0.2 * maximum(diag(Sig))

        # (3) Reported smooth-LP band uses full covariance and differs from diagonal-only
        m = estimate_smooth_lp(Y_sc, 1, H; lambda=1.0, lags=2)
        B = m.spline_basis.basis_matrix
        R = MacroEconometricModels.roughness_penalty_matrix(m.spline_basis)
        W = Diagonal(1 ./ (bse .^ 2 .+ eps()))
        reg_inv = inv(B' * W * B + 1.0 * R)
        V_full = reg_inv * (B' * W * Sig * W * B) * reg_inv
        V_diag = reg_inv * (B' * W * Diagonal(diag(Sig)) * W * B) * reg_inv
        se_full = [sqrt(B[h, :]' * V_full * B[h, :]) for h in 1:(H + 1)]
        se_diag = [sqrt(B[h, :]' * V_diag * B[h, :]) for h in 1:(H + 1)]
        @test !isapprox(se_full, se_diag; rtol=1e-3)
        @test m.irf_se[:, 1] ≈ se_full atol=1e-8
    end

    @testset "Smooth LP Comparison Function" begin
        rng = Xoshiro(99999)
        Y_cmp = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=150).Y

        comparison = MacroEconometricModels.compare_smooth_lp(Y_cmp, 1, 10; lambda=1.0, lags=2)
        @test haskey(comparison, :standard_irf)
        @test haskey(comparison, :smooth_irf)
        @test haskey(comparison, :variance_reduction)
        @test comparison.standard_irf isa LPImpulseResponse
        @test comparison.smooth_irf isa LPImpulseResponse
        @test comparison.variance_reduction > 0
    end

    @testset "SmoothLPModel StatsAPI & Predict" begin
        rng = Random.Xoshiro(7042)
        Y = randn(rng, 200, 3)
        slp = MacroEconometricModels._suppress_warnings() do
            estimate_smooth_lp(Y, 1, 8; lags=2)
        end
        @test coef(slp) isa Matrix
        @test residuals(slp) isa Matrix
        @test vcov(slp) isa Matrix
        @test nobs(slp) == 200
        @test islinear(slp) == true

        rng = Xoshiro(99001)
        T_pr, n_pr, horizon, lags = 200, 2, 5, 2
        Y_pr = zeros(T_pr, n_pr)
        for t in 2:T_pr
            Y_pr[t, :] = 0.5 * Y_pr[t-1, :] + randn(rng, n_pr)
        end
        model = estimate_smooth_lp(Y_pr, 1, horizon; degree=3, n_knots=4, lambda=1.0, lags=lags)
        pred = predict(model)
        res = residuals(model)
        @test size(pred) == size(res)

        Y_pooled = vcat([begin
            T_obs = size(model.Y, 1)
            t_start, t_end = MacroEconometricModels.compute_horizon_bounds(T_obs, h, model.lags)
            MacroEconometricModels.build_response_matrix(model.Y, h, t_start, t_end, model.response_vars)
        end for h in 0:model.horizon]...)
        @test pred + res ≈ Y_pooled
    end
end
