# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

# Use MacroEconometricModels versions of StatsAPI functions
const fm_residuals = MacroEconometricModels.residuals
const fm_r2 = MacroEconometricModels.r2
const fm_predict = MacroEconometricModels.predict
const fm_nobs = MacroEconometricModels.nobs
const fm_dof = MacroEconometricModels.dof


# DGP-06 (#795): sine of the largest principal angle between the column spaces
# of A and B (0 = same subspace, 1 = orthogonal). PCA identifies loadings only
# up to rotation, so recovery is asserted on the subspace, never elementwise.
function _subspace_dist(A::AbstractMatrix, B::AbstractMatrix)
    QA = Matrix(qr(A).Q)
    QB = Matrix(qr(B).Q)
    size(QA, 2) == size(QB, 2) ||
        throw(DimensionMismatch("_subspace_dist needs equal column counts"))
    return opnorm((I - QA * QA') * QB)
end

# Shared stationary factor-transition matrices (dgp_dynamic_factors sizes r from A).
const _FM_A2 = [0.6 0.15; 0.1 0.5]
const _FM_A3 = [0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5]

@testset "Factor Model Tests" begin

    @testset "Basic Factor Model Estimation" begin
        rng = Random.Xoshiro(123)
        # DGP-06: VAR(1) factors with known loadings instead of iid draws.
        T, N, r_true = 100, 20, 3
        d = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T, idio_sd=0.3)
        X = d.X

        # Estimate factor model
        model = estimate_factors(X, r_true)

        @test model isa FactorModel
        @test size(model.factors) == (T, r_true)
        @test size(model.loadings) == (N, r_true)
        @test length(model.eigenvalues) == N
        @test model.r == r_true
        @test model.standardized == true

        # Factors should have reasonable magnitude (not exploding or collapsing)
        # T159: kept — the < 100 magnitude bound below guards the factors.
        @test all(isfinite, model.factors)
        @test maximum(abs.(model.factors)) < 100  # Reasonable bound

        # Variance explained should sum to 1
        @test isapprox(sum(model.explained_variance), 1.0, atol=1e-10)

        # Cumulative variance should be increasing
        @test issorted(model.cumulative_variance)
        @test model.cumulative_variance[end] ≈ 1.0
    end

    @testset "PCA recovery on a dynamic-factor DGP (T=500)" begin
        # DGP-06 (#795): PCA recovers the loadings subspace of a VAR-factor DGP
        # (realized distance ≈ 0.06 at seed 7).
        rng = Random.Xoshiro(7)
        T, N, r_true = 500, 30, 3
        d = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T)
        model = estimate_factors(d.X, r_true)
        Xs = vec(std(d.X, dims=1))
        # The estimator works in standardized space: truth loadings are Λ/σ.
        @test _subspace_dist(d.Lambda ./ Xs, model.loadings) < 0.15
    end

    @testset "Factor Model without Standardization" begin
        rng = Random.Xoshiro(234)
        T, N, r = 50, 10, 2
        X = dgp_dynamic_factors(rng; A=_FM_A2, N=N, T=T, idio_sd=0.5).X

        model = estimate_factors(X, r; standardize=false)

        @test model.standardized == false
        @test size(model.factors) == (T, r)
        @test size(model.loadings) == (N, r)
    end

    @testset "Prediction and Residuals" begin
        rng = Random.Xoshiro(345)
        T, N, r = 80, 15, 3
        X = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T, idio_sd=0.2).X

        model = estimate_factors(X, r)

        # Test prediction
        X_fitted = fm_predict(model)
        @test size(X_fitted) == (T, N)

        # Test residuals
        resid = fm_residuals(model)
        @test size(resid) == (T, N)

        # Residuals should be finite
        # T159: kept — the < 10 magnitude bound below guards the residuals.
        @test all(isfinite, resid)

        # Residuals should have reasonable magnitude (not exploding)
        @test maximum(abs.(resid)) < 10
    end

    @testset "R-squared Computation" begin
        rng = Random.Xoshiro(456)
        T, N, r = 100, 10, 2
        # Low idiosyncratic noise for reasonable R².
        X = dgp_dynamic_factors(rng; A=_FM_A2, N=N, T=T, idio_sd=0.1).X

        model = estimate_factors(X, r)
        r2_vals = fm_r2(model)

        @test length(r2_vals) == N
        # R² should be bounded (allow small negative values due to numerical issues)
        @test all(r2_vals .>= -0.1)
        @test all(r2_vals .<= 1.1)
        # R² values should be finite
        # T159: kept — the [-0.1, 1.1] bounds above guard R² (loose for fp, per comment).
        @test all(isfinite, r2_vals)
    end

    @testset "Information Criteria" begin
        rng = Random.Xoshiro(567)
        T, N = 100, 20
        r_true = 3
        X = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T, idio_sd=0.3).X

        max_r = 8
        ic = select_factors(X, max_r)

        @test length(ic.IC1) == max_r
        @test length(ic.IC2) == max_r
        @test length(ic.IC3) == max_r

        @test 1 <= ic.r_IC1 <= max_r
        @test 1 <= ic.r_IC2 <= max_r
        @test 1 <= ic.r_IC3 <= max_r

        # IC should be finite
        @test all(isfinite.(ic.IC1))
        @test all(isfinite.(ic.IC2))
        @test all(isfinite.(ic.IC3))
        # T159: Bai-Ng criteria select r_true = 3 on this clean fixed-data DGP
        # (consistent selection, zero MC noise — deterministic).
        @test ic.r_IC1 == 3
        @test ic.r_IC2 == 3
        @test ic.r_IC3 == 3
    end

    @testset "Scree Plot Data" begin
        rng = Random.Xoshiro(678)
        T, N, r = 100, 15, 5
        X = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, r, r), N=N, T=T).X

        model = estimate_factors(X, r)
        scree_data = scree_plot_data(model)

        @test length(scree_data.factors) == N
        @test length(scree_data.explained_variance) == N
        @test length(scree_data.cumulative_variance) == N

        # Cumulative variance should be monotonically increasing
        @test issorted(scree_data.cumulative_variance)

        # Last value should be 1
        @test scree_data.cumulative_variance[end] ≈ 1.0
    end

    @testset "StatsAPI Interface" begin
        rng = Random.Xoshiro(789)
        T, N, r = 100, 12, 3
        X = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T).X

        model = estimate_factors(X, r)

        # Test nobs
        @test fm_nobs(model) == T

        # Test dof
        df = fm_dof(model)
        @test df == N * r + T * r - r^2
        @test df > 0
    end

    @testset "Input Validation" begin
        rng = Random.Xoshiro(890)
        T, N = 50, 10
        X = randn(rng, T, N)

        # Test invalid number of factors
        @test_throws ArgumentError estimate_factors(X, 0)
        @test_throws ArgumentError estimate_factors(X, N + 1)
        @test_throws ArgumentError estimate_factors(X, -1)

        # Test IC criteria with invalid max_factors (MV4-M1: max_factors == N throws)
        @test_throws ArgumentError select_factors(X, 0)
        @test_throws ArgumentError select_factors(X, min(T, N))
        @test_throws ArgumentError select_factors(X, min(T, N) + 1)

        # MV4-M1: noiseless exact low-rank panel keeps IC finite and recovers exact rank
        let rng = Xoshiro(8911)
            X_exact = randn(rng, 80, 2) * randn(rng, 10, 2)'
            ic_ex = select_factors(X_exact, 5; standardize=false)
            @test all(isfinite, ic_ex.IC1) && all(isfinite, ic_ex.IC2) && all(isfinite, ic_ex.IC3)
            @test ic_ex.r_IC1 == 2 && ic_ex.r_IC2 == 2 && ic_ex.r_IC3 == 2
        end

        # MV4-H2: non-standardized FactorModel forecast preserves VAR intercept & non-zero mean
        let rng = Xoshiro(8912)
            T_m, N_m = 150, 10
            F_m = zeros(T_m); F_m[1] = 10.0
            for t in 2:T_m
                F_m[t] = 5.0 + 0.5 * F_m[t - 1] + 0.2 * randn(rng)
            end
            X_m = F_m * ones(1, N_m) .+ 0.1 .* randn(rng, T_m, N_m)
            fm_m = estimate_factors(X_m, 1; standardize=false)
            fc_m = forecast(fm_m, 20; p=1, ci_method=:none)
            @test abs(mean(fc_m.observables[1, :]) - mean(X_m)) < 1.5
            @test abs(mean(fc_m.observables[20, :]) - mean(X_m)) < 1.5
            fc_mb = forecast(fm_m, 10; p=1, ci_method=:bootstrap, n_boot=20, rng=Xoshiro(8913))
            @test abs(mean(fc_mb.observables[10, :]) - mean(X_m)) < 1.5
        end
    end

    @testset "Edge Cases" begin
        rng = Random.Xoshiro(901)
        # Single factor
        T, N = 100, 10
        X = dgp_dynamic_factors(rng; A=reshape([0.5], 1, 1), N=N, T=T).X
        model = estimate_factors(X, 1)
        @test size(model.factors) == (T, 1)
        @test size(model.loadings) == (N, 1)

        # Maximum number of factors
        T, N = 50, 20
        X = randn(rng, T, N)
        r_max = min(T, N)
        model = estimate_factors(X, r_max)
        @test size(model.factors) == (T, r_max)
    end

    @testset "Constant Series Handling" begin
        rng = Random.Xoshiro(12)
        T, N = 100, 10
        X = randn(rng, T, N)

        # Add a constant series
        X[:, 1] .= 5.0

        # Should not throw error due to zero variance
        model = estimate_factors(X, 2)
        @test model isa FactorModel
    end

    @testset "Explained Variance Properties" begin
        rng = Random.Xoshiro(23)
        T, N, r = 100, 20, 5
        X = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, r, r), N=N, T=T).X

        model = estimate_factors(X, r)

        # First r factors should explain more variance than later ones
        @test model.explained_variance[1] >= model.explained_variance[r]

        # Explained variance should be in descending order (eigenvalues sorted)
        @test issorted(model.explained_variance[1:r], rev=true)

        # Cumulative variance at r should equal sum of first r explained variances
        @test model.cumulative_variance[r] ≈ sum(model.explained_variance[1:r])
    end

    @testset "Reconstruction Quality" begin
        rng = Random.Xoshiro(34)
        T, N = 150, 15  # More observations for stability
        r_true = 3
        X = dgp_dynamic_factors(rng; A=_FM_A3, N=N, T=T, idio_sd=0.1).X

        model = estimate_factors(X, r_true)
        X_fitted = fm_predict(model)

        # Fitted values should be finite
        @test all(isfinite, X_fitted)
        @test size(X_fitted) == size(X)
        @test X_fitted == model.factors * model.loadings'  # T159: fitted is exactly FΛ' (bit-exact, observed 0.0)

        # R² should be computed without errors
        r2_vals = fm_r2(model)
        @test length(r2_vals) == N
        @test all(isfinite, r2_vals)
        @test minimum(r2_vals) > 0.5  # T159: clean DGP (idio_sd=0.1) reconstructs well (observed min 0.68)
    end

    @testset "Type Stability" begin
        rng = Random.Xoshiro(45)
        T, N, r = 50, 10, 2

        # Float64
        X64 = randn(rng, Float64, T, N)
        model64 = estimate_factors(X64, r)
        @test eltype(model64.factors) == Float64
        @test eltype(model64.loadings) == Float64

        # Float32
        X32 = randn(rng, Float32, T, N)
        model32 = estimate_factors(X32, r)
        @test eltype(model32.factors) == Float32
        @test eltype(model32.loadings) == Float32
    end

    @testset "Integer Input Conversion" begin
        rng = Random.Xoshiro(56)
        T, N, r = 50, 10, 2
        X_int = rand(rng, 1:10, T, N)

        model = estimate_factors(X_int, r)
        @test model isa FactorModel{Float64}
        # T159: kept — integer-conversion smoke; factor values pinned in the PCA testsets.
        @test all(isfinite, model.factors)
    end

    @testset "F-06 regression: PCA reconstruction == projection & correct Bai-Ng" begin
        # Reconstruction F·Λ' must equal the true PCA projection X·Vᵣ·Vᵣ', and
        # factors must be unit-variance (F'F/T = I). Mis-scaled factors (the F-06 bug)
        # break predict/residuals/r2 and make select_factors pick the wrong factor count.
        rng = Random.Xoshiro(20260623)
        T, N, rtrue = 200, 30, 3
        F0 = randn(rng, T, rtrue); Λ0 = randn(rng, N, rtrue)
        X = F0 * Λ0' + randn(rng, T, N)

        m = estimate_factors(X, rtrue; standardize=false)
        # projection onto the top-rtrue principal directions
        ev = eigen(Symmetric(X'X / T)); idx = sortperm(ev.values; rev=true)
        Vr = ev.vectors[:, idx[1:rtrue]]
        proj = X * Vr * Vr'
        @test isapprox(fm_predict(m), proj; rtol=1e-8, atol=1e-8)
        # factors are unit-variance: F'F/T ≈ I
        @test isapprox(m.factors' * m.factors / T, Matrix(I, rtrue, rtrue); atol=1e-8)
        # Bai-Ng recovers the true number of factors on a clear factor structure
        ic = select_factors(X, 8; standardize=false)
        @test ic.r_IC1 == rtrue
        @test ic.r_IC2 == rtrue
        @test ic.r_IC3 == rtrue
    end

    @testset "Factor Model Edge Cases" begin
        rng = Xoshiro(12345)

        @testset "Single Factor" begin
            X = dgp_dynamic_factors(rng; A=[0.8;;], N=10, T=100).X
            fm = estimate_factors(X, 1)
            @test size(fm.factors, 2) == 1
            @test fm.r == 1
            r2_vals = fm_r2(fm)
            @test all(r2_vals .>= 0.0)
            @test all(r2_vals .<= 1.0)
            @test 0.5 < sum(r2_vals) / length(r2_vals) < 0.9
        end

        @testset "Maximum Factors (r = min(T, N))" begin
            X = dgp_dynamic_factors(rng; A=[0.8 0.1; 0.0 0.7], N=10, T=50).X
            r_max = min(size(X)...)
            fm_nearmax = estimate_factors(X, r_max - 1)
            @test size(fm_nearmax.factors, 2) == r_max - 1
            @test all(fm_r2(fm_nearmax) .> 0.8)
        end

        @testset "Factors Equal Variables" begin
            X = dgp_dynamic_factors(rng; A=[0.8 0.1; 0.0 0.7], N=5, T=100).X
            fm_full = estimate_factors(X, 5)
            @test fm_full.r == 5
            @test all(fm_r2(fm_full) .> 0.95)
        end

        @testset "Dynamic Factor Model Minimal Settings" begin
            X = dgp_dynamic_factors(rng; A=[0.8;;], N=10, T=100).X
            dfm = estimate_dynamic_factors(X, 1, 1)
            @test dfm.r == 1 && dfm.p == 1
            fc = forecast(dfm, 5)
            @test size(fc.observables) == (5, 10)
        end

        @testset "GDFM with q=1" begin
            X = dgp_dynamic_factors(rng; A=[0.8;;], N=10, T=100).X
            gdfm = estimate_gdfm(X, 1)
            @test gdfm.q == 1
            shares = common_variance_share(gdfm)
            @test all(shares .>= 0.0) && all(shares .<= 1.0)
        end
    end

end
