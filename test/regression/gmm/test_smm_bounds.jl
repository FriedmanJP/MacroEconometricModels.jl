# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
import StatsAPI

const _suppress_warnings = MacroEconometricModels._suppress_warnings

@testset "SMM Parameter Transforms, Bounds & Validation" begin

@testset "Parameter Transforms" begin
    @testset "ParameterTransform construction" begin
        pt = ParameterTransform([0.0, -Inf, 0.0], [1.0, Inf, Inf])
        @test pt.lower == [0.0, -Inf, 0.0]
        @test pt.upper == [1.0, Inf, Inf]
    end

    @testset "Identity transform (unbounded)" begin
        pt = ParameterTransform([-Inf], [Inf])
        @test to_unconstrained(pt, [2.5]) ≈ [2.5]
        @test to_constrained(pt, [2.5]) ≈ [2.5]
    end

    @testset "Exp/log transform (lower bounded)" begin
        pt = ParameterTransform([0.0], [Inf])
        theta = [2.0]
        phi = to_unconstrained(pt, theta)
        @test phi ≈ [log(2.0)]
        @test to_constrained(pt, phi) ≈ theta
    end

    @testset "Negative exp transform (upper bounded)" begin
        pt = ParameterTransform([-Inf], [0.0])
        theta = [-3.0]
        phi = to_unconstrained(pt, theta)
        @test to_constrained(pt, phi) ≈ theta atol=1e-10
    end

    @testset "Logistic transform (bounded interval)" begin
        pt = ParameterTransform([0.0], [1.0])
        theta = [0.5]
        phi = to_unconstrained(pt, theta)
        theta_back = to_constrained(pt, phi)
        @test theta_back ≈ theta atol=1e-10
        # Boundary behavior
        @test to_constrained(pt, [-100.0])[1] >= 0.0
        @test to_constrained(pt, [100.0])[1] <= 1.0
        # Moderate values strictly inside bounds
        @test to_constrained(pt, [-10.0])[1] > 0.0
        @test to_constrained(pt, [10.0])[1] < 1.0
    end

    @testset "Round-trip multiple parameters" begin
        pt = ParameterTransform([0.0, -1.0, 0.0, -Inf], [1.0, 1.0, Inf, Inf])
        theta = [0.3, 0.0, 2.5, -1.0]
        phi = to_unconstrained(pt, theta)
        theta_back = to_constrained(pt, phi)
        @test theta_back ≈ theta atol=1e-10
    end

    @testset "Jacobian diagonal" begin
        pt = ParameterTransform([0.0, -Inf], [1.0, Inf])
        phi = [0.0, 3.0]
        J = transform_jacobian(pt, phi)
        @test size(J) == (2, 2)
        @test J[1, 2] == 0.0  # diagonal
        @test J[2, 1] == 0.0
        @test J[1, 1] > 0.0   # positive for logistic
        @test J[2, 2] == 1.0  # identity for unbounded
    end
end

@testset "GMM with Parameter Transforms" begin
    rng = Random.Xoshiro(42)
    true_mu = 0.7
    data = true_mu .+ 0.1 .* randn(rng, 200, 1)

    function mean_moments(theta, data)
        data .- theta[1]
    end

    bounds = ParameterTransform([0.0], [1.0])
    result = estimate_gmm(mean_moments, [0.5], data;
                          weighting=:identity, bounds=bounds)
    @test result.converged
    @test abs(result.theta[1] - true_mu) < 0.05
    @test result.theta[1] > 0.0
    @test result.theta[1] < 1.0
end

@testset "ParameterTransform coverage" begin

    @testset "Lower-only bound (a, Inf) with a != 0" begin
        # This hits lines 73-74 in to_unconstrained and line 103 in to_constrained
        # and line 131 in transform_jacobian: the (a, Inf) with finite lo != 0 branch
        pt = ParameterTransform([2.0], [Inf])
        theta = [5.0]
        phi = to_unconstrained(pt, theta)
        @test phi[1] ≈ log(5.0 - 2.0)  # log(theta - a)
        theta_back = to_constrained(pt, phi)
        @test theta_back[1] ≈ 5.0 atol=1e-12  # round-trip

        # Jacobian for (a, Inf) branch: d(a + exp(phi))/dphi = exp(phi)
        J = transform_jacobian(pt, phi)
        @test J[1, 1] ≈ exp(phi[1]) atol=1e-10
        @test J[1, 1] > 0.0

        # Verify constrained value respects lower bound
        @test to_constrained(pt, [-10.0])[1] > 2.0
        @test to_constrained(pt, [0.0])[1] ≈ 2.0 + 1.0  # a + exp(0) = a + 1
    end

    @testset "Upper-only bound (-Inf, b) with b != 0" begin
        # This hits lines 79-80 in to_unconstrained and lines 107 in to_constrained
        # and line 135 in transform_jacobian: the (-Inf, b) with finite hi != 0 branch
        pt = ParameterTransform([-Inf], [3.0])
        theta = [1.0]
        phi = to_unconstrained(pt, theta)
        @test phi[1] ≈ log(3.0 - 1.0)  # log(b - theta)
        theta_back = to_constrained(pt, phi)
        @test theta_back[1] ≈ 1.0 atol=1e-12  # round-trip

        # Jacobian for (-Inf, b) branch: d(b - exp(phi))/dphi = -exp(phi)
        J = transform_jacobian(pt, phi)
        @test J[1, 1] ≈ -exp(phi[1]) atol=1e-10
        @test J[1, 1] < 0.0

        # Verify constrained value respects upper bound
        @test to_constrained(pt, [10.0])[1] < 3.0
        @test to_constrained(pt, [0.0])[1] ≈ 3.0 - 1.0  # b - exp(0) = b - 1
    end

    @testset "Mixed bound types in a single transform" begin
        # Combines ALL branch types in one ParameterTransform:
        # 1: (-Inf, Inf) identity
        # 2: (0, Inf) exp/log
        # 3: (-Inf, 0) -exp
        # 4: (2, Inf) shifted exp
        # 5: (-Inf, 5) shifted negative exp
        # 6: (0, 1) logistic
        pt = ParameterTransform(
            [-Inf, 0.0, -Inf, 2.0, -Inf, 0.0],
            [ Inf, Inf,  0.0, Inf,  5.0, 1.0]
        )
        theta = [3.5, 2.0, -1.5, 4.0, 2.0, 0.7]
        phi = to_unconstrained(pt, theta)
        theta_back = to_constrained(pt, phi)
        @test theta_back ≈ theta atol=1e-10

        # Jacobian should be diagonal
        J = transform_jacobian(pt, phi)
        for i in 1:6, j in 1:6
            if i != j
                @test J[i, j] == 0.0
            end
        end
        # Identity element
        @test J[1, 1] == 1.0
        # (0, Inf) element
        @test J[2, 2] ≈ exp(phi[2]) atol=1e-10
        # (-Inf, 0) element
        @test J[3, 3] ≈ -exp(phi[3]) atol=1e-10
        # (2, Inf) element
        @test J[4, 4] ≈ exp(phi[4]) atol=1e-10
        # (-Inf, 5) element
        @test J[5, 5] ≈ -exp(phi[5]) atol=1e-10
        # (0, 1) logistic element
        e = exp(-phi[6])
        @test J[6, 6] ≈ (1.0 - 0.0) * e / (1.0 + e)^2 atol=1e-10
    end

    @testset "ParameterTransform construction from integers" begin
        # The outer constructor that converts Real vectors to Float64
        pt = ParameterTransform([0, -1], [1, 1])
        @test pt isa ParameterTransform{Float64}
        @test pt.lower == [0.0, -1.0]
        @test pt.upper == [1.0, 1.0]
    end

    @testset "ParameterTransform validation errors" begin
        # Length mismatch
        @test_throws DimensionMismatch ParameterTransform([0.0, 1.0], [1.0])
        # lower >= upper (non-Inf)
        @test_throws ArgumentError ParameterTransform([2.0], [1.0])
    end

    @testset "Negative lower-only bound" begin
        # (a, Inf) where a < 0
        pt = ParameterTransform([-3.0], [Inf])
        theta = [0.5]
        phi = to_unconstrained(pt, theta)
        @test phi[1] ≈ log(0.5 - (-3.0))  # log(theta - a) = log(3.5)
        @test to_constrained(pt, phi)[1] ≈ 0.5 atol=1e-12
    end

    @testset "Negative upper-only bound" begin
        # (-Inf, b) where b < 0
        pt = ParameterTransform([-Inf], [-2.0])
        theta = [-5.0]
        phi = to_unconstrained(pt, theta)
        @test phi[1] ≈ log(-2.0 - (-5.0))  # log(b - theta) = log(3.0)
        @test to_constrained(pt, phi)[1] ≈ -5.0 atol=1e-12
    end

    @testset "Float32 parameter transform" begin
        pt = ParameterTransform(Float32[0.0], Float32[1.0])
        @test pt isa ParameterTransform{Float32}
        theta = Float32[0.5]
        phi = to_unconstrained(pt, theta)
        @test eltype(phi) == Float32
        J = transform_jacobian(pt, phi)
        @test eltype(J) == Float32
    end
end

@testset "SMM validation, StatsAPI, display & bounded estimation" begin
    @testset "SMMModel validation failures" begin
        W = Matrix{Float64}(I, 3, 3)
        weighting = MacroEconometricModels.GMMWeighting{Float64}(:identity, 100, 1e-8)

        # n_moments < n_params
        @test_throws IdentificationError MacroEconometricModels.SMMModel{Float64}(
            [0.5, 0.3, 0.1], [0.01 0.0 0.0; 0.0 0.02 0.0; 0.0 0.0 0.01],
            2, 3, 100, weighting,
            Matrix{Float64}(I, 2, 2), zeros(2),
            0.0, 1.0, true, 5, 3
        )

        # sim_ratio < 1
        @test_throws ArgumentError MacroEconometricModels.SMMModel{Float64}(
            [0.5], reshape([0.01], 1, 1),
            3, 1, 100, weighting, W, zeros(3),
            0.0, 1.0, true, 5, 0
        )

        # theta length mismatch
        @test_throws DimensionMismatch MacroEconometricModels.SMMModel{Float64}(
            [0.5, 0.3], reshape([0.01], 1, 1),
            3, 1, 100, weighting, W, zeros(3),
            0.0, 1.0, true, 5, 3
        )

        # W size mismatch
        @test_throws DimensionMismatch MacroEconometricModels.SMMModel{Float64}(
            [0.5], reshape([0.01], 1, 1),
            3, 1, 100, weighting,
            Matrix{Float64}(I, 2, 2), zeros(3),
            0.0, 1.0, true, 5, 3
        )

        # g_bar length mismatch
        @test_throws DimensionMismatch MacroEconometricModels.SMMModel{Float64}(
            [0.5], reshape([0.01], 1, 1),
            3, 1, 100, weighting, W, zeros(2),
            0.0, 1.0, true, 5, 3
        )
    end

    @testset "SMM StatsAPI completeness" begin
        theta = [0.5]
        vcov_mat = reshape([0.01], 1, 1)
        W = Matrix{Float64}(I, 3, 3)
        g_bar = zeros(3)
        weighting = MacroEconometricModels.GMMWeighting{Float64}(:two_step, 100, 1e-8)
        smm = MacroEconometricModels.SMMModel{Float64}(
            theta, vcov_mat, 3, 1, 200, weighting, W, g_bar,
            1.5, 0.3, true, 10, 5
        )

        @test StatsAPI.dof(smm) == 1
        @test StatsAPI.islinear(smm) == false
        @test MacroEconometricModels.is_overidentified(smm) == true
        @test MacroEconometricModels.overid_df(smm) == 2

        # confint
        ci = confint(smm)
        @test size(ci) == (1, 2)
        @test ci[1, 1] < 0.5 < ci[1, 2]

        ci90 = confint(smm; level=0.90)
        @test ci90[1, 2] - ci90[1, 1] < ci[1, 2] - ci[1, 1] + 1e-10
    end

    @testset "SMMModel show with just-identified (no J-test block)" begin
        theta = [0.5]
        vcov_mat = reshape([0.01], 1, 1)
        W = Matrix{Float64}(I, 1, 1)
        g_bar = zeros(1)
        weighting = MacroEconometricModels.GMMWeighting{Float64}(:identity, 100, 1e-8)
        smm = MacroEconometricModels.SMMModel{Float64}(
            theta, vcov_mat, 1, 1, 100, weighting, W, g_bar,
            0.0, 1.0, false, 50, 3
        )

        io = IOBuffer()
        show(io, smm)
        str = String(take!(io))
        @test occursin("SMM", str)
        @test occursin("Converged", str)
        @test occursin("No", str)  # converged = false
        # Just-identified: no Hansen J-test block
        @test !occursin("Hansen J(", str)
        @test occursin("Overid. df", str)
    end

    @testset "SMMModel show with overidentified (J-test block)" begin
        theta = [0.5]
        vcov_mat = reshape([0.01], 1, 1)
        W = Matrix{Float64}(I, 3, 3)
        g_bar = zeros(3)
        weighting = MacroEconometricModels.GMMWeighting{Float64}(:two_step, 100, 1e-8)
        smm = MacroEconometricModels.SMMModel{Float64}(
            theta, vcov_mat, 3, 1, 200, weighting, W, g_bar,
            2.5, 0.28, true, 10, 5
        )

        io = IOBuffer()
        show(io, smm)
        str = String(take!(io))
        @test occursin("Hansen J(2)", str)
        @test occursin("2.5000", str)
        @test occursin("Prob > J", str)
        @test occursin("0.2800", str)
    end

    @testset "autocovariance_moments with integer input" begin
        # Exercises the Real-to-Float64 conversion fallback on line 212
        data_int = ones(Int, 50, 2)
        m = autocovariance_moments(data_int; lags=1)
        @test length(m) == 5
        @test all(m .== 0.0)  # constant data has zero (co)variance
    end

    @testset "estimate_smm moment count identification" begin
        # n_moments < n_params should fail
        _suppress_warnings() do
            rng = Random.Xoshiro(42)
            data = randn(rng, 100, 1)

            function sim_fn_bad(theta, T_periods, burn; rng=Random.default_rng())
                reshape(randn(rng, T_periods), :, 1)
            end

            # moments_fn returns 1 moment but theta has 3 params
            @test_throws IdentificationError estimate_smm(
                sim_fn_bad,
                d -> [mean(d)],
                [0.1, 0.2, 0.3], data;
                sim_ratio=2, burn=10,
                rng=Random.Xoshiro(1))
        end
    end

    @testset "smm_data_covariance" begin
        rng = Random.Xoshiro(42)
        data = randn(rng, 200, 2)
        Omega = MacroEconometricModels.smm_data_covariance(
            data, d -> autocovariance_moment_contributions(d; lags=1); hac=false)
        @test size(Omega) == (5, 5)
        @test all(isfinite, Omega)
        @test all(diag(Omega) .>= 0)  # T159: moment covariance diagonal (exact, by construction)

        # With HAC + explicit bandwidth
        Omega_hac = MacroEconometricModels.smm_data_covariance(
            data, d -> autocovariance_moment_contributions(d; lags=1); hac=true, bandwidth=3)
        @test size(Omega_hac) == (5, 5)
    end

    @testset "estimate_smm with bounds and identity weighting" begin
        # Combines bounds + identity weighting to exercise both paths simultaneously
        _suppress_warnings() do
            rng = Random.Xoshiro(77)
            y = zeros(300)
            for t in 2:300
                y[t] = 0.6 * y[t-1] + 0.4 * randn(rng)
            end
            data = reshape(y, :, 1)

            function sim_bounded(theta, T_periods, burn; rng=Random.default_rng())
                rho = theta[1]
                sim = zeros(T_periods + burn)
                for t in 2:(T_periods + burn)
                    sim[t] = clamp(rho, -0.99, 0.99) * sim[t-1] + randn(rng)
                end
                reshape(sim[(burn+1):end], :, 1)
            end

            bounds = ParameterTransform([-1.0], [1.0])
            result = estimate_smm(sim_bounded, d -> autocovariance_moments(d; lags=1),
                                  [0.3], data;
                                  sim_ratio=3, burn=25, weighting=:identity,
                                  bounds=bounds, max_iter=200,
                                  rng=Random.Xoshiro(42))
            @test result isa SMMModel{Float64}
            @test -1.0 < result.theta[1] < 1.0
        end
    end

    @testset "M34: ParameterTransform overflow-free Jacobian & bound validation" begin
        t_unit = ParameterTransform([0.0], [1.0])
        t_box  = ParameterTransform([-2.0, 0.0], [3.0, 10.0])

        # Extreme unconstrained inputs ±800 must NOT overflow exp(-phi) to Inf/NaN
        J_neg = transform_jacobian(t_unit, [-800.0])
        J_pos = transform_jacobian(t_unit, [800.0])
        @test J_neg == [0.0;;]
        @test J_pos == [0.0;;]
        @test all(isfinite, to_constrained(t_unit, [-800.0]))
        @test all(isfinite, to_constrained(t_unit, [800.0]))
        @test to_constrained(t_unit, [-800.0])[1] == 0.0
        @test to_constrained(t_unit, [800.0])[1] == 1.0

        J_box = transform_jacobian(t_box, [-800.0, 800.0])
        @test all(isfinite, J_box) && J_box == zeros(2, 2)

        # Unconstrained (-Inf, Inf) stays valid
        t_free = ParameterTransform([-Inf], [Inf])
        @test to_constrained(t_free, [3.5]) == [3.5]

        # Inverted, equal-infinite, and NaN bounds must throw ArgumentError
        @test_throws ArgumentError ParameterTransform([Inf], [-Inf])
        @test_throws ArgumentError ParameterTransform([Inf], [Inf])
        @test_throws ArgumentError ParameterTransform([-Inf], [-Inf])
        @test_throws ArgumentError ParameterTransform([NaN], [1.0])
        @test_throws ArgumentError ParameterTransform([0.0], [NaN])
        @test_throws ArgumentError ParameterTransform([2.0], [1.0])
        @test_throws ArgumentError ParameterTransform([1.0], [1.0])
    end
end

end  # outer testset
