# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Tests for Mountford & Uhlig (2009) penalty-function SVAR identification.

using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

@testset "Mountford-Uhlig (2009) Penalty Function Identification" begin

    @testset "Spherical coordinate unit norm" begin
        for m in [2, 3, 4, 5]
            theta = rand(Xoshiro(42 + m), m - 1) .* 2π
            x = MacroEconometricModels._spherical_to_unit_vector(theta, m)
            @test length(x) == m
            @test isapprox(norm(x), 1.0; atol=1e-12)
        end

        x1 = MacroEconometricModels._spherical_to_unit_vector(Float64[], 1)
        @test x1 == [1.0]
    end

    @testset "Spherical coordinates cover full space" begin
        rng = Xoshiro(100)
        m = 3
        vecs = [
            MacroEconometricModels._spherical_to_unit_vector(rand(rng, m - 1) .* 2π, m)
            for _ in 1:10
        ]
        @test !all(v -> isapprox(v, vecs[1]; atol=1e-8), vecs[2:end])
    end

    @testset "Q orthogonality — no zero restrictions" begin
        rng = Xoshiro(12345)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
        ]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test norm(result.Q' * result.Q - I(n)) < 1e-8
        @test norm(result.Q * result.Q' - I(n)) < 1e-8
        for j in 1:n
            @test isapprox(norm(result.Q[:, j]), 1.0; atol=1e-8)
        end
    end

    @testset "Q orthogonality — with zero restrictions" begin
        rng = Xoshiro(23456)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test norm(result.Q' * result.Q - I(n)) < 1e-8
        @test norm(result.Q * result.Q' - I(n)) < 1e-8
    end

    @testset "Zero restrictions enforced exactly" begin
        rng = Xoshiro(34567)
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1), zero_restriction(3, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test abs(result.irf[1, 2, 1]) < 1e-8
        @test abs(result.irf[1, 3, 1]) < 1e-8
    end

    @testset "Zero restrictions at non-zero horizon" begin
        rng = Xoshiro(45678)
        T_obs, n, p = 200, 3, 2
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(1, 1; horizon=1)],
            signs=[sign_restriction(2, 2, :positive)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test abs(result.irf[2, 1, 1]) < 1e-8
    end

    @testset "Pure sign restrictions — convergence" begin
        rng = Xoshiro(56789)
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
        ])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=15, n_refine=3, max_iter_coarse=150, max_iter_fine=500, rng=rng)

        @test result isa UhligSVARResult
        @test result.converged == true
        @test result.irf[1, 1, 1] > 0
        @test result.irf[1, 2, 2] > 0
        @test result.penalty < 0
    end

    @testset "Mixed zero and sign restrictions" begin
        rng = Xoshiro(67890)
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; B0=[1.0 0.0 0.0; 0.5 1.0 0.0; 0.3 -0.2 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive), sign_restriction(3, 2, :negative)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test abs(result.irf[1, 2, 1]) < 1e-8
        if result.converged
            @test result.irf[1, 1, 1] > 0
            @test result.irf[1, 3, 2] < 0
        end
    end

    @testset "Full Cholesky zeros ≈ Cholesky identification" begin
        rng = Xoshiro(78901)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1), zero_restriction(3, 1), zero_restriction(3, 2)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        Q_chol = Matrix{Float64}(I, n, n)
        irf_chol = MacroEconometricModels.compute_irf(model, Q_chol, 10)

        @test abs(result.irf[1, 2, 1]) < 1e-8
        @test abs(result.irf[1, 3, 1]) < 1e-8
        @test abs(result.irf[1, 3, 2]) < 1e-8
        for j in 1:n
            @test isapprox(abs(result.irf[1, j, j]), abs(irf_chol[1, j, j]); rtol=0.05)
        end
    end

    @testset "Uhlig Q satisfies same restrictions as Arias" begin
        rng = Xoshiro(89012)
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(3, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=15, n_refine=3, max_iter_coarse=150, max_iter_fine=500, rng=rng)

        if result.converged
            @test MacroEconometricModels._check_zero_restrictions(result.irf, restrictions)
            @test MacroEconometricModels._check_sign_restrictions(result.irf, restrictions)
        end
    end

    @testset "n=2 system" begin
        rng = Xoshiro(90123)
        T_obs, n, p = 150, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
        result = identify_uhlig(model, restrictions, 5;
            n_starts=8, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test result isa UhligSVARResult
        @test size(result.Q) == (n, n)
        @test size(result.irf) == (5, n, n)
        @test norm(result.Q' * result.Q - I(n)) < 1e-8
    end

    @testset "Error handling" begin
        @testset "No sign restrictions throws error" begin
            rng = Xoshiro(12321)
            model = estimate_var(randn(rng, 100, 2), 1)
            restrictions = SVARRestrictions(2; zeros=[zero_restriction(2, 1)])
            @test_throws ArgumentError identify_uhlig(model, restrictions, 5)
        end

        @testset "Dimension mismatch throws error" begin
            rng = Xoshiro(23232)
            model = estimate_var(randn(rng, 100, 2), 1)
            restrictions = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
            @test_throws DimensionMismatch identify_uhlig(model, restrictions, 5)
        end

        @testset "Over-constrained zero restrictions" begin
            rng = Xoshiro(34343)
            model = estimate_var(randn(rng, 100, 2), 1)
            restrictions = SVARRestrictions(2;
                zeros=[zero_restriction(1, 1), zero_restriction(2, 1)],
                signs=[sign_restriction(1, 2, :positive)])
            @test_throws IdentificationError identify_uhlig(model, restrictions, 5)
        end
    end

    @testset "Reproducibility with same seed" begin
        rng = Xoshiro(54321)
        model = estimate_var(randn(rng, 150, 2), 1)
        restrictions = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])

        result1 = identify_uhlig(model, restrictions, 5;
            n_starts=3, n_refine=1, max_iter_coarse=50, max_iter_fine=100,
            rng=Xoshiro(11111))
        result2 = identify_uhlig(model, restrictions, 5;
            n_starts=3, n_refine=1, max_iter_coarse=50, max_iter_fine=100,
            rng=Xoshiro(11111))

        @test result1.Q ≈ result2.Q
        @test result1.irf ≈ result2.irf
        @test result1.penalty ≈ result2.penalty
    end

    @testset "Penalty values are finite and negative" begin
        rng = Xoshiro(65432)
        T_obs, n, p = 200, 3, 1
        model = estimate_var(randn(rng, T_obs, n), p)

        restrictions = SVARRestrictions(n; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
        ])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=10, n_refine=2, max_iter_coarse=100, max_iter_fine=300, rng=rng)

        @test result.penalty ≈ sum(result.shock_penalties)
        @test result.penalty < 0
        @test length(result.shock_penalties) == n
        @test result.shock_penalties[1] < -0.5
        @test result.shock_penalties[2] < -0.5
        @test result.shock_penalties[3] == 0.0
    end

    @testset "Display, report and refs" begin
        rng = Xoshiro(76543)
        model3 = estimate_var(randn(rng, 150, 3), 1)
        restrictions3 = SVARRestrictions(3;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])
        res3 = identify_uhlig(model3, restrictions3, 10;
            n_starts=8, n_refine=2, max_iter_coarse=100, max_iter_fine=200, rng=rng)

        io = IOBuffer()
        show(io, res3)
        output = String(take!(io))
        @test contains(output, "Mountford-Uhlig")
        @test contains(output, "Variables")
        @test contains(output, "Converged")
        @test contains(output, "Per-Shock")

        model2 = estimate_var(randn(Xoshiro(87654), 150, 2), 1)
        res2 = identify_uhlig(model2, SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)]), 5;
            n_starts=5, n_refine=2, max_iter_coarse=100, max_iter_fine=200, rng=Xoshiro(87654))
        redirect_stdout(devnull) do
            report(res2)
        end
        @test res2 isa UhligSVARResult

        io_refs = IOBuffer()
        refs(io_refs, res2)
        ref_out = String(take!(io_refs))
        @test contains(ref_out, "Mountford")
        @test contains(ref_out, "Uhlig")
        @test contains(ref_out, "2009")
    end

    @testset "_uhlig_n_params computation" begin
        restrictions = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
        @test MacroEconometricModels._uhlig_n_params(3, restrictions) == 3

        restrictions2 = SVARRestrictions(
            3; zeros=[zero_restriction(2, 1)], signs=[sign_restriction(1, 1, :positive)])
        @test MacroEconometricModels._uhlig_n_params(3, restrictions2) == 2

        restrictions3 = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        @test MacroEconometricModels._uhlig_n_params(2, restrictions3) == 1
    end

    @testset "Larger system (4 variables)" begin
        rng = Xoshiro(11111)
        T_obs, n, p = 300, 4, 1
        Y = dgp_var(rng; A=[0.5 0.1 0.0 0.0; 0.0 0.4 0.1 0.0;
                            0.0 0.0 0.35 0.05; 0.05 0.0 0.0 0.3],
                    B0=[1.0 0.0 0.0 0.0; 0.4 1.0 0.0 0.0;
                        0.2 0.3 1.0 0.0; 0.1 0.2 0.3 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; signs=[
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
            sign_restriction(3, 3, :negative),
        ])

        result = identify_uhlig(model, restrictions, 10;
            n_starts=12, n_refine=3, max_iter_coarse=150, max_iter_fine=400, rng=rng)

        @test result isa UhligSVARResult
        @test size(result.irf) == (10, 4, 4)
        @test norm(result.Q' * result.Q - I(n)) < 1e-8
        if result.converged
            @test result.irf[1, 1, 1] > 0
            @test result.irf[1, 2, 2] > 0
            @test result.irf[1, 3, 3] < 0
        end
    end

    @testset "Near-singular covariance doesn't crash" begin
        rng = Xoshiro(22222)
        T_obs, n, p = 200, 3, 1
        Y = randn(rng, T_obs, n)
        Y[:, 3] = Y[:, 1] + 0.01 * randn(rng, T_obs)
        model = estimate_var(Y, p)

        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
        result = identify_uhlig(model, restrictions, 5;
            n_starts=8, n_refine=2, max_iter_coarse=100, max_iter_fine=200, rng=rng)

        @test result isa UhligSVARResult
        @test all(isfinite, result.irf)
        @test result.converged == true
        @test result.irf[1, 1, 1] > 0
    end

    @testset "IRF dimensions and finiteness" begin
        rng = Xoshiro(33333)
        T_obs, n, p = 200, 3, 2
        model = estimate_var(randn(rng, T_obs, n), p)

        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])
        horizon = 20
        result = identify_uhlig(model, restrictions, horizon;
            n_starts=8, n_refine=2, max_iter_coarse=100, max_iter_fine=200, rng=rng)

        @test size(result.irf) == (horizon, n, n)
        @test all(isfinite, result.irf)
        @test result.irf[1, 1, 1] > 0

        L = MacroEconometricModels.safe_cholesky(model.Sigma)
        expected_impact = L * result.Q
        @test isapprox(result.irf[1, :, :], expected_impact; atol=1e-8)
    end

    @testset "Wave 5A Uhlig regressions (MV2-H05: free_dim=1 det<0 & duplicate zeros)" begin
        # free_dim == 1: both det(B0) > 0 and det(B0) < 0 orientations must be searched
        let rng = Xoshiro(44441)
            Y2 = dgp_var(rng; A=[0.4 0.1; 0.0 0.3], B0=[1.0 0.0; 0.4 1.0], T=200).Y
            m2 = estimate_var(Y2, 1)
            r_pos = SVARRestrictions(2;
                zeros=[zero_restriction(2, 1)],
                signs=[sign_restriction(1, 1, :positive), sign_restriction(2, 2, :positive)])
            r_neg = SVARRestrictions(2;
                zeros=[zero_restriction(2, 1)],
                signs=[sign_restriction(1, 1, :positive), sign_restriction(2, 2, :negative)])
            u_pos = identify_uhlig(m2, r_pos, 4; n_starts=6, n_refine=2,
                                   max_iter_coarse=80, max_iter_fine=160, rng=Xoshiro(44442))
            u_neg = identify_uhlig(m2, r_neg, 4; n_starts=6, n_refine=2,
                                   max_iter_coarse=80, max_iter_fine=160, rng=Xoshiro(44443))
            @test u_pos.converged && u_pos.penalty < 0
            @test u_pos.irf[1, 1, 1] > 0 && u_pos.irf[1, 2, 2] > 0
            @test abs(u_pos.irf[1, 2, 1]) < 1e-8
            @test u_neg.converged && u_neg.penalty < 0
            @test u_neg.irf[1, 1, 1] > 0 && u_neg.irf[1, 2, 2] < 0
            @test abs(u_neg.irf[1, 2, 1]) < 1e-8
            @test det(u_pos.Q) * det(u_neg.Q) < 0
        end

        # Duplicate zero restrictions must deduplicate cleanly without DimensionMismatch
        let rng = Xoshiro(44444)
            m3 = estimate_var(randn(rng, 150, 3), 1)
            r_dup = SVARRestrictions(3;
                zeros=[zero_restriction(2, 1), zero_restriction(2, 1)],
                signs=[sign_restriction(1, 1, :positive)])
            u_dup = identify_uhlig(m3, r_dup, 4; n_starts=4, n_refine=1,
                                   max_iter_coarse=60, max_iter_fine=120, rng=Xoshiro(44445))
            @test u_dup isa UhligSVARResult
            @test norm(u_dup.Q' * u_dup.Q - I(3)) < 1e-8
            @test abs(u_dup.irf[1, 2, 1]) < 1e-8
            @test u_dup.irf[1, 1, 1] > 0
        end
    end
end
