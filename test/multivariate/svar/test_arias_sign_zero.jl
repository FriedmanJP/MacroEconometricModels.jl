# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Arias, Rubio-Ramírez, and Waggoner (2018) SVAR sign/zero/mixed & Bayesian identification tests.

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

@testset "Arias et al. (2018) Sign, Zero & Mixed Identification" begin

    @testset "Pure Sign Restrictions" begin
        rng = Xoshiro(12345)  # DGP-02: explicit rng
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        signs = [
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
        ]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        @test result isa AriasSVARResult
        @test length(result.Q_draws) > 0
        @test length(result.Q_draws) == length(result.weights)
        @test result.acceptance_rate > 0

        for Q in result.Q_draws
            @test norm(Q' * Q - I) < 1e-10
            @test norm(Q * Q' - I) < 1e-10
        end

        for i in 1:size(result.irf_draws, 1)
            irf_d = result.irf_draws[i, :, :, :]
            @test irf_d[1, 1, 1] > 0
            @test irf_d[1, 2, 2] > 0
        end

        @test abs(sum(result.weights) - 1.0) < 1e-10
    end

    @testset "Pure Zero Restrictions (Cholesky-like)" begin
        rng = Xoshiro(23456)  # DGP-02: explicit rng
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        # Cholesky-equivalent zero restrictions (package RWZ convention: shock 1
        # most restricted, so impact is UPPER-triangular)
        zeros_r = [
            zero_restriction(2, 1),
            zero_restriction(3, 1),
            zero_restriction(3, 2),
        ]
        restrictions = SVARRestrictions(n; zeros=zeros_r)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        @test length(result.Q_draws) > 0
        for i in 1:size(result.irf_draws, 1)
            irf_d = result.irf_draws[i, :, :, :]
            @test abs(irf_d[1, 2, 1]) < 1e-10
            @test abs(irf_d[1, 3, 1]) < 1e-10
            @test abs(irf_d[1, 3, 2]) < 1e-10
        end
    end

    @testset "Mixed Zero and Sign Restrictions" begin
        rng = Xoshiro(34567)  # DGP-02: explicit rng
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; B0=[1.0 0.0 0.0; 0.5 1.0 0.0; 0.3 -0.2 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        zeros_r = [zero_restriction(2, 1)]
        signs = [
            sign_restriction(1, 1, :positive),
            sign_restriction(3, 2, :negative),
        ]
        restrictions = SVARRestrictions(n; zeros=zeros_r, signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=200, rng=rng)

        @test length(result.Q_draws) > 0
        for i in 1:size(result.irf_draws, 1)
            irf_d = result.irf_draws[i, :, :, :]
            @test abs(irf_d[1, 2, 1]) < 1e-10
            @test irf_d[1, 1, 1] > 0
            @test irf_d[1, 3, 2] < 0
        end
    end

    @testset "Zero Restrictions at Different Horizons" begin
        rng = Xoshiro(45678)  # DGP-02: explicit rng
        T_obs, n, p = 200, 2, 2
        Y = dgp_var(rng; A=[[0.5 0.1; 0.0 0.4], [0.1 0.0; 0.0 0.1]],
                    B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        # Lone non-impact zero on shock 2 is exact-identified for n=2 after RWZ shock permutation (MV2-C02)
        zeros_r = [zero_restriction(1, 2; horizon=1)]
        restrictions = SVARRestrictions(n; zeros=zeros_r)
        st = check_identification(model, restrictions; rng=Xoshiro(45679))
        @test st.status === :exact
        res_h1 = identify_arias(model, restrictions, 10; n_draws=6, n_rotations=100, rng=rng)
        @test length(res_h1.Q_draws) >= 1
        for i in 1:size(res_h1.irf_draws, 1)
            @test abs(res_h1.irf_draws[i, 2, 1, 2]) < 1e-9
        end

        # Textbook n=2 Cholesky zero on shock 2 is exact-identified
        r_chol = SVARRestrictions(n; zeros=[zero_restriction(1, 2)],
                                  signs=[sign_restriction(1, 1, :positive),
                                         sign_restriction(2, 2, :positive)])
        @test check_identification(model, r_chol; rng=Xoshiro(45680)).status === :exact
        res_chol = identify_arias(model, r_chol, 6; n_draws=4, n_rotations=80, rng=Xoshiro(45681))
        @test length(res_chol.Q_draws) >= 1
        for i in 1:size(res_chol.irf_draws, 1)
            @test abs(res_chol.irf_draws[i, 1, 1, 2]) < 1e-10
        end
    end

    @testset "Wave 5A Regressions: RWZ Global Rank, Bayesian α_s Weighting, Unit-Effect & Modal KDE" begin
        # MV2-C02: n=3 underidentified mix [a0_zero(2,1), a0_zero(3,1), zero(1,2)]
        let rng = Xoshiro(50101)
            Y3 = dgp_var(rng; T=180).Y
            m3 = estimate_var(Y3, 1)
            r_under = SVARRestrictions(3; zeros=[
                a0_zero_restriction(2, 1),
                a0_zero_restriction(3, 1),
                zero_restriction(1, 2),
            ])
            st_u = check_identification(m3, r_under; n_points=6, rng=Xoshiro(50102))
            @test st_u.status === :under
            @test_throws IdentificationError identify_arias(
                m3, r_under, 5; n_draws=2, n_rotations=20, rng=Xoshiro(50103))
        end

        # MV2-C03: identify_arias_bayesian posterior weighting invariant to n_rotations
        let rng = Xoshiro(50104)
            Y2 = randn(rng, 80, 2)
            post = estimate_bvar(Y2, 1; n_draws=12, burnin=3, rng=Xoshiro(50105))
            r_s = SVARRestrictions(2; signs=[
                sign_restriction(1, 1, :positive),
                sign_restriction(2, 1, :positive),
            ])
            b_lo = identify_arias_bayesian(post, r_s, 4; n_rotations=20, rng=Xoshiro(50106))
            b_hi = identify_arias_bayesian(post, r_s, 4; n_rotations=120, rng=Xoshiro(50107))
            @test b_lo isa BayesianSetIdentifiedSVAR
            @test b_hi isa BayesianSetIdentifiedSVAR
            @test isapprox(sum(b_lo.weights), 1.0; atol=1e-12)
            @test isapprox(sum(b_hi.weights), 1.0; atol=1e-12)
            @test isapprox(irf_mean(b_lo)[1, 1, 1], irf_mean(b_hi)[1, 1, 1]; atol=0.15)
            # M-04: BayesianSetIdentifiedSVAR works in all set summaries
            mt_b = median_target(b_hi)
            @test size(mt_b.irf) == (4, 2, 2)
            mm_b = modal_model(b_hi)
            @test size(mm_b.irf) == (4, 2, 2)
            jlo, jhi = joint_band(b_hi; conf_level=0.68, loss=:quadratic)
            @test all(jlo .<= jhi)
            jlo_a, jhi_a = joint_band(b_hi; conf_level=0.68, loss=:absolute)
            @test all(jlo_a .<= jhi_a)
            slo_b, shi_b = sup_t_band(b_hi; conf_level=0.68)
            @test all(slo_b .<= shi_b)
        end

        # M-02: irf_mean normalizes by sum(weights)
        let rng = Xoshiro(50108)
            Q1 = Matrix{Float64}(I, 2, 2)
            Q2 = [0.0 -1.0; 1.0 0.0]
            irfs = zeros(2, 2, 2, 2)
            irfs[1, :, :, :] .= 1.0
            irfs[2, :, :, :] .= 5.0
            res_u = AriasSVARResult{Float64}(
                [Q1, Q2], irfs, [2.0, 6.0], 1.0, SVARRestrictions(2),
                1.0, 0.5, ["y1", "y2"], ["Shock 1", "Shock 2"], 0, 0, 0.0, 0.0)
            @test isapprox(irf_mean(res_u), fill(4.0, 2, 2, 2); atol=1e-12)
            _ = randn(rng)
        end

        # MV2-H07: frequentist set-ID normalize=:unit_effect normalizes every draw individually
        let rng = Xoshiro(50109)
            Y2 = randn(rng, 120, 2)
            m2 = estimate_var(Y2, 1)
            chk = ir -> ir[1, 1, 1] > 0.1 && ir[1, 2, 2] > 0.1
            ir_ue = irf(m2, 4; method=:sign, check_func=chk, max_draws=200,
                        normalize=:unit_effect, rng=Xoshiro(50110))
            @test isapprox(ir_ue.values[1, 1, 1], 1.0; atol=1e-10)
            @test isapprox(ir_ue.ci_lower[1, 1, 1], 1.0; atol=1e-10)
            @test isapprox(ir_ue.ci_upper[1, 1, 1], 1.0; atol=1e-10)
        end

        # MV1-H13 & BONUS-KD-01: row-order-invariant KDE bandwidth & bimodal modal_model
        let rng = Xoshiro(50111)
            X = vcat(randn(rng, 50, 4) .* 0.1 .+ 3.0, randn(rng, 50, 4) .* 0.1 .- 3.0)
            h1 = MacroEconometricModels._default_kde_bandwidth(X)
            perm = randperm(rng, size(X, 1))
            h2 = MacroEconometricModels._default_kde_bandwidth(X[perm, :])
            @test isfinite(h1) && h1 > 0
            @test isapprox(h1, h2; rtol=1e-12)

            # Bimodal set-ID draws: two tight clusters at ±3, empty trough at 0 (plus 1 stray at 0)
            n_d = 61
            irf_bi = zeros(n_d, 1, 2, 2)
            Qs_bi = [Matrix{Float64}(I, 2, 2) for _ in 1:n_d]
            for i in 1:30
                irf_bi[i, 1, :, :] .= 3.0 .+ 0.05 .* randn(rng, 2, 2)
            end
            for i in 31:60
                irf_bi[i, 1, :, :] .= -3.0 .+ 0.05 .* randn(rng, 2, 2)
            end
            irf_bi[61, 1, :, :] .= 0.0
            s_bi = SignIdentifiedSet{Float64}(
                Qs_bi, irf_bi, n_d, n_d, 1.0, ["y1", "y2"], ["S1", "S2"],
                fill(1.0 / n_d, n_d), Float64(n_d), 1.0, nothing)
            mm_bi = modal_model(s_bi)
            @test mm_bi.index != 61
            @test abs(mm_bi.irf[1, 1, 1]) > 2.0
        end
    end

    @testset "IRF Percentiles and Mean" begin
        rng = Xoshiro(56789)  # DGP-02: explicit rng
        T_obs, n, p = 150, 2, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        pct = irf_percentiles(result; quantiles=[0.16, 0.5, 0.84])
        mean_irf = irf_mean(result)

        @test size(pct) == (10, 2, 2, 3)
        @test size(mean_irf) == (10, 2, 2)

        for h in 1:10, i in 1:n, j in 1:n
            @test pct[h, i, j, 1] <= pct[h, i, j, 2]
            @test pct[h, i, j, 2] <= pct[h, i, j, 3]
        end

        @test all(isfinite, mean_irf)
        @test mean_irf[1, 1, 1] > 0
        @test mean_irf[1, 1, 1] < 1.5
        @test pct[1, 1, 1, 1] > 0
    end

    @testset "Orthogonality of Q Matrices" begin
        rng = Xoshiro(67890)  # DGP-02: explicit rng
        T_obs, n, p = 150, 3, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=50, rng=rng)

        for Q in result.Q_draws
            @test norm(Q' * Q - I(n)) < 1e-10
            @test norm(Q * Q' - I(n)) < 1e-10
            for j in 1:n
                @test abs(norm(Q[:, j]) - 1.0) < 1e-10
            end
        end
    end

    @testset "Single Variable" begin
        rng = Xoshiro(89012)  # DGP-02: explicit rng
        T_obs, n, p = 100, 1, 1
        Y = dgp_var(rng; A=reshape([0.5], 1, 1), B0=reshape([1.0], 1, 1), T=T_obs).Y
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=50, rng=rng)

        @test length(result.Q_draws) > 0
        @test all(result.irf_draws[:, 1, 1, 1] .> 0)
    end

    @testset "Two Variables - Block Recursive" begin
        rng = Xoshiro(90123)  # DGP-02: explicit rng
        T_obs, n, p = 150, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        zeros_r = [zero_restriction(2, 1)]
        restrictions = SVARRestrictions(n; zeros=zeros_r)

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=50, rng=rng)

        @test length(result.Q_draws) > 0
        for i in 1:size(result.irf_draws, 1)
            @test abs(result.irf_draws[i, 1, 2, 1]) < 1e-10
        end
    end

    @testset "Many Zero Restrictions" begin
        rng = Xoshiro(12345)  # DGP-02: explicit rng
        T_obs, n, p = 200, 4, 1
        Y = dgp_var(rng; A=[0.5 0.1 0.0 0.0; 0.0 0.4 0.1 0.0;
                            0.0 0.0 0.35 0.05; 0.05 0.0 0.0 0.3],
                    B0=[1.0 0.0 0.0 0.0; 0.4 1.0 0.0 0.0;
                        0.2 0.3 1.0 0.0; 0.1 0.2 0.3 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        zeros_r = [
            zero_restriction(2, 1),
            zero_restriction(3, 1),
            zero_restriction(4, 1),
            zero_restriction(3, 2),
            zero_restriction(4, 2),
            zero_restriction(4, 3),
        ]
        restrictions = SVARRestrictions(n; zeros=zeros_r)

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=50, rng=rng)

        @test length(result.Q_draws) > 0
        for i in 1:size(result.irf_draws, 1)
            irf_d = result.irf_draws[i, :, :, :]
            @test abs(irf_d[1, 2, 1]) < 1e-10
            @test abs(irf_d[1, 3, 1]) < 1e-10
            @test abs(irf_d[1, 4, 1]) < 1e-10
            @test abs(irf_d[1, 3, 2]) < 1e-10
            @test abs(irf_d[1, 4, 2]) < 1e-10
            @test abs(irf_d[1, 4, 3]) < 1e-10
        end
    end

    @testset "Numerical Stability - Near Singular Covariance" begin
        rng = Xoshiro(23456)  # DGP-02: explicit rng
        T_obs, n, p = 150, 3, 1
        Y = randn(rng, T_obs, n)
        Y[:, 3] = Y[:, 1] + 0.01 * randn(rng, T_obs)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 5; n_draws=10, n_rotations=100, rng=rng)
        @test result isa AriasSVARResult
    end

    @testset "Reproducibility" begin
        T_obs, n, p = 150, 2, 1
        rng = Xoshiro(54321)  # DGP-02: explicit rng
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result1 = identify_arias(model, restrictions, 5; n_draws=5, n_rotations=20,
                                 rng=Xoshiro(11111))
        result2 = identify_arias(model, restrictions, 5; n_draws=5, n_rotations=20,
                                 rng=Xoshiro(11111))

        @test length(result1.Q_draws) == length(result2.Q_draws)
        @test result1.irf_draws ≈ result2.irf_draws
    end

    @testset "Comparison with Cholesky Identification" begin
        rng = Xoshiro(45678)  # DGP-02: explicit rng
        T_obs, n, p = 200, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        zeros_r = [
            zero_restriction(2, 1),
            zero_restriction(3, 1),
            zero_restriction(3, 2),
        ]
        restrictions = SVARRestrictions(n; zeros=zeros_r)

        result_arias = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        for i in 1:size(result_arias.irf_draws, 1)
            irf_d = result_arias.irf_draws[i, :, :, :]
            @test abs(irf_d[1, 2, 1]) < 1e-10
            @test abs(irf_d[1, 3, 1]) < 1e-10
            @test abs(irf_d[1, 3, 2]) < 1e-10
        end
    end

    @testset "Cholesky equivalence: diagonal impact entries match" begin
        rng = Xoshiro(47474)  # DGP-02: explicit rng
        T_obs, n, p = 300, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        model = estimate_var(Y, p)

        zrs = [
            zero_restriction(2, 1),
            zero_restriction(3, 1),
            zero_restriction(3, 2),
        ]
        restrictions = SVARRestrictions(n; zeros=zrs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        P = reverse(Matrix{Float64}(I, n, n); dims=2)
        Lt = cholesky(Hermitian(P * model.Sigma * P')).L
        lt_diag = diag(Matrix(Lt))

        n_draws_got = size(result.irf_draws, 1)
        @test n_draws_got > 0
        ref_abs = abs.(result.irf_draws[1, 1, :, :])
        for idx in 1:min(5, n_draws_got)
            irf_draw = result.irf_draws[idx, :, :, :]
            for j in 1:n
                @test isapprox(abs(irf_draw[1, j, j]), lt_diag[n - j + 1], rtol=1e-8)
            end
            @test maximum(abs.(abs.(irf_draw[1, :, :]) .- ref_abs)) < 1e-8
        end
    end

    @testset "Larger System (5 variables)" begin
        rng = Xoshiro(56789)  # DGP-02: explicit rng
        T_obs, n, p = 300, 5, 2
        Y = dgp_var(rng; A=[0.45 0.05 0.0 0.0 0.0; 0.0 0.4 0.05 0.0 0.0;
                            0.0 0.0 0.35 0.05 0.0; 0.0 0.0 0.0 0.3 0.05;
                            0.05 0.0 0.0 0.0 0.25],
                    B0=[1.0 0.0 0.0 0.0 0.0; 0.3 1.0 0.0 0.0 0.0;
                        0.2 0.2 1.0 0.0 0.0; 0.1 0.1 0.2 1.0 0.0;
                        0.1 0.1 0.1 0.2 1.0], T=T_obs).Y
        model = estimate_var(Y, p)

        signs = [
            sign_restriction(1, 1, :positive),
            sign_restriction(2, 2, :positive),
            sign_restriction(3, 3, :positive),
        ]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=100, rng=rng)

        @test length(result.Q_draws) > 0
        @test size(result.irf_draws, 2) == 10
        @test size(result.irf_draws, 3) == 5
        @test size(result.irf_draws, 4) == 5
    end

    @testset "AriasSVARResult Methods" begin
        rng = Xoshiro(67890)  # DGP-02: explicit rng
        T_obs, n, p = 150, 2, 1
        Y = randn(rng, T_obs, n)
        model = estimate_var(Y, p)

        signs = [sign_restriction(1, 1, :positive)]
        restrictions = SVARRestrictions(n; signs=signs)

        result = identify_arias(model, restrictions, 10; n_draws=10, n_rotations=50, rng=rng)

        pct = irf_percentiles(result)
        @test size(pct) == (10, 2, 2, 3)

        pct5 = irf_percentiles(result; quantiles=[0.05, 0.5, 0.95])
        @test size(pct5) == (10, 2, 2, 3)

        m = irf_mean(result)
        @test size(m) == (10, 2, 2)

        for h in 1:10, i in 1:n, j in 1:n
            vals = result.irf_draws[:, h, i, j]
            @test minimum(vals) <= m[h, i, j] <= maximum(vals)
        end
    end

    @testset "Error Handling" begin
        @testset "No Valid Identification" begin
            rng = Xoshiro(56565)
            Y = randn(rng, 100, 2)
            model = estimate_var(Y, 1)
            signs = [
                SignRestriction(1, 1, 0, 1),
                SignRestriction(1, 1, 0, -1),
            ]
            restrictions = SVARRestrictions(ZeroRestriction[], signs, 2, 2)
            @test_throws IdentificationError identify_arias(model, restrictions, 5; n_draws=1, n_rotations=10)
        end

        @testset "Dimension Mismatch" begin
            rng = Xoshiro(67676)
            Y = randn(rng, 100, 2)
            model = estimate_var(Y, 1)
            restrictions = SVARRestrictions(3)
            @test_throws DimensionMismatch identify_arias(model, restrictions, 5)
        end
    end

    @testset "Arias rng reproducibility (#243/T144)" begin
        rng = Xoshiro(7)
        Y = randn(rng, 150, 3)
        model = estimate_var(Y, 2)
        restr = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive)])
        r1 = identify_arias(model, restr, 8; n_draws=10, n_rotations=30, rng=Random.Xoshiro(11))
        r2 = identify_arias(model, restr, 8; n_draws=10, n_rotations=30, rng=Random.Xoshiro(11))
        @test r1.Q_draws == r2.Q_draws
        r3 = identify_arias(model, restr, 8; n_draws=10, n_rotations=30, rng=Random.Xoshiro(99))
        @test r1.Q_draws != r3.Q_draws
    end
end

@testset "identify_arias_bayesian" begin

    @testset "Basic Bayesian Sign Restrictions" begin
        rng = Xoshiro(11111)
        T_obs, n, p = 100, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=30, rng=rng)
        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias_bayesian(post, restrictions, 5;
            n_rotations=30, quantiles=[0.16, 0.5, 0.84], rng=rng)

        @test haskey(result, :irf_quantiles)
        @test haskey(result, :irf_mean)
        @test haskey(result, :acceptance_rates)
        @test haskey(result, :total_accepted)
        @test haskey(result, :weights)

        @test size(result.irf_quantiles) == (5, n, n, 3)
        @test size(result.irf_mean) == (5, n, n)
        @test length(result.acceptance_rates) == 30
        @test length(result.weights) == result.total_accepted
        @test abs(sum(result.weights) - 1.0) < 1e-10

        for h in 1:5, i in 1:n, j in 1:n
            @test result.irf_quantiles[h, i, j, 1] <= result.irf_quantiles[h, i, j, 2]
            @test result.irf_quantiles[h, i, j, 2] <= result.irf_quantiles[h, i, j, 3]
        end

        @test all(isfinite, result.irf_mean)
        @test result.total_accepted > 0
        @test result.irf_quantiles[1, 1, 1, 1] > 0
        @test 0 < result.irf_mean[1, 1, 1] < 1.5
    end

    @testset "Bayesian Zero Restrictions" begin
        rng = Xoshiro(22222)
        T_obs, n, p = 100, 3, 1
        Y = dgp_var(rng; T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=20, rng=rng)

        zeros_r = [
            zero_restriction(2, 1),
            zero_restriction(3, 1),
            zero_restriction(3, 2),
        ]
        restrictions = SVARRestrictions(n; zeros=zeros_r)

        result = identify_arias_bayesian(post, restrictions, 5; n_rotations=50, rng=rng)

        @test result.total_accepted > 0
        @test all(isfinite, result.irf_mean)
        @test abs(result.irf_mean[1, 2, 1]) < 1e-10
        @test abs(result.irf_mean[1, 3, 1]) < 1e-10
        @test abs(result.irf_mean[1, 3, 2]) < 1e-10
    end

    @testset "Bayesian Mixed Zero and Sign Restrictions" begin
        rng = Xoshiro(33333)
        T_obs, n, p = 100, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=20, rng=rng)

        restrictions = SVARRestrictions(n;
            zeros=[zero_restriction(2, 1)],
            signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias_bayesian(post, restrictions, 5; n_rotations=50, rng=rng)

        @test result.total_accepted > 0
        @test size(result.irf_mean) == (5, n, n)
    end

    @testset "Bayesian Identification without Data" begin
        rng = Xoshiro(44444)
        T_obs, n, p = 100, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=20, rng=rng)
        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias_bayesian(post, restrictions, 5; n_rotations=30, rng=rng)

        @test result.total_accepted > 0
        @test all(isfinite, result.irf_mean)
        @test result.irf_quantiles[1, 1, 1, 1] > 0
        @test 0 < result.irf_mean[1, 1, 1] < 1.5
    end

    @testset "Bayesian Custom Quantiles" begin
        rng = Xoshiro(55555)
        T_obs, n, p = 100, 2, 1
        Y = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.3 1.0], T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=20, rng=rng)
        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])

        custom_q = [0.05, 0.25, 0.5, 0.75, 0.95]
        result = identify_arias_bayesian(post, restrictions, 5;
            n_rotations=30, quantiles=custom_q, rng=rng)

        @test size(result.irf_quantiles, 4) == length(custom_q)
        for h in 1:5, i in 1:n, j in 1:n
            for q in 1:(length(custom_q)-1)
                @test result.irf_quantiles[h, i, j, q] <= result.irf_quantiles[h, i, j, q+1]
            end
        end
    end

    @testset "Bayesian Single Variable" begin
        rng = Xoshiro(66666)
        T_obs, n, p = 80, 1, 1
        Y = dgp_var(rng; A=reshape([0.5], 1, 1), B0=reshape([1.0], 1, 1), T=T_obs).Y
        post = estimate_bvar(Y, p; n_draws=20, rng=rng)
        restrictions = SVARRestrictions(n; signs=[sign_restriction(1, 1, :positive)])

        result = identify_arias_bayesian(post, restrictions, 5; n_rotations=30, rng=rng)

        @test result.total_accepted > 0
        @test size(result.irf_mean) == (5, 1, 1)
    end
end
