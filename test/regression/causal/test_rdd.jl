# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra, Statistics, Random, Distributions

@testset "Regression discontinuity, CCT (#362/T263)" begin
    M = MacroEconometricModels

    @testset "kernels" begin
        @test M._rd_kernel(0.0, :triangular) == 1.0
        @test M._rd_kernel(0.5, :triangular) ≈ 0.5
        @test M._rd_kernel(1.0, :triangular) == 0.0
        @test M._rd_kernel(1.5, :triangular) == 0.0
        @test M._rd_kernel(-0.5, :triangular) ≈ 0.5          # symmetric
        @test M._rd_kernel(0.0, :epanechnikov) ≈ 0.75
        @test M._rd_kernel(0.5, :uniform) == 1.0
        @test M._rd_kernel(1.5, :uniform) == 0.0
    end

    @testset "conventional estimate equals a hand-rolled two-sided WLS" begin
        # With a uniform kernel, p = 1 and a fixed h the estimator is just the difference of
        # two OLS intercepts, which can be computed independently.
        rng = Random.Xoshiro(5); n = 800
        x = 2 .* rand(rng, n) .- 1
        y = (@. 1.0 + 0.8 * x + 0.7 * (x >= 0)) .+ 0.2 .* randn(rng, n)
        h = 0.5
        rd = estimate_rdd(y, x; cutoff=0.0, kernel=:uniform, p=1, h=h, b=h)
        function side_intercept(mask)
            d = x[mask]; X = hcat(ones(count(mask)), d)
            ((X'X) \ (X' * y[mask]))[1]
        end
        ml = (x .< 0) .& (abs.(x) .<= h)
        mr = (x .>= 0) .& (abs.(x) .<= h)
        @test rd.tau_conventional ≈ side_intercept(mr) - side_intercept(ml) atol = 1e-10
        @test rd.n_left == count(ml)
        @test rd.n_right == count(mr)
        @test rd.h == h
        @test rd.design === :sharp
        @test rd.first_stage === nothing
    end

    @testset "recovers a known sharp jump" begin
        for tau0 in (0.0, 0.5, 1.0)
            nrep = 15
            n_cov = 0
            taus = Float64[]
            local rd
            for s in 1:nrep
                rng = Random.Xoshiro(1000 * s + 7); n = 3000
                x = 2 .* rand(rng, n) .- 1
                y = (@. 0.5 + 1.2 * x + 0.4 * x^2 + tau0 * (x >= 0)) .+ 0.3 .* randn(rng, n)
                rd = estimate_rdd(y, x; cutoff=0.0)
                n_cov += rd.ci_robust[1] <= tau0 <= rd.ci_robust[2]
                push!(taus, rd.tau_bias_corrected)
            end
            @test n_cov >= nrep - 3
            @test isapprox(Statistics.mean(taus), tau0; atol=0.06)

            @test 0 < rd.h < 2
            @test rd.b >= rd.h
            @test rd.n_left > 10 && rd.n_right > 10
            @test rd.se_robust > 0 && rd.se_conventional > 0
            @test rd.z_robust ≈ rd.tau_bias_corrected / rd.se_robust rtol = 1e-12
            @test rd.pvalue_robust ≈ 2 * (1 - Distributions.cdf(Distributions.Normal(), abs(rd.z_robust))) atol = 1e-12
            @test isfinite(rd.pvalue_robust) && 0 <= rd.pvalue_robust <= 1
        end
    end

    @testset "bias correction works where the bandwidth makes bias bite" begin
        tau0 = 0.6; reps = 60
        for hfix in (0.6, 0.9)
            bias_c = Float64[]; bias_b = Float64[]; cov_c = 0; cov_r = 0
            for r in 1:reps
                rng = Random.Xoshiro(3000 + r); n = 2000
                x = 2 .* rand(rng, n) .- 1
                # curvature only on the LEFT, so the two intercept biases cannot cancel
                y = (@. 0.5 + 1.0 * x + 4.0 * x^2 * (x < 0) + tau0 * (x >= 0)) .+
                    0.2 .* randn(rng, n)
                rd = estimate_rdd(y, x; cutoff=0.0, h=hfix, b=hfix * 1.5)
                push!(bias_c, rd.tau_conventional - tau0)
                push!(bias_b, rd.tau_bias_corrected - tau0)
                rd.ci_conventional[1] <= tau0 <= rd.ci_conventional[2] && (cov_c += 1)
                rd.ci_robust[1] <= tau0 <= rd.ci_robust[2] && (cov_r += 1)
            end
            @test abs(Statistics.mean(bias_b)) < abs(Statistics.mean(bias_c)) / 5
            @test abs(Statistics.mean(bias_b)) < 0.02
            @test cov_r > cov_c
            @test cov_r / reps > 0.85
        end
    end

    @testset "the robust standard error exceeds the conventional one" begin
        rng = Random.Xoshiro(7); n = 2000
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 + 1.0 * x + 1.5 * x^2 + 0.6 * (x >= 0)) .+ 0.3 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0)
        @test rd.se_robust > rd.se_conventional
        @test (rd.ci_robust[2] - rd.ci_robust[1]) > (rd.ci_conventional[2] - rd.ci_conventional[1])
    end

    @testset "fuzzy design recovers the local Wald ratio" begin
        rng = Random.Xoshiro(31); n = 6000
        x = 2 .* rand(rng, n) .- 1
        pr = @. 0.25 + 0.5 * (x >= 0)
        d = rand(rng, n) .< pr
        y = (@. 0.5 + 0.8 * x + 1.0 * d) .+ 0.3 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0, fuzzy=Float64.(d))
        @test rd.design === :fuzzy
        @test rd.first_stage !== nothing
        @test isapprox(rd.first_stage, 0.5; atol=0.12)
        @test isapprox(rd.tau_bias_corrected, 1.0; atol=0.2)
        @test rd.ci_robust[1] <= 1.0 <= rd.ci_robust[2]
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, fuzzy=ones(n))
    end

    @testset "kernels and polynomial orders all run and agree roughly" begin
        rng = Random.Xoshiro(77); n = 2500
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 + 1.0 * x + 0.8 * (x >= 0)) .+ 0.25 .* randn(rng, n)
        ests = Float64[]
        for kern in (:triangular, :epanechnikov, :uniform), pp in (1, 2)
            rd = estimate_rdd(y, x; cutoff=0.0, kernel=kern, p=pp)
            @test isfinite(rd.tau_bias_corrected)
            @test rd.kernel === kern && rd.p == pp
            push!(ests, rd.tau_bias_corrected)
        end
        @test all(isapprox.(ests, 0.8; atol=0.2))
    end

    @testset "non-zero cutoff is handled by shifting, not by luck" begin
        rng = Random.Xoshiro(19); n = 2500
        x = 2 .* rand(rng, n) .- 1
        y = (@. 1.0 + 0.5 * x + 0.7 * (x >= 0.3)) .+ 0.2 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.3)
        @test rd.cutoff == 0.3
        @test isapprox(rd.tau_bias_corrected, 0.7; atol=0.2)
        rd2 = estimate_rdd(y, x .- 0.3; cutoff=0.0, h=rd.h, b=rd.b)
        rd1 = estimate_rdd(y, x; cutoff=0.3, h=rd.h, b=rd.b)
        @test rd1.tau_conventional ≈ rd2.tau_conventional rtol = 1e-10
        @test rd1.tau_bias_corrected ≈ rd2.tau_bias_corrected rtol = 1e-10
    end

    @testset "Fuzzy RDD signed residual covariance & negative τ MC SE (CG-C3)" begin
        # Exact negative τ = -2.0 with endogenous treatment: old sqrt(s2*s2d) inflated SE 6.35x.
        R_mc = 80; n = 1200; tau0 = -2.0
        taus = Vector{Float64}(undef, R_mc)
        ses  = Vector{Float64}(undef, R_mc)
        cov  = 0
        for r in 1:R_mc
            rng = Xoshiro(8300 + r)
            x = 2.0 .* rand(rng, n) .- 1.0
            v = randn(rng, n)
            d = Float64.((0.25 .+ 0.5 .* (x .>= 0.0) .+ 0.25 .* v) .> 0.5)
            # Correlated outcome disturbance (strong endogeneity)
            y = 0.5 .+ 0.8 .* x .+ tau0 .* d .+ 0.4 .* v .+ 0.3 .* randn(rng, n)
            rd = estimate_rdd(y, x; cutoff=0.0, fuzzy=d, h=0.5, b=0.75)
            taus[r] = rd.tau_bias_corrected
            ses[r]  = rd.se_robust
            rd.ci_robust[1] <= tau0 <= rd.ci_robust[2] && (cov += 1)
        end
        emp_sd = Statistics.std(taus)
        se_ratio = Statistics.mean(ses) / emp_sd
        @test isapprox(Statistics.mean(taus), tau0; atol=0.15)
        @test 0.75 <= se_ratio <= 1.30           # calibrated SE (catches 6.35x inflation!)
        @test 0.85 <= cov / R_mc <= 0.99

        # Negative correlation with positive τ = +2.0: SE remains strictly positive & accurate
        rng = Xoshiro(8399); n2 = 2000
        x2 = 2.0 .* rand(rng, n2) .- 1.0
        v2 = randn(rng, n2)
        d2 = Float64.((0.25 .+ 0.5 .* (x2 .>= 0.0) .+ 0.25 .* v2) .> 0.5)
        y2 = 0.5 .+ 0.6 .* x2 .+ 2.0 .* d2 .- 0.6 .* v2 .+ 0.25 .* randn(rng, n2)
        rd2 = estimate_rdd(y2, x2; cutoff=0.0, fuzzy=d2)
        @test isapprox(rd2.tau_bias_corrected, 2.0; atol=0.35)
        @test isfinite(rd2.se_robust) && rd2.se_robust > 0
    end

    @testset "Pilot-window annulus residuals (CG-C4)" begin
        # Adding heteroskedasticity strictly in the pilot annulus h < |x| <= b must
        # leave se_conventional UNCHANGED while strictly increasing se_robust.
        rng = Xoshiro(8401); n = 2000; hfix = 0.4; bfix = 0.6
        x = 2.0 .* rand(rng, n) .- 1.0
        eps_base = 0.3 .* randn(rng, n)
        y_hom = 1.0 .+ 0.8 .* x .+ 0.5 .* (x .>= 0.0) .+ eps_base
        annulus = (abs.(x) .> hfix) .& (abs.(x) .<= bfix)
        y_het = copy(y_hom)
        y_het[annulus] .+= 9.0 .* eps_base[annulus]   # 10x noise strictly in outer annulus

        rd_hom = estimate_rdd(y_hom, x; cutoff=0.0, kernel=:uniform, p=1, h=hfix, b=bfix)
        rd_het = estimate_rdd(y_het, x; cutoff=0.0, kernel=:uniform, p=1, h=hfix, b=bfix)
        @test rd_het.se_conventional ≈ rd_hom.se_conventional rtol = 1e-12
        @test rd_het.se_robust > 1.8 * rd_hom.se_robust   # old s2=0 on annulus gave exact equality!
    end

    @testset "Kernel-specific IK/CCT bandwidth, jump invariance & scale equivariance (CG-H16)" begin
        rng = Xoshiro(8160); n = 2500
        x = 2.0 .* rand(rng, n) .- 1.0
        # Asymmetric curvature so h is strictly interior (unclamped)
        y0 = 0.5 .+ 1.0 .* x .+ 3.0 .* (x .^ 2) .* (x .< 0.0) .+ 0.4 .* randn(rng, n)

        rd_tri  = estimate_rdd(y0, x; cutoff=0.0, kernel=:triangular, p=1)
        rd_epan = estimate_rdd(y0, x; cutoff=0.0, kernel=:epanechnikov, p=1)
        rd_unif = estimate_rdd(y0, x; cutoff=0.0, kernel=:uniform, p=1)
        # Exact theoretical IK/CCT ordering and constant ratio C_tri / C_unif = (480 / 144)^(1/5)
        @test rd_tri.h > rd_epan.h > rd_unif.h
        @test isapprox(rd_tri.h / rd_unif.h, (480.0 / 144.0)^(1 / 5); rtol=1e-10)

        # Jump invariance: adding +20*(x >= 0) leaves h, b, and SEs invariant (old code inflated 4.92x!)
        y_jump = y0 .+ 20.0 .* (x .>= 0.0)
        rd_j = estimate_rdd(y_jump, x; cutoff=0.0, kernel=:triangular, p=1)
        @test rd_j.h ≈ rd_tri.h rtol = 1e-10
        @test rd_j.b ≈ rd_tri.b rtol = 1e-10
        @test rd_j.tau_conventional ≈ rd_tri.tau_conventional + 20.0 atol = 1e-10
        @test rd_j.tau_bias_corrected ≈ rd_tri.tau_bias_corrected + 20.0 atol = 1e-10
        @test rd_j.se_robust ≈ rd_tri.se_robust rtol = 1e-10

        # Scale equivariance: y -> 100y leaves h, b invariant and scales tau, se by 100
        rd_sy = estimate_rdd(100.0 .* y_jump, x; cutoff=0.0, kernel=:triangular, p=1)
        @test rd_sy.h ≈ rd_j.h rtol = 1e-10
        @test rd_sy.b ≈ rd_j.b rtol = 1e-10
        @test rd_sy.tau_bias_corrected ≈ 100.0 * rd_j.tau_bias_corrected rtol = 1e-10
        @test rd_sy.se_robust ≈ 100.0 * rd_j.se_robust rtol = 1e-10

        # Scale equivariance: x -> 10x + 3 (cutoff = 3) scales h, b by 10 and leaves tau, se invariant
        rd_sx = estimate_rdd(y_jump, 10.0 .* x .+ 3.0; cutoff=3.0, kernel=:triangular, p=1)
        @test rd_sx.h ≈ 10.0 * rd_j.h rtol = 1e-10
        @test rd_sx.b ≈ 10.0 * rd_j.b rtol = 1e-10
        @test rd_sx.tau_bias_corrected ≈ rd_j.tau_bias_corrected rtol = 1e-10
        @test rd_sx.se_robust ≈ rd_j.se_robust rtol = 1e-10
    end

    @testset "display and validation (L38)" begin
        rng = Random.Xoshiro(3); n = 600
        x = 2 .* rand(rng, n) .- 1
        y = (@. 0.5 * x + 0.5 * (x >= 0)) .+ 0.2 .* randn(rng, n)
        rd = estimate_rdd(y, x; cutoff=0.0)
        io = IOBuffer(); show(io, rd); @test occursin("RDDResult", String(take!(io)))
        report(rd)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, kernel=:bogus)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, p=0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, conf_level=0.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, conf_level=1.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, h=-0.1)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, h=Inf)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, b=-0.1)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, b=NaN)
        @test_throws ArgumentError estimate_rdd(y, x[1:10]; cutoff=0.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=0.0, fuzzy=ones(5))
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=99.0)
        @test_throws ArgumentError estimate_rdd(y, x; cutoff=-99.0)
        y_nan = copy(y); y_nan[1] = NaN
        x_nan = copy(x); x_nan[1] = NaN
        d_nan = Float64.(x .>= 0.0); d_nan[1] = NaN
        @test_throws DataValidationError estimate_rdd(y_nan, x; cutoff=0.0)
        @test_throws DataValidationError estimate_rdd(y, x_nan; cutoff=0.0)
        @test_throws DataValidationError estimate_rdd(y, x; cutoff=0.0, fuzzy=d_nan)

        # EMP-138: zero-weight boundary points |x - c| == h excluded for triangular/epanechnikov
        x_b = collect(range(-1.0, 1.0; length=101))
        x_b[26] = -0.5  # exact boundary x == -h
        y_b = (@. 0.5 * x_b + 0.8 * (x_b >= 0.0)) .+ 0.05 .* sin.(10 .* x_b)
        for kern in (:triangular, :epanechnikov)
            r_b = estimate_rdd(y_b, x_b; cutoff=0.0, kernel=kern, p=1, h=0.5, b=0.5)
            @test r_b.n_left == count(xi -> -0.5 < xi < 0.0, x_b)
            @test r_b.n_right == count(xi -> 0.0 <= xi < 0.5, x_b)
        end
    end
end
