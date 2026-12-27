# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Quantile VAR (Chavleishvili & Manganelli 2024) 6-pillar & MV1-H14 regression tests:
# 1. Full non-diagonal Powell sandwich & bootstrap vcov + A0_se_list contemporaneous SEs.
# 2. baseline_tau propagation in :analytical QIRF (impact at baseline_tau, dynamics along tau_profile).
# 3. Consistent bracketing-grid re-estimated bootstrap at off-grid quantiles (e.g. tau_profile=0.25).
# 4. Sufficient inner draws for :simulation bootstrap QIRF bands.

using Test
using MacroEconometricModels
using StatsAPI
using LinearAlgebra
using Statistics
using Random

@testset "Quantile VAR (QVAR) & MV1-H14" begin
    rng = Xoshiro(11111)
    # Skewed/heteroskedastic recursive DGP so contemporaneous A0(τ) and lag B(τ) vary across quantiles
    T_obs, n, p = 260, 2, 1
    Y = zeros(T_obs, n)
    for t in 2:T_obs
        e1 = randn(rng)
        Y[t, 1] = 0.50 * Y[t - 1, 1] + 0.10 * Y[t - 1, 2] + e1
        # Stronger contemporaneous pass-through & negative tail risk when y1 is negative
        slope = Y[t, 1] < 0 ? 0.65 : 0.15
        Y[t, 2] = 0.40 * Y[t - 1, 2] + slope * Y[t, 1] + (0.6 + 0.3 * abs(Y[t - 1, 1])) * randn(rng)
    end

    @testset "Full non-diagonal Powell & bootstrap vcov + A0_se_list" begin
        qv_asy = estimate_qvar(Y, p, [0.10, 0.50, 0.90]; cov_type=:asymptotic, seed=11112)
        V_list = StatsAPI.vcov(qv_asy)
        @test V_list isa Vector{Matrix{Float64}}
        @test length(V_list) == 3
        @test length(qv_asy.A0_se_list) == 3

        for m in 1:3
            Vm = V_list[m]
            k_lag = ncoefs(qv_asy)
            @test size(Vm) == (k_lag * n, k_lag * n)
            @test Vm ≈ Vm' atol = 1e-12
            @test minimum(eigvals(Symmetric(Vm))) >= -1e-10
            @test diag(Vm) ≈ vec(qv_asy.se_list[m]) .^ 2 atol = 1e-10
            # Off-diagonal within-equation covariances must be retained (no longer diagonal-only)
            @test !isdiag(Vm)
            # Contemporaneous A0_se_list is positive on estimated lower-triangular entry (2,1) and 0 elsewhere
            A0_se = qv_asy.A0_se_list[m]
            @test size(A0_se) == (n, n)
            @test A0_se[2, 1] > 0.0
            @test A0_se[1, 1] == 0.0 && A0_se[2, 2] == 0.0 && A0_se[1, 2] == 0.0
        end

        # Single-quantile vcov returns a single (k*n × k*n) matrix matching StatsAPI contract
        qv_1 = estimate_qvar(Y, p, [0.50]; cov_type=:asymptotic, seed=11113)
        V1 = StatsAPI.vcov(qv_1)
        @test V1 isa Matrix{Float64}
        @test size(V1) == (length(coef(qv_1)), length(coef(qv_1)))
        @test !isdiag(V1)
        @test qv_1.A0_se_list[1][2, 1] > 0.0

        # Moving-block bootstrap vcov & A0_se_list
        qv_boot = estimate_qvar(Y, p, [0.50]; cov_type=:bootstrap, n_boot=40, seed=11114)
        Vb = StatsAPI.vcov(qv_boot)
        @test Vb isa Matrix{Float64}
        @test Vb ≈ Vb' atol = 1e-12
        @test minimum(eigvals(Symmetric(Vb))) >= -1e-10
        @test diag(Vb) ≈ vec(qv_boot.se_list[1]) .^ 2 atol = 1e-10
        @test !isdiag(Vb)
        @test qv_boot.A0_se_list[1][2, 1] > 0.0
    end

    @testset "tau_profile[1] enters :analytical QIRF & consistent off-grid bootstrap" begin
        qv = estimate_qvar(Y, p, [0.10, 0.50, 0.90]; cov_type=:none, seed=11115)

        # EMP-074: analytical QIRF evaluates impact at A0(tau_profile[1])⁻¹, not baseline_tau
        ir_t10 = irf(qv, 6; tau_profile=0.10, baseline_tau=0.50, method=:analytical)
        ir_t90 = irf(qv, 6; tau_profile=0.90, baseline_tau=0.50, method=:analytical)
        @test ir_t10.values[1, :, :] ≈ inv(qv.A0_list[1]) atol = 1e-12
        @test ir_t90.values[1, :, :] ≈ inv(qv.A0_list[3]) atol = 1e-12
        @test ir_t10.values != ir_t90.values
        # baseline_tau governs :simulation initial conditions (not :analytical h=0)
        ir_s50 = irf(qv, 4; shock=1, tau_profile=0.10, baseline_tau=0.50, method=:simulation, n_boot=60, seed=11118)
        ir_s90 = irf(qv, 4; shock=1, tau_profile=0.10, baseline_tau=0.90, method=:simulation, n_boot=60, seed=11118)
        @test size(ir_s50.values) == size(ir_s90.values) == (4, 2, 1)

        # Off-grid tau_profile=0.25: point estimate uses linear interpolation between 0.10 and 0.50;
        # bootstrap re-estimates the exact same bracketing grid [0.10, 0.50] (zero functional mismatch!)
        ir_off = irf(qv, 5; tau_profile=0.25, baseline_tau=0.50, method=:analytical,
                     ci_method=:bootstrap, n_boot=40, conf_level=0.90, seed=11116)
        ir_off_none = irf(qv, 5; tau_profile=0.25, baseline_tau=0.50, method=:analytical,
                          ci_method=:none)
        @test ir_off.values ≈ ir_off_none.values atol = 1e-12
        @test all(ir_off.ci_lower .<= ir_off.ci_upper)
        # Point estimate lies inside its 90% bootstrap CI on the vast majority of cells
        @test mean(ir_off.ci_lower .<= ir_off.values .<= ir_off.ci_upper) >= 0.85

        # Reproducibility with seed
        ir_off2 = irf(qv, 5; tau_profile=0.25, baseline_tau=0.50, method=:analytical,
                      ci_method=:bootstrap, n_boot=40, conf_level=0.90, seed=11116)
        @test ir_off.ci_lower == ir_off2.ci_lower
        @test ir_off.ci_upper == ir_off2.ci_upper
    end

    @testset ":simulation bootstrap QIRF produces ordered, reproducible bands" begin
        qv = estimate_qvar(Y, p, [0.10, 0.50, 0.90]; cov_type=:none, seed=11117)
        ir_sim1 = irf(qv, 4; shock=1, tau_profile=0.10, baseline_tau=0.50,
                      method=:simulation, ci_method=:bootstrap, n_boot=12,
                      conf_level=0.68, seed=11118)
        ir_sim2 = irf(qv, 4; shock=1, tau_profile=0.10, baseline_tau=0.50,
                      method=:simulation, ci_method=:bootstrap, n_boot=12,
                      conf_level=0.68, seed=11118)
        @test ir_sim1 isa QuantileImpulseResponse{Float64}
        @test all(isfinite, ir_sim1.values)
        @test all(ir_sim1.ci_lower .<= ir_sim1.ci_upper)
        @test ir_sim1.values == ir_sim2.values
        @test ir_sim1.ci_lower == ir_sim2.ci_lower
        @test ir_sim1.ci_upper == ir_sim2.ci_upper
    end
end
