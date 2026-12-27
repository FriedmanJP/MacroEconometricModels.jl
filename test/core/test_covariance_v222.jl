# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Distributions
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_CV222 = MacroEconometricModels

@testset "Core Covariance & LRV v2.2.2 Regressions (EMP-006..008, 017, 019, 110)" begin

    # =========================================================================
    # EMP-006: optimal_bandwidth_nw94 zero-sum cancellation & upper cap <= n-1
    # =========================================================================
    @testset "EMP-006: optimal_bandwidth_nw94" begin
        rng = Xoshiro(22206)
        n = 120
        u = dgp_arima(rng; phi=[0.85], T=n).y
        bw_u = optimal_bandwidth_nw94(u; kernel=:bartlett)
        @test bw_u > 0
        @test bw_u <= n - 1

        # Exact canceling pair [u, -u] must fall back to non-canceling column aggregation
        bw_cancel = optimal_bandwidth_nw94(hcat(u, -u); kernel=:bartlett)
        @test bw_cancel == bw_u
        @test optimal_bandwidth_nw94(hcat(u, -u .+ 1e-12 .* u); kernel=:qs) ==
              optimal_bandwidth_nw94(u; kernel=:qs)

        # Tiny-scale equivariance (sig0 << eps(Float64) must not falsely zero out)
        @test optimal_bandwidth_nw94(1e-12 .* u; kernel=:bartlett) == bw_u
        @test optimal_bandwidth_nw94(zeros(n, 2); kernel=:bartlett) == 0
        @test optimal_bandwidth_nw94(zeros(n, 0); kernel=:bartlett) == 0

        # Upper cap <= n - 1 on strongly persistent small-n series
        u_small = cumsum(ones(8))
        for k in (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
            bw_s = optimal_bandwidth_nw94(u_small; kernel=k)
            @test 0 <= bw_s <= length(u_small) - 1
        end
        @test_throws ArgumentError optimal_bandwidth_nw94(u; kernel=:bogus)
        @test_throws ArgumentError optimal_bandwidth_nw94(hcat(u, -u); kernel=:bogus)
    end

    # =========================================================================
    # EMP-007: Fractional bandwidth, kernel scaling, j=0 & Float32 stability
    # =========================================================================
    @testset "EMP-007: kernel_weight & fractional real bandwidth" begin
        # j == 0 always equals one(T), including bandwidth == 0
        for k in (:bartlett, :parzen, :qs, :quadratic_spectral, :tukey_hanning)
            @test _MEM_CV222.kernel_weight(0, 0, k) == 1.0
            @test _MEM_CV222.kernel_weight(0, 0.0, k) == 1.0
            @test _MEM_CV222.kernel_weight(0, 0, k, Float32) === Float32(1)
            @test _MEM_CV222.kernel_weight(1, 0, k) == 0.0
        end
        @test_throws ArgumentError _MEM_CV222.kernel_weight(0, 0, :bogus)
        @test_throws ArgumentError _MEM_CV222.kernel_weight(1, -1.0, :bartlett)

        # Bartlett uses j/(bw+1); Parzen/QS/TH use j/bw (Andrews 1991)
        @test isapprox(_MEM_CV222.kernel_weight(5, 5, :bartlett), 1.0 - 5.0 / 6.0; atol=1e-14)
        @test isapprox(_MEM_CV222.kernel_weight(2, 4, :parzen), 1.0 - 6 * 0.5^2 + 6 * 0.5^3; atol=1e-14)
        @test isapprox(_MEM_CV222.kernel_weight(3, 4, :parzen), 2.0 * (1.0 - 0.75)^3; atol=1e-14)
        @test _MEM_CV222.kernel_weight(4, 4, :parzen) == 0.0
        @test isapprox(_MEM_CV222.kernel_weight(10, 4, :quadratic_spectral), 1.0 / (3.0 * pi^2); atol=1e-12)
        @test isapprox(_MEM_CV222.kernel_weight(2, 4, :tukey_hanning), 0.5; atol=1e-14)
        @test _MEM_CV222.kernel_weight(4, 4, :tukey_hanning) == 0.0

        # Float32 element-type preservation across all kernels
        for k in (:bartlett, :parzen, :qs, :tukey_hanning)
            @test _MEM_CV222.kernel_weight(1, 2, k, Float32) isa Float32
            @test _MEM_CV222.kernel_weight(1, 1.5f0, k, Float32) isa Float32
        end

        # Fractional real bandwidth preserved in lrvar / lrcov / lrcov_oneside
        rng = Xoshiro(22207)
        n = 120
        u = dgp_arima(rng; phi=[0.7], T=n).y
        ud = u .- mean(u)
        bw_frac = 0.4
        lrv_qs_frac = lrvar(u; kernel=:qs, bandwidth=bw_frac)
        lrv_qs_zero = lrvar(u; kernel=:qs, bandwidth=0)
        @test !isapprox(lrv_qs_frac, lrv_qs_zero; rtol=1e-4)
        s0 = dot(ud, ud) / n
        manual_qs = s0 + sum(
            2.0 * _MEM_CV222.kernel_weight(j, bw_frac, :quadratic_spectral) *
            (dot(@view(ud[(j + 1):n]), @view(ud[1:(n - j)])) / n)
            for j in 1:(n - 1)
        )
        @test isapprox(lrv_qs_frac, manual_qs; atol=1e-12)

        # Fractional compact Bartlett (bw=2.5 => lag 3 has x=3/3.5 < 1, nonzero weight)
        lrv_b_frac = lrvar(u; kernel=:bartlett, bandwidth=2.5)
        manual_b = s0 + sum(
            2.0 * (1.0 - j / 3.5) *
            (dot(@view(ud[(j + 1):n]), @view(ud[1:(n - j)])) / n)
            for j in 1:3
        )
        @test isapprox(lrv_b_frac, manual_b; atol=1e-12)
        @test eltype(lrcov(Float32.(reshape(u, :, 1)); kernel=:qs, bandwidth=0.4f0)) === Float32
    end

    # =========================================================================
    # EMP-008 & EMP-110: white_vcov leverage-1 guard & HC1 n <= k guard
    # =========================================================================
    @testset "EMP-008 & EMP-110: white_vcov leverage-1 and HC1 bounds" begin
        rng = Xoshiro(22208)
        n = 60
        X = hcat(ones(n), randn(rng, n), vcat(1.0, zeros(n - 1)))
        beta = [1e8, 2.0, 5.0]
        y_big = X * beta .+ randn(rng, n)
        e_big = y_big .- X * (X \ y_big)
        e2 = randn(rng, n)
        e2[1] = 0.0
        E_big = hcat(e_big, e2)

        V1 = white_vcov(X, e_big; variant=:hc1)
        for v in (:hc0, :hc1, :hc2, :hc3)
            Vv = white_vcov(X, e_big; variant=v)
            @test all(isfinite, Vv)
            @test isapprox(Vv, Vv'; atol=1e-12)
            @test minimum(eigvals(Symmetric(Vv))) >= -1e-10
            Vm = white_vcov(X, E_big; variant=v)
            @test all(isfinite, Vm)
            @test isapprox(Vm, Vm'; atol=1e-12)
            @test isapprox(Vm[1:3, 1:3], Vv; atol=1e-10)
        end
        # Singleton dummy HC3 SE must not explode from float roundoff
        V3 = white_vcov(X, e_big; variant=:hc3)
        @test sqrt(V3[3, 3]) < 5.0 * sqrt(V1[3, 3])

        # HC1 requires n > k on both vector and matrix overloads
        X_sq = Matrix{Float64}(I, 3, 3)
        @test_throws ArgumentError white_vcov(X_sq, [0.1, 0.2, 0.3]; variant=:hc1)
        @test_throws ArgumentError white_vcov(X_sq, randn(rng, 3, 2); variant=:hc1)
        @test_throws ArgumentError white_vcov(X_sq[1:2, :], [0.1, 0.2]; variant=:hc1)
        @test_throws ArgumentError white_vcov(X, e_big; variant=:bogus)
    end

    # =========================================================================
    # EMP-017: driscoll_kraay demean=false default & T_obs <= 1 guards
    # =========================================================================
    @testset "EMP-017: driscoll_kraay demean default & short-sample lrcov" begin
        rng = Xoshiro(22217)
        n = 80
        # No-intercept regression where raw score mean(X .* u) != 0
        X_ni = reshape(abs.(randn(rng, n)) .+ 1.0, :, 1)
        u_ni = randn(rng, n) .+ 0.5
        V_nw = newey_west(X_ni, u_ni; bandwidth=4, kernel=:bartlett)
        V_dk = driscoll_kraay(X_ni, u_ni; bandwidth=4, kernel=:bartlett)
        V_dk_dm = driscoll_kraay(X_ni, u_ni; bandwidth=4, kernel=:bartlett, demean=true)
        @test isapprox(V_dk, V_nw; atol=1e-10)
        @test !isapprox(V_dk, V_dk_dm; rtol=1e-2)

        # Multi-equation driscoll_kraay matches single-equation blocks under demean=false
        U_ni = hcat(u_ni, randn(rng, n) .- 0.4)
        V_dk_m = driscoll_kraay(X_ni, U_ni; bandwidth=4, kernel=:bartlett)
        @test isapprox(V_dk_m[1:1, 1:1], V_dk; atol=1e-10)

        # Degenerate T_obs <= 1 never returns NaN
        @test isequal(lrcov(ones(1, 2)), zeros(2, 2))
        @test isequal(lrcov_oneside(ones(1, 2)), zeros(2, 2))
        @test isequal(varhac(ones(1, 2)), zeros(2, 2))
        @test lrvar(ones(1)) == 0.0
        @test isequal(lrcov(ones(1, 2); demean=false), ones(2, 2))
        @test isequal(lrcov(zeros(0, 2)), zeros(2, 2))
        @test isequal(lrcov_oneside(zeros(0, 2)), zeros(2, 2))
    end

    # =========================================================================
    # EMP-019: Prewhitened finite-sample identity Ω = Λ + Λ' - Γ0
    # =========================================================================
    @testset "EMP-019: prewhitened lrcov / lrcov_oneside exact identity" begin
        rng = Xoshiro(22219)
        A = [0.55 0.15; -0.10 0.40]
        Sigma = [1.0 0.3; 0.3 0.8]
        U = dgp_var(rng; A=A, Sigma=Sigma, T=200, burn=100).Y
        Ud = U .- mean(U; dims=1)
        G0 = (Ud' * Ud) / size(Ud, 1)

        for k in (:bartlett, :parzen, :qs, :tukey_hanning)
            ki = _MEM_CV222._lrv_kernel(k)
            Om_raw, La_raw, ok = _MEM_CV222._lrv_prewhitened(Ud, :andrews, ki)
            @test ok
            @test maximum(abs, Om_raw - (La_raw + La_raw' - G0)) < 1e-12
            if k in (:bartlett, :qs)
                Om_pub = lrcov(U; kernel=k, bandwidth=:andrews, prewhiten=true)
                La_pub = lrcov_oneside(U; kernel=k, bandwidth=:andrews, prewhiten=true)
                @test maximum(abs, Om_pub - (La_pub + La_pub' - G0)) < 1e-12
            end
        end

        # Fractional bandwidth + Float32 precision check
        Ud32 = Float32.(Ud)
        G032 = (Ud32' * Ud32) / Float32(size(Ud32, 1))
        Om32, La32, ok32 = _MEM_CV222._lrv_prewhitened(Ud32, 2.5f0, :bartlett)
        @test ok32
        @test eltype(Om32) === Float32
        @test eltype(La32) === Float32
        @test maximum(abs, Om32 - (La32 + La32' - G032)) < 1f-4
    end
end
