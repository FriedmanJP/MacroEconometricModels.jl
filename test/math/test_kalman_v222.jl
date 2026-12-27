# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

@testset "Kalman Kernel v2.2.2 Regressions (EMP-037, EMP-038, EMP-039, EMP-046)" begin
    M = MacroEconometricModels

    @testset "EMP-037: exact diffuse prefix stores v, F, K and matches correlated-G GLS oracle" begin
        rng = Xoshiro(302)
        y = reshape(randn(rng, 20), 1, :)
        st = M.KalmanFilterStore{Float64}(1, 20; innovations=true)
        ll_d = M._kalman_filter!(st, y, [1.0;;], [1.0;;], [1.0;;], [1.0;;];
                                 a0=[0.0], P0=[0.0;;], predict_first=false, G=[0.5;;],
                                 init_mode=:diffuse, kappa=1e6)
        @test isfinite(ll_d)
        @test st.K[1] ≈ [1.0;;] atol=1e-12
        @test st.v[1] ≈ [y[1, 1]] atol=1e-12
        @test st.F[1] ≈ [1e6 + 1.0;;] atol=1e-6

        # Compare smoothed state at t=1..20 against finite-kappa=1e9 correlated RTS oracle
        as_d, Ps_d, _ = M._rts_smoother(st, [1.0;;]; G=[0.5;;], y=y)
        st_k = M.KalmanFilterStore{Float64}(1, 20; innovations=true)
        M._kalman_filter!(st_k, y, [1.0;;], [1.0;;], [1.0;;], [1.0;;];
                          a0=[0.0], P0=[1e9;;], predict_first=false, G=[0.5;;])
        as_k, Ps_k, _ = M._rts_smoother(st_k, [1.0;;]; G=[0.5;;], y=y)
        @test as_d ≈ as_k atol=1e-5
        @test Ps_d ≈ Ps_k atol=1e-5
    end

    @testset "EMP-038: Float32 BSM exact diffuse log-likelihood matches Float64" begin
        rng = Xoshiro(3802)
        s = 4
        n_obs = 40
        m = s + 1
        y64 = reshape(cumsum(0.5 .* randn(rng, n_obs)) .+ sin.(2π .* (1:n_obs) ./ s), 1, :)
        y32 = Float32.(y64)

        Z64 = zeros(1, m); Z64[1, 1] = 1.0; Z64[1, 3] = 1.0
        T64 = zeros(m, m); T64[1, 1] = 1.0; T64[1, 2] = 1.0; T64[2, 2] = 1.0
        for j in 3:m
            T64[3, j] = -1.0
        end
        for j in 4:m
            T64[j, j - 1] = 1.0
        end
        Q64 = Diagonal([0.2, 0.05, 0.1, 0.0, 0.0]) |> Matrix
        H64 = [0.3;;]

        ll64 = M._kalman_filter!(nothing, y64, Z64, T64, Q64, H64;
                                 a0=zeros(m), P0=zeros(m, m), predict_first=false,
                                 init_mode=:diffuse)
        ll32 = M._kalman_filter!(nothing, y32, Float32.(Z64), Float32.(T64),
                                 Float32.(Q64), Float32.(H64);
                                 a0=zeros(Float32, m), P0=zeros(Float32, m, m),
                                 predict_first=false, init_mode=:diffuse)
        @test ll32 isa Float32
        @test isfinite(ll32)
        @test abs(Float64(ll32) - ll64) < 0.05
    end

    @testset "EMP-039: scale-relative Riccati freeze satisfies exact Gaussian scaling law" begin
        rng = Xoshiro(3901)
        T_obs = 80
        y1 = reshape(randn(rng, T_obs), 1, :)
        sc = 1e-6
        y_s = sc .* y1
        Z = [1.0;;]
        Tt = [0.9;;]
        Q = [0.1;;]
        H = [0.1;;]
        ll1 = M._kalman_filter!(nothing, y1, Z, Tt, Q, H; a0=[0.0], P0=[1.0;;])
        ll_s = M._kalman_filter!(nothing, y_s, Z, Tt, (sc^2) .* Q, (sc^2) .* H;
                                 a0=[0.0], P0=(sc^2) .* [1.0;;])
        expected_ll_s = ll1 - T_obs * log(sc)
        @test isapprox(ll_s, expected_ll_s; atol=1e-10)
    end

    @testset "EMP-046: sequential diag-H and dense Kalman match on singular H = 0" begin
        rng = Xoshiro(4602)
        n_obs, n_state, T_obs = 3, 2, 15
        Z = [1.0 0.2; 0.0 1.0; 1.0 1.0]
        Tt = [0.7 0.1; 0.0 0.6]
        Q = [0.5 0.0; 0.0 0.4]
        H_zero = zeros(n_obs, n_obs)
        y = randn(rng, n_obs, T_obs)

        st_dense = M.KalmanFilterStore{Float64}(n_state, T_obs; innovations=true)
        ll_seq = M._suppress_warnings() do
            M._kalman_filter!(nothing, y, Z, Tt, Q, H_zero;
                              a0=zeros(n_state), P0=Matrix{Float64}(I, n_state, n_state))
        end
        ll_dense = M._suppress_warnings() do
            M._kalman_filter!(st_dense, y, Z, Tt, Q, H_zero;
                              a0=zeros(n_state), P0=Matrix{Float64}(I, n_state, n_state))
        end
        @test isfinite(ll_seq)
        @test isfinite(ll_dense)
        @test ll_seq ≈ ll_dense rtol=1e-12
    end
end
