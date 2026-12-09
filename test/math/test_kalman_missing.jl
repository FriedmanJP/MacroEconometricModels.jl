# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using Test

const _MEM_KM = MacroEconometricModels

@testset "Kalman Filter with Missing Data" begin
    rng = Random.Xoshiro(123)

    @testset "Basic functionality" begin
        # Simple 2-state system
        state_dim = 2
        N = 3
        T_obs = 50
        A = [0.8 0.1; 0.0 0.9]
        C = [1.0 0.0; 0.5 0.5; 0.0 1.0]
        Q = [0.1 0.0; 0.0 0.1]
        R = Matrix{Float64}(0.05 * I(N))
        x0 = zeros(state_dim)
        P0 = Matrix{Float64}(I(state_dim))

        # Generate data
        x = zeros(state_dim, T_obs)
        y = zeros(N, T_obs)
        x[:, 1] = A * x0 + cholesky(Q).L * randn(rng, state_dim)
        y[:, 1] = C * x[:, 1] + cholesky(R).L * randn(rng, N)
        for t in 2:T_obs
            x[:, t] = A * x[:, t-1] + cholesky(Q).L * randn(rng, state_dim)
            y[:, t] = C * x[:, t] + cholesky(R).L * randn(rng, N)
        end

        # No missing data
        x_pred, P_pred, x_filt, P_filt, loglik =
            _MEM_KM._kalman_filter_missing(y, A, C, Q, R, x0, P0)
        @test size(x_pred) == (state_dim, T_obs)
        @test size(P_pred) == (state_dim, state_dim, T_obs)
        @test size(x_filt) == (state_dim, T_obs)
        @test size(P_filt) == (state_dim, state_dim, T_obs)
        @test loglik < 0  # negative log-likelihood
        @test !any(isnan, x_filt)
        @test !any(isnan, P_filt)

        # Matches consolidated _kalman_filter! when no entries are missing
        st = _MEM_KM.KalmanFilterStore{Float64}(state_dim, T_obs)
        ll_kern = _MEM_KM._kalman_filter!(st, y, C, A, Q, R; a0=x0, P0=P0, scalar=false)
        @test loglik ≈ ll_kern rtol=1e-10
        @test x_filt ≈ st.a_filt rtol=1e-9
    end

    @testset "Smoother with no missing data" begin
        state_dim = 2
        N = 2
        T_obs = 30
        A = [0.5 0.0; 0.0 0.5]
        C = Matrix{Float64}(I(N))
        Q = [0.2 0.0; 0.0 0.2]
        R = [0.1 0.0; 0.0 0.1]
        x0 = zeros(state_dim)
        P0 = Matrix{Float64}(I(state_dim))

        y = randn(rng, N, T_obs)

        _, _, x_filt, P_filt, ll_f = _MEM_KM._kalman_filter_missing(y, A, C, Q, R, x0, P0)
        x_sm, P_sm, PP_sm, loglik = _MEM_KM._kalman_smoother_missing(
            y, A, C, Q, R, x0, P0)
        @test size(x_sm) == (state_dim, T_obs)
        @test size(P_sm) == (state_dim, state_dim, T_obs)
        @test size(PP_sm) == (state_dim, state_dim, T_obs)
        @test loglik ≈ ll_f rtol=1e-12
        @test loglik < 0
        @test !any(isnan, x_sm)
        # Smoother covariance is bounded above by filter covariance at every step
        for t in 1:T_obs
            @test tr(P_sm[:, :, t]) <= tr(P_filt[:, :, t]) + 1e-10
        end
    end

    @testset "Missing data handling" begin
        state_dim = 2
        N = 3
        T_obs = 50
        A = [0.7 0.0; 0.0 0.7]
        C = [1.0 0.0; 0.5 0.5; 0.0 1.0]
        Q = [0.1 0.0; 0.0 0.1]
        R = Matrix{Float64}(0.05 * I(N))
        x0 = zeros(state_dim)
        P0 = Matrix{Float64}(I(state_dim))

        y = randn(rng, N, T_obs)

        # Insert NaN at specific positions
        y[2, 10] = NaN
        y[1, 20] = NaN
        y[3, 20] = NaN
        y[:, 30] .= NaN  # all missing

        x_sm, P_sm, PP_sm, loglik = _MEM_KM._kalman_smoother_missing(
            y, A, C, Q, R, x0, P0)
        @test !any(isnan, x_sm)
        @test !any(isnan, P_sm)
        @test !any(isnan, PP_sm)
        @test loglik < 0

        # Parity with consolidated kernel under partial + full-row NaNs
        st = _MEM_KM.KalmanFilterStore{Float64}(state_dim, T_obs)
        ll_kern = _MEM_KM._kalman_filter!(st, y, C, A, Q, R; a0=x0, P0=P0, scalar=false)
        as_kern, Ps_kern = _MEM_KM._rts_smoother(st, A)
        @test loglik ≈ ll_kern rtol=1e-10
        @test x_sm ≈ as_kern rtol=1e-9
        @test P_sm ≈ Ps_kern rtol=1e-9
    end

    @testset "_miss_data row elimination" begin
        rng = Xoshiro(7201)
        y = [1.0, NaN, 3.0, NaN, 5.0]
        C = randn(rng, 5, 2)
        R = Matrix{Float64}(0.1 * I(5))

        y_obs, C_obs, R_obs, idx = _MEM_KM._miss_data(y, C, R)
        @test length(y_obs) == 3
        @test size(C_obs) == (3, 2)
        @test size(R_obs) == (3, 3)
        @test idx == [1, 3, 5]
        @test y_obs == [1.0, 3.0, 5.0]
        @test C_obs == C[idx, :]
    end

    @testset "All NaN row" begin
        rng = Xoshiro(7202)
        y = [NaN, NaN, NaN]
        C = randn(rng, 3, 2)
        R = Matrix{Float64}(0.1 * I(3))

        y_obs, C_obs, R_obs, idx = _MEM_KM._miss_data(y, C, R)
        @test isempty(y_obs)
        @test isempty(idx)
    end

    @testset "Smoother with lagged covariances" begin
        state_dim = 2
        N = 2
        T_obs = 30
        A = [0.5 0.0; 0.0 0.5]
        C = Matrix{Float64}(I(N))
        Q = [0.2 0.0; 0.0 0.2]
        R = [0.1 0.0; 0.0 0.1]
        x0 = zeros(state_dim)
        P0 = Matrix{Float64}(I(state_dim))

        y = randn(rng, N, T_obs)
        y[1, 15] = NaN

        k = 3
        x_sm, P_sm, Plag, loglik = _MEM_KM._kalman_smoother_lag(
            y, A, C, Q, R, x0, P0, k)
        @test length(Plag) == k
        @test size(Plag[1]) == (state_dim, state_dim, T_obs)
        @test size(P_sm) == (state_dim, state_dim, T_obs)
        @test !any(isnan, x_sm)
        @test loglik < 0
    end

    @testset "Ragged edge pattern" begin
        state_dim = 2
        N = 4
        T_obs = 60
        A = [0.7 0.1; 0.0 0.8]
        C = randn(rng, N, state_dim)
        Q = [0.1 0.0; 0.0 0.1]
        R = Matrix{Float64}(0.05 * I(N))
        x0 = zeros(state_dim)
        P0 = Matrix{Float64}(I(state_dim))

        y = randn(rng, N, T_obs)
        # Ragged edge: last few obs missing for some variables
        y[3, 55:60] .= NaN
        y[4, 58:60] .= NaN

        x_sm, _, _, loglik = _MEM_KM._kalman_smoother_missing(
            y, A, C, Q, R, x0, P0)
        @test !any(isnan, x_sm)
        @test loglik < 0
    end

    @testset "Correlated-noise StateSpaceModel (G !== nothing) forecast & steady_state_kalman" begin
        rng = Xoshiro(11001)
        Z_g = [1.0;;]
        H_g = [0.5;;]
        T_g = [0.7;;]
        R_g = [1.0;;]
        Q_g = [0.8;;]
        G_g = [0.3;;]
        y_g = randn(rng, 40)
        ss_g_spec = StateSpaceModel(Z_g, H_g, T_g, Q_g; R=R_g, G=G_g, init_mode=:stationary)
        ss_g_fit = _MEM_KM._suppress_warnings() do
            estimate_statespace(y_g, ss_g_spec)
        end
        @test _MEM_KM.isfitted(ss_g_fit)
        fc_g = forecast(ss_g_fit, 3)
        @test size(fc_g.mean) == (3, 1) && all(isfinite, fc_g.se)
        ssk_g = steady_state_kalman(ss_g_fit)
        @test ssk_g isa SteadyStateKalman
    end
end
