# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# 6-pillar verification for Durbin–Koopman (2002) kalman_simulation_smoother,
# Harvey (1989) estimate_basic_structural, and silent noiseless scalar floor.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics, Dates, Logging

function _dk_exact_moments(Y, Z, Tm, R, H, Q, a1, P1;
                           c=nothing, d=nothing, G=nothing, predict_first::Bool=false)
    n_obs, T_obs = size(Y)
    n_state = size(Z, 2)
    RQR = Matrix{Float64}(R * Q * R')
    Gk = G === nothing ? nothing : Matrix{Float64}(R * G)
    store = MacroEconometricModels.KalmanFilterStore{Float64}(n_state, T_obs; innovations=(Gk !== nothing))
    MacroEconometricModels._kalman_filter!(
        store, Y, Z, Tm, RQR, H;
        d=d, b=c, a0=a1, P0=P1,
        scalar=(n_obs == 1), predict_first=predict_first, G=Gk,
    )
    a_sm, P_sm, Plag = MacroEconometricModels._rts_smoother(
        store, Tm; nlag=1, G=Gk, y=(Gk !== nothing ? Y : nothing),
    )
    return a_sm, P_sm, Plag[1]
end

@testset "Durbin–Koopman Simulation Smoother & BSM (v2.2)" begin

    # ------------------------------------------------------------------
    # Pillar 1: Analytical posterior moments (mean, cov, lag-1 cross-cov)
    # ------------------------------------------------------------------
    @testset "Oracle posterior mean, covariance, and lag-1 cross-cov" begin
        rng = Xoshiro(20261223)
        T_obs = 18
        Z = [1.0 0.3; -0.2 1.0]
        Tm = [0.75 0.15; -0.1 0.65]
        R = Matrix{Float64}(I, 2, 2)
        Q = [0.4 0.08; 0.08 0.3]
        H = [0.5 0.0; 0.0 0.35]
        a1 = [0.5, -0.4]
        P1 = [0.8 0.1; 0.1 0.6]
        c = [0.2, -0.1]
        d = [0.3, 0.7]

        alpha_true = zeros(2, T_obs)
        Y = zeros(2, T_obs)
        alpha_true[:, 1] = a1 + cholesky(Symmetric(P1)).L * randn(rng, 2)
        for t in 1:T_obs
            Y[:, t] = d + Z * alpha_true[:, t] + cholesky(Symmetric(H)).L * randn(rng, 2)
            if t < T_obs
                alpha_true[:, t + 1] = c + Tm * alpha_true[:, t] + cholesky(Symmetric(Q)).L * randn(rng, 2)
            end
        end
        # Introduce interior, leading, and trailing partial/full NaN gaps
        Y[1, 1] = NaN
        Y[:, 6] .= NaN
        Y[2, 11] = NaN
        Y[1, T_obs] = NaN

        a_sm, P_sm, Plag1 = _dk_exact_moments(Y, Z, Tm, R, H, Q, a1, P1; c=c, d=d)

        # Antithetic exact posterior mean cancellation
        draws_anti = kalman_simulation_smoother(
            Y, Z, Tm, R, H, Q, a1, P1;
            c=c, d=d, n_draws=200, antithetic=true, seed=101, threaded=false,
        )
        @test size(draws_anti) == (2, T_obs, 200)
        mean_anti = dropdims(mean(draws_anti; dims=3); dims=3)
        @test maximum(abs, mean_anti .- a_sm) < 1e-12

        # Large independent Monte Carlo posterior mean, variance, and lag-1 cross-cov
        M = 2000
        res_mc = kalman_simulation_smoother(
            Y, Z, Tm, R, H, Q, a1, P1;
            c=c, d=d, n_draws=M, draw_obs=true, seed=202, threaded=false,
        )
        draws_mc = res_mc.states
        obs_mc = res_mc.obs
        @test size(draws_mc) == (2, T_obs, M)
        @test size(obs_mc) == (2, T_obs, M)

        mean_mc = dropdims(mean(draws_mc; dims=3); dims=3)
        for t in 1:T_obs, i in 1:2
            se = sqrt(P_sm[i, i, t] / M)
            @test abs(mean_mc[i, t] - a_sm[i, t]) <= 3.8 * se + 1e-12
        end

        for t in 1:T_obs
            D_t = draws_mc[:, t, :] .- mean_mc[:, t]
            C_t = (D_t * D_t') / (M - 1)
            for j in 1:2, i in 1:2
                se_c = sqrt((P_sm[i, i, t] * P_sm[j, j, t] + P_sm[i, j, t]^2) / M)
                @test abs(C_t[i, j] - P_sm[i, j, t]) < max(0.03, 4.5 * se_c)
            end
            if t >= 2
                D_tm1 = draws_mc[:, t - 1, :] .- mean_mc[:, t - 1]
                CL_t = (D_t * D_tm1') / (M - 1)
                for j in 1:2, i in 1:2
                    se_l = sqrt((P_sm[i, i, t] * P_sm[j, j, t - 1] + Plag1[i, j, t]^2) / M)
                    @test abs(CL_t[i, j] - Plag1[i, j, t]) < max(0.03, 4.5 * se_l)
                end
            end
        end

        # Observed entries preserved bit-exact; missing entries match predictive obs variance
        for t in 1:T_obs, i in 1:2
            if !isnan(Y[i, t])
                @test all(obs_mc[i, t, s] === Y[i, t] for s in 1:M)
            else
                obs_var_true = (Z * P_sm[:, :, t] * Z' + H)[i, i]
                obs_mean_true = (d + Z * a_sm[:, t])[i]
                @test abs(mean(obs_mc[i, t, :]) - obs_mean_true) < 3.8 * sqrt(obs_var_true / M)
                @test abs(var(obs_mc[i, t, :]) - obs_var_true) < 0.08 * max(obs_var_true, 1.0)
            end
        end
    end

    # ------------------------------------------------------------------
    # Pillar 1b: Correlated H and correlated G analytical oracles
    # ------------------------------------------------------------------
    @testset "Correlated H and correlated G exact conditional obs draws" begin
        # Pure bivariate normal (Z = 0) with correlated H = [1 ρ; ρ 1], y1 observed, y2 missing
        rho = 0.8
        y1_val = 2.5
        Y_bh = reshape([y1_val, NaN], 2, 1)
        Z0 = zeros(2, 1)
        T0 = zeros(1, 1)
        R0 = zeros(1, 1)
        Q0 = zeros(1, 1)
        H_corr = [1.0 rho; rho 1.0]
        a0 = [0.0]
        P0 = zeros(1, 1)
        d_bh = [0.5, -0.3]

        M = 2000
        res_h = kalman_simulation_smoother(
            Y_bh, Z0, T0, R0, H_corr, Q0, a0, P0;
            d=d_bh, n_draws=M, draw_obs=true, antithetic=true, seed=303, threaded=false,
        )
        # Exact E[y2 | y1] = d2 + ρ (y1 - d1) = -0.3 + 0.8 * 2.0 = 1.3; Var = 1 - ρ^2 = 0.36
        @test isapprox(mean(res_h.obs[2, 1, :]), 1.3; atol=1e-12)
        @test isapprox(var(res_h.obs[2, 1, :]), 1.0 - rho^2; atol=0.03)
        @test all(res_h.obs[1, 1, s] === y1_val for s in 1:M)

        # Analytical correlated G oracle: T=2, y1=NaN, y2=2.0, α1=0, α2=η1, y1=ε1, y2=η1+ε2, Cov(η1,ε1)=0.8
        Y_g = reshape([NaN, 2.0], 1, 2)
        Zg = reshape([1.0], 1, 1)
        Tg = reshape([1.0], 1, 1)
        Rg = reshape([1.0], 1, 1)
        Qg = reshape([1.0], 1, 1)
        Hg = reshape([1.0], 1, 1)
        Gg = reshape([0.8], 1, 1)
        a_sm_g, P_sm_g, _ = _dk_exact_moments(Y_g, Zg, Tg, Rg, Hg, Qg, [0.0], zeros(1, 1); G=Gg)
        @test isapprox(a_sm_g[1, 2], 1.0; atol=1e-12)
        @test isapprox(P_sm_g[1, 1, 2], 0.5; atol=1e-12)

        res_g = kalman_simulation_smoother(
            Y_g, Zg, Tg, Rg, Hg, Qg, [0.0], zeros(1, 1);
            G=Gg, n_draws=M, draw_obs=true, antithetic=true, seed=404, threaded=false,
        )
        # Exact E[y1 | y2=2] = 0.8 * 1.0 = 0.8; Var(y1 | y2=2) = 1 - 0.8^2 / 2 = 0.68
        @test isapprox(mean(res_g.states[1, 2, :]), 1.0; atol=1e-12)
        @test isapprox(var(res_g.states[1, 2, :]), 0.5; atol=0.035)
        @test isapprox(mean(res_g.obs[1, 1, :]), 0.8; atol=1e-12)
        @test isapprox(var(res_g.obs[1, 1, :]), 0.68; atol=0.04)
        @test all(res_g.obs[1, 2, s] === 2.0 for s in 1:M)

        # predict_first=true analytical check: T=1, α0~N(0,P0), α1=ϕα0+η1, y1=α1+ε1
        phi = 0.6
        p0 = 1.5
        q1 = 0.4
        h1 = 0.5
        p_prior_1 = phi^2 * p0 + q1
        y_pf = reshape([1.2], 1, 1)
        post_var_pf = 1.0 / (1.0 / p_prior_1 + 1.0 / h1)
        post_mean_pf = post_var_pf * (1.2 / h1)
        s_pf = kalman_simulation_smoother(
            y_pf, reshape([1.0], 1, 1), reshape([phi], 1, 1), reshape([1.0], 1, 1),
            reshape([h1], 1, 1), reshape([q1], 1, 1), [0.0], reshape([p0], 1, 1);
            predict_first=true, n_draws=M, antithetic=true, seed=505, threaded=false,
        )
        @test isapprox(mean(s_pf[1, 1, :]), post_mean_pf; atol=1e-12)
        @test isapprox(var(s_pf[1, 1, :]), post_var_pf; atol=0.03)
    end

    # ------------------------------------------------------------------
    # Pillar 2: PSD-safe degenerate cases, noiseless H=0, edges & validation
    # ------------------------------------------------------------------
    @testset "Noiseless H=0, rank-deficient Q, all-NaN, Float32 & guards" begin
        # Noiseless H = 0 observation identity: Z α̃_t + d == y_t at observed periods
        rng = Xoshiro(7788)
        T_obs = 12
        Z = [1.0 0.0]
        Tm = [1.0 1.0; 0.0 1.0]
        R = [1.0 0.0; 0.0 1.0]
        Q = [0.0 0.0; 0.0 0.25]  # rank-1 PSD
        H = zeros(1, 1)          # noiseless
        a1 = [1.0, 0.5]
        P1 = zeros(2, 2)         # deterministic initial state
        d = [2.0]
        α = zeros(2, T_obs)
        α[:, 1] = a1
        for t in 1:(T_obs - 1)
            α[:, t + 1] = Tm * α[:, t] + [0.0, 0.5 * randn(rng)]
        end
        Y = d .+ Z * α
        Y[1, 5] = NaN
        Y[1, 6] = NaN

        res_nl = kalman_simulation_smoother(
            Y, Z, Tm, R, H, Q, a1, P1;
            d=d, n_draws=30, draw_obs=true, antithetic=true, seed=606, threaded=false,
        )
        for s in 1:30, t in 1:T_obs
            if !isnan(Y[1, t])
                @test isapprox((d + Z * res_nl.states[:, t, s])[1], Y[1, t]; atol=1e-11)
                @test res_nl.obs[1, t, s] === Y[1, t]
            else
                @test isapprox(res_nl.obs[1, t, s], (d + Z * res_nl.states[:, t, s])[1]; atol=1e-11)
            end
        end
        # Initial state is deterministic so zero spread at t = 1
        @test maximum(abs, res_nl.states[:, 1, :] .- a1) < 1e-12

        # All-NaN Y matches unconditional prior moments
        Y_all_nan = fill(NaN, 1, 3)
        s_nan = kalman_simulation_smoother(
            Y_all_nan, reshape([1.0], 1, 1), reshape([0.5], 1, 1), reshape([1.0], 1, 1),
            reshape([0.2], 1, 1), reshape([1.0], 1, 1), [2.0], reshape([0.5], 1, 1);
            n_draws=2000, antithetic=true, seed=707, threaded=false,
        )
        @test isapprox(mean(s_nan[1, 1, :]), 2.0; atol=1e-12)
        @test isapprox(mean(s_nan[1, 2, :]), 1.0; atol=1e-12)
        @test isapprox(var(s_nan[1, 1, :]), 0.5; atol=0.08)
        @test isapprox(var(s_nan[1, 2, :]), 0.25 * 0.5 + 1.0; atol=0.18)

        # Complete Y (zero NaNs) with draw_obs=true copies Y bit-exact
        Y_comp = reshape([1.0, 2.0, 1.5, 2.5], 1, 4)
        res_comp = kalman_simulation_smoother(
            Y_comp, reshape([1.0], 1, 1), reshape([0.8], 1, 1), reshape([1.0], 1, 1),
            reshape([0.3], 1, 1), reshape([0.2], 1, 1), [0.0], reshape([1.0], 1, 1);
            n_draws=5, draw_obs=true, antithetic=true, seed=808, threaded=false,
        )
        @test size(res_comp.states) == (1, 4, 5)
        @test all(isfinite, res_comp.states)
        @test all(res_comp.obs[:, :, s] == Y_comp for s in 1:5)

        # Float32 precision preservation
        s_f32 = kalman_simulation_smoother(
            Float32.(Y_comp), reshape(Float32[1.0], 1, 1), reshape(Float32[0.8], 1, 1),
            reshape(Float32[1.0], 1, 1), reshape(Float32[0.3], 1, 1), reshape(Float32[0.2], 1, 1),
            Float32[0.0], reshape(Float32[1.0], 1, 1);
            n_draws=4, antithetic=true, seed=909, threaded=false,
        )
        @test eltype(s_f32) === Float32
        @test all(isfinite, s_f32)

        # Validation guards
        ss_unfit = StateSpaceModel(reshape([1.0], 1, 1), reshape([0.5], 1, 1),
                                   reshape([0.8], 1, 1), reshape([0.2], 1, 1))
        @test_throws ArgumentError kalman_simulation_smoother(ss_unfit)
        @test_throws ArgumentError kalman_simulation_smoother(
            Y_comp, reshape([1.0], 1, 1), reshape([0.8], 1, 1), reshape([1.0], 1, 1),
            reshape([0.3], 1, 1), reshape([0.2], 1, 1), [0.0], reshape([1.0], 1, 1); n_draws=0)
        @test_throws DataValidationError kalman_simulation_smoother(
            reshape([1.0, Inf], 1, 2), reshape([1.0], 1, 1), reshape([0.8], 1, 1),
            reshape([1.0], 1, 1), reshape([0.3], 1, 1), reshape([0.2], 1, 1),
            [0.0], reshape([1.0], 1, 1))
        @test_throws DimensionMismatch kalman_simulation_smoother(
            Y_comp, reshape([1.0, 0.0], 1, 2), reshape([0.8], 1, 1), reshape([1.0], 1, 1),
            reshape([0.3], 1, 1), reshape([0.2], 1, 1), [0.0], reshape([1.0], 1, 1))
    end

    # ------------------------------------------------------------------
    # Pillar 3: Silent noiseless scalar floor + estimate_basic_structural
    # ------------------------------------------------------------------
    @testset "Silent noiseless innovation floor & estimate_basic_structural" begin
        # Deterministic linear trend with interior NaN gap: zero innovation-floor @warn
        y_lin = Float64.(1:10)
        y_lin[5] = NaN
        logs_llt, llt_res = Test.collect_test_logs(; min_level=Logging.Warn) do
            estimate_local_linear_trend(y_lin)
        end
        @test !any(r -> occursin("non-positive scalar innovation variance", string(r.message)), logs_llt)
        @test isapprox(llt_res.smoothed_state[5, 1], 5.0; atol=1e-5)

        # Direct kernel checks across all three silenced scalar paths (uncorr, diag-H seq, corr)
        logs_k, _ = Test.collect_test_logs(; min_level=Logging.Warn) do
            yk = reshape(Float64[1.0, 2.0, 3.0], 1, 3)
            MacroEconometricModels._kalman_filter!(
                nothing, yk, reshape([1.0], 1, 1), reshape([1.0], 1, 1),
                reshape([0.0], 1, 1), reshape([0.0], 1, 1);
                a0=[1.0], P0=reshape([0.0], 1, 1), scalar=true,
            )
            MacroEconometricModels._kalman_filter!(
                nothing, yk, reshape([1.0], 1, 1), reshape([1.0], 1, 1),
                reshape([0.0], 1, 1), reshape([0.0], 1, 1);
                a0=[1.0], P0=reshape([0.0], 1, 1), scalar=true, G=reshape([0.0], 1, 1),
            )
            yk2 = vcat(yk, yk)
            MacroEconometricModels._kalman_filter!(
                nothing, yk2, reshape([1.0, 1.0], 2, 1), reshape([1.0], 1, 1),
                reshape([0.0], 1, 1), [0.0 0.0; 0.0 0.0];
                a0=[1.0], P0=reshape([0.0], 1, 1), scalar=false,
            )
        end
        @test !any(r -> occursin("non-positive scalar innovation variance", string(r.message)), logs_k)

        # Quarterly BSM with auto-inferred s=4, interior & trailing NaN gap, noiseless seasonal trend
        seas_q = [3.0, -1.0, 0.5, -2.5]
        Tq = 40
        yq_true = [10.0 + 0.4 * t + seas_q[mod1(t, 4)] for t in 1:Tq]
        yq = copy(yq_true)
        yq[14] = NaN
        yq[27] = NaN
        ts_q = TimeSeriesData(reshape(yq, :, 1); varnames=["yq"], frequency=Quarterly,
                              dates=collect(Date(2010, 1, 1):Month(3):Date(2019, 10, 1)))
        logs_bsm, bsm_q = Test.collect_test_logs(; min_level=Logging.Warn) do
            estimate_basic_structural(ts_q; seasonal=:dummy)
        end
        @test !any(r -> occursin("non-positive scalar innovation variance", string(r.message)), logs_bsm)
        @test bsm_q isa StateSpaceModel
        @test bsm_q.n_state == 5
        @test length(bsm_q.theta) == 4
        @test all(bsm_q.theta .>= 0)
        @test all(bsm_q.smoothed_cov[1, 1, t] <= bsm_q.filtered_cov[1, 1, t] + 1e-6 for t in 1:Tq)
        recon_q = vec(bsm_q.smoothed_state * vec(bsm_q.Z))
        @test isapprox(recon_q[14], yq_true[14]; atol=1e-3)
        @test isapprox(recon_q[27], yq_true[27]; atol=1e-3)

        # Forecast continues seasonal cycle
        fc_q = forecast(bsm_q, 4)
        for h in 1:4
            @test isapprox(fc_q.mean[h, 1], yq_true[Tq] + 0.4 * h + (seas_q[mod1(Tq + h, 4)] - seas_q[mod1(Tq, 4)]); atol=1e-2)
        end

        # Trigonometric seasonal + noisy Monthly auto-inferred s=12
        rng = Xoshiro(9911)
        Tm = 48
        ym_true = [20.0 + 0.2 * t + 4.0 * sin(2π * t / 12) + 2.0 * cos(2π * t / 12) for t in 1:Tm]
        ym = ym_true .+ 0.15 .* randn(rng, Tm)
        ym[18] = NaN
        ym[Tm] = NaN
        ts_m = TimeSeriesData(reshape(ym, :, 1); varnames=["ym"], frequency=Monthly,
                              dates=collect(Date(2018, 1, 1):Month(1):Date(2021, 12, 1)))
        bsm_m = estimate_basic_structural(ts_m; seasonal=:trigonometric)
        @test bsm_m.n_state == 13
        recon_m = vec(bsm_m.smoothed_state * vec(bsm_m.Z))
        @test abs(recon_m[18] - ym_true[18]) < 0.6
        @test abs(recon_m[Tm] - ym_true[Tm]) < 0.6

        # SemiAnnual auto-inference s=2
        ts_sa = TimeSeriesData(reshape([10.0 + 0.5 * t + (isodd(t) ? 2.0 : -2.0) for t in 1:16], :, 1);
                               varnames=["ysa"], frequency=SemiAnnual)
        bsm_sa = estimate_basic_structural(ts_sa)
        @test bsm_sa.n_state == 3

        # Simulation smoother on fitted BSM StateSpaceModel
        sim_bsm = kalman_simulation_smoother(bsm_q; n_draws=60, draw_obs=true, antithetic=true, seed=111)
        @test size(sim_bsm.states) == (Tq, 5, 60)
        @test size(sim_bsm.obs) == (Tq, 1, 60)
        mean_bsm = dropdims(mean(sim_bsm.states; dims=3); dims=3)
        @test maximum(abs, mean_bsm .- bsm_q.smoothed_state) < 1e-9
        @test isapprox(mean(sim_bsm.obs[14, 1, :]), yq_true[14]; atol=1e-3)
        @test all(sim_bsm.obs[t, 1, s] === yq[t] for s in 1:60, t in 1:Tq if !isnan(yq[t]))

        # BSM validation errors
        @test_throws ArgumentError estimate_basic_structural(y_lin)  # vector requires explicit s
        @test_throws ArgumentError estimate_basic_structural(y_lin; s=1)
        @test_throws ArgumentError estimate_basic_structural(y_lin; s=4, seasonal=:fourier)
        @test_throws ArgumentError estimate_basic_structural(
            TimeSeriesData(reshape(Float64.(1:12), :, 1); varnames=["y"], frequency=Yearly))
        @test_throws DataValidationError estimate_basic_structural([1.0, 2.0, NaN, NaN, 5.0]; s=4)
        @test_throws DataValidationError estimate_basic_structural([1.0, Inf, 3.0, 4.0, 5.0, 6.0]; s=4)
    end

    # ------------------------------------------------------------------
    # Pillar 4: NowcastDFM dispatch + unstandardization + bit-exact obs
    # ------------------------------------------------------------------
    @testset "NowcastDFM simulation smoother dispatch" begin
        rng = Xoshiro(314159)
        T_obs = 60
        f = zeros(T_obs)
        for t in 2:T_obs
            f[t] = 0.7 * f[t - 1] + randn(rng)
        end
        loadings = [1.0, -0.8, 1.2, 0.9]
        scales = [10.0, 50.0, 2.0, 100.0]
        offsets = [100.0, -20.0, 5.0, 500.0]
        Y_dfm = Matrix{Float64}(undef, T_obs, 4)
        for j in 1:4, t in 1:T_obs
            Y_dfm[t, j] = offsets[j] + scales[j] * (loadings[j] * f[t] + 0.3 * randn(rng))
        end
        # Quarterly pattern on col 4 + ragged missing edge on col 2
        for t in 1:T_obs
            t % 3 != 0 && (Y_dfm[t, 4] = NaN)
        end
        Y_dfm[T_obs - 1, 2] = NaN
        Y_dfm[T_obs, 2] = NaN

        ndfm = estimate_nowcast_dfm(Y_dfm, 3, 1; r=1, p=1, idio=:iid, max_iter=25)
        state_dim = length(ndfm.Z_0)
        M = 100
        res_dfm = kalman_simulation_smoother(
            ndfm; n_draws=M, draw_obs=true, antithetic=true, seed=222, threaded=false,
        )
        @test size(res_dfm.states) == (T_obs, state_dim, M)
        @test size(res_dfm.obs) == (T_obs, 4, M)

        # Antithetic posterior means match ndfm.F and ndfm.X_sm closely
        mean_F = dropdims(mean(res_dfm.states[:, 1:ndfm.r, :]; dims=3); dims=3)
        @test maximum(abs, mean_F .- ndfm.F) < 1e-10
        mean_X = dropdims(mean(res_dfm.obs; dims=3); dims=3)
        @test maximum(abs, mean_X .- ndfm.X_sm) < 1e-9

        # Observed cells bit-exact; missing ragged edge cells show positive posterior spread
        for t in 1:T_obs, j in 1:4
            if !isnan(ndfm.data[t, j])
                @test all(res_dfm.obs[t, j, s] === ndfm.data[t, j] for s in 1:M)
            end
        end
        @test std(res_dfm.obs[T_obs, 2, :]) > 0.0
        @test std(res_dfm.obs[1, 4, :]) > 0.0
    end

    # ------------------------------------------------------------------
    # Pillar 5: Determinism & 1T == NT bit-exact reproducibility
    # ------------------------------------------------------------------
    @testset "Determinism and 1T == NT bit-exactness" begin
        rng = Xoshiro(424242)
        T_obs = 24
        Z = [1.0 0.2; 0.0 1.0]
        Tm = [0.7 0.1; 0.0 0.8]
        R = Matrix{Float64}(I, 2, 2)
        H = [0.3 0.1; 0.1 0.4]
        Q = [0.2 0.0; 0.0 0.25]
        a1 = [0.0, 0.0]
        P1 = [0.5 0.0; 0.0 0.5]
        Y = randn(rng, 2, T_obs)
        Y[1, 5] = NaN
        Y[2, 12] = NaN

        for anti in (false, true)
            r1 = kalman_simulation_smoother(
                Y, Z, Tm, R, H, Q, a1, P1;
                n_draws=24, draw_obs=true, antithetic=anti, seed=555, threaded=false,
            )
            r2 = kalman_simulation_smoother(
                Y, Z, Tm, R, H, Q, a1, P1;
                n_draws=24, draw_obs=true, antithetic=anti, seed=555, threaded=true,
            )
            r3 = kalman_simulation_smoother(
                Y, Z, Tm, R, H, Q, a1, P1;
                n_draws=24, draw_obs=true, antithetic=anti, seed=556, threaded=false,
            )
            @test r1.states == r2.states
            @test r1.obs == r2.obs
            @test r1.states != r3.states
            @test r1.obs[1, 5, :] != r3.obs[1, 5, :]
        end
    end

    # ------------------------------------------------------------------
    # Pillar 6: Nile local-level real-data posterior predictive check
    # ------------------------------------------------------------------
    @testset "Nile real-data StateSpaceModel gap posterior variance" begin
        nile = copy(vec(load_example(:nile).data))
        nile[50] = NaN
        ssm = estimate_local_level(nile)
        res_n = kalman_simulation_smoother(
            ssm; n_draws=600, draw_obs=true, antithetic=true, seed=777,
        )
        @test size(res_n.states) == (length(nile), 1, 600)
        @test size(res_n.obs) == (length(nile), 1, 600)
        @test maximum(abs, dropdims(mean(res_n.states; dims=3); dims=3) .- ssm.smoothed_state) < 1e-9
        true_obs_var = ssm.smoothed_cov[1, 1, 50] + ssm.H[1, 1]
        @test isapprox(mean(res_n.obs[50, 1, :]), ssm.smoothed_state[50, 1]; atol=1e-9)
        @test isapprox(var(res_n.obs[50, 1, :]), true_obs_var; rtol=0.15)
        @test all(res_n.obs[t, 1, s] === nile[t] for s in 1:600, t in eachindex(nile) if !isnan(nile[t]))
    end

    # ------------------------------------------------------------------
    # Pillar 7: Rank-deficient gains, correlated-G residual oracle & edges
    # ------------------------------------------------------------------
    @testset "Rank-deficient _sim_cond_gain, _sim_residual_vector & edge paths" begin
        # Direct _sim_psd_sqrt edges: empty, negative semidefinite, non-square guard
        @test size(MacroEconometricModels._sim_psd_sqrt(zeros(0, 0))) == (0, 0)
        @test size(MacroEconometricModels._sim_psd_sqrt([-1e-16 0.0; 0.0 -1e-16])) == (2, 0)
        @test_throws DimensionMismatch MacroEconometricModels._sim_psd_sqrt(zeros(1, 2))

        # Direct _sim_cond_gain edges: empty dims, zero S, singular PSD, near-singular, NSD
        @test size(MacroEconometricModels._sim_cond_gain(zeros(0, 2), Matrix{Float64}(I, 2, 2))) == (0, 2)
        @test size(MacroEconometricModels._sim_cond_gain(zeros(2, 0), zeros(0, 0))) == (2, 0)
        @test MacroEconometricModels._sim_cond_gain([1.0 0.0], zeros(2, 2)) == zeros(1, 2)
        S_sing = [1.0 1.0; 1.0 1.0]
        C_sing = [1.0 1.0]
        W_sing = MacroEconometricModels._sim_cond_gain(C_sing, S_sing)
        @test W_sing ≈ C_sing * pinv(S_sing) atol=1e-12
        @test W_sing * S_sing ≈ C_sing atol=1e-12
        S_ill = [1.0 0.0; 0.0 1e-11]
        W_ill = MacroEconometricModels._sim_cond_gain([0.5 1e-11], S_ill)
        @test W_ill ≈ [0.5 1.0] atol=1e-4
        @test MacroEconometricModels._sim_cond_gain([1.0 0.0], [-1.0 0.0; 0.0 -1.0]) == zeros(1, 2)

        # End-to-end trivariate singular H oracle hitting _sim_cond_gain eigen fallback
        # H = [2 1 1; 1 1 1; 1 1 1]: y2 - d2 == y3 - d3 == 2.0 -> E[y1|y2,y3]=2.5, Var=1.0
        H_sing = [2.0 1.0 1.0; 1.0 1.0 1.0; 1.0 1.0 1.0]
        d_sing = [0.5, -0.5, 1.0]
        Y_sing = reshape([NaN, 1.5, 3.0], 3, 1)
        res_hs = MacroEconometricModels._suppress_warnings() do
            kalman_simulation_smoother(
                Y_sing, zeros(3, 1), zeros(1, 1), zeros(1, 1), H_sing, zeros(1, 1),
                [0.0], zeros(1, 1);
                d=d_sing, n_draws=2000, draw_obs=true, antithetic=true, seed=1201, threaded=false,
            )
        end
        @test isapprox(mean(res_hs.obs[1, 1, :]), 2.5; atol=1e-12)
        @test isapprox(var(res_hs.obs[1, 1, :]), 1.0; atol=0.16)
        @test all(res_hs.obs[2, 1, s] === 1.5 && res_hs.obs[3, 1, s] === 3.0 for s in 1:2000)

        # Direct _sim_residual_vector exact identities across all branches
        Zm_r = [1.0 0.5; -0.5 1.0]
        Tm_r = [0.7 0.2; -0.1 0.6]
        a_r = [1.0 2.0; -0.5 0.5]
        y_r = [2.0 1.5; 0.5 -1.0]
        c_r = [0.2, -0.3]
        d_r = [0.4, -0.1]
        @test isempty(MacroEconometricModels._sim_residual_vector(1, 2, a_r, y_r, Zm_r, Tm_r, c_r, d_r, Int[], false))
        @test MacroEconometricModels._sim_residual_vector(1, 2, a_r, y_r, Zm_r, Tm_r, c_r, d_r, [2], false) ≈
              [y_r[2, 1] - d_r[2] - dot(Zm_r[2, :], a_r[:, 1])] atol=1e-14
        @test MacroEconometricModels._sim_residual_vector(1, 2, a_r, y_r, Zm_r, Tm_r, c_r, d_r, [2], true) ≈
              vcat(a_r[:, 2] - c_r - Tm_r * a_r[:, 1], y_r[2, 1] - d_r[2] - dot(Zm_r[2, :], a_r[:, 1])) atol=1e-14
        @test isempty(MacroEconometricModels._sim_residual_vector(2, 2, a_r, y_r, Zm_r, Tm_r, c_r, d_r, Int[], true))
        @test MacroEconometricModels._sim_residual_vector(2, 2, a_r, y_r, Zm_r, Tm_r, c_r, d_r, [1], true) ≈
              [y_r[1, 2] - d_r[1] - dot(Zm_r[1, :], a_r[:, 2])] atol=1e-14

        # Independent 6x6 joint Gaussian oracle for multivariate correlated (G, H) with missing at t=1 & t=T
        Zj = reshape([1.0, 0.5], 2, 1)
        Tj = reshape([0.7], 1, 1)
        Rj = reshape([1.0], 1, 1)
        Qj = reshape([1.0], 1, 1)
        Hj = [1.0 0.4; 0.4 1.2]
        Gj = reshape([0.5, -0.3], 1, 2)
        cj = [0.2]
        dj = [0.3, -0.4]
        a1j = [0.5]
        P1j = reshape([0.8], 1, 1)
        Yj = [NaN 1.5; 2.0 NaN]

        Ω = zeros(6, 6)
        Ω[1, 1] = P1j[1, 1]
        Ω[2:4, 2:4] = [Qj Gj; Gj' Hj]
        Ω[5:6, 5:6] = Hj
        A_map = [
            1.0 0.0 0.0 0.0 0.0 0.0;
            0.7 1.0 0.0 0.0 0.0 0.0;
            1.0 0.0 1.0 0.0 0.0 0.0;
            0.5 0.0 0.0 1.0 0.0 0.0;
            0.7 1.0 0.0 0.0 1.0 0.0;
            0.35 0.5 0.0 0.0 0.0 1.0;
        ]
        a2_m = cj[1] + Tj[1, 1] * a1j[1]
        μ_joint = [a1j[1], a2_m, dj[1] + Zj[1, 1] * a1j[1], dj[2] + Zj[2, 1] * a1j[1],
                   dj[1] + Zj[1, 1] * a2_m, dj[2] + Zj[2, 1] * a2_m]
        Σ_joint = A_map * Ω * A_map'
        obs_i = [4, 5]       # y_{2,1} = 2.0, y_{1,2} = 1.5
        tar_i = [1, 2, 3, 6] # α_1, α_2, y_{1,1}, y_{2,2}
        y_obs_j = [2.0, 1.5]
        K_j = Σ_joint[tar_i, obs_i] / Σ_joint[obs_i, obs_i]
        μ_post = μ_joint[tar_i] + K_j * (y_obs_j - μ_joint[obs_i])
        Σ_post = Σ_joint[tar_i, tar_i] - K_j * Σ_joint[obs_i, tar_i]

        M_j = 2000
        res_j = kalman_simulation_smoother(
            Yj, Zj, Tj, Rj, Hj, Qj, a1j, P1j;
            c=cj, d=dj, G=Gj, n_draws=M_j, draw_obs=true, antithetic=true, seed=1202, threaded=false,
        )
        W_j = vcat(res_j.states[1, 1, :]', res_j.states[1, 2, :]',
                   res_j.obs[1, 1, :]', res_j.obs[2, 2, :]')
        @test maximum(abs, vec(mean(W_j; dims=2)) .- μ_post) < 1e-12
        C_j = cov(W_j; dims=2)
        for j in 1:4, i in 1:4
            se_ij = sqrt((Σ_post[i, i] * Σ_post[j, j] + Σ_post[i, j]^2) / M_j)
            @test abs(C_j[i, j] - Σ_post[i, j]) < max(0.03, 4.5 * se_ij)
        end
        @test all(res_j.obs[2, 1, s] === 2.0 && res_j.obs[1, 2, s] === 1.5 for s in 1:M_j)

        # Correlated G with all-missing final period t=T (isempty(ot) branch)
        Y_g_end = [1.5 NaN; 2.0 NaN]
        res_gend = kalman_simulation_smoother(
            Y_g_end, Zj, Tj, Rj, Hj, Qj, a1j, P1j;
            c=cj, d=dj, G=Gj, n_draws=40, draw_obs=true, antithetic=true, seed=1203, threaded=false,
        )
        @test all(res_gend.obs[1, 1, s] === 1.5 && res_gend.obs[2, 1, s] === 2.0 for s in 1:40)
        a_ge, _, _ = _dk_exact_moments(Y_g_end, Zj, Tj, Rj, Hj, Qj, a1j, P1j; c=cj, d=dj, G=Gj)
        @test maximum(abs, dropdims(mean(res_gend.states; dims=3); dims=3) .- a_ge) < 1e-12
        @test vec(mean(res_gend.obs[:, 2, :]; dims=2)) ≈ dj + Zj * a_ge[:, 2] atol=1e-12

        # Deterministic transition Q=0 (k_q==0) under predict_first=true/false, zero R*G, odd antithetic
        Yq0 = reshape([1.0, 2.0, 3.0], 1, 3)
        sq0_pf = kalman_simulation_smoother(
            Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1), reshape([1.0], 1, 1),
            reshape([0.2], 1, 1), zeros(1, 1), [2.0], reshape([0.5], 1, 1);
            predict_first=true, n_draws=100, antithetic=true, seed=1204, threaded=false,
        )
        a_q0_pf, _, _ = _dk_exact_moments(Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1),
                                          reshape([1.0], 1, 1), reshape([0.2], 1, 1), zeros(1, 1),
                                          [2.0], reshape([0.5], 1, 1); predict_first=true)
        @test maximum(abs, dropdims(mean(sq0_pf; dims=3); dims=3) .- a_q0_pf) < 1e-12
        # Exact deterministic transition relation alpha_{t+1} == 0.5 * alpha_t across every draw
        @test maximum(abs, sq0_pf[1, 2:3, :] .- 0.5 .* sq0_pf[1, 1:2, :]) < 1e-12

        sq0 = kalman_simulation_smoother(
            Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1), reshape([1.0], 1, 1),
            reshape([0.2], 1, 1), zeros(1, 1), [2.0], reshape([0.5], 1, 1);
            c=[0.0], d=[0.0], G=zeros(1, 1), n_draws=7, draw_obs=true, antithetic=true, seed=1205, threaded=false,
        )
        @test maximum(abs, sq0.states[1, 2:3, :] .- 0.5 .* sq0.states[1, 1:2, :]) < 1e-12
        a_q0, _, _ = _dk_exact_moments(Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1),
                                       reshape([1.0], 1, 1), reshape([0.2], 1, 1), zeros(1, 1),
                                       [2.0], reshape([0.5], 1, 1))
        for j in 1:3
            @test maximum(abs, 0.5 .* (sq0.states[:, :, 2j - 1] .+ sq0.states[:, :, 2j]) .- a_q0) < 1e-12
        end

        # Explicit rng Xoshiro matches seed identically; zero R*G equals G=nothing
        rng = Xoshiro(1206)
        sr_rng = kalman_simulation_smoother(
            Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1), zeros(1, 1),
            reshape([0.2], 1, 1), reshape([0.3], 1, 1), [0.0], reshape([0.5], 1, 1);
            G=reshape([0.1], 1, 1), n_draws=4, rng=rng, threaded=false,
        )
        sr_nil = kalman_simulation_smoother(
            Yq0, reshape([1.0], 1, 1), reshape([0.5], 1, 1), zeros(1, 1),
            reshape([0.2], 1, 1), reshape([0.3], 1, 1), [0.0], reshape([0.5], 1, 1);
            n_draws=4, seed=1206, threaded=false,
        )
        @test sr_rng == sr_nil

        # Full dimension & domain validation guards
        Z1, T1, R1, H1, Q1, a1_1, P1_1 = reshape([1.0], 1, 1), reshape([0.5], 1, 1),
            reshape([1.0], 1, 1), reshape([0.2], 1, 1), reshape([0.3], 1, 1), [0.0], reshape([0.5], 1, 1)
        @test_throws ArgumentError kalman_simulation_smoother(zeros(0, 3), zeros(0, 1), T1, R1, zeros(0, 0), Q1, a1_1, P1_1)
        @test_throws ArgumentError kalman_simulation_smoother(zeros(1, 0), Z1, T1, R1, H1, Q1, a1_1, P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, zeros(2, 2), R1, H1, Q1, a1_1, P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, zeros(2, 1), H1, Q1, a1_1, P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, zeros(2, 2), Q1, a1_1, P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, zeros(2, 2), a1_1, P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, Q1, [0.0, 0.0], P1_1)
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, Q1, a1_1, zeros(2, 2))
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, Q1, a1_1, P1_1; c=[0.0, 0.0])
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, Q1, a1_1, P1_1; d=[0.0, 0.0])
        @test_throws DimensionMismatch kalman_simulation_smoother(Yq0, Z1, T1, R1, H1, Q1, a1_1, P1_1; G=zeros(2, 1))
    end
end
