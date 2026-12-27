# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random

@testset "Generalized Dynamic Factor Model — Forecasting, EM-Spectral & Nowcasting" begin

    # ==========================================================================
    # GDFM Forecasting & CI Methods
    # ==========================================================================

    @testset "Basic Forecasting, Methods & Dynamic Factors" begin
        rng = Random.Xoshiro(56789)
        T_obs, N, q, h = 150, 15, 2, 10
        model = estimate_gdfm(randn(rng, T_obs, N), q)

        fc = forecast(model, h; method=:ar)
        @test size(fc.observables) == (h, N) && size(fc.factors) == (h, q)
        @test all(isfinite, fc.observables) && all(isfinite, fc.factors)
        @test maximum(abs, fc.factors) < 0.05
        @test maximum(abs, fc.observables) < 0.5

        rng = Random.Xoshiro(67890)
        m2 = estimate_gdfm(randn(rng, 120, 12), 2)
        fc_ar = forecast(m2, 5; method=:ar)
        fc_sp = forecast(m2, 5; method=:spectral, ci_method=:none)
        fc_os = forecast(m2, 5; method=:one_sided, ci_method=:none)
        @test size(fc_ar.observables) == (5, 12) && size(fc_sp.observables) == (5, 12)
        @test fc_sp.observables ≈ fc_os.observables atol=1e-10
        @test !(fc_ar.observables ≈ fc_sp.observables)

        rng = Random.Xoshiro(78901)
        X_dyn = dgp_dynamic_factors(rng; A=[0.8 0.0; 0.0 0.8], N=20, T=200, idio_sd=0.3).X
        fc_dyn = forecast(estimate_gdfm(X_dyn, 2), 12)
        @test isfinite(norm(fc_dyn.factors[1, :])) && isfinite(norm(fc_dyn.factors[end, :]))

        # MV4-C3 & M4: method=:ar 100x scale equivariance (no σ² double-scaling or 1/√N shrinkage)
        # and dynamic factor propagation in :one_sided / :spectral
        let rng = Xoshiro(78903)
            X1 = dgp_dynamic_factors(rng; A=[0.8 0.0; 0.0 0.7], N=25, T=250, idio_sd=0.3).X
            X100 = 100.0 .* X1
            m1 = estimate_gdfm(X1, 2; standardize=true)
            m100 = estimate_gdfm(X100, 2; standardize=true)
            fc1 = forecast(m1, 6; method=:ar, ci_method=:theoretical)
            fc100 = forecast(m100, 6; method=:ar, ci_method=:theoretical)
            @test fc100.observables ≈ 100.0 .* fc1.observables rtol=1e-6
            @test fc100.observables_se ≈ 100.0 .* fc1.observables_se rtol=1e-6
            # No 1/sqrt(N) attenuation on point forecasts vs one-sided FHLR
            fc_os1 = forecast(m1, 6; method=:one_sided, ci_method=:theoretical)
            @test norm(fc1.observables[1, :]) > 0.4 * norm(fc_os1.observables[1, :])
            # MV4-M4: one-sided & spectral factor forecasts evolve dynamically across horizons
            @test maximum(abs, fc_os1.factors[1, :] .- fc_os1.factors[end, :]) > 1e-3
            # Bootstrap SEs also satisfy 100× equivariance
            fcb1 = forecast(m1, 4; method=:ar, ci_method=:bootstrap, n_boot=30, rng=Xoshiro(11))
            fcb100 = forecast(m100, 4; method=:ar, ci_method=:bootstrap, n_boot=30, rng=Xoshiro(11))
            @test fcb100.observables_se ≈ 100.0 .* fcb1.observables_se rtol=1e-5
        end
    end

    @testset "GDFM Forecast CI Methods & Validation" begin
        rng = Random.Xoshiro(7082)
        m_none = estimate_gdfm(randn(rng, 120, 10), 2)
        fc_none = forecast(m_none, 5; ci_method=:none)
        @test fc_none isa FactorForecast && fc_none.ci_method == :none
        @test size(fc_none.observables) == (5, 10)
        @test all(isfinite, fc_none.observables) && maximum(abs, fc_none.observables) < 5

        rng = Random.Xoshiro(7083)
        m_th = estimate_gdfm(randn(rng, 120, 10), 2)
        fc_th = forecast(m_th, 5; ci_method=:theoretical)
        @test fc_th isa FactorForecast && fc_th.ci_method == :theoretical
        @test size(fc_th.observables_lower) == (5, 10) && size(fc_th.observables_upper) == (5, 10)
        @test all(fc_th.observables_lower .<= fc_th.observables_upper .+ 1e-10)

        rng = Random.Xoshiro(7084)
        m_bt = estimate_gdfm(randn(rng, 100, 8), 2)
        fc_boot = forecast(m_bt, 3; ci_method=:bootstrap, n_boot=50)
        @test fc_boot isa FactorForecast && fc_boot.ci_method == :bootstrap
        @test size(fc_boot.factors) == (3, 2)
        @test all(isfinite, fc_boot.observables) && maximum(abs, fc_boot.observables) < 5

        # Infinite-GDFM one-sided theoretical & bootstrap forecast coverage
        sim_inf = dgp_infinite_gdfm(Xoshiro(1105); T=80, N=10, q=2)
        gdfm_1s = estimate_gdfm(sim_inf.X, 2; r=3, spectral=:lag_window, bandwidth=6)
        fc_g_1s = forecast(gdfm_1s, 3; method=:one_sided, ci_method=:theoretical)
        fc_g_bt = forecast(gdfm_1s, 2; method=:one_sided, ci_method=:bootstrap, n_boot=6, seed=11)
        @test fc_g_1s isa FactorForecast && fc_g_bt isa FactorForecast

        rng = Random.Xoshiro(7087)
        m_err = estimate_gdfm(randn(rng, 100, 8), 2)
        @test_throws ArgumentError forecast(m_err, 0)
        @test_throws ArgumentError forecast(m_err, -1)
        @test_throws ArgumentError forecast(m_err, 5; method=:invalid)
        @test_throws ArgumentError forecast(m_err, 5; ci_method=:invalid)
    end

    @testset "One-sided FHLR factors: contemporaneous identity and two-sided leads" begin
        rng = Random.Xoshiro(721)
        T_obs, N, q = 500, 30, 2
        Lambda = randn(rng, N, q)
        X = dgp_dynamic_factors(rng; A=[0.7 0.0; 0.0 0.7], Lambda=Lambda,
                                N=N, T=T_obs, idio_sd=0.3).X
        m = estimate_gdfm(X, q; standardize=false)
        @test size(m.Z) == (N, q)
        @test size(m.factors_onesided) == (T_obs, q)
        @test m.factors_onesided ≈ X * m.Z atol=1e-8

        Qo = Matrix(qr(m.factors_onesided).Q)
        Qt = Matrix(qr(m.factors).Q)
        @test opnorm((I - Qo * Qo') * Qt) < 0.5

        @test m.factors_onesided[1:end-10, :] ≈ X[1:end-10, :] * m.Z atol=1e-8
        mt = estimate_gdfm(X[1:end-10, :], q; standardize=false)
        @test mt.factors_onesided ≈ X[1:end-10, :] * mt.Z atol=1e-8
        F_os = copy(m.factors_onesided[1:end-10, :])
        F_os_t = copy(mt.factors_onesided)
        F_2s = copy(m.factors[1:end-10, :])
        F_2s_t = copy(mt.factors)
        for j in 1:q
            dot(F_os[:, j], F_os_t[:, j]) < 0 && (F_os_t[:, j] .*= -1)
            dot(F_2s[:, j], F_2s_t[:, j]) < 0 && (F_2s_t[:, j] .*= -1)
        end
        @test maximum(abs, F_2s - F_2s_t) > 1e-3
        @test maximum(abs, F_2s - F_2s_t) > maximum(abs, F_os - F_os_t)
        @test mean(abs.([cor(F_os[:, j], F_os_t[:, j]) for j in 1:q])) > 0.99
    end

    @testset "FHLR h=1 projection RMSE beats AR(1) on two-sided factors" begin
        rng = Random.Xoshiro(7211)
        T_obs, N, q = 600, 30, 2
        u = randn(rng, T_obs, q)
        for t in 2:T_obs
            u[t, :] .+= 0.6 .* u[t-1, :]
        end
        Λ0 = randn(rng, N, q)
        Λ1 = randn(rng, N, q)
        X = u * Λ0'
        X[2:end, :] .+= u[1:end-1, :] * Λ1'
        X .+= 0.15 .* randn(rng, T_obs, N)

        n_origin = 20
        sse_ar, sse_os = 0.0, 0.0
        for t in (T_obs - n_origin):(T_obs - 1)
            m = estimate_gdfm(X[1:t, :], q; standardize=false)
            fc_ar = forecast(m, 1; method=:ar, ci_method=:none)
            fc_os = forecast(m, 1; method=:one_sided, ci_method=:none)
            sse_ar += sum(abs2, fc_ar.observables[1, :] .- X[t + 1, :])
            sse_os += sum(abs2, fc_os.observables[1, :] .- X[t + 1, :])
        end
        @test sse_os < sse_ar

        m = estimate_gdfm(X, q; standardize=false)
        @test_throws ArgumentError forecast(m, 1; method=:invalid)
        fc_sp = forecast(m, 2; method=:spectral, ci_method=:none)
        fc_os = forecast(m, 2; method=:one_sided, ci_method=:none)
        @test fc_sp.observables ≈ fc_os.observables atol=1e-10
    end

    # ==========================================================================
    # Ragged-Edge EM-Spectral GDFM, Multi-Lag Projection & nowcast_gdfm (#899)
    # ==========================================================================

    @testset "EM-spectral GDFM missing-data & ragged-edge recovery (#899)" begin
        rng = Random.Xoshiro(89901)
        T_obs, N, q = 250, 40, 2
        d = dgp_dynamic_factors(rng; A=[0.7 0.1; 0.05 0.65], N=N, T=T_obs, idio_sd=0.3)
        X = d.X
        chi_true = d.F * d.Lambda'

        X_nan = copy(X)
        for t in 1:(T_obs - 1), j in 1:N
            rand(rng) < 0.10 && (X_nan[t, j] = NaN)
        end
        tail_idx = sort(randperm(rng, N)[1:round(Int, 0.30 * N)])
        X_nan[T_obs, tail_idx] .= NaN
        miss_mask = isnan.(X_nan)
        obs_mask = .!miss_mask

        @test_throws DataValidationError estimate_gdfm(X_nan, q)
        X_inf = copy(X); X_inf[5, 3] = Inf
        @test_throws DataValidationError estimate_gdfm(X_inf, q)
        @test_throws ArgumentError estimate_gdfm(X_inf, q; allow_missing=true)

        X_bad_row = copy(X); X_bad_row[10, :] .= NaN
        @test_throws ArgumentError estimate_gdfm(X_bad_row, q; allow_missing=true)
        X_bad_col = copy(X); X_bad_col[:, 4] .= NaN
        @test_throws ArgumentError estimate_gdfm(X_bad_col, q; allow_missing=true)
        @test_throws ArgumentError estimate_gdfm(X_nan, q; allow_missing=true, em_max_iter=0)
        @test_throws ArgumentError estimate_gdfm(X_nan, q; allow_missing=true, em_tol=0.0)
        @test_throws ArgumentError estimate_gdfm(X, q; n_lags_proj=-1)
        @test_throws ArgumentError estimate_gdfm(X, q; n_lags_proj=T_obs)

        m_em = estimate_gdfm(X_nan, q; allow_missing=true)
        @test m_em isa GeneralizedDynamicFactorModel{Float64}
        @test all(isfinite, m_em.X) && all(isfinite, m_em.common_component)
        @test all(isfinite, m_em.common_component_onesided) && all(isfinite, m_em.factors)
        @test m_em.X[obs_mask] ≈ X[obs_mask]
        @test m_em.common_component + m_em.idiosyncratic ≈ m_em.X atol=1e-10
        @test cor(m_em.common_component[miss_mask], chi_true[miss_mask]) > 0.88

        fc_em = forecast(m_em, 4; method=:one_sided)
        @test all(isfinite, fc_em.observables) && all(isfinite, fc_em.observables_se)
        @test all(isfinite, bandpass_gdfm(m_em, (0.0, π / 4)).common_twosided)
        @test verify_decomposition(historical_decomposition(m_em); tol=1e-9)

        m_clean_a = estimate_gdfm(X, q; allow_missing=false)
        m_clean_b = estimate_gdfm(X, q; allow_missing=true)
        @test m_clean_a.common_component ≈ m_clean_b.common_component atol=1e-12
        @test m_clean_a.Z ≈ m_clean_b.Z atol=1e-12

        m_nostd = estimate_gdfm(X_nan, q; allow_missing=true, standardize=false)
        @test all(isfinite, m_nostd.X)
        @test cor(m_nostd.common_component[miss_mask], chi_true[miss_mask]) > 0.88
    end

    @testset "Multi-lag stacked FHLR projection (n_lags_proj) (#899)" begin
        rng = Random.Xoshiro(89902)
        T_obs, N, q = 200, 18, 2
        X = dgp_dynamic_factors(rng; A=[0.7 0.1; 0.05 0.65], N=N, T=T_obs, idio_sd=0.25).X

        m0 = estimate_gdfm(X, q; r=3, n_lags_proj=0)
        m0_def = estimate_gdfm(X, q; r=3)
        @test m0.Z ≈ m0_def.Z atol=1e-12
        @test size(m0.Z) == (N, 3)

        m2 = estimate_gdfm(X, q; r=3, n_lags_proj=2)
        @test size(m2.Z) == (N * 3, 3)
        @test size(m2.factors_onesided) == (T_obs, 3)
        @test size(m2.common_component_onesided) == (T_obs, N)
        @test all(isfinite, m2.Z) && all(isfinite, m2.factors_onesided) && all(isfinite, m2.common_component_onesided)

        fc2_stored = forecast(m2, 4; method=:one_sided, ci_method=:theoretical)
        fc2_onthefly = forecast(m0, 4; method=:one_sided, n_lags_proj=2, ci_method=:theoretical)
        fc2_spectral = forecast(m2, 4; method=:spectral, ci_method=:theoretical)
        @test fc2_stored.observables ≈ fc2_onthefly.observables atol=1e-10
        @test fc2_stored.observables_se ≈ fc2_onthefly.observables_se atol=1e-10
        @test fc2_stored.observables ≈ fc2_spectral.observables atol=1e-10
        @test all(isfinite, fc2_stored.observables) && all(fc2_stored.observables_se .> 0)

        fc2_none = forecast(m2, 4; method=:one_sided, ci_method=:none)
        @test all(fc2_none.observables_lower .== 0)
        @test fc2_none.observables ≈ fc2_stored.observables atol=1e-12

        fc2_boot = forecast(m2, 4; method=:one_sided, ci_method=:bootstrap, n_boot=30, seed=7)
        @test all(isfinite, fc2_boot.observables_se) && all(fc2_boot.observables_upper .>= fc2_boot.observables_lower)

        @test_throws ArgumentError estimate_gdfm(X, q; spectral=:smoothed_periodogram, n_lags_proj=2)
        @test_throws ArgumentError forecast(m0, 3; method=:one_sided, n_lags_proj=-1)
    end

    @testset "nowcast_gdfm Wiener-Kolmogorov nowcasting, RSER-01, Float32 & display (#899)" begin
        rng = Random.Xoshiro(89903)
        T_obs, N, q = 250, 40, 2
        d = dgp_dynamic_factors(rng; A=[0.7 0.1; 0.05 0.65], N=N, T=T_obs, idio_sd=0.3)
        X = d.X
        names = ["v$i" for i in 1:N]

        X_nan = copy(X)
        for t in 1:(T_obs - 1), j in 1:N
            rand(rng) < 0.10 && (X_nan[t, j] = NaN)
        end
        tail_idx = sort(randperm(rng, N)[1:round(Int, 0.30 * N)])
        X_nan[T_obs, tail_idx] .= NaN

        gdfm_clean = estimate_gdfm(X, q; varnames=names)
        nc = nowcast(gdfm_clean, X_nan, 0)
        @test nc isa GDFMNowcastResult{Float64}
        @test fieldnames(GDFMNowcastResult) == (
            :nowcast, :se, :panel_imputed, :horizon, :n_lags, :observed_mask, :varnames, :dates)
        @test length(nc.nowcast) == N && length(nc.se) == N && size(nc.panel_imputed) == size(X_nan)
        @test nc.horizon == 0 && nc.n_lags == 2 && nc.varnames == names
        @test nc.observed_mask == BitMatrix(.!isnan.(X_nan))
        @test all(isfinite, nc.nowcast) && all(>(0.0), nc.se) && all(isfinite, nc.panel_imputed)
        @test nc.panel_imputed[nc.observed_mask] == X_nan[nc.observed_mask]

        # Lower RMSE on masked tail entries across rolling origins than univariate AR(2)
        se_nc_sq, se_ar2_sq = Float64[], Float64[]
        for t_eval in (T_obs - 11):T_obs
            X_eval = copy(X_nan[1:t_eval, :])
            X_eval[t_eval, tail_idx] .= NaN
            nc_eval = nowcast(gdfm_clean, X_eval, 0)
            for j in tail_idx
                push!(se_nc_sq, abs2(nc_eval.nowcast[j] - X[t_eval, j]))
                y = X_eval[1:(t_eval - 1), j]
                medj = median(filter(!isnan, y))
                yc = [isnan(v) ? medj : v for v in y]
                Y_t = yc[3:end]
                Z_t = hcat(ones(length(Y_t)), yc[2:(end - 1)], yc[1:(end - 2)])
                b = Z_t \ Y_t
                push!(se_ar2_sq, abs2((b[1] + b[2] * yc[end] + b[3] * yc[end - 1]) - X[t_eval, j]))
            end
        end
        @test sqrt(mean(se_nc_sq)) < sqrt(mean(se_ar2_sq))

        nc_h1 = nowcast(gdfm_clean, X_nan, 1; n_lags=3)
        nc_back = nowcast(gdfm_clean, X_nan, -1; n_lags=2)
        @test nc_h1.horizon == 1 && nc_h1.n_lags == 3 && all(isfinite, nc_h1.nowcast) && all(nc_h1.se .> 0)
        @test nc_back.horizon == -1 && all(isfinite, nc_back.nowcast) && all(nc_back.se .> 0)

        gdfm_nostd = estimate_gdfm(X, q; standardize=false, spectral=:lag_window)
        nc_nostd = nowcast(gdfm_nostd, X_nan, 0)
        @test all(isfinite, nc_nostd.nowcast) && all(>(0.0), nc_nostd.se)

        nc_1row = nowcast(gdfm_clean, X_nan[end:end, :], 0)
        @test size(nc_1row.panel_imputed) == (1, N) && all(isfinite, nc_1row.nowcast)
        X_allnan_tail = copy(X_nan)
        X_allnan_tail[end, :] .= NaN
        nc_allnan = nowcast(gdfm_clean, X_allnan_tail, 0; n_lags=2)
        @test all(isfinite, nc_allnan.nowcast) && all(isfinite, nc_allnan.panel_imputed)

        buf = IOBuffer()
        show(buf, nc)
        @test occursin("GDFM Ragged-Edge Nowcast", String(take!(buf)))
        report(IOBuffer(), nc)
        vals = ntuple(i -> getfield(nc, fieldnames(GDFMNowcastResult)[i]), fieldcount(GDFMNowcastResult))
        @test GDFMNowcastResult{Float64}(vals...).nowcast == nc.nowcast
        @test MacroEconometricModels._generic_construct(GDFMNowcastResult, Any[vals...]) isa GDFMNowcastResult{Float64}

        gdfm32 = estimate_gdfm(Float32.(X_nan), q; allow_missing=true, n_lags_proj=2)
        @test gdfm32 isa GeneralizedDynamicFactorModel{Float32} && size(gdfm32.Z) == (N * 3, q)
        nc32 = nowcast(gdfm32, Float32.(X_nan), 0)
        @test nc32 isa GDFMNowcastResult{Float32}
        @test eltype(nc32.nowcast) === Float32 && eltype(nc32.se) === Float32 && eltype(nc32.panel_imputed) === Float32
        vals32 = ntuple(i -> getfield(nc32, fieldnames(GDFMNowcastResult)[i]), fieldcount(GDFMNowcastResult))
        @test MacroEconometricModels._generic_construct(GDFMNowcastResult, Any[vals32...]) isa GDFMNowcastResult{Float32}

        X_bad_inf = copy(X_nan); X_bad_inf[2, 2] = -Inf
        @test_throws ArgumentError nowcast(gdfm_clean, X_bad_inf, 0)
        @test_throws ArgumentError nowcast(gdfm_clean, X_nan[:, 1:(N - 1)], 0)
        @test_throws ArgumentError nowcast(gdfm_clean, zeros(0, N), 0)
        @test_throws ArgumentError nowcast(gdfm_clean, X_nan, 0; n_lags=-1)
    end

    @testset "EMP-107: GDFM(standardize=false) mean restoration & shift equivariance" begin
        rng = Xoshiro(107)
        X0 = dgp_dynamic_factors(rng; A=[0.7 0.1; 0.05 0.65], N=15, T=180, idio_sd=0.3).X
        shift = 100.0
        X100 = X0 .+ shift

        m0 = estimate_gdfm(X0, 2; standardize=false)
        m100 = estimate_gdfm(X100, 2; standardize=false)

        for meth in (:ar, :one_sided, :spectral)
            fc0 = forecast(m0, 6; method=meth, ci_method=:theoretical)
            fc100 = forecast(m100, 6; method=meth, ci_method=:theoretical)
            @test isapprox(fc100.observables, fc0.observables .+ shift; atol=1e-4)
            @test isapprox(mean(fc100.observables), shift; atol=2.0)
            @test isapprox(fc100.observables_se, fc0.observables_se; atol=1e-4)
        end
        fc100_none = forecast(m100, 4; method=:ar, ci_method=:none)
        @test isapprox(mean(fc100_none.observables), shift; atol=2.0)
        fc100_boot = forecast(m100, 4; method=:one_sided, ci_method=:bootstrap, n_boot=25, seed=107)
        @test isapprox(mean(fc100_boot.observables), shift; atol=2.0)
        @test all(fc100_boot.observables_lower .<= fc100_boot.observables_upper)

        X0_rag = copy(X0); X0_rag[end, 1:5] .= NaN
        X100_rag = copy(X100); X100_rag[end, 1:5] .= NaN
        nc0 = nowcast(m0, X0_rag, 0; n_lags=2)
        nc100 = nowcast(m100, X100_rag, 0; n_lags=2)
        @test isapprox(nc100.nowcast, nc0.nowcast .+ shift; atol=1e-4)
        @test isapprox(mean(nc100.nowcast[1:5]), shift; atol=2.0)
        @test isapprox(nc100.se, nc0.se; atol=1e-4)
        @test isapprox(mean(nc100.panel_imputed[end, 1:5]), shift; atol=2.0)
    end
end
