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

@testset "Generalized Dynamic Factor Model — Estimation & Spectral Properties" begin

    @testset "Basic GDFM Estimation" begin
        rng = Random.Xoshiro(12345)
        T_obs, N, q = 200, 20, 2
        X = dgp_dynamic_factors(rng; N=N, T=T_obs, idio_sd=0.3).X
        model = estimate_gdfm(X, q)

        @test model isa GeneralizedDynamicFactorModel{Float64}
        @test size(model.X) == (T_obs, N)
        @test size(model.factors) == (T_obs, q)
        @test size(model.common_component) == (T_obs, N)
        @test size(model.idiosyncratic) == (T_obs, N)
        @test model.q == q
        @test length(model.frequencies) > 0
        @test length(model.variance_explained) == q
        @test maximum(abs.((model.common_component + model.idiosyncratic) - X)) < 1e-10
    end

    @testset "Common component via Forni projector (T096 #195)" begin
        rng = Random.Xoshiro(1959)
        T_obs, N = 120, 6
        Lambda = randn(rng, N, 2)
        d = dgp_dynamic_factors(rng; Lambda=Lambda, N=N, T=T_obs, idio_sd=0.1)
        common_true = d.F * d.Lambda'
        X = d.X

        m_full = estimate_gdfm(X, N; standardize=false, spectral=:lag_window)
        @test maximum(abs.(m_full.common_component - X)) < 1e-6

        m2 = estimate_gdfm(X, 2; standardize=false, spectral=:lag_window)
        @test all(var(m2.common_component[:, i]) <= 1.1 * var(X[:, i]) + 1e-8 for i in 1:N)
        @test mean([abs(cor(m2.common_component[:, i], common_true[:, i])) for i in 1:N]) > 0.9
    end

    @testset "Kernels, Standardization & Bandwidth Options" begin
        rng = Random.Xoshiro(23456)
        X = randn(rng, 150, 15)
        for kernel in [:bartlett, :parzen, :tukey]
            model = estimate_gdfm(X, 2; kernel=kernel)
            @test model isa GeneralizedDynamicFactorModel
            @test model.kernel == kernel
        end

        rng = Random.Xoshiro(34567)
        T_obs, N, q = 100, 10, 1
        X_sc = randn(rng, T_obs, N)
        X_sc[:, 1] .*= 100
        X_sc[:, 2] .*= 0.01
        model_std = estimate_gdfm(X_sc, q; standardize=true)
        model_nostd = estimate_gdfm(X_sc, q; standardize=false)
        @test model_std.standardized == true && model_nostd.standardized == false
        @test size(model_std.factors) == (T_obs, q) && size(model_nostd.factors) == (T_obs, q)

        rng = Random.Xoshiro(45678)
        X_bw = randn(rng, 120, 12)
        @test estimate_gdfm(X_bw, 1; bandwidth=0).bandwidth > 0
        @test estimate_gdfm(X_bw, 1; bandwidth=5).bandwidth == 5
    end

    @testset "Factor Recovery & Dynamic Structure" begin
        rng = Random.Xoshiro(56789)
        X1 = dgp_dynamic_factors(rng; A=reshape([0.5], 1, 1), N=30, T=300, idio_sd=0.2).X
        m1 = estimate_gdfm(X1, 1)
        @test var(vec(m1.common_component)) / var(vec(X1)) > 0.5

        rng = Random.Xoshiro(67890)
        A3 = [0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5]
        X3 = dgp_dynamic_factors(rng; A=A3, N=40, T=400, idio_sd=0.25).X
        m3 = estimate_gdfm(X3, 3)
        @test length(m3.variance_explained) == 3 && all(m3.variance_explained .> 0)
        @test mean(r2(m3)) > 0.3

        rng = Random.Xoshiro(78901)
        X_dyn = dgp_dynamic_factors(rng; A=[0.7 0.0; 0.0 0.7], N=25, T=300, idio_sd=0.3).X
        m_dyn = estimate_gdfm(X_dyn, 2)
        @test size(m_dyn.loadings_spectral, 3) > 1
        @test any(!iszero, m_dyn.loadings_spectral)
    end

    @testset "Spectral Density Properties & Eigenvalue Ordering" begin
        rng = Random.Xoshiro(89012)
        model = estimate_gdfm(randn(rng, 128, 16), 2)
        n_freq = length(model.frequencies)
        @test model.frequencies[1] >= 0
        @test model.frequencies[end] <= π + 1e-10
        for j in 1:n_freq
            S_j = model.spectral_density_X[:, :, j]
            @test norm(S_j - S_j') < 1e-10
        end
        @test all(model.eigenvalues_spectral .>= -1e-10)

        rng = Random.Xoshiro(90123)
        m_ord = estimate_gdfm(randn(rng, 100, 15), 3)
        for j in 1:length(m_ord.frequencies)
            @test issorted(m_ord.eigenvalues_spectral[:, j], rev=true)
        end
    end

    @testset "StatsAPI, Display, Utilities & R² Consistency" begin
        rng = Random.Xoshiro(7080)
        T_obs, N, q = 150, 15, 2
        X = randn(rng, T_obs, N)
        model = estimate_gdfm(X, q)

        @test predict(model) == model.common_component
        @test residuals(model) == model.idiosyncratic
        @test size(predict(model)) == (T_obs, N)
        @test size(residuals(model)) == (T_obs, N)
        @test norm(model.X - (model.common_component + model.idiosyncratic)) < 1e-10
        @test nobs(model) == T_obs
        @test dof(model) > 0

        r2_vals = r2(model)
        @test length(r2_vals) == N && all(isfinite, r2_vals)
        @test all(0 .<= r2_vals .<= 1.0 + 0.01)

        cvs = common_variance_share(model)
        @test length(cvs) == N && all(0 .<= cvs .<= 1.0 + 0.01)

        spd = spectral_eigenvalue_plot_data(model)
        @test haskey(spd, :frequencies) && haskey(spd, :eigenvalues)
        @test spd.frequencies == model.frequencies
        @test spd.eigenvalues == model.eigenvalues_spectral

        io = IOBuffer()
        show(io, model)
        s = String(take!(io))
        @test occursin("Generalized Dynamic Factor Model", s)
        @test occursin("q=2", s)

        # Strong vs weak factor structure R² & common variance share
        rng = Random.Xoshiro(23456)
        d = dgp_dynamic_factors(rng; N=12, T=150, idio_sd=0.1)
        X_weak = 0.1 * (d.F * d.Lambda') + randn(rng, 150, 12)
        m_strong = estimate_gdfm(d.X, 2)
        m_weak = estimate_gdfm(X_weak, 2)
        @test mean(r2(m_strong)) > mean(r2(m_weak))

        shares_s = common_variance_share(m_strong)
        @test length(shares_s) == 12 && all(shares_s .>= 0) && all(shares_s .<= 1.1)
        @test mean(shares_s) > 0.5
    end

    @testset "Edge Cases, Dimensions & Integer Input" begin
        rng = Random.Xoshiro(89012)
        m1 = estimate_gdfm(randn(rng, 100, 15), 1)
        @test m1.q == 1 && size(m1.factors, 2) == 1 && length(m1.variance_explained) == 1

        rng = Random.Xoshiro(90123)
        m_many = estimate_gdfm(randn(rng, 100, 10), 8)
        @test m_many.q == 8 && size(m_many.factors, 2) == 8 && mean(r2(m_many)) > 0.3

        rng = Random.Xoshiro(12345)
        m_short = estimate_gdfm(randn(rng, 50, 10), 2)
        @test size(m_short.factors) == (50, 2) && all(isfinite, m_short.common_component)
        @test m_short.idiosyncratic == m_short.X .- m_short.common_component

        rng = Random.Xoshiro(23456)
        m_wide = estimate_gdfm(randn(rng, 25, 50), 2)
        @test size(m_wide.X) == (25, 50) && size(m_wide.factors) == (25, 2)

        rng = Random.Xoshiro(34567)
        @test size(estimate_gdfm(randn(rng, 256, 20), 3).factors) == (256, 3)

        # Reproducibility
        rng = Random.Xoshiro(56789)
        X_rep = randn(rng, 100, 10)
        ma = estimate_gdfm(X_rep, 2; bandwidth=5, kernel=:bartlett)
        mb = estimate_gdfm(X_rep, 2; bandwidth=5, kernel=:bartlett)
        @test ma.factors ≈ mb.factors && ma.common_component ≈ mb.common_component

        # Integer input promotion
        rng = Random.Xoshiro(67890)
        m_int = estimate_gdfm(rand(rng, 1:10, 100, 10), 2)
        @test m_int isa GeneralizedDynamicFactorModel{Float64}
        @test all(isfinite, m_int.common_component)
        @test m_int.idiosyncratic == m_int.X .- m_int.common_component
    end

    @testset "Numerical Stability & Input Validation" begin
        rng = Random.Xoshiro(45678)
        X_nc = randn(rng, 100, 10)
        X_nc[:, 2] = X_nc[:, 1] + 1e-8 * randn(rng, 100)
        m_nc = estimate_gdfm(X_nc, 2)
        @test all(isfinite, m_nc.common_component) && all(isfinite, m_nc.factors)
        @test m_nc.idiosyncratic == m_nc.X .- m_nc.common_component

        rng = Random.Xoshiro(56789)
        for scale in (1e6, 1e-6)
            m_sc = estimate_gdfm(scale * randn(rng, 100, 10), 2; standardize=true)
            @test all(isfinite, m_sc.common_component)
            @test m_sc.idiosyncratic == m_sc.X .- m_sc.common_component
        end

        rng = Random.Xoshiro(67890)
        X_mix = randn(rng, 100, 10)
        X_mix[:, 1] .*= 1e6
        X_mix[:, end] .*= 1e-6
        m_mix = estimate_gdfm(X_mix, 2; standardize=true)
        @test all(isfinite, m_mix.common_component) && all(isfinite, r2(m_mix))
        @test all(0 .<= r2(m_mix) .<= 1)

        rng = Random.Xoshiro(78901)
        X_const = randn(rng, 100, 10)
        X_const[:, 3] .= 5.0
        m_const = estimate_gdfm(X_const, 2; standardize=true)
        @test all(isfinite, m_const.common_component)
        @test m_const.idiosyncratic == m_const.X .- m_const.common_component

        rng = Random.Xoshiro(89012)
        X_val = randn(rng, 100, 10)
        @test_throws ArgumentError estimate_gdfm(X_val, 0)
        @test_throws ArgumentError estimate_gdfm(X_val, 11)
        @test_throws ArgumentError estimate_gdfm(X_val, 2; kernel=:invalid)
        @test_throws ArgumentError estimate_gdfm(X_val, 3; r=2)
    end

    @testset "Asymptotic Behavior (Sample Size & Panel Width)" begin
        rng = Random.Xoshiro(78901)
        N, q = 20, 2
        Lambda = randn(rng, N, q)
        r2_values = Float64[]
        for T_obs in (100, 400)
            X = dgp_dynamic_factors(rng; Lambda=Lambda, N=N, T=T_obs, idio_sd=0.3).X
            push!(r2_values, mean(r2(estimate_gdfm(X, q))))
        end
        @test r2_values[end] > 0.3

        rng = Random.Xoshiro(89012)
        ve_list = Float64[]
        for N_w in (10, 25)
            X = dgp_dynamic_factors(rng; N=N_w, T=200, idio_sd=0.3).X
            push!(ve_list, sum(estimate_gdfm(X, 2).variance_explained))
        end
        @test all(ve_list .> 0.2)
    end

    @testset "TimeSeriesData varnames, NaN validation & serialization" begin
        rng = Random.Xoshiro(42)
        T_obs, N, q = 80, 8, 2
        X = randn(rng, T_obs, N)
        names = ["x$i" for i in 1:N]
        ts = TimeSeriesData(X; varnames=names)
        m = estimate_gdfm(ts, q)
        @test m.varnames == names && length(m.varnames) == N

        Xnan = copy(X)
        Xnan[3, 2] = NaN
        err = try
            estimate_gdfm(Xnan, q)
            error("expected DataValidationError")
        catch e
            e
        end
        @test err isa DataValidationError
        @test occursin("NaN", err.msg) || occursin("Inf", err.msg)

        m2 = MacroEconometricModels._reconstruct_from_container(
            MacroEconometricModels._build_container(m))
        @test m2.varnames == names && m2.q == m.q && m2.spectral === m.spectral
        @test size(m2.Z) == size(m.Z)
        @test m2.factors_onesided ≈ m.factors_onesided atol=1e-10
    end

    @testset "Lag-window Spectral Estimator, Full Rank, AR(1) & Lag-1 Inversion" begin
        rng = Random.Xoshiro(11)
        T_obs, N, q = 120, 15, 2
        d = dgp_dynamic_factors(rng; A=[0.5 0.0; 0.0 0.5], N=N, T=T_obs, idio_sd=0.3)
        common_true = d.F * d.Lambda'
        m = estimate_gdfm(d.X, q; spectral=:lag_window, standardize=false)
        @test m.spectral === :lag_window
        @test maximum(abs.((m.common_component + m.idiosyncratic) - d.X)) < 1e-8
        @test mean([abs(cor(m.common_component[:, i], common_true[:, i])) for i in 1:N]) > 0.7
        @test_throws ArgumentError estimate_gdfm(d.X, q; spectral=:smoothed_periodogram)

        # Lag-window spectrum has full rank
        rng = Random.Xoshiro(720)
        lw = estimate_gdfm(randn(rng, 300, 40), 2; spectral=:lag_window, bandwidth=20, standardize=false)
        S_lw = lw.spectral_density_X[:, :, max(1, div(size(lw.spectral_density_X, 3), 2))]
        @test count(>(1e-8) ∘ abs, eigvals(Hermitian(S_lw))) == 40

        # Closed-form AR(1) spectrum check
        rng = Random.Xoshiro(721)
        T_ar, M_ar, φ, σ2 = 2000, 25, 0.5, 1.0
        y = zeros(T_ar)
        y[1] = sqrt(σ2 / (1 - φ^2)) * randn(rng)
        for t in 2:T_ar
            y[t] = φ * y[t - 1] + sqrt(σ2) * randn(rng)
        end
        θ, S = MacroEconometricModels._estimate_spectral_density_lagwindow(reshape(y, :, 1), M_ar, :bartlett)
        fhat = real.(S[1, 1, :])
        fth = [σ2 / (2π * abs2(1 - φ * cis(-θh))) for θh in θ]
        @test sqrt(mean(abs2, fhat .- fth)) / sqrt(mean(abs2, fth)) < 0.15

        # Spectrum inverts to asymmetric lag-1 covariance (not even part)
        rng = Random.Xoshiro(72101)
        T_as, N_as = 2000, 16
        u = randn(rng, T_as)
        X_as = zeros(T_as, N_as)
        X_as[1, 1:8] .= u[1]
        for t in 2:T_as
            X_as[t, 1:8] .= u[t]
            X_as[t, 9:16] .= u[t - 1]
        end
        X_as .+= 0.05 .* randn(rng, T_as, N_as)
        m_as = estimate_gdfm(X_as, 1; standardize=false, spectral=:lag_window)
        Γ1 = MacroEconometricModels._gamma_from_spectrum(m_as.spectral_density_X, m_as.frequencies, 1)
        Xc = X_as .- mean(X_as; dims=1)
        sample = (Xc[2:T_as, :]' * Xc[1:(T_as - 1), :]) / T_as
        @test size(Γ1) == (N_as, N_as)
        @test norm(Γ1 - transpose(Γ1)) > 0.2 * norm(Γ1)
        w = 1 - 1 / max(m_as.bandwidth, 1)
        @test Γ1 ≈ w .* sample rtol=0.08
        @test norm(Γ1 - w .* sample) < norm(Γ1 - w .* ((sample + sample') / 2))
    end
end
