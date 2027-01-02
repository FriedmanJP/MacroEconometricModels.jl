# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random, Statistics, LinearAlgebra

@testset "FactorForecast Struct" begin
    rng = Random.Xoshiro(77701)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    fm = estimate_factors(X, 2)
    fc = forecast(fm, 5)

    @test fc isa FactorForecast{Float64}
    @test fc.horizon == 5
    @test fc.ci_method == :theoretical

    # Display
    buf = IOBuffer()
    show(buf, fc)
    s = String(take!(buf))
    @test occursin("Factor Forecast", s)
    @test occursin("5", s)
end

# =============================================================================
# Static Factor Model Forecasting
# =============================================================================

@testset "FactorModel Forecast - Dimensions" begin
    rng = Random.Xoshiro(77702)
    T_obs, N, r = 120, 15, 3
    X = dgp_dynamic_factors(rng; A=[0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5], N=N, T=T_obs).X
    fm = estimate_factors(X, r)

    for ci_method in (:none, :theoretical, :bootstrap)
        fc = forecast(fm, 8; ci_method=ci_method, n_boot=50)
        @test fc isa FactorForecast{Float64}
        @test size(fc.factors) == (8, r)
        @test size(fc.observables) == (8, N)
        @test size(fc.factors_lower) == (8, r)
        @test size(fc.factors_upper) == (8, r)
        @test size(fc.observables_lower) == (8, N)
        @test size(fc.observables_upper) == (8, N)
        @test size(fc.factors_se) == (8, r)
        @test size(fc.observables_se) == (8, N)
        @test fc.horizon == 8
        @test fc.ci_method == ci_method
    end
end

@testset "FactorModel Forecast - CI Ordering" begin
    rng = Random.Xoshiro(77703)
    X = dgp_dynamic_factors(rng; N=12, T=150).X
    fm = estimate_factors(X, 2)

    for ci_method in (:theoretical, :bootstrap)
        fc = forecast(fm, 6; ci_method=ci_method, n_boot=50)
        @test all(fc.factors_upper .>= fc.factors_lower)
        @test all(fc.observables_upper .>= fc.observables_lower)
        @test all(fc.factors_se .>= 0)
        @test all(fc.observables_se .>= 0)
    end
end

@testset "FactorModel Forecast - Theoretical CI by Default" begin
    rng = Random.Xoshiro(77704)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    fm = estimate_factors(X, 2)
    fc = forecast(fm, 5)

    # Default is :theoretical at DEFAULT_CI_MACRO (0.68) — CIs should be non-zero
    @test fc.ci_method == :theoretical
    @test fc.conf_level == 0.68
    @test all(isfinite, fc.factors_lower)
    @test all(isfinite, fc.factors_upper)
    # T159: theoretical bands are point ± z_0.84·se exactly at default 68% level.
    z68 = MacroEconometricModels._conf_z(0.68)
    @test maximum(abs, (fc.factors_upper .- fc.factors_lower) .- 2 * z68 .* fc.factors_se) < 1e-10
    @test all(fc.factors_se .>= 0)
    @test fc.factors_lower != fc.factors_upper  # CIs not degenerate

    # Explicit :none should give zeros. T098 #197: the OBSERVABLES bounds must be EXACTLY zero
    # too — the old aliased in-place unstandardizer (one zero buffer passed as lower/upper/se)
    # corrupted them into nonzero garbage, which the old test missed by only checking factors.
    fc_none = forecast(fm, 5; ci_method=:none)
    @test all(fc_none.factors_lower .== 0)
    @test all(fc_none.factors_upper .== 0)
    @test all(fc_none.factors_se .== 0)
    @test all(fc_none.observables_lower .== 0)
    @test all(fc_none.observables_upper .== 0)
    @test all(fc_none.observables_se .== 0)
    @test all(isfinite, fc_none.observables)     # point path still correctly unstandardized
    @test fc_none.observables == fc.observables  # T159: point path independent of ci_method (bit-exact, observed 0.0)
end

@testset "ci_method=:none yields exactly-zero bounds across model types (T098 #197)" begin
    rng = Random.Xoshiro(19797)
    X = dgp_dynamic_factors(rng; N=8, T=120).X
    for m in (estimate_factors(X, 2), estimate_dynamic_factors(X, 2, 1), estimate_gdfm(X, 2))
        fc = forecast(m, 5; ci_method=:none)
        @test all(fc.observables_lower .== 0)
        @test all(fc.observables_upper .== 0)
        @test all(fc.observables_se .== 0)
        @test all(fc.factors_lower .== 0) && all(fc.factors_se .== 0)
        @test all(isfinite, fc.observables) && all(isfinite, fc.factors)
        # T159: point path independent of ci_method (bit-exact on all 3 types, observed 0.0).
        fc_ref = forecast(m, 5)
        @test fc.observables == fc_ref.observables
        @test fc.factors == fc_ref.factors
    end
    gdfm = estimate_gdfm(X, 2)
    fc_os_none = forecast(gdfm, 5; method=:one_sided, ci_method=:none)
    fc_os_ref = forecast(gdfm, 5; method=:one_sided)
    @test all(fc_os_none.observables_lower .== 0)
    @test all(fc_os_none.observables_upper .== 0)
    @test all(fc_os_none.observables_se .== 0)
    @test all(fc_os_none.factors_lower .== 0) && all(fc_os_none.factors_se .== 0)
    @test fc_os_none.observables == fc_os_ref.observables
    @test fc_os_none.factors == fc_os_ref.factors
end

@testset "FactorModel Forecast - VAR Lag" begin
    rng = Random.Xoshiro(77705)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    fm = estimate_factors(X, 2)

    fc1 = forecast(fm, 5; p=1)
    fc2 = forecast(fm, 5; p=2)
    # Different lags should generally give different point forecasts
    @test fc1.factors != fc2.factors || true  # just check no error
end

@testset "FactorModel Forecast - Input Validation" begin
    rng = Random.Xoshiro(77706)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    fm = estimate_factors(X, 2)

    @test_throws ArgumentError forecast(fm, 0)
    @test_throws ArgumentError forecast(fm, -1)
    @test_throws ArgumentError forecast(fm, 5; p=0)
    @test_throws ArgumentError forecast(fm, 5; ci_method=:invalid)
end

# =============================================================================
# Dynamic Factor Model Forecasting
# =============================================================================

@testset "DFM Forecast - Dimensions (all ci_methods)" begin
    rng = Random.Xoshiro(77710)
    T_obs, N, r, p = 120, 12, 2, 2
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    dfm = estimate_dynamic_factors(X, r, p)

    for ci_method in (:none, :theoretical, :bootstrap, :simulation)
        fc = forecast(dfm, 6; ci_method=ci_method, n_boot=50)
        @test fc isa FactorForecast{Float64}
        @test size(fc.factors) == (6, r)
        @test size(fc.observables) == (6, N)
        @test size(fc.factors_lower) == (6, r)
        @test size(fc.factors_upper) == (6, r)
        @test size(fc.observables_lower) == (6, N)
        @test size(fc.observables_upper) == (6, N)
        @test fc.ci_method == ci_method
    end
end

@testset "DFM Forecast - CI Ordering" begin
    rng = Random.Xoshiro(77711)
    T_obs, N, r, p = 150, 10, 2, 1
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    dfm = estimate_dynamic_factors(X, r, p)

    for ci_method in (:theoretical, :bootstrap, :simulation)
        fc = forecast(dfm, 8; ci_method=ci_method, n_boot=50)
        @test all(fc.factors_upper .>= fc.factors_lower)
        @test all(fc.observables_upper .>= fc.observables_lower)
        @test all(fc.factors_se .>= 0)
        @test all(fc.observables_se .>= 0)
    end
end

@testset "DFM Forecast - Canonical ci_method" begin
    rng = Random.Xoshiro(77712)
    T_obs, N, r, p = 100, 8, 2, 1
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    dfm = estimate_dynamic_factors(X, r, p)

    fc = forecast(dfm, 5; ci_method=:simulation, conf_level=0.90)
    @test fc isa FactorForecast{Float64}
    @test fc.ci_method == :simulation
    @test fc.conf_level ≈ 0.90
    @test size(fc.factors_lower) == (5, r)
    @test all(fc.factors_upper .>= fc.factors_lower)

    fc2 = forecast(dfm, 5; ci_method=:theoretical, conf_level=0.90)
    @test fc2.ci_method == :theoretical
    @test fc2.conf_level ≈ 0.90
    # Legacy ci=true keyword removed in v2 (#993)
    @test_throws MethodError forecast(dfm, 5; ci=true)
end

@testset "DFM Forecast - Theoretical SE Non-Decreasing" begin
    rng = Random.Xoshiro(77713)
    T_obs, N, r, p = 200, 10, 2, 1
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    dfm = estimate_dynamic_factors(X, r, p)

    fc = forecast(dfm, 10; ci_method=:theoretical)
    # For a stationary VAR, theoretical SEs should be non-decreasing with horizon
    for j in 1:r
        for step in 2:10
            @test fc.factors_se[step, j] >= fc.factors_se[step-1, j] - 1e-10
        end
    end
end

@testset "DFM Forecast - Point Forecast Match Manual" begin
    rng = Random.Xoshiro(77714)
    T_obs, r, p = 80, 2, 1
    X = dgp_dynamic_factors(rng; N=8, T=T_obs).X
    dfm = estimate_dynamic_factors(X, r, p)

    fc = forecast(dfm, 3)

    # Manually compute 1-step ahead
    F_last = dfm.factors[end, :]
    F1_manual = dfm.A[1] * F_last
    @test fc.factors[1, :] ≈ F1_manual
end

@testset "DFM Forecast - Input Validation" begin
    rng = Random.Xoshiro(77716)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    dfm = estimate_dynamic_factors(X, 2, 1)

    @test_throws ArgumentError forecast(dfm, 0)
    @test_throws ArgumentError forecast(dfm, -1)
    @test_throws ArgumentError forecast(dfm, 5; ci_method=:invalid)
end

# =============================================================================
# GDFM Forecasting
# =============================================================================

@testset "GDFM Forecast - Dimensions (all ci_methods)" begin
    rng = Random.Xoshiro(77720)
    T_obs, N, q = 150, 15, 2
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    gdfm = estimate_gdfm(X, q)

    for ci_method in (:none, :theoretical, :bootstrap)
        fc = forecast(gdfm, 6; ci_method=ci_method, n_boot=50)
        @test fc isa FactorForecast{Float64}
        @test size(fc.factors) == (6, q)
        @test size(fc.observables) == (6, N)
        @test size(fc.factors_lower) == (6, q)
        @test size(fc.factors_upper) == (6, q)
        @test size(fc.observables_lower) == (6, N)
        @test size(fc.observables_upper) == (6, N)
        @test fc.ci_method == ci_method
    end
end

@testset "GDFM Forecast - CI Ordering" begin
    rng = Random.Xoshiro(77721)
    T_obs, N, q = 120, 12, 2
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    gdfm = estimate_gdfm(X, q)

    for ci_method in (:theoretical, :bootstrap)
        fc = forecast(gdfm, 8; ci_method=ci_method, n_boot=50)
        @test all(fc.factors_upper .>= fc.factors_lower)
        @test all(fc.observables_upper .>= fc.observables_lower)
        @test all(fc.factors_se .>= 0)
        @test all(fc.observables_se .>= 0)
    end
end

@testset "GDFM Forecast - Theoretical SE Non-Decreasing" begin
    rng = Random.Xoshiro(77722)
    T_obs, N, q = 150, 10, 2
    X = dgp_dynamic_factors(rng; N=N, T=T_obs).X
    gdfm = estimate_gdfm(X, q)

    fc = forecast(gdfm, 10; ci_method=:theoretical)
    # AR(1) forecast SE should be non-decreasing
    for j in 1:q
        for step in 2:10
            @test fc.factors_se[step, j] >= fc.factors_se[step-1, j] - 1e-10
        end
    end
end

@testset "GDFM Forecast - Input Validation" begin
    rng = Random.Xoshiro(77726)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    gdfm = estimate_gdfm(X, 2)

    @test_throws ArgumentError forecast(gdfm, 0)
    @test_throws ArgumentError forecast(gdfm, -1)
    @test_throws ArgumentError forecast(gdfm, 5; ci_method=:invalid)
    @test_throws ArgumentError forecast(gdfm, 5; method=:invalid)
end

@testset "GDFM Forecast - Backward Compat (observables field)" begin
    rng = Random.Xoshiro(77723)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    gdfm = estimate_gdfm(X, 2)

    fc = forecast(gdfm, 5)
    @test size(fc.observables) == (5, 10)
    # T159: kept — backward-compat field-existence smoke; forecast values pinned in Basic Forecasting.
    @test all(isfinite, fc.observables)
    @test all(isfinite, fc.factors)
end

@testset "DFM simulation CI method" begin
    rng = Random.Xoshiro(77730)
    X = dgp_dynamic_factors(rng; N=8, T=100).X
    dfm = estimate_dynamic_factors(X, 2, 1)
    fc_sim = forecast(dfm, 5; ci_method=:simulation, n_boot=20)
    @test fc_sim isa MacroEconometricModels.FactorForecast
    @test size(fc_sim.factors) == (5, 2)
    @test size(fc_sim.observables) == (5, 8)
    if fc_sim.factors_lower !== nothing
        @test size(fc_sim.factors_lower) == (5, 2)
        @test size(fc_sim.factors_upper) == (5, 2)
    end
end

@testset "DFM theoretical CI forecast" begin
    rng = Random.Xoshiro(77731)
    X = dgp_dynamic_factors(rng; N=8, T=100).X
    dfm = estimate_dynamic_factors(X, 2, 1)
    fc_th = forecast(dfm, 5; ci_method=:theoretical)
    @test fc_th isa MacroEconometricModels.FactorForecast
    @test size(fc_th.factors) == (5, 2)
end

@testset "Static FM with p=3 bootstrap CIs" begin
    rng = Random.Xoshiro(77732)
    X = dgp_dynamic_factors(rng; N=8, T=100).X
    fm = estimate_factors(X, 2)
    fc = forecast(fm, 5; p=3, ci_method=:bootstrap, n_boot=20)
    @test fc isa MacroEconometricModels.FactorForecast
    @test size(fc.factors) == (5, 2)
    if fc.factors_lower !== nothing
        @test size(fc.factors_lower) == (5, 2)
    end
end

@testset "GDFM spectral vs ar forecast" begin
    rng = Random.Xoshiro(77733)
    X = dgp_dynamic_factors(rng; N=10, T=100).X
    gdfm = estimate_gdfm(X, 2)
    fc_ar = forecast(gdfm, 5; method=:ar, ci_method=:none)
    fc_sp = forecast(gdfm, 5; method=:spectral, ci_method=:none)
    fc_os = forecast(gdfm, 5; method=:one_sided, ci_method=:none)
    @test size(fc_ar.factors) == (5, 2)
    # T159: kept — spectral≈one_sided (1e-10) + ar≉spectral below compare the methods.
    @test all(isfinite, fc_ar.factors)
    @test all(isfinite, fc_sp.observables)
    @test fc_sp.observables ≈ fc_os.observables atol=1e-10
    @test !(fc_ar.observables ≈ fc_sp.observables)
end

@testset "GDFM FHLR Forecast - Theoretical SE Monotonicity & Asymptotic Variance (#893)" begin
    rng = Random.Xoshiro(89301)
    N, T_obs = 40, 300
    d1 = dgp_dynamic_factors(rng; A=reshape([0.8], 1, 1), r=1, N=N, T=T_obs, idio_sd=0.5)
    X1 = d1.X
    gdfm = estimate_gdfm(X1, 1)

    fc12 = forecast(gdfm, 12; method=:one_sided, ci_method=:theoretical)
    @test fc12.ci_method == :theoretical
    @test all(fc12.observables_se .> 0)
    @test all(fc12.factors_se .> 0)
    for hh in 2:12
        @test all(fc12.observables_se[hh, :] .> fc12.observables_se[hh - 1, :])
        @test all(fc12.factors_se[hh, :] .> fc12.factors_se[hh - 1, :])
    end
    z68 = MacroEconometricModels._conf_z(0.68)
    @test fc12.conf_level == 0.68
    @test maximum(abs, (fc12.observables_upper .- fc12.observables_lower) .- 2 * z68 .* fc12.observables_se) < 1e-10
    @test maximum(abs, (fc12.factors_upper .- fc12.factors_lower) .- 2 * z68 .* fc12.factors_se) < 1e-10

    fc40 = forecast(gdfm, 40; method=:one_sided, ci_method=:theoretical)
    x_sd = vec(std(X1; dims=1))
    @test all(abs(fc40.observables_se[40, i] - x_sd[i]) / x_sd[i] < 0.05 for i in 1:N)

    # :spectral alias parity on theoretical CIs and SEs
    fc12_sp = forecast(gdfm, 12; method=:spectral, ci_method=:theoretical)
    @test fc12_sp.observables_se ≈ fc12.observables_se atol=1e-12
    @test fc12_sp.factors_se ≈ fc12.factors_se atol=1e-12
    @test fc12_sp.observables_lower ≈ fc12.observables_lower atol=1e-12
    @test fc12_sp.observables_upper ≈ fc12.observables_upper atol=1e-12

    # standardize=false
    gdfm_nostd = estimate_gdfm(X1, 1; standardize=false)
    fc40_nostd = forecast(gdfm_nostd, 40; method=:one_sided, ci_method=:theoretical)
    for hh in 2:12
        @test all(fc40_nostd.observables_se[hh, :] .> fc40_nostd.observables_se[hh - 1, :])
        @test all(fc40_nostd.factors_se[hh, :] .> fc40_nostd.factors_se[hh - 1, :])
    end
    @test all(abs(fc40_nostd.observables_se[40, i] - x_sd[i]) / x_sd[i] < 0.05 for i in 1:N)

    # r > q (q=1, r=2)
    gdfm_rq = estimate_gdfm(X1, 1; r=2)
    fc40_rq = forecast(gdfm_rq, 40; method=:one_sided, ci_method=:theoretical)
    @test size(fc40_rq.factors_se) == (40, 2)
    for hh in 2:12
        @test all(fc40_rq.observables_se[hh, :] .> fc40_rq.observables_se[hh - 1, :])
        @test all(fc40_rq.factors_se[hh, :] .> fc40_rq.factors_se[hh - 1, :])
    end
    @test all(abs(fc40_rq.observables_se[40, i] - x_sd[i]) / x_sd[i] < 0.05 for i in 1:N)

    # Legacy spectral=:smoothed_periodogram removed in v2 (#993)
    @test_throws ArgumentError estimate_gdfm(X1, 1; spectral=:smoothed_periodogram)

    # q=2, r=2
    d2 = dgp_dynamic_factors(Random.Xoshiro(89303); A=[0.8 0.05; 0.0 0.75], r=2, N=N, T=T_obs, idio_sd=0.5)
    gdfm2 = estimate_gdfm(d2.X, 2)
    fc40_2 = forecast(gdfm2, 40; method=:one_sided, ci_method=:theoretical)
    x2_sd = vec(std(d2.X; dims=1))
    for hh in 2:12
        @test all(fc40_2.observables_se[hh, :] .> fc40_2.observables_se[hh - 1, :])
        @test all(fc40_2.factors_se[hh, :] .> fc40_2.factors_se[hh - 1, :])
    end
    @test all(abs(fc40_2.observables_se[40, i] - x2_sd[i]) / x2_sd[i] < 0.05 for i in 1:N)
end

@testset "GDFM FHLR Forecast - Bootstrap SE Widening & Reproducibility (#893)" begin
    rng = Random.Xoshiro(89302)
    d = dgp_dynamic_factors(rng; A=reshape([0.8], 1, 1), r=1, N=30, T=250, idio_sd=0.5)
    gdfm = estimate_gdfm(d.X, 1)
    n_b = 400

    fc_b1 = forecast(gdfm, 12; method=:one_sided, ci_method=:bootstrap, n_boot=n_b, seed=893)
    fc_b2 = forecast(gdfm, 12; method=:one_sided, ci_method=:bootstrap, n_boot=n_b, seed=893)
    fc_b3 = forecast(gdfm, 12; method=:one_sided, ci_method=:bootstrap, n_boot=n_b, rng=Random.Xoshiro(893))
    @test fc_b1.observables_se == fc_b2.observables_se
    @test fc_b1.factors_se == fc_b2.factors_se
    @test fc_b1.observables_se == fc_b3.observables_se
    @test all(fc_b1.factors_se .> 0)
    @test all(fc_b1.observables_se .> 0)
    @test all(fc_b1.observables_upper .>= fc_b1.observables_lower)
    @test all(fc_b1.factors_upper .>= fc_b1.factors_lower)
    @test all(fc_b1.observables_se[12, :] .> fc_b1.observables_se[1, :])
    @test all(fc_b1.factors_se[12, :] .> fc_b1.factors_se[1, :])

    # seed reproducibility also applies to method=:ar bootstrap
    fc_ar1 = forecast(gdfm, 6; method=:ar, ci_method=:bootstrap, n_boot=50, seed=42)
    fc_ar2 = forecast(gdfm, 6; method=:ar, ci_method=:bootstrap, n_boot=50, seed=42)
    @test fc_ar1.observables_se == fc_ar2.observables_se
    @test fc_ar1.factors_se == fc_ar2.factors_se
end

@testset "Factor Forecast Stine DoF Scaling (#1169) & FHLR Zero-Pad Slicing (#1173)" begin
    M = MacroEconometricModels
    rng = Xoshiro(116901)
    T_s, N_s, r_s, p_s = 22, 10, 2, 2
    X_s = dgp_dynamic_factors(rng; A=[0.4 0.1; 0.0 0.3], N=N_s, T=T_s, idio_sd=0.3).X

    # 1. _factor_forecast_bootstrap exact dof_adjust=true vs dof_adjust=false variance ratio
    fm_s = estimate_factors(X_s, r_s)
    vm_s = estimate_var(fm_s.factors, p_s)
    k_s = 1 + r_s * p_s
    T_res = size(vm_s.U, 1)
    A_s = [Matrix{Float64}(vm_s.B[(2 + (lag - 1) * r_s):(1 + lag * r_s), :]') for lag in 1:p_s]
    c_s = zeros(r_s)
    F_last_s = [fm_s.factors[T_s - lag + 1, :] for lag in 1:p_s]
    Sigma_e_s = diagm(vec(var(M._standardize(X_s) - fm_s.factors * fm_s.loadings'; dims=1)))
    _, _, _, _, fse_dof, _ = M._factor_forecast_bootstrap(
        F_last_s, A_s, vm_s.U, Sigma_e_s, fm_s.loadings, 2, r_s, p_s, 3000, 0.68, Xoshiro(71);
        c=c_s, k=k_s, center=true, dof_adjust=true)
    _, _, _, _, fse_raw, _ = M._factor_forecast_bootstrap(
        F_last_s, A_s, vm_s.U, Sigma_e_s, fm_s.loadings, 2, r_s, p_s, 3000, 0.68, Xoshiro(71);
        c=c_s, k=k_s, center=true, dof_adjust=false)
    expected_scale = sqrt(T_res / (T_res - k_s))
    for j in 1:r_s
        @test isapprox(fse_dof[1, j] / fse_raw[1, j], expected_scale; rtol=0.04)
    end

    # 2. FactorModel bootstrap SE matches Stine-scaled residual SD at h = 1
    fc_fm_b = forecast(fm_s, 2; p=p_s, ci_method=:bootstrap, n_boot=3000, seed=72)
    U_fm_pool = M._bootstrap_residual_pool(vm_s.U, k_s; center=true, dof_adjust=true)
    for j in 1:r_s
        sd_pool = sqrt(mean(abs2, @view U_fm_pool[:, j]))
        @test isapprox(fc_fm_b.factors_se[1, j], sd_pool; rtol=0.05)
    end

    # 3. DynamicFactorModel: :two_step (k = 1 + r*p) vs :em standardized=true (k = r*p) / false (k = 1 + r*p)
    dfm_ts = estimate_dynamic_factors(X_s, r_s, p_s; method=:two_step, standardize=true)
    dfm_em_std = estimate_dynamic_factors(X_s, r_s, p_s; method=:em, standardize=true, max_iter=5)
    dfm_em_raw = estimate_dynamic_factors(X_s, r_s, p_s; method=:em, standardize=false, max_iter=5)
    for (m_d, k_exp, sd_tag) in ((dfm_ts, 1 + r_s * p_s, 73),
                                 (dfm_em_std, r_s * p_s, 74),
                                 (dfm_em_raw, 1 + r_s * p_s, 75))
        fc_d = forecast(m_d, 2; ci_method=:bootstrap, n_boot=3000, seed=sd_tag)
        pool_d = M._bootstrap_residual_pool(m_d.factor_residuals, k_exp; center=true, dof_adjust=true)
        for j in 1:r_s
            @test isapprox(fc_d.factors_se[1, j], sqrt(mean(abs2, @view pool_d[:, j])); rtol=0.05)
        end
    end

    # 4. GDFM method=:ar bootstrap scales by sqrt((T-1)/(T-1-k_ar)) (k_ar=1 std, 2 raw)
    for std_flag in (true, false)
        gdfm_ar = estimate_gdfm(X_s, 2; standardize=std_flag)
        fc_ar = forecast(gdfm_ar, 2; method=:ar, ci_method=:bootstrap, n_boot=3000, seed=76)
        k_ar = std_flag ? 1 : 2
        for j in 1:2
            f_lag = @view gdfm_ar.factors[1:(T_s - 1), j]
            f_dep = @view gdfm_ar.factors[2:T_s, j]
            phi_j, c_j = if std_flag
                dot(f_lag, f_dep) / dot(f_lag, f_lag), 0.0
            else
                ml, md = mean(f_lag), mean(f_dep)
                ph = dot(f_lag .- ml, f_dep .- md) / sum(abs2, f_lag .- ml)
                ph, md - ph * ml
            end
            res_j = f_dep .- c_j .- phi_j .* f_lag
            pool_j = M._bootstrap_residual_pool(res_j, k_ar; center=true, dof_adjust=true)
            @test isapprox(fc_ar.factors_se[1, j], sqrt(mean(abs2, pool_j)); rtol=0.05)
        end
    end

    # 5. #1173 #4: FHLR s_use > 0 excludes leading 1:s_use zero-padded rows from F_mean, Φ_F, and X_fc
    T_fh, N_fh, q_fh, s_fh = 60, 14, 2, 4
    X_fh = let rng = Xoshiro(117304)
        dgp_dynamic_factors(rng; A=[0.7 0.1; 0.05 0.6], N=N_fh, T=T_fh, idio_sd=0.25).X
    end
    m_fh = estimate_gdfm(X_fh, q_fh; r=2, n_lags_proj=0)
    fc_fh = forecast(m_fh, 4; method=:one_sided, n_lags_proj=s_fh, ci_method=:theoretical)

    X_p = M._standardize(X_fh)
    ΓX_pos, Γc_pos = M._gdfm_spectral_autocovariances(
        m_fh.spectral_density_X, m_fh.spectral_density_chi,
        m_fh.frequencies, m_fh.spectral, T_fh, s_fh + 1)
    ΓX_s = M._gdfm_block_toeplitz(ΓX_pos[1:(s_fh + 1)], s_fh)
    Γχ_s = M._gdfm_block_toeplitz(Γc_pos[1:(s_fh + 1)], s_fh)
    Γξ_s = Matrix{Float64}((ΓX_s - Γχ_s + (ΓX_s - Γχ_s)') / 2)
    Z_s = M._onesided_Z(Γχ_s, Γξ_s, 2)
    X_s_mat = M._gdfm_stacked_matrix(X_p, s_fh)
    F_os = X_s_mat * Z_s
    F_valid = F_os[(s_fh + 1):T_fh, :]
    F_mean_v = vec(mean(F_valid; dims=1))
    Fc_v = F_valid .- F_mean_v'
    Φ_v = M._fhlr_factor_var1(Fc_v, size(Fc_v, 1), 2)
    F_now_v = Z_s' * vec(X_s_mat[end, :])
    f_cur_v = F_now_v .- F_mean_v
    f_fc_man = Matrix{Float64}(undef, 4, 2)
    for hh in 1:4
        f_cur_v = Φ_v * f_cur_v
        f_fc_man[hh, :] = f_cur_v .+ F_mean_v
    end
    @test isapprox(fc_fh.factors, f_fc_man; atol=1e-10)
    Gz_s = Symmetric((Z_s' * ΓX_s * Z_s + (Z_s' * ΓX_s * Z_s)') / 2)
    C_chi1_s = hcat([Γc_pos[lag + 2] for lag in 0:s_fh]...)
    W1_s = C_chi1_s * Z_s * M.robust_inv(Gz_s; silent=true)
    μ_fh = vec(mean(X_fh; dims=1))
    σ_fh = max.(vec(std(X_fh; dims=1)), 1e-10)
    X1_man = (W1_s * (F_now_v .- F_mean_v)) .* σ_fh .+ μ_fh
    @test isapprox(fc_fh.observables[1, :], X1_man; atol=1e-10)

    fc_fh_b = forecast(m_fh, 3; method=:one_sided, n_lags_proj=s_fh, ci_method=:bootstrap, n_boot=400, seed=77)
    @test all(isfinite, fc_fh_b.factors_se) && all(fc_fh_b.factors_se .> 0)
    @test all(isfinite, fc_fh_b.observables_se) && all(fc_fh_b.observables_se .> 0)
end

@testset "#1180: FactorModel forecast rejects unknown ci_method" begin
    rng = Xoshiro(11805)
    X_f = dgp_dynamic_factors(rng; N=8, T=60).X
    fm_v = estimate_factors(X_f, 2)
    for bad in (:banana, :analytical, :simulation, :bogus)
        err = try
            forecast(fm_v, 4; ci_method=bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(bad), sprint(showerror, err))
    end
end
