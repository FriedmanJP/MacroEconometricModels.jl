# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

@testset "FAVAR — Two-Step Estimation, Structural Analysis & Panel Mapping" begin

    function make_favar_data(; T_obs=200, N=30, r_true=3, n_key=2, seed=42)
        rng = Random.Xoshiro(seed)
        A = r_true == 2 ? [0.7 0.1; 0.05 0.6] :
            r_true == 3 ? [0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5] :
            0.5 * Matrix{Float64}(I, r_true, r_true)
        d = dgp_dynamic_factors(rng; A=A, N=N, T=T_obs, idio_sd=0.3)
        return d.X, n_key
    end

    @testset "FAVARModel construction, accessors, to_var & display" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        @test favar isa FAVARModel{Float64}
        @test favar.n_factors == 2 && favar.n_key == 2 && favar.p == 2
        @test size(favar.Y, 2) == 4 && size(favar.B) == (9, 4)
        @test size(favar.U, 2) == 4 && size(favar.Sigma) == (4, 4)
        @test length(favar.varnames) == 4 && favar.varnames[1:2] == ["F1", "F2"]
        @test size(favar.X_panel) == (200, 30) && length(favar.panel_varnames) == 30
        @test favar.Y_key_indices == [1, 2]
        @test size(favar.factors) == (200, 2) && size(favar.loadings) == (30, 2)
        @test favar.factor_model isa FactorModel{Float64}
        @test isfinite(favar.aic) && isfinite(favar.bic) && isfinite(favar.loglik)

        k_ic = ncoefs(favar) * nvars(favar)
        n_ic = effective_nobs(favar)
        @test favar.aic ≈ logdet(favar.Sigma) + 2 * k_ic / n_ic
        @test favar.bic ≈ logdet(favar.Sigma) + k_ic * log(n_ic) / n_ic
        @test favar.loglik ≈ -((n_ic * nvars(favar)) / 2) * (1 + log(2pi)) - (n_ic / 2) * logdet(favar.Sigma)

        # Accessors
        f3 = estimate_favar(X, [1, 2], 3, 1)
        @test nvars(f3) == 5 && nlags(f3) == 1 && ncoefs(f3) == 6 && effective_nobs(f3) == 199
        @test length(varnames(f3)) == 5 && varnames(f3)[1] == "F1" && varnames(f3)[4] == "X1"

        # to_var() conversion
        vm = to_var(favar)
        @test vm isa VARModel{Float64}
        @test nvars(vm) == nvars(favar) && nlags(vm) == nlags(favar)
        @test size(vm.B) == size(favar.B) && vm.varnames == favar.varnames
        @test vm.aic == favar.aic && vm.bic == favar.bic

        # Display
        io = IOBuffer()
        show(io, favar)
        output = String(take!(io))
        @test length(output) > 100 && occursin("FAVAR", output) && occursin("Factors", output)
        @test occursin("Key variables", output) && occursin("Variance Explained", output)
    end

    @testset "Two-step dispatches, double-counting removal & validation" begin
        X, _ = make_favar_data(T_obs=200, N=30, r_true=3)
        favar = estimate_favar(X, [1, 5], 3, 2)
        @test favar.n_factors == 3 && favar.n_key == 2 && nvars(favar) == 5
        @test size(favar.factors) == (200, 3) && size(favar.loadings) == (30, 3)
        @test size(favar.B) == (11, 5) && effective_nobs(favar) == 198

        # Matrix Y_key dispatch
        f_mat = estimate_favar(X, X[:, [1, 5]], 2, 2)
        @test f_mat isa FAVARModel{Float64} && f_mat.n_factors == 2 && f_mat.n_key == 2
        @test f_mat.Y_key_indices == [1, 5]

        # Column indices dispatch
        f_idx = estimate_favar(X, [3, 10, 20], 2, 1)
        @test f_idx.Y_key_indices == [3, 10, 20] && f_idx.n_key == 3 && nvars(f_idx) == 5

        # Panel varnames keyword
        X20, _ = make_favar_data(N=20)
        pvn = ["macro_$i" for i in 1:20]
        f_vn = estimate_favar(X20, [1, 2], 2, 1; panel_varnames=pvn)
        @test f_vn.panel_varnames == pvn && f_vn.varnames[3:4] == ["macro_1", "macro_2"]

        # Double-counting removal: slow factors roughly orthogonal to Y_key
        f_dc = estimate_favar(X, [1, 2], 2, 2)
        Y_key = X[:, [1, 2]]
        for j in 1:f_dc.n_factors, k in 1:size(Y_key, 2)
            @test abs(cor(f_dc.factors[:, j], Y_key[:, k])) < 0.3
        end

        # Float fallback (Integer matrix)
        rng = Xoshiro(7102)
        X_int = round.(Int, randn(rng, 100, 20) * 10)
        @test estimate_favar(X_int, X_int[:, [1, 2]], 2, 1) isa FAVARModel{Float64}

        # Validation errors
        rng = Xoshiro(7104)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 31, 1)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 198)
        @test_throws ArgumentError estimate_favar(X, [1, 31], 2, 1)
        @test_throws ArgumentError estimate_favar(X, [0, 1], 2, 1)
        @test_throws ArgumentError estimate_favar(randn(rng, 100, 30), randn(rng, 50, 2), 2, 1)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 1; panel_varnames=["a", "b"])
        @test_throws ArgumentError estimate_favar(X, [1, 2], 0, 1)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 0)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 1; method=:invalid_method)

        rng = Xoshiro(7103)
        X_nan = randn(rng, 100, 20); X_nan[5, 3] = NaN
        @test_throws DataValidationError estimate_favar(X_nan, [1, 2], 2, 1)
        X_ok = randn(rng, 100, 20)
        Y_key_inf = copy(X_ok[:, [1, 2]]); Y_key_inf[1, 1] = Inf
        @test_throws DataValidationError estimate_favar(X_ok, Y_key_inf, 2, 1)
    end

    @testset "Structural analysis delegation (IRF, FEVD, HD, Forecast)" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        irf_result = irf(favar, 10)
        @test irf_result isa ImpulseResponse{Float64} && irf_result.horizon == 10
        @test size(irf_result.values) == (10, 4, 4)
        @test length(irf_result.variables) == 4 && length(irf_result.shocks) == 4

        irf_ci = irf(favar, 10; ci_method=:bootstrap, n_boot=50)
        @test irf_ci.ci_type == :bootstrap
        @test size(irf_ci.ci_lower) == (10, 4, 4) && size(irf_ci.ci_upper) == (10, 4, 4)
        @test sum(irf_ci.ci_lower .<= irf_ci.values) > 0.5 * length(irf_ci.values)

        fevd_result = fevd(favar, 10)
        @test fevd_result isa FEVD{Float64} && size(fevd_result.decomposition) == (4, 4, 10)
        for h in 1:10, v in 1:4
            @test isapprox(sum(fevd_result.proportions[v, :, h]), 1.0; atol=1e-10)
        end

        @test historical_decomposition(favar) isa HistoricalDecomposition
        @test historical_decomposition(favar, 50) isa HistoricalDecomposition

        fc = forecast(favar, 10; ci_method=:none)
        @test fc isa VARForecast{Float64} && fc.horizon == 10 && size(fc.forecast) == (10, 4) && fc.ci_method == :none

        fc_b = forecast(favar, 5; ci_method=:bootstrap, n_boot=20, conf_level=0.90)
        @test fc_b.ci_method == :bootstrap && fc_b.conf_level == 0.90
        @test size(fc_b.ci_lower) == (5, 4) && size(fc_b.ci_upper) == (5, 4)
    end

    @testset "Panel-wide IRF & Forecast mapping (direct Y-channel T099 #198, CI #524)" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        irf_aug = irf(favar, 10)
        panel_irf = irf(favar, irf_aug)

        @test panel_irf isa ImpulseResponse{Float64}
        @test size(panel_irf.values) == (10, 30, 4)
        @test length(panel_irf.variables) == 30 && panel_irf.variables == favar.panel_varnames

        # Key variable override & non-key loadings mapping
        r, n_key = favar.n_factors, favar.n_key
        key_set = Set(favar.Y_key_indices)
        for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
            var_idx = r + k_idx
            for h in 1:10, j in 1:4
                @test panel_irf.values[h, panel_idx, j] == irf_aug.values[h, var_idx, j]
            end
        end
        for i in 1:30
            i in key_set && continue
            for h in 1:10, j in 1:4
                expected = dot(favar.loadings[i, :], irf_aug.values[h, 1:r, j]) +
                           dot(favar.Lambda_y[i, :], irf_aug.values[h, (r+1):(r+n_key), j])
                @test isapprox(panel_irf.values[h, i, j], expected; atol=1e-10)
            end
        end

        # Direct Y-channel verification (T099 #198)
        rng = Random.Xoshiro(909)
        T_f, N_f, r_true = 300, 8, 2
        F = zeros(T_f, r_true)
        for t in 2:T_f
            F[t, :] = 0.6 .* F[t-1, :] .+ randn(rng, r_true)
        end
        Yk = zeros(T_f)
        for t in 2:T_f
            Yk[t] = 0.5 * Yk[t-1] + randn(rng)
        end
        Lf = randn(rng, N_f - 1, r_true)
        ly = zeros(N_f - 1); ly[1] = 3.0
        X_ch = hcat(F * Lf' .+ Yk * ly' .+ 0.1 .* randn(rng, T_f, N_f - 1), Yk)
        f_ch = estimate_favar(X_ch, [N_f], r_true, 2)
        @test size(f_ch.Lambda_y) == (N_f, 1) && maximum(abs.(f_ch.Lambda_y)) > 1e-3
        ir_ch = irf(f_ch, 8)
        pan_ch = irf(f_ch, ir_ch)
        nonkey = setdiff(1:N_f, f_ch.Y_key_indices)
        for h in 1:8
            fj = ir_ch.values[h, 1:r_true, r_true+1]
            yj = ir_ch.values[h, (r_true+1):(r_true+1), r_true+1]
            @test pan_ch.values[h, nonkey, r_true+1] ≈ (f_ch.loadings * fj .+ f_ch.Lambda_y * yj)[nonkey] atol=1e-8
        end
        fj0 = ir_ch.values[1, 1:r_true, r_true+1]
        yj0 = ir_ch.values[1, (r_true+1):(r_true+1), r_true+1]
        @test !isapprox((f_ch.loadings * fj0)[1], (f_ch.loadings * fj0 .+ f_ch.Lambda_y * yj0)[1]; atol=1e-6)

        # Panel IRF & forecast with bootstrap CI + non-inverted CI check (#524)
        irf_ci = irf(favar, 10; ci_method=:bootstrap, n_boot=20)
        panel_ci = irf(favar, irf_ci)
        @test panel_ci.ci_type == :bootstrap && size(panel_ci.ci_lower) == (10, 30, 4) && size(panel_ci.ci_upper) == (10, 30, 4)

        fc_none = forecast(favar, 5; ci_method=:none)
        panel_fc = forecast(favar, fc_none)
        @test panel_fc isa VARForecast{Float64} && size(panel_fc.forecast) == (5, 30)
        @test panel_fc.varnames == favar.panel_varnames
        for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
            for step in 1:5
                @test panel_fc.forecast[step, panel_idx] == fc_none.forecast[step, r + k_idx]
            end
        end
        panel_fc_b = forecast(favar, forecast(favar, 5; ci_method=:bootstrap, n_boot=20))
        @test size(panel_fc_b.ci_lower) == (5, 30) && size(panel_fc_b.ci_upper) == (5, 30)

        X15, _ = make_favar_data(N=15, T_obs=120)
        f15 = estimate_favar(X15, [1, 5], 2, 1)
        p15 = irf(f15, irf(f15, 8; ci_method=:bootstrap, n_boot=30, seed=7))
        @test all(p15.ci_lower .<= p15.ci_upper)
        pfc15 = forecast(f15, forecast(f15, 4; ci_method=:bootstrap, n_boot=30))
        @test all(pfc15.ci_lower .<= pfc15.ci_upper)
    end

    @testset "Edge cases (single/many factors, single/multiple lags)" begin
        X20, _ = make_favar_data(N=20)
        f1 = estimate_favar(X20, [1], 1, 1)
        @test f1.n_factors == 1 && f1.n_key == 1 && nvars(f1) == 2
        @test size(irf(f1, 5).values) == (5, 2, 2)

        X50, _ = make_favar_data(T_obs=200, N=50)
        f10 = estimate_favar(X50, [1], 10, 1)
        @test f10.n_factors == 10 && nvars(f10) == 11

        X, _ = make_favar_data()
        @test nlags(estimate_favar(X, [1, 2], 2, 1)) == 1 && effective_nobs(estimate_favar(X, [1, 2], 2, 1)) == 199
        @test nlags(estimate_favar(X, [1, 2], 2, 4)) == 4 && effective_nobs(estimate_favar(X, [1, 2], 2, 4)) == 196
    end
end
