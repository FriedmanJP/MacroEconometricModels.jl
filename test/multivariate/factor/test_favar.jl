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

if !@isdefined(FAST)
    const FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

@testset "FAVAR Tests" begin

    # =========================================================================
    # Shared test data generation
    # =========================================================================
    function make_favar_data(; T_obs=200, N=30, r_true=3, n_key=2, seed=42)
        rng = Random.Xoshiro(seed)
        # DGP-06 (#795): FAVAR DGP — VAR factors + loadings + idiosyncratic
        # noise via the shared simulator (was: iid factors). Returns only the
        # panel; call sites are unchanged.
        A = r_true == 2 ? [0.7 0.1; 0.05 0.6] :
            r_true == 3 ? [0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5] :
            0.5 * Matrix{Float64}(I, r_true, r_true)
        d = dgp_dynamic_factors(rng; A=A, N=N, T=T_obs, idio_sd=0.3)
        return d.X, n_key
    end

    # =========================================================================
    # Task 3: FAVARModel Type + Display + Accessors
    # =========================================================================

    @testset "FAVARModel construction and field access" begin
        X, n_key = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        @test favar isa FAVARModel{Float64}
        @test favar.n_factors == 2
        @test favar.n_key == 2
        @test favar.p == 2
        @test size(favar.Y, 2) == 4  # r + n_key
        @test size(favar.B, 1) == 1 + 4 * 2  # 1 + n * p
        @test size(favar.B, 2) == 4
        @test size(favar.U, 2) == 4
        @test size(favar.Sigma) == (4, 4)
        @test length(favar.varnames) == 4
        @test favar.varnames[1] == "F1"
        @test favar.varnames[2] == "F2"
        @test size(favar.X_panel) == (200, 30)
        @test length(favar.panel_varnames) == 30
        @test favar.Y_key_indices == [1, 2]
        @test size(favar.factors) == (200, 2)
        @test size(favar.loadings) == (30, 2)
        @test favar.factor_model isa FactorModel{Float64}
        @test isfinite(favar.aic)
        @test isfinite(favar.bic)
        @test isfinite(favar.loglik)
        # T159: concentrated per-observation IC identities (bit-exact, observed 0.0;
        # k = n·(1+n·p) = 36 params, n = Teff = 198).
        k_t159 = ncoefs(favar) * nvars(favar)
        n_t159 = effective_nobs(favar)
        @test favar.aic ≈ logdet(favar.Sigma) + 2 * k_t159 / n_t159
        @test favar.bic ≈ logdet(favar.Sigma) + k_t159 * log(n_t159) / n_t159
        # T159: Gaussian VAR loglik identity (observed diff 1e-13).
        @test favar.loglik ≈ -((n_t159 * nvars(favar)) / 2) * (1 + log(2pi)) -
                             (n_t159 / 2) * logdet(favar.Sigma)
    end

    @testset "FAVARModel accessors" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 3, 1)

        @test nvars(favar) == 5  # 3 factors + 2 key
        @test nlags(favar) == 1
        @test ncoefs(favar) == 1 + 5 * 1
        @test effective_nobs(favar) == 200 - 1
        @test length(varnames(favar)) == 5
        @test varnames(favar)[1] == "F1"
        @test varnames(favar)[4] == "X1"  # key variable name from panel_varnames
    end

    @testset "to_var() conversion" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)
        vm = to_var(favar)

        @test vm isa VARModel{Float64}
        @test nvars(vm) == nvars(favar)
        @test nlags(vm) == nlags(favar)
        @test size(vm.B) == size(favar.B)
        @test vm.varnames == favar.varnames
        @test isfinite(vm.aic)
        @test isfinite(vm.bic)
        # T159: to_var documents same-criteria-through-either-accessor (#522); bit-exact.
        @test vm.aic == favar.aic
        @test vm.bic == favar.bic
    end

    @testset "Display output" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        # FAVARModel display
        io = IOBuffer()
        show(io, favar)
        output = String(take!(io))
        @test length(output) > 100
        @test occursin("FAVAR", output)
        @test occursin("Factors", output)
        @test occursin("Key variables", output)
        @test occursin("Variance Explained", output)
    end

    @testset "BayesianFAVAR display" begin
        # Construct a BayesianFAVAR manually to test display
        rng = Xoshiro(7101)  # DGP-01: explicit rng (display-only data)
        T_obs = 50; r = 2; n_key = 1; n_var = 3; p = 1; k = 1 + n_var * p; n_draws = 10
        bfavar = BayesianFAVAR{Float64}(
            randn(rng, n_draws, k, n_var),        # B_draws
            randn(rng, n_draws, n_var, n_var),     # Sigma_draws
            randn(rng, n_draws, T_obs, r),         # factor_draws
            randn(rng, n_draws, 20, r),            # loadings_draws
            randn(rng, n_draws, 20, n_key),        # lambda_y_draws
            randn(rng, T_obs, 20),                 # X_panel
            ["X$i" for i in 1:20],            # panel_varnames
            [1],                              # Y_key_indices
            r,                                # n_factors
            n_key,                            # n_key
            n_var,                            # n
            p,                                # p
            randn(rng, T_obs, n_var),              # data
            ["F1", "F2", "Y1"]                # varnames
        )
        io = IOBuffer()
        show(io, bfavar)
        output = String(take!(io))
        @test length(output) > 100
        @test occursin("Bayesian FAVAR", output)
        @test occursin("Equation", output)
    end

    # =========================================================================
    # Task 4: Two-Step FAVAR Estimation
    # =========================================================================

    @testset "Two-step estimation dimensions" begin
        X, _ = make_favar_data(T_obs=200, N=30, r_true=3)
        favar = estimate_favar(X, [1, 5], 3, 2)

        @test favar.n_factors == 3
        @test favar.n_key == 2
        @test nvars(favar) == 5
        @test size(favar.factors) == (200, 3)
        @test size(favar.loadings) == (30, 3)
        @test size(favar.B, 1) == 1 + 5 * 2  # intercept + 5 vars * 2 lags
        @test size(favar.B, 2) == 5
        @test effective_nobs(favar) == 198
    end

    @testset "Matrix dispatch (Y_key as matrix)" begin
        X, _ = make_favar_data()
        Y_key = X[:, [1, 5]]
        favar = estimate_favar(X, Y_key, 2, 2)

        @test favar isa FAVARModel{Float64}
        @test favar.n_factors == 2
        @test favar.n_key == 2
        # Y_key_indices should be found by column matching
        @test favar.Y_key_indices == [1, 5]
    end

    @testset "Column indices dispatch" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [3, 10, 20], 2, 1)

        @test favar.Y_key_indices == [3, 10, 20]
        @test favar.n_key == 3
        @test nvars(favar) == 5  # 2 factors + 3 key
    end

    @testset "Panel varnames keyword" begin
        X, _ = make_favar_data(N=20)
        pvn = ["macro_$i" for i in 1:20]
        favar = estimate_favar(X, [1, 2], 2, 1; panel_varnames=pvn)

        @test favar.panel_varnames == pvn
        @test favar.varnames[3] == "macro_1"  # key var names from panel_varnames
        @test favar.varnames[4] == "macro_2"
    end

    @testset "Double-counting removal" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        # Slow-moving factors should be roughly orthogonal to Y_key
        Y_key = X[:, [1, 2]]
        F_tilde = favar.factors
        for j in 1:favar.n_factors
            for k in 1:size(Y_key, 2)
                corr = abs(cor(F_tilde[:, j], Y_key[:, k]))
                # After removing double-counting, correlation should be small
                @test corr < 0.3
            end
        end
    end

    @testset "Float fallback (Integer matrix)" begin
        rng = Xoshiro(7102)  # DGP-01: explicit rng
        X_int = round.(Int, randn(rng, 100, 20) * 10)
        Y_key_int = X_int[:, [1, 2]]
        favar = estimate_favar(X_int, Y_key_int, 2, 1)
        @test favar isa FAVARModel{Float64}
    end

    # =========================================================================
    # Validation errors
    # =========================================================================

    @testset "Validation errors" begin
        rng = Xoshiro(7104)  # DGP-01: explicit rng (throws-only data)
        X, _ = make_favar_data(T_obs=200, N=30)

        # r too large
        @test_throws ArgumentError estimate_favar(X, [1, 2], 31, 1)

        # p too large (not enough observations)
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 198)

        # Key index out of range
        @test_throws ArgumentError estimate_favar(X, [1, 31], 2, 1)
        @test_throws ArgumentError estimate_favar(X, [0, 1], 2, 1)

        # Mismatched rows
        @test_throws ArgumentError estimate_favar(randn(rng, 100, 30), randn(rng, 50, 2), 2, 1)

        # Wrong panel_varnames length
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 1;
            panel_varnames=["a", "b"])

        # r < 1
        @test_throws ArgumentError estimate_favar(X, [1, 2], 0, 1)

        # p < 1
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 0)

        # Invalid method
        @test_throws ArgumentError estimate_favar(X, [1, 2], 2, 1; method=:invalid_method)
    end

    @testset "NaN/Inf data validation" begin
        rng = Xoshiro(7103)  # DGP-01: explicit rng
        X_nan = randn(rng, 100, 20)
        X_nan[5, 3] = NaN
        @test_throws DataValidationError estimate_favar(X_nan, [1, 2], 2, 1)

        X_ok = randn(rng, 100, 20)
        Y_key_inf = copy(X_ok[:, [1, 2]])
        Y_key_inf[1, 1] = Inf
        @test_throws DataValidationError estimate_favar(X_ok, Y_key_inf, 2, 1)
    end

    # =========================================================================
    # Task 5: Structural Analysis Delegation
    # =========================================================================

    @testset "IRF dispatch" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        irf_result = irf(favar, 10)
        @test irf_result isa ImpulseResponse{Float64}
        @test irf_result.horizon == 10
        @test size(irf_result.values) == (10, 4, 4)
        @test length(irf_result.variables) == 4
        @test length(irf_result.shocks) == 4
    end

    @testset "IRF with bootstrap CI" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        irf_ci = irf(favar, 10; ci_method=:bootstrap, n_boot=50)
        @test irf_ci.ci_type == :bootstrap
        @test size(irf_ci.ci_lower) == (10, 4, 4)
        @test size(irf_ci.ci_upper) == (10, 4, 4)
        # CI lower should be <= point estimate <= CI upper (mostly)
        @test sum(irf_ci.ci_lower .<= irf_ci.values) > 0.5 * length(irf_ci.values)
    end

    @testset "FEVD dispatch" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        fevd_result = fevd(favar, 10)
        @test fevd_result isa FEVD{Float64}
        @test size(fevd_result.decomposition, 1) == 4  # variables
        @test size(fevd_result.decomposition, 2) == 4  # shocks
        @test size(fevd_result.decomposition, 3) == 10 # horizons
        # FEVD proportions should sum to 1 for each variable at each horizon
        for h in 1:10
            for v in 1:4
                @test isapprox(sum(fevd_result.proportions[v, :, h]), 1.0; atol=1e-10)
            end
        end
    end

    @testset "Historical decomposition dispatch" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        hd = historical_decomposition(favar)
        @test hd isa HistoricalDecomposition
    end

    @testset "Historical decomposition with explicit horizon" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        hd = historical_decomposition(favar, 50)
        @test hd isa HistoricalDecomposition
    end

    # =========================================================================
    # Task 5: Panel-Wide IRF Mapping
    # =========================================================================

    @testset "favar_panel_irf maps to N panel variables" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        irf_aug = irf(favar, 10)

        panel_irf = favar_panel_irf(favar, irf_aug)
        @test panel_irf isa ImpulseResponse{Float64}
        @test size(panel_irf.values) == (10, 30, 4)  # H x N x n_shocks
        @test length(panel_irf.variables) == 30
        @test panel_irf.variables == favar.panel_varnames
    end

    @testset "favar_panel_irf includes direct Y-channel (T099 #198)" begin
        rng = Random.Xoshiro(909)
        T_f, N, r_true = 300, 8, 2
        F = zeros(T_f, r_true)
        for t in 2:T_f
            F[t, :] = 0.6 .* F[t-1, :] .+ randn(rng, r_true)
        end
        Yk = zeros(T_f)
        for t in 2:T_f
            Yk[t] = 0.5 * Yk[t-1] + randn(rng)
        end
        Lf = randn(rng, N - 1, r_true)
        ly = zeros(N - 1); ly[1] = 3.0                 # panel row 1 loads directly on the key var
        Xobs = F * Lf' .+ Yk * ly' .+ 0.1 .* randn(rng, T_f, N - 1)
        X = hcat(Xobs, Yk)                             # column N is the key variable

        favar = estimate_favar(X, [N], r_true, 2)
        r = favar.n_factors; nk = favar.n_key
        @test size(favar.Lambda_y) == (N, nk)
        @test maximum(abs.(favar.Lambda_y)) > 1e-3     # implied direct Y-loading retained

        irf_aug = irf(favar, 8)
        panel = favar_panel_irf(favar, irf_aug)
        Lam = favar.loadings
        nonkey = setdiff(1:N, favar.Y_key_indices)
        # For a shock to the key variable (augmented index r+1), the non-key panel rows must
        # equal Lambda*factor_irf + Lambda_y*y_irf — including the direct Y-channel the old code
        # dropped (it mapped only Lambda*factor_irf).
        for h in 1:8
            fj = irf_aug.values[h, 1:r, r+1]
            yj = irf_aug.values[h, (r+1):(r+nk), r+1]
            expected_with = Lam * fj .+ favar.Lambda_y * yj
            @test panel.values[h, nonkey, r+1] ≈ expected_with[nonkey] atol=1e-8
        end
        # The Y-channel materially changes row 1 (which loads on the key var) at impact.
        fj0 = irf_aug.values[1, 1:r, r+1]
        yj0 = irf_aug.values[1, (r+1):(r+nk), r+1]
        @test !isapprox((Lam*fj0)[1], (Lam*fj0 .+ favar.Lambda_y*yj0)[1]; atol=1e-6)
    end

    @testset "favar_panel_irf key variable override" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        irf_aug = irf(favar, 10)

        panel_irf = favar_panel_irf(favar, irf_aug)

        # Key variable IRFs should match their direct VAR IRFs
        r = favar.n_factors
        for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
            var_idx = r + k_idx  # position in augmented VAR
            for h in 1:10, j in 1:4
                @test panel_irf.values[h, panel_idx, j] == irf_aug.values[h, var_idx, j]
            end
        end
    end

    @testset "favar_panel_irf with CI" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        irf_ci = irf(favar, 10; ci_method=:bootstrap, n_boot=20)

        panel_irf = favar_panel_irf(favar, irf_ci)
        @test panel_irf.ci_type == :bootstrap
        @test size(panel_irf.ci_lower) == (10, 30, 4)
        @test size(panel_irf.ci_upper) == (10, 30, 4)
    end

    @testset "favar_panel_irf loadings mapping" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        irf_aug = irf(favar, 10)

        panel_irf = favar_panel_irf(favar, irf_aug)

        # For non-key variables, IRF equals Lambda*factor_irf + Lambda_y*y_irf (the direct
        # Y-channel via the implied loadings; T099 #198).
        Lambda = favar.loadings
        r = favar.n_factors
        n_key = favar.n_key
        key_set = Set(favar.Y_key_indices)
        for i in 1:30
            if !(i in key_set)
                for h in 1:10, j in 1:4
                    factor_irfs = irf_aug.values[h, 1:r, j]
                    y_irfs = irf_aug.values[h, (r+1):(r+n_key), j]
                    expected = dot(Lambda[i, :], factor_irfs) + dot(favar.Lambda_y[i, :], y_irfs)
                    @test isapprox(panel_irf.values[h, i, j], expected; atol=1e-10)
                end
            end
        end
    end

    # =========================================================================
    # Task 5: Panel Forecast Mapping
    # =========================================================================

    @testset "favar_panel_forecast" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        fc = forecast(favar, 5; ci_method=:none)

        panel_fc = favar_panel_forecast(favar, fc)
        @test panel_fc isa VARForecast{Float64}
        @test size(panel_fc.forecast) == (5, 30)
        @test panel_fc.varnames == favar.panel_varnames
    end

    @testset "favar_panel_forecast key variable override" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        fc = forecast(favar, 5; ci_method=:none)

        panel_fc = favar_panel_forecast(favar, fc)

        r = favar.n_factors
        for (k_idx, panel_idx) in enumerate(favar.Y_key_indices)
            var_idx = r + k_idx
            for step in 1:5
                @test panel_fc.forecast[step, panel_idx] == fc.forecast[step, var_idx]
            end
        end
    end

    @testset "favar_panel_forecast with bootstrap CI" begin
        X, _ = make_favar_data(N=30)
        favar = estimate_favar(X, [1, 5], 2, 2)
        fc = forecast(favar, 5; ci_method=:bootstrap, n_boot=20)

        panel_fc = favar_panel_forecast(favar, fc)
        @test size(panel_fc.ci_lower) == (5, 30)
        @test size(panel_fc.ci_upper) == (5, 30)
    end

    # =========================================================================
    # Task 6: Forecast Delegation
    # =========================================================================

    @testset "forecast dispatch" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        fc = forecast(favar, 10; ci_method=:none)
        @test fc isa VARForecast{Float64}
        @test fc.horizon == 10
        @test size(fc.forecast) == (10, 4)
        @test fc.ci_method == :none
    end

    @testset "forecast with bootstrap" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 2)

        fc = forecast(favar, 5; ci_method=:bootstrap, n_boot=20, conf_level=0.90)
        @test fc.ci_method == :bootstrap
        @test fc.conf_level == 0.90
        @test size(fc.ci_lower) == (5, 4)
        @test size(fc.ci_upper) == (5, 4)
    end

    # =========================================================================
    # Edge cases
    # =========================================================================

    @testset "Single factor" begin
        X, _ = make_favar_data(N=20)
        favar = estimate_favar(X, [1], 1, 1)

        @test favar.n_factors == 1
        @test favar.n_key == 1
        @test nvars(favar) == 2
        @test size(irf(favar, 5).values) == (5, 2, 2)
    end

    @testset "Many factors" begin
        X, _ = make_favar_data(T_obs=200, N=50)
        favar = estimate_favar(X, [1], 10, 1)

        @test favar.n_factors == 10
        @test nvars(favar) == 11
    end

    @testset "Single lag" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 1)

        @test nlags(favar) == 1
        @test effective_nobs(favar) == 199
    end

    @testset "Multiple lags" begin
        X, _ = make_favar_data()
        favar = estimate_favar(X, [1, 2], 2, 4)

        @test nlags(favar) == 4
        @test effective_nobs(favar) == 196
    end

    # =========================================================================
    # Task 7: Bayesian FAVAR Estimation
    # =========================================================================

    @testset "Bayesian FAVAR estimation dimensions" begin
        X, _ = make_favar_data(T_obs=150, N=20, r_true=2)
        bfavar = estimate_favar(X, [1, 5], 2, 1; method=:bayesian, n_draws=50, burnin=20)

        @test bfavar isa BayesianFAVAR{Float64}
        @test bfavar.n_factors == 2
        @test bfavar.n_key == 2
        @test bfavar.n == 4  # r + n_key
        @test bfavar.p == 1
        @test size(bfavar.B_draws, 1) == 50  # n_draws
        @test size(bfavar.B_draws, 2) == 1 + 4 * 1  # k = 1 + n * p
        @test size(bfavar.B_draws, 3) == 4  # n_var
        @test size(bfavar.Sigma_draws) == (50, 4, 4)
        @test size(bfavar.factor_draws) == (50, 150, 2)
        @test size(bfavar.loadings_draws) == (50, 20, 2)
        @test size(bfavar.X_panel) == (150, 20)
        @test size(bfavar.data) == (150, 4)
        @test length(bfavar.varnames) == 4
        @test length(bfavar.panel_varnames) == 20
        @test bfavar.Y_key_indices == [1, 5]
    end

    @testset "Bayesian FAVAR draws (B,Σ) and FFBS factors (T093 #192)" begin
        rng = Random.Xoshiro(11)
        T_obs, N, r = 120, 12, 2
        # DGP-06: shared FAVAR DGP (was: bespoke AR(1)-factor loop).
        d = dgp_dynamic_factors(rng; A=[0.7 0.0; 0.0 0.7], N=N, T=T_obs, idio_sd=0.5)
        X = d.X
        bf = estimate_favar(X, [1, 2], r, 1; method=:bayesian, n_draws=120, burnin=80, seed=11)

        # (1) Conjugate NIW draw: (B, Σ) genuinely vary across sweeps. The old code reused the
        #     fixed OLS point estimate every sweep, so this variance was ~0.
        @test mean(var(bf.B_draws; dims=1)) > 1e-3
        @test mean(var(bf.Sigma_draws; dims=1)) > 1e-6
        # T159: kept — non-degeneracy pins above guard the draw values (T093 regression).
        @test all(isfinite, bf.B_draws) && all(isfinite, bf.Sigma_draws)

        # (2) Carter–Kohn FFBS: sampled factor paths inherit the VAR transition's serial
        #     dependence (the true AR is 0.7). The old independent per-t draws gave ~0
        #     autocorrelation. Autocorrelation is sign-invariant, so factor-identification
        #     sign flips across sweeps do not affect it.
        # T159: kept — FFBS autocorrelation pin below guards the factor paths.
        @test all(isfinite, bf.factor_draws)
        acs = [cor(bf.factor_draws[s, 2:end, 1], bf.factor_draws[s, 1:end-1, 1])
               for s in 1:size(bf.factor_draws, 1)]
        @test mean(acs) > 0.4

        # (3) The FFBS incorporates the known per-t drift (intercept + Y_key feedback). With a
        #     large constant drift, tiny innovations, and uninformative observations, the sampled
        #     factors must track the drift level (~2) — the pre-remediation transition dropped it
        #     and would leave the factors near 0.
        Tt = 60
        Xz = zeros(Tt, 3)
        Lam1 = [1.0 0.0; 0.0 1.0; 0.5 0.5]
        Alag = [zeros(2, 2)]
        drift_big = fill(2.0, Tt, 2)
        Fdraw = MacroEconometricModels._favar_ffbs(Xz, Lam1, Alag, Matrix(1e-4I, 2, 2),
                                                   fill(1e6, 3), 2, 1, drift_big,
                                                   Random.Xoshiro(5))
        @test mean(Fdraw) ≈ 2.0 atol=0.3
    end

    @testset "Bayesian FAVAR types and finite values" begin
        X, _ = make_favar_data(T_obs=100, N=15)
        bfavar = estimate_favar(X, [1, 3], 2, 1; method=:bayesian, n_draws=30, burnin=10)

        # B_draws should be finite
        # T159: non-degeneracy pins below guard every Gibbs block (T093 bug family).
        @test all(isfinite, bfavar.B_draws)
        # Sigma_draws should be finite
        @test all(isfinite, bfavar.Sigma_draws)  # T159: (see non-degeneracy note above)
        # Factor draws should be finite
        @test all(isfinite, bfavar.factor_draws)
        # Loadings should be finite
        @test all(isfinite, bfavar.loadings_draws)
        # T159: every Gibbs block genuinely varies across sweeps (the T093 bug family:
        # a reused point estimate has exactly zero variance). Strict > 0 holds for any
        # RNG state on continuous posteriors.
        @test mean(var(bfavar.B_draws; dims=1)) > 0
        @test mean(var(bfavar.Sigma_draws; dims=1)) > 0
        @test mean(var(bfavar.factor_draws; dims=1)) > 0
        @test mean(var(bfavar.loadings_draws; dims=1)) > 0
    end

    @testset "Bayesian FAVAR with column indices" begin
        X, _ = make_favar_data(T_obs=100, N=20)
        bfavar = estimate_favar(X, [3, 10], 2, 1; method=:bayesian, n_draws=30, burnin=10)

        @test bfavar isa BayesianFAVAR{Float64}
        @test bfavar.Y_key_indices == [3, 10]
        @test bfavar.n_key == 2
    end

    @testset "Bayesian FAVAR with matrix Y_key" begin
        X, _ = make_favar_data(T_obs=100, N=20)
        Y_key = X[:, [2, 7]]
        bfavar = estimate_favar(X, Y_key, 2, 1; method=:bayesian, n_draws=30, burnin=10)

        @test bfavar isa BayesianFAVAR{Float64}
        @test bfavar.n_factors == 2
        @test bfavar.n_key == 2
    end

    @testset "Bayesian FAVAR display" begin
        X, _ = make_favar_data(T_obs=100, N=15)
        bfavar = estimate_favar(X, [1, 2], 2, 1; method=:bayesian, n_draws=30, burnin=10)

        io = IOBuffer()
        show(io, bfavar)
        output = String(take!(io))
        @test length(output) > 100
        @test occursin("Bayesian FAVAR", output)
        @test occursin("Equation", output)
        @test occursin("Draws", output)
    end

    @testset "Bayesian FAVAR default burnin" begin
        X, _ = make_favar_data(T_obs=100, N=15)
        # burnin=0 should default to 200 internally
        bfavar = estimate_favar(X, [1, 2], 2, 1; method=:bayesian, n_draws=30, burnin=0)
        @test bfavar isa BayesianFAVAR{Float64}
        @test size(bfavar.B_draws, 1) == 30
    end

    # =========================================================================
    # Task 8: Bayesian FAVAR Structural Analysis
    # =========================================================================

    # Shared Bayesian Gibbs chain reused across the 5 structural-analysis testsets
    # below (identical config previously rebuilt in each). DGP-06: the estimator
    # takes seed= directly — no global RNG seeding.
    Xb, _ = make_favar_data(T_obs=150, N=20, r_true=2)
    bfavar = estimate_favar(Xb, [1, 5], 2, 1; method=:bayesian, n_draws=60, burnin=20, seed=320)

    @testset "Bayesian FAVAR IRF" begin
        irf_result = irf(bfavar, 10)
        @test irf_result isa BayesianImpulseResponse{Float64}
        @test irf_result.horizon == 10
        @test size(irf_result.point_estimate) == (10, 4, 4)
        @test length(irf_result.variables) == 4
        @test length(irf_result.shocks) == 4
        @test all(isfinite, irf_result.point_estimate)
        # T159: default method is Cholesky, whose impact diagonals are positive per
        # draw, hence positive in the posterior mean.
        for i in 1:4
            @test irf_result.point_estimate[1, i, i] > 0
        end
    end

    @testset "Bayesian FAVAR FEVD" begin
        fevd_result = fevd(bfavar, 10)
        @test fevd_result isa BayesianFEVD{Float64}
        @test fevd_result.horizon == 10
        @test all(isfinite, fevd_result.point_estimate)
        # T159: Cholesky FEVD shares sum to 1 per draw, and the point estimate is the
        # draw mean, so linearity preserves the sum (observed maxdev 2e-16).
        for h in 1:10, v in 1:4
            @test sum(fevd_result.point_estimate[v, :, h]) ≈ 1.0 atol = 1e-10
        end
    end

    @testset "Bayesian FAVAR panel IRF" begin
        irf_aug = irf(bfavar, 10)
        panel_irf = favar_panel_irf(bfavar, irf_aug)

        @test panel_irf isa BayesianImpulseResponse{Float64}
        @test size(panel_irf.point_estimate) == (10, 20, 4)  # H x N x n_shocks
        @test length(panel_irf.variables) == 20
        @test panel_irf.variables == bfavar.panel_varnames
        @test all(isfinite, panel_irf.point_estimate)
        # T159: non-key rows equal Λ · factor_irf exactly (mirrors the #528 pin in
        # test_issues_523_564.jl; key rows carry the override channel).
        Lam_t159 = dropdims(mean(bfavar.loadings_draws; dims=1); dims=1)
        i_t159 = findfirst(i -> !(i in bfavar.Y_key_indices), 1:size(Lam_t159, 1))
        for h in 1:10, j in 1:4
            expected_t159 = dot(Lam_t159[i_t159, :], irf_aug.point_estimate[h, 1:2, j])
            @test panel_irf.point_estimate[h, i_t159, j] ≈ expected_t159 atol = 1e-10
        end
    end

    @testset "Bayesian FAVAR panel IRF key variable override" begin
        irf_aug = irf(bfavar, 10)
        panel_irf = favar_panel_irf(bfavar, irf_aug)

        r = bfavar.n_factors
        # Key variable IRFs should match their direct VAR IRFs
        for (k_idx, panel_idx) in enumerate(bfavar.Y_key_indices)
            var_idx = r + k_idx
            for h in 1:10, j in 1:4
                @test panel_irf.point_estimate[h, panel_idx, j] ==
                      irf_aug.point_estimate[h, var_idx, j]
            end
        end
    end

    @testset "Bayesian FAVAR panel IRF loadings mapping (#525 → #528)" begin
        irf_aug = irf(bfavar, 10)
        panel_irf = favar_panel_irf(bfavar, irf_aug)

        Lambda_mean = dropdims(mean(bfavar.loadings_draws, dims=1), dims=1)
        Lambda_y_mean = dropdims(mean(bfavar.lambda_y_draws, dims=1), dims=1)
        r = bfavar.n_factors
        n_key = bfavar.n_key
        n_aug = r + n_key
        key_set = Set(bfavar.Y_key_indices)

        # Non-key variables: Λ·factor_irf + Λ_y·y_irf. Since #528 the measurement
        # equation carries BBE's direct Λ_y channel and the factors are purged of
        # Y_key variation, so the direct term must be included. (#525's no-Λ_y
        # resolution was correct only for the old unpurged factors.)
        @test size(bfavar.lambda_y_draws) == (size(bfavar.loadings_draws, 1), 20, n_key)
        for i in 1:20
            if !(i in key_set)
                for h in 1:10, j in 1:4
                    factor_irfs = irf_aug.point_estimate[h, 1:r, j]
                    y_irfs = irf_aug.point_estimate[h, (r+1):n_aug, j]
                    expected = dot(Lambda_mean[i, :], factor_irfs) +
                               dot(Lambda_y_mean[i, :], y_irfs)
                    @test isapprox(panel_irf.point_estimate[h, i, j], expected; atol=1e-10)
                end
            end
        end
        # the direct channel is estimated, not degenerate
        nonkey = setdiff(1:20, collect(key_set))
        @test any(abs.(Lambda_y_mean[nonkey, :]) .> 1e-3)
    end

    @testset "favar_panel_irf CI not inverted (#524)" begin
        X, _ = make_favar_data(N=15, T_obs=120)
        favar = estimate_favar(X, [1, 5], 2, 1)
        irf_ci = irf(favar, 8; ci_method=:bootstrap, n_boot=30, seed=7)
        panel = favar_panel_irf(favar, irf_ci)
        @test all(panel.ci_lower .<= panel.ci_upper)
        fc = forecast(favar, 4; ci_method=:bootstrap, n_boot=30)
        panel_fc = favar_panel_forecast(favar, fc)
        @test all(panel_fc.ci_lower .<= panel_fc.ci_upper)
    end

    @testset "_to_bvar_posterior conversion" begin
        X, _ = make_favar_data(T_obs=100, N=15)
        bfavar = estimate_favar(X, [1, 2], 2, 1; method=:bayesian, n_draws=30, burnin=10)

        post = MacroEconometricModels._to_bvar_posterior(bfavar)
        @test post isa BVARPosterior{Float64}
        @test post.n_draws == 30
        @test post.p == 1
        @test post.n == 4  # r + n_key
        @test post.varnames == bfavar.varnames
        @test size(post.B_draws) == size(bfavar.B_draws)
        @test size(post.Sigma_draws) == size(bfavar.Sigma_draws)
    end

end  # @testset "FAVAR Tests"

@testset "Bayesian FAVAR randn! shock buffers (#210 box D)" begin
    # Box D preallocates the per-sweep / per-t standard-normal shock buffers in the Gibbs sampler
    # (`_estimate_favar_bayesian`) and the Carter–Kohn FFBS (`_favar_ffbs`) and fills them with
    # `randn!` instead of allocating fresh `randn(T, …)` arrays. Because `randn!(rng, buf)` draws
    # from the same stream as `randn(rng, T, size...)`, every draw is bit-for-bit unchanged.
    #
    # NOTE: the plan's box D also mentioned "compute Λ'Σ⁻¹Λ once/sweep + mul!" — that targeted the
    # pre-#192/#196 DFM-EM structure. The current post-rewrite FFBS/Gibbs code has no Λ'Σ⁻¹Λ term,
    # so only the (bit-identical) randn! buffer optimization applies here.

    # (1) Primitive equivalence: `randn!` into a reused buffer == fresh `randn(T, n)` on the same
    #     seed, for both the vector and matrix shapes used by the sampler.
    #     DGP-06: explicit rngs (was: global Random.seed!).
    for (shape, mk) in ((5, () -> Vector{Float64}(undef, 5)),
                        ((4, 3), () -> Matrix{Float64}(undef, 4, 3)))
        a = shape isa Tuple ? randn(Random.Xoshiro(9), Float64, shape...) :
                              randn(Random.Xoshiro(9), Float64, shape)
        b = mk(); randn!(Random.Xoshiro(9), b)
        @test a == b
    end

    # (2) `_favar_ffbs` reproduces its sampled path on a fixed seed (exercises the reused buffer).
    Tt = 40; Xz = zeros(Tt, 3)
    Lam1 = [1.0 0.0; 0.0 1.0; 0.5 0.5]
    Alag = [0.5 .* Matrix{Float64}(I, 2, 2)]
    drift = fill(0.3, Tt, 2)
    ffbs_args = (Xz, Lam1, Alag, Matrix(0.1I, 2, 2), fill(1.0, 3), 2, 1, drift)
    F1 = MacroEconometricModels._favar_ffbs(ffbs_args..., Random.Xoshiro(123))
    F2 = MacroEconometricModels._favar_ffbs(ffbs_args..., Random.Xoshiro(123))
    @test F1 == F2
    # T159: kept — bit-determinism above guards the refactor; FFBS level pinned by the drift test (≈ 2.0).
    @test all(isfinite, F1)

    # (3) Integration before/after: the full Bayesian FAVAR is deterministic on a fixed seed — the
    #     buffer refactor changed neither the RNG stream nor any arithmetic.
    #     DGP-06: shared DGP + seed= kwarg (was: bespoke loop + global seeds).
    rng = Random.Xoshiro(11)
    T_obs, N, r = 100, 10, 2
    X = dgp_dynamic_factors(rng; A=[0.7 0.0; 0.0 0.7], N=N, T=T_obs, idio_sd=0.5).X
    bf1 = estimate_favar(X, [1, 2], r, 1; method=:bayesian, n_draws=40, burnin=25, seed=54321)
    bf2 = estimate_favar(X, [1, 2], r, 1; method=:bayesian, n_draws=40, burnin=25, seed=54321)
    @test bf1.B_draws == bf2.B_draws
    @test bf1.Sigma_draws == bf2.Sigma_draws
    @test bf1.factor_draws == bf2.factor_draws
    @test bf1.loadings_draws == bf2.loadings_draws
    # T159: kept — bit-determinism above guards the buffer refactor; draw values pinned in T093/#528 testsets.
    @test all(isfinite, bf1.B_draws) && all(isfinite, bf1.factor_draws)
end

@testset "#528 factor-scale identification" begin
    # The Gibbs sampler imposes the BBE (2005 §IV) normalization Λ[anchor, :] = I_r on the
    # first r non-key panel columns, and carries the direct loading Λ_y in the measurement
    # equation. Together these pin the factor scale/rotation and keep F from absorbing the
    # key variable's own variation. Without them a docs-sized sample produced VAR posterior
    # means in the hundreds (#528).
    T_obs, N, r, p = 60, 8, 2, 2
    # DGP-06: shared DGP (was: bespoke AR loop on the global RNG) + seed= kwarg.
    X = dgp_dynamic_factors(Random.Xoshiro(528); A=0.6 * Matrix{Float64}(I, r, r),
                            N=N, T=T_obs, idio_sd=0.5).X

    bf = estimate_favar(X, [5], r, p; method=:bayesian, n_draws=60, burnin=30, seed=528)

    # (1) Every stored loading draw satisfies the identity block exactly. Column 5 is the key
    #     variable, so the anchors are panel columns 1 and 2.
    Ir = Matrix{Float64}(I, r, r)
    @test maximum(maximum(abs, bf.loadings_draws[d, 1:r, 1:r] - Ir)
                  for d in 1:size(bf.loadings_draws, 1)) == 0.0

    # (2) The VAR coefficient posterior is no longer explosive on a short sample.
    B_mean = dropdims(mean(bf.B_draws; dims=1), dims=1)
    # T159: kept — the < 3.0 non-explosion bound below guards B_mean.
    @test all(isfinite, B_mean)
    @test maximum(abs, B_mean) < 3.0

    # (3) An anchor row may never be a key variable — pinning X_a = F_a on a series the VAR
    #     already contains would rebuild the collinearity the normalization removes.
    bf2 = estimate_favar(X, [1, 2], r, p; method=:bayesian, n_draws=30, burnin=15)
    @test maximum(maximum(abs, bf2.loadings_draws[d, 3:4, 1:r] - Ir)
                  for d in 1:size(bf2.loadings_draws, 1)) == 0.0

    # (4) Too few non-key columns to anchor r factors is rejected, not silently mis-fit.
    @test_throws ArgumentError estimate_favar(randn(Random.Xoshiro(528), 40, 3),
                                              [1, 2], 2, 1;
                                              method=:bayesian, n_draws=5, burnin=5)
end

@testset "Gibbs posterior-mean loadings vs truth on a BBE-structured DGP" begin
    # DGP-06 (#795): the Gibbs sampler's loadings are partial effects given the
    # direct Λ_y channel, so the DGP must identify (Λ, Λ_y) separately: the key
    # series follows its own AR (independent of the factors) and loads directly
    # onto one panel row (ly[4] = 3). Comparing against a plain factor DGP here
    # would test a marginal-against-partial mismatch, not the sampler.
    # The sampler works in standardized-X space (Λ/σ) with the anchor
    # normalization Λ[anchor, :] = I, so truth is mapped to that space and
    # rotated by the anchor block before comparing. Realized (calibration
    # stream): subdist ≈ 0.008, channel error ≈ 0.001-0.009, non-channel
    # |λ_y| ≤ 0.018.
    rng = Random.Xoshiro(909)
    T_f, N, r = 300, 10, 2
    F = zeros(T_f, r)
    for t in 2:T_f
        F[t, :] = 0.6 .* F[t-1, :] .+ randn(rng, r)
    end
    Yk = zeros(T_f)
    for t in 2:T_f
        Yk[t] = 0.5 * Yk[t-1] + randn(rng)
    end
    Lf = randn(rng, N - 1, r)
    ly = zeros(N - 1); ly[4] = 3.0
    Xobs = F * Lf' .+ Yk * ly' .+ 0.1 .* randn(rng, T_f, N - 1)
    X = hcat(Yk, Xobs)   # column 1 = key; anchors = [2, 3]; channel row = 5
    anchor = [2, 3]
    nonkey = setdiff(1:N, [1])

    nd, bi = FAST ? (80, 40) : (300, 150)
    bf = estimate_favar(X, [1], r, 1; method=:bayesian, n_draws=nd, burnin=bi, seed=77)
    Lmean = dropdims(mean(bf.loadings_draws, dims=1), dims=1)
    Lymean = dropdims(mean(bf.lambda_y_draws, dims=1), dims=1)

    Xs = vec(std(X, dims=1))
    Lam_s_rot = ((vcat(zeros(1, r), Lf) ./ Xs)) * inv(((vcat(zeros(1, r), Lf) ./ Xs))[anchor, :])
    # Posterior-mean loadings recover the anchor-rotated truth subspace.
    QA = Matrix(qr(Lam_s_rot[nonkey, :]).Q); QB = Matrix(qr(Lmean[nonkey, :]).Q)
    @test opnorm((I - QA * QA') * QB) < 0.1
    # The direct Y-channel row recovers its truth (λ_y stored in X-std × Y-raw
    # units: truth = ly/σ); rows without a channel stay near zero. The key row
    # itself is excluded: X_1 ≡ Y makes (λ_1, λ_y,1) split unidentified.
    @test abs(Lymean[5, 1] - ly[4] / Xs[5]) < 0.05
    # Non-channel rows stay near zero; 0.075 is still an order of
    # magnitude below the O(1) channel truth.
    @test maximum(abs, Lymean[setdiff(nonkey, [5]), 1]) < 0.075
end

@testset "DIAG-04 _sdfm_structural_shocks singular B0 guard" begin
    rng = Random.Xoshiro(98105)
    X_s = dgp_dynamic_factors(rng; A=0.5 * Matrix{Float64}(I, 2, 2), N=10, T=80, idio_sd=0.3).X
    sdfm_ok = estimate_structural_dfm(X_s, 2; r=2, method=:fglr, p=1, H=6, standardize=false)
    B0_sing = [1.0 1.0; 1.0 1.0]
    sdfm_sing = StructuralDFM{Float64}(
        sdfm_ok.gdfm, sdfm_ok.factor_var, B0_sing, sdfm_ok.Q, sdfm_ok.identification,
        sdfm_ok.structural_irf, sdfm_ok.loadings_td, sdfm_ok.p_var, sdfm_ok.shock_names,
        sdfm_ok.varnames, sdfm_ok.K, sdfm_ok.r, sdfm_ok.method, sdfm_ok.static_factors,
        sdfm_ok.loadings_static, sdfm_ok.shock_variance_share, sdfm_ok.units,
        sdfm_ok.identified_set, sdfm_ok.acceptance_rate, sdfm_ok.id_order,
        sdfm_ok.lag_criterion, sdfm_ok.max_eigenvalue_modulus, sdfm_ok.instrument,
        sdfm_ok.first_stage_F, sdfm_ok.manifest,
    )
    err = try
        MacroEconometricModels._sdfm_structural_shocks(sdfm_sing)
        nothing
    catch e
        e
    end
    @test err isa SingularSystemError
    @test err.cond !== nothing
end
