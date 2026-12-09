# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random
using DataFrames
import Tables

@testset "Summary Tables Tests" begin
    rng = Xoshiro(7100)  # DGP-01: explicit rng

    @testset "report(VARModel)" begin
        rng = Xoshiro(7101)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        # report() should not throw - use devnull
        redirect_stdout(devnull) do
            report(model)
        end
        @test true
    end

    @testset "report(VARModel) uses varnames" begin
        rng = Xoshiro(7102)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        model = estimate_var(Y, 2; varnames=["GDP", "INF", "FFR"])
        # IOBuffer, not redirect_stdout(): Windows threaded CI races the global
        # stdout pipe and captured "" (occursin("GDP", "")). Same reason
        # test/display/display_helpers.jl avoids redirect_stdout.
        io = IOBuffer()
        report(io, model)
        output = String(take!(io))
        @test occursin("GDP", output)
        @test occursin("INF", output)
        @test occursin("FFR", output)
        @test !occursin("Var 1", output)
        @test !occursin("Var1", output)
        @test !occursin("Var 2", output)
        @test !occursin("Var2", output)
    end

    @testset "report(VECMModel) uses varnames" begin
        rng = Xoshiro(7103)  # DGP-01: explicit rng
        # Rank-1 cointegrated truth (DGP-02 #791) — not I(0) white noise.
        Y = dgp_vecm(rng; T=200).Y
        vecm = estimate_vecm(Y, 2; varnames=["GDP", "INF", "FFR"])
        io = IOBuffer()
        report(io, vecm)
        output = String(take!(io))
        @test occursin("GDP", output)
        @test occursin("INF", output)
        @test occursin("FFR", output)
        @test !occursin("Var 1", output)
        @test !occursin("Var 2", output)
    end

    @testset "show(BVARPosterior) uses varnames" begin
        rng = Xoshiro(7104)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        post = estimate_bvar(Y, 2; n_draws=100, varnames=["GDP", "INF", "FFR"])
        io = IOBuffer()
        show(io, post)
        output = String(take!(io))
        @test occursin("GDP.L1", output)
        @test occursin("INF.L1", output)
        @test !occursin("Var1.L1", output)
        @test !occursin("Var2.L1", output)
    end

    @testset "Retired table() and print_table() surface (INFRA-05/#1012)" begin
        @test !isdefined(MacroEconometricModels, :table)
        @test !isdefined(MacroEconometricModels, :print_table)
    end

    @testset "IRF long_table, Tables.columns, and report" begin
        rng = Xoshiro(7105)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        # Frequentist IRF
        irf_result = irf(model, 12)

        # Test show and report methods
        io = IOBuffer()
        show(io, irf_result)
        output = String(take!(io))
        @test occursin("Impulse Response Functions", output)

        io_r = IOBuffer()
        report(io_r, irf_result)
        @test occursin("Impulse Response Functions", String(take!(io_r)))

        # Test long_table() & Tables.jl
        df = long_table(irf_result)
        @test nrow(df) == 12 * 2 * 2
        @test Tables.istable(irf_result)
        cols = Tables.columns(irf_result)
        @test :horizon in Tables.columnnames(cols)
        @test :value in Tables.columnnames(cols)

        # With bootstrap CI
        irf_ci = irf(model, 8; ci_method=:bootstrap, n_boot=50)
        df_ci = long_table(irf_ci)
        @test nrow(df_ci) == 8 * 2 * 2
        @test :lower in propertynames(df_ci) && :upper in propertynames(df_ci)
    end

    @testset "FEVD long_table, Tables.columns, and report" begin
        rng = Xoshiro(7106)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        fevd_result = fevd(model, 12)

        # Test show & report methods
        io = IOBuffer()
        show(io, fevd_result)
        output = String(take!(io))
        @test occursin("Forecast Error Variance Decomposition", output)

        io_r = IOBuffer()
        report(io_r, fevd_result)
        @test occursin("Forecast Error Variance Decomposition", String(take!(io_r)))

        # Test long_table() & Tables.jl
        df = long_table(fevd_result)
        @test nrow(df) == 12 * 2 * 2
        @test Tables.istable(fevd_result)
    end

    @testset "HD long_table, Tables.columns, and report" begin
        rng = Xoshiro(7107)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        hd = historical_decomposition(model, 98)

        # Test show & report methods
        io = IOBuffer()
        show(io, hd)
        output = String(take!(io))
        @test occursin("Historical Decomposition", output)

        io_r = IOBuffer()
        report(io_r, hd)
        @test occursin("Historical Decomposition", String(take!(io_r)))

        # Test long_table() & Tables.jl
        df = long_table(hd)
        @test nrow(df) == 98 * 2 * 2
        @test Tables.istable(hd)
    end

    @testset "report() for all types" begin
        rng = Xoshiro(7108)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        irf_result = irf(model, 8)
        fevd_result = fevd(model, 8)
        hd_result = historical_decomposition(model, 98)

        # All report() calls should work - use devnull
        redirect_stdout(devnull) do
            report(model)
            report(irf_result)
            report(fevd_result)
            report(hd_result)
        end
        @test true
    end

    @testset "_select_horizons" begin
        rng = Xoshiro(7109)  # DGP-01: explicit rng
        @test MacroEconometricModels._select_horizons(3) == [1, 2, 3]
        @test MacroEconometricModels._select_horizons(5) == [1, 2, 3, 4, 5]
        @test MacroEconometricModels._select_horizons(10) == [1, 4, 8, 10]
        @test MacroEconometricModels._select_horizons(20) == [1, 4, 8, 12, 20]
        @test MacroEconometricModels._select_horizons(40) == [1, 4, 8, 12, 24, 40]
    end

    # =================================================================
    # point_estimate / has_uncertainty / uncertainty_bounds
    # =================================================================

    @testset "point_estimate, has_uncertainty, uncertainty_bounds" begin
        rng = Xoshiro(7110)  # DGP-01: explicit rng
        Y = randn(rng, 100, 2)
        model = estimate_var(Y, 2)

        # ImpulseResponse without CI
        irf_no_ci = irf(model, 8)
        pe = MacroEconometricModels.point_estimate(irf_no_ci)
        @test pe == irf_no_ci.values
        @test MacroEconometricModels.has_uncertainty(irf_no_ci) == false
        @test MacroEconometricModels.uncertainty_bounds(irf_no_ci) === nothing

        # ImpulseResponse with bootstrap CI
        irf_ci = irf(model, 8; ci_method=:bootstrap, n_boot=50)
        pe_ci = MacroEconometricModels.point_estimate(irf_ci)
        @test pe_ci == irf_ci.values
        @test MacroEconometricModels.has_uncertainty(irf_ci) == true
        bounds = MacroEconometricModels.uncertainty_bounds(irf_ci)
        @test bounds !== nothing
        @test bounds[1] == irf_ci.ci_lower
        @test bounds[2] == irf_ci.ci_upper

        # FEVD
        fevd_result = fevd(model, 8)
        pe_fevd = MacroEconometricModels.point_estimate(fevd_result)
        @test pe_fevd == fevd_result.proportions
        @test MacroEconometricModels.has_uncertainty(fevd_result) == false
        @test MacroEconometricModels.uncertainty_bounds(fevd_result) === nothing

        # HistoricalDecomposition
        hd = historical_decomposition(model, 98)
        pe_hd = MacroEconometricModels.point_estimate(hd)
        @test pe_hd == hd.contributions
        @test MacroEconometricModels.has_uncertainty(hd) == false
        @test MacroEconometricModels.uncertainty_bounds(hd) === nothing
    end

    # =================================================================
    # Bayesian IRF show / table / print_table
    # =================================================================

    @testset "BayesianImpulseResponse" begin
        rng = Xoshiro(7111)  # DGP-01: explicit rng
        # Construct a synthetic BayesianImpulseResponse
        H, n = 8, 2
        nq = 3
        quantiles_arr = randn(rng, H, n, n, nq)
        # Ensure ordered quantiles
        for h in 1:H, i in 1:n, j in 1:n
            vals = sort(quantiles_arr[h, i, j, :])
            quantiles_arr[h, i, j, :] = vals
        end
        mean_arr = randn(rng, H, n, n)
        vars = ["Var 1", "Var 2"]
        shocks = ["Shock 1", "Shock 2"]
        q_levels = [0.16, 0.5, 0.84]

        birf = BayesianImpulseResponse{Float64}(quantiles_arr, mean_arr, H, vars, shocks, q_levels, nothing, 0, 0, 0)

        # show
        io = IOBuffer()
        show(io, birf)
        output = String(take!(io))
        @test occursin("Bayesian Impulse Response Functions", output)
        @test occursin("Quantiles", output)
        @test occursin("Shock 1", output)

        # long_table & Tables.jl
        df = long_table(birf)
        @test nrow(df) == H * n * n
        @test Tables.istable(birf)

        # report(io, birf)
        io = IOBuffer()
        report(io, birf)
        output = String(take!(io))
        @test occursin("Bayesian Impulse Response", output)

        # point_estimate / has_uncertainty / uncertainty_bounds
        pe = MacroEconometricModels.point_estimate(birf)
        @test pe == birf.point_estimate
        @test MacroEconometricModels.has_uncertainty(birf) == true
        bounds = MacroEconometricModels.uncertainty_bounds(birf)
        @test bounds[1] == birf.quantiles[:, :, :, 1]
        @test bounds[2] == birf.quantiles[:, :, :, nq]

        # report
        redirect_stdout(devnull) do
            report(birf)
        end
        @test true
    end

    # =================================================================
    # Bayesian FEVD show / table / print_table
    # =================================================================

    @testset "BayesianFEVD" begin
        rng = Xoshiro(7112)  # DGP-01: explicit rng
        # Construct a synthetic BayesianFEVD — axis order (variable, shock, horizon) (#527)
        H, n = 8, 2
        nq = 3
        quantiles_arr = abs.(randn(rng, n, n, H, nq))
        mean_arr = abs.(randn(rng, n, n, H))
        vars = ["Var 1", "Var 2"]
        shocks = ["Shock 1", "Shock 2"]
        q_levels = [0.16, 0.5, 0.84]

        bfevd = BayesianFEVD{Float64}(quantiles_arr, mean_arr, H, vars, shocks, q_levels, 0, 0, 0)

        # show
        io = IOBuffer()
        show(io, bfevd)
        output = String(take!(io))
        @test occursin("Bayesian FEVD", output)
        @test occursin("posterior mean", output)

        # long_table & Tables.jl
        df = long_table(bfevd)
        @test nrow(df) == H * n * n
        @test Tables.istable(bfevd)

        # report(io, bfevd)
        io = IOBuffer()
        report(io, bfevd)
        output = String(take!(io))
        @test occursin("Bayesian FEVD", output)
        @test occursin("Var 1", output)

        # point_estimate / has_uncertainty / uncertainty_bounds
        pe = MacroEconometricModels.point_estimate(bfevd)
        @test pe == bfevd.point_estimate
        @test MacroEconometricModels.has_uncertainty(bfevd) == true
        bounds = MacroEconometricModels.uncertainty_bounds(bfevd)
        @test bounds[1] == bfevd.quantiles[:, :, :, 1]
        @test bounds[2] == bfevd.quantiles[:, :, :, nq]

        # report
        redirect_stdout(devnull) do
            report(bfevd)
        end
        @test true
    end

    # =================================================================
    # Bayesian HD show / table / print_table
    # =================================================================

    @testset "BayesianHistoricalDecomposition report and table" begin
        rng = Xoshiro(7113)  # DGP-01: explicit rng
        # Construct a synthetic BayesianHistoricalDecomposition
        T_eff, n = 50, 2
        nq = 3
        quantiles_arr = randn(rng, T_eff, n, n, nq)
        mean_arr = randn(rng, T_eff, n, n)
        initial_q = randn(rng, T_eff, n, nq)
        initial_m = randn(rng, T_eff, n)
        shocks_m = randn(rng, T_eff, n)
        actual = randn(rng, T_eff, n)
        vars = ["Var 1", "Var 2"]
        shock_names = ["Shock 1", "Shock 2"]
        q_levels = [0.16, 0.5, 0.84]

        bhd = BayesianHistoricalDecomposition{Float64}(
            quantiles_arr, mean_arr, initial_q, initial_m,
            shocks_m, actual, T_eff, vars, shock_names, q_levels, :cholesky, 0, 0, 0
        )

        # show
        io = IOBuffer()
        show(io, bhd)
        output = String(take!(io))
        @test occursin("Bayesian Historical Decomposition", output)
        @test occursin("cholesky", output)
        @test occursin("Var 1", output)

        # long_table & Tables.jl
        df = long_table(bhd)
        @test nrow(df) == T_eff * n * n
        @test Tables.istable(bhd)

        # report(io, bhd)
        io = IOBuffer()
        report(io, bhd)
        output = String(take!(io))
        @test occursin("Bayesian Historical Decomposition", output)

        # point_estimate / has_uncertainty / uncertainty_bounds
        pe = MacroEconometricModels.point_estimate(bhd)
        @test pe == bhd.point_estimate
        @test MacroEconometricModels.has_uncertainty(bhd) == true
        bounds = MacroEconometricModels.uncertainty_bounds(bhd)
        @test bounds[1] == bhd.quantiles[:, :, :, 1]
        @test bounds[2] == bhd.quantiles[:, :, :, nq]

        # report
        redirect_stdout(devnull) do
            report(bhd)
        end
        @test true
    end

    # =================================================================
    # report() coverage for all types
    # =================================================================

    @testset "report() coverage for models and results" begin
        rng = Xoshiro(7114)  # DGP-01: explicit rng
        # --- ARIMA models ---
        y = randn(rng, 200)
        ar_model = estimate_ar(y, 2)
        redirect_stdout(devnull) do
            report(ar_model)
        end
        @test true

        # --- Factor model ---
        X = randn(rng, 100, 10)
        fm = estimate_factors(X, 3)
        redirect_stdout(devnull) do
            report(fm)
        end
        @test true

        # --- ARCH model ---
        arch_m = estimate_arch(randn(rng, 200), 1)
        redirect_stdout(devnull) do
            report(arch_m)
        end
        @test true

        # --- GMM model ---
        n_obs = 200
        data_gmm = randn(rng, n_obs, 3)
        g = (theta, data) -> data[:, 2:3] .* (data[:, 1] .- theta[1])
        gmm_m = estimate_gmm(g, [0.0], data_gmm)
        redirect_stdout(devnull) do
            report(gmm_m)
        end
        @test true

        # --- Unit root test ---
        adf_r = test_adf(cumsum(randn(rng, 200)))
        redirect_stdout(devnull) do
            report(adf_r)
        end
        @test true

        # --- LP model ---
        Y_lp = randn(rng, 100, 3)
        lp_m = estimate_lp(Y_lp, 1, 10)
        redirect_stdout(devnull) do
            report(lp_m)
        end
        @test true

        # --- Volatility forecast ---
        vf = forecast(arch_m, 5)
        redirect_stdout(devnull) do
            report(vf)
        end
        @test true

        # --- ARIMA forecast ---
        af = forecast(ar_model, 5)
        redirect_stdout(devnull) do
            report(af)
        end
        @test true

        # --- LP IRF ---
        lp_irf_r = irf(lp_m)
        redirect_stdout(devnull) do
            report(lp_irf_r)
        end
        @test true

        # --- Auxiliary types ---
        redirect_stdout(devnull) do
            report(MinnesotaHyperparameters())
        end
        @test true
    end

    # =================================================================
    # long_table() and report() for forecast & LP types
    # =================================================================

    @testset "long_table() and report() for VolatilityForecast" begin
        rng = Xoshiro(7115)  # DGP-01: explicit rng
        arch_m = estimate_arch(randn(rng, 200), 1)
        vf = forecast(arch_m, 5)
        df = long_table(vf)
        @test nrow(df) == 5
        @test df.value == vf.forecast
        @test df.lower == vf.ci_lower
        @test df.upper == vf.ci_upper
        io = IOBuffer()
        report(io, vf)
        output = String(take!(io))
        @test occursin("Volatility Forecast", output)
    end

    @testset "long_table() and report() for ARIMAForecast" begin
        rng = Xoshiro(7117)  # DGP-01: explicit rng
        y = randn(rng, 200)
        ar_m = estimate_ar(y, 2)
        af = forecast(ar_m, 5)
        df = long_table(af)
        @test nrow(df) == 5
        @test df.value == af.forecast
        @test df.lower == af.ci_lower
        @test df.upper == af.ci_upper
        io = IOBuffer()
        report(io, af)
        output = String(take!(io))
        @test occursin("Forecast", output)
    end

    @testset "long_table() and report() for FactorForecast" begin
        rng = Xoshiro(7119)  # DGP-01: explicit rng
        X = randn(rng, 100, 10)
        fm = estimate_factors(X, 3)
        fc = forecast(fm, 5)
        df = long_table(fc)
        @test nrow(df) == 5 * 10
        @test Tables.istable(fc)
        io = IOBuffer()
        report(io, fc)
        output = String(take!(io))
        @test occursin("Factor Forecast", output)
    end

    @testset "long_table() and report() for LPImpulseResponse" begin
        rng = Xoshiro(7121)  # DGP-01: explicit rng
        Y_lp = randn(rng, 100, 3)
        lp_m = estimate_lp(Y_lp, 1, 8)
        lp_irf_r = irf(lp_m)
        df = long_table(lp_irf_r)
        @test nrow(df) == (lp_irf_r.horizon + 1) * length(lp_irf_r.response_vars)
        @test Tables.istable(lp_irf_r)
        io = IOBuffer()
        report(io, lp_irf_r)
        output = String(take!(io))
        @test occursin("LP Impulse Response", output)
    end

    # =================================================================
    # refs() Returns String (Issue #16)
    # =================================================================
    @testset "refs() prints to stdout (#530)" begin
        rng = Xoshiro(7123)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        model = estimate_var(Y, 2)

        # one-arg refs() prints (like report()) and returns nothing
        result = sprint(io -> refs(io, model))
        @test result isa String
        @test !isempty(result)
        @test occursin("Sims", result) || occursin("Lütkepohl", result) || length(result) > 10
        @test refs(model) === nothing

        # BibTeX format
        bib = sprint(io -> refs(io, model; format=:bibtex))
        @test bib isa String
        @test occursin("@", bib)

        # Multiple formats
        for fmt in (:text, :bibtex, :html, :latex)
            r = sprint(io -> refs(io, model; format=fmt))
            @test r isa String
            @test !isempty(r)
        end
    end

    # =================================================================
    # report() for VECM
    # =================================================================
    @testset "report(VECMModel)" begin
        rng = Xoshiro(7124)  # DGP-01: explicit rng
        # Rank-1 cointegrated truth (DGP-02 #791) — not independent random
        # walks (rank 1 on those is a misspecification).
        Y = dgp_vecm(rng; T=150).Y
        vecm = estimate_vecm(Y, 2; rank=1)
        redirect_stdout(devnull) do
            report(vecm)
        end
        @test true
    end

    # =================================================================
    # report() for all 5 filter types
    # =================================================================
    @testset "report() for filter types" begin
        rng = Xoshiro(7125)  # DGP-01: explicit rng
        y = cumsum(randn(rng, 200))
        redirect_stdout(devnull) do
            report(filter_hp(y))
            report(filter_hamilton(y))
            report(filter_beveridge_nelson(y))
            report(filter_baxter_king(y))
            report(filter_boosted_hp(y))
        end
        @test true
    end

    # =================================================================
    # report() for VARForecast and BVARForecast
    # =================================================================
    @testset "report() for VARForecast and BVARForecast" begin
        rng = Xoshiro(7126)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        m = estimate_var(Y, 2)
        fc = forecast(m, 5)
        redirect_stdout(devnull) do
            report(fc)
        end
        @test true

        post = estimate_bvar(Y, 2; n_draws=50)
        bfc = forecast(post, 5)
        redirect_stdout(devnull) do
            report(bfc)
        end
        @test true
    end

    # =================================================================
    # report() for LP variants
    # =================================================================
    @testset "report() for LP variants" begin
        rng = Xoshiro(7127)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # LPIVModel
        Z = randn(rng, 100, 1)
        lp_iv = estimate_lp_iv(Y, 1, Z, 8; lags=2)
        redirect_stdout(devnull) do
            report(lp_iv)
        end
        @test true

        # SmoothLPModel
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        redirect_stdout(devnull) do
            report(slp)
        end
        @test true

        # StateLPModel
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        redirect_stdout(devnull) do
            report(state_lp)
        end
        @test true

        # PropensityLPModel
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        redirect_stdout(devnull) do
            report(prop_lp)
        end
        @test true
    end

    # =================================================================
    # report() for StructuralLP, LPForecast, LPFEVD
    # =================================================================
    @testset "show/report for StructuralLP, LPForecast, LPFEVD" begin
        rng = Xoshiro(7128)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        # StructuralLP has show() but no report() — use show() directly
        io = IOBuffer()
        show(io, slp)
        @test length(String(take!(io))) > 0

        lp = estimate_lp(Y, 1, 8; lags=2)
        shock_path = zeros(8); shock_path[1] = 1.0
        lp_fc = forecast(lp, shock_path)
        redirect_stdout(devnull) do
            report(lp_fc)
        end
        @test true

        lp_f = fevd(slp, 8; n_boot=0)
        # LPFEVD has show() but no report() — use show() directly
        io = IOBuffer()
        show(io, lp_f)
        @test length(String(take!(io))) > 0
    end

    # =================================================================
    # show() for LP model types
    # =================================================================
    @testset "show() for LP model types" begin
        rng = Xoshiro(7129)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # LPModel
        lp = estimate_lp(Y, 1, 8; lags=2)
        io = IOBuffer()
        show(io, lp)
        out = String(take!(io))
        @test occursin("Local Projection", out)
        @test occursin("Newey-West", out) || occursin("Jordà", out)

        # LPIVModel
        Z = randn(rng, 100, 1)
        lp_iv = estimate_lp_iv(Y, 1, Z, 8; lags=2)
        io = IOBuffer()
        show(io, lp_iv)
        out = String(take!(io))
        @test occursin("LP-IV", out) || occursin("Stock", out)

        # SmoothLPModel
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        io = IOBuffer()
        show(io, slp)
        out = String(take!(io))
        @test occursin("Smooth LP", out) || occursin("Barnichon", out)

        # StateLPModel
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        io = IOBuffer()
        show(io, state_lp)
        out = String(take!(io))
        @test occursin("State-Dependent", out) || occursin("Auerbach", out)

        # PropensityLPModel
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        io = IOBuffer()
        show(io, prop_lp)
        out = String(take!(io))
        @test occursin("Propensity", out) || occursin("Angrist", out)
    end

    # =================================================================
    # show() for supporting types
    # =================================================================
    @testset "show() for supporting types" begin
        rng = Xoshiro(7130)  # DGP-01: explicit rng
        # ZeroRestriction
        zr = ZeroRestriction(1, 2, 0)
        io = IOBuffer()
        show(io, zr)
        out = String(take!(io))
        @test occursin("ZeroRestriction", out)

        # SignRestriction
        sr = SignRestriction(1, 1, 0, 1)
        io = IOBuffer()
        show(io, sr)
        out = String(take!(io))
        @test occursin("SignRestriction", out)
        @test occursin("+", out)

        # SignRestriction negative
        sr_neg = SignRestriction(1, 1, 0, -1)
        io = IOBuffer()
        show(io, sr_neg)
        out = String(take!(io))
        @test occursin("-", out)

        # SVARRestrictions
        restrictions = SVARRestrictions(
            [zr], [sr], 3, 3
        )
        io = IOBuffer()
        show(io, restrictions)
        out = String(take!(io))
        @test occursin("SVAR Restrictions", out)

        # NeweyWestEstimator (positional args: bandwidth, kernel, prewhiten)
        nw = NeweyWestEstimator(0, :bartlett, false)
        io = IOBuffer()
        show(io, nw)
        out = String(take!(io))
        @test occursin("NeweyWest", out)
        @test occursin("automatic", out)

        # WhiteEstimator
        we = WhiteEstimator()
        io = IOBuffer()
        show(io, we)
        out = String(take!(io))
        @test occursin("White", out)

        # DriscollKraayEstimator (positional args: bandwidth, kernel)
        dk = DriscollKraayEstimator(5, :bartlett)
        io = IOBuffer()
        show(io, dk)
        out = String(take!(io))
        @test occursin("DriscollKraay", out)
        @test occursin("5", out)

        # GMMWeighting (positional args: method, max_iter, tol)
        gw = GMMWeighting{Float64}(:two_step, 100, 1e-6)
        io = IOBuffer()
        show(io, gw)
        out = String(take!(io))
        @test occursin("GMMWeighting", out)
        @test occursin("two_step", out)
    end

    # =================================================================
    # show() for BSplineBasis, StateTransition, PropensityScoreConfig
    # =================================================================
    @testset "show() for BSplineBasis, StateTransition, PropensityScoreConfig" begin
        rng = Xoshiro(7131)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # BSplineBasis - from smooth LP
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        io = IOBuffer()
        show(io, slp.spline_basis)
        out = String(take!(io))
        @test occursin("B-Spline", out)

        # StateTransition - from state LP
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        io = IOBuffer()
        show(io, state_lp.state)
        out = String(take!(io))
        @test occursin("State Transition", out)

        # PropensityScoreConfig - from propensity LP
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        io = IOBuffer()
        show(io, prop_lp.config)
        out = String(take!(io))
        @test occursin("Propensity Score", out)
    end

    # =================================================================
    # refs() comprehensive format and dispatch
    # =================================================================
    @testset "refs() comprehensive format and dispatch" begin
        rng = Xoshiro(7132)  # DGP-01: explicit rng
        # Symbol dispatch
        r = sprint(io -> refs(io, :johansen))
        @test r isa String
        @test !isempty(r)

        # All four formats for various types
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8)
        for fmt in (:text, :latex, :bibtex, :html)
            r = sprint(io -> refs(io, lp; format=fmt))
            @test r isa String
            @test !isempty(r)
        end

        # refs for BVAR posterior
        post = estimate_bvar(Y, 2; n_draws=50)
        r = sprint(io -> refs(io, post))
        @test r isa String
        @test !isempty(r)

        # refs for filter types
        y = cumsum(randn(rng, 200))
        for f in [filter_hp(y), filter_hamilton(y)]
            r = sprint(io -> refs(io, f))
            @test r isa String
            @test !isempty(r)
        end

        # LaTeX format should have \bibitem
        r_latex = sprint(io -> refs(io, estimate_var(Y, 2); format=:latex))
        @test occursin("\\bibitem", r_latex)

        # BibTeX format should have @article or @book
        r_bib = sprint(io -> refs(io, estimate_var(Y, 2); format=:bibtex))
        @test occursin("@article", r_bib) || occursin("@book", r_bib)

        # HTML format should have <p> tags
        r_html = sprint(io -> refs(io, estimate_var(Y, 2); format=:html))
        @test occursin("<p>", r_html)

        # refs for ARIMA models
        ar = estimate_ar(randn(rng, 200), 2)
        r = sprint(io -> refs(io, ar; format=:bibtex))
        @test r isa String
        @test !isempty(r)

        # refs for volatility models
        gm = estimate_garch(randn(rng, 300), 1, 1)
        r = sprint(io -> refs(io, gm))
        @test r isa String
        @test !isempty(r)

        # refs for unit root tests
        adf_r = test_adf(randn(rng, 200))
        r = sprint(io -> refs(io, adf_r))
        @test r isa String
    end

    # =================================================================
    # _delatex() Unicode replacements
    # =================================================================
    @testset "_delatex() Unicode replacements" begin
        rng = Xoshiro(7133)  # DGP-01: explicit rng
        @test MacroEconometricModels._delatex("L\\\"utkepohl") == "Lütkepohl"
        @test MacroEconometricModels._delatex("Jord\\'e") == "Jordé"
        @test MacroEconometricModels._delatex("em---dash") == "em\u2014dash"
        @test MacroEconometricModels._delatex("en--dash") == "en\u2013dash"
        @test MacroEconometricModels._delatex("\\&") == "&"
        @test MacroEconometricModels._delatex("{braces}") == "braces"
    end

    # =================================================================
    # Nowcast show() and report()
    # =================================================================
    @testset "Nowcast show() and report()" begin
        rng = Xoshiro(7134)  # DGP-01: explicit rng
        nM = 4; nQ = 1
        Y_nc = randn(rng, 100, nM + nQ)
        Y_nc[end, end] = NaN

        # NowcastDFM show
        dfm = estimate_nowcast_dfm(Y_nc, nM, nQ; r=2, p=1)
        io = IOBuffer()
        show(io, dfm)
        out = String(take!(io))
        @test occursin("DFM", out) || occursin("Dynamic Factor", out)

        # NowcastResult show
        nr = nowcast(dfm)
        io = IOBuffer()
        show(io, nr)
        out = String(take!(io))
        @test occursin("Nowcast", out)

        # report() for nowcast model and result
        redirect_stdout(devnull) do
            report(dfm)
            report(nr)
        end
        @test true

        # NowcastNews show
        X_old = randn(rng, 100, 5)
        X_old[end, end] = NaN
        X_new = copy(X_old)
        X_new[end, end] = 0.5
        dfm2 = estimate_nowcast_dfm(X_old, 4, 1; r=2, p=1)
        nn = nowcast_news(dfm2, X_old, X_new, 5)
        io = IOBuffer()
        show(io, nn)
        out = String(take!(io))
        @test occursin("News", out) || occursin("Revision", out)
        redirect_stdout(devnull) do
            report(nn)
        end
        @test true
    end

    # =================================================================
    # show(), report(), and long_table() for StructuralLP
    # =================================================================
    @testset "show(), report(), and long_table() for StructuralLP" begin
        rng = Xoshiro(7135)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        io = IOBuffer()
        show(io, slp)
        out = String(take!(io))
        @test occursin("Structural Local Projections", out) || occursin("Structural LP", out)

        io = IOBuffer()
        report(io, slp)
        out = String(take!(io))
        @test length(out) > 0
        @test Tables.istable(slp)
        @test nrow(long_table(slp)) > 0
    end

    # =================================================================
    # show(), report(), and long_table() for LPForecast
    # =================================================================
    @testset "show(), report(), and long_table() for LPForecast" begin
        rng = Xoshiro(7136)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8; lags=2)
        shock_path = zeros(8); shock_path[1] = 1.0
        fc = forecast(lp, shock_path)
        io = IOBuffer()
        show(io, fc)
        out = String(take!(io))
        @test occursin("LP Forecast", out)

        io = IOBuffer()
        report(io, fc)
        out = String(take!(io))
        @test length(out) > 0
        @test Tables.istable(fc)
        @test nrow(long_table(fc)) > 0
    end

    # =================================================================
    # show(), report(), and long_table() for LPFEVD
    # =================================================================
    @testset "show(), report(), and long_table() for LPFEVD" begin
        rng = Xoshiro(7137)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        f = fevd(slp, 8; n_boot=0)
        io = IOBuffer()
        show(io, f)
        out = String(take!(io))
        @test occursin("LP-FEVD", out) || occursin("Gorodnichenko", out)

        io = IOBuffer()
        report(io, f)
        out = String(take!(io))
        @test length(out) > 0
        @test nrow(long_table(f)) > 0

        f2 = fevd(slp, 8; n_boot=20)
        io = IOBuffer()
        report(io, f2)
        out = String(take!(io))
        @test length(out) > 0
        @test nrow(long_table(f2)) > 0
    end

    # =================================================================
    # show() for AriasSVARResult and UhligSVARResult
    # =================================================================
    @testset "show() for AriasSVARResult and UhligSVARResult" begin
        rng = Xoshiro(7138)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        m = estimate_var(Y, 2)

        # Uhlig
        restrictions = SVARRestrictions(
            [ZeroRestriction(1, 2, 0)],
            [SignRestriction(1, 1, 0, 1)],
            3, 3
        )
        uhlig_r = identify_uhlig(m, restrictions, 10)
        io = IOBuffer()
        show(io, uhlig_r)
        out = String(take!(io))
        @test occursin("Mountford-Uhlig", out) || occursin("Uhlig", out)

        # Arias
        restrictions2 = SVARRestrictions(
            ZeroRestriction[],
            [SignRestriction(1, 1, 0, 1)],
            3, 3
        )
        arias_r = identify_arias(m, restrictions2, 10; n_draws=20)
        io = IOBuffer()
        show(io, arias_r)
        out = String(take!(io))
        @test occursin("Arias", out)
    end

    # =================================================================
    # long_table() for BayesianFEVD
    # =================================================================
    @testset "long_table() for BayesianFEVD" begin
        rng = Xoshiro(7139)  # DGP-01: explicit rng
        H, n = 8, 2
        nq = 3
        quantiles_arr = abs.(randn(rng, n, n, H, nq))
        mean_arr = abs.(randn(rng, n, n, H))
        vars = ["Var 1", "Var 2"]
        shocks = ["Shock 1", "Shock 2"]
        q_levels = [0.16, 0.5, 0.84]
        bfevd = BayesianFEVD{Float64}(quantiles_arr, mean_arr, H, vars, shocks, q_levels, 0, 0, 0)

        df = long_table(bfevd)
        @test nrow(df) == H * n * n
        @test :lower in propertynames(df) && :upper in propertynames(df)
    end

    @testset "report() for PVAR types" begin
        rng = Xoshiro(7140)  # DGP-01: explicit rng
        using DataFrames
        df = DataFrame(
            id = repeat(1:10, inner=20),
            time = repeat(1:20, outer=10),
            y1 = randn(rng, 200),
            y2 = randn(rng, 200)
        )
        pd = xtset(df, :id, :time)
        pvar = estimate_pvar(pd, 1)
        redirect_stdout(devnull) do
            report(pvar)
            report(check_stability(pvar))
        end
        @test true
    end

    @testset "report() for DiD types" begin
        rng = Xoshiro(7141)  # DGP-01: explicit rng
        using DataFrames
        n_units, n_periods = 40, 10
        df = DataFrame(
            unit = repeat(1:n_units, inner=n_periods),
            time = repeat(1:n_periods, outer=n_units),
            y = randn(rng, n_units * n_periods),
            treat = repeat(vcat(zeros(Int, n_units÷2), ones(Int, n_units÷2)), inner=n_periods) .*
                    repeat(vcat(zeros(Int, n_periods÷2), ones(Int, n_periods÷2)), outer=n_units)
        )
        pd = xtset(df, :unit, :time)
        did = estimate_did(pd, :y, :treat)
        redirect_stdout(devnull) do
            report(did)
        end
        @test true
    end

    @testset "SID-24 refs and SignIdentifiedSet report" begin
        rng = Xoshiro(7142)  # DGP-01: explicit rng
        Random.seed!(753)
        m = estimate_var(randn(rng, 150, 2), 1)
        chk(irf) = irf[1, 1, 1] > 0
        buf = IOBuffer()
        report(buf, identify_sign(m, chk, 5; store_all=true, max_draws=200, rng=Xoshiro(753)))
        txt = String(take!(buf))
        @test occursin("Accepted", txt) || occursin("sign", lowercase(txt))
        rfast = sprint(io -> refs(io, identify_fastica(m); format=:text))
        @test occursin("Hyvärinen", rfast) || occursin("Hyvarinen", rfast)
        @test !occursin("Lanne, Meitz", rfast)
        rjade = sprint(io -> refs(io, identify_jade(m); format=:text))
        @test occursin("Cardoso", rjade)
        @test !isempty(sprint(io -> refs(io, :garch; format=:text)))
    end

    @testset "SID-24 statistical report ends with B₀ _coef_table" begin
        rng = Xoshiro(7143)  # DGP-01: explicit rng
        Random.seed!(753)
        m = estimate_var(randn(rng, 120, 2), 1)
        statistical = (
            identify_fastica(m),
            identify_student_t(m; max_iter=40),
            identify_gmm_moments(m; moments=:coskewness, n_starts=1,
                                 rng=Xoshiro(753)),
        )
        for r in statistical
            @test hasmethod(report, Tuple{IO, typeof(r)})
            txt = sprint(report, r)
            @test occursin("Structural Impact Matrix", txt)
            @test occursin("Std.Err.", txt)
            @test occursin("B₀", txt) || occursin("B0", txt)
            last_title = findlast("Structural Impact Matrix", txt)
            @test last_title !== nothing
            @test last_title.start > 1   # spec table precedes the B₀ coef table
        end
        # Heteroskedastic family: dummy with SEs so z/p populate when present.
        B0 = [1.0 0.2; 0.1 1.0]
        se = [0.05 0.04; 0.03 0.06]
        I2 = Matrix{Float64}(I, 2, 2)
        ms = MarkovSwitchingSVARResult{Float64}(
            B0, I2, [I2, 2 .* I2], [[1.0, 1.0], [2.0, 0.5]],
            fill(0.5, 8, 2), [0.9 0.1; 0.1 0.9], -10.0, true, 3, 2,
            se, Matrix{Float64}(I, 3, 3), 0.8, randn(rng, 8, 2), ["Shock 1", "Shock 2"])
        txt_ms = sprint(report, ms)
        @test occursin("Structural Impact Matrix (B₀)", txt_ms)
        @test occursin("Std.Err.", txt_ms)
        @test findlast("Structural Impact Matrix", txt_ms).start >
              findfirst("Markov-Switching", txt_ms).start
    end

    @testset "RPT-05 tri-backend display & invariants (#975)" begin
        rng = Xoshiro(97501)

        # KhanThomasSteadyState: Converged printed ONCE as Yes/No
        fs = khan_thomas_example(; n_k=10, n_eps=2)
        kt_ss = khan_thomas_steady_state(fs; max_iter=8, tol=1e-3, vfi_tol=1e-4, vfi_max_iter=40)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, kt_ss)
            end
            @test length(collect(eachmatch(r"\bConverged\b", s))) == 1
            @test occursin(r"Converged.*?(?:Yes|No)"s, s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # IntermediarySteadyState
        isys = IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=15, n_xi=2)
        iss = intermediary_steady_state(isys; tol=5e-3, max_iter=10, pe_max_iter=60, pe_tol=1e-4)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, iss)
            end
            @test occursin(r"Converged.*?(?:Yes|No)"s, s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # KalmanSmootherResult
        ks = KalmanSmootherResult(
            randn(rng, 2, 10), zeros(2, 2, 10), randn(rng, 1, 10),
            randn(rng, 2, 10), zeros(2, 2, 10), randn(rng, 2, 10), zeros(2, 2, 10),
            -42.12345678901234)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, ks)
            end
            @test occursin("Kalman Smoother Result", s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # StateSpaceModel (fitted + unfitted)
        ssm = estimate_local_level(load_example(:nile))
        ssm_spec = StateSpaceModel(reshape([1.0], 1, 1), reshape([1.0], 1, 1),
                                   reshape([1.0], 1, 1), reshape([1.0], 1, 1))
        for obj in (ssm, ssm_spec), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, obj)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # BayesianDSGESimulation
        pe = reshape(collect(1.0:12.0), 4, 3)
        bsim = MacroEconometricModels.BayesianDSGESimulation{Float64}(
            cat(pe .- 1, pe, pe .+ 1; dims=3), pe, 4,
            ["y", "pi", "r"], [0.16, 0.5, 0.84], zeros(10, 4, 3))
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, bsim)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # SVARRestrictions & SignIdentifiedSet
        restr = SVARRestrictions([ZeroRestriction(1, 2, 0)], [SignRestriction(1, 1, 0, 1)], 2, 2)
        restr_empty = SVARRestrictions(2)
        m_var = estimate_var(randn(rng, 100, 2), 1)
        sis = identify_sign(m_var, ir -> ir[1, 1, 1] > 0, 4; store_all=true, max_draws=50, rng=rng)
        for obj in (restr, restr_empty, sis), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, obj)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # PanelUnitRootSummary
        pur = panel_unit_root_summary(randn(rng, 50, 12); r=1)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, pur)
            end
            @test occursin("Panel Unit Root Test Battery", s)
            @test !occursin("═", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end
    end

    @testset "API-06 (#1028): Pillar 10 Reporting Contract" begin
        rng = Xoshiro(10282)

        # 1. refs() strict format validation (4 canonical formats only)
        for fmt in (:text, :latex, :html, :bibtex)
            s = sprint(io -> refs(io, :garch; format=fmt))
            @test !isempty(strip(s))
        end
        for bad_fmt in (:apa, :plain, :bogus)
            @test_throws ArgumentError refs(IOBuffer(), :garch; format=bad_fmt)
        end

        # 2. warranty(io) & conditions(io) write to IO and return nothing
        io_w = IOBuffer()
        @test warranty(io_w) === nothing
        @test occursin("WARRANTY", uppercase(String(take!(io_w))))
        io_c = IOBuffer()
        @test conditions(io_c) === nothing
        cond_txt = uppercase(String(take!(io_c)))
        @test occursin("CONVEYING", cond_txt) && occursin("LICENSE", cond_txt)

        # 3. 0-based IRF horizons in long_table
        Y = randn(rng, 100, 2)
        m_var = estimate_var(Y, 1)
        ir = irf(m_var, 6)
        @test Set(long_table(ir).horizon) == Set(0:5)
        birf = BayesianImpulseResponse{Float64}(
            zeros(6, 2, 2, 3), zeros(6, 2, 2), 6,
            ["y1", "y2"], ["s1", "s2"], [0.16, 0.5, 0.84], nothing, 0, 0, 0,
        )
        @test Set(long_table(birf).horizon) == Set(0:5)

        # 4. AbstractForecastResult point_estimate / has_uncertainty / uncertainty_bounds
        fc_v = forecast(m_var, 4)
        @test MacroEconometricModels.point_estimate(fc_v) == fc_v.forecast
        @test MacroEconometricModels.has_uncertainty(fc_v) isa Bool
        if MacroEconometricModels.has_uncertainty(fc_v)
            b = MacroEconometricModels.uncertainty_bounds(fc_v)
            @test b !== nothing && b[1] == fc_v.ci_lower && b[2] == fc_v.ci_upper
        end

        # 5. Counterfactual report(io, x; repro=true) + point_estimate/has_uncertainty/uncertainty_bounds
        H = 6
        ce = PolicyCausalEffects(outcomes=[:u], instruments=[:r],
                                 Theta_x=[randn(rng, H, 2)], Theta_z=[randn(rng, H, 2)])
        bp = MacroEconometricModels.BaselinePath{Float64}([:u], [:r], [randn(rng, H)], [zeros(H)],
                                                          nothing, nothing, H, "base")
        rule = inflation_target_rule(H; pi_var=:u, outcomes=[:u], instruments=[:r])
        pc = MacroEconometricModels._suppress_warnings() do
            counterfactual_rule(bp, ce, rule)
        end
        io_pc = IOBuffer()
        @test report(io_pc, pc; repro=true) === nothing
        @test !isempty(String(take!(io_pc)))
        for obj in (ce, bp, pc)
            @test MacroEconometricModels.point_estimate(obj) !== nothing
            @test MacroEconometricModels.has_uncertainty(obj) == false
            @test MacroEconometricModels.uncertainty_bounds(obj) === nothing
        end
    end

end
