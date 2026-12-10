# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels, Test, LinearAlgebra, Statistics, Random, DataFrames
import Tables

const M = MacroEconometricModels

function _capture_report(xs...)
    buf = IOBuffer()
    for x in xs
        try
            report(buf, x)
        catch e
            e isa MethodError || rethrow()
            show(buf, MIME("text/plain"), x)
        end
    end
    return String(take!(buf))
end

@testset "Summary Tables — Core Models & Forecasts" begin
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


    @testset "summary.jl — report(VECMModel)" begin
        rng = Random.Xoshiro(9030)
        Y = cumsum(randn(rng, 150, 3), dims=1)
        vecm = estimate_vecm(Y, 2; rank=1)
        @test !isempty(_capture_report(vecm))
    end

    @testset "summary.jl — report(VECMForecast)" begin
        rng = Random.Xoshiro(9031)
        Y = cumsum(randn(rng, 150, 3), dims=1)
        vecm = estimate_vecm(Y, 2; rank=1)
        fc = forecast(vecm, 10)
        @test !isempty(_capture_report(fc))
    end

    @testset "summary.jl — report(ARIMA)" begin
        rng = Random.Xoshiro(9033)
        y = randn(rng, 200)
        ar = estimate_ar(y, 2)
        @test !isempty(_capture_report(ar))
    end

    @testset "summary.jl — report(FactorModel)" begin
        rng = Random.Xoshiro(9034)
        X = randn(rng, 100, 10)
        fm = estimate_factors(X, 3)
        @test !isempty(_capture_report(fm))
    end

    @testset "summary.jl — report(GARCHModel)" begin
        rng = Random.Xoshiro(9035)
        y = randn(rng, 500)
        m = estimate_garch(y, 1, 1)
        @test !isempty(_capture_report(m))
    end

    @testset "summary.jl — report(filter types)" begin
        rng = Random.Xoshiro(9036)
        y = cumsum(randn(rng, 200))
        @test !isempty(_capture_report(filter_hp(y), filter_hamilton(y),
                                       filter_beveridge_nelson(y), filter_baxter_king(y),
                                       filter_boosted_hp(y)))
    end

    @testset "summary.jl — report(IRF/FEVD/HD)" begin
        rng = Random.Xoshiro(9037)
        Y = randn(rng, 100, 3)
        m = estimate_var(Y, 2)
        irf_r = irf(m, 8)
        fevd_r = fevd(m, 8)
        hd_r = historical_decomposition(m, size(m.Y, 1) - m.p)
        @test !isempty(_capture_report(irf_r, fevd_r, hd_r))
    end

    @testset "summary.jl — report(BVARPosterior)" begin
        rng = Random.Xoshiro(9039)
        Y = randn(rng, 100, 3)
        post = estimate_bvar(Y, 2; n_draws=25)
        @test !isempty(_capture_report(post))
    end

    @testset "summary.jl — report(GMM)" begin
        rng = Random.Xoshiro(9040)
        data_gmm = randn(rng, 200, 3)
        g = (theta, data) -> data[:, 2:3] .* (data[:, 1] .- theta[1])
        gmm_m = estimate_gmm(g, [0.0], data_gmm)
        @test !isempty(_capture_report(gmm_m))
    end

    @testset "summary.jl — report(VECMGrangerResult)" begin
        rng = Random.Xoshiro(9041)
        Y = cumsum(randn(rng, 150, 3), dims=1)
        vecm = estimate_vecm(Y, 2; rank=1)
        gc = test_granger(vecm, 1, 2)
        @test !isempty(_capture_report(gc))
    end

    @testset "summary.jl — point_estimate/has_uncertainty/uncertainty_bounds" begin
        rng = Random.Xoshiro(9042)
        Y = randn(rng, 100, 2)
        m = estimate_var(Y, 2)

        # ImpulseResponse without CI
        irf_no = irf(m, 8)
        @test M.point_estimate(irf_no) == irf_no.values
        @test M.has_uncertainty(irf_no) == false
        @test M.uncertainty_bounds(irf_no) === nothing

        # ImpulseResponse with CI
        irf_ci = irf(m, 8; ci_method=:bootstrap, n_boot=50)
        @test M.point_estimate(irf_ci) == irf_ci.values
        @test M.has_uncertainty(irf_ci) == true
        bounds = M.uncertainty_bounds(irf_ci)
        @test bounds !== nothing
        @test bounds[1] == irf_ci.ci_lower

        # FEVD
        fevd_r = fevd(m, 8)
        @test M.point_estimate(fevd_r) == fevd_r.proportions
        @test M.has_uncertainty(fevd_r) == false

        # HD
        hd_r = historical_decomposition(m, size(m.Y, 1) - m.p)
        @test M.point_estimate(hd_r) == hd_r.contributions
        @test M.has_uncertainty(hd_r) == false
    end

    @testset "summary.jl — Bayesian point_estimate/uncertainty_bounds" begin
        rng = Random.Xoshiro(9043)
        Y = randn(rng, 100, 2)
        post = estimate_bvar(Y, 2; n_draws=25)

        birf = irf(post, 8)
        @test M.point_estimate(birf) == birf.point_estimate
        @test M.has_uncertainty(birf) == true
        bb = M.uncertainty_bounds(birf)
        @test bb !== nothing

        bfevd = fevd(post, 8)
        @test M.point_estimate(bfevd) == bfevd.point_estimate
        @test M.has_uncertainty(bfevd) == true

        bhd = historical_decomposition(post, size(Y, 1) - 2)
        @test M.point_estimate(bhd) == bhd.point_estimate
        @test M.has_uncertainty(bhd) == true
    end
end
