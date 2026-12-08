# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Miscellaneous coverage tests for MacroEconometricModels.jl
# Targets small coverage gaps in:
#   - src/data/summary_stats.jl (CrossSectionData dispatch, all-NaN, single-obs)
#   - src/filters/boosted_hp.jl (ADF never-reject path, zero-variance IC)
#   - src/arima/estimation.jl (css_mle method, unknown method, Yule-Walker catch, MLE SE catch)
#   - src/bvar/types.jl (size dim=3 error, BVARForecast show with :median)

@testset "Misc Coverage Tests" begin

    # =========================================================================
    # 1. src/data/summary_stats.jl — CrossSectionData dispatch
    # =========================================================================
    @testset "describe_data(CrossSectionData)" begin
        X = randn(Random.Xoshiro(1443), 50, 3)
        cs = CrossSectionData(X; varnames=["x1", "x2", "x3"])
        s = describe_data(cs)
        @test s isa MacroEconometricModels.DataSummary
        @test s.n_vars == 3
        @test s.T_obs == 50
        @test s.frequency == MacroEconometricModels.Other
        @test all(s.n .== 50)
        # Trigger show
        str = sprint(show, s)
        @test occursin("Summary Statistics", str)
    end

    # =========================================================================
    # 2. src/data/summary_stats.jl — all-NaN column
    # =========================================================================
    @testset "describe_data with all-NaN column" begin
        Y = randn(Random.Xoshiro(1444), 30, 3)
        Y[:, 2] .= NaN  # entire column is NaN
        ts = TimeSeriesData(Y; varnames=["a", "b_nan", "c"])
        s = describe_data(ts)
        @test s.n[2] == 0           # no finite observations
        @test isnan(s.mean[2])
        @test isnan(s.std[2])
        @test isnan(s.min[2])
        @test isnan(s.max[2])
        @test isnan(s.skewness[2])
        @test isnan(s.kurtosis[2])
        # Other columns should be fine
        @test s.n[1] == 30
        @test s.n[3] == 30
    end

    # =========================================================================
    # 3. src/data/summary_stats.jl — single-observation column (nf == 1)
    # =========================================================================
    @testset "describe_data with single-observation column" begin
        Y = fill(NaN, 20, 2)
        Y[5, 1] = 3.14     # only one finite value in column 1
        Y[:, 2] .= randn(Random.Xoshiro(1445), 20)  # normal column
        ts = TimeSeriesData(Y; varnames=["single_obs", "normal"])
        s = describe_data(ts)
        @test s.n[1] == 1
        @test s.std[1] == 0.0       # nf == 1 -> std = 0.0
        @test s.mean[1] == 3.14
        @test s.min[1] == 3.14
        @test s.max[1] == 3.14
        @test s.skewness[1] == 0.0  # nf <= 2 -> skewness = 0.0
        @test s.kurtosis[1] == 0.0  # nf <= 2 -> kurtosis = 0.0
    end

    # =========================================================================
    # 4. src/data/summary_stats.jl — two observations (nf == 2, s > 0)
    # =========================================================================
    @testset "describe_data with two-observation column" begin
        Y = fill(NaN, 20, 2)
        Y[3, 1] = 1.0
        Y[7, 1] = 5.0  # two finite values, std > 0 but nf <= 2
        Y[:, 2] .= randn(Random.Xoshiro(1446), 20)
        ts = TimeSeriesData(Y; varnames=["two_obs", "normal"])
        s = describe_data(ts)
        @test s.n[1] == 2
        @test s.skewness[1] == 0.0  # nf <= 2 -> 0.0
        @test s.kurtosis[1] == 0.0
    end

    # =========================================================================
    # 5. src/filters/boosted_hp.jl — ADF stopping where ADF never rejects
    # =========================================================================
    @testset "filter_boosted_hp ADF never rejects" begin
        # Tiny alpha in (0, 1) makes rejection (pval < alpha) impossible on a
        # strong random walk, so the filter must run to max_iter and keep the
        # last iteration — this pins the "ADF never rejected" branch.
        rng = Random.Xoshiro(42)
        y = cumsum(randn(rng, 200))  # strong unit root
        @test_throws ArgumentError filter_boosted_hp(y; stopping=:adf, max_iter=3, alpha=0.0)
        result = filter_boosted_hp(y; stopping=:adf, max_iter=3, alpha=1e-12)
        @test result isa MacroEconometricModels.BoostedHPFilterResult
        # When ADF never rejects, all p-values >= alpha, so it uses last iteration
        @test result.iterations == 3
        @test length(result.adf_pvalues) == 3
        @test all(p -> p >= 0.0, result.adf_pvalues)
    end

    # =========================================================================
    # 6. src/filters/boosted_hp.jl — zero-variance edge case in _phillips_shi_ic
    # =========================================================================
    @testset "filter_boosted_hp zero variance in _phillips_shi_ic" begin
        # A constant series: var(cycle) = 0 after HP filter
        y = fill(5.0, 100)
        # BIC stopping: var_cyc_hp will be 0, triggering var_hp <= 0 -> Inf path
        result = filter_boosted_hp(y; stopping=:bic)
        @test result isa MacroEconometricModels.BoostedHPFilterResult
        # With constant input, HP filter gives trend = input, cycle = 0
        @test all(abs.(result.cycle) .< 1e-10)
    end

    # =========================================================================
    # 7. src/arima/estimation.jl — estimate_arma with :css_mle method
    # =========================================================================
    @testset "estimate_arma css_mle method" begin
        rng = Random.Xoshiro(1234)
        y = randn(rng, 200)
        m = estimate_arma(y, 1, 1; method=:css_mle)
        @test m isa ARMAModel
        @test m.method == :css_mle
        @test length(m.phi) == 1
        @test length(m.theta) == 1
        @test m.loglik < 0  # T159: ARMA Gaussian ll on randn data (seed-fixed; negative w.h.p. — verified by green run)
    end

    # =========================================================================
    # 8. src/arima/estimation.jl — estimate_arma with unknown method
    # =========================================================================
    @testset "estimate_arma unknown method" begin
        y = randn(Random.Xoshiro(1447), 100)
        @test_throws ArgumentError estimate_arma(y, 1, 1; method=:unknown)
    end

    # =========================================================================
    # 9. src/arima/estimation.jl — _yule_walker catch path (singular system)
    # =========================================================================
    @testset "_yule_walker singular fallback" begin
        # A constant series has zero autocorrelation -> singular Toeplitz matrix
        y_const = fill(3.0, 100)
        phi = MacroEconometricModels._yule_walker(y_const, 2)
        @test length(phi) == 2
        # Fallback is a finite small INIT for the optimizer (not a fabricated fit); the
        # catch is narrowed so a genuine singular system still hits it.
        # T159: kept — finiteness IS the fallback contract (small init, not a fit).
        @test all(isfinite, phi)
    end

    @testset "_suppress_warnings surfaces @error, hides @warn/@info (#244)" begin
        logger = Test.TestLogger()
        Base.CoreLogging.with_logger(logger) do
            MacroEconometricModels._suppress_warnings() do
                @warn "hidden warning"
                @error "surfaced error"
                @info "hidden info"
            end
        end
        levels = [r.level for r in logger.logs]
        @test Base.CoreLogging.Error in levels          # @error survives
        @test !(Base.CoreLogging.Warn in levels)        # @warn suppressed
        @test !(Base.CoreLogging.Info in levels)        # @info suppressed
        @test any(r -> occursin("surfaced error", string(r.message)), logger.logs)
    end

    # =========================================================================
    # 10. src/arima/estimation.jl — _arima_mle_stderror catch path
    # =========================================================================
    @testset "_arima_mle_stderror Hessian catch" begin
        # Estimate an MA(1) with near-degenerate data to stress the Hessian
        rng = Random.Xoshiro(777)
        y = randn(rng, 50)
        m = estimate_ma(y, 1; method=:mle)
        # Even if Hessian is well-conditioned, stderror should return finite values
        se = stderror(m)
        @test length(se) == 2  # c + theta
        @test all(isfinite, se)
        @test all(se .>= 0)  # T159: standard errors (exact, by construction)

        # Force the catch path by testing with a very short series
        # where MLE may produce a near-singular Hessian
        y_short = randn(rng, 15)
        m_short = estimate_ma(y_short, 1; method=:css)
        # stderror uses _arima_mle_stderror regardless — test it completes
        se_short = stderror(m_short)
        @test length(se_short) == 2
    end

    # =========================================================================
    # 11. src/bvar/types.jl — size(post, 3) error
    # =========================================================================
    @testset "BVARPosterior size dim=3 error" begin
        Y = randn(Random.Xoshiro(1448), 100, 3)
        post = estimate_bvar(Y, 2; n_draws=50, seed=1448)
        @test size(post, 1) == 50
        @test length(post) == 50
        @test_throws ArgumentError size(post, 3)
    end

    # =========================================================================
    # 12. src/bvar/types.jl — BVARForecast show with :median point estimate
    # =========================================================================
    @testset "BVARForecast show with :median" begin
        Y = randn(Random.Xoshiro(1449), 100, 2)
        post = estimate_bvar(Y, 2; n_draws=50, varnames=["GDP", "INF"], seed=1449)
        fc = forecast(post, 5; point_estimate=:median)
        @test fc isa MacroEconometricModels.BVARForecast
        @test fc.point_estimate == :median
        str = sprint(show, fc)
        @test occursin("Post. Median", str)
        @test occursin("GDP", str)
        @test occursin("INF", str)
    end

    # =========================================================================
    # 13. src/bvar/types.jl — BVARForecast show with :mean point estimate
    # =========================================================================
    @testset "BVARForecast show with :mean" begin
        Y = randn(Random.Xoshiro(1450), 100, 2)
        post = estimate_bvar(Y, 2; n_draws=50, varnames=["X1", "X2"], seed=1450)
        fc = forecast(post, 3; point_estimate=:mean)
        @test fc.point_estimate == :mean
        str = sprint(show, fc)
        @test occursin("Post. Mean", str)
    end

    @testset "particle-filter kron buffer bounds guards (#254 G-19)" begin
        kb  = MacroEconometricModels._fill_kron_buffer!
        kb3 = MacroEconometricModels._fill_kron3_buffer!
        V = randn(Random.Xoshiro(1451), 3, 4)  # nv=3, N=4
        # correctly sized buffers do not throw
        @test (kb(zeros(9, 4), V, 3);  true)  # nv^2 = 9
        @test (kb3(zeros(27, 4), V, 3); true) # nv^3 = 27
        # mis-sized buffers raise a clean DimensionMismatch instead of corrupting memory
        @test_throws DimensionMismatch kb(zeros(4, 4), V, 3)     # too few rows
        @test_throws DimensionMismatch kb(zeros(9, 2), V, 3)     # too few cols
        @test_throws DimensionMismatch kb(zeros(9, 4), randn(Random.Xoshiro(1452), 2, 4), 3)  # V too small
        @test_throws DimensionMismatch kb3(zeros(10, 4), V, 3)
    end

end
