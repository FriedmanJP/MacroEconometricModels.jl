# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using Statistics
using LinearAlgebra
using SparseArrays

@testset "Time Series Filters" begin

    # =============================================================================
    # HP Filter
    # =============================================================================
    @testset "HP Filter" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))

        @testset "basic functionality" begin
            r = filter_hp(y)
            @test r isa HPFilterResult{Float64}
            @test length(r.trend) == 200
            @test length(r.cycle) == 200
            @test r.lambda == 1600.0
            @test r.T_obs == 200
            # Trend + cycle = original
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "lambda = 0 => trend = y" begin
            r = filter_hp(y; lambda=0.0)
            @test r.trend ≈ y
            @test all(abs.(r.cycle) .< 1e-12)
        end

        @testset "large lambda => near-linear trend" begin
            r = filter_hp(y; lambda=1e10)
            # Trend should be approximately linear
            trend_diff2 = diff(diff(r.trend))
            @test maximum(abs.(trend_diff2)) < 0.1
        end

        @testset "different lambda values" begin
            r6 = filter_hp(y; lambda=6.25)
            r1600 = filter_hp(y; lambda=1600.0)
            r129600 = filter_hp(y; lambda=129600.0)
            # Higher lambda => smoother trend => larger cycle variance
            @test std(r6.cycle) < std(r1600.cycle)
            @test std(r1600.cycle) < std(r129600.cycle)
        end

        @testset "accessors" begin
            r = filter_hp(y)
            @test trend(r) === r.trend
            @test cycle(r) === r.cycle
        end

        @testset "Float32 input" begin
            y32 = Float32.(y)
            r = filter_hp(y32)
            @test r isa HPFilterResult{Float32}
            @test r.trend .+ r.cycle ≈ y32
        end

        @testset "Integer input (fallback)" begin
            yi = round.(Int, y .* 10)
            r = filter_hp(yi)
            @test r isa HPFilterResult{Float64}
        end

        @testset "edge cases" begin
            @test_throws ArgumentError filter_hp([1.0, 2.0])  # too short
            @test_throws ArgumentError filter_hp(y; lambda=-1.0)  # negative lambda
        end

        @testset "display" begin
            r = filter_hp(y)
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Hodrick-Prescott", s)
            @test occursin("Lambda", s)
        end

        @testset "report" begin
            r = filter_hp(y)
            # report() delegates to show(), so just test show works
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Hodrick-Prescott", s)
        end

        @testset "refs" begin
            r = filter_hp(y)
            io = IOBuffer()
            refs(io, r)
            s = String(take!(io))
            @test occursin("Hodrick", s)
        end
    end

    # =============================================================================
    # Hamilton Filter
    # =============================================================================
    @testset "Hamilton Filter" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))

        @testset "basic functionality" begin
            r = filter_hamilton(y)
            @test r isa HamiltonFilterResult{Float64}
            @test r.h == 8
            @test r.p == 4
            @test r.T_obs == 200
            # Effective length: T - h - p + 1 = 200 - 8 - 4 + 1 = 189
            @test length(r.cycle) == 189
            @test length(r.trend) == 189
            @test r.valid_range == 12:200
            @test length(r.beta) == 5  # intercept + 4 lags
        end

        @testset "trend + cycle = y at valid range" begin
            r = filter_hamilton(y)
            @test r.trend .+ r.cycle ≈ y[r.valid_range]
        end

        @testset "OLS correctness" begin
            r = filter_hamilton(y; h=2, p=2)
            # Check that residuals are orthogonal to regressors
            n_eff = length(r.cycle)
            X = hcat(ones(n_eff), [y[t] for t in (r.valid_range.start - 2):(r.valid_range.stop - 2)],
                     [y[t] for t in (r.valid_range.start - 3):(r.valid_range.stop - 3)])
            @test norm(X' * r.cycle) < 1e-8 * n_eff
        end

        @testset "custom h and p" begin
            r = filter_hamilton(y; h=24, p=12)
            @test r.h == 24
            @test r.p == 12
            @test length(r.cycle) == 200 - 24 - 12 + 1
        end

        @testset "accessors" begin
            r = filter_hamilton(y)
            @test trend(r) === r.trend
            @test cycle(r) === r.cycle
        end

        @testset "Float32 input" begin
            y32 = Float32.(y)
            r = filter_hamilton(y32)
            @test r isa HamiltonFilterResult{Float32}
        end

        @testset "Integer input (fallback)" begin
            yi = round.(Int, y .* 10)
            r = filter_hamilton(yi)
            @test r isa HamiltonFilterResult{Float64}
        end

        @testset "edge cases" begin
            @test_throws ArgumentError filter_hamilton(y; h=0)
            @test_throws ArgumentError filter_hamilton(y; p=0)
            @test_throws ArgumentError filter_hamilton(ones(10); h=8, p=4)  # too short
        end

        @testset "display" begin
            r = filter_hamilton(y)
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Hamilton", s)
            @test occursin("2018", s)
        end

        @testset "refs" begin
            r = filter_hamilton(y)
            io = IOBuffer()
            refs(io, r)
            s = String(take!(io))
            @test occursin("Hamilton", s)
        end
    end

    # =============================================================================
    # Beveridge-Nelson Decomposition
    # =============================================================================
    @testset "Beveridge-Nelson" begin
        rng = Xoshiro(42)

        @testset "basic functionality" begin
            # Random walk + stationary AR(1)
            y = cumsum(randn(rng, 200)) + 0.3 * sin.(2π * (1:200) / 20)
            r = filter_beveridge_nelson(y)
            @test r isa BeveridgeNelsonFilterResult{Float64}
            @test length(r.trend) == 200
            @test length(r.cycle) == 200
            @test r.T_obs == 200
            @test r.arima_order[2] == 1  # d = 1
            # trend + cycle = y
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "manual order" begin
            y = cumsum(randn(rng, 200))
            r = filter_beveridge_nelson(y; p=2, q=1)
            @test r.arima_order == (2, 1, 1)
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "pure random walk (p=0, q=0 white noise differences)" begin
            rng = Xoshiro(123)
            y = cumsum(randn(rng, 200))
            r = filter_beveridge_nelson(y; p=0, q=0)
            # When Δy is white noise, cycle = 0, trend = y
            @test r.trend ≈ y
            @test all(abs.(r.cycle) .< 1e-10)
            @test r.long_run_multiplier ≈ 1.0
        end

        @testset "accessors" begin
            y = cumsum(randn(rng, 200))
            r = filter_beveridge_nelson(y; p=1, q=0)
            @test trend(r) === r.trend
            @test cycle(r) === r.cycle
        end

        @testset "Float32 input" begin
            y = Float32.(cumsum(randn(rng, 200)))
            # auto_arima may fail with Float32 in some cases, use manual order
            r = filter_beveridge_nelson(y; p=1, q=0)
            @test r isa BeveridgeNelsonFilterResult{Float32}
        end

        @testset "Integer input (fallback)" begin
            yi = round.(Int, cumsum(randn(rng, 200)) .* 10)
            r = filter_beveridge_nelson(yi; p=1, q=0)
            @test r isa BeveridgeNelsonFilterResult{Float64}
        end

        @testset "edge cases" begin
            @test_throws ArgumentError filter_beveridge_nelson(ones(5))  # too short
            @test_throws ArgumentError filter_beveridge_nelson(ones(200); max_terms=0)
        end

        @testset "display" begin
            y = cumsum(randn(rng, 200))
            r = filter_beveridge_nelson(y; p=1, q=0)
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Beveridge-Nelson", s)
        end

        @testset "refs" begin
            y = cumsum(randn(rng, 200))
            r = filter_beveridge_nelson(y; p=1, q=0)
            io = IOBuffer()
            refs(io, r)
            s = String(take!(io))
            @test occursin("Beveridge", s)
        end
    end

    # =============================================================================
    # Baxter-King Band-Pass Filter
    # =============================================================================
    @testset "Baxter-King" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))

        @testset "basic functionality" begin
            r = filter_baxter_king(y)
            @test r isa BaxterKingFilterResult{Float64}
            @test r.pl == 6
            @test r.pu == 32
            @test r.K == 12
            @test r.T_obs == 200
            @test length(r.cycle) == 200 - 2 * 12  # 176
            @test length(r.trend) == 176
            @test r.valid_range == 13:188
        end

        @testset "trend + cycle = y at valid range" begin
            r = filter_baxter_king(y)
            @test r.trend .+ r.cycle ≈ y[r.valid_range]
        end

        @testset "weights sum to approximately zero" begin
            r = filter_baxter_king(y)
            # a_0 + 2 * sum(a_1:a_K) should be approximately 0
            total = r.weights[1] + 2 * sum(r.weights[2:end])
            @test abs(total) < 1e-10
        end

        @testset "sinusoid passthrough" begin
            # Create a pure sinusoid in the passband
            t = 1:300
            # Period = 16 quarters (in [6, 32] band) => should pass through
            y_sin = sin.(2π .* t ./ 16)
            r = filter_baxter_king(y_sin; K=12)
            # Filtered cycle should retain most of the signal
            @test cor(r.cycle, y_sin[r.valid_range]) > 0.9
        end

        @testset "sinusoid rejection" begin
            # Create a pure sinusoid outside the passband
            t = 1:300
            # Period = 3 quarters (outside [6, 32] band) => should be attenuated
            y_sin = sin.(2π .* t ./ 3)
            r = filter_baxter_king(y_sin; K=12)
            # Cycle amplitude should be very small relative to input
            @test std(r.cycle) / std(y_sin) < 0.2
        end

        @testset "custom parameters" begin
            r = filter_baxter_king(y; pl=2, pu=8, K=6)
            @test r.pl == 2
            @test r.pu == 8
            @test r.K == 6
            @test length(r.cycle) == 200 - 12
        end

        @testset "accessors" begin
            r = filter_baxter_king(y)
            @test trend(r) === r.trend
            @test cycle(r) === r.cycle
        end

        @testset "Float32 input" begin
            y32 = Float32.(y)
            r = filter_baxter_king(y32)
            @test r isa BaxterKingFilterResult{Float32}
        end

        @testset "Integer input (fallback)" begin
            yi = round.(Int, y .* 10)
            r = filter_baxter_king(yi)
            @test r isa BaxterKingFilterResult{Float64}
        end

        @testset "edge cases" begin
            @test_throws ArgumentError filter_baxter_king(y; pl=1)  # pl < 2
            @test_throws ArgumentError filter_baxter_king(y; pl=32, pu=6)  # pu <= pl
            @test_throws ArgumentError filter_baxter_king(y; K=0)  # K < 1
            @test_throws ArgumentError filter_baxter_king(ones(20); K=12)  # too short
        end

        @testset "display" begin
            r = filter_baxter_king(y)
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Baxter-King", s)
        end

        @testset "refs" begin
            r = filter_baxter_king(y)
            io = IOBuffer()
            refs(io, r)
            s = String(take!(io))
            @test occursin("Baxter", s)
        end
    end

    # =============================================================================
    # Boosted HP Filter
    # =============================================================================
    @testset "Boosted HP" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))

        @testset "BIC stopping" begin
            r = filter_boosted_hp(y; stopping=:bic)
            @test r isa BoostedHPFilterResult{Float64}
            @test length(r.trend) == 200
            @test length(r.cycle) == 200
            @test r.lambda == 1600.0
            @test r.stopping == :bic
            @test r.iterations >= 1
            @test length(r.bic_path) >= 1
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "ADF stopping" begin
            r = filter_boosted_hp(y; stopping=:adf, alpha=0.10)
            @test r.stopping == :adf
            @test length(r.adf_pvalues) >= 1
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "fixed stopping" begin
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=5)
            @test r.stopping == :fixed
            @test r.iterations == 5
            @test r.trend .+ r.cycle ≈ y
        end

        @testset "matches HP at iter 1 approximately" begin
            hp_r = filter_hp(y)
            # filter_boosted_hp with BIC at iteration 1 should be close to HP
            # (not identical because BIC may stop at 1)
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=1)
            @test r.iterations == 1
            @test r.trend ≈ hp_r.trend atol=1e-10
            @test r.cycle ≈ hp_r.cycle atol=1e-10
        end

        @testset "accessors" begin
            r = filter_boosted_hp(y)
            @test trend(r) === r.trend
            @test cycle(r) === r.cycle
        end

        @testset "Float32 input" begin
            y32 = Float32.(y)
            r = filter_boosted_hp(y32; stopping=:fixed, max_iter=3)
            @test r isa BoostedHPFilterResult{Float32}
        end

        @testset "Integer input (fallback)" begin
            yi = round.(Int, y .* 10)
            r = filter_boosted_hp(yi; stopping=:fixed, max_iter=3)
            @test r isa BoostedHPFilterResult{Float64}
        end

        @testset "IC monotonicity at stopping" begin
            # When BIC stops, the last IC value should be >= the previous one
            r = filter_boosted_hp(y; stopping=:bic)
            if length(r.bic_path) >= 2
                @test r.bic_path[end] >= r.bic_path[end-1]
            end
        end

        @testset "IC formula at iteration 1" begin
            # IC(1) = var(c₁)/var(c₁) + log(n)/tr(I-S) * tr(B₁)
            # = 1 + log(n)/tr(I-S) * tr(S)   since B₁ = I - (I-S) = S
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=1)
            # Access internal helpers to verify
            n = length(y)
            lam = 1600.0
            A = MacroEconometricModels._hp_penalty(n, lam)
            eigs_A = eigvals(Matrix(A))
            eig_ImS = [1.0 - 1.0/e for e in eigs_A]
            tr_ImS = sum(eig_ImS)
            tr_S = sum(1.0 ./ eigs_A)
            expected_ic1 = 1.0 + log(Float64(n)) / tr_ImS * tr_S
            # Run with BIC to get IC path
            r2 = filter_boosted_hp(y; stopping=:bic)
            @test r2.bic_path[1] ≈ expected_ic1 rtol=1e-10
        end

        @testset "IC decreasing early iterations" begin
            # For a random walk, boosting should reduce IC in early iterations
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=10)
            # Compute IC path manually
            n = length(y)
            lam = 1600.0
            A = MacroEconometricModels._hp_penalty(n, lam)
            eigs_A = eigvals(Matrix(A))
            eig_ImS = [1.0 - 1.0/e for e in eigs_A]
            F = cholesky(A)
            yv = Float64.(y)
            tau = Vector{Float64}(F \ yv)
            cyc = yv .- tau
            var_hp = var(cyc)
            ic_vals = Float64[]
            for iter in 1:5
                push!(ic_vals, MacroEconometricModels._phillips_shi_ic(
                    var(cyc), var_hp, eig_ImS, n, iter))
                cyc_trend = Vector{Float64}(F \ cyc)
                cyc = cyc .- cyc_trend
            end
            # IC should decrease for at least the first few iterations
            @test ic_vals[2] < ic_vals[1]
        end

        @testset "edge cases" begin
            @test_throws ArgumentError filter_boosted_hp([1.0, 2.0])  # too short
            @test_throws ArgumentError filter_boosted_hp(y; lambda=-1.0)
            @test_throws ArgumentError filter_boosted_hp(y; max_iter=0)
            @test_throws ArgumentError filter_boosted_hp(y; stopping=:invalid)
        end

        @testset "ADF never rejects & zero-variance IC edge cases" begin
            # Tiny alpha in (0, 1) makes rejection impossible on a strong random walk,
            # exercising the max_iter fallback branch.
            rng = Random.Xoshiro(42)
            y_rw = cumsum(randn(rng, 200))
            @test_throws ArgumentError filter_boosted_hp(y_rw; stopping=:adf, max_iter=3, alpha=0.0)
            res_nr = filter_boosted_hp(y_rw; stopping=:adf, max_iter=3, alpha=1e-12)
            @test res_nr isa MacroEconometricModels.BoostedHPFilterResult
            @test res_nr.iterations == 3
            @test length(res_nr.adf_pvalues) == 3
            @test all(p -> p >= 0.0, res_nr.adf_pvalues)

            # Constant series: var(cycle) = 0 triggers var_hp <= 0 -> Inf path in _phillips_shi_ic
            y_const = fill(5.0, 100)
            res_const = filter_boosted_hp(y_const; stopping=:bic)
            @test res_const isa MacroEconometricModels.BoostedHPFilterResult
            @test all(abs.(res_const.cycle) .< 1e-10)
        end

        @testset "display" begin
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=3)
            io = IOBuffer()
            show(io, r)
            s = String(take!(io))
            @test occursin("Boosted HP", s)
            @test occursin("Phillips", s)
        end

        @testset "refs" begin
            r = filter_boosted_hp(y; stopping=:fixed, max_iter=3)
            io = IOBuffer()
            refs(io, r)
            s = String(take!(io))
            @test occursin("Phillips", s)
        end
    end

    # =============================================================================
    # Symbol dispatch for refs()
    # =============================================================================
    @testset "Symbol dispatch refs" begin
        for sym in [:hp_filter, :hamilton_filter, :beveridge_nelson, :baxter_king, :boosted_hp]
            io = IOBuffer()
            refs(io, sym)
            s = String(take!(io))
            @test length(s) > 10
        end
    end

    # =============================================================================
    # Filter Non-Mutation (Issue #25)
    # =============================================================================
    @testset "filter non-mutation" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))
        y_copy = copy(y)

        filter_hp(y)
        @test y == y_copy

        filter_hamilton(y)
        @test y == y_copy

        filter_beveridge_nelson(y; p=1, q=0)
        @test y == y_copy

        filter_baxter_king(y)
        @test y == y_copy

        filter_boosted_hp(y; stopping=:fixed, max_iter=3)
        @test y == y_copy
    end

    # =============================================================================
    # AbstractFilterResult type hierarchy
    # =============================================================================
    @testset "Type hierarchy" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200))
        @test filter_hp(y) isa AbstractFilterResult
        @test filter_hamilton(y) isa AbstractFilterResult
        @test filter_beveridge_nelson(y; p=1, q=0) isa AbstractFilterResult
        @test filter_baxter_king(y) isa AbstractFilterResult
        @test filter_boosted_hp(y; stopping=:fixed, max_iter=2) isa AbstractFilterResult
    end

    # =================================================================
    # Beveridge-Nelson State-Space / Morley 2002 (Issue #11)
    # =================================================================
    @testset "BN State-Space (Morley 2002)" begin
        rng = Xoshiro(42)
        y = cumsum(randn(rng, 200)) .+ 0.1 * (1:200)

        # method=:statespace should work
        result = filter_beveridge_nelson(y; method=:statespace)
        @test result isa BeveridgeNelsonFilterResult
        t = trend(result)
        c = cycle(result)
        @test length(t) == length(y)
        @test length(c) == length(y)

        # Trend + cycle should approximately reconstruct original
        # (state-space smoother estimates are optimal, not exact decompositions)
        @test maximum(abs.(t .+ c .- y)) < 0.05

        # AR(1) variant
        result2 = filter_beveridge_nelson(y; method=:statespace, cycle_order=1)
        @test result2 isa BeveridgeNelsonFilterResult
        @test length(trend(result2)) == length(y)
        @test maximum(abs.(trend(result2) .+ cycle(result2) .- y)) < 0.05

        # Default method should still work
        result_default = filter_beveridge_nelson(y; p=1, q=0)
        @test result_default isa BeveridgeNelsonFilterResult
    end

    # =========================================================================
    # Wave 2 Econometric Rigor: Boosted HP, Hamilton QR/Rank, Data Wrappers
    # =========================================================================
    @testset "Wave 2 Rigor: TS1-H1, H12, M9 & L1" begin
        @testset "TS1-H1: Boosted HP :adf stops at iteration 1 on stationary series" begin
            rng = Xoshiro(20320)
            y_stat = randn(rng, 200)
            r_adf = filter_boosted_hp(y_stat; stopping=:adf, alpha=0.05)
            @test r_adf.iterations == 1
            @test length(r_adf.adf_pvalues) == 1
            @test r_adf.adf_pvalues[1] < 0.05
            # Must match standard 1-pass HP filter to machine precision
            r_hp = filter_hp(y_stat)
            @test r_adf.trend ≈ r_hp.trend atol=1e-10
            @test r_adf.cycle ≈ r_hp.cycle atol=1e-10
        end

        @testset "TS1-M9 & L1: Hamilton full-rank guard, pivoted QR accuracy & NaN validation" begin
            rng = Xoshiro(20321)
            # n_eff = T - h - p + 1 must be ≥ p + 1 (i.e., T ≥ h + 2p = 16 for h=8, p=4)
            @test_throws ArgumentError filter_hamilton(randn(rng, 15); h=8, p=4)
            r_min = filter_hamilton(randn(rng, 16); h=8, p=4)
            @test length(r_min.cycle) == 5

            # Large-level trending series (tests pivoted QR conditioning vs normal equations)
            t_vec = collect(1.0:200.0)
            y_big = 1e6 .+ 10.0 .* t_vec .+ 0.5 .* randn(rng, 200)
            r_big = filter_hamilton(y_big; h=8, p=4)
            @test all(isfinite, r_big.beta)
            @test r_big.trend .+ r_big.cycle ≈ y_big[r_big.valid_range] atol=1e-7

            # NaN input rejected by filter_hamilton and filter_beveridge_nelson
            y_nan = randn(rng, 100); y_nan[25] = NaN
            y_inf = randn(rng, 100); y_inf[25] = -Inf
            for bad in (y_nan, y_inf)
                @test_throws DataValidationError filter_hamilton(bad)
                @test_throws DataValidationError filter_beveridge_nelson(bad; p=1, q=0)
                @test_throws DataValidationError filter_hp(bad)
                @test_throws DataValidationError filter_boosted_hp(bad)
                @test_throws DataValidationError filter_baxter_king(bad)
            end
        end

        @testset "TS1-H12 & L7: apply_filter(::TimeSeriesData, :bandpass / :x13)" begin
            rng = Xoshiro(20322)
            n = 80
            t_grid = collect(1:n)
            y1 = 100.0 .+ 5.0 .* sin.(2π .* t_grid ./ 4) .+ 0.5 .* randn(rng, n)
            y2 = 50.0 .+ 3.0 .* cos.(2π .* t_grid ./ 8) .+ 0.5 .* randn(rng, n)
            ts = TimeSeriesData(hcat(y1, y2); varnames=["y1", "y2"])

            # :bandpass with default kwargs and explicit f_low/f_high (previously MethodError!)
            ts_bp_def = apply_filter(ts, :bandpass)
            @test ts_bp_def isa TimeSeriesData
            @test size(ts_bp_def.data) == (n, 2)
            @test all(isfinite, ts_bp_def.data)
            ts_bp_kw = apply_filter(ts, :bandpass; f_low=2π/32, f_high=2π/6, component=:cycle)
            @test ts_bp_kw.data[:, 1] ≈ cycle(filter_bandpass(y1, 2π/32, 2π/6)) atol=1e-10
            ts_bp_tr = apply_filter(ts, :bandpass; f_low=2π/32, f_high=2π/6, component=:trend)
            @test ts_bp_tr.data[:, 1] .+ ts_bp_kw.data[:, 1] ≈ y1 atol=1e-10

            # :x13 with :adjusted and :seasonal components (TS1-L7)
            ts_x13_adj = apply_filter(ts, :x13; component=:adjusted, frequency=4, method=:x11, transform=:none)
            ts_x13_sea = apply_filter(ts, :x13; component=:seasonal, frequency=4, method=:x11, transform=:none)
            @test size(ts_x13_adj.data) == (n, 2) && size(ts_x13_sea.data) == (n, 2)
            @test ts_x13_adj.data[:, 1] .+ ts_x13_sea.data[:, 1] ≈ y1 atol=1e-8
        end
    end

    @testset "v2.2.2 regressions: EMP-023 & EMP-033" begin
        # EMP-023: filter_beveridge_nelson(:statespace) handles exact linear/constant trends
        for y_deg in (collect(1.0:50.0), fill(5.0, 50), 1e-8 .* collect(1.0:50.0))
            for co in (1, 2)
                r_deg = filter_beveridge_nelson(y_deg; method=:statespace, cycle_order=co)
                @test r_deg.trend ≈ y_deg atol=1e-12
                @test maximum(abs, r_deg.cycle) < 1e-12
                @test r_deg.drift ≈ mean(diff(y_deg)) atol=1e-12
            end
        end
        # Tiny-amplitude genuine random walk still runs without false constant-series trigger
        rng = Xoshiro(222023)
        y_tiny_rw = 1e-8 .* cumsum(randn(rng, 40))
        r_tiny = filter_beveridge_nelson(y_tiny_rw; method=:statespace, cycle_order=1)
        @test maximum(abs, r_tiny.trend .+ r_tiny.cycle .- y_tiny_rw) < 1e-9

        # EMP-033: filter_boosted_hp(:adf) rejects T < 20 upfront with ArgumentError
        rng = Xoshiro(222033)
        for n_short in (3, 10, 19)
            @test_throws ArgumentError filter_boosted_hp(randn(rng, n_short); stopping=:adf)
        end
        r_ok20 = filter_boosted_hp(randn(rng, 20); stopping=:adf, max_iter=3)
        @test r_ok20.iterations >= 1
        @test all(isfinite, r_ok20.adf_pvalues)
    end

end
