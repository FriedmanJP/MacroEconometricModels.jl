# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, Statistics, LinearAlgebra, StatsAPI, DataFrames

@testset "Spectral & Serial-Correlation Diagnostic Tests" begin
    @testset "Ljung-Box test" begin
        rng = Random.Xoshiro(8001)
        wn = randn(rng, 500)
        lb = test_ljung_box(wn; lags=10)
        @test lb isa MacroEconometricModels.LjungBoxResult
        @test lb.pvalue > 0.01

        rng = Random.Xoshiro(8002)
        ar1 = dgp_arima(rng; phi=[0.8], T=500).y
        lb2 = test_ljung_box(ar1; lags=10)
        @test lb2.pvalue < 0.05
    end

    @testset "Box-Pierce test" begin
        rng = Random.Xoshiro(8003)
        wn = randn(rng, 500)
        bp = test_box_pierce(wn; lags=10)
        @test bp isa MacroEconometricModels.BoxPierceResult
        @test bp.pvalue > 0.01
    end

    @testset "Durbin-Watson test & show branches" begin
        rng = Random.Xoshiro(8004)
        resid = randn(rng, 300)
        dw = test_durbin_watson(resid)
        @test dw isa MacroEconometricModels.DurbinWatsonResult
        @test abs(dw.statistic - 2.0) < 0.5
        @test dw.pvalue > 0.01

        # Positive autocorrelation (DW < 1.5)
        rng = Random.Xoshiro(40001)
        n = 300
        ar_pos = zeros(n)
        ar_pos[1] = randn(rng)
        for t in 2:n; ar_pos[t] = 0.95 * ar_pos[t-1] + randn(rng); end
        dw_pos = test_durbin_watson(ar_pos)
        io = IOBuffer()
        show(io, dw_pos)
        s = String(take!(io))
        @test occursin("Positive autocorrelation", s) || occursin("No strong evidence", s)

        # Negative autocorrelation (DW > 2.5)
        ar_neg = zeros(n)
        ar_neg[1] = randn(rng)
        for t in 2:n; ar_neg[t] = -0.5 * ar_neg[t-1] + randn(rng); end
        dw_neg = test_durbin_watson(ar_neg)
        show(io, dw_neg)
        s2 = String(take!(io))
        @test occursin("Negative autocorrelation", s2) || occursin("No strong evidence", s2)
    end

    @testset "Fisher's test & edge cases (#209 R-33)" begin
        rng = Random.Xoshiro(9001)
        n = 200
        t_grid = collect(1:n)
        y_sin = 5.0 .* sin.(2pi .* 0.1 .* t_grid) .+ 0.5 .* randn(rng, n)
        ft = test_fisher(y_sin)
        @test ft isa MacroEconometricModels.FisherTestResult
        @test ft.pvalue < 0.05
        @test ft.statistic > 0
        @test ft.peak_freq > 0

        rng = Random.Xoshiro(9002)
        ft2 = test_fisher(randn(rng, 200))
        @test ft2.pvalue > 0.01

        # Short series edge cases
        rng = Random.Xoshiro(31001)
        ft4 = test_fisher(randn(rng, 4))
        @test ft4 isa MacroEconometricModels.FisherTestResult && ft4.nobs == 4
        ft5 = test_fisher(randn(rng, 5))
        @test ft5.nobs == 5 && ft5.statistic > 0

        # Large-n BigFloat p-value (#209 R-33)
        rng = Random.Xoshiro(3309)
        ft_big = test_fisher(randn(rng, 5000))
        @test isfinite(ft_big.pvalue)
        @test 0.0 <= ft_big.pvalue <= 1.0
    end

    @testset "Bartlett's white-noise test & edge cases" begin
        rng = Random.Xoshiro(9003)
        bt = test_bartlett_white_noise(randn(rng, 300))
        @test bt isa MacroEconometricModels.BartlettWhiteNoiseResult
        @test bt.pvalue > 0.01

        rng = Random.Xoshiro(9004)
        ar1 = dgp_arima(rng; phi=[0.9], T=300).y
        bt2 = test_bartlett_white_noise(ar1)
        @test bt2.pvalue < 0.05

        rng = Random.Xoshiro(32001)
        bt4 = test_bartlett_white_noise(randn(rng, 4))
        @test bt4 isa MacroEconometricModels.BartlettWhiteNoiseResult && bt4.nobs == 4
        # TS1-H6: n=4 has m=1 Fourier frequency => degenerate ks=0, pvalue=1 (never 0!)
        @test bt4.statistic == 0.0
        @test bt4.pvalue == 1.0

        bt4_det = test_bartlett_white_noise([1.0, 2.0, 1.5, 0.5])
        @test bt4_det.statistic == 0.0
        @test bt4_det.pvalue == 1.0
    end

    @testset "StatsAPI interface — nobs, pvalue" begin
        rng = Random.Xoshiro(22001)
        y = randn(rng, 200)

        ft = test_fisher(y)
        @test StatsAPI.nobs(ft) == 200
        @test 0 <= StatsAPI.pvalue(ft) <= 1

        bt = test_bartlett_white_noise(y)
        @test StatsAPI.nobs(bt) == 200
        @test 0 <= StatsAPI.pvalue(bt) <= 1
    end
end

@testset "Input validation — ArgumentError" begin
    short2 = [1.0, 2.0]
    short3 = [1.0, 2.0, 3.0]
    bad100 = randn(Random.Xoshiro(99000), 100)

    @test_throws ArgumentError acf(short2)
    @test_throws ArgumentError pacf(short2)
    @test_throws ArgumentError acf_pacf(short2)

    @test_throws ArgumentError ccf(short2, short2)
    @test_throws DimensionMismatch ccf([1.0, 2.0, 3.0], [1.0, 2.0])

    @test_throws ArgumentError periodogram(short3)
    @test_throws ArgumentError spectral_density(short3; method=:welch)
    @test_throws ArgumentError spectral_density(short3; method=:smoothed)
    @test_throws ArgumentError spectral_density(short3; method=:ar)

    @test_throws ArgumentError cross_spectrum(short3, short3)
    @test_throws DimensionMismatch cross_spectrum([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0])

    @test_throws ArgumentError test_fisher(short3)
    @test_throws ArgumentError test_bartlett_white_noise(short3)

    @test_throws ArgumentError filter_bandpass(short3, 0.5, 1.5)
    @test_throws ArgumentError filter_bandpass(bad100, 1.5, 0.5)
    @test_throws ArgumentError filter_bandpass(bad100, -0.1, 1.0)
    @test_throws ArgumentError filter_bandpass(bad100, 0.5, 4.0)

    @test_throws ArgumentError pacf(bad100; method=:invalid)
    @test_throws ArgumentError acf_pacf(bad100; method=:invalid)
    @test_throws ArgumentError spectral_density(bad100; method=:invalid)
    @test_throws ArgumentError transfer_function(:bogus)

    rng = Random.Xoshiro(99001)
    r = periodogram(randn(rng, 256))
    @test_throws ArgumentError band_power(r, 1.5, 0.5)
    @test_throws ArgumentError band_power(r, -0.1, 1.0)
    @test_throws ArgumentError band_power(r, 0.5, 4.0)
    @test_throws ArgumentError spectral_density(bad100; method=:welch, overlap=-0.1)
    @test_throws ArgumentError spectral_density(bad100; method=:welch, overlap=1.0)
    @test_throws ArgumentError cross_spectrum(bad100, bad100; overlap=1.0)
    @test_throws ArgumentError acf(bad100; lags=-1)
    @test_throws ArgumentError pacf(bad100; lags=-1)
    @test_throws ArgumentError ccf(bad100, bad100; lags=-1)
end

@testset "Display, Report & RPT-04 Unified Spectral Test Displays" begin
    @testset "show & report() for spectral types" begin
        rng = Random.Xoshiro(39001)
        y = randn(rng, 200)
        x = randn(Random.Xoshiro(39002), 200)
        io = IOBuffer()

        show(io, acf_pacf(y; lags=10))
        @test occursin("Correlogram", String(take!(io)))

        show(io, acf(y; lags=10))
        @test occursin("Autocorrelation Function", String(take!(io)))

        show(io, pacf(y; lags=10))
        @test occursin("Partial Autocorrelation Function", String(take!(io)))

        show(io, ccf(x, y; lags=10))
        @test occursin("Cross-Correlation", String(take!(io)))

        show(io, periodogram(y))
        @test occursin("Spectral Density", String(take!(io)))

        show(io, cross_spectrum(x, y))
        @test occursin("Cross-Spectral", String(take!(io)))

        show(io, transfer_function(:hp))
        @test occursin("Transfer Function", String(take!(io)))

        show(io, test_fisher(y))
        @test occursin("Fisher", String(take!(io)))

        show(io, test_bartlett_white_noise(y))
        @test occursin("Bartlett", String(take!(io)))

        show(io, test_ljung_box(y; lags=5))
        @test occursin("Ljung-Box", String(take!(io)))

        show(io, test_box_pierce(y; lags=5))
        @test occursin("Box-Pierce", String(take!(io)))

        show(io, test_durbin_watson(y))
        @test occursin("Durbin-Watson", String(take!(io)))
    end

    @testset "RPT-04 unified spectral test displays (#974)" begin
        rng = Random.Xoshiro(97402)
        y_wn = randn(rng, 200)
        y_ar = dgp_arima(rng; phi=[0.85], T=200).y
        y_sin = [3.0 * sin(2π * 0.2 * t) + 0.2 * randn(rng) for t in 1:200]

        for obj in (
            test_ljung_box(y_wn; lags=5),
            test_ljung_box(y_ar; lags=5),
            test_box_pierce(y_wn; lags=5),
            test_box_pierce(y_ar; lags=5),
            test_durbin_watson(y_wn),
            test_fisher(y_sin),
            test_bartlett_white_noise(y_ar),
        )
            s = sprint(show, obj)
            @test occursin("Null hypothesis (H₀)", s)
            @test occursin("Alternative (H₁)", s)
            @test occursin("P-value", s)
            @test occursin("Conclusion", s)
            @test !occursin("\"H0\"", s)
            @test !occursin(r"-0\.0+(?![0-9])", s)
            for be in (:text, :latex, :html)
                out_be = with_display_backend(be) do
                    sprint(show, obj)
                end
                @test !isempty(strip(out_be))
            end
        end

        for (pv, star_tok, lvl_tok) in (
            (0.002, "***", "1% significance level"),
            (0.030, "**",  "5% significance level"),
            (0.075, "*",   "10% significance level"),
            (0.600, "",    "Fail to reject H₀ at 10% significance level"),
        )
            s_lb = sprint(show, MacroEconometricModels.LjungBoxResult{Float64}(12.0, pv, 5, 5, 100))
            @test occursin(lvl_tok, s_lb)
            !isempty(star_tok) && @test occursin(star_tok, s_lb)
            s_bp = sprint(show, MacroEconometricModels.BoxPierceResult{Float64}(11.0, pv, 5, 5, 100))
            @test occursin(lvl_tok, s_bp)
            !isempty(star_tok) && @test occursin(star_tok, s_bp)
        end
    end
end

@testset "Plotting (plot_result)" begin
    rng = Random.Xoshiro(13001)
    y = randn(rng, 200)
    x = randn(Random.Xoshiro(13002), 200)

    @test plot_result(acf_pacf(y; lags=10)) isa MacroEconometricModels.PlotOutput
    @test plot_result(ccf(x, y; lags=10)) isa MacroEconometricModels.PlotOutput
    @test plot_result(periodogram(y)) isa MacroEconometricModels.PlotOutput
    @test plot_result(cross_spectrum(x, y)) isa MacroEconometricModels.PlotOutput
    @test plot_result(transfer_function(:hp)) isa MacroEconometricModels.PlotOutput
end

@testset "Container Dispatches & Type Fallbacks" begin
    @testset "TimeSeriesData dispatch" begin
        rng = Random.Xoshiro(14001)
        y_vec = randn(rng, 200)
        td = TimeSeriesData(y_vec)

        r_vec = acf(y_vec; lags=10)
        r_td = acf(td; lags=10)
        @test r_vec.acf == r_td.acf && r_vec.nobs == r_td.nobs

        @test pacf(y_vec; lags=10).pacf == pacf(td; lags=10).pacf

        r_vec_ap = acf_pacf(y_vec; lags=10)
        r_td_ap = acf_pacf(td; lags=10)
        @test r_vec_ap.acf == r_td_ap.acf && r_vec_ap.pacf == r_td_ap.pacf

        @test spectral_density(y_vec; method=:welch).density == spectral_density(td; method=:welch).density
        @test periodogram(y_vec).density == periodogram(td).density
    end

    @testset "PanelData dispatch — acf, spectral_density" begin
        rng = Random.Xoshiro(36001)
        n_groups = 3
        n_time = 50
        df = DataFrames.DataFrame(
            group = repeat(1:n_groups, inner=n_time),
            time = repeat(1:n_time, outer=n_groups),
            y = randn(rng, n_groups * n_time),
            x = randn(rng, n_groups * n_time),
        )
        pd = xtset(df, :group, :time)

        result_acf = acf(pd; var=:y, lags=10)
        @test result_acf isa Dict && length(result_acf) == n_groups
        for (_, r) in result_acf
            @test r isa MacroEconometricModels.ACFResult && length(r.acf) == 10
        end

        result_sd = spectral_density(pd; var=:y, method=:welch)
        @test result_sd isa Dict && length(result_sd) == n_groups
        for (_, r) in result_sd
            @test r isa MacroEconometricModels.SpectralDensityResult && all(r.density .>= 0)
        end
    end

    @testset "Float32 and Integer fallbacks" begin
        rng = Random.Xoshiro(15001)
        y32 = Float32.(randn(rng, 200))

        @test acf(y32; lags=10) isa MacroEconometricModels.ACFResult{Float32}
        @test pacf(y32; lags=10) isa MacroEconometricModels.ACFResult{Float32}
        @test acf_pacf(y32; lags=10) isa MacroEconometricModels.ACFResult{Float32}
        @test periodogram(y32) isa MacroEconometricModels.SpectralDensityResult{Float32}
        @test spectral_density(y32; method=:welch) isa MacroEconometricModels.SpectralDensityResult{Float32}
        @test test_fisher(y32) isa MacroEconometricModels.FisherTestResult{Float32}
        @test test_bartlett_white_noise(y32) isa MacroEconometricModels.BartlettWhiteNoiseResult{Float32}
        @test test_ljung_box(y32; lags=5) isa MacroEconometricModels.LjungBoxResult{Float32}
        @test test_box_pierce(y32; lags=5) isa MacroEconometricModels.BoxPierceResult{Float32}
        @test test_durbin_watson(y32) isa MacroEconometricModels.DurbinWatsonResult{Float32}

        rng = Random.Xoshiro(35001)
        y_int = round.(Int, randn(rng, 200) .* 10)
        x_int = round.(Int, randn(rng, 200) .* 10)
        @test acf(y_int; lags=5) isa MacroEconometricModels.ACFResult{Float64}
        @test periodogram(y_int) isa MacroEconometricModels.SpectralDensityResult{Float64}
        @test spectral_density(y_int; method=:welch) isa MacroEconometricModels.SpectralDensityResult{Float64}
        @test spectral_density(y_int; method=:ar) isa MacroEconometricModels.SpectralDensityResult{Float64}
        @test spectral_density(y_int; method=:smoothed) isa MacroEconometricModels.SpectralDensityResult{Float64}
        @test test_fisher(y_int) isa MacroEconometricModels.FisherTestResult{Float64}
        @test test_bartlett_white_noise(y_int) isa MacroEconometricModels.BartlettWhiteNoiseResult{Float64}
        y_filt = filter_bandpass(y_int, 0.5, 1.5)
        @test y_filt isa BandpassFilterResult{Float64} && eltype(cycle(y_filt)) == Float64
        @test ccf(x_int, y_int) isa MacroEconometricModels.ACFResult{Float64}
    end

    @testset "FFTW fix (estimate_gdfm)" begin
        rng = Random.Xoshiro(16001)
        X = randn(rng, 100, 5)
        @test estimate_gdfm(X, 2) !== nothing
    end
end

@testset "Wave 2 Pillar 4: Spectral White-Noise Size & Power Calibration" begin
    # Under H₀ (Gaussian white noise, T=200), both Bartlett and Fisher tests must
    # maintain empirical size near 5% and high power under strong alternatives.
    rng = Xoshiro(20310)
    n_rep = 100
    rej_bart_h0 = 0
    rej_fish_h0 = 0
    for _ in 1:n_rep
        yw = randn(rng, 200)
        test_bartlett_white_noise(yw).pvalue < 0.05 && (rej_bart_h0 += 1)
        test_fisher(yw).pvalue < 0.05 && (rej_fish_h0 += 1)
    end
    @test 0.01 <= rej_bart_h0 / n_rep <= 0.13
    @test 0.01 <= rej_fish_h0 / n_rep <= 0.13

    # Power under AR(1) φ=0.6 (Bartlett) and pure sinusoid + noise (Fisher)
    rej_bart_h1 = 0
    rej_fish_h1 = 0
    t_grid = collect(1.0:200.0)
    for _ in 1:50
        y_ar = dgp_arima(rng; phi=[0.6], T=200).y
        test_bartlett_white_noise(y_ar).pvalue < 0.05 && (rej_bart_h1 += 1)
        y_sin = 1.2 .* sin.(2π * 0.15 .* t_grid) .+ randn(rng, 200)
        test_fisher(y_sin).pvalue < 0.05 && (rej_fish_h1 += 1)
    end
    @test rej_bart_h1 / 50 >= 0.90
    @test rej_fish_h1 / 50 >= 0.90
end

@testset "Wave 4B F4 & F5: Spectral _validate_data (NaN/Inf rejection)" begin
    rng = Xoshiro(20424)
    x_ok = randn(rng, 64)
    y_ok = randn(rng, 64)
    y_nan = copy(y_ok); y_nan[1] = NaN
    y_inf = copy(y_ok); y_inf[10] = Inf

    for bad in (y_nan, y_inf)
        @test_throws DataValidationError test_bartlett_white_noise(bad)
        @test_throws DataValidationError test_fisher(bad)
        @test_throws DataValidationError periodogram(bad)
        @test_throws DataValidationError spectral_density(bad; method=:welch)
        @test_throws DataValidationError spectral_density(bad; method=:smoothed)
        @test_throws DataValidationError spectral_density(bad; method=:ar)
        @test_throws DataValidationError acf(bad)
        @test_throws DataValidationError pacf(bad)
        @test_throws DataValidationError acf_pacf(bad)
        @test_throws DataValidationError ccf(bad, x_ok)
        @test_throws DataValidationError ccf(x_ok, bad)
        @test_throws DataValidationError cross_spectrum(bad, x_ok)
        @test_throws DataValidationError cross_spectrum(x_ok, bad)
        @test_throws DataValidationError filter_bandpass(bad, 0.2, 1.5)
    end
end

@testset "v2.2.2 regressions: EMP-024 test_fisher BigFloat & scale invariance" begin
    # Flat n = 1000 spectrum (all nonzero Fourier ordinates equal => true p = 1.0, never 0.0)
    x_flat = [sum(cos(2π * k * t / 1000) for k in 1:499) for t in 0:999]
    ft_flat = test_fisher(x_flat)
    @test isapprox(ft_flat.pvalue, 1.0; atol=1e-6)

    # Float32 n = 400 flat spectrum
    x_flat32 = Float32[sum(cos(2π * k * t / 400) for k in 1:199) for t in 0:399]
    ft_flat32 = test_fisher(x_flat32)
    @test ft_flat32 isa MacroEconometricModels.FisherTestResult{Float32}
    @test ft_flat32.pvalue > 0.99f0

    # Extreme scale invariance for Fisher & Bartlett tests (no 1e-30 cutoff collapse)
    rng = Xoshiro(222024)
    y_ar = dgp_arima(rng; phi=[0.7], T=128).y
    f_lo = test_fisher(1e-10 .* y_ar)
    f_hi = test_fisher(1e+10 .* y_ar)
    @test isapprox(f_lo.statistic, f_hi.statistic; rtol=1e-12)
    @test isapprox(f_lo.pvalue, f_hi.pvalue; atol=1e-10)
    b_lo = test_bartlett_white_noise(1e-10 .* y_ar)
    b_hi = test_bartlett_white_noise(1e+10 .* y_ar)
    @test isapprox(b_lo.statistic, b_hi.statistic; rtol=1e-12)
    @test isapprox(b_lo.pvalue, b_hi.pvalue; atol=1e-10)
end
