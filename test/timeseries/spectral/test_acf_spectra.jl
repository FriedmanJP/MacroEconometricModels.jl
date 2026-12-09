# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Random, Statistics, LinearAlgebra, StatsAPI, DataFrames

@testset "ACF" begin
    rng = Random.Xoshiro(1001)
    # White noise: ACF near zero at all lags
    wn = randn(rng, 500)
    r = acf(wn; lags=20)
    @test r isa MacroEconometricModels.ACFResult
    @test length(r.acf) == 20
    @test all(abs.(r.acf) .< 0.15)
    @test r.nobs == 500
    @test r.ci > 0

    # AR(1) with rho=0.8: ACF(1) should be close to 0.8
    rng = Random.Xoshiro(1002)
    n = 1000
    rho = 0.8
    ar1 = dgp_arima(rng; phi=[rho], T=n).y
    r2 = acf(ar1; lags=10)
    @test abs(r2.acf[1] - rho) < 0.1
    # ACF should decay geometrically
    @test abs(r2.acf[2]) < abs(r2.acf[1])
end

@testset "PACF" begin
    # AR(2): PACF should cut off after lag 2
    rng = Random.Xoshiro(2001)
    n = 2000
    ar2 = dgp_arima(rng; phi=[0.5, -0.3], T=n).y

    # Levinson method
    r_lev = pacf(ar2; lags=10, method=:levinson)
    @test r_lev isa MacroEconometricModels.ACFResult
    @test length(r_lev.pacf) == 10
    @test abs(r_lev.pacf[1]) > 0.2
    @test abs(r_lev.pacf[2]) > 0.1
    @test all(abs.(r_lev.pacf[4:end]) .< 0.15)

    # OLS method
    r_ols = pacf(ar2; lags=10, method=:ols)
    @test length(r_ols.pacf) == 10
    @test all(abs.(r_lev.pacf[1:5] .- r_ols.pacf[1:5]) .< 0.15)
end

@testset "acf_pacf combined" begin
    rng = Random.Xoshiro(3001)
    y = randn(rng, 300)
    for t in 2:300
        y[t] += 0.4 * y[t-1]
    end
    r = acf_pacf(y; lags=15)
    @test r isa MacroEconometricModels.ACFResult
    @test length(r.acf) == 15
    @test length(r.pacf) == 15
    @test length(r.q_stats) == 15
    @test length(r.q_pvalues) == 15
    @test all(r.q_stats .>= 0)
    @test all(0 .<= r.q_pvalues .<= 1)
end

@testset "CCF" begin
    rng = Random.Xoshiro(4001)
    n = 500
    x = randn(rng, n)
    y = randn(rng, n)
    for t in 2:n
        y[t] += 0.6 * x[t-1]
    end
    r = ccf(x, y; lags=10)
    @test r isa MacroEconometricModels.ACFResult
    @test r.ccf !== nothing
    @test length(r.ccf) == 21
    @test length(r.lags) == 21
    @test r.lags[1] == -10
    @test r.lags[end] == 10
    @test r.ccf[10] > 0.15
end

@testset "ACF/PACF/CCF edge cases & options" begin
    @testset "Degenerate data — constant series" begin
        const_series = fill(5.0, 200)

        r_acf = acf(const_series; lags=10)
        @test all(r_acf.acf .== 0)
        @test all(r_acf.q_stats .== 0)
        @test r_acf.ci > 0

        r_pacf = pacf(const_series; lags=10, method=:levinson)
        @test all(r_pacf.pacf .== 0)

        r_ap = acf_pacf(const_series; lags=10)
        @test all(r_ap.acf .== 0)
        @test all(r_ap.pacf .== 0)

        rng = Random.Xoshiro(20001)
        r_ccf = ccf(const_series, randn(rng, 200))
        @test all(r_ccf.ccf .== 0)
    end

    @testset "Custom conf_level" begin
        rng = Random.Xoshiro(23001)
        y = randn(rng, 300)

        r90 = acf(y; lags=10, conf_level=0.90)
        r99 = acf(y; lags=10, conf_level=0.99)
        @test r90.ci < r99.ci
        @test r90.acf == r99.acf

        r90p = pacf(y; lags=10, conf_level=0.90)
        r99p = pacf(y; lags=10, conf_level=0.99)
        @test r90p.ci < r99p.ci
    end

    @testset "Levinson-Durbin early break" begin
        rng = Random.Xoshiro(29001)
        rw = cumsum(randn(rng, 100))
        r = pacf(rw; lags=10)
        @test length(r.pacf) == 10
        @test all(isfinite.(r.pacf))
    end

    @testset "OLS PACF with short series / high lags" begin
        rng = Random.Xoshiro(30001)
        y = randn(rng, 20)
        r = pacf(y; lags=15, method=:ols)
        @test length(r.pacf) == 15
        @test all(isfinite.(r.pacf))
        @test r.pacf[end] == 0.0
    end

    @testset "Default lag selection" begin
        rng = Random.Xoshiro(37001)
        y50 = randn(rng, 50)
        r50 = acf(y50)
        @test length(r50.acf) == min(49, round(Int, 10 * log10(50)))

        y1000 = randn(rng, 1000)
        r1000 = acf(y1000)
        @test length(r1000.acf) == min(999, round(Int, 10 * log10(1000)))
    end

    @testset "CCF type fallbacks" begin
        rng = Random.Xoshiro(41001)
        x64 = randn(rng, 100)
        y_int = round.(Int, randn(rng, 100) .* 10)
        x_int = round.(Int, randn(rng, 100) .* 10)
        @test ccf(x_int, y_int) isa MacroEconometricModels.ACFResult{Float64}

        x32 = Float32.(randn(rng, 100))
        y32 = Float32.(randn(rng, 100))
        @test ccf(x32, y32) isa MacroEconometricModels.ACFResult{Float32}
        @test ccf(x64, y32) isa MacroEconometricModels.ACFResult{Float64}
        @test ccf(y32, x64) isa MacroEconometricModels.ACFResult{Float64}
        @test ccf(x64, y_int) isa MacroEconometricModels.ACFResult{Float64}
        @test ccf(y_int, x64) isa MacroEconometricModels.ACFResult{Float64}
    end
end

@testset "Periodogram & Windows" begin
    rng = Random.Xoshiro(5001)
    n = 256
    freq_true = 0.1
    t_grid = collect(1:n)
    y = 3.0 .* sin.(2pi .* freq_true .* t_grid) .+ 0.5 .* randn(rng, n)
    r = periodogram(y)
    @test r isa MacroEconometricModels.SpectralDensityResult
    @test r.method == :periodogram
    @test r.nobs == n
    @test length(r.freq) == div(n, 2) + 1
    @test length(r.density) == length(r.freq)
    @test length(r.ci_lower) == length(r.freq)
    @test length(r.ci_upper) == length(r.freq)
    @test all(r.density .>= 0)
    peak_idx = argmax(r.density)
    @test abs(r.freq[peak_idx] - 2pi * freq_true) < 0.15

    @testset "Periodogram with windows" begin
        rng = Random.Xoshiro(27001)
        yw = randn(rng, 256)
        for win in [:rectangular, :bartlett, :hann, :hamming, :blackman, :tukey, :flat_top]
            rw = periodogram(yw; window=win)
            @test rw.method == :periodogram
            @test all(rw.density .>= 0)
        end
    end

    @testset "Windows & edge cases" begin
        nw = 64
        for wtype in [:rectangular, :bartlett, :hann, :hanning, :hamming, :blackman, :tukey, :flat_top]
            w = MacroEconometricModels._spectral_window(nw, wtype)
            @test length(w) == nw
            @test all(isfinite.(w))
            @test all(abs.(w .- reverse(w)) .< 1e-12)
        end
        @test_throws ArgumentError MacroEconometricModels._spectral_window(10, :bogus)
        @test MacroEconometricModels._spectral_window(1, :hann) == [1.0]
        @test length(MacroEconometricModels._spectral_window(2, :hann)) == 2
        @test_throws ArgumentError MacroEconometricModels._spectral_window(0, :hann)
    end
end

@testset "Spectral Density Estimators (Welch, AR, Smoothed)" begin
    @testset "Welch spectral density & segment options" begin
        rng = Random.Xoshiro(6001)
        y = randn(rng, 512)
        r = spectral_density(y; method=:welch)
        @test r isa MacroEconometricModels.SpectralDensityResult
        @test r.method == :welch
        @test all(r.density .>= 0)
        @test all(r.ci_lower .<= r.density)
        @test all(r.ci_upper .>= r.density)

        rng = Random.Xoshiro(24001)
        y2 = randn(rng, 512)
        r1 = spectral_density(y2; method=:welch, segment_length=64)
        @test r1.method == :welch && all(r1.density .>= 0)

        r2 = spectral_density(y2; method=:welch, segment_length=512, overlap=0.0)
        @test r2.method == :welch && length(r2.density) == div(512, 2) + 1

        r3 = spectral_density(y2; method=:welch, overlap=0.75)
        @test r3.method == :welch && all(r3.density .>= 0)

        r4 = spectral_density(y2; method=:welch, overlap=0.0)
        @test r4.method == :welch
    end

    @testset "AR spectral density & Burg coefficients" begin
        rng = Random.Xoshiro(6002)
        n = 2000
        ar1 = zeros(n)
        ar1[1] = randn(rng)
        for t in 2:n
            ar1[t] = 0.9 * ar1[t-1] + randn(rng)
        end
        r = spectral_density(ar1; method=:ar, order=1)
        @test r.method == :ar
        @test all(r.density .>= 0)
        nf = length(r.density)
        @test mean(r.density[1:max(1, nf÷10)]) > mean(r.density[9*nf÷10:end])

        rng = Random.Xoshiro(26001)
        n2 = 500
        y = zeros(n2)
        y[1] = randn(rng)
        for t in 2:n2
            y[t] = 0.7 * y[t-1] + randn(rng)
        end
        r_ar1 = spectral_density(y; method=:ar, order=1)
        @test r_ar1.method == :ar && all(r_ar1.density .>= 0)
        r_ar5 = spectral_density(y; method=:ar, order=5)
        @test r_ar5.method == :ar
        r_aic = spectral_density(y; method=:ar)
        @test r_aic.method == :ar && all(r_aic.density .>= 0)
        r_nf = spectral_density(y; method=:ar, n_freq=128)
        @test length(r_nf.density) == 128

        rng = Random.Xoshiro(38001)
        yb = randn(rng, 50)
        @test_throws ArgumentError MacroEconometricModels._burg_coefficients(yb, 50)
        a, sigma2 = MacroEconometricModels._burg_coefficients(yb, 15)
        @test length(a) == 15 && sigma2 > 0
    end

    @testset "Smoothed spectral density & custom bandwidth" begin
        rng = Random.Xoshiro(6003)
        y = randn(rng, 256)
        r = spectral_density(y; method=:smoothed)
        @test r.method == :smoothed && all(r.density .>= 0) && length(r.density) > 0

        rng = Random.Xoshiro(25001)
        y2 = randn(rng, 256)
        r1 = spectral_density(y2; method=:smoothed, bandwidth=3)
        r2 = spectral_density(y2; method=:smoothed, bandwidth=20)
        @test r1.method == :smoothed && r2.method == :smoothed
        @test maximum(r2.density) <= maximum(r1.density) * 1.5
    end
end

@testset "Cross-Spectrum, Coherence, Phase, Gain" begin
    rng = Random.Xoshiro(7001)
    n = 512
    x = randn(rng, n)
    alpha = 2.5
    y = alpha .* x .+ 0.3 .* randn(rng, n)

    cs = cross_spectrum(x, y)
    @test cs isa MacroEconometricModels.CrossSpectrumResult
    @test cs.nobs == n
    @test length(cs.freq) > 0
    @test length(cs.co_spectrum) == length(cs.freq)
    @test length(cs.quad_spectrum) == length(cs.freq)
    @test length(cs.coherence) == length(cs.freq)
    @test length(cs.phase) == length(cs.freq)
    @test length(cs.gain) == length(cs.freq)
    @test mean(cs.coherence) > 0.5
    @test all(0 .<= cs.coherence .<= 1)

    @testset "Convenience extractors: coherence, phase, gain" begin
        rng = Random.Xoshiro(21001)
        x2 = randn(rng, 256)
        y2 = 2.0 .* x2 .+ 0.3 .* randn(rng, 256)

        freq_c, coh_vals = coherence(x2, y2)
        @test length(freq_c) == length(coh_vals)
        @test all(0 .<= coh_vals .<= 1)

        freq_p, phase_vals = phase(x2, y2)
        @test length(freq_p) == length(phase_vals)

        freq_g, gain_vals = gain(x2, y2)
        @test length(freq_g) == length(gain_vals)
        @test all(gain_vals .>= 0)
    end

    @testset "Cross-spectrum custom options & type fallbacks" begin
        rng = Random.Xoshiro(28001)
        x3 = randn(rng, 512)
        y3 = randn(rng, 512)

        cs1 = cross_spectrum(x3, y3; segment_length=64)
        @test length(cs1.coherence) == div(64, 2) + 1

        cs2 = cross_spectrum(x3, y3; window=:hamming)
        @test all(0 .<= cs2.coherence .<= 1)

        x32 = Float32.(x3); y32 = Float32.(y3)
        @test cross_spectrum(x32, y32) isa MacroEconometricModels.CrossSpectrumResult
        @test cross_spectrum(x3, y32) isa MacroEconometricModels.CrossSpectrumResult{Float64}
        @test cross_spectrum(x32, y3) isa MacroEconometricModels.CrossSpectrumResult{Float64}

        x_int = round.(Int, x3 .* 10); y_int = round.(Int, y3 .* 10)
        @test cross_spectrum(x_int, y_int) isa MacroEconometricModels.CrossSpectrumResult
        @test cross_spectrum(x3, y_int) isa MacroEconometricModels.CrossSpectrumResult{Float64}
        @test cross_spectrum(x_int, y3) isa MacroEconometricModels.CrossSpectrumResult{Float64}
    end

    @testset "cross_spectrum single-segment warn (#209 R-32)" begin
        rng = Random.Xoshiro(3209)
        xs = randn(rng, 40)
        ys = randn(rng, 40)
        @test_logs (:warn,) match_mode = :any cross_spectrum(xs, ys; segment_length=40)
        cs_s = cross_spectrum(xs, ys; segment_length=40)
        @test all(cs_s.coherence .>= 1 - 1e-8)
    end
end

@testset "Band Power, Bandpass Filter & Transfer Functions" begin
    @testset "band_power & edge cases" begin
        rng = Random.Xoshiro(10001)
        r = periodogram(randn(rng, 256))
        bp_full = band_power(r, 0.0, Float64(pi))
        @test bp_full > 0
        bp_partial = band_power(r, 0.5, 1.5)
        @test 0 < bp_partial < bp_full

        rng = Random.Xoshiro(33001)
        r2 = periodogram(randn(rng, 256))
        @test band_power(r2, 1.0, 1.01) >= 0
        @test band_power(r2, 0.0, 0.5) >= 0
        @test band_power(r2, 2.5, Float64(π)) >= 0
    end

    @testset "filter_bandpass & full-band/narrow-band" begin
        rng = Random.Xoshiro(11001)
        n = 256
        t_grid = collect(1:n)
        y = 3.0 .* sin.(2pi .* 0.1 .* t_grid) .+ 3.0 .* sin.(2pi .* 0.4 .* t_grid) .+ 0.1 .* randn(rng, n)

        bp_res = filter_bandpass(y, 0.4, 0.9)
        @test bp_res isa BandpassFilterResult{Float64}
        @test bp_res isa AbstractFilterResult
        @test trend(bp_res) .+ cycle(bp_res) ≈ y
        y_filt = cycle(bp_res)
        @test length(y_filt) == n
        @test all(isfinite.(y_filt))
        @test 0 < sum(y_filt .^ 2) < sum(y .^ 2)

        rng = Random.Xoshiro(34001)
        y2 = randn(rng, 128)
        energy_orig = sum((y2 .- mean(y2)) .^ 2)
        y_full = filter_bandpass(y2, 0.01, Float64(π) - 0.01).cycle
        @test sum(y_full .^ 2) > 0.5 * energy_orig
        y_narrow = filter_bandpass(y2, 1.0, 1.05).cycle
        @test sum(y_narrow .^ 2) < 0.5 * energy_orig
    end

    @testset "transfer_function & HP sin^4 half-power (#206)" begin
        tf_hp = transfer_function(:hp; lambda=1600)
        @test tf_hp isa MacroEconometricModels.TransferFunctionResult
        @test tf_hp.filter == :hp
        @test length(tf_hp.freq) == 256 && length(tf_hp.gain) == 256
        @test tf_hp.gain[1] < 0.01

        tf_bk = transfer_function(:baxter_king)
        @test tf_bk.filter == :baxter_king && length(tf_bk.gain) == 256

        tf_ham = transfer_function(:hamilton; h=8)
        @test tf_ham.filter == :hamilton && length(tf_ham.gain) == 256

        for (lambda, target_period) in ((1600.0, 39.70), (6.25, 9.77))
            tf = transfer_function(:hp; lambda=lambda, n_freq=2048)
            g = tf.gain
            f = tf.freq
            k = findfirst(i -> g[i] >= 0.5, eachindex(g))
            @test k !== nothing && k > 1
            ω = f[k-1] + (0.5 - g[k-1]) / (g[k] - g[k-1]) * (f[k] - f[k-1])
            @test isapprox(2π / ω, target_period; atol=0.3)
            ω_star = 2 * asin((16 * lambda)^(-1 / 4))
            @test isapprox(ω, ω_star; atol=1e-2)
        end
        @test tf_hp.gain[1] == 0.0
        @test tf_hp.gain[end] > 0.99
        @test all(diff(tf_hp.gain) .>= -1e-12)

        # Parameter variations
        @test transfer_function(:hp; lambda=6.25).gain[end] > 0.9
        @test transfer_function(:hp; lambda=129600).gain[end] > 0.9
        @test length(transfer_function(:baxter_king; K=4).gain) == 256
        @test length(transfer_function(:baxter_king; K=24).gain) == 256
        @test length(transfer_function(:hamilton; h=4).gain) == 256
        @test length(transfer_function(:hamilton; h=16).gain) == 256
        tf_nf = transfer_function(:hp; n_freq=64)
        @test length(tf_nf.gain) == 64 && length(tf_nf.freq) == 64
    end
end
