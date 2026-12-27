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

        # TS1-L1: OLS PACF on constant series returns finite zeros (no singular blowup)
        r_pacf_ols = pacf(const_series; lags=10, method=:ols)
        @test all(r_pacf_ols.pacf .== 0) && all(isfinite, r_pacf_ols.pacf)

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

        # TS1-M10: symmetric Baxter-King has zero phase and honors custom pl/pu passband
        @test all(iszero, tf_bk.phase)
        tf_bk_custom = transfer_function(:baxter_king; pl=4, pu=12, K=12)
        @test argmax(tf_bk_custom.gain) > argmax(tf_bk.gain)
    end
end

@testset "Wave 2 Econometric Rigor: Burg, Parseval, Odd-n Grids & Spectral CIs" begin
    M = MacroEconometricModels

    @testset "TS1-C2: Exact Burg recursion recovery on AR(2)" begin
        # Simulate AR(2): y_t = 1.4 y_{t-1} - 0.7 y_{t-2} + ε_t  =>  a_true = [-1.4, 0.7], σ² = 1
        rng = Xoshiro(20301)
        n = 2000
        y = dgp_arima(rng; phi=[1.4, -0.7], sigma=1.0, T=n).y
        yd = y .- mean(y)
        a_burg, s2_burg = M._burg_coefficients(yd, 2)
        @test length(a_burg) == 2
        @test a_burg[1] ≈ -1.4 atol=0.06
        @test a_burg[2] ≈ 0.7 atol=0.06
        @test s2_burg ≈ 1.0 atol=0.12

        # Independent reference Burg recursion (exact textbook algorithm)
        ef = copy(yd); eb = copy(yd); a_ref = zeros(2); s2_ref = mean(abs2, yd)
        for k in 1:2
            num = sum(ef[t] * eb[t-1] for t in (k+1):n)
            den = sum(ef[t]^2 + eb[t-1]^2 for t in (k+1):n)
            rc = -2.0 * num / den
            a_new = copy(a_ref); a_new[k] = rc
            for j in 1:(k-1); a_new[j] = a_ref[j] + rc * a_ref[k-j]; end
            a_ref .= a_new
            s2_ref *= (1.0 - rc^2)
            ef_p = copy(ef); eb_p = copy(eb)
            for t in (k+1):n
                ef[t] = ef_p[t] + rc * eb_p[t-1]
                eb[t] = eb_p[t-1] + rc * ef_p[t]
            end
        end
        @test a_burg ≈ a_ref atol=1e-12
        @test s2_burg ≈ s2_ref atol=1e-12

        # AR(2) parametric spectrum peaks near theoretical resonance cos⁻¹(1.4 / (2√0.7)) ≈ 0.58 rad
        sp = spectral_density(y; method=:ar, order=2, n_freq=512)
        ω_theory = acos(1.4 / (2 * sqrt(0.7)))
        @test abs(sp.freq[argmax(sp.density)] - ω_theory) < 0.08
    end

    @testset "TS1-H3: Exact Parseval identity in band_power (even & odd n)" begin
        rng = Xoshiro(20302)
        for n in (128, 127, 256, 255)
            y = 3.0 .* randn(rng, n) .+ 5.0
            p = periodogram(y; window=:rectangular)
            @test band_power(p, 0.0, Float64(π)) ≈ var(y; corrected=false) rtol=1e-10
        end
        # Scale homogeneity (Pillar 3): y -> 10y scales spectral density & band power by 100
        y0 = randn(rng, 128)
        @test band_power(periodogram(10.0 .* y0), 0.0, Float64(π)) ≈
              100.0 * band_power(periodogram(y0), 0.0, Float64(π)) rtol=1e-10
    end

    @testset "TS1-H4: Exact odd-n Fourier frequency grid across spectral estimators" begin
        n_odd = 15
        ω_true = 2π * 3 / n_odd   # = 0.4π
        t_grid = collect(0:(n_odd - 1))
        y_sin = sin.(ω_true .* t_grid)

        p_odd = periodogram(y_sin)
        @test p_odd.freq ≈ [2π * (k - 1) / n_odd for k in 1:(div(n_odd, 2) + 1)] atol=1e-12
        @test p_odd.freq[end] ≈ 14π / 15 atol=1e-12
        @test p_odd.freq[argmax(p_odd.density)] ≈ ω_true atol=1e-12

        sm_odd = spectral_density(y_sin; method=:smoothed, bandwidth=1)
        @test sm_odd.freq ≈ p_odd.freq atol=1e-12

        # Odd segment_length in Welch & cross_spectrum
        rng = Xoshiro(20303)
        x_long = randn(rng, 150)
        y_long = 0.8 .* x_long .+ 0.2 .* randn(rng, 150)
        w_odd = spectral_density(x_long; method=:welch, segment_length=15)
        @test w_odd.freq[end] ≈ 14π / 15 atol=1e-12
        cs_odd = cross_spectrum(x_long, y_long; segment_length=15)
        @test cs_odd.freq[end] ≈ 14π / 15 atol=1e-12
    end

    @testset "TS1-H5: Welch bandwidth ≤ π, overlap-adjusted DOF & AR spectral DOF ν=n/p" begin
        rng = Xoshiro(20304)
        y = randn(rng, 2000)

        # Welch bandwidth must stay within [0, π]
        rw = spectral_density(y; method=:welch, segment_length=64, overlap=0.5)
        @test 0 < rw.bandwidth <= Float64(π)

        # High overlap (0.9) yields fewer effective DOF per segment than disjoint segments (0.0)
        # Compare two Welch runs with the same number of segments vs inflated naive 2K formula:
        # at 0.9 overlap with seg_len=128, CI ratio must be strictly wider than naive Chisq(2K)
        rw90 = spectral_density(y; method=:welch, segment_length=128, overlap=0.9, conf_level=0.95)
        @test 0 < rw90.bandwidth <= Float64(π)
        # Count segments in rw90: step = floor(Int, 128 * 0.1) = 12, K = 157 segments
        # Naive 2K = 314 would make ci_upper/ci_lower ≈ 1.34; overlap-adjusted DOF is much smaller
        ratio_90 = mean(rw90.ci_upper ./ max.(rw90.ci_lower, 1e-30))
        @test ratio_90 > 1.45

        # AR spectral CI uses Priestley/Berk DOF ν = n / p (not 2(n - p))
        r_ar = spectral_density(y; method=:ar, order=10, conf_level=0.95)
        # At n=2000, p=10: ν = 200, ci_upper/density = 200 / quantile(Chisq(200), 0.025) ≈ 1.23
        ratio_hi = r_ar.ci_upper[1] / r_ar.density[1]
        ratio_lo = r_ar.ci_lower[1] / r_ar.density[1]
        @test 1.15 < ratio_hi < 1.35
        @test 0.75 < ratio_lo < 0.90
    end
end

@testset "v2.2.2 regressions: EMP-025, 026, 030, 031, 032, 034" begin
    # EMP-025: scale invariance across 1e-8 * x, x, 1e+8 * x for ACF/PACF/CCF/cross-spectrum
    rng = Xoshiro(222025)
    x0 = dgp_arima(rng; phi=[0.8], T=256).y
    y0 = 2.0 .* x0 .+ 0.3 .* randn(rng, 256)
    acf_ref = acf(x0; lags=5).acf
    pacf_ref = pacf(x0; lags=5, method=:levinson).pacf
    ccf_ref = ccf(x0, y0; lags=5).ccf
    cs_ref = cross_spectrum(x0, y0)
    for sc in (1e-8, 1e+8)
        @test acf(sc .* x0; lags=5).acf ≈ acf_ref atol=1e-12
        @test pacf(sc .* x0; lags=5, method=:levinson).pacf ≈ pacf_ref atol=1e-12
        @test acf_pacf(sc .* x0; lags=5).acf ≈ acf_ref atol=1e-12
        @test ccf(sc .* x0, sc .* y0; lags=5).ccf ≈ ccf_ref atol=1e-12
        cs_sc = cross_spectrum(sc .* x0, sc .* y0)
        @test cs_sc.coherence ≈ cs_ref.coherence atol=1e-12
        @test cs_sc.gain ≈ cs_ref.gain atol=1e-12
        @test cs_sc.phase ≈ cs_ref.phase atol=1e-12
        @test cs_sc.co_spectrum ≈ (sc^2) .* cs_ref.co_spectrum rtol=1e-11
    end
    _, coh_self = coherence(1e-8 .* x0, 1e-8 .* x0)
    @test all(v -> isapprox(v, 1.0; atol=1e-10), coh_self)
    # Non-dyadic constant series (fill(0.1)) still detected as constant
    @test all(iszero, acf(fill(0.1, 200); lags=5).acf)

    # EMP-026: _pacf_ols invariant under huge level shift (1e8 .+ x)
    p_ols_0 = pacf(x0; lags=5, method=:ols).pacf
    p_ols_shift = pacf(1e8 .+ x0; lags=5, method=:ols).pacf
    @test p_ols_shift ≈ p_ols_0 atol=1e-6

    # EMP-030: default Welch estimator is consistent (seg_len grows sublinearly, err drops)
    rng = Xoshiro(222030)
    true_spec(w) = abs2(1 + 0.4 * exp(-im * w)) / (2π * abs2(1 - 0.6 * exp(-im * w)))
    errs_512 = Float64[]
    errs_8192 = Float64[]
    nf_512 = 0
    nf_8192 = 0
    for _ in 1:8
        e_long = randn(rng, 8192)
        y_arma = zeros(8192)
        for t in 2:8192
            y_arma[t] = 0.6 * y_arma[t - 1] + e_long[t] + 0.4 * e_long[t - 1]
        end
        w_512 = spectral_density(y_arma[1:512]; method=:welch)
        w_8192 = spectral_density(y_arma; method=:welch)
        nf_512 = length(w_512.freq)
        nf_8192 = length(w_8192.freq)
        push!(errs_512, mean(abs.(log.(w_512.density[2:end] ./ true_spec.(w_512.freq[2:end])))))
        push!(errs_8192, mean(abs.(log.(w_8192.density[2:end] ./ true_spec.(w_8192.freq[2:end])))))
    end
    @test nf_8192 > nf_512
    @test mean(errs_8192) < 0.75 * mean(errs_512)

    # EMP-031: zero-energy window at segment_length=2 throws ArgumentError; n_freq=1 in :ar is finite
    @test_throws ArgumentError spectral_density(x0; method=:welch, segment_length=2)
    @test_throws ArgumentError cross_spectrum(x0, y0; segment_length=2)
    @test all(isfinite, spectral_density(x0; method=:welch, window=:rectangular, segment_length=2).density)
    r_ar1 = spectral_density(x0; method=:ar, order=1, n_freq=1)
    @test r_ar1.freq == [0.0]
    @test length(r_ar1.density) == 1
    @test isfinite(r_ar1.density[1])
    @test_throws ArgumentError spectral_density(x0; method=:ar, n_freq=0)

    # EMP-032: Daniell _spectral_smoothed excludes demeaned zero DC bin & adjusts boundary DOF
    rng = Xoshiro(222032)
    dc_vals = [spectral_density(randn(rng, 256); method=:smoothed, bandwidth=1).density[1] for _ in 1:200]
    @test isapprox(mean(dc_vals), 1.0 / (2π); rtol=0.15)
    r_sm = spectral_density(x0; method=:smoothed, bandwidth=3, conf_level=0.95)
    @test r_sm.ci_upper[1] / max(r_sm.density[1], 1e-30) > r_sm.ci_upper[10] / max(r_sm.density[10], 1e-30)

    # EMP-034: transfer_function(:baxter_king; pl=2), DC retention at f_low=0, dates forwarding
    tf_bk2 = transfer_function(:baxter_king; pl=2, pu=8, K=6)
    @test all(isfinite, tf_bk2.gain)
    @test all(iszero, tf_bk2.phase)
    y_dc = 10.0 .+ x0
    bp_dc = filter_bandpass(y_dc, 0.0, Float64(π))
    @test bp_dc.cycle ≈ y_dc atol=1e-10
    @test maximum(abs, bp_dc.trend) < 1e-10
    dts = ["t$i" for i in 1:length(x0)]
    bp_kw = filter_bandpass(x0; f_low=0.2, f_high=1.0, dates=dts)
    @test bp_kw.dates == dts
end
