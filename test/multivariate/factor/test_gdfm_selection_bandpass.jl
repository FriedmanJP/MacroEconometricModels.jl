# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random

@testset "Generalized Dynamic Factor Model — Selection, Filtering & Band-Pass" begin

    # ==========================================================================
    # Factor Number Selection (Eigenvalue Ratio, Hallin-Liška, Bai-Ng, AW)
    # ==========================================================================

    @testset "Information Criteria Computation & Validation" begin
        rng = Random.Xoshiro(34567)
        T_obs, N, max_q = 200, 20, 5
        X = randn(rng, T_obs, N)
        ic = select_gdfm_factors(X, max_q; method=:eigenvalue_ratio)

        @test length(ic.eigenvalue_ratios) >= 1
        @test length(ic.cumulative_variance) == max_q
        @test length(ic.avg_eigenvalues) == max_q
        @test issorted(ic.cumulative_variance)
        @test ic.cumulative_variance[end] <= 1.0 + 1e-10
        @test 1 <= ic.q_ratio <= max_q
        @test 1 <= ic.q_variance <= max_q
        @test ic.boundary isa Bool
        @test ic.boundary == (ic.q_variance == max_q && ic.cumulative_variance[end] < 0.9 - 1e-14)

        rng = Random.Xoshiro(45678)
        X2 = dgp_dynamic_factors(rng; N=30, T=300, idio_sd=0.2).X
        ic2 = select_gdfm_factors(X2, 5; method=:eigenvalue_ratio)
        @test ic2.avg_eigenvalues[1] > ic2.avg_eigenvalues[3]
        @test ic2.avg_eigenvalues[2] > ic2.avg_eigenvalues[3]
        @test ic2.q_ratio <= 3

        rng = Random.Xoshiro(90123)
        Xv = randn(rng, 100, 10)
        @test_throws ArgumentError select_gdfm_factors(Xv, 0; method=:eigenvalue_ratio)
        @test_throws ArgumentError select_gdfm_factors(Xv, 11; method=:eigenvalue_ratio)

        # Boundary warning when cumulative variance < 90% at max_q
        rng = Random.Xoshiro(71901)
        ic_warn = @test_logs (:warn, r"q_variance") select_gdfm_factors(
            randn(rng, 80, 12), 2; method=:eigenvalue_ratio)
        @test ic_warn.boundary && ic_warn.q_variance == 2
        @test haskey(ic_warn, :q_ratio) && haskey(ic_warn, :eigenvalue_ratios) &&
              haskey(ic_warn, :cumulative_variance) && haskey(ic_warn, :avg_eigenvalues)
    end

    @testset "Hallin–Liška and Bai–Ng recover q=2 in ≥8/10 replications" begin
        n_rep, T_obs, N, q_true = 10, 500, 100, 2
        n_hl = 0
        n_bn = 0
        for i in 1:n_rep
            rng = Random.Xoshiro(71900 + i)
            u = randn(rng, T_obs, q_true)
            for t in 2:T_obs
                u[t, :] .+= 0.4 .* u[t-1, :]
            end
            Λ0 = randn(rng, N, q_true)
            Λ1 = randn(rng, N, q_true)
            X = u * Λ0'
            X[2:end, :] .+= u[1:end-1, :] * Λ1'
            X .+= 0.5 .* randn(rng, T_obs, N)
            hl = select_gdfm_factors(X, 8; method=:hallin_liska)
            @test hl isa HallinLiskaResult
            n_hl += (hl.q == q_true)
            bn = bai_ng_q(X, 4; p=1)
            @test bn isa BaiNgQResult
            n_bn += (bn.q_D1 == q_true)
        end
        @test n_hl >= 8
        @test n_bn >= 8

        rng = Random.Xoshiro(71999)
        u = randn(rng, T_obs, q_true)
        X = u * randn(rng, N, q_true)'
        X[2:end, :] .+= u[1:end-1, :] * randn(rng, N, q_true)'
        X .+= 0.5 .* randn(rng, T_obs, N)
        aw = amengual_watson_q(X, 4; p=1)
        @test aw isa AmengualWatsonResult && aw.q >= 1
        @test sprint(show, select_gdfm_factors(
            X[:, 1:20], 3; method=:hallin_liska, subpanels=2, c_grid=range(0, 2; length=20))) isa String
    end

    # ==========================================================================
    # Non-Circular Finite-Lag Filter & Historical Decomposition (#893)
    # ==========================================================================

    @testset "Non-circular finite-lag filter: 20σ end-of-sample spike invariance (#893)" begin
        rng = Random.Xoshiro(89310)
        T_obs, N, q = 150, 12, 2
        X = dgp_dynamic_factors(rng; N=N, T=T_obs, idio_sd=0.2).X
        X_spike = copy(X)
        X_spike[end, :] .+= 20.0 .* vec(std(X; dims=1))

        spec = :lag_window
        m = estimate_gdfm(X, q; spectral=spec, standardize=false)
        n_freq = size(m.loadings_spectral, 3)
        M = MacroEconometricModels._gdfm_filter_halfwidth(T_obs, n_freq, spec, m.bandwidth)
        t_hi = T_obs - M - 1
        @test t_hi >= 1

        chi_base = MacroEconometricModels._reconstruct_time_domain(
            m.loadings_spectral, X, m.frequencies; spectral=spec, bandwidth=m.bandwidth)
        chi_spike = MacroEconometricModels._reconstruct_time_domain(
            m.loadings_spectral, X_spike, m.frequencies; spectral=spec, bandwidth=m.bandwidth)
        @test maximum(abs, chi_spike[1:t_hi, :] - chi_base[1:t_hi, :]) < 1e-12

        B0, B_pos, B_neg = MacroEconometricModels._factor_filter_kernels(
            m.loadings_spectral, T_obs, spec, M)
        X_pad_b = MacroEconometricModels._reflect_pad(X, M)
        X_pad_s = MacroEconometricModels._reflect_pad(X_spike, M)
        F_raw_b = X * transpose(B0)
        F_raw_s = X_spike * transpose(B0)
        for k in 1:M
            F_raw_b .+= @view(X_pad_b[(M + 1 - k):(M + T_obs - k), :]) * transpose(B_pos[k])
            F_raw_b .+= @view(X_pad_b[(M + 1 + k):(M + T_obs + k), :]) * transpose(B_neg[k])
            F_raw_s .+= @view(X_pad_s[(M + 1 - k):(M + T_obs - k), :]) * transpose(B_pos[k])
            F_raw_s .+= @view(X_pad_s[(M + 1 + k):(M + T_obs + k), :]) * transpose(B_neg[k])
        end
        @test maximum(abs, F_raw_s[1:t_hi, :] - F_raw_b[1:t_hi, :]) < 1e-12

        F_norm_b = MacroEconometricModels._extract_time_domain_factors(
            X, m.loadings_spectral, m.frequencies; spectral=spec, bandwidth=m.bandwidth)
        F_norm_s = MacroEconometricModels._extract_time_domain_factors(
            X_spike, m.loadings_spectral, m.frequencies; spectral=spec, bandwidth=m.bandwidth)
        for j in 1:q
            s_j = dot(F_norm_b[1:t_hi, j], F_norm_s[1:t_hi, j]) /
                  dot(F_norm_b[1:t_hi, j], F_norm_b[1:t_hi, j])
            @test maximum(abs, F_norm_s[1:t_hi, j] .- s_j .* F_norm_b[1:t_hi, j]) < 1e-12
        end
    end

    @testset "Dynamic-lag reconstruction & q == N exactness (#893)" begin
        rng = Random.Xoshiro(89311)
        u = randn(rng, 500)
        X_dyn = hcat(u, vcat(0.0, u[1:end-1]))
        m = estimate_gdfm(X_dyn, 1; spectral=:lag_window, bandwidth=10, standardize=false)
        @test sqrt(mean(abs2, m.common_component[15:end-15, :] - X_dyn[15:end-15, :])) < 0.1

        for T_exact in (80, 81)
            X_ex = randn(Random.Xoshiro(89312 + T_exact), T_exact, 5)
            m_full = estimate_gdfm(X_ex, 5; spectral=:lag_window, standardize=false)
            @test maximum(abs, m_full.common_component - X_ex) < 1e-12
        end
    end

    @testset "GDFM Historical Decomposition & Exactness (#893)" begin
        rng = Random.Xoshiro(7291)
        T_obs, N, q = 400, 30, 2
        Φ = [0.8 0.0; 0.0 -0.5]
        Λ = zeros(N, q)
        Λ[1:15, 1] .= 1
        Λ[16:30, 2] .= 1
        Λ .+= 0.05 .* randn(rng, N, q)
        X = dgp_dynamic_factors(rng; A=Φ, Lambda=Λ, N=N, T=T_obs, idio_sd=0.15).X
        gdfm = estimate_gdfm(X, q; standardize=false, spectral=:lag_window)
        hd = historical_decomposition(gdfm)
        @test verify_decomposition(hd; tol=1e-8)
        chi_hat = dropdims(sum(hd.contributions[:, :, 1:q]; dims=3); dims=3)
        @test chi_hat ≈ gdfm.common_component atol=1e-8
        @test hd.contributions[:, :, q + 1] ≈ gdfm.idiosyncratic atol=1e-8
        for i in 1:N
            c1, c2 = hd.contributions[:, i, 1], hd.contributions[:, i, 2]
            if std(c1) > 1e-8 && std(c2) > 1e-8
                @test abs(cor(c1, c2)) < 0.1
            end
            vχ = var(chi_hat[:, i])
            vχ > 1e-8 && @test abs(vχ - (var(c1) + var(c2))) / vχ < 0.10
        end
        @test plot_result(hd) isa MacroEconometricModels.PlotOutput

        # Default standardize=true + exactness (< 1e-10)
        rng = Random.Xoshiro(7293)
        X2 = dgp_dynamic_factors(rng; A=zeros(2, 2), N=12, T=120, idio_sd=0.2).X .+ 5
        gdfm2 = estimate_gdfm(X2, 2)
        @test gdfm2.standardized
        hd2 = historical_decomposition(gdfm2)
        @test dropdims(sum(hd2.contributions[:, :, 1:2]; dims=3); dims=3) ≈ gdfm2.common_component atol=1e-8
        @test hd2.contributions[:, :, 3] ≈ gdfm2.idiosyncratic atol=1e-8
        @test verify_decomposition(hd2; tol=1e-8)
        @test maximum(abs, hd2.initial_conditions) < 1e-12

        rng = Random.Xoshiro(89313)
        X3 = dgp_dynamic_factors(rng; N=12, T=150, idio_sd=0.2).X .+ 3.0
        for std_flag in (true, false)
            g3 = estimate_gdfm(X3, 2; spectral=:lag_window, standardize=std_flag)
            hd3 = historical_decomposition(g3)
            @test verify_decomposition(hd3; tol=1e-10)
            @test maximum(abs, dropdims(sum(hd3.contributions[:, :, 1:2]; dims=3); dims=3) - g3.common_component) < 1e-10
            @test maximum(abs, dropdims(sum(hd3.contributions; dims=3); dims=3) - g3.X) < 1e-10
        end
    end

    # ==========================================================================
    # Band-Pass GDFM, Eurocoin Real-Time Indicator & Spectral FEVD (#897)
    # ==========================================================================

    @testset "_gdfmbp_gamma_band & bandpass_gdfm partition additivity (#897)" begin
        rng = Random.Xoshiro(89701)
        X_even = dgp_dynamic_factors(rng; N=14, T=160, idio_sd=0.25).X .+ 2.5
        X_odd = X_even[1:159, :]

        for X_case in (X_even, X_odd), std_flag in (true, false)
            gdfm = estimate_gdfm(X_case, 2; spectral=:lag_window, standardize=std_flag)
            ω0 = π / 4
            bp_lo = bandpass_gdfm(gdfm, (0.0, ω0))
            bp_hi = bandpass_gdfm(gdfm, (ω0, π))

            @test bp_lo isa BandPassGDFMResult{Float64}
            @test size(bp_lo.common_twosided) == size(gdfm.X)
            @test size(bp_lo.common_onesided) == size(gdfm.X)
            @test length(bp_lo.variance_share) == size(gdfm.X, 2)
            @test bp_lo.band == (0.0, ω0) && bp_lo.r == gdfm.r && bp_lo.varnames == gdfm.varnames
            @test all(s -> 0.0 <= s <= 1.0, bp_lo.variance_share)
            @test all(s -> 0.0 <= s <= 1.0, bp_hi.variance_share)
            @test maximum(abs, (bp_lo.common_twosided .+ bp_hi.common_twosided) .- gdfm.common_component) < 1e-11
            @test maximum(abs, (bp_lo.variance_share .+ bp_hi.variance_share) .- 1.0) < 1e-11
            @test maximum(abs, (bp_lo.common_onesided .+ bp_hi.common_onesided) .- gdfm.common_component_onesided) < 1e-11
        end

        gdfm_lw = estimate_gdfm(X_even, 2; spectral=:lag_window, standardize=true)
        for k in 0:2
            G_full = MacroEconometricModels._gdfmbp_gamma_band(
                gdfm_lw.spectral_density_chi, gdfm_lw.frequencies, k, 0.0, π)
            G_ref = MacroEconometricModels._gamma_from_spectrum(
                gdfm_lw.spectral_density_chi, gdfm_lw.frequencies, k)
            @test maximum(abs, G_full - G_ref) < 1e-11
            G_1 = MacroEconometricModels._gdfmbp_gamma_band(
                gdfm_lw.spectral_density_chi, gdfm_lw.frequencies, k, 0.0, π / 3)
            G_2 = MacroEconometricModels._gdfmbp_gamma_band(
                gdfm_lw.spectral_density_chi, gdfm_lw.frequencies, k, π / 3, π)
            @test maximum(abs, (G_1 + G_2) - G_full) < 1e-12
        end

        T_sel, N_sel = 240, 20
        t_grid = collect(1.0:T_sel)
        X_freq, f_slow = let rng = Random.Xoshiro(89702)
            fs = sin.(2π .* t_grid ./ 24.0) .+ 0.4 .* cos.(2π .* t_grid ./ 36.0)
            ff = sin.(2π .* t_grid ./ 3.0) .+ 0.3 .* cos.(2π .* t_grid ./ 2.5)
            L_slow = 0.8 .+ 0.4 .* rand(rng, N_sel)
            L_fast = (-0.5) .+ rand(rng, N_sel)
            L_fast[1] = 1.2
            Xf = fs * L_slow' .+ ff * L_fast' .+ 0.1 .* randn(rng, T_sel, N_sel)
            Xf, fs
        end
        gdfm_freq = estimate_gdfm(X_freq, 2; spectral=:lag_window, bandwidth=16)
        bp_low = bandpass_gdfm(gdfm_freq, (0.0, π / 6); r=3)
        bp_high = bandpass_gdfm(gdfm_freq, (π / 2, π); r=3)
        @test bp_low.r == 3
        @test cor(bp_low.common_twosided[25:end-25, 1], f_slow[25:end-25]) > 0.90
        @test mean(abs2, bp_low.common_twosided[:, 1]) > 0.1
        @test mean(bp_high.variance_share) > 0.1

        buf = IOBuffer()
        show(buf, bp_low)
        @test occursin("Band-Pass GDFM Decomposition", String(take!(buf)))
        report(IOBuffer(), bp_low)
        vals = ntuple(i -> getfield(bp_low, fieldnames(BandPassGDFMResult)[i]), fieldcount(BandPassGDFMResult))
        @test BandPassGDFMResult{Float64}(vals...).variance_share == bp_low.variance_share

        bp32 = bandpass_gdfm(estimate_gdfm(Float32.(X_even), 2), (0.0f0, Float32(π / 4)))
        @test bp32 isa BandPassGDFMResult{Float32}

        # MV4-M3: bandpass_gdfm works cleanly when gdfm has multi-lag projection (n_lags_proj > 0)
        gdfm_ml = estimate_gdfm(X_even, 2; spectral=:lag_window, n_lags_proj=2)
        bp_ml_lo = bandpass_gdfm(gdfm_ml, (0.0, π / 4))
        bp_ml_hi = bandpass_gdfm(gdfm_ml, (π / 4, π))
        @test bp_ml_lo isa BandPassGDFMResult{Float64}
        @test all(isfinite, bp_ml_lo.common_onesided)
        @test maximum(abs, (bp_ml_lo.common_twosided .+ bp_ml_hi.common_twosided) .- gdfm_ml.common_component) < 1e-11

        @test_throws ArgumentError bandpass_gdfm(gdfm_lw, (-0.1, 1.0))
        @test_throws ArgumentError bandpass_gdfm(gdfm_lw, (1.0, 0.5))
        @test_throws ArgumentError bandpass_gdfm(gdfm_lw, (0.0, π + 0.1))
        @test_throws ArgumentError bandpass_gdfm(gdfm_lw, (0.0, 1.0); r=1)
        @test_throws ArgumentError bandpass_gdfm(gdfm_lw, (0.0, 1.0); r=100)
    end

    @testset "Eurocoin real-time indicator (Altissimo et al. 2010) (#897)" begin
        rng = Random.Xoshiro(89703)
        T_obs, N = 240, 25
        t_grid = collect(1.0:T_obs)

        phi_low = 0.85
        u_low = randn(rng, T_obs)
        f_smooth = sin.(2π .* t_grid ./ 22.0) .+ 0.6 .* cos.(2π .* t_grid ./ 35.0)
        for t in 2:T_obs
            f_smooth[t] += 0.25 * (phi_low * (f_smooth[t - 1] - sin(2π * (t - 1) / 22.0)) + 0.3 * u_low[t])
        end
        f_hf = 1.4 .* sin.(2π .* t_grid ./ 3.0) .+ 0.7 .* cos.(2π .* t_grid ./ 2.5)

        lam_smooth = 0.7 .+ 0.6 .* rand(rng, N)
        lam_hf = randn(rng, N)
        lam_hf[1:2] .= [1.2, -1.0]
        X_ec = f_smooth * lam_smooth' .+ f_hf * lam_hf' .+ 0.2 .* randn(rng, T_obs, N) .+ 1.5
        target_smooth_true = 1.0 .+ 1.2 .* f_smooth
        target_obs = target_smooth_true .+ 1.1 .* f_hf .+ 0.15 .* randn(rng, T_obs)

        ec = eurocoin_indicator(X_ec, target_obs, 2; cutoff=π / 6)
        @test ec isa EurocoinResult{Float64}
        @test length(ec.indicator) == T_obs && length(ec.target_lowpass) == T_obs && length(ec.weights) == N
        @test ec.cutoff ≈ π / 6 && ec.q == 2 && ec.r == 2 && 0.0 <= ec.r2 <= 1.0
        @test length(ec) == T_obs && ec[end] == ec.indicator[end] && ec[1:5] == ec.indicator[1:5]

        X_c = X_ec .- mean(X_ec; dims=1)
        @test maximum(abs, (X_c * ec.weights .+ mean(target_obs)) .- ec.indicator) < 1e-11
        @test cor(ec.indicator, ec.target_lowpass) > 0.90
        @test cor(ec.indicator, target_smooth_true) > 0.90

        end_idx = (T_obs - 35):T_obs
        suppression = 1.0 - var(ec.indicator[end_idx] .- target_smooth_true[end_idx]) /
                            var(target_obs[end_idx] .- target_smooth_true[end_idx])
        @test suppression > 0.85

        ec_unstd = eurocoin_indicator(X_ec, target_obs, 2; cutoff=π / 6, r=4, standardize=false, kernel=:parzen)
        @test ec_unstd.r == 4 && cor(ec_unstd.indicator, ec_unstd.target_lowpass) > 0.90
        @test eurocoin_indicator(Float32.(X_ec), Float32.(target_obs), 2; cutoff=Float32(π / 6)) isa EurocoinResult{Float32}

        buf = IOBuffer()
        show(buf, ec)
        @test occursin("Eurocoin Real-Time Low-Frequency Indicator", String(take!(buf)))
        report(IOBuffer(), ec)
        vals = ntuple(i -> getfield(ec, fieldnames(EurocoinResult)[i]), fieldcount(EurocoinResult))
        @test EurocoinResult{Float64}(vals...).r2 == ec.r2

        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs[1:end-1], 2)
        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs, 0)
        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs, 2; cutoff=0.0)
        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs, 2; cutoff=π)
        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs, 2; r=1)
        @test_throws ArgumentError eurocoin_indicator(X_ec, target_obs, 2; kernel=:bad)
    end

    @testset "spectral_fevd across StructuralDFM methods & infinite GDFM (#897)" begin
        rng = Random.Xoshiro(89704)
        sim = dgp_dynamic_factors(rng; A=[0.75 0.0; 0.0 0.2], N=18, T=180, idio_sd=0.35)
        gdfm = estimate_gdfm(sim.X, 2; r=3, spectral=:lag_window, bandwidth=8)

        sdfm_fglr = estimate_structural_dfm(gdfm; method=:fglr, r=3, p=2, H=24)
        sdfm_fhlz = estimate_structural_dfm(gdfm; method=:fhlz, p=2, n_perm=6, H=24, seed=123)

        for m in (sdfm_fglr, sdfm_fhlz)
            s_no = fevd(m; view=:spectral)
            @test s_no isa SpectralFEVDResult{Float64} && s_no isa AbstractFEVD
            @test size(s_no.shares) == (18, 2) && !s_no.include_idiosyncratic && length(s_no.shock_names) == 2
            @test all(>=(0.0), s_no.shares) && all(abs.(sum(s_no.shares; dims=2) .- 1.0) .< 1e-11)
            @test point_estimate(s_no) == s_no.shares && !has_uncertainty(s_no) && uncertainty_bounds(s_no) === nothing

            s_id = fevd(m, (2π / 32, 2π / 6); view=:spectral, include_idiosyncratic=true)
            @test size(s_id.shares) == (18, 3) && s_id.include_idiosyncratic && s_id.shock_names[end] == "Idiosyncratic"
            @test all(>=(0.0), s_id.shares) && all(>=(0.0), s_id.power_band)
            @test all(abs.(sum(s_id.shares; dims=2) .- 1.0) .< 1e-11)
        end

        sdfm_std = estimate_structural_dfm(gdfm; method=:fglr, r=3, p=2, units=:standardized)
        s_lr = fevd(sdfm_std, (0.0, 2π / 24); view=:spectral, include_idiosyncratic=true)
        s_hf = fevd(sdfm_std, (2π / 4, π); view=:spectral, include_idiosyncratic=true)
        @test all(abs.(sum(s_lr.shares; dims=2) .- 1.0) .< 1e-11)
        @test all(abs.(sum(s_hf.shares; dims=2) .- 1.0) .< 1e-11)
        @test any(abs.(s_lr.shares .- s_hf.shares) .> 1e-3)

        s_show = fevd(sdfm_fglr; view=:spectral, include_idiosyncratic=true)
        buf = IOBuffer()
        show(buf, s_show)
        @test occursin("Spectral FEVD", String(take!(buf)))
        report(IOBuffer(), s_show)
        vals = ntuple(i -> getfield(s_show, fieldnames(SpectralFEVDResult)[i]), fieldcount(SpectralFEVDResult))
        @test SpectralFEVDResult{Float64}(vals...).shares == s_show.shares

        # Float32 StructuralDFM spectral FEVD
        gdfm32 = estimate_gdfm(Float32.(sim.X), 2; r=3, bandwidth=8)
        fv64 = sdfm_fglr.factor_var
        fv32 = VARModel(Float32.(fv64.Y), fv64.p, Float32.(fv64.B), Float32.(fv64.U),
                        Float32.(fv64.Sigma), Float32(fv64.aic), Float32(fv64.bic),
                        Float32(fv64.hqic), fv64.varnames)
        sdfm32 = StructuralDFM{Float32}(
            gdfm32, fv32, Float32.(sdfm_fglr.B0), Float32.(sdfm_fglr.Q),
            sdfm_fglr.identification, Float32.(sdfm_fglr.structural_irf),
            Float32.(sdfm_fglr.loadings_td), sdfm_fglr.p_var, sdfm_fglr.shock_names,
            sdfm_fglr.varnames, Float32.(sdfm_fglr.K), sdfm_fglr.r, sdfm_fglr.method,
            Float32.(sdfm_fglr.static_factors), Float32.(sdfm_fglr.loadings_static),
            Float32(sdfm_fglr.shock_variance_share), sdfm_fglr.units, nothing,
            Float32(sdfm_fglr.acceptance_rate), sdfm_fglr.id_order,
            sdfm_fglr.lag_criterion, Float32(sdfm_fglr.max_eigenvalue_modulus),
            nothing, Float32(sdfm_fglr.first_stage_F), nothing)
        s32 = fevd(sdfm32; view=:spectral, include_idiosyncratic=true)
        @test s32 isa SpectralFEVDResult{Float32}
        @test all(abs.(sum(s32.shares; dims=2) .- 1.0f0) .< 1.0f-5)

        @test_throws ArgumentError fevd(sdfm_fglr, (-0.1, 1.0); view=:spectral)
        @test_throws ArgumentError fevd(sdfm_fglr, (1.0, 1.0); view=:spectral)
        @test_throws ArgumentError fevd(sdfm_fglr, (0.5, π + 0.1); view=:spectral)

        # Infinite-GDFM DGP consumer sweep (bandpass + FGLR spectral FEVD)
        sim_inf = dgp_infinite_gdfm(Xoshiro(1105); T=80, N=10, q=2)
        gdfm_1s = estimate_gdfm(sim_inf.X, 2; r=3, spectral=:lag_window, bandwidth=6)
        @test length(common_variance_share(gdfm_1s)) == size(sim_inf.X, 2)
        @test haskey(spectral_eigenvalue_plot_data(gdfm_1s), :eigenvalues)
        bp_inf = bandpass_gdfm(gdfm_1s, (0.0, Float64(π / 4)))
        @test bp_inf isa BandPassGDFMResult{Float64}
        sdfm_g = estimate_structural_dfm(gdfm_1s; method=:fglr, r=3, p=1, H=6)
        @test fevd(sdfm_g; view=:spectral) isa SpectralFEVDResult{Float64}
    end
end
