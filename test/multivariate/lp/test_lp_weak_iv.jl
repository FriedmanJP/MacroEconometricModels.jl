# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics
using Distributions

function _lpiv_sim_local(T_obs::Int; pi1::Float64=1.5, seed::Int=1, theta::Float64=1.0,
                         endog_corr::Float64=0.6, sigma_e::Float64=1.0)
    rng = Random.Xoshiro(seed)
    z = randn(rng, T_obs)
    v = randn(rng, T_obs)
    s = pi1 .* z .+ v
    y = zeros(T_obs)
    x2 = zeros(T_obs)
    for t in 2:T_obs
        y[t] = 0.5 * y[t - 1] + theta * s[t] + endog_corr * v[t] + sigma_e * randn(rng)
        x2[t] = 0.3 * x2[t - 1] + 0.4 * s[t] + randn(rng)
    end
    return hcat(s, y, x2), reshape(z, :, 1)
end

@testset "LP-IV Weak-Instrument-Robust Inference (MOP F & Exact AR Bands)" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    Y_strong, Z_strong = _lpiv_sim_local(400; pi1=1.5, seed=3, theta=1.0)
    m_strong = estimate_lp_iv(Y_strong, 1, Z_strong, 5; lags=2, varnames=["s", "y", "x2"])

    Y_weak, Z_weak = _lpiv_sim_local(200; pi1=0.05, seed=7, theta=1.0)
    m_weak = M._suppress_warnings() do
        estimate_lp_iv(Y_weak, 1, Z_weak, 4; lags=2, varnames=["s", "y", "x2"])
    end

    # =========================================================================
    # Pillar 1: Montiel Olea-Pflueger Effective F Exact Algebraic Identity
    # =========================================================================
    @testset "1. MOP effective F: exact hand reconstruction & homoskedastic reduction" begin
        mop = montiel_olea_pflueger_f(m_strong)
        @test mop isa MontielOleaPfluegerF{Float64}
        @test mop.n_instruments == 1 && mop.tau == 0.10 && mop.critical_value == 23.11
        @test !mop.weak && mop.f_effective > mop.critical_value

        _, endog, Zh, W = M._lp_iv_horizon_pieces(m_strong, 0)
        Zt = M._partial_out(Zh, W)
        xt = M._partial_out(endog, W)
        pi_hat = (Zt' * Zt) \ (Zt' * xt)
        resid = xt .- Zt * pi_hat
        V = M.newey_west(Matrix(Zt), resid; bandwidth=mop.bandwidth)
        signal = dot(xt, Zt * pi_hat)
        noise = tr(V * (Zt' * Zt))
        @test isapprox(mop.f_effective, signal / noise; atol=1e-10)

        # Homoskedastic reduction to classical F
        sigma2 = dot(resid, resid) / (length(xt) - size(Zh, 2) - size(W, 2))
        V_homo = sigma2 * inv(Matrix(Zt' * Zt))
        classical_f = signal / (size(Zh, 2) * sigma2)
        @test isapprox(signal / tr(V_homo * (Zt' * Zt)), classical_f; atol=1e-10)
        @test isapprox(mop.f_effective, classical_f; rtol=0.30)

        # Tabulated bias targets & fixed bandwidth
        cvs = [montiel_olea_pflueger_f(m_strong; tau=t).critical_value for t in (0.05, 0.10, 0.20, 0.30)]
        @test cvs == [37.42, 23.11, 15.06, 12.04]
        @test montiel_olea_pflueger_f(m_strong; bandwidth=6).bandwidth == 6

        # Weak-instrument verdict & show/report
        mop_w = montiel_olea_pflueger_f(m_weak)
        @test mop_w.weak && mop_w.f_effective < mop_w.critical_value
        out_w = sprint(show, mop_w)
        @test occursin("Montiel Olea-Pflueger", out_w) && occursin("WEAK instruments", out_w)
        @test report(mop_w) === nothing
    end

    # =========================================================================
    # Pillar 1 & 3: MV2-M06 Exact Closed-Form Quadratic AR Inversion & Collinear Z
    # =========================================================================
    @testset "2. MV2-M06: exact quadratic AR endpoints, zero ray truncation & rank-deficient Z" begin
        band_s = lp_iv_ar_band(m_strong; responses=[2], conf_level=0.95)
        @test band_s isa LPIVARBand{Float64}
        @test band_s.horizon == 5 && size(band_s.lower) == (6, 1)
        @test all(band_s.bounded) && !any(band_s.is_empty)
        @test band_s.lower[1, 1] < 1.0 < band_s.upper[1, 1]

        # Exact closed-form endpoints satisfy AR(lo) == crit and AR(hi) == crit to < 1e-8!
        for h in 0:2
            Y_h, endog, Z, W = M._lp_iv_horizon_pieces(m_strong, h)
            Zb, _, _ = M._ar_excluded_basis(hcat(endog, W), hcat(Z, W), [1])
            Xen = reshape(endog, :, 1)
            bw = band_s.bandwidths[h + 1, 1]
            yv = Vector{Float64}(Y_h[:, 2])
            ar_lo = M._ar_stat(yv, Xen, W, Zb, [band_s.lower[h + 1, 1]], :hac, size(Z, 2) + size(W, 2); bandwidth=bw)[1]
            ar_hi = M._ar_stat(yv, Xen, W, Zb, [band_s.upper[h + 1, 1]], :hac, size(Z, 2) + size(W, 2); bandwidth=bw)[1]
            @test isapprox(ar_lo, band_s.critical_value; atol=1e-7)
            @test isapprox(ar_hi, band_s.critical_value; atol=1e-7)
        end

        # Strong IV: AR band tracks Wald band tightly
        wald = irf(m_strong; conf_level=0.95)
        @test isapprox(band_s.point[:, 1], wald.values[:, 2]; atol=1e-12)
        @test maximum(abs, band_s.lower[:, 1] .- band_s.wald_lower[:, 1]) < 0.05
        @test maximum(abs, band_s.upper[:, 1] .- band_s.wald_upper[:, 1]) < 0.05

        # MV2-M06: weak IV ray detection is invariant to narrow `span = 1.0` (zero ray truncation!)
        band_w_narrow = lp_iv_ar_band(m_weak; responses=[2], conf_level=0.95, span=1.0)
        band_w_wide = lp_iv_ar_band(m_weak; responses=[2], conf_level=0.95, span=50.0)
        @test !all(band_w_narrow.bounded)
        @test band_w_narrow.bounded == band_w_wide.bounded
        @test band_w_narrow.sets == band_w_wide.sets
        @test all(isfinite, band_w_narrow.wald_lower) && all(isfinite, band_w_narrow.wald_upper)

        out_b = sprint(show, band_w_narrow)
        @test occursin("Anderson-Rubin", out_b) && occursin("∞", out_b) && occursin("over-confident", out_b)
        @test report(band_w_narrow) === nothing

        # MV2-M06: rank-deficient duplicate Z column (q = 2, effective rank qh = 1) matches q = 1 exact AR band!
        Z_dup = hcat(Z_strong, Z_strong)
        m_dup = M._suppress_warnings() do
            estimate_lp_iv(Y_strong, 1, Z_dup, 3; lags=2)
        end
        b_dup = lp_iv_ar_band(m_dup; responses=[2], conf_level=0.95)
        b_one = lp_iv_ar_band(m_strong; responses=[2], conf_level=0.95)
        @test isapprox(b_dup.lower[1:4, 1], b_one.lower[1:4, 1]; atol=1e-7)
        @test isapprox(b_dup.upper[1:4, 1], b_one.upper[1:4, 1]; atol=1e-7)
    end

    # =========================================================================
    # Pillar 2: HAC Lag Scaling, Multi-Instrument (q = 2) & Subset Parity
    # =========================================================================
    @testset "3. HAC lag scaling, multiple instruments (q = 2) & subset parity" begin
        m_h10 = estimate_lp_iv(Y_strong, 1, Z_strong, 10; lags=2)
        b_h10 = lp_iv_ar_band(m_h10; responses=[2])
        for h in 0:10
            @test b_h10.bandwidths[h + 1, 1] >= h + 1
        end
        @test b_h10.bandwidths[end, 1] > b_h10.bandwidths[1, 1]
        @test all(==(4), lp_iv_ar_band(m_h10; responses=[2], bandwidth=4).bandwidths)

        # Subset selection reproduces exact column of full call & own-shock h = 0 is [1, 1]
        b_all = lp_iv_ar_band(m_strong)
        b_sub = lp_iv_ar_band(m_strong; responses=[2])
        @test b_all.level == 0.68 && size(b_all.lower) == (6, 3)
        @test b_all.lower[1, 1] == 1.0 && b_all.upper[1, 1] == 1.0
        @test isapprox(b_sub.lower[:, 1], b_all.lower[:, 2]; atol=1e-10)
        @test b_sub.bandwidths[:, 1] == b_all.bandwidths[:, 2]

        # Higher confidence level strictly widens bands
        b90 = lp_iv_ar_band(m_strong; responses=[2], conf_level=0.90)
        b99 = lp_iv_ar_band(m_strong; responses=[2], conf_level=0.99)
        @test b99.critical_value > b90.critical_value
        @test all(b99.upper[:, 1] .>= b90.upper[:, 1] .- 1e-8)
        @test all(b99.lower[:, 1] .<= b90.lower[:, 1] .+ 1e-8)

        # Multi-instrument q = 2 strong vs weak AR band
        let rng = Xoshiro(8301)
            Z2_s = hcat(Z_strong, 0.6 .* Z_strong .+ 0.8 .* randn(rng, size(Z_strong, 1), 1))
            m2_s = estimate_lp_iv(Y_strong, 1, Z2_s, 2; lags=2)
            b2_s = lp_iv_ar_band(m2_s; responses=[2], conf_level=0.95, n_grid=121)
            @test b2_s.df1 == 2 && all(b2_s.bounded) && b2_s.lower[1, 1] < 1.0 < b2_s.upper[1, 1]

            Z2_w = randn(rng, size(Y_weak, 1), 2)
            m2_w = M._suppress_warnings() do
                estimate_lp_iv(Y_weak, 1, Z2_w, 1; lags=2)
            end
            b2_w = lp_iv_ar_band(m2_w; responses=[2], conf_level=0.95, n_grid=61, span=2.0)
            @test !all(b2_w.bounded)
        end
    end

    # =========================================================================
    # Pillar 4: Compact MC Coverage Under Weak Instruments & Hansen J Size
    # =========================================================================
    @testset "4. Weak-IV AR coverage (R = 100) & Hansen J size across horizons" begin
        nrep = 100
        theta_true = 1.0
        cov_ar = 0
        cov_wald = 0
        for s in 1:nrep
            # Weak instrument (pi1 = 0.05) + strong endogeneity: 2SLS Wald suffers severe bias
            # while exact Anderson-Rubin preserves >= 90% coverage
            Y_c, Z_c = _lpiv_sim_local(150; pi1=0.05, seed=3000 + s, theta=theta_true,
                                       endog_corr=1.8, sigma_e=0.4)
            m_c = M._suppress_warnings() do
                estimate_lp_iv(Y_c, 1, Z_c, 1; lags=2)
            end
            b_c = M._suppress_warnings() do
                lp_iv_ar_band(m_c; responses=[2], conf_level=0.95)
            end
            cov_ar += any(a <= theta_true <= b for (a, b) in b_c.sets[1, 1])
            cov_wald += b_c.wald_lower[1, 1] <= theta_true <= b_c.wald_upper[1, 1]
        end
        @test cov_ar / nrep >= 0.90
        @test cov_ar > cov_wald + 10

        # Hansen J properly sized across h = 0:2 (degenerate own-shock equation excluded at h = 0)
        for h in 0:2
            n_rej = 0
            for s in 1:40
                Y_j, Z1 = _lpiv_sim_local(260; pi1=1.2, seed=4000 + s)
                Z2 = let rng = Xoshiro(5000 + s)
                    0.9 .* Z1 .+ 0.3 .* randn(rng, size(Z1, 1), 1)
                end
                m_j = estimate_lp_iv(Y_j, 1, hcat(Z1, Z2), 2; lags=2)
                sj = test_sargan(m_j, h)
                @test sj.valid && isfinite(sj.J_stat) && sj.J_stat >= 0
                @test isapprox(sj.p_value, ccdf(Chisq(sj.df), sj.J_stat); atol=1e-12)
                n_rej += sj.p_value < 0.05
            end
            @test n_rej <= 8
        end
    end

    # =========================================================================
    # Pillar 6: Weak-IV Warning (#982) & Validation Error Sweep
    # =========================================================================
    @testset "5. DIAG-05 (#982) warning & validation sweep" begin
        let rng = Xoshiro(9824)
            Y_u = randn(rng, 150, 2)
            Z_u = randn(rng, 150, 1)
            m_u = @test_logs (:warn, r"weak instruments.*h ="i) match_mode=:any estimate_lp_iv(
                Y_u, 1, Z_u, 3; lags=2)
            @test any(<(10.0), m_u.first_stage_F)
        end

        @test_throws ArgumentError montiel_olea_pflueger_f(m_strong; tau=0.15)
        @test_throws ArgumentError montiel_olea_pflueger_f(m_strong; bandwidth=-1)
        @test_throws ArgumentError lp_iv_ar_band(m_strong; conf_level=1.5)
        @test_throws ArgumentError lp_iv_ar_band(m_strong; n_grid=2)
        @test_throws ArgumentError lp_iv_ar_band(m_strong; span=-1)
        @test_throws ArgumentError lp_iv_ar_band(m_strong; bandwidth=-1)
        @test_throws ArgumentError lp_iv_ar_band(m_strong; responses=[9])
    end
end
