# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# EV-11 (#419) — residual-based / parameter-stability cointegration tests:
# Engle–Granger, Phillips–Ouliaris (Ẑ_t, Ẑ_α), Hansen Lc, Park H(p,q).
#
# Oracles:
#   (1) Cross-impl: test_engle_granger matches statsmodels.tsa.stattools.coint (v0.14.4) and
#       _mackinnon_coint_pvalue matches statsmodels.tsa.adfvalues.mackinnonp to <1e-6.
#   (2) Analytic behaviour: reject on cointegrated / spurious DGPs, fail-to-reject on
#       independent random walks / stable cointegration, per each test's null.
#   (3) Published-value spot checks: PO Ẑ_α 5% (constant, N=2) ≈ −20.5 (Phillips–Ouliaris
#       1990 Table Ib); Hansen Lc 5% (constant, k=1) ≈ 0.57 (Hansen 1992 Table 1).
#   (4) Exact identities: Park p-value == χ²(q_add) upper tail of the statistic.

using Test, MacroEconometricModels, Random, Statistics, LinearAlgebra, Distributions
using DelimitedFiles
const MEM = MacroEconometricModels

# ---- DGP helpers (see provenance below) ----
# `coint_pair(12345, 200)` is the exact series fed to statsmodels `coint` for the
# oracle. MersenneTwister is not stable across Julia versions, so the exact series
# for the pinned (seed, T) oracle calls are committed as data/coint_pair_*.csv /
# data/indep_pair_*.csv (test/gen_ev_fixtures.jl); other (seed, T) stay RNG-driven.
function coint_pair(seed::Int, T::Int; beta::Float64=2.0, rho::Float64=0.5)
    f = joinpath(TEST_ROOT, "fixtures_data", "teststat", "coint_pair_$(seed)_$(T).csv")
    if beta == 2.0 && rho == 0.5 && isfile(f)
        d = readdlm(f, ',', Float64)
        return d[:, 1], d[:, 2]
    end
    rng = Xoshiro(seed)
    x = cumsum(randn(rng, T))
    e = zeros(T)
    for t in 2:T
        e[t] = rho * e[t-1] + randn(rng)
    end
    y = 1.0 .+ beta .* x .+ e
    return y, x
end
function indep_pair(seed::Int, T::Int)
    f = joinpath(TEST_ROOT, "fixtures_data", "teststat", "indep_pair_$(seed)_$(T).csv")
    if isfile(f)
        d = readdlm(f, ',', Float64)
        return d[:, 1], d[:, 2]
    end
    rng = Xoshiro(seed)
    x = cumsum(randn(rng, T))
    y = cumsum(randn(rng, T))
    return y, x
end

@testset "EV-11 Residual-Based Cointegration Tests" begin

    @testset "Engle-Granger: cross-impl vs statsmodels.coint" begin
        # statsmodels 0.14.4:
        #   d = np.loadtxt('coint.csv'); y,x = d[:,0], d[:,1]  (Julia coint_pair(12345,200))
        #   coint(y, x, trend='c', maxlag=1, autolag=None) -> (-7.184916, 0.0, ...)
        #   coint(y, x, trend='c', maxlag=0, autolag=None) -> (-7.831547, 0.0, ...)
        y, x = coint_pair(12345, 200)
        r1 = test_engle_granger(y, x; trend=:constant, lags=1)
        r0 = test_engle_granger(y, x; trend=:constant, lags=0)
        @test isapprox(r1.statistic, -7.184916; atol=1e-4)
        @test isapprox(r0.statistic, -7.831547; atol=1e-4)
        @test r1.pvalue < 1e-4
        @test r0.pvalue < 1e-4
        @test r1.N == 2 && r1.k == 1 && r1.lags == 1

        # Independent random walks: statsmodels coint(y2,x2,'c',maxlag=1,autolag=None)
        #   -> (-1.755262, 0.651187, ...); maxlag=0 -> (-1.642108, 0.702794, ...)
        yi, xi = indep_pair(999, 200)
        ri1 = test_engle_granger(yi, xi; trend=:constant, lags=1)
        ri0 = test_engle_granger(yi, xi; trend=:constant, lags=0)
        @test isapprox(ri1.statistic, -1.755262; atol=1e-4)
        @test isapprox(ri1.pvalue, 0.651187; atol=1e-4)
        @test isapprox(ri0.statistic, -1.642108; atol=1e-4)
        @test isapprox(ri0.pvalue, 0.702794; atol=1e-4)
    end

    @testset "MacKinnon coint p-value surface vs mackinnonp" begin
        # statsmodels.tsa.adfvalues.mackinnonp(stat, regression, N):
        @test isapprox(MEM._mackinnon_coint_pvalue(-3.5, :constant, 2), 0.03239539; atol=1e-6)
        @test isapprox(MEM._mackinnon_coint_pvalue(-2.0, :constant, 2), 0.52857808; atol=1e-6)
        @test isapprox(MEM._mackinnon_coint_pvalue(-4.5, :constant, 2), 0.00122467; atol=1e-6)
        @test isapprox(MEM._mackinnon_coint_pvalue(-1.0, :constant, 2), 0.90284723; atol=1e-6)
        @test isapprox(MEM._mackinnon_coint_pvalue(-3.5, :trend,    3), 0.19877651; atol=1e-6)
        @test isapprox(MEM._mackinnon_coint_pvalue(-4.5, :trend,    3), 0.01683024; atol=1e-6)
        # N=1 reproduces the univariate ADF surface (constant case).
        @test isapprox(MEM._mackinnon_coint_pvalue(-2.86, :constant, 1),
                       MEM._mackinnon_pvalue(-2.86, :constant); atol=1e-8)
        # Monotone decreasing in the statistic; saturates to [0,1].
        @test MEM._mackinnon_coint_pvalue(-8.0, :constant, 3) < MEM._mackinnon_coint_pvalue(-3.0, :constant, 3)
        @test MEM._mackinnon_coint_pvalue(-40.0, :constant, 2) == 0.0
        @test MEM._mackinnon_coint_pvalue(5.0, :constant, 2) == 1.0
        # Clamp N>6 without error.
        @test 0.0 <= MEM._mackinnon_coint_pvalue(-4.0, :trend, 9) <= 1.0
        @test_throws ArgumentError MEM._mackinnon_coint_pvalue(-3.0, :bogus, 2)
    end

    @testset "Engle-Granger: analytic behaviour + interface" begin
        y, x = coint_pair(2024, 250)
        rc = test_engle_granger(y, x)                    # default :aic
        @test rc.pvalue < 0.05                           # cointegrated -> reject (high power)
        # Aggregate size: independent RWs reject well below the ~100% power on cointegration.
        n_rej = count(1:40) do s
            yy, xx = indep_pair(3000 + s, 200)
            test_engle_granger(yy, xx).pvalue < 0.10
        end
        @test n_rej <= 12                                # empirical size near nominal, not 100%
        # Matrix convenience == vector call.
        rm = test_engle_granger(hcat(y, x); lags=2)
        rv = test_engle_granger(y, x; lags=2)
        @test rm.statistic == rv.statistic
        # trend variants and integer input promotion run.
        @test test_engle_granger(y, x; trend=:none) isa EngleGrangerResult
        @test test_engle_granger(y, x; trend=:trend) isa EngleGrangerResult
        @test test_engle_granger(round.(Int, y), x) isa EngleGrangerResult
        @test nobs(rc) == 250
        @test MEM.StatsAPI.pvalue(rc) == rc.pvalue
        @test occursin("Engle-Granger", sprint(show, rc))
        @test occursin("Engle", sprint(io -> refs(io, rc)))
    end

    @testset "Phillips-Ouliaris: Ẑ_t / Ẑ_α behaviour" begin
        y, x = coint_pair(2024, 250)
        pc = test_phillips_ouliaris(y, x)
        # Cointegrated: both statistics large-negative, both reject.
        @test pc.statistic < -3.0
        @test pc.z_alpha < -20.0
        @test pc.pvalue < 0.05
        @test pc.z_alpha_pvalue < 0.05
        # Aggregate size: independent RWs reject well below cointegrated power on both stats.
        n_zt = 0; n_za = 0
        for s in 1:40
            yy, xx = indep_pair(4000 + s, 200)
            p = test_phillips_ouliaris(yy, xx)
            p.pvalue < 0.10 && (n_zt += 1)
            p.z_alpha_pvalue < 0.10 && (n_za += 1)
        end
        @test n_zt <= 12
        @test n_za <= 12
        # Ẑ_t p-value shares the MacKinnon cointegration surface.
        @test isapprox(pc.pvalue, MEM._mackinnon_coint_pvalue(pc.statistic, :constant, 2); atol=1e-10)
        @test pc.N == 2 && pc.k == 1
        @test occursin("Phillips-Ouliaris", sprint(show, pc))

        # Published spot check: PO_ZA_CV 5% (constant, N=2) ≈ Phillips–Ouliaris (1990) −20.5.
        @test isapprox(MEM.PO_ZA_CV[:constant][2][2], -20.5; atol=2.0)
        # _po_za_pvalue is monotone decreasing and bracketed.
        @test MEM._po_za_pvalue(-50.0, :constant, 2) <= 0.01
        @test MEM._po_za_pvalue(-5.0,  :constant, 2) >  0.10
        @test 0.0 <= MEM._po_za_pvalue(-25.0, :constant, 2) <= 1.0
    end

    @testset "Hansen Lc: stable cointegration vs break" begin
        # Stable cointegration (fixed β): Lc should NOT reject.
        y, x = coint_pair(4321, 300; beta=1.5)
        m_stable = estimate_cointreg(y, x; method=:fmols, trend=:const)
        h_stable = test_hansen_instability(m_stable)
        @test h_stable.statistic >= 0.0
        @test h_stable.pvalue > 0.05                     # do not reject stability

        # Structural break in the cointegrating slope halfway: Lc SHOULD reject.
        rng = Xoshiro(555); T = 300
        xb = cumsum(randn(rng, T))
        e = 0.3 .* randn(rng, T)
        beta_t = vcat(fill(1.0, T ÷ 2), fill(3.0, T - T ÷ 2))
        yb = beta_t .* xb .+ e
        m_break = estimate_cointreg(yb, xb; method=:fmols, trend=:const)
        h_break = test_hansen_instability(m_break)
        @test h_break.statistic > h_stable.statistic
        @test h_break.pvalue < 0.05                      # reject stability

        @test nobs(h_stable) == 300
        @test occursin("Hansen", sprint(show, h_stable))
        # Published spot check: Lc 5% (constant, k=1) ≈ Hansen (1992) 0.57.
        @test isapprox(MEM.HANSEN_LC_CV[:constant][1][2], 0.57; atol=0.1)
    end

    @testset "Park H(p,q): cointegrated vs spurious" begin
        # Genuine cointegration: added superfluous trends are insignificant -> fail to reject.
        y, x = coint_pair(2024, 250)
        mc = estimate_cointreg(y, x; method=:fmols, trend=:const)
        pk = test_park_added(mc; q_add=2)
        @test pk.pvalue > 0.05
        @test pk.q_add == 2

        # Spurious regression: independent I(1) with divergent trend behaviour -> reject.
        yi, xi = indep_pair(31, 250)
        ms = estimate_cointreg(yi, xi; method=:fmols, trend=:const)
        pks = test_park_added(ms; q_add=2)
        @test pks.statistic > pk.statistic

        # Exact identity: p-value is the χ²(q_add) upper tail of the statistic.
        @test isapprox(pk.pvalue, ccdf(Chisq(pk.q_add), pk.statistic); atol=1e-12)
        @test isapprox(pks.pvalue, ccdf(Chisq(pks.q_add), pks.statistic); atol=1e-12)
        # Aggregate spurious-rejection over many seeds (Park H is asymptotic, so allow slack).
        n_reject = 0
        for s in 1:40
            yy, xx = indep_pair(1000 + s, 200)
            mm = estimate_cointreg(yy, xx; method=:fmols, trend=:const)
            test_park_added(mm; q_add=2).pvalue < 0.10 && (n_reject += 1)
        end
        @test n_reject >= 8                              # spurious trends detected far above size

        @test occursin("Park", sprint(show, pk))
        @test MEM.StatsAPI.pvalue(pk) == pk.pvalue
    end

    @testset "TC-C05: Phillips-Ouliaris Ẑ_t exact formula, MA(1) size & scale invariance" begin
        # (1) Hand-recomputation verifying the T(nobs) factor in Ẑ_t (Phillips & Ouliaris 1990)
        #     on a series with strong MA(1) serial correlation so missing nobs causes > 0.5 error
        rng = Xoshiro(5005)
        eps0 = randn(rng, 181)
        y = cumsum(eps0[2:end] .- 0.4 .* eps0[1:end-1])
        x = cumsum(randn(rng, 180))
        bw = 4
        po = test_phillips_ouliaris(y, x; trend=:constant, kernel=:bartlett, bandwidth=bw)
        Z_det = hcat(ones(length(y)), x)
        u_hat = y - Z_det * (Z_det \ y)
        e_lag = u_hat[1:end-1]
        e_curr = u_hat[2:end]
        nobs_po = length(e_lag)
        Sll = dot(e_lag, e_lag)
        rho = dot(e_lag, e_curr) / Sll
        xi = e_curr .- rho .* e_lag
        s2 = dot(xi, xi) / nobs_po
        omega2 = lrvar(xi; kernel=:bartlett, bandwidth=bw, demean=false)
        lam = (omega2 - s2) / 2
        t_rho = (rho - 1.0) / sqrt(s2 / Sll)
        zt_hand = sqrt(s2 / omega2) * t_rho - nobs_po * lam / (sqrt(omega2) * sqrt(Sll))
        zt_buggy = sqrt(s2 / omega2) * t_rho - lam / (sqrt(omega2) * sqrt(Sll))
        za_hand = nobs_po * (rho - 1.0) - lam * nobs_po^2 / Sll
        @test po.statistic ≈ zt_hand atol=1e-10
        @test po.z_alpha ≈ za_hand atol=1e-10
        @test abs(po.statistic - zt_buggy) > 0.5

        # (2) MA(1) innovations: positive MA(1) (θ=+0.5, λ>0) maintains ~5% size (buggy
        #     missing-nobs crushed to ~0%), while negative MA(1) (θ=-0.4, λ<0) avoids the
        #     ~70-85% blowup of the missing-nobs bug (finite-sample PO size ~25-30%).
        rng = Xoshiro(50501)
        n_rej_pos = 0
        n_rej_neg = 0
        for _ in 1:80
            T_ma = 200
            eps = randn(rng, T_ma + 1)
            x_ma = cumsum(randn(rng, T_ma))
            y_pos = cumsum(eps[2:end] .+ 0.5 .* eps[1:end-1])
            y_neg = cumsum(eps[2:end] .- 0.4 .* eps[1:end-1])
            test_phillips_ouliaris(y_pos, x_ma; trend=:constant).pvalue < 0.05 && (n_rej_pos += 1)
            test_phillips_ouliaris(y_neg, x_ma; trend=:constant).pvalue < 0.05 && (n_rej_neg += 1)
        end
        @test 1 <= n_rej_pos <= 14
        @test n_rej_neg <= 32

        # (3) Strict scale invariance (0.01y, 100x)
        p_lo = test_phillips_ouliaris(0.01 .* y, 100.0 .* x; trend=:constant)
        p_hi = test_phillips_ouliaris(100.0 .* y, 0.01 .* x; trend=:constant)
        @test p_lo.statistic ≈ p_hi.statistic atol=1e-9
        @test p_lo.z_alpha ≈ p_hi.z_alpha atol=1e-9
    end

    @testset "TC-H06 & TC-H07: Hansen Lc & Park H(p,q) under strong I(1) endogeneity (ρ=0.85)" begin
        function _endog_coint(rng::AbstractRNG, T_obs::Int; rho_endog::Float64=0.85, brk::Bool=false)
            u = randn(rng, T_obs)
            w = randn(rng, T_obs)
            v = rho_endog .* u .+ sqrt(1.0 - rho_endog^2) .* w
            e = zeros(T_obs)
            e[1] = u[1]
            for t in 2:T_obs
                e[t] = 0.3 * e[t-1] + u[t]
            end
            x = cumsum(v)
            beta_t = brk ? vcat(fill(2.0, T_obs ÷ 2), fill(3.5, T_obs - T_obs ÷ 2)) : fill(2.0, T_obs)
            y = 1.0 .+ beta_t .* x .+ e
            return y, x
        end

        # (1) Null size calibration under strong endogeneity across :fmols, :ccr, :dols
        #     (previously Hansen Lc rejected ~90-100% and Park H rejected ~42%!)
        for meth in (:fmols, :ccr, :dols)
            rng = Xoshiro(meth === :fmols ? 60101 : meth === :ccr ? 60102 : 60103)
            rej_lc = 0
            rej_pk = 0
            for _ in 1:80
                ye, xe = _endog_coint(rng, 200; rho_endog=0.85, brk=false)
                m = estimate_cointreg(ye, xe; method=meth, trend=:const)
                test_hansen_instability(m).pvalue < 0.05 && (rej_lc += 1)
                test_park_added(m; q_add=2).pvalue < 0.05 && (rej_pk += 1)
            end
            @test 0 <= rej_lc <= 14
            @test 0 <= rej_pk <= 15
        end

        # (2) Power under slope break (Hansen Lc) and spurious I(1) (Park H)
        for meth in (:fmols, :ccr, :dols)
            rng = Xoshiro(meth === :fmols ? 60201 : meth === :ccr ? 60202 : 60203)
            pow_lc = 0
            pow_pk = 0
            for _ in 1:20
                yb, xb = _endog_coint(rng, 200; rho_endog=0.85, brk=true)
                mb = estimate_cointreg(yb, xb; method=meth, trend=:const)
                test_hansen_instability(mb).pvalue < 0.05 && (pow_lc += 1)

                ys = cumsum(randn(rng, 200))
                xs = cumsum(randn(rng, 200))
                ms = estimate_cointreg(ys, xs; method=meth, trend=:const)
                test_park_added(ms; q_add=2).pvalue < 0.05 && (pow_pk += 1)
            end
            @test pow_lc >= 15
            @test pow_pk >= 12
        end

        # (3) Park H(p,q) with trend=:none sets base_order = -1 (adds constant + t)
        yn, xn = coint_pair(60301, 200)
        m_none = estimate_cointreg(yn, xn; method=:fmols, trend=:none)
        pk_none = test_park_added(m_none; q_add=2)
        @test pk_none.base_order == -1
        @test pk_none.q_add == 2
        @test isfinite(pk_none.statistic) && 0.0 <= pk_none.pvalue <= 1.0
    end

    @testset "Input validation" begin
        y, x = coint_pair(1, 100)
        @test_throws DimensionMismatch test_engle_granger(y, x[1:50])
        @test_throws ArgumentError test_phillips_ouliaris(reshape(y, :, 1))  # <2 cols
        short = randn(Random.Xoshiro(92), 10)
        @test_throws ArgumentError test_engle_granger(short, randn(Random.Xoshiro(93), 10))  # too few obs
        @test_throws ArgumentError test_engle_granger(y, x; lags=:bogus)
        @test_throws ArgumentError test_engle_granger(y, x; max_lags=-1)
        @test test_engle_granger(y, x; lags=:hqic) isa EngleGrangerResult
        y_nan = copy(y); y_nan[7] = NaN
        @test_throws DataValidationError test_engle_granger(y_nan, x)
        @test_throws DataValidationError test_phillips_ouliaris(y_nan, x)
        mc = estimate_cointreg(y, x; method=:fmols, trend=:const)
        @test_throws ArgumentError test_park_added(mc; q_add=0)
    end

    @testset "W4 (C7, C8): Continuous PO/Hansen p-values & out-of-table clamp warnings" begin
        MEM = MacroEconometricModels
        # C7: Continuous _po_za_pvalue & _hansen_lc_pvalue (no 0.01 floor or 0.50 cap)
        po_cv = MEM.PO_ZA_CV[:constant][2]   # (cv1, cv5, cv10)
        @test 0.0 < MEM._po_za_pvalue(po_cv[1] - 5.0, :constant, 2) < 0.01
        @test MEM._po_za_pvalue(po_cv[1], :constant, 2) ≈ 0.01 atol=1e-12
        @test MEM._po_za_pvalue(po_cv[2], :constant, 2) ≈ 0.05 atol=1e-12
        @test MEM._po_za_pvalue(po_cv[3], :constant, 2) ≈ 0.10 atol=1e-12
        @test MEM._po_za_pvalue(0.0, :constant, 2) > 0.50

        hl_cv = MEM.HANSEN_LC_CV[:constant][1]  # (cv10, cv5, cv1)
        @test 0.0 < MEM._hansen_lc_pvalue(hl_cv[3] + 0.5, :constant, 1) < 0.01
        @test MEM._hansen_lc_pvalue(hl_cv[3], :constant, 1) ≈ 0.01 atol=1e-12
        @test MEM._hansen_lc_pvalue(hl_cv[2], :constant, 1) ≈ 0.05 atol=1e-12
        @test MEM._hansen_lc_pvalue(hl_cv[1], :constant, 1) ≈ 0.10 atol=1e-12
        @test MEM._hansen_lc_pvalue(0.0, :constant, 1) == 1.0
        @test MEM._hansen_lc_pvalue(0.02, :constant, 1) > 0.50

        # C8: Out-of-table N > 6 (EG/PO) and k > 5 (Hansen Lc) warn instead of silent clamping
        @test_logs (:warn, r"N=7") MEM._mackinnon_coint_pvalue(-4.0, :constant, 7)
        @test_logs (:warn, r"N=7") MEM._po_za_pvalue(-30.0, :constant, 7)
        @test_logs (:warn, r"k=6") MEM._hansen_lc_pvalue(0.5, :constant, 6)
    end

    @testset "EMP-149: exact cointegration zero-residual identity & scale-safe guard" begin
        rng = Xoshiro(14901)
        x_id = cumsum(randn(rng, 120))
        for tr in (:none, :constant, :trend)
            r_eg = test_engle_granger(copy(x_id), reshape(x_id, :, 1); trend=tr)
            @test r_eg.statistic == -Inf
            @test r_eg.pvalue == 0.0
            r_po = test_phillips_ouliaris(copy(x_id), reshape(x_id, :, 1); trend=tr)
            @test r_po.statistic == -Inf
            @test r_po.pvalue == 0.0
            @test r_po.z_alpha == -Inf
            @test r_po.z_alpha_pvalue == 0.0
        end
        r_eg_aff = test_engle_granger(2.0 .* x_id .+ 5.0, reshape(x_id, :, 1); trend=:constant)
        @test r_eg_aff.statistic == -Inf
        @test r_eg_aff.pvalue == 0.0

        # Tiny-scale independent random walks (1e-12) must NOT falsely trip zero-residual shortcut
        yi_s, xi_s = indep_pair(999, 200)
        r_small_eg = test_engle_granger(1e-12 .* yi_s, 1e-12 .* reshape(xi_s, :, 1); trend=:constant, lags=1)
        r_unit_eg = test_engle_granger(yi_s, reshape(xi_s, :, 1); trend=:constant, lags=1)
        @test isfinite(r_small_eg.statistic)
        @test r_small_eg.statistic ≈ r_unit_eg.statistic atol=1e-8
        @test r_small_eg.pvalue ≈ r_unit_eg.pvalue atol=1e-8
    end
end
