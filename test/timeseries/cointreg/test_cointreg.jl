# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-10 (#418): single-equation cointegrating regression — FMOLS / CCR / DOLS.

using Test
using MacroEconometricModels
using MacroEconometricModels: _cointreg_deter, _cointreg_lrv, _make_leadlag,
                              _dols_select_leadlag
using LinearAlgebra, Statistics, Random, DelimitedFiles
import StatsAPI as S

# =============================================================================
# Deterministic cointegrated DGP — byte-identical Julia code was used to write
# the CSVs fed to R's cointReg, so the hard-coded oracle constants below apply
# to exactly these series. y_t = 2 + 1.5·x_t + u_t, x_t a random walk.
#   endog=true : u_t = 0.4 u_{t-1} + e_t + 0.6 v_t (serial corr + endogeneity)
#   endog=false: u_t = e_t (strictly exogenous, u ⟂ v, i.i.d.)
# =============================================================================
function coint_dgp(; seed::Int=20260716, T::Int=200, endog::Bool=true)
    # The endogenous default is the R cointReg oracle; its exact (y,x) is pinned to
    # a committed fixture (test/gen_ev_fixtures.jl) because MersenneTwister is not
    # stable across Julia versions. The exogenous variant stays RNG-driven.
    if endog && seed == 20260716 && T == 200
        d = readdlm(joinpath(TEST_ROOT, "fixtures_data", "timeseries", "coint_dgp_endog.csv"), ',', Float64)
        return d[:, 1], d[:, 2]
    end
    rng = Xoshiro(seed)
    v = randn(rng, T)
    e = randn(rng, T)
    x = cumsum(v)
    u = zeros(T)
    if endog
        for t in 1:T
            ulag = t == 1 ? 0.0 : u[t-1]
            u[t] = 0.4 * ulag + e[t] + 0.6 * v[t]
        end
    else
        u .= e
    end
    y = 2.0 .+ 1.5 .* x .+ u
    return y, x
end

# -----------------------------------------------------------------------------
# NOTE ON THE BANDWIDTH CONVENTION (for the R oracle to match to machine tol):
# cointReg's Bartlett weight is 1 − j/bw (lags j = 1…ceil(bw)−1); this package's
# `lrcov`/`lrvar` use the Newey–West normalisation 1 − j/(bw+1) (lags j = 1…bw).
# They coincide when our `bandwidth = b` equals cointReg's `bandwidth = b+1`.
# The oracle therefore calls estimate_cointreg(...; bandwidth=3) against
# cointReg(..., bandwidth = 4).
# -----------------------------------------------------------------------------

@testset "Cointegrating Regression (FMOLS/CCR/DOLS)" begin
    y, x = coint_dgp(; endog=true)
    n = length(y)

    @testset "FMOLS — Phillips–Hansen vs R cointReg" begin
        # R (cointReg 0.2.0, Aschersleben & Wagner):
        #   d <- read.csv("coint_endog.csv", header=FALSE); y<-d[[1]]; x<-d[[2]]
        #   deter <- matrix(1, nrow=length(y), ncol=1)
        #   cointRegFM(x=x, y=y, deter=deter, kernel="ba", bandwidth=4, demeaning=FALSE)
        #   $theta   = (2.178624, 1.555044)   # (const, slope)
        #   $sd.theta= (0.11973959, 0.03897627)
        #   $omega.u.v = 2.844837
        m = estimate_cointreg(y, x; method=:fmols, trend=:const,
                              kernel=:bartlett, bandwidth=3)
        @test coef(m) ≈ [2.178624, 1.555044]      atol=1e-5
        @test S.stderror(m) ≈ [0.11973959, 0.03897627] atol=1e-6
        @test m.omega_uv ≈ 2.844837               atol=1e-5
        @test m.method === :fmols
        @test m.nobs == n
        @test length(m.residuals) == n
        @test m.fitted ≈ hcat(ones(n), x) * coef(m)
    end

    @testset "DOLS — Stock–Watson vs R cointReg" begin
        # R:  cointRegD(x=x, y=y, deter=deter, kernel="ba", bandwidth=4,
        #               n.lead=2, n.lag=2, demeaning=FALSE)
        #   $theta    = (2.206254, 1.531501)
        #   $sd.theta = (0.11106549, 0.03872308)
        m = estimate_cointreg(y, x; method=:dols, leads=2, lags=2,
                              kernel=:bartlett, bandwidth=3)
        @test coef(m) ≈ [2.206254, 1.531501]        atol=1e-5
        @test S.stderror(m) ≈ [0.11106549, 0.03872308] atol=1e-6
        @test m.leads == 2 && m.lags == 2

        # Automatic lead/lag selection uses common-sample scale-invariant IC (H-13):
        ma = estimate_cointreg(y, x; method=:dols, bandwidth=:andrews, ic=:aic)
        @test 0 <= ma.lags <= 4 && 0 <= ma.leads <= 4
        @test coef(ma)[2] ≈ 1.5 atol=0.15

        # H-13 (a): Auto lag/lead selection MUST be strictly invariant to rescaling y
        for ic_sym in (:aic, :bic)
            m_1 = estimate_cointreg(y, x; method=:dols, bandwidth=:andrews, ic=ic_sym)
            m_hi = estimate_cointreg(100.0 .* y, x; method=:dols, bandwidth=:andrews, ic=ic_sym)
            m_lo = estimate_cointreg(0.01 .* y, x; method=:dols, bandwidth=:andrews, ic=ic_sym)
            @test (m_hi.lags, m_hi.leads) == (m_1.lags, m_1.leads)
            @test (m_lo.lags, m_lo.leads) == (m_1.lags, m_1.leads)
            @test coef(m_hi) ≈ 100.0 .* coef(m_1) rtol=1e-10
            @test coef(m_lo) ≈ 0.01 .* coef(m_1) rtol=1e-10
        end

        # L-08: dof_residual accounts for trimmed observations and lead/lag regressors
        @test S.dof_residual(m) == (n - 1 - 2 - 2) - (1 + 1 + 1 * (1 + 2 + 2))
    end

    @testset "H-13 (b): DOLS(0,0) includes contemporaneous Δx_t (not raw levels OLS)" begin
        m0 = estimate_cointreg(y, x; method=:dols, leads=0, lags=0, bandwidth=3)
        Xfull0 = hcat(ones(n - 1), x[2:n], diff(x))
        b_aug = (Xfull0 \ y[2:n])[1:2]
        b_ols = hcat(ones(n), x) \ y
        @test coef(m0) ≈ b_aug atol=1e-10
        @test !isapprox(coef(m0)[2], b_ols[2]; atol=1e-4)
        @test S.dof_residual(m0) == (n - 1) - 3
        # Contemporaneous endogeneity bias reduction on purely contemporaneous u_t = e_t + 0.8 Δx_t
        bo_sum = 0.0; bd0_sum = 0.0
        for s in 1:20
            rng = Xoshiro(202630 + s)
            v = randn(rng, 250); e = randn(rng, 250)
            xs = cumsum(v); ys = 2.0 .+ 1.5 .* xs .+ (e .+ 0.8 .* v)
            bo_sum += abs((hcat(ones(250), xs) \ ys)[2] - 1.5)
            bd0_sum += abs(coef(estimate_cointreg(ys, xs; method=:dols, leads=0, lags=0, bandwidth=3))[2] - 1.5)
        end
        @test bd0_sum < 0.7 * bo_sum
    end

    @testset "PROPERTY: FMOLS/CCR ≈ OLS under strict exogeneity" begin
        ye, xe = coint_dgp(; endog=false)
        ne = length(ye)
        b_ols = hcat(ones(ne), xe) \ ye
        # R oracle (informational): cointRegFM(..., bandwidth="and") on coint_exog.csv
        #   $theta = (2.104670, 1.527412); OLS = (2.108115, 1.530036).
        mf = estimate_cointreg(ye, xe; method=:fmols, bandwidth=:andrews)
        @test coef(mf) ≈ b_ols atol=2e-2       # no endogeneity/serial corr ⇒ FMOLS ≈ OLS
        mc = estimate_cointreg(ye, xe; method=:ccr, bandwidth=:andrews)
        @test coef(mc) ≈ b_ols atol=2e-2
    end

    @testset "PROPERTY: CCR ≈ FMOLS (asymptotically equivalent)" begin
        mf = estimate_cointreg(y, x; method=:fmols, bandwidth=3)
        mc = estimate_cointreg(y, x; method=:ccr, bandwidth=3)
        @test coef(mc) ≈ coef(mf) rtol=5e-2
        @test mc.omega_uv ≈ mf.omega_uv atol=1e-8   # same LRV pieces feed both
    end

    @testset "Deterministics: none / const / linear" begin
        mn = estimate_cointreg(y, x; method=:fmols, trend=:none, bandwidth=3)
        @test length(coef(mn)) == 1
        @test mn.varnames == ["x"]
        mc = estimate_cointreg(y, x; method=:fmols, trend=:const, bandwidth=3)
        @test mc.varnames == ["const", "x"]
        ml = estimate_cointreg(y, x; method=:fmols, trend=:linear, bandwidth=3)
        @test length(coef(ml)) == 3
        @test ml.varnames == ["const", "trend", "x"]
        # deterministic-block builder
        D, names = _cointreg_deter(10, :linear, Float64)
        @test size(D) == (10, 2)
        @test D[:, 1] == ones(10)
        @test D[:, 2] == collect(1.0:10.0)
        @test names == ["const", "trend"]
    end

    @testset "Stored long-run covariance pieces (EV-11/EV-22 layout)" begin
        m = estimate_cointreg(y, x; method=:fmols, bandwidth=3)
        # stacked (u, Δx): 2×2 here; Ω symmetric PSD; Ω = Λ + Λ' − Γ₀ (non-prewhitened).
        @test size(m.Omega) == (2, 2)
        @test size(m.Lambda) == (2, 2)
        @test size(m.Sigma) == (2, 2)
        @test m.Omega ≈ m.Omega'                    atol=1e-10
        @test m.Omega ≈ m.Lambda + m.Lambda' - m.Sigma atol=1e-8
        @test isposdef(m.Omega + 1e-8I)
        # conditional LR variance identity
        Ωuu = m.Omega[1, 1]; Ωuv = m.Omega[1, 2]; Ωvv = m.Omega[2, 2]
        @test m.omega_uv ≈ Ωuu - Ωuv^2 / Ωvv        atol=1e-8
    end

    @testset "DOLS robust (HAC) standard errors & M-14 (:qs alias, bandwidth=0 HC0)" begin
        m = estimate_cointreg(y, x; method=:dols, leads=2, lags=2,
                              bandwidth=3, dols_se=:robust)
        @test all(S.stderror(m) .> 0)
        @test length(coef(m)) == 2
        # coefficients are unchanged by the SE option
        ml = estimate_cointreg(y, x; method=:dols, leads=2, lags=2,
                               bandwidth=3, dols_se=:lrv)
        @test coef(m) ≈ coef(ml) atol=1e-12
        # M-14: :qs alias MUST match :quadratic_spectral identically
        m_qs = estimate_cointreg(y, x; method=:dols, leads=1, lags=1,
                                 bandwidth=3, kernel=:qs, dols_se=:robust)
        m_qsf = estimate_cointreg(y, x; method=:dols, leads=1, lags=1,
                                  bandwidth=3, kernel=:quadratic_spectral, dols_se=:robust)
        @test S.stderror(m_qs) ≈ S.stderror(m_qsf) atol=1e-12
        # M-14: explicit bandwidth=0 produces HC0 sandwich (NOT Andrews auto-bandwidth!)
        m_bw0 = estimate_cointreg(y, x; method=:dols, leads=1, lags=1,
                                  bandwidth=0, dols_se=:robust)
        m_and = estimate_cointreg(y, x; method=:dols, leads=1, lags=1,
                                  bandwidth=:andrews, dols_se=:robust)
        @test !isapprox(S.stderror(m_bw0)[2], S.stderror(m_and)[2]; rtol=1e-3)
        Xfull1, yt1 = MacroEconometricModels._dols_design(y, hcat(ones(n), x), reshape(diff(x), :, 1), 1, 1)
        XtXinv1 = inv(Xfull1' * Xfull1)
        u1 = yt1 .- Xfull1 * (XtXinv1 * (Xfull1' * yt1))
        G1 = Xfull1 .* u1
        V_hc0 = (XtXinv1 * (G1' * G1) * XtXinv1)[1:2, 1:2]
        @test S.vcov(m_bw0) ≈ V_hc0 rtol=1e-10
    end

    @testset "Multi-regressor system" begin
        # Pinned to a committed fixture (test/gen_ev_fixtures.jl): the slope-recovery
        # assertion (atol 0.05) is seed-specific and MersenneTwister is not stable
        # across Julia versions. Equivalent to MersenneTwister(11), Tn=220 with
        # x1,x2 random walks and an AR(1) error uu.
        dmr = readdlm(joinpath(TEST_ROOT, "fixtures_data", "timeseries", "cointreg_multireg.csv"), ',', Float64)
        Tn = size(dmr, 1)
        x1 = dmr[:, 1]; x2 = dmr[:, 2]; uu = dmr[:, 3]
        yy = 1.0 .+ 0.8 .* x1 .- 0.5 .* x2 .+ uu
        X = hcat(x1, x2)
        for meth in (:fmols, :ccr, :dols)
            m = estimate_cointreg(yy, X; method=meth, bandwidth=3)
            @test length(coef(m)) == 3               # const + 2 slopes
            @test m.varnames == ["const", "x1", "x2"]
            # slope block recovers the true cointegrating vector (the intercept on
            # I(1) regressors converges more slowly, so it is not pinned here)
            @test coef(m)[2:3] ≈ [0.8, -0.5] atol=0.05
            # T159: kept — slope ≈ above is the pin (intercept converges slowly, stated); this covers it.
            @test all(isfinite, coef(m))
            @test size(m.Omega) == (3, 3)
        end
    end

    @testset "StatsAPI accessors + display" begin
        m = estimate_cointreg(y, x; method=:fmols, bandwidth=3)
        @test S.nobs(m) == n
        @test S.dof(m) == 2
        @test S.dof_residual(m) == n - 2
        @test S.coefnames(m) == ["const", "x"]
        @test length(S.residuals(m)) == n
        @test S.predict(m) ≈ S.fitted(m)
        ci = S.confint(m; level=0.95)
        @test size(ci) == (2, 2)
        @test all(ci[:, 1] .< coef(m) .< ci[:, 2])
        # report / refs render without error
        buf = IOBuffer(); show(buf, m)
        s = String(take!(buf))
        @test occursin("Cointegrating Regression", s)
        @test occursin("FMOLS", s)
        rbuf = IOBuffer(); refs(rbuf, m)
        @test occursin("Phillips", String(take!(rbuf)))
    end

    @testset "Input validation" begin
        @test_throws ArgumentError estimate_cointreg(y, x; method=:bogus)
        @test_throws ArgumentError estimate_cointreg(y, x; trend=:quadratic)
        @test_throws ArgumentError estimate_cointreg(y, x; method=:dols, ic=:hqic)
        @test_throws ArgumentError estimate_cointreg(y, x; method=:dols, dols_se=:bogus)
        @test_throws DimensionMismatch estimate_cointreg(y, x[1:end-1])
        @test_throws ArgumentError estimate_cointreg(y[1:4], x[1:4])
    end

    # ---------------------------------------------------------------------
    # DGP-04 (#793) power arms on the shared endogenous simulator.
    # The R-oracle testsets above are untouched; these assert the estimators'
    # purpose (bias reduction), SE honesty, trend handling and the spurious
    # boundary on data with known truth.
    # ---------------------------------------------------------------------
    @testset "POWER: FMOLS/DOLS/CCR cut OLS bias on the endogenous DGP" begin
        # 20-seed MC means at T = 500, endog_rho = 0.9 (strong endogeneity so
        # OLS bias is the visible target; probed FMOLS ratio 0.21, bound 0.5).
        scope = let bo = 0.0, bf = 0.0, bd = 0.0, bc = 0.0
            for seed in 1:20
                d = dgp_cointreg(Xoshiro(seed); beta=[1.5], T=500,
                                 endog_rho=0.9)
                xx = d.X[:, 1]
                bo += abs((hcat(ones(500), xx) \ d.y)[2] - 1.5)
                bf += abs(coef(estimate_cointreg(d.y, xx; method=:fmols,
                                                 bandwidth=3))[2] - 1.5)
                bd += abs(coef(estimate_cointreg(d.y, xx; method=:dols, leads=2,
                                                 lags=2, bandwidth=3))[2] - 1.5)
                bc += abs(coef(estimate_cointreg(d.y, xx; method=:ccr,
                                                 bandwidth=3))[2] - 1.5)
            end
            (bf / bo, bd / bo, bc / bo)
        end
        @test scope[1] < 0.5   # FMOLS
        @test scope[2] < 0.5   # DOLS
        @test scope[3] < 0.5   # CCR
    end

    @testset "POWER: robust vs LRV SEs differ; both track MC dispersion" begin
        d = dgp_cointreg(Xoshiro(7); beta=[1.5], T=500, endog_rho=0.9)
        xx = d.X[:, 1]
        mr = estimate_cointreg(d.y, xx; method=:dols, leads=2, lags=2,
                               bandwidth=3, dols_se=:robust)
        ml = estimate_cointreg(d.y, xx; method=:dols, leads=2, lags=2,
                               bandwidth=3, dols_se=:lrv)
        # A :robust branch returning the :lrv numbers is invisible to a `> 0`
        # check — the two computations must differ.
        @test S.stderror(mr)[2] != S.stderror(ml)[2]
        # ... and both must be honest about sampling noise: within rtol 0.5 of
        # the 20-seed MC dispersion of the FMOLS slope (probed 1.05-1.06x).
        slopes = Float64[]
        for seed in 1:20
            dd = dgp_cointreg(Xoshiro(seed); beta=[1.5], T=500,
                              endog_rho=0.9)
            push!(slopes, coef(estimate_cointreg(dd.y, dd.X[:, 1]; method=:fmols,
                                                 bandwidth=3))[2])
        end
        disp = std(slopes)
        @test S.stderror(mr)[2] ≈ disp rtol=0.5
        @test S.stderror(ml)[2] ≈ disp rtol=0.5
    end

    @testset "Trend coefficient on trendless vs trended DGP" begin
        d = dgp_cointreg(Xoshiro(7); beta=[1.5], T=300)
        xx = d.X[:, 1]
        ml = estimate_cointreg(d.y, xx; method=:fmols, trend=:linear, bandwidth=3)
        @test abs(coef(ml)[2]) < 0.05   # no trend in the DGP (probed ≤ 0.004)
        t = collect(1.0:300)
        y2 = d.y .+ 0.5 .* t
        ml2 = estimate_cointreg(y2, xx; method=:fmols, trend=:linear, bandwidth=3)
        @test coef(ml2)[2] ≈ 0.5 atol=0.05   # planted trend recovered
    end

    @testset "Spurious boundary: residual ADF usually does not reject" begin
        # Independent RWs (no cointegration): the residual unit-root test must
        # mostly fail to reject, while on the cointegrated DGP it rejects.
        # Probed 8/10 and 10/10 over seeds 201:210 — bounds keep a margin.
        n_spurious, n_coint = let ns = 0, nc = 0
            for seed in 201:210
                ds = dgp_cointreg(Xoshiro(seed); beta=[1.5], T=500,
                                  spurious=true)
                ms = estimate_cointreg(ds.y, ds.X[:, 1]; method=:fmols, bandwidth=3)
                test_adf(residuals(ms)).pvalue > 0.05 && (ns += 1)
                dc = dgp_cointreg(Xoshiro(seed); beta=[1.5], T=500)
                mc = estimate_cointreg(dc.y, dc.X[:, 1]; method=:fmols, bandwidth=3)
                test_adf(residuals(mc)).pvalue < 0.05 && (nc += 1)
            end
            (ns, nc)
        end
        @test n_spurious >= 7
        @test n_coint >= 8
    end

    @testset "Wave 4B G6/G8 & F5: FMOLS/CCR df guard (n - 1 > d + k) & _validate_data" begin
        rng = Xoshiro(20418)
        # n = 6, k = 4, trend = :const (d = 1) => n - 1 = 5 <= d + k = 5 -> ArgumentError
        y_u = randn(rng, 6)
        X_u = randn(rng, 6, 4)
        @test_throws ArgumentError estimate_cointreg(y_u, X_u; method=:fmols, trend=:const)
        @test_throws ArgumentError estimate_cointreg(y_u, X_u; method=:ccr, trend=:const)

        y_ok = randn(rng, 40)
        x_ok = cumsum(randn(rng, 40))
        y_nan = copy(y_ok); y_nan[5] = NaN
        x_inf = copy(x_ok); x_inf[5] = Inf
        @test_throws DataValidationError estimate_cointreg(y_nan, x_ok; method=:fmols)
        @test_throws DataValidationError estimate_cointreg(y_ok, x_inf; method=:ccr)
        @test_throws DataValidationError estimate_cointreg(y_nan, x_ok; method=:dols)
    end
end
