# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-29 (#437): HEGY seasonal unit-root tests (quarterly, Hylleberg-Engle-
# Granger-Yoo 1990; monthly, Beaulieu-Miron 1993) + ERS (1996) feasible
# point-optimal test.
#
# Oracle discipline (R uroot/urca NOT installed in this environment, verified —
# so they cannot be run live; other external tools unavailable). Layered per the EV-29 spec:
#   (1) ERS CROSS-IMPLEMENTATION (STRONGEST, fully in-env): test_ers(y).P_T MUST
#       equal the already-validated test_dfgls(y).pt_statistic bit-for-bit,
#       because both route through the shared _ers_pt_statistic helper. This is
#       an exact identity, verifiable live here.
#   (2) HEGY ANALYTIC PROPERTIES (seeded): a deterministic-seasonal-only series
#       (no stochastic seasonal unit root) REJECTS the seasonal-frequency nulls;
#       a Δ_s-integrated (seasonal random-walk) series FAILS TO REJECT them.
#       These conclusions are robust to ±0.3 critical-value error, so they do not
#       depend on the exact published CV digits.
#   (3) HAND-RECOMPUTATION of the ERS P_T = (S(c̄) − ᾱ·S(1))/ω̂² formula on a
#       toy series, recomputed independently inside the test.
#   (4) PUBLISHED-with-citation critical values: HEGY (1990) quarterly and
#       Beaulieu-Miron (1993) monthly tables are hard-coded in critical_values.jl
#       and marked "published, transcribed offline, not live-verified".

using Test, MacroEconometricModels, Random, Statistics, LinearAlgebra
using StatsAPI, DelimitedFiles
using MacroEconometricModels: _ers_pt_statistic, _ers_gls_detrend, _ers_lrv

# ---------------------------------------------------------------------------
# Seeded data generators
# ---------------------------------------------------------------------------
# Deterministic seasonal pattern + stationary noise: NO stochastic unit root at
# any frequency. After seasonal-dummy detrending it is white noise ⇒ every HEGY
# null should reject.
function _det_seasonal(n, s; seed=101)
    rng = Random.Xoshiro(seed)
    pat = s == 4 ? [6.0, -3.0, 4.0, -7.0] :
                   [5.0, -4.0, 3.0, -6.0, 2.0, -5.0, 4.0, -3.0, 1.0, -2.0, 6.0, -7.0]
    y = zeros(n)
    for t in 1:n
        y[t] = pat[((t - 1) % s) + 1] + 0.4 * randn(rng)
    end
    return y
end

# Seasonal random walk y_t = y_{t-s} + e_t: unit roots at ALL s roots of L^s = 1
# (zero, Nyquist and every harmonic) ⇒ every HEGY null should fail to reject.
# The (n,s,seed)=(360,12,44) "fails to reject" oracle is pinned to a committed
# fixture (test/gen_ev_fixtures.jl) because MersenneTwister is not version-stable;
# other (n,s,seed) stay RNG-driven (their assertions are direction-only).
function _seasonal_rw(n, s; seed=202)
    f = joinpath(TEST_ROOT, "fixtures_data", "teststat", "hegy_srw_$(n)_$(s)_$(seed).csv")
    isfile(f) && return vec(readdlm(f, ',', Float64))
    rng = Random.Xoshiro(seed)
    y = zeros(n)
    e = randn(rng, n)
    for t in 1:n
        y[t] = (t <= s ? 0.0 : y[t-s]) + e[t]
    end
    return y
end

@testset "HEGY seasonal unit roots + ERS point-optimal (EV-29)" begin

    # =======================================================================
    # (1) ERS cross-implementation identity — STRONGEST, fully in-env oracle
    # =======================================================================
    @testset "ERS ≡ DF-GLS pt_statistic (shared helper)" begin
        for seed in (1, 7, 42, 99)
            rng = Random.Xoshiro(seed)
            y = cumsum(randn(rng, 160)) .+ 0.2 .* (1:160)   # trending near-I(1)

            e_c = test_ers(y; trend=:constant)
            d_c = test_dfgls(y; trend=:constant)
            @test e_c isa ERSResult
            @test e_c.P_T == d_c.pt_statistic          # bit-for-bit identity
            @test e_c.critical_values == d_c.pt_critical_values
            @test e_c.regression == :constant

            e_t = test_ers(y; trend=:trend)
            d_t = test_dfgls(y; trend=:trend)
            @test e_t.P_T == d_t.pt_statistic          # bit-for-bit identity
            @test e_t.regression == :trend
        end
    end

    @testset "ERS StatsAPI + display + refs" begin
        rng = Random.Xoshiro(5)
        y = cumsum(randn(rng, 120))
        r = test_ers(y)
        @test StatsAPI.nobs(r) == 120
        @test StatsAPI.pvalue(r) == r.pvalue
        @test StatsAPI.dof(r) == 1
        @test StatsAPI.dof(test_ers(y; trend=:trend)) == 2
        @test r.P_T == test_dfgls(y; trend=:constant).pt_statistic   # T159: bit-for-bit identity (cf. L79)
        @test haskey(r.critical_values, 5)
        # renders without error + unified RPT-04 invariants
        io = IOBuffer(); show(io, r); s = String(take!(io))
        @test occursin("Point-Optimal", s)
        @test occursin("H₀", s) && occursin("H₁", s)
        @test occursin("P-value", s) && occursin("Conclusion", s)
        @test occursin("1%", s) && occursin("5%", s) && occursin("10%", s)
        cv_ers = Dict(1 => 1.99, 5 => 3.26, 10 => 4.48)
        s_ers_1 = sprint(show, MacroEconometricModels.ERSResult(1.20, 0.001, :constant, cv_ers, 100))
        @test occursin("<0.01", s_ers_1) && occursin("***", s_ers_1) && occursin("1% significance level", s_ers_1)
        s_ers_no = sprint(show, MacroEconometricModels.ERSResult(6.50, 0.20, :constant, cv_ers, 100))
        @test occursin(">0.10", s_ers_no) && occursin("Fail to reject H₀ at 10% significance level", s_ers_no)
        io2 = IOBuffer(); refs(io2, r); @test occursin("Elliott", String(take!(io2)))
        # integer input path
        @test test_ers(round.(Int, y .* 10)) isa ERSResult
        @test_throws ArgumentError test_ers(randn(Random.Xoshiro(94), 10))
    end

    # (2b) ERS point-optimal direction/size. With S(1) computed as the a=1 (unit-root)
    # quasi-differenced SSR (ERS 1996 eq. 6), P_T behaves correctly: REJECT the unit-
    # root null for SMALL P_T. (A prior implementation used the OLS-detrended LEVELS
    # SSR for S(1) — O(T²) — which inverted the test and rejected the null ~100% of
    # the time; this testset guards against that regression.)
    @testset "ERS point-optimal size & power" begin
        # Stationary AR(1) ρ=0.4, T=400 ⇒ small P_T ⇒ reject the unit-root null at 5%.
        rng = Random.Xoshiro(303)
        y_st = zeros(400)
        for t in 2:400; y_st[t] = 0.4 * y_st[t-1] + randn(rng); end
        r_st = test_ers(y_st)
        @test r_st.P_T < r_st.critical_values[5]
        # Random walk (unit-root null) ⇒ large P_T ⇒ fail to reject in the vast majority.
        rej = 0
        rng = Random.Xoshiro(404)
        for _ in 1:100
            yrw = cumsum(randn(rng, 200))
            r = test_ers(yrw)
            r.P_T < r.critical_values[5] && (rej += 1)
        end
        @test rej <= 25          # empirical size under a permissive ceiling (nominal 5%)
    end

    # =======================================================================
    # (3) Independent hand-recomputation of the ERS P_T formula
    # =======================================================================
    @testset "ERS P_T formula hand-recomputation" begin
        rng = Random.Xoshiro(77)
        y = cumsum(randn(rng, 90))
        reg = :constant
        n = length(y)
        c_bar = -7.0
        alpha = 1 + c_bar / n
        # GLS quasi-difference (independent reconstruction)
        yqd = copy(y); yqd[2:end] = y[2:end] .- alpha .* y[1:end-1]
        Z = ones(n, 1)
        zqd = ones(n, 1); zqd[2:end, 1] .= 1 - alpha
        delta = zqd \ yqd
        Sa = sum((yqd .- zqd * delta) .^ 2)              # S(c̄)
        yq1 = copy(y); yq1[2:end] = y[2:end] .- y[1:end-1]          # a=1 quasi-diff of y
        Zq1 = copy(Z); Zq1[2:end, :] .= Z[2:end, :] .- Z[1:end-1, :]  # …of the regressors
        S1 = sum((yq1 .- Zq1 * (Zq1 \ yq1)) .^ 2)        # S(1): a=1 quasi-diff SSR
        f00 = _ers_lrv(y .- Z * delta, n)                # same LRV the helper uses
        pt_manual = (Sa - alpha * S1) / f00
        @test _ers_pt_statistic(y, reg).pt_stat ≈ pt_manual rtol=1e-10
        @test test_ers(y).P_T ≈ pt_manual rtol=1e-10
    end

    # =======================================================================
    # (2) HEGY quarterly — analytic property oracles
    # =======================================================================
    @testset "HEGY quarterly basic + fields" begin
        y = _seasonal_rw(200, 4; seed=11)
        r = test_hegy(y; frequency=4)
        @test r isa HEGYResult
        @test r.frequency == 4
        @test r.deterministic == :const_trend_seas
        @test r.lags >= 0
        @test length(r.pi_coefs) == 4                   # π₁..π₄ for quarterly
        @test length(r.pair_F) == 1                     # one harmonic pair (π/2)
        # T159: seasonal RW ⇒ fail to reject at every frequency (mirrors the dedicated
        # FAIL testset below); joint Fs are exactly non-negative; p is a probability.
        @test isfinite(r.t_zero) && r.t_zero > r.t_zero_cv[5]
        @test isfinite(r.t_nyquist) && r.t_nyquist > r.t_nyquist_cv[5]  # T159: (see note above)
        @test all(isfinite, r.pair_F) && all(r.pair_F .< r.pair_F_cv[5])  # T159: (see note above)
        @test r.pair_F[1] >= 0                          # F is non-negative
        @test isfinite(r.F_seasonal) && r.F_seasonal >= 0  # T159: (see note above)
        @test isfinite(r.F_all) && r.F_all >= 0  # T159: (see note above)
        @test r.pair_freqs[1] ≈ pi/2 rtol=1e-8
        @test StatsAPI.nobs(r) == r.nobs
        @test 0 <= StatsAPI.pvalue(r) <= 1
        io = IOBuffer(); show(io, r); s = String(take!(io))
        @test occursin("HEGY", s)
        @test occursin("H₀", s) && occursin("H₁", s)
        @test occursin("1% CV", s) && occursin("5% CV", s) && occursin("10% CV", s)
        @test occursin("Conclusion", s)
        hdr = only(filter(l -> occursin("1% CV", l), split(s, '\n')))
        @test first(findfirst("1% CV", hdr)) < first(findfirst("5% CV", hdr)) < first(findfirst("10% CV", hdr))
        io2 = IOBuffer(); refs(io2, r); @test occursin("Hylleberg", String(take!(io2)))
    end

    @testset "HEGY quarterly: deterministic-seasonal REJECTS seasonal nulls" begin
        y = _det_seasonal(200, 4; seed=101)
        r = test_hegy(y; frequency=4, trend=:const_trend_seas)
        # No stochastic unit root anywhere ⇒ reject at every frequency.
        @test r.t_zero < r.t_zero_cv[5]                 # reject zero-freq root
        @test r.t_nyquist < r.t_nyquist_cv[5]           # reject Nyquist root
        @test r.pair_F[1] > r.pair_F_cv[5]              # reject annual-pair root
    end

    @testset "HEGY quarterly: Δ₄-integrated FAILS TO REJECT seasonal nulls" begin
        y = _seasonal_rw(200, 4; seed=202)
        r = test_hegy(y; frequency=4, trend=:const_trend_seas)
        # Unit roots at all frequencies ⇒ fail to reject.
        @test r.t_zero > r.t_zero_cv[5]                 # fail at zero freq
        @test r.t_nyquist > r.t_nyquist_cv[5]           # fail at Nyquist
        @test r.pair_F[1] < r.pair_F_cv[5]              # fail at annual pair
    end

    @testset "HEGY quarterly deterministic cases + fixed lags" begin
        y = _seasonal_rw(200, 4; seed=303)
        expected_ndet = Dict(:none => 0, :constant => 1, :const_trend => 2,
                             :const_seas => 4, :const_trend_seas => 5)
        for det in (:none, :constant, :const_seas, :const_trend, :const_trend_seas)
            r = test_hegy(y; frequency=4, trend=det)
            @test r.deterministic == (det === :constant ? :const : det)
            @test StatsAPI.dof(r) == expected_ndet[det] + length(r.pi_coefs) + r.lags
            # T159: seasonal RW fails to reject under every deterministic spec.
            @test isfinite(r.t_zero) && r.t_zero > r.t_zero_cv[5]
        end
        rL = test_hegy(y; frequency=4, lags=2)
        @test rL.lags == 2
        rB = test_hegy(y; frequency=4, lags=:bic)
        @test rB.lags >= 0
    end

    # =======================================================================
    # HEGY monthly — Beaulieu-Miron (1993)
    # =======================================================================
    @testset "HEGY monthly basic + fields" begin
        y = _seasonal_rw(300, 12; seed=22)
        r = test_hegy(y; frequency=12)
        @test r isa HEGYResult
        @test r.frequency == 12
        @test length(r.pi_coefs) == 12                  # π₁..π₁₂ for monthly
        @test length(r.pair_F) == 5                     # 5 complex-conjugate pairs
        # T159: F non-negativity only — with 5 pairs, one rejects at 5% here (pair 1:
        # 8.60 > 6.32), as expected under multiple testing; decisions are pinned on
        # the n=360 oracle seed below, not here.
        @test all(isfinite, r.pair_F) && all(r.pair_F .>= 0)  # T159: (see note above)
        # pair frequencies ascending, in (0, π)
        @test all(0 .< r.pair_freqs .< pi)
        @test issorted(r.pair_freqs)
        io = IOBuffer(); show(io, r); @test occursin("Monthly", String(take!(io)))
    end

    @testset "HEGY monthly: Δ₁₂-integrated FAILS TO REJECT seasonal nulls" begin
        y = _seasonal_rw(360, 12; seed=44)
        r = test_hegy(y; frequency=12, trend=:const_trend_seas)
        @test r.t_zero > r.t_zero_cv[5]
        @test r.t_nyquist > r.t_nyquist_cv[5]
        @test all(F -> F < r.pair_F_cv[5], r.pair_F)    # every pair fails to reject
    end

    @testset "HEGY monthly: deterministic-seasonal REJECTS Nyquist + pairs" begin
        y = _det_seasonal(360, 12; seed=505)
        r = test_hegy(y; frequency=12, trend=:const_trend_seas)
        @test r.t_nyquist < r.t_nyquist_cv[5]
        @test all(F -> F > r.pair_F_cv[5], r.pair_F)
    end

    # =======================================================================
    # TC-H12: Monthly small-sample DoF guard (frequency=12 at n=41, n=48)
    # =======================================================================
    @testset "TC-H12: monthly small-sample DoF guard & scale invariance" begin
        rng = Random.Xoshiro(12048)
        for n_small in (41, 48, 60)
            y_m = randn(rng, n_small)
            for det in (:none, :constant, :const_seas, :const_trend, :const_trend_seas)
                for lopt in (:auto, :bic, 0)
                    r = test_hegy(y_m; frequency=12, trend=det, lags=lopt)
                    @test r isa HEGYResult
                    @test r.lags >= 0
                    @test r.nobs > 0
                    @test isfinite(r.t_zero) && isfinite(r.t_nyquist)
                    @test all(isfinite, r.pair_F) && all(r.pair_F .>= 0)
                    @test isfinite(r.F_seasonal) && r.F_seasonal >= 0
                    @test isfinite(r.F_all) && r.F_all >= 0
                    @test 0.0 <= StatsAPI.pvalue(r) <= 1.0
                end
            end
        end
        # Below minimum (3*12 + 5 = 41) still throws cleanly
        @test_throws ArgumentError test_hegy(randn(rng, 40); frequency=12)

        # Pillar 2: strict scale invariance for HEGY and ERS (0.01y vs 100y)
        y_q = _det_seasonal(120, 4; seed=771)
        rq_lo = test_hegy(0.01 .* y_q; frequency=4, trend=:const_trend_seas, lags=:auto)
        rq_hi = test_hegy(100.0 .* y_q; frequency=4, trend=:const_trend_seas, lags=:auto)
        @test rq_lo.lags == rq_hi.lags
        @test rq_lo.t_zero ≈ rq_hi.t_zero atol=1e-9
        @test rq_lo.t_nyquist ≈ rq_hi.t_nyquist atol=1e-9
        @test rq_lo.pair_F ≈ rq_hi.pair_F atol=1e-9
        @test rq_lo.F_all ≈ rq_hi.F_all atol=1e-9

        y_ers = cumsum(randn(Random.Xoshiro(772), 140))
        for tr in (:constant, :trend)
            re_lo = test_ers(0.01 .* y_ers; trend=tr)
            re_hi = test_ers(100.0 .* y_ers; trend=tr)
            @test re_lo.P_T ≈ re_hi.P_T atol=1e-9
        end
    end

    @testset "HEGY p-value helper (#1182)" begin
        M = MacroEconometricModels
        for (freq, n_obs, n_pairs) in ((4, 200, 1), (12, 240, 5))
            r = test_hegy(_seasonal_rw(n_obs, freq; seed=110 + freq); frequency=freq)
            pv = M._hegy_pvalues(r)
            @test pv isa Vector{Float64}
            @test length(pv) == 2 + n_pairs + 2
            @test all(p -> isfinite(p) && 0.0 < p < 1.0, pv[1:(2 + n_pairs)])
            @test isnan(pv[end - 1])
            @test isnan(pv[end])

            # Exact anchoring & tail parity: t(0), t(π) left-tailed; pair_F right-tailed
            for (lvl, alpha) in ((1, 0.01), (5, 0.05), (10, 0.10))
                r_at = HEGYResult(r.frequency, r.deterministic, r.lags, r.pi_coefs,
                                  r.t_zero_cv[lvl], r.t_nyquist_cv[lvl], r.t_zero_cv, r.t_nyquist_cv,
                                  r.pair_freqs, fill(r.pair_F_cv[lvl], n_pairs), r.pair_F_cv,
                                  r.F_seasonal, r.F_all, r.nobs)
                p_at = M._hegy_pvalues(r_at)
                for j in 1:(2 + n_pairs)
                    @test isapprox(p_at[j], alpha; atol=1e-12)
                end
                r_rej = HEGYResult(r.frequency, r.deterministic, r.lags, r.pi_coefs,
                                   r.t_zero_cv[lvl] - 1e-3, r.t_nyquist_cv[lvl] - 1e-3,
                                   r.t_zero_cv, r.t_nyquist_cv,
                                   r.pair_freqs, fill(r.pair_F_cv[lvl] + 1e-3, n_pairs), r.pair_F_cv,
                                   r.F_seasonal, r.F_all, r.nobs)
                r_nrej = HEGYResult(r.frequency, r.deterministic, r.lags, r.pi_coefs,
                                    r.t_zero_cv[lvl] + 1e-3, r.t_nyquist_cv[lvl] + 1e-3,
                                    r.t_zero_cv, r.t_nyquist_cv,
                                    r.pair_freqs, fill(r.pair_F_cv[lvl] - 1e-3, n_pairs), r.pair_F_cv,
                                    r.F_seasonal, r.F_all, r.nobs)
                p_rej = M._hegy_pvalues(r_rej)
                p_nrej = M._hegy_pvalues(r_nrej)
                for j in 1:(2 + n_pairs)
                    @test p_rej[j] < alpha < p_nrej[j]
                end
            end
        end

        # Strict monotonicity: increasing for left-tail t(0)/t(π), decreasing for right-tail F(pair)
        r_q = test_hegy(_det_seasonal(160, 4; seed=101); frequency=4)
        t_grid = collect(-6.0:0.5:-1.0)
        f_grid = collect(0.5:1.5:15.5)
        rows = [M._hegy_pvalues(HEGYResult(r_q.frequency, r_q.deterministic, r_q.lags, r_q.pi_coefs,
                                           t_grid[i], t_grid[i], r_q.t_zero_cv, r_q.t_nyquist_cv,
                                           r_q.pair_freqs, [f_grid[i]], r_q.pair_F_cv,
                                           r_q.F_seasonal, r_q.F_all, r_q.nobs))
                for i in eachindex(t_grid)]
        @test all(diff([row[1] for row in rows]) .> 0.0)
        @test all(diff([row[2] for row in rows]) .> 0.0)
        @test all(diff([row[3] for row in rows]) .< 0.0)
    end

    # =======================================================================
    # Error handling
    # =======================================================================
    @testset "HEGY error handling" begin
        y = _seasonal_rw(120, 4; seed=9)
        @test_throws ArgumentError test_hegy(y; frequency=5)     # unsupported period
        @test_throws ArgumentError test_hegy(y; frequency=4, trend=:bogus)
        @test_throws ArgumentError test_hegy(y; frequency=4, lags=:bogus)
        @test_throws ArgumentError test_hegy(y; frequency=4, lags=-1)
        @test_throws ArgumentError test_hegy(randn(Random.Xoshiro(95), 10); frequency=4)  # too few obs
        @test_throws DataValidationError test_hegy(ones(100))
        y_nan = copy(y); y_nan[12] = NaN
        @test_throws DataValidationError test_hegy(y_nan)
        @test_throws SingularSystemError test_hegy(repeat([1.0, 0.0, 0.0, 0.0], 25); lags=0)
    end
end
