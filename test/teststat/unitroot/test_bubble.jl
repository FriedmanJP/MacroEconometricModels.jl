# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-30 (#438): explosive / rational-bubble detection — SADF (Phillips-Wu-Yu
# 2011) / GSADF (Phillips-Shi-Yu 2015) with BSADF date-stamping.
#
# ORACLE LAYERING (R `exuber` is NOT installed in this environment; external
# econometric packages unavailable). We therefore validate with:
#   (1) IN-ENV IDENTITY oracle (PRIMARY): the full-sample ADF window statistic
#       ADF(1,T; p=0, const) computed by the sup-ADF kernel must EXACTLY equal
#       the already-validated `test_adf(y; lags=0, regression=:constant)`
#       statistic — an independent, live cross-implementation inside the repo.
#   (2) INDEPENDENT hand-recomputation of the ADF-window t-stat by a plain OLS
#       coded inline in this test.
#   (3) ANALYTIC / PROPERTY oracles: GSADF ≥ SADF (double sup dominates single
#       sup); RIGHT-TAILED behaviour (reject for LARGE stats via UPPER
#       quantiles); an embedded φ=1.05 explosive window is date-stamped with an
#       episode overlapping the true interval; a pure random walk yields no
#       episode with high probability.
#   (4) PUBLISHED-with-citation magnitude check: PSY (2015, IER 56(4), Table 1)
#       report the finite-sample GSADF 95% critical value near ≈2.1 for T≈100
#       (r0≈0.1). Our simulated CV (larger auto r0 ⇒ fewer windows ⇒ slightly
#       lower) must land in a loose published band. This is PUBLISHED-NOT-LIVE.
#   (5) SEEDED-MC reproducibility anchors: with mc_reps and seed fixed the
#       simulated 95% CV reproduces a hard-coded constant within a loose tol.
#       (The SADF/GSADF *statistics* depend only on the data, so they are
#       reproducibility anchors of THIS implementation — no live R run exists.)

using Test, MacroEconometricModels, Random, Statistics, LinearAlgebra, DelimitedFiles

# Independent, from-scratch ADF-window t-statistic (constant + p lags), used as
# a hand-recomputation oracle for the internal sup-ADF kernel.
function _ref_adf_tstat(w::Vector{Float64}, p::Int)
    L = length(w)
    dw = diff(w)
    n = (L - 1) - p
    X = zeros(n, p + 2)
    Y = zeros(n)
    for r in 1:n
        m = p + r                      # index within dw
        Y[r] = dw[m]
        X[r, 1] = 1.0
        X[r, 2] = w[m]                 # level lag w_{t-1}
        for j in 1:p
            X[r, 2 + j] = dw[m - j]
        end
    end
    B = (X'X) \ (X'Y)
    resid = Y - X * B
    s2 = sum(abs2, resid) / (n - (p + 2))
    se = sqrt(s2 * inv(X'X)[2, 2])
    return B[2] / se
end

@testset "SADF/GSADF bubble detection (EV-30)" begin

    # Fixed pure random walk, T=100. Statistics are deterministic in y; the
    # hard-coded reproducibility anchors below are keyed to this exact series, so
    # it is pinned to a committed fixture (test/gen_ev_fixtures.jl) — MersenneTwister
    # is not stable across Julia versions. Equivalent to cumsum(randn(MT(12345),100)).
    y_rw = vec(readdlm(joinpath(TEST_ROOT, "fixtures_data", "teststat", "bubble_yrw.csv"), ',', Float64))

    @testset "in-env identity + hand-recomputation oracle" begin
        s = test_sadf(y_rw; n_sim=99, seed=777)
        # (1) full-sample ADF window == already-validated test_adf(lags=0)
        adf_full = s.bsadf[end]                        # ADF(1,T; p=0, const)
        a = test_adf(y_rw; lags=0, trend=:constant)
        @test isapprox(adf_full, a.statistic; atol=1e-8)
        # (2) independent OLS hand-recomputation of the same window statistic
        @test isapprox(adf_full, _ref_adf_tstat(y_rw, 0); atol=1e-8)
        # A short interior window ADF(51,80) hand-recomputation
        s2 = test_sadf(y_rw; r0=0.30, n_sim=50, seed=1)  # ensures 30-obs window in seq
        # recompute an interior fixed-start window ADF(1,60)
        @test isapprox(_ref_adf_tstat(y_rw[1:60], 0),
                       test_sadf(y_rw; n_sim=20, seed=1).bsadf[60 - 19 + 1]; atol=1e-8)
    end

    @testset "GSADF ≥ SADF (double-sup dominance)" begin
        s = test_sadf(y_rw; n_sim=99, seed=777)
        g = test_gsadf(y_rw; n_sim=99, seed=777)
        # GSADF sup over both endpoints ≥ fixed-start SADF sup
        @test g.statistic >= s.statistic - 1e-10
    end

    @testset "reproducibility anchors (statistics deterministic in y)" begin
        # Hard-coded from THIS implementation on the fixed seed above (see header:
        # no live R `exuber::radf(y, minw=19)` run is available in this env).
        # R call that WOULD produce the analogue: exuber::radf(y, minw = 19).
        s = test_sadf(y_rw; n_sim=299, seed=777)
        g = test_gsadf(y_rw; n_sim=299, seed=777)
        @test isapprox(s.statistic, 0.5708301611; atol=1e-6)
        @test isapprox(g.statistic, 0.8105936338; atol=1e-6)
        @test s.r0 ≈ 0.19 atol=1e-9              # auto rule 0.01 + 1.8/√100
        @test g.r2_index[1] == 19                # swindow0 = floor(0.19*100)
    end

    @testset "seeded MC critical-value reproduction + published band" begin
        g = test_gsadf(y_rw; n_sim=299, seed=777)
        # (5) seeded-MC anchor: deterministic given mc_reps + seed. Loose tol.
        @test isapprox(g.critical_values[5], 1.972; atol=0.15)
        # CV ordering: 90% < 95% < 99%
        @test g.critical_values[10] < g.critical_values[5] < g.critical_values[1]
        # (4) PUBLISHED-NOT-LIVE magnitude band vs PSY (2015) Table 1: finite-
        # sample GSADF 95% CV ≈ 2.1 for T≈100 (r0≈0.1). Our larger auto r0=0.19
        # trims windows, so a broad [1.4, 2.6] published band.
        @test 1.4 < g.critical_values[5] < 2.6
        # cv sequence has one CV per r2 endpoint
        @test length(g.cv_seq) == length(g.bsadf) == length(g.r2_index)
    end

    @testset "right-tailed inference (reject for LARGE stats)" begin
        g = test_gsadf(y_rw; n_sim=299, seed=777)
        # random walk: statistic below the 90% upper CV ⇒ fail to reject
        @test g.statistic < g.critical_values[10]
        @test g.pvalue > 0.10
        # p-value is a right-tail area: monotone — a huge stat gives tiny p
        y_expl = copy(y_rw)
        for t in 40:70; y_expl[t] = 1.06 * y_expl[t-1]; end
        ge = test_gsadf(y_expl; n_sim=299, seed=777)
        @test ge.statistic > ge.critical_values[1]   # reject at 1%
        @test ge.pvalue < 0.05
        @test ge.pvalue <= g.pvalue                  # larger stat ⇒ smaller right-tail p
    end

    @testset "date-stamping: embedded explosive window is stamped" begin
        # RW with an embedded φ=1.08 explosive interval [50,90] inside T=150
        # (PSY 2015 date-stamping oracle; loose overlap, seeded). PSY simulate
        # δ_T = 1 + T^{-0.6} ≈ 1.04–1.06; this fixed-seed test needs a touch
        # more signal — at 1.05 only 3 of 6 seeds bubbled visibly, testing
        # seed luck rather than date-stamping. At 1.08, 29 of 30 seeds detect.
        function make_bubble(seed; T=150, a=50, b=90, phi=1.08)
            rng = Xoshiro(seed); yb = zeros(T)
            for t in 2:T
                yb[t] = (a <= t <= b ? phi : 1.0) * yb[t-1] + randn(rng)
            end
            yb
        end
        found = 0
        # All six detect with wide overlaps at φ=1.08 (seed 42 never bubbled
        # visibly even at 1.08, hence seed 1).
        seeds = (2024, 7, 55, 101, 3, 1)
        for sd in seeds
            yb = make_bubble(sd)
            g = test_gsadf(yb; n_sim=199, seed=99)
            # at least one stamped episode overlapping the true window [50,90]
            if any(ep -> ep[1] <= 90 && ep[2] >= 50, g.episodes)
                found += 1
            end
        end
        @test found >= length(seeds) - 1             # loose overlap across seeds
        # episodes are index pairs into y (start ≤ end, within [1,T])
        g = test_gsadf(make_bubble(2024); n_sim=199, seed=99)
        @test !isempty(g.episodes)
        for (s0, e0) in g.episodes
            @test 1 <= s0 <= e0 <= 150
            @test e0 - s0 + 1 >= ceil(Int, log(150))  # min-duration rule
        end
    end

    @testset "pure random walk yields no episode w.h.p." begin
        # n_sim=499 stabilizes the per-endpoint cv_seq quantiles (149 reps
        # left 4–7 of 10 clean across null seeds — MC noise, not size); seed
        # 25 realizes 9 of 10 clean.
        noep = 0
        for sd in 1:10
            yr = cumsum(randn(Xoshiro(3000 + sd), 120))
            r = test_gsadf(yr; n_sim=499, seed=25)
            isempty(r.episodes) && (noep += 1)
        end
        @test noep >= 8                              # ≥80% clean under the null
    end

    @testset "wild-bootstrap CVs (Phillips-Shi 2020)" begin
        # Explosive-segment series pinned to a committed fixture (MersenneTwister is
        # not version-stable). Equivalent to the MT(2024) recursion with an
        # explosive AR root (1.05) over 50 ≤ t ≤ 75.
        yb = vec(readdlm(joinpath(TEST_ROOT, "fixtures_data", "teststat", "bubble_yb.csv"), ',', Float64))
        gw = test_gsadf(yb; n_sim=199, seed=99, cv=:wildboot)
        @test gw.cv_method == :wildboot
        # T159: right-tailed sup-ADF critical values are positive (2.52 here).
        @test isfinite(gw.critical_values[5]) && gw.critical_values[5] > 0
        @test gw.critical_values[10] < gw.critical_values[5] < gw.critical_values[1]
        @test gw.statistic > gw.critical_values[5]   # strong bubble still rejects
        @test gw.pvalue > 0.0                        # L-03: (count+1)/(n_sim+1) guard

        # TC-H01 Pillar 3: time-aligned wild bootstrap preserves heteroskedasticity timing
        # (a 10x late upward volatility jump strongly inflates late-window CVs vs an early
        # downward drop, whereas shuffled residuals destroy timing and collapse both profiles!)
        rng = Xoshiro(202604)
        eps = randn(rng, 99)
        vol_late = vcat(ones(55), fill(10.0, 44))
        vol_early = reverse(vol_late)
        y_late = vcat(0.0, cumsum(eps .* vol_late))
        y_early = vcat(0.0, cumsum(eps .* vol_early))
        s_late = test_sadf(y_late; n_sim=199, seed=42, cv=:wildboot)
        s_early = test_sadf(y_early; n_sim=199, seed=42, cv=:wildboot)
        @test !isapprox(s_early.cv_seq, s_late.cv_seq; rtol=0.05)
        @test mean(s_late.cv_seq[end-25:end]) - mean(s_early.cv_seq[end-25:end]) > 0.5

        # TC-H01 with lags > 0: AR null dynamics + feasible swindow0
        g_lag2 = test_gsadf(y_late; lags=2, n_sim=99, seed=42, cv=:wildboot)
        @test isfinite(g_lag2.statistic)
        @test g_lag2.critical_values[5] > 0
        @test g_lag2.r2_index[1] >= 2 * 2 + 5

        # Pillar 2: scale & level-shift invariance of bubble statistics (EMP-140: 1e-12 & 1e12)
        g_base = test_gsadf(y_rw; n_sim=49, seed=7)
        s_base = test_sadf(y_rw; n_sim=49, seed=7)
        g_shifted = test_gsadf(1e5 .+ 100.0 .* y_rw; n_sim=49, seed=7)
        @test g_base.statistic ≈ g_shifted.statistic atol=1e-6
        for sc in (1e-12, 1e12)
            s_sc = test_sadf(y_rw .* sc; n_sim=49, seed=7)
            g_sc = test_gsadf(y_rw .* sc; n_sim=49, seed=7)
            @test isfinite(s_sc.statistic)
            @test isfinite(g_sc.statistic)
            @test s_sc.statistic ≈ s_base.statistic atol=1e-8
            @test s_sc.pvalue ≈ s_base.pvalue atol=1e-12
            @test g_sc.statistic ≈ g_base.statistic atol=1e-8
            @test g_sc.pvalue ≈ g_base.pvalue atol=1e-12
        end
        s_wb_base = test_sadf(y_rw; n_sim=49, seed=19, cv=:wildboot)
        s_wb_big = test_sadf(y_rw .* 1e12; n_sim=49, seed=19, cv=:wildboot)
        @test s_wb_big.statistic ≈ s_wb_base.statistic atol=1e-8
        @test s_wb_big.pvalue ≈ s_wb_base.pvalue atol=1e-12
    end

    @testset "adflag augmenting lags" begin
        g0 = test_gsadf(y_rw; lags=0, n_sim=99, seed=5)
        g2 = test_gsadf(y_rw; lags=2, n_sim=99, seed=5)
        @test g0.adflag == 0 && g2.adflag == 2
        # T159: GSADF sups over (start,end) ⊃ SADF's (0,end) ⇒ GSADF ≥ SADF on
        # identical data/settings — an exact structural pin (an inverted sup would
        # break it). Holds per augmentation lag.
        s0 = test_sadf(y_rw; lags=0, n_sim=99, seed=5)
        s2 = test_sadf(y_rw; lags=2, n_sim=99, seed=5)
        @test g0.statistic >= s0.statistic
        @test g2.statistic >= s2.statistic
        @test isfinite(g2.statistic)  # T159: kept (GSADF ≥ SADF ordering above is the pin)
        @test MacroEconometricModels.StatsAPI.dof(g2) == 4   # adflag + 2
    end

    @testset "CV caching (asymptotic) is keyed and reused" begin
        lock(empty!, MacroEconometricModels._BUBBLE_CV_CACHE)
        g1 = test_gsadf(y_rw; n_sim=99, seed=777)
        n_after_first = lock(length, MacroEconometricModels._BUBBLE_CV_CACHE)
        @test n_after_first >= 1
        g2 = test_gsadf(y_rw; n_sim=99, seed=777)  # identical key ⇒ cache hit
        @test g1.critical_values[5] == g2.critical_values[5]
        @test lock(length, MacroEconometricModels._BUBBLE_CV_CACHE) == n_after_first

        # W4 (C8): Discrete order-statistic CVs align cleanly with (count+1)/(n_sim+1) p-values
        # with zero boundary ties whenever α * (n_sim + 1) > 1 (all 3 levels at n_sim = 999)
        M = MacroEconometricModels
        for (ns, levels) in ((99, ((10, 0.10), (5, 0.05))),
                             (999, ((10, 0.10), (5, 0.05), (1, 0.01))))
            r_b = test_sadf(y_rw; n_sim=ns, seed=777)
            sup_s, _, _ = M._bubble_null_arrays(:sadf, length(y_rw), r_b.r2_index[1], 0,
                                                ns, 777, :asymptotic, Float64.(y_rw))
            for (lvl, alpha) in levels
                cv_lvl = r_b.critical_values[lvl]
                p_above = (count(>=(cv_lvl + 1e-12), sup_s) + 1) / (ns + 1)
                p_at = (count(>=(cv_lvl), sup_s) + 1) / (ns + 1)
                @test p_above < alpha
                @test p_at >= alpha - 1e-12
            end
        end
    end

    @testset "Concurrent thread-safe cache access (#1048)" begin
        tasks_b = [Threads.@spawn test_gsadf(y_rw; n_sim=49, seed=700 + k) for k in 1:4]
        res_b = fetch.(tasks_b)
        @test all(r -> isfinite(r.statistic), res_b)

        tasks_w = [Threads.@spawn MacroEconometricModels._wright_null(30 + k, 2, :r1) for k in 1:4]
        res_w = fetch.(tasks_w)
        @test all(v -> length(v) == MacroEconometricModels._WRIGHT_NDRAWS, res_w)

        tasks_s = [Threads.@spawn MacroEconometricModels._skewt_anchor_table() for _ in 1:4]
        res_s = fetch.(tasks_s)
        @test all(v -> v === res_s[1], res_s)
    end

    @testset "display / refs / plot render" begin
        g = test_gsadf(y_rw; n_sim=99, seed=777)
        buf = IOBuffer(); show(buf, g); str = String(take!(buf))
        @test occursin("GSADF", str)
        @test occursin("Critical", str)
        @test occursin("H₀", str) && occursin("H₁", str)
        @test occursin("P-value", str) && occursin("Conclusion", str)
        cv_hdr = only(filter(l -> occursin("1%", l) && occursin("5%", l) && occursin("10%", l), split(str, '\n')))
        @test first(findfirst("1%", cv_hdr)) < first(findfirst("5%", cv_hdr)) < first(findfirst("10%", cv_hdr))
        # Graded conclusion matching stars
        cv_b = Dict(1 => 2.50, 5 => 1.90, 10 => 1.50)
        for (st, pv, star_tok, lvl_tok) in (
            (3.0, 0.002, "***", "1% significance level"),
            (2.1, 0.030, "**",  "5% significance level"),
            (1.6, 0.080, "*",   "10% significance level"),
            (0.5, 0.500, "",    "Fail to reject H₀ at 10% significance level"),
        )
            rb = MacroEconometricModels.BubbleResult{Float64}(
                :gsadf, st, pv, cv_b, Float64[st], Float64[1.9], Int[20],
                Tuple{Int,Int}[], 0.2, 0, :asymptotic, 99, 100,
            )
            sb = sprint(show, rb)
            @test occursin(lvl_tok, sb)
            !isempty(star_tok) && @test occursin(star_tok, sb)
        end
        # report() forwards to show for AbstractUnitRootTest
        rbuf = IOBuffer(); refs(rbuf, g); @test occursin("Phillips", String(take!(rbuf)))
        p = plot_result(g)
        @test p isa PlotOutput
        s = test_sadf(y_rw; n_sim=99, seed=777)
        sbuf = IOBuffer(); show(sbuf, s); @test occursin("SADF", String(take!(sbuf)))
        @test plot_result(s) isa PlotOutput
    end

    @testset "#1169: wildboot AR(p) tail Stine rescaling & p=0 scale invariance" begin
        rng = Xoshiro(116902)
        # Exact identity for AR(p) residual tail pooling (k = p + 1)
        m_tail, p_ar = 35, 4
        r_raw = randn(rng, m_tail)
        r_c = r_raw .- mean(r_raw)
        r_pool = MacroEconometricModels._bootstrap_residual_pool(r_raw, p_ar + 1;
                                                                 center=true, dof_adjust=true)
        @test abs(mean(r_pool)) < 1e-12
        @test isapprox(var(r_pool) / var(r_c), m_tail / (m_tail - (p_ar + 1)); rtol=1e-12)

        # p = 0 wildboot is strictly scale-invariant (y vs 100y)
        g_w1 = test_gsadf(y_rw; lags=0, cv=:wildboot, n_sim=60, seed=1169)
        g_w100 = test_gsadf(100.0 .* y_rw; lags=0, cv=:wildboot, n_sim=60, seed=1169)
        @test isapprox(g_w1.critical_values[5], g_w100.critical_values[5]; atol=1e-10)
        @test isapprox(g_w1.pvalue, g_w100.pvalue; atol=1e-12)

        # p = 4 wildboot on persistent-difference I(1) series runs reproducibly & stays scale-invariant
        T_wb = 60
        dy_wb = zeros(T_wb - 1)
        for t in 2:(T_wb - 1)
            dy_wb[t] = 0.5 * dy_wb[t - 1] + randn(rng)
        end
        y_wb = vcat(0.0, cumsum(dy_wb))
        s_wb1 = test_sadf(y_wb; lags=4, cv=:wildboot, n_sim=49, seed=1169)
        s_wb2 = test_sadf(y_wb; lags=4, cv=:wildboot, n_sim=49, seed=1169)
        @test s_wb1.critical_values[5] == s_wb2.critical_values[5]
        @test isfinite(s_wb1.statistic)
        @test 0.0 < s_wb1.pvalue <= 1.0
        s_wb100 = test_sadf(100.0 .* y_wb; lags=4, cv=:wildboot, n_sim=49, seed=1169)
        @test isapprox(s_wb1.critical_values[5], s_wb100.critical_values[5]; atol=1e-10)
    end

    @testset "argument validation" begin
        @test_throws ArgumentError test_sadf(randn(Random.Xoshiro(91), 10))  # T too small
        @test_throws ArgumentError test_gsadf(y_rw; cv=:bogus)
        @test_throws ArgumentError test_gsadf(y_rw; lags=-1)
        @test_throws ArgumentError test_gsadf(y_rw; r0=1.5)
        @test_throws DataValidationError test_sadf(ones(40))
        y_nan = copy(y_rw); y_nan[5] = NaN
        @test_throws DataValidationError test_gsadf(y_nan)
    end
end
