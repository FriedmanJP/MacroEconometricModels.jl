# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-34 (#442): Equality-of-distribution "Basic statistics" battery
# (location + scale) and rank correlations (Pearson/Spearman/Kendall).
#
# Oracle discipline (no invented numerics). Every pinned constant below was
# produced LIVE from base-R 4.5.0 `stats` at authoring time on the EXACT fixed
# vectors used here (all functions are installed — the strongest oracle of the
# batch). The exact R calls + seeds are given inline. `car::leveneTest` is NOT
# installed, so Levene/Brown-Forsythe are cross-checked by base-R
# `oneway.test(abs(x - center) ~ g, var.equal=TRUE)` on the deviations — the
# algebraically identical formulation — and THAT is pinned. In addition, two
# analytic-property oracles run: (a) at the exact/approx boundary (n=25 signed
# rank) the exact and continuity-corrected-normal p-values agree to a loose tol,
# and (b) Kendall's C-D via the merge-sort counter equals the O(n^2) brute-force
# concordant-minus-discordant count (with the tie-aware tau_b denominator).
#
# Fixed vectors (shared with R):
#   g1 = c(5.1,4.9,6.2,5.7,6.0,5.5); g2 = c(6.1,5.9,7.2,6.8,6.5)
#   g3 = c(7.0,7.5,6.9,8.1,7.3,7.8)

using Test, MacroEconometricModels, Random, Statistics, Distributions
using StatsAPI: pvalue, nobs

const G1 = [5.1, 4.9, 6.2, 5.7, 6.0, 5.5]
const G2 = [6.1, 5.9, 7.2, 6.8, 6.5]
const G3 = [7.0, 7.5, 6.9, 8.1, 7.3, 7.8]

# helper: build (y, g) for the 3-group battery
_yg3() = (vcat(G1, G2, G3), vcat(fill(1, 6), fill(2, 5), fill(3, 6)))
_yg2() = (vcat(G1, G2), vcat(fill(1, 6), fill(2, 5)))

@testset "EV-34 equality tests + rank correlations" begin

    # =====================================================================
    # Location: t-tests  (R: t.test)
    # =====================================================================
    @testset "t-tests" begin
        y, g = _yg2()
        # t.test(g1,g2,var.equal=TRUE)
        r = test_equality(y, g; test=:t, equal_var=true)
        @test r.test_name == :two_sample_t
        @test isapprox(r.statistic, -3.00153178463; atol=1e-8)
        @test isapprox(r.df1, 9.0; atol=1e-10)
        @test isapprox(r.pvalue, 0.0149192621712; atol=1e-9)
        # t.test(g1,g2,var.equal=FALSE)  (Welch, fractional df)
        rw = test_equality(y, g; test=:t, equal_var=false)
        @test rw.test_name == :welch_t
        @test isapprox(rw.statistic, -2.98991081885; atol=1e-8)
        @test isapprox(rw.df1, 8.50420246116; atol=1e-7)   # fractional Float!
        @test isapprox(rw.pvalue, 0.0161847711878; atol=1e-9)
        # one-sample  t.test(g1, mu=5.5)
        r1 = test_t(G1; mu=5.5)
        @test r1.test_name == :one_sample_t
        @test isapprox(r1.statistic, 0.323592400845; atol=1e-8)
        @test isapprox(r1.df1, 5.0)
        @test isapprox(r1.pvalue, 0.759343207411; atol=1e-9)
        # paired  t.test(pa,pb,paired=TRUE)
        pa = [12.0, 15, 14, 10, 13, 16, 11]; pb = [10.0, 14, 13, 12, 11, 15, 9]
        rp = test_t(pa, pb; paired=true)
        @test rp.test_name == :paired_t
        @test isapprox(rp.statistic, 1.87082869339; atol=1e-8)
        @test isapprox(rp.pvalue, 0.110551740402; atol=1e-9)
    end

    # =====================================================================
    # Location: ANOVA  (R: oneway.test)
    # =====================================================================
    @testset "ANOVA (classic + Welch)" begin
        y, g = _yg3()
        # oneway.test(val~grp, var.equal=TRUE)
        r = test_anova(y, g; equal_var=true)
        @test r.test_name == :anova
        @test isapprox(r.statistic, 21.2301740812; atol=1e-7)
        @test isapprox(r.df1, 2.0); @test isapprox(r.df2, 14.0)
        @test isapprox(r.pvalue, 5.76356753617e-05; atol=1e-12)
        # oneway.test(val~grp, var.equal=FALSE)  (Welch ANOVA)
        rw = test_anova(y, g; equal_var=false)
        @test rw.test_name == :welch_anova
        @test isapprox(rw.statistic, 20.7779236956; atol=1e-6)
        @test isapprox(rw.df1, 2.0)
        @test isapprox(rw.df2, 9.01045714829; atol=1e-7)
        @test isapprox(rw.pvalue, 0.000421762966749; atol=1e-11)
    end

    # =====================================================================
    # Scale: variance F / Bartlett / Levene / Brown-Forsythe
    # =====================================================================
    @testset "scale tests" begin
        y2, g2v = _yg2(); y3, g3v = _yg3()
        # var.test(g1,g2)
        rf = test_equality(y2, g2v; test=:f)
        @test isapprox(rf.statistic, 0.926060606061; atol=1e-9)
        @test isapprox(rf.df1, 5.0); @test isapprox(rf.df2, 4.0)
        @test isapprox(rf.pvalue, 0.910295283879; atol=1e-9)
        # bartlett.test(val~grp)
        rb = test_equality(y3, g3v; test=:bartlett)
        @test isapprox(rb.statistic, 0.0667470170645; atol=1e-9)
        @test isapprox(rb.df1, 2.0)
        @test isapprox(rb.pvalue, 0.967177243163; atol=1e-9)
        # Levene (center=mean): oneway.test(abs(val-ave(val,grp,mean))~grp, var.equal=TRUE)
        rl = test_equality(y3, g3v; test=:levene)
        @test rl.test_name == :levene
        @test isapprox(rl.statistic, 0.0343137254902; atol=1e-9)
        @test isapprox(rl.df1, 2.0); @test isapprox(rl.df2, 14.0)
        @test isapprox(rl.pvalue, 0.966349318232; atol=1e-9)
        # Brown-Forsythe (center=median)
        rbf = test_equality(y3, g3v; test=:brown_forsythe)
        @test rbf.test_name == :brown_forsythe
        @test isapprox(rbf.statistic, 0.0338015803336; atol=1e-9)
        @test isapprox(rbf.pvalue, 0.966841958614; atol=1e-9)
    end

    # =====================================================================
    # Nonparametric location: Mann-Whitney / signed-rank / Kruskal-Wallis
    # =====================================================================
    @testset "Mann-Whitney U" begin
        y2, g2v = _yg2()
        # wilcox.test(g1,g2,exact=TRUE): W=3, p=0.0303030303
        rmw = test_equality(y2, g2v; test=:mann_whitney)
        @test rmw.test_name == :mann_whitney
        @test rmw.exact
        @test isapprox(rmw.statistic, 3.0; atol=1e-10)
        @test isapprox(rmw.pvalue, 0.030303030303; atol=1e-9)
        # with ties -> normal fallback. tA,tB below (wilcox.test(tA,tB,correct=TRUE))
        tA = [1.0, 2, 2, 4, 5, 7]; tB = [2.0, 3, 5, 6, 8, 9]
        yt = vcat(tA, tB); gt = vcat(fill(1, 6), fill(2, 6))
        rmt = test_equality(yt, gt; test=:mann_whitney)
        @test !rmt.exact
        @test isapprox(rmt.statistic, 9.5; atol=1e-10)   # R W = 9.5
        @test isapprox(rmt.pvalue, 0.196228348652; atol=1e-8)
    end

    @testset "Wilcoxon signed-rank" begin
        # exact, distinct abs diffs: da-db = 1,3,-2,6,-5,8,-7
        da = [11.0, 13, 9, 16, 10, 18, 7]; db = [10.0, 10, 11, 10, 15, 10, 14]
        y = vcat(da, db); g = vcat(fill(1, 7), fill(2, 7))
        rs = test_equality(y, g; test=:wilcoxon)
        @test rs.test_name == :wilcoxon_signed_rank
        @test rs.exact
        @test isapprox(rs.statistic, 16.0; atol=1e-10)          # R V=16
        @test isapprox(rs.pvalue, 0.8125; atol=1e-9)
        # ties -> normal. pa,pb (diffs 2,1,1,-2,2,1,2): R V=22.5, p=0.165327154
        pa = [12.0, 15, 14, 10, 13, 16, 11]; pb = [10.0, 14, 13, 12, 11, 15, 9]
        yp = vcat(pa, pb); gp = vcat(fill(1, 7), fill(2, 7))
        rsn = test_equality(yp, gp; test=:wilcoxon)
        @test !rsn.exact
        @test isapprox(rsn.statistic, 22.5; atol=1e-10)
        @test isapprox(rsn.pvalue, 0.165327154231; atol=1e-8)
    end

    @testset "Kruskal-Wallis (tie-corrected)" begin
        y3, g3v = _yg3()
        # kruskal.test(val~grp): H=12.1712418301, p=0.00227535
        rk = test_equality(y3, g3v; test=:kruskal_wallis)
        @test isapprox(rk.statistic, 12.1712418301; atol=1e-7)
        @test isapprox(rk.df1, 2.0)
        @test isapprox(rk.pvalue, 0.00227535108586; atol=1e-10)
        # with ties: vt2/gt2
        vt2 = Float64[1, 2, 2, 3, 3, 4, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9]
        gt2 = vcat(fill(1, 6), fill(2, 5), fill(3, 6))
        rkt = test_equality(vt2, gt2; test=:kruskal_wallis)
        @test isapprox(rkt.statistic, 13.176509512; atol=1e-7)
        @test isapprox(rkt.pvalue, 0.00137644009242; atol=1e-10)
    end

    @testset "van der Waerden + Mood median" begin
        y3, g3v = _yg3()
        # van der Waerden (hand-recomputed in R): T=11.617826658, df=2, p=0.00300069
        rv = test_equality(y3, g3v; test=:van_der_waerden)
        @test isapprox(rv.statistic, 11.617826658; atol=1e-7)
        @test isapprox(rv.df1, 2.0)
        @test isapprox(rv.pvalue, 0.00300068906308; atol=1e-10)
        # Mood median (above = x > grand-median; Pearson chisq, no continuity):
        # chi=12.1833333333, df=2, p=0.00226163638
        rmd = test_equality(y3, g3v; test=:median)
        @test isapprox(rmd.statistic, 12.1833333333; atol=1e-7)
        @test isapprox(rmd.pvalue, 0.00226163637794; atol=1e-10)
    end

    @testset "Siegel-Tukey" begin
        y2, g2v = _yg2()
        # ST ranks assigned from extremes inward; group-1 rank sum = 36 (manual R).
        rst = test_equality(y2, g2v; test=:siegel_tukey)
        @test isapprox(rst.statistic, 36.0; atol=1e-10)   # W1 rank sum
        # U1 = 36 - 21 = 15 = mean -> two-sided exact p = 1
        @test isapprox(rst.pvalue, 1.0; atol=1e-9)
    end

    # =====================================================================
    # Association: Pearson / Spearman / Kendall  (R: cor.test)
    # =====================================================================
    @testset "test_cor Pearson" begin
        ax = [10.0, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        ay = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
        cp = test_cor(ax, ay; method=:pearson)
        @test isapprox(cp.estimate, 0.816420516345; atol=1e-9)
        @test isapprox(cp.statistic, 4.24145528889; atol=1e-8)
        @test isapprox(cp.df, 9.0)
        @test isapprox(cp.pvalue, 0.00216962887308; atol=1e-10)
        @test isapprox(cp.ci_lower, 0.424391213393; atol=1e-8)
        @test isapprox(cp.ci_upper, 0.95069325378656; atol=1e-8)
    end

    @testset "test_cor Spearman" begin
        ax = [10.0, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        ay = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
        # cor.test(method="spearman", exact=FALSE): rho=0.8181818, S=40, p=0.00208314
        cs = test_cor(ax, ay; method=:spearman)
        @test isapprox(cs.estimate, 0.818181818182; atol=1e-9)
        @test isapprox(cs.statistic, 40.0; atol=1e-8)     # S = Σ dᵢ²
        @test isapprox(cs.pvalue, 0.00208314484048; atol=1e-9)
        # with ties: tx,ty  rho=0.9444444, S=3.1111, p=0.00135589
        tx = [1.0, 2, 2, 3, 4, 4, 5]; ty = [1.0, 1, 2, 3, 3, 4, 5]
        cst = test_cor(tx, ty; method=:spearman)
        @test isapprox(cst.estimate, 0.944444444444; atol=1e-9)
        @test isapprox(cst.statistic, 3.11111111111; atol=1e-8)
        @test isapprox(cst.pvalue, 0.00135588583532; atol=1e-9)
    end

    @testset "test_cor Kendall" begin
        ax = [10.0, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        ay = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
        # no ties -> exact. cor.test(method="kendall"): tau=0.6363636, T=45, p=0.00570717
        ck = test_cor(ax, ay; method=:kendall)
        @test ck.exact
        @test isapprox(ck.estimate, 0.636363636364; atol=1e-9)   # τ_a
        @test isapprox(ck.statistic, 45.0; atol=1e-10)           # concordant count
        @test isapprox(ck.pvalue, 0.0057071709155; atol=1e-9)
        # ties in both -> tau_b, normal. tx,ty: tau_b=0.8947368, z=2.6705074, p=0.00757367
        tx = [1.0, 2, 2, 3, 4, 4, 5]; ty = [1.0, 1, 2, 3, 3, 4, 5]
        ckt = test_cor(tx, ty; method=:kendall)
        @test !ckt.exact
        @test isapprox(ckt.estimate, 0.894736842105; atol=1e-9)  # τ_b
        @test isapprox(ckt.statistic, 2.67050741821; atol=1e-8)  # z
        @test isapprox(ckt.pvalue, 0.00757366980412; atol=1e-9)
    end

    # =====================================================================
    # Analytic-property oracles
    # =====================================================================
    @testset "property: signed-rank exact≈normal at n=25 boundary" begin
        # d25 (distinct abs values 1..25, random signs; seed 7 in R) as differences
        d25 = Float64[1, -2, -3, 4, -5, 6, -7, 8, 9, 10, 11, -12, 13, 14, 15,
                      -16, 17, -18, 19, 20, -21, 22, 23, 24, -25]
        za = d25; zb = zeros(25)
        y = vcat(za, zb); g = vcat(fill(1, 25), fill(2, 25))
        r = test_equality(y, g; test=:wilcoxon)
        @test r.exact
        @test isapprox(r.statistic, 216.0; atol=1e-10)          # R V=216
        @test isapprox(r.pvalue, 0.156338214874; atol=1e-8)     # exact
        # continuity-corrected normal p (R correct=TRUE) = 0.153849198538
        # exact and normal agree to a loose tolerance at the boundary:
        @test isapprox(r.pvalue, 0.153849198538; atol=5e-3)
    end

    @testset "property: Kendall merge-sort C-D = brute force" begin
        rng = Random.Xoshiro(2024)
        for _ in 1:40
            n = rand(rng, 5:30)
            x = rand(rng, 1:6, n) .|> Float64   # forces ties in both x and y
            y = rand(rng, 1:6, n) .|> Float64
            # brute-force concordant - discordant (O(n^2))
            cmd = 0
            for i in 1:n-1, j in i+1:n
                sx = sign(x[i] - x[j]); sy = sign(y[i] - y[j])
                cmd += sx * sy
            end
            # τ_b from our implementation and from brute force
            ckt = test_cor(x, y; method=:kendall)
            tot = n * (n - 1) ÷ 2
            # recompute pair-tie counts for the τ_b denominator
            xt = 0; yt = 0
            for v in (x, y)
                cnt = Dict{Float64,Int}()
                for a in v; cnt[a] = get(cnt, a, 0) + 1; end
                s = sum(c * (c - 1) ÷ 2 for c in values(cnt))
                v === x ? (xt = s) : (yt = s)
            end
            denom = sqrt((tot - xt) * (tot - yt))
            tau_b_bf = denom > 0 ? cmd / denom : NaN
            if isfinite(tau_b_bf)
                @test isapprox(ckt.estimate, tau_b_bf; atol=1e-10)
            end
        end
    end

    # =====================================================================
    # Data-container dispatch + display + refs
    # =====================================================================
    @testset "CrossSectionData / display / refs" begin
        y3, g3v = _yg3()
        data = hcat(Float64.(y3), Float64.(g3v))
        d = CrossSectionData(data; varnames=["val", "grp"])
        rc = test_equality(d, :val, :grp; test=:kruskal_wallis)
        @test isapprox(rc.statistic, 12.1712418301; atol=1e-7)
        ax = [10.0, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        ay = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
        dc = CrossSectionData(hcat(ax, ay); varnames=["x", "y"])
        cc = test_cor(dc, :x, :y; method=:pearson)
        @test isapprox(cc.estimate, 0.816420516345; atol=1e-9)
        # display renders
        io = IOBuffer(); show(io, MIME"text/plain"(), rc); s = String(take!(io))
        @test occursin("Kruskal", s); @test occursin("P-value", s)
        io2 = IOBuffer(); show(io2, MIME"text/plain"(), cc); s2 = String(take!(io2))
        @test occursin("Pearson", s2)
        # refs render
        @test occursin("Kruskal", sprint(io -> refs(io, rc)))
        @test occursin("Kendall", sprint(io -> refs(io, test_cor(ax, ay; method=:kendall))))
        # StatsAPI
        @test pvalue(rc) == rc.pvalue
        @test nobs(rc) == 17
    end

    @testset "TC-H14: mu kwarg in location tests & Siegel-Tukey tie mid-rank invariance" begin
        y2, g2v = _yg2()
        diff_mean = mean(G1) - mean(G2)
        # (1) test_equality(..., test=:t, mu=...) respects mu for pooled & Welch
        for eqv in (true, false)
            r_zero = test_equality(y2, g2v; test=:t, equal_var=eqv, mu=diff_mean)
            @test abs(r_zero.statistic) < 1e-12
            @test r_zero.pvalue ≈ 1.0 atol=1e-12
            r_mu = test_equality(y2, g2v; test=:t, equal_var=eqv, mu=-1.0)
            r_sh = test_equality(vcat(G1 .+ 1.0, G2), g2v; test=:t, equal_var=eqv, mu=0.0)
            @test r_mu.statistic ≈ r_sh.statistic atol=1e-12
            @test r_mu.pvalue ≈ r_sh.pvalue atol=1e-12
            # 2-arg test_t matches test_equality
            rt2 = test_t(G1, G2; equal_var=eqv, mu=-1.0)
            @test rt2.statistic ≈ r_mu.statistic atol=1e-12
            @test rt2.pvalue ≈ r_mu.pvalue atol=1e-12
        end
        # Paired test_t respects mu
        pa = [12.0, 15, 14, 10, 13, 16, 11]; pb = [10.0, 14, 13, 12, 11, 15, 9]
        rp_zero = test_t(pa, pb; paired=true, mu=mean(pa .- pb))
        @test abs(rp_zero.statistic) < 1e-12
        @test rp_zero.pvalue ≈ 1.0 atol=1e-12
        # Mann-Whitney and Wilcoxon signed-rank respect mu
        rmw_mu = test_equality(y2, g2v; test=:mann_whitney, mu=-0.5)
        rmw_sh = test_equality(vcat(G1 .+ 0.5, G2), g2v; test=:mann_whitney, mu=0.0)
        @test rmw_mu.statistic ≈ rmw_sh.statistic atol=1e-12
        @test rmw_mu.pvalue ≈ rmw_sh.pvalue atol=1e-12
        rw_mu = test_equality(vcat(pa, pb), vcat(fill(1, 7), fill(2, 7)); test=:wilcoxon, mu=0.5)
        rw_sh = test_equality(vcat(pa .- 0.5, pb), vcat(fill(1, 7), fill(2, 7)); test=:wilcoxon, mu=0.0)
        @test rw_mu.statistic ≈ rw_sh.statistic atol=1e-12
        @test rw_mu.pvalue ≈ rw_sh.pvalue atol=1e-12

        # (2) Siegel-Tukey tie mid-rank averaging: identical groups must yield exact symmetric
        #     rank sum (n1*(N+1)/2 = 10.5) and invariance under within-group permutation / group swap
        a_tie = [1.0, 2.0, 3.0]
        b_tie = [1.0, 2.0, 3.0]
        r_tie1 = test_equality(vcat(a_tie, b_tie), vcat(fill(1, 3), fill(2, 3)); test=:siegel_tukey)
        r_tie2 = test_equality(vcat(reverse(a_tie), b_tie), vcat(fill(1, 3), fill(2, 3)); test=:siegel_tukey)
        @test r_tie1.statistic ≈ 10.5 atol=1e-12
        @test r_tie1.pvalue ≈ 1.0 atol=1e-12
        @test r_tie2.statistic ≈ r_tie1.statistic atol=1e-12
        @test r_tie2.pvalue ≈ r_tie1.pvalue atol=1e-12

        # Group-swap symmetry with ties
        c1 = [1.0, 2.0, 2.0, 4.0, 5.0]; c2 = [2.0, 3.0, 3.0, 3.0, 6.0]
        r_ab = test_equality(vcat(c1, c2), vcat(fill(1, 5), fill(2, 5)); test=:siegel_tukey)
        r_ba = test_equality(vcat(c2, c1), vcat(fill(1, 5), fill(2, 5)); test=:siegel_tukey)
        @test r_ab.pvalue ≈ r_ba.pvalue atol=1e-12
    end

    @testset "input validation" begin
        y2, g2v = _yg2()
        @test_throws ArgumentError test_equality(_yg3()[1], _yg3()[2]; test=:t)  # needs 2 groups
        @test_throws ArgumentError test_equality(y2, g2v; test=:nonsense)
        @test_throws ArgumentError test_equality(y2, g2v; test=:t, alpha=0.0)
        @test_throws ArgumentError test_equality(y2, g2v; test=:t, alpha=1.0)
        @test_throws ArgumentError test_cor([1.0, 2], [1.0, 2]; method=:pearson) # n<3
        @test_throws ArgumentError test_cor([1.0, 2, 3], [1.0, 2, 3]; method=:bad)

        # W4 (H3): NaN/Inf, single-obs, zero-variance, and constant-group guards
        y2_nan = copy(y2); y2_nan[1] = NaN
        @test_throws DataValidationError test_equality(y2_nan, g2v; test=:t)
        @test_throws DataValidationError test_t([NaN, 1.0, 2.0], [1.0, 2.0, 3.0])
        @test_throws DataValidationError test_cor([NaN, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
        # Pooled t with single observation in one group computes exact SS without NaN
        rt_n1 = test_t([1.0], [2.0, 3.0, 4.0]; equal_var=true)
        @test isfinite(rt_n1.statistic) && isfinite(rt_n1.pvalue) && 0.0 <= rt_n1.pvalue <= 1.0
        # Welch t / both single-obs / zero-variance groups throw ArgumentError
        @test_throws ArgumentError test_t([1.0], [2.0, 3.0, 4.0]; equal_var=false)
        @test_throws ArgumentError test_t([1.0], [2.0]; equal_var=true)
        @test_throws ArgumentError test_t([2.0, 2.0, 2.0], [3.0, 3.0, 3.0]; equal_var=true)
        @test_throws ArgumentError test_t([2.0, 2.0, 2.0]; mu=1.0)
        @test_throws ArgumentError test_t([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]; paired=true)
        @test_throws ArgumentError test_equality(vcat(fill(1.0, 3), fill(2.0, 3), fill(3.0, 3)),
                                                 vcat(fill(1, 3), fill(2, 3), fill(3, 3)); test=:anova)
        @test_throws ArgumentError test_equality(vcat([1.0], [2.0, 3.0], [4.0, 5.0]),
                                                 [1, 2, 2, 3, 3]; test=:welch_anova)
        @test_throws ArgumentError test_equality(vcat([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]),
                                                 [1, 1, 1, 2, 2, 2]; test=:var_f)
        @test_throws ArgumentError test_equality(vcat([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]),
                                                 [1, 1, 1, 2, 2, 2]; test=:bartlett)
        # Constant identical groups in nonparametric tests: Mann-Whitney & van der Waerden give
        # finite p = 1.0; Wilcoxon signed-rank drops zero paired diffs and throws ArgumentError
        y_allc = fill(5.0, 8); g_allc = vcat(fill(1, 4), fill(2, 4))
        for nt in (:mann_whitney, :van_der_waerden)
            rn = test_equality(y_allc, g_allc; test=nt)
            @test isfinite(rn.statistic)
            @test rn.pvalue ≈ 1.0 atol=1e-12
        end
        @test_throws ArgumentError test_equality(y_allc, g_allc; test=:wilcoxon)
        # Constant nonzero paired shift (all |d_i| tied): finite statistic & p-value (no 0/0 NaN)
        rw_const = test_equality(vcat(fill(5.0, 6), fill(4.0, 6)), vcat(fill(1, 6), fill(2, 6)); test=:wilcoxon)
        @test isfinite(rw_const.statistic) && isfinite(rw_const.pvalue)
        # Constant vectors in Pearson / Spearman correlation throw ArgumentError
        @test_throws ArgumentError test_cor(fill(1.0, 6), collect(1.0:6.0); method=:pearson)
        @test_throws ArgumentError test_cor(fill(1.0, 6), collect(1.0:6.0); method=:spearman)
    end
end
