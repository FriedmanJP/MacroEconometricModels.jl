# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Statistics, LinearAlgebra, DataFrames, Distributions, StatsAPI
using MacroEconometricModels

include(joinpath(@__DIR__, "did_helpers.jl"))

@testset "DiD aggte, Uniform Bands & Unified Calendar Axis (#1184)" begin

    # Shared read-only CS fits on mpdta (Callaway & Sant'Anna 2021 benchmark data)
    cs_mp = estimate_did(_MPDTA, "lemp", "first_treat";
                         method=:callaway_santanna, leads=3, horizon=3,
                         control_group=:never_treated, base_period=:varying,
                         conf_level=0.90, n_boot=1000, seed=42)
    cs_mp_pw = estimate_did(_MPDTA, "lemp", "first_treat";
                            method=:callaway_santanna, leads=3, horizon=3,
                            control_group=:never_treated, base_period=:varying,
                            conf_level=0.90, cband=false, seed=42)
    cs_mp_univ = estimate_did(_MPDTA, "lemp", "first_treat";
                              method=:callaway_santanna, leads=3, horizon=3,
                              control_group=:never_treated, base_period=:universal,
                              conf_level=0.90, n_boot=500, seed=42)

    # =========================================================================
    # Pillar 1: Empirical mpdta bands, cell IFs, simple overall ATT & aggte
    # =========================================================================
    @testset "mpdta uniform/pointwise bands, cell_infl & simple overall_att" begin
        z90 = quantile(Normal(), 0.95)
        z95 = quantile(Normal(), 0.975)

        @test cs_mp.band_type === :uniform
        @test cs_mp.group_time_axis === :calendar
        @test cs_mp.all_times == [2003, 2004, 2005, 2006, 2007]
        @test size(cs_mp.group_time_att) == (3, 5)
        @test size(cs_mp.group_time_se) == (3, 5)
        @test size(cs_mp.cell_ng) == (3, 5)
        @test size(cs_mp.cell_infl) == (500, 15)
        @test 2.25 < cs_mp.crit_value < 2.60   # ≈ 2.398 at 90%

        act = findall(i -> isfinite(cs_mp.se[i]) && cs_mp.se[i] > 0.0, eachindex(cs_mp.se))
        ratios = (cs_mp.ci_upper[act] .- cs_mp.ci_lower[act]) ./ (2.0 .* cs_mp.se[act])
        @test all(x -> isapprox(x, cs_mp.crit_value; atol=1e-10), ratios)

        # Every observed cell IF sums to 0 and matches group_time_se identically
        n_times = length(cs_mp.all_times)
        for ci in 1:length(cs_mp.cohorts), ti in 1:n_times
            col = (ci - 1) * n_times + ti
            ψ = @view cs_mp.cell_infl[:, col]
            if isfinite(cs_mp.group_time_att[ci, ti])
                @test abs(sum(ψ)) < 1e-12
                @test isapprox(sqrt(sum(abs2, ψ)), cs_mp.group_time_se[ci, ti]; atol=1e-12)
                @test cs_mp.cell_ng[ci, ti] > 0.0
            else
                @test all(iszero, ψ)
                @test isnan(cs_mp.group_time_se[ci, ti])
                @test cs_mp.cell_ng[ci, ti] == 0.0
            end
        end

        # Simple cohort-size-weighted overall ATT ≈ -0.040 on mpdta
        # (vs equal-weighted event-time mean ≈ -0.077)
        @test isapprox(cs_mp.overall_att, -0.0400; atol=0.002)
        agg_s = aggte(cs_mp; type=:simple)
        @test agg_s isa DIDAggResult{Float64}
        @test agg_s.type === :simple
        @test agg_s.coords == [0]
        @test agg_s.band_type === :pointwise
        @test isapprox(agg_s.crit_value, z90; atol=1e-12)
        @test isapprox(cs_mp.overall_att, agg_s.overall_att; atol=1e-12)
        @test isapprox(cs_mp.overall_se, agg_s.overall_se; atol=1e-12)

        # Independent closed-form check of simple weighted ATT from group_time_att & cell_ng
        num = 0.0
        den = 0.0
        for ci in 1:length(cs_mp.cohorts), ti in 1:n_times
            if cs_mp.all_times[ti] >= cs_mp.cohorts[ci] && isfinite(cs_mp.group_time_att[ci, ti])
                num += cs_mp.cell_ng[ci, ti] * cs_mp.group_time_att[ci, ti]
                den += cs_mp.cell_ng[ci, ti]
            end
        end
        @test isapprox(agg_s.overall_att, num / den; atol=1e-12)

        # cband=false returns pointwise normal CIs and O(1) analytic confint rescaling
        @test cs_mp_pw.band_type === :pointwise
        @test isapprox(cs_mp_pw.crit_value, z90; atol=1e-12)
        pw_ratios = (cs_mp_pw.ci_upper[act] .- cs_mp_pw.ci_lower[act]) ./ (2.0 .* cs_mp_pw.se[act])
        @test all(x -> isapprox(x, z90; atol=1e-12), pw_ratios)
        ci95_pw = confint(cs_mp_pw; level=0.95)
        pw_ratios95 = (ci95_pw[act, 2] .- ci95_pw[act, 1]) ./ (2.0 .* cs_mp_pw.se[act])
        @test all(x -> isapprox(x, z95; atol=1e-12), pw_ratios95)

        # show discloses band type cleanly
        s_unif = sprint(show, cs_mp)
        @test occursin("Simultaneous (sup-t", s_unif)
        @test occursin("simultaneous uniform confidence bands", s_unif)
        s_pw = sprint(show, cs_mp_pw)
        @test occursin("Pointwise (z =", s_pw)
        @test !occursin("simultaneous uniform confidence bands", s_pw)
    end

    @testset "mpdta aggte(:group, :calendar, :dynamic) identities" begin
        # :group — equal average within cohort, cohort-size-weighted overall (≈ -0.0310)
        ag_g = aggte(cs_mp; type=:group, seed=101)
        @test ag_g.coords == [2004, 2006, 2007]
        @test isapprox(ag_g.att[1], mean(cs_mp.group_time_att[1, 2:5]); atol=1e-12)
        @test isapprox(ag_g.att[2], mean(cs_mp.group_time_att[2, 4:5]); atol=1e-12)
        @test isapprox(ag_g.att[3], cs_mp.group_time_att[3, 5]; atol=1e-12)
        @test isapprox(ag_g.overall_att, -0.0310; atol=0.002)
        ng_coh = [20.0, 40.0, 131.0]
        @test isapprox(ag_g.overall_att, dot(ng_coh ./ sum(ng_coh), ag_g.att); atol=1e-12)
        @test ag_g.band_type === :uniform
        @test ag_g.crit_value > quantile(Normal(), 0.95)

        # :calendar — cohort-size-weighted per post period, equal-period-weighted overall
        ag_c = aggte(cs_mp; type=:calendar, seed=102)
        @test ag_c.coords == [2004, 2005, 2006, 2007]
        @test isapprox(ag_c.overall_att, mean(ag_c.att); atol=1e-12)
        @test isapprox(ag_c.att[1], cs_mp.group_time_att[1, 2]; atol=1e-12)
        w2007 = cs_mp.cell_ng[:, 5] ./ sum(cs_mp.cell_ng[:, 5])
        @test isapprox(ag_c.att[4], dot(w2007, cs_mp.group_time_att[:, 5]); atol=1e-12)

        # :dynamic matches CS event-study att & se identically under unconditional cells
        ag_d = aggte(cs_mp; type=:dynamic, seed=103)
        @test ag_d.coords == cs_mp.event_times
        @test isapprox(ag_d.att, cs_mp.att; atol=1e-12)
        @test isapprox(ag_d.se, cs_mp.se; atol=1e-12)
        post_k = findall(>=(0), ag_d.coords)
        @test isapprox(ag_d.overall_att, mean(ag_d.att[post_k]); atol=1e-12)
        @test isapprox(ag_d.vcov_mat, ag_d.vcov_mat'; atol=1e-12)
        @test minimum(eigvals(Symmetric(ag_d.vcov_mat))) >= -1e-12

        # :universal base keeps e = -1 as structural zero with SE = 0
        ag_u = aggte(cs_mp_univ; type=:dynamic, seed=104)
        em1 = findfirst(==(-1), ag_u.coords)
        @test ag_u.att[em1] == 0.0
        @test ag_u.se[em1] == 0.0
        @test ag_u.ci_lower[em1] == 0.0
        @test ag_u.ci_upper[em1] == 0.0

        # balance_e, min_e, max_e filtering & sensitivity
        ag_bal = aggte(cs_mp; type=:dynamic, balance_e=2, seed=105)
        @test maximum(ag_bal.coords) == 2
        @test !isapprox(ag_bal.overall_att, ag_d.overall_att; atol=1e-4)
        # Only cohort 2004 is observed at e=0,1,2 -> e=0 equals ATT(2004, 2004)
        @test isapprox(ag_bal.att[findfirst(==(0), ag_bal.coords)], cs_mp.group_time_att[1, 2]; atol=1e-12)

        ag_win = aggte(cs_mp; type=:dynamic, min_e=-1, max_e=1, seed=106)
        @test ag_win.coords == [-1, 0, 1]
        ag_pre = aggte(cs_mp; type=:dynamic, min_e=-3, max_e=-1, seed=107)
        @test ag_pre.coords == [-3, -2, -1]
        @test isnan(ag_pre.overall_att)
        @test isnan(ag_pre.overall_se)
    end

    # =========================================================================
    # Pillar 1 & 2: Noiseless staggered oracle (unconditional & DR covariates)
    # =========================================================================
    @testset "Noiseless staggered oracle & DR covariate recovery" begin
        # Cohort g=4 (size 20): tau(e) = 1.0 + 0.5*e
        # Cohort g=6 (size 40): tau(e) = 3.0 + 1.0*e
        # Never-treated: size 30; periods t = 1..8
        coh = vcat(fill(4, 20), fill(6, 40), zeros(Int, 30))
        tau_true(g, t) = g == 4 ? (1.0 + 0.5 * (t - 4)) : (g == 6 ? (3.0 + 1.0 * (t - 6)) : 0.0)
        pd_or = _make_custom_did_panel(coh, 1:8,
            (u, t, g) -> 0.4 * u + 0.3 * t + ((g > 0 && t >= g) ? tau_true(g, t) : 0.0))
        cs_or = estimate_did(pd_or, "outcome", "treat_time";
                             method=:callaway_santanna, leads=2, horizon=4,
                             base_period=:universal, seed=7)

        # Analytical oracle values:
        # g=4 post cells (t=4..8): 1.0, 1.5, 2.0, 2.5, 3.0 (sum=10.0, mean=2.0, N*sum=200)
        # g=6 post cells (t=6..8): 3.0, 4.0, 5.0           (sum=12.0, mean=4.0, N*sum=480)
        # simple = (200 + 480) / (20*5 + 40*3) = 680 / 220 = 34/11
        @test isapprox(aggte(cs_or; type=:simple).overall_att, 680.0 / 220.0; atol=1e-10)
        @test isapprox(cs_or.overall_att, 680.0 / 220.0; atol=1e-10)
        ag_g_or = aggte(cs_or; type=:group, cband=false)
        @test isapprox(ag_g_or.att, [2.0, 4.0]; atol=1e-10)
        @test isapprox(ag_g_or.overall_att, (20 * 2.0 + 40 * 4.0) / 60.0; atol=1e-10)
        ag_c_or = aggte(cs_or; type=:calendar, cband=false)
        @test ag_c_or.coords == [4, 5, 6, 7, 8]
        exp_cal = [1.0, 1.5, (20 * 2.0 + 40 * 3.0) / 60.0, (20 * 2.5 + 40 * 4.0) / 60.0, (20 * 3.0 + 40 * 5.0) / 60.0]
        @test isapprox(ag_c_or.att, exp_cal; atol=1e-10)
        @test isapprox(ag_c_or.overall_att, mean(exp_cal); atol=1e-10)
        ag_d_or = aggte(cs_or; type=:dynamic, min_e=0, max_e=4, cband=false)
        exp_dyn = [(20 * 1.0 + 40 * 3.0) / 60.0, (20 * 1.5 + 40 * 4.0) / 60.0,
                   (20 * 2.0 + 40 * 5.0) / 60.0, 2.5, 3.0]
        @test isapprox(ag_d_or.att, exp_dyn; atol=1e-10)
        @test isapprox(ag_d_or.overall_att, mean(exp_dyn); atol=1e-10)

        # Doubly-robust covariate-confounded noiseless staggered panel
        rng = Xoshiro(11840)
        x_u = [coh[u] == 4 ? 1.5 + randn(rng) : (coh[u] == 6 ? -1.0 + randn(rng) : randn(rng))
               for u in eachindex(coh)]
        pd_dr = _make_custom_did_panel(coh, 1:8,
            (u, t, g) -> 0.5 * u + 2.0 * t * x_u[u] + ((g > 0 && t >= g) ? tau_true(g, t) : 0.0);
            cov_fn=(u, t, g) -> x_u[u])
        cs_dr_unadj = estimate_did(pd_dr, "outcome", "treat_time";
                                   method=:callaway_santanna, base_period=:universal, seed=9)
        cs_dr = estimate_did(pd_dr, "outcome", "treat_time";
                             method=:callaway_santanna, covariates=["x"],
                             base_period=:universal, seed=9)
        @test abs(cs_dr_unadj.overall_att - 680.0 / 220.0) > 1.0
        @test isapprox(aggte(cs_dr; type=:simple).overall_att, 680.0 / 220.0; atol=1e-8)
        @test isapprox(aggte(cs_dr; type=:group, cband=false).att, [2.0, 4.0]; atol=1e-8)
        @test isapprox(aggte(cs_dr; type=:calendar, cband=false).att, exp_cal; atol=1e-8)
        @test isapprox(aggte(cs_dr; type=:dynamic, min_e=0, max_e=4, cband=false).att, exp_dyn; atol=1e-8)
        for ci in 1:2, ti in 1:8
            if isfinite(cs_dr.group_time_att[ci, ti])
                col = (ci - 1) * 8 + ti
                @test abs(sum(@view cs_dr.cell_infl[:, col])) < 1e-6
            end
        end

        # Live noisy DR check on mpdta with covariates=["lpop"] (nonzero OR & logit residuals)
        cs_mp_dr = estimate_did(_MPDTA, "lemp", "first_treat";
                                method=:callaway_santanna, leads=3, horizon=3,
                                covariates=["lpop"], base_period=:varying,
                                conf_level=0.90, n_boot=200, seed=42)
        n_t_mp = length(cs_mp_dr.all_times)
        for ci in 1:length(cs_mp_dr.cohorts), ti in 1:n_t_mp
            if isfinite(cs_mp_dr.group_time_att[ci, ti])
                col = (ci - 1) * n_t_mp + ti
                ψ = @view cs_mp_dr.cell_infl[:, col]
                @test abs(sum(ψ)) < 1e-6
                @test isapprox(sqrt(sum(abs2, ψ)), cs_mp_dr.group_time_se[ci, ti]; atol=1e-12)
            end
        end
        ag_s_dr = aggte(cs_mp_dr; type=:simple)
        @test isapprox(cs_mp_dr.overall_att, ag_s_dr.overall_att; atol=1e-12)
        @test isapprox(cs_mp_dr.overall_se, ag_s_dr.overall_se; atol=1e-12)

        # Scale equivariance (y -> 100y + 50)
        pd_sc = _make_custom_did_panel(coh, 1:8,
            (u, t, g) -> 50.0 + 100.0 * (0.4 * u + 0.3 * t + ((g > 0 && t >= g) ? tau_true(g, t) : 0.0)))
        cs_sc = estimate_did(pd_sc, "outcome", "treat_time";
                             method=:callaway_santanna, base_period=:universal, seed=7)
        a1 = aggte(cs_or; type=:dynamic, min_e=0, max_e=4, seed=77, n_boot=200)
        a2 = aggte(cs_sc; type=:dynamic, min_e=0, max_e=4, seed=77, n_boot=200)
        @test isapprox(a2.att, 100.0 .* a1.att; atol=1e-8)
        @test isapprox(a2.overall_att, 100.0 * a1.overall_att; atol=1e-8)
    end

    # =========================================================================
    # Pillar 4: Compact MC SE calibration for aggte(:simple) & aggte(:group)
    # =========================================================================
    @testset "MC SE calibration for aggte(:simple) & (:group) with random cohorts" begin
        rng = Xoshiro(11841)
        R_mc = 100
        N_tot, T_p = 90, 6
        s_est = Vector{Float64}(undef, R_mc)
        s_se = Vector{Float64}(undef, R_mc)
        g_est = Vector{Float64}(undef, R_mc)
        g_se = Vector{Float64}(undef, R_mc)
        for rep in 1:R_mc
            u_draw = rand(rng, N_tot)
            coh = [u < 1/3 ? 0 : (u < 2/3 ? 3 : 5) for u in u_draw]
            coh[1] = 0; coh[2] = 3; coh[3] = 5
            gid = repeat(1:N_tot, inner=T_p)
            tid = repeat(1:T_p, N_tot)
            alpha = repeat(randn(rng, N_tot) .* 0.4, inner=T_p)
            y = Vector{Float64}(undef, N_tot * T_p)
            tr = Vector{Float64}(undef, N_tot * T_p)
            for idx in eachindex(gid)
                c = coh[gid[idx]]
                tr[idx] = Float64(c)
                te = (c == 3 && tid[idx] >= 3) ? 1.0 : ((c == 5 && tid[idx] >= 5) ? 5.0 : 0.0)
                y[idx] = alpha[idx] + 0.1 * tid[idx] + te + 0.25 * randn(rng)
            end
            pd = xtset(DataFrame(id=gid, t=tid, y=y, treat=tr), :id, :t)
            r_cs = estimate_did(pd, :y, :treat; method=:callaway_santanna,
                                cband=false, base_period=:universal, n_boot=1, seed=rep)
            ag_s = aggte(r_cs; type=:simple, cband=false)
            ag_g = aggte(r_cs; type=:group, cband=false)
            s_est[rep] = ag_s.overall_att
            s_se[rep] = ag_s.overall_se
            g_est[rep] = ag_g.overall_att
            g_se[rep] = ag_g.overall_se
        end
        @test abs(mean(s_se) - std(s_est)) / std(s_est) < 0.25
        @test abs(mean(g_se) - std(g_est)) / std(g_est) < 0.25
    end

    # =========================================================================
    # Pillar 2 & 3: Unified :calendar group_time_att axis & unbalanced / edge cases
    # =========================================================================
    @testset "Unified :calendar axis across CS, BJS, SA, dCDH & unbalanced panel" begin
        coh = vcat(fill(4, 15), fill(6, 15), zeros(Int, 15))
        tau_fn(g, t) = g == 4 ? 2.0 : (g == 6 ? 4.0 : 0.0)
        pd_u = _make_custom_did_panel(coh, 1:8,
            (u, t, g) -> 0.3 * u + 0.2 * t + ((g > 0 && t >= g) ? tau_fn(g, t) : 0.0))

        for meth in (:callaway_santanna, :bjs, :sun_abraham, :did_multiplegt)
            kw = meth === :did_multiplegt ? (; n_boot=10, seed=55) : (;)
            r = estimate_did(pd_u, "outcome", "treat_time";
                             method=meth, leads=2, horizon=4, kw...)
            @test r.group_time_axis === :calendar
            @test r.all_times == collect(1:8)
            @test size(r.group_time_att) == (2, 8)
            @test size(r.cell_ng) == (2, 8)
            @test isapprox(r.group_time_att[1, 4], 2.0; atol=1e-10) # g=4, t=4
            @test isapprox(r.group_time_att[1, 7], 2.0; atol=1e-10) # g=4, t=7
            @test isapprox(r.group_time_att[2, 6], 4.0; atol=1e-10) # g=6, t=6
            @test isapprox(r.group_time_att[2, 8], 4.0; atol=1e-10) # g=6, t=8
            @test r.band_type === (meth === :callaway_santanna ? :uniform : :pointwise)
        end

        # SA :not_yet_treated branch also emits :calendar axis
        sa_nyt = estimate_did(pd_u, "outcome", "treat_time";
                              method=:sun_abraham, control_group=:not_yet_treated,
                              leads=2, horizon=4)
        @test sa_nyt.group_time_axis === :calendar
        @test sa_nyt.all_times == collect(1:8)
        @test size(sa_nyt.group_time_att) == (2, 8)
        @test isapprox(sa_nyt.group_time_att[2, 6], 4.0; atol=1e-10)

        # Biennial panel (dt=2) aligns calendar columns for CS, SA, BJS, dCDH
        pd_bi = _make_custom_did_panel(vcat(fill(2004, 10), fill(2006, 10), zeros(Int, 10)),
            [2000, 2002, 2004, 2006, 2008],
            (u, t, g) -> 0.2 * u + 0.1 * t + ((g > 0 && t >= g) ? (g == 2004 ? 2.0 : 5.0) : 0.0))
        for meth in (:callaway_santanna, :bjs, :sun_abraham, :did_multiplegt)
            kw = meth === :did_multiplegt ? (; n_boot=10, seed=56) : (;)
            rb = estimate_did(pd_bi, "outcome", "treat_time";
                              method=meth, leads=1, horizon=2, kw...)
            @test rb.group_time_axis === :calendar
            @test rb.all_times == [2000, 2002, 2004, 2006, 2008]
            @test isapprox(rb.group_time_att[1, 3], 2.0; atol=1e-10) # g=2004, t=2004
            @test isapprox(rb.group_time_att[2, 4], 5.0; atol=1e-10) # g=2006, t=2006
        end

        # TWFE has no group_time_att matrix
        tw = estimate_did(pd_u, "outcome", "treat_time"; method=:twfe, leads=2, horizon=4)
        @test tw.group_time_axis === :none
        @test tw.all_times === nothing
        @test tw.group_time_se === nothing
        @test tw.cell_ng === nothing
        @test tw.cell_infl === nothing
        @test tw.band_type === :pointwise

        # Unbalanced panel (drop 3 observations from cohort 4 at t=7)
        df_unb = DataFrame(id=pd_u.group_id, t=pd_u.time_id,
                           y=pd_u.data[:, 1], treat=pd_u.data[:, 2])
        drop_rows = findall(i -> df_unb.id[i] in (1, 2, 3) && df_unb.t[i] == 7, 1:nrow(df_unb))
        df_unb = df_unb[setdiff(1:nrow(df_unb), drop_rows), :]
        cs_unb = estimate_did(xtset(df_unb, :id, :t), :y, :treat;
                              method=:callaway_santanna, base_period=:universal, seed=8)
        @test cs_unb.cell_ng[1, 7] == 12.0
        @test cs_unb.cell_ng[1, 4] == 15.0
        @test isapprox(aggte(cs_unb; type=:simple).overall_att, (15 * 4 * 2.0 + 12 * 2.0 + 15 * 3 * 4.0) / (60 + 12 + 45); atol=1e-10)
    end

    # =========================================================================
    # Pillar 2, 5 & 6: Reproducibility, StatsAPI, Display, Compat & Errors
    # =========================================================================
    @testset "Reproducibility, StatsAPI, Display, Compat Constructors & Validation" begin
        # Exact seed reproducibility on aggte
        a_r1 = aggte(cs_mp; type=:dynamic, cband=true, n_boot=300, seed=2027)
        a_r2 = aggte(cs_mp; type=:dynamic, cband=true, n_boot=300, seed=2027)
        @test a_r1.crit_value == a_r2.crit_value
        @test a_r1.ci_lower == a_r2.ci_lower
        @test a_r1.ci_upper == a_r2.ci_upper

        # cband toggle & conf_level monotonicity
        a_pw = aggte(cs_mp; type=:dynamic, cband=false, conf_level=0.90)
        @test a_pw.band_type === :pointwise
        @test a_r1.band_type === :uniform
        @test a_r1.crit_value > a_pw.crit_value
        ci95_unif = confint(a_r1; level=0.95)
        @test all(ci95_unif[:, 2] .- ci95_unif[:, 1] .> a_r1.ci_upper .- a_r1.ci_lower)
        ci95_pw = confint(a_pw; level=0.95)
        @test all(isapprox.((ci95_pw[:, 2] .- ci95_pw[:, 1]) ./ (2.0 .* a_pw.se), quantile(Normal(), 0.975); atol=1e-12))

        # Single active coordinate collapses to :pointwise
        a_1 = aggte(cs_mp; type=:dynamic, min_e=0, max_e=0, cband=true)
        @test a_1.band_type === :pointwise
        @test isapprox(a_1.crit_value, quantile(Normal(), 0.95); atol=1e-12)

        # StatsAPI & Display across all 4 types
        for tp in (:simple, :group, :calendar, :dynamic)
            ag = aggte(cs_mp; type=tp, n_boot=100, seed=300)
            @test nobs(ag) == cs_mp.n_obs
            @test coef(ag) === ag.att
            @test stderror(ag) === ag.se
            @test vcov(ag) === ag.vcov_mat
            @test StatsAPI.islinear(ag)
            @test default_ci_level(ag) == Float64(ag.conf_level)
            @test default_ci_level(DIDAggResult) == 0.90
            @test length(coefnames(ag)) == length(ag.att)
            s = sprint(show, ag)
            @test occursin("DiD Aggregation (aggte)", s)
            @test occursin("Band type", s)
        end

        # Backward-compatible DIDResult constructors (25-arg parameterized/unparameterized, 32-arg)
        tw = estimate_did(_MPDTA, "lemp", "first_treat"; method=:twfe, leads=2, horizon=2)
        r25_p = DIDResult{Float64}(
            tw.att, tw.se, tw.ci_lower, tw.ci_upper, tw.event_times, tw.reference_period,
            tw.group_time_att, tw.cohorts, tw.overall_att, tw.overall_se,
            tw.n_obs, tw.n_groups, tw.n_treated, tw.n_control,
            tw.method, tw.outcome_var, tw.treatment_var, tw.control_group,
            tw.cluster, tw.conf_level, tw.att_vcov, tw.base_period,
            tw.omitted, tw.depvar, tw.manifest)
        r25_u = DIDResult(
            tw.att, tw.se, tw.ci_lower, tw.ci_upper, tw.event_times, tw.reference_period,
            tw.group_time_att, tw.cohorts, tw.overall_att, tw.overall_se,
            tw.n_obs, tw.n_groups, tw.n_treated, tw.n_control,
            tw.method, tw.outcome_var, tw.treatment_var, tw.control_group,
            tw.cluster, tw.conf_level, tw.att_vcov, tw.base_period,
            tw.omitted, tw.depvar, tw.manifest)
        r32_u = DIDResult(
            cs_mp.att, cs_mp.se, cs_mp.ci_lower, cs_mp.ci_upper, cs_mp.event_times, cs_mp.reference_period,
            cs_mp.group_time_att, cs_mp.cohorts, cs_mp.overall_att, cs_mp.overall_se,
            cs_mp.n_obs, cs_mp.n_groups, cs_mp.n_treated, cs_mp.n_control,
            cs_mp.method, cs_mp.outcome_var, cs_mp.treatment_var, cs_mp.control_group,
            cs_mp.cluster, cs_mp.conf_level, cs_mp.att_vcov, cs_mp.base_period,
            cs_mp.omitted, cs_mp.depvar, cs_mp.band_type, cs_mp.crit_value,
            cs_mp.group_time_axis, cs_mp.all_times, cs_mp.group_time_se,
            cs_mp.cell_ng, cs_mp.cell_infl, cs_mp.manifest)
        @test r25_p.band_type === :pointwise && r25_u.band_type === :pointwise
        @test r25_p.group_time_axis === :none && r25_u.all_times === nothing
        @test r32_u.band_type === :uniform && r32_u.cell_infl === cs_mp.cell_infl

        # Input validation sweeps
        @test_throws ArgumentError aggte(cs_mp; type=:banana)
        @test_throws ArgumentError aggte(tw)
        @test_throws ArgumentError aggte(estimate_did(_MPDTA, "lemp", "first_treat"; method=:sun_abraham))
        @test_throws ArgumentError aggte(estimate_did(_MPDTA, "lemp", "first_treat"; method=:bjs))
        @test_throws ArgumentError aggte(estimate_did(_MPDTA, "lemp", "first_treat"; method=:did_multiplegt, n_boot=10, seed=1))
        @test_throws ArgumentError aggte(cs_mp; n_boot=0)
        @test_throws ArgumentError aggte(cs_mp; balance_e=-1)
        @test_throws ArgumentError aggte(cs_mp; balance_e=10)
        @test_throws ArgumentError aggte(cs_mp; min_e=2, max_e=0)
        @test_throws ArgumentError aggte(cs_mp; conf_level=1.5)
        @test_throws ArgumentError estimate_did(_MPDTA, "lemp", "first_treat"; method=:twfe, cband=true)
    end
end
