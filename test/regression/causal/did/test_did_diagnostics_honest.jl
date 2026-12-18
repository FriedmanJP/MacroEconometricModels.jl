# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Statistics, LinearAlgebra, DataFrames
using MacroEconometricModels

include(joinpath(@__DIR__, "did_helpers.jl"))

@testset "Difference-in-Differences: Event Study, Diagnostics & HonestDiD" begin

    # =========================================================================
    # Event Study LP, LP-DiD, and CG-C2 / BONUS-CG-01 / L42
    # =========================================================================
    @testset "Event Study LP & LP-DiD basics" begin
        pd, _ = _make_did_panel(seed=400, n_units=60, n_periods=25)
        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=5,
                                        leads=3, lags=2, cluster=:unit)
        @test eslp isa EventStudyLP{Float64}
        @test eslp.clean_controls == false && eslp.outcome_var == "outcome"
        @test eslp.treatment_var == "treat_time" && eslp.leads == 3 && eslp.lags == 2
        @test eslp.horizon == 5 && eslp.n_groups == 60 && eslp.cluster == :unit
        @test eslp.reference_period == -1 && eslp.event_times == collect(-3:5)
        ref_idx = findfirst(==(-1), eslp.event_times)
        @test eslp.coefficients[ref_idx] == 0.0 && eslp.se[ref_idx] == 0.0
        @test length(eslp.B) == length(eslp.residuals_per_h) == length(eslp.vcov) == length(eslp.T_eff) == 9
        @test all(eslp.ci_lower .<= eslp.coefficients .<= eslp.ci_upper)
        @test nobs(eslp) == eslp.n_obs && coef(eslp) === eslp.coefficients && stderror(eslp) === eslp.se
        s = sprint(show, eslp)
        @test occursin("Event Study LP", s) && occursin("Dynamic Treatment Effects", s)

        lpdid = estimate_did_lp(pd, "outcome", "treat_time"; horizon=5, leads=3, y_lags=2, cluster=:unit)
        @test lpdid isa LPDiDResult{Float64} && lpdid.specification == :absorbing
        @test length(lpdid.coefficients) == length(lpdid.event_times) && all(lpdid.se .>= 0)
        @test occursin("LP-DiD", sprint(show, lpdid))
        # L42: test_pretrend & sensitivity_honest_did dispatches on LPDiDResult
        pt_lpd = test_pretrend(lpdid)
        @test pt_lpd isa PretrendTestResult{Float64} && pt_lpd.statistic >= 0 && 0 <= pt_lpd.pvalue <= 1
        hd_lpd = sensitivity_honest_did(lpdid; Mbar=0.5)
        @test hd_lpd isa HonestDiDResult{Float64} && length(hd_lpd.post_event_times) >= 1

        # Covariates on EventStudyLP & LP-DiD
        rng = Xoshiro(7070)
        e7 = 0.5 .* randn(rng, 30, 20); x7 = randn(rng, 30, 20); a7 = randn(rng, 30)
        pd_cv = _make_custom_did_panel(vcat(fill(8, 10), zeros(Int, 20)), 1:20,
            (u, t, g) -> a7[u] + 0.1 * t + ((g > 0 && t >= g) ? 2.0 : 0.0) + e7[u, t];
            cov_fn=(u, t, g) -> x7[u, t])
        @test estimate_did_event_study(pd_cv, "outcome", "treat_time"; horizon=5, leads=2, lags=2,
                                       covariates=["x"], cluster=:unit) isa EventStudyLP{Float64}
        @test estimate_did_lp(pd_cv, "outcome", "treat_time"; horizon=5, leads=2,
                              covariates=["x"], cluster=:unit) isa LPDiDResult{Float64}
    end

    @testset "EventStudyLP pre-trend recovery & clean future controls (CG-C2, BONUS-CG-01)" begin
        # CG-C2: +5/period linear pre-trend on treated units with default lags=4 must NOT be
        # annihilated by outcome lags (LHS Y_{t+h}-Y_{t-1} spans lags when h < -1).
        coh_pt = vcat(fill(10, 20), zeros(Int, 20))
        pd_pt = _make_custom_did_panel(coh_pt, 1:18,
            (u, t, g) -> 0.5 * u + 0.2 * t + (g > 0 ? 5.0 * t : 0.0))
        es_pt = estimate_did_event_study(pd_pt, "outcome", "treat_time"; leads=3, horizon=3, lags=4)
        @test isapprox(es_pt.coefficients[findfirst(==(-3), es_pt.event_times)], -10.0; atol=1e-10)
        @test isapprox(es_pt.coefficients[findfirst(==(-2), es_pt.event_times)], -5.0; atol=1e-10)
        rng = Xoshiro(8020)
        e_pt = 0.2 .* randn(rng, 40, 18)
        pd_pt_n = _make_custom_did_panel(coh_pt, 1:18,
            (u, t, g) -> 0.5 * u + 0.2 * t + (g > 0 ? 5.0 * t : 0.0) + e_pt[u, t])
        es_pt_n = estimate_did_event_study(pd_pt_n, "outcome", "treat_time"; leads=3, horizon=3, lags=4)
        @test test_pretrend(es_pt_n).pvalue < 1e-6

        # BONUS-CG-01: All-positive staggered DGP (g=5 τ=+2, g=7 τ=+10, NO never-treated).
        # Controls switching during t+1..t+h must be excluded so h=2,3 NEVER sign-flip to -8.0.
        coh_b1 = vcat(fill(5, 10), fill(7, 10))
        pd_b1 = _make_custom_did_panel(coh_b1, 1:12,
            (u, t, g) -> 0.3 * u + 0.2 * t + (t >= g ? (g == 5 ? 2.0 : 10.0) : 0.0))
        es_b1 = estimate_did_event_study(pd_b1, "outcome", "treat_time"; leads=2, horizon=3, lags=0)
        @test isapprox(es_b1.coefficients[findfirst(==(0), es_b1.event_times)], 2.0; atol=1e-10)
        @test isapprox(es_b1.coefficients[findfirst(==(1), es_b1.event_times)], 2.0; atol=1e-10)
        @test isnan(es_b1.coefficients[findfirst(==(2), es_b1.event_times)])
        @test isnan(es_b1.coefficients[findfirst(==(3), es_b1.event_times)])
        # Adding 10 never-treated units gives clean controls to BOTH g=5 (τ=+2) and g=7 (τ=+10)
        # at h=2,3 (excluding g=7 as a control for g=5), recovering exact symmetric ATT = (2+10)/2 = 6.0
        # (whereas uncleaned controls contaminated g=5 by -5.0, giving ~2.6).
        coh_b2 = vcat(fill(5, 10), fill(7, 10), zeros(Int, 10))
        pd_b2 = _make_custom_did_panel(coh_b2, 1:12,
            (u, t, g) -> 0.3 * u + 0.2 * t + ((g > 0 && t >= g) ? (g == 5 ? 2.0 : 10.0) : 0.0))
        es_b2 = estimate_did_event_study(pd_b2, "outcome", "treat_time"; leads=2, horizon=3, lags=0)
        @test isapprox(es_b2.coefficients[findfirst(==(2), es_b2.event_times)], 6.0; atol=1e-10)
        @test isapprox(es_b2.coefficients[findfirst(==(3), es_b2.event_times)], 6.0; atol=1e-10)
    end

    # =========================================================================
    # Bacon Decomposition
    # =========================================================================
    @testset "Bacon Decomposition" begin
        pd, te = _make_did_panel(seed=600)

        bd = bacon_decomposition(pd, "outcome", "treat_time")

        @test bd isa BaconDecomposition{Float64}

        # Weights sum to 1
        @test isapprox(sum(bd.weights), 1.0; atol=1e-8)

        # Has valid comparison types
        @test all(ct -> ct in (:earlier_vs_later, :later_vs_earlier, :treated_vs_untreated),
                  bd.comparison_type)

        # Should include at least a :later_vs_earlier or :earlier_vs_later (2 cohorts)
        has_timing_comp = any(ct -> ct in (:earlier_vs_later, :later_vs_earlier),
                              bd.comparison_type)
        @test has_timing_comp

        # All fields have consistent lengths
        n = length(bd.estimates)
        @test length(bd.weights) == n
        @test length(bd.comparison_type) == n
        @test length(bd.cohort_i) == n
        @test length(bd.cohort_j) == n

        # Overall ATT is the weighted average
        @test isapprox(bd.overall_att, sum(bd.estimates .* bd.weights); atol=1e-10)

        # Goodman-Bacon (2021) identity (T070): Σ weight·component == the static single-
        # coefficient TWFE β on D_it = 1{t >= treat_time} (exact for this balanced panel).
        # The old weights omitted the D̄(1-D̄) timing-window factors and violated this.
        gid = pd.group_id; tid = pd.time_id
        Dit = Float64[(pd.data[i, 2] > 0 && tid[i] >= pd.data[i, 2]) ? 1.0 : 0.0
                      for i in 1:pd.T_obs]
        y_dm = MacroEconometricModels._double_demean(pd.data[:, 1], gid, tid)
        D_dm = MacroEconometricModels._double_demean(Dit, gid, tid)
        beta_twfe = dot(D_dm, y_dm) / dot(D_dm, D_dm)
        @test isapprox(sum(bd.estimates .* bd.weights), beta_twfe; atol=1e-8)
        @test isapprox(bd.overall_att, beta_twfe; atol=1e-8)
        @test all(bd.weights .>= 0)                  # interior cohorts ⇒ no negative weights

        # Display
        io = IOBuffer()
        show(io, bd)
        s = String(take!(io))
        @test occursin("Goodman-Bacon", s)
        @test occursin("Weight", s)
    end

    # =========================================================================
    # Pre-trend test
    # =========================================================================
    @testset "Pre-trend test" begin
        pd, te = _make_did_panel(seed=700, n_units=60, n_periods=25)

        # Test on DIDResult
        did = estimate_did(pd, "outcome", "treat_time";
                           method=:twfe, leads=4, horizon=5)
        pt_did = test_pretrend(did)

        @test pt_did isa PretrendTestResult{Float64}
        @test pt_did.statistic >= 0
        @test 0 <= pt_did.pvalue <= 1
        @test pt_did.df >= 0
        @test pt_did.test_type in (:f_test, :wald)
        @test length(pt_did.pre_coefficients) == pt_did.df || pt_did.df == 0

        # With the DGP having parallel trends by construction (no pre-treatment effect),
        # p-value should generally be high (not always, but let's not make this too strict)
        # Just check it doesn't error

        # Display
        io = IOBuffer()
        show(io, pt_did)
        s = String(take!(io))
        @test occursin("Pre-Trend Test", s)

        # Test on EventStudyLP
        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=5,
                                        leads=4, lags=2)
        pt_lp = test_pretrend(eslp)

        @test pt_lp isa PretrendTestResult{Float64}
        @test pt_lp.statistic >= 0
        @test 0 <= pt_lp.pvalue <= 1
    end

    # =========================================================================
    # Negative weight check (CG-C1 exact de Chaisemartin-D'Haultfoeuille 2020)
    # =========================================================================
    @testset "Negative weight check (CG-C1)" begin
        pd, _ = _make_did_panel(seed=800)
        nw = test_negative_weights(pd, "treat_time")
        @test nw isa NegativeWeightResult{Float64}
        @test isapprox(sum(nw.weights), 1.0; atol=1e-10)
        @test length(nw.cohort_time_pairs) == length(nw.weights)
        @test occursin("Negative Weight", sprint(show, nw))

        # Exact dCDH (2020) Thm 1 oracle: 10 units g=2, 10 units g=9, 1 never-treated, t=1..10.
        # Early cohort g=2 at t=9,10 has two-way residual -23/70 and exact weight -69/235.
        coh_nw = vcat(fill(2, 10), fill(9, 10), [0])
        tau_fn(g, t) = g == 2 ? (t >= 9 ? 10.0 : 1.0) : (g == 9 && t >= 9 ? 1.0 : 0.0)
        pd_nw = _make_custom_did_panel(coh_nw, 1:10,
            (u, t, g) -> 0.4 * u + 0.2 * t + ((g > 0 && t >= g) ? tau_fn(g, t) : 0.0))
        nw_ex = test_negative_weights(pd_nw, "treat_time")
        @test nw_ex.has_negative_weights == true
        @test nw_ex.n_negative == 2
        @test isapprox(sum(nw_ex.weights), 1.0; atol=1e-12)
        @test isapprox(nw_ex.total_negative_weight, -138 / 235; atol=1e-10)
        w_dict = Dict(zip(nw_ex.cohort_time_pairs, nw_ex.weights))
        @test isapprox(w_dict[(2, 9)], -69 / 235; atol=1e-10)
        @test isapprox(w_dict[(2, 10)], -69 / 235; atol=1e-10)
        # Exact TWFE decomposition identity: β_TWFE == Σ W_{g,t} τ(g,t) (< 0 despite all τ > 0!)
        Dit = Float64[(pd_nw.data[i, 2] > 0 && pd_nw.time_id[i] >= pd_nw.data[i, 2]) ? 1.0 : 0.0
                      for i in 1:pd_nw.T_obs]
        y_dm = MacroEconometricModels._double_demean(pd_nw.data[:, 1], pd_nw.group_id, pd_nw.time_id)
        D_dm = MacroEconometricModels._double_demean(Dit, pd_nw.group_id, pd_nw.time_id)
        beta_twfe = dot(D_dm, y_dm) / dot(D_dm, D_dm)
        tau_vec = [tau_fn(g, t) for (g, t) in nw_ex.cohort_time_pairs]
        @test isapprox(dot(nw_ex.weights, tau_vec), beta_twfe; atol=1e-10)
        @test beta_twfe < -3.0  # negative TWFE despite strictly positive ATT(g,t) >= 1.0!

        # Single-cohort DiD must have strictly non-negative weights summing to 1
        pd_1c = _make_custom_did_panel(vcat(fill(5, 10), zeros(Int, 10)), 1:10, (u, t, g) -> 0.0)
        nw_1c = test_negative_weights(pd_1c, "treat_time")
        @test nw_1c.has_negative_weights == false && nw_1c.n_negative == 0
        @test isapprox(sum(nw_1c.weights), 1.0; atol=1e-12)
    end

    # =========================================================================
    # Pre-trend MC size & power + edge cases + Bacon single cohort
    # =========================================================================
    @testset "Pre-trend MC size/power, edge cases & Bacon single cohort" begin
        pd, _ = _make_did_panel(seed=1800)
        pt_no_pre = test_pretrend(estimate_did(pd, "outcome", "treat_time"; method=:twfe, leads=0, horizon=3))
        @test pt_no_pre isa PretrendTestResult{Float64} && pt_no_pre.df == 0

        pd_single, _ = _make_did_panel(seed=1900, n_cohorts=1, n_units=30)
        bd_single = bacon_decomposition(pd_single, "outcome", "treat_time")
        @test all(==( :treated_vs_untreated ), bd_single.comparison_type)
        @test isapprox(sum(bd_single.weights), 1.0; atol=1e-8)

        # Compact MC: test_pretrend size under H0 (parallel trends) & power under H1 (pre-trend)
        rng = Xoshiro(8400)
        R_mc = 50
        coh_mc = vcat(fill(5, 20), zeros(Int, 20))
        rej_h0 = 0; rej_h1 = 0
        for _ in 1:R_mc
            eps_mc = randn(rng, 40, 7)
            pd0 = _make_custom_did_panel(coh_mc, 1:7,
                (u, t, g) -> 0.2 * u + 0.1 * t + ((g > 0 && t >= g) ? 1.5 : 0.0) + eps_mc[u, t])
            pd1 = _make_custom_did_panel(coh_mc, 1:7,
                (u, t, g) -> 0.2 * u + 0.1 * t + (g > 0 ? 0.8 * t : 0.0) + eps_mc[u, t])
            test_pretrend(estimate_did(pd0, "outcome", "treat_time"; method=:twfe, leads=3, horizon=2)).pvalue < 0.05 && (rej_h0 += 1)
            test_pretrend(estimate_did(pd1, "outcome", "treat_time"; method=:twfe, leads=3, horizon=2)).pvalue < 0.05 && (rej_h1 += 1)
        end
        @test rej_h0 / R_mc <= 0.20
        @test rej_h1 / R_mc >= 0.90
    end

    # =========================================================================
    # Phase 2: HonestDiD sensitivity analysis
    # =========================================================================
    @testset "HonestDiD" begin
        pd, te = _make_did_panel(seed=2400, n_units=60, n_periods=20)

        # Test with DIDResult (default restriction = :rm)
        did = estimate_did(pd, "outcome", "treat_time";
                           method=:callaway_santanna, leads=3, horizon=5)
        hd = sensitivity_honest_did(did; Mbar=1.0, conf_level=0.95)

        @test hd isa HonestDiDResult{Float64}
        @test hd.Mbar == 1.0
        @test hd.conf_level == 0.95
        @test hd.restriction == :rm
        @test hd.method == :arp_hybrid
        @test hd.breakdown_value >= 0

        # Post-event times should be non-negative
        @test all(hd.post_event_times .>= 0)
        @test length(hd.post_event_times) >= 1

        # Consistent lengths
        n_post = length(hd.post_event_times)
        @test length(hd.robust_ci_lower) == n_post
        @test length(hd.robust_ci_upper) == n_post
        @test length(hd.original_ci_lower) == n_post
        @test length(hd.original_ci_upper) == n_post
        @test length(hd.post_att) == n_post

        # Robust CIs contain the identified set around the point estimates
        @test all(hd.robust_ci_lower .<= hd.post_att)
        @test all(hd.robust_ci_upper .>= hd.post_att)
        @test all(hd.robust_ci_upper .- hd.robust_ci_lower .>=
                  hd.original_ci_upper .- hd.original_ci_lower .- 1e-10)

        # With Mbar=0 the Delta^RM robust CI collapses to the conventional CI
        hd0 = sensitivity_honest_did(did; restriction=:rm, Mbar=0.0)
        for i in 1:length(hd0.post_event_times)
            @test isapprox(hd0.robust_ci_lower[i], hd0.original_ci_lower[i]; atol=1e-10)
            @test isapprox(hd0.robust_ci_upper[i], hd0.original_ci_upper[i]; atol=1e-10)
        end

        # Nesting: robust CIs widen with Mbar
        hd2 = sensitivity_honest_did(did; restriction=:rm, Mbar=2.0)
        @test all(hd2.robust_ci_lower .<= hd.robust_ci_lower .+ 1e-10)
        @test all(hd2.robust_ci_upper .>= hd.robust_ci_upper .- 1e-10)

        # Delta^SD FLCI path on the same result
        hd_sd = sensitivity_honest_did(did; restriction=:sd, M=0.01)
        @test hd_sd.restriction == :sd
        @test hd_sd.method == :flci
        @test hd_sd.M == 0.01
        # T159: kept — excludes the -Inf-lower escape hatch of the containment pin.
        @test all(isfinite.(hd_sd.robust_ci_lower))
        # T159: FLCI is centered at the estimate — the robust CI must contain it
        # (a mis-centered CI is finite but wrong; isfinite alone can't catch it).
        @test all(hd_sd.robust_ci_lower .<= hd_sd.post_att .<= hd_sd.robust_ci_upper)
        @test all(hd_sd.robust_ci_upper .> hd_sd.robust_ci_lower)

        # Display
        io = IOBuffer()
        show(io, hd)
        s = String(take!(io))
        @test occursin("Honest DiD", s)
        @test occursin("Breakdown", s)
        io2 = IOBuffer()
        show(io2, hd_sd)
        @test occursin("FLCI", String(take!(io2)))
    end

    # =========================================================================
    # Phase 2: HonestDiD with EventStudyLP
    # =========================================================================
    @testset "HonestDiD with EventStudyLP" begin
        pd, te = _make_did_panel(seed=2500, n_units=60, n_periods=25)

        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=5,
                                        leads=3, lags=2)
        hd_lp = sensitivity_honest_did(eslp; Mbar=0.5)

        @test hd_lp isa HonestDiDResult{Float64}
        @test hd_lp.Mbar == 0.5
        @test length(hd_lp.post_event_times) >= 1
        @test hd_lp.breakdown_value >= 0

        # Robust CIs wider than original
        for i in 1:length(hd_lp.post_event_times)
            @test hd_lp.robust_ci_lower[i] <= hd_lp.original_ci_lower[i] + 1e-10
            @test hd_lp.robust_ci_upper[i] >= hd_lp.original_ci_upper[i] - 1e-10
        end
    end

    @testset "sensitivity_honest_did excludes e=-1 under :varying and says so (#599)" begin
        pd = _MPDTA
        did_v = estimate_did(pd, "lemp", "first_treat"; method=:callaway_santanna,
                             leads=3, horizon=3, control_group=:never_treated,
                             base_period=:varying)
        did_u = estimate_did(pd, "lemp", "first_treat"; method=:callaway_santanna,
                             leads=3, horizon=3, control_group=:never_treated,
                             base_period=:universal)

        # RR normalizes every pre-period against ONE reference; a varying base does not
        # provide one, so e=-1 is excluded — but the user must be told, because
        # test_pretrend keeps it and the two then disagree on the pre-period set.
        hv = @test_logs (:warn, r"base_period=:varying") match_mode = :any sensitivity_honest_did(
            did_v; restriction=:rm, Mbar=1.0)
        @test all(isfinite, hv.robust_ci_lower) && all(isfinite, hv.robust_ci_upper)
        # T159: robust CI contains the post ATTs and nests the conventional CI
        # (mpdta real data, verified empirically; mirrors the HonestDiD testset).
        @test all(hv.robust_ci_lower .<= hv.post_att .<= hv.robust_ci_upper)
        @test all(hv.robust_ci_upper .- hv.robust_ci_lower .>=
                  hv.original_ci_upper .- hv.original_ci_lower .- 1e-10)

        # num_pre is not a field of HonestDiDResult; read it off the assembler.
        assemble = MacroEconometricModels._honest_assemble
        p_v = assemble(did_v.att, did_v.se, did_v.event_times,
                       did_v.reference_period, did_v.att_vcov)[3]
        @test p_v == count(<(0), did_v.event_times) - 1
        @test test_pretrend(did_v).df == count(<(0), did_v.event_times)
        @test p_v == test_pretrend(did_v).df - 1            # the documented disagreement

        # :universal has a common normalization: no warning, and the two agree.
        hu = sensitivity_honest_did(did_u; restriction=:rm, Mbar=1.0)
        p_u = assemble(did_u.att, did_u.se, did_u.event_times,
                       did_u.reference_period, did_u.att_vcov)[3]
        @test p_u == test_pretrend(did_u).df
        @test all(isfinite, hu.robust_ci_lower) && all(isfinite, hu.robust_ci_upper)
        # T159: robust CI contains the post ATTs and nests the conventional CI
        # (mpdta real data, verified empirically; mirrors the HonestDiD testset).
        @test all(hu.robust_ci_lower .<= hu.post_att .<= hu.robust_ci_upper)
        @test all(hu.robust_ci_upper .- hu.robust_ci_lower .>=
                  hu.original_ci_upper .- hu.original_ci_lower .- 1e-10)
    end

    @testset "DiD covariance aggregation & pre-trend Wald (T068/T069)" begin
        pd, te = _make_did_panel(seed=3100, n_units=90, n_periods=20)

        # ----- TWFE: att_vcov populated from the pooled clustered vcov -----
        did = estimate_did(pd, "outcome", "treat_time"; method=:twfe, leads=3, horizon=4)
        V = vcov(did)                                  # StatsAPI.vcov -> att_vcov
        @test V isa Matrix{Float64}
        @test V === did.att_vcov
        E = length(did.event_times)
        @test size(V) == (E, E)
        @test isapprox(V, V'; atol=1e-10)                                   # symmetric
        @test minimum(eigvals(Symmetric(V))) > -1e-8                        # PSD up to FP
        @test isapprox(sqrt.(max.(diag(V), 0.0)), did.se; atol=1e-10)       # diag == se²

        # overall_se == covariance contrast sqrt(w'V_post w) (NOT the old sqrt(Σse²)/n_post)
        post_idx = findall(>=(0), did.event_times)
        np = length(post_idx)
        w = fill(1.0 / np, np)
        Vpost = V[post_idx, post_idx]
        @test isapprox(did.overall_se, sqrt(max(dot(w, Vpost * w), 0.0)); atol=1e-10)
        # off-diagonal covariance is genuinely present (shared controls) → fix is load-bearing
        @test any(abs.(Vpost .- Diagonal(diag(Vpost))) .> 1e-8)

        # ----- Pre-trend joint Wald uses the full covariance b' V_pre⁻¹ b -----
        pt = test_pretrend(did)
        @test pt.test_type == :wald
        # T159: kept — the exact Wald reconstruction below fails on any non-finite
        # value; this pre-guards the reference comparison.
        @test pt.statistic >= 0 && isfinite(pt.statistic)
        pre_mask = (did.event_times .< 0) .& (did.event_times .!= did.reference_period)
        b = did.att[pre_mask]
        Vpre = Symmetric((V[pre_mask, pre_mask] .+ V[pre_mask, pre_mask]') ./ 2)
        wald_ref = dot(b, MacroEconometricModels.robust_inv(Vpre; silent=true) * b)
        @test isapprox(pt.statistic, wald_ref; atol=1e-8)
        # differs from the diagonal-only Σ(b/se)² form under cross-horizon covariance
        diag_wald = sum((b ./ did.se[pre_mask]) .^ 2)
        @test !isapprox(pt.statistic, diag_wald; rtol=1e-3)

        # ----- dCDH: empirical bootstrap covariance stored; diag == bootstrap se² -----
        dcdh = estimate_did(pd, "outcome", "treat_time"; method=:did_multiplegt,
                            leads=3, horizon=4, n_boot=200, rng=Xoshiro(1234))
        Vd = vcov(dcdh)
        @test Vd isa Matrix{Float64}
        @test isapprox(Vd, Vd'; atol=1e-10)
        @test isapprox(sqrt.(max.(diag(Vd), 0.0)), dcdh.se; atol=1e-10)
        # T159: overall SE == covariance contrast sqrt(w'V_post w) exactly: dCDH
        # stores att_vcov = cov(boot) and overall_se = std(per-draw means), which
        # coincide algebraically (same /(B-1) denominator). Verified diff = 0.0.
        post_idx_d = findall(>=(0), dcdh.event_times)
        vp_d = post_idx_d[dcdh.se[post_idx_d] .> 0]
        wd = fill(1.0 / length(vp_d), length(vp_d))
        @test isapprox(dcdh.overall_se, sqrt(max(dot(wd, Vd[vp_d, vp_d] * wd), 0.0)); atol=1e-10)

        # ----- Pre-trend fallback: att_vcov === nothing → diagonal Wald (graceful) -----
        r0 = DIDResult{Float64}([0.3, -0.2, 0.0, 1.0, 1.2],
                                [0.1, 0.15, 0.0, 0.3, 0.3],
                                zeros(5), zeros(5), [-3, -2, -1, 0, 1], -1,
                                nothing, nothing, 1.0, 0.2, 100, 20, 10, 10,
                                :twfe, "y", "d", :never_treated, :unit, 0.95,
                                nothing, :universal, fill(false, 5), "y", nothing)
        @test r0.att_vcov === nothing                                       # outer ctor default
        @test vcov(r0) === nothing
        pt0 = test_pretrend(r0)
        @test pt0.test_type == :wald
        @test pt0.df == 2
        @test isapprox(pt0.statistic, (0.3 / 0.1)^2 + (0.2 / 0.15)^2; atol=1e-10)
    end


    # =========================================================================
    # T089 (#188) M-33: absorbed-FE dof in the DiD cluster correction
    # =========================================================================

    @testset "T089 M-33: _cluster_vcov n_absorbed kwarg" begin
        rng = Random.Xoshiro(18937)
        N = 90; K = 2
        X = randn(rng, N, K)
        resid = randn(rng, N)
        cluster_ids = repeat(1:9, inner=10)

        V0 = MacroEconometricModels._cluster_vcov(X, resid, cluster_ids)
        n_abs = 6
        V1 = MacroEconometricModels._cluster_vcov(X, resid, cluster_ids; n_absorbed=n_abs)

        ratio = (N - K) / (N - K - n_abs)
        @test V1 ≈ V0 .* ratio atol = 1e-12
        @test all(diag(V1) .> diag(V0))
    end


    # =========================================================================
    # T064 (#163): Rambachan-Roth honest DiD — core (betahat, sigma) method
    # =========================================================================

    @testset "HonestDiD RR (betahat/sigma core)" begin
        betahat = [0.05, -0.10, 0.08, 0.15, 0.25, 0.30]  # 3 pre, 3 post
        sigma = [0.01 * 0.5^abs(i - j) for i in 1:6, j in 1:6]

        @testset "Delta^SD FLCI matches R HonestDiD" begin
            # R HonestDiD::.findOptimalFLCI_helper on (betahat, sigma), alpha=0.05.
            # R's folded-normal cv is simulated with 1e6 draws (MC noise ~2e-3);
            # ours is exact via NoncentralChisq — compare at atol 5e-3.
            r_flci_e1 = Dict(0.0  => (-0.0746475725, 0.3160442338),
                             0.02 => (-0.1018395313, 0.3270227396),
                             0.05 => (-0.1778374773, 0.3638093457))
            for (M, (lb, ub)) in r_flci_e1
                r = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                               restriction=:sd, M=M, conf_level=0.95)
                @test r.ci_lower ≈ lb atol = 5e-3
                @test r.ci_upper ≈ ub atol = 5e-3
                @test r.method == :flci
            end
            r_flci_e2 = Dict(0.0  => (0.0073599200, 0.4847787921),
                             0.02 => (-0.0655127233, 0.5344024372))
            for (M, (lb, ub)) in r_flci_e2
                r = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                               restriction=:sd, M=M, l_vec=[0.0, 1.0, 0.0],
                               conf_level=0.95)
                @test r.ci_lower ≈ lb atol = 5e-3
                @test r.ci_upper ≈ ub atol = 5e-3
            end
            # FLCI half-length is nondecreasing in M
            hls = [sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                              restriction=:sd, M=M).ci_upper -
                   sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                              restriction=:sd, M=M).ci_lower for M in (0.0, 0.02, 0.05)]
            @test hls[1] <= hls[2] + 1e-8 && hls[2] <= hls[3] + 1e-8
        end

        @testset "Delta^RM identified set matches R HonestDiD exactly" begin
            # R HonestDiD::.compute_IDset_DeltaRM (union of LPs) — closed form here
            MEM = MacroEconometricModels
            for (Mb, lb, ub) in ((0.5, 0.06, 0.24), (1.0, -0.03, 0.33), (2.0, -0.21, 0.51))
                idlb, idub = MEM._deltarm_identified_set(betahat, 3, 3; Mbar=Mb)
                @test idlb ≈ lb atol = 1e-10
                @test idub ≈ ub atol = 1e-10
            end
            for (Mb, lb, ub) in ((0.5, 0.03, 0.57), (1.0, -0.24, 0.84))
                idlb, idub = MEM._deltarm_identified_set(betahat, 3, 3; Mbar=Mb,
                                                         l_vec=[0.0, 0.0, 1.0])
                @test idlb ≈ lb atol = 1e-10
                @test idub ≈ ub atol = 1e-10
            end
        end

        @testset "Conventional CI matches R constructOriginalCS" begin
            r = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0, conf_level=0.95)
            @test r.original_ci_lower ≈ -0.0459963985 atol = 1e-8
            @test r.original_ci_upper ≈ 0.3459963985 atol = 1e-8
            # The delta-CI interim must CONTAIN the identified set
            MEM = MacroEconometricModels
            idlb, idub = MEM._deltarm_identified_set(betahat, 3, 3; Mbar=1.0)
            @test r.ci_lower <= idlb && r.ci_upper >= idub
            # Default conf_level is 0.90 (DEFAULT_CI_MICRO)
            r90 = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            r90_explicit = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0, conf_level=0.90)
            @test r90.original_ci_lower ≈ r90_explicit.original_ci_lower atol = 1e-12
            @test r90.original_ci_upper ≈ r90_explicit.original_ci_upper atol = 1e-12
            @test r90.original_ci_lower > r.original_ci_lower
            @test r90.original_ci_upper < r.original_ci_upper
        end

        @testset "Pre-period dependence (M-01 regression catcher)" begin
            b2 = copy(betahat); b2[2] += 0.5
            for restriction in (:rm, :sd)
                kw = restriction == :rm ? (Mbar=1.0,) : (M=0.02,)
                r1 = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                restriction=restriction, kw...)
                r2 = sensitivity_honest_did(b2, sigma; num_pre=3, num_post=3,
                                restriction=restriction, kw...)
                @test !isapprox(r1.ci_lower, r2.ci_lower; atol=1e-6) ||
                      !isapprox(r1.ci_upper, r2.ci_upper; atol=1e-6)
            end
        end

        @testset "Delta^RM scale covariance (Mbar dimensionless)" begin
            c = 3.0
            r1 = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            r2 = sensitivity_honest_did(c .* betahat, c^2 .* sigma; num_pre=3, num_post=3,
                            restriction=:rm, Mbar=1.0)
            @test r2.ci_lower ≈ c * r1.ci_lower atol = 1e-8
            @test r2.ci_upper ≈ c * r1.ci_upper atol = 1e-8
            @test r2.breakdown ≈ r1.breakdown atol = 1e-6
        end

        @testset "Breakdown value brackets zero-crossing" begin
            # Fixture whose conventional CI excludes zero
            b_sig = [0.05, -0.10, 0.08, 0.5, 0.6, 0.7]
            r = sensitivity_honest_did(b_sig, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            bd = r.breakdown
            # T159: kept — the over/under bracketing below pins bd to ±1e-3 of the
            # true zero-crossing (a wrong-but-finite bd fails it); this pre-guards
            # the Mbar=bd±1e-3 constructions.
            @test bd > 0 && isfinite(bd)  # T159: (see bracketing note above)
            r_over = sensitivity_honest_did(b_sig, sigma; num_pre=3, num_post=3,
                                restriction=:rm, Mbar=bd + 1e-3)
            r_under = sensitivity_honest_did(b_sig, sigma; num_pre=3, num_post=3,
                                 restriction=:rm, Mbar=max(bd - 1e-3, 0.0))
            @test r_over.ci_lower <= 0.0 <= r_over.ci_upper
            @test !(r_under.ci_lower <= 0.0 <= r_under.ci_upper)
        end

        @testset "Folded-normal critical value" begin
            MEM = MacroEconometricModels
            @test MEM._fold_normal_cv(0.0, 0.05) ≈ 1.959963984540054 atol = 1e-10  # z_{0.975}
            @test MEM._fold_normal_cv(1.0, 0.05) > MEM._fold_normal_cv(0.0, 0.05)
        end

        @testset "FLCI sign symmetry (M26) & Input validation (L38)" begin
            for lvec in ([1.0, 0.0, 0.0], [1.0, -1.0, 0.0])
                rp = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                            restriction=:sd, M=0.05, l_vec=lvec, conf_level=0.95)
                rn = sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                            restriction=:sd, M=0.05, l_vec=-lvec, conf_level=0.95)
                @test isapprox(rn.ci_lower, -rp.ci_upper; atol=1e-10)
                @test isapprox(rn.ci_upper, -rp.ci_lower; atol=1e-10)
            end
            @test_throws ArgumentError sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                                              restriction=:bogus)
            @test_throws ArgumentError sensitivity_honest_did(betahat[1:5], sigma; num_pre=3, num_post=3)
            @test_throws ArgumentError sensitivity_honest_did(betahat, sigma; num_pre=0, num_post=6)
            @test_throws ArgumentError sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                                              restriction=:rm, Mbar=-0.5)
            @test_throws ArgumentError sensitivity_honest_did(betahat, sigma; num_pre=3, num_post=3,
                                                              restriction=:sd, M=-0.01)
        end
    end

    @testset "RPT-02 (#972): DIDResult header, conf_level & compat constructors" begin
        pd, _ = _make_did_panel(seed=9724, n_units=30, n_periods=14)

        for method in (:twfe, :callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            kw = method == :did_multiplegt ? (; n_boot=10, rng=Random.Xoshiro(9725)) : (;)
            r = estimate_did(pd, "outcome", "treat_time"; method=method, leads=2, horizon=3, kw...)
            @test r.depvar == "outcome"
            s = sprint(show, r)
            @test occursin("Dependent variable", s)
            @test occursin("outcome", s)
            @test occursin("Estimator", s)
            @test occursin("Control group", s)
            @test occursin("Cov. type", s)
            @test occursin("Number of obs", s)
            @test occursin("Treated units", s)
            @test occursin("Control units", s)
            @test occursin("Cohorts", s)
            @test occursin("Cross-horizon VCV", s)
            @test occursin("Yes", s) || occursin("No", s)
            @test !occursin(r"\b(?:true|false)\b", s)
        end

        # conf_level forwarding on show() and r.conf_level via report()
        r90 = estimate_did(pd, "outcome", "treat_time"; method=:twfe, leads=2, horizon=3, conf_level=0.90)
        s_def = sprint(report, r90)
        @test occursin("90% CI Low", s_def)
        @test occursin("90% CI", s_def)
        s_95 = sprint(io_d -> show(io_d, r90; conf_level=0.95))
        @test occursin("95% CI Low", s_95)
        @test occursin("95% CI High", s_95)
        @test occursin("95% CI", s_95)
        @test_throws ArgumentError show(IOBuffer(), r90; conf_level=1.2)

        # Multi-backend rendering
        for be in (:text, :latex, :html)
            out = with_display_backend(be) do
                sprint(io_d -> show(io_d, r90))
            end
            @test !isempty(strip(out))
        end

        # EventStudyLP and LPDiDResult headers
        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=3, leads=2, lags=1)
        s_es = sprint(show, eslp)
        @test occursin("Dependent variable", s_es)
        @test occursin("Clean controls", s_es)
        @test occursin("No", s_es)

        lpd = estimate_did_lp(pd, "outcome", "treat_time"; horizon=3, leads=2, y_lags=1)
        s_lp = sprint(show, lpd)
        @test occursin("Dependent variable", s_lp)
        @test occursin("Reweighted (IPW)", s_lp)

        # Canonical constructor with explicit att_vcov=nothing; legacy 20/21/23/24-arg shims removed in v2 (#993)
        r_novcv = DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level, nothing, :universal, r90.omitted, "y", nothing)
        @test r_novcv.depvar == "y"
        @test r_novcv.att_vcov === nothing
        s_novcv = sprint(show, r_novcv)
        @test occursin("Dependent variable", s_novcv)
        @test occursin("No", s_novcv)  # Cross-horizon VCV == No
        @test_throws MethodError DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level)
    end

    @testset "DIAG-03 (#980) DiD missing cell listwise filter" begin
        rng = Random.Xoshiro(9803)
        N_g = 20; T_p = 8; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        treat = [ids[i] <= 10 ? 5.0 : 0.0 for i in 1:n]
        y = Vector{Union{Float64,Missing}}(randn(rng, n) .+ [(ids[i] <= 10 && ts[i] >= 5) ? 1.5 : 0.0 for i in 1:n])
        y[3] = missing
        y[45] = missing
        df = DataFrame(id=ids, t=ts, y=y, treat=treat)
        pd_m = xtset(df, :id, :t)
        res = estimate_did(pd_m, "y", "treat"; method=:twfe)
        @test res.n_obs == n - 2
        @test isfinite(res.att[1])
        @test isfinite(res.se[1])

        df_empty = DataFrame(id=ids, t=ts, y=Vector{Union{Float64,Missing}}(fill(missing, n)), treat=treat)
        @test_throws DataValidationError estimate_did(xtset(df_empty, :id, :t), "y", "treat"; method=:twfe)
    end


end  # @testset
