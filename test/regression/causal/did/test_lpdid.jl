# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — LP-DiD Test Suite
# Tests for: estimate_did_lp (absorbing, non-absorbing, PMD, reweighting, pooled),
#            panel_lag/lead/diff, DDCG dataset, plotting, refs

using Test, Random, Statistics, DataFrames
using MacroEconometricModels

# =============================================================================
# DGP Helper: simple staggered panel for LP-DiD
# =============================================================================

"""
Create a clean staggered-adoption panel for LP-DiD tests.
- `n_treated` units adopt at `treat_period`, rest are never-treated.
- Treatment effect = `te` (constant post-treatment).
"""
function _make_lpdid_panel(; n_units=60, n_periods=30, treat_effect=2.0,
                              treat_period=15, n_treated=20, seed=42)
    rng = Random.Xoshiro(seed)
    N_obs = n_units * n_periods
    data = Matrix{Float64}(undef, N_obs, 2)  # y, treat
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)

    row = 1
    for i in 1:n_units
        alpha_i = randn(rng) * 0.5
        for t in 1:n_periods
            gamma_t = 0.05 * t
            treated = (i <= n_treated && t >= treat_period)
            te = treated ? treat_effect : 0.0
            y = alpha_i + gamma_t + te + randn(rng) * 0.5
            treat_val = treated ? 1.0 : 0.0
            data[row, 1] = y
            data[row, 2] = treat_val
            group_id[row] = i
            time_id[row] = t
            row += 1
        end
    end

    pd = PanelData{Float64}(data, ["y", "treat"], Other, [1, 1],
                            group_id, time_id, nothing,
                            [string(i) for i in 1:n_units],
                            n_units, 2, N_obs, true,
                            ["Test panel"], Dict{String,String}(), Symbol[])
    return pd, treat_effect
end

"""
Create a staggered panel with multiple cohorts (for more complex tests).
"""
function _make_lpdid_staggered(; n_units=60, n_periods=30, seed=42)
    rng = Random.Xoshiro(seed)
    N_obs = n_units * n_periods
    data = Matrix{Float64}(undef, N_obs, 2)  # y, treat
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)

    # 3 cohorts: units 1-15 treated at t=10, units 16-30 treated at t=18, rest never-treated
    treat_times = zeros(Int, n_units)
    for i in 1:15
        treat_times[i] = 10
    end
    for i in 16:30
        treat_times[i] = 18
    end

    row = 1
    for i in 1:n_units
        alpha_i = randn(rng) * 0.5
        for t in 1:n_periods
            gamma_t = 0.05 * t
            g_i = treat_times[i]
            treated = (g_i > 0 && t >= g_i)
            te = treated ? 1.5 * (1 + 0.1 * (t - g_i)) : 0.0
            y = alpha_i + gamma_t + te + randn(rng) * 0.5
            treat_val = treated ? 1.0 : 0.0
            data[row, 1] = y
            data[row, 2] = treat_val
            group_id[row] = i
            time_id[row] = t
            row += 1
        end
    end

    pd = PanelData{Float64}(data, ["y", "treat"], Other, [1, 1],
                            group_id, time_id, nothing,
                            [string(i) for i in 1:n_units],
                            n_units, 2, N_obs, true,
                            ["Test staggered panel"], Dict{String,String}(), Symbol[])
    return pd
end


@testset "LP-DiD Engine" begin

    # =========================================================================
    # Basic absorbing treatment
    # =========================================================================
    @testset "Absorbing treatment" begin
        pd, te = _make_lpdid_panel(seed=100)

        r = estimate_did_lp(pd, :y, :treat; horizon=5, leads=3, y_lags=2)
        @test r isa LPDiDResult{Float64}
        @test r.specification == :absorbing
        @test r.outcome_var == "y"
        @test r.treatment_var == "treat"
        @test length(r.coefficients) == 9  # -3 to 5
        @test r.event_times == collect(-3:5)
        @test r.reference_period == -1
        @test r.ylags == 2
        @test r.dylags == 0
        @test r.pre_window == 3
        @test r.post_window == 5
        @test r.cluster == :unit
        @test r.reweight == false
        @test r.nocomp == false
        @test r.pmd === nothing

        # Reference period has zero coefficient
        ref_idx = findfirst(==(-1), r.event_times)
        @test r.coefficients[ref_idx] == 0.0
        @test r.se[ref_idx] == 0.0

        # Post-treatment coefficients should be positive (treatment effect ~2.0)
        for h in 0:5
            hi = findfirst(==(h), r.event_times)
            hi === nothing && continue
            @test r.coefficients[hi] > 0 || isnan(r.coefficients[hi])
        end

        # CIs bracket estimates
        valid = .!isnan.(r.coefficients)
        @test all(r.ci_lower[valid] .<= r.coefficients[valid])
        @test all(r.ci_upper[valid] .>= r.coefficients[valid])

        # Per-horizon nobs (excluding reference period which has nobs=0)
        @test length(r.nobs_per_horizon) == length(r.event_times)
        non_ref = r.event_times .!= r.reference_period
        active = valid .& non_ref
        @test all(r.nobs_per_horizon[active] .> 0)

        # StatsAPI
        @test nobs(r) == pd.T_obs
        @test coef(r) === r.coefficients
        @test stderror(r) === r.se
        ci = confint(r)
        @test size(ci) == (length(r.coefficients), 2)
    end

    # =========================================================================
    # String vs Symbol interface
    # =========================================================================
    @testset "String vs Symbol interface" begin
        pd, _ = _make_lpdid_panel(seed=101)

        r_str = estimate_did_lp(pd, "y", "treat"; horizon=3, leads=2)
        r_sym = estimate_did_lp(pd, :y, :treat; horizon=3, leads=2)

        @test r_str isa LPDiDResult{Float64}
        @test r_sym isa LPDiDResult{Float64}
        @test r_str.coefficients == r_sym.coefficients
    end

    # =========================================================================
    # Outcome lags and diff lags
    # =========================================================================
    @testset "Outcome lags and diff lags" begin
        pd, _ = _make_lpdid_panel(seed=102)

        # y_lags only
        r1 = estimate_did_lp(pd, :y, :treat; horizon=3, y_lags=3)
        @test r1 isa LPDiDResult{Float64}
        @test r1.ylags == 3
        @test r1.dylags == 0

        # dy_lags only
        r2 = estimate_did_lp(pd, :y, :treat; horizon=3, dy_lags=2)
        @test r2 isa LPDiDResult{Float64}
        @test r2.ylags == 0
        @test r2.dylags == 2

        # Both
        r3 = estimate_did_lp(pd, :y, :treat; horizon=3, y_lags=1, dy_lags=1)
        @test r3 isa LPDiDResult{Float64}
        @test r3.ylags == 1
        @test r3.dylags == 1
    end

    # =========================================================================
    # Clustering options
    # =========================================================================
    @testset "Clustering options" begin
        pd, _ = _make_lpdid_panel(seed=103)

        for clust in (:unit, :time, :twoway)
            r = estimate_did_lp(pd, :y, :treat; horizon=3, cluster=clust)
            @test r isa LPDiDResult{Float64}
            @test r.cluster == clust
            @test all(r.se .>= 0)
        end
    end

    # =========================================================================
    # Non-absorbing treatment
    # =========================================================================
    @testset "Non-absorbing treatment" begin
        pd, _ = _make_lpdid_panel(seed=104)

        r = estimate_did_lp(pd, :y, :treat; horizon=3, treatment_type=:non_absorbing, stabilization_window=5)
        @test r isa LPDiDResult{Float64}
        @test r.specification == :nonabsorbing
    end

    # =========================================================================
    # One-off treatment
    # =========================================================================
    @testset "One-off treatment" begin
        pd, _ = _make_lpdid_panel(seed=105)

        r = estimate_did_lp(pd, :y, :treat; horizon=3, treatment_type=:one_off, stabilization_window=3)
        @test r isa LPDiDResult{Float64}
        @test r.specification == :oneoff
    end

    # =========================================================================
    # Control group restrictions
    # =========================================================================
    @testset "Control group restrictions" begin
        pd = _make_lpdid_staggered(seed=106)

        # Not-yet-treated
        r_nyt = estimate_did_lp(pd, :y, :treat; horizon=3, control_group=:not_yet_treated)
        @test r_nyt isa LPDiDResult{Float64}

        # Never-treated
        r_nt = estimate_did_lp(pd, :y, :treat; horizon=3, control_group=:never_treated)
        @test r_nt isa LPDiDResult{Float64}

        # First-treat
        r_ft = estimate_did_lp(pd, :y, :treat; horizon=3, first_treat_only=true)
        @test r_ft isa LPDiDResult{Float64}
    end

    # =========================================================================
    # PMD (pre-mean differencing)
    # =========================================================================
    @testset "PMD (pre-mean differencing)" begin
        pd, _ = _make_lpdid_panel(seed=107)

        # pre_mean_diff=:max
        r_max = estimate_did_lp(pd, :y, :treat; horizon=3, pre_mean_diff=:max)
        @test r_max isa LPDiDResult{Float64}
        @test r_max.pmd == :max

        # pre_mean_diff=integer
        r_k = estimate_did_lp(pd, :y, :treat; horizon=3, pre_mean_diff=3)
        @test r_k isa LPDiDResult{Float64}
        @test r_k.pmd == 3
    end

    # =========================================================================
    # Nocomp restriction
    # =========================================================================
    @testset "Nocomp restriction" begin
        pd, _ = _make_lpdid_panel(seed=108)

        r = estimate_did_lp(pd, :y, :treat; horizon=3, balanced_composition=true)
        @test r isa LPDiDResult{Float64}
        @test r.nocomp == true
    end

    # =========================================================================
    # Reweighting
    # =========================================================================
    @testset "Reweighting" begin
        pd, _ = _make_lpdid_panel(seed=109)

        r = estimate_did_lp(pd, :y, :treat; horizon=3, reweight=true)
        @test r isa LPDiDResult{Float64}
        @test r.reweight == true
    end

    # =========================================================================
    # Pooled regressions
    # =========================================================================
    @testset "Pooled regressions" begin
        pd, te = _make_lpdid_panel(seed=110)

        # Post pooled
        r = estimate_did_lp(pd, :y, :treat; horizon=5, post_pooled=(0, 3))
        @test r isa LPDiDResult{Float64}
        @test r.pooled_post !== nothing
        @test haskey(r.pooled_post, :coef)
        @test haskey(r.pooled_post, :se)
        @test haskey(r.pooled_post, :nobs)
        @test r.pooled_post.coef > 0  # positive treatment effect

        # Pre pooled
        r2 = estimate_did_lp(pd, :y, :treat; horizon=5, pre_pooled=(1, 3))
        @test r2 isa LPDiDResult{Float64}
        @test r2.pooled_pre !== nothing

        # Both
        r3 = estimate_did_lp(pd, :y, :treat; horizon=5, post_pooled=(0, 3), pre_pooled=(1, 3))
        @test r3.pooled_post !== nothing
        @test r3.pooled_pre !== nothing

        # output=:event skips pooled
        r4 = estimate_did_lp(pd, :y, :treat; horizon=5, output=:event, post_pooled=(0, 3))
        @test r4.pooled_post === nothing

        # output=:pooled skips event
        r5 = estimate_did_lp(pd, :y, :treat; horizon=5, output=:pooled, post_pooled=(0, 3))
        @test r5 isa LPDiDResult{Float64}
        # All event-study coefficients should be zero (skipped)
        @test all(r5.coefficients .== 0.0)
    end

    # =========================================================================
    # Input validation
    # =========================================================================
    @testset "Input validation" begin
        pd, _ = _make_lpdid_panel(seed=111)

        # Invalid control_group
        @test_throws ArgumentError estimate_did_lp(pd, :y, :treat; horizon=3,
                                                    control_group=:invalid)

        # one_off requires stabilization_window
        @test_throws ArgumentError estimate_did_lp(pd, :y, :treat; horizon=3,
                                                    treatment_type=:one_off)

        # Invalid output mode
        @test_throws ArgumentError estimate_did_lp(pd, :y, :treat; horizon=3,
                                                    output=:invalid)

        # stabilization_window rejected for absorbing treatment
        @test_throws ArgumentError estimate_did_lp(pd, :y, :treat; horizon=3,
                                                    treatment_type=:absorbing,
                                                    stabilization_window=3)
    end

    # =========================================================================
    # Timing column (treat_time as year values)
    # =========================================================================
    @testset "Timing column treatment" begin
        rng = Random.Xoshiro(112)
        n_units, n_periods = 40, 25
        N_obs = n_units * n_periods
        data = Matrix{Float64}(undef, N_obs, 2)
        group_id = Vector{Int}(undef, N_obs)
        time_id = Vector{Int}(undef, N_obs)

        # Units 1-15 treated at period 12, rest never-treated (0)
        row = 1
        for i in 1:n_units
            alpha_i = randn(rng) * 0.5
            for t in 1:n_periods
                treat_time = (i <= 15) ? 12.0 : 0.0
                treated = (i <= 15 && t >= 12)
                y = alpha_i + 0.05*t + (treated ? 1.5 : 0.0) + randn(rng) * 0.5
                data[row, 1] = y
                data[row, 2] = treat_time
                group_id[row] = i
                time_id[row] = t
                row += 1
            end
        end

        pd = PanelData{Float64}(data, ["y", "treat_time"], Other, [1, 1],
                                group_id, time_id, nothing,
                                [string(i) for i in 1:n_units],
                                n_units, 2, N_obs, true,
                                ["Timing panel"], Dict{String,String}(), Symbol[])

        r = estimate_did_lp(pd, :y, :treat_time; horizon=5, leads=3)
        @test r isa LPDiDResult{Float64}
        @test length(r.coefficients) > 0
    end

    @testset "Display, Plotting & References" begin
        pd, _ = _make_lpdid_panel(seed=113)
        s = sprint(show, estimate_did_lp(pd, :y, :treat; horizon=3, leads=2, y_lags=1))
        @test occursin("LP-DiD", s) && occursin("Absorbing", s) && occursin("Dynamic Treatment Effects", s)
        p = plot_result(estimate_did_lp(pd, :y, :treat; horizon=3, leads=2))
        @test p isa PlotOutput && occursin("LP-DiD", p.html) && occursin("d3", p.html)
        sr = sprint(io -> refs(io, estimate_did_lp(pd, :y, :treat; horizon=3)))
        @test occursin("Dube", sr) || occursin("dube", sr) || occursin("Jordà", sr) || occursin("jorda", sr)
    end

    # =========================================================================
    # Panel lag/lead/diff utilities
    # =========================================================================
    @testset "Panel lag/lead/diff" begin
        pd, _ = _make_lpdid_panel(seed=200, n_units=5, n_periods=10)

        # panel_lag
        l1 = panel_lag(pd, :y, 1)
        @test length(l1) == pd.T_obs
        # First observation per group should be NaN (no lag available)
        for g in 1:pd.n_groups
            first_row = findfirst(i -> pd.group_id[i] == g, 1:pd.T_obs)
            @test isnan(l1[first_row])
        end
        # Non-first observations should have some non-NaN values
        non_nan_count = count(!isnan, l1)
        @test non_nan_count > 0

        # panel_lead
        f1 = panel_lead(pd, :y, 1)
        @test length(f1) == pd.T_obs

        # panel_diff
        d1 = panel_diff(pd, :y)
        @test length(d1) == pd.T_obs

        # add_panel_lag returns new PanelData with extra column
        pd2 = add_panel_lag(pd, :y, 1)
        @test pd2.n_vars == pd.n_vars + 1
        @test "lag1_y" in pd2.varnames

        # add_panel_lead
        pd3 = add_panel_lead(pd, :y, 1)
        @test pd3.n_vars == pd.n_vars + 1
        @test "lead1_y" in pd3.varnames

        # add_panel_diff
        pd4 = add_panel_diff(pd, :y)
        @test pd4.n_vars == pd.n_vars + 1
        @test "d_y" in pd4.varnames
    end

    # =========================================================================
    # DDCG dataset loading
    # =========================================================================
    @testset "DDCG dataset" begin
        ddcg = load_example(:ddcg)
        @test ddcg isa PanelData{Float64}
        @test ddcg.n_groups > 100   # 184 countries
        @test "y" in ddcg.varnames
        @test "dem" in ddcg.varnames
        @test ddcg.T_obs > 5000

        # Should be able to run LP-DiD on it
        r = estimate_did_lp(ddcg, :y, :dem; horizon=5, leads=3, y_lags=1)
        @test r isa LPDiDResult{Float64}
        @test length(r.coefficients) == 9  # -3 to 5
    end

    # =========================================================================
    # Staggered adoption (multiple cohorts)
    # =========================================================================
    @testset "Staggered adoption" begin
        pd = _make_lpdid_staggered(seed=300)

        r = estimate_did_lp(pd, :y, :treat; horizon=5, leads=3, y_lags=1)
        @test r isa LPDiDResult{Float64}
        @test length(r.coefficients) == 9

        # Post-treatment should be positive
        h0_idx = findfirst(==(0), r.event_times)
        @test r.coefficients[h0_idx] > 0 || isnan(r.coefficients[h0_idx])
    end

    # =========================================================================
    # Combined options
    # =========================================================================
    @testset "Combined options" begin
        pd = _make_lpdid_staggered(seed=301)

        # PMD + reweighting + balanced_composition + not_yet_treated
        r = estimate_did_lp(pd, :y, :treat; horizon=3,
                             pre_mean_diff=:max, reweight=true, balanced_composition=true,
                             control_group=:not_yet_treated,
                             y_lags=1, dy_lags=1)
        @test r isa LPDiDResult{Float64}
        @test r.pmd == :max
        @test r.reweight == true
        @test r.nocomp == true
    end

    # =========================================================================
    # CG-C10 & #540: Dube et al. (2025) Prop. 2 equal-unit ATT IPW reweighting
    # =========================================================================
    @testset "IPW reweighting targets equal-unit ATT (CG-C10, #540)" begin
        # Fixture 1 (#540): 30 units at t=3 (τ=1.0), 10 units at t=5 (τ=3.0), 60 never-treated.
        cohort1 = vcat(fill(3, 30), fill(5, 10), fill(0, 60))
        rows1 = [(id=i, t=t, y=0.5i + 0.1t + (cohort1[i] > 0 && t >= cohort1[i] ? (cohort1[i] == 3 ? 1.0 : 3.0) : 0.0),
                  gcol=Float64(cohort1[i])) for i in 1:100 for t in 1:6]
        pd1 = xtset(DataFrame(rows1), :id, :t)
        r_un1 = estimate_did_lp(pd1, :y, :gcol; horizon=0, leads=1, reweight=false)
        r_rw1 = estimate_did_lp(pd1, :y, :gcol; horizon=0, leads=1, reweight=true)
        h0 = findfirst(==(0), r_un1.event_times)
        w_var1 = [100 * 0.3 * 0.7, 70 * (10 / 70) * (1 - 10 / 70)]
        @test isapprox(r_un1.coefficients[h0], sum(w_var1 .* [1.0, 3.0]) / sum(w_var1); atol=1e-6)
        @test isapprox(r_rw1.coefficients[h0], (30 * 1.0 + 10 * 3.0) / 40; atol=1e-6)  # exact ATT = 1.50

        # Fixture 2 (CG-C10): 10 units at t=3 (τ=1.0), 90 units at t=6 (τ=5.0), 100 never-treated.
        # Equal-unit ATT = (10*1 + 90*5)/100 = 4.60 (old ATE-weighted code gave 2.95!).
        cohort2 = vcat(fill(3, 10), fill(6, 90), fill(0, 100))
        rows2 = [(id=i, t=t, y=0.2i + 0.1t + (cohort2[i] > 0 && t >= cohort2[i] ? (cohort2[i] == 3 ? 1.0 : 5.0) : 0.0),
                  gcol=Float64(cohort2[i])) for i in 1:200 for t in 1:8]
        pd2 = xtset(DataFrame(rows2), :id, :t)
        r_un2 = estimate_did_lp(pd2, :y, :gcol; horizon=0, leads=1, reweight=false)
        r_rw2 = estimate_did_lp(pd2, :y, :gcol; horizon=0, leads=1, reweight=true)
        h02 = findfirst(==(0), r_rw2.event_times)
        @test isapprox(r_rw2.coefficients[h02], 4.60; atol=1e-6)
        @test r_un2.coefficients[h02] < 4.45   # unweighted variance-weighted (~4.33) differs from ATT
    end

    # =========================================================================
    # CG-C2, CG-H17, CG-H20, CG-H22, M35: Verified LP-DiD bug regressions
    # =========================================================================
    @testset "Pre-trends with lags, pre_pooled, control_group, nonabsorbing & M35" begin
        # CG-C2: +5/period linear pre-trend must NOT be annihilated by y_lags / dy_lags
        coh_pt = vcat(fill(10, 20), zeros(Int, 20))
        rows_pt = [(id=i, t=t, y=0.3i + 0.2t + (coh_pt[i] > 0 ? 5.0 * t : 0.0),
                    d=(coh_pt[i] > 0 && t >= coh_pt[i]) ? 1.0 : 0.0)
                   for i in 1:40 for t in 1:16]
        pd_pt = xtset(DataFrame(rows_pt), :id, :t)
        r_pt = estimate_did_lp(pd_pt, :y, :d; horizon=2, leads=3, y_lags=2, dy_lags=2,
                               pre_pooled=(-3, -2))
        @test isapprox(r_pt.coefficients[findfirst(==(-3), r_pt.event_times)], -10.0; atol=1e-8)
        @test isapprox(r_pt.coefficients[findfirst(==(-2), r_pt.event_times)], -5.0; atol=1e-8)
        @test isapprox(r_pt.pooled_pre.coef, -7.5; atol=1e-8)

        # CG-H17a: pre_pooled=(-3, -2) works on DDCG and agrees with positive-lag (2, 3)
        ddcg = load_example(:ddcg)
        r_neg = estimate_did_lp(ddcg, :y, :dem; horizon=3, leads=3, pre_pooled=(-3, -2))
        r_pos = estimate_did_lp(ddcg, :y, :dem; horizon=3, leads=3, pre_pooled=(2, 3))
        @test r_neg.pooled_pre.nobs > 0 && isfinite(r_neg.pooled_pre.coef)
        @test isapprox(r_neg.pooled_pre.coef, r_pos.pooled_pre.coef; atol=1e-10)
        @test r_neg.pooled_pre.nobs == r_pos.pooled_pre.nobs

        # CG-H17b: control_group=:not_yet_treated excludes never-treated (differs from :all)
        pd_stag = _make_lpdid_staggered(seed=817)
        r_all = estimate_did_lp(pd_stag, :y, :treat; horizon=3, control_group=:all)
        r_nyt = estimate_did_lp(pd_stag, :y, :treat; horizon=3, control_group=:not_yet_treated)
        r_nt  = estimate_did_lp(pd_stag, :y, :treat; horizon=3, control_group=:never_treated)
        h0_s = findfirst(==(0), r_all.event_times)
        @test r_nyt.nobs_per_horizon[h0_s] < r_all.nobs_per_horizon[h0_s]
        @test !isapprox(r_nyt.coefficients[h0_s], r_all.coefficients[h0_s]; atol=1e-6)
        @test !isapprox(r_nyt.coefficients[h0_s], r_nt.coefficients[h0_s]; atol=1e-6)

        # CG-H22: Non-absorbing stabilization_window=5 rejects boundary switch at t=2
        # (only 1 observed pre-period), accepts switch at t=7 (full 5 clean pre-periods).
        rows_b = [(id=i, t=t, y=0.2i + 0.1t + (i <= 10 && t >= 2 ? 3.0 : 0.0),
                   d=(i <= 10 && t >= 2) ? 1.0 : 0.0) for i in 1:20 for t in 1:10]
        pd_bnd = xtset(DataFrame(rows_b), :id, :t)
        r_bnd = estimate_did_lp(pd_bnd, :y, :d; horizon=1, leads=1,
                                treatment_type=:non_absorbing, stabilization_window=5)
        h0_b = findfirst(==(0), r_bnd.event_times)
        @test r_bnd.nobs_per_horizon[h0_b] == 0 || isnan(r_bnd.coefficients[h0_b])

        rows_ok = [(id=i, t=t, y=0.2i + 0.1t + (i <= 10 && t >= 7 ? 3.0 : 0.0),
                    d=(i <= 10 && t >= 7) ? 1.0 : 0.0) for i in 1:20 for t in 1:10]
        r_ok = estimate_did_lp(xtset(DataFrame(rows_ok), :id, :t), :y, :d; horizon=1, leads=1,
                               treatment_type=:non_absorbing, stabilization_window=5)
        @test isapprox(r_ok.coefficients[findfirst(==(0), r_ok.event_times)], 3.0; atol=1e-8)

        # Genuine one-off pulse treatment (D=1 only at t=8, 0 elsewhere)
        rows_oo = [(id=i, t=t, y=0.2i + 0.1t + (i <= 15 && t == 8 ? 2.0 : 0.0),
                    d=(i <= 15 && t == 8) ? 1.0 : 0.0) for i in 1:30 for t in 1:14]
        r_oo = estimate_did_lp(xtset(DataFrame(rows_oo), :id, :t), :y, :d; horizon=2, leads=1,
                               treatment_type=:one_off, stabilization_window=3)
        @test isapprox(r_oo.coefficients[findfirst(==(0), r_oo.event_times)], 2.0; atol=1e-8)

        # M35: Pooled validation + full-window requirement on unbalanced panels
        @test_throws ArgumentError estimate_did_lp(pd_pt, :y, :d; horizon=2, pre_pooled=(-2, 1))
        @test_throws ArgumentError estimate_did_lp(pd_pt, :y, :d; horizon=2, post_pooled=(3, 1))
        eff_ub(i, t) = i <= 15 && t >= 6 ? (t == 9 ? 10.0 : 2.0) : 0.0
        rows_bal = [(id=i, t=t, y=0.1i + 0.2t + eff_ub(i, t),
                     d=(i <= 15 && t >= 6) ? 1.0 : 0.0) for i in 1:30 for t in 1:10]
        rows_ub = [r for r in rows_bal if !(r.id <= 5 && r.t == 9)]
        r_bal = estimate_did_lp(xtset(DataFrame(rows_bal), :id, :t), :y, :d;
                                horizon=3, post_pooled=(0, 3))
        r_ub = estimate_did_lp(xtset(DataFrame(rows_ub), :id, :t), :y, :d;
                               horizon=3, post_pooled=(0, 3))
        @test r_ub.pooled_post.nobs < r_bal.pooled_post.nobs
        @test isapprox(r_ub.pooled_post.coef, 4.0; atol=1e-8)  # (2+2+2+10)/4; partial rows excluded!

        # EMP-139: output=:pooled without explicit post_pooled defaults to (0, horizon)
        r_def_pool = estimate_did_lp(xtset(DataFrame(rows_bal), :id, :t), :y, :d;
                                     horizon=3, output=:pooled)
        @test r_def_pool.pooled_post !== nothing
        @test r_def_pool.pooled_post.nobs > 0
        @test isapprox(r_def_pool.pooled_post.coef, 4.0; atol=1e-8)
    end

end
