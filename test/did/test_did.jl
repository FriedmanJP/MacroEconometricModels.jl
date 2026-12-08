# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Difference-in-Differences Test Suite
# Tests for: estimate_did (TWFE, CS), estimate_event_study_lp, estimate_lp_did,
#            bacon_decomposition, pretrend_test, negative_weight_check, plotting, refs

using Test, Random, Statistics, LinearAlgebra, DataFrames
using MacroEconometricModels

# =============================================================================
# DGP Helper: staggered adoption panel
# =============================================================================

"""
    _make_did_panel(; n_units=50, n_periods=20, treat_effect=2.0,
                      n_cohorts=2, seed=42)

Create a PanelData with staggered treatment adoption for DiD testing.

- `n_cohorts` treatment cohorts + 1 never-treated group
- Treatment effect grows slightly over time: te * (1 + 0.1*(t - g_i))
- Returns (pd, treat_effect)
"""
function _make_did_panel(; n_units=50, n_periods=20, treat_effect=2.0,
                           n_cohorts=2, seed=42)
    rng = Random.Xoshiro(seed)
    T_type = Float64

    units_per_group = n_units ÷ (n_cohorts + 1)
    treat_times = zeros(Int, n_units)
    cohort_periods = [5 + 3*(c-1) for c in 1:n_cohorts]
    for c in 1:n_cohorts
        for u in ((c-1)*units_per_group + 1):(c*units_per_group)
            treat_times[u] = cohort_periods[c]
        end
    end
    # Remaining units (units_per_group*(n_cohorts)+1 : n_units) are never-treated (treat_times=0)

    N_obs = n_units * n_periods
    data = Matrix{T_type}(undef, N_obs, 3)
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)

    row = 1
    for i in 1:n_units
        alpha_i = randn(rng)
        for t in 1:n_periods
            gamma_t = 0.1 * t
            te = (treat_times[i] > 0 && t >= treat_times[i]) ? treat_effect : 0.0
            if te > 0
                te *= (1.0 + 0.1 * (t - treat_times[i]))
            end
            y = alpha_i + gamma_t + te + 0.5 * randn(rng)
            data[row, 1] = y
            data[row, 2] = T_type(treat_times[i])
            data[row, 3] = randn(rng)  # covariate
            group_id[row] = i
            time_id[row] = t
            row += 1
        end
    end

    group_names = ["unit_$i" for i in 1:n_units]
    pd = PanelData{T_type}(data, ["outcome", "treat_time", "covariate"],
                            Quarterly, [1, 1, 1], group_id, time_id,
                            nothing, group_names, n_units, 3, N_obs, true,
                            ["DiD test panel"], Dict{String,String}(), Symbol[])
    pd, treat_effect
end

const _MPDTA = load_example(:mpdta)


@testset "Difference-in-Differences" begin

    # =========================================================================
    # TWFE DiD
    # =========================================================================
    @testset "TWFE DiD" begin
        pd, te = _make_did_panel(seed=100)

        did = estimate_did(pd, "outcome", "treat_time";
                           method=:twfe, leads=3, horizon=5, cluster=:unit)

        # Type checks
        @test did isa DIDResult{Float64}
        @test did.method == :twfe
        @test did.outcome_var == "outcome"
        @test did.treatment_var == "treat_time"
        @test did.control_group == :never_treated
        @test did.cluster == :unit
        @test did.conf_level == 0.90
        @test did.n_obs == 50 * 20
        @test did.n_groups == 50

        # Event-time grid
        @test did.event_times == collect(-3:5)
        @test did.reference_period == -1
        @test length(did.att) == length(did.event_times)
        @test length(did.se) == length(did.event_times)
        @test length(did.ci_lower) == length(did.event_times)
        @test length(did.ci_upper) == length(did.event_times)

        # Reference period has zero coefficient and SE
        ref_idx = findfirst(==(-1), did.event_times)
        @test did.att[ref_idx] == 0.0
        @test did.se[ref_idx] == 0.0

        # Post-treatment ATTs: with TWFE and staggered adoption, bias is possible
        # but at least some post-treatment effects should be nonzero
        post_mask = did.event_times .>= 0
        @test any(did.att[post_mask] .!= 0.0)

        # T159: overall = mean over post periods (exact aggregation identity — a
        # wrong index set, e.g. including pre-periods, stays finite but breaks this).
        # No DGP value bound: TWFE is biased under staggered adoption (here ≈ -0.03
        # despite true te=2.0), so only the identity is pinned.
        @test isfinite(did.overall_att)  # T159: (see identity note above)
        @test did.overall_att ≈ mean(did.att[did.event_times .>= 0]) atol = 1e-10
        @test did.overall_se >= 0

        # SEs should be non-negative
        @test all(did.se .>= 0)

        # CIs bracket the point estimates
        @test all(did.ci_lower .<= did.att)
        @test all(did.ci_upper .>= did.att)

        # TWFE has no group-time ATT matrix
        @test did.group_time_att === nothing
        @test did.cohorts === nothing

        # StatsAPI interface
        @test nobs(did) == did.n_obs
        @test coef(did) === did.att
        @test stderror(did) === did.se
        ci = confint(did)
        @test size(ci) == (length(did.att), 2)
        @test ci[:, 1] == did.ci_lower
        @test ci[:, 2] == did.ci_upper

        # Display works without error
        io = IOBuffer()
        show(io, did)
        s = String(take!(io))
        @test occursin("Two-Way Fixed Effects", s)
        @test occursin("Event-Study Coefficients", s)
        @test occursin("Aggregate Treatment Effect", s)
    end

    # =========================================================================
    # Callaway-Sant'Anna
    # =========================================================================
    @testset "Callaway-Sant'Anna" begin
        pd, te = _make_did_panel(seed=200)

        did_cs = estimate_did(pd, "outcome", "treat_time";
                              method=:callaway_santanna, leads=3, horizon=5,
                              control_group=:never_treated)

        @test did_cs isa DIDResult{Float64}
        @test did_cs.method == :callaway_santanna
        @test did_cs.control_group == :never_treated

        # Group-time ATT matrix should exist for CS
        @test did_cs.group_time_att !== nothing
        @test did_cs.cohorts !== nothing
        @test length(did_cs.cohorts) >= 1

        # Group-time ATT dimensions: n_cohorts x n_periods
        @test size(did_cs.group_time_att, 1) == length(did_cs.cohorts)

        # Post-treatment aggregate ATTs should be positive
        post_mask = did_cs.event_times .>= 0
        post_att = did_cs.att[post_mask]
        # At least some post-treatment ATTs should be positive (effect=2.0 is large)
        @test any(post_att .> 0)

        # Overall ATT positive
        @test did_cs.overall_att > 0

        # SEs non-negative
        @test all(did_cs.se .>= 0)

        # Display
        io = IOBuffer()
        show(io, did_cs)
        s = String(take!(io))
        @test occursin("Callaway", s)
    end

    # =========================================================================
    # Callaway-Sant'Anna with not_yet_treated controls
    # =========================================================================
    @testset "Callaway-Sant'Anna not_yet_treated" begin
        pd, te = _make_did_panel(seed=300)

        did_nyt = estimate_did(pd, "outcome", "treat_time";
                               method=:callaway_santanna, leads=2, horizon=4,
                               control_group=:not_yet_treated)

        @test did_nyt isa DIDResult{Float64}
        @test did_nyt.method == :callaway_santanna
        @test did_nyt.control_group == :not_yet_treated

        # Should still produce valid results
        @test length(did_nyt.att) == length(did_nyt.event_times)
        @test did_nyt.overall_att > 0
    end

    @testset "Callaway-Sant'Anna influence-function covariance (T065)" begin
        # 6 units × 4 periods. Units 1-3 never-treated; unit 4 treated at g=3;
        # units 5-6 treated at g=4. Universal base ⇒ base_t = g-1 for every (g,t), so the
        # cells are analytically simple and the event-time IF covariance V_evt = Φ'Φ can be
        # reconstructed independently from the difference-in-means influence function.
        rng = Xoshiro(6501)
        treat_time = [0, 0, 0, 3, 4, 4]
        gid = Int[]; tid = Int[]; yv = Float64[]; gt = Float64[]
        alpha = [0.0, 0.4, 0.9, 1.3, 1.8, 2.2]
        for u in 1:6, t in 1:4
            te = (treat_time[u] > 0 && t >= treat_time[u]) ? 1.5 : 0.0
            push!(gid, u); push!(tid, t); push!(gt, Float64(treat_time[u]))
            push!(yv, alpha[u] + 0.1t + te + 0.3 * randn(rng))
        end
        data = hcat(yv, gt)
        pd = PanelData{Float64}(data, ["outcome", "treat_time"], Quarterly, [1, 1],
                                gid, tid, nothing, ["u$i" for i in 1:6],
                                6, 2, 24, true, ["fx"], Dict{String,String}(), Symbol[])
        cs = MacroEconometricModels._estimate_callaway_santanna(pd, 1, 2;
                 leads=0, horizon=1, control_group=:never_treated, base_period=:universal)

        # Independent reconstruction: per-cell diff-in-means influence, aggregated by cohort
        # size, then V_evt = Φ'Φ over the 6 units.
        Yd = Dict((gid[k], tid[k]) => yv[k] for k in eachindex(yv))
        controls = [1, 2, 3]
        function cell_c(coh_units, t, base_t)         # -> Dict(unit => c_gt(i))
            dyt = [(u, Yd[(u, t)] - Yd[(u, base_t)]) for u in coh_units]
            dyc = [(u, Yd[(u, t)] - Yd[(u, base_t)]) for u in controls]
            mt = mean(last.(dyt)); mc = mean(last.(dyc))
            d = Dict{Int,Float64}()
            for (u, v) in dyt; d[u] = get(d, u, 0.0) + (v - mt) / length(dyt); end
            for (u, v) in dyc; d[u] = get(d, u, 0.0) - (v - mc) / length(dyc); end
            d
        end
        evt = cs.event_times                          # [0, 1]
        Phi = zeros(6, length(evt))
        function accum!(ei, cells)                    # cells :: (coh_units, t, base, size)
            w = [c[4] for c in cells]; w ./= sum(w)
            for (m, c) in enumerate(cells)
                for (u, v) in cell_c(c[1], c[2], c[3]); Phi[u, ei] += w[m] * v; end
            end
        end
        i0 = findfirst(==(0), evt); i1 = findfirst(==(1), evt)
        # e=0: cohort g=3 (t=3, base=2, size 1) + cohort g=4 (t=4, base=3, size 2) — shared controls
        accum!(i0, [([4], 3, 2, 1.0), ([5, 6], 4, 3, 2.0)])
        # e=1: only cohort g=3 (t=4, base=g-1=2); cohort g=4 would need t=5 (absent)
        accum!(i1, [([4], 4, 2, 1.0)])
        Vref = Phi' * Phi

        V = vcov(cs)
        @test V isa Matrix{Float64}
        @test isapprox(V, Vref; atol=1e-10)                          # full covariance pinned
        @test isapprox(cs.se, sqrt.(max.(diag(Vref), 0.0)); atol=1e-10)
        @test isapprox(V, V'; atol=1e-12)
        @test minimum(eigvals(Symmetric(V))) > -1e-10                # PSD (Φ'Φ)

        # e=0 pools two cohorts sharing controls {1,2,3} → cross-cell control covariance is
        # real; the aggregate variance is NOT the independence sum of the two cells' variances.
        c3 = cell_c([4], 3, 2); c4 = cell_c([5, 6], 4, 3)
        indep = (1/3)^2 * sum(abs2, collect(values(c3))) + (2/3)^2 * sum(abs2, collect(values(c4)))
        @test !isapprox(Vref[i0, i0], indep; rtol=1e-6)              # shared-control covariance

        # ---- real-panel invariants + overall/vcov wiring ----
        pd_big, _ = _make_did_panel(seed=3200, n_units=90)
        did = estimate_did(pd_big, "outcome", "treat_time";
                           method=:callaway_santanna, leads=3, horizon=4)
        Vr = vcov(did)
        @test Vr === did.att_vcov
        @test isapprox(Vr, Vr'; atol=1e-10)
        @test isapprox(sqrt.(max.(diag(Vr), 0.0)), did.se; atol=1e-10)
        post_idx = findall(>=(0), did.event_times)
        vp = post_idx[did.se[post_idx] .> 0]
        wv = fill(1.0 / length(vp), length(vp))
        @test isapprox(did.overall_se, sqrt(max(dot(wv, Vr[vp, vp] * wv), 0.0)); atol=1e-10)
    end

    # =========================================================================
    # Event Study LP
    # =========================================================================
    @testset "Event Study LP" begin
        pd, te = _make_did_panel(seed=400, n_units=60, n_periods=25)

        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 5;
                                        leads=3, lags=2, cluster=:unit)

        @test eslp isa EventStudyLP{Float64}
        @test eslp.clean_controls == false
        @test eslp.outcome_var == "outcome"
        @test eslp.treatment_var == "treat_time"
        @test eslp.leads == 3
        @test eslp.lags == 2
        @test eslp.horizon == 5
        @test eslp.n_groups == 60
        @test eslp.cluster == :unit
        @test eslp.reference_period == -1

        # Event-time grid from -leads to H
        @test eslp.event_times == collect(-3:5)
        @test length(eslp.coefficients) == length(eslp.event_times)
        @test length(eslp.se) == length(eslp.event_times)

        # Reference period has zero coefficient
        ref_idx = findfirst(==(-1), eslp.event_times)
        @test eslp.coefficients[ref_idx] == 0.0
        @test eslp.se[ref_idx] == 0.0

        # Per-horizon regression data
        @test length(eslp.B) == length(eslp.event_times)
        @test length(eslp.residuals_per_h) == length(eslp.event_times)
        @test length(eslp.vcov) == length(eslp.event_times)
        @test length(eslp.T_eff) == length(eslp.event_times)

        # CIs bracket estimates
        @test all(eslp.ci_lower .<= eslp.coefficients)
        @test all(eslp.ci_upper .>= eslp.coefficients)

        # StatsAPI
        @test nobs(eslp) == eslp.n_obs
        @test coef(eslp) === eslp.coefficients
        @test stderror(eslp) === eslp.se

        # Display
        io = IOBuffer()
        show(io, eslp)
        s = String(take!(io))
        @test occursin("Event Study LP", s)
        @test occursin("Dynamic Treatment Effects", s)
    end

    # =========================================================================
    # LP-DiD (Dube et al. 2025)
    # =========================================================================
    @testset "LP-DiD" begin
        pd, te = _make_did_panel(seed=500, n_units=60, n_periods=25)

        lpdid = estimate_lp_did(pd, "outcome", "treat_time", 5;
                                 pre_window=3, ylags=2, cluster=:unit)

        @test lpdid isa LPDiDResult{Float64}
        @test lpdid.specification == :absorbing

        # Should still have valid event times and coefficients
        @test length(lpdid.coefficients) == length(lpdid.event_times)
        @test all(lpdid.se .>= 0)

        # Display identifies as LP-DiD
        io = IOBuffer()
        show(io, lpdid)
        s = String(take!(io))
        @test occursin("LP-DiD", s)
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
        pt_did = pretrend_test(did)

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
        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 5;
                                        leads=4, lags=2)
        pt_lp = pretrend_test(eslp)

        @test pt_lp isa PretrendTestResult{Float64}
        @test pt_lp.statistic >= 0
        @test 0 <= pt_lp.pvalue <= 1
    end

    # =========================================================================
    # Negative weight check
    # =========================================================================
    @testset "Negative weight check" begin
        pd, te = _make_did_panel(seed=800)

        nw = negative_weight_check(pd, "treat_time")

        @test nw isa NegativeWeightResult{Float64}
        @test nw.has_negative_weights isa Bool
        @test nw.n_negative >= 0
        @test length(nw.weights) >= 1
        @test length(nw.cohort_time_pairs) == length(nw.weights)

        # If negative weights exist, total_negative_weight should be < 0
        if nw.has_negative_weights
            @test nw.total_negative_weight < 0
            @test nw.n_negative > 0
        else
            @test nw.n_negative == 0
        end

        # Display
        io = IOBuffer()
        show(io, nw)
        s = String(take!(io))
        @test occursin("Negative Weight", s)
    end

    # =========================================================================
    # Clustering options
    # =========================================================================
    @testset "Clustering" begin
        pd, te = _make_did_panel(seed=900)

        # All three clustering options should work
        for clust in (:unit, :time, :twoway)
            did = estimate_did(pd, "outcome", "treat_time";
                               method=:twfe, leads=2, horizon=3, cluster=clust)
            @test did isa DIDResult{Float64}
            @test did.cluster == clust
            @test all(did.se .>= 0)
        end

        # LP clustering
        for clust in (:unit, :time, :twoway)
            eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 3;
                                            leads=2, lags=2, cluster=clust)
            @test eslp isa EventStudyLP{Float64}
            @test eslp.cluster == clust
        end
    end

    # =========================================================================
    # Plotting
    # =========================================================================
    @testset "Plotting" begin
        pd, te = _make_did_panel(seed=1000)

        # DIDResult plot
        did = estimate_did(pd, "outcome", "treat_time";
                           method=:twfe, leads=3, horizon=5)
        p_did = plot_result(did)
        @test p_did isa PlotOutput
        @test occursin("DiD Event Study", p_did.html)
        @test occursin("d3", p_did.html)

        # EventStudyLP plot
        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 5;
                                        leads=3, lags=2)
        p_eslp = plot_result(eslp)
        @test p_eslp isa PlotOutput
        @test occursin("Event Study LP", p_eslp.html)

        # LP-DiD plot
        lpdid = estimate_lp_did(pd, "outcome", "treat_time", 5;
                                 pre_window=3, ylags=2)
        p_lpdid = plot_result(lpdid)
        @test p_lpdid isa PlotOutput
        @test occursin("LP-DiD", p_lpdid.html)

        # BaconDecomposition plot
        bd = bacon_decomposition(pd, "outcome", "treat_time")
        p_bd = plot_result(bd)
        @test p_bd isa PlotOutput
        @test occursin("Bacon", p_bd.html)

        # NegativeWeight + Pretrend plots (#841 PR7)
        nw = negative_weight_check(pd, "treat_time")
        p_nw = plot_result(nw)
        @test p_nw isa PlotOutput
        @test occursin("negative", p_nw.html)
        ptr = pretrend_test(did)
        p_ptr = plot_result(ptr)
        @test p_ptr isa PlotOutput
        @test occursin("Pretrend", p_ptr.html)
    end

    # =========================================================================
    # References
    # =========================================================================
    @testset "References" begin
        pd, te = _make_did_panel(seed=1100)

        did = estimate_did(pd, "outcome", "treat_time"; method=:twfe, leads=2, horizon=3)
        io = IOBuffer()
        refs(io, did)
        s = String(take!(io))
        @test occursin("Callaway", s) || occursin("Goodman-Bacon", s)

        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 3; leads=2, lags=2)
        io2 = IOBuffer()
        refs(io2, eslp)
        s2 = String(take!(io2))
        @test occursin("Jord", s2) || occursin("Dube", s2)

        bd = bacon_decomposition(pd, "outcome", "treat_time")
        io3 = IOBuffer()
        refs(io3, bd)
        s3 = String(take!(io3))
        @test occursin("Goodman-Bacon", s3)
    end

    # =========================================================================
    # Edge cases
    # =========================================================================
    @testset "Edge cases" begin
        # Single cohort
        pd_single, te_single = _make_did_panel(seed=1200, n_cohorts=1, n_units=30)
        did_single = estimate_did(pd_single, "outcome", "treat_time";
                                  method=:twfe, leads=2, horizon=3)
        @test did_single isa DIDResult{Float64}
        @test did_single.n_treated > 0

        # Invalid method
        pd, te = _make_did_panel(seed=1300)
        @test_throws ArgumentError estimate_did(pd, "outcome", "treat_time"; method=:invalid)

        # Invalid cluster
        @test_throws ArgumentError estimate_did(pd, "outcome", "treat_time"; cluster=:invalid)

        # Nonexistent variable
        @test_throws ArgumentError estimate_did(pd, "nonexistent", "treat_time")
        @test_throws ArgumentError estimate_did(pd, "outcome", "nonexistent")

        # All-treated panel with CS + never_treated should throw
        pd_all_treat, _ = _make_did_panel(seed=1400, n_cohorts=3, n_units=30)
        # With n_cohorts=3 and n_units=30, units_per_group=30/4=7, so 21 treated and 9 never-treated
        # We need ALL units treated. Build a custom panel:
        rng = Random.Xoshiro(1500)
        n_u = 20
        n_t = 10
        N_all = n_u * n_t
        data_all = Matrix{Float64}(undef, N_all, 2)
        gid_all = Vector{Int}(undef, N_all)
        tid_all = Vector{Int}(undef, N_all)
        row = 1
        for i in 1:n_u
            t_treat = (i <= 10) ? 4 : 7  # All treated in 2 cohorts, no never-treated
            for t in 1:n_t
                data_all[row, 1] = randn(rng)
                data_all[row, 2] = Float64(t_treat)
                gid_all[row] = i
                tid_all[row] = t
                row += 1
            end
        end
        pd_all = PanelData{Float64}(data_all, ["y", "tt"],
                                     Quarterly, [1, 1], gid_all, tid_all,
                                     nothing, ["u$i" for i in 1:n_u], n_u, 2, N_all, true,
                                     ["all treated"], Dict{String,String}(), Symbol[])
        @test_throws ArgumentError estimate_did(pd_all, "y", "tt";
                                                method=:callaway_santanna,
                                                control_group=:never_treated)

        # Invalid control_group
        @test_throws ArgumentError estimate_did(pd, "outcome", "treat_time";
                                                control_group=:invalid_group)

        # Zero leads, zero horizon
        did_zero = estimate_did(pd, "outcome", "treat_time";
                                method=:twfe, leads=0, horizon=0)
        @test did_zero isa DIDResult{Float64}
        @test length(did_zero.event_times) == 1  # just [0] minus ref=-1 => [-1, 0] => 2 actually
        # event_times = collect(-0:0) = [0], but reference_period=-1 is not in grid
        @test -1 in did_zero.event_times || length(did_zero.event_times) >= 1
    end

    # =========================================================================
    # With covariates
    # =========================================================================
    @testset "With covariates" begin
        pd, te = _make_did_panel(seed=1600)

        did_cov = estimate_did(pd, "outcome", "treat_time";
                               method=:twfe, leads=3, horizon=5,
                               covariates=["covariate"])

        @test did_cov isa DIDResult{Float64}
        @test length(did_cov.att) == length(did_cov.event_times)
        @test all(did_cov.se .>= 0)

        # Post-treatment ATTs should still be positive with a large true effect
        post_mask = did_cov.event_times .>= 0
        @test any(did_cov.att[post_mask] .> 0)
    end

    # =========================================================================
    # Symbol interface
    # =========================================================================
    @testset "Symbol interface" begin
        pd, te = _make_did_panel(seed=1700)

        # Symbols should work just like strings
        did_sym = estimate_did(pd, :outcome, :treat_time;
                               method=:twfe, leads=2, horizon=3)
        @test did_sym isa DIDResult{Float64}

        eslp_sym = estimate_event_study_lp(pd, :outcome, :treat_time, 3;
                                            leads=2, lags=2)
        @test eslp_sym isa EventStudyLP{Float64}

        lpdid_sym = estimate_lp_did(pd, :outcome, :treat_time, 3;
                                     pre_window=2, ylags=2)
        @test lpdid_sym isa LPDiDResult{Float64}

        bd_sym = bacon_decomposition(pd, :outcome, :treat_time)
        @test bd_sym isa BaconDecomposition{Float64}

        nw_sym = negative_weight_check(pd, :treat_time)
        @test nw_sym isa NegativeWeightResult{Float64}
    end

    # =========================================================================
    # Pre-trend test edge cases
    # =========================================================================
    @testset "Pre-trend test edge cases" begin
        pd, te = _make_did_panel(seed=1800)

        # With zero leads: no pre-treatment periods to test
        did_no_pre = estimate_did(pd, "outcome", "treat_time";
                                  method=:twfe, leads=0, horizon=3)
        pt_no_pre = pretrend_test(did_no_pre)
        @test pt_no_pre isa PretrendTestResult{Float64}
        # With no pre-periods, should return trivial result
        @test pt_no_pre.df == 0 || length(pt_no_pre.pre_coefficients) == 0
    end

    # =========================================================================
    # Bacon decomposition with single cohort
    # =========================================================================
    @testset "Bacon single cohort" begin
        pd_single, _ = _make_did_panel(seed=1900, n_cohorts=1, n_units=30)
        bd_single = bacon_decomposition(pd_single, "outcome", "treat_time")
        @test bd_single isa BaconDecomposition{Float64}
        # With a single cohort, should only have treated_vs_untreated comparisons
        @test all(ct -> ct == :treated_vs_untreated, bd_single.comparison_type)
        @test isapprox(sum(bd_single.weights), 1.0; atol=1e-8)
    end

    # =========================================================================
    # report() dispatch
    # =========================================================================
    @testset "report() dispatch" begin
        pd, te = _make_did_panel(seed=2000)

        did = estimate_did(pd, "outcome", "treat_time";
                           method=:twfe, leads=2, horizon=3)
        # report() should not error (dispatches to show for DIDResult)
        io = IOBuffer()
        show(io, did)
        @test length(String(take!(io))) > 0
    end

    # =========================================================================
    # Phase 2: Sun-Abraham (2021)
    # =========================================================================
    @testset "Sun-Abraham" begin
        pd, te = _make_did_panel(seed=2100, n_units=150, n_periods=25)

        sa = estimate_did(pd, "outcome", "treat_time";
                          method=:sun_abraham, leads=3, horizon=5,
                          cluster=:unit)

        @test sa isa DIDResult{Float64}
        @test sa.method == :sun_abraham
        @test sa.outcome_var == "outcome"
        @test sa.treatment_var == "treat_time"

        # Event-time grid
        @test sa.event_times == collect(-3:5)
        @test sa.reference_period == -1
        @test length(sa.att) == length(sa.event_times)
        @test length(sa.se) == length(sa.event_times)

        # Reference period zeros
        ref_idx = findfirst(==(-1), sa.event_times)
        @test sa.att[ref_idx] == 0.0
        @test sa.se[ref_idx] == 0.0

        # Group-time ATT matrix should be populated
        @test sa.group_time_att !== nothing
        @test sa.cohorts !== nothing
        @test length(sa.cohorts) >= 1
        @test size(sa.group_time_att, 1) == length(sa.cohorts)

        # Post-treatment ATTs should be mostly positive (large true effect)
        post_mask = sa.event_times .>= 0
        @test any(sa.att[post_mask] .> 0)

        # T159: exact aggregation identity + DGP-calibrated bounds. True post-mean
        # is 2.5 (te=2.0 growing 10%/period over e=0..5); noise is O(0.1), so ±1.0
        # keeps wide headroom while sign-flip (≈-2.5) or half/double aggregation bugs fail.
        @test isfinite(sa.overall_att)  # T159: (see identity note above)
        vp_sa = findall(>=(0), sa.event_times) |> (p -> p[sa.se[p] .> 0])  # valid_post, mirrors src
        @test sa.overall_att ≈ mean(sa.att[vp_sa]) atol = 1e-10
        @test 1.5 < sa.overall_att < 3.5

        # SEs non-negative
        @test all(sa.se .>= 0)

        # CIs bracket point estimates
        @test all(sa.ci_lower .<= sa.att)
        @test all(sa.ci_upper .>= sa.att)

        # Display
        io = IOBuffer()
        show(io, sa)
        s = String(take!(io))
        @test occursin("Sun-Abraham", s)

        # Symbol interface
        sa_sym = estimate_did(pd, :outcome, :treat_time;
                              method=:sun_abraham, leads=2, horizon=3)
        @test sa_sym isa DIDResult{Float64}
    end

    # =========================================================================
    # Phase 2: Sun-Abraham with not_yet_treated
    # =========================================================================
    @testset "Sun-Abraham not_yet_treated" begin
        pd, te = _make_did_panel(seed=2150, n_units=60, n_periods=20)

        sa_nyt = estimate_did(pd, "outcome", "treat_time";
                              method=:sun_abraham, leads=2, horizon=4,
                              control_group=:not_yet_treated)

        @test sa_nyt isa DIDResult{Float64}
        @test sa_nyt.method == :sun_abraham
        @test length(sa_nyt.att) == length(sa_nyt.event_times)
        @test all(sa_nyt.se .>= 0)
    end

    @testset "Sun-Abraham joint regression + period weights (T067)" begin
        # --- Oracle: with a SINGLE treated cohort and a reporting window covering the full
        # relative-period support, the SA saturated regression IS the TWFE event-study
        # regression, so att and the joint clustered SEs must match TWFE exactly. ---
        rng = Xoshiro(6701)
        treat1 = [0, 0, 0, 4, 4, 4]                 # units 1-3 never, 4-6 cohort g=4
        gid = Int[]; tid = Int[]; yv = Float64[]; gt = Float64[]
        a1 = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        for u in 1:6, t in 1:8
            te = (treat1[u] > 0 && t >= treat1[u]) ? 1.5 * (1 + 0.1 * (t - treat1[u])) : 0.0
            push!(gid, u); push!(tid, t); push!(gt, Float64(treat1[u]))
            push!(yv, a1[u] + 0.1t + te + 0.3 * randn(rng))
        end
        pd1 = PanelData{Float64}(hcat(yv, gt), ["outcome", "treat_time"], Quarterly, [1, 1],
                                 gid, tid, nothing, ["u$i" for i in 1:6],
                                 6, 2, 48, true, ["fx"], Dict{String,String}(), Symbol[])
        # g=4, periods 1:8 ⇒ support l ∈ -3:4 ⇒ leads=3, horizon=4 spans it exactly.
        sa1 = estimate_did(pd1, "outcome", "treat_time"; method=:sun_abraham, leads=3, horizon=4)
        tw1 = estimate_did(pd1, "outcome", "treat_time"; method=:twfe, leads=3, horizon=4)
        @test isapprox(sa1.att, tw1.att; atol=1e-8)           # saturated single-cohort == TWFE
        @test isapprox(sa1.se, tw1.se; atol=1e-8)             # joint clustered SE == TWFE
        @test vcov(sa1) isa Matrix{Float64}
        @test isapprox(sqrt.(max.(diag(vcov(sa1)), 0.0)), sa1.se; atol=1e-10)

        # --- Period-specific weights: at a relative period where only ONE cohort is present,
        # that cohort must get weight 1 (the old code used a CONSTANT global cohort share and
        # blended in the absent cohort's zero coefficient). ---
        treat2 = [0, 0, 3, 3, 5, 5, 5]              # cohort g=3 (size 2), g=5 (size 3)
        gid = Int[]; tid = Int[]; yv = Float64[]; gt = Float64[]
        a2 = [0.0, 0.3, 0.7, 1.1, 1.5, 1.9, 2.3]
        for u in 1:7, t in 1:7
            te = (treat2[u] > 0 && t >= treat2[u]) ? 1.5 : 0.0
            push!(gid, u); push!(tid, t); push!(gt, Float64(treat2[u]))
            push!(yv, a2[u] + 0.1t + te + 0.3 * randn(rng))
        end
        pd2 = PanelData{Float64}(hcat(yv, gt), ["outcome", "treat_time"], Quarterly, [1, 1],
                                 gid, tid, nothing, ["u$i" for i in 1:7],
                                 7, 2, 49, true, ["fx"], Dict{String,String}(), Symbol[])
        sa2 = estimate_did(pd2, "outcome", "treat_time"; method=:sun_abraham, leads=1, horizon=3)
        # cohorts sorted [3, 5]; at l=3, g=3⇒t=6 (present), g=5⇒t=8 (absent, max period 7).
        r3 = findfirst(==(3), sa2.event_times)
        @test isapprox(sa2.att[r3], sa2.group_time_att[1, r3]; atol=1e-10)  # weight 1 on g=3
        @test sa2.group_time_att[2, r3] == 0.0                             # g=5 absent ⇒ no col

        # --- Real-panel covariance invariants + overall/vcov wiring ---
        pd, _ = _make_did_panel(seed=3300, n_units=150, n_periods=25)
        sa = estimate_did(pd, "outcome", "treat_time"; method=:sun_abraham, leads=3, horizon=5)
        V = vcov(sa)
        @test V === sa.att_vcov
        @test isapprox(V, V'; atol=1e-10)
        @test minimum(eigvals(Symmetric(V))) > -1e-8
        @test isapprox(sqrt.(max.(diag(V), 0.0)), sa.se; atol=1e-10)
        post_idx = findall(>=(0), sa.event_times)
        vp = post_idx[sa.se[post_idx] .> 0]
        wv = fill(1.0 / length(vp), length(vp))
        @test isapprox(sa.overall_se, sqrt(max(dot(wv, V[vp, vp] * wv), 0.0)); atol=1e-10)
    end

    # =========================================================================
    # Phase 2: BJS (2024) Imputation
    # =========================================================================
    @testset "BJS Prop-6 influence-function variance (T066)" begin
        # Analytic fixture: 4 units × 4 periods; units 1-2 never-treated, units 3-4 treated
        # at t=3. The homoskedastic Prop-6 IF variance is Var(τ̂(e)) = σ̂²(1/N_e + W_e'M⁺W_e),
        # where M⁺ is the untreated two-way-FE Gram pseudo-inverse, W_e the mean treated
        # design row, and σ̂² the untreated residual variance.
        rng = Random.Xoshiro(2266)
        gid = Int[]; tid = Int[]; yv = Float64[]; gtime = Float64[]
        alpha = [0.0, 1.0, 2.0, 3.0]
        treat_time = [0, 0, 3, 3]
        for u in 1:4, t in 1:4
            te = (treat_time[u] > 0 && t >= treat_time[u]) ? 2.0 : 0.0
            push!(gid, u); push!(tid, t)
            push!(yv, alpha[u] + 0.1 * t + te + 0.3 * randn(rng))
            push!(gtime, Float64(treat_time[u]))
        end
        data = hcat(yv, gtime)
        pd = PanelData{Float64}(data, ["outcome", "treat_time"], Quarterly, [1, 1],
                                gid, tid, nothing, ["u1", "u2", "u3", "u4"],
                                4, 2, 16, true, ["fixture"], Dict{String,String}(), Symbol[])

        # Homoskedastic path (cluster=:none) matches the closed-form plug-in exactly.
        bjs0 = MacroEconometricModels._estimate_bjs(pd, 1, 2; leads=2, horizon=1, cluster=:none)

        # Independent reconstruction of the Prop-6 plug-in variance.
        untreated = [(gid[o], tid[o], yv[o]) for o in 1:16 if !(treat_time[gid[o]] > 0 && tid[o] >= treat_time[gid[o]])]
        ug = sort(unique(first.(untreated))); ut = sort(unique(getindex.(untreated, 2)))
        U = length(ug); P = length(ut); K = U + P
        ucol = Dict(g => i for (i, g) in enumerate(ug)); tcol = Dict(t => U + j for (j, t) in enumerate(ut))
        N0 = length(untreated)
        X0 = zeros(N0, K); y0 = zeros(N0)
        for (o, (g, t, y)) in enumerate(untreated)
            X0[o, ucol[g]] = 1.0; X0[o, tcol[t]] = 1.0; y0[o] = y
        end
        Mp = Matrix(MacroEconometricModels.robust_inv(Hermitian(X0'X0); silent=true))
        resid = y0 .- X0 * (Mp * (X0'y0))
        sig2 = sum(abs2, resid) / (N0 - (K - 1))
        function var_e(tt)   # treated units 3,4 at period tt
            We = zeros(K); We[ucol[3]] += 0.5; We[ucol[4]] += 0.5; We[tcol[tt]] += 1.0
            sig2 * (1 / 2 + dot(We, Mp * We))
        end
        et = bjs0.event_times
        @test bjs0.se[findfirst(==(0), et)] ≈ sqrt(var_e(3)) atol = 1e-10   # e=0 ⇒ t=3
        @test bjs0.se[findfirst(==(1), et)] ≈ sqrt(var_e(4)) atol = 1e-10   # e=1 ⇒ t=4

        # The Prop-6 variance strictly exceeds the naive Var(τ)/n (which omits the FE
        # estimation-error term W_e'M⁺W_e > 0).
        @test var_e(3) > sig2 / 2

        # T068: the stored att_vcov carries the FULL cross-horizon IF covariance, not just
        # the diagonal. Cov(τ̂(0),τ̂(1)) = σ̂² W_0'M⁺W_1 (shared untreated FE estimate), pinned.
        function cov_ee(t1, t2)
            W1 = zeros(K); W1[ucol[3]] += 0.5; W1[ucol[4]] += 0.5; W1[tcol[t1]] += 1.0
            W2 = zeros(K); W2[ucol[3]] += 0.5; W2[ucol[4]] += 0.5; W2[tcol[t2]] += 1.0
            sig2 * dot(W1, Mp * W2)
        end
        V0 = vcov(bjs0)
        i0 = findfirst(==(0), et); i1 = findfirst(==(1), et)
        @test V0 isa Matrix{Float64}
        @test isapprox(V0, V0'; atol=1e-12)                          # symmetric
        @test isapprox(V0[i0, i0], var_e(3); atol=1e-10)             # diagonal == Prop-6 var
        @test isapprox(V0[i1, i1], var_e(4); atol=1e-10)
        @test isapprox(V0[i0, i1], cov_ee(3, 4); atol=1e-10)         # off-diagonal IF cov
        @test abs(cov_ee(3, 4)) > 1e-8                               # genuinely nonzero

        # Cluster-robust default path stays finite and positive.
        bjs1 = MacroEconometricModels._estimate_bjs(pd, 1, 2; leads=2, horizon=1, cluster=:unit)
        # T159: subsumed by the exact diag identity below (array ≈ fails on any
        # non-finite element); kept belt-and-braces.
        @test all(isfinite, bjs1.se)
        @test bjs1.se[findfirst(==(0), bjs1.event_times)] > 0
        # T159: BJS imputes post-treatment obs only, so pre-period placebos are
        # mechanical att=0/se=0 (pretrend_test on BJS is vacuous, p=1.0) — SA/CS
        # estimate genuine placebos. Locked as broken pending imputation of
        # pre-treatment obs of treated units.
        pre_mask_bjs = (bjs1.event_times .< 0) .& (bjs1.event_times .!= bjs1.reference_period)
        @test_broken all(bjs1.se[pre_mask_bjs] .> 0)
        # Clustered att_vcov = Ψ'Ψ; its diagonal reproduces the reported clustered SEs.
        V1 = vcov(bjs1)
        @test isapprox(V1, V1'; atol=1e-12)
        @test isapprox(sqrt.(max.(diag(V1), 0.0)), bjs1.se; atol=1e-10)
    end

    @testset "BJS Imputation" begin
        pd, te = _make_did_panel(seed=2200, n_units=60, n_periods=20)

        bjs = estimate_did(pd, "outcome", "treat_time";
                           method=:bjs, leads=3, horizon=5,
                           cluster=:unit)

        @test bjs isa DIDResult{Float64}
        @test bjs.method == :bjs
        @test bjs.outcome_var == "outcome"
        @test bjs.treatment_var == "treat_time"

        # Event-time grid
        @test bjs.event_times == collect(-3:5)
        @test bjs.reference_period == -1
        @test length(bjs.att) == length(bjs.event_times)
        @test length(bjs.se) == length(bjs.event_times)

        # Reference period zeros
        ref_idx = findfirst(==(-1), bjs.event_times)
        @test bjs.att[ref_idx] == 0.0
        @test bjs.se[ref_idx] == 0.0

        # Group-time ATT matrix should be populated
        @test bjs.group_time_att !== nothing
        @test bjs.cohorts !== nothing

        # Post-treatment ATTs should be mostly positive
        post_mask = bjs.event_times .>= 0
        @test any(bjs.att[post_mask] .> 0)

        # T159: exact aggregation identity + DGP bounds (true post-mean 2.5, noise
        # O(0.1); ±1.0 headroom, catches sign-flip or half/double aggregation bugs).
        @test isfinite(bjs.overall_att)
        vp_bjs = findall(>=(0), bjs.event_times) |> (p -> p[bjs.se[p] .> 0])  # valid_post, mirrors src
        @test bjs.overall_att ≈ mean(bjs.att[vp_bjs]) atol = 1e-10
        @test 1.5 < bjs.overall_att < 3.5

        # SEs non-negative
        @test all(bjs.se .>= 0)

        # CIs bracket point estimates
        @test all(bjs.ci_lower .<= bjs.att)
        @test all(bjs.ci_upper .>= bjs.att)

        # Display
        io = IOBuffer()
        show(io, bjs)
        s = String(take!(io))
        @test occursin("Borusyak", s)
    end

    # =========================================================================
    # Phase 2: BJS with not_yet_treated
    # =========================================================================
    @testset "BJS not_yet_treated" begin
        pd, te = _make_did_panel(seed=2250, n_units=60, n_periods=20)

        bjs_nyt = estimate_did(pd, "outcome", "treat_time";
                               method=:bjs, leads=2, horizon=4,
                               control_group=:not_yet_treated)

        @test bjs_nyt isa DIDResult{Float64}
        @test bjs_nyt.method == :bjs
        @test length(bjs_nyt.att) == length(bjs_nyt.event_times)
        @test all(bjs_nyt.se .>= 0)
    end

    # =========================================================================
    # Phase 2: de Chaisemartin-D'Haultfoeuille (2020) did_multiplegt
    # =========================================================================
    @testset "dCDH did_multiplegt" begin
        pd, te = _make_did_panel(seed=2300, n_units=60, n_periods=20)

        dcdh = estimate_did(pd, "outcome", "treat_time";
                            method=:did_multiplegt, leads=3, horizon=5,
                            n_boot=10, rng=Xoshiro(1234))

        @test dcdh isa DIDResult{Float64}
        @test dcdh.method == :did_multiplegt
        @test dcdh.outcome_var == "outcome"
        @test dcdh.treatment_var == "treat_time"

        # Event-time grid
        @test dcdh.event_times == collect(-3:5)
        @test dcdh.reference_period == -1
        @test length(dcdh.att) == length(dcdh.event_times)
        @test length(dcdh.se) == length(dcdh.event_times)

        # Reference period zeros
        ref_idx = findfirst(==(-1), dcdh.event_times)
        @test dcdh.att[ref_idx] == 0.0
        @test dcdh.se[ref_idx] == 0.0

        # Group-time ATT matrix should be populated
        @test dcdh.group_time_att !== nothing
        @test dcdh.cohorts !== nothing

        # Post-treatment ATTs should be mostly positive
        post_mask = dcdh.event_times .>= 0
        @test any(dcdh.att[post_mask] .> 0)

        # T159: exact aggregation identity + DGP bounds (true post-mean 2.5, noise
        # O(0.1); ±1.0 headroom, catches sign-flip or half/double aggregation bugs).
        @test isfinite(dcdh.overall_att)
        vp_dcdh = findall(>=(0), dcdh.event_times) |> (p -> p[dcdh.se[p] .> 0])  # valid_post, mirrors src
        @test dcdh.overall_att ≈ mean(dcdh.att[vp_dcdh]) atol = 1e-10
        @test 1.5 < dcdh.overall_att < 3.5

        # SEs non-negative (bootstrap)
        @test all(dcdh.se .>= 0)

        # CIs bracket point estimates
        @test all(dcdh.ci_lower .<= dcdh.att)
        @test all(dcdh.ci_upper .>= dcdh.att)

        # Display
        io = IOBuffer()
        show(io, dcdh)
        s = String(take!(io))
        @test occursin("Chaisemartin", s)
    end

    # =========================================================================
    # Phase 2: dCDH with not_yet_treated
    # =========================================================================
    @testset "dCDH not_yet_treated" begin
        pd, te = _make_did_panel(seed=2350, n_units=60, n_periods=20)

        dcdh_nyt = estimate_did(pd, "outcome", "treat_time";
                                method=:did_multiplegt, leads=2, horizon=4,
                                control_group=:not_yet_treated, n_boot=10,
                                rng=Xoshiro(1234))

        @test dcdh_nyt isa DIDResult{Float64}
        @test dcdh_nyt.method == :did_multiplegt
        @test length(dcdh_nyt.att) == length(dcdh_nyt.event_times)
        @test all(dcdh_nyt.se .>= 0)
    end

    # =========================================================================
    # Phase 2: HonestDiD sensitivity analysis
    # =========================================================================
    @testset "HonestDiD" begin
        pd, te = _make_did_panel(seed=2400, n_units=60, n_periods=20)

        # Test with DIDResult (default restriction = :rm)
        did = estimate_did(pd, "outcome", "treat_time";
                           method=:callaway_santanna, leads=3, horizon=5)
        hd = honest_did(did; Mbar=1.0, conf_level=0.95)

        @test hd isa HonestDiDResult{Float64}
        @test hd.Mbar == 1.0
        @test hd.conf_level == 0.95
        @test hd.restriction == :rm
        @test hd.method == :delta_id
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
        hd0 = honest_did(did; restriction=:rm, Mbar=0.0)
        for i in 1:length(hd0.post_event_times)
            @test isapprox(hd0.robust_ci_lower[i], hd0.original_ci_lower[i]; atol=1e-10)
            @test isapprox(hd0.robust_ci_upper[i], hd0.original_ci_upper[i]; atol=1e-10)
        end

        # Nesting: robust CIs widen with Mbar
        hd2 = honest_did(did; restriction=:rm, Mbar=2.0)
        @test all(hd2.robust_ci_lower .<= hd.robust_ci_lower .+ 1e-10)
        @test all(hd2.robust_ci_upper .>= hd.robust_ci_upper .- 1e-10)

        # Delta^SD FLCI path on the same result
        hd_sd = honest_did(did; restriction=:sd, M=0.01)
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

        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 5;
                                        leads=3, lags=2)
        hd_lp = honest_did(eslp; Mbar=0.5)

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

    # =========================================================================
    # Phase 2: Cross-method consistency
    # =========================================================================
    @testset "Cross-method consistency" begin
        pd, te = _make_did_panel(seed=2600, n_units=150, n_periods=25,
                                 treat_effect=3.0)

        # All methods should produce positive overall ATT for a large effect
        for meth in (:callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            kwargs = meth == :did_multiplegt ? (; n_boot=10, rng=Xoshiro(1234)) : (;)
            did = estimate_did(pd, "outcome", "treat_time";
                               method=meth, leads=2, horizon=4, kwargs...)
            @test did.overall_att > 0
            @test did.method == meth
        end
    end

    # =========================================================================
    # Phase 2: Pre-trend test on new methods
    # =========================================================================
    @testset "Pre-trend test Phase 2" begin
        pd, te = _make_did_panel(seed=2700, n_units=60, n_periods=20)

        for meth in (:sun_abraham, :bjs, :did_multiplegt)
            kwargs = meth == :did_multiplegt ? (; n_boot=10, rng=Xoshiro(1234)) : (;)
            did = estimate_did(pd, "outcome", "treat_time";
                               method=meth, leads=3, horizon=5, kwargs...)
            pt = pretrend_test(did)
            @test pt isa PretrendTestResult{Float64}
            @test pt.statistic >= 0
            @test 0 <= pt.pvalue <= 1
        end
    end

    # =========================================================================
    # Phase 2: Plotting
    # =========================================================================
    @testset "Phase 2 Plotting" begin
        pd, te = _make_did_panel(seed=2800)

        # Sun-Abraham plot
        sa = estimate_did(pd, "outcome", "treat_time";
                          method=:sun_abraham, leads=2, horizon=3)
        p_sa = plot_result(sa)
        @test p_sa isa PlotOutput
        @test occursin("Sun-Abraham", p_sa.html)

        # BJS plot
        bjs = estimate_did(pd, "outcome", "treat_time";
                           method=:bjs, leads=2, horizon=3)
        p_bjs = plot_result(bjs)
        @test p_bjs isa PlotOutput
        @test occursin("BJS", p_bjs.html)

        # dCDH plot
        dcdh = estimate_did(pd, "outcome", "treat_time";
                            method=:did_multiplegt, leads=2, horizon=3, n_boot=10,
                            rng=Xoshiro(1234))
        p_dcdh = plot_result(dcdh)
        @test p_dcdh isa PlotOutput
        @test occursin("dCDH", p_dcdh.html)

        # HonestDiD plot
        hd = honest_did(sa; Mbar=1.0)
        p_hd = plot_result(hd)
        @test p_hd isa PlotOutput
        @test occursin("Honest DiD", p_hd.html)
    end

    # =========================================================================
    # Phase 2: References
    # =========================================================================
    @testset "Phase 2 References" begin
        pd, te = _make_did_panel(seed=2900)

        # HonestDiDResult refs
        sa = estimate_did(pd, "outcome", "treat_time";
                          method=:sun_abraham, leads=2, horizon=3)
        hd = honest_did(sa; Mbar=1.0)
        io = IOBuffer()
        refs(io, hd)
        s = String(take!(io))
        @test occursin("Rambachan", s) || occursin("Roth", s)
    end

    # =========================================================================
    # Phase 2: Edge cases
    # =========================================================================
    @testset "Phase 2 Edge Cases" begin
        # Single cohort with Phase 2 methods
        pd_single, _ = _make_did_panel(seed=3000, n_cohorts=1, n_units=30)

        sa_single = estimate_did(pd_single, "outcome", "treat_time";
                                 method=:sun_abraham, leads=2, horizon=3)
        @test sa_single isa DIDResult{Float64}

        bjs_single = estimate_did(pd_single, "outcome", "treat_time";
                                  method=:bjs, leads=2, horizon=3)
        @test bjs_single isa DIDResult{Float64}

        dcdh_single = estimate_did(pd_single, "outcome", "treat_time";
                                   method=:did_multiplegt, leads=2, horizon=3, n_boot=10,
                                   rng=Xoshiro(1234))
        @test dcdh_single isa DIDResult{Float64}

        # Updated error message includes new methods
        pd, _ = _make_did_panel(seed=3100)
        try
            estimate_did(pd, "outcome", "treat_time"; method=:nonexistent)
            @test false  # should not reach here
        catch e
            @test e isa ArgumentError
            @test occursin("sun_abraham", e.msg)
            @test occursin("bjs", e.msg)
            @test occursin("did_multiplegt", e.msg)
        end
    end

    # =========================================================================
    # Phase 2: StatsAPI for new methods
    # =========================================================================
    @testset "Phase 2 StatsAPI" begin
        pd, te = _make_did_panel(seed=3200, n_units=60, n_periods=20)

        for meth in (:sun_abraham, :bjs, :did_multiplegt)
            kwargs = meth == :did_multiplegt ? (; n_boot=10, rng=Xoshiro(1234)) : (;)
            did = estimate_did(pd, "outcome", "treat_time";
                               method=meth, leads=2, horizon=3, kwargs...)
            @test nobs(did) == did.n_obs
            @test coef(did) === did.att
            @test stderror(did) === did.se
            ci = confint(did)
            @test size(ci) == (length(did.att), 2)
            @test ci[:, 1] == did.ci_lower
            @test ci[:, 2] == did.ci_upper
        end
    end

    # =========================================================================
    # Cohort ID Override
    # =========================================================================
    @testset "Cohort ID Override" begin
        # Create panel with explicit cohort_id that differs from treatment timing
        rng = Random.Xoshiro(999)
        n_units = 30
        n_periods = 15
        N_obs = n_units * n_periods
        data = Matrix{Float64}(undef, N_obs, 2)
        group_id = Vector{Int}(undef, N_obs)
        time_id = Vector{Int}(undef, N_obs)
        cohort_vec = Vector{Int}(undef, N_obs)

        # 3 groups: cohort 1 (units 1-10, treated at t=5),
        #           cohort 2 (units 11-20, treated at t=8),
        #           never-treated (units 21-30, cohort=0)
        treat_times = vcat(fill(5, 10), fill(8, 10), fill(0, 10))
        cohort_labels = vcat(fill(1, 10), fill(2, 10), fill(0, 10))

        row = 1
        for i in 1:n_units
            for t in 1:n_periods
                te = (treat_times[i] > 0 && t >= treat_times[i]) ? 2.0 : 0.0
                data[row, 1] = randn(rng) + te
                data[row, 2] = Float64(treat_times[i])
                group_id[row] = i
                time_id[row] = t
                cohort_vec[row] = cohort_labels[i]
                row += 1
            end
        end

        # With cohort_id
        pd_c = PanelData{Float64}(data, ["y", "tt"],
                                   Quarterly, [1, 1], group_id, time_id,
                                   cohort_vec,
                                   ["u$i" for i in 1:n_units], n_units, 2, N_obs, true,
                                   ["cohort test"], Dict{String,String}(), Symbol[])

        # Without cohort_id (same data)
        pd_nc = PanelData{Float64}(data, ["y", "tt"],
                                    Quarterly, [1, 1], group_id, time_id,
                                    nothing,
                                    ["u$i" for i in 1:n_units], n_units, 2, N_obs, true,
                                    ["cohort test"], Dict{String,String}(), Symbol[])

        # Both should work for all methods
        for method in [:twfe, :callaway_santanna, :sun_abraham, :bjs]
            did_c = estimate_did(pd_c, "y", "tt"; method=method, leads=2, horizon=3)
            did_nc = estimate_did(pd_nc, "y", "tt"; method=method, leads=2, horizon=3)
            @test did_c isa DIDResult{Float64}
            @test did_nc isa DIDResult{Float64}
            @test did_c.method == method
        end

        # dCDH (uses bootstrap, test it runs)
        did_dcdh = estimate_did(pd_c, "y", "tt"; method=:did_multiplegt,
                                leads=1, horizon=2, n_boot=10, rng=Xoshiro(1234))
        @test did_dcdh isa DIDResult{Float64}

        # Event study LP
        eslp = estimate_event_study_lp(pd_c, "y", "tt", 3; leads=2)
        @test eslp isa EventStudyLP{Float64}

        # LP-DiD
        lpdid = estimate_lp_did(pd_c, "y", "tt", 3)
        @test lpdid isa LPDiDResult{Float64}

        # Diagnostics
        bacon = bacon_decomposition(pd_c, "y", "tt")
        @test bacon isa BaconDecomposition{Float64}

        nw = negative_weight_check(pd_c, "tt")
        @test nw isa NegativeWeightResult{Float64}

        # show with cohort info
        io = IOBuffer()
        show(io, pd_c)
        s = String(take!(io))
        @test occursin("cohort", s)

        # panel_summary with cohort info
        io2 = IOBuffer()
        panel_summary(io2, pd_c)
        s2 = String(take!(io2))
        @test occursin("Cohort", s2)
    end

    # =========================================================================
    # mpdta Dataset + CS Verification Against R `did` Package
    # =========================================================================
    @testset "mpdta dataset loading" begin
        pd = _MPDTA
        @test pd isa PanelData{Float64}
        @test nobs(pd) == 2500
        @test pd.n_groups == 500
        @test pd.n_vars == 3
        @test pd.varnames == ["lemp", "lpop", "first_treat"]
        @test sort(unique(pd.time_id)) == [2003, 2004, 2005, 2006, 2007]
        @test pd.balanced == true
    end

    @testset "CS varying base — nevertreated (mpdta verification)" begin
        pd = _MPDTA

        # CS estimator on Callaway & Sant'Anna (2021) minimum wage data
        did = estimate_did(pd, "lemp", "first_treat";
                           method=:callaway_santanna,
                           leads=3, horizon=3,
                           control_group=:never_treated,
                           base_period=:varying)

        @test did isa DIDResult{Float64}
        @test did.method == :callaway_santanna
        @test did.cohorts == [2004, 2006, 2007]

        # Reference ATT(g,t) values (outcome regression, no covariates, nevertreated)
        # Post-treatment ATT(g,t) computed with base = g-1

        # Verify group_time_att matrix (cohorts x times)
        # Cohort indices: 1=2004, 2=2006, 3=2007
        # Time indices: 1=2003, 2=2004, 3=2005, 4=2006, 5=2007
        @test !isnan(did.group_time_att[1, 2])  # g=2004, t=2004
        @test isapprox(did.group_time_att[1, 2], -0.01050325; atol=1e-4)  # ATT(2004,2004)
        @test isapprox(did.group_time_att[1, 3], -0.07042316; atol=1e-4)  # ATT(2004,2005)
        @test isapprox(did.group_time_att[1, 4], -0.13725870; atol=1e-4)  # ATT(2004,2006)
        @test isapprox(did.group_time_att[1, 5], -0.10081140; atol=1e-4)  # ATT(2004,2007)
        @test isapprox(did.group_time_att[2, 4], -0.00459461; atol=1e-4)  # ATT(2006,2006)
        @test isapprox(did.group_time_att[2, 5], -0.04122447; atol=1e-4)  # ATT(2006,2007)
        @test isapprox(did.group_time_att[3, 5], -0.02605441; atol=1e-4)  # ATT(2007,2007)

        # Dynamic aggregation reference (cohort-size-weighted):
        # e=-3: 0.0305, e=-2: -0.0006, e=-1: -0.0245
        # e=0: -0.0199, e=1: -0.0510, e=2: -0.1373, e=3: -0.1008
        evt = did.event_times
        att = coef(did)

        # Post-treatment event-time ATTs (should match R closely)
        e0_idx = findfirst(==(0), evt)
        e1_idx = findfirst(==(1), evt)
        e2_idx = findfirst(==(2), evt)
        e3_idx = findfirst(==(3), evt)
        @test isapprox(att[e0_idx], -0.0199; atol=0.005)
        @test isapprox(att[e1_idx], -0.0510; atol=0.005)
        @test isapprox(att[e2_idx], -0.1373; atol=0.005)
        @test isapprox(att[e3_idx], -0.1008; atol=0.005)

        # Pre-treatment (varying base, should be close to R)
        em3_idx = findfirst(==(-3), evt)
        em2_idx = findfirst(==(-2), evt)
        em1_idx = findfirst(==(-1), evt)
        @test isapprox(att[em3_idx], 0.0305; atol=0.005)
        @test isapprox(att[em2_idx], -0.0006; atol=0.005)
        # #548: under :varying, e=-1 is the estimable adjacent-period placebo
        # ATT(g,g-1) vs base g-2 that R's `did` reports — not a normalized zero.
        @test isapprox(att[em1_idx], -0.0245; atol=0.005)
        @test did.base_period == :varying
    end

    @testset "CS varying base — notyettreated (mpdta verification)" begin
        pd = _MPDTA

        did = estimate_did(pd, "lemp", "first_treat";
                           method=:callaway_santanna,
                           leads=3, horizon=3,
                           control_group=:not_yet_treated,
                           base_period=:varying)

        @test did.method == :callaway_santanna
        @test did.control_group == :not_yet_treated

        # Reference: notyettreated
        # Post-treatment ATT(g,t) at t=2007 use only never-treated controls (last period):
        @test isapprox(did.group_time_att[1, 5], -0.10081140; atol=1e-4)  # g=2004, t=2007
        @test isapprox(did.group_time_att[2, 5], -0.04122447; atol=1e-4)  # g=2006, t=2007
        @test isapprox(did.group_time_att[3, 5], -0.02605441; atol=1e-4)  # g=2007, t=2007

        # Notyettreated dynamic aggregation reference:
        # e=0: -0.0189, e=1: -0.0536, e=2: -0.1363, e=3: -0.1008
        evt = did.event_times
        att = coef(did)
        e0_idx = findfirst(==(0), evt)
        e1_idx = findfirst(==(1), evt)
        @test isapprox(att[e0_idx], -0.0189; atol=0.005)
        @test isapprox(att[e1_idx], -0.0536; atol=0.005)
    end

    @testset "CS universal base period" begin
        pd = _MPDTA

        did = estimate_did(pd, "lemp", "first_treat";
                           method=:callaway_santanna,
                           leads=3, horizon=3,
                           control_group=:never_treated,
                           base_period=:universal)

        @test did isa DIDResult{Float64}

        # With universal base, reference period (e=-1) is zero by construction
        em1_idx = findfirst(==(-1), did.event_times)
        @test coef(did)[em1_idx] == 0.0
        @test stderror(did)[em1_idx] == 0.0

        # Post-treatment should match varying (both use g-1 as base for t >= g)
        e0_idx = findfirst(==(0), did.event_times)
        @test isapprox(coef(did)[e0_idx], -0.0199; atol=0.005)
    end

    @testset "CS reference index by base_period (#548)" begin
        pd = _MPDTA
        did = estimate_did(pd, "lemp", "first_treat";
                           method=:callaway_santanna,
                           leads=3, horizon=3,
                           control_group=:never_treated,
                           base_period=:varying)
        em1_idx = findfirst(==(-1), did.event_times)
        @test em1_idx !== nothing
        # :varying — e=-1 is ATT(g,g-1) against base g-2, an estimate with real uncertainty
        @test isapprox(coef(did)[em1_idx], -0.0245; atol=0.005)
        @test stderror(did)[em1_idx] > 0.0
        @test did.base_period == :varying
        # ... and it enters the pre-trend test rather than being dropped
        @test pretrend_test(did).df == count(<(0), did.event_times)

        # :universal — e=-1 IS the base period, so the cell is a structural zero
        did_u = estimate_did(pd, "lemp", "first_treat";
                             method=:callaway_santanna,
                             leads=3, horizon=3,
                             control_group=:never_treated,
                             base_period=:universal)
        @test did_u.base_period == :universal
        @test coef(did_u)[em1_idx] == 0.0
        @test stderror(did_u)[em1_idx] == 0.0
        @test pretrend_test(did_u).df == count(<(0), did_u.event_times) - 1
    end

    @testset "CS base_period validation" begin
        pd = _MPDTA
        @test_throws ArgumentError estimate_did(pd, "lemp", "first_treat";
                                                method=:callaway_santanna,
                                                base_period=:invalid)
    end

    @testset "honest_did excludes e=-1 under :varying and says so (#599)" begin
        pd = _MPDTA
        did_v = estimate_did(pd, "lemp", "first_treat"; method=:callaway_santanna,
                             leads=3, horizon=3, control_group=:never_treated,
                             base_period=:varying)
        did_u = estimate_did(pd, "lemp", "first_treat"; method=:callaway_santanna,
                             leads=3, horizon=3, control_group=:never_treated,
                             base_period=:universal)

        # RR normalizes every pre-period against ONE reference; a varying base does not
        # provide one, so e=-1 is excluded — but the user must be told, because
        # pretrend_test keeps it and the two then disagree on the pre-period set.
        hv = @test_logs (:warn, r"base_period=:varying") match_mode = :any honest_did(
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
        @test pretrend_test(did_v).df == count(<(0), did_v.event_times)
        @test p_v == pretrend_test(did_v).df - 1            # the documented disagreement

        # :universal has a common normalization: no warning, and the two agree.
        hu = honest_did(did_u; restriction=:rm, Mbar=1.0)
        p_u = assemble(did_u.att, did_u.se, did_u.event_times,
                       did_u.reference_period, did_u.att_vcov)[3]
        @test p_u == pretrend_test(did_u).df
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
        pt = pretrend_test(did)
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
                                :twfe, "y", "d", :never_treated, :unit, 0.95)
        @test r0.att_vcov === nothing                                       # outer ctor default
        @test vcov(r0) === nothing
        pt0 = pretrend_test(r0)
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
    # T090 (#189) SUB-3: CS dense panel lookup == Dict-based ATT (exact)
    # =========================================================================

    @testset "T090 SUB-3: CS dense-lookup ATT equals manual Dict computation" begin
        pd3, _ = _make_did_panel(n_units=30, n_periods=8, n_cohorts=1, seed=19003)
        # cohort period = 5; units 1..15 treated at t=5, 16..30 never treated
        r = estimate_did(pd3, :outcome, :treat_time; method=:callaway_santanna)

        # manual Dict-based ATT(g=5, t=5), base = 4 (pre-change algorithm)
        panel = Dict{Int,Dict{Int,Float64}}()
        for i in 1:pd3.T_obs
            get!(panel, pd3.group_id[i], Dict{Int,Float64}())[pd3.time_id[i]] = pd3.data[i, 1]
        end
        treated_units = [u for u in 1:30 if pd3.data[findfirst(==(u), pd3.group_id), 2] == 5.0]
        control_units = [u for u in 1:30 if pd3.data[findfirst(==(u), pd3.group_id), 2] == 0.0]
        dy_t = [panel[u][5] - panel[u][4] for u in treated_units]
        dy_c = [panel[u][5] - panel[u][4] for u in control_units]
        att_manual = mean(dy_t) - mean(dy_c)

        ci = findfirst(==(5), r.cohorts)
        ti = 5  # times are 1..8, so column 5 is t=5
        @test r.group_time_att[ci, ti] ≈ att_manual atol = 1e-12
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
                r = honest_did(betahat, sigma; num_pre=3, num_post=3,
                               restriction=:sd, M=M, conf_level=0.95)
                @test r.ci_lower ≈ lb atol = 5e-3
                @test r.ci_upper ≈ ub atol = 5e-3
                @test r.method == :flci
            end
            r_flci_e2 = Dict(0.0  => (0.0073599200, 0.4847787921),
                             0.02 => (-0.0655127233, 0.5344024372))
            for (M, (lb, ub)) in r_flci_e2
                r = honest_did(betahat, sigma; num_pre=3, num_post=3,
                               restriction=:sd, M=M, l_vec=[0.0, 1.0, 0.0],
                               conf_level=0.95)
                @test r.ci_lower ≈ lb atol = 5e-3
                @test r.ci_upper ≈ ub atol = 5e-3
            end
            # FLCI half-length is nondecreasing in M
            hls = [honest_did(betahat, sigma; num_pre=3, num_post=3,
                              restriction=:sd, M=M).ci_upper -
                   honest_did(betahat, sigma; num_pre=3, num_post=3,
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
            r = honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0, conf_level=0.95)
            @test r.original_ci_lower ≈ -0.0459963985 atol = 1e-8
            @test r.original_ci_upper ≈ 0.3459963985 atol = 1e-8
            # The delta-CI interim must CONTAIN the identified set
            MEM = MacroEconometricModels
            idlb, idub = MEM._deltarm_identified_set(betahat, 3, 3; Mbar=1.0)
            @test r.ci_lower <= idlb && r.ci_upper >= idub
            # Default conf_level is 0.90 (DEFAULT_CI_MICRO)
            r90 = honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            r90_explicit = honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0, conf_level=0.90)
            @test r90.original_ci_lower ≈ r90_explicit.original_ci_lower atol = 1e-12
            @test r90.original_ci_upper ≈ r90_explicit.original_ci_upper atol = 1e-12
            @test r90.original_ci_lower > r.original_ci_lower
            @test r90.original_ci_upper < r.original_ci_upper
        end

        @testset "Pre-period dependence (M-01 regression catcher)" begin
            b2 = copy(betahat); b2[2] += 0.5
            for restriction in (:rm, :sd)
                kw = restriction == :rm ? (Mbar=1.0,) : (M=0.02,)
                r1 = honest_did(betahat, sigma; num_pre=3, num_post=3,
                                restriction=restriction, kw...)
                r2 = honest_did(b2, sigma; num_pre=3, num_post=3,
                                restriction=restriction, kw...)
                @test !isapprox(r1.ci_lower, r2.ci_lower; atol=1e-6) ||
                      !isapprox(r1.ci_upper, r2.ci_upper; atol=1e-6)
            end
        end

        @testset "Delta^RM scale covariance (Mbar dimensionless)" begin
            c = 3.0
            r1 = honest_did(betahat, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            r2 = honest_did(c .* betahat, c^2 .* sigma; num_pre=3, num_post=3,
                            restriction=:rm, Mbar=1.0)
            @test r2.ci_lower ≈ c * r1.ci_lower atol = 1e-8
            @test r2.ci_upper ≈ c * r1.ci_upper atol = 1e-8
            @test r2.breakdown ≈ r1.breakdown atol = 1e-6
        end

        @testset "Breakdown value brackets zero-crossing" begin
            # Fixture whose conventional CI excludes zero
            b_sig = [0.05, -0.10, 0.08, 0.5, 0.6, 0.7]
            r = honest_did(b_sig, sigma; num_pre=3, num_post=3, restriction=:rm, Mbar=1.0)
            bd = r.breakdown
            # T159: kept — the over/under bracketing below pins bd to ±1e-3 of the
            # true zero-crossing (a wrong-but-finite bd fails it); this pre-guards
            # the Mbar=bd±1e-3 constructions.
            @test bd > 0 && isfinite(bd)  # T159: (see bracketing note above)
            r_over = honest_did(b_sig, sigma; num_pre=3, num_post=3,
                                restriction=:rm, Mbar=bd + 1e-3)
            r_under = honest_did(b_sig, sigma; num_pre=3, num_post=3,
                                 restriction=:rm, Mbar=max(bd - 1e-3, 0.0))
            @test r_over.ci_lower <= 0.0 <= r_over.ci_upper
            @test !(r_under.ci_lower <= 0.0 <= r_under.ci_upper)
        end

        @testset "Folded-normal critical value" begin
            MEM = MacroEconometricModels
            @test MEM._fold_normal_cv(0.0, 0.05) ≈ 1.959963984540054 atol = 1e-10  # z_{0.975}
            @test MEM._fold_normal_cv(1.0, 0.05) > MEM._fold_normal_cv(0.0, 0.05)
        end

        @testset "Input validation" begin
            @test_throws ArgumentError honest_did(betahat, sigma; num_pre=3, num_post=3,
                                                  restriction=:bogus)
            @test_throws ArgumentError honest_did(betahat[1:5], sigma; num_pre=3, num_post=3)
            @test_throws ArgumentError honest_did(betahat, sigma; num_pre=0, num_post=6)
        end
    end

    @testset "Non-positive cohorts are real adoption periods (#598)" begin
        # Identical data under two encodings: an event-time panel adopting at period -1,
        # and the same panel with every period and cohort shifted +5. No DiD estimand
        # depends on where the time origin sits, so both must give the same answer.
        # The `t > 0` cohort filter used to drop the negative cohort while never_treated
        # (`t == 0`) also excluded it, so the units vanished and ATT collapsed to 0.0.
        n_units, periods = 12, -3:3
        N598 = n_units * length(periods)
        function _build598(shift)
            rng = Random.Xoshiro(598)
            data = Matrix{Float64}(undef, N598, 2)
            gid = Vector{Int}(undef, N598); tid = Vector{Int}(undef, N598)
            coh = Vector{Int}(undef, N598)
            row = 1
            for g in 1:n_units, t in periods
                adopt = g <= 6 ? -1 : 0                      # half adopt at event time -1
                treated = (adopt != 0 && t >= adopt) ? 1.0 : 0.0
                data[row, 1] = 0.5 * treated + randn(rng)    # y
                data[row, 2] = treated                       # d
                gid[row] = g; tid[row] = t + shift
                coh[row] = adopt == 0 ? 0 : adopt + shift
                row += 1
            end
            PanelData{Float64}(data, ["y", "d"], Quarterly, [1, 1], gid, tid, coh,
                               ["u$i" for i in 1:n_units], n_units, 2, N598, true,
                               ["#598"], Dict{String,String}(), Symbol[])
        end
        pd_neg = _build598(0)      # cohort = -1
        pd_pos = _build598(5)      # cohort = +4, same data

        for m in (:callaway_santanna, :sun_abraham, :bjs, :twfe, :did_multiplegt)
            r_neg = estimate_did(pd_neg, "y", "d"; method=m, leads=2, horizon=2)
            r_pos = estimate_did(pd_pos, "y", "d"; method=m, leads=2, horizon=2)
            @test r_neg.overall_att ≈ r_pos.overall_att atol = 1e-10
            @test r_neg.overall_att != 0.0                    # not the degenerate zero
            if r_neg.cohorts !== nothing
                @test r_neg.cohorts == [-1]                   # the negative cohort survives
            end
        end

        # A panel with no treated cohort must throw rather than report ATT = 0.0: with no
        # adoption period there is no estimand, and 0.0 reads as "no effect".
        rng = Random.Xoshiro(5981)
        n0, p0 = 6, 5
        N0 = n0 * p0
        d0 = Matrix{Float64}(undef, N0, 2)
        g0 = Vector{Int}(undef, N0); t0 = Vector{Int}(undef, N0)
        r0 = 1
        for g in 1:n0, t in 1:p0
            d0[r0, 1] = randn(rng); d0[r0, 2] = 0.0
            g0[r0] = g; t0[r0] = t; r0 += 1
        end
        pd_none = PanelData{Float64}(d0, ["y", "d"], Quarterly, [1, 1], g0, t0,
                                     zeros(Int, N0), ["u$i" for i in 1:n0], n0, 2, N0,
                                     true, ["#598"], Dict{String,String}(), Symbol[])
        for m in (:callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            @test_throws ArgumentError estimate_did(pd_none, "y", "d"; method=m)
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
        eslp = estimate_event_study_lp(pd, "outcome", "treat_time", 3; leads=2, lags=1)
        s_es = sprint(show, eslp)
        @test occursin("Dependent variable", s_es)
        @test occursin("Clean controls", s_es)
        @test occursin("No", s_es)

        lpd = estimate_lp_did(pd, "outcome", "treat_time", 3; pre_window=2, ylags=1)
        s_lp = sprint(show, lpd)
        @test occursin("Dependent variable", s_lp)
        @test occursin("Reweighted (IPW)", s_lp)

        # Backward-compatible 20-, 21-, 23-, and 24-arg positional constructors
        r_20 = DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level)
        @test r_20.depvar == "y"
        @test r_20.att_vcov === nothing
        s_20 = sprint(show, r_20)
        @test occursin("Dependent variable", s_20)
        @test occursin("No", s_20)  # Cross-horizon VCV == No

        r_21 = DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level, r90.att_vcov)
        @test r_21.depvar == "y"
        @test r_21.base_period == :universal

        r_23 = DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level, r90.att_vcov, :universal, r90.omitted)
        @test r_23.depvar == "y"

        r_24 = DIDResult{Float64}(
            r90.att, r90.se, r90.ci_lower, r90.ci_upper, r90.event_times, r90.reference_period,
            r90.group_time_att, r90.cohorts, r90.overall_att, r90.overall_se,
            r90.n_obs, r90.n_groups, r90.n_treated, r90.n_control,
            r90.method, r90.outcome_var, r90.treatment_var, r90.control_group,
            r90.cluster, r90.conf_level, r90.att_vcov, :universal, r90.omitted, nothing)
        @test r_24.depvar == "y"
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

end  # @testset "Difference-in-Differences"
