# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Statistics, LinearAlgebra, DataFrames
using MacroEconometricModels

include(joinpath(@__DIR__, "did_helpers.jl"))

@testset "Difference-in-Differences: TWFE & Callaway-Sant'Anna" begin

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
            eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=3,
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
        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=5,
                                        leads=3, lags=2)
        p_eslp = plot_result(eslp)
        @test p_eslp isa PlotOutput
        @test occursin("Event Study LP", p_eslp.html)

        # LP-DiD plot
        lpdid = estimate_did_lp(pd, "outcome", "treat_time"; horizon=5,
                                 leads=3, y_lags=2)
        p_lpdid = plot_result(lpdid)
        @test p_lpdid isa PlotOutput
        @test occursin("LP-DiD", p_lpdid.html)

        # BaconDecomposition plot
        bd = bacon_decomposition(pd, "outcome", "treat_time")
        p_bd = plot_result(bd)
        @test p_bd isa PlotOutput
        @test occursin("Bacon", p_bd.html)

        # NegativeWeight + Pretrend plots (#841 PR7)
        nw = test_negative_weights(pd, "treat_time")
        p_nw = plot_result(nw)
        @test p_nw isa PlotOutput
        @test occursin("negative", p_nw.html)
        ptr = test_pretrend(did)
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

        eslp = estimate_did_event_study(pd, "outcome", "treat_time"; horizon=3, leads=2, lags=2)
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

        eslp_sym = estimate_did_event_study(pd, :outcome, :treat_time; horizon=3,
                                            leads=2, lags=2)
        @test eslp_sym isa EventStudyLP{Float64}

        lpdid_sym = estimate_did_lp(pd, :outcome, :treat_time; horizon=3,
                                     leads=2, y_lags=2)
        @test lpdid_sym isa LPDiDResult{Float64}

        bd_sym = bacon_decomposition(pd, :outcome, :treat_time)
        @test bd_sym isa BaconDecomposition{Float64}

        nw_sym = test_negative_weights(pd, :treat_time)
        @test nw_sym isa NegativeWeightResult{Float64}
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
        @test test_pretrend(did).df == count(<(0), did.event_times)

        # :universal — e=-1 IS the base period, so the cell is a structural zero
        did_u = estimate_did(pd, "lemp", "first_treat";
                             method=:callaway_santanna,
                             leads=3, horizon=3,
                             control_group=:never_treated,
                             base_period=:universal)
        @test did_u.base_period == :universal
        @test coef(did_u)[em1_idx] == 0.0
        @test stderror(did_u)[em1_idx] == 0.0
        @test test_pretrend(did_u).df == count(<(0), did_u.event_times) - 1
    end

    @testset "CS base_period validation" begin
        pd = _MPDTA
        @test_throws ArgumentError estimate_did(pd, "lemp", "first_treat";
                                                method=:callaway_santanna,
                                                base_period=:invalid)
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


end  # @testset
