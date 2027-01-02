# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, Statistics, LinearAlgebra, DataFrames
using MacroEconometricModels

include(joinpath(@__DIR__, "did_helpers.jl"))

@testset "Difference-in-Differences: Sun-Abraham, BJS & dCDH" begin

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
        # CG-H21: FE-dof-adjusted cluster=:time SE also matches TWFE exactly
        sa1_t = estimate_did(pd1, "outcome", "treat_time"; method=:sun_abraham, leads=3, horizon=4, cluster=:time)
        tw1_t = estimate_did(pd1, "outcome", "treat_time"; method=:twfe, leads=3, horizon=4, cluster=:time)
        @test isapprox(sa1_t.se, tw1_t.se; atol=1e-8)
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
        # cohorts sorted [3, 5]; group_time_att columns follow calendar all_times = 1:7.
        # At l=3, g=3⇒t=6 (present), g=5⇒t=8 (absent, max period 7).
        r3 = findfirst(==(3), sa2.event_times)
        t6 = findfirst(==(6), sa2.all_times)
        @test sa2.group_time_axis === :calendar
        @test size(sa2.group_time_att) == (length(sa2.cohorts), length(sa2.all_times))
        @test isapprox(sa2.att[r3], sa2.group_time_att[1, t6]; atol=1e-10)  # weight 1 on g=3
        @test !(8 in sa2.all_times)                                        # g=5, l=3 out of range
        @test isnan(sa2.group_time_att[2, findfirst(==(4), sa2.all_times)]) # g=5, l=-1 ref ⇒ NaN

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
        # BJS estimates pre-treatment placebos on untreated obs, so both homoskedastic
        # (bjs0) and cluster-robust (bjs1) non-reference pre-period SEs are positive.
        pre_mask_bjs = (bjs1.event_times .< 0) .& (bjs1.event_times .!= bjs1.reference_period)
        @test all(bjs0.se[pre_mask_bjs] .> 0)
        @test all(bjs1.se[pre_mask_bjs] .> 0)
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
    # CG-C6, CG-C7, CG-C8, CG-H14, CG-H15, M28, M29: Verified bug regressions
    # =========================================================================
    @testset "SA/BJS unidentified t>=max(g), BJS cluster, dCDH clean placebos & covariates" begin
        # CG-C6: Sun-Abraham with no never-treated under :not_yet_treated (g=4, g=7, t=1..10)
        # Periods t >= max(g) = 7 are unidentified and must be NaN/omitted (never 0.0).
        coh_nt = vcat(fill(4, 15), fill(7, 15))
        pd_nt = _make_custom_did_panel(coh_nt, 1:10,
            (u, t, g) -> 100.0 + 0.5 * u + 2.0 * t + (t >= g ? 2.0 : 0.0))
        sa_nt = estimate_did(pd_nt, "outcome", "treat_time";
                             method=:sun_abraham, control_group=:not_yet_treated,
                             leads=2, horizon=5)
        for e in 0:2
            idx = findfirst(==(e), sa_nt.event_times)
            @test isapprox(sa_nt.att[idx], 2.0; atol=1e-10)
            @test !sa_nt.omitted[idx]
        end
        for e in 3:5
            idx = findfirst(==(e), sa_nt.event_times)
            @test isnan(sa_nt.att[idx]) && isnan(sa_nt.se[idx]) && sa_nt.omitted[idx]
        end
        @test isapprox(sa_nt.att[findfirst(==(-2), sa_nt.event_times)], 0.0; atol=1e-10)
        @test isapprox(sa_nt.overall_att, 2.0; atol=1e-10)

        # CG-C7 & M28: BJS with no never-treated and large macro level (100 + 2t, τ=1.0).
        # Unidentified treated cells (t >= 7) must be excluded (NaN/omitted), never γ_t=0 (+118!).
        pd_bjs_nt = _make_custom_did_panel(coh_nt, 1:10,
            (u, t, g) -> 100.0 + 0.5 * u + 2.0 * t + (t >= g ? 1.0 : 0.0))
        bjs_nt = estimate_did(pd_bjs_nt, "outcome", "treat_time";
                              method=:bjs, control_group=:not_yet_treated,
                              leads=2, horizon=4)
        for e in 0:2
            idx = findfirst(==(e), bjs_nt.event_times)
            @test isapprox(bjs_nt.att[idx], 1.0; atol=1e-10)
            @test !bjs_nt.omitted[idx]
        end
        for e in 3:4
            idx = findfirst(==(e), bjs_nt.event_times)
            @test isnan(bjs_nt.att[idx]) && isnan(bjs_nt.se[idx]) && bjs_nt.omitted[idx]
        end
        @test isapprox(bjs_nt.overall_att, 1.0; atol=1e-10)

        # CG-H14: BJS cluster=:unit, :time, :twoway, :none must be genuinely distinct
        rng = Xoshiro(8140)
        coh_cl = vcat(fill(5, 20), fill(7, 20), zeros(Int, 20))
        nu_t = 2.0 .* randn(rng, 10)  # strong common time shocks on treated units
        e_ut = 0.2 .* randn(rng, 60, 10)
        pd_cl = _make_custom_did_panel(coh_cl, 1:10,
            (u, t, g) -> 0.3 * u + 0.2 * t + ((g > 0 && t >= g) ? (2.0 + nu_t[t]) : 0.0) + e_ut[u, t])
        bjs_u = estimate_did(pd_cl, "outcome", "treat_time"; method=:bjs, leads=2, horizon=2, cluster=:unit)
        bjs_t = estimate_did(pd_cl, "outcome", "treat_time"; method=:bjs, leads=2, horizon=2, cluster=:time)
        bjs_2 = estimate_did(pd_cl, "outcome", "treat_time"; method=:bjs, leads=2, horizon=2, cluster=:twoway)
        bjs_0 = MacroEconometricModels._estimate_bjs(pd_cl, 1, 2; leads=2, horizon=2, cluster=:none)
        @test !isapprox(bjs_t.se, bjs_2.se; rtol=1e-3)
        @test !isapprox(bjs_t.se, bjs_u.se; rtol=1e-3)
        @test !isapprox(bjs_t.se, bjs_0.se; rtol=1e-3)
        for res in (bjs_u, bjs_t, bjs_2, bjs_0)
            V = vcov(res)
            @test isapprox(V, V'; atol=1e-10)
            @test minimum(eigvals(Symmetric(V))) > -1e-10
        end

        # CG-C8: dCDH did_multiplegt clean placebos under :not_yet_treated (g=5, g=8, τ=3.0)
        # At g=8, e=-4 (t=4, base=7): cohort g=5 is ALREADY treated at t=7 and MUST be excluded.
        coh_c8 = vcat(fill(5, 10), fill(8, 10), zeros(Int, 10))
        pd_c8 = _make_custom_did_panel(coh_c8, 1:10,
            (u, t, g) -> 0.5 * u + 0.3 * t + ((g > 0 && t >= g) ? 3.0 : 0.0))
        dc_c8 = estimate_did(pd_c8, "outcome", "treat_time";
                             method=:did_multiplegt, control_group=:not_yet_treated,
                             leads=4, horizon=1, n_boot=15, rng=Xoshiro(808))
        em4 = findfirst(==(-4), dc_c8.event_times)
        e0_dc = findfirst(==(0), dc_c8.event_times)
        @test isapprox(dc_c8.att[em4], 0.0; atol=1e-10)   # NEVER +1.5 or +3.0!
        @test isapprox(dc_c8.att[e0_dc], 3.0; atol=1e-10)

        # M29: dCDH bootstrap handles small cohort missing in some resamples without NaN/zero bug
        rng = Xoshiro(8290)
        coh_m29 = vcat(fill(3, 2), fill(6, 20), zeros(Int, 20))
        em29 = 0.5 .* randn(rng, 42, 10)
        pd_m29 = _make_custom_did_panel(coh_m29, 1:10,
            (u, t, g) -> 0.2 * u + 0.1 * t + ((g > 0 && t >= g) ? 2.0 : 0.0) + em29[u, t])
        dc_m29 = estimate_did(pd_m29, "outcome", "treat_time";
                              method=:did_multiplegt, leads=1, horizon=2, n_boot=25, rng=Xoshiro(829))
        @test all(isfinite, dc_m29.att) && all(isfinite, dc_m29.se)
        @test all(dc_m29.se[dc_m29.event_times .>= 0] .> 0.0)
        @test_throws ArgumentError estimate_did(pd_m29, "outcome", "treat_time";
                                                method=:did_multiplegt, n_boot=0)

        # CG-H15: SA, BJS, and dCDH genuinely incorporate covariates
        rng = Xoshiro(8155)
        coh_cv = vcat(fill(5, 25), zeros(Int, 25))
        x_ut = [u <= 25 ? (t >= 5 ? 1.5 : 0.0) + randn(rng) : randn(rng) for u in 1:50, t in 1:8]
        pd_tv = _make_custom_did_panel(coh_cv, 1:8,
            (u, t, g) -> 0.4 * u + 0.2 * t + 3.0 * x_ut[u, t] + ((g > 0 && t >= g) ? 2.0 : 0.0);
            cov_fn=(u, t, g) -> x_ut[u, t])
        sa_c = estimate_did(pd_tv, "outcome", "treat_time"; method=:sun_abraham, leads=2, horizon=2, covariates=["x"])
        bjs_c = estimate_did(pd_tv, "outcome", "treat_time"; method=:bjs, leads=2, horizon=2, covariates=["x"])
        @test isapprox(sa_c.overall_att, 2.0; atol=1e-8)
        @test isapprox(bjs_c.overall_att, 2.0; atol=1e-8)

        # Baseline covariate confounding trends for dCDH OR adjustment
        x_u = [u <= 25 ? 1.5 + 0.5 * randn(rng) : 0.5 * randn(rng) for u in 1:50]
        pd_dc_cv = _make_custom_did_panel(coh_cv, 1:8,
            (u, t, g) -> 0.3 * u + 2.0 * t * x_u[u] + ((g > 0 && t >= g) ? 3.0 : 0.0);
            cov_fn=(u, t, g) -> x_u[u])
        dc_u = estimate_did(pd_dc_cv, "outcome", "treat_time"; method=:did_multiplegt,
                            leads=1, horizon=1, n_boot=10, rng=Xoshiro(815))
        dc_c = estimate_did(pd_dc_cv, "outcome", "treat_time"; method=:did_multiplegt,
                            leads=1, horizon=1, covariates=["x"], n_boot=10, rng=Xoshiro(815))
        @test abs(dc_u.overall_att - 3.0) > 1.0
        @test isapprox(dc_c.overall_att, 3.0; atol=1e-6)
    end

    # =========================================================================
    # Phase 2: Cross-method consistency & Pre-trend / Plotting / Refs / StatsAPI
    # =========================================================================
    @testset "Cross-method consistency, Pre-trend, Plotting, Refs, StatsAPI & Edge Cases" begin
        pd, _ = _make_did_panel(seed=2600, n_units=90, n_periods=20, treat_effect=3.0)
        for meth in (:callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            kwargs = meth == :did_multiplegt ? (; n_boot=10, rng=Xoshiro(1234)) : (;)
            did = estimate_did(pd, "outcome", "treat_time"; method=meth, leads=2, horizon=4, kwargs...)
            @test did.overall_att > 0 && did.method == meth
            @test nobs(did) == did.n_obs && coef(did) === did.att && stderror(did) === did.se
            ci = confint(did)
            @test size(ci) == (length(did.att), 2) && ci[:, 1] == did.ci_lower && ci[:, 2] == did.ci_upper
            if meth != :callaway_santanna
                pt = test_pretrend(did)
                @test pt isa PretrendTestResult{Float64} && pt.statistic >= 0 && 0 <= pt.pvalue <= 1
            end
        end

        sa = estimate_did(pd, "outcome", "treat_time"; method=:sun_abraham, leads=2, horizon=3)
        bjs = estimate_did(pd, "outcome", "treat_time"; method=:bjs, leads=2, horizon=3)
        dcdh = estimate_did(pd, "outcome", "treat_time"; method=:did_multiplegt, leads=2, horizon=3,
                            n_boot=10, rng=Xoshiro(1234))
        hd = sensitivity_honest_did(sa; Mbar=1.0)
        @test occursin("Sun-Abraham", plot_result(sa).html)
        @test occursin("BJS", plot_result(bjs).html)
        @test occursin("dCDH", plot_result(dcdh).html)
        @test occursin("Honest DiD", plot_result(hd).html)
        io = IOBuffer(); refs(io, hd)
        s = String(take!(io))
        @test occursin("Rambachan", s) || occursin("Roth", s)

        pd_single, _ = _make_did_panel(seed=3000, n_cohorts=1, n_units=30)
        @test estimate_did(pd_single, "outcome", "treat_time"; method=:sun_abraham, leads=2, horizon=3) isa DIDResult{Float64}
        @test estimate_did(pd_single, "outcome", "treat_time"; method=:bjs, leads=2, horizon=3) isa DIDResult{Float64}
        @test estimate_did(pd_single, "outcome", "treat_time"; method=:did_multiplegt, leads=2, horizon=3,
                           n_boot=10, rng=Xoshiro(1234)) isa DIDResult{Float64}
        try
            estimate_did(pd, "outcome", "treat_time"; method=:nonexistent)
            @test false
        catch e
            @test e isa ArgumentError && occursin("sun_abraham", e.msg) &&
                  occursin("bjs", e.msg) && occursin("did_multiplegt", e.msg)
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
        eslp = estimate_did_event_study(pd_c, "y", "tt"; horizon=3, leads=2)
        @test eslp isa EventStudyLP{Float64}

        # LP-DiD
        lpdid = estimate_did_lp(pd_c, "y", "tt"; horizon=3)
        @test lpdid isa LPDiDResult{Float64}

        # Diagnostics
        bacon = bacon_decomposition(pd_c, "y", "tt")
        @test bacon isa BaconDecomposition{Float64}

        nw = test_negative_weights(pd_c, "tt")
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

        # CG-H20: With treatment column identically 0 and cohort_id=6 vs 0 (τ=2.5),
        # EVERY estimator including estimate_did_event_study & estimate_did_lp must recover 2.5.
        coh_h20 = vcat(fill(6, 15), zeros(Int, 15))
        pd_h20 = _make_custom_did_panel(coh_h20, 1:10,
            (u, t, g) -> 0.5 * u + 0.2 * t + ((g > 0 && t >= g) ? 2.5 : 0.0);
            use_cohort_id=true, zero_treat_col=true)
        for meth in (:twfe, :callaway_santanna, :sun_abraham, :bjs, :did_multiplegt)
            kw = meth == :did_multiplegt ? (; n_boot=10, rng=Xoshiro(820)) : (;)
            r = estimate_did(pd_h20, "outcome", "treat_time"; method=meth, leads=1, horizon=2, kw...)
            @test isapprox(r.att[findfirst(==(0), r.event_times)], 2.5; atol=1e-10)
        end
        es_h20 = estimate_did_event_study(pd_h20, "outcome", "treat_time"; leads=1, horizon=2, lags=0)
        lp_h20 = estimate_did_lp(pd_h20, "outcome", "treat_time"; leads=1, horizon=2)
        @test isapprox(es_h20.coefficients[findfirst(==(0), es_h20.event_times)], 2.5; atol=1e-10)
        @test isapprox(lp_h20.coefficients[findfirst(==(0), lp_h20.event_times)], 2.5; atol=1e-10)
    end


end  # @testset
