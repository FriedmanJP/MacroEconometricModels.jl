# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, SparseArrays, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const _MF = MacroEconometricModels

function _check_ha_svg(p::PlotOutput; expect_single::Bool=false)
    check_plot(p); assert_all_json_valid(p)
    if expect_single
        m_ft = match(r"<div class=\"figure-title\">([^<]+)</div>", p.html)
        if m_ft !== nothing
            @test !occursin("<div class=\"panel-title\">$(m_ft.captures[1])</div>", p.html)
        end
    end
    svg = render_svg(p)
    @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    @test occursin("xmlns=\"http://www.w3.org/2000/svg\"", svg)
    @test !occursin("var(--mem-", svg) && !occursin("<script", svg) && !occursin("NaN", svg)
    return svg
end

function _laneF_ct_ss(; I::Int=25, seed::Int=11, nan_c::Bool=false)
    rng = Xoshiro(seed)
    a = collect(range(0.0, 12.0; length=I))
    g = abs.(randn(rng, I, 2)) .+ 0.1
    da = a[2] - a[1]
    g ./= (sum(g) * da)                                   # ∫ g da = 1
    c = repeat(0.5 .+ 0.3 .* a, 1, 2); c[:, 2] .+= 0.2
    nan_c && (c[3, 1] = NaN)
    s = repeat(0.1 .* (6 .- a), 1, 2)
    v = -abs.(randn(rng, I, 2))
    _MF.CTSteadyState{Float64}(0.03, 1.2, 4.0, 1.0, a, g, v, c, s, spzeros(2I, 2I), true)
end

function _laneF_ct_transition(; N::Int=30, nan_K::Bool=false)
    t = collect(range(0.0, 20.0; length=N))
    K = 4.0 .- 0.5 .* exp.(-t)
    nan_K && (K[5] = NaN)
    _MF.CTTransition{Float64}(t, 1.0 .+ 0.1 .* exp.(-t), K,
        0.03 .+ 0.01 .* exp.(-t), 1.2 .- 0.05 .* exp.(-t), 0.9 .+ 0.02 .* exp.(-t), true, 12)
end

function _laneF_ct_two_asset(; Ib::Int=6, Ia::Int=7, nan_g::Bool=false)
    bg = collect(range(0.0, 10.0; length=Ib))
    ag = collect(range(0.0, 15.0; length=Ia))
    mk(f) = reshape([f(i, j, k) for i in 1:Ib for j in 1:Ia for k in 1:2], Ib, Ia, 2)
    V = mk((i, j, k) -> -abs(sin(i + j + k)))
    c = mk((i, j, k) -> abs(sin(i + j + k)) + 0.1)
    d = mk((i, j, k) -> cos(i - j + k))               # signed
    sb = mk((i, j, k) -> sin(i - j))                  # signed
    sa = mk((i, j, k) -> cos(i + j))                  # signed
    g = mk((i, j, k) -> abs(sin(i * j + k)) + 0.05)
    nan_g && (g[2, 3, 1] = NaN)
    _MF.CTTwoAssetSolution{Float64}(bg, ag, V, c, d, sb, sa, g, 3.0, 5.0,
        spzeros(2 * Ib * Ia, 2 * Ib * Ia), true)
end

function _laneF_blanchard()
    ss = _MF.BlanchardOLGSteadyState{Float64}(4.0, 1.2, 0.04, 1.5, 20.0, 0.02, 0.0, true)
    _MF.BlanchardOLGSolution{Float64}(ss, [0.9 0.1; 0.0 1.1],
        ComplexF64[0.9 + 0im, 1.1 + 0im], 0.9, 0.15, true)
end

# One real Reiter HA-DSGE solution, reused across the PLT-34 HADSGESolution tests.
const _LANEF_SPEC = load_ha_example(:krusell_smith)
const _LANEF_SS = compute_steady_state(_LANEF_SPEC; r_bounds=(-0.02, 0.04), max_iter=60, tol=1e-3)
const _LANEF_REITER = solve(_LANEF_SPEC; method=:reiter, ss=_LANEF_SS, n_reduced=12)
const _LANEF_SSJ = solve(_LANEF_SPEC; method=:ssj, ss=_LANEF_SS, T_horizon=30, n_reduced=12)

function _laneF_ks(; agg::Symbol=:K)
    _MF.KrusellSmithSolution{Float64}(_LANEF_SS,
        Dict(agg => [0.087, 0.952, 0.011]), Dict(agg => 0.99987),
        _LANEF_SPEC, true, 5)
end

_laneF_den_haan(; Tn::Int=60, T_burn::Int=10, nan::Bool=false) = begin
    rng = Xoshiro(7)
    ref = 4.0 .+ 0.1 .* randn(rng, Tn)
    plm = 4.0 .+ 0.1 .* randn(rng, Tn)
    nan && (ref[Tn - 2] = NaN)
    _MF.DenHaanAccuracy{Float64}(:K, 0.42, 0.13, 0.021, 0.020, ref, plm, Tn, T_burn)
end

# =============================================================================

@testset "Lane F — HA-DSGE dynamics + OLG/CT (PLT-34/35)" begin

    # -------------------------------------------------------------------------
    # PLT-35 — CTSteadyState (distribution / policy / lorenz)
    # -------------------------------------------------------------------------
    @testset "PLT-35 CTSteadyState views" begin
        ss = _laneF_ct_ss()

        # :distribution — mass-conserving bar; C7 cap surfaced (25 nodes < 60 bars ⇒
        # no cap here, so use a tiny cap to force the note).
        p = plot_result(ss; view=:distribution)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Gini", p.html)                       # title carries the Gini
        pc = plot_result(ss; view=:distribution, max_bars=8)
        @test any(t -> occursin("(8 of 25)", t), panel_titles(pc.html))  # Rule 7 cap

        # :policy — two panels, 2 income-state lines each, dash on the 2nd state.
        pp = plot_result(ss; view=:policy)
        check_plot(pp); assert_all_json_valid(pp)
        @test length(panel_titles(pp.html)) == 2             # consumption + saving panels
        @test series_count(pp.html) == 2                     # z1, z2
        @test "z1" in series_names(pp.html) && "z2" in series_names(pp.html)
        @test occursin("6,3", pp.html)                       # dashed 2nd state

        # :lorenz — Lorenz + 45° equality line.
        pl = plot_result(ss; view=:lorenz)
        check_plot(pl); assert_all_json_valid(pl)
        @test "Lorenz Curve" in series_names(pl.html)
        @test "Perfect Equality" in series_names(pl.html)

        # Unknown view → ArgumentError (Rule 3 / C5).
        @test_throws ArgumentError plot_result(ss; view=:bogus)

        # save_path writes a file (Rule 1 / C8).
        tmp = tempname() * ".html"
        p2 = plot_result(ss; save_path=tmp)
        @test p2 isa PlotOutput && isfile(tmp)
        rm(tmp; force=true)
    end

    # -------------------------------------------------------------------------
    # PLT-35 — CTTransition (multi-panel aggregates, var selection, NaN)
    # -------------------------------------------------------------------------
    @testset "PLT-35 CTTransition" begin
        tr = _laneF_ct_transition()
        p = plot_result(tr)
        check_plot(p); assert_all_json_valid(p)
        @test length(panel_titles(p.html)) == 5              # Z, K, r, w, C panels
        @test any(t -> occursin("K transition", t), panel_titles(p.html))
        @test occursin("4,3", p.html)                        # terminal ref line dash

        # var selection by String and Int (Rule 3 / C3).
        pk = plot_result(tr; var="K")
        @test length(panel_titles(pk.html)) == 1
        @test "K" in series_names(pk.html)
        p3 = plot_result(tr; var=3)
        @test "r" in series_names(p3.html)

        @test_throws ArgumentError plot_result(tr; var="nope")   # bad name
        @test_throws ArgumentError plot_result(tr; var=99)       # bad index

        # NaN → null in the drawn series (Rule 4).
        pn = plot_result(_laneF_ct_transition(; nan_K=true))
        assert_nan_becomes_null(pn)
    end

    # -------------------------------------------------------------------------
    # PLT-35 — CTTwoAssetSolution (heatmaps, income select, bad view/index, NaN)
    # -------------------------------------------------------------------------
    @testset "PLT-35 CTTwoAssetSolution" begin
        sol = _laneF_ct_two_asset()
        for vw in (:consumption, :density, :deposit, :liquid_drift, :illiquid_drift)
            p = plot_result(sol; view=vw, income=1)
            check_plot(p); assert_all_json_valid(p)
        end
        # Heatmap color-scale legend + data-driven domain (heatmap rule): the
        # renderer emits a gradient legend and picks scale by view sign.
        pc = plot_result(sol; view=:consumption)
        @test occursin("legend-gradient", pc.html)
        @test occursin("scaleType = \"sequential\"", pc.html)  # consumption ≥ 0
        pd = plot_result(sol; view=:deposit)
        @test occursin("scaleType = \"diverging\"", pd.html)   # deposit is signed
        # row/col labels parse strictly and match the grid dimensions.
        blocks = extract_json_blocks(pc.html)
        rl = assert_strict_json(last(first(filter(b -> b.first == "rowLabels", blocks))))
        cl = assert_strict_json(last(first(filter(b -> b.first == "colLabels", blocks))))
        @test length(rl) == 6 && length(cl) == 7             # Ib × Ia

        @test_throws ArgumentError plot_result(sol; view=:bogus)
        @test_throws ArgumentError plot_result(sol; view=:consumption, income=3)  # >n_inc
        @test_throws ArgumentError plot_result(sol; view=:consumption, income=0)

        # NaN cell → null in the heatmap data (Rule 4).
        pn = plot_result(_laneF_ct_two_asset(; nan_g=true); view=:density)
        assert_nan_becomes_null(pn)
    end

    # -------------------------------------------------------------------------
    # PLT-35 — BlanchardOLGSolution (saddle path)
    # -------------------------------------------------------------------------
    @testset "PLT-35 BlanchardOLGSolution" begin
        p = plot_result(_laneF_blanchard())
        check_plot(p); assert_all_json_valid(p)
        @test any(t -> occursin("Saddle path", t) && occursin("stable eig", t),
                  panel_titles(p.html))
        @test occursin("ellipse", p.html)                    # SS-marking ref circle
        # The SS point + saddle-line overlay live in the scatter `data`/groups blocks.
        blocks = extract_json_blocks(p.html)
        d = assert_strict_json(last(first(filter(b -> b.first == "data", blocks))))
        @test length(d) == 1                                 # single SS marker point
    end

    # -------------------------------------------------------------------------
    # PLT-34 — HADSGESolution (distribution dynamics + inequality, :ssj guard)
    # -------------------------------------------------------------------------
    @testset "PLT-34 HADSGESolution views" begin
        sol = _LANEF_REITER

        # :distribution_dynamics — asset × horizon heatmap of signed deviations,
        # diverging scale, mass-conserving bin-aggregation with a visible cap.
        p = plot_result(sol; horizon=12, n_bins=40)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("scaleType = \"diverging\"", p.html)  # signed deviations
        @test occursin("legend-gradient", p.html)            # heatmap color legend
        @test any(t -> occursin("of 200", t), panel_titles(p.html))  # 40 of 200 nodes (C7)
        blocks = extract_json_blocks(p.html)
        cl = assert_strict_json(last(first(filter(b -> b.first == "colLabels", blocks))))
        @test length(cl) == 12                               # one column per horizon

        # alias :distribution routes to the same view.
        pa = plot_result(sol; view=:distribution, horizon=8)
        @test pa isa PlotOutput

        # :inequality — Gini panel + p10..p90 legended panel, integer horizon ticks.
        pi = plot_result(sol; view=:inequality, horizon=12)
        check_plot(pi); assert_all_json_valid(pi)
        @test length(panel_titles(pi.html)) == 2             # Gini + percentiles panels
        sn = series_names(pi.html)
        @test "Gini" in sn                                   # first panel = Gini
        @test occursin("Wealth Percentile", pi.html)
        @test occursin("d3.format('d')", pi.html)            # integer_x horizon axis

        # Unknown view (Rule 3 / C5).
        @test_throws ArgumentError plot_result(sol; view=:bogus)

        # :ssj has no distribution basis → both views re-raise the informative error.
        @test_throws ArgumentError plot_result(_LANEF_SSJ; view=:distribution_dynamics)
        @test_throws ArgumentError plot_result(_LANEF_SSJ; view=:inequality)
    end

    # -------------------------------------------------------------------------
    # PLT-34 — KrusellSmithSolution (PLM R² bar + coef annotation, escaping)
    # -------------------------------------------------------------------------
    @testset "PLT-34 KrusellSmithSolution" begin
        p = plot_result(_laneF_ks())
        check_plot(p); assert_all_json_valid(p)
        @test "R²" in series_names(p.html)
        @test occursin("0.952", p.html)                      # PLM coef annotation visible
        @test occursin("orientation", p.html)                # horizontal named-entity bar

        # Escaping round-trip (Rule 5 / A7/A8): a hostile aggregate name reaches the
        # bar category (JSON sink) and the coefficient annotation (HTML title sink).
        ph = plot_result(_laneF_ks(; agg=Symbol(HOSTILE_NAME)))
        assert_escapes(ph)
    end

    # -------------------------------------------------------------------------
    # PLT-34 — DenHaanAccuracy (ref vs PLM lines, error annotation, cap, NaN)
    # -------------------------------------------------------------------------
    @testset "PLT-34 DenHaanAccuracy" begin
        dh = _laneF_den_haan()
        p = plot_result(dh)
        check_plot(p); assert_all_json_valid(p)
        @test "Reference" in series_names(p.html)
        @test "PLM-only" in series_names(p.html)
        @test occursin("6,3", p.html)                        # PLM line dashed (color+dash)
        @test any(t -> occursin("max err", t) && occursin("mean", t),
                  panel_titles(p.html))                      # C9 rounded errors in title

        # Big-N stride cap surfaced (Rule 7): 50 retained points → cap note.
        pc = plot_result(dh; max_points=20)
        @test any(t -> occursin(" of ", t), panel_titles(pc.html))

        # NaN in ref_path → null (Rule 4).
        assert_nan_becomes_null(plot_result(_laneF_den_haan(; nan=true)))
    end
end

@testset "Plotting — HA Transitions & DCEGM Policy" begin
    @testset "HA / SSJ / DCEGM / CT / OLG Transitions" begin
        rng = Xoshiro(9683)
        ssj = SSJImpulseResponse{Float64}(
            Dict(:Y => randn(rng, 10), :C => randn(rng, 10)),
            Dict(:Y => randn(rng, 10), :C => randn(rng, 10)),
            Dict(:Y => 0.1 .* randn(rng, 10), :C => 0.1 .* randn(rng, 10)),
            Dict(:Z => 0.01 .* (0.8 .^ (0:9))),
            [:Y, :C], Symbol[], 2, 10, Dict(:Y => 1e-10),
        )
        _check_ha_svg(plot_result(ssj))
        _check_ha_svg(plot_result(ssj; var=:Y, show_decomposition=true))
        @test_throws ArgumentError plot_result(ssj; var=:nonexistent)

        hdg = HAGridDiagnostics{Float64}(0.0, 40.0, 50, 5, 1e-7, 0.01, 2, 3,
                                         1e-8, 1e-8, 3.0, 3.0, 1e-7, 1e-7, 2.5,
                                         1e-6, 1e-6, true)
        p_hdg = plot_result(hdg)
        _check_ha_svg(p_hdg; expect_single=true)
        @test occursin("const orientation = \"h\";", p_hdg.html)

        prob_d = dcegm_retirement_model(; n_a=15, n_periods=4, a_max=30.0)
        firm_d = DCEGMFirm()
        eq_d = dcegm_steady_state(prob_d, firm_d; r_bounds=(0.06, 0.14), tol=1e-3, max_iter=15)
        _check_ha_svg(plot_result(eq_d))
        _check_ha_svg(plot_result(eq_d; view=:distribution))
        _check_ha_svg(plot_result(eq_d; view=:policy))
        @test_throws ArgumentError plot_result(eq_d; view=:bogus)

        dist_d = eq_d.distribution
        _check_ha_svg(plot_result(dist_d; view=:aggregates))
        _check_ha_svg(plot_result(dist_d; view=:shares))
        _check_ha_svg(plot_result(dist_d; view=:wealth, period=2))
        @test_throws ArgumentError plot_result(dist_d; view=:bogus)
        @test_throws ArgumentError plot_result(dist_d; view=:wealth, period=999)

        tr_d = dcegm_mit(eq_d, [1.0, 1.02, 1.01, 1.0]; hh_max_iter=80, hh_tol=1e-4)
        _check_ha_svg(plot_result(tr_d))
        _check_ha_svg(plot_result(tr_d; vars=[:Y, :K]))

        fs = khan_thomas_example(; n_k=8, n_eps=2)
        kt_ss = khan_thomas_steady_state(fs; max_iter=8, tol=5e-3, vfi_tol=1e-4, vfi_max_iter=30)
        kt_Z = [kt_ss.firm.Z * (1 + 0.01 * kt_ss.firm.rho_z^(t - 1)) for t in 1:4]
        kt_tr = khan_thomas_mit(kt_ss, kt_Z)
        _check_ha_svg(plot_result(kt_tr; vars=[:Z, :Y, :K]))

        isys = IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=11, n_xi=2, rho_xi=0.55,
                                  sigma_xi=0.08, kappa=1.0, beta=0.99, sigma=0.94,
                                  lambda=0.20, zeta1=0.02, zeta2=2.0, R=1.01,
                                  rk=0.05, Z=0.25, alpha=0.33)
        int_ss = intermediary_steady_state(isys; tol=5e-3, max_iter=8, pe_max_iter=50, pe_tol=1e-4)
        int_tr = intermediary_mit(int_ss, fill(isys.Z, 4); pe_max_iter=30, pe_tol=1e-4)
        _check_ha_svg(plot_result(int_tr; vars=[:Z, :Y, :L]))

        ct_tr = CTTwoAssetTransition{Float64}(
            collect(0.0:1.0:5.0), fill(1.0, 6), fill(3.0, 6),
            fill(0.05, 6), fill(0.02, 6), fill(1.2, 6), fill(1.0, 6),
            fill(0.9, 6), true, 4,
        )
        _check_ha_svg(plot_result(ct_tr; vars=[:K, :B, :C]))

        lc = LifeCycleOLG(; J=10, J_retire=7, survival=0.995,
                          income=IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income),
                          a_max=30.0, n_a=20, beta=0.97, sigma=2.0,
                          replacement=0.0, n_pop=0.0)
        lc_ss = lifecycle_steady_state(lc; r_bounds=(-0.01, 0.15), tol=1e-3, max_iter=20)
        lc_tr = lifecycle_transition(lc, 0.95 * lc_ss.K; H=4, ss=lc_ss, tol=1e-3, max_iter=12)
        _check_ha_svg(plot_result(lc_tr; vars=[:Y, :K, :r]))
    end

    @testset "DCEGM policy & threshold plots" begin
        sol = dcegm_solve(dcegm_retirement_model(; n_a=40, n_periods=6))
        p = plot_result(sol)
        @test p isa PlotOutput
        @test occursin("d3", p.html)
        p2 = plot_result(sol; view=:threshold)
        @test p2 isa PlotOutput
        @test_throws ArgumentError plot_result(sol; view=:invalid)
    end
end
