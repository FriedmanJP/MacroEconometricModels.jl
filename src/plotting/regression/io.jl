# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# io.jl — plotting recipes for Input-Output results (inline D3.js)

"""
    plot_result(r::ExtractionResult; title="", save_path=nothing) -> PlotOutput

Bar chart of per-sector gross-output losses from hypothetical extraction.
"""
function plot_result(r::ExtractionResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_extract")
    labs = ["sector $(i)" for i in 1:length(r.sector_loss)]
    rows = [Pair{String,String}["x" => _json(labs[i]), "Loss" => _json(r.sector_loss[i])]
            for i in 1:length(r.sector_loss)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Loss"), "name" => _json("Output loss"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Output loss", ylabel="")
    fttl = isempty(title) ? "Hypothetical Extraction Loss" : title
    sub = "Mode: $(r.mode), total gross-output loss = $(_fmt(r.total_loss))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::PriceModelResult; title="", save_path=nothing) -> PlotOutput

Bar chart of sectoral price changes ``Δp`` from the cost-push price model.
"""
function plot_result(r::PriceModelResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_price")
    rows = [Pair{String,String}["x" => _json(r.sectors[i]), "Δp" => _json(r.dp[i])]
            for i in 1:length(r.dp)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Δp"), "name" => _json("Δp"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Δp", ylabel="")
    fttl = isempty(title) ? "Leontief Price Model" : title
    sub = "Cost-push price incidence (mode = $(r.mode))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::ImpactResult; title="", save_path=nothing) -> PlotOutput

Bar chart of per-sector impacts from a final-demand scenario.
"""
function plot_result(r::ImpactResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_impact")
    rows = [Pair{String,String}["x" => _json(r.sectors[i]),
                                "Impact" => _json(r.by_sector[i])]
            for i in 1:length(r.by_sector)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Impact"), "name" => _json("Impact"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Impact", ylabel="")
    fttl = isempty(title) ? "Input-Output Demand Impact" : title
    sub = "Model: $(r.type) $(r.kind), total = $(_fmt(r.total))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::NetworkStatsResult; title="", save_path=nothing) -> PlotOutput

Bar chart of Domar weights from network statistics.
"""
function plot_result(r::NetworkStatsResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_network")
    rows = [Pair{String,String}["x" => _json(r.sectors[i]),
                                "Domar" => _json(r.domar[i])]
            for i in 1:length(r.domar)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Domar"), "name" => _json("Domar λ"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Domar weight", ylabel="")
    fttl = isempty(title) ? "Network Domar Weights" : title
    sub = "Herfindahl concentration index HHI = $(_fmt(r.herfindahl))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::IOMultipliers; title="", save_path=nothing) -> PlotOutput

Bar chart of sectoral multipliers.
"""
function plot_result(m::IOMultipliers; title::String="", save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_mult")
    rows = [Pair{String,String}["x" => _json(m.sectors[i]), "Multiplier" => _json(m.values[i])]
            for i in 1:length(m.values)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Multiplier"), "name" => _json("Multiplier"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Multiplier", ylabel="")
    fttl = isempty(title) ? "$(m.type) $(m.kind) Multipliers" : title
    sub = "Sectoral multipliers ($(length(m.sectors)) sectors)"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(lk::LinkageResult; title="", save_path=nothing) -> PlotOutput

Scatter of Rasmussen power-of-dispersion (`U_i`) vs sensitivity-of-dispersion
(`U_j`) with reference lines at 1, dividing sectors into the key-sector quadrants.
"""
function plot_result(lk::LinkageResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_rasmussen")
    rows = [Pair{String,String}["x" => _json(lk.Ui[i]), "y" => _json(lk.Uj[i]),
                                "group" => _json(lk.sectors[i])]
            for i in 1:length(lk.sectors)]
    data_json = _json_array_of_objects(rows)
    sec_cols = _colors_for(lk.sectors)
    grows = [Pair{String,String}["name" => _json(lk.sectors[i]),
             "color" => _json(sec_cols[i])]
             for i in 1:length(lk.sectors)]
    groups_json = _json_array_of_objects(grows)
    ref = "[" *
        _json_obj(Pair{String,String}["axis" => _json("x"), "value" => "1.0",
            "color" => _json("#999"), "dash" => _json("4,3")]) * "," *
        _json_obj(Pair{String,String}["axis" => _json("y"), "value" => "1.0",
            "color" => _json("#999"), "dash" => _json("4,3")]) * "]"
    js = _render_scatter_js(id, data_json, groups_json;
                            ref_lines_json=ref,
                            xlabel="Uᵢ (backward)", ylabel="Uⱼ (forward)")
    fttl = isempty(title) ? "Rasmussen linkages" : title
    sub = "Backward (Uᵢ) vs forward (Uⱼ) dispersion indices ($(length(lk.sectors)) sectors)"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::LeontiefModel; title="", save_path=nothing) -> PlotOutput

Heatmap of the Leontief inverse matrix `L`.
"""
function plot_result(m::LeontiefModel; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_leontief")
    secs = m.io.sectors
    n = length(secs)
    rows = Vector{Pair{String,String}}[]
    for i in 1:n, j in 1:n
        push!(rows, Pair{String,String}["x" => _json(secs[j]), "y" => _json(secs[i]),
                                        "v" => _json(m.L[i, j])])
    end
    data_json = _json_array_of_objects(rows)
    mx = maximum(m.L)
    # Leontief inverse is nonnegative → single-hue sequential ramp over [0, max]
    # (plotrule Color / Heatmaps; a diverging scale here has a meaningless midpoint).
    js = _render_heatmap_js(id, data_json, _json(secs), _json(secs);
                            xlabel="using sector", ylabel="supplying sector",
                            scale=:sequential, color_domain=[0.0, float(mx)])
    fttl = isempty(title) ? "Leontief inverse" : title
    sub = "Direct & indirect output requirements (n = $(n) sectors)"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(eq::BFEquilibrium; title="", save_path=nothing) -> PlotOutput

Bar chart of real-sector log output changes `dlog x` from an exact B&F
counterfactual.
"""
function plot_result(eq::BFEquilibrium; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_eq")
    rows = [Pair{String,String}["x" => _json(eq.sectors[i]),
                                "dlog x" => _json(eq.dlog_x[i])]
            for i in 1:length(eq.sectors)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("dlog x"), "name" => _json("dlog x"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="dlog x", ylabel="")
    fttl = isempty(title) ? "Baqaee–Farhi Counterfactual Output Changes" : title
    sub = "Aggregate counterfactual dlogY = $(_fmt(eq.dlogY))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(net::ProductionNetwork; title="", save_path=nothing) -> PlotOutput

Bar chart of base Domar weights on real-sector outer nodes. With wedges, plots
cost-based (`λ̃`) and revenue-based (`λ`) side by side.
"""
function plot_result(net::ProductionNetwork; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_net")
    λ = [net.lambda[g] for g in net.outer_nodes]
    λr = [net.lambda_rev[g] for g in net.outer_nodes]
    secs = net.io.sectors
    has_wedges = any(m -> m > 1 + 1e-14, net.mu)
    if has_wedges
        rows = [Pair{String,String}["x" => _json(secs[i]),
                                    "Cost-based λ̃" => _json(λ[i]),
                                    "Revenue-based λ" => _json(λr[i])]
                for i in 1:length(secs)]
        data_json = _json_array_of_objects(rows)
        series_json = "[" *
            _json_obj(Pair{String,String}[
                "key" => _json("Cost-based λ̃"), "name" => _json("Cost-based λ̃"),
                "color" => _json(_PLOT_SERIES[1])]) * "," *
            _json_obj(Pair{String,String}[
                "key" => _json("Revenue-based λ"), "name" => _json("Revenue-based λ"),
                "color" => _json(_PLOT_SERIES[2])]) * "]"
    else
        rows = [Pair{String,String}["x" => _json(secs[i]), "Domar" => _json(λ[i])]
                for i in 1:length(secs)]
        data_json = _json_array_of_objects(rows)
        series_json = "[" * _json_obj(Pair{String,String}[
            "key" => _json("Domar"), "name" => _json("Domar λ̃"),
            "color" => _json(_PLOT_SERIES[1])]) * "]"
    end
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Domar weight", ylabel="")
    fttl = isempty(title) ? "Production Network Domar Weights" : title
    sub = "Nests = $(net.nests)" * (has_wedges ? ", cost-based vs revenue-based" : "")
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(w::BFWedgeDecomp; title="", save_path=nothing) -> PlotOutput

Bar chart of cost-based vs revenue-based Domar weights from a wedge decomposition.
"""
function plot_result(w::BFWedgeDecomp; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_wedge")
    rows = [Pair{String,String}["x" => _json(w.sectors[i]),
                                "Cost-based λ̃" => _json(w.lambda_cost[i]),
                                "Revenue-based λ" => _json(w.lambda_rev[i])]
            for i in 1:length(w.sectors)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" *
        _json_obj(Pair{String,String}[
            "key" => _json("Cost-based λ̃"), "name" => _json("Cost-based λ̃"),
            "color" => _json(_PLOT_SERIES[1])]) * "," *
        _json_obj(Pair{String,String}[
            "key" => _json("Revenue-based λ"), "name" => _json("Revenue-based λ"),
            "color" => _json(_PLOT_SERIES[2])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Domar weight", ylabel="")
    fttl = isempty(title) ? "Baqaee–Farhi Wedge Decomposition" : title
    sub = "Technology = $(_fmt(w.technology)), allocative efficiency = $(_fmt(w.allocative))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::BFMisallocation; title="", save_path=nothing) -> PlotOutput

Grouped bar of exact distance to the frontier (`Exact L`) against the
second-order Harberger term. Includes `First-order` when that term is
nonzero (`:observed`).
"""
function plot_result(m::BFMisallocation; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_misalloc")
    show_fo = abs(m.first_order) > 1e-14
    row = Pair{String,String}["x" => _json("L"),
                              "Exact L" => _json(m.distance),
                              "Second-order" => _json(m.second_order)]
    show_fo && push!(row, "First-order" => _json(m.first_order))
    data_json = _json_array_of_objects([row])
    series_json = "[" *
        _json_obj(Pair{String,String}[
            "key" => _json("Exact L"), "name" => _json("Exact L"),
            "color" => _json(_PLOT_SERIES[1])]) * "," *
        _json_obj(Pair{String,String}[
            "key" => _json("Second-order"), "name" => _json("Second-order"),
            "color" => _json(_PLOT_SERIES[2])])
    if show_fo
        series_json *= "," * _json_obj(Pair{String,String}[
            "key" => _json("First-order"), "name" => _json("First-order"),
            "color" => _json(_PLOT_SERIES[3])])
    end
    series_json *= "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", xlabel="Misallocation", ylabel="L")
    fttl = isempty(title) ? "Baqaee–Farhi Second-Order Misallocation" : title
    sub = "Distance L = $(_fmt(m.distance)), 2nd-order = $(_fmt(m.second_order)) ($(m.point))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(bf::BFLocal; title="", save_path=nothing) -> PlotOutput

Bar chart of Hulten first-order (Domar) elasticities from a generalized local
B&F approximation.
"""
function plot_result(bf::BFLocal; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_local")
    rows = [Pair{String,String}["x" => _json(bf.sectors[i]),
                                "Hulten" => _json(bf.first_order[i])]
            for i in 1:length(bf.sectors)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Hulten"), "name" => _json("Hulten λ̃"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="∂logY/∂logA", ylabel="")
    fttl = isempty(title) ? "Hulten First-Order Elasticities" : title
    sub = "Nests = $(bf.nests), $(length(bf.sectors)) sectors"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(e::BFElasticities; title="", save_path=nothing) -> PlotOutput

Heatmap of real-sector price incidence ``∂ log p_i / ∂ log A_j``.
"""
function plot_result(e::BFElasticities; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_elast")
    secs = e.sectors
    n = length(secs)
    rows = Vector{Pair{String,String}}[]
    for i in 1:n, j in 1:n
        push!(rows, Pair{String,String}["x" => _json(secs[j]), "y" => _json(secs[i]),
                                        "v" => _json(e.dlogp_dlogA[i, j])])
    end
    data_json = _json_array_of_objects(rows)
    mx = maximum(abs, e.dlogp_dlogA; init=1.0)
    js = _render_heatmap_js(id, data_json, _json(secs), _json(secs);
                            xlabel="shock sector j", ylabel="price sector i",
                            scale=:diverging, color_domain=[-float(mx), float(mx)])
    fttl = isempty(title) ? "Price Incidence ∂log p / ∂log A" : title
    sub = "General-equilibrium sectoral price elasticities ($(n)×$(n))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(sc::BFShockCurve; title="", save_path=nothing) -> PlotOutput

Three-series line chart of exact ``Δ log Y``, Hulten, and second-order Taylor
along a one-sector productivity shock grid (the signature B&F concavity figure).
"""
function plot_result(sc::BFShockCurve; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_bf_shock")
    rows = [Pair{String,String}[
                "x" => _json(sc.shocks[i]),
                "Exact" => _json(sc.exact[i]),
                "Hulten" => _json(sc.hulten[i]),
                "Second-order" => _json(sc.second_order[i])]
            for i in 1:length(sc.shocks)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" *
        _json_obj(Pair{String,String}[
            "key" => _json("Exact"), "name" => _json("Exact"),
            "color" => _json(_PLOT_SERIES[1])]) * "," *
        _json_obj(Pair{String,String}[
            "key" => _json("Hulten"), "name" => _json("Hulten"),
            "color" => _json(_PLOT_SERIES[2])]) * "," *
        _json_obj(Pair{String,String}[
            "key" => _json("Second-order"), "name" => _json("Second-order"),
            "color" => _json(_PLOT_SERIES[3])]) * "]"
    js = _render_line_js(id, data_json, series_json; frame=:open,
                         xlabel="Δ log A ($(sc.sector))", ylabel="Δ log Y")
    fttl = isempty(title) ? "Baqaee–Farhi Nonlinear Shock Curve: $(sc.sector)" : title
    sub = "Exact vs Hulten first-order vs second-order Taylor approximation"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(ed::ExportDecomposition; title="", save_path=nothing) -> PlotOutput

Grouped bar chart of KWW (2014) DVA / RDV / FVA / PDC components of gross exports.
"""
function plot_result(ed::ExportDecomposition; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_kww")
    labs = ["DVA", "RDV", "FVA", "PDC"]
    vals = [ed.dva, ed.rdv, ed.fva, ed.pdc]
    rows = [Pair{String,String}["x" => _json(labs[i]), "Value" => _json(vals[i])]
            for i in 1:4]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("Value"), "name" => _json("Value"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", xlabel="Component", ylabel="Value")
    fttl = isempty(title) ? "KWW Gross Export Decomposition" : title
    sub = "Region: $(ed.region), gross exports = $(_fmt(ed.gross_exports))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(vs::VerticalSpecialization; title="", save_path=nothing) -> PlotOutput

Bar chart of sectoral foreign content in exports (HIY / KWW VS).
"""
function plot_result(vs::VerticalSpecialization; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_vs")
    labs = ["sector $(i)" for i in 1:length(vs.by_sector)]
    rows = [Pair{String,String}["x" => _json(labs[i]),
                                "VS" => _json(vs.by_sector[i])]
            for i in 1:length(vs.by_sector)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" * _json_obj(Pair{String,String}[
        "key" => _json("VS"), "name" => _json("Foreign content"),
        "color" => _json(_PLOT_SERIES[1])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel="Foreign content", ylabel="")
    fttl = isempty(title) ? "Vertical Specialization in Exports" : title
    sub = "Region: $(vs.region), aggregate VS share = $(_fmt(vs.vs_share))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::SDAResult; title="", save_path=nothing) -> PlotOutput

Stacked bar chart of structural-decomposition factor effects across all
components `c1..cn` of `total` (one bar per component, stacked by factor in
`r.factors`).
"""
function plot_result(r::SDAResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_sda")
    facs = isempty(r.factors) ? sort(collect(keys(r.effects))) : collect(r.factors)
    n = length(r.total)
    # One group per component of the indicator (sector or stressor), series = factors
    labs = ["c$i" for i in 1:n]
    rows = Vector{Pair{String,String}}[]
    for i in 1:n
        row = Pair{String,String}["x" => _json(labs[i])]
        for f in facs
            haskey(r.effects, f) || continue
            push!(row, string(f) => _json(r.effects[f][i]))
        end
        push!(rows, row)
    end
    data_json = _json_array_of_objects(rows)
    series_parts = String[]
    for (k, f) in enumerate(facs)
        haskey(r.effects, f) || continue
        push!(series_parts, _json_obj(Pair{String,String}[
            "key" => _json(string(f)), "name" => _json(string(f)),
            "color" => _json(_PLOT_SERIES[mod1(k, length(_PLOT_SERIES))])]))
    end
    series_json = "[" * join(series_parts, ",") * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="stacked", orientation="h",
                        xlabel="Effect", ylabel="")
    on_str = r.on isa Symbol ? String(r.on) : string(r.on)
    fttl = isempty(title) ? "Structural Decomposition Analysis (SDA)" : title
    sub = "Method: $(r.method), indicator = $(on_str)"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::RASResult; title="", save_path=nothing) -> PlotOutput

Heatmap of the balanced matrix ``X``.
"""
function plot_result(r::RASResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_ras")
    m, n = size(r.X)
    row_labs = [string(i) for i in 1:m]
    col_labs = [string(j) for j in 1:n]
    rows = [Pair{String,String}[
                "x" => _json(col_labs[j]), "y" => _json(row_labs[i]),
                "v" => _json(r.X[i, j])]
            for i in 1:m for j in 1:n]
    data_json = _json_array_of_objects(rows)
    mx = maximum(abs, r.X; init=0.0)
    mx = mx > 0 ? mx : 1.0
    is_nonneg = minimum(r.X; init=0.0) >= 0
    hscale = is_nonneg ? :sequential : :diverging
    cdom = is_nonneg ? [0.0, float(mx)] : [-float(mx), float(mx)]
    js = _render_heatmap_js(id, data_json, _json(row_labs), _json(col_labs);
                            xlabel="Column", ylabel="Row",
                            scale=hscale, color_domain=cdom)
    fttl = isempty(title) ? "RAS/GRAS Balanced Matrix" : title
    conv_str = r.converged ? "converged in $(r.iterations) iterations" :
                             "did NOT converge after $(r.iterations) iterations"
    sub = "Method: $(r.method), $(conv_str) ($(m)×$(n))"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(fp::RegionalFootprintResult; title="", save_path=nothing) -> PlotOutput

Grouped bar of production-based vs consumption-based totals by region (first
stressor row).
"""
function plot_result(fp::RegionalFootprintResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)

    id = _next_plot_id("io_rfp")
    s = 1                                          # first stressor
    rows = [Pair{String,String}[
                "x" => _json(fp.regions[r]),
                "Production" => _json(fp.production[s, r]),
                "Consumption" => _json(fp.consumption[s, r])]
            for r in 1:length(fp.regions)]
    data_json = _json_array_of_objects(rows)
    series_json = "[" *
        _json_obj(Pair{String,String}[
            "key" => _json("Production"), "name" => _json("Production"),
            "color" => _json(_PLOT_SERIES[1])]) * "," *
        _json_obj(Pair{String,String}[
            "key" => _json("Consumption"), "name" => _json("Consumption"),
            "color" => _json(_PLOT_SERIES[2])]) * "]"
    js = _render_bar_js(id, data_json, series_json;
                        mode="grouped", orientation="h",
                        xlabel=fp.stressors[s], ylabel="")
    fttl = isempty(title) ? "Regional Footprint" : title
    sub = "$(fp.name) — stressor: $(fp.stressors[s]) (production vs consumption)"
    panel = _PanelSpec(id, "", js)
    p = _make_plot([panel]; title=fttl, subtitle=sub, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(io::IOData; view=:flows, title="", save_path=nothing) -> PlotOutput

Visualize an input-output table ([`IOData`](@ref)):
- `:flows` (default) — sequential heatmap of intermediate transactions `Z`.
- `:output` — horizontal bar chart of sectoral gross output `x`.
"""
function plot_result(io::IOData; view::Symbol=:flows, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    view in (:flows, :output) ||
        throw(ArgumentError("Unknown view :$view for IOData; use :flows or :output"))
    secs = io.sectors
    n = length(secs)
    if view === :flows
        id = _next_plot_id("io_data_z")
        rows = [Pair{String,String}["x" => _json(secs[j]), "y" => _json(secs[i]),
                                    "v" => _json(io.Z[i, j])]
                for i in 1:n for j in 1:n]
        mx = maximum(io.Z; init=0.0)
        mx = mx > 0 ? float(mx) : 1.0
        mn = minimum(io.Z; init=0.0)
        hscale = mn >= 0 ? :sequential : :diverging
        cdom = mn >= 0 ? [0.0, mx] : [-max(abs(float(mn)), mx), max(abs(float(mn)), mx)]
        js = _render_heatmap_js(id, _json_array_of_objects(rows), _json(secs), _json(secs);
                                xlabel="using sector", ylabel="supplying sector",
                                scale=hscale, color_domain=cdom)
        fttl = isempty(title) ? "Input-Output Intermediate Flows (Z)" : title
        sub = "$(n) sectors, $(length(io.regions)) region(s), unit=$(io.unit)"
    else
        id = _next_plot_id("io_data_x")
        rows = [Pair{String,String}["x" => _json(secs[i]), "Output" => _json(io.x[i])]
                for i in 1:n]
        s_json = _series_json(["Gross output"], [_PLOT_SERIES[1]]; keys=["Output"])
        js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                            mode="grouped", orientation="h",
                            xlabel="Gross output ($(io.unit))", ylabel="")
        fttl = isempty(title) ? "Input-Output Gross Output" : title
        sub = "$(n) sectors, $(length(io.regions)) region(s)"
    end
    p = _make_plot([_PanelSpec(id, "", js)]; title=fttl, subtitle=sub, ncols=1,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::GhoshModel; title="", save_path=nothing) -> PlotOutput

Heatmap of the Ghosh supply-side inverse matrix `G`.
"""
function plot_result(m::GhoshModel; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    id = _next_plot_id("io_ghosh")
    secs = m.io.sectors
    n = length(secs)
    rows = [Pair{String,String}["x" => _json(secs[j]), "y" => _json(secs[i]),
                                "v" => _json(m.G[i, j])]
            for i in 1:n for j in 1:n]
    mx = maximum(m.G; init=0.0)
    mx = mx > 0 ? float(mx) : 1.0
    js = _render_heatmap_js(id, _json_array_of_objects(rows), _json(secs), _json(secs);
                            xlabel="using sector", ylabel="supplying sector",
                            scale=:sequential, color_domain=[0.0, mx])
    fttl = isempty(title) ? "Ghosh inverse" : title
    sub = "Supply-side direct & indirect allocation requirements (n = $(n) sectors)"
    p = _make_plot([_PanelSpec(id, "", js)]; title=fttl, subtitle=sub, ncols=1,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(fp::FootprintResult; view=:by_sector, title="", save_path=nothing) -> PlotOutput

Horizontal bar chart of consumption-based environmental footprints
([`FootprintResult`](@ref)) for the first stressor:
- `:by_sector` (default) — footprint by supplying sector (`fp.by_sector`).
- `:by_fd` — footprint by final-demand category (`fp.total`).
"""
function plot_result(fp::FootprintResult; view::Symbol=:by_sector, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    view in (:by_sector, :by_fd) ||
        throw(ArgumentError("Unknown view :$view for FootprintResult; use :by_sector or :by_fd"))
    id = _next_plot_id("io_fp")
    s = 1
    vals = view === :by_sector ? @view(fp.by_sector[s, :]) : @view(fp.total[s, :])
    lbl_prefix = view === :by_sector ? "sector" : "fd"
    labs = ["$(lbl_prefix) $(i)" for i in eachindex(vals)]
    rows = [Pair{String,String}["x" => _json(labs[i]), "Footprint" => _json(vals[i])]
            for i in eachindex(vals)]
    s_json = _series_json([fp.stressors[s]], [_PLOT_SERIES[1]]; keys=["Footprint"])
    js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                        mode="grouped", orientation="h",
                        xlabel=fp.stressors[s], ylabel="")
    fttl = isempty(title) ? "Consumption-Based Footprint" : title
    sub = "$(fp.name) — stressor: $(fp.stressors[s]) ($(view))"
    p = _make_plot([_PanelSpec(id, "", js)]; title=fttl, subtitle=sub, ncols=1,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end
