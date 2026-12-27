# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for DiD types: DIDResult, EventStudyLP, BaconDecomposition.
"""

# NOTE: `_render_scatter_js` was relocated to render.jl (plotrule A1 — renderers
# live only in render.jl) in the PLT plotting overhaul (PLT-19). The call sites in
# this file (BaconDecomposition) use it unchanged.

# =============================================================================
# DIDResult — Event Study Coefficient Plot
# =============================================================================

"""
    plot_result(did::DIDResult; style=:whisker, title="", save_path=nothing)

Plot DiD event-study coefficients.

`style=:whisker` (default) draws a per-event-time **dot-and-whisker** coefficient
plot — a point at each event time with its CI whisker and a HOLLOW marker at the
omitted reference period — because a continuous ribbon over-smooths discrete
coefficients (plotrule Form: event study). `style=:ribbon` restores the line + CI
band. Both carry a vertical dashed treatment line at event time 0, a horizontal
zero reference line, and integer event-time ticks.
"""
function plot_result(did::DIDResult{T};
                     style::Symbol=:whisker,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    style in (:whisker, :ribbon) ||
        throw(ArgumentError("style must be :whisker or :ribbon, got :$style"))
    id = _next_plot_id("did_es")

    # Reference lines: horizontal zero + vertical treatment cutoff between ref_period and treatment
    # (offset ref_period + 0.5 separates pre/post without bisecting a marker; plotrule #965).
    treat_x = Float64(did.reference_period) + 0.5
    refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}," *
           "{\"value\":$(_json(treat_x)),\"color\":\"$(_PLOT_ALERT)\",\"dash\":\"6,3\",\"axis\":\"x\"}]"

    if style == :whisker
        # Under base_period=:varying the e=−1 coefficient is estimated, so it is drawn
        # as an ordinary point with its whisker rather than a hollow reference (#548).
        data_json = _whisker_data_json(did.event_times, did.att, did.ci_lower,
                                       did.ci_upper, did.reference_period;
                                       mark_reference=did.base_period != :varying)
        js = _render_whisker_js(id, data_json; color=_PLOT_SERIES[1], point_label="ATT",
                                ref_lines_json=refs, integer_x=true, frame=:open,
                                xlabel="Event Time", ylabel="ATT")
    else
        rows = Vector{Pair{String,String}}[]
        for i in 1:length(did.event_times)
            push!(rows, [
                "x" => _json(did.event_times[i]),
                "att" => _json(did.att[i]),
                "ci_lo" => _json(did.ci_lower[i]),
                "ci_hi" => _json(did.ci_upper[i]),
                "zero" => "0"
            ])
        end
        data_json = _json_array_of_objects(rows)
        s_json = _series_json(["ATT"], [_PLOT_SERIES[1]]; keys=["att"])
        bands = "[{\"lo_key\":\"ci_lo\",\"hi_key\":\"ci_hi\",\"color\":\"$(_PLOT_SERIES[1])\",\"alpha\":$(_PLOT_CI_ALPHA)}]"
        js = _render_line_js(id, data_json, s_json;
                             bands_json=bands, ref_lines_json=refs, integer_x=true,
                             frame=:open, xlabel="Event Time", ylabel="ATT")
    end

    ptitle = "Event Study"
    panel = _PanelSpec(id, ptitle, js)

    if isempty(title)
        method_str = did.method == :twfe ? "TWFE" :
                     did.method == :callaway_santanna ? "Callaway-Sant'Anna" :
                     did.method == :sun_abraham ? "Sun-Abraham" :
                     did.method == :bjs ? "BJS" :
                     did.method == :did_multiplegt ? "dCDH" :
                     string(did.method)
        title = "DiD Event Study: $(did.outcome_var) ($method_str)"
    end

    p = _make_plot([panel]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# EventStudyLP — LP-based Event Study Plot
# =============================================================================

function _plot_event_study_whisker(coefficients::AbstractVector,
                                   ci_lower::AbstractVector,
                                   ci_upper::AbstractVector,
                                   event_times::AbstractVector{<:Integer},
                                   reference_period::Integer;
                                   clean_controls::Bool,
                                   outcome_var::AbstractString,
                                   style::Symbol=:whisker,
                                   ptitle::String="",
                                   title::String="",
                                   save_path::Union{AbstractString,Nothing}=nothing)
    style in (:whisker, :ribbon) ||
        throw(ArgumentError("style must be :whisker or :ribbon, got :$style"))
    id = _next_plot_id("eslp")
    label = clean_controls ? "LP-DiD" : "LP"
    method_label = clean_controls ? "LP-DiD" : "Event Study LP"

    # horizontal zero + vertical treatment cutoff at reference_period + 0.5
    treat_x = Float64(reference_period) + 0.5
    refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}," *
           "{\"value\":$(_json(treat_x)),\"color\":\"$(_PLOT_ALERT)\",\"dash\":\"6,3\",\"axis\":\"x\"}]"

    if style == :whisker
        data_json = _whisker_data_json(event_times, coefficients,
                                       ci_lower, ci_upper, reference_period)
        js = _render_whisker_js(id, data_json; color=_PLOT_SERIES[1], point_label=label,
                                ref_lines_json=refs, integer_x=true, frame=:open,
                                xlabel="Event Time", ylabel="Coefficient")
    else
        rows = Vector{Pair{String,String}}[]
        for i in 1:length(event_times)
            push!(rows, [
                "x" => _json(event_times[i]),
                "coef" => _json(coefficients[i]),
                "ci_lo" => _json(ci_lower[i]),
                "ci_hi" => _json(ci_upper[i]),
                "zero" => "0"
            ])
        end
        data_json = _json_array_of_objects(rows)
        s_json = _series_json([label], [_PLOT_SERIES[1]]; keys=["coef"])
        bands = "[{\"lo_key\":\"ci_lo\",\"hi_key\":\"ci_hi\",\"color\":\"$(_PLOT_SERIES[1])\",\"alpha\":$(_PLOT_CI_ALPHA)}]"
        js = _render_line_js(id, data_json, s_json;
                             bands_json=bands, ref_lines_json=refs, integer_x=true,
                             frame=:open, xlabel="Event Time", ylabel="Coefficient")
    end

    panel_title = isempty(ptitle) ? "Dynamic Treatment Effects ($method_label)" : ptitle
    panel = _PanelSpec(id, panel_title, js)
    fig_title = isempty(title) ? "$(outcome_var) ($(method_label))" : title

    p = _make_plot([panel]; title=fig_title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(eslp::EventStudyLP; style=:whisker, title="", save_path=nothing)

Plot LP-based event-study dynamic treatment effects.

`style=:whisker` (default) draws a per-event-time dot-and-whisker coefficient plot
with a hollow marker at the omitted reference period; `style=:ribbon` restores the
line + CI band. Both carry a vertical treatment line at event time 0, a horizontal
zero line, and integer event-time ticks. Title includes "(LP-DiD)" if
`clean_controls`, else "(Event Study LP)".
"""
function plot_result(eslp::EventStudyLP{T};
                     style::Symbol=:whisker,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    _plot_event_study_whisker(eslp.coefficients, eslp.ci_lower, eslp.ci_upper,
                              eslp.event_times, eslp.reference_period;
                              clean_controls=eslp.clean_controls,
                              outcome_var=eslp.outcome_var,
                              style=style, title=title, save_path=save_path)
end

function plot_result(r::LPDiDResult{T};
                     style::Symbol=:whisker,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    _plot_event_study_whisker(r.coefficients, r.ci_lower, r.ci_upper,
                              r.event_times, r.reference_period;
                              clean_controls=true,
                              outcome_var=r.outcome_var,
                              style=style,
                              title=isempty(title) ? "LP-DiD (Dube et al. 2025)" : title,
                              save_path=save_path)
end

# =============================================================================
# BaconDecomposition — Scatter Plot
# =============================================================================

"""
    plot_result(bd::BaconDecomposition; title="", save_path=nothing)

Plot Bacon decomposition as a scatter plot.

X-axis = 2x2 DiD estimate, Y-axis = weight, colored by comparison type.
Vertical dashed line at the overall TWFE estimate.
"""
function plot_result(bd::BaconDecomposition{T};
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = length(bd.estimates)
    id = _next_plot_id("bacon")

    # Map comparison types to display names
    type_names = Dict{Symbol,String}(
        :earlier_vs_later => "Earlier vs Later",
        :later_vs_earlier => "Later vs Earlier",
        :treated_vs_untreated => "Treated vs Untreated"
    )

    # Build data JSON: {x: estimate, y: weight, group: type_name}
    rows = String[]
    unique_types = unique(bd.comparison_type)
    for i in 1:n
        gname = get(type_names, bd.comparison_type[i], string(bd.comparison_type[i]))
        push!(rows, "{\"x\":$(_json(bd.estimates[i])),\"y\":$(_json(bd.weights[i])),\"group\":$(_json(gname))}")
    end
    data_json = "[" * join(rows, ",\n") * "]"

    # Build groups JSON
    group_colors = String[]
    group_names_list = String[]
    for (gi, gt) in enumerate(unique_types)
        gname = get(type_names, gt, string(gt))
        push!(group_names_list, gname)
        push!(group_colors, _PLOT_SERIES[mod1(gi, length(_PLOT_SERIES))])
    end
    groups_parts = String[]
    for (gi, gname) in enumerate(group_names_list)
        push!(groups_parts, "{\"name\":$(_json(gname)),\"color\":$(_json(group_colors[gi]))}")
    end
    groups_json = "[" * join(groups_parts, ",") * "]"

    # Reference line at overall ATT (vertical)
    refs = "[{\"value\":$(_json(bd.overall_att)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"6,3\",\"axis\":\"x\"}]"

    js = _render_scatter_js(id, data_json, groups_json;
                            ref_lines_json=refs,
                            xlabel="2x2 DiD Estimate", ylabel="Weight")

    ptitle = "Estimate vs Weight (dashed: TWFE = $(_fmt(bd.overall_att; digits=3)))"
    panel = _PanelSpec(id, ptitle, js)

    if isempty(title)
        title = "Bacon Decomposition (TWFE = $(_fmt(bd.overall_att; digits=3)))"
    end

    p = _make_plot([panel]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# HonestDiDResult — Dual CI Band Plot
# =============================================================================

"""
    plot_result(hd::HonestDiDResult; title="", save_path=nothing)

Plot HonestDiD sensitivity analysis with dual CI bands.

Shows original confidence intervals (narrow) and robust confidence intervals
(wide, accounting for parallel trends violations), with breakdown value
annotated.
"""
function plot_result(hd::HonestDiDResult{T};
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n_evt = length(hd.post_event_times)
    id = _next_plot_id("honest_did")

    # Build data JSON
    rows = Vector{Pair{String,String}}[]
    for i in 1:n_evt
        push!(rows, [
            "x" => _json(hd.post_event_times[i]),
            "att" => _json(hd.post_att[i]),
            "orig_lo" => _json(hd.original_ci_lower[i]),
            "orig_hi" => _json(hd.original_ci_upper[i]),
            "robust_lo" => _json(hd.robust_ci_lower[i]),
            "robust_hi" => _json(hd.robust_ci_upper[i]),
            "zero" => "0"
        ])
    end
    data_json = _json_array_of_objects(rows)

    s_json = _series_json(["ATT"], [_PLOT_SERIES[1]]; keys=["att"])
    # Overlapping CI bands must differ in BOTH color and alpha and each be legended
    # (plotrule Color: CI bands; PLT-16). Robust = wider/lighter orange; original =
    # narrower/darker blue (the parent ATT line's hue).
    bands = "[{\"lo_key\":\"robust_lo\",\"hi_key\":\"robust_hi\",\"name\":\"Robust CI\",\"color\":\"$(_PLOT_SERIES[2])\",\"alpha\":0.12}," *
            "{\"lo_key\":\"orig_lo\",\"hi_key\":\"orig_hi\",\"name\":\"Original CI\",\"color\":\"$(_PLOT_SERIES[1])\",\"alpha\":0.3}]"
    refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"

    js = _render_line_js(id, data_json, s_json;
                         bands_json=bands, ref_lines_json=refs,
                         integer_x=true, frame=:open,
                         xlabel="Event Time", ylabel="ATT")

    ptitle = hd.restriction == :sd ?
        "Honest DiD Sensitivity (\u0394\u02E2\u1D48, M = $(_fmt(hd.M; digits=3)))" :
        "Honest DiD Sensitivity (\u0394\u1D3F\u1D39, M\u0305 = $(_fmt(hd.Mbar; digits=3)))"
    panel = _PanelSpec(id, ptitle, js)

    if isempty(title)
        title = "Honest DiD: Robust CI (breakdown = $(_fmt(hd.breakdown_value; digits=3)))"
    end

    p = _make_plot([panel]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Weight / pretrend diagnostics (#841 PR7)
# =============================================================================

"""
    plot_result(r::NegativeWeightResult; title="", save_path=nothing)

Negative-weights diagnostic: two-way-fixed-effects weights by cohort–time
pair as bars (capped at 12 pairs with a cap note), with a zero reference line.
Whether any weights are negative, how many, and their total are stated in the
panel subtitle — the verdict, not just the picture. There is no test level on
this diagnostic, so no `level` keyword applies.
"""
function plot_result(r::NegativeWeightResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    nshow = min(length(r.weights), 12)
    labels = ["$(g),$(t)" for (g, t) in r.cohort_time_pairs[1:nshow]]
    rows = [["x" => _json(labels[i]), "w" => _json(r.weights[i])]
            for i in 1:nshow]
    id = _next_plot_id("negw")
    js = _render_bar_js(id, _json_array_of_objects(rows),
                        _series_json(["Weight"], [_PLOT_SERIES[1]]; keys=["w"]);
                        mode="grouped", orientation="h",
                        xlabel="Weight", ylabel="")
    capnote = length(r.weights) > nshow ?
        " (showing $(nshow) of $(length(r.weights)) pairs)" : ""
    verdict = r.has_negative_weights ? "NEGATIVE ($(r.n_negative), total $(_fmt(r.total_negative_weight; digits=3)))" : "none"
    sub = "TWFE weights$(capnote) — negative: $(verdict)"
    isempty(title) && (title = "Negative-Weights Diagnostic")
    p = _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::PretrendTestResult; title="", save_path=nothing, conf_level=DEFAULT_CI_MICRO)

Pretrend (parallel-trends placebo) test: pre-treatment coefficients as a
dot-and-whisker (`β ± z·SE` at confidence level `conf_level`, default `0.90`, `DEFAULT_CI_MICRO`),
with a zero reference line. The joint test statistic, p-value, and test type
are stated in the panel subtitle.
"""
function plot_result(r::PretrendTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MICRO) where {T}
    z = _conf_z(conf_level)
    names = ["lead $i" for i in eachindex(r.pre_coefficients)]
    panel = _coef_panel("pretrend", names, r.pre_coefficients, r.pre_se;
                        z=z, ptitle="Pre-trends ($(r.test_type): " *
                        "χ²=$(_fmt(r.statistic; digits=3)), " *
                        "p=$(_fmt(r.pvalue; digits=3)), $(_ci_pct(conf_level))% CI)")
    ftitle = isempty(title) ? "Pretrend Placebo Test" : title
    p = _make_plot([panel]; title=ftitle, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end
