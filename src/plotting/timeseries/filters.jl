# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for filter types: HPFilter, Hamilton, BN, BK, BoostedHP.
"""

# =============================================================================
# Shared Filter Plotting
# =============================================================================

"""
Generate a 2-panel figure for a filter result: (1) Original + Trend, (2) Cycle.

- `tr`: trend component
- `cyc`: cycle component
- `filter_name`: display name
- `original`: original series (optional). When absent and `offset > 0` (Hamilton/BK
  drop leading observations) the pre-trim original **cannot** be recovered from the
  trimmed trend/cycle, so the Original line is **omitted** rather than fabricated
  (plotrule Anti-Pattern #5); a subtitle notes it. When absent and `offset == 0` it
  is reconstructed as `trend + cycle` and labelled "Original (reconstructed)".
- `offset`: index offset for shorter filters (Hamilton, BK)
- `T_obs`: original series length
- `dates`: optional calendar labels (length ≥ `offset + n`) aligned to the *full*
  series so each drawn point shows its calendar position (PLT-08).
"""
function _plot_filter_panels(tr::AbstractVector, cyc::AbstractVector,
                             filter_name::String;
                             original::Union{AbstractVector,Nothing}=nothing,
                             offset::Int=0, T_obs::Int=0,
                             dates::Union{AbstractVector,Nothing}=nothing,
                             stored_dates::Union{AbstractVector,Nothing}=nothing,
                             shade::Union{AbstractVector,Nothing}=nothing)
    n = length(tr)
    reconstructed = false
    if original !== nothing
        orig = original
        has_original = true
    elseif offset == 0
        orig = tr .+ cyc
        has_original = true
        reconstructed = true
    else
        orig = nothing
        has_original = false
    end

    data_json = _filter_data_json(tr, cyc; original=orig, offset=offset)

    # Date axis: label calendar positions offset+1 .. offset+n with dates.
    xlabel = "Period"
    x_ticks_json = "null"
    xvals = collect((1:n) .+ offset)
    dlabels = nothing
    if dates !== nothing
        dvec = _coerce_date_labels(dates)
        if dvec !== nothing
            if length(dvec) < offset + n
                throw(ArgumentError("dates has length $(length(dvec)); expected at least " *
                    "$(offset + n) to cover the filter's calendar range (offset=$offset, n=$n)"))
            end
            dlabels = dvec[(1:n) .+ offset]
            x_ticks_json = _x_ticks_json(xvals, dlabels)
            xlabel = "Date"
        end
    elseif stored_dates !== nothing
        dvec = _coerce_date_labels(stored_dates)
        if dvec !== nothing
            if length(dvec) == n
                dlabels = dvec
            elseif length(dvec) >= offset + n
                dlabels = dvec[(1:n) .+ offset]
            end
            if dlabels !== nothing
                x_ticks_json = _x_ticks_json(xvals, dlabels)
                xlabel = "Date"
            end
        end
    end
    regions_json = _resolve_shade_regions(shade, xvals, dlabels)

    # Panel 1: Original (or reconstructed) + Trend
    id1 = _next_plot_id("filt_tc")
    if has_original
        orig_label = reconstructed ? "Original (reconstructed)" : "Original"
        s1 = _series_json([orig_label, "Trend"], [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["orig", "trend"], dash=["", "6,3"])
    else
        s1 = _series_json(["Trend"], [_PLOT_SERIES[2]]; keys=["trend"], dash=["6,3"])
    end
    js1 = _render_line_js(id1, data_json, s1; xlabel=xlabel, ylabel="Value",
                          regions_json=regions_json, x_ticks_json=x_ticks_json,
                          integer_x=(dlabels === nothing))
    subtitle1 = if !has_original
        "Trend-Cycle Decomposition (original not supplied; pass original= to overlay it)"
    elseif reconstructed
        "Trend-Cycle Decomposition (original = trend + cycle)"
    else
        "Trend-Cycle Decomposition"
    end
    p1 = _PanelSpec(id1, subtitle1, js1)

    # Panel 2: Cycle + zero line
    id2 = _next_plot_id("filt_cy")
    s2 = _series_json(["Cycle"], [_PLOT_SERIES[3]]; keys=["cycle"])
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js2 = _render_line_js(id2, data_json, s2;
                          ref_lines_json=refs, regions_json=regions_json,
                          x_ticks_json=x_ticks_json, integer_x=(dlabels === nothing),
                          xlabel=xlabel, ylabel="Cycle")
    p2 = _PanelSpec(id2, "Cyclical Component", js2)

    [p1, p2]
end

# =============================================================================
# HPFilterResult
# =============================================================================

"""
    plot_result(r::HPFilterResult; title="", save_path=nothing)

Plot HP filter: original+trend and cycle.
"""
function plot_result(r::HPFilterResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    panels = _plot_filter_panels(r.trend, r.cycle, "HP Filter";
                                 original=r.trend .+ r.cycle, dates=dates,
                                 stored_dates=r.dates, shade=shade)
    if isempty(title)
        title = "Hodrick-Prescott Filter (λ=$(round(r.lambda, sigdigits=4)))"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# HamiltonFilterResult
# =============================================================================

"""
    plot_result(r::HamiltonFilterResult; original=nothing, title="", save_path=nothing)

Plot Hamilton filter: original+trend and cycle.

Pass the original series via `original` kwarg since HamiltonFilterResult
doesn't store it.
"""
function plot_result(r::HamiltonFilterResult{T};
                     original::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    offset = r.valid_range.start - 1
    panels = _plot_filter_panels(r.trend, r.cycle, "Hamilton Filter";
                                 original=original, offset=offset,
                                 T_obs=r.T_obs, dates=dates, stored_dates=r.dates, shade=shade)
    if isempty(title)
        title = "Hamilton (2018) Filter (h=$(r.h), p=$(r.p))"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# BeveridgeNelsonFilterResult
# =============================================================================

"""
    plot_result(r::BeveridgeNelsonFilterResult; title="", save_path=nothing)

Plot BN decomposition: trend+original and cycle.
"""
function plot_result(r::BeveridgeNelsonFilterResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    panels = _plot_filter_panels(r.trend, r.cycle, "BN Decomposition";
                                 original=r.trend .+ r.cycle, dates=dates,
                                 stored_dates=r.dates, shade=shade)
    if isempty(title)
        p, d, q = r.arima_order
        title = "Beveridge-Nelson Decomposition (ARIMA($p,$d,$q))"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# BaxterKingFilterResult
# =============================================================================

"""
    plot_result(r::BaxterKingFilterResult; original=nothing, title="", save_path=nothing)

Plot BK band-pass filter.
"""
function plot_result(r::BaxterKingFilterResult{T};
                     original::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    offset = r.valid_range.start - 1
    panels = _plot_filter_panels(r.trend, r.cycle, "BK Filter";
                                 original=original, offset=offset,
                                 T_obs=r.T_obs, dates=dates, stored_dates=r.dates, shade=shade)
    if isempty(title)
        title = "Baxter-King Band-Pass Filter ([$(r.pl), $(r.pu)], K=$(r.K))"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# BoostedHPFilterResult
# =============================================================================

"""
    plot_result(r::BoostedHPFilterResult; title="", save_path=nothing)

Plot boosted HP filter.
"""
function plot_result(r::BoostedHPFilterResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    panels = _plot_filter_panels(r.trend, r.cycle, "Boosted HP";
                                 original=r.trend .+ r.cycle, dates=dates,
                                 stored_dates=r.dates, shade=shade)
    if isempty(title)
        title = "Boosted HP Filter ($(r.stopping), $(r.iterations) iter)"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# BandpassFilterResult
# =============================================================================

"""
    plot_result(r::BandpassFilterResult; title="", save_path=nothing)

Plot frequency-domain ideal band-pass filter decomposition.
"""
function plot_result(r::BandpassFilterResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    panels = _plot_filter_panels(r.trend, r.cycle, "Ideal Band-Pass";
                                 original=r.trend .+ r.cycle, dates=dates,
                                 stored_dates=r.dates, shade=shade)
    if isempty(title)
        title = "Ideal Band-Pass Filter ([$(round(r.f_low; digits=3)), $(round(r.f_high; digits=3))])"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# X13FilterResult
# =============================================================================

"""
    plot_result(r::X13FilterResult; dates=nothing, shade=nothing, title="", save_path=nothing)

Plot X-13 seasonal adjustment: (1) Original + Trend + SA, (2) Seasonal, (3) Irregular.
"""
function plot_result(r::X13FilterResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = r.T_obs
    eff_dates = _slice_plot_dates(dates, n; stored_dates=r.dates, tail=false)
    xs = collect(1:n)
    x_ticks_json = eff_dates === nothing ? "null" : _x_ticks_json(xs, eff_dates)
    regions_json = _resolve_shade_regions(shade, xs, eff_dates)
    xlabel = eff_dates === nothing ? "Period" : "Date"

    # Panel 1: Original + Trend + SA
    rows1 = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(rows1, ["x" => _json(i), "orig" => _json(r.original[i]),
                       "trend" => _json(r.trend[i]), "sa" => _json(r.adjusted[i])])
    end
    data1 = _json_array_of_objects(rows1)
    id1 = _next_plot_id("x13_tc")
    s1 = _series_json(["Original", "Trend", "Seasonally Adjusted"],
                       [_PLOT_SERIES[1], _PLOT_SERIES[2], _PLOT_SERIES[3]];
                       keys=["orig", "trend", "sa"], dash=["", "6,3", "3,3"])
    js1 = _render_line_js(id1, data1, s1; regions_json=regions_json,
                          x_ticks_json=x_ticks_json, integer_x=(eff_dates === nothing),
                          xlabel=xlabel, ylabel="Value")
    p1 = _PanelSpec(id1, "Trend-Cycle Decomposition", js1)

    # Panel 2: Seasonal component
    rows2 = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(rows2, ["x" => _json(i), "seasonal" => _json(r.seasonal[i])])
    end
    data2 = _json_array_of_objects(rows2)
    id2 = _next_plot_id("x13_seas")
    s2 = _series_json(["Seasonal"], [_PLOT_SERIES[4]]; keys=["seasonal"])
    ref_val = r.transform == :log ? "1" : "0"
    refs2 = "[{\"value\":$ref_val,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js2 = _render_line_js(id2, data2, s2; ref_lines_json=refs2,
                          regions_json=regions_json, x_ticks_json=x_ticks_json,
                          integer_x=(eff_dates === nothing),
                          xlabel=xlabel, ylabel="Seasonal")
    p2 = _PanelSpec(id2, "Seasonal Component", js2)

    # Panel 3: Irregular component
    rows3 = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(rows3, ["x" => _json(i), "irregular" => _json(r.irregular[i])])
    end
    data3 = _json_array_of_objects(rows3)
    id3 = _next_plot_id("x13_irr")
    s3 = _series_json(["Irregular"], [_PLOT_SERIES[5]]; keys=["irregular"])
    js3 = _render_line_js(id3, data3, s3; ref_lines_json=refs2,
                          regions_json=regions_json, x_ticks_json=x_ticks_json,
                          integer_x=(eff_dates === nothing),
                          xlabel=xlabel, ylabel="Irregular")
    p3 = _PanelSpec(id3, "Irregular Component", js3)

    if isempty(title)
        p_o, d_o, q_o, P_o, D_o, Q_o = r.arima_order
        title = "X-13ARIMA-SEATS ($(uppercase(string(r.method))), ($p_o,$d_o,$q_o)($P_o,$D_o,$Q_o)_$(r.frequency))"
    end
    p = _make_plot([p1, p2, p3]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Steady-State Kalman Filter Plot (#923)
# =============================================================================

# Build scatter rows for complex closed-loop eigenvalues relative to the unit circle.
function _ri_eigs_scatter_json(eigs::AbstractVector)
    rows = Vector{Pair{String,String}}[]
    used = Set{String}()
    all_inside = true
    for lambda in eigs
        m = abs(lambda)
        inside = isfinite(m) && m < 1
        inside || (all_inside = false)
        grp = inside ? "Inside unit circle" : "On/outside unit circle"
        push!(used, grp)
        push!(rows, ["x" => _json(real(lambda)),
                     "y" => _json(imag(lambda)),
                     "group" => _json(grp)])
    end
    return _json_array_of_objects(rows), used, all_inside
end

"""
    plot_result(ssk::SteadyStateKalman; title="", save_path=nothing)

Plot the closed-loop Kalman transition eigenvalues `ssk.closed_loop_eigs` in
the complex plane against a dashed unit-circle reference (`_render_scatter_js`),
flagging roots with `|λ| ≥ 1` in the alert color.
"""
function plot_result(ssk::SteadyStateKalman{T};
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    data_json, used, all_inside = _ri_eigs_scatter_json(ssk.closed_loop_eigs)
    order = ["Inside unit circle" => _PLOT_SERIES[1],
             "On/outside unit circle" => _PLOT_ALERT]
    gparts = String[]
    for (nm, col) in order
        nm in used || continue
        push!(gparts, "{\"name\":$(_json(nm)),\"color\":$(_json(col))}")
    end
    groups_json = "[" * join(gparts, ",") * "]"
    shapes = "[{\"type\":\"circle\",\"cx\":0,\"cy\":0,\"r\":1,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    refs = "[{\"value\":0,\"axis\":\"x\",\"color\":\"#ccc\",\"dash\":\"2,2\"}," *
           "{\"value\":0,\"axis\":\"y\",\"color\":\"#ccc\",\"dash\":\"2,2\"}]"
    id = _next_plot_id("ssk_eigs")
    js = _render_scatter_js(id, data_json, groups_json;
                            ref_lines_json=refs, ref_shapes_json=shapes,
                            aspect=:equal, xlabel="Real", ylabel="Imaginary")

    finite_mods = Float64[abs(z) for z in ssk.closed_loop_eigs if isfinite(abs(z))]
    rho_str = isempty(finite_mods) ? "NaN" : _fmt(maximum(finite_mods); digits=4)
    status = all_inside ? "STABLE" : "UNSTABLE"
    ptitle = "Closed-Loop Eigenvalues ($(status) — max |λ| = $(rho_str))"
    isempty(title) && (title = "Steady-State Kalman Filter")

    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end
