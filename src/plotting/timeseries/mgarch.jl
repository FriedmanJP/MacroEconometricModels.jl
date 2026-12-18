# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for multivariate GARCH models (EV-16, #424):
`view=:correlations` (pairwise conditional-correlation series over time) and
`view=:covariance_heatmap` (the conditional covariance `Hₜ` at a chosen `t`).
"""

# =============================================================================
# MGARCHModel — conditional correlations & covariance heatmap
# =============================================================================

"""
    plot_result(m::MGARCHModel; view=:correlations, at=nothing, title="", save_path=nothing)

Visualize a multivariate GARCH fit.

- `view=:correlations` — every pairwise conditional correlation `ρᵢⱼ,ₜ` over time.
- `view=:covariance_heatmap` — heatmap of the conditional covariance `Hₜ` at time `at`
  (default: the last observation).
"""
function plot_result(m::MGARCHModel{T};
                     view::Symbol=:correlations, at::Union{Int,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :correlations
        p = _mgarch_corr_plot(m, title; dates=dates)
    elseif view === :covariance_heatmap
        p = _mgarch_cov_heatmap(m, at, title; dates=dates)
    else
        throw(ArgumentError("unknown view $view — use :correlations or :covariance_heatmap"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _mgarch_corr_plot(m::MGARCHModel{T}, title::String;
                           dates::Union{AbstractVector,Nothing}=nothing) where {T}
    id = _next_plot_id("mgarch_corr")
    R = correlations(m)      # n×n×T
    n = m.n
    Tn = size(R, 3)
    pairs = [(i, j) for i in 1:n for j in (i+1):n]
    keys = ["r$(i)_$(j)" for (i, j) in pairs]
    names = ["ρ($i,$j)" for (i, j) in pairs]

    rows = Vector{Pair{String,String}}[]
    for t in 1:Tn
        row = Pair{String,String}["x" => _json(t)]
        for (k, (i, j)) in enumerate(pairs)
            push!(row, keys[k] => _json(R[i, j, t]))
        end
        push!(rows, row)
    end
    data_json = _json_array_of_objects(rows)
    dlabels = _slice_plot_dates(dates, Tn; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:Tn), dlabels)
    xlab = dlabels === nothing ? "Time" : "Date"
    # Entity-stable colors: pair ρ(i,j) keeps its hue across a filtered replot
    # (plotrule Color; PLT-13). Red stays reserved for the zero reference line.
    s_json = _series_json(names, _colors_for(names); keys=keys)
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js = _render_line_js(id, data_json, s_json;
                         ref_lines_json=refs, x_ticks_json=x_ticks_json,
                         integer_x=(dlabels === nothing),
                         xlabel=xlab, ylabel="Conditional correlation")
    sub = "Pairwise dynamic conditional correlations (n=$(m.n), T=$Tn)"
    isempty(title) && (title = "Conditional Correlations ($(uppercase(string(m.kind))))")
    _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub)
end

function _mgarch_cov_heatmap(m::MGARCHModel{T}, at::Union{Int,Nothing}, title::String;
                             dates::Union{AbstractVector,Nothing}=nothing) where {T}
    Tn = size(m.H, 3)
    t = at === nothing ? Tn : at
    (1 <= t <= Tn) || throw(ArgumentError("at=$t out of range 1:$Tn"))
    dlabels = _slice_plot_dates(dates, Tn; stored_dates=m.dates, tail=true)
    t_str = (dlabels !== nothing && 1 <= t <= length(dlabels)) ? "$(dlabels[t]) (t=$t)" : "t=$t"
    n = m.n
    labels = ["series $i" for i in 1:n]
    Ht = m.H[:, :, t]
    vmax = maximum(abs, Ht)
    vmax = vmax > 0 ? vmax : one(T)

    rows = Vector{Pair{String,String}}[]
    for i in 1:n, j in 1:n
        push!(rows, [
            "x" => _json(labels[j]),
            "y" => _json(labels[i]),
            "v" => _json(Ht[i, j]),
        ])
    end
    data_json = _json_array_of_objects(rows)
    row_labels_json = _json(labels)
    col_labels_json = _json(labels)
    id = _next_plot_id("mgarch_cov")
    # Conditional covariance Hₜ has signed off-diagonals → diverging scale, symmetric
    # ±|max| domain so 0 maps to the neutral center (plotrule Heatmaps; PLT-15).
    js = _render_heatmap_js(id, data_json, row_labels_json, col_labels_json;
                            xlabel="series", ylabel="series", scale=:diverging,
                            color_domain=[-Float64(vmax), Float64(vmax)])
    isempty(title) && (title = "Conditional Covariance Hₜ at $(t_str) ($(uppercase(string(m.kind))))")
    _make_plot([_PanelSpec(id, "Covariance Hₜ ($(t_str))", js)]; title=title)
end
