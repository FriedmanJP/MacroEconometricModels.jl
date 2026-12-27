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

# =============================================================================
# MGARCHForecast & GARCHMIDASForecast
# =============================================================================

"""
    plot_result(fc::MGARCHForecast; view=:variances, dates=nothing, title="",
                save_path=nothing)

Plot a multi-horizon multivariate GARCH covariance forecast ([`MGARCHForecast`](@ref)):
- `:variances` (default) — diagonal conditional variance paths ``h_{ii,T+h}``.
- `:correlations` — pairwise implied conditional correlation paths ``\\rho_{ij,T+h}``.
"""
function plot_result(fc::MGARCHForecast{T};
                     view::Symbol=:variances,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:variances, :correlations) ||
        throw(ArgumentError("Unknown view :$view for MGARCHForecast; use :variances or :correlations"))
    n = fc.n
    H = size(fc.covariance, 3)
    dlabels = _slice_plot_dates(dates, H; stored_dates=fc.dates, tail=true)
    x_ticks = dlabels === nothing ? "null" : _x_ticks_json(collect(1:H), dlabels)
    xlab = dlabels === nothing ? "Horizon" : "Date"
    id = _next_plot_id("mgarch_fc")
    if view === :variances
        keys_s = ["v$i" for i in 1:n]
        names_s = ["h($i,$i)" for i in 1:n]
        rows = Vector{Pair{String,String}}[]
        for h_i in 1:H
            row = Pair{String,String}["x" => _json(h_i)]
            for i in 1:n
                push!(row, keys_s[i] => _json(fc.covariance[i, i, h_i]))
            end
            push!(rows, row)
        end
        s_json = _series_json(names_s, _colors_for(names_s); keys=keys_s)
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             x_ticks_json=x_ticks, integer_x=(dlabels === nothing),
                             xlabel=xlab, ylabel="Conditional variance")
        ftitle = isempty(title) ? "MGARCH Variance Forecast ($(uppercase(string(fc.kind))))" : title
        sub = "Diagonal conditional variances, n=$(n), h=$(fc.horizon)"
    else
        pairs = [(i, j) for i in 1:n for j in (i + 1):n]
        isempty(pairs) && throw(ArgumentError("MGARCHForecast correlation view requires n >= 2"))
        keys_s = ["r$(i)_$(j)" for (i, j) in pairs]
        names_s = ["ρ($i,$j)" for (i, j) in pairs]
        rows = Vector{Pair{String,String}}[]
        for h_i in 1:H
            row = Pair{String,String}["x" => _json(h_i)]
            for (k, (i, j)) in enumerate(pairs)
                denom = sqrt(max(Float64(fc.covariance[i, i, h_i]) * Float64(fc.covariance[j, j, h_i]), 0.0))
                val = denom > 0 ? Float64(fc.covariance[i, j, h_i]) / denom : NaN
                push!(row, keys_s[k] => _json(val))
            end
            push!(rows, row)
        end
        s_json = _series_json(names_s, _colors_for(names_s); keys=keys_s)
        refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             ref_lines_json=refs, x_ticks_json=x_ticks,
                             integer_x=(dlabels === nothing),
                             xlabel=xlab, ylabel="Conditional correlation")
        ftitle = isempty(title) ? "MGARCH Correlation Forecast ($(uppercase(string(fc.kind))))" : title
        sub = "Implied pairwise correlations, n=$(n), h=$(fc.horizon)"
    end
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(fc::GARCHMIDASForecast; dates=nothing, title="", save_path=nothing)

Plot a multi-horizon GARCH-MIDAS variance forecast ([`GARCHMIDASForecast`](@ref)):
panel 1 shows total conditional variance and its long-run MIDAS component `τ`;
panel 2 shows the short-run GARCH factor `g`.
"""
function plot_result(fc::GARCHMIDASForecast{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    H = length(fc.forecast)
    dlabels = _slice_plot_dates(dates, H; stored_dates=fc.dates, tail=true)
    x_ticks = dlabels === nothing ? "null" : _x_ticks_json(collect(1:H), dlabels)
    xlab = dlabels === nothing ? "Horizon" : "Date"

    id1 = _next_plot_id("gm_fc_tot")
    rows1 = [Pair{String,String}["x" => _json(h_i), "tot" => _json(fc.forecast[h_i]),
                                 "lr" => _json(fc.long_run[h_i])] for h_i in 1:H]
    s1 = _series_json(["Total σ²", "Long-run τ"], [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                      keys=["tot", "lr"], dash=["", "6,3"])
    js1 = _render_line_js(id1, _json_array_of_objects(rows1), s1;
                          x_ticks_json=x_ticks, integer_x=(dlabels === nothing),
                          xlabel=xlab, ylabel="Variance")
    p1 = _PanelSpec(id1, "Total & Long-Run Variance", js1)

    id2 = _next_plot_id("gm_fc_sr")
    rows2 = [Pair{String,String}["x" => _json(h_i), "sr" => _json(fc.short_run[h_i])] for h_i in 1:H]
    s2 = _series_json(["Short-run g"], [_PLOT_SERIES[3]]; keys=["sr"])
    refs2 = "[{\"value\":1,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js2 = _render_line_js(id2, _json_array_of_objects(rows2), s2;
                          ref_lines_json=refs2, x_ticks_json=x_ticks,
                          integer_x=(dlabels === nothing), xlabel=xlab, ylabel="Factor g")
    p2 = _PanelSpec(id2, "Short-Run Component g", js2)

    ftitle = isempty(title) ? "GARCH-MIDAS Variance Forecast (h=$(fc.horizon))" : title
    p = _make_plot([p1, p2]; title=ftitle, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# SignBiasTestResult & NyblomTestResult
# =============================================================================

"""
    plot_result(r::SignBiasTestResult; alpha=0.05, title="", save_path=nothing)

Plot Engle–Ng sign- and size-bias diagnostic p-values ([`SignBiasTestResult`](@ref))
against significance level `alpha` (default `0.05`).
"""
function plot_result(r::SignBiasTestResult{T};
                     alpha::Real=0.05, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    labels = ["Sign bias", "Neg. size", "Pos. size", "Joint"]
    pvs = Float64[r.sign_bias_p, r.neg_size_p, r.pos_size_p, r.joint_pvalue]
    _pvalue_bar_plot("signbias", labels, pvs, "Engle–Ng Sign-Bias Test",
        "Joint LM=$(_fmt(r.joint_statistic; digits=3)), df=$(r.dof)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::NyblomTestResult; title="", save_path=nothing)

Plot Nyblom parameter-stability statistics ([`NyblomTestResult`](@ref)) as grouped
horizontal bars comparing each individual parameter statistic against its 5% critical
value, plus the joint statistic against its 5% critical value.
"""
function plot_result(r::NyblomTestResult{T};
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    labels = vcat(r.param_names, ["Joint"])
    stats = vcat(Float64.(r.individual), [Float64(r.joint)])
    cvs = vcat(fill(Float64(r.cv_individual), length(r.individual)), [Float64(r.cv_joint)])
    id = _next_plot_id("nyblom")
    s_json = _series_json(["Statistic", "5% CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                          keys=["stat", "cv"])
    js = _render_bar_js(id, _grouped_stat_cv_json(labels, stats, cvs), s_json;
                        mode="grouped", orientation="h",
                        xlabel="Nyblom L statistic / 5% CV", ylabel="")
    nrej = count(i -> stats[i] > cvs[i], eachindex(stats))
    ftitle = isempty(title) ? "Nyblom Parameter-Stability Test" : title
    sub = "k=$(r.k) parameters, $(nrej)/$(length(stats)) exceed 5% CV"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
