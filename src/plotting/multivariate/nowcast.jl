# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for nowcasting types: NowcastResult, NowcastNews.
"""

# =============================================================================
# NowcastResult — view dispatch
# =============================================================================

"""
    plot_result(nr::NowcastResult; view=:overview, ncols=0, title="", save_path=nothing, ...)

Plot nowcast result with multiple view options.

# Views
- `:overview` (default) — smoothed data for target variable with nowcast/forecast extension, plus DFM factor panels
- `:heatmap` — z-score heatmap of all variables over recent periods
- `:contributions` — stacked bar chart of factor/block contributions to nowcast (DFM only)

# Keyword Arguments
- `view::Symbol=:overview` — plot view
- `ncols::Int=0` — number of columns in panel grid (0 = auto)
- `title::String=""` — figure title (auto-generated if empty)
- `save_path::Union{AbstractString,Nothing}=nothing` — save HTML to file
- `groups::Union{Vector{Int},Nothing}=nothing` — group assignment per factor (heatmap/contributions)
- `group_names::Union{Vector{String},Nothing}=nothing` — labels for groups (heatmap row prefixes; contributions legend)
- `var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing` — labels for variables (`:overview` panels and heatmap)
- `dates::Union{AbstractVector,Nothing}=nothing` — calendar/vintage labels for the heatmap columns (length ≥ T_obs)
- `horizon::Int=18` — number of recent periods to show (heatmap)
"""
function plot_result(nr::NowcastResult{T};
                     view::Symbol=:overview,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     groups::Union{Vector{Int},Nothing}=nothing,
                     group_names::Union{Vector{String},Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     horizon::Int=18) where {T}
    eff_dates = dates !== nothing ? _coerce_date_labels(dates) : nr.dates
    stored_vn = hasproperty(nr.model, :varnames) ? nr.model.varnames : nothing
    vnames = var_labels !== nothing ? String.(var_labels) : stored_vn
    if view == :overview
        p = _plot_nowcast_default(nr; ncols=ncols, title=title,
                                  variable_names=vnames,
                                  dates=eff_dates, shade=shade)
    elseif view == :heatmap
        p = _plot_nowcast_heatmap(nr; title=title, groups=groups,
                                  group_names=group_names,
                                  variable_names=vnames,
                                  dates=eff_dates,
                                  n_periods=horizon)
    elseif view == :contributions
        p = _plot_nowcast_contributions(nr; title=title, ncols=ncols,
                                        groups=groups, group_names=group_names)
    else
        throw(ArgumentError("Unknown view: $view. Expected :overview, :heatmap, or :contributions"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Default View
# =============================================================================

function _plot_nowcast_default(nr::NowcastResult{T}; ncols::Int=0, title::String="",
                               variable_names::Union{Vector{String},Nothing}=nothing,
                               dates::Union{AbstractVector,Nothing}=nothing,
                               shade::Union{AbstractVector,Nothing}=nothing) where {T}
    T_obs, n_vars = size(nr.X_sm)
    n_show = min(n_vars, 6)
    # Resolve display labels (#595)
    vlab(i) = (variable_names !== nothing && 1 <= i <= length(variable_names)) ?
              variable_names[i] : "Variable $i"

    eff_dates = _slice_plot_dates(dates, T_obs; tail=false)
    xs_hist = collect(1:T_obs)
    x_ticks_hist = eff_dates === nothing ? "null" : _x_ticks_json(xs_hist, eff_dates)
    regions_hist = _resolve_shade_regions(shade, xs_hist, eff_dates)
    xlabel = eff_dates === nothing ? "Period" : "Date"

    # Target panel extends to T_obs + 2 with nowcast & forecast
    xs_tgt = collect(1:(T_obs + 2))
    dlabels_tgt = eff_dates === nothing ? nothing : vcat(eff_dates, _extrapolate_forecast_dates(eff_dates, 2))
    x_ticks_tgt = dlabels_tgt === nothing ? "null" : _x_ticks_json(xs_tgt, dlabels_tgt)
    regions_tgt = _resolve_shade_regions(shade, xs_tgt, dlabels_tgt)

    panels = _PanelSpec[]

    # Target variable panel with nowcast/forecast extension
    ti = nr.target_index
    id = _next_plot_id("nc_target")
    ptitle = "Target ($(vlab(ti))) — Nowcast: $(round(nr.nowcast, digits=3)), Forecast: $(round(nr.forecast, digits=3))"

    rows = Vector{Pair{String,String}}[]
    for t in 1:T_obs
        push!(rows, [
            "x" => _json(t),
            "v1" => _json(nr.X_sm[t, ti]),
            "v2" => _json(t == T_obs ? nr.X_sm[t, ti] : NaN)
        ])
    end
    # Extend with nowcast (T+1) and forecast (T+2) as separate series
    push!(rows, [
        "x" => _json(T_obs + 1),
        "v1" => "null",
        "v2" => _json(nr.nowcast)
    ])
    push!(rows, [
        "x" => _json(T_obs + 2),
        "v1" => "null",
        "v2" => _json(nr.forecast)
    ])
    data_json = _json_array_of_objects(rows)
    s_json = _series_json(["Smoothed", "Nowcast/Forecast"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["v1", "v2"])
    js = _render_line_js(id, data_json, s_json;
                         regions_json=regions_tgt, x_ticks_json=x_ticks_tgt,
                         integer_x=(eff_dates === nothing),
                         xlabel=xlabel, ylabel="Value")
    push!(panels, _PanelSpec(id, ptitle, js))

    # Additional variable panels
    other_vars = setdiff(1:min(n_vars, n_show + 1), [ti])
    for vi in other_vars[1:min(length(other_vars), n_show - 1)]
        id_v = _next_plot_id("nc_var")

        rows_v = Vector{Pair{String,String}}[]
        for t in 1:T_obs
            push!(rows_v, [
                "x" => _json(t),
                "v1" => _json(nr.X_sm[t, vi])
            ])
        end
        data_v = _json_array_of_objects(rows_v)
        s_v = _series_json(["Smoothed $(vlab(vi))"], [_PLOT_SERIES[mod1(vi, length(_PLOT_SERIES))]];
                           keys=["v1"])
        js_v = _render_line_js(id_v, data_v, s_v;
                               regions_json=regions_hist, x_ticks_json=x_ticks_hist,
                               integer_x=(eff_dates === nothing),
                               xlabel=xlabel, ylabel="")
        push!(panels, _PanelSpec(id_v, vlab(vi), js_v))
    end

    # DFM factor panels
    if nr.model isa NowcastDFM
        model = nr.model::NowcastDFM{T}
        r = model.r
        n_blocks = size(model.blocks, 2)
        n_factors = r * n_blocks
        n_factor_cols = size(model.F, 2)  # r*p columns
        for fi in 1:min(n_factors, n_factor_cols)
            id_f = _next_plot_id("nc_factor")
            rows_f = Vector{Pair{String,String}}[]
            for t in 1:T_obs
                push!(rows_f, [
                    "x" => _json(t),
                    "v1" => _json(model.F[t, fi])
                ])
            end
            data_f = _json_array_of_objects(rows_f)
            s_f = _series_json(["Factor $fi"], [_PLOT_SERIES[mod1(fi + 2, length(_PLOT_SERIES))]];
                               keys=["v1"])
            js_f = _render_line_js(id_f, data_f, s_f;
                                   regions_json=regions_hist, x_ticks_json=x_ticks_hist,
                                   integer_x=(eff_dates === nothing),
                                   xlabel=xlabel, ylabel="")
            push!(panels, _PanelSpec(id_f, "Factor $fi", js_f))
        end
    end

    if isempty(title)
        title = "Nowcast Result ($(nr.method))"
    end

    _make_plot(panels; title=title, ncols=ncols)
end

# =============================================================================
# Heatmap View
# =============================================================================

function _plot_nowcast_heatmap(nr::NowcastResult{T};
                               title::String="",
                               groups::Union{Vector{Int},Nothing}=nothing,
                               group_names::Union{Vector{String},Nothing}=nothing,
                               variable_names::Union{Vector{String},Nothing}=nothing,
                               dates::Union{AbstractVector,Nothing}=nothing,
                               n_periods::Int=18) where {T}
    data = nr.model.data
    T_obs, n_vars = size(data)

    # Variable labels
    vnames = if variable_names !== nothing
        variable_names
    else
        ["Var $i" for i in 1:n_vars]
    end

    # Row label for a variable: group-prefixed when a group assignment is supplied
    # (wires the previously-dead `group_names` kwarg into the heatmap, plotrule C4).
    _row_label = function(vi)
        if groups !== nothing
            g = groups[vi]
            gname = (group_names !== nothing && g <= length(group_names)) ? group_names[g] : "Group $g"
            return "$(gname): $(vnames[vi])"
        else
            return vnames[vi]
        end
    end

    # Compute z-scores per column (using non-NaN values)
    z_data = similar(data)
    for j in 1:n_vars
        col = data[:, j]
        valid = filter(!isnan, col)
        mu = isempty(valid) ? zero(T) : mean(valid)
        sigma = isempty(valid) ? one(T) : std(valid)
        sigma = sigma < T(1e-10) ? one(T) : sigma
        for t in 1:T_obs
            z_data[t, j] = isnan(data[t, j]) ? T(NaN) : (data[t, j] - mu) / sigma
        end
    end

    # Select last n_periods
    t_start = max(1, T_obs - n_periods + 1)
    t_end = T_obs
    # Column labels: calendar dates when supplied (length ≥ T_obs), else integer period.
    use_dates = dates !== nothing && length(dates) >= T_obs
    _col_label = t -> use_dates ? dates[t] : string(t)
    col_labels = [_col_label(t) for t in t_start:t_end]

    # Row ordering: by groups if provided, otherwise 1:n_vars
    if groups !== nothing
        row_order = sortperm(groups)
    else
        row_order = collect(1:n_vars)
    end
    row_labels = String[_row_label(vi) for vi in row_order]

    # Build heatmap data: {x: col_label, y: row_label, v: z_score or null}
    hm_rows = Vector{Pair{String,String}}[]
    for vi in row_order
        for t in t_start:t_end
            val = z_data[t, vi]
            push!(hm_rows, [
                "x" => _json(_col_label(t)),
                "y" => _json(_row_label(vi)),
                "v" => isnan(val) ? "null" : _json(val)
            ])
        end
    end
    data_json = _json_array_of_objects(hm_rows)
    row_labels_json = _json(row_labels)
    col_labels_json = _json(col_labels)

    id = _next_plot_id("nc_heatmap")
    if isempty(title)
        title = "Nowcast Data Availability & Z-Scores ($(nr.method))"
    end

    # Signed z-scores → diverging scale, explicit symmetric ±3 domain (standard
    # z-score cut; plotrule Heatmaps rule 3, PLT-15). tip_label kills the "Period" noun.
    js = _render_heatmap_js(id, data_json, row_labels_json, col_labels_json;
                            xlabel=use_dates ? "Date" : "Period", ylabel="",
                            scale=:diverging, color_domain=[-3.0, 3.0])

    _make_plot([_PanelSpec(id, "Z-Score Heatmap (values are z-scores, clipped ±3)", js)]; title=title)
end

# =============================================================================
# Contributions View
# =============================================================================

function _plot_nowcast_contributions(nr::NowcastResult{T};
                                     title::String="",
                                     ncols::Int=0,
                                     groups::Union{Vector{Int},Nothing}=nothing,
                                     group_names::Union{Vector{String},Nothing}=nothing) where {T}
    if !(nr.model isa NowcastDFM)
        throw(ArgumentError("Contributions view requires a DFM nowcast model, got $(typeof(nr.model))"))
    end

    model = nr.model::NowcastDFM{T}
    r = model.r
    n_blocks = size(model.blocks, 2)
    n_f = min(size(model.F, 2), r * n_blocks)
    state_dim = size(model.A, 1)
    T_obs = size(model.X_sm, 1)
    ti = nr.target_index
    p_eff = model.nQ > 0 ? max(model.p, 5) : model.p
    factor_block_end = min(n_f * p_eff, state_dim)

    # Reconstruct full companion state (including Mariano–Murasawa lags k=0..4
    # for quarterly series), aligned to quarter-end to match `nowcast(::NowcastDFM)`.
    rem = mod(T_obs, 3)
    steps_to_qend = (ti > model.nM && rem != 0) ? (3 - rem) : 0
    x_last = zeros(T, state_dim)
    if size(model.data) == size(model.X_sm) && T_obs >= 1
        y_t = ((model.data .- model.Mx') ./ model.Wx')'
        x_sm, _, _, _ = _kalman_smoother_missing(y_t, model.A, model.C, model.Q,
                                                  model.R, model.Z_0, model.V_0)
        x_last .= @view x_sm[:, T_obs]
    else
        n_f_cols = min(size(model.F, 2), n_f)
        for k in 0:min(p_eff - 1, size(model.F, 1) - 1)
            base = k * n_f
            base + n_f_cols <= state_dim || break
            x_last[(base + 1):(base + n_f_cols)] = @view model.F[end - k, 1:n_f_cols]
        end
    end
    current_state = copy(x_last)
    for _ in 1:steps_to_qend
        current_state = model.A * current_state
    end
    forecast_state = copy(current_state)
    for _ in 1:3
        forecast_state = model.A * forecast_state
    end

    # Group assignment: use blocks if groups not provided
    n_contrib = min(n_f, state_dim)
    if groups !== nothing
        group_ids = groups
    else
        group_ids = [div(fi - 1, r) + 1 for fi in 1:n_contrib]
    end
    n_groups = maximum(group_ids)

    if group_names !== nothing
        gnames = group_names
    else
        gnames = ["Block $i" for i in 1:n_groups]
    end

    # Accumulate across ALL active factor lags k = 0..(p_eff - 1) so quarterly
    # Mariano–Murasawa [1, 2, 3, 2, 1]/3 loadings include all 5 lags.
    nowcast_contribs = zeros(T, n_groups)
    forecast_contribs = zeros(T, n_groups)
    scale_ti = model.Wx[ti]
    for k in 0:(p_eff - 1)
        base = k * n_f
        for fi in 1:n_contrib
            s_idx = base + fi
            s_idx <= factor_block_end || continue
            c_val = model.C[ti, s_idx]
            c_val == zero(T) && continue
            g = group_ids[fi]
            nowcast_contribs[g] += c_val * current_state[s_idx] * scale_ti
            forecast_contribs[g] += c_val * forecast_state[s_idx] * scale_ti
        end
    end

    # Mean bar
    mean_val = model.Mx[ti]

    # Build bar data: 3 bars (Mean, Nowcast, Forecast) x n_groups stacked
    bar_labels = ["Mean", "Nowcast", "Forecast"]

    rows = Vector{Pair{String,String}}[]

    # Mean bar: all contribution in group 1
    row_mean = Pair{String,String}["x" => _json("Mean")]
    for g in 1:n_groups
        push!(row_mean, "g$g" => _json(g == 1 ? mean_val : zero(T)))
    end
    push!(rows, row_mean)

    # Nowcast bar
    row_now = Pair{String,String}["x" => _json("Nowcast")]
    for g in 1:n_groups
        push!(row_now, "g$g" => _json(nowcast_contribs[g]))
    end
    push!(rows, row_now)

    # Forecast bar
    row_fc = Pair{String,String}["x" => _json("Forecast")]
    for g in 1:n_groups
        push!(row_fc, "g$g" => _json(forecast_contribs[g]))
    end
    push!(rows, row_fc)

    data_json = _json_array_of_objects(rows)

    names = String[]
    colors = String[]
    keys_arr = String[]
    for g in 1:n_groups
        push!(names, g <= length(gnames) ? gnames[g] : "Block $g")
        push!(colors, _PLOT_SERIES[mod1(g, length(_PLOT_SERIES))])
        push!(keys_arr, "g$g")
    end
    s_json = _series_json(names, colors; keys=keys_arr)

    id = _next_plot_id("nc_contrib")
    if isempty(title)
        title = "Nowcast Contribution Decomposition ($(nr.method))"
    end

    js = _render_bar_js(id, data_json, s_json; mode="stacked",
                        xlabel="", ylabel="Contribution")

    _make_plot([_PanelSpec(id, "Factor Contributions", js)]; title=title, ncols=ncols)
end

# =============================================================================
# NowcastNews
# =============================================================================

"""
    plot_result(nn::NowcastNews; view=:releases, title="", save_path=nothing)

Plot nowcast news decomposition.

# Views
- `:releases` — horizontal bar chart of per-release impact (default)
- `:groups` — stacked bar chart of group impacts
- `:individual` — horizontal bar chart sorted by absolute impact
"""
function plot_result(nn::NowcastNews{T};
                     view::Symbol=:releases,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view == :releases
        p = _plot_news_releases(nn; title=title)
    elseif view == :groups
        p = _plot_news_groups(nn; title=title)
    elseif view == :individual
        p = _plot_news_individual(nn; title=title)
    else
        throw(ArgumentError("Unknown view: $view. Expected :releases, :groups, or :individual"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _news_title(nn::NowcastNews{T}, prefix::String) where {T}
    delta = nn.new_nowcast - nn.old_nowcast
    isempty(prefix) ? "Nowcast News: $(round(nn.old_nowcast, digits=3)) → $(round(nn.new_nowcast, digits=3)) (Δ = $(round(delta, digits=3)))" : prefix
end

function _plot_news_releases(nn::NowcastNews{T}; title::String="") where {T}
    id = _next_plot_id("news")
    n_releases = length(nn.impact_news)

    rows = Vector{Pair{String,String}}[]
    for i in 1:n_releases
        label = i <= length(nn.variable_names) ? nn.variable_names[i] : "Release $i"
        push!(rows, [
            "x" => _json(label),
            "impact" => _json(nn.impact_news[i])
        ])
    end
    data_json = _json_array_of_objects(rows)
    s_json = _series_json(["News Impact"], [_PLOT_SERIES[1]]; keys=["impact"])

    js = _render_bar_js(id, data_json, s_json; mode="grouped", orientation="h",
                        xlabel="Impact", ylabel="")

    _make_plot([_PanelSpec(id, "Per-Release Impact", js)];
               title=_news_title(nn, title))
end

function _plot_news_groups(nn::NowcastNews{T}; title::String="") where {T}
    id = _next_plot_id("news_grp")
    n_groups = length(nn.group_impacts)

    bar_labels = String["News"]
    has_other = abs(nn.impact_revision) + abs(nn.impact_reestimation) > T(1e-10)
    if has_other
        push!(bar_labels, "Revision + Re-est.")
    end

    rows = Vector{Pair{String,String}}[]

    row_news = Pair{String,String}["x" => _json("News")]
    for g in 1:n_groups
        push!(row_news, "g$g" => _json(nn.group_impacts[g]))
    end
    push!(rows, row_news)

    if has_other
        row_other = Pair{String,String}["x" => _json("Revision + Re-est.")]
        for g in 1:n_groups
            push!(row_other, "g$g" => _json(g == 1 ? nn.impact_revision + nn.impact_reestimation : zero(T)))
        end
        push!(rows, row_other)
    end

    data_json = _json_array_of_objects(rows)

    names = String[]
    colors = String[]
    keys_arr = String[]
    for g in 1:n_groups
        push!(names, g <= length(nn.group_names) ? nn.group_names[g] : "Group $g")
        push!(colors, _PLOT_SERIES[mod1(g, length(_PLOT_SERIES))])
        push!(keys_arr, "g$g")
    end
    s_json = _series_json(names, colors; keys=keys_arr)

    js = _render_bar_js(id, data_json, s_json; mode="stacked",
                        xlabel="", ylabel="Impact")

    _make_plot([_PanelSpec(id, "News by Group", js)];
               title=_news_title(nn, title))
end

function _plot_news_individual(nn::NowcastNews{T}; title::String="") where {T}
    id = _next_plot_id("news_ind")
    n_releases = length(nn.impact_news)

    sorted_idx = sortperm(abs.(nn.impact_news), rev=true)

    rows = Vector{Pair{String,String}}[]
    for i in sorted_idx
        label = i <= length(nn.variable_names) ? nn.variable_names[i] : "Release $i"
        push!(rows, [
            "x" => _json(label),
            "impact" => _json(nn.impact_news[i])
        ])
    end
    data_json = _json_array_of_objects(rows)
    s_json = _series_json(["News Impact"], [_PLOT_SERIES[1]]; keys=["impact"])

    # sorted_idx is largest-|impact| first; the y-band runs top→bottom, so the
    # largest impact sits at the top of the horizontal chart.
    js = _render_bar_js(id, data_json, s_json; mode="grouped", orientation="h",
                        xlabel="Impact", ylabel="")

    _make_plot([_PanelSpec(id, "Individual Impacts (sorted)", js)];
               title=_news_title(nn, title))
end

# =============================================================================
# GDFMNowcastResult (GDFM-08 #900)
# =============================================================================

# Resolve a `vars` selector (nothing, single Int/String, or vector/range of Int/String)
# to 1-based column indices through `_resolve_var` (bounds-checked, plotrule C3).
function _gdfm_resolve_vars(vars, names::Vector{String})
    vars === nothing && return collect(1:length(names))
    if vars isa Integer
        return Int[_resolve_var(Int(vars), names)]
    elseif vars isa AbstractString
        return Int[_resolve_var(String(vars), names)]
    elseif vars isa AbstractVector
        isempty(vars) && throw(ArgumentError("vars must not be empty"))
        out = Int[]
        for v in vars
            vv = v isa Integer ? Int(v) : v isa AbstractString ? String(v) :
                throw(ArgumentError("vars entries must be Int or String, got $(typeof(v))"))
            push!(out, _resolve_var(vv, names))
        end
        return out
    else
        throw(ArgumentError("vars must be nothing, Int, String, or a vector/range of Int/String, got $(typeof(vars))"))
    end
end

"""
    plot_result(r::GDFMNowcastResult; vars=1:min(6, length(r.nowcast)),
                conf_level=DEFAULT_CI_MACRO, ncols=0, title="",
                save_path=nothing) -> PlotOutput

Plot Wiener–Kolmogorov GDFM ragged-edge nowcast/forecast/backcast paths alongside
the imputed panel series and `conf_level` (default `0.68`, `DEFAULT_CI_MACRO`) predictive
uncertainty bands (`nowcast ± z * se`) for selected series.

# Keyword Arguments
- `vars=1:min(6, length(r.nowcast))`: Indices or names of panel variables to display
- `conf_level::Real=DEFAULT_CI_MACRO`: Confidence level in `(0, 1)` for predictive bands (default `0.68`)
- `ncols::Int=0`: Grid column count (`0` = auto)
- `title::String=""`: Custom figure title (`""` = auto-generated)
- `save_path::Union{Nothing,AbstractString}=nothing`: Optional HTML output file path
"""
function plot_result(r::GDFMNowcastResult{T};
                     vars=1:min(6, length(r.nowcast)),
                     conf_level::Real=DEFAULT_CI_MACRO,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{Nothing,AbstractString}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    pct = _ci_pct(lv)
    T_r, N = size(r.panel_imputed)
    var_idxs = _gdfm_resolve_vars(vars, r.varnames)
    z_val = T(_conf_z(lv))
    x_nc = T_r + r.horizon
    eff_dates = _slice_plot_dates(dates, T_r; stored_dates=r.dates, tail=false)

    panels = _PanelSpec[]
    for vi in var_idxs
        id = _next_plot_id("gdfm_nc")
        nc = r.nowcast[vi]
        se = r.se[vi]
        lo = nc - z_val * se
        hi = nc + z_val * se

        local xs::Vector{Float64}
        local hist_vals::Vector{T}
        local nc_vals::Vector{T}
        local lo_vals::Vector{T}
        local hi_vals::Vector{T}

        if r.horizon > 0
            xs = vcat(Float64.(1:T_r), Float64(x_nc))
            hist_vals = vcat(r.panel_imputed[:, vi], T[T(NaN)])
            nc_vals = fill(T(NaN), T_r + 1)
            lo_vals = fill(T(NaN), T_r + 1)
            hi_vals = fill(T(NaN), T_r + 1)
            nc_vals[T_r] = r.panel_imputed[T_r, vi]
            lo_vals[T_r] = r.panel_imputed[T_r, vi]
            hi_vals[T_r] = r.panel_imputed[T_r, vi]
            nc_vals[end] = nc
            lo_vals[end] = lo
            hi_vals[end] = hi
        elseif T_r == 1 && x_nc == 1
            xs = Float64[0.5, 1.0, 1.5]
            hist_vals = T[T(NaN), r.panel_imputed[1, vi], T(NaN)]
            nc_vals = T[nc, nc, nc]
            lo_vals = T[lo, lo, lo]
            hi_vals = T[hi, hi, hi]
        elseif x_nc < 1
            xs = vcat(Float64(x_nc), Float64.(1:T_r))
            hist_vals = vcat(T[T(NaN)], r.panel_imputed[:, vi])
            nc_vals = fill(T(NaN), T_r + 1)
            lo_vals = fill(T(NaN), T_r + 1)
            hi_vals = fill(T(NaN), T_r + 1)
            nc_vals[1] = nc
            lo_vals[1] = lo
            hi_vals[1] = hi
            nc_vals[2] = r.panel_imputed[1, vi]
            lo_vals[2] = r.panel_imputed[1, vi]
            hi_vals[2] = r.panel_imputed[1, vi]
        else
            xs = Float64.(1:T_r)
            hist_vals = copy(r.panel_imputed[:, vi])
            nc_vals = fill(T(NaN), T_r)
            lo_vals = fill(T(NaN), T_r)
            hi_vals = fill(T(NaN), T_r)
            t_idx = Int(x_nc)
            t_nbr = t_idx > 1 ? t_idx - 1 : t_idx + 1
            nc_vals[t_idx] = nc
            lo_vals[t_idx] = lo
            hi_vals[t_idx] = hi
            nc_vals[t_nbr] = r.panel_imputed[t_nbr, vi]
            lo_vals[t_nbr] = r.panel_imputed[t_nbr, vi]
            hi_vals[t_nbr] = r.panel_imputed[t_nbr, vi]
        end

        data_json = _keyed_rows_json(xs, [
            "hist" => hist_vals,
            "nc" => nc_vals,
            "ci_lo" => lo_vals,
            "ci_hi" => hi_vals,
        ])
        s_json = _series_json(["Imputed panel", "Nowcast"],
                              [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                              keys=["hist", "nc"], dash=["", "6,3"])
        bands = "[{\"lo_key\":\"ci_lo\",\"hi_key\":\"ci_hi\",\"name\":\"$(pct)% CI\"," *
                "\"color\":$(_json(_PLOT_SERIES[2])),\"alpha\":$(_PLOT_CI_ALPHA)}]"
        refs = "[{\"value\":$(_json(x_nc)),\"axis\":\"x\"," *
               "\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]"
        x_ticks_json = "null"
        dlabels = nothing
        if eff_dates !== nothing
            dlabels = if r.horizon > 0
                vcat(eff_dates, _extrapolate_forecast_dates(eff_dates, r.horizon)[end:end])
            elseif x_nc < 1
                vcat([string(x_nc)], eff_dates)
            elseif T_r == 1 && x_nc == 1
                nothing
            else
                eff_dates
            end
            if dlabels !== nothing && length(dlabels) == length(xs)
                x_ticks_json = _x_ticks_json(xs, dlabels)
            end
        end
        regions_json = _resolve_shade_regions(shade, xs, dlabels)
        js = _render_line_js(id, data_json, s_json;
                             bands_json=bands, ref_lines_json=refs,
                             regions_json=regions_json, x_ticks_json=x_ticks_json,
                             integer_x=((T_r > 1 || r.horizon != 0) && x_ticks_json == "null"),
                             xlabel=(x_ticks_json == "null" ? "Period" : "Date"),
                             ylabel=r.varnames[vi])
        status = r.observed_mask[end, vi] ? "" : " [missing at T]"
        nc_str = isfinite(nc) ? _fmt(nc; digits=3) : "n/a"
        ci_str = (isfinite(nc) && isfinite(se)) ? " (±$(_fmt(z_val * se; digits=3)))" : ""
        ptitle = "$(r.varnames[vi])$(status): $(nc_str)$(ci_str)"
        push!(panels, _PanelSpec(id, ptitle, js))
    end

    if isempty(title)
        kind_str = r.horizon == 0 ? "Nowcast (h=0)" :
                   r.horizon > 0 ? "Forecast (h=$(r.horizon))" :
                   "Backcast (h=$(r.horizon))"
        title = "GDFM Ragged-Edge $(kind_str), n_lags=$(r.n_lags)"
    end
    p = _make_plot(panels; title=title, ncols=ncols,
                   note=_cap_note("variables", length(var_idxs), N, "vars"))
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# NowcastDFM / NowcastBVAR / NowcastBridge — convenience delegates via nowcast()
# =============================================================================

"""
    plot_result(model::NowcastDFM; view=:overview, target_var=nothing, ncols=0,
                title="", save_path=nothing, groups=nothing, group_names=nothing,
                var_labels=nothing, dates=nothing, shade=nothing, horizon=18)

Plot an estimated [`NowcastDFM`](@ref) by extracting its [`NowcastResult`](@ref) via
`nowcast` for optional column `target_var` (`nothing` uses the last column).
Supports `:overview`, `:heatmap`, and `:contributions` views.
"""
function plot_result(model::NowcastDFM{T};
                     view::Symbol=:overview,
                     target_var::Union{Integer,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     groups::Union{Vector{Int},Nothing}=nothing,
                     group_names::Union{Vector{String},Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     horizon::Int=18) where {T}
    tv = target_var === nothing ? nothing : Int(target_var)
    nr = nowcast(model; target_var=tv)
    return plot_result(nr; view=view, ncols=ncols, title=title, save_path=save_path,
                       groups=groups, group_names=group_names, var_labels=var_labels,
                       dates=dates, shade=shade, horizon=horizon)
end

"""
    plot_result(model::NowcastBVAR; view=:overview, target_var=nothing, ncols=0,
                title="", save_path=nothing, groups=nothing, group_names=nothing,
                var_labels=nothing, dates=nothing, shade=nothing, horizon=18)

Plot an estimated [`NowcastBVAR`](@ref) by extracting its [`NowcastResult`](@ref) via
`nowcast` for optional column `target_var` (`nothing` uses the last column).
Supports `:overview` and `:heatmap` views.
"""
function plot_result(model::NowcastBVAR{T};
                     view::Symbol=:overview,
                     target_var::Union{Integer,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     groups::Union{Vector{Int},Nothing}=nothing,
                     group_names::Union{Vector{String},Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     horizon::Int=18) where {T}
    tv = target_var === nothing ? nothing : Int(target_var)
    nr = nowcast(model; target_var=tv)
    return plot_result(nr; view=view, ncols=ncols, title=title, save_path=save_path,
                       groups=groups, group_names=group_names, var_labels=var_labels,
                       dates=dates, shade=shade, horizon=horizon)
end

"""
    plot_result(model::NowcastBridge; view=:overview, target_var=nothing, ncols=0,
                title="", save_path=nothing, groups=nothing, group_names=nothing,
                var_labels=nothing, dates=nothing, shade=nothing, horizon=18)

Plot an estimated [`NowcastBridge`](@ref) by extracting its [`NowcastResult`](@ref) via
`nowcast` for optional column `target_var` (`nothing` uses the last column).
Supports `:overview` and `:heatmap` views.
"""
function plot_result(model::NowcastBridge{T};
                     view::Symbol=:overview,
                     target_var::Union{Integer,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     groups::Union{Vector{Int},Nothing}=nothing,
                     group_names::Union{Vector{String},Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     horizon::Int=18) where {T}
    tv = target_var === nothing ? nothing : Int(target_var)
    nr = nowcast(model; target_var=tv)
    return plot_result(nr; view=view, ncols=ncols, title=title, save_path=save_path,
                       groups=groups, group_names=group_names, var_labels=var_labels,
                       dates=dates, shade=shade, horizon=horizon)
end
