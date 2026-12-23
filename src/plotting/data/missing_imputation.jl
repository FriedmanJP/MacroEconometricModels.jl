# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Interactive HTML and pure-Julia static SVG/PNG/PDF visualization dispatches for
[`MissingDiagnostic`](@ref) and [`ImputationResult`](@ref). No renderer is
defined here (plotrule A1); all panels route through the shared engine renderers
in `src/plotting/engine/render_charts.jl`.
"""

# =============================================================================
# Shared helpers for missingness & imputation plots
# =============================================================================

"""
    _unique_axis_labels(labels) -> Vector{String}

Ensure axis category labels are pairwise distinct so heatmap dictionary indexing
never overwrites duplicate row or column entries (e.g. repeated panel periods).
Unique inputs are returned unchanged.
"""
function _unique_axis_labels(labels::AbstractVector{<:AbstractString})::Vector{String}
    counts = Dict{String,Int}()
    out = Vector{String}(undef, length(labels))
    for i in eachindex(labels)
        base = String(labels[i])
        n = get(counts, base, 0) + 1
        counts[base] = n
        out[i] = n == 1 ? base : "$(base) (#$(n))"
    end
    return out
end

"""
    _missing_status_palette() -> Tuple{Vector{String},Vector{String},String}

CVD-safe, theme-adaptive palette mapped via `_PLOT_SERIES` and `_PLOT_ALERT`
(avoiding green/red anti-pairs): Observed (steel blue), Leading (slate),
Interior (alert crimson), Trailing (purple).
"""
function _missing_status_palette()
    names = String["Observed", "Leading", "Interior", "Trailing"]
    colors = String[_PLOT_SERIES[9], _PLOT_SERIES[16], _PLOT_ALERT, _PLOT_SERIES[4]]
    disc_rows = Vector{Pair{String,String}}[
        ["value" => _json(Float64(k - 1)), "label" => _json(names[k]), "color" => _json(colors[k])]
        for k in 1:4
    ]
    return (names, colors, _json_array_of_objects(disc_rows))
end

"""
    _panel_entity_row_blocks(md) -> Union{Nothing,Vector{Vector{Int}}}

Partition row indices of a panel [`MissingDiagnostic`](@ref) by entity prefix
(`"<entity>:"` in `md.row_labels`, matching longest entity names first so names
containing `:` resolve unambiguously). Returns `nothing` for non-panel
diagnostics or if any row label lacks a matching entity prefix.
"""
function _panel_entity_row_blocks(md::MissingDiagnostic)::Union{Nothing,Vector{Vector{Int}}}
    (isempty(md.entity_names) || length(md.row_labels) != md.n_obs) && return nothing
    n_ent = length(md.entity_names)
    prefixes = String[string(nm, ":") for nm in md.entity_names]
    order = sortperm(1:n_ent; by=g -> -ncodeunits(prefixes[g]))
    blocks = [Int[] for _ in 1:n_ent]
    for t in 1:md.n_obs
        rl = md.row_labels[t]
        matched = 0
        for g in order
            if startswith(rl, prefixes[g])
                matched = g
                break
            end
        end
        matched == 0 && return nothing
        push!(blocks[matched], t)
    end
    nonempty = Vector{Int}[b for b in blocks if !isempty(b)]
    return isempty(nonempty) ? nothing : nonempty
end

"""
    _classify_missing_status(mask, col_idxs, entity_blocks=nothing) -> Matrix{Int}

Classify each cell of `mask[:, col_idxs]` into `0` (Observed), `1` (Leading
pre-inception or all-missing column/entity block), `2` (Interior gap), or `3`
(Trailing ragged edge). When `entity_blocks` is supplied for panel diagnostics,
classification runs independently within each entity block so Panel 1 matches
`md.n_leading`, `md.n_interior`, and `md.n_trailing`.
"""
function _classify_missing_status(mask::BitMatrix, col_idxs::Vector{Int},
                                  entity_blocks::Union{Nothing,Vector{Vector{Int}}}=nothing)::Matrix{Int}
    n_obs = size(mask, 1)
    n_sel = length(col_idxs)
    status = zeros(Int, n_obs, n_sel)
    blocks = entity_blocks === nothing ? Vector{Int}[collect(1:n_obs)] : entity_blocks
    for (k, j) in enumerate(col_idxs)
        for brows in blocks
            nb = length(brows)
            first_pos = 0
            last_pos = 0
            for p in 1:nb
                if !mask[brows[p], j]
                    first_pos == 0 && (first_pos = p)
                    last_pos = p
                end
            end
            if first_pos == 0
                for p in 1:nb
                    status[brows[p], k] = 1
                end
            else
                for p in 1:(first_pos - 1)
                    mask[brows[p], j] && (status[brows[p], k] = 1)
                end
                for p in (first_pos + 1):(last_pos - 1)
                    mask[brows[p], j] && (status[brows[p], k] = 2)
                end
                for p in (last_pos + 1):nb
                    mask[brows[p], j] && (status[brows[p], k] = 3)
                end
            end
        end
    end
    return status
end

# Missing-status collapse priority when binning > max_rows rows into blocks:
# Interior (2) > Trailing (3) > Leading (1) > Observed (0), so gaps never vanish.
_missing_status_rank(code::Int) = code == 2 ? 3 : code == 3 ? 2 : code == 1 ? 1 : 0

"""
    _bin_missing_status(status, raw_labels, max_rows) -> (Matrix{Int}, Vector{String}, Bool)

Collapse rows into at most `max_rows` contiguous blocks while preserving any
missingness indicator inside each block (prioritizing Interior > Trailing >
Leading > Observed). Returns `(binned_status, unique_col_labels, was_binned)`.
"""
function _bin_missing_status(status::Matrix{Int}, raw_labels::Vector{String}, max_rows::Int)
    n_obs, n_sel = size(status)
    if n_obs <= max_rows
        return (status, _unique_axis_labels(raw_labels), false)
    end
    binned = zeros(Int, max_rows, n_sel)
    blabels = Vector{String}(undef, max_rows)
    for b in 1:max_rows
        r0 = floor(Int, (b - 1) * n_obs / max_rows) + 1
        r1 = max(r0, floor(Int, b * n_obs / max_rows))
        blabels[b] = raw_labels[r0]
        for k in 1:n_sel
            best = 0
            best_rank = 0
            for t in r0:r1
                code = status[t, k]
                rk = _missing_status_rank(code)
                if rk > best_rank
                    best = code
                    best_rank = rk
                    rk == 3 && break
                end
            end
            binned[b, k] = best
        end
    end
    return (binned, _unique_axis_labels(blabels), true)
end

"""
    _missing_share_bar_json(md, col_idxs, var_labels) -> String

Serialize per-variable `Leading`, `Interior`, and `Trailing` missing percentages
directly from `md.n_leading`, `md.n_interior`, and `md.n_trailing` for the
horizontal stacked bar panel of `plot_result(::MissingDiagnostic)`.
"""
function _missing_share_bar_json(md::MissingDiagnostic, col_idxs::Vector{Int},
                                 var_labels::Vector{String})::String
    denom = max(md.n_obs, 1)
    rows = Vector{Pair{String,String}}[]
    for (k, j) in enumerate(col_idxs)
        push!(rows, [
            "x" => _json(var_labels[k]),
            "leading" => _json(100.0 * md.n_leading[j] / denom),
            "interior" => _json(100.0 * md.n_interior[j] / denom),
            "trailing" => _json(100.0 * md.n_trailing[j] / denom),
        ])
    end
    return _json_array_of_objects(rows)
end

"""
    _imputation_panel_rows(pd, imputed_mask, col_idxs, group) -> (rows, g_label, g_total)

Resolve the displayed entity rows for `ImputationResult{PanelData}`: honors
explicit integer `group_id` or `String` `group_names`, or selects the entity
with the most imputed cells across `col_idxs` when `group === nothing`. Rows are
returned sorted by `pd.time_id`.
"""
function _imputation_panel_rows(pd::PanelData, imputed_mask::BitMatrix,
                                col_idxs::Vector{Int},
                                group::Union{Int,String,Nothing})
    ug = sort!(unique(pd.group_id))
    g_total = length(ug)
    g_names = length(pd.group_names) == g_total ? pd.group_names : String[string(g) for g in ug]
    pos = if group === nothing
        best_pos = 1
        best_count = -1
        for (pi, gid) in enumerate(ug)
            cnt = 0
            for r in 1:pd.T_obs
                pd.group_id[r] == gid || continue
                for vi in col_idxs
                    imputed_mask[r, vi] && (cnt += 1)
                end
            end
            if cnt > best_count
                best_count = cnt
                best_pos = pi
            end
        end
        best_pos
    elseif group isa Integer
        p = findfirst(==(Int(group)), ug)
        p === nothing && throw(ArgumentError(
            "Group id $group not found; available ids: $ug"))
        p
    else
        p = findfirst(==(group), g_names)
        p === nothing && throw(ArgumentError(
            "Group '$group' not found; available: $g_names"))
        p
    end
    gid = ug[pos]
    rows = findall(==(gid), pd.group_id)
    sort!(rows; by=r -> pd.time_id[r])
    return (rows, String(g_names[pos]), g_total)
end

"""
    _imputation_line_panel(id, xvals, x_ticks_json, xlabel, integer_x,
                           orig_col, data_col, mask_col, vname) -> (_RenderedJS, Int, Int)

Build a line panel comparing the original observed trajectory (`Observed`, solid)
against imputed values (`Imputed`, dashed) bridged to adjacent finite observed
anchor points so single-point and multi-point gaps connect visually.
"""
function _imputation_line_panel(id::String, xvals::AbstractVector,
                                x_ticks_json::String, xlabel::String,
                                integer_x::Bool,
                                orig_col::AbstractVector,
                                data_col::AbstractVector,
                                mask_col::AbstractVector{Bool},
                                vname::String)
    n_r = length(xvals)
    obs_vec = Vector{Float64}(undef, n_r)
    imp_vec = fill(NaN, n_r)
    n_imp = 0
    n_rem = 0
    for k in 1:n_r
        ov = Float64(orig_col[k])
        dv = Float64(data_col[k])
        obs_vec[k] = isfinite(ov) ? ov : NaN
        if mask_col[k]
            if isfinite(dv)
                imp_vec[k] = dv
                n_imp += 1
            else
                n_rem += 1
            end
        elseif !isfinite(dv)
            n_rem += 1
        end
    end
    for k in 1:n_r
        if mask_col[k] && isfinite(imp_vec[k])
            if k > 1 && !mask_col[k - 1] && isfinite(obs_vec[k - 1])
                imp_vec[k - 1] = obs_vec[k - 1]
            end
            if k < n_r && !mask_col[k + 1] && isfinite(obs_vec[k + 1])
                imp_vec[k + 1] = obs_vec[k + 1]
            end
        end
    end
    if n_imp > 0
        data_json = _keyed_rows_json(xvals, Pair{String,AbstractVector}[
            "obs" => obs_vec, "imp" => imp_vec])
        s_json = _series_json(["Observed", "Imputed"],
                              [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                              keys=["obs", "imp"], dash=["", "4,3"])
    else
        data_json = _keyed_rows_json(xvals, Pair{String,AbstractVector}[
            "obs" => obs_vec])
        s_json = _series_json(["Observed"], [_PLOT_SERIES[1]];
                              keys=["obs"], dash=[""])
    end
    js = _render_line_js(id, data_json, s_json;
                         xlabel=xlabel, ylabel=vname,
                         x_ticks_json=x_ticks_json, integer_x=integer_x)
    return (js, n_imp, n_rem)
end

"""
    _imputation_scatter_panel(id, xvals, orig_col, data_col, mask_col, vname)
        -> (_RenderedJS, Int, Int)

Build an observation-index scatter panel for `CrossSectionData` imputation
results distinguishing observed points from imputed points. Non-finite remaining
entries are omitted from scatter marks (matching SVG rendering and avoiding
spurious `y = 0` circles in D3) while still counted in `n_rem`; all-missing
columns fall back cleanly to `aspect=:equal` finite bounds.
"""
function _imputation_scatter_panel(id::String, xvals::AbstractVector,
                                   orig_col::AbstractVector,
                                   data_col::AbstractVector,
                                   mask_col::AbstractVector{Bool},
                                   vname::String)
    n_r = length(xvals)
    rows = Vector{Pair{String,String}}[]
    n_imp = 0
    n_rem = 0
    for k in 1:n_r
        if mask_col[k]
            dv = Float64(data_col[k])
            if isfinite(dv)
                n_imp += 1
                push!(rows, ["x" => _json(xvals[k]), "y" => _json(dv), "group" => _json("Imputed")])
            else
                n_rem += 1
            end
        else
            ov = Float64(orig_col[k])
            dv = Float64(data_col[k])
            if isfinite(ov)
                push!(rows, ["x" => _json(xvals[k]), "y" => _json(ov), "group" => _json("Observed")])
            else
                isfinite(dv) || (n_rem += 1)
            end
        end
    end
    groups_json = n_imp > 0 ?
        _series_json(["Observed", "Imputed"], [_PLOT_SERIES[1], _PLOT_SERIES[2]]) :
        _series_json(["Observed"], [_PLOT_SERIES[1]])
    eff_aspect = isempty(rows) ? :equal : :auto
    js = _render_scatter_js(id, _json_array_of_objects(rows), groups_json;
                            integer_x=true, aspect=eff_aspect, frame=:open,
                            xlabel="Observation", ylabel=vname)
    return (js, n_imp, n_rem)
end

# =============================================================================
# MissingDiagnostic
# =============================================================================

"""
    plot_result(md::MissingDiagnostic; vars=nothing, max_rows=200, max_vars=40,
                ncols=0, title="", save_path=nothing) -> PlotOutput

Plot a diagnostic summary of dataset missingness returned by
[`diagnose_missing`](@ref):

1. **Missingness Pattern Matrix**: discrete heatmap classifying each cell as
   `Observed`, `Leading` (pre-inception or all-missing column), `Interior`
   (gap between observed values), or `Trailing` (ragged publication edge). When
   `md.n_obs > max_rows`, contiguous rows are block-collapsed while preserving
   missing indicators (`Interior > Trailing > Leading > Observed`) with a figure
   note.
2. **Missing Share by Variable (%)**: horizontal stacked bar chart decomposing
   each variable's missing percentage into `Leading`, `Interior`, and `Trailing`.
3. **Missing Share by Entity (%)**: added automatically when `md` comes from a
   [`PanelData`](@ref) container with populated `entity_names` and
   `entity_pct_missing` (capped at 30 entities sorted by descending missingness,
   with a visible note when truncated).

# Arguments
- `md::MissingDiagnostic{T}`: missing-data diagnostic produced by [`diagnose_missing`](@ref).

# Keyword Arguments
- `vars::Union{AbstractVector,Nothing}=nothing`: subset of variables selected by 1-based index, `Symbol`, or `String` (`nothing` selects all, subject to `max_vars`).
- `max_rows::Int=200`: maximum columns in the pattern matrix heatmap; larger samples are block-collapsed without dropping gaps.
- `max_vars::Int=40`: maximum variables displayed (prioritizing variables with the most missing entries when capped).
- `ncols::Int=0`: number of grid columns (`0` uses `1` column so wide matrices span full figure width).
- `title::AbstractString=""`: custom figure title (`""` generates a summary title with overall pattern and total missing percentage).
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path passed to [`save_plot`](@ref).

# Returns
- `PlotOutput`: self-contained interactive HTML document and pure-Julia static scene spec supporting [`render_svg`](@ref), [`render_png`](@ref), and [`render_pdf`](@ref).

# Throws
- `ArgumentError`: if `max_rows < 1`, `max_vars < 1`, `vars` is empty or contains invalid names/indices, or diagnostic matrix dimensions are inconsistent.

# See Also
[`diagnose_missing`](@ref), [`test_mcar`](@ref), [`impute_data`](@ref), [`plot_result`](@ref)
"""
function plot_result(md::MissingDiagnostic{T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     max_rows::Int=200,
                     max_vars::Int=40,
                     ncols::Int=0,
                     title::AbstractString="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    max_rows >= 1 || throw(ArgumentError("max_rows must be >= 1, got $max_rows"))
    max_vars >= 1 || throw(ArgumentError("max_vars must be >= 1, got $max_vars"))
    md.n_obs >= 1 && md.n_vars >= 1 || throw(ArgumentError(
        "MissingDiagnostic must contain at least one observation and variable"))
    size(md.missing_mask) == (md.n_obs, md.n_vars) || throw(ArgumentError(
        "missing_mask size $(size(md.missing_mask)) does not match (n_obs, n_vars) = ($(md.n_obs), $(md.n_vars))"))
    length(md.varnames) == md.n_vars || throw(ArgumentError(
        "varnames length ($(length(md.varnames))) does not match n_vars ($(md.n_vars))"))
    (length(md.n_leading) == md.n_vars && length(md.n_interior) == md.n_vars &&
     length(md.n_trailing) == md.n_vars) || throw(ArgumentError(
        "n_leading/n_interior/n_trailing lengths must match n_vars ($(md.n_vars))"))

    idxs = _resolve_vars(vars, md.varnames)
    isempty(idxs) && throw(ArgumentError("vars must select at least one variable"))
    total_v = length(idxs)
    notes = String[]
    if total_v > max_vars
        ranked = sort(idxs; by=j -> (-md.n_total_missing[j], j))
        idxs = sort!(ranked[1:max_vars])
        push!(notes, "Showing $(max_vars) of $(total_v) variables (select with vars= or raise with max_vars=).")
    end
    shown_v = length(idxs)
    uniq_vnames = _unique_axis_labels(String[md.varnames[j] for j in idxs])

    raw_rlabels = length(md.row_labels) == md.n_obs ?
        String[String(l) for l in md.row_labels] :
        String[string(t) for t in 1:md.n_obs]

    entity_blocks = _panel_entity_row_blocks(md)
    status_full = _classify_missing_status(md.missing_mask, idxs, entity_blocks)
    status_bin, uniq_clabels, was_binned = _bin_missing_status(status_full, raw_rlabels, max_rows)
    if was_binned
        push!(notes, "Missingness matrix binned into $(max_rows) contiguous blocks from $(md.n_obs) rows (raise with max_rows=).")
    end

    _, pal_colors, disc_json = _missing_status_palette()
    xlab1 = was_binned ? "Observation Block" : "Observation"
    id1 = _next_plot_id("miss_pat")
    hm_json = _matrix_heat_json(Float64.(transpose(status_bin)), uniq_vnames, uniq_clabels)
    js1 = _render_heatmap_js(id1, hm_json, _json(uniq_vnames), _json(uniq_clabels);
                             xlabel=xlab1, ylabel="Variable", tip_label=xlab1,
                             color_domain=Float64[0.0, 3.0], scale=:sequential,
                             discrete_json=disc_json)
    p1_title = _cap_title("Missingness Pattern Matrix", shown_v, total_v)
    panels = _PanelSpec[_PanelSpec(id1, p1_title, js1)]

    id2 = _next_plot_id("miss_var")
    bar_json = _missing_share_bar_json(md, idxs, uniq_vnames)
    bar_series = _series_json(["Leading", "Interior", "Trailing"],
                              [pal_colors[2], pal_colors[3], pal_colors[4]];
                              keys=["leading", "interior", "trailing"])
    js2 = _render_bar_js(id2, bar_json, bar_series;
                         mode="stacked", orientation="h", xlabel="Missing (%)")
    push!(panels, _PanelSpec(id2, "Missing Share by Variable (%)", js2))

    if !isempty(md.entity_names) && size(md.entity_pct_missing) == (length(md.entity_names), md.n_vars)
        n_ent = length(md.entity_names)
        ent_cap = 30
        ent_idxs = collect(1:n_ent)
        if n_ent > ent_cap
            ent_scores = Float64[
                sum(@view md.entity_pct_missing[e, idxs]) / shown_v for e in 1:n_ent
            ]
            ent_idxs = sortperm(ent_scores; rev=true)[1:ent_cap]
            push!(notes, "Showing $(ent_cap) of $(n_ent) entities.")
        end
        ent_labels = _unique_axis_labels(String[md.entity_names[e] for e in ent_idxs])
        ent_mat = Float64[Float64(md.entity_pct_missing[e, j]) for e in ent_idxs, j in idxs]
        id3 = _next_plot_id("miss_ent")
        ent_json = _matrix_heat_json(ent_mat, ent_labels, uniq_vnames)
        js3 = _render_heatmap_js(id3, ent_json, _json(ent_labels), _json(uniq_vnames);
                                 xlabel="Variable", ylabel="Entity", tip_label="Variable",
                                 color_domain=Float64[0.0, 100.0], scale=:sequential)
        push!(panels, _PanelSpec(id3, _cap_title("Missing Share by Entity (%)", length(ent_idxs), n_ent), js3))
    end

    tot_cells = max(md.n_obs * md.n_vars, 1)
    tot_miss = sum(md.n_total_missing; init=0)
    tot_pct = Printf.@sprintf("%.1f", 100.0 * tot_miss / tot_cells)
    fig_title = isempty(strip(title)) ?
        "Missing-Data Diagnostics ($(_humanize_plot_token(md.overall_pattern)), $(tot_pct)% missing)" :
        String(title)
    ncols_eff = ncols <= 0 ? 1 : ncols
    p = _make_plot(panels; title=fig_title, ncols=ncols_eff,
                   note=join(notes, " "), profile=:time_series)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# ImputationResult
# =============================================================================

"""
    plot_result(ir::ImputationResult; vars=nothing, group=nothing, max_vars=12,
                ncols=0, title="", save_path=nothing) -> PlotOutput

Plot observed data alongside imputed entries from [`impute_data`](@ref)`(d;
return_result=true)`:

- **`TimeSeriesData` / `PanelData`**: one line panel per variable drawing the
  original observed series (`Observed`, solid) and imputed segments (`Imputed`,
  dashed, bridged onto adjacent finite observed points) on calendar date labels
  when available. For multi-entity panels, `group` selects one entity (by
  integer `group_id` or `String` name); when omitted, the entity with the most
  imputed cells across `vars` is shown with a visible figure note.
- **`CrossSectionData`**: one observation-index scatter panel per variable
  distinguishing `Observed` and `Imputed` points; intentionally remaining
  missing values are omitted from scatter marks and counted in the panel title.

# Arguments
- `ir::ImputationResult{D,T}`: single-imputation result returned by [`impute_data`](@ref)`(...; return_result=true)`.

# Keyword Arguments
- `vars::Union{AbstractVector,Nothing}=nothing`: subset of variables selected by 1-based index, `Symbol`, or `String` (`nothing` selects all, subject to `max_vars`).
- `group::Union{Int,String,Nothing}=nothing`: entity selector for [`PanelData`](@ref) results; throws `ArgumentError` for non-panel containers.
- `max_vars::Int=12`: maximum variable panels drawn (emits a visible note when truncated).
- `ncols::Int=0`: number of grid columns (`0` uses automatic layout).
- `title::AbstractString=""`: custom figure title (`""` generates a summary title with imputation method and total imputed cell count).
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path passed to [`save_plot`](@ref).

# Returns
- `PlotOutput`: self-contained interactive HTML document and pure-Julia static scene spec supporting [`render_svg`](@ref), [`render_png`](@ref), and [`render_pdf`](@ref).

# Throws
- `ArgumentError`: if `max_vars < 1`, `vars` is empty or invalid, `group` is passed for a non-panel container or not found, or matrix dimensions in `ir` are inconsistent.

# See Also
[`impute_data`](@ref), [`diagnose_missing`](@ref), [`plot_result`](@ref)
"""
function plot_result(ir::ImputationResult{D,T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     group::Union{Int,String,Nothing}=nothing,
                     max_vars::Int=12,
                     ncols::Int=0,
                     title::AbstractString="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {D<:AbstractMacroData,T}
    max_vars >= 1 || throw(ArgumentError("max_vars must be >= 1, got $max_vars"))
    d = ir.data
    size(ir.original_data) == size(d.data) || throw(ArgumentError(
        "original_data size $(size(ir.original_data)) does not match data size $(size(d.data))"))
    size(ir.imputed_mask) == size(d.data) || throw(ArgumentError(
        "imputed_mask size $(size(ir.imputed_mask)) does not match data size $(size(d.data))"))
    if group !== nothing && !(d isa PanelData)
        throw(ArgumentError(
            "group= is only supported for ImputationResult wrapping PanelData, got $(nameof(typeof(d)))"))
    end

    idxs = _resolve_vars(vars, d.varnames)
    isempty(idxs) && throw(ArgumentError("vars must select at least one variable"))
    total_v = length(idxs)
    shown_v = min(total_v, max_vars)
    idxs = idxs[1:shown_v]

    notes = String[]
    cn = _cap_note("variables", shown_v, total_v, "vars")
    isempty(cn) || push!(notes, cn)

    panels = _PanelSpec[]
    if d isa TimeSeriesData
        rows = collect(1:d.T_obs)
        xvals = d.time_index
        dlabels = _date_axis_labels(d)
        xt_json = _x_ticks_json(xvals, dlabels)
        xlab = dlabels === nothing ? "Time" : "Date"
        int_x = (dlabels === nothing)
        for vi in idxs
            id = _next_plot_id("imp_ts")
            js, n_imp, n_rem = _imputation_line_panel(
                id, xvals, xt_json, xlab, int_x,
                @view(ir.original_data[rows, vi]),
                @view(d.data[rows, vi]),
                @view(ir.imputed_mask[rows, vi]),
                d.varnames[vi])
            ptitle = n_rem > 0 ?
                "$(d.varnames[vi]) ($(n_imp) imputed, $(n_rem) missing)" :
                "$(d.varnames[vi]) ($(n_imp) imputed)"
            push!(panels, _PanelSpec(id, ptitle, js))
        end
        profile = :time_series
    elseif d isa PanelData
        rows, g_label, g_total = _imputation_panel_rows(d, ir.imputed_mask, idxs, group)
        if g_total > 1
            push!(notes, "Showing group '$(g_label)' (1 of $(g_total); select with group=).")
        end
        xvals = d.time_id[rows]
        dlabels = d.time_labels === nothing ? nothing :
            String[_format_date(d.time_labels[r], d.frequency) for r in rows]
        xt_json = _x_ticks_json(xvals, dlabels)
        xlab = dlabels === nothing ? "Time" : "Date"
        int_x = (dlabels === nothing)
        for vi in idxs
            id = _next_plot_id("imp_pd")
            js, n_imp, n_rem = _imputation_line_panel(
                id, xvals, xt_json, xlab, int_x,
                @view(ir.original_data[rows, vi]),
                @view(d.data[rows, vi]),
                @view(ir.imputed_mask[rows, vi]),
                d.varnames[vi])
            ptitle = n_rem > 0 ?
                "$(d.varnames[vi]) [$(g_label)] ($(n_imp) imputed, $(n_rem) missing)" :
                "$(d.varnames[vi]) [$(g_label)] ($(n_imp) imputed)"
            push!(panels, _PanelSpec(id, ptitle, js))
        end
        profile = :time_series
    else
        # CrossSectionData
        xvals = d.obs_id
        for vi in idxs
            id = _next_plot_id("imp_cs")
            js, n_imp, n_rem = _imputation_scatter_panel(
                id, xvals,
                @view(ir.original_data[:, vi]),
                @view(d.data[:, vi]),
                @view(ir.imputed_mask[:, vi]),
                d.varnames[vi])
            ptitle = n_rem > 0 ?
                "$(d.varnames[vi]) ($(n_imp) imputed, $(n_rem) missing)" :
                "$(d.varnames[vi]) ($(n_imp) imputed)"
            push!(panels, _PanelSpec(id, ptitle, js))
        end
        profile = :cross_section
    end

    total_imp = sum(ir.n_imputed; init=0)
    fig_title = isempty(strip(title)) ?
        "Imputation Result ($(_humanize_plot_token(ir.method)), $(total_imp) imputed)" :
        String(title)
    p = _make_plot(panels; title=fig_title, ncols=ncols,
                   note=join(notes, " "), profile=profile)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
