# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# HA-DSGE dynamics (PLT-34, #496)
#
# Plot the *dynamic* heterogeneous-agent outputs that `HASteadyState` cannot show:
#   • distribution IRFs       — how the wealth histogram deviates from SS over time
#   • inequality IRFs         — Gini and wealth-percentile response paths
#   • Krusell-Smith PLM fit    — perceived-law-of-motion R² per aggregate
#   • Den Haan accuracy        — reference vs PLM-only aggregate simulation
#
# All statistics already live in `src/dsge/heterogeneous/analysis.jl`
# (`distribution_irf`, `inequality_irf`) and `krusell_smith.jl` (`test_den_haan`);
# this file is the view-route selection + assembly layer only (plotrule A5). No new
# return type is introduced — the plot dispatches directly on `HADSGESolution`,
# `KrusellSmithSolution`, and `DenHaanAccuracy`, reaching the grid geometry through
# `sol.steady_state.grid`.
# =============================================================================

# -----------------------------------------------------------------------------
# Lane-local converter (A5 — documented `_plot_*` helper directly above the method;
# lives here, NOT in the frozen helpers.jl).
# -----------------------------------------------------------------------------

"""
    _ha_bin_rows(mat, a_grid, max_bins) -> (labels::Vector{String}, binned::Matrix)

Aggregate the ROW dimension (asset nodes) of `mat` (`n_a × H`) into at most
`max_bins` contiguous bins by **summing** every node's value into its bin — no node
is ever dropped, so each bin's column totals equal the exact sum of the node values
in that bin (plotrule: distributions-over-a-grid must conserve mass, never
point-sample; Anti-Pattern #7). Bins use the same edge scheme as the static
`_plot_ha_distribution`. Each bin is labelled by the asset value at its right edge.
Returns the bin labels (ascending asset order) and the `nbins × H` binned matrix.
"""
function _ha_bin_rows(mat::AbstractMatrix, a_grid::AbstractVector, max_bins::Int)
    n_a, H = size(mat)
    nbins = min(n_a, max(1, max_bins))
    edges = round.(Int, range(0, n_a; length=nbins + 1))
    labels = String[]
    binned = Matrix{Float64}(undef, 0, H)
    for b in 1:nbins
        lo = edges[b] + 1
        hi = edges[b + 1]
        hi < lo && continue
        row = Float64[sum(@view mat[lo:hi, h]) for h in 1:H]
        binned = vcat(binned, reshape(row, 1, H))
        push!(labels, _fmt_grid_label(a_grid[hi]))
    end
    labels, binned
end

# =============================================================================
# HADSGESolution — distribution & inequality IRFs (view route)
# =============================================================================

"""
    plot_result(sol::HADSGESolution; view=:distribution_dynamics, horizon=40,
                shock=nothing, shock_size=1.0, n_bins=40, title="", save_path=nothing)

Plot the dynamic response of a linearized heterogeneous-agent DSGE solution to an
aggregate shock. Calls the existing analysis functions (`distribution_irf`,
`inequality_irf`) and assembles the result (plotrule A5).

# Views
- `:distribution_dynamics` (default, alias `:distribution`) — the wealth-histogram
  response marginalized over income states, drawn as an **asset × horizon heatmap**
  of deviations from steady state. Signed deviations ⇒ a diverging color scale
  centred at zero, with a color-scale legend (plotrule Heatmaps). The asset axis is
  bin-aggregated to at most `max_bins` bins so no grid node's mass is dropped.
- `:inequality` — two stacked panels: the Gini coefficient response (top) and the
  `p10…p90` wealth-percentile responses (bottom, a legended multi-line panel).

`method=:ssj` has no distribution basis, so both views re-raise the informative
"use method=:reiter" error that `distribution_irf` raises (plotrule C5). An unknown
`view` throws an `ArgumentError` listing the valid views.

# Keyword Arguments
- `horizon::Int=40` — number of periods to track after the shock.
- `shock::Union{Integer,AbstractString,Symbol,Nothing}=nothing` / `shock_size::Real=1.0` — which aggregate shock (`nothing` defaults to shock `1`) and its size.
- `n_bins::Int=40` — asset-axis bin cap for the distribution heatmap (C7-surfaced).
"""
function plot_result(sol::HADSGESolution{T};
                     view::Symbol=:distribution_dynamics,
                     horizon::Int=40,
                     shock::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                     shock_size::Real=1.0,
                     n_bins::Int=40, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    shock_sel = shock === nothing ? 1 : shock
    if view === :distribution_dynamics || view === :distribution
        p = _plot_ha_dist_dynamics(sol; horizon=horizon, shock=shock_sel,
                                   shock_size=shock_size, n_bins=n_bins, title=title)
    elseif view === :inequality
        p = _plot_ha_inequality(sol; horizon=horizon, shock=shock_sel,
                                shock_size=shock_size, title=title)
    else
        throw(ArgumentError("Unknown view: :$view. Use :distribution_dynamics " *
            "(alias :distribution) or :inequality."))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""Asset × horizon heatmap of distribution deviations (marginalized over income)."""
function _plot_ha_dist_dynamics(sol::HADSGESolution{T}; horizon::Int,
                                shock::Union{Integer,AbstractString,Symbol},
                                shock_size::Real, n_bins::Int, title::String) where {T}
    # `distribution_irf` itself re-raises for :ssj; guard here too so the view route
    # errors before building anything (plotrule C5, same message).
    sol.method === :ssj && throw(ArgumentError("distribution IRFs are unavailable for method=:ssj " *
        "(the Ho-Kalman realization has no distribution basis); use method=:reiter."))

    dirf = distribution_irf(sol, horizon; shock=shock, shock_size=shock_size)
    n_a, n_e, H = size(dirf)
    # Marginalize over income states → (n_a × H) signed deviations.
    marg = dropdims(sum(dirf; dims=2); dims=2)

    a_grid = sol.steady_state.grid.grids[1]
    labels_asc, binned = _ha_bin_rows(marg, a_grid, n_bins)     # (nbins × H)
    nbins = length(labels_asc)
    row_labels = reverse(labels_asc)                            # high asset at top
    col_labels = String[string(h - 1) for h in 1:H]             # horizon 0..H-1

    rows = Vector{Pair{String,String}}[]
    for b in 1:nbins, h in 1:H
        push!(rows, ["x" => _json(col_labels[h]), "y" => _json(labels_asc[b]),
                     "v" => _json(binned[b, h])])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("ha_distdyn")
    js = _render_heatmap_js(id, data_json, _json(row_labels), _json(col_labels);
                            xlabel="Horizon", ylabel="Assets", tip_label="Horizon",
                            scale=:diverging, midpoint=0)
    ptitle = _cap_title("Distribution response (deviation from SS)", nbins, n_a)
    p1 = _PanelSpec(id, ptitle, js)

    isempty(title) && (title = "Wealth Distribution Dynamics (shock $(shock), " *
        "$(_fmt(float(shock_size); digits=2))σ)")
    _make_plot([p1]; title=title, ncols=1)
end

"""Gini (top panel) + p10…p90 wealth-percentile (bottom panel) response paths."""
function _plot_ha_inequality(sol::HADSGESolution{T}; horizon::Int,
                             shock::Union{Integer,AbstractString,Symbol},
                             shock_size::Real, title::String) where {T}
    sol.method === :ssj && throw(ArgumentError("distribution IRFs are unavailable for method=:ssj " *
        "(the Ho-Kalman realization has no distribution basis); use method=:reiter."))

    ineq = inequality_irf(sol, horizon; shock=shock, shock_size=shock_size)
    H = length(ineq[:gini])
    xs = collect(0:(H - 1))                                     # IRF horizon starts at 0
    panels = _PanelSpec[]

    # Panel 1 — Gini response (single line, no legend).
    id1 = _next_plot_id("ha_gini")
    rows1 = Vector{Pair{String,String}}[]
    for h in 1:H
        push!(rows1, ["x" => _json(xs[h]), "gini" => _json(ineq[:gini][h])])
    end
    s1 = _series_json(["Gini"], [_PLOT_SERIES[1]]; keys=["gini"])
    js1 = _render_line_js(id1, _json_array_of_objects(rows1), s1;
                          integer_x=true, xlabel="Horizon", ylabel="Gini coefficient")
    push!(panels, _PanelSpec(id1, "Gini Coefficient Response", js1))

    # Panel 2 — p10..p90 percentile responses (legended multi-line).
    pkeys = [:p10, :p25, :p50, :p75, :p90]
    pnames = ["p10", "p25", "p50", "p75", "p90"]
    id2 = _next_plot_id("ha_pctl")
    rows2 = Vector{Pair{String,String}}[]
    for h in 1:H
        row = Pair{String,String}["x" => _json(xs[h])]
        for (j, k) in enumerate(pkeys)
            push!(row, "p$j" => _json(ineq[k][h]))
        end
        push!(rows2, row)
    end
    s2 = _series_json(pnames, _colors_for(pnames); keys=["p$j" for j in 1:length(pkeys)])
    js2 = _render_line_js(id2, _json_array_of_objects(rows2), s2;
                          integer_x=true, xlabel="Horizon", ylabel="Wealth percentile")
    push!(panels, _PanelSpec(id2, "Wealth Percentile Responses", js2))

    isempty(title) && (title = "Inequality Dynamics (shock $(shock), " *
        "$(_fmt(float(shock_size); digits=2))σ)")
    _make_plot(panels; title=title, ncols=1)
end

# =============================================================================
# KrusellSmithSolution — perceived-law-of-motion R² fit
# =============================================================================

"""
    plot_result(ks::KrusellSmithSolution; max_aggregates=20, title="", save_path=nothing)

Horizontal bar of the Krusell-Smith perceived-law-of-motion R² (0–1) per aggregate,
with the fitted PLM coefficients annotated in the panel title (plotrule form rule:
R² per *named* aggregate reads as horizontal named-entity bars). At most
`max_aggregates` aggregates are shown; any excess is surfaced in the panel title (C7).
"""
function plot_result(ks::KrusellSmithSolution{T};
                     max_aggregates::Int=20, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    aggs = sort(collect(keys(ks.r_squared)))
    n_total = length(aggs)
    shown = min(n_total, max(1, max_aggregates))
    aggs = aggs[1:shown]

    rows = Vector{Pair{String,String}}[]
    for a in aggs
        push!(rows, ["x" => _json(string(a)), "r2" => _json(ks.r_squared[a])])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("ks_plm")
    s_json = _series_json(["R²"], [_PLOT_SERIES[1]]; keys=["r2"])
    js = _render_bar_js(id, data_json, s_json; mode="grouped", orientation="h",
                        xlabel="R²", ylabel="Aggregate")

    # Coefficient annotation (rounded, plotrule C9) — visible in the panel title.
    coef_bits = String[]
    for a in aggs
        haskey(ks.plm_coefficients, a) || continue
        cs = join([_fmt(float(c); digits=3) for c in ks.plm_coefficients[a]], ", ")
        push!(coef_bits, "$(a): [$(cs)]")
    end
    ptitle = isempty(coef_bits) ? "PLM R² by aggregate" :
        "PLM R² by aggregate — " * join(coef_bits, "; ")
    ptitle = _cap_title(ptitle, shown, n_total)
    p1 = _PanelSpec(id, ptitle, js)

    isempty(title) && (title = "Krusell-Smith PLM Accuracy")
    p = _make_plot([p1]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# DenHaanAccuracy — reference vs PLM-only aggregate simulation
# =============================================================================

"""
    plot_result(dh::DenHaanAccuracy; max_points=2000, title="", save_path=nothing)

Overlay the Den Haan (2010) accuracy paths: the reference explicit cross-sectional
simulation of the aggregate against the PLM-only path iterated on its own forecasts.
The burn-in (`1:T_burn`) is dropped. The two lines are distinguished by **both**
color and dash (solid reference vs dashed PLM-only; plotrule Color). The maximum and
mean errors are rounded into the panel title (plotrule C9). Paths longer than
`max_points` are strided down (endpoints kept), surfaced in the panel title (C7).
"""
function plot_result(dh::DenHaanAccuracy{T};
                     max_points::Int=2000, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = min(length(dh.ref_path), length(dh.plm_path))
    start = (dh.T_burn > 0 && dh.T_burn < n) ? dh.T_burn + 1 : 1
    idx = collect(start:n)
    total = length(idx)
    stride = max(1, cld(total, max(1, max_points)))
    if stride > 1
        sel = collect(start:stride:n)
        (isempty(sel) || last(sel) != n) && push!(sel, n)
        idx = sel
    end

    rows = Vector{Pair{String,String}}[]
    for t in idx
        push!(rows, ["x" => _json(t), "ref" => _json(dh.ref_path[t]),
                     "plm" => _json(dh.plm_path[t])])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("den_haan")
    s_json = _series_json(["Reference", "PLM-only"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["ref", "plm"], dash=["", "6,3"])
    js = _render_line_js(id, data_json, s_json;
                         integer_x=true, xlabel="Period", ylabel=string(dh.aggregate))
    ptitle = "Den Haan: max err = $(_fmt(float(dh.dh_max); digits=3)), " *
             "mean = $(_fmt(float(dh.dh_mean); digits=3))"
    ptitle = _cap_title(ptitle, length(idx), total)
    p1 = _PanelSpec(id, ptitle, js)

    isempty(title) && (title = "Den Haan (2010) Accuracy — $(dh.aggregate)")
    p = _make_plot([p1]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# SSJImpulseResponse, HAGridDiagnostics & Transition Paths (#968 / PDES-06)
# =============================================================================

function _select_key_list(sel, all_keys::Vector{Symbol})
    sel === nothing && return all_keys
    str_keys = String[string(k) for k in all_keys]
    items = sel isa AbstractVector ? collect(sel) : Any[sel]
    out = Symbol[]
    for item in items
        if item isa Symbol
            idx = findfirst(==(item), all_keys)
            idx === nothing && throw(ArgumentError(
                "Unknown variable :$item. Valid choices: $(join(str_keys, ", "))"))
            push!(out, all_keys[idx])
        elseif item isa Integer
            1 <= item <= length(all_keys) || throw(ArgumentError(
                "Variable index $item out of bounds 1:$(length(all_keys))"))
            push!(out, all_keys[item])
        elseif item isa AbstractString
            idx = _resolve_var(String(item), str_keys)
            push!(out, all_keys[idx])
        else
            throw(ArgumentError("Unsupported variable selector $(typeof(item))"))
        end
    end
    return out
end

function _plot_transition_paths(prefix::String, entries::Vector{Tuple{Symbol,String,Vector{T},Float64}},
                                xs::AbstractVector; vars=nothing, integer_x::Bool=true,
                                xlabel::String="Horizon", ncols::Int=0,
                                default_title::String, subtitle::String="",
                                title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    all_keys = Symbol[e[1] for e in entries]
    sel_keys = _select_key_list(vars, all_keys)
    by_key = Dict(e[1] => e for e in entries)
    shown = min(length(sel_keys), 9)
    cap_note = _cap_note("variables", shown, length(sel_keys), "vars")

    panels = _PanelSpec[]
    for k in sel_keys[1:shown]
        _, lbl, vec_vals, ss_val = by_key[k]
        m = min(length(xs), length(vec_vals))
        has_ss = isfinite(ss_val)
        rows = Vector{Pair{String,String}}[]
        for i in 1:m
            push!(rows, Pair{String,String}["x" => _json(xs[i]), "v" => _json(vec_vals[i])])
        end
        s_json = _series_json([lbl], [_PLOT_SERIES[1]]; keys=["v"])
        refs = has_ss ?
            "[{\"value\":$(_json(ss_val)),\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]" :
            "[]"
        id = _next_plot_id(prefix)
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             ref_lines_json=refs, integer_x=integer_x,
                             xlabel=xlabel, ylabel="Level")
        push!(panels, _PanelSpec(id, lbl, js))
    end

    ftitle = isempty(title) ? default_title : title
    p = _make_plot(panels; title=ftitle, subtitle=subtitle, ncols=ncols, note=cap_note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(r::SSJImpulseResponse; var=nothing, vars=nothing,
                show_decomposition=false, ncols=0, title="", save_path=nothing)

Plot sequence-space Jacobian general-equilibrium impulse response paths
([`SSJImpulseResponse`](@ref)), with optional first- vs. second-order decomposition
overlay when `r.order >= 2`.

# Keyword Arguments
- `var=nothing`: single variable selector (name, symbol, or index).
- `vars=nothing`: vector of variable selectors to plot (capped at 9 panels).
- `show_decomposition::Bool=false`: when `true` and `r.order >= 2`, overlay first-order
  and second-order correction paths alongside the total response.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(r::SSJImpulseResponse{T}; var=nothing, vars=nothing,
                     show_decomposition::Bool=false, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    rem = sort(collect(setdiff(keys(r.paths), r.unknowns)); by=string)
    all_keys = vcat(Symbol[k for k in r.unknowns if haskey(r.paths, k)], rem)
    isempty(all_keys) && throw(ArgumentError("SSJImpulseResponse has no response paths to plot"))
    sel_keys = _select_key_list(var !== nothing ? var : vars, all_keys)
    shown = min(length(sel_keys), 9)
    cap_note = _cap_note("variables", shown, length(sel_keys), "vars")

    xs = collect(0:(r.T_horizon - 1))
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    panels = _PanelSpec[]
    for k in sel_keys[1:shown]
        pv = r.paths[k]
        m = min(length(xs), length(pv))
        decomp = show_decomposition && r.order >= 2 &&
                 haskey(r.first_order, k) && haskey(r.correction, k)
        rows = Vector{Pair{String,String}}[]
        for i in 1:m
            row = Pair{String,String}["x" => _json(xs[i]), "tot" => _json(pv[i])]
            if decomp
                push!(row, "fo" => _json(r.first_order[k][i]),
                           "co" => _json(r.correction[k][i]))
            end
            push!(rows, row)
        end
        s_json = if decomp
            _series_json(["Total", "1st Order", "2nd-Order Corr."],
                         _PLOT_SERIES[1:3]; keys=["tot", "fo", "co"],
                         dash=["", "5,3", "2,2"])
        else
            _series_json([string(k)], [_PLOT_SERIES[1]]; keys=["tot"])
        end
        id = _next_plot_id("ssj_irf")
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             ref_lines_json=refs, integer_x=true,
                             xlabel="Horizon", ylabel="Deviation")
        push!(panels, _PanelSpec(id, string(k), js))
    end

    ftitle = isempty(title) ? "SSJ General-Equilibrium Impulse Responses" : title
    sub = "Order $(r.order), horizon T = $(r.T_horizon)"
    p = _make_plot(panels; title=ftitle, subtitle=sub, ncols=ncols, note=cap_note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(d::HAGridDiagnostics; title="", save_path=nothing)

Plot heterogeneous-agent grid boundary mass, truncation flux, and market-clearing
residuals ([`HAGridDiagnostics`](@ref)) as a horizontal diagnostic bar chart.
"""
function plot_result(d::HAGridDiagnostics{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    cats = String["Ceiling mass", "Floor mass", "Trunc. flux up",
                  "Trunc. flux down", "|Clearing resid.|", "Rel. residual"]
    vals = Float64[d.ceiling_mass, d.floor_mass, d.truncation_flux_up,
                   d.truncation_flux_down, abs(d.clearing_residual), d.relative_residual]
    rows = Vector{Pair{String,String}}[
        Pair{String,String}["x" => _json(cats[i]), "v" => _json(vals[i])] for i in eachindex(cats)
    ]
    id = _next_plot_id("ha_grid")
    s_json = _series_json(["Diagnostic"], [_PLOT_SERIES[1]]; keys=["v"])
    js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                        mode="grouped", orientation="h", xlabel="Magnitude", ylabel="")
    ftitle = isempty(title) ? "HA Asset-Grid Diagnostics" : title
    sub = "Grid [$(_fmt(float(d.a_min); digits=2)), $(_fmt(float(d.a_max); digits=2))] " *
          "(n_a=$(d.n_a), n_e=$(d.n_e)) — $(d.adequate ? "ADEQUATE" : "INADEQUATE")"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(tr::KhanThomasTransition; vars=nothing, ncols=0, title="", save_path=nothing)

Plot aggregate perfect-foresight transition paths from a Khan–Thomas lumpy investment
economy ([`KhanThomasTransition`](@ref)) with dashed stationary-equilibrium levels.
"""
function plot_result(tr::KhanThomasTransition{T}; vars=nothing, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    ss = tr.ss
    entries = Tuple{Symbol,String,Vector{T},Float64}[
        (:Z, "TFP (Z)", tr.Z, 1.0),
        (:Y, "Output (Y)", tr.Y, Float64(ss.Y)),
        (:I, "Investment (I)", tr.I, Float64(ss.I)),
        (:K, "Capital (K)", tr.K, Float64(ss.K)),
        (:N, "Labor (N)", tr.N, Float64(ss.N)),
        (:C, "Consumption (C)", tr.C, Float64(ss.C)),
        (:w, "Wage (w)", tr.w, Float64(ss.w)),
    ]
    xs = collect(0:(length(tr.Y) - 1))
    sub = "Method: $(tr.method), $(tr.converged ? "converged" : "not converged")"
    return _plot_transition_paths("kt_tr", entries, xs; vars=vars, integer_x=true,
                                  ncols=ncols, default_title="Khan–Thomas Transition Paths",
                                  subtitle=sub, title=title, save_path=save_path)
end

"""
    plot_result(tr::IntermediaryTransition; vars=nothing, ncols=0, title="", save_path=nothing)

Plot perfect-foresight transition paths for the financial-intermediary HA model
([`IntermediaryTransition`](@ref)).
"""
function plot_result(tr::IntermediaryTransition{T}; vars=nothing, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    ss = tr.ss
    entries = Tuple{Symbol,String,Vector{T},Float64}[
        (:Z, "TFP (Z)", tr.Z, Float64(get(ss.aggregates, :Z, 1.0))),
        (:Y, "Output (Y)", tr.Y, Float64(get(ss.aggregates, :Y, NaN))),
        (:K, "Capital (K)", tr.K, Float64(get(ss.aggregates, :K, NaN))),
        (:L, "Loans / Assets (L)", tr.L, Float64(get(ss.aggregates, :L, NaN))),
        (:rk, "Capital Return (rᵏ)", tr.rk, Float64(get(ss.prices, :rk, get(ss.prices, :r_k, NaN)))),
    ]
    xs = collect(0:(length(tr.Y) - 1))
    sub = "Method: $(tr.method), $(tr.converged ? "converged" : "not converged")"
    return _plot_transition_paths("int_tr", entries, xs; vars=vars, integer_x=true,
                                  ncols=ncols, default_title="Intermediary HA Transition Paths",
                                  subtitle=sub, title=title, save_path=save_path)
end
