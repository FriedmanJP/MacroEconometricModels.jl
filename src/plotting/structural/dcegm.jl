# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# DCEGM plots (G-22, #656)
#
#   • DCEGMSolution  — discrete-continuous EGM (Iskhakov et al. 2017):
#                      :policy     consumption vs cash-on-hand, one series per
#                                  discrete option (period 1 / stationary)
#                      :threshold  upper-envelope kink counts vs period
#                                  (or vs option when only one period is stored)
#
# Lane-local converters below (A5); all rendering goes through the frozen render.jl.
# =============================================================================

# -----------------------------------------------------------------------------
# Lane-local converters (A5 — documented `_dcegm_*` helpers; NOT in helpers.jl).
# -----------------------------------------------------------------------------

"""
    _dcegm_option_names(sol) -> Vector{String}

Display names of the discrete options, taken from `sol.prob.options`.
"""
_dcegm_option_names(sol::DCEGMSolution) = String[string(opt) for opt in sol.prob.options]

"""
    _dcegm_union_M(sol, t, j) -> Vector

Sorted unique cash-on-hand knots of every option's endogenous grid in period `t`,
income state `j`. Envelope kinks are stored as `(M*, nextfloat(M*))` pairs and
survive `unique!` because the two values are not equal.
"""
function _dcegm_union_M(sol::DCEGMSolution{T}, t::Int, j::Int) where {T<:AbstractFloat}
    n_d = size(sol.M, 2)
    xs = T[]
    for d in 1:n_d
        Mv = sol.M[t, d, j]
        isempty(Mv) || append!(xs, Mv)
    end
    sort!(xs)
    unique!(xs)
    return xs
end

"""
    _dcegm_c_at(Mv, cv, m) -> T

Linear interpolation of consumption on one option's endogenous grid. Returns
`NaN` outside the stored support so the renderer can leave a gap (plotrule
Robustness: `NaN` → `null` → `.defined()`).
"""
function _dcegm_c_at(Mv::AbstractVector{T}, cv::AbstractVector{T}, m::T) where {T<:AbstractFloat}
    (isempty(Mv) || isempty(cv) || m < Mv[1] || m > Mv[end]) && return T(NaN)
    return _seg_interp(Mv, cv, m)
end

"""
    _dcegm_subsample_idx(xs, max_pts) -> Vector{Int}

Keep at most `max_pts` knots, always including endpoints and any adjacent
`nextfloat` pair (an envelope kink). Extra kink knots may push the returned
length slightly above `max_pts` so the consumption jump is never dropped
(plotrule C7 / no silent truncation of structure).
"""
function _dcegm_subsample_idx(xs::AbstractVector, max_pts::Int)
    n = length(xs)
    n == 0 && return Int[]
    max_pts = max(2, max_pts)
    keep = falses(n)
    keep[1] = keep[n] = true
    if n > max_pts
        step = max(1, div(n - 1, max_pts - 1))
        @inbounds for i in 1:step:n
            keep[i] = true
        end
    else
        fill!(keep, true)
    end
    @inbounds for i in 1:(n - 1)
        if xs[i + 1] == nextfloat(xs[i])
            keep[i] = keep[i + 1] = true
        end
    end
    return findall(keep)
end

"""
    _dcegm_kink_counts(sol) -> Matrix{Int}

Kink counts per `(period, option)`, summed over income states. Rows are stored
periods (`sol.n_periods`); columns are discrete options.
"""
function _dcegm_kink_counts(sol::DCEGMSolution)
    nT, n_d, _ = size(sol.n_kinks)
    counts = zeros(Int, nT, n_d)
    for t in 1:nT, d in 1:n_d
        counts[t, d] = sum(@view sol.n_kinks[t, d, :])
    end
    return counts
end

# =============================================================================
# DCEGMSolution — policy and threshold views
# =============================================================================

"""
    plot_result(sol::DCEGMSolution; view=:policy, period=1, income=1, max_points=200,
                title="", save_path=nothing)

Plot a discrete-continuous EGM solution (Iskhakov, Jørgensen, Rust & Schjerning
2017).

# Views
- `:policy` (default) — consumption vs cash-on-hand, one series per discrete
  option, for stored period `period` (default 1, which is also the stationary
  period of an infinite-horizon solution) and income state `income`. Each option
  is drawn on the union of the endogenous grids `sol.M[t, d, j]`; envelope kinks
  (consumption jumps) are kept even when the grid is subsampled to `max_points`.
- `:threshold` — upper-envelope kink counts `sol.n_kinks` (summed over income).
  Several stored periods → grouped bar vs period, one series per option.
  A single stored period (infinite horizon, or `n_periods = 1`) → horizontal
  bar vs option.

Unknown `view` throws an `ArgumentError` listing the valid views (plotrule C5).

# Keyword Arguments
- `period::Int=1` — stored period for `:policy` (`1:sol.n_periods`).
- `income::Int=1` — income-state index for `:policy`.
- `max_points::Int=200` — cash-on-hand knot cap for `:policy` (C7-surfaced).
"""
function plot_result(sol::DCEGMSolution{T};
                     view::Symbol=:policy,
                     period::Int=1,
                     income::Int=1,
                     max_points::Int=200,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :policy
        p = _plot_dcegm_policy(sol; period=period, income=income,
                               max_pts=max_points, title=title)
    elseif view === :threshold
        p = _plot_dcegm_threshold(sol; title=title)
    else
        throw(ArgumentError("Unknown view: :$view. Use :policy or :threshold."))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""Consumption vs cash-on-hand, one series per discrete option."""
function _plot_dcegm_policy(sol::DCEGMSolution{T}; period::Int, income::Int,
                            max_pts::Int, title::String) where {T}
    nT = sol.n_periods
    n_d = size(sol.M, 2)
    n_e = size(sol.M, 3)
    (1 <= period <= nT) ||
        throw(ArgumentError("period $period out of range 1:$nT"))
    (1 <= income <= n_e) ||
        throw(ArgumentError("income $income out of range 1:$n_e"))

    names = _dcegm_option_names(sol)
    colors = _colors_for(names)
    dashes = String[isodd(d) ? "" : "6,3" for d in 1:n_d]

    xs = _dcegm_union_M(sol, period, income)
    n_all = length(xs)
    idxs = _dcegm_subsample_idx(xs, max_pts)
    if isempty(idxs)
        # Degenerate envelope: one padded row so the renderer has a domain.
        push!(xs, zero(T))
        idxs = [1]
        n_all = 1
    end

    rows = Vector{Pair{String,String}}[]
    for i in idxs
        m = xs[i]
        row = Pair{String,String}["x" => _json(m)]
        for d in 1:n_d
            push!(row, "d$d" => _json(_dcegm_c_at(sol.M[period, d, income],
                                                  sol.c[period, d, income], m)))
        end
        push!(rows, row)
    end

    id = _next_plot_id("dcegm_pol")
    s_json = _series_json(names, colors; keys=["d$d" for d in 1:n_d], dash=dashes)
    js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                         xlabel="Cash-on-hand", ylabel="Consumption")
    ptitle = _cap_title("Consumption by option", length(idxs), n_all)
    p1 = _PanelSpec(id, ptitle, js)

    if isempty(title)
        when = sol.prob.n_periods == 0 ? "stationary" : "period $period"
        inc = n_e > 1 ? ", income $income" : ""
        title = "DCEGM — Consumption Policy ($when$inc)"
    end
    _make_plot([p1]; title=title, ncols=1)
end

"""Upper-envelope kink counts vs period, or vs option when only one period is stored."""
function _plot_dcegm_threshold(sol::DCEGMSolution{T}; title::String) where {T}
    counts = _dcegm_kink_counts(sol)
    nT, n_d = size(counts)
    names = _dcegm_option_names(sol)
    colors = _colors_for(names)

    if nT == 1
        rows = Vector{Pair{String,String}}[]
        for d in 1:n_d
            push!(rows, ["x" => _json(names[d]), "k" => _json(counts[1, d])])
        end
        id = _next_plot_id("dcegm_kink")
        s_json = _series_json(["Kinks"], [_PLOT_SERIES[1]]; keys=["k"])
        js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                            mode="grouped", orientation="h",
                            xlabel="Kinks", ylabel="Option")
        p1 = _PanelSpec(id, "Upper-envelope kinks by option", js)
        isempty(title) && (title = "DCEGM — Switching Thresholds")
        return _make_plot([p1]; title=title, ncols=1)
    end

    rows = Vector{Pair{String,String}}[]
    for t in 1:nT
        row = Pair{String,String}["x" => _json(string(t))]
        for d in 1:n_d
            push!(row, "d$d" => _json(counts[t, d]))
        end
        push!(rows, row)
    end
    id = _next_plot_id("dcegm_kink")
    s_json = _series_json(names, colors; keys=["d$d" for d in 1:n_d])
    js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                        mode="grouped", xlabel="Period", ylabel="Kinks")
    p1 = _PanelSpec(id, "Upper-envelope kinks by period", js)
    isempty(title) && (title = "DCEGM — Switching Thresholds")
    _make_plot([p1]; title=title, ncols=1)
end

# =============================================================================
# DCEGMDistribution, DCEGMEquilibrium & DCEGMTransition (#968 / PDES-06)
# =============================================================================

"""
    plot_result(d::DCEGMDistribution; view=:aggregates, period=nothing,
                ncols=0, title="", save_path=nothing)

Plot simulated DCEGM population dynamics ([`DCEGMDistribution`](@ref)):
- `:aggregates`: simulated mean consumption and end-of-period assets over periods.
- `:shares`: stacked choice-option shares over periods.
- `:wealth`: marginal cash-on-hand histogram distribution at `period` (default terminal).
"""
function plot_result(d::DCEGMDistribution{T}; view::Symbol=:aggregates,
                     period::Union{Int,Nothing}=nothing, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:aggregates, :shares, :wealth) ||
        throw(ArgumentError("view must be :aggregates, :shares, or :wealth, got :$view"))

    p = if view === :aggregates
        ts = collect(1:d.n_periods)
        panels = _PanelSpec[]
        for (lbl, vec_v, ylab) in (("Mean Consumption", d.consumption, "Consumption"),
                                   ("Mean Assets", d.assets, "Assets"))
            rows = Vector{Pair{String,String}}[
                Pair{String,String}["x" => _json(ts[i]), "v" => _json(vec_v[i])] for i in 1:min(length(ts), length(vec_v))
            ]
            id = _next_plot_id("dcegm_agg")
            js = _render_line_js(id, _json_array_of_objects(rows),
                                 _series_json([lbl], [_PLOT_SERIES[1]]; keys=["v"]);
                                 integer_x=true, xlabel="Period", ylabel=ylab)
            push!(panels, _PanelSpec(id, lbl, js))
        end
        isempty(title) && (title = "DCEGM Simulated Aggregates")
        _make_plot(panels; title=title, ncols=(ncols <= 0 ? 2 : ncols))
    elseif view === :shares
        nT, n_opt = size(d.shares)
        names = String["Option $k" for k in 1:n_opt]
        keys = String["o$k" for k in 1:n_opt]
        cols = _colors_for(names)
        rows = Vector{Pair{String,String}}[]
        for t in 1:nT
            row = Pair{String,String}["x" => _json(t)]
            for k in 1:n_opt
                push!(row, keys[k] => _json(d.shares[t, k]))
            end
            push!(rows, row)
        end
        id = _next_plot_id("dcegm_shr")
        js = _render_area_js(id, _json_array_of_objects(rows),
                             _series_json(names, cols; keys=keys);
                             integer_x=true, xlabel="Period", ylabel="Share")
        isempty(title) && (title = "DCEGM Choice Option Shares")
        _make_plot([_PanelSpec(id, "", js)]; title=title)
    else
        max_t = size(d.dist, 1)
        t_idx = period === nothing ? max_t : period
        1 <= t_idx <= max_t || throw(ArgumentError("period must be in 1:$max_t, got $t_idx"))
        marg = vec(sum(@view(d.dist[t_idx, :, :, :]); dims=(2, 3)))
        rows = Vector{Pair{String,String}}[
            Pair{String,String}["x" => _json(d.grid[i]), "m" => _json(marg[i])] for i in eachindex(d.grid)
        ]
        id = _next_plot_id("dcegm_w")
        js = _render_line_js(id, _json_array_of_objects(rows),
                             _series_json(["Density Mass"], [_PLOT_SERIES[1]]; keys=["m"]);
                             xlabel="Cash-on-hand", ylabel="Mass")
        isempty(title) && (title = "DCEGM Wealth Distribution (t = $t_idx)")
        _make_plot([_PanelSpec(id, "", js)]; title=title)
    end

    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(eq::DCEGMEquilibrium; view=:overview, title="", save_path=nothing)

Plot a stationary DCEGM general equilibrium ([`DCEGMEquilibrium`](@ref)):
- `:overview` (default): terminal wealth distribution + capital market balance bar summary.
- `:policy`: delegates to `eq.solution`.
- `:distribution`: delegates to `eq.distribution`.
"""
function plot_result(eq::DCEGMEquilibrium{T}; view::Symbol=:overview, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:overview, :policy, :distribution) ||
        throw(ArgumentError("view must be :overview, :policy, or :distribution, got :$view"))
    if view === :policy
        return plot_result(eq.solution; title=title, save_path=save_path)
    elseif view === :distribution
        return plot_result(eq.distribution; title=title, save_path=save_path)
    end

    d = eq.distribution
    t_idx = size(d.dist, 1)
    marg = vec(sum(@view(d.dist[t_idx, :, :, :]); dims=(2, 3)))
    rows_w = Vector{Pair{String,String}}[
        Pair{String,String}["x" => _json(d.grid[i]), "m" => _json(marg[i])] for i in eachindex(d.grid)
    ]
    id1 = _next_plot_id("dcegm_eqw")
    js1 = _render_line_js(id1, _json_array_of_objects(rows_w),
                          _series_json(["Mass"], [_PLOT_SERIES[1]]; keys=["m"]);
                          xlabel="Cash-on-hand", ylabel="Mass")

    rows_b = Vector{Pair{String,String}}[
        Pair{String,String}["x" => _json("Capital Supply (K)"), "v" => _json(eq.K)],
        Pair{String,String}["x" => _json("Capital Demand (Kd)"), "v" => _json(eq.K_demand)],
        Pair{String,String}["x" => _json("Output (Y)"), "v" => _json(eq.Y)],
    ]
    id2 = _next_plot_id("dcegm_eqb")
    js2 = _render_bar_js(id2, _json_array_of_objects(rows_b),
                         _series_json(["Value"], [_PLOT_SERIES[2]]; keys=["v"]);
                         mode="grouped", orientation="h", xlabel="Level", ylabel="")

    ftitle = isempty(title) ? "DCEGM Stationary General Equilibrium" : title
    sub = "r = $(round(eq.r; digits=4)), w = $(round(eq.w; digits=4)), K = $(round(eq.K; digits=3)), " *
          "excess = $(round(eq.excess_demand; sigdigits=3))"
    p = _make_plot([_PanelSpec(id1, "Stationary Wealth Distribution", js1),
                    _PanelSpec(id2, "Aggregate Market Quantities", js2)];
                   title=ftitle, subtitle=sub, ncols=2)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(tr::DCEGMTransition; vars=nothing, ncols=0, title="", save_path=nothing)

Plot aggregate MIT-shock transition paths around a [`DCEGMEquilibrium`](@ref)
([`DCEGMTransition`](@ref)).
"""
function plot_result(tr::DCEGMTransition{T}; vars=nothing, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    eq = tr.equilibrium
    a_ss = isempty(eq.distribution.assets) ? NaN : Float64(eq.distribution.assets[end])
    entries = Tuple{Symbol,String,Vector{T},Float64}[
        (:Z, "TFP (Z)", tr.Z, 1.0),
        (:Y, "Output (Y)", tr.Y, Float64(eq.Y)),
        (:K, "Capital (K)", tr.K, Float64(eq.K)),
        (:A, "Household Assets (A)", tr.A, a_ss),
        (:r, "Interest Rate (r)", tr.r, Float64(eq.r)),
        (:w, "Wage (w)", tr.w, Float64(eq.w)),
    ]
    xs = collect(0:(length(tr.K) - 1))
    sub = "Method: $(tr.method), $(tr.converged ? "converged" : "not converged")"
    return _plot_transition_paths("dcegm_tr", entries, xs; vars=vars, integer_x=true,
                                  ncols=ncols, default_title="DCEGM Transition Paths",
                                  subtitle=sub, title=title, save_path=save_path)
end
