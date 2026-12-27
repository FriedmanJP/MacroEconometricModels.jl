# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# HASteadyState — Heterogeneous Agent wealth distribution
# =============================================================================

"""
    plot_result(ss::HASteadyState; view=:distribution, max_bars=60,
                max_states=length(_PLOT_SERIES), title="", save_path=nothing)

Plot heterogeneous agent steady state results.

# Views
- `:distribution` (default) — Wealth distribution histogram (marginal over income)
- `:lorenz` — Lorenz curve with 45-degree equality reference
- `:policy` — Policy functions (consumption and savings by income state)

# Keyword Arguments
- `view::Symbol=:distribution`: chart view (`:distribution`, `:lorenz`, or `:policy`).
- `max_bars::Int=60`: maximum number of histogram bins for `:distribution`.
- `max_states::Int=length(_PLOT_SERIES)`: maximum number of income states plotted in `:policy`.
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional file path to save the figure via [`save_plot`](@ref).

# Examples
```julia
p = plot_result(ss)                        # wealth distribution
p = plot_result(ss; view=:lorenz)          # Lorenz curve
p = plot_result(ss; view=:policy)          # policy functions
```
"""
function plot_result(ss::HASteadyState{T};
                     view::Symbol=:distribution,
                     max_bars::Int=60, max_states::Int=length(_PLOT_SERIES),
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view == :distribution
        p = _plot_ha_distribution(ss; title=title, max_bars=max_bars)
    elseif view == :lorenz
        p = _plot_ha_lorenz(ss; title=title)
    elseif view == :policy
        p = _plot_ha_policy(ss; title=title, max_states=max_states)
    else
        throw(ArgumentError("Unknown view: $view. Use :distribution, :lorenz, or :policy"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
Wealth distribution histogram: marginal asset distribution (summed over income states)
plotted as a bar chart with asset grid on x-axis and density on y-axis.
"""
function _plot_ha_distribution(ss::HASteadyState{T}; title::String="",
                               max_bars::Int=60) where {T}
    a_grid = ss.grid.grids[1]
    n_a = ss.grid.n_points[1]
    n_e = ss.grid.n_income

    # Compute marginal asset distribution
    d_mat = reshape(vec(ss.distribution), n_a, n_e)
    d_asset = vec(sum(d_mat; dims=2))

    # Normalize
    total_mass = sum(d_asset)
    if total_mass > zero(T)
        d_asset ./= total_mass
    end

    # Aggregate the marginal mass into (at most 60) contiguous bins so NO grid
    # node's mass is dropped — bar heights are probability mass per bin and sum to
    # the total distribution mass (≈1). Point-sampling one node per bin would
    # discard the mass on skipped nodes (plotrule Anti-Pattern #7 / mass must be
    # conserved). When n_a ≤ 60 each bin holds one node, so heights equal the
    # per-node masses (values unchanged from the old path, now provably conserving).
    nbins = min(n_a, max_bars)
    bin_edges = round.(Int, range(0, n_a; length=nbins + 1))

    rows = Vector{Pair{String,String}}[]
    for b in 1:nbins
        lo = bin_edges[b] + 1
        hi = bin_edges[b + 1]
        hi < lo && continue
        bin_mass = sum(@view d_asset[lo:hi])
        # Label the bin by its right-edge asset value.
        label = _fmt_grid_label(a_grid[hi])
        push!(rows, [
            "x" => _json(label),
            "mass" => _json(bin_mass)
        ])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("ha_dist")
    s_json = _series_json(["Probability mass"], [_PLOT_SERIES[1]]; keys=["mass"])
    js = _render_bar_js(id, data_json, s_json;
                        mode="grouped", xlabel="Assets", ylabel="Probability mass")
    binned = nbins < n_a
    ptitle = binned ?
        "Marginal Wealth Distribution ($(n_a) grid nodes in $(nbins) bins)" :
        "Marginal Wealth Distribution"
    p1 = _PanelSpec(id, ptitle, js)

    if isempty(title)
        gini = _gini_coefficient(vec(ss.distribution), ss.grid)
        title = "Wealth Distribution (Gini = $(_fmt(gini; digits=3)))"
    end

    _make_plot([p1]; title=title, ncols=1)
end

"""Format asset grid value as a compact label string."""
function _fmt_grid_label(x::Real)
    ax = abs(x)
    if ax >= 1000
        return string(round(Int, x))
    elseif ax >= 1
        return string(round(x; digits=1))
    else
        return string(round(x; digits=2))
    end
end

"""
Lorenz curve: cumulative population share vs cumulative wealth share,
with the 45-degree equality line for reference.
"""
function _plot_ha_lorenz(ss::HASteadyState{T}; title::String="") where {T}
    a_grid = ss.grid.grids[1]
    n_a = ss.grid.n_points[1]
    n_e = ss.grid.n_income

    # Marginal asset distribution
    d_mat = reshape(vec(ss.distribution), n_a, n_e)
    d_asset = vec(sum(d_mat; dims=2))

    # Sort by asset level
    perm = sortperm(a_grid)
    a_sorted = a_grid[perm]
    d_sorted = d_asset[perm]

    # Normalize
    total_mass = sum(d_sorted)
    if total_mass > zero(T)
        d_sorted ./= total_mass
    end

    mean_wealth = dot(d_sorted, a_sorted)

    # Compute Lorenz curve points
    n_pts = length(a_sorted)
    cum_pop = zeros(T, n_pts + 1)
    cum_wealth = zeros(T, n_pts + 1)

    for i in 1:n_pts
        cum_pop[i + 1] = cum_pop[i] + d_sorted[i]
        cum_wealth[i + 1] = cum_wealth[i] + d_sorted[i] * a_sorted[i]
    end

    # Normalize wealth share by total wealth
    total_wealth = cum_wealth[end]
    if total_wealth > zero(T)
        cum_wealth ./= total_wealth
    end

    # Subsample for manageable plot size
    max_pts = 100
    step = max(1, div(n_pts + 1, max_pts))
    idxs = 1:step:(n_pts + 1)
    if last(idxs) != n_pts + 1
        idxs = vcat(collect(idxs), n_pts + 1)
    end

    rows = Vector{Pair{String,String}}[]
    for idx in idxs
        push!(rows, [
            "x" => _json(cum_pop[idx]),
            "lorenz" => _json(cum_wealth[idx]),
            "equality" => _json(cum_pop[idx])
        ])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("ha_lorenz")
    s_json = "[{\"name\":\"Lorenz Curve\",\"color\":\"$(_PLOT_SERIES[1])\",\"key\":\"lorenz\",\"dash\":\"\"}," *
             "{\"name\":\"Perfect Equality\",\"color\":\"#999999\",\"key\":\"equality\",\"dash\":\"6,3\"}]"

    js = _render_line_js(id, data_json, s_json;
                         xlabel="Cumulative Population Share",
                         ylabel="Cumulative Wealth Share")
    p1 = _PanelSpec(id, "Lorenz Curve", js)

    if isempty(title)
        gini = _gini_coefficient(vec(ss.distribution), ss.grid)
        title = "Lorenz Curve (Gini = $(_fmt(gini; digits=3)))"
    end

    _make_plot([p1]; title=title, ncols=1)
end

"""
Policy function plot: consumption and savings as functions of assets,
one line per income state. Two panels side by side.
"""
function _plot_ha_policy(ss::HASteadyState{T}; title::String="",
                         max_states::Int=length(_PLOT_SERIES)) where {T}
    a_grid = ss.grid.grids[1]
    n_a = ss.grid.n_points[1]
    n_e = ss.grid.n_income
    panels = _PanelSpec[]

    # Subsample grid points for cleaner plots
    max_pts = 80
    step = max(1, div(n_a, max_pts))
    idxs = 1:step:n_a
    if last(idxs) != n_a
        idxs = vcat(collect(idxs), n_a)
    end

    income_names = ["e$j" for j in 1:n_e]
    n_plot_e = min(n_e, max_states)

    for (pol_key, pol_label, pol_ylabel) in [
        (:consumption, "Consumption Policy", "c(a, e)"),
        (:savings, "Savings Policy", "a'(a, e)")
    ]
        haskey(ss.policies, pol_key) || continue
        pol = ss.policies[pol_key]

        id = _next_plot_id("ha_pol")
        rows = Vector{Pair{String,String}}[]
        for idx in idxs
            row = Pair{String,String}["x" => _json(a_grid[idx])]
            for j in 1:n_plot_e
                push!(row, "e$j" => _json(pol[idx, j]))
            end
            push!(rows, row)
        end
        data_json = _json_array_of_objects(rows)

        s_json = _series_json(income_names[1:n_plot_e],
                              _colors_for(income_names[1:n_plot_e]);
                              keys=["e$j" for j in 1:n_plot_e])
        js = _render_line_js(id, data_json, s_json;
                             xlabel="Assets", ylabel=pol_ylabel)
        push!(panels, _PanelSpec(id, _cap_title(pol_label, n_plot_e, n_e), js))
    end

    if isempty(panels)
        throw(ArgumentError("No :consumption or :savings policy found in HASteadyState"))
    end

    if isempty(title)
        r_val = get(ss.prices, :r, NaN)
        title = "Policy Functions (r = $(_fmt(r_val; digits=4)))"
    end

    _make_plot(panels; title=title, ncols=min(length(panels), 2),
               note=_cap_note("income states", n_plot_e, n_e, "max_states"))
end

# =============================================================================
# StateSpaceModel (EV-37, #445)
# =============================================================================

"""
    plot_result(ss::StateSpaceModel; obs=1, state=nothing, conf_level=DEFAULT_CI_MACRO,
                title="", save_path=nothing)

Overlay the observed series (`obs`-th observable) with the filtered and smoothed level
of a fitted state-space model, plus a `conf_level` (`±z·√smoothed_cov`, default `0.68`,
`DEFAULT_CI_MACRO`) band around the smoothed path. `state` selects which state component
to overlay (defaults to the state that the `obs`-th observation loads on, or state 1).
"""
function plot_result(ss::StateSpaceModel{T}; obs::Int=1, state::Union{Int,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    z_ci = T(_conf_z(lv))
    pct = _ci_pct(lv)
    isfitted(ss) || throw(ArgumentError("plot_result requires a fitted StateSpaceModel"))
    (1 <= obs <= ss.n_obs) || throw(ArgumentError("obs must be in 1:$(ss.n_obs)"))
    # Default state: the first state the obs-th observation loads on.
    st = state === nothing ? something(findfirst(!iszero, ss.Z[obs, :]), 1) : state
    (1 <= st <= ss.n_state) || throw(ArgumentError("state must be in 1:$(ss.n_state)"))

    z = ss.Z[obs, st]                                    # loading of obs on state st
    z = z == 0 ? one(T) : z
    rows = Vector{Pair{String,String}}[]
    for t in 1:ss.T_obs
        yv = ss.y[t, obs]
        filt = z * ss.filtered_state[t, st]
        smth = z * ss.smoothed_state[t, st]
        sd = z * sqrt(max(ss.smoothed_cov[st, st, t], zero(T)))
        push!(rows, Pair{String,String}[
            "x"    => _json(t),
            "obs"  => isnan(yv) ? "null" : _json(yv),
            "filt" => _json(filt),
            "smth" => _json(smth),
            "lo"   => _json(smth - z_ci * sd),
            "hi"   => _json(smth + z_ci * sd),
        ])
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:ss.T_obs)
    dlabels = _slice_plot_dates(dates, ss.T_obs; stored_dates=ss.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    regions_json = _resolve_shade_regions(shade, xs, dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    id = _next_plot_id("ss_level")
    series = _series_json(["Observed", "Filtered", "Smoothed"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[3], _PLOT_SERIES[2]];
                          keys=["obs", "filt", "smth"], dash=["", "4,3", ""])
    bands = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":\"$(_PLOT_SERIES[2])\",\"name\":\"$(pct)% CI\"}]"
    js = _render_line_js(id, data_json, series; bands_json=bands,
                         x_ticks_json=x_ticks_json, regions_json=regions_json,
                         integer_x=(dlabels === nothing),
                         xlabel=xlab, ylabel=ss.n_obs == 1 ? "Value" : "Series $obs")
    panel = _PanelSpec(id, "Filtered vs smoothed level ($(pct)% band)", js)
    isempty(title) && (title = "State-Space Model — level estimates")
    p = _make_plot([panel]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# QuantileFactorModel (QFM-02 / QFM-03)
# =============================================================================

const _QFM_PLOT_VIEWS = (:factors, :loadings, :variance, :scree)

# Internal helper: factors view for QuantileFactorModel (no docstring per visualization.md).
function _plot_qfm_factors(m::QuantileFactorModel{T};
                           var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                           conf_level::Real=DEFAULT_CI_MACRO,
                           max_factors::Int=5,
                           ncols::Int=0,
                           title::String="") where {T}
    lv = _validate_conf_level(conf_level)
    z_ci = _conf_z(lv)
    pct = _ci_pct(lv)
    T_obs, r = size(m.factors)
    n_plot = min(r, max(1, max_factors))
    panels = _PanelSpec[]

    if m.se_factors !== nothing
        xs = collect(1:T_obs)
        for k in 1:n_plot
            id = _next_plot_id("qfm_f")
            est = Float64.(m.factors[:, k])
            se = Float64.(m.se_factors[:, k])
            lo = est .- z_ci .* se
            hi = est .+ z_ci .* se
            data_json = _keyed_rows_json(xs, ["est" => est, "lo" => lo, "hi" => hi])
            col_k = _PLOT_SERIES[mod1(k, length(_PLOT_SERIES))]
            s_json = _series_json(["Factor $k"], [col_k]; keys=["est"])
            bands = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(col_k)),\"alpha\":$(_PLOT_CI_ALPHA),\"name\":\"$(pct)% CI\"}]"
            refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
            js = _render_line_js(id, data_json, s_json; bands_json=bands, ref_lines_json=refs,
                                 integer_x=true, xlabel="Period", ylabel="Factor $k")
            push!(panels, _PanelSpec(id, "Factor $k ($(pct)% CI)", js))
        end
    else
        id = _next_plot_id("qfm_fac")
        fac_names = ["Factor $k" for k in 1:n_plot]
        data_json = _timeseries_data_json(m.factors[:, 1:n_plot], fac_names)
        s_json = _series_json(fac_names, _colors_for(fac_names); keys=["v$k" for k in 1:n_plot])
        refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
        js = _render_line_js(id, data_json, s_json; ref_lines_json=refs,
                             integer_x=true, xlabel="Period", ylabel="Factor Value")
        push!(panels, _PanelSpec(id, _cap_title("Extracted Quantile Factors", n_plot, r), js))
    end

    if var !== nothing
        vi = _resolve_var(var, m.varnames)
        idv = _next_plot_id("qfm_fit")
        vname = m.varnames[vi]
        Y_cmp = hcat(m.X[:, vi], m.common_component[:, vi])
        snames = [vname, "Common (τ=$(_fmt(m.tau; digits=2)))"]
        data_v = _timeseries_data_json(Y_cmp, snames)
        s_v = _series_json(snames, [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["v1", "v2"], dash=["", "5,3"])
        js_v = _render_line_js(idv, data_v, s_v; integer_x=true, xlabel="Period", ylabel=vname)
        push!(panels, _PanelSpec(idv, "Observed vs Common: $(vname)", js_v))
    end

    ftitle = isempty(title) ?
        "Quantile Factor Model (τ=$(_fmt(m.tau; digits=3)), r=$(m.r), $(m.method))" : title
    ncols_use = ncols <= 0 ? (length(panels) == 1 ? 1 : min(length(panels), 2)) : ncols
    return _make_plot(panels; title=ftitle, ncols=ncols_use,
                      note=_cap_note("factors", n_plot, r, "max_factors"))
end

# Internal helper: loadings view for QuantileFactorModel.
function _plot_qfm_loadings(m::QuantileFactorModel{T};
                            var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                            conf_level::Real=DEFAULT_CI_MACRO,
                            max_factors::Int=5,
                            max_vars::Int=20,
                            ncols::Int=0,
                            title::String="") where {T}
    lv = _validate_conf_level(conf_level)
    z_ci = _conf_z(lv)
    pct = _ci_pct(lv)
    N, r = size(m.loadings)
    panels = _PanelSpec[]
    note = ""

    if var !== nothing
        vi = _resolve_var(var, m.varnames)
        vname = m.varnames[vi]
        n_fac = min(r, max(1, max_factors))
        id = _next_plot_id("qfm_lv")
        if m.se_loadings !== nothing
            rows = String[]
            for k in 1:n_fac
                est = m.loadings[vi, k]
                se = m.se_loadings[vi, k]
                lo = isfinite(est) && isfinite(se) ? est - z_ci * se : est
                hi = isfinite(est) && isfinite(se) ? est + z_ci * se : est
                push!(rows, "{\"name\":$(_json("Factor $k")),\"effect\":$(_json(est)),\"ci_lo\":$(_json(lo)),\"ci_hi\":$(_json(hi))}")
            end
            js = _render_coef_plot_js(id, "[" * join(rows, ",\n") * "]";
                                      color=_PLOT_SERIES[1], ref_value=0,
                                      xlabel="Loading λ(τ)", ylabel="")
        else
            rows = [Pair{String,String}["x" => _json("Factor $k"), "val" => _json(m.loadings[vi, k])]
                    for k in 1:n_fac]
            s_json = _series_json(["Loading"], [_PLOT_SERIES[1]]; keys=["val"])
            js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                                mode="grouped", orientation="h", xlabel="Loading λ(τ)", ylabel="")
        end
        ci_tag = m.se_loadings !== nothing ? " ($(pct)% CI)" : ""
        push!(panels, _PanelSpec(id, _cap_title("Loadings: $(vname)$(ci_tag)", n_fac, r), js))
        note = _cap_note("factors", n_fac, r, "max_factors")
    else
        shown_v = min(N, max(1, max_vars))
        n_fac = min(r, max(1, max_factors))
        if m.se_loadings !== nothing
            for k in 1:n_fac
                id = _next_plot_id("qfm_lk")
                rows = String[]
                for i in 1:shown_v
                    est = m.loadings[i, k]
                    se = m.se_loadings[i, k]
                    lo = isfinite(est) && isfinite(se) ? est - z_ci * se : est
                    hi = isfinite(est) && isfinite(se) ? est + z_ci * se : est
                    push!(rows, "{\"name\":$(_json(m.varnames[i])),\"effect\":$(_json(est)),\"ci_lo\":$(_json(lo)),\"ci_hi\":$(_json(hi))}")
                end
                col_k = _PLOT_SERIES[mod1(k, length(_PLOT_SERIES))]
                js = _render_coef_plot_js(id, "[" * join(rows, ",\n") * "]";
                                          color=col_k, ref_value=0,
                                          xlabel="Loading λ_$k(τ)", ylabel="")
                push!(panels, _PanelSpec(id, _cap_title("Factor $k Loadings ($(pct)% CI)", shown_v, N), js))
            end
        else
            id = _next_plot_id("qfm_lbar")
            fac_names = ["Factor $k" for k in 1:n_fac]
            rows = Vector{Pair{String,String}}[]
            for i in 1:shown_v
                row = Pair{String,String}["x" => _json(m.varnames[i])]
                for k in 1:n_fac
                    push!(row, "f$k" => _json(m.loadings[i, k]))
                end
                push!(rows, row)
            end
            s_json = _series_json(fac_names, _colors_for(fac_names); keys=["f$k" for k in 1:n_fac])
            js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                                mode="grouped", orientation="h", xlabel="Loading λ(τ)", ylabel="")
            push!(panels, _PanelSpec(id, _cap_title("Factor Loadings", shown_v, N), js))
        end
        note_v = _cap_note("variables", shown_v, N, "max_vars")
        note_f = _cap_note("factors", n_fac, r, "max_factors")
        note = isempty(note_v) ? note_f : (isempty(note_f) ? note_v : note_v * " " * note_f)
    end

    ftitle = isempty(title) ?
        "Quantile Factor Loadings (τ=$(_fmt(m.tau; digits=3)), r=$(m.r))" : title
    ncols_use = ncols <= 0 ? (length(panels) == 1 ? 1 : min(length(panels), 2)) : ncols
    return _make_plot(panels; title=ftitle, ncols=ncols_use, note=note)
end

# Internal helper: variance / scree view for QuantileFactorModel.
function _plot_qfm_variance(m::QuantileFactorModel{T};
                            var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                            max_vars::Int=20,
                            ncols::Int=0,
                            title::String="") where {T}
    N = length(m.pseudo_r2)
    r = length(m.sigma_sq)

    id1 = _next_plot_id("qfm_scree")
    rows1 = [Pair{String,String}["x" => _json("Factor $k"), "sig" => _json(m.sigma_sq[k])] for k in 1:r]
    s1 = _series_json(["σ²"], [_PLOT_SERIES[1]]; keys=["sig"])
    js1 = _render_bar_js(id1, _json_array_of_objects(rows1), s1;
                         mode="grouped", xlabel="Factor", ylabel="Factor Strength (σ²)")
    p1 = _PanelSpec(id1, "Factor Strength Scree", js1)

    id2 = _next_plot_id("qfm_pr2")
    var_idxs = var === nothing ? collect(1:min(N, max(1, max_vars))) : [_resolve_var(var, m.varnames)]
    rows2 = [Pair{String,String}["x" => _json(m.varnames[i]), "r2" => _json(m.pseudo_r2[i])] for i in var_idxs]
    s2 = _series_json(["Pseudo-R²"], [_PLOT_SERIES[2]]; keys=["r2"])
    js2 = _render_bar_js(id2, _json_array_of_objects(rows2), s2;
                         mode="grouped", orientation="h", xlabel="Pseudo-R²", ylabel="")
    p2_title = var === nothing ? _cap_title("Series Pseudo-R²", length(var_idxs), N) :
                                 "Pseudo-R²: $(m.varnames[var_idxs[1]])"
    p2 = _PanelSpec(id2, p2_title, js2)

    ftitle = isempty(title) ?
        "Quantile Factor Strength & Pseudo-R² (τ=$(_fmt(m.tau; digits=3)), r=$(m.r))" : title
    ncols_use = ncols <= 0 ? 2 : ncols
    note = var === nothing ? _cap_note("variables", length(var_idxs), N, "max_vars") : ""
    return _make_plot([p1, p2]; title=ftitle, ncols=ncols_use, note=note)
end

"""
    plot_result(m::QuantileFactorModel; view=:factors, var=nothing,
                conf_level=DEFAULT_CI_MACRO, max_factors=5,
                max_vars=20, ncols=0, title="", save_path=nothing)

Plot an estimated [`QuantileFactorModel`](@ref).

# Views
- `:factors` — time series of estimated quantile factors `m.factors` (with `conf_level`
  CI bands, default `0.68`, when `m.se_factors !== nothing`), plus observed vs common component for `var` if given.
- `:loadings` — horizontal bar or CI whisker plot of factor loadings `m.loadings` across
  variables (or across factors for a selected variable `var`).
- `:variance` / `:scree` — factor strength scree `m.sigma_sq` alongside per-series
  Koenker–Machado `m.pseudo_r2`.

# Keyword Arguments
- `view::Symbol = :factors` — exhibit view (`:factors`, `:loadings`, `:variance`, or `:scree`)
- `var::Union{Integer,AbstractString,Symbol,Nothing} = nothing` — optional variable index or name
- `conf_level::Real = DEFAULT_CI_MACRO` — confidence level in `(0, 1)` for SE bands (default `0.68`)
- `max_factors::Int = 5` — maximum number of factors displayed (C7 note if capped)
- `max_vars::Int = 20` — maximum number of panel series displayed (C7 note if capped)
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(m::QuantileFactorModel{T};
                     view::Symbol=:factors,
                     var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO,
                     max_factors::Int=5,
                     max_vars::Int=20,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    view in _QFM_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view :$view for QuantileFactorModel. Valid views: $(_QFM_PLOT_VIEWS)"))

    p = if view === :factors
        _plot_qfm_factors(m; var=var, conf_level=lv, max_factors=max_factors, ncols=ncols, title=title)
    elseif view === :loadings
        _plot_qfm_loadings(m; var=var, conf_level=lv, max_factors=max_factors, max_vars=max_vars, ncols=ncols, title=title)
    else
        _plot_qfm_variance(m; var=var, max_vars=max_vars, ncols=ncols, title=title)
    end
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# QuantileFactorGrid (QFM-05)
# =============================================================================

const _QFM_GRID_PLOT_VIEWS = (:factors, :loadings, :ic, :rank)

"""
    plot_result(g::QuantileFactorGrid; view=:factors, factor=1, var=1,
                conf_level=DEFAULT_CI_MACRO, max_taus=10,
                max_factors=5, ncols=0, title="", save_path=nothing)

Plot a multi-quantile [`QuantileFactorGrid`](@ref).

# Views
- `:factors` — overlay estimated quantile factor paths `F̂_factor(τ)` across `g.taus`.
- `:loadings` — `τ`-profile of estimated loadings across `g.taus` for variable `var`
  (with `conf_level` CI band, default `0.68`, on `factor` when standard errors were computed).
- `:ic` / `:rank` — quantile-specific factor count `r(τ)` (`r_by_tau`) and check-loss
  objective across `g.taus`.

# Keyword Arguments
- `view::Symbol = :factors` — exhibit view (`:factors`, `:loadings`, `:ic`, or `:rank`)
- `factor::Int = 1` — 1-based factor index for `:factors` (and CI band in `:loadings`)
- `var::Union{Integer,AbstractString,Symbol} = 1` — variable index or name for `:loadings`
- `conf_level::Real = DEFAULT_CI_MACRO` — confidence level in `(0, 1)` for `:loadings` SE band (default `0.68`)
- `max_taus::Int = 10` — maximum quantiles overlaid in `:factors` (C7 note if capped)
- `max_factors::Int = 5` — maximum factor curves drawn in `:loadings` (C7 note if capped)
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(g::QuantileFactorGrid{T};
                     view::Symbol=:factors,
                     factor::Int=1,
                     var::Union{Integer,AbstractString,Symbol}=1,
                     conf_level::Real=DEFAULT_CI_MACRO,
                     max_taus::Int=10,
                     max_factors::Int=5,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    z_ci = _conf_z(lv)
    pct = _ci_pct(lv)
    !isempty(g.models) || throw(ArgumentError("Cannot plot an empty QuantileFactorGrid"))
    view in _QFM_GRID_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view :$view for QuantileFactorGrid. Valid views: $(_QFM_GRID_PLOT_VIEWS)"))
    r_max = maximum(g.r_by_tau)
    (1 <= factor <= r_max) || throw(ArgumentError("factor must be in 1:$r_max, got $factor"))
    vi = _resolve_var(var, g.varnames)

    perm = sortperm(g.taus)
    M = length(g.taus)

    p = if view === :factors
        idxs_avail = [j for j in perm if factor <= g.models[j].r]
        n_avail = length(idxs_avail)
        n_show = min(n_avail, max(1, max_taus))
        pick = n_show == n_avail ? idxs_avail :
               idxs_avail[unique(round.(Int, range(1, n_avail; length=n_show)))]
        T_obs = size(g.models[pick[1]].factors, 1)
        s_names = ["τ=$(_fmt(g.taus[j]; digits=2))" for j in pick]
        cols = ["t$k" => Float64.(g.models[j].factors[:, factor]) for (k, j) in enumerate(pick)]
        data_json = _keyed_rows_json(collect(1:T_obs), cols)
        s_json = _series_json(s_names, _colors_for(s_names); keys=["t$k" for k in 1:length(pick)])
        refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
        id = _next_plot_id("qgrid_f")
        js = _render_line_js(id, data_json, s_json; ref_lines_json=refs,
                             integer_x=true, xlabel="Period", ylabel="Factor $factor")
        ptitle = _cap_title("Factor $factor Across Quantiles", length(pick), n_avail)
        ftitle = isempty(title) ? "Quantile Factor Grid — Factor $factor ($(M) quantiles)" : title
        _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle,
                   ncols=(ncols <= 0 ? 1 : ncols),
                   note=_cap_note("quantiles", length(pick), n_avail, "max_taus"))
    elseif view === :loadings
        vname = g.varnames[vi]
        n_fac = min(r_max, max(1, max_factors))
        id = _next_plot_id("qgrid_l")
        if M == 1
            m1 = g.models[1]
            k_lim = min(m1.r, n_fac)
            rows = [Pair{String,String}["x" => _json("Factor $k"), "val" => _json(m1.loadings[vi, k])]
                    for k in 1:k_lim]
            s_json = _series_json(["Loading (τ=$(_fmt(m1.tau; digits=2)))"], [_PLOT_SERIES[1]]; keys=["val"])
            js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                                mode="grouped", orientation="h", xlabel="Loading λ(τ)", ylabel="")
        else
            taus_s = Float64[Float64(g.taus[j]) for j in perm]
            has_se = any(g.models[j].se_loadings !== nothing && factor <= g.models[j].r for j in perm)
            rows = Vector{Pair{String,String}}[]
            for (pos, j) in enumerate(perm)
                mj = g.models[j]
                row = Pair{String,String}["x" => _json(taus_s[pos])]
                for k in 1:n_fac
                    val = k <= mj.r ? Float64(mj.loadings[vi, k]) : NaN
                    push!(row, "f$k" => _json(val))
                end
                if has_se
                    if mj.se_loadings !== nothing && factor <= mj.r
                        est = Float64(mj.loadings[vi, factor])
                        se = Float64(mj.se_loadings[vi, factor])
                        push!(row, "lo" => _json(est - z_ci * se))
                        push!(row, "hi" => _json(est + z_ci * se))
                    else
                        push!(row, "lo" => "null")
                        push!(row, "hi" => "null")
                    end
                end
                push!(rows, row)
            end
            fac_names = ["Factor $k" for k in 1:n_fac]
            fac_cols = _colors_for(fac_names)
            s_json = _series_json(fac_names, fac_cols; keys=["f$k" for k in 1:n_fac])
            bands = has_se ?
                "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(fac_cols[min(factor, length(fac_cols))])),\"alpha\":$(_PLOT_CI_ALPHA),\"name\":\"Factor $factor $(pct)% CI\"}]" : "[]"
            refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
            js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                                 bands_json=bands, ref_lines_json=refs,
                                 xlabel="Quantile τ", ylabel="Loading λ(τ)")
        end
        ptitle = _cap_title("Loading Profile: $(vname)", n_fac, r_max)
        ftitle = isempty(title) ? "Quantile Factor Loading Profile — $(vname)" : title
        _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle,
                   ncols=(ncols <= 0 ? 1 : ncols),
                   note=_cap_note("factors", n_fac, r_max, "max_factors"))
    else
        # :ic / :rank
        id1 = _next_plot_id("qgrid_r")
        rows1 = [Pair{String,String}["x" => _json("τ=$(_fmt(g.taus[j]; digits=2))"), "r" => _json(g.r_by_tau[j])]
                 for j in perm]
        s1 = _series_json(["Active Rank r(τ)"], [_PLOT_SERIES[1]]; keys=["r"])
        js1 = _render_bar_js(id1, _json_array_of_objects(rows1), s1;
                             mode="grouped", xlabel="Quantile τ", ylabel="Factors r(τ)")
        p1 = _PanelSpec(id1, "Selected Factor Rank r(τ)", js1)

        id2 = _next_plot_id("qgrid_obj")
        if M >= 2
            taus_s = Float64[Float64(g.taus[j]) for j in perm]
            objs_s = Float64[Float64(g.models[j].objective) for j in perm]
            data2 = _keyed_rows_json(taus_s, ["loss" => objs_s])
            s2 = _series_json(["Check Loss"], [_PLOT_SERIES[2]]; keys=["loss"])
            js2 = _render_line_js(id2, data2, s2; xlabel="Quantile τ", ylabel="Mean Check Loss")
        else
            rows2 = [Pair{String,String}["x" => _json("τ=$(_fmt(g.taus[1]; digits=2))"),
                                         "loss" => _json(g.models[1].objective)]]
            s2 = _series_json(["Check Loss"], [_PLOT_SERIES[2]]; keys=["loss"])
            js2 = _render_bar_js(id2, _json_array_of_objects(rows2), s2;
                                 mode="grouped", xlabel="Quantile τ", ylabel="Mean Check Loss")
        end
        p2 = _PanelSpec(id2, "Mean Check-Function Loss", js2)

        ftitle = isempty(title) ? "Quantile Factor Grid — Rank & Loss Across τ" : title
        _make_plot([p1, p2]; title=ftitle, ncols=(ncols <= 0 ? 2 : ncols))
    end

    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# QFMICResult (QFM-04)
# =============================================================================

const _QFM_IC_PLOT_VIEWS = (:ic, :scree, :loss)

"""
    plot_result(ic::QFMICResult; view=:ic, ncols=0, title="", save_path=nothing)

Plot quantile factor selection criteria from [`select_qfm_factors`](@ref).

# Views
- `:ic` — check-loss `IC1`, `IC2`, `IC3` curves across `k = 0:r_max` (with vertical
  reference lines at selected ranks), CDG rank-minimization scree `sigma_sq` vs
  threshold `P_NT`, and check-function `loss` path.
- `:scree` — factor strength scree `sigma_sq` vs `P_NT` and check-function `loss`.
- `:loss` — average check-function `loss` path over `k = 0:r_max`.

# Keyword Arguments
- `view::Symbol = :ic` — exhibit view (`:ic`, `:scree`, or `:loss`)
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(ic::QFMICResult{T};
                     view::Symbol=:ic,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in _QFM_IC_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view :$view for QFMICResult. Valid views: $(_QFM_IC_PLOT_VIEWS)"))

    ks_full = collect(0:ic.r_max)
    panels = _PanelSpec[]

    if view === :ic
        id1 = _next_plot_id("qfmic_ic")
        data1 = _keyed_rows_json(ks_full, [
            "ic1" => Float64.(ic.IC1),
            "ic2" => Float64.(ic.IC2),
            "ic3" => Float64.(ic.IC3),
        ])
        s1 = _series_json(["IC1 (r=$(ic.r_IC1))", "IC2 (r=$(ic.r_IC2))", "IC3 (r=$(ic.r_IC3))"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2], _PLOT_SERIES[3]];
                          keys=["ic1", "ic2", "ic3"], dash=["", "5,3", "2,2"])
        sel_rs = unique([ic.r_IC1, ic.r_IC2, ic.r_IC3])
        refs1 = "[" * join(["{\"value\":$(_json(rv)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"4,3\",\"axis\":\"x\"}"
                            for rv in sel_rs], ",") * "]"
        js1 = _render_line_js(id1, data1, s1; ref_lines_json=refs1,
                              integer_x=true, xlabel="Factors k", ylabel="IC Value")
        push!(panels, _PanelSpec(id1, "Check-Loss Information Criteria", js1))
    end

    if view === :ic || view === :scree
        id2 = _next_plot_id("qfmic_scree")
        ks_sig = collect(1:ic.r_max)
        rows2 = [Pair{String,String}["x" => _json(ks_sig[j]), "y" => _json(ic.sigma_sq[j])]
                 for j in eachindex(ks_sig)]
        refs2 = isfinite(ic.threshold_PNT) ?
            "[{\"value\":$(_json(Float64(ic.threshold_PNT))),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]" : "[]"
        js2 = _render_vbar_js(id2, _json_array_of_objects(rows2);
                              bar_color=_PLOT_SERIES[1], ref_lines_json=refs2,
                              tip_label="k =", integer_x=true,
                              xlabel="Factor k", ylabel="Factor Strength (σ²)")
        push!(panels, _PanelSpec(id2, "CDG Rank Scree (r_rank=$(ic.r_rank), P_NT=$(_fmt(ic.threshold_PNT; digits=3)))", js2))
    end

    id3 = _next_plot_id("qfmic_loss")
    data3 = _keyed_rows_json(ks_full, ["loss" => Float64.(ic.loss)])
    s3 = _series_json(["Check Loss"], [_PLOT_SERIES[4]]; keys=["loss"])
    js3 = _render_line_js(id3, data3, s3; integer_x=true, xlabel="Factors k", ylabel="Mean Check Loss")
    push!(panels, _PanelSpec(id3, "Check-Function Loss Path", js3))

    ftitle = isempty(title) ?
        "QFM Factor Selection (τ=$(_fmt(ic.tau; digits=3)), r_rank=$(ic.r_rank), r_IC2=$(ic.r_IC2))" : title
    ncols_use = ncols <= 0 ? (length(panels) == 1 ? 1 : min(length(panels), 3)) : ncols
    p = _make_plot(panels; title=ftitle, ncols=ncols_use)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# QFMSpanningResult (QFM-05)
# =============================================================================

"""
    plot_result(s::QFMSpanningResult; max_bars=24, ncols=0, title="", save_path=nothing)

Plot PCA-vs-QFM factor spanning diagnostics from [`test_qfm_spanning`](@ref),
comparing per-factor OLS ``R^2`` against Koenker–Machado quantile ``R^1(\\tau)``
and showing canonical correlations across quantiles.

# Keyword Arguments
- `max_bars::Int = 24` — maximum `(τ, factor)` rows shown in the R² / R¹ bar chart (C7 note if capped)
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(s::QFMSpanningResult{T};
                     max_bars::Int=24,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    !isempty(s.taus) || throw(ArgumentError("Cannot plot an empty QFMSpanningResult"))
    perm = sortperm(s.taus)
    M = length(s.taus)

    all_rows = Vector{Pair{String,String}}[]
    for j in perm
        tau_lbl = "τ=$(_fmt(s.taus[j]; digits=2))"
        for k in 1:s.r_qfm[j]
            flag = s.unspanned[j][k] ? " *" : ""
            push!(all_rows, [
                "x" => _json("$(tau_lbl) F$k$(flag)"),
                "r2" => _json(s.ols_r2[j][k]),
                "r1" => _json(s.quantile_r1[j][k]),
            ])
        end
    end
    n_total = length(all_rows)
    n_show = min(n_total, max(1, max_bars))
    rows1 = all_rows[1:n_show]

    id1 = _next_plot_id("qspan_bar")
    s1 = _series_json(["OLS R²", "Quantile R¹"], [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["r2", "r1"])
    js1 = _render_bar_js(id1, _json_array_of_objects(rows1), s1;
                         mode="grouped", orientation="h", xlabel="R² / Pseudo-R¹", ylabel="")
    p1 = _PanelSpec(id1, _cap_title("Factor Spanning (* unspanned < $(_fmt(s.threshold; digits=2)))", n_show, n_total), js1)
    panels = _PanelSpec[p1]

    m_cc = maximum(length, s.cancor; init=0)
    if m_cc >= 1
        id2 = _next_plot_id("qspan_cc")
        if M >= 2
            taus_s = Float64[Float64(s.taus[j]) for j in perm]
            cc_rows = Vector{Pair{String,String}}[]
            for (pos, j) in enumerate(perm)
                row = Pair{String,String}["x" => _json(taus_s[pos])]
                ccj = s.cancor[j]
                for k in 1:m_cc
                    push!(row, "c$k" => _json(k <= length(ccj) ? Float64(ccj[k]) : NaN))
                end
                push!(cc_rows, row)
            end
            cc_names = ["Canonical Corr. $k" for k in 1:m_cc]
            s2 = _series_json(cc_names, _colors_for(cc_names); keys=["c$k" for k in 1:m_cc])
            js2 = _render_line_js(id2, _json_array_of_objects(cc_rows), s2;
                                  xlabel="Quantile τ", ylabel="Canonical Correlation")
        else
            cc1 = s.cancor[perm[1]]
            cc_rows = [Pair{String,String}["x" => _json("CC $k"), "cc" => _json(cc1[k])] for k in eachindex(cc1)]
            s2 = _series_json(["Canonical Corr."], [_PLOT_SERIES[3]]; keys=["cc"])
            js2 = _render_bar_js(id2, _json_array_of_objects(cc_rows), s2;
                                 mode="grouped", xlabel="Component", ylabel="Canonical Correlation")
        end
        push!(panels, _PanelSpec(id2, "Canonical Correlations (r_pca=$(s.r_pca))", js2))
    end

    ftitle = isempty(title) ?
        "PCA-vs-QFM Factor Spanning (r_pca=$(s.r_pca), threshold=$(_fmt(s.threshold; digits=2)))" : title
    ncols_use = ncols <= 0 ? min(length(panels), 2) : ncols
    p = _make_plot(panels; title=ftitle, ncols=ncols_use,
                   note=_cap_note("factor-quantile pairs", n_show, n_total, "max_bars"))
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# QFMLoadingConstancyTest (QFM-05)
# =============================================================================

"""
    plot_result(t::QFMLoadingConstancyTest; ncols=0, title="", save_path=nothing)

Plot the bootstrap null distribution of the quantile loading constancy test
[`test_qfm_loading_constancy`](@ref) (`t.boot_stats`) with a vertical reference
line at the observed projection residual statistic `t.statistic` (or a summary
bar chart if `t.boot_stats` is empty).

# Keyword Arguments
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(t::QFMLoadingConstancyTest{T};
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    bs = Float64[Float64(v) for v in t.boot_stats if isfinite(v)]
    id = _next_plot_id("qconst")

    js = if !isempty(bs)
        bins_json = _histogram_bins(bs; density=true)
        has_spread = length(bs) >= 2 && Statistics.std(bs) > 1e-10
        dens_json = has_spread ? _kde_line_json(bs) : "[]"
        s_json = has_spread ?
            _series_json(["Bootstrap Null", "KDE"], [_PLOT_SERIES[1], _PLOT_SERIES[2]]) :
            _series_json(["Bootstrap Null"], [_PLOT_SERIES[1]])
        refs_json = isfinite(t.statistic) ?
            "[{\"value\":$(_json(Float64(t.statistic))),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\",\"axis\":\"x\"}]" : "[]"
        _render_histogram_js(id, bins_json, s_json;
                             density_json=dens_json, ref_lines_json=refs_json,
                             xlabel="Projection Residual Norm²", ylabel="Density")
    else
        rows = [
            Pair{String,String}["x" => _json("Statistic S"), "val" => _json(t.statistic)],
            Pair{String,String}["x" => _json("p-value"), "val" => _json(t.pvalue)],
        ]
        s_json = _series_json(["Test Summary"], [_PLOT_SERIES[1]]; keys=["val"])
        _render_bar_js(id, _json_array_of_objects(rows), s_json;
                       mode="grouped", orientation="h", xlabel="Value", ylabel="")
    end

    ptitle = "S = $(_fmt(t.statistic; digits=4)), p = $(_fmt(t.pvalue; digits=4)) ($(t.bootstrap), B=$(t.n_boot))"
    ftitle = isempty(title) ?
        "QFM Loading Constancy Test (τ₁=$(_fmt(t.tau1; digits=2)) vs τ₂=$(_fmt(t.tau2; digits=2)))" : title
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle, ncols=(ncols <= 0 ? 1 : ncols))
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# QuantileFactorPanelModel (QFM-06)
# =============================================================================

const _QFM_PANEL_PLOT_VIEWS = (:coef, :factors, :loadings)

"""
    plot_result(m::QuantileFactorPanelModel; view=:coef, conf_level=DEFAULT_CI_MICRO,
                max_factors=5, max_vars=20, ncols=0, title="", save_path=nothing)

Plot a panel quantile regression with interactive quantile factor effects
([`QuantileFactorPanelModel`](@ref)).

# Views
- `:coef` — horizontal dot-and-whisker coefficient plot (`m.beta` with confidence
  intervals from `StatsAPI.confint(m; level=conf_level)`), plus a unit-slope
  box-plot panel when `m.slope == :heterogeneous`.
- `:factors` — time series of extracted interactive quantile factors `m.factors`.
- `:loadings` — horizontal grouped bar chart of unit factor loadings `m.loadings`.

# Keyword Arguments
- `view::Symbol = :coef` — exhibit view (`:coef`, `:factors`, or `:loadings`)
- `conf_level::Real = DEFAULT_CI_MICRO` — confidence level in `(0, 1)` for `:coef` intervals (default `0.90`)
- `max_factors::Int = 5` — maximum number of factors shown in `:factors`/`:loadings` (C7 note if capped)
- `max_vars::Int = 20` — maximum number of cross-sectional units shown in `:loadings` (C7 note if capped)
- `ncols::Int = 0` — number of grid columns (`0` = auto)
- `title::String = ""` — custom figure title (`""` = auto-generated)
- `save_path::Union{AbstractString,Nothing} = nothing` — optional output HTML path
"""
function plot_result(m::QuantileFactorPanelModel{T};
                     view::Symbol=:coef,
                     conf_level::Real=DEFAULT_CI_MICRO,
                     max_factors::Int=5,
                     max_vars::Int=20,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in _QFM_PANEL_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view :$view for QuantileFactorPanelModel. Valid views: $(_QFM_PANEL_PLOT_VIEWS)"))
    lv = _validate_conf_level(conf_level)

    p = if view === :coef
        ci = StatsAPI.confint(m; level=lv)
        rows = String[]
        for j in eachindex(m.beta)
            push!(rows, "{\"name\":$(_json(m.varnames[j])),\"effect\":$(_json(m.beta[j])),\"ci_lo\":$(_json(ci[j, 1])),\"ci_hi\":$(_json(ci[j, 2]))}")
        end
        id1 = _next_plot_id("qpan_coef")
        js1 = _render_coef_plot_js(id1, "[" * join(rows, ",\n") * "]";
                                   color=_PLOT_SERIES[1], ref_value=0,
                                   xlabel="Coefficient (τ=$(_fmt(m.tau; digits=2)))", ylabel="")
        pct = _ci_pct(lv)
        slope_lbl = m.slope === :heterogeneous ? "Mean Group Slopes" : "Slope Coefficients"
        panels = _PanelSpec[_PanelSpec(id1, "$(slope_lbl) ($(pct)% CI)", js1)]

        if m.slope === :heterogeneous && size(m.beta_i, 1) >= 1 && size(m.beta_i, 2) == length(m.varnames)
            id2 = _next_plot_id("qpan_het")
            cols_i = [m.beta_i[:, j] for j in 1:size(m.beta_i, 2)]
            js2 = _render_box_js(id2, _boxes_json(m.varnames, cols_i);
                                 orientation=:h, xlabel="Unit Slope βᵢ(τ)", ylabel="")
            push!(panels, _PanelSpec(id2, "Unit-Specific Slope Distribution (N=$(m.n_units))", js2))
        end

        ftitle = isempty(title) ?
            "Interactive Quantile Factor Panel (τ=$(_fmt(m.tau; digits=2)), r=$(m.r), $(m.slope))" : title
        _make_plot(panels; title=ftitle, ncols=(ncols <= 0 ? length(panels) : ncols))
    elseif view === :factors
        T_obs, r = size(m.factors)
        n_fac = min(r, max(1, max_factors))
        fac_names = ["Factor $k" for k in 1:n_fac]
        id = _next_plot_id("qpan_fac")
        data_json = _timeseries_data_json(m.factors[:, 1:n_fac], fac_names)
        s_json = _series_json(fac_names, _colors_for(fac_names); keys=["v$k" for k in 1:n_fac])
        refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
        js = _render_line_js(id, data_json, s_json; ref_lines_json=refs,
                             integer_x=true, xlabel="Period", ylabel="Factor Value")
        ftitle = isempty(title) ?
            "Interactive Quantile Panel Factors (τ=$(_fmt(m.tau; digits=2)), r=$(m.r))" : title
        _make_plot([_PanelSpec(id, _cap_title("Extracted Panel Factors", n_fac, r), js)];
                   title=ftitle, ncols=(ncols <= 0 ? 1 : ncols),
                   note=_cap_note("factors", n_fac, r, "max_factors"))
    else
        # :loadings
        N, r = size(m.loadings)
        shown_u = min(N, max(1, max_vars))
        n_fac = min(r, max(1, max_factors))
        fac_names = ["Factor $k" for k in 1:n_fac]
        rows = Vector{Pair{String,String}}[]
        for i in 1:shown_u
            row = Pair{String,String}["x" => _json("Unit $i")]
            for k in 1:n_fac
                push!(row, "f$k" => _json(m.loadings[i, k]))
            end
            push!(rows, row)
        end
        id = _next_plot_id("qpan_load")
        s_json = _series_json(fac_names, _colors_for(fac_names); keys=["f$k" for k in 1:n_fac])
        js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                            mode="grouped", orientation="h", xlabel="Loading λᵢ(τ)", ylabel="")
        note_u = _cap_note("units", shown_u, N, "max_vars")
        note_f = _cap_note("factors", n_fac, r, "max_factors")
        note = isempty(note_u) ? note_f : (isempty(note_f) ? note_u : note_u * " " * note_f)
        ftitle = isempty(title) ?
            "Interactive Quantile Panel Loadings (τ=$(_fmt(m.tau; digits=2)), r=$(m.r))" : title
        _make_plot([_PanelSpec(id, _cap_title("Unit Factor Loadings", shown_u, N), js)];
                   title=ftitle, ncols=(ncols <= 0 ? 1 : ncols), note=note)
    end

    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# Quantile VAR & Quantile FAVAR (#968 / PDES-06)
# =============================================================================

"""
    plot_result(m::QuantileVARModel; eq=1, var=nothing, conf_level=DEFAULT_CI_MACRO,
                ncols=0, title="", save_path=nothing)

Plot quantile-varying structural coefficients ``B(\\tau)`` with confidence ribbons
across quantile levels ``\\tau`` for equation `var` / `eq` of a [`QuantileVARModel`](@ref).
"""
function plot_result(m::QuantileVARModel{T}; eq::Union{Integer,AbstractString,Symbol}=1,
                     var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    eq_idx = _resolve_var(var === nothing ? eq : var, m.varnames)
    k = 1 + length(m.varnames) * m.p
    rnames = String["Intercept"]
    for lag in 1:m.p, vn in m.varnames
        push!(rnames, "$(vn)(t-$(lag))")
    end
    shown = min(length(rnames), k, 12)
    cap_note = _cap_note("regressors", shown, length(rnames))
    z = quantile(Normal(), 0.5 + Float64(conf_level) / 2.0)
    nq = length(m.taus)

    panels = _PanelSpec[]
    b_json = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(_PLOT_SERIES[1])),\"alpha\":0.16,\"name\":\"$(round(Int, 100 * conf_level))% CI\"}]"
    s_json = _series_json(["Estimate"], [_PLOT_SERIES[1]]; keys=["val"])
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"

    for j in 1:shown
        rows = Vector{Pair{String,String}}[]
        for qi in 1:nq
            est = Float64(m.B_list[qi][j, eq_idx])
            se = qi <= length(m.se_list) && j <= size(m.se_list[qi], 1) ?
                Float64(m.se_list[qi][j, eq_idx]) : 0.0
            push!(rows, Pair{String,String}[
                "x" => _json(Float64(m.taus[qi])),
                "val" => _json(est),
                "lo" => _json(est - z * abs(se)),
                "hi" => _json(est + z * abs(se)),
            ])
        end
        id = _next_plot_id("qvar_coef")
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             bands_json=b_json, ref_lines_json=refs,
                             xlabel="Quantile (τ)", ylabel="Coefficient")
        push!(panels, _PanelSpec(id, rnames[j], js))
    end

    ftitle = isempty(title) ? "Quantile VAR Coefficients — $(m.varnames[eq_idx])" : title
    sub = "p = $(m.p), τ ∈ [$(round(minimum(m.taus); digits=2)), $(round(maximum(m.taus); digits=2))]"
    p = _make_plot(panels; title=ftitle, subtitle=sub, ncols=ncols, note=cap_note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(m::QuantileFAVAR; view=:factors, var=nothing, eq=1,
                conf_level=DEFAULT_CI_MACRO, ncols=0, title="", save_path=nothing)

Plot extracted quantile-specific factors (`:factors`) or quantile-VAR coefficients
(`:coefficients`) from a [`QuantileFAVAR`](@ref).
"""
function plot_result(m::QuantileFAVAR{T}; view::Symbol=:factors,
                     var::Union{Integer,AbstractString,Symbol,Nothing}=nothing, eq::Union{Integer,AbstractString,Symbol}=1,
                     conf_level::Real=DEFAULT_CI_MACRO, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:factors, :coefficients) ||
        throw(ArgumentError("view must be :factors or :coefficients, got :$view"))
    if view === :coefficients
        ft = isempty(title) ? "Quantile FAVAR Coefficients" : title
        return plot_result(m.qvar; eq=eq, var=var, conf_level=conf_level,
                           ncols=ncols, title=ft, save_path=save_path)
    end

    nq = min(length(m.taus), length(m.factors_list), 6)
    q_cap = _cap_note("quantiles", nq, length(m.taus))
    n_fac = min(m.n_factors, 9)
    f_cap = _cap_note("factors", n_fac, m.n_factors)
    q_names = ["τ = $(_fmt(m.taus[qi]; digits=2))" for qi in 1:nq]
    keys = ["q$qi" for qi in 1:nq]
    cols = _colors_for(q_names)
    s_json = _series_json(q_names, cols; keys=keys)
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"

    Tn = isempty(m.factors_list) ? 0 : size(m.factors_list[1], 1)
    panels = _PanelSpec[]
    for fi in 1:n_fac
        rows = Vector{Pair{String,String}}[]
        for t in 1:Tn
            row = Pair{String,String}["x" => _json(t)]
            for qi in 1:nq
                push!(row, keys[qi] => _json(m.factors_list[qi][t, fi]))
            end
            push!(rows, row)
        end
        id = _next_plot_id("qfavar_f")
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             ref_lines_json=refs, integer_x=true,
                             xlabel="Period", ylabel="Factor")
        push!(panels, _PanelSpec(id, "Factor $fi", js))
    end

    note = isempty(q_cap) ? f_cap : (isempty(f_cap) ? q_cap : q_cap * " " * f_cap)
    ftitle = isempty(title) ? "Quantile FAVAR Extracted Factors" : title
    p = _make_plot(panels; title=ftitle, ncols=ncols, note=note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(m::VBQuantileFAVARPosterior; view=:factors, var=nothing, eq=1,
                conf_level=DEFAULT_CI_MACRO, ncols=0, title="", save_path=nothing)

Plot variational Bayes posterior mean factor paths (`:factors`, with credible bands
when plotting a single quantile) or quantile-VAR coefficients (`:coefficients`) from a
[`VBQuantileFAVARPosterior`](@ref).
"""
function plot_result(m::VBQuantileFAVARPosterior{T}; view::Symbol=:factors,
                     var::Union{Integer,AbstractString,Symbol,Nothing}=nothing, eq::Union{Integer,AbstractString,Symbol}=1,
                     conf_level::Real=DEFAULT_CI_MACRO, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:factors, :coefficients) ||
        throw(ArgumentError("view must be :factors or :coefficients, got :$view"))
    if view === :coefficients
        ft = isempty(title) ? "VB Quantile FAVAR Coefficients" : title
        return plot_result(m.qvar; eq=eq, var=var, conf_level=conf_level,
                           ncols=ncols, title=ft, save_path=save_path)
    end

    nq = min(length(m.taus), length(m.factors_mean), 6)
    q_cap = _cap_note("quantiles", nq, length(m.taus))
    n_fac = min(m.n_factors, 9)
    f_cap = _cap_note("factors", n_fac, m.n_factors)
    q_names = ["τ = $(_fmt(m.taus[qi]; digits=2))" for qi in 1:nq]
    keys = ["q$qi" for qi in 1:nq]
    cols = _colors_for(q_names)
    s_json = _series_json(q_names, cols; keys=keys)
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    show_ci = nq == 1 && !isempty(m.factor_cov)
    z = quantile(Normal(), 0.5 + Float64(conf_level) / 2.0)
    b_json = show_ci ?
        "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(cols[1])),\"alpha\":0.16,\"name\":\"$(round(Int, 100 * conf_level))% CI\"}]" :
        "[]"

    Tn = isempty(m.factors_mean) ? 0 : size(m.factors_mean[1], 1)
    panels = _PanelSpec[]
    for fi in 1:n_fac
        rows = Vector{Pair{String,String}}[]
        for t in 1:Tn
            row = Pair{String,String}["x" => _json(t)]
            for qi in 1:nq
                push!(row, keys[qi] => _json(m.factors_mean[qi][t, fi]))
            end
            if show_ci
                fval = Float64(m.factors_mean[1][t, fi])
                fc = m.factor_cov[1]
                v_cov = t <= size(fc, 1) && fi <= size(fc, 2) ? max(0.0, Float64(fc[t, fi, fi])) : 0.0
                se = sqrt(v_cov)
                push!(row, "lo" => _json(fval - z * se), "hi" => _json(fval + z * se))
            end
            push!(rows, row)
        end
        id = _next_plot_id("vbqfavar_f")
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             bands_json=b_json, ref_lines_json=refs, integer_x=true,
                             xlabel="Period", ylabel="Factor")
        push!(panels, _PanelSpec(id, "Factor $fi", js))
    end

    note = isempty(q_cap) ? f_cap : (isempty(f_cap) ? q_cap : q_cap * " " * f_cap)
    ftitle = isempty(title) ? "VB Quantile FAVAR Extracted Factors" : title
    p = _make_plot(panels; title=ftitle, ncols=ncols, note=note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
