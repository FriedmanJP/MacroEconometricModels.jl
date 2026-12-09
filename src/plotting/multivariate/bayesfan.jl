# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
PLT-28 — Bayesian nested-fan band upgrades. Routes the Bayesian IRF/FEVD/HD results
(and the new `BayesianDSGESimulation`) through the frozen `_render_fan_js` primitive so
**every** posterior quantile band renders (audit M23 — the old plots drew only the
outermost pair, or, for FEVD/HD, discarded the quantiles entirely). The central line
honours a live `stat=:median/:mean` kwarg (C4); an opt-in `draws=` overlays up to 200
subsampled posterior paths (C7). All quantile-column bookkeeping is done by the shared
`_fan_data_json`/`_fan_bands_json` converters in `helpers.jl` (A6).
"""

# =============================================================================
# Lane-local fan-panel assembly (A5 — a documented `_`-prefixed helper in the lane's
# own file; NOT a helpers.jl converter). Two paths: the default nested fan via
# `_render_fan_js`, and — when `draws>0` and a draw field is present — a line-renderer
# path that overlays the subsampled individual paths (the fan renderer cannot host an
# extra spaghetti series).
# =============================================================================

const _BAYES_DRAW_CAP = 200

# The true posterior-median central line: the 0.5-quantile column of `qmat` (T×nq) when
# that level is present in `levels`, else `fallback` (some result types store only a
# mean point estimate). Keeps `stat=:median` honest even when the stored `point_estimate`
# is the posterior mean (BayesianImpulseResponse defaults to `point_estimate=:mean`).
function _median_from_quantiles(qmat::AbstractMatrix, levels::AbstractVector,
                                fallback::AbstractVector)
    midx = findfirst(l -> isapprox(Float64(l), 0.5; atol=1e-8), levels)
    midx === nothing ? fallback : Float64[Float64(v) for v in @view qmat[:, midx]]
end

# Subsample the rows of an `n_draws × H` path matrix to at most `_BAYES_DRAW_CAP`,
# returning the drawn sub-matrix and the original draw count (0 ⇒ nothing to overlay).
function _subsample_draw_paths(paths::AbstractMatrix, requested::Int)
    nd = size(paths, 1)
    nd == 0 && return (paths[1:0, :], 0)
    keep = min(nd, requested, _BAYES_DRAW_CAP)
    keep <= 0 && return (paths[1:0, :], nd)
    step = max(1, cld(nd, keep))
    idx = collect(1:step:nd)
    length(idx) > keep && (idx = idx[1:keep])
    (paths[idx, :], nd)
end

# data_json rows `{x, q1..qk, med, d1..dm}` for the draws (line-renderer) path: nested
# band bounds (sorted like `_fan_data_json`), the central line, and one key per drawn
# posterior path. `paths_sub` is `m × H` (already subsampled).
function _bayes_draws_data_json(xs::AbstractVector, qmat::AbstractMatrix,
                                levels::AbstractVector, central::AbstractVector,
                                paths_sub::AbstractMatrix)
    Hn, nq = size(qmat)
    perm = sortperm(Float64[Float64(l) for l in levels])
    m = size(paths_sub, 1)
    rows = Vector{Pair{String,String}}[]
    for t in 1:Hn
        row = Pair{String,String}["x" => _json(xs[t])]
        for (ci, j) in enumerate(perm)
            push!(row, "q$ci" => _json(qmat[t, j]))
        end
        push!(row, "med" => _json(central[t]))
        for d in 1:m
            push!(row, "d$d" => _json(paths_sub[d, t]))
        end
        push!(rows, row)
    end
    _json_array_of_objects(rows)
end

# Nested-band specs `{lo_key,hi_key,name,alpha,color}` for the LINE renderer (which
# legends on `name`, unlike the fan renderer's `label`). Mirrors `_fan_bands_json`.
function _fan_bands_named_json(levels::AbstractVector; color::String=_PLOT_SERIES[1],
                               alpha_min::Real=0.12, alpha_max::Real=0.35)
    ls = sort(Float64[Float64(l) for l in levels])
    k = length(ls)
    npairs = fld(k, 2)
    parts = String[]
    for i in 1:npairs
        lo = ls[i]; hi = ls[k + 1 - i]
        lo ≈ hi && continue
        frac = npairs == 1 ? 1.0 : (i - 1) / (npairs - 1)
        alpha = alpha_min + frac * (alpha_max - alpha_min)
        label = "$(round(Int, lo * 100))–$(round(Int, hi * 100))%"
        push!(parts, "{\"lo_key\":$(_json("q$i")),\"hi_key\":$(_json("q$(k + 1 - i)"))," *
            "\"name\":$(_json(label)),\"alpha\":$(_json(alpha)),\"color\":$(_json(color))}")
    end
    "[" * join(parts, ",") * "]"
end

# Build one Bayesian fan panel. `qmat` is H×nq, `levels` the nq quantile levels,
# `central` the length-H central line, `draw_paths` an `n_draws × H` matrix or `nothing`.
# Returns `(_PanelSpec, note::String)` — the note carries any draw-cap surfaced in the
# figure (C7). `xs` are the x-axis positions (0-based horizons for IRF, 1-based for HD).
function _bayes_fan_panel(prefix::String, ptitle::String, xs::AbstractVector,
                          qmat::AbstractMatrix, levels::AbstractVector,
                          central::AbstractVector, central_label::String,
                          draw_paths, requested_draws::Int;
                          xlabel::String, ylabel::String,
                          y_domain::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                          integer_x::Bool=true,
                          x_ticks_json::String="null",
                          regions_json::String="[]")
    id = _next_plot_id(prefix)
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    eff_int_x = integer_x && x_ticks_json == "null"
    if requested_draws > 0 && draw_paths !== nothing
        paths_sub, nd = _subsample_draw_paths(draw_paths, requested_draws)
        if size(paths_sub, 1) > 0
            m = size(paths_sub, 1)
            data = _bayes_draws_data_json(xs, qmat, levels, central, paths_sub)
            names = String[central_label]
            colors = String[_PLOT_SERIES[1]]
            keys = String["med"]
            dash = String[""]
            for d in 1:m
                push!(names, d == 1 ? "Posterior draws" : "")
                push!(colors, "#c7c7c7"); push!(keys, "d$d"); push!(dash, "")
            end
            s_json = _series_json(names, colors; keys=keys, dash=dash)
            bands = _fan_bands_named_json(levels)
            js = _render_line_js(id, data, s_json; bands_json=bands, ref_lines_json=refs,
                                 regions_json=regions_json, x_ticks_json=x_ticks_json,
                                 integer_x=eff_int_x, y_domain=y_domain,
                                 xlabel=xlabel, ylabel=ylabel)
            note = _cap_title(ptitle, m, nd)  # "<title> (m of nd)" when subsampled
            ptitle2 = m < nd ? "$(ptitle) — $(m)/$(nd) draws" : "$(ptitle) — $(m) draws"
            return (_PanelSpec(id, ptitle2, js), _cap_note("draws", m, nd, "draws"))
        end
    end
    fan_data = _fan_data_json(qmat, levels, central; xvals=xs)
    fan_bands = _fan_bands_json(levels)
    js = _render_fan_js(id, fan_data, fan_bands; central_label=central_label,
                        ref_lines_json=refs, regions_json=regions_json,
                        x_ticks_json=x_ticks_json, integer_x=eff_int_x,
                        y_domain=y_domain, xlabel=xlabel, ylabel=ylabel)
    (_PanelSpec(id, ptitle, js), "")
end

# =============================================================================
# BayesianDSGESimulation (NEW dispatch — no prior plot; lives here to keep models.jl
# untouched by this lane). quantiles: T×n_vars×nq; point_estimate: T×n_vars (median);
# all_paths: n_draws×T×n_vars.
# =============================================================================

"""
    plot_result(sim::BayesianDSGESimulation; var=nothing, stat=:median, draws=0,
                max_panels=12, ncols=0, title="", save_path=nothing)

Plot a Bayesian DSGE posterior simulation as nested credible fans, one panel per
variable. All quantile bands in `sim.quantile_levels` render (PLT-28). `stat` selects
the central line (`:median` = `sim.point_estimate`, `:mean` = mean of `sim.all_paths`);
`draws>0` overlays up to 200 subsampled posterior paths from `all_paths`. `var` selects
one variable by `Int` or name (`sim.variables`); otherwise up to `max_panels` variables
are drawn, with any cap surfaced in a figure note (plotrule C7).
"""
function plot_result(sim::BayesianDSGESimulation{T};
                     var::Union{Int,String,Nothing}=nothing,
                     stat::Symbol=:median, draws::Int=0, max_panels::Int=12, ncols::Int=0,
                     title::String="", save_path::Union{String,Nothing}=nothing) where {T}
    stat in (:median, :mean) ||
        throw(ArgumentError("stat must be :median or :mean, got :$stat"))
    Tn = size(sim.point_estimate, 1)
    n_vars = length(sim.variables)
    levels = sim.quantile_levels
    xs = collect(1:Tn)
    central_label = stat === :mean ? "Mean" : "Median"

    if var === nothing
        shown = min(n_vars, max_panels)
        vars_to_plot = collect(1:shown)
        cap_note = _cap_note("variables", shown, n_vars, "max_panels")
    else
        vars_to_plot = [_resolve_var(var, sim.variables)]
        cap_note = ""
    end

    panels = _PanelSpec[]
    draw_note = ""
    for vi in vars_to_plot
        qmat = sim.quantiles[1:Tn, vi, :]                    # T×nq
        central = if stat === :mean
            vec(sum(@view(sim.all_paths[:, 1:Tn, vi]), dims=1)) ./ max(size(sim.all_paths, 1), 1)
        else
            _median_from_quantiles(qmat, levels, sim.point_estimate[1:Tn, vi])
        end
        draw_paths = draws > 0 ? sim.all_paths[:, 1:Tn, vi] : nothing
        panel, n = _bayes_fan_panel("bsim", sim.variables[vi], xs, qmat, levels,
                                    central, central_label, draw_paths, draws;
                                    integer_x=true, xlabel="Period", ylabel="Value")
        push!(panels, panel)
        isempty(draw_note) && (draw_note = n)
    end

    note = isempty(cap_note) ? draw_note :
           (isempty(draw_note) ? cap_note : cap_note * " " * draw_note)
    if isempty(title)
        title = "Bayesian DSGE Simulation ($(central_label))"
    end
    p = _make_plot(panels; title=title, ncols=ncols, note=note)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# TVPVARPosterior, MFVARPosterior & GLPHyperparameters (#968 / PDES-06)
# =============================================================================

function _fan_from_draw_matrix(mat::AbstractMatrix, bands, stat::Symbol)
    nd, Tn = size(mat)
    lvls = Float64[0.5]
    for b in bands
        fb = Float64(b)
        0.0 < fb < 1.0 || throw(ArgumentError("band level must be in (0, 1), got $b"))
        push!(lvls, 0.5 - 0.5 * fb, 0.5 + 0.5 * fb)
    end
    levels = sort!(unique!(lvls))
    nq = length(levels)
    qmat = Matrix{Float64}(undef, Tn, nq)
    central = Vector{Float64}(undef, Tn)
    for t in 1:Tn
        col = Float64[Float64(mat[d, t]) for d in 1:nd if isfinite(mat[d, t])]
        if isempty(col)
            fill!(view(qmat, t, :), NaN)
            central[t] = NaN
        else
            for (qi, lv) in enumerate(levels)
                qmat[t, qi] = quantile(col, lv)
            end
            central[t] = stat === :mean ? mean(col) : quantile(col, 0.5)
        end
    end
    return qmat, levels, central
end

function _resolve_fan_vars(var, vars, names::Vector{String})
    sel = var !== nothing ? var : vars
    sel === nothing && return collect(1:length(names))
    sel isa AbstractVector && return Int[_resolve_var(v, names) for v in sel]
    return Int[_resolve_var(sel, names)]
end

function _align_fan_dates(dates, shade, xs::AbstractVector{Int}, Tn::Int)
    dlabels = nothing
    if dates !== nothing
        length(dates) >= Tn || throw(ArgumentError(
            "dates length ($(length(dates))) must be >= sample length ($Tn)"))
        dlabels = String[String(d) for d in dates[(end - Tn + 1):end]]
    end
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    regions_json = _resolve_shade_regions(shade, xs, dlabels)
    return dlabels, x_ticks_json, regions_json
end

"""
    plot_result(post::TVPVARPosterior; view=:volatility, var=nothing, vars=nothing,
                stat=:median, bands=(0.68, 0.90), draws=0, dates=nothing,
                shade=nothing, ncols=0, title="", save_path=nothing)

Plot posterior draws from a time-varying-parameter VAR ([`TVPVARPosterior`](@ref)):
- `:volatility` (default): stochastic volatility SD ``\\exp(h_{i,t}/2)`` fans per variable.
- `:coefficients`: time-varying coefficient fans for equation `var` (default 1, capped at 9).

# Keyword Arguments
- `view::Symbol=:volatility`: `:volatility` or `:coefficients`.
- `var=nothing` / `vars=nothing`: single or multiple variable selectors.
- `stat::Symbol=:median`: central tendency summary (`:median` or `:mean`).
- `bands::Tuple=(0.68, 0.90)`: nested posterior credible band coverage levels in `(0, 1)`.
- `draws::Int=0`: number of individual posterior trajectory draws to overlay (`0` disables).
- `dates::Union{AbstractVector,Nothing}=nothing`: optional x-axis date labels.
- `shade::Union{AbstractVector,Nothing}=nothing`: optional shaded x-axis intervals.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{String,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(post::TVPVARPosterior{T}; view::Symbol=:volatility,
                     var=nothing, vars=nothing, stat::Symbol=:median,
                     bands::Tuple=(0.68, 0.90), draws::Int=0,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{String,Nothing}=nothing) where {T}
    view in (:volatility, :coefficients) ||
        throw(ArgumentError("view must be :volatility or :coefficients, got :$view"))
    stat in (:median, :mean) ||
        throw(ArgumentError("stat must be :median or :mean, got :$stat"))

    Tn = post.T_eff
    xs = collect(1:Tn)
    central_label = stat === :mean ? "Mean" : "Median"
    dlabels, x_ticks_json, regions_json = _align_fan_dates(dates, shade, xs, Tn)
    xlab = dlabels === nothing ? "Period" : "Date"

    panels = _PanelSpec[]
    cap_note = ""
    draw_note = ""
    if view === :volatility
        vidxs = _resolve_fan_vars(var, vars, post.varnames)
        shown = min(length(vidxs), 9)
        vshow = vidxs[1:shown]
        cap_note = _cap_note("variables", shown, length(vidxs), "var")
        for vi in vshow
            sd_draws = exp.(0.5 .* @view(post.H_draws[:, 1:Tn, vi]))
            qmat, lvls, cent = _fan_from_draw_matrix(sd_draws, bands, stat)
            pnl, dn = _bayes_fan_panel("tvp_vol", "$(post.varnames[vi]) (SD)", xs,
                                       qmat, lvls, cent, central_label, sd_draws, draws;
                                       xlabel=xlab, ylabel="Std. Dev.",
                                       integer_x=(dlabels === nothing),
                                       x_ticks_json=x_ticks_json, regions_json=regions_json)
            push!(panels, pnl)
            isempty(draw_note) && (draw_note = dn)
        end
        isempty(title) && (title = "TVP-VAR Stochastic Volatility ($(central_label))")
    else
        eq_idx = var === nothing ? 1 : _resolve_var(var, post.varnames)
        k_eq = 1 + post.n * post.p
        offset = (eq_idx - 1) * k_eq
        p_names = String["Intercept"]
        for lag in 1:post.p, vn in post.varnames
            push!(p_names, "$(vn)(t-$(lag))")
        end
        shown = min(k_eq, 9)
        cap_note = _cap_note("parameters", shown, k_eq)
        for j in 1:shown
            pdraws = @view(post.B_draws[:, 1:Tn, offset + j])
            qmat, lvls, cent = _fan_from_draw_matrix(pdraws, bands, stat)
            pnl, dn = _bayes_fan_panel("tvp_coef", p_names[j], xs,
                                       qmat, lvls, cent, central_label, pdraws, draws;
                                       xlabel=xlab, ylabel="Coefficient",
                                       integer_x=(dlabels === nothing),
                                       x_ticks_json=x_ticks_json, regions_json=regions_json)
            push!(panels, pnl)
            isempty(draw_note) && (draw_note = dn)
        end
        isempty(title) && (title = "TVP-VAR Coefficients: $(post.varnames[eq_idx]) ($(central_label))")
    end

    note = isempty(cap_note) ? draw_note :
           (isempty(draw_note) ? cap_note : cap_note * " " * draw_note)
    p = _make_plot(panels; title=title, ncols=ncols, note=note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(post::MFVARPosterior; var=nothing, vars=nothing, stat=:median,
                bands=(0.68, 0.90), draws=0, dates=nothing, shade=nothing,
                ncols=0, title="", save_path=nothing)

Plot latent high-frequency posterior path fans from [`MFVARPosterior`](@ref).
Defaults to the low-frequency series indexed in `post.low_freq` (or all variables if empty).

# Keyword Arguments
- `var=nothing` / `vars=nothing`: single or multiple variable selectors.
- `stat::Symbol=:median`: central tendency summary (`:median` or `:mean`).
- `bands::Tuple=(0.68, 0.90)`: nested posterior credible band coverage levels in `(0, 1)`.
- `draws::Int=0`: number of individual posterior trajectory draws to overlay (`0` disables).
- `dates::Union{AbstractVector,Nothing}=nothing`: optional x-axis date labels.
- `shade::Union{AbstractVector,Nothing}=nothing`: optional shaded x-axis intervals.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{String,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(post::MFVARPosterior{T}; var=nothing, vars=nothing,
                     stat::Symbol=:median, bands::Tuple=(0.68, 0.90), draws::Int=0,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{String,Nothing}=nothing) where {T}
    stat in (:median, :mean) ||
        throw(ArgumentError("stat must be :median or :mean, got :$stat"))
    Tn = post.T_hf
    xs = collect(1:Tn)
    central_label = stat === :mean ? "Mean" : "Median"
    dlabels, x_ticks_json, regions_json = _align_fan_dates(dates, shade, xs, Tn)
    xlab = dlabels === nothing ? "High-Freq Period" : "Date"

    default_idx = isempty(post.low_freq) ? collect(1:post.n) : copy(post.low_freq)
    vidxs = (var === nothing && vars === nothing) ? default_idx :
            _resolve_fan_vars(var, vars, post.varnames)
    shown = min(length(vidxs), 9)
    cap_note = _cap_note("variables", shown, length(vidxs), "var")

    panels = _PanelSpec[]
    draw_note = ""
    for vi in vidxs[1:shown]
        zdraws = @view(post.Z_draws[:, 1:Tn, vi])
        qmat, lvls, cent = _fan_from_draw_matrix(zdraws, bands, stat)
        pnl, dn = _bayes_fan_panel("mf_z", post.varnames[vi], xs,
                                   qmat, lvls, cent, central_label, zdraws, draws;
                                   xlabel=xlab, ylabel="Latent Value",
                                   integer_x=(dlabels === nothing),
                                   x_ticks_json=x_ticks_json, regions_json=regions_json)
        push!(panels, pnl)
        isempty(draw_note) && (draw_note = dn)
    end

    note = isempty(cap_note) ? draw_note :
           (isempty(draw_note) ? cap_note : cap_note * " " * draw_note)
    isempty(title) && (title = "MF-VAR Latent High-Frequency State ($(central_label))")
    agg_str = isempty(post.aggregation) ? "" : " — aggregation: " * join(string.(post.aggregation), ", ")
    sub = "Ratio $(post.freq_ratio):1$(agg_str)"
    p = _make_plot(panels; title=title, subtitle=sub, ncols=ncols, note=note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(r::GLPHyperparameters; title="", save_path=nothing)

Plot the selected Giannone–Lenza–Primiceri hierarchical prior hyperparameters ([`GLPHyperparameters`](@ref))
as a horizontal bar chart with log marginal likelihood comparison in the subtitle.
"""
function plot_result(r::GLPHyperparameters{T}; title::String="",
                     save_path::Union{String,Nothing}=nothing) where {T}
    h = r.hyper
    cats = String["τ (tightness)", "λ (sum-of-coef)", "μ (dummy obs)",
                  "decay (lag)", "ω (covariance)"]
    vals = Float64[h.tau, h.lambda, h.mu, h.decay, h.omega]
    rows = Vector{Pair{String,String}}[
        Pair{String,String}["x" => _json(cats[i]), "v" => _json(vals[i])] for i in eachindex(cats)
    ]
    id = _next_plot_id("glp_hp")
    s_json = _series_json(["Hyperparameter"], [_PLOT_SERIES[1]]; keys=["v"])
    js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                        mode="grouped", orientation="h", xlabel="Optimal Value", ylabel="")
    ftitle = isempty(title) ? "GLP Hierarchical Prior Hyperparameters" : title
    sub = "log ML = $(round(r.log_ml; digits=2)) (default $(round(r.log_ml_default; digits=2))) — " *
          (r.converged ? "converged" : "not converged") * (r.at_bound ? ", at bound" : "")
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
