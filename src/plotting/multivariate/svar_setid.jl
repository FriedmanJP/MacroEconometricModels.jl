# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for set-identified SVARs (PLT-31):

- `SignIdentifiedSet` — pointwise identified-set envelope (nested quantile-fan bands)
  with the pointwise median line, per (response ← shock).
- `AriasSVARResult` — same layout built from the existing **weighted** helpers
  `irf_percentiles` / `irf_mean` (A5 — no quantile logic re-derived here).
- `UhligSVARResult` — a single penalty-optimal rotation: a line only, no band.

All rendering reuses the frozen quantile-fan / line renderers (A1).
"""

# =============================================================================
# Lane-local converters (A5) — helpers.jl is frozen for Wave 2
# =============================================================================

# Pointwise quantile with NaN/Inf propagation: a non-finite draw makes the whole
# cell non-finite (→ a JSON null / visible gap), rather than being silently dropped.
function _pw_quantile(v::AbstractVector, q::Float64)
    any(x -> !isfinite(x), v) && return NaN
    return _quantile(sort(Float64[Float64(x) for x in v]), q)
end

"""
    _setid_quantile_json(draws_ij, quantiles, central; xstart=0) -> String

Fan `data_json` for one (response ← shock) slice of a sign-identified draw stack.
`draws_ij` is `n_draws × horizon`; pointwise quantiles are computed **across draws**
(dim 1) at each horizon for every level in `quantiles`, and the length-`horizon`
`central` line is passed through. Delegates row assembly to `_fan_data_json` so the
quantile columns are re-keyed to match `_fan_bands_json`.
"""
function _setid_quantile_json(draws_ij::AbstractMatrix,
                              quantiles::AbstractVector{Float64},
                              central::AbstractVector; xstart::Int=0)
    _, horizon = size(draws_ij)
    Q = Array{Float64}(undef, horizon, length(quantiles))
    for h in 1:horizon
        col = @view draws_ij[:, h]
        for (qi, q) in enumerate(quantiles)
            Q[h, qi] = _pw_quantile(col, q)
        end
    end
    return _fan_data_json(Q, quantiles, central;
                          xvals=collect(xstart:(xstart + horizon - 1)))
end

# Synthetic "Var i" / "Shock j" names for result types that carry no names.
_synth_names(prefix::AbstractString, n::Int) = String["$(prefix) $i" for i in 1:n]

# Band percentage from the outer quantile pair, for the C7 draw-count title.
function _setid_band_pct(quantiles::AbstractVector)
    qs = sort(Float64[Float64(q) for q in quantiles])
    return round(Int, (qs[end] - qs[1]) * 100)
end

# Shared fan panel: zero reference line + nested bands + central line.
# `band_label` replaces the pointwise percent-pair legend (e.g. "16–84%") when
# the envelope is not a quantile fan — used by the Inoue–Kilian joint view.
function _setid_fan_panel(id::String, data_json::String,
                          quantiles::AbstractVector{Float64},
                          central_label::String, ptitle::String;
                          band_label::Union{Nothing,String}=nothing,
                          y_domain::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                          integer_x::Bool=true,
                          xlabel::String="Horizon",
                          ylabel::String="Response")
    if band_label === nothing
        fan_json = _fan_bands_json(quantiles; color=_PLOT_SERIES[1])
    else
        k = length(quantiles)
        fan_json = "[{\"lo_key\":\"q1\",\"hi_key\":\"q$k\"," *
            "\"label\":$(_json(band_label)),\"alpha\":0.35," *
            "\"color\":$(_json(_PLOT_SERIES[1]))}]"
    end
    refs = "[{\"value\":0,\"axis\":\"y\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js = _render_fan_js(id, data_json, fan_json; median_key="med",
                        central_label=central_label, ref_lines_json=refs,
                        integer_x=integer_x, y_domain=y_domain,
                        xlabel=xlabel, ylabel=ylabel)
    return _PanelSpec(id, ptitle, js)
end

# =============================================================================
# SignIdentifiedSet — pointwise identified-set fan
# =============================================================================

"""
    plot_result(s::SignIdentifiedSet; var=nothing, shock=nothing,
                quantiles=[0.16, 0.5, 0.84], share_y=:row, ncols=0, title="",
                save_path=nothing, view=:fan, conf_level=DEFAULT_CI_MACRO)

Draw the sign-/zero-restriction identified set. `view=:fan` (default) is the pointwise
quantile fan (median line + nested envelope). `view=:joint` is the Inoue–Kilian
joint band around the median-target IRF at credibility `conf_level` (default `0.68`,
`DEFAULT_CI_MACRO`; legend/title say e.g. "68% joint", not a pointwise 16–84% fan).
`view=:median_target` is the Fry–Pagan median-target rotation as a single line
(no band). `var`/`shock` select one or more responses/shocks by `Integer`, `Symbol`,
or name; the accepted-draw count is in the title (C7).
"""
function plot_result(s::SignIdentifiedSet{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     quantiles::AbstractVector{Float64}=[0.16, 0.5, 0.84],
                     share_y::Symbol=:row, ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     view::Symbol=:fan,
                     conf_level::Real=DEFAULT_CI_MACRO) where {T}
    view === :joint && return _plot_signset_joint(s; var=var, shock=shock, share_y=share_y, ncols=ncols,
                                                  title=title, save_path=save_path,
                                                  conf_level=conf_level)
    view === :median_target && return _plot_signset_median_target(s; var=var, shock=shock,
                                                                  share_y=share_y, ncols=ncols, title=title,
                                                                  save_path=save_path)
    view === :fan || throw(ArgumentError(
        "view must be :fan, :joint, or :median_target; got :$view"))
    n_draws, horizon, n_vars, n_shocks = size(s.irf_draws)
    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, s.variables) for v in var]
    else
        [_resolve_var(var, s.variables)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(shk, s.shocks) for shk in shock]
    else
        [_resolve_var(shock, s.shocks)]
    end

    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    qcache = Matrix{Tuple{Matrix{Float64},Vector{Float64}}}(undef, nr, nc)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        draws_ij = s.irf_draws[:, :, vi, sj]
        Q = Array{Float64}(undef, horizon, length(quantiles))
        for h in 1:horizon, (qi, q) in enumerate(quantiles)
            Q[h, qi] = _pw_quantile(Base.view(draws_ij, :, h), q)
        end
        central = Float64[_pw_quantile(Base.view(draws_ij, :, h), 0.5) for h in 1:horizon]
        qcache[ri, ci] = (Q, central)
        ext[ri, ci] = _finite_minmax(Q, central)
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("signset")
            Q, central = qcache[ri, ci]
            data_json = _fan_data_json(Q, quantiles, central; xvals=collect(0:(horizon - 1)))
            ptitle = "$(s.variables[vi]) ← $(s.shocks[sj])"
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            push!(panels, _setid_fan_panel(id, data_json, quantiles, "Median", ptitle;
                                           y_domain=ydoms[ri, ci], integer_x=true,
                                           xlabel=xlab, ylabel=ylab))
        end
    end

    if isempty(title)
        bpct = _setid_band_pct(quantiles)
        title = "Sign-Identified IRF set ($(bpct)% band, $(s.n_accepted) draws)"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

function _plot_signset_joint(s::SignIdentifiedSet{T};
                             var=nothing, shock=nothing, share_y::Symbol=:row, ncols::Int=0,
                             title::String="", save_path=nothing,
                             conf_level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(conf_level)
    _, horizon, n_vars, n_shocks = size(s.irf_draws)
    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, s.variables) for v in var]
    else
        [_resolve_var(var, s.variables)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(shk, s.shocks) for shk in shock]
    else
        [_resolve_var(shock, s.shocks)]
    end
    lo, hi = joint_band(s; conf_level=lv)
    mt = median_target(s)
    pct = round(Int, lv * 100)
    band_label = "$(pct)% joint"
    col_levels = [0.0, 1.0]
    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        ext[ri, ci] = _finite_minmax(lo[:, vi, sj], hi[:, vi, sj], mt.irf[:, vi, sj])
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("signsetj")
            Q = hcat(lo[:, vi, sj], hi[:, vi, sj])
            central = mt.irf[:, vi, sj]
            data_json = _fan_data_json(Q, col_levels, central;
                                       xvals=collect(0:(horizon - 1)))
            ptitle = "$(s.variables[vi]) ← $(s.shocks[sj])"
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            push!(panels, _setid_fan_panel(id, data_json, col_levels,
                                           "Median-target", ptitle;
                                           band_label=band_label,
                                           y_domain=ydoms[ri, ci], integer_x=true,
                                           xlabel=xlab, ylabel=ylab))
        end
    end
    if isempty(title)
        title = "Sign-Identified IRF $(pct)% joint band ($(s.n_accepted) draws)"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

function _plot_signset_median_target(s::SignIdentifiedSet{T};
                                     var=nothing, shock=nothing, share_y::Symbol=:row, ncols::Int=0,
                                     title::String="", save_path=nothing) where {T}
    horizon = size(s.irf_draws, 2)
    n_vars = size(s.irf_draws, 3)
    n_shocks = size(s.irf_draws, 4)
    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, s.variables) for v in var]
    else
        [_resolve_var(var, s.variables)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(shk, s.shocks) for shk in shock]
    else
        [_resolve_var(shock, s.shocks)]
    end
    mt = median_target(s)
    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        ext[ri, ci] = _finite_minmax(mt.irf[:, vi, sj])
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    refs = "[{\"value\":0,\"axis\":\"y\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("signsetmt")
            rows = Vector{Pair{String,String}}[]
            for h in 1:horizon
                push!(rows, ["x" => _json(h - 1), "val" => _json(mt.irf[h, vi, sj])])
            end
            data_json = _json_array_of_objects(rows)
            s_json = _series_json(["Median-target"], [_PLOT_SERIES[1]]; keys=["val"])
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            js = _render_line_js(id, data_json, s_json; ref_lines_json=refs, integer_x=true,
                                 y_domain=ydoms[ri, ci], xlabel=xlab, ylabel=ylab)
            ptitle = "$(s.variables[vi]) ← $(s.shocks[sj])"
            push!(panels, _PanelSpec(id, ptitle, js))
        end
    end
    if isempty(title)
        title = "Median-target IRF (Fry–Pagan, $(s.n_accepted) draws)"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# AriasSVARResult — weighted identified-set fan (reuses weighted helpers)
# =============================================================================

"""
    plot_result(r::BayesianSetIdentifiedSVAR; var=nothing, shock=nothing,
                quantiles=[0.16, 0.5, 0.84], share_y=:row, ncols=0, title="",
                save_path=nothing)

Draw the Bayesian set-identified SVAR impulse-response quantile fan per
(response ← shock) by delegating to `irf(r; quantiles=quantiles)`. `var`/`shock`
select response(s)/shock(s) by `Integer`, `Symbol`, or name.
"""
function plot_result(r::BayesianSetIdentifiedSVAR{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     quantiles::AbstractVector{Float64}=[0.16, 0.5, 0.84],
                     share_y::Symbol=:row, ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    t = isempty(title) ? "Bayesian Set-Identified IRF" : title
    return plot_result(irf(r; quantiles=quantiles); var=var, shock=shock,
                       share_y=share_y, ncols=ncols, title=t, save_path=save_path)
end

"""
    plot_result(r::RobustBayesResult; var=nothing, shock=nothing,
                var_labels=nothing, shock_labels=nothing,
                share_y=:row, ncols=0, title="", save_path=nothing)

Giacomini–Kitagawa robust band versus the Haar single-prior comparison band
(not necessarily nested inside the robust region), with the midpoint of the
set of posterior means as the central line. Pass `var_labels` or `shock_labels`
to override the stored variable and shock names.
"""
function plot_result(r::RobustBayesResult{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     shock_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     share_y::Symbol=:row, ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    horizon, n_vars, n_shocks = size(r.lower)
    varnames = var_labels === nothing ? r.varnames : String.(var_labels)
    shocknames = shock_labels === nothing ? r.shock_names : String.(shock_labels)
    length(varnames) == n_vars || throw(ArgumentError(
        "var_labels length ($(length(varnames))) must match n_vars ($n_vars)"))
    length(shocknames) == n_shocks || throw(ArgumentError(
        "shock_labels length ($(length(shocknames))) must match n_shocks ($n_shocks)"))

    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, varnames) for v in var]
    else
        [_resolve_var(var, varnames)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(s, shocknames) for s in shock]
    else
        [_resolve_var(shock, shocknames)]
    end
    pct = round(Int, r.level * 100)
    col_levels = [0.0, 0.25, 0.75, 1.0]
    fan_json = "[" *
        "{\"lo_key\":\"q1\",\"hi_key\":\"q4\",\"label\":$(_json("Robust $(pct)%"))," *
        "\"alpha\":0.20,\"color\":$(_json(_PLOT_SERIES[1]))}," *
        "{\"lo_key\":\"q2\",\"hi_key\":\"q3\",\"label\":$(_json("Single-prior $(pct)%"))," *
        "\"alpha\":0.40,\"color\":$(_json(_PLOT_SERIES[2]))}]"
    refs = "[{\"value\":0,\"axis\":\"y\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"

    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        ext[ri, ci] = _finite_minmax(r.robust_lower[:, vi, sj], r.robust_upper[:, vi, sj],
                                     r.single_prior_lower[:, vi, sj], r.single_prior_upper[:, vi, sj],
                                     r.lower[:, vi, sj], r.upper[:, vi, sj])
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("gkbayes")
            Q = hcat(r.robust_lower[:, vi, sj], r.single_prior_lower[:, vi, sj],
                     r.single_prior_upper[:, vi, sj], r.robust_upper[:, vi, sj])
            central = (r.lower[:, vi, sj] .+ r.upper[:, vi, sj]) ./ 2
            data_json = _fan_data_json(Q, col_levels, central;
                                       xvals=collect(0:(horizon - 1)))
            ptitle = "$(varnames[vi]) ← $(shocknames[sj])"
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            js = _render_fan_js(id, data_json, fan_json; median_key="med",
                                central_label="Set of posterior means",
                                ref_lines_json=refs, integer_x=true,
                                y_domain=ydoms[ri, ci],
                                xlabel=xlab, ylabel=ylab)
            push!(panels, _PanelSpec(id, ptitle, js))
        end
    end

    if isempty(title)
        title = "Giacomini–Kitagawa robust Bayes ($(pct)% region)"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

function plot_result(r::AriasSVARResult{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     quantiles::AbstractVector{Float64}=[0.16, 0.5, 0.84],
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     shock_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     share_y::Symbol=:row, ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n_draws, horizon, n_vars, n_shocks = size(r.irf_draws)
    varnames = var_labels === nothing ? r.varnames : String.(var_labels)
    shocknames = shock_labels === nothing ? r.shock_names : String.(shock_labels)
    length(varnames) == n_vars || throw(ArgumentError(
        "var_labels length ($(length(varnames))) must match n_vars ($n_vars)"))
    length(shocknames) == n_shocks || throw(ArgumentError(
        "shock_labels length ($(length(shocknames))) must match n_shocks ($n_shocks)"))

    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, varnames) for v in var]
    else
        [_resolve_var(var, varnames)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(s, shocknames) for s in shock]
    else
        [_resolve_var(shock, shocknames)]
    end

    pct = irf_percentiles(r; quantiles=Float64.(quantiles))
    mean_irf = irf_mean(r)

    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        ext[ri, ci] = _finite_minmax(pct[:, vi, sj, :], mean_irf[:, vi, sj])
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("ariasset")
            Q = pct[:, vi, sj, :]                             # horizon × nq
            central = mean_irf[:, vi, sj]
            data_json = _fan_data_json(Q, quantiles, central;
                                       xvals=collect(0:(horizon - 1)))
            ptitle = "$(varnames[vi]) ← $(shocknames[sj])"
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            push!(panels, _setid_fan_panel(id, data_json, quantiles, "Mean", ptitle;
                                           y_domain=ydoms[ri, ci], integer_x=true,
                                           xlabel=xlab, ylabel=ylab))
        end
    end

    if isempty(title)
        bpct = _setid_band_pct(quantiles)
        title = "Arias Set-Identified IRF ($(bpct)% band, $(n_draws) draws)"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# UhligSVARResult — single penalty-optimal rotation (line only, no band)
# =============================================================================

"""
    plot_result(r::UhligSVARResult; var=nothing, shock=nothing,
                var_labels=nothing, shock_labels=nothing, share_y=:row, ncols=0, title="", save_path=nothing)

Draw the Mountford–Uhlig penalty-optimal identification as a single IRF **line** per
(response ← shock) — this is one rotation, not a set, so **no band** is drawn (scope
per the result type). Zero reference line, integer horizon ticks (x from 0).
Convergence is noted in the figure title.
"""
function plot_result(r::UhligSVARResult{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     var_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     shock_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                     share_y::Symbol=:row, ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    horizon, n_vars, n_shocks = size(r.irf)
    varnames = var_labels === nothing ? r.varnames : String.(var_labels)
    shocknames = shock_labels === nothing ? r.shock_names : String.(shock_labels)
    length(varnames) == n_vars || throw(ArgumentError(
        "var_labels length ($(length(varnames))) must match n_vars ($n_vars)"))
    length(shocknames) == n_shocks || throw(ArgumentError(
        "shock_labels length ($(length(shocknames))) must match n_shocks ($n_shocks)"))

    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, varnames) for v in var]
    else
        [_resolve_var(var, varnames)]
    end
    shocks_to_plot = if shock === nothing
        collect(1:n_shocks)
    elseif shock isa AbstractVector
        Int[_resolve_var(s, shocknames) for s in shock]
    else
        [_resolve_var(shock, shocknames)]
    end

    if ncols <= 0
        ncols = length(shocks_to_plot) == 1 ?
            min(length(vars_to_plot), 3) : length(shocks_to_plot)
    end
    nr = length(vars_to_plot); nc = length(shocks_to_plot)
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    for (ri, vi) in enumerate(vars_to_plot), (ci, sj) in enumerate(shocks_to_plot)
        ext[ri, ci] = _finite_minmax(r.irf[:, vi, sj])
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    refs = "[{\"value\":0,\"axis\":\"y\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    panels = _PanelSpec[]
    for (ri, vi) in enumerate(vars_to_plot)
        for (ci, sj) in enumerate(shocks_to_plot)
            id = _next_plot_id("uhlig")
            rows = Vector{Pair{String,String}}[]
            for h in 1:horizon
                push!(rows, ["x" => _json(h - 1), "val" => _json(r.irf[h, vi, sj])])
            end
            data_json = _json_array_of_objects(rows)
            s_json = _series_json(["IRF"], [_PLOT_SERIES[1]]; keys=["val"])
            xlab = (is_grid && ri < nr) ? "" : "Horizon"
            ylab = (is_grid && ci > 1) ? "" : "Response"
            js = _render_line_js(id, data_json, s_json; ref_lines_json=refs,
                                 integer_x=true, y_domain=ydoms[ri, ci],
                                 xlabel=xlab, ylabel=ylab)
            ptitle = "$(varnames[vi]) ← $(shocknames[sj])"
            push!(panels, _PanelSpec(id, ptitle, js))
        end
    end

    if isempty(title)
        conv = r.converged ? "converged" : "NOT converged"
        title = "Mountford–Uhlig Penalty-Optimal IRF ($(conv))"
    end
    p = _make_plot(panels; title=title, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
