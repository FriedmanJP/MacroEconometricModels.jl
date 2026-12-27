# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for nonlinear time series models (`ThresholdModel`, `STARModel`,
`MSModel`), each with a `view=:diagnostics` residual figure (PLT-24).
"""

# Lane-local (A5): the shared four-panel residual diagnostics for a nonlinear TS model.
# `y` and `residuals` are effective-sample aligned, so the mean fitted is `y − residual`.
function _nl_diag_panels(m; acf_lags::Int=0)
    resid = Float64[Float64(v) for v in m.residuals]
    fitted = if hasproperty(m, :y) && length(m.y) >= length(resid)
        Float64[Float64(v) for v in @view m.y[end-length(resid)+1:end]] .- resid
    else
        zeros(Float64, length(resid))
    end
    _residual_diagnostics_panels(resid, fitted; acf_lags=acf_lags)
end

# =============================================================================
# ThresholdModel — regime-shaded series and SSR-profile views
# =============================================================================

"""
    plot_result(m::ThresholdModel; view=:regimes, lags=0, title="", save_path=nothing)

Visualise a fitted [`ThresholdModel`](@ref).

- `view=:regimes` (default): the dependent series coloured by regime
  (`q ≤ γ̂` vs `q > γ̂`, with a horizontal reference line at `γ̂` for SETAR models).
- `view=:ssr`: the concentrated SSR profile `S(γ)` over the threshold grid, with a
  reference line marking the SSR-minimising γ̂.
- `view=:diagnostics`: the shared four-panel residual diagnostics (PLT-24).
"""
function plot_result(m::ThresholdModel{T}; view::Symbol=:regimes, lags::Int=0,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :regimes
        p = _plot_threshold_regimes(m; title=title, dates=dates, shade=shade)
    elseif view === :ssr
        p = _plot_threshold_ssr(m; title=title)
    elseif view === :diagnostics
        panels = _nl_diag_panels(m; acf_lags=lags)
        isempty(title) && (title = "Threshold Model Residual Diagnostics")
        p = _make_plot(panels; title=title, ncols=2)
    else
        throw(ArgumentError("Unknown view :$view for ThresholdModel; use :regimes, :ssr, or :diagnostics."))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _plot_threshold_regimes(m::ThresholdModel{T}; title::String="",
                                 dates::Union{AbstractVector,Nothing}=nothing,
                                 shade::Union{AbstractVector,Nothing}=nothing) where {T}
    n = m.n
    rows = Vector{Pair{String,String}}[]
    for t in 1:n
        push!(rows, [
            "x"  => _json(t),
            "r1" => (m.regime[t] ? _json(m.y[t]) : "null"),
            "r2" => (m.regime[t] ? "null" : _json(m.y[t])),
        ])
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:n)
    dlabels = _slice_plot_dates(dates, n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    regions_json = _resolve_shade_regions(shade, xs, dlabels)
    xlab = dlabels === nothing ? "t" : "Date"

    id = _next_plot_id("thr_reg")
    s = _series_json(["Regime 1 ($(m.qname) ≤ $(_fmt(m.gamma)))",
                      "Regime 2 ($(m.qname) > $(_fmt(m.gamma)))"],
                     [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["r1", "r2"])
    refs = m.is_setar ?
        "[{\"value\":$(_json(m.gamma)),\"axis\":\"y\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]" :
        "[]"
    js = _render_line_js(id, data_json, s; ref_lines_json=refs,
                         x_ticks_json=x_ticks_json, regions_json=regions_json,
                         integer_x=(dlabels === nothing), xlabel=xlab, ylabel="y")
    panel = _PanelSpec(id, "Series by Regime", js)

    ttl = isempty(title) ?
        (m.is_setar ? "SETAR(2; $(m.p), $(m.p)) — Regime Classification" :
                      "Threshold Regression — Regime Classification") : title
    _make_plot([panel]; title=ttl, ncols=1)
end

function _plot_threshold_ssr(m::ThresholdModel{T}; title::String="") where {T}
    grid = _threshold_grid(m.q, m.trim)
    min_obs = m.k + 1
    rows = Vector{Pair{String,String}}[]
    for g in grid
        s, _, ok = _split_ssr(m.y, m.X, m.q, T(g); min_obs=min_obs)
        ok || continue
        push!(rows, ["x" => _json(g), "ssr" => _json(s)])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("thr_ssr")
    s = _series_json(["S(γ)"], [_PLOT_SERIES[2]]; keys=["ssr"])
    # Vertical reference line marking the SSR-minimising threshold γ̂.
    refs = "[{\"value\":$(_json(m.gamma)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]"
    js = _render_line_js(id, data_json, s; ref_lines_json=refs,
                         xlabel="γ (threshold, γ̂=$(_fmt(m.gamma)))",
                         ylabel="Concentrated SSR")
    panel = _PanelSpec(id, "SSR Profile", js)

    ttl = isempty(title) ? "Threshold SSR Profile S(γ)" : title
    _make_plot([panel]; title=ttl, ncols=1)
end

# =============================================================================
# STARModel — smooth-transition function view (EV-06)
# =============================================================================

"""
    plot_result(m::STARModel; view=:transition, lags=0, title="", save_path=nothing)

Visualise a fitted [`STARModel`](@ref).

- `view=:transition` (default): the fitted smooth-transition weight
  `G(sₜ; γ̂, ĉ)` plotted against the transition variable `sₜ` (sorted), showing
  how sharply the process moves between the two regimes.
- `view=:weights`: the transition weight `G` over the sample in time order.
- `view=:diagnostics`: the shared four-panel residual diagnostics (PLT-24).
"""
function plot_result(m::STARModel{T}; view::Symbol=:transition, lags::Int=0,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :transition
        p = _plot_star_transition(m; title=title)
    elseif view === :weights
        p = _plot_star_weights(m; title=title, dates=dates, shade=shade)
    elseif view === :diagnostics
        panels = _nl_diag_panels(m; acf_lags=lags)
        isempty(title) && (title = "STAR Model Residual Diagnostics")
        p = _make_plot(panels; title=title, ncols=2)
    else
        throw(ArgumentError("Unknown view :$view for STARModel; use :transition, :weights, or :diagnostics."))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _plot_star_transition(m::STARModel{T}; title::String="") where {T}
    perm = sortperm(m.s)
    rows = Vector{Pair{String,String}}[]
    for i in perm
        push!(rows, ["x" => _json(m.s[i]), "G" => _json(m.G[i])])
    end
    data_json = _json_array_of_objects(rows)

    id = _next_plot_id("star_g")
    s = _series_json(["G(s; γ̂, ĉ)"], [_PLOT_SERIES[1]]; keys=["G"])
    js = _render_line_js(id, data_json, s;
                         xlabel="$(m.sname)  (transition variable)",
                         ylabel="G  (regime-2 weight)")
    panel = _PanelSpec(id, "Transition Function", js)

    ttl = isempty(title) ?
        "STAR($(m.p)) — $(_star_type_label(m.trans_type)) Transition (γ̂=$(_fmt(m.gamma)))" : title
    _make_plot([panel]; title=ttl, ncols=1)
end

function _plot_star_weights(m::STARModel{T}; title::String="",
                            dates::Union{AbstractVector,Nothing}=nothing,
                            shade::Union{AbstractVector,Nothing}=nothing) where {T}
    rows = Vector{Pair{String,String}}[]
    for t in 1:m.n
        push!(rows, ["x" => _json(t), "G" => _json(m.G[t])])
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:m.n)
    dlabels = _slice_plot_dates(dates, m.n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    regions_json = _resolve_shade_regions(shade, xs, dlabels)
    xlab = dlabels === nothing ? "t" : "Date"

    id = _next_plot_id("star_w")
    s = _series_json(["G(sₜ)"], [_PLOT_SERIES[2]]; keys=["G"])
    js = _render_line_js(id, data_json, s; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, regions_json=regions_json,
                         xlabel=xlab, ylabel="G  (regime-2 weight)")
    panel = _PanelSpec(id, "Transition Weights over Time", js)

    ttl = isempty(title) ? "STAR($(m.p)) — Transition Weights" : title
    _make_plot([panel]; title=ttl, ncols=1)
end

# =============================================================================
# MSModel — regime probabilities view (EV-07)
# =============================================================================

"""
    plot_result(m::MSModel; view=:probabilities, lags=0, title="", save_path=nothing)

Visualise a fitted [`MSModel`](@ref) (Markov-switching regression / MS-AR).

- `view=:probabilities` (default): the Kim-smoothed regime probabilities
  `Pr(sₜ=k | ℱ_T)` over the sample as a stacked area (each layer a regime; the
  layers sum to 1 at every date), showing the inferred regime timeline.
- `view=:filtered`: the same but for the filtered probabilities `Pr(sₜ=k | ℱₜ)`.
- `view=:diagnostics`: the shared four-panel residual diagnostics (PLT-24).
"""
function plot_result(m::MSModel{T}; view::Symbol=:probabilities, lags::Int=0,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :probabilities
        p = _plot_ms_probs(m, m.smoothed_prob, "Smoothed"; title=title, dates=dates)
    elseif view === :filtered
        p = _plot_ms_probs(m, m.filtered_prob, "Filtered"; title=title, dates=dates)
    elseif view === :diagnostics
        panels = _nl_diag_panels(m; acf_lags=lags)
        isempty(title) && (title = "Markov-Switching Residual Diagnostics")
        p = _make_plot(panels; title=title, ncols=2)
    else
        throw(ArgumentError("Unknown view :$view for MSModel; use :probabilities, :filtered, or :diagnostics."))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _plot_ms_probs(m::MSModel{T}, probs::Matrix{T}, kind::String;
                        title::String="",
                        dates::Union{AbstractVector,Nothing}=nothing) where {T}
    K = m.k_regimes
    keys = ["r$k" for k in 1:K]
    rows = Vector{Pair{String,String}}[]
    for t in 1:m.n
        row = ["x" => _json(t)]
        for k in 1:K
            push!(row, keys[k] => _json(probs[t, k]))
        end
        push!(rows, row)
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:m.n)
    dlabels = _slice_plot_dates(dates, m.n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    xlab = dlabels === nothing ? "t" : "Date"

    id = _next_plot_id("ms_prob")
    labels = ["Regime $k (μ=$(_fmt(m.mu[k])))" for k in 1:K]
    colors = [_PLOT_SERIES[mod1(k, length(_PLOT_SERIES))] for k in 1:K]
    s = _series_json(labels, colors; keys=keys)
    js = _render_area_js(id, data_json, s; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab,
                         ylabel="$kind Pr(regime)")
    panel = _PanelSpec(id, "$kind Regime Probabilities", js)

    hdr = m.model_type === :ms_ar ? "MS-AR($(m.p))" : "MS Regression"
    ttl = isempty(title) ? "$hdr — $kind Regime Probabilities ($K regimes)" : title
    _make_plot([panel]; title=ttl, ncols=1)
end

# =============================================================================
# HansenLinearityTest & STARLinearityTest
# =============================================================================

"""
    plot_result(r::HansenLinearityTest; alpha=0.05, title="", save_path=nothing)

Plot Hansen (1996) threshold-linearity bootstrap p-values (`sup-LM` and `sup-Wald`)
against significance level `alpha` (default `0.05`).
"""
function plot_result(r::HansenLinearityTest{T};
                     alpha::Real=0.05, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    labels = ["sup-LM", "sup-Wald"]
    pvs = Float64[r.pvalue_lm, r.pvalue_wald]
    sub = "sup-LM=$(_fmt(r.sup_lm; digits=3)), sup-Wald=$(_fmt(r.sup_wald; digits=3)), " *
          "γ̂=$(_fmt(r.gamma_sup; digits=3)), reps=$(r.reps)"
    _pvalue_bar_plot("hansenlin", labels, pvs, "Hansen Threshold Linearity Test", sub;
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::STARLinearityTest; alpha=0.05, title="", save_path=nothing)

Plot Luukkonen–Saikkonen–Teräsvirta (1988) STAR linearity test p-values (`LM χ²` and
`LM F`) against significance level `alpha` (default `0.05`).
"""
function plot_result(r::STARLinearityTest{T};
                     alpha::Real=0.05, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    labels = ["LM χ²", "LM F"]
    pvs = Float64[r.pvalue, r.fpvalue]
    sub = "χ²=$(_fmt(r.stat; digits=3)), F=$(_fmt(r.fstat; digits=3)), df=$(r.df)"
    _pvalue_bar_plot("starlin", labels, pvs, "STAR Linearity Test", sub;
        title=title, save_path=save_path, alpha=alpha)
end
