# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for the policy-counterfactual result types (CF-22, #402):
PolicyCounterfactual, OPPResult, OPPSequence, CounterfactualMoments,
SpanningDiagnostic, CounterfactualHistory, ForecastSufficiency.
"""

const _CF_ZERO_REF = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"

function _cf_coerce_dates(dates::Union{AbstractVector,Nothing}, n_expected::Int)
    dates === nothing && return nothing
    length(dates) == n_expected || throw(ArgumentError(
        "dates length ($(length(dates))) must match horizon/window length ($n_expected)"))
    if isdefined(@__MODULE__, :_coerce_date_labels)
        return _coerce_date_labels(dates)
    end
    return String[d isa AbstractString ? String(d) : string(d) for d in dates]
end

function _resolve_cf_vars(vars::Union{AbstractVector,Nothing}, all_syms::Vector{Symbol})
    vars === nothing && return all_syms
    names = String.(all_syms)
    out = Symbol[]
    for v in vars
        if v isa Integer
            idx = _resolve_var(Int(v), names)
            push!(out, all_syms[idx])
        elseif v isa Symbol
            v in all_syms || throw(ArgumentError("variable :$v not found among $all_syms"))
            push!(out, v)
        elseif v isa AbstractString
            idx = _resolve_var(String(v), names)
            push!(out, all_syms[idx])
        else
            throw(ArgumentError("unsupported variable selector $(repr(v)); expected Int, Symbol, or String"))
        end
    end
    return out
end

"""
    plot_result(r::PolicyCounterfactual; vars=nothing, ncols=0, title="",
                save_path=nothing, spanned_tol=0.05)

Baseline (dashed) vs counterfactual (solid, with band when draws were
propagated) per outcome/instrument. When the rule is NOT enforceable within
the shock span (`rel_residual > spanned_tol`) an implementation-error panel is
appended automatically — the honesty signal is visual too.

# Keyword Arguments
- `vars::Union{AbstractVector,Nothing}=nothing`: subset of outcome or instrument names/symbols/indices to plot.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
- `spanned_tol::Real=0.05`: relative residual threshold above which an implementation-error
  diagnostic panel is appended.
"""
function plot_result(r::PolicyCounterfactual{T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     spanned_tol::Real=0.05) where {T}
    sel = _resolve_cf_vars(vars, vcat(r.outcomes, r.instruments))
    dlabs = _cf_coerce_dates(dates, r.H)
    ticks = dlabs === nothing ? "null" : _cf_tick_json(dlabs)
    xlab = dlabs === nothing ? "Horizon" : "Date"
    panels = _PanelSpec[]
    for sym in sel
        i = findfirst(==(sym), r.outcomes)
        k = i === nothing ? findfirst(==(sym), r.instruments) : nothing
        (i === nothing && k === nothing) && throw(ArgumentError(
            "variable :$sym not found among $(vcat(r.outcomes, r.instruments))"))
        base = i === nothing ? r.z_base[k] : r.x_base[i]
        cf = i === nothing ? r.z_cf[k] : r.x_cf[i]
        bands = i === nothing ? r.z_bands : r.x_bands
        bi = i === nothing ? k : i
        id = _next_plot_id("cfpath")
        cols = Pair{String,Vector{Float64}}["base" => Vector{Float64}(base),
                                            "cf" => Vector{Float64}(cf)]
        bjson = "[]"
        if bands !== nothing
            push!(cols, "lo" => Vector{Float64}(bands[bi][:, 1]))
            push!(cols, "hi" => Vector{Float64}(bands[bi][:, end]))
            bjson = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":\"$(_PLOT_SERIES[1])\",\"alpha\":$(_PLOT_CI_ALPHA)}]"
        end
        data = _keyed_rows_json(1:r.H, cols)
        s_json = _series_json(["Baseline", "Counterfactual"],
                              [_PLOT_SERIES[2], _PLOT_SERIES[1]];
                              keys=["base", "cf"], dash=["5,3", ""])
        js = _render_line_js(id, data, s_json; bands_json=bjson,
                             ref_lines_json=_CF_ZERO_REF, x_ticks_json=ticks,
                             integer_x=(dlabs === nothing),
                             xlabel=xlab, ylabel="Path")
        push!(panels, _PanelSpec(id, string(sym), js))
    end
    if r.rel_residual > spanned_tol && length(r.error_path) > 0
        id = _next_plot_id("cferr")
        data = _keyed_rows_json(1:length(r.error_path),
                                ["err" => Vector{Float64}(r.error_path)])
        s_json = _series_json(["Implementation error"], [_PLOT_ALERT]; keys=["err"])
        js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                             integer_x=true, xlabel="Stacked index",
                             ylabel="Rule violation")
        push!(panels, _PanelSpec(id,
            "Implementation error (rel. residual = $(_cf_fmt_diag(r.rel_residual)))", js))
    end
    isempty(title) && (title = "Policy counterfactual: $(r.rule_name)")
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::OPPResult; view=:delta, ncols=0, title="", save_path=nothing)

`view = :delta`: the OPP components with their widest credible whiskers
(bands from `estimate_opp`; the subtitle carries the reversed band polarity).
`view = :paths`: announced vs perturbed objective-gap paths (and instrument
paths when a recommendation is available).
"""
function plot_result(r::OPPResult{T}; view::Symbol=:delta,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:delta, :paths) || throw(ArgumentError(
        "view: expected :delta or :paths, got :$view"))
    panels = _PanelSpec[]
    if view == :delta
        n_s = length(r.delta)
        id = _next_plot_id("oppdelta")
        if r.bands === nothing
            data = _keyed_rows_json([string(l) for l in r.shock_labels],
                                    ["delta" => Vector{Float64}(r.delta)])
            s_json = _series_json(["δ*"], [_PLOT_SERIES[1]]; keys=["delta"])
            js = _render_bar_js(id, data, s_json; mode="grouped", orientation="h",
                                xlabel="δ", ylabel="")
            push!(panels, _PanelSpec(id, "OPP δ* (plug-in)", js))
        else
            lmax = maximum(keys(r.bands))
            data = _whisker_data_json(collect(1:n_s), Vector{Float64}(r.delta),
                                      Vector{Float64}(r.bands[lmax][:, 1]),
                                      Vector{Float64}(r.bands[lmax][:, 2]), 0;
                                      mark_reference=false)
            js = _render_whisker_js(id, data; point_label="δ (median)",
                                    ref_lines_json=_CF_ZERO_REF,
                                    xlabel="Shock direction", ylabel="δ")
            push!(panels, _PanelSpec(id,
                "OPP δ* with $(round(Int, 100 * lmax))% band — rejection at LOWER levels is the conservative choice", js))
        end
        isempty(title) && (title = "Optimal policy perturbation")
    else
        dlabs = _cf_coerce_dates(dates, r.H)
        ticks = dlabs === nothing ? "null" : _cf_tick_json(dlabs)
        xlab = dlabs === nothing ? "Horizon" : "Date"
        for (j, sym) in enumerate(r.outcomes)
            id = _next_plot_id("opppath")
            data = _keyed_rows_json(1:r.H, ["base" => Vector{Float64}(r.Y_base[j]),
                                            "opp" => Vector{Float64}(r.Y_opp[j])])
            s_json = _series_json(["Announced", "Perturbed"],
                                  [_PLOT_SERIES[2], _PLOT_SERIES[1]];
                                  keys=["base", "opp"], dash=["5,3", ""])
            js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                                 x_ticks_json=ticks, integer_x=(dlabs === nothing),
                                 xlabel=xlab, ylabel="Gap")
            push!(panels, _PanelSpec(id, string(sym), js))
        end
        if r.P_base !== nothing
            for (k, sym) in enumerate(r.instruments)
                id = _next_plot_id("opppath")
                data = _keyed_rows_json(1:r.H,
                                        ["base" => Vector{Float64}(r.P_base[k]),
                                         "opp" => Vector{Float64}(r.P_opp[k])])
                s_json = _series_json(["Announced", "Recommended"],
                                      [_PLOT_SERIES[2], _PLOT_SERIES[1]];
                                      keys=["base", "opp"], dash=["5,3", ""])
                js = _render_line_js(id, data, s_json; x_ticks_json=ticks,
                                     integer_x=(dlabs === nothing),
                                     xlabel=xlab, ylabel="Instrument")
                push!(panels, _PanelSpec(id, "$(sym) (instrument)", js))
            end
        end
        isempty(title) && (title = "OPP paths: announced vs perturbed")
    end
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::OPPSequence; view=:fan, shock=nothing, ncols=0, title="",
                save_path=nothing)

`view = :fan`: median OPP over decision dates with nested credible fans
(BM Fig.-1 style; requires simulated bands). `view = :decomposition`: δ vs
the time-consistent δ with the news/preference/aging revision parts.
`shock` selects one or more shock dimensions (`Int`, `String`, `Symbol`,
`AbstractVector`, or `nothing` for all shocks).
"""
function plot_result(r::OPPSequence{T}; view::Symbol=:fan,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:fan, :decomposition) || throw(ArgumentError(
        "view: expected :fan or :decomposition, got :$view"))
    n_s, n_d = size(r.delta)
    slabels = String.(r.shock_labels)
    shocks_to_plot = if shock === nothing
        collect(1:n_s)
    elseif shock isa AbstractVector
        Int[_resolve_var(s, slabels) for s in shock]
    else
        [_resolve_var(shock, slabels)]
    end
    dlabs = dates === nothing ? r.dates : _cf_coerce_dates(dates, n_d)
    ticks = _cf_tick_json(dlabs)
    panels = _PanelSpec[]
    if view == :fan
        for s_idx in shocks_to_plot
            if r.bands === nothing
                id = _next_plot_id("oppseq")
                data = _keyed_rows_json(1:n_d, ["delta" => Vector{Float64}(r.delta[s_idx, :])])
                s_json = _series_json(["δ"], [_PLOT_SERIES[1]]; keys=["delta"])
                js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                                     x_ticks_json=ticks, xlabel="Date", ylabel="δ")
                push!(panels, _PanelSpec(id, r.shock_labels[s_idx], js))
            else
                lv = sort(collect(keys(r.bands)))
                qlevels = vcat([(1 - l) / 2 for l in reverse(lv)], [(1 + l) / 2 for l in lv])
                Q = Matrix{Float64}(undef, n_d, 2 * length(lv))
                for (j, l) in enumerate(reverse(lv))
                    Q[:, j] = r.bands[l][s_idx, 1, :]
                end
                for (j, l) in enumerate(lv)
                    Q[:, length(lv)+j] = r.bands[l][s_idx, 2, :]
                end
                id = _next_plot_id("oppseq")
                data = _fan_data_json(Q, qlevels, Vector{Float64}(r.delta[s_idx, :]))
                fan = _fan_bands_json(qlevels)
                js = _render_fan_js(id, data, fan; median_key="med",
                                    central_label="δ (median)",
                                    ref_lines_json=_CF_ZERO_REF,
                                    x_ticks_json=ticks, integer_x=(ticks == "null"),
                                    xlabel="Date", ylabel="δ")
                push!(panels, _PanelSpec(id,
                    "$(r.shock_labels[s_idx]) — rejection at LOWER levels is the conservative choice", js))
            end
        end
        isempty(title) && (title = "OPP sequence: $(r.loss_name)")
    else
        for s_idx in shocks_to_plot
            id = _next_plot_id("oppseq")
            data = _keyed_rows_json(1:n_d,
                                    ["delta" => Vector{Float64}(r.delta[s_idx, :]),
                                     "tc" => Vector{Float64}(r.delta_tc[s_idx, :]),
                                     "news" => Vector{Float64}(r.news_part[s_idx, :]),
                                     "pref" => Vector{Float64}(r.pref_part[s_idx, :]),
                                     "aging" => Vector{Float64}(r.aging_part[s_idx, :])])
            s_json = _series_json(["δ", "δ (time-consistent)", "news", "preference", "aging"],
                                  [_PLOT_SERIES[mod1(i, length(_PLOT_SERIES))] for i in 1:5];
                                  keys=["delta", "tc", "news", "pref", "aging"],
                                  dash=["", "5,3", "2,2", "2,2", "2,2"])
            js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                                 x_ticks_json=ticks, xlabel="Date", ylabel="δ")
            push!(panels, _PanelSpec(id, "$(r.shock_labels[s_idx]) revision decomposition", js))
        end
        isempty(title) && (title = "OPP time-consistency decomposition: $(r.loss_name)")
    end
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::CounterfactualMoments; view=:sd, ncols=0, title="",
                save_path=nothing)

`view = :sd`: grouped bars of baseline vs counterfactual standard deviations
(band whiskers reported in `report()` when present). `view = :correlations`: baseline
and counterfactual correlation heatmaps.
"""
function plot_result(r::CounterfactualMoments{T}; view::Symbol=:sd, ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:sd, :correlations) || throw(ArgumentError(
        "view: expected :sd or :correlations, got :$view"))
    labels = String.(r.varnames)
    panels = _PanelSpec[]
    if view == :sd
        id = _next_plot_id("cfmom")
        data = _keyed_rows_json(labels, ["base" => Vector{Float64}(r.sd_base),
                                         "cf" => Vector{Float64}(r.sd_cf)])
        s_json = _series_json(["Baseline", "Counterfactual"],
                              [_PLOT_SERIES[2], _PLOT_SERIES[1]]; keys=["base", "cf"])
        js = _render_bar_js(id, data, s_json; mode="grouped", orientation="h",
                            xlabel="Std. dev.", ylabel="")
        push!(panels, _PanelSpec(id, "Unconditional volatility", js))
        isempty(title) && (title = "Second-moment counterfactual: $(r.policy_name)")
    else
        for (nm, C) in (("Baseline", r.corr_base), ("Counterfactual", r.corr_cf))
            id = _next_plot_id("cfcorr")
            data = _matrix_heat_json(Matrix{Float64}(C), labels, labels)
            js = _render_heatmap_js(id, data, _json(labels), _json(labels);
                                    tip_label="Correlation", scale=:diverging,
                                    color_domain=[-1.0, 1.0])
            push!(panels, _PanelSpec(id, "$nm correlations", js))
        end
        isempty(title) && (title = "Correlation structure: $(r.policy_name)")
    end
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? length(panels) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::SpanningDiagnostic; ncols=0, title="", save_path=nothing)

Per-outcome overlay of the empirics-only and model-extrapolated
counterfactual paths — the two lines the diagnostic is about. The figure
title carries the loading gauge.
"""
function plot_result(r::SpanningDiagnostic{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    panels = _PanelSpec[]
    H0 = isempty(r.x_cf_emp) ? 0 : length(r.x_cf_emp[1])
    dlabs = _cf_coerce_dates(dates, H0)
    ticks = dlabs === nothing ? "null" : _cf_tick_json(dlabs)
    xlab = dlabs === nothing ? "Horizon" : "Date"
    for (i, sym) in enumerate(r.outcomes)
        id = _next_plot_id("cfspan")
        H = length(r.x_cf_emp[i])
        data = _keyed_rows_json(1:H, ["emp" => Vector{Float64}(r.x_cf_emp[i]),
                                      "full" => Vector{Float64}(r.x_cf_full[i])])
        s_json = _series_json(["Empirics only", "Model extrapolated"],
                              [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                              keys=["emp", "full"], dash=["", "5,3"])
        js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                             x_ticks_json=ticks, integer_x=(dlabs === nothing),
                             xlabel=xlab, ylabel="Path")
        push!(panels, _PanelSpec(id,
            "$(sym) (rel. gap = $(_fmt(r.gap_rel[i])))", js))
    end
    if isempty(title)
        verdict = r.spanned ? "spanned" : "NOT spanned"
        title = "Spanning diagnostic: $verdict (loading inside span = $(_fmt(r.loading_inside)))"
    end
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::CounterfactualHistory; vars=nothing, dates=nothing, ncols=0, title="",
                save_path=nothing)

Realized (solid) vs counterfactual (dashed, with band when draws were
propagated) paths over the window's calendar labels.
"""
function plot_result(r::CounterfactualHistory{T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    sel = _resolve_cf_vars(vars, r.varnames)
    n_d = length(r.dates)
    dlabs = dates === nothing ? r.dates : _cf_coerce_dates(dates, n_d)
    ticks = _cf_tick_json(dlabs)
    panels = _PanelSpec[]
    for sym in sel
        v = findfirst(==(sym), r.varnames)
        v === nothing && throw(ArgumentError(
            "variable :$sym not found among $(r.varnames)"))
        id = _next_plot_id("cfhist")
        cols = Pair{String,Vector{Float64}}["real" => Vector{Float64}(r.realized[:, v]),
                                            "cf" => Vector{Float64}(r.cf[:, v])]
        bjson = "[]"
        if r.cf_bands !== nothing
            push!(cols, "lo" => Vector{Float64}(r.cf_bands[:, v, 1]))
            push!(cols, "hi" => Vector{Float64}(r.cf_bands[:, v, end]))
            bjson = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":\"$(_PLOT_SERIES[1])\",\"alpha\":$(_PLOT_CI_ALPHA)}]"
        end
        data = _keyed_rows_json(1:n_d, cols)
        s_json = _series_json(["Realized", "Counterfactual"],
                              [_PLOT_SERIES[2], _PLOT_SERIES[1]];
                              keys=["real", "cf"], dash=["", "5,3"])
        js = _render_line_js(id, data, s_json; bands_json=bjson,
                             ref_lines_json=_CF_ZERO_REF, x_ticks_json=ticks,
                             xlabel="Date", ylabel="Level")
        push!(panels, _PanelSpec(id, string(sym), js))
    end
    isempty(title) && (title = "Historical counterfactual: $(r.policy_name)")
    p = _make_plot(panels; title=title, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::ForecastSufficiency; ncols=0, title="", save_path=nothing)

Forecast-error-variance ratios (Wold / full information) over the horizon,
one line per observable, with the sufficiency reference at 1.
"""
function plot_result(r::ForecastSufficiency{T}; ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    id = _next_plot_id("cfsuff")
    n_obs = length(r.observables)
    cols = Pair{String,Vector{Float64}}["v$j" => Vector{Float64}(r.fev_ratio[:, j])
                                        for j in 1:n_obs]
    data = _keyed_rows_json(1:r.H, cols)
    s_json = _series_json(String.(r.observables),
                          [_PLOT_SERIES[mod1(j, length(_PLOT_SERIES))] for j in 1:n_obs];
                          keys=["v$j" for j in 1:n_obs])
    refs = "[{\"value\":1,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js = _render_line_js(id, data, s_json; ref_lines_json=refs, integer_x=true,
                         xlabel="Horizon", ylabel="FEV ratio (Wold / full info)")
    inv = r.invertible ? "invertible" : "non-invertible"
    panels = [_PanelSpec(id, "Forecast sufficiency ($inv)", js)]
    isempty(title) && (title = "Forecast-sufficiency laboratory")
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# PolicyCausalEffects, BaselinePath & PolicyForecast (#968 / PDES-06)
# =============================================================================

function _resolve_cf_sel(sel, names::Vector{String})
    sel === nothing && return collect(1:length(names))
    if sel isa AbstractVector
        return Int[x isa Symbol ? _resolve_var(String(x), names) : _resolve_var(x, names) for x in sel]
    else
        return Int[sel isa Symbol ? _resolve_var(String(sel), names) : _resolve_var(sel, names)]
    end
end

"""
    plot_result(ce::PolicyCausalEffects; kind=:outcomes, outcome=nothing, shock=nothing,
                conf_level=DEFAULT_CI_MACRO, share_y=:row, ncols=0, title="", save_path=nothing)

Plot dynamic structural causal impulse effects ``\\Theta_x`` or instrument responses
``\\Theta_z`` ([`PolicyCausalEffects`](@ref)) on a `(variable × shock)` grid with optional
posterior/bootstrap quantile intervals (`conf_level`) and `share_y=:row` scaling.

# Keyword Arguments
- `kind::Symbol=:outcomes`: series family to plot (`:outcomes` for ``\\Theta_x`` or `:instruments` for ``\\Theta_z``).
- `outcome=nothing`: single or vector selector of outcome/instrument variables (`nothing` plots all).
- `shock=nothing`: single or vector selector of structural shocks (`nothing` plots all).
- `conf_level::Real=DEFAULT_CI_MACRO`: credible/confidence interval level in `(0, 1)`.
- `share_y::Symbol=:row`: shared y-axis scaling policy across panels.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(ce::PolicyCausalEffects{T}; kind::Symbol=:outcomes,
                     outcome=nothing, shock=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO, share_y::Symbol=:row,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    kind in (:outcomes, :instruments) ||
        throw(ArgumentError("kind must be :outcomes or :instruments, got :$kind"))
    0.0 < conf_level < 1.0 ||
        throw(ArgumentError("conf_level must be in (0, 1), got $conf_level"))

    if kind === :outcomes
        vnames = String[string(s) for s in ce.outcomes]
        mats = ce.Theta_x
        dmats = ce.Theta_x_draws
        ylab = "Outcome Response"
        def_title = "Policy Causal Effects (Outcomes)"
    else
        isempty(ce.instruments) && throw(ArgumentError(
            "PolicyCausalEffects has no instrument responses to plot"))
        vnames = String[string(s) for s in ce.instruments]
        mats = ce.Theta_z
        dmats = ce.Theta_z_draws
        ylab = "Instrument Response"
        def_title = "Policy Causal Effects (Instruments)"
    end

    v_idx = _resolve_cf_sel(outcome, vnames)
    s_idx = _resolve_cf_sel(shock, ce.shock_labels)
    H = ce.H
    xs = collect(0:(H - 1))
    has_draws = dmats !== nothing
    lo_q = 0.5 * (1.0 - Float64(conf_level))
    hi_q = 1.0 - lo_q

    nr = length(v_idx); nc = length(s_idx)
    if ncols <= 0
        ncols = nc == 1 ? min(nr, 3) : nc
    end
    ext = Matrix{Tuple{Float64,Float64}}(undef, nr, nc)
    band_cache = Dict{Tuple{Int,Int},Tuple{Vector{Float64},Vector{Float64}}}()
    for (ri, vi) in enumerate(v_idx), (ci, si) in enumerate(s_idx)
        pt = Float64[Float64(mats[vi][h, si]) for h in 1:H]
        if has_draws
            dmat = dmats[vi][:, si, :] # H × nd
            lo = Vector{Float64}(undef, H)
            hi = Vector{Float64}(undef, H)
            for h in 1:H
                col = Float64[Float64(v) for v in @view(dmat[h, :]) if isfinite(v)]
                if isempty(col)
                    lo[h] = pt[h]; hi[h] = pt[h]
                else
                    lo[h] = quantile(col, lo_q); hi[h] = quantile(col, hi_q)
                end
            end
            band_cache[(vi, si)] = (lo, hi)
            ext[ri, ci] = _finite_minmax(pt, lo, hi, Float64[0.0])
        else
            ext[ri, ci] = _finite_minmax(pt, Float64[0.0])
        end
    end
    ydoms = _compute_shared_ydomains(ext, share_y)
    is_grid = nr > 1 && nc > 1 && ncols == nc

    s_json = _series_json(["Causal Effect"], [_PLOT_SERIES[1]]; keys=["val"])
    b_json = has_draws ?
        "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(_PLOT_SERIES[1])),\"alpha\":0.16,\"name\":\"$(round(Int, 100 * conf_level))% CI\"}]" :
        "[]"
    panels = _PanelSpec[]
    for (ri, vi) in enumerate(v_idx), (ci, si) in enumerate(s_idx)
        pt = @view(mats[vi][1:H, si])
        rows = Vector{Pair{String,String}}[]
        for h in 1:H
            row = Pair{String,String}["x" => _json(xs[h]), "val" => _json(pt[h])]
            if has_draws
                lo, hi = band_cache[(vi, si)]
                push!(row, "lo" => _json(lo[h]), "hi" => _json(hi[h]))
            end
            push!(rows, row)
        end
        id = _next_plot_id("pce")
        xlab_p = (is_grid && ri < nr) ? "" : "Horizon"
        ylab_p = (is_grid && ci > 1) ? "" : ylab
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             bands_json=b_json, ref_lines_json=_CF_ZERO_REF,
                             integer_x=true, y_domain=ydoms[ri, ci],
                             xlabel=xlab_p, ylabel=ylab_p)
        push!(panels, _PanelSpec(id, "$(vnames[vi]) ← $(ce.shock_labels[si])", js))
    end

    ftitle = isempty(title) ? def_title : title
    sub = "Source: :$(ce.source), H = $(ce.H)"
    p = _make_plot(panels; title=ftitle, subtitle=sub, ncols=ncols, share_y=share_y)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

function _cf_series_panels(prefix::String, items::Vector{Tuple{String,Vector{T},Union{Nothing,Matrix{T}}}},
                           H::Int, conf_level::Real;
                           dates::Union{AbstractVector,Nothing}=nothing,
                           xstart::Int=1) where {T}
    0.0 < conf_level < 1.0 ||
        throw(ArgumentError("conf_level must be in (0, 1), got $conf_level"))
    xs = collect(xstart:(xstart + H - 1))
    dlabs = _cf_coerce_dates(dates, H)
    ticks = dlabs === nothing ? "null" : _x_ticks_json(xs, dlabs)
    xlab = dlabs === nothing ? "Horizon" : "Date"
    lo_q = 0.5 * (1.0 - Float64(conf_level))
    hi_q = 1.0 - lo_q
    s_json = _series_json(["Path"], [_PLOT_SERIES[1]]; keys=["val"])

    panels = _PanelSpec[]
    for (lbl, vals, dmat) in items
        has_draws = dmat !== nothing
        b_json = has_draws ?
            "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(_PLOT_SERIES[1])),\"alpha\":0.16,\"name\":\"$(round(Int, 100 * conf_level))% CI\"}]" :
            "[]"
        rows = Vector{Pair{String,String}}[]
        for h in 1:H
            row = Pair{String,String}["x" => _json(xs[h]), "val" => _json(vals[h])]
            if has_draws
                col = Float64[Float64(v) for v in @view(dmat[h, :]) if isfinite(v)]
                if isempty(col)
                    push!(row, "lo" => _json(vals[h]), "hi" => _json(vals[h]))
                else
                    push!(row, "lo" => _json(quantile(col, lo_q)), "hi" => _json(quantile(col, hi_q)))
                end
            end
            push!(rows, row)
        end
        id = _next_plot_id(prefix)
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             bands_json=b_json, ref_lines_json=_CF_ZERO_REF,
                             x_ticks_json=ticks, integer_x=(dlabs === nothing),
                             xlabel=xlab, ylabel="Level")
        push!(panels, _PanelSpec(id, lbl, js))
    end
    return panels
end

"""
    plot_result(bp::BaselinePath; kind=:all, vars=nothing, dates=nothing,
                conf_level=DEFAULT_CI_MACRO, ncols=0, title="", save_path=nothing)

Plot baseline conditional paths (with uncertainty bands when posterior/bootstrap draws
are present) for outcomes and policy instruments ([`BaselinePath`](@ref)).

# Keyword Arguments
- `kind::Symbol=:all`: series group to display (`:all`, `:outcomes`, or `:instruments`).
- `vars=nothing`: optional variable subset selector.
- `dates::Union{AbstractVector,Nothing}=nothing`: optional calendar labels (`Date`, `DateTime`, `Real`, or `AbstractString`).
- `conf_level::Real=DEFAULT_CI_MACRO`: credible/confidence interval level in `(0, 1)`.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(bp::BaselinePath{T}; kind::Symbol=:all, vars=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    kind in (:all, :outcomes, :instruments) ||
        throw(ArgumentError("kind must be :all, :outcomes, or :instruments, got :$kind"))
    items = Tuple{String,Vector{T},Union{Nothing,Matrix{T}}}[]
    if kind in (:all, :outcomes)
        for i in eachindex(bp.outcomes)
            dm = bp.x_draws === nothing ? nothing : bp.x_draws[i]
            push!(items, (string(bp.outcomes[i]), bp.x[i], dm))
        end
    end
    if kind in (:all, :instruments)
        for i in eachindex(bp.instruments)
            dm = bp.z_draws === nothing ? nothing : bp.z_draws[i]
            push!(items, (string(bp.instruments[i]), bp.z[i], dm))
        end
    end
    isempty(items) && throw(ArgumentError("BaselinePath has no series to plot for kind=:$kind"))

    names = String[it[1] for it in items]
    sel = _resolve_cf_sel(vars, names)
    shown = min(length(sel), 9)
    cap_note = _cap_note("series", shown, length(sel), "vars")
    panels = _cf_series_panels("base_path", items[sel[1:shown]], bp.H, conf_level; dates=dates)

    ftitle = isempty(title) ? "Baseline Forecast Path" : title
    sub = isempty(strip(bp.label)) ? "" : bp.label
    p = _make_plot(panels; title=ftitle, subtitle=sub, ncols=ncols, note=cap_note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(pf::PolicyForecast; var=nothing, vars=nothing, dates=nothing,
                conf_level=DEFAULT_CI_MACRO, ncols=0, title="", save_path=nothing)

Plot counterfactual policy-implied forecast paths ([`PolicyForecast`](@ref)) with
uncertainty bands when draws are stored.
"""
function plot_result(pf::PolicyForecast{T}; var=nothing, vars=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MACRO, ncols::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    items = Tuple{String,Vector{T},Union{Nothing,Matrix{T}}}[
        (string(pf.outcomes[i]), pf.values[i], pf.draws === nothing ? nothing : pf.draws[i])
        for i in eachindex(pf.outcomes)
    ]
    names = String[it[1] for it in items]
    sel = _resolve_cf_sel(var !== nothing ? var : vars, names)
    shown = min(length(sel), 9)
    cap_note = _cap_note("variables", shown, length(sel), "vars")
    panels = _cf_series_panels("pol_fc", items[sel[1:shown]], pf.H, conf_level; dates=dates)

    ftitle = isempty(title) ? "Policy Counterfactual Forecast" : title
    sub = isempty(strip(pf.origin)) ? "" : "Origin: $(pf.origin)"
    p = _make_plot(panels; title=ftitle, subtitle=sub, ncols=ncols, note=cap_note)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(cr::ConstrainedOPPResult; view=:paths, dates=nothing, ncols=0, title="",
                save_path=nothing)

Plot a [`ConstrainedOPPResult`](@ref) (instrument/gap paths under `:paths` or
constrained ``\\delta^*`` under `:delta`), carrying binding-constraint metadata.
"""
function plot_result(cr::ConstrainedOPPResult{T}; view::Symbol=:paths,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    nb = length(cr.binding)
    ftitle = isempty(title) ?
        "Constrained OPP (:$(cr.method_used), $nb binding constraint$(nb == 1 ? "" : "s"))" :
        title
    return plot_result(cr.result; view=view, dates=dates, ncols=ncols,
                       title=ftitle, save_path=save_path)
end

"""
    plot_result(md::ModestyDiagnostic; vars=nothing, dates=nothing, ncols=0, title="",
                save_path=nothing)

Plot Leeper–Zha (2003) modesty paths ``\\eta_{h,v}`` with ``\\pm`` threshold
reference lines per outcome.
"""
function plot_result(md::ModestyDiagnostic{T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    sel = _resolve_cf_vars(vars, md.varnames)
    dlabs = _cf_coerce_dates(dates, md.H)
    ticks = dlabs === nothing ? "null" : _cf_tick_json(dlabs)
    xlab = dlabs === nothing ? "Horizon" : "Date"
    thr = Float64(md.threshold)
    refs = "[" *
           "{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}," *
           "{\"value\":$(_json(thr)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}," *
           "{\"value\":$(_json(-thr)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}" *
           "]"
    panels = _PanelSpec[]
    for sym in sel
        i = findfirst(==(sym), md.varnames)
        i === nothing && throw(ArgumentError("variable :$sym not found among $(md.varnames)"))
        id = _next_plot_id("cfmod")
        data = _keyed_rows_json(1:md.H, ["eta" => Float64.(md.eta[:, i])])
        s_json = _series_json(["η (modesty statistic)"], [_PLOT_SERIES[1]]; keys=["eta"])
        js = _render_line_js(id, data, s_json; ref_lines_json=refs,
                             x_ticks_json=ticks, integer_x=(dlabs === nothing),
                             xlabel=xlab, ylabel="η (SD units)")
        m_i = maximum(abs, @view(md.eta[:, i]))
        push!(panels, _PanelSpec(id, "$(sym) (max |η| = $(_fmt(m_i)))", js))
    end
    verdict = md.modest ? "modest" : "IMMODEST"
    ftitle = isempty(title) ?
        "Leeper–Zha modesty diagnostic ($verdict, threshold = ±$(_fmt(md.threshold)))" :
        title
    p = _make_plot(panels; title=ftitle, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(lw::LucasWedgeDecomposition; vars=nothing, dates=nothing, ncols=0,
                title="", save_path=nothing)

Plot the Sims–Zha / Lucas expectations-wedge decomposition (`News`, `Surprise`,
and `Expectations wedge`) per outcome.
"""
function plot_result(lw::LucasWedgeDecomposition{T};
                     vars::Union{AbstractVector,Nothing}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    sel = _resolve_cf_vars(vars, lw.outcomes)
    dlabs = _cf_coerce_dates(dates, lw.H)
    ticks = dlabs === nothing ? "null" : _cf_tick_json(dlabs)
    xlab = dlabs === nothing ? "Horizon" : "Date"
    panels = _PanelSpec[]
    for sym in sel
        i = findfirst(==(sym), lw.outcomes)
        i === nothing && throw(ArgumentError("outcome :$sym not found among $(lw.outcomes)"))
        id = _next_plot_id("cfwedge")
        data = _keyed_rows_json(1:lw.H,
                                ["news" => Vector{Float64}(lw.x_news[i]),
                                 "surp" => Vector{Float64}(lw.x_surprise[i]),
                                 "wedge" => Vector{Float64}(lw.x_wedge[i])])
        s_json = _series_json(["Anticipated (news)", "Unanticipated (surprise)", "Expectations wedge"],
                              [_PLOT_SERIES[1], _PLOT_SERIES[2], _PLOT_ALERT];
                              keys=["news", "surp", "wedge"],
                              dash=["", "5,3", "2,2"])
        js = _render_line_js(id, data, s_json; ref_lines_json=_CF_ZERO_REF,
                             x_ticks_json=ticks, integer_x=(dlabs === nothing),
                             xlabel=xlab, ylabel="Path")
        push!(panels, _PanelSpec(id, "$(sym) (wedge share = $(_fmt(lw.wedge_l2_share[i])))", js))
    end
    ftitle = isempty(title) ? "Lucas expectations-wedge decomposition: $(lw.rule_name)" : title
    p = _make_plot(panels; title=ftitle, ncols=ncols <= 0 ? min(2, length(panels)) : ncols)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(w::WoldRepresentation; var=nothing, shock=nothing, ncols=0,
                title="", save_path=nothing)

Plot the Wold moving-average impulse-response matrices ``\\Theta_h``
([`WoldRepresentation`](@ref)) over horizons ``h = 0 \\dots H-1``, with optional
16%–84% quantile bands when posterior `draws` are stored.
"""
function plot_result(w::WoldRepresentation{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    H, n, _ = size(w.Theta)
    vidxs = if var === nothing
        collect(1:n)
    elseif var isa AbstractVector
        Int[_resolve_var(v, w.varnames) for v in var]
    else
        Int[_resolve_var(var, w.varnames)]
    end
    sidxs = if shock === nothing
        collect(1:n)
    elseif shock isa AbstractVector
        Int[_resolve_var(s, w.varnames) for s in shock]
    else
        Int[_resolve_var(shock, w.varnames)]
    end
    xs = collect(0:(H - 1))
    has_draws = w.draws !== nothing
    panels = _PanelSpec[]
    for vi in vidxs, si in sidxs
        id = _next_plot_id("wold")
        pt = Float64.(w.Theta[:, vi, si])
        if has_draws
            lo = Vector{Float64}(undef, H)
            hi = Vector{Float64}(undef, H)
            for h in 1:H
                fin = Float64[Float64(v) for v in @view(w.draws[h, vi, si, :]) if isfinite(v)]
                if isempty(fin)
                    lo[h] = NaN; hi[h] = NaN
                else
                    lo[h] = quantile(fin, 0.16)
                    hi[h] = quantile(fin, 0.84)
                end
            end
            rows = [Pair{String,String}["x" => _json(xs[h]), "pt" => _json(pt[h]),
                                        "lo" => _json(lo[h]), "hi" => _json(hi[h])]
                    for h in 1:H]
            bands = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(_PLOT_SERIES[1])),\"alpha\":$(_PLOT_CI_ALPHA)}]"
        else
            rows = [Pair{String,String}["x" => _json(xs[h]), "pt" => _json(pt[h])]
                    for h in 1:H]
            bands = "[]"
        end
        s_json = _series_json(["Θ_h"], [_PLOT_SERIES[1]]; keys=["pt"])
        js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                             bands_json=bands, ref_lines_json=_CF_ZERO_REF,
                             integer_x=true, xlabel="Horizon", ylabel="Response")
        push!(panels, _PanelSpec(id, "$(w.varnames[vi]) ← u($(w.varnames[si]))", js))
    end
    nc = ncols <= 0 ? (length(sidxs) == 1 ? min(length(vidxs), 3) : length(sidxs)) : ncols
    ftitle = isempty(title) ?
        (has_draws ? "Wold Representation (16%–84% bands)" : "Wold Representation") : title
    p = _make_plot(panels; title=ftitle, ncols=nc)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
