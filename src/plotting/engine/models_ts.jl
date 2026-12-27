# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for model types: ARCH/GARCH/EGARCH/GJR/SV,
FactorModel, DynamicFactorModel, TimeSeriesData, PanelData.
"""

# =============================================================================
# Volatility Model Diagnostics (shared)
# =============================================================================

"""
Generate 3-panel volatility diagnostic Figure:
1. Returns
2. Conditional volatility (σₜ)
3. Standardized residuals (with ±2σ reference lines)
"""
function _plot_volatility_diagnostics(y::AbstractVector, cond_var::AbstractVector,
                                      model_name::String; title::String="",
                                      dates::Union{AbstractVector,Nothing}=nothing,
                                      stored_dates::Union{AbstractVector,Nothing}=nothing,
                                      save_path::Union{AbstractString,Nothing}=nothing)
    data_json = _volatility_data_json(y, cond_var)
    n = length(y)
    xs = collect(1:n)
    dlabels = _slice_plot_dates(dates, n; stored_dates=stored_dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    int_x = (dlabels === nothing)
    xlab = dlabels === nothing ? "Period" : "Date"

    # Panel 1: Returns
    id1 = _next_plot_id("vol_ret")
    s1 = _series_json(["Returns"], [_PLOT_SERIES[1]]; keys=["ret"])
    refs1 = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js1 = _render_line_js(id1, data_json, s1; integer_x=int_x, x_ticks_json=x_ticks_json,
                          ref_lines_json=refs1, xlabel="", ylabel="Returns")
    p1 = _PanelSpec(id1, "Returns", js1)

    # Panel 2: Conditional volatility
    id2 = _next_plot_id("vol_sig")
    s2 = _series_json(["Cond. Volatility (σ)"], [_PLOT_SERIES[2]]; keys=["vol"])
    js2 = _render_line_js(id2, data_json, s2; integer_x=int_x, x_ticks_json=x_ticks_json,
                          xlabel="", ylabel="σₜ")
    p2 = _PanelSpec(id2, "Conditional Volatility", js2)

    # Panel 3: Standardized residuals
    id3 = _next_plot_id("vol_zr")
    s3 = _series_json(["Std. Residuals"], [_PLOT_SERIES[3]]; keys=["std_resid"])
    refs3 = "[{\"value\":2,\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"4,3\"},{\"value\":-2,\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"4,3\"},{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js3 = _render_line_js(id3, data_json, s3; integer_x=int_x, x_ticks_json=x_ticks_json,
                          ref_lines_json=refs3, xlabel=xlab,
                          ylabel="zₜ = εₜ/σₜ")
    p3 = _PanelSpec(id3, "Standardized Residuals", js3)

    if isempty(title)
        title = "$model_name — Diagnostic Plots"
    end

    p = _make_plot([p1, p2, p3]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Volatility-model view helpers (lane-local, A5) — the standardized-residual
# diagnostics figure (PLT-24) and the news-impact curve (PLT-37). Both compose the
# frozen render/converter primitives; no renderer is defined here (A1).
# =============================================================================

# Standardized-residual four-panel diagnostics for a GARCH-family model (PLT-24). Every
# GARCH-family struct carries `standardized_residuals`; `fitted` is the mean equation
# (a constant μ for GARCH-MIDAS, which has no `fitted` field). Routed through the shared
# `_residual_diagnostics_panels` converter (A6).
function _vol_diag_plot(m, model_name::String; title::String="",
                        save_path::Union{AbstractString,Nothing}=nothing)
    sr = Float64[Float64(v) for v in m.standardized_residuals]
    ft = hasproperty(m, :fitted) ? Float64[Float64(v) for v in m.fitted] :
                                   fill(Float64(m.mu), length(sr))
    n = min(length(sr), length(ft))
    panels = _residual_diagnostics_panels(sr[end-n+1:end], ft[end-n+1:end]; standardized=true)
    isempty(title) && (title = "$model_name — Residual Diagnostics")
    p = _make_plot(panels; title=title, ncols=2)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# News-impact curve figure (PLT-37): the conditional variance σ²ₜ as a function of the
# previous shock εₜ₋₁, with a vertical reference line at ε=0. Asymmetric families
# (GJR/EGARCH/APARCH) show a steeper negative-shock branch (C6 — the docstring's
# "asymmetric parabola" becomes visible). `news_impact_curve` returns `(shocks, variance)`.
function _news_impact_plot(m, model_name::String; title::String="",
                           save_path::Union{AbstractString,Nothing}=nothing)
    nic = news_impact_curve(m)
    id = _next_plot_id("nic")
    rows = Vector{Pair{String,String}}[]
    for i in eachindex(nic.shocks)
        push!(rows, ["x" => _json(nic.shocks[i]), "niv" => _json(nic.variance[i])])
    end
    data = _json_array_of_objects(rows)
    s = _series_json(["News impact σ²"], [_PLOT_SERIES[1]]; keys=["niv"])
    refs = "[{\"value\":0,\"color\":\"$(_PLOT_ALERT)\",\"dash\":\"5,3\",\"axis\":\"x\"}]"
    js = _render_line_js(id, data, s; ref_lines_json=refs,
                         xlabel="Shock εₜ₋₁", ylabel="Conditional variance σ²ₜ")
    sub = "Conditional variance σ²ₜ as a function of lagged shock εₜ₋₁"
    isempty(title) && (title = "$model_name — News Impact Curve")
    p = _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# ARCHModel
# =============================================================================

"""
    plot_result(m::ARCHModel; view=:volatility, title="", save_path=nothing)

Plot ARCH model diagnostics.

- `view=:volatility` (default) — returns, conditional volatility, standardized residuals (3 panels).
- `view=:diagnostics` — the shared four-panel residual diagnostics on the standardized
  residuals (PLT-24).
"""
function plot_result(m::ARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "ARCH($(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "ARCH($(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for ARCHModel — use :volatility or :diagnostics"))
end

# =============================================================================
# GARCHModel
# =============================================================================

"""
    plot_result(m::GARCHModel; view=:volatility, title="", save_path=nothing)

Plot GARCH model diagnostics.

- `view=:volatility` (default) — returns, conditional volatility, standardized residuals.
- `view=:diagnostics` — four-panel standardized-residual diagnostics (PLT-24).
- `view=:news_impact` — the news-impact curve σ²ₜ(εₜ₋₁) with a vline at ε=0 (PLT-37).
"""
function plot_result(m::GARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "GARCH($(m.p),$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "GARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "GARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for GARCHModel — use :volatility, :diagnostics, or :news_impact"))
end

# =============================================================================
# EGARCHModel
# =============================================================================

"""
    plot_result(m::EGARCHModel; view=:volatility, title="", save_path=nothing)

Plot EGARCH model diagnostics. `view` ∈ (`:volatility`, `:diagnostics`, `:news_impact`) —
the asymmetric news-impact curve (steeper negative-shock branch) is drawn by
`view=:news_impact` (PLT-24/PLT-37).
"""
function plot_result(m::EGARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "EGARCH($(m.p),$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "EGARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "EGARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for EGARCHModel — use :volatility, :diagnostics, or :news_impact"))
end

# =============================================================================
# GJRGARCHModel
# =============================================================================

"""
    plot_result(m::GJRGARCHModel; view=:volatility, title="", save_path=nothing)

Plot GJR-GARCH model diagnostics. `view` ∈ (`:volatility`, `:diagnostics`, `:news_impact`)
— the leverage asymmetry is visible in `view=:news_impact` (PLT-24/PLT-37).
"""
function plot_result(m::GJRGARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "GJR-GARCH($(m.p),$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "GJR-GARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "GJR-GARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for GJRGARCHModel — use :volatility, :diagnostics, or :news_impact"))
end

# =============================================================================
# FIGARCHModel / FIEGARCHModel (EV-14, #422)
# =============================================================================

"""
    plot_result(m::FIGARCHModel; view=:volatility, title="", save_path=nothing)

Plot FIGARCH conditional-volatility diagnostics. `view` ∈ (`:volatility`, `:diagnostics`).
"""
function plot_result(m::FIGARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "FIGARCH($(m.p),d,$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "FIGARCH($(m.p),d,$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for FIGARCHModel — use :volatility or :diagnostics"))
end

"""
    plot_result(m::FIEGARCHModel; view=:volatility, title="", save_path=nothing)

Plot FIEGARCH conditional-volatility diagnostics. `view` ∈ (`:volatility`, `:diagnostics`).
"""
function plot_result(m::FIEGARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "FIEGARCH($(m.p),d,$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "FIEGARCH($(m.p),d,$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for FIEGARCHModel — use :volatility or :diagnostics"))
end

# =============================================================================
# IGARCHModel / APARCHModel / CGARCHModel (EV-15, #423)
# =============================================================================

"""
    plot_result(m::IGARCHModel; view=:volatility, title="", save_path=nothing)

Plot IGARCH conditional-volatility diagnostics. `view` ∈ (`:volatility`, `:diagnostics`,
`:news_impact`) (PLT-24/PLT-37).
"""
function plot_result(m::IGARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "IGARCH($(m.p),$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "IGARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "IGARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for IGARCHModel — use :volatility, :diagnostics, or :news_impact"))
end

"""
    plot_result(m::APARCHModel; view=:volatility, title="", save_path=nothing)

Plot APARCH conditional-volatility diagnostics. `view` ∈ (`:volatility`, `:diagnostics`,
`:news_impact`) — the power/asymmetry shape is visible in `view=:news_impact`
(PLT-24/PLT-37).
"""
function plot_result(m::APARCHModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "APARCH($(m.p),$(m.q))";
                                            dates=dates, stored_dates=m.dates,
                                            title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "APARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "APARCH($(m.p),$(m.q))"; title=title, save_path=save_path)
    end
    throw(ArgumentError("unknown view :$view for APARCHModel — use :volatility, :diagnostics, or :news_impact"))
end

"""
    plot_result(m::CGARCHModel; view=:components, title="", save_path=nothing)

Plot a Component-GARCH(1,1) fit.

- `view=:components` — permanent (`√q`) and transitory (`√max(σ²−q,0)`) volatility
  components over the sample.
- `view=:volatility` — the standard 3-panel volatility diagnostic figure.
- `view=:diagnostics` — four-panel standardized-residual diagnostics (PLT-24).
- `view=:news_impact` — the news-impact curve σ²ₜ(εₜ₋₁) (PLT-37).
"""
function plot_result(m::CGARCHModel{T}; view::Symbol=:components,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :components
        p = _cgarch_components_plot(m, title; dates=dates)
    elseif view === :volatility
        return _plot_volatility_diagnostics(m.y, m.conditional_variance, "Component-GARCH(1,1)";
                                             dates=dates, stored_dates=m.dates,
                                             title=title, save_path=save_path)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "Component-GARCH(1,1)"; title=title, save_path=save_path)
    elseif view === :news_impact
        return _news_impact_plot(m, "Component-GARCH(1,1)"; title=title, save_path=save_path)
    else
        throw(ArgumentError("unknown view $view — use :components, :volatility, :diagnostics, or :news_impact"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _cgarch_components_plot(m::CGARCHModel{T}, title::String;
                                 dates::Union{AbstractVector,Nothing}=nothing) where {T}
    id = _next_plot_id("cg_comp")
    n = length(m.conditional_variance)
    rows = Vector{Pair{String,String}}[]
    for i in 1:n
        perm = sqrt(max(m.permanent[i], zero(T)))
        trans = sqrt(max(m.transitory[i], zero(T)))
        push!(rows, ["x" => _json(i), "permanent" => _json(perm), "transitory" => _json(trans)])
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:n)
    dlabels = _slice_plot_dates(dates, n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    xlab = dlabels === nothing ? "Observation" : "Date"
    s_json = _series_json(["Permanent √q", "Transitory √(σ²−q)"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["permanent", "transitory"])
    js = _render_line_js(id, data_json, s_json; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Volatility")
    sub = "Permanent √q vs transitory √(σ² − q) conditional volatility"
    isempty(title) && (title = "Component-GARCH Volatility Decomposition")
    _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub)
end

# =============================================================================
# GARCHMIDASModel (EV-02, #410)
# =============================================================================

"""
    plot_result(m::GARCHMIDASModel; view=:components, title="", save_path=nothing)

Plot a GARCH-MIDAS fit.

- `view=:components` — overlay total conditional volatility `√σ²` and the
  long-run component `√τ` over the retained sample.
- `view=:weights` — the fitted Beta MIDAS weight curve `φ_k` versus lag `k`.
- `view=:diagnostics` — four-panel standardized-residual diagnostics (PLT-24).
"""
function plot_result(m::GARCHMIDASModel{T}; view::Symbol=:components,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :components
        p = _garch_midas_components_plot(m, title; dates=dates)
    elseif view === :weights
        p = _garch_midas_weight_plot(m, title)
    elseif view === :diagnostics
        return _vol_diag_plot(m, "GARCH-MIDAS"; title=title, save_path=save_path)
    else
        throw(ArgumentError("unknown view $view — use :components, :weights, or :diagnostics"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _garch_midas_components_plot(m::GARCHMIDASModel{T}, title::String;
                                      dates::Union{AbstractVector,Nothing}=nothing) where {T}
    id = _next_plot_id("gm_comp")
    n = length(m.conditional_variance)
    rows = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(rows, [
            "x" => _json(i),
            "total" => _json(sqrt(max(m.conditional_variance[i], zero(T)))),
            "longrun" => _json(sqrt(max(m.tau[i], zero(T)))),
        ])
    end
    data_json = _json_array_of_objects(rows)
    xs = collect(1:n)
    dlabels = _slice_plot_dates(dates, n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    xlab = dlabels === nothing ? "Retained HF observation" : "Date"
    s_json = _series_json(["Total √σ²", "Long-run √τ"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["total", "longrun"], dash=["", "6,3"])
    js = _render_line_js(id, data_json, s_json; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Volatility")
    sub = "Total conditional volatility √σ² vs low-frequency component √τ"
    isempty(title) && (title = "GARCH-MIDAS Volatility Components")
    _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub)
end

function _garch_midas_weight_plot(m::GARCHMIDASModel{T}, title::String) where {T}
    id = _next_plot_id("gm_w")
    rows = Vector{Pair{String,String}}[]
    for k in 1:m.K
        push!(rows, ["x" => _json(k), "w" => _json(m.weights[k]), "zero" => "0"])
    end
    data_json = _json_array_of_objects(rows)
    s_json = _series_json(["Weight φₖ"], [_PLOT_SERIES[1]]; keys=["w"])
    refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js = _render_line_js(id, data_json, s_json; integer_x=true,
                         ref_lines_json=refs, xlabel="MIDAS lag k", ylabel="Weight")
    sub = "Beta weighting scheme across high-frequency lags (K=$(m.K))"
    isempty(title) && (title = "GARCH-MIDAS Beta Weights (K=$(m.K))")
    _make_plot([_PanelSpec(id, "", js)]; title=title, subtitle=sub)
end

# =============================================================================
# SVModel
# =============================================================================

"""
    plot_result(m::SVModel; view=:volatility, title="", save_path=nothing)

Plot SV model diagnostics.

- `view=:volatility` (default) — returns, posterior volatility with credible band, standardized
  residuals (3 panels).
- `view=:diagnostics` — four-panel residual diagnostics on the already-standardized
  residuals `zₜ = yₜ/√σ̄²ₜ` (PLT-24).
"""
function plot_result(m::SVModel{T}; view::Symbol=:volatility,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :diagnostics
        sr = Float64[Float64(m.y[i]) / sqrt(max(Float64(m.volatility_mean[i]), 1e-12))
                     for i in eachindex(m.y)]
        ft = zeros(Float64, length(sr))   # SV assumes a zero conditional mean
        panels = _residual_diagnostics_panels(sr, ft; standardized=true)
        isempty(title) && (title = "Stochastic Volatility — Residual Diagnostics")
        p = _make_plot(panels; title=title, ncols=2)
        save_path !== nothing && save_plot(p, save_path)
        return p
    elseif view !== :volatility
        throw(ArgumentError("unknown view :$view for SVModel — use :volatility or :diagnostics"))
    end
    data_json = _sv_data_json(m.y, m.volatility_mean, m.volatility_quantiles,
                               m.quantile_levels)
    nq = length(m.quantile_levels)
    n = length(m.y)
    xs = collect(1:n)
    dlabels = _slice_plot_dates(dates, n; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(xs, dlabels)
    int_x = (dlabels === nothing)
    xlab = dlabels === nothing ? "Period" : "Date"

    # Panel 1: Returns
    id1 = _next_plot_id("sv_ret")
    s1 = _series_json(["Returns"], [_PLOT_SERIES[1]]; keys=["ret"])
    refs1 = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js1 = _render_line_js(id1, data_json, s1; integer_x=int_x, x_ticks_json=x_ticks_json,
                          ref_lines_json=refs1, xlabel="", ylabel="Returns")
    p1 = _PanelSpec(id1, "Returns", js1)

    # Panel 2: Posterior volatility with CI band
    id2 = _next_plot_id("sv_vol")
    s2 = _series_json(["Posterior mean σ"], [_PLOT_SERIES[2]]; keys=["vol_mean"])
    bands2 = nq >= 2 ?
        "[{\"lo_key\":\"q1\",\"hi_key\":\"q$(nq)\",\"color\":\"$(_PLOT_SERIES[2])\",\"alpha\":$(_PLOT_CI_ALPHA)}]" : "[]"
    js2 = _render_line_js(id2, data_json, s2; integer_x=int_x, x_ticks_json=x_ticks_json,
                          bands_json=bands2, xlabel="", ylabel="σₜ")
    p2 = _PanelSpec(id2, "Stochastic Volatility", js2)

    # Panel 3: Standardized residuals
    id3 = _next_plot_id("sv_zr")
    s3 = _series_json(["Std. Residuals"], [_PLOT_SERIES[3]]; keys=["std_resid"])
    refs3 = "[{\"value\":2,\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"4,3\"},{\"value\":-2,\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"4,3\"},{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    js3 = _render_line_js(id3, data_json, s3; integer_x=int_x, x_ticks_json=x_ticks_json,
                          ref_lines_json=refs3, xlabel=xlab, ylabel="zₜ")
    p3 = _PanelSpec(id3, "Standardized Residuals", js3)

    if isempty(title)
        title = "Stochastic Volatility Model — Diagnostic Plots"
    end

    p = _make_plot([p1, p2, p3]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# FactorModel
# =============================================================================

"""
    plot_result(fm::FactorModel; max_factors=5, max_eigs=10, title="", save_path=nothing)

Plot factor model: scree plot (eigenvalues) + extracted factor series.

Caps (raise to show more; the drawn count appears in the panel title, plotrule C7):
`max_factors=5` factor series, `max_eigs=10` scree eigenvalues.
"""
function plot_result(fm::FactorModel{T};
                     max_factors::Int=5, max_eigs::Int=10,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    # Panel 1: Scree plot (eigenvalues as bar chart)
    id1 = _next_plot_id("fm_scree")
    n_e_total = length(fm.eigenvalues)
    n_eig = min(n_e_total, max_eigs)
    rows1 = Vector{Pair{String,String}}[]
    for i in 1:n_eig
        push!(rows1, ["x" => _json("PC $i"), "eig" => _json(fm.eigenvalues[i])])
    end
    data1 = _json_array_of_objects(rows1)
    s1 = _series_json(["Eigenvalue"], [_PLOT_SERIES[1]]; keys=["eig"])
    js1 = _render_bar_js(id1, data1, s1; mode="grouped", ylabel="Eigenvalue")
    p1 = _PanelSpec(id1, _cap_title("Scree Plot", n_eig, n_e_total), js1)

    # Panel 2: Factor series
    id2 = _next_plot_id("fm_fac")
    T_obs, r = size(fm.factors)
    n_plot = min(r, max_factors)
    fac_names = ["Factor $i" for i in 1:n_plot]
    fac_colors = _colors_for(fac_names)
    data2 = _timeseries_data_json(fm.factors[:, 1:n_plot], fac_names)
    s2 = _series_json(fac_names, fac_colors; keys=["v$i" for i in 1:n_plot])
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=fm.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    js2 = _render_line_js(id2, data2, s2; integer_x=(dlabels === nothing),
                          x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Factor Value")
    p2 = _PanelSpec(id2, _cap_title("Extracted Factors", n_plot, r), js2)

    if isempty(title)
        title = "Static Factor Model (r=$(fm.r))"
    end

    p = _make_plot([p1, p2]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# DynamicFactorModel
# =============================================================================

"""
    plot_result(fm::DynamicFactorModel; max_factors=5, max_eigs=10, title="", save_path=nothing)

Plot dynamic factor model: scree + factor series.

Caps (raise to show more; the drawn count appears in the panel title, plotrule C7):
`max_factors=5` factor series, `max_eigs=10` scree eigenvalues.
"""
function plot_result(fm::DynamicFactorModel{T};
                     max_factors::Int=5, max_eigs::Int=10,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    # Panel 1: Scree
    id1 = _next_plot_id("dfm_scree")
    n_e_total = length(fm.eigenvalues)
    n_eig = min(n_e_total, max_eigs)
    rows1 = Vector{Pair{String,String}}[]
    for i in 1:n_eig
        push!(rows1, ["x" => _json("PC $i"), "eig" => _json(fm.eigenvalues[i])])
    end
    data1 = _json_array_of_objects(rows1)
    s1 = _series_json(["Eigenvalue"], [_PLOT_SERIES[1]]; keys=["eig"])
    js1 = _render_bar_js(id1, data1, s1; mode="grouped", ylabel="Eigenvalue")
    p1 = _PanelSpec(id1, _cap_title("Scree Plot", n_eig, n_e_total), js1)

    # Panel 2: Factor series
    id2 = _next_plot_id("dfm_fac")
    T_obs, r = size(fm.factors)
    n_plot = min(r, max_factors)
    fac_names = ["Factor $i" for i in 1:n_plot]
    data2 = _timeseries_data_json(fm.factors[:, 1:n_plot], fac_names)
    s2 = _series_json(fac_names, _colors_for(fac_names); keys=["v$i" for i in 1:n_plot])
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=fm.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    js2 = _render_line_js(id2, data2, s2; integer_x=(dlabels === nothing),
                          x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Factor Value")
    p2 = _PanelSpec(id2, _cap_title("Extracted Factors (VAR($(fm.p)))", n_plot, r), js2)

    if isempty(title)
        title = "Dynamic Factor Model (r=$(fm.r), p=$(fm.p))"
    end

    p = _make_plot([p1, p2]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# NOTE: plot_result(::TimeSeriesData) relocated to plotting/timeseries.jl and
# plot_result(::PanelData) relocated to plotting/panel.jl (PLT plotting overhaul,
# Wave-2 data-view lanes). See those files.

# =============================================================================
# OccBinIRF
# =============================================================================

"""
    plot_result(oirf::OccBinIRF; var=nothing, ncols=0, title="", save_path=nothing)

Plot OccBin IRF comparison: linear (dashed) vs piecewise-linear (solid) with
shaded binding-period rectangles for each variable.
"""
function plot_result(oirf::OccBinIRF{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    H, n_vars = size(oirf.piecewise)
    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, oirf.varnames) for v in var]
    else
        [_resolve_var(var, oirf.varnames)]
    end

    panels = _PanelSpec[]
    for j in vars_to_plot
        id = _next_plot_id("oirf")
        ptitle = oirf.varnames[j]

        # Build data JSON: {h, lin, pw, bind} (0-based impact h = 0..H-1)
        binding = vec(any(oirf.regime_history .> 0; dims=2))
        rows = Vector{Pair{String,String}}[]
        for h in 1:H
            push!(rows, [
                "h" => _json(h - 1),
                "lin" => _json(oirf.linear[h, j]),
                "pw" => _json(oirf.piecewise[h, j]),
                "bind" => _json(binding[h] ? 1 : 0),
            ])
        end
        data_json = _json_array_of_objects(rows)

        js = _render_occbin_panel_js(id, data_json;
                                     xlabel="Horizon", ylabel=oirf.varnames[j])
        push!(panels, _PanelSpec(id, ptitle, js))
    end

    if isempty(title)
        title = "OccBin IRF — Shock: $(oirf.shock_name)"
    end
    if ncols <= 0
        ncols = length(vars_to_plot) == 2 ? 2 : min(length(vars_to_plot), 3)
    end

    p = _make_plot(panels; title=title, ncols=ncols)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# =============================================================================
# OccBinSolution
# =============================================================================

"""
    plot_result(sol::OccBinSolution; var=nothing, ncols=0, title="", save_path=nothing)

Plot OccBin solution comparison: linear (dashed) vs piecewise-linear (solid) with
shaded binding-period rectangles for each variable.
"""
function plot_result(sol::OccBinSolution{T};
                     var::Union{Integer,AbstractString,Symbol,AbstractVector,Nothing}=nothing,
                     ncols::Int=0, title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    nperiods, n_vars = size(sol.piecewise_path)
    vars_to_plot = if var === nothing
        collect(1:n_vars)
    elseif var isa AbstractVector
        Int[_resolve_var(v, sol.varnames) for v in var]
    else
        [_resolve_var(var, sol.varnames)]
    end

    panels = _PanelSpec[]
    for j in vars_to_plot
        id = _next_plot_id("osol")
        ptitle = sol.varnames[j]

        # Build data JSON: {h, lin, pw, bind}
        binding = vec(any(sol.regime_history .> 0; dims=2))
        rows = Vector{Pair{String,String}}[]
        for h in 1:nperiods
            push!(rows, [
                "h" => _json(h),
                "lin" => _json(sol.linear_path[h, j]),
                "pw" => _json(sol.piecewise_path[h, j]),
                "bind" => _json(binding[h] ? 1 : 0),
            ])
        end
        data_json = _json_array_of_objects(rows)

        js = _render_occbin_panel_js(id, data_json;
                                     xlabel="Period", ylabel=sol.varnames[j])
        push!(panels, _PanelSpec(id, ptitle, js))
    end

    if isempty(title)
        title = "OccBin Piecewise-Linear Solution"
    end
    if ncols <= 0
        ncols = length(vars_to_plot) == 2 ? 2 : min(length(vars_to_plot), 3)
    end

    p = _make_plot(panels; title=title, ncols=ncols)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

# NOTE: plot_result(::BayesianDSGE) relocated to plotting/mcmc.jl (PLT plotting
# overhaul, Wave-2 MCMC lane; PLT-05 posterior-mean vline applied there).

# =============================================================================
# FAVARModel
# =============================================================================

"""
    plot_result(m::FAVARModel; title="", save_path=nothing)

Plot FAVAR model: extracted factor series.

Caps `max_factors=5` factor series; the drawn count appears in the panel title when
truncated (plotrule C7).
"""
function plot_result(m::FAVARModel{T};
                     max_factors::Int=5,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    r = m.n_factors
    n_plot = min(r, max_factors)
    fac_names = ["Factor $i" for i in 1:n_plot]
    fac_colors = _colors_for(fac_names)
    T_obs = size(m.factors, 1)
    data2 = _timeseries_data_json(m.factors[:, 1:n_plot], fac_names)
    s2 = _series_json(fac_names, fac_colors; keys=["v$i" for i in 1:n_plot])
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"

    id = _next_plot_id("favar_fac")
    js = _render_line_js(id, data2, s2; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Factor Value")
    p1 = _PanelSpec(id, _cap_title("Extracted Factors", n_plot, r), js)

    if isempty(title)
        title = "FAVAR Model (r=$(m.n_factors), p=$(m.p))"
    end

    p = _make_plot([p1]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# BayesianFAVARPosterior
# =============================================================================

"""
    plot_result(m::BayesianFAVARPosterior; title="", save_path=nothing)

Plot Bayesian FAVAR: posterior mean factor series with 68% credible intervals.

Caps `max_factors=5` factor panels; a figure note reports any truncation (C7).
"""
function plot_result(m::BayesianFAVARPosterior{T};
                     max_factors::Int=5,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    r = m.n_factors
    n_plot = min(r, max_factors)
    F_mean = dropdims(mean(m.factor_draws, dims=1), dims=1)  # T_obs x r
    F_lo = dropdims(mapslices(x -> quantile(x, 0.16), m.factor_draws; dims=1), dims=1)
    F_hi = dropdims(mapslices(x -> quantile(x, 0.84), m.factor_draws; dims=1), dims=1)
    T_obs_all = size(F_mean, 1)
    dlabels = _slice_plot_dates(dates, T_obs_all; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs_all), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"

    panels = _PanelSpec[]
    for j in 1:n_plot
        id = _next_plot_id("bfavar_f")
        fname = "Factor $j"
        T_obs = size(F_mean, 1)

        # Build data with mean + lo + hi
        rows = Vector{Pair{String,String}}[]
        for t in 1:T_obs
            push!(rows, [
                "x" => _json(t),
                "mean" => _json(F_mean[t, j]),
                "lo" => _json(F_lo[t, j]),
                "hi" => _json(F_hi[t, j])
            ])
        end
        data_json = _json_array_of_objects(rows)

        c = _PLOT_SERIES[mod1(j, length(_PLOT_SERIES))]
        s_json = _series_json([fname], [c]; keys=["mean"])
        bands_json = "[{\"lo_key\":\"lo\",\"hi_key\":\"hi\",\"color\":$(_json(c)),\"alpha\":$(_PLOT_CI_ALPHA)}]"
        js = _render_line_js(id, data_json, s_json; integer_x=(dlabels === nothing),
                             x_ticks_json=x_ticks_json,
                             bands_json=bands_json, xlabel=xlab, ylabel="")
        push!(panels, _PanelSpec(id, "$fname (68% CI)", js))
    end

    if isempty(title)
        title = "Bayesian FAVAR (r=$(m.n_factors), p=$(m.p))"
    end

    p = _make_plot(panels; title=title, ncols=min(n_plot, 2),
                   note=_cap_note("factors", n_plot, r, "max_factors"))
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# StructuralDFM
# =============================================================================

const _SDFM_PLOT_VIEWS = (:irf, :impact, :fevd, :factors, :shocks, :loadings)

"""
    plot_result(m::StructuralDFM; view=:irf, var=nothing, ncols=0, title="", save_path=nothing)

Plot a fitted structural DFM.

# Views
- `:irf` — panel structural IRFs (default)
- `:impact` — impact heatmap (observables × shocks at horizon 0)
- `:fevd` — panel FEVD stacked areas
- `:factors` — estimated factor series
- `:shocks` — structural shock series
- `:loadings` — loading heatmap (variables × factors)
"""
function plot_result(m::StructuralDFM{T};
                     view::Symbol=:irf,
                     var::Union{Nothing,Integer,AbstractString,Symbol}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     ncols::Int=0,
                     max_vars::Int=12,
                     max_factors::Int=5,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in _SDFM_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view: :$view. Use $(_SDFM_PLOT_VIEWS)"))
    p = if view === :irf
        _plot_sdfm_irf(m; var=var, ncols=ncols, title=title)
    elseif view === :impact
        _plot_sdfm_impact(m; max_vars=max_vars, title=title)
    elseif view === :fevd
        _plot_sdfm_fevd(m; var=var, ncols=ncols, title=title)
    elseif view === :factors
        _plot_sdfm_factors(m; max_factors=max_factors, dates=dates, title=title)
    elseif view === :shocks
        _plot_sdfm_shocks(m; dates=dates, title=title)
    else
        _plot_sdfm_loadings(m; max_vars=max_vars, title=title)
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _plot_sdfm_irf(m::StructuralDFM; var, ncols::Int, title::String)
    H = size(m.structural_irf, 1)
    H < 1 && (H = 40)
    r = irf(m, H)
    plot_result(r; title=isempty(title) ? "Structural DFM IRFs" : title,
                var=var, ncols=ncols)
end

function _plot_sdfm_impact(m::StructuralDFM{T}; max_vars::Int, title::String) where {T}
    H = size(m.structural_irf, 1)
    H < 1 && (H = 1)
    impact = irf(m, max(H, 1)).values[1, :, :]   # N × q
    N, q = size(impact)
    shown = min(N, max_vars)
    rows = String[m.varnames[i] for i in 1:shown]
    cols = copy(m.shock_names)
    id = _next_plot_id("sdfm_imp")
    data_json = _matrix_heatmap_json(impact[1:shown, :], rows, cols)
    js = _render_heatmap_js(id, data_json, _json(rows), _json(cols);
                            scale=:diverging, midpoint=0,
                            xlabel="Shock", ylabel="Variable", tip_label="Impact")
    ptitle = _cap_title("Impact (h = 0)", shown, N)
    fig = isempty(title) ? "Structural DFM impact" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=fig, ncols=1,
               note=_cap_note("variables", shown, N, "max_vars"))
end

function _plot_sdfm_fevd(m::StructuralDFM; var, ncols::Int, title::String)
    H = max(size(m.structural_irf, 1), 8)
    f = fevd(m, H; space=:panel)
    plot_result(f; var=var, ncols=ncols,
                title=isempty(title) ? "Structural DFM FEVD" : title)
end

function _plot_sdfm_factors(m::StructuralDFM; max_factors::Int, title::String,
                            dates::Union{AbstractVector,Nothing}=nothing)
    F = factors(m)
    T_obs, r = size(F)
    n_plot = min(r, max_factors)
    names = ["Factor $i" for i in 1:n_plot]
    id = _next_plot_id("sdfm_fac")
    data = _timeseries_data_json(F[:, 1:n_plot], names)
    s = _series_json(names, _colors_for(names); keys=["v$i" for i in 1:n_plot])
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    js = _render_line_js(id, data, s; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Factor")
    ptitle = _cap_title("Factors", n_plot, r)
    fig = isempty(title) ? "Structural DFM factors" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=fig, ncols=1,
               note=_cap_note("factors", n_plot, r, "max_factors"))
end

function _plot_sdfm_shocks(m::StructuralDFM; title::String,
                           dates::Union{AbstractVector,Nothing}=nothing)
    ε = structural_shocks(m)
    T_obs = size(ε, 1)
    names = copy(m.shock_names)
    q = length(names)
    id = _next_plot_id("sdfm_shk")
    data = _timeseries_data_json(ε, names)
    s = _series_json(names, _colors_for(names); keys=["v$i" for i in 1:q])
    refs = "[{\"value\":0,\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"4,3\"}]"
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    js = _render_line_js(id, data, s; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel="Shock",
                         ref_lines_json=refs)
    fig = isempty(title) ? "Structural DFM shocks" : title
    _make_plot([_PanelSpec(id, "Structural shocks", js)]; title=fig, ncols=1)
end

function _plot_sdfm_loadings(m::StructuralDFM; max_vars::Int, title::String)
    Λ = loadings(m)
    N, r = size(Λ)
    shown = min(N, max_vars)
    rows = String[m.varnames[i] for i in 1:shown]
    cols = ["Factor $j" for j in 1:r]
    id = _next_plot_id("sdfm_load")
    data_json = _matrix_heatmap_json(Λ[1:shown, :], rows, cols)
    js = _render_heatmap_js(id, data_json, _json(rows), _json(cols);
                            scale=:diverging, midpoint=0,
                            xlabel="Factor", ylabel="Variable", tip_label="Loading")
    ptitle = _cap_title("Loadings", shown, N)
    fig = isempty(title) ? "Structural DFM loadings" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=fig, ncols=1,
               note=_cap_note("variables", shown, N, "max_vars"))
end

# =============================================================================
# GeneralizedDynamicFactorModel
# =============================================================================

const _GDFM_PLOT_VIEWS = (:eigenvalues, :common, :variance)

"""
    plot_result(m::GeneralizedDynamicFactorModel; view=:eigenvalues, var=nothing, title="", save_path=nothing)

Plot a fitted generalized dynamic factor model.

# Views
- `:eigenvalues` — first `min(q+2, 6)` dynamic eigenvalues against frequency (log₁₀ scale)
- `:common` — overlay of `x_i` and the common component `χ_i` for `var=`
- `:variance` — per-variable common-variance share
"""
function plot_result(m::GeneralizedDynamicFactorModel{T};
                     view::Symbol=:eigenvalues,
                     var::Union{Nothing,Integer,AbstractString,Symbol}=nothing,
                     dates::Union{AbstractVector,Nothing}=nothing,
                     max_eigs::Int=6,
                     max_vars::Int=20,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in _GDFM_PLOT_VIEWS || throw(ArgumentError(
        "Unknown view: :$view. Use $(_GDFM_PLOT_VIEWS)"))
    p = if view === :eigenvalues
        _plot_gdfm_eigenvalues(m; max_eigs=max_eigs, title=title)
    elseif view === :common
        _plot_gdfm_common(m; var=var, dates=dates, title=title)
    else
        _plot_gdfm_variance(m; max_vars=max_vars, title=title)
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

function _plot_gdfm_eigenvalues(m::GeneralizedDynamicFactorModel{T};
                                max_eigs::Int, title::String) where {T}
    dat = spectral_eigenvalue_plot_data(m)
    freq = dat.frequencies
    ev = dat.eigenvalues                      # N × n_freq
    n_eigs_total = size(ev, 1)
    n_plot = min(max(m.q + 2, 1), max_eigs, n_eigs_total)
    names = ["λ$i" for i in 1:n_plot]
    rows = Vector{Pair{String,String}}[]
    floor = T(1e-12)
    for j in 1:length(freq)
        row = Pair{String,String}["x" => _json(freq[j])]
        for i in 1:n_plot
            push!(row, "v$i" => _json(log10(max(ev[i, j], floor))))
        end
        push!(rows, row)
    end
    id = _next_plot_id("gdfm_eig")
    data = _json_array_of_objects(rows)
    s = _series_json(names, _colors_for(names); keys=["v$i" for i in 1:n_plot])
    js = _render_line_js(id, data, s; xlabel="Frequency", ylabel="log₁₀ eigenvalue")
    ptitle = _cap_title("Dynamic eigenvalues", n_plot, n_eigs_total)
    fig = isempty(title) ? "GDFM dynamic eigenvalues" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=fig, ncols=1,
               note=_cap_note("eigenvalues", n_plot, n_eigs_total, "max_eigs"))
end

function _plot_gdfm_common(m::GeneralizedDynamicFactorModel; var, title::String,
                           dates::Union{AbstractVector,Nothing}=nothing)
    i = _resolve_var(var, m.varnames, 1)
    names = [m.varnames[i], "Common"]
    Y = hcat(m.X[:, i], m.common_component[:, i])
    T_obs = size(Y, 1)
    id = _next_plot_id("gdfm_com")
    data = _timeseries_data_json(Y, names)
    s = _series_json(names, [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["v1", "v2"])
    dlabels = _slice_plot_dates(dates, T_obs; stored_dates=m.dates, tail=true)
    x_ticks_json = dlabels === nothing ? "null" : _x_ticks_json(collect(1:T_obs), dlabels)
    xlab = dlabels === nothing ? "Period" : "Date"
    js = _render_line_js(id, data, s; integer_x=(dlabels === nothing),
                         x_ticks_json=x_ticks_json, xlabel=xlab, ylabel=m.varnames[i])
    fig = isempty(title) ? "GDFM common component" : title
    _make_plot([_PanelSpec(id, names[1], js)]; title=fig, ncols=1)
end

function _plot_gdfm_variance(m::GeneralizedDynamicFactorModel; max_vars::Int, title::String)
    share = common_variance_share(m)
    N = length(share)
    shown = min(N, max_vars)
    rows = Vector{Pair{String,String}}[]
    for i in 1:shown
        push!(rows, ["x" => _json(m.varnames[i]), "share" => _json(share[i])])
    end
    id = _next_plot_id("gdfm_var")
    data = _json_array_of_objects(rows)
    s = _series_json(["Common share"], [_PLOT_SERIES[1]]; keys=["share"])
    js = _render_bar_js(id, data, s; mode="grouped", orientation="h", xlabel="Share", ylabel="")
    ptitle = _cap_title("Common-variance share", shown, N)
    fig = isempty(title) ? "GDFM variance shares" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=fig, ncols=1,
               note=_cap_note("variables", shown, N, "max_vars"))
end

