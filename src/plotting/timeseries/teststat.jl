# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Hypothesis-test plotting dispatches (D3.js, zero external deps).
# EV-30 (#438): the signature explosive-bubble chart — the backward sup-ADF
# (BSADF) sequence against its 95% critical-value sequence, with the stamped
# bubble episodes shaded. This is the standard PSY (2015) central-bank monitor.
# =============================================================================

"""
    plot_result(r::BubbleResult; title="", save_path=nothing)

Draw the sup-ADF bubble monitor: the BSADF sequence and its 95% critical-value
sequence as two lines (right-tailed — exuberance where BSADF pierces the CV),
with the date-stamped bubble [`episodes`](@ref BubbleResult) shaded. The x-axis
is the level index of `y` (`r2_index`), so shaded regions line up with the
user's calendar.
"""
function plot_result(r::BubbleResult{T};
                     dates::Union{AbstractVector,Nothing}=nothing,
                     shade::Union{AbstractVector,Nothing}=nothing,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    id = _next_plot_id("bubble")
    max_idx = isempty(r.r2_index) ? r.nobs : maximum(r.r2_index)
    eff_dates = if dates !== nothing
        dvec = _coerce_date_labels(dates)
        dvec !== nothing && length(dvec) < max_idx && throw(ArgumentError(
            "dates length ($(length(dvec))) must be >= $max_idx"))
        dvec
    elseif r.dates !== nothing && length(r.dates) >= max_idx
        _coerce_date_labels(r.dates)
    else
        nothing
    end
    r2_labels = eff_dates === nothing ? nothing : String[eff_dates[idx] for idx in r.r2_index]
    x_ticks_json = r2_labels === nothing ? "null" : _x_ticks_json(r.r2_index, r2_labels)
    regions_json = _resolve_shade_regions(shade, r.r2_index, r2_labels)
    xlabel = eff_dates === nothing ? "Observation index" : "Date"

    # Vertical shading extent for episodes (span the plotted y-range).
    yall = vcat(collect(r.bsadf), collect(r.cv_seq))
    yall = filter(isfinite, yall)
    ylo = isempty(yall) ? -1.0 : minimum(yall)
    yhi = isempty(yall) ? 1.0 : maximum(yall)
    ypad = (yhi - ylo) * 0.10 + eps(Float64)
    shade_lo = ylo - ypad
    shade_hi = yhi + ypad

    in_episode(idx) = any(ep -> ep[1] <= idx <= ep[2], r.episodes)

    rows = Vector{Pair{String,String}}[]
    for k in eachindex(r.r2_index)
        idx = r.r2_index[k]
        shaded = in_episode(idx)
        push!(rows, [
            "x" => _json(idx),
            "bsadf" => _json(r.bsadf[k]),
            "cv95" => _json(r.cv_seq[k]),
            "ep_lo" => (shaded ? _json(shade_lo) : "null"),
            "ep_hi" => (shaded ? _json(shade_hi) : "null"),
        ])
    end
    data_json = _json_array_of_objects(rows)

    seq_name = r.kind == :sadf ? "Recursive ADF" : "BSADF"
    s_json = _series_json([seq_name, "95% Critical Value"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["bsadf", "cv95"], dash=["", "6,3"])
    bands = "[{\"lo_key\":\"ep_lo\",\"hi_key\":\"ep_hi\",\"color\":\"$(_PLOT_ALERT)\",\"alpha\":0.18}]"

    js = _render_line_js(id, data_json, s_json;
                         bands_json=bands, regions_json=regions_json,
                         x_ticks_json=x_ticks_json, integer_x=(eff_dates === nothing),
                         xlabel=xlabel, ylabel="sup-ADF statistic")
    kind_name = r.kind == :sadf ? "SADF" : "GSADF"
    panels = [_PanelSpec(id, "$(kind_name) Bubble Monitor", js)]

    if isempty(title)
        n_ep = length(r.episodes)
        title = string(kind_name, " Explosive-Behaviour Monitor (",
                       n_ep, n_ep == 1 ? " episode" : " episodes", ", n=", r.nobs, ")")
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Single-statistic unit-root tests — statistic-vs-CV horizontal bar (#841 PR1)
# =============================================================================

# Shared shape: one statistic vs its 1/5/10% critical values via
# `_teststat_bar_panel` (teststat_breaks.jl), with the reject decision at the
# `level`% CV stated in the panel subtitle. Left-tailed tests (ADF, PP, ERS:
# statistic below CV rejects the unit root) pass `left=true`; right-tailed
# tests (KPSS: statistic above CV rejects stationarity) pass `left=false`.
function _unitroot_bar_plot(prefix::String, stat_label::AbstractString,
                             stat::Real, cv::AbstractDict, left::Bool,
                             ftitle::String, ptitle::String;
                             title::String="",
                             save_path::Union{AbstractString,Nothing}=nothing,
                             alpha::Real=0.05)
    a = _validate_plot_alpha(alpha)
    id = _next_plot_id(prefix)
    js = _teststat_bar_panel(id, stat_label, stat, cv)
    c = _cv_at(cv, a)
    rej = c === nothing ? "n/a" :
        ((left ? stat < c : stat > c) ? "reject H₀" : "fail to reject H₀")
    ft = isempty(title) ? ftitle : title
    p = _make_plot([_PanelSpec(id, "$(ptitle) — $(_alpha_label(a)): $(rej)", js)]; title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::ADFResult; title="", save_path=nothing, alpha=0.05)

Augmented Dickey–Fuller test: a horizontal bar comparing the ADF t-statistic to
its 1/5/10% critical values (left-tailed: below CV rejects the unit root). The
lag order and regression specification are stated in the panel subtitle alongside
the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::ADFResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("adf", "ADF statistic", r.statistic, r.critical_values, true,
        "Augmented Dickey–Fuller Unit-Root Test",
        "lags=$(r.lags), $(r.regression)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::KPSSResult; title="", save_path=nothing, alpha=0.05)

KPSS stationarity test: a horizontal bar comparing the KPSS statistic to its
1/5/10% critical values (right-tailed: above CV rejects stationarity). The
bandwidth and regression specification are stated in the panel subtitle alongside
the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::KPSSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("kpss", "KPSS statistic", r.statistic, r.critical_values, false,
        "KPSS Stationarity Test",
        "bandwidth=$(r.bandwidth), $(r.regression)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PPResult; title="", save_path=nothing, alpha=0.05)

Phillips–Perron test: a horizontal bar comparing the PP statistic to its
1/5/10% critical values (left-tailed: below CV rejects the unit root). The
bandwidth and regression specification are stated in the panel subtitle alongside
the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::PPResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("pp", "PP statistic", r.statistic, r.critical_values, true,
        "Phillips–Perron Unit-Root Test",
        "bandwidth=$(r.bandwidth), $(r.regression)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::ERSResult; title="", save_path=nothing, alpha=0.05)

Elliott–Rothenberg–Stock point-optimal test: a horizontal bar comparing the `P_T`
statistic to its 1/5/10% critical values (left-tailed: below CV rejects the unit
root). The regression specification is stated in the panel subtitle alongside the
reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::ERSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("ers", "ERS P_T statistic", r.P_T, r.critical_values, true,
        "ERS Point-Optimal Unit-Root Test",
        "$(r.regression)";
        title=title, save_path=save_path, alpha=alpha)
end

# =============================================================================
# Multi-statistic + panel unit-root tests (#841 PR2)
# =============================================================================

# Standard-normal reference bars for asymptotically N(0,1) statistics (LLC, IPS,
# Breitung, Hadri): the 1/5/10% CVs are universal normal quantiles — the same
# distribution the stored p-values are computed from — not stored per result.
function _normal_bar_plot(prefix::String, stat_label::AbstractString, stat::Real,
                           left::Bool, ftitle::String, ptitle::String;
                           title::String="",
                           save_path::Union{AbstractString,Nothing}=nothing,
                           alpha::Real=0.05)
    q = _validate_plot_alpha(alpha)
    cv = Dict(1 => quantile(Normal(), left ? 0.01 : 0.99),
              5 => quantile(Normal(), left ? 0.05 : 0.95),
              10 => quantile(Normal(), left ? 0.10 : 0.90))
    id = _next_plot_id(prefix)
    js = _teststat_bar_panel(id, stat_label, stat, cv)
    z = quantile(Normal(), left ? q : 1 - q)
    rej = (left ? stat < z : stat > z) ? "reject H₀" : "fail to reject H₀"
    ft = isempty(title) ? ftitle : title
    p = _make_plot([_PanelSpec(id, "$(ptitle) — $(_alpha_label(q)): $(rej)", js)]; title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::NgPerronResult; title="", save_path=nothing, alpha=0.05)

Ng–Perron (2001) tests: a grouped bar comparing each of the four statistics
(`MZa`, `MZt`, `MSB`, `MPT`) to its own significance level `alpha` (default `0.05`;
all four reject the unit root below their CV). The regression specification is
stated in the subtitle alongside the count of rejections.
"""
function plot_result(r::NgPerronResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    a = _validate_plot_alpha(alpha)
    albl = _alpha_label(a)
    stats = [r.MZa, r.MZt, r.MSB, r.MPT]
    cvs = [_cv_at(r.critical_values[k], a) for k in (:MZa, :MZt, :MSB, :MPT)]
    s_json = _series_json(["Statistic", "$(albl) CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                          keys=["stat", "cv"])
    # Split negative-scale (MZa, MZt) and positive-scale (MSB, MPT) into separate panels (#1037)
    id1 = _next_plot_id("ngp_mz")
    js1 = _render_bar_js(id1, _grouped_stat_cv_json(["MZa", "MZt"], stats[1:2], cvs[1:2]),
                         s_json; mode="grouped", orientation="v",
                         xlabel="Statistic", ylabel="Value")
    id2 = _next_plot_id("ngp_ms")
    js2 = _render_bar_js(id2, _grouped_stat_cv_json(["MSB", "MPT"], stats[3:4], cvs[3:4]),
                         s_json; mode="grouped", orientation="v",
                         xlabel="Statistic", ylabel="Value")
    nrej = count(i -> cvs[i] !== nothing && stats[i] < cvs[i], eachindex(stats))
    isempty(title) && (title = "Ng–Perron Unit-Root Tests")
    p1 = _PanelSpec(id1, "MZa & MZt ($(r.regression) — $(nrej)/4 reject H₀ at $(albl))", js1)
    p2 = _PanelSpec(id2, "MSB & MPT", js2)
    p = _make_plot([p1, p2]; title=title, ncols=2)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::HEGYResult; title="", save_path=nothing, alpha=0.05)

HEGY seasonal unit-root test: two grouped-bar panels — the zero-frequency and
Nyquist t-statistics vs their own critical values at significance level `alpha` (left-tailed), and the harmonic-pair
joint F-statistics vs the common pair-F CV (right-tailed). The joint `F_seasonal`
and `F_all` values carry no stored CVs, so they are reported in the subtitle,
not drawn.
"""
function plot_result(r::HEGYResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    a = _validate_plot_alpha(alpha)
    albl = _alpha_label(a)
    id1 = _next_plot_id("hegy_t")
    tstats = [r.t_zero, r.t_nyquist]
    tcvs = [_cv_at(r.t_zero_cv, a), _cv_at(r.t_nyquist_cv, a)]
    js1 = _render_bar_js(id1,
        _grouped_stat_cv_json(["t(π₁) zero", "t(π₂) Nyquist"], tstats, tcvs),
        _series_json(["Statistic", "$(albl) CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                     keys=["stat", "cv"]);
        mode="grouped", orientation="v", xlabel="Frequency", ylabel="t-statistic")
    id2 = _next_plot_id("hegy_f")
    flabels = ["F(ω=$(_fmt(w; digits=3)))" for w in r.pair_freqs]
    fcvs = [_cv_at(r.pair_F_cv, a) for _ in r.pair_F]
    js2 = _render_bar_js(id2,
        _grouped_stat_cv_json(flabels, collect(r.pair_F), fcvs),
        _series_json(["Statistic", "$(albl) CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                     keys=["stat", "cv"]);
        mode="grouped", orientation="v", xlabel="Harmonic pair", ylabel="F-statistic")
    isempty(title) && (title = "HEGY Seasonal Unit-Root Test")
    ptitle1 = "t-stats vs $(albl) CVs (left-tailed)"
    ptitle2 = "F_seasonal=$(_fmt(r.F_seasonal; digits=3)), " *
              "F_all=$(_fmt(r.F_all; digits=3)) (no stored CVs)"
    p = _make_plot([_PanelSpec(id1, ptitle1, js1),
                    _PanelSpec(id2, ptitle2, js2)]; title=title)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::LLCResult; title="", save_path=nothing, alpha=0.05)

Levin–Lin–Chu panel unit-root test: the standardized `t*` statistic (N(0,1)
under the unit-root null) against standard-normal 1/5/10% CVs (left-tailed).
The deterministic specification and cross-section size are stated in the
subtitle alongside the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::LLCResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _normal_bar_plot("llc", "LLC t* statistic", r.statistic, true,
        "Levin–Lin–Chu Panel Unit-Root Test",
        "$(r.deterministic), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::IPSResult; title="", save_path=nothing, alpha=0.05)

Im–Pesaran–Shin panel unit-root test: the standardized `W_tbar` statistic
(N(0,1) under the unit-root null) against standard-normal CVs (left-tailed).
The mean per-unit t (`tbar`) and cross-section size are stated in the subtitle
alongside the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::IPSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _normal_bar_plot("ips", "IPS W_tbar statistic", r.statistic, true,
        "Im–Pesaran–Shin Panel Unit-Root Test",
        "tbar=$(_fmt(r.tbar; digits=3)), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::BreitungPanelResult; title="", save_path=nothing, alpha=0.05)

Breitung panel unit-root test: the `λ` statistic (N(0,1) under the unit-root
null) against standard-normal CVs (left-tailed). The deterministic
specification and cross-section size are stated in the subtitle alongside the
reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::BreitungPanelResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _normal_bar_plot("breitung", "Breitung λ statistic", r.statistic, true,
        "Breitung Panel Unit-Root Test",
        "$(r.deterministic), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::FisherPanelResult; title="", save_path=nothing, alpha=0.05)

Fisher-type panel unit-root test: the four combination p-values (`P`, `Z`,
`L*`, `Pm`) as bars against the significance level `α` (default 5%). Each
combination lives on its own statistic scale, so p-values — uniform on [0,1]
— are the comparable quantity. The base test and selected combination are
stated in the subtitle alongside the rejection count.
"""
function plot_result(r::FisherPanelResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    α = _validate_plot_alpha(alpha)
    id = _next_plot_id("fisherp")
    labels = ["P (MW)", "Z (Choi)", "L* (logit)", "Pm"]
    pvs = [r.P_pvalue, r.Z_pvalue, r.Lstar_pvalue, r.Pm_pvalue]
    data_json = _grouped_stat_cv_json(labels, pvs, fill(α, 4))
    s_json = _series_json(["p-value", "α = $(α)"], [_PLOT_SERIES[1], _PLOT_ALERT];
                          keys=["stat", "cv"])
    js = _render_bar_js(id, data_json, s_json; mode="grouped", orientation="v",
                        xlabel="Combination", ylabel="p-value")
    nrej = count(pv -> pv < α, pvs)
    isempty(title) && (title = "Fisher-Type Panel Unit-Root Test")
    ptitle = "base=$(r.base), combine=$(r.combine) — $(nrej)/4 reject at $(_alpha_label(α))"
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=title)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::HadriResult; title="", save_path=nothing, alpha=0.05)

Hadri panel stationarity test: the standardized `Z` statistic (N(0,1) under the
stationarity null) against standard-normal CVs (right-tailed: above CV rejects
stationarity). The mean LM statistic and deterministic specification are stated
in the subtitle alongside the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::HadriResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _normal_bar_plot("hadri", "Hadri Z statistic", r.statistic, false,
        "Hadri Panel Stationarity Test",
        "LM̄=$(_fmt(r.LM; digits=3)), $(r.deterministic)";
        title=title, save_path=save_path, alpha=alpha)
end

# =============================================================================
# Panel unit-root set 2 + cointegration (#841 PR3)
# =============================================================================

# Grouped statistics vs per-statistic standard-normal CVs. `right[i]` selects
# the upper tail for `stats[i]` (Pedroni panel-v); all others use the lower
# tail. Rejections are counted with each statistic's own tail.
function _grouped_normal_plot(prefix::String, labels::AbstractVector,
                               stats::AbstractVector, right::AbstractVector{Bool},
                               ftitle::String, ptitle::String;
                               title::String="",
                               save_path::Union{AbstractString,Nothing}=nothing,
                               alpha::Real=0.05)
    α = _validate_plot_alpha(alpha)
    albl = _alpha_label(α)
    cvs = [r ? quantile(Normal(), 1 - α) : quantile(Normal(), α) for r in right]
    id = _next_plot_id(prefix)
    js = _render_bar_js(id,
        _grouped_stat_cv_json(labels, stats, cvs),
        _series_json(["Statistic", "$(albl) CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                     keys=["stat", "cv"]);
        mode="grouped", orientation="v", xlabel="Statistic", ylabel="Value")
    nrej = count(i -> right[i] ? stats[i] > cvs[i] : stats[i] < cvs[i],
                 eachindex(stats))
    ft = isempty(title) ? ftitle : title
    p = _make_plot([_PanelSpec(id, "$(ptitle) — $(nrej)/$(length(stats)) reject H₀ at $(albl)", js)];
                   title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# P-values as bars against the significance level: the comparable quantity when
# member statistics live on different scales (Fisher combos, PANIC pooling,
# residual-cointegration tests without stored CVs).
function _pvalue_bar_plot(prefix::String, labels::AbstractVector,
                           pvalues::AbstractVector, ftitle::String, ptitle::String;
                           title::String="",
                           save_path::Union{AbstractString,Nothing}=nothing,
                           alpha::Real=0.05)
    α = _validate_plot_alpha(alpha)
    id = _next_plot_id(prefix)
    js = _render_bar_js(id,
        _grouped_stat_cv_json(labels, pvalues, fill(α, length(pvalues))),
        _series_json(["p-value", "α = $(α)"], [_PLOT_SERIES[1], _PLOT_ALERT];
                     keys=["stat", "cv"]);
        mode="grouped", orientation="h", xlabel="p-value", ylabel="")
    nrej = count(pv -> pv < α, pvalues)
    ft = isempty(title) ? ftitle : title
    p = _make_plot([_PanelSpec(id, "$(ptitle) — $(nrej)/$(length(pvalues)) reject at $(_alpha_label(α))", js)];
                   title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::MoonPerronResult; title="", save_path=nothing, alpha=0.05)

Moon–Perron panel unit-root test: the two factor-adjusted statistics (`t_a*`,
`t_b*`, N(0,1) under the unit-root null) against standard-normal CVs
(left-tailed). The number of estimated factors is stated in the subtitle
alongside the rejection count at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::MoonPerronResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _grouped_normal_plot("moonperron", ["t_a*", "t_b*"],
        [r.t_a_statistic, r.t_b_statistic], [false, false],
        "Moon–Perron Panel Unit-Root Test", "factors=$(r.n_factors), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PANICResult; title="", save_path=nothing, alpha=0.05)

PANIC pooled + idiosyncratic unit-root p-values as bars against `α` (default
5%): the pooled p-value first, then per-unit p-values (capped at 11 units with
a cap note). The pooling method and factor count are stated in the subtitle
alongside the rejection count.
"""
function plot_result(r::PANICResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    nshow = min(length(r.individual_pvalues), 11)
    labels = vcat(["pooled"], ["unit $i" for i in 1:nshow])
    pvs = vcat([r.pooled_pvalue], r.individual_pvalues[1:nshow])
    capnote = length(r.individual_pvalues) > nshow ?
        " (showing $(nshow) of $(length(r.individual_pvalues)) units)" : ""
    _pvalue_bar_plot("panic", labels, pvs, "PANIC Panel Unit-Root Test",
        "$(r.method), factors=$(r.n_factors)$(capnote)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PesaranCIPSResult; title="", save_path=nothing, alpha=0.05)

Pesaran CIPS panel unit-root test: a horizontal bar comparing the CIPS
statistic to its 1/5/10% critical values (left-tailed). Lags, deterministic
case, and cross-section size are stated in the subtitle alongside the reject
decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::PesaranCIPSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("cips", "CIPS statistic", r.cips_statistic,
        r.critical_values, true,
        "Pesaran CIPS Panel Unit-Root Test",
        "lags=$(r.lags), $(r.deterministic), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::KaoResult; title="", save_path=nothing, alpha=0.05)

Kao residual-based panel cointegration test: the five DF-type statistics (all
N(0,1), left-tailed) against standard-normal CVs. The pooled AR coefficient
and cross-section size are stated in the subtitle alongside the rejection
count at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::KaoResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _grouped_normal_plot("kao", r.names, collect(r.statistics),
        fill(false, length(r.statistics)),
        "Kao Panel Cointegration Test", "ρ̂=$(_fmt(r.rho; digits=3)), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PedroniResult; title="", save_path=nothing, alpha=0.05)

Pedroni residual-based panel cointegration test: the seven statistics against
standard-normal CVs — `panel-v` is right-tailed, the other six left-tailed
(the per-bar CV reflects each statistic's own tail). Trend case and
cross-section size are stated in the subtitle alongside the rejection count at
the significance level `alpha` (default `0.05`).
"""
function plot_result(r::PedroniResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    right = [nm == "panel-v" for nm in r.names]
    _grouped_normal_plot("pedroni", r.names, collect(r.statistics), right,
        "Pedroni Panel Cointegration Test",
        "$(r.trend), N=$(r.n_units) (panel-v right-tailed)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::WesterlundResult; title="", save_path=nothing, alpha=0.05)

Westerlund ECM panel cointegration test: `Gt`, `Ga`, `Pt`, `Pa` (all N(0,1),
left-tailed) against standard-normal CVs. Trend case and bootstrap replication
count are stated in the subtitle alongside the rejection count at significance level `alpha` (default `0.05`).
"""
function plot_result(r::WesterlundResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _grouped_normal_plot("westerlund", r.names, collect(r.statistics),
        fill(false, length(r.statistics)),
        "Westerlund Panel Cointegration Test",
        "$(r.trend), bootstrap=$(r.bootstrap), N=$(r.n_units)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::EngleGrangerResult; title="", save_path=nothing, alpha=0.05)

Engle–Granger residual cointegration test: the residual-ADF p-value as a bar
against `α` (default 5%). The statistic follows a nonstandard Dickey–Fuller
distribution with no stored CVs, so the MacKinnon p-value is the plottable
quantity. Lags, regressor count, and deterministic case are stated in the
subtitle alongside the statistic value.
"""
function plot_result(r::EngleGrangerResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("englegranger", ["residual ADF"], [r.pvalue],
        "Engle–Granger Cointegration Test",
        "t=$(_fmt(r.statistic; digits=3)), lags=$(r.lags), k=$(r.k), $(r.regression)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PhillipsOuliarisResult; title="", save_path=nothing, alpha=0.05)

Phillips–Ouliaris residual cointegration test: the `Ẑ_t` and `Ẑ_α` p-values as
bars against `α` (default 5%). Neither statistic carries stored CVs, so the
p-values are the plottable quantity. Kernel, bandwidth, and statistic values
are stated in the subtitle.
"""
function plot_result(r::PhillipsOuliarisResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("phillipsouliaris", ["Ẑ_t", "Ẑ_α"], [r.pvalue, r.z_alpha_pvalue],
        "Phillips–Ouliaris Cointegration Test",
        "Ẑ_t=$(_fmt(r.statistic; digits=3)), Ẑ_α=$(_fmt(r.z_alpha; digits=3)), " *
        "$(r.kernel), bw=$(_fmt(r.bandwidth; digits=3))";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::ParkAddedResult; title="", save_path=nothing, alpha=0.05)

Park added-trends cointegration test: the `H(p,q)` Wald p-value (χ² with
`q_add` degrees of freedom, upper tail) as a bar against `α` (default 5%).
The statistic value and trend orders are stated in the subtitle.
"""
function plot_result(r::ParkAddedResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("parkadded", ["H(p,q)"], [r.pvalue],
        "Park Added-Trends Cointegration Test",
        "H=$(_fmt(r.statistic; digits=3)), q_add=$(r.q_add), p=$(r.base_order)";
        title=title, save_path=save_path, alpha=alpha)
end

# =============================================================================
# Portmanteau / dependence / causality (#841 PR4)
# =============================================================================

# Right-tailed χ² reference bars: the 1/5/10% CVs are universal quantiles of
# χ²(df) — the same distribution the stored p-values are computed from — not
# stored per result.
function _chisq_bar_plot(prefix::String, stat_label::AbstractString, stat::Real,
                           df::Int, ftitle::String, ptitle::String;
                           title::String="",
                           save_path::Union{AbstractString,Nothing}=nothing,
                           alpha::Real=0.05)
    α = _validate_plot_alpha(alpha)
    cv = Dict(1 => quantile(Chisq(df), 0.99),
              5 => quantile(Chisq(df), 0.95),
              10 => quantile(Chisq(df), 0.90))
    id = _next_plot_id(prefix)
    js = _teststat_bar_panel(id, stat_label, stat, cv)
    c = quantile(Chisq(df), 1 - α)
    rej = stat > c ? "reject H₀" : "fail to reject H₀"
    ft = isempty(title) ? ftitle : title
    p = _make_plot([_PanelSpec(id, "$(ptitle) — $(_alpha_label(α)): $(rej)", js)]; title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::LjungBoxResult; title="", save_path=nothing, alpha=0.05)

Ljung–Box portmanteau test: the Q-statistic against χ² 1/5/10% CVs
(right-tailed: above CV rejects no-autocorrelation). Lags and degrees of
freedom are stated in the subtitle alongside the reject decision at the
significance level `alpha` (default `0.05`).
"""
function plot_result(r::LjungBoxResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("ljungbox", "LB Q statistic", r.statistic, r.df,
        "Ljung–Box Portmanteau Test", "lags=$(r.lags), df=$(r.df)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::BoxPierceResult; title="", save_path=nothing, alpha=0.05)

Box–Pierce portmanteau test: the Q-statistic against χ² 1/5/10% CVs
(right-tailed). Lags and degrees of freedom are stated in the subtitle
alongside the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::BoxPierceResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("boxpierce", "BP Q statistic", r.statistic, r.df,
        "Box–Pierce Portmanteau Test", "lags=$(r.lags), df=$(r.df)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::DurbinWatsonResult; title="", save_path=nothing, alpha=0.05)

Durbin–Watson first-order autocorrelation test: the p-value as a bar against
`α` (default 5%). The DW null distribution is nonstandard (regressor-dependent,
no stored CVs), so the p-value is the plottable quantity. The statistic (≈2
under H₀) and sample size are stated in the subtitle.
"""
function plot_result(r::DurbinWatsonResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("durbinwatson", ["DW"], [r.pvalue],
        "Durbin–Watson Autocorrelation Test",
        "DW=$(_fmt(r.statistic; digits=3)) (≈2 under H₀), n=$(r.nobs)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::BDSResult; title="", save_path=nothing, alpha=0.05)

BDS independence test: per-`(m, ε)`-cell two-sided p-values as bars against
`α` (default 5%), capped at 12 cells with a cap note. Cells live on different
correlation-integral scales, so p-values are the comparable quantity. A small
sample (`T < 200`) makes the asymptotic p-values unreliable — flagged in the
subtitle when set.
"""
function plot_result(r::BDSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    cells = [(i, j) for i in eachindex(r.m) for j in eachindex(r.eps)]
    nshow = min(length(cells), 12)
    labels = ["m=$(r.m[i]),ε=$(_fmt(r.eps[j]; digits=3))" for (i, j) in cells[1:nshow]]
    pvs = [r.pvalue[i, j] for (i, j) in cells[1:nshow]]
    capnote = length(cells) > nshow ?
        " (showing $(nshow) of $(length(cells)) cells)" : ""
    smallnote = r.small_sample ? "; T<200: asymptotic p-values unreliable" : ""
    _pvalue_bar_plot("bds", labels, pvs, "BDS Independence Test",
        "n=$(r.nobs)$(capnote)$(smallnote)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::VarianceRatioResult; title="", save_path=nothing, alpha=0.05)

Variance-ratio random-walk test: per-`q` p-values plus the joint Chow–Denning
p-value as bars against `α` (default 5%). The individual statistics are N(0,1)
but the joint CD statistic follows a Studentized Maximum Modulus law with no
stored CVs, so p-values are the comparable quantity. Uses the robust (`z*`)
branch when reported, matching `StatsAPI.pvalue`. Method and Wright-augmentation
flags are stated in the subtitle.
"""
function plot_result(r::VarianceRatioResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    qpvs = r.robust ? r.z_star_pvalue : r.z_pvalue
    cd = r.robust ? r.cd_star_pvalue : r.cd_pvalue
    labels = vcat(["VR($(q))" for q in r.q], ["CD joint"])
    pvs = vcat(collect(qpvs), [cd])
    branch = r.robust ? "robust" : "homoskedastic"
    wnote = r.wright ? ", Wright R/S" : ""
    _pvalue_bar_plot("varianceratio", labels, pvs, "Variance-Ratio Random-Walk Test",
        "$(branch)$(wnote), n=$(r.nobs)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::GrangerCausalityResult; title="", save_path=nothing, alpha=0.05)

Granger causality Wald test: the χ² statistic against 1/5/10% CVs
(right-tailed: above CV rejects non-causality). Causing/effect variables, lag
order, and test type are stated in the subtitle alongside the reject decision
at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::GrangerCausalityResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("granger", "Wald χ² statistic", r.statistic, r.df,
        "Granger Causality Test",
        "var $(r.cause) → var $(r.effect), p=$(r.p), $(r.test_type)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::VECMGrangerResult; title="", save_path=nothing, alpha=0.05)

VECM Granger causality: short-run (Γ), long-run (α), and joint Wald χ²
statistics, each against its own-df critical value at significance level `alpha` (default `0.05`; right-tailed).
Causing/effect variables are stated in the subtitle alongside the rejection
count.
"""
function plot_result(r::VECMGrangerResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    α = _validate_plot_alpha(alpha)
    albl = _alpha_label(α)
    labels = ["Short-run (Γ)", "Long-run (α)", "Strong (joint)"]
    stats = [r.short_run_stat, r.long_run_stat, r.strong_stat]
    dfs = [r.short_run_df, r.long_run_df, r.strong_df]
    cvs = [quantile(Chisq(df), 1 - α) for df in dfs]
    id = _next_plot_id("vecmgranger")
    js = _render_bar_js(id,
        _grouped_stat_cv_json(labels, stats, cvs),
        _series_json(["Statistic", "$(albl) CV"], [_PLOT_SERIES[1], _PLOT_ALERT];
                     keys=["stat", "cv"]);
        mode="grouped", orientation="v", xlabel="Test", ylabel="Wald χ²")
    nrej = count(i -> stats[i] > cvs[i], eachindex(stats))
    isempty(title) && (title = "VECM Granger Causality Test")
    ptitle = "var $(r.cause_var) → var $(r.effect_var) — " *
             "$(nrej)/3 reject H₀ at $(albl)"
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=title)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Specification / diagnostic tests (#841 PR5)
# =============================================================================

"""
    plot_result(r::LMTestResult; title="", save_path=nothing, alpha=0.05)

Lagrange-multiplier (score) test: the LM statistic against χ² 1/5/10% CVs
(right-tailed: above CV rejects the restrictions). The score norm and sample
size are stated in the subtitle alongside the reject decision at significance level `alpha` (default `0.05`).
"""
function plot_result(r::LMTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("lmtest", "LM statistic", r.statistic, r.df,
        "LM Specification Test", "‖s‖=$(_fmt(r.score_norm; digits=3)), n=$(r.nobs)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::LRTestResult; title="", save_path=nothing, alpha=0.05)

Likelihood-ratio test: the LR statistic against χ² 1/5/10% CVs (right-tailed).
Restricted/unrestricted parameter counts and sample size are stated in the
subtitle alongside the reject decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::LRTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("lrtest", "LR statistic", r.statistic, r.df,
        "LR Specification Test",
        "dof $(r.dof_restricted)→$(r.dof_unrestricted), n=$(r.nobs_unrestricted)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::EqualityTestResult; title="", save_path=nothing, alpha=0.05)

Grouped equality-of-distribution test: the p-value as a bar against `α`
(default 5%). Member statistics live on different nulls (t/F/U/V/H/χ²), so
the p-value is the comparable quantity. Test name, method detail, and group
count are stated in the subtitle.
"""
function plot_result(r::EqualityTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("equality", [String(r.test_name)], [r.pvalue],
        "Equality-of-Distribution Test",
        "$(r.test_name) ($(r.detail)), $(r.n_groups) groups";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::HansenInstabilityResult; title="", save_path=nothing, alpha=0.05)

Hansen parameter-instability test for a cointegrating regression: the `L_c`
p-value as a bar against `α` (default 5%). `L_c` follows a nonstandard
distribution with no stored CVs, so the bracketing p-value is the plottable
quantity. Deterministic cases and parameter counts are stated in the subtitle
alongside the statistic value.
"""
function plot_result(r::HansenInstabilityResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("hanseninst", ["L_c"], [r.pvalue],
        "Hansen Instability Test",
        "L_c=$(_fmt(r.statistic; digits=3)), $(r.regression)/$(r.trend), " *
        "params=$(r.nparam), k=$(r.k)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::NormalityTestResult; title="", save_path=nothing, alpha=0.05)

Multivariate normality test: overall + per-component p-values as bars against
`α` (default 5%). Member tests span χ² and non-χ² nulls, so p-values are the
comparable quantity. Test name, degrees of freedom, and variable count are
stated in the subtitle.
"""
function plot_result(r::NormalityTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    labels = ["overall"]
    pvs = [r.pvalue]
    if r.component_pvalues !== nothing
        append!(labels, ["comp $i" for i in eachindex(r.component_pvalues)])
        append!(pvs, collect(r.component_pvalues))
    end
    _pvalue_bar_plot("normality", labels, pvs, "Multivariate Normality Test",
        "$(r.test_name), df=$(r.df), vars=$(r.n_vars)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::FactorBreakResult; title="", save_path=nothing, alpha=0.05)

Factor-model structural-break test: the sup-statistic p-value as a bar against
`α` (default 5%). Sup statistics follow non-χ² nulls with no stored CVs, so
the p-value is the plottable quantity. Method, break date, and factor count
are stated in the subtitle.
"""
function plot_result(r::FactorBreakResult{T}; title::String="",
                     dates::Union{AbstractVector,Nothing}=nothing,
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    eff_dates = dates !== nothing ? _coerce_date_labels(dates) : r.dates
    bd = if r.break_date === nothing
        "none"
    elseif eff_dates !== nothing && 1 <= r.break_date <= length(eff_dates)
        "$(eff_dates[r.break_date]) (obs $(r.break_date))"
    else
        string(r.break_date)
    end
    _pvalue_bar_plot("factorbreak", ["sup"], [r.pvalue],
        "Factor-Model Break Test",
        "$(r.method), break=$(bd), factors=$(r.n_factors), n=$(r.nobs)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PanelTestResult; title="", save_path=nothing, alpha=0.05)

Panel specification test: the p-value as a bar against `α` (default 5%). The
dispatch covers heterogeneous panel tests with no common null scale, so the
p-value is the comparable quantity. Test name and description are stated in
the subtitle.
"""
function plot_result(r::PanelTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _pvalue_bar_plot("paneltest", [r.test_name], [r.pvalue],
        "Panel Specification Test", r.description;
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::PVARTestResult; title="", save_path=nothing, alpha=0.05)

Panel-VAR specification (Hansen J) test: the statistic against χ² 1/5/10% CVs
(right-tailed: above CV rejects the over-identifying restrictions).
Instrument/parameter counts are stated in the subtitle alongside the reject
decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::PVARTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("pvartest", "J statistic", r.statistic, r.df,
        "Panel-VAR Specification Test",
        "$(r.test_name): $(r.n_instruments) instruments, $(r.n_params) params";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::VECMRestrictionTest; title="", save_path=nothing, alpha=0.05)

Johansen LR test of a cointegrating-structure restriction: the LR statistic
against χ² 1/5/10% CVs (right-tailed: above CV rejects the restriction).
Restriction kind and rank are stated in the subtitle alongside the reject
decision at the significance level `alpha` (default `0.05`).
"""
function plot_result(r::VECMRestrictionTest{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _chisq_bar_plot("vecmrestr", "LR statistic", r.lr_stat, r.df,
        "VECM Restriction Test", "$(r.kind), rank=$(r.rank)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::VARStationarityResult; title="", save_path=nothing)

VAR stationarity check: companion eigenvalues at `(Re λ, Im λ)` inside a
unit-circle reference (mirrors the PVAR stability scatter). Roots inside the
circle are stable; roots on/outside it (alert color) violate stationarity. The
panel subtitle states stationarity and the largest modulus. There is no
statistic or p-value on this diagnostic, so no `level` keyword applies.
"""
function plot_result(r::VARStationarityResult{T,E}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T,E}
    id = _next_plot_id("varstab")
    rows = Vector{Pair{String,String}}[]
    for lambda in r.eigenvalues
        m = abs(lambda)
        grp = (isfinite(m) && m < 1) ? "Inside unit circle" : "On/outside unit circle"
        push!(rows, ["x" => _json(real(lambda)),
                     "y" => _json(imag(lambda)),
                     "group" => _json(grp)])
    end
    data_json = _json_array_of_objects(rows)
    groups_json = "[{\"name\":\"Inside unit circle\",\"color\":$(_json(_PLOT_SERIES[1]))}," *
                  "{\"name\":\"On/outside unit circle\",\"color\":$(_json(_PLOT_ALERT))}]"
    ref_shapes = "[{\"type\":\"circle\",\"cx\":0,\"cy\":0,\"r\":1," *
                 "\"color\":\"#999\",\"dash\":\"4,3\"}]"
    ref_lines = "[{\"value\":0,\"axis\":\"x\",\"color\":\"#bbb\",\"dash\":\"2,2\"}," *
                "{\"value\":0,\"axis\":\"y\",\"color\":\"#bbb\",\"dash\":\"2,2\"}]"
    js = _render_scatter_js(id, data_json, groups_json;
                            ref_lines_json=ref_lines, ref_shapes_json=ref_shapes,
                            aspect=:equal, xlabel="Real", ylabel="Imaginary")
    status = r.is_stationary ? "STATIONARY" : "NON-STATIONARY"
    mx_str = isfinite(r.max_modulus) ? _fmt(r.max_modulus; digits=3) : "n/a"
    ptitle = "Companion eigenvalues ($(status) — max |λ| = $(mx_str))"
    isempty(title) && (title = "VAR Stationarity Check")
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=title)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Factor-Number Selection & Hypothesis Tests (GDFM-08 #900)
# =============================================================================

"""
    plot_result(r::OnatskiQTestResult; ncols=0, title="", save_path=nothing) -> PlotOutput

Plot Onatski (2009) dynamic factor test [`OnatskiQTestResult`](@ref) as a horizontal
bar chart comparing the test statistic ``\\hat{R}`` against its complex Tracy–Widom
critical values at `r.alpha_levels`, marking rejection at the 5% level in the subtitle.

# Keyword Arguments
- `ncols::Int=0`: Grid column count (`0` = auto)
- `title::String=""`: Custom figure title (`""` = auto-generated)
- `save_path::Union{Nothing,AbstractString}=nothing`: Optional HTML output file path
"""
function plot_result(r::OnatskiQTestResult{T};
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{Nothing,AbstractString}=nothing) where {T}
    id = _next_plot_id("onatski_q")
    n_cv = min(length(r.crit_vals), length(r.alpha_levels))
    labels = String["R̂ statistic"]
    vals = T[r.statistic]
    for i in 1:n_cv
        pct = round(Int, 100 * r.alpha_levels[i])
        push!(labels, "$(pct)% CV")
        push!(vals, r.crit_vals[i])
    end
    data_json = _keyed_rows_json(labels, Pair{String,AbstractVector}["v" => vals])
    bar_col = r.rejected_05 ? _PLOT_ALERT : _PLOT_SERIES[1]
    s_json = _series_json(["Value"], [bar_col]; keys=["v"])
    js = _render_bar_js(id, data_json, s_json;
                        mode="grouped", orientation="h",
                        xlabel="Statistic / critical value", ylabel="")
    rej = r.rejected_05 ? "reject H₀ (5%)" : "fail to reject H₀ (5%)"
    ptitle = "H₀: q=$(r.k0) vs H₁: $(r.k0)<q≤$(r.k1) — p=$(_fmt(r.pvalue; digits=4)), $(rej)"
    ft = isempty(title) ?
        "Onatski (2009) Dynamic Factor Test (T=$(r.n_obs), N=$(r.n_vars), M=$(r.bandwidth))" : title
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=ft, ncols=ncols)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::AhnHorensteinResult; view=:ratios, ncols=0, title="",
                save_path=nothing) -> PlotOutput

Plot Ahn & Horenstein (2013) static factor selection [`AhnHorensteinResult`](@ref).

# Views
- `:ratios` (default) — two panels plotting `r.er` (`ER(k)`) and `r.gr` (`GR(k)`) over
  `k = 0:r.k_max` with vertical dashed alert lines marking `r.r_er` and `r.r_gr`
- `:eigenvalues` — scree bar plot of leading sample covariance eigenvalues `r.eigenvalues`
  with a horizontal dashed alert line at `r.mock_eigenvalue`

# Keyword Arguments
- `view::Symbol=:ratios`: View to render (`:ratios` or `:eigenvalues`)
- `ncols::Int=0`: Grid column count (`0` = auto; defaults to `2` for `:ratios`)
- `title::String=""`: Custom figure title (`""` = auto-generated)
- `save_path::Union{Nothing,AbstractString}=nothing`: Optional HTML output file path
"""
function plot_result(r::AhnHorensteinResult{T};
                     view::Symbol=:ratios,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{Nothing,AbstractString}=nothing) where {T}
    if view === :ratios
        n_er = length(r.er)
        n_gr = length(r.gr)
        ks_er = collect(0:(n_er - 1))
        ks_gr = collect(0:(n_gr - 1))

        id_er = _next_plot_id("ah_er")
        data_er = _keyed_rows_json(ks_er, Pair{String,AbstractVector}["er" => r.er])
        s_er = _series_json(["ER(k)"], [_PLOT_SERIES[1]]; keys=["er"])
        ref_er = "[{\"value\":$(_json(r.r_er)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]"
        js_er = _render_line_js(id_er, data_er, s_er;
                                ref_lines_json=ref_er, integer_x=true,
                                xlabel="Number of factors k", ylabel="ER(k)")
        p_er = _PanelSpec(id_er, "Eigenvalue Ratio — selected r_er = $(r.r_er)", js_er)

        id_gr = _next_plot_id("ah_gr")
        data_gr = _keyed_rows_json(ks_gr, Pair{String,AbstractVector}["gr" => r.gr])
        s_gr = _series_json(["GR(k)"], [_PLOT_SERIES[2]]; keys=["gr"])
        ref_gr = "[{\"value\":$(_json(r.r_gr)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]"
        js_gr = _render_line_js(id_gr, data_gr, s_gr;
                                ref_lines_json=ref_gr, integer_x=true,
                                xlabel="Number of factors k", ylabel="GR(k)")
        p_gr = _PanelSpec(id_gr, "Growth Ratio — selected r_gr = $(r.r_gr)", js_gr)

        ft = isempty(title) ?
            "Ahn & Horenstein (2013) Factor Selection (r_er=$(r.r_er), r_gr=$(r.r_gr))" : title
        ncols_use = ncols <= 0 ? 2 : ncols
        p = _make_plot([p_er, p_gr]; title=ft, ncols=ncols_use)
    elseif view === :eigenvalues
        n_ev = length(r.eigenvalues)
        n_show = min(n_ev, max(r.k_max + 5, 20))
        ks = collect(1:n_show)
        id = _next_plot_id("ah_ev")
        data_json = _keyed_rows_json(ks, Pair{String,AbstractVector}["y" => @view(r.eigenvalues[1:n_show])])
        refs = isfinite(r.mock_eigenvalue) ?
            "[{\"value\":$(_json(r.mock_eigenvalue)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,4\"}]" : "[]"
        js = _render_vbar_js(id, data_json; bar_color=_PLOT_SERIES[1],
                             ref_lines_json=refs, integer_x=true,
                             xlabel="Factor index k", ylabel="Eigenvalue μ_k")
        ptitle = _cap_title("Leading Eigenvalues (μ₀=$(_fmt(r.mock_eigenvalue; digits=3)), r_er=$(r.r_er), r_gr=$(r.r_gr))", n_show, n_ev)
        ft = isempty(title) ? "Ahn & Horenstein (2013) Eigenvalue Scree" : title
        note = n_show < n_ev ? "Showing $(n_show) of $(n_ev) eigenvalues." : ""
        p = _make_plot([_PanelSpec(id, ptitle, js)]; title=ft, ncols=ncols, note=note)
    else
        throw(ArgumentError("Unknown view: :$view. Expected :ratios or :eigenvalues"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::OnatskiEDResult; ncols=0, title="", save_path=nothing) -> PlotOutput

Plot Onatski (2010) Edge Distribution static factor selection [`OnatskiEDResult`](@ref):
a scree line plot of leading eigenvalues `r.eigenvalues` with a vertical marker at `r.r_ed`
alongside a vertical bar chart of adjacent eigenvalue gaps ``\\hat{\\mu}_k - \\hat{\\mu}_{k+1}``
against the calibrated edge threshold ``\\hat{\\delta} =`` `r.delta`.

# Keyword Arguments
- `ncols::Int=0`: Grid column count (`0` = auto; defaults to `2` when gap panel is shown)
- `title::String=""`: Custom figure title (`""` = auto-generated)
- `save_path::Union{Nothing,AbstractString}=nothing`: Optional HTML output file path
"""
function plot_result(r::OnatskiEDResult{T};
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{Nothing,AbstractString}=nothing) where {T}
    n_ev = length(r.eigenvalues)
    n_show = min(n_ev, max(r.k_max + 5, 20))
    ks = collect(1:n_show)

    id1 = _next_plot_id("ed_scree")
    data1 = _keyed_rows_json(ks, Pair{String,AbstractVector}["ev" => @view(r.eigenvalues[1:n_show])])
    s1 = _series_json(["Eigenvalue μ_k"], [_PLOT_SERIES[1]]; keys=["ev"])
    ref1 = r.r_ed >= 1 ?
        "[{\"value\":$(_json(r.r_ed)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,3\"}]" : "[]"
    js1 = _render_line_js(id1, data1, s1;
                          ref_lines_json=ref1, integer_x=true,
                          xlabel="Factor index k", ylabel="Eigenvalue μ_k")
    panels = [_PanelSpec(id1, _cap_title("Scree Eigenvalues (r_ed = $(r.r_ed))", n_show, n_ev), js1)]

    n_diffs = min(r.k_max + 2, n_ev - 1)
    if n_diffs >= 1
        ks_d = collect(1:n_diffs)
        diffs = T[r.eigenvalues[k] - r.eigenvalues[k + 1] for k in ks_d]
        id2 = _next_plot_id("ed_gaps")
        data2 = _keyed_rows_json(ks_d, Pair{String,AbstractVector}["y" => diffs])
        ref2 = isfinite(r.delta) ?
            "[{\"value\":$(_json(r.delta)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"5,4\"}]" : "[]"
        js2 = _render_vbar_js(id2, data2; bar_color=_PLOT_SERIES[2],
                              ref_lines_json=ref2, integer_x=true,
                              xlabel="Gap index k", ylabel="μ_k − μ_{k+1}")
        push!(panels, _PanelSpec(id2, "Eigenvalue Gaps vs Threshold δ̂ = $(_fmt(r.delta; digits=4))", js2))
    end

    ft = isempty(title) ?
        "Onatski (2010) Edge Distribution (r_ed=$(r.r_ed), δ̂=$(_fmt(r.delta; digits=3)), $(r.converged ? "converged" : "not converged"))" : title
    ncols_use = (ncols <= 0 && length(panels) == 2) ? 2 : ncols
    note = n_show < n_ev ? "Showing $(n_show) of $(n_ev) eigenvalues." : ""
    p = _make_plot(panels; title=ft, ncols=ncols_use, note=note)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Additional unit-root, correlation, panel, normality & factor-selection tests
# =============================================================================

"""
    plot_result(r::DFGLSResult; title="", save_path=nothing, alpha=0.05)

Elliott–Rothenberg–Stock DF-GLS unit-root test: horizontal bar comparing the DF-GLS
t-statistic to its 1/5/10% critical values (left-tailed), with `P_T`, `MZa`, `MZt`,
`MSB`, and `MPT` annotated in the panel subtitle.
"""
function plot_result(r::DFGLSResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    _unitroot_bar_plot("dfgls", "DF-GLS τ", r.statistic, r.critical_values, true,
        "DF-GLS Unit-Root Test",
        "lags=$(r.lags), $(r.regression), PT=$(_fmt(r.pt_statistic; digits=2)), MZt=$(_fmt(r.MZt; digits=2))";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::EDFTestResult; title="", save_path=nothing, alpha=0.05)

Empirical-distribution-function goodness-of-fit test ([`EDFTestResult`](@ref)):
horizontal bar comparing the modified statistic against critical values when stored,
or p-value against significance level `alpha` (default `0.05`).
"""
function plot_result(r::EDFTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    sub = "$(r.test) ($(r.dist), params=$(r.params)), case=$(r.case), n=$(r.nobs)"
    if !isempty(r.critical_values) && isfinite(r.statistic)
        _unitroot_bar_plot("edf", "$(r.test) stat", r.statistic, r.critical_values, false,
            "EDF Goodness-of-Fit Test", sub;
            title=title, save_path=save_path, alpha=alpha)
    else
        _pvalue_bar_plot("edf", [string(r.test)], [Float64(r.pvalue)],
            "EDF Goodness-of-Fit Test", sub;
            title=title, save_path=save_path, alpha=alpha)
    end
end

"""
    plot_result(r::CorTestResult; title="", save_path=nothing, conf_level=nothing)

Correlation test ([`CorTestResult`](@ref)): dot-and-whisker displaying the estimated
correlation coefficient and its confidence interval against a zero reference line.
"""
function plot_result(r::CorTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Union{Real,Nothing}=nothing) where {T}
    lv = conf_level === nothing ? Float64(r.conf_level) : _validate_conf_level(conf_level)
    lo, hi = Float64(r.ci_lower), Float64(r.ci_upper)
    if !isapprox(lv, Float64(r.conf_level); atol=1e-12) && isfinite(r.estimate) && abs(r.estimate) < 1 && r.n > 3
        z = _conf_z(lv)
        fz = atanh(Float64(r.estimate))
        se_z = 1.0 / sqrt(Float64(r.n - 3))
        lo = tanh(fz - z * se_z)
        hi = tanh(fz + z * se_z)
    end
    id = _next_plot_id("cortest")
    data = "[{\"name\":$(_json("$(r.method) r")),\"effect\":$(_json(Float64(r.estimate))),\"ci_lo\":$(_json(lo)),\"ci_hi\":$(_json(hi))}]"
    js = _render_coef_plot_js(id, data; ref_value=0, xlabel="Correlation", ylabel="")
    ft = isempty(title) ? "Correlation Test ($(r.method))" : title
    sub = "r=$(_fmt(r.estimate; digits=3)), stat=$(_fmt(r.statistic; digits=3)), " *
          "p=$(_format_pvalue(r.pvalue)), n=$(r.n), $(_ci_pct(lv))% CI"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ft, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::DumitrescuHurlinResult; title="", save_path=nothing, alpha=0.05)

Dumitrescu–Hurlin panel Granger non-causality test: horizontal p-value bars for
`Z̄`, `Z̃` (and bootstrap when computed) against significance level `alpha` (default `0.05`).
"""
function plot_result(r::DumitrescuHurlinResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    labels = String["Z̄ (asymptotic)", "Z̃ (finite-T)"]
    pvs = Float64[r.Zbar_pvalue, r.Ztilde_pvalue]
    if r.bootstrap > 0 && isfinite(r.bootstrap_pvalue)
        push!(labels, "Bootstrap")
        push!(pvs, Float64(r.bootstrap_pvalue))
    end
    sub = "$(r.cause) → $(r.effect): W̄=$(_fmt(r.Wbar; digits=3)), p=$(r.p), N=$(r.N)"
    _pvalue_bar_plot("dh_panel", labels, pvs, "Dumitrescu–Hurlin Panel Causality", sub;
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::FisherJohansenResult; title="", save_path=nothing, alpha=0.05)

Maddala–Wu / Fisher panel Johansen cointegration test: horizontal p-value bars for
combined trace and max-eigenvalue tests at each null rank `r ≤ k` against `alpha`.
"""
function plot_result(r::FisherJohansenResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    labels = String[]
    pvs = Float64[]
    for (i, rk) in enumerate(r.ranks)
        push!(labels, "Trace r≤$rk")
        push!(pvs, Float64(r.trace_pvalues[i]))
        if i <= length(r.max_pvalues)
            push!(labels, "Max r≤$rk")
            push!(pvs, Float64(r.max_pvalues[i]))
        end
    end
    sub = "combine=$(r.combine), rank=$(r.rank), lags=$(r.lags), N=$(r.n_units)"
    _pvalue_bar_plot("fisher_joh", labels, pvs, "Fisher–Johansen Panel Cointegration", sub;
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(s::PanelUnitRootSummary; title="", save_path=nothing, alpha=0.05)

Panel unit-root test battery summary: horizontal p-value bars for every completed
test (LLC, IPS, Breitung, Fisher, Hadri, PANIC, Pesaran CIPS, Moon–Perron) against
significance level `alpha` (default `0.05`).
"""
function plot_result(s::PanelUnitRootSummary; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05)
    labels = String[]
    pvs = Float64[]
    s.llc !== nothing && (push!(labels, "LLC"); push!(pvs, Float64(s.llc.pvalue)))
    s.ips !== nothing && (push!(labels, "IPS"); push!(pvs, Float64(s.ips.pvalue)))
    s.breitung !== nothing && (push!(labels, "Breitung"); push!(pvs, Float64(s.breitung.pvalue)))
    s.fisher !== nothing && (push!(labels, "Fisher"); push!(pvs, Float64(s.fisher.pvalue)))
    s.hadri !== nothing && (push!(labels, "Hadri (H₀: stat.)"); push!(pvs, Float64(s.hadri.pvalue)))
    s.panic !== nothing && (push!(labels, "PANIC (pooled)"); push!(pvs, Float64(s.panic.pooled_pvalue)))
    s.cips !== nothing && (push!(labels, "Pesaran CIPS"); push!(pvs, Float64(s.cips.pvalue)))
    if s.moon_perron !== nothing
        push!(labels, "Moon–Perron t_a*")
        push!(pvs, Float64(s.moon_perron.pvalue_a))
        push!(labels, "Moon–Perron t_b*")
        push!(pvs, Float64(s.moon_perron.pvalue_b))
    end
    isempty(labels) && throw(ArgumentError("PanelUnitRootSummary contains no completed tests"))
    err_str = isempty(s.errors) ? "" : " ($(length(s.errors)) failed)"
    _pvalue_bar_plot("pur_summary", labels, pvs, "Panel Unit-Root Summary Battery",
        "$(length(labels)) p-values reported$(err_str)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(suite::NormalityTestSuite; title="", save_path=nothing, alpha=0.05)

Multivariate normality test suite: horizontal p-value bars for every included
normality test against significance level `alpha` (default `0.05`).
"""
function plot_result(suite::NormalityTestSuite{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    isempty(suite.results) && throw(ArgumentError("NormalityTestSuite contains no test results"))
    labels = String[string(r.test_name) for r in suite.results]
    pvs = Float64[Float64(r.pvalue) for r in suite.results]
    _pvalue_bar_plot("norm_suite", labels, pvs, "Multivariate Normality Test Suite",
        "$(length(suite.results)) tests, $(suite.n_vars) vars, n=$(suite.n_obs)";
        title=title, save_path=save_path, alpha=alpha)
end

"""
    plot_result(r::ArellanoBondARTestResult; title="", save_path=nothing, alpha=0.05)

Arellano–Bond serial-correlation test `AR(m)`: horizontal bar comparing the `z`
statistic against two-sided standard-normal 1/5/10% critical values.
"""
function plot_result(r::ArellanoBondARTestResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    a = _validate_plot_alpha(alpha)
    cv = Dict(k => quantile(Normal(), 1 - k / 200) for k in (1, 5, 10))
    zabs = abs(Float64(r.statistic))
    id = _next_plot_id("ab_ar")
    js = _teststat_bar_panel(id, "|AR($(r.order)) z|", zabs, cv)
    zcrit = quantile(Normal(), 1 - a / 2)
    rej = zabs > zcrit ? "reject H₀" : "fail to reject H₀"
    ft = isempty(title) ? "Arellano–Bond AR($(r.order)) Test" : title
    sub = "z=$(_fmt(r.statistic; digits=3)), p=$(_format_pvalue(r.pvalue)) — $(_alpha_label(a)): $(rej)"
    p = _make_plot([_PanelSpec(id, sub, js)]; title=ft)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::HallinLiskaResult; title="", save_path=nothing)

Hallin–Liška (2007) dynamic factor selection: two-panel plot of selected `q(c)` and
subpanel-dispersion `S(c)` over the penalty-constant grid `c_grid`.
"""
function plot_result(r::HallinLiskaResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    cg = Float64.(r.c_grid)
    id1 = _next_plot_id("hl_qc")
    rows1 = [Pair{String,String}["x" => _json(cg[i]), "q" => _json(r.q_by_c[i])]
             for i in eachindex(cg)]
    s1 = _series_json(["q̂(c)"], [_PLOT_SERIES[1]]; keys=["q"])
    js1 = _render_line_js(id1, _json_array_of_objects(rows1), s1;
                          xlabel="Penalty constant c", ylabel="Selected q(c)")
    p1 = _PanelSpec(id1, "Selected Dynamic Factors q(c) (chosen q=$(r.q))", js1)

    id2 = _next_plot_id("hl_sc")
    rows2 = [Pair{String,String}["x" => _json(cg[i]), "s" => _json(Float64(r.S_c[i]))]
             for i in eachindex(cg)]
    s2 = _series_json(["S(c)"], [_PLOT_SERIES[2]]; keys=["s"])
    js2 = _render_line_js(id2, _json_array_of_objects(rows2), s2;
                          xlabel="Penalty constant c", ylabel="Subpanel variance S(c)")
    p2 = _PanelSpec(id2, "Stability Criterion S(c) ($(r.penalty))", js2)

    lo, hi = r.stability_interval
    ft = isempty(title) ?
        "Hallin–Liška (2007) Factor Selection (q=$(r.q), stable c∈[$(_fmt(lo; digits=3)), $(_fmt(hi; digits=3))])" :
        title
    p = _make_plot([p1, p2]; title=ft, ncols=2)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::BaiNgQResult; title="", save_path=nothing)

Bai–Ng (2007) dynamic-factor rank diagnostic: grouped bar plot of normalized
eigenvalue ratios `D₁(k)` and `D₂(k)` against threshold `r.threshold`.
"""
function plot_result(r::BaiNgQResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = max(length(r.D1), length(r.D2))
    labels = ["k=$(i)" for i in 1:n]
    d1 = [i <= length(r.D1) ? Float64(r.D1[i]) : NaN for i in 1:n]
    d2 = [i <= length(r.D2) ? Float64(r.D2[i]) : NaN for i in 1:n]
    thr = Float64(r.threshold)
    rows = [Pair{String,String}["x" => _json(labels[i]), "d1" => _json(d1[i]),
                                "d2" => _json(d2[i]), "thr" => _json(thr)]
            for i in 1:n]
    s_json = _series_json(["D₁(k)", "D₂(k)", "Threshold"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2], _PLOT_ALERT];
                          keys=["d1", "d2", "thr"])
    id = _next_plot_id("baing_q")
    js = _render_bar_js(id, _json_array_of_objects(rows), s_json;
                        mode="grouped", orientation="h",
                        xlabel="Ratio value", ylabel="")
    ft = isempty(title) ? "Bai–Ng (2007) Dynamic Factor Selection" : title
    sub = "q_D1=$(r.q_D1), q_D2=$(r.q_D2), static r=$(r.r), threshold=$(_fmt(r.threshold; digits=3))"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ft, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::AmengualWatsonResult; title="", save_path=nothing)

Amengual–Watson (2007) dynamic-factor count comparison: horizontal bar chart of
selected dynamic factor rank `q` alongside static IC selections `IC₁`, `IC₂`, `IC₃`.
"""
function plot_result(r::AmengualWatsonResult; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing)
    labels = ["Dynamic q", "Static IC₁", "Static IC₂", "Static IC₃"]
    vals = Float64[r.q, r.r_IC1, r.r_IC2, r.r_IC3]
    id = _next_plot_id("aw_q")
    s_json = _series_json(["Factors"], [_PLOT_SERIES[1]]; keys=["v"])
    js = _render_bar_js(id, _keyed_rows_json(labels, Pair{String,AbstractVector}["v" => vals]), s_json;
                        mode="grouped", orientation="h",
                        xlabel="Number of factors", ylabel="")
    ft = isempty(title) ? "Amengual–Watson (2007) Dynamic Factor Selection" : title
    sub = "q=$(r.q), factor VAR lag p=$(r.p)"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ft, subtitle=sub, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end
