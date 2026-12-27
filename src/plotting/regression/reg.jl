# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
plot_result methods for cross-sectional regression types: RegModel, LogitModel,
ProbitModel, MarginalEffects.
"""

# =============================================================================
# RegModel — OLS / WLS / IV Regression Diagnostics
# =============================================================================

"""
    plot_result(m::RegModel{T}; view=:diagnostics, lags=0, title="", save_path=nothing)

Plot OLS/WLS/IV regression residual diagnostics as the shared four-panel figure
(PLT-24): residual-vs-fitted scatter, residual histogram + fitted-normal overlay,
Normal Q-Q (with an A4 45° `line_overlays_json` reference line — no scale-clone), and
the residual ACF. All panels come from the single `_residual_diagnostics_panels`
converter reused across every `residuals`-bearing family (A6).
"""
function plot_result(m::RegModel{T}; view::Symbol=:diagnostics, lags::Int=0,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view === :diagnostics ||
        throw(ArgumentError("Unknown view :$view for RegModel; use :diagnostics."))
    resid = Float64[Float64(v) for v in m.residuals]
    fitted = Float64[Float64(v) for v in m.fitted]
    panels = _residual_diagnostics_panels(resid, fitted; acf_lags=lags)

    if isempty(title)
        method_str = m.method == :ols ? "OLS" : m.method == :wls ? "WLS" : "IV/2SLS"
        title = "$method_str Regression Diagnostics"
    end

    p = _make_plot(panels; title=title, ncols=2, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Binary Choice Shared Helper
# =============================================================================

"""
Generate 2-panel binary choice model diagnostic plot:
1. Sorted predicted probabilities colored by outcome
2. Distribution of predicted probabilities by outcome (grouped bar)
"""
function _plot_binary_choice(y::AbstractVector{T}, fitted_probs::AbstractVector{T},
                              model_name::String; title::String="",
                              save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = length(y)

    # Panel 1: Sorted predicted probabilities colored by outcome
    id1 = _next_plot_id("bc_sort")
    order = sortperm(fitted_probs)
    scatter_rows = String[]
    for (rank, idx) in enumerate(order)
        grp = y[idx] > T(0.5) ? "y = 1" : "y = 0"
        push!(scatter_rows, "{\"x\":$(_json(rank)),\"y\":$(_json(fitted_probs[idx])),\"group\":$(_json(grp))}")
    end
    data1 = "[" * join(scatter_rows, ",\n") * "]"
    # Outcome colors from the red-excluded series palette — red stays reserved for
    # reference elements, never a series (plotrule Color: reserved red; PLT-13).
    groups1 = "[{\"name\":\"y = 1\",\"color\":\"$(_PLOT_SERIES[1])\"},{\"name\":\"y = 0\",\"color\":\"$(_PLOT_SERIES[2])\"}]"
    refs1 = "[{\"value\":0.5,\"color\":\"#999\",\"dash\":\"4,3\"}]"
    js1 = _render_scatter_js(id1, data1, groups1;
                             ref_lines_json=refs1,
                             xlabel="Observation (sorted by P\u0302)",
                             ylabel="Predicted Probability")
    p1 = _PanelSpec(id1, "Sorted Predicted Probabilities", js1)

    # Panel 2: Distribution by outcome (grouped bar)
    id2 = _next_plot_id("bc_dist")
    n_bins = 10
    bin_counts_0 = zeros(Int, n_bins)
    bin_counts_1 = zeros(Int, n_bins)
    for i in 1:n
        # Map probability to bin [1, n_bins]
        b = clamp(floor(Int, fitted_probs[i] * n_bins) + 1, 1, n_bins)
        if y[i] > T(0.5)
            bin_counts_1[b] += 1
        else
            bin_counts_0[b] += 1
        end
    end
    bar_rows = Vector{Pair{String,String}}[]
    for b in 1:n_bins
        lo = (b - 1) / n_bins
        hi = b / n_bins
        label = string(round((lo + hi) / 2; digits=2))
        push!(bar_rows, ["x" => _json(label), "s0" => _json(bin_counts_0[b]), "s1" => _json(bin_counts_1[b])])
    end
    data2 = _json_array_of_objects(bar_rows)
    s2 = _series_json(["y = 1", "y = 0"], [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["s1", "s0"])
    js2 = _render_bar_js(id2, data2, s2; mode="grouped",
                         xlabel="Predicted Probability", ylabel="Count")
    p2 = _PanelSpec(id2, "Distribution by Outcome", js2)

    if isempty(title)
        title = "$model_name Model Diagnostics"
    end

    p = _make_plot([p1, p2]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# LogitModel
# =============================================================================

"""
    plot_result(m::LogitModel{T}; view=:probabilities, title="", save_path=nothing, threshold=0.5, thresholds=nothing)

Plot logit model diagnostics.

# Views
- `:probabilities` — sorted predicted probabilities by outcome + distribution by group
- `:classification` — confusion-style counts at `threshold` (default 0.5) and accuracy / sensitivity /
  specificity vs classification threshold (`thresholds` grid, default `range(0.05, 0.95; length=19)`)
"""
function plot_result(m::LogitModel{T};
                     view::Symbol=:probabilities,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing,
                     threshold::Real=0.5, thresholds=nothing) where {T}
    if view === :classification
        return _plot_binary_classification(m.y, m.fitted, "Logit"; title=title, save_path=save_path,
                                           threshold=threshold, thresholds=thresholds)
    elseif view === :probabilities
        return _plot_binary_choice(m.y, m.fitted, "Logit"; title=title, save_path=save_path)
    else
        throw(ArgumentError("Unknown view :$view for LogitModel; use :probabilities or :classification"))
    end
end

# =============================================================================
# ProbitModel
# =============================================================================

"""
    plot_result(m::ProbitModel{T}; view=:probabilities, title="", save_path=nothing, threshold=0.5, thresholds=nothing)

Plot probit model diagnostics. Same views as [`plot_result(::LogitModel)`](@ref).
"""
function plot_result(m::ProbitModel{T};
                     view::Symbol=:probabilities,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing,
                     threshold::Real=0.5, thresholds=nothing) where {T}
    if view === :classification
        return _plot_binary_classification(m.y, m.fitted, "Probit"; title=title, save_path=save_path,
                                           threshold=threshold, thresholds=thresholds)
    elseif view === :probabilities
        return _plot_binary_choice(m.y, m.fitted, "Probit"; title=title, save_path=save_path)
    else
        throw(ArgumentError("Unknown view :$view for ProbitModel; use :probabilities or :classification"))
    end
end

"""Classification diagnostics: threshold sweep + confusion counts at `threshold` (default 0.5)."""
function _plot_binary_classification(y::AbstractVector, fitted::AbstractVector,
                                     model_name::String;
                                     title::String="", save_path::Union{AbstractString,Nothing}=nothing,
                                     threshold::Real=0.5, thresholds=nothing)
    yb = [yi > 0.5 for yi in y]
    p_hat = collect(fitted)
    n = length(yb)
    # Confusion at the operating threshold
    thr0 = Float64(threshold)
    pred0 = p_hat .>= thr0
    tp = count(i -> pred0[i] && yb[i], 1:n)
    tn = count(i -> !pred0[i] && !yb[i], 1:n)
    fp = count(i -> pred0[i] && !yb[i], 1:n)
    fn = count(i -> !pred0[i] && yb[i], 1:n)

    id1 = _next_plot_id("clf_cm")
    rows1 = [
        ["x" => _json("TP"), "s1" => _json(tp)],
        ["x" => _json("TN"), "s1" => _json(tn)],
        ["x" => _json("FP"), "s1" => _json(fp)],
        ["x" => _json("FN"), "s1" => _json(fn)],
    ]
    data1 = _json_array_of_objects(rows1)
    s1 = _series_json(["Count"], [_PLOT_SERIES[1]]; keys=["s1"])
    js1 = _render_bar_js(id1, data1, s1; mode="stacked", xlabel="Cell", ylabel="Count")
    acc0 = (tp + tn) / max(n, 1)
    p1 = _PanelSpec(id1, "Confusion @ $(_fmt(thr0; digits=2)) (acc=$(_fmt(acc0; digits=3)))", js1)

    # Threshold sweep
    sweep = thresholds === nothing ? range(0.05, 0.95; length=19) : thresholds
    id2 = _next_plot_id("clf_thr")
    rows2 = Vector{Pair{String,String}}[]
    for thr in sweep
        pred = p_hat .>= thr
        tp_ = count(i -> pred[i] && yb[i], 1:n)
        tn_ = count(i -> !pred[i] && !yb[i], 1:n)
        fp_ = count(i -> pred[i] && !yb[i], 1:n)
        fn_ = count(i -> !pred[i] && yb[i], 1:n)
        acc = (tp_ + tn_) / max(n, 1)
        sens = tp_ / max(tp_ + fn_, 1)
        spec = tn_ / max(tn_ + fp_, 1)
        push!(rows2, ["x" => _json(Float64(thr)),
                      "acc" => _json(acc),
                      "sens" => _json(sens),
                      "spec" => _json(spec)])
    end
    data2 = _json_array_of_objects(rows2)
    s2 = _series_json(["Accuracy", "Sensitivity", "Specificity"],
                      _colors_for(["Accuracy", "Sensitivity", "Specificity"]);
                      keys=["acc", "sens", "spec"])
    js2 = _render_line_js(id2, data2, s2; frame=:open, xlabel="Threshold", ylabel="Rate")
    p2 = _PanelSpec(id2, "Metrics vs Threshold", js2)

    isempty(title) && (title = "$model_name Classification Diagnostics")
    p = _make_plot([p1, p2]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# MarginalEffects
# =============================================================================

"""
    plot_result(me::MarginalEffects{T}; title="", save_path=nothing)

Plot marginal effects as a horizontal coefficient plot with CI error bars.
"""
function plot_result(me::MarginalEffects{T};
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    id = _next_plot_id("me_coef")

    # Build data JSON (skip the intercept, whose marginal effect is NaN)
    rows = String[]
    for i in 1:length(me.effects)
        isfinite(me.effects[i]) || continue
        push!(rows, "{\"name\":$(_json(me.varnames[i])),\"effect\":$(_json(me.effects[i])),\"ci_lo\":$(_json(me.ci_lower[i])),\"ci_hi\":$(_json(me.ci_upper[i]))}")
    end
    data_json = "[" * join(rows, ",\n") * "]"

    pct = round(Int, me.conf_level * 100)
    js = _render_coef_plot_js(id, data_json;
                               xlabel="Effect Size",
                               ylabel="")

    type_str = me.type == :ame ? "Average Marginal Effects" :
               me.type == :mem ? "Marginal Effects at Mean" :
               "Marginal Effects at Representative"
    ptitle = "$type_str ($(pct)% CI)"
    panel = _PanelSpec(id, ptitle, js)

    if isempty(title)
        title = type_str
    end

    p = _make_plot([panel]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# StabilityResult — CUSUM / CUSUM-of-squares path with significance bounds (EV-32)
# =============================================================================

"""
    plot_result(r::StabilityResult{T}; title="", save_path=nothing)

Plot a recursive-residual stability test: the CUSUM (`:cusum`) or CUSUM-of-squares
(`:cusumsq`) statistic path against its upper/lower significance-band lines. The path
straying outside the dashed bounds signals coefficient instability.
"""
function plot_result(r::StabilityResult{T};
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    id = _next_plot_id(r.kind == :cusum ? "cusum" : "cusumsq")
    rows = Vector{Pair{String,String}}[]
    for i in eachindex(r.tindex)
        push!(rows, [
            "x" => _json(r.tindex[i]),
            "stat" => _json(r.stat_path[i]),
            "upper" => _json(r.upper[i]),
            "lower" => _json(r.lower[i]),
        ])
    end
    data = _json_array_of_objects(rows)
    stat_name = r.kind == :cusum ? "CUSUM" : "CUSUM²"
    lvl_pct = round(Int, 100 * r.level)
    series = _series_json(
        [stat_name, "$(lvl_pct)% bound", "$(lvl_pct)% bound"],
        [_PLOT_SERIES[1], _PLOT_ALERT, _PLOT_ALERT];
        keys = ["stat", "upper", "lower"],
        dash = ["", "6,3", "6,3"])
    ylabel = r.kind == :cusum ? "CUSUM statistic" : "CUSUM of squares"
    js = _render_line_js(id, data, series; integer_x=true, frame=:open, xlabel = "Observation", ylabel = ylabel)
    ptitle = (r.kind == :cusum ? "CUSUM Test" : "CUSUM of Squares Test") *
             (r.crossed ? " — bound crossed" : " — stable")
    panel = _PanelSpec(id, ptitle, js)
    isempty(title) && (title = r.kind == :cusum ? "CUSUM Stability Test" :
                                                  "CUSUM of Squares Stability Test")
    p = _make_plot([panel]; title = title, ncols = 1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# InfluenceStats — leverage & Cook's distance (EV-32)
# =============================================================================

"""
    plot_result(s::InfluenceStats{T}; title="", save_path=nothing)

Plot observation-level influence diagnostics: a leverage scatter (`h_ii` vs
observation, with the `2k/n` reference line) and a Cook's distance bar panel.
"""
function plot_result(s::InfluenceStats{T};
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n = s.n
    # Panel 1: leverage scatter with 2k/n reference line.
    id1 = _next_plot_id("infl_lev")
    scatter_rows = String[]
    hi_cut = T(2 * s.k) / T(n)
    for i in 1:n
        grp = s.hat[i] > hi_cut ? "High leverage" : "Leverage"
        push!(scatter_rows, "{\"x\":$(_json(i)),\"y\":$(_json(s.hat[i])),\"group\":$(_json(grp))}")
    end
    data1 = "[" * join(scatter_rows, ",\n") * "]"
    # "High leverage" is an alert category (the observations being flagged), so it
    # legitimately keeps the reserved alert red; "Leverage" uses a series hue (PLT-13).
    groups1 = "[{\"name\":\"Leverage\",\"color\":\"$(_PLOT_SERIES[1])\"}," *
              "{\"name\":\"High leverage\",\"color\":\"$(_PLOT_ALERT)\"}]"
    refs1 = "[{\"value\":$(_json(hi_cut)),\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"6,3\"}]"
    js1 = _render_scatter_js(id1, data1, groups1; ref_lines_json = refs1,
                             xlabel = "Observation", ylabel = "Leverage (hᵢᵢ)")
    p1 = _PanelSpec(id1, "Leverage (2k/n cutoff)", js1)

    # Panel 2: Cook's distance bar panel.
    id2 = _next_plot_id("infl_cook")
    bar_rows = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(bar_rows, ["x" => _json(i), "s1" => _json(s.cooksd[i])])
    end
    data2 = _json_array_of_objects(bar_rows)
    s2 = _series_json(["Cook's D"], [_PLOT_SERIES[2]]; keys = ["s1"])
    js2 = _render_bar_js(id2, data2, s2; mode = "stacked",
                         xlabel = "Observation", ylabel = "Cook's distance")
    p2 = _PanelSpec(id2, "Cook's Distance", js2)

    isempty(title) && (title = "Influence Diagnostics")
    p = _make_plot([p1, p2]; title = title, ncols = 1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# Count / quantile / robust regression (#841 PR6)
# =============================================================================

"""
    plot_result(m::PoissonModel; title="", save_path=nothing, conf_level=DEFAULT_CI_MICRO)

Poisson regression coefficients as a horizontal dot-and-whisker plot
(`β ± z·SE` at confidence level `conf_level`, default `0.90`, `DEFAULT_CI_MICRO`; SE from
`diag(vcov_mat)`), with a zero reference line. Covariance type and
pseudo-R² are stated in the panel subtitle.
"""
function plot_result(m::PoissonModel{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MICRO) where {T}
    z = _conf_z(conf_level)
    panel = _coef_panel("pois_coef", m.varnames, m.beta, _diag_se(m.vcov_mat);
                        z=z, ptitle="Coefficients ($(m.cov_type), $(_ci_pct(conf_level))% CI, pseudo-R²=$(_fmt(m.pseudo_r2; digits=3)))")
    ftitle = isempty(title) ? "Poisson Regression Coefficients" : title
    p = _make_plot([panel]; title=ftitle, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::NegBinModel; title="", save_path=nothing, conf_level=DEFAULT_CI_MICRO)

Negative-binomial regression coefficients as a horizontal dot-and-whisker plot
(`β ± z·SE` at `conf_level`, default `0.90`, `DEFAULT_CI_MICRO`; SE from the β block of the joint
`(k+1)×(k+1)` `vcov_mat`, α last), with a zero reference line. The dispersion
parameter and pseudo-R² are stated in the panel subtitle.
"""
function plot_result(m::NegBinModel{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MICRO) where {T}
    z = _conf_z(conf_level)
    K = length(m.beta)
    se_beta = _diag_se(m.vcov_mat)[1:K]
    panel = _coef_panel("nb_coef", m.varnames, m.beta, se_beta;
                        z=z, ptitle="Coefficients ($(_ci_pct(conf_level))% CI, α=$(_fmt(m.alpha; digits=3)), pseudo-R²=$(_fmt(m.pseudo_r2; digits=3)))")
    ftitle = isempty(title) ? "Negative-Binomial Coefficients" : title
    p = _make_plot([panel]; title=ftitle, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::QuantileRegModel; title="", save_path=nothing)

Quantile-regression coefficient paths: each regressor's coefficient across the
fitted quantiles `τ` (one line per regressor). Flat paths imply homogeneous
effects; fanning paths reveal heterogeneity across the conditional distribution.
There is no single whisker level on a multi-τ figure, so no `conf_level`
keyword applies (use per-τ `stderr` for inference).
"""
function plot_result(m::QuantileRegModel{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    id = _next_plot_id("qreg_path")
    taus = collect(m.taus)
    K = length(m.varnames)
    rows = Vector{Pair{String,String}}[]
    for i in eachindex(taus)
        row = Pair{String,String}["x" => _json(Float64(taus[i]))]
        for j in 1:K
            push!(row, "s$j" => _json(m.beta[j, i]))
        end
        push!(rows, row)
    end
    data = _json_array_of_objects(rows)
    colors = [_PLOT_SERIES[mod1(j, length(_PLOT_SERIES))] for j in 1:K]
    series = _series_json(m.varnames, colors; keys=["s$j" for j in 1:K])
    js = _render_line_js(id, data, series; frame=:open, xlabel="Quantile τ", ylabel="Coefficient")
    panel = _PanelSpec(id, "Coefficient Paths", js)
    isempty(title) && (title = "Quantile Regression Coefficient Paths")
    p = _make_plot([panel]; title=title, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(m::RobustRegModel; title="", save_path=nothing, conf_level=DEFAULT_CI_MICRO)

Robust regression: coefficient dot-and-whisker (`β ± t·SE` using Student-``t`` critical
values with `dof_residual(m)` at `conf_level`, default `0.90`, `DEFAULT_CI_MICRO`,
matching `report()`/`confint()`) plus the estimation-weight profile over observations
(downweighted points sit near zero). ψ function, method, and robust R² are
stated in the coefficient subtitle.
"""
function plot_result(m::RobustRegModel{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Real=DEFAULT_CI_MICRO) where {T}
    z = _plot_t_crit(conf_level, dof_residual(m))
    p1 = _coef_panel("rob_coef", m.varnames, m.beta, _diag_se(m.vcov_mat);
                     z=z, ptitle="Coefficients ($(m.psi)/$(m.method), " *
                     "$(_ci_pct(conf_level))% CI, R²=$(_fmt(m.robust_r2; digits=3)))")
    id2 = _next_plot_id("rob_w")
    rows = [["x" => _json(i), "w" => _json(m.weights[i])]
            for i in eachindex(m.weights)]
    js2 = _render_line_js(id2, _json_array_of_objects(rows),
                          _series_json(["Weight"], [_PLOT_SERIES[2]]; keys=["w"]);
                          integer_x=true, frame=:open,
                          xlabel="Observation", ylabel="Weight")
    p2 = _PanelSpec(id2, "Estimation Weights", js2)
    ftitle = isempty(title) ? "Robust Regression" : title
    p = _make_plot([p1, p2]; title=ftitle, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

# =============================================================================
# RDD / regression diagnostics (#841 PR7)
# =============================================================================

"""
    plot_result(r::RDDResult; title="", save_path=nothing, conf_level=r.level)

Regression-discontinuity treatment effect: conventional and bias-corrected
estimates as a two-row dot-and-whisker (`τ ± z·SE` at confidence level
`conf_level`, defaulting to `r.level`), with a zero reference line. Cutoff, bandwidths,
kernel, polynomial order, and both-side sample sizes are stated in the panel
subtitle (first-stage estimate appended for fuzzy designs).
"""
function plot_result(r::RDDResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     conf_level::Union{Real,Nothing}=nothing) where {T}
    lv = conf_level === nothing ? r.level : _validate_conf_level(conf_level)
    z = _conf_z(lv)
    panel = _coef_panel("rdd_tau", ["Conventional", "Bias-corrected"],
                        [r.tau_conventional, r.tau_bias_corrected],
                        [r.se_conventional, r.se_robust];
                        z=z, ptitle="Treatment Effect (h=$(_fmt(r.h; digits=3)), " *
                        "b=$(_fmt(r.b; digits=3)), $(r.kernel), " *
                        "n=$(r.n_left)+$(r.n_right), $(_ci_pct(lv))% CI)")
    fs = r.first_stage === nothing ? "" : ", first-stage=$(_fmt(r.first_stage; digits=3))"
    ftitle = isempty(title) ?
        "RDD Treatment Effect (cutoff=$(_fmt(r.cutoff; digits=3))$(fs))" : title
    p = _make_plot([panel]; title=ftitle, ncols=1, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::RegDiagnosticResult; title="", save_path=nothing, alpha=0.05)

Regression diagnostic (RESET/White/Breusch–Godfrey/…): χ² and (when available)
F p-values as bars against `α` (default 5%). Member diagnostics span
heteroskedasticity, autocorrelation, and functional-form nulls, so p-values
are the comparable quantity. Test name, H₀, degrees of freedom, auxiliary R²,
and sample size are stated in the subtitle.
"""
function plot_result(r::RegDiagnosticResult{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing,
                     alpha::Real=0.05) where {T}
    primary_label = r.df isa Tuple ? "F" : "χ²"
    labels = [primary_label]
    pvs = [r.pvalue]
    if r.f_pvalue !== nothing && primary_label != "F"
        push!(labels, "F")
        push!(pvs, r.f_pvalue)
    end
    dfstr = r.df isa Tuple ? "$(r.df[1]), $(r.df[2])" : string(r.df)
    _pvalue_bar_plot("regdiag", labels, pvs, "Regression Diagnostic",
        "$(r.test_name): $(r.h0) (df=$(dfstr), aux-R²=$(_fmt(r.aux_r2; digits=3)), " *
        "n=$(r.n))";
        title=title, save_path=save_path, alpha=alpha)
end

# =============================================================================
# SelectionResult, WildClusterBootstrap & AndersonRubinCI (#968 / PDES-06)
# =============================================================================

"""
    plot_result(r::SelectionResult; view=:paths, title="", save_path=nothing)

Plot automated variable-selection diagnostics ([`SelectionResult`](@ref)):
- `:paths` (default): search criterion value across selection steps (falls back to `:final` if empty).
- `:final`: delegates to the selected final `RegModel` plot.
"""
function plot_result(r::SelectionResult{T}; view::Symbol=:paths,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    view in (:paths, :final) ||
        throw(ArgumentError("view must be :paths or :final, got :$view"))
    if view === :final || isempty(r.path)
        ft = isempty(title) ? "Selected Model ($(r.method))" : title
        return plot_result(r.final; title=ft, save_path=save_path)
    end

    crit_labels = Dict{Symbol,String}(
        :bic => "BIC", :aic => "AIC", :aicc => "AICc",
        :hqic => "HQIC", :pvalue => "p-value",
    )
    crit_str = get(crit_labels, r.criterion, uppercase(string(r.criterion)))
    is_subset = r.method === :best_subset
    xs = is_subset ? Int[r.path[i][2] for i in eachindex(r.path)] : collect(1:length(r.path))
    ys = Float64[Float64(r.path[i][3]) for i in eachindex(r.path)]
    xlab = is_subset ? "Subset size" : "Step"
    id = _next_plot_id("sel_path")
    js = if length(r.path) == 1
        rows = [Pair{String,String}["x" => _json(string(xs[1])), "crit" => _json(ys[1])]]
        _render_bar_js(id, _json_array_of_objects(rows),
                       _series_json([crit_str], [_PLOT_SERIES[1]]; keys=["crit"]);
                       mode="grouped", orientation="v",
                       xlabel=xlab, ylabel=crit_str)
    else
        rows = Vector{Pair{String,String}}[
            Pair{String,String}["x" => _json(xs[i]), "crit" => _json(ys[i])]
            for i in eachindex(r.path)
        ]
        _render_line_js(id, _json_array_of_objects(rows),
                        _series_json([crit_str], [_PLOT_SERIES[1]]; keys=["crit"]);
                        integer_x=true, frame=:open, xlabel=xlab, ylabel=crit_str)
    end
    enc = r.encompassing_pval === nothing ? "" :
          ", enc. F p = $(_fmt(float(r.encompassing_pval); digits=3))"
    ftitle = isempty(title) ? "Variable Selection Search Path ($(r.method))" : title
    sub = "Selected $(length(r.selected))/$(r.n_gum) regressors ($(crit_str))$(enc)"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(r::WildClusterBootstrap; n_bins=30, title="", save_path=nothing)

Plot the wild-cluster bootstrap ``t``-statistic distribution ([`WildClusterBootstrap`](@ref))
with observed `t_stat` and symmetric level-`r.level` empirical critical cutoffs.
"""
function plot_result(r::WildClusterBootstrap{T}; n_bins::Int=30,
                     title::String="", save_path::Union{AbstractString,Nothing}=nothing) where {T}
    n_bins >= 1 || throw(ArgumentError("n_bins must be >= 1, got $n_bins"))
    tvals = Float64[Float64(v) for v in r.t_boot if isfinite(v)]
    isempty(tvals) && (tvals = Float64[Float64(r.t_stat)])
    bins_json = _histogram_bins(tvals; n_bins=n_bins, density=false)
    crit = quantile(abs.(tvals), clamp(Float64(r.level), 0.5, 0.9999))
    refs = "[{\"value\":$(_json(Float64(r.t_stat))),\"axis\":\"x\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"\"}," *
           "{\"value\":$(_json(-crit)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"5,3\"}," *
           "{\"value\":$(_json(crit)),\"axis\":\"x\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"5,3\"}]"
    s_json = _series_json(["Bootstrap t"], [_PLOT_SERIES[1]])
    id = _next_plot_id("wcb_hist")
    js = _render_histogram_js(id, bins_json, s_json; ref_lines_json=refs,
                              frame=:open, xlabel="t-statistic", ylabel="Frequency")
    ftitle = isempty(title) ? "Wild Cluster Bootstrap — $(r.coefname)" : title
    sub = "est = $(_fmt(float(r.estimate); digits=4)), t = $(_fmt(float(r.t_stat); digits=3)), " *
          "p = $(_fmt(float(r.p_value); digits=4)) ($(r.n_boot) draws, $(r.n_clusters) clusters)"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end

"""
    plot_result(ci::AndersonRubinCI; title="", save_path=nothing)

Visualize an identification-robust Anderson–Rubin confidence set ([`AndersonRubinCI`](@ref)),
showing connected/disconnected/unbounded intervals alongside the conventional Wald interval,
point estimate, and zero reference line.
"""
function plot_result(ci::AndersonRubinCI{T}; title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    pts_x = Float64[float(ci.grid_lo), float(ci.grid_hi), float(ci.wald_lower),
                    float(ci.wald_upper), float(ci.estimate), 0.0]
    for (a, b) in ci.intervals
        isfinite(a) && push!(pts_x, Float64(a))
        isfinite(b) && push!(pts_x, Float64(b))
    end
    fin_x = Float64[v for v in pts_x if isfinite(v)]
    xlo, xhi = isempty(fin_x) ? (-1.0, 1.0) : extrema(fin_x)
    pad = max(0.12 * (xhi - xlo), 0.5)
    disp_lo = xlo - pad
    disp_hi = xhi + pad

    rows = Vector{Pair{String,String}}[]
    wlo = isfinite(ci.wald_lower) ? Float64(ci.wald_lower) : disp_lo
    whi = isfinite(ci.wald_upper) ? Float64(ci.wald_upper) : disp_hi
    push!(rows, Pair{String,String}["x" => _json(wlo), "ar" => "null", "wald" => _json(1.0)])
    push!(rows, Pair{String,String}["x" => _json(whi), "ar" => "null", "wald" => _json(1.0)])
    push!(rows, Pair{String,String}["x" => _json(whi), "ar" => "null", "wald" => "null"])

    segs = if ci.is_empty
        Tuple{Float64,Float64}[]
    elseif ci.is_whole_line
        [(disp_lo, disp_hi)]
    else
        [(isfinite(a) ? Float64(a) : disp_lo, isfinite(b) ? Float64(b) : disp_hi)
         for (a, b) in ci.intervals]
    end
    for (a, b) in segs
        push!(rows, Pair{String,String}["x" => _json(a), "ar" => _json(2.0), "wald" => "null"])
        push!(rows, Pair{String,String}["x" => _json(b), "ar" => _json(2.0), "wald" => "null"])
        push!(rows, Pair{String,String}["x" => _json(b), "ar" => "null", "wald" => "null"])
    end

    pct = round(Int, 100 * ci.level)
    s_json = _series_json(["AR $(pct)% Set", "Wald $(pct)% CI"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]]; keys=["ar", "wald"], dash=["", "6,3"])
    refs = "[{\"value\":$(_json(Float64(ci.estimate))),\"axis\":\"x\",\"color\":$(_json(_PLOT_SERIES[1])),\"dash\":\"4,3\"}," *
           "{\"value\":0,\"axis\":\"x\",\"color\":$(_json(_PLOT_ZERO)),\"dash\":\"2,2\"}]"
    id = _next_plot_id("ar_ci")
    js = _render_line_js(id, _json_array_of_objects(rows), s_json;
                         ref_lines_json=refs, y_domain=(0.4, 2.6), frame=:open,
                         xlabel="Parameter Value", ylabel="Wald (1) vs. AR (2)")
    ftitle = isempty(title) ? "Anderson–Rubin $(pct)% Confidence Set — $(ci.endog_name)" : title
    sub = "AR = $(_ar_set_string(ci)), 2SLS est = $(_fmt(float(ci.estimate); digits=4)) (crit = $(_fmt(float(ci.critical_value); digits=3)))"
    p = _make_plot([_PanelSpec(id, "", js)]; title=ftitle, subtitle=sub,
                   profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    return p
end
