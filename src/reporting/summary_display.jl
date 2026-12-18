# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Shared Display Helpers
# =============================================================================

"""
    _show_spec_table(io, title, pairs; left_label="", right_label="")

Display a specification table (key-value pairs) used in most show() methods.
Each pair is a row: left column is the label string, right column is the value.
"""
function _show_spec_table(io::IO, title::String, pairs::Vector{<:Pair};
                          left_label::String="", right_label::String="")
    n = length(pairs)
    data = Matrix{Any}(undef, n, 2)
    for (i, p) in enumerate(pairs)
        data[i, 1] = first(p)
        data[i, 2] = last(p)
    end
    _pretty_table(io, data; title=title,
        column_labels=[left_label, right_label], alignment=[:l, :r])
end

# `_show_note` is defined in `src/core/display.jl` (backend-aware for :text/:latex/:html).

# =============================================================================
# Base.show Methods for Result Types
# =============================================================================

# True iff a finite, non-degenerate confidence/credible band excludes zero (E2).
@inline function _irf_band_excludes_zero(lo::T, up::T) where {T<:AbstractFloat}
    isfinite(lo) && isfinite(up) && abs(up - lo) > eps(T) && (lo > zero(T) || up < zero(T))
end

function Base.show(io::IO, irf::ImpulseResponse{T}) where {T}
    n_vars, n_shocks = length(irf.variables), length(irf.shocks)
    H = irf.horizon
    is_setid = irf.ci_type === :identified_set

    band_pair = if is_setid
        "Bands" => "Identified set (rotation quantiles)"
    else
        "CI" => (irf.ci_type == :none ? "None" : string(irf.ci_type))
    end
    _show_spec_table(io, "Impulse Response Functions",
        ["Variables" => n_vars, "Shocks" => n_shocks,
         "Horizon" => (H > 0 ? "$H (h = 0..$(H - 1))" : "0"), band_pair])

    horizons_show = H > 0 ? _irf_horizons(H - 1) : Int[]
    for j in 1:n_shocks
        data = Matrix{Any}(undef, n_vars, length(horizons_show) + 1)
        for v in 1:n_vars
            data[v, 1] = irf.variables[v]
            for (hi, h) in enumerate(horizons_show)
                idx = h + 1
                val = irf.values[idx, v, j]
                if irf.ci_type != :none && !is_setid
                    lo, up = irf.ci_lower[idx, v, j], irf.ci_upper[idx, v, j]
                    sig = _irf_band_excludes_zero(lo, up) ? "*" : ""
                    data[v, hi + 1] = string(_fmt(val), sig)
                else
                    data[v, hi + 1] = _fmt(val)
                end
            end
        end

        _pretty_table(io, data;
            title = "Shock: $(irf.shocks[j])",
            column_labels = vcat([""], ["h=$h" for h in horizons_show]),
            alignment = vcat([:l], fill(:r, length(horizons_show))),
        )
    end

    if is_setid
        _show_note(io, "Rotation quantiles at OLS point estimate; no sampling uncertainty")
    elseif irf.ci_type != :none
        _show_note(io, "* CI excludes zero")
    end

    _manifest_footer(io, irf.manifest)   # reproducibility footer (T246/#345), no-op if unset
end

function Base.show(io::IO, irf::BayesianImpulseResponse{T}) where {T}
    n_vars, n_shocks = length(irf.variables), length(irf.shocks)
    H = irf.horizon
    nq = length(irf.quantile_levels)

    q_str = join([_fmt_pct(q; digits=0) for q in irf.quantile_levels], ", ")
    spec_pairs = Pair{String,Any}[
        "Variables" => n_vars, "Shocks" => n_shocks,
        "Horizon" => (H > 0 ? "$H (h = 0..$(H - 1))" : "0"), "Quantiles" => q_str]
    if irf.n_requested > 0 && irf.n_failed > 0   # MC honesty (#244)
        push!(spec_pairs, "Effective draws" => "$(irf.n_effective)/$(irf.n_requested) ($(irf.n_failed) dropped)")
    end
    _show_spec_table(io, "Bayesian Impulse Response Functions", spec_pairs)

    horizons_show = H > 0 ? _irf_horizons(H - 1) : Int[]
    # Honour the requested point estimate (mean/median stored in point_estimate),
    # not the middle quantile level (#563).
    pe_label = "Point"

    for j in 1:n_shocks
        data = Matrix{Any}(undef, n_vars, length(horizons_show) + 1)
        for v in 1:n_vars
            data[v, 1] = irf.variables[v]
            for (hi, h) in enumerate(horizons_show)
                idx = h + 1
                pe = irf.point_estimate[idx, v, j]
                lo, up = irf.quantiles[idx, v, j, 1], irf.quantiles[idx, v, j, nq]
                sig = _irf_band_excludes_zero(lo, up) ? "*" : ""
                data[v, hi + 1] = string(_fmt(pe), sig)
            end
        end

        _pretty_table(io, data;
            title = "Shock: $(irf.shocks[j]) ($pe_label)",
            column_labels = vcat([""], ["h=$h" for h in horizons_show]),
            alignment = vcat([:l], fill(:r, length(horizons_show))),
        )
    end

    _show_note(io, "* Credible interval excludes zero")
end

function Base.show(io::IO, f::FEVD{T}) where {T}
    n_vars, n_shocks, H = size(f.proportions)

    _show_spec_table(io, "Forecast Error Variance Decomposition",
        ["Variables" => n_vars, "Shocks" => n_shocks, "Horizon" => H])

    for h in _select_horizons(H)
        data = Matrix{Any}(undef, n_vars, n_shocks + 1)
        for i in 1:n_vars
            data[i, 1] = f.variables[i]
            for j in 1:n_shocks
                data[i, j + 1] = _fmt_pct(f.proportions[i, j, h])
            end
        end

        _pretty_table(io, data;
            title = "h = $h",
            column_labels = vcat([""], f.shocks),
            alignment = vcat([:l], fill(:r, n_shocks)),
        )
    end
end

function Base.show(io::IO, f::BayesianFEVD{T}) where {T}
    n_vars, n_shocks = length(f.variables), length(f.shocks)
    H = f.horizon

    q_str = join([_fmt_pct(q; digits=0) for q in f.quantile_levels], ", ")
    spec_pairs = Pair{String,Any}[
        "Variables" => n_vars, "Shocks" => n_shocks, "Horizon" => H, "Quantiles" => q_str]
    if f.n_requested > 0 && f.n_failed > 0   # MC honesty (#244)
        push!(spec_pairs, "Effective draws" => "$(f.n_effective)/$(f.n_requested) ($(f.n_failed) dropped)")
    end
    _show_spec_table(io, "Bayesian FEVD (posterior mean)", spec_pairs)

    for h in _select_horizons(H)
        data = Matrix{Any}(undef, n_vars, n_shocks + 1)
        for i in 1:n_vars
            data[i, 1] = f.variables[i]
            for j in 1:n_shocks
                # point_estimate is (variable, shock, horizon) — unified with FEVD (#527)
                data[i, j + 1] = _fmt_pct(f.point_estimate[i, j, h])
            end
        end

        _pretty_table(io, data;
            title = "h = $h",
            column_labels = vcat([""], f.shocks),
            alignment = vcat([:l], fill(:r, n_shocks)),
        )
    end
end

# =============================================================================
# Structural LP Display
# =============================================================================

function Base.show(io::IO, slp::StructuralLP{T}) where {T}
    n = nvars(slp)
    H = size(slp.irf.values, 1)
    is_setid = slp.irf.ci_type === :identified_set

    band_pair = if is_setid
        "Bands" => "Identified set (rotation quantiles)"
    else
        "CI" => (slp.irf.ci_type == :none ? "None" : string(slp.irf.ci_type))
    end
    spec_pairs = Pair{String,Any}[
        "Identification" => string(slp.method), "Variables" => n,
        "IRF horizon" => (H > 0 ? "$H (h = 0..$(H - 1))" : "0"), "LP lags" => slp.lags,
        "HAC estimator" => string(slp.cov_type), band_pair]
    if slp.n_requested > 0 && slp.n_failed > 0   # MC honesty (#244)
        push!(spec_pairs, "Effective draws" => "$(slp.n_effective)/$(slp.n_requested) ($(slp.n_failed) dropped)")
    end
    _show_spec_table(io, "Structural Local Projections", spec_pairs; left_label="Specification")

    # Show IRF summary at selected 0-based horizons (row 1 is impact h = 0)
    horizons_show = H > 0 ? _irf_horizons(H - 1) : Int[]
    has_ci = slp.irf.ci_type != :none
    z_fallback = _conf_z(DEFAULT_CI_MACRO)
    for j in 1:n
        data = Matrix{Any}(undef, n, length(horizons_show) + 1)
        for v in 1:n
            data[v, 1] = slp.irf.variables[v]
            for (hi, h) in enumerate(horizons_show)
                idx = h + 1
                val = slp.irf.values[idx, v, j]
                se_val = slp.se[idx, v, j]
                sig = if is_setid
                    ""
                elseif has_ci
                    _irf_band_excludes_zero(slp.irf.ci_lower[idx, v, j], slp.irf.ci_upper[idx, v, j]) ? "*" : ""
                else
                    (isfinite(se_val) && se_val > eps(T) && abs(val) > z_fallback * se_val) ? "*" : ""
                end
                data[v, hi + 1] = string(_fmt(val), sig)
            end
        end

        _pretty_table(io, data;
            title = "Shock: $(slp.irf.shocks[j])",
            column_labels = vcat([""], ["h=$h" for h in horizons_show]),
            alignment = vcat([:l], fill(:r, length(horizons_show))),
        )
    end

    if is_setid
        _show_note(io, "Rotation quantiles at OLS point estimate; no sampling uncertainty")
    else
        _show_note(io, has_ci ? "* CI excludes zero" : _lp_irf_note())
    end
    _manifest_footer(io, slp.manifest)
end

point_estimate(r::StructuralLP) = r.irf.values
has_uncertainty(r::StructuralLP) = r.irf.ci_type != :none
function uncertainty_bounds(r::StructuralLP)
    r.irf.ci_type == :none && return nothing
    (r.irf.ci_lower, r.irf.ci_upper)
end

# =============================================================================
# LP Forecast Display
# =============================================================================

function Base.show(io::IO, fc::LPForecast{T}) where {T}
    H = fc.horizon
    n_resp = length(fc.response_vars)
    has_ci = fc.ci_method != :none

    # Prefer real variable names over bare indices (#531, #532).
    function _lp_fc_label(idx::Int)
        if !isempty(fc.varnames) && 1 <= idx <= length(fc.varnames)
            return fc.varnames[idx]
        end
        return "Var $idx"
    end
    shock_label = _lp_fc_label(fc.shock_var)

    left_spec = Pair[
        "Forecast horizon"   => H,
        "Response variables" => n_resp,
        "Shock variable"     => shock_label,
    ]
    right_spec = Pair[
        "CI method"        => string(fc.ci_method),
        "Confidence level" => has_ci ? _fmt_pct(fc.conf_level) : "—",
    ]
    _estimation_header(io, "LP Forecast", left_spec, right_spec)

    for (j, rv) in enumerate(fc.response_vars)
        rlabel = _lp_fc_label(rv)
        _forecast_horizon_table(io, "Forecast — $(rlabel)",
                                1:H, @view(fc.forecast[:, j]);
                                se = has_ci ? @view(fc.se[:, j]) : nothing,
                                lower = has_ci ? @view(fc.ci_lower[:, j]) : nothing,
                                upper = has_ci ? @view(fc.ci_upper[:, j]) : nothing,
                                conf_level = fc.conf_level,
                                point_label = "Forecast",
                                digits = 4)
    end
end

# =============================================================================
# LP-FEVD Display (Gorodnichenko & Lee 2019)
# =============================================================================

function Base.show(io::IO, f::LPFEVD{T}) where {T}
    n_vars, n_shocks, H = size(f.proportions)

    method_str = f.method == :r2 ? "R²" : f.method == :lp_a ? "LP-A" : "LP-B"
    bc_str = f.bias_correction ? "Yes (VAR bootstrap)" : "No"
    spec_pairs = Pair{String,Any}[
        "Variables" => n_vars, "Shocks" => n_shocks, "Horizon" => H,
        "Estimator" => method_str, "Bias corrected" => bc_str,
        "Bootstrap reps" => f.n_boot, "Conf. level" => _fmt_pct(f.conf_level)]
    # MC honesty (#244): surface usable vs dropped bootstrap draws when any were dropped.
    if f.n_requested > 0 && f.n_failed > 0
        push!(spec_pairs, "Effective draws" => "$(f.n_effective)/$(f.n_requested) ($(f.n_failed) dropped)")
    end
    _show_spec_table(io, "LP-FEVD (Gorodnichenko & Lee 2019)", spec_pairs)

    # Use bias-corrected values if available
    vals = f.bias_correction ? f.bias_corrected : f.proportions

    for h in _select_horizons(H)
        data = Matrix{Any}(undef, n_vars, n_shocks + 1)
        for i in 1:n_vars
            data[i, 1] = f.variables[i]
            for j in 1:n_shocks
                v = vals[i, j, h]
                if f.n_boot > 0
                    se = f.se[i, j, h]
                    data[i, j + 1] = string(_fmt_pct(v), " (", _fmt_pct(se), ")")  # SE in % to match the point estimate (S9/T170)
                else
                    data[i, j + 1] = _fmt_pct(v)
                end
            end
        end

        _pretty_table(io, data;
            title = "h = $h",
            column_labels = vcat([""], f.shocks),
            alignment = vcat([:l], fill(:r, n_shocks)),
        )
    end
end

# =============================================================================
# Base.show Methods for LP Types
# =============================================================================

# Response/shock labels for LP models, tolerant of variants without a varnames field. (S4/T168)
_lp_resp_labels(m) = hasproperty(m, :varnames) ? String.(m.varnames[m.response_vars]) :
                     ["y$i" for i in m.response_vars]
_lp_shock_label(m) = hasproperty(m, :varnames) ? string(m.varnames[m.shock_var]) : "var $(m.shock_var)"
_lp_irf_note(conf_level::Real=DEFAULT_CI_MACRO) =
    "* $(_ci_pct(conf_level))% CI excludes zero (|IRF/SE| > $(_fmt(_conf_z(conf_level); digits=2)))"

function Base.show(io::IO, m::LPModel)
    cov_name = m.cov_estimator isa NeweyWestEstimator ? "Newey-West" :
               m.cov_estimator isa WhiteEstimator ? "White (HC0)" : "Driscoll-Kraay"
    _show_spec_table(io, "Local Projection Model (Jordà 2005)",
        ["Variables" => nvars(m), "Shock variable" => m.shock_var,
         "Response variables" => length(m.response_vars), "Horizon" => m.horizon,
         "Lags" => m.lags, "Observations" => size(m.Y, 1), "Covariance" => cov_name])
    ir = extract_shock_irf(m.B, m.vcov, m.response_vars, 2)
    _irf_horizon_table(io, ir.values, ir.se, _lp_resp_labels(m),
        "Impulse Responses (shock: $(_lp_shock_label(m)))")
    _show_note(io, _lp_irf_note())
end

function Base.show(io::IO, m::LPIVModel)
    cov_name = m.cov_estimator isa NeweyWestEstimator ? "Newey-West" :
               m.cov_estimator isa WhiteEstimator ? "White (HC0)" : "Driscoll-Kraay"
    min_F = round(minimum(m.first_stage_F), digits=2)
    max_F = round(maximum(m.first_stage_F), digits=2)
    _show_spec_table(io, "LP-IV Model (Stock & Watson 2018)",
        ["Variables" => nvars(m), "Shock variable" => m.shock_var,
         "Instruments" => n_instruments(m), "Horizon" => m.horizon,
         "Lags" => m.lags, "Observations" => size(m.Y, 1),
         "First-stage F (min)" => min_F, "First-stage F (max)" => max_F,
         "Covariance" => cov_name])
    ir = extract_shock_irf(m.B, m.vcov, m.response_vars, 2)
    _irf_horizon_table(io, ir.values, ir.se, _lp_resp_labels(m),
        "Impulse Responses (shock: $(_lp_shock_label(m)))")
    _show_note(io, _lp_irf_note())
end

nvars(m::LPIVModel) = size(m.Y, 2)

function Base.show(io::IO, m::SmoothLPModel)
    cov_name = m.cov_estimator isa NeweyWestEstimator ? "Newey-West" :
               m.cov_estimator isa WhiteEstimator ? "White (HC0)" : "Driscoll-Kraay"
    _show_spec_table(io, "Smooth LP Model (Barnichon & Brownlees 2019)",
        ["Variables" => size(m.Y, 2), "Shock variable" => m.shock_var,
         "Horizon" => m.horizon, "Lags" => m.lags,
         "Spline degree" => m.spline_basis.degree,
         "Interior knots" => m.spline_basis.n_interior_knots,
         "Lambda (penalty)" => _fmt(m.lambda),
         "Basis functions" => n_basis(m.spline_basis),
         "Observations" => size(m.Y, 1), "Covariance" => cov_name])
    _irf_horizon_table(io, m.irf_values, m.irf_se, _lp_resp_labels(m),
        "Impulse Responses (shock: $(_lp_shock_label(m)))")
    _show_note(io, _lp_irf_note())
end

function Base.show(io::IO, m::StateLPModel)
    cov_name = m.cov_estimator isa NeweyWestEstimator ? "Newey-West" :
               m.cov_estimator isa WhiteEstimator ? "White (HC0)" : "Driscoll-Kraay"
    pct_exp = round(mean(m.state.F_values) * 100, digits=1)
    _show_spec_table(io, "State-Dependent LP Model (Auerbach & Gorodnichenko 2013)",
        ["Variables" => size(m.Y, 2), "Shock variable" => m.shock_var,
         "Horizon" => m.horizon, "Lags" => m.lags,
         "Transition" => string(m.state.method),
         "Gamma (smoothness)" => _fmt(m.state.gamma),
         "Threshold" => _fmt(m.state.threshold),
         "% in expansion" => string(pct_exp, "%"),
         "Observations" => size(m.Y, 1), "Covariance" => cov_name])
    shock = _lp_shock_label(m); rows = _lp_resp_labels(m)
    ir_e = extract_shock_irf(m.B_expansion, m.vcov_expansion, m.response_vars, 2)
    _irf_horizon_table(io, ir_e.values, ir_e.se, rows,
        "Impulse Responses — Expansion (shock: $shock)")
    ir_r = extract_shock_irf(m.B_recession, m.vcov_recession, m.response_vars, 2)
    _irf_horizon_table(io, ir_r.values, ir_r.se, rows,
        "Impulse Responses — Recession (shock: $shock)")
    _show_note(io, _lp_irf_note())
end

function Base.show(io::IO, m::PropensityLPModel)
    cov_name = m.cov_estimator isa NeweyWestEstimator ? "Newey-West" :
               m.cov_estimator isa WhiteEstimator ? "White (HC0)" : "Driscoll-Kraay"
    n_t = n_treated(m)
    n_c = n_control(m)
    est = m.estimator
    est_label = est === :doubly_robust ? "Doubly Robust" : "IPW"
    title = est === :doubly_robust ?
        "Doubly Robust LP Model (Angrist et al. 2018)" :
        "Propensity Score LP Model (Angrist et al. 2018)"
    _show_spec_table(io, title,
        ["Variables" => size(m.Y, 2), "Horizon" => m.horizon,
         "Treated" => n_t, "Control" => n_c,
         "Covariates" => size(m.covariates, 2),
         "PS method" => string(m.config.method),
         "Estimator" => est_label,
         "Trimming" => string(m.config.trimming),
         "Observations" => size(m.Y, 1), "Covariance" => cov_name])
    # Header tracks estimator field so DR is not mislabeled as IPW (#533).
    _irf_horizon_table(io, m.ate, m.ate_se, _lp_resp_labels(m),
        "Average Treatment Effects ($est_label)")
    _show_note(io, _lp_irf_note())
end

function Base.show(io::IO, irf::LPImpulseResponse)
    ci_pct = round(irf.conf_level * 100, digits=0)
    _show_spec_table(io, "LP Impulse Response",
        ["Shock" => irf.shock_var, "Response variables" => length(irf.response_vars),
         "Horizon" => irf.horizon, "CI type" => string(irf.cov_type),
         "Confidence level" => string(ci_pct, "%")])
    _irf_horizon_table(io, irf.values, irf.se, irf.response_vars,
        "Impulse Responses (shock: $(irf.shock_var))")
    _show_note(io, _lp_irf_note())
end

function Base.show(io::IO, b::BSplineBasis)
    _show_spec_table(io, "B-Spline Basis",
        ["Degree" => b.degree, "Interior knots" => b.n_interior_knots,
         "Basis functions" => n_basis(b),
         "Horizon range" => string(minimum(b.horizons), ":", maximum(b.horizons))])
end

function Base.show(io::IO, s::StateTransition)
    pct_high = round(mean(s.F_values) * 100, digits=1)
    _show_spec_table(io, "State Transition Function",
        ["Transition" => string(s.method), "Gamma" => _fmt(s.gamma),
         "Threshold" => _fmt(s.threshold),
         "% in high state" => string(pct_high, "%"),
         "Observations" => length(s.state_var)])
end

function Base.show(io::IO, c::PropensityScoreConfig)
    _show_spec_table(io, "Propensity Score Configuration",
        ["Method" => string(c.method), "Trimming" => string(c.trimming),
         "Normalize" => (c.normalize ? "Yes" : "No")])
end

# =============================================================================
# Base.show Methods for VAR/Identification Types
# =============================================================================

function Base.show(io::IO, h::MinnesotaHyperparameters)
    _show_spec_table(io, "Minnesota Prior Hyperparameters",
        ["tau (tightness)" => _fmt(h.tau), "decay (lag decay)" => _fmt(h.decay),
         "lambda (sum-of-coef)" => _fmt(h.lambda), "mu (co-persistence)" => _fmt(h.mu),
         "omega (covariance)" => _fmt(h.omega)];
        left_label="Parameter", right_label="Value")
end

function Base.show(io::IO, r::BayesianSetIdentifiedSVAR)
    n_acc = r.total_accepted
    _show_spec_table(io, "Bayesian Set-Identified SVAR",
        ["Accepted draws" => n_acc,
         "Unidentified" => r.n_unidentified,
         "Degenerate weights" => r.n_degenerate_weights,
         "Effective sample" => string(_fmt(r.ess; digits=1), " (",
                                      round(r.ess_fraction * 100, digits=1), "%)"),
         "Zero restrictions" => length(r.restrictions.zeros),
         "Sign restrictions" => length(r.restrictions.signs),
         "Narrative sims" => r.n_narrative_sims])
    if n_acc > 0
        nv = r.restrictions.n_vars
        var_labels = length(r.varnames) == nv ? r.varnames : ["var$i" for i in 1:nv]
        for s in 1:size(r.irf_mean, 3)
            _irf_points_table(io, r.irf_mean[:, :, s], var_labels, "Posterior-mean IRF to Shock $s")
        end
    end
end

function Base.show(io::IO, r::AriasSVARResult)
    n_draws = length(r.Q_draws)
    acc_pct = round(r.acceptance_rate * 100, digits=2)
    n_zeros = length(r.restrictions.zeros)
    n_signs = length(r.restrictions.signs)
    _show_spec_table(io, "Arias et al. (2018) SVAR Result",
        ["Accepted draws" => n_draws, "Acceptance rate" => string(acc_pct, "%"),
         "Effective sample" => string(_fmt(r.ess; digits=1), " (",
                                      round(r.ess_fraction * 100, digits=1), "%)"),
         "Zero restrictions" => n_zeros, "Sign restrictions" => n_signs,
         "Narrative sims" => r.n_narrative_sims,
         "Variables" => r.restrictions.n_vars, "Shocks" => r.restrictions.n_shocks])
    # Posterior-mean IRF summary — was restrictions/penalties only. (S4/T168)
    if n_draws > 0
        im = irf_mean(r)
        nv = r.restrictions.n_vars
        var_labels = length(r.varnames) == nv ? r.varnames : ["var$i" for i in 1:nv]
        for s in 1:size(im, 3)
            _irf_points_table(io, im[:, :, s], var_labels, "Posterior-mean IRF to Shock $s")
        end
    end
end

function Base.show(io::IO, r::UhligSVARResult)
    n_zeros = length(r.restrictions.zeros)
    n_signs = length(r.restrictions.signs)
    n = r.restrictions.n_vars
    horizon = size(r.irf, 1)
    _show_spec_table(io, "Mountford-Uhlig (2009) SVAR Result",
        ["Variables" => n, "Horizon" => (horizon > 0 ? "$horizon (h = 0..$(horizon - 1))" : "0"),
         "Zero restrictions" => n_zeros, "Sign restrictions" => n_signs,
         "Penalty" => _fmt(r.penalty; digits=4),
         "Converged" => (r.converged ? "Yes" : "No")])
    _show_note(io, "Lower penalty is better.")
    if r.id_status.status === :set
        _show_note(io, "Note: sign restrictions identify a set; the reported Q is one point in that set (Uhlig penalty minimizer).")
    end

    # Per-shock penalty breakdown
    shock_data = Matrix{Any}(undef, n, 3)
    for j in 1:n
        n_zeros_j = count(zr -> zr.shock == j, r.restrictions.zeros)
        n_signs_j = count(sr -> sr.shock == j, r.restrictions.signs)
        shock_data[j, 1] = "Shock $j"
        shock_data[j, 2] = "$n_zeros_j zero, $n_signs_j sign"
        shock_data[j, 3] = _fmt(r.shock_penalties[j]; digits=4)
    end
    _pretty_table(io, shock_data;
        title = "Per-Shock Summary",
        column_labels = ["Shock", "Restrictions", "Penalty"],
        alignment = [:l, :l, :r],
    )
    # IRF summary for the identified shocks — was restrictions/penalties only. (S4/T168)
    var_labels = length(r.varnames) == n ? r.varnames : ["var$i" for i in 1:n]
    for s in 1:size(r.irf, 3)
        _irf_points_table(io, r.irf[:, :, s], var_labels, "IRF to Shock $s")
    end
end

function Base.show(io::IO, r::ZeroRestriction)
    print(io, "ZeroRestriction(var=$(r.variable), shock=$(r.shock), horizon=$(r.horizon))")
end

function Base.show(io::IO, r::LongRunZeroRestriction)
    print(io, "LongRunZeroRestriction(var=$(r.variable), shock=$(r.shock))")
end

function Base.show(io::IO, r::A0ZeroRestriction)
    print(io, "A0ZeroRestriction(eq=$(r.variable), shock=$(r.shock))")
end

function Base.show(io::IO, r::AplusZeroRestriction)
    print(io, "AplusZeroRestriction(eq=$(r.variable), shock=$(r.shock), lag=$(r.lag))")
end

function Base.show(io::IO, r::SignRestriction)
    sign_str = r.sign > 0 ? "+" : "-"
    print(io, "SignRestriction(var=$(r.variable), shock=$(r.shock), horizon=$(r.horizon), sign=$(sign_str))")
end

function Base.show(io::IO, r::A0SignRestriction)
    sign_str = r.sign > 0 ? "+" : "-"
    print(io, "A0SignRestriction(eq=$(r.variable), shock=$(r.shock), sign=$(sign_str))")
end

function Base.show(io::IO, r::AplusSignRestriction)
    sign_str = r.sign > 0 ? "+" : "-"
    print(io, "AplusSignRestriction(eq=$(r.variable), shock=$(r.shock), lag=$(r.lag), sign=$(sign_str))")
end

function Base.show(io::IO, r::ElasticityBound)
    print(io, "ElasticityBound(num=$(r.numerator_var), den=$(r.denominator_var), shock=$(r.shock), horizon=$(r.horizon), [$(r.lower), $(r.upper)])")
end

function Base.show(io::IO, r::MagnitudeBound)
    print(io, "MagnitudeBound(var=$(r.variable), shock=$(r.shock), horizon=$(r.horizon), [$(r.lower), $(r.upper)])")
end

function Base.show(io::IO, r::FEVDShareRestriction)
    print(io, "FEVDShareRestriction(var=$(r.variable), shock=$(r.shock), horizon=$(r.horizon), [$(r.lower), $(r.upper)])")
end

function Base.show(io::IO, r::CumulativeRestriction)
    sign_str = r.sign > 0 ? "+" : "-"
    print(io, "CumulativeRestriction(var=$(r.variable), shock=$(r.shock), horizons=$(r.horizons), sign=$(sign_str))")
end

function Base.show(io::IO, r::NarrativeShockRestriction)
    sign_str = r.sign > 0 ? "+" : "-"
    print(io, "NarrativeShockRestriction(shock=$(r.shock), dates=$(r.dates), sign=$(sign_str))")
end

function Base.show(io::IO, r::NarrativeContributionRestriction)
    print(io, "NarrativeContributionRestriction(var=$(r.variable), shock=$(r.shock), window=$(r.window), kind=$(r.kind))")
end

_restriction_words(r::ZeroRestriction) =
    "Zero: variable $(r.variable) does not respond to shock $(r.shock) at horizon $(r.horizon)"
_restriction_words(r::LongRunZeroRestriction) =
    "Long-run zero: variable $(r.variable) does not respond to shock $(r.shock) in the long run"
_restriction_words(r::A0ZeroRestriction) =
    "A₀ zero: equation $(r.variable) of shock $(r.shock) is zero"
_restriction_words(r::AplusZeroRestriction) =
    "A₊ zero: equation $(r.variable), lag $(r.lag), of shock $(r.shock) is zero"
_restriction_words(r::SignRestriction) =
    "Sign: variable $(r.variable) responds $(r.sign > 0 ? "positively" : "negatively") to shock $(r.shock) at horizon $(r.horizon)"
_restriction_words(r::A0SignRestriction) =
    "A₀ sign: equation $(r.variable) of shock $(r.shock) is $(r.sign > 0 ? "positive" : "negative")"
_restriction_words(r::AplusSignRestriction) =
    "A₊ sign: equation $(r.variable), lag $(r.lag), of shock $(r.shock) is $(r.sign > 0 ? "positive" : "negative")"
_restriction_words(r::ElasticityBound) =
    "Elasticity: IRF(var $(r.numerator_var))/IRF(var $(r.denominator_var)) of shock $(r.shock) at horizon $(r.horizon) in [$(r.lower), $(r.upper)]"
_restriction_words(r::MagnitudeBound) =
    "Magnitude: IRF of variable $(r.variable) to shock $(r.shock) at horizon $(r.horizon) in [$(r.lower), $(r.upper)]"
_restriction_words(r::FEVDShareRestriction) =
    "FEVD share: shock $(r.shock) accounts for [$(r.lower), $(r.upper)] of variable $(r.variable) at horizon $(r.horizon)"
_restriction_words(r::CumulativeRestriction) =
    "Cumulative: variable $(r.variable) responds $(r.sign > 0 ? "positively" : "negatively") to shock $(r.shock) over horizons $(r.horizons)"
_restriction_words(r::NarrativeShockRestriction) =
    "Narrative shock: shock $(r.shock) is $(r.sign > 0 ? "positive" : "negative") at dates $(r.dates)"
function _restriction_words(r::NarrativeContributionRestriction)
    role = r.kind === :overwhelming ? "overwhelming (Type B)" :
           r.kind === :least_important ? "least important" :
           "most important (Type A)"
    "Narrative contribution: shock $(r.shock) is the $role contributor to variable $(r.variable) over $(r.window)"
end
_restriction_words(r::AbstractSVARRestriction) = string(typeof(r))

function Base.show(io::IO, s::IdentificationStatus)
    print(io, "IdentificationStatus(:$(s.status), ranks=$(s.ranks), orders=$(s.orders), ",
          "n_overidentifying=$(s.n_overidentifying))")
end

function Base.show(io::IO, r::SVARRestrictions)
    if get(io, :compact, false)
        print(io, "SVARRestrictions($(r.n_vars) vars, $(r.n_shocks) shocks, $(length(r.zeros)) zeros, $(length(r.signs)) signs)")
        return
    end
    items = AbstractSVARRestriction[r.zeros...; r.signs...]
    spec = Any[
        "Variables"    r.n_vars;
        "Shocks"       r.n_shocks;
        "Restrictions" length(items);
    ]
    _pretty_table(io, spec;
        title="SVAR Restrictions",
        column_labels=["", ""],
        alignment=[:l, :r])
    if isempty(items)
        _show_note(io, "(none)")
        return
    end
    rows = Matrix{Any}(undef, length(items), 2)
    for (i, item) in enumerate(items)
        rows[i, 1] = i
        rows[i, 2] = _restriction_words(item)
    end
    _pretty_table(io, rows;
        title="Restriction Schedule",
        column_labels=["#", "Restriction"],
        alignment=[:r, :l])
end

# =============================================================================
# Covariance Estimator and GMM Display
# =============================================================================

function Base.show(io::IO, e::NeweyWestEstimator)
    bw = e.bandwidth == 0 ? "automatic" : string(e.bandwidth)
    print(io, "NeweyWestEstimator(bandwidth=$bw, kernel=:$(e.kernel), prewhiten=$(e.prewhiten))")
end

function Base.show(io::IO, e::WhiteEstimator)
    print(io, "WhiteEstimator($(uppercase(string(e.variant))))")
end

function Base.show(io::IO, e::DriscollKraayEstimator)
    bw = e.bandwidth == 0 ? "automatic" : string(e.bandwidth)
    print(io, "DriscollKraayEstimator(bandwidth=$bw, kernel=:$(e.kernel))")
end

function Base.show(io::IO, w::GMMWeighting{T}) where {T}
    print(io, "GMMWeighting{$T}(method=:$(w.method), max_iter=$(w.max_iter), tol=$(w.tol))")
end
