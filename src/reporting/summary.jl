# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Publication-quality report and summary tables for all model results.

Provides a unified interface using multiple dispatch:
- `report(result)` - Print comprehensive summary
- `Tables.columns(result)` / `DataFrame(result)` / `long_table(result)` - Programmatic tabular exports
- `coeftable(model)` - `StatsAPI` coefficient table view

Also provides common interface methods for all analysis results:
- `point_estimate(result)` - Get point estimate
- `has_uncertainty(result)` - Check if uncertainty bounds available
- `uncertainty_bounds(result)` - Get (lower, upper) bounds if available
"""


# =============================================================================
# Unified Result Interface - Common Accessors
# =============================================================================

"""
    point_estimate(result::AbstractAnalysisResult)

Return the primary point estimate array or scalar from an analysis result.

# Arguments
- `result::AbstractAnalysisResult`: fitted impulse response, FEVD, historical decomposition,
  forecast, filter, or structural analysis result.

# Returns
- Primary array or matrix of point estimates (for example IRF values, FEVD shares, or
  historical decomposition contributions).

# Throws
- `ArgumentError`: if `point_estimate` is not implemented for `typeof(result)`.

# See Also
[`has_uncertainty`](@ref), [`uncertainty_bounds`](@ref)
"""
point_estimate(r::AbstractAnalysisResult) = throw(ArgumentError(
    "point_estimate: not implemented for result type $(typeof(r))."))

"""
    has_uncertainty(result::AbstractAnalysisResult) -> Bool

Check whether an analysis result includes uncertainty quantification such as confidence
intervals or posterior credible bands.

# Arguments
- `result::AbstractAnalysisResult`: fitted analysis or forecast result to inspect.

# Returns
- `Bool`: `true` if uncertainty bounds are stored or computable on `result`, `false` otherwise.

# See Also
[`uncertainty_bounds`](@ref), [`point_estimate`](@ref)
"""
has_uncertainty(r::AbstractAnalysisResult) = false

"""
    uncertainty_bounds(result::AbstractAnalysisResult; conf_level=DEFAULT_CI_MACRO) -> Union{Nothing, Tuple}

Return the `(lower, upper)` uncertainty bounds of an analysis result if available, or
`nothing` when the result carries no uncertainty quantification.

# Arguments
- `result::AbstractAnalysisResult`: fitted analysis, posterior, or forecast result.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MACRO`: confidence or credible interval level in `(0, 1)`
  used by posterior result methods that compute interval bounds on demand (such as
  `DSGEVARPosterior`).

# Returns
- `Union{Nothing, Tuple}`: `(lower, upper)` bound arrays matching the shape of
  [`point_estimate`](@ref), or `nothing` when [`has_uncertainty`](@ref) is `false`.

# See Also
[`has_uncertainty`](@ref), [`point_estimate`](@ref)
"""
uncertainty_bounds(r::AbstractAnalysisResult) = nothing

# --- ImpulseResponse implementations ---

point_estimate(r::ImpulseResponse) = r.values
point_estimate(r::ProxySVARResult) = r.B0
point_estimate(r::SVARModel) = r.A \ r.B
point_estimate(r::MaxShareResult) = r.Q
point_estimate(r::SVECResult) = r.B0
has_uncertainty(r::ImpulseResponse) = r.ci_type != :none
function uncertainty_bounds(r::ImpulseResponse)
    r.ci_type == :none && return nothing
    (r.ci_lower, r.ci_upper)
end

point_estimate(r::BayesianImpulseResponse) = r.point_estimate
has_uncertainty(r::BayesianImpulseResponse) = true
function uncertainty_bounds(r::BayesianImpulseResponse)
    nq = length(r.quantile_levels)
    (r.quantiles[:,:,:,1], r.quantiles[:,:,:,nq])
end

point_estimate(r::RobustBayesResult) = (r.lower .+ r.upper) ./ 2
has_uncertainty(::RobustBayesResult) = true
uncertainty_bounds(r::RobustBayesResult) = (r.robust_lower, r.robust_upper)

# --- FEVD implementations ---

point_estimate(r::FEVD) = r.proportions
has_uncertainty(r::FEVD) = false
uncertainty_bounds(r::FEVD) = nothing

point_estimate(r::BayesianFEVD) = r.point_estimate
has_uncertainty(r::BayesianFEVD) = true
function uncertainty_bounds(r::BayesianFEVD)
    nq = length(r.quantile_levels)
    (r.quantiles[:,:,:,1], r.quantiles[:,:,:,nq])
end

# --- HistoricalDecomposition implementations ---

point_estimate(r::HistoricalDecomposition) = r.contributions
has_uncertainty(r::HistoricalDecomposition) = false
uncertainty_bounds(r::HistoricalDecomposition) = nothing

point_estimate(r::BayesianHistoricalDecomposition) = r.point_estimate
has_uncertainty(r::BayesianHistoricalDecomposition) = true
function uncertainty_bounds(r::BayesianHistoricalDecomposition)
    nq = length(r.quantile_levels)
    (r.quantiles[:,:,:,1], r.quantiles[:,:,:,nq])
end

# --- Complete AbstractAnalysisResult contract (INFRA-04 / #1011) ---

has_uncertainty(::ProxySVARResult) = false
uncertainty_bounds(::ProxySVARResult) = nothing
has_uncertainty(r::SVARModel) = !isempty(r.se)
function uncertainty_bounds(r::SVARModel)
    isempty(r.se) && return nothing
    pe = point_estimate(r)
    z = 1.959963984540054
    se_mat = length(r.se) == length(pe) ? reshape(r.se, size(pe)) : fill(NaN, size(pe))
    return (pe .- z .* se_mat, pe .+ z .* se_mat)
end
has_uncertainty(::MaxShareResult) = false
uncertainty_bounds(::MaxShareResult) = nothing
has_uncertainty(::SVECResult) = false
uncertainty_bounds(::SVECResult) = nothing

point_estimate(r::DIDResult) = r.att
has_uncertainty(::DIDResult) = true
uncertainty_bounds(r::DIDResult) = (r.ci_lower, r.ci_upper)

point_estimate(r::EventStudyLP) = r.coefficients
has_uncertainty(::EventStudyLP) = true
uncertainty_bounds(r::EventStudyLP) = (r.ci_lower, r.ci_upper)

point_estimate(r::LPDiDResult) = r.coefficients
has_uncertainty(::LPDiDResult) = true
uncertainty_bounds(r::LPDiDResult) = (r.ci_lower, r.ci_upper)

point_estimate(r::RDDResult{T}) where {T} = T[r.tau_conventional, r.tau_bias_corrected]
has_uncertainty(::RDDResult) = true
uncertainty_bounds(r::RDDResult{T}) where {T} =
    (T[r.ci_conventional[1], r.ci_robust[1]], T[r.ci_conventional[2], r.ci_robust[2]])

point_estimate(r::LPImpulseResponse) = r.values
has_uncertainty(::LPImpulseResponse) = true
uncertainty_bounds(r::LPImpulseResponse) = (r.ci_lower, r.ci_upper)

point_estimate(r::LPFEVD) = r.bias_corrected
has_uncertainty(::LPFEVD) = true
uncertainty_bounds(r::LPFEVD) = (r.ci_lower, r.ci_upper)

point_estimate(r::ACFResult) = r.acf
has_uncertainty(r::ACFResult) = isfinite(r.ci)
uncertainty_bounds(r::ACFResult) = isfinite(r.ci) ? (fill(-r.ci, length(r.acf)), fill(r.ci, length(r.acf))) : nothing

point_estimate(r::SpectralDensityResult) = r.density
has_uncertainty(r::SpectralDensityResult) = !isempty(r.ci_lower) && !isempty(r.ci_upper)
uncertainty_bounds(r::SpectralDensityResult) = has_uncertainty(r) ? (r.ci_lower, r.ci_upper) : nothing

point_estimate(r::CrossSpectrumResult) = r.coherence
has_uncertainty(::CrossSpectrumResult) = false
uncertainty_bounds(::CrossSpectrumResult) = nothing

point_estimate(r::TransferFunctionResult) = r.gain
has_uncertainty(::TransferFunctionResult) = false
uncertainty_bounds(::TransferFunctionResult) = nothing

point_estimate(r::KernelDensity) = r.density
has_uncertainty(::KernelDensity) = false
uncertainty_bounds(::KernelDensity) = nothing

point_estimate(r::KernelRegression) = r.fitted
has_uncertainty(r::KernelRegression) = !isempty(r.se) && any(isfinite, r.se)
function uncertainty_bounds(r::KernelRegression)
    has_uncertainty(r) || return nothing
    z = 1.959963984540054
    return (r.fitted .- z .* r.se, r.fitted .+ z .* r.se)
end

point_estimate(r::LowessFit) = r.fitted
has_uncertainty(::LowessFit) = false
uncertainty_bounds(::LowessFit) = nothing

point_estimate(r::KalmanSmootherResult) = r.smoothed_states
has_uncertainty(r::KalmanSmootherResult) = !isempty(r.smoothed_covariances)
function uncertainty_bounds(r::KalmanSmootherResult{T}) where {T}
    has_uncertainty(r) || return nothing
    ns, T_obs = size(r.smoothed_states)
    sd = Matrix{T}(undef, ns, T_obs)
    @inbounds for t in 1:T_obs, i in 1:ns
        sd[i, t] = sqrt(max(r.smoothed_covariances[i, i, t], zero(T)))
    end
    z = T(1.959963984540054)
    return (r.smoothed_states .- z .* sd, r.smoothed_states .+ z .* sd)
end

function point_estimate(r::SignIdentifiedSet{T}) where {T}
    isempty(r.irf_draws) && return Array{T,3}(undef, 0, 0, 0)
    return dropdims(median(r.irf_draws; dims=1); dims=1)
end
has_uncertainty(r::SignIdentifiedSet) = !isempty(r.irf_draws) && size(r.irf_draws, 1) >= 2
function uncertainty_bounds(r::SignIdentifiedSet{T}) where {T}
    has_uncertainty(r) || return nothing
    _, H, nv, ns = size(r.irf_draws)
    lo = Array{T,3}(undef, H, nv, ns)
    hi = Array{T,3}(undef, H, nv, ns)
    @inbounds for s in 1:ns, v in 1:nv, h in 1:H
        col = @view r.irf_draws[:, h, v, s]
        lo[h, v, s] = T(quantile(col, 0.16))
        hi[h, v, s] = T(quantile(col, 0.84))
    end
    return (lo, hi)
end

point_estimate(r::SSJImpulseResponse) = r.paths
has_uncertainty(::SSJImpulseResponse) = false
uncertainty_bounds(::SSJImpulseResponse) = nothing

point_estimate(r::OccBinIRF) = r.piecewise
has_uncertainty(::OccBinIRF) = false
uncertainty_bounds(::OccBinIRF) = nothing

point_estimate(r::DSGEVARIRFAudit) = r.irf_dsge
has_uncertainty(::DSGEVARIRFAudit) = false
uncertainty_bounds(::DSGEVARIRFAudit) = nothing

function _posterior_draw_bounds(draws::AbstractArray{T,3}, draw_dim::Int, q_lo::Float64=0.16, q_hi::Float64=0.84) where {T}
    dims_out = ntuple(i -> i == draw_dim ? 1 : size(draws, i), 3)
    lo = similar(draws, dims_out)
    hi = similar(draws, dims_out)
    if draw_dim == 1
        for k in axes(draws, 3), j in axes(draws, 2)
            v = @view draws[:, j, k]
            lo[1, j, k] = T(quantile(v, q_lo))
            hi[1, j, k] = T(quantile(v, q_hi))
        end
        return (dropdims(lo; dims=1), dropdims(hi; dims=1))
    else
        for j in axes(draws, 2), i in axes(draws, 1)
            v = @view draws[i, j, :]
            lo[i, j, 1] = T(quantile(v, q_lo))
            hi[i, j, 1] = T(quantile(v, q_hi))
        end
        return (dropdims(lo; dims=3), dropdims(hi; dims=3))
    end
end

for PostT in (:BVARPosterior, :BayesianFAVARPosterior, :MFVARPosterior)
    @eval begin
        function point_estimate(r::$PostT)
            dd = size(r.B_draws, 3) == r.n ? 1 : 3
            return dropdims(mean(r.B_draws; dims=dd); dims=dd)
        end
        has_uncertainty(r::$PostT) = !isempty(r.B_draws)
        function uncertainty_bounds(r::$PostT)
            has_uncertainty(r) || return nothing
            dd = size(r.B_draws, 3) == r.n ? 1 : 3
            return _posterior_draw_bounds(r.B_draws, dd)
        end
    end
end

point_estimate(r::TVPVARPosterior) = dropdims(mean(r.B_draws; dims=1); dims=1)
has_uncertainty(r::TVPVARPosterior) = !isempty(r.B_draws)
uncertainty_bounds(r::TVPVARPosterior) = has_uncertainty(r) ? _posterior_draw_bounds(r.B_draws, 1) : nothing

point_estimate(r::VBQuantileFAVARPosterior) = r.loadings_mean
has_uncertainty(r::VBQuantileFAVARPosterior) = !isempty(r.loadings_mean)
function uncertainty_bounds(r::VBQuantileFAVARPosterior)
    has_uncertainty(r) || return nothing
    return (r.loadings_mean[1], r.loadings_mean[end])
end

# --- AbstractForecastResult generic bridge (API-06 / #1028) ---

point_estimate(f::AbstractForecastResult) = point_forecast(f)
function has_uncertainty(f::AbstractForecastResult)
    if (hasproperty(f, :ci_method) && getproperty(f, :ci_method) === :none) ||
       (hasproperty(f, :ci_type) && getproperty(f, :ci_type) === :none)
        return false
    end
    lo = lower_bound(f)
    hi = upper_bound(f)
    return lo !== nothing && hi !== nothing && !isempty(lo) && !isempty(hi)
end
function uncertainty_bounds(f::AbstractForecastResult)
    has_uncertainty(f) || return nothing
    return (lower_bound(f), upper_bound(f))
end

has_uncertainty(pf::PolicyForecast) = pf.draws !== nothing && !isempty(pf.draws) && size(pf.draws[1], 2) >= 2
function uncertainty_bounds(pf::PolicyForecast{T}) where {T}
    has_uncertainty(pf) || return nothing
    H = pf.H
    n_o = length(pf.draws)
    lo = Matrix{T}(undef, H, n_o)
    hi = Matrix{T}(undef, H, n_o)
    @inbounds for o in 1:n_o
        D = pf.draws[o]
        for h in 1:H
            row = @view D[h, :]
            lo[h, o] = T(quantile(row, 0.16))
            hi[h, o] = T(quantile(row, 0.84))
        end
    end
    return (lo, hi)
end

# --- AbstractCounterfactual result interface (API-06 / #1028) ---

point_estimate(r::PolicyCausalEffects) = r.Theta_x
has_uncertainty(r::PolicyCausalEffects) = r.Theta_x_draws !== nothing && !isempty(r.Theta_x_draws) && size(r.Theta_x_draws[1], 3) >= 2
function uncertainty_bounds(r::PolicyCausalEffects{T}) where {T}
    has_uncertainty(r) || return nothing
    lo = Matrix{T}[]
    hi = Matrix{T}[]
    for D in r.Theta_x_draws
        l, u = _posterior_draw_bounds(D, 3)
        push!(lo, l)
        push!(hi, u)
    end
    return (lo, hi)
end

point_estimate(r::BaselinePath) = r.x
has_uncertainty(r::BaselinePath) = r.x_draws !== nothing && !isempty(r.x_draws) && size(r.x_draws[1], 2) >= 2
function uncertainty_bounds(r::BaselinePath{T}) where {T}
    has_uncertainty(r) || return nothing
    lo = Vector{T}[]
    hi = Vector{T}[]
    for D in r.x_draws
        H = size(D, 1)
        lv = Vector{T}(undef, H)
        uv = Vector{T}(undef, H)
        @inbounds for h in 1:H
            row = @view D[h, :]
            lv[h] = T(quantile(row, 0.16))
            uv[h] = T(quantile(row, 0.84))
        end
        push!(lo, lv)
        push!(hi, uv)
    end
    return (lo, hi)
end

point_estimate(r::WoldRepresentation) = r.Theta
has_uncertainty(r::WoldRepresentation) = r.draws !== nothing && size(r.draws, 4) >= 2
function uncertainty_bounds(r::WoldRepresentation{T}) where {T}
    has_uncertainty(r) || return nothing
    H, n1, n2, _ = size(r.draws)
    lo = Array{T,3}(undef, H, n1, n2)
    hi = Array{T,3}(undef, H, n1, n2)
    @inbounds for k in 1:n2, j in 1:n1, h in 1:H
        v = @view r.draws[h, j, k, :]
        lo[h, j, k] = T(quantile(v, 0.16))
        hi[h, j, k] = T(quantile(v, 0.84))
    end
    return (lo, hi)
end

point_estimate(r::PolicyCounterfactual) = r.x_cf
has_uncertainty(r::PolicyCounterfactual) = r.x_bands !== nothing
uncertainty_bounds(r::PolicyCounterfactual) =
    r.x_bands === nothing ? nothing : ([b[:, 1] for b in r.x_bands], [b[:, end] for b in r.x_bands])

point_estimate(r::CounterfactualMoments) = r.sd_cf
has_uncertainty(r::CounterfactualMoments) = r.sd_cf_bands !== nothing
uncertainty_bounds(r::CounterfactualMoments) =
    r.sd_cf_bands === nothing ? nothing : (r.sd_cf_bands[:, 1], r.sd_cf_bands[:, end])

point_estimate(r::OPPResult) = r.delta
has_uncertainty(r::OPPResult) = r.bands !== nothing && !isempty(r.bands)
function uncertainty_bounds(r::OPPResult)
    has_uncertainty(r) || return nothing
    b = r.bands[maximum(keys(r.bands))]
    return (b[:, 1], b[:, 2])
end

point_estimate(r::OPPSequence) = r.delta
has_uncertainty(r::OPPSequence) = r.bands !== nothing && !isempty(r.bands)
function uncertainty_bounds(r::OPPSequence)
    has_uncertainty(r) || return nothing
    b = r.bands[maximum(keys(r.bands))]
    return (b[:, 1, :], b[:, 2, :])
end

point_estimate(r::ModelBankMember) = vec(median(r.theta_draws; dims=1))
has_uncertainty(r::ModelBankMember) = size(r.theta_draws, 1) >= 2
function uncertainty_bounds(r::ModelBankMember{T}) where {T}
    has_uncertainty(r) || return nothing
    np = size(r.theta_draws, 2)
    lo = Vector{T}(undef, np)
    hi = Vector{T}(undef, np)
    @inbounds for j in 1:np
        col = @view r.theta_draws[:, j]
        lo[j] = T(quantile(col, 0.16))
        hi[j] = T(quantile(col, 0.84))
    end
    return (lo, hi)
end

point_estimate(r::CounterfactualHistory) = r.cf
has_uncertainty(r::CounterfactualHistory) = r.cf_bands !== nothing
uncertainty_bounds(r::CounterfactualHistory) =
    r.cf_bands === nothing ? nothing : (r.cf_bands[:, :, 1], r.cf_bands[:, :, end])

point_estimate(r::SpanningDiagnostic) = r.gap
has_uncertainty(r::SpanningDiagnostic) = r.bands_gap !== nothing
uncertainty_bounds(r::SpanningDiagnostic) =
    r.bands_gap === nothing ? nothing : ([b[:, 1] for b in r.bands_gap], [b[:, end] for b in r.bands_gap])

point_estimate(r::ForecastSufficiency) = r.one_step_ratio
has_uncertainty(::ForecastSufficiency) = false
uncertainty_bounds(::ForecastSufficiency) = nothing

# =============================================================================
# Table Formatting
# =============================================================================

# _fmt, _fmt_pct, _select_horizons are defined in display_utils.jl

# =============================================================================
# report() - Comprehensive summaries
# =============================================================================

"""
    report([io::IO=stdout], result; conf_level=DEFAULT_CI_MACRO, repro=false, ...)
    report(model::VARModel; conf_level=DEFAULT_CI_MACRO)

Print a publication-quality summary table for an estimated model or analysis result.

For a `VARModel`, prints the model specification, per-equation coefficient estimates with
standard errors and significance indicators, information criteria, residual covariance,
and stationarity diagnostics. Dispatches across all model, forecast, test, structural,
and decomposition result types.

# Arguments
- `io::IO=stdout`: optional output stream (defaults to `stdout`).
- `model::VARModel` (or any supported result): fitted model, posterior, test, or analysis
  result to summarize.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MACRO`: confidence or credible interval level in `(0, 1)`
  (defaults to `DEFAULT_CI_MACRO` for macro and Bayesian models, `DEFAULT_CI_MICRO` for
  microeconometric and panel models, or the stored `result.conf_level` where applicable).
- `repro::Bool=false`: when `true`, append a reproducibility footer recording the
  [`ReproManifest`](@ref) on supported stochastic, bootstrap, and Bayesian results.
- `max_rows::Int=25`: maximum number of ranked rows displayed for multi-row search tables
  such as `ObservableSearchResult`.
- `prior::AbstractVector{<:Real}=fill(1 / length(members), length(members))`: prior model
  weights used when summarizing a vector of `ModelBankMember` objects.

# Returns
- `Nothing`: formats and prints the summary tables to `io`.

# See Also
[`coef_table`](@ref), [`long_table`](@ref), [`set_display_backend`](@ref)
"""
report(model::VARModel; conf_level::Real=DEFAULT_CI_MACRO) =
    report(stdout, model; conf_level=conf_level)
function report(io::IO, model::VARModel{T};
                conf_level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(conf_level)
    n, p = nvars(model), model.p
    T_obs = size(model.Y, 1)
    T_eff = effective_nobs(model)
    k = ncoefs(model)

    logdet_Sigma = logdet_safe(model.Sigma)
    loglik_val = -T(T_eff * n) / 2 * log(T(2π)) - T(T_eff) / 2 * logdet_Sigma - T(T_eff * n) / 2

    left_spec = Pair[
        "Endogenous variables"    => join(model.varnames, ", "),
        "Lags"                    => p,
        "Sample (adjusted)"       => _sample_span_str(model.dates, p, T_obs),
        "Included observations"   => T_eff,
        "Parameters per equation" => k,
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(loglik_val; digits=4),
        "AIC (per obs.)" => _fmt(model.aic; digits=4),
        "BIC (per obs.)" => _fmt(model.bic; digits=4),
        "HQIC (per obs.)" => _fmt(model.hqic; digits=4),
    ]
    _estimation_header(io, "Vector Autoregression — VAR($p)", left_spec, right_spec)

    # --- Per-equation fit summary ---
    _, X = construct_var_matrices(model.Y, p)
    XtX_inv = robust_inv(X' * X)
    dof_r = T_eff - k

    eq_data = Matrix{Any}(undef, n, 6)
    for j in 1:n
        ssr = sum(abs2, model.U[:, j])
        sst = sum(abs2, model.U[:, j] .+ (X * model.B[:, j]) .- mean(model.Y[(p+1):end, j]))
        r2 = sst > 0 ? one(T) - ssr / sst : zero(T)
        adj_r2 = one(T) - (one(T) - r2) * (T_eff - 1) / max(dof_r, 1)
        se_eq = sqrt(ssr / max(dof_r, 1))
        # F-statistic: (SSR_restricted - SSR_unrestricted) / (k-1) / (SSR_unrestricted / dof_r)
        # Restricted = constant only
        f_stat = dof_r > 0 && (k - 1) > 0 ? (r2 / (k - 1)) / ((one(T) - r2) / dof_r) : zero(T)
        eq_data[j, 1] = model.varnames[j]
        eq_data[j, 2] = k
        eq_data[j, 3] = _fmt(se_eq)
        eq_data[j, 4] = _fmt(r2)
        eq_data[j, 5] = _fmt(adj_r2)
        eq_data[j, 6] = _fmt(f_stat; digits=3)
    end
    _pretty_table(io, eq_data;
        title = "Equation Summary",
        column_labels = ["Equation", "Parms", "S.E. of eq. (dfk)", "R²", "Adj. R²", "F-stat"],
        alignment = [:l, :r, :r, :r, :r, :r],
    )

    # --- Per-equation coefficient tables ---
    coef_names = String[_INTERCEPT_LABEL]
    for l in 1:p
        for v in 1:n
            push!(coef_names, "L$l.$(model.varnames[v])")
        end
    end

    for j in 1:n
        se_j = sqrt.(max.(diag(XtX_inv) .* model.Sigma[j, j], zero(T)))
        coef_vals = model.B[:, j]
        _coef_table(io, "Equation: $(model.varnames[j])", coef_names, coef_vals, se_j;
                    dist=:t, dof_r=dof_r, level=lv)
    end

    # --- Residual Covariance ---
    _matrix_table(io, model.Sigma, "Residual Covariance (Σ)";
        row_labels=model.varnames,
        col_labels=model.varnames)

    # --- Residual Correlation ---
    D_inv = Diagonal(one(T) ./ sqrt.(max.(diag(model.Sigma), eps(T))))
    corr_mat = D_inv * model.Sigma * D_inv
    _matrix_table(io, corr_mat, "Residual Correlation";
        row_labels=model.varnames,
        col_labels=model.varnames)

    # --- Stationarity ---
    F = companion_matrix(model.B, n, p)
    max_mod = maximum(abs.(eigvals(F)))
    stab_data = Any["Stationary" _yesno(max_mod < 1); "Max |λ|" _fmt(max_mod)]
    _pretty_table(io, stab_data;
        title = "Stationarity",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )

    # --- Notes ---
    _sig_legend(io)
end

"""
    report(post::BVARPosterior; repro = false, conf_level = DEFAULT_CI_MACRO)

Print comprehensive Bayesian VAR posterior summary (default 68% credible intervals).

`repro = true` appends the reproducibility footer; see `report(::ImpulseResponse)`
for why it is opt-in.
"""
report(io::IO, post::BVARPosterior; repro::Bool = false, conf_level::Real = DEFAULT_CI_MACRO) =
    _show_bvar_posterior(IOContext(io, :repro => repro), post; conf_level=conf_level)
report(post::BVARPosterior; repro::Bool = false, conf_level::Real = DEFAULT_CI_MACRO) =
    report(stdout, post; repro=repro, conf_level=conf_level)

"""
    report(vecm::VECMModel)

Print comprehensive VECM summary including cointegrating vectors, adjustment
coefficients, short-run dynamics, and diagnostics.
"""
report(m::VECMModel) = report(stdout, m)
function report(io::IO, m::VECMModel{T}) where {T}
    n = nvars(m)
    r = m.rank
    p_diff = m.p - 1
    T_obs = size(m.Y, 1)
    T_eff = effective_nobs(m)

    # --- Specification ---
    left_spec = Pair[
        "Endogenous variables"   => join(m.varnames, ", "),
        "VAR order (p)"          => m.p,
        "Lagged differences"     => p_diff,
        "Cointegrating rank (r)" => r,
        "Sample (adjusted)"      => _sample_span_str(m.dates, m.p, T_obs),
        "Included observations"  => T_eff,
        "Deterministic"          => string(m.deterministic),
        "Method"                 => string(m.method),
    ]
    right_spec = Pair[
        "Log-likelihood"  => _fmt(m.loglik; digits=4),
        "AIC (per obs.)"  => _fmt(m.aic; digits=4),
        "BIC (per obs.)"  => _fmt(m.bic; digits=4),
        "HQIC (per obs.)" => _fmt(m.hqic; digits=4),
    ]
    _estimation_header(io, "Vector Error Correction Model — VECM($p_diff), Rank $r",
                       left_spec, right_spec)

    # --- Cointegrating vectors (β) ---
    if r > 0
        ec_labels = ["EC$j" for j in 1:r]
        _matrix_table(io, m.beta, "Cointegrating Vectors (β)";
            row_labels=m.varnames,
            col_labels=ec_labels)

        # --- Adjustment coefficients (α) ---
        _matrix_table(io, m.alpha, "Adjustment Coefficients (α)";
            row_labels=m.varnames,
            col_labels=ec_labels)

        # --- Long-run matrix (Π = αβ') ---
        _matrix_table(io, m.Pi, "Long-Run Matrix (Π = αβ')";
            row_labels=m.varnames,
            col_labels=m.varnames)
    end

    # --- Short-run dynamics ---
    for (i, Gi) in enumerate(m.Gamma)
        _matrix_table(io, Gi, "Short-Run Dynamics Γ$i";
            row_labels=m.varnames,
            col_labels=["L$i.D.$v" for v in m.varnames])
    end

    # --- Intercept ---
    mu_data = Matrix{Any}(undef, n, 2)
    for i in 1:n
        mu_data[i, 1] = m.varnames[i]
        mu_data[i, 2] = _fmt(m.mu[i])
    end
    _pretty_table(io, mu_data;
        title = "Intercept (μ)",
        column_labels = ["Variable", "Value"],
        alignment = [:l, :r],
    )

    # --- Residual Covariance ---
    _matrix_table(io, m.Sigma, "Residual Covariance (Σ)";
        row_labels=m.varnames,
        col_labels=m.varnames)

    # --- Residual Correlation ---
    D_inv = Diagonal(one(T) ./ sqrt.(max.(diag(m.Sigma), eps(T))))
    corr_mat = D_inv * m.Sigma * D_inv
    _matrix_table(io, corr_mat, "Residual Correlation";
        row_labels=m.varnames,
        col_labels=m.varnames)

    # --- Notes ---
    _show_note(io, "Standard errors for α/β not available (asymptotic SEs: future release)")
end

"""
    report(f::VECMForecast)

Print VECM forecast summary.
"""
report(f::VECMForecast) = report(stdout, f)
report(io::IO, f::VECMForecast) = (show(io, f); nothing)

"""
    report(g::VECMGrangerResult)

Print VECM Granger causality test results.
"""
report(g::VECMGrangerResult) = report(stdout, g)
report(io::IO, g::VECMGrangerResult) = (show(io, g); nothing)

"""
    report(res::VECMRestrictionTest)

Print a Johansen LR restriction-test summary: the statistic, degrees of freedom,
p-value, restriction description, and the restricted vs. unrestricted eigenvalues.
"""
report(res::VECMRestrictionTest) = report(stdout, res)
function report(io::IO, res::VECMRestrictionTest{T}) where {T}
    hdr = ["LR χ² statistic" _fmt(res.lr_stat; digits=4);
           "Degrees of freedom" res.df;
           "P-value" _format_pvalue(res.pvalue);
           "Cointegrating rank" res.rank;
           "Converged" string(res.converged)]
    _pretty_table(io, hdr;
        title = "VECM Restriction Test — $(res.description)",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    if !isempty(res.eigenvalues_restricted)
        r = res.rank
        eig = Matrix{Any}(undef, r, 3)
        for i in 1:r
            eig[i, 1] = "λ$i"
            eig[i, 2] = _fmt(res.eigenvalues_unrestricted[i]; digits=6)
            eig[i, 3] = _fmt(res.eigenvalues_restricted[i]; digits=6)
        end
        _pretty_table(io, eig;
            title = "Eigenvalues",
            column_labels = ["", "Unrestricted", "Restricted"],
            alignment = [:l, :r, :r],
        )
    end
    println(io, "Note: LR = T Σᵢ ln[(1−λ*ᵢ)/(1−λᵢ)] ~ χ²($(res.df)) under H₀.")
end

# =============================================================================
# report() - Time Series Filters
# =============================================================================

"""
    report(r::HPFilterResult)

Print HP filter summary.
"""
report(r::HPFilterResult) = report(stdout, r)
report(io::IO, r::HPFilterResult) = (show(io, r); nothing)

"""
    report(r::HamiltonFilterResult)

Print Hamilton filter summary.
"""
report(r::HamiltonFilterResult) = report(stdout, r)
report(io::IO, r::HamiltonFilterResult) = (show(io, r); nothing)

"""
    report(r::BeveridgeNelsonFilterResult)

Print Beveridge-Nelson decomposition summary.
"""
report(r::BeveridgeNelsonFilterResult) = report(stdout, r)
report(io::IO, r::BeveridgeNelsonFilterResult) = (show(io, r); nothing)

"""
    report(r::BaxterKingFilterResult)

Print Baxter-King band-pass filter summary.
"""
report(r::BaxterKingFilterResult) = report(stdout, r)
report(io::IO, r::BaxterKingFilterResult) = (show(io, r); nothing)

"""
    report(r::BoostedHPFilterResult)

Print boosted HP filter summary.
"""
report(r::BoostedHPFilterResult) = report(stdout, r)
report(io::IO, r::BoostedHPFilterResult) = (show(io, r); nothing)

"""
    report(r::X13FilterResult)

Print X-13ARIMA-SEATS seasonal adjustment summary.
"""
report(r::X13FilterResult) = report(stdout, r)
report(io::IO, r::X13FilterResult) = (show(io, r); nothing)

"""
    report(irf::ImpulseResponse; repro = false)
    report(irf::BayesianImpulseResponse)

Print IRF summary with values at selected horizons.

`repro = true` appends the reproducibility footer, recording the seed, thread
count, package and Julia versions, and the git revision of the working tree. It
is opt-in because the revision goes stale on the next commit and carries a
`+dirty` flag when the tree is dirty, which must not be baked into durable
artifacts such as built documentation. The footer appears only when the
IRF carries a manifest, which the bootstrap path attaches and `ci_type = :none`
leaves as `nothing`; `irf.manifest` holds the same information and stays readable
regardless of this keyword.
"""
report(irf::ImpulseResponse; repro::Bool = false) =
    report(stdout, irf; repro=repro)
report(io::IO, irf::ImpulseResponse; repro::Bool = false) =
    (show(IOContext(io, :repro => repro), irf); nothing)
report(irf::BayesianImpulseResponse) = report(stdout, irf)
report(io::IO, irf::BayesianImpulseResponse) = (show(io, irf); nothing)

"""
    report(f::FEVD)
    report(f::BayesianFEVD)

Print FEVD summary with decomposition at selected horizons.
"""
report(f::FEVD) = report(stdout, f)
report(io::IO, f::FEVD) = (show(io, f); nothing)
report(f::BayesianFEVD) = report(stdout, f)
report(io::IO, f::BayesianFEVD) = (show(io, f); nothing)

"""
    report(hd::HistoricalDecomposition)
    report(hd::BayesianHistoricalDecomposition)

Print HD summary with contribution statistics.
"""
report(hd::HistoricalDecomposition) = report(stdout, hd)
report(io::IO, hd::HistoricalDecomposition) = (show(io, hd); nothing)
report(hd::BayesianHistoricalDecomposition; repro::Bool=false) = report(stdout, hd; repro=repro)
report(io::IO, hd::BayesianHistoricalDecomposition; repro::Bool=false) = (show(IOContext(io, :repro => repro), hd); nothing)

# =============================================================================
# report() - Universal coverage for all package types
# =============================================================================

# --- Models via abstract dispatch ---
report(x::AbstractARIMAModel) = report(stdout, x)
report(io::IO, x::AbstractARIMAModel) = (show(io, x); nothing)
report(x::AbstractFactorModel; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::AbstractFactorModel; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::AbstractVolatilityModel) = report(stdout, x)
report(io::IO, x::AbstractVolatilityModel) = (show(io, x); nothing)
report(x::AbstractMGARCHModel) = report(stdout, x)   # EV-16 (#424): CCC/DCC/BEKK
report(io::IO, x::AbstractMGARCHModel) = (show(io, x); nothing)
report(x::AbstractLPModel) = report(stdout, x)
report(io::IO, x::AbstractLPModel) = (show(io, x); nothing)
report(x::AbstractGMMModel; conf_level::Real=DEFAULT_CI_MICRO, repro::Bool=false) = report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::AbstractGMMModel; conf_level::Real=DEFAULT_CI_MICRO, repro::Bool=false) = (show(IOContext(io, :repro => repro), x; conf_level=conf_level); nothing)
# Nonparametric regression & density (EV-33, #441)
report(x::KernelDensity) = report(stdout, x)
report(io::IO, x::KernelDensity) = (show(io, x); nothing)
report(x::KernelRegression) = report(stdout, x)
report(io::IO, x::KernelRegression) = (show(io, x); nothing)
report(x::LowessFit) = report(stdout, x)
report(io::IO, x::LowessFit) = (show(io, x); nothing)

# --- State-space models (EV-37, #445) ---
report(ss::StateSpaceModel) = report(stdout, ss)
function report(io::IO, ss::StateSpaceModel{T}) where {T}
    if !isfitted(ss)
        spec = Any[
            "Obs dim"        ss.n_obs;
            "State dim"      ss.n_state;
            "Initialization" string(ss.init_mode);
        ]
        _pretty_table(io, spec;
            title="State-Space Model (unfitted spec)",
            column_labels=["", ""],
            alignment=[:l, :r])
        return nothing
    end
    left = Pair[
        "Observations" => ss.T_obs,
        "State dim"    => ss.n_state,
        "Obs dim"      => ss.n_obs,
    ]
    right = Pair[
        "Log-likelihood" => _fmt(ss.loglik),
        "Converged"      => _yesno(ss.converged),
        "Initialization" => string(ss.init_mode),
    ]
    _estimation_header(io,
        "State-Space Model — Maximum Likelihood (prediction-error decomposition)",
        left, right)
    if !isempty(ss.theta)
        # Hyper-parameters (variances / builder θ̂) printed as a plain estimate table.
        # Standard errors are not delta-propagated here; the "—" columns are intentional.
        se = fill(T(NaN), length(ss.theta))
        _coef_table(io, "Hyper-parameters", ss.param_names, Vector{T}(ss.theta), se;
                    coef_label="Estimate", level=DEFAULT_CI_MACRO)
    end
    # One-step-ahead residual diagnostics (drop missing).
    r = vec(ss.std_residuals)
    r = r[.!isnan.(r)]
    if length(r) > 8
        lb = test_ljung_box(r; lags=min(10, length(r) ÷ 2))
        diag = Any[
            "Lags"        lb.lags;
            "Q statistic" _fmt(lb.statistic; digits=3);
            "P-value"     _format_pvalue(lb.pvalue);
        ]
        _pretty_table(io, diag;
            title="Standardized Residual Diagnostics (Ljung–Box)",
            column_labels=["", ""],
            alignment=[:l, :r])
    end
    return nothing
end

# --- Hypothesis test results ---
report(x::AbstractUnitRootTest) = report(stdout, x)
report(io::IO, x::AbstractUnitRootTest) = (show(io, x); nothing)
report(x::AbstractNormalityTest) = report(stdout, x)
report(io::IO, x::AbstractNormalityTest) = (show(io, x); nothing)
report(x::AbstractNonGaussianSVAR) = report(stdout, x)
report(io::IO, x::AbstractNonGaussianSVAR) = (show(io, x); nothing)
# Equality-of-distribution + rank-correlation battery (EV-34, #442)
report(x::EqualityTestResult) = report(stdout, x)
report(io::IO, x::EqualityTestResult) = (show(io, x); nothing)
report(x::CorTestResult) = report(stdout, x)
report(io::IO, x::CorTestResult) = (show(io, x); nothing)

# --- Types without abstract parents ---
report(x::ARIMAForecast) = report(stdout, x)
report(io::IO, x::ARIMAForecast) = (show(io, x); nothing)
report(x::ARIMAOrderSelection) = report(stdout, x)
report(io::IO, x::ARIMAOrderSelection) = (show(io, x); nothing)
report(x::FactorForecast) = report(stdout, x)
report(io::IO, x::FactorForecast) = (show(io, x); nothing)
report(x::VolatilityForecast) = report(stdout, x)
report(io::IO, x::VolatilityForecast) = (show(io, x); nothing)
report(x::WildClusterBootstrap; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::WildClusterBootstrap; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::AndersonRubinTest) = report(stdout, x)
report(io::IO, x::AndersonRubinTest) = (show(io, x); nothing)
report(x::AndersonRubinCI) = report(stdout, x)
report(io::IO, x::AndersonRubinCI) = (show(io, x); nothing)
report(x::MontielOleaPfluegerF) = report(stdout, x)
report(io::IO, x::MontielOleaPfluegerF) = (show(io, x); nothing)
report(x::LPIVARBand) = report(stdout, x)
report(io::IO, x::LPIVARBand) = (show(io, x); nothing)
report(x::VARForecast) = report(stdout, x)
report(io::IO, x::VARForecast) = (show(io, x); nothing)
report(x::BVARForecast) = report(stdout, x)
report(io::IO, x::BVARForecast) = (show(io, x); nothing)
report(x::TVPVARPosterior; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::TVPVARPosterior; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::MFVARPosterior; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::MFVARPosterior; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::GLPHyperparameters) = report(stdout, x)
report(io::IO, x::GLPHyperparameters) = (show(io, x); nothing)
report(x::ConditionalForecast; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::ConditionalForecast; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::LPForecast) = report(stdout, x)
report(io::IO, x::LPForecast) = (show(io, x); nothing)
report(x::LPImpulseResponse) = report(stdout, x)
report(io::IO, x::LPImpulseResponse) = (show(io, x); nothing)
report(x::LPFEVD) = report(stdout, x)
report(io::IO, x::LPFEVD) = (show(io, x); nothing)
report(x::StructuralLP; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::StructuralLP; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::IdentifiabilityTestResult) = report(stdout, x)
report(io::IO, x::IdentifiabilityTestResult) = (show(io, x); nothing)
report(x::NormalityTestSuite) = report(stdout, x)
report(io::IO, x::NormalityTestSuite) = (show(io, x); nothing)

# --- Auxiliary types ---
report(x::BSplineBasis) = report(stdout, x)
report(io::IO, x::BSplineBasis) = (show(io, x); nothing)
report(x::StateTransition) = report(stdout, x)
report(io::IO, x::StateTransition) = (show(io, x); nothing)
report(x::PropensityScoreConfig) = report(stdout, x)
report(io::IO, x::PropensityScoreConfig) = (show(io, x); nothing)
report(x::MinnesotaHyperparameters) = report(stdout, x)
report(io::IO, x::MinnesotaHyperparameters) = (show(io, x); nothing)
report(x::AriasSVARResult) = report(stdout, x)
report(io::IO, x::AriasSVARResult) = (show(io, x); nothing)
report(x::BayesianSetIdentifiedSVAR) = report(stdout, x)
report(io::IO, x::BayesianSetIdentifiedSVAR) = (show(io, x); nothing)
report(x::RobustBayesResult) = report(stdout, x)
report(io::IO, x::RobustBayesResult) = (show(io, x); nothing)
report(x::UhligSVARResult) = report(stdout, x)
report(io::IO, x::UhligSVARResult) = (show(io, x); nothing)
report(x::ProxySVARResult) = report(stdout, x)
report(io::IO, r::ProxySVARResult) = (show(io, r); nothing)
report(x::SVARModel) = report(stdout, x)
report(io::IO, r::SVARModel) = (show(io, r); nothing)
report(x::MaxShareResult) = report(stdout, x)
report(io::IO, r::MaxShareResult) = (show(io, r); nothing)
report(x::SVECResult) = report(stdout, x)
report(io::IO, r::SVECResult) = (show(io, r); nothing)
report(x::SVARRestrictions) = report(stdout, x)
report(io::IO, x::SVARRestrictions) = (show(io, x); nothing)
report(x::IdentificationStatus) = report(stdout, x)
report(io::IO, x::IdentificationStatus) = (show(io, x); nothing)
report(s::SignIdentifiedSet) = report(stdout, s)
function report(io::IO, s::SignIdentifiedSet{T}) where {T}
    n = length(s.variables)
    H = s.n_accepted > 0 ? size(s.irf_draws, 2) : 0
    _show_spec_table(io, "Sign-Identified Set",
        ["Accepted draws" => "$(s.n_accepted) / $(s.n_total)",
         "Acceptance rate" => _fmt_pct(s.acceptance_rate; digits=1),
         "Variables" => n,
         "IRF horizon" => H])
    if s.n_accepted > 0
        med = irf_median(s)
        _matrix_table(io, med[1, :, :], "Pointwise median impact";
                      row_labels=s.variables, col_labels=s.shocks)
    end
    return nothing
end

# DSGE
report(io::IO, x::DSGESolution) = show(io, x)
report(x::DSGESolution) = report(stdout, x)
report(io::IO, x::PerturbationSolution) = show(io, x)
report(x::PerturbationSolution) = report(stdout, x)
report(io::IO, x::ProjectionSolution) = show(io, x)
report(x::ProjectionSolution) = report(stdout, x)
report(io::IO, x::PerfectForesightPath) = show(io, x)
report(x::PerfectForesightPath) = report(stdout, x)
report(io::IO, x::_CompiledSpec) = show(io, x)
report(x::_CompiledSpec) = report(stdout, x)
report(io::IO, x::Economy) = show(io, x)
report(x::Economy) = report(stdout, x)
report(x::DSGEEstimation) = report(stdout, x)
function report(io::IO, x::DSGEEstimation)
    show(io, x)
    println(io)
    show(io, x.solution)
    return nothing
end
report(io::IO, x::BayesianDSGE; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    _show_bayesian_dsge(IOContext(io, :repro => repro), x; conf_level=conf_level)
report(x::BayesianDSGE; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::BayesianDSGESimulation; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::BayesianDSGESimulation; repro::Bool=false) = report(stdout, x; repro=repro)

# Cross-sectional models
report(m::RegModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)
report(io::IO, m::RegModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(m::LogitModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)
report(io::IO, m::LogitModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(m::ProbitModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)
report(io::IO, m::ProbitModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(me::MarginalEffects; conf_level::Real=me.conf_level) = report(stdout, me; conf_level=conf_level)
report(io::IO, me::MarginalEffects; conf_level::Real=me.conf_level) = (show(io, me; conf_level=conf_level); nothing)
report(m::PenalizedRegModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)  # EV-03 (#411)
report(io::IO, m::PenalizedRegModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(r::SelectionResult) = report(stdout, r)    # EV-04 (#412)
report(io::IO, r::SelectionResult) = (show(io, r); nothing)  # EV-04 (#412)
report(m::TobitModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)         # EV-17 (#425)
report(io::IO, m::TobitModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(m::TruncRegModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)      # EV-17 (#425)
report(io::IO, m::TruncRegModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(m::HeckmanModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)       # EV-18 (#426)
report(io::IO, m::HeckmanModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)
report(m::PoissonModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)            # EV-19 (#427)
report(io::IO, m::PoissonModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)        # EV-19 (#427)
report(m::NegBinModel; conf_level::Real=DEFAULT_CI_MICRO) = report(stdout, m; conf_level=conf_level)             # EV-19 (#427)
report(io::IO, m::NegBinModel; conf_level::Real=DEFAULT_CI_MICRO) = (show(io, m; conf_level=conf_level); nothing)         # EV-19 (#427)
report(r::DispersionTest) = report(stdout, r)          # EV-19 (#427)
report(io::IO, r::DispersionTest) = (show(io, r); nothing)      # EV-19 (#427)
report(m::RobustRegModel; conf_level::Real=DEFAULT_CI_MICRO, repro::Bool=false) = report(stdout, m; conf_level=conf_level, repro=repro)          # EV-40 (#448)
report(io::IO, m::RobustRegModel; conf_level::Real=DEFAULT_CI_MICRO, repro::Bool=false) = (show(IOContext(io, :repro => repro), m; conf_level=conf_level); nothing)      # EV-40 (#448)
report(m::CointRegModel) = report(stdout, m)      # EV-10 (#418)
report(io::IO, m::CointRegModel) = (show(io, m); nothing)  # EV-10 (#418)
report(m::SURModel) = report(stdout, m)           # EV-35 (#443)
report(io::IO, m::SURModel) = (show(io, m); nothing)       # EV-35 (#443)
report(m::ThreeSLSModel) = report(stdout, m)      # EV-35 (#443)
report(io::IO, m::ThreeSLSModel) = (show(io, m); nothing)  # EV-35 (#443)
report(m::PanelCointRegModel) = report(stdout, m)      # EV-22 (#430)
report(io::IO, m::PanelCointRegModel) = (show(io, m); nothing)  # EV-22 (#430)

# Panel VAR
report(x::PVARModel; repro::Bool=false) = report(stdout, x; repro=repro)
report(io::IO, x::PVARModel; repro::Bool=false) = (show(IOContext(io, :repro => repro), x); nothing)
report(x::PVARStability) = report(stdout, x)
report(io::IO, x::PVARStability) = (show(io, x); nothing)
report(x::PVARTestResult) = report(stdout, x)
report(io::IO, x::PVARTestResult) = (show(io, x); nothing)

# DiD
report(x::DIDResult; conf_level::Real=x.conf_level, repro::Bool=false) = report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::DIDResult; conf_level::Real=x.conf_level, repro::Bool=false) = (show(IOContext(io, :repro => repro), x; conf_level=conf_level); nothing)
report(x::EventStudyLP) = report(stdout, x)
report(io::IO, x::EventStudyLP) = (show(io, x); nothing)
report(x::LPDiDResult) = report(stdout, x)
report(io::IO, x::LPDiDResult) = (show(io, x); nothing)
report(x::BaconDecomposition) = report(stdout, x)
report(io::IO, x::BaconDecomposition) = (show(io, x); nothing)
report(x::HonestDiDResult) = report(stdout, x)
report(io::IO, x::HonestDiDResult) = (show(io, x); nothing)

# Input-Output analysis
report(x::IOData) = report(stdout, x)
report(io::IO, x::IOData) = (show(io, x); nothing)
report(x::LeontiefModel) = report(stdout, x)
report(io::IO, x::LeontiefModel) = (show(io, x); nothing)
report(x::GhoshModel) = report(stdout, x)
report(io::IO, x::GhoshModel) = (show(io, x); nothing)
report(x::IOMultipliers) = report(stdout, x)
report(io::IO, x::IOMultipliers) = (show(io, x); nothing)
report(x::LinkageResult) = report(stdout, x)
report(io::IO, x::LinkageResult) = (show(io, x); nothing)
report(x::SDAResult) = report(stdout, x)
report(io::IO, x::SDAResult) = (show(io, x); nothing)
report(x::RASResult) = report(stdout, x)
report(io::IO, x::RASResult) = (show(io, x); nothing)
report(x::ExtractionResult) = report(stdout, x)
report(io::IO, x::ExtractionResult) = (show(io, x); nothing)

report(x::PriceModelResult) = report(stdout, x)
report(io::IO, x::PriceModelResult) = (show(io, x); nothing)
report(x::ImpactResult) = report(stdout, x)
report(io::IO, x::ImpactResult) = (show(io, x); nothing)
report(x::NetworkStatsResult) = report(stdout, x)
report(io::IO, x::NetworkStatsResult) = (show(io, x); nothing)
report(x::ProductionNetwork) = report(stdout, x)
report(io::IO, x::ProductionNetwork) = (show(io, x); nothing)
report(x::BFEquilibrium) = report(stdout, x)
report(io::IO, x::BFEquilibrium) = (show(io, x); nothing)
report(x::BFLocal) = report(stdout, x)
report(io::IO, x::BFLocal) = (show(io, x); nothing)
report(x::BFElasticities) = report(stdout, x)
report(io::IO, x::BFElasticities) = (show(io, x); nothing)
report(x::BFShockCurve) = report(stdout, x)
report(io::IO, x::BFShockCurve) = (show(io, x); nothing)
report(x::BFWedgeDecomp) = report(stdout, x)
report(io::IO, x::BFWedgeDecomp) = (show(io, x); nothing)
report(x::BFMisallocation) = report(stdout, x)
report(io::IO, x::BFMisallocation) = (show(io, x); nothing)
report(x::FootprintResult) = report(stdout, x)
report(io::IO, x::FootprintResult) = (show(io, x); nothing)
report(x::RegionalFootprintResult) = report(stdout, x)
report(io::IO, x::RegionalFootprintResult) = (show(io, x); nothing)
report(x::VerticalSpecialization) = report(stdout, x)
report(io::IO, x::VerticalSpecialization) = (show(io, x); nothing)
report(x::ExportDecomposition) = report(stdout, x)
report(io::IO, x::ExportDecomposition) = (show(io, x); nothing)

# --- Show-existing types that lacked a report() dispatch (S3/T167) ---
report(x::GrangerCausalityResult) = report(stdout, x)
report(io::IO, x::GrangerCausalityResult) = (show(io, x); nothing)
report(x::FAVARModel) = report(stdout, x)
report(io::IO, x::FAVARModel) = (show(io, x); nothing)
report(io::IO, x::BayesianFAVARPosterior; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    _show_bayesian_favar(IOContext(io, :repro => repro), x; conf_level=conf_level)
report(x::BayesianFAVARPosterior; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    report(stdout, x; conf_level=conf_level, repro=repro)
report(x::ACFResult) = report(stdout, x)
report(io::IO, x::ACFResult) = (show(io, x); nothing)
report(x::SpectralDensityResult) = report(stdout, x)
report(io::IO, x::SpectralDensityResult) = (show(io, x); nothing)
report(x::CrossSpectrumResult) = report(stdout, x)
report(io::IO, x::CrossSpectrumResult) = (show(io, x); nothing)
report(x::TransferFunctionResult) = report(stdout, x)
report(io::IO, x::TransferFunctionResult) = (show(io, x); nothing)
report(x::LjungBoxResult) = report(stdout, x)
report(io::IO, x::LjungBoxResult) = (show(io, x); nothing)
report(x::BoxPierceResult) = report(stdout, x)
report(io::IO, x::BoxPierceResult) = (show(io, x); nothing)
report(x::DurbinWatsonResult) = report(stdout, x)
report(io::IO, x::DurbinWatsonResult) = (show(io, x); nothing)
report(x::LRTestResult) = report(stdout, x)
report(io::IO, x::LRTestResult) = (show(io, x); nothing)
report(x::LMTestResult) = report(stdout, x)
report(io::IO, x::LMTestResult) = (show(io, x); nothing)
report(x::PretrendTestResult) = report(stdout, x)
report(io::IO, x::PretrendTestResult) = (show(io, x); nothing)

# --- Wrapped bare-return display types (S3/T167) ---
report(x::OddsRatio; conf_level::Real=x.conf_level) = report(stdout, x; conf_level=conf_level)
report(io::IO, x::OddsRatio; conf_level::Real=x.conf_level) = (show(io, x; conf_level=conf_level); nothing)
report(x::MultinomialMarginalEffects; conf_level::Real=x.conf_level) = report(stdout, x; conf_level=conf_level)
report(io::IO, x::MultinomialMarginalEffects; conf_level::Real=x.conf_level) = (show(io, x; conf_level=conf_level); nothing)
report(x::NowcastForecast) = report(stdout, x)
report(io::IO, x::NowcastForecast) = (show(io, x); nothing)
report(x::PanelUnitRootSummary) = report(stdout, x)
report(io::IO, x::PanelUnitRootSummary) = (show(io, x); nothing)

# --- Wave-6 v1.1.0 report() IO fallbacks ---
report(io::IO, r::LMSSVARResult; repro::Bool=false) = (show(IOContext(io, :repro => repro), r); nothing)
report(io::IO, ssk::SteadyStateKalman) = (show(io, ssk); nothing)
report(ssk::SteadyStateKalman) = report(stdout, ssk)

# =============================================================================
# Split Files (table extraction, display, references, nowcasting)
# =============================================================================

include("summary_display.jl")
include("summary_refs.jl")
include("summary_nowcast.jl")
