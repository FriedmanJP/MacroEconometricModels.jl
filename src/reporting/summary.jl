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
has_uncertainty(r::SVARModel) = r.se !== nothing && !isempty(r.se)
function uncertainty_bounds(r::SVARModel)
    has_uncertainty(r) || return nothing
    pe = point_estimate(r)
    z = _conf_z(default_ci_level(r))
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

point_estimate(r::DIDAggResult) = r.att
has_uncertainty(::DIDAggResult) = true
uncertainty_bounds(r::DIDAggResult) = (r.ci_lower, r.ci_upper)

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

point_estimate(r::LPFEVD) = r.bias_correction ? r.bias_corrected : r.proportions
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
    z = _conf_z(default_ci_level(r))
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
    z = T(_conf_z(default_ci_level(r)))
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
has_uncertainty(r::VBQuantileFAVARPosterior) =
    !isempty(r.loadings_draws) && all(D -> size(D, 1) >= 2, r.loadings_draws)
function uncertainty_bounds(r::VBQuantileFAVARPosterior{T};
                            conf_level::Real=default_ci_level(r)) where {T}
    has_uncertainty(r) || return nothing
    lv = _validate_conf_level(conf_level)
    q_lo = (1.0 - Float64(lv)) / 2.0
    q_hi = 1.0 - q_lo
    n_q = length(r.loadings_draws)
    lo = Vector{Matrix{T}}(undef, n_q)
    hi = Vector{Matrix{T}}(undef, n_q)
    for ti in 1:n_q
        l_mat, h_mat = _posterior_draw_bounds(r.loadings_draws[ti], 1, q_lo, q_hi)
        lo[ti] = l_mat
        hi[ti] = h_mat
    end
    return (lo, hi)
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

point_estimate(cr::ConstrainedOPPResult) = point_estimate(cr.result)
has_uncertainty(cr::ConstrainedOPPResult) = has_uncertainty(cr.result)
uncertainty_bounds(cr::ConstrainedOPPResult) = uncertainty_bounds(cr.result)

point_estimate(md::ModestyDiagnostic) = md.eta
has_uncertainty(::ModestyDiagnostic) = false
uncertainty_bounds(::ModestyDiagnostic) = nothing

point_estimate(lw::LucasWedgeDecomposition) = lw.x_wedge
has_uncertainty(::LucasWedgeDecomposition) = false
uncertainty_bounds(::LucasWedgeDecomposition) = nothing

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
- `labels::Union{Nothing,AbstractVector{<:AbstractString}}=nothing`: optional column header
  labels for side-by-side multi-model comparison tables (`report(m1, m2, ...)`).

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

    dof_denom = T_eff > k ? T_eff - k : T_eff
    for j in 1:n
        sigma2_j = sum(abs2, @view(model.U[:, j])) / T(max(dof_denom, 1))
        se_j = _safe_diag_se(diag(XtX_inv) .* sigma2_j)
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
           "Converged" _yesno(res.converged)]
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
report(x::AbstractARIMAModel; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)
report(io::IO, x::AbstractARIMAModel; conf_level::Real=default_ci_level(x)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), x); nothing)
report(x::AbstractFactorModel; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::AbstractFactorModel; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    (show(IOContext(io, :repro => repro, :conf_level => _validate_conf_level(conf_level)), x); nothing)
report(x::AbstractVolatilityModel; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)
report(io::IO, x::AbstractVolatilityModel; conf_level::Real=default_ci_level(x)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), x); nothing)
report(x::AbstractMGARCHModel; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)   # EV-16 (#424): CCC/DCC/BEKK
report(io::IO, x::AbstractMGARCHModel; conf_level::Real=default_ci_level(x)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), x); nothing)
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
function report(io::IO, s::IdentificationStatus)
    spec = Pair[
        "Status" => string(s.status),
        "Shocks" => length(s.ranks),
        "Over-identifying restrictions" => s.n_overidentifying,
    ]
    _show_spec_table(io, "SVAR Identification Status", spec)
    if !isempty(s.ranks)
        n = length(s.ranks)
        rows = Matrix{Any}(undef, n, 4)
        for j in 1:n
            rows[j, 1] = "Shock $j"
            rows[j, 2] = s.ranks[j]
            rows[j, 3] = s.orders[j]
            rows[j, 4] = _yesno(s.ranks[j] >= s.orders[j])
        end
        _pretty_table(io, rows;
            title="Per-Shock Rank & Order Conditions",
            column_labels=["Shock", "Rank", "Required", "Identified"],
            alignment=[:l, :r, :r, :r])
    end
    return nothing
end
report(s::SignIdentifiedSet) = report(stdout, s)
function report(io::IO, s::SignIdentifiedSet{T}) where {T}
    n = length(s.variables)
    H = s.n_accepted > 0 ? size(s.irf_draws, 2) : 0
    _show_spec_table(io, "Sign-Identified Set",
        ["Accepted draws" => "$(s.n_accepted) / $(s.n_total)",
         "Acceptance rate" => _fmt_pct(s.acceptance_rate; digits=1),
         "Variables" => n,
         "IRF horizon" => (H > 0 ? "$H (h = 0..$(H - 1))" : "0")])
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
report(x::DSGEEstimation; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)
function report(io::IO, x::DSGEEstimation; conf_level::Real=default_ci_level(x))
    show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), x)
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
report(m::CointRegModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)      # EV-10 (#418)
report(io::IO, m::CointRegModel; conf_level::Real=default_ci_level(m)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m); nothing)  # EV-10 (#418)
report(m::SURModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)           # EV-35 (#443)
function report(io::IO, m::SURModel{T}; conf_level::Real=default_ci_level(m)) where {T}
    lv = _validate_conf_level(conf_level)
    kind = m.iterated ? "Iterated SUR" : "SUR"
    m.restricted && (kind *= " (restricted)")
    extra = Any["Log-lik." _fmt(m.loglik; digits=2); "Iterations" m.iterations]
    _system_footer(io, m; title = "$kind — $(length(m.eqnames)) equations, Zellner (1962) FGLS",
        extra = extra)
    oms = _infer_system_omitted_masks(m.betas, m.ses, m.vcov_mat; restricted=m.restricted)
    for j in eachindex(m.eqnames)
        _coef_table(io, "Equation: $(m.eqnames[j])", m.varnames[j], m.betas[j], m.ses[j];
            dist = :t, dof_r = max(m.nobs - count(!, oms[j]), 1), level = lv,
            omitted_rows = any(oms[j]) ? findall(oms[j]) : nothing)
    end
    _sig_legend(io)
    return nothing
end
report(m::ThreeSLSModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)      # EV-35 (#443)
function report(io::IO, m::ThreeSLSModel{T}; conf_level::Real=default_ci_level(m)) where {T}
    lv = _validate_conf_level(conf_level)
    extra = Any["Instruments/eq" join(m.n_instruments, ", ")]
    _system_footer(io, m; title = "3SLS — $(length(m.eqnames)) equations, Zellner-Theil (1962)",
        extra = extra)
    oms = _infer_system_omitted_masks(m.betas, m.ses, m.vcov_mat)
    for j in eachindex(m.eqnames)
        _coef_table(io, "Equation: $(m.eqnames[j])", m.varnames[j], m.betas[j], m.ses[j];
            dist = :t, dof_r = max(m.nobs - count(!, oms[j]), 1), level = lv,
            omitted_rows = any(oms[j]) ? findall(oms[j]) : nothing)
    end
    _sig_legend(io)
    return nothing
end
report(m::PanelCointRegModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)      # EV-22 (#430)
report(io::IO, m::PanelCointRegModel; conf_level::Real=default_ci_level(m)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m); nothing)  # EV-22 (#430)

# Panel VAR
report(x::PVARModel; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::PVARModel; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    (show(IOContext(io, :repro => repro, :conf_level => _validate_conf_level(conf_level)), x); nothing)
report(x::PVARStability) = report(stdout, x)
report(io::IO, x::PVARStability) = (show(io, x); nothing)
report(x::PVARTestResult) = report(stdout, x)
report(io::IO, x::PVARTestResult) = (show(io, x); nothing)

# DiD
report(x::DIDResult; conf_level::Real=x.conf_level, repro::Bool=false) = report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::DIDResult; conf_level::Real=x.conf_level, repro::Bool=false) = (show(IOContext(io, :repro => repro), x; conf_level=conf_level); nothing)

report(x::DIDAggResult; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    report(stdout, x; conf_level=conf_level, repro=repro)
report(io::IO, x::DIDAggResult; conf_level::Real=default_ci_level(x), repro::Bool=false) =
    (show(IOContext(io, :repro => repro), x; conf_level=_validate_conf_level(conf_level)); nothing)
report(x::EventStudyLP; conf_level::Real=default_ci_level(x)) = report(stdout, x; conf_level=conf_level)
report(io::IO, x::EventStudyLP; conf_level::Real=default_ci_level(x)) = (show(io, x; conf_level=conf_level); nothing)
report(x::LPDiDResult; conf_level::Real=default_ci_level(x)) = report(stdout, x; conf_level=conf_level)
report(io::IO, x::LPDiDResult; conf_level::Real=default_ci_level(x)) = (show(io, x; conf_level=conf_level); nothing)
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
report(x::FAVARModel; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)
function report(io::IO, x::FAVARModel{T};
                conf_level::Real=default_ci_level(x)) where {T}
    lv = _validate_conf_level(conf_level)
    ctx = IOContext(io, :conf_level => lv)
    show(ctx, x)
    k, n = size(x.B)
    vn = _safe_labels(x.varnames, n, "y")
    coef_names = vcat(String[_INTERCEPT_LABEL],
                      String["L$l.$(vn[v])" for l in 1:x.p for v in 1:n])
    length(coef_names) == k || (coef_names = String["coef_$i" for i in 1:k])
    se_mat = reshape(T.(stderror(x)), k, n)
    dof_r = dof_residual(x)
    for j in 1:n
        _coef_table(io, "Equation: $(vn[j])", coef_names,
                    Vector{T}(@view x.B[:, j]), Vector{T}(@view se_mat[:, j]);
                    dist=:t, dof_r=dof_r, level=lv)
    end
    _sig_legend(io)
    return nothing
end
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
report(ssk::SteadyStateKalman) = report(stdout, ssk)
function report(io::IO, ssk::SteadyStateKalman{T}) where {T}
    n_state, n_obs = size(ssk.K_gain)
    rho = isempty(ssk.closed_loop_eigs) ? zero(T) : maximum(abs, ssk.closed_loop_eigs)
    left = Pair[
        "States"      => n_state,
        "Observables" => n_obs,
    ]
    right = Pair[
        "Max |closed-loop eig|" => _fmt(rho; digits=4),
        "Stable"                => _yesno(Float64(rho) < 1.0 - 1e-12),
    ]
    _estimation_header(io, "Steady-State Kalman Filter (DARE)", left, right)
    if n_state > 0
        gain_label = n_obs == 0 ? "Gain" : (n_obs == 1 ? "Gain K[i,1]" : "Gain ||K[i,:]||_2")
        state_rows = Matrix{Any}(undef, n_state, 4)
        for i in 1:n_state
            state_rows[i, 1] = "State $i"
            state_rows[i, 2] = (i <= size(ssk.P_pred, 1) && i <= size(ssk.P_pred, 2)) ?
                               _fmt(ssk.P_pred[i, i]; digits=4) : "—"
            state_rows[i, 3] = (i <= size(ssk.P_filt, 1) && i <= size(ssk.P_filt, 2)) ?
                               _fmt(ssk.P_filt[i, i]; digits=4) : "—"
            state_rows[i, 4] = if n_obs == 0
                "—"
            elseif n_obs == 1
                _fmt(ssk.K_gain[i, 1]; digits=4)
            else
                _fmt(sqrt(sum(abs2, @view ssk.K_gain[i, :])); digits=4)
            end
        end
        _pretty_table(io, state_rows;
            title="Steady-State Covariance and Kalman Gain",
            column_labels=["State", "Pred. Var P_pred[i,i]", "Filt. Var P_filt[i,i]", gain_label],
            alignment=[:l, :r, :r, :r])
    end
    if n_obs > 0 && size(ssk.F_innov, 1) >= n_obs && size(ssk.F_innov, 2) >= n_obs
        innov_rows = Matrix{Any}(undef, n_obs, 2)
        for j in 1:n_obs
            innov_rows[j, 1] = "Obs $j"
            innov_rows[j, 2] = _fmt(ssk.F_innov[j, j]; digits=4)
        end
        _pretty_table(io, innov_rows;
            title="Innovation Variance",
            column_labels=["Observable", "Innovation Var F[j,j]"],
            alignment=[:l, :r])
    end
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", ssk::SteadyStateKalman{T}) where {T} =
    get(io, :compact, false) ? show(io, ssk) : report(io, ssk)

# =============================================================================
# Extended Pillar Coverage: Data, Reproducibility, Time Series, Structural, IO
# =============================================================================

function _report_via_show(io::IO, x)
    s = sprint(show, x; context=io)
    print(io, s)
    endswith(s, '\n') || println(io)
    return nothing
end

function _report_paths_summary(io::IO, title::AbstractString, pairs::Vector{<:Pair})
    isempty(pairs) && return nothing
    rows = Matrix{Any}(undef, length(pairs), 5)
    for (i, pr) in enumerate(pairs)
        nm, v = first(pr), last(pr)
        rows[i, 1] = string(nm)
        if isempty(v)
            rows[i, 2] = rows[i, 3] = rows[i, 4] = rows[i, 5] = "—"
        else
            rows[i, 2] = _fmt(first(v))
            rows[i, 3] = _fmt(minimum(v))
            rows[i, 4] = _fmt(maximum(v))
            rows[i, 5] = _fmt(last(v))
        end
    end
    _pretty_table(io, rows;
        title=String(title),
        column_labels=["Variable", "Initial", "Min", "Max", "Terminal"],
        alignment=[:l, :r, :r, :r, :r])
    return nothing
end

# --- Reproducibility & Core ---
report(m::ReproManifest; repro::Bool=false) = report(stdout, m; repro=repro)
report(io::IO, m::ReproManifest; repro::Bool=false) =
    (show(IOContext(io, :repro => repro), m); nothing)

for _RT in (
    :ReproReport,
    :DataSummary, :DataDiagnostic,
    :BandpassFilterResult, :GPHResult, :LocalWhittleResult,
    :FisherTestResult, :BartlettWhiteNoiseResult,
    :NegativeWeightResult,
    :IOSourceTable,
    :AbstractInformationStructure, :AbstractCovarianceEstimator, :GMMWeighting,
    :AbstractSVARRestriction, :ForecastCondition,
    :LinearDSGE, :IdentificationDiagnostics, :PosteriorPredictiveCheck,
    :MCMCDiagnostics, :PriorPosteriorOverlap, :PosteriorMode,
    :PriorPredictiveResult, :LearningRateCheck,
    :CTAiyagari, :CTTwoAsset, :BlanchardOLG, :LifeCycleOLG,
    :DCEGMProblem, :DCEGMFirm, :DCEGMTransition,
    :FirmSystem, :KhanThomasTransition,
    :IntermediarySystem, :IntermediaryPE, :IntermediaryTransition,
    :AbstractSSJBlock, :ObservationTrends, :PrefilterSpec,
)
    @eval begin
        report(x::$_RT) = report(stdout, x)
        report(io::IO, x::$_RT) = _report_via_show(io, x)
    end
end

report(x::ARDLLongRun; conf_level::Real=default_ci_level(x)) =
    report(stdout, x; conf_level=conf_level)
report(io::IO, x::ARDLLongRun; conf_level::Real=default_ci_level(x)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), x); nothing)

# Structured NamedTuple return types from package routines (e.g. ordered choice
# marginal_effects, regime covariance tests, Sargan-J / weak-IV horizon summaries)
report(nt::NamedTuple) = report(stdout, nt)
function report(io::IO, nt::NamedTuple)
    ks = keys(nt)
    if (:effects in ks) && (:se in ks) && (:varnames in ks) && (:categories in ks)
        eff = nt.effects
        se = nt.se
        vns = nt.varnames
        cats = nt.categories
        nr, nc = size(eff)
        tbl = Matrix{Any}(undef, 2 * nr, nc + 1)
        for i in 1:nr
            tbl[2i - 1, 1] = i <= length(vns) ? string(vns[i]) : "Var $i"
            tbl[2i, 1] = ""
            for j in 1:nc
                tbl[2i - 1, j + 1] = _fmt(eff[i, j])
                tbl[2i, j + 1] = "($(_fmt(se[i, j])))"
            end
        end
        _pretty_table(io, tbl;
            title="Ordered Choice Marginal Effects (Std. Errors in Parentheses)",
            column_labels=vcat(["Variable"], ["Pr(y = $(c))" for c in cats]),
            alignment=vcat([:l], fill(:r, nc)))
        return nothing
    elseif (:statistic in ks) && (:pvalue in ks) && (:pairs in ks)
        prs = nt.pairs
        np = length(prs)
        has_bonf = :pvalue_bonferroni in ks
        tbl = Matrix{Any}(undef, np, has_bonf ? 4 : 3)
        for i in 1:np
            tbl[i, 1] = "$(prs[i][1]) vs $(prs[i][2])"
            tbl[i, 2] = _fmt(nt.statistic[i])
            tbl[i, 3] = _format_pvalue(nt.pvalue[i])
            has_bonf && (tbl[i, 4] = _format_pvalue(nt.pvalue_bonferroni[i]))
        end
        hdrs = has_bonf ? ["Pair", "Statistic", "P-value", "Bonferroni P"] : ["Pair", "Statistic", "P-value"]
        _pretty_table(io, tbl;
            title="Pairwise Hypothesis Test Summary",
            column_labels=hdrs,
            alignment=vcat([:l], fill(:r, length(hdrs) - 1)))
        return nothing
    elseif (:results in ks) && (:conclusion in ks) && (nt.results isa AbstractDict{Symbol,<:AbstractUnitRootTest})
        res_dict = nt.results
        if !isempty(res_dict)
            canonical_order = (:adf, :kpss, :pp, :za, :ng_perron, :ngperron, :fourier_adf, :dfgls)
            ordered_keys = Symbol[k for k in canonical_order if haskey(res_dict, k)]
            extra_keys = sort!(Symbol[k for k in keys(res_dict) if !(k in canonical_order)])
            append!(ordered_keys, extra_keys)
            labels = Dict{Symbol,String}(
                :adf         => "ADF",
                :kpss        => "KPSS",
                :pp          => "PP",
                :za          => "Zivot-Andrews",
                :ng_perron   => "Ng-Perron (MZt)",
                :ngperron    => "Ng-Perron (MZt)",
                :fourier_adf => "Fourier ADF",
                :dfgls       => "DF-GLS",
            )
            trend_labels = Dict{Symbol,String}(
                :none     => "None",
                :constant => "Constant",
                :trend    => "Trend",
                :both     => "Both",
            )
            tbl = Matrix{Any}(undef, length(ordered_keys), 5)
            for (i, k) in enumerate(ordered_keys)
                r = res_dict[k]
                tbl[i, 1] = get(labels, k, uppercase(string(k)))
                tbl[i, 2] = hasproperty(r, :statistic) ? _fmt(r.statistic) :
                            (hasproperty(r, :MZt) ? _fmt(r.MZt) : "—")
                tbl[i, 3] = hasproperty(r, :pvalue) ? _format_pvalue(r.pvalue) : "—"
                tbl[i, 4] = hasproperty(r, :lags) ? string(r.lags) :
                            (hasproperty(r, :bandwidth) ? string(r.bandwidth) : "—")
                tbl[i, 5] = hasproperty(r, :regression) ?
                            get(trend_labels, r.regression, string(r.regression)) : "—"
            end
            _pretty_table(io, tbl;
                title="Unit Root Test Battery Summary",
                column_labels=["Test", "Statistic", "P-value", "Lags/BW", "Trend"],
                alignment=[:l, :r, :r, :r, :l])
        end
        _show_note(io, "Conclusion: $(nt.conclusion)")
        return nothing
    else
        rows = Matrix{Any}(undef, length(ks), 2)
        for (i, k) in enumerate(ks)
            v = getfield(nt, k)
            rows[i, 1] = string(k)
            rows[i, 2] = v isa AbstractFloat ? _fmt(v) :
                         v isa Bool ? _yesno(v) :
                         v isa AbstractVector{<:AbstractFloat} ? join([_fmt(x) for x in first(v, min(length(v), 6))], ", ") * (length(v) > 6 ? ", …" : "") :
                         string(v)
        end
        _pretty_table(io, rows;
            title="Summary",
            column_labels=["Field", "Value"],
            alignment=[:l, :r])
        return nothing
    end
end

# DataFrame tabular report (capped for readability in interactive/docs workflows)
report(df::DataFrames.AbstractDataFrame; max_rows::Int=30) =
    report(stdout, df; max_rows=max_rows)
function report(io::IO, df::DataFrames.AbstractDataFrame; max_rows::Int=30)
    nr, nc = DataFrames.nrow(df), DataFrames.ncol(df)
    nshow = min(nr, max(max_rows, 1))
    cols = DataFrames.names(df)
    mat = Matrix{Any}(undef, nshow, nc)
    for j in 1:nc
        col = df[!, j]
        for i in 1:nshow
            v = col[i]
            mat[i, j] = v === missing ? "—" : (v isa AbstractFloat ? _fmt(v) : v)
        end
    end
    _pretty_table(io, mat;
        title="DataFrame ($nr × $nc)",
        column_labels=String.(cols),
        alignment=[eltype(df[!, j]) <: Union{Missing,Real} ? :r : :l for j in 1:nc])
    nr > nshow && _show_note(io, "Showing first $nshow of $nr rows.")
    return nothing
end

# Side-by-side multi-model AEA comparison table
report(m1::StatsAPI.StatisticalModel, m2::StatsAPI.StatisticalModel,
       ms::StatsAPI.StatisticalModel...;
       labels::Union{Nothing,AbstractVector{<:AbstractString}}=nothing) =
    report(stdout, m1, m2, ms...; labels=labels)

function report(io::IO, m1::StatsAPI.StatisticalModel, m2::StatsAPI.StatisticalModel,
                ms::StatsAPI.StatisticalModel...;
                labels::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)
    models = (m1, m2, ms...)
    K = length(models)
    col_hdrs = if labels === nothing
        ["($k)" for k in 1:K]
    else
        length(labels) == K || throw(ArgumentError(
            "report: labels length ($(length(labels))) must match number of models ($K)."))
        String.(collect(labels))
    end

    extracted = Vector{Tuple{Vector{String},Vector{Float64},Vector{Float64},Vector{Float64}}}(undef, K)
    ok_side_by_side = true
    for (k, mk) in enumerate(models)
        try
            ct = StatsAPI.coeftable(mk)
            nms = String.(ct.rownms)
            if isempty(nms) || isempty(ct.cols) || length(unique(nms)) != length(nms)
                ok_side_by_side = false
                break
            end
            est_col = something(findfirst(x -> lowercase(x) in ("estimate", "coef.", "coef"), ct.colnms), 1)
            se_col = findfirst(x -> lowercase(x) in ("std_error", "std. error", "std error", "se", "stderr"), ct.colnms)
            est = Float64[(v isa Real && !(v isa Bool)) ? Float64(v) : NaN for v in ct.cols[est_col]]
            se = se_col !== nothing ?
                Float64[(v isa Real && !(v isa Bool)) ? Float64(v) : NaN for v in ct.cols[se_col]] :
                fill(NaN, length(nms))
            pv = (ct.pvalcol > 0 && ct.pvalcol <= length(ct.cols)) ?
                Float64[(v isa Real && !(v isa Bool)) ? Float64(v) : NaN for v in ct.cols[ct.pvalcol]] :
                fill(NaN, length(nms))
            extracted[k] = (nms, est, se, pv)
        catch
            ok_side_by_side = false
            break
        end
    end

    if !ok_side_by_side
        for (k, mk) in enumerate(models)
            k > 1 && println(io)
            report(io, mk)
        end
        return nothing
    end

    all_terms = String[]
    seen_terms = Set{String}()
    for (nms, _, _, _) in extracted, nm in nms
        if !(nm in seen_terms)
            push!(seen_terms, nm)
            push!(all_terms, nm)
        end
    end

    rows = Vector{Vector{Any}}()
    for term in all_terms
        est_row = Vector{Any}(undef, K + 1)
        se_row = Vector{Any}(undef, K + 1)
        est_row[1] = term
        se_row[1] = ""
        any_se = false
        for k in 1:K
            nms, est, se, pv = extracted[k]
            idx = findfirst(==(term), nms)
            if idx === nothing || !isfinite(est[idx])
                est_row[k + 1] = ""
                se_row[k + 1] = ""
            else
                stars = isfinite(pv[idx]) ? _significance_stars(pv[idx]) : ""
                est_row[k + 1] = string(_fmt(est[idx]), stars)
                if isfinite(se[idx]) && se[idx] > 0
                    se_row[k + 1] = "($(_fmt(se[idx])))"
                    any_se = true
                else
                    se_row[k + 1] = ""
                end
            end
        end
        push!(rows, est_row)
        any_se && push!(rows, se_row)
    end

    # Fit statistics rows
    nobs_vals = Any[try StatsAPI.nobs(mk) catch; nothing end for mk in models]
    if any(v -> v !== nothing, nobs_vals)
        push!(rows, vcat(Any["Observations"], [v === nothing ? "—" : v for v in nobs_vals]))
    end
    for (lbl, fn, dg) in (
        ("R-squared", StatsAPI.r2, 4),
        ("Log-likelihood", StatsAPI.loglikelihood, 2),
        ("AIC", StatsAPI.aic, 2),
        ("BIC", StatsAPI.bic, 2),
    )
        vals = Float64[try Float64(fn(mk)) catch; NaN end for mk in models]
        if any(isfinite, vals)
            push!(rows, vcat(Any[lbl], [isfinite(v) ? _fmt(v; digits=dg) : "—" for v in vals]))
        end
    end

    mat = Matrix{Any}(undef, length(rows), K + 1)
    for (i, r) in enumerate(rows), j in 1:(K + 1)
        mat[i, j] = r[j]
    end
    _pretty_table(io, mat;
        title="Model Comparison",
        column_labels=vcat([""], col_hdrs),
        alignment=vcat([:l], fill(:r, K)))
    _sig_legend(io)
    return nothing
end

# --- Data Containers ---
function _report_data_summary_capped(io::IO, d::AbstractMacroData)
    s = describe_data(d)
    if s.n_vars <= 15
        show(io, s)
    else
        k = 10
        s_sub = DataSummary(
            s.varnames[1:k], s.n[1:k], s.mean[1:k], s.std[1:k],
            s.min[1:k], s.p25[1:k], s.median[1:k], s.p75[1:k],
            s.max[1:k], s.skewness[1:k], s.kurtosis[1:k],
            s.T_obs, k, s.frequency,
        )
        show(io, s_sub)
        _show_note(io, "Showing first $k of $(s.n_vars) variables; call report(describe_data(data)) for full summary.")
    end
    return nothing
end

report(d::TimeSeriesData) = report(stdout, d)
function report(io::IO, d::TimeSeriesData{T}) where {T}
    span = !isempty(d.dates) ? "$(first(d.dates)) – $(last(d.dates))" : "1 – $(d.T_obs)"
    spec = Pair{String,Any}[
        "Observations" => d.T_obs,
        "Variables"    => d.n_vars,
        "Frequency"    => string(d.frequency),
        "Sample span"  => span,
    ]
    !isempty(d.desc) && push!(spec, "Description" => d.desc)
    _show_spec_table(io, "Time Series Data Container", spec)
    d.n_vars > 0 && d.T_obs > 0 && _report_data_summary_capped(io, d)
    return nothing
end

report(d::PanelData) = report(stdout, d)
function report(io::IO, d::PanelData{T}) where {T}
    spec = Pair{String,Any}[
        "Observations" => d.T_obs,
        "Variables"    => d.n_vars,
        "Groups"       => d.n_groups,
        "Balanced"     => _yesno(d.balanced),
        "Frequency"    => string(d.frequency),
    ]
    d.cohort_id !== nothing && push!(spec, "Cohorts" => length(unique(d.cohort_id)))
    !isempty(d.desc) && push!(spec, "Description" => d.desc)
    _show_spec_table(io, "Panel Data Container", spec)
    d.n_vars > 0 && d.T_obs > 0 && _report_data_summary_capped(io, d)
    return nothing
end

report(d::CrossSectionData) = report(stdout, d)
function report(io::IO, d::CrossSectionData{T}) where {T}
    spec = Pair{String,Any}[
        "Observations" => d.N_obs,
        "Variables"    => d.n_vars,
    ]
    !isempty(d.desc) && push!(spec, "Description" => d.desc)
    _show_spec_table(io, "Cross-Section Data Container", spec)
    d.n_vars > 0 && d.N_obs > 0 && _report_data_summary_capped(io, d)
    return nothing
end

# --- SVAR Pattern ---
report(p::SVARPattern) = report(stdout, p)
function report(io::IO, p::SVARPattern{T}) where {T}
    n = size(p.A, 1)
    spec = Pair[
        "Dimension"            => "$(n) × $(n)",
        "Free parameters in A" => count(isnan, p.A),
        "Free parameters in B" => count(isnan, p.B),
        "Long-run pattern"     => _yesno(p.long_run !== nothing),
    ]
    _show_spec_table(io, "SVAR AB Identification Pattern", spec)
    for (lbl, M) in (("Pattern A", p.A), ("Pattern B", p.B))
        tbl = Matrix{Any}(undef, n, n + 1)
        for i in 1:n
            tbl[i, 1] = "Eq $i"
            for j in 1:n
                tbl[i, j + 1] = isnan(M[i, j]) ? "free" : _fmt(M[i, j])
            end
        end
        _pretty_table(io, tbl;
            title=lbl,
            column_labels=vcat([""], ["Col $j" for j in 1:n]),
            alignment=vcat([:l], fill(:r, n)))
    end
    return nothing
end

# --- IO Metadata & Satellite Extensions ---
report(m::IOMetadata) = report(stdout, m)
function report(io::IO, m::IOMetadata)
    spec = Pair[
        "Source"          => (isempty(m.source) ? "—" : m.source),
        "Version"         => (isempty(m.version) ? "—" : m.version),
        "Files"           => length(m.files),
        "History entries" => length(m.history),
    ]
    _show_spec_table(io, "Input-Output Table Metadata", spec)
    if !isempty(m.files)
        fmat = Matrix{Any}(undef, length(m.files), 2)
        for (i, (u, fn)) in enumerate(m.files)
            fmat[i, 1] = fn
            fmat[i, 2] = u
        end
        _pretty_table(io, fmat;
            title="Registered Files",
            column_labels=["Local File", "Origin"],
            alignment=[:l, :l])
    end
    if !isempty(m.history)
        hmat = Matrix{Any}(undef, length(m.history), 2)
        for (i, h) in enumerate(m.history)
            hmat[i, 1] = i
            hmat[i, 2] = h
        end
        _pretty_table(io, hmat;
            title="Provenance History",
            column_labels=["Step", "Event"],
            alignment=[:r, :l])
    end
    return nothing
end

report(ext::IOExtension) = report(stdout, ext)
function report(io::IO, ext::IOExtension{T}) where {T}
    ns, nsec = size(ext.F)
    rows = Matrix{Any}(undef, ns, 4)
    for i in 1:ns
        rows[i, 1] = i <= length(ext.stressors) ? ext.stressors[i] : "Stressor $i"
        rows[i, 2] = i <= length(ext.unit) ? ext.unit[i] : ""
        rows[i, 3] = _fmt(sum(@view(ext.F[i, :])))
        rows[i, 4] = _fmt(nsec > 0 ? sum(@view(ext.S[i, :])) / nsec : zero(T))
    end
    _pretty_table(io, rows;
        title="Input-Output Satellite Extension ($ns stressors × $nsec sectors)",
        column_labels=["Stressor", "Unit", "Total Flow", "Mean Intensity"],
        alignment=[:l, :l, :r, :r])
    return nothing
end

# --- Structural DSL IR & Compiler Outputs ---
report(econ::Economy) = report(stdout, econ)
function report(io::IO, econ::Economy)
    ir = econ.ir
    n_eq = sum(length(b.equations) for b in ir.blocks; init=0)
    n_agents = max(length(ir.agents), count(b -> b isa AbstractAgentBlock, econ.blocks))
    block_names = sort!(String[string(block_name(b)) for b in econ.blocks])
    spec = Pair[
        "Economy"              => string(econ.name),
        "Blocks"               => isempty(block_names) ? "0" : "$(length(block_names)) ($(join(block_names, ", ")))",
        "Equation blocks"      => length(ir.blocks),
        "Agent blocks"         => n_agents,
        "Equations"            => n_eq,
        "Endogenous variables" => length(ir.variables),
        "Exogenous shocks"     => length(ir.shocks),
        "Parameters"           => length(ir.parameters),
        "Information channels" => length(ir.information),
        "Constraints"          => length(ir.constraints),
        "Compiled"             => _yesno(econ.compiled !== nothing),
    ]
    _show_spec_table(io, "Structural Economy", spec)
    return nothing
end

report(ir::EconomyIR) = report(stdout, ir)
function report(io::IO, ir::EconomyIR)
    n_eq = sum(length(b.equations) for b in ir.blocks; init=0)
    spec = Pair[
        "Economy"              => string(ir.name),
        "Equation blocks"      => length(ir.blocks),
        "Agent blocks"         => length(ir.agents),
        "Equations"            => n_eq,
        "Endogenous variables" => length(ir.variables),
        "Exogenous shocks"     => length(ir.shocks),
        "Parameters"           => length(ir.parameters),
        "Calibration targets"  => length(ir.calibrations),
        "Information channels" => length(ir.information),
        "Constraints"          => length(ir.constraints),
    ]
    _show_spec_table(io, "Economy Intermediate Representation", spec)
    return nothing
end

report(pp::ParameterPartition) = report(stdout, pp)
function report(io::IO, pp::ParameterPartition)
    fmt_syms(v) = isempty(v) ? "—" : join(string.(v), ", ")
    spec = Pair[
        "Free parameters"    => length(pp.free_params),
        "Derived parameters" => length(pp.derived_order),
        "Steady-state (ss)"  => fmt_syms(pp.ss),
        "Dynamic (dyn)"      => fmt_syms(pp.dyn),
        "Shock (shock)"      => fmt_syms(pp.shock),
        "Observation (obs)"  => fmt_syms(pp.obs),
        "Derived (:=)"       => fmt_syms(pp.derived_order),
    ]
    _show_spec_table(io, "Structural Parameter Partition", spec)
    return nothing
end

report(sp::StructuralSparsity) = report(stdout, sp)
function report(io::IO, sp::StructuralSparsity)
    neq, nendog = size(sp.S_cur)
    spec = Pair[
        "System dimension"        => "$(neq) × $(nendog)",
        "Lag incidences (t-1)"    => count(sp.S_lag),
        "Current incidences (t)"  => count(sp.S_cur),
        "Lead incidences (t+1)"   => count(sp.S_lead),
        "Shock incidences"        => count(sp.S_shock),
        "Steady-state SCC blocks" => length(sp.ss_scc_blocks),
    ]
    _show_spec_table(io, "Structural Incidence & Sparsity", spec)
    return nothing
end

report(ce::CompiledEconomy) = report(stdout, ce)
function report(io::IO, ce::CompiledEconomy)
    pp = ce.partition
    spec = Pair[
        "Economy"                   => string(ce.ir.name),
        "User endogenous variables" => length(ce.original_endog),
        "Lowered variables"         => length(ce.endog),
        "Forward-looking variables" => length(ce.forward_indices),
        "Exogenous shocks"          => length(ce.exog),
        "Max lag / lead"            => "$(ce.max_lag) / $(ce.max_lead)",
        "Free parameters"           => "$(length(pp.free_params)) (ss=$(length(pp.ss)), dyn=$(length(pp.dyn)), shock=$(length(pp.shock)), obs=$(length(pp.obs)))",
        "Derived parameters"        => length(pp.derived_order),
        "Expectation auxiliaries"   => length(ce.expectation_aux),
        "Steady-state SCC blocks"   => length(ce.sparsity.ss_scc_blocks),
        "Residual kernel"           => string(nameof(typeof(ce.kernel))),
    ]
    _show_spec_table(io, "Compiled Structural Economy", spec)
    return nothing
end

report(ss::EconomySteadyState) = report(stdout, ss)
function report(io::IO, ss::EconomySteadyState{T}) where {T}
    ce = _ensure_compiled(ss.economy)
    n_orig = length(ce.original_endog)
    spec = Pair[
        "Economy"           => string(ss.economy.name),
        "Variables"         => n_orig,
        "Converged"         => _yesno(ss.converged),
        "Residual sup-norm" => _fmt_diag(ss.residual_norm),
    ]
    _show_spec_table(io, "Economy Deterministic Steady State", spec)
    if n_orig > 0
        rows = Matrix{Any}(undef, n_orig, 3)
        for i in 1:n_orig
            rows[i, 1] = string(ce.original_endog[i])
            rows[i, 2] = string(i <= length(ce.scale) ? ce.scale[i] : :level)
            rows[i, 3] = _fmt(ss.original[i]; digits=6)
        end
        _pretty_table(io, rows;
            title="Steady-State Levels",
            column_labels=["Variable", "Scale", "Value"],
            alignment=[:l, :l, :r])
    end
    return nothing
end

report(ss::MultiBlockSteadyState) = report(stdout, ss)
function report(io::IO, ss::MultiBlockSteadyState{T}) where {T}
    spec = Pair[
        "Economy"       => string(ss.economy.name),
        "Blocks"        => length(ss.economy.blocks),
        "Converged"     => _yesno(ss.converged),
        "Residual norm" => _fmt_diag(ss.residual_norm),
    ]
    _show_spec_table(io, "Multi-Block Stationary General Equilibrium", spec)
    pkeys = sort(collect(keys(ss.prices)); by=string)
    if !isempty(pkeys)
        pmat = Matrix{Any}(undef, length(pkeys), 2)
        for (i, k) in enumerate(pkeys)
            pmat[i, 1] = string(k)
            pmat[i, 2] = _fmt(ss.prices[k]; digits=6)
        end
        _pretty_table(io, pmat;
            title="Equilibrium Prices",
            column_labels=["Price", "Value"],
            alignment=[:l, :r])
    end
    akeys = sort(collect(keys(ss.aggregates)); by=string)
    if !isempty(akeys)
        amat = Matrix{Any}(undef, length(akeys), 2)
        for (i, k) in enumerate(akeys)
            amat[i, 1] = string(k)
            amat[i, 2] = _fmt(ss.aggregates[k]; digits=6)
        end
        _pretty_table(io, amat;
            title="Equilibrium Aggregates",
            column_labels=["Aggregate", "Value"],
            alignment=[:l, :r])
    end
    return nothing
end

report(sol::SSJEconomySolution) = report(stdout, sol)
function report(io::IO, sol::SSJEconomySolution{T}) where {T}
    spec = Pair[
        "Economy"                  => string(sol.economy.name),
        "Truncation horizon (T)"   => sol.T_horizon,
        "Unknowns"                 => join(string.(sol.unknowns), ", "),
        "Market-clearing targets"  => join(string.(sol.targets), ", "),
        "Aggregate shocks"         => join(sol.shock_names, ", "),
        "Observables"              => join(sol.obs_names, ", "),
        "Reduced Ho-Kalman states" => size(sol.G1, 1),
        "Determinate"              => _yesno(is_determined(sol)),
        "Stable"                   => _yesno(is_stable(sol)),
        "Hankel energy explained"  => _fmt_pct(sol.explained_variance; digits=2),
    ]
    _show_spec_table(io, "Sequence-Space Jacobian General-Equilibrium Solution", spec)
    return nothing
end

report(tr::EconomyTransition) = report(stdout, tr)
function report(io::IO, tr::EconomyTransition{T}) where {T}
    spec = Pair[
        "Economy"               => string(tr.economy.name),
        "Transition horizon"    => tr.T_periods,
        "Converged"             => _yesno(tr.converged),
        "Max clearing residual" => _fmt_diag(tr.max_residual),
    ]
    _show_spec_table(io, "General-Equilibrium Transition Path", spec)
    pkeys = sort(collect(keys(tr.paths)); by=string)
    _report_paths_summary(io, "Aggregate Transition Paths",
        [string(k) => tr.paths[k] for k in pkeys])
    return nothing
end

# --- Heterogeneous-Agent Grid & Parametric Density Summaries ---
report(d::HAGridDiagnostics) = report(stdout, d)
function report(io::IO, d::HAGridDiagnostics{T}) where {T}
    spec = Pair[
        "Asset bounds"          => "[$(_fmt(d.a_min)), $(_fmt(d.a_max))]",
        "Grid size (n_a × n_e)" => "$(d.n_a) × $(d.n_e)",
        "Mass at ceiling (%)"   => _fmt(100 * d.ceiling_mass; digits=6),
        "Mass at floor (%)"     => _fmt(100 * d.floor_mass; digits=4),
        "Cells with a' > a_max" => d.n_cells_above,
        "Max policy a'"         => _fmt(d.max_savings; digits=4),
        "Holdings ∫a dμ"        => _fmt(d.assets_held; digits=6),
        "Policy ∫a' dμ"         => _fmt(d.assets_desired; digits=6),
        "Clearing residual"     => _fmt_diag(d.clearing_residual),
        "Relative residual"     => _fmt_diag(d.relative_residual),
        "Verdict"               => (d.adequate ? "Adequate" : "TRUNCATED"),
    ]
    _show_spec_table(io, "Heterogeneous-Agent Asset Grid Diagnostics", spec)
    return nothing
end

report(pd::ParametricDensity) = report(stdout, pd)
function report(io::IO, pd::ParametricDensity{T}) where {T}
    nm = length(pd.lambda)
    spec = Pair[
        "Moment order"    => nm,
        "Mean"            => _fmt(pd.center; digits=6),
        "Std. dev."       => _fmt(pd.scale; digits=6),
        "Log normalizer"  => _fmt(pd.log_norm; digits=6),
        "Iterations"      => pd.iterations,
        "Moment residual" => _fmt_diag(pd.residual),
        "Converged"       => _yesno(pd.converged),
    ]
    _show_spec_table(io, "Exponential-Family Parametric Density", spec)
    if nm > 0
        rows = Matrix{Any}(undef, nm, 3)
        for k in 1:nm
            rows[k, 1] = k
            rows[k, 2] = _fmt(pd.lambda[k]; digits=6)
            rows[k, 3] = k <= length(pd.moments) ? _fmt(pd.moments[k]; digits=6) : "—"
        end
        _pretty_table(io, rows;
            title="Moment Multipliers",
            column_labels=["Order", "Multiplier (λ)", "Moment"],
            alignment=[:r, :r, :r])
    end
    return nothing
end

report(fam::WinberryFamily) = report(stdout, fam)
function report(io::IO, fam::WinberryFamily{T}) where {T}
    ne = length(fam.densities)
    spec = Pair[
        "Income states"       => ne,
        "Moments per state"   => fam.n_moments,
        "Distribution states" => ne * fam.n_moments,
        "Quadrature nodes"    => length(fam.nodes),
        "Support bounds"      => "[$(_fmt(fam.bounds[1])), $(_fmt(fam.bounds[2]))]",
        "Converged"           => _yesno(fam.converged),
    ]
    _show_spec_table(io, "Winberry Parametric Distribution Family", spec)
    if ne > 0
        rows = Matrix{Any}(undef, ne, 5)
        for j in 1:ne
            pd = fam.densities[j]
            rows[j, 1] = "State $j"
            rows[j, 2] = _fmt(fam.mass[j]; digits=4)
            rows[j, 3] = _fmt(pd.center; digits=4)
            rows[j, 4] = _fmt(pd.scale; digits=4)
            rows[j, 5] = _fmt_diag(pd.residual)
        end
        _pretty_table(io, rows;
            title="Conditional Densities",
            column_labels=["Income State", "Mass", "Mean", "Std. Dev.", "Residual"],
            alignment=[:l, :r, :r, :r, :r])
    end
    return nothing
end

# --- Continuous-Time & OLG Solutions and Transitions ---
report(tr::CTTransition) = report(stdout, tr)
function report(io::IO, tr::CTTransition{T}) where {T}
    tspan = isempty(tr.t) ? "—" : "$(_fmt(first(tr.t))) – $(_fmt(last(tr.t)))"
    spec = Pair[
        "Time steps" => length(tr.t),
        "Time span"  => tspan,
        "Converged"  => _yesno(tr.converged),
        "Iterations" => tr.iterations,
    ]
    _show_spec_table(io, "Continuous-Time Aiyagari MIT Transition", spec)
    _report_paths_summary(io, "Equilibrium Transition Paths", [
        "Productivity Z"  => tr.Z,
        "Capital K"       => tr.K,
        "Interest rate r" => tr.r,
        "Wage w"          => tr.w,
        "Consumption C"   => tr.C,
    ])
    return nothing
end

report(tr::CTTwoAssetTransition) = report(stdout, tr)
function report(io::IO, tr::CTTwoAssetTransition{T}) where {T}
    tspan = isempty(tr.t) ? "—" : "$(_fmt(first(tr.t))) – $(_fmt(last(tr.t)))"
    spec = Pair[
        "Time steps" => length(tr.t),
        "Time span"  => tspan,
        "Converged"  => _yesno(tr.converged),
        "Iterations" => tr.iterations,
    ]
    _show_spec_table(io, "Continuous-Time Two-Asset MIT Transition", spec)
    _report_paths_summary(io, "Equilibrium Transition Paths", [
        "Productivity Z"    => tr.Z,
        "Illiquid capital K" => tr.K,
        "Liquid bonds B"    => tr.B,
        "Illiquid return r_a" => tr.r_a,
        "Liquid return r_b" => tr.r_b,
        "Wage w"            => tr.w,
        "Consumption C"     => tr.C,
    ])
    return nothing
end

report(sol::BlanchardOLGSolution) = report(stdout, sol)
function report(io::IO, sol::BlanchardOLGSolution{T}) where {T}
    spec = Pair[
        "Determinate"           => _yesno(sol.determinate),
        "Stable eigenvalue"     => _fmt(sol.stable_eig; digits=6),
        "Policy function slope" => _fmt(sol.policy_slope; digits=6),
        "Steady-state k"        => _fmt(sol.ss.k; digits=6),
        "Steady-state C"        => _fmt(sol.ss.C; digits=6),
        "Steady-state r"        => _fmt(sol.ss.r; digits=6),
        "Steady-state w"        => _fmt(sol.ss.w; digits=6),
    ]
    _show_spec_table(io, "Perpetual-Youth OLG Linearized Dynamics", spec)
    size(sol.M) == (2, 2) && _matrix_table(io, sol.M, "State-Jump Jacobian (M)";
        row_labels=["dk_{t+1}", "dC_{t+1}"], col_labels=["dk_t", "dC_t"])
    return nothing
end

report(tr::LifeCycleTransition) = report(stdout, tr)
function report(io::IO, tr::LifeCycleTransition{T}) where {T}
    spec = Pair[
        "Periods"             => length(tr.K),
        "Cohorts (J)"         => tr.ss.spec.J,
        "Retirement cohort"   => tr.ss.spec.J_retire,
        "Payroll tax rate τ"  => _fmt(tr.tau; digits=4),
        "Converged"           => _yesno(tr.converged),
        "Shooting iterations" => tr.iterations,
    ]
    _show_spec_table(io, "Life-Cycle OLG Transition Dynamics", spec)
    _report_paths_summary(io, "Macroeconomic Transition Paths", [
        "Productivity Z"  => tr.Z,
        "Capital K"       => tr.K,
        "Output Y"        => tr.Y,
        "Consumption C"   => tr.C,
        "Interest rate r" => tr.r,
        "Wage w"          => tr.w,
        "Pension benefit" => tr.pension,
    ])
    return nothing
end

# --- Structural Estimation Specifications ---
report(jp::JointPrior) = report(stdout, jp)
function report(io::IO, jp::JointPrior{T}) where {T}
    k = length(jp.param_names)
    rows = Matrix{Any}(undef, k, 3)
    for i in 1:k
        rows[i, 1] = string(jp.param_names[i])
        rows[i, 2] = isfinite(jp.lower[i]) ? _fmt(jp.lower[i]) : "-∞"
        rows[i, 3] = isfinite(jp.upper[i]) ? _fmt(jp.upper[i]) : "∞"
    end
    _pretty_table(io, rows;
        title="Joint Prior — $(nameof(typeof(jp.dist))) ($k parameters)",
        column_labels=["Parameter", "Lower", "Upper"],
        alignment=[:l, :r, :r])
    return nothing
end

report(ps::PriorSpec) = report(stdout, ps)
function report(io::IO, ps::PriorSpec{T}) where {T}
    n = length(ps.param_names)
    rows = Matrix{Any}(undef, n, 4)
    for i in 1:n
        rows[i, 1] = string(ps.param_names[i])
        d = ps.marginals[i]
        if d !== nothing
            rows[i, 2] = string(nameof(typeof(d)))
        else
            jidx = findfirst(inds -> i in inds, ps.joint_indices)
            rows[i, 2] = jidx === nothing ? "joint" : "Joint[#$jidx] $(nameof(typeof(ps.joints[jidx].dist)))"
        end
        rows[i, 3] = isfinite(ps.lower[i]) ? _fmt(ps.lower[i]) : "-∞"
        rows[i, 4] = isfinite(ps.upper[i]) ? _fmt(ps.upper[i]) : "∞"
    end
    _pretty_table(io, rows;
        title="Prior Specification ($n parameters, $(length(ps.joints)) joint blocks)",
        column_labels=["Parameter", "Distribution", "Lower", "Upper"],
        alignment=[:l, :l, :r, :r])
    return nothing
end

report(obs::ObservationModel) = report(stdout, obs)
function report(io::IO, obs::ObservationModel{T}) where {T}
    spec = Pair[
        "Model"              => string(obs.name),
        "Observables"        => (isempty(obs.obs_names) ? "—" : join(string.(obs.obs_names), ", ")),
        "Equations"          => length(obs.equations),
        "Observation params" => length(obs.params),
        "Covariance mode"    => string(obs.cov_mode),
        "Prefilter"          => string(obs.prefilter),
    ]
    _show_spec_table(io, "Structural Observation Model", spec)
    return nothing
end

report(prob::EstimationProblem) = report(stdout, prob)
function report(io::IO, prob::EstimationProblem{T}) where {T}
    n_obs, t_obs = size(prob.data)
    spec = Pair[
        "Structural model"     => string(nameof(typeof(prob.model))),
        "Observation model"    => string(nameof(typeof(prob.observation))),
        "Sample (n_obs × T)"   => "$(n_obs) × $(t_obs)",
        "Estimated parameters" => "$(length(prob.param_names)) ($(join(string.(prob.param_names), ", ")))",
        "Solver"               => string(nameof(typeof(prob.solver))),
        "Prior attached"       => _yesno(prob.priors !== nothing),
        "Prefilter"            => (prob.prefilter === nothing ? "none" : "configured"),
    ]
    _show_spec_table(io, "Structural Estimation Problem", spec)
    return nothing
end

# =============================================================================
# Split Files (table extraction, display, references, nowcasting)
# =============================================================================

include("summary_display.jl")
include("summary_refs.jl")
include("summary_nowcast.jl")
