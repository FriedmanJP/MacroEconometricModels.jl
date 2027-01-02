# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for Difference-in-Differences and Event Study LP methods.

Implements types for:
- TWFE DiD and Callaway-Sant'Anna (2021)
- Event Study LP (Jorda 2005 + panel FE)
- LP-DiD (Dube et al. 2025)
- Bacon decomposition (Goodman-Bacon 2021)
- Pre-trend testing and negative weight diagnostics
"""


# =============================================================================
# DIDResult — unified across all DiD estimators
# =============================================================================

"""
    DIDResult{T} <: AbstractFrequentistResult

Difference-in-Differences estimation result.

Stores event-study ATT coefficients, confidence intervals, and optionally
group-time ATTs for Callaway-Sant'Anna. All DiD methods return this type.

# Fields
- `att::Vector{T}` — ATT by event-time
- `se::Vector{T}` — standard errors
- `ci_lower::Vector{T}` — lower CI bounds
- `ci_upper::Vector{T}` — upper CI bounds
- `event_times::Vector{Int}` — event-time grid (e.g., [-3,-2,-1,0,1,...,H])
- `reference_period::Int` — omitted period (typically -1)
- `group_time_att::Union{Matrix{T}, Nothing}` — n_cohorts x n_periods (CS only)
- `cohorts::Union{Vector{Int}, Nothing}` — treatment cohort identifiers
- `overall_att::T` — single aggregate ATT
- `overall_se::T` — SE of aggregate ATT
- `n_obs::Int` — total observations
- `n_groups::Int` — number of panel units
- `n_treated::Int` — number of ever-treated units
- `n_control::Int` — number of never-treated units
- `method::Symbol` — :twfe or :callaway_santanna
- `outcome_var::String` — outcome variable name
- `treatment_var::String` — treatment variable name
- `control_group::Symbol` — :never_treated or :not_yet_treated
- `cluster::Symbol` — clustering level (:unit, :time, :twoway)
- `conf_level::T` — confidence level
- `att_vcov::Union{Matrix{T}, Nothing}` — full covariance of the `att` event-study
  vector (rows/cols aligned 1:1 with `att`/`event_times`), or `nothing` when the
  estimator does not (yet) supply a cross-horizon covariance. Consumed by the
  covariance-based overall-ATT SE and the joint pre-trend Wald test.
- `base_period::Symbol` — `:universal` (the reference period is a structural zero,
  masked as "(ref) —" and dropped from the pre-trend test) or `:varying`
  (Callaway-Sant'Anna only: the e=−1 cell is the estimable adjacent-period placebo
  ATT(g,g−1) vs base g−2 and is reported like any other event time)
- `omitted::Vector{Bool}` — collinearity-omitted event-time flags
- `depvar::String` — dependent variable name
- `band_type::Symbol` — confidence-band type (`:uniform` for simultaneous sup-`t`
  bands or `:pointwise` for marginal intervals)
- `crit_value::T` — stored critical value used to construct `[ci_lower, ci_upper]`
- `group_time_axis::Symbol` — column axis of `group_time_att` (`:calendar` when
  populated, `:none` when `group_time_att === nothing`)
- `all_times::Union{Vector{Int},Nothing}` — sorted calendar time grid matching
  columns `1:size(group_time_att, 2)` when `group_time_att !== nothing`, else `nothing`
- `group_time_se::Union{Matrix{T},Nothing}` — `n_cohorts x n_periods` standard-error
  matrix aligned with `group_time_att`, or `nothing`
- `cell_ng::Union{Matrix{T},Nothing}` — `n_cohorts x n_periods` treated cell-size
  weights aligned with `group_time_att`, or `nothing`
- `cell_infl::Union{Matrix{T},Nothing}` — `n_units x (n_cohorts * n_periods)` unit-level
  influence-function matrix ordered by `(g_idx - 1) * n_periods + t_idx`, or `nothing`
- `manifest::Union{ReproManifest,Nothing}` — reproducibility manifest (trailing)

# References
- Callaway, B. & Sant'Anna, P. H. C. (2021). *JoE* 225(2), 200-230.
- Goodman-Bacon, A. (2021). *JoE* 225(2), 254-277.
"""
struct DIDResult{T<:AbstractFloat} <: AbstractFrequentistResult
    att::Vector{T}
    se::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    event_times::Vector{Int}
    reference_period::Int
    group_time_att::Union{Matrix{T}, Nothing}
    cohorts::Union{Vector{Int}, Nothing}
    overall_att::T
    overall_se::T
    n_obs::Int
    n_groups::Int
    n_treated::Int
    n_control::Int
    method::Symbol
    outcome_var::String
    treatment_var::String
    control_group::Symbol
    cluster::Symbol
    conf_level::T
    att_vcov::Union{Matrix{T}, Nothing}
    base_period::Symbol
    omitted::Vector{Bool}
    depvar::String
    band_type::Symbol
    crit_value::T
    group_time_axis::Symbol
    all_times::Union{Vector{Int}, Nothing}
    group_time_se::Union{Matrix{T}, Nothing}
    cell_ng::Union{Matrix{T}, Nothing}
    cell_infl::Union{Matrix{T}, Nothing}
    manifest::Union{ReproManifest,Nothing}
end

function DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                      group_time_att, cohorts, overall_att, overall_se, n_obs,
                      n_groups, n_treated, n_control, method, outcome_var,
                      treatment_var, control_group, cluster, conf_level,
                      att_vcov, base_period;
                      omitted=fill(false, length(att)), depvar="y",
                      band_type=:pointwise,
                      crit_value=(isfinite(conf_level) && 0 < conf_level < 1 ?
                                  T(_conf_z(conf_level)) : T(NaN)),
                      group_time_axis=(group_time_att === nothing ? :none : :calendar),
                      all_times=nothing,
                      group_time_se=nothing,
                      cell_ng=nothing,
                      cell_infl=nothing,
                      manifest=nothing) where {T<:AbstractFloat}
    DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                 group_time_att, cohorts, overall_att, overall_se, n_obs,
                 n_groups, n_treated, n_control, method, outcome_var,
                 treatment_var, control_group, cluster, conf_level, att_vcov,
                 base_period, omitted, depvar,
                 band_type, T(crit_value), group_time_axis, all_times,
                 group_time_se, cell_ng, cell_infl, manifest)
end

function DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                      group_time_att, cohorts, overall_att, overall_se, n_obs,
                      n_groups, n_treated, n_control, method, outcome_var,
                      treatment_var, control_group, cluster, conf_level,
                      att_vcov, base_period, omitted, depvar,
                      manifest) where {T<:AbstractFloat}
    cv = (isfinite(conf_level) && 0 < conf_level < 1) ? T(_conf_z(conf_level)) : T(NaN)
    gt_axis = group_time_att === nothing ? :none : :calendar
    DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                 group_time_att, cohorts, overall_att, overall_se, n_obs,
                 n_groups, n_treated, n_control, method, outcome_var,
                 treatment_var, control_group, cluster, conf_level, att_vcov,
                 base_period, omitted, depvar,
                 :pointwise, cv, gt_axis, nothing, nothing, nothing, nothing,
                 manifest)
end

function DIDResult(att::AbstractVector{T}, se, ci_lower, ci_upper, event_times, reference_period,
                   group_time_att, cohorts, overall_att, overall_se, n_obs,
                   n_groups, n_treated, n_control, method, outcome_var,
                   treatment_var, control_group, cluster, conf_level,
                   att_vcov, base_period, omitted, depvar,
                   manifest) where {T<:AbstractFloat}
    DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                 group_time_att, cohorts, overall_att, overall_se, n_obs,
                 n_groups, n_treated, n_control, method, outcome_var,
                 treatment_var, control_group, cluster, conf_level, att_vcov,
                 base_period, omitted, depvar, manifest)
end

function DIDResult(att::AbstractVector{T}, se, ci_lower, ci_upper, event_times, reference_period,
                   group_time_att, cohorts, overall_att, overall_se, n_obs,
                   n_groups, n_treated, n_control, method, outcome_var,
                   treatment_var, control_group, cluster, conf_level,
                   att_vcov, base_period, omitted, depvar,
                   band_type, crit_value, group_time_axis, all_times,
                   group_time_se, cell_ng, cell_infl,
                   manifest) where {T<:AbstractFloat}
    DIDResult{T}(att, se, ci_lower, ci_upper, event_times, reference_period,
                 group_time_att, cohorts, overall_att, overall_se, n_obs,
                 n_groups, n_treated, n_control, method, outcome_var,
                 treatment_var, control_group, cluster, conf_level, att_vcov,
                 base_period, omitted, depvar,
                 band_type, crit_value, group_time_axis, all_times,
                 group_time_se, cell_ng, cell_infl, manifest)
end

function _did_confint_rescale(est::Vector{T}, se::Vector{T}, ci_lo::Vector{T},
                              ci_hi::Vector{T}, stored_level::T,
                              level::Union{Nothing,Real}) where {T}
    level === nothing && return hcat(ci_lo, ci_hi)
    lv = _validate_conf_level(level)
    isapprox(lv, Float64(stored_level); atol=1e-12) && return hcat(ci_lo, ci_hi)
    # Check whether analytic normal rescaling is valid for all finite estimates
    for i in eachindex(est)
        if isfinite(est[i]) && !isfinite(se[i])
            throw(ArgumentError(
                "cannot rescale DiD confidence intervals analytically to level=$level " *
                "because standard error at index $i is non-finite"))
        end
    end
    z = T(_conf_z(lv))
    return hcat(est .- z .* se, est .+ z .* se)
end

function _did_uniform_confint_rescale(est::Vector{T}, se::Vector{T},
                                      ci_lo::Vector{T}, ci_hi::Vector{T},
                                      V::Union{Matrix{T},Nothing},
                                      band_type::Symbol, crit_value::T,
                                      stored_level::T,
                                      level::Union{Nothing,Real}) where {T}
    level === nothing && return hcat(ci_lo, ci_hi)
    lv = _validate_conf_level(level)
    isapprox(lv, Float64(stored_level); atol=1e-12) && return hcat(ci_lo, ci_hi)
    for i in eachindex(est)
        if isfinite(est[i]) && !isfinite(se[i])
            throw(ArgumentError(
                "cannot rescale DiD confidence intervals analytically to level=$level " *
                "because standard error at index $i is non-finite"))
        end
    end
    z_lv = T(_conf_z(lv))
    if band_type === :pointwise
        return hcat(est .- z_lv .* se, est .+ z_lv .* se)
    end
    active = findall(i -> isfinite(est[i]) && isfinite(se[i]) && se[i] > zero(T),
                     eachindex(est))
    if band_type === :uniform && V !== nothing && length(active) >= 2
        n_act = length(active)
        V_act = Matrix{T}(V[active, active])
        inv_d = T[one(T) / se[i] for i in active]
        C = Matrix{T}(undef, n_act, n_act)
        @inbounds for j in 1:n_act, i in 1:n_act
            C[i, j] = V_act[i, j] * inv_d[i] * inv_d[j]
        end
        C = T(0.5) .* (C .+ C')
        F = eigen(Symmetric(C))
        L_sqrt = F.vectors * Diagonal(sqrt.(max.(F.values, zero(T))))
        rng = Xoshiro(0x4353_4449_445F_4349)
        n_sim = 5000
        sup_t = Vector{T}(undef, n_sim)
        z_raw = Vector{T}(undef, n_act)
        z_cor = Vector{T}(undef, n_act)
        for b in 1:n_sim
            randn!(rng, z_raw)
            mul!(z_cor, L_sqrt, z_raw)
            mval = zero(T)
            @inbounds for j in 1:n_act
                a = abs(z_cor[j])
                a > mval && (mval = a)
            end
            sup_t[b] = mval
        end
        c_sim_lv = T(quantile(sup_t, Float64(lv)))
        c_sim_st = T(quantile(sup_t, Float64(stored_level)))
        c_stored = (isfinite(crit_value) && crit_value > zero(T)) ? crit_value : begin
            c_ratios = T[(ci_hi[i] - ci_lo[i]) / (T(2) * se[i]) for i in active]
            median(c_ratios)
        end
        anchor = (isfinite(c_stored) && c_stored > zero(T) && c_sim_st > zero(T)) ?
                 (c_stored / c_sim_st) : one(T)
        c_unif = max(c_sim_lv * anchor, z_lv)
        return hcat(est .- c_unif .* se, est .+ c_unif .* se)
    end
    return hcat(est .- z_lv .* se, est .+ z_lv .* se)
end

_did_cs_confint_rescale(r::DIDResult{T}, level::Union{Nothing,Real}) where {T} =
    _did_uniform_confint_rescale(r.att, r.se, r.ci_lower, r.ci_upper, r.att_vcov,
                                 r.band_type, r.crit_value, r.conf_level, level)

# StatsAPI interface
StatsAPI.nobs(r::DIDResult) = r.n_obs
StatsAPI.coef(r::DIDResult) = r.att
StatsAPI.stderror(r::DIDResult) = r.se
StatsAPI.confint(r::DIDResult; level::Union{Nothing,Real}=nothing) =
    _did_cs_confint_rescale(r, level)
StatsAPI.vcov(r::DIDResult) = r.att_vcov

# =============================================================================
# DIDAggResult — Callaway & Sant'Anna (2021) Table 1 Aggregations
# =============================================================================

"""
    DIDAggResult{T<:AbstractFloat} <: AbstractFrequentistResult

Aggregated treatment-effect result produced by [`aggte`](@ref) from a
[`DIDResult`](@ref) carrying cell-level group-time ATTs and influence functions.

# Fields
- `type::Symbol` — aggregation scheme (`:simple`, `:group`, `:calendar`, or `:dynamic`)
- `overall_att::T` — scalar summary ATT for the chosen aggregation
- `overall_se::T` — standard error of `overall_att`
- `overall_ci_lower::T` — pointwise lower confidence bound for `overall_att`
- `overall_ci_upper::T` — pointwise upper confidence bound for `overall_att`
- `att::Vector{T}` — component ATT estimates (length 1 for `:simple`)
- `se::Vector{T}` — standard errors of `att`
- `ci_lower::Vector{T}` — lower confidence bounds for `att`
- `ci_upper::Vector{T}` — upper confidence bounds for `att`
- `coords::Vector{Int}` — component coordinates (`[0]` for `:simple`, cohorts `g` for
  `:group`, calendar periods `t` for `:calendar`, event times `e` for `:dynamic`)
- `vcov_mat::Matrix{T}` — full covariance matrix of `att`
- `band_type::Symbol` — `:uniform` (simultaneous sup-`t`) or `:pointwise`
- `crit_value::T` — critical value used to form `[ci_lower, ci_upper]`
- `conf_level::T` — confidence level
- `n_obs::Int` — total panel observations from the parent `DIDResult`
- `n_groups::Int` — number of panel units from the parent `DIDResult`
- `method::Symbol` — estimation method from the parent `DIDResult`
- `outcome_var::String` — outcome variable name
- `treatment_var::String` — treatment variable name
- `manifest::Union{ReproManifest,Nothing}` — reproducibility manifest (trailing)

# References
- Callaway, B. & Sant'Anna, P. H. C. (2021). *JoE* 225(2), 200-230.
- Mammen, E. (1993). *Annals of Statistics* 21(1), 255-285.
"""
struct DIDAggResult{T<:AbstractFloat} <: AbstractFrequentistResult
    type::Symbol
    overall_att::T
    overall_se::T
    overall_ci_lower::T
    overall_ci_upper::T
    att::Vector{T}
    se::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    coords::Vector{Int}
    vcov_mat::Matrix{T}
    band_type::Symbol
    crit_value::T
    conf_level::T
    n_obs::Int
    n_groups::Int
    method::Symbol
    outcome_var::String
    treatment_var::String
    manifest::Union{ReproManifest,Nothing}
end

StatsAPI.nobs(r::DIDAggResult) = r.n_obs
StatsAPI.coef(r::DIDAggResult) = r.att
StatsAPI.stderror(r::DIDAggResult) = r.se
StatsAPI.vcov(r::DIDAggResult) = r.vcov_mat
StatsAPI.confint(r::DIDAggResult; level::Union{Nothing,Real}=nothing) =
    _did_uniform_confint_rescale(r.att, r.se, r.ci_lower, r.ci_upper, r.vcov_mat,
                                 r.band_type, r.crit_value, r.conf_level, level)
StatsAPI.coefnames(r::DIDAggResult) =
    r.type === :simple ? String["ATT"] :
    r.type === :group ? String["g=$c" for c in r.coords] :
    r.type === :calendar ? String["t=$c" for c in r.coords] :
    String["e=$c" for c in r.coords]
StatsAPI.islinear(::DIDAggResult) = true
default_ci_level(::Type{<:DIDAggResult}) = DEFAULT_CI_MICRO
default_ci_level(r::DIDAggResult) = Float64(r.conf_level)

# =============================================================================
# EventStudyLP — LP-based event study with panel FE
# =============================================================================

"""
    EventStudyLP{T<:AbstractFloat}

Event Study Local Projection result with panel fixed effects.

Stores dynamic treatment effect coefficients at each event-time horizon,
along with per-horizon regression details for diagnostics.

# Fields
- `coefficients::Vector{T}` — beta_h for h = -leads, ..., 0, ..., H
- `se::Vector{T}` — standard errors
- `ci_lower::Vector{T}` — lower CI bounds
- `ci_upper::Vector{T}` — upper CI bounds
- `event_times::Vector{Int}` — event-time grid
- `reference_period::Int` — omitted period (typically -1)
- `B::Vector{Matrix{T}}` — full coefficient matrices per horizon
- `residuals_per_h::Vector{Matrix{T}}` — residuals per horizon
- `vcov::Vector{Matrix{T}}` — VCV matrices per horizon
- `T_eff::Vector{Int}` — effective obs per horizon
- `outcome_var::String` — outcome variable name
- `treatment_var::String` — treatment variable name
- `n_obs::Int` — total observations
- `n_groups::Int` — number of panel units
- `lags::Int` — number of control lags
- `leads::Int` — number of pre-treatment leads
- `horizon::Int` — post-treatment horizon H
- `clean_controls::Bool` — LP-DiD flag (true = only not-yet-treated controls)
- `cluster::Symbol` — clustering level
- `conf_level::T` — confidence level
- `data::PanelData{T}` — original data. Embedded on disk (not dropped); rely
  on `compress=` (DSER-14) for large event-study objects.

# References
- Jorda, O. (2005). *AER* 95(1), 161-182.
- Dube, A. et al. (2025). *JAE*.
"""
struct EventStudyLP{T<:AbstractFloat} <: AbstractFrequentistResult
    coefficients::Vector{T}
    se::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    event_times::Vector{Int}
    reference_period::Int
    B::Vector{Matrix{T}}
    residuals_per_h::Vector{Matrix{T}}
    vcov::Vector{Matrix{T}}
    T_eff::Vector{Int}
    outcome_var::String
    treatment_var::String
    n_obs::Int
    n_groups::Int
    lags::Int
    leads::Int
    horizon::Int
    clean_controls::Bool
    cluster::Symbol
    conf_level::T
    data::PanelData{T}
end

# StatsAPI interface
StatsAPI.nobs(r::EventStudyLP) = r.n_obs
StatsAPI.coef(r::EventStudyLP) = r.coefficients
StatsAPI.stderror(r::EventStudyLP) = r.se
StatsAPI.confint(r::EventStudyLP; level::Union{Nothing,Real}=nothing) =
    _did_confint_rescale(r.coefficients, r.se, r.ci_lower, r.ci_upper, r.conf_level, level)

# =============================================================================
# LPDiDResult — LP-DiD with full Dube et al. (2025) specification
# =============================================================================

"""
    LPDiDResult{T<:AbstractFloat}

LP-DiD estimation result with full Dube, Girardi, Jordà & Taylor (2025) specification.

# Fields
## Event Study
- `coefficients::Vector{T}` — treatment effects β_h at each event-time
- `se::Vector{T}` — standard errors
- `ci_lower::Vector{T}` — lower CI bounds
- `ci_upper::Vector{T}` — upper CI bounds
- `event_times::Vector{Int}` — event-time grid
- `reference_period::Int` — omitted period (typically -1)
- `nobs_per_horizon::Vector{Int}` — effective observations per horizon

## Pooled Estimates
- `pooled_post` — NamedTuple (coef, se, ci_lower, ci_upper, nobs) or nothing
- `pooled_pre` — NamedTuple (coef, se, ci_lower, ci_upper, nobs) or nothing

## Regression Details
- `vcov::Vector{Matrix{T}}` — VCV matrices per horizon

## Metadata
- `outcome_var::String` — outcome variable name
- `treatment_var::String` — treatment variable name
- `T_obs::Int` — total observations in panel
- `n_groups::Int` — number of panel units
- `specification::Symbol` — :absorbing, :nonabsorbing, or :oneoff
- `pmd::Union{Nothing,Symbol,Int}` — PMD specification
- `reweight::Bool` — whether IPW reweighting was used
- `nocomp::Bool` — whether composition changes were ruled out
- `ylags::Int` — number of outcome lags as controls
- `dylags::Int` — number of ΔY lags as controls
- `pre_window::Int` — pre-treatment event window
- `post_window::Int` — post-treatment event window
- `cluster::Symbol` — clustering level
- `conf_level::T` — confidence level
- `data::PanelData{T}` — original panel data. Kept on disk so `plot_result`
  can rebuild the event-study path; rely on `compress=` (DSER-14) for large
  LP-DiD objects.

# References
- Dube, A., Girardi, D., Jordà, Ò. & Taylor, A.M. (2025). *JAE*.
- Acemoglu, D. et al. (2019). *JPE* 127(1), 47-100.
"""
struct LPDiDResult{T<:AbstractFloat} <: AbstractFrequentistResult
    coefficients::Vector{T}
    se::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    event_times::Vector{Int}
    reference_period::Int
    nobs_per_horizon::Vector{Int}
    pooled_post::Union{Nothing, @NamedTuple{coef::T, se::T, ci_lower::T, ci_upper::T, nobs::Int}}
    pooled_pre::Union{Nothing, @NamedTuple{coef::T, se::T, ci_lower::T, ci_upper::T, nobs::Int}}
    vcov::Vector{Matrix{T}}
    outcome_var::String
    treatment_var::String
    T_obs::Int
    n_groups::Int
    specification::Symbol
    pmd::Union{Nothing,Symbol,Int}
    reweight::Bool
    nocomp::Bool
    ylags::Int
    dylags::Int
    pre_window::Int
    post_window::Int
    cluster::Symbol
    conf_level::T
    data::PanelData{T}
end

StatsAPI.nobs(r::LPDiDResult) = r.T_obs
StatsAPI.coef(r::LPDiDResult) = r.coefficients
StatsAPI.stderror(r::LPDiDResult) = r.se
StatsAPI.confint(r::LPDiDResult; level::Union{Nothing,Real}=nothing) =
    _did_confint_rescale(r.coefficients, r.se, r.ci_lower, r.ci_upper, r.conf_level, level)

# =============================================================================
# BaconDecomposition
# =============================================================================

"""
    BaconDecomposition{T<:AbstractFloat}

Goodman-Bacon (2021) decomposition of the TWFE DiD estimator.

Decomposes the TWFE estimate into a weighted average of all possible 2x2 DiD
comparisons. Weights reflect sample size and variance of treatment.

# Fields
- `estimates::Vector{T}` — 2x2 DiD estimates
- `weights::Vector{T}` — corresponding weights (sum to 1)
- `comparison_type::Vector{Symbol}` — :earlier_vs_later, :later_vs_earlier, :treated_vs_untreated
- `cohort_i::Vector{Int}` — first cohort in each 2x2
- `cohort_j::Vector{Int}` — second cohort (or 0 for never-treated)
- `overall_att::T` — weighted average = TWFE estimate

# References
- Goodman-Bacon, A. (2021). *JoE* 225(2), 254-277.
"""
struct BaconDecomposition{T<:AbstractFloat}
    estimates::Vector{T}
    weights::Vector{T}
    comparison_type::Vector{Symbol}
    cohort_i::Vector{Int}
    cohort_j::Vector{Int}
    overall_att::T
end

# =============================================================================
# Diagnostic result types
# =============================================================================

"""
    PretrendTestResult{T<:AbstractFloat}

Joint F-test result for parallel trends assumption.

Tests H0: all pre-treatment event-time coefficients are jointly zero.
A rejection suggests violation of parallel trends.

# Fields
- `statistic::T` — F-statistic (or Wald chi-squared)
- `pvalue::T` — p-value
- `df::Int` — degrees of freedom (number of pre-treatment periods)
- `pre_coefficients::Vector{T}` — pre-treatment coefficients
- `pre_se::Vector{T}` — SEs of pre-treatment coefficients
- `test_type::Symbol` — :f_test or :wald
"""
struct PretrendTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    pre_coefficients::Vector{T}
    pre_se::Vector{T}
    test_type::Symbol
end
StatsAPI.pvalue(r::PretrendTestResult) = r.pvalue

"""
    NegativeWeightResult{T<:AbstractFloat}

de Chaisemartin & D'Haultfoeuille (2020) negative weight diagnostic.

Checks whether the TWFE estimator places negative weights on some
group-time ATTs, which can cause sign reversal of the overall estimate.

# Fields
- `has_negative_weights::Bool` — true if any weights are negative
- `n_negative::Int` — count of negative weights
- `total_negative_weight::T` — sum of negative weights
- `weights::Vector{T}` — all weights
- `cohort_time_pairs::Vector{Tuple{Int,Int}}` — (cohort, time) for each weight
"""
struct NegativeWeightResult{T<:AbstractFloat}
    has_negative_weights::Bool
    n_negative::Int
    total_negative_weight::T
    weights::Vector{T}
    cohort_time_pairs::Vector{Tuple{Int,Int}}
end

# =============================================================================
# HonestDiD Sensitivity Analysis
# =============================================================================

"""
    HonestDiDResult{T<:AbstractFloat}

Rambachan & Roth (2023) honest DiD sensitivity analysis result.

Robust confidence sets for post-treatment effects under bounded violations of
parallel trends. Two restriction sets are supported: relative magnitudes
`Delta^RM(Mbar)` (post-period trend violations no larger than `Mbar` times the
largest observed pre-period violation; `Mbar` dimensionless) and second
differences `Delta^SD(M)` (slope changes bounded by `M` in outcome units),
the latter via the Armstrong-Kolesár fixed-length CI.

# Fields
- `Mbar::T` — relative-magnitudes bound (active when `restriction == :rm`)
- `robust_ci_lower::Vector{T}` — robust CI lower bounds per post-period
- `robust_ci_upper::Vector{T}` — robust CI upper bounds per post-period
- `original_ci_lower::Vector{T}` — conventional CIs for comparison
- `original_ci_upper::Vector{T}`
- `breakdown_value::T` — smallest bound (Mbar or M) making the result insignificant
- `post_event_times::Vector{Int}` — post-treatment event-time grid
- `post_att::Vector{T}` — post-treatment point estimates
- `conf_level::T`
- `restriction::Symbol` — `:rm` (relative magnitudes) or `:sd` (second differences)
- `M::T` — smoothness bound (active when `restriction == :sd`)
- `method::Symbol` — `:flci` (Δ^SD) or `:arp_hybrid` (Δ^RM ARP hybrid C-LF)

# References
- Rambachan, A. & Roth, J. (2023). *RES* 90(5), 2555-2591.
- Armstrong, T. & Kolesár, M. (2018). *Econometrica* 86(2), 655-683.
"""
struct HonestDiDResult{T<:AbstractFloat}
    Mbar::T
    robust_ci_lower::Vector{T}
    robust_ci_upper::Vector{T}
    original_ci_lower::Vector{T}
    original_ci_upper::Vector{T}
    breakdown_value::T
    post_event_times::Vector{Int}
    post_att::Vector{T}
    conf_level::T
    restriction::Symbol
    M::T
    method::Symbol
end

# =============================================================================
# Display
# =============================================================================

function _did_cluster_label(cluster::Symbol)
    cluster == :twoway ? "Two-way (unit + time)" :
    cluster == :unit ? "Unit-clustered" :
    cluster == :time ? "Time-clustered" : _label(cluster)
end

function Base.show(io::IO, r::DIDResult{T}; conf_level::Real=r.conf_level) where {T}
    lv = _validate_conf_level(conf_level)
    method_str = r.method == :twfe ? "Two-Way Fixed Effects" :
                 r.method == :callaway_santanna ? "Callaway-Sant'Anna (2021)" :
                 r.method == :sun_abraham ? "Sun-Abraham (2021)" :
                 r.method == :bjs ? "Borusyak-Jaravel-Spiess (2024)" :
                 r.method == :did_multiplegt ? "de Chaisemartin-D'Haultfoeuille (2020)" :
                 string(r.method)
    ctrl_str = r.control_group == :never_treated ? "Never treated" :
               r.control_group == :not_yet_treated ? "Not yet treated" :
               _label(r.control_group)
    base_str = r.base_period == :varying ? "Varying (adjacent)" :
               "Universal (e=$(r.reference_period))"
    band_str = r.band_type === :uniform ?
               "Simultaneous (sup-t, crit = $(_fmt(r.crit_value; digits=4)))" :
               "Pointwise (z = $(_fmt(r.crit_value; digits=4)))"

    left = Pair{String,Any}[
        "Dependent variable" => r.depvar,
        "Estimator"          => method_str,
        "Outcome"            => r.outcome_var,
        "Treatment"          => r.treatment_var,
        "Control group"      => ctrl_str,
        "Cov. type"          => _did_cluster_label(r.cluster),
        "Base period"        => base_str,
        "Band type"          => band_str,
    ]
    right = Pair{String,Any}[
        "Number of obs"     => r.n_obs,
        "Number of groups"  => r.n_groups,
        "Treated units"     => r.n_treated,
        "Control units"     => r.n_control,
        "Cohorts"           => (r.cohorts !== nothing ? length(r.cohorts) : "—"),
        "Overall ATT"       => _fmt(r.overall_att),
        "Cross-horizon VCV" => _yesno(r.att_vcov !== nothing),
    ]

    _estimation_header(io, "Difference-in-Differences — $method_str", left, right)

    # Event-study coefficient table. Under :varying the e=−1 row is an estimated
    # adjacent-period placebo, not a normalization, so it is printed (#548).
    evt_names = ["e=" * string(e) for e in r.event_times]
    ref_rows = r.base_period == :varying ? Int[] :
               findall(==(r.reference_period), r.event_times)
    use_simult_ci = (r.band_type === :uniform) &&
                    length(r.ci_lower) == length(r.att) &&
                    length(r.ci_upper) == length(r.att) &&
                    (isapprox(lv, Float64(r.conf_level); atol=1e-12) ||
                     (r.att_vcov !== nothing &&
                      count(i -> isfinite(r.att[i]) && isfinite(r.se[i]) && r.se[i] > zero(T),
                            eachindex(r.att)) >= 2))
    ci_disp = use_simult_ci ? _did_cs_confint_rescale(r, lv) : nothing
    _coef_table(io, "Event-Study Coefficients", evt_names,
                T.(r.att), T.(r.se); dist=:z, level=lv, ref_rows=ref_rows,
                omitted_rows=isempty(r.omitted) ? nothing : findall(r.omitted),
                ci_lower=ci_disp !== nothing ? T.(ci_disp[:, 1]) : nothing,
                ci_upper=ci_disp !== nothing ? T.(ci_disp[:, 2]) : nothing)
    if use_simult_ci
        _show_note(io, "Note: Event-study CIs are simultaneous uniform confidence bands (Callaway & Sant'Anna 2021 multiplier bootstrap).")
    end

    # Overall ATT
    println(io)
    has_ov_se = r.overall_se > 0 && isfinite(r.overall_se)
    z_ov = has_ov_se ? r.overall_att / r.overall_se : T(NaN)
    p_ov = isnan(z_ov) ? T(NaN) : 2 * (1 - cdf(Normal(), abs(z_ov)))
    z_crit = T(_conf_z(lv))
    ov_lo = has_ov_se ? r.overall_att - z_crit * r.overall_se : T(NaN)
    ov_hi = has_ov_se ? r.overall_att + z_crit * r.overall_se : T(NaN)
    pct = _ci_pct(lv)
    overall = Any[
        "Overall ATT"  _fmt(r.overall_att);
        "SE"           _fmt(r.overall_se);
        "z"            _fmt(z_ov);
        "P>|z|"        _format_pvalue(p_ov);
        "$(pct)% CI"   (has_ov_se ? "[$(_fmt(ov_lo)), $(_fmt(ov_hi))]" : "—");
    ]
    _pretty_table(io, overall;
        title = "Aggregate Treatment Effect",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _sig_legend(io)
    _manifest_footer(io, r.manifest)
end

function Base.show(io::IO, r::DIDAggResult{T}; conf_level::Real=r.conf_level) where {T}
    lv = _validate_conf_level(conf_level)
    type_str = r.type === :simple ? "Simple (overall post-ATT)" :
               r.type === :group ? "Group / Cohort" :
               r.type === :calendar ? "Calendar time" :
               r.type === :dynamic ? "Dynamic (event study)" :
               string(r.type)
    band_str = r.band_type === :uniform ?
               "Simultaneous (sup-t, crit = $(_fmt(r.crit_value; digits=4)))" :
               "Pointwise (z = $(_fmt(r.crit_value; digits=4)))"
    left = Pair{String,Any}[
        "Dependent variable" => r.outcome_var,
        "Aggregation"        => type_str,
        "Outcome"            => r.outcome_var,
        "Treatment"          => r.treatment_var,
        "Band type"          => band_str,
    ]
    right = Pair{String,Any}[
        "Number of obs"    => r.n_obs,
        "Number of groups" => r.n_groups,
        "Components"       => length(r.att),
        "Overall ATT"      => _fmt(r.overall_att),
    ]
    _estimation_header(io, "DiD Aggregation (aggte) — $type_str", left, right)

    use_simult_ci = (r.band_type === :uniform) &&
                    length(r.ci_lower) == length(r.att) &&
                    length(r.ci_upper) == length(r.att) &&
                    (isapprox(lv, Float64(r.conf_level); atol=1e-12) ||
                     count(i -> isfinite(r.att[i]) && isfinite(r.se[i]) && r.se[i] > zero(T),
                           eachindex(r.att)) >= 2)
    ci_disp = use_simult_ci ? confint(r; level=lv) : nothing
    ref_rows = r.type === :dynamic ?
        findall(i -> r.coords[i] < 0 && r.se[i] == zero(T) && r.att[i] == zero(T),
                eachindex(r.coords)) : Int[]
    _coef_table(io, "Aggregated ATT Estimates", StatsAPI.coefnames(r),
                T.(r.att), T.(r.se); dist=:z, level=lv, ref_rows=ref_rows,
                ci_lower=ci_disp !== nothing ? T.(ci_disp[:, 1]) : nothing,
                ci_upper=ci_disp !== nothing ? T.(ci_disp[:, 2]) : nothing)
    if use_simult_ci
        _show_note(io, "Note: Component CIs are simultaneous uniform confidence bands (Callaway & Sant'Anna 2021 multiplier bootstrap).")
    end

    if r.type !== :simple
        println(io)
        has_ov_se = isfinite(r.overall_se) && r.overall_se > zero(T)
        z_ov = has_ov_se ? r.overall_att / r.overall_se : T(NaN)
        p_ov = isnan(z_ov) ? T(NaN) : 2 * (1 - cdf(Normal(), abs(z_ov)))
        z_crit = T(_conf_z(lv))
        ov_lo = has_ov_se ? r.overall_att - z_crit * r.overall_se : T(NaN)
        ov_hi = has_ov_se ? r.overall_att + z_crit * r.overall_se : T(NaN)
        pct = _ci_pct(lv)
        overall = Any[
            "Overall ATT"  _fmt(r.overall_att);
            "SE"           _fmt(r.overall_se);
            "z"            _fmt(z_ov);
            "P>|z|"        _format_pvalue(p_ov);
            "$(pct)% CI"   (has_ov_se ? "[$(_fmt(ov_lo)), $(_fmt(ov_hi))]" : "—");
        ]
        _pretty_table(io, overall;
            title = "Overall Summary ATT",
            column_labels = ["", ""],
            alignment = [:l, :r],
        )
    end
    _sig_legend(io)
    _manifest_footer(io, r.manifest)
end

function Base.show(io::IO, r::EventStudyLP{T}; conf_level::Real=r.conf_level) where {T}
    lv = _validate_conf_level(conf_level)
    lp_str = "Event Study LP"

    left = Pair{String,Any}[
        "Dependent variable" => r.outcome_var,
        "Estimator"          => lp_str,
        "Treatment"          => r.treatment_var,
        "Cov. type"          => _did_cluster_label(r.cluster),
        "Clean controls"     => _yesno(r.clean_controls),
    ]
    right = Pair{String,Any}[
        "Number of obs"    => r.n_obs,
        "Number of groups" => r.n_groups,
        "Leads / Lags"     => "$(r.leads) / $(r.lags)",
        "Horizon"          => r.horizon,
    ]

    _estimation_header(io, "$lp_str Estimation", left, right)

    evt_names = ["h=" * string(e) for e in r.event_times]
    _coef_table(io, "Dynamic Treatment Effects", evt_names,
                T.(r.coefficients), T.(r.se); dist=:z, level=lv,
                ref_rows=findall(==(r.reference_period), r.event_times))
    _sig_legend(io)
end

function Base.show(io::IO, r::LPDiDResult{T}; conf_level::Real=r.conf_level) where {T}
    lv = _validate_conf_level(conf_level)
    spec_str = r.specification == :absorbing ? "Absorbing" :
               r.specification == :nonabsorbing ? "Non-absorbing" :
               r.specification == :oneoff ? "One-off" : string(r.specification)
    pmd_str = r.pmd === nothing ? "Standard (long diff)" :
              r.pmd == :max ? "PMD (all pre-treatment)" :
              "PMD (MA k=$(r.pmd))"

    left = Pair{String,Any}[
        "Dependent variable" => r.outcome_var,
        "Estimator"          => "LP-DiD (Dube et al. 2025)",
        "Treatment"          => r.treatment_var,
        "Specification"      => spec_str,
        "LHS"                => pmd_str,
        "Cov. type"          => _did_cluster_label(r.cluster),
        "Reweighted (IPW)"   => _yesno(r.reweight),
    ]
    right = Pair{String,Any}[
        "Number of obs"         => r.T_obs,
        "Number of groups"      => r.n_groups,
        "Y lags / ΔY lags"      => "$(r.ylags) / $(r.dylags)",
        "Pre / Post window"     => "$(r.pre_window) / $(r.post_window)",
        "No composition change" => _yesno(r.nocomp),
    ]

    _estimation_header(io, "LP-DiD Estimation — Dube, Girardi, Jorda & Taylor (2025)", left, right)

    evt_names = ["h=" * string(e) for e in r.event_times]
    _coef_table(io, "Dynamic Treatment Effects", evt_names,
                T.(r.coefficients), T.(r.se); dist=:z, level=lv,
                ref_rows=findall(==(r.reference_period), r.event_times))

    if r.pooled_post !== nothing || r.pooled_pre !== nothing
        println(io)
        pooled_names = String[]
        pooled_coefs = T[]
        pooled_ses = T[]
        if r.pooled_pre !== nothing
            push!(pooled_names, "Pre-pooled")
            push!(pooled_coefs, r.pooled_pre.coef)
            push!(pooled_ses, r.pooled_pre.se)
        end
        if r.pooled_post !== nothing
            push!(pooled_names, "Post-pooled")
            push!(pooled_coefs, r.pooled_post.coef)
            push!(pooled_ses, r.pooled_post.se)
        end
        _coef_table(io, "Pooled Estimates", pooled_names,
                    pooled_coefs, pooled_ses; dist=:z, level=lv)
    end
    _sig_legend(io)
end

function Base.show(io::IO, r::BaconDecomposition{T}) where {T}
    n = length(r.estimates)
    data = Matrix{Any}(undef, n, 4)
    for i in 1:n
        type_str = r.comparison_type[i] == :treated_vs_untreated ? "Treated vs Untreated" :
                   r.comparison_type[i] == :earlier_vs_later ? "Earlier vs Later" :
                   r.comparison_type[i] == :later_vs_earlier ? "Later vs Earlier" :
                   string(r.comparison_type[i])
        data[i, 1] = type_str
        data[i, 2] = "$(r.cohort_i[i]) vs $(r.cohort_j[i])"
        data[i, 3] = _fmt(r.estimates[i])
        data[i, 4] = _fmt(r.weights[i])
    end
    _pretty_table(io, data;
        title = "Goodman-Bacon Decomposition (Overall ATT = $(_fmt(r.overall_att)))",
        column_labels = ["Type", "Comparison", "Estimate", "Weight"],
        alignment = [:l, :l, :r, :r],
    )
end

function Base.show(io::IO, r::PretrendTestResult{T}) where {T}
    is_f = r.test_type == :f_test
    dist_lbl = r.df > 0 ? (is_f ? "F (df₁=$(r.df))" : "χ²($(r.df))") : "—"
    _hypothesis_test_table(io, "Pre-Trend Test";
        h0 = "All pre-treatment event-time coefficients are jointly zero",
        h1 = "Pre-treatment violation of parallel trends",
        spec_rows = Pair{String,Any}[
            "Test type" => (is_f ? "Joint F-test" : "Joint Wald test"),
            "Pre-periods" => length(r.pre_coefficients),
        ],
        statistic = r.statistic,
        stat_label = (is_f ? "F statistic" : "Wald χ² statistic"),
        dist_label = dist_lbl,
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => r.df,
        ],
        reject_direction = :greater,
    )
end

function Base.show(io::IO, r::NegativeWeightResult{T}) where {T}
    status = r.has_negative_weights ? "NEGATIVE WEIGHTS DETECTED" : "No negative weights"
    data = Any[
        "Status"               status;
        "Negative weights"     r.n_negative;
        "Total negative wt"    _fmt(r.total_negative_weight);
        "Total weights"        length(r.weights);
    ]
    _pretty_table(io, data;
        title = "Negative Weight Diagnostic (de Chaisemartin-D'Haultfoeuille 2020)",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::HonestDiDResult{T}) where {T}
    n = length(r.post_event_times)
    data = Matrix{Any}(undef, n, 5)
    for i in 1:n
        data[i, 1] = "e=$(r.post_event_times[i])"
        data[i, 2] = _fmt(r.post_att[i])
        data[i, 3] = "[$(_fmt(r.original_ci_lower[i])), $(_fmt(r.original_ci_upper[i]))]"
        data[i, 4] = "[$(_fmt(r.robust_ci_lower[i])), $(_fmt(r.robust_ci_upper[i]))]"
        data[i, 5] = (r.robust_ci_lower[i] > 0 || r.robust_ci_upper[i] < 0) ? "***" : ""
    end
    restr_str = r.restriction == :sd ?
        "Δ^SD, M = $(_fmt(r.M))" : "Δ^RM, M̄ = $(_fmt(r.Mbar))"
    _pretty_table(io, data;
        title = "Honest DiD Sensitivity Analysis ($restr_str)",
        column_labels = ["Period", "ATT", "Original CI", "Robust CI", "Sig"],
        alignment = [:l, :r, :r, :r, :c],
    )
    println(io)
    bound_label = r.restriction == :sd ? "M (Δ^SD)" : "M̄ (Δ^RM)"
    bound_value = r.restriction == :sd ? r.M : r.Mbar
    method_lbl = r.method == :flci ? "FLCI (Armstrong-Kolesár)" :
                 r.method == :arp_hybrid ? "ARP hybrid (C-LF)" :
                 string(r.method)
    summary_data = Any[
        bound_label         _fmt(bound_value);
        "Method"            method_lbl;
        "Breakdown value"   _fmt(r.breakdown_value);
        "Conf. level"       _fmt(r.conf_level);
    ]
    _pretty_table(io, summary_data;
        title = "Sensitivity Summary",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_note(io, "Sig: *** = robust CI excludes 0.")  # legend for the (already-populated) Sig column (S9/T170)
end
