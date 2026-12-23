# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Shared concrete type definitions for v2.2.x data preprocessing (#1119) and
missing-data diagnostics, single/multiple imputation, and Rubin pooling (#1125).
Included early in `src/data/includes.jl` so serialization, reporting, StatsAPI,
and plotting modules can dispatch on these concrete types cleanly.
"""

# =============================================================================
# 1. DataTransform (#1119)
# =============================================================================

"""
    DataTransform{T<:AbstractFloat}

Serializable, composable reversible transformation pipeline recording per-column
transformation stages (`:tcode`, `:detrend`, `:scale`, `:rebase`) across
[`TimeSeriesData`](@ref), [`PanelData`](@ref), and [`CrossSectionData`](@ref).
Supports both level reconstruction (`kind=:levels`) and shock-response Jacobian
rescaling (`kind=:irf`) via [`invert_transform`](@ref).

# Fields
- `varnames::Vector{String}`: ordered variable names of the transformed container (`n_vars`).
- `container_kind::Symbol`: source container tag (`:timeseries`, `:panel`, or `:cross_section`).
- `stage_kinds::Vector{Symbol}`: ordered transformation stage tags (`:tcode`, `:detrend`, `:scale`, `:rebase`).
- `stage_methods::Vector{Symbol}`: per-stage method identifiers (`:tcode`, `:polynomial`, `:zscore`, `:demean`, `:minmax`, `:iqr`, `:mad`, `:rebase`).
- `active_masks::Vector{Vector{Bool}}`: per-stage boolean masks indicating which columns were transformed.
- `centers::Vector{Matrix{T}}`: per-stage location parameters (`1 × n_vars` global, `G × n_vars` by group, or `T_u × n_vars` by time).
- `scales::Vector{Matrix{T}}`: per-stage positive scale factors (`1 × n_vars`, `G × n_vars`, or `T_u × n_vars`).
- `group_keys::Vector{Vector{String}}`: per-stage entity group names when `by_group=true` (empty otherwise).
- `time_keys::Vector{Vector{Int}}`: per-stage integer time identifiers when `by_time=true` (empty otherwise).
- `tcodes::Vector{Vector{Int}}`: per-stage applied FRED transformation codes (`1:7`) per variable.
- `x_prevs::Vector{Dict{String,Matrix{T}}}`: per-stage pre-sample and end-of-sample level anchor matrices keyed by `"__ts__"`, `"__tail__"`, or group name.
- `trend_degrees::Vector{Int}`: per-stage polynomial trend degree (`0` for non-detrend stages).
- `trend_breaks::Vector{Vector{Int}}`: per-stage structural break positions or time identifiers for broken-trend stages.
- `trend_coefs::Vector{Dict{String,Matrix{T}}}`: per-stage OLS trend basis coefficient matrices keyed by `"__ts__"` or group name.
- `trend_meta::Vector{Dict{String,Vector{T}}}`: per-stage time-origin and last-observed time metadata for out-of-sample forecast trend extrapolation.

# See Also
[`scale_data`](@ref), [`demean_data`](@ref), [`detrend_data`](@ref), [`rebase_index`](@ref), [`apply_transform`](@ref), [`invert_transform`](@ref), [`compose_transforms`](@ref)
"""
struct DataTransform{T<:AbstractFloat}
    varnames::Vector{String}
    container_kind::Symbol
    stage_kinds::Vector{Symbol}
    stage_methods::Vector{Symbol}
    active_masks::Vector{Vector{Bool}}
    centers::Vector{Matrix{T}}
    scales::Vector{Matrix{T}}
    group_keys::Vector{Vector{String}}
    time_keys::Vector{Vector{Int}}
    tcodes::Vector{Vector{Int}}
    x_prevs::Vector{Dict{String,Matrix{T}}}
    trend_degrees::Vector{Int}
    trend_breaks::Vector{Vector{Int}}
    trend_coefs::Vector{Dict{String,Matrix{T}}}
    trend_meta::Vector{Dict{String,Vector{T}}}
end

# =============================================================================
# 2. RaggedEdgeSummary (#1119)
# =============================================================================

"""
    RaggedEdgeSummary{T<:AbstractFloat}

Per-variable sample availability and ragged-edge diagnostic summary for a
[`TimeSeriesData`](@ref) container returned by [`inspect_ragged_edge`](@ref).

# Fields
- `varnames::Vector{String}`: variable names (`n_vars`).
- `first_obs::Vector{Int}`: first finite row index per variable (`0` if completely missing).
- `last_obs::Vector{Int}`: last finite row index per variable (`0` if completely missing).
- `first_dates::Vector{String}`: formatted calendar label at `first_obs` (`""` if undated or empty).
- `last_dates::Vector{String}`: formatted calendar label at `last_obs` (`""` if undated or empty).
- `n_leading::Vector{Int}`: count of leading pre-inception missing observations per variable.
- `n_trailing::Vector{Int}`: count of trailing ragged-edge missing observations per variable.
- `n_interior::Vector{Int}`: count of interior missing observations between `first_obs` and `last_obs`.
- `pct_observed::Vector{T}`: percentage (`0..100`) of finite observations per variable.
- `balanced_start::Int`: start row index of the longest contiguous balanced core (`0` if none).
- `balanced_end::Int`: end row index of the longest contiguous balanced core (`0` if none).
- `T_obs::Int`: total rows in the inspected container.
- `frequency::Frequency`: observation frequency metadata.

# See Also
[`inspect_ragged_edge`](@ref), [`trim_ragged_edge`](@ref), [`extract_balanced`](@ref), [`align_data`](@ref)
"""
struct RaggedEdgeSummary{T<:AbstractFloat}
    varnames::Vector{String}
    first_obs::Vector{Int}
    last_obs::Vector{Int}
    first_dates::Vector{String}
    last_dates::Vector{String}
    n_leading::Vector{Int}
    n_trailing::Vector{Int}
    n_interior::Vector{Int}
    pct_observed::Vector{T}
    balanced_start::Int
    balanced_end::Int
    T_obs::Int
    frequency::Frequency
end

# =============================================================================
# 3. OutlierDiagnostic (#1119)
# =============================================================================

"""
    OutlierDiagnostic{T<:AbstractFloat}

Outlier screening summary and cell-level boolean mask returned by
[`detect_outliers`](@ref).

# Fields
- `varnames::Vector{String}`: variable names (`n_vars`).
- `method::Symbol`: screening rule (`:iqr`, `:mad`, or `:zscore`).
- `threshold::T`: dispersion multiplier cutoff (e.g. `10.0` for McCracken–Ng `10 × IQR`).
- `n_outliers::Vector{Int}`: flagged outlier count per variable.
- `pct_outliers::Vector{T}`: percentage (`0..100`) of finite observations flagged per variable.
- `lower_bounds::Vector{T}`: global or representative lower screening threshold per variable.
- `upper_bounds::Vector{T}`: global or representative upper screening threshold per variable.
- `mask::BitMatrix`: `n_obs × n_vars` boolean mask (`true` at flagged outlier entries).
- `n_obs::Int`: total number of rows screened.

# See Also
[`detect_outliers`](@ref), [`clean_outliers`](@ref), [`winsorize_data`](@ref), [`trim_data`](@ref)
"""
struct OutlierDiagnostic{T<:AbstractFloat}
    varnames::Vector{String}
    method::Symbol
    threshold::T
    n_outliers::Vector{Int}
    pct_outliers::Vector{T}
    lower_bounds::Vector{T}
    upper_bounds::Vector{T}
    mask::BitMatrix
    n_obs::Int
end

# =============================================================================
# 4. MissingDiagnostic & MCARTestResult (#1125)
# =============================================================================

"""
    MissingDiagnostic{T<:AbstractFloat}

Detailed missingness taxonomy (leading pre-inception, interior gap, trailing
ragged-edge counts, structural pattern classification, and co-missingness matrix)
returned by [`diagnose_missing`](@ref).

# Fields
- `varnames::Vector{String}`: variable names (`n_vars`).
- `n_obs::Int`: total rows in the container.
- `n_vars::Int`: number of variables.
- `n_leading::Vector{Int}`: leading pre-inception missing observation count per variable.
- `n_interior::Vector{Int}`: interior missing observation count per variable.
- `max_interior_gap::Vector{Int}`: longest contiguous interior missing run per variable.
- `n_trailing::Vector{Int}`: trailing ragged-edge missing observation count per variable.
- `n_total_missing::Vector{Int}`: total non-finite (`NaN`/`Inf`) count per variable.
- `pct_missing::Vector{T}`: percentage (`0..100`) of missing observations per variable.
- `patterns::Vector{Symbol}`: per-variable pattern tag (`:complete`, `:monotone_ragged`, `:leading_inception`, `:block_missing`, or `:arbitrary`).
- `overall_pattern::Symbol`: dataset-wide missingness classification tag.
- `co_missing::Matrix{Int}`: `n_vars × n_vars` pairwise missingness co-occurrence count matrix.
- `missing_mask::BitMatrix`: `n_obs × n_vars` mask (`true` where entry is missing/non-finite).
- `entity_names::Vector{String}`: entity labels when `d isa PanelData` (empty otherwise).
- `entity_pct_missing::Matrix{T}`: `n_groups × n_vars` per-entity missingness percentages on panels (`0 × 0` otherwise).
- `row_labels::Vector{String}`: calendar dates or observation identifiers for visualization axes.

# See Also
[`diagnose_missing`](@ref), [`test_mcar`](@ref), [`impute_data`](@ref), [`plot_result`](@ref)
"""
struct MissingDiagnostic{T<:AbstractFloat}
    varnames::Vector{String}
    n_obs::Int
    n_vars::Int
    n_leading::Vector{Int}
    n_interior::Vector{Int}
    max_interior_gap::Vector{Int}
    n_trailing::Vector{Int}
    n_total_missing::Vector{Int}
    pct_missing::Vector{T}
    patterns::Vector{Symbol}
    overall_pattern::Symbol
    co_missing::Matrix{Int}
    missing_mask::BitMatrix
    entity_names::Vector{String}
    entity_pct_missing::Matrix{T}
    row_labels::Vector{String}
end

"""
    MCARTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Result of Little's (1988) multivariate Missing Completely at Random (MCAR)
chi-squared test returned by [`test_mcar`](@ref).

# Fields
- `statistic::T`: Little's global ``d^2`` test statistic.
- `df::Int`: chi-squared degrees of freedom ``\\sum_{p=1}^P k_p - K``.
- `pvalue::T`: upper-tail asymptotic ``\\chi^2`` p-value.
- `n_patterns::Int`: number of distinct observed-variable missingness patterns ``P``.
- `pattern_counts::Vector{Int}`: observation counts ``m_p`` per missingness pattern.
- `mu_hat::Vector{T}`: Gaussian EM maximum-likelihood mean vector ``\\hat{\\mu}``.
- `sigma_hat::Matrix{T}`: Gaussian EM maximum-likelihood covariance matrix ``\\hat{\\Sigma}``.
- `converged::Bool`: whether Gaussian EM estimation converged within tolerance.
- `iterations::Int`: number of EM iterations executed.
- `n_obs::Int`: number of rows with at least one observed variable included in the test.
- `n_vars::Int`: number of variables ``K`` tested.

# See Also
[`test_mcar`](@ref), [`diagnose_missing`](@ref), [`impute_data`](@ref)
"""
struct MCARTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    df::Int
    pvalue::T
    n_patterns::Int
    pattern_counts::Vector{Int}
    mu_hat::Vector{T}
    sigma_hat::Matrix{T}
    converged::Bool
    iterations::Int
    n_obs::Int
    n_vars::Int
end

# =============================================================================
# 5. ImputationResult, MultipleImputationData, MIPooledModel & MIWaldTestResult (#1125)
# =============================================================================

"""
    ImputationResult{D<:AbstractMacroData, T<:AbstractFloat}

Provenance-preserving single-imputation container returned by
[`impute_data`](@ref)`(d; return_result=true, ...)`, storing the completed data
container alongside the original pre-imputation matrix and cell-level imputation mask.

# Fields
- `data::D`: completed data container (`TimeSeriesData{T}`, `PanelData{T}`, or `CrossSectionData{T}`).
- `original_data::Matrix{T}`: pre-imputation `n_obs × n_vars` data matrix (with original `NaN` gaps).
- `imputed_mask::BitMatrix`: `n_obs × n_vars` boolean mask (`true` at cells filled by the imputer).
- `n_imputed::Vector{Int}`: number of imputed cells per variable.
- `n_remaining_nan::Vector{Int}`: count of intentionally un-imputed `NaN` cells per variable (e.g. `fill_edges=false` or `max_gap`).
- `method::Symbol`: imputation algorithm identifier.
- `converged::Bool`: algorithm convergence flag (`true` for direct/closed-form methods).
- `iterations::Int`: iteration count executed (`1` for single-pass methods).

# See Also
[`impute_data`](@ref), [`impute_multiple`](@ref), [`diagnose_missing`](@ref), [`plot_result`](@ref)
"""
struct ImputationResult{D<:AbstractMacroData, T<:AbstractFloat}
    data::D
    original_data::Matrix{T}
    imputed_mask::BitMatrix
    n_imputed::Vector{Int}
    n_remaining_nan::Vector{Int}
    method::Symbol
    converged::Bool
    iterations::Int
end

"""
    MultipleImputationData{D<:AbstractMacroData, T<:AbstractFloat}

Collection of ``M`` stochastic completed datasets drawn from the predictive
distribution of missing values by [`impute_multiple`](@ref), ready for universal
Rubin (1987) and Barnard–Rubin (1999) inference pooling via [`pool_mi`](@ref).

# Fields
- `datasets::Vector{D}`: vector of ``M`` completed data containers.
- `original_data::Matrix{T}`: pre-imputation `n_obs × n_vars` matrix with original missing entries.
- `imputed_mask::BitMatrix`: `n_obs × n_vars` boolean mask of cells imputed across draws.
- `m::Int`: number of completed datasets ``M``.
- `method::Symbol`: stochastic multiple-imputation engine used (`:mice`, `:pmm`, `:em_mvn`, `:dfm`, `:kalman_trend`, `:kalman_bsm`, `:kalman_arima`, `:mc_nnm_boot`, `:hot_deck`).
- `varnames::Vector{String}`: variable names (`n_vars`).
- `converged::Bool`: whether all ``M`` stochastic imputation draws converged cleanly.
- `manifest::Union{Nothing,ReproManifest}`: reproducibility provenance manifest (`1T == NT` pre-drawn `UInt64` seeds).

# See Also
[`impute_multiple`](@ref), [`pool_mi`](@ref), [`test_wald_mi`](@ref), [`reproduce`](@ref)
"""
struct MultipleImputationData{D<:AbstractMacroData, T<:AbstractFloat}
    datasets::Vector{D}
    original_data::Matrix{T}
    imputed_mask::BitMatrix
    m::Int
    method::Symbol
    varnames::Vector{String}
    converged::Bool
    manifest::Union{Nothing,ReproManifest}
end

"""
    MIPooledModel{T<:AbstractFloat}

Universal Rubin (1987) and Barnard–Rubin (1999) multiple-imputation pooled
estimation result returned by [`pool_mi`](@ref), providing small-sample adjusted
degrees of freedom, Relative Increase in Variance (`riv`), and Fraction of
Missing Information (`fmi`) across any `StatsAPI`-conforming estimator.

# Fields
- `beta::Vector{T}`: pooled point estimates ``\\bar{\\theta}_M = M^{-1}\\sum_{m=1}^M \\hat{\\theta}^{(m)}``.
- `vcov_total::Matrix{T}`: total Rubin covariance ``V_{\\text{total}} = \\bar{W} + (1 + M^{-1})B``.
- `vcov_within::Matrix{T}`: average within-imputation covariance ``\\bar{W}``.
- `vcov_between::Matrix{T}`: between-imputation parameter covariance ``B``.
- `se::Vector{T}`: pooled standard errors ``\\sqrt{\\text{diag}(V_{\\text{total}})}``.
- `t_stats::Vector{T}`: pooled test statistics ``\\bar{\\theta}_{M,j} / \\text{se}_j``.
- `dof_mi::Vector{T}`: Barnard–Rubin (1999) small-sample adjusted degrees of freedom ``\\tilde{\\nu}_j`` per parameter.
- `dof_complete::T`: complete-data residual degrees of freedom ``\\nu_{\\text{com}}`` (`Inf` for asymptotic z-based models).
- `pvalues::Vector{T}`: two-sided p-values evaluated under ``t(\\tilde{\\nu}_j)``.
- `ci_lower::Vector{T}`: lower confidence bounds at `conf_level`.
- `ci_upper::Vector{T}`: upper confidence bounds at `conf_level`.
- `riv::Vector{T}`: per-parameter Relative Increase in Variance ``r_j = (1 + M^{-1})B_{jj} / \\bar{W}_{jj}``.
- `fmi::Vector{T}`: per-parameter Fraction of Missing Information.
- `coefnames::Vector{String}`: parameter names (`K`).
- `m::Int`: number of pooled imputations ``M``.
- `nobs::Int`: effective sample size per completed dataset.
- `conf_level::T`: confidence level used for `ci_lower` and `ci_upper`.
- `model_type::String`: concrete type name of the underlying per-imputation estimator.
- `method::Symbol`: multiple-imputation method tag recorded from [`MultipleImputationData`](@ref).
- `is_linear::Bool`: whether the underlying estimator satisfies `StatsAPI.islinear`.
- `theta_draws::Matrix{T}`: `M × K` matrix of per-imputation parameter vectors ``\\hat{\\theta}^{(m)}``.

# See Also
[`pool_mi`](@ref), [`test_wald_mi`](@ref), [`impute_multiple`](@ref)
"""
struct MIPooledModel{T<:AbstractFloat}
    beta::Vector{T}
    vcov_total::Matrix{T}
    vcov_within::Matrix{T}
    vcov_between::Matrix{T}
    se::Vector{T}
    t_stats::Vector{T}
    dof_mi::Vector{T}
    dof_complete::T
    pvalues::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    riv::Vector{T}
    fmi::Vector{T}
    coefnames::Vector{String}
    m::Int
    nobs::Int
    conf_level::T
    model_type::String
    method::Symbol
    is_linear::Bool
    theta_draws::Matrix{T}
end

"""
    MIWaldTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Li, Raghunathan, and Rubin (1991) ``D_1`` multi-parameter ``F``-test result for
joint linear restrictions ``R\\theta = r`` on an [`MIPooledModel`](@ref), returned
by [`test_wald_mi`](@ref).

# Fields
- `statistic::T`: Li–Raghunathan–Rubin ``D_1`` ``F``-statistic.
- `df1::Int`: numerator degrees of freedom ``k = \\text{rank}(R)``.
- `df2::T`: denominator degrees of freedom ``\\nu_w`` (with Barnard–Rubin small-sample cap when ``\\nu_{\\text{com}} < \\infty``).
- `pvalue::T`: upper-tail ``F(k, \\nu_w)`` p-value.
- `riv_bar::T`: average multi-parameter Relative Increase in Variance ``\\bar{r}_1``.
- `R::Matrix{T}`: `k × K` linear restriction matrix.
- `r::Vector{T}`: length-`k` hypothesized restriction vector.
- `m::Int`: number of pooled imputations ``M``.

# See Also
[`test_wald_mi`](@ref), [`pool_mi`](@ref), [`MIPooledModel`](@ref)
"""
struct MIWaldTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    df1::Int
    df2::T
    pvalue::T
    riv_bar::T
    R::Matrix{T}
    r::Vector{T}
    m::Int
end
