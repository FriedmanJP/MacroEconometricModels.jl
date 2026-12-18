# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Abstract type and result structs for unit root and stationarity tests.
"""


# =============================================================================
# Abstract Type
# =============================================================================

"""
    AbstractUnitRootTest <: StatsAPI.HypothesisTest

Abstract supertype for unit root, stationarity, cointegration, structural break,
and panel specification test results in `MacroEconometricModels`.

Subtypes implement the `StatsAPI` hypothesis test interface (`StatsAPI.pvalue`,
`StatsAPI.nobs`, and `StatsAPI.dof` where applicable) and formatted reporting via
`report`.
"""
abstract type AbstractUnitRootTest <: StatsAPI.HypothesisTest end

# =============================================================================
# Result Types
# =============================================================================

"""
    ADFResult{T} <: AbstractUnitRootTest

Augmented Dickey-Fuller test result.

# Fields
- `statistic::T`: ADF test statistic (t-ratio on γ)
- `pvalue::T`: Approximate p-value (MacKinnon 1994, 2010)
- `lags::Int`: Number of augmenting lags used
- `regression::Symbol`: Regression specification (`:none`, `:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `nobs::Int`: Effective number of observations
"""
struct ADFResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    lags::Int
    regression::Symbol
    critical_values::Dict{Int,T}
    nobs::Int
end

"""
    KPSSResult{T} <: AbstractUnitRootTest

KPSS stationarity test result.

# Fields
- `statistic::T`: KPSS test statistic
- `pvalue::T`: Approximate p-value
- `regression::Symbol`: Regression specification (`:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `bandwidth::Int`: Bartlett kernel bandwidth used
- `nobs::Int`: Number of observations
"""
struct KPSSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    regression::Symbol
    critical_values::Dict{Int,T}
    bandwidth::Int
    nobs::Int
end

"""
    PPResult{T} <: AbstractUnitRootTest

Phillips-Perron test result.

# Fields
- `statistic::T`: PP test statistic (Zt or Zα)
- `pvalue::T`: Approximate p-value
- `regression::Symbol`: Regression specification (`:none`, `:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `bandwidth::Int`: Newey-West bandwidth used
- `nobs::Int`: Effective number of observations
"""
struct PPResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    regression::Symbol
    critical_values::Dict{Int,T}
    bandwidth::Int
    nobs::Int
end

"""
    ZAResult{T} <: AbstractUnitRootTest

Zivot-Andrews structural break unit root test result.

# Fields
- `statistic::T`: Minimum t-statistic across all break points
- `pvalue::T`: Approximate p-value
- `break_index::Int`: Index of estimated structural break
- `break_fraction::T`: Break point as fraction of sample
- `regression::Symbol`: Break specification (`:constant`, `:trend`, `:both`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `lags::Int`: Number of augmenting lags
- `nobs::Int`: Effective number of observations
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels
"""
struct ZAResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    break_index::Int
    break_fraction::T
    regression::Symbol
    critical_values::Dict{Int,T}
    lags::Int
    nobs::Int
    dates::Union{Nothing,Vector{String}}
end

ZAResult{T}(statistic, pvalue, break_index, break_fraction, regression,
            critical_values, lags, nobs) where {T<:AbstractFloat} =
    ZAResult{T}(statistic, pvalue, break_index, break_fraction, regression,
                critical_values, lags, nobs, nothing)

ZAResult(statistic::T, pvalue::T, break_index::Int, break_fraction::T,
         regression::Symbol, critical_values::Dict{Int,T}, lags::Int, nobs::Int) where {T<:AbstractFloat} =
    ZAResult{T}(statistic, pvalue, break_index, break_fraction, regression,
                critical_values, lags, nobs, nothing)

"""
    NgPerronResult{T} <: AbstractUnitRootTest

Ng-Perron unit root test result (MZα, MZt, MSB, MPT).

# Fields
- `MZa::T`: Modified Zα statistic
- `MZt::T`: Modified Zt statistic
- `MSB::T`: Modified Sargan-Bhargava statistic
- `MPT::T`: Modified Point-optimal statistic
- `regression::Symbol`: Regression specification (`:constant`, `:trend`)
- `critical_values::Dict{Symbol,Dict{Int,T}}`: Dict mapping statistic name to critical values
- `nobs::Int`: Effective number of observations
"""
struct NgPerronResult{T<:AbstractFloat} <: AbstractUnitRootTest
    MZa::T
    MZt::T
    MSB::T
    MPT::T
    regression::Symbol
    critical_values::Dict{Symbol,Dict{Int,T}}
    nobs::Int
end

"""
    JohansenResult{T} <: AbstractUnitRootTest

Johansen cointegration test result.

# Fields
- `trace_stats::Vector{T}`: Trace test statistics for each rank
- `trace_pvalues::Vector{T}`: P-values for trace tests
- `max_eigen_stats::Vector{T}`: Maximum eigenvalue test statistics
- `max_eigen_pvalues::Vector{T}`: P-values for max eigenvalue tests
- `rank::Int`: Estimated cointegration rank (at the requested significance level `alpha`)
- `eigenvectors::Matrix{T}`: Cointegrating vectors (β), columns are vectors
- `adjustment::Matrix{T}`: Adjustment coefficients (α)
- `eigenvalues::Vector{T}`: Eigenvalues from reduced rank regression
- `critical_values_trace::Matrix{T}`: Critical values for trace test (rows: ranks, cols: 10%, 5%, 1%)
- `critical_values_max::Matrix{T}`: Critical values for max eigenvalue test
- `deterministic::Symbol`: Deterministic specification
- `lags::Int`: Number of VAR lags in levels (VECM uses `p - 1` differenced lags)
- `nobs::Int`: Effective number of observations
"""
struct JohansenResult{T<:AbstractFloat} <: AbstractUnitRootTest
    trace_stats::Vector{T}
    trace_pvalues::Vector{T}
    max_eigen_stats::Vector{T}
    max_eigen_pvalues::Vector{T}
    rank::Int
    eigenvectors::Matrix{T}
    adjustment::Matrix{T}
    eigenvalues::Vector{T}
    critical_values_trace::Matrix{T}
    critical_values_max::Matrix{T}
    deterministic::Symbol
    lags::Int
    nobs::Int
end

"""
    VARStationarityResult{T,E}

VAR model stationarity check result.

# Fields
- `is_stationary::Bool`: `true` if all eigenvalues have modulus < 1
- `eigenvalues::Vector{E}`: Eigenvalues of companion matrix (may be real or complex)
- `max_modulus::T`: Maximum eigenvalue modulus
- `companion_matrix::Matrix{T}`: The companion form matrix F
"""
struct VARStationarityResult{T<:AbstractFloat, E<:Union{T, Complex{T}}}
    is_stationary::Bool
    eigenvalues::Vector{E}
    max_modulus::T
    companion_matrix::Matrix{T}
end

# =============================================================================
# Structural Break Test Types
# =============================================================================

"""
    AndrewsResult{T} <: AbstractUnitRootTest

Andrews (1993) / Andrews-Ploberger (1994) structural break test result.

Tests for a single unknown structural break point in a linear regression
by computing sup-Wald, exp-Wald, or mean-Wald statistics over a trimmed
range of candidate break dates.

# Fields
- `statistic::T`: Test statistic (sup-Wald, exp-Wald, or mean-Wald)
- `pvalue::T`: Approximate p-value from Hansen (1997) critical values
- `break_index::Int`: Index of estimated break date (for sup-Wald)
- `break_fraction::T`: Break date as fraction of sample
- `test_type::Symbol`: Type of test (`:supwald`, `:expwald`, `:meanwald`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `stat_sequence::Vector{T}`: Full sequence of Wald statistics across candidate breaks
- `trimming::T`: Trimming fraction (e.g., 0.15)
- `nobs::Int`: Number of observations
- `n_params::Int`: Number of parameters tested for instability
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels
"""
struct AndrewsResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    break_index::Int
    break_fraction::T
    test_type::Symbol
    critical_values::Dict{Int,T}
    stat_sequence::Vector{T}
    trimming::T
    nobs::Int
    n_params::Int
    dates::Union{Nothing,Vector{String}}
end

AndrewsResult{T}(statistic, pvalue, break_index, break_fraction, test_type,
                 critical_values, stat_sequence, trimming, nobs, n_params) where {T<:AbstractFloat} =
    AndrewsResult{T}(statistic, pvalue, break_index, break_fraction, test_type,
                     critical_values, stat_sequence, trimming, nobs, n_params, nothing)

AndrewsResult(statistic::T, pvalue::T, break_index::Int, break_fraction::T, test_type::Symbol,
              critical_values::Dict{Int,T}, stat_sequence::Vector{T},
              trimming::T, nobs::Int, n_params::Int) where {T<:AbstractFloat} =
    AndrewsResult{T}(statistic, pvalue, break_index, break_fraction, test_type,
                     critical_values, stat_sequence, trimming, nobs, n_params, nothing)

"""
    BaiPerronResult{T} <: AbstractUnitRootTest

Bai-Perron (1998, 2003) multiple structural break test result.

Tests for multiple unknown structural break points using sequential and
simultaneous procedures, with BIC/LWZ information criteria for break
number selection.

# Fields
- `n_breaks::Int`: Estimated number of breaks
- `break_dates::Vector{Int}`: Estimated break date indices
- `break_cis::Vector{Tuple{Int,Int}}`: Confidence intervals for break dates as `(lower, upper)` tuples
- `regime_coefs::Vector{Vector{T}}`: Coefficient estimates for each regime
- `regime_ses::Vector{Vector{T}}`: Standard errors for each regime
- `supf_stats::Vector{T}`: sup-F(l) statistics for l = 1, ..., max_breaks
- `supf_pvalues::Vector{T}`: P-values for sup-F tests
- `sequential_stats::Vector{T}`: Sequential sup-F(l+1|l) statistics
- `sequential_pvalues::Vector{T}`: P-values for sequential tests
- `bic_values::Vector{T}`: BIC for each number of breaks (0, 1, ..., max_breaks)
- `lwz_values::Vector{T}`: LWZ (modified Schwarz) for each number of breaks
- `trimming::T`: Trimming fraction (e.g., 0.15)
- `nobs::Int`: Number of observations
- `conf_level::T`: Confidence level used for break-date confidence intervals (default `0.68`, `DEFAULT_CI_MACRO`)
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels
"""
struct BaiPerronResult{T<:AbstractFloat} <: AbstractUnitRootTest
    n_breaks::Int
    break_dates::Vector{Int}
    break_cis::Vector{Tuple{Int,Int}}
    regime_coefs::Vector{Vector{T}}
    regime_ses::Vector{Vector{T}}
    supf_stats::Vector{T}
    supf_pvalues::Vector{T}
    sequential_stats::Vector{T}
    sequential_pvalues::Vector{T}
    bic_values::Vector{T}
    lwz_values::Vector{T}
    trimming::T
    nobs::Int
    conf_level::T
    dates::Union{Nothing,Vector{String}}
end

# =============================================================================
# Panel Unit Root Test Types
# =============================================================================

"""
    PANICResult{T} <: AbstractUnitRootTest

Bai-Ng (2004, 2010) PANIC (Panel Analysis of Nonstationarity in
Idiosyncratic and Common components) test result.

Decomposes panel data into common factors and idiosyncratic components
via principal components, then tests each for unit roots separately.

# Fields
- `factor_adf_stats::Vector{T}`: ADF statistics for each estimated common factor
- `factor_adf_pvalues::Vector{T}`: P-values for factor ADF tests
- `pooled_statistic::T`: Pooled test statistic for idiosyncratic components
- `pooled_pvalue::T`: P-value for pooled test
- `individual_stats::Vector{T}`: Individual unit ADF statistics on defactored data
- `individual_pvalues::Vector{T}`: Individual unit p-values
- `n_factors::Int`: Number of common factors used
- `method::Symbol`: Pooling method (`:pooled`, `:modified`)
- `nobs::Int`: Time dimension (T)
- `n_units::Int`: Cross-section dimension (N)
"""
struct PANICResult{T<:AbstractFloat} <: AbstractUnitRootTest
    factor_adf_stats::Vector{T}
    factor_adf_pvalues::Vector{T}
    pooled_statistic::T
    pooled_pvalue::T
    individual_stats::Vector{T}
    individual_pvalues::Vector{T}
    n_factors::Int
    method::Symbol
    nobs::Int
    n_units::Int
end

"""
    PesaranCIPSResult{T} <: AbstractUnitRootTest

Pesaran (2007) CIPS (Cross-sectionally Augmented IPS) panel unit root
test result.

Augments individual ADF regressions with cross-section averages to account
for cross-sectional dependence. The CIPS statistic is the average of
individual CADF statistics.

# Fields
- `cips_statistic::T`: Cross-sectionally augmented IPS statistic (average of CADF)
- `pvalue::T`: Approximate p-value from Pesaran (2007) critical value tables
- `individual_cadf_stats::Vector{T}`: CADF statistics for each cross-section unit
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `lags::Int`: Number of augmenting lags
- `deterministic::Symbol`: Deterministic specification (`:none`, `:constant`, `:trend`)
- `nobs::Int`: Time dimension (T)
- `n_units::Int`: Cross-section dimension (N)
"""
struct PesaranCIPSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    cips_statistic::T
    pvalue::T
    individual_cadf_stats::Vector{T}
    critical_values::Dict{Int,T}
    lags::Int
    deterministic::Symbol
    nobs::Int
    n_units::Int
end

"""
    MoonPerronResult{T} <: AbstractUnitRootTest

Moon-Perron (2004) panel unit root test result.

Uses factor-adjusted t-statistics for testing the unit root null in
panels with cross-sectional dependence. Reports two test statistics
(t_a and t_b) with different bias corrections.

# Fields
- `t_a_statistic::T`: First modified t-statistic (t_a^*)
- `t_b_statistic::T`: Second modified t-statistic (t_b^*)
- `pvalue_a::T`: P-value for t_a^* (standard normal under H0)
- `pvalue_b::T`: P-value for t_b^* (standard normal under H0)
- `n_factors::Int`: Number of common factors estimated
- `nobs::Int`: Time dimension (T)
- `n_units::Int`: Cross-section dimension (N)
"""
struct MoonPerronResult{T<:AbstractFloat} <: AbstractUnitRootTest
    t_a_statistic::T
    t_b_statistic::T
    pvalue_a::T
    pvalue_b::T
    n_factors::Int
    nobs::Int
    n_units::Int
end

"""
    FactorBreakResult{T} <: AbstractUnitRootTest

Structural break test for factor models.

Tests for structural instability in the factor loadings at an unknown break
date: the pooled per-series loading-break LM test of Breitung-Eickmeier (2011),
the big-break regression sup-LM test of Chen-Dolado-Gonzalo (2014), or the
sup-Wald loading-instability test of Han-Inoue (2015).

# Fields
- `statistic::T`: Test statistic (a supremum or pooled supremum over candidate dates)
- `pvalue::T`: P-value (simulated-null or Andrews/Hansen sup reference — never χ²)
- `break_date::Union{Int,Nothing}`: Estimated break date index (`nothing` if no break detected)
- `method::Symbol`: Test method (`:breitung_eickmeier`, `:chen_dolado_gonzalo`, `:han_inoue`)
- `n_factors::Int`: Number of factors in the model
- `nobs::Int`: Time dimension (T)
- `n_vars::Int`: Number of observed variables
- `series_statistics::Union{Vector{T},Nothing}`: Per-series sup statistics `Mᵢ = sup_τ LMᵢ(τ)` (length-N vector for the two pooled tests; `nothing` for `:chen_dolado_gonzalo`, which pools nothing)
- `series_break_dates::Union{Vector{Int},Nothing}`: The date maximizing each series' own statistic path (same availability as `series_statistics`)

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct FactorBreakResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    break_date::Union{Int, Nothing}
    method::Symbol
    n_factors::Int
    nobs::Int
    n_vars::Int
    series_statistics::Union{Vector{T}, Nothing}
    series_break_dates::Union{Vector{Int}, Nothing}
    dates::Union{Nothing, Vector{String}}
end

FactorBreakResult{T}(statistic, pvalue, break_date::Union{Int, Nothing},
                     method::Symbol, n_factors::Int, nobs::Int, n_vars::Int,
                     series_statistics::Union{Vector{T}, Nothing},
                     series_break_dates::Union{Vector{Int}, Nothing}) where {T<:AbstractFloat} =
    FactorBreakResult{T}(statistic, pvalue, break_date, method, n_factors, nobs,
                         n_vars, series_statistics, series_break_dates, nothing)

# 7-argument constructors predate the per-series fields (#606); methods without
# per-series information (and user code built against the old layout) use these.
function FactorBreakResult{T}(statistic, pvalue, break_date::Union{Int, Nothing},
                              method::Symbol, n_factors::Int, nobs::Int,
                              n_vars::Int;
                              dates::Union{Nothing, Vector{String}}=nothing) where {T<:AbstractFloat}
    FactorBreakResult{T}(statistic, pvalue, break_date, method, n_factors, nobs,
                         n_vars, nothing, nothing, dates)
end
function FactorBreakResult(statistic::T, pvalue::Real, break_date::Union{Int, Nothing},
                           method::Symbol, n_factors::Int, nobs::Int,
                           n_vars::Int;
                           dates::Union{Nothing, Vector{String}}=nothing) where {T<:AbstractFloat}
    FactorBreakResult{T}(statistic, T(pvalue), break_date, method, n_factors, nobs, n_vars; dates=dates)
end

"""
    FourierADFResult{T} <: AbstractUnitRootTest

Fourier ADF unit root test result (Enders & Lee 2012).

# Fields
- `statistic::T`: Fourier ADF unit root test statistic
- `pvalue::T`: Approximate p-value for the unit root statistic
- `frequency::Int`: Optimal integer Fourier frequency `k` selected by minimizing SSR
- `f_statistic::T`: Joint F-statistic testing significance of the trigonometric terms
- `f_pvalue::T`: Approximate p-value for the trigonometric F-test
- `lags::Int`: Number of augmenting lags used
- `regression::Symbol`: Deterministic specification (`:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: Unit root critical values at 1%, 5%, 10% levels
- `f_critical_values::Dict{Int,T}`: Trigonometric F-test critical values at 1%, 5%, 10% levels
- `nobs::Int`: Effective number of observations
"""
struct FourierADFResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    frequency::Int
    f_statistic::T
    f_pvalue::T
    lags::Int
    regression::Symbol
    critical_values::Dict{Int,T}
    f_critical_values::Dict{Int,T}
    nobs::Int
end

"""
    FourierKPSSResult{T} <: AbstractUnitRootTest

Fourier KPSS stationarity test result (Becker, Enders & Lee 2006).

# Fields
- `statistic::T`: Fourier KPSS stationarity test statistic
- `pvalue::T`: Approximate p-value for the stationarity statistic
- `frequency::Int`: Optimal integer Fourier frequency `k` selected by minimizing SSR
- `f_statistic::T`: Joint F-statistic testing significance of the trigonometric terms
- `f_pvalue::T`: Approximate p-value for the trigonometric F-test
- `regression::Symbol`: Deterministic specification (`:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: Stationarity critical values at 1%, 5%, 10% levels
- `f_critical_values::Dict{Int,T}`: Trigonometric F-test critical values at 1%, 5%, 10% levels
- `bandwidth::Int`: Bartlett kernel bandwidth used for long-run variance estimation
- `nobs::Int`: Number of observations
"""
struct FourierKPSSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    frequency::Int
    f_statistic::T
    f_pvalue::T
    regression::Symbol
    critical_values::Dict{Int,T}
    f_critical_values::Dict{Int,T}
    bandwidth::Int
    nobs::Int
end

"""
    DFGLSResult{T} <: AbstractUnitRootTest

DF-GLS unit root test result (Elliott, Rothenberg & Stock 1996).
Also reports the ERS ``P_T`` point-optimal statistic and Ng-Perron MGLS statistics.

# Fields
- `statistic::T`: DF-GLS t-statistic on GLS-detrended data
- `pvalue::T`: Approximate p-value for the DF-GLS statistic
- `pt_statistic::T`: ERS feasible point-optimal ``P_T`` statistic
- `pt_pvalue::T`: Approximate p-value for ``P_T``
- `MZa::T`: Modified Ng-Perron ``MZ_\\alpha`` statistic
- `MZt::T`: Modified Ng-Perron ``MZ_t`` statistic
- `MSB::T`: Modified Sargan-Bhargava ``MSB`` statistic
- `MPT::T`: Modified point-optimal ``MP_T`` statistic
- `lags::Int`: Number of augmenting lags used
- `regression::Symbol`: Deterministic specification (`:constant`, `:trend`)
- `critical_values::Dict{Int,T}`: DF-GLS critical values at 1%, 5%, 10% levels
- `pt_critical_values::Dict{Int,T}`: ERS ``P_T`` critical values at 1%, 5%, 10% levels
- `mgls_critical_values::Dict{Symbol,Dict{Int,T}}`: Critical values for MGLS statistics (`:MZa`, `:MZt`, `:MSB`, `:MPT`)
- `nobs::Int`: Effective number of observations
"""
struct DFGLSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    pt_statistic::T
    pt_pvalue::T
    MZa::T
    MZt::T
    MSB::T
    MPT::T
    lags::Int
    regression::Symbol
    critical_values::Dict{Int,T}
    pt_critical_values::Dict{Int,T}
    mgls_critical_values::Dict{Symbol,Dict{Int,T}}
    nobs::Int
end

"""
    LMUnitRootResult{T} <: AbstractUnitRootTest

LM unit root test result (Schmidt-Phillips 1992; Lee-Strazicich 2003, 2013).

# Fields
- `statistic::T`: LM unit root t-statistic (minimum over break grids when `breaks > 0`)
- `pvalue::T`: Approximate p-value
- `breaks::Int`: Number of structural breaks allowed (`0`, `1`, or `2`)
- `break_dates::Vector{Int}`: Estimated structural break observation indices
- `break_fractions::Vector{T}`: Estimated break fractions relative to sample size
- `lags::Int`: Number of augmenting lags used
- `regression::Symbol`: Break model specification (`:level`, `:trend`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `nobs::Int`: Effective number of observations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct LMUnitRootResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    breaks::Int
    break_dates::Vector{Int}
    break_fractions::Vector{T}
    lags::Int
    regression::Symbol
    critical_values::Dict{Int,T}
    nobs::Int
    dates::Union{Nothing,Vector{String}}
end

LMUnitRootResult{T}(statistic, pvalue, breaks, break_dates, break_fractions,
                    lags, regression, critical_values, nobs) where {T<:AbstractFloat} =
    LMUnitRootResult{T}(statistic, pvalue, breaks, break_dates, break_fractions,
                        lags, regression, critical_values, nobs, nothing)

LMUnitRootResult(statistic::T, pvalue::T, breaks::Int, break_dates::Vector{Int},
                 break_fractions::Vector{T}, lags::Int, regression::Symbol,
                 critical_values::Dict{Int,T}, nobs::Int) where {T<:AbstractFloat} =
    LMUnitRootResult{T}(statistic, pvalue, breaks, break_dates, break_fractions,
                        lags, regression, critical_values, nobs, nothing)

"""
    ADF2BreakResult{T} <: AbstractUnitRootTest

ADF unit root test with two structural breaks (Narayan & Popp 2010).

# Fields
- `statistic::T`: ADF t-statistic at the selected pair of break dates
- `pvalue::T`: Approximate p-value
- `break1::Int`: Observation index of the first estimated structural break
- `break2::Int`: Observation index of the second estimated structural break
- `break1_fraction::T`: First break point as fraction of sample size
- `break2_fraction::T`: Second break point as fraction of sample size
- `lags::Int`: Number of augmenting lags used
- `model::Symbol`: Break model specification (`:level`, `:both`)
- `critical_values::Dict{Int,T}`: Critical values at 1%, 5%, 10% levels
- `nobs::Int`: Effective number of observations
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels
"""
struct ADF2BreakResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    break1::Int
    break2::Int
    break1_fraction::T
    break2_fraction::T
    lags::Int
    model::Symbol
    critical_values::Dict{Int,T}
    nobs::Int
    dates::Union{Nothing,Vector{String}}
end

ADF2BreakResult{T}(statistic, pvalue, break1, break2, break1_fraction, break2_fraction,
                   lags, model, critical_values, nobs) where {T<:AbstractFloat} =
    ADF2BreakResult{T}(statistic, pvalue, break1, break2, break1_fraction, break2_fraction,
                       lags, model, critical_values, nobs, nothing)

ADF2BreakResult(statistic::T, pvalue::T, break1::Int, break2::Int,
                break1_fraction::T, break2_fraction::T, lags::Int, model::Symbol,
                critical_values::Dict{Int,T}, nobs::Int) where {T<:AbstractFloat} =
    ADF2BreakResult{T}(statistic, pvalue, break1, break2, break1_fraction, break2_fraction,
                       lags, model, critical_values, nobs, nothing)

"""
    GregoryHansenResult{T} <: AbstractUnitRootTest

Gregory-Hansen cointegration test with structural break (Gregory & Hansen 1996).

# Fields
- `adf_statistic::T`: Minimum ADF residual test statistic over candidate break dates (`ADF*`)
- `adf_pvalue::T`: Approximate p-value for `adf_statistic`
- `zt_statistic::T`: Minimum Phillips ``Z_t`` residual test statistic (`Z_t*`)
- `zt_pvalue::T`: Approximate p-value for `zt_statistic`
- `za_statistic::T`: Minimum Phillips ``Z_\\alpha`` residual test statistic (`Z_\\alpha*`)
- `za_pvalue::T`: Approximate p-value for `za_statistic`
- `adf_break::Int`: Estimated break index minimizing the ADF statistic
- `zt_break::Int`: Estimated break index minimizing the ``Z_t`` statistic
- `za_break::Int`: Estimated break index minimizing the ``Z_\\alpha`` statistic
- `model::Symbol`: Regime shift model (`:const`, `:trend`, `:regime`, `:regime_trend`)
- `n_regressors::Int`: Number of `I(1)` regressors
- `adf_critical_values::Dict{Int,T}`: Critical values for `ADF*` and `Z_t*` at 1%, 5%, 10% levels
- `za_critical_values::Dict{Int,T}`: Critical values for `Z_\\alpha*` at 1%, 5%, 10% levels
- `nobs::Int`: Number of observations
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels
"""
struct GregoryHansenResult{T<:AbstractFloat} <: AbstractUnitRootTest
    adf_statistic::T
    adf_pvalue::T
    zt_statistic::T
    zt_pvalue::T
    za_statistic::T
    za_pvalue::T
    adf_break::Int
    zt_break::Int
    za_break::Int
    model::Symbol
    n_regressors::Int
    adf_critical_values::Dict{Int,T}
    za_critical_values::Dict{Int,T}
    nobs::Int
    dates::Union{Nothing,Vector{String}}
end

GregoryHansenResult{T}(adf_statistic, adf_pvalue, zt_statistic, zt_pvalue, za_statistic, za_pvalue,
                       adf_break, zt_break, za_break, model, n_regressors,
                       adf_critical_values, za_critical_values, nobs) where {T<:AbstractFloat} =
    GregoryHansenResult{T}(adf_statistic, adf_pvalue, zt_statistic, zt_pvalue, za_statistic, za_pvalue,
                           adf_break, zt_break, za_break, model, n_regressors,
                           adf_critical_values, za_critical_values, nobs, nothing)

GregoryHansenResult(adf_statistic::T, adf_pvalue::T, zt_statistic::T, zt_pvalue::T,
                    za_statistic::T, za_pvalue::T, adf_break::Int, zt_break::Int,
                    za_break::Int, model::Symbol, n_regressors::Int,
                    adf_critical_values::Dict{Int,T}, za_critical_values::Dict{Int,T},
                    nobs::Int) where {T<:AbstractFloat} =
    GregoryHansenResult{T}(adf_statistic, adf_pvalue, zt_statistic, zt_pvalue, za_statistic, za_pvalue,
                           adf_break, zt_break, za_break, model, n_regressors,
                           adf_critical_values, za_critical_values, nobs, nothing)

# =============================================================================
# StatsAPI Interface for Unit Root Tests
# =============================================================================

# Common interface for all unit root tests
StatsAPI.nobs(r::ADFResult) = r.nobs
StatsAPI.nobs(r::KPSSResult) = r.nobs
StatsAPI.nobs(r::PPResult) = r.nobs
StatsAPI.nobs(r::ZAResult) = r.nobs
StatsAPI.nobs(r::NgPerronResult) = r.nobs
StatsAPI.nobs(r::JohansenResult) = r.nobs
StatsAPI.nobs(r::AndrewsResult) = r.nobs
StatsAPI.nobs(r::BaiPerronResult) = r.nobs
StatsAPI.nobs(r::PANICResult) = r.nobs
StatsAPI.nobs(r::PesaranCIPSResult) = r.nobs
StatsAPI.nobs(r::MoonPerronResult) = r.nobs
StatsAPI.nobs(r::FactorBreakResult) = r.nobs

StatsAPI.dof(r::ADFResult) = r.lags + (r.regression == :none ? 1 : r.regression == :constant ? 2 : 3)
StatsAPI.dof(r::KPSSResult) = r.regression == :constant ? 1 : 2
StatsAPI.dof(r::PPResult) = r.regression == :none ? 1 : r.regression == :constant ? 2 : 3
StatsAPI.dof(r::ZAResult) = r.lags + (r.regression == :constant ? 4 : r.regression == :trend ? 4 : 5)
StatsAPI.dof(r::NgPerronResult) = r.regression == :constant ? 1 : 2
StatsAPI.dof(r::JohansenResult) = r.lags
StatsAPI.dof(r::AndrewsResult) = r.n_params
StatsAPI.dof(r::BaiPerronResult) = r.n_breaks
StatsAPI.dof(r::PANICResult) = r.n_factors
StatsAPI.dof(r::PesaranCIPSResult) = r.lags + (r.deterministic == :none ? 1 : r.deterministic == :constant ? 2 : 3)
StatsAPI.dof(r::MoonPerronResult) = r.n_factors
StatsAPI.dof(r::FactorBreakResult) = r.n_factors

# pvalue - already stored in struct
StatsAPI.pvalue(r::ADFResult) = r.pvalue
StatsAPI.pvalue(r::KPSSResult) = r.pvalue
StatsAPI.pvalue(r::PPResult) = r.pvalue
StatsAPI.pvalue(r::ZAResult) = r.pvalue
# For NgPerron, return MZt p-value as primary (most commonly used)
StatsAPI.pvalue(r::NgPerronResult) = _ngperron_pvalue(r.MZt, r.regression, :MZt)
# For Johansen, return minimum trace p-value
StatsAPI.pvalue(r::JohansenResult) = minimum(r.trace_pvalues)
# Structural break tests
StatsAPI.pvalue(r::AndrewsResult) = r.pvalue
# For BaiPerron, return minimum of sup-F p-values (most significant break)
StatsAPI.pvalue(r::BaiPerronResult) = isempty(r.supf_pvalues) ? one(eltype(r.supf_stats)) : minimum(r.supf_pvalues)
# Panel unit root tests
StatsAPI.pvalue(r::PANICResult) = r.pooled_pvalue
StatsAPI.pvalue(r::PesaranCIPSResult) = r.pvalue
# For MoonPerron, return t_a p-value as primary
StatsAPI.pvalue(r::MoonPerronResult) = r.pvalue_a
StatsAPI.pvalue(r::FactorBreakResult) = r.pvalue

# New unit root test types
StatsAPI.nobs(r::FourierADFResult) = r.nobs
StatsAPI.nobs(r::FourierKPSSResult) = r.nobs
StatsAPI.nobs(r::DFGLSResult) = r.nobs
StatsAPI.nobs(r::LMUnitRootResult) = r.nobs
StatsAPI.nobs(r::ADF2BreakResult) = r.nobs
StatsAPI.nobs(r::GregoryHansenResult) = r.nobs

StatsAPI.dof(r::FourierADFResult) = r.lags + 4 + (r.regression == :trend ? 1 : 0)
StatsAPI.dof(r::FourierKPSSResult) = r.regression == :constant ? 3 : 4
StatsAPI.dof(r::DFGLSResult) = r.lags + 1 + (r.regression == :constant ? 1 : 2)
StatsAPI.dof(r::LMUnitRootResult) = r.lags + 1 +
    (r.breaks == 0 && r.regression == :level ? 0 : 1) +
    r.breaks * (r.regression == :both ? 2 : 1)
StatsAPI.dof(r::ADF2BreakResult) = r.lags + (r.model == :level ? 5 : 7)
StatsAPI.dof(r::GregoryHansenResult) = r.n_regressors

StatsAPI.pvalue(r::FourierADFResult) = r.pvalue
StatsAPI.pvalue(r::FourierKPSSResult) = r.pvalue
StatsAPI.pvalue(r::DFGLSResult) = r.pvalue
StatsAPI.pvalue(r::LMUnitRootResult) = r.pvalue
StatsAPI.pvalue(r::ADF2BreakResult) = r.pvalue
StatsAPI.pvalue(r::GregoryHansenResult) = r.adf_pvalue

# =============================================================================
# First-Generation Panel Unit Root Tests (EV-20, #428)
# LLC / IPS / Breitung / Fisher / Hadri. Cross-sectional-independence battery
# forming the standard panel unit-root test battery. Result structs below; the
# estimator functions live in src/teststat/{llc,ips,breitung_panel,fisher_panel,
# hadri}.jl and their show methods in src/teststat/show.jl (append-only blocks).
# LLC/IPS/Breitung/Fisher share the UNIT-ROOT null; Hadri flips it (STATIONARITY
# null) and is RIGHT-tailed.
# =============================================================================

"""
    LLCResult{T} <: AbstractUnitRootTest

Levin-Lin-Chu (2002) pooled panel unit root test result (unit-root null).

The bias-adjusted statistic `t*_δ` is asymptotically N(0,1); very negative
values reject H0 (panel unit root). See [`test_llc`](@ref).

# Fields
- `statistic::T`: bias-adjusted `t*_δ` (N(0,1) under H0)
- `pvalue::T`: left-tailed normal p-value
- `t_unadjusted::T`: unadjusted pooled t-statistic `t_δ`
- `delta::T`: pooled OLS coefficient `δ̂` (≈ ρ̂ − 1)
- `S_N::T`: mean long-run/short-run standard-deviation ratio S̄_N
- `mu_star::T`: LLC (2002) Table 2 mean adjustment at T̃
- `sigma_star::T`: LLC (2002) Table 2 standard-deviation adjustment at T̃
- `T_tilde::T`: adjusted per-unit sample T̃ = T − p̄ − 1
- `lags::Vector{Int}`: per-unit ADF augmentation lags
- `deterministic::Symbol`: `:none`, `:constant`, or `:trend`
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct LLCResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    t_unadjusted::T
    delta::T
    S_N::T
    mu_star::T
    sigma_star::T
    T_tilde::T
    lags::Vector{Int}
    deterministic::Symbol
    nobs::Int
    n_units::Int
end

"""
    IPSResult{T} <: AbstractUnitRootTest

Im-Pesaran-Shin (2003) `W_tbar` panel unit root test result (unit-root null).

Averages the per-unit ADF t-statistics and standardizes with the finite-sample
moments of IPS (2003, Table 3). `W_tbar` is asymptotically N(0,1); very negative
values reject H0. See [`test_ips`](@ref).

# Fields
- `statistic::T`: standardized `W_tbar` (N(0,1) under H0)
- `pvalue::T`: left-tailed normal p-value
- `tbar::T`: mean of the per-unit ADF t-statistics
- `individual_t::Vector{T}`: per-unit ADF t-statistics
- `E_mean::T`: averaged Table-3 E[t_iT]
- `V_mean::T`: averaged Table-3 Var[t_iT]
- `lags::Vector{Int}`: per-unit ADF augmentation lags
- `deterministic::Symbol`: `:constant` or `:trend`
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct IPSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    tbar::T
    individual_t::Vector{T}
    E_mean::T
    V_mean::T
    lags::Vector{Int}
    deterministic::Symbol
    nobs::Int
    n_units::Int
end

"""
    BreitungPanelResult{T} <: AbstractUnitRootTest

Breitung (2000) pooled panel unit root test result (unit-root null).

The `λ` statistic uses a bias-free forward-orthogonal-deviations construction, so
it needs no moment table — it is asymptotically N(0,1) under H0, with very
negative values rejecting. See [`test_breitung`](@ref).

# Fields
- `statistic::T`: Breitung `λ` (N(0,1) under H0)
- `pvalue::T`: left-tailed normal p-value
- `lags::Int`: prewhitening lag order p
- `deterministic::Symbol`: `:none`, `:constant`, or `:trend`
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct BreitungPanelResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    lags::Int
    deterministic::Symbol
    nobs::Int
    n_units::Int
end

"""
    FisherPanelResult{T} <: AbstractUnitRootTest

Fisher-type (Maddala-Wu 1999 / Choi 2001) combination panel unit root test
result (unit-root null). Combines per-unit ADF/PP p-values four ways.

# Fields
- `statistic::T`: primary combined statistic selected by `combine`
- `pvalue::T`: primary p-value selected by `combine`
- `P::T`: Maddala-Wu `P = −2Σln p_i ~ χ²(2N)` (upper-tailed)
- `P_pvalue::T`: p-value for `P`
- `Z::T`: Choi inverse-normal `Z = N^{-1/2}Σ Φ⁻¹(p_i) ~ N(0,1)`
- `Z_pvalue::T`: p-value for `Z`
- `Lstar::T`: Choi logit `L* ~ t(5N+4)`
- `Lstar_pvalue::T`: p-value for `Lstar`
- `Pm::T`: Choi modified `Pm ~ N(0,1)` (upper-tailed)
- `Pm_pvalue::T`: p-value for `Pm`
- `individual_pvalues::Vector{T}`: per-unit p-values
- `base::Symbol`: `:adf` or `:pp`
- `combine::Symbol`: `:mw`, `:choi`, `:logit`, or `:pm`
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct FisherPanelResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    P::T
    P_pvalue::T
    Z::T
    Z_pvalue::T
    Lstar::T
    Lstar_pvalue::T
    Pm::T
    Pm_pvalue::T
    individual_pvalues::Vector{T}
    base::Symbol
    combine::Symbol
    nobs::Int
    n_units::Int
end

"""
    HadriResult{T} <: AbstractUnitRootTest

Hadri (2000) LM panel STATIONARITY test result. Unlike the other four
first-generation tests, H0 is *stationarity* (trend/level stationary) and the
statistic is RIGHT-tailed: very positive `Z` rejects. See [`test_hadri`](@ref).

# Fields
- `statistic::T`: standardized `Z = √N(LM̄ − ξ)/ζ` (N(0,1) under H0)
- `pvalue::T`: right-tailed normal p-value
- `LM::T`: mean per-unit LM statistic LM̄
- `xi::T`: Hadri (2000) standardization mean constant ξ
- `zeta::T`: Hadri (2000) standardization scale constant ζ = √ζ²
- `hetero::Bool`: whether per-unit (heteroskedastic) σ̂² was used
- `deterministic::Symbol`: `:constant` or `:trend`
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct HadriResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    LM::T
    xi::T
    zeta::T
    hetero::Bool
    deterministic::Symbol
    nobs::Int
    n_units::Int
end

# --- StatsAPI interface (EV-20) ---
StatsAPI.nobs(r::LLCResult) = r.nobs
StatsAPI.nobs(r::IPSResult) = r.nobs
StatsAPI.nobs(r::BreitungPanelResult) = r.nobs
StatsAPI.nobs(r::FisherPanelResult) = r.nobs
StatsAPI.nobs(r::HadriResult) = r.nobs

StatsAPI.dof(r::LLCResult) = r.n_units
StatsAPI.dof(r::IPSResult) = r.n_units
StatsAPI.dof(r::BreitungPanelResult) = r.n_units
StatsAPI.dof(r::FisherPanelResult) = 2 * r.n_units
StatsAPI.dof(r::HadriResult) = r.n_units

StatsAPI.pvalue(r::LLCResult) = r.pvalue
StatsAPI.pvalue(r::IPSResult) = r.pvalue
StatsAPI.pvalue(r::BreitungPanelResult) = r.pvalue
StatsAPI.pvalue(r::FisherPanelResult) = r.pvalue
StatsAPI.pvalue(r::HadriResult) = r.pvalue

# =============================================================================
# Panel Cointegration Tests (EV-21, #429)
# Pedroni / Kao / Westerlund / Fisher-Johansen. All H0: no cointegration.
# =============================================================================

"""
    PedroniResult{T} <: AbstractUnitRootTest

Pedroni (1999, 2004) residual-based panel cointegration test result. Seven
statistics; **`panel-v` (index 1) is right-tailed**, the other six are
left-tailed. See [`test_pedroni`](@ref).

# Fields
- `names::Vector{String}`: the seven statistic names, in order
- `raw::Vector{T}`: raw (empirical) statistics
- `statistics::Vector{T}`: standardized `(raw − μ√N)/√v` (N(0,1) under H0)
- `pvalues::Vector{T}`: per-statistic p-values (right-tailed for `panel-v`, else left)
- `mu::Vector{T}`: Pedroni (1999) Table 2 mean moments μ for this `(trend, k)`
- `v::Vector{T}`: Pedroni (1999) Table 2 variance moments v for this `(trend, k)`
- `trend::Symbol`: `:none`, `:constant`, or `:trend`
- `n_regressors::Int`: number of regressors k
- `bandwidth::Int`: Newey-West bandwidth used for the residual LRVs
- `adf_lags::Int`: augmentation order of the parametric statistics
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct PedroniResult{T<:AbstractFloat} <: AbstractUnitRootTest
    names::Vector{String}
    raw::Vector{T}
    statistics::Vector{T}
    pvalues::Vector{T}
    mu::Vector{T}
    v::Vector{T}
    trend::Symbol
    n_regressors::Int
    bandwidth::Int
    adf_lags::Int
    nobs::Int
    n_units::Int
end

"""
    KaoResult{T} <: AbstractUnitRootTest

Kao (1999) residual-based panel cointegration test result (homogeneous
cointegrating vector). Five DF-type statistics, all N(0,1) and left-tailed. See
[`test_kao`](@ref).

# Fields
- `names::Vector{String}`: statistic names (`DFrho`, `DFt`, `DFrho_star`, `DFt_star`, `ADF`)
- `statistics::Vector{T}`: standardized statistics (N(0,1) under H0)
- `pvalues::Vector{T}`: left-tailed normal p-values
- `rho::T`: pooled AR(1) coefficient ρ̂ of the residuals
- `t_rho::T`: DF t-statistic for H0: ρ = 1
- `t_adf::T`: ADF t-statistic for H0: ρ = 1
- `sigma_v2::T`: short-run conditional variance σ̂²_ν
- `omega_v2::T`: long-run conditional variance ω̂²_ν
- `lags::Int`: ADF lag order p
- `kernel_lags::Int`: Bartlett bandwidth for ω̂²_ν
- `n_regressors::Int`: number of regressors k
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct KaoResult{T<:AbstractFloat} <: AbstractUnitRootTest
    names::Vector{String}
    statistics::Vector{T}
    pvalues::Vector{T}
    rho::T
    t_rho::T
    t_adf::T
    sigma_v2::T
    omega_v2::T
    lags::Int
    kernel_lags::Int
    n_regressors::Int
    nobs::Int
    n_units::Int
end

"""
    WesterlundResult{T} <: AbstractUnitRootTest

Westerlund (2007) ECM panel cointegration test result. Four statistics (`Gt`,
`Ga`, `Pt`, `Pa`), all N(0,1) and left-tailed. See [`test_westerlund`](@ref).

# Fields
- `names::Vector{String}`: `["Gt", "Ga", "Pt", "Pa"]`
- `raw::Vector{T}`: raw statistics
- `statistics::Vector{T}`: standardized Z-scores (N(0,1) under H0)
- `pvalues::Vector{T}`: asymptotic left-tailed p-values
- `bootstrap_pvalues::Vector{T}`: seeded-bootstrap p-values (`NaN` if `bootstrap == 0`)
- `trend::Symbol`: `:none`, `:constant`, or `:trend`
- `n_regressors::Int`: number of regressors k
- `lags::Int`: short-run lag order p
- `leads::Int`: short-run lead order q
- `lrwindow::Int`: Bartlett window for the long-run variances
- `bootstrap::Int`: number of bootstrap replications (0 ⇒ none)
- `seed::Int`: bootstrap RNG seed
- `nobs::Int`: time dimension T
- `n_units::Int`: cross-section dimension N
"""
struct WesterlundResult{T<:AbstractFloat} <: AbstractUnitRootTest
    names::Vector{String}
    raw::Vector{T}
    statistics::Vector{T}
    pvalues::Vector{T}
    bootstrap_pvalues::Vector{T}
    trend::Symbol
    n_regressors::Int
    lags::Int
    leads::Int
    lrwindow::Int
    bootstrap::Int
    seed::Int
    nobs::Int
    n_units::Int
end

"""
    FisherJohansenResult{T} <: AbstractUnitRootTest

Fisher-type (Maddala-Wu / Choi) combination of per-unit Johansen cointegration
tests. Combined trace and max-eigenvalue statistics per rank hypothesis. See
[`test_fisher_johansen`](@ref).

# Fields
- `ranks::Vector{Int}`: rank hypotheses tested (`0, 1, …, n-1`)
- `trace_statistics::Vector{T}`: combined trace statistic per rank
- `trace_pvalues::Vector{T}`: combined trace p-value per rank
- `max_statistics::Vector{T}`: combined max-eigenvalue statistic per rank
- `max_pvalues::Vector{T}`: combined max-eigenvalue p-value per rank
- `individual_trace_pvalues::Matrix{T}`: N×n per-unit trace p-values
- `individual_max_pvalues::Matrix{T}`: N×n per-unit max-eigenvalue p-values
- `combine::Symbol`: `:mw` (χ²) or `:choi` (Z)
- `deterministic::Symbol`: deterministic specification passed to per-unit Johansen tests
- `lags::Int`: per-unit VAR lag order
- `rank::Int`: estimated cointegration rank (first non-rejected combined trace test)
- `n_units::Int`: cross-section dimension N
- `n_series::Int`: number of series n
"""
struct FisherJohansenResult{T<:AbstractFloat} <: AbstractUnitRootTest
    ranks::Vector{Int}
    trace_statistics::Vector{T}
    trace_pvalues::Vector{T}
    max_statistics::Vector{T}
    max_pvalues::Vector{T}
    individual_trace_pvalues::Matrix{T}
    individual_max_pvalues::Matrix{T}
    combine::Symbol
    deterministic::Symbol
    lags::Int
    rank::Int
    n_units::Int
    n_series::Int
end

# =============================================================================
# Dumitrescu-Hurlin panel Granger non-causality test (EV-24, #432)
# =============================================================================

"""
    DumitrescuHurlinResult{T} <: AbstractUnitRootTest

Result from the Dumitrescu-Hurlin (2012) heterogeneous-panel Granger
non-causality test. See [`test_dh_causality`](@ref).

# Fields
- `Wbar::T`: average individual Wald statistic `W̄ = N⁻¹ Σ W_i` (χ²(p) convention)
- `Zbar::T`: asymptotic standardized statistic `Z̄` (right-tailed)
- `Zbar_pvalue::T`: right-tailed p-value for `Zbar`
- `Ztilde::T`: small-`T` standardized statistic `Z̃` (right-tailed)
- `Ztilde_pvalue::T`: right-tailed p-value for `Ztilde`
- `W_i::Vector{T}`: per-unit Wald statistics (retained units only)
- `p::Int`: lag order
- `N::Int`: number of units retained (satisfying `T_i > 2p+5`)
- `nobs::Int`: representative effective regression sample (mean `T_i`)
- `n_skipped::Int`: units dropped for insufficient observations
- `bootstrap::Int`: number of block-bootstrap replications (0 if none)
- `seed::Int`: bootstrap RNG seed
- `bootstrap_pvalue::T`: CSD-robust bootstrap p-value on `Z̄` (`NaN` if `bootstrap == 0`)
- `cause::Symbol`: candidate causal variable name
- `effect::Symbol`: candidate effect variable name
"""
struct DumitrescuHurlinResult{T<:AbstractFloat} <: AbstractUnitRootTest
    Wbar::T
    Zbar::T
    Zbar_pvalue::T
    Ztilde::T
    Ztilde_pvalue::T
    W_i::Vector{T}
    p::Int
    N::Int
    nobs::Int
    n_skipped::Int
    bootstrap::Int
    seed::Int
    bootstrap_pvalue::T
    cause::Symbol
    effect::Symbol
end

# --- StatsAPI interface (EV-21) ---
StatsAPI.nobs(r::PedroniResult) = r.nobs
StatsAPI.nobs(r::KaoResult) = r.nobs
StatsAPI.nobs(r::WesterlundResult) = r.nobs
StatsAPI.dof(r::PedroniResult) = r.n_units
StatsAPI.dof(r::KaoResult) = r.n_units
StatsAPI.dof(r::WesterlundResult) = r.n_units
StatsAPI.dof(r::FisherJohansenResult) = 2 * r.n_units
# Primary p-value aligned with the primary statistic displayed in show(r):
# Pedroni -> panel-ADF (index 4); Kao -> ADF (index end); Westerlund -> Gt (index 1).
StatsAPI.pvalue(r::PedroniResult) = r.pvalues[4]
StatsAPI.pvalue(r::KaoResult) = r.pvalues[end]
StatsAPI.pvalue(r::WesterlundResult) = r.pvalues[1]
StatsAPI.pvalue(r::FisherJohansenResult) = r.trace_pvalues[1]

# =============================================================================
# Residual-based / parameter-stability cointegration tests (EV-11)
# =============================================================================

"""
    EngleGrangerResult{T} <: AbstractUnitRootTest

Engle–Granger (1987) two-step residual-based cointegration test. `H₀`: no cointegration.

# Fields
- `statistic::T` — residual ADF `t`-statistic (`t` on `ρ` in `Δû_t = ρû_{t-1} + …`)
- `pvalue::T` — MacKinnon (1996/2010) cointegration-surface asymptotic p-value (`N = k+1`)
- `lags::Int` — augmenting lags used (or selected by IC)
- `regression::Symbol` — deterministic case (`:none`/`:constant`/`:trend`)
- `k::Int` — number of `I(1)` regressors
- `N::Int` — number of `I(1)` series (`= k+1`)
- `nobs::Int` — number of level observations
"""
struct EngleGrangerResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    lags::Int
    regression::Symbol
    k::Int
    N::Int
    nobs::Int
end

"""
    PhillipsOuliarisResult{T} <: AbstractUnitRootTest

Phillips–Ouliaris (1990) residual-based cointegration test. `H₀`: no cointegration.
Reports the `t`-ratio `Ẑ_t` (`statistic`/`pvalue`) and the normalized-bias `Ẑ_α`
(`z_alpha`/`z_alpha_pvalue`).

# Fields
- `statistic::T` — `Ẑ_t` (primary; studentized PP-style statistic)
- `pvalue::T` — `Ẑ_t` MacKinnon cointegration-surface p-value (`N = k+1`)
- `z_alpha::T` — `Ẑ_α` normalized-bias statistic
- `z_alpha_pvalue::T` — `Ẑ_α` p-value (Monte-Carlo `PO_ZA_CV` bracketing interpolation)
- `regression::Symbol` — deterministic case
- `kernel::Symbol` — HAC kernel used for the residual long-run variance
- `bandwidth::T` — resolved truncation-lag bandwidth
- `k::Int`, `N::Int`, `nobs::Int`
"""
struct PhillipsOuliarisResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    z_alpha::T
    z_alpha_pvalue::T
    regression::Symbol
    kernel::Symbol
    bandwidth::T
    k::Int
    N::Int
    nobs::Int
end

"""
    HansenInstabilityResult{T} <: AbstractUnitRootTest

Hansen (1992) `L_c` parameter-instability test for a cointegrating regression.
`H₀`: cointegration with stable coefficients (large `L_c` ⇒ reject).

# Fields
- `statistic::T` — `L_c` statistic
- `pvalue::T` — bracketing p-value from Monte-Carlo `HANSEN_LC_CV`
- `regression::Symbol` — deterministic case
- `trend::Symbol` — the underlying `CointRegModel` trend (`:none`/`:const`/`:linear`)
- `nparam::Int` — number of regression parameters `p = d+k`
- `k::Int` — number of `I(1)` regressors
- `nobs::Int`
"""
struct HansenInstabilityResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    regression::Symbol
    trend::Symbol
    nparam::Int
    k::Int
    nobs::Int
end

"""
    ParkAddedResult{T} <: AbstractUnitRootTest

Park (1990) `H(p, q)` added-superfluous-trends test. `H₀`: genuine cointegration
(`I(0)` errors); large `H` ⇒ reject in favour of a spurious regression.

# Fields
- `statistic::T` — `H(p, q)` Wald statistic (`~ χ²(q_add)` under `H₀`)
- `pvalue::T` — asymptotic `χ²(q_add)` upper-tail p-value
- `q_add::Int` — number of superfluous trends added (degrees of freedom)
- `base_order::Int` — highest deterministic-trend order already present (`p`)
- `regression::Symbol` — deterministic case
- `trend::Symbol` — underlying `CointRegModel` trend
- `k::Int`, `nobs::Int`
"""
struct ParkAddedResult{T<:AbstractFloat} <: AbstractUnitRootTest
    statistic::T
    pvalue::T
    q_add::Int
    base_order::Int
    regression::Symbol
    trend::Symbol
    k::Int
    nobs::Int
end

# --- StatsAPI interface (EV-11) ---
StatsAPI.nobs(r::EngleGrangerResult) = r.nobs
StatsAPI.nobs(r::PhillipsOuliarisResult) = r.nobs
StatsAPI.nobs(r::HansenInstabilityResult) = r.nobs
StatsAPI.nobs(r::ParkAddedResult) = r.nobs
StatsAPI.pvalue(r::EngleGrangerResult) = r.pvalue
StatsAPI.pvalue(r::PhillipsOuliarisResult) = r.pvalue
StatsAPI.pvalue(r::HansenInstabilityResult) = r.pvalue
StatsAPI.pvalue(r::ParkAddedResult) = r.pvalue
# --- StatsAPI interface (EV-24) ---
StatsAPI.nobs(r::DumitrescuHurlinResult) = r.nobs
StatsAPI.dof(r::DumitrescuHurlinResult) = r.N
# Primary p-value: the small-T Z̃ (recommended for finite panels).
StatsAPI.pvalue(r::DumitrescuHurlinResult) = r.Ztilde_pvalue

# =============================================================================
# EDF goodness-of-fit battery (EV-26, #434)
# KS / Lilliefors / Cramér–von Mises / Anderson–Darling / Watson against a
# specified or ML-estimated continuous distribution. Right-tailed: large
# statistic ⇒ reject the null of good fit. See [`test_edf`](@ref).
# =============================================================================

"""
    EDFTestResult{T} <: AbstractUnitRootTest

Result from the empirical-distribution-function goodness-of-fit battery
[`test_edf`](@ref). `H₀`: the data follow `dist`; `H₁`: they do not.

# Fields
- `test::Symbol`: EDF statistic — `:ks`, `:lilliefors`, `:cvm`, `:ad`, `:watson`
- `dist::Symbol`: null family (`:normal`, `:exponential`, `:logistic`, `:gumbel`, `:gamma`, `:weibull`, `:chisq`)
- `params::Symbol`: `:estimate` (ML-fit θ) or `:specified`
- `statistic::T`: the value compared to the critical values (modified statistic for the estimated-normal AD/CvM/Watson routes; raw EDF statistic otherwise)
- `raw_statistic::T`: the unmodified EDF statistic
- `pvalue::T`: p-value (`NaN` when no published null table exists for the requested estimated-parameter family)
- `nobs::Int`: number of observations
- `theta::Vector{T}`: fitted or specified distribution parameters
- `critical_values::Dict{Int,T}`: `Dict` of `1/5/10 (%) => critical value` (empty when unavailable)
- `case::String`: human-readable label of the null-distribution case used
"""
struct EDFTestResult{T<:AbstractFloat} <: AbstractUnitRootTest
    test::Symbol
    dist::Symbol
    params::Symbol
    statistic::T
    raw_statistic::T
    pvalue::T
    nobs::Int
    theta::Vector{T}
    critical_values::Dict{Int,T}
    case::String
end

# --- StatsAPI interface (EV-26) ---
StatsAPI.nobs(r::EDFTestResult) = r.nobs
StatsAPI.pvalue(r::EDFTestResult) = r.pvalue

# =============================================================================
# Variance-ratio / random-walk tests (EV-27, #435)
# =============================================================================

"""
    VarianceRatioResult{T} <: AbstractUnitRootTest

Result from [`test_variance_ratio`](@ref): Lo–MacKinlay (1988) overlapping variance
ratios with Chow–Denning (1993) joint testing, optional Wright (2000) rank/sign
statistics and Kim (2006) wild-bootstrap p-values. `H₀`: the level series is a
random walk (`VR(q) = 1` ∀ `q`).

# Fields
- `q::Vector{Int}` — aggregation values tested
- `vr::Vector{T}` — `VR(q)` (one per `q`)
- `z::Vector{T}` — homoskedastic `Z(q)` statistics (asymptotically `N(0,1)`)
- `z_star::Vector{T}` — heteroskedasticity-robust `Z*(q)` statistics
- `z_pvalue`, `z_star_pvalue::Vector{T}` — per-`q` two-sided asymptotic p-values
- `cd_stat`, `cd_pvalue::T` — Chow–Denning `max_q |Z(q)|` and its SMM-complement p-value
- `cd_star_stat`, `cd_star_pvalue::T` — robust Chow–Denning `max_q |Z*(q)|` + p-value
- `method::Symbol` — `:lomackinlay` or `:wright`
- `robust::Bool` — whether the robust branch is the reported primary
- `wright::Bool` — whether Wright statistics were computed
- `R1`, `R2`, `S1::Vector{T}` — Wright rank (`R1`/`R2`) and sign (`S1`) statistics (empty unless `wright`)
- `R1_pvalue`, `R2_pvalue`, `S1_pvalue::Vector{T}` — Wright simulated-null two-sided p-values
- `bootstrap::Int` — number of Kim (2006) wild-bootstrap replications (`0` = none)
- `boot_weights::Symbol` — `:rademacher` or `:normal`
- `seed::Int` — wild-bootstrap RNG seed
- `z_star_boot_pvalue::Vector{T}` — per-`q` wild-bootstrap p-values (empty if none)
- `cd_boot_pvalue::T` — Chow–Denning wild-bootstrap p-value (`NaN` if none)
- `nobs::Int` — number of level observations
"""
struct VarianceRatioResult{T<:AbstractFloat} <: AbstractUnitRootTest
    q::Vector{Int}
    vr::Vector{T}
    z::Vector{T}
    z_star::Vector{T}
    z_pvalue::Vector{T}
    z_star_pvalue::Vector{T}
    cd_stat::T
    cd_pvalue::T
    cd_star_stat::T
    cd_star_pvalue::T
    method::Symbol
    robust::Bool
    wright::Bool
    R1::Vector{T}
    R2::Vector{T}
    S1::Vector{T}
    R1_pvalue::Vector{T}
    R2_pvalue::Vector{T}
    S1_pvalue::Vector{T}
    bootstrap::Int
    boot_weights::Symbol
    seed::Int
    z_star_boot_pvalue::Vector{T}
    cd_boot_pvalue::T
    nobs::Int
end

# --- StatsAPI interface (EV-27) ---
StatsAPI.nobs(r::VarianceRatioResult) = r.nobs
StatsAPI.dof(r::VarianceRatioResult) = length(r.q)
# Primary p-value: the reported Chow–Denning joint test (robust unless robust=false).
StatsAPI.pvalue(r::VarianceRatioResult) = r.robust ? r.cd_star_pvalue : r.cd_pvalue

# =============================================================================
# BDS independence test (Brock-Dechert-Scheinkman-LeBaron 1996) — EV-28 (#436)
# =============================================================================

"""
    BDSResult{T} <: AbstractUnitRootTest

Result of the Brock-Dechert-Scheinkman-LeBaron (BDS) test for iid/independence.
The statistic `w_m = √T (C_m(ε) − C_1(ε)^m) / σ_m(ε) → N(0,1)` is reported for
each embedding dimension `m` and distance threshold `ε` (a table with one row per
`(m, ε)` pair). Two-sided p-values (departures from iid in either direction reject).

# Fields
- `m::Vector{Int}`: embedding dimensions tested (rows of the statistic table).
- `eps::Vector{T}`: distance thresholds `ε` (columns; `ε = eps_frac · sd`).
- `eps_frac::Vector{T}`: the `ε`-multipliers of the sample sd.
- `sd::T`: sample standard deviation of the input series.
- `statistic::Matrix{T}`: `w_m` statistics, `length(m) × length(eps)`.
- `pvalue::Matrix{T}`: asymptotic two-sided N(0,1) p-values, same shape.
- `boot_pvalue::Matrix{T}`: permutation-bootstrap p-values (`NaN` if `bootstrap==0`).
- `C::Matrix{T}`: correlation integrals `C_m(ε)`, same shape (diagnostic).
- `nobs::Int`: series length `T`.
- `small_sample::Bool`: `true` when `T < 200` (asymptotic distribution unreliable).
- `bootstrap::Int`: number of permutation replications (0 = none).
- `seed::Int`: RNG seed used for the bootstrap.
"""
struct BDSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    m::Vector{Int}
    eps::Vector{T}
    eps_frac::Vector{T}
    sd::T
    statistic::Matrix{T}
    pvalue::Matrix{T}
    boot_pvalue::Matrix{T}
    C::Matrix{T}
    nobs::Int
    small_sample::Bool
    bootstrap::Int
    seed::Int
end

# --- StatsAPI interface (EV-28) ---
StatsAPI.nobs(r::BDSResult) = r.nobs
# Primary p-value: the most significant cell of the (m, ε) table.
StatsAPI.pvalue(r::BDSResult) = minimum(r.pvalue)
# Equality-of-distribution + rank-correlation "Basic statistics" battery
# (EV-34, #442). Both result types subtype StatsAPI.HypothesisTest directly.
# =============================================================================

"""
    EqualityTestResult{T} <: StatsAPI.HypothesisTest

Result of a grouped equality-of-distribution test ([`test_equality`](@ref),
[`test_t`](@ref), [`test_anova`](@ref)).

# Fields
- `test_name::Symbol`: e.g. `:two_sample_t`, `:welch_t`, `:anova`, `:welch_anova`, `:mann_whitney`, `:wilcoxon_signed_rank`, `:kruskal_wallis`, `:van_der_waerden`, `:median_chisq`, `:variance_f`, `:bartlett`, `:levene`, `:brown_forsythe`, `:siegel_tukey`
- `statistic::T`: the reported statistic (t / F / U / V / H / χ² / rank sum)
- `pvalue::T`: two-sided p-value
- `df1::T`: degrees of freedom (numerator df for F; χ²/t df; fractional for Welch)
- `df2::T`: denominator df for F tests, `NaN` otherwise
- `n_groups::Int`: number of groups
- `group_sizes::Vector{Int}`: per-group sample sizes
- `exact::Bool`: whether the exact null (vs an asymptotic approximation) was used
- `detail::String`: method annotation (pooled/Welch, tie-corrected, …)
"""
struct EqualityTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    test_name::Symbol
    statistic::T
    pvalue::T
    df1::T
    df2::T
    n_groups::Int
    group_sizes::Vector{Int}
    exact::Bool
    detail::String
end

"""
    CorTestResult{T} <: StatsAPI.HypothesisTest

Result of a rank/association test ([`test_cor`](@ref)).

# Fields
- `method::Symbol`: `:pearson`, `:spearman`, or `:kendall`
- `estimate::T`: the coefficient (`r`, `ρ`, or `τ_a`/`τ_b`)
- `statistic::T`: test statistic (`t`, `S`, `z`, or concordant count `T`)
- `pvalue::T`: two-sided p-value
- `n::Int`: number of paired observations
- `df::T`: `n − 2` for Pearson/Spearman, `NaN` for Kendall
- `ci_lower::T`: lower bound of the Fisher-z CI (Pearson only; `NaN` otherwise)
- `ci_upper::T`: upper bound of the Fisher-z CI (Pearson only; `NaN` otherwise)
- `exact::Bool`: whether the exact null was used
- `detail::String`: method annotation
- `conf_level::T`: confidence level for the Fisher-z CI (`1 - alpha` by default)
"""
struct CorTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    method::Symbol
    estimate::T
    statistic::T
    pvalue::T
    n::Int
    df::T
    ci_lower::T
    ci_upper::T
    exact::Bool
    detail::String
    conf_level::T
end

# --- StatsAPI interface (EV-34) ---
StatsAPI.nobs(r::EqualityTestResult) = sum(r.group_sizes)
StatsAPI.pvalue(r::EqualityTestResult) = r.pvalue
StatsAPI.dof(r::EqualityTestResult) = r.df1
StatsAPI.nobs(r::CorTestResult) = r.n
StatsAPI.pvalue(r::CorTestResult) = r.pvalue

# =============================================================================
# Explosive / rational-bubble detection (EV-30, #438)
# SADF (Phillips-Wu-Yu 2011) / GSADF (Phillips-Shi-Yu 2015). RIGHT-TAILED:
# rejection of the unit-root null (in favour of a mildly explosive root) is
# `statistic > critical_value`, using UPPER null quantiles. Estimator functions
# live in src/teststat/bubble.jl; show in src/teststat/show.jl; plot in
# src/plotting/teststat.jl.
# =============================================================================

"""
    BubbleResult{T} <: AbstractUnitRootTest

Result of a sup-ADF explosive-behaviour test ([`test_sadf`](@ref) /
[`test_gsadf`](@ref)). **Right-tailed**: reject the unit-root null for a large
statistic using upper simulated critical values.

# Fields
- `kind::Symbol`: `:sadf` (fixed-start) or `:gsadf` (double-sup)
- `statistic::T`: the sup statistic (SADF or GSADF)
- `pvalue::T`: right-tailed MC p-value (fraction of null draws ≥ statistic)
- `critical_values::Dict{Int,T}`: simulated upper CVs at percent keys `10/5/1`
- `bsadf::Vector{T}`: the r₂-indexed date-stamping sequence (backward sup-ADF for `:gsadf`; fixed-start recursive ADF for `:sadf`)
- `cv_seq::Vector{T}`: per-r₂ 95% critical-value sequence (same length as `bsadf`)
- `r2_index::Vector{Int}`: the level index of `y` for each sequence position
- `episodes::Vector{Tuple{Int,Int}}`: stamped bubble `(start, end)` index pairs
- `r0::T`: minimum window fraction actually used
- `adflag::Int`: augmenting-lag order of the window ADF regressions
- `cv_method::Symbol`: `:asymptotic` or `:wildboot`
- `mc_reps::Int`: null Monte-Carlo replications
- `nobs::Int`: sample length T
- `dates::Union{Nothing,Vector{String}}`: optional observation date labels
"""
struct BubbleResult{T<:AbstractFloat} <: AbstractUnitRootTest
    kind::Symbol
    statistic::T
    pvalue::T
    critical_values::Dict{Int,T}
    bsadf::Vector{T}
    cv_seq::Vector{T}
    r2_index::Vector{Int}
    episodes::Vector{Tuple{Int,Int}}
    r0::T
    adflag::Int
    cv_method::Symbol
    mc_reps::Int
    nobs::Int
    dates::Union{Nothing,Vector{String}}
end

BubbleResult{T}(kind, statistic, pvalue, critical_values, bsadf, cv_seq,
                r2_index, episodes, r0, adflag, cv_method, mc_reps, nobs) where {T<:AbstractFloat} =
    BubbleResult{T}(kind, statistic, pvalue, critical_values, bsadf, cv_seq,
                    r2_index, episodes, r0, adflag, cv_method, mc_reps, nobs, nothing)

BubbleResult(kind::Symbol, statistic::T, pval::T, critical_values::Dict{Int,T},
             bsadf::Vector{T}, cv_seq::Vector{T}, r2_index::Vector{Int},
             episodes::Vector{Tuple{Int,Int}}, r0::T, adflag::Int,
             cv_method::Symbol, mc_reps::Int, nobs::Int) where {T<:AbstractFloat} =
    BubbleResult{T}(kind, statistic, pval, critical_values, bsadf, cv_seq,
                    r2_index, episodes, r0, adflag, cv_method, mc_reps, nobs, nothing)

# --- StatsAPI interface (EV-30) ---
StatsAPI.nobs(r::BubbleResult) = r.nobs
StatsAPI.pvalue(r::BubbleResult) = r.pvalue
StatsAPI.dof(r::BubbleResult) = r.adflag + 2
# Seasonal unit roots (HEGY) + ERS point-optimal test (EV-29, #437)
# HEGYResult renders a frequency-by-frequency table (zero / Nyquist / harmonic
# pairs). ERSResult is the standalone point-optimal P_T (the same statistic that
# also lives inside DFGLSResult.pt_statistic). Estimators in teststat/hegy.jl and
# teststat/dfgls.jl; show methods in teststat/show.jl.
# =============================================================================

"""
    HEGYResult{T} <: AbstractUnitRootTest

Hylleberg-Engle-Granger-Yoo (1990, quarterly) / Beaulieu-Miron (1993, monthly)
seasonal unit-root test result. H₀ at each frequency: a unit root is present.

# Fields
- `frequency::Int`: data periodicity (`4` quarterly, `12` monthly)
- `deterministic::Symbol`: deterministic case (e.g. `:const_trend_seas`)
- `lags::Int`: number of augmenting lags of Δ_s y
- `pi_coefs::Vector{T}`: the π coefficients (`π₁, π₂, …`)
- `t_zero::T`: t(π₁): zero-frequency statistic (left-tailed)
- `t_nyquist::T`: t(π₂): Nyquist (π) statistic (left-tailed)
- `t_zero_cv::Dict{Int,T}`: zero-frequency (1%, 5%, 10%) critical values
- `t_nyquist_cv::Dict{Int,T}`: Nyquist (1%, 5%, 10%) critical values
- `pair_freqs::Vector{T}`: angular frequencies of the harmonic pairs (radians)
- `pair_F::Vector{T}`: joint F statistic for each conjugate pair (right-tailed)
- `pair_F_cv::Dict{Int,T}`: common (1%, 5%, 10%) paired-F critical values
- `F_seasonal::T`: joint F over all seasonal frequencies (Nyquist + pairs)
- `F_all::T`: joint F over all frequencies (zero + seasonal)
- `nobs::Int`: effective observations in the auxiliary regression
"""
struct HEGYResult{T<:AbstractFloat} <: AbstractUnitRootTest
    frequency::Int
    deterministic::Symbol
    lags::Int
    pi_coefs::Vector{T}
    t_zero::T
    t_nyquist::T
    t_zero_cv::Dict{Int,T}
    t_nyquist_cv::Dict{Int,T}
    pair_freqs::Vector{T}
    pair_F::Vector{T}
    pair_F_cv::Dict{Int,T}
    F_seasonal::T
    F_all::T
    nobs::Int
end

"""
    ERSResult{T} <: AbstractUnitRootTest

Elliott-Rothenberg-Stock (1996) feasible point-optimal `P_T` test result.
Small `P_T` rejects the unit-root null.

# Fields
- `P_T::T`: feasible point-optimal statistic
- `pvalue::T`: interpolated p-value
- `regression::Symbol`: `:constant` (demean) or `:trend` (detrend)
- `critical_values::Dict{Int,T}`: (1%, 5%, 10%) critical values (ERS 1996, Table 1)
- `nobs::Int`: number of observations
"""
struct ERSResult{T<:AbstractFloat} <: AbstractUnitRootTest
    P_T::T
    pvalue::T
    regression::Symbol
    critical_values::Dict{Int,T}
    nobs::Int
end

# --- StatsAPI interface (EV-29) ---
StatsAPI.nobs(r::HEGYResult) = r.nobs
# Primary p-value: interpolate the zero-frequency t on its own CVs (left tail).
StatsAPI.pvalue(r::HEGYResult) = _ers_pt_pvalue(r.t_zero, r.t_zero_cv)
function StatsAPI.dof(r::HEGYResult)
    n_det = if r.deterministic === :none
        0
    elseif r.deterministic === :const
        1
    elseif r.deterministic === :const_trend
        2
    elseif r.deterministic === :const_seas
        r.frequency
    else  # :const_trend_seas
        r.frequency + 1
    end
    return n_det + length(r.pi_coefs) + r.lags
end
StatsAPI.nobs(r::ERSResult) = r.nobs
StatsAPI.pvalue(r::ERSResult) = r.pvalue
StatsAPI.dof(r::ERSResult) = r.regression == :constant ? 1 : 2
