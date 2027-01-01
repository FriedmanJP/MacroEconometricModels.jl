# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for Vector Error Correction Models (VECM).
"""

# =============================================================================
# VECM Model
# =============================================================================

"""
    VECMModel{T} <: AbstractVARModel

Vector Error Correction Model estimated via Johansen MLE or Engle-Granger two-step.

The VECM representation:
    ΔYₜ = αβ'Yₜ₋₁ + Γ₁ΔYₜ₋₁ + ... + Γₚ₋₁ΔYₜ₋ₚ₊₁ + μ + uₜ

where Π = αβ' is the long-run matrix (n × n, rank r), α (n × r) are adjustment
speeds, and β (n × r) are cointegrating vectors.

# Fields
- `Y`: Original data in levels (T_obs × n)
- `p`: Underlying VAR order (VECM has p-1 lagged differences)
- `rank`: Cointegrating rank r
- `alpha`: Adjustment coefficients (n × r)
- `beta`: Cointegrating vectors (n × r), Phillips-normalized
- `Pi`: Long-run matrix αβ' (n × n)
- `Gamma`: Short-run dynamics [Γ₁, ..., Γₚ₋₁]
- `mu`: Intercept (n)
- `U`: Residuals (T_eff × n)
- `Sigma`: Residual covariance (n × n)
- `aic`, `bic`, `hqic`: Information criteria
- `loglik`: Log-likelihood
- `deterministic`: `:none`, `:constant`, `:unrestricted_constant`, `:trend`, or `:unrestricted_trend`
- `method`: `:johansen` or `:engle_granger`
- `johansen_result`: Johansen test result (if applicable)
- `varnames`: Names of the `n` endogenous variables (`Vector{String}`)
- `dates`: Optional observation date labels (`Union{Nothing,Vector{String}}`)
- `trend`: Linear trend coefficients in differences (`Vector{T}`, length `n`; equals `α τ_c` in Case 4 `:trend`, unrestricted `δ` in Case 5 `:unrestricted_trend`, zeros in Cases 1–3)
"""
struct VECMModel{T<:AbstractFloat} <: AbstractVARModel
    Y::Matrix{T}
    p::Int
    rank::Int
    alpha::Matrix{T}
    beta::Matrix{T}
    Pi::Matrix{T}
    Gamma::Vector{Matrix{T}}
    mu::Vector{T}
    U::Matrix{T}
    Sigma::Matrix{T}
    aic::T
    bic::T
    hqic::T
    loglik::T
    deterministic::Symbol
    method::Symbol
    johansen_result::Union{Nothing,JohansenResult{T}}
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}
    trend::Vector{T}
end

# Backward-compatible constructors (pre-RPT-03 dates field & pre-trend field).
VECMModel{T}(Y, p, rank, alpha, beta, Pi, Gamma, mu, U, Sigma,
             aic, bic, hqic, loglik, deterministic, method, johansen_result,
             varnames) where {T<:AbstractFloat} =
    VECMModel{T}(Y, p, rank, alpha, beta, Pi, Gamma, mu, U, Sigma,
                 aic, bic, hqic, loglik, deterministic, method, johansen_result,
                 varnames, nothing, zeros(T, size(Y, 2)))

VECMModel{T}(Y, p, rank, alpha, beta, Pi, Gamma, mu, U, Sigma,
             aic, bic, hqic, loglik, deterministic, method, johansen_result,
             varnames, dates) where {T<:AbstractFloat} =
    VECMModel{T}(Y, p, rank, alpha, beta, Pi, Gamma, mu, U, Sigma,
                 aic, bic, hqic, loglik, deterministic, method, johansen_result,
                 varnames, dates, zeros(T, size(Y, 2)))

function Base.getproperty(m::VECMModel, s::Symbol)
    if s === :eigenvalues
        joh = getfield(m, :johansen_result)
        joh === nothing && throw(ArgumentError(
            "VECMModel estimated without Johansen MLE has no eigenvalues"
        ))
        return joh.eigenvalues
    end
    return getfield(m, s)
end

function Base.propertynames(m::VECMModel, private::Bool=false)
    return (fieldnames(typeof(m))..., :eigenvalues)
end

# =============================================================================
# Accessors
# =============================================================================

nvars(m::VECMModel) = size(m.Y, 2)
nlags(m::VECMModel) = m.p
effective_nobs(m::VECMModel) = size(m.U, 1)
function ncoefs(m::VECMModel)
    case, _ = _parse_deterministic(m.deterministic)
    # Per-equation unrestricted regressor count matching Johansen (1995) Cases 1-5:
    # Case 1/2: 0 unrestricted dets; Case 3/4: 1 (const); Case 5: 2 (const + trend).
    k_det = case ∈ (3, 4) ? 1 : (case == 5 ? 2 : 0)
    return m.rank + nvars(m) * (m.p - 1) + k_det
end

"""
    cointegrating_rank(m::VECMModel) -> Int

Return the cointegrating rank ``r \\in \\{0, \\dots, n\\}`` of an estimated [`VECMModel`](@ref),
equal to the number of stationary cointegrating relations in ``\\Pi = \\alpha \\beta'``.

# Arguments
- `m::VECMModel`: Estimated Vector Error Correction Model.

# Returns
- `Int`: Cointegrating rank `m.rank`.
"""
cointegrating_rank(m::VECMModel) = m.rank
varnames(m::VECMModel) = m.varnames

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::VECMModel{T}) where {T}
    if get(io, :compact, false)
        print(io, "VECMModel{$T}(n=$(nvars(m)), p=$(m.p), rank=$(m.rank))")
        return
    end
    p_diff = m.p - 1
    T_obs = size(m.Y, 1)
    left = Pair[
        "Endogenous variables"  => join(m.varnames, ", "),
        "VAR order (p)"         => m.p,
        "Lagged differences"    => p_diff,
        "Cointegrating rank"    => m.rank,
        "Sample (adjusted)"     => _sample_span_str(m.dates, m.p, T_obs),
        "Included observations" => effective_nobs(m),
        "Deterministic"         => string(m.deterministic),
        "Method"                => string(m.method),
    ]
    right = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=2),
        "AIC"            => _fmt(m.aic; digits=2),
        "BIC"            => _fmt(m.bic; digits=2),
        "HQIC"           => _fmt(m.hqic; digits=2),
    ]
    _estimation_header(io, "VECM($(p_diff)) — Rank $(m.rank)", left, right)
end

# =============================================================================
# VECMForecast
# =============================================================================

"""
    VECMForecast{T}

Forecast result from a VECM, preserving cointegrating relationships.

# Fields
- `levels`: Forecasts in levels (h × n)
- `differences`: Forecasts in first differences (h × n)
- `ci_lower`, `ci_upper`: Confidence interval bounds in levels (h × n)
- `horizon`: Forecast horizon
- `ci_method`: CI method used (`:none`, `:bootstrap`, `:simulation`)
- `conf_level`: Confidence level for CIs (e.g., 0.95)
- `varnames`: Names of the forecasted variables (`Vector{String}`)
- `dates`: Optional historical observation date labels (`Union{Nothing,Vector{String}}`)
"""
struct VECMForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    levels::Matrix{T}
    differences::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    horizon::Int
    ci_method::Symbol
    conf_level::T
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}
end

VECMForecast{T}(levels, differences, ci_lower, ci_upper, horizon, ci_method, conf_level, varnames) where {T} =
    VECMForecast{T}(levels, differences, ci_lower, ci_upper, horizon, ci_method, conf_level, varnames, nothing)

VECMForecast(levels::Matrix{T}, differences::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
             horizon::Int, ci_method::Symbol, conf_level::T, varnames::Vector{String}) where {T<:AbstractFloat} =
    VECMForecast{T}(levels, differences, ci_lower, ci_upper, horizon, ci_method, conf_level, varnames, nothing)

# VECMForecast stores its point forecast in `.levels`, not `.forecast`
point_forecast(f::VECMForecast) = f.levels

function Base.show(io::IO, f::VECMForecast{T}) where {T}
    h, n = size(f.levels)
    has_ci = f.ci_method != :none
    ci_pct = has_ci ? _ci_pct(f.conf_level) : 0
    left = Pair[
        "Horizon"   => f.horizon,
        "Variables" => n,
    ]
    right = Pair[
        "CI method"   => string(f.ci_method),
        "Conf. level" => has_ci ? "$(ci_pct)%" : "—",
    ]
    _estimation_header(io, "VECM Forecast", left, right)

    for j in 1:n
        _forecast_horizon_table(io, "$(f.varnames[j]) (levels)", 1:h, @view(f.levels[:, j]);
            lower = has_ci ? @view(f.ci_lower[:, j]) : nothing,
            upper = has_ci ? @view(f.ci_upper[:, j]) : nothing,
            conf_level = f.conf_level,
            point_label = "Level",
            digits = 4)
    end
end

# =============================================================================
# VECMGrangerResult
# =============================================================================

"""
    VECMGrangerResult{T}

VECM Granger causality test result with short-run, long-run, and strong (joint) tests.

# Fields
- `short_run_stat`, `short_run_pvalue`, `short_run_df`: Wald test on Γ coefficients
- `long_run_stat`, `long_run_pvalue`, `long_run_df`: Wald test on α (error correction)
- `strong_stat`, `strong_pvalue`, `strong_df`: Joint test
- `cause_var`, `effect_var`: Variable indices
"""
struct VECMGrangerResult{T<:AbstractFloat}
    short_run_stat::T
    short_run_pvalue::T
    short_run_df::Int
    long_run_stat::T
    long_run_pvalue::T
    long_run_df::Int
    strong_stat::T
    strong_pvalue::T
    strong_df::Int
    cause_var::Int
    effect_var::Int
end

function Base.show(io::IO, g::VECMGrangerResult{T}) where {T}
    spec_data = Any[
        "Null hypothesis (H₀)" "Var $(g.cause_var) does not Granger-cause Var $(g.effect_var)";
        "Alternative (H₁)"     "Var $(g.cause_var) Granger-causes Var $(g.effect_var)"
    ]
    _pretty_table(io, spec_data;
        title = "VECM Granger Causality: Var $(g.cause_var) → Var $(g.effect_var)",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    rows = (
        ("Short-run (Γ)",  g.short_run_stat, g.short_run_df, g.short_run_pvalue),
        ("Long-run (α)",   g.long_run_stat,  g.long_run_df,  g.long_run_pvalue),
        ("Strong (joint)", g.strong_stat,    g.strong_df,    g.strong_pvalue),
    )
    data = Matrix{Any}(undef, 3, 5)
    for (i, (lbl, stat, df, pval)) in enumerate(rows)
        stars = _significance_stars(pval)
        data[i, 1] = lbl
        data[i, 2] = isempty(stars) ? _fmt(stat) : string(_fmt(stat), " ", stars)
        data[i, 3] = df
        data[i, 4] = _format_pvalue(pval)
        data[i, 5] = _graded_test_conclusion(pvalue=pval)
    end
    _pretty_table(io, data;
        title = "Results",
        column_labels = ["Test", "Wald χ²", "df", "P-value", "Conclusion"],
        alignment = [:l, :r, :r, :r, :l],
    )
    _show_note(io, "*** p<0.01, ** p<0.05, * p<0.10")
end

# =============================================================================
# VECMRestrictionTest  (EV-38 / #446)
# =============================================================================

"""
    VECMRestrictionTest{T}

Johansen likelihood-ratio test of a linear restriction on the cointegrating
structure (β and/or α) of an estimated [`VECMModel`](@ref).

The statistic compares the restricted and unrestricted reduced-rank likelihoods,

    LR = T Σ_{i=1}^{r} ln[(1 − λ*_i)/(1 − λ_i)]        (β / α restrictions)

where `λ_i` are the unrestricted eigenvalues and `λ*_i` the eigenvalues of the
transformed eigenproblem, distributed asymptotically `χ²(df)` under H₀.

# Fields
- `kind`: `:beta`, `:alpha`, `:weak_exogeneity`, `:known_beta`, or `:joint`
- `lr_stat`: LR test statistic
- `df`: χ² degrees of freedom
- `pvalue`: asymptotic p-value
- `rank`: cointegrating rank r
- `description`: human-readable restriction description
- `beta_restricted`: re-normalized β under H₀ (n × r)
- `beta_unrestricted`: β of the input model (n × r)
- `eigenvalues_restricted`: restricted eigenvalues λ*₁,…,λ*_r (empty for `:joint`)
- `eigenvalues_unrestricted`: unrestricted eigenvalues λ₁,…,λ_r
- `converged`: whether estimation converged (always `true` for closed-form tests;
  reflects the switching-algorithm status for `:joint`)
- `restricted_model`: re-estimated [`VECMModel`](@ref) imposing H₀, so downstream
  `irf`/`fevd`/`historical_decomposition` run on the restricted system
"""
struct VECMRestrictionTest{T<:AbstractFloat}
    kind::Symbol
    lr_stat::T
    df::Int
    pvalue::T
    rank::Int
    description::String
    beta_restricted::Matrix{T}
    beta_unrestricted::Matrix{T}
    eigenvalues_restricted::Vector{T}
    eigenvalues_unrestricted::Vector{T}
    converged::Bool
    restricted_model::VECMModel{T}
end

function Base.show(io::IO, res::VECMRestrictionTest{T}) where {T}
    _hypothesis_test_table(io, "VECM Restriction Test — $(res.description)";
        h0 = res.description,
        h1 = "Restriction on cointegrating structure violated",
        spec_rows = Pair{String,Any}[
            "Restriction type" => string(res.kind),
            "Cointegrating rank" => res.rank,
            "Converged" => _yesno(res.converged),
        ],
        statistic = res.lr_stat,
        stat_label = "LR χ² statistic",
        dist_label = "χ²($(res.df))",
        pvalue = res.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => res.df,
        ],
        reject_direction = :greater,
    )
end
