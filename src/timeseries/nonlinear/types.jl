# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for nonlinear time series models (`src/nonlinear/`).

This file defines the shared result types for the nonlinear module. The module
scaffold (this file + `threshold.jl`) is created by EV-05 and extended by later
smooth-transition (STAR) and Markov-switching models. All concrete model types
subtype [`AbstractNonlinearTSModel`](@ref) (declared in `src/core/types.jl`).
"""

# =============================================================================
# Hansen (1996) linearity test result
# =============================================================================

"""
    HansenLinearityTest{T}

Result of Hansen's (1996) sup-LM / sup-Wald test of linearity against a
two-regime threshold alternative, with fixed-regressor-bootstrap p-values.

The null H₀: β₁ = β₂ (a linear model) is tested against the threshold
alternative. Because the threshold γ is unidentified under the null (the Davies
problem), the asymptotic distribution is nonstandard; p-values come from the
fixed-regressor bootstrap of Hansen (1996), not a χ² approximation.

# Fields
- `sup_lm::T`: sup over γ of the heteroskedasticity-robust LM statistic.
- `sup_wald::T`: sup over γ of the Wald (F-type) statistic `n·(S₀−S(γ))/S(γ)`.
- `pvalue_lm::T`: fixed-regressor-bootstrap p-value for `sup_lm`.
- `pvalue_wald::T`: fixed-regressor-bootstrap p-value for `sup_wald`.
- `gamma_sup::T`: threshold value attaining `sup_lm`.
- `reps::Int`: number of bootstrap replications.
- `trim::T`: trimming fraction used for the γ grid.
- `n_grid::Int`: number of threshold candidates searched.
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.

# Constructors
- `HansenLinearityTest{T}(...; manifest=nothing)`: constructs a `HansenLinearityTest` with optional keyword `manifest::Union{ReproManifest,Nothing}=nothing`.
"""
struct HansenLinearityTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    sup_lm::T
    sup_wald::T
    pvalue_lm::T
    pvalue_wald::T
    gamma_sup::T
    reps::Int
    trim::T
    n_grid::Int
    manifest::Union{ReproManifest,Nothing}
end

HansenLinearityTest{T}(sup_lm, sup_wald, pvalue_lm, pvalue_wald, gamma_sup, reps, trim,
                       n_grid; manifest=nothing) where {T<:AbstractFloat} =
    HansenLinearityTest{T}(sup_lm, sup_wald, pvalue_lm, pvalue_wald, gamma_sup, reps, trim,
                           n_grid, manifest)

function Base.show(io::IO, t::HansenLinearityTest{T}) where {T}
    spec = Any[
        "Sup-LM statistic"   _fmt(t.sup_lm);
        "  p-value (boot)"   _format_pvalue(t.pvalue_lm);
        "Sup-Wald statistic" _fmt(t.sup_wald);
        "  p-value (boot)"   _format_pvalue(t.pvalue_wald);
        "Threshold γ̂ (sup)"  _fmt(t.gamma_sup);
        "Bootstrap reps"     t.reps;
        "Trimming / grid"    "$(_fmt(t.trim; digits=2)) / $(t.n_grid)";
    ]
    _pretty_table(io, spec;
        title = "Hansen (1996) Linearity Test",
        column_labels = ["", "Value"],
        alignment = [:l, :r])
    _manifest_footer(io, t.manifest)
end

report(t::HansenLinearityTest; repro::Bool=false) = report(stdout, t; repro=repro)
report(io::IO, t::HansenLinearityTest; repro::Bool=false) = (show(IOContext(io, :repro => repro), t); nothing)
StatsAPI.pvalue(t::HansenLinearityTest) = t.pvalue_lm

"""
    STARLinearityTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Luukkonen–Saikkonen–Teräsvirta (1988) third-order Taylor LM linearity test for
smooth-transition autoregression (STAR) models, returned by [`test_star_linearity`](@ref).

# Fields
- `stat::T`: `χ²(3p)` LM test statistic (`n · R²`)
- `pvalue::T`: asymptotic `χ²(3p)` p-value
- `fstat::T`: finite-sample F-version statistic
- `fpvalue::T`: finite-sample F p-value
- `df::Int`: numerator degrees of freedom (`3p`)
"""
struct STARLinearityTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    stat::T
    pvalue::T
    fstat::T
    fpvalue::T
    df::Int
end

StatsAPI.pvalue(t::STARLinearityTest) = t.pvalue
StatsAPI.dof(t::STARLinearityTest) = t.df

function Base.show(io::IO, t::STARLinearityTest{T}) where {T}
    _hypothesis_test_table(io, "STAR Linearity Test (Luukkonen–Saikkonen–Teräsvirta 1988)";
        h0 = "Linear AR(p) model (no smooth transition)",
        h1 = "Smooth transition autoregression (STAR)",
        spec_rows = Pair{String,Any}["Degrees of freedom" => t.df],
        statistic = t.stat,
        stat_label = "LM χ²($(t.df))",
        dist_label = "χ²($(t.df))",
        pvalue = t.pvalue,
        extra_rows = Pair{String,Any}[
            "F statistic" => _fmt(t.fstat),
            "F P-value"   => _format_pvalue(t.fpvalue),
        ],
        reject_direction = :greater,
    )
end

Base.show(io::IO, ::MIME"text/plain", t::STARLinearityTest) = show(io, t)
report(t::STARLinearityTest) = show(stdout, t)
report(io::IO, t::STARLinearityTest) = show(io, t)

# =============================================================================
# Threshold / SETAR model
# =============================================================================

"""
    ThresholdModel{T} <: AbstractNonlinearTSModel

Two-regime threshold regression / self-exciting threshold autoregression (SETAR),
estimated by conditional least squares (Tong 1990; Hansen 2000).

The model is

```math
y_t = X_t'β_1·\\mathbf{1}\\{q_t ≤ γ\\} + X_t'β_2·\\mathbf{1}\\{q_t > γ\\} + u_t,
```

with the threshold `γ` estimated by grid search over the trimmed order statistics
of the threshold variable `q`, minimising the concentrated sum of squared
residuals `S(γ) = SSR₁(γ) + SSR₂(γ)`. For SETAR, `q_t = y_{t−d}` and
`X_t = [1, y_{t−1}, …, y_{t−p}]`.

# Fields
- `y::Vector{T}`: dependent variable (effective sample used in the regression).
- `X::Matrix{T}`: regressor matrix (`n × k`).
- `q::Vector{T}`: threshold variable (length `n`).
- `gamma::T`: estimated threshold γ̂.
- `gamma_ci::Tuple{T,T}`: Hansen (2000) LR-inversion confidence interval for γ.
- `gamma_ci_level::T`: confidence level of `gamma_ci` (e.g. 0.90 for threshold regression, 0.68 for SETAR).
- `beta1::Vector{T}`, `beta2::Vector{T}`: per-regime coefficients (`q ≤ γ̂` / `q > γ̂`).
- `se1::Vector{T}`, `se2::Vector{T}`: per-regime classical standard errors.
- `regime::Vector{Bool}`: regime-1 indicator `1{q_t ≤ γ̂}`.
- `ssr1::T`, `ssr2::T`, `ssr::T`: regime and total residual sums of squares.
- `sigma2::T`: pooled residual variance `S(γ̂)/n`.
- `residuals::Vector{T}`: pooled residuals.
- `n::Int`, `k::Int`: effective sample size and number of regressors per regime.
- `n1::Int`, `n2::Int`: per-regime observation counts.
- `p::Int`, `d::Int`: SETAR AR order and delay (`0` for a generic threshold model).
- `is_setar::Bool`: whether the model was fit via [`estimate_setar`](@ref).
- `aic::T`, `bic::T`: information criteria.
- `xnames::Vector{String}`: regressor labels.
- `qname::String`: label of the threshold variable.
- `trim::T`: trimming fraction.
- `linearity::Union{Nothing,HansenLinearityTest{T}}`: linearity-test result (if run).
- `dates::Union{Nothing,Vector{String}}`: optional date labels aligned with the effective sample (`nothing` when not supplied).
- `y_history::Vector{T}`: trailing `max(p, d)` observations of the original series retained for self-exciting SETAR forecasting (empty for generic threshold regressions).
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.

# Constructors
- `ThresholdModel{T}(...; dates=nothing, y_history=T[], manifest=nothing)`: constructs a `ThresholdModel` with optional keywords `dates`, `y_history`, and `manifest`.
"""
struct ThresholdModel{T<:AbstractFloat} <: AbstractNonlinearTSModel
    y::Vector{T}
    X::Matrix{T}
    q::Vector{T}
    gamma::T
    gamma_ci::Tuple{T,T}
    gamma_ci_level::T
    beta1::Vector{T}
    beta2::Vector{T}
    se1::Vector{T}
    se2::Vector{T}
    regime::Vector{Bool}
    ssr1::T
    ssr2::T
    ssr::T
    sigma2::T
    residuals::Vector{T}
    n::Int
    k::Int
    n1::Int
    n2::Int
    p::Int
    d::Int
    is_setar::Bool
    aic::T
    bic::T
    xnames::Vector{String}
    qname::String
    trim::T
    linearity::Union{Nothing,HansenLinearityTest{T}}
    dates::Union{Nothing,Vector{String}}
    y_history::Vector{T}
    manifest::Union{ReproManifest,Nothing}
end

ThresholdModel{T}(y, X, q, gamma, gamma_ci, gamma_ci_level, beta1, beta2, se1, se2,
                  regime, ssr1, ssr2, ssr, sigma2, residuals, n, k, n1, n2, p, d,
                  is_setar, aic, bic, xnames, qname, trim, linearity;
                  dates=nothing, y_history=T[], manifest=nothing) where {T<:AbstractFloat} =
    ThresholdModel{T}(y, X, q, gamma, gamma_ci, gamma_ci_level, beta1, beta2, se1, se2,
                      regime, ssr1, ssr2, ssr, sigma2, residuals, n, k, n1, n2, p, d,
                      is_setar, aic, bic, xnames, qname, trim, linearity, dates,
                      Vector{T}(y_history), manifest)

function _trim_nonlinear_dates(dts::Union{Nothing,Vector{String}}, n_eff::Int)
    (dts === nothing || isempty(dts)) && return nothing
    length(dts) == n_eff && return copy(dts)
    length(dts) > n_eff && return copy(dts[(end - n_eff + 1):end])
    throw(ArgumentError("dates length ($(length(dts))) is shorter than effective sample ($n_eff)"))
end

function _with_dates(m::ThresholdModel{T}, dts::Union{Nothing,Vector{String}}) where {T}
    ThresholdModel{T}(m.y, m.X, m.q, m.gamma, m.gamma_ci, m.gamma_ci_level,
                      m.beta1, m.beta2, m.se1, m.se2, m.regime, m.ssr1, m.ssr2,
                      m.ssr, m.sigma2, m.residuals, m.n, m.k, m.n1, m.n2, m.p,
                      m.d, m.is_setar, m.aic, m.bic, m.xnames, m.qname, m.trim,
                      m.linearity, _trim_nonlinear_dates(dts, m.n), m.y_history, m.manifest)
end

"""
    ThresholdForecast{T} <: AbstractForecastResult{T}

Bootstrap-simulation forecast from a SETAR [`ThresholdModel`](@ref).

# Fields
- `forecast::Vector{T}`: mean forecast path (length `horizon`).
- `ci_lower::Vector{T}`, `ci_upper::Vector{T}`: percentile bands.
- `se::Vector{T}`: standard deviation of the simulated paths at each horizon.
- `horizon::Int`: forecast horizon.
- `conf_level::T`: nominal band coverage (default `0.68`, `DEFAULT_CI_MACRO`).
- `reps::Int`: number of simulated paths.
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `ThresholdForecast{T}(...; manifest=nothing)`: constructs a `ThresholdForecast` with optional keyword `manifest::Union{ReproManifest,Nothing}=nothing`.

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct ThresholdForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    se::Vector{T}
    horizon::Int
    conf_level::T
    reps::Int
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

ThresholdForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps;
                     dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    ThresholdForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps, dates, manifest)

ThresholdForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps,
                     manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    ThresholdForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps, nothing, manifest)

# =============================================================================
# Hansen (2000) tabulated critical values for the threshold confidence interval
# =============================================================================

# Non-standard critical values for the likelihood-ratio statistic
# LR(γ) = n·(S(γ)−S(γ̂))/S(γ̂) under homoskedasticity (Hansen 2000, Theorem 1).
# Exact quantile function of the distribution with CDF (1 − exp(−x/2))²:
#   solving (1 − exp(−c/2))² = α gives c(α) = −2 ln(1 − √α)
#   (c(.68)≈3.49, c(.90)≈5.94, c(.95)≈7.36, c(.99)≈10.59).
const HANSEN2000_CRIT = (var"0.90" = 5.94, var"0.95" = 7.35, var"0.99" = 10.59)

"""
    _hansen2000_crit(level::Real) -> Float64

Return the Hansen (2000, Theorem 1) asymptotic critical value for the threshold-CI
likelihood-ratio statistic at any confidence `level ∈ (0, 1)`:
`c(level) = -2 * log(1 - sqrt(level))`.
"""
function _hansen2000_crit(level::Real)
    lv = _validate_conf_level(level)
    return -2.0 * log(1.0 - sqrt(lv))
end

# =============================================================================
# Display
# =============================================================================

function _nonlinear_sample_span(dates::Union{Nothing,Vector{String}}, n_eff::Int, lag_offset::Int)
    n_eff <= 0 && return "—"
    if dates !== nothing && length(dates) > n_eff
        off = length(dates) - n_eff
        return "$(dates[off + 1]) – $(dates[end])"
    elseif dates !== nothing && length(dates) == n_eff
        return "$(dates[1]) – $(dates[n_eff])"
    end
    return "$(lag_offset + 1) – $(n_eff + lag_offset)"
end

function Base.show(io::IO, m::ThresholdModel{T}) where {T}
    header = m.is_setar ? "SETAR(2; $(m.p), $(m.p)) Model  [delay d=$(m.d)]" :
                          "Two-Regime Threshold Regression"
    lvl = _ci_pct(m.gamma_ci_level)
    ci_lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    lag_off = m.is_setar ? max(m.p, m.d, length(m.y_history)) : 0

    left_spec = Pair[
        "Threshold variable q"  => m.qname,
        "Threshold γ̂"           => _fmt(m.gamma),
        "$(lvl)% CI for γ"      => "[$(_fmt(m.gamma_ci[1])), $(_fmt(m.gamma_ci[2]))]",
        "Sample (adjusted)"     => _nonlinear_sample_span(m.dates, m.n, lag_off),
        "Included observations" => m.n,
        "Regime 1 / 2 obs."     => "$(m.n1) / $(m.n2)",
    ]
    right_spec = Pair[
        "Total SSR"    => _fmt(m.ssr),
        "σ̂² (pooled)"  => _fmt(m.sigma2),
        "AIC"          => _fmt(m.aic),
        "BIC"          => _fmt(m.bic),
    ]
    _estimation_header(io, header, left_spec, right_spec)

    # Regime 1: q ≤ γ̂
    _coef_table(io, "Regime 1: $(m.qname) ≤ $(_fmt(m.gamma)) (n=$(m.n1))",
                m.xnames, m.beta1, m.se1; dist=:t, dof_r=max(m.n1 - m.k, 1), level=ci_lv)
    # Regime 2: q > γ̂
    _coef_table(io, "Regime 2: $(m.qname) > $(_fmt(m.gamma)) (n=$(m.n2))",
                m.xnames, m.beta2, m.se2; dist=:t, dof_r=max(m.n2 - m.k, 1), level=ci_lv)

    if m.linearity !== nothing
        lt = m.linearity
        lt_data = Any[
            "Hansen sup-LM"        _fmt(lt.sup_lm);
            "  p-value (boot)"     _format_pvalue(lt.pvalue_lm);
            "Hansen sup-Wald"      _fmt(lt.sup_wald);
            "  p-value (boot)"     _format_pvalue(lt.pvalue_wald)
        ]
        _pretty_table(io, lt_data; column_labels=["Linearity Test", "Value"],
                      alignment=[:l, :r])
    end

    _show_note(io, "Hansen (2000) $(lvl)% CI inverts LR(γ)=n·(S(γ)−S(γ̂))/S(γ̂) " *
                   "with c(α)=−2·ln(1−√α) = $(_fmt(_hansen2000_crit(m.gamma_ci_level); digits=2)).")
    _sig_legend(io)
    _manifest_footer(io, m.manifest)
end

function Base.show(io::IO, f::ThresholdForecast{T}) where {T}
    n_show = min(10, f.horizon)
    _forecast_horizon_table(io, "SETAR Bootstrap Forecast ($(f.reps) paths)",
                            1:n_show, @view(f.forecast[1:n_show]);
                            se = @view(f.se[1:n_show]),
                            lower = @view(f.ci_lower[1:n_show]),
                            upper = @view(f.ci_upper[1:n_show]),
                            conf_level = f.conf_level,
                            point_label = "Mean",
                            digits = 4)
    if f.horizon > n_show
        _show_note(io, "... ($(f.horizon - n_show) more horizons)")
    end
    _manifest_footer(io, f.manifest)
end

"""
    report(m::ThresholdModel; conf_level=default_ci_level(m), repro=false)

Print a two-block regime coefficient summary with the estimated threshold, its
Hansen (2000) confidence interval, information criteria, and the Hansen (1996)
linearity test.
"""
report(m::ThresholdModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    report(stdout, m; conf_level=conf_level, repro=repro)
report(io::IO, m::ThresholdModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    (show(IOContext(io, :repro => repro, :conf_level => _validate_conf_level(conf_level)), m); nothing)
report(f::ThresholdForecast; repro::Bool=false) = report(stdout, f; repro=repro)
report(io::IO, f::ThresholdForecast; repro::Bool=false) = (show(IOContext(io, :repro => repro), f); nothing)

# =============================================================================
# StatsAPI interface
# =============================================================================

StatsAPI.nobs(m::ThresholdModel) = m.n
StatsAPI.residuals(m::ThresholdModel) = m.residuals
StatsAPI.coef(m::ThresholdModel) = vcat(m.beta1, m.beta2)
# 2k regime coefficients + 1 threshold γ + 1 variance σ² (aligned with AIC/BIC)
StatsAPI.dof(m::ThresholdModel) = 2 * m.k + 2
function StatsAPI.loglikelihood(m::ThresholdModel{T}) where {T}
    s2 = max(m.sigma2, floatmin(T))
    return -T(m.n) / 2 * (log(T(2π)) + log(s2)) - m.ssr / (2 * s2)
end
StatsAPI.aic(m::ThresholdModel) = m.aic
StatsAPI.bic(m::ThresholdModel) = m.bic

"""Confidence intervals for ThresholdModel regime coefficients (t-distribution; defaults to `m.gamma_ci_level`)."""
function StatsAPI.confint(m::ThresholdModel{T}; level::Real=default_ci_level(m)) where {T}
    lv = _validate_conf_level(level)
    c1 = T(quantile(TDist(max(m.n1 - m.k, 1)), 1 - (1 - lv) / 2))
    c2 = T(quantile(TDist(max(m.n2 - m.k, 1)), 1 - (1 - lv) / 2))
    lo = vcat(m.beta1 .- c1 .* m.se1, m.beta2 .- c2 .* m.se2)
    hi = vcat(m.beta1 .+ c1 .* m.se1, m.beta2 .+ c2 .* m.se2)
    return hcat(lo, hi)
end

# =============================================================================
# Smooth-transition autoregression (STAR / LSTR1 / LSTR2 / ESTR) — EV-06 / #414
# =============================================================================

"""
    STARModel{T} <: AbstractNonlinearTSModel

Smooth-transition autoregression (STAR), estimated by nonlinear least squares
(Teräsvirta 1994). The conditional mean is a convex combination of two linear
autoregressions whose weight is a smooth function `G(sₜ; γ, c) ∈ [0,1]` of a
transition variable `sₜ`:

```math
y_t = φ_1'z_t·(1 - G(s_t;γ,c)) + φ_2'z_t·G(s_t;γ,c) + u_t,
\\qquad z_t = [1, y_{t-1}, …, y_{t-p}]'.
```

The transition `G` is one of three shapes (`trans_type`):

- **LSTR1** (`:lstr1`, logistic, one location) `G = 1/(1 + exp(-(γ/σ̂_s)(s_t - c)))`;
- **LSTR2** (`:lstr2`, logistic, two locations) `G = 1/(1 + exp(-(γ/σ̂_s²)(s_t - c₁)(s_t - c₂)))`;
- **ESTR** (`:estr`, exponential) `G = 1 - exp(-(γ/σ̂_s²)(s_t - c)²)`.

**Identification / scaling.** The slope `γ` is divided by the sample standard
deviation of `s` (`σ̂_s`, squared for the quadratic transitions) so that it is
dimension-free and comparable across series; without this the optimiser stalls on
the flat region of `G` (Teräsvirta 1994). The reported `γ̂` is the scaled slope.

# Fields
- `y::Vector{T}`: dependent variable (effective sample used in the regression).
- `z::Matrix{T}`: regressor matrix `[1, y_{t-1}, …, y_{t-p}]` (`n × k`, `k = p+1`).
- `s::Vector{T}`: transition variable over the effective sample.
- `phi1::Vector{T}`, `phi2::Vector{T}`: lower (`1-G`) and upper (`G`) regime coefficients.
- `se_phi1::Vector{T}`, `se_phi2::Vector{T}`: Gauss–Newton standard errors.
- `gamma::T`: estimated (scaled) transition slope γ̂.
- `c::Vector{T}`: transition location(s) — length 1 (LSTR1/ESTR) or 2 (LSTR2).
- `se_gamma::T`, `se_c::Vector{T}`: standard errors of γ̂ and ĉ.
- `G::Vector{T}`: fitted transition weights `G(sₜ; γ̂, ĉ)`.
- `trans_type::Symbol`: `:lstr1`, `:lstr2`, or `:estr`.
- `residuals::Vector{T}`, `ssr::T`, `sigma2::T`: residuals, SSR, and `σ̂² = SSR/(n-npar)`.
- `n::Int`, `p::Int`, `d::Int`, `k::Int`: sample size, AR order, delay, regressors per regime.
- `sigma_s::T`: the scaling `σ̂_s` used for `γ`.
- `aic::T`, `bic::T`: information criteria.
- `znames::Vector{String}`, `sname::String`: regressor and transition-variable labels.
- `lm3_stat::T`, `lm3_pvalue::T`: Luukkonen–Saikkonen–Teräsvirta LM3 statistic (χ²) and p-value.
- `lm3_fstat::T`, `lm3_fpvalue::T`: the F-form of the LM3 test and its p-value.
- `sel_pvalues::Union{Nothing,NTuple{3,T}}`: Teräsvirta (1994) sequential-test p-values
  `(H₀₄, H₀₃, H₀₂)` when `type=:auto`, else `nothing`.
- `converged::Bool`: NLS convergence flag.
- `dates::Union{Nothing,Vector{String}}`: optional date labels aligned with the effective sample (`nothing` when not supplied).
- `y_history::Vector{T}`: trailing `max(p, d)` observations of the original series retained for self-exciting STAR forecasting.
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.

# Constructors
- `STARModel{T}(...; dates=nothing, y_history=T[], manifest=nothing)`: constructs a `STARModel` with optional keywords `dates`, `y_history`, and `manifest`.
"""
struct STARModel{T<:AbstractFloat} <: AbstractNonlinearTSModel
    y::Vector{T}
    z::Matrix{T}
    s::Vector{T}
    phi1::Vector{T}
    phi2::Vector{T}
    se_phi1::Vector{T}
    se_phi2::Vector{T}
    gamma::T
    c::Vector{T}
    se_gamma::T
    se_c::Vector{T}
    G::Vector{T}
    trans_type::Symbol
    residuals::Vector{T}
    ssr::T
    sigma2::T
    n::Int
    p::Int
    d::Int
    k::Int
    sigma_s::T
    aic::T
    bic::T
    znames::Vector{String}
    sname::String
    lm3_stat::T
    lm3_pvalue::T
    lm3_fstat::T
    lm3_fpvalue::T
    sel_pvalues::Union{Nothing,NTuple{3,T}}
    converged::Bool
    dates::Union{Nothing,Vector{String}}
    y_history::Vector{T}
    manifest::Union{ReproManifest,Nothing}
end

STARModel{T}(y, z, s, phi1, phi2, se_phi1, se_phi2, gamma, c, se_gamma, se_c, G,
             trans_type, residuals, ssr, sigma2, n, p, d, k, sigma_s, aic, bic,
             znames, sname, lm3_stat, lm3_pvalue, lm3_fstat, lm3_fpvalue, sel_pvalues,
             converged; dates=nothing, y_history=T[], manifest=nothing) where {T<:AbstractFloat} =
    STARModel{T}(y, z, s, phi1, phi2, se_phi1, se_phi2, gamma, c, se_gamma, se_c, G,
                 trans_type, residuals, ssr, sigma2, n, p, d, k, sigma_s, aic, bic,
                 znames, sname, lm3_stat, lm3_pvalue, lm3_fstat, lm3_fpvalue, sel_pvalues,
                 converged, dates, Vector{T}(y_history), manifest)

function _with_dates(m::STARModel{T}, dts::Union{Nothing,Vector{String}}) where {T}
    STARModel{T}(m.y, m.z, m.s, m.phi1, m.phi2, m.se_phi1, m.se_phi2, m.gamma,
                 m.c, m.se_gamma, m.se_c, m.G, m.trans_type, m.residuals, m.ssr,
                 m.sigma2, m.n, m.p, m.d, m.k, m.sigma_s, m.aic, m.bic, m.znames,
                 m.sname, m.lm3_stat, m.lm3_pvalue, m.lm3_fstat, m.lm3_fpvalue,
                 m.sel_pvalues, m.converged, _trim_nonlinear_dates(dts, m.n), m.y_history, m.manifest)
end

"""
    STARForecast{T} <: AbstractForecastResult{T}

Bootstrap-simulation forecast from a fitted [`STARModel`](@ref).

# Fields
- `forecast::Vector{T}`: mean forecast path (length `horizon`).
- `ci_lower::Vector{T}`, `ci_upper::Vector{T}`: percentile bands.
- `se::Vector{T}`: standard deviation of the simulated paths at each horizon.
- `horizon::Int`: forecast horizon.
- `conf_level::T`: nominal band coverage (default `0.68`, `DEFAULT_CI_MACRO`).
- `reps::Int`: number of simulated paths.
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `STARForecast{T}(...; manifest=nothing)`: constructs a `STARForecast` with optional keyword `manifest::Union{ReproManifest,Nothing}=nothing`.

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct STARForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    se::Vector{T}
    horizon::Int
    conf_level::T
    reps::Int
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

STARForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps;
                dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    STARForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps, dates, manifest)

STARForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps,
                manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    STARForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, reps, nothing, manifest)

"""
    MSForecast{T} <: AbstractForecastResult{T}

Multi-step forecast of a Markov-switching model. See [`forecast`](@ref).

The `forecast` path is the **exact** conditional mean, computed analytically; the bands and
`se` come from simulating the Gaussian-mixture predictive density, because a Markov mixture
has no convenient closed-form quantile.

# Fields
- `forecast::Vector{T}`: exact conditional-mean forecast path (length `horizon`).
- `ci_lower::Vector{T}`, `ci_upper::Vector{T}`: simulated lower and upper percentile bands.
- `se::Vector{T}`: standard deviation of the simulated paths at each horizon.
- `regime_prob::Matrix{T}`: `horizon × K` matrix of predicted regime probabilities `ξ_{t+h|t} = (P')^h ξ_{t|t}`.
- `horizon::Int`: forecast horizon.
- `conf_level::T`: nominal band coverage.
- `reps::Int`: number of simulated paths.
- `manifest::Union{ReproManifest,Nothing}`: optional reproducibility manifest capturing RNG seed and run settings.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `MSForecast{T}(...; manifest=nothing)`: constructs an `MSForecast` with optional keyword `manifest::Union{ReproManifest,Nothing}=nothing`.

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct MSForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    se::Vector{T}
    regime_prob::Matrix{T}
    horizon::Int
    conf_level::T
    reps::Int
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

MSForecast{T}(forecast, ci_lower, ci_upper, se, regime_prob, horizon, conf_level, reps;
              dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    MSForecast{T}(forecast, ci_lower, ci_upper, se, regime_prob, horizon, conf_level, reps,
                  dates, manifest)

function Base.show(io::IO, f::MSForecast{T}) where {T}
    n_show = min(10, f.horizon)
    _forecast_horizon_table(io, "Markov-Switching Forecast ($(f.reps) paths)",
                            1:n_show, @view(f.forecast[1:n_show]);
                            se = @view(f.se[1:n_show]),
                            lower = @view(f.ci_lower[1:n_show]),
                            upper = @view(f.ci_upper[1:n_show]),
                            conf_level = f.conf_level,
                            point_label = "Mean",
                            digits = 4)
    if f.horizon > n_show
        _show_note(io, "... ($(f.horizon - n_show) more horizons)")
    end
    _manifest_footer(io, f.manifest)
end

report(f::MSForecast; repro::Bool=false) = report(stdout, f; repro=repro)
report(io::IO, f::MSForecast; repro::Bool=false) = (show(IOContext(io, :repro => repro), f); nothing)

# Human-readable transition-type label.
function _star_type_label(t::Symbol)
    t === :lstr1 ? "LSTR1 (logistic, one location)" :
    t === :lstr2 ? "LSTR2 (logistic, two locations)" :
    t === :estr  ? "ESTR (exponential)" : string(t)
end

function Base.show(io::IO, m::STARModel{T}) where {T}
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    dof_r = max(m.n - (2 * m.k + 1 + length(m.c)), 1)
    lag_off = max(m.p, m.d)
    banner = m.converged ? nothing :
        "Warning: NLS optimization did not converge; parameter estimates may not reflect the optimum."

    left_spec = Pair[
        "Transition"            => _star_type_label(m.trans_type),
        "Transition var s"      => m.sname,
        "Slope scaling σ̂_s"     => _fmt(m.sigma_s),
        "Sample (adjusted)"     => _nonlinear_sample_span(m.dates, m.n, lag_off),
        "Included observations" => m.n,
        "Converged"             => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Total SSR" => _fmt(m.ssr),
        "σ̂²"        => _fmt(m.sigma2),
        "AIC"       => _fmt(m.aic),
        "BIC"       => _fmt(m.bic),
    ]
    _estimation_header(io, "STAR($(m.p)) Model", left_spec, right_spec;
                       banner_warning=banner)

    _coef_table(io, "Regime 1 weight (1 − G): $(m.sname) low (n=$(m.n))",
                m.znames, m.phi1, m.se_phi1; dist=:t, dof_r=dof_r, level=lv)
    _coef_table(io, "Regime 2 weight (G): $(m.sname) high",
                m.znames, m.phi2, m.se_phi2; dist=:t, dof_r=dof_r, level=lv)

    # Transition block: γ̂, ĉ (delta-method SEs), selected type, LM3 p-value.
    cnames = length(m.c) == 1 ? ["c"] : ["c₁", "c₂"]
    _coef_table(io, "Transition parameters", vcat("γ", cnames),
                vcat(m.gamma, m.c), vcat(m.se_gamma, m.se_c);
                dist=:t, dof_r=dof_r, level=lv)

    lm_data = Any[
        "LM3 linearity χ²"     _fmt(m.lm3_stat);
        "  p-value"            _format_pvalue(m.lm3_pvalue);
        "LM3 linearity F"      _fmt(m.lm3_fstat);
        "  p-value"            _format_pvalue(m.lm3_fpvalue)
    ]
    if m.sel_pvalues !== nothing
        sp = m.sel_pvalues
        lm_data = vcat(lm_data, Any[
            "Teräsvirta H₀₄ p"  _format_pvalue(sp[1]);
            "Teräsvirta H₀₃ p"  _format_pvalue(sp[2]);
            "Teräsvirta H₀₂ p"  _format_pvalue(sp[3])
        ])
    end
    _pretty_table(io, lm_data; column_labels=["Linearity & Transition Test", "Value"],
                  alignment=[:l, :r])

    _show_note(io, "STAR: yₜ = φ₁'zₜ·(1−G) + φ₂'zₜ·G + uₜ, G=G(sₜ;γ,c). " *
                   "γ scaled by 1/σ̂_s (Teräsvirta 1994); NLS with delta-method SEs.")
    _sig_legend(io)
    _manifest_footer(io, m.manifest)
end

function Base.show(io::IO, f::STARForecast{T}) where {T}
    n_show = min(10, f.horizon)
    _forecast_horizon_table(io, "STAR Bootstrap Forecast ($(f.reps) paths)",
                            1:n_show, @view(f.forecast[1:n_show]);
                            se = @view(f.se[1:n_show]),
                            lower = @view(f.ci_lower[1:n_show]),
                            upper = @view(f.ci_upper[1:n_show]),
                            conf_level = f.conf_level,
                            point_label = "Mean",
                            digits = 4)
    if f.horizon > n_show
        _show_note(io, "... ($(f.horizon - n_show) more horizons)")
    end
    _manifest_footer(io, f.manifest)
end

"""
    report(m::STARModel; conf_level=default_ci_level(m), repro=false)

Print two regime-coefficient blocks (`1−G` and `G` weighted), the transition
parameters (γ̂, ĉ) with delta-method standard errors, the selected transition
type, and the LM3 linearity test.
"""
report(m::STARModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    report(stdout, m; conf_level=conf_level, repro=repro)
report(io::IO, m::STARModel; conf_level::Real=default_ci_level(m), repro::Bool=false) =
    (show(IOContext(io, :repro => repro, :conf_level => _validate_conf_level(conf_level)), m); nothing)
report(f::STARForecast; repro::Bool=false) = report(stdout, f; repro=repro)
report(io::IO, f::STARForecast; repro::Bool=false) = (show(IOContext(io, :repro => repro), f); nothing)

StatsAPI.nobs(m::STARModel) = m.n
StatsAPI.residuals(m::STARModel) = m.residuals
StatsAPI.coef(m::STARModel) = vcat(m.phi1, m.phi2, m.gamma, m.c)
# 2k regime coefficients + γ + length(c) locations + 1 variance σ² (aligned with AIC/BIC)
StatsAPI.dof(m::STARModel) = 2 * m.k + 2 + length(m.c)
function StatsAPI.loglikelihood(m::STARModel{T}) where {T}
    s2 = max(m.ssr / m.n, floatmin(T))
    return -T(m.n) / 2 * (log(T(2π)) + log(s2)) - m.ssr / (2 * s2)
end
StatsAPI.aic(m::STARModel) = m.aic
StatsAPI.bic(m::STARModel) = m.bic

"""Confidence intervals for STARModel parameters `[φ₁; φ₂; γ; c]` (t-distribution, default 68%)."""
function StatsAPI.confint(m::STARModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    dof_r = max(m.n - (2 * m.k + 1 + length(m.c)), 1)
    crit = T(quantile(TDist(dof_r), 1 - (1 - lv) / 2))
    b = StatsAPI.coef(m)
    se = vcat(m.se_phi1, m.se_phi2, m.se_gamma, m.se_c)
    return hcat(b .- crit .* se, b .+ crit .* se)
end

# =============================================================================
# Markov-switching regression / MS-AR (Hamilton 1989; Kim 1994) — EV-07 / #415
# =============================================================================

"""
    MSModel{T} <: AbstractNonlinearTSModel

Markov-switching regression / autoregression estimated by the Hamilton (1989)
forward filter, the Kim (1994) backward smoother, and EM (Baum–Welch) with an
`Optim` maximum-likelihood polish (delta-method standard errors).

Two model shapes share this type, distinguished by `model_type`:

- **`:regression`** ([`estimate_ms`](@ref)) — a K-state switching regression
  `yₜ = xₜ'β_{sₜ} + εₜ`, `εₜ ~ N(0, σ²_{sₜ})`, where every coefficient switches
  with the latent regime `sₜ` and (optionally) the variance switches too. The
  latent chain is filtered on `K` states.

- **`:ms_ar`** ([`estimate_ms_ar`](@ref)) — the Hamilton (1989) *mean-switching*
  autoregression `(yₜ − μ_{sₜ}) = Σⱼ φⱼ (y_{t−j} − μ_{s_{t−j}}) + εₜ`. Only the
  level `μ` switches; the AR coefficients `φ` are common across regimes (the
  variance may switch). Because the conditional density depends on the regime
  *path* `(sₜ, …, s_{t−p})`, the filter runs on the `Kᵖ⁺¹` expanded state space and
  the reported regime probabilities are the marginals over `sₜ`.

Regimes are labelled deterministically in order of increasing conditional mean
`μ` (defeating label-switching across RNG seeds), so regime 1 is always the
lowest-mean state.

# Fields
- `model_type::Symbol`: `:regression` or `:ms_ar`.
- `y::Vector{T}`: dependent variable over the effective sample.
- `X::Matrix{T}`: regressor matrix (`n × kx`); for `:ms_ar` this is `[1, y_{t−1}, …, y_{t−p}]`.
- `k_regimes::Int`: number of regimes `K`.
- `p::Int`: AR order (`0` for a generic regression).
- `mu::Vector{T}`: regime conditional means (length `K`), in increasing order.
- `coefs::Matrix{T}`: per-regime coefficients (`kx × K`) for `:regression`; a
  `1 × K` row of the switching means `μ` for `:ms_ar`.
- `se_coefs::Matrix{T}`: standard errors of `coefs` (same shape).
- `ar::Vector{T}`: common AR coefficients `φ` (length `p`; empty for `:regression`).
- `se_ar::Vector{T}`: standard errors of `ar`.
- `sigma2::Vector{T}`: regime variances (length `K`; equal entries if the variance
  does not switch).
- `se_sigma2::Vector{T}`: standard errors of `sigma2`.
- `P::Matrix{T}`: `K × K` transition matrix (`P[i,j] = Pr(sₜ=j | s_{t−1}=i)`, rows sum to 1).
- `ergodic::Vector{T}`: ergodic (stationary) distribution of `P`.
- `expected_durations::Vector{T}`: expected regime durations `1/(1 − P[k,k])`.
- `filtered_prob::Matrix{T}`: filtered regime probabilities `Pr(sₜ=k | ℱₜ)` (`n × K`).
- `smoothed_prob::Matrix{T}`: Kim-smoothed probabilities `Pr(sₜ=k | ℱ_T)` (`n × K`).
- `residuals::Vector{T}`: smoothed-mean residuals `yₜ − Σₖ Pr(sₜ=k|ℱ_T)·meanₜ(k)`.
- `loglik::T`: maximised log-likelihood.
- `aic::T`, `bic::T`: information criteria.
- `n::Int`: effective sample size.
- `n_params::Int`: number of free parameters.
- `switching_var::Bool`: whether the variance switches across regimes.
- `switching_ar::Bool`: whether AR coefficients switch (`:regression` with lagged `X`); always
  `false` for the mean-switching `:ms_ar` form.
- `converged::Bool`, `iterations::Int`: EM/optimiser convergence flag and iteration count.
- `xnames::Vector{String}`: regressor labels.
- `yname::String`: dependent-variable label.
- `fitted::Vector{T}`: regime-probability-weighted conditional mean using smoothed probabilities (`y - fitted == residuals`).
- `fitted_filtered::Vector{T}`: real-time conditional mean weighted by filtered probabilities.
- `dates::Union{Nothing,Vector{String}}`: optional date labels aligned with `y` (`nothing` when not supplied).

# Constructors
- `MSModel{T}(...; fitted=T[], fitted_filtered=T[], dates=nothing)`: constructs an `MSModel` with trailing keywords `fitted::Vector{T}=T[]`, `fitted_filtered::Vector{T}=T[]`, and `dates::Union{Nothing,Vector{String}}=nothing`.
"""
struct MSModel{T<:AbstractFloat} <: AbstractNonlinearTSModel
    model_type::Symbol
    y::Vector{T}
    X::Matrix{T}
    k_regimes::Int
    p::Int
    mu::Vector{T}
    coefs::Matrix{T}
    se_coefs::Matrix{T}
    ar::Vector{T}
    se_ar::Vector{T}
    sigma2::Vector{T}
    se_sigma2::Vector{T}
    P::Matrix{T}
    ergodic::Vector{T}
    expected_durations::Vector{T}
    filtered_prob::Matrix{T}
    smoothed_prob::Matrix{T}
    residuals::Vector{T}
    loglik::T
    aic::T
    bic::T
    n::Int
    n_params::Int
    switching_var::Bool
    switching_ar::Bool
    converged::Bool
    iterations::Int
    xnames::Vector{String}
    yname::String
    # #510: the regime-probability-weighted conditional mean. `fitted` uses the SMOOTHED
    # probabilities, so `y - fitted == residuals` holds exactly; `fitted_filtered` uses the
    # filtered ones and is the real-time analogue (it does NOT satisfy that identity).
    # Both are trailing KEYWORDS, so the 29-positional construction contract is unchanged;
    # `fitted` falls back to `y - residuals`, which is what it is by construction.
    fitted::Vector{T}
    fitted_filtered::Vector{T}
    dates::Union{Nothing,Vector{String}}

    function MSModel{T}(model_type, y, X, k_regimes, p, mu, coefs, se_coefs, ar, se_ar,
                           sigma2, se_sigma2, P, ergodic, expected_durations,
                           filtered_prob, smoothed_prob, residuals, loglik, aic, bic,
                           n, n_params, switching_var, switching_ar, converged,
                           iterations, xnames, yname;
                           fitted::Vector{T}=T[],
                           fitted_filtered::Vector{T}=T[],
                           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        fit = isempty(fitted) ? Vector{T}(y) .- Vector{T}(residuals) : fitted
        new{T}(model_type, y, X, k_regimes, p, mu, coefs, se_coefs, ar, se_ar,
               sigma2, se_sigma2, P, ergodic, expected_durations,
               filtered_prob, smoothed_prob, residuals, loglik, aic, bic,
               n, n_params, switching_var, switching_ar, converged,
               iterations, xnames, yname, fit, fitted_filtered, _trim_nonlinear_dates(dates, n))
    end
end

MSModel{T}(model_type, y, X, k_regimes, p, mu, coefs, se_coefs, ar, se_ar,
           sigma2, se_sigma2, P, ergodic, expected_durations,
           filtered_prob, smoothed_prob, residuals, loglik, aic, bic,
           n, n_params, switching_var, switching_ar, converged,
           iterations, xnames, yname, fitted::Vector{T}, fitted_filtered::Vector{T},
           dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    MSModel{T}(model_type, y, X, k_regimes, p, mu, coefs, se_coefs, ar, se_ar,
               sigma2, se_sigma2, P, ergodic, expected_durations,
               filtered_prob, smoothed_prob, residuals, loglik, aic, bic,
               n, n_params, switching_var, switching_ar, converged,
               iterations, xnames, yname;
               fitted=fitted, fitted_filtered=fitted_filtered, dates=dates)

function _with_dates(m::MSModel{T}, dts::Union{Nothing,Vector{String}}) where {T}
    MSModel{T}(m.model_type, m.y, m.X, m.k_regimes, m.p, m.mu, m.coefs,
                  m.se_coefs, m.ar, m.se_ar, m.sigma2, m.se_sigma2, m.P,
                  m.ergodic, m.expected_durations, m.filtered_prob,
                  m.smoothed_prob, m.residuals, m.loglik, m.aic, m.bic,
                  m.n, m.n_params, m.switching_var, m.switching_ar,
                  m.converged, m.iterations, m.xnames, m.yname;
                  fitted=m.fitted, fitted_filtered=m.fitted_filtered,
                  dates=_trim_nonlinear_dates(dts, m.n))
end

function Base.show(io::IO, m::MSModel{T}) where {T}
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    K = m.k_regimes
    header = m.model_type === :ms_ar ?
        "Markov-Switching AR($(m.p)) — $(K) regimes (Hamilton 1989)" :
        "Markov-Switching Regression — $(K) regimes"
    dof_r = max(m.n - m.n_params, 1)
    banner = m.converged ? nothing :
        "Warning: EM/ML optimization did not converge; parameter estimates may not reflect the optimum."

    left_spec = Pair[
        "Dependent variable"    => m.yname,
        "Regimes"               => K,
        "Sample (adjusted)"     => _nonlinear_sample_span(m.dates, m.n, m.p),
        "Included observations" => m.n,
        "Switching variance"    => _yesno(m.switching_var),
        "Converged"             => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Parameters"     => m.n_params,
        "Log-likelihood" => _fmt(m.loglik),
        "AIC"            => _fmt(m.aic),
        "BIC"            => _fmt(m.bic),
    ]
    _estimation_header(io, header, left_spec, right_spec; banner_warning=banner)

    if m.model_type === :ms_ar
        # Per-regime switching means μ_k then the common AR block.
        for k in 1:K
            lbl = k == 1 ? "low" : (k == K ? "high" : "mid-$k")
            _coef_table(io, "Regime $k ($lbl): μ (level)",
                        ["μ"], [m.mu[k]], [m.se_coefs[1, k]]; dist=:z, level=lv)
        end
        if m.p > 0
            _coef_table(io, "Common AR coefficients (φ)",
                        ["L$i.$(m.yname)" for i in 1:m.p], m.ar, m.se_ar;
                        dist=:z, level=lv)
        end
    else
        for k in 1:K
            lbl = k == 1 ? "low" : (k == K ? "high" : "mid-$k")
            _coef_table(io, "Regime $k ($lbl)",
                        m.xnames, m.coefs[:, k], m.se_coefs[:, k];
                        dist=:t, dof_r=dof_r, level=lv)
        end
    end

    # Regime variances.
    _coef_table(io, "Regime variances (σ²)",
                ["σ²[$k]" for k in 1:K], m.sigma2, m.se_sigma2;
                dist=:z, level=lv)

    # Transition matrix + ergodic + durations.
    _matrix_table(io, m.P, "Transition matrix P (rows = from, cols = to)";
                  row_labels=["Regime $i" for i in 1:K],
                  col_labels=["→ $j" for j in 1:K])

    reg_data = Matrix{Any}(undef, 2 * K, 2)
    for k in 1:K
        reg_data[2k - 1, 1] = "Ergodic Pr(regime $k)"
        reg_data[2k - 1, 2] = _fmt(m.ergodic[k])
        reg_data[2k, 1] = "Exp. duration reg. $k"
        reg_data[2k, 2] = _fmt(m.expected_durations[k])
    end
    _pretty_table(io, reg_data; column_labels=["Regime Dynamics", "Value"],
                  alignment=[:l, :r])

    _show_note(io, "Hamilton (1989) filter + Kim (1994) smoother + EM/ML; regimes " *
                   "ordered by increasing mean. Transition rows sum to 1.")
    _sig_legend(io)
end

"""
    report(m::MSModel; conf_level=default_ci_level(m))

Print per-regime coefficient (or switching-mean) blocks, regime variances, the
Markov transition matrix with its ergodic distribution and expected regime
durations, and the log-likelihood / information criteria.
"""
report(m::MSModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::MSModel; conf_level::Real=default_ci_level(m)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m); nothing)

StatsAPI.nobs(m::MSModel) = m.n
StatsAPI.residuals(m::MSModel) = m.residuals

"""
    fitted(m::MSModel) -> Vector{T}

Regime-probability-weighted conditional mean

```math
\\hat y_t = \\sum_k \\Pr(s_t = k \\mid \\mathcal F_T)\\, E[y_t \\mid s_t = k, \\mathcal F_{t-1}],
```

the standard smoothed fitted value in applied Markov-switching work. Weighted by the
**smoothed** regime probabilities, so `y - fitted(m) == residuals(m)` exactly.

For the real-time analogue use [`predict`](@ref) with `probs=:filtered`.
"""
StatsAPI.fitted(m::MSModel) = m.fitted

"""
    predict(m::MSModel; probs=:smoothed) -> Vector{T}

In-sample conditional mean of a Markov-switching model.

- `probs=:smoothed` (default) — weighted by `Pr(s_t = k | ℱ_T)`; identical to
  [`fitted`](@ref) and consistent with [`residuals`](@ref).
- `probs=:filtered` — weighted by `Pr(s_t = k | ℱ_t)`, the real-time weighting wanted for
  pseudo-out-of-sample evaluation. Both are computed exactly, over the expanded regime
  state for `:ms_ar`.

!!! warning
    `y - predict(m; probs=:filtered)` is **not** `residuals(m)`. The published residuals are
    the smoothed-weighted ones; the filtered mean uses strictly less information and differs.
"""
function StatsAPI.predict(m::MSModel{T}; probs::Symbol=:smoothed) where {T}
    probs in (:smoothed, :filtered) ||
        throw(ArgumentError("probs must be :smoothed or :filtered; got :$probs"))
    probs === :smoothed && return m.fitted
    isempty(m.fitted_filtered) && throw(ArgumentError(
        "this MSModel carries no filtered fitted values (it was built without them)"))
    return m.fitted_filtered
end
StatsAPI.loglikelihood(m::MSModel) = m.loglik
StatsAPI.aic(m::MSModel) = m.aic
StatsAPI.bic(m::MSModel) = m.bic
StatsAPI.dof(m::MSModel) = m.n_params
StatsAPI.coef(m::MSModel) =
    m.model_type === :ms_ar ? vcat(m.mu, m.ar) : vec(m.coefs)

"""Confidence intervals for MSModel coefficients (default 68%)."""
function StatsAPI.confint(m::MSModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    b = StatsAPI.coef(m)
    if m.model_type === :ms_ar
        se = vcat(vec(m.se_coefs[1, :]), m.se_ar)
        crit = T(_conf_z(lv))
    else
        se = vec(m.se_coefs)
        dof_r = max(m.n - m.n_params, 1)
        crit = T(quantile(TDist(dof_r), 1 - (1 - lv) / 2))
    end
    return hcat(b .- crit .* se, b .+ crit .* se)
end
