# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Concrete type definitions for VAR models, IRF, FEVD, and priors.
"""

# =============================================================================
# VAR Models
# =============================================================================

"""
    VARModel{T} <: AbstractVARModel

Reduced-form Vector Autoregression model `VAR(p)` estimated via equation-by-equation OLS.

# Fields
- `Y::Matrix{T}`: Original endogenous data matrix (`T_obs × n`).
- `p::Int`: VAR lag order.
- `B::Matrix{T}`: Stacked OLS coefficient matrix (`(1 + n * p) × n`), intercept in row 1 followed by lags `1:p`.
- `U::Matrix{T}`: Reduced-form residual matrix (`(T_obs - p) × n`; also accessible as `.residuals`).
- `Sigma::Matrix{T}`: ML residual covariance matrix ``U'U / T_{\\text{eff}}`` (`n × n`).
- `aic::T`: Akaike information criterion.
- `bic::T`: Bayesian (Schwarz) information criterion.
- `hqic::T`: Hannan–Quinn information criterion.
- `varnames::Vector{String}`: Names of the `n` endogenous variables.
- `dates::Union{Nothing,Vector{String}}`: Optional observation date labels (length `T_obs`).
"""
struct VARModel{T<:AbstractFloat} <: AbstractVARModel
    Y::Matrix{T}
    p::Int
    B::Matrix{T}
    U::Matrix{T}
    Sigma::Matrix{T}
    aic::T
    bic::T
    hqic::T
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}

    function VARModel(Y::Matrix{T}, p::Int, B::Matrix{T}, U::Matrix{T},
                      Sigma::Matrix{T}, aic::T, bic::T, hqic::T,
                      varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                      dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        n = size(Y, 2)
        size(B, 1) == 1 + n*p && size(B, 2) == n || throw(DimensionMismatch("B dimensions mismatch"))
        size(Sigma) == (n, n) || throw(DimensionMismatch("Sigma must be n × n"))
        new{T}(Y, p, B, U, Sigma, aic, bic, hqic, varnames, dates)
    end
end

# Convenience constructor with type promotion
function VARModel(Y::AbstractMatrix, p::Int, B::AbstractMatrix, U::AbstractMatrix,
                  Sigma::AbstractMatrix, aic::Real, bic::Real, hqic::Real,
                  varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                  dates::Union{Nothing,Vector{String}}=nothing)
    T = promote_type(eltype(Y), eltype(B), eltype(U), eltype(Sigma), typeof(aic))
    VARModel(Matrix{T}(Y), p, Matrix{T}(B), Matrix{T}(U), Matrix{T}(Sigma),
             T(aic), T(bic), T(hqic), varnames, dates)
end

function Base.getproperty(m::VARModel, s::Symbol)
    s === :residuals && return getfield(m, :U)
    return getfield(m, s)
end

function Base.propertynames(::VARModel, private::Bool=false)
    return (fieldnames(VARModel)..., :residuals)
end

# Accessors
nvars(model::VARModel) = size(model.Y, 2)

"""
    nlags(model) -> Int

Return the lag order ``p`` of a fitted VAR, VECM, FAVAR, or Local Projection model.

# Arguments
- `model`: Fitted multivariate time-series model (e.g., [`VARModel`](@ref), [`VECMModel`](@ref), [`FAVARModel`](@ref), [`LPModel`](@ref)).

# Returns
- `Int`: Lag order `p`.
"""
nlags(model::VARModel) = model.p

"""
    ncoefs(model) -> Int

Return the number of estimated regression coefficients per equation in a fitted VAR, VECM,
or FAVAR model (e.g., ``1 + n p`` for a `VARModel` with intercept and ``p`` lags of ``n`` variables).

# Arguments
- `model`: Fitted multivariate model (e.g., [`VARModel`](@ref), [`VECMModel`](@ref), [`FAVARModel`](@ref)).

# Returns
- `Int`: Per-equation coefficient count.
"""
ncoefs(model::VARModel) = 1 + nvars(model) * model.p

"""
    effective_nobs(model) -> Int

Effective sample size after lag trimming (e.g. `T − p` for a VAR). Exported
accessor shared by VAR / VECM / FAVAR result types.
"""
effective_nobs(model::VARModel) = size(model.Y, 1) - model.p
varnames(model::VARModel) = model.varnames

"""
    VARForecast{T} <: AbstractForecastResult{T}

Multi-step VAR model forecast with optional bootstrap or analytic confidence intervals.

# Fields
- `forecast::Matrix{T}`: Point forecast matrix (`horizon × n`).
- `ci_lower::Matrix{T}`: Lower confidence interval bounds (`horizon × n`).
- `ci_upper::Matrix{T}`: Upper confidence interval bounds (`horizon × n`).
- `horizon::Int`: Forecast horizon.
- `ci_method::Symbol`: Confidence interval method (`:bootstrap`, `:analytic`, or `:none`).
- `conf_level::T`: Nominal confidence interval level.
- `varnames::Vector{String}`: Variable names.
- `_draws::Union{Nothing,Array{T,3}}`: Optional raw bootstrap forecast draws (`n_boot × horizon × n`) retained for downstream linear mappings.
- `dates::Union{Nothing,Vector{String}}`: Optional historical observation date labels inherited from the model.
"""
struct VARForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    horizon::Int
    ci_method::Symbol
    conf_level::T
    varnames::Vector{String}
    # Optional raw bootstrap draws (reps × h × n) for consumers that must push
    # uncertainty through a linear map (e.g. favar_panel_forecast; #524).
    _draws::Union{Nothing,Array{T,3}}
    dates::Union{Nothing,Vector{String}}
end

function _sample_span_str(dates::Union{Nothing,Vector{String}}, offset::Int, T_obs::Int)
    T_obs <= offset && return "—"
    if dates !== nothing && length(dates) >= T_obs
        return "$(dates[offset + 1]) – $(dates[T_obs])"
    end
    return "$(offset + 1) – $(T_obs)"
end

function Base.show(io::IO, fc::VARForecast{T}) where {T}
    n_vars = length(fc.varnames)
    has_ci = fc.ci_method != :none
    ci_pct = has_ci ? _ci_pct(fc.conf_level) : 0

    left = Pair[
        "Horizon"   => fc.horizon,
        "Variables" => n_vars,
    ]
    right = Pair[
        "CI method"   => string(fc.ci_method),
        "Conf. level" => has_ci ? "$(ci_pct)%" : "—",
    ]
    _estimation_header(io, "VAR Forecast", left, right)

    for vi in 1:n_vars
        _forecast_horizon_table(io, fc.varnames[vi], 1:fc.horizon, @view(fc.forecast[:, vi]);
            lower = has_ci ? @view(fc.ci_lower[:, vi]) : nothing,
            upper = has_ci ? @view(fc.ci_upper[:, vi]) : nothing,
            conf_level = fc.conf_level,
            digits = 4)
    end
end

function Base.show(io::IO, m::VARModel{T}) where {T}
    if get(io, :compact, false)
        print(io, "VARModel{$T}(n=$(nvars(m)), p=$(m.p), T=$(size(m.Y, 1)))")
        return
    end
    n = nvars(m)
    T_obs = size(m.Y, 1)
    T_eff = effective_nobs(m)
    logdet_S = logdet_safe(m.Sigma)
    loglik_val = T_eff > 0 ?
        -T(T_eff * n) / 2 * log(T(2π)) - T(T_eff) / 2 * logdet_S - T(T_eff * n) / 2 : zero(T)
    left = Pair[
        "Endogenous variables"  => join(m.varnames, ", "),
        "Lags"                  => m.p,
        "Sample (adjusted)"     => _sample_span_str(m.dates, m.p, T_obs),
        "Included observations" => T_eff,
    ]
    right = Pair[
        "Log-likelihood" => _fmt(loglik_val; digits=2),
        "AIC"            => _fmt(m.aic; digits=2),
        "BIC"            => _fmt(m.bic; digits=2),
        "HQIC"           => _fmt(m.hqic; digits=2),
    ]
    _estimation_header(io, "VAR($(m.p)) Model", left, right)
end

# =============================================================================
# Impulse Response Functions
# =============================================================================

"""
    ImpulseResponse{T} <: AbstractImpulseResponse

Frequentist impulse response function container with optional confidence or identified-set bands.

# Fields
- `values::Array{T,3}`: Point-estimate impulse responses (`horizon × n_vars × n_shocks`).
- `ci_lower::Array{T,3}`: Lower band bounds (`horizon × n_vars × n_shocks`).
- `ci_upper::Array{T,3}`: Upper band bounds (`horizon × n_vars × n_shocks`).
- `horizon::Int`: Number of IRF horizons stored.
- `variables::Vector{String}`: Response variable names.
- `shocks::Vector{String}`: Structural shock names.
- `ci_type::Symbol`: Band construction method (`:none`, `:bootstrap`, `:theoretical`, or `:identified_set`).
- `_draws::Union{Nothing,Array{T,4}}`: Optional raw bootstrap or rotation draws used for cumulative IRF bands.
- `_conf_level::T`: Nominal confidence level associated with `ci_lower`/`ci_upper`.
- `manifest::Union{ReproManifest,Nothing}=nothing`: Optional reproducibility manifest populated by stochastic paths (also accepted as a keyword argument in the convenience constructor).
"""
struct ImpulseResponse{T<:AbstractFloat} <: AbstractImpulseResponse
    values::Array{T,3}
    ci_lower::Array{T,3}
    ci_upper::Array{T,3}
    horizon::Int
    variables::Vector{String}
    shocks::Vector{String}
    ci_type::Symbol
    _draws::Union{Nothing, Array{T,4}}
    _conf_level::T
    # Reproducibility manifest (T246/#345): populated by the bootstrap-IRF path,
    # `nothing` for deterministic/analytic IRFs. Kept last for `_with_manifest`
    # and v2 `.jld2` binary fixture compatibility.
    manifest::Union{ReproManifest,Nothing}
end

# Thread-safe side-table mapping mutable `_draws::Array{T,4}` buffers to ARRW/narrative
# importance weights without altering `ImpulseResponse`'s 10-field v2 binary schema.
const _IRF_WEIGHTS_LOCK = ReentrantLock()
const _IRF_DRAW_WEIGHTS = WeakKeyDict{Any, Any}()

function _attach_irf_weights!(ir::ImpulseResponse{T}, w::Union{Nothing,AbstractVector}) where {T}
    if w !== nothing && ir._draws !== nothing
        wv = Vector{T}(w)
        lock(_IRF_WEIGHTS_LOCK) do
            _IRF_DRAW_WEIGHTS[ir._draws] = wv
        end
    end
    ir
end

function _get_irf_weights(ir::ImpulseResponse{T}) where {T}
    ir._draws === nothing && return nothing
    lock(_IRF_WEIGHTS_LOCK) do
        get(_IRF_DRAW_WEIGHTS, ir._draws, nothing)
    end
end

# Backward-compatible constructors. The 9-arg form defaults `manifest` and optional
# importance `_weights` to `nothing` (attaching `_weights` to `_draws` when supplied);
# the 7-arg form additionally defaults draws/conf-level.
function ImpulseResponse{T}(values, ci_lower, ci_upper, horizon, variables, shocks, ci_type,
                            _draws, _conf_level; _weights=nothing, manifest=nothing) where {T}
    ir = ImpulseResponse{T}(values, ci_lower, ci_upper, horizon, variables, shocks, ci_type,
                            _draws, _conf_level, manifest)
    _attach_irf_weights!(ir, _weights)
end
ImpulseResponse{T}(values, ci_lower, ci_upper, horizon, variables, shocks, ci_type) where {T} =
    ImpulseResponse{T}(values, ci_lower, ci_upper, horizon, variables, shocks, ci_type,
                       nothing, zero(T), nothing)

"""
    BayesianImpulseResponse{T} <: AbstractImpulseResponse

Bayesian impulse response function container storing posterior point estimates and credible bands.

# Fields
- `quantiles::Array{T,4}`: Posterior quantile responses (`horizon × n_vars × n_shocks × n_quantiles`).
- `point_estimate::Array{T,3}`: Posterior central tendency (`horizon × n_vars × n_shocks`).
- `horizon::Int`: Number of IRF horizons stored.
- `variables::Vector{String}`: Response variable names.
- `shocks::Vector{String}`: Structural shock names.
- `quantile_levels::Vector{T}`: Posterior quantile probabilities (e.g., `[0.16, 0.5, 0.84]`).
- `_draws::Union{Nothing,Array{T,4}}`: Optional raw posterior draws retained for cumulative IRF bands.
- `n_requested::Int`: Number of posterior or rotation draws requested.
- `n_effective::Int`: Number of usable draws retained after stationarity and identification filtering.
- `n_failed::Int`: Number of dropped draws.
- `_weights::Union{Nothing,Vector{T}}`: Optional importance weights aligned with `_draws` (populated by set-identified ARRW/narrative paths).
- `_draw_indices::Union{Nothing,Vector{Int}}`: Optional originating reduced-form posterior draw indices aligned with `_draws` (for exact loading pairing in FAVAR panel projections).
"""
struct BayesianImpulseResponse{T<:AbstractFloat} <: AbstractImpulseResponse
    quantiles::Array{T,4}
    point_estimate::Array{T,3}
    horizon::Int
    variables::Vector{String}
    shocks::Vector{String}
    quantile_levels::Vector{T}
    _draws::Union{Nothing, Array{T,4}}
    # MC honesty counts (#244): posterior draws requested, usable, and dropped (failed to
    # solve / non-stationary / identification-rejected).
    n_requested::Int
    n_effective::Int
    n_failed::Int
    _weights::Union{Nothing, Vector{T}}
    _draw_indices::Union{Nothing, Vector{Int}}
end

BayesianImpulseResponse{T}(quantiles, point_estimate, horizon, variables, shocks,
                           quantile_levels, _draws, n_requested, n_effective, n_failed;
                           _weights=nothing, _draw_indices=nothing) where {T<:AbstractFloat} =
    BayesianImpulseResponse{T}(quantiles, point_estimate, horizon, variables, shocks,
                               quantile_levels, _draws, n_requested, n_effective, n_failed,
                               _weights, _draw_indices)

_get_irf_weights(ir::BayesianImpulseResponse) = ir._weights

# =============================================================================
# FEVD
# =============================================================================

"""
    FEVD{T} <: AbstractFEVD

Frequentist forecast error variance decomposition result across variables, structural shocks,
and forecast horizons.

# Fields
- `decomposition::Array{T,3}`: Raw forecast error variance contributions (`n_vars × n_shocks × horizon`).
- `proportions::Array{T,3}`: Variance shares (`n_vars × n_shocks × horizon`), summing to `1` across shocks for orthogonalized decompositions.
- `variables::Vector{String}`: Response variable names.
- `shocks::Vector{String}`: Structural shock names.
- `n_effective::Int`: Number of accepted rotations for set-identified summaries (`method=:sign`/`:narrative`); `0` for point-identified decompositions.
"""
struct FEVD{T<:AbstractFloat} <: AbstractFEVD
    decomposition::Array{T,3}
    proportions::Array{T,3}
    variables::Vector{String}
    shocks::Vector{String}
    n_effective::Int
end

# Backward-compatible constructor (pre-SID-05, no accepted-rotation count).
FEVD{T}(decomposition, proportions, variables, shocks) where {T} =
    FEVD{T}(decomposition, proportions, variables, shocks, 0)

"""
    BayesianFEVD{T} <: AbstractFEVD

Bayesian forecast error variance decomposition with posterior credible quantiles.
Axis order matches [`FEVD`](@ref) and [`LPFEVD`](@ref).

# Fields
- `quantiles::Array{T,4}`: Posterior quantile variance shares (`n_vars × n_shocks × horizon × n_quantiles`).
- `point_estimate::Array{T,3}`: Posterior point-estimate variance shares (`n_vars × n_shocks × horizon`).
- `horizon::Int`: Maximum forecast horizon.
- `variables::Vector{String}`: Response variable names.
- `shocks::Vector{String}`: Structural shock names.
- `quantile_levels::Vector{T}`: Posterior quantile probabilities (e.g., `[0.16, 0.5, 0.84]`).
- `n_requested::Int`: Number of posterior or rotation draws requested.
- `n_effective::Int`: Number of usable draws retained.
- `n_failed::Int`: Number of dropped draws.
"""
struct BayesianFEVD{T<:AbstractFloat} <: AbstractFEVD
    quantiles::Array{T,4}          # (variable, shock, horizon, quantile)
    point_estimate::Array{T,3}     # (variable, shock, horizon)
    horizon::Int
    variables::Vector{String}
    shocks::Vector{String}
    quantile_levels::Vector{T}
    # MC honesty counts (#244): posterior draws requested, usable, and dropped.
    n_requested::Int
    n_effective::Int
    n_failed::Int
end

# =============================================================================
# Priors
# =============================================================================

"""
    MinnesotaHyperparameters{T} <: AbstractPrior
    MinnesotaHyperparameters(; tau=3.0, decay=0.5, lambda=5.0, mu=2.0, omega=1.0)

Minnesota prior hyperparameters (Bańbura–Giannone–Reichlin stacked-dummy parameterization).

# Fields
- `tau::T`: Overall shrinkage as **inverse tightness**: dummy observations are divided by `tau`,
  so larger `tau` implies a looser prior.
- `decay::T`: Lag decay exponent; higher lags shrink toward zero faster (scaling ``\\ell^{\\text{decay}}``).
- `lambda::T`: Weight on the **sum-of-coefficients** prior (shrinking toward ``\\sum_\\ell A_\\ell = I``).
- `mu::T`: Weight on the **co-persistence / dummy-initial-observation** prior.
- `omega::T`: Residual-covariance prior weight (replications of the ``\\operatorname{diag}(\\hat{\\sigma})``
  dummy block); larger `omega` implies a tighter residual-covariance prior, while `omega <= 0` omits the block.

Note: `lambda` governs sum-of-coefficients and `mu` governs co-persistence (default `lambda=5, mu=2`).
"""
struct MinnesotaHyperparameters{T<:AbstractFloat} <: AbstractPrior
    tau::T
    decay::T
    lambda::T
    mu::T
    omega::T
end

function MinnesotaHyperparameters(; tau::Real=3.0, decay::Real=0.5,
                                   lambda::Real=5.0, mu::Real=2.0, omega::Real=1.0)
    T = promote_type(typeof(tau), typeof(decay), typeof(lambda), typeof(mu), typeof(omega))
    MinnesotaHyperparameters{T}(T(tau), T(decay), T(lambda), T(mu), T(omega))
end

# =============================================================================
# Sign-Identified Set (Baumeister & Hamilton 2015)
# =============================================================================

"""
    SignIdentifiedSet{T} <: AbstractAnalysisResult

Full identified set from sign-restricted SVAR identification.

Stores all accepted rotation matrices and corresponding IRFs, enabling
characterization of the identified set (Baumeister & Hamilton, 2015).

# Fields
- `Q_draws::Vector{Matrix{T}}` — accepted rotation matrices
- `irf_draws::Array{T,4}` — stacked IRFs (n_accepted × horizon × n × n)
- `n_accepted::Int` — number of accepted draws
- `n_total::Int` — total draws attempted
- `acceptance_rate::T` — fraction accepted
- `variables::Vector{String}` — variable names
- `shocks::Vector{String}` — shock names
- `weights::Vector{T}` — importance weights (uniform `1/n` for pure sign draws)
- `ess::T` — Kish effective sample size
- `ess_fraction::T` — `ess / n_accepted`
- `restrictions` — `nothing` or the `SVARRestrictions` that generated the set
"""
struct SignIdentifiedSet{T<:AbstractFloat} <: AbstractAnalysisResult
    Q_draws::Vector{Matrix{T}}
    irf_draws::Array{T,4}
    n_accepted::Int
    n_total::Int
    acceptance_rate::T
    variables::Vector{String}
    shocks::Vector{String}
    weights::Vector{T}
    ess::T
    ess_fraction::T
    restrictions::Any
end

function Base.show(io::IO, s::SignIdentifiedSet{T}) where {T}
    if get(io, :compact, false)
        print(io, "SignIdentifiedSet{$T}(accepted=$(s.n_accepted)/$(s.n_total), vars=$(length(s.variables)))")
        return
    end
    spec = Any[
        "Accepted draws"  "$(s.n_accepted) / $(s.n_total)";
        "Acceptance rate" _fmt_pct(s.acceptance_rate; digits=1);
        "Variables"       length(s.variables);
    ]
    if s.n_accepted > 0
        H = size(s.irf_draws, 2)
        spec = vcat(spec, Any["IRF horizon" (H > 0 ? "$H (h = 0..$(H - 1))" : "0")])
    end
    _pretty_table(io, spec;
        title="Sign-Identified Set",
        column_labels=["", ""],
        alignment=[:l, :r])
end
