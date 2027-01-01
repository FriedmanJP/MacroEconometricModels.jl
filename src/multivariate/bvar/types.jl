# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for Bayesian VAR posterior results.
"""

# =============================================================================
# Bayesian VAR Posterior
# =============================================================================

"""
    BVARPosterior{T} <: Any

Posterior draws from Bayesian VAR estimation.

Replaces MCMCChains.Chains — stores i.i.d. or Gibbs draws from the
Normal-Inverse-Wishart posterior directly.

# Fields
- `B_draws::Array{T,3}`: Coefficient draws (n_draws × k × n)
- `Sigma_draws::Array{T,3}`: Covariance draws (n_draws × n × n)
- `n_draws::Int`: Number of posterior draws
- `p::Int`: Number of VAR lags
- `n::Int`: Number of variables
- `data::Matrix{T}`: Original Y matrix (for residual computation downstream)
- `prior::Symbol`: Prior used (`:diffuse` or `:minnesota`)
- `sampler::Symbol`: Sampler used (:direct or :gibbs)
- `varnames::Vector{String}`: Variable names
- `manifest::Union{ReproManifest,Nothing}`: Provenance record when `estimate_bvar` was called with `seed=`; `reproduce(post)` re-runs from that seed
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BVARPosterior{T<:AbstractFloat} <: AbstractBayesianResult
    B_draws::Array{T,3}       # n_draws × k × n
    Sigma_draws::Array{T,3}   # n_draws × n × n
    n_draws::Int
    p::Int
    n::Int
    data::Matrix{T}
    prior::Symbol
    sampler::Symbol
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}
    # Reproducibility manifest (T246/#345): seed + environment used to draw this
    # posterior; `nothing` unless `estimate_bvar` was called with `seed=`.
    manifest::Union{ReproManifest,Nothing}
end

# Backward-compatible constructor: the 9-arg positional form defaults `dates` and `manifest`
# to `nothing`, so every existing `BVARPosterior{T}(...)` call site is unchanged.
BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames;
                 dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames, dates, manifest)

BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames,
                 manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames, nothing, manifest)

"""
    BVARForecast{T} <: AbstractForecastResult{T}

Bayesian VAR forecast with posterior credible intervals.

# Fields
- `forecast::Matrix{T}`: Point forecast matrix (`horizon × n`).
- `ci_lower::Matrix{T}`: Lower credible interval bound (`horizon × n`).
- `ci_upper::Matrix{T}`: Upper credible interval bound (`horizon × n`).
- `horizon::Int`: Forecast horizon.
- `conf_level::T`: Nominal credible interval level (e.g., `0.68`).
- `point_estimate::Symbol`: Central tendency summary used (`:mean` or `:median`).
- `varnames::Vector{String}`: Names of the forecasted variables.
- `_draws::Union{Nothing,Array{T,3}}`: Optional raw posterior forecast draws (`n_draws × horizon × n`); populated when `forecast(...; store_draws=true)`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BVARForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    horizon::Int
    conf_level::T
    point_estimate::Symbol
    varnames::Vector{String}
    # Optional raw posterior forecast draws (n_draws × h × n) for consumers that
    # need forecast uncertainty beyond quantiles (e.g. policy_forecast; CF-05/#385).
    _draws::Union{Nothing,Array{T,3}}
    dates::Union{Nothing,Vector{String}}
end

BVARForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, point_estimate,
                varnames, _draws) where {T<:AbstractFloat} =
    BVARForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, point_estimate,
                    varnames, _draws, nothing)

function Base.show(io::IO, fc::BVARForecast{T}) where {T}
    n_vars = length(fc.varnames)
    ci_pct = round(Int, 100 * fc.conf_level)

    spec = Any[
        "Horizon"     fc.horizon;
        "Variables"   n_vars;
        "Credibility" "$(ci_pct)%"
    ]
    _pretty_table(io, spec;
        title = "Bayesian VAR Forecast",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # Per-variable forecast table. Label the band with one decimal so a 95% CI reads
    # 2.5%/97.5% (round(Int, 2.5000…) gave the mislabeled 3%/97%). (S9/T170)
    lo_label = _fmt_pct((1 - fc.conf_level) / 2)
    hi_label = _fmt_pct((1 + fc.conf_level) / 2)
    for vi in 1:n_vars
        data = Matrix{Any}(undef, fc.horizon, 4)
        for h in 1:fc.horizon
            data[h, 1] = h
            data[h, 2] = _fmt(fc.forecast[h, vi])
            data[h, 3] = _fmt(fc.ci_lower[h, vi])
            data[h, 4] = _fmt(fc.ci_upper[h, vi])
        end
        _pretty_table(io, data;
            title = "$(fc.varnames[vi])",
            column_labels = ["h", fc.point_estimate == :median ? "Post. Median" : "Post. Mean", lo_label, hi_label],
            alignment = [:r, :r, :r, :r],
        )
    end
end

Base.size(post::BVARPosterior, dim::Int) = dim == 1 ? post.n_draws : throw(ArgumentError(
    "size(::BVARPosterior, dim): BVARPosterior is 1-dimensional (n_draws=$(post.n_draws)), got dim=$dim."))
Base.length(post::BVARPosterior) = post.n_draws

function _show_bvar_posterior(io::IO, post::BVARPosterior{T};
                              conf_level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(conf_level)
    q_lo, q_med, q_hi = _conf_level_to_quantiles(lv)

    k = size(post.B_draws, 2)  # parameters per equation

    # Specification table
    spec_data = Any[
        "Variables"     post.n;
        "Lags"          post.p;
        "Draws"         post.n_draws;
        "Prior"         _label(post.prior);
        "Sampler"       _label(post.sampler);
        "Parameters/eq" k
    ]
    _pretty_table(io, spec_data;
        title = "Bayesian VAR — BVAR($(post.p))",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # Build coefficient names
    vn = post.varnames
    coef_names = String[_INTERCEPT_LABEL]
    for l in 1:post.p
        for v in 1:post.n
            push!(coef_names, "$(vn[v]).L$l")
        end
    end
    while length(coef_names) < k
        push!(coef_names, "x$(length(coef_names)+1)")
    end

    # Per-equation posterior summary
    for eq in 1:post.n
        draws_eq = post.B_draws[:, :, eq]  # n_draws × k
        n_show = min(k, size(draws_eq, 2))
        means = Vector{T}(undef, n_show)
        stds = Vector{T}(undef, n_show)
        q_lo_vals = Vector{T}(undef, n_show)
        q_med_vals = Vector{T}(undef, n_show)
        q_hi_vals = Vector{T}(undef, n_show)
        for i in 1:n_show
            col_draws = @view draws_eq[:, i]
            means[i] = T(mean(col_draws))
            stds[i] = T(std(col_draws))
            q_lo_vals[i] = T(quantile(col_draws, q_lo))
            q_med_vals[i] = T(quantile(col_draws, q_med))
            q_hi_vals[i] = T(quantile(col_draws, q_hi))
        end
        _bayesian_summary_table(io, "Equation: $(vn[eq])",
                                coef_names[1:n_show], means, stds,
                                q_lo_vals, q_med_vals, q_hi_vals; conf_level=lv)
    end

    # Posterior mean of Σ
    Sigma_mean = dropdims(mean(post.Sigma_draws; dims=1); dims=1)
    _matrix_table(io, Sigma_mean, "Posterior Mean Σ";
        row_labels=vn,
        col_labels=vn)

    _manifest_footer(io, post.manifest)   # reproducibility footer (T246/#345), no-op if unset
end

Base.show(io::IO, post::BVARPosterior) = _show_bvar_posterior(io, post)

# Resolve `central` (Law U3 canonical) alongside legacy `point_estimate` on BVARPosterior
# methods without silently swallowing `central=:median` via variadic `kwargs...` (#1045).
function _resolve_bvar_central(point_estimate::Symbol, central::Union{Nothing,Symbol})::Symbol
    est = if central === nothing
        point_estimate
    elseif point_estimate === :mean || point_estimate === central
        central
    else
        throw(ArgumentError(
            "Conflicting central=:$central and point_estimate=:$point_estimate; pass only one."))
    end
    est in (:mean, :median) ||
        throw(ArgumentError("central/point_estimate must be :mean or :median, got :$est"))
    return est
end

# Subsample leading posterior draws when an innovation-accounting caller passes `n_draws`
# (matching `forecast(::BVARPosterior; n_draws=...)` and `irf(::TVPVARPosterior; n_draws=...)`).
function _subsample_bvar_posterior(post::BVARPosterior{T},
                                   n_draws::Union{Nothing,Int}) where {T<:AbstractFloat}
    n_draws === nothing && return post
    n_draws >= 1 || throw(ArgumentError("n_draws must be positive, got $n_draws"))
    n_use = min(n_draws, post.n_draws)
    n_use == post.n_draws && return post
    return BVARPosterior{T}(post.B_draws[1:n_use, :, :], post.Sigma_draws[1:n_use, :, :],
                            n_use, post.p, post.n, post.data, post.prior, post.sampler,
                            post.varnames, post.dates, post.manifest)
end
