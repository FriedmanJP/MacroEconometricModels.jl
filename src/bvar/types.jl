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
- `prior::Symbol`: Prior used (:normal or :minnesota)
- `sampler::Symbol`: Sampler used (:direct or :gibbs)
- `varnames::Vector{String}`: Variable names
- `manifest::Union{ReproManifest,Nothing}`: Provenance record when `estimate_bvar` was called with `seed=`; `reproduce(post)` re-runs from that seed
"""
struct BVARPosterior{T<:AbstractFloat}
    B_draws::Array{T,3}       # n_draws × k × n
    Sigma_draws::Array{T,3}   # n_draws × n × n
    n_draws::Int
    p::Int
    n::Int
    data::Matrix{T}
    prior::Symbol
    sampler::Symbol
    varnames::Vector{String}
    # Reproducibility manifest (T246/#345): seed + environment used to draw this
    # posterior; `nothing` unless `estimate_bvar` was called with `seed=`.
    manifest::Union{ReproManifest,Nothing}
end

# Backward-compatible constructor: the 9-arg positional form defaults the manifest
# to `nothing`, so every existing `BVARPosterior{T}(...)` call site is unchanged.
BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames;
                 manifest=nothing) where {T<:AbstractFloat} =
    BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, data, prior, sampler, varnames, manifest)

"""
    BVARForecast{T} <: AbstractForecastResult{T}

Bayesian VAR forecast with posterior credible intervals.

Fields: forecast (h×n), ci_lower (h×n), ci_upper (h×n), horizon, conf_level, point_estimate, varnames,
_draws (optional raw posterior draws, n_draws×h×n; populated by `forecast(...; store_draws=true)`, CF-05/#385).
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
end

# Backward-compatible constructor (no draws)
BVARForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, point_estimate, varnames) where {T} =
    BVARForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, point_estimate, varnames, nothing)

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
    lo_lbl = _quantile_pct_label(q_lo)
    med_lbl = _quantile_pct_label(q_med)
    hi_lbl = _quantile_pct_label(q_hi)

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
        data = Matrix{Any}(undef, n_show, 6)
        for i in 1:n_show
            col_draws = @view draws_eq[:, i]
            m = mean(col_draws)
            s = std(col_draws)
            ql = T(quantile(col_draws, q_lo))
            qm = T(quantile(col_draws, q_med))
            qh = T(quantile(col_draws, q_hi))
            data[i, 1] = coef_names[i]
            data[i, 2] = _fmt(m)
            data[i, 3] = _fmt(s)
            data[i, 4] = _fmt(ql)
            data[i, 5] = _fmt(qm)
            data[i, 6] = _fmt(qh)
        end
        _pretty_table(io, data;
            title = "Equation: $(vn[eq])",
            column_labels = ["", "Mean", "Std", lo_lbl, med_lbl, hi_lbl],
            alignment = [:l, :r, :r, :r, :r, :r],
        )
    end

    # Posterior mean of Σ
    Sigma_mean = dropdims(mean(post.Sigma_draws; dims=1); dims=1)
    _matrix_table(io, Sigma_mean, "Posterior Mean Σ";
        row_labels=vn,
        col_labels=vn)

    _manifest_footer(io, post.manifest)   # reproducibility footer (T246/#345), no-op if unset
end

Base.show(io::IO, post::BVARPosterior) = _show_bvar_posterior(io, post)
