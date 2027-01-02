# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel marginal effects for PanelLogitModel and PanelProbitModel.

Computes average marginal effects (AME) with delta-method standard errors,
handling pooled, FE, RE, and CRE specifications appropriately.
"""


# =============================================================================
# Panel Marginal Effects — Logit
# =============================================================================

"""
    marginal_effects(m::PanelLogitModel{T}; conf_level=DEFAULT_CI_MICRO, n_quadrature=12) -> MarginalEffects{T}

Compute average marginal effects from a panel logit model with delta-method SEs.

# Formulas by model type
- **Pooled**: AME_j = (1/n) sum_i Lambda(x_i'beta)(1-Lambda(x_i'beta)) * beta_j (or discrete
  first difference `Lambda(x_i'beta | x_j=1) - Lambda(x_i'beta | x_j=0)` for binary `{0,1}` indicators)
- **FE (conditional)**: Not identified — entity fixed effects α_i are conditioned out by
  Chamberlain (1980), so probability-scale marginal effects are unidentified and throw `ArgumentError`.
  Use odds ratios `exp.(coef(m))` or `:re` / `:cre` for identified average partial effects.
- **RE**: AME_j integrated over `alpha ~ N(0, sigma_u^2)` via Gauss-Hermite quadrature, with
  delta-method SEs propagating joint uncertainty in `(beta, log_sigma_u)`.
- **CRE**: Same as RE but only reports AMEs for original variables (not group-mean augmented ones),
  propagating joint uncertainty across `(beta_orig, beta_mean, log_sigma_u)`.

# Arguments
- `m::PanelLogitModel{T}` -- estimated panel logit model
- `conf_level::Real` -- confidence level for CIs (default `0.90`, `DEFAULT_CI_MICRO`)
- `n_quadrature::Int` -- number of Gauss-Hermite quadrature points for RE/CRE (default 12)

# Returns
`MarginalEffects{T}` with AMEs, delta-method SEs, z-stats, p-values, and CIs.

# References
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
- Cameron, A. C. & Trivedi, P. K. (2005). *Microeconometrics*. Cambridge University Press.
"""
function marginal_effects(m::PanelLogitModel{T};
                          conf_level::Real=DEFAULT_CI_MICRO,
                          n_quadrature::Int=12) where {T<:AbstractFloat}
    lv = T(_validate_conf_level(conf_level))
    if m.method == :pooled
        return _panel_logit_ame_pooled(m, lv)
    elseif m.method == :fe
        throw(ArgumentError(
            "marginal_effects is not identified for fixed-effects conditional logit (model=:fe): " *
            "entity fixed effects α_i are conditioned out by Chamberlain (1980) and cannot be " *
            "recovered, so probability-scale marginal effects Λ(x'β + α_i)(1 - Λ(x'β + α_i))β " *
            "are unidentified (setting α_i = 0 is arbitrary and not location-invariant). " *
            "Use odds ratios exp.(coef(m)) or estimate a random-effects / correlated-random-effects " *
            "model (model=:re or model=:cre) for identified average partial effects."))
    elseif m.method == :re
        return _panel_logit_ame_re(m, lv, n_quadrature)
    elseif m.method == :cre
        return _panel_logit_ame_cre(m, lv, n_quadrature)
    else
        throw(ArgumentError("Unsupported method: $(m.method)"))
    end
end

# =============================================================================
# Panel Marginal Effects — Probit
# =============================================================================

"""
    marginal_effects(m::PanelProbitModel{T}; conf_level=DEFAULT_CI_MICRO, n_quadrature=12) -> MarginalEffects{T}

Compute average marginal effects from a panel probit model with delta-method SEs.

# Formulas by model type
- **Pooled**: AME_j = (1/n) sum_i phi(x_i'beta) * beta_j
- **RE**: AME_j = (1/n) sum_i integral phi(x_i'beta + sigma_u*sqrt(2)*u) * beta_j * w(u) du
- **CRE**: Same as RE but only reports AMEs for original variables

# Arguments
- `m::PanelProbitModel{T}` -- estimated panel probit model
- `conf_level::Real` -- confidence level for CIs (default `0.90`, `DEFAULT_CI_MICRO`)
- `n_quadrature::Int` -- Gauss-Hermite quadrature points for RE/CRE (default 12)

# Returns
`MarginalEffects{T}` with AMEs, delta-method SEs, z-stats, p-values, and CIs.
"""
function marginal_effects(m::PanelProbitModel{T};
                          conf_level::Real=DEFAULT_CI_MICRO,
                          n_quadrature::Int=12) where {T<:AbstractFloat}
    lv = T(_validate_conf_level(conf_level))
    if m.method == :pooled
        return _panel_probit_ame_pooled(m, lv)
    elseif m.method == :re
        return _panel_probit_ame_re(m, lv, n_quadrature)
    elseif m.method == :cre
        return _panel_probit_ame_cre(m, lv, n_quadrature)
    else
        throw(ArgumentError("Unsupported method: $(m.method)"))
    end
end

# =============================================================================
# Full (β, log σ_u) Covariance Reconstruction for RE/CRE Delta-Method SEs (B5)
# =============================================================================

function _re_logit_full_vcov(m::PanelLogitModel{T}, n_quad::Int) where {T<:AbstractFloat}
    sigma_u = max(something(m.sigma_u, zero(T)), T(1e-12))
    theta = vcat(m.beta, log(sigma_u))
    groups = m.data.group_id
    unique_groups = sort(unique(groups))
    group_obs = _group_index_map(groups)
    nodes, weights = _gauss_hermite_nodes_weights(n_quad)
    _, info_L, group_scores = _re_logit_agh_score_info(theta, m.y, m.X, unique_groups,
                                                       group_obs, nodes, weights)
    _re_logit_vcov(info_L, group_scores, m.n_obs, m.cov_type)
end

function _re_probit_full_vcov(m::PanelProbitModel{T}, n_quad::Int) where {T<:AbstractFloat}
    sigma_u = max(something(m.sigma_u, zero(T)), T(1e-12))
    theta = vcat(m.beta, log(sigma_u))
    groups = m.data.group_id
    unique_groups = sort(unique(groups))
    group_obs = _group_index_map(groups)
    nodes, weights = _gauss_hermite_nodes_weights(n_quad)
    _, info_L, group_scores = _re_probit_agh_score_info(theta, m.y, m.X, unique_groups,
                                                        group_obs, nodes, weights)
    _re_logit_vcov(info_L, group_scores, m.n_obs, m.cov_type)
end

# Overflow-safe unclamped logistic helpers for exact delta-method derivatives
@inline function _panel_logit_cdf(eta::T) where {T<:AbstractFloat}
    _agh_logistic(eta)
end
@inline function _panel_logit_pdf(eta::T) where {T<:AbstractFloat}
    p = _agh_logistic(eta)
    p * (one(T) - p)
end
@inline function _panel_logit_pdf_deriv(eta::T) where {T<:AbstractFloat}
    p = _agh_logistic(eta)
    p * (one(T) - p) * (one(T) - T(2) * p)
end

# =============================================================================
# Pooled Logit AME (discrete {0,1} differences for binary indicators, B13/M4)
# =============================================================================

function _panel_logit_ame_pooled(m::PanelLogitModel{T}, conf_level::T) where {T}
    X = m.X
    beta = m.beta
    V = m.vcov_mat
    n, k = size(X)
    kinds = _me_column_kinds(X)

    me = zeros(T, k)
    G = zeros(T, k, k)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        eta_i = dot(xi, beta)
        f_i = _panel_logit_pdf(eta_i)
        fp_i = _panel_logit_pdf_deriv(eta_i)

        for j in 1:k
            if kinds[j] == :continuous
                me[j] += f_i * beta[j]
                for l in 1:k
                    G[j, l] += (j == l ? f_i : zero(T)) + fp_i * beta[j] * xi[l]
                end
            elseif kinds[j] == :binary
                eta1 = eta_i + (one(T) - xi[j]) * beta[j]
                eta0 = eta_i - xi[j] * beta[j]
                me[j] += _panel_logit_cdf(eta1) - _panel_logit_cdf(eta0)
                f1 = _panel_logit_pdf(eta1)
                f0 = _panel_logit_pdf(eta0)
                df = f1 - f0
                for l in 1:k
                    G[j, l] += l == j ? f1 : df * xi[l]
                end
            end
        end
    end

    me ./= T(n)
    G ./= T(n)

    _panel_me_finalize(me, G, V, m.varnames, conf_level)
end

# =============================================================================
# RE & CRE Logit AME — GH quadrature + full (β, log σ_u) Jacobian + binary Δ
# =============================================================================

function _panel_logit_re_ame_core(m::PanelLogitModel{T}, n_quad::Int) where {T<:AbstractFloat}
    X = m.X
    beta = m.beta
    sigma_u = something(m.sigma_u, zero(T))
    n, k = size(X)
    kinds = _me_column_kinds(X)
    nodes, weights = _gauss_hermite_nodes_weights(n_quad)
    inv_sqrt_pi = one(T) / sqrt(T(pi))
    sqrt2 = sqrt(T(2))

    me = zeros(T, k)
    G = zeros(T, k, k + 1)  # columns 1:k are ∂AME/∂β, column k+1 is ∂AME/∂(log σ_u)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        eta_i = dot(xi, beta)

        for q in 1:n_quad
            alpha = sqrt2 * sigma_u * T(nodes[q])   # ∂α/∂(log σ_u) == α
            wq = T(weights[q]) * inv_sqrt_pi
            eta_q = eta_i + alpha
            f_q = _panel_logit_pdf(eta_q)
            fp_q = _panel_logit_pdf_deriv(eta_q)

            for j in 1:k
                if kinds[j] == :continuous
                    me[j] += wq * f_q * beta[j]
                    for l in 1:k
                        G[j, l] += wq * ((j == l ? f_q : zero(T)) + fp_q * beta[j] * xi[l])
                    end
                    G[j, k + 1] += wq * fp_q * beta[j] * alpha
                elseif kinds[j] == :binary
                    eta1_q = eta_q + (one(T) - xi[j]) * beta[j]
                    eta0_q = eta_q - xi[j] * beta[j]
                    me[j] += wq * (_panel_logit_cdf(eta1_q) - _panel_logit_cdf(eta0_q))
                    f1 = _panel_logit_pdf(eta1_q)
                    f0 = _panel_logit_pdf(eta0_q)
                    df = f1 - f0
                    for l in 1:k
                        G[j, l] += wq * (l == j ? f1 : df * xi[l])
                    end
                    G[j, k + 1] += wq * df * alpha
                end
            end
        end
    end

    me ./= T(n)
    G ./= T(n)
    V_full = _re_logit_full_vcov(m, n_quad)
    return me, G, V_full
end

function _panel_logit_ame_re(m::PanelLogitModel{T}, conf_level::T, n_quad::Int) where {T}
    me, G, V_full = _panel_logit_re_ame_core(m, n_quad)
    _panel_me_finalize(me, G, V_full, m.varnames, conf_level)
end

function _panel_logit_ame_cre(m::PanelLogitModel{T}, conf_level::T, n_quad::Int) where {T}
    me_full, G_full, V_full = _panel_logit_re_ame_core(m, n_quad)

    # Identify original variable indices: varnames that do NOT end with "_mean" and != "_cons"
    orig_idx = Int[]
    for (j, vn) in enumerate(m.varnames)
        if !endswith(vn, "_mean") && vn != "_cons"
            push!(orig_idx, j)
        end
    end

    me = me_full[orig_idx]
    G_sub = G_full[orig_idx, :]  # K_orig × (k_full + 1), includes _mean and log_sigma_u
    var_me = G_sub * V_full * G_sub'
    se = _safe_diag_se(var_me)

    vn_orig = m.varnames[orig_idx]
    _panel_me_stats(me, se, vn_orig, conf_level)
end

# =============================================================================
# Pooled Probit AME (discrete {0,1} differences for binary indicators, B13/M4)
# =============================================================================

function _panel_probit_ame_pooled(m::PanelProbitModel{T}, conf_level::T) where {T}
    X = m.X
    beta = m.beta
    V = m.vcov_mat
    n, k = size(X)
    kinds = _me_column_kinds(X)

    me = zeros(T, k)
    G = zeros(T, k, k)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        eta_i = dot(xi, beta)
        f_i = _probit_pdf(eta_i)
        fp_i = _probit_pdf_deriv(eta_i)

        for j in 1:k
            if kinds[j] == :continuous
                me[j] += f_i * beta[j]
                for l in 1:k
                    G[j, l] += (j == l ? f_i : zero(T)) + fp_i * beta[j] * xi[l]
                end
            elseif kinds[j] == :binary
                eta1 = eta_i + (one(T) - xi[j]) * beta[j]
                eta0 = eta_i - xi[j] * beta[j]
                me[j] += _probit_cdf(eta1) - _probit_cdf(eta0)
                f1 = _probit_pdf(eta1)
                f0 = _probit_pdf(eta0)
                df = f1 - f0
                for l in 1:k
                    G[j, l] += l == j ? f1 : df * xi[l]
                end
            end
        end
    end

    me ./= T(n)
    G ./= T(n)

    _panel_me_finalize(me, G, V, m.varnames, conf_level)
end

# =============================================================================
# RE & CRE Probit AME — Exact closed-form E_α[Φ(η + α)] = Φ(η / √(1 + σ_u²))
# with full (β, log σ_u) Jacobian + discrete {0,1} differences (B5, B13/M4)
# =============================================================================

function _panel_probit_re_ame_core(m::PanelProbitModel{T}, n_quad::Int) where {T<:AbstractFloat}
    X = m.X
    beta = m.beta
    sigma_u = something(m.sigma_u, zero(T))
    n, k = size(X)
    kinds = _me_column_kinds(X)

    s2 = one(T) + sigma_u^2
    s = sqrt(s2)
    inv_s = one(T) / s
    inv_s2 = one(T) / s2
    sig2_over_s2 = (sigma_u^2) * inv_s2

    me = zeros(T, k)
    G = zeros(T, k, k + 1)  # columns 1:k are ∂AME/∂β, column k+1 is ∂AME/∂(log σ_u)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        eta_i = dot(xi, beta)
        u_i = eta_i * inv_s
        phi_i = _probit_pdf(u_i)

        for j in 1:k
            if kinds[j] == :continuous
                # E_α[φ(η + α) β_j] = φ(η/s) * β_j / s
                scale_j = phi_i * beta[j] * inv_s
                me[j] += scale_j
                for l in 1:k
                    G[j, l] += (j == l ? phi_i * inv_s : zero(T)) - u_i * phi_i * beta[j] * xi[l] * inv_s2
                end
                # ∂/∂(log σ_u) [φ(u) β_j / s] = φ(u) (β_j / s) * (σ_u² / s²) * (u² - 1)
                G[j, k + 1] += scale_j * sig2_over_s2 * (u_i^2 - one(T))
            elseif kinds[j] == :binary
                eta1 = eta_i + (one(T) - xi[j]) * beta[j]
                eta0 = eta_i - xi[j] * beta[j]
                u1 = eta1 * inv_s
                u0 = eta0 * inv_s
                me[j] += _probit_cdf(u1) - _probit_cdf(u0)
                phi1 = _probit_pdf(u1)
                phi0 = _probit_pdf(u0)
                dphi = phi1 - phi0
                for l in 1:k
                    G[j, l] += (l == j ? phi1 : dphi * xi[l]) * inv_s
                end
                # ∂/∂(log σ_u) [Φ(u1) - Φ(u0)] = -(σ_u² / s²) * (u1 φ(u1) - u0 φ(u0))
                G[j, k + 1] += -sig2_over_s2 * (u1 * phi1 - u0 * phi0)
            end
        end
    end

    me ./= T(n)
    G ./= T(n)
    V_full = _re_probit_full_vcov(m, n_quad)
    return me, G, V_full
end

function _panel_probit_ame_re(m::PanelProbitModel{T}, conf_level::T, n_quad::Int) where {T}
    me, G, V_full = _panel_probit_re_ame_core(m, n_quad)
    _panel_me_finalize(me, G, V_full, m.varnames, conf_level)
end

function _panel_probit_ame_cre(m::PanelProbitModel{T}, conf_level::T, n_quad::Int) where {T}
    me_full, G_full, V_full = _panel_probit_re_ame_core(m, n_quad)

    # Identify original variable indices
    orig_idx = Int[]
    for (j, vn) in enumerate(m.varnames)
        if !endswith(vn, "_mean") && vn != "_cons"
            push!(orig_idx, j)
        end
    end

    me = me_full[orig_idx]
    G_sub = G_full[orig_idx, :]  # K_orig × (k_full + 1), includes _mean and log_sigma_u
    var_me = G_sub * V_full * G_sub'
    se = _safe_diag_se(var_me)

    vn_orig = m.varnames[orig_idx]
    _panel_me_stats(me, se, vn_orig, conf_level)
end

# =============================================================================
# Shared Finalization Helpers
# =============================================================================

"""Compute SE from full Jacobian G and vcov V, then build MarginalEffects.
Drops intercept columns (`_cons` / `const` / etc.) — their AMEs are not interpretable."""
function _panel_me_finalize(me::Vector{T}, G::Matrix{T}, V::Matrix{T},
                             varnames::Vector{String}, conf_level::T) where {T}
    keep = findall(v -> _display_intercept(v) != _INTERCEPT_LABEL, varnames)
    isempty(keep) && (keep = collect(eachindex(varnames)))
    me_k = me[keep]
    G_k = G[keep, :]
    vn_k = varnames[keep]
    var_me = G_k * V * G_k'
    se = _safe_diag_se(var_me)
    _panel_me_stats(me_k, se, vn_k, conf_level)
end

"""Build MarginalEffects from AME vector and SE vector."""
function _panel_me_stats(me::Vector{T}, se::Vector{T},
                          varnames::Vector{String}, conf_level::T) where {T}
    # Drop intercept rows if any slipped through (e.g. CRE path)
    keep = findall(v -> _display_intercept(v) != _INTERCEPT_LABEL, varnames)
    if !isempty(keep) && length(keep) < length(varnames)
        me = me[keep]
        se = se[keep]
        varnames = varnames[keep]
    end
    k = length(me)
    se_out = copy(se)
    z_stat = Vector{T}(undef, k)
    p_values = Vector{T}(undef, k)
    z_crit = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    ci_lower = Vector{T}(undef, k)
    ci_upper = Vector{T}(undef, k)
    @inbounds for j in 1:k
        if !isfinite(se_out[j]) || se_out[j] <= zero(T)
            se_out[j] = T(NaN)
            z_stat[j] = T(NaN)
            p_values[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        else
            z_stat[j] = me[j] / se_out[j]
            p_values[j] = T(2 * ccdf(Normal(), abs(z_stat[j])))
            ci_lower[j] = me[j] - z_crit * se_out[j]
            ci_upper[j] = me[j] + z_crit * se_out[j]
        end
    end

    MarginalEffects{T}(
        me, se_out, z_stat, p_values,
        ci_lower, ci_upper,
        copy(varnames), :ame, conf_level
    )
end
