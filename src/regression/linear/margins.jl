# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Marginal effects and odds ratios for binary response models (Logit/Probit).

Implements average marginal effects (AME), marginal effects at the mean (MEM),
marginal effects at representative values (MER), and odds ratios with
delta-method standard errors.
"""


# =============================================================================
# Link Function Helpers
# =============================================================================

"""
    _logit_pdf(eta) -> f(eta)

Logistic PDF: f(eta) = exp(-eta) / (1 + exp(-eta))^2 = p(1-p).
"""
function _logit_pdf(eta::T) where {T<:AbstractFloat}
    p = one(T) / (one(T) + exp(-eta))
    p = clamp(p, T(1e-10), one(T) - T(1e-10))
    p * (one(T) - p)
end

"""
    _logit_pdf_deriv(eta) -> f'(eta)

Derivative of the logistic PDF: f'(eta) = p(1-p)(1-2p).
"""
function _logit_pdf_deriv(eta::T) where {T<:AbstractFloat}
    p = one(T) / (one(T) + exp(-eta))
    p = clamp(p, T(1e-10), one(T) - T(1e-10))
    p * (one(T) - p) * (one(T) - 2 * p)
end

"""
    _probit_pdf(eta) -> phi(eta)

Standard normal PDF evaluated at eta.
"""
function _probit_pdf(eta::T) where {T<:AbstractFloat}
    T(pdf(Normal(zero(T), one(T)), eta))
end

"""
    _probit_pdf_deriv(eta) -> phi'(eta)

Derivative of the standard normal PDF: phi'(eta) = -eta * phi(eta).
"""
function _probit_pdf_deriv(eta::T) where {T<:AbstractFloat}
    -eta * _probit_pdf(eta)
end

"""
    _logit_cdf(eta) -> F(eta)

Logistic CDF: F(eta) = 1 / (1 + exp(-eta)).
"""
function _logit_cdf(eta::T) where {T<:AbstractFloat}
    one(T) / (one(T) + exp(-eta))
end

"""
    _probit_cdf(eta) -> Phi(eta)

Standard normal CDF evaluated at eta.
"""
function _probit_cdf(eta::T) where {T<:AbstractFloat}
    T(cdf(Normal(zero(T), one(T)), eta))
end

"""
    _me_column_kinds(X) -> Vector{Symbol}

Classify each regressor column for marginal-effect computation:
`:intercept` (all ones), `:binary` (all values in {0,1}), or `:continuous`.
"""
function _me_column_kinds(X::Matrix{T}) where {T<:AbstractFloat}
    k = size(X, 2)
    kinds = Vector{Symbol}(undef, k)
    @inbounds for j in 1:k
        col = @view X[:, j]
        if all(==(one(T)), col)
            kinds[j] = :intercept
        elseif all(v -> v == zero(T) || v == one(T), col)
            kinds[j] = :binary
        else
            kinds[j] = :continuous
        end
    end
    kinds
end

# Marginal effects and delta-method Jacobian rows at a single evaluation point x0
# (used by MEM and MER). Continuous: me_j = f(eta)*beta_j. Binary: discrete change
# me_j = F(eta | x_j=1) - F(eta | x_j=0). Intercept: row left at zero (NaN assigned
# by the caller after the delta-method variance is formed).
function _me_at_point!(me::Vector{T}, G::Matrix{T}, x0::Vector{T}, beta::Vector{T},
                       kinds::Vector{Symbol}, f_pdf::Function, f_pdf_deriv::Function,
                       f_cdf::Function) where {T<:AbstractFloat}
    k = length(beta)
    eta_pt = dot(x0, beta)
    f_pt = f_pdf(eta_pt)
    fp_pt = f_pdf_deriv(eta_pt)
    @inbounds for j in 1:k
        if kinds[j] == :continuous
            me[j] = f_pt * beta[j]
            for l in 1:k
                G[j, l] = (j == l ? f_pt : zero(T)) + fp_pt * beta[j] * x0[l]
            end
        elseif kinds[j] == :binary
            eta1 = eta_pt + (one(T) - x0[j]) * beta[j]
            eta0 = eta_pt - x0[j] * beta[j]
            me[j] = f_cdf(eta1) - f_cdf(eta0)
            f1 = f_pdf(eta1)
            f0 = f_pdf(eta0)
            for l in 1:k
                G[j, l] = l == j ? f1 : (f1 - f0) * x0[l]
            end
        else  # :intercept
            me[j] = zero(T)
            for l in 1:k
                G[j, l] = zero(T)
            end
        end
    end
    nothing
end

# =============================================================================
# Shared Implementation
# =============================================================================

"""
    _marginal_effects_impl(m, link, type, at, conf_level) -> MarginalEffects{T}

Shared implementation for computing marginal effects from binary response models.

# Arguments
- `m` — LogitModel or ProbitModel
- `link::Symbol` — :logit or :probit
- `type::Symbol` — :ame (average), :mem (at-mean), :mer (at-representative)
- `at::Union{Nothing,AbstractDict}` — evaluation points for :mer (Dict mapping column index, `String`, or `Symbol` to value)
- `conf_level::Real` — confidence level for CIs

# Formulas
Continuous regressors:
- AME: (1/N) sum_i f(X_i beta) * beta_j
- MEM: f(X_bar beta) * beta_j
- MER: f(x_0 beta) * beta_j at user-specified x_0

Binary {0,1} regressors use the discrete change (discrete marginal effects for
indicator variables): ME_j = F(eta | x_j = 1) - F(eta | x_j = 0), averaged over observations
for AME or evaluated at the point for MEM/MER, with F the link CDF.

The intercept column (all ones) has no marginal effect: its entries are NaN.

Delta method: Var(ME) = G' Var(beta) G where G = d(marginal effect)/d(beta).
"""
function _marginal_effects_impl(m, link::Symbol, type::Symbol,
                                 at::Union{Nothing,AbstractDict}, conf_level::Real)
    T = eltype(m.beta)
    X = m.X
    beta = m.beta
    V = m.vcov_mat
    n, k = size(X)

    # Select PDF, its derivative, and CDF based on link
    f_pdf = link == :logit ? _logit_pdf : _probit_pdf
    f_pdf_deriv = link == :logit ? _logit_pdf_deriv : _probit_pdf_deriv
    f_cdf = link == :logit ? _logit_cdf : _probit_cdf

    kinds = _me_column_kinds(X)

    # ---- Compute marginal effects and Jacobian G ----
    me = Vector{T}(undef, k)
    G = Matrix{T}(undef, k, k)

    if type == :ame
        # Average Marginal Effects.
        # Continuous j: (1/N) sum_i f(eta_i) * beta_j,
        #   G[j,l] = (1/N) sum_i [(j==l ? f_i : 0) + f'(eta_i) * beta_j * x_il]
        # Binary j: (1/N) sum_i [F(eta_i | x_j=1) - F(eta_i | x_j=0)],
        #   G[j,l] = (1/N) sum_i [(f(eta1_i) - f(eta0_i)) * x_il]  (l != j),
        #   G[j,j] = (1/N) sum_i f(eta1_i)

        me .= zero(T)
        G .= zero(T)

        @inbounds for i in 1:n
            xi = @view X[i, :]
            eta_i = dot(xi, beta)
            f_i = f_pdf(eta_i)
            fp_i = f_pdf_deriv(eta_i)

            for j in 1:k
                if kinds[j] == :continuous
                    me[j] += f_i * beta[j]
                    for l in 1:k
                        G[j, l] += (j == l ? f_i : zero(T)) + fp_i * beta[j] * xi[l]
                    end
                elseif kinds[j] == :binary
                    eta1 = eta_i + (one(T) - xi[j]) * beta[j]
                    eta0 = eta_i - xi[j] * beta[j]
                    me[j] += f_cdf(eta1) - f_cdf(eta0)
                    f1 = f_pdf(eta1)
                    f0 = f_pdf(eta0)
                    for l in 1:k
                        G[j, l] += l == j ? f1 : (f1 - f0) * xi[l]
                    end
                end
                # :intercept — row stays zero; NaN assigned after the delta method
            end
        end

        me ./= T(n)
        G ./= T(n)

    elseif type == :mem
        # Marginal Effects at the Mean
        x_bar = vec(mean(X, dims=1))
        _me_at_point!(me, G, x_bar, beta, kinds, f_pdf, f_pdf_deriv, f_cdf)

    elseif type == :mer
        # Marginal Effects at Representative values
        at === nothing && throw(ArgumentError("at must be provided for type=:mer"))

        # Start with sample mean, then override specified values
        x_0 = vec(mean(X, dims=1))
        for (key, val) in at
            col_idx = if key isa Integer
                1 <= key <= k || throw(ArgumentError("at key $key out of range [1, $k]"))
                Int(key)
            elseif key isa AbstractString || key isa Symbol
                idx = findfirst(==(string(key)), m.varnames)
                idx === nothing && throw(ArgumentError(
                    "Variable '$key' not found in model varnames $(m.varnames)"))
                idx
            else
                throw(ArgumentError(
                    "at keys must be Integer, String, or Symbol; got $(typeof(key))"))
            end
            x_0[col_idx] = T(val)
        end

        _me_at_point!(me, G, x_0, beta, kinds, f_pdf, f_pdf_deriv, f_cdf)
    else
        throw(ArgumentError("type must be :ame, :mem, or :mer; got :$type"))
    end

    # ---- Delta-method standard errors ----
    # Var(ME) = G V G'  (intercept rows of G are zero, so they do not pollute others)
    var_me = G * V * G'
    se = _safe_diag_se(var_me)

    # ---- z-statistics, p-values & CIs (mask intercept, omitted, and non-positive SE) ----
    omitted = _infer_omitted_mask(X, beta, V)
    z_crit = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    z_stat = Vector{T}(undef, k)
    p_values = Vector{T}(undef, k)
    ci_lower = Vector{T}(undef, k)
    ci_upper = Vector{T}(undef, k)
    @inbounds for j in 1:k
        if kinds[j] == :intercept || omitted[j]
            me[j] = T(NaN)
            se[j] = T(NaN)
            z_stat[j] = T(NaN)
            p_values[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        elseif !isfinite(se[j]) || se[j] <= zero(T)
            se[j] = T(NaN)
            z_stat[j] = T(NaN)
            p_values[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        else
            z_stat[j] = me[j] / se[j]
            p_values[j] = T(2 * (1 - cdf(Normal(), abs(z_stat[j]))))
            ci_lower[j] = me[j] - z_crit * se[j]
            ci_upper[j] = me[j] + z_crit * se[j]
        end
    end

    MarginalEffects{T}(
        me, se, z_stat, p_values,
        ci_lower, ci_upper,
        copy(m.varnames), type, T(conf_level)
    )
end

# =============================================================================
# Public API — Marginal Effects
# =============================================================================

"""
    marginal_effects(m::LogitModel{T}; type=:ame, at=nothing, conf_level=DEFAULT_CI_MICRO) -> MarginalEffects{T}

Compute marginal effects from a logistic regression model with delta-method SEs.

# Types
- `:ame` — Average Marginal Effects: (1/N) sum_i f(X_i beta) * beta_j
- `:mem` — Marginal Effects at the Mean: f(X_bar beta) * beta_j
- `:mer` — Marginal Effects at Representative values: f(x_0 beta) * beta_j

where f(eta) = logistic PDF = p(1-p) and p = 1/(1+exp(-eta)).

Binary {0,1} regressors get the discrete change F(eta | x_j=1) - F(eta | x_j=0)
(discrete marginal effects for indicator variables), with F the logistic CDF.
The intercept column has no marginal effect: its entries are `NaN`.

# Arguments
- `m::LogitModel{T}` — estimated logit model
- `type::Symbol` — :ame (default), :mem, or :mer
- `at::Union{Nothing,AbstractDict}` — for :mer, Dict mapping column index, variable name `String`, or `Symbol` => value
- `conf_level::Real` — confidence level (default `0.90`, `DEFAULT_CI_MICRO`)

# Returns
`MarginalEffects{T}` with effects, delta-method SEs, z-stats, p-values, and CIs.

# Examples
```julia
m = estimate_logit(y, X)
me_ame = marginal_effects(m)                          # AME
me_mem = marginal_effects(m; type=:mem)                # MEM
me_mer = marginal_effects(m; type=:mer, at=Dict(2=>0.0))  # MER at x2=0
```

# References
- Cameron, A. C. & Trivedi, P. K. (2005). *Microeconometrics*. Cambridge University Press, ch. 14.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
"""
function marginal_effects(m::LogitModel{T};
                          type::Symbol=:ame,
                          at::Union{Nothing,AbstractDict}=nothing,
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _marginal_effects_impl(m, :logit, type, at, _validate_conf_level(conf_level))
end

"""
    marginal_effects(m::ProbitModel{T}; type=:ame, at=nothing, conf_level=DEFAULT_CI_MICRO) -> MarginalEffects{T}

Compute marginal effects from a probit regression model with delta-method SEs.

# Types
- `:ame` — Average Marginal Effects: (1/N) sum_i phi(X_i beta) * beta_j
- `:mem` — Marginal Effects at the Mean: phi(X_bar beta) * beta_j
- `:mer` — Marginal Effects at Representative values: phi(x_0 beta) * beta_j

where phi(eta) = standard normal PDF.

Binary {0,1} regressors get the discrete change Phi(eta | x_j=1) - Phi(eta | x_j=0)
(discrete marginal effects for indicator variables).
The intercept column has no marginal effect: its entries are `NaN`.

# Arguments
- `m::ProbitModel{T}` — estimated probit model
- `type::Symbol` — :ame (default), :mem, or :mer
- `at::Union{Nothing,AbstractDict}` — for :mer, Dict mapping column index, variable name `String`, or `Symbol` => value
- `conf_level::Real` — confidence level (default `0.90`, `DEFAULT_CI_MICRO`)

# Returns
`MarginalEffects{T}` with effects, delta-method SEs, z-stats, p-values, and CIs.

# Examples
```julia
m = estimate_probit(y, X)
me_ame = marginal_effects(m)                          # AME
me_mem = marginal_effects(m; type=:mem)                # MEM
me_mer = marginal_effects(m; type=:mer, at=Dict(2=>0.0))  # MER at x2=0
```

# References
- Cameron, A. C. & Trivedi, P. K. (2005). *Microeconometrics*. Cambridge University Press, ch. 14.
"""
function marginal_effects(m::ProbitModel{T};
                          type::Symbol=:ame,
                          at::Union{Nothing,AbstractDict}=nothing,
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _marginal_effects_impl(m, :probit, type, at, _validate_conf_level(conf_level))
end

# =============================================================================
# Odds Ratios (Logit Only)
# =============================================================================

"""
    odds_ratio(m::LogitModel{T}; conf_level=DEFAULT_CI_MICRO) -> OddsRatio{T}

Compute odds ratios from a logistic regression model with delta-method CIs.

OR_j = exp(beta_j). Standard error via delta method: SE(OR) = OR * SE(beta).
Confidence intervals on log scale: exp(beta +/- z * SE(beta)).

# Arguments
- `m::LogitModel{T}` — estimated logit model
- `conf_level::Real` — confidence level (default `0.90`, `DEFAULT_CI_MICRO`)

# Returns
[`OddsRatio{T}`](@ref) with fields:
- `or::Vector{T}` — odds ratios exp(beta)
- `se::Vector{T}` — delta-method standard errors
- `ci_lower::Vector{T}` — lower CI bounds
- `ci_upper::Vector{T}` — upper CI bounds
- `varnames::Vector{String}` — variable names
- `conf_level::T` — confidence level used for the intervals

# Examples
```julia
m = estimate_logit(y, X)
result = odds_ratio(m)
result.or       # odds ratios
result.ci_lower # lower 90% CI
```

# References
- Agresti, A. (2002). *Categorical Data Analysis*. 2nd ed. Wiley, ch. 5.
"""
function odds_ratio(m::LogitModel{T}; conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    beta = m.beta
    se_beta = _safe_diag_se(m.vcov_mat)
    k = length(beta)

    omitted = _infer_omitted_mask(m.X, beta, m.vcov_mat)
    or = exp.(beta)

    # Delta method: SE(OR_j) = OR_j * SE(beta_j); CIs on log scale.
    # Omitted regressors emit NaN across all fields; non-positive SE emits NaN inference.
    se_or = or .* se_beta
    z_crit = T(_conf_z(lv))
    ci_lower = exp.(beta .- z_crit .* se_beta)
    ci_upper = exp.(beta .+ z_crit .* se_beta)
    @inbounds for j in 1:k
        if omitted[j]
            or[j] = T(NaN)
            se_or[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        elseif !isfinite(se_beta[j]) || se_beta[j] <= zero(T)
            se_or[j] = T(NaN)
            ci_lower[j] = T(NaN)
            ci_upper[j] = T(NaN)
        end
    end

    OddsRatio(or, se_or, ci_lower, ci_upper, copy(m.varnames), T(lv))
end
