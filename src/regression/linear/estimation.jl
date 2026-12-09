# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
OLS and WLS estimation for cross-sectional linear regression models.
"""


# =============================================================================
# F-test Helper
# =============================================================================

"""
    _ols_f_test(beta, XtXinv, ssr, n, k) -> (f_stat, f_pval)

Joint significance F-test: H0: beta_2 = ... = beta_k = 0 (all slopes zero).

Uses the Wald form: F = (R beta)' [R V R']^{-1} (R beta) / q,
where R selects all non-intercept coefficients and q = k - 1.
"""
function _ols_f_test(beta::Vector{T}, XtXinv::Matrix{T},
                     ssr::T, n::Int, k::Int) where {T<:AbstractFloat}
    q = k - 1  # number of restrictions (all slopes = 0)
    q < 1 && return (zero(T), one(T))  # intercept-only model

    # Classical F-test: F = (ESS/q) / (SSR/(n-k))
    # where ESS = TSS - SSR, but we compute via Wald form for robustness
    sigma2 = ssr / T(n - k)

    # Select slope coefficients (indices 2:k, assuming first is intercept)
    R_beta = beta[2:k]
    R_V_R = sigma2 .* XtXinv[2:k, 2:k]

    f_stat = try
        dot(R_beta, robust_inv(R_V_R) * R_beta) / T(q)
    catch
        zero(T)
    end

    f_pval = if f_stat > zero(T) && isfinite(f_stat)
        df1 = q
        df2 = n - k
        df2 > 0 ? T(1 - cdf(FDist(df1, df2), f_stat)) : one(T)
    else
        one(T)
    end

    (f_stat, f_pval)
end

# =============================================================================
# OLS / WLS Estimation
# =============================================================================

"""
    estimate_reg(y, X; cov_type=:hc1, weights=nothing, varnames=nothing,
                 clusters=nothing, coords=nothing, cutoff=0.0,
                 conley_kernel=:bartlett, conley_metric=:euclidean,
                 time=nothing, time_cutoff=0, conley_psd=true,
                 collinearity=:omit, depvar="y") -> RegModel{T}

Estimate a linear regression model via OLS or WLS.

OLS: beta = (X'X)^{-1} X'y
WLS: beta = (X'WX)^{-1} X'Wy where W = diag(weights)

# Arguments
- `y::AbstractVector{T}` — dependent variable (n x 1)
- `X::AbstractMatrix{T}` — regressor matrix (n x k), should include a constant column

# Keyword Arguments
- `cov_type::Symbol=:hc1` — covariance estimator: `:ols`, `:hc0`, `:hc1` (default), `:hc2`, `:hc3`, `:cluster`, or `:conley`
- `weights::Union{Nothing,AbstractVector}=nothing` — WLS weights (`nothing` for OLS)
- `varnames::Union{Nothing,Vector{String}}=nothing` — coefficient names (auto-generated if `nothing`)
- `clusters::Union{Nothing,AbstractVector}=nothing` — cluster assignments (required for `:cluster`)
- `coords::Union{Nothing,AbstractMatrix}=nothing` — ``n \\times 2`` spatial coordinate matrix (required for `:conley`)
- `cutoff::Real=0.0` — spatial distance cutoff for Conley HAC covariance
- `conley_kernel::Symbol=:bartlett` — spatial kernel for `:conley` (`:bartlett` or `:uniform`)
- `conley_metric::Symbol=:euclidean` — distance metric for `:conley` (`:euclidean` or `:haversine`)
- `time::Union{Nothing,AbstractVector}=nothing` — optional time index vector for spatial-temporal Conley covariance
- `time_cutoff::Int=0` — temporal lag truncation cutoff for Conley HAC covariance
- `conley_psd::Bool=true` — enforce positive semi-definiteness of Conley covariance via eigenvalue clipping
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw)
- `depvar::String="y"` — dependent variable name

# Returns
`RegModel{T}` with estimated coefficients, robust covariance matrix, fit statistics.

# Examples
```julia
using MacroEconometricModels
n = 200
X = hcat(ones(n), randn(n, 2))
beta_true = [1.0, 2.0, -0.5]
y = X * beta_true + 0.5 * randn(n)
m = estimate_reg(y, X)
report(m)
```

# References
- Greene, W. H. (2018). *Econometric Analysis*. 8th ed. Pearson.
- White, H. (1980). *Econometrica* 48(4), 817-838.
"""
function estimate_reg(y::AbstractVector{T}, X::AbstractMatrix{T};
                      cov_type::Symbol=:hc1,
                      weights::Union{Nothing,AbstractVector}=nothing,
                      varnames::Union{Nothing,Vector{String}}=nothing,
                      clusters::Union{Nothing,AbstractVector}=nothing,
                      coords::Union{Nothing,AbstractMatrix}=nothing,
                      cutoff::Real=0.0, conley_kernel::Symbol=:bartlett,
                      conley_metric::Symbol=:euclidean,
                      time::Union{Nothing,AbstractVector}=nothing,
                      time_cutoff::Int=0, conley_psd::Bool=true,
                      collinearity::Symbol=:omit,
                      depvar::String="y") where {T<:AbstractFloat}
    # ---- Input validation ----
    _validate_data(y, "y")
    _validate_data(X, "X")

    n = length(y)
    k = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    n > k || throw(ArgumentError("Need n > k (n=$n, k=$k)"))

    cov_type in (:ols, :hc0, :hc1, :hc2, :hc3, :cluster, :conley) ||
        throw(ArgumentError("cov_type must be :ols, :hc0, :hc1, :hc2, :hc3, :cluster, or " *
                            ":conley; got :$cov_type"))

    if cov_type == :conley
        coords === nothing && throw(ArgumentError("coords required for :conley cov_type"))
        size(coords, 1) == n || throw(ArgumentError("coords must have $n rows"))
    end

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    if weights !== nothing
        length(weights) == n || throw(ArgumentError("weights must have length $n"))
        all(w -> w > zero(T), weights) || throw(ArgumentError("All weights must be positive"))
    end

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    # ---- Order-preserving QR collinearity check (#980) ----
    Xm = Matrix{T}(X)
    yv = Vector{T}(y)
    keep_mask, omitted_names, cond_est = _resolve_collinearity(Xm, vn, collinearity;
                                                               caller="estimate_reg")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_reg: all regressor columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omitted_names))

    # ---- Estimation on kept columns ----
    method = weights === nothing ? :ols : :wls
    X_red = Xm[:, keep_idx]

    if method == :wls
        sqrtW = Diagonal(sqrt.(Vector{T}(weights)))
        Xw_red = sqrtW * X_red
        yw = sqrtW * yv
        XtXinv_red = robust_inv(Xw_red' * Xw_red)
        beta_red = XtXinv_red * (Xw_red' * yw)
    else
        XtXinv_red = robust_inv(X_red' * X_red)
        beta_red = XtXinv_red * (X_red' * yv)
    end

    # ---- Residuals and fitted values ----
    fitted_vals = Vector{T}(X_red * beta_red)
    resid = yv .- fitted_vals

    # ---- Fit statistics (exact reduced DoF k_eff) ----
    ssr = dot(resid, resid)
    y_bar = mean(y)
    tss = sum((yi - y_bar)^2 for yi in y)
    tss = max(tss, T(1e-300))  # avoid division by zero for constant y

    r2_val = one(T) - ssr / tss
    adj_r2_val = one(T) - (one(T) - r2_val) * T(n - 1) / T(n - k_eff)

    # ---- F-test ----
    f_stat, f_pval = _ols_f_test(beta_red, XtXinv_red, ssr, n, k_eff)

    # ---- Log-likelihood, AIC, BIC ----
    sigma2_ml = ssr / T(n)
    loglik = -T(n) / 2 * log(T(2) * T(pi)) - T(n) / 2 * log(sigma2_ml) - T(n) / 2
    aic_val = -2 * loglik + 2 * T(k_eff + 1)   # +1 for sigma^2
    bic_val = -2 * loglik + log(T(n)) * T(k_eff + 1)

    # ---- Covariance matrix ----
    # WLS is OLS on the √W-transformed data (Xw = √W·X, yw = √W·y). Routing the
    # transformed design Xw, transformed residuals √W·e, and XtXinv = (X'WX)⁻¹ through
    # _reg_vcov automatically carries the weights into every branch.
    if method == :wls
        resid_t = sqrtW * resid
        vcov_red = _reg_vcov(Xw_red, resid_t, cov_type, XtXinv_red; clusters=clusters, coords=coords, cutoff=cutoff,
                             conley_kernel=conley_kernel, conley_metric=conley_metric,
                             time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
    else
        vcov_red = _reg_vcov(X_red, resid, cov_type, XtXinv_red; clusters=clusters, coords=coords, cutoff=cutoff,
                             conley_kernel=conley_kernel, conley_metric=conley_metric,
                             time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
    end

    # ---- Embed reduced estimates into full k-width arrays ----
    beta = zeros(T, k)
    beta[keep_idx] .= beta_red
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_red
    omitted = collect(.!keep_mask)

    # ---- Weights ----
    w = weights === nothing ? nothing : Vector{T}(weights)

    RegModel{T}(
        yv, Xm, beta, vcov_mat,
        resid, fitted_vals,
        ssr, tss, r2_val, adj_r2_val, f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, method, cov_type, w,
        nothing, nothing,     # Z, endogenous (not IV)
        nothing, nothing, nothing,  # first_stage_f, sargan_stat, sargan_pval
        nothing, nothing, nothing,  # cragg_donald_f, kleibergen_paap_f, stock_yogo_10pct
        nothing, nothing, omitted,  # kclass_k, kappa_hat, omitted
        depvar
    )
end

# Float fallback: convert AbstractVector + AbstractMatrix to Float64
function estimate_reg(y::AbstractVector, X::AbstractMatrix; kwargs...)
    estimate_reg(Float64.(y), Float64.(X); kwargs...)
end
