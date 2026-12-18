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
    _ols_f_test(beta, XtXinv, ssr, n, k; X=nothing, vcov_mat=nothing, df2=nothing) -> (f_stat, f_pval)

Joint significance F-test: `H0: β_slopes = 0` (all non-constant regressors zero).

Uses the Wald form `F = (R β)' [R V R']⁻¹ (R β) / q`. When `vcov_mat` is supplied, uses
`V = vcov_mat` directly so the F-test honors robust (`:hc0`–`:hc3`), clustered (`:cluster`
with `df2 = G - 1`), Conley (`:conley`), and IV k-class covariances; otherwise falls back to
homoskedastic `V = (ssr / (n - k)) * XtXinv`. When `X` is provided, any constant column
(regardless of position) is excluded from `R`; if no constant column is present, all `k`
regressors are tested jointly. Without `X`, defaults to columns `2:k`.
"""
function _ols_f_test(beta::Vector{T}, XtXinv::Matrix{T},
                     ssr::T, n::Int, k::Int;
                     X::Union{Nothing,AbstractMatrix{T}}=nothing,
                     vcov_mat::Union{Nothing,AbstractMatrix{T}}=nothing,
                     df2::Union{Nothing,Int}=nothing) where {T<:AbstractFloat}
    slope_idx = if X !== nothing
        idx = Int[]
        for j in 1:k
            col = @view X[:, j]
            cmin, cmax = extrema(col)
            scale_c = max(one(T), abs(cmin), abs(cmax))
            if (cmax - cmin) > sqrt(eps(T)) * scale_c
                push!(idx, j)
            end
        end
        idx
    else
        collect(2:k)
    end
    q = length(slope_idx)
    (q < 1 || n <= k) && return (zero(T), one(T))  # intercept-only or saturated model

    R_beta = beta[slope_idx]
    R_V_R = if vcov_mat !== nothing
        V_sub = Matrix{T}(vcov_mat[slope_idx, slope_idx])
        T(0.5) .* (V_sub .+ V_sub')
    else
        sigma2 = ssr / T(n - k)
        sigma2 .* XtXinv[slope_idx, slope_idx]
    end

    f_stat = if all(isfinite, R_beta) && all(isfinite, R_V_R)
        try
            max(T(dot(R_beta, robust_inv(R_V_R) * R_beta) / T(q)), zero(T))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            zero(T)
        end
    else
        zero(T)
    end

    df2_use = df2 === nothing ? (n - k) : df2
    f_pval = if f_stat > zero(T) && isfinite(f_stat)
        df1 = q
        df2_use > 0 ? T(ccdf(FDist(df1, df2_use), f_stat)) : one(T)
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

    # ---- Estimation on kept columns (pivoted QR avoids squaring κ(X)) ----
    method = weights === nothing ? :ols : :wls
    X_red = Xm[:, keep_idx]
    wv = weights === nothing ? nothing : Vector{T}(weights)
    sqrtW = wv === nothing ? nothing : Diagonal(sqrt.(wv))
    X_work = method == :wls ? Matrix{T}(sqrtW * X_red) : X_red
    y_work = method == :wls ? Vector{T}(sqrtW * yv) : yv

    F_qr = qr(X_work, ColumnNorm())
    beta_red = Vector{T}(F_qr \ y_work)
    R_mat = Matrix{T}(F_qr.R)
    invp = invperm(F_qr.p)
    r_diag = abs.(diag(R_mat))
    r_max = maximum(r_diag; init=zero(T))
    r_min = minimum(r_diag; init=zero(T))
    XtXinv_red = if r_max > zero(T) && r_min > eps(T) * T(max(n, k_eff)) * r_max
        Rinv = inv(UpperTriangular(R_mat))
        Minv = Rinv * Rinv'
        Minv = Minv[invp, invp]
        T(0.5) .* (Minv .+ Minv')
    else
        Matrix{T}(robust_inv(Symmetric(X_work' * X_work)))
    end

    # ---- Residuals and fitted values ----
    fitted_vals = Vector{T}(X_red * beta_red)
    resid = yv .- fitted_vals

    # ---- Fit statistics (exact reduced DoF k_eff; weighted & scale-invariant for WLS) ----
    if method == :wls
        resid_w = sqrtW * resid
        ssr = dot(resid_w, resid_w)
        y_bar_w = dot(wv, yv) / sum(wv)
        tss = sum(wv[i] * (yv[i] - y_bar_w)^2 for i in 1:n)
        tss = max(tss, T(1e-300))
    else
        ssr = dot(resid, resid)
        y_bar = mean(yv)
        tss = sum((yi - y_bar)^2 for yi in yv)
        tss = max(tss, T(1e-300))  # avoid division by zero for constant y
    end

    r2_val = one(T) - ssr / tss
    adj_r2_val = one(T) - (one(T) - r2_val) * T(n - 1) / T(n - k_eff)

    # ---- Covariance matrix ----
    # WLS is OLS on the √W-transformed data (Xw = √W·X, yw = √W·y). Routing the
    # transformed design Xw, transformed residuals √W·e, and XtXinv = (X'WX)⁻¹ through
    # _reg_vcov automatically carries the weights into every branch.
    if method == :wls
        resid_t = sqrtW * resid
        vcov_red = _reg_vcov(X_work, resid_t, cov_type, XtXinv_red; clusters=clusters, coords=coords, cutoff=cutoff,
                             conley_kernel=conley_kernel, conley_metric=conley_metric,
                             time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
    else
        vcov_red = _reg_vcov(X_red, resid, cov_type, XtXinv_red; clusters=clusters, coords=coords, cutoff=cutoff,
                             conley_kernel=conley_kernel, conley_metric=conley_metric,
                             time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
    end

    # ---- Joint slope F-test (honors cov_type via vcov_red; df2 = G - 1 for :cluster) ----
    df2_f = cov_type == :cluster ? (length(_cluster_buckets(clusters)) - 1) : (n - k_eff)
    f_stat, f_pval = _ols_f_test(beta_red, XtXinv_red, ssr, n, k_eff;
                                 X=X_red, vcov_mat=vcov_red, df2=df2_f)

    # ---- Log-likelihood, AIC, BIC ----
    # For WLS with Var(e_i) = σ² / w_i, the exact Gaussian log-likelihood adds ½ Σ log(w_i),
    # which is invariant to scaling all weights w -> c*w and collapses to OLS when w ≡ c.
    sigma2_ml = max(ssr / T(n), floatmin(T))
    loglik = -T(n) / 2 * log(T(2) * T(pi)) - T(n) / 2 * log(sigma2_ml) - T(n) / 2
    if method == :wls
        loglik += T(0.5) * sum(log, wv)
    end
    aic_val = -2 * loglik + 2 * T(k_eff + 1)   # +1 for sigma^2
    bic_val = -2 * loglik + log(T(n)) * T(k_eff + 1)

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
