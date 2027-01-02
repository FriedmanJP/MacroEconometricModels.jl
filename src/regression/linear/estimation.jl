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
    _ols_f_test(beta, XtXinv, ssr, n, k; X=nothing, vcov_mat=nothing, df2=nothing,
                omitted=nothing) -> (f_stat, f_pval)

Joint significance F-test: `H0: β_slopes = 0` (all non-constant regressors zero).

Uses the Wald form `F = (R β)' [R V R']⁺ (R β) / q_eff`, where `[R V R']⁺` is computed
via a symmetrically equilibrated eigendecomposition Moore–Penrose generalized inverse
with effective rank `q_eff` (avoiding scale sensitivity and warning spam). When
`vcov_mat` is supplied, uses `V = vcov_mat` directly so the F-test honors robust
(`:hc0`–`:hc3`), clustered (`:cluster` with `df2 = G - 1`), Conley (`:conley`), and IV
k-class covariances; otherwise falls back to homoskedastic `V = (ssr / (n - k)) * XtXinv`.
When `X` is provided, any constant column (regardless of position) is excluded from `R`;
any index flagged in `omitted` is also excluded. Without `X`, defaults to columns `2:k`.
"""
function _ols_f_test(beta::Vector{T}, XtXinv::Matrix{T},
                     ssr::T, n::Int, k::Int;
                     X::Union{Nothing,AbstractMatrix{T}}=nothing,
                     vcov_mat::Union{Nothing,AbstractMatrix{T}}=nothing,
                     df2::Union{Nothing,Int}=nothing,
                     omitted::Union{Nothing,AbstractVector{Bool}}=nothing) where {T<:AbstractFloat}
    slope_idx = if X !== nothing
        idx = Int[]
        for j in 1:k
            omitted !== nothing && omitted[j] && continue
            col = @view X[:, j]
            cmin, cmax = extrema(col)
            scale_c = max(one(T), abs(cmin), abs(cmax))
            if (cmax - cmin) > sqrt(eps(T)) * scale_c
                push!(idx, j)
            end
        end
        idx
    else
        Int[j for j in 2:k if omitted === nothing || !omitted[j]]
    end
    q = length(slope_idx)
    (q < 1 || n <= k) && return (zero(T), one(T))  # intercept-only or saturated model

    R_beta = beta[slope_idx]
    R_V_R = if vcov_mat !== nothing
        V_sub = Matrix{T}(vcov_mat[slope_idx, slope_idx])
        T(0.5) .* (V_sub .+ V_sub')
    else
        sigma2 = ssr / T(n - k)
        V_sub = sigma2 .* XtXinv[slope_idx, slope_idx]
        T(0.5) .* (V_sub .+ V_sub')
    end

    f_stat = zero(T)
    df1 = q
    if all(isfinite, R_beta) && all(isfinite, R_V_R)
        d_raw = diag(R_V_R)
        act = Int[j for j in 1:q if d_raw[j] > zero(T)]
        if !isempty(act)
            d_a = sqrt.(d_raw[act])
            C = R_V_R[act, act] ./ (d_a * d_a')
            C = T(0.5) .* (C .+ C')
            F_eig = eigen(Symmetric(C))
            lam_max = maximum(F_eig.values; init=zero(T))
            if lam_max > zero(T)
                tol = max(T(length(act)), one(T)) * eps(T)^(T(3) / T(4)) * lam_max
                keep = findall(>(tol), F_eig.values)
                if !isempty(keep)
                    z = F_eig.vectors[:, keep]' * (R_beta[act] ./ d_a)
                    quad = sum(abs2(z[i]) / F_eig.values[keep[i]] for i in eachindex(keep))
                    df1 = length(keep)
                    f_stat = max(T(quad / T(df1)), zero(T))
                end
            end
        end
    end

    df2_use = df2 === nothing ? (n - k) : df2
    f_pval = if f_stat > zero(T) && isfinite(f_stat)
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

    # ---- Estimation on kept columns (equilibrated pivoted QR avoids squaring κ(X) ----
    # and keeps beta and (X'X)⁻¹ strictly consistent without pinv mismatch, #1181)
    method = weights === nothing ? :ols : :wls
    X_red = Xm[:, keep_idx]
    wv = weights === nothing ? nothing : Vector{T}(weights)
    sqrtW = wv === nothing ? nothing : Diagonal(sqrt.(wv))
    X_work = method == :wls ? Matrix{T}(sqrtW * X_red) : X_red
    y_work = method == :wls ? Vector{T}(sqrtW * yv) : yv

    col_scales = T[norm(@view X_work[:, j]) for j in 1:k_eff]
    # Guard against zero-norm columns induced by extreme WLS weights
    zero_work = findall(s -> !isfinite(s) || s <= zero(T), col_scales)
    if !isempty(zero_work)
        if collinearity === :error
            throw(SingularSystemError(
                "estimate_reg: weighted design matrix has zero-norm column(s): " *
                "$(join(vn[keep_idx[zero_work]], ", ")).";
                cond=Inf, collinear_vars=vn[keep_idx[zero_work]]))
        end
        col_scales_safe = [(!isfinite(s) || s <= zero(T)) ? one(T) : s for s in col_scales]
        X_eq = X_work ./ col_scales_safe'
        X_eq[:, zero_work] .= zero(T)
        col_scales = col_scales_safe
    else
        X_eq = X_work ./ col_scales'
    end

    F_qr = qr(X_eq, ColumnNorm())
    R_mat = Matrix{T}(F_qr.R)
    p_perm = F_qr.p
    r_diag = abs.(diag(R_mat))
    r_max = isempty(r_diag) ? zero(T) : maximum(r_diag)
    r_min = isempty(r_diag) ? zero(T) : minimum(r_diag)
    r_tol = sqrt(eps(T)) * r_max

    bad_local = Int[]
    good_local = Int[]
    full_rank_qr = r_max > zero(T) && r_min > r_tol && isempty(zero_work)
    if full_rank_qr
        beta_red = Vector{T}(F_qr \ y_work) ./ col_scales
        R_inv = UpperTriangular(R_mat) \ Matrix{T}(I, k_eff, k_eff)
        XtXinv_eq = Matrix{T}(undef, k_eff, k_eff)
        XtXinv_eq[p_perm, p_perm] = R_inv * R_inv'
        XtXinv_red = XtXinv_eq ./ (col_scales * col_scales')
        XtXinv_red = T(0.5) .* (XtXinv_red .+ XtXinv_red')
    else
        bad_piv = findall(<=(r_tol), r_diag)
        good_piv = findall(>(r_tol), r_diag)
        bad_local = sort!(unique!(vcat(p_perm[bad_piv], zero_work)))
        good_local = setdiff(collect(1:k_eff), bad_local)
        if collinearity === :error
            cond_qr = r_min > zero(T) ? Float64(r_max / r_min) : Inf
            throw(SingularSystemError(
                "estimate_reg: equilibrated design matrix is rank-deficient " *
                "(pivot columns: $(join(vn[keep_idx[bad_local]], ", "))); " *
                "remove redundant regressors or pass collinearity=:omit.";
                cond=cond_qr, collinear_vars=vn[keep_idx[bad_local]]))
        end
        @warn "estimate_reg: rank-deficient QR factor after collinearity filtering " *
              "(unidentified columns: $(join(vn[keep_idx[bad_local]], ", "))); " *
              "omitting unidentified column(s) with zero coefficient and covariance."
        beta_red = zeros(T, k_eff)
        XtXinv_red = fill(T(NaN), k_eff, k_eff)
        if !isempty(good_local) && !isempty(good_piv) && maximum(good_piv) == length(good_piv)
            gl_piv = p_perm[good_piv]
            F_g = qr(X_eq[:, gl_piv], ColumnNorm())
            Rg = Matrix{T}(F_g.R)
            dg = abs.(diag(Rg))
            if !isempty(dg) && minimum(dg) > sqrt(eps(T)) * maximum(dg)
                beta_red[gl_piv] .= Vector{T}(F_g \ y_work) ./ col_scales[gl_piv]
                Rg_inv = UpperTriangular(Rg) \ Matrix{T}(I, length(gl_piv), length(gl_piv))
                Minv_g = Matrix{T}(undef, length(gl_piv), length(gl_piv))
                Minv_g[F_g.p, F_g.p] = Rg_inv * Rg_inv'
                Minv_g ./= (col_scales[gl_piv] * col_scales[gl_piv]')
                Minv_g = T(0.5) .* (Minv_g .+ Minv_g')
                XtXinv_red[gl_piv, gl_piv] .= Minv_g
                good_local = gl_piv
            else
                good_local = Int[]
            end
        else
            good_local = Int[]
        end
    end

    # ---- Residuals and fitted values ----
    fitted_vals = Vector{T}(X_red * beta_red)
    resid = yv .- fitted_vals

    # ---- Fit statistics (exact reduced DoF k_eff_rank; weighted & scale-invariant for WLS) ----
    k_df = full_rank_qr ? k_eff : max(length(good_local), 1)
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
    adj_r2_val = one(T) - (one(T) - r2_val) * T(n - 1) / T(n - k_df)

    # ---- Covariance matrix ----
    # WLS is OLS on the √W-transformed data (Xw = √W·X, yw = √W·y). Routing the
    # transformed design Xw, transformed residuals √W·e, and XtXinv = (X'WX)⁻¹ through
    # _reg_vcov automatically carries the weights into every branch.
    resid_eff = method == :wls ? (sqrtW * resid) : resid
    vcov_red = if full_rank_qr
        _reg_vcov(X_work, resid_eff, cov_type, XtXinv_red; clusters=clusters, coords=coords, cutoff=cutoff,
                  conley_kernel=conley_kernel, conley_metric=conley_metric,
                  time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
    else
        V_tmp = zeros(T, k_eff, k_eff)
        if !isempty(good_local)
            Xg = Matrix{T}(X_work[:, good_local])
            XtXg = Matrix{T}(XtXinv_red[good_local, good_local])
            Vg = _reg_vcov(Xg, resid_eff, cov_type, XtXg; clusters=clusters, coords=coords, cutoff=cutoff,
                           conley_kernel=conley_kernel, conley_metric=conley_metric,
                           time=time, time_cutoff=time_cutoff, conley_psd=conley_psd)
            V_tmp[good_local, good_local] .= Vg
        end
        V_tmp
    end

    # ---- Joint slope F-test (honors cov_type via vcov_red; df2 = G - 1 for :cluster) ----
    unid_local = full_rank_qr ? Int[] : setdiff(1:k_eff, good_local)
    omitted_red = full_rank_qr ? nothing : Bool[!(j in good_local) for j in 1:k_eff]
    df2_f = cov_type == :cluster ? (length(_cluster_buckets(clusters)) - 1) : (n - k_df)
    f_stat, f_pval = _ols_f_test(beta_red, XtXinv_red, ssr, n, k_eff;
                                 X=X_red, vcov_mat=vcov_red, df2=df2_f,
                                 omitted=omitted_red)

    # ---- Log-likelihood, AIC, BIC ----
    # For WLS with Var(e_i) = σ² / w_i, the exact Gaussian log-likelihood adds ½ Σ log(w_i),
    # which is invariant to scaling all weights w -> c*w and collapses to OLS when w ≡ c.
    sigma2_ml = max(ssr / T(n), floatmin(T))
    loglik = -T(n) / 2 * log(T(2) * T(pi)) - T(n) / 2 * log(sigma2_ml) - T(n) / 2
    if method == :wls
        loglik += T(0.5) * sum(log, wv)
    end
    aic_val = -2 * loglik + 2 * T(k_df + 1)   # +1 for sigma^2
    bic_val = -2 * loglik + log(T(n)) * T(k_df + 1)

    # ---- Embed reduced estimates into full k-width arrays ----
    beta = zeros(T, k)
    beta[keep_idx] .= beta_red
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_red
    if !isempty(unid_local)
        keep_mask[keep_idx[unid_local]] .= false
    end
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
