# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Instrumental variables / two-stage least squares (IV/2SLS) estimation
for cross-sectional regression models with endogenous regressors.
"""


# =============================================================================
# First-Stage F-statistic
# =============================================================================

"""
    _partial_out(A, W) -> residuals of A on W

Residualize each column of `A` on the included-exogenous matrix `W` (M_W·A). Returns a
copy of `A` when `W` has no columns.
"""
function _partial_out(A::AbstractMatrix{T}, W::AbstractMatrix{T}) where {T<:AbstractFloat}
    size(W, 2) == 0 && return Matrix{T}(A)
    A .- W * (robust_inv(W' * W) * (W' * A))
end
_partial_out(a::AbstractVector{T}, W::AbstractMatrix{T}) where {T<:AbstractFloat} =
    vec(_partial_out(reshape(a, :, 1), W))

"""
    _first_stage_f(X, Z, endogenous) -> T

Minimum EXCLUDED-instrument partial first-stage F across the endogenous regressors.

For each endogenous x_j, partial out the included exogenous W = X[:, non-endogenous] and test
the joint significance of the excluded instruments:
    F_j = ((SSR_restricted − SSR_unrestricted) / q) / (SSR_unrestricted / (n − m)),
with SSR_restricted from x_j ~ W, SSR_unrestricted from x_j ~ Z (all m instruments), and
q = m − #W = number of excluded instruments. This is the correct weak-instrument diagnostic;
the previous overall-F (all of Z about the grand mean, q = m) mechanically inflated as the
included controls W predicted x_j.

# References
- Stock, J. H. & Yogo, M. (2005). *Identification and Inference for Econometric Models*, ch. 5.
"""
function _first_stage_f(X::Matrix{T}, Z::Matrix{T},
                        endogenous::Vector{Int}) where {T<:AbstractFloat}
    n, m = size(Z)
    k = size(X, 2)
    length(endogenous) == 0 && return T(Inf)

    incl = setdiff(1:k, endogenous)
    W = X[:, incl]
    n_incl = length(incl)
    q = m - n_incl                 # number of EXCLUDED instruments
    df2 = n - m
    (q <= 0 || df2 <= 0) && return T(NaN)

    ZtZinv = robust_inv(Z' * Z)
    f_min = T(Inf)
    for j in endogenous
        x_j = X[:, j]
        # Unrestricted: x_j on ALL instruments Z
        resid_u = x_j .- Z * (ZtZinv * (Z' * x_j))
        ssr_u = dot(resid_u, resid_u)
        # Restricted: x_j on the included exogenous W only
        resid_r = n_incl == 0 ? x_j : _partial_out(x_j, W)
        ssr_r = dot(resid_r, resid_r)

        f_j = ((ssr_r - ssr_u) / T(q)) / (ssr_u / T(df2))
        f_min = min(f_min, f_j)
    end
    f_min
end

"""
    _cragg_donald_f(X, Z, endogenous; df_absorb=0) -> T

Cragg-Donald (1993) weak-instrument F: the minimum generalized eigenvalue of the concentration
matrix, scaled by the number of excluded instruments q. Generalizes the partial first-stage F
to multiple endogenous regressors under homoskedasticity; for a single endogenous regressor it
equals `_first_stage_f`. Returns `NaN` if under-identified.

`df_absorb` is the number of fixed effects partialled out of `X`/`Z` before the call (they
cost degrees of freedom that the design matrix no longer shows). On a within-demeaned panel
pass the number of units, matching `xtivreg2, fe`; the default 0 leaves cross-sectional
behaviour unchanged.
"""
function _cragg_donald_f(X::Matrix{T}, Z::Matrix{T},
                         endogenous::Vector{Int};
                         df_absorb::Int=0) where {T<:AbstractFloat}
    n, m = size(Z); k = size(X, 2); k_endog = length(endogenous)
    k_endog == 0 && return T(NaN)
    incl = setdiff(1:k, endogenous)
    W = X[:, incl]; Xen = X[:, endogenous]
    q = m - length(incl); df2 = n - m - df_absorb
    (q < k_endog || df2 <= 0) && return T(NaN)

    Xt = _partial_out(Xen, W)                       # M_W · X_endog
    Zt = _partial_out(Z, W)                         # M_W · Z (rank q, so Zt'Zt is rank-deficient)
    PztXt = Zt * (robust_inv(Zt' * Zt; silent=true) * (Zt' * Xt))
    ESS = Matrix{T}(Xt' * PztXt)                     # explained SS (= SSR_r − SSR_u)
    Xhat = Z * (robust_inv(Z' * Z) * (Z' * Xen))
    Vr = Xen .- Xhat
    Sigma = Matrix{T}((Vr' * Vr) ./ T(df2))          # first-stage residual covariance
    lambda = eigvals(Symmetric(ESS), Symmetric(Sigma))
    minimum(real.(lambda)) / T(q)
end

"""
    _kleibergen_paap_f(X, Z, endogenous; cov_type=:hc1, df_absorb=0) -> T

Kleibergen-Paap (2006) rk Wald F: the heteroskedasticity-robust weak-instrument rank F
statistic. Tests `H0: rank(Π) = k_endog - 1` jointly across
all endogenous regressors via the canonical SVD of `Θ̂ = Π̂ Σ̂_V^{-1/2}` and the robust
variance of `vec(U_2' Θ̂ V_2)` with exact `:hc0`, `:hc1`, `:hc2`, or `:hc3` weights.
Reduces identically to Cragg-Donald F under homoskedasticity (for any `k_endog >= 1`) and
to the robust first-stage F when `k_endog == 1`. Returns `NaN` if under-identified.

`df_absorb` counts fixed effects partialled out before the call and enters both the
identification check and the `:hc1`/`:hc2`/`:hc3` finite-sample factors.
"""
function _kleibergen_paap_f(X::Matrix{T}, Z::Matrix{T}, endogenous::Vector{Int};
                            cov_type::Symbol=:hc1,
                            clusters::Union{Nothing,AbstractVector}=nothing,
                            df_absorb::Int=0) where {T<:AbstractFloat}
    n, m = size(Z); k = size(X, 2)
    k_endog = length(endogenous)
    k_endog == 0 && return T(NaN)
    incl = setdiff(1:k, endogenous)
    W = X[:, incl]
    q = m - length(incl); df2 = n - m - df_absorb
    (q < k_endog || df2 <= 0) && return T(NaN)

    Zt = _partial_out(Z, W)
    Uz, Sz, _ = svd(Zt)
    tol_z = maximum(Sz; init=zero(T)) * n * eps(T)
    r = count(>(tol_z), Sz)
    r < k_endog && return T(NaN)
    Zb = Matrix{T}(Uz[:, 1:r])                       # n × r orthonormal excluded basis

    Xt = _partial_out(X[:, endogenous], W)           # n × k_endog
    Pi = Zb' * Xt                                    # r × k_endog (Zb'Zb = I)
    Vhat = Xt .- Zb * Pi                             # n × k_endog first-stage residuals
    Sigma_V = Matrix{T}((Vhat' * Vhat) ./ T(df2))    # k_endog × k_endog

    L_V = safe_cholesky(Sigma_V; silent=true)
    L_V_inv = Matrix{T}(inv(LowerTriangular(L_V)))
    Theta = Pi * L_V_inv'                            # r × k_endog canonical matrix

    # Full SVD: U is r × r, S has length k_endog, Vt is k_endog × k_endog
    F_svd = svd(Theta; full=true)
    U2 = Matrix{T}(F_svd.U[:, k_endog:r])            # r × (r - k_endog + 1)
    V2 = Vector{T}(F_svd.Vt[k_endog, :])             # k_endog
    dim_q = r - k_endog + 1

    lambda_q = U2' * (Theta * V2)                    # length dim_q
    d_vec = L_V_inv' * V2                            # k_endog; d' Σ_V d = 1
    u_vec = Vhat * d_vec                             # length n projected residuals

    # Precompute first-stage leverage h_i = (P_W)_ii + ||Zb_i||^2 (+ absorbed FE share)
    h_vec = if cov_type == :hc2 || cov_type == :hc3
        h_w = zeros(T, n)
        if !isempty(incl)
            Uw, Sw, _ = svd(W)
            tol_w = maximum(Sw; init=zero(T)) * n * eps(T)
            rw = count(>(tol_w), Sw)
            @inbounds for i in 1:n
                acc = zero(T)
                for c in 1:rw
                    acc += Uw[i, c]^2
                end
                h_w[i] = acc
            end
        end
        fe_share = df_absorb > 0 ? T(df_absorb) / T(n) : zero(T)
        hv = Vector{T}(undef, n)
        @inbounds for i in 1:n
            acc_z = zero(T)
            for c in 1:r
                acc_z += Zb[i, c]^2
            end
            hv[i] = clamp(h_w[i] + acc_z + fe_share, zero(T), one(T) - T(1e-10))
        end
        hv
    else
        nothing
    end

    # Zb_U2 = Zb * U2 (n × dim_q): score vectors a_i = U2' Zb_i
    Zb_U2 = Zb * U2
    Omega = zeros(T, dim_q, dim_q)
    if cov_type == :cluster && clusters !== nothing
        buckets = _cluster_buckets(clusters)
        G = length(buckets)
        G < 2 && return T(NaN)
        sg = Vector{T}(undef, dim_q)
        for idx in buckets
            fill!(sg, zero(T))
            @inbounds for i in idx
                ui = u_vec[i]
                for a in 1:dim_q
                    sg[a] += Zb_U2[i, a] * ui
                end
            end
            BLAS.ger!(one(T), sg, sg, Omega)
        end
        Omega .*= T(G) / T(G - 1) * T(n - 1) / T(df2)
    else
        @inbounds for i in 1:n
            ui2 = u_vec[i]^2
            wi = if cov_type == :hc2
                ui2 / (one(T) - h_vec[i])
            elseif cov_type == :hc3
                ui2 / (one(T) - h_vec[i])^2
            else
                ui2
            end
            for a in 1:dim_q, b in 1:dim_q
                Omega[a, b] += Zb_U2[i, a] * Zb_U2[i, b] * wi
            end
        end
        cov_type == :hc1 && (Omega .*= T(n) / T(df2))
    end
    Omega = T(0.5) .* (Omega .+ Omega')
    rk = dot(lambda_q, robust_inv(Symmetric(Omega)) * lambda_q)
    rk / T(r)
end

# Stock & Yogo (2005) Table 5.2 — 10% maximal-size 2SLS critical values, one endogenous
# regressor, by number of excluded instruments q. Returns `nothing` outside the tabulated range.
const _STOCK_YOGO_10PCT_1ENDOG = Dict(1 => 16.38, 2 => 19.93, 3 => 22.30, 4 => 24.58, 5 => 26.87)

function _stock_yogo_cv(n_endog::Int, q::Int)
    n_endog == 1 || return nothing
    get(_STOCK_YOGO_10PCT_1ENDOG, q, nothing)
end

# =============================================================================
# Sargan-Hansen Overidentification Test
# =============================================================================

"""
    _sargan_test(resid, Z, k_endog) -> (stat, pval) or (nothing, nothing)

Compute the Sargan-Hansen J-statistic for overidentification.

Under H0 (all instruments are valid), J ~ chi2(m - k_endog) where m is the
number of instruments and k_endog is the number of endogenous regressors.

Returns `(nothing, nothing)` if exactly identified (m == k_total, i.e.,
no overidentifying restrictions).

# References
- Sargan, J. D. (1958). *Econometrica* 26(3), 393-415.
- Hansen, L. P. (1982). *Econometrica* 50(4), 1029-1054.
"""
function _sargan_test(resid::Vector{T}, Z::Matrix{T},
                      k_endog::Int, k_regressors::Int, cov_type::Symbol;
                      y::Union{Nothing,Vector{T}}=nothing,
                      X::Union{Nothing,Matrix{T}}=nothing,
                      clusters::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    n, m = size(Z)

    # Degrees of freedom = number of overidentifying restrictions = m - k
    # where m is the number of instruments and k is the number of regressors
    dof_sargan = m - k_regressors
    dof_sargan <= 0 && return (nothing, nothing)

    j_stat = if cov_type == :ols
        # Classical Sargan (homoskedastic): J = e'P_Z e / σ̂²  (= n·R² of e on Z)
        ZtZinv = robust_inv(Z' * Z)
        P_Z_e = Z * (ZtZinv * (Z' * resid))
        sigma2 = dot(resid, resid) / T(n)
        dot(resid, P_Z_e) / sigma2
    else
        # Robust Hansen (1982) J via 2-step efficient GMM:
        # Step 1: Ω̂ = Σ_g (Z_g' e_g)(Z_g' e_g)' for :cluster or Z' diag(e²) Z for HC
        # Step 2: β̂_gmm = (X'Z Ω̂⁻¹ Z'X)⁻¹ X'Z Ω̂⁻¹ Z'y,  J = g(β̂_gmm)' Ω̂⁻¹ g(β̂_gmm) ~ χ²(m - k)
        S = if cov_type == :cluster && clusters !== nothing
            buckets = _cluster_buckets(clusters)
            S_cl = zeros(T, m, m)
            sg = Vector{T}(undef, m)
            for idx in buckets
                fill!(sg, zero(T))
                @inbounds for i in idx
                    ei = resid[i]
                    for c in 1:m
                        sg[c] += Z[i, c] * ei
                    end
                end
                BLAS.ger!(one(T), sg, sg, S_cl)
            end
            S_cl
        else
            Z' * Diagonal(resid .^ 2) * Z
        end
        W = Matrix{T}(robust_inv(Symmetric(T(0.5) .* (S .+ S'))))
        if y !== nothing && X !== nothing
            ZtX = Z' * X
            Zty = Z' * y
            beta_gmm = robust_inv(Symmetric(ZtX' * W * ZtX)) * (ZtX' * (W * Zty))
            resid_gmm = y .- X * beta_gmm
            g = Z' * resid_gmm
            max(dot(g, W * g), zero(T))
        else
            g = Z' * resid
            max(dot(g, W * g), zero(T))
        end
    end

    j_pval = T(ccdf(Chisq(dof_sargan), max(j_stat, zero(T))))
    (j_stat, j_pval)
end

# =============================================================================
# LIML minimum-eigenvalue κ̂  (EV-36, #444)
# =============================================================================

"""
    _liml_kappa(y, X, Z, endogenous) -> T

Least-variance-ratio `κ̂` for limited-information maximum likelihood (LIML): the smallest
root of the determinantal equation `|Ȳ'M_{X₁}Ȳ − κ Ȳ'M_Z Ȳ| = 0`, where
`Ȳ = [y  X[:,endogenous]]` stacks the dependent variable with the endogenous regressors,
`X₁ = X[:,included]` are the included exogenous regressors, `M_{X₁} = I − X₁(X₁'X₁)⁻¹X₁'`
and `M_Z = I − Z(Z'Z)⁻¹Z'` are the corresponding residual-makers.

Solved as a generalized *symmetric* eigenproblem `B v = κ W v` with SPD `W = Ȳ'M_Z Ȳ`:
`safe_cholesky`-whiten `W = L L'` and take `κ̂ = minimum(eigvals(Hermitian(L⁻¹ B L⁻ᵀ)))`.
The raw `robust_inv(W)·B` product is nonsymmetric and can return complex eigenvalues, so the
whitened route is used. Because `M_{X₁} − M_Z` is positive semidefinite, `κ̂ ≥ 1` always, and
`κ̂ → 1` in the just-identified case (LIML ≡ 2SLS).

# References
- Anderson, T. W. & Rubin, H. (1949). *Ann. Math. Statist.* 20(1), 46-63.
"""
function _liml_kappa(y::Vector{T}, X::Matrix{T}, Z::Matrix{T},
                     endogenous::Vector{Int}) where {T<:AbstractFloat}
    k = size(X, 2)
    incl = setdiff(1:k, endogenous)
    X1 = X[:, incl]                              # included exogenous (may be 0 columns)
    Ybar = hcat(y, X[:, endogenous])             # [y  Y_endog]
    MZ_Y  = _partial_out(Ybar, Z)                # M_Z · Ȳ
    MX1_Y = size(X1, 2) == 0 ? Ybar : _partial_out(Ybar, X1)  # M_{X₁} · Ȳ
    W = Symmetric(MZ_Y' * MZ_Y)                  # Ȳ'M_Z Ȳ  (SPD)
    B = Symmetric(MX1_Y' * MX1_Y)                # Ȳ'M_{X₁} Ȳ
    L = safe_cholesky(Matrix{T}(W); silent=true) # W = L L'
    # C = L⁻¹ B L⁻ᵀ  (symmetric):  L \ (L \ B)' = L⁻¹ (L⁻¹B)' = L⁻¹ B L⁻ᵀ  (B symmetric)
    C = L \ Matrix{T}((L \ Matrix{T}(B))')
    kappa = minimum(eigvals(Hermitian(C)))
    max(kappa, one(T))                           # κ̂ ≥ 1 by construction; guard tiny numeric dips
end

# =============================================================================
# IV/2SLS Estimation
# =============================================================================

"""
    estimate_iv(y, X, Z; endogenous, method=:tsls, k=nothing, fuller_a=1.0,
                cov_type=:hc1, clusters=nothing, varnames=nothing, depvar="y") -> RegModel{T}

Estimate a linear regression with endogenous regressors via the **k-class** estimator family:
two-stage least squares (2SLS), limited-information maximum likelihood (LIML), Fuller's
modified LIML, or a user-specified generic k-class estimator.

# k-class estimator
Every member solves the closed form
```
β̂(k) = (X'(I − k·M_Z)X)⁻¹ X'(I − k·M_Z) y,   M_Z = I − Z(Z'Z)⁻¹Z'
```
with the scalar `k` selecting the estimator:

| `method`   | `k`                     | Notes |
|:-----------|:------------------------|:------|
| `:tsls` / `:2sls` (default) | `1`        | Two-stage least squares (bit-for-bit the classic path) |
| `:liml`    | `κ̂`                    | LIML — the LIML least-variance ratio (see `_liml_kappa`) |
| `:fuller`  | `κ̂ − fuller_a/(n−m)`   | Fuller (1977); with `fuller_a=1` it is approximately unbiased |
| `:kclass`  | user `k`                | generic k-class (`k=0` ⇒ OLS, `k=1` ⇒ 2SLS) |

Under weak or many instruments 2SLS is badly biased; **LIML is median-unbiased** and **Fuller
is its finite-sample-improved variant** (bias-corrected, with finite moments). Fuller's `k` can
fall *below 1* — that is the intended finite-sample correction and is **not** clamped.

# Arguments
- `y::AbstractVector{T}` — dependent variable (n × 1)
- `X::AbstractMatrix{T}` — regressor matrix (n × k), includes exogenous regressors and intercept
- `Z::AbstractMatrix{T}` — instrument matrix (n × m), includes the included exogenous regressors and excluded instruments
- `endogenous::Vector{Int}` — column indices of endogenous regressors in `X`
- `method::Symbol` — `:tsls` (default), `:liml`, `:fuller`, or `:kclass`
- `k::Union{Nothing,Real}` — scalar for `method=:kclass` (required only then)
- `fuller_a::Real` — Fuller constant `a` (default `1.0`); ignored unless `method=:fuller`
- `cov_type::Symbol` — covariance estimator: `:ols`, `:hc0`, `:hc1` (default), `:hc2`, `:hc3`, or `:cluster`
- `clusters::Union{Nothing,AbstractVector}` — cluster assignments (required when `cov_type == :cluster`; requires `>= 2` clusters)
- `varnames::Union{Nothing,Vector{String}}` — coefficient names (auto-generated if nothing)
- `collinearity::Symbol` — rank-deficiency handling for exogenous controls (`:omit`, default, or `:error` to throw `SingularSystemError`)
- `depvar::String` — dependent variable name (default `"y"`)

# Returns
`RegModel{T}` with `method=:iv`, the first-stage F, Cragg-Donald / Kleibergen-Paap F, Sargan
test, and — for k-class methods — the k-class scalar `kclass_k` and (LIML/Fuller) `kappa_hat`.
`report()` prints `κ̂` and the Anderson (1949) LR overidentification statistic `n·ln(κ̂)`.

# Covariance
k-class VCV `σ̂²·(X'(I−k·M_Z)X)⁻¹` with `σ̂² = û'û/n` (`cov_type=:ols`); the HC variants use the
sandwich `(X'(I−k·M_Z)X)⁻¹ · [Σ û_i² wᵢwᵢ'] · (X'(I−k·M_Z)X)⁻¹` with `w = (I−k·M_Z)X`, which
reduces exactly to the 2SLS sandwich at `k=1`.

Weak-instrument **inference** (Anderson-Rubin, Kleibergen-Paap, Stock-Yogo critical values) is a
separate layer; this entry point delivers the *estimators* those tests
condition on.

# Examples
```julia
using MacroEconometricModels
n = 500
z1, z2 = randn(n), randn(n)
x_endog = 0.5 * z1 + 0.3 * z2 + randn(n)
u = randn(n)
x_endog .+= 0.5 * u  # endogeneity
y = 1.0 .+ 2.0 * x_endog + u
X = hcat(ones(n), x_endog)
Z = hcat(ones(n), z1, z2)
m_liml = estimate_iv(y, X, Z; endogenous=[2], method=:liml)
report(m_liml)
```

# References
- Anderson, T. W. & Rubin, H. (1949). *Ann. Math. Statist.* 20(1), 46-63.
- Fuller, W. A. (1977). *Econometrica* 45(4), 939-953.
- Bekker, P. A. (1994). *Econometrica* 62(3), 657-681.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press, ch. 5.
- Stock, J. H. & Yogo, M. (2005). *Identification and Inference for Econometric Models*. Cambridge University Press, ch. 5.
"""
function estimate_iv(y::AbstractVector{T}, X::AbstractMatrix{T},
                     Z::AbstractMatrix{T};
                     endogenous::Vector{Int}=Int[],
                     method::Symbol=:tsls,
                     k::Union{Nothing,Real}=nothing,
                     fuller_a::Real=1.0,
                     cov_type::Symbol=:hc1,
                     clusters::Union{Nothing,AbstractVector}=nothing,
                     varnames::Union{Nothing,Vector{String}}=nothing,
                     collinearity::Symbol=:omit,
                     depvar::String="y") where {T<:AbstractFloat}
    # ---- Input validation ----
    _validate_data(y, "y")
    _validate_data(X, "X")
    _validate_data(Z, "Z")

    n = length(y)
    k_reg = size(X, 2)
    m = size(Z, 2)

    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    size(Z, 1) == n || throw(ArgumentError("Z must have $n rows (got $(size(Z, 1)))"))
    n > k_reg || throw(ArgumentError("Need n > k (n=$n, k=$k_reg)"))

    # Order condition: at least as many instruments as regressors
    m >= k_reg || throw(ArgumentError(
        "Order condition violated: need m >= k (m=$m instruments, k=$k_reg regressors)"))

    # Validate endogenous indices
    isempty(endogenous) && throw(ArgumentError("endogenous must be non-empty for IV estimation"))
    all(1 .<= endogenous .<= k_reg) || throw(ArgumentError(
        "endogenous indices must be in [1, $k_reg]; got $endogenous"))

    cov_type in (:ols, :hc0, :hc1, :hc2, :hc3, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :hc0, :hc1, :hc2, :hc3, or :cluster for IV; got :$cov_type"))

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    method in (:tsls, Symbol("2sls"), :liml, :fuller, :kclass) || throw(ArgumentError(
        "method must be :tsls, Symbol(\"2sls\"), :liml, :fuller, or :kclass; got :$method"))
    method == :kclass && k === nothing && throw(ArgumentError(
        "method=:kclass requires the k keyword (a scalar k-class value, e.g. k=0.9)"))

    # Capture the user k-class scalar before reusing `k` as the regressor count downstream.
    user_k = k
    k = k_reg

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:k])
    length(vn) == k || throw(ArgumentError("varnames must have length $k"))

    # ---- Convert to concrete types ----
    Xm = Matrix{T}(X)
    Zm = Matrix{T}(Z)
    yv = Vector{T}(y)

    # ---- Collinear exogenous controls & IV rank condition (#980, #1181) ----
    incl = setdiff(1:k, endogenous)
    W_raw = Xm[:, incl]
    keep_w, _, _ = _resolve_collinearity(W_raw, vn[incl], collinearity; caller="estimate_iv")
    W_eff = W_raw[:, keep_w]
    kept_excl_orig = vcat(incl[keep_w], sort(unique(endogenous)))
    has_exog_omit = !all(keep_w)
    _, Zm_eff, keep_z = _check_iv_rank(W_eff, Xm[:, endogenous], Zm; caller="estimate_iv")
    Zm_use = all(keep_z) ? Zm : Zm_eff
    n > size(Zm_use, 2) || throw(ArgumentError(
        "estimate_iv requires n > number of instruments m (n=$n, m=$(size(Zm_use, 2)))"))

    # Check if any excluded instrument was dropped vs full rank when exog omitted
    if has_exog_omit
        # Re-map estimation onto full-rank regressor subset [W_eff; X_endog]
        # while expanding outputs back to k width
        keep_x = falses(k)
        keep_x[incl[keep_w]] .= true
        keep_x[endogenous] .= true
        keep_idx = findall(keep_x)
        endog_eff = Int[findfirst(==(e), keep_idx) for e in endogenous]
        X_use = Xm[:, keep_idx]
        k_eff = length(keep_idx)

        ZtZinv = robust_inv(Zm_use' * Zm_use)
        X_hat = Zm_use * (ZtZinv * (Zm_use' * X_use))  # O(nmk) matrix-free projection
    else
        keep_idx = collect(1:k)
        endog_eff = endogenous
        X_use = Xm
        k_eff = k

        # ---- Stage 1: Project X onto instrument space (O(nmk) matrix-free) ----
        ZtZinv = robust_inv(Zm_use' * Zm_use)
        X_hat = Zm_use * (ZtZinv * (Zm_use' * X_use))
    end

    # k-class dispatch. The classic :tsls path (k=1) is preserved BIT-FOR-BIT: β̂, the bread
    # (X'P_Z X)⁻¹, and the covariance design X_hat are computed on X_use.
    is_kclass = method in (:liml, :fuller, :kclass)
    kappa_hat_val = nothing
    kclass_k_val = nothing
    if is_kclass
        kappa_hat_val = (method == :liml || method == :fuller) ?
            _liml_kappa(yv, X_use, Zm_use, endog_eff) : nothing
        k_val = if method == :liml
            kappa_hat_val
        elseif method == :fuller
            kappa_hat_val - T(fuller_a) / T(n - size(Zm_use, 2))
        else  # :kclass
            T(user_k)
        end
        kclass_k_val = k_val
        A = (one(T) - k_val) .* (X_use' * X_use) .+ k_val .* (X_hat' * X_use)
        Ainv = robust_inv(A)
        rhs = (one(T) - k_val) .* (X_use' * yv) .+ k_val .* (X_hat' * yv)
        beta_red = Ainv * rhs
        bread_inv = Ainv
        vcov_design = (one(T) - k_val) .* X_use .+ k_val .* X_hat
    else
        # ---- Stage 2: classic 2SLS (k=1) — DO NOT ALTER (golden-path guard) ----
        XhX = X_hat' * X_use
        XhXinv = robust_inv(XhX)
        beta_red = XhXinv * (X_hat' * yv)
        bread_inv = XhXinv
        vcov_design = X_hat
    end

    # ---- Residuals from ORIGINAL X_use (not X_hat) ----
    fitted_vals = X_use * beta_red
    resid = yv .- fitted_vals

    # ---- Fit statistics ----
    ssr = dot(resid, resid)
    y_bar = mean(yv)
    tss = sum((yi - y_bar)^2 for yi in yv)
    tss = max(tss, T(1e-300))

    r2_val = one(T) - ssr / tss
    adj_r2_val = one(T) - (one(T) - r2_val) * T(n - 1) / T(n - k_eff)

    # ---- Covariance matrix ----
    if cov_type == :ols
        sigma2 = ssr / T(n - k_eff)
        if is_kclass
            # Exact conditional k-class homoskedastic variance: σ² A⁻¹ (W'W) A⁻¹,
            # where A = X'(I - k M_Z)X and W = (I - k M_Z)X.
            # Reduces identically to σ² (X'X)⁻¹ at k = 0 (:ols), σ² (X'P_Z X)⁻¹ at k = 1 (:tsls),
            # and matches :liml / :fuller exactly when k = κ̂ or k = κ̂ - a/(n-m).
            vcov_red = sigma2 .* (bread_inv * (vcov_design' * vcov_design) * bread_inv)
        else
            vcov_red = sigma2 .* bread_inv
        end
    else
        hd = if is_kclass && (cov_type == :hc2 || cov_type == :hc3)
            WtWinv = Matrix{T}(robust_inv(Symmetric(vcov_design' * vcov_design)))
            _hat_diag(vcov_design, WtWinv)
        else
            nothing
        end
        vcov_red = _reg_vcov(vcov_design, resid, cov_type, bread_inv;
                             clusters=clusters, hat_diag=hd)
    end

    # ---- Joint slope F-test (honors cov_type & k-class vcov_red; df2 = G - 1 for :cluster) ----
    df2_f = cov_type == :cluster ? (length(_cluster_buckets(clusters)) - 1) : (n - k_eff)
    f_stat, f_pval = _ols_f_test(beta_red, bread_inv, ssr, n, k_eff;
                                 X=X_use, vcov_mat=vcov_red, df2=df2_f)

    # ---- Log-likelihood, AIC, BIC (undefined for non-MLE IV estimators) ----
    loglik = T(NaN)
    aic_val = T(NaN)
    bic_val = T(NaN)

    beta = zeros(T, k)
    beta[keep_idx] .= beta_red
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_red
    omitted = Bool[!(j in keep_idx) for j in 1:k]

    # ---- Weak-instrument diagnostics ----
    m_use = size(Zm_use, 2)
    fs_f = _first_stage_f(X_use, Zm_use, endog_eff)
    if isfinite(fs_f) && fs_f < T(10)
        @warn "estimate_iv: weak instruments detected (first-stage F = $(round(fs_f, digits=2)) < 10; Staiger & Stock 1997 / Stock & Yogo 2005). 2SLS estimates may be biased and standard errors unreliable; consider `method=:liml`, `method=:fuller`, or `anderson_rubin_ci`."
    end
    cd_f = _cragg_donald_f(X_use, Zm_use, endog_eff)
    kp_cov = cov_type == :ols ? :hc1 : cov_type
    kp_f = _kleibergen_paap_f(X_use, Zm_use, endog_eff; cov_type=kp_cov, clusters=clusters)
    q_excl = m_use - (k_eff - length(endog_eff))
    sy = _stock_yogo_cv(length(endog_eff), q_excl)
    cd_val = (cd_f === nothing || isnan(cd_f)) ? nothing : cd_f
    kp_val = (kp_f === nothing || isnan(kp_f)) ? nothing : kp_f
    sy_val = sy === nothing ? nothing : T(sy)

    # ---- Diagnostics: Sargan-Hansen test ----
    sargan_s, sargan_p = _sargan_test(resid, Zm_use, length(endog_eff), k_eff, cov_type;
                                      y=yv, X=X_use, clusters=clusters)

    RegModel{T}(
        yv, Xm, beta, vcov_mat,
        resid, fitted_vals,
        ssr, tss, r2_val, adj_r2_val, f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :iv, cov_type,
        nothing,                        # weights
        Zm_use, endogenous,             # Z, endogenous
        fs_f, sargan_s, sargan_p,       # first_stage_f, sargan_stat, sargan_pval
        cd_val, kp_val, sy_val,         # cragg_donald_f, kleibergen_paap_f, stock_yogo_10pct
        kclass_k_val, kappa_hat_val,    # kclass_k, kappa_hat (EV-36)
        omitted,
        depvar
    )
end

# Float fallback: convert to Float64
function estimate_iv(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix; kwargs...)
    estimate_iv(Float64.(y), Float64.(X), Float64.(Z); kwargs...)
end
