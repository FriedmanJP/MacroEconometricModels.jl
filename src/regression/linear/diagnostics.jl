# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Diagnostic tools for cross-sectional regression models: Variance Inflation
Factors (VIF) for multicollinearity detection and classification tables for
binary response models.
"""


# =============================================================================
# Variance Inflation Factors
# =============================================================================

"""
    vif(m::RegModel{T}) -> Vector{T}

Compute Variance Inflation Factors for each non-intercept regressor.

VIF_j = 1 / (1 - R^2_j), where R^2_j is the R-squared from regressing x_j on
all other regressors (excluding the intercept column). A VIF > 10 indicates
severe multicollinearity (Belsley, Kuh & Welsch 1980).

# Arguments
- `m::RegModel{T}` — estimated OLS/WLS model

# Returns
`Vector{T}` of VIF values, one per non-intercept regressor. The order matches
`m.varnames` with the intercept column removed.

# Examples
```julia
m = estimate_reg(y, X; varnames=["const", "x1", "x2"])
v = vif(m)  # VIF for x1, x2
```

# References
- Belsley, D. A., Kuh, E. & Welsch, R. E. (1980). *Regression Diagnostics*.
  Wiley.
- Greene, W. H. (2018). *Econometric Analysis*. 8th ed. Pearson, ch. 4.
"""
function _require_ols_wls(m::RegModel, fname::AbstractString)
    (m.method === :iv || m.Z !== nothing) && throw(ArgumentError(
        "$fname is defined for OLS/WLS RegModel fits only (got method=:$(m.method))"))
    return nothing
end

function vif(m::RegModel{T}) where {T<:AbstractFloat}
    _require_ols_wls(m, "vif")
    X = m.X
    n, k = size(X)

    # Detect intercept column(s) on raw X: all values equal
    is_intercept = Bool[all(X[:, j] .== X[1, j]) for j in 1:k]
    has_intercept = any(is_intercept)
    non_intercept = findall(.!is_intercept)

    length(non_intercept) >= 1 ||
        throw(ArgumentError("VIF requires at least one non-intercept regressor"))

    w = m.weights
    Xw = w === nothing ? Matrix{T}(X) : sqrt.(w) .* Matrix{T}(X)
    vif_vals = Vector{T}(undef, length(non_intercept))

    for (idx, j) in enumerate(non_intercept)
        # Dependent variable: (weighted) column j
        x_j = Xw[:, j]

        # Regressors: all other columns (including intercept when present)
        other_cols = setdiff(1:k, j)
        if isempty(other_cols)
            vif_vals[idx] = one(T)
            continue
        end
        X_other = Xw[:, other_cols]

        # Scale-safe QR OLS regression of x_j on independent columns of X_other
        keep_o = _indep_cols(X_other)
        resid_j = if isempty(keep_o)
            x_j
        else
            Xo = X_other[:, keep_o]
            cnorms = T[norm(@view Xo[:, c]) for c in 1:size(Xo, 2)]
            Xon = Xo ./ cnorms'
            beta_n = qr(Xon) \ x_j
            x_j .- Xon * beta_n
        end

        # R^2_j: (weighted) centered when intercept is present, uncentered otherwise so VIF >= 1
        tss_j = if has_intercept
            if w === nothing
                x_bar = mean(x_j)
                sum((xi - x_bar)^2 for xi in x_j)
            else
                x_raw_j = @view X[:, j]
                x_bar_w = dot(w, x_raw_j) / sum(w)
                sum(w[i] * (x_raw_j[i] - x_bar_w)^2 for i in 1:n)
            end
        else
            dot(x_j, x_j)
        end
        tss_j = max(tss_j, T(1e-300))
        ssr_j = dot(resid_j, resid_j)
        r2_j = clamp(one(T) - ssr_j / tss_j, zero(T), one(T))

        # VIF_j = 1 / (1 - R^2_j), clamped to avoid division by zero
        vif_vals[idx] = one(T) / max(one(T) - r2_j, T(1e-10))
    end

    vif_vals
end

# =============================================================================
# Classification Table
# =============================================================================

"""
    classification_table(m::Union{LogitModel{T},ProbitModel{T}}; threshold=0.5) -> Dict{String,Any}

Compute a classification table (confusion matrix) and summary metrics for a
binary response model.

# Arguments
- `m` — estimated LogitModel or ProbitModel
- `threshold::Real` — classification threshold (default 0.5)

# Returns
Dict with keys:
- `"confusion"` — 2x2 confusion matrix [[TN, FP], [FN, TP]]
- `"accuracy"` — (TP + TN) / N
- `"sensitivity"` — TP / (TP + FN) (true positive rate / recall)
- `"specificity"` — TN / (TN + FP) (true negative rate)
- `"precision"` — TP / (TP + FP) (positive predictive value)
- `"f1_score"` — 2 * precision * recall / (precision + recall)
- `"n"` — number of observations
- `"threshold"` — classification threshold used

# Examples
```julia
m = estimate_logit(y, X)
ct = classification_table(m)
ct["accuracy"]    # overall accuracy
ct["confusion"]   # 2x2 confusion matrix
```

# References
- Agresti, A. (2002). *Categorical Data Analysis*. 2nd ed. Wiley.
"""
function classification_table(m::Union{LogitModel{T},ProbitModel{T}};
                               threshold::Real=0.5) where {T<:AbstractFloat}
    y = m.y
    p_hat = m.fitted
    n = length(y)
    thresh = T(threshold)

    # Predicted classes
    y_pred = T.(p_hat .>= thresh)

    # Confusion matrix elements
    tp = zero(T)
    tn = zero(T)
    fp = zero(T)
    fn = zero(T)

    @inbounds for i in 1:n
        if y[i] == one(T) && y_pred[i] == one(T)
            tp += one(T)
        elseif y[i] == zero(T) && y_pred[i] == zero(T)
            tn += one(T)
        elseif y[i] == zero(T) && y_pred[i] == one(T)
            fp += one(T)
        else  # y == 1, pred == 0
            fn += one(T)
        end
    end

    # Metrics
    accuracy = (tp + tn) / T(n)

    sensitivity = (tp + fn) > zero(T) ? tp / (tp + fn) : zero(T)
    specificity = (tn + fp) > zero(T) ? tn / (tn + fp) : zero(T)
    prec = (tp + fp) > zero(T) ? tp / (tp + fp) : zero(T)

    f1 = (prec + sensitivity) > zero(T) ?
        2 * prec * sensitivity / (prec + sensitivity) : zero(T)

    # Confusion matrix: rows = actual (0, 1), cols = predicted (0, 1)
    confusion = Matrix{T}([tn fp; fn tp])

    Dict{String,Any}(
        "confusion"   => confusion,
        "accuracy"    => accuracy,
        "sensitivity" => sensitivity,
        "specificity" => specificity,
        "precision"   => prec,
        "f1_score"    => f1,
        "n"           => n,
        "threshold"   => thresh
    )
end

# =============================================================================
# OLS Residual Diagnostics — EV-31 (#439)
# =============================================================================
# White (1980), Breusch-Pagan (1979) / Koenker (1981), Glejser (1969),
# Harvey (1976), Breusch (1978) & Godfrey (1978), Ramsey (1969, RESET).
#
# All consume a fitted `RegModel{T}`, run an auxiliary OLS regression, and
# report an nR^2 chi-squared statistic and/or an F-form. Raw-data `(resid, X)`
# convenience methods delegate to the same kernels.
#
# Note: The random-effects panel LM test is exported separately as
# `test_breusch_pagan_lm(::PanelRegModel)` in `src/regression/panel/tests.jl`.

"""
    RegDiagnosticResult{T} <: StatsAPI.HypothesisTest

Result of an OLS residual-diagnostic test (heteroskedasticity, serial
correlation, or functional form) on a fitted [`RegModel`](@ref).

# Fields
- `test_name::String` — e.g. `"White test"`.
- `h0::String` — null hypothesis in words.
- `statistic::T` — primary test statistic. When `df` is an `Int` this is an
  nR² χ² statistic; when `df` is a `Tuple{Int,Int}` it is an F statistic.
- `pvalue::T` — p-value of the primary statistic.
- `df::Union{Int,Tuple{Int,Int}}` — χ² degrees of freedom (`Int`) or `(df1, df2)`
  for an F-form primary statistic.
- `f_stat::Union{Nothing,T}` — secondary F-form statistic (reported alongside the
  χ² statistic, e.g. for the Breusch–Godfrey test); `nothing` when not applicable.
- `f_pvalue::Union{Nothing,T}` — p-value of `f_stat`.
- `f_df::Union{Nothing,Tuple{Int,Int}}` — `(df1, df2)` of `f_stat`.
- `aux_r2::T` — R² of the auxiliary regression.
- `n::Int` — number of observations used in the auxiliary regression.

# See also
[`test_white`](@ref), [`test_breusch_pagan`](@ref), [`test_glejser`](@ref),
[`test_harvey`](@ref), [`test_breusch_godfrey`](@ref), [`test_reset`](@ref).
"""
struct RegDiagnosticResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    test_name::String
    h0::String
    statistic::T
    pvalue::T
    df::Union{Int,Tuple{Int,Int}}
    f_stat::Union{Nothing,T}
    f_pvalue::Union{Nothing,T}
    f_df::Union{Nothing,Tuple{Int,Int}}
    aux_r2::T
    n::Int
end

# --- Internal helpers ---------------------------------------------------------

# Indices of the non-intercept columns of a regressor matrix (an intercept
# column is one whose entries are all equal). Mirrors the `vif` convention.
function _nonintercept_cols(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    k = size(X, 2)
    is_intercept = Bool[all(X[:, j] .== X[1, j]) for j in 1:k]
    findall(.!is_intercept)
end

# Pivoted-QR rank-revealing selection of linearly independent columns of `M`.
# Column-normalizes non-zero columns first so rank detection is scale-invariant
# across mixed-scale columns (e.g. x vs x² on macro-scale data).
# Returns the (sorted) column indices to keep.
function _indep_cols(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, p = size(M)
    p == 0 && return Int[]
    cnorms = T[norm(@view M[:, j]) for j in 1:p]
    nz = findall(>(zero(T)), cnorms)
    isempty(nz) && return Int[]
    Mn = Matrix{T}(undef, n, length(nz))
    @inbounds for (idx, j) in enumerate(nz)
        Mn[:, idx] .= @view(M[:, j]) ./ cnorms[j]
    end
    F = qr(Mn, ColumnNorm())
    absr = abs.(diag(F.R))
    isempty(absr) && return Int[]
    thresh = maximum(absr) * eps(real(T)) * max(n, length(nz))
    r = count(>(thresh), absr)
    sort(nz[F.p[1:r]])
end

# Centered R² of regressing `dep` on the columns of `Z` (with an implicit
# intercept), computed on demeaned, column-scaled data via QR so the intercept
# is handled exactly and collinear `Z` columns are dropped without normal-equation
# ill-conditioning. Returns `(r2, df, tss)`.
function _aux_centered_r2(dep::AbstractVector{T}, Z::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = length(dep)
    dc = dep .- mean(dep)
    tss = max(dot(dc, dc), T(1e-300))
    size(Z, 2) == 0 && return (zero(T), 0, tss)
    Zc = Z .- mean(Z, dims = 1)
    keep = _indep_cols(Zc)
    isempty(keep) && return (zero(T), 0, tss)
    Zk = Zc[:, keep]
    cnorms = T[norm(@view Zk[:, j]) for j in 1:size(Zk, 2)]
    Zkn = Zk ./ cnorms'
    beta_n = qr(Zkn) \ dc
    resid = dc .- Zkn * beta_n
    ssr = dot(resid, resid)
    r2 = one(T) - ssr / tss
    (clamp(r2, zero(T), one(T)), length(keep), tss)
end

_chisq_p(stat::T, df::Int) where {T<:AbstractFloat} =
    (df < 1 || !(stat > zero(T)) || !isfinite(stat)) ? one(T) : T(ccdf(Chisq(df), stat))

function _f_p(f::T, df1::Int, df2::Int) where {T<:AbstractFloat}
    (df1 < 1 || df2 < 1 || !(f > zero(T)) || !isfinite(f)) && return one(T)
    T(ccdf(FDist(df1, df2), f))
end

# =============================================================================
# White (1980) heteroskedasticity test
# =============================================================================

"""
    test_white(m::RegModel; cross_terms=true) -> RegDiagnosticResult
    test_white(resid, X; cross_terms=true) -> RegDiagnosticResult

White's (1980) general test for heteroskedasticity. Regresses the squared OLS
residuals on the original (non-intercept) regressors, their squares, and — when
`cross_terms=true` — their pairwise cross-products. The statistic is
`nR²_aux ~ χ²(df)`, with `df` equal to the number of auxiliary regressors
(excluding the constant) that survive collinearity pruning.

With `cross_terms=true` the auxiliary design has up to `k(k+3)/2` terms; columns
that are linearly dependent (e.g. the square of a 0/1 dummy, which equals the
dummy itself) are dropped via a rank-revealing pivoted QR and `df` is reduced
accordingly.

# Arguments
- `m::RegModel` — fitted OLS/WLS model (or pass `resid`, `X` directly).
- `cross_terms::Bool=true` — include pairwise cross-products.

H₀: homoskedasticity (error variance unrelated to the regressors).

# References
- White, H. (1980). *Econometrica* 48(4), 817–838.
"""
function test_white(resid::AbstractVector{T}, X::AbstractMatrix{T};
                    cross_terms::Bool=true) where {T<:AbstractFloat}
    ni = _nonintercept_cols(X)
    Z = Matrix{T}(X[:, ni])
    n, kz = size(Z)
    dep = resid .^ 2
    # Auxiliary regressors: levels, squares, (optional) cross-products.
    cols = Vector{Vector{T}}()
    for j in 1:kz
        push!(cols, Z[:, j])
    end
    for j in 1:kz
        push!(cols, Z[:, j] .^ 2)
    end
    if cross_terms
        for i in 1:kz, j in (i+1):kz
            push!(cols, Z[:, i] .* Z[:, j])
        end
    end
    aux = isempty(cols) ? zeros(T, n, 0) : reduce(hcat, cols)
    r2, df, _ = _aux_centered_r2(dep, aux)
    stat = T(n) * r2
    pval = _chisq_p(stat, df)
    h0 = "Homoskedasticity (error variance unrelated to regressors)"
    RegDiagnosticResult{T}("White test" * (cross_terms ? "" : " (no cross-terms)"),
                           h0, stat, pval, df, nothing, nothing, nothing, r2, n)
end

function test_white(m::RegModel{T}; cross_terms::Bool=true) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_white")
    r = m.weights === nothing ? m.residuals : sqrt.(m.weights) .* m.residuals
    test_white(r, m.X; cross_terms=cross_terms)
end

# =============================================================================
# Breusch–Pagan (1979) / Koenker (1981) heteroskedasticity test
# =============================================================================

"""
    test_breusch_pagan(m::RegModel; studentized=true, het_regressors=nothing) -> RegDiagnosticResult
    test_breusch_pagan(resid, X; studentized=true, het_regressors=nothing) -> RegDiagnosticResult

Breusch–Pagan (1979) test for heteroskedasticity, defaulting to the Koenker
(1981) studentized version. Regresses the squared residuals on `het_regressors`
(default = the model's non-intercept regressors).

- `studentized=true` (default) — Koenker's `nR²_aux ~ χ²(p)` form, robust to
  non-normal errors. This matches R `lmtest::bptest(..., studentize=TRUE)`.
- `studentized=false` — the original BP form `½·ESS ~ χ²(p)`, where `ESS` is the
  explained sum of squares from regressing `resid²/σ̂²` (with `σ̂² = SSR/n`) on the
  regressors. Valid only under Gaussian errors.

See also [`test_breusch_pagan_lm`](@ref) for the panel random-effects LM test.

H₀: homoskedasticity.

# References
- Breusch, T. S. & Pagan, A. R. (1979). *Econometrica* 47(5), 1287–1294.
- Koenker, R. (1981). *Journal of Econometrics* 17(1), 107–112.
"""
function test_breusch_pagan(resid::AbstractVector{T}, X::AbstractMatrix{T};
                            studentized::Bool=true,
                            het_regressors::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    Z = het_regressors === nothing ? Matrix{T}(X[:, _nonintercept_cols(X)]) : Matrix{T}(het_regressors)
    n = length(resid)
    if studentized
        dep = resid .^ 2
        r2, df, _ = _aux_centered_r2(dep, Z)
        stat = T(n) * r2
        name = "Breusch-Pagan test (Koenker studentized)"
    else
        sigma2 = dot(resid, resid) / T(n)          # MLE variance (σ̂² = SSR/n)
        g = (resid .^ 2) ./ max(sigma2, T(1e-300))
        r2, df, tss = _aux_centered_r2(g, Z)
        ess = r2 * tss                             # explained SS of the g-regression
        stat = T(0.5) * ess
        name = "Breusch-Pagan test (original)"
    end
    pval = _chisq_p(stat, df)
    RegDiagnosticResult{T}(name, "Homoskedasticity", stat, pval, df,
                           nothing, nothing, nothing, r2, n)
end

function test_breusch_pagan(m::RegModel{T}; studentized::Bool=true,
                            het_regressors::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_breusch_pagan")
    r = m.weights === nothing ? m.residuals : sqrt.(m.weights) .* m.residuals
    test_breusch_pagan(r, m.X; studentized=studentized, het_regressors=het_regressors)
end

# =============================================================================
# Glejser (1969) heteroskedasticity test
# =============================================================================

"""
    test_glejser(m::RegModel) -> RegDiagnosticResult
    test_glejser(resid, X) -> RegDiagnosticResult

Glejser's (1969) test for heteroskedasticity: regress the absolute residuals
`|resid|` on the (non-intercept) regressors and F-test the joint significance of
the slopes. The primary statistic is the F-form `F(p, n−p−1)`; the auxiliary R²
is stored in `aux_r2`.

H₀: homoskedasticity (|resid| unrelated to the regressors).

# References
- Glejser, H. (1969). *JASA* 64(325), 316–323.
"""
function test_glejser(resid::AbstractVector{T}, X::AbstractMatrix{T}) where {T<:AbstractFloat}
    Z = Matrix{T}(X[:, _nonintercept_cols(X)])
    n = length(resid)
    dep = abs.(resid)
    r2, df, _ = _aux_centered_r2(dep, Z)
    df1 = df
    df2 = n - df1 - 1                              # minus the constant
    f = (df1 >= 1 && df2 >= 1 && r2 < one(T)) ?
        (r2 / df1) / ((one(T) - r2) / T(df2)) : zero(T)
    pval = _f_p(f, df1, df2)
    RegDiagnosticResult{T}("Glejser test", "Homoskedasticity (|resid| unrelated to regressors)",
                           f, pval, (df1, df2), nothing, nothing, nothing, r2, n)
end

function test_glejser(m::RegModel{T}) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_glejser")
    r = m.weights === nothing ? m.residuals : sqrt.(m.weights) .* m.residuals
    test_glejser(r, m.X)
end

# =============================================================================
# Harvey (1976) multiplicative-heteroskedasticity test
# =============================================================================

"""
    test_harvey(m::RegModel) -> RegDiagnosticResult
    test_harvey(resid, X) -> RegDiagnosticResult

Harvey's (1976) test for multiplicative heteroskedasticity: regress
`log(resid²)` on the (non-intercept) regressors; the statistic is
`nR²_aux ~ χ²(p)`.

H₀: homoskedasticity (`log(resid²)` unrelated to the regressors).

# References
- Harvey, A. C. (1976). *Econometrica* 44(3), 461–465.
"""
function test_harvey(resid::AbstractVector{T}, X::AbstractMatrix{T}) where {T<:AbstractFloat}
    Z = Matrix{T}(X[:, _nonintercept_cols(X)])
    n = length(resid)
    dep = log.(max.(resid .^ 2, T(1e-300)))       # guard log(0) for exact-zero residuals
    r2, df, _ = _aux_centered_r2(dep, Z)
    stat = T(n) * r2
    pval = _chisq_p(stat, df)
    RegDiagnosticResult{T}("Harvey test", "Homoskedasticity (log resid² unrelated to regressors)",
                           stat, pval, df, nothing, nothing, nothing, r2, n)
end

function test_harvey(m::RegModel{T}) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_harvey")
    r = m.weights === nothing ? m.residuals : sqrt.(m.weights) .* m.residuals
    test_harvey(r, m.X)
end

# =============================================================================
# Breusch (1978) – Godfrey (1978) serial-correlation LM test
# =============================================================================

"""
    test_breusch_godfrey(m::RegModel; lags=1) -> RegDiagnosticResult
    test_breusch_godfrey(resid, X; lags=1) -> RegDiagnosticResult

Breusch (1978)–Godfrey (1978) Lagrange-multiplier test for serial correlation up
to order `lags`. Regresses the residuals on the original regressors `X` **and**
`lags` lagged residuals; missing pre-sample lags are **zero-padded** (the
standard `lmtest::bgtest` convention).

Reports both the χ² LM form `nR²_aux ~ χ²(p)` (primary `statistic`/`df`) and the
F-form (in `f_stat`/`f_pvalue`/`f_df`), the latter from comparing the auxiliary
regression against the restricted regression of the residuals on `X` alone.

H₀: no serial correlation up to order `lags`.

# References
- Breusch, T. S. (1978). *Australian Economic Papers* 17(31), 334–355.
- Godfrey, L. G. (1978). *Econometrica* 46(6), 1293–1301.
"""
function test_breusch_godfrey(resid::AbstractVector{T}, X::AbstractMatrix{T};
                              lags::Int=1) where {T<:AbstractFloat}
    lags >= 1 || throw(ArgumentError("lags must be ≥ 1 (got $lags)"))
    n = length(resid)
    lags < n || throw(ArgumentError("lags ($lags) must be < n ($n)"))
    Xm = Matrix{T}(X)
    # Lagged residuals with zero-padding for pre-sample values.
    E = zeros(T, n, lags)
    for j in 1:lags
        @inbounds for i in (j+1):n
            E[i, j] = resid[i-j]
        end
    end
    # Auxiliary: resid ~ X + lagged residuals via column-scaled QR (no normal equations).
    has_intercept = length(_nonintercept_cols(Xm)) < size(Xm, 2)
    keep0 = _indep_cols(Xm)
    Xk = Xm[:, keep0]
    ssr0 = if isempty(keep0)
        dot(resid, resid)
    else
        cn0 = T[norm(@view Xk[:, j]) for j in 1:size(Xk, 2)]
        Xkn = Xk ./ cn0'
        r0 = resid .- Xkn * (qr(Xkn) \ resid)
        dot(r0, r0)
    end

    aux_full = hcat(Xm, E)
    keep = _indep_cols(aux_full)
    Ak = aux_full[:, keep]
    ssr1 = if isempty(keep)
        dot(resid, resid)
    else
        cn1 = T[norm(@view Ak[:, j]) for j in 1:size(Ak, 2)]
        Akn = Ak ./ cn1'
        r_aux = resid .- Akn * (qr(Akn) \ resid)
        dot(r_aux, r_aux)
    end
    tss = if has_intercept
        dbar = mean(resid)
        max(sum((r - dbar)^2 for r in resid), T(1e-300))
    else
        max(dot(resid, resid), T(1e-300))
    end
    r2 = clamp(one(T) - ssr1 / tss, zero(T), one(T))
    stat = T(n) * r2
    df = max(length(keep) - length(keep0), 0)
    pval = _chisq_p(stat, df)
    kk = length(keep)
    df2 = n - kk
    ssr_diff = max(ssr0 - ssr1, zero(T))
    fstat = (df >= 1 && df2 >= 1 && ssr1 > zero(T)) ?
        (ssr_diff / T(df)) / (ssr1 / T(df2)) : zero(T)
    fpval = _f_p(fstat, df, df2)
    RegDiagnosticResult{T}("Breusch-Godfrey test (lags=$lags)",
                           "No serial correlation up to order $lags",
                           stat, pval, df, fstat, fpval, (df, df2), r2, n)
end

function test_breusch_godfrey(m::RegModel{T}; lags::Int=1) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_breusch_godfrey")
    if m.weights !== nothing
        sw = sqrt.(m.weights)
        return test_breusch_godfrey(sw .* m.residuals, sw .* m.X; lags=lags)
    end
    test_breusch_godfrey(m.residuals, m.X; lags=lags)
end

# =============================================================================
# Ramsey (1969) RESET functional-form test
# =============================================================================

"""
    test_reset(m::RegModel; powers=2:4) -> RegDiagnosticResult

Ramsey's (1969) RESET test for functional-form misspecification. Augments the
original regression of `y` on `X` with powers `ŷ^2 … ŷ^k` of the **fitted
values** (not of individual regressors) and F-tests that the added powers are
jointly zero.

The primary statistic is the F-form `F(q, n−k_aug)` where `q = length(powers)`
and `k_aug` is the number of columns of the augmented (collinearity-pruned)
design.

H₀: correct functional form (added power terms jointly zero).

# Keyword Arguments
- `powers=2:4`: integer exponent(s) ``\\ge 2`` of fitted values ``\\hat{y}^p`` appended to the auxiliary regression.

# References
- Ramsey, J. B. (1969). *JRSS-B* 31(2), 350–371.
"""
function test_reset(m::RegModel{T}; powers=2:4) where {T<:AbstractFloat}
    _require_ols_wls(m, "test_reset")
    pw = collect(powers)
    (!isempty(pw) && all(p -> p >= 2, pw)) ||
        throw(ArgumentError("RESET powers must be non-empty and all ≥ 2 (got $pw)"))
    y = m.y
    X = Matrix{T}(m.X)
    yhat = m.fitted
    n = length(y)

    # Center and standardize fitted values before taking powers to eliminate
    # macro-scale ill-conditioning (e.g. y ~ 20,000 => yhat^4 ~ 1.6e17).
    # Standardizing z = (yhat - mean(yhat)) / std(yhat) is algebraically exact
    # whenever X includes an intercept and `powers` is contiguous from 2;
    # otherwise pure RMS scaling z = yhat / rms(yhat) preserves span(X, yhat^p)
    # for arbitrary power subsets and no-intercept models.
    has_intercept = length(_nonintercept_cols(X)) < size(X, 2)
    pw_sorted = sort(unique(Int.(pw)))
    is_contiguous_from_2 = pw_sorted == collect(2:maximum(pw_sorted))
    z = if has_intercept && is_contiguous_from_2
        s = std(yhat)
        s > eps(T) ? (yhat .- mean(yhat)) ./ s : zeros(T, n)
    else
        rms = sqrt(mean(abs2, yhat))
        rms > eps(T) ? yhat ./ rms : zeros(T, n)
    end
    P = reduce(hcat, [z .^ T(p) for p in pw])

    # Apply WLS weights consistently when present so restricted/unrestricted SSRs match.
    if m.weights !== nothing
        sw = sqrt.(m.weights)
        y_use = sw .* y
        X_use = sw .* X
        P_use = sw .* P
    else
        y_use = y
        X_use = X
        P_use = P
    end

    # Frisch–Waugh–Lovell QR decomposition (no normal equations X'X):
    # 1. Orthonormalize independent columns of X_use via column-scaled QR.
    keep_x = _indep_cols(X_use)
    r_x = length(keep_x)
    if r_x == 0
        c2 = copy(y_use)
        P2 = copy(P_use)
    else
        Xk = X_use[:, keep_x]
        xnorms = T[norm(@view Xk[:, j]) for j in 1:r_x]
        Xkn = Xk ./ xnorms'
        Fx = qr(Xkn)
        Qty = Fx.Q' * y_use
        c2 = Qty[(r_x + 1):end]
        QtP = Fx.Q' * P_use
        P2 = QtP[(r_x + 1):end, :]
    end
    ssr0 = dot(c2, c2)

    # 2. Prune power columns linearly dependent on X (or on earlier powers) so df1
    #    reflects exact added rank (e.g., binary dummy => df1 = 0).
    p_orig_norms = T[norm(@view P_use[:, j]) for j in 1:size(P_use, 2)]
    p2_norms = T[norm(@view P2[:, j]) for j in 1:size(P2, 2)]
    tol_proj = max(T(1e-10), T(100) * eps(T) * T(max(n, size(P_use, 2))))
    cand = [j for j in 1:size(P2, 2) if p_orig_norms[j] > zero(T) && p2_norms[j] > tol_proj * p_orig_norms[j]]

    df1 = 0
    ssr_diff = zero(T)
    ssr1 = ssr0
    if !isempty(cand) && length(c2) > 0
        P2_cand = P2[:, cand]
        P2n = Matrix{T}(undef, size(P2_cand))
        @inbounds for (idx, j) in enumerate(cand)
            P2n[:, idx] .= @view(P2[:, j]) ./ p_orig_norms[j]
        end
        Fp_piv = qr(P2n, ColumnNorm())
        rp = abs.(diag(Fp_piv.R))
        thresh_p = isempty(rp) ? zero(T) : maximum(rp) * eps(real(T)) * max(size(P2n, 1), size(P2n, 2)) * T(100)
        df1 = count(>(thresh_p), rp)
        if df1 > 0
            keep_p = cand[sort(Fp_piv.p[1:df1])]
            P2k = P2[:, keep_p]
            p2k_norms = T[norm(@view P2k[:, j]) for j in 1:df1]
            P2kn = P2k ./ p2k_norms'
            Fp = qr(P2kn)
            d = Fp.Q' * c2
            ssr_diff = dot(@view(d[1:df1]), @view(d[1:df1]))
            ssr1 = dot(@view(d[(df1 + 1):end]), @view(d[(df1 + 1):end]))
        end
    end

    df2 = n - r_x - df1
    if df1 >= 1 && df2 >= 1
        if ssr1 > zero(T)
            fstat = (ssr_diff / T(df1)) / (ssr1 / T(df2))
            pval = _f_p(fstat, df1, df2)
        elseif ssr_diff > zero(T)
            fstat = T(Inf)
            pval = zero(T)
        else
            fstat = zero(T)
            pval = one(T)
        end
    else
        fstat = zero(T)
        pval = one(T)
    end

    # Auxiliary R² of the augmented regression (weighted TSS for WLS, centered TSS for OLS).
    tss = if m.weights !== nothing
        wsum = sum(m.weights)
        yw_bar = sum(m.weights .* y) / wsum
        max(sum(m.weights[i] * (y[i] - yw_bar)^2 for i in 1:n), T(1e-300))
    else
        ybar = mean(y)
        max(sum((yi - ybar)^2 for yi in y), T(1e-300))
    end
    r2 = clamp(one(T) - ssr1 / tss, zero(T), one(T))
    RegDiagnosticResult{T}("Ramsey RESET test (powers=$(pw))",
                           "Correct functional form (added power terms jointly zero)",
                           fstat, pval, (df1, df2), nothing, nothing, nothing, r2, n)
end

# =============================================================================
# Display — RegDiagnosticResult
# =============================================================================

function Base.show(io::IO, r::RegDiagnosticResult{T}) where {T}
    is_f = r.df isa Tuple
    stat_label = is_f ? "F statistic" : "χ² statistic (nR²)"
    df_str = is_f ? "($(r.df[1]), $(r.df[2]))" : string(r.df)
    dist_lbl = is_f ? "F$(df_str)" : "χ²($(df_str))"
    h0_low = lowercase(r.h0)
    h1 = occursin("homoskedasticity", h0_low) ? "Heteroskedasticity present" :
         occursin("serial correlation", h0_low) ? "Serial correlation present" :
         occursin("functional form", h0_low) ? "Functional form misspecified" :
         "Parameter instability / predictive failure"
    extra = Pair{String,Any}["Degrees of freedom" => df_str]
    r.aux_r2 > zero(T) && push!(extra, "Auxiliary R²" => _fmt(r.aux_r2))
    if r.f_stat !== nothing
        f_stars = _significance_stars(r.f_pvalue)
        f_cell = isempty(f_stars) ? _fmt(r.f_stat) : string(_fmt(r.f_stat), " ", f_stars)
        push!(extra, "F statistic" => f_cell)
        push!(extra, "F df" => "($(r.f_df[1]), $(r.f_df[2]))")
        push!(extra, "F P-value" => _format_pvalue(r.f_pvalue))
    end
    _hypothesis_test_table(io, r.test_name;
        h0 = r.h0,
        h1 = h1,
        spec_rows = Pair{String,Any}[
            "Observations" => r.n,
        ],
        statistic = r.statistic,
        stat_label = stat_label,
        dist_label = dist_lbl,
        pvalue = r.pvalue,
        extra_rows = extra,
        reject_direction = :greater,
    )
end

"""
    report(r::RegDiagnosticResult)

Print an OLS residual-diagnostic test result.
"""
report(r::RegDiagnosticResult) = report(stdout, r)
report(io::IO, r::RegDiagnosticResult) = (show(io, r); nothing)
