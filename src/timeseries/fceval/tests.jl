# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-39 (#447): Forecast-comparison tests.
#
# References: Diebold & Mariano (1995, JBES); Harvey, Leybourne & Newbold
# (1997, IJF; 1998, JBES); Clark & West (2007, J. Econometrics);
# Mincer & Zarnowitz (1969).
#
# Long-run-variance reuse (EV-12 / src/core/covariance.jl):
#   * MZ / encompassing HAC covariances reuse `newey_west` (bandwidth=L,
#     bartlett) — its meat `S` is built WITHOUT ÷n and the bread is
#     (X'X)^{-1}, giving the coefficient sandwich directly.
#   * The DM / CW scalar long-run variance is computed by `_dm_lrvar`, which
#     matches R `forecast::dm.test`'s truncated `acf` estimator: γ₀ + 2Σγⱼ with
#     each γⱼ divided by T, so `V̂/T` scaling is exact (see the scaling note).

"""
    _dm_lrvar(d, h; kernel=:rectangular) -> T

Truncated long-run variance `V̂ = γ₀ + 2·Σ_{j=1}^{h-1} w_j γ_j` of the loss
differential, with autocovariances `γ_j = (1/T) Σ (d_t−d̄)(d_{t+j}−d̄)`. The
default rectangular (`:rectangular`) kernel (`w_j = 1`) reproduces the `acf`
estimator of R `forecast::dm.test`; `:bartlett` applies `w_j = 1 − j/h`. The
Diebold–Mariano statistic then divides `V̂` by `T`.
"""
function _dm_kernel_weight(j::Int, h::Int, kernel::Symbol, ::Type{T}) where {T<:AbstractFloat}
    x = T(j) / T(h)
    if kernel === :rectangular
        return one(T)
    elseif kernel === :bartlett
        return one(T) - x
    elseif kernel === :parzen
        return x <= T(0.5) ? (one(T) - T(6) * x^2 + T(6) * x^3) : T(2) * (one(T) - x)^3
    elseif kernel === :tukey_hanning
        return T(0.5) * (one(T) + cos(T(π) * x))
    elseif kernel === :qs || kernel === :quadratic_spectral
        z = T(6π) * x / T(5)
        return (T(25) / (T(12) * T(π)^2 * x^2)) * (sin(z) / z - cos(z))
    else
        throw(ArgumentError(
            "kernel must be :rectangular, :bartlett, :parzen, :qs, or :tukey_hanning; got :$kernel"))
    end
end

function _dm_lrvar(d::AbstractVector{T}, h::Int; kernel::Symbol=:rectangular) where {T<:AbstractFloat}
    kernel in (:rectangular, :bartlett, :parzen, :qs, :quadratic_spectral, :tukey_hanning) ||
        throw(ArgumentError(
            "kernel must be :rectangular, :bartlett, :parzen, :qs, or :tukey_hanning; got :$kernel"))
    n = length(d)
    dc = d .- mean(d)
    V = sum(abs2, dc) / n                      # γ₀
    max_j = min(h - 1, n - 1)
    @inbounds for j in 1:max_j
        w = _dm_kernel_weight(j, h, kernel, T)
        gamma_j = zero(T)
        for t in 1:(n - j)
            gamma_j += dc[t + j] * dc[t]
        end
        V += 2 * w * (gamma_j / n)
    end
    return V
end

function _dm_lrvar_psd(d::AbstractVector{T}, h::Int, kernel::Symbol, label::AbstractString) where {T<:AbstractFloat}
    V = _dm_lrvar(d, h; kernel=kernel)
    # Truncated rectangular HAC variance at h >= 2 is not guaranteed PSD on negatively
    # autocorrelated differentials; fall back to PSD Bartlett kernel (EMP-061).
    if V <= zero(T) && kernel === :rectangular && h >= 2
        V = _dm_lrvar(d, h; kernel=:bartlett)
        if V > zero(T)
            @warn "$label: truncated rectangular long-run variance was non-positive at h=$h; falling back to PSD Bartlett kernel."
        end
    end
    V > zero(T) || throw(ArgumentError("long-run variance of the $label is non-positive"))
    return V
end

_loss_fun(loss::Symbol) = loss === :se ? (e -> e^2) :
                          loss === :ad ? (e -> abs(e)) :
                          throw(ArgumentError("loss must be :se, :ad, or a function; got :$loss"))
_loss_fun(loss) = loss   # already a function

"""
    test_diebold_mariano(e1, e2; h=1, loss=:se, hln=true, kernel=:rectangular,
                         alternative=:two_sided) -> DMTestResult
    test_diebold_mariano(actual, fc1, fc2; h=1, loss=:se, hln=true, kernel=:rectangular,
                         alternative=:two_sided) -> DMTestResult

Diebold–Mariano (1995) test of equal predictive accuracy between two forecast
error series `e1`, `e2` (`e = actual − forecast`), or directly from `(actual, fc1, fc2)`.
The loss differential is `d_t = g(e1_t) − g(e2_t)` with `g` the squared (`loss=:se`),
absolute (`loss=:ad`), or a user-supplied loss. The statistic is `DM = d̄ / √(V̂/T)` where
`V̂` is the truncated HAC long-run variance of `d_t` at lag `h−1`.

With `hln=true` (default) the Harvey–Leybourne–Newbold (1997) small-sample
factor `√((T+1−2h+h(h−1)/T)/T)` is applied and the statistic is referenced to
`t_{T−1}`; with `hln=false` it uses `N(0,1)`.

A positive `DM` means model 1 has the *larger* average loss (is worse).

# Keyword Arguments
- `h::Int=1`: Forecast horizon (HAC truncation lag is `h - 1`).
- `loss=:se`: Loss function (`:se` for squared error, `:ad` for absolute error, or a callable `e -> loss(e)`).
- `hln::Bool=true`: Apply the Harvey–Leybourne–Newbold (1997) small-sample correction and `t_{T-1}` reference distribution.
- `kernel::Symbol=:rectangular`: HAC kernel for the long-run variance of the loss differential (`:rectangular`, `:bartlett`, `:parzen`, `:qs`, `:tukey_hanning`).
- `alternative::Symbol=:two_sided`: Alternative hypothesis (`:two_sided`, `:less`, or `:greater`).

!!! warning
    The DM test is **invalid for nested models** — under the null the forecast
    error difference is degenerate. Use [`test_clark_west`](@ref) instead.
"""
function test_diebold_mariano(e1::AbstractVector{<:Real}, e2::AbstractVector{<:Real};
                              h::Int=1, loss=:se, hln::Bool=true,
                              kernel::Symbol=:rectangular, alternative::Symbol=:two_sided)
    T = float(promote_type(eltype(e1), eltype(e2)))
    length(e1) == length(e2) || throw(DimensionMismatch("e1 and e2 must have equal length"))
    _validate_data(e1, "e1")
    _validate_data(e2, "e2")
    n = length(e1)
    n >= 2 || throw(ArgumentError("test_diebold_mariano requires at least 2 observations, got $n"))
    h >= 1 || throw(ArgumentError("h must be ≥ 1"))
    h < n || throw(ArgumentError("forecast horizon h ($h) must be strictly less than sample size n ($n)"))
    alternative in (:two_sided, :less, :greater) ||
        throw(ArgumentError("alternative must be :two_sided, :less, or :greater"))
    g = _loss_fun(loss)
    d = T[g(T(e1[t])) - g(T(e2[t])) for t in 1:n]
    dbar = mean(d)
    V = _dm_lrvar_psd(d, h, kernel, "loss differential")
    stat = dbar / sqrt(V / n)

    if hln
        k = sqrt((n + 1 - 2h + (h * (h - 1)) / n) / n)
        stat *= k
    end
    loss_sym = loss isa Symbol ? loss : :custom
    dof = n - 1
    dist = hln ? TDist(dof) : Normal()
    pval = alternative === :two_sided ? 2 * (1 - cdf(dist, abs(stat))) :
           alternative === :greater   ? (1 - cdf(dist, stat)) :
                                         cdf(dist, stat)
    DMTestResult{T}(T(stat), T(pval), dbar, V, h, loss_sym, hln, alternative, n)
end

function test_diebold_mariano(actual::AbstractVector{<:Real},
                              fc1::AbstractVector{<:Real},
                              fc2::AbstractVector{<:Real};
                              h::Int=1, loss=:se, hln::Bool=true,
                              kernel::Symbol=:rectangular, alternative::Symbol=:two_sided)
    n = length(actual)
    (length(fc1) == n && length(fc2) == n) ||
        throw(DimensionMismatch("actual, fc1, fc2 must have equal length"))
    _validate_data(actual, "actual")
    _validate_data(fc1, "fc1")
    _validate_data(fc2, "fc2")
    return test_diebold_mariano(actual .- fc1, actual .- fc2;
                                h=h, loss=loss, hln=hln, kernel=kernel,
                                alternative=alternative)
end

"""
    test_clark_west(e_small, e_big; h=1, kernel=:rectangular, alternative=:greater) -> ClarkWestResult
    test_clark_west(actual, fc_small, fc_big; h=1, kernel=:rectangular, alternative=:greater) -> ClarkWestResult

Clark–West (2007) adjusted-MSPE test for **nested** models, where the small
(restricted) model is nested in the big (unrestricted) one. Forms the adjusted
differential

    f̂_t = e_small_t² − ( e_big_t² − (ŷ_small,t − ŷ_big,t)² )

using the identity `ŷ_small,t − ŷ_big,t = e_big,t − e_small,t`, and tests
`E[f̂] ≤ 0` (the big model does **not** improve MSPE) against the one-sided
`:greater` alternative. The statistic is `mean(f̂)/√(V̂/T)` with `V̂` the truncated
HAC long-run variance of `f̂_t`, referenced to the standard normal (Clark–West
2007). This is the correct test when [`test_diebold_mariano`](@ref) is invalid because
the models are nested.

# Keyword Arguments
- `h::Int=1`: Forecast horizon (HAC truncation lag is `h - 1`).
- `kernel::Symbol=:rectangular`: HAC kernel for the long-run variance of `f̂_t`.
- `alternative::Symbol=:greater`: Alternative hypothesis (`:greater`, `:two_sided`, or `:less`).
"""
function test_clark_west(e_small::AbstractVector{<:Real}, e_big::AbstractVector{<:Real};
                         h::Int=1, kernel::Symbol=:rectangular,
                         alternative::Symbol=:greater)
    T = float(promote_type(eltype(e_small), eltype(e_big)))
    n = length(e_small)
    length(e_big) == n ||
        throw(DimensionMismatch("e_small and e_big must have equal length"))
    _validate_data(e_small, "e_small")
    _validate_data(e_big, "e_big")
    n >= 2 || throw(ArgumentError("test_clark_west requires at least 2 observations, got $n"))
    h >= 1 || throw(ArgumentError("h must be ≥ 1"))
    h < n || throw(ArgumentError("forecast horizon h ($h) must be strictly less than sample size n ($n)"))
    alternative in (:two_sided, :less, :greater) ||
        throw(ArgumentError("alternative must be :two_sided, :less, or :greater"))
    fhat = T[T(e_small[t])^2 - (T(e_big[t])^2 - (T(e_big[t]) - T(e_small[t]))^2) for t in 1:n]
    fbar = mean(fhat)
    V = _dm_lrvar_psd(fhat, h, kernel, "CW differential")
    stat = fbar / sqrt(V / n)
    dist = Normal()
    pval = alternative === :two_sided ? 2 * (1 - cdf(dist, abs(stat))) :
           alternative === :greater   ? (1 - cdf(dist, stat)) :
                                         cdf(dist, stat)
    ClarkWestResult{T}(T(stat), T(pval), fbar, V, h, alternative, n)
end

function test_clark_west(actual::AbstractVector{<:Real},
                         fc_small::AbstractVector{<:Real},
                         fc_big::AbstractVector{<:Real};
                         h::Int=1, kernel::Symbol=:rectangular,
                         alternative::Symbol=:greater)
    n = length(actual)
    (length(fc_small) == n && length(fc_big) == n) ||
        throw(DimensionMismatch("actual, fc_small, fc_big must have equal length"))
    _validate_data(actual, "actual")
    _validate_data(fc_small, "fc_small")
    _validate_data(fc_big, "fc_big")
    return test_clark_west(actual .- fc_small, actual .- fc_big;
                           h=h, kernel=kernel, alternative=alternative)
end

# HAC coefficient covariance for the level regressions. Reuses `newey_west`
# (bandwidth=L, bartlett) for L≥1; L=0 gives the White (HC0) sandwich.
function _mz_vcov(X::AbstractMatrix{T}, u::AbstractVector{T}, L::Int, kernel::Symbol) where {T<:AbstractFloat}
    _lrv_kernel(kernel)  # validate kernel even when L == 0 (API-02 / #1024)
    if L >= 1
        return newey_west(X, u; bandwidth=L, kernel=kernel)
    else
        XtXi = robust_inv(X' * X)
        G = X .* u
        S = G' * G
        V = XtXi * S * XtXi
        return Matrix{T}((V + V') / 2)
    end
end

"""
    test_mincer_zarnowitz(actual, fc; lags=0, kernel=:bartlett) -> MincerZarnowitzResult

Mincer–Zarnowitz (1969) forecast-efficiency test. Runs the regression
`actual = a + b·fc + u` and jointly tests `(a, b) = (0, 1)` with a Newey–West
HAC covariance (truncation lag `lags`; `lags=0` gives the White sandwich).
Reports the χ²(2) Wald statistic and the equivalent `F(2, T−2)`. A weakly
efficient forecast satisfies `a = 0`, `b = 1`.

# Keyword Arguments
- `lags::Int=0`: HAC truncation lag (`0` uses the White HC0 sandwich; `≥ 1` uses Newey–West HAC).
- `kernel::Symbol=:bartlett`: HAC kernel passed to the covariance estimator (`:bartlett`, `:parzen`, `:qs`, `:tukey_hanning`).
"""
function test_mincer_zarnowitz(actual::AbstractVector{<:Real}, fc::AbstractVector{<:Real};
                               lags::Int=0, kernel::Symbol=:bartlett)
    T = float(promote_type(eltype(actual), eltype(fc)))
    n = length(actual)
    n == length(fc) || throw(DimensionMismatch("actual and fc must have equal length"))
    n >= 3 || throw(ArgumentError("test_mincer_zarnowitz requires at least 3 observations (got $n)"))
    lags >= 0 || throw(ArgumentError("lags must be ≥ 0"))
    _lrv_kernel(kernel)
    y = collect(T, actual)
    fc_v = collect(T, fc)
    _validate_data(y, "actual")
    _validate_data(fc_v, "fc")
    _validate_nonconstant_series(fc_v, "test_mincer_zarnowitz")
    X = hcat(ones(T, n), fc_v)
    XtX = X' * X
    beta = _singular_guard(
        () -> XtX \ (X' * y),
        XtX,
        "test_mincer_zarnowitz",
        "regression design matrix X'X is singular",
    )
    u = y .- X * beta
    V = _mz_vcov(X, u, lags, kernel)
    a, b = beta[1], beta[2]
    se = _safe_diag_se(V)
    d = T[a - 0, b - 1]
    wald = (d' * robust_inv(Matrix{T}(V)) * d)
    fstat = wald / 2
    pval_wald = 1 - cdf(Chisq(2), wald)
    pval_f = 1 - cdf(FDist(2, n - 2), fstat)
    MincerZarnowitzResult{T}(a, b, se, T(wald), T(pval_wald), T(fstat), T(pval_f),
                             lags, kernel, n)
end

"""
    test_encompassing(actual, fc1, fc2; lags=0, kernel=:bartlett) -> ForecastEncompassingResult

Regression-based forecast-encompassing test (Fair & Shiller 1990; cf. Harvey, Leybourne &
Newbold 1998). Estimates `actual = a + b₁·fc1 + b₂·fc2 + u` with a Newey–West HAC
covariance and tests `b₂ = 0`. Non-rejection means forecast 1 **encompasses** forecast 2 —
forecast 2 carries no incremental information beyond a linear recalibration of forecast 1.
The two-sided p-value references `t_{T−3}`.

# Keyword Arguments
- `lags::Int=0`: HAC truncation lag (`0` uses the White HC0 sandwich; `≥ 1` uses Newey–West HAC).
- `kernel::Symbol=:bartlett`: HAC kernel passed to the covariance estimator (`:bartlett`, `:parzen`, `:qs`, `:tukey_hanning`).
"""
function test_encompassing(actual::AbstractVector{<:Real}, fc1::AbstractVector{<:Real},
                           fc2::AbstractVector{<:Real};
                           lags::Int=0, kernel::Symbol=:bartlett)
    T = float(promote_type(eltype(actual), eltype(fc1), eltype(fc2)))
    n = length(actual)
    (length(fc1) == n && length(fc2) == n) ||
        throw(DimensionMismatch("actual, fc1, fc2 must have equal length"))
    n >= 4 || throw(ArgumentError("test_encompassing requires at least 4 observations (got $n)"))
    lags >= 0 || throw(ArgumentError("lags must be ≥ 0"))
    _lrv_kernel(kernel)
    y = collect(T, actual)
    f1_v = collect(T, fc1)
    f2_v = collect(T, fc2)
    _validate_data(y, "actual")
    _validate_data(f1_v, "fc1")
    _validate_data(f2_v, "fc2")
    _validate_nonconstant_series(f1_v, "test_encompassing")
    _validate_nonconstant_series(f2_v, "test_encompassing")
    _validate_nonconstant_series(f2_v .- f1_v, "test_encompassing")
    X = hcat(ones(T, n), f1_v, f2_v)
    rtol = max(T(1e-10), T(100) * eps(T))
    _, omitted, cond_est = _detect_collinear_columns(X, ["intercept", "fc1", "fc2"]; rtol=rtol)
    if !isempty(omitted)
        throw(SingularSystemError(
            "test_encompassing: forecasts are collinear (redundant columns: $(join(omitted, ", ")))";
            cond=cond_est, collinear_vars=omitted,
        ))
    end
    XtX = X' * X
    beta = _singular_guard(
        () -> XtX \ (X' * y),
        XtX,
        "test_encompassing",
        "regression design matrix X'X is singular",
    )
    u = y .- X * beta
    V = _mz_vcov(X, u, lags, kernel)
    b1, b2 = beta[2], beta[3]
    se_b2 = sqrt(V[3, 3])
    tstat = b2 / se_b2
    pval = 2 * (1 - cdf(TDist(n - 3), abs(tstat)))
    ForecastEncompassingResult{T}(b1, b2, se_b2, T(tstat), T(pval), lags, kernel, n)
end

# --- Display -----------------------------------------------------------------

function Base.show(io::IO, r::DMTestResult{T}) where {T}
    dname = r.hln ? "t($(r.T_obs - 1))" : "N(0,1)"
    h1_str = r.alternative === :two_sided ? "Unequal predictive accuracy (E[d_t] ≠ 0)" :
             r.alternative === :greater   ? "Model 1 has larger loss (E[d_t] > 0)" :
                                            "Model 1 has smaller loss (E[d_t] < 0)"
    dir = r.alternative === :two_sided ? :abs :
          r.alternative === :greater   ? :greater : :less
    _hypothesis_test_table(io, "Diebold–Mariano Test";
        h0 = "Equal predictive accuracy (E[d_t] = 0)",
        h1 = h1_str,
        spec_rows = Pair{String,Any}[
            "Horizon h" => r.h,
            "Loss" => string(r.loss),
            "HLN correction" => _yesno(r.hln),
            "Alternative" => string(r.alternative),
            "Observations" => r.T_obs,
        ],
        statistic = r.statistic,
        stat_label = "DM statistic",
        dist_label = dname,
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Mean loss diff (d̄)" => _fmt(r.dbar),
            "Long-run var (V̂)" => _fmt(r.lrvar),
        ],
        reject_direction = dir,
    )
end

function Base.show(io::IO, r::ClarkWestResult{T}) where {T}
    h1_str = r.alternative === :greater ? "Unrestricted model improves MSPE (E[f̂_t] > 0)" :
             r.alternative === :less    ? "E[f̂_t] < 0" : "E[f̂_t] ≠ 0"
    dir = r.alternative === :two_sided ? :abs :
          r.alternative === :greater   ? :greater : :less
    _hypothesis_test_table(io, "Clark–West Test (nested models)";
        h0 = "No MSPE improvement (E[f̂_t] ≤ 0)",
        h1 = h1_str,
        spec_rows = Pair{String,Any}[
            "Horizon h" => r.h,
            "Alternative" => string(r.alternative),
            "Observations" => r.T_obs,
        ],
        statistic = r.statistic,
        stat_label = "CW statistic",
        dist_label = "N(0,1)",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Mean adj. diff (f̄)" => _fmt(r.fbar),
            "Long-run var (V̂)" => _fmt(r.lrvar),
        ],
        reject_direction = dir,
    )
end

function Base.show(io::IO, r::MincerZarnowitzResult{T}) where {T}
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(r)))
    _coef_table(io, "Mincer–Zarnowitz Efficiency Regression (actual = a + b·fc)",
                ["a (intercept)", "b (slope)"], T[r.a, r.b], r.se;
                dist=:z, level=lv)
    f_stars = _significance_stars(r.pvalue_f)
    f_cell = isempty(f_stars) ? _fmt(r.fstat) : string(_fmt(r.fstat), " ", f_stars)
    _hypothesis_test_table(io, "Mincer–Zarnowitz Joint Efficiency Test";
        h0 = "(a, b) = (0, 1) (unbiased and efficient forecast)",
        h1 = "(a, b) ≠ (0, 1) (biased or inefficient forecast)",
        spec_rows = Pair{String,Any}[
            "HAC lags" => r.lags,
            "Kernel" => string(r.kernel),
            "Observations" => r.T_obs,
        ],
        statistic = r.wald,
        stat_label = "Wald χ²(2)",
        dist_label = "χ²(2)",
        pvalue = r.pvalue_wald,
        extra_rows = Pair{String,Any}[
            "F(2, $(r.T_obs - 2))" => f_cell,
            "F P-value" => _format_pvalue(r.pvalue_f),
        ],
        reject_direction = :greater,
    )
end

function Base.show(io::IO, r::ForecastEncompassingResult{T}) where {T}
    _hypothesis_test_table(io, "Forecast Encompassing Test";
        h0 = "fc1 encompasses fc2 (b₂ = 0)",
        h1 = "fc2 contains incremental information (b₂ ≠ 0)",
        spec_rows = Pair{String,Any}[
            "HAC lags" => r.lags,
            "Kernel" => string(r.kernel),
            "Observations" => r.T_obs,
        ],
        statistic = r.tstat,
        stat_label = "t statistic (b₂ = 0)",
        dist_label = "t($(r.T_obs - 3))",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "b₁ (fc1 weight)" => _fmt(r.b1),
            "b₂ (fc2 weight)" => _fmt(r.b2),
            "Std.Err. (b₂)" => _fmt(r.se_b2),
        ],
        reject_direction = :abs,
    )
end

for TT in (:DMTestResult, :ClarkWestResult, :MincerZarnowitzResult, :ForecastEncompassingResult)
    @eval Base.show(io::IO, ::MIME"text/plain", r::$TT) = show(io, r)
    @eval report(r::$TT) = show(stdout, r)
    @eval report(io::IO, r::$TT) = show(io, r)
end

# StatsAPI interface
StatsAPI.pvalue(r::DMTestResult) = r.pvalue
StatsAPI.pvalue(r::ClarkWestResult) = r.pvalue
StatsAPI.pvalue(r::MincerZarnowitzResult) = r.pvalue_wald
StatsAPI.pvalue(r::ForecastEncompassingResult) = r.pvalue
