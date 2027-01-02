# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Augmented Dickey-Fuller (ADF) unit root test.
"""

"""
    test_adf(y; lags=:aic, max_lags=nothing, trend=:constant, cv_method=:cheung_lai) -> ADFResult

Augmented Dickey-Fuller test for unit root.

Tests H₀: y has a unit root (non-stationary) against H₁: y is stationary.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `lags::Union{Int,Symbol}=:aic`: Number of augmenting lags, or `:aic`/`:bic`/`:hqic` for automatic selection
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for automatic selection (default `floor(12*(T/100)^0.25)`)
- `trend::Symbol=:constant`: Deterministic terms — `:none`, `:constant`, or `:trend`
- `cv_method::Symbol=:cheung_lai`: Critical-value and p-value surface:
  - `:cheung_lai` (default): MacKinnon (1996) asymptotic quantiles with Cheung and Lai (1995) finite-sample `(1/T, p/T)` lag adjustments, aligned so `stat < cv[α] ⟺ pvalue < α` at every `(nobs, lags, trend, α)`.
  - `:mackinnon2010`: MacKinnon (2010) finite-sample response-surface critical values (`β_∞ + β_1/T + β_2/T² + β_3/T³`, Tables 2–3, `N = 1`, no lag adjustment) with asymptotic MacKinnon (1994, 1996) p-values.

# Returns
`ADFResult` containing test statistic, p-value, critical values, etc.

# Examples
```julia
y = cumsum(randn(200))  # Random walk (has unit root)
result = test_adf(y)
result.pvalue > 0.05  # Should fail to reject H₀
```

# References
- Cheung, Y.-W., and Lai, K. S. (1995). "Lag Order and Critical Values of the
  Augmented Dickey-Fuller Test." *Journal of Business & Economic Statistics* 13 (3): 277–280.
- Dickey, D. A., and Fuller, W. A. (1979). "Distribution of the Estimators for
  Autoregressive Time Series with a Unit Root." *Journal of the American Statistical Association*
  74 (366): 427–431.
- MacKinnon, J. G. (1994). "Approximate Asymptotic Distribution Functions for Unit-Root
  and Cointegration Tests." *Journal of Business & Economic Statistics* 12 (2): 167–176.
- MacKinnon, J. G. (1996). "Numerical Distribution Functions for Unit Root and
  Cointegration Tests." *Journal of Applied Econometrics* 11 (6): 601–618.
- MacKinnon, J. G. (2010). "Critical Values for Cointegration Tests."
  Queen's Economics Department Working Paper No. 1227.
"""
function test_adf(y::AbstractVector{T};
                  lags::Union{Int,Symbol}=:aic,
                  max_lags::Union{Int,Nothing}=nothing,
                  trend::Symbol=:constant,
                  cv_method::Symbol=:cheung_lai) where {T<:AbstractFloat}

    trend ∈ (:none, :constant, :trend) ||
        throw(ArgumentError("trend must be :none, :constant, or :trend; got :$trend"))
    validate_option(cv_method, "cv_method", (:cheung_lai, :mackinnon2010))
    regression = trend

    n = length(y)
    n < 20 && throw(ArgumentError("Time series too short (n=$n), need at least 20 observations"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "adf_test")

    # Determine maximum lags for selection
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end
    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags

    # Select lag length
    p = if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic) ||
            throw(ArgumentError("lags must be a non-negative integer or :aic/:bic/:hqic; got :$lags"))
        adf_select_lags(y, max_p, regression, lags)
    else
        (0 <= lags < n - 5) ||
            throw(ArgumentError("lags must satisfy 0 <= lags < n - 5; got $lags"))
        lags
    end

    # Compute first differences
    dy = diff(y)

    # Build regression matrix
    X = _build_adf_matrix(y, dy, p, regression)
    Y = dy[(p+1):end]
    nobs = length(Y)

    # OLS via QR (#584): forming X'X squares the condition number, and on
    # large-scale trending levels robust_inv's pinv fallback truncates a
    # genuine singular direction — a pure rescaling of y flipped the ADF stat
    # from −2.47 to +0.51. QR solves the least-squares problem at cond(X),
    # and R⁻¹R⁻ᵀ gives (X'X)⁻¹ for the standard errors without the squared
    # conditioning; rank-deficient/singular designs throw SingularSystemError.
    B, XtX_inv = _guarded_qr_ols(X, Y, "adf_test")
    resid = Y - X * B

    # Compute standard error of γ coefficient
    sigma2 = sum(resid.^2) / (nobs - size(X, 2))
    se = sqrt.(sigma2 * diag(XtX_inv))

    # γ is the coefficient on y_{t-1}
    gamma_idx = regression == :none ? 1 : (regression == :constant ? 2 : 3)
    gamma = B[gamma_idx]
    gamma_se = se[gamma_idx]

    # ADF test statistic
    stat = gamma / gamma_se

    # Critical values and p-value
    cv = adf_critical_values(regression, nobs, p, T; cv_method=cv_method)
    pval = adf_pvalue(stat, regression, nobs, p; cv_method=cv_method)

    ADFResult(stat, pval, p, regression, cv, nobs)
end

# Float64 fallback
test_adf(y::AbstractVector; kwargs...) = test_adf(Float64.(y); kwargs...)
