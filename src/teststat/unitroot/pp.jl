# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Phillips-Perron unit root test.
"""


"""
    test_pp(y; trend=:constant, bandwidth=:auto, cv_method=:cheung_lai) -> PPResult

Phillips-Perron test for unit root with non-parametric correction.

Tests H₀: y has a unit root against H₁: y is stationary.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:none`, `:constant`, or `:trend`)
- `bandwidth::Union{Int,Symbol}=:auto`: Newey-West bandwidth, or `:auto` for automatic selection
- `cv_method::Symbol=:cheung_lai`: Critical-value and p-value surface:
  - `:cheung_lai` (default): MacKinnon (1996) asymptotic quantiles with Cheung and Lai (1995) finite-sample `1/T` adjustment (`lags = 0`), aligned so `stat < cv[α] ⟺ pvalue < α`.
  - `:mackinnon2010`: MacKinnon (2010) finite-sample response-surface critical values (`β_∞ + β_1/T + β_2/T² + β_3/T³`, Tables 2–3, `N = 1`) with asymptotic MacKinnon (1994, 1996) p-values.

# Returns
`PPResult` containing test statistic (Zt), p-value, critical values, etc.

# Examples
```julia
y = cumsum(randn(200))  # Random walk
result = test_pp(y)
result.pvalue > 0.05  # Should fail to reject H₀
```

# References
- Cheung, Y.-W., and Lai, K. S. (1995). "Lag Order and Critical Values of the
  Augmented Dickey-Fuller Test." *Journal of Business & Economic Statistics* 13 (3): 277–280.
- MacKinnon, J. G. (1994). "Approximate Asymptotic Distribution Functions for Unit-Root
  and Cointegration Tests." *Journal of Business & Economic Statistics* 12 (2): 167–176.
- MacKinnon, J. G. (1996). "Numerical Distribution Functions for Unit Root and
  Cointegration Tests." *Journal of Applied Econometrics* 11 (6): 601–618.
- MacKinnon, J. G. (2010). "Critical Values for Cointegration Tests."
  Queen's Economics Department Working Paper No. 1227.
- Phillips, P. C., and Perron, P. (1988). "Testing for a Unit Root in Time
  Series Regression." *Biometrika* 75 (2): 335–346.
"""
function test_pp(y::AbstractVector{T};
                 trend::Symbol=:constant,
                 bandwidth::Union{Int,Symbol}=:auto,
                 cv_method::Symbol=:cheung_lai) where {T<:AbstractFloat}

    trend ∈ (:none, :constant, :trend) ||
        throw(ArgumentError("trend must be :none, :constant, or :trend; got :$trend"))
    validate_option(cv_method, "cv_method", (:cheung_lai, :mackinnon2010))
    regression = trend

    n = length(y)
    n < 20 && throw(ArgumentError("Time series too short (n=$n), need at least 20 observations"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "pp_test")
    sy = maximum(abs, y)
    yw = (sy > zero(T) && isfinite(sy)) ? (y ./ sy) : y

    # Build regression: y_t = α + β*t + ρ*y_{t-1} + u_t
    y_lag = yw[1:end-1]
    y_curr = yw[2:end]
    nobs = n - 1

    if regression == :none
        X = reshape(y_lag, :, 1)
    elseif regression == :constant
        X = hcat(ones(T, nobs), y_lag)
    else  # :trend
        t = T.(1:nobs)
        X = hcat(ones(T, nobs), t, y_lag)
    end

    # OLS via QR (same conditioning hazard as adf_test; #584): normal equations
    # square cond(X) and a pinv fallback would silently corrupt the statistic.
    B, XtX_inv = _guarded_qr_ols(X, y_curr, "pp_test")
    resid = y_curr - X * B

    # Standard error under homoskedasticity
    sigma2 = sum(resid.^2) / (nobs - size(X, 2))
    se = sqrt.(sigma2 * diag(XtX_inv))

    # Coefficient on y_{t-1}
    rho_idx = regression == :none ? 1 : (regression == :constant ? 2 : 3)
    rho = B[rho_idx]
    rho_se = se[rho_idx]

    # t-statistic (uncorrected)
    t_rho = (rho - 1) / rho_se

    # Bandwidth for long-run variance
    bw = if bandwidth isa Symbol
        bandwidth === :auto ||
            throw(ArgumentError("bandwidth must be :auto or a non-negative integer; got :$bandwidth"))
        _nw_bandwidth(resid)
    else
        (0 <= bandwidth < nobs) ||
            throw(ArgumentError("bandwidth must satisfy 0 <= bandwidth < nobs; got $bandwidth"))
        Int(bandwidth)
    end

    # Long-run variance and short-run variance
    gamma0 = var(resid; corrected=false)
    lambda2 = _long_run_variance(resid, bw)

    # Phillips-Perron Z_t (Phillips 1987 / Hamilton 17.6.8):
    #   Z_t = √(γ₀/λ²)·t_ρ − (λ²−γ₀)·T·se(ρ̂) / (2·λ·s)
    # With se(ρ̂) = s·√[(X'X)⁻¹]_ρρ = s/√S̃ the correction is
    # (λ²−γ₀)·T / (2·λ·√S̃), where S̃ = 1/(X'X)⁻¹_ρρ is the residualized
    # Σ ỹ²_{t−1} — scale-invariant AND O(1) in T (#576: an earlier revision
    # omitted the factor T, making the correction vanish asymptotically; the
    # pre-#576 form divided by se_ρ·√T and carried the units of y).
    Sll_eff = one(T) / max(XtX_inv[rho_idx, rho_idx], floatmin(T))
    stat = sqrt(gamma0 / lambda2) * t_rho -
           (lambda2 - gamma0) * nobs / (2 * sqrt(lambda2) * sqrt(Sll_eff))

    # Critical values (same as ADF with 0 lags)
    cv = adf_critical_values(regression, nobs, 0, T; cv_method=cv_method)
    pval = adf_pvalue(stat, regression, nobs, 0; cv_method=cv_method)

    PPResult(stat, pval, regression, cv, bw, nobs)
end

test_pp(y::AbstractVector; kwargs...) = test_pp(Float64.(y); kwargs...)
