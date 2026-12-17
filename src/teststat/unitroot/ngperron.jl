# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Ng-Perron unit root tests with GLS detrending (MZα, MZt, MSB, MPT).
"""


"""
    test_ng_perron(y; trend=:constant, lags=:maic, max_lags=nothing, criterion=nothing) -> NgPerronResult

Ng-Perron unit root tests with GLS detrending (MZα, MZt, MSB, MPT).

Tests H₀: y has a unit root against H₁: y is stationary.
Computes the autoregressive spectral density at frequency zero `s²_AR = σ̂²_k / (1 - Σ b̂_j)²`
from the GLS-ADF regression `Δỹ_t = b_0 ỹ_{t-1} + Σ_{j=1}^k b_j Δỹ_{t-j} + e_t` at the
MAIC-selected (or user-supplied) lag order `k` (Ng & Perron 2001, eqs. 6 & 9).

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:constant` or `:trend`)
- `lags::Union{Int,Symbol}=:maic`: Fixed integer lag order `k >= 0`, or automatic selection
  criterion (`:maic`, `:aic`, `:bic`, `:hqic`; default `:maic`)
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lag order for IC selection
  (default `floor(12 * (n/100)^0.25)`)
- `criterion::Union{Nothing,Symbol}=nothing`: Optional alias overriding the automatic
  selection criterion (`:maic`, `:aic`, `:bic`, `:hqic`) when `lags` is a `Symbol`

# Returns
`NgPerronResult` containing MZα, MZt, MSB, MPT statistics and critical values.

# Examples
```julia
y = cumsum(randn(100))
result = test_ng_perron(y)
# Check if MZt rejects at 5%
result.MZt < result.critical_values[:MZt][5]
```

# References
- Ng, S., & Perron, P. (2001). Lag length selection and the construction of
  unit root tests with good size and power. Econometrica, 69(6), 1519-1554.
"""
function test_ng_perron(y::AbstractVector{T};
                        trend::Symbol=:constant,
                        lags::Union{Int,Symbol}=:maic,
                        max_lags::Union{Int,Nothing}=nothing,
                        criterion::Union{Nothing,Symbol}=nothing) where {T<:AbstractFloat}

    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend

    n = length(y)
    n < 20 && throw(ArgumentError("Time series too short (n=$n), need at least 20 observations"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "ng_perron_test")

    if !isnothing(criterion)
        criterion ∈ (:aic, :bic, :hqic, :maic) ||
            throw(ArgumentError("criterion must be :maic, :aic, :bic, or :hqic; got :$criterion"))
    end
    lags_spec = (lags isa Symbol && !isnothing(criterion)) ? criterion : lags
    if lags_spec isa Symbol
        lags_spec ∈ (:aic, :bic, :hqic, :maic) ||
            throw(ArgumentError("lags must be a non-negative integer or :maic/:aic/:bic/:hqic; got :$lags_spec"))
    else
        (0 <= lags_spec <= n - 6) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n - 6; got $lags_spec"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    # GLS detrending parameter
    c_bar = regression == :constant ? T(-7.0) : T(-13.5)
    alpha = 1 + c_bar / n

    # Construct quasi-differenced data
    y_qd = copy(y)
    y_qd[2:end] = y[2:end] - alpha * y[1:end-1]

    # Deterministic regressors: ORIGINAL (for detrending) and quasi-differenced (for GLS)
    if regression == :constant
        Z_orig = ones(T, n)
        z_qd = ones(T, n)
        z_qd[2:end] .= 1 - alpha
        Z_qd = reshape(z_qd, :, 1)
        Z_orig_mat = reshape(Z_orig, :, 1)
    else  # :trend
        Z_orig = hcat(ones(T, n), T.(1:n))
        z1 = ones(T, n)
        z1[2:end] .= 1 - alpha
        z2 = T.(1:n)
        z2[2:end] = z2[2:end] - alpha * z2[1:end-1]
        Z_qd = hcat(z1, z2)
        Z_orig_mat = Z_orig
    end

    # GLS detrending: coefficients from QD regression, applied to original Z
    delta = Z_qd \ y_qd
    y_d = y - Z_orig_mat * delta

    # Select lag order k (Perron & Qu 2007 OLS-detrended MAIC default) and compute s²_AR
    # from the GLS-ADF regression including lagged level ỹ_{t-1}
    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags
    y_ols = y - Z_orig_mat * (Z_orig_mat \ y)
    k = lags_spec isa Int ? lags_spec :
        _gls_adf_select_lags(y_d, max_p, lags_spec; caller="ng_perron_test", y_ols=y_ols)
    s2_ar = _ar_spectral_lrv(y_d, k)

    # Components for statistics
    sum_yd2 = sum(y_d[1:end-1].^2) / n^2
    T_term = y_d[end]^2 / n

    # MZα statistic
    MZa = (T_term - s2_ar) / (2 * sum_yd2)

    # MSB statistic
    MSB = sqrt(sum_yd2 / s2_ar)

    # MZt statistic
    MZt = MZa * MSB

    # MPT statistic (Ng & Perron 2001, eq. 7)
    if regression == :constant
        MPT = (c_bar^2 * sum_yd2 - c_bar * T_term) / s2_ar
    else
        MPT = (c_bar^2 * sum_yd2 + (1 - c_bar) * T_term) / s2_ar
    end

    # Critical values
    cv = Dict{Symbol,Dict{Int,T}}(
        stat => Dict{Int,T}(k => T(v) for (k, v) in vals)
        for (stat, vals) in NGPERRON_CRITICAL_VALUES[regression]
    )

    NgPerronResult(MZa, MZt, MSB, MPT, regression, cv, n)
end

test_ng_perron(y::AbstractVector; kwargs...) = test_ng_perron(Float64.(y); kwargs...)
