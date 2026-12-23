# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pesaran (2007) CIPS (Cross-sectionally Augmented IPS) panel unit root test.

Augments individual ADF regressions with cross-section averages to account
for cross-sectional dependence.

References:
- Pesaran, M. H. (2007). A simple panel unit root test in the presence of
  cross-section dependence. Journal of Applied Econometrics, 22(2), 265-312.
"""

# =============================================================================
# Pesaran CIPS Test
# =============================================================================

"""
    test_pesaran_cips(X::AbstractMatrix{T}; lags=:auto, trend=:constant) -> PesaranCIPSResult{T}

Pesaran (2007) CIPS panel unit root test.

Augments individual ADF regressions with cross-sectional averages to
account for cross-sectional dependence.

# Arguments
- `X`: Panel data matrix (T x N), time in rows, units in columns

# Keyword Arguments
- `var::Union{Int,Symbol,String}=1`: Variable selector when called on a [`PanelData`](@ref)
- `lags::Union{Int,Symbol}=:auto`: Number of augmenting lags (`:auto` selects via `floor(T^(1/3))`)
- `trend::Symbol=:constant`: Deterministic terms (`:none`, `:constant`, `:trend`)

# Returns
`PesaranCIPSResult{T}` with CIPS statistic, individual CADF statistics,
critical values, and p-value.

# Examples
```julia
X = randn(50, 20)
result = test_pesaran_cips(X; lags=1)
result.pvalue  # p-value for panel unit root test
```

# References
- Pesaran, M. H. (2007). Journal of Applied Econometrics, 22(2), 265-312.
"""
function test_pesaran_cips(X::AbstractMatrix{T};
                           lags::Union{Int,Symbol}=:auto,
                           trend::Symbol=:constant) where {T<:AbstractFloat}
    T_obs, N = size(X)

    # Validate inputs
    T_obs < 20 && throw(ArgumentError(
        "Time dimension T=$T_obs too small; need at least 20 observations"))
    N < 2 && throw(ArgumentError(
        "Pesaran CIPS requires at least N=2 units, got N=$N"))
    any(!isfinite, X) && throw(ArgumentError(
        "Pesaran CIPS test does not allow NaN or Inf values"))
    trend in (:none, :constant, :trend) || throw(ArgumentError(
        "trend must be :none, :constant, or :trend, got :$trend"))
    deterministic = trend

    # Determine lag length
    p = if lags === :auto
        max(1, floor(Int, T_obs^(1/3)))
    elseif lags isa Int
        lags >= 0 || throw(ArgumentError("lags must be >= 0, got $lags"))
        lags
    else
        throw(ArgumentError("lags must be :auto or a non-negative Int, got $lags"))
    end

    # Guard CADF residual degrees of freedom: n_eff = (T_obs - 1) - p must exceed k
    n_det = deterministic == :constant ? 1 : (deterministic == :trend ? 2 : 0)
    n_eff_check = (T_obs - 1) - p
    k_reg_check = n_det + 3 + 2 * p
    n_eff_check <= k_reg_check && throw(ArgumentError(
        "Insufficient observations for Pesaran CIPS CADF regression: effective sample " *
        "n_eff=$n_eff_check must exceed regressor count k=$k_reg_check " *
        "(T=$T_obs, lags=$p, trend=:$deterministic)."))

    # Cross-sectional averages
    y_bar = vec(mean(X, dims=2))            # T_obs vector
    dy_bar = diff(y_bar)                     # T_obs-1 vector

    # Lagged cross-sectional average
    y_bar_lag = y_bar[1:end-1]               # T_obs-1 vector

    # Compute individual CADF t-statistics
    individual_cadf = Vector{T}(undef, N)

    for i in 1:N
        yi = X[:, i]
        dyi = diff(yi)

        # Effective sample after lags
        start = p + 1
        n_eff = length(dyi) - p

        # Dependent variable: Delta y_{i,t}
        Y = dyi[start:end]

        # Build regressor matrix for CADF regression:
        #   Delta y_{i,t} = [a_i] + b_i * y_{i,t-1} + c_i * ybar_{t-1} + d_i * Delta ybar_t
        #                   + [lag terms] + epsilon_{i,t}
        yi_lag = yi[start:(end-1)]  # y_{i,t-1}, length = T_obs - 1 - p = n_eff

        # Cross-section average regressors
        yb_lag = y_bar_lag[start:end]   # ybar_{t-1}, length = n_eff
        dyb    = dy_bar[start:end]      # Delta ybar_t, length = n_eff

        # Start building regressor list
        regressors = Matrix{T}(undef, n_eff, 0)

        # Deterministic terms
        if deterministic == :constant
            regressors = hcat(regressors, ones(T, n_eff))
        elseif deterministic == :trend
            regressors = hcat(regressors, ones(T, n_eff), T.(1:n_eff))
        end

        # Key regressors: y_{i,t-1}, ybar_{t-1}, Delta ybar_t
        regressors = hcat(regressors, yi_lag, yb_lag, dyb)

        # Index of b_i coefficient (on y_{i,t-1})
        bi_idx = size(regressors, 2) - 2  # third from last

        # Lagged differences of y_i and ybar
        for lag in 1:p
            if start - lag >= 1 && start - lag + n_eff - 1 <= length(dyi)
                dy_lag_col = dyi[(start-lag):(start-lag+n_eff-1)]
                regressors = hcat(regressors, dy_lag_col)
            end
            if start - lag >= 1 && start - lag + n_eff - 1 <= length(dy_bar)
                dyb_lag_col = dy_bar[(start-lag):(start-lag+n_eff-1)]
                regressors = hcat(regressors, dyb_lag_col)
            end
        end

        # OLS regression
        Xreg = regressors
        k = size(Xreg, 2)

        XtX = Xreg'Xreg
        XtX_inv = robust_inv(XtX)
        beta = XtX_inv * (Xreg'Y)
        resid = Y - Xreg * beta

        sigma2 = sum(resid .^ 2) / (n_eff - k)
        se = sqrt.(max.(sigma2 .* diag(XtX_inv), T(1e-20)))

        # t-statistic on b_i
        individual_cadf[i] = beta[bi_idx] / se[bi_idx]
    end

    # Asymmetric deterministic-specific truncation bounds [-K1, K2] (Pesaran 2007, eq. 51)
    k1, k2 = deterministic == :none ? (T(6.12), T(4.16)) :
             deterministic == :constant ? (T(6.19), T(2.61)) :
             (T(6.42), T(1.70))
    cadf_truncated = clamp.(individual_cadf, -k1, k2)

    # CIPS = mean of truncated CADF statistics
    cips = mean(cadf_truncated)

    # Critical values and p-value via bilinear (N, T) interpolation + probit tail fit
    cv, pval = _pesaran_cips_critical_values_and_pvalue(cips, N, T_obs, deterministic, T)

    PesaranCIPSResult{T}(
        cips,
        pval,
        individual_cadf,
        cv,
        p,
        deterministic,
        T_obs,
        N
    )
end

# Float64 fallback
test_pesaran_cips(X::AbstractMatrix; kwargs...) = test_pesaran_cips(Float64.(X); kwargs...)

# PanelData dispatch
function test_pesaran_cips(pd::PanelData; var=nothing, kwargs...)
    X = _panel_to_matrix(pd; var=var)
    test_pesaran_cips(X; kwargs...)
end

# =============================================================================
# Critical value lookup and p-value interpolation
# =============================================================================

"""Return bracketing grid nodes `(v_lo, v_hi, w)` with `w ∈ [0, 1]` for linear interpolation,
clamped at table boundaries."""
function _interp_bracket(x::Int, vals::Vector{Int})
    x <= vals[1] && return (vals[1], vals[1], 0.0)
    x >= vals[end] && return (vals[end], vals[end], 0.0)
    idx = searchsortedfirst(vals, x)
    vals[idx] == x && return (x, x, 0.0)
    v_lo = vals[idx - 1]
    v_hi = vals[idx]
    return (v_lo, v_hi, (x - v_lo) / (v_hi - v_lo))
end

"""Bilinearly interpolate `(N, T)` critical values in `PESARAN_CIPS_CV` and compute a
smooth probit-interpolated left-tailed p-value."""
function _pesaran_cips_critical_values_and_pvalue(cips::T, N::Int, T_obs::Int,
                                                   deterministic::Symbol,
                                                   ::Type{T}) where {T<:AbstractFloat}
    table = PESARAN_CIPS_CV[deterministic]

    # Available N and T values in table
    N_vals = [10, 20, 30, 50, 100]
    T_vals = [20, 30, 50, 70, 100]

    # Bilinear interpolation across (N, T)
    N0, N1, wN = _interp_bracket(N, N_vals)
    T0, T1, wT = _interp_bracket(T_obs, T_vals)
    wNt = T(wN)
    wTt = T(wT)

    cv = Dict{Int,T}()
    for lvl in (1, 5, 10)
        c00 = T(table[(N0, T0)][lvl])
        c10 = T(table[(N1, T0)][lvl])
        c01 = T(table[(N0, T1)][lvl])
        c11 = T(table[(N1, T1)][lvl])
        cv[lvl] = (one(T) - wNt) * ((one(T) - wTt) * c00 + wTt * c01) +
                  wNt            * ((one(T) - wTt) * c10 + wTt * c11)
    end

    # Smooth probit interpolation anchored exactly at (cv[1], 0.01), (cv[5], 0.05), (cv[10], 0.10)
    z1  = T(quantile(Normal(), 0.01))
    z5  = T(quantile(Normal(), 0.05))
    z10 = T(quantile(Normal(), 0.10))
    slope_15  = (z5 - z1) / max(cv[5] - cv[1], T(1e-6))
    slope_510 = (z10 - z5) / max(cv[10] - cv[5], T(1e-6))

    z_val = if cips <= cv[5]
        z1 + slope_15 * (cips - cv[1])
    else
        z5 + slope_510 * (cips - cv[5])
    end
    pval = T(cdf(Normal(), z_val))

    cv, pval
end

"""Find nearest value in sorted array."""
function _nearest_val(x::Int, vals::Vector{Int})
    best = vals[1]
    best_dist = abs(x - best)
    for v in vals[2:end]
        d = abs(x - v)
        if d < best_dist
            best = v
            best_dist = d
        end
    end
    best
end

# =============================================================================
# Show method
# =============================================================================

function Base.show(io::IO, r::PesaranCIPSResult{T}) where {T}
    spec_data = Any[
        "H0"          "All units have unit roots (panel non-stationary)";
        "H1"          "Some units are stationary";
        "Deterministic" _regression_name(r.deterministic);
        "Lags"         r.lags;
        "Units (N)"    r.n_units;
        "Time (T)"     r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "Pesaran (2007) CIPS Panel Unit Root Test",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    stars = _significance_stars(r.pvalue)
    cips_s = _fmt(r.cips_statistic; digits=4)
    results_data = Any[
        "CIPS statistic" (isempty(stars) ? cips_s : string(cips_s, " ", stars));
        "P-value" _format_pvalue(r.pvalue)
    ]
    _pretty_table(io, results_data;
        title = "Results",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )

    cv_data = Matrix{Any}(undef, 1, 3)
    cv_data[1, :] = [_fmt(r.critical_values[1]; digits=4),
                     _fmt(r.critical_values[5]; digits=4),
                     _fmt(r.critical_values[10]; digits=4)]
    _pretty_table(io, cv_data;
        title = "Critical Values",
        column_labels = ["1%", "5%", "10%"],
        alignment = :r,
    )

    reject = r.cips_statistic < r.critical_values[5]
    conclusion = reject ?
        "Reject H0 at 5% level: evidence that some units are stationary" :
        "Fail to reject H0: panel appears non-stationary"
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end
