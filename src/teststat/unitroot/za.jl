# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Zivot-Andrews unit root test with endogenous structural break.
"""


"""
    test_za(y; trend=:both, trim=0.15, lags=:aic, max_lags=nothing, outlier=:io, dates=nothing) -> ZAResult

Zivot-Andrews test for unit root with endogenous structural break.

Tests H₀: y has a unit root without break against H₁: y is stationary with break.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:both`: Type of break — `:constant` (intercept), `:trend` (slope), or `:both`
- `trim::Real=0.15`: Trimming fraction for break search
- `lags::Union{Int,Symbol}=:aic`: Number of augmenting lags, or `:aic`/`:bic`/`:hqic` for automatic selection
- `max_lags::Union{Int,Nothing}=nothing`: Maximum lags for selection
- `outlier::Symbol=:io`: Outlier model — `:io` (innovational outlier) or `:ao` (additive outlier)
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
`ZAResult` containing minimum t-statistic, break point, p-value, etc.

# Examples
```julia
# Series with structural break
y = vcat(randn(100), randn(100) .+ 2)
result = test_za(y; trend=:constant)

# Additive outlier model
result_ao = test_za(y; trend=:constant, outlier=:ao)
```

# References
- Zivot, E., & Andrews, D. W. K. (1992). Further evidence on the great crash,
  the oil-price shock, and the unit-root hypothesis. JBES, 10(3), 251-270.
"""
function test_za(y::AbstractVector{T};
                 trend::Symbol=:both,
                 trim::Real=0.15,
                 lags::Union{Int,Symbol}=:aic,
                 max_lags::Union{Int,Nothing}=nothing,
                 outlier::Symbol=:io,
                 dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}

    trend ∈ (:constant, :trend, :both) ||
        throw(ArgumentError("trend must be :constant, :trend, or :both; got :$trend"))
    regression = trend
    outlier ∈ (:io, :ao) ||
        throw(ArgumentError("outlier must be :io or :ao"))
    0 < trim < 0.5 || throw(ArgumentError("trim must be between 0 and 0.5"))

    n = length(y)
    n < 50 && throw(ArgumentError("Time series too short for ZA test (n=$n), need at least 50"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "za_test")

    if lags isa Symbol
        lags ∈ (:aic, :bic, :hqic) ||
            throw(ArgumentError("lags must be a non-negative integer or :aic/:bic/:hqic; got :$lags"))
    else
        (0 <= lags <= n - 15) ||
            throw(ArgumentError("lags must satisfy 0 <= lags <= n - 15; got $lags"))
    end
    if !isnothing(max_lags)
        max_lags >= 0 || throw(ArgumentError("max_lags must be non-negative; got $max_lags"))
    end

    # Maximum lags
    max_p = isnothing(max_lags) ? floor(Int, 12 * (n / 100)^0.25) : max_lags
    max_p = min(max_p, max(0, n - 15))

    # Trimming bounds
    start_idx = max(2, ceil(Int, trim * n))
    end_idx = min(n - 1, floor(Int, (1 - trim) * n))

    # First differences
    dy = diff(y)

    min_stat = T(Inf)
    best_break = start_idx
    best_lags = 0

    for tb in start_idx:end_idx
        if outlier == :io
            stat, p_used = _za_io_at_break(y, dy, tb, n, max_p, lags, regression, T)
        else
            stat, p_used = _za_ao_at_break(y, dy, tb, n, max_p, lags, regression, T)
        end

        if stat < min_stat
            min_stat = stat
            best_break = tb
            best_lags = p_used
        end
    end

    isinf(min_stat) && throw(SingularSystemError(
        "za_test: all candidate break/lag regressions produced singular design matrices";
        cond=Inf))

    # Critical values and p-value
    cv = Dict{Int,T}(k => T(v) for (k, v) in ZA_CRITICAL_VALUES[regression])
    pval = za_pvalue(min_stat, regression)
    break_frac = T(best_break) / n

    ZAResult{T}(min_stat, pval, best_break, break_frac, regression, cv, best_lags, n - 1 - best_lags,
                dates === nothing ? nothing : copy(dates))
end

"""
IO (innovational outlier) model for a single break candidate.

Regression: Δy_t = μ + β·t + θ·DU_t(tb) [+ δ·DT_t(tb)] + γ·y_{t-1} + Σδ_j·Δy_{t-j} + e_t
where DU_t = 1{t >= tb} and DT_t = max(0, t - tb + 1).

Returns (t_stat_on_gamma, lags_used).
"""
function _za_io_build_X(y::AbstractVector{T}, dy::AbstractVector{T}, tb::Int, n::Int,
                        p::Int, p_start::Int, regression::Symbol) where {T}
    nobs = n - 1 - p_start
    idx = (p_start+1):(n-1)
    ones_col = ones(T, nobs)
    trend = T.(1:nobs)
    y_lag = y[idx]
    DU = T.(idx .>= tb)
    DT = T.(max.(0, idx .- tb .+ 1))

    X_base = if regression == :constant
        hcat(ones_col, trend, DU, y_lag)
    elseif regression == :trend
        hcat(ones_col, trend, DT, y_lag)
    else  # :both
        hcat(ones_col, trend, DU, DT, y_lag)
    end

    if p > 0
        dy_lags = Matrix{T}(undef, nobs, p)
        for j in 1:p
            dy_lags[:, j] = dy[(p_start+1-j):(n-1-j)]
        end
        return hcat(X_base, dy_lags)
    else
        return X_base
    end
end

function _za_io_at_break(y::AbstractVector{T}, dy::AbstractVector{T}, tb::Int, n::Int,
                          max_p::Int, lags_spec::Union{Int,Symbol}, regression::Symbol, ::Type{T}) where {T}
    gamma_idx = regression == :both ? 5 : 4

    best_p = if lags_spec isa Int
        lags_spec
    else
        max_p_eff = min(max_p, max(0, tb - 3))
        nobs_ic = n - 1 - max_p_eff
        nobs_ic < 10 && return (T(Inf), 0)
        Y_ic = dy[(max_p_eff+1):end]
        best_ic = T(Inf)
        sel_p = -1
        for p in 0:max_p_eff
            X_ic = _za_io_build_X(y, dy, tb, n, p, max_p_eff, regression)
            k_params = size(X_ic, 2)
            nobs_ic <= k_params && continue
            F = qr(X_ic)
            r_diag = abs.(diag(F.R))
            (isempty(r_diag) || minimum(r_diag) <= eps(T) * maximum(r_diag) * max(nobs_ic, k_params)) && continue
            B = F \ Y_ic
            resid_vec = Y_ic .- X_ic * B
            ssr = dot(resid_vec, resid_vec)
            ssr > zero(T) || continue
            log_ssr = log(ssr / T(nobs_ic))
            ic = if lags_spec === :aic
                log_ssr + T(2) * T(k_params) / T(nobs_ic)
            elseif lags_spec === :bic
                log_ssr + log(T(nobs_ic)) * T(k_params) / T(nobs_ic)
            else  # :hqic
                log_ssr + T(2) * log(log(T(nobs_ic))) * T(k_params) / T(nobs_ic)
            end
            if ic < best_ic
                best_ic = ic
                sel_p = p
            end
        end
        sel_p < 0 && return (T(Inf), 0)
        sel_p
    end

    nobs = n - 1 - best_p
    nobs < 10 && return (T(Inf), best_p)
    Y = dy[(best_p+1):end]
    X = _za_io_build_X(y, dy, tb, n, best_p, best_p, regression)
    nobs <= size(X, 2) && return (T(Inf), best_p)
    F = qr(X)
    R = UpperTriangular(F.R)
    r_diag = abs.(diag(R))
    (isempty(r_diag) || minimum(r_diag) <= T(1e-10) * maximum(r_diag)) && return (T(Inf), best_p)
    B = F \ Y
    resid_vec = Y .- X * B
    sigma2 = dot(resid_vec, resid_vec) / T(nobs - size(X, 2))
    R_inv = try
        inv(R)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return (T(Inf), best_p)
    end
    se_gamma = sqrt(max(sigma2 * sum(abs2, @view(R_inv[gamma_idx, :])), zero(T)))
    stat = se_gamma > zero(T) ? B[gamma_idx] / se_gamma : T(Inf)
    return (stat, best_p)
end

"""
AO (additive outlier) model for a single break candidate.

Step 1: Detrend y via OLS on deterministics with break dummies → residuals e.
Step 2: ADF regression on e with pulse dummy D(TB)_t = 1{t == tb} and its lags
(omitted for `:trend` continuous-break Model B per Vogelsang & Perron 1998).

Returns (t_stat_on_e_lag, lags_used).
"""
function _za_ao_build_X(e::AbstractVector{T}, de::AbstractVector{T}, pulse::AbstractVector{T},
                        n::Int, p::Int, p_start::Int, include_pulse::Bool) where {T}
    nobs = n - 1 - p_start
    e_lag = e[(p_start+1):(n-1)]
    X_parts = Matrix{T}[reshape(e_lag, :, 1)]

    if include_pulse
        for j in 0:p
            idx_range = (p_start+1-j):(n-1-j)
            if first(idx_range) >= 1 && last(idx_range) <= length(pulse)
                col = pulse[idx_range]
                any(!iszero, col) && push!(X_parts, reshape(col, :, 1))
            end
        end
    end

    if p > 0
        de_lags = Matrix{T}(undef, nobs, p)
        for j in 1:p
            de_lags[:, j] = de[(p_start+1-j):(n-1-j)]
        end
        push!(X_parts, de_lags)
    end

    return hcat(X_parts...)
end

function _za_ao_at_break(y::AbstractVector{T}, dy::AbstractVector{T}, tb::Int, n::Int,
                          max_p::Int, lags_spec::Union{Int,Symbol}, regression::Symbol, ::Type{T}) where {T}
    # Step 1: Detrend y with break dummies
    ones_col = ones(T, n)
    trend = T.(1:n)
    DU = T.((1:n) .>= tb)
    DT = T.(max.(0, (1:n) .- tb .+ 1))

    Z = if regression == :constant
        hcat(ones_col, trend, DU)
    elseif regression == :trend
        hcat(ones_col, trend, DT)
    else  # :both
        hcat(ones_col, trend, DU, DT)
    end

    beta_detrend = _singular_guard(() -> Z \ y, Z, "za_test",
                                   "detrending matrix is singular in Zivot-Andrews AO step")
    e = y - Z * beta_detrend
    de = diff(e)

    # Pulse dummy on the differenced residuals (only for level-crash models :constant / :both)
    include_pulse = (regression != :trend)
    pulse = zeros(T, n - 1)
    if include_pulse && 1 <= tb - 1 <= n - 1
        pulse[tb-1] = one(T)
    end

    best_p = if lags_spec isa Int
        lags_spec
    else
        nobs_ic = n - 1 - max_p
        nobs_ic < 10 && return (T(Inf), 0)
        Y_ic = de[(max_p+1):end]
        best_ic = T(Inf)
        sel_p = -1
        for p in 0:max_p
            X_ic = _za_ao_build_X(e, de, pulse, n, p, max_p, include_pulse)
            k_params = size(X_ic, 2)
            nobs_ic <= k_params && continue
            F = qr(X_ic)
            r_diag = abs.(diag(F.R))
            (isempty(r_diag) || minimum(r_diag) <= eps(T) * maximum(r_diag) * max(nobs_ic, k_params)) && continue
            B = F \ Y_ic
            resid_vec = Y_ic .- X_ic * B
            ssr = dot(resid_vec, resid_vec)
            ssr > zero(T) || continue
            log_ssr = log(ssr / T(nobs_ic))
            ic = if lags_spec === :aic
                log_ssr + T(2) * T(k_params) / T(nobs_ic)
            elseif lags_spec === :bic
                log_ssr + log(T(nobs_ic)) * T(k_params) / T(nobs_ic)
            else  # :hqic
                log_ssr + T(2) * log(log(T(nobs_ic))) * T(k_params) / T(nobs_ic)
            end
            if ic < best_ic
                best_ic = ic
                sel_p = p
            end
        end
        sel_p < 0 && return (T(Inf), 0)
        sel_p
    end

    nobs = n - 1 - best_p
    nobs < 10 && return (T(Inf), best_p)
    Y = de[(best_p+1):end]
    X = _za_ao_build_X(e, de, pulse, n, best_p, best_p, include_pulse)
    nobs <= size(X, 2) && return (T(Inf), best_p)
    F = qr(X)
    R = UpperTriangular(F.R)
    r_diag = abs.(diag(R))
    (isempty(r_diag) || minimum(r_diag) <= T(1e-10) * maximum(r_diag)) && return (T(Inf), best_p)
    B = F \ Y
    resid_vec = Y .- X * B
    sigma2 = dot(resid_vec, resid_vec) / T(nobs - size(X, 2))
    R_inv = try
        inv(R)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return (T(Inf), best_p)
    end
    se1 = sqrt(max(sigma2 * sum(abs2, @view(R_inv[1, :])), zero(T)))
    stat = se1 > zero(T) ? B[1] / se1 : T(Inf)
    return (stat, best_p)
end

test_za(y::AbstractVector; kwargs...) = test_za(Float64.(y); kwargs...)
