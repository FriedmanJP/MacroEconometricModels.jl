# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Bai-Perron (1998, 2003) multiple structural break test.
"""

# =============================================================================
# Main Function
# =============================================================================

"""
    test_bai_perron(y, X; max_breaks=5, trimming=0.15, criterion=:bic,
                    conf_level=DEFAULT_CI_MACRO, dates=nothing) -> BaiPerronResult

Bai-Perron (1998, 2003) test for multiple structural breaks in a linear regression.

Tests for `m` unknown structural break points in the linear model `y = X β + u`,
where regression coefficients are allowed to change at each break date. Uses dynamic
programming to find globally optimal break dates minimizing total sum of squared
residuals. Break number is selected by BIC or LWZ information criteria.

# Arguments
- `y::AbstractVector`: Dependent variable (length n)
- `X::AbstractMatrix`: Regressor matrix (n × k)

# Keyword Arguments
- `max_breaks::Int=5`: Maximum number of breaks to consider
- `trimming::Real=0.15`: Minimum fraction of observations per segment
- `criterion::Symbol=:bic`: Information criterion for break selection (`:bic` or `:lwz`)
- `conf_level::Real=DEFAULT_CI_MACRO`: Confidence level in `(0, 1)` for break-date CIs (default `0.68`)
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
`BaiPerronResult{T}` containing estimated break dates, regime coefficients,
sup-F and sequential test statistics, BIC/LWZ values, and confidence intervals.

# Examples
```julia
T = 200
X = ones(T, 1)
y = vcat(ones(100) * 2.0, ones(100) * 5.0) + randn(T) * 0.5
result = test_bai_perron(y, X; max_breaks=3)
result.n_breaks   # Should detect 1 break
result.break_dates # Approximately [100]
```

# References
- Bai, J., & Perron, P. (1998). Estimating and testing linear models with multiple
  structural changes. Econometrica, 66(1), 47-78.
- Bai, J., & Perron, P. (2003). Computation and analysis of multiple structural change
  models. Journal of Applied Econometrics, 18(1), 1-22.
"""
function test_bai_perron(y::AbstractVector{T}, X::AbstractMatrix{T};
                         max_breaks::Int=5, trimming::Real=0.15,
                         criterion::Symbol=:bic,
                         conf_level::Real=DEFAULT_CI_MACRO,
                         dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}

    # -------------------------------------------------------------------------
    # Input validation
    # -------------------------------------------------------------------------
    lv = _validate_conf_level(conf_level)
    n = length(y)
    k = size(X, 2)
    n >= 20 || throw(ArgumentError("Need at least 20 observations (got n=$n)"))
    size(X, 1) == n || throw(ArgumentError("y (length $n) and X ($(size(X,1)) rows) must have the same number of observations"))
    _validate_data(y, "y")
    _validate_data(X, "X")
    (zero(T) < T(trimming) < T(0.5)) || throw(ArgumentError("trimming must be in (0, 0.5), got $trimming"))
    criterion in (:bic, :lwz) || throw(ArgumentError("criterion must be :bic or :lwz, got :$criterion"))
    max_breaks >= 1 || throw(ArgumentError("max_breaks must be >= 1"))

    # Column-equilibrate X once so mixed-scale regressors (e.g. [1, 1e12 * x]) stay
    # strictly well-conditioned across Givens-QR SSR, DP, and break-date CIs.
    x_scales = T[let s = maximum(abs, @view X[:, j]); (s > zero(T) && isfinite(s)) ? s : one(T) end for j in 1:k]
    Xn = Matrix{T}(undef, n, k)
    @inbounds for j in 1:k
        inv_s = one(T) / x_scales[j]
        for i in 1:n
            Xn[i, j] = X[i, j] * inv_s
        end
    end

    # Minimum segment length: at least k+1 observations per segment, or trimming*n
    h = max(k + 1, ceil(Int, trimming * n))
    # Maximum possible breaks given segment length
    max_possible = floor(Int, n / h) - 1
    max_breaks = min(max_breaks, max_possible)

    if max_breaks < 1
        # Cannot test for breaks — return 0-break result
        ssr_0 = _compute_ssr_segment(y, Xn, 1, n)
        bic_0 = n * log(ssr_0 / n) + k * log(T(n))
        lwz_0 = n * log(ssr_0 / max(n - k, 1)) + k * T(0.299) * log(T(n))^T(2.1)
        coefs_0 = _segment_ols(y, Xn, 1, n) ./ x_scales
        ses_0 = _segment_se(y, Xn, 1, n) ./ x_scales
        return BaiPerronResult{T}(
            0, Int[], Tuple{Int,Int}[],
            [coefs_0], [ses_0],
            T[], T[], T[], T[],
            [bic_0], [lwz_0],
            T(trimming), n, T(lv),
            dates === nothing ? nothing : String[string(dt) for dt in dates]
        )
    end

    # -------------------------------------------------------------------------
    # Step 1: Compute segment SSR matrix
    # -------------------------------------------------------------------------
    ssr_matrix = _compute_segment_ssr(y, Xn, n, k, h)

    # -------------------------------------------------------------------------
    # Step 2: Full-sample SSR (0 breaks)
    # -------------------------------------------------------------------------
    ssr_0 = _compute_ssr_segment(y, Xn, 1, n)

    # -------------------------------------------------------------------------
    # Step 3: Dynamic programming for 1..max_breaks
    # -------------------------------------------------------------------------
    optimal_ssrs = Vector{T}(undef, max_breaks)
    optimal_dates = Vector{Vector{Int}}(undef, max_breaks)

    for m in 1:max_breaks
        ssr_m, dates_m = _dp_optimal_breaks(ssr_matrix, n, m, h)
        optimal_ssrs[m] = ssr_m
        optimal_dates[m] = dates_m
    end

    # -------------------------------------------------------------------------
    # Step 4: Information criteria (BIC and LWZ)
    # -------------------------------------------------------------------------
    bic_values = Vector{T}(undef, max_breaks + 1)
    lwz_values = Vector{T}(undef, max_breaks + 1)

    # 0 breaks (p* = k)
    bic_values[1] = n * log(ssr_0 / n) + k * log(T(n))
    lwz_values[1] = n * log(ssr_0 / max(n - k, 1)) + k * T(0.299) * log(T(n))^T(2.1)

    for m in 1:max_breaks
        # Bai & Perron (1998, 2003) / Liu-Wu-Zidek (1997): p* = (m + 1) * k + m includes m break dates
        p_star = (m + 1) * k + m
        bic_values[m + 1] = n * log(optimal_ssrs[m] / n) + p_star * log(T(n))
        lwz_values[m + 1] = n * log(optimal_ssrs[m] / max(n - p_star, 1)) + p_star * T(0.299) * log(T(n))^T(2.1)
    end

    # Select number of breaks
    if criterion == :bic
        n_breaks = argmin(bic_values) - 1
    else
        n_breaks = argmin(lwz_values) - 1
    end

    # Check trimming snap once per bai_perron_test call (rather than per-l in Steps 5-6)
    eps_keys = sort(collect(keys(BAIPERRON_SUPF_CV_Q)))
    eps_used = eps_keys[argmin(abs.(eps_keys .- Float64(trimming)))]
    if abs(eps_used - Float64(trimming)) > 1e-8
        @warn "Bai-Perron critical values are tabulated for trimming ∈ $(eps_keys); " *
              "using ε=$(eps_used) for requested trimming=$(trimming)"
    end

    # -------------------------------------------------------------------------
    # Step 5: sup-F(l) statistics (Bai & Perron 1998, eq. 10; NOT divided by k,
    # matching BAIPERRON_SUPF_CV_Q critical values)
    # -------------------------------------------------------------------------
    supf_stats = Vector{T}(undef, max_breaks)
    supf_pvalues = Vector{T}(undef, max_breaks)

    for l in 1:max_breaks
        # F_T(l; q) = [(n - (l+1)*k) / l] * (SSR_0 - SSR_l) / SSR_l
        denom_df = n - (l + 1) * k
        if denom_df > 0 && optimal_ssrs[l] > zero(T)
            f_num = (ssr_0 - optimal_ssrs[l]) / T(l)
            f_den = optimal_ssrs[l] / T(denom_df)
            supf_stats[l] = max(f_num / f_den, zero(T))
        else
            supf_stats[l] = zero(T)
        end
        supf_pvalues[l] = _baiperron_pvalue(supf_stats[l], l, k, T(trimming), :supf; warn_snap=false)
    end

    # -------------------------------------------------------------------------
    # Step 6: Conditional sequential sup-F(l+1|l) statistics (Bai & Perron 1998)
    # Hold the l globally optimal breaks fixed and search over adding 1 break
    # inside any of the l+1 existing segments of length >= 2h.
    # -------------------------------------------------------------------------
    sequential_stats = Vector{T}(undef, max(0, max_breaks - 1))
    sequential_pvalues = Vector{T}(undef, max(0, max_breaks - 1))

    for l in 1:(max_breaks - 1)
        segs_l = _break_segments(optimal_dates[l], n)
        best_cond_ssr = T(Inf)
        for (s_i, e_i) in segs_l
            (e_i - s_i + 1) >= 2 * h || continue
            seg_ssr = ssr_matrix[s_i, e_i]
            isfinite(seg_ssr) || continue
            base_other = optimal_ssrs[l] - seg_ssr
            for tau in (s_i + h - 1):(e_i - h)
                cand = base_other + ssr_matrix[s_i, tau] + ssr_matrix[tau + 1, e_i]
                if cand < best_cond_ssr
                    best_cond_ssr = cand
                end
            end
        end
        denom_df = n - (l + 2) * k
        if denom_df > 0 && isfinite(best_cond_ssr) && best_cond_ssr > zero(T) && optimal_ssrs[l] > zero(T)
            f_num = optimal_ssrs[l] - best_cond_ssr
            f_den = best_cond_ssr / T(denom_df)
            sequential_stats[l] = max(f_num / f_den, zero(T))
        else
            sequential_stats[l] = zero(T)
        end
        sequential_pvalues[l] = _baiperron_pvalue(sequential_stats[l], l + 1, k, T(trimming), :seqf; warn_snap=false)
    end

    # -------------------------------------------------------------------------
    # Step 7: Extract break dates, coefficients, SEs, CIs
    # -------------------------------------------------------------------------
    if n_breaks > 0
        break_dates = optimal_dates[n_breaks]
    else
        break_dates = Int[]
    end

    # Regime coefficients and standard errors (equilibrated solve, rescaled back to X units)
    regime_coefs_n = Vector{Vector{T}}(undef, n_breaks + 1)
    regime_coefs = Vector{Vector{T}}(undef, n_breaks + 1)
    regime_ses = Vector{Vector{T}}(undef, n_breaks + 1)

    segments = _break_segments(break_dates, n)
    for (i, (s, e)) in enumerate(segments)
        rc_n = _segment_ols(y, Xn, s, e)
        regime_coefs_n[i] = rc_n
        regime_coefs[i] = rc_n ./ x_scales
        regime_ses[i] = _segment_se(y, Xn, s, e) ./ x_scales
    end

    # Break date confidence intervals (Bai 1997)
    break_cis = Vector{Tuple{Int,Int}}(undef, n_breaks)
    for i in 1:n_breaks
        seg_before = i == 1 ? (1, break_dates[1]) : (break_dates[i-1]+1, break_dates[i])
        seg_after = i == n_breaks ? (break_dates[i]+1, n) : (break_dates[i]+1, break_dates[i+1])

        # Coefficient change at break (in equilibrated coordinates: invariant dQd)
        delta_coef = regime_coefs_n[i+1] - regime_coefs_n[i]

        # Moment matrix Q = X'X/n in neighborhood of break
        n_before = seg_before[2] - seg_before[1] + 1
        n_after = seg_after[2] - seg_after[1] + 1
        X_before = @view Xn[seg_before[1]:seg_before[2], :]
        X_after = @view Xn[seg_after[1]:seg_after[2], :]
        Q_hat = (X_before'X_before / n_before + X_after'X_after / n_after) / 2

        # Residual variance at break
        y_before = @view y[seg_before[1]:seg_before[2]]
        y_after = @view y[seg_after[1]:seg_after[2]]
        r_before = y_before - X_before * regime_coefs_n[i]
        r_after = y_after - X_after * regime_coefs_n[i+1]
        sigma2 = (dot(r_before, r_before) + dot(r_after, r_after)) / (n_before + n_after - 2*k)

        # CI width: Bai (1997) / Picard (1985) symmetric distribution quantile (NOT z^2)
        c_picard = T(_bai_picard_quantile(lv))
        dQd = dot(delta_coef, Q_hat * delta_coef)
        if dQd > zero(T)
            ci_width = ceil(Int, c_picard * sigma2 / dQd)
        else
            ci_width = max(1, ceil(Int, 0.10 * n))
        end

        lo = max(1, break_dates[i] - ci_width)
        hi = min(n, break_dates[i] + ci_width)
        break_cis[i] = (lo, hi)
    end

    BaiPerronResult{T}(
        n_breaks, break_dates, break_cis,
        regime_coefs, regime_ses,
        supf_stats, supf_pvalues,
        sequential_stats, sequential_pvalues,
        bic_values, lwz_values,
        T(trimming), n, T(lv),
        dates === nothing ? nothing : String[string(dt) for dt in dates]
    )
end

# Float64 fallback
function test_bai_perron(y::AbstractVector, X::AbstractMatrix; kwargs...)
    test_bai_perron(Float64.(y), Float64.(X); kwargs...)
end

# =============================================================================
# Internal Helpers
# =============================================================================

"""Symmetric Picard (1985) / Bai (1997, eq. 14) quantile `c` such that `P(|V| <= c) = lv`,
where `V = argmax_s (W(s) - |s|/2)` (`c ≈ 2.930, 7.687, 11.033, 19.767` for 68/90/95/99%)."""
function _bai_picard_quantile(lv::Real)
    target = Float64(lv)
    function _sym_cdf(x::Float64)
        x <= 0.0 && return 0.0
        sx = sqrt(x)
        t1 = sqrt(x / (2.0 * pi)) * exp(-x / 8.0)
        t2 = -0.5 * (x + 5.0) * cdf(Normal(), -0.5 * sx)
        t3 = 1.5 * exp(x + logccdf(Normal(), 1.5 * sx))
        return 2.0 * (1.0 + t1 + t2 + t3) - 1.0
    end
    lo = 0.0
    hi = 50.0
    while _sym_cdf(hi) < target && hi < 1e4
        hi *= 2.0
    end
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        if _sym_cdf(mid) < target
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

"""
    _compute_segment_ssr(y, X, n, k, h)

Compute the segment SSR matrix in O(n² k²) using incremental Givens-QR triangular recursion
(Bai & Perron 2003, §3). `ssr_matrix[i, j]` = SSR from regressing `y[i:j]` on `X[i:j, :]`
for all segments with `j - i + 1 >= h`. Falls back to `_compute_ssr_segment` only on
rank-deficient segments.
"""
function _compute_segment_ssr(y::AbstractVector{T}, X::AbstractMatrix{T},
                              n::Int, k::Int, h::Int) where {T<:AbstractFloat}
    ssr_matrix = fill(T(Inf), n, n)
    R = Matrix{T}(undef, k, k)
    rhs = Vector{T}(undef, k)
    row = Vector{T}(undef, k)
    tol_scale = max(T(1e-12), T(100) * eps(T))

    for i in 1:(n - h + 1)
        fill!(R, zero(T))
        fill!(rhs, zero(T))
        ssr = zero(T)
        for j in i:n
            @inbounds for col in 1:k
                row[col] = X[j, col]
            end
            ry = y[j]
            @inbounds for col in 1:k
                xv = row[col]
                xv == zero(T) && continue
                rv = R[col, col]
                hyp = hypot(rv, xv)
                c = rv / hyp
                s = xv / hyp
                R[col, col] = hyp
                for m in (col + 1):k
                    rcm = R[col, m]
                    rm = row[m]
                    R[col, m] = c * rcm + s * rm
                    row[m] = -s * rcm + c * rm
                end
                rhsc = rhs[col]
                rhs[col] = c * rhsc + s * ry
                ry = -s * rhsc + c * ry
            end
            ssr += ry * ry
            if j - i + 1 >= h
                max_d = zero(T)
                min_d = T(Inf)
                @inbounds for col in 1:k
                    d = abs(R[col, col])
                    d > max_d && (max_d = d)
                    d < min_d && (min_d = d)
                end
                if max_d > zero(T) && min_d > tol_scale * max_d
                    ssr_matrix[i, j] = ssr
                else
                    ssr_matrix[i, j] = _compute_ssr_segment(y, X, i, j)
                end
            end
        end
    end

    ssr_matrix
end

"""
    _compute_ssr_segment(y, X, s, e)

Compute sum of squared residuals from OLS regression y[s:e] on X[s:e, :].
"""
function _compute_ssr_segment(y::AbstractVector{T}, X::AbstractMatrix{T},
                              s::Int, e::Int) where {T<:AbstractFloat}
    y_seg = @view y[s:e]
    X_seg = @view X[s:e, :]
    n_seg = e - s + 1
    k = size(X, 2)

    if n_seg <= k
        return T(Inf)
    end

    XtX = X_seg' * X_seg
    XtX_inv = robust_inv(Matrix{T}(XtX))
    b = XtX_inv * (X_seg' * y_seg)
    resid = y_seg - X_seg * b
    return sum(resid .^ 2)
end

"""
    _dp_optimal_breaks(ssr_matrix, n, m, h)

Dynamic programming to find m optimal break dates minimizing total SSR.
Returns (best_total_ssr, break_dates).
"""
function _dp_optimal_breaks(ssr_matrix::Matrix{T}, n::Int, m::Int, h::Int) where {T<:AbstractFloat}
    # dp[j, l] = minimum SSR using l breaks with the last segment ending at j
    # We track break dates for backtracking

    # For m breaks, we have m+1 segments.
    # Break dates t_1 < t_2 < ... < t_m define segments:
    #   [1, t_1], [t_1+1, t_2], ..., [t_m+1, n]

    if m == 1
        # Simple case: find best single break
        best_ssr = T(Inf)
        best_date = h
        for t in h:(n - h)
            total = ssr_matrix[1, t] + ssr_matrix[t + 1, n]
            if total < best_ssr
                best_ssr = total
                best_date = t
            end
        end
        return (best_ssr, [best_date])
    end

    # General case: dynamic programming
    # cost[l, j] = min SSR for first l segments ending at observation j
    # date[l, j] = optimal previous break date for backtracking
    cost = fill(T(Inf), m + 1, n)
    date = fill(0, m + 1, n)

    # First segment: cost of segment [1, j]
    for j in h:n
        cost[1, j] = ssr_matrix[1, j]
    end

    # Fill DP table
    for l in 2:(m + 1)
        for j in (l * h):n
            best_c = T(Inf)
            best_d = 0
            # Previous break at position t, current segment [t+1, j]
            lo_t = (l - 1) * h
            hi_t = j - h
            for t in lo_t:hi_t
                candidate = cost[l - 1, t] + ssr_matrix[t + 1, j]
                if candidate < best_c
                    best_c = candidate
                    best_d = t
                end
            end
            cost[l, j] = best_c
            date[l, j] = best_d
        end
    end

    # The total SSR with m breaks is cost[m+1, n]
    best_ssr = cost[m + 1, n]

    # Backtrack to find break dates
    break_dates = Vector{Int}(undef, m)
    pos = n
    for l in (m + 1):-1:2
        break_dates[l - 1] = date[l, pos]
        pos = date[l, pos]
    end

    return (best_ssr, break_dates)
end

"""
    _segment_ols(y, X, s, e)

OLS regression on segment [s, e]. Returns coefficient vector.
"""
function _segment_ols(y::AbstractVector{T}, X::AbstractMatrix{T},
                      s::Int, e::Int) where {T<:AbstractFloat}
    y_seg = @view y[s:e]
    X_seg = @view X[s:e, :]
    XtX = X_seg' * X_seg
    XtX_inv = robust_inv(Matrix{T}(XtX))
    Vector{T}(XtX_inv * (X_seg' * y_seg))
end

"""
    _segment_se(y, X, s, e)

OLS standard errors on segment [s, e]. Returns SE vector.
"""
function _segment_se(y::AbstractVector{T}, X::AbstractMatrix{T},
                     s::Int, e::Int) where {T<:AbstractFloat}
    y_seg = @view y[s:e]
    X_seg = @view X[s:e, :]
    n_seg = e - s + 1
    k = size(X, 2)

    XtX = X_seg' * X_seg
    XtX_inv = robust_inv(Matrix{T}(XtX))
    b = XtX_inv * (X_seg' * y_seg)
    resid = y_seg - X_seg * b
    sigma2 = sum(resid .^ 2) / max(1, n_seg - k)
    se = sqrt.(max.(diag(sigma2 * XtX_inv), zero(T)))
    Vector{T}(se)
end

"""
    _break_segments(break_dates, n)

Convert break dates to segment (start, end) pairs.
"""
function _break_segments(break_dates::Vector{Int}, n::Int)
    m = length(break_dates)
    segments = Vector{Tuple{Int,Int}}(undef, m + 1)
    if m == 0
        segments[1] = (1, n)
    else
        segments[1] = (1, break_dates[1])
        for i in 2:m
            segments[i] = (break_dates[i - 1] + 1, break_dates[i])
        end
        segments[m + 1] = (break_dates[m] + 1, n)
    end
    segments
end

"""
    _baiperron_pvalue(stat, l, q, trimming, test_type)

Approximate p-value for the Bai-Perron sup-F(l) (`:supf`) or sequential
sup-F(l+1|l) (`:seqf`, pass `l+1`) statistic from the Bai & Perron (1998, 2003)
critical-value tables indexed by the number of breaking regressors `q` (pure
structural change: q = number of regressors) and the trimming fraction.
Interpolates between the tabulated 10%, 5%, 2.5%, and 1% levels. Requested
trimmings between the tabulated ε grid snap to the nearest value (warned).
Returns NaN when `l` exceeds the tabulated number of breaks for the trimming
(sup-F is tabulated up to 9/8/5/3/2 breaks for ε = 0.05/0.10/0.15/0.20/0.25).
"""
function _baiperron_pvalue(stat::T, l::Int, q::Int, trimming::T,
                           test_type::Symbol; warn_snap::Bool=true) where {T<:AbstractFloat}
    q > 10 && throw(ArgumentError(
        "Bai-Perron critical values are tabulated for at most 10 breaking " *
        "regressors; got q=$q. Reduce the number of regressors."))
    q < 1 && throw(ArgumentError("q must be >= 1; got $q"))

    tbl_by_eps = test_type == :supf ? BAIPERRON_SUPF_CV_Q : BAIPERRON_SEQF_CV_Q
    eps_keys = sort(collect(keys(tbl_by_eps)))
    eps_used = eps_keys[argmin(abs.(eps_keys .- Float64(trimming)))]
    if warn_snap && abs(eps_used - Float64(trimming)) > 1e-8
        @warn "Bai-Perron critical values are tabulated for trimming ∈ $(eps_keys); " *
              "using ε=$(eps_used) for requested trimming=$(trimming)"
    end
    tbl = tbl_by_eps[eps_used]
    (1 <= l <= size(tbl[0.05], 2)) || return T(NaN)

    cv10 = Float64(tbl[0.10][q, l])
    cv5  = Float64(tbl[0.05][q, l])
    cv25 = Float64(tbl[0.025][q, l])
    cv1  = Float64(tbl[0.01][q, l])

    # Continuous strictly-decreasing probit p-value (larger stat => stronger evidence for breaks)
    return _interp_cv_pvalue_right(stat, (cv10, cv5, cv25, cv1), (0.10, 0.05, 0.025, 0.01);
                                   nonnegative=true)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::BaiPerronResult{T}) where {T}
    _bp_idx_str(idx::Int) = (r.dates !== nothing && 1 <= idx <= length(r.dates)) ?
        "$(r.dates[idx]) (obs $idx)" : string(idx)

    spec_data = Any[
        "H₀"                "No structural breaks";
        "H₁"                "Multiple structural breaks";
        "Max breaks tested"  length(r.supf_stats);
        "Trimming fraction"  _fmt(r.trimming; digits=2);
        "Observations"       r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "Bai-Perron Multiple Structural Break Test",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # sup-F statistics
    if !isempty(r.supf_stats)
        n_stats = length(r.supf_stats)
        supf_data = Matrix{Any}(undef, n_stats, 3)
        for i in 1:n_stats
            stars = _significance_stars(r.supf_pvalues[i])
            st_s = _fmt(r.supf_stats[i]; digits=4)
            supf_data[i, 1] = "sup-F($i)"
            supf_data[i, 2] = isempty(stars) ? st_s : string(st_s, " ", stars)
            supf_data[i, 3] = _format_pvalue(r.supf_pvalues[i])
        end
        _pretty_table(io, supf_data;
            title = "sup-F Tests (l breaks vs. 0 breaks)",
            column_labels = ["Test", "Statistic", "P-value"],
            alignment = [:l, :r, :r],
        )
    end

    # Sequential tests
    if !isempty(r.sequential_stats)
        n_seq = length(r.sequential_stats)
        seq_data = Matrix{Any}(undef, n_seq, 3)
        for i in 1:n_seq
            stars = _significance_stars(r.sequential_pvalues[i])
            st_s = _fmt(r.sequential_stats[i]; digits=4)
            seq_data[i, 1] = "sup-F($(i+1)|$i)"
            seq_data[i, 2] = isempty(stars) ? st_s : string(st_s, " ", stars)
            seq_data[i, 3] = _format_pvalue(r.sequential_pvalues[i])
        end
        _pretty_table(io, seq_data;
            title = "Sequential Tests (l+1 breaks vs. l breaks)",
            column_labels = ["Test", "Statistic", "P-value"],
            alignment = [:l, :r, :r],
        )
    end

    # Information criteria
    if !isempty(r.bic_values)
        n_ic = length(r.bic_values)
        ic_data = Matrix{Any}(undef, n_ic, 3)
        bic_best = argmin(r.bic_values) - 1
        lwz_best = argmin(r.lwz_values) - 1
        for i in 1:n_ic
            m = i - 1
            bic_marker = m == bic_best ? " *" : ""
            lwz_marker = m == lwz_best ? " *" : ""
            ic_data[i, 1] = m
            ic_data[i, 2] = string(_fmt(r.bic_values[i]; digits=4), bic_marker)
            ic_data[i, 3] = string(_fmt(r.lwz_values[i]; digits=4), lwz_marker)
        end
        _pretty_table(io, ic_data;
            title = "Information Criteria (* = selected)",
            column_labels = ["Breaks", "BIC", "LWZ"],
            alignment = [:r, :r, :r],
        )
    end

    # Break dates and CIs
    if r.n_breaks > 0
        bd_data = Matrix{Any}(undef, r.n_breaks, 3)
        for i in 1:r.n_breaks
            bd_data[i, 1] = i
            bd_data[i, 2] = _bp_idx_str(r.break_dates[i])
            bd_data[i, 3] = string("[", _bp_idx_str(r.break_cis[i][1]), ", ",
                                   _bp_idx_str(r.break_cis[i][2]), "]")
        end
        _pretty_table(io, bd_data;
            title = "Estimated Break Dates",
            column_labels = ["Break", "Date", "$(_ci_pct(r.conf_level))% CI"],
            alignment = [:r, :r, :r],
        )
    end

    # Conclusion
    conclusion = if r.n_breaks == 0
        "No structural breaks detected"
    elseif r.dates !== nothing && all(idx -> 1 <= idx <= length(r.dates), r.break_dates)
        string("Estimated ", r.n_breaks, " structural break", r.n_breaks > 1 ? "s" : "",
               " at ", join([_bp_idx_str(idx) for idx in r.break_dates], ", "))
    else
        string("Estimated ", r.n_breaks, " structural break", r.n_breaks > 1 ? "s" : "",
               " at observation", r.n_breaks > 1 ? "s " : " ",
               join(r.break_dates, ", "))
    end
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end
