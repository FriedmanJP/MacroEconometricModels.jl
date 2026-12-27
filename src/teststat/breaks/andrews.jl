# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Andrews (1993) / Andrews-Ploberger (1994) structural break tests.
"""

"""
    test_andrews(y, X; test=:supwald, trimming=0.15, dates=nothing) -> AndrewsResult

Andrews (1993) / Andrews-Ploberger (1994) structural break test for a single
unknown break point in a linear regression model y = X*beta + u.

Tests H0: no structural break vs H1: single structural break at unknown date.

# Arguments
- `y::AbstractVector`: Dependent variable (n x 1)
- `X::AbstractMatrix`: Regressor matrix (n x k)

# Keyword Arguments
- `test::Symbol=:supwald`: Test variant. One of:
  - `:supwald`, `:suplr`, `:suplm` — supremum (Andrews 1993)
  - `:expwald`, `:explr`, `:explm` — exponential average (Andrews-Ploberger 1994)
  - `:meanwald`, `:meanlr`, `:meanlm` — simple average (Andrews-Ploberger 1994)
- `trimming::Real=0.15`: Fraction of sample to trim from each end
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
`AndrewsResult{T}` with test statistic, p-value, estimated break date, and
full sequence of statistics across candidate break dates.

# Examples
```julia
X = hcat(ones(100), randn(100))
y = X * [1.0, 2.0] + randn(100) * 0.5
y[51:end] .+= X[51:end, 2] .* 3.0  # introduce break at t=50
result = test_andrews(y, X; test=:supwald)
result.pvalue < 0.05  # should reject H0
```

# References
- Andrews, D. W. K. (1993). Tests for parameter instability and structural
  change with unknown change point. Econometrica, 61(4), 821-856.
- Andrews, D. W. K., & Ploberger, W. (1994). Optimal tests when a nuisance
  parameter is present only under the alternative. Econometrica, 62(6), 1383-1414.
- Hansen, B. E. (1997). Approximate asymptotic p values for structural-change
  tests. Journal of Business & Economic Statistics, 15(1), 60-67.
"""
function test_andrews(y::AbstractVector{T}, X::AbstractMatrix{T};
                      test::Symbol=:supwald, trimming::Real=0.15,
                      dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}

    # --- Validate inputs ---
    valid_tests = (:supwald, :suplr, :suplm, :expwald, :explr, :explm,
                   :meanwald, :meanlr, :meanlm)
    test in valid_tests || throw(ArgumentError(
        "test must be one of $valid_tests, got :$test"))

    n = length(y)
    k = size(X, 2)

    n == size(X, 1) || throw(ArgumentError(
        "y (length $n) and X ($(size(X,1)) rows) must have the same number of observations"))

    n >= 20 || throw(ArgumentError(
        "Time series too short (n=$n), need at least 20 observations"))
    _validate_data(y, "y")
    _validate_data(X, "X")

    T(0) < T(trimming) < T(0.5) || throw(ArgumentError(
        "trimming must be in (0, 0.5), got $trimming"))

    trimming_T = T(trimming)

    # --- Parse test type into base statistic and functional ---
    test_str = string(test)
    functional = Symbol(test_str[1:3])  # :sup, :exp, :mea(n)
    if functional == :mea
        functional = :mean
    end
    base_stat = Symbol(test_str[(functional == :mean ? 5 : 4):end])  # :wald, :lr, :lm

    # --- Compute trimmed range of candidate break dates ---
    t1 = max(k + 1, ceil(Int, trimming_T * n))
    t2 = min(n - k, floor(Int, (one(T) - trimming_T) * n))

    t1 <= t2 || throw(ArgumentError(
        "No valid candidate break dates after trimming. Increase n or decrease trimming."))

    # --- Scale-equilibrate y and X columns (statistics are invariant to both) ---
    y_scale = maximum(abs, y)
    yw = (y_scale > zero(T) && isfinite(y_scale)) ? (y ./ y_scale) : y
    x_scales = T[let s = maximum(abs, @view X[:, j]); (s > zero(T) && isfinite(s)) ? s : one(T) end for j in 1:k]
    Xw = Matrix{T}(undef, n, k)
    @inbounds for j in 1:k
        inv_s = one(T) / x_scales[j]
        for i in 1:n
            Xw[i, j] = X[i, j] * inv_s
        end
    end

    # --- Full-sample OLS (needed for LR and LM baselines) ---
    XtX_full = Xw' * Xw
    XtX_full_inv = robust_inv(XtX_full)
    beta_full = XtX_full_inv * (Xw' * yw)
    resid_full = yw - Xw * beta_full
    SSR_full = dot(resid_full, resid_full)

    # --- Compute statistic sequence across candidate break dates ---
    n_candidates = t2 - t1 + 1
    stat_seq = Vector{T}(undef, n_candidates)

    for (idx, tb) in enumerate(t1:t2)
        stat_seq[idx] = _andrews_base_statistic(yw, Xw, tb, n, k,
                                                 base_stat, SSR_full, resid_full)
    end

    # --- Apply functional to the statistic sequence ---
    statistic, break_idx_in_seq = _andrews_functional(stat_seq, functional)

    # Global break index in the original series
    break_index = t1 + break_idx_in_seq - 1
    break_fraction = T(break_index) / T(n)

    # --- Critical values and p-value (trimming-dependent, continuous for all k >= 1) ---
    cv = _andrews_critical_values(k, functional, T; trimming=trimming_T)
    pval = _andrews_pvalue(statistic, k, functional, T; trimming=trimming_T)

    AndrewsResult{T}(statistic, pval, break_index, break_fraction, test,
                     cv, stat_seq, trimming_T, n, k,
                     dates === nothing ? nothing : String[string(dt) for dt in dates])
end

# Float64 fallback for non-float inputs
function test_andrews(y::AbstractVector, X::AbstractMatrix; kwargs...)
    test_andrews(Float64.(y), Float64.(X); kwargs...)
end

# =============================================================================
# Internal: Base statistic computation at a single candidate break date
# =============================================================================

"""Compute Wald, LR, or LM statistic at a single candidate break date `tb`."""
function _andrews_base_statistic(y::AbstractVector{T}, X::AbstractMatrix{T},
                                  tb::Int, n::Int, k::Int,
                                  base_stat::Symbol,
                                  SSR_full::T,
                                  resid_full::AbstractVector{T}) where {T<:AbstractFloat}
    if base_stat == :wald
        return _andrews_wald(y, X, tb, n, k)
    elseif base_stat == :lr
        return _andrews_lr(y, X, tb, n, k, SSR_full)
    else  # :lm
        return _andrews_lm(X, tb, n, k, resid_full)
    end
end

"""Wald statistic: W = (beta1 - beta2)' * [V1 + V2]^{-1} * (beta1 - beta2)."""
function _andrews_wald(y::AbstractVector{T}, X::AbstractMatrix{T},
                       tb::Int, n::Int, k::Int) where {T<:AbstractFloat}
    # Sub-sample 1: observations 1:tb
    X1 = @view X[1:tb, :]
    y1 = @view y[1:tb]
    XtX1 = X1' * X1
    XtX1_inv = robust_inv(XtX1)
    beta1 = XtX1_inv * (X1' * y1)
    resid1 = y1 - X1 * beta1
    sigma2_1 = dot(resid1, resid1) / T(max(tb - k, 1))
    V1 = sigma2_1 .* XtX1_inv

    # Sub-sample 2: observations (tb+1):n
    X2 = @view X[(tb+1):n, :]
    y2 = @view y[(tb+1):n]
    n2 = n - tb
    XtX2 = X2' * X2
    XtX2_inv = robust_inv(XtX2)
    beta2 = XtX2_inv * (X2' * y2)
    resid2 = y2 - X2 * beta2
    sigma2_2 = dot(resid2, resid2) / T(max(n2 - k, 1))
    V2 = sigma2_2 .* XtX2_inv

    # Wald statistic
    diff_beta = beta1 - beta2
    V_sum_inv = robust_inv(Matrix{T}(V1 + V2))
    W = dot(diff_beta, V_sum_inv * diff_beta)
    return max(W, zero(T))
end

"""LR statistic: n * (log(SSR_full/n) - log(SSR_split/n))."""
function _andrews_lr(y::AbstractVector{T}, X::AbstractMatrix{T},
                     tb::Int, n::Int, k::Int, SSR_full::T) where {T<:AbstractFloat}
    # Sub-sample 1
    X1 = @view X[1:tb, :]
    y1 = @view y[1:tb]
    beta1 = robust_inv(X1' * X1) * (X1' * y1)
    resid1 = y1 - X1 * beta1
    SSR1 = dot(resid1, resid1)

    # Sub-sample 2
    X2 = @view X[(tb+1):n, :]
    y2 = @view y[(tb+1):n]
    beta2 = robust_inv(X2' * X2) * (X2' * y2)
    resid2 = y2 - X2 * beta2
    SSR2 = dot(resid2, resid2)

    SSR_split = SSR1 + SSR2

    # Guard against log of non-positive
    if SSR_split <= zero(T) || SSR_full <= zero(T)
        return zero(T)
    end

    LR = T(n) * (log(SSR_full / T(n)) - log(SSR_split / T(n)))
    return max(LR, zero(T))
end

"""Exact homoskedastic LM (score) statistic for a break at `tb`:
`LM(tb) = S_1' (A_1^{-1} + A_2^{-1}) S_1 / sigma2_full` where `S_1 = X_1' e_1` and
`A_j = X_j' X_j` (equals `(SSR_full - SSR_split) / (SSR_full / n)` identically)."""
function _andrews_lm(X::AbstractMatrix{T}, tb::Int, n::Int, k::Int,
                     resid_full::AbstractVector{T}) where {T<:AbstractFloat}
    sigma2 = dot(resid_full, resid_full) / T(n)
    sigma2 <= zero(T) && return zero(T)

    X1 = @view X[1:tb, :]
    X2 = @view X[(tb+1):n, :]
    e1 = @view resid_full[1:tb]

    S1 = X1' * e1
    A1_inv = robust_inv(Matrix{T}(X1' * X1))
    A2_inv = robust_inv(Matrix{T}(X2' * X2))

    LM = dot(S1, (A1_inv + A2_inv) * S1) / sigma2
    return max(LM, zero(T))
end

# =============================================================================
# Internal: Functional application (sup, exp, mean)
# =============================================================================

"""Apply the sup/exp/mean functional to the statistic sequence.
Returns (functional_value, index_of_supremum)."""
function _andrews_functional(stat_seq::Vector{T}, functional::Symbol) where {T<:AbstractFloat}
    if functional == :sup
        max_val, max_idx = findmax(stat_seq)
        return (max_val, max_idx)
    elseif functional == :exp
        # log-sum-exp trick for numerical stability:
        # log(mean(exp(s/2))) = log(1/m * sum(exp(s/2)))
        # = -log(m) + logsumexp(s/2)
        half_stats = stat_seq ./ T(2)
        max_half = maximum(half_stats)
        log_mean = -log(T(length(stat_seq))) + max_half + log(sum(exp.(half_stats .- max_half)))
        _, sup_idx = findmax(stat_seq)
        return (log_mean, sup_idx)
    else  # :mean
        mean_val = sum(stat_seq) / T(length(stat_seq))
        _, sup_idx = findmax(stat_seq)
        return (mean_val, sup_idx)
    end
end

# =============================================================================
# Internal: Trimming-dependent continuous p-values & critical values
# (Andrews 1993 / Andrews-Ploberger 1994 / Hansen 1997 / Estrella 2003)
# =============================================================================

# 16-point Gauss-Legendre nodes and weights on [-1, 1] for exact Mean-F variance
const _ANDREWS_GL16_X = (
    -0.989400934991650, -0.944575023073233, -0.865631202387832, -0.755404408355003,
    -0.617876244402644, -0.458016777657227, -0.281603550779259, -0.095012509837637,
     0.095012509837637,  0.281603550779259,  0.458016777657227,  0.617876244402644,
     0.755404408355003,  0.865631202387832,  0.944575023073233,  0.989400934991650,
)
const _ANDREWS_GL16_W = (
    0.027152459411754, 0.062253523938648, 0.095158511682493, 0.124628971255534,
    0.149595988816577, 0.169156519395003, 0.182603415044924, 0.189450610455068,
    0.189450610455068, 0.182603415044924, 0.169156519395003, 0.149595988816577,
    0.124628971255534, 0.095158511682493, 0.062253523938648, 0.027152459411754,
)

@inline function _andrews_sup_raw_sf(x::Float64, k::Int, t_ou::Float64)
    x <= 0.0 && return 1.0
    d = Chisq(k)
    Fk = cdf(d, x)
    Fk <= 1e-300 && return 1.0
    fk = pdf(d, x)
    rate = (x * fk * t_ou * max(0.0, 1.0 - k / x)) / Fk
    return 1.0 - Fk * exp(-rate)
end

function _andrews_sup_peak(k::Int, t_ou::Float64)
    a = Float64(k)
    b = Float64(k) + 3.0 * sqrt(Float64(k)) + 3.0
    gr = (sqrt(5.0) - 1.0) / 2.0
    for _ in 1:30
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        if _andrews_sup_raw_sf(c, k, t_ou) > _andrews_sup_raw_sf(d, k, t_ou)
            b = d
        else
            a = c
        end
    end
    x_star = 0.5 * (a + b)
    p_star = min(1.0, _andrews_sup_raw_sf(x_star, k, t_ou))
    return x_star, p_star
end

function _andrews_sup_sf(x::Float64, k::Int, pi0::Float64)
    x <= 0.0 && return 1.0
    t_ou = 2.0 * log((1.0 - pi0) / pi0)
    x_star, p_star = _andrews_sup_peak(k, t_ou)
    if x >= x_star
        return clamp(_andrews_sup_raw_sf(x, k, t_ou), 0.0, 1.0)
    end
    d = Chisq(k)
    F_star = cdf(d, x_star)
    F_star <= 1e-300 && return 1.0
    return clamp(1.0 - (1.0 - p_star) * cdf(d, x) / F_star, 0.0, 1.0)
end

function _andrews_mean_gamma(k::Int, pi0::Float64)
    # Exact Mean-F mean = k and exact variance via 16-pt Gauss-Legendre on [pi0, 1 - pi0]
    a = pi0
    b = 1.0 - pi0
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    integral = 0.0
    @inbounds for i in 1:16
        s = half * _ANDREWS_GL16_X[i] + mid
        I_s = ((1.0 - s) / s) * (-(s - pi0) - log((1.0 - s) / (1.0 - pi0)))
        integral += _ANDREWS_GL16_W[i] * I_s
    end
    integral *= half
    v = max(4.0 * k / (1.0 - 2.0 * pi0)^2 * integral, 1e-12)
    shape = (Float64(k)^2) / v
    scale = v / Float64(k)
    return Gamma(shape, scale)
end

function _andrews_exp_gamma(k::Int, pi0::Float64)
    # Smooth Gamma approximation to Brownian-bridge exp-F anchored at t_ou = 0 (0.5 * chi2_k)
    t_ou = 2.0 * log((1.0 - pi0) / pi0)
    lk = log(Float64(k))
    m_hat = Float64(k) * (0.5 + 0.04851 * log1p(2.09691 * t_ou) / (1.0 + 0.00625 * lk))
    v_hat = Float64(k) * (0.5 * (1.0 + 0.06038 * t_ou / (1.0 + 0.51167 * t_ou)) / (1.0 + 0.00002 * lk))
    shape = (m_hat^2) / v_hat
    scale = v_hat / m_hat
    return Gamma(shape, scale)
end

"""Compute trimming-dependent continuous asymptotic p-value for Andrews / Andrews-Ploberger
tests (`:sup`, `:exp`, `:mean`) for any parameter count `k >= 1` and `trimming ∈ (0, 0.5)`."""
function _andrews_pvalue(stat::T, k::Int, functional::Symbol, ::Type{T2}=T;
                         trimming::Real=0.15) where {T<:AbstractFloat, T2}
    (!isfinite(stat) || stat <= zero(T)) && return one(T)
    k_eff = max(k, 1)
    pi0 = clamp(Float64(trimming), 1e-4, 0.4999)
    x = Float64(stat)
    p = if functional == :sup
        _andrews_sup_sf(x, k_eff, pi0)
    elseif functional == :mean
        ccdf(_andrews_mean_gamma(k_eff, pi0), x)
    else  # :exp
        ccdf(_andrews_exp_gamma(k_eff, pi0), x)
    end
    return clamp(T(p), zero(T), one(T))
end

"""Compute trimming-dependent 1%, 5%, and 10% critical values by inverting `_andrews_pvalue`,
guaranteeing exact consistency (`stat > cv[5] ⟺ pvalue < 0.05`) for any `k >= 1` and `trimming`."""
function _andrews_critical_values(k::Int, functional::Symbol, ::Type{T};
                                  trimming::Real=0.15) where {T<:AbstractFloat}
    k_eff = max(k, 1)
    pi0 = clamp(Float64(trimming), 1e-4, 0.4999)
    if functional == :mean
        g = _andrews_mean_gamma(k_eff, pi0)
        return Dict{Int,T}(
            10 => T(quantile(g, 0.90)),
            5  => T(quantile(g, 0.95)),
            1  => T(quantile(g, 0.99)),
        )
    elseif functional == :exp
        g = _andrews_exp_gamma(k_eff, pi0)
        return Dict{Int,T}(
            10 => T(quantile(g, 0.90)),
            5  => T(quantile(g, 0.95)),
            1  => T(quantile(g, 0.99)),
        )
    else  # :sup — invert monotone _andrews_sup_sf by bisection
        t_ou = 2.0 * log((1.0 - pi0) / pi0)
        x_star, p_star = _andrews_sup_peak(k_eff, t_ou)
        d_chi = Chisq(k_eff)
        F_star = cdf(d_chi, x_star)
        eval_sf(x) = x >= x_star ? clamp(_andrews_sup_raw_sf(x, k_eff, t_ou), 0.0, 1.0) :
                     clamp(1.0 - (1.0 - p_star) * cdf(d_chi, x) / F_star, 0.0, 1.0)
        cvs = Dict{Int,T}()
        for level in (10, 5, 1)
            alpha = level / 100.0
            lo = 0.0
            hi = max(Float64(k_eff) + 20.0, quantile(d_chi, 1.0 - alpha / 20.0))
            while eval_sf(hi) > alpha && hi < 1e6
                hi *= 2.0
            end
            for _ in 1:64
                mid = 0.5 * (lo + hi)
                if eval_sf(mid) > alpha
                    lo = mid
                else
                    hi = mid
                end
            end
            cvs[level] = T(0.5 * (lo + hi))
        end
        return cvs
    end
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::AndrewsResult{T}) where {T}
    test_label = Dict(
        :supwald => "Sup-Wald", :suplr => "Sup-LR", :suplm => "Sup-LM",
        :expwald => "Exp-Wald", :explr => "Exp-LR", :explm => "Exp-LM",
        :meanwald => "Mean-Wald", :meanlr => "Mean-LR", :meanlm => "Mean-LM",
    )
    label = get(test_label, r.test_type, string(r.test_type))

    spec_data = Any[
        "H₀"                "No structural break";
        "H₁"                "Single structural break at unknown date";
        "Test type"          label;
        "Parameters tested"  r.n_params;
        "Trimming fraction"  _fmt(r.trimming; digits=2);
        "Observations"       r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "Andrews (1993) Structural Break Test",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    stars = _significance_stars(r.pvalue)
    stat_s = _fmt(r.statistic; digits=4)
    idx = r.break_index
    has_cal = r.dates !== nothing && 1 <= idx <= length(r.dates)
    bd_str = has_cal ? "$(r.dates[idx]) (obs $idx)" : string(idx)
    results_data = Any[
        "Test statistic" isempty(stars) ? stat_s : string(stat_s, " ", stars);
        "P-value" _format_pvalue(r.pvalue);
        "Break date (index)" bd_str;
        "Break fraction" _fmt(r.break_fraction; digits=4)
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

    reject = r.pvalue < 0.05
    conclusion = if reject
        has_cal ?
            "Reject H₀ at 5% level: evidence of a structural break at $(r.dates[idx]) (obs $idx)" :
            "Reject H₀ at 5% level: evidence of a structural break at observation $idx"
    else
        "Fail to reject H₀: no significant structural break detected"
    end
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end
