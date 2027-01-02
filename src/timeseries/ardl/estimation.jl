# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
ARDL(p, q₁…q_k) estimation by OLS on lagged levels, IC-based lag selection on a
common effective sample, long-run coefficients with delta-method standard
errors, and the conditional error-correction re-parameterisation. Bounds testing
lives in `bounds.jl`.
"""


# =============================================================================
# Deterministics per PSS (2001) case
# =============================================================================

# Which deterministics enter the levels regression as regressors:
#   case 1 → none; case 2 → intercept (restricted, but still estimated);
#   case 3 → intercept; case 4 → intercept + trend (trend restricted);
#   case 5 → intercept + trend.
function _case_trend(case::Int)
    case == 1 && return :none
    (case == 2 || case == 3) && return :const
    (case == 4 || case == 5) && return :trend
    throw(ArgumentError("case must be an integer in 1:5; got $case"))
end

# =============================================================================
# Design-matrix construction (levels ARDL)
# =============================================================================

"""
    _ardl_design(y, X0, p, q, case; row_start) -> (Xd, yeff, ar_idx, x_idx, det_idx,
                                                    intercept_col, trend_col, names)

Build the levels-ARDL design matrix over rows `row_start:N` (1-based time index),
where `N = length(y)`. Column order is `[deterministics; y_{t-1..p}; x_j lags]`.
`row_start` must exceed `max(p, maximum(q))` so every lag is in-sample; passing a
common `row_start` across candidates aligns the sample for comparable IC values.
"""
function _ardl_design(y::AbstractVector{T}, X0::AbstractMatrix{T}, p::Int,
                      q::AbstractVector{<:Integer}, case::Int;
                      row_start::Int, xnames::Vector{String},
                      yname::String) where {T<:AbstractFloat}
    N = length(y)
    k = size(X0, 2)
    rows = row_start:N
    n = length(rows)

    cols = Vector{Vector{T}}()
    names = String[]
    det_idx = Int[]
    intercept_col = 0
    trend_col = 0

    trend = _case_trend(case)
    if trend == :const || trend == :trend
        push!(cols, ones(T, n)); push!(names, "(Intercept)")
        intercept_col = length(cols); push!(det_idx, intercept_col)
    end
    if trend == :trend
        push!(cols, T.(collect(rows))); push!(names, "trend")
        trend_col = length(cols); push!(det_idx, trend_col)
    end

    ar_idx = Int[]
    for i in 1:p
        push!(cols, T[y[t-i] for t in rows]); push!(names, "L$(i).$(yname)")
        push!(ar_idx, length(cols))
    end

    x_idx = Vector{Vector{Int}}(undef, k)
    for j in 1:k
        idxj = Int[]
        for l in 0:q[j]
            push!(cols, T[X0[t-l, j] for t in rows])
            push!(names, l == 0 ? xnames[j] : "L$(l).$(xnames[j])")
            push!(idxj, length(cols))
        end
        x_idx[j] = idxj
    end

    Xd = reduce(hcat, cols)
    yeff = T[y[t] for t in rows]
    (Xd, yeff, ar_idx, x_idx, det_idx, intercept_col, trend_col, names)
end

# =============================================================================
# OLS core + Gaussian IC
# =============================================================================

function _ardl_ols(Xd::Matrix{T}, yeff::Vector{T};
                   keep_mask::Union{Nothing,AbstractVector{Bool}}=nothing) where {T<:AbstractFloat}
    n, K = size(Xd)
    keep_idx = keep_mask === nothing ? nothing : findall(keep_mask)
    full_cols = keep_idx === nothing || length(keep_idx) == K
    X_red = full_cols ? Xd : Xd[:, keep_idx]
    k_eff = size(X_red, 2)
    col_norms = T[norm(@view X_red[:, j]) for j in 1:k_eff]
    inv_scales = T[cn > zero(T) ? one(T) / cn : zero(T) for cn in col_norms]
    X_eq = copy(X_red)
    for j in 1:k_eff
        @views X_eq[:, j] .*= inv_scales[j]
    end
    F_qr = qr(X_eq, ColumnNorm())
    R = F_qr.R
    r_diag = (k_eff > 0 && size(R, 1) >= k_eff) ? abs.(diag(R)) : T[]
    r_max = isempty(r_diag) ? zero(T) : maximum(r_diag)
    r_min = isempty(r_diag) ? zero(T) : minimum(r_diag)
    tol_rank = eps(T) * max(n, k_eff) * r_max
    if k_eff > 0 && n >= k_eff && r_min > tol_rank
        coef_red = (F_qr \ yeff) .* inv_scales
        R_inv = UpperTriangular(R) \ Matrix{T}(I, k_eff, k_eff)
        XtXinv_eq = Matrix{T}(undef, k_eff, k_eff)
        XtXinv_eq[F_qr.p, F_qr.p] = R_inv * R_inv'
        XtXinv_red = (inv_scales .* XtXinv_eq) .* transpose(inv_scales)
        XtXinv_red = Matrix{T}((XtXinv_red .+ XtXinv_red') ./ T(2))
    else
        XtXinv_red = Matrix{T}(robust_inv(Symmetric(X_red' * X_red); silent=true))
        coef_red = XtXinv_red * (X_red' * yeff)
    end
    fitted = X_red * coef_red
    resid = yeff .- fitted
    ssr = sum(abs2, resid)
    dof = max(n - k_eff, 1)
    sigma2 = ssr / dof
    vcov_red = sigma2 .* XtXinv_red
    if full_cols
        return (coef_red, vcov_red, resid, fitted, ssr, sigma2)
    end
    coef = zeros(T, K)
    coef[keep_idx] .= coef_red
    vcov = zeros(T, K, K)
    vcov[keep_idx, keep_idx] .= vcov_red
    return (coef, vcov, resid, fitted, ssr, sigma2)
end

"""Gaussian log-likelihood, AIC, BIC for `ssr` with `K` parameters over `n` obs."""
function _ardl_ic(ssr::T, n::Int, K::Int) where {T<:AbstractFloat}
    sigma2 = ssr / n
    ll = -T(n) / 2 * (log(2 * T(π)) + log(max(sigma2, floatmin(T))) + one(T))
    aic = -2 * ll + 2 * (K + 1)          # +1 for the estimated variance
    bic = -2 * ll + log(T(n)) * (K + 1)
    (ll, aic, bic)
end

# =============================================================================
# Grid search over (p, q₁…q_k) on a COMMON effective sample
# =============================================================================

"""
    _ardl_grid(y, X0, p_range, q_ranges, case, ic; xnames, yname) -> (p, q)

Search `p ∈ p_range`, `q_j ∈ q_ranges[j]`, scoring every candidate on the **same**
effective sample (`row_start = max(maximum(p_range), maximum(maximum, q_ranges)) + 1`)
so the AIC/BIC values are directly comparable, and return the minimiser. Trimming to
the common sample is essential: scoring each candidate on its own longer sample biases
selection toward shorter lags.
"""
function _ardl_grid(y::AbstractVector{T}, X0::AbstractMatrix{T},
                    p_range::AbstractUnitRange{Int},
                    q_ranges::Vector{UnitRange{Int}}, case::Int, ic::Symbol;
                    xnames::Vector{String}, yname::String) where {T<:AbstractFloat}
    k = size(X0, 2)
    max_p_eff = maximum(p_range)
    max_q_eff = maximum(maximum, q_ranges)
    row_start = max(max_p_eff, max_q_eff) + 1
    n_common = length(y) - row_start + 1
    n_common > 0 || throw(ArgumentError("sample too short for max_p=$max_p_eff, max_q=$max_q_eff"))

    best_score = T(Inf)
    best_p = first(p_range)
    best_q = Int[first(qr) for qr in q_ranges]
    found = false
    qcombos = Iterators.product(q_ranges...)
    for p in p_range, qtup in qcombos
        q = collect(Int, qtup)
        Xd, yeff, = _ardl_design(y, X0, p, q, case; row_start=row_start,
                                 xnames=xnames, yname=yname)
        size(Xd, 2) < n_common || continue
        _, _, _, _, ssr, = _ardl_ols(Xd, yeff)
        ll, aic, bic = _ardl_ic(ssr, n_common, size(Xd, 2))
        score = ic == :bic ? bic : aic
        if isfinite(score) && score < best_score
            best_score = score
            best_p = p
            best_q = q
            found = true
        end
    end
    found || throw(ArgumentError(
        "no feasible (p, q) specification has effective sample n=$n_common > #parameters; reduce max_p/max_q"))
    (best_p, best_q)
end

_ardl_grid(y::AbstractVector{T}, X0::AbstractMatrix{T}, max_p::Int,
           max_q::Int, case::Int, ic::Symbol;
           xnames::Vector{String}, yname::String) where {T<:AbstractFloat} =
    _ardl_grid(y, X0, 1:max_p, fill(0:max_q, size(X0, 2)), case, ic;
               xnames=xnames, yname=yname)

# =============================================================================
# Public estimator
# =============================================================================

"""
    estimate_ardl(y, X; p=:auto, q=:auto, max_p=4, max_q=4, ic=:aic, case=3,
                  xnames=nothing, yname="y", collinearity=:omit, dates=nothing) -> ARDLModel{T}

Estimate an autoregressive distributed-lag model `ARDL(p, q₁…q_k)` by OLS on the
lagged **levels** of `y` and the columns of `X`.

# Arguments
- `y::AbstractVector` — dependent variable (length `N`).
- `X::AbstractMatrix` — `N × k` matrix of distributed-lag regressors (no intercept column).

# Keyword Arguments
- `p::Union{Symbol,Integer}=:auto` — autoregressive order (`Int ≥ 1`) or `:auto` for IC selection.
- `q::Union{Symbol,Integer,AbstractVector}=:auto` — distributed-lag order: an `Int` applied to every regressor, a length-`k`
  vector, or `:auto` for IC selection.
- `max_p::Int=4`, `max_q::Int=4` — grid bounds when `p`/`q` are `:auto`.
- `ic::Symbol=:aic` — information criterion for `:auto` selection (`:aic` or `:bic`).
  Candidates are scored on a common effective sample so the IC values are comparable.
- `case::Int=3` — Pesaran–Shin–Smith (2001) deterministic case `∈ 1:5`
  (I: none; II: restricted intercept; III: unrestricted intercept; IV: unrestricted
  intercept + restricted trend; V: unrestricted intercept + trend). `case` sets which
  deterministics enter and which bounds table [`test_bounds`](@ref) uses.
- `xnames::Union{Nothing,Vector{String}}=nothing`, `yname::AbstractString="y"` — labels for display.
- `collinearity::Symbol=:omit` — collinearity handling for the levels design matrix (`:omit` to drop linearly dependent columns or `:error` to throw).
- `dates::Union{Nothing,Vector{String}}=nothing` — optional date labels of length `N` aligned with `y`.

# Returns
`ARDLModel{T}` (`T = float(eltype(y))`) carrying the OLS coefficients/vcov, residuals,
information criteria, the coefficient-block bookkeeping, and a cached long-run block.

# References
- Pesaran, M. H., Shin, Y. & Smith, R. J. (2001). *Journal of Applied Econometrics* 16, 289–326.
"""
function estimate_ardl(y::AbstractVector{T}, X::AbstractMatrix{T};
                       p::Union{Symbol,Integer}=:auto,
                       q::Union{Symbol,Integer,AbstractVector}=:auto,
                       max_p::Int=4, max_q::Int=4, ic::Symbol=:aic,
                       case::Int=3,
                       xnames::Union{Nothing,Vector{String}}=nothing,
                       yname::AbstractString="y",
                       collinearity::Symbol=:omit,
                       dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    collinearity in (:omit, :error) || throw(ArgumentError(
        "estimate_ardl: collinearity must be :omit or :error, got :$collinearity."))
    _validate_data(y, "y")
    _validate_data(X, "X")
    N, k = size(X)
    k >= 1 || throw(ArgumentError("X must have at least one regressor column"))
    length(y) == N || throw(ArgumentError("y has length $(length(y)); X has $N rows"))
    dates !== nothing && length(dates) != N && throw(ArgumentError(
        "dates length ($(length(dates))) must equal sample length ($N)"))
    (1 <= case <= 5) || throw(ArgumentError("case must be in 1:5; got $case"))
    ic in (:aic, :bic) || throw(ArgumentError("ic must be :aic or :bic; got :$ic"))
    max_p >= 1 || throw(ArgumentError("max_p must be ≥ 1"))
    max_q >= 0 || throw(ArgumentError("max_q must be ≥ 0"))
    vnames = xnames === nothing ? ["x$j" for j in 1:k] : xnames
    length(vnames) == k || throw(ArgumentError("xnames must have length $k"))
    yn = String(yname)

    # ---- resolve (p, q) ----
    selected = (p === :auto) || (q === :auto)
    pp::Int = 0
    qq::Vector{Int} = Int[]
    if selected
        p_range = if p === :auto
            1:max_p
        else
            pf = Int(p)
            pf >= 1 || throw(ArgumentError("p must be ≥ 1; got $pf"))
            pf:pf
        end
        q_ranges = if q === :auto
            fill(0:max_q, k)
        else
            qf = q isa Integer ? fill(Int(q), k) : collect(Int, q)
            length(qf) == k || throw(ArgumentError("q must have length $k; got $(length(qf))"))
            all(>=(0), qf) || throw(ArgumentError("every q must be ≥ 0"))
            UnitRange{Int}[qi:qi for qi in qf]
        end
        pp, qq = _ardl_grid(y, X, p_range, q_ranges, case, ic; xnames=vnames, yname=yn)
    else
        pp = Int(p)
        qq = q isa Integer ? fill(Int(q), k) : collect(Int, q)
    end
    pp >= 1 || throw(ArgumentError("p must be ≥ 1; got $pp"))
    length(qq) == k || throw(ArgumentError("q must have length $k; got $(length(qq))"))
    all(>=(0), qq) || throw(ArgumentError("every q must be ≥ 0"))

    # ---- final fit on the SELECTED model's own effective sample ----
    L = max(pp, maximum(qq))
    row_start = L + 1
    row_start <= N || throw(ArgumentError("effective sample empty: need N > $(L)"))
    Xd, yeff, ar_idx, x_idx, det_idx, intercept_col, trend_col, names =
        _ardl_design(y, X, pp, qq, case; row_start=row_start, xnames=vnames, yname=yn)
    n, K = size(Xd)
    keep_mask, omit_names, cond_est = _resolve_collinearity(Xd, names, collinearity;
                                                            caller="estimate_ardl")
    k_eff = count(keep_mask)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_ardl: all design columns are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omit_names))
    n > k_eff || throw(ArgumentError("effective sample ($n) ≤ #coefficients ($k_eff); reduce lags"))

    coef, vcov, resid, fitted, ssr, sigma2 = _ardl_ols(Xd, yeff; keep_mask=keep_mask)
    ll, aic, bic = _ardl_ic(ssr, n, k_eff)
    omitted = collect(.!keep_mask)

    dts = dates === nothing ? nothing : copy(dates)
    lr = _compute_long_run(coef, vcov, K, ar_idx, x_idx, vnames)
    return ARDLModel{T}(yeff, Xd, coef, vcov, resid, fitted, pp, qq, case,
                        _case_trend(case), ssr, sigma2, ll, aic, bic, n, K,
                        ar_idx, x_idx, det_idx, intercept_col, trend_col,
                        names, vnames, yn, selected, ic, lr, omitted, dts)
end

# Integer / mixed-eltype convenience
estimate_ardl(y::AbstractVector, X::AbstractMatrix; kwargs...) =
    estimate_ardl(float.(collect(y)), float.(collect(X)); kwargs...)
estimate_ardl(y::AbstractVector, x::AbstractVector; kwargs...) =
    estimate_ardl(y, reshape(collect(x), :, 1); kwargs...)

# =============================================================================
# Long-run coefficients (delta method)
# =============================================================================

"""Compute the long-run block θ_j = (Σ_ℓ β_{jℓ})/(1 − Σ_i φ_i) with delta-method SEs."""
function _compute_long_run(b::AbstractVector{T}, V::AbstractMatrix{T}, K::Int,
                           ar_idx::Vector{Int}, x_idx::Vector{Vector{Int}},
                           xnames::Vector{String}) where {T<:AbstractFloat}
    denom = one(T) - sum(@view b[ar_idx])             # 1 − Σφ  (= −α, positive when stable)
    k = length(x_idx)
    theta = zeros(T, k)
    se = zeros(T, k)
    for j in 1:k
        num = sum(@view b[x_idx[j]])                  # Σ_ℓ β_{jℓ}
        theta[j] = num / denom
        # Jacobian g of θ_j w.r.t. the full coefficient vector.
        g = zeros(T, K)
        for c in x_idx[j]
            g[c] = one(T) / denom                     # ∂θ/∂β_{jℓ}
        end
        for c in ar_idx
            g[c] = num / denom^2                      # ∂θ/∂φ_i = num/denom²
        end
        var_j = dot(g, V * g)
        se[j] = sqrt(max(var_j, zero(T)))
    end
    return ARDLLongRun{T}(theta, se, denom, copy(xnames))
end

_compute_long_run(m::ARDLModel{T}) where {T<:AbstractFloat} =
    _compute_long_run(m.coef, m.vcov, m.K, m.ar_idx, m.x_idx, m.xnames)

"""
    long_run(m::ARDLModel) -> ARDLLongRun

Long-run (level) multipliers `θ̂_j = (Σ_ℓ β̂_{jℓ}) / (1 − Σ_i φ̂_i)` with
delta-method standard errors from the OLS variance matrix. The denominator
`1 − Σφ̂` is the negative of the error-correction speed of adjustment; a value
near zero (a near-unit-root `y`) inflates the multipliers and their SEs.
"""
long_run(m::ARDLModel) = m.longrun === nothing ? _compute_long_run(m) : m.longrun

# =============================================================================
# Conditional error-correction (ECM) re-parameterisation
# =============================================================================

"""
    ecm_form(m::ARDLModel) -> NamedTuple

Recover the conditional error-correction re-parameterisation of the levels ARDL
without re-fitting (the ECM is an exact linear map of the levels model, so the
fit is identical). Returns the speed of adjustment `alpha = Σφ̂ − 1` (the
coefficient on `y_{t-1}` in the ECM form) with its standard error and `t`-ratio,
and the long-run level term.

# Returned fields
- `alpha::T`, `alpha_se::T`, `alpha_t::T`: speed of adjustment and its `t`-ratio.
- `longrun::ARDLLongRun`: the cached long-run block.
"""
function ecm_form(m::ARDLModel{T}) where {T<:AbstractFloat}
    b = m.coef
    V = m.vcov
    # α = Σφ − 1, a linear functional r'b − 1 with r = indicator of AR columns.
    r = zeros(T, m.K)
    for c in m.ar_idx
        r[c] = one(T)
    end
    alpha = dot(r, b) - one(T)
    alpha_se = sqrt(max(dot(r, V * r), zero(T)))
    alpha_t = alpha / alpha_se
    (alpha=alpha, alpha_se=alpha_se, alpha_t=alpha_t, longrun=long_run(m))
end

# =============================================================================
# StatsAPI interface
# =============================================================================

StatsAPI.coef(m::ARDLModel) = m.coef
StatsAPI.vcov(m::ARDLModel) = m.vcov
StatsAPI.residuals(m::ARDLModel) = m.residuals
StatsAPI.predict(m::ARDLModel) = m.fitted
StatsAPI.nobs(m::ARDLModel) = m.n
StatsAPI.dof(m::ARDLModel) = (isempty(m.omitted) ? m.K : count(.!m.omitted)) + 1
StatsAPI.dof_residual(m::ARDLModel) = m.n - (isempty(m.omitted) ? m.K : count(.!m.omitted))
StatsAPI.loglikelihood(m::ARDLModel) = m.loglik
StatsAPI.aic(m::ARDLModel) = m.aic
StatsAPI.bic(m::ARDLModel) = m.bic
StatsAPI.islinear(::ARDLModel) = true
StatsAPI.stderror(m::ARDLModel) = _safe_diag_se(m.vcov)

# =============================================================================
# Display
# =============================================================================

const _ARDL_CASE_DESC = Dict(
    1 => "I — no intercept, no trend",
    2 => "II — restricted intercept, no trend",
    3 => "III — unrestricted intercept, no trend",
    4 => "IV — unrestricted intercept, restricted trend",
    5 => "V — unrestricted intercept + trend",
)

function Base.show(io::IO, m::ARDLModel{T}) where {T}
    qstr = join(m.q, ", ")
    L = max(m.p, isempty(m.q) ? 0 : maximum(m.q))
    T_raw = m.n + L
    sample_span = if m.dates !== nothing && length(m.dates) >= T_raw
        "$(m.dates[L + 1]) – $(m.dates[T_raw])"
    elseif m.dates !== nothing && length(m.dates) >= m.n && m.n > 0
        "$(m.dates[1]) – $(m.dates[m.n])"
    else
        "$(L + 1) – $(T_raw)"
    end
    left = Pair[
        "Dependent variable"    => m.yname,
        "Regressors"            => join(m.xnames, ", "),
        "Case"                  => get(_ARDL_CASE_DESC, m.case, string(m.case)),
        "Selection"             => m.selected ? uppercase(string(m.ic)) * " grid" : "fixed",
        "Sample (adjusted)"     => sample_span,
        "Included observations" => m.n,
        "Coefficients"          => (isempty(m.omitted) ? m.K : count(.!m.omitted)),
    ]
    right = Pair[
        "σ̂²"             => _fmt(m.sigma2),
        "Log-likelihood" => _fmt(m.loglik; digits=2),
        "AIC"            => _fmt(m.aic; digits=2),
        "BIC"            => _fmt(m.bic; digits=2),
    ]
    _estimation_header(io, "ARDL($(m.p); $(qstr)) Model", left, right)

    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Coefficients (levels form)", m.coefnames, m.coef, stderror(m);
                dist=:t, dof_r=max(dof_residual(m), 1), level=lv,
                omitted_rows=isempty(m.omitted) ? nothing : findall(m.omitted))

    lr = long_run(m)
    _coef_table(io, "Long-run coefficients", lr.varnames, lr.theta, lr.se;
                dist=:z, level=lv)

    ecm = ecm_form(m)
    ecm_data = Any[
        "Speed of adj. α (EC1)"    _fmt(ecm.alpha);
        "  Std.Err."               _fmt(ecm.alpha_se);
        "  t-ratio"                _fmt(ecm.alpha_t);
        "1 − Σφ̂ (long-run denom.)" _fmt(lr.denom)
    ]
    _pretty_table(io, ecm_data; title="Error-correction form",
                  column_labels=["", "Value"], alignment=[:l, :r])
    _sig_legend(io)
end

"""
    report(m::ARDLModel; conf_level=default_ci_level(m))

Print the ARDL specification, the levels-form coefficient table, the long-run
coefficients with delta-method standard errors, and the error-correction summary
(speed of adjustment α).
"""
report(m::ARDLModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::ARDLModel; conf_level::Real=default_ci_level(m)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m); nothing)
