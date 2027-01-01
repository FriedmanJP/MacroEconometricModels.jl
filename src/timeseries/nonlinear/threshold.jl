# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Two-regime threshold least squares, SETAR, Hansen (1996) linearity test and
Hansen (2000) threshold confidence interval.

References
- Tong, H. (1990). *Non-linear Time Series: A Dynamical System Approach.*
- Hansen, B. E. (1996). Inference when a nuisance parameter is not identified
  under the null hypothesis. *Econometrica* 64(2), 413–430.
- Hansen, B. E. (2000). Sample splitting and threshold estimation.
  *Econometrica* 68(3), 575–603.
"""

# =============================================================================
# OLS helpers
# =============================================================================

"""
    _ols_fit(y, X) -> (β, resid, ssr, XtX_inv)

Plain OLS via the normal equations with a robust inverse. Returns coefficients,
residuals, sum of squared residuals, and `(X'X)⁻¹`.
"""
function _ols_fit(y::AbstractVector{T}, X::AbstractMatrix{T}) where {T<:AbstractFloat}
    XtX = Symmetric(X' * X)
    XtX_inv = robust_inv(XtX; silent=true)
    beta = XtX_inv * (X' * y)
    resid = y .- X * beta
    ssr = dot(resid, resid)
    return beta, resid, ssr, Matrix{T}(XtX_inv)
end

# =============================================================================
# Threshold grid over the order statistics of q
# =============================================================================

"""
    _threshold_grid(q, trim) -> Vector

Candidate threshold values: the sorted unique values of `q` lying strictly
between the `trim` and `1−trim` sample quantiles. Searching the order statistics
of `q` (rather than an even grid) hits every distinct sample split and never
wastes a point on a split that reproduces a neighbour.
"""
function _threshold_grid(q::AbstractVector{T}, trim::Real) where {T<:AbstractFloat}
    (0 < trim < 0.5) || throw(ArgumentError("trim must satisfy 0 < trim < 0.5; got $trim."))
    qs = sort(q)
    n = length(qs)
    lo = qs[max(1, floor(Int, trim * n))]
    hi = qs[min(n, ceil(Int, (1 - trim) * n))]
    cand = unique(qs)
    # Keep candidates in [lo, hi); a candidate γ splits into {q ≤ γ} and {q > γ},
    # so the largest value is dropped (it would put every observation in regime 1).
    grid = T[g for g in cand if lo <= g <= hi && g < qs[end]]
    isempty(grid) && throw(ArgumentError(
        "Empty threshold grid — increase the sample size or decrease `trim`."))
    return grid
end

# =============================================================================
# Concentrated SSR at a single threshold
# =============================================================================

# Fast zero-allocation quadratic form v' * M * v for small k × k matrices.
@inline function _quad_form(M::Matrix{T}, v::Vector{T}) where {T<:AbstractFloat}
    k = length(v)
    acc = zero(T)
    @inbounds for j in 1:k
        vj = v[j]
        s = zero(T)
        for i in 1:k
            s += M[i, j] * v[i]
        end
        acc += vj * s
    end
    return acc
end

# Compute split-sample concentrated SSRs across all candidate thresholds in `grid`
# in O(n log n + n k² + G k³) using a single sort by `q` and prefix/suffix Gram sums
# on the restricted OLS residuals `ê₀` (immune to large-mean cancellation).
function _grid_split_ssrs(yv::AbstractVector{T}, Xm::AbstractMatrix{T},
                          qv::AbstractVector{T}, grid::AbstractVector{T};
                          min_obs::Int) where {T<:AbstractFloat}
    n, k = size(Xm)
    G = length(grid)
    ssrs = fill(T(Inf), G)
    G == 0 && return ssrs

    _, resid0, ssr0, _ = _ols_fit(yv, Xm)
    perm = sortperm(qv)
    qs = qv[perm]
    e0s = resid0[perm]
    Xs_T = Matrix{T}(Xm[perm, :]')   # k × n (column t is x_t)

    g_ord = issorted(grid) ? nothing : sortperm(grid)
    valid_pos = Int[]
    valid_cuts = Int[]
    sizehint!(valid_pos, G)
    sizehint!(valid_cuts, G)
    c_ptr = 0
    @inbounds for idx in 1:G
        gi = g_ord === nothing ? idx : g_ord[idx]
        g = grid[gi]
        while c_ptr < n && qs[c_ptr + 1] <= g
            c_ptr += 1
        end
        if c_ptr >= min_obs && (n - c_ptr) >= min_obs
            push!(valid_pos, gi)
            push!(valid_cuts, c_ptr)
        end
    end
    n_valid = length(valid_cuts)
    n_valid == 0 && return ssrs

    A1_list = Vector{Matrix{T}}(undef, n_valid)
    g1_list = Vector{Vector{T}}(undef, n_valid)
    A_run = zeros(T, k, k)
    g_run = zeros(T, k)
    m_ptr = 1
    @inbounds for t in 1:n
        et = e0s[t]
        for j in 1:k
            xj = Xs_T[j, t]
            g_run[j] += xj * et
            for i in 1:k
                A_run[i, j] += Xs_T[i, t] * xj
            end
        end
        while m_ptr <= n_valid && valid_cuts[m_ptr] == t
            A1_list[m_ptr] = copy(A_run)
            g1_list[m_ptr] = copy(g_run)
            m_ptr += 1
        end
        m_ptr > n_valid && break
    end

    A2_list = Vector{Matrix{T}}(undef, n_valid)
    g2_list = Vector{Vector{T}}(undef, n_valid)
    fill!(A_run, zero(T))
    fill!(g_run, zero(T))
    m_ptr = n_valid
    @inbounds for t in n:-1:1
        while m_ptr >= 1 && valid_cuts[m_ptr] == t
            A2_list[m_ptr] = copy(A_run)
            g2_list[m_ptr] = copy(g_run)
            m_ptr -= 1
        end
        m_ptr < 1 && break
        et = e0s[t]
        for j in 1:k
            xj = Xs_T[j, t]
            g_run[j] += xj * et
            for i in 1:k
                A_run[i, j] += Xs_T[i, t] * xj
            end
        end
    end

    for m in 1:n_valid
        A1_inv = Matrix{T}(robust_inv(Symmetric(A1_list[m]); silent=true))
        A2_inv = Matrix{T}(robust_inv(Symmetric(A2_list[m]); silent=true))
        gain = _quad_form(A1_inv, g1_list[m]) + _quad_form(A2_inv, g2_list[m])
        ssrs[valid_pos[m]] = max(ssr0 - gain, zero(T))
    end
    return ssrs
end

"""
    _split_ssr(y, X, q, γ; min_obs) -> (ssr, mask1, ok)

Split the sample at `γ` (`mask1 = q .≤ γ`), fit both regime OLS problems, and
return the pooled SSR. `ok=false` flags a rank-deficient split (a regime with
fewer than `min_obs` observations), in which case `ssr = Inf`.
"""
function _split_ssr(y::AbstractVector{T}, X::AbstractMatrix{T}, q::AbstractVector{T},
                    gamma::T; min_obs::Int) where {T<:AbstractFloat}
    mask1 = q .<= gamma
    n1 = count(mask1)
    n2 = length(q) - n1
    if n1 < min_obs || n2 < min_obs
        return T(Inf), mask1, false
    end
    _, _, ssr1, _ = _ols_fit(y[mask1], X[mask1, :])
    mask2 = .!mask1
    _, _, ssr2, _ = _ols_fit(y[mask2], X[mask2, :])
    return ssr1 + ssr2, mask1, true
end

# =============================================================================
# Two-regime threshold least squares
# =============================================================================

"""
    estimate_threshold(y, X, q; trim=0.15, linearity=true, n_boot=1000,
                       conf_level=DEFAULT_CI_MACRO, het=false,
                       rng=Random.default_rng(), seed=nothing, xnames=nothing,
                       qname="q", p=0, d=0, is_setar=false)

Estimate a two-regime threshold regression by conditional least squares.

The model is `yₜ = Xₜ'β₁·1{qₜ ≤ γ} + Xₜ'β₂·1{qₜ > γ} + uₜ`. The threshold γ is
chosen by grid search over the trimmed order statistics of `q`, minimising the
concentrated SSR `S(γ) = SSR₁(γ) + SSR₂(γ)`; each regime is then fit by OLS.

# Arguments
- `y::AbstractVector`: dependent variable.
- `X::AbstractMatrix`: `n × k` regressor matrix (include an intercept column).
- `q::AbstractVector`: threshold variable (length `n`).

# Keyword Arguments
- `trim::Real=0.15`: fraction of extreme `q` values excluded from the γ grid.
- `linearity::Bool=true`: run [`test_hansen_linearity`](@ref) and attach the result.
- `n_boot::Int=1000`: bootstrap replications for the linearity test.
- `conf_level::Real=DEFAULT_CI_MACRO`: confidence level in `(0, 1)` for the Hansen (2000) threshold CI.
- `het::Bool=false`: heteroskedasticity-correct the threshold CI.
- `rng::Random.AbstractRNG=Random.default_rng()`: random number generator for the linearity bootstrap.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed for reproducible bootstrap draws.
- `xnames::Union{Nothing,Vector{String}}=nothing`: optional regressor labels (defaults to `["x1", ..., "xk"]`).
- `qname::String="q"`: display label for the threshold variable.
- `p::Int=0`: autoregressive order metadata (`0` for generic threshold regression; set by [`estimate_setar`](@ref)).
- `d::Int=0`: threshold delay metadata (`0` for generic threshold regression; set by [`estimate_setar`](@ref)).
- `is_setar::Bool=false`: whether this model represents a SETAR specification.
- `y_history::AbstractVector=Float64[]`: optional full unlagged dependent series retained for SETAR multi-step forecasting.

Returns a [`ThresholdModel`](@ref).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_threshold(y::AbstractVector, X::AbstractMatrix, q::AbstractVector;
                            trim::Real=0.15, linearity::Bool=true, n_boot::Int=1000,
                            conf_level::Real=DEFAULT_CI_MACRO, het::Bool=false,
                            rng::Random.AbstractRNG=Random.default_rng(),
                            seed::Union{Integer,Nothing}=nothing,
                            xnames::Union{Nothing,Vector{String}}=nothing,
                            qname::String="q",
                            p::Int=0, d::Int=0, is_setar::Bool=false,
                            y_history::AbstractVector=Float64[],
                            dates::Union{Nothing,AbstractVector}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    lv = _validate_conf_level(conf_level)
    _validate_data(y, "y")
    _validate_data(X, "X")
    _validate_data(q, "q")
    linearity && n_boot < 1 && throw(ArgumentError("n_boot must be ≥ 1; got $n_boot."))
    T = float(promote_type(eltype(y), eltype(X), eltype(q)))
    yv = Vector{T}(y)
    Xm = Matrix{T}(X)
    qv = Vector{T}(q)
    n, k = size(Xm)
    (length(yv) == n == length(qv)) ||
        throw(DimensionMismatch("y, X rows and q must have matching length."))

    min_obs = k + 1
    grid = _threshold_grid(qv, trim)
    (n >= 2 * min_obs) || throw(ArgumentError(
        "Sample too small: need at least $(2*min_obs) observations for two $(k)-regressor regimes."))

    # Grid search for the SSR-minimising threshold (O(n k² + G k³) prefix/suffix Gram sums).
    grid_ssrs = _grid_split_ssrs(yv, Xm, qv, grid; min_obs=min_obs)
    best_idx = argmin(grid_ssrs)
    best_ssr = grid_ssrs[best_idx]
    best_gamma = grid[best_idx]
    isfinite(best_ssr) || throw(ArgumentError(
        "No admissible threshold split (every candidate leaves a rank-deficient regime); " *
        "decrease `trim` or supply more data."))

    # Per-regime OLS at γ̂.
    mask1 = qv .<= best_gamma
    mask2 = .!mask1
    n1 = count(mask1); n2 = count(mask2)
    beta1, resid1, ssr1, XtXinv1 = _ols_fit(yv[mask1], Xm[mask1, :])
    beta2, resid2, ssr2, XtXinv2 = _ols_fit(yv[mask2], Xm[mask2, :])

    # Classical per-regime standard errors.
    s2_1 = ssr1 / max(n1 - k, 1)
    s2_2 = ssr2 / max(n2 - k, 1)
    se1 = sqrt.(max.(s2_1 .* diag(XtXinv1), zero(T)))
    se2 = sqrt.(max.(s2_2 .* diag(XtXinv2), zero(T)))

    # Pooled residuals in the original observation order.
    resid = zeros(T, n)
    resid[mask1] .= resid1
    resid[mask2] .= resid2
    ssr = ssr1 + ssr2
    sigma2 = ssr / n

    # Information criteria: npar = 2k regime coefficients + 1 threshold + 1 variance σ².
    npar = 2 * k + 2
    sigma2_safe = max(sigma2, floatmin(T))
    loglik = -T(n) / 2 * (log(T(2π)) + log(sigma2_safe)) - ssr / (2 * sigma2_safe)
    aic = -2 * loglik + 2 * npar
    bic = -2 * loglik + log(T(n)) * npar

    # Hansen (2000) threshold confidence interval (reusing grid_ssrs directly).
    gamma_ci = _hansen2000_ci(yv, Xm, qv, grid, best_gamma, ssr, beta1, beta2, resid;
                              level=lv, het=het, ssr_grid=grid_ssrs)

    # Hansen (1996) linearity test.
    lin = linearity ?
        test_hansen_linearity(yv, Xm, qv; trim=T(trim), n_boot=n_boot, rng=rng) : nothing

    xn = xnames === nothing ? ["x$i" for i in 1:k] : xnames
    yh = isempty(y_history) ? T[] : Vector{T}(y_history)

    result = ThresholdModel{T}(yv, Xm, qv, best_gamma, gamma_ci, T(lv),
        beta1, beta2, se1, se2, mask1, ssr1, ssr2, ssr, sigma2, resid,
        n, k, n1, n2, p, d, is_setar, aic, bic, xn, qname, T(trim), lin;
        y_history=yh)
    if dates !== nothing
        result = _with_dates(result, _coerce_model_dates(dates))
    end
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_boot" => n_boot, "trim" => Float64(trim),
                                  "conf_level" => Float64(lv), "het" => het)))
end

# =============================================================================
# SETAR
# =============================================================================

"""
    estimate_setar(y, p; d=1, trim=0.15, linearity=true, n_boot=1000,
                   conf_level=DEFAULT_CI_MACRO, het=false, seed=nothing,
                   rng=Random.default_rng())

Estimate a two-regime self-exciting threshold autoregression, SETAR(2; p, p).

Sets `qₜ = y_{t−d}` and `Xₜ = [1, y_{t−1}, …, y_{t−p}]`, then calls
[`estimate_threshold`](@ref). If `d` is a range (or `:auto`, meaning `1:p`), the
delay is selected jointly with γ by minimising the pooled SSR over the `(d, γ)`
grid; the selected `d` is stored in the returned model.

# Arguments
- `y::AbstractVector`: the series.
- `p::Int`: autoregressive order (per regime).

# Keyword Arguments
- `d=1`: threshold delay — an `Int`, an `AbstractRange`, or `:auto` (searches `1:p`).
- `trim::Real=0.15`: fraction of extreme threshold values excluded from the γ grid.
- `linearity::Bool=true`: run [`test_hansen_linearity`](@ref) and attach the result.
- `n_boot::Int=1000`: bootstrap replications for the linearity test.
- `conf_level::Real=DEFAULT_CI_MACRO`: confidence level in `(0, 1)` for the Hansen (2000) threshold CI.
- `het::Bool=false`: heteroskedasticity-correct the threshold CI.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed for reproducible bootstrap draws.
- `rng::Random.AbstractRNG=Random.default_rng()`: random number generator for the linearity bootstrap.

Returns a [`ThresholdModel`](@ref) with `is_setar = true`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_setar(y::AbstractVector, p::Int; d=1,
                        trim::Real=0.15, linearity::Bool=true, n_boot::Int=1000,
                        conf_level::Real=DEFAULT_CI_MACRO, het::Bool=false,
                        seed::Union{Integer,Nothing}=nothing,
                        rng::Random.AbstractRNG=Random.default_rng(),
                        dates::Union{Nothing,AbstractVector}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    lv = _validate_conf_level(conf_level)
    _validate_data(y, "y")
    p >= 1 || throw(ArgumentError("SETAR order p must be ≥ 1; got $p."))
    Tf = float(eltype(y))
    yv = Vector{Tf}(y)

    delays = if d === :auto
        1:p
    elseif d isa AbstractRange
        d
    elseif d isa Integer
        d:d
    else
        throw(ArgumentError("d must be an Int, an AbstractRange, or :auto; got $(typeof(d))."))
    end
    all(dd -> dd >= 1, delays) || throw(ArgumentError("all delays must be ≥ 1."))

    # Select the delay by minimising the concentrated SSR of the threshold fit,
    # over a common effective sample (t > max(p, dmax)) so SSRs are comparable.
    m0 = max(p, maximum(delays))
    n_full = length(yv)
    (n_full > m0 + 2 * (p + 2)) || throw(ArgumentError(
        "Series too short for SETAR(p=$p): need more than $(m0 + 2*(p+2)) observations."))

    best_d = first(delays)
    best_ssr = Tf(Inf)
    if length(delays) > 1
        for dd in delays
            yy, XX, qq = _setar_design(yv, p, dd, m0)
            grid = _threshold_grid(qq, trim)
            min_obs = size(XX, 2) + 1
            s_min = minimum(_grid_split_ssrs(yy, XX, qq, grid; min_obs=min_obs))
            if s_min < best_ssr
                best_ssr = s_min
                best_d = dd
            end
        end
    else
        best_d = first(delays)
    end

    yy, XX, qq = _setar_design(yv, p, best_d, m0)
    xn = vcat("const", ["y[t-$i]" for i in 1:p])
    # Retain full m0 = max(p, maximum(delays)) trailing observations so both forecasting
    # and Base.show's Sample (adjusted) span reflect the true dropped sample (EMP-067).
    y_hist = yv[(end - m0 + 1):end]
    return estimate_threshold(yy, XX, qq; trim=trim, linearity=linearity, n_boot=n_boot,
                              conf_level=lv, het=het, rng=rng, seed=seed,
                              xnames=xn, qname="y[t-$best_d]",
                              p=p, d=best_d, is_setar=true, y_history=y_hist, dates=dates)
end

"""
    _setar_design(y, p, d, m0) -> (y_eff, X, q)

Build the SETAR regression design over the effective sample `t = m0+1 … T`:
dependent `yₜ`, regressors `[1, y_{t−1}, …, y_{t−p}]`, threshold `y_{t−d}`.
"""
function _setar_design(y::AbstractVector{T}, p::Int, d::Int, m0::Int) where {T<:AbstractFloat}
    n = length(y)
    idx = (m0 + 1):n
    m = length(idx)
    y_eff = y[idx]
    X = Matrix{T}(undef, m, p + 1)
    X[:, 1] .= one(T)
    for j in 1:p
        X[:, j + 1] .= y[idx .- j]
    end
    q = y[idx .- d]
    return y_eff, X, q
end

# =============================================================================
# Hansen (1996) linearity test (fixed-regressor bootstrap)
# =============================================================================

"""
    test_hansen_linearity(y, X, q; trim=0.15, n_boot=1000, seed=nothing,
                          rng=Random.default_rng())

Hansen's (1996) sup-LM / sup-Wald test of linearity against a two-regime
threshold alternative, testing H₀: β₁ = β₂.

The heteroskedasticity-robust LM statistic at threshold γ is
`LM(γ) = S(γ)' V(γ)⁻¹ S(γ)`, where `S(γ) = Z(γ)'ê` is the score of the regime
interaction `Z(γ) = X ⊙ 1{q ≤ γ}` evaluated at the linear-model residuals `ê`,
and `V(γ)` is the White heteroskedasticity-robust score variance. The Wald
statistic is `n·(S₀ − S(γ))/S(γ)`, the split-sample F. Both are maximised over
the trimmed γ grid.

Because γ is unidentified under H₀ (the Davies problem), p-values are computed by
the **fixed-regressor bootstrap** of Hansen (1996): draw iid `N(0,1)` weights
`e*ₜ`, form the simulated score `S*(γ) = Z(γ)'(ê ⊙ e*)`, recompute the sup
statistics over the grid, and report the exceedance frequency across `n_boot`
replications.

# Arguments
- `y::AbstractVector`: dependent variable.
- `X::AbstractMatrix`: `n × k` regressor matrix.
- `q::AbstractVector`: threshold variable (length `n`).

# Keyword Arguments
- `trim::Real=0.15`: trimming fraction for the candidate γ grid.
- `n_boot::Int=1000`: number of fixed-regressor bootstrap replications.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed for reproducible bootstrap draws.
- `rng::Random.AbstractRNG=Random.default_rng()`: random number generator for the bootstrap.

Returns a [`HansenLinearityTest`](@ref).
"""
function test_hansen_linearity(y::AbstractVector, X::AbstractMatrix, q::AbstractVector;
                               trim::Real=0.15, n_boot::Int=1000,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::Random.AbstractRNG=Random.default_rng())
    rng = _resolve_repro_rng(rng, seed)
    _validate_data(y, "y")
    _validate_data(X, "X")
    _validate_data(q, "q")
    n_boot >= 1 || throw(ArgumentError("n_boot must be ≥ 1; got $n_boot."))
    T = float(promote_type(eltype(y), eltype(X), eltype(q)))
    yv = Vector{T}(y)
    Xm = Matrix{T}(X)
    qv = Vector{T}(q)
    n, k = size(Xm)
    (length(yv) == n == length(qv)) ||
        throw(DimensionMismatch("y, X rows and q must have matching length."))
    n > k || throw(ArgumentError("Need more observations ($n) than regressors ($k)."))

    # Restricted (linear) fit: residuals ê and restricted SSR S₀.
    _, resid0, ssr0, XtX_inv = _ols_fit(yv, Xm)

    grid = _threshold_grid(qv, trim)
    min_obs = k + 1
    G = length(grid)

    # Sort (X, ê₀) ONCE by q so every threshold split {q ≤ γ} is a contiguous prefix 1:cut.
    perm = sortperm(qv)
    qs = qv[perm]
    e0s = resid0[perm]
    Xs_T = Matrix{T}(Xm[perm, :]')   # k × n (column t is x_t in sorted order)

    g_ord = issorted(grid) ? nothing : sortperm(grid)
    valid_pos = Int[]
    valid_cuts = Int[]
    sizehint!(valid_pos, G)
    sizehint!(valid_cuts, G)
    c_ptr = 0
    @inbounds for idx in 1:G
        gi = g_ord === nothing ? idx : g_ord[idx]
        g = grid[gi]
        while c_ptr < n && qs[c_ptr + 1] <= g
            c_ptr += 1
        end
        if c_ptr >= min_obs && (n - c_ptr) >= min_obs
            push!(valid_pos, gi)
            push!(valid_cuts, c_ptr)
        end
    end
    n_valid = length(valid_cuts)
    n_valid > 0 || throw(ArgumentError("No admissible threshold split for the linearity test."))

    # Single O(n k²) prefix pass for regime 1: A₁ = X₁'X₁, B₁ = (X₁ ⊙ ê₁)'(X₁ ⊙ ê₁), g₁ = X₁'ê₁.
    A1_list = Vector{Matrix{T}}(undef, n_valid)
    B1_list = Vector{Matrix{T}}(undef, n_valid)
    g1_e0_list = Vector{Vector{T}}(undef, n_valid)
    A_run = zeros(T, k, k)
    B_run = zeros(T, k, k)
    g_run = zeros(T, k)
    m_ptr = 1
    @inbounds for t in 1:n
        et = e0s[t]
        et2 = et * et
        for j in 1:k
            xj = Xs_T[j, t]
            g_run[j] += xj * et
            for i in 1:k
                xij = Xs_T[i, t] * xj
                A_run[i, j] += xij
                B_run[i, j] += et2 * xij
            end
        end
        while m_ptr <= n_valid && valid_cuts[m_ptr] == t
            A1_list[m_ptr] = copy(A_run)
            B1_list[m_ptr] = copy(B_run)
            g1_e0_list[m_ptr] = copy(g_run)
            m_ptr += 1
        end
    end
    g_tot_e0 = copy(g_run)

    # Single O(n k²) suffix pass for regime 2: A₂ = X₂'X₂, B₂ = (X₂ ⊙ ê₂)'(X₂ ⊙ ê₂), g₂ = X₂'ê₂.
    A2_list = Vector{Matrix{T}}(undef, n_valid)
    B2_list = Vector{Matrix{T}}(undef, n_valid)
    g2_e0_list = Vector{Vector{T}}(undef, n_valid)
    fill!(A_run, zero(T))
    fill!(B_run, zero(T))
    fill!(g_run, zero(T))
    m_ptr = n_valid
    @inbounds for t in n:-1:1
        while m_ptr >= 1 && valid_cuts[m_ptr] == t
            A2_list[m_ptr] = copy(A_run)
            B2_list[m_ptr] = copy(B_run)
            g2_e0_list[m_ptr] = copy(g_run)
            m_ptr -= 1
        end
        m_ptr < 1 && break
        et = e0s[t]
        et2 = et * et
        for j in 1:k
            xj = Xs_T[j, t]
            g_run[j] += xj * et
            for i in 1:k
                xij = Xs_T[i, t] * xj
                A_run[i, j] += xij
                B_run[i, j] += et2 * xij
            end
        end
    end

    # Precompute only k × k matrices per valid threshold (zero n × k Zstar matrices!).
    H_list = Vector{Matrix{T}}(undef, n_valid)
    Vinv_list = Vector{Matrix{T}}(undef, n_valid)
    A1_inv_list = Vector{Matrix{T}}(undef, n_valid)
    A2_inv_list = Vector{Matrix{T}}(undef, n_valid)
    obs_lm = Vector{T}(undef, n_valid)
    obs_wald = Vector{T}(undef, n_valid)
    Ik = Matrix{T}(I, k, k)
    for m in 1:n_valid
        H = XtX_inv * A1_list[m]
        H_list[m] = H
        ImH = Ik - H
        V = Symmetric(ImH' * B1_list[m] * ImH + H' * B2_list[m] * H)
        Vinv = Matrix{T}(robust_inv(V; silent=true))
        Vinv_list[m] = Vinv

        score_obs = g1_e0_list[m] - H' * g_tot_e0
        obs_lm[m] = _quad_form(Vinv, score_obs)

        A1_inv = Matrix{T}(robust_inv(Symmetric(A1_list[m]); silent=true))
        A2_inv = Matrix{T}(robust_inv(Symmetric(A2_list[m]); silent=true))
        A1_inv_list[m] = A1_inv
        A2_inv_list[m] = A2_inv

        gain_obs = _quad_form(A1_inv, g1_e0_list[m]) + _quad_form(A2_inv, g2_e0_list[m])
        s_obs = ssr0 - gain_obs
        obs_wald[m] = s_obs > zero(T) ? T(n) * gain_obs / s_obs : T(Inf)
    end

    sup_lm = maximum(obs_lm)
    sup_wald = maximum(obs_wald)
    gamma_sup = grid[valid_pos[argmax(obs_lm)]]

    # Fixed-regressor bootstrap in O(n k + G k²) per draw using a single prefix sum over sorted q.
    lm_flags = fill(false, n_boot)
    wald_flags = fill(false, n_boot)
    boot_seeds = rand(rng, UInt64, n_boot)
    nw = _should_thread() ? max(1, min(Threads.nthreads(), max(n_boot, 1))) : 1
    estar_bufs = [Vector{T}(undef, n) for _ in 1:nw]
    us_bufs = [Vector{T}(undef, n) for _ in 1:nw]
    gtot_bufs = [Vector{T}(undef, k) for _ in 1:nw]
    g1_bufs = [Vector{T}(undef, k) for _ in 1:nw]
    g2_bufs = [Vector{T}(undef, k) for _ in 1:nw]
    score_bufs = [Vector{T}(undef, k) for _ in 1:nw]
    n_T = T(n)

    _parallel_for_worksteal(n_boot; n_workers=nw) do r_idx, w
        local_rng = Random.Xoshiro(boot_seeds[r_idx])
        estar = estar_bufs[w]
        us = us_bufs[w]
        g_tot = gtot_bufs[w]
        g1 = g1_bufs[w]
        g2 = g2_bufs[w]
        score = score_bufs[w]

        Random.randn!(local_rng, estar)
        fill!(g_tot, zero(T))
        U_tot = zero(T)
        @inbounds for t in 1:n
            ut = e0s[t] * estar[perm[t]]
            us[t] = ut
            U_tot += ut * ut
            for j in 1:k
                g_tot[j] += Xs_T[j, t] * ut
            end
        end

        ssr0_b = U_tot - _quad_form(XtX_inv, g_tot)
        sup_lm_b = T(-Inf)
        sup_wald_b = T(-Inf)

        fill!(g1, zero(T))
        t_cur = 0
        @inbounds for m in 1:n_valid
            cut = valid_cuts[m]
            while t_cur < cut
                t_cur += 1
                ut = us[t_cur]
                for j in 1:k
                    g1[j] += Xs_T[j, t_cur] * ut
                end
            end

            # LM*(γ) = (g1 - H' g_tot)' Vinv (g1 - H' g_tot)
            H = H_list[m]
            for j in 1:k
                s = zero(T)
                for i in 1:k
                    s += H[i, j] * g_tot[i]
                end
                score[j] = g1[j] - s
            end
            lm_b = _quad_form(Vinv_list[m], score)
            lm_b > sup_lm_b && (sup_lm_b = lm_b)

            # Wald*(γ) = n (S₀* - S*(γ)) / S*(γ),  S*(γ) = u'u - g₁' A₁⁻¹ g₁ - g₂' A₂⁻¹ g₂
            for j in 1:k
                g2[j] = g_tot[j] - g1[j]
            end
            sb = U_tot - _quad_form(A1_inv_list[m], g1) - _quad_form(A2_inv_list[m], g2)
            wald_b = sb > zero(T) ? (n_T * (ssr0_b - sb) / sb) :
                     (ssr0_b > zero(T) ? T(Inf) : zero(T))
            wald_b > sup_wald_b && (sup_wald_b = wald_b)
        end
        lm_flags[r_idx] = sup_lm_b >= sup_lm
        wald_flags[r_idx] = sup_wald_b >= sup_wald
    end
    exceed_lm = count(lm_flags)
    exceed_wald = count(wald_flags)

    pval_lm = T(exceed_lm) / T(n_boot)
    pval_wald = T(exceed_wald) / T(n_boot)
    result = HansenLinearityTest{T}(sup_lm, sup_wald, pval_lm, pval_wald, gamma_sup,
                                    n_boot, T(trim), n_valid)
    return _with_manifest(result, capture_manifest(; seed=seed, rng=rng, data=(yv, Xm, qv),
        settings=Dict{String,Any}("n_boot" => n_boot, "trim" => Float64(trim))))
end

# =============================================================================
# Hansen (2000) threshold confidence interval
# =============================================================================

"""
    _hansen2000_ci(y, X, q, grid, γ̂, S_hat, β₁, β₂, resid; level, het) -> (lo, hi)

Confidence interval for the threshold γ by inverting the likelihood-ratio
statistic `LR(γ) = n·(S(γ) − S(γ̂))/S(γ̂)` (Hansen 2000, Theorem 1). The no-rejection region
is `{γ : LR(γ) ≤ c(level)}` with exact closed-form critical value
`c(level) = -2 ln(1 - √level)` for any `level ∈ (0, 1)`.

With `het=true` the statistic is scaled by an estimate `η̂²` of the
heteroskedasticity ratio at the threshold (Hansen 2000 §3.4), evaluated with a
Gaussian kernel in `q`; under homoskedasticity `η̂² ≈ 1`.
"""
function _hansen2000_ci(y::AbstractVector{T}, X::AbstractMatrix{T}, q::AbstractVector{T},
                        grid::AbstractVector{T}, gamma_hat::T, S_hat::T,
                        beta1::AbstractVector{T}, beta2::AbstractVector{T},
                        resid::AbstractVector{T};
                        level::Real=DEFAULT_CI_MACRO, het::Bool=false,
                        ssr_grid::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    n = length(y)
    crit = T(_hansen2000_crit(level))
    min_obs = size(X, 2) + 1

    # Optional heteroskedasticity scaling η̂² at the threshold.
    eta2 = one(T)
    if het
        eta2 = _hansen_eta2(X, q, gamma_hat, beta1, beta2, resid, S_hat / n)
    end

    ssrs = ssr_grid === nothing ? _grid_split_ssrs(y, X, q, grid; min_obs=min_obs) : ssr_grid
    lo = gamma_hat
    hi = gamma_hat
    @inbounds for gi in eachindex(grid)
        s = ssrs[gi]
        isfinite(s) || continue
        g = grid[gi]
        lr = T(n) * (s - S_hat) / S_hat / eta2
        if lr <= crit
            g < lo && (lo = g)
            g > hi && (hi = g)
        end
    end
    return (lo, hi)
end

"""
    _hansen_eta2(X, q, γ̂, β₁, β₂, resid, σ̂²) -> η̂²

Heteroskedasticity ratio `η² = (δ'V₁δ)/(σ² δ'Vδ)` (Hansen 2000, §3.4), with
`δ = β₁ − β₂`, `V = E[xx'|q=γ]`, `V₁ = E[xx'e²|q=γ]`, estimated by Gaussian-kernel
smoothing in `q` at `γ̂` (Silverman bandwidth). Equals 1 under homoskedasticity.
"""
function _hansen_eta2(X::AbstractMatrix{T}, q::AbstractVector{T}, gamma_hat::T,
                      beta1::AbstractVector{T}, beta2::AbstractVector{T},
                      resid::AbstractVector{T}, sigma2::T) where {T<:AbstractFloat}
    n = length(q)
    delta = beta1 .- beta2
    sq = std(q)
    h = T(1.06) * sq * T(n)^(-T(1) / T(5))   # Silverman rule of thumb
    h <= 0 && return one(T)
    u = (q .- gamma_hat) ./ h
    w = exp.(-u .^ 2 ./ 2)                    # unnormalised Gaussian kernel weights
    sw = sum(w)
    sw <= 0 && return one(T)
    # δ'V δ  and  δ'V₁ δ  as kernel-weighted averages of (x'δ)² and (x'δ)² e².
    xd = X * delta                            # n-vector
    num = zero(T); den = zero(T)
    @inbounds for t in 1:n
        c = w[t] * xd[t]^2
        den += c
        num += c * resid[t]^2
    end
    den <= 0 && return one(T)
    eta2 = (num / den) / sigma2
    return isfinite(eta2) && eta2 > 0 ? eta2 : one(T)
end

# =============================================================================
# Forecast (bootstrap simulation of a SETAR model)
# =============================================================================

"""
    forecast(m::ThresholdModel, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO, rng=Random.default_rng())

Multi-step bootstrap-simulation forecast of a SETAR [`ThresholdModel`](@ref).

Iterates the fitted piecewise-linear model forward `h` steps, resampling
centered, Stine (1987) degrees-of-freedom-rescaled residuals
(`√(n_r / (n_r - k))`) **within the realised regime** at each step, over `n_sim`
simulated paths. Returns a [`ThresholdForecast`](@ref) with the mean path,
per-horizon standard deviations, and central `conf_level` percentile bands
(default 68%). Only SETAR models are supported (a generic threshold model would
require future exogenous `X`/`q`).
"""
function forecast(m::ThresholdModel{T}, h::Int; n_sim::Int=1000,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  seed::Union{Integer,Nothing}=nothing,
                  rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    m.is_setar || throw(ArgumentError(
        "forecast is only defined for SETAR models (from estimate_setar)."))
    h >= 1 || throw(ArgumentError("horizon h must be ≥ 1."))
    lv = _validate_conf_level(conf_level)

    p = m.p; d = m.d
    # Use retained max(p, d) history (safe even when d > p + n); fall back to X/y reconstruction.
    hist0 = if length(m.y_history) >= max(p, d)
        copy(m.y_history)
    else
        vcat(m.X[1, 2:end][end:-1:1], m.y)
    end
    length(hist0) >= max(p, d) || throw(ArgumentError(
        "SETAR model lacks sufficient history ($(length(hist0)) obs) for p=$p, d=$d."))

    raw_reg1 = m.residuals[m.regime]
    raw_reg2 = m.residuals[.!m.regime]
    reg1_resid = isempty(raw_reg1) ?
        _bootstrap_residual_pool(m.residuals, 2 * m.k; center=true, dof_adjust=true) :
        _bootstrap_residual_pool(raw_reg1, m.k; center=true, dof_adjust=true)
    reg2_resid = isempty(raw_reg2) ?
        _bootstrap_residual_pool(m.residuals, 2 * m.k; center=true, dof_adjust=true) :
        _bootstrap_residual_pool(raw_reg2, m.k; center=true, dof_adjust=true)

    paths = Matrix{T}(undef, n_sim, h)
    path_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do r
        local_rng = Random.Xoshiro(path_seeds[r])
        hist = copy(hist0)
        xt = Vector{T}(undef, p + 1)
        xt[1] = one(T)
        for step in 1:h
            L = length(hist)
            qval = hist[L + 1 - d]
            beta = qval <= m.gamma ? m.beta1 : m.beta2
            resids = qval <= m.gamma ? reg1_resid : reg2_resid
            for j in 1:p
                xt[j + 1] = hist[L + 1 - j]
            end
            yhat = dot(xt, beta) + resids[rand(local_rng, 1:length(resids))]
            push!(hist, yhat)
            paths[r, step] = yhat
        end
    end

    alpha = (1 - lv) / 2
    fmean = vec(mean(paths; dims=1))
    fse = vec(std(paths; dims=1))
    lo = T[Statistics.quantile(view(paths, :, s), alpha) for s in 1:h]
    hi = T[Statistics.quantile(view(paths, :, s), 1 - alpha) for s in 1:h]
    result = ThresholdForecast{T}(fmean, lo, hi, fse, h, T(lv), n_sim; dates=m.dates)
    return _with_manifest(result, capture_manifest(; seed=seed, rng=rng, data=m,
        settings=Dict{String,Any}("n_sim" => n_sim, "conf_level" => Float64(lv),
                                  "h" => h)))
end

"""
    _threshold_vcov(m::ThresholdModel{T}) -> Matrix{T}

Full block-diagonal OLS covariance matrix of `coef(m) = [β₁; β₂]` preserving exact
within-regime covariances `s²_r (X_r' X_r)⁻¹` and zero cross-regime covariance
(regimes `q ≤ γ̂` and `q > γ̂` partition disjoint observations).
"""
function _threshold_vcov(m::ThresholdModel{T}) where {T<:AbstractFloat}
    k = m.k
    mask1 = m.regime
    mask2 = .!mask1
    X1 = @view m.X[mask1, :]
    X2 = @view m.X[mask2, :]
    s2_1 = m.ssr1 / max(m.n1 - k, 1)
    s2_2 = m.ssr2 / max(m.n2 - k, 1)
    V1 = Matrix{T}(robust_inv(Symmetric(X1' * X1); silent=true)) .* s2_1
    V2 = Matrix{T}(robust_inv(Symmetric(X2' * X2); silent=true)) .* s2_2
    V = zeros(T, 2k, 2k)
    V[1:k, 1:k] .= T(0.5) .* (V1 .+ V1')
    V[(k + 1):(2k), (k + 1):(2k)] .= T(0.5) .* (V2 .+ V2')
    return V
end
