# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Wild cluster bootstrap for few-cluster inference (T243 / #342).

Cluster-robust standard errors are justified asymptotically in the number of clusters
`G`. With few clusters — the common difference-in-differences / policy-evaluation case —
the cluster-robust `t` over-rejects badly. The remedy is the **wild cluster restricted
(WCR) bootstrap** of Cameron, Gelbach & Miller (2008) and Roodman et al. (2019),
matching standard wild cluster bootstrap inference (cf. R `fwildclusterboot`).

Provides:
- `WildClusterBootstrap` — the result container
- `wild_cluster_bootstrap(model, coefficient, value; ...)` — the test and its inverted CI

References:
- Cameron, A. C., Gelbach, J. B. & Miller, D. L. (2008). Bootstrap-Based Improvements for
  Inference with Clustered Errors. *Review of Economics and Statistics*, 90(3), 414-427.
- MacKinnon, J. G. & Webb, M. D. (2018). The Wild Bootstrap for Few (Treated) Clusters.
  *The Econometrics Journal*, 21(2), 114-135.
- Roodman, D., MacKinnon, J. G., Nielsen, M. Ø. & Webb, M. D. (2019). *The Stata Journal*,
  19(1), 4-60.
"""


# =============================================================================
# Result container
# =============================================================================

"""
    WildClusterBootstrap{T}

Wild cluster bootstrap test of a single linear restriction, with the confidence interval
obtained by inverting the test.

# Fields
- `coefname::String` — name of the tested coefficient
- `coefindex::Int` — its column index in the design
- `estimate::T` — the unrestricted point estimate ``\\hat\\beta_j``
- `null_value::T` — the hypothesized value ``r`` in ``H_0: \\beta_j = r``
- `t_stat::T` — observed cluster-robust `t` statistic for the restriction
- `p_value::T` — symmetric bootstrap p-value, ``P(|t^*| \\ge |t_{obs}|)``
- `p_value_equaltail::T` — equal-tail bootstrap p-value
- `p_value_asymptotic::T` — the cluster-robust normal-approximation p-value, for comparison
- `ci_lower::T` / `ci_upper::T` — bootstrap confidence interval (`NaN` when `ci=false`)
- `level::T` — CI coverage
- `t_boot::Vector{T}` — the bootstrap `t` distribution at the null
- `n_boot::Int` — number of bootstrap replications actually used
- `n_clusters::Int` — number of clusters
- `weighttype::Symbol` — `:rademacher` or `:webb`
- `imposenull::Bool` — whether the null was imposed (WCR) or not (WCU)
- `enumerated::Bool` — whether all ``2^G`` Rademacher sign vectors were enumerated exactly
- `manifest::Union{ReproManifest,Nothing}` — optional reproducibility manifest (`nothing` by default; accepted as keyword `manifest=nothing` by the convenience constructor)
"""
struct WildClusterBootstrap{T<:AbstractFloat}
    coefname::String
    coefindex::Int
    estimate::T
    null_value::T
    t_stat::T
    p_value::T
    p_value_equaltail::T
    p_value_asymptotic::T
    ci_lower::T
    ci_upper::T
    level::T
    t_boot::Vector{T}
    n_boot::Int
    n_clusters::Int
    weighttype::Symbol
    imposenull::Bool
    enumerated::Bool
    manifest::Union{ReproManifest,Nothing}
end

WildClusterBootstrap{T}(coefname, coefindex, estimate, null_value, t_stat, p_value,
                        p_value_equaltail, p_value_asymptotic, ci_lower, ci_upper, level,
                        t_boot, n_boot, n_clusters, weighttype, imposenull, enumerated;
                        manifest=nothing) where {T<:AbstractFloat} =
    WildClusterBootstrap{T}(coefname, coefindex, estimate, null_value, t_stat, p_value,
                            p_value_equaltail, p_value_asymptotic, ci_lower, ci_upper, level,
                            t_boot, n_boot, n_clusters, weighttype, imposenull, enumerated,
                            manifest)

function Base.show(io::IO, b::WildClusterBootstrap{T}) where {T}
    spec = Any[
        "Coefficient"       b.coefname;
        "H₀"                "β = $(_fmt(b.null_value))";
        "Clusters"          b.n_clusters;
        "Replications"      b.n_boot;
        "Weights"           string(b.weighttype);
        "Null imposed"      b.imposenull ? "yes (WCR)" : "no (WCU)";
        "Enumerated"        b.enumerated ? "yes (exact 2^G)" : "no"
    ]
    _pretty_table(io, spec;
        title = "Wild Cluster Bootstrap (Cameron-Gelbach-Miller)",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    ci_pct = round(Int, 100 * b.level)
    res = Any[
        "Estimate"                    _fmt(b.estimate);
        "t statistic"                 _fmt(b.t_stat);
        "p (bootstrap, symmetric)"    _format_pvalue(b.p_value);
        "p (bootstrap, equal-tail)"   _format_pvalue(b.p_value_equaltail);
        "p (cluster-robust normal)"   _format_pvalue(b.p_value_asymptotic);
        "$(ci_pct)% CI"               isnan(b.ci_lower) ? "—" :
                                      "[$(_fmt(b.ci_lower)), $(_fmt(b.ci_upper))]"
    ]
    _pretty_table(io, res;
        column_labels = ["Result", "Value"],
        alignment = [:l, :r],
    )
    _manifest_footer(io, b.manifest)
    return nothing
end

# =============================================================================
# Bootstrap weights
# =============================================================================

"""
    _wcb_weight_draw!(v, weighttype, rng)

Fill `v` with one bootstrap weight per cluster. `:rademacher` draws ``\\pm 1`` with equal
probability; `:webb` draws from the 6-point distribution
``\\{\\pm\\sqrt{1/2}, \\pm 1, \\pm\\sqrt{3/2}\\}`` with equal probability, which has more
support points and is preferred when `G` is very small (MacKinnon & Webb 2018).
"""
function _wcb_weight_draw!(v::Vector{T}, weighttype::Symbol, rng::AbstractRNG) where {T}
    if weighttype === :rademacher
        for i in eachindex(v)
            v[i] = rand(rng, Bool) ? one(T) : -one(T)
        end
    else  # :webb
        pts = T[-sqrt(T(3) / 2), -one(T), -sqrt(T(1) / 2),
                sqrt(T(1) / 2), one(T), sqrt(T(3) / 2)]
        for i in eachindex(v)
            v[i] = pts[rand(rng, 1:6)]
        end
    end
    return v
end

"""
    _wcb_weight_matrix(G, n_boot, weighttype, rng) -> (V, enumerated)

Build the `G × B` matrix of cluster weights, shared across every null value evaluated so
the inverted-test p-value function is smooth in the null (the `boottest` convention).

With Rademacher weights and `2^G ≤ n_boot` (and `G ≤ 20`), all `2^G` sign vectors are
**enumerated exactly** instead of drawn, which removes bootstrap simulation error entirely.
Pass `enumerate=false` to force random draws even when enumeration is available, or
`enumerate=true` to require it.
"""
function _wcb_weight_matrix(G::Int, n_boot::Int, weighttype::Symbol,
                            rng::AbstractRNG, ::Type{T};
                            enumerate::Union{Nothing,Bool}=nothing) where {T<:AbstractFloat}
    can_enumerate = weighttype === :rademacher && G <= 20 && 2^G <= n_boot
    want_enumerate = enumerate === nothing ? can_enumerate : enumerate
    if want_enumerate && !can_enumerate
        throw(ArgumentError(
            "enumerate=true requires Rademacher weights, G ≤ 20 and 2^G ≤ n_boot " *
            "(G=$G, n_boot=$n_boot, weights=:$weighttype)"))
    end
    if want_enumerate
        B = 2^G
        V = Matrix{T}(undef, G, B)
        for b in 0:(B-1)
            for g in 1:G
                V[g, b+1] = ((b >> (g - 1)) & 1) == 1 ? -one(T) : one(T)
            end
        end
        return V, true
    end
    V = Matrix{T}(undef, G, n_boot)
    col = Vector{T}(undef, G)
    for b in 1:n_boot
        _wcb_weight_draw!(col, weighttype, rng)
        @views V[:, b] .= col
    end
    return V, false
end

# =============================================================================
# Core kernel
# =============================================================================

"""
    _wcb_cluster_t(X, resid, XtXinv, cluster_idx, j) -> T

Cluster-robust `t` denominator: the standard error of coefficient `j` under the Arellano
(1987) sandwich with the usual `G/(G-1) · (n-1)/(n-k)` correction, matching
`_cluster_vcov`. `cluster_idx` is the precomputed per-cluster row-index vector.
"""
function _wcb_cluster_se(X::Matrix{T}, resid::Vector{T}, XtXinv::Matrix{T},
                         cluster_idx::Vector{Vector{Int}}, j::Int;
                         n_absorbed::Int=0) where {T<:AbstractFloat}
    n, k = size(X)
    G = length(cluster_idx)
    B = zeros(T, k, k)
    score = Vector{T}(undef, k)
    for idx in cluster_idx
        fill!(score, zero(T))
        @inbounds for i in idx
            ri = resid[i]
            for c in 1:k
                score[c] += X[i, c] * ri
            end
        end
        BLAS.ger!(one(T), score, score, B)
    end
    B .*= T(G) / T(G - 1) * T(n - 1) / T(max(n - k - n_absorbed, 1))
    v = dot(@view(XtXinv[j, :]), B * @view(XtXinv[:, j]))
    return sqrt(max(v, zero(T)))
end

"""In-place alternating projection onto the orthogonal complement of absorbed FE dummies."""
function _wcb_project_fe!(v::Vector{T}, r_prev::Vector{T},
                          buckets_list::Vector{Vector{Vector{Int}}},
                          tol::T, max_iter::Int) where {T<:AbstractFloat}
    n = length(v)
    isempty(buckets_list) && return v
    for _ in 1:max_iter
        copyto!(r_prev, v)
        for buckets in buckets_list
            for idx in buckets
                m = length(idx)
                m == 0 && continue
                s = zero(T)
                @inbounds for i in idx
                    s += v[i]
                end
                mu = s / T(m)
                @inbounds for i in idx
                    v[i] -= mu
                end
            end
        end
        delta = zero(T)
        @inbounds for i in 1:n
            d = abs(v[i] - r_prev[i])
            d > delta && (delta = d)
        end
        delta <= tol && break
    end
    return v
end

"""
    _wcb_run(y, X, cluster_idx, j, r0, V; imposenull) -> (t_obs, t_boot)

The wild cluster bootstrap kernel for `H₀: βⱼ = r0` on a fixed design.

With `imposenull=true` (WCR, the default and the recommended variant) the bootstrap data
generating process uses the **restricted** fit `β̃` — OLS subject to `βⱼ = r0` — and its
residuals `ẽ`. Each replication forms `y* = Xβ̃ + v_{g(i)} ẽᵢ` and recomputes the `t`
statistic for the same null. With `imposenull=false` (WCU) the unrestricted fit is used.

Since the design is fixed, `A = (X'X)⁻¹X'` is formed once and every replication is a pair
of `O(nk)` products; no factorization is repeated.
"""
function _wcb_run(y::Vector{T}, X::Matrix{T}, cluster_idx::Vector{Vector{Int}},
                  j::Int, r0::T, V::Matrix{T};
                  imposenull::Bool=true, n_absorbed::Int=0,
                  fe_buckets::Union{Nothing,Vector{Vector{Vector{Int}}}}=nothing,
                  fe_tol::T=T(1e-12),
                  fe_max_iter::Int=500) where {T<:AbstractFloat}
    n, k = size(X)
    XtX = X' * X
    # robust_inv(Symmetric(...)) returns a Symmetric wrapper; the kernels take Matrix{T}
    XtXinv = Matrix{T}(robust_inv(Symmetric(XtX)))
    A = XtXinv * X'                       # k × n
    beta = A * y
    resid = y .- X * beta

    t_obs = (beta[j] - r0) / _wcb_cluster_se(X, resid, XtXinv, cluster_idx, j; n_absorbed=n_absorbed)

    # Restricted least squares: β̃ = β̂ − (X'X)⁻¹Rᵀ[R(X'X)⁻¹Rᵀ]⁻¹(Rβ̂ − r), R = eⱼᵀ
    beta_dgp = copy(beta)
    if imposenull
        adj = (beta[j] - r0) / XtXinv[j, j]
        @inbounds for c in 1:k
            beta_dgp[c] -= XtXinv[c, j] * adj
        end
    end
    fit_dgp = X * beta_dgp
    resid_dgp = y .- fit_dgp

    B = size(V, 2)
    t_boot = Vector{T}(undef, B)
    center = imposenull ? r0 : beta[j]
    nw = _should_thread() ? max(1, min(B, Threads.nthreads())) : 1
    ystar_pool = [Vector{T}(undef, n) for _ in 1:nw]
    rstar_pool = [Vector{T}(undef, n) for _ in 1:nw]
    bstar_pool = [Vector{T}(undef, k) for _ in 1:nw]
    fe_pool = fe_buckets !== nothing ? [Vector{T}(undef, n) for _ in 1:nw] : nothing
    _parallel_for_worksteal(B) do b, w_slot
        ystar = ystar_pool[w_slot]
        rstar = rstar_pool[w_slot]
        bstar = bstar_pool[w_slot]
        @inbounds for (g, idx) in enumerate(cluster_idx)
            w = V[g, b]
            for i in idx
                ystar[i] = fit_dgp[i] + w * resid_dgp[i]
            end
        end
        if fe_buckets !== nothing
            # Re-project y* onto the orthogonal complement of absorbed FEs (FWL exactness
            # for non-nested twoway / HDFE / non-nested cluster designs).
            _wcb_project_fe!(ystar, fe_pool[w_slot], fe_buckets, fe_tol, fe_max_iter)
        end
        mul!(bstar, A, ystar)
        mul!(rstar, X, bstar)
        @inbounds for i in 1:n
            rstar[i] = ystar[i] - rstar[i]
        end
        se_b = _wcb_cluster_se(X, rstar, XtXinv, cluster_idx, j; n_absorbed=n_absorbed)
        # Under WCR the bootstrap DGP satisfies βⱼ = r0, so the bootstrap statistic is
        # centered at r0. Under WCU it must be recentered on the sample estimate.
        t_boot[b] = se_b > 0 ? (bstar[j] - center) / se_b : T(NaN)
    end
    return t_obs, t_boot
end

"""
    _wcb_pvalues(t_obs, t_boot) -> (p_symmetric, p_equaltail)

Symmetric and equal-tail bootstrap p-values.

The comparison uses a **relative** tolerance rather than an absolute one because the wild
cluster bootstrap has exact ties by construction: the all-`+1` sign vector reproduces the
sample (`y* = Xβ̃ + ẽ = y` under WCR), so one bootstrap statistic equals `t_obs` and, since
`t*(-v) = -t*(v)`, its negation equals `-t_obs`. Both belong in the count. An absolute
`eps` threshold drops or keeps that pair depending on rounding in how `β*` was formed,
which shifts the p-value by `2/(B+1)`.
"""
function _wcb_pvalues(t_obs::T, t_boot::Vector{T};
                      enumerated::Bool=false) where {T<:AbstractFloat}
    finite = filter(isfinite, t_boot)
    B = length(finite)
    B == 0 && return (T(NaN), T(NaN))
    tol = max(abs(t_obs), one(T)) * T(1e-9)
    c_sym = count(t -> abs(t) >= abs(t_obs) - tol, finite)
    c_left = count(t -> t <= t_obs + tol, finite)
    c_right = count(t -> t >= t_obs - tol, finite)
    if enumerated
        # Exact enumeration over all 2^G sign vectors already includes ±t_obs: use count / B
        p_sym = c_sym / B
        p_left = c_left / B
        p_right = c_right / B
    else
        # Phipson-Smyth finite-draw Monte Carlo correction: (1 + count) / (B + 1)
        p_sym = (1 + c_sym) / (B + 1)
        p_left = (1 + c_left) / (B + 1)
        p_right = (1 + c_right) / (B + 1)
    end
    p_et = min(one(T), 2 * min(p_left, p_right))
    return (T(p_sym), T(p_et))
end

"""
    _wcb_invert(y, X, cluster_idx, j, V, level; imposenull, gridpoints, se_hat, beta_hat, enumerated=false)

Invert the bootstrap test to get a confidence interval: find the null values `r₀` at which
the symmetric bootstrap p-value crosses `1 − level`. A coarse grid spanning `β̂ ± 6·se`
brackets each crossing (automatically doubling the bracket up to 4 times when heavy tails
place the crossing beyond `±6·se`), then 30 bisection steps refine it. The same weight
matrix `V` is reused at every `r₀` so the p-value function is smooth and crossings are well defined.

Returns `(lower, upper)`, with `NaN` on a side whose crossing is not bracketed after expansion.
"""
function _wcb_invert(y::Vector{T}, X::Matrix{T}, cluster_idx::Vector{Vector{Int}},
                     j::Int, V::Matrix{T}, level::T;
                     imposenull::Bool, gridpoints::Int,
                     se_hat::T, beta_hat::T,
                     enumerated::Bool=false,
                     n_absorbed::Int=0,
                     fe_buckets::Union{Nothing,Vector{Vector{Vector{Int}}}}=nothing,
                     fe_tol::T=T(1e-12),
                     fe_max_iter::Int=500) where {T<:AbstractFloat}
    alpha = one(T) - level
    pfun = r0 -> begin
        t_obs, t_boot = _wcb_run(y, X, cluster_idx, j, r0, V;
                                 imposenull=imposenull, n_absorbed=n_absorbed,
                                 fe_buckets=fe_buckets, fe_tol=fe_tol,
                                 fe_max_iter=fe_max_iter)
        _wcb_pvalues(t_obs, t_boot; enumerated=enumerated)[1]
    end

    isfinite(se_hat) && se_hat > 0 || return (T(NaN), T(NaN))
    half = 6 * se_hat
    grid = collect(range(beta_hat - half, beta_hat + half; length=max(gridpoints, 5)))
    pv = [pfun(g) for g in grid]

    inside = findall(>=(alpha), pv)
    isempty(inside) && return (T(NaN), T(NaN))

    function bisect(a::T, b::T)
        # p(a) < alpha ≤ p(b); shrink toward the crossing
        for _ in 1:30
            m = (a + b) / 2
            if pfun(m) >= alpha
                b = m
            else
                a = m
            end
        end
        return b
    end

    i_lo, i_hi = first(inside), last(inside)
    lower = if i_lo > 1
        bisect(grid[i_lo - 1], grid[i_lo])
    else
        # Auto-expand left bracket up to 4 doublings (±12, ±24, ±48, ±96 se)
        in_pt = grid[1]
        out_pt = T(NaN)
        step = half
        for _ in 1:4
            cand = in_pt - step
            if pfun(cand) < alpha
                out_pt = cand
                break
            end
            in_pt = cand
            step *= 2
        end
        isnan(out_pt) ? T(NaN) : bisect(out_pt, in_pt)
    end
    upper = if i_hi < length(grid)
        bisect(grid[i_hi + 1], grid[i_hi])
    else
        in_pt = grid[end]
        out_pt = T(NaN)
        step = half
        for _ in 1:4
            cand = in_pt + step
            if pfun(cand) < alpha
                out_pt = cand
                break
            end
            in_pt = cand
            step *= 2
        end
        isnan(out_pt) ? T(NaN) : bisect(out_pt, in_pt)
    end
    return (lower, upper)
end

# =============================================================================
# Public API
# =============================================================================

"""
    wild_cluster_bootstrap(model, coefficient, null_value=0.0; clusters, kwargs...)
        -> WildClusterBootstrap

Wild cluster bootstrap test of `H₀: βⱼ = null_value` with the confidence interval obtained
by inverting the test — the few-cluster inference procedure of Cameron, Gelbach & Miller
(2008), matching standard wild cluster bootstrap inference.

The default is the **restricted** (WCR) variant: the bootstrap data generating process is
built from the fit that imposes the null, `y* = Xβ̃ + v_{g(i)} ẽᵢ`, with one weight `v_g`
per cluster. Cameron–Gelbach–Miller and MacKinnon–Webb both show WCR dominates the
unrestricted WCU variant, which is available via `imposenull=false` but is not the default.

With Rademacher weights and `2^G ≤ n_boot`, all `2^G` sign vectors are enumerated exactly,
so the test carries no bootstrap simulation error at all.

# Arguments
- `model` — a fitted [`RegModel`](@ref) or [`PanelRegModel`](@ref) (`model=:fe`,
  including HDFE fits from `absorb=`, which are re-absorbed with the fit's own
  dimensions and tolerance)
- `coefficient` — the coefficient to test: a column index, name `String`, or `Symbol`
- `null_value::Real=0.0` — the hypothesized value `r` in `H₀: βⱼ = r`

# Keyword Arguments
- `clusters::AbstractVector` — cluster assignment per observation. Required for `RegModel`;
  defaults to the panel entity ids for `PanelRegModel`
- `n_boot::Int=999` — bootstrap replications (ignored when the sign space is enumerated)
- `weights::Symbol=:rademacher` — `:rademacher` or `:webb` (6-point; more support points
  when `G` is very small)
- `imposenull::Bool=true` — impose the null (WCR); `false` gives WCU
- `ci::Bool=true` — compute the inverted-test confidence interval
- `conf_level::Real=0.90` — CI coverage (`DEFAULT_CI_MICRO`)
- `ci_gridpoints::Int=25` — grid used to bracket the CI crossings
- `enumerate::Union{Nothing,Bool}=nothing` — force (`true`) or forbid (`false`) exact
  enumeration of the `2^G` Rademacher sign vectors; `nothing` enumerates whenever possible
- `rng::AbstractRNG=Random.default_rng()` — random number generator

# Returns
[`WildClusterBootstrap`](@ref).

# References
- Cameron, A. C., Gelbach, J. B. & Miller, D. L. (2008). *Review of Economics and
  Statistics*, 90(3), 414-427.
- Roodman, D., MacKinnon, J. G., Nielsen, M. Ø. & Webb, M. D. (2019). *The Stata Journal*,
  19(1), 4-60.
"""
function wild_cluster_bootstrap(model::RegModel{T}, coefficient, null_value::Real=0.0;
                                clusters::Union{Nothing,AbstractVector}=nothing,
                                kwargs...) where {T<:AbstractFloat}
    clusters === nothing && throw(ArgumentError(
        "clusters is required for a RegModel — pass the same cluster vector used for the " *
        "cluster-robust covariance"))
    (model.method === :iv || model.Z !== nothing) && throw(ArgumentError(
        "wild_cluster_bootstrap does not support IV models; use test_anderson_rubin or " *
        "anderson_rubin_ci for cluster-robust weak-IV inference"))
    k = size(model.X, 2)
    j_full = _wcb_resolve_coef(coefficient, model.varnames, k)
    if any(model.omitted)
        model.omitted[j_full] && throw(ArgumentError(
            "coefficient '$(model.varnames[j_full])' was omitted due to collinearity"))
        keep_idx = findall(.!model.omitted)
        j_eff = findfirst(==(j_full), keep_idx)
        X_use = Matrix{T}(model.X[:, keep_idx])
        vnames_use = model.varnames[keep_idx]
    else
        j_eff = j_full
        X_use = Matrix{T}(model.X)
        vnames_use = model.varnames
    end
    y_use = Vector{T}(model.y)
    if model.method === :wls && model.weights !== nothing
        sw = sqrt.(model.weights)
        y_use = sw .* y_use
        X_use = Diagonal(sw) * X_use
    end
    return _wild_cluster_bootstrap(y_use, X_use, vnames_use, clusters, j_eff,
                                   T(null_value); kwargs...)
end

function wild_cluster_bootstrap(model::PanelRegModel{T}, coefficient, null_value::Real=0.0;
                                clusters::Union{Nothing,AbstractVector}=nothing,
                                kwargs...) where {T<:AbstractFloat}
    model.method === :fe || throw(ArgumentError(
        "wild_cluster_bootstrap on a PanelRegModel currently supports model=:fe " *
        "(the within estimator), got :$(model.method). For other panel estimators, run " *
        "the bootstrap on the corresponding cross-sectional RegModel."))
    k_full = size(model.X, 2)
    j_full = _wcb_resolve_coef(coefficient, model.varnames, k_full)
    if length(model.omitted) == k_full && any(model.omitted)
        model.omitted[j_full] && throw(ArgumentError(
            "coefficient '$(model.varnames[j_full])' was omitted due to collinearity"))
        keep_idx = findall(.!model.omitted)
        j_eff = findfirst(==(j_full), keep_idx)
        X_raw = Matrix{T}(model.X[:, keep_idx])
        vnames_use = model.varnames[keep_idx]
    else
        j_eff = j_full
        X_raw = Matrix{T}(model.X)
        vnames_use = model.varnames
    end
    groups = model.data.group_id
    cl = clusters === nothing ? groups : clusters
    length(cl) == length(model.y) || throw(ArgumentError(
        "clusters must have length $(length(model.y)), got $(length(cl))"))
    unique_groups = sort(unique(groups))
    n_absorbed = 0
    fe_buckets = nothing
    fe_tol = T(1e-12)
    fe_max_iter = 500
    if model.hdfe !== nothing
        # HDFE (T272, #371): re-absorb with the same dimensions and tolerance the
        # fit used, so the bootstrap design matches the estimated one exactly.
        h = model.hdfe
        fe_ids = AbstractVector[_hdfe_dimension(model.data, d) for d in h.absorb]
        fe_tol = h.converged ? min(T(h.tol), T(1e-12)) : T(h.tol)
        fe_max_iter = h.converged ? max(h.iterations, 500) : max(h.iterations, 1)
        # Reusing the fit's own iteration count matters when it did NOT converge:
        # the bootstrap must then reproduce the same truncated design, not a
        # better-converged one.
        ab = _suppress_warnings() do
            absorb_fe(Vector{T}(model.y), X_raw, fe_ids;
                      tol=fe_tol, max_iter=fe_max_iter, accel=h.accel,
                      drop_singletons=false)
        end
        y_dm, X_dm = ab.y, ab.X
        fe_buckets = Vector{Vector{Int}}[_cluster_buckets(fid) for fid in fe_ids]
        n_absorbed = _hdfe_cluster_absorbed(fe_ids, ab.marginal, cl)
    elseif model.twoway
        times = model.data.time_id
        fe_buckets = Vector{Vector{Int}}[_cluster_buckets(groups), _cluster_buckets(times)]
        y_dm = copy(Vector{T}(model.y))
        X_dm = copy(X_raw)
        r_prev = Vector{T}(undef, length(y_dm))
        _wcb_project_fe!(y_dm, r_prev, fe_buckets, fe_tol, fe_max_iter)
        for col_j in axes(X_dm, 2)
            col_v = X_dm[:, col_j]
            _wcb_project_fe!(col_v, r_prev, fe_buckets, fe_tol, fe_max_iter)
            X_dm[:, col_j] .= col_v
        end
        fe_ids = AbstractVector[groups, times]
        c1, g1 = _hdfe_codes(groups)
        c2, g2 = _hdfe_codes(times)
        dof_tw = _hdfe_dof([c1, c2], [g1, g2])
        n_absorbed = _hdfe_cluster_absorbed(fe_ids, dof_tw.marginal, cl)
    elseif model.ar1_rho !== nothing
        times = model.data.time_id
        d_pw = _prais_winsten_fe_weights(groups, times, unique_groups, model.ar1_rho)
        y_dm, _ = _weighted_within_demean(Vector{T}(model.y), d_pw, groups, unique_groups)
        X_dm, _ = _weighted_within_demean_matrix(X_raw, d_pw, groups, unique_groups)
        n_absorbed = _hdfe_cluster_absorbed(AbstractVector[groups], [length(unique_groups)], cl)
    else
        y_dm, _ = _within_demean(Vector{T}(model.y), groups, unique_groups)
        X_dm, _ = _within_demean_matrix(X_raw, groups, unique_groups)
        fe_buckets = Vector{Vector{Int}}[_cluster_buckets(groups)]
        fe_max_iter = 1
        n_absorbed = _hdfe_cluster_absorbed(AbstractVector[groups], [length(unique_groups)], cl)
    end
    return _wild_cluster_bootstrap(y_dm, X_dm, vnames_use, cl, j_eff,
                                   T(null_value); n_absorbed=n_absorbed,
                                   fe_buckets=fe_buckets, fe_tol=fe_tol,
                                   fe_max_iter=fe_max_iter, kwargs...)
end

"""Resolve a coefficient selector (index / name) against the design's variable names."""
function _wcb_resolve_coef(coefficient, varnames::Vector{String}, k::Int)
    if coefficient isa Integer
        1 <= coefficient <= k || throw(ArgumentError(
            "coefficient index $coefficient out of range 1:$k"))
        return Int(coefficient)
    end
    name = string(coefficient)
    idx = findfirst(==(name), varnames)
    idx === nothing && throw(ArgumentError(
        "coefficient '$name' not found. Available: $varnames"))
    return idx
end

function _wild_cluster_bootstrap(y::Vector{T}, X::Matrix{T}, varnames::Vector{String},
                                 clusters::AbstractVector, coefficient, null_value::T;
                                 n_boot::Int=999,
                                 weights::Symbol=:rademacher,
                                 imposenull::Bool=true,
                                 ci::Bool=true,
                                 conf_level::Real=DEFAULT_CI_MICRO,
                                 ci_gridpoints::Int=25,
                                 enumerate::Union{Nothing,Bool}=nothing,
                                 n_absorbed::Int=0,
                                 fe_buckets::Union{Nothing,Vector{Vector{Vector{Int}}}}=nothing,
                                 fe_tol::T=T(1e-12),
                                 fe_max_iter::Int=500,
                                 seed::Union{Integer,Nothing}=nothing,
                                 rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n, k = size(X)
    length(y) == n || throw(ArgumentError("y and X must have the same number of rows"))
    n > k + n_absorbed || throw(ArgumentError(
        "Need n > k + n_absorbed for wild cluster bootstrap (n=$n, k=$k, n_absorbed=$n_absorbed)"))
    length(clusters) == n || throw(ArgumentError(
        "clusters must have length $n, got $(length(clusters))"))
    weights in (:rademacher, :webb) ||
        throw(ArgumentError("weights must be :rademacher or :webb, got :$weights"))
    n_boot >= 1 || throw(ArgumentError("n_boot must be positive"))
    _validate_conf_level(conf_level)

    j = _wcb_resolve_coef(coefficient, varnames, k)

    cluster_idx = _cluster_buckets(clusters)
    G = length(cluster_idx)
    G >= 2 || throw(ArgumentError("Need at least 2 clusters, got $G"))

    V, enumerated = _wcb_weight_matrix(G, n_boot, weights, rng, T; enumerate=enumerate)

    t_obs, t_boot = _wcb_run(y, X, cluster_idx, j, null_value, V;
                             imposenull=imposenull, n_absorbed=n_absorbed,
                             fe_buckets=fe_buckets, fe_tol=fe_tol,
                             fe_max_iter=fe_max_iter)
    p_sym, p_et = _wcb_pvalues(t_obs, t_boot; enumerated=enumerated)

    # Reference asymptotic p-value from the same cluster-robust t
    p_asy = 2 * ccdf(Normal(), abs(t_obs))

    XtXinv = Matrix{T}(robust_inv(Symmetric(X' * X)))
    beta = XtXinv * (X' * y)
    resid = y .- X * beta
    se_hat = _wcb_cluster_se(X, resid, XtXinv, cluster_idx, j; n_absorbed=n_absorbed)

    lo, hi = if ci
        _wcb_invert(y, X, cluster_idx, j, V, T(conf_level);
                    imposenull=imposenull, gridpoints=ci_gridpoints,
                    se_hat=se_hat, beta_hat=beta[j], enumerated=enumerated,
                    n_absorbed=n_absorbed, fe_buckets=fe_buckets,
                    fe_tol=fe_tol, fe_max_iter=fe_max_iter)
    else
        (T(NaN), T(NaN))
    end

    result = WildClusterBootstrap{T}(varnames[j], j, beta[j], null_value, t_obs,
                                     p_sym, p_et, T(p_asy), lo, hi, T(conf_level),
                                     t_boot, size(V, 2), G, weights, imposenull, enumerated)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_boot" => n_boot, "weights" => String(weights),
                                  "imposenull" => imposenull)))
end
