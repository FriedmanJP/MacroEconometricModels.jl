# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# EV-30 (#438): explosive / rational-bubble detection.
#
# Right-tailed sup-ADF family of Phillips, Wu & Yu (2011, SADF) and Phillips,
# Shi & Yu (2015, GSADF + BSADF date-stamping). Unlike the ADF/DF-GLS/PP tests
# elsewhere in this module (which reject a unit root for LARGE NEGATIVE
# statistics), the bubble tests are RIGHT-TAILED: they reject the unit-root null
# in favour of a mildly explosive alternative for LARGE POSITIVE statistics and
# use UPPER null quantiles as critical values. Getting the tail wrong is the
# classic bug, so every rejection here is `stat > cv`.
# =============================================================================


"""
Backward sup-ADF null-simulation cache, keyed by
`(kind, T, swindow0, adflag, cv_method, mc_reps, seed)`. Stores the raw
simulated `(sup_stats::Vector, bsadf_matrix::Matrix)` so that both the sup
critical values and the per-`r2` critical-value sequence can be recovered
without re-running the (expensive) double-sup null loop. Only the analytic
(`:asymptotic`) null is cached — the wild bootstrap depends on the sample's own
residuals and is recomputed every call.
"""
# Cache: (sup_stats, bsadf_matrix, adf0_matrix) so SADF date-stamping can use
# the matching fixed-start null sequence (issue #578); Base.Lockable-protected (#1048).
const _BUBBLE_CV_CACHE = Base.Lockable(
    Dict{Tuple{Symbol,Int,Int,Int,Symbol,Int,Int},
         Tuple{Vector{Float64},Matrix{Float64},Matrix{Float64}}}(),
    ReentrantLock(),
)
const _BUBBLE_CV_CACHE_CAP = 64

# -----------------------------------------------------------------------------
# ADF t-statistic on a level window [i1, i2] (1-indexed into the level series),
# with a constant and `p` augmenting lags. Returns the right-tailed t-statistic
# on the lagged level coefficient. Operates directly on the precomputed `dy`
# (first differences) to avoid reallocating sub-vectors per window; returns
# `-Inf` for degenerate/rank-deficient windows so they never win a sup.
# -----------------------------------------------------------------------------
@inline function _adf_window_tstat(y::AbstractVector{T}, dy::AbstractVector{T},
                                   i1::Int, i2::Int, p::Int) where {T<:AbstractFloat}
    n = (i2 - i1) - p            # number of regression rows
    n < p + 4 && return T(-Inf)  # need enough dof for a meaningful t-stat
    k = p + 2                    # constant + lagged level + p lag terms
    # Shift lagged levels by y[i1] (constant within window) and solve via QR
    # so large-level series remain well-conditioned and scale/shift invariant.
    y_ref = y[i1]
    X = Matrix{T}(undef, n, k)
    Y = Vector{T}(undef, n)
    @inbounds for r in 1:n
        base = i1 + p + r - 1
        Y[r] = dy[base]          # Δy_t
        X[r, 1] = one(T)         # constant
        X[r, 2] = y[base] - y_ref # shifted y_{t-1} (leaves slope & SE identical)
        for j in 1:p
            X[r, 2 + j] = dy[base - j]   # Δy_{t-j}
        end
    end
    return _equilibrated_qr_tstat(X, Y, 2; tol=max(T(1e-10), T(100) * eps(T)), fail_val=T(-Inf))
end

# -----------------------------------------------------------------------------
# Backward sup-ADF sequence and the two sup statistics for one series.
#
# For each end index `i2` in `swindow0:T` (so window length ≥ swindow0):
#   BSADF(i2)  = sup_{i1 ∈ 1:(i2-swindow0+1)} ADF(i1, i2)     [double-sup]
#   ADF0(i2)   = ADF(1, i2)                                    [fixed start]
# Returns (bsadf_seq, adf0_seq) both indexed over r2 = swindow0:T.
#   GSADF = maximum(bsadf_seq);  SADF = maximum(adf0_seq).
# -----------------------------------------------------------------------------
function _bsadf_sequences(y::AbstractVector{T}, swindow0::Int, p::Int) where {T<:AbstractFloat}
    Tn = length(y)
    dy = diff(y)
    m = Tn - swindow0 + 1
    bsadf = Vector{T}(undef, m)
    adf0 = Vector{T}(undef, m)
    @inbounds for (pos, i2) in enumerate(swindow0:Tn)
        best = T(-Inf)
        for i1 in 1:(i2 - swindow0 + 1)
            s = _adf_window_tstat(y, dy, i1, i2, p)
            s > best && (best = s)
        end
        bsadf[pos] = best
        adf0[pos] = _adf_window_tstat(y, dy, 1, i2, p)
    end
    return bsadf, adf0
end

# -----------------------------------------------------------------------------
# Null critical-value simulation (analytic PSY driftless random walk) or the
# Phillips–Shi (2020) wild bootstrap. Returns (sup_stats, bsadf_matrix) where
# `bsadf_matrix` is mc_reps × m (m = T - swindow0 + 1). Per-draw seeded via the
# repo's threaded-bootstrap pattern (pre-generate seeds, one Xoshiro per
# draw so results are thread-order independent).
#
# `kind` selects which sup the returned `sup_stats` records (`:gsadf` → row-max
# of BSADF, `:sadf` → max of the fixed-start ADF0 sequence). Both the BSADF and
# ADF0 matrices are returned so date-stamping uses the matching null (issue #578).
# -----------------------------------------------------------------------------
function _simulate_bubble_null(kind::Symbol, Tn::Int, swindow0::Int, p::Int,
                               mc_reps::Int, seed::Int;
                               cv_method::Symbol=:asymptotic,
                               y_sample::Union{Nothing,Vector{Float64}}=nothing)
    m = Tn - swindow0 + 1
    sup_stats = Vector{Float64}(undef, mc_reps)
    bsadf_mat = Matrix{Float64}(undef, mc_reps, m)
    adf0_mat  = Matrix{Float64}(undef, mc_reps, m)

    # Wild-bootstrap innovations (Phillips & Shi 2020): fit null AR(p) on demeaned
    # first differences to preserve short-run dynamics, and apply TIME-ALIGNED N(0,1)
    # multipliers w_t * e_t (never shuffling time indices) to preserve heteroskedasticity timing.
    wb_resid = Float64[]
    phi_null = Float64[]
    if cv_method == :wildboot
        y_sample === nothing && throw(ArgumentError("wildboot null requires the sample series"))
        dy = diff(y_sample)
        dy_d = dy .- mean(dy)
        ndy = length(dy_d)
        if p > 0 && ndy > p + 4
            Y_ar = dy_d[(p+1):end]
            X_ar = Matrix{Float64}(undef, ndy - p, p)
            @inbounds for j in 1:p
                X_ar[:, j] = dy_d[(p+1-j):(ndy-j)]
            end
            phi_hat = X_ar \ Y_ar
            # Guard stationarity of null AR(p) filter so wild-bootstrap draws stay I(1)
            comp = zeros(Float64, p, p)
            comp[1, :] .= phi_hat
            for j in 2:p
                comp[j, j-1] = 1.0
            end
            if all(isfinite, phi_hat) && maximum(abs, eigvals(comp)) < 0.98
                phi_null = phi_hat
                wb_resid = copy(dy_d)
                # Center and apply Stine DoF rescaling (k = p + 1: grand mean + p AR lags)
                # to the fitted AR(p) residual tail so its variance matches wb_resid[1:p].
                tail_resid = Y_ar .- X_ar * phi_hat
                wb_resid[(p+1):end] .= _bootstrap_residual_pool(tail_resid, p + 1;
                                                                center=true, dof_adjust=true)
            else
                phi_null = zeros(Float64, p)
                wb_resid = dy_d
            end
        else
            wb_resid = dy_d
        end
    end

    boot_rng = Xoshiro(seed)
    draw_seeds = rand(boot_rng, UInt64, mc_reps)

    _parallel_for(mc_reps) do b
        rng = Xoshiro(draw_seeds[b])
        ystar = Vector{Float64}(undef, Tn)
        if cv_method == :wildboot
            ystar[1] = 0.0
            if isempty(phi_null)
                @inbounds for t in 2:Tn
                    w = randn(rng)
                    ystar[t] = ystar[t-1] + w * wb_resid[t-1]
                end
            else
                ndy = Tn - 1
                dy_star = Vector{Float64}(undef, ndy)
                @inbounds for t in 1:p
                    dy_star[t] = randn(rng) * wb_resid[t]
                end
                @inbounds for t in (p+1):ndy
                    acc = 0.0
                    for j in 1:p
                        acc += phi_null[j] * dy_star[t - j]
                    end
                    dy_star[t] = acc + randn(rng) * wb_resid[t]
                end
                @inbounds for t in 2:Tn
                    ystar[t] = ystar[t-1] + dy_star[t-1]
                end
            end
        else
            # PSY driftless random walk: y*_t = y*_{t-1} + ε_t, ε ~ N(0,1/T).
            ystar[1] = 0.0
            s = 1.0 / sqrt(Tn)
            @inbounds for t in 2:Tn
                ystar[t] = ystar[t-1] + s * randn(rng)
            end
        end
        bs, a0 = _bsadf_sequences(ystar, swindow0, p)
        @inbounds bsadf_mat[b, :] .= bs
        @inbounds adf0_mat[b, :]  .= a0
        sup_stats[b] = kind == :sadf ? maximum(a0) : maximum(bs)
    end
    return sup_stats, bsadf_mat, adf0_mat
end

# Fetch (from cache when analytic) the simulated null arrays.
function _bubble_null_arrays(kind::Symbol, Tn::Int, swindow0::Int, p::Int,
                             mc_reps::Int, seed::Int, cv_method::Symbol,
                             y_sample::Vector{Float64}; cache::Bool=true)
    if cv_method == :asymptotic && cache
        key = (kind, Tn, swindow0, p, cv_method, mc_reps, seed)
        cached = lock(d -> get(d, key, nothing), _BUBBLE_CV_CACHE)
        cached !== nothing && return cached
        arrays = _simulate_bubble_null(kind, Tn, swindow0, p, mc_reps, seed;
                                       cv_method=:asymptotic)
        return lock(_BUBBLE_CV_CACHE) do d
            existing = get(d, key, nothing)
            existing !== nothing && return existing
            if length(d) >= _BUBBLE_CV_CACHE_CAP
                delete!(d, first(keys(d)))
            end
            d[key] = arrays
            return arrays
        end
    elseif cv_method == :asymptotic
        return _simulate_bubble_null(kind, Tn, swindow0, p, mc_reps, seed;
                                     cv_method=:asymptotic)
    else
        # Wild bootstrap depends on the sample residuals — never cached.
        return _simulate_bubble_null(kind, Tn, swindow0, p, mc_reps, seed;
                                     cv_method=:wildboot, y_sample=y_sample)
    end
end

# -----------------------------------------------------------------------------
# Date-stamping (PSY 2015): compare BSADF(r2) against its 95% CV *sequence*.
# Origination = first r2 crossing above CV; termination = first subsequent r2
# falling back below. Enforce the minimum-duration rule (episode spans at least
# ⌈log(T)⌉ observations). Returns (start, end) index pairs into the level series.
# -----------------------------------------------------------------------------
function _date_stamp(bsadf::Vector{T}, cv_seq::Vector{T}, r2_index::Vector{Int},
                     Tn::Int) where {T<:AbstractFloat}
    min_dur = max(1, ceil(Int, log(Tn)))
    episodes = Tuple{Int,Int}[]
    m = length(bsadf)
    k = 1
    while k <= m
        if bsadf[k] > cv_seq[k]
            start_idx = r2_index[k]
            kk = k + 1
            while kk <= m && bsadf[kk] > cv_seq[kk]
                kk += 1
            end
            end_idx = kk <= m ? r2_index[kk] - 1 : r2_index[m]
            if end_idx - start_idx + 1 >= min_dur
                push!(episodes, (start_idx, end_idx))
            end
            k = kk + 1
        else
            k += 1
        end
    end
    return episodes
end

# -----------------------------------------------------------------------------
# Shared core: `kind ∈ (:sadf, :gsadf)`.
# -----------------------------------------------------------------------------
function _bubble_core(y::AbstractVector{T}, kind::Symbol;
                      r0::Union{Symbol,Real}=:auto, lags::Int=0,
                      n_sim::Int=999, cv::Symbol=:asymptotic,
                      seed::Int=20240716, cache::Bool=true,
                      dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    lags >= 0 || throw(ArgumentError("lags must be ≥ 0, got $lags"))
    n_sim >= 1 || throw(ArgumentError("n_sim must be ≥ 1, got $n_sim"))
    cv ∈ (:asymptotic, :wildboot) ||
        throw(ArgumentError("cv must be :asymptotic or :wildboot"))
    Tn = length(y)
    Tn >= 20 || throw(ArgumentError("Need at least 20 observations, got $Tn"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "bubble_test")

    r0f = r0 === :auto ? T(0.01) + T(1.8) / sqrt(T(Tn)) : T(r0)
    (zero(T) < r0f < one(T)) || throw(ArgumentError("r0 must lie in (0,1), got $r0f"))
    swindow0 = max(2 * lags + 5, floor(Int, r0f * Tn))
    swindow0 <= Tn || throw(ArgumentError("minimum window exceeds sample length"))

    # Shift and prescale so both asymptotic and wildboot paths are strictly shift/scale invariant.
    y_shift = y .- y[1]
    y_scale = maximum(abs, y_shift)
    y_work = (y_scale > zero(T) && isfinite(y_scale)) ? (y_shift ./ y_scale) : y_shift

    # Sample BSADF / ADF0 sequences and sup statistics.
    bsadf_seq, adf0_seq = _bsadf_sequences(y_work, swindow0, lags)
    r2_index = collect(swindow0:Tn)
    stat = kind == :sadf ? maximum(adf0_seq) : maximum(bsadf_seq)
    seq_for_stamp = kind == :sadf ? adf0_seq : bsadf_seq

    # Null simulation → discrete order-statistic CVs aligned with (count+1)/(n_sim+1) so
    # stat > cv[α] ⟺ pval < α without boundary ties (for all α*(n_sim+1) > 1).
    y64 = Vector{Float64}(collect(float.(y_work)))
    sup_stats, bsadf_mat, adf0_mat = _bubble_null_arrays(kind, Tn, swindow0, lags,
                                                         n_sim, seed, cv, y64; cache=cache)
    sup_sorted = sort(sup_stats)
    _order_cv(sorted_v::AbstractVector{Float64}, alpha::Float64) = begin
        ns = length(sorted_v)
        k_max = max(0, ceil(Int, alpha * (ns + 1) - 1e-12) - 2)
        sorted_v[clamp(ns - k_max, 1, ns)]
    end
    cvals = Dict{Int,T}(
        10 => T(_order_cv(sup_sorted, 0.10)),
        5  => T(_order_cv(sup_sorted, 0.05)),
        1  => T(_order_cv(sup_sorted, 0.01)),
    )
    # Date-stamp against the matching null sequence: SADF stamps adf0 against
    # its own per-r2 quantiles (PWY 2011); GSADF stamps BSADF against BSADF CVs
    # (issue #578).
    m = length(r2_index)
    stamp_mat = kind == :sadf ? adf0_mat : bsadf_mat
    cv_seq = Vector{T}(undef, m)
    @inbounds for j in 1:m
        cv_seq[j] = T(quantile(view(stamp_mat, :, j), 0.95))
    end
    pval = T((count(>=(Float64(stat)), sup_stats) + 1) / (n_sim + 1))

    episodes = _date_stamp(seq_for_stamp, cv_seq, r2_index, Tn)

    return BubbleResult{T}(kind, stat, pval, cvals, seq_for_stamp, cv_seq,
                           r2_index, episodes, r0f, lags, cv, n_sim, Tn,
                           dates === nothing ? nothing : copy(dates))
end

"""
    test_sadf(y; r0=:auto, lags=0, n_sim=999, cv=:asymptotic,
              seed=nothing, rng=Random.default_rng(), dates=nothing) -> BubbleResult

Supremum Augmented Dickey-Fuller (SADF) test for explosive / rational-bubble
behaviour (Phillips, Wu & Yu 2011).

# Arguments
- `y::AbstractVector`: Time series vector (minimum length 20)

# Keyword Arguments
- `r0::Union{Symbol,Real}=:auto`: Minimum window fraction (`:auto` uses ``0.01 + 1.8 / \\sqrt{T}``)
- `lags::Int=0`: Fixed augmenting lag order for recursive ADF regressions
- `n_sim::Int=999`: Number of null Monte Carlo or wild-bootstrap replications
- `cv::Symbol=:asymptotic`: Critical value method — `:asymptotic` (simulated random-walk null) or `:wildboot` (heteroskedasticity-robust wild bootstrap)
- `seed::Union{Integer,Nothing}=nothing`: Optional RNG seed for reproducible critical values and p-values
- `rng::Random.AbstractRNG=Random.default_rng()`: Random number generator used when `seed === nothing`
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
- `BubbleResult{T}`: Right-tailed SADF statistic, Monte Carlo p-value, critical values, date-stamping sequence, and detected bubble episodes

# References
- Phillips, P. C. B., Wu, Y., & Yu, J. (2011). Explosive behavior in the 1990s
  Nasdaq: When did exuberance escalate asset values? *International Economic
  Review*, 52(1), 201-226.
"""
function test_sadf(y::AbstractVector{T}; r0::Union{Symbol,Real}=:auto,
                   lags::Int=0, n_sim::Int=999, cv::Symbol=:asymptotic,
                   seed::Union{Integer,Nothing}=nothing,
                   rng::Random.AbstractRNG=Random.default_rng(),
                   dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    eff_rng = _resolve_repro_rng(rng, seed)
    eff_seed = seed !== nothing ? Int(seed) : Int(rand(eff_rng, UInt32))
    _bubble_core(y, :sadf; r0=r0, lags=lags, n_sim=n_sim, cv=cv,
                 seed=eff_seed, cache=(seed !== nothing), dates=dates)
end
test_sadf(y::AbstractVector; kwargs...) = test_sadf(float.(collect(y)); kwargs...)

"""
    test_gsadf(y; r0=:auto, lags=0, n_sim=999, cv=:asymptotic,
               seed=nothing, rng=Random.default_rng(), dates=nothing) -> BubbleResult

Generalized supremum ADF (GSADF) test with backward sup-ADF (BSADF)
date-stamping (Phillips, Shi & Yu 2015).

# Arguments
- `y::AbstractVector`: Time series vector (minimum length 20)

# Keyword Arguments
- `r0::Union{Symbol,Real}=:auto`: Minimum window fraction (`:auto` uses ``0.01 + 1.8 / \\sqrt{T}``)
- `lags::Int=0`: Fixed augmenting lag order for recursive ADF regressions
- `n_sim::Int=999`: Number of null Monte Carlo or wild-bootstrap replications
- `cv::Symbol=:asymptotic`: Critical value method — `:asymptotic` (simulated random-walk null) or `:wildboot` (heteroskedasticity-robust wild bootstrap)
- `seed::Union{Integer,Nothing}=nothing`: Optional RNG seed for reproducible critical values and p-values
- `rng::Random.AbstractRNG=Random.default_rng()`: Random number generator used when `seed === nothing`
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional observation date labels

# Returns
- `BubbleResult{T}`: Right-tailed GSADF statistic, Monte Carlo p-value, critical values, BSADF date-stamping sequence, and detected bubble episodes

# References
- Phillips, P. C. B., Shi, S., & Yu, J. (2015). Testing for multiple bubbles:
  Historical episodes of exuberance and collapse in the S&P 500. *International
  Economic Review*, 56(4), 1043-1078.
- Phillips, P. C. B., & Shi, S. (2020). Real-time monitoring of asset markets:
  Bubbles and crises. In *Handbook of Statistics* 42, 61-80 (wild bootstrap).
"""
function test_gsadf(y::AbstractVector{T}; r0::Union{Symbol,Real}=:auto,
                    lags::Int=0, n_sim::Int=999, cv::Symbol=:asymptotic,
                    seed::Union{Integer,Nothing}=nothing,
                    rng::Random.AbstractRNG=Random.default_rng(),
                    dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    eff_rng = _resolve_repro_rng(rng, seed)
    eff_seed = seed !== nothing ? Int(seed) : Int(rand(eff_rng, UInt32))
    _bubble_core(y, :gsadf; r0=r0, lags=lags, n_sim=n_sim, cv=cv,
                 seed=eff_seed, cache=(seed !== nothing), dates=dates)
end
test_gsadf(y::AbstractVector; kwargs...) = test_gsadf(float.(collect(y)); kwargs...)
