# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Structural break tests for factor models.

Implements three tests for structural instability in factor models:
- Breitung & Eickmeier (2011): per-series loading-break LM statistics, pooled
- Chen, Dolado & Gonzalo (2014): big break, via instability of the regression of
  the first estimated factor on the remaining ones
- Han & Inoue (2015): Loading instability with unknown break (sup-Wald)

All three treat the break date as unknown, so all three are suprema over a trimmed
grid of candidate dates and none of them is χ²: the reference distribution is
Andrews (1993)/Hansen (1997) for the regression-based Chen-Dolado-Gonzalo
statistic and a simulated null pool conditional on the estimated factors for the
two pooled statistics (Breitung-Eickmeier, issue #583; Han-Inoue, issue #605).

References:
- Breitung, J., & Eickmeier, S. (2011). Testing for structural breaks in dynamic
  factor models. Journal of Econometrics, 163(1), 71-84.
- Chen, L., Dolado, J. J., & Gonzalo, J. (2014). Detecting big structural breaks
  in large factor models. Journal of Econometrics, 180(1), 30-48.
- Han, X., & Inoue, A. (2015). Tests for parameter instability in dynamic factor
  models. Econometric Theory, 31(5), 1117-1152.
"""

# =============================================================================
# Main API
# =============================================================================

"""
    test_factor_break(X, r; method=:breitung_eickmeier) -> FactorBreakResult
    test_factor_break(fm::FactorModel; method=:breitung_eickmeier) -> FactorBreakResult
    test_factor_break(X; method=:chen_dolado_gonzalo) -> FactorBreakResult

Test for structural breaks in factor models.

# Methods
- `:breitung_eickmeier` — Breitung & Eickmeier (2011) pooled loading-stability LM test
- `:chen_dolado_gonzalo` — Chen, Dolado & Gonzalo (2014) big-break regression sup-LM test
- `:han_inoue` — Han & Inoue (2015) sup-Wald loading instability test

# Arguments
- `X`: Data matrix (T × N), observations × variables
- `r`: Number of factors (required for :breitung_eickmeier and :han_inoue; for
  :chen_dolado_gonzalo it is selected by Bai-Ng IC2 when omitted)
- `fm`: Estimated `FactorModel` (alternative to providing X and r)

# Keyword Arguments
- `method::Symbol=:breitung_eickmeier`: Test method (`:breitung_eickmeier`, `:chen_dolado_gonzalo`, or `:han_inoue`; default `:chen_dolado_gonzalo` when `r` is omitted)
- `nsim`, `nboot`, `seed`: control the simulated null reference. For `:breitung_eickmeier`,
  `nsim = 0` picks `clamp(100N, 2000, 20000)` per-series draws and `nboot` controls pooled
  bootstrap draws. For `:han_inoue`, default `nsim = 0` uses the analytic Andrews (1993)
  sup-Wald distribution, while setting `nsim > 0` (or non-default `nboot`/`seed`) simulates
  the finite-sample discrete-grid Brownian-bridge null using `seed`. Ignored by
  `:chen_dolado_gonzalo`. The default seeds make p-values reproducible across calls.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
`FactorBreakResult{T}` with test statistic, p-value, estimated break date, and
method. For `:breitung_eickmeier`, `series_statistics` and `series_break_dates`
carry each series' own sup statistic and maximizing date; `report`/`show`
list the largest ones. They identify the breaking series when a modest subset of
the panel breaks — a break large enough to rotate the estimated factor space
(e.g. half the panel flipping sign) elevates the stable series' statistics too,
because loading breaks are only identified relative to the factor normalization.

# Examples
```julia
X = randn(200, 50)
result = test_factor_break(X, 3; method=:breitung_eickmeier)
result.pvalue < 0.05 && println("Reject loading stability at 5%")

# Using FactorModel dispatch
fm = estimate_factors(X, 3)
result = test_factor_break(fm; method=:han_inoue)

# Chen-Dolado-Gonzalo does not require r
result = test_factor_break(X; method=:chen_dolado_gonzalo)
```
"""
function test_factor_break(X::AbstractMatrix{T}, r::Int;
                           method::Symbol=:breitung_eickmeier,
                           dates::Union{Nothing,AbstractVector}=nothing,
                           kwargs...) where {T<:AbstractFloat}
    method ∈ (:breitung_eickmeier, :chen_dolado_gonzalo, :han_inoue) ||
        throw(ArgumentError("method must be :breitung_eickmeier, :chen_dolado_gonzalo, or :han_inoue; got :$method"))

    T_obs, N = size(X)
    T_obs < 30 && throw(ArgumentError("Time series too short (T=$T_obs), need at least 30 observations"))
    _validate_data(X, "X")
    dts = _coerce_model_dates(dates; len=T_obs)

    res = if method == :breitung_eickmeier
        _breitung_eickmeier_test(X, r; kwargs...)
    elseif method == :chen_dolado_gonzalo
        _chen_dolado_gonzalo_test(X, r; kwargs...)
    else  # :han_inoue
        _han_inoue_test(X, r; kwargs...)
    end
    return dts === nothing ? res : _attach_dates(res, dts)
end

# FactorModel dispatch
function test_factor_break(fm::FactorModel{T};
                           method::Symbol=:breitung_eickmeier,
                           dates::Union{Nothing,AbstractVector}=fm.dates,
                           kwargs...) where {T<:AbstractFloat}
    test_factor_break(fm.X, fm.r; method=method, dates=dates, kwargs...)
end

# Matrix-only dispatch (default to chen_dolado_gonzalo which doesn't need r)
function test_factor_break(X::AbstractMatrix{T};
                           method::Symbol=:chen_dolado_gonzalo,
                           dates::Union{Nothing,AbstractVector}=nothing,
                           kwargs...) where {T<:AbstractFloat}
    method ∈ (:breitung_eickmeier, :chen_dolado_gonzalo, :han_inoue) ||
        throw(ArgumentError("method must be :breitung_eickmeier, :chen_dolado_gonzalo, or :han_inoue; got :$method"))

    if method ∈ (:breitung_eickmeier, :han_inoue)
        throw(ArgumentError("Method :$method requires the number of factors r. Use test_factor_break(X, r; method=:$method)"))
    end

    T_obs, N = size(X)
    T_obs < 30 && throw(ArgumentError("Time series too short (T=$T_obs), need at least 30 observations"))
    _validate_data(X, "X")
    dts = _coerce_model_dates(dates; len=T_obs)

    res = _chen_dolado_gonzalo_test(X; kwargs...)
    return dts === nothing ? res : _attach_dates(res, dts)
end

# Float64 fallbacks
test_factor_break(X::AbstractMatrix, r::Int; kwargs...) =
    test_factor_break(Float64.(X), r; kwargs...)
test_factor_break(X::AbstractMatrix; kwargs...) =
    test_factor_break(Float64.(X); kwargs...)

# =============================================================================
# Breitung-Eickmeier (2011) — Pooled per-series loading-stability LM test
# =============================================================================

"""
Default seed for the null reference draws of the pooled Breitung-Eickmeier test.
Fixed so repeated calls on the same data return the same p-value.
"""
const _BE_NULL_SEED = 20110711

"""
    _breitung_eickmeier_test(X, r; trimming, nsim, nboot, seed) -> FactorBreakResult

Breitung-Eickmeier (2011) pooled test for instability of the factor loadings.

For every series `i` the auxiliary regression

    x_it = λ_i'F̂_t + δ_i'F̂_t·1(t > τ) + e_it

is tested for `H₀: δ_i = 0` by the LM statistic

    LM_i(τ) = S_i(τ)'[A₁(τ)⁻¹ + A₂(τ)⁻¹]S_i(τ) / σ̂_i²,

with `S_i(τ) = Σ_{t≤τ}F̂_t·ê_it` the partial sum of the full-sample loading scores,
`A₁(τ) = Σ_{t≤τ}F̂_tF̂_t'`, `A₂(τ) = F̂'F̂ − A₁(τ)`, and `σ̂_i²` the full-sample
idiosyncratic variance. `LM_i(τ)` is algebraically the Chow-Wald statistic for
equality of the pre- and post-break loadings of series `i` and is asymptotically
`χ²(r)` at a *fixed* `τ`.

The break date is unknown here, so the series-level statistic is the supremum
`M_i = sup_τ LM_i(τ)` over the trimmed grid — which is *not* `χ²(r)`, so neither
`χ²(r)` moments nor a `χ²(N·r)` bar is a valid reference. Instead the
null distribution of `M_i` conditional on `F̂` is obtained by simulation: `nsim`
independent `N(0,1)` series of length `T` are projected off `F̂` and run through the
same path, giving a reference pool `{M_b}`. The panel statistic is the standardized
pooled sum

    Z = (Σ_i M_i − N·μ̂) / (σ̂·√N),

`μ̂`, `σ̂` the pool mean and standard deviation, and the p-value is the upper-tail
Monte Carlo p-value of `Σ_i M_i` obtained by resampling `N` pool draws `nboot`
times (this handles the right skewness of `M_i` that a normal approximation to the
sum would miss). The reported break date is the maximizer of the pooled path
`Σ_i LM_i(τ)`; the per-series suprema and their dates are stored on the result as
`series_statistics`/`series_break_dates`.

Simulated size at 5% nominal is 0.023 (`T = 200, N = 60, r = 3`), 0.040 (100, 20, 2),
0.030 (300, 120, 3), 0.017 (60, 30, 2) and 0.043 (35, 8, 2) — mildly conservative,
with power 1.000 against a break in half or a quarter of the loadings. Two caveats:
the reference pool is drawn iid, so strongly autocorrelated `e_it` would leave the
test over-sized; and with near-nonstationary factors (AR(0.9)) it turns very
conservative (0.007).

A break that flips *every* loading is not an alternative this or any of the three
tests can see, and none of them reject it (0.035 here): `X = F̃Λ'` with
`F̃ = F·sign(t − τ)` fits the same data with stable loadings, so nothing is
identified.
"""
function _breitung_eickmeier_test(X::AbstractMatrix{T}, r::Int;
                                  trimming::Real=0.15, nsim::Int=0,
                                  nboot::Int=2000,
                                  seed::Union{Integer,Nothing}=nothing,
                                  rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    T_obs, N = size(X)
    validate_factor_inputs(T_obs, N, r)
    (zero(T) < T(trimming) < T(0.5)) || throw(ArgumentError("trimming must be in (0, 0.5); got $trimming"))
    nsim >= 0 || throw(ArgumentError("nsim must be non-negative; got $nsim"))
    nboot > 0 || throw(ArgumentError("nboot must be positive; got $nboot"))

    # Estimate factors from the full sample; F̂'F̂/T = Iᵣ by construction
    fm = estimate_factors(X, r; standardize=true)
    F_hat = fm.factors    # T × r
    X_std = _standardize(X)

    # Full-sample loadings and residuals: Λ̂ = X'F̂(F̂'F̂)⁻¹, Ê = X − F̂Λ̂'
    FtF_inv = robust_inv(F_hat' * F_hat)
    Lambda_T = X_std' * F_hat * FtF_inv          # N × r
    E_hat = X_std - F_hat * Lambda_T'            # T × N
    sigma2 = max.(vec(sum(abs2, E_hat; dims=1)) ./ T(T_obs), T(1e-10))

    # Trimmed range: [0.15T, 0.85T]
    trim = max(round(Int, T(trimming) * T_obs), r + 1)
    t_start = trim
    t_end = T_obs - trim

    if t_start >= t_end
        # Insufficient observations for meaningful test
        return FactorBreakResult{T}(zero(T), one(T), nothing, :breitung_eickmeier,
                                    r, T_obs, N)
    end

    M, series_dates, pooled_path, _ = _be_sup_lm_path(F_hat, E_hat, sigma2, t_start, t_end)
    break_date = t_start + argmax(pooled_path) - 1

    # Simulated null reference for sup_τ LM(τ), conditional on the estimated factors
    n_draw = nsim > 0 ? nsim : clamp(100 * N, 2000, 20_000)
    rng_use = seed !== nothing ? Xoshiro(seed) :
              (rng !== Random.default_rng() ? rng : Xoshiro(_BE_NULL_SEED))
    pool = _be_null_pool(F_hat, t_start, t_end, n_draw, rng_use)

    mu = mean(pool)
    sd = max(std(pool), T(1e-10))
    obs = sum(M)
    stat = (obs - T(N) * mu) / (sd * sqrt(T(N)))
    pval = _be_pooled_pvalue(obs, pool, N, rng_use, nboot)

    FactorBreakResult{T}(stat, pval, break_date, :breitung_eickmeier, r, T_obs, N,
                         M, series_dates)
end

"""
    _be_sup_lm_path(F, E, sigma2, t_start, t_end) -> (M, dates, pooled, paths)

Series-by-series sup-LM statistics for a loading break over `t_start:t_end`.

Returns the per-series suprema `M` (length `N`), their maximizing dates, the
pooled path `Σ_i LM_i(τ)`, and the full per-series paths (`(t_end-t_start+1) × N`,
`paths[τ-t_start+1, i] = LM_i(τ)` — the Han-Inoue panel resampling needs whole
paths, not just their suprema). `A₁(τ)` and the score partial sums `S_i(τ)` are
both accumulated recursively, so the whole path costs `O(T·N·r + T·r³)` rather
than one subsample regression per candidate date.
"""
function _be_sup_lm_path(F::AbstractMatrix{T}, E::AbstractMatrix{T},
                         sigma2::AbstractVector{T},
                         t_start::Int, t_end::Int) where {T<:AbstractFloat}
    T_obs, r = size(F)
    N = size(E, 2)
    A = Matrix{T}(F' * F)
    A1 = zeros(T, r, r)
    C = zeros(T, r, N)      # C[:, i] = Σ_{s≤t} F_s·e_si
    GC = similar(C)
    f = Vector{T}(undef, r)
    M = fill(T(-Inf), N)
    dates = zeros(Int, N)
    pooled = Vector{T}(undef, t_end - t_start + 1)
    paths = Matrix{T}(undef, t_end - t_start + 1, N)

    @inbounds for t in 1:t_end
        for j in 1:r
            f[j] = F[t, j]
        end
        for l in 1:r, j in 1:r
            A1[j, l] += f[j] * f[l]
        end
        for i in 1:N
            e_ti = E[t, i]
            for j in 1:r
                C[j, i] += f[j] * e_ti
            end
        end
        t < t_start && continue

        # Var(λ̂₁ − λ̂₂) = σ²(A₁⁻¹ + A₂⁻¹); the score form below is identical
        G = Matrix{T}(robust_inv(A1) + robust_inv(A - A1))
        mul!(GC, G, C)
        total = zero(T)
        for i in 1:N
            q = zero(T)
            for j in 1:r
                q += C[j, i] * GC[j, i]
            end
            lm_i = max(q / sigma2[i], zero(T))
            total += lm_i
            paths[t-t_start+1, i] = lm_i
            if lm_i > M[i]
                M[i] = lm_i
                dates[i] = t
            end
        end
        pooled[t-t_start+1] = total
    end

    return M, dates, pooled, paths
end

"""
    _be_null_pool(F, t_start, t_end, nsim, rng) -> Vector

Draw `nsim` values of `sup_τ LM(τ)` under H₀ conditional on the estimated factors
`F`: each draw is an `N(0,1)` series projected off `F` (mirroring the way the real
residuals are orthogonal to `F` by construction) and pushed through
[`_be_sup_lm_path`](@ref). Generated in column chunks to bound memory.
"""
function _be_null_pool(F::AbstractMatrix{T}, t_start::Int, t_end::Int,
                       nsim::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    T_obs = size(F, 1)
    FtF_inv = robust_inv(F' * F)
    pool = Vector{T}(undef, nsim)
    chunk = 2000
    done = 0
    while done < nsim
        b = min(chunk, nsim - done)
        U = randn(rng, T, T_obs, b)
        U .-= F * (FtF_inv * (F' * U))
        s2 = max.(vec(sum(abs2, U; dims=1)) ./ T(T_obs), T(1e-10))
        M_b, _, _, _ = _be_sup_lm_path(F, U, s2, t_start, t_end)
        copyto!(view(pool, (done+1):(done+b)), M_b)
        done += b
    end
    return pool
end

"""
    _be_pooled_pvalue(obs, pool, N, rng, nboot) -> p

Upper-tail Monte Carlo p-value for the pooled sum `Σ_i M_i`: resample `N` draws
(with replacement) from the null `pool` `nboot` times and compare their sums to
`obs`. Uses the `(1 + #{≥})/(nboot + 1)` convention, so `p` is never exactly zero.
"""
function _be_pooled_pvalue(obs::T, pool::Vector{T}, N::Int,
                           rng::AbstractRNG, nboot::Int) where {T<:AbstractFloat}
    B = length(pool)
    count = 0
    @inbounds for _ in 1:nboot
        s = zero(T)
        for _ in 1:N
            s += pool[rand(rng, 1:B)]
        end
        s >= obs && (count += 1)
    end
    return T((count + 1) / (nboot + 1))
end

# =============================================================================
# Chen-Dolado-Gonzalo (2014) — Big break in the loadings, regression-based
# =============================================================================

"""
    _chen_dolado_gonzalo_test(X, r; trimming=0.15) -> FactorBreakResult

Chen-Dolado-Gonzalo (2014) regression-based test for a big break in the loadings.

A big break in `Λ` inflates the number of principal components needed to span the
common space, so the extra estimated factor is a *mixture* of the pre- and
post-break factor spaces. CDG exploit this: regress the first estimated factor on
the remaining ones,

    F̂_1t = c + β'F̂_{2:r,t} + u_t,

whose coefficients are constant (and zero, PCA factors being orthogonal in the full
sample) under `H₀`, but shift at the break date under `H₁`. The test is therefore a
sup-Wald/LM test for parameter instability in that regression over the trimmed grid
`π ∈ [trimming, 1−trimming]`, with `p = r` parameters (intercept plus `r−1` slopes)
subject to break, and the break date is the maximizer. With `r = 1` there are no
other factors and the regression degenerates to a test for a mean shift in `F̂_1`.

The p-value comes from the same Hansen (1997) sup-Wald tables used by
[`test_andrews`](@ref) (`_andrews_pvalue`, `p = r`), the correct null reference for
a supremum over unknown break dates, avoiding any invalid `χ²(r_max)` comparison.

Estimated factors are serially correlated, so the statistic needs a HAC long-run
variance of the moments `Z_t·u_t`; see [`_sup_lm_hac`](@ref) for the bandwidth
choice, which drives both size and power here.

Whether to supply `r` is a real trade-off, not a formality. Under a big break the
full-sample Bai-Ng criterion inflates `r̂` (≈ 6 on an `r = 3` panel whose loadings
break) — that inflation is the mechanism the test exploits, but each extra regressor
also raises the sup-Wald critical value. Neither call dominates; at 5% on `T = 200,
N = 60, r = 3` panels breaking at `T/2` (200 reps):

| share of series that break | `r = 3` supplied | no `r` (IC2) |
|---|---|---|
| half the panel | 0.690 | 0.405 |
| a quarter of the panel | 0.150 | 0.455 |

Both calls hold their size (0.043); IC2 recovers `r̂ = 3.01` on average under H₀.

Size is 0.04 with iid factors and 0.043 with AR(0.7) ones, but 0.113 with AR(0.9)
factors: near-nonstationary factors are the one regime where the HAC correction
does not keep up, and the test over-rejects there.
"""
function _chen_dolado_gonzalo_test(X::AbstractMatrix{T}, r::Union{Int,Nothing}=nothing;
                                   trimming::Real=0.15,
                                   nsim::Union{Int,Nothing}=nothing,
                                   nboot::Union{Int,Nothing}=nothing,
                                   seed::Union{Integer,Nothing}=nothing,
                                   rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    T_obs, N = size(X)
    (zero(T) < T(trimming) < T(0.5)) || throw(ArgumentError("trimming must be in (0, 0.5); got $trimming"))

    # Number of factors: as supplied, else Bai-Ng IC2 over the usual r_max grid
    r_use = r === nothing ? _cdg_select_r(X) : r
    validate_factor_inputs(T_obs, N, r_use)

    fm = estimate_factors(X, r_use; standardize=true)
    F_hat = fm.factors    # T × r, F̂'F̂/T = Iᵣ

    y = F_hat[:, 1]
    Z = r_use >= 2 ? hcat(ones(T, T_obs), F_hat[:, 2:r_use]) :
                     reshape(ones(T, T_obs), T_obs, 1)
    k = size(Z, 2)

    stat, break_date = _sup_lm_hac(y, Z, T(trimming))

    if break_date === nothing
        # No valid candidate dates after trimming
        return FactorBreakResult{T}(zero(T), one(T), nothing, :chen_dolado_gonzalo,
                                    r_use, T_obs, N)
    end

    pval = _andrews_pvalue(stat, k, :sup, T; trimming=T(trimming))

    FactorBreakResult{T}(stat, pval, break_date, :chen_dolado_gonzalo, r_use, T_obs, N)
end

"""
    _cdg_select_r(X) -> Int

Number of factors for the CDG test when the caller does not supply one: Bai-Ng
(2002) IC2 over `r = 1, …, min(⌊√min(T,N)⌋, 10)`, the same `r_max` rule the previous
eigenvalue-ratio implementation used.
"""
function _cdg_select_r(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    T_obs, N = size(X)
    r_max = clamp(floor(Int, sqrt(min(T_obs, N))), 1, 10)
    r_max == 1 && return 1
    return argmin(select_factors(X, r_max).IC2)
end

"""
    _sup_lm_hac(y, Z, trimming; bandwidth=:nw94) -> (stat, break_date)

Sup-LM statistic for a break in the coefficients of `y = Zβ + u` at an unknown date.

With `h_t = Z_t·û_t` built from the *null-restricted* (full-sample) residuals,
`S(τ) = T^{-1/2}Σ_{t≤τ}h_t` and `Ω̂` a Newey-West long-run variance of `h_t`,

    LM(π) = S(τ)'Ω̂⁻¹S(τ) / (π(1−π)),   π = τ/T,

maximized over the trimmed grid. This is the score form of the Wald statistic
comparing pre- and post-break OLS estimates (`β̂₁ − β̂₂ = −M⁻¹S(τ)/(√T·π(1−π))`,
`M = Z'Z/T`) and its limit is Andrews' (1993) sup-Wald distribution with
`p = size(Z, 2)`, so `_andrews_pvalue(·, p, :sup)` applies. `break_date` is
`nothing` when trimming leaves no candidate date.

A HAC variance is needed because estimated factors are serially correlated; with a
homoskedastic-iid variance the test over-rejects badly. The bandwidth rule matters
more than usual, because `Ω̂` sits in the denominator of a supremum. Measured on
`T = 200, N = 60, r = 3` panels (300/200 reps, 5% nominal, break = half the loadings
flipping sign at `T/2`):

| bandwidth | size | power |
|---|---|---|
| `:andrews` (Andrews 1991 plug-in) | 0.020 | 0.415 |
| `:nw94` (Newey-West 1994) | 0.043 | 0.690 |
| fixed 8 | 0.027 | 0.760 |
| fixed 4 | 0.150 | 0.905 |
| fixed 2 | 0.390 | 0.945 |

`:nw94` is the default: the Andrews plug-in over-smooths these product moments
(mean bandwidth ≈ 9.6) and leaves the test conservative, while short fixed
bandwidths buy power with badly inflated size. Estimating `Ω̂(τ)` under the
*alternative* at each candidate date was also tried and is a trap — the supremum
then selects dates where the denominator happens to be small, and size rose to 0.55.
"""
function _sup_lm_hac(y::AbstractVector{T}, Z::AbstractMatrix{T},
                     trimming::T; bandwidth=:nw94) where {T<:AbstractFloat}
    n, k = size(Z)
    t1 = max(k + 1, ceil(Int, trimming * n))
    t2 = min(n - k, floor(Int, (one(T) - trimming) * n))
    t1 <= t2 || return (zero(T), nothing)

    beta = robust_inv(Z' * Z) * (Z' * y)
    u = y - Z * beta
    H = Z .* u                                     # n × k moments h_t = Z_t·u_t
    Omega = Matrix{T}(lrvar(H; demean=false, bandwidth=bandwidth))
    Omega_inv = Matrix{T}(robust_inv(Omega))

    S = zeros(T, k)
    scale = one(T) / sqrt(T(n))
    stat = zero(T)
    break_date = t1
    @inbounds for t in 1:t2
        for j in 1:k
            S[j] += H[t, j] * scale
        end
        t < t1 && continue
        pi_t = T(t) / T(n)
        lm_t = dot(S, Omega_inv * S) / (pi_t * (one(T) - pi_t))
        if lm_t > stat
            stat = lm_t
            break_date = t
        end
    end
    return (max(stat, zero(T)), break_date)
end

# =============================================================================
# Han-Inoue (2015) — HAC Factor Second-Moment Instability Test
# =============================================================================

const _HI_NULL_SEED = 20151031

"""
    _han_inoue_test(X, r; trimming=0.15, kernel=:bartlett, bandwidth=:nw94,
                    nsim=0, nboot=2000, seed=_HI_NULL_SEED) -> FactorBreakResult

Han & Inoue (2015, *Econometric Theory* 31(5), 1117–1152) sup-Wald test for a common
structural break in factor loadings based on the second moments of estimated PCA factors.

With PCA factors normalized to `F̂'F̂ / T = I_r`, a loading break induces a break in the
second-moment matrix of the pseudo-factors `F̂_t`. Forming the `q = r(r+1)/2` moment vector

    H_t = vech(F̂_t F̂_t' - I_r),   S(τ) = T^{-1/2} Σ_{t=1}^τ H_t,

and its HAC long-run covariance `Ω̂ = lrcov(H; kernel, bandwidth, demean=false)` (robust
to both serially correlated factors and serially correlated idiosyncratic errors), the
sup-Wald statistic

    W = sup_{τ ∈ [π₀T, (1-π₀)T]} S(τ)' Ω̂⁻¹ S(τ) / [π(1 - π)],   π = τ / T,

follows Andrews' (1993) sup-Wald limiting distribution with `q = r(r+1)/2` degrees of
freedom and trimming fraction `π₀` (`_andrews_pvalue(W, q, :sup; trimming=trimming)`).
"""
function _han_inoue_test(X::AbstractMatrix{T}, r::Int;
                         trimming::Real=0.15,
                         kernel::Symbol=:bartlett,
                         bandwidth=:nw94,
                         nsim::Union{Int,Nothing}=nothing, nboot::Int=2000,
                         seed::Union{Integer,Nothing}=nothing,
                         rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    T_obs, N = size(X)
    validate_factor_inputs(T_obs, N, r)
    (zero(T) < T(trimming) < T(0.5)) || throw(ArgumentError("trimming must be in (0, 0.5); got $trimming"))
    (nsim === nothing || nsim >= 0) || throw(ArgumentError("nsim must be non-negative; got $nsim"))
    nboot > 0 || throw(ArgumentError("nboot must be positive; got $nboot"))

    # Estimate full-sample PCA factors; normalized so F̂'F̂ / T = I_r
    fm = estimate_factors(X, r; standardize=true)
    F_hat = fm.factors    # T × r

    # Moment matrix H_t = vech(F̂_t F̂_t' - I_r), T × q with q = r(r+1)/2
    q = (r * (r + 1)) ÷ 2
    H = Matrix{T}(undef, T_obs, q)
    @inbounds for t in 1:T_obs
        col = 0
        for i in 1:r
            fi = F_hat[t, i]
            for j in i:r
                col += 1
                H[t, col] = fi * F_hat[t, j] - (i == j ? one(T) : zero(T))
            end
        end
    end
    H .-= mean(H; dims=1)

    t_start = max(q + 1, ceil(Int, T(trimming) * T_obs))
    t_end = min(T_obs - q, floor(Int, (one(T) - T(trimming)) * T_obs))
    if t_start > t_end
        return FactorBreakResult{T}(zero(T), one(T), nothing, :han_inoue, r, T_obs, N)
    end

    # HAC long-run covariance of H_t (robust to serial correlation in factors & errors)
    Omega = Matrix{T}(lrcov(H; kernel=kernel, bandwidth=bandwidth, demean=false))
    Omega_inv = Matrix{T}(robust_inv(Symmetric((Omega + Omega') / 2)))

    S = zeros(T, q)
    scale = one(T) / sqrt(T(T_obs))
    stat = zero(T)
    break_date = t_start
    @inbounds for t in 1:t_end
        for j in 1:q
            S[j] += H[t, j] * scale
        end
        t < t_start && continue
        pi_t = T(t) / T(T_obs)
        w_t = dot(S, Omega_inv * S) / (pi_t * (one(T) - pi_t))
        if w_t > stat
            stat = w_t
            break_date = t
        end
    end

    stat = max(stat, zero(T))
    nsim_pos = nsim !== nothing && nsim > 0
    nsim_zero = nsim !== nothing && nsim == 0
    has_explicit_seed = seed !== nothing && seed != _HI_NULL_SEED
    has_explicit_rng = rng !== Random.default_rng()
    use_sim = nsim_pos || (!nsim_zero && (nboot != 2000 || has_explicit_seed || has_explicit_rng))
    pval = if use_sim
        n_draws = nsim_pos ? Int(nsim) : nboot
        rng_sim = seed !== nothing ? Random.Xoshiro(UInt64(seed)) :
                  (has_explicit_rng ? rng : Random.Xoshiro(UInt64(_HI_NULL_SEED)))
        Z = Matrix{Float64}(undef, T_obs, q)
        Sb = Vector{Float64}(undef, q)
        inv_sqrt_T = 1.0 / sqrt(Float64(T_obs))
        exceed = 0
        stat64 = Float64(stat)
        for _ in 1:n_draws
            randn!(rng_sim, Z)
            # Bridge centering: demean each column so cumulative sum ends at 0
            @inbounds for j in 1:q
                m_j = 0.0
                for t in 1:T_obs
                    m_j += Z[t, j]
                end
                m_j /= Float64(T_obs)
                for t in 1:T_obs
                    Z[t, j] -= m_j
                end
            end
            fill!(Sb, 0.0)
            sup_b = 0.0
            @inbounds for t in 1:t_end
                s2 = 0.0
                for j in 1:q
                    Sb[j] += Z[t, j] * inv_sqrt_T
                    s2 += Sb[j] * Sb[j]
                end
                t < t_start && continue
                pi_t = Float64(t) / Float64(T_obs)
                w_b = s2 / (pi_t * (1.0 - pi_t))
                w_b > sup_b && (sup_b = w_b)
            end
            sup_b >= stat64 && (exceed += 1)
        end
        T((exceed + 1) / (n_draws + 1))
    else
        _andrews_pvalue(stat, q, :sup, T; trimming=T(trimming))
    end

    FactorBreakResult{T}(stat, pval, break_date, :han_inoue, r, T_obs, N)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::FactorBreakResult{T}) where {T}
    method_label = Dict(
        :breitung_eickmeier => "Breitung-Eickmeier (2011) Pooled LM",
        :chen_dolado_gonzalo => "Chen-Dolado-Gonzalo (2014) Regression Sup-LM",
        :han_inoue => "Han-Inoue (2015) Sup-Wald",
    )
    label = get(method_label, r.method, string(r.method))

    spec_data = Any[
        "H₀"            "Factor loadings are stable";
        "H₁"            "Structural break in factor loadings";
        "Method"         label;
        "Factors"        r.n_factors;
        "Variables (N)"  r.n_vars;
        "Time (T)"       r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "Factor Model Structural Break Test",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    stars = _significance_stars(r.pvalue)
    stat_str = isempty(stars) ? _fmt(r.statistic; digits=4) : string(_fmt(r.statistic; digits=4), " ", stars)
    has_dates = r.dates !== nothing && !isempty(r.dates)
    if r.break_date !== nothing
        bd = r.break_date
        bd_lbl = (has_dates && 1 <= bd <= length(r.dates)) ? "Break date" : "Break date (index)"
        bd_val = (has_dates && 1 <= bd <= length(r.dates)) ? string(r.dates[bd], " (obs ", bd, ")") : bd
        results_data = Any[
            "Test statistic" stat_str;
            "P-value" _format_pvalue(r.pvalue);
            bd_lbl bd_val
        ]
    else
        results_data = Any[
            "Test statistic" stat_str;
            "P-value" _format_pvalue(r.pvalue)
        ]
    end
    _pretty_table(io, results_data;
        title = "Results",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )

    if r.series_statistics !== nothing
        k = min(5, length(r.series_statistics))
        ord = partialsortperm(r.series_statistics, 1:k; rev=true)
        series_data = Matrix{Any}(undef, k, 3)
        for (row, i) in enumerate(ord)
            series_data[row, 1] = i
            series_data[row, 2] = _fmt(r.series_statistics[i]; digits=4)
            sbd = r.series_break_dates[i]
            series_data[row, 3] = (has_dates && 1 <= sbd <= length(r.dates)) ?
                                  string(r.dates[sbd], " (obs ", sbd, ")") : sbd
        end
        _pretty_table(io, series_data;
            title = "Largest per-series break statistics",
            column_labels = ["Series", "Sup statistic", "Break date"],
            alignment = [:r, :r, :r],
        )
    end

    reject = r.pvalue < 0.05
    conclusion = if reject && r.break_date !== nothing
        bd = r.break_date
        loc = (has_dates && 1 <= bd <= length(r.dates)) ?
              string(r.dates[bd], " (obs ", bd, ")") : string("observation ", bd)
        "Reject H₀ at 5% level: evidence of loading instability at $loc"
    elseif reject
        "Reject H₀ at 5% level: evidence of loading instability"
    else
        "Fail to reject H₀: factor loadings appear stable"
    end
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end
