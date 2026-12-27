# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Identification of SVAR shocks via time-varying volatility (Lewis 2021).

Parameterises ``B₀ = L Q(θ)`` with Givens angles (as in `identify_gmm_moments`)
and estimates ``θ`` from Lewis (2021, *REStud*, §2.2) time-varying volatility
cross-moments — ``E[e_{it} e_{jt} (e²_{i,t−k} − 1)] = 0`` for ordered ``i ≠ j``
together with ``E[e_{it} e_{jt} e_{i,t−k} e_{j,t−k}] = 0`` for ``i < j, k ≥ 1`` —
using the package GMM kernel. No variance law is assumed: squared and cross-product
candidate shocks serve as their own volatility proxies. Identification requires
persistent, non-proportional shock-specific volatility dynamics; a rotation-invariant
differential-volatility portmanteau diagnostic flags weak identification (homoskedastic
or proportional variances) instead of returning a silent wrong ``B₀``.

References:
- Lewis, D. J. (2021). "Identifying Shocks via Time-Varying Volatility."
  Review of Economic Studies 88(6), 3086–3124.
"""


# =============================================================================
# Result Type
# =============================================================================

"""
    LewisTVVResult{T} <: AbstractNonGaussianSVAR

Result from Lewis (2021) TVV-ID estimation.

# Fields
- `B0::Matrix{T}` — structural impact matrix (n × n)
- `Q::Matrix{T}` — rotation matrix (`B₀ = L Q`)
- `theta::Vector{T}` — Givens angles
- `vcov::Matrix{T}` — sandwich covariance of `theta`
- `se::Matrix{T}` — delta-method standard errors for `B₀`
- `J::T` — Hansen J statistic
- `J_pvalue::T` — J-test p-value
- `K::Int` — default lag count (informational when `lags` is given explicitly)
- `lags::Vector{Int}` — lags in the TVV moment block
- `weighting::Symbol` — `:one_step`, `:two_step`, or `:cue`
- `converged::Bool` — GMM optimizer convergence (not identification strength)
- `iters::Int` — total GMM iterations at the best start
- `weak_id::Bool` — true when the TVV strength diagnostic finds no serial
  dependence in squared whitened residuals (estimate untrustworthy)
- `id_strength::T` — portmanteau statistic relative to its 99.9% null value
  (> 1 means identified; see `_tvv_strength`)
- `message::String`
- `shocks::Matrix{T}` — structural shocks (T_eff × n)
- `varnames::Vector{String}`
- `shock_names::Vector{String}`
"""
struct LewisTVVResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    Q::Matrix{T}
    theta::Vector{T}
    vcov::Matrix{T}
    se::Matrix{T}
    J::T
    J_pvalue::T
    K::Int
    lags::Vector{Int}
    weighting::Symbol
    converged::Bool
    iters::Int
    weak_id::Bool
    id_strength::T
    message::String
    shocks::Matrix{T}
    varnames::Vector{String}
    shock_names::Vector{String}
end

function Base.show(io::IO, r::LewisTVVResult{T}) where {T}
    n = size(r.B0, 1)
    spec = Any[
        "Variables"    n;
        "TVV lags"     join(r.lags, ",");
        "Weighting"    string(r.weighting);
        "J-statistic"  _fmt(r.J);
        "J p-value"    _format_pvalue(r.J_pvalue);
        "ID strength"  _fmt(r.id_strength);
        "Weak ID"      string(r.weak_id);
        "Givens angles" length(r.theta)
    ]
    _pretty_table(io, spec;
        title = "Lewis TVV-ID Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _show_B0_ses(io, r.B0, r.se)
end

# =============================================================================
# TVV moment conditions (Lewis 2021)
# =============================================================================

"""Number of TVV moment conditions: ordered `i ≠ j` × all lags plus unordered `i < j` × positive lags."""
function _lewis_n_moments(n::Int, lags)
    n_pos = count(>(0), lags)
    return n * (n - 1) * length(lags) + (n * (n - 1) ÷ 2) * n_pos
end

"""
Per-observation Lewis (2021, *REStud*, §2.2) TVV moments.

For candidate shocks `E = Z Q(θ)`, stacks two orthogonal blocks for each lag `k ∈ lags`:
1. Ordered cross-product × lagged squared shock `E[t, i] * E[t, j] * (E[t − k, i]² − 1)`
   for `i ≠ j` — provides first-order local identification at `θ = 0` even when shock
   variances co-move across regimes.
2. Unordered cross-product autocovariance `E[t, i] * E[t, j] * E[t − k, i] * E[t − k, j]`
   for `i < j` and `k ≥ 1` — eliminates the spurious `45°` (`π/4`) zero of block (1) when
   two shocks share equal marginal variance autocovariances (`γᵢ(k) ≈ γⱼ(k)`), while
   remaining identically zero at `θ = 0` and under proportional volatility (`Σₜ = cₜ Σ`).
Rows `1:Lmax` are dropped so every entry is well-defined.
"""
function _lewis_tvv_moments(theta::AbstractVector{Tθ}, data) where {Tθ<:Real}
    Z = data.Z
    n = data.n
    lags = data.lags
    Tacc = float(promote_type(Tθ, eltype(Z)))
    Q = _givens_to_orthogonal(theta, n)
    E = Z * Q
    S = E .^ 2 .- one(Tacc)
    Lmax = maximum(lags)
    Tobs = size(E, 1)
    rows = (Lmax + 1):Tobs
    M = Matrix{Tacc}(undef, length(rows), _lewis_n_moments(n, lags))
    col = 1
    for k in lags
        for i in 1:n, j in 1:n
            i == j && continue
            @inbounds for (r, t) in enumerate(rows)
                M[r, col] = E[t, i] * E[t, j] * S[t - k, i]
            end
            col += 1
        end
        if k >= 1
            for i in 1:(n - 1), j in (i + 1):n
                @inbounds for (r, t) in enumerate(rows)
                    M[r, col] = E[t, i] * E[t, j] * E[t - k, i] * E[t - k, j]
                end
                col += 1
            end
        end
    end
    M
end

"""
Rotation-invariant differential-volatility TVV strength diagnostic on whitened
residuals `Z`.

Constructs the `m = n(n+1)/2 − 1` orthonormal components of the traceless outer
product `Δₜ = Zₜ Zₜ' − (‖Zₜ‖² / n) I` (Helmert contrasts of `Z²` plus `√2 Zᵢ Zⱼ`).
Under homoskedastic OR proportional time-varying variances (`Σₜ = cₜ Σ`),
`E[Δₜ | F_{t−1}] ≡ 0` identically for every orthogonal rotation, so every lag-`k ≥ 1`
autocovariance has mean zero. Standardizing each lag product by its Eicker–Huber–White
variance yields an asymptotically `χ²_{m·(#lags≥1)}` statistic under both
homoskedasticity and proportional volatility, while non-proportional shock volatility
drives the statistic far above the 99.9% null threshold.
"""
function _tvv_strength(Z::AbstractMatrix{T}, lags) where {T<:AbstractFloat}
    klags = filter(k -> k >= 1, lags)
    isempty(klags) && return zero(T), true
    Teff, n = size(Z)
    m = n * (n + 1) ÷ 2 - 1
    m >= 1 || return one(T), false

    # Orthonormal traceless components of Z_t Z_t' - (||Z_t||^2 / n) I
    D = Matrix{T}(undef, Teff, m)
    col = 1
    # (1) n - 1 Helmert diagonal contrasts of Z_t.^2
    @inbounds for r in 1:(n - 1)
        inv_norm = one(T) / sqrt(T(r * (r + 1)))
        for t in 1:Teff
            s_prev = zero(T)
            for j in 1:r
                s_prev += Z[t, j]^2
            end
            D[t, col] = (s_prev - T(r) * Z[t, r + 1]^2) * inv_norm
        end
        col += 1
    end
    # (2) n(n - 1)/2 off-diagonal cross-products √2 Z_{t,i} Z_{t,j}
    rt2 = sqrt(T(2))
    @inbounds for i in 1:(n - 1), j in (i + 1):n
        for t in 1:Teff
            D[t, col] = rt2 * Z[t, i] * Z[t, j]
        end
        col += 1
    end

    # Heteroskedasticity-robust portmanteau statistic across lags k >= 1
    stat = zero(T)
    used_terms = 0
    for a in 1:m
        for k in klags
            k >= Teff - 1 && continue
            Tk = Teff - k
            s_prod = zero(T)
            s_sq = zero(T)
            @inbounds for t in (k + 1):Teff
                p = D[t, a] * D[t - k, a]
                s_prod += p
                s_sq += p * p
            end
            mu_p = s_prod / T(Tk)
            var_p = s_sq / T(Tk)
            var_p > eps(T) || continue
            stat += T(Tk) * (mu_p * mu_p) / var_p
            used_terms += 1
        end
    end
    used_terms == 0 && return one(T), false
    df = used_terms
    # Wilson–Hilferty χ²_{df, 0.999}: df·(1 − 2/9df + 3.09·√(2/9df))³
    w = 1 - 2 / (9 * df) + 3.09 * sqrt(2 / (9 * df))
    thresh = df * w^3
    strength = stat / thresh
    return strength, strength < 1
end

# =============================================================================
# Estimation
# =============================================================================

"""
    identify_lewis_tvv(model::VARModel; K::Int=5, lags=collect(1:K),
                       weighting::Symbol=:two_step, hac::Bool=true,
                       bandwidth::Int=0, n_starts::Int=10, max_iter::Int=100,
                       tol::T=default_abstol(T), rng::AbstractRNG=Random.default_rng(),
                       seed::Union{Integer,Nothing}=nothing) -> LewisTVVResult

Identify `B₀ = L Q(θ)` from time-varying volatility (Lewis 2021) without
assuming any variance law.

The GMM moment block uses Lewis (2021, *REStud*, §2.2) cross-product moments:
`E[e_{it} e_{jt} (e²_{i,t−k} − 1)] = 0` for all ordered `i ≠ j` and `k ∈ lags`,
stacked with `E[e_{it} e_{jt} e_{i,t−k} e_{j,t−k}] = 0` for `i < j` and `k ≥ 1`
(which eliminates spurious `π/4` rotations when shocks have equal marginal variance
autocovariances), estimated through the `estimate_gmm` kernel (`:one_step` → identity weighting,
`:two_step` → Hansen two-step, `:cue` → continuous updating estimator). Q-space is
non-convex, so estimation multi-starts (`n_starts`, first start at `θ = 0`) and keeps
the lowest J-statistic. `lags` overrides `K` when given explicitly.

`J_pvalue` is `NaN` under `weighting=:one_step`: identity weighting is
inefficient, so Hansen's χ² limit fails and the GMM kernel reports no
p-value (same convention as `estimate_gmm`).

`weak_id` is true when squared whitened residuals show no serial dependence at
the requested lags — the estimate is then untrustworthy (proportional or
homoskedastic variances carry no identifying information). This flag, not
`converged` (which reports optimizer convergence only), is the identification
check. Always inspect it.

# Keyword Arguments
- `K::Int=5`: default maximum autocovariance lag when `lags` is not provided explicitly.
- `lags::AbstractVector{<:Integer}=collect(1:K)`: non-negative lags included in the TVV moment block.
- `weighting::Symbol=:two_step`: GMM weighting scheme (`:one_step`, `:two_step`, or `:cue`).
- `hac::Bool=true`: use Newey–West HAC weighting matrix in GMM estimation.
- `bandwidth::Int=0`: HAC truncation lag (`0` selects automatic bandwidth).
- `n_starts::Int=10`: number of Givens-angle multi-start initializations.
- `max_iter::Int=100`: maximum GMM optimization iterations per start.
- `tol::T=default_abstol(T)`: convergence tolerance for the GMM optimizer.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for multi-start initialization.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Examples
```julia
rng = Xoshiro(11)
B0 = [1.0 0.4; -0.2 1.0]
E = vcat(randn(rng, 750, 2) .* [1.0 1.0], randn(rng, 750, 2) .* [1.0 3.0])
Y = Matrix((B0 * E')')
res = identify_lewis_tvv(estimate_var(Y, 1); rng=Xoshiro(12))
res.B0  # ≈ B0 up to signed permutation; check res.weak_id == false
Q = MacroEconometricModels.compute_Q(estimate_var(Y, 1), :lewis_tvv;
                                     rng=Xoshiro(12))
```
"""
function identify_lewis_tvv(model::VARModel{T};
        K::Int=5,
        lags::AbstractVector{<:Integer}=collect(1:K),
        weighting::Symbol=:two_step,
        hac::Bool=true,
        bandwidth::Int=0,
        n_starts::Int=10,
        max_iter::Int=100,
        tol::T=default_abstol(T),
        rng::AbstractRNG=Random.default_rng(),
        seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    weighting in (:one_step, :two_step, :cue) || throw(ArgumentError(
        "weighting must be :one_step, :two_step, or :cue, got :$weighting"))
    n_starts >= 1 || throw(ArgumentError("n_starts must be ≥ 1"))
    isempty(lags) && throw(ArgumentError("lags must be nonempty"))
    all(l -> l >= 0, lags) || throw(ArgumentError("lags must be ≥ 0"))
    any(l -> l >= 1, lags) || throw(ArgumentError(
        "identify_lewis_tvv requires at least one positive autocovariance lag k ≥ 1, got lags=$(collect(lags))"))
    n = nvars(model)
    n >= 2 || throw(ArgumentError("Lewis TVV-ID requires n ≥ 2 variables"))
    n_angles = n * (n - 1) ÷ 2
    q = _lewis_n_moments(n, lags)
    q >= n_angles || throw(ArgumentError(
        "lags supply $q conditions for $n_angles Givens angles"))

    L = Matrix{T}(safe_cholesky(model.Sigma))
    Z = Matrix{T}(model.U / L')
    Teff = size(Z, 1)
    Lmax = maximum(lags)
    Teff - Lmax >= 100 || throw(ArgumentError(
        "need ≥ 100 usable observations after max lag (got T_eff=$Teff, max lag=$Lmax)"))
    lagvec = Vector{Int}(lags)
    data = (Z=Z, n=n, lags=lagvec)

    strength, weak = _tvv_strength(Z, lagvec)
    w_kernel = weighting === :cue ? :cue :
        weighting === :one_step ? :identity : :two_step

    starts = Vector{Vector{T}}(undef, n_starts)
    starts[1] = zeros(T, n_angles)
    for s in 2:n_starts
        starts[s] = T(π) .* (rand(rng, T, n_angles) .- T(0.5))
    end

    best = nothing
    for θ0 in starts
        gmm = estimate_gmm(_lewis_tvv_moments, θ0, data;
            weighting=w_kernel, hac=hac, bandwidth=bandwidth,
            max_iter=max_iter, tol=tol)
        if best === nothing || gmm.J_stat < best.J_stat
            best = gmm
        end
    end

    theta = best.theta
    Q = _givens_to_orthogonal(theta, n)
    B0 = L * Q
    shocks = Z * Q
    col_signs = ones(T, n)
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] .*= -one(T)
            Q[:, j] .*= -one(T)
            shocks[:, j] .*= -one(T)
            col_signs[j] = -one(T)
        end
    end
    D_s = Diagonal(col_signs)

    n_L = n * (n + 1) ÷ 2
    vcov_out, se_B0 = try
        p_L, V_joint = _twostep_gmm_joint_vcov(
            theta, best.W,
            (ϑ, Zp) -> _lewis_tvv_moments(ϑ, (Z=Zp, n=n, lags=lagvec)),
            model.U, L, n; hac=hac, bandwidth=bandwidth, row_offset=Lmax)
        se_j, _ = _delta_B0_se(vcat(theta, p_L), V_joint, z -> begin
            Lp = _unpack_lower(view(z, (n_angles + 1):(n_angles + n_L)), n)
            Qp = _givens_to_orthogonal(view(z, 1:n_angles), n) * D_s
            Lp * Qp
        end, n)
        (V_joint, se_j)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        se_fb, _ = _delta_B0_se(theta, best.vcov, ϑ -> L * _givens_to_orthogonal(ϑ, n) * D_s, n)
        (Matrix{T}(best.vcov), se_fb)
    end

    message = if weak
        "weak identification: TVV strength $(round(strength; digits=3)) < 1 " *
        "(no differential time-varying volatility; estimate untrustworthy)"
    elseif !best.converged
        "GMM optimization did not converge"
    else
        "converged"
    end

    varnames = copy(model.varnames)
    shock_names = ["Shock $j" for j in 1:n]
    LewisTVVResult{T}(B0, Q, theta, vcov_out, se_B0,
        T(best.J_stat), T(best.J_pvalue), K, lagvec, weighting,
        best.converged, best.iterations, weak, T(strength), message,
        shocks, varnames, shock_names)
end
