# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Robust Covariance Estimators for Time Series Regression.

This module provides heteroscedasticity and autocorrelation consistent (HAC) covariance
estimators commonly used in time series econometrics:

- Newey-West HAC estimator (Newey & West, 1987)
- White heteroscedasticity-robust estimator (HC0-HC3)
- Driscoll-Kraay estimator for panel data (Driscoll & Kraay, 1998)
- Long-run variance/covariance estimation

References:
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-definite, Heteroskedasticity
  and Autocorrelation Consistent Covariance Matrix.
- Newey, W. K., & West, K. D. (1994). Automatic Lag Selection in Covariance Matrix Estimation.
- Andrews, D. W. K., & Monahan, J. C. (1992). An Improved Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix Estimator. Econometrica 60(4):953-966.
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent Covariance Matrix Estimation with
  Spatially Dependent Panel Data.
"""

using LinearAlgebra, Statistics

# =============================================================================
# Abstract Types
# =============================================================================

"""Abstract supertype for covariance estimators."""
abstract type AbstractCovarianceEstimator end

# =============================================================================
# Covariance Estimator Types
# =============================================================================

"""
    NeweyWestEstimator{T} <: AbstractCovarianceEstimator

Newey-West HAC covariance estimator configuration.

Fields:
- bandwidth: Truncation lag (0 = automatic via Newey-West 1994 formula)
- kernel: Kernel function (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
- prewhiten: Use AR(1) prewhitening
"""
struct NeweyWestEstimator{T<:AbstractFloat} <: AbstractCovarianceEstimator
    bandwidth::Int
    kernel::Symbol
    prewhiten::Bool

    function NeweyWestEstimator{T}(bandwidth::Int=0, kernel::Symbol=:bartlett,
                                    prewhiten::Bool=false) where {T<:AbstractFloat}
        bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative"))
        # Normalize the :qs short alias shared with cointreg (#535). Deliberately
        # NOT aliased: :newey_west / :nw are covariance-TYPE symbols (and :nw94 a
        # bandwidth rule), not kernels — silently mapping them to :bartlett would
        # trade an informative error for a guess.
        k = kernel === :qs ? :quadratic_spectral : kernel
        k ∉ (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning) &&
            throw(ArgumentError(
                "kernel must be :bartlett, :parzen, :qs/:quadratic_spectral, " *
                "or :tukey_hanning; got :$kernel"))
        new{T}(bandwidth, k, prewhiten)
    end
end

NeweyWestEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false) =
    NeweyWestEstimator{Float64}(bandwidth, kernel, prewhiten)

"""
    WhiteEstimator <: AbstractCovarianceEstimator

White heteroscedasticity-robust covariance estimator (HC0).
Does not correct for serial correlation.
"""
struct WhiteEstimator <: AbstractCovarianceEstimator end

"""
    DriscollKraayEstimator{T} <: AbstractCovarianceEstimator

Driscoll-Kraay standard errors for panel data with cross-sectional dependence.
"""
struct DriscollKraayEstimator{T<:AbstractFloat} <: AbstractCovarianceEstimator
    bandwidth::Int
    kernel::Symbol

    function DriscollKraayEstimator{T}(bandwidth::Int=0, kernel::Symbol=:bartlett) where {T<:AbstractFloat}
        bandwidth < 0 && throw(ArgumentError("bandwidth must be non-negative"))
        new{T}(bandwidth, kernel)
    end
end

DriscollKraayEstimator(; bandwidth::Int=0, kernel::Symbol=:bartlett) =
    DriscollKraayEstimator{Float64}(bandwidth, kernel)

# =============================================================================
# Kernel Functions
# =============================================================================

"""
    kernel_weight(j::Int, bandwidth::Int, kernel::Symbol, ::Type{T}=Float64) -> T

Compute kernel weight for lag j given bandwidth and kernel type.

Kernels:
- :bartlett (Newey-West): w(x) = 1 - |x| for |x| ≤ 1
- :parzen: quartic spline kernel
- :quadratic_spectral (Andrews): optimal for Gaussian data
- :tukey_hanning: cosine kernel
"""
function kernel_weight(j::Int, bandwidth::Int, kernel::Symbol, ::Type{T}=Float64) where {T<:AbstractFloat}
    # Normalize the :qs short alias shared with cointreg (#535)
    kernel = kernel === :qs ? :quadratic_spectral : kernel
    bandwidth == 0 && return zero(T)
    x = T(j) / T(bandwidth + 1)
    # Only compact-support kernels truncate at |x|>1. The quadratic-spectral kernel
    # has infinite support and is nonzero for all x, so it must NOT short-circuit here.
    kernel != :quadratic_spectral && abs(x) > 1 && return zero(T)

    if kernel == :bartlett
        one(T) - abs(x)
    elseif kernel == :parzen
        ax = abs(x)
        ax <= 0.5 ? one(T) - 6ax^2 + 6ax^3 : 2(one(T) - ax)^3
    elseif kernel == :quadratic_spectral
        j == 0 && return one(T)
        z = 6π * x / 5
        25 / (12π^2 * x^2) * (sin(z) / z - cos(z))
    elseif kernel == :tukey_hanning
        (one(T) + cos(π * x)) / 2
    else
        throw(ArgumentError("Unknown kernel: $kernel"))
    end
end

# =============================================================================
# Automatic Bandwidth Selection
# =============================================================================

"""
    optimal_bandwidth_nw(residuals::AbstractVector{T}; kernel::Symbol=:bartlett) -> Int

Automatic HAC truncation-lag selection via the Andrews (1991) parametric AR(1)
plug-in:

    m = ĉ_kernel · (α̂(q) · n)^{1/(2q+1)}

where `q` is the kernel's characteristic (Parzen) exponent — `q=1` for Bartlett,
`q=2` for Parzen / quadratic-spectral / Tukey–Hanning — `ĉ_kernel` is the Andrews
(1991, Table I) kernel constant, and `α̂(q)` is the AR(1) plug-in

    α̂(1) = 4ρ̂² / (1−ρ̂²)²     (Bartlett)
    α̂(2) = 4ρ̂² / (1−ρ̂)⁴      (Parzen / QS / Tukey–Hanning)

`kernel` MUST match the kernel used to weight the sample autocovariances, so the
selected bandwidth is kernel-consistent (earlier versions always used the
Bartlett constant with the `q=2` plug-in regardless of kernel — a mislabel).

A loose Schwert (1989) ceiling `⌊12·(n/100)^{1/4}⌋` guards against runaway
bandwidths on near-integrated series; this replaces the earlier degenerate
`⌊n^{1/3}⌋` clamp, which bound almost always and threw away the plug-in.

Reference: Andrews, D.W.K. (1991), *Econometrica* 59(3):817–858, Table I.
"""
function optimal_bandwidth_nw(residuals::AbstractVector{T};
                              kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n = length(residuals)
    n < 4 && return 0

    # AR(1) coefficient (same estimator the prewhitening path uses)
    r_lag = @view residuals[1:end-1]
    r_lead = @view residuals[2:end]
    rho = dot(r_lag, r_lead) / dot(r_lag, r_lag)
    rho_abs = min(abs(rho), T(0.99))

    # Andrews (1991) plug-in: kernel-specific constant + characteristic exponent q
    m = if kernel == :bartlett
        alpha = 4rho_abs^2 / (1 - rho_abs^2)^2                # α(1), q=1
        ceil(Int, T(1.1447) * (alpha * n)^(one(T) / 3))
    elseif kernel == :parzen
        alpha = 4rho_abs^2 / (1 - rho_abs)^4                  # α(2), q=2
        ceil(Int, T(2.6614) * (alpha * n)^(one(T) / 5))
    elseif kernel == :quadratic_spectral
        alpha = 4rho_abs^2 / (1 - rho_abs)^4
        ceil(Int, T(1.3221) * (alpha * n)^(one(T) / 5))
    elseif kernel == :tukey_hanning
        alpha = 4rho_abs^2 / (1 - rho_abs)^4
        ceil(Int, T(1.7462) * (alpha * n)^(one(T) / 5))
    else
        throw(ArgumentError("Unknown kernel: $kernel"))
    end

    m = max(m, 0)
    # Loose Schwert (1989) safety ceiling (not the degenerate n^(1/3) clamp)
    schwert = floor(Int, 12 * (T(n) / 100)^(one(T) / 4))
    min(m, schwert)
end

"""
    optimal_bandwidth_nw(residuals::AbstractMatrix{T}; kernel::Symbol=:bartlett) -> Int

Multivariate version: average the kernel-consistent optimal bandwidth across columns.
"""
function optimal_bandwidth_nw(residuals::AbstractMatrix{T};
                              kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n_vars = size(residuals, 2)
    n_vars == 0 && return 0
    round(Int, mean(optimal_bandwidth_nw(@view residuals[:, j]; kernel=kernel) for j in 1:n_vars))
end

# =============================================================================
# Newey-West HAC Estimator
# =============================================================================

"""
    _prewhiten_moments(G::AbstractMatrix{T}; radius_cap=0.97) -> (Ghat, A)

Andrews–Monahan (1992) VAR(1) prewhitening of the moment matrix `G` (rows `g_t`,
`n × k`). Fits `g_t = A g_{t-1} + ε_t` by multivariate least squares and returns
the `(n-1) × k` whitened residuals `Ĝ = Glead − Glag·B` together with the VAR(1)
matrix `A = B'` (where `B = (Glag'Glag)^{-1} Glag'Glead`). The whitened series is
NOT spliced with a first observation — it has exactly `n-1` rows.

Returns `(nothing, nothing)` when the fitted VAR(1) is not stable (spectral radius
`≥ radius_cap`), so the caller can fall back to no prewhitening rather than
recolor through a near-singular `(I − A)^{-1}`.
"""
function _prewhiten_moments(G::AbstractMatrix{T}; radius_cap::T=T(0.97)) where {T<:AbstractFloat}
    n = size(G, 1)
    n ≤ 2 && return (nothing, nothing)
    Glag  = @view G[1:n-1, :]
    Glead = @view G[2:n, :]
    # Multiple-response LS: g_t' ≈ g_{t-1}' B ⇒ B = (Glag'Glag)^{-1}(Glag'Glead) (k×k),
    # so the VAR(1) matrix in g_t = A g_{t-1} + ε_t is A = B'.
    B = robust_inv(Glag' * Glag) * (Glag' * Glead)
    A = Matrix{T}(B')
    ev = maximum(abs, eigvals(A))
    (isfinite(ev) && ev < radius_cap) || return (nothing, nothing)
    Ghat = Glead .- Glag * B                 # (n-1)×k whitened residuals (no spliced row)
    return (Ghat, A)
end

"""
    _hac_meat(M::AbstractMatrix{T}, bw::Int, kernel::Symbol) -> Matrix{T}

Shared HAC "meat" kernel: the UN-normalized weighted sum of sample autocovariances

    S = Γ₀ + Σ_{j=1}^{jmax} w(j) (Γⱼ + Γⱼ'),   Γⱼ = M[(j+1):m, :]' M[1:(m-j), :]

for a moment matrix `M` (rows `m`, columns `k`), kernel weights `w(j) = kernel_weight(j, bw, kernel)`.
Compact kernels truncate at `j = bw`; the quadratic-spectral kernel has infinite support and
sums to `m-1`. No division by `m` (the sandwich meat convention used by `newey_west`).

This is the single autocovariance-accumulation code path shared by `newey_west` and the
long-run-variance API (`lrcov`/`lrvar` divide the same accumulator by `T`). Kept byte-identical
to the historical inline loop so rerouting `newey_west` through it is numerically exact.
"""
function _hac_meat(M::AbstractMatrix{T}, bw::Int, kernel::Symbol) where {T<:AbstractFloat}
    m = size(M, 1)
    S = M' * M
    jmax = kernel == :quadratic_spectral ? (m - 1) : bw
    @inbounds for j in 1:jmax
        w = kernel_weight(j, bw, kernel, T)
        w == 0 && continue
        Mt  = @view M[(j+1):m, :]
        Mtj = @view M[1:(m-j), :]
        Gamma_j = Mt' * Mtj  # k × k
        S .+= w * (Gamma_j + Gamma_j')
    end
    return S
end

"""
    optimal_bandwidth_nw94(U::AbstractVecOrMat{T}; kernel::Symbol=:bartlett,
                           prewhiten::Bool=false) -> Int

Newey & West (1994) automatic bandwidth selection (the data-dependent nonparametric
plug-in, distinct from the Andrews (1991) parametric AR(1) plug-in in
`optimal_bandwidth_nw`). Multivariate input is aggregated to a scalar series by equal
weights `h_t = Σᵢ Uₜᵢ` (the `sandwich::bwNeweyWest` convention with unit weights).

Procedure: a pilot lag `n = ⌊c·(T/100)^{mrate}⌋` (c = 4, or 3 when `prewhiten=true`), the
weighted autocovariance sums `s0 = g_0 + 2*sum(sigma_j)`, `sq = 2*sum(j^q * sigma_j)`, then

    b = γ · ((s^{(q)}/s^{(0)})² · T)^{1/(2q+1)}

with kernel-specific `(γ, q, mrate)`: Bartlett `(1.1447, 1, 2/9)`, Parzen `(2.6614, 2, 4/25)`,
quadratic-spectral `(1.3221, 2, 2/25)`, Tukey–Hanning `(1.7462, 2, 1/5)`. Returned rounded to
an integer truncation lag for use with `kernel_weight`.

Reference: Newey, W.K. and West, K.D. (1994), *Review of Economic Studies* 61(4):631–653.
"""
function optimal_bandwidth_nw94(U::AbstractMatrix{T}; kernel::Symbol=:bartlett,
                                prewhiten::Bool=false) where {T<:AbstractFloat}
    _nw94_bandwidth(vec(sum(U, dims=2)), kernel, prewhiten)
end
function optimal_bandwidth_nw94(u::AbstractVector{T}; kernel::Symbol=:bartlett,
                                prewhiten::Bool=false) where {T<:AbstractFloat}
    _nw94_bandwidth(collect(u), kernel, prewhiten)
end

function _nw94_bandwidth(h::AbstractVector{T}, kernel::Symbol, prewhiten::Bool) where {T<:AbstractFloat}
    n = length(h)
    n < 4 && return 0
    mrate, q, gamma = if kernel == :bartlett
        (T(2) / 9, 1, T(1.1447))
    elseif kernel == :parzen
        (T(4) / 25, 2, T(2.6614))
    elseif kernel == :quadratic_spectral
        (T(2) / 25, 2, T(1.3221))
    elseif kernel == :tukey_hanning
        (T(1) / 5, 2, T(1.7462))
    else
        throw(ArgumentError("Unknown kernel: $kernel"))
    end
    cconst = prewhiten ? T(3) : T(4)
    m = floor(Int, cconst * (T(n) / 100)^mrate)
    m = clamp(m, 1, n - 1)

    sig0 = dot(h, h) / n
    sig0 ≤ eps(T) && return 0
    s0 = sig0
    sq = zero(T)
    @inbounds for j in 1:m
        sj = dot(@view(h[(j+1):n]), @view(h[1:(n-j)])) / n
        s0 += 2sj
        sq += 2 * T(j)^q * sj
    end
    (s0 ≤ zero(T) || !isfinite(sq)) && return m
    b = gamma * ((sq / s0)^2 * n)^(one(T) / (2q + 1))
    max(round(Int, b), 0)
end

"""
    newey_west(X::AbstractMatrix{T}, residuals::AbstractVector{T};
               bandwidth::Int=0, kernel::Symbol=:bartlett, prewhiten::Bool=false,
               XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

Compute Newey-West HAC covariance matrix.

V_NW = (X'X)^{-1} S (X'X)^{-1}
where S = Γ₀ + Σⱼ₌₁ᵐ w(j) (Γⱼ + Γⱼ')

# Arguments
- `X`: Design matrix (n × k)
- `residuals`: Residuals vector (n × 1)
- `bandwidth`: Truncation lag (0 = automatic selection)
- `kernel`: Kernel function
- `prewhiten`: Andrews–Monahan (1992) VAR(1) prewhitening of the moment vector
  `x_t·u_t` with matrix recoloring `S = D S* D'`, `D = (I − Â)^{-1}`; skipped with
  a warning when the fitted moment VAR(1) is near-unit-root (non-stable)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function newey_west(X::AbstractMatrix{T}, residuals::AbstractVector{T};
                    bandwidth::Int=0, kernel::Symbol=:bartlett,
                    prewhiten::Bool=false,
                    XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    length(residuals) == n || throw(DimensionMismatch(
        "newey_west: X row count ($n) must match residuals length ($(length(residuals)))."))

    bw = bandwidth == 0 ? optimal_bandwidth_nw(residuals; kernel=kernel) : bandwidth

    # Bread uses the ORIGINAL design matrix — moment prewhitening does not change X'X.
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Moment matrix g_t = x_t·u_t (rows), n × k.
    G = X .* residuals

    # Andrews–Monahan (1992) VAR(1) prewhitening of the moment vector. Fall back to the
    # raw moments (with a warning) if the fitted VAR(1) is near a unit root.
    M = G
    recolor_A = nothing
    if prewhiten
        Ghat, A = _prewhiten_moments(G)
        if Ghat === nothing
            @warn "Andrews–Monahan prewhitening skipped: moment VAR(1) is non-stable (near unit root); falling back to no prewhitening." maxlog=1
        else
            M = Ghat
            recolor_A = A
        end
    end

    # Long-run variance S* of the (possibly whitened) moments — the shared HAC-meat kernel
    # (`_hac_meat`) that `lrcov`/`lrvar` also route through (they divide it by T).
    S = _hac_meat(M, bw, kernel)

    # Recolor: S = D S* D', D = (I − Â)^{-1}.
    if recolor_A !== nothing
        D = robust_inv(Matrix{T}(I, k, k) - recolor_A)
        S = D * S * D'
        S = (S + S') / 2
    end

    V = XtX_inv_use * S * XtX_inv_use
    # Ensure symmetry (may have tiny floating-point differences from BLAS)
    (V + V') / 2
end

"""
    _psd_project(S) -> Matrix

Symmetrize and project a HAC meat matrix onto the PSD cone (zero out negative
eigenvalues). Bartlett is PSD by construction; Parzen/QS/Tukey–Hanning may not be.
Mirrors the projection used in `long_run_covariance`.
"""
function _psd_project(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    S_sym = Hermitian((S + S') / 2)
    F = eigen(S_sym)
    minimum(F.values) < 0 ?
        Matrix{T}(F.vectors * Diagonal(max.(F.values, zero(T))) * F.vectors') :
        Matrix{T}(S_sym)
end

"""
    newey_west(X::AbstractMatrix{T}, residuals::AbstractMatrix{T}; ...) -> Matrix{T}

Multivariate ("system") Newey-West for a set of equations that share the design `X`.
Cross-equation (off-diagonal) blocks are populated via the stacked moment vector
`g_t = [x_t·u_{1,t}; …; x_t·u_{n_eq,t}]`, so the returned `(k·n_eq)×(k·n_eq)` matrix
supports cross-equation Wald tests. Under automatic bandwidth (`bandwidth=0`) a single
system bandwidth is used, so a diagonal block may differ slightly from the corresponding
single-equation call that selects its own bandwidth. The bread is `I(n_eq) ⊗ (X'X)^{-1}`.
"""
function newey_west(X::AbstractMatrix{T}, residuals::AbstractMatrix{T};
                    bandwidth::Int=0, kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n, n_eq = size(residuals)
    n_eq == 1 && return newey_west(X, vec(residuals); bandwidth, kernel)

    k = size(X, 2)
    bw = bandwidth == 0 ? optimal_bandwidth_nw(residuals; kernel=kernel) : bandwidth

    # Stacked moment matrix: column block eq holds x_t·u_{eq,t}.
    Xu = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views Xu[:, idx] .= X .* residuals[:, eq]
    end

    S = Xu' * Xu
    jmax = kernel == :quadratic_spectral ? (n - 1) : bw
    @inbounds for j in 1:jmax
        w = kernel_weight(j, bw, kernel, T)
        w == 0 && continue
        Gamma_j = @view(Xu[(j+1):n, :])' * @view(Xu[1:(n-j), :])
        S .+= w * (Gamma_j + Gamma_j')
    end
    S = _psd_project(S)

    XtX_inv = robust_inv(X' * X)
    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv)
    V = Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# White Heteroscedasticity-Robust Estimator
# =============================================================================

"""
    white_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T}; variant::Symbol=:hc0,
               XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

White heteroscedasticity-robust covariance estimator.

Variants: :hc0, :hc1, :hc2, :hc3

# Arguments
- `X`: Design matrix (n × k)
- `residuals`: Residuals vector (n × 1)
- `variant`: HC variant (:hc0 = standard, :hc1 = small sample, :hc2/:hc3 = leverage-adjusted)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function white_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T};
                    variant::Symbol=:hc0,
                    XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)
    length(residuals) == n || throw(DimensionMismatch(
        "white_vcov: X row count ($n) must match residuals length ($(length(residuals)))."))

    # Use cached XtX_inv if provided, otherwise compute
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Compute leverage if needed (use cached XtX_inv)
    h_diag = if variant in (:hc2, :hc3)
        diag(X * XtX_inv_use * X')
    else
        nothing
    end

    # Vectorized computation for HC0 and HC1 (most common cases)
    if variant == :hc0
        # Omega = X' * Diagonal(u²) * X = (X .* u)' * (X .* u)
        Xu = X .* residuals
        Omega = Xu' * Xu
    elseif variant == :hc1
        Xu = X .* residuals
        Omega = Xu' * Xu * T(n) / T(n - k)
    else
        # HC2 and HC3 require per-observation adjustment
        Omega = zeros(T, k, k)
        @inbounds for t in 1:n
            u2 = residuals[t]^2
            u2_adj = if variant == :hc2
                u2 / (1 - h_diag[t])
            elseif variant == :hc3
                u2 / (1 - h_diag[t])^2
            else
                throw(ArgumentError("Unknown HC variant: $variant"))
            end
            x_t = @view X[t, :]
            Omega .+= u2_adj * (x_t * x_t')
        end
    end

    V = XtX_inv_use * Omega * XtX_inv_use
    # Ensure symmetry (may have tiny floating-point differences from BLAS)
    (V + V') / 2
end

"""
    white_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T}; ...) -> Matrix{T}

Multivariate ("system") White estimator for equations sharing the design `X`.
Cross-equation blocks are populated via the stacked moment `g_t=[x_t·u_{1,t};…]`, so the
returned matrix supports cross-equation Wald tests. The per-observation HC scaling
(hc0/hc1/hc2/hc3) uses the common leverage of `X`; the bread is `I(n_eq)⊗(X'X)^{-1}`.
"""
function white_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T};
                    variant::Symbol=:hc0) where {T<:AbstractFloat}
    n, n_eq = size(residuals)
    n_eq == 1 && return white_vcov(X, vec(residuals); variant)

    variant in (:hc0, :hc1, :hc2, :hc3) || throw(ArgumentError("Unknown HC variant: $variant"))
    k = size(X, 2)
    XtX_inv = robust_inv(X' * X)

    # Per-observation residual scaling s_t, shared across equations (X leverage is common):
    #   hc0/hc1 → 1 ; hc2 → 1/sqrt(1-h_t) ; hc3 → 1/(1-h_t).
    s = if variant == :hc2
        h = diag(X * XtX_inv * X')
        one(T) ./ sqrt.(one(T) .- h)
    elseif variant == :hc3
        h = diag(X * XtX_inv * X')
        one(T) ./ (one(T) .- h)
    else
        ones(T, n)
    end

    Xu = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views Xu[:, idx] .= (X .* residuals[:, eq]) .* s
    end
    S = Xu' * Xu
    variant == :hc1 && (S .*= T(n) / T(n - k))

    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv)
    V = Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# Driscoll-Kraay Estimator
# =============================================================================

"""
    driscoll_kraay(X::AbstractMatrix{T}, u::AbstractVector{T};
                   bandwidth::Int=0, kernel::Symbol=:bartlett,
                   XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) -> Matrix{T}

Driscoll-Kraay standard errors for time series regression.

In a pure time series context, this is equivalent to Newey-West HAC estimation
applied to the moment conditions X'u. For panel data applications, it would
average across cross-sectional units first, but here we treat the data as a
single time series.

# Arguments
- `X`: Design matrix (T × k)
- `u`: Residuals vector (T × 1)
- `bandwidth`: Bandwidth for kernel. If 0, uses optimal bandwidth selection.
- `kernel`: Kernel function (:bartlett, :parzen, :quadratic_spectral, :tukey_hanning)
- `XtX_inv`: Pre-computed (X'X)^{-1} for performance (optional)

# Returns
Robust covariance matrix (k × k)

# References
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent covariance matrix estimation
  with spatially dependent panel data. Review of Economics and Statistics.

# Performance
Pass `XtX_inv` when calling multiple times with the same X to avoid recomputation.
"""
function driscoll_kraay(X::AbstractMatrix{T}, u::AbstractVector{T};
                        bandwidth::Int=0, kernel::Symbol=:bartlett,
                        XtX_inv::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n, k = size(X)

    # Moment conditions: g_t = X_t' * u_t (k × 1 for each t)
    G = X .* u  # T × k matrix of moment contributions

    # Use cached XtX_inv if provided, otherwise compute
    XtX_inv_use = isnothing(XtX_inv) ? robust_inv(X' * X) : XtX_inv

    # Compute long-run covariance of moment conditions
    S = long_run_covariance(G; bandwidth=bandwidth, kernel=kernel)

    # Sandwich formula: V = n * (X'X)^(-1) * S * (X'X)^(-1)
    V = n * XtX_inv_use * S * XtX_inv_use

    # Ensure symmetry
    (V + V') / 2
end

"""
    driscoll_kraay(X::AbstractMatrix{T}, U::AbstractMatrix{T};
                   bandwidth::Int=0, kernel::Symbol=:bartlett) -> Matrix{T}

Driscoll-Kraay standard errors for a multi-equation system. Cross-equation blocks are
populated via the stacked moment `g_t=[x_t·u_{1,t};…]`; `S=long_run_covariance(G)` and
`V = n · (I(n_eq)⊗(X'X)^{-1}) S (I(n_eq)⊗(X'X)^{-1})`. Supports cross-equation Wald tests.
"""
function driscoll_kraay(X::AbstractMatrix{T}, U::AbstractMatrix{T};
                        bandwidth::Int=0, kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n, k = size(X)
    n_eq = size(U, 2)

    G = zeros(T, n, k * n_eq)
    for eq in 1:n_eq
        idx = ((eq-1)*k + 1):(eq*k)
        @views G[:, idx] .= X .* U[:, eq]
    end
    S = long_run_covariance(G; bandwidth=bandwidth, kernel=kernel)  # /n + PSD-projected internally
    XtX_inv = robust_inv(X' * X)
    Bread = kron(Matrix{T}(I, n_eq, n_eq), XtX_inv)
    V = n * Bread * S * Bread
    (V + V') / 2
end

# =============================================================================
# Covariance Estimator Dispatch
# =============================================================================

"""
    robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVecOrMat{T},
                estimator::AbstractCovarianceEstimator) -> Matrix{T}

Dispatch to appropriate covariance estimator based on estimator type.
"""
function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::NeweyWestEstimator) where {T<:AbstractFloat}
    newey_west(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel,
               prewhiten=estimator.prewhiten)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::WhiteEstimator) where {T<:AbstractFloat}
    white_vcov(X, residuals)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractVector{T},
                     estimator::DriscollKraayEstimator) where {T<:AbstractFloat}
    driscoll_kraay(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::NeweyWestEstimator) where {T<:AbstractFloat}
    newey_west(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::WhiteEstimator) where {T<:AbstractFloat}
    white_vcov(X, residuals)
end

function robust_vcov(X::AbstractMatrix{T}, residuals::AbstractMatrix{T},
                     estimator::DriscollKraayEstimator) where {T<:AbstractFloat}
    driscoll_kraay(X, residuals; bandwidth=estimator.bandwidth, kernel=estimator.kernel)
end

# =============================================================================
# Performance Utilities
# =============================================================================

"""
    precompute_XtX_inv(X::AbstractMatrix{T}) -> Matrix{T}

Pre-compute (X'X)^{-1} for use with covariance estimators.

When calling `newey_west`, `white_vcov`, or `driscoll_kraay` multiple times with
the same design matrix X, pre-computing XtX_inv avoids redundant matrix inversions.

# Example
```julia
X = randn(100, 5)
XtX_inv = precompute_XtX_inv(X)

# Use with multiple calls
V1 = newey_west(X, residuals1; XtX_inv=XtX_inv)
V2 = newey_west(X, residuals2; XtX_inv=XtX_inv)
V3 = white_vcov(X, residuals3; XtX_inv=XtX_inv)
```
"""
function precompute_XtX_inv(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    robust_inv(X' * X)
end

# =============================================================================
# Long-Run Variance Estimation
# =============================================================================

"""
    long_run_variance(x::AbstractVector{T}; bandwidth::Int=0, kernel::Symbol=:bartlett) -> T

Estimate long-run variance: S = Σⱼ₌₋∞^∞ γⱼ

Used for unit root tests, cointegration tests, and other applications requiring
consistent variance estimation under serial correlation.

# Arguments
- `x`: Time series vector
- `bandwidth`: Truncation lag (0 = automatic)
- `kernel`: Kernel function

# Returns
Long-run variance estimate (scalar)
"""
function long_run_variance(x::AbstractVector{T}; bandwidth::Int=0,
                           kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n = length(x)
    n < 2 && return var(x)

    bw = bandwidth == 0 ? optimal_bandwidth_nw(x; kernel=kernel) : bandwidth
    x_demean = x .- mean(x)
    S = sum(x_demean.^2) / n

    # QS kernel has infinite support → sum all lags to n-1; compact kernels truncate at bw.
    jmax = kernel == :quadratic_spectral ? (n - 1) : bw
    @inbounds for j in 1:jmax
        w = kernel_weight(j, bw, kernel, T)
        w == 0 && continue
        gamma_j = sum(x_demean[j+1:n] .* x_demean[1:n-j]) / n
        S += 2w * gamma_j
    end

    max(S, zero(T))
end

"""
    long_run_covariance(X::AbstractMatrix{T}; bandwidth::Int=0, kernel::Symbol=:bartlett) -> Matrix{T}

Estimate long-run covariance matrix of multivariate time series.

# Arguments
- `X`: Multivariate time series (T × k)
- `bandwidth`: Truncation lag (0 = automatic)
- `kernel`: Kernel function

# Returns
Long-run covariance matrix (k × k)

# Performance
Uses BLAS matrix operations for lag autocovariance computation.
"""
function long_run_covariance(X::AbstractMatrix{T}; bandwidth::Int=0,
                             kernel::Symbol=:bartlett) where {T<:AbstractFloat}
    n, k = size(X)
    n < 2 && return cov(X)

    bw = bandwidth == 0 ? optimal_bandwidth_nw(X; kernel=kernel) : bandwidth
    X_demean = X .- mean(X, dims=1)

    # Lag-0 autocovariance using BLAS
    S = (X_demean' * X_demean) / n

    # Pre-allocate for weighted lag autocovariances. Using views into X_demean for
    # efficient BLAS operations. QS kernel has infinite support → sum all lags to n-1;
    # compact kernels truncate at bw.
    jmax = kernel == :quadratic_spectral ? (n - 1) : bw
    @inbounds for j in 1:jmax
        w = kernel_weight(j, bw, kernel, T)
        w == 0 && continue
        # Γⱼ = (1/n) X[j+1:n,:]' * X[1:n-j,:]
        X_t = @view X_demean[(j+1):n, :]
        X_tj = @view X_demean[1:(n-j), :]
        Gamma_j = (X_t' * X_tj) / n  # BLAS gemm
        # S += w * (Γⱼ + Γⱼ')
        @. S += w * (Gamma_j + Gamma_j')
    end

    # Ensure positive semi-definite. Only run the O(n³) eigendecomposition when the
    # symmetrized meat is not already PD (cheap Cholesky gate); on the PD path S is
    # returned unchanged (raw accumulator), matching the previous behavior exactly.
    S_sym = Hermitian((S + S') / 2)
    if !isposdef(S_sym)
        F = eigen(S_sym)
        D = max.(F.values, zero(T))
        S = F.vectors * Diagonal(D) * F.vectors'
    end

    Matrix(S)
end

# =============================================================================
# Covariance Estimator Registry
# =============================================================================

"""
    _COV_REGISTRY

Registry mapping Symbol names to covariance estimator types.
Use `register_cov_estimator!` to add custom estimators.
"""
const _COV_REGISTRY = Dict{Symbol, Type}(
    :newey_west => NeweyWestEstimator,
    :white => WhiteEstimator,
    :driscoll_kraay => DriscollKraayEstimator,
)

"""
    register_cov_estimator!(name::Symbol, ::Type{T}) where {T<:AbstractCovarianceEstimator}

Register a custom covariance estimator type for use in LP and other estimators.

# Example
```julia
struct MyCovEstimator <: AbstractCovarianceEstimator end
register_cov_estimator!(:my_cov, MyCovEstimator)
```
"""
function register_cov_estimator!(name::Symbol, ::Type{E}) where {E<:AbstractCovarianceEstimator}
    _COV_REGISTRY[name] = E
end
