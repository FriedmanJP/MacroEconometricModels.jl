# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Kernel density estimation (EV-33, #441)
# =============================================================================

# --- Kernel functions -------------------------------------------------------
# All kernels are scaled to UNIT VARIANCE (the R `density()` convention), so a
# common bandwidth `h` produces comparable smoothing across kernels and each
# kernel integrates to one. This keeps the KDE a proper density.
@inline function _np_kernel(u::T, kernel::Symbol) where {T<:AbstractFloat}
    if kernel === :gaussian
        return exp(-u * u / 2) / sqrt(T(2π))
    elseif kernel === :epanechnikov
        # unit-variance Epanechnikov: support |u| < √5
        a = sqrt(T(5))
        return abs(u) < a ? (3 / (4a)) * (1 - (u / a)^2) : zero(T)
    elseif kernel === :triangular
        # unit-variance triangular: support |u| < √6
        a = sqrt(T(6))
        return abs(u) < a ? (1 / a) * (1 - abs(u) / a) : zero(T)
    elseif kernel === :uniform
        # unit-variance uniform (rectangular): support |u| < √3
        a = sqrt(T(3))
        return abs(u) < a ? 1 / (2a) : zero(T)
    else
        throw(ArgumentError("unknown kernel :$kernel (use :gaussian, :epanechnikov, :triangular, :uniform)"))
    end
end

# Interquartile range using the type-7 (linear-interpolation) quantile — matches
# R's default `IQR()`/`quantile()` and Julia's `Statistics.quantile` default.
_np_iqr(x::AbstractVector{T}) where {T} = quantile(x, T(0.75)) - quantile(x, T(0.25))

"""
    _bw_silverman(x) -> h

Silverman rule-of-thumb bandwidth (identical to R `stats::bw.nrd0`):
`h = 0.9 · min(σ̂, IQR/1.349) · n^(−1/5)`, with the documented fall-backs when
the spread degenerates.
"""
function _bw_silverman(x::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    hi = std(x)                       # sample sd, (n-1) denominator
    lo = min(hi, _np_iqr(x) / T(1.349))
    if lo == 0
        lo = hi > 0 ? hi : (abs(x[1]) > 0 ? abs(x[1]) : one(T))
    end
    return T(0.9) * lo * T(n)^(-T(1) / 5)
end

# --- Sheather–Jones plug-in (solve-the-equation) ----------------------------
# Exact pairwise evaluation (exploiting i <-> j symmetry) for small samples (n <= 512),
# and linear-binned O(n + nb^2) lag-weight evaluation (nb = 1000, matching R `bw.SJ`)
# for larger samples so each bisection iteration runs in O(nb) instead of O(n^2).
function _phi4(x::AbstractVector{T}, h::T) where {T<:AbstractFloat}
    n = length(x)
    s = T(3) * T(n)     # diagonal i == j terms: K^(4)(0) = 3
    inv_h = one(T) / h
    @inbounds for i in 1:(n - 1)
        xi = x[i]
        for j in (i + 1):n
            δ = (xi - x[j]) * inv_h
            δ2 = δ * δ
            s += T(2) * exp(-δ2 / 2) * (δ2 * δ2 - 6 * δ2 + 3)
        end
    end
    return s / (T(n) * T(n - 1) * h^5 * sqrt(T(2π)))
end

function _phi6(x::AbstractVector{T}, h::T) where {T<:AbstractFloat}
    n = length(x)
    s = T(-15) * T(n)   # diagonal i == j terms: K^(6)(0) = -15
    inv_h = one(T) / h
    @inbounds for i in 1:(n - 1)
        xi = x[i]
        for j in (i + 1):n
            δ = (xi - x[j]) * inv_h
            δ2 = δ * δ
            s += T(2) * exp(-δ2 / 2) * (δ2 * δ2 * δ2 - 15 * δ2 * δ2 + 45 * δ2 - 15)
        end
    end
    return s / (T(n) * T(n - 1) * h^7 * sqrt(T(2π)))
end

function _sj_bin_lag_weights(x::AbstractVector{T}, nb::Int=1000) where {T<:AbstractFloat}
    xmin, xmax = extrema(x)
    span = xmax - xmin
    d = span / T(nb - 1)
    cnt = zeros(T, nb)
    inv_d = one(T) / d
    @inbounds for xi in x
        pos = (xi - xmin) * inv_d
        k = clamp(floor(Int, pos) + 1, 1, nb - 1)
        frac = clamp(pos - T(k - 1), zero(T), one(T))
        cnt[k] += one(T) - frac
        cnt[k + 1] += frac
    end
    W_lag = zeros(T, nb)
    s0 = zero(T)
    @inbounds for p in 1:nb
        s0 += cnt[p] * cnt[p]
    end
    W_lag[1] = s0
    @inbounds for m in 1:(nb - 1)
        acc = zero(T)
        for p in 1:(nb - m)
            acc += cnt[p] * cnt[p + m]
        end
        W_lag[m + 1] = T(2) * acc
    end
    return W_lag, d
end

function _phi4_binned(W_lag::Vector{T}, d::T, n::Int, h::T) where {T<:AbstractFloat}
    s = T(3) * W_lag[1]
    inv_h = one(T) / h
    @inbounds for m in 1:(length(W_lag) - 1)
        wm = W_lag[m + 1]
        wm == zero(T) && continue
        δ = (T(m) * d) * inv_h
        δ > T(12) && break
        δ2 = δ * δ
        s += wm * exp(-δ2 / 2) * (δ2 * δ2 - 6 * δ2 + 3)
    end
    return s / (T(n) * T(n - 1) * h^5 * sqrt(T(2π)))
end

function _phi6_binned(W_lag::Vector{T}, d::T, n::Int, h::T) where {T<:AbstractFloat}
    s = T(-15) * W_lag[1]
    inv_h = one(T) / h
    @inbounds for m in 1:(length(W_lag) - 1)
        wm = W_lag[m + 1]
        wm == zero(T) && continue
        δ = (T(m) * d) * inv_h
        δ > T(12) && break
        δ2 = δ * δ
        s += wm * exp(-δ2 / 2) * (δ2 * δ2 * δ2 - 15 * δ2 * δ2 + 45 * δ2 - 15)
    end
    return s / (T(n) * T(n - 1) * h^7 * sqrt(T(2π)))
end

"""
    _bw_sj(x) -> h

Sheather–Jones (1991) plug-in bandwidth via the solve-the-equation rule
(mirrors R `stats::bw.SJ(method="ste")`). The root of `fSD(h) = (c₁/φ4(α₂(h)))^{1/5} − h`
is bracketed on `[0.1·hmax, hmax]` around the Silverman scale and located by
bisection; the SJ estimate targets the AMISE-optimal bandwidth through pilot
estimation of the integrated squared density derivative. Falls back to the
Silverman rule (with a warning) if the pilot functional is non-positive or the
bracket cannot be established.
"""
function _bw_sj(x::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(x)
    scale = min(std(x), _np_iqr(x) / T(1.349))
    if scale <= 0
        @warn "Sheather–Jones bandwidth: degenerate scale; falling back to Silverman rule"
        return _bw_silverman(x)
    end
    use_binned = n > 512 && (maximum(x) > minimum(x))
    W_lag, d_bin = use_binned ? _sj_bin_lag_weights(x, 1000) : (T[], zero(T))
    eval_phi4(h_val::T) = use_binned ? _phi4_binned(W_lag, d_bin, n, h_val) : _phi4(x, h_val)
    eval_phi6(h_val::T) = use_binned ? _phi6_binned(W_lag, d_bin, n, h_val) : _phi6(x, h_val)

    a = T(1.24) * scale * T(n)^(-T(1) / 7)
    b = T(1.23) * scale * T(n)^(-T(1) / 9)
    c1 = 1 / (2 * sqrt(T(π)) * n)
    TD = -eval_phi6(b)
    if !isfinite(TD) || TD <= 0
        @warn "Sheather–Jones bandwidth: non-positive pilot functional; falling back to Silverman rule"
        return _bw_silverman(x)
    end
    SDa = eval_phi4(a)
    if !isfinite(SDa) || SDa == 0
        @warn "Sheather–Jones bandwidth: degenerate pilot φ4; falling back to Silverman rule"
        return _bw_silverman(x)
    end
    alph2(h) = T(1.357) * (abs(SDa / TD))^(T(1) / 7) * h^(T(5) / 7)
    function fSD(h::T)
        a2 = alph2(h)
        (!isfinite(a2) || a2 <= zero(T)) && return T(NaN)
        p4 = eval_phi4(a2)
        (!isfinite(p4) || p4 <= zero(T)) && return T(NaN)
        return (c1 / p4)^(T(1) / 5) - h
    end

    hmax = T(1.144) * scale * T(n)^(-T(1) / 5)
    lower = T(0.1) * hmax
    upper = hmax
    flo = fSD(lower); fhi = fSD(upper)
    itry = 0
    while !isfinite(flo) || !isfinite(fhi) || flo * fhi > 0
        itry += 1
        if itry > 99
            @warn "Sheather–Jones bandwidth: could not bracket root; falling back to Silverman rule"
            return _bw_silverman(x)
        end
        if isodd(itry)
            upper *= T(1.2); fhi = fSD(upper)
        else
            lower /= T(1.2); flo = fSD(lower)
        end
    end
    # Bisection to a tight tolerance.
    for _ in 1:200
        mid = (lower + upper) / 2
        fm = fSD(mid)
        if !isfinite(fm)
            @warn "Sheather–Jones bandwidth: non-positive φ4 during bisection; falling back to Silverman rule"
            return _bw_silverman(x)
        end
        if abs(fm) < 1e-12 || (upper - lower) < 1e-10 * hmax
            return mid
        end
        if flo * fm <= 0
            upper = mid
        else
            lower = mid; flo = fm
        end
    end
    return (lower + upper) / 2
end

"""
    estimate_kde(y; kernel=:gaussian, bw=:silverman, npoints=512, cut=3.0)

Univariate kernel density estimate on an equally-spaced grid of `npoints`.

`f̂(x₀) = (1/nh) Σᵢ K((x₀ − yᵢ)/h)`.

# Arguments
- `kernel ∈ (:gaussian, :epanechnikov, :triangular, :uniform)` — unit-variance kernels.
- `bw` — bandwidth rule `:silverman` (R `bw.nrd0`), `:sj` (Sheather–Jones plug-in,
  R `bw.SJ`), or a positive finite real value.
- `npoints` — number of grid points (`>= 2`).
- `cut` — grid extends `cut·h` beyond the data range on each side (`>= 0`).

Returns [`KernelDensity`](@ref). A direct `O(n·npoints)` evaluation is used
(exact; FFTW binning is a possible optimisation for very large `n`).
"""
function estimate_kde(y::AbstractVector{<:Real}; kernel::Symbol=:gaussian,
                      bw::Union{Symbol,Real}=:silverman, npoints::Int=512,
                      cut::Real=3.0)
    T = float(eltype(y)) <: AbstractFloat ? float(eltype(y)) : Float64
    data = collect(T, y)
    _validate_data(data, "y")
    n = length(data)
    n >= 2 || throw(ArgumentError("estimate_kde requires at least 2 observations"))
    npoints >= 2 || throw(ArgumentError("npoints must be ≥ 2"))
    (isfinite(cut) && cut >= 0) || throw(ArgumentError("cut must be finite and non-negative, got $cut"))
    # kernel validity check (throws on unknown)
    _np_kernel(zero(T), kernel)

    local h::T
    bw_method::Symbol = :user
    if bw isa Symbol
        if bw === :silverman
            h = _bw_silverman(data); bw_method = :silverman
        elseif bw === :sj
            h = _bw_sj(data); bw_method = :sj
        else
            throw(ArgumentError("unknown bandwidth rule :$bw (use :silverman, :sj, or a real value)"))
        end
    else
        h = T(bw)
        (isfinite(h) && h > 0) || throw(ArgumentError("numeric bandwidth must be finite and positive, got $bw"))
    end

    lo = minimum(data) - cut * h
    hi = maximum(data) + cut * h
    grid = collect(range(lo, hi; length=npoints))
    dens = Vector{T}(undef, npoints)
    invnh = one(T) / (n * h)
    @inbounds for g in 1:npoints
        s = zero(T)
        xg = grid[g]
        for i in 1:n
            s += _np_kernel((xg - data[i]) / h, kernel)
        end
        dens[g] = s * invnh
    end
    return KernelDensity{T}(grid, dens, h, kernel, bw_method, data, n)
end
