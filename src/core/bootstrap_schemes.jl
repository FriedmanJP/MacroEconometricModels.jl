# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — residual resampling schemes and Kilian bias correction ([T271])
#
# The VAR IRF bands resampled residuals i.i.d., which is valid only under conditional
# homoskedasticity and independence. Two standard alternatives are added here, plus the
# bias-correction step that the bootstrap docstring had been claiming ([T060] relabelled it as
# "not the Kilian (1998) bias-corrected bootstrap" and deferred the implementation to here).
#
# References:
#   Kilian, L. (1998). Small-sample confidence intervals for impulse response functions.
#     Review of Economics and Statistics 80(2), 218-230.
#   Gonçalves, S. & Kilian, L. (2004). Bootstrapping autoregressions with conditional
#     heteroskedasticity of unknown form. Journal of Econometrics 123(1), 89-120.
#   Brüggemann, R., Jentsch, C. & Trenkler, C. (2016). Inference in VARs with conditional
#     heteroskedasticity of unknown form. Journal of Econometrics 191(1), 69-85.
#   Mammen, E. (1993). Bootstrap and wild bootstrap for high dimensional linear models.
#     Annals of Statistics 21(1), 255-285.

"""
    _default_block_length(T_eff) → Int

Moving-block length when the caller does not pick one: `⌈T^{1/3}⌉`, the standard rate for
block-bootstrap consistency under weak dependence (Brüggemann et al. 2016), clamped to at
least 1 and at most `T_eff`.
"""
_default_block_length(T_eff::Int) = clamp(ceil(Int, cbrt(T_eff)), 1, max(T_eff, 1))

"""
    _wild_weights(rng, m, dist, ::Type{T}) → Vector{T}

`m` scalar multipliers for the wild bootstrap.

- `:rademacher` — `±1` with probability ½ each. Mean 0, variance 1, and symmetric, so it
  matches the first two moments of the residual and kills odd moments.
- `:mammen` — Mammen's (1993) two-point distribution, which additionally matches the THIRD
  moment (`E[w³] = 1`), at the cost of asymmetry. Preferred when residual skewness matters.
"""
function _wild_weights(rng::AbstractRNG, m::Int, dist::Symbol, ::Type{T}) where {T<:AbstractFloat}
    if dist === :rademacher
        return T[rand(rng, Bool) ? one(T) : -one(T) for _ in 1:m]
    elseif dist === :mammen
        sq5 = sqrt(T(5))
        lo = -(sq5 - 1) / 2          # ≈ -0.618
        hi = (sq5 + 1) / 2           # ≈  1.618
        p_lo = (sq5 + 1) / (2 * sq5) # probability of the LOW value
        return T[rand(rng, T) < p_lo ? lo : hi for _ in 1:m]
    end
    throw(ArgumentError("wild_dist must be :rademacher or :mammen; got :$dist"))
end

"""
    _mbb_position_shifts(U::AbstractMatrix{T}, ell::Int) -> Matrix{T}
    _mbb_position_shifts(z::AbstractVector{T}, ell::Int) -> Vector{T}

Brüggemann, Jentsch & Trenkler (2016, §3) position-wise centering adjustments for
the moving-block bootstrap with block length `ell`. For within-block position
`r ∈ 1:ell`, a uniform draw over block starts `1:(T_eff - ell + 1)` has bootstrap
expectation `pos_mean[r] = mean(U[r:(r + last_start - 1), :])`. Subtracting
`shift[r] = pos_mean[r] - mean(U)` ensures `E*[x*_t] == mean(U)` exactly at every
position `t` (eliminating the `O(ell/T)` endpoint under-sampling bias; reduces to
`pos_mean[r]` when `mean(U) == 0` and to zero when `ell == 1`).
"""
@inline function _finite_mean(v::AbstractVector{T}) where {T<:AbstractFloat}
    s = zero(T)
    c = 0
    @inbounds for x in v
        if isfinite(x)
            s += x
            c += 1
        end
    end
    return c > 0 ? s / T(c) : zero(T)
end

function _mbb_position_shifts(U::AbstractMatrix{T}, ell::Int) where {T<:AbstractFloat}
    T_eff, k = size(U)
    last_start = T_eff - ell + 1
    shifts = Matrix{T}(undef, ell, k)
    @inbounds for j in 1:k
        cm = _finite_mean(@view U[:, j])
        for r in 1:ell
            shifts[r, j] = _finite_mean(@view U[r:(r + last_start - 1), j]) - cm
        end
    end
    return shifts
end

function _mbb_position_shifts(z::AbstractVector{T}, ell::Int) where {T<:AbstractFloat}
    T_eff = length(z)
    last_start = T_eff - ell + 1
    zm = _finite_mean(z)
    shifts = Vector{T}(undef, ell)
    @inbounds for r in 1:ell
        shifts[r] = _finite_mean(@view z[r:(r + last_start - 1)]) - zm
    end
    return shifts
end

"""
    _bootstrap_residual_pool(U, k=0; center=true, dof_adjust=true) -> Matrix{T}
    _bootstrap_residual_pool(u, k=0; center=true, dof_adjust=true) -> Vector{T}

Construct a non-mutating bootstrap residual pool by column-wise centering (using finite
observations only, preserving non-finite entries such as missing proxy instruments) and
applying the Stine (1987) finite-sample degrees-of-freedom rescaling
`sqrt(T_fin / (T_fin - k_j))` when `dof_adjust && k_j > 0 && T_fin > k_j`.

Accepts scalar `k::Integer` (shared across all columns) or per-column
`k::AbstractVector{<:Integer}` (length must match `size(U, 2)`).
"""
function _bootstrap_residual_pool(U::AbstractMatrix{T},
                                  k::Union{Integer,AbstractVector{<:Integer}}=0;
                                  center::Bool=true,
                                  dof_adjust::Bool=true) where {T<:AbstractFloat}
    T_eff, ncols = size(U)
    if k isa Integer
        k >= 0 || throw(ArgumentError("k must be non-negative; got $k"))
    else
        length(k) == ncols || throw(ArgumentError(
            "per-column k length ($(length(k))) must match residual columns ($ncols)"))
        all(>=(0), k) || throw(ArgumentError("all entries of k must be non-negative"))
    end
    out = Matrix{T}(U)
    (T_eff == 0 || ncols == 0 || (!center && !dof_adjust)) && return out
    @inbounds for j in 1:ncols
        col = @view out[:, j]
        T_fin = 0
        s = zero(T)
        for x in col
            if isfinite(x)
                s += x
                T_fin += 1
            end
        end
        T_fin == 0 && continue
        mu = center ? (s / T(T_fin)) : zero(T)
        kj = k isa Integer ? Int(k) : Int(k[j])
        scale = (dof_adjust && kj > 0 && T_fin > kj) ? sqrt(T(T_fin) / T(T_fin - kj)) : one(T)
        if center || scale != one(T)
            for i in 1:T_eff
                x = out[i, j]
                if isfinite(x)
                    out[i, j] = (x - mu) * scale
                end
            end
        end
    end
    return out
end

function _bootstrap_residual_pool(u::AbstractVector{T},
                                  k::Integer=0;
                                  center::Bool=true,
                                  dof_adjust::Bool=true) where {T<:AbstractFloat}
    return vec(_bootstrap_residual_pool(reshape(u, :, 1), k;
                                        center=center, dof_adjust=dof_adjust))
end

"""
    _resample_residuals(U, scheme, rng; block_length=0, wild_dist=:rademacher,
                        k=0, center=true, dof_adjust=true) → Matrix

Draw a bootstrap residual sample from the `T_eff × n` residual matrix `U`.

By default, pre-pools `U` via `_bootstrap_residual_pool(U, k; center=center, dof_adjust=dof_adjust)`
once before resampling (centering finite entries and applying Stine's `sqrt(T_fin / (T_fin - k))`
rescaling when `k > 0`). Callers that pre-pool `U` outside a loop should pass
`k=0, center=false, dof_adjust=false` to avoid double-scaling.

- `:iid` — resample rows with replacement. Valid under i.i.d. errors; this is the historical
  behaviour and remains the default.
- `:wild` — multiply each residual ROW by one scalar draw. Because the whole row shares the
  multiplier, the contemporaneous cross-equation covariance is preserved exactly while the
  conditional variance is randomised — that is what makes it robust to conditional
  heteroskedasticity of unknown form (Gonçalves & Kilian 2004).
- `:block` — moving-block with Brüggemann–Jentsch–Trenkler (2016) position-wise centering:
  concatenate `⌈T_eff/ℓ⌉` contiguous blocks of length `ℓ` drawn uniformly at random, apply
  position-wise mean centering so `E*[U*_t] == mean(U)` at every index, then truncate to
  `T_eff` rows. Contiguity retains serial dependence within a block while removing the
  `O(ℓ/T)` endpoint bias.

Every scheme returns exactly `T_eff` rows, so the caller's downstream code is unchanged.
"""
function _resample_residuals(U::AbstractMatrix{T}, scheme::Symbol, rng::AbstractRNG;
                             block_length::Int=0,
                             wild_dist::Symbol=:rademacher,
                             k::Union{Integer,AbstractVector{<:Integer}}=0,
                             center::Bool=true,
                             dof_adjust::Bool=true) where {T<:AbstractFloat}
    block_length < 0 && throw(ArgumentError("block_length must be non-negative; got $block_length"))
    T_eff = size(U, 1)
    T_eff == 0 && return copy(U)
    Up = _bootstrap_residual_pool(U, k; center=center, dof_adjust=dof_adjust)
    if scheme === :iid
        return Up[rand(rng, 1:T_eff, T_eff), :]
    elseif scheme === :wild
        return Up .* _wild_weights(rng, T_eff, wild_dist, T)
    elseif scheme === :block
        ell = block_length > 0 ? min(block_length, T_eff) : _default_block_length(T_eff)
        n_blocks = cld(T_eff, ell)
        last_start = T_eff - ell + 1
        shifts = _mbb_position_shifts(Up, ell)
        ncols = size(Up, 2)
        out = Matrix{T}(undef, n_blocks * ell, ncols)
        @inbounds for b in 1:n_blocks
            s = rand(rng, 1:last_start)
            base = (b - 1) * ell
            for j in 1:ncols, r in 1:ell
                out[base + r, j] = Up[s + r - 1, j] - shifts[r, j]
            end
        end
        return out[1:T_eff, :]
    end
    throw(ArgumentError("bootstrap must be :iid, :wild, or :block; got :$scheme"))
end

"""Resample residuals and a contemporaneous instrument with the same draws.

Applies Stine DoF rescaling only to `U` (never to the external instrument `z`).
"""
function _resample_residuals_with_z(U::AbstractMatrix{T}, z::AbstractVector,
    scheme::Symbol, rng::AbstractRNG; block_length::Int=0,
    wild_dist::Symbol=:rademacher,
    k::Union{Integer,AbstractVector{<:Integer}}=0,
    center::Bool=true,
    dof_adjust::Bool=true) where {T<:AbstractFloat}
    block_length < 0 && throw(ArgumentError("block_length must be non-negative; got $block_length"))
    T_eff = size(U, 1)
    length(z) == T_eff || throw(ArgumentError(
        "instrument length $(length(z)) must match residual sample $T_eff"))
    zT = T.(z)
    T_eff == 0 && return copy(U), copy(zT)
    Up = _bootstrap_residual_pool(U, k; center=center, dof_adjust=dof_adjust)
    zp = _bootstrap_residual_pool(zT, 0; center=center, dof_adjust=false)
    if scheme === :iid
        idx = rand(rng, 1:T_eff, T_eff)
        return Up[idx, :], zp[idx]
    elseif scheme === :wild
        w = _wild_weights(rng, T_eff, wild_dist, T)
        return Up .* w, zp .* w
    elseif scheme === :block
        ell = block_length > 0 ? min(block_length, T_eff) : _default_block_length(T_eff)
        n_blocks = cld(T_eff, ell)
        last_start = T_eff - ell + 1
        shiftsU = _mbb_position_shifts(Up, ell)
        shiftsz = _mbb_position_shifts(zp, ell)
        ncols = size(Up, 2)
        outU = Matrix{T}(undef, n_blocks * ell, ncols)
        outz = Vector{T}(undef, n_blocks * ell)
        @inbounds for b in 1:n_blocks
            s = rand(rng, 1:last_start)
            base = (b - 1) * ell
            for r in 1:ell
                outz[base + r] = zp[s + r - 1] - shiftsz[r]
            end
            for j in 1:ncols, r in 1:ell
                outU[base + r, j] = Up[s + r - 1, j] - shiftsU[r, j]
            end
        end
        return outU[1:T_eff, :], outz[1:T_eff]
    end
    throw(ArgumentError("bootstrap must be :iid, :wild, or :block; got :$scheme"))
end

"""Jointly resample residuals and instruments; applies DoF rescaling only to `U`."""
function _resample_uz(U::AbstractMatrix{T}, Z::AbstractMatrix, scheme::Symbol, rng::AbstractRNG;
                      block_length::Int=0,
                      wild_dist::Symbol=:rademacher,
                      k::Union{Integer,AbstractVector{<:Integer}}=0,
                      center::Bool=true,
                      dof_adjust::Bool=true) where {T<:AbstractFloat}
    size(Z, 1) == size(U, 1) || throw(ArgumentError(
        "instrument rows $(size(Z, 1)) must match residual sample $(size(U, 1))"))
    Up = _bootstrap_residual_pool(U, k; center=center, dof_adjust=dof_adjust)
    Zp = _bootstrap_residual_pool(Matrix{T}(Z), 0; center=center, dof_adjust=false)
    UZb = _resample_residuals(hcat(Up, Zp), scheme, rng;
                              block_length=block_length, wild_dist=wild_dist,
                              k=0, center=false, dof_adjust=false)
    n = size(U, 2)
    UZb[:, 1:n], UZb[:, (n + 1):end]
end

"""Resample `U` (and proxy instruments when `Z_eff !== nothing`); return `(U_boot, kwargs)`."""
function _resample_for_method(U::AbstractMatrix{T}, Z_eff, scheme::Symbol, rng::AbstractRNG,
                              kwargs; block_length::Int=0,
                              wild_dist::Symbol=:rademacher,
                              k::Union{Integer,AbstractVector{<:Integer}}=0,
                              center::Bool=true,
                              dof_adjust::Bool=true) where {T<:AbstractFloat}
    if Z_eff === nothing
        return _resample_residuals(U, scheme, rng; block_length=block_length, wild_dist=wild_dist,
                                   k=k, center=center, dof_adjust=dof_adjust), kwargs
    end
    U_boot, Z_boot = _resample_uz(U, Z_eff, scheme, rng; block_length=block_length, wild_dist=wild_dist,
                                  k=k, center=center, dof_adjust=dof_adjust)
    kw = Dict{Symbol,Any}(pairs(kwargs))
    kw[:instruments] = Z_boot
    kw[:instrument] = Z_boot
    return U_boot, kw
end

"""
    _kilian_bias_correction(B, Psi, n, p) → (B_corrected, delta)

Apply the Kilian (1998) bias correction `B − δ·Ψ` with the **stationarity adjustment**.

Subtracting the raw bias estimate can push the companion matrix outside the unit circle, which
would make the bias-corrected model explosive and the bands meaningless. Kilian's rule:

1. If the uncorrected estimate is already non-stationary, apply NO correction (`δ = 0`) — the
   bias formula is derived for the stationary case and correcting here would compound the
   problem.
2. Otherwise start at `δ = 1` and shrink by `0.01` until the corrected companion is stable.

Returns the corrected coefficients and the `δ` actually used, so callers can report how much of
the correction survived.
"""
function _kilian_bias_correction(B::AbstractMatrix{T}, Psi::AbstractMatrix{T},
                                 n::Int, p::Int) where {T<:AbstractFloat}
    rho(M) = maximum(abs.(eigvals(companion_matrix(M, n, p))); init=zero(T))
    rho(B) >= one(T) && return (copy(B), zero(T))     # rule 1
    delta = one(T)
    while delta > zero(T)
        Bc = B - delta * Psi
        rho(Bc) < one(T) && return (Bc, delta)
        delta -= T(0.01)
    end
    return (copy(B), zero(T))
end

"""
    _estimate_var_bias(model, reps, scheme, rng; block_length, wild_dist) → Psi

Inner-bootstrap estimate of the small-sample bias of the VAR OLS coefficients:
`Ψ = E[B*] − B̂`, with `B*` re-estimated from data regenerated at `B̂`.

This is the first stage of Kilian's bootstrap-after-bootstrap. Draws are seeded from `rng`
up front and written to fixed slots, so the estimate does not depend on thread scheduling
([T144]).
"""
function _estimate_var_bias(model::VARModel{T}, reps::Int, scheme::Symbol, rng::AbstractRNG;
                            block_length::Int=0,
                            wild_dist::Symbol=:rademacher,
                            dof_adjust::Bool=true) where {T<:AbstractFloat}
    n, p = nvars(model), model.p
    U, T_eff = model.U, size(model.U, 1)
    U_pool = _bootstrap_residual_pool(U, ncoefs(model); center=true, dof_adjust=dof_adjust)
    Y_init = model.Y[1:p, :]
    acc = [zeros(T, size(model.B)) for _ in 1:reps]
    ok = fill(false, reps)
    seeds = rand(rng, UInt64, reps)
    _parallel_for(reps) do r
        local_rng = Random.Xoshiro(seeds[r])
        _suppress_warnings() do
            U_boot = _resample_residuals(U_pool, scheme, local_rng;
                                         block_length=block_length, wild_dist=wild_dist,
                                         k=0, center=false, dof_adjust=false)
            Y_boot = _simulate_var(Y_init, model.B, U_boot, T_eff + p)
            m = estimate_var(Y_boot, p; check_stability=false)
            if size(m.B) == size(model.B) && all(isfinite, m.B)
                acc[r] = m.B
                ok[r] = true
            end
        end
    end
    kept = findall(ok)
    isempty(kept) && return zeros(T, size(model.B))
    return sum(acc[kept]) / length(kept) - model.B
end

"""
    _apply_boot_bias_correction(m, Psi, n, p, active) → VARModel

Second stage of Kilian's bootstrap-after-bootstrap: correct a single bootstrap re-estimate by
the SAME bias `Ψ` that re-centred the DGP, with the stationarity shrinkage applied per draw.

Returns `m` untouched when `active` is false, so the default path allocates nothing extra.
"""
function _apply_boot_bias_correction(m::VARModel{T}, Psi::AbstractMatrix{T},
                                     n::Int, p::Int, active::Bool) where {T<:AbstractFloat}
    active || return m
    size(m.B) == size(Psi) || return m
    Bc, _ = _kilian_bias_correction(m.B, Psi, n, p)
    return VARModel(m.Y, p, Bc, m.U, m.Sigma, m.aic, m.bic, m.hqic, m.varnames)
end
