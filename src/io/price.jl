# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# price.jl — Leontief cost-push price model (and Ghosh dual)

"""
    PriceModelResult{T<:AbstractFloat} <: AbstractIOResult

Output of [`io_price_model`](@ref): sectoral price responses to primary-cost shocks.

# Fields
- `dp` — ``n \\times 1`` price changes ``\\Delta p``
- `p` — ``n \\times 1`` new prices (base prices are ones in a value table)
- `dv` — ``n \\times 1`` effective primary-cost shock ``\\Delta v`` (value-added + tax)
- `mode` — `:leontief` (cost-push dual) or `:ghosh` (supply-side dual)
- `sectors` — sector labels
"""
struct PriceModelResult{T<:AbstractFloat} <: AbstractIOResult
    dp::Vector{T}
    p::Vector{T}
    dv::Vector{T}
    mode::Symbol
    sectors::Vector{String}
end

"""
    io_price_model(io; dva=nothing, dtax=nothing, mode=:leontief, check_productive=true) -> PriceModelResult{T}

Leontief **cost-push price model** (column orientation): pass-through of
primary-cost shocks into sectoral prices

```math
\\Delta p = (I - A')^{-1} \\Delta v
```

where ``A = Z\\hat{x}^{-1}`` is the technical-coefficients matrix and ``\\Delta v``
is the change in primary-input cost per unit of output. Base prices in a value
table satisfy ``p = (I - A')^{-1} v = \\mathbf{1}`` with
``v_j = (\\sum_k V_{kj}) / x_j``.

# Arguments
- `dva` — length-``n`` change in value-added coefficients, or a `Dict` mapping
  sector index/name → shock. Defaults to zeros.
- `dtax` — same shape; added to `dva` (e.g. a production-tax wedge).
- `mode` — `:leontief` (default) uses ``(I - A')^{-1}``; `:ghosh` uses the
  Dietzenbacher (1997) Ghosh price dual ``\\hat{x}^{-1} (I - B')^{-1} \\hat{x}``
  (see note below).
- `check_productive::Bool=true` — validate Hawkins–Simon productivity (``\\rho(A) < 1``
  or ``\\rho(B) < 1``) and throw `ArgumentError` on singular or non-productive systems.

# Orientation
Column orientation: ``A_{ij}`` = input of ``i`` per unit output of ``j``.
The dual multiplies on the left by ``(I - A')^{-1} = L'``.

!!! note "Dietzenbacher (1997) Ghosh price dual"
    With `mode=:ghosh`, prices are computed from the allocation coefficients
    ``B = \\hat{x}^{-1} Z`` and Ghosh inverse ``G = (I - B)^{-1}`` via
    ``\\Delta p = \\hat{x}^{-1} G' \\hat{x}\\,\\Delta v``. Dietzenbacher (1997)
    shows that under fixed physical quantities this Ghosh price model is
    mathematically equivalent to the Leontief cost-push dual ``L'\\Delta v``
    and preserves unit base prices ``\\hat{x}^{-1} G' \\hat{x} v = \\mathbf{1}``.
    (Only the *quantity* interpretation of Ghosh is critiqued by Oosterhaven 1988.)
"""
function io_price_model(io::IOData{T};
                        dva=nothing, dtax=nothing, mode::Symbol=:leontief,
                        check_productive::Bool=true) where {T<:AbstractFloat}
    n = length(io.x)
    dv = _price_shock_vector(io, dva, n) .+ _price_shock_vector(io, dtax, n)
    if mode === :leontief
        A = technical_coefficients(io)
        # Δp = (I − A')⁻¹ Δv = L' Δv (column dual); validate Hawkins-Simon without pinv fallback
        L = _checked_io_inverse(A, "A"; check_productive=check_productive)
        dp = L' * dv
    elseif mode === :ghosh
        B = allocation_coefficients(io)
        # Dietzenbacher (1997) Ghosh price dual: x̂ Δp = G' (x̂ Δv) ⇒ Δp = x̂⁻¹ G' x̂ Δv = L' Δv
        G = _checked_io_inverse(B, "B"; check_productive=check_productive)
        invx = _invdiag(io.x)
        dp = invx .* (G' * (io.x .* dv))
        # Guard zero-output sectors where x_i == 0 ⇒ Δp_i = Δv_i (matching L' Δv)
        @inbounds for i in 1:n
            if io.x[i] == zero(T)
                dp[i] = dv[i]
            end
        end
    else
        throw(ArgumentError("mode must be :leontief or :ghosh; got :$mode"))
    end
    p = ones(T, n) .+ dp
    PriceModelResult{T}(Vector{T}(dp), Vector{T}(p), Vector{T}(dv), mode, copy(io.sectors))
end

# Resolve a shock specification into a length-n Vector{T}.
function _price_shock_vector(io::IOData{T}, shock, n::Int) where {T<:AbstractFloat}
    shock === nothing && return zeros(T, n)
    if shock isa AbstractDict
        v = zeros(T, n)
        for (k, val) in shock
            idx = _sector_indices(io, k)
            length(idx) == 1 || throw(ArgumentError(
                "price shock key must identify a single sector; got $k → $idx"))
            v[idx[1]] = T(val)
        end
        return v
    end
    v = T.(vec(collect(shock)))
    length(v) == n || throw(ArgumentError(
        "shock vector length $(length(v)) must equal n=$n"))
    return v
end
