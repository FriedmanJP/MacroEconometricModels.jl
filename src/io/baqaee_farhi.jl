# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# baqaee_farhi.jl — Domar weights helper (generalized Baqaee-Farhi lives on ProductionNetwork in bf_*.jl)

"""
    domar_weights(io::IOData) -> Vector

Compute the Hulten/Domar sales-to-GDP weights ``\\lambda_i = x_i / \\text{GDP}`` for each
sector in an Input-Output table, where ``\\text{GDP} = \\sum \\text{va}``.

# Arguments
- `io::IOData`: balanced Input-Output table container.

# Returns
- `Vector{T}`: length-`n` vector of Domar weights summing to at least `1` in economies with
  intermediate input trade.

# See Also
[`cost_based_domar`](@ref), [`revenue_based_domar`](@ref), [`production_network`](@ref)
"""
function domar_weights(io::IOData{T}) where {T<:AbstractFloat}
    gdp = sum(io.va)
    (isfinite(gdp) && gdp > zero(T)) || throw(ArgumentError(
        "domar_weights requires positive total value added (GDP = sum(io.va) > 0); got $gdp"))
    return Vector{T}(io.x ./ gdp)
end
