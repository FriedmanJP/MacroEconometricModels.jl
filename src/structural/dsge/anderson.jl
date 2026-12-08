# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Anderson Acceleration for Fixed-Point Iterations
#
# References:
#   Walker & Ni (2011), Anderson Acceleration for Fixed-Point Iterations,
#     SIAM J. Numer. Anal. 49(4): 1715–1735

"""
    _anderson_step(history, residuals, m) -> Vector{T}

Compute an Anderson-accelerated iterate from the last `m` iterates.

Given iterates `x_k` and residuals `r_k = g(x_k) - x_k`, solve:

    min ‖Σ αᵢ rᵢ‖²  s.t. Σ αᵢ = 1

and return the mixed iterate `x_new = Σ αᵢ (xᵢ + rᵢ)`.

# Arguments
- `history::Vector{Vector{T}}`: previous iterates x_k
- `residuals::Vector{Vector{T}}`: corresponding residuals r_k = g(x_k) - x_k
- `m::Int`: mixing depth (use last m entries)
"""
function _anderson_step(history::Vector{Vector{T}}, residuals::Vector{Vector{T}},
                         m::Int) where {T<:AbstractFloat}
    return _anderson_accelerate(history, residuals, m)
end
