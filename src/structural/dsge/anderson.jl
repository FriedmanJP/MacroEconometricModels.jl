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
    _anderson_step(history, residuals, m; beta=1.0, cond_max=1e10, safeguard_factor=10.0) -> Vector{T}

Compute a safeguarded thin-QR Anderson-accelerated iterate from the last `m` iterates
via [`_anderson_accelerate`](@ref) (Walker & Ni 2011; Pollock et al. 2019).

Given iterates `x_k` and residuals `r_k = g(x_k) - x_k`, solves:

    min ‖r_last - DR · γ‖₂

via thin QR with automatic column dropping when `cond(R) > cond_max`, and returns
the mixed iterate `x_new = Σ αᵢ (xᵢ + β rᵢ)` (falling back to the damped Picard
step `x_last + β r_last` if weights exceed `safeguard_factor` or become non-finite).

# Arguments
- `history::Vector{Vector{T}}`: previous iterates `x_k`
- `residuals::Vector{Vector{T}}`: corresponding residuals `r_k = g(x_k) - x_k`
- `m::Int`: mixing depth (use last `m` entries)

# Keyword Arguments
- `beta::Real=1.0`: mixing damping parameter `β`
- `cond_max::Real=1e10`: maximum condition number estimate of `R` before dropping oldest column
- `safeguard_factor::Real=10.0`: weight-norm safeguard multiplier (`∑|αᵢ| ≤ safeguard_factor * m_eff`)
"""
function _anderson_step(history::Vector{Vector{T}}, residuals::Vector{Vector{T}},
                         m::Int; kwargs...) where {T<:AbstractFloat}
    return _anderson_accelerate(history, residuals, m; kwargs...)
end
