# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Blanchard-Kahn (1980) solver for linear RE models, implemented via the
companion-QZ quadratic matrix equation.

Solves: Gamma0 * y_t = Gamma1 * y_{t-1} + C + Psi * eps_t + Pi * eta_t
Returns: y_t = G1 * y_{t-1} + impact * eps_t + C_sol

The system is recast as `f_lead·G² + f_0·G + f_1 = 0` and solved via
`_solve_qz_quadratic`, which sizes determinacy by the 2n companion pencil's
stable-root count — correct for forward-looking, backward-looking, and mixed
models.

Reference:
Blanchard, Olivier J., and Charles M. Kahn. 1980. "The Solution of Linear
Difference Models under Rational Expectations." Econometrica 48 (5): 1305-1311.
"""

"""
    blanchard_kahn(ld::LinearDSGE{T}, spec::_CompiledSpec{T}; div=1.0+1e-8,
                   cluster_tol=1e-6, rank_rtol=1e-8, sparse=:auto,
                   warn_cluster=true, f_lead=nothing) -> DSGESolution{T}

Solve the linearized DSGE model via the companion-QZ quadratic solver (`_solve_qz_quadratic`).

`:blanchard_kahn` and `:klein` are companion-QZ aliases that share the same reduced
generalized-Schur solver and Sims (2002) rank conditions (`eu = [1, 1]` signals existence
and uniqueness), differing only in the recorded `method` metadata. Accepts both legacy
`n × n` and Sims state-expanded `(n + k) × (n + k)` [`LinearDSGE`](@ref) inputs.

# Arguments
- `ld::LinearDSGE{T}`: linearized model matrices from `linearize(spec)`.
- `spec::_CompiledSpec{T}`: compiled model specification (must have `steady_state` set).

# Keyword Arguments
- `div::Real=1.0 + 1e-8`: stable/unstable boundary for eigenvalue sorting.
- `cluster_tol::Real=1e-6`: relative tolerance for clustering eigenvalues near the unit circle.
- `rank_rtol::Real=1e-8`: relative singular-value tolerance for the Sims (2002) rank conditions.
- `sparse::Union{Bool,Symbol}=:auto`: sparse pencil mode (`:auto`, `true`, or `false`).
- `warn_cluster::Bool=true`: emit warning when multiple eigenvalues cluster near `|λ| = 1`.
- `f_lead::Union{Nothing,AbstractMatrix{T}}=nothing`: optional precomputed lead Jacobian matrix.

# Returns
- `DSGESolution{T}`: first-order solution with `method=:blanchard_kahn`; `eu=[1,1]` signals determinacy.
"""
function blanchard_kahn(ld::LinearDSGE{T}, spec::_CompiledSpec{T};
                        div::Real=_qz_default_div(T),
                        cluster_tol::Real=_qz_default_cluster_tol(T),
                        rank_rtol::Real=_qz_default_rank_rtol(T),
                        sparse::Union{Bool,Symbol}=:auto,
                        warn_cluster::Bool=true,
                        f_lead::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n = spec.n_endog

    f_0, f_1, f_ε, C_raw = _extract_raw_jacobians(ld)
    f_lead_mat = f_lead === nothing ? _dsge_jacobian(spec, spec.steady_state, :lead) : Matrix{T}(f_lead)

    res = _solve_qz_quadratic(f_0, f_1, f_lead_mat, f_ε; div=div, cluster_tol=cluster_tol,
                              rank_rtol=rank_rtol, sparse=sparse, warn_cluster=warn_cluster)
    G1 = res.G
    impact = res.impact

    # y_ss = (f₀+f₁+f_lead)⁻¹·C_raw — include the lead block (audit S-06 / #114).
    C_sol = if norm(C_raw) > eps(T)
        y_bar = real(Vector{T}(complex(f_0 + f_1 + f_lead_mat) \ complex(C_raw)))
        Vector{T}((I - G1) * y_bar)
    else
        zeros(T, n)
    end

    eigenvalues = Vector{ComplexF64}(eigvals(G1))
    DSGESolution{T}(G1, impact, C_sol, res.eu, :blanchard_kahn, eigenvalues, spec, ld)
end
