# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Klein (2000) generalized Schur decomposition solver for linear RE models.

Solves: Gamma0 * y_t = Gamma1 * y_{t-1} + C + Psi * eps_t + Pi * eta_t
Returns: y_t = G1 * y_{t-1} + impact * eps_t + C_sol

Rewired to use the companion-QZ quadratic matrix equation via `_solve_qz_quadratic`,
which counts the roots of the 2n companion pencil (correct for forward-looking models).
The `_count_predetermined` and `_state_control_indices` helpers below remain available
for other solvers.

Reference:
Klein, Paul. 2000. "Using the Generalized Schur Form to Solve a Multivariate
Linear Rational Expectations Model." Journal of Economic Dynamics and Control
24 (10): 1405-1423.
"""

"""
    _lag_variable_indices(spec::_CompiledSpec) -> Vector{Int}

Return sorted indices of endogenous variables that appear structurally with a lag `[t-k]`
(`k >= 1`) in `spec`'s compiled sparsity pattern or equation ASTs.
"""
function _walk_symexpr_lags!(vars::Set{Int}, se::SymExpr, endog::Vector{Symbol})
    if (se.kind === :var || se.kind === :ref) && se.val isa Tuple{Symbol,Int}
        vname, offset = se.val::Tuple{Symbol,Int}
        if offset < 0
            idx = findfirst(==(vname), endog)
            idx !== nothing && push!(vars, idx)
        end
    end
    for a in se.args
        _walk_symexpr_lags!(vars, a, endog)
    end
    return vars
end

function _lag_variable_indices(spec::_CompiledSpec)
    ce = spec.compiled
    if ce isa CompiledEconomy && length(ce.endog) == spec.n_endog
        S_lag = ce.sparsity.S_lag
        return Int[j for j in 1:spec.n_endog if any(@view S_lag[:, j])]
    end
    vars = Set{Int}()
    for eq in spec.equations
        if eq.expr isa SymExpr
            _walk_symexpr_lags!(vars, eq.expr, spec.endog)
        elseif eq.expr isa Expr
            _walk_expr(eq.expr) do ex
                if _is_time_ref(ex, spec.endog)
                    offset = _parse_time_index(ex.args[2])
                    if offset < 0
                        idx = findfirst(==(ex.args[1]), spec.endog)
                        idx !== nothing && push!(vars, idx)
                    end
                end
            end
        end
    end
    return sort!(collect(vars))
end

"""
    _state_control_indices(ld::LinearDSGE{T}) → (state_idx::Vector{Int}, control_idx::Vector{Int})

Partition endogenous variables (`1:ld.spec.n_endog`) into predetermined state indices and
jump control indices.

For compiled DSL specifications (`spec.compiled isa CompiledEconomy`), uses exact structural
lag incidence (`ce.sparsity.S_lag`) so states with zero first-order steady-state derivative
(e.g., quadratic adjustment costs at steady state) are preserved for higher-order perturbation
while jump controls are never promoted by numerical Jacobian noise. For non-IR / raw specs,
combines equation AST lag incidence with a scale-relative `Gamma1[1:n, 1:n]` tolerance.
"""
function _state_control_indices(ld::LinearDSGE{T}) where {T}
    spec = ld.spec
    n = spec.n_endog
    ce = spec.compiled
    if ce isa CompiledEconomy && length(ce.endog) == n
        S_lag = ce.sparsity.S_lag
        state_idx = Int[]
        control_idx = Int[]
        for j in 1:n
            if any(@view S_lag[:, j])
                push!(state_idx, j)
            else
                push!(control_idx, j)
            end
        end
        return (state_idx, control_idx)
    end

    ast_lags = Set{Int}(_lag_variable_indices(spec))
    G0_n = @view ld.Gamma0[1:n, 1:n]
    G1_n = @view ld.Gamma1[1:n, 1:n]
    scale = max(maximum(abs, G0_n; init=zero(T)), maximum(abs, G1_n; init=zero(T)), one(T))
    tol = max(T(1e-8) * scale, eps(T) * T(100))

    state_idx = Int[]
    control_idx = Int[]
    for j in 1:n
        if (j in ast_lags) || any(x -> abs(x) > tol, @view(G1_n[:, j]))
            push!(state_idx, j)
        else
            push!(control_idx, j)
        end
    end
    return (state_idx, control_idx)
end

"""
    _count_predetermined(ld::LinearDSGE{T}) → Int

Count the number of predetermined (state) variables using [`_state_control_indices`](@ref).
"""
_count_predetermined(ld::LinearDSGE) = length(first(_state_control_indices(ld)))

"""
    klein(ld::LinearDSGE{T}, spec::_CompiledSpec{T}; div=1.0+1e-8,
          cluster_tol=1e-6, rank_rtol=1e-8, sparse=:auto,
          warn_cluster=true, f_lead=nothing) -> DSGESolution{T}

Solve the linear RE model represented by `ld`/`spec` via the companion-QZ quadratic
matrix equation (`_solve_qz_quadratic`), returning a `DSGESolution{T}`.

`:klein` and `:blanchard_kahn` are companion-QZ aliases sharing the same reduced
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
- `DSGESolution{T}`: first-order solution with `method=:klein`; `eu=[1,1]` signals determinacy.
"""
function klein(ld::LinearDSGE{T}, spec::_CompiledSpec{T};
               div::Real=_qz_default_div(T), cluster_tol::Real=_qz_default_cluster_tol(T),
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

    # Constants: C_sol = (I - G1)·y_ss, y_ss = (f₀+f₁+f_lead)⁻¹·C_raw (S-06 / #114).
    C_sol = if norm(C_raw) > eps(T)
        y_bar = real(Vector{T}(complex(f_0 + f_1 + f_lead_mat) \ complex(C_raw)))
        Vector{T}((I - G1) * y_bar)
    else
        zeros(T, n)
    end

    eigenvalues = Vector{ComplexF64}(eigvals(G1))
    DSGESolution{T}(G1, impact, C_sol, res.eu, :klein, eigenvalues, spec, ld)
end
