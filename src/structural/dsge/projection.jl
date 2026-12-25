# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Chebyshev Collocation Projection Solver
#
# References:
#   Judd (1998), Numerical Methods in Economics
#   Malin-Krueger-Kubler (2011), Solving the Multi-Country RBC Model
#   Judd-Maliar-Maliar-Valero (2014), Smolyak Method for Nonlinear Dynamic Models

# =============================================================================
# Chebyshev Basis Helpers
# =============================================================================

"""
    _chebyshev_nodes(n::Int) -> Vector{Float64}

Chebyshev extrema (Gauss-Lobatto) nodes on [-1,1]: `x_j = cos(πj/(n-1))` for j=0,...,n-1.
"""
function _chebyshev_nodes(n::Int)
    n >= 2 || throw(ArgumentError("n must be >= 2 for Chebyshev nodes"))
    [cos(π * j / (n - 1)) for j in 0:(n - 1)]
end

"""
    _chebyshev_eval!(out::AbstractVector{T}, x::T, degree::Int) -> out

In-place evaluation of Chebyshev polynomials `T_0(x), ..., T_degree(x)` into `out`
(length >= `degree + 1`). Zero heap allocations.
"""
@inline function _chebyshev_eval!(out::AbstractVector{T}, x::T,
                                  degree::Int) where {T<:AbstractFloat}
    @inbounds begin
        out[1] = one(T)
        if degree >= 1
            out[2] = x
        end
        two_x = T(2) * x
        for k in 2:degree
            out[k + 1] = two_x * out[k] - out[k - 1]
        end
    end
    return out
end

"""
    _chebyshev_eval_and_deriv!(t_out, dt_out, x::T, degree::Int)

In-place evaluation of Chebyshev polynomials `T_0(x)..T_degree(x)` and their
first derivatives `T'_0(x)..T'_degree(x)` into `t_out` and `dt_out`. Zero allocations.
"""
@inline function _chebyshev_eval_and_deriv!(t_out::AbstractVector{T},
                                            dt_out::AbstractVector{T},
                                            x::T, degree::Int) where {T<:AbstractFloat}
    @inbounds begin
        t_out[1] = one(T)
        dt_out[1] = zero(T)
        if degree >= 1
            t_out[2] = x
            dt_out[2] = one(T)
        end
        two_x = T(2) * x
        for k in 2:degree
            t_out[k + 1] = two_x * t_out[k] - t_out[k - 1]
            dt_out[k + 1] = T(2) * t_out[k] + two_x * dt_out[k] - dt_out[k - 1]
        end
    end
    return nothing
end

"""
    _chebyshev_eval(x::Real, degree::Int) -> Vector{Float64}

Evaluate Chebyshev polynomials T_0(x), T_1(x), ..., T_degree(x) at scalar x.
Uses the recurrence T_{n+1}(x) = 2x T_n(x) - T_{n-1}(x).
"""
function _chebyshev_eval(x::Real, degree::Int)
    vals = Vector{Float64}(undef, degree + 1)
    return _chebyshev_eval!(vals, Float64(x), degree)
end

"""
    _chebyshev_basis_point!(b_out, t_buf, z, multi_indices, max_deg) -> b_out

Zero-allocation evaluation of the tensor/Smolyak Chebyshev basis at a single
unit-box point `z` (length `nx`) into `b_out` (length `n_basis`), using
scratch matrix `t_buf` of size `(max_deg + 1) × nx`.
"""
function _chebyshev_basis_point!(b_out::AbstractVector{T},
                                 t_buf::AbstractMatrix{T},
                                 z::AbstractVector{T},
                                 multi_indices::AbstractMatrix{Int},
                                 max_deg::Int) where {T<:AbstractFloat}
    n_basis, nx = size(multi_indices)
    @inbounds for d in 1:nx
        zd = z[d]
        t_buf[1, d] = one(T)
        if max_deg >= 1
            t_buf[2, d] = zd
        end
        two_z = T(2) * zd
        for k in 2:max_deg
            t_buf[k + 1, d] = two_z * t_buf[k, d] - t_buf[k - 1, d]
        end
    end
    @inbounds for k in 1:n_basis
        acc = one(T)
        for d in 1:nx
            acc *= t_buf[multi_indices[k, d] + 1, d]
        end
        b_out[k] = acc
    end
    return b_out
end

"""
    _chebyshev_basis_and_deriv_point!(b_out, db_dx_out, t_buf, dt_buf, z, scale_fac, multi_indices, max_deg)

Zero-allocation evaluation of the Chebyshev basis vector `b_out` (length `n_basis`)
and its physical-state Jacobian `db_dx_out` (`n_basis × nx`, scaled by `scale_fac[d] = dz_d/dx_d`)
at a single unit-box point `z`.
"""
function _chebyshev_basis_and_deriv_point!(b_out::AbstractVector{T},
                                           db_dx_out::AbstractMatrix{T},
                                           t_buf::AbstractMatrix{T},
                                           dt_buf::AbstractMatrix{T},
                                           z::AbstractVector{T},
                                           scale_fac::AbstractVector{T},
                                           multi_indices::AbstractMatrix{Int},
                                           max_deg::Int) where {T<:AbstractFloat}
    n_basis, nx = size(multi_indices)
    @inbounds for d in 1:nx
        zd = z[d]
        t_buf[1, d] = one(T)
        dt_buf[1, d] = zero(T)
        if max_deg >= 1
            t_buf[2, d] = zd
            dt_buf[2, d] = one(T)
        end
        two_z = T(2) * zd
        for k in 2:max_deg
            t_buf[k + 1, d] = two_z * t_buf[k, d] - t_buf[k - 1, d]
            dt_buf[k + 1, d] = T(2) * t_buf[k, d] + two_z * dt_buf[k, d] - dt_buf[k - 1, d]
        end
    end
    @inbounds for k in 1:n_basis
        acc = one(T)
        for d in 1:nx
            acc *= t_buf[multi_indices[k, d] + 1, d]
        end
        b_out[k] = acc
        for d in 1:nx
            sf = scale_fac[d]
            if iszero(sf)
                db_dx_out[k, d] = zero(T)
            else
                prod_other = dt_buf[multi_indices[k, d] + 1, d] * sf
                for r in 1:nx
                    r == d && continue
                    prod_other *= t_buf[multi_indices[k, r] + 1, r]
                end
                db_dx_out[k, d] = prod_other
            end
        end
    end
    return nothing
end

"""
    _chebyshev_basis_multi(X::AbstractMatrix, multi_indices::AbstractMatrix{Int}) -> Matrix{Float64}

Evaluate tensor-product Chebyshev basis at points X (n_points x nx).
multi_indices is n_basis x nx, each row gives (i_1,...,i_nx) polynomial degrees.
Returns n_points x n_basis basis matrix.
"""
function _chebyshev_basis_multi(X::AbstractMatrix, multi_indices::AbstractMatrix{Int})
    n_points, nx = size(X)
    n_basis = size(multi_indices, 1)
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)

    B = Matrix{Float64}(undef, n_points, n_basis)
    t_buf = Matrix{Float64}(undef, max_deg + 1, nx)
    z_row = Vector{Float64}(undef, nx)
    b_row = Vector{Float64}(undef, n_basis)

    @inbounds for i in 1:n_points
        for d in 1:nx
            z_row[d] = Float64(X[i, d])
        end
        _chebyshev_basis_point!(b_row, t_buf, z_row, multi_indices, max_deg)
        for k in 1:n_basis
            B[i, k] = b_row[k]
        end
    end

    return B
end

# =============================================================================
# Scaling
# =============================================================================

"""
    _scale_to_unit(x::AbstractVector, bounds::AbstractMatrix) -> Vector

Affine map from [a_i, b_i] to [-1, 1] for each dimension.
bounds is nx x 2 with bounds[i,:] = [a_i, b_i].
"""
function _scale_to_unit(x::AbstractVector, bounds::AbstractMatrix)
    a = @view bounds[:, 1]
    b = @view bounds[:, 2]
    return 2.0 .* (x .- a) ./ (b .- a) .- 1.0
end

"""
    _scale_from_unit(z::AbstractVector, bounds::AbstractMatrix) -> Vector

Affine map from [-1, 1] to [a_i, b_i] for each dimension.
"""
function _scale_from_unit(z::AbstractVector, bounds::AbstractMatrix)
    a = @view bounds[:, 1]
    b = @view bounds[:, 2]
    return a .+ (z .+ 1.0) ./ 2.0 .* (b .- a)
end

# Matrix versions for multiple points
function _scale_to_unit(X::AbstractMatrix, bounds::AbstractMatrix)
    n = size(X, 1)
    Z = similar(X, Float64)
    for i in 1:n
        Z[i, :] = _scale_to_unit(X[i, :], bounds)
    end
    return Z
end

function _scale_from_unit(Z::AbstractMatrix, bounds::AbstractMatrix)
    n = size(Z, 1)
    X = similar(Z, Float64)
    for i in 1:n
        X[i, :] = _scale_from_unit(Z[i, :], bounds)
    end
    return X
end

# =============================================================================
# Grid Construction
# =============================================================================

"""
    _tensor_grid(nx::Int, degree::Int) -> (nodes, multi_indices)

Tensor-product Chebyshev grid. Returns:
- `nodes`: (degree+1)^nx x nx matrix of grid points in [-1,1]
- `multi_indices`: (degree+1)^nx x nx matrix of polynomial multi-indices
"""
function _tensor_grid(nx::Int, degree::Int)
    n1d = degree + 1
    nodes1d = _chebyshev_nodes(n1d)
    n_total = n1d^nx

    nodes = zeros(n_total, nx)
    mi = zeros(Int, n_total, nx)

    for idx in 0:(n_total - 1)
        rem = idx
        for d in nx:-1:1
            j = rem % n1d
            rem = div(rem, n1d)
            nodes[idx + 1, d] = nodes1d[j + 1]
            mi[idx + 1, d] = j
        end
    end

    return nodes, mi
end

"""
    _cc_points(level::Int) -> Vector{Float64}

Nested Clenshaw-Curtis (Chebyshev extrema) points for a one-dimensional Smolyak level.
Level 0 is the single midpoint; level `l >= 1` has `m_l = 2^l + 1` points, and the
level-`l` set nests the level-`(l-1)` set.
"""
function _cc_points(level::Int)
    if level == 0
        return [0.0]
    else
        m = 2^level + 1
        return [cos(π * j / (m - 1)) for j in 0:(m - 1)]
    end
end

"""
    _smolyak_level_vector(nx::Int, mu) -> Vector{Int}

Normalize a Smolyak approximation level into a per-dimension level vector of length `nx`.
A scalar `mu` gives the isotropic vector `fill(mu, nx)`; an `nx`-vector is validated and
returned as-is (the anisotropic case).
"""
function _smolyak_level_vector(nx::Int, mu)
    if mu isa Integer
        mu >= 0 || throw(ArgumentError("smolyak_mu must be >= 0, got $mu"))
        return fill(Int(mu), nx)
    end
    v = collect(Int, mu)
    length(v) == nx || throw(ArgumentError(
        "smolyak_mu must be a scalar or a vector of length nx=$nx, got length $(length(v))"))
    all(>=(0), v) || throw(ArgumentError("all smolyak_mu entries must be >= 0, got $v"))
    return v
end

"""
    _smolyak_admissible_levels(mu_vec::Vector{Int}) -> Vector{Vector{Int}}

Admissible (downward-closed) Smolyak level set for per-dimension levels `mu_vec`.

The dimension-adaptive weighting of Gerstner & Griebel (2003) admits the levels
`{l ∈ ℕ₀^d : Σ_k l_k / μ_k ≤ 1}`. To keep the test exact in integer arithmetic the
rule is scaled by `P = lcm(μ_k)`, giving weights `w_k = P ÷ μ_k` and the test
`Σ_k w_k l_k ≤ P`. A dimension with `μ_k = 0` is pinned at level 0.

With `μ_k = μ` for all `k` this reduces to `P = μ`, `w_k = 1`, i.e. the isotropic
rule `|l|_1 ≤ μ` (equivalently `|α|_1 ≤ μ + d` for `α = l + 1`).
"""
function _smolyak_admissible_levels(mu_vec::Vector{Int})
    d = length(mu_vec)
    d >= 1 || throw(ArgumentError("Smolyak level vector must be non-empty"))
    positives = filter(>(0), mu_vec)
    isempty(positives) && return [zeros(Int, d)]

    P = foldl(lcm, positives)
    # μ_k = 0 ⇒ weight P+1 > P ⇒ only l_k = 0 is admissible in that dimension.
    w = [m == 0 ? P + 1 : P ÷ m for m in mu_vec]

    levels = Vector{Vector{Int}}()
    l = zeros(Int, d)
    function _rec(k::Int, budget::Int)
        if k > d
            push!(levels, copy(l))
            return nothing
        end
        lk = 0
        while lk * w[k] <= budget
            l[k] = lk
            _rec(k + 1, budget - lk * w[k])
            lk += 1
        end
        l[k] = 0
        return nothing
    end
    _rec(1, P)
    sort!(levels)
    return levels
end

"""
    _smolyak_block_nodes(l::AbstractVector{Int}) -> Vector{Vector{Float64}}

Tensor-product Clenshaw-Curtis nodes contributed by the single Smolyak level block `l`.
Coordinates are rounded to 14 digits so nested points compare equal across blocks.
"""
function _smolyak_block_nodes(l::AbstractVector{Int})
    nx = length(l)
    pts_per_dim = [_cc_points(lk) for lk in l]
    sizes = [length(p) for p in pts_per_dim]
    n_combo = prod(sizes)
    out = Vector{Vector{Float64}}(undef, n_combo)
    for idx in 0:(n_combo - 1)
        pt = zeros(nx)
        rem = idx
        for d in nx:-1:1
            j = rem % sizes[d]
            rem = div(rem, sizes[d])
            pt[d] = pts_per_dim[d][j + 1]
        end
        out[idx + 1] = round.(pt; digits=14)
    end
    return out
end

"""
    _smolyak_grid_from_levels(levels::Vector{Vector{Int}}) -> (nodes, multi_indices)

Build the sparse grid and the matching polynomial multi-index set from an admissible
Smolyak level set.

Both come out of the SAME combination loop, so the collocation basis is unisolvent on the
sparse grid: a nested Clenshaw-Curtis level `l` contributes both its `m_l` points and the
degrees `0:(m_l - 1)`. (The pre-#218 code took the full total-degree set `|α|₁ ≤ μ + nx` and
clipped it by row sum, which is NOT unisolvent — for `d=2, μ=1` it kept `(1,1)`, whose `x·y`
basis vanishes at every one of the 5 nodes, while dropping `(2,0)`/`(0,2)`.)
"""
function _smolyak_grid_from_levels(levels::Vector{Vector{Int}})
    isempty(levels) && throw(ArgumentError("Smolyak level set must be non-empty"))
    nx = length(first(levels))

    all_points = Set{Vector{Float64}}()
    index_set = Set{Vector{Int}}()

    for l in levels
        length(l) == nx || throw(ArgumentError("All Smolyak levels must have length $nx"))
        pts_per_dim = [_cc_points(lk) for lk in l]
        sizes = [length(p) for p in pts_per_dim]
        n_combo = prod(sizes)
        for idx in 0:(n_combo - 1)
            pt = zeros(nx)
            alpha = zeros(Int, nx)
            rem = idx
            for d in nx:-1:1
                j = rem % sizes[d]
                rem = div(rem, sizes[d])
                pt[d] = pts_per_dim[d][j + 1]
                alpha[d] = j                 # admissible degree 0:(m_d-1) for this tensor block
            end
            push!(all_points, round.(pt; digits=14))
            push!(index_set, alpha)
        end
    end

    nodes_list = collect(all_points)
    sort!(nodes_list)
    n_nodes = length(nodes_list)
    nodes = zeros(n_nodes, nx)
    for (i, pt) in enumerate(nodes_list)
        nodes[i, :] = pt
    end

    mi_list = sort(collect(index_set))
    n_basis = length(mi_list)
    mi_final = zeros(Int, n_basis, nx)
    for (i, a) in enumerate(mi_list)
        mi_final[i, :] = a
    end

    return nodes, mi_final
end

"""
    _smolyak_combination_coefficients(levels::Vector{Vector{Int}}) -> Vector{Int}

Smolyak combination coefficients for an admissible level set, using the general
Gerstner-Griebel rule that holds for ANY downward-closed set (isotropic, anisotropic, or
adaptively grown):

```math
c_l = \\sum_{z \\in \\{0,1\\}^d,\\; l + z \\in A} (-1)^{|z|_1}
```

For the isotropic set `|l|_1 ≤ μ` this reduces to the textbook closed form
`c_l = (-1)^{μ - |l|_1} \\binom{d-1}{μ - |l|_1}`. The coefficients always sum to 1.
"""
function _smolyak_combination_coefficients(levels::Vector{Vector{Int}})
    isempty(levels) && return Int[]
    d = length(first(levels))
    S = Set(levels)
    coeffs = zeros(Int, length(levels))
    z = zeros(Int, d)
    for (i, l) in enumerate(levels)
        c = 0
        for m in 0:(2^d - 1)
            s = 0
            for k in 1:d
                z[k] = (m >> (k - 1)) & 1
                s += z[k]
            end
            (l .+ z) in S && (c += iseven(s) ? 1 : -1)
        end
        coeffs[i] = c
    end
    return coeffs
end

"""
    _smolyak_forward_neighbours(levels::Vector{Vector{Int}}) -> Vector{Vector{Int}}

Admissible forward neighbours of a downward-closed level set: the candidates `l + e_k` that
are not yet in the set but whose every backward neighbour is. Adding any one of them keeps
the set downward-closed, which is what makes the adaptive refinement a valid Smolyak
construction (Gerstner & Griebel 2003).
"""
function _smolyak_forward_neighbours(levels::Vector{Vector{Int}})
    isempty(levels) && return Vector{Vector{Int}}()
    d = length(first(levels))
    S = Set(levels)
    cands = Vector{Vector{Int}}()
    for l in levels, k in 1:d
        c = copy(l)
        c[k] += 1
        c in S && continue
        c in cands && continue
        admissible = true
        for j in 1:d
            c[j] == 0 && continue
            b = copy(c)
            b[j] -= 1
            if !(b in S)
                admissible = false
                break
            end
        end
        admissible && push!(cands, c)
    end
    return cands
end

"""
    _smolyak_grid(nx::Int, mu) -> (nodes, multi_indices)

Smolyak sparse grid at approximation level `mu`, which may be a scalar (isotropic) or an
`nx`-vector of per-dimension levels (anisotropic).

Uses nested Chebyshev extrema (Clenshaw-Curtis) points. The isotropic selection rule is
`|alpha|_1 <= mu + nx` for multi-indices `alpha`; see `_smolyak_admissible_levels`
for the anisotropic generalization.

Returns:
- `nodes`: n_nodes x nx grid points in [-1,1]
- `multi_indices`: n_basis x nx polynomial multi-indices
"""
function _smolyak_grid(nx::Int, mu)
    return _smolyak_grid_from_levels(_smolyak_admissible_levels(_smolyak_level_vector(nx, mu)))
end

# =============================================================================
# Shared DSGE Structure & TapeKernel Evaluation Helpers (#1059, #1061, #1062)
# =============================================================================

"""
    _equation_has_lead(spec::_CompiledSpec) -> Vector{Bool}

Determine for each equation `i in 1:n_endog` whether it depends on next-period
variables `y_{t+1}` (using compiled sparsity when available, else timing metadata).
"""
function _equation_has_lead(spec::_CompiledSpec)
    n_eq = spec.n_endog
    if _can_use_compiled_kernel(spec)
        S_lead = (spec.compiled::CompiledEconomy).sparsity.S_lead
        return Bool[any(@view S_lead[i, :]) for i in 1:n_eq]
    end
    hl = Bool[(spec.equations[i].timing.max_lead > 0 || spec.equations[i].timing.has_expectation)
              for i in 1:n_eq]
    if !any(hl) && spec.n_expect > 0
        fill!(hl, true)
    end
    return hl
end

"""
    _partition_state_indices(spec, ld, state_idx) -> NamedTuple

Partition state variables into **endogenous predetermined states** (e.g., capital
`k_{t-1}`) and **purely exogenous Markov states** (e.g., AR(1)/VAR(1) shock states
`a_t` whose laws of motion contain no leads and no control variables).

Returns `(endo_pos, exog_pos, endo_idx, exog_idx, exog_eq_idx)` where `endo_pos`
and `exog_pos` index `1:length(state_idx)`, `endo_idx`/`exog_idx` index `1:n_endog`,
and `exog_eq_idx` lists the corresponding exogenous law-of-motion equations.
"""
function _partition_state_indices(spec::_CompiledSpec{T}, ld::LinearDSGE{T},
                                  state_idx::Vector{Int}) where {T<:AbstractFloat}
    n = spec.n_endog
    nx = length(state_idx)
    tol = eps(T) * T(100)
    state_set = Set{Int}(state_idx)
    has_lead = _equation_has_lead(spec)

    # Candidate exogenous equations: no leads, and all active Gamma0/Gamma1 vars are in state_set
    cand_eqs = Int[]
    eq_vars = Dict{Int,Vector{Int}}()
    for r in 1:n
        has_lead[r] && continue
        only_states = true
        has_g0_state = false
        vlist = Int[]
        for j in 1:n
            g0 = abs(ld.Gamma0[r, j]) > tol
            g1 = abs(ld.Gamma1[r, j]) > tol
            if g0 || g1
                if !(j in state_set)
                    only_states = false
                    break
                end
                push!(vlist, j)
                g0 && (has_g0_state = true)
            end
        end
        if only_states && has_g0_state && !isempty(vlist)
            push!(cand_eqs, r)
            eq_vars[r] = vlist
        end
    end

    # Iteratively prune equations that reference any variable not defined by Gamma0 in active_eqs
    active_eqs = copy(cand_eqs)
    changed = true
    while changed && !isempty(active_eqs)
        changed = false
        def_vars = Set{Int}()
        for r in active_eqs
            for j in eq_vars[r]
                abs(ld.Gamma0[r, j]) > tol && push!(def_vars, j)
            end
        end
        kept = Int[]
        for r in active_eqs
            if all(v -> v in def_vars, eq_vars[r])
                push!(kept, r)
            else
                changed = true
            end
        end
        active_eqs = kept
    end

    # Connected components over surviving equations/variables; keep only square nonsingular blocks
    exog_var_set = Set{Int}()
    exog_eq_set = Set{Int}()
    if !isempty(active_eqs)
        var_to_eqs = Dict{Int,Vector{Int}}()
        for r in active_eqs, v in eq_vars[r]
            push!(get!(var_to_eqs, v, Int[]), r)
        end
        visited_eq = Set{Int}()
        for r0 in active_eqs
            r0 in visited_eq && continue
            comp_eqs = Int[]
            comp_vars = Set{Int}()
            queue = Int[r0]
            push!(visited_eq, r0)
            while !isempty(queue)
                r = popfirst!(queue)
                push!(comp_eqs, r)
                for v in eq_vars[r]
                    if !(v in comp_vars)
                        push!(comp_vars, v)
                        for r2 in get(var_to_eqs, v, Int[])
                            if !(r2 in visited_eq)
                                push!(visited_eq, r2)
                                push!(queue, r2)
                            end
                        end
                    end
                end
            end
            cv = sort!(collect(comp_vars))
            sort!(comp_eqs)
            if length(comp_eqs) == length(cv)
                G0_sub = ld.Gamma0[comp_eqs, cv]
                # Full-rank check via QR diagonal
                F_sub = qr(G0_sub, ColumnNorm())
                R_sub = F_sub.R
                dmin = minimum(abs(R_sub[i, i]) for i in 1:length(cv))
                dmax = maximum(abs(R_sub[i, i]) for i in 1:length(cv))
                if dmax > tol && dmin > tol * dmax
                    for v in cv
                        push!(exog_var_set, v)
                    end
                    for r in comp_eqs
                        push!(exog_eq_set, r)
                    end
                end
            end
        end
    end

    endo_pos = Int[]
    exog_pos = Int[]
    endo_idx = Int[]
    exog_idx = Int[]
    for ii in 1:nx
        si = state_idx[ii]
        if si in exog_var_set
            push!(exog_pos, ii)
            push!(exog_idx, si)
        else
            push!(endo_pos, ii)
            push!(endo_idx, si)
        end
    end
    exog_eq_idx = sort!(collect(exog_eq_set))
    return (endo_pos=endo_pos, exog_pos=exog_pos, endo_idx=endo_idx,
            exog_idx=exog_idx, exog_eq_idx=exog_eq_idx)
end

"""Read-only `TapeKernel` + sparse-coloring context shared across threads in global solvers."""
struct _DSGEKernelCtx{T<:AbstractFloat}
    use_kernel::Bool
    kernel::Union{Nothing,AbstractResidualKernel}
    θ_full::Vector{T}
    L_ε::Union{Nothing,Matrix{T}}
    is_identity_L::Bool
    has_lead::Vector{Bool}
    any_lead::Bool
    n_regs::Int
    S_cur::Matrix{Bool}
    colors_cur::Vector{Int}
    n_colors_cur::Int
    S_lead::Matrix{Bool}
    colors_cl::Vector{Int}
    n_colors_cl::Int
end

function _build_dsge_kernel_ctx(spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    n = spec.n_endog
    n_eps = spec.n_exog
    has_lead = _equation_has_lead(spec)
    any_lead = any(has_lead)
    L_raw = spec.shock_L
    L_ε = L_raw === nothing ? nothing : Matrix{T}(L_raw)
    is_id_L = (L_ε === nothing) || (n_eps == 0) || (L_ε == Matrix{T}(I, n_eps, n_eps))

    if _can_use_compiled_kernel(spec)
        ce = spec.compiled::CompiledEconomy
        θ_full = _spec_theta_full(spec, ce)
        sp = ce.sparsity
        S_cur = Matrix{Bool}(sp.S_cur)
        S_lead = Matrix{Bool}(sp.S_lead)
        colors_cur, n_colors_cur = _greedy_column_coloring(S_cur)
        colors_cl, n_colors_cl = any_lead ? _greedy_column_coloring(hcat(S_cur, S_lead)) :
                                            (Int[], 0)
        n_regs = ce.kernel isa TapeKernel ? ce.kernel.n_regs : 0
        return _DSGEKernelCtx{T}(true, ce.kernel, θ_full, L_ε, is_id_L,
                                 has_lead, any_lead, n_regs,
                                 S_cur, colors_cur, n_colors_cur,
                                 S_lead, colors_cl, n_colors_cl)
    end
    empty_S = Matrix{Bool}(undef, 0, 0)
    return _DSGEKernelCtx{T}(false, nothing, T[], L_ε, is_id_L,
                             has_lead, any_lead, 0,
                             empty_S, Int[], 0, empty_S, Int[], 0)
end

@inline function _eval_residual_ctx!(F::AbstractVector{T}, ctx::_DSGEKernelCtx{T},
                                     spec::_CompiledSpec{T},
                                     y_t::AbstractVector{T}, y_lag::AbstractVector{T},
                                     y_lead::AbstractVector{T}, ε::AbstractVector{T},
                                     regs::AbstractVector{T}) where {T<:AbstractFloat}
    if ctx.use_kernel
        ε_eff = (ctx.is_identity_L || isempty(ε)) ? ε : (ctx.L_ε * ε)
        try
            k = ctx.kernel
            if k isa TapeKernel
                residual!(F, k, y_t, y_lag, y_lead, ε_eff, ctx.θ_full; regs=regs)
            else
                residual!(F, k, y_t, y_lag, y_lead, ε_eff, ctx.θ_full)
            end
            return true
        catch e
            if e isa DomainError || e isa InexactError
                fill!(F, T(1e10))
                return false
            end
            rethrow(e)
        end
    else
        θ = spec.param_values
        ok = true
        @inbounds for i in 1:spec.n_endog
            try
                F[i] = _eval_spec_residual(spec, i, y_t, y_lag, y_lead, ε, θ)
            catch e
                if e isa DomainError || e isa InexactError
                    F[i] = T(1e10)
                    ok = false
                else
                    rethrow(e)
                end
            end
        end
        return ok
    end
end

"""
    _eval_jac_cur_lead_ctx!(J_cur, J_lead, ctx, spec, y_t, y_lag, y_lead, ε; want_lead=true)

Compute `J_cur = ∂F/∂y_t` (and `J_lead = ∂F/∂y_{t+1}` when `want_lead && ctx.any_lead`)
using sparse-colored ForwardDiff directly on `ctx.kernel`, falling back gracefully
to local finite differences on non-kernel specs or domain errors.
"""
function _eval_jac_cur_lead_ctx!(J_cur::Matrix{T},
                                 J_lead::Union{Nothing,Matrix{T}},
                                 ctx::_DSGEKernelCtx{T},
                                 spec::_CompiledSpec{T},
                                 y_t::AbstractVector{T},
                                 y_lag::AbstractVector{T},
                                 y_lead::AbstractVector{T},
                                 ε::AbstractVector{T};
                                 want_lead::Bool=true) where {T<:AbstractFloat}
    n = spec.n_endog
    fill!(J_cur, zero(T))
    J_lead !== nothing && fill!(J_lead, zero(T))
    do_lead = want_lead && ctx.any_lead && J_lead !== nothing

    if ctx.use_kernel
        k = ctx.kernel
        θ_full = ctx.θ_full
        ε_eff = (ctx.is_identity_L || isempty(ε)) ? ε : (ctx.L_ε * ε)
        try
            if do_lead
                nc = ctx.n_colors_cl
                nc == 0 && return true
                c_cur = @view ctx.colors_cl[1:n]
                c_lead = @view ctx.colors_cl[(n + 1):(2n)]
                J_comp = ForwardDiff.jacobian(zeros(T, nc)) do t
                    D = eltype(t)
                    yc = Vector{D}(undef, n)
                    yf = Vector{D}(undef, n)
                    @inbounds for j in 1:n
                        cc = c_cur[j];  yc[j] = cc == 0 ? D(y_t[j]) : y_t[j] + t[cc]
                        cf = c_lead[j]; yf[j] = cf == 0 ? D(y_lead[j]) : y_lead[j] + t[cf]
                    end
                    residual(k, yc, y_lag, yf, ε_eff, θ_full)
                end
                if all(isfinite, J_comp)
                    S_cur = ctx.S_cur
                    S_lead = ctx.S_lead
                    @inbounds for j in 1:n
                        cc = c_cur[j]
                        if cc > 0
                            for i in 1:n
                                S_cur[i, j] && (J_cur[i, j] = T(J_comp[i, cc]))
                            end
                        end
                        cf = c_lead[j]
                        if cf > 0
                            for i in 1:n
                                S_lead[i, j] && (J_lead[i, j] = T(J_comp[i, cf]))
                            end
                        end
                    end
                    return true
                end
            else
                nc = ctx.n_colors_cur
                nc == 0 && return true
                colors = ctx.colors_cur
                J_comp = ForwardDiff.jacobian(zeros(T, nc)) do t
                    D = eltype(t)
                    yc = Vector{D}(undef, n)
                    @inbounds for j in 1:n
                        cc = colors[j]; yc[j] = cc == 0 ? D(y_t[j]) : y_t[j] + t[cc]
                    end
                    residual(k, yc, y_lag, y_lead, ε_eff, θ_full)
                end
                if all(isfinite, J_comp)
                    S_cur = ctx.S_cur
                    @inbounds for j in 1:n
                        cc = colors[j]
                        if cc > 0
                            for i in 1:n
                                S_cur[i, j] && (J_cur[i, j] = T(J_comp[i, cc]))
                            end
                        end
                    end
                    return true
                end
            end
        catch e
            (e isa DomainError || e isa InexactError || e isa MethodError || e isa TypeError) || rethrow(e)
        end
    end

    # Local FD fallback (still O(n) local, never O(n_vars * n_basis * N))
    h = max(T(1e-7), sqrt(eps(T)))
    regs = Vector{T}(undef, ctx.n_regs)
    F0 = Vector{T}(undef, n)
    Fp = Vector{T}(undef, n)
    _eval_residual_ctx!(F0, ctx, spec, y_t, y_lag, y_lead, ε, regs)
    y_work = Vector{T}(y_t)
    @inbounds for j in 1:n
        yj = y_work[j]
        hj = h * max(one(T), abs(yj))
        y_work[j] = yj + hj
        _eval_residual_ctx!(Fp, ctx, spec, y_work, y_lag, y_lead, ε, regs)
        for i in 1:n
            J_cur[i, j] = (Fp[i] - F0[i]) / hj
        end
        y_work[j] = yj
    end
    if do_lead
        yf_work = Vector{T}(y_lead)
        @inbounds for j in 1:n
            yj = yf_work[j]
            hj = h * max(one(T), abs(yj))
            yf_work[j] = yj + hj
            _eval_residual_ctx!(Fp, ctx, spec, y_t, y_lag, yf_work, ε, regs)
            for i in 1:n
                ctx.has_lead[i] && (J_lead[i, j] = (Fp[i] - F0[i]) / hj)
            end
            yf_work[j] = yj
        end
    end
    return true
end

# =============================================================================
# State Bounds Computation
# =============================================================================

"""
    _compute_state_bounds(spec, linear, state_idx, scale; result_1st=nothing) -> Matrix

Compute ergodic state bounds: SS_i +/- scale * sigma_i using first-order solution.
Pass precomputed `result_1st = _gensys_qz(spec, linear)` to avoid duplicate QZ solves (#1059).
Returns nx x 2 matrix with [lower upper] per state.
"""
function _compute_state_bounds(spec::_CompiledSpec{T}, linear::LinearDSGE{T},
                                state_idx::Vector{Int}, scale::Real;
                                result_1st=nothing) where {T}
    nx = length(state_idx)
    result = result_1st === nothing ? _gensys_qz(spec, linear) : result_1st
    G1 = result.G
    impact = result.impact

    # Unconditional variance via Lyapunov equation. A unit-root/explosive first-order solution
    # has no finite unconditional covariance (solve_lyapunov throws); fall back to zero variance
    # so the min_half floor below still supplies finite, usable state bounds (#220).
    Var_y = try
        solve_lyapunov(G1, impact)
    catch
        @warn "State-bounds Lyapunov solve failed (non-stationary first-order solution); " *
              "falling back to the minimum-width floor for state bounds."
        zeros(T, size(G1, 1), size(G1, 1))
    end

    ss = spec.steady_state
    bounds = zeros(T, nx, 2)
    for (i, si) in enumerate(state_idx)
        sigma_i = sqrt(max(Var_y[si, si], zero(T)))
        half_width = T(scale) * sigma_i
        # Minimum bound width: 10% of |SS| or 0.1 (whichever is larger)
        # This prevents degenerate zero-width bounds when the linearized
        # variance is near zero (e.g., poorly conditioned level models)
        min_half = max(T(0.1) * abs(ss[si]), T(0.1))
        half_width = max(half_width, min_half)
        bounds[i, 1] = ss[si] - half_width
        bounds[i, 2] = ss[si] + half_width
    end

    return bounds
end

# =============================================================================
# Nonlinear Period-(t+1) Shock Lead Resolution (Shared by Collocation & PFI)
# =============================================================================

"""
    _pfi_euler_step_status(y_guess, y_lag, y_lead, spec; ε, newton_tol, newton_max, ctx) -> (y, converged)

Solve `F(y_t, y_lag, y_lead, ε, θ) = 0` for `y_t` at one point via damped Newton
using `TapeKernel` + exact ForwardDiff Jacobian + `lu!` (with column-pivoted QR
fallback) and backtracking line search (#1059).
"""
function _pfi_euler_step_status(y_guess::AbstractVector{T}, y_lag::AbstractVector{T},
                                y_lead::AbstractVector{T}, spec::_CompiledSpec{T};
                                ε::AbstractVector{T}=zeros(T, spec.n_exog),
                                newton_tol::Real=1e-10, newton_max::Int=50,
                                ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx
    ε_use = Vector{T}(ε)

    y = Vector{T}(y_guess)
    R = Vector{T}(undef, n_eq)
    R_trial = Vector{T}(undef, n_eq)
    y_trial = Vector{T}(undef, n_eq)
    J = Matrix{T}(undef, n_eq, n_eq)
    regs = Vector{T}(undef, ctx_use.n_regs)

    ok_r = _eval_residual_ctx!(R, ctx_use, spec, y, y_lag, y_lead, ε_use, regs)
    (!ok_r || !all(isfinite, R)) && return (y, false)
    max_r = maximum(abs, R)
    max_r < newton_tol && return (y, true)
    curr_norm = norm(R)

    for _ in 1:newton_max
        _eval_jac_cur_lead_ctx!(J, nothing, ctx_use, spec, y, y_lag, y_lead, ε_use; want_lead=false)
        all(isfinite, J) || return (y, false)

        delta = if n_eq == 1
            abs(J[1, 1]) > eps(T) || return (y, false)
            T[-R[1] / J[1, 1]]
        else
            F_lu = lu(J; check=false)
            if issuccess(F_lu)
                -(F_lu \ R)
            else
                -(qr(J, ColumnNorm()) \ R)
            end
        end
        all(isfinite, delta) || return (y, false)

        # Backtracking line search
        alpha = one(T)
        accepted = false
        for _ls in 1:10
            @inbounds for i in 1:n_eq
                y_trial[i] = y[i] + alpha * delta[i]
            end
            ok_t = _eval_residual_ctx!(R_trial, ctx_use, spec, y_trial, y_lag, y_lead, ε_use, regs)
            if ok_t && all(isfinite, R_trial)
                t_norm = norm(R_trial)
                if isfinite(t_norm) && t_norm < curr_norm
                    copyto!(y, y_trial)
                    copyto!(R, R_trial)
                    curr_norm = t_norm
                    accepted = true
                    break
                end
            end
            alpha *= T(0.5)
        end
        accepted || return (y, false)

        if maximum(abs, R) < newton_tol
            return (y, true)
        end
    end

    return (y, maximum(abs, R) < newton_tol)
end

"""
    _pfi_euler_step(y_guess, y_lag, E_y_lead, spec; ε) -> Vector{T}

Solve the Euler equation at one grid point via safeguarded AD Newton iteration.

Given lagged state `y_lag` (levels) and next-period variables `E_y_lead` (levels),
find `y_t` (levels) such that `F(y_t, y_lag, E_y_lead, ε, θ) = 0`.
"""
function _pfi_euler_step(y_guess::Vector{T}, y_lag::Vector{T},
                          E_y_lead::Vector{T}, spec::_CompiledSpec{T};
                          ε::AbstractVector{T}=zeros(T, spec.n_exog),
                          newton_tol::Real=1e-10, newton_max::Int=50,
                          ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing) where {T}
    y, _ = _pfi_euler_step_status(y_guess, y_lag, E_y_lead, spec;
                                  ε=ε, newton_tol=newton_tol, newton_max=newton_max,
                                  ctx=ctx)
    return y
end

"""
    _pfi_nonlinear_leads(y_t, coeffs, state_idx, spec, quad_nodes, quad_weights,
                         state_bounds, multi_indices, ss, impact, ctx, max_deg) -> Matrix{T}

For `next_state=:nonlinear`, solve the period-(t+1) equilibrium residual
`F(y_{t+1}^{(q)}, y_lag=y_t, y_{t+2}^{(q)}, ε_q, θ) = 0` at each active quadrature
node `q`, warm-started at `y_lead0 + impact * ε_q` (zero Newton iterations when the
linear guess already clears the residual, falling back to the linear impact
perturbation if the nonlinear shock solve fails to converge; #1061).
"""
function _pfi_nonlinear_leads(y_t::AbstractVector{T},
                              coeffs::Matrix{T},
                              state_idx::Vector{Int},
                              spec::_CompiledSpec{T},
                              quad_nodes::Matrix{T},
                              quad_weights::Vector{T},
                              state_bounds::Matrix{T},
                              multi_indices::Matrix{Int},
                              ss::Vector{T},
                              impact::Matrix{T},
                              ctx::_DSGEKernelCtx{T},
                              max_deg::Int) where {T<:AbstractFloat}
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)
    n_basis = size(multi_indices, 1)
    n_quad = length(quad_weights)

    b_buf = Vector{T}(undef, n_basis)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)
    x_t = Vector{T}(undef, nx)
    @inbounds for d in 1:nx
        x_t[d] = clamp(y_t[state_idx[d]], state_bounds[d, 1], state_bounds[d, 2])
    end

    y_lead0 = Vector{T}(undef, n_eq)
    _proj_eval!(y_lead0, b_buf, t_buf, z_buf, coeffs, multi_indices,
                state_bounds, ss, x_t, max_deg)

    Y_leads = Matrix{T}(undef, n_eq, n_quad)
    y_guess = Vector{T}(undef, n_eq)
    x_next2 = Vector{T}(undef, nx)
    y_lead2 = Vector{T}(undef, n_eq)

    for q in 1:n_quad
        iszero(quad_weights[q]) && continue
        @inbounds for v in 1:n_eq
            val = y_lead0[v]
            for k in 1:n_eps
                val += impact[v, k] * quad_nodes[q, k]
            end
            y_guess[v] = val
        end
        @inbounds for d in 1:nx
            x_next2[d] = clamp(y_guess[state_idx[d]], state_bounds[d, 1], state_bounds[d, 2])
        end
        _proj_eval!(y_lead2, b_buf, t_buf, z_buf, coeffs, multi_indices,
                    state_bounds, ss, x_next2, max_deg)
        ε_q = n_eps == 0 ? T[] : Vector{T}(@view quad_nodes[q, :])
        y_sh, ok = _pfi_euler_step_status(y_guess, y_t, y_lead2, spec;
                                          ε=ε_q, newton_tol=1e-9, newton_max=25, ctx=ctx)
        if ok && all(isfinite, y_sh)
            Y_leads[:, q] .= y_sh
        else
            Y_leads[:, q] .= y_guess
        end
    end
    return Y_leads
end

# =============================================================================
# Collocation Residual (#1061: integrate residuals, uncorrupted x_t + impact*ε_q)
# =============================================================================

"""
    _collocation_residual(coeffs_vec, args...; ctx=nothing, threaded=false) -> Vector{T}

Compute residual vector `R(c)` for the collocation system.
At each node `j`, evaluates the zero-shock lagged-state policy `y_t = g(x_{t-1})`,
forms the uncorrupted next-period state `x_t = clamp(y_t[state_idx], lo, hi)`,
evaluates `y_{t+1}^{(0)} = g(x_t)` ONCE, adds period-(t+1) shock response
`y_{t+1}^{(q)} = y_{t+1}^{(0)} + impact * ε_q`, and integrates equilibrium
**residuals** `Σ_q w_q F(y_t, y_lag, y_{t+1}^{(q)}, 0, θ)` (preserving Jensen's
inequality and skipping non-lead equations across quadrature nodes; #1061).
"""
function _collocation_residual(coeffs_vec::AbstractVector{T},
                                n_vars::Int, n_basis::Int,
                                basis_matrix::Matrix{T},
                                nodes_phys::Matrix{T},
                                state_idx::Vector{Int},
                                control_idx::Vector{Int},
                                spec::_CompiledSpec{T},
                                quad_nodes::Matrix{T},
                                quad_weights::Vector{T},
                                state_bounds::Matrix{T},
                                multi_indices::Matrix{Int},
                                steady_state::Vector{T},
                                impact::Matrix{T};
                                ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                                threaded::Bool=false,
                                next_state::Symbol=:linear) where {T}

    coeffs = reshape(coeffs_vec, n_vars, n_basis)
    n_nodes = size(basis_matrix, 1)
    n_eq = spec.n_endog
    n_quad = length(quad_weights)
    n_eps = spec.n_exog
    nx = length(state_idx)
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx

    # Precompute current nodal policy Y_t = basis_matrix * coeffs' + ss' (single BLAS GEMM)
    Y_t = Matrix{T}(undef, n_nodes, n_vars)
    mul!(Y_t, basis_matrix, transpose(coeffs))
    @inbounds for v in 1:n_vars
        ss_v = steady_state[v]
        for j in 1:n_nodes
            Y_t[j, v] += ss_v
        end
    end

    R = Vector{T}(undef, n_eq * n_nodes)
    ε_zero = zeros(T, n_eps)
    has_lead = ctx_use.has_lead
    any_lead = ctx_use.any_lead
    use_kernel = ctx_use.use_kernel
    n_regs = ctx_use.n_regs

    let coeffs = coeffs, Y_t = Y_t, R = R, ε_zero = ε_zero, has_lead = has_lead,
        any_lead = any_lead, use_kernel = use_kernel, n_regs = n_regs,
        ctx_use = ctx_use, max_deg = max_deg
        _parallel_for(n_nodes; threaded=(threaded && n_nodes >= 16), greedy=true) do j
            y_t = Vector{T}(undef, n_eq)
            @inbounds for v in 1:n_vars
                y_t[v] = Y_t[j, v]
            end
            y_lag = copy(steady_state)
            @inbounds for ii in 1:nx
                y_lag[state_idx[ii]] = nodes_phys[j, ii]
            end

            F_buf = Vector{T}(undef, n_eq)
            regs = Vector{T}(undef, n_regs)
            offset = (j - 1) * n_eq

            if !any_lead
                _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_t, ε_zero, regs)
                @inbounds for i in 1:n_eq
                    v = F_buf[i]
                    R[offset + i] = isfinite(v) ? v : T(1e10)
                end
            else
                # Evaluate g at UNCORRUPTED x_t = clamp(y_t[state_idx], lo, hi) ONCE (#1061)
                z_next = Vector{T}(undef, nx)
                @inbounds for d in 1:nx
                    lo = state_bounds[d, 1]
                    hi = state_bounds[d, 2]
                    xc = clamp(y_t[state_idx[d]], lo, hi)
                    span = hi - lo
                    z_next[d] = span > zero(T) ? clamp(T(2) * (xc - lo) / span - one(T), T(-1), T(1)) : zero(T)
                end
                b_next = Vector{T}(undef, n_basis)
                t_buf = Matrix{T}(undef, max_deg + 1, nx)
                _chebyshev_basis_point!(b_next, t_buf, z_next, multi_indices, max_deg)

                y_lead0 = Vector{T}(undef, n_eq)
                mul!(y_lead0, coeffs, b_next)
                @inbounds for v in 1:n_eq
                    y_lead0[v] += steady_state[v]
                end

                R_j = zeros(T, n_eq)
                y_lead_q = Vector{T}(undef, n_eq)
                static_done = false
                θ = spec.param_values

                if next_state === :policy
                    _eval_residual_ctx!(R_j, ctx_use, spec, y_t, y_lag, y_lead0, ε_zero, regs)
                else
                    Y_leads_nl = (next_state === :nonlinear && n_eps > 0) ?
                                 _pfi_nonlinear_leads(y_t, coeffs, state_idx, spec,
                                                      quad_nodes, quad_weights, state_bounds,
                                                      multi_indices, steady_state, impact,
                                                      ctx_use, max_deg) : nothing
                    for q in 1:n_quad
                        wq = quad_weights[q]
                        iszero(wq) && continue
                        if Y_leads_nl !== nothing
                            @inbounds for v in 1:n_eq
                                y_lead_q[v] = Y_leads_nl[v, q]
                            end
                        else
                            @inbounds for v in 1:n_eq
                                val = y_lead0[v]
                                for k in 1:n_eps
                                    val += impact[v, k] * quad_nodes[q, k]
                                end
                                y_lead_q[v] = val
                            end
                        end
                        if use_kernel
                            _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_lead_q, ε_zero, regs)
                            @inbounds for i in 1:n_eq
                                if has_lead[i]
                                    R_j[i] += wq * F_buf[i]
                                elseif !static_done
                                    R_j[i] = F_buf[i]
                                end
                            end
                            static_done = true
                        else
                            @inbounds for i in 1:n_eq
                                if !has_lead[i]
                                    static_done && continue
                                    try
                                        R_j[i] = _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                                    catch e
                                        (e isa DomainError || e isa InexactError) || rethrow(e)
                                        R_j[i] = T(1e10)
                                    end
                                else
                                    try
                                        R_j[i] += wq * _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                                    catch e
                                        (e isa DomainError || e isa InexactError) || rethrow(e)
                                        R_j[i] += wq * T(1e10)
                                    end
                                end
                            end
                            static_done = true
                        end
                    end
                end

                @inbounds for i in 1:n_eq
                    v = R_j[i]
                    R[offset + i] = isfinite(v) ? v : T(1e10)
                end
            end
        end
    end

    return R
end

# =============================================================================
# Analytical Collocation Jacobian & Matrix-Free GMRES (#1062)
# =============================================================================

"""
    _collocation_jacobian_blocks(...) -> (J_cur_eff, J_lead, B_prime)

Compute per-node analytical Jacobian blocks via `TapeKernel` AD + Chebyshev chain rule
in `O(N)` node evaluations (instead of `O(n_vars * n_basis * N)` finite differences; #1062).

At each node `j`:
`∂R_j / ∂C_{v,k} = J_cur_eff[j][:, v] * B[j, k] + J_lead[j][:, v] * B_prime[j, k]`
where `J_cur_eff[j] = J_cur[j] + J_lead[j] * (C * ∂B'/∂x_t)`.
"""
function _collocation_jacobian_blocks(coeffs_vec::AbstractVector{T},
                                      n_vars::Int, n_basis::Int,
                                      basis_matrix::Matrix{T},
                                      nodes_phys::Matrix{T},
                                      state_idx::Vector{Int},
                                      spec::_CompiledSpec{T},
                                      quad_nodes::Matrix{T},
                                      quad_weights::Vector{T},
                                      state_bounds::Matrix{T},
                                      multi_indices::Matrix{Int},
                                      steady_state::Vector{T},
                                      impact::Matrix{T},
                                      ctx::_DSGEKernelCtx{T};
                                      threaded::Bool=true,
                                      next_state::Symbol=:linear) where {T<:AbstractFloat}
    coeffs = reshape(coeffs_vec, n_vars, n_basis)
    n_nodes = size(basis_matrix, 1)
    n_eq = spec.n_endog
    n_quad = length(quad_weights)
    n_eps = spec.n_exog
    nx = length(state_idx)
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)

    Y_t = Matrix{T}(undef, n_nodes, n_vars)
    mul!(Y_t, basis_matrix, transpose(coeffs))
    @inbounds for v in 1:n_vars
        ss_v = steady_state[v]
        for j in 1:n_nodes
            Y_t[j, v] += ss_v
        end
    end

    J_cur_eff = Vector{Matrix{T}}(undef, n_nodes)
    J_lead_blocks = Vector{Matrix{T}}(undef, n_nodes)
    B_prime = zeros(T, n_nodes, n_basis)
    ε_zero = zeros(T, n_eps)
    any_lead = ctx.any_lead

    let coeffs = coeffs, Y_t = Y_t, J_cur_eff = J_cur_eff, J_lead_blocks = J_lead_blocks,
        B_prime = B_prime, ε_zero = ε_zero, any_lead = any_lead, max_deg = max_deg, ctx = ctx
        _parallel_for(n_nodes; threaded=(threaded && n_nodes >= 8), greedy=true) do j
            y_t = Vector{T}(undef, n_eq)
            @inbounds for v in 1:n_vars
                y_t[v] = Y_t[j, v]
            end
            y_lag = copy(steady_state)
            @inbounds for ii in 1:nx
                y_lag[state_idx[ii]] = nodes_phys[j, ii]
            end

            Jc = zeros(T, n_eq, n_vars)
            Jl = zeros(T, n_eq, n_vars)

            if !any_lead
                _eval_jac_cur_lead_ctx!(Jc, nothing, ctx, spec, y_t, y_lag, y_t, ε_zero;
                                        want_lead=false)
                J_cur_eff[j] = Jc
                J_lead_blocks[j] = Jl
            else
                z_next = Vector{T}(undef, nx)
                scale_fac = Vector{T}(undef, nx)
                @inbounds for d in 1:nx
                    lo = state_bounds[d, 1]
                    hi = state_bounds[d, 2]
                    x_raw = y_t[state_idx[d]]
                    xc = clamp(x_raw, lo, hi)
                    span = hi - lo
                    if span > zero(T)
                        z_next[d] = clamp(T(2) * (xc - lo) / span - one(T), T(-1), T(1))
                        scale_fac[d] = (lo < x_raw < hi) ? (T(2) / span) : zero(T)
                    else
                        z_next[d] = zero(T)
                        scale_fac[d] = zero(T)
                    end
                end

                b_next = Vector{T}(undef, n_basis)
                db_dx = Matrix{T}(undef, n_basis, nx)
                t_buf = Matrix{T}(undef, max_deg + 1, nx)
                dt_buf = Matrix{T}(undef, max_deg + 1, nx)
                _chebyshev_basis_and_deriv_point!(b_next, db_dx, t_buf, dt_buf,
                                                  z_next, scale_fac, multi_indices, max_deg)
                @inbounds for k in 1:n_basis
                    B_prime[j, k] = b_next[k]
                end

                y_lead0 = Vector{T}(undef, n_eq)
                mul!(y_lead0, coeffs, b_next)
                @inbounds for v in 1:n_eq
                    y_lead0[v] += steady_state[v]
                end

                dy_lead_dx = coeffs * db_dx   # n_vars × nx

                Jc_q = Matrix{T}(undef, n_eq, n_vars)
                Jl_q = Matrix{T}(undef, n_eq, n_vars)
                y_lead_q = Vector{T}(undef, n_eq)
                if next_state === :policy
                    _eval_jac_cur_lead_ctx!(Jc, Jl, ctx, spec, y_t, y_lag, y_lead0, ε_zero;
                                            want_lead=true)
                else
                    Y_leads_nl = (next_state === :nonlinear && n_eps > 0) ?
                                 _pfi_nonlinear_leads(y_t, coeffs, state_idx, spec,
                                                      quad_nodes, quad_weights, state_bounds,
                                                      multi_indices, steady_state, impact,
                                                      ctx, max_deg) : nothing
                    for q in 1:n_quad
                        wq = quad_weights[q]
                        iszero(wq) && continue
                        if Y_leads_nl !== nothing
                            @inbounds for v in 1:n_eq
                                y_lead_q[v] = Y_leads_nl[v, q]
                            end
                        else
                            @inbounds for v in 1:n_eq
                                val = y_lead0[v]
                                for k in 1:n_eps
                                    val += impact[v, k] * quad_nodes[q, k]
                                end
                                y_lead_q[v] = val
                            end
                        end
                        _eval_jac_cur_lead_ctx!(Jc_q, Jl_q, ctx, spec, y_t, y_lag, y_lead_q, ε_zero;
                                                want_lead=true)
                        @inbounds for col in 1:n_vars, row in 1:n_eq
                            Jc[row, col] += wq * Jc_q[row, col]
                            Jl[row, col] += wq * Jl_q[row, col]
                        end
                    end
                end

                # Chain-rule term: J_cur_eff = J_cur + J_lead * (C * ∂B'/∂x_t)
                J_lead_dx = Jl * dy_lead_dx   # n_eq × nx
                @inbounds for d in 1:nx
                    si = state_idx[d]
                    for row in 1:n_eq
                        Jc[row, si] += J_lead_dx[row, d]
                    end
                end
                J_cur_eff[j] = Jc
                J_lead_blocks[j] = Jl
            end
        end
    end

    return J_cur_eff, J_lead_blocks, B_prime
end

"""Assemble dense collocation Jacobian `(n_eq * N) × (n_vars * n_basis)` from per-node blocks."""
function _assemble_collocation_jacobian(J_cur_eff::Vector{Matrix{T}},
                                        J_lead_blocks::Vector{Matrix{T}},
                                        basis_matrix::Matrix{T},
                                        B_prime::Matrix{T},
                                        any_lead::Bool) where {T<:AbstractFloat}
    n_nodes, n_basis = size(basis_matrix)
    n_eq, n_vars = size(J_cur_eff[1])
    J = Matrix{T}(undef, n_eq * n_nodes, n_vars * n_basis)
    @inbounds for j in 1:n_nodes
        Jc = J_cur_eff[j]
        Jl = J_lead_blocks[j]
        row0 = (j - 1) * n_eq
        if any_lead
            for k in 1:n_basis
                b_jk = basis_matrix[j, k]
                bp_jk = B_prime[j, k]
                col0 = (k - 1) * n_vars
                for v in 1:n_vars, i in 1:n_eq
                    J[row0 + i, col0 + v] = Jc[i, v] * b_jk + Jl[i, v] * bp_jk
                end
            end
        else
            for k in 1:n_basis
                b_jk = basis_matrix[j, k]
                col0 = (k - 1) * n_vars
                for v in 1:n_vars, i in 1:n_eq
                    J[row0 + i, col0 + v] = Jc[i, v] * b_jk
                end
            end
        end
    end
    return J
end

"""
    _gmres_solve!(x, apply_A!, b; apply_M_inv!=nothing, restart=40, max_restarts=5, rtol=1e-8)

Matrix-free restarted right-preconditioned GMRES(m) solver (Saad & Schultz 1986)
with re-orthogonalized Modified Gram–Schmidt for large collocation systems
(`n_residuals > 500`; #1062). Solves `A * x = b` in-place into `x`.
"""
function _gmres_solve!(x::Vector{T}, apply_A!, b::AbstractVector{T};
                       apply_M_inv! = nothing,
                       restart::Int=40,
                       max_restarts::Int=5,
                       rtol::Real=T(1e-8)) where {T<:AbstractFloat}
    n = length(b)
    fill!(x, zero(T))
    b_norm = norm(b)
    (b_norm == zero(T) || !isfinite(b_norm)) && return (x, true)

    tol_abs = T(rtol) * b_norm
    m = min(restart, n)
    V = Matrix{T}(undef, n, m + 1)
    H = zeros(T, m + 1, m)
    cs = Vector{T}(undef, m)
    sn = Vector{T}(undef, m)
    g = Vector{T}(undef, m + 1)
    r = Vector{T}(undef, n)
    w = Vector{T}(undef, n)
    z_tmp = Vector{T}(undef, n)
    y_comb = Vector{T}(undef, n)

    for _cycle in 1:max_restarts
        apply_A!(w, x)
        @inbounds for i in 1:n
            r[i] = b[i] - w[i]
        end
        beta = norm(r)
        (!isfinite(beta)) && return (x, false)
        beta <= tol_abs && return (x, true)

        fill!(H, zero(T))
        fill!(g, zero(T))
        g[1] = beta
        inv_beta = inv(beta)
        @inbounds for i in 1:n
            V[i, 1] = r[i] * inv_beta
        end

        k_done = 0
        converged = false
        for k in 1:m
            k_done = k
            vk = @view V[:, k]
            if apply_M_inv! !== nothing
                apply_M_inv!(z_tmp, vk)
                apply_A!(w, z_tmp)
            else
                apply_A!(w, vk)
            end

            # Modified Gram–Schmidt with one re-orthogonalization pass
            for _orth in 1:2
                @inbounds for j in 1:k
                    vj = @view V[:, j]
                    hij = dot(vj, w)
                    H[j, k] += hij
                    axpy!(-hij, vj, w)
                end
            end

            h_next = norm(w)
            H[k + 1, k] = h_next
            if h_next > eps(T) * b_norm
                inv_h = inv(h_next)
                @inbounds for i in 1:n
                    V[i, k + 1] = w[i] * inv_h
                end
            end

            # Apply previous Givens rotations to column k of H
            @inbounds for j in 1:(k - 1)
                tmp = cs[j] * H[j, k] + sn[j] * H[j + 1, k]
                H[j + 1, k] = -sn[j] * H[j, k] + cs[j] * H[j + 1, k]
                H[j, k] = tmp
            end

            # New Givens rotation eliminating H[k + 1, k]
            h1 = H[k, k]
            h2 = H[k + 1, k]
            denom = hypot(h1, h2)
            if denom > zero(T)
                c_k = h1 / denom
                s_k = h2 / denom
            else
                c_k = one(T)
                s_k = zero(T)
            end
            cs[k] = c_k
            sn[k] = s_k
            H[k, k] = c_k * h1 + s_k * h2
            H[k + 1, k] = zero(T)
            g_k = g[k]
            g[k] = c_k * g_k
            g[k + 1] = -s_k * g_k

            if abs(g[k + 1]) <= tol_abs || h_next <= eps(T) * b_norm
                converged = abs(g[k + 1]) <= tol_abs
                break
            end
        end

        # Back-substitute upper triangular H[1:k_done, 1:k_done] * y_h = g[1:k_done]
        y_h = Vector{T}(undef, k_done)
        ok_tri = true
        @inbounds for i in k_done:-1:1
            s = g[i]
            for j in (i + 1):k_done
                s -= H[i, j] * y_h[j]
            end
            diag_i = H[i, i]
            if abs(diag_i) <= eps(T) * max(b_norm, one(T))
                ok_tri = false
                break
            end
            y_h[i] = s / diag_i
        end
        ok_tri || return (x, false)

        mul!(y_comb, @view(V[:, 1:k_done]), y_h)
        if apply_M_inv! !== nothing
            apply_M_inv!(z_tmp, y_comb)
            axpy!(one(T), z_tmp, x)
        else
            axpy!(one(T), y_comb, x)
        end

        converged && return (x, true)
    end

    apply_A!(w, x)
    @inbounds for i in 1:n
        r[i] = b[i] - w[i]
    end
    return (x, isfinite(norm(r)) && norm(r) <= tol_abs * T(10))
end

# =============================================================================
# Collocation Solver
# =============================================================================

# Gauss-Newton / Newton-Krylov solve of the collocation system on a FIXED grid/basis.
# Uses analytical `TapeKernel` AD chain-rule Jacobians, column-pivoted QR for small/medium
# systems (`n_residuals <= 500`), right-preconditioned matrix-free GMRES for large systems
# (`n_residuals > 500`), and immediate Jacobian refresh / clean abort (never uphill steps)
# when line search finds no descent (#1062).
function _collocation_newton(coeffs_vec::Vector{T}, n_vars::Int, n_basis::Int,
                             basis_matrix::Matrix{T}, nodes_phys::Matrix{T},
                             state_idx::Vector{Int}, control_idx::Vector{Int},
                             spec::_CompiledSpec{T}, quad_nodes::Matrix{T},
                             quad_weights::Vector{T}, state_bounds::Matrix{T},
                             multi_indices::Matrix{Int}, ss::Vector{T},
                             impact_mat::Matrix{T};
                             tol::Real, max_iter::Int, threaded::Bool,
                             verbose::Bool,
                             ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                             F_basis=nothing,
                             next_state::Symbol=:linear) where {T}
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx
    n_nodes = size(basis_matrix, 1)
    n_eq = spec.n_endog
    n_residuals = n_eq * n_nodes
    n_unknowns = n_vars * n_basis
    use_gmres = (n_residuals > 500) && (n_residuals == n_unknowns)
    F_basis_use = (F_basis === nothing && n_nodes == n_basis) ? factorize(basis_matrix) : F_basis
    basis_t = Matrix{T}(transpose(basis_matrix))

    converged = false
    iter = 0
    residual_norm = T(Inf)

    # Cached Jacobian state (dense QR factorization or matrix-free GMRES blocks)
    J_qr = nothing
    gmres_state = nothing
    jac_stale = true
    jac_refresh_period = 5

    function _refresh_jacobian!(cv::Vector{T})
        J_cur_eff, J_lead_blocks, B_prime = _collocation_jacobian_blocks(
            cv, n_vars, n_basis, basis_matrix, nodes_phys, state_idx, spec,
            quad_nodes, quad_weights, state_bounds, multi_indices, ss,
            impact_mat, ctx_use; threaded=threaded, next_state=next_state)
        if use_gmres
            # Build block-diagonal local LU preconditioners for J_cur_eff[j]
            F_locs = Vector{Any}(undef, n_nodes)
            precond_ok = (F_basis_use !== nothing)
            if precond_ok
                for j in 1:n_nodes
                    F_j = lu(J_cur_eff[j]; check=false)
                    if issuccess(F_j)
                        F_locs[j] = F_j
                    else
                        F_locs[j] = qr(J_cur_eff[j], ColumnNorm())
                    end
                end
            end
            B_prime_t = Matrix{T}(transpose(B_prime))
            gmres_state = (J_cur_eff=J_cur_eff, J_lead_blocks=J_lead_blocks,
                           B_prime_t=B_prime_t, F_locs=F_locs, precond_ok=precond_ok)
        else
            J_dense = _assemble_collocation_jacobian(
                J_cur_eff, J_lead_blocks, basis_matrix, B_prime, ctx_use.any_lead)
            J_qr = qr(J_dense, ColumnNorm())
        end
        return nothing
    end

    function _compute_step(R_vec::Vector{T})
        if use_gmres
            st = gmres_state
            any_lead = ctx_use.any_lead
            Y_cur_buf = Matrix{T}(undef, n_vars, n_nodes)
            Y_next_buf = Matrix{T}(undef, n_vars, n_nodes)
            U_buf = Matrix{T}(undef, n_eq, n_nodes)
            Ut_buf = Matrix{T}(undef, n_nodes, n_eq)

            function apply_J!(out::Vector{T}, v::AbstractVector{T})
                dC = reshape(v, n_vars, n_basis)
                mul!(Y_cur_buf, dC, basis_t)
                if any_lead
                    mul!(Y_next_buf, dC, st.B_prime_t)
                end
                @inbounds for j in 1:n_nodes
                    r_range = ((j - 1) * n_eq + 1):(j * n_eq)
                    out_j = @view out[r_range]
                    mul!(out_j, st.J_cur_eff[j], @view(Y_cur_buf[:, j]))
                    if any_lead
                        mul!(out_j, st.J_lead_blocks[j], @view(Y_next_buf[:, j]), one(T), one(T))
                    end
                end
                return out
            end

            apply_M_inv! = if st.precond_ok
                v_loc = Vector{T}(undef, n_eq)
                (z::Vector{T}, v::AbstractVector{T}) -> begin
                    @inbounds for j in 1:n_nodes
                        r_range = ((j - 1) * n_eq + 1):(j * n_eq)
                        copyto!(v_loc, @view(v[r_range]))
                        U_buf[:, j] = st.F_locs[j] \ v_loc
                    end
                    transpose!(Ut_buf, U_buf)
                    dC_t = F_basis_use \ Ut_buf
                    dC_out = reshape(z, n_vars, n_basis)
                    transpose!(dC_out, dC_t)
                    return z
                end
            else
                nothing
            end

            delta = Vector{T}(undef, n_unknowns)
            neg_R = .-R_vec
            _gmres_solve!(delta, apply_J!, neg_R; apply_M_inv! = apply_M_inv!,
                          restart=min(50, n_unknowns), max_restarts=5, rtol=T(1e-8))
            return delta
        else
            return -(J_qr \ R_vec)
        end
    end

    function _line_search(cv::Vector{T}, delta::Vector{T}, curr_norm::T)
        if !all(isfinite, delta) || norm(delta) == zero(T)
            return zero(T), curr_norm, nothing
        end
        alpha = one(T)
        best_norm = curr_norm
        best_alpha = zero(T)
        best_R = nothing
        for step_idx in 1:12
            c_trial = cv .+ alpha .* delta
            R_trial = _collocation_residual(c_trial, n_vars, n_basis,
                                            basis_matrix, nodes_phys,
                                            state_idx, control_idx, spec,
                                            quad_nodes, quad_weights,
                                            state_bounds, multi_indices, ss, impact_mat;
                                            ctx=ctx_use, threaded=threaded, next_state=next_state)
            trial_norm = norm(R_trial)
            if isfinite(trial_norm) && trial_norm < best_norm
                best_norm = trial_norm
                best_alpha = alpha
                best_R = R_trial
                # Accept full Newton step immediately on strong descent (saves ~10 evals/iter)
                if step_idx == 1 && trial_norm < T(0.9) * curr_norm
                    break
                end
                # Sufficient Armijo decrease during backtracking
                if step_idx > 1 && trial_norm < (one(T) - T(1e-4) * alpha) * curr_norm
                    break
                end
            end
            alpha *= T(0.5)
        end
        return best_alpha, best_norm, best_R
    end

    R = _collocation_residual(coeffs_vec, n_vars, n_basis,
                              basis_matrix, nodes_phys,
                              state_idx, control_idx, spec,
                              quad_nodes, quad_weights,
                              state_bounds, multi_indices, ss, impact_mat;
                              ctx=ctx_use, threaded=threaded, next_state=next_state)

    for k in 1:max_iter
        iter = k
        residual_norm = norm(R)

        if verbose
            @info "Iteration $k: ||R|| = $(residual_norm)"
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug("Iteration $k: ||R|| = $(residual_norm)"), Logging.Debug)
        else
            @debug "Iteration $k: ||R|| = $(residual_norm)"
        end

        if isfinite(residual_norm) && residual_norm < tol
            converged = true
            break
        end

        jac_was_fresh = false
        if jac_stale || (k % jac_refresh_period == 0)
            _refresh_jacobian!(coeffs_vec)
            jac_stale = false
            jac_was_fresh = true
        end

        delta = _compute_step(R)
        best_alpha, best_norm, best_R = _line_search(coeffs_vec, delta, residual_norm)

        # On no descent with a stale chord Jacobian, refresh J immediately and retry;
        # NEVER take a blind uphill `+0.01 * delta` step — abort cleanly if fresh J also stalls (#1062).
        if best_alpha == zero(T) && !jac_was_fresh
            _refresh_jacobian!(coeffs_vec)
            jac_stale = false
            jac_was_fresh = true
            delta = _compute_step(R)
            best_alpha, best_norm, best_R = _line_search(coeffs_vec, delta, residual_norm)
        end

        if best_alpha > zero(T)
            prev_norm = residual_norm
            coeffs_vec .+= best_alpha .* delta
            R = best_R
            residual_norm = best_norm
            if isfinite(residual_norm) && residual_norm < tol
                converged = true
                break
            end
            if best_norm > T(0.9) * prev_norm || best_alpha < T(0.5)
                jac_stale = true
            end
        else
            # Fresh Jacobian failed to produce any descent step — abort cleanly (#1062)
            break
        end
    end

    if !converged && isfinite(residual_norm) && residual_norm < tol
        converged = true
    end

    return coeffs_vec, converged, iter, residual_norm
end

# Carry coefficients from a coarser Smolyak basis onto a refined one. The refined multi-index
# set is a SUPERSET of the old one (adding a block to a downward-closed level set only adds
# degrees), so padding with zeros represents exactly the same policy function — an exact warm
# start, not an approximation.
function _pad_coefficients(old_coeffs::Matrix{T}, old_mi::Matrix{Int},
                           new_mi::Matrix{Int}) where {T}
    n_vars = size(old_coeffs, 1)
    new_coeffs = zeros(T, n_vars, size(new_mi, 1))
    lookup = Dict{Vector{Int},Int}(new_mi[i, :] => i for i in 1:size(new_mi, 1))
    for k in 1:size(old_mi, 1)
        j = get(lookup, old_mi[k, :], 0)
        j > 0 && (new_coeffs[:, j] = @view old_coeffs[:, k])
    end
    return new_coeffs
end

"""
    collocation_solver(spec::_CompiledSpec{T}; kwargs...) -> ProjectionSolution{T}

Solve DSGE model via Chebyshev collocation (projection method).

# Keyword Arguments
- `degree::Int=5`: Chebyshev polynomial degree (tensor grid)
- `grid::Symbol=:auto`: `:tensor`, `:smolyak`, or `:auto`
- `smolyak_mu=3`: Smolyak exactness level. A scalar gives the isotropic rule `|l|₁ ≤ μ`;
  an `nx`-vector `(μ_1,…,μ_nx)` gives the **anisotropic** rule `Σ_k l_k/μ_k ≤ 1`
  (Gerstner & Griebel 2003), which spends resolution only on the states that need it.
- `quadrature::Symbol=:auto`: `:gauss_hermite`, `:monomial`, or `:auto`
- `n_quad::Int=5`: quadrature nodes per shock dimension
- `scale::Real=3.0`: state bounds = SS +/- scale * sigma
- `tol::Real=1e-8`: Newton convergence tolerance
- `max_iter::Int=100`: maximum Newton iterations
- `next_state::Symbol=:nonlinear`: period-(t+1) shock response convention
  (`:nonlinear` = nonlinear period-(t+1) solve at `y_lag = y_t, ε = ε_q`;
  `:linear` = `g(x_t) + impact * ε_q`; `:policy` = deterministic `g(x_t)`)
- `threaded::Bool=true`: enable multi-threaded Jacobian evaluation
- `verbose::Bool=false`: emit per-iteration `@info` progress when `true` (`@debug` otherwise)
- `initial_coeffs::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: warm-start coefficients (n_vars x n_basis)
- `adaptive::Bool=false`: enable dimension-adaptive Smolyak refinement (requires a Smolyak
  grid; `grid=:auto` selects one automatically when `adaptive=true`)
- `euler_tol::Real=1e-6`: target max Euler error for adaptive refinement
- `max_nodes::Int=1000`: node budget — refinement stops before exceeding it
- `max_refinements::Int=10`: maximum refinement rounds
- `n_euler_test::Int=200`: random test points used for the Euler-error target
- `rng=Random.default_rng()`: rng for the Euler-error test points

# Adaptive refinement
With `adaptive=true` the solver grows the Smolyak level set one block at a time. Each
admissible forward neighbour of the current set is scored by the maximum absolute Euler
residual at the **new** nodes it would introduce, and the highest-scoring block is added — so
basis functions are added only where the residual is large. Refinement stops when the max
Euler error falls below `euler_tol`, when the node budget would be exceeded, or after
`max_refinements` rounds. The achieved accuracy is reported in `sol.euler_error` and the
final level set in `sol.smolyak_levels`.
"""
function collocation_solver(spec::_CompiledSpec{T};
                            degree::Int=5,
                            grid::Symbol=:auto,
                            smolyak_mu::Union{Integer,AbstractVector{<:Integer}}=3,
                            quadrature::Symbol=:auto,
                            n_quad::Int=5,
                            scale::Real=3.0,
                            tol::Real=1e-8,
                            max_iter::Int=100,
                            next_state::Symbol=:nonlinear,
                            threaded::Bool=true,
                            verbose::Bool=false,
                            initial_coeffs::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                            adaptive::Bool=false,
                            euler_tol::Real=1e-6,
                            max_nodes::Int=1000,
                            max_refinements::Int=10,
                            n_euler_test::Int=200,
                            allow_indeterminate::Bool=false,
                            rng=Random.default_rng(),
                            seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    next_state in (:linear, :policy, :nonlinear) || throw(ArgumentError(
        "next_state must be :linear, :policy, or :nonlinear, got :$next_state"))
    rng = _resolve_repro_rng(rng, seed)

    n_eq = spec.n_endog
    n_eps = spec.n_exog
    ss = spec.steady_state

    # Step 1: Linearize to get state/control partition
    ld = linearize(spec)
    state_idx, control_idx = _state_control_indices(ld)
    nx = length(state_idx)

    nx > 0 || throw(ArgumentError("Model has no state variables — projection requires at least one"))

    # Auto-select grid type. Adaptive refinement grows a Smolyak level set, so :auto picks
    # :smolyak whenever adaptivity is requested regardless of nx.
    if grid == :auto
        grid = (adaptive || nx > 4) ? :smolyak : :tensor
    end

    grid in (:tensor, :smolyak) ||
        throw(ArgumentError("grid must be :tensor, :smolyak, or :auto"))
    adaptive && grid != :smolyak && throw(ArgumentError(
        "adaptive=true requires a Smolyak grid (refinement grows the Smolyak level set); " *
        "got grid=:$grid"))

    # Auto-select quadrature
    if quadrature == :auto
        quadrature = n_eps <= 2 ? :gauss_hermite : :monomial
    end

    if grid == :tensor && nx > 4
        @warn "Tensor grid with nx=$nx states is expensive. Consider grid=:smolyak."
    end

    # First-order QZ solve computed ONCE and shared with _compute_state_bounds (#1059)
    result_1st = _gensys_qz(spec, ld)
    if !allow_indeterminate && (result_1st.eu[1] != 1 || result_1st.eu[2] != 1)
        reason = result_1st.eu[1] == 0 ? "no stable equilibrium exists (eu=$(result_1st.eu))" :
                                         "equilibrium is indeterminate / non-unique (eu=$(result_1st.eu))"
        throw(DSGESolveError(
            "collocation_solver: first-order model is not determinate — $reason. " *
            "Check Blanchard–Kahn / Sims determinacy conditions (or pass allow_indeterminate=true to override)."))
    end
    if !all(isfinite, result_1st.G) || !all(isfinite, result_1st.impact)
        throw(DSGESolveError(
            "collocation_solver: first-order solution produced non-finite policy matrices (eu=$(result_1st.eu))."))
    end
    G1 = result_1st.G
    impact_mat = result_1st.impact
    ctx = _build_dsge_kernel_ctx(spec)

    # Step 2: Compute state bounds
    state_bounds = _compute_state_bounds(spec, ld, state_idx, scale; result_1st=result_1st)
    state_bounds_T = Matrix{T}(state_bounds)

    # Step 3: Smolyak level set (anisotropic when `smolyak_mu` is a vector)
    mu_vec = grid == :smolyak ? _smolyak_level_vector(nx, smolyak_mu) : Int[]
    levels = grid == :smolyak ? _smolyak_admissible_levels(mu_vec) : Vector{Vector{Int}}()

    # Step 4: Set up quadrature
    if n_eps == 0
        quad_nodes = zeros(T, 1, 0)
        quad_weights = T[one(T)]
    else
        Sigma_e = Matrix{T}(I, n_eps, n_eps)
        if quadrature == :gauss_hermite
            qn, qw = _gauss_hermite_scaled(n_quad, Sigma_e)
        elseif quadrature == :monomial
            qn, qw = _monomial_nodes_weights(n_eps)
        else
            throw(ArgumentError("quadrature must be :gauss_hermite, :monomial, or :auto"))
        end
        quad_nodes = Matrix{T}(qn)
        quad_weights = Vector{T}(qw)
    end

    n_vars = n_eq

    # Euler-error test points are drawn ONCE and reused across refinement rounds, so the
    # round-to-round accuracy comparison reflects the grid and not resampling noise.
    euler_qn, euler_qw = _euler_quadrature(T, quadrature, n_eps)
    test_points = adaptive ? _random_state_points(state_bounds_T, n_euler_test, rng) :
                             zeros(T, 0, nx)

    warm_coeffs = initial_coeffs === nothing ? nothing : Matrix{T}(initial_coeffs)
    warm_mi = nothing

    local nodes_unit, multi_indices, coeffs_final
    converged = false
    iter = 0
    residual_norm = T(Inf)
    euler_err = T(NaN)
    n_refine = 0
    hit_target = false

    for refine_round in 0:(adaptive ? max_refinements : 0)
        # Step 5: Build collocation grid for this round
        if grid == :tensor
            nodes_unit, multi_indices = _tensor_grid(nx, degree)
        else
            nodes_unit, multi_indices = _smolyak_grid_from_levels(levels)
        end

        n_nodes = size(nodes_unit, 1)
        n_basis = size(multi_indices, 1)
        nodes_phys_T = Matrix{T}(_scale_from_unit(nodes_unit, state_bounds))
        basis_matrix = Matrix{T}(_chebyshev_basis_multi(nodes_unit, multi_indices))
        F_basis = factorize(basis_matrix)

        # Step 6: Initial guess — refined-grid warm start, user warm start, or first order
        coeffs = if warm_mi !== nothing
            # The refined basis is a superset of the previous one: pad exactly.
            _pad_coefficients(warm_coeffs, warm_mi, multi_indices)
        elseif warm_coeffs !== nothing
            size(warm_coeffs) == (n_vars, n_basis) || throw(DimensionMismatch(
                "collocation_solver: initial_coeffs has size $(size(warm_coeffs)), expected ($n_vars, $n_basis)."))
            copy(warm_coeffs)
        else
            Y_init = Matrix{T}(undef, n_nodes, n_vars)
            G1_x = G1[:, state_idx]
            @inbounds for j in 1:n_nodes
                for v in 1:n_vars
                    acc = zero(T)
                    for ii in 1:nx
                        acc += G1_x[v, ii] * (nodes_phys_T[j, ii] - ss[state_idx[ii]])
                    end
                    Y_init[j, v] = acc
                end
            end
            Matrix{T}(transpose(F_basis \ Y_init))
        end

        # Step 7: Newton iteration on this grid
        coeffs_vec, converged, iter, residual_norm = _collocation_newton(
            vec(coeffs), n_vars, n_basis, basis_matrix, nodes_phys_T,
            state_idx, control_idx, spec, quad_nodes, quad_weights,
            state_bounds_T, multi_indices, ss, impact_mat;
            tol=tol, max_iter=max_iter, threaded=threaded, verbose=verbose,
            ctx=ctx, F_basis=F_basis, next_state=next_state)

        coeffs_final = reshape(coeffs_vec, n_vars, n_basis)

        if !adaptive
            break
        end

        # Step 8: Achieved accuracy on the fixed test set (respecting caller's next_state)
        euler_err = _max_euler_error_at(spec, coeffs_final, multi_indices, state_bounds_T,
                                        state_idx, ss, euler_qn, euler_qw, impact_mat,
                                        test_points; ctx=ctx, next_state=next_state)
        if verbose
            @info "Refinement round $refine_round: $(size(nodes_unit, 1)) nodes, " *
                  "max Euler error = $euler_err"
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug("Refinement round $refine_round: $(size(nodes_unit, 1)) nodes, " *
                  "max Euler error = $euler_err"), Logging.Debug)
        else
            @debug "Refinement round $refine_round: $(size(nodes_unit, 1)) nodes, " *
                   "max Euler error = $euler_err"
        end
        if euler_err <= T(euler_tol)
            hit_target = true
            break
        end
        refine_round == max_refinements && break

        # Step 9: Score each admissible forward neighbour by the residual at its NEW nodes
        existing = Set(round.(Vector{Float64}(nodes_unit[j, :]); digits=14)
                       for j in 1:size(nodes_unit, 1))
        best_block = nothing
        best_score = T(-Inf)
        for cand in _smolyak_forward_neighbours(levels)
            new_pts = [p for p in _smolyak_block_nodes(cand) if !(p in existing)]
            isempty(new_pts) && continue
            score = zero(T)
            for p in new_pts
                x_phys = Vector{T}(_scale_from_unit(Vector{T}(p), state_bounds))
                r = _euler_residuals_at(spec, coeffs_final, multi_indices, state_bounds_T,
                                        state_idx, ss, euler_qn, euler_qw, impact_mat, x_phys;
                                        ctx=ctx, next_state=next_state)
                score = max(score, maximum(r))
            end
            if score > best_score
                best_score = score
                best_block = cand
            end
        end
        best_block === nothing && break

        trial_levels = sort(vcat(levels, [best_block]))
        n_trial = size(_smolyak_grid_from_levels(trial_levels)[1], 1)
        if n_trial > max_nodes
            if verbose
                @info "Refinement stopped: adding block $best_block would need " *
                      "$n_trial nodes (max_nodes = $max_nodes)"
            elseif get_log_level() <= Logging.Debug
                with_log_level(() -> @debug("Refinement stopped: adding block $best_block would need " *
                      "$n_trial nodes (max_nodes = $max_nodes)"), Logging.Debug)
            else
                @debug "Refinement stopped: adding block $best_block would need " *
                       "$n_trial nodes (max_nodes = $max_nodes)"
            end
            break
        end

        warm_coeffs = coeffs_final
        warm_mi = multi_indices
        levels = trial_levels
        n_refine += 1
    end

    if !converged
        _warn_nonconvergence("collocation_solver", iter, max_iter; metric=residual_norm)
    end
    if adaptive && !hit_target
        @warn "Adaptive refinement finished at $(size(nodes_unit, 1)) nodes " *
              "($n_refine refinements) with max Euler error $euler_err > euler_tol = " *
              "$euler_tol; raise `max_nodes`/`max_refinements` or relax `euler_tol`."
    end

    # Step 10: Package result
    level_matrix = if grid == :smolyak
        L = zeros(Int, length(levels), nx)
        for (i, l) in enumerate(levels)
            L[i, :] = l
        end
        L
    else
        zeros(Int, 0, 0)
    end

    return ProjectionSolution{T}(
        coeffs_final,
        state_bounds_T,
        grid,
        grid == :smolyak ? maximum(maximum.(levels)) : degree,
        Matrix{T}(nodes_unit),
        residual_norm,
        size(multi_indices, 1),
        multi_indices,
        quadrature,
        spec,
        ld,
        impact_mat,
        ss,
        state_idx,
        control_idx,
        converged,
        iter,
        :projection;
        euler_error=euler_err,
        smolyak_levels=level_matrix,
        refinements=n_refine
    )
end

# =============================================================================
# Policy Evaluation
# =============================================================================

# Zero-allocation Chebyshev policy evaluation at a single physical state point.
function _proj_eval!(y_out::AbstractVector{T},
                     b_buf::AbstractVector{T},
                     t_buf::AbstractMatrix{T},
                     z_buf::AbstractVector{T},
                     coeffs::Matrix{T},
                     multi_indices::Matrix{Int},
                     state_bounds::Matrix{T},
                     steady_state::Vector{T},
                     x_level::AbstractVector,
                     max_deg::Int) where {T<:AbstractFloat}
    nx = size(state_bounds, 1)
    @inbounds for d in 1:nx
        lo = state_bounds[d, 1]
        hi = state_bounds[d, 2]
        span = hi - lo
        z_buf[d] = span > zero(T) ?
            clamp(T(2) * (T(x_level[d]) - lo) / span - one(T), T(-1), T(1)) : zero(T)
    end
    _chebyshev_basis_point!(b_buf, t_buf, z_buf, multi_indices, max_deg)
    mul!(y_out, coeffs, b_buf)
    @inbounds for v in eachindex(y_out)
        y_out[v] += steady_state[v]
    end
    return y_out
end

# Evaluate the Chebyshev policy approximation at a physical state vector, given the raw
# coefficient/basis pieces. Shared by `evaluate_policy` and by the residual diagnostics that
# run before a `ProjectionSolution` exists (the adaptive-refinement loop).
function _proj_eval(coeffs::Matrix{T}, multi_indices::Matrix{Int},
                    state_bounds::Matrix{T}, steady_state::Vector{T},
                    x_level::AbstractVector) where {T}
    nx = size(state_bounds, 1)
    n_basis = size(multi_indices, 1)
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)
    y_out = Vector{T}(undef, size(coeffs, 1))
    b_buf = Vector{T}(undef, n_basis)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)
    return _proj_eval!(y_out, b_buf, t_buf, z_buf, coeffs, multi_indices,
                       state_bounds, steady_state, x_level, max_deg)
end

"""
    physical_nodes(sol::ProjectionSolution) -> Matrix

Collocation nodes in physical state units (`n_nodes × nx`).

`sol.collocation_nodes` stores Chebyshev coordinates on `[-1, 1]`. This
rescales each column through `sol.state_bounds` so rows can be passed to
[`evaluate_value`](@ref) / [`evaluate_policy`](@ref), which take levels.
"""
function physical_nodes(sol::ProjectionSolution{T}) where {T}
    Matrix{T}(_scale_from_unit(sol.collocation_nodes, sol.state_bounds))
end

function _evaluate_policy(sol::ProjectionSolution{T}, x_state::AbstractVector,
                          warned::Union{Ref{Bool}, Threads.Atomic{Bool}}) where {T}
    nx = nstates(sol)
    length(x_state) == nx || throw(DimensionMismatch(
        "evaluate_policy: x_state has length $(length(x_state)), expected $nx state variable(s) — supply a vector matching nstates(sol) = $nx."))

    z = _scale_to_unit(Vector{T}(x_state), sol.state_bounds)

    if any(abs.(z) .> 1)
        should_warn = warned isa Threads.Atomic{Bool} ?
            !Threads.atomic_cas!(warned, false, true) :
            (!warned[] && (warned[] = true; true))
        if should_warn
            @warn "State outside approximation domain — extrapolating"
        end
    end

    return _proj_eval(sol.coefficients, sol.multi_indices, sol.state_bounds,
                      sol.steady_state, x_state)
end

function _convert_policy_state_timing(sol::ProjectionSolution{T},
                                      x_state::AbstractVector,
                                      timing::Symbol) where {T<:AbstractFloat}
    timing in (:native, :pre_shock, :post_shock) || throw(ArgumentError(
        "evaluate_policy: timing must be :native, :pre_shock, or :post_shock; got :$timing."))
    (timing === :native || timing === sol.state_timing) && return Vector{T}(x_state)
    part, Phi_exog = _vfi_exog_transition(sol)
    isempty(part.exog_pos) && return Vector{T}(x_state)
    x_out = Vector{T}(x_state)
    ss = sol.steady_state
    ex_dev = T[x_out[ii] - ss[part.exog_idx[r]] for (r, ii) in enumerate(part.exog_pos)]
    if timing === :pre_shock && sol.state_timing === :post_shock
        # Convert pre-shock lagged state a_{t-1} -> zero-innovation post-shock a_t = ss + Φ·(a_{t-1} - ss)
        ex_post = Phi_exog * ex_dev
        @inbounds for (r, ii) in enumerate(part.exog_pos)
            x_out[ii] = ss[part.exog_idx[r]] + ex_post[r]
        end
    elseif timing === :post_shock && sol.state_timing === :pre_shock
        # Convert post-shock a_t -> equivalent zero-innovation pre-shock a_{t-1} = ss + Φ⁻¹·(a_t - ss)
        F_phi = lu(Phi_exog; check=false)
        min_u = issuccess(F_phi) ? minimum(abs, diag(F_phi.U)) : zero(T)
        if !issuccess(F_phi) || min_u <= T(1e-10)
            throw(ArgumentError(
                "evaluate_policy: cannot map timing=:post_shock onto a :pre_shock solution " *
                "when the exogenous transition matrix is singular (e.g. i.i.d. ρ = 0); " *
                "solve with VFI() for a native :post_shock Bellman policy."))
        end
        ex_pre = F_phi \ ex_dev
        @inbounds for (r, ii) in enumerate(part.exog_pos)
            x_out[ii] = ss[part.exog_idx[r]] + ex_pre[r]
        end
    end
    return x_out
end

"""
    evaluate_policy(sol::ProjectionSolution{T}, x_state::AbstractVector;
                    timing::Symbol=:native) -> Vector{T}

Evaluate the global policy function at a state vector of levels (`nx`-vector).
Returns an `n_vars`-vector of all endogenous variable levels.

# State Timing Convention (`sol.state_timing`)
- `:projection` and `:pfi` solutions store `sol.state_timing === :pre_shock`: `x_state`
  is the lagged state `[k_{t-1}, a_{t-1}]` evaluated at zero innovation `ε_t = 0`.
- `:vfi` solutions store `sol.state_timing === :post_shock`: `x_state` is the Bellman
  post-shock state `[k_{t-1}, a_t]`.

# Keyword Arguments
- `timing::Symbol=:native`: coordinate convention of the supplied `x_state`: `:native`
  (matches `sol.state_timing`), `:pre_shock` (automatically maps lagged exogenous states
  to `a_t = a_ss + Φ (a_{t-1} - a_ss)` on `:post_shock` solutions), or `:post_shock`
  (inverts `Φ` on `:pre_shock` solutions when `Φ` is non-singular).
"""
function evaluate_policy(sol::ProjectionSolution{T}, x_state::AbstractVector;
                         timing::Symbol=:native) where {T}
    length(x_state) == nstates(sol) || throw(DimensionMismatch(
        "evaluate_policy: x_state has length $(length(x_state)), expected $(nstates(sol)) state variable(s) — supply a vector matching nstates(sol) = $(nstates(sol))."))
    x_use = _convert_policy_state_timing(sol, x_state, timing)
    return _evaluate_policy(sol, x_use, Ref(false))
end

"""
    evaluate_policy(sol::ProjectionSolution{T}, X_states::AbstractMatrix;
                    timing::Symbol=:native) -> Matrix{T}

Evaluate at multiple state points (`n_points × nx` matrix of levels).
Returns an `n_points × n_vars` matrix of levels. See single-point `evaluate_policy`
for the `timing` keyword (`:native`, `:pre_shock`, or `:post_shock`).
"""
function evaluate_policy(sol::ProjectionSolution{T}, X_states::AbstractMatrix;
                         timing::Symbol=:native) where {T}
    timing in (:native, :pre_shock, :post_shock) || throw(ArgumentError(
        "evaluate_policy: timing must be :native, :pre_shock, or :post_shock; got :$timing."))
    n_points = size(X_states, 1)
    n_vars = nvars(sol)
    Y = zeros(T, n_points, n_vars)
    warned = Ref(false)
    for i in 1:n_points
        x_use = _convert_policy_state_timing(sol, @view(X_states[i, :]), timing)
        Y[i, :] = _evaluate_policy(sol, x_use, warned)
    end
    return Y
end

# =============================================================================
# Euler Error Diagnostic
# =============================================================================

# Absolute equilibrium-equation residuals of a Chebyshev policy approximation at one physical
# state point. Integrates equilibrium RESIDUALS across quadrature nodes (not leads) with
# uncorrupted next-period state x_t and period-(t+1) shock y_{t+1}^{(q)} = g(x_t) + impact*ε_q
# (#1061). Shared by `max_euler_error` and adaptive Smolyak refinement.
function _euler_residuals_at(spec::_CompiledSpec{T}, coeffs::Matrix{T},
                             multi_indices::Matrix{Int}, state_bounds::Matrix{T},
                             state_idx::Vector{Int}, steady_state::Vector{T},
                             quad_nodes::Matrix{T}, quad_weights::Vector{T},
                             impact::Matrix{T}, x_level::AbstractVector{T};
                             ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                             next_state::Symbol=:nonlinear) where {T}
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)
    n_basis = size(multi_indices, 1)
    max_deg = isempty(multi_indices) ? 0 : maximum(multi_indices)
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx

    b_buf = Vector{T}(undef, n_basis)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)

    y_t = Vector{T}(undef, n_eq)
    _proj_eval!(y_t, b_buf, t_buf, z_buf, coeffs, multi_indices,
                state_bounds, steady_state, x_level, max_deg)

    y_lag = copy(steady_state)
    @inbounds for ii in 1:nx
        y_lag[state_idx[ii]] = x_level[ii]
    end

    ε_zero = zeros(T, n_eps)
    F_buf = Vector{T}(undef, n_eq)
    regs = Vector{T}(undef, ctx_use.n_regs)

    if !ctx_use.any_lead
        _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_t, ε_zero, regs)
        out = Vector{T}(undef, n_eq)
        @inbounds for i in 1:n_eq
            v = abs(F_buf[i])
            out[i] = isfinite(v) ? v : T(1e10)
        end
        return out
    end

    # Evaluate g at UNCORRUPTED x_t = clamp(y_t[state_idx], lo, hi) ONCE (#1061)
    x_next = Vector{T}(undef, nx)
    @inbounds for d in 1:nx
        x_next[d] = clamp(y_t[state_idx[d]], state_bounds[d, 1], state_bounds[d, 2])
    end
    y_lead0 = Vector{T}(undef, n_eq)
    _proj_eval!(y_lead0, b_buf, t_buf, z_buf, coeffs, multi_indices,
                state_bounds, steady_state, x_next, max_deg)

    if next_state === :policy
        _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_lead0, ε_zero, regs)
        out = Vector{T}(undef, n_eq)
        @inbounds for i in 1:n_eq
            v = abs(F_buf[i])
            out[i] = isfinite(v) ? v : T(1e10)
        end
        return out
    end

    R_acc = zeros(T, n_eq)
    y_lead_q = Vector{T}(undef, n_eq)
    has_lead = ctx_use.has_lead
    static_done = false
    θ = spec.param_values
    Y_leads_nl = (next_state === :nonlinear && n_eps > 0) ?
                 _pfi_nonlinear_leads(y_t, coeffs, state_idx, spec,
                                      quad_nodes, quad_weights, state_bounds,
                                      multi_indices, steady_state, impact,
                                      ctx_use, max_deg) : nothing

    for q in 1:size(quad_nodes, 1)
        wq = quad_weights[q]
        iszero(wq) && continue
        if Y_leads_nl !== nothing
            @inbounds for v in 1:n_eq
                y_lead_q[v] = Y_leads_nl[v, q]
            end
        else
            @inbounds for v in 1:n_eq
                val = y_lead0[v]
                for k in 1:n_eps
                    val += impact[v, k] * quad_nodes[q, k]
                end
                y_lead_q[v] = val
            end
        end
        if ctx_use.use_kernel
            _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_lead_q, ε_zero, regs)
            @inbounds for i in 1:n_eq
                if has_lead[i]
                    R_acc[i] += wq * F_buf[i]
                elseif !static_done
                    R_acc[i] = F_buf[i]
                end
            end
            static_done = true
        else
            @inbounds for i in 1:n_eq
                if !has_lead[i]
                    static_done && continue
                    try
                        R_acc[i] = _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                    catch e
                        (e isa DomainError || e isa InexactError) || rethrow(e)
                        R_acc[i] = T(1e10)
                    end
                else
                    try
                        R_acc[i] += wq * _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                    catch e
                        (e isa DomainError || e isa InexactError) || rethrow(e)
                        R_acc[i] += wq * T(1e10)
                    end
                end
            end
            static_done = true
        end
    end

    out = Vector{T}(undef, n_eq)
    @inbounds for i in 1:n_eq
        v = abs(R_acc[i])
        out[i] = isfinite(v) ? v : T(1e10)
    end
    return out
end

# Maximum absolute Euler residual over a supplied set of physical test points
# (`points` is n_points × nx).
function _max_euler_error_at(spec::_CompiledSpec{T}, coeffs::Matrix{T},
                             multi_indices::Matrix{Int}, state_bounds::Matrix{T},
                             state_idx::Vector{Int}, steady_state::Vector{T},
                             quad_nodes::Matrix{T}, quad_weights::Vector{T},
                             impact::Matrix{T}, points::AbstractMatrix{T};
                             ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                             next_state::Symbol=:nonlinear) where {T}
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx
    max_err = zero(T)
    for j in 1:size(points, 1)
        r = _euler_residuals_at(spec, coeffs, multi_indices, state_bounds, state_idx,
                                steady_state, quad_nodes, quad_weights, impact,
                                Vector{T}(@view points[j, :]); ctx=ctx_use,
                                next_state=next_state)
        max_err = max(max_err, maximum(r))
    end
    return max_err
end

# Uniform random test points inside the state domain (n_test × nx).
function _random_state_points(state_bounds::Matrix{T}, n_test::Int, rng) where {T}
    nx = size(state_bounds, 1)
    pts = zeros(T, n_test, nx)
    for j in 1:n_test, d in 1:nx
        lo = state_bounds[d, 1]
        hi = state_bounds[d, 2]
        pts[j, d] = lo + rand(rng, T) * (hi - lo)
    end
    return pts
end

# Quadrature rule matching a solution's `quadrature` symbol, as used by the Euler diagnostic.
function _euler_quadrature(::Type{T}, quadrature::Symbol, n_eps::Int) where {T}
    n_eps == 0 && return zeros(T, 1, 0), T[one(T)]
    Sigma_e = Matrix{T}(I, n_eps, n_eps)
    qn, qw = quadrature == :gauss_hermite ? _gauss_hermite_scaled(5, Sigma_e) :
                                            _monomial_nodes_weights(n_eps)
    return Matrix{T}(qn), Vector{T}(qw)
end

# VFI post-shock Bellman Euler residual evaluator (#1134): maps pre-shock test
# point x_pre = (k_{t-1}, a_{t-1}) -> x_post = (k_{t-1}, a_t(a_{t-1}, 0)) and
# integrates exact nonlinear next-period states (k_t, a_{t+1}(a_t, ε_q)).
function _vfi_max_euler_error_at(sol::ProjectionSolution{T},
                                 quad_nodes::Matrix{T},
                                 quad_weights::Vector{T},
                                 points::AbstractMatrix{T}) where {T<:AbstractFloat}
    spec = sol.spec
    coeffs = sol.coefficients
    mi = sol.multi_indices
    bounds = sol.state_bounds
    state_idx = sol.state_indices
    ss = sol.steady_state
    impact = sol.impact
    n_eq = spec.n_endog
    n_eps = spec.n_exog
    nx = length(state_idx)
    n_basis = size(mi, 1)
    max_deg = isempty(mi) ? 0 : maximum(mi)
    ctx_use = _build_dsge_kernel_ctx(spec)
    part, Phi_exog = _vfi_exog_transition(sol)
    has_exog = !isempty(part.exog_pos)
    n_ex = length(part.exog_pos)

    b_buf = Vector{T}(undef, n_basis)
    t_buf = Matrix{T}(undef, max_deg + 1, nx)
    z_buf = Vector{T}(undef, nx)
    y_t = Vector{T}(undef, n_eq)
    y_lead_q = Vector{T}(undef, n_eq)
    x_post = Vector{T}(undef, nx)
    x_next_q = Vector{T}(undef, nx)
    ex_dev = Vector{T}(undef, n_ex)
    ε_zero = zeros(T, n_eps)
    F_buf = Vector{T}(undef, n_eq)
    R_acc = zeros(T, n_eq)
    regs = Vector{T}(undef, ctx_use.n_regs)
    has_lead = ctx_use.has_lead
    θ = spec.param_values
    max_err = zero(T)

    for j in 1:size(points, 1)
        x_pre = Vector{T}(@view points[j, :])
        y_lag = copy(ss)
        @inbounds for ii in 1:nx
            y_lag[state_idx[ii]] = x_pre[ii]
        end
        copyto!(x_post, x_pre)
        if has_exog
            @inbounds for r in 1:n_ex
                ex_dev[r] = x_pre[part.exog_pos[r]] - ss[part.exog_idx[r]]
            end
            ex_cur = Phi_exog * ex_dev
            @inbounds for (r, ii) in enumerate(part.exog_pos)
                x_post[ii] = clamp(ss[part.exog_idx[r]] + ex_cur[r], bounds[ii, 1], bounds[ii, 2])
            end
        end
        _proj_eval!(y_t, b_buf, t_buf, z_buf, coeffs, mi, bounds, ss, x_post, max_deg)
        fill!(R_acc, zero(T))
        static_done = false
        for q in 1:size(quad_nodes, 1)
            wq = quad_weights[q]
            iszero(wq) && continue
            if has_exog
                @inbounds for (r, ii) in enumerate(part.endo_pos)
                    x_next_q[ii] = clamp(y_t[part.endo_idx[r]], bounds[ii, 1], bounds[ii, 2])
                end
                @inbounds for r in 1:n_ex
                    ex_dev[r] = y_t[part.exog_idx[r]] - ss[part.exog_idx[r]]
                end
                ex_nxt = Phi_exog * ex_dev
                @inbounds for (r, ii) in enumerate(part.exog_pos)
                    si = part.exog_idx[r]
                    val = ss[si] + ex_nxt[r]
                    for k in 1:n_eps
                        val += impact[si, k] * quad_nodes[q, k]
                    end
                    x_next_q[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                end
            else
                @inbounds for ii in 1:nx
                    si = state_idx[ii]
                    val = y_t[si]
                    for k in 1:n_eps
                        val += impact[si, k] * quad_nodes[q, k]
                    end
                    x_next_q[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                end
            end
            _proj_eval!(y_lead_q, b_buf, t_buf, z_buf, coeffs, mi, bounds, ss, x_next_q, max_deg)
            if ctx_use.use_kernel
                _eval_residual_ctx!(F_buf, ctx_use, spec, y_t, y_lag, y_lead_q, ε_zero, regs)
                @inbounds for i in 1:n_eq
                    if has_lead[i]
                        R_acc[i] += wq * F_buf[i]
                    elseif !static_done
                        R_acc[i] = F_buf[i]
                    end
                end
                static_done = true
            else
                @inbounds for i in 1:n_eq
                    if !has_lead[i]
                        static_done && continue
                        R_acc[i] = _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                    else
                        R_acc[i] += wq * _eval_spec_residual(spec, i, y_t, y_lag, y_lead_q, ε_zero, θ)
                    end
                end
                static_done = true
            end
        end
        @inbounds for i in 1:n_eq
            v = abs(R_acc[i])
            max_err = max(max_err, isfinite(v) ? v : T(1e10))
        end
    end
    return max_err
end

"""
    max_euler_error(sol::ProjectionSolution{T}; n_test::Int=1000,
                    next_state::Symbol=:nonlinear,
                    rng=Random.default_rng(), seed=nothing) -> T

Compute the maximum absolute Euler equation residual across random test points within the state domain.

# Arguments
- `sol::ProjectionSolution{T}`: global projection, policy-function iteration, or value-function iteration solution.

# Keyword Arguments
- `n_test::Int=1000`: number of uniformly sampled state-space test points.
- `next_state::Symbol=:nonlinear`: transition law used for next-period states (`:nonlinear` policy evaluation or `:linear`).
- `rng=Random.default_rng()`: random number generator for test-point sampling.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `T`: maximum absolute Euler equation residual evaluated across the `n_test` sampled points.

# See Also
[`ProjectionSolution`](@ref), [`collocation_solver`](@ref), [`pfi_solver`](@ref), [`vfi_solver`](@ref)
"""
function max_euler_error(sol::ProjectionSolution{T}; n_test::Int=1000,
                          next_state::Symbol=:nonlinear,
                          rng=Random.default_rng(),
                          seed::Union{Integer,Nothing}=nothing) where {T}
    next_state in (:linear, :policy, :nonlinear) || throw(ArgumentError(
        "max_euler_error: next_state must be :linear, :policy, or :nonlinear, got :$next_state"))
    rng = _resolve_repro_rng(rng, seed)
    quad_nodes, quad_weights = _euler_quadrature(T, sol.quadrature, nshocks(sol))

    # First-order shock impact so the Euler-error diagnostic integrates over next-period
    # shocks too (else it cannot detect the certainty-equivalent failure — S-02 / #120).
    impact_mat = sol.impact

    points = _random_state_points(sol.state_bounds, n_test, rng)
    if sol.state_timing === :post_shock
        return _vfi_max_euler_error_at(sol, quad_nodes, quad_weights, points)
    end
    return _max_euler_error_at(sol.spec, sol.coefficients, sol.multi_indices,
                               sol.state_bounds, sol.state_indices, sol.steady_state,
                               quad_nodes, quad_weights, impact_mat, points;
                               next_state=next_state)
end
