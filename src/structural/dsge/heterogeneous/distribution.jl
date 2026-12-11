# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Non-stochastic histogram method for tracking the wealth distribution
(Young 2010).

Constructs a sparse transition matrix Λ such that D_{t+1} = Λ D_t, where D is
the distribution over (asset, income) states.  The lottery-based assignment
ensures that off-grid policy values are split between adjacent grid points
while preserving total mass.

# References
- Young, E. R. (2010). Solving the incomplete markets model with aggregate
  uncertainty using the Krusell–Smith algorithm and non-stochastic simulations.
  *Journal of Economic Dynamics and Control*, 34(1), 36–41.
"""

"""
    _ha_state_index(ib, ia, je, n_b, n_a) → Int

Column-major flat index for the joint `(b, a, e)` histogram: liquid fastest,
then illiquid, then income. Matches `reshape(d, n_b, n_a, n_e)`.
"""
@inline _ha_state_index(ib::Int, ia::Int, je::Int, n_b::Int, n_a::Int) =
    (je - 1) * n_b * n_a + (ia - 1) * n_b + ib

"""
    _young_bracket(grid, x) → (k, w_lo, w_hi)

Young (2010) two-point bracket of `x` on a sorted 1-D `grid`. `k` is the lower
node; mass `w_lo` goes to `grid[k]` and `w_hi` to `grid[k+1]`.
"""
function _young_bracket(grid::AbstractVector{T}, x::T) where {T<:AbstractFloat}
    n = length(grid)
    xc = clamp(x, grid[1], grid[end])
    k = clamp(searchsortedfirst(grid, xc) - 1, 1, n - 1)
    denom = grid[k + 1] - grid[k]
    w_lo = denom < T(1e-15) ? one(T) : clamp((grid[k + 1] - xc) / denom, zero(T), one(T))
    return k, w_lo, one(T) - w_lo
end

# =============================================================================
# _build_transition_matrix — Young (2010) lottery on the asset grid
# =============================================================================

"""
    _build_transition_matrix(a_policy, grid, income) → SparseMatrixCSC{T}

Build the sparse transition matrix Λ for the joint (asset, income) distribution
using the non-stochastic histogram method of Young (2010).

For each source state (a_i, e_j) the savings policy a' = `a_policy[i,j]` is
bracketed on the asset grid.  Lottery weights split mass between the two
enclosing grid points, and the income transition matrix distributes mass across
future income states.

The matrix Λ is N × N where N = n_a × n_e.  Index convention:
(j-1) * n_a + i maps to asset point i and income state j.
Columns of Λ sum to 1.

# Arguments
- `a_policy::Matrix{T}` — savings policy, n_a × n_e
- `grid::HAGrid{T}` — one-asset grid
- `income::IncomeProcess{T}` — idiosyncratic income process (row-stochastic)
"""
function _build_transition_matrix(a_policy::AbstractMatrix{T}, grid::HAGrid{T},
                                   Pi::AbstractMatrix{T}) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = size(Pi, 1)
    size(Pi, 2) == n_e || throw(DimensionMismatch(
        "_build_transition_matrix: transition matrix Pi must be square, got $(size(Pi))."))
    size(a_policy) == (n_a, n_e) || throw(DimensionMismatch(
        "_build_transition_matrix: a_policy has size $(size(a_policy)), expected ($n_a, $n_e)."))
    N = n_a * n_e

    # Pre-allocate COO vectors — upper bound on nonzeros: 2 * n_e * n_a * n_e
    max_nnz = 2 * n_e * N
    rows = Vector{Int}(undef, max_nnz)
    cols = Vector{Int}(undef, max_nnz)
    vals = Vector{T}(undef, max_nnz)
    count = 0

    @inbounds for j in 1:n_e
        for i in 1:n_a
            col_idx = (j - 1) * n_a + i
            a_prime = a_policy[i, j]

            # Clamp to grid bounds
            a_prime = clamp(a_prime, a_grid[1], a_grid[end])

            # Find bracket: a_grid[k] <= a_prime <= a_grid[k+1]
            k = searchsortedfirst(a_grid, a_prime) - 1
            k = clamp(k, 1, n_a - 1)

            # Lottery weights
            denom = a_grid[k + 1] - a_grid[k]
            if denom < T(1e-15)
                # Degenerate interval — all mass to lower point
                w_lo = one(T)
            else
                w_lo = (a_grid[k + 1] - a_prime) / denom
            end
            w_lo = clamp(w_lo, zero(T), one(T))
            w_hi = one(T) - w_lo

            # Distribute across future income states
            for jp in 1:n_e
                p_trans = Pi[j, jp]
                if p_trans < T(1e-20)
                    continue
                end

                # Lower bracket point
                if w_lo > T(1e-20)
                    count += 1
                    rows[count] = (jp - 1) * n_a + k
                    cols[count] = col_idx
                    vals[count] = w_lo * p_trans
                end

                # Upper bracket point
                if w_hi > T(1e-20)
                    count += 1
                    rows[count] = (jp - 1) * n_a + k + 1
                    cols[count] = col_idx
                    vals[count] = w_hi * p_trans
                end
            end
        end
    end

    # Trim to actual count and build sparse matrix (duplicates are summed)
    resize!(rows, count)
    resize!(cols, count)
    resize!(vals, count)

    Lambda = sparse(rows, cols, vals, N, N)
    return Lambda
end

function _build_transition_matrix(a_policy::Matrix{T}, grid::HAGrid{T},
                                   income::IncomeProcess{T}) where {T<:AbstractFloat}
    return _build_transition_matrix(a_policy, grid, income.transition)
end

"""
    _build_transition_matrix(b_policy, a_policy, grid, income) → SparseMatrixCSC{T}

Young (2010) product lottery on a two-asset policy. Continuous `b'` is split
between adjacent liquid nodes; `a'` is split between adjacent illiquid nodes
(a Dirac when `a'` sits on the grid, which is the nested-EGM/VFI case).
Income transitions by `Π`.

`Λ` is `N×N` with `N = n_b n_a n_e`. Index convention:
`_ha_state_index(ib, ia, je, n_b, n_a)`. Columns sum to 1.
"""
function _build_transition_matrix(b_policy::AbstractArray{T,3},
                                   a_policy::AbstractArray{T,3},
                                   grid::HAGrid{T},
                                   income::IncomeProcess{T}) where {T<:AbstractFloat}
    grid.n_dims == 2 || throw(ArgumentError(
        "_build_transition_matrix: 3-D policies require a two-asset grid"))
    b_grid = grid.grids[1]
    a_grid = grid.grids[2]
    n_b = length(b_grid)
    n_a = length(a_grid)
    n_e = length(income.states)
    size(b_policy) == (n_b, n_a, n_e) || throw(DimensionMismatch(
        "_build_transition_matrix: liquid policy is $(size(b_policy)), expected ($n_b, $n_a, $n_e)"))
    size(a_policy) == (n_b, n_a, n_e) || throw(DimensionMismatch(
        "_build_transition_matrix: illiquid policy is $(size(a_policy)), expected ($n_b, $n_a, $n_e)"))
    N = n_b * n_a * n_e
    Pi = income.transition

    max_nnz = 4 * n_e * N
    rows = Vector{Int}(undef, max_nnz)
    cols = Vector{Int}(undef, max_nnz)
    vals = Vector{T}(undef, max_nnz)
    count = 0

    @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        col_idx = _ha_state_index(ib, ia, je, n_b, n_a)
        kb, wb_lo, wb_hi = _young_bracket(b_grid, b_policy[ib, ia, je])
        ka, wa_lo, wa_hi = _young_bracket(a_grid, a_policy[ib, ia, je])
        for jep in 1:n_e
            p = Pi[je, jep]
            p < T(1e-20) && continue
            for (kbp, wb) in ((kb, wb_lo), (kb + 1, wb_hi))
                wb < T(1e-20) && continue
                for (kap, wa) in ((ka, wa_lo), (ka + 1, wa_hi))
                    wa < T(1e-20) && continue
                    count += 1
                    rows[count] = _ha_state_index(kbp, kap, jep, n_b, n_a)
                    cols[count] = col_idx
                    vals[count] = wb * wa * p
                end
            end
        end
    end
    resize!(rows, count)
    resize!(cols, count)
    resize!(vals, count)
    return sparse(rows, cols, vals, N, N)
end

# =============================================================================
# _young_push! — direct zero-allocation Young (2010) histogram push
# =============================================================================

"""
    _young_push!(d_next, d_curr, a_pol, grid, Pi) → d_next

Advance a 1-asset distribution vector `d_curr` one period in-place via the
Young (2010) two-point lottery without constructing a `SparseMatrixCSC`.

Computes `d_next .= Λ(a_pol, Pi) * d_curr` directly in `O(n_a * n_e^2)` time
with zero heap allocations and no CSC sorting. `d_next` must not alias `d_curr`.
Does NOT normalize `d_next`, so it can be applied to both probability vectors
and zero-sum perturbation vectors.
"""
function _young_push!(d_next::AbstractVector{T}, d_curr::AbstractVector{T},
                      a_pol::AbstractMatrix{T}, grid::HAGrid{T},
                      Pi::AbstractMatrix{T}) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = size(Pi, 1)
    N = n_a * n_e
    length(d_next) == N || throw(DimensionMismatch(
        "_young_push!: d_next length $(length(d_next)) != $N"))
    length(d_curr) == N || throw(DimensionMismatch(
        "_young_push!: d_curr length $(length(d_curr)) != $N"))
    size(a_pol) == (n_a, n_e) || throw(DimensionMismatch(
        "_young_push!: a_pol size $(size(a_pol)) != ($n_a, $n_e)"))
    size(Pi, 2) == n_e || throw(DimensionMismatch(
        "_young_push!: transition matrix Pi must be square, got $(size(Pi))"))

    fill!(d_next, zero(T))
    a_lo = a_grid[1]
    a_hi = a_grid[end]

    @inbounds for j in 1:n_e
        src_off = (j - 1) * n_a
        k = 1
        for i in 1:n_a
            mass = d_curr[src_off + i]
            iszero(mass) && continue
            ap = clamp(a_pol[i, j], a_lo, a_hi)
            # Monotone hint with binary-search fallback if a_pol is non-monotone
            if ap < a_grid[k]
                k = clamp(searchsortedfirst(a_grid, ap) - 1, 1, n_a - 1)
            else
                while k < n_a - 1 && a_grid[k + 1] < ap
                    k += 1
                end
            end
            denom = a_grid[k + 1] - a_grid[k]
            w_lo = denom < T(1e-15) ? one(T) :
                   clamp((a_grid[k + 1] - ap) / denom, zero(T), one(T))
            m_lo = mass * w_lo
            m_hi = mass * (one(T) - w_lo)
            for jp in 1:n_e
                p_trans = Pi[j, jp]
                p_trans < T(1e-20) && continue
                dst_off = (jp - 1) * n_a
                d_next[dst_off + k]     += m_lo * p_trans
                d_next[dst_off + k + 1] += m_hi * p_trans
            end
        end
    end
    return d_next
end

function _young_push!(d_next::AbstractVector{T}, d_curr::AbstractVector{T},
                      a_pol::AbstractMatrix{T}, grid::HAGrid{T},
                      income::IncomeProcess{T}) where {T<:AbstractFloat}
    return _young_push!(d_next, d_curr, a_pol, grid, income.transition)
end

"""
    _young_push!(d_next, d_curr, b_pol, a_pol, grid, Pi) → d_next

Direct zero-allocation two-asset Young (2010) product-lottery push: computes
`d_next .= Λ(b_pol, a_pol, Pi) * d_curr` without building a `SparseMatrixCSC`.
`d_next` must not alias `d_curr`.
"""
function _young_push!(d_next::AbstractVector{T}, d_curr::AbstractVector{T},
                      b_pol::AbstractArray{T,3}, a_pol::AbstractArray{T,3},
                      grid::HAGrid{T}, Pi::AbstractMatrix{T}) where {T<:AbstractFloat}
    grid.n_dims == 2 || throw(ArgumentError(
        "_young_push!: 3-D policies require a two-asset grid"))
    b_grid = grid.grids[1]
    a_grid = grid.grids[2]
    n_b = length(b_grid)
    n_a = length(a_grid)
    n_e = size(Pi, 1)
    N = n_b * n_a * n_e
    length(d_next) == N || throw(DimensionMismatch(
        "_young_push!: d_next length $(length(d_next)) != $N"))
    length(d_curr) == N || throw(DimensionMismatch(
        "_young_push!: d_curr length $(length(d_curr)) != $N"))
    size(b_pol) == (n_b, n_a, n_e) || throw(DimensionMismatch(
        "_young_push!: b_pol size $(size(b_pol)) != ($n_b, $n_a, $n_e)"))
    size(a_pol) == (n_b, n_a, n_e) || throw(DimensionMismatch(
        "_young_push!: a_pol size $(size(a_pol)) != ($n_b, $n_a, $n_e)"))

    fill!(d_next, zero(T))
    @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        mass = d_curr[_ha_state_index(ib, ia, je, n_b, n_a)]
        iszero(mass) && continue
        kb, wb_lo, wb_hi = _young_bracket(b_grid, b_pol[ib, ia, je])
        ka, wa_lo, wa_hi = _young_bracket(a_grid, a_pol[ib, ia, je])
        m00 = mass * wb_lo * wa_lo
        m10 = mass * wb_hi * wa_lo
        m01 = mass * wb_lo * wa_hi
        m11 = mass * wb_hi * wa_hi
        for jep in 1:n_e
            p = Pi[je, jep]
            p < T(1e-20) && continue
            base = (jep - 1) * n_b * n_a
            off0 = base + (ka - 1) * n_b
            off1 = base + ka * n_b
            if m00 != zero(T)
                d_next[off0 + kb]     += m00 * p
            end
            if m10 != zero(T)
                d_next[off0 + kb + 1] += m10 * p
            end
            if m01 != zero(T)
                d_next[off1 + kb]     += m01 * p
            end
            if m11 != zero(T)
                d_next[off1 + kb + 1] += m11 * p
            end
        end
    end
    return d_next
end

function _young_push!(d_next::AbstractVector{T}, d_curr::AbstractVector{T},
                      b_pol::AbstractArray{T,3}, a_pol::AbstractArray{T,3},
                      grid::HAGrid{T}, income::IncomeProcess{T}) where {T<:AbstractFloat}
    return _young_push!(d_next, d_curr, b_pol, a_pol, grid, income.transition)
end

# =============================================================================
# _stationary_dist_young — sparse pinned LU (zero dense row) + power fallback
# =============================================================================

"""
    _build_pinned_transition_system(Lambda, p) → SparseMatrixCSC{T,Ti}

Build `M = I - Lambda` with row `p` replaced by the `p`-th unit row `e_p'`
in a single `O(nnz(Lambda) + N)` CSC pass. Replacing row `p` with `g[p] = 1`
(instead of a dense mass-sum row `A[N, :] .= 1`) avoids `O(N^2)` CSC mutations
and dense fill-in during sparse LU factorization. Because `1' (I - Lambda) = 0`,
enforcing `(I - Lambda)_i g = 0` for all `i != p` automatically enforces row `p`
as well, and pinning a recurrent mode `p` (`g*[p] > 0`) yields a nonsingular
sparse system for every unichain transition matrix.
"""
function _build_pinned_transition_system(Lambda::SparseMatrixCSC{T,Ti},
                                         p::Int) where {T<:AbstractFloat,Ti<:Integer}
    N = size(Lambda, 1)
    cp = Lambda.colptr
    rv = Lambda.rowval
    nz = Lambda.nzval
    max_nnz = nnz(Lambda) + N
    new_cp = Vector{Ti}(undef, N + 1)
    new_rv = Vector{Ti}(undef, max_nnz)
    new_nz = Vector{T}(undef, max_nnz)
    pos = 1
    @inbounds for j in 1:N
        new_cp[j] = Ti(pos)
        k_start = Int(cp[j])
        k_end = Int(cp[j + 1]) - 1
        diag_inserted = false
        for k in k_start:k_end
            r = Int(rv[k])
            v = nz[k]
            if !diag_inserted && r > j
                new_rv[pos] = Ti(j)
                new_nz[pos] = one(T)
                pos += 1
                diag_inserted = true
            end
            if r == p
                if j == p
                    new_rv[pos] = Ti(p)
                    new_nz[pos] = one(T)
                    pos += 1
                    diag_inserted = true
                end
            elseif r == j
                new_rv[pos] = Ti(j)
                new_nz[pos] = one(T) - v
                pos += 1
                diag_inserted = true
            else
                new_rv[pos] = Ti(r)
                new_nz[pos] = -v
                pos += 1
            end
        end
        if !diag_inserted
            new_rv[pos] = Ti(j)
            new_nz[pos] = one(T)
            pos += 1
        end
    end
    new_cp[N + 1] = Ti(pos)
    resize!(new_rv, pos - 1)
    resize!(new_nz, pos - 1)
    return SparseMatrixCSC{T,Ti}(N, N, new_cp, new_rv, new_nz)
end

"""
    _stationary_dist_young(Lambda; max_iter=10000, tol=1e-12) → (Vector{T}, Bool)

Compute the stationary distribution d* satisfying d* = Λ d* via a sparse
pinned-pivot LU solve (zero dense rows) with zero-allocation power-iteration
warmup and fallback. Returns the distribution (non-negative, sums to 1) and a
`converged` flag (`true` iff ‖Λ d* − d*‖_∞ met `tol`).

# Arguments
- `Lambda::SparseMatrixCSC{T}` — transition matrix (columns sum to 1)
- `max_iter::Int` — maximum number of power iterations on fallback (default 10 000)
- `tol` — convergence tolerance on ‖d_{t+1} − d_t‖_∞ (default 1e-12)
"""
function _stationary_dist_young(Lambda::SparseMatrixCSC{T};
                                 max_iter::Int=10_000,
                                 tol::Real=1e-12) where {T<:AbstractFloat}
    N = size(Lambda, 1)
    N == 1 && return T[one(T)], true
    tol_T = T(tol)

    # Short zero-allocation power-iteration warmup to identify a high-mass
    # recurrent state `p = argmax(d)` (avoiding unreachable grid-ceiling states
    # where g[p] == 0) and solve tiny/fast-mixing chains outright.
    d = fill(one(T) / T(N), N)
    d_buf = Vector{T}(undef, N)
    n_warm = min(15, max_iter)
    for _ in 1:n_warm
        mul!(d_buf, Lambda, d)
        s = sum(d_buf)
        s > zero(T) && (d_buf ./= s)
        max_diff = zero(T)
        @inbounds for i in 1:N
            diff = abs(d_buf[i] - d[i])
            diff > max_diff && (max_diff = diff)
        end
        d, d_buf = d_buf, d
        if max_diff < tol_T
            return d, true
        end
    end

    # Sparse pinned-pivot LU solve: replace row `p` of (I - Λ) with e_p' (no
    # dense row N, no O(N^2) CSC insertion). Verify stationarity so reducible
    # chains with multiple communicating classes fall through cleanly to power
    # iteration.
    p = argmax(d)
    try
        M_pin = _build_pinned_transition_system(Lambda, p)
        F = lu(M_pin; check=false)
        if issuccess(F)
            rhs = zeros(T, N)
            rhs[p] = one(T)
            g = F \ rhs
            if all(isfinite, g)
                @inbounds for i in 1:N
                    g[i] < zero(T) && (g[i] = zero(T))
                end
                sg = sum(g)
                if sg > zero(T)
                    g ./= sg
                    mul!(d_buf, Lambda, g)
                    resid = zero(T)
                    @inbounds for i in 1:N
                        diff = abs(d_buf[i] - g[i])
                        diff > resid && (resid = diff)
                    end
                    if resid <= max(tol_T * T(100), T(1e-9))
                        # Polish once if slightly above tight tol_T
                        if resid > tol_T
                            s2 = sum(d_buf)
                            s2 > zero(T) && (d_buf ./= s2)
                            copyto!(g, d_buf)
                        end
                        return g, true
                    end
                end
            end
        end
    catch
        # Fall through to power iteration below
    end

    # Fallback: zero-allocation power iteration continuing from warmup state `d`.
    for _ in (n_warm + 1):max_iter
        mul!(d_buf, Lambda, d)
        s = sum(d_buf)
        s > zero(T) && (d_buf ./= s)
        max_diff = zero(T)
        @inbounds for i in 1:N
            diff = abs(d_buf[i] - d[i])
            diff > max_diff && (max_diff = diff)
        end
        d, d_buf = d_buf, d
        if max_diff < tol_T
            return d, true
        end
    end
    s_end = sum(d)
    s_end > zero(T) && (d ./= s_end)
    return d, false
end

# =============================================================================
# _forward_iterate — single-step distribution update
# =============================================================================

"""
    _forward_iterate(Lambda, d_old) → d_new

Advance the distribution one period: d_new = Λ d_old, then normalize to sum
to 1.

# Arguments
- `Lambda::SparseMatrixCSC{T}` — transition matrix (columns sum to 1)
- `d_old::Vector{T}` — current distribution (sums to 1)
"""
function _forward_iterate(Lambda::SparseMatrixCSC{T},
                           d_old::Vector{T}) where {T<:AbstractFloat}
    d_new = Lambda * d_old
    s = sum(d_new)
    if s > zero(T)
        d_new ./= s
    end
    return d_new
end

# =============================================================================
# _aggregate — integrate a variable over the distribution
# =============================================================================

"""
    _aggregate_labor(d, n_policy, income, grid) → L

Aggregate labor supply under the distribution `d`:

    L = Σ_j Σ_i  e_j · n(a_i, e_j) · d[(j-1)*n_a + i]     (efficiency units)
    N = Σ_j Σ_i        n(a_i, e_j) · d[(j-1)*n_a + i]     (raw hours)

`L` is what enters the production function; use `_aggregate_hours` for
the unweighted mean `N`. The two coincide only when every income state is 1.
"""
function _aggregate_labor(d::AbstractVector{T}, n_policy::AbstractMatrix{T},
                          income::IncomeProcess{T}, grid::HAGrid{T}) where {T<:AbstractFloat}
    n_a = grid.n_points[1]
    n_e = length(income.states)
    e_vals = income.states
    L = zero(T)
    @inbounds for j in 1:n_e
        offset = (j - 1) * n_a
        ej = e_vals[j]
        for i in 1:n_a
            L += ej * n_policy[i, j] * d[offset + i]
        end
    end
    return L
end

"""
    _aggregate_hours(d, n_policy, grid) → N

Mean hours `∫ n dμ` under the distribution `d` (no efficiency weighting).
"""
function _aggregate_hours(d::AbstractVector{T}, n_policy::AbstractMatrix{T},
                          grid::HAGrid{T}) where {T<:AbstractFloat}
    n_a = grid.n_points[1]
    n_e = div(length(d), n_a)
    N = zero(T)
    @inbounds for j in 1:n_e
        offset = (j - 1) * n_a
        for i in 1:n_a
            N += n_policy[i, j] * d[offset + i]
        end
    end
    return N
end

"""
    _aggregate(d, grid; var_index=1) → scalar

Compute the aggregate (mean) of asset dimension `var_index` under the
distribution `d`:

    X = Σ_j Σ_i  grid[var_index][i] × d[(j-1)*n_a + i]

# Arguments
- `d::Vector{T}` — distribution over (asset, income) states (length n_a × n_e)
- `grid::HAGrid{T}` — grid (one-asset)
- `var_index::Int` — which grid dimension to integrate (default 1)
"""
function _aggregate(d::Vector{T}, grid::HAGrid{T};
                     var_index::Int=1) where {T<:AbstractFloat}
    if grid.n_dims == 1
        a_grid = grid.grids[var_index]
        n_a = length(a_grid)
        N = length(d)
        n_e = div(N, n_a)

        agg = zero(T)
        @inbounds for j in 1:n_e
            offset = (j - 1) * n_a
            for i in 1:n_a
                agg += a_grid[i] * d[offset + i]
            end
        end
        return agg
    end
    n_b = grid.n_points[1]
    n_a = grid.n_points[2]
    n_e = grid.n_income
    length(d) == n_b * n_a * n_e || throw(DimensionMismatch(
        "_aggregate: distribution length $(length(d)) ≠ $n_b×$n_a×$n_e"))
    (1 <= var_index <= 2) || throw(ArgumentError(
        "_aggregate: var_index must be 1 (liquid) or 2 (illiquid), got $var_index"))
    g = grid.grids[var_index]
    agg = zero(T)
    @inbounds for je in 1:n_e, ia in 1:n_a, ib in 1:n_b
        x = var_index == 1 ? g[ib] : g[ia]
        agg += x * d[_ha_state_index(ib, ia, je, n_b, n_a)]
    end
    return agg
end
