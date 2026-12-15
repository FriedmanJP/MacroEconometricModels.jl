# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Mountford & Uhlig (2009) penalty function identification for SVAR.

Uses Nelder-Mead optimization over spherical coordinates to find the rotation
matrix Q that best satisfies sign restrictions, with zero restrictions enforced
as hard constraints via Gram-Schmidt orthogonalization.

Reference:
Mountford, A. & Uhlig, H. (2009). "What Are the Effects of Fiscal Policy Shocks?"
Journal of Applied Econometrics 24(6): 960–992.
"""


# =============================================================================
# Result Type
# =============================================================================

"""
    UhligSVARResult{T<:AbstractFloat}

Result from Mountford-Uhlig (2009) penalty function identification.

# Fields
- `Q::Matrix{T}`: Optimal rotation matrix
- `irf::Array{T,3}`: Impulse responses (horizon × n × n)
- `penalty::T`: Total penalty at optimum (lower is better)
- `shock_penalties::Vector{T}`: Per-shock penalty values
- `restrictions::SVARRestrictions`: The imposed restrictions
- `converged::Bool`: Whether all sign restrictions are satisfied
- `varnames::Vector{String}`: Variable names
- `shock_names::Vector{String}`: Structural shock names
- `id_status::IdentificationStatus`: RWZ rank/order diagnosis used at identification
"""
struct UhligSVARResult{T<:AbstractFloat}
    Q::Matrix{T}
    irf::Array{T,3}
    penalty::T
    shock_penalties::Vector{T}
    restrictions::SVARRestrictions
    converged::Bool
    varnames::Vector{String}
    shock_names::Vector{String}
    id_status::IdentificationStatus

    function UhligSVARResult{T}(
        Q, irf, penalty, shock_penalties, restrictions, converged,
        varnames::Vector{String}, shock_names::Vector{String},
        id_status::IdentificationStatus,
    ) where {T<:AbstractFloat}
        return new{T}(
            Matrix{T}(Q), Array{T,3}(irf), T(penalty), Vector{T}(shock_penalties),
            restrictions, converged, varnames, shock_names, id_status,
        )
    end
end

# =============================================================================
# Spherical Coordinate Helpers
# =============================================================================

"""
Convert (m-1) angles θ ∈ [0, 2π] to a unit vector in R^m using spherical coordinates.

For m=1, returns [1.0]. For m≥2, uses the standard hyperspherical parameterization:
  x_1 = cos(θ_1)
  x_k = cos(θ_k) * prod(sin(θ_j) for j=1:k-1),  k=2,...,m-1
  x_m = prod(sin(θ_j) for j=1:m-1)
"""
function _spherical_to_unit_vector(
    theta::AbstractVector{T}, m::Int,
) where {T<:AbstractFloat}
    m == 1 && return ones(T, 1)
    length(theta) == m - 1 || throw(DimensionMismatch(
        "_hypersphere_point: expected $(m - 1) angles for R^$m, got $(length(theta))."))

    x = zeros(T, m)
    x[1] = cos(theta[1])
    sin_prod = one(T)
    for k in 2:(m - 1)
        sin_prod *= sin(theta[k - 1])
        x[k] = cos(theta[k]) * sin_prod
    end
    sin_prod *= sin(theta[m - 1])
    x[m] = sin_prod
    return x
end

"""Deduplicate identical zero restrictions preserving order."""
function _uhlig_dedup_zeros(restrictions::SVARRestrictions)
    length(restrictions.zeros) <= 1 && return restrictions
    uz = unique(restrictions.zeros)
    length(uz) == length(restrictions.zeros) && return restrictions
    SVARRestrictions(restrictions.n_vars; zeros=uz, signs=restrictions.signs)
end

"""Canonicalize null-space basis columns so largest-magnitude entry is positive."""
function _canonicalize_basis!(N::Matrix{T}) where {T<:AbstractFloat}
    @inbounds for j in axes(N, 2)
        best_i = 1
        best_v = abs(N[1, j])
        for i in 2:size(N, 1)
            v = abs(N[i, j])
            if v > best_v
                best_v = v
                best_i = i
            end
        end
        if N[best_i, j] < zero(T)
            for i in axes(N, 1)
                N[i, j] = -N[i, j]
            end
        end
    end
    N
end

"""
Build column `shock_s` of Q from angle parameters, enforcing orthogonality to previous
columns `prev_cols` and zero restrictions via SVD null-space projection.
"""
function _uhlig_build_q_column(theta_j::AbstractVector{T}, shock_s::Int,
                               prev_cols::AbstractVector{Int}, Q_prev::Matrix{T},
                               restrictions::SVARRestrictions,
                               Phi::Vector{Matrix{T}},
                               L::LowerTriangular{T,<:AbstractMatrix{T}},
                               n::Int, free_dim::Int;
                               B=nothing, C1=nothing) where {T<:AbstractFloat}
    free_dim <= 0 && throw(IdentificationError(
        "Zero restrictions over-constrain shock $shock_s (n=$n, free_dim=$free_dim)",
    ))

    # Build constraint matrix: orthogonality to previously placed columns + zero restrictions
    constraint_rows = Vector{Vector{T}}()
    for pcol in prev_cols
        push!(constraint_rows, Vector{T}(@view Q_prev[:, pcol]))
    end

    ZF = _compute_ZF(restrictions, Phi, L, shock_s; B=B, C1=C1)
    for i in axes(ZF, 1)
        push!(constraint_rows, Vector{T}(ZF[i, :]))
    end

    # Find orthonormal null-space basis of exact width `free_dim`
    if isempty(constraint_rows)
        N = Matrix{T}(I, n, n)[:, (n - free_dim + 1):n]
    else
        C = reduce(vcat, [c' for c in constraint_rows])
        svd_result = svd(C; full=true)
        V = transpose(svd_result.Vt)
        s_max = isempty(svd_result.S) ? one(T) : maximum(svd_result.S)
        tol = max(size(C)...) * eps(T) * s_max
        rank_C = sum(svd_result.S .> tol)
        null_dim = n - rank_C
        null_dim < free_dim && throw(IdentificationError(
            "Zero restrictions over-constrain shock $shock_s (null_dim=$null_dim < free_dim=$free_dim)",
        ))
        # Take the last `free_dim` right singular vectors (guaranteed orthogonal to C
        # since rank_C <= n - free_dim, preventing DimensionMismatch on redundant zeros).
        N = Matrix{T}(V[:, (n - free_dim + 1):n])
        _canonicalize_basis!(N)
    end

    # Convert spherical coordinates to unit vector in free_dim space
    u = if free_dim == 1
        ones(T, 1)
    else
        _spherical_to_unit_vector(theta_j, free_dim)
    end

    q = N * u
    return q / norm(q)
end

function _uhlig_shock_schedule(n::Int, restrictions::SVARRestrictions,
                               eff_ranks::Union{Nothing,Vector{Int}}=nothing)
    r_dedup = _uhlig_dedup_zeros(restrictions)
    z_counts = eff_ranks === nothing ? _zeros_per_shock(r_dedup, n) : eff_ranks
    perm = sortperm(z_counts; rev=true)
    free_dims = Vector{Int}(undef, n)
    for k in 1:n
        s = perm[k]
        fd = n - (k - 1) - z_counts[s]
        fd <= 0 && throw(IdentificationError("Zero restrictions over-constrain shock $s"))
        free_dims[k] = fd
    end
    (r_dedup, perm, free_dims)
end

"""
Build full Q matrix from concatenated angle parameters.

Processes shocks in RWZ decreasing-restriction order so valid patterns (such as
textbook lower-triangular Cholesky `zero_restriction(1, 2)`) are supported.
Returns an n×n orthogonal matrix satisfying all zero restrictions.
"""
function _uhlig_build_Q(theta_all::AbstractVector{T}, restrictions::SVARRestrictions,
                        Phi::Vector{Matrix{T}}, L::LowerTriangular{T,<:AbstractMatrix{T}},
                        n::Int; B=nothing, C1=nothing,
                        eff_ranks::Union{Nothing,Vector{Int}}=nothing) where {T<:AbstractFloat}
    r_dedup, perm, free_dims = _uhlig_shock_schedule(n, restrictions, eff_ranks)
    Q = zeros(T, n, n)
    offset = 0

    for k in 1:n
        s = perm[k]
        fd = free_dims[k]
        n_angles = max(fd - 1, 0)
        theta_j = theta_all[(offset + 1):(offset + n_angles)]
        offset += n_angles

        Q[:, s] = _uhlig_build_q_column(
            theta_j, s, @view(perm[1:(k - 1)]), Q, r_dedup, Phi, L, n, fd;
            B=B, C1=C1,
        )
    end

    return Q
end

"""
Count total free angle parameters for the Uhlig penalty function optimization.
"""
function _uhlig_n_params(n::Int, restrictions::SVARRestrictions;
                         eff_ranks::Union{Nothing,Vector{Int}}=nothing)
    _, _, free_dims = _uhlig_shock_schedule(n, restrictions, eff_ranks)
    sum(fd -> max(fd - 1, 0), free_dims)
end

"""Uhlig's penalty is defined only for IRF sign restrictions."""
function _uhlig_assert_sign_only_rejections(restrictions::SVARRestrictions)
    bad = unique(typeof(s) for s in restrictions.signs if !(s isa SignRestriction))
    isempty(bad) && return nothing
    throw(ArgumentError(
        "identify_uhlig only evaluates SignRestriction; got $(join(string.(bad), ", ")). " *
        "Use identify_arias for elasticity, magnitude, FEVD, cumulative, and A₀/A₊ sign " *
        "restrictions. A₀/A₊ and long-run zeros remain valid null-space constraints.",
    ))
end

# =============================================================================
# Penalty Function
# =============================================================================

"""
Uhlig (2005) penalty function.

For each sign restriction, let `normalized` be the IRF in the required-sign
direction divided by the penalty scale `σ`, and `x = -normalized`
(so `x > 0` ⇔ the restriction is violated). Then

- weight 1 if satisfied (`x ≤ 0`): add `x` (small reward)
- weight `penalty_weight` (default 100) if violated (`x > 0`): add `penalty_weight * x`

Lower penalty is better. Minimization therefore makes violations prohibitively
expensive rather than rewarding large satisfied responses.

Reference: Uhlig (2005, JME 52, §3.3); Mountford & Uhlig (2009, JAE 24, §3).
"""
function _uhlig_penalty(theta_all::AbstractVector{T}, restrictions::SVARRestrictions,
                        Phi::Vector{Matrix{T}}, L::LowerTriangular{T,<:AbstractMatrix{T}},
                        model::VARModel{T}, horizon::Int, n::Int;
                        penalty_weight::Real=100, C1=nothing,
                        sigma::AbstractVector{T},
                        eff_ranks::Union{Nothing,Vector{Int}}=nothing) where {T<:AbstractFloat}
    pw = T(penalty_weight)
    # Guard: return large penalty for degenerate inputs
    any(isnan, theta_all) && return T(1e10)

    Q = try
        _uhlig_build_Q(theta_all, restrictions, Phi, L, n; B=model.B, C1=C1, eff_ranks=eff_ranks)
    catch err
        _is_rejectable_draw_error(err) || rethrow(err)
        return T(1e10)
    end

    # Optimize over all 2^n column sign orientations (searching both det(Q) > 0 and
    # det(Q) < 0, and eliminating SVD sign jumps on free_dim == 1 columns).
    return _uhlig_penalty_optimal_signs(
        Q, restrictions, Phi, L, horizon; penalty_weight=pw, sigma=sigma,
    )
end

"""Minimum penalty over all column sign flips Q * diag(±1) (preserves orthogonality & zeros)."""
function _uhlig_penalty_optimal_signs(
    Q::AbstractMatrix{T},
    restrictions::SVARRestrictions,
    Phi::Vector{Matrix{T}},
    L::LowerTriangular{T,<:AbstractMatrix{T}},
    horizon::Int;
    penalty_weight::Real=100,
    sigma::AbstractVector{T},
) where {T<:AbstractFloat}
    pw = T(penalty_weight)
    n = size(Q, 1)
    irf = structural_irf(Phi, L, Q, horizon)
    pen_plus = zeros(T, n)
    pen_minus = zeros(T, n)
    has_sign = falses(n)
    @inbounds for sr in restrictions.signs
        sr isa SignRestriction || continue
        s = sr.shock
        has_sign[s] = true
        response = irf[sr.horizon + 1, sr.variable, s]
        normalized = sr.sign * response / sigma[sr.variable]
        xp = -normalized
        pen_plus[s] += xp <= zero(T) ? xp : pw * xp
        xm = normalized
        pen_minus[s] += xm <= zero(T) ? xm : pw * xm
    end
    total = zero(T)
    @inbounds for s in 1:n
        has_sign[s] || continue
        total += min(pen_plus[s], pen_minus[s])
    end
    return total
end

"""Penalty scale vector σ for the Uhlig (2005) penalty function (§3.3, p. 10)."""
function _uhlig_scale(
    model::VARModel{T}, scale::Union{Symbol,AbstractVector{<:Real}},
) where {T<:AbstractFloat}
    n = nvars(model)
    if scale isa AbstractVector
        length(scale) == n || throw(ArgumentError(
            "custom Uhlig scale vector has length $(length(scale)), expected $n",
        ))
        s = Vector{T}(scale)
        all(x -> isfinite(x) && x > zero(T), s) || throw(ArgumentError(
            "custom Uhlig scale vector must be positive and finite",
        ))
        return s
    end
    s = scale::Symbol
    if s === :diff || s === :first_difference
        Y = model.Y
        size(Y, 1) >= 2 ||
            throw(ArgumentError("Uhlig scale :diff needs at least 2 observations"))
        d = Y[2:end, :] .- Y[1:(end - 1), :]
        return Vector{T}([max(T(Statistics.std(@view d[:, j])), eps(T)) for j in 1:n])
    elseif s === :residual || s === :sigma
        return Vector{T}([sqrt(max(model.Sigma[i, i], eps(T))) for i in 1:n])
    elseif s === :none || s === :unit
        return ones(T, n)
    else
        throw(ArgumentError(
            "unknown Uhlig scale :$s; use :diff, :residual, :none, or a length-$n vector",
        ))
    end
end

"""Penalty of a candidate rotation `Q` (Uhlig 2005 §3.3). Lower is better."""
function _uhlig_penalty_from_Q(
    Q::AbstractMatrix{T},
    restrictions::SVARRestrictions,
    Phi::Vector{Matrix{T}},
    L::LowerTriangular{T,<:AbstractMatrix{T}},
    model::VARModel{T},
    horizon::Int;
    penalty_weight::Real=100,
    sigma::AbstractVector{T},
) where {T<:AbstractFloat}
    pw = T(penalty_weight)
    n = size(Q, 1)
    irf = structural_irf(Phi, L, Q, horizon)
    total_penalty = zero(T)
    for sr in restrictions.signs
        sr isa SignRestriction || continue
        h_idx = sr.horizon + 1
        response = irf[h_idx, sr.variable, sr.shock]
        normalized = sr.sign * response / sigma[sr.variable]
        x = -normalized                    # >0 ⇔ violated
        total_penalty += x <= zero(T) ? x : pw * x
    end
    return total_penalty
end

"""
Flip columns of `Q` that have sign restrictions when the flip lowers the
penalty. Zero restrictions are homogeneous in the column, so a sign flip is
always free. This is required when a column is uniquely determined
(`free_dim == 1`): the SVD null-space basis has an arbitrary sign, and a
0-parameter Nelder–Mead run never evaluates the objective (reports 0.0).
"""
function _uhlig_sign_normalize(
    Q::AbstractMatrix{T},
    restrictions::SVARRestrictions,
    Phi::Vector{Matrix{T}},
    L::LowerTriangular{T,<:AbstractMatrix{T}},
    model::VARModel{T},
    horizon::Int;
    penalty_weight::Real=100,
    sigma::AbstractVector{T},
) where {T<:AbstractFloat}
    shocks = unique(Int[sr.shock for sr in restrictions.signs if sr isa SignRestriction])
    isempty(shocks) && return Matrix{T}(Q)
    Qbest = Matrix{T}(Q)
    for j in shocks
        pen0 = _uhlig_penalty_from_Q(
            Qbest, restrictions, Phi, L, model, horizon;
            penalty_weight=penalty_weight, sigma=sigma,
        )
        Qflip = copy(Qbest)
        Qflip[:, j] .*= -one(T)
        pen1 = _uhlig_penalty_from_Q(
            Qflip, restrictions, Phi, L, model, horizon;
            penalty_weight=penalty_weight, sigma=sigma,
        )
        if pen1 < pen0
            Qbest = Qflip
        end
    end
    return Qbest
end

"""
Compute per-shock penalty diagnostics.

Same `f(x)` as `_uhlig_penalty`: weight 1 if satisfied, `penalty_weight` if
violated. Lower is better.
"""
function _uhlig_shock_penalties(
    Q::Matrix{T},
    restrictions::SVARRestrictions,
    Phi::Vector{Matrix{T}},
    L::LowerTriangular{T,<:AbstractMatrix{T}},
    model::VARModel{T},
    horizon::Int;
    penalty_weight::Real=100,
    sigma::AbstractVector{T},
) where {T<:AbstractFloat}
    pw = T(penalty_weight)
    n = size(Q, 1)
    irf = structural_irf(Phi, L, Q, horizon)

    shock_penalties = zeros(T, n)
    for sr in restrictions.signs
        sr isa SignRestriction || continue
        h_idx = sr.horizon + 1
        response = irf[h_idx, sr.variable, sr.shock]
        normalized = sr.sign * response / sigma[sr.variable]
        x = -normalized
        shock_penalties[sr.shock] += x <= zero(T) ? x : pw * x
    end

    return shock_penalties
end

# =============================================================================
# Main Identification Function
# =============================================================================

"""
    identify_uhlig(model::VARModel{T}, restrictions::SVARRestrictions, horizon::Int;
        shock_names=nothing, n_starts=50, n_refine=10,
        max_iter_coarse=500, max_iter_fine=2000,
        tol_coarse=1e-4, tol_fine=1e-8, penalty_weight=100,
        scale=:diff, seed=nothing, rng=Random.default_rng()) -> UhligSVARResult{T}

Identify SVAR using Mountford & Uhlig (2009) penalty function approach.

Calls [`check_identification`](@ref) first; `:under` and non-drawable `:over`
throw [`IdentificationError`](@ref). A `:set` pattern still returns a point
(the penalty minimizer); [`report`](@ref) notes that the rotation is one
point in the identified set. The RWZ status is stored on the result so
`report` does not re-run the order-only checker.

Uses Nelder-Mead optimization over spherical coordinates to find the rotation
matrix ``Q`` that best satisfies sign restrictions, with zero restrictions
enforced as hard constraints via null-space projection.

The penalty is Uhlig (2005): `x = -normalized`, then `x` if satisfied and
`penalty_weight * x` if violated. Lower `penalty` is better. Responses are
normalized by the penalty scale `σ` (see `scale`): the default is the
per-variable standard deviation of first differences, exactly as in
Uhlig (2005, p. 10).

Columns that carry a sign restriction are sign-normalized after the search:
a column sign flip preserves linear zero restrictions, so the uniquely
determined (null-space dimension 1) case is pinned by the sign rather than
by the SVD basis orientation. The stored `penalty` is always recomputed from
the returned `Q`.

Rejection restrictions other than [`SignRestriction`](@ref) are not part of
the penalty or the `converged` flag; mixed containers throw `ArgumentError`.
Use [`identify_arias`](@ref) for elasticity, magnitude, FEVD, cumulative, and
``A_0``/``A_+`` signs. Linear zeros (finite IRF, long-run, ``A_0``, ``A_+``)
remain null-space constraints.

# Algorithm
1. Precompute MA coefficients and Cholesky factor ``L``
2. **Phase 1** (coarse): `n_starts` Nelder-Mead runs from random
   ``\\theta_0 \\in [0, 2\\pi]``
3. **Phase 2** (refinement): `n_refine` local re-optimizations from best solution
4. Build final ``Q``, compute IRFs, check convergence

# Keyword Arguments
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional length-`n` vector of structural shock names.
- `n_starts::Int=50`: Number of random starting points (Phase 1).
- `n_refine::Int=10`: Number of local refinements (Phase 2).
- `max_iter_coarse::Int=500`: Max iterations per Phase 1 run.
- `max_iter_fine::Int=2000`: Max iterations per Phase 2 run.
- `tol_coarse::T=T(1e-4)`: Convergence tolerance for Phase 1.
- `tol_fine::T=T(1e-8)`: Convergence tolerance for Phase 2.
- `penalty_weight::Real=100`: Multiplier on violated sign restrictions (Uhlig 2005).
- `scale::Union{Symbol,AbstractVector{<:Real}}=:diff`: Penalty normalization. `:diff`
  (`:first_difference`) uses `std` of first differences (Uhlig 2005);
  `:residual` (`:sigma`) uses residual std deviations (Mountford & Uhlig 2009);
  `:none` (`:unit`) uses ones; a length-`n` positive vector supplies custom scales.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for Phase 1 multi-start angles.

# Returns
- `UhligSVARResult{T}`: optimal rotation matrix, IRFs, penalty values, and convergence indicator.

# Examples
```julia
model = estimate_var(Y, 2)
restrictions = SVARRestrictions(3;
    zeros = [zero_restriction(3, 1)],
    signs = [sign_restriction(1, 1, :positive),
             sign_restriction(2, 1, :positive)]
)
result = identify_uhlig(model, restrictions, 20)
```

# References
- Mountford, A., & Uhlig, H. (2009). What Are the Effects of Fiscal Policy Shocks? *Journal of Applied Econometrics*, 24(6), 960–992.
- Uhlig, H. (2005). What Are the Effects of Monetary Policy on Output? Results from an Agnostic Identification Procedure. *Journal of Monetary Economics*, 52(2), 381–419.
"""
function identify_uhlig(model::VARModel{T}, restrictions::SVARRestrictions, horizon::Int;
                        shock_names::Union{Nothing,Vector{String}}=nothing,
                        n_starts::Int=50, n_refine::Int=10,
                        max_iter_coarse::Int=500, max_iter_fine::Int=2000,
                        tol_coarse::T=T(1e-4), tol_fine::T=T(1e-8),
                        penalty_weight::Real=100,
                        scale::Union{Symbol,AbstractVector{<:Real}}=:diff,
                        seed::Union{Integer,Nothing}=nothing,
                        rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    snames = shock_names !== nothing ? Vector{String}(shock_names) :
             _default_shock_names(restrictions.n_shocks)
    if length(snames) != restrictions.n_shocks
        throw(ArgumentError(
            "Length of shock_names ($(length(snames))) must match " *
            "n_shocks ($(restrictions.n_shocks))",
        ))
    end
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    restrictions.n_vars == n || throw(DimensionMismatch(
        "identify_uhlig: restriction dimension ($(restrictions.n_vars)) must match model variable count ($n)."))
    sig = _uhlig_scale(model, scale)

    # Need sign restrictions for penalty function
    any(s -> s isa SignRestriction, restrictions.signs) || throw(ArgumentError(
        "identify_uhlig requires at least one sign restriction",
    ))
    _uhlig_assert_sign_only_rejections(restrictions)
    r_work = _uhlig_dedup_zeros(restrictions)
    id_status = _assert_rwz_identified(r_work, model; rng=rng)
    eff_ranks = id_status.ranks

    # Determine required horizon for restrictions
    max_z = if isempty(r_work.zeros)
        0
    else
        maximum(_restriction_horizon(zr) for zr in r_work.zeros) + 1
    end
    max_s = if isempty(r_work.signs)
        0
    else
        maximum(_restriction_horizon(sr) for sr in r_work.signs) + 1
    end
    max_h = max(horizon, max_z, max_s)
    C1 = any(z -> z isa LongRunZeroRestriction, r_work.zeros) ?
         first(_long_run_multiplier(model.B, model.Sigma, n, model.p)) : nothing

    # Precompute MA coefficients and Cholesky factor
    Phi = ma_coefficients(model, max_h + 1)
    L = safe_cholesky(model.Sigma)

    # Count free parameters (using effective ranks to tolerate redundant zeros)
    n_params = _uhlig_n_params(n, r_work; eff_ranks=eff_ranks)

    pw = T(penalty_weight)

    # n_params == 0: every column is uniquely determined up to sign (null-space
    # dimension 1). Nelder–Mead on an empty θ reports minimum 0.0 without
    # evaluating the penalty (#814); skip the search and sign-normalize below.
    Q = if n_params == 0
        _uhlig_build_Q(T[], r_work, Phi, L, n; B=model.B, C1=C1, eff_ranks=eff_ranks)
    else
        obj = theta -> _uhlig_penalty(theta, r_work, Phi, L, model, max_h, n;
                                      penalty_weight=pw, C1=C1, sigma=sig, eff_ranks=eff_ranks)
        # =====================================================================
        # Phase 1: Coarse search from random starting points (multi-threaded)
        # =====================================================================
        results_phase1 = Vector{Tuple{T,Vector{T}}}(undef, n_starts)
        fill!(results_phase1, (T(Inf), zeros(T, n_params)))

        seeds1 = rand(rng, UInt64, n_starts)
        _parallel_for(n_starts; greedy=true) do i
            local_rng = Random.Xoshiro(seeds1[i])
            theta0 = rand(local_rng, T, n_params) .* T(2π)

            res = try
                _minimize_unconstrained(obj, theta0; method=:nelder_mead,
                                        iterations=max_iter_coarse, f_reltol=tol_coarse)
            catch err
                _is_rejectable_draw_error(err) ? nothing : rethrow(err)
            end

            if res !== nothing
                val = res.minimum
                if isfinite(val)
                    results_phase1[i] = (val, res.minimizer)
                end
            end
        end

        best_idx = argmin(first.(results_phase1))
        best_val, best_theta = results_phase1[best_idx]
        best_val == T(Inf) && throw(ConvergenceError(
            "identify_uhlig: optimization failed from all $(length(results_phase1)) starting points in Phase 1 — check restrictions or increase n_starts.";
            residual=Float64(best_val)))

        # =====================================================================
        # Phase 2: Local refinement from best solution (multi-threaded)
        # =====================================================================
        results_phase2 = Vector{Tuple{T,Vector{T}}}(undef, n_refine)
        fill!(results_phase2, (T(Inf), zeros(T, n_params)))
        best_theta_snap = copy(best_theta)

        seeds2 = rand(rng, UInt64, n_refine)
        _parallel_for(n_refine; greedy=true) do i
            local_rng = Random.Xoshiro(seeds2[i])
            theta0 = if i == 1
                copy(best_theta_snap)
            else
                best_theta_snap .+ T(0.01) .* randn(local_rng, T, n_params)
            end

            res = try
                _minimize_unconstrained(obj, theta0; method=:nelder_mead,
                                        iterations=max_iter_fine, f_reltol=tol_fine)
            catch err
                _is_rejectable_draw_error(err) ? nothing : rethrow(err)
            end

            if res !== nothing
                val = res.minimum
                if isfinite(val)
                    results_phase2[i] = (val, res.minimizer)
                end
            end
        end

        for (val, theta) in results_phase2
            if val < best_val
                best_val = val
                best_theta = theta
            end
        end
        _uhlig_build_Q(best_theta, r_work, Phi, L, n; B=model.B, C1=C1, eff_ranks=eff_ranks)
    end

    # =========================================================================
    # Build final result
    # =========================================================================
    Q = _uhlig_sign_normalize(
        Q, restrictions, Phi, L, model, max_h; penalty_weight=pw, sigma=sig,
    )
    best_val = _uhlig_penalty_from_Q(Q, restrictions, Phi, L, model, max_h;
                                     penalty_weight=pw, sigma=sig)
    irf_full = structural_irf(Phi, L, Q, max_h)

    # Check convergence: all sign restrictions satisfied?
    converged = _check_sign_restrictions(irf_full, restrictions)
    irf = irf_full[1:horizon, :, :]

    # Per-shock penalty diagnostics
    shock_penalties = _uhlig_shock_penalties(Q, restrictions, Phi, L, model, max_h;
                                             penalty_weight=pw, sigma=sig)

    return UhligSVARResult{T}(
        Q, irf, best_val, shock_penalties, restrictions, converged,
        copy(model.varnames), snames, id_status,
    )
end

# SID-17: a penalty-optimal rotation is a one-draw set. No fake bands.
median_target(r::UhligSVARResult) = (Q=r.Q, irf=r.irf, index=1)
function modal_model(r::UhligSVARResult; bandwidth::Union{Nothing,Real}=nothing)
    return (Q=r.Q, irf=r.irf, index=1)
end
function joint_band(::UhligSVARResult; kwargs...)
    throw(ArgumentError(
        "UhligSVARResult is a single penalty rotation; joint bands are not defined",
    ))
end
function sup_t_band(::UhligSVARResult; kwargs...)
    throw(ArgumentError(
        "UhligSVARResult is a single penalty rotation; sup-t bands are not defined",
    ))
end

"""
    structural_shocks(model, u::UhligSVARResult; quantiles=[0.16, 0.5, 0.84])

Point structural shocks of the penalty-optimal rotation, in the same NamedTuple
shape as the set-identified methods: `median`, `lower`, `upper`, and `quantiles`
are the unique path `structural_shocks(model, u.Q)`.
"""
function structural_shocks(
    model::VARModel{T}, u::UhligSVARResult{T};
    quantiles::AbstractVector{<:Real}=[0.16, 0.5, 0.84],
) where {T<:AbstractFloat}
    shocks = structural_shocks(model, u.Q)
    T_eff, n = size(shocks)
    nq = length(quantiles)
    qarr = Array{T}(undef, T_eff, n, nq)
    @inbounds for qi in 1:nq
        qarr[:, :, qi] = shocks
    end
    return (median=shocks, lower=shocks, upper=shocks, quantiles=qarr)
end
