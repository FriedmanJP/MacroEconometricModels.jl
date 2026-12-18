# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Winberry (2018) parametric-family representation of the cross-sectional
distribution.

The Young (2010) histogram carries one state per grid node, so a linearized
heterogeneous-agent model has `n_a × n_e` distribution states.  Winberry
instead approximates the asset density *within each income state* by an
exponential family pinned down by a handful of moments,

    g_j(a) ∝ exp( λ_{j,1} z + Σ_{i=2}^{n} λ_{j,i} (z^i − μ_{j,i}) ),
    z = (a − m_{j,1}) / sqrt(m_{j,2}),

so the distribution state collapses to the `n_e × n_moments` moment vector
`m`.  The `λ` that match a given moment vector solve a small strictly convex
problem, and the stationary distribution is the fixed point of the induced
law of motion on `m` rather than of the `N × N` histogram transition.

# References
- Winberry, T. (2018). A method for solving and estimating heterogeneous agent
  macro models. *Quantitative Economics*, 9(3), 1123–1151.
- Young, E. R. (2010). Solving the incomplete markets model with aggregate
  uncertainty using the Krusell–Smith algorithm and non-stochastic simulations.
  *Journal of Economic Dynamics and Control*, 34(1), 36–41.
"""

# =============================================================================
# Quadrature — composite Gauss–Legendre on the reference grid
# =============================================================================

"""
    _gauss_legendre(T, n) → (x, w)

`n`-point Gauss–Legendre nodes and weights on `[-1, 1]`, via the Golub–Welsch
eigendecomposition of the Legendre Jacobi matrix.  Exact for polynomials of
degree `≤ 2n − 1`.
"""
function _gauss_legendre(::Type{T}, n::Int) where {T<:AbstractFloat}
    n >= 1 || throw(ArgumentError(
        "Winberry quadrature: Gauss–Legendre node count n ($n) must be >= 1 — pass n >= 1."))
    n == 1 && return T[0], T[2]
    beta = T[k / sqrt(T(4 * k^2 - 1)) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(T, n), beta))
    x = F.values
    w = T(2) .* vec(F.vectors[1, :]) .^ 2
    return x, w
end

"""
    _composite_quadrature(edges, k) → (nodes, weights)

Composite Gauss–Legendre rule: a `k`-point rule on every subinterval
`[edges[s], edges[s+1]]`.  Using the *asset grid nodes* as the edges makes the
rule exact on the piecewise-linear savings policy and inherits the grid's own
curvature near the borrowing constraint, where the density is steepest.
"""
function _composite_quadrature(edges::AbstractVector{T}, k::Int) where {T<:AbstractFloat}
    length(edges) >= 2 || throw(ArgumentError(
        "Winberry quadrature: need at least 2 grid edges, got $(length(edges)) — supply a multi-point asset grid."))
    k >= 1 || throw(ArgumentError(
        "Winberry quadrature: segment node count k ($k) must be >= 1 — pass k >= 1."))
    x0, w0 = _gauss_legendre(T, k)
    m = length(edges) - 1
    nodes = Vector{T}(undef, m * k)
    weights = Vector{T}(undef, m * k)
    @inbounds for s in 1:m
        lo = edges[s]
        hi = edges[s + 1]
        half = (hi - lo) / T(2)
        mid = (hi + lo) / T(2)
        for q in 1:k
            idx = (s - 1) * k + q
            nodes[idx] = mid + half * x0[q]
            weights[idx] = half * w0[q]
        end
    end
    return nodes, weights
end

"""
    winberry_quadrature(grid; n_quad=4) → (nodes, weights)

Reference-grid quadrature for the parametric family on a one-asset
[`HAGrid`](@ref): a composite `n_quad`-point Gauss–Legendre rule whose segments
are the asset grid intervals.  Returns nodes and weights in *asset units*, so
`sum(weights)` is the width of the asset domain.
"""
function winberry_quadrature(grid::HAGrid{T}; n_quad::Int=4) where {T<:AbstractFloat}
    grid.n_dims == 1 || throw(ArgumentError(
        "winberry_quadrature: the parametric family is implemented for one-asset " *
        "grids only (got n_dims = $(grid.n_dims))."))
    return _composite_quadrature(grid.grids[1], n_quad)
end

# =============================================================================
# _winberry_basis — standardized polynomial basis
# =============================================================================

"""
    _winberry_basis(nodes, center, scale, mu) → B

Design matrix `B[k, i] = z_k^i − μ_i` with `z_k = (nodes[k] − center) / scale`.

The basis is *standardized* (location `center = m_1`, scale `sqrt(m_2)`) and
*centered on its own targets*, so the fitted `λ` are O(1) and the gradient of
the fit objective is exactly the vector of moment residuals.
"""
function _winberry_basis(nodes::AbstractVector{T}, center::T, scale::T,
                          mu::AbstractVector{T}) where {T<:AbstractFloat}
    nq = length(nodes)
    n = length(mu)
    B = Matrix{T}(undef, nq, n)
    @inbounds for k in 1:nq
        z = (nodes[k] - center) / scale
        zp = one(T)
        for i in 1:n
            zp *= z
            B[k, i] = zp - mu[i]
        end
    end
    return B
end

"""
    _standardized_targets(moments) → (center, scale, mu)

Split a centered-moment vector `m = (m_1, m_2, …, m_n)` — mean, variance, then
higher *central* moments — into the location `m_1`, the scale `sqrt(m_2)` and
the standardized targets `μ_i = m_i / m_2^{i/2}` (so `μ_1 = 0`, `μ_2 = 1`).
"""
function _standardized_targets(moments::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(moments)
    n >= 2 || throw(ArgumentError(
        "Winberry parametric family: need at least 2 moments (mean and variance), " *
        "got n_moments = $n."))
    moments[2] > zero(T) || throw(ArgumentError(
        "Winberry parametric family: the second moment must be a positive " *
        "variance (got $(moments[2]))."))
    center = moments[1]
    scale = sqrt(moments[2])
    mu = Vector{T}(undef, n)
    mu[1] = zero(T)
    mu[2] = one(T)
    @inbounds for i in 3:n
        mu[i] = moments[i] / scale^i
    end
    return center, scale, mu
end

# =============================================================================
# fit_parametric_density — convex moment solve for λ
# =============================================================================

"""
    fit_parametric_density(moments; bounds=nothing, nodes=nothing, weights=nothing,
                           n_segments=64, n_quad=5, max_iter=100, tol=1e-10,
                           lambda_init=nothing) → ParametricDensity{T}

Fit the Winberry (2018) exponential family whose moments equal `moments`.

`moments` is the vector of *centered* moments `(m_1, m_2, …, m_n)`: the mean,
the variance, and then the higher central moments.  At least two are required.
The fitted density on the reference interval is

    g(a) = exp( Σ_i λ_i (z^i − μ_i) − log_norm ),   z = (a − m_1) / sqrt(m_2),

which integrates to one and reproduces `moments` exactly at the solution.

# Algorithm
`λ` minimizes the strictly convex log-normalizer
`F(λ) = log ∫ exp(Σ_i λ_i (z^i − μ_i)) da`, whose gradient is
`∇_i F = E_g[z^i] − μ_i` — the moment residual itself — and whose Hessian is
`Cov_g(z^i, z^j)`.  Both are available in closed form for an exponential family,
so the Newton step uses the *exact* derivatives rather than an AD
approximation; `test_ha_dsge.jl` cross-checks them against
`ForwardDiff.gradient`/`ForwardDiff.hessian`.  Backtracking on `F` makes the
iteration globally convergent from the Gaussian warm start `λ = (0, −1/2, 0…)`.
The normalizer is evaluated in log space with the exponent maximum subtracted,
so a family that is sharply peaked at the borrowing constraint never overflows.

# Arguments
- `moments::AbstractVector` — target centered moments, length `n ≥ 2`

# Keyword Arguments
- `bounds::Union{Nothing,Tuple{Real,Real}}` — reference interval, used to build a
  default quadrature when `nodes`/`weights` are not supplied
- `nodes`, `weights` — explicit quadrature in asset units (e.g. from
  [`winberry_quadrature`](@ref)); both must be given together
- `n_segments::Int` — subintervals of the default rule built from `bounds` (default 64)
- `n_quad::Int` — Gauss–Legendre nodes per subinterval (default 5)
- `max_iter::Int` — maximum Newton iterations (default 100)
- `tol::Real` — convergence tolerance on the largest standardized moment residual,
  **relative to the target scale** `max(1, maximum(abs, μ))` (default 1e-10). The
  test is relative because an absolute one demands more precision the larger the
  moments are, which made `converged` platform-dependent on the ill-conditioned
  four-moment basis. A fit that reaches a stationary point the line search
  cannot improve on is also accepted, provided its residual is below
  `sqrt(eps(T))` relative — an infeasible fit stalls at an `O(1)` residual and is
  still reported as not converged.
- `lambda_init` — warm start for `λ` (default: the Gaussian `(0, −1/2, 0, …)`)

# Returns
A [`ParametricDensity`](@ref) carrying `lambda`, the target `moments`, the
location/scale, `log_norm`, and a `converged` flag with the attained `residual`
(the `λ` solve never reports success silently).

# References
- Winberry, T. (2018). A method for solving and estimating heterogeneous agent
  macro models. *Quantitative Economics*, 9(3), 1123–1151.
"""
function fit_parametric_density(moments::AbstractVector{<:Real};
                                 bounds::Union{Nothing,Tuple{Real,Real}}=nothing,
                                 nodes::Union{Nothing,AbstractVector}=nothing,
                                 weights::Union{Nothing,AbstractVector}=nothing,
                                 n_segments::Int=64, n_quad::Int=5,
                                 max_iter::Int=100, tol::Real=1e-10,
                                 lambda_init::Union{Nothing,AbstractVector}=nothing)
    T = float(eltype(moments))
    m = collect(T, moments)
    if nodes === nothing || weights === nothing
        bounds === nothing && throw(ArgumentError(
            "fit_parametric_density: supply either `bounds` or both `nodes` and " *
            "`weights` for the reference quadrature."))
        edges = collect(range(T(bounds[1]), T(bounds[2]); length=n_segments + 1))
        nd, wt = _composite_quadrature(edges, n_quad)
    else
        nd = collect(T, nodes)
        wt = collect(T, weights)
        length(nd) == length(wt) || throw(ArgumentError(
            "fit_parametric_density: `nodes` and `weights` must have equal length."))
    end
    return _fit_parametric_density(m, nd, wt; max_iter=max_iter, tol=T(tol),
                                   lambda_init=lambda_init)
end

# Core Newton solve. Kept separate from the keyword front end so the hot paths
# (the stationary fixed point and the linearization) can pass a pre-built
# quadrature and a warm start without re-allocating either.
function _fit_parametric_density(moments::Vector{T}, nodes::Vector{T},
                                  weights::Vector{T};
                                  max_iter::Int=100, tol::T=T(1e-10),
                                  lambda_init::Union{Nothing,AbstractVector}=nothing,
                                  n_recondition::Int=4) where {T<:AbstractFloat}
    center, scale, mu = _standardized_targets(moments)
    n = length(mu)
    B0 = _winberry_basis(nodes, center, scale, mu)

    lambda = if lambda_init === nothing
        lam = zeros(T, n)
        lam[2] = -T(0.5)          # Gaussian warm start: exp(−z²/2)
        lam
    else
        collect(T, lambda_init)
    end
    length(lambda) == n || throw(ArgumentError(
        "fit_parametric_density: lambda_init has length $(length(lambda)), expected $n."))

    # `resid` is the largest moment mismatch in standardized units, so testing it
    # against an ABSOLUTE `tol` implicitly demands more relative precision the larger
    # the targets are — and the targets grow exactly where the problem is hardest
    # (max|μ| = 1 for two or three moments, but 9 for the four-moment exponential
    # basis whose Hessian reaches cond ~1e8). That made `converged` depend on the
    # platform's arithmetic rather than on the fit: 4.1e-15 on 1.12/arm64 and
    # 6.5e-15 on 1.10/arm64 against a 1e-12 request, but above it on Windows (#514).
    # `tol` is therefore relative to the target scale.
    resid_scale = max(one(T), maximum(abs, mu))
    tol_eff = T(tol) * resid_scale
    # Floor for the stagnation test below: the best a gradient computed in floating
    # point can be expected to reach.
    floor_tol = sqrt(eps(T)) * resid_scale

    u = B0 * lambda
    Fval, p = _log_normalizer(u, weights)
    resid = maximum(abs, B0' * p)
    converged = resid <= tol_eff
    iters = 0

    for _ in 1:max(n_recondition, 1)
        converged && break
        # Whiten the monomial basis under the CURRENT density. The raw Hessian
        # Cov_g(z^i, z^j) is catastrophically conditioned once four moments are
        # carried — cond ≈ 1e8 on a calibrated Krusell–Smith grid, whose top asset
        # node sits 33 standard deviations above the mean, so z^4 spans 10^6 — and a
        # Newton step solved in those coordinates loses eight digits. `qr(√p ⊙ B).R`
        # gives `B̃ = B R⁻¹` orthonormal under `g`, so the Hessian starts at the
        # identity; going through the QR (not a Cholesky of the Gram matrix) never
        # squares the condition number. `λ = R⁻¹ λ̃` is an exact linear
        # reparameterization, so the fitted density is unchanged (#356/T257).
        Rf = _whitening_factor(B0, p, n)
        B, Rf = try
            Bt = Matrix{T}(B0 / Rf)
            all(isfinite, Bt) ? (Bt, Rf) : (copy(B0), Matrix{T}(I, n, n))
        catch
            (copy(B0), Matrix{T}(I, n, n))
        end
        lam = Rf * lambda
        u = B * lam
        Fval, p = _log_normalizer(u, weights)
        grad = B' * p
        lam_new = similar(lam)

        for _ in 1:max_iter
            iters += 1
            # Hessian = Cov_g(b̃): PSD by construction, so a jittered Cholesky solve
            # is both cheaper and better conditioned than a general inverse.
            H = B' * (B .* p)
            H .-= grad * grad'
            step = _psd_solve(H, grad)
            # The Newton direction must descend; fall back to steepest descent if a
            # numerically semidefinite Hessian produces a non-descent step.
            slope = -dot(grad, step)
            if !(slope < zero(T)) || !all(isfinite, step)
                step = copy(grad)
                slope = -dot(grad, step)
            end
            t = one(T)
            accepted = false
            local F_new, p_new
            for _ in 1:60
                @. lam_new = lam - t * step
                u = B * lam_new
                F_new, p_new = _log_normalizer(u, weights)
                if isfinite(F_new) && F_new <= Fval + T(1e-4) * t * slope
                    accepted = true
                    break
                end
                t /= T(2)
            end
            # The line search failing means a stationary point of a strictly convex
            # objective: no further descent exists at this precision. Judged against
            # the arithmetic floor after the loop, together with the iteration-limit
            # exit, which lands in exactly the same place.
            accepted || break
            lam .= lam_new
            Fval = F_new
            p = p_new
            grad = B' * p
            # Report the residual in the ORIGINAL standardized-moment units
            # (∇ = Rᵀ ∇̃), so `tol` always means "largest moment mismatch".
            resid = maximum(abs, transpose(Rf) * grad)
            if resid <= tol_eff
                converged = true
                break
            end
        end
        lambda = Rf \ lam
    end

    # Arithmetic floor. Below `sqrt(eps)` relative to the target scale the residual
    # is floating-point noise in the gradient, not a mismatch the solve could act
    # on, so `tol` is not meaningful there and demanding it tests the hardware. A
    # fit that reaches this floor is converged however the loop ended — line-search
    # stall or iteration limit. An infeasible or under-iterated fit stalls at an
    # O(1) residual and still reports `converged = false` (#514).
    if !converged && resid <= floor_tol
        converged = true
    end

    # log_norm is in ASSET units: g(a) = exp(Σ λ_i (z^i − μ_i) − log_norm) with
    # ∫ g da = 1 over the reference interval.
    u = B0 * lambda
    umax = maximum(u)
    log_norm = umax + log(sum(weights .* exp.(u .- umax)))
    return ParametricDensity{T}(lambda, copy(moments), center, scale, log_norm,
                                converged, iters, resid)
end

"""
    _whitening_factor(B, p, n) → R

Upper-triangular `R` such that `B R⁻¹` is orthonormal under the node
probabilities `p`, from the QR factorization of the weighted design matrix
`√p ⊙ B`.  Falls back to the identity when the factor is singular or
non-finite (a degenerate density), which simply leaves the basis unwhitened.
"""
function _whitening_factor(B::AbstractMatrix{T}, p::AbstractVector{T},
                            n::Int) where {T<:AbstractFloat}
    try
        R = Matrix{T}(qr(sqrt.(p) .* B).R)
        d = abs.(diag(R))
        (all(isfinite, R) && minimum(d) > eps(T) * max(maximum(d), one(T))) ||
            return Matrix{T}(I, n, n)
        return R
    catch
        return Matrix{T}(I, n, n)
    end
end

"""
    _log_normalizer(u, weights) → (F, p)

Stable log-normalizer `F = log Σ_k w_k e^{u_k}` and the induced node
probabilities `p_k = w_k e^{u_k} / Σ w e^u` (which sum to one).  The exponent
maximum is subtracted before exponentiating, so an exponential family peaked at
the borrowing constraint never overflows.
"""
function _log_normalizer(u::AbstractVector{T}, weights::AbstractVector{T}) where {T<:AbstractFloat}
    umax = maximum(u)
    p = weights .* exp.(u .- umax)
    s = sum(p)
    F = umax + log(s)
    s > zero(T) && (p ./= s)
    return F, p
end

"""
    _psd_solve(H, g) → H \\ g

Solve a positive-semidefinite system by Cholesky with automatic jitter,
falling back to `robust_inv` when even the jittered factorization fails.  The
Winberry Hessian `Cov_g(z^i, z^j)` is badly conditioned whenever the reference
interval is wide relative to the dispersion of the density.
"""
function _psd_solve(H::AbstractMatrix{T}, g::AbstractVector{T}) where {T<:AbstractFloat}
    try
        L, _ = safe_cholesky_jitter(H; silent=true)
        return L' \ (L \ g)
    catch
        return Matrix{T}(robust_inv(Symmetric(H); silent=true)) * g
    end
end

function _psd_solve(H::AbstractMatrix{T}, G::AbstractMatrix{T}) where {T<:AbstractFloat}
    try
        L, _ = safe_cholesky_jitter(H; silent=true)
        return L' \ (L \ G)
    catch
        return Matrix{T}(robust_inv(Symmetric(H); silent=true)) * G
    end
end

# =============================================================================
# Density evaluation and the inverse (λ → moments) map
# =============================================================================

"""
    parametric_density(pd::ParametricDensity, a) → T

Evaluate the fitted density at asset level `a`.  Values outside the reference
interval used for the fit are *not* clipped — the caller is responsible for
staying inside `bounds`, exactly as the underlying quadrature is.
"""
function parametric_density(pd::ParametricDensity{T}, a::Real) where {T<:AbstractFloat}
    z = (T(a) - pd.center) / pd.scale
    n = length(pd.lambda)
    mu = _implied_mu(pd)
    u = zero(T)
    zp = one(T)
    @inbounds for i in 1:n
        zp *= z
        u += pd.lambda[i] * (zp - mu[i])
    end
    return exp(u - pd.log_norm)
end

# Standardized targets implied by the stored (moments, scale) pair.
function _implied_mu(pd::ParametricDensity{T}) where {T<:AbstractFloat}
    n = length(pd.lambda)
    mu = Vector{T}(undef, n)
    mu[1] = zero(T)
    mu[2] = one(T)
    @inbounds for i in 3:n
        mu[i] = pd.moments[i] / pd.scale^i
    end
    return mu
end

"""
    parametric_moments(pd::ParametricDensity, nodes, weights) → Vector{T}

Centered moments *implied by* the fitted `λ` — the inverse of the
[`fit_parametric_density`](@ref) map.  Computed in two passes (mean first, then
central moments about it) so no raw power sums are formed and no cancellation
occurs at the scale of `E[a^4]`.

Returns `(m_1, m_2, …, m_n)` on the same convention as the fit targets; at a
converged fit it reproduces `pd.moments` to the fit tolerance.
"""
function parametric_moments(pd::ParametricDensity{T}, nodes::AbstractVector{T},
                             weights::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(pd.lambda)
    mu = _implied_mu(pd)
    nq = length(nodes)
    u = Vector{T}(undef, nq)
    @inbounds for k in 1:nq
        z = (nodes[k] - pd.center) / pd.scale
        acc = zero(T)
        zp = one(T)
        for i in 1:n
            zp *= z
            acc += pd.lambda[i] * (zp - mu[i])
        end
        u[k] = acc
    end
    _, p = _log_normalizer(u, weights)
    return _central_moments(nodes, p, n)
end

"""
    _central_moments(x, p, n) → Vector{T}

Mean and central moments 2…`n` of the discrete measure `p` on support `x`
(`p` sums to one).  Two passes: the mean, then the powers of the deviations.
"""
function _central_moments(x::AbstractVector{T}, p::AbstractVector{T},
                           n::Int) where {T<:AbstractFloat}
    out = zeros(T, n)
    m1 = zero(T)
    @inbounds for k in eachindex(x)
        m1 += p[k] * x[k]
    end
    out[1] = m1
    @inbounds for k in eachindex(x)
        dev = x[k] - m1
        dp = dev
        for i in 2:n
            dp *= dev
            out[i] += p[k] * dp
        end
    end
    return out
end

# =============================================================================
# Histogram ↔ moments
# =============================================================================

"""
    winberry_moments(distribution, grid; n_moments=3) -> (Matrix{T}, Vector{T})

Compute per-income-state centered moments of a Young (2010) histogram.

# Arguments
- `distribution::AbstractArray{T}`: `n_a × n_e` stationary histogram (or its flattened `n_a * n_e` vector).
- `grid::HAGrid{T}`: one-asset heterogeneous-agent grid.

# Keyword Arguments
- `n_moments::Int=3`: number of moments per income state (`n_moments >= 2`; mean and central moments `2..n_moments`).

# Returns
- `(moments::Matrix{T}, mass::Vector{T})`: `n_e × n_moments` matrix whose row `j` holds `(m_1, m_2, …, m_n)` of the asset density conditional on income state `j`, together with the length-`n_e` income-state mass vector.
"""
function winberry_moments(distribution::AbstractArray{T}, grid::HAGrid{T};
                           n_moments::Int=3) where {T<:AbstractFloat}
    n_moments >= 2 || throw(ArgumentError(
        "winberry_moments: need at least 2 moments (mean and variance), got $n_moments."))
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    d = reshape(collect(T, vec(distribution)), n_a, :)
    n_e = size(d, 2)
    M = zeros(T, n_e, n_moments)
    mass = zeros(T, n_e)
    @inbounds for j in 1:n_e
        mj = sum(view(d, :, j))
        mass[j] = mj
        if mj <= zero(T)
            M[j, 2] = one(T)          # degenerate state: unit-variance placeholder
            continue
        end
        p = view(d, :, j) ./ mj
        M[j, :] .= _central_moments(a_grid, p, n_moments)
        # A histogram concentrated on a single node has zero variance, which the
        # exponential family cannot represent. Floor it at the finest grid step so
        # the fit stays well posed instead of dividing by zero in the standardization.
        if M[j, 2] <= zero(T)
            M[j, 2] = (a_grid[2] - a_grid[1])^2
        end
    end
    return M, mass
end

"""
    winberry_moments_with_atom(distribution, grid; n_moments=3)
        -> (M_int::Matrix{T}, mass::Vector{T}, atom::Vector{T})

Decompose a Young (2010) histogram into an explicit point-mass atom `atom[j]`
at the borrowing constraint `a_min = grid.grids[1][1]` plus the centered moments
`M_int[j, 1:n_moments]` of the smooth interior distribution on `grid.grids[1][2:end]`
(Winberry 2018; Algan, Allais & Den Haan 2008).

For each income state `j` with total ergodic mass `mass[j]`:
- `atom[j] = d[1, j] / mass[j]` is the conditional probability mass pinned at `a_min`.
- `1 - atom[j]` is the conditional interior mass, whose centered moments are stored
  in `M_int[j, :]`.

Total conditional mean assets equal `atom[j] * a_min + (1 - atom[j]) * M_int[j, 1]`.

# Arguments
- `distribution::AbstractArray{T}`: stationary Young histogram (matrix or flat vector).
- `grid::HAGrid{T}`: one-asset heterogeneous-agent grid.

# Keyword Arguments
- `n_moments::Int=3`: number of smooth interior moments to extract per income state (`>= 2`).
"""
function winberry_moments_with_atom(distribution::AbstractArray{T}, grid::HAGrid{T};
                                    n_moments::Int=3) where {T<:AbstractFloat}
    n_moments >= 2 || throw(ArgumentError(
        "winberry_moments_with_atom: need at least 2 moments (mean and variance), got $n_moments."))
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_a >= 2 || throw(ArgumentError(
        "winberry_moments_with_atom: asset grid must have at least 2 points, got $n_a."))
    d = reshape(collect(T, vec(distribution)), n_a, :)
    n_e = size(d, 2)
    M_int = zeros(T, n_e, n_moments)
    mass = zeros(T, n_e)
    atom = zeros(T, n_e)
    var_floor = (a_grid[2] - a_grid[1])^2
    a_int = view(a_grid, 2:n_a)
    @inbounds for j in 1:n_e
        mj = sum(view(d, :, j))
        mass[j] = mj
        if mj <= zero(T)
            M_int[j, 1] = a_grid[2]
            M_int[j, 2] = max(var_floor, one(T))
            continue
        end
        d0 = max(d[1, j], zero(T))
        aj = clamp(d0 / mj, zero(T), one(T))
        q_mass = sum(view(d, 2:n_a, j))
        if q_mass <= T(1e-12) * mj
            atom[j] = min(aj, one(T) - T(1e-6))
            M_int[j, 1] = a_grid[2]
            M_int[j, 2] = max(var_floor, eps(T))
            continue
        end
        atom[j] = aj
        p_int = view(d, 2:n_a, j) ./ q_mass
        M_int[j, :] .= _central_moments(a_int, p_int, n_moments)
        if M_int[j, 2] <= zero(T)
            M_int[j, 2] = max(var_floor, eps(T))
        end
    end
    return M_int, mass, atom
end

"""
    winberry_histogram(family::WinberryFamily{T}, grid::HAGrid{T}; n_quad=4) -> Vector{T}

Histogram representation of a fitted parametric family: the mass the family
assigns to each `(asset, income)` node of `grid`, on the same
`(j-1)·n_a + i` index convention as the Young distribution.

Cell boundaries are the midpoints between adjacent asset nodes (clipped to the
grid bounds), and each cell mass is an exact composite Gauss–Legendre integral
of the density over its cell, so the result sums to one by construction. This
makes a parametric solution plottable and comparable, node by node, against a
Young histogram.

# Arguments
- `family::WinberryFamily{T}`: fitted per-income-state parametric asset density family.
- `grid::HAGrid{T}`: one-asset heterogeneous-agent grid.

# Keyword Arguments
- `n_quad::Int=4`: Gauss–Legendre quadrature nodes per histogram cell.
- `atom::Union{Nothing,AbstractVector}=nothing`: optional per-income-state point-mass
  weights pinned at the borrowing constraint `a_min`.

# Returns
- `Vector{T}`: normalized length-`n_a * n_e` histogram weights summing to one.
"""
function winberry_histogram(family::WinberryFamily{T}, grid::HAGrid{T};
                             n_quad::Int=4,
                             atom::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = length(family.densities)
    if atom !== nothing
        length(atom) == n_e || throw(DimensionMismatch(
            "winberry_histogram: atom vector has length $(length(atom)), expected $n_e."))
    end
    edges = _cell_edges(a_grid, family.bounds)
    nodes, weights = _composite_quadrature(edges, n_quad)
    out = zeros(T, n_a * n_e)
    @inbounds for j in 1:n_e
        pd = family.densities[j]
        cell = zeros(T, n_a)
        for s in 1:n_a
            acc = zero(T)
            for q in 1:n_quad
                idx = (s - 1) * n_quad + q
                acc += weights[idx] * parametric_density(pd, nodes[idx])
            end
            cell[s] = max(acc, zero(T))
        end
        tot = sum(cell)
        if atom === nothing
            tot > zero(T) && (cell .*= family.mass[j] / tot)
        else
            aj = clamp(T(atom[j]), zero(T), one(T))
            qj = one(T) - aj
            if tot > zero(T)
                cell .*= qj / tot
            end
            cell[1] += aj
            cell .*= family.mass[j]
        end
        out[((j - 1) * n_a + 1):(j * n_a)] .= cell
    end
    s = sum(out)
    s > zero(T) && (out ./= s)
    return out
end

# Midpoint cell edges for the histogram representation: n_a cells, edges[1] and
# edges[end] pinned to the reference bounds so no mass escapes the domain.
function _cell_edges(a_grid::AbstractVector{T}, bounds::Tuple{T,T}) where {T<:AbstractFloat}
    n_a = length(a_grid)
    edges = Vector{T}(undef, n_a + 1)
    edges[1] = bounds[1]
    edges[end] = bounds[2]
    @inbounds for i in 1:(n_a - 1)
        edges[i + 1] = (a_grid[i] + a_grid[i + 1]) / T(2)
    end
    return edges
end

# =============================================================================
# fit_winberry — fit the family to a histogram or a moment matrix
# =============================================================================

"""
    estimate_winberry(distribution, grid; n_moments=3, n_quad=4, kwargs...) → WinberryFamily{T}
    estimate_winberry(ss::HASteadyState; n_moments=3, kwargs...) → WinberryFamily{T}

Fit the Winberry (2018) parametric family to a Young histogram — one
exponential-family density per income state, matching that state's first
`n_moments` centered moments.

# Keyword Arguments
- `n_moments::Int` — moments carried per income state (default 3: mean,
  variance, third central moment)
- `n_quad::Int` — Gauss–Legendre nodes per asset-grid interval (default 4)
- `max_iter`, `tol` — forwarded to [`fit_parametric_density`](@ref)

The returned family's `converged` field is `true` only if *every* income
state's `λ` solve converged.
- `block`: optional `Symbol` naming the target `@agent` block in a multi-agent `Economy` (`nothing` selects the unique agent block).
"""
function estimate_winberry(distribution::AbstractArray{T}, grid::HAGrid{T};
                       n_moments::Int=3, n_quad::Int=4,
                       max_iter::Int=100, tol::Real=1e-10) where {T<:AbstractFloat}
    M, mass = winberry_moments(distribution, grid; n_moments=n_moments)
    nodes, weights = winberry_quadrature(grid; n_quad=n_quad)
    return _build_family(M, mass, nodes, weights, grid;
                         max_iter=max_iter, tol=T(tol))
end

estimate_winberry(ss::HASteadyState{T}; kwargs...) where {T<:AbstractFloat} =
    estimate_winberry(ss.distribution, ss.grid; kwargs...)

# Assemble a WinberryFamily from a moment matrix (n_e × n_moments), fitting each
# income state's λ. `lambda_warm` re-uses the previous solve as a starting point,
# which is what makes the stationary fixed point and the finite-difference
# Jacobian affordable.
function _build_family(M::AbstractMatrix{T}, mass::AbstractVector{T},
                        nodes::Vector{T}, weights::Vector{T}, grid::HAGrid{T};
                        max_iter::Int=100, tol::T=T(1e-10),
                        lambda_warm::Union{Nothing,Vector{Vector{T}}}=nothing
                        ) where {T<:AbstractFloat}
    n_e = size(M, 1)
    dens = Vector{ParametricDensity{T}}(undef, n_e)
    all_ok = true
    for j in 1:n_e
        warm = lambda_warm === nothing ? nothing : lambda_warm[j]
        pd = _fit_parametric_density(collect(T, view(M, j, :)), nodes, weights;
                                     max_iter=max_iter, tol=tol, lambda_init=warm)
        dens[j] = pd
        all_ok &= pd.converged
    end
    bounds = (grid.grids[1][1], grid.grids[1][end])
    return WinberryFamily{T}(dens, collect(T, mass), size(M, 2), nodes, weights,
                             bounds, all_ok)
end

# Node probabilities of a fitted density on the family's own quadrature.
function _density_weights(pd::ParametricDensity{T}, nodes::Vector{T},
                           weights::Vector{T}) where {T<:AbstractFloat}
    n = length(pd.lambda)
    mu = _implied_mu(pd)
    u = Vector{T}(undef, length(nodes))
    @inbounds for k in eachindex(nodes)
        z = (nodes[k] - pd.center) / pd.scale
        acc = zero(T)
        zp = one(T)
        for i in 1:n
            zp *= z
            acc += pd.lambda[i] * (zp - mu[i])
        end
        u[k] = acc
    end
    _, p = _log_normalizer(u, weights)
    return p
end

# =============================================================================
# Analytic exponential-family Fisher-information derivatives
# =============================================================================

"""
    _winberry_preinterp_policy(a_pol, a_grid, nodes) → (A_pre, a0_pre)

Pre-interpolate the savings policy `a_pol` (`n_a × n_e`) at all quadrature
`nodes` once, clamping to `[a_grid[1], a_grid[end]]`. `a0_pre[j]` holds the
clamped policy evaluated at the borrowing limit `a_grid[1]`.
"""
function _winberry_preinterp_policy(a_pol::AbstractMatrix{T},
                                    a_grid::AbstractVector{T},
                                    nodes::AbstractVector{T}) where {T<:AbstractFloat}
    lo, hi = a_grid[1], a_grid[end]
    nq = length(nodes)
    n_e = size(a_pol, 2)
    A_pre = Matrix{T}(undef, nq, n_e)
    a0_pre = Vector{T}(undef, n_e)
    @inbounds for j in 1:n_e
        pol = view(a_pol, :, j)
        a0_pre[j] = clamp(pol[1], lo, hi)
        for k in 1:nq
            A_pre[k, j] = clamp(_linear_interp(a_grid, pol, nodes[k]), lo, hi)
        end
    end
    return A_pre, a0_pre
end

"""
    _winberry_prob_derivs(nodes, p, center, scale, mu) → D

Exact analytic derivative `D[k, r] = ∂p_k / ∂x_r` (`nq × n_m`) of the fitted
exponential-family node probabilities `p` with respect to the standardized
centered-moment state `x_r = (m_r - m̄_r) / scale^r`.

Uses thin QR whitening of `W = √p ⊙ (B - E_p[B])` so the Fisher information
matrix `H = W'W` is never formed explicitly (avoiding squaring `cond(W)`),
together with the exact lower-triangular moving-mean Jacobian `S⁻¹` for central
moments `i ≥ 3`. Every column sums to zero to machine precision (`1' D = 0`).
"""
function _winberry_prob_derivs(nodes::AbstractVector{T}, p::AbstractVector{T},
                               center::T, scale::T,
                               mu::AbstractVector{T}) where {T<:AbstractFloat}
    nq = length(nodes)
    n = length(mu)
    B = _winberry_basis(nodes, center, scale, mu)
    b_bar = transpose(B) * p
    dB = B .- transpose(b_bar)

    # S_inv maps ∂/∂x (centered moments) to ∂/∂(raw standardized moments about fixed center):
    #   ∂x_i / ∂λ = H_{i,:} - i · E_p[z^{i-1}] · H_{1,:}  (i ≥ 3)  ⇒  S⁻¹_{i,1} = +i · E_p[z^{i-1}].
    S_inv = Matrix{T}(I, n, n)
    @inbounds for i in 3:n
        S_inv[i, 1] = T(i) * (b_bar[i - 1] + mu[i - 1])
    end

    sqrt_p = sqrt.(max.(p, zero(T)))
    if nq >= n
        W = sqrt_p .* dB
        try
            F = qr(W)
            R = Matrix{T}(F.R)
            dR = abs.(diag(R))
            if all(isfinite, R) && minimum(dR) > eps(T) * max(maximum(dR), one(T))
                Y = UpperTriangular(R)' \ S_inv
                Q_thin = Matrix{T}(F.Q)
                D = sqrt_p .* (Q_thin * Y)
                if all(isfinite, D)
                    return D
                end
            end
        catch
        end
    end

    H = transpose(dB) * (dB .* p)
    lam_dx = _psd_solve(H, S_inv)
    return (dB .* p) * lam_dx
end

"""
    _winberry_cell_prob_derivs(nodes_main, p_main, nodes_cell, p_cell, center, scale, mu) → D_cell

Exact analytic derivative `∂p_cell / ∂x` of cell-quadrature probabilities `p_cell`
when the natural parameters `λ` are pinned by the main quadrature `(nodes_main, p_main)`.
Uses thin QR of `W_main` so `H_main` is never squared, and guarantees `sum(D_cell; dims=1) == 0`.
"""
function _winberry_cell_prob_derivs(nodes_main::AbstractVector{T}, p_main::AbstractVector{T},
                                    nodes_cell::AbstractVector{T}, p_cell::AbstractVector{T},
                                    center::T, scale::T,
                                    mu::AbstractVector{T}) where {T<:AbstractFloat}
    nq = length(nodes_main)
    n = length(mu)
    B_m = _winberry_basis(nodes_main, center, scale, mu)
    b_bar_m = transpose(B_m) * p_main
    dB_m = B_m .- transpose(b_bar_m)

    B_c = _winberry_basis(nodes_cell, center, scale, mu)
    b_bar_c = transpose(B_c) * p_cell
    dB_c = B_c .- transpose(b_bar_c)

    S_inv = Matrix{T}(I, n, n)
    @inbounds for i in 3:n
        S_inv[i, 1] = T(i) * (b_bar_m[i - 1] + mu[i - 1])
    end

    if nq >= n
        W_m = sqrt.(max.(p_main, zero(T))) .* dB_m
        try
            F = qr(W_m)
            R = Matrix{T}(F.R)
            dR = abs.(diag(R))
            if all(isfinite, R) && minimum(dR) > eps(T) * max(maximum(dR), one(T))
                U_R = UpperTriangular(R)
                Y = U_R' \ S_inv
                Z_c = dB_c / U_R
                D_c = p_cell .* (Z_c * Y)
                if all(isfinite, D_c)
                    return D_c
                end
            end
        catch
        end
    end

    H_m = transpose(dB_m) * (dB_m .* p_main)
    lam_dx = _psd_solve(H_m, S_inv)
    return (dB_c .* p_cell) * lam_dx
end

"""
    _winberry_analytic_JM(M, mass, A_pre, P_mat, M_next, nodes, income, s_scale) → J_M

Exact analytic Jacobian `J_M = ∂x'/∂x` (`(n_e·n_m) × (n_e·n_m)`) of the smooth
Winberry moment law of motion in standardized coordinates, computed via the
exact exponential-family Fisher-information derivatives [`_winberry_prob_derivs`](@ref)
with zero finite differences and zero Newton re-fits.
"""
function _winberry_analytic_JM(M::AbstractMatrix{T}, mass::AbstractVector{T},
                               A_pre::AbstractMatrix{T}, P_mat::AbstractMatrix{T},
                               M_next::AbstractMatrix{T}, nodes::AbstractVector{T},
                               income::IncomeProcess{T},
                               s_scale::AbstractVector{T}) where {T<:AbstractFloat}
    n_e, n_m = size(M)
    nq = length(nodes)
    n_dist = n_e * n_m
    Pi = income.transition
    mass_next = transpose(Pi) * mass
    J = zeros(T, n_dist, n_dist)

    D_list = Vector{Matrix{T}}(undef, n_e)
    for j in 1:n_e
        center, scale, mu = _standardized_targets(collect(T, view(M, j, :)))
        D_list[j] = _winberry_prob_derivs(nodes, view(P_mat, :, j), center, scale, mu)
    end

    dm1_col = zeros(T, n_m)
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && continue
        m1_p = M_next[jp, 1]
        s_jp = s_scale[jp]
        for j in 1:n_e
            w = Pi[j, jp] * mass[j] / mass_next[jp]
            w <= zero(T) && continue
            Dj = D_list[j]
            # Row i = 1: ∂m'_{jp,1} / ∂x_{j,r}
            for r in 1:n_m
                acc = zero(T)
                for k in 1:nq
                    acc += A_pre[k, j] * Dj[k, r]
                end
                dm1 = w * acc
                dm1_col[r] = dm1
                J[_win_index(jp, 1, n_e), _win_index(j, r, n_e)] = dm1 / s_jp
            end
            # Rows i = 2..n_m: ∂m'_{jp,i} / ∂x_{j,r}
            for i in 2:n_m
                cm_prev = i == 2 ? zero(T) : M_next[jp, i - 1]
                s_pow = s_jp^i
                row = _win_index(jp, i, n_e)
                for r in 1:n_m
                    acc = zero(T)
                    for k in 1:nq
                        acc += (A_pre[k, j] - m1_p)^i * Dj[k, r]
                    end
                    dmi = w * acc - T(i) * cm_prev * dm1_col[r]
                    J[row, _win_index(j, r, n_e)] = dmi / s_pow
                end
            end
        end
    end
    return J
end

# =============================================================================
# _winberry_forward — one step of the moment law of motion
# =============================================================================

"""
    _winberry_forward(M, mass, a_pol, grid, income, nodes, weights;
                      A_pre=nothing, lambda_warm=nothing, max_iter=100, tol=1e-11)
        → (M_next, lambdas, converged)

One period of the Winberry law of motion on the moment state.

Given moments `M` (`n_e × n_moments`) and income-state masses, fit the family,
push every quadrature node through the savings policy `a'(a, e_j)`, mix across
the income transition, and read off the next period's centered moments:

    m'_{j',1} = Σ_j Π_{jj'} mass_j E_j[a'] / mass'_{j'}
    m'_{j',i} = Σ_j Π_{jj'} mass_j E_j[(a' − m'_{j',1})^i] / mass'_{j'},  i ≥ 2

Pass pre-interpolated `A_pre` from [`_winberry_preinterp_policy`](@ref) to avoid
re-interpolating a fixed policy across stationary or linearization sweeps.
"""
function _winberry_forward_with_P(M::AbstractMatrix{T}, mass::AbstractVector{T},
                                  a_pol::AbstractMatrix{T}, grid::HAGrid{T},
                                  income::IncomeProcess{T}, nodes::Vector{T},
                                  weights::Vector{T};
                                  A_pre::Union{Nothing,AbstractMatrix{T}}=nothing,
                                  lambda_warm::Union{Nothing,Vector{Vector{T}}}=nothing,
                                  max_iter::Int=100, tol::T=T(1e-11)) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_e, n_m = size(M)
    nq = length(nodes)
    Pi = income.transition

    A = A_pre === nothing ? first(_winberry_preinterp_policy(a_pol, a_grid, nodes)) : A_pre
    P = Matrix{T}(undef, nq, n_e)
    lambdas = Vector{Vector{T}}(undef, n_e)
    ok = true

    for j in 1:n_e
        warm = lambda_warm === nothing ? nothing : lambda_warm[j]
        pd = _fit_parametric_density(collect(T, view(M, j, :)), nodes, weights;
                                     max_iter=max_iter, tol=tol, lambda_init=warm)
        ok &= pd.converged
        lambdas[j] = pd.lambda
        P[:, j] .= _density_weights(pd, nodes, weights)
    end

    mass_next = transpose(Pi) * mass
    M_next = zeros(T, n_e, n_m)

    # Pass 1 — the mean of the mixed next-period density in each income state.
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && continue
        acc = zero(T)
        for j in 1:n_e
            wj = Pi[j, jp] * mass[j]
            wj <= zero(T) && continue
            s = zero(T)
            for k in 1:nq
                s += P[k, j] * A[k, j]
            end
            acc += wj * s
        end
        M_next[jp, 1] = acc / mass_next[jp]
    end

    # Pass 2 — central moments about that mean.
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && (M_next[jp, 2] = one(T); continue)
        m1 = M_next[jp, 1]
        for j in 1:n_e
            wj = Pi[j, jp] * mass[j]
            wj <= zero(T) && continue
            for k in 1:nq
                dev = A[k, j] - m1
                dp = dev
                pk = wj * P[k, j]
                for i in 2:n_m
                    dp *= dev
                    M_next[jp, i] += pk * dp
                end
            end
        end
        for i in 2:n_m
            M_next[jp, i] /= mass_next[jp]
        end
        M_next[jp, 2] <= zero(T) && (M_next[jp, 2] = eps(T))
    end

    return M_next, lambdas, P, ok
end

function _winberry_forward(M::AbstractMatrix{T}, mass::AbstractVector{T},
                            a_pol::AbstractMatrix{T}, grid::HAGrid{T},
                            income::IncomeProcess{T}, nodes::Vector{T},
                            weights::Vector{T};
                            A_pre::Union{Nothing,AbstractMatrix{T}}=nothing,
                            lambda_warm::Union{Nothing,Vector{Vector{T}}}=nothing,
                            max_iter::Int=100, tol::T=T(1e-11)) where {T<:AbstractFloat}
    M_next, lambdas, _, ok = _winberry_forward_with_P(
        M, mass, a_pol, grid, income, nodes, weights;
        A_pre=A_pre, lambda_warm=lambda_warm, max_iter=max_iter, tol=tol)
    return M_next, lambdas, ok
end

# =============================================================================
# Mixed atom + interior Winberry pushforward & exact Fisher-information Jacobian
# =============================================================================

@inline function _winberry_pin_tol(a_grid::AbstractVector{T}) where {T<:AbstractFloat}
    return max(T(1e-8) * (a_grid[end] - a_grid[1]), T(1e-10))
end

"""
    _winberry_forward_atom(M_int, atom, mass, a_pol, grid, income, nodes, weights; ...)
        → (M_next, atom_next, lambdas, P_mat, ok)

One period of the Winberry (2018) / Algan–Allais–Den Haan (2008) law of motion
carrying an explicit borrowing-constraint point-mass atom `atom[j]` at `a_min`
alongside the smooth interior exponential-family density with centered moments
`M_int[j, :]`.
"""
function _winberry_forward_atom(M_int::AbstractMatrix{T}, atom::AbstractVector{T},
                                mass::AbstractVector{T}, a_pol::AbstractMatrix{T},
                                grid::HAGrid{T}, income::IncomeProcess{T},
                                nodes::Vector{T}, weights::Vector{T};
                                A_pre::Union{Nothing,AbstractMatrix{T}}=nothing,
                                a0_pre::Union{Nothing,AbstractVector{T}}=nothing,
                                lambda_warm::Union{Nothing,Vector{Vector{T}}}=nothing,
                                max_iter::Int=100, tol::T=T(1e-11)) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    a_min = a_grid[1]
    eps_pin = _winberry_pin_tol(a_grid)
    n_e, n_m = size(M_int)
    nq = length(nodes)
    Pi = income.transition

    A, a0 = if A_pre === nothing || a0_pre === nothing
        _winberry_preinterp_policy(a_pol, a_grid, nodes)
    else
        A_pre, a0_pre
    end

    P = Matrix{T}(undef, nq, n_e)
    lambdas = Vector{Vector{T}}(undef, n_e)
    ok = true
    for j in 1:n_e
        warm = lambda_warm === nothing ? nothing : lambda_warm[j]
        pd = _fit_parametric_density(collect(T, view(M_int, j, :)), nodes, weights;
                                     max_iter=max_iter, tol=tol, lambda_init=warm)
        ok &= pd.converged
        lambdas[j] = pd.lambda
        P[:, j] .= _density_weights(pd, nodes, weights)
    end

    mass_next = transpose(Pi) * mass
    atom_next = zeros(T, n_e)
    M_next = zeros(T, n_e, n_m)
    var_floor = (a_grid[2] - a_grid[1])^2

    # Pass 1 — next-period atom mass and interior mean.
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && continue
        pin_acc = zero(T)
        int_mass = zero(T)
        int_m1 = zero(T)
        for j in 1:n_e
            w = Pi[j, jp] * mass[j] / mass_next[jp]
            w <= zero(T) && continue
            aj = clamp(atom[j], zero(T), one(T))
            qj = one(T) - aj
            # Source atom at a_min
            if a0[j] <= a_min + eps_pin
                pin_acc += w * aj
            else
                int_mass += w * aj
                int_m1 += w * aj * a0[j]
            end
            # Source smooth interior
            s_pin = zero(T)
            s_int = zero(T)
            s_a = zero(T)
            for k in 1:nq
                pk = P[k, j]
                if A[k, j] <= a_min + eps_pin
                    s_pin += pk
                else
                    s_int += pk
                    s_a += pk * A[k, j]
                end
            end
            pin_acc += w * qj * s_pin
            int_mass += w * qj * s_int
            int_m1 += w * qj * s_a
        end
        atom_next[jp] = clamp(pin_acc, zero(T), one(T))
        if int_mass <= T(1e-12)
            atom_next[jp] = min(atom_next[jp], one(T) - T(1e-6))
            M_next[jp, :] .= view(M_int, jp, :)
            M_next[jp, 2] = max(M_next[jp, 2], var_floor)
        else
            M_next[jp, 1] = int_m1 / int_mass
        end
    end

    # Pass 2 — interior central moments about M_next[jp, 1].
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && (M_next[jp, 2] = max(var_floor, one(T)); continue)
        q_next = one(T) - atom_next[jp]
        q_next <= T(1e-12) && continue
        m1 = M_next[jp, 1]
        for j in 1:n_e
            w = Pi[j, jp] * mass[j] / mass_next[jp]
            w <= zero(T) && continue
            aj = clamp(atom[j], zero(T), one(T))
            qj = one(T) - aj
            if a0[j] > a_min + eps_pin
                dev = a0[j] - m1
                dp = dev
                wa = w * aj
                for i in 2:n_m
                    dp *= dev
                    M_next[jp, i] += wa * dp
                end
            end
            wq = w * qj
            for k in 1:nq
                A[k, j] <= a_min + eps_pin && continue
                dev = A[k, j] - m1
                dp = dev
                pk = wq * P[k, j]
                for i in 2:n_m
                    dp *= dev
                    M_next[jp, i] += pk * dp
                end
            end
        end
        for i in 2:n_m
            M_next[jp, i] /= q_next
        end
        M_next[jp, 2] <= zero(T) && (M_next[jp, 2] = max(var_floor, eps(T)))
    end

    return M_next, atom_next, lambdas, P, ok
end

"""
    _winberry_analytic_JM_atom(M_int, atom, mass, A_pre, a0_pre, P_mat,
                               M_next, atom_next, nodes, a_grid, income, s_scale) → J

Exact analytic Jacobian (`n_e·(n_m+1) × n_e·(n_m+1)`) of the mixed atom +
interior Winberry law of motion in state `[x_int; π^0]`, with zero finite
differences and zero Newton re-fits.
"""
function _winberry_analytic_JM_atom(M_int::AbstractMatrix{T}, atom::AbstractVector{T},
                                    mass::AbstractVector{T}, A_pre::AbstractMatrix{T},
                                    a0_pre::AbstractVector{T}, P_mat::AbstractMatrix{T},
                                    M_next::AbstractMatrix{T}, atom_next::AbstractVector{T},
                                    nodes::AbstractVector{T}, a_grid::AbstractVector{T},
                                    income::IncomeProcess{T},
                                    s_scale::AbstractVector{T}) where {T<:AbstractFloat}
    n_e, n_m = size(M_int)
    nq = length(nodes)
    n_mom = n_e * n_m
    n_dist = n_e * (n_m + 1)
    a_min = a_grid[1]
    eps_pin = _winberry_pin_tol(a_grid)
    Pi = income.transition
    mass_next = transpose(Pi) * mass
    J = zeros(T, n_dist, n_dist)

    D_list = Vector{Matrix{T}}(undef, n_e)
    for j in 1:n_e
        center, scale, mu = _standardized_targets(collect(T, view(M_int, j, :)))
        D_list[j] = _winberry_prob_derivs(nodes, view(P_mat, :, j), center, scale, mu)
    end

    dm1_col = zeros(T, n_m)
    @inbounds for jp in 1:n_e
        mass_next[jp] <= zero(T) && continue
        q_p = max(one(T) - atom_next[jp], T(1e-12))
        m1_p = M_next[jp, 1]
        s_jp = s_scale[jp]
        row_a = n_mom + jp

        for j in 1:n_e
            w = Pi[j, jp] * mass[j] / mass_next[jp]
            w <= zero(T) && continue
            aj = clamp(atom[j], zero(T), one(T))
            qj = one(T) - aj
            Dj = D_list[j]
            col_a = n_mom + j
            psi0 = a0_pre[j] > a_min + eps_pin ? one(T) : zero(T)
            pin0 = one(T) - psi0

            # Columns for interior moments x_{j, 1..n_m}
            for r in 1:n_m
                col = _win_index(j, r, n_e)
                d_pin = zero(T)
                d_m1_num = zero(T)
                for k in 1:nq
                    dkr = Dj[k, r]
                    if A_pre[k, j] <= a_min + eps_pin
                        d_pin += dkr
                    else
                        d_m1_num += (A_pre[k, j] - m1_p) * dkr
                    end
                end
                J[row_a, col] = w * qj * d_pin
                dm1 = (w * qj / q_p) * d_m1_num
                dm1_col[r] = dm1
                J[_win_index(jp, 1, n_e), col] = dm1 / s_jp
            end

            for i in 2:n_m
                cm_prev = i == 2 ? zero(T) : M_next[jp, i - 1]
                mi_p = M_next[jp, i]
                s_pow = s_jp^i
                row = _win_index(jp, i, n_e)
                for r in 1:n_m
                    col = _win_index(j, r, n_e)
                    acc = zero(T)
                    for k in 1:nq
                        A_pre[k, j] <= a_min + eps_pin && continue
                        acc += ((A_pre[k, j] - m1_p)^i - mi_p) * Dj[k, r]
                    end
                    dmi = (w * qj / q_p) * acc - T(i) * cm_prev * dm1_col[r]
                    J[row, col] = dmi / s_pow
                end
            end

            # Column for atom state π^0_j
            p_pin_int = zero(T)
            p_m1_int = zero(T)
            for k in 1:nq
                pk = P_mat[k, j]
                if A_pre[k, j] <= a_min + eps_pin
                    p_pin_int += pk
                else
                    p_m1_int += pk * (A_pre[k, j] - m1_p)
                end
            end
            J[row_a, col_a] = w * (pin0 - p_pin_int)
            dm1_a = (w / q_p) * (psi0 * (a0_pre[j] - m1_p) - p_m1_int)
            J[_win_index(jp, 1, n_e), col_a] = dm1_a / s_jp
            for i in 2:n_m
                cm_prev = i == 2 ? zero(T) : M_next[jp, i - 1]
                mi_p = M_next[jp, i]
                s_pow = s_jp^i
                p_mi_int = zero(T)
                for k in 1:nq
                    A_pre[k, j] <= a_min + eps_pin && continue
                    p_mi_int += P_mat[k, j] * ((A_pre[k, j] - m1_p)^i - mi_p)
                end
                t0 = psi0 * ((a0_pre[j] - m1_p)^i - mi_p)
                dmi_a = (w / q_p) * (t0 - p_mi_int) - T(i) * cm_prev * dm1_a
                J[_win_index(jp, i, n_e), col_a] = dmi_a / s_pow
            end
        end
    end
    return J
end

# =============================================================================
# _winberry_stationary — fixed point of the moment law of motion
# =============================================================================

"""
    _winberry_stationary(a_pol, grid, income; n_moments=3, n_quad=4, M_init=nothing,
                         point_mass=false, atom_init=nothing,
                         n_picard=30, newton_rounds=40, tol=1e-9)
        → (; moments, mass, lambdas, converged, iterations, jacobian, atom)

Stationary distribution in *moment space*: the fixed point of
`_winberry_forward` (`point_mass=false`) or `_winberry_forward_atom`
(`point_mass=true`, carrying an explicit borrowing-constraint point-mass atom
`π_j^0` at `a_min`) at a fixed savings policy.

Solved in two phases: `n_picard` plain sweeps to reach the basin and warm the
`λ` solves, then Newton on the residual `F(x) − x` using the exact analytic
Fisher-information Jacobian ([`_winberry_analytic_JM`](@ref) or
[`_winberry_analytic_JM_atom`](@ref)) with pre-interpolated policy `A_pre` —
zero finite differences and zero redundant Newton re-fits.
"""
function _winberry_stationary(a_pol::AbstractMatrix{T}, grid::HAGrid{T},
                               income::IncomeProcess{T};
                               n_moments::Int=3, n_quad::Int=4,
                               M_init::Union{Nothing,AbstractMatrix{T}}=nothing,
                               mass::Union{Nothing,AbstractVector{T}}=nothing,
                               n_picard::Int=30, newton_rounds::Int=40,
                               newton_max_step::Real=1.0, tol::Real=1e-9,
                               fit_tol::Real=1e-11,
                               J_warm::Union{Nothing,AbstractMatrix{T}}=nothing,
                               point_mass::Bool=false,
                               atom_init::Union{Nothing,AbstractVector{T}}=nothing
                               ) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    nodes, weights = winberry_quadrature(grid; n_quad=n_quad)
    n_e = length(income.states)
    mass_v = mass === nothing ? _ergodic_income_mass(income) : collect(T, mass)
    A_pre, a0_pre = _winberry_preinterp_policy(a_pol, a_grid, nodes)
    tol_T = T(tol)
    fit_tol_T = T(fit_tol)

    if !point_mass
        M = if M_init === nothing
            Lambda0 = _build_transition_matrix(collect(T, a_pol), grid, income)
            d0, _ = _stationary_dist_young(Lambda0)
            first(winberry_moments(d0, grid; n_moments=n_moments))
        else
            collect(T, M_init)
        end

        fwd(Mx, warm) = _winberry_forward_with_P(
            Mx, mass_v, a_pol, grid, income, nodes, weights;
            A_pre=A_pre, lambda_warm=warm, tol=fit_tol_T)

        # ── Phase 1: Picard ──────────────────────────────────────────────────
        lambdas = nothing
        converged = false
        iters = 0
        fits_ok = true
        for it in 1:n_picard
            iters = it
            M_new, lam, P_cur, ok = fwd(M, lambdas)
            fits_ok = ok
            err = _moment_distance(M, M_new)
            lambdas = lam
            M = M_new
            if err < tol_T
                J_out = _winberry_analytic_JM(M, mass_v, A_pre, P_cur, M_new, nodes,
                                              income, _winberry_scales(M))
                return (moments=M, mass=mass_v, lambdas=lambdas, converged=fits_ok,
                        iterations=iters, jacobian=J_out, atom=zeros(T, n_e))
            end
        end

        # ── Phase 2: Exact Analytic Fisher-Newton ────────────────────────────
        n_dist = n_e * n_moments
        Mp = similar(M)
        radius = T(newton_max_step)
        J = J_warm === nothing ? nothing : copy(J_warm)
        stalls = 0
        for _ in 1:newton_rounds
            s = _winberry_scales(M)
            M_img, lam, P_cur, ok = fwd(M, lambdas)
            lambdas = lam
            fits_ok = ok
            r = _winberry_to_state(M_img .- M, s)
            if maximum(abs, r) < tol_T
                J = _winberry_analytic_JM(M, mass_v, A_pre, P_cur, M_img, nodes, income, s)
                converged = true
                break
            end

            J = _winberry_analytic_JM(M, mass_v, A_pre, P_cur, M_img, nodes, income, s)
            all(isfinite, J) || break

            A_mat = J - Matrix{T}(I, n_dist, n_dist)
            dx = try
                A_mat \ (-r)
            catch
                -(Matrix{T}(robust_inv(A_mat; silent=true)) * r)
            end
            all(isfinite, dx) || break
            big = maximum(abs, dx)
            big > radius && (dx .*= radius / big)

            base = norm(r)
            t = one(T)
            accepted = false
            for _ in 1:40
                copyto!(Mp, M)
                for i in 1:n_moments, j in 1:n_e
                    Mp[j, i] += t * dx[_win_index(j, i, n_e)] * s[j]^i
                end
                if all(k -> Mp[k, 2] > zero(T), 1:n_e)
                    M_try, lam_try, _, _ = fwd(Mp, lambdas)
                    r_try = _winberry_to_state(M_try .- Mp, _winberry_scales(Mp))
                    if all(isfinite, r_try) && norm(r_try) <= (one(T) - T(1e-4) * t) * base
                        copyto!(M, Mp)
                        lambdas = lam_try
                        accepted = true
                        break
                    end
                end
                t /= T(2)
            end
            iters += 1
            if accepted
                radius = min(radius * T(2), T(1e4))
            else
                radius /= T(4)
                if radius < T(1e-8)
                    stalls += 1
                    stalls > 6 && break
                    for _ in 1:100
                        M_new, lam, _, ok = fwd(M, lambdas)
                        lambdas = lam; fits_ok = ok; M = M_new
                    end
                    radius = T(newton_max_step)
                end
            end
        end

        if !converged
            s = _winberry_scales(M)
            M_img, lam, P_cur, ok = fwd(M, lambdas)
            lambdas = lam
            fits_ok = ok
            converged = maximum(abs, _winberry_to_state(M_img .- M, s)) < tol_T
            J = _winberry_analytic_JM(M, mass_v, A_pre, P_cur, M_img, nodes, income, s)
        end
        return (moments=M, mass=mass_v, lambdas=lambdas,
                converged=(converged && fits_ok), iterations=iters, jacobian=J,
                atom=zeros(T, n_e))
    end

    # ── Point-mass atom mode (point_mass=true) ───────────────────────────────
    M_int, atom_v = if M_init === nothing || atom_init === nothing
        Lambda0 = _build_transition_matrix(collect(T, a_pol), grid, income)
        d0, _ = _stationary_dist_young(Lambda0)
        M0, _, a0_y = winberry_moments_with_atom(d0, grid; n_moments=n_moments)
        (M_init === nothing ? M0 : collect(T, M_init),
         atom_init === nothing ? a0_y : collect(T, atom_init))
    else
        (collect(T, M_init), collect(T, atom_init))
    end

    fwd_a(Mx, ax, warm) = _winberry_forward_atom(
        Mx, ax, mass_v, a_pol, grid, income, nodes, weights;
        A_pre=A_pre, a0_pre=a0_pre, lambda_warm=warm, tol=fit_tol_T)

    lambdas = nothing
    converged = false
    iters = 0
    fits_ok = true
    for it in 1:n_picard
        iters = it
        M_new, a_new, lam, P_cur, ok = fwd_a(M_int, atom_v, lambdas)
        fits_ok = ok
        err = max(_moment_distance(M_int, M_new), maximum(abs, a_new .- atom_v))
        lambdas = lam
        M_int = M_new
        atom_v = a_new
        if err < tol_T
            J_out = _winberry_analytic_JM_atom(
                M_int, atom_v, mass_v, A_pre, a0_pre, P_cur, M_new, a_new,
                nodes, a_grid, income, _winberry_scales(M_int))
            return (moments=M_int, mass=mass_v, lambdas=lambdas, converged=fits_ok,
                    iterations=iters, jacobian=J_out, atom=atom_v)
        end
    end

    n_mom = n_e * n_moments
    n_dist = n_e * (n_moments + 1)
    Mp = similar(M_int)
    ap = similar(atom_v)
    radius = T(newton_max_step)
    J = nothing
    stalls = 0
    for _ in 1:newton_rounds
        s = _winberry_scales(M_int)
        M_img, a_img, lam, P_cur, ok = fwd_a(M_int, atom_v, lambdas)
        lambdas = lam
        fits_ok = ok
        r = vcat(_winberry_to_state(M_img .- M_int, s), a_img .- atom_v)
        if maximum(abs, r) < tol_T
            J = _winberry_analytic_JM_atom(
                M_int, atom_v, mass_v, A_pre, a0_pre, P_cur, M_img, a_img,
                nodes, a_grid, income, s)
            converged = true
            break
        end

        J = _winberry_analytic_JM_atom(
            M_int, atom_v, mass_v, A_pre, a0_pre, P_cur, M_img, a_img,
            nodes, a_grid, income, s)
        all(isfinite, J) || break

        A_mat = J - Matrix{T}(I, n_dist, n_dist)
        dx = try
            A_mat \ (-r)
        catch
            -(Matrix{T}(robust_inv(A_mat; silent=true)) * r)
        end
        all(isfinite, dx) || break
        big = maximum(abs, dx)
        big > radius && (dx .*= radius / big)

        base = norm(r)
        t = one(T)
        accepted = false
        for _ in 1:40
            copyto!(Mp, M_int)
            for i in 1:n_moments, j in 1:n_e
                Mp[j, i] += t * dx[_win_index(j, i, n_e)] * s[j]^i
            end
            for j in 1:n_e
                ap[j] = atom_v[j] + t * dx[n_mom + j]
            end
            if all(k -> Mp[k, 2] > zero(T), 1:n_e) &&
               all(k -> zero(T) <= ap[k] <= one(T) - T(1e-6), 1:n_e)
                M_try, a_try, lam_try, _, _ = fwd_a(Mp, ap, lambdas)
                r_try = vcat(_winberry_to_state(M_try .- Mp, _winberry_scales(Mp)),
                             a_try .- ap)
                if all(isfinite, r_try) && norm(r_try) <= (one(T) - T(1e-4) * t) * base
                    copyto!(M_int, Mp)
                    copyto!(atom_v, ap)
                    lambdas = lam_try
                    accepted = true
                    break
                end
            end
            t /= T(2)
        end
        iters += 1
        if accepted
            radius = min(radius * T(2), T(1e4))
        else
            radius /= T(4)
            if radius < T(1e-8)
                stalls += 1
                stalls > 6 && break
                for _ in 1:100
                    M_new, a_new, lam, _, ok = fwd_a(M_int, atom_v, lambdas)
                    lambdas = lam; fits_ok = ok; M_int = M_new; atom_v = a_new
                end
                radius = T(newton_max_step)
            end
        end
    end

    if !converged
        s = _winberry_scales(M_int)
        M_img, a_img, lam, P_cur, ok = fwd_a(M_int, atom_v, lambdas)
        lambdas = lam
        fits_ok = ok
        r_fin = vcat(_winberry_to_state(M_img .- M_int, s), a_img .- atom_v)
        converged = maximum(abs, r_fin) < tol_T
        J = _winberry_analytic_JM_atom(
            M_int, atom_v, mass_v, A_pre, a0_pre, P_cur, M_img, a_img,
            nodes, a_grid, income, s)
    end
    return (moments=M_int, mass=mass_v, lambdas=lambdas,
            converged=(converged && fits_ok), iterations=iters, jacobian=J,
            atom=atom_v)
end

"""
    _moment_distance(M1, M2) → T

Distance between two moment matrices in *standardized* units — mean, standard
deviation, then the standardized higher moments `m_i / m_2^{i/2}` — each scaled
by `max(1, |value|)`.  Raw central moments span many orders of magnitude
(`m_1 ≈ 40`, `m_4 ≈ 10^7` on a calibrated Krusell–Smith grid), so a convergence
test on them is dominated by the highest moment alone.
"""
function _moment_distance(M1::AbstractMatrix{T}, M2::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_e, n_m = size(M1)
    worst = zero(T)
    @inbounds for j in 1:n_e
        s1 = sqrt(max(M1[j, 2], zero(T)))
        s2 = sqrt(max(M2[j, 2], zero(T)))
        worst = max(worst, abs(M1[j, 1] - M2[j, 1]) / max(one(T), abs(M1[j, 1])))
        worst = max(worst, abs(s1 - s2) / max(one(T), s1))
        for i in 3:n_m
            v1 = s1 > zero(T) ? M1[j, i] / s1^i : zero(T)
            v2 = s2 > zero(T) ? M2[j, i] / s2^i : zero(T)
            worst = max(worst, abs(v1 - v2) / max(one(T), abs(v1)))
        end
    end
    return worst
end

"""
    _ergodic_income_mass(income) → Vector{T}

Ergodic distribution of the (row-stochastic) idiosyncratic income chain, i.e.
the left eigenvector of `income.transition` for eigenvalue one, normalized to
sum to one.
"""
function _ergodic_income_mass(income::IncomeProcess{T}) where {T<:AbstractFloat}
    Pi = income.transition
    n = size(Pi, 1)
    A = Matrix{T}(transpose(Pi)) - Matrix{T}(I, n, n)
    A[n, :] .= one(T)
    b = zeros(T, n)
    b[n] = one(T)
    m = try
        sol = A \ b
        all(isfinite, sol) ? sol : T[]
    catch
        T[]
    end
    if isempty(m)
        m = fill(one(T) / n, n)
        for _ in 1:10_000
            m = vec(transpose(Pi) * m)
        end
    end
    @inbounds for i in eachindex(m)
        m[i] < zero(T) && (m[i] = zero(T))
    end
    s = sum(m)
    s > zero(T) && (m ./= s)
    return m
end

# =============================================================================
# _winberry_state_scales — standardized state coordinates
# =============================================================================

"""
    _winberry_scales(M) → s

Per-income-state standard deviations `s_j = sqrt(M[j,2])`, used to express the
moment state in *standardized* coordinates

    x_{j,1} = (m_{j,1} − m̄_{j,1}) / s_j,   x_{j,i} = (m_{j,i} − m̄_{j,i}) / s_j^i.

Raw central moments span many orders of magnitude on a calibrated grid
(`m_1 ≈ 40`, `m_3 ≈ 10^5`), so a linear system written in them is badly scaled
and its eigenvalues are numerically meaningless.  Every Jacobian below is
therefore assembled directly in `x`.
"""
function _winberry_scales(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_e = size(M, 1)
    s = Vector{T}(undef, n_e)
    @inbounds for j in 1:n_e
        s[j] = sqrt(max(M[j, 2], eps(T)))
    end
    return s
end

# Flatten/unflatten a moment deviation between the n_e × n_m matrix layout and
# the standardized state vector (column-major: income fastest, moment slowest).
@inline _win_index(j::Int, i::Int, n_e::Int) = (i - 1) * n_e + j

function _winberry_to_state(dM::AbstractMatrix{T}, s::AbstractVector{T}) where {T<:AbstractFloat}
    n_e, n_m = size(dM)
    x = Vector{T}(undef, n_e * n_m)
    @inbounds for i in 1:n_m, j in 1:n_e
        x[_win_index(j, i, n_e)] = dM[j, i] / s[j]^i
    end
    return x
end

# =============================================================================
# Chebyshev policy/Euler helpers for rational-expectations Winberry (2018)
# =============================================================================

@inline function _winberry_u_double_prime(u::CRRAMarginalUtility{T}, c::T) where {T<:AbstractFloat}
    cf = max(c, T(1e-15))
    σ = u.sigma
    return -σ * cf^(-σ - one(T))
end

@inline function _winberry_u_double_prime(u_prime::F, c::T) where {T<:AbstractFloat, F}
    cf = max(c, T(1e-12))
    h = max(T(1e-6) * cf, T(1e-8))
    c_lo = max(cf - h, T(1e-15))
    return (T(u_prime(cf + h)) - T(u_prime(c_lo))) / (cf + h - c_lo)
end

@inline function _winberry_kappa(u_prime::F, c::T) where {T<:AbstractFloat, F}
    cf = max(c, T(1e-12))
    up = T(u_prime(cf))
    upp = _winberry_u_double_prime(u_prime, cf)
    return max(-upp / max(up, T(1e-30)), T(1e-12))
end

function _linear_interp_slope(x::AbstractVector{T}, y::AbstractVector{T}, xi::T) where {T<:AbstractFloat}
    n = length(x)
    xc = clamp(xi, x[1], x[end])
    k = clamp(searchsortedfirst(x, xc) - 1, 1, n - 1)
    dx = x[k + 1] - x[k]
    dx <= zero(T) && return zero(T)
    return max((y[k + 1] - y[k]) / dx, zero(T))
end

# Stretched log-coordinate mapping [a_lo, a_max] ↔ [-1, 1] for Chebyshev collocation.
@inline function _winberry_cheb_u(a::T, a_lo::T, piv::T, log_span::T) where {T<:AbstractFloat}
    s = (log(max(a - a_lo, zero(T)) + piv) - log(piv)) / log_span
    return clamp(T(2) * s - one(T), -one(T), one(T))
end

@inline function _winberry_cheb_a(u::T, a_lo::T, piv::T, log_span::T) where {T<:AbstractFloat}
    s = (u + one(T)) / T(2)
    return a_lo + piv * (exp(s * log_span) - one(T))
end

function _winberry_cheb_eval!(out::AbstractVector{T}, u::T) where {T<:AbstractFloat}
    n = length(out)
    n == 0 && return out
    uc = clamp(u, -one(T), one(T))
    @inbounds begin
        out[1] = one(T)
        if n >= 2
            out[2] = uc
            for k in 3:n
                out[k] = T(2) * uc * out[k - 1] - out[k - 2]
            end
        end
    end
    return out
end

function _winberry_budget_derivs(ip::IndividualProblem{T}, a::T, e_j::T,
                                 prices::Dict{Symbol,T}, model::Symbol,
                                 a_pol_val::T, c_ss_val::T,
                                 p_rp::Dict{Symbol,T}, p_rm::Dict{Symbol,T},
                                 p_wp::Dict{Symbol,T}, p_wm::Dict{Symbol,T},
                                 dr_fd::T, dw_fd::T) where {T<:AbstractFloat}
    w_ss = get(prices, :w, one(T))
    b0_ss = ip.budget_fn(zero(T), e_j, prices)
    R_ss = ip.budget_fn(one(T), e_j, prices) - b0_ss
    R_rp = ip.budget_fn(one(T), e_j, p_rp) - ip.budget_fn(zero(T), e_j, p_rp)
    R_rm = ip.budget_fn(one(T), e_j, p_rm) - ip.budget_fn(zero(T), e_j, p_rm)
    R_r_raw = (R_rp - R_rm) / (T(2) * dr_fd)

    b_r_raw = (ip.budget_fn(a, e_j, p_rp) - ip.budget_fn(a, e_j, p_rm)) / (T(2) * dr_fd)
    b_w_raw = (ip.budget_fn(a, e_j, p_wp) - ip.budget_fn(a, e_j, p_wm)) / (T(2) * dw_fd)

    # Huggett ex-ante risk-free discount bond: c_t + (R_ss/(1+r_t)) a'_t = R_ss a_{t-1} + w_t e_j
    # Aiyagari ex-post physical capital return: c_t + a'_t = budget_fn(a_{t-1}, e_j, r_t, w_t)
    R_euler_r = model === :huggett ? one(T) : R_r_raw
    m_r = model === :huggett ? (a_pol_val / R_ss) : b_r_raw
    m_w = b_w_raw

    ls = ip.labor
    if ls === nothing
        c_tilde = max(c_ss_val, T(1e-12))
        eta_c = zero(T)
        dc_dw_ghh = zero(T)
        dn_dw = zero(T)
        dn_dc = zero(T)
    elseif ls.kind === :ghh
        we = w_ss * e_j
        _, n_ss, d_ss = _ghh_net_income(ls, we)
        c_tilde = max(c_ss_val - d_ss, T(1e-12))
        at_cap = n_ss >= ls.n_max - T(1e-12) || w_ss <= zero(T)
        dn_dw = at_cap ? zero(T) : ls.frisch * n_ss / w_ss
        dn_dc = zero(T)
        dc_dw_ghh = we * dn_dw
        m_w = (m_w - e_j) + e_j * n_ss
        eta_c = zero(T)
    else
        c_tilde = max(c_ss_val, T(1e-12))
        we = w_ss * e_j
        up_c = T(ip.utility_prime(c_tilde))
        n_ss = labor_supply(ls, we, up_c)
        at_cap = n_ss >= ls.n_max - T(1e-12) || n_ss <= zero(T)
        kappa_c = _winberry_kappa(ip.utility_prime, c_tilde)
        dn_dw = (at_cap || w_ss <= zero(T)) ? zero(T) : ls.frisch * n_ss / w_ss
        dn_dc = at_cap ? zero(T) : -ls.frisch * kappa_c * n_ss
        eta_c = max(-we * dn_dc, zero(T))
        m_w = (m_w - e_j) + e_j * n_ss + we * dn_dw
        dc_dw_ghh = zero(T)
    end
    denom = one(T) + eta_c
    c_constr_r = m_r / denom
    c_constr_w = m_w / denom
    return (R_ss=R_ss, R_euler_r=R_euler_r, m_r=m_r, m_w=m_w, c_tilde=c_tilde,
            eta_c=eta_c, c_constr_r=c_constr_r, c_constr_w=c_constr_w,
            dc_dw_ghh=dc_dw_ghh, dn_dw=dn_dw, dn_dc=dn_dc)
end

# =============================================================================
# _winberry_linearize — Rational-Expectations Winberry (2018) linearization
# =============================================================================

"""
    _winberry_linearize(ss, ip, grid, income; n_moments=3, n_quad=4, model=:aiyagari,
                        het_params=Dict(), point_mass=false, n_cheb=0,
                        n_sim=200, rng=nothing, hh_solver=:egm)
        → (G1, impact, n_dist, explained, basis, C_obs, D_obs, obs_names)

Rational-expectations Winberry (2018) linearization pairing the parametric
exponential-family moment block (optionally with an explicit point-mass atom
`π_j^0` at `a_min` when `point_mass=true`) with a Chebyshev-collocation
household policy/Euler block, solved jointly via [`_solve_qz_quadratic`](@ref).

- **Analytic exponential-family derivatives**: `J_M` and the histogram `basis`
  are computed directly via QR-whitened Fisher-information derivatives
  ([`_winberry_analytic_JM`](@ref), [`_winberry_basis_matrix`](@ref)) with zero
  finite-difference Newton re-fits.
- **Rational-expectations state space** (length `n_dist + 1`, no collinear
  redundant `K` state): `s_t = [x_t; Z_{t-1}]` (or `[x_t; w_{t-1}]` for Huggett)
  with `s_{t+1} = G1 s_t + impact ε_t`, `y_t = C_obs s_t + D_obs ε_t`.
  Predetermined capital `K_t = K_load' x_t` has exact zero impact jump
  (`D_obs[1, 1] == 0`).
- **Aggregate observables (`obs_names`)**:
  - Aiyagari: `["K", "r", "w", "Y", "C"]` (plus `"L"` when `ip.labor !== nothing`).
  - Huggett: `["r", "C"]`.

# References
- Winberry, T. (2018). A method for solving and estimating heterogeneous agent
  macro models. *Quantitative Economics*, 9(3), 1123–1151.
- Algan, Y., Allais, O., & Den Haan, W. J. (2008). Parameterized expectations
  algorithm: How to solve for labor easily. *Journal of Economic Dynamics and
  Control*, 32(7), 2069–2100.
"""
function _winberry_linearize(ss::HASteadyState{T}, ip::IndividualProblem{T},
                              grid::HAGrid{T}, income::IncomeProcess{T};
                              n_moments::Int=3, n_quad::Int=4,
                              model::Symbol=:aiyagari,
                              het_params::Dict{Symbol,T}=Dict{Symbol,T}(),
                              dm_step::Real=1e-4, dr_step::Real=1e-5,
                              dw_step::Real=1e-5, n_sim::Int=200,
                              rng::Union{Nothing,AbstractRNG}=nothing,
                              hh_solver::Symbol=:egm,
                              point_mass::Bool=false,
                              n_cheb::Int=0) where {T<:AbstractFloat}
    grid.n_dims == 1 || throw(ArgumentError(
        "Winberry linearization requires a one-asset grid (got n_dims = $(grid.n_dims))."))
    ip.n_asset_dims == 1 || throw(ArgumentError(
        "Winberry linearization requires a one-asset individual problem."))

    if model !== :huggett
        for k in (:alpha, :delta, :rho_z)
            haskey(het_params, k) || throw(SpecificationError(
                "solve (Winberry Aiyagari): model specification missing required parameter :$k (present keys: $(sort!(collect(keys(het_params))))) — declare :$k in model parameters.";
                context="winberry"))
        end
    end

    a_pol_ss = ss.policies[:savings]
    c_pol_ss = if haskey(ss.policies, :consumption)
        ss.policies[:consumption]
    else
        a_g = grid.grids[1]
        c_tmp = Matrix{T}(undef, length(a_g), grid.n_income)
        @inbounds for j in 1:grid.n_income, i in eachindex(a_g)
            c_tmp[i, j] = max(ip.budget_fn(a_g[i], income.states[j], ss.prices) - a_pol_ss[i, j], T(1e-10))
        end
        c_tmp
    end

    a_grid = grid.grids[1]
    a_min, a_max = a_grid[1], a_grid[end]
    n_a = length(a_grid)
    n_e = grid.n_income
    nq = (n_a - 1) * n_quad
    nodes, weights = winberry_quadrature(grid; n_quad=n_quad)
    A_pre, a0_pre = _winberry_preinterp_policy(a_pol_ss, a_grid, nodes)
    C_pre = Matrix{T}(undef, nq, n_e)
    c0_pre = Vector{T}(undef, n_e)
    @inbounds for j in 1:n_e
        cpol_j = view(c_pol_ss, :, j)
        c0_pre[j] = max(cpol_j[1], T(1e-12))
        for k in 1:nq
            C_pre[k, j] = max(_linear_interp(a_grid, cpol_j, nodes[k]), T(1e-12))
        end
    end

    # ── Step 1: Stationary moment (and optional atom) fixed point ────────────
    if !point_mass
        fam0 = ss.parametric
        M_init = if fam0 !== nothing && fam0.n_moments == n_moments
            reduce(vcat, transpose(pd.moments) for pd in fam0.densities)
        else
            first(winberry_moments(ss.distribution, grid; n_moments=n_moments))
        end
        stat = _winberry_stationary(a_pol_ss, grid, income; n_moments=n_moments,
                                     n_quad=n_quad, M_init=M_init, point_mass=false)
        M_ss, mass, lam_ss = stat.moments, stat.mass, stat.lambdas
        atom_ss = zeros(T, n_e)
    else
        M0_int, _, a0_y = winberry_moments_with_atom(ss.distribution, grid; n_moments=n_moments)
        stat = _winberry_stationary(a_pol_ss, grid, income; n_moments=n_moments,
                                     n_quad=n_quad, M_init=M0_int, atom_init=a0_y,
                                     point_mass=true)
        M_ss, mass, lam_ss, atom_ss = stat.moments, stat.mass, stat.lambdas, stat.atom
    end
    stat.converged ||
        @warn "Winberry linearization: the moment steady state did not fully " *
              "converge; the linearization point carries residual drift."

    s_scale = _winberry_scales(M_ss)
    n_mom = n_e * n_moments
    n_dist = point_mass ? n_e * (n_moments + 1) : n_mom

    # Fitted steady-state densities and probabilities on main quadrature (0 extra fits).
    fam_ss = _build_family(M_ss, mass, nodes, weights, grid; lambda_warm=lam_ss)
    P_ss = Matrix{T}(undef, nq, n_e)
    D_list = Vector{Matrix{T}}(undef, n_e)
    for j in 1:n_e
        pd_j = fam_ss.densities[j]
        p_j = _density_weights(pd_j, nodes, weights)
        P_ss[:, j] .= p_j
        D_list[j] = _winberry_prob_derivs(nodes, p_j, pd_j.center, pd_j.scale, _implied_mu(pd_j))
    end

    # ── Step 2: Exact analytic Fisher-information distribution Jacobian J_M ──
    if !point_mass
        M_base, _, _, _ = _winberry_forward_with_P(
            M_ss, mass, a_pol_ss, grid, income, nodes, weights;
            A_pre=A_pre, lambda_warm=lam_ss)
        J_M = _winberry_analytic_JM(M_ss, mass, A_pre, P_ss, M_base, nodes, income, s_scale)
        atom_base = zeros(T, n_e)
    else
        M_base, atom_base, _, _, _ = _winberry_forward_atom(
            M_ss, atom_ss, mass, a_pol_ss, grid, income, nodes, weights;
            A_pre=A_pre, a0_pre=a0_pre, lambda_warm=lam_ss)
        J_M = _winberry_analytic_JM_atom(
            M_ss, atom_ss, mass, A_pre, a0_pre, P_ss, M_base, atom_base,
            nodes, a_grid, income, s_scale)
    end

    # ── Step 3: Exact capital loading K_load ─────────────────────────────────
    K_load = zeros(T, n_dist)
    @inbounds for j in 1:n_e
        if !point_mass
            K_load[_win_index(j, 1, n_e)] = mass[j] * s_scale[j]
        else
            K_load[_win_index(j, 1, n_e)] = mass[j] * (one(T) - atom_ss[j]) * s_scale[j]
            K_load[n_mom + j] = mass[j] * (a_min - M_ss[j, 1])
        end
    end

    # ── Step 4: Analytic histogram basis (for distribution_irf) ──────────────
    basis = _winberry_basis_matrix(M_ss, mass, grid, nodes, weights, s_scale;
                                    lambda_warm=lam_ss,
                                    atom=(point_mass ? atom_ss : nothing),
                                    n_quad=n_quad, family_pre=fam_ss, P_pre=P_ss)

    # ── Step 5: Explained variance diagnostic ────────────────────────────────
    explained = _winberry_explained(ss, grid, income, M_ss, mass, s_scale, J_M,
                                     K_load, a_pol_ss; n_sim=n_sim, rng=rng,
                                     atom=(point_mass ? atom_ss : nothing))

    # ── Step 6: Chebyshev collocation setup on unconstrained domain per state ─
    eps_pin = max(T(1e-7) * (a_max - a_min), T(1e-9))
    nc_default = clamp(max(2 * n_moments + 4, 10), 6, min(14, n_a - 1))
    nc_target = n_cheb > 0 ? clamp(n_cheb, 4, max(n_a - 1, 4)) : nc_default

    a_lo_v = Vector{T}(undef, n_e)
    piv_v = Vector{T}(undef, n_e)
    lspan_v = Vector{T}(undef, n_e)
    nc_v = zeros(Int, n_e)
    has_cutoff = falses(n_e)
    cutoff_slope = zeros(T, n_e)

    @inbounds for j in 1:n_e
        k_first = findfirst(i -> a_pol_ss[i, j] > a_min + eps_pin, 1:n_a)
        if k_first === nothing
            a_lo_v[j] = a_max
            piv_v[j] = one(T)
            lspan_v[j] = one(T)
            nc_v[j] = 0
        else
            if k_first == 1
                a_lo_v[j] = a_min
                has_cutoff[j] = false
            else
                a_lo_v[j] = a_grid[k_first - 1]
                has_cutoff[j] = true
                da_seg = a_grid[k_first] - a_grid[k_first - 1]
                cutoff_slope[j] = da_seg > zero(T) ?
                    max((a_pol_ss[k_first, j] - a_min) / da_seg, T(1e-6)) : one(T)
            end
            span = max(a_max - a_lo_v[j], T(1e-8))
            piv_v[j] = max(T(0.05) * span, T(0.25))
            lspan_v[j] = log(span + piv_v[j]) - log(piv_v[j])
            nc_v[j] = k_first == n_a ? min(nc_target, 4) : nc_target
        end
    end

    th_offsets = Vector{Int}(undef, n_e + 1)
    th_offsets[1] = 1
    for j in 1:n_e
        th_offsets[j + 1] = th_offsets[j] + nc_v[j]
    end
    n_th = th_offsets[n_e + 1] - 1
    n_th > 0 || throw(SingularSystemError(
        "solve (Winberry): all income states are borrowing-constrained everywhere on the grid — cannot build unconstrained Euler block."))

    # Pre-built perturbed price dicts for budget derivatives (zero loop allocs).
    dr_fd = T(1e-6)
    dw_fd = T(1e-6)
    p_rp = copy(ss.prices); p_rp[:r] = ss.prices[:r] + dr_fd
    p_rm = copy(ss.prices); p_rm[:r] = ss.prices[:r] - dr_fd
    w_ss_val = get(ss.prices, :w, one(T))
    p_wp = copy(ss.prices); p_wp[:w] = w_ss_val + dw_fd
    p_wm = copy(ss.prices); p_wm[:w] = w_ss_val - dw_fd

    Pi = income.transition
    mass_next = transpose(Pi) * mass
    ls = ip.labor
    has_labor = ls !== nothing
    phi_buf = Vector{T}(undef, maximum(nc_v))

    # ── Step 7: Analytic policy-to-distribution derivatives (J_th, J_r, J_w) ──
    # plus aggregate consumption loadings (C_x, C_th, C_r, C_w) and optional labor
    # loadings (L_x, L_th, L_r, L_w).
    J_th = zeros(T, n_dist, n_th)
    J_r = zeros(T, n_dist)
    J_w = zeros(T, n_dist)

    C_x = zeros(T, n_dist)
    C_th = zeros(T, n_th)
    C_r = zero(T)
    C_w = zero(T)

    L_x = zeros(T, n_dist)
    L_th = zeros(T, n_th)
    L_r = zero(T)
    L_w = zero(T)

    # Precompute steady-state labor on quadrature nodes if endogenous labor.
    n_quad_ss = has_labor ? Matrix{T}(undef, nq, n_e) : zeros(T, 0, 0)
    n0_ss = has_labor ? Vector{T}(undef, n_e) : zeros(T, 0)
    if has_labor
        @inbounds for j in 1:n_e
            we = w_ss_val * income.states[j]
            if ls.kind === :ghh
                nj = labor_supply(ls, we)
                n0_ss[j] = nj
                for k in 1:nq
                    n_quad_ss[k, j] = nj
                end
            else
                n0_ss[j] = labor_supply(ls, we, T(ip.utility_prime(c0_pre[j])))
                for k in 1:nq
                    n_quad_ss[k, j] = labor_supply(ls, we, T(ip.utility_prime(C_pre[k, j])))
                end
            end
        end
    end

    # Aggregate consumption & labor sensitivities wrt entering distribution x_{t-1}.
    @inbounds for j in 1:n_e
        mj = mass[j]
        mj <= zero(T) && continue
        qj = point_mass ? (one(T) - atom_ss[j]) : one(T)
        Dj = D_list[j]
        e_j = income.states[j]
        for r in 1:n_moments
            col = _win_index(j, r, n_e)
            acc_c = zero(T)
            acc_l = zero(T)
            for k in 1:nq
                dkr = Dj[k, r]
                acc_c += C_pre[k, j] * dkr
                if has_labor
                    acc_l += n_quad_ss[k, j] * dkr
                end
            end
            C_x[col] = mj * qj * acc_c
            if has_labor
                L_x[col] = mj * qj * e_j * acc_l
            end
        end
        if point_mass
            c_int_mean = zero(T)
            l_int_mean = zero(T)
            for k in 1:nq
                pk = P_ss[k, j]
                c_int_mean += pk * C_pre[k, j]
                if has_labor
                    l_int_mean += pk * n_quad_ss[k, j]
                end
            end
            C_x[n_mom + j] = mj * (c0_pre[j] - c_int_mean)
            if has_labor
                L_x[n_mom + j] = mj * e_j * (n0_ss[j] - l_int_mean)
            end
        end
    end

    # Helper accumulating a single point's savings perturbation da' = a_r dr + a_w dw + a_th' θ
    # into J_th, J_r, J_w (both smooth interior nodes and unconstrained atom).
    @inline function _accum_da_push!(j::Int, weight_j::T, a_next_val::T,
                                     da_r::T, da_w::T, da_c_scale::T,
                                     phi_j::AbstractVector{T}, nc_j::Int, th0::Int)
        @inbounds for jp in 1:n_e
            mass_next[jp] <= zero(T) && continue
            q_p = point_mass ? max(one(T) - atom_base[jp], T(1e-12)) : one(T)
            w_eff = (Pi[j, jp] * mass[j] / mass_next[jp]) * weight_j / q_p
            w_eff == zero(T) && continue
            m1_p = M_base[jp, 1]
            s_jp = s_scale[jp]
            dev = a_next_val - m1_p

            # i = 1
            row1 = _win_index(jp, 1, n_e)
            c1 = w_eff / s_jp
            J_r[row1] += c1 * da_r
            J_w[row1] += c1 * da_w
            for l in 1:nc_j
                J_th[row1, th0 + l - 1] += c1 * da_c_scale * phi_j[l]
            end

            # i = 2..n_moments
            dev_p = one(T)
            for i in 2:n_moments
                dev_p *= dev               # dev^(i-1)
                cm_prev = i == 2 ? zero(T) : M_base[jp, i - 1]
                ci = w_eff * T(i) * (dev_p - cm_prev) / s_jp^i
                rowi = _win_index(jp, i, n_e)
                J_r[rowi] += ci * da_r
                J_w[rowi] += ci * da_w
                for l in 1:nc_j
                    J_th[rowi, th0 + l - 1] += ci * da_c_scale * phi_j[l]
                end
            end
        end
    end

    # Quadrature-node policy pushforward + consumption/labor policy integrals.
    @inbounds for j in 1:n_e
        e_j = income.states[j]
        mj = mass[j]
        qj = point_mass ? (one(T) - atom_ss[j]) : one(T)
        nc_j = nc_v[j]
        th0 = th_offsets[j]
        phi_j = view(phi_buf, 1:nc_j)

        # (a) Interior quadrature nodes
        for k in 1:nq
            pk = P_ss[k, j]
            pk <= zero(T) && continue
            ak = nodes[k]
            a_nxt = A_pre[k, j]
            c_val = C_pre[k, j]
            bd = _winberry_budget_derivs(ip, ak, e_j, ss.prices, model,
                                         a_nxt, c_val, p_rp, p_rm, p_wp, p_wm,
                                         dr_fd, dw_fd)
            unconstr = nc_j > 0 && a_nxt > a_min + eps_pin && ak >= a_lo_v[j]
            w_tot = mj * qj * pk

            if unconstr
                uk = _winberry_cheb_u(ak, a_lo_v[j], piv_v[j], lspan_v[j])
                _winberry_cheb_eval!(phi_j, uk)
                # Consumption: dc_t = Φ' θ_t + dc_dw_ghh dw_t
                C_w += w_tot * bd.dc_dw_ghh
                for l in 1:nc_j
                    C_th[th0 + l - 1] += w_tot * phi_j[l]
                end
                # Labor: dn_t = dn_dw dw_t + dn_dc Φ' θ_t
                if has_labor
                    L_w += w_tot * e_j * bd.dn_dw
                    if bd.dn_dc != zero(T)
                        for l in 1:nc_j
                            L_th[th0 + l - 1] += w_tot * e_j * bd.dn_dc * phi_j[l]
                        end
                    end
                end
                # Savings pushforward (skip upper-ceiling clamped nodes)
                if a_nxt < a_max - eps_pin
                    _accum_da_push!(j, qj * pk, a_nxt, bd.m_r, bd.m_w,
                                    -(one(T) + bd.eta_c), phi_j, nc_j, th0)
                end
            else
                # Constrained node: da'_t = 0, dc_t = c_constr_r dr_t + (c_constr_w + dc_dw_ghh) dw_t
                C_r += w_tot * bd.c_constr_r
                C_w += w_tot * (bd.c_constr_w + bd.dc_dw_ghh)
                if has_labor
                    L_r += w_tot * e_j * bd.dn_dc * bd.c_constr_r
                    L_w += w_tot * e_j * (bd.dn_dw + bd.dn_dc * bd.c_constr_w)
                end
            end
        end

        # (b) Explicit point-mass atom at a_min (when point_mass=true)
        if point_mass
            aj = atom_ss[j]
            if aj > zero(T)
                bd0 = _winberry_budget_derivs(ip, a_min, e_j, ss.prices, model,
                                              a0_pre[j], c0_pre[j], p_rp, p_rm,
                                              p_wp, p_wm, dr_fd, dw_fd)
                w0_tot = mj * aj
                unconstr0 = nc_j > 0 && a0_pre[j] > a_min + eps_pin
                if unconstr0
                    u0 = _winberry_cheb_u(a_min, a_lo_v[j], piv_v[j], lspan_v[j])
                    _winberry_cheb_eval!(phi_j, u0)
                    C_w += w0_tot * bd0.dc_dw_ghh
                    for l in 1:nc_j
                        C_th[th0 + l - 1] += w0_tot * phi_j[l]
                    end
                    if has_labor
                        L_w += w0_tot * e_j * bd0.dn_dw
                        if bd0.dn_dc != zero(T)
                            for l in 1:nc_j
                                L_th[th0 + l - 1] += w0_tot * e_j * bd0.dn_dc * phi_j[l]
                            end
                        end
                    end
                    if a0_pre[j] < a_max - eps_pin
                        _accum_da_push!(j, aj, a0_pre[j], bd0.m_r, bd0.m_w,
                                        -(one(T) + bd0.eta_c), phi_j, nc_j, th0)
                    end
                else
                    C_r += w0_tot * bd0.c_constr_r
                    C_w += w0_tot * (bd0.c_constr_w + bd0.dc_dw_ghh)
                    if has_labor
                        L_r += w0_tot * e_j * bd0.dn_dc * bd0.c_constr_r
                        L_w += w0_tot * e_j * (bd0.dn_dw + bd0.dn_dc * bd0.c_constr_w)
                    end
                end
            end

            # (c) Leibniz boundary term at moving borrowing-constraint cutoff a*_j
            if has_cutoff[j] && nc_j > 0 && qj > zero(T)
                a_star = a_lo_v[j]
                g_star = parametric_density(fam_ss.densities[j], a_star)
                if isfinite(g_star) && g_star > zero(T)
                    c_star = -qj * g_star / cutoff_slope[j]
                    c_star_val = max(_linear_interp(a_grid, view(c_pol_ss, :, j), a_star), T(1e-12))
                    bds = _winberry_budget_derivs(ip, a_star, e_j, ss.prices, model,
                                                  a_min, c_star_val, p_rp, p_rm,
                                                  p_wp, p_wm, dr_fd, dw_fd)
                    _winberry_cheb_eval!(phi_j, -one(T))
                    da_s_r = bds.m_r
                    da_s_w = bds.m_w
                    da_s_c = -(one(T) + bds.eta_c)

                    for jp in 1:n_e
                        mass_next[jp] <= zero(T) && continue
                        w_tr = Pi[j, jp] * mass[j] / mass_next[jp]
                        w_tr <= zero(T) && continue
                        q_p = max(one(T) - atom_base[jp], T(1e-12))
                        m1_p = M_base[jp, 1]
                        s_jp = s_scale[jp]
                        coeff_pin = w_tr * c_star

                        # Atom row
                        row_a = n_mom + jp
                        J_r[row_a] += coeff_pin * da_s_r
                        J_w[row_a] += coeff_pin * da_s_w
                        for l in 1:nc_j
                            J_th[row_a, th0 + l - 1] += coeff_pin * da_s_c * phi_j[l]
                        end

                        # Interior mean row (exact capital-conserving quotient term)
                        dm1_factor = (m1_p - a_min) * coeff_pin / q_p
                        row1 = _win_index(jp, 1, n_e)
                        J_r[row1] += (dm1_factor / s_jp) * da_s_r
                        J_w[row1] += (dm1_factor / s_jp) * da_s_w
                        for l in 1:nc_j
                            J_th[row1, th0 + l - 1] += (dm1_factor / s_jp) * da_s_c * phi_j[l]
                        end

                        # Interior higher central moment rows
                        dev0 = a_min - m1_p
                        dev_p = dev0
                        for i in 2:n_moments
                            dev_p *= dev0
                            cm_prev = i == 2 ? zero(T) : M_base[jp, i - 1]
                            mi_p = M_base[jp, i]
                            dmi_factor = -((dev_p - mi_p) * coeff_pin / q_p) -
                                         T(i) * cm_prev * dm1_factor
                            rowi = _win_index(jp, i, n_e)
                            s_pow = s_jp^i
                            J_r[rowi] += (dmi_factor / s_pow) * da_s_r
                            J_w[rowi] += (dmi_factor / s_pow) * da_s_w
                            for l in 1:nc_j
                                J_th[rowi, th0 + l - 1] += (dmi_factor / s_pow) * da_s_c * phi_j[l]
                            end
                        end
                    end
                end
            end
        end
    end

    # ── Step 8: Assemble joint Chebyshev-Euler + Winberry-moment QZ system ───
    # Solve f_lead * E_t[y_{t+1}] + f_0 * y_t + f_1 * y_{t-1} + f_eps * eps_t = 0
    # where x_t is end-of-period-t distribution (x_{t-1} enters period t!).
    idx_x = 1:n_dist
    idx_shock = n_dist + 1
    idx_th = (n_dist + 2):(n_dist + 1 + n_th)

    if model === :huggett
        rho_e = T(get(het_params, :rho_e, get(het_params, :rho_z, T(0.9))))
        sigma_e = T(get(het_params, :sigma_e, get(het_params, :sigma_z, one(T))))
        idx_r = n_dist + 2 + n_th
        n_y = idx_r

        f_0 = zeros(T, n_y, n_y)
        f_1 = zeros(T, n_y, n_y)
        f_lead = zeros(T, n_y, n_y)
        f_eps = zeros(T, n_y, 1)

        # (1) Distribution law of motion: x_t - J_M x_{t-1} - J_th θ_t - J_r r_t - J_w w_t = 0
        for i in 1:n_dist
            f_0[i, i] = one(T)
        end
        f_1[idx_x, idx_x] .= -J_M
        f_0[idx_x, idx_th] .= -J_th
        f_0[idx_x, idx_r] .= -J_r
        f_0[idx_x, idx_shock] .= -J_w

        # (2) Exogenous endowment shock: w_t - rho_e w_{t-1} - sigma_e eps_t = 0
        f_0[idx_shock, idx_shock] = one(T)
        f_1[idx_shock, idx_shock] = -rho_e
        f_eps[idx_shock, 1] = -sigma_e

        # (3) Chebyshev collocation Euler block (ex-ante risk-free bond rate r_t)
        phi_next = Vector{T}(undef, maximum(nc_v))
        for j in 1:n_e
            nc_j = nc_v[j]
            nc_j == 0 && continue
            e_j = income.states[j]
            th0 = th_offsets[j]
            phi_j = view(phi_buf, 1:nc_j)
            for i in 1:nc_j
                row = n_dist + 1 + th0 + i - 1
                ui = -cos(T(2 * i - 1) * T(pi) / T(2 * nc_j))
                ai = _winberry_cheb_a(ui, a_lo_v[j], piv_v[j], lspan_v[j])
                _winberry_cheb_eval!(phi_j, ui)

                a_nxt = clamp(_linear_interp(a_grid, view(a_pol_ss, :, j), ai), a_min, a_max)
                c_val = max(_linear_interp(a_grid, view(c_pol_ss, :, j), ai), T(1e-12))
                bd = _winberry_budget_derivs(ip, ai, e_j, ss.prices, model,
                                             a_nxt, c_val, p_rp, p_rm, p_wp, p_wm,
                                             dr_fd, dw_fd)
                kappa0 = _winberry_kappa(ip.utility_prime, bd.c_tilde)

                # Normalized Euler weights q_tilde[jp] summing to 1 at steady state
                q_w = zeros(T, n_e)
                kappa_p = zeros(T, n_e)
                ca_p = zeros(T, n_e)
                c_next_v = zeros(T, n_e)
                q_sum = zero(T)
                for jp in 1:n_e
                    p_tr = Pi[j, jp]
                    p_tr <= zero(T) && continue
                    c_np = max(_linear_interp(a_grid, view(c_pol_ss, :, jp), a_nxt), T(1e-12))
                    c_next_v[jp] = c_np
                    c_np_tilde = c_np
                    if has_labor && ls.kind === :ghh
                        _, _, d_np = _ghh_net_income(ls, w_ss_val * income.states[jp])
                        c_np_tilde = max(c_np - d_np, T(1e-12))
                    end
                    qw = p_tr * T(ip.utility_prime(c_np_tilde))
                    q_w[jp] = qw
                    q_sum += qw
                    kappa_p[jp] = _winberry_kappa(ip.utility_prime, c_np_tilde)
                    ca_p[jp] = _linear_interp_slope(a_grid, view(c_pol_ss, :, jp), a_nxt)
                end
                q_sum > zero(T) && (q_w ./= q_sum)

                gamma_fut = zero(T)
                c_lead_r = zero(T)
                c_lead_w = zero(T)
                for jp in 1:n_e
                    qw = q_w[jp]
                    qw <= zero(T) && continue
                    gamma_fut += qw * kappa_p[jp] * ca_p[jp]
                    nc_jp = nc_v[jp]
                    if nc_jp > 0 && a_nxt >= a_lo_v[jp]
                        u_np = _winberry_cheb_u(a_nxt, a_lo_v[jp], piv_v[jp], lspan_v[jp])
                        phi_np = view(phi_next, 1:nc_jp)
                        _winberry_cheb_eval!(phi_np, u_np)
                        col0 = n_dist + 1 + th_offsets[jp]
                        for l in 1:nc_jp
                            f_lead[row, col0 + l - 1] += qw * kappa_p[jp] * phi_np[l]
                        end
                    else
                        a_nxt_jp = clamp(_linear_interp(a_grid, view(a_pol_ss, :, jp), a_nxt), a_min, a_max)
                        bd_np = _winberry_budget_derivs(ip, a_nxt, income.states[jp], ss.prices, model,
                                                        a_nxt_jp, c_next_v[jp], p_rp, p_rm, p_wp, p_wm,
                                                        dr_fd, dw_fd)
                        c_lead_r += qw * kappa_p[jp] * bd_np.c_constr_r
                        c_lead_w += qw * kappa_p[jp] * bd_np.c_constr_w
                    end
                end

                # Current policy coefficient
                col0_j = n_dist + 1 + th0
                c_th_coeff = -(kappa0 + gamma_fut * (one(T) + bd.eta_c))
                for l in 1:nc_j
                    f_0[row, col0_j + l - 1] += c_th_coeff * phi_j[l]
                end
                # Rate r_t (contemporaneous in ex-ante bond Euler & budget) and lead r_{t+1} (if constrained tomorrow)
                f_0[row, idx_r] += gamma_fut * bd.m_r - bd.R_euler_r / bd.R_ss
                if c_lead_r != zero(T)
                    f_lead[row, idx_r] += c_lead_r
                end
                # Endowment w_t (contemporaneous + E_t[w_{t+1}] = rho_e w_t)
                f_0[row, idx_shock] += gamma_fut * bd.m_w + c_lead_w * rho_e
            end
        end

        # (4) Bond market clearing: ∫a'_t dμ_t = 0  ⇔  K_load' x_t = 0
        f_0[idx_r, idx_x] .= K_load

        qz = _solve_qz_quadratic(f_0, f_1, f_lead, f_eps; sparse=false)
        (qz.eu == [1, 1] && all(isfinite, qz.G) && all(isfinite, qz.impact)) ||
            @warn "Winberry (Huggett): QZ solve returned eu=$(qz.eu), residual=$(qz.residual)."

        n_state = n_dist + 1
        G1 = zeros(T, n_state, n_state)
        G1[1:n_dist, 1:n_dist] .= view(qz.G, idx_x, idx_x)
        G1[1:n_dist, n_state] .= view(qz.G, idx_x, idx_shock)
        G1[n_state, n_state] = rho_e

        impact_vec = zeros(T, n_state, 1)
        impact_vec[1:n_dist, 1] .= view(qz.impact, idx_x, 1)
        impact_vec[n_state, 1] = sigma_e

        # Observables: ["r", "C"] with y_t = C_obs s_t + D_obs ε_t, s_t = [x_{t-1}; w_{t-1}]
        obs_names = String["r", "C"]
        C_obs = zeros(T, 2, n_state)
        D_obs = zeros(T, 2, 1)

        # Row 1: r_t
        C_obs[1, 1:n_dist] .= view(qz.G, idx_r, idx_x)
        C_obs[1, n_state] = qz.G[idx_r, idx_shock]
        D_obs[1, 1] = qz.impact[idx_r, 1]

        # Row 2: C_t = C_x' x_{t-1} + C_th' θ_t + C_r r_t + C_w w_t
        G_th_x = view(qz.G, idx_th, idx_x)
        G_th_w = view(qz.G, idx_th, idx_shock)
        M_th = view(qz.impact, idx_th, 1)
        C_obs[2, 1:n_dist] .= C_x .+ transpose(G_th_x) * C_th .+ C_r .* view(C_obs, 1, 1:n_dist)
        C_obs[2, n_state] = dot(C_th, G_th_w) + C_r * C_obs[1, n_state] + C_w * rho_e
        D_obs[2, 1] = dot(C_th, M_th) + C_r * D_obs[1, 1] + C_w * sigma_e

        _reiter_warn_unstable(G1, "Huggett/Winberry")
        return G1, impact_vec, n_dist, explained, basis, C_obs, D_obs, obs_names
    end

    # ── Aiyagari (Production Economy) ────────────────────────────────────────
    alpha_val = T(het_params[:alpha])
    delta_val = T(het_params[:delta])
    Z_val     = T(get(het_params, :Z, one(T)))
    rho_z     = T(het_params[:rho_z])
    sigma_z   = T(get(het_params, :sigma_z, one(T)))
    K_ss      = ss.aggregates[:K]
    r_ss      = ss.prices[:r]
    w_ss      = ss.prices[:w]
    L_ss      = has_labor ? ss.aggregates[:L] : T(get(het_params, :L, one(T)))
    Y_ss      = get(ss.aggregates, :Y, Z_val * K_ss^alpha_val * L_ss^(one(T) - alpha_val))

    dr_dK, dw_dK, dr_dZ, dw_dZ =
        _aiyagari_foc_derivatives(r_ss, w_ss, K_ss, alpha_val, delta_val, Z_val)
    dr_dL = has_labor ? (one(T) - alpha_val) * (r_ss + delta_val) / L_ss : zero(T)
    dw_dL = has_labor ? -alpha_val * w_ss / L_ss : zero(T)
    dY_dK = alpha_val * Y_ss / K_ss
    dY_dZ = Y_ss / Z_val
    dY_dL = has_labor ? (one(T) - alpha_val) * Y_ss / L_ss : zero(T)

    idx_L = has_labor ? (n_dist + 2 + n_th) : 0
    n_y = has_labor ? idx_L : (n_dist + 1 + n_th)

    f_0 = zeros(T, n_y, n_y)
    f_1 = zeros(T, n_y, n_y)
    f_lead = zeros(T, n_y, n_y)
    f_eps = zeros(T, n_y, 1)

    # (1) Distribution law of motion:
    #     x_t - J_M x_{t-1} - J_th θ_t - J_r dr_t - J_w dw_t = 0
    #     with dr_t = dr_dK K_load' x_{t-1} + dr_dZ Z_t + dr_dL L_t,
    #          dw_t = dw_dK K_load' x_{t-1} + dw_dZ Z_t + dw_dL L_t.
    for i in 1:n_dist
        f_0[i, i] = one(T)
    end
    J_K_col = J_r .* dr_dK .+ J_w .* dw_dK
    J_Z_col = J_r .* dr_dZ .+ J_w .* dw_dZ
    f_1[idx_x, idx_x] .= -J_M .- J_K_col * transpose(K_load)
    f_0[idx_x, idx_shock] .= -J_Z_col
    f_0[idx_x, idx_th] .= -J_th
    if has_labor
        f_0[idx_x, idx_L] .= -(J_r .* dr_dL .+ J_w .* dw_dL)
    end

    # (2) TFP AR(1) shock: Z_t - rho_z Z_{t-1} - sigma_z eps_t = 0
    f_0[idx_shock, idx_shock] = one(T)
    f_1[idx_shock, idx_shock] = -rho_z
    f_eps[idx_shock, 1] = -sigma_z

    # (3) Chebyshev collocation Euler block (ex-post capital return E_t[dr_{t+1}])
    phi_next = Vector{T}(undef, maximum(nc_v))
    for j in 1:n_e
        nc_j = nc_v[j]
        nc_j == 0 && continue
        e_j = income.states[j]
        th0 = th_offsets[j]
        phi_j = view(phi_buf, 1:nc_j)
        for i in 1:nc_j
            row = n_dist + 1 + th0 + i - 1
            ui = -cos(T(2 * i - 1) * T(pi) / T(2 * nc_j))
            ai = _winberry_cheb_a(ui, a_lo_v[j], piv_v[j], lspan_v[j])
            _winberry_cheb_eval!(phi_j, ui)

            a_nxt = clamp(_linear_interp(a_grid, view(a_pol_ss, :, j), ai), a_min, a_max)
            c_val = max(_linear_interp(a_grid, view(c_pol_ss, :, j), ai), T(1e-12))
            bd = _winberry_budget_derivs(ip, ai, e_j, ss.prices, model,
                                         a_nxt, c_val, p_rp, p_rm, p_wp, p_wm,
                                         dr_fd, dw_fd)
            kappa0 = _winberry_kappa(ip.utility_prime, bd.c_tilde)

            q_w = zeros(T, n_e)
            kappa_p = zeros(T, n_e)
            ca_p = zeros(T, n_e)
            c_next_v = zeros(T, n_e)
            q_sum = zero(T)
            for jp in 1:n_e
                p_tr = Pi[j, jp]
                p_tr <= zero(T) && continue
                c_np = max(_linear_interp(a_grid, view(c_pol_ss, :, jp), a_nxt), T(1e-12))
                c_next_v[jp] = c_np
                c_np_tilde = c_np
                if has_labor && ls.kind === :ghh
                    _, _, d_np = _ghh_net_income(ls, w_ss * income.states[jp])
                    c_np_tilde = max(c_np - d_np, T(1e-12))
                end
                qw = p_tr * T(ip.utility_prime(c_np_tilde))
                q_w[jp] = qw
                q_sum += qw
                kappa_p[jp] = _winberry_kappa(ip.utility_prime, c_np_tilde)
                ca_p[jp] = _linear_interp_slope(a_grid, view(c_pol_ss, :, jp), a_nxt)
            end
            q_sum > zero(T) && (q_w ./= q_sum)

            gamma_fut = zero(T)
            c_lead_r = -bd.R_euler_r / bd.R_ss
            c_lead_w = zero(T)
            for jp in 1:n_e
                qw = q_w[jp]
                qw <= zero(T) && continue
                gamma_fut += qw * kappa_p[jp] * ca_p[jp]
                nc_jp = nc_v[jp]
                if nc_jp > 0 && a_nxt >= a_lo_v[jp]
                    u_np = _winberry_cheb_u(a_nxt, a_lo_v[jp], piv_v[jp], lspan_v[jp])
                    phi_np = view(phi_next, 1:nc_jp)
                    _winberry_cheb_eval!(phi_np, u_np)
                    col0 = n_dist + 1 + th_offsets[jp]
                    for l in 1:nc_jp
                        f_lead[row, col0 + l - 1] += qw * kappa_p[jp] * phi_np[l]
                    end
                else
                    a_nxt_jp = clamp(_linear_interp(a_grid, view(a_pol_ss, :, jp), a_nxt), a_min, a_max)
                    bd_np = _winberry_budget_derivs(ip, a_nxt, income.states[jp], ss.prices, model,
                                                    a_nxt_jp, c_next_v[jp], p_rp, p_rm, p_wp, p_wm,
                                                    dr_fd, dw_fd)
                    c_lead_r += qw * kappa_p[jp] * bd_np.c_constr_r
                    c_lead_w += qw * kappa_p[jp] * bd_np.c_constr_w
                end
            end

            # Current policy coefficient
            col0_j = n_dist + 1 + th0
            c_th_coeff = -(kappa0 + gamma_fut * (one(T) + bd.eta_c))
            for l in 1:nc_j
                f_0[row, col0_j + l - 1] += c_th_coeff * phi_j[l]
            end

            # Current prices dr_t, dw_t (depend on predetermined K_t = K_load' x_{t-1}, Z_t, L_t)
            c_cur_r = gamma_fut * bd.m_r
            c_cur_w = gamma_fut * bd.m_w
            c_cur_K = c_cur_r * dr_dK + c_cur_w * dw_dK
            c_cur_Z = c_cur_r * dr_dZ + c_cur_w * dw_dZ
            @inbounds for d in 1:n_dist
                f_1[row, d] += c_cur_K * K_load[d]
            end
            f_0[row, idx_shock] += c_cur_Z
            if has_labor
                f_0[row, idx_L] += c_cur_r * dr_dL + c_cur_w * dw_dL
            end

            # Next-period prices E_t[dr_{t+1}], E_t[dw_{t+1}]
            #   K_{t+1} = K_load' x_t (contemporaneous in y_t!)
            #   E_t[Z_{t+1}] = rho_z Z_t (contemporaneous in y_t!)
            c_nxt_K = c_lead_r * dr_dK + c_lead_w * dw_dK
            c_nxt_Z = (c_lead_r * dr_dZ + c_lead_w * dw_dZ) * rho_z
            @inbounds for d in 1:n_dist
                f_0[row, d] += c_nxt_K * K_load[d]
            end
            f_0[row, idx_shock] += c_nxt_Z
            if has_labor
                f_lead[row, idx_L] += c_lead_r * dr_dL + c_lead_w * dw_dL
            end
        end
    end

    # (4) Endogenous labor market clearing (if applicable)
    if has_labor
        f_0[idx_L, idx_L] = one(T) - (L_r * dr_dL + L_w * dw_dL)
        f_0[idx_L, idx_shock] = -(L_r * dr_dZ + L_w * dw_dZ)
        f_0[idx_L, idx_th] .= -L_th
        f_1[idx_L, idx_x] .= -L_x .- (L_r * dr_dK + L_w * dw_dK) .* K_load
    end

    qz = _solve_qz_quadratic(f_0, f_1, f_lead, f_eps; sparse=false)
    (qz.eu == [1, 1] && all(isfinite, qz.G) && all(isfinite, qz.impact)) ||
        @warn "Winberry (Aiyagari): QZ solve returned eu=$(qz.eu), residual=$(qz.residual)."

    # ── Step 9: Reduced state space s_t = [x_{t-1}; Z_{t-1}] (size n_dist + 1) ─
    n_state = n_dist + 1
    G1 = zeros(T, n_state, n_state)
    G1[1:n_dist, 1:n_dist] .= view(qz.G, idx_x, idx_x)
    G1[1:n_dist, n_state] .= view(qz.G, idx_x, idx_shock)
    G1[n_state, n_state] = rho_z

    impact_vec = zeros(T, n_state, 1)
    impact_vec[1:n_dist, 1] .= view(qz.impact, idx_x, 1)
    impact_vec[n_state, 1] = sigma_z

    # Observables: ["K", "r", "w", "Y", "C"] (+ "L" if endogenous labor)
    obs_names = has_labor ? String["K", "r", "w", "Y", "C", "L"] :
                            String["K", "r", "w", "Y", "C"]
    n_obs = length(obs_names)
    C_obs = zeros(T, n_obs, n_state)
    D_obs = zeros(T, n_obs, 1)

    # Row 1: predetermined K_t = K_load' x_{t-1} (EXACT zero impact jump!)
    C_obs[1, 1:n_dist] .= K_load
    D_obs[1, 1] = zero(T)

    # Labor row (row 6 if present), needed for r, w, Y
    GL_x = has_labor ? vec(view(qz.G, idx_L, idx_x)) : zeros(T, n_dist)
    GL_Z = has_labor ? qz.G[idx_L, idx_shock] : zero(T)
    ML_1 = has_labor ? qz.impact[idx_L, 1] : zero(T)

    # Row 2: r_t
    C_obs[2, 1:n_dist] .= dr_dK .* K_load .+ dr_dL .* GL_x
    C_obs[2, n_state] = dr_dZ * rho_z + dr_dL * GL_Z
    D_obs[2, 1] = dr_dZ * sigma_z + dr_dL * ML_1

    # Row 3: w_t
    C_obs[3, 1:n_dist] .= dw_dK .* K_load .+ dw_dL .* GL_x
    C_obs[3, n_state] = dw_dZ * rho_z + dw_dL * GL_Z
    D_obs[3, 1] = dw_dZ * sigma_z + dw_dL * ML_1

    # Row 4: Y_t
    C_obs[4, 1:n_dist] .= dY_dK .* K_load .+ dY_dL .* GL_x
    C_obs[4, n_state] = dY_dZ * rho_z + dY_dL * GL_Z
    D_obs[4, 1] = dY_dZ * sigma_z + dY_dL * ML_1

    # Row 5: C_t = C_x' x_{t-1} + C_th' θ_t + C_r r_t + C_w w_t
    G_th_x = view(qz.G, idx_th, idx_x)
    G_th_Z = view(qz.G, idx_th, idx_shock)
    M_th = view(qz.impact, idx_th, 1)
    C_obs[5, 1:n_dist] .= C_x .+ transpose(G_th_x) * C_th .+
                          C_r .* view(C_obs, 2, 1:n_dist) .+
                          C_w .* view(C_obs, 3, 1:n_dist)
    C_obs[5, n_state] = dot(C_th, G_th_Z) + C_r * C_obs[2, n_state] + C_w * C_obs[3, n_state]
    D_obs[5, 1] = dot(C_th, M_th) + C_r * D_obs[2, 1] + C_w * D_obs[3, 1]

    if has_labor
        C_obs[6, 1:n_dist] .= GL_x
        C_obs[6, n_state] = GL_Z
        D_obs[6, 1] = ML_1
    end

    _reiter_warn_unstable(G1, "Aiyagari/Winberry")
    return G1, impact_vec, n_dist, explained, basis, C_obs, D_obs, obs_names
end

"""
    _winberry_basis_matrix(M_ss, mass, grid, nodes, weights, s_scale;
                           dm_step=1e-4, lambda_warm=nothing, atom=nothing,
                           n_quad=4, family_pre=nothing, P_pre=nothing) → Matrix{T}

Exact analytic `N × n_dist` map from a standardized moment (and optional
borrowing-constraint atom) deviation to the corresponding Young histogram
deviation `d_dev = basis · x`.

Computed directly via the QR-whitened Fisher-information exponential-family
derivatives ([`_winberry_cell_prob_derivs`](@ref)) with zero finite differences
and zero Newton re-fits. Every column sums to zero to machine precision.
"""
function _winberry_basis_matrix(M_ss::AbstractMatrix{T}, mass::AbstractVector{T},
                                 grid::HAGrid{T}, nodes::Vector{T}, weights::Vector{T},
                                 s_scale::AbstractVector{T};
                                 dm_step::T=T(1e-4),
                                 lambda_warm::Union{Nothing,Vector{Vector{T}}}=nothing,
                                 atom::Union{Nothing,AbstractVector{T}}=nothing,
                                 n_quad::Int=4,
                                 family_pre::Union{Nothing,WinberryFamily{T}}=nothing,
                                 P_pre::Union{Nothing,AbstractMatrix{T}}=nothing
                                 ) where {T<:AbstractFloat}
    n_e, n_m = size(M_ss)
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_mom = n_e * n_m
    has_atom = atom !== nothing
    n_dist = has_atom ? n_e * (n_m + 1) : n_mom
    basis = zeros(T, n_a * n_e, n_dist)

    fam = family_pre === nothing ?
          _build_family(M_ss, mass, nodes, weights, grid; lambda_warm=lambda_warm) :
          family_pre
    edges = _cell_edges(a_grid, fam.bounds)
    nodes_c, weights_c = _composite_quadrature(edges, n_quad)

    for j in 1:n_e
        mj = mass[j]
        mj <= zero(T) && continue
        pd = fam.densities[j]
        p_main = P_pre === nothing ? _density_weights(pd, nodes, weights) : view(P_pre, :, j)
        p_cell = _density_weights(pd, nodes_c, weights_c)
        D_cell = _winberry_cell_prob_derivs(nodes, p_main, nodes_c, p_cell,
                                            pd.center, pd.scale, _implied_mu(pd))
        qj = has_atom ? (one(T) - clamp(atom[j], zero(T), one(T))) : one(T)
        row_off = (j - 1) * n_a

        @inbounds for r in 1:n_m
            col = _win_index(j, r, n_e)
            for s in 1:n_a
                acc = zero(T)
                base_q = (s - 1) * n_quad
                for q in 1:n_quad
                    acc += D_cell[base_q + q, r]
                end
                basis[row_off + s, col] = mj * qj * acc
            end
        end

        if has_atom
            col_a = n_mom + j
            @inbounds for s in 1:n_a
                cell_p = zero(T)
                base_q = (s - 1) * n_quad
                for q in 1:n_quad
                    cell_p += p_cell[base_q + q]
                end
                basis[row_off + s, col_a] = s == 1 ? mj * (one(T) - cell_p) : -mj * cell_p
            end
        end
    end
    return basis
end

"""
    _winberry_explained(ss, grid, income, M_ss, mass, s_scale, J_M, K_load, a_pol;
                        n_sim=200, rng=nothing, atom=nothing) → T

Fraction of the aggregate-capital response that the moment (and optional atom)
state reproduces against random mass-weighted histogram perturbations.
"""
function _winberry_explained(ss::HASteadyState{T}, grid::HAGrid{T},
                              income::IncomeProcess{T}, M_ss::AbstractMatrix{T},
                              mass::AbstractVector{T}, s_scale::AbstractVector{T},
                              J_M::AbstractMatrix{T}, K_load::AbstractVector{T},
                              a_pol::AbstractMatrix{T};
                              n_sim::Int=200,
                              rng::Union{Nothing,AbstractRNG}=nothing,
                              atom::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    a_grid = grid.grids[1]
    n_a = length(a_grid)
    n_e = grid.n_income
    N = n_a * n_e
    n_e_m = size(M_ss, 2)
    n_mom = n_e * n_e_m
    has_atom = atom !== nothing
    n_dist = has_atom ? n_e * (n_e_m + 1) : n_mom
    rng_actual = isnothing(rng) ? Random.Xoshiro(1234) : rng

    Lambda = _build_transition_matrix(collect(T, a_pol), grid, income)
    a_vec = zeros(T, N)
    @inbounds for j in 1:n_e, i in 1:n_a
        a_vec[(j - 1) * n_a + i] = a_grid[i]
    end

    # P = ∂x/∂d, exact.
    P = zeros(T, n_dist, N)
    @inbounds for j in 1:n_e
        mass[j] <= zero(T) && continue
        mu = M_ss[j, 1]
        if !has_atom
            for k in 1:n_a
                dev = a_grid[k] - mu
                col = (j - 1) * n_a + k
                P[_win_index(j, 1, n_e), col] = dev / (mass[j] * s_scale[j])
                dp = dev
                for i in 2:n_e_m
                    dp *= dev
                    cm_prev = i == 2 ? zero(T) : M_ss[j, i - 1]
                    raw = (dp - T(i) * cm_prev * dev - M_ss[j, i]) / mass[j]
                    P[_win_index(j, i, n_e), col] = raw / s_scale[j]^i
                end
            end
        else
            qj = max(one(T) - clamp(atom[j], zero(T), one(T)), T(1e-12))
            q_mass = qj * mass[j]
            P[n_mom + j, (j - 1) * n_a + 1] = one(T) / mass[j]
            for k in 2:n_a
                dev = a_grid[k] - mu
                col = (j - 1) * n_a + k
                P[_win_index(j, 1, n_e), col] = dev / (q_mass * s_scale[j])
                dp = dev
                for i in 2:n_e_m
                    dp *= dev
                    cm_prev = i == 2 ? zero(T) : M_ss[j, i - 1]
                    raw = (dp - T(i) * cm_prev * dev - M_ss[j, i]) / q_mass
                    P[_win_index(j, i, n_e), col] = raw / s_scale[j]^i
                end
            end
        end
    end

    var_full = zero(T)
    var_resid = zero(T)
    n_test = min(n_sim, 100)
    d_ss = vec(ss.distribution)
    for _ in 1:n_test
        delta = randn(rng_actual, T, N) .* d_ss
        @inbounds for j in 1:n_e
            blk = view(delta, ((j - 1) * n_a + 1):(j * n_a))
            blk .-= mean(blk)
        end
        nrm = maximum(abs, delta)
        nrm > zero(T) && (delta .*= T(1e-6) / nrm)
        dK_full = dot(a_vec, Lambda * delta)
        dK_red = dot(K_load, J_M * (P * delta))
        var_full += dK_full^2
        var_resid += (dK_full - dK_red)^2
    end
    explained = var_full > zero(T) ? one(T) - var_resid / var_full : one(T)
    return clamp(explained, zero(T), one(T))
end
