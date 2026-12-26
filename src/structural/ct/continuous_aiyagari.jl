# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Continuous-time heterogeneous-agent model (one asset), solved with the finite-difference
methods of Achdou, Han, Lasry, Lions & Moll (2022): an implicit upwind scheme for the
Hamilton-Jacobi-Bellman (HJB) equation and the Kolmogorov-Forward (Fokker-Planck) equation
for the stationary distribution. The same sparse infinitesimal generator `A` drives both
the HJB (implicitly) and the KFE (via its transpose) — the key elegance of the method.

The household solves, with CRRA utility `u(c)=c^{1-σ}/(1-σ)` (or `log c`), idiosyncratic
labor productivity `z` following a finite-state continuous-time Markov (Poisson) process,
and wealth `a ≥ a_min`:

    ρ v(a,z) = max_c u(c) + ∂_a v(a,z)·(w·z + r·a − c) + Σ_{z'} Q_{z,z'} v(a,z')

with the state-constraint boundary `∂_a v(a_min,z) ≥ u'(w·z + r·a_min)` (saving ≥ 0 at the
borrowing constraint). The stationary density `g` solves `Aᵀ g = 0`, `∫ g = 1`.

# References
- Achdou, Y., Han, J., Lasry, J.-M., Lions, P.-L., & Moll, B. (2022). Income and Wealth
  Distribution in Macroeconomics: A Continuous-Time Approach. *Review of Economic Studies*,
  89(1), 45–86.
- Aiyagari, S. R. (1994). Uninsured Idiosyncratic Risk and Aggregate Saving. *QJE*.
"""


# =============================================================================
# Types
# =============================================================================

"""
    _ct_intensity_matrix(lambda::AbstractVector{T}) -> Matrix{T}

Build the `n_y × n_y` continuous-time Markov intensity (generator) matrix `Q` from a
vector of exit rates `lambda` of length `n_y ≥ 2`. For `n_y == 2` this is
`[-λ₁ λ₁; λ₂ -λ₂]`; for `n_y > 2` each state `j` transitions uniformly to the remaining
`n_y - 1` states at rate `λ_j / (n_y - 1)`.
"""
function _ct_intensity_matrix(lambda::AbstractVector{T}) where {T<:AbstractFloat}
    n_y = length(lambda)
    n_y >= 2 || throw(ArgumentError(
        "CTPoissonIncome: need at least 2 income states, got $n_y."))
    all(>=(zero(T)), lambda) || throw(ArgumentError(
        "CTPoissonIncome: switching intensities lambda must be non-negative."))
    Q = zeros(T, n_y, n_y)
    inv_nm1 = one(T) / T(n_y - 1)
    @inbounds for j in 1:n_y
        rj = lambda[j]
        Q[j, j] = -rj
        rate_other = rj * inv_nm1
        for jp in 1:n_y
            jp == j && continue
            Q[j, jp] = rate_other
        end
    end
    return Q
end

"""
    CTPoissonIncome{T<:AbstractFloat}

Finite-state continuous-time Markov (Poisson) labor-productivity process with `n_y ≥ 2`
states `z`, exit intensities `lambda` (`λ_j = -Q_{jj}`), and `n_y × n_y` infinitesimal
generator matrix `Q` (non-negative off-diagonals, zero row sums).

For the canonical two-state process (`z = [z1, z2]`, `lambda = [λ12, λ21]`), stationary
probabilities are `π1 = λ21 / (λ12 + λ21)` and `π2 = λ12 / (λ12 + λ21)`.

# Fields
- `z::Vector{T}`: length-`n_y` vector of labor productivity states (`n_y ≥ 2`).
- `lambda::Vector{T}`: length-`n_y` vector of state exit intensities (`-diag(Q)`).
- `Q::Matrix{T}`: `n_y × n_y` continuous-time intensity matrix (`Q[j, jp]` is the rate of
  jumping from state `j` to state `jp ≠ j`, with `Q[j, j] = -Σ_{jp ≠ j} Q[j, jp]`).
"""
struct CTPoissonIncome{T<:AbstractFloat}
    z::Vector{T}
    lambda::Vector{T}
    Q::Matrix{T}

    function CTPoissonIncome{T}(z::Vector{T}, lambda::Vector{T},
                                Q::Matrix{T}) where {T<:AbstractFloat}
        n_y = length(z)
        n_y >= 2 || throw(ArgumentError(
            "CTPoissonIncome: need at least 2 income states, got $n_y."))
        length(lambda) == n_y || throw(ArgumentError(
            "CTPoissonIncome: lambda has length $(length(lambda)), expected $n_y matching z."))
        size(Q) == (n_y, n_y) || throw(ArgumentError(
            "CTPoissonIncome: intensity matrix Q has size $(size(Q)), expected ($n_y, $n_y)."))
        new{T}(z, lambda, Q)
    end
end

function CTPoissonIncome{T}(z::Vector{T}, lambda::Vector{T}) where {T<:AbstractFloat}
    Q = _ct_intensity_matrix(lambda)
    return CTPoissonIncome{T}(z, lambda, Q)
end

function CTPoissonIncome{T}(z::Vector{T}, Q::AbstractMatrix{T}) where {T<:AbstractFloat}
    n_y = length(z)
    n_y >= 2 || throw(ArgumentError(
        "CTPoissonIncome: need at least 2 income states, got $n_y."))
    size(Q) == (n_y, n_y) || throw(ArgumentError(
        "CTPoissonIncome: intensity matrix Q has size $(size(Q)), expected ($n_y, $n_y)."))
    Qm = Matrix{T}(Q)
    @inbounds for j in 1:n_y
        off_sum = zero(T)
        row_sum = zero(T)
        for jp in 1:n_y
            q = Qm[j, jp]
            if jp != j
                q >= -sqrt(eps(T)) || throw(ArgumentError(
                    "CTPoissonIncome: off-diagonal intensity Q[$j,$jp] = $q must be >= 0."))
                q_pos = max(q, zero(T))
                Qm[j, jp] = q_pos
                off_sum += q_pos
            end
            row_sum += q
        end
        abs(row_sum) <= T(1e-8) * max(one(T), abs(Qm[j, j])) || throw(ArgumentError(
            "CTPoissonIncome: rows of intensity matrix Q must sum to 0 (row $j sums to $row_sum)."))
        Qm[j, j] = -off_sum
    end
    lam = T[-Qm[j, j] for j in 1:n_y]
    return CTPoissonIncome{T}(z, lam, Qm)
end

function CTPoissonIncome(z::AbstractVector{<:Real}, lambda::AbstractVector{<:Real})
    T = promote_type(eltype(z), eltype(lambda), Float64)
    return CTPoissonIncome{T}(collect(T, z), collect(T, lambda))
end

function CTPoissonIncome(z::AbstractVector{<:Real}, Q::AbstractMatrix{<:Real})
    T = promote_type(eltype(z), eltype(Q), Float64)
    return CTPoissonIncome{T}(collect(T, z), Matrix{T}(Q))
end

"""
    _ct_income_stationary(inc::CTPoissonIncome{T}) -> Vector{T}

Stationary probability distribution `π` of the continuous-time income chain (`Qᵀ π = 0`,
`Σ π_j = 1`). Reduces to the closed-form `[λ₂/(λ₁+λ₂), λ₁/(λ₁+λ₂)]` for two states.
"""
function _ct_income_stationary(inc::CTPoissonIncome{T}) where {T<:AbstractFloat}
    n_y = length(inc.z)
    if n_y == 2
        s = inc.lambda[1] + inc.lambda[2]
        if s > zero(T)
            pi1 = inc.lambda[2] / s
            return T[pi1, one(T) - pi1]
        end
        return fill(one(T) / T(2), 2)
    end
    Q = inc.Q
    M = Matrix{T}(transpose(Q))
    M[n_y, :] .= one(T)
    rhs = zeros(T, n_y)
    rhs[n_y] = one(T)
    pi_v = try
        sol = M \ rhs
        all(isfinite, sol) ? sol : T[]
    catch
        T[]
    end
    if isempty(pi_v) || any(<(-T(1e-10)), pi_v)
        dt_p = T(1e4)
        F = lu(Matrix{T}(I, n_y, n_y) - dt_p * transpose(Q))
        pi_v = fill(one(T) / T(n_y), n_y)
        for _ in 1:200
            pi_next = F \ pi_v
            @inbounds for j in 1:n_y
                pi_next[j] = max(pi_next[j], zero(T))
            end
            s_n = sum(pi_next)
            s_n > zero(T) && (pi_next ./= s_n)
            maximum(abs.(pi_next .- pi_v)) < T(1e-13) && (pi_v = pi_next; break)
            pi_v = pi_next
        end
    end
    @inbounds for j in 1:n_y
        pi_v[j] = max(pi_v[j], zero(T))
    end
    s = sum(pi_v)
    s > zero(T) && (pi_v ./= s)
    return pi_v
end

"""
    CTAiyagari{T<:AbstractFloat}
    CTAiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05, Z=1.0,
               z=[0.1, 0.2], lambda=[0.5, 0.5], a_min=0.0, a_max=30.0, I=500)

Continuous-time Aiyagari model parameters and wealth-grid specification.

Solve stationary equilibrium directly via [`ct_steady_state`](@ref) or
[`solve`](@ref), or compose via [`Presets.continuous_aiyagari`](@ref).

# Fields
- `alpha::T`: capital share in the Cobb-Douglas production function.
- `rho::T`: household subjective discount rate.
- `sigma::T`: coefficient of relative risk aversion (CRRA).
- `delta::T`: capital depreciation rate.
- `Z::T`: aggregate total factor productivity level.
- `income::CTPoissonIncome{T}`: `n_y`-state (`n_y ≥ 2`) continuous-time Markov labor-productivity process.
- `a_min::T`: lower borrowing limit of the wealth grid.
- `a_max::T`: upper bound of the wealth grid.
- `I::Int`: number of wealth grid points.

# Keyword Arguments
- `alpha::Real=0.36`: capital share.
- `rho::Real=0.05`: discount rate.
- `sigma::Real=2.0`: CRRA risk aversion.
- `delta::Real=0.05`: depreciation rate.
- `Z::Real=1.0`: aggregate TFP level.
- `z::AbstractVector=[0.1, 0.2]`: labor productivity levels (`n_y ≥ 2`) passed to [`CTPoissonIncome`](@ref).
- `lambda::AbstractVecOrMat=[0.5, 0.5]`: length-`n_y` Poisson exit rates or `n_y × n_y` intensity matrix `Q` passed to [`CTPoissonIncome`](@ref).
- `a_min::Real=0.0`: lower wealth grid bound.
- `a_max::Real=30.0`: upper wealth grid bound.
- `I::Int=500`: number of wealth grid points.
- `a_grid::Union{Nothing,AbstractVector}=nothing`: optional custom (possibly non-uniform, strictly increasing) wealth grid vector (e.g. `build_grid(GeometricGrid(150), 0.0, 30.0)`). When supplied, overrides `a_min`, `a_max`, and `I`.
"""
struct CTAiyagari{T<:AbstractFloat}
    alpha::T
    rho::T
    sigma::T
    delta::T
    Z::T
    income::CTPoissonIncome{T}
    a_min::T
    a_max::T
    I::Int
    a_grid::Vector{T}
    function CTAiyagari{T}(alpha::T, rho::T, sigma::T, delta::T, Z::T,
                           income::CTPoissonIncome{T}, a_min::T, a_max::T,
                           I::Int, a_grid::Vector{T}) where {T<:AbstractFloat}
        I >= 2 || throw(ArgumentError("CTAiyagari: I must be >= 2, got $I."))
        length(a_grid) == I || throw(ArgumentError(
            "CTAiyagari: length(a_grid) ($(length(a_grid))) must equal I ($I)."))
        all(i -> a_grid[i + 1] > a_grid[i], 1:(I - 1)) || throw(ArgumentError(
            "CTAiyagari: a_grid must be strictly increasing."))
        return new{T}(alpha, rho, sigma, delta, Z, income, a_min, a_max, I, a_grid)
    end
end

function CTAiyagari{T}(alpha::T, rho::T, sigma::T, delta::T, Z::T,
                       income::CTPoissonIncome{T}, a_min::T, a_max::T,
                       I::Int) where {T<:AbstractFloat}
    a_vec = collect(T, range(a_min, a_max; length=I))
    return CTAiyagari{T}(alpha, rho, sigma, delta, Z, income, a_min, a_max, I, a_vec)
end

function CTAiyagari(; alpha::Real=0.36, rho::Real=0.05, sigma::Real=2.0, delta::Real=0.05,
                      Z::Real=1.0, z::AbstractVector=[0.1, 0.2],
                      lambda::AbstractVecOrMat=[0.5, 0.5],
                      a_min::Real=0.0, a_max::Real=30.0, I::Int=500,
                      a_grid::Union{Nothing,AbstractVector}=nothing)
    T = promote_type(typeof(alpha), typeof(rho), typeof(sigma), typeof(delta),
                     typeof(Z), eltype(z), eltype(lambda), typeof(a_min), typeof(a_max),
                     a_grid === nothing ? Float64 : eltype(a_grid), Float64)
    inc = lambda isa AbstractMatrix ?
        CTPoissonIncome{T}(collect(T, z), Matrix{T}(lambda)) :
        CTPoissonIncome{T}(collect(T, z), collect(T, lambda))
    if a_grid !== nothing
        a_vec = collect(T, a_grid)
        return CTAiyagari{T}(T(alpha), T(rho), T(sigma), T(delta), T(Z), inc,
                             a_vec[1], a_vec[end], length(a_vec), a_vec)
    end
    return CTAiyagari{T}(T(alpha), T(rho), T(sigma), T(delta), T(Z), inc,
                          T(a_min), T(a_max), I)
end

# Finite-volume dual cell widths for uniform and non-uniform wealth grids (#1145).
# On uniform grids returns constant `fill(da, I)` (preserving exact uniform-grid
# density normalization `sum(g) * da == 1`); on non-uniform grids returns
# trapezoidal dual widths `w[1] = (a[2]-a[1])/2`, `w[i] = (a[i+1]-a[i-1])/2`,
# `w[I] = (a[I]-a[I-1])/2` satisfying `sum(w) == a[end] - a[1]`.
function _ct_grid_weights(a::AbstractVector{T}) where {T<:AbstractFloat}
    I = length(a)
    I >= 2 || return ones(T, I)
    da0 = a[2] - a[1]
    span = max(one(T), abs(a[end] - a[1]))
    is_unif = true
    @inbounds for i in 2:(I - 1)
        if abs((a[i + 1] - a[i]) - da0) > T(100) * eps(T) * span
            is_unif = false
            break
        end
    end
    is_unif && return fill(da0, I)
    w = Vector{T}(undef, I)
    w[1] = T(0.5) * (a[2] - a[1])
    @inbounds for i in 2:(I - 1)
        w[i] = T(0.5) * (a[i + 1] - a[i - 1])
    end
    w[I] = T(0.5) * (a[I] - a[I - 1])
    return w
end

"""
    CTSteadyState{T}

Stationary equilibrium of a continuous-time Aiyagari model.

# Fields
- `r`, `w` — equilibrium interest rate and wage
- `K`, `L` — aggregate capital (= ∫a g) and effective labor (= ∫z g)
- `a` — wealth grid (`I`-vector)
- `g` — stationary density over `(a, z)` (`I×n_y`, integrates to 1 with the grid spacing)
- `v` — value function (`I×n_y`)
- `c` — consumption policy (`I×n_y`)
- `s` — saving drift `w·z + r·a − c` (`I×n_y`)
- `A` — sparse infinitesimal generator (`(n_y·I) × (n_y·I)`)
- `converged` — HJB and equilibrium convergence flag
"""
struct CTSteadyState{T<:AbstractFloat} <: AbstractSteadyState
    r::T
    w::T
    K::T
    L::T
    a::Vector{T}
    g::Matrix{T}
    v::Matrix{T}
    c::Matrix{T}
    s::Matrix{T}
    A::SparseMatrixCSC{T,Int}
    converged::Bool
end

# =============================================================================
# Utility helpers
# =============================================================================

# CRRA utility, marginal utility, and the inverse of marginal utility (log when σ = 1).
_ct_u(c, σ) = σ ≈ 1 ? log(c) : c^(1 - σ) / (1 - σ)
_ct_uprime(c, σ) = c^(-σ)
_ct_uprime_inv(dv, σ) = dv^(-1 / σ)     # c = (v_a)^{-1/σ}

# Constant income-switching block of the generator (n_y states), (n_y·I)×(n_y·I).
# Ordering is column-major over (a, z): index k = i + (j-1)*I.
function _ct_aswitch(m::CTAiyagari{T}) where {T<:AbstractFloat}
    I = m.I
    Q = m.income.Q
    n_y = length(m.income.z)
    n = n_y * I
    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, n_y * n_y * I)
    sizehint!(cols, n_y * n_y * I)
    sizehint!(vals, n_y * n_y * I)
    @inbounds for j in 1:n_y
        off_j = (j - 1) * I
        for jp in 1:n_y
            q = Q[j, jp]
            q == zero(T) && continue
            off_jp = (jp - 1) * I
            for i in 1:I
                push!(rows, off_j + i)
                push!(cols, off_jp + i)
                push!(vals, q)
            end
        end
    end
    return sparse(rows, cols, vals, n, n)
end

"""
    _ct_policy_and_generator(m, v, r, w, a, da, Aswitch) → (c, s, A)

Given a value function `v` and prices `(r, w)`, compute the consumption policy `c`, the
saving drift `s`, and the sparse infinitesimal generator `A` via the upwind scheme:
forward differences where the drift is positive, backward where negative, with the
state-constraint boundaries (zero saving at `a_min` and `a_max`). `A` includes the income
switching block `Aswitch`.
"""
function _ct_policy_and_generator(m::CTAiyagari{T}, v::AbstractMatrix{T}, r::T, w::T,
                                   a::Vector{T}, da::T,
                                   Aswitch::SparseMatrixCSC{T,Int}) where {T<:AbstractFloat}
    I = m.I; z = m.income.z; σ = m.sigma
    n_y = length(z)
    n = n_y * I
    c = zeros(T, I, n_y); s = zeros(T, I, n_y)
    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, 3 * n)
    sizehint!(cols, 3 * n)
    sizehint!(vals, 3 * n)
    @inbounds for j in 1:n_y
        off = (j - 1) * I
        wzj = w * z[j]
        for i in 1:I
            c0 = wzj + r * a[i]
            if i < I
                inv_daf = one(T) / (a[i + 1] - a[i])
                dVf = (v[i+1, j] - v[i, j]) * inv_daf
                cf = _ct_uprime_inv(max(dVf, T(1e-12)), σ)
                sf = c0 - cf
            else
                inv_daf = zero(T)
                dVf = _ct_uprime(max(c0, T(1e-10)), σ)
                cf = max(c0, T(1e-10))
                sf = zero(T)
            end
            if i > 1
                inv_dab = one(T) / (a[i] - a[i - 1])
                dVb = (v[i, j] - v[i-1, j]) * inv_dab
                cb = _ct_uprime_inv(max(dVb, T(1e-12)), σ)
                sb = c0 - cb
            else
                inv_dab = zero(T)
                dVb = _ct_uprime(max(c0, T(1e-10)), σ)
                cb = max(c0, T(1e-10))
                sb = zero(T)
            end
            If = sf > zero(T); Ib = sb < zero(T)
            if If && Ib
                # Achdou et al. (2022) Online Appendix eq. (A.6): break upwind ties by
                # maximizing the Hamiltonian H(c) = u(c) + v_a * (c0 - c).
                Hf = _ct_u(max(cf, T(1e-10)), σ) + dVf * sf
                Hb = _ct_u(max(cb, T(1e-10)), σ) + dVb * sb
                if Hf >= Hb
                    Ib = false
                else
                    If = false
                end
            end
            I0 = !(If || Ib)
            ci = max(cf * If + cb * Ib + c0 * I0, T(1e-10))
            c[i, j] = ci
            s[i, j] = c0 - ci
            X = -min(sb, zero(T)) * inv_dab
            Z_ = max(sf, zero(T)) * inv_daf
            k = i + off
            push!(rows, k); push!(cols, k); push!(vals, -X - Z_)
            i > 1 && (push!(rows, k); push!(cols, k - 1); push!(vals, X))
            i < I && (push!(rows, k); push!(cols, k + 1); push!(vals, Z_))
        end
    end
    A = sparse(rows, cols, vals, n, n) + Aswitch
    return c, s, A
end

# =============================================================================
# HJB — implicit upwind scheme
# =============================================================================

"""
    ct_hjb(m::CTAiyagari, r, w; max_iter=100, tol=1e-6, Delta=1000.0,
           v_init=nothing) -> (v, c, s, A, a, converged)

Solve the HJB equation at prices `(r, w)` by the implicit upwind finite-difference method
(Achdou et al. 2022). Returns the value function `v`, consumption `c`, saving drift `s`
(all `I×n_y`), the sparse generator `A` (`(n_y·I)×(n_y·I)`) combining the upwinded wealth
drift and the continuous-time income switching, the wealth grid `a`, and the convergence
flag.

Pass `v_init` (an `I×n_y` matrix from a nearby trial rate) to warm-start the implicit
iteration.

# Keyword Arguments
- `max_iter::Int=100`: maximum number of implicit HJB iterations.
- `tol::Real=1e-6`: sup-norm convergence tolerance on successive value iterates.
- `Delta::Real=1000.0`: implicit time step size (larger values yield faster convergence).
- `v_init::Union{Nothing,AbstractMatrix}=nothing`: optional `I × n_y` initial value function.
"""
function ct_hjb(m::CTAiyagari{T}, r::T, w::T; max_iter::Int=100, tol::Real=1e-6,
                Delta::Real=1000.0,
                v_init::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    I = m.I
    z = m.income.z
    n_y = length(z)
    n = n_y * I
    σ = m.sigma
    ρ = m.rho

    a = copy(m.a_grid)
    da = a[2] - a[1]
    Δ = T(Delta)
    inv_Δ = one(T) / Δ
    Aswitch = _ct_aswitch(m)

    # Initial guess: warm start, or value of staying put (consume income, zero saving) forever.
    v = if v_init !== nothing
        size(v_init) == (I, n_y) || throw(ArgumentError(
            "ct_hjb: v_init must have size $((I, n_y)), got $(size(v_init))."))
        Matrix{T}(v_init)
    else
        v0 = zeros(T, I, n_y)
        @inbounds for j in 1:n_y, i in 1:I
            v0[i, j] = _ct_u(max(w * z[j] + r * a[i], T(1e-10)), σ) / ρ
        end
        v0
    end

    c = zeros(T, I, n_y); s = zeros(T, I, n_y)
    A = Aswitch
    converged = false
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    v_buf = Vector{T}(undef, n)
    rhs = Vector{T}(undef, n)

    for _ in 1:max_iter
        c, s, A = _ct_policy_and_generator(m, v, r, w, a, da, Aswitch)
        # Implicit update: (1/Δ + ρ) v^{n+1} − A v^{n+1} = u(c) + v^n/Δ.
        @inbounds for j in 1:n_y
            off = (j - 1) * I
            for i in 1:I
                rhs[off + i] = _ct_u(c[i, j], σ) + v[i, j] * inv_Δ
            end
        end
        B = (inv_Δ + ρ) * LinearAlgebra.I - A
        F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
        LinearAlgebra.ldiv!(v_buf, F_hjb, rhs)
        dist = zero(T)
        @inbounds for j in 1:n_y
            off = (j - 1) * I
            for i in 1:I
                vn = v_buf[off + i]
                d_ij = abs(vn - v[i, j])
                d_ij > dist && (dist = d_ij)
                v[i, j] = vn
            end
        end
        if dist < tol
            converged = true
            break
        end
    end
    # Recompute policy/generator at the converged value for exact consistency.
    c, s, A = _ct_policy_and_generator(m, v, r, w, a, da, Aswitch)

    return v, c, s, A, a, converged
end

# =============================================================================
# KFE — stationary distribution
# =============================================================================

# Replace row `pin` of sparse matrix `M` with `e_pin'` in O(nnz) via COO rebuild
# (never dense CSC row mutation `M[pin, :] .= 0`).
function _ct_pin_row_sparse(M::SparseMatrixCSC{T,Int}, pin::Int) where {T<:AbstractFloat}
    n = size(M, 1)
    r_in, c_in, v_in = findnz(M)
    nnz_in = length(r_in)
    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, nnz_in + 1)
    sizehint!(cols, nnz_in + 1)
    sizehint!(vals, nnz_in + 1)
    @inbounds for k in 1:nnz_in
        r_in[k] == pin && continue
        push!(rows, r_in[k])
        push!(cols, c_in[k])
        push!(vals, v_in[k])
    end
    push!(rows, pin); push!(cols, pin); push!(vals, one(T))
    return sparse(rows, cols, vals, n, n)
end

"""
    ct_kfe(A, I, da) → g::Matrix

Solve the Kolmogorov-Forward equation `Aᵀ g = 0` with the normalization `∫ g da = 1` for
the stationary density over `(a, z)`. Returns an `I×n_y` matrix where `n_y = size(A, 1) ÷ I`.
`A` is the generator from [`ct_hjb`](@ref).

Selects the highest-mass pivot node via a short implicit KFE probe and builds the pinned
system in `O(nnz)` COO form without dense CSC row scans, avoiding singular/ill-conditioned
pins when node 1 carries negligible mass.
"""
function ct_kfe(A::SparseMatrixCSC{T,Int}, I::Int, w_a::AbstractVector{T}) where {T<:AbstractFloat}
    length(w_a) == I || throw(ArgumentError(
        "ct_kfe: weight vector length $(length(w_a)) must equal I=$I."))
    n = size(A, 1)
    (size(A, 2) == n && I >= 1 && n % I == 0) || throw(ArgumentError(
        "ct_kfe: generator A ($(size(A))) must be square with dimension a multiple of I=$I."))
    n_y = div(n, I)

    # Structurally empty/zero generator is degenerate.
    if nnz(A) == 0 || maximum(abs, nonzeros(A); init=zero(T)) == zero(T)
        throw(SingularSystemError(
            "ct_kfe: KFE matrix is singular on a grid with I=$I" *
            " (zero generator; try a finer asset grid)"))
    end

    AT = copy(transpose(A))

    # Locate a well-conditioned pivot row with maximal stationary mass via 2 cheap
    # implicit KFE probe steps (I - dt * Aᵀ)^{-1} (never mutating CSC rows densely).
    pin = 1
    if T === Float64
        try
            B_probe = LinearAlgebra.I - T(1e3) * AT
            F_probe = SparseArrays.lu(B_probe)
            m_probe = fill(one(T) / T(n), n)
            m_probe = F_probe \ m_probe
            m_probe .= max.(m_probe, zero(T))
            s_p = sum(m_probe)
            if isfinite(s_p) && s_p > zero(T)
                m_probe ./= s_p
                m_probe = F_probe \ m_probe
                m_probe .= max.(m_probe, zero(T))
                s_p2 = sum(m_probe)
                if isfinite(s_p2) && s_p2 > zero(T)
                    pin = argmax(m_probe)
                end
            end
        catch
            pin = 1
        end
    end

    AT_pin = _ct_pin_row_sparse(AT, pin)
    b = zeros(T, n)
    b[pin] = one(T)

    # Solve Aᵀ m = 0 for discrete cell probability masses m (∑ m = 1), then
    # convert to density g[i, j] = m[i, j] / w_a[i] so ∑ g[i, j] w_a[i] = 1
    # and exact finite-volume Walras's law ∑ s m = aᵀ Aᵀ m = 0 holds on any
    # uniform or non-uniform grid (#1145).
    m_vec = try
        F_kfe = T === Float64 ? SparseArrays.lu(AT_pin) : LinearAlgebra.factorize(AT_pin)
        F_kfe \ b
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        throw(SingularSystemError(
            "ct_kfe: KFE matrix is singular on a grid with I=$I" *
            " (coarse grids can yield a degenerate generator;" *
            " try a finer asset grid)"))
    end
    all(isfinite, m_vec) || throw(SingularSystemError(
        "ct_kfe: KFE solve produced non-finite density on a grid with I=$I."))
    @inbounds for k in 1:n
        m_vec[k] = max(m_vec[k], zero(T))
    end
    mass = sum(m_vec)
    mass > zero(T) || throw(SingularSystemError(
        "ct_kfe: KFE solve produced zero total mass on a grid with I=$I."))
    m_vec ./= mass
    g = Matrix{T}(undef, I, n_y)
    @inbounds for j in 1:n_y
        off = (j - 1) * I
        for i in 1:I
            g[i, j] = m_vec[off + i] / w_a[i]
        end
    end
    return g
end

function ct_kfe(A::SparseMatrixCSC{T,Int}, I::Int, da::T) where {T<:AbstractFloat}
    return ct_kfe(A, I, fill(da, I))
end

# =============================================================================
# Steady-state equilibrium
# =============================================================================

"""
    ct_steady_state(m::CTAiyagari; r_bounds=(0.0001, m.rho-1e-4), max_iter=100, tol=1e-6,
                    hjb_max_iter=100, hjb_tol=1e-6, Delta=1000.0) -> CTSteadyState

Compute the stationary general equilibrium by Brent root-finding on the interest rate `r`
until the capital supplied by households (`∫ a g`) equals the capital demanded by firms
(from the Cobb-Douglas FOC `r = α Z (K/L)^{α-1} − δ`). At each `r` the wage is
`w = (1-α)Z(K/L)^α`, the HJB is solved (warm-started from the previous trial rate) by
[`ct_hjb`](@ref), and the distribution by [`ct_kfe`](@ref).

The initial bracket `r_bounds` is validated and automatically widened inside `(-δ, ρ)` if
needed to straddle the clearing rate.

# Keyword Arguments
- `r_bounds::Tuple{Real,Real}=(0.0001, m.rho - 1e-4)`: initial bracketing interval `(r_lo, r_hi)` for interest-rate search.
- `max_iter::Int=100`: maximum number of outer interest-rate evaluations.
- `tol::Real=1e-6`: capital-market clearing tolerance on `|K_s - K_d|`.
- `hjb_max_iter::Int=100`: maximum inner HJB iterations forwarded to [`ct_hjb`](@ref).
- `hjb_tol::Real=1e-6`: inner HJB convergence tolerance forwarded to [`ct_hjb`](@ref).
- `Delta::Real=1000.0`: implicit HJB step size forwarded to [`ct_hjb`](@ref).
"""
function ct_steady_state(m::CTAiyagari{T};
                          r_bounds::Tuple{Real,Real}=(0.0001, m.rho - 1e-4),
                          max_iter::Int=100, tol::Real=1e-6,
                          hjb_max_iter::Int=100, hjb_tol::Real=1e-6,
                          Delta::Real=1000.0) where {T<:AbstractFloat}
    z = m.income.z
    n_y = length(z)
    pi_inc = _ct_income_stationary(m.income)
    L = dot(z, pi_inc)

    r_lo_in = T(r_bounds[1]); r_hi_in = T(r_bounds[2])
    r_lo_in < r_hi_in || throw(ArgumentError(
        "ct_steady_state: r_bounds must be increasing, got $r_bounds."))

    # Natural domain bounds: r > -delta (finite K_d) and r < rho (finite K_s).
    r_min_safe = -m.delta + T(1e-5)
    r_max_safe = m.rho - T(1e-6)
    r_min_safe < r_max_safe || throw(ArgumentError(
        "ct_steady_state: empty feasible interest-rate domain (-delta=$(-m.delta), rho=$(m.rho))."))

    r_lo = clamp(r_lo_in, r_min_safe, r_max_safe - T(1e-6))
    r_hi = clamp(r_hi_in, r_lo + T(1e-6), r_max_safe)

    # Firm FOC: given r, the capital/labor ratio and wage.
    function firm(r::T)
        kl = (m.alpha * m.Z / (r + m.delta))^(one(T) / (one(T) - m.alpha))
        w = (one(T) - m.alpha) * m.Z * kl^m.alpha
        return kl * L, w
    end

    tol_T = T(tol)
    eff_hjb_tol = min(T(hjb_tol), tol_T / T(100))
    v_warm = Ref{Union{Nothing,Matrix{T}}}(nothing)
    best_ss = Ref{Union{Nothing,CTSteadyState{T}}}(nothing)
    best_abs_excess = Ref{T}(T(Inf))

    function eval_excess(r_val::T)
        K_d, w = firm(r_val)
        v, c, s, A, a, hjb_ok = ct_hjb(m, r_val, w;
                                        max_iter=hjb_max_iter, tol=eff_hjb_tol,
                                        Delta=Delta, v_init=v_warm[])
        hjb_ok && (v_warm[] = v)
        w_a = _ct_grid_weights(a)
        g = ct_kfe(A, m.I, w_a)
        K_s = zero(T)
        @inbounds for j in 1:n_y, i in 1:m.I
            K_s += a[i] * g[i, j] * w_a[i]
        end
        excess = K_s - K_d
        ss_cur = CTSteadyState{T}(r_val, w, K_s, L, a, g, v, c, s, A, hjb_ok)
        if abs(excess) < best_abs_excess[]
            best_abs_excess[] = abs(excess)
            best_ss[] = ss_cur
        end
        return excess
    end

    # Evaluate and validate/widen the bracket so excess(r) = K_s(r) - K_d(r) changes sign.
    f_lo = eval_excess(r_lo)
    f_hi = eval_excess(r_hi)

    # excess is increasing in r: if f_lo > 0, lower r_lo toward -delta; if f_hi < 0, raise r_hi toward rho.
    widen_steps = 0
    while f_lo > zero(T) && widen_steps < 16 && r_lo > r_min_safe + T(1e-7)
        widen_steps += 1
        r_hi = r_lo; f_hi = f_lo
        r_lo = max(r_min_safe, r_lo - T(0.5) * max(r_lo - r_min_safe, T(0.01)))
        f_lo = eval_excess(r_lo)
        abs(f_lo) < tol_T && break
    end
    widen_steps = 0
    while f_hi < zero(T) && widen_steps < 16 && r_hi < r_max_safe - T(1e-7)
        widen_steps += 1
        r_lo = r_hi; f_lo = f_hi
        r_hi = min(r_max_safe, r_hi + T(0.5) * (r_max_safe - r_hi))
        f_hi = eval_excess(r_hi)
        abs(f_hi) < tol_T && break
    end

    converged = best_abs_excess[] < tol_T
    if !converged && f_lo * f_hi <= zero(T)
        _, _, n_brent = _brent_root(eval_excess, r_lo, r_hi, f_lo, f_hi;
                                    tol=T(1e-12), ftol=tol_T, max_eval=max_iter)
        K_scale = best_ss[] === nothing ? one(T) : max(one(T), abs(best_ss[].K))
        converged = (best_abs_excess[] < tol_T) ||
                    (n_brent < max_iter && best_abs_excess[] <= tol_T * K_scale)
    elseif !converged
        @warn "ct_steady_state: excess capital supply does not change sign after bracket widening; " *
              "returning closest evaluated rate." r_lo=r_lo r_hi=r_hi f_lo=f_lo f_hi=f_hi
    end

    ss_out = best_ss[]::CTSteadyState{T}
    return CTSteadyState{T}(ss_out.r, ss_out.w, ss_out.K, ss_out.L, ss_out.a,
                            ss_out.g, ss_out.v, ss_out.c, ss_out.s, ss_out.A,
                            converged && ss_out.converged)
end

# =============================================================================
# MIT-shock transition (deterministic perfect-foresight path)
# =============================================================================

"""
    CTTransition{T<:AbstractFloat}

Deterministic transition path of a continuous-time Aiyagari economy after an unanticipated
aggregate shock (an "MIT shock").

# Fields
- `t::Vector{T}`: length-`(N+1)` time grid.
- `Z::Vector{T}`: aggregate TFP path along `t`.
- `K::Vector{T}`: aggregate capital path along `t`.
- `r::Vector{T}`: equilibrium interest-rate path along `t`.
- `w::Vector{T}`: equilibrium wage path along `t`.
- `C::Vector{T}`: aggregate consumption path along `t`.
- `converged::Bool`: whether the capital-path shooting iteration converged.
- `iterations::Int`: number of shooting iterations performed.
"""
struct CTTransition{T<:AbstractFloat}
    t::Vector{T}
    Z::Vector{T}
    K::Vector{T}
    r::Vector{T}
    w::Vector{T}
    C::Vector{T}
    converged::Bool
    iterations::Int
end

"""
    ct_mit_shock(m::CTAiyagari, ss0::CTSteadyState, Z_path; dt=0.25, max_iter=300,
                 tol=1e-6, damping=0.3) → CTTransition

Compute the perfect-foresight transition after an unanticipated aggregate TFP shock. The
economy begins at the initial steady state `ss0` (distribution `g_0 = ss0.g`) and, given
the deterministic TFP path `Z_path` (which must return to `m.Z` so the terminal steady
state is `ss0`), converges back to `ss0`. The algorithm shoots on the capital path `K_t`
with safeguarded Anderson acceleration:

1. Given `{K_t, Z_t}`, set prices `r_t = α Z_t (K_t/L)^{α-1} − δ`, `w_t = (1-α) Z_t (K_t/L)^α`.
2. Solve the HJB **backward** from the terminal value `v(·,T) = ss0.v` (implicit step).
3. Solve the KFE **forward** from `g(·,0) = ss0.g` using the time-`t` generators (implicit).
4. Update `K_t = ∫ a g_t` via Anderson acceleration (falling back to damped Picard on
   non-smooth jumps) until the path converges.

`K_0` is pinned by the initial distribution.

# Keyword Arguments
- `dt::Real=0.25`: time step along the transition grid.
- `max_iter::Int=300`: maximum number of outer shooting iterations on the capital path.
- `tol::Real=1e-6`: sup-norm convergence tolerance on successive capital paths.
- `damping::Real=0.3`: relaxation weight in `(0, 1]` applied to capital-path updates.
"""
function ct_mit_shock(m::CTAiyagari{T}, ss0::CTSteadyState{T}, Z_path::AbstractVector;
                       dt::Real=0.25, max_iter::Int=300, tol::Real=1e-6,
                       damping::Real=0.3) where {T<:AbstractFloat}
    Np1 = length(Z_path)
    Np1 >= 2 || throw(ArgumentError("ct_mit_shock: Z_path needs at least 2 points"))
    N = Np1 - 1
    Z = collect(T, Z_path)
    dt_T = T(dt); inv_dt = one(T) / dt_T
    relax_T = T(damping)
    tol_T = T(tol)
    a = ss0.a; da = a[2] - a[1]; I = m.I; L = ss0.L
    w_a = _ct_grid_weights(a)
    n_y = length(m.income.z)
    n_st = n_y * I
    Aswitch = _ct_aswitch(m)
    avec = repeat(a, n_y)
    w_vec = repeat(w_a, n_y)

    firm_r(Zt, Kt) = m.alpha * Zt * (Kt / L)^(m.alpha - one(T)) - m.delta
    firm_w(Zt, Kt) = (one(T) - m.alpha) * Zt * (Kt / L)^m.alpha

    K = fill(ss0.K, Np1)
    m0 = vec(ss0.g) .* w_vec
    vT = vec(ss0.v)

    Avec = Vector{SparseMatrixCSC{T,Int}}(undef, Np1)
    cmat = [zeros(T, I, n_y) for _ in 1:Np1]
    rhs = Vector{T}(undef, n_st)
    rpath = Vector{T}(undef, Np1)
    wpath = Vector{T}(undef, Np1)
    K_new = Vector{T}(undef, Np1)

    converged = false
    iters = 0
    K_updated_after_sweep = true

    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    F_kfe_ref = Ref{Any}(nothing)
    cp_kfe_ref = Ref{Vector{Int}}(Int[])
    rv_kfe_ref = Ref{Vector{Int}}(Int[])

    aa_m = 5
    aa_hist = Vector{Vector{T}}()
    aa_res = Vector{Vector{T}}()
    prev_diff = T(Inf)

    function _run_hjb_sweep!(K_cur::Vector{T})
        @inbounds for n in 1:Np1
            rpath[n] = firm_r(Z[n], K_cur[n])
            wpath[n] = firm_w(Z[n], K_cur[n])
        end
        # Terminal policy at (rpath[Np1], wpath[Np1]) with terminal value ss0.v
        c_end, _, A_end = _ct_policy_and_generator(m, ss0.v, rpath[Np1], wpath[Np1], a, da, Aswitch)
        Avec[Np1] = A_end
        cmat[Np1] = c_end
        V = copy(vT)
        for n in N:-1:1
            Vmat = reshape(V, I, n_y)
            c, _, A = _ct_policy_and_generator(m, Vmat, rpath[n], wpath[n], a, da, Aswitch)
            Avec[n] = A
            cmat[n] = c
            @inbounds for j in 1:n_y
                off = (j - 1) * I
                for i in 1:I
                    rhs[off + i] = _ct_u(c[i, j], m.sigma) + V[off + i] * inv_dt
                end
            end
            B = (inv_dt + m.rho) * LinearAlgebra.I - A
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
            V = F_hjb \ rhs
        end
    end

    for outer in 1:max_iter
        iters = outer
        _run_hjb_sweep!(K)

        # ── Forward KFE on probability masses m_t = g_t .* w_vec ──
        mcur = copy(m0)
        K_new[1] = dot(avec, mcur)
        for n in 1:N
            B = LinearAlgebra.I - dt_T * copy(transpose(Avec[n]))
            F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, B)
            mnext = F_kfe \ mcur
            @inbounds for k in 1:n_st
                mnext[k] = max(mnext[k], zero(T))
            end
            mnext ./= sum(mnext)
            mcur = mnext
            K_new[n + 1] = dot(avec, mcur)
        end

        diff = zero(T)
        @inbounds for n in 2:Np1
            d_n = abs(K_new[n] - K[n])
            d_n > diff && (diff = d_n)
        end

        if diff < tol_T
            converged = true
            K_updated_after_sweep = false
            break
        end

        # Safeguarded Anderson acceleration on K[2:Np1] (K[1] pinned by g0).
        x_cur = K[2:Np1]
        r_cur = relax_T .* (K_new[2:Np1] .- x_cur)
        if diff > T(2) * prev_diff && !isempty(aa_hist)
            empty!(aa_hist); empty!(aa_res)
        end
        prev_diff = diff

        push!(aa_hist, x_cur)
        push!(aa_res, r_cur)
        if length(aa_hist) > aa_m + 1
            popfirst!(aa_hist); popfirst!(aa_res)
        end

        x_cand = _anderson_accelerate(aa_hist, aa_res, aa_m)
        k_floor = max(T(1e-6), T(0.1) * ss0.K)
        k_ceil = max(T(5) * ss0.K, T(2) * m.a_max)
        use_aa = all(isfinite, x_cand) &&
                 all(v -> k_floor < v < k_ceil, x_cand) &&
                 maximum(abs.(x_cand .- x_cur); init=zero(T)) <= T(10) * max(diff, T(1e-8))
        if use_aa
            @inbounds for n in 2:Np1
                K[n] = x_cand[n - 1]
            end
        else
            empty!(aa_hist); empty!(aa_res)
            @inbounds for n in 2:Np1
                K[n] = max(k_floor, x_cur[n - 1] + r_cur[n - 1])
            end
        end
        K_updated_after_sweep = true
    end

    # Ensure Avec, cmat, rpath, wpath match the final K consistently before final KFE pass.
    if K_updated_after_sweep
        _run_hjb_sweep!(K)
    end

    Cpath = zeros(T, Np1)
    mcur = copy(m0)
    for n in 1:Np1
        Cpath[n] = dot(vec(cmat[n]), mcur)
        if n <= N
            B = LinearAlgebra.I - dt_T * copy(transpose(Avec[n]))
            F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, B)
            mnext = F_kfe \ mcur
            @inbounds for k in 1:n_st
                mnext[k] = max(mnext[k], zero(T))
            end
            mnext ./= sum(mnext)
            mcur = mnext
        end
    end

    tgrid = collect(T, range(zero(T); step=dt_T, length=Np1))
    return CTTransition{T}(tgrid, Z, copy(K), rpath, wpath, Cpath, converged, iters)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::CTAiyagari{T}) where {T}
    print(io, "CTAiyagari{$T}(α=$(m.alpha), ρ=$(m.rho), σ=$(m.sigma), δ=$(m.delta), I=$(m.I))")
end

function Base.show(io::IO, ss::CTSteadyState{T}) where {T}
    print(io, "CTSteadyState{$T}: r=$(_fmt(ss.r; digits=4)), K=$(_fmt(ss.K; digits=4)), ",
              "converged=$(ss.converged)")
end

function Base.show(io::IO, tr::CTTransition{T}) where {T}
    print(io, "CTTransition{$T}: ", length(tr.t), " periods, ",
              "K: $(_fmt(tr.K[1]; digits=4)) → $(_fmt(maximum(tr.K); digits=4)) → ",
              "$(_fmt(tr.K[end]; digits=4)), converged=$(tr.converged)")
end

# =============================================================================
# Sequence-space PE block & O(T) Continuous-Time Fake-News Jacobian (G-16 / #650, #1076)
# =============================================================================

"""
    _ct_pe_path(m, ss, rpath, wpath; dt) -> (A, C)

Partial-equilibrium MIT path of a one-asset continuous-time household:
implicit HJB backward from `ss.v`, KFE forward from `ss.g`. `A[t]` is
end-of-step aggregate wealth, `C[t]` aggregate consumption.
"""
function _ct_pe_path(m::CTAiyagari{T}, ss::CTSteadyState{T},
                     rpath::AbstractVector{T}, wpath::AbstractVector{T};
                     dt::T=T(0.25)) where {T<:AbstractFloat}
    Th = length(rpath)
    length(wpath) == Th || throw(ArgumentError(
        "_ct_pe_path: r and w paths must have the same length"))
    I = m.I
    n_y = length(m.income.z)
    n_st = n_y * I
    a = ss.a
    da = a[2] - a[1]
    w_a = _ct_grid_weights(a)
    inv_dt = one(T) / dt
    Aswitch = _ct_aswitch(m)
    avec = repeat(a, n_y)
    w_vec = repeat(w_a, n_y)
    Avec = Vector{SparseMatrixCSC{T,Int}}(undef, Th)
    cmat = Vector{Matrix{T}}(undef, Th)
    V = vec(copy(ss.v))
    rhs = Vector{T}(undef, n_st)
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    for t in Th:-1:1
        Vmat = reshape(V, I, n_y)
        c, _, A = _ct_policy_and_generator(m, Vmat, rpath[t], wpath[t], a, da, Aswitch)
        Avec[t] = A
        cmat[t] = c
        if t > 1
            @inbounds for j in 1:n_y
                off = (j - 1) * I
                for i in 1:I
                    rhs[off + i] = _ct_u(c[i, j], m.sigma) + V[off + i] * inv_dt
                end
            end
            B = (inv_dt + m.rho) * LinearAlgebra.I - A
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
            V = F_hjb \ rhs
        end
    end
    Aout = zeros(T, Th)
    Cout = zeros(T, Th)
    mcur = vec(copy(ss.g)) .* w_vec
    F_kfe_ref = Ref{Any}(nothing)
    cp_kfe_ref = Ref{Vector{Int}}(Int[])
    rv_kfe_ref = Ref{Vector{Int}}(Int[])
    for t in 1:Th
        Cout[t] = dot(vec(cmat[t]), mcur)
        B = LinearAlgebra.I - dt * copy(transpose(Avec[t]))
        F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, B)
        mnext = F_kfe \ mcur
        @inbounds for k in 1:n_st
            mnext[k] = max(mnext[k], zero(T))
        end
        mnext ./= sum(mnext)
        Aout[t] = dot(avec, mnext)
        mcur = mnext
    end
    return Aout, Cout
end

function _ct_block_eval(m::CTAiyagari{T}, ss::CTSteadyState{T},
                        outputs::Vector{Symbol}, dt::T,
                        input_paths::Dict{Symbol,Vector{T}},
                        Th::Int) where {T<:AbstractFloat}
    rpath = haskey(input_paths, :r) ? input_paths[:r] : fill(ss.r, Th)
    wpath = haskey(input_paths, :w) ? input_paths[:w] : fill(ss.w, Th)
    A, C = _ct_pe_path(m, ss, rpath, wpath; dt=dt)
    out = Dict{Symbol,Vector{T}}()
    for o in outputs
        kind = get(_HETBLOCK_OUTPUT_KIND, o, nothing)
        out[o] = kind === :consumption ? C : copy(A)
    end
    return out
end

struct _CTAiyagariEval{T<:AbstractFloat}
    model::CTAiyagari{T}
    ss::CTSteadyState{T}
    outputs::Vector{Symbol}
    dt::T
end

function (ev::_CTAiyagariEval{T})(input_paths::Dict{Symbol,Vector{T}}, Th::Int) where {T<:AbstractFloat}
    return _ct_block_eval(ev.model, ev.ss, ev.outputs, ev.dt, input_paths, Th)
end

"""
    _ct_fake_news_jacobian(m, ss, inputs, outputs, dt, Th, dx)
        -> Dict{Tuple{Symbol,Symbol},Matrix{T}}

`O(T)` continuous-time fake-news algorithm (Auclert et al. 2021 adapted to implicit upwind
HJB/KFE) for `MitBlock(::CTAiyagari)`.

Performs a single unperturbed baseline backward HJB sweep plus one `O(T)` backward sweep
per input (perturbing the input only at anticipation horizon `h = 1`), factorizes the
steady-state implicit KFE matrix `B_kfe = I - dt·A_ssᵀ` **once**, computes expectation
vectors via adjoint solves `(I - dt·A_ss)⁻¹`, and assembles each `T×T` Jacobian via the
fake-news cumulative-sum recursion — reducing cost from `O(T²)` `_ct_pe_path` evaluations
to `O(T)`.
"""
function _ct_fake_news_jacobian(m::CTAiyagari{T}, ss::CTSteadyState{T},
                                inputs::Vector{Symbol}, outputs::Vector{Symbol},
                                dt::T, Th::Int, dx::T) where {T<:AbstractFloat}
    I = m.I
    n_y = length(m.income.z)
    n_st = n_y * I
    a = ss.a
    da = a[2] - a[1]
    w_a = _ct_grid_weights(a)
    inv_dt = one(T) / dt
    inv_dx = one(T) / dx
    Aswitch = _ct_aswitch(m)
    avec = repeat(a, n_y)
    w_vec = repeat(w_a, n_y)
    m_ss = vec(copy(ss.g)) .* w_vec
    V_ss = vec(copy(ss.v))

    # ── 1. Baseline unperturbed backward HJB sweep (cancels finite hjb_tol drift) ──
    c_base = Vector{Vector{T}}(undef, Th)
    A_base = Vector{SparseMatrixCSC{T,Int}}(undef, Th)
    V0 = copy(V_ss)
    rhs = Vector{T}(undef, n_st)
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    for h in 1:Th
        c0, _, A0 = _ct_policy_and_generator(m, reshape(V0, I, n_y), ss.r, ss.w, a, da, Aswitch)
        c_base[h] = vec(c0)
        A_base[h] = A0
        if h < Th
            @inbounds for j in 1:n_y
                off = (j - 1) * I
                for i in 1:I
                    rhs[off + i] = _ct_u(c0[i, j], m.sigma) + V0[off + i] * inv_dt
                end
            end
            B = (inv_dt + m.rho) * LinearAlgebra.I - A0
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
            V0 = F_hjb \ rhs
        end
    end

    # ── 2. Factorize steady-state implicit KFE once: M_ss = (I - dt A_ssᵀ)⁻¹ ──
    A_ss = A_base[1]
    c_ss_vec = c_base[1]
    B_kfe_ss = LinearAlgebra.I - dt * copy(transpose(A_ss))
    F_kfe_ss = T === Float64 ? SparseArrays.lu(B_kfe_ss) : LinearAlgebra.factorize(B_kfe_ss)
    B_adj_ss = LinearAlgebra.I - dt * A_ss
    F_adj_ss = T === Float64 ? SparseArrays.lu(B_adj_ss) : LinearAlgebra.factorize(B_adj_ss)

    want_C = any(o -> get(_HETBLOCK_OUTPUT_KIND, o, nothing) === :consumption, outputs)
    want_A = any(o -> get(_HETBLOCK_OUTPUT_KIND, o, nothing) !== :consumption, outputs)

    # ── 3. Expectation vectors on probability-mass adjoint: E_k = (M_ssᵀ)^{k-1} y_ss ──
    #   Assets are measured on end-of-step m_t = M_t m_{t-1} ⇒ needs k = 1..Th.
    #   Consumption is measured on entering m_{t-1} ⇒ needs k = 1..(Th-1).
    E_A = want_A ? Matrix{T}(undef, n_st, Th) : zeros(T, 0, 0)
    if want_A
        v_e = copy(avec)
        E_A[:, 1] .= v_e
        for k in 2:Th
            v_e = F_adj_ss \ v_e
            E_A[:, k] .= v_e
        end
    end
    E_C = want_C ? Matrix{T}(undef, n_st, max(Th - 1, 0)) : zeros(T, 0, 0)
    if want_C && Th >= 2
        v_e = copy(c_ss_vec)
        E_C[:, 1] .= v_e
        for k in 2:(Th - 1)
            v_e = F_adj_ss \ v_e
            E_C[:, k] .= v_e
        end
    end

    # ── 4. Single O(T) backward HJB sweep per input + fake-news assembly ──
    out = Dict{Tuple{Symbol,Symbol},Matrix{T}}()
    dC = Vector{T}(undef, Th)
    dD = Matrix{T}(undef, n_st, Th)
    for inp in inputs
        Vp = copy(V_ss)
        for h in 1:Th
            rh = (inp === :r && h == 1) ? ss.r + dx : ss.r
            wh = (inp === :w && h == 1) ? ss.w + dx : ss.w
            cp, _, Ap = _ct_policy_and_generator(m, reshape(Vp, I, n_y), rh, wh, a, da, Aswitch)
            if want_C
                dC[h] = dot(vec(cp) .- c_base[h], m_ss) * inv_dx
            end
            # Differentiating (I - dt A_tᵀ) m_t = m_{t-1}:
            #   ∂(M_t m_ss)/∂x = (I - dt A_ssᵀ)⁻¹ · dt · (∂A_tᵀ/∂x) · m_ss
            dAT_m = transpose(Ap) * m_ss .- transpose(A_base[h]) * m_ss
            dD[:, h] .= F_kfe_ss \ ((dt * inv_dx) .* dAT_m)
            if h < Th
                @inbounds for j in 1:n_y
                    off = (j - 1) * I
                    for i in 1:I
                        rhs[off + i] = _ct_u(cp[i, j], m.sigma) + Vp[off + i] * inv_dt
                    end
                end
                B = (inv_dt + m.rho) * LinearAlgebra.I - Ap
                F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
                Vp = F_hjb \ rhs
            end
        end

        J_A = if want_A
            F_A = E_A' * dD                          # F_A[t, s] = E_A[t]' dD[s]
            JA = copy(F_A)
            @inbounds for t in 2:Th, s in 2:Th
                JA[t, s] = JA[t - 1, s - 1] + F_A[t, s]
            end
            JA
        else
            zeros(T, 0, 0)
        end

        J_C = if want_C
            FC = zeros(T, Th, Th)
            @inbounds for s in 1:Th
                FC[1, s] = dC[s]
            end
            if Th >= 2
                FC[2:Th, :] .= E_C' * dD             # F_C[t, s] = E_C[t-1]' dD[s]
            end
            JC = copy(FC)
            @inbounds for t in 2:Th, s in 2:Th
                JC[t, s] = JC[t - 1, s - 1] + FC[t, s]
            end
            JC
        else
            zeros(T, 0, 0)
        end

        for o in outputs
            kind = get(_HETBLOCK_OUTPUT_KIND, o, nothing)
            out[(o, inp)] = kind === :consumption ? copy(J_C) : copy(J_A)
        end
    end
    return out
end

function block_jacobian(b::MitBlock{T,_CTAiyagariEval{T}}, T_horizon::Int) where {T<:AbstractFloat}
    ev = b.evaluate
    return _ct_fake_news_jacobian(ev.model, ev.ss, b.inputs, b.outputs, ev.dt, T_horizon, b.dx)
end

"""
    MitBlock(m::CTAiyagari, ss::CTSteadyState; inputs=Symbol[:r, :w],
             outputs=Symbol[:A], name=:household, dx=T(1e-4), dt=T(0.25)) -> MitBlock
    HetBlock(m::CTAiyagari, ss::CTSteadyState; kwargs...) -> MitBlock

Wrap a one-asset continuous-time Aiyagari household block around `ss` as a
partial-equilibrium sequence-space [`MitBlock`](@ref) whose [`block_jacobian`](@ref)
uses the `O(T)` continuous-time fake-news algorithm.

# Keyword Arguments
- `inputs::AbstractVector{Symbol}=Symbol[:r, :w]`: aggregate price sequences supplied to the block.
- `outputs::AbstractVector{Symbol}=Symbol[:A]`: aggregate household outputs evaluated by the block.
- `name::Symbol=:household`: block identifier in a composed sequence-space model.
- `dx::Real=T(1e-4)`: finite-difference perturbation step used to compute sequence-space Jacobians.
- `dt::Real=T(0.25)`: time step used for the backward HJB and forward KFE transition sweep.
"""
function MitBlock(m::CTAiyagari{T}, ss::CTSteadyState{T};
                  inputs::AbstractVector{Symbol}=Symbol[:r, :w],
                  outputs::AbstractVector{Symbol}=Symbol[:A],
                  name::Symbol=:household,
                  dx::Real=T(1e-4),
                  dt::Real=T(0.25)) where {T<:AbstractFloat}
    outs = collect(Symbol, outputs)
    dtT = T(dt)
    eval_fn = _CTAiyagariEval{T}(m, ss, outs, dtT)
    w_a = _ct_grid_weights(ss.a)
    A_ss = ss.K
    C_ss = sum(ss.c[i, j] * ss.g[i, j] * w_a[i] for j in 1:size(ss.g, 2), i in 1:size(ss.g, 1))
    ss_out = Dict{Symbol,T}()
    for o in outs
        kind = get(_HETBLOCK_OUTPUT_KIND, o, nothing)
        ss_out[o] = kind === :consumption ? C_ss : A_ss
    end
    ss_in = Dict{Symbol,T}(:r => ss.r, :w => ss.w)
    return MitBlock(eval_fn, T; inputs=inputs, outputs=outs, ss_inputs=ss_in,
                    ss_outputs=ss_out, name=name, dx=dx)
end

HetBlock(m::CTAiyagari{T}, ss::CTSteadyState{T}; kwargs...) where {T<:AbstractFloat} =
    MitBlock(m, ss; kwargs...)

"""
    report(ss::CTSteadyState)

Print the continuous-time Aiyagari steady state: equilibrium prices, aggregates, the
fraction of households at the borrowing constraint, and convergence.
"""
function report(io::IO, ss::CTSteadyState{T}) where {T}
    w_a = _ct_grid_weights(ss.a)
    constrained = sum(@view ss.g[1, :]) * w_a[1]
    mean_a = ss.K
    _show_spec_table(io, "Continuous-Time Aiyagari (Achdou et al. 2022) — Steady State",
        ["Interest rate r" => _fmt(ss.r; digits=6), "Wage w" => _fmt(ss.w; digits=6),
         "Capital K" => _fmt(ss.K; digits=6), "Effective labor L" => _fmt(ss.L; digits=6),
         "Mean wealth" => _fmt(mean_a; digits=6), "At constraint" => _fmt(constrained; digits=6),
         "Converged" => _yesno(ss.converged)])
    return nothing
end
report(ss::CTSteadyState) = report(stdout, ss)   # G-17 (#254): io-routed report
