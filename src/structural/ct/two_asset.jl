# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Continuous-time two-asset heterogeneous-agent model in the spirit of Kaplan, Moll &
Violante (2018), solved with the finite-difference methods of Achdou et al. (2022).

Households hold a **liquid** asset `b` (return `r_b`) and an **illiquid** asset `a`
(return `r_a > r_b`). Moving funds between them — the **deposit** `d` — is costly, so
households tolerate a low liquid return to hold high-return illiquid wealth, generating a
large stock of illiquid wealth and a hand-to-mouth liquid margin (the central KMV
mechanism). The household solves

    ρ V(b,a,z) = max_{c,d} u(c)
                 + V_b·(w z − τ + r_b b − d − χ(d,a) − c)
                 + V_a·(r_a a + d)
                 + Σ_{z'} Q_{z,z'} V(b,a,z')

with first-order conditions `c = (V_b)^{-1/σ}` and `∂χ/∂d = V_a/V_b − 1`. The stationary
cell probability mass `m` of `(b, a, z)` solves the Kolmogorov-Forward equation `Aᵀ m = 0`
(`Σ m = 1`), sharing the generator `A` with the HJB, and the density is recovered as
`g = m ./ (bdelta ⊗ adelta)` so `g[i,j,k] * bdelta[i] * adelta[j] == m[i,j,k]` on arbitrary
non-uniform power grids.

Two adjustment-cost specifications are available (`cost=`):

- `:quadratic` (default) — the smooth `χ(d) = (χ/2) d²`, giving `d = (V_a/V_b − 1)/χ`.
  Smooth ⇒ **no inaction region**: every household with `V_a ≠ V_b` adjusts, so the model
  cannot generate wealthy hand-to-mouth households.
- `:kinked` — the KMV linear-plus-quadratic `χ(d,a) = χ₀|d| + (χ₁/2)(d/ā)² ā`, with
  `ā = max(a, a_kink)`. The `|d|` term makes the cost non-differentiable at `d = 0`, so the
  first-order condition holds only outside a band and the deposit policy is

      d =  χ₁(V_a/V_b − 1 − χ₀)^{1/χ₂} ā   if V_a/V_b − 1 >  χ₀   (deposit)
      d = −χ₁(1 − V_a/V_b − χ₀)^{1/χ₂} ā   if V_a/V_b − 1 < −χ₀   (withdrawal)
      d = 0                                  otherwise               (INACTION)

  The kink is resolved, not smoothed: the sign of the candidate deposit selects the upwind
  direction in `a`, and when neither sign condition holds the household is inactive. The
  resulting mass of households with illiquid wealth but no liquid buffer is the KMV
  **wealthy hand-to-mouth** group.

General equilibrium ([`ct_two_asset_ge`](@ref)) closes the model with a Cobb-Douglas firm
renting the illiquid asset as capital (`r_a = αZ(K/L)^{α−1} − δ`, `w = (1−α)Z(K/L)^α`) and
government bonds in fixed net supply `B_supply` financed by a lump-sum tax `τ = r_b·B_supply`.
[`ct_two_asset_mit`](@ref) computes the deterministic transition after an aggregate shock.

# References
- Kaplan, G., Moll, B., & Violante, G. L. (2018). Monetary Policy According to HANK.
  *American Economic Review*, 108(3), 697–743.
- Achdou, Y., Han, J., Lasry, J.-M., Lions, P.-L., & Moll, B. (2022). Income and Wealth
  Distribution in Macroeconomics: A Continuous-Time Approach. *RES*, 89(1), 45–86.
"""


# =============================================================================
# Types
# =============================================================================

"""
    CTTwoAsset{T<:AbstractFloat}
    CTTwoAsset(; sigma=2.0, rho=0.06, r_a=0.05, r_b=0.02, chi=2.0, w=1.0,
               z=[0.8, 1.2], lambda=[0.5, 0.5], b_max=20.0, a_max=20.0,
               Ib=40, Ia=40, cost=:quadratic, chi0=0.04383, chi1=0.48236,
               chi2=0.40176, a_kink=0.0219, dmax=0.0, a_power=1.0, b_power=1.0,
               tau=0.0, alpha=0.36, delta=0.05, Z=1.0, B_supply=1.0)

Continuous-time two-asset household and general-equilibrium model parameters.

Solve stationary equilibrium directly via [`ct_two_asset_ge`](@ref) or
[`solve`](@ref), or compose via [`Presets.kmv_two_asset`](@ref).

# Fields
- `sigma::T`: household CRRA risk aversion.
- `rho::T`: household subjective discount rate.
- `r_a::T`: return on the illiquid asset (`r_a > r_b`).
- `r_b::T`: return on the liquid asset.
- `chi::T`: quadratic adjustment-cost scale (`cost === :quadratic`).
- `w::T`: wage rate.
- `income::CTPoissonIncome{T}`: `n_y`-state (`n_y ≥ 2`) continuous-time Markov labor-productivity process.
- `b_max::T`: upper bound of the liquid asset grid `[0, b_max]`.
- `a_max::T`: upper bound of the illiquid asset grid `[0, a_max]`.
- `Ib::Int`: number of liquid asset grid points.
- `Ia::Int`: number of illiquid asset grid points.
- `cost::Symbol`: adjustment-cost family (`:quadratic` or `:kinked`).
- `chi0::T`: linear kinked adjustment-cost parameter (`cost === :kinked`).
- `chi1::T`: convex scale parameter of the kinked adjustment cost (`cost === :kinked`).
- `chi2::T`: convex exponent parameter of the kinked adjustment cost (`cost === :kinked`).
- `a_kink::T`: illiquid-asset regularization offset `ā = max(a, a_kink)` (`cost === :kinked`).
- `dmax::T`: maximum absolute deposit rate cap for numerical stability.
- `a_power::T`: power-grid curvature exponent in `(0, 1]` for the illiquid grid (`1` is uniform).
- `b_power::T`: power-grid curvature exponent in `(0, 1]` for the liquid grid (`1` is uniform).
- `tau::T`: lump-sum fiscal tax.
- `alpha::T`: capital share in the Cobb-Douglas production function (GE block).
- `delta::T`: capital depreciation rate (GE block).
- `Z::T`: aggregate TFP level (GE block).
- `B_supply::T`: net supply of liquid government bonds (GE block).

# Keyword Arguments
- `sigma::Real=2.0`: CRRA risk aversion.
- `rho::Real=0.06`: discount rate.
- `r_a::Real=0.05`: illiquid asset return.
- `r_b::Real=0.02`: liquid asset return.
- `chi::Real=2.0`: quadratic adjustment-cost parameter.
- `w::Real=1.0`: wage rate.
- `z::AbstractVector=[0.8, 1.2]`: labor productivity levels (`n_y ≥ 2`) passed to [`CTPoissonIncome`](@ref).
- `lambda::AbstractVecOrMat=[0.5, 0.5]`: length-`n_y` Poisson exit intensities or `n_y × n_y` intensity matrix `Q` passed to [`CTPoissonIncome`](@ref).
- `b_max::Real=20.0`: upper liquid grid bound.
- `a_max::Real=20.0`: upper illiquid grid bound.
- `Ib::Int=40`: number of liquid grid points.
- `Ia::Int=40`: number of illiquid grid points.
- `cost::Symbol=:quadratic`: adjustment-cost family (`:quadratic` or `:kinked`).
- `chi0::Real=0.04383`: linear kink parameter (`:kinked`).
- `chi1::Real=0.48236`: convex scale parameter (`:kinked`).
- `chi2::Real=0.40176`: convex exponent parameter (`:kinked`).
- `a_kink::Real=0.0219`: illiquid regularization offset (`:kinked`).
- `dmax::Real=0.0`: deposit rate cap (`<= 0` defaults to `a_max + b_max`).
- `a_power::Real=1.0`: illiquid grid power exponent in `(0, 1]`.
- `b_power::Real=1.0`: liquid grid power exponent in `(0, 1]`.
- `tau::Real=0.0`: lump-sum tax.
- `alpha::Real=0.36`: capital share (GE block).
- `delta::Real=0.05`: depreciation rate (GE block).
- `Z::Real=1.0`: aggregate TFP level (GE block).
- `B_supply::Real=1.0`: net liquid bond supply (GE block).
"""
struct CTTwoAsset{T<:AbstractFloat}
    sigma::T
    rho::T
    r_a::T
    r_b::T
    chi::T
    w::T
    income::CTPoissonIncome{T}
    b_max::T
    a_max::T
    Ib::Int
    Ia::Int
    cost::Symbol
    chi0::T
    chi1::T
    chi2::T
    a_kink::T
    dmax::T
    a_power::T
    b_power::T
    tau::T
    alpha::T
    delta::T
    Z::T
    B_supply::T
end

function CTTwoAsset(; sigma::Real=2.0, rho::Real=0.06, r_a::Real=0.05, r_b::Real=0.02,
                      chi::Real=2.0, w::Real=1.0, z::AbstractVector=[0.8, 1.2],
                      lambda::AbstractVecOrMat=[0.5, 0.5],
                      b_max::Real=20.0, a_max::Real=20.0, Ib::Int=40, Ia::Int=40,
                      cost::Symbol=:quadratic, chi0::Real=0.04383, chi1::Real=0.48236,
                      chi2::Real=0.40176, a_kink::Real=0.0219, dmax::Real=0.0,
                      a_power::Real=1.0, b_power::Real=1.0, tau::Real=0.0,
                      alpha::Real=0.36, delta::Real=0.05, Z::Real=1.0, B_supply::Real=1.0)
    r_a > r_b || throw(ArgumentError(
        "CTTwoAsset: illiquid return r_a ($r_a) must exceed liquid return r_b ($r_b)."))
    cost in (:quadratic, :kinked) || throw(ArgumentError(
        "CTTwoAsset: cost must be :quadratic or :kinked, got :$cost"))
    cost === :kinked && chi1 <= 0 && throw(ArgumentError(
        "CTTwoAsset: the kinked cost needs chi1 > 0 (the convex-term scale), got $chi1"))
    (0 < a_power <= 1) || throw(ArgumentError(
        "CTTwoAsset: a_power must lie in (0, 1] — 1 is uniform, smaller is more L-shaped, got $a_power"))
    (0 < b_power <= 1) || throw(ArgumentError(
        "CTTwoAsset: b_power must lie in (0, 1] — 1 is uniform, smaller is more L-shaped, got $b_power"))
    cost === :kinked && chi2 <= 0 && throw(ArgumentError(
        "CTTwoAsset: the kinked cost needs chi2 > 0 (the convex-term exponent), got $chi2"))
    cost === :kinked && chi0 < 0 && throw(ArgumentError(
        "CTTwoAsset: chi0 must be >= 0, got $chi0"))
    cost === :kinked && a_kink <= 0 && throw(ArgumentError(
        "CTTwoAsset: a_kink must be > 0 — it regularizes (d/a)^2 at a = 0, got $a_kink"))
    T = promote_type(typeof(sigma), typeof(rho), typeof(r_a), typeof(r_b), typeof(chi),
                     typeof(w), eltype(z), eltype(lambda), typeof(b_max), typeof(a_max),
                     typeof(chi0), typeof(chi1), typeof(chi2), typeof(a_kink), typeof(dmax),
                     typeof(a_power), typeof(b_power), typeof(tau),
                     typeof(alpha), typeof(delta), typeof(Z), typeof(B_supply), Float64)
    inc = lambda isa AbstractMatrix ?
        CTPoissonIncome{T}(collect(T, z), Matrix{T}(lambda)) :
        CTPoissonIncome{T}(collect(T, z), collect(T, lambda))
    return CTTwoAsset{T}(T(sigma), T(rho), T(r_a), T(r_b), T(chi), T(w), inc,
                          T(b_max), T(a_max), Ib, Ia, cost, T(chi0), T(chi1), T(chi2),
                          T(a_kink), T(dmax > 0 ? dmax : a_max + b_max),
                          T(a_power), T(b_power), T(tau),
                          T(alpha), T(delta), T(Z), T(B_supply))
end

"""
    _ct2_reprice(m::CTTwoAsset, r_a, r_b, w, tau) → CTTwoAsset

Copy `m` with new prices. Used by the GE loop and the transition path, which re-solve the
same household block at many price vectors.
"""
function _ct2_reprice(m::CTTwoAsset{T}, r_a::T, r_b::T, w::T, tau::T) where {T<:AbstractFloat}
    return CTTwoAsset{T}(m.sigma, m.rho, r_a, r_b, m.chi, w, m.income, m.b_max, m.a_max,
                         m.Ib, m.Ia, m.cost, m.chi0, m.chi1, m.chi2, m.a_kink, m.dmax,
                         m.a_power, m.b_power, tau,
                         m.alpha, m.delta, m.Z, m.B_supply)
end

"""
    _ct2_deposit(m, R, a_eff) → d

Deposit policy from the adjustment-cost FOC `∂χ/∂d = R − 1`, where `R = V_a/V_b`.

For the smooth quadratic cost this is `d = (R − 1)/χ`, which is nonzero whenever `R ≠ 1`.
For the KMV kinked cost `χ = χ₀|d| + (χ₁/2)(d/ā)²ā` the marginal cost jumps from `−χ₀` to
`+χ₀` at `d = 0`, so the FOC has **no solution** for `|R − 1| ≤ χ₀` and the household is
inactive — the band that generates wealthy hand-to-mouth households.
"""
@inline function _ct2_deposit(m::CTTwoAsset{T}, R::T, a_eff::T) where {T<:AbstractFloat}
    x = R - one(T)
    if m.cost === :kinked
        if x > m.chi0
            return min(m.chi1 * (x - m.chi0)^(one(T) / m.chi2) * a_eff, m.dmax)
        elseif x < -m.chi0
            return max(-m.chi1 * (-x - m.chi0)^(one(T) / m.chi2) * a_eff, -m.dmax)
        else
            return zero(T)
        end
    else
        return x / m.chi
    end
end

"""
    _ct2_adj_cost(m, d, a_eff) → χ(d, a)

Adjustment cost paid on a deposit `d` at illiquid holdings `a`.
"""
@inline function _ct2_adj_cost(m::CTTwoAsset{T}, d::T, a_eff::T) where {T<:AbstractFloat}
    d == zero(T) && return zero(T)
    if m.cost === :kinked
        x = abs(d) / a_eff
        return (m.chi0 * x + x^(one(T) + m.chi2) * m.chi1^(-m.chi2) / (one(T) + m.chi2)) * a_eff
    else
        return (m.chi / 2) * d^2
    end
end

"""
    CTTwoAssetSolution{T<:AbstractFloat}

Stationary partial-equilibrium solution of a continuous-time two-asset household model.

`hjb_converged` is `true` only when **both** the HJB and the stationary KFE converged;
`kfe_residual` reports the true discrete mass stationarity residual `‖Aᵀm‖_∞` and
`hjb_iterations` the number of implicit HJB steps taken, so a non-converged solve is
diagnosable rather than silent.

# Fields
- `b::Vector{T}`: liquid asset grid (`Ib` points).
- `a::Vector{T}`: illiquid asset grid (`Ia` points).
- `V::Array{T,3}`: value function on `(b, a, z)` (`Ib × Ia × n_y`).
- `c::Array{T,3}`: consumption policy (`Ib × Ia × n_y`).
- `d::Array{T,3}`: illiquid deposit/withdrawal policy (`Ib × Ia × n_y`).
- `sb::Array{T,3}`: liquid asset saving drift (`Ib × Ia × n_y`).
- `sa::Array{T,3}`: illiquid asset saving drift (`Ib × Ia × n_y`).
- `g::Array{T,3}`: stationary joint density (`Ib × Ia × n_y`), satisfying `g[i,j,k] * bdelta[i] * adelta[j] == m[i,j,k]`.
- `B::T`: aggregate liquid wealth holdings.
- `A::T`: aggregate illiquid wealth holdings.
- `gen::SparseMatrixCSC{T,Int}`: sparse infinitesimal generator (`(n_y·Ib·Ia) × (n_y·Ib·Ia)`).
- `hjb_converged::Bool`: combined HJB and KFE convergence flag.
- `kfe_residual::T`: stationarity residual `‖Aᵀm‖_∞` (keyword default `T(NaN)`).
- `hjb_iterations::Int`: number of implicit HJB iterations performed (keyword default `0`).
- `bdelta::Vector{T}`: quadrature weights along the liquid grid `b`.
- `adelta::Vector{T}`: quadrature weights along the illiquid grid `a`.
"""
struct CTTwoAssetSolution{T<:AbstractFloat}
    b::Vector{T}
    a::Vector{T}
    V::Array{T,3}
    c::Array{T,3}
    d::Array{T,3}
    sb::Array{T,3}
    sa::Array{T,3}
    g::Array{T,3}
    B::T
    A::T
    gen::SparseMatrixCSC{T,Int}
    hjb_converged::Bool
    kfe_residual::T
    hjb_iterations::Int
    bdelta::Vector{T}
    adelta::Vector{T}

    # Trailing diagnostics are keywords with defaults, so the existing 12-positional
    # construction contract is unchanged.
    function CTTwoAssetSolution{T}(b, a, V, c, d, sb, sa, g, B, A, gen, hjb_converged;
                                   kfe_residual::Real=T(NaN),
                                   hjb_iterations::Int=0,
                                   bdelta::Vector{T}=_ct2_deltas(collect(T, b))[2],
                                   adelta::Vector{T}=_ct2_deltas(collect(T, a))[2]
                                   ) where {T<:AbstractFloat}
        new{T}(b, a, V, c, d, sb, sa, g, B, A, gen, hjb_converged,
               T(kfe_residual), hjb_iterations, bdelta, adelta)
    end
end

# =============================================================================
# Solver
# =============================================================================

# Linear index for (i_b, j_a, k_z), column-major: b fastest, then a, then z.
@inline _idx2(i, j, k, Ib, Ia) = i + (j - 1) * Ib + (k - 1) * Ib * Ia

# Income switching block for the two-asset state space ((n_y·Ib·Ia) square).
function _ct2_aswitch(m::CTTwoAsset{T}) where {T<:AbstractFloat}
    Ib = m.Ib; Ia = m.Ia
    Q = m.income.Q
    n_y = length(m.income.z)
    n_ba = Ib * Ia
    n = n_y * n_ba
    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, n_y * n_y * n_ba)
    sizehint!(cols, n_y * n_y * n_ba)
    sizehint!(vals, n_y * n_y * n_ba)
    @inbounds for k in 1:n_y
        off_k = (k - 1) * n_ba
        for kp in 1:n_y
            q = Q[k, kp]
            q == zero(T) && continue
            off_kp = (kp - 1) * n_ba
            for idx_ba in 1:n_ba
                push!(rows, off_k + idx_ba)
                push!(cols, off_kp + idx_ba)
                push!(vals, q)
            end
        end
    end
    return sparse(rows, cols, vals, n, n)
end

"""
    _ct2_power_grid(T, lo, hi, n, k) → Vector{T}

Power-spaced grid, KMV's `PowerSpacedGrid`: `x = range(0,1,n)`, `z = x^(1/k)`,
`y = lo + (hi-lo)·z`. `k = 1` is uniform and `k → 0` is L-shaped, i.e. increasingly
concentrated near `lo`. KMV run `k = 0.15` on the illiquid grid and `k = 0.35` on the liquid
one, which is what lets 40 nodes span an illiquid ceiling of 2000× quarterly output.

Resolution matters here for a reason specific to the deposit FOC: it divides by `V_b`, and a
UNIFORM grid over a wide `[0, b_max]` leaves `V` almost flat in `b` at the top, so `V_b → 0`,
`V_a/V_b` explodes, and the FOC deposit runs into `dmax`.
"""
function _ct2_power_grid(::Type{T}, lo::Real, hi::Real, n::Int, k::Real) where {T<:AbstractFloat}
    n >= 2 || throw(ArgumentError("_ct2_power_grid: need n >= 2, got $n"))
    n == 2 && return T[lo, hi]
    x = range(zero(T), one(T); length=n)
    z = x .^ (one(T) / T(k))
    g = T(lo) .+ (T(hi) - T(lo)) .* z
    g[1] = T(lo); g[end] = T(hi)          # exact endpoints against roundoff
    return collect(T, g)
end

"""
    _ct2_deltas(g::Vector{T}) → (dg, delta)

Node spacings `dg[i] = g[i+1] - g[i]` (length `n-1`) and the trapezoidal integration weights
`delta` (length `n`) attached to each node, matching KMV's `dagrid`/`adelta`. On a uniform
grid `delta` is constant at the step in the interior and half-width at the boundaries.
"""
function _ct2_deltas(g::Vector{T}) where {T<:AbstractFloat}
    n = length(g)
    dg = diff(g)
    delta = zeros(T, n)
    delta[1] = dg[1] / 2
    @inbounds for i in 2:(n - 1)
        delta[i] = (dg[i - 1] + dg[i]) / 2
    end
    delta[n] = dg[n - 1] / 2
    return dg, delta
end

"""
    _ct2_adj_scale(m, a) → ā

Illiquid scale in the KMV adjustment cost, `ā = max(κ₃, a)` (their `max(kappa3, la)`), which
keeps the deposit *rate* `d/ā` finite at the borrowing constraint.
"""
@inline _ct2_adj_scale(m::CTTwoAsset{T}, a::T) where {T<:AbstractFloat} = max(a, m.a_kink)

# Consistent liquid return bounds: r_b ∈ [-rho, min(r_a - 1e-4, rho - 1e-4)],
# always maintaining r_b < r_a strictly even if r_a dips below -rho.
@inline function _ct2_rb_bounds(rho::T, r_a::T) where {T<:AbstractFloat}
    hi = min(r_a - T(1e-4), rho - T(1e-4))
    lo = min(-rho, hi - T(1e-4))
    return lo, hi
end

"""
    _ct2_policy_and_generator(m, V, b, a, dbg, dag, Aswitch) → (c, d, sb, sa, A)

Consumption, deposit, liquid/illiquid drifts and the sparse generator for the two-asset HJB,
following Kaplan, Moll & Violante (2018), `HJBUpdate.f90` in their replication code.

The scheme makes **two separate** upwind decisions, each with its own Hamiltonian:

1. **Consumption/saving** — three candidates (forward `b`, backward `b`, and the stationary
   point where the budget constraint replaces the FOC), compared by
   `H_c = u(c) + V_b·s` with `s = income + r_b·b − c`. The deposit is *excluded* from `s`
   here; it is added to the liquid drift afterwards.
2. **The deposit** — three candidates from the derivative pairs `(V_aF,V_bB)`, `(V_aB,V_bF)`
   and `(V_aB,V_bB)`, compared by the **deposit-only** Hamiltonian

       H_d = V_a·d − V_b·(d + χ(d,a))

   which is zero at `d = 0`. A candidate is admissible only if `H_d > 0` — that is the
   inaction test, and it is why the kinked cost produces a genuine inaction region rather
   than a smoothed one. The `(a,b)` direction pair must also be consistent with the flows the
   candidate implies, and the relevant test for the liquid direction is the sign of
   `d + χ(d,a)` (the net liquid outflow), not the sign of `d`:

   | candidate | admissible when |
   |---|---|
   | `(V_aF, V_bB)` deposit | `d > 0` and `H_d > 0` |
   | `(V_aB, V_bF)` withdraw, liquid rises | `d ≤ −χ(d,a)` and `H_d > 0` |
   | `(V_aB, V_bB)` withdraw, liquid falls | `−χ(d,a) < d ≤ 0` and `H_d > 0` |

   At most one is admissible; if none is, `d = 0`.

Finally `s_b = s − d − χ(d,a)` and `s_a = r_a·a + d`. The generator is upwinded on those
drift signs with reflecting boundaries, so every row sums to zero and mass is conserved.
"""
function _ct2_policy_and_generator(m::CTTwoAsset{T}, V::AbstractArray{T,3}, b::Vector{T},
                                    a::Vector{T}, dbg::Vector{T}, dag::Vector{T},
                                    Aswitch::SparseMatrixCSC{T,Int}) where {T<:AbstractFloat}
    Ib = m.Ib; Ia = m.Ia; z = m.income.z; σ = m.sigma
    n_y = length(z)
    n = n_y * Ib * Ia
    c = zeros(T, Ib, Ia, n_y); d = zeros(T, Ib, Ia, n_y)
    sb = zeros(T, Ib, Ia, n_y); sa = zeros(T, Ib, Ia, n_y)

    c_min = T(1e-10)
    NEG = T(-1e12)

    n_slices = n_y * Ia
    rows_slices = [Int[] for _ in 1:n_slices]
    cols_slices = [Int[] for _ in 1:n_slices]
    vals_slices = [T[] for _ in 1:n_slices]

    _parallel_for(n_slices; threaded=(n_slices >= 8)) do sl
        k = (sl - 1) ÷ Ia + 1
        j = (sl - 1) % Ia + 1
        r_sl = rows_slices[sl]; sizehint!(r_sl, 5 * Ib)
        c_sl = cols_slices[sl]; sizehint!(c_sl, 5 * Ib)
        v_sl = vals_slices[sl]; sizehint!(v_sl, 5 * Ib)
        a_eff = _ct2_adj_scale(m, a[j])
        inc = m.w * z[k] - m.tau
        @inbounds for i in 1:Ib
            res = inc + m.r_b * b[i]          # KMV `gbdrift + h*gnetwage`

            # Non-uniform spacings: the forward difference at `i` divides by `dbg[i]`,
            # the backward one by `dbg[i-1]`.
            VbF = i < Ib ? (V[i+1, j, k] - V[i, j, k]) / dbg[i] : T(NaN)
            VbB = i > 1 ? (V[i, j, k] - V[i-1, j, k]) / dbg[i-1] : T(NaN)
            VaF = j < Ia ? (V[i, j+1, k] - V[i, j, k]) / dag[j] : T(NaN)
            VaB = j > 1 ? (V[i, j, k] - V[i, j-1, k]) / dag[j-1] : T(NaN)

            @inline function optcons(Vb)
                if isfinite(Vb) && Vb > zero(T)
                    cc_ = Vb^(-one(T) / σ)
                    ss_ = res - cc_
                    return cc_, ss_, (cc_ > zero(T) ? _ct_u(cc_, σ) + Vb * ss_ : NEG)
                else
                    cc_ = max(res, c_min)
                    return cc_, zero(T), _ct_u(cc_, σ)
                end
            end

            cF, sF, HcF = i < Ib ? optcons(VbF) : (max(res, c_min), zero(T), NEG)
            i < Ib || (sF = zero(T))
            cB, sB, HcB = i > 1 ? optcons(VbB) : optcons(T(NaN))
            c0, s0, Hc0 = optcons(T(NaN))
            validF = (i < Ib) && sF > zero(T)
            validB = sB < zero(T)

            local cc::T, s_cons::T
            if validF && (!validB || HcF >= HcB) && HcF >= Hc0
                cc = cF; s_cons = sF
            elseif validB && (!validF || HcB >= HcF) && HcB >= Hc0
                cc = cB; s_cons = sB
            else
                cc = c0; s_cons = s0
            end

            @inline function Hdep(dc, Va, Vb)
                return Va * dc - Vb * (dc + _ct2_adj_cost(m, dc, a_eff))
            end

            dFB = zero(T); HdFB = NEG; okFB = false
            if j < Ia && i > 1 && isfinite(VaF) && isfinite(VbB) && VbB > zero(T)
                dFB = _ct2_deposit(m, VaF / VbB, a_eff)
                HdFB = Hdep(dFB, VaF, VbB)
                okFB = dFB > zero(T) && HdFB > zero(T)
            end

            dBF = zero(T); HdBF = NEG; okBF = false
            if j > 1 && i < Ib && isfinite(VaB) && isfinite(VbF) && VbF > zero(T)
                dBF = _ct2_deposit(m, VaB / VbF, a_eff)
                HdBF = Hdep(dBF, VaB, VbF)
                okBF = dBF <= -_ct2_adj_cost(m, dBF, a_eff) && HdBF > zero(T)
            end

            dBB = zero(T); HdBB = NEG; okBB = false
            if j > 1 && isfinite(VaB)
                VbB_use = i == 1 ? _ct_uprime(max(cB, c_min), σ) : VbB
                if isfinite(VbB_use) && VbB_use > zero(T)
                    dBB = _ct2_deposit(m, VaB / VbB_use, a_eff)
                    HdBB = Hdep(dBB, VaB, VbB_use)
                    okBB = dBB > -_ct2_adj_cost(m, dBB, a_eff) && dBB <= zero(T) &&
                           HdBB > zero(T)
                end
            end

            dd = zero(T)
            if okFB && (!okBF || HdFB >= HdBF) && (!okBB || HdFB >= HdBB)
                dd = dFB
            elseif okBF && (!okFB || HdBF >= HdFB) && (!okBB || HdBF >= HdBB)
                dd = dBF
            elseif okBB && (!okFB || HdBB >= HdFB) && (!okBF || HdBB >= HdBF)
                dd = dBB
            end

            # ── drifts ──
            s_b = s_cons - dd - _ct2_adj_cost(m, dd, a_eff)
            s_a = m.r_a * a[j] + dd
            cc = max(cc, c_min)

            c[i, j, k] = cc; d[i, j, k] = dd; sb[i, j, k] = s_b; sa[i, j, k] = s_a

            kk = _idx2(i, j, k, Ib, Ia)
            Xb = i > 1 ? -min(s_b, zero(T)) / dbg[i-1] : zero(T)
            Zb = i < Ib ? max(s_b, zero(T)) / dbg[i] : zero(T)
            Xa = j > 1 ? -min(s_a, zero(T)) / dag[j-1] : zero(T)
            Za = j < Ia ? max(s_a, zero(T)) / dag[j] : zero(T)
            push!(r_sl, kk); push!(c_sl, kk); push!(v_sl, -(Xb + Zb + Xa + Za))
            Xb != zero(T) && (push!(r_sl, kk); push!(c_sl, _idx2(i-1, j, k, Ib, Ia)); push!(v_sl, Xb))
            Zb != zero(T) && (push!(r_sl, kk); push!(c_sl, _idx2(i+1, j, k, Ib, Ia)); push!(v_sl, Zb))
            Xa != zero(T) && (push!(r_sl, kk); push!(c_sl, _idx2(i, j-1, k, Ib, Ia)); push!(v_sl, Xa))
            Za != zero(T) && (push!(r_sl, kk); push!(c_sl, _idx2(i, j+1, k, Ib, Ia)); push!(v_sl, Za))
        end
    end
    tot_nnz = sum(length, rows_slices)
    rows = Vector{Int}(undef, tot_nnz)
    cols = Vector{Int}(undef, tot_nnz)
    vals = Vector{T}(undef, tot_nnz)
    pos = 1
    @inbounds for sl in 1:n_slices
        len = length(rows_slices[sl])
        len == 0 && continue
        copyto!(rows, pos, rows_slices[sl], 1, len)
        copyto!(cols, pos, cols_slices[sl], 1, len)
        copyto!(vals, pos, vals_slices[sl], 1, len)
        pos += len
    end
    A = sparse(rows, cols, vals, n, n) + Aswitch
    return c, d, sb, sa, A
end

"""
    ct_two_asset_solve(m::CTTwoAsset; max_iter=200, tol=1e-6, Delta=1000.0,
                       V_init=nothing) → CTTwoAssetSolution

Solve the two-asset household problem at the given returns/wage and compute the stationary
joint distribution. The HJB is iterated by the implicit upwind scheme; the stationary
cell probability mass solves `Aᵀ m = 0` with `Σ m = 1`, and the density is recovered as
`g = m ./ (bdelta ⊗ adelta)` so `∫ g db da = Σ m = 1` exactly on both uniform and power
grids. Returns the value, policies, distribution, aggregate liquid (`B`) and illiquid (`A`)
holdings, and the generator.

Pass `V_init` (an `Ib×Ia×n_y` array, e.g. the value function from a nearby price vector) to
warm-start the HJB. The general-equilibrium loop uses this to cut the cost of re-solving the
household block at each candidate price.

# Keyword Arguments
- `max_iter::Int=200`: maximum number of implicit HJB iterations.
- `tol::Real=1e-6`: sup-norm convergence tolerance on successive value iterates.
- `Delta::Real=1000.0`: implicit HJB time step size.
- `check_stationarity::Bool=true`: run [`ct_two_asset_stationarity`](@ref) before solving and warn on excessive illiquid ceiling mass afterward.
- `V_init::Union{Nothing,AbstractArray}=nothing`: optional `Ib × Ia × n_y` initial value function for warm starting.
"""
function ct_two_asset_solve(m::CTTwoAsset{T}; max_iter::Int=200, tol::Real=1e-6,
                             Delta::Real=1000.0,
                             check_stationarity::Bool=true,
                             V_init::Union{Nothing,AbstractArray}=nothing) where {T<:AbstractFloat}
    if check_stationarity
        st = ct_two_asset_stationarity(m)
        st.ok || @warn "ct_two_asset_solve: illiquid wealth diverges on this calibration; " *
                       "the stationary distribution will be an artifact of a_max. " * st.message
    end
    Ib = m.Ib; Ia = m.Ia; z = m.income.z; σ = m.sigma; ρ = m.rho
    n_y = length(z)
    n = n_y * Ib * Ia
    b = _ct2_power_grid(T, zero(T), m.b_max, Ib, m.b_power)
    a = _ct2_power_grid(T, zero(T), m.a_max, Ia, m.a_power)
    dbg, bdelta = _ct2_deltas(b)
    dag, adelta = _ct2_deltas(a)
    # Cell area weight per linear index, matching `_idx2` (b fastest, then a, then z).
    wvec = Vector{T}(undef, n)
    @inbounds for kk in 1:n_y, jj in 1:Ia, ii in 1:Ib
        wvec[_idx2(ii, jj, kk, Ib, Ia)] = bdelta[ii] * adelta[jj]
    end
    Δ = T(Delta)
    inv_Δ = one(T) / Δ
    Aswitch = _ct2_aswitch(m)

    # Initial guess: warm start, or consume liquid income plus both asset returns.
    V = if V_init !== nothing
        size(V_init) == (Ib, Ia, n_y) || throw(ArgumentError(
            "ct_two_asset_solve: V_init must be $((Ib, Ia, n_y)), got $(size(V_init))"))
        Array{T,3}(V_init)
    else
        V0 = zeros(T, Ib, Ia, n_y)
        @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
            flow = m.w * z[k] - m.tau + m.r_b * b[i] + m.r_a * a[j]
            V0[i, j, k] = _ct_u(max(flow, T(1e-10)), σ) / ρ
        end
        V0
    end

    c = zeros(T, Ib, Ia, n_y); d = similar(c); sb = similar(c); sa = similar(c)
    converged = false
    hjb_iters = 0
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    v_buf = Vector{T}(undef, n)
    rhs = Vector{T}(undef, n)
    for it in 1:max_iter
        hjb_iters = it
        c, d, sb, sa, A = _ct2_policy_and_generator(m, V, b, a, dbg, dag, Aswitch)
        @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
            idx = _idx2(i, j, k, Ib, Ia)
            rhs[idx] = _ct_u(c[i, j, k], σ) + V[i, j, k] * inv_Δ
        end
        B = (inv_Δ + ρ) * LinearAlgebra.I - A
        F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B)
        LinearAlgebra.ldiv!(v_buf, F_hjb, rhs)
        dist = zero(T)
        @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
            idx = _idx2(i, j, k, Ib, Ia)
            vn = v_buf[idx]
            dv = abs(vn - V[i, j, k])
            dv > dist && (dist = dv)
            V[i, j, k] = vn
        end
        if dist < tol
            converged = true
            break
        end
    end
    c, d, sb, sa, A = _ct2_policy_and_generator(m, V, b, a, dbg, dag, Aswitch)

    # Stationary cell probability mass via implicit KFE iterated to stationarity.
    # Every row of A sums to zero (1ᵀ Aᵀ = 0), so (I - dt·Aᵀ) m^{n+1} = m^n conserves
    # unweighted cell mass m (Σ m = 1), NOT density g (Achdou et al. 2022; KMV KFEquation.f90).
    # Density is recovered once after convergence via g = m ./ wvec so g * wvec == m exactly.
    AT = copy(transpose(A))
    dt_kfe = T(1e4)
    Bk = LinearAlgebra.I - dt_kfe * AT
    Fk = T === Float64 ? SparseArrays.lu(Bk) : LinearAlgebra.factorize(Bk)
    m_vec = fill(one(T) / T(n), n)                 # uniform cell mass start, Σ m = 1
    m_new = Vector{T}(undef, n)
    for _ in 1:5000
        LinearAlgebra.ldiv!(m_new, Fk, m_vec)
        norm_m = zero(T)
        @inbounds for idx in 1:n
            v_i = max(m_new[idx], zero(T))
            m_new[idx] = v_i
            norm_m += v_i
        end
        inv_norm = one(T) / norm_m
        delta = zero(T)
        @inbounds for idx in 1:n
            val = m_new[idx] * inv_norm
            m_new[idx] = val
            d_i = abs(val - m_vec[idx])
            d_i > delta && (delta = d_i)
        end
        m_vec, m_new = m_new, m_vec
        delta < T(1e-12) && break
    end
    kfe_res = maximum(abs, AT * m_vec)             # true stationarity residual ‖Aᵀm‖_∞
    converged = converged && (kfe_res < T(1e-6))

    # Recover density g = m ./ wvec so g[i,j,k] * bdelta[i] * adelta[j] == m[i,j,k] exactly.
    g_vec = m_vec ./ wvec
    g = reshape(g_vec, Ib, Ia, n_y)

    # Aggregates: exact integration against cell mass m (no double-weighting by wvec).
    Bagg = zero(T); Aagg = zero(T)
    @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
        m_ijk = m_vec[_idx2(i, j, k, Ib, Ia)]
        Bagg += b[i] * m_ijk
        Aagg += a[j] * m_ijk
    end

    sol = CTTwoAssetSolution{T}(b, a, V, c, d, sb, sa, g, Bagg, Aagg, A, converged;
                                kfe_residual=kfe_res, hjb_iterations=hjb_iters,
                                bdelta=bdelta, adelta=adelta)

    if check_stationarity
        cm_ill = ceiling_mass(sol).illiquid
        cm_ill > T(0.05) && @warn "ct_two_asset_solve: $(round(100 * cm_ill; digits=1))% " *
            "of stationary mass sits on the illiquid grid ceiling a_max = $(m.a_max); " *
            "the aggregate illiquid stock partly reflects the grid bound, not household " *
            "behavior. Raise a_max (or move a* = 1/(chi*r_a) further above it). See #559."
    end

    return sol
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::CTTwoAsset{T}) where {T}
    print(io, "CTTwoAsset{$T}(σ=$(m.sigma), ρ=$(m.rho), r_a=$(m.r_a), r_b=$(m.r_b), ",
              "χ=$(m.chi), Ib=$(m.Ib), Ia=$(m.Ia))")
end

function Base.show(io::IO, s::CTTwoAssetSolution{T}) where {T}
    print(io, "CTTwoAssetSolution{$T}: liquid B=$(_fmt(s.B; digits=4)), ",
              "illiquid A=$(_fmt(s.A; digits=4)), converged=$(s.hjb_converged)")
end

"""
    report(s::CTTwoAssetSolution)

Print aggregate liquid and illiquid holdings, the illiquid share of wealth, the poor and
wealthy hand-to-mouth shares (see [`hand_to_mouth`](@ref)), the mass sitting on the illiquid
ceiling, and the convergence flags.
"""
function report(io::IO, s::CTTwoAssetSolution{T}) where {T}
    total = s.B + s.A
    illiq_share = total > zero(T) ? s.A / total : zero(T)
    htm = hand_to_mouth(s)
    cm = ceiling_mass(s)
    _show_spec_table(io, "Continuous-Time Two-Asset HANK (KMV-style) — Stationary Solution",
        ["Aggregate liquid B" => _fmt(s.B; digits=6), "Aggregate illiquid A" => _fmt(s.A; digits=6),
         "Illiquid wealth share" => _fmt(illiq_share; digits=4),
         "Poor hand-to-mouth" => _fmt(htm.poor; digits=4),
         "Wealthy hand-to-mouth" => _fmt(htm.wealthy; digits=4),
         "Mass on illiquid ceiling" => _fmt(cm.illiquid; digits=4),
         "HJB converged" => _yesno(s.hjb_converged),
         "HJB iterations" => string(s.hjb_iterations)])
    return nothing
end
report(s::CTTwoAssetSolution) = report(stdout, s)   # G-17 (#254): io-routed report

# =============================================================================
# Hand-to-mouth statistics and grid diagnostics
# =============================================================================

"""
    hand_to_mouth(s::CTTwoAssetSolution; b_threshold=nothing, a_threshold=nothing)
        → (poor, wealthy, total, b_threshold, a_threshold)

Share of households holding (almost) no liquid wealth, split by illiquid holdings.

A household is **hand-to-mouth** when `b ≤ b_threshold`. It is **poor** hand-to-mouth when it
also has `a ≤ a_threshold`, and **wealthy** hand-to-mouth when `a > a_threshold`: illiquid
wealth, no liquid buffer. The wealthy group is the target of Kaplan, Moll & Violante (2018)
and exists only under an adjustment cost with an **inaction region** — see `cost=:kinked`.

Defaults put `b_threshold` at one liquid grid step and `a_threshold` at one illiquid grid
step, i.e. "on the first grid cell". Supply explicit thresholds (e.g. a fraction of average
income `w·E[z]`) for a calibration-based definition.

# Keyword Arguments
- `block`: optional `Symbol` naming the target `@agent` block in a multi-agent `Economy` (`nothing` selects the unique agent block).
"""
function hand_to_mouth(s::CTTwoAssetSolution{T};
                       b_threshold::Union{Nothing,Real}=nothing,
                       a_threshold::Union{Nothing,Real}=nothing) where {T<:AbstractFloat}
    b_thr = b_threshold === nothing ? s.bdelta[1] * 2 : T(b_threshold)
    a_thr = a_threshold === nothing ? s.adelta[1] * 2 : T(a_threshold)

    poor = zero(T); wealthy = zero(T)
    @inbounds for k in axes(s.g, 3), j in axes(s.g, 2), i in axes(s.g, 1)
        s.b[i] <= b_thr || continue
        mass = s.g[i, j, k] * s.bdelta[i] * s.adelta[j]
        if s.a[j] <= a_thr
            poor += mass
        else
            wealthy += mass
        end
    end
    return (poor=poor, wealthy=wealthy, total=poor + wealthy,
            b_threshold=b_thr, a_threshold=a_thr)
end

"""
    ceiling_mass(s::CTTwoAssetSolution) → (liquid, illiquid)

Probability mass sitting on the top node of each asset grid. Both should be negligible; a
non-negligible illiquid figure usually means the calibration is on the wrong side of the
stationarity condition (see [`ct_two_asset_stationarity`](@ref)) rather than that `a_max` is
merely too small.

# Keyword Arguments
- `block`: optional `Symbol` naming the target `@agent` block in a multi-agent `Economy` (`nothing` selects the unique agent block).
"""
function ceiling_mass(s::CTTwoAssetSolution{T}) where {T<:AbstractFloat}
    liq = sum(s.g[end, j, k] * s.bdelta[end] * s.adelta[j]
              for j in axes(s.g, 2), k in axes(s.g, 3))
    ill = sum(s.g[i, end, k] * s.bdelta[i] * s.adelta[end]
              for i in axes(s.g, 1), k in axes(s.g, 3))
    return (liquid=liq, illiquid=ill)
end

"""
    ct_two_asset_stationarity(m::CTTwoAsset) → (ok, bound, a_star, message, ceiling_mass)

Check whether the calibration can support a **bounded** illiquid-wealth distribution.

In the no-deposit region illiquid wealth drifts at `s_a = r_a·a`, so halting it requires a
withdrawal that grows with `a`. Whether the adjustment cost can deliver one depends on its
specification. With `V_a/V_b ≥ 0` the largest withdrawal is the one at `V_a/V_b = 0`:

- `cost = :quadratic` — `d = (V_a/V_b − 1)/χ`, so the largest withdrawal is the **constant**
  `1/χ`, independent of how much illiquid wealth the household holds. A constant cannot
  offset a return that scales with `a`, so illiquid wealth diverges above
  `a* = 1/(χ·r_a)`; the model is usable only on a grid with `a_max < a*`.
- `cost = :kinked` — `|d| = χ₁(|V_a/V_b − 1| − χ₀)^{1/χ₂}·max(a, a_kink)`, capped at `dmax`.
  The withdrawal **rate** is therefore bounded by `χ₁(1 − χ₀)^{1/χ₂}`, and illiquid wealth
  is stationary iff that rate exceeds `r_a`. Note `χ₁` *multiplies* the withdrawal in this
  (KMV) parameterization, so a **larger** `χ₁` is more stationary, not less. Once
  `dmax` binds the cap is a constant again, which re-imposes `a* = dmax/r_a`.

# Keyword Arguments
- `margin::Real=T(0.9)`: safety factor in `(0, 1]` requiring `a_max <= margin * a*` under `:quadratic` adjustment costs.
- `max_ceiling_mass::Union{Nothing,Real}=nothing`: optional upper threshold on illiquid ceiling mass (requires `solution`; defaults to `0.05` when `solution` is supplied).
- `solution::Union{Nothing,CTTwoAssetSolution}=nothing`: optional solved stationary distribution evaluated for ceiling-mass pile-up.
"""
function ct_two_asset_stationarity(m::CTTwoAsset{T};
                                   margin::Real=T(0.9),
                                   max_ceiling_mass::Union{Nothing,Real}=nothing,
                                   solution::Union{Nothing,CTTwoAssetSolution}=nothing) where {T<:AbstractFloat}
    mgn = T(margin)
    (zero(T) < mgn ≤ one(T)) || throw(ArgumentError(
        "ct_two_asset_stationarity: margin must be in (0, 1]; got $margin"))

    if m.cost === :kinked
        rate = m.chi1 * (one(T) - m.chi0)^(one(T) / m.chi2)
        a_star_dmax = m.dmax / m.r_a
        ok_rate = rate > m.r_a
        a_star = ok_rate ? (m.a_max < a_star_dmax ? T(Inf) : a_star_dmax) : zero(T)
        ok = ok_rate && m.a_max < a_star_dmax
        msg = if !ok_rate
            "kinked cost: the maximum withdrawal rate chi1*(1-chi0)^(1/chi2) = " *
            "$(_fmt(rate; digits=4)) does not exceed r_a = $(m.r_a), so illiquid " *
            "wealth grows faster than any household can unwind it and the stationary " *
            "distribution is a grid artifact. RAISE chi1 (it multiplies the withdrawal " *
            "in this parameterization) or lower r_a. See #509."
        elseif m.a_max >= a_star_dmax
            "kinked cost: the withdrawal rate is adequate " *
            "($(_fmt(rate; digits=4)) > r_a = $(m.r_a)), but the absolute cap " *
            "dmax = $(m.dmax) binds above a* = dmax/r_a = " *
            "$(_fmt(a_star_dmax; digits=4)) <= a_max = $(m.a_max), which re-imposes " *
            "a constant withdrawal and hence divergence. Raise dmax or lower a_max. See #509."
        else
            "kinked cost: maximum withdrawal rate chi1*(1-chi0)^(1/chi2) = " *
            "$(_fmt(rate; digits=4)) > r_a = $(m.r_a); illiquid wealth is bounded."
        end
        base = (ok=ok, bound=rate, a_star=a_star, message=msg)
    else
        bound = one(T) / (m.chi * m.r_a)
        ok_margin = m.a_max ≤ mgn * bound
        ok = m.a_max < bound && ok_margin
        msg = if m.a_max >= bound
            "quadratic cost: a_max = $(m.a_max) >= 1/(chi*r_a) = $(_fmt(bound; digits=4)). " *
            "The level-quadratic cost caps withdrawals at the constant 1/chi, which cannot " *
            "offset the return r_a*a, so illiquid wealth diverges above a* and the mass " *
            "piles onto the ceiling. Use cost=:kinked, or shrink a_max below a*. See #509."
        elseif !ok_margin
            "quadratic cost: a_max = $(m.a_max) is within " *
            "$(_fmt((one(T)-mgn)*100; digits=1))% of a* = $(_fmt(bound; digits=4)) " *
            "(required a_max ≤ $(mgn)·a* = $(_fmt(mgn * bound; digits=4))). " *
            "Near-boundary grids pile mass on the illiquid ceiling. Shrink a_max or " *
            "raise chi. See #559."
        else
            "quadratic cost: a_max = $(m.a_max) < $(mgn)/(chi*r_a) = " *
            "$(_fmt(mgn * bound; digits=4)); illiquid wealth is bounded with margin $(mgn)."
        end
        base = (ok=ok, bound=bound, a_star=bound, message=msg)
    end

    if max_ceiling_mass !== nothing && solution === nothing
        throw(ArgumentError(
            "ct_two_asset_stationarity: max_ceiling_mass requires solution=<CTTwoAssetSolution> " *
            "— the ceiling mass is a property of the solved stationary distribution"))
    end
    if solution === nothing
        return (ok=base.ok, bound=base.bound, a_star=base.a_star, message=base.message,
                ceiling_mass=nothing)
    end
    cm = ceiling_mass(solution)
    cap = max_ceiling_mass === nothing ? T(0.05) : T(max_ceiling_mass)
    if cm.illiquid > cap
        msg2 = base.message * " Illiquid ceiling mass = $(_fmt(cm.illiquid; digits=4)) " *
               "exceeds threshold $(cap); raise a_max or reparameterize. See #559."
        return (ok=false, bound=base.bound, a_star=base.a_star, message=msg2,
                ceiling_mass=cm)
    end
    return (ok=base.ok, bound=base.bound, a_star=base.a_star, message=base.message,
            ceiling_mass=cm)
end

# =============================================================================
# General equilibrium
# =============================================================================

"""
    CTTwoAssetGE{T<:AbstractFloat}

Stationary general equilibrium of the continuous-time two-asset economy.

The two convergence flags are reported **separately** on purpose: `markets_cleared` is
`true` when both residuals are within `tol`, whereas `converged` additionally requires that
the inner household HJB/KFE block converged.

# Fields
- `r_a::T`: equilibrium illiquid return.
- `r_b::T`: equilibrium liquid return.
- `w::T`: equilibrium wage rate.
- `tau::T`: equilibrium lump-sum fiscal tax.
- `K::T`: aggregate capital stock (illiquid wealth).
- `B::T`: aggregate liquid bond holdings.
- `L::T`: aggregate effective labor supply.
- `Y::T`: aggregate output.
- `solution::CTTwoAssetSolution{T}`: underlying partial-equilibrium household solution.
- `resid_illiquid::T`: illiquid market-clearing residual `A - K`.
- `resid_liquid::T`: liquid market-clearing residual `B - B_supply`.
- `markets_cleared::Bool`: whether both asset market residuals satisfy the tolerance.
- `converged::Bool`: whether markets cleared and the household HJB/KFE converged.
- `iterations::Int`: number of outer GE iterations performed.
"""
struct CTTwoAssetGE{T<:AbstractFloat}
    r_a::T
    r_b::T
    w::T
    tau::T
    K::T
    B::T
    L::T
    Y::T
    solution::CTTwoAssetSolution{T}
    resid_illiquid::T
    resid_liquid::T
    markets_cleared::Bool
    converged::Bool
    iterations::Int
end

# Effective aggregate labor supply: stationary mean of the continuous-time income chain.
function _ct2_labor(m::CTTwoAsset{T}) where {T<:AbstractFloat}
    return dot(m.income.z, _ct_income_stationary(m.income))
end

"""
    ct_two_asset_ge(m::CTTwoAsset; kwargs...) → CTTwoAssetGE

Close the two-asset model in general equilibrium.

A representative Cobb-Douglas firm rents the illiquid asset as capital, so given `K` the
illiquid return and the wage are

```math
r_a = \\alpha Z (K/L)^{\\alpha-1} - \\delta, \\qquad w = (1-\\alpha) Z (K/L)^{\\alpha},
```

and liquid government bonds are in fixed net supply `B_supply`, financed by the lump-sum tax
`τ = r_b · B_supply` so the government budget balances. Equilibrium requires

- **illiquid market**: household illiquid wealth `A` equals the capital stock `K`
- **liquid market**: household liquid wealth `B` equals `B_supply`
- **labor market**: `L` is the stationary mean of the income process (labor is supplied
  inelastically), which the wage equation clears by construction

The solver clears `(K, r_b)` using **2-D damped Broyden** with backtracking line search and
automatic **nested-Brent** fallback (`r_b` inner Brent at fixed `K`, outer Brent on `K`),
warm-starting the household value function across evaluations. This eliminates the
oscillatory fixed-step tâtonnement instability on steep liquid bond demand curves.

# Keyword Arguments
- `K_init`, `rb_init` — starting guesses (defaults: representative-agent capital capped to
  the illiquid grid interior, and `r_b = r_a/2`)
- `max_iter::Int=60`, `tol::Real=1e-4` — outer GE iterations and clearing tolerance
- `relax_K::Real=0.3`, `relax_rb::Real=0.02` — retained for backwards API compatibility
- `hjb_max_iter`, `hjb_tol`, `Delta` — passed to [`ct_two_asset_solve`](@ref)
- `verbose::Bool=false` — emit per-iteration `@info` progress when `true` (and `@debug` otherwise)

# Returns
A [`CTTwoAssetGE`](@ref). Check `converged` and the two residuals before using the result.
"""
function ct_two_asset_ge(m::CTTwoAsset{T};
                         K_init::Union{Nothing,Real}=nothing,
                         rb_init::Union{Nothing,Real}=nothing,
                         max_iter::Int=60, tol::Real=1e-4,
                         relax_K::Real=0.3, relax_rb::Real=0.02,
                         hjb_max_iter::Int=200, hjb_tol::Real=1e-6,
                         Delta::Real=1000.0,
                         verbose::Bool=false) where {T<:AbstractFloat}
    L = _ct2_labor(m)
    α = m.alpha; δ = m.delta; Z = m.Z
    tol_T = T(tol)

    firm_ra(K) = α * Z * (K / L)^(α - one(T)) - δ
    firm_w(K)  = (one(T) - α) * Z * (K / L)^α
    firm_Y(K)  = Z * K^α * L^(one(T) - α)

    K_ra = (α * Z / (m.rho + δ))^(one(T) / (one(T) - α)) * L
    K0 = K_init === nothing ? min(K_ra, T(0.85) * m.a_max) : max(T(K_init), T(1e-4))
    ra0 = firm_ra(K0)
    lo0, hi0 = _ct2_rb_bounds(m.rho, ra0)
    rb0 = clamp(T(something(rb_init, max(ra0 / T(2), T(1e-4)))), lo0, hi0)

    V_warm = Ref{Union{Nothing,Array{T,3}}}(nothing)
    best_pt = Ref{Any}(nothing)
    best_err = Ref{T}(T(Inf))

    function eval_ge(K_val::T, rb_val::T)
        Kc = max(K_val, T(1e-6))
        r_a = firm_ra(Kc)
        w = firm_w(Kc)
        rb_lo, rb_hi = _ct2_rb_bounds(m.rho, r_a)
        r_b = clamp(rb_val, rb_lo, rb_hi)
        tau = r_b * m.B_supply
        mk = _ct2_reprice(m, r_a, r_b, w, tau)
        sol = ct_two_asset_solve(mk; max_iter=hjb_max_iter, tol=hjb_tol, Delta=Delta,
                                 check_stationarity=false, V_init=V_warm[])
        V_warm[] = sol.V
        ra_res = sol.A - Kc
        rb_res = sol.B - m.B_supply
        pt = (K=Kc, r_a=r_a, r_b=r_b, w=w, tau=tau, sol=sol,
              resid_a=ra_res, resid_b=rb_res)
        err = max(abs(ra_res), abs(rb_res))
        if err < best_err[]
            best_err[] = err
            best_pt[] = pt
        end
        return pt
    end

    function log_ge(it::Int, pt)
        msg = "GE iteration $it: r_a=$(round(pt.r_a; sigdigits=5)) r_b=$(round(pt.r_b; sigdigits=5)) " *
              "K=$(round(pt.K; sigdigits=6)) A−K=$(round(pt.resid_a; sigdigits=3)) " *
              "B−B̄=$(round(pt.resid_b; sigdigits=3))"
        if verbose
            @info msg
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug(msg), Logging.Debug)
        else
            @debug msg
        end
    end

    function fd_jacobian(pt)
        dK = max(T(1e-3) * pt.K, T(1e-4))
        K_p = pt.K + dK > T(0.99) * m.a_max ? max(pt.K - dK, T(1e-4)) : pt.K + dK
        pt_K = eval_ge(K_p, pt.r_b)
        step_K = pt_K.K - pt.K

        rb_lo, rb_hi = _ct2_rb_bounds(m.rho, pt.r_a)
        drb = min(T(2e-4), T(0.25) * (rb_hi - rb_lo))
        rb_p = pt.r_b + drb <= rb_hi ? pt.r_b + drb : max(pt.r_b - drb, rb_lo)
        pt_rb = eval_ge(pt.K, rb_p)
        step_rb = pt_rb.r_b - pt.r_b

        J = zeros(T, 2, 2)
        if abs(step_K) > eps(T)
            J[1, 1] = (pt_K.resid_a - pt.resid_a) / step_K
            J[2, 1] = (pt_K.resid_b - pt.resid_b) / step_K
        else
            J[1, 1] = -one(T)
        end
        if abs(step_rb) > eps(T)
            J[1, 2] = (pt_rb.resid_a - pt.resid_a) / step_rb
            J[2, 2] = (pt_rb.resid_b - pt.resid_b) / step_rb
        else
            J[2, 2] = one(T)
        end
        return J
    end

    iters = 0
    cleared = false
    pt = eval_ge(K0, rb0)
    iters = 1
    log_ge(iters, pt)
    if max(abs(pt.resid_a), abs(pt.resid_b)) < tol_T
        cleared = true
    end

    # ── Phase 1: 2-D Damped Broyden with backtracking line search ──
    if !cleared && iters < max_iter
        J = fd_jacobian(pt)
        if best_err[] < tol_T
            cleared = true
            pt = best_pt[]
        end
        stalls = 0
        K_ceil = max(T(1.5) * m.a_max, T(2) * K_ra)
        while !cleared && iters < max_iter && stalls < 2
            F_cur = T[pt.resid_a, pt.resid_b]
            norm_cur = hypot(pt.resid_a, pt.resid_b)
            # Solve J * dx = -F_cur (regularized 2×2 fallback if near-singular)
            detJ = J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]
            dx = if isfinite(detJ) && abs(detJ) > T(1e-14) * max(norm(J)^2, one(T))
                T[-(J[2, 2] * F_cur[1] - J[1, 2] * F_cur[2]) / detJ,
                  -(-J[2, 1] * F_cur[1] + J[1, 1] * F_cur[2]) / detJ]
            else
                reg = T(1e-4) * max(norm(J), one(T))
                -(transpose(J) * J + reg * Matrix{T}(I, 2, 2)) \ (transpose(J) * F_cur)
            end
            if !all(isfinite, dx)
                stalls += 1
                stalls < 2 && (J = fd_jacobian(pt))
                continue
            end

            # Trust-region scaling so neither K nor r_b jumps wildly across bounds.
            max_dK = T(0.5) * max(pt.K, T(0.5))
            max_drb = T(0.05)
            scale = one(T)
            abs(dx[1]) > max_dK && (scale = min(scale, max_dK / abs(dx[1])))
            abs(dx[2]) > max_drb && (scale = min(scale, max_drb / abs(dx[2])))
            dx .*= scale

            accepted = false
            local pt_try
            step_frac = one(T)
            for _ in 1:6
                K_try = clamp(pt.K + step_frac * dx[1], T(1e-4), K_ceil)
                lo_t, hi_t = _ct2_rb_bounds(m.rho, firm_ra(K_try))
                rb_try = clamp(pt.r_b + step_frac * dx[2], lo_t, hi_t)
                pt_try = eval_ge(K_try, rb_try)
                norm_try = hypot(pt_try.resid_a, pt_try.resid_b)
                if max(abs(pt_try.resid_a), abs(pt_try.resid_b)) < tol_T ||
                   norm_try < (one(T) - T(1e-4) * step_frac) * norm_cur
                    accepted = true
                    break
                end
                step_frac *= T(0.5)
            end

            iters += 1
            if accepted
                s1 = pt_try.K - pt.K
                s2 = pt_try.r_b - pt.r_b
                s_sq = s1 * s1 + s2 * s2
                if s_sq > T(1e-22)
                    y1 = pt_try.resid_a - pt.resid_a
                    y2 = pt_try.resid_b - pt.resid_b
                    r1 = y1 - (J[1, 1] * s1 + J[1, 2] * s2)
                    r2 = y2 - (J[2, 1] * s1 + J[2, 2] * s2)
                    inv_s2 = one(T) / s_sq
                    J[1, 1] += r1 * s1 * inv_s2
                    J[1, 2] += r1 * s2 * inv_s2
                    J[2, 1] += r2 * s1 * inv_s2
                    J[2, 2] += r2 * s2 * inv_s2
                end
                pt = pt_try
                stalls = 0
                log_ge(iters, pt)
                if max(abs(pt.resid_a), abs(pt.resid_b)) < tol_T
                    cleared = true
                    break
                end
            else
                log_ge(iters, pt_try)
                stalls += 1
                if stalls < 2 && iters < max_iter
                    J = fd_jacobian(pt)
                    if best_err[] < tol_T
                        cleared = true
                        pt = best_pt[]
                        break
                    end
                end
            end
        end
    end

    # ── Phase 2: Nested Brent fallback (inner Brent on r_b, outer Brent on K) ──
    if !cleared && iters < max_iter
        inner_tol = min(tol_T * T(0.5), T(1e-4))
        rb_last = Ref{T}(best_pt[].r_b)

        function solve_inner_rb(K_val::T)
            r_a = firm_ra(K_val)
            rb_lo, rb_hi = _ct2_rb_bounds(m.rho, r_a)
            rb_g = clamp(rb_last[], rb_lo, rb_hi)
            p_best = eval_ge(K_val, rb_g)
            if abs(p_best.resid_b) <= inner_tol
                rb_last[] = p_best.r_b
                return p_best
            end
            # B(K, r_b) is increasing in r_b: search toward the sign-changing endpoint.
            local a_r::T, b_r::T, fa_r::T, fb_r::T
            bracketed = false
            f_g = p_best.resid_b
            if f_g > zero(T)
                p_lo = eval_ge(K_val, rb_lo)
                abs(p_lo.resid_b) < abs(p_best.resid_b) && (p_best = p_lo)
                if p_lo.resid_b <= zero(T)
                    a_r, b_r, fa_r, fb_r = p_lo.r_b, rb_g, p_lo.resid_b, f_g
                    bracketed = fa_r * fb_r <= zero(T)
                end
            else
                p_hi = eval_ge(K_val, rb_hi)
                abs(p_hi.resid_b) < abs(p_best.resid_b) && (p_best = p_hi)
                if p_hi.resid_b >= zero(T)
                    a_r, b_r, fa_r, fb_r = rb_g, p_hi.r_b, f_g, p_hi.resid_b
                    bracketed = fa_r * fb_r <= zero(T)
                end
            end
            if bracketed && abs(p_best.resid_b) > inner_tol
                p_inner = Ref{Any}(p_best)
                inner_f(rv::T) = begin
                    pr = eval_ge(K_val, rv)
                    if abs(pr.resid_b) < abs(p_inner[].resid_b)
                        p_inner[] = pr
                    end
                    return pr.resid_b
                end
                _brent_root(inner_f, a_r, b_r, fa_r, fb_r;
                            tol=T(1e-10), ftol=inner_tol, max_eval=15)
                p_best = p_inner[]
            end
            rb_last[] = p_best.r_b
            return p_best
        end

        function eval_outer_K(K_val::T)
            pk = solve_inner_rb(K_val)
            iters += 1
            log_ge(iters, pk)
            return pk
        end

        K_lo = max(T(1e-3), min(best_pt[].K, T(0.25) * m.a_max))
        K_hi = min(m.a_max, max(best_pt[].K, T(0.95) * m.a_max))
        p_cur = eval_outer_K(best_pt[].K)
        if max(abs(p_cur.resid_a), abs(p_cur.resid_b)) < tol_T
            cleared = true
        elseif iters < max_iter
            # Bracket A(K, r_b*(K)) - K = 0 (decreasing in K)
            local Ka::T, Kb::T, fKa::T, fKb::T
            has_bracket = false
            if p_cur.resid_a > zero(T)
                Ka, fKa = p_cur.K, p_cur.resid_a
                K_try = min(max(p_cur.K * T(1.5), K_hi), T(1.5) * m.a_max)
                while iters < max_iter
                    p_try = eval_outer_K(K_try)
                    if max(abs(p_try.resid_a), abs(p_try.resid_b)) < tol_T
                        cleared = true; break
                    end
                    if p_try.resid_a <= zero(T)
                        Kb, fKb = p_try.K, p_try.resid_a
                        has_bracket = true
                        break
                    end
                    Ka, fKa = p_try.K, p_try.resid_a
                    K_next = min(K_try * T(1.5), T(2) * m.a_max)
                    K_next <= K_try + T(1e-6) && break
                    K_try = K_next
                end
            else
                Kb, fKb = p_cur.K, p_cur.resid_a
                K_try = max(p_cur.K * T(0.5), K_lo)
                while iters < max_iter
                    p_try = eval_outer_K(K_try)
                    if max(abs(p_try.resid_a), abs(p_try.resid_b)) < tol_T
                        cleared = true; break
                    end
                    if p_try.resid_a >= zero(T)
                        Ka, fKa = p_try.K, p_try.resid_a
                        has_bracket = true
                        break
                    end
                    Kb, fKb = p_try.K, p_try.resid_a
                    K_next = max(K_try * T(0.5), T(1e-3))
                    K_next >= K_try - T(1e-6) && break
                    K_try = K_next
                end
            end

            if !cleared && has_bracket && iters < max_iter
                rem_budget = max(max_iter - iters, 1)
                outer_f(Kv::T) = eval_outer_K(Kv).resid_a
                _brent_root(outer_f, Ka, Kb, fKa, fKb;
                            tol=T(1e-10), ftol=tol_T, max_eval=rem_budget)
                cleared = best_err[] < tol_T
            end
        end
    end

    final_pt = best_pt[]
    cleared = cleared || (max(abs(final_pt.resid_a), abs(final_pt.resid_b)) < tol_T)
    converged = cleared && final_pt.sol.hjb_converged
    if !converged
        @warn "ct_two_asset_ge did not fully converge in $iters iterations: markets cleared = " *
              "$cleared (illiquid residual A−K = $(final_pt.resid_a), liquid residual B−B_supply = " *
              "$(final_pt.resid_b)), household block converged = $(final_pt.sol.hjb_converged)."
    end

    return CTTwoAssetGE{T}(final_pt.r_a, final_pt.r_b, final_pt.w, final_pt.tau,
                           final_pt.K, final_pt.sol.B, L, firm_Y(final_pt.K),
                           final_pt.sol, final_pt.resid_a, final_pt.resid_b,
                           cleared, converged, iters)
end

# =============================================================================
# MIT-shock transition
# =============================================================================

"""
    CTTwoAssetTransition{T<:AbstractFloat}

Deterministic transition of the two-asset economy after an unanticipated aggregate shock.

# Fields
- `t::Vector{T}`: length-`(N+1)` time grid.
- `Z::Vector{T}`: aggregate TFP path along `t`.
- `K::Vector{T}`: aggregate capital path along `t`.
- `r_a::Vector{T}`: illiquid asset return path along `t`.
- `r_b::Vector{T}`: liquid asset return path along `t`.
- `w::Vector{T}`: wage path along `t`.
- `B::Vector{T}`: aggregate liquid bond holdings path along `t`.
- `C::Vector{T}`: aggregate consumption path along `t`.
- `converged::Bool`: whether the joint shooting iteration converged.
- `iterations::Int`: number of shooting iterations performed.
"""
struct CTTwoAssetTransition{T<:AbstractFloat}
    t::Vector{T}
    Z::Vector{T}
    K::Vector{T}
    r_a::Vector{T}
    r_b::Vector{T}
    w::Vector{T}
    B::Vector{T}
    C::Vector{T}
    converged::Bool
    iterations::Int
end

"""
    ct_two_asset_mit(m::CTTwoAsset, ge0::CTTwoAssetGE, Z_path; kwargs...)
        → CTTwoAssetTransition

Perfect-foresight transition after an unanticipated aggregate TFP shock (an "MIT shock").

The economy starts at the stationary equilibrium `ge0` — so the initial cell probability
mass at `t = 0` is `m_0 = vec(ge0.solution.g) .* wvec` — and, given a deterministic TFP
path `Z_path` that returns to `m.Z`, converges back to `ge0`. The algorithm shoots on
**both** aggregate paths `(K_t, r_{b,t})` using safeguarded Anderson acceleration and
hoisted sparse LU symbolic factorizations:

1. Given `{K_t, r_{b,t}, Z_t}`, set `r_{a,t} = αZ_t(K_t/L)^{α−1} − δ`, `w_t = (1−α)Z_t(K_t/L)^α`,
   clamping `r_{b,t} ∈ [−ρ, min(r_{a,t} − 10⁻⁴, ρ − 10⁻⁴)]`.
2. Solve the HJB **backward** from the terminal value `V(·,T) = ge0.solution.V`.
3. Solve the KFE **forward** on the cell mass vector `m_t` from `m_0` under `(I - dt·A_tᵀ)`.
4. Update `(K_t, r_{b,t})` by Anderson acceleration (falling back to damped relaxation on
   non-smooth jumps) until both paths converge.

`K_0` and `B_0` are pinned by the predetermined distribution and cannot move on impact.

# Keyword Arguments
- `dt::Real=0.25` — time step
- `max_iter::Int=200`, `tol::Real=1e-5` — shooting iterations and path tolerance
- `relax_K::Real=0.3`, `relax_rb::Real=0.02` — damping on the two path updates
- `verbose::Bool=false`
"""
function ct_two_asset_mit(m::CTTwoAsset{T}, ge0::CTTwoAssetGE{T}, Z_path::AbstractVector;
                          dt::Real=0.25, max_iter::Int=200, tol::Real=1e-5,
                          relax_K::Real=0.3, relax_rb::Real=0.02,
                          verbose::Bool=false) where {T<:AbstractFloat}
    Np1 = length(Z_path)
    Np1 >= 2 || throw(ArgumentError("ct_two_asset_mit: Z_path needs at least 2 points"))
    N = Np1 - 1
    Z = collect(T, Z_path)
    dt_T = T(dt); inv_dt = one(T) / dt_T
    tol_T = T(tol)
    rel_K = T(relax_K); rel_rb = T(relax_rb)

    Ib = m.Ib; Ia = m.Ia; σ = m.sigma; ρ = m.rho
    n_y = length(m.income.z)
    n_st = n_y * Ib * Ia
    L = ge0.L; α = m.alpha; δ = m.delta
    b = ge0.solution.b; a = ge0.solution.a
    dbg, bdelta = _ct2_deltas(b)
    dag, adelta = _ct2_deltas(a)
    Aswitch = _ct2_aswitch(m)

    firm_ra(Zt, Kt) = α * Zt * (Kt / L)^(α - one(T)) - δ
    firm_w(Zt, Kt)  = (one(T) - α) * Zt * (Kt / L)^α

    K = fill(ge0.K, Np1)
    r_b = fill(ge0.r_b, Np1)
    g0 = vec(ge0.solution.g)
    VT = vec(ge0.solution.V)

    # Asset values and cell area weights per linear index, matching `_idx2`.
    bvec = Vector{T}(undef, n_st)
    avec = Vector{T}(undef, n_st)
    wvec = Vector{T}(undef, n_st)
    @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
        idx = _idx2(i, j, k, Ib, Ia)
        bvec[idx] = b[i]; avec[idx] = a[j]; wvec[idx] = bdelta[i] * adelta[j]
    end
    # Initial cell probability mass m_0 = g_0 .* wvec (Σ m_0 == 1).
    m0 = g0 .* wvec
    s_m0 = sum(m0)
    s_m0 > zero(T) && (m0 ./= s_m0)

    Avec = Vector{SparseMatrixCSC{T,Int}}(undef, Np1)
    cvec = [zeros(T, Ib, Ia, n_y) for _ in 1:Np1]
    ra_path = Vector{T}(undef, Np1)
    w_path = Vector{T}(undef, Np1)
    rb_path = Vector{T}(undef, Np1)
    rhs = Vector{T}(undef, n_st)
    K_new = Vector{T}(undef, Np1)
    B_new = Vector{T}(undef, Np1)

    # Hoist sparse LU symbolic factorizations OUTSIDE the outer shooting loop (#1076).
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])
    F_kfe_ref = Ref{Any}(nothing)
    cp_kfe_ref = Ref{Vector{Int}}(Int[])
    rv_kfe_ref = Ref{Vector{Int}}(Int[])

    function _run_hjb_sweep!(K_cur::Vector{T}, rb_cur::Vector{T})
        @inbounds for n in 1:Np1
            ra_n = firm_ra(Z[n], K_cur[n])
            ra_path[n] = ra_n
            w_path[n] = firm_w(Z[n], K_cur[n])
            rb_lo, rb_hi = _ct2_rb_bounds(ρ, ra_n)
            rb_path[n] = clamp(rb_cur[n], rb_lo, rb_hi)
        end
        # Terminal slice at (ra_path[Np1], rb_path[Np1], w_path[Np1]) with VT
        mk_end = _ct2_reprice(m, ra_path[Np1], rb_path[Np1], w_path[Np1], rb_path[Np1] * m.B_supply)
        c_end, _, _, _, A_end = _ct2_policy_and_generator(mk_end, reshape(VT, Ib, Ia, n_y),
                                                          b, a, dbg, dag, Aswitch)
        Avec[Np1] = A_end
        cvec[Np1] = c_end

        V = copy(VT)
        for n in N:-1:1
            mk = _ct2_reprice(m, ra_path[n], rb_path[n], w_path[n], rb_path[n] * m.B_supply)
            Varr = reshape(V, Ib, Ia, n_y)
            c, _, _, _, A = _ct2_policy_and_generator(mk, Varr, b, a, dbg, dag, Aswitch)
            Avec[n] = A
            cvec[n] = c
            @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
                idx = _idx2(i, j, k, Ib, Ia)
                rhs[idx] = _ct_u(c[i, j, k], σ) + V[idx] * inv_dt
            end
            B_hjb = (inv_dt + ρ) * LinearAlgebra.I - A
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B_hjb)
            V = F_hjb \ rhs
        end
    end

    aa_m = 5
    aa_hist = Vector{Vector{T}}()
    aa_res = Vector{Vector{T}}()
    scale_rb = max(one(T), rel_K / max(rel_rb, T(1e-3)))
    prev_err = T(Inf)
    converged = false
    iters = 0
    updated_after_sweep = true

    for outer_it in 1:max_iter
        iters = outer_it
        _run_hjb_sweep!(K, r_b)

        # ── Forward KFE on cell probability mass m_t (Σ m_t == 1) ──
        mcur = copy(m0)
        K_new[1] = dot(avec, mcur)
        B_new[1] = dot(bvec, mcur)
        for n in 1:N
            Bk = LinearAlgebra.I - dt_T * copy(transpose(Avec[n]))
            F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, Bk)
            mnext = F_kfe \ mcur
            s_m = zero(T)
            @inbounds for idx in 1:n_st
                v_i = max(mnext[idx], zero(T))
                mnext[idx] = v_i
                s_m += v_i
            end
            s_m > zero(T) && (mnext ./= s_m)
            mcur = mnext
            K_new[n + 1] = dot(avec, mcur)
            B_new[n + 1] = dot(bvec, mcur)
        end

        diff_K = zero(T); diff_B = zero(T)
        @inbounds for n in 2:Np1
            dK = abs(K_new[n] - K[n])
            dB = abs(B_new[n] - m.B_supply)
            dK > diff_K && (diff_K = dK)
            dB > diff_B && (diff_B = dB)
        end
        if verbose
            @info "MIT iteration $outer_it: ‖ΔK‖∞ = $(round(diff_K; sigdigits=3)), " *
                  "‖B − B̄‖∞ = $(round(diff_B; sigdigits=3))"
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug("MIT iteration $outer_it: ‖ΔK‖∞ = $(round(diff_K; sigdigits=3)), " *
                  "‖B − B̄‖∞ = $(round(diff_B; sigdigits=3))"), Logging.Debug)
        else
            @debug "MIT iteration $outer_it: ‖ΔK‖∞ = $(round(diff_K; sigdigits=3)), " *
                   "‖B − B̄‖∞ = $(round(diff_B; sigdigits=3))"
        end

        if diff_K < tol_T && diff_B < tol_T
            converged = true
            updated_after_sweep = false
            break
        end

        # Safeguarded Anderson acceleration on joint path [K[2:Np1]; scale_rb * r_b[2:Np1]].
        cur_err = max(diff_K, diff_B)
        if cur_err > T(2) * prev_err && !isempty(aa_hist)
            empty!(aa_hist); empty!(aa_res)
        end
        prev_err = cur_err

        x_cur = Vector{T}(undef, 2 * N)
        r_cur = Vector{T}(undef, 2 * N)
        @inbounds for n in 1:N
            x_cur[n] = K[n + 1]
            x_cur[N + n] = scale_rb * r_b[n + 1]
            r_cur[n] = rel_K * (K_new[n + 1] - K[n + 1])
            r_cur[N + n] = scale_rb * rel_rb * (m.B_supply - B_new[n + 1])
        end
        push!(aa_hist, x_cur)
        push!(aa_res, r_cur)
        if length(aa_hist) > aa_m + 1
            popfirst!(aa_hist); popfirst!(aa_res)
        end

        x_cand = _anderson_accelerate(aa_hist, aa_res, aa_m)
        k_floor = max(T(1e-6), T(0.1) * ge0.K)
        k_ceil = max(T(5) * ge0.K, T(2) * m.a_max)
        use_aa = all(isfinite, x_cand)
        if use_aa
            @inbounds for n in 1:N
                kn = x_cand[n]
                rbn = x_cand[N + n] / scale_rb
                if !(k_floor < kn < k_ceil) || abs(kn - K[n + 1]) > T(10) * max(diff_K, T(1e-6)) ||
                   abs(rbn - r_b[n + 1]) > max(T(0.1), T(10) * rel_rb * max(diff_B, T(1e-6)))
                    use_aa = false
                    break
                end
            end
        end

        if use_aa
            @inbounds for n in 2:Np1
                K[n] = x_cand[n - 1]
                r_b[n] = x_cand[N + n - 1] / scale_rb
            end
        else
            empty!(aa_hist); empty!(aa_res)
            @inbounds for n in 2:Np1
                K[n] = max(k_floor, K[n] + rel_K * (K_new[n] - K[n]))
                r_b[n] += rel_rb * (m.B_supply - B_new[n])
            end
        end
        updated_after_sweep = true
    end

    # Ensure Avec, cvec, ra_path, rb_path, w_path match the final (K, r_b) consistently.
    if updated_after_sweep
        _run_hjb_sweep!(K, r_b)
    end

    # Final KFE pass on cell probability mass m_t using consistent final Avec / cvec.
    Cpath = zeros(T, Np1); Bpath = zeros(T, Np1)
    mcur = copy(m0)
    for n in 1:Np1
        Bpath[n] = dot(bvec, mcur)
        Cpath[n] = dot(vec(cvec[n]), mcur)
        if n <= N
            Bk = LinearAlgebra.I - dt_T * copy(transpose(Avec[n]))
            F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, Bk)
            mnext = F_kfe \ mcur
            s_m = zero(T)
            @inbounds for idx in 1:n_st
                v_i = max(mnext[idx], zero(T))
                mnext[idx] = v_i
                s_m += v_i
            end
            s_m > zero(T) && (mnext ./= s_m)
            mcur = mnext
        end
    end

    if !converged
        @warn "ct_two_asset_mit did not converge in $iters shooting iterations."
    end

    tgrid = collect(T, range(zero(T); step=dt_T, length=Np1))
    return CTTwoAssetTransition{T}(tgrid, Z, copy(K), ra_path, rb_path, w_path,
                                   Bpath, Cpath, converged, iters)
end

# =============================================================================
# Display — GE and transition
# =============================================================================

function Base.show(io::IO, ge::CTTwoAssetGE{T}) where {T}
    print(io, "CTTwoAssetGE{$T}: r_a=$(_fmt(ge.r_a; digits=4)), r_b=$(_fmt(ge.r_b; digits=4)), ",
              "K=$(_fmt(ge.K; digits=4)), B=$(_fmt(ge.B; digits=4)), converged=$(ge.converged)")
end

function Base.show(io::IO, tr::CTTwoAssetTransition{T}) where {T}
    print(io, "CTTwoAssetTransition{$T}: ", length(tr.t), " periods, ",
              "converged=$(tr.converged), iterations=$(tr.iterations)")
end

"""
    report(ge::CTTwoAssetGE)

Print the equilibrium prices, aggregates, market-clearing residuals and hand-to-mouth shares.
"""
function report(io::IO, ge::CTTwoAssetGE{T}) where {T}
    htm = hand_to_mouth(ge.solution)
    cm = ceiling_mass(ge.solution)
    _show_spec_table(io, "Continuous-Time Two-Asset HANK — Stationary General Equilibrium",
        ["Illiquid return r_a" => _fmt(ge.r_a; digits=6),
         "Liquid return r_b" => _fmt(ge.r_b; digits=6),
         "Wage w" => _fmt(ge.w; digits=6),
         "Lump-sum tax tau" => _fmt(ge.tau; digits=6),
         "Capital K" => _fmt(ge.K; digits=6),
         "Liquid bonds B" => _fmt(ge.B; digits=6),
         "Output Y" => _fmt(ge.Y; digits=6),
         "Illiquid residual A-K" => _fmt_diag(ge.resid_illiquid),
         "Liquid residual B-Bbar" => _fmt_diag(ge.resid_liquid),
         "Markets cleared" => _yesno(ge.markets_cleared),
         "Poor hand-to-mouth" => _fmt(htm.poor; digits=4),
         "Wealthy hand-to-mouth" => _fmt(htm.wealthy; digits=4),
         "Mass on illiquid ceiling" => _fmt(cm.illiquid; digits=4),
         "Converged" => _yesno(ge.converged),
         "Iterations" => string(ge.iterations)])
    return nothing
end
report(ge::CTTwoAssetGE) = report(stdout, ge)

solve(m::CTAiyagari; kwargs...) = ct_steady_state(m; kwargs...)
solve(m::CTTwoAsset; kwargs...) = ct_two_asset_ge(m; kwargs...)
compute_steady_state(m::CTAiyagari; kwargs...) = ct_steady_state(m; kwargs...)
compute_steady_state(m::CTTwoAsset; kwargs...) = ct_two_asset_ge(m; kwargs...)

function MitBlock(::CTTwoAsset, ::CTTwoAssetGE; kwargs...)
    throw(ArgumentError(
        "MitBlock: two-asset continuous-time models are not supported for MitBlock linearization"))
end

HetBlock(m::CTTwoAsset, ss::CTTwoAssetGE; kwargs...) = MitBlock(m, ss; kwargs...)
