# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Heterogeneous financial intermediaries — Jamilov–Monacelli Bewley Banks.

A bank with net worth `n` and idiosyncratic return draw `ξ` chooses lending `l`
and deposits `b` subject to the balance-sheet identity `l = n + b` and the
Gertler–Karadi incentive constraint `λ l ≤ V`. Convex operating costs
`ζ₁ l^{ζ₂}` (`ζ₂ > 1`) break the scale invariance of the representative
Gertler–Karadi (2011) bank, so the net-worth distribution is a state.

The first fixture is partial-equilibrium franchise-value VFI given `(R, rᵏ)`,
one permanent type `κ`, Young (2010) stationary credit-market clearing, and a
MIT TFP impulse of aggregate lending `L` (or output `Y`). Gertler–Karadi 2011
is the nested representative special case `ζ₁ = 0` with degenerate `ξ`, not a
separate type. Deposit market power, countercyclical `ξ`, too-big-to-fail, and
HANK + banks + firms in one `solve` are out of scope.

# References
- Jamilov, R., & Monacelli, T. (2026). Bewley Banks. *Review of Economic
  Studies*, 93(3), 1889–1925. https://doi.org/10.1093/restud/rdaf062
- Gertler, M., & Karadi, P. (2011). A model of unconventional monetary policy.
  *Journal of Monetary Economics*, 58(1), 17–34.
- Gertler, M., & Kiyotaki, N. (2010). Financial intermediation and credit
  policy in business cycle analysis. In *Handbook of Monetary Economics*
  (Vol. 3, pp. 547–599).
- Young, E. R. (2010). Solving the incomplete markets model with aggregate
  uncertainty using the Krusell–Smith algorithm and non-stochastic simulations.
  *Journal of Economic Dynamics and Control*, 34(1), 36–41.
"""

# =============================================================================
# IntermediarySystem — own payload (not HouseholdSystem / IndividualProblem)
# =============================================================================

"""
    IntermediarySystem{T}

Bewley-bank population (Jamilov–Monacelli, *REStud* 93(3), 2026).
The `_CompiledSpec.agents` NamedTuple key is the population name (`:banks`,
`:dealers`, …); this type is the problem kind.

State is `(n, ξ)` on an [`HAGrid`](@ref) (net worth) plus a Rouwenhorst
[`IncomeProcess`](@ref) for transitory return risk. Banks maximize franchise
value by VFI, not household `u(c)`.

# Fields
- `grid` — net-worth grid (`labels = [:assets]`)
- `xi` — idiosyncratic return Markov chain (levels, not logs)
- `kappa` — one permanent return type `κ`
- `beta`, `sigma` — discount factor and survival rate
- `lambda` — divertable fraction in the GK incentive constraint `λ l ≤ V`
- `zeta1`, `zeta2` — operating-cost scale and exponent (`ζ₂ > 1`)
- `R`, `rk` — PE deposit rate (gross) and net return on claims
- `Z`, `alpha` — TFP and capital share for credit-market closing
- `n_enter` — start-up net worth of replacement banks
- `het_params::Dict{Symbol,T}` — dictionary of bank heterogeneity and structural parameters
- `aggregation::Vector{Pair{Symbol,Function}}` — `(output_name => aggregator_fn)` pairs for aggregate lending and net worth
- `model` — `:bewley_banks` (Gertler–Karadi is the `zeta1 = 0` nest)
- `distribution` — `:young`
"""
struct IntermediarySystem{T<:AbstractFloat}
    grid::HAGrid{T}
    xi::IncomeProcess{T}
    kappa::T
    beta::T
    sigma::T
    lambda::T
    zeta1::T
    zeta2::T
    R::T
    rk::T
    Z::T
    alpha::T
    n_enter::T
    het_params::Dict{Symbol,T}
    aggregation::Vector{Pair{Symbol,Function}}
    model::Symbol
    distribution::Symbol
end

grid(s::IntermediarySystem) = s.grid
idiosyncratic(s::IntermediarySystem) = s.xi
aggregation(s::IntermediarySystem) = s.aggregation
distribution(s::IntermediarySystem) = s.distribution
het_params(s::IntermediarySystem) = s.het_params
ssj_inputs(::IntermediarySystem) = [:R, :rk]
ssj_outputs(s::IntermediarySystem) = first.(s.aggregation)

_intermediary_agg_mass(x, d) = sum(x .* d)

"""
    _xi_process(rho, sigma, n; mu=1) → IncomeProcess

Rouwenhorst chain for transitory bank return risk. States are **levels**
`μ · exp(y)` of an AR(1) in logs, renormalized so `E[ξ] = μ` exactly on
the discrete chain. A single state is the degenerate chain `ξ = μ`
(Gertler–Karadi nest, `ξ` off).
"""
function _xi_process(rho::Real, sigma::Real, n::Int; mu::Real=1.0)
    T = Float64
    mu_T = T(mu)
    mu_T > zero(T) || throw(ArgumentError("IntermediarySystem: xi mean must be positive"))
    n >= 1 || throw(ArgumentError("IntermediarySystem: n_xi must be ≥ 1"))
    if n == 1
        return IncomeProcess{T}(ones(T, 1, 1), T[mu_T], T[one(T)], :xi)
    end
    sigma_T = T(sigma)
    sigma_T > zero(T) || throw(ArgumentError(
        "IntermediarySystem: sigma_xi must be positive when n_xi > 1 (got $sigma)"))
    proc = rouwenhorst(T(rho), sigma_T, n)
    levels = mu_T .* exp.(proc.states)
    m = dot(proc.stationary_dist, levels)
    levels .*= mu_T / m
    return IncomeProcess{T}(proc.transition, levels, proc.stationary_dist, :xi)
end

"""
    IntermediarySystem(; kwargs...) → IntermediarySystem{Float64}

Keyword constructor for a Bewley-bank population.

# Keyword Arguments
- `n_min::Real=0.05`, `n_max::Real=8.0`, `n_n::Int=25`: net-worth grid endpoints and node count.
- `n_xi::Int=3`, `rho_xi::Real=0.553`, `sigma_xi::Real=0.085`: Rouwenhorst discretization of idiosyncratic return risk ``\\xi``.
- `xi_mean::Real=1.0`: target unconditional mean of the ``\\xi`` Markov chain in levels.
- `kappa::Real=1.0`: permanent bank return type ``\\kappa``.
- `beta::Real=0.99`, `sigma::Real=0.95`, `lambda::Real=0.20`: discount factor, survival probability, and divertable asset fraction.
- `zeta1::Real=0.02`, `zeta2::Real=2.0`: convex operating-cost scale and exponent (`zeta2 > 1`).
- `R::Real=1.01`, `rk::Real=0.05`: partial-equilibrium gross deposit rate and net claim return.
- `Z::Real=0.25`, `alpha::Real=0.33`: TFP and capital share for `Kᵈ(rᵏ) = (α Z / rᵏ)^{1/(1-α)}`.
- `n_enter::Union{Nothing,Real}=nothing`: replacement-bank start-up net worth (defaults to `n_min`).
- `grid_type::Symbol=:geometric`: grid spacing passed to [`HAGrid`](@ref).
- `model::Symbol=:bewley_banks`: model identifier.
- `distribution::Symbol=:young`: cross-sectional distribution method (`:young`).
- `aggregation::Union{Nothing,Vector{Pair{Symbol,Function}}}=nothing`: optional custom `(symbol => aggregator)` list (defaults to `:L` and `:N`).
- `het_params::Union{Nothing,Dict{Symbol,Float64}}=nothing`: optional bank parameter dictionary (auto-populated from structural keywords when `nothing`).
"""
function IntermediarySystem(;
        n_min::Real=0.05,
        n_max::Real=8.0,
        n_n::Int=25,
        n_xi::Int=3,
        rho_xi::Real=0.553,
        sigma_xi::Real=0.085,
        xi_mean::Real=1.0,
        kappa::Real=1.0,
        beta::Real=0.99,
        sigma::Real=0.95,
        lambda::Real=0.20,
        zeta1::Real=0.02,
        zeta2::Real=2.0,
        R::Real=1.01,
        rk::Real=0.05,
        Z::Real=0.25,
        alpha::Real=0.33,
        n_enter::Union{Nothing,Real}=nothing,
        grid_type::Symbol=:geometric,
        model::Symbol=:bewley_banks,
        distribution::Symbol=:young,
        aggregation::Union{Nothing,Vector{Pair{Symbol,Function}}}=nothing,
        het_params::Union{Nothing,Dict{Symbol,Float64}}=nothing)
    T = Float64
    zero(T) < T(beta) < one(T) || throw(ArgumentError(
        "IntermediarySystem: beta must lie in (0, 1), got $beta"))
    zero(T) < T(sigma) <= one(T) || throw(ArgumentError(
        "IntermediarySystem: sigma (survival) must lie in (0, 1], got $sigma"))
    T(lambda) > zero(T) || throw(ArgumentError(
        "IntermediarySystem: lambda must be positive, got $lambda"))
    T(zeta1) >= zero(T) || throw(ArgumentError(
        "IntermediarySystem: zeta1 must be non-negative, got $zeta1"))
    T(zeta2) > one(T) || throw(ArgumentError(
        "IntermediarySystem: zeta2 must exceed 1 (convex cost), got $zeta2"))
    T(kappa) > zero(T) || throw(ArgumentError(
        "IntermediarySystem: kappa must be positive, got $kappa"))
    T(R) > zero(T) || throw(ArgumentError(
        "IntermediarySystem: R must be positive, got $R"))
    T(Z) > zero(T) || throw(ArgumentError(
        "IntermediarySystem: Z must be positive, got $Z"))
    zero(T) < T(alpha) < one(T) || throw(ArgumentError(
        "IntermediarySystem: alpha must lie in (0, 1), got $alpha"))
    distribution === :young || throw(ArgumentError(
        "IntermediarySystem: distribution must be :young, got :$distribution"))
    T(n_min) > zero(T) || throw(ArgumentError(
        "IntermediarySystem: n_min must be positive (no negative equity)"))
    T(n_max) > T(n_min) || throw(ArgumentError(
        "IntermediarySystem: n_max must exceed n_min"))

    xi = _xi_process(rho_xi, sigma_xi, n_xi; mu=xi_mean)
    g = HAGrid(; assets=(T(n_min), T(n_max), n_n), income_states=n_xi,
               grid_type=grid_type)
    n0 = n_enter === nothing ? T(n_min) : T(n_enter)
    n0 >= T(n_min) || throw(ArgumentError(
        "IntermediarySystem: n_enter must be ≥ n_min"))

    hp = het_params === nothing ? Dict{Symbol,T}(
        :kappa => T(kappa), :lambda => T(lambda),
        :zeta1 => T(zeta1), :zeta2 => T(zeta2),
        :sigma => T(sigma), :beta => T(beta)) : het_params
    agg = aggregation === nothing ? Pair{Symbol,Function}[
        :L => _intermediary_agg_mass,
        :N => _intermediary_agg_mass,
    ] : aggregation

    return IntermediarySystem{T}(
        g, xi, T(kappa), T(beta), T(sigma), T(lambda), T(zeta1), T(zeta2),
        T(R), T(rk), T(Z), T(alpha), n0, hp, agg, model, distribution)
end

# =============================================================================
# Direct Domain Dispatch
# =============================================================================

solve(sys::IntermediarySystem; kwargs...) = intermediary_steady_state(sys; kwargs...)
compute_steady_state(sys::IntermediarySystem; kwargs...) = intermediary_steady_state(sys; kwargs...)

"""
    irf(sys::IntermediarySystem, horizon::Int; ss=nothing, kwargs...) -> ImpulseResponse

Compute MIT impulse responses of `(L, Y, Z)` for a Bewley-bank [`IntermediarySystem`](@ref),
solving for the stationary equilibrium first when `ss` is not provided.

# Arguments
- `sys::IntermediarySystem`: Bewley-bank population specification.
- `horizon::Int`: impulse-response horizon (`horizon >= 2`).

# Keyword Arguments
- `ss::Union{Nothing,IntermediarySteadyState}=nothing`: precomputed stationary equilibrium (computed via [`intermediary_steady_state`](@ref) when `nothing`).
- `kwargs...`: forwarded to `irf(::IntermediarySteadyState, horizon; kwargs...)`.

# Returns
- `ImpulseResponse`: deviations of `(L, Y, Z)` from steady state.
"""
function irf(sys::IntermediarySystem, horizon::Int; ss=nothing, kwargs...)
    ss_use = ss === nothing ? intermediary_steady_state(sys) : ss
    return irf(ss_use, horizon; kwargs...)
end

fevd(sys::IntermediarySystem, horizon::Int; kwargs...) = _fevd_from_irf(irf(sys, horizon; kwargs...))

# =============================================================================
# Franchise-value algebra
# =============================================================================

"""Net-worth law of motion `n' = Rᵀ l − R b − ζ₁ l^{ζ₂}` with `b = l − n`."""
@inline function _bank_nprime(n::T, l::T, xi_next::T, kappa::T, rk::T, R::T,
                              zeta1::T, zeta2::T) where {T<:AbstractFloat}
    RT = one(T) + kappa * xi_next * rk
    return RT * l - R * (l - n) - zeta1 * (l <= zero(T) ? zero(T) : l^zeta2)
end

"""Expected franchise payoff of lending `l` at `(n, ξ_j)` given `V`."""
function _bank_payoff(l::T, n::T, j::Int, V::AbstractMatrix{T},
                      n_grid::AbstractVector{T}, xi::IncomeProcess{T},
                      kappa::T, rk::T, R::T, zeta1::T, zeta2::T,
                      beta::T, sigma::T) where {T<:AbstractFloat}
    l < zero(T) && return T(-Inf)
    acc = zero(T)
    Pi = xi.transition
    n_e = length(xi.states)
    n_lo = n_grid[1]
    @inbounds for jp in 1:n_e
        p = Pi[j, jp]
        p < T(1e-20) && continue
        np = _bank_nprime(n, l, xi.states[jp], kappa, rk, R, zeta1, zeta2)
        if np <= zero(T)
            # limited liability: franchise is wiped out
            continue
        end
        np_c = clamp(np, n_lo, n_grid[end])
        Vp = _linear_interp(n_grid, view(V, :, jp), np_c)
        acc += p * ((one(T) - sigma) * np + sigma * Vp)
    end
    return beta * acc
end

"""
    _best_lending(n, j, l_hi, V, n_grid, xi, …; n_try=16) → (l*, v*)

Best lending on `[0, l_hi]` by a uniform `n_try`-point scan plus
golden-section refine of the two highest local-max brackets.

The franchise payoff is **not concave** in `l`. Limited liability zeros
the continuation when `n' ≤ 0`, so each `ξ'` default threshold is a kink
and a single-bracket refine can land on a local optimum. Raise `n_try`
to densify the scan; callers expose the same keyword.
"""
function _best_lending(n::T, j::Int, l_hi::T, V::AbstractMatrix{T},
                       n_grid::AbstractVector{T}, xi::IncomeProcess{T},
                       kappa::T, rk::T, R::T, zeta1::T, zeta2::T,
                       beta::T, sigma::T; n_try::Int=16) where {T<:AbstractFloat}
    n_try >= 1 || throw(ArgumentError("_best_lending: n_try must be ≥ 1"))
    l_hi = max(l_hi, zero(T))
    pay = l -> _bank_payoff(l, n, j, V, n_grid, xi, kappa, rk, R,
                            zeta1, zeta2, beta, sigma)
    best_l = zero(T)
    best_v = pay(zero(T))
    l_hi <= zero(T) && return best_l, best_v

    # Two highest local-max scan indices (k = 0 is l = 0). The payoff can
    # have several peaks; refining only the raw argmax misses a better kink.
    v0 = best_v
    k1 = -1
    k2 = -1
    v1 = typemin(T)
    v2 = typemin(T)
    v_im2 = v0
    v_im1 = v0
    @inbounds for k in 1:n_try
        v = pay(l_hi * T(k) / T(n_try))
        if v > best_v
            best_v = v
            best_l = l_hi * T(k) / T(n_try)
        end
        if v_im1 >= v_im2 && v_im1 >= v
            km = k - 1
            if v_im1 > v1
                k2 = k1; v2 = v1
                k1 = km; v1 = v_im1
            elseif v_im1 > v2
                k2 = km; v2 = v_im1
            end
        end
        v_im2 = v_im1
        v_im1 = v
    end
    if v_im1 >= v_im2
        if v_im1 > v1
            k2 = k1; v2 = v1
            k1 = n_try; v1 = v_im1
        elseif v_im1 > v2
            k2 = n_try; v2 = v_im1
        end
    end
    if k1 < 0
        k1 = best_l == zero(T) ? 0 : n_try
    end

    step = l_hi / T(n_try)
    for k in (k1, k2)
        k < 0 && continue
        lmid = l_hi * T(k) / T(n_try)
        lo = max(zero(T), lmid - step)
        hi = min(l_hi, lmid + step)
        if hi > lo + T(1e-14)
            l_r, v_r = _golden_argmax(pay, lo, hi)
            if isfinite(v_r) && v_r >= best_v
                best_v = v_r
                best_l = l_r
            end
        end
    end
    return best_l, best_v
end

# =============================================================================
# PE franchise-value VFI
# =============================================================================

"""
    IntermediaryPE{T<:AbstractFloat}

Partial-equilibrium franchise value and bank lending/deposit policies for an
[`IntermediarySystem`](@ref) at fixed prices `(R, rk)`.

# Fields
- `V::Matrix{T}`: `n_n × n_xi` bank franchise value function over net worth and return shock.
- `l_policy::Matrix{T}`: `n_n × n_xi` optimal lending policy ``l(n, \\xi)``.
- `b_policy::Matrix{T}`: `n_n × n_xi` implied deposit/borrowing policy ``b(n, \\xi) = l(n, \\xi) - n``.
- `prices::Dict{Symbol,T}`: fixed prices (`:R` and `:rk`) used for the PE solve.
- `converged::Bool`: `true` if franchise-value VFI converged within `tol`.
- `iterations::Int`: number of Bellman iterations performed.

# See Also
[`intermediary_pe`](@ref), [`IntermediarySystem`](@ref), [`IntermediarySteadyState`](@ref)
"""
struct IntermediaryPE{T<:AbstractFloat}
    V::Matrix{T}
    l_policy::Matrix{T}
    b_policy::Matrix{T}
    prices::Dict{Symbol,T}
    converged::Bool
    iterations::Int
end

"""
    intermediary_pe(sys; R=sys.R, rk=sys.rk, max_iter=250, tol=1e-6,
                    howard_steps=8, init_value=nothing, n_try=16,
                    l_cap_mult=20) → IntermediaryPE

Solve `V(n, ξ)` by franchise-value VFI (Howard-accelerated) at given prices.
The incentive constraint is `l ≤ V/λ` using the previous iterate of `V`.
Does **not** use household EGM / [`IndividualProblem`](@ref).

# Keyword Arguments
- `R::Real=sys.R`: gross deposit rate held fixed in partial equilibrium.
- `rk::Real=sys.rk`: net return on corporate claims held fixed in partial equilibrium.
- `max_iter::Int=250`: maximum Bellman VFI iterations.
- `tol::Real=1e-6`: sup-norm convergence tolerance on `V`.
- `howard_steps::Int=8`: Howard policy-improvement steps per outer VFI iteration.
- `init_value::Union{Nothing,AbstractMatrix{T}}=nothing`: optional warm-start `n_n × n_xi` matrix for `V`.
- `n_try::Int=16`: coarse-scan density on `[0, l_hi]` before golden-section refinement.
  The franchise payoff is not concave in `l` (limited-liability kink at each `ξ'` default
  threshold), so raise `n_try` to densify the global search.
- `l_cap_mult::Real=20`: lending search upper bound `l_cap_mult * n_max`, intersected with the incentive-constraint cap `V / λ`.
"""
function intermediary_pe(sys::IntermediarySystem{T};
                         R::Real=sys.R,
                         rk::Real=sys.rk,
                         max_iter::Int=250,
                         tol::Real=T(1e-6),
                         howard_steps::Int=8,
                         init_value::Union{Nothing,AbstractMatrix{T}}=nothing,
                         n_try::Int=16,
                         l_cap_mult::Real=20) where {T<:AbstractFloat}
    n_grid = sys.grid.grids[1]
    n_n = length(n_grid)
    n_e = length(sys.xi.states)
    R_T = T(R)
    rk_T = T(rk)
    R_T > zero(T) || throw(ArgumentError("intermediary_pe: R must be positive"))
    n_try >= 1 || throw(ArgumentError("intermediary_pe: n_try must be ≥ 1"))
    T(l_cap_mult) > zero(T) || throw(ArgumentError(
        "intermediary_pe: l_cap_mult must be positive, got $l_cap_mult"))
    kappa, zeta1, zeta2 = sys.kappa, sys.zeta1, sys.zeta2
    beta, sigma, λ = sys.beta, sys.sigma, sys.lambda

    V = zeros(T, n_n, n_e)
    if init_value !== nothing && size(init_value) == (n_n, n_e)
        copyto!(V, init_value)
    else
        # scale-free GK guess V ≈ ν n; ν = 0.4 gives room under λ l ≤ V
        @inbounds for j in 1:n_e, i in 1:n_n
            V[i, j] = T(0.4) * n_grid[i]
        end
    end

    l_pol = zeros(T, n_n, n_e)
    V_new = similar(V)
    converged = false
    final_iter = 0
    max_diff = T(Inf)
    l_cap = T(l_cap_mult) * n_grid[end]

    for iter in 1:max_iter
        final_iter = iter
        @inbounds for j in 1:n_e, i in 1:n_n
            n = n_grid[i]
            l_ic = V[i, j] / λ
            l_hi = min(max(l_ic, zero(T)), l_cap)
            l_star, v_star = _best_lending(n, j, l_hi, V, n_grid, sys.xi,
                                           kappa, rk_T, R_T, zeta1, zeta2,
                                           beta, sigma; n_try=n_try)
            if !isfinite(v_star)
                l_star = zero(T)
                v_star = _bank_payoff(zero(T), n, j, V, n_grid, sys.xi,
                                      kappa, rk_T, R_T, zeta1, zeta2, beta, sigma)
            end
            # enforce IC on the reported policy
            l_star = min(l_star, l_hi)
            l_pol[i, j] = l_star
            V_new[i, j] = _bank_payoff(l_star, n, j, V, n_grid, sys.xi,
                                       kappa, rk_T, R_T, zeta1, zeta2, beta, sigma)
        end

        for _h in 1:howard_steps
            @inbounds for j in 1:n_e, i in 1:n_n
                V_new[i, j] = _bank_payoff(l_pol[i, j], n_grid[i], j, V_new,
                                           n_grid, sys.xi, kappa, rk_T, R_T,
                                           zeta1, zeta2, beta, sigma)
            end
        end

        max_diff = zero(T)
        @inbounds for j in 1:n_e, i in 1:n_n
            δ = abs(V_new[i, j] - V[i, j])
            if !isfinite(δ)
                max_diff = T(Inf)
                break
            elseif δ > max_diff
                max_diff = δ
            end
        end
        copyto!(V, V_new)
        if isfinite(max_diff) && max_diff < T(tol)
            converged = true
            break
        end
    end
    if !converged && max_iter > 1
        @warn "intermediary VFI did not converge after $max_iter iterations (||ΔV||_∞ = $max_diff, tol = $tol)"
    end

    b_pol = l_pol .- n_grid
    return IntermediaryPE{T}(V, l_pol, b_pol,
                             Dict{Symbol,T}(:R => R_T, :rk => rk_T),
                             converged, final_iter)
end

# =============================================================================
# Young histogram of (n, ξ) with ξ-dependent n' and GK exit/entry
# =============================================================================

"""
    _intermediary_transition(l_pol, sys, R, rk) → SparseMatrixCSC

Young (2010) lottery on `n'(n, ξ, ξ')`, times the `ξ` chain, times survival
`σ`. Mass `1 − σ` is replaced by new banks at `n_enter` with `ξ ~ π*`.
"""
function _intermediary_transition(l_pol::AbstractMatrix{T},
                                  sys::IntermediarySystem{T},
                                  R::T, rk::T) where {T<:AbstractFloat}
    n_grid = sys.grid.grids[1]
    n_n = length(n_grid)
    n_e = length(sys.xi.states)
    N = n_n * n_e
    Pi = sys.xi.transition
    pi_stat = sys.xi.stationary_dist
    sigma = sys.sigma
    kappa, zeta1, zeta2 = sys.kappa, sys.zeta1, sys.zeta2
    n_enter = clamp(sys.n_enter, n_grid[1], n_grid[end])

    max_nnz = 2 * n_e * N + 2 * n_e * N
    rows = Vector{Int}(undef, max_nnz)
    cols = Vector{Int}(undef, max_nnz)
    vals = Vector{T}(undef, max_nnz)
    count = 0
    @inline function _push!(r, c, v)
        if v > T(1e-20)
            count += 1
            rows[count] = r
            cols[count] = c
            vals[count] = v
        end
    end

    ke, we_lo, we_hi = _young_bracket(n_grid, n_enter)
    @inbounds for j in 1:n_e, i in 1:n_n
        col = (j - 1) * n_n + i
        n = n_grid[i]
        l = l_pol[i, j]
        default_mass = zero(T)
        for jp in 1:n_e
            p = Pi[j, jp]
            p < T(1e-20) && continue
            np = _bank_nprime(n, l, sys.xi.states[jp], kappa, rk, R, zeta1, zeta2)
            if np <= zero(T)
                default_mass += p
                continue
            end
            np = clamp(np, n_grid[1], n_grid[end])
            k, w_lo, w_hi = _young_bracket(n_grid, np)
            wσ = sigma * p
            _push!((jp - 1) * n_n + k, col, wσ * w_lo)
            _push!((jp - 1) * n_n + k + 1, col, wσ * w_hi)
        end
        entry_w = (one(T) - sigma) + sigma * default_mass
        if entry_w > T(1e-20)
            for jp in 1:n_e
                ps = pi_stat[jp]
                ps < T(1e-20) && continue
                _push!((jp - 1) * n_n + ke, col, entry_w * ps * we_lo)
                _push!((jp - 1) * n_n + ke + 1, col, entry_w * ps * we_hi)
            end
        end
    end
    resize!(rows, count)
    resize!(cols, count)
    resize!(vals, count)
    return sparse(rows, cols, vals, N, N)
end

function _reshape_dist(d::AbstractVector{T}, n_n::Int, n_e::Int) where {T}
    return reshape(d, n_n, n_e)
end

function _agg_from_policy(l_pol::AbstractMatrix{T}, n_grid::AbstractVector{T},
                          d::AbstractMatrix{T}, Z::T, alpha::T) where {T<:AbstractFloat}
    L = zero(T)
    Nbar = zero(T)
    n_n, n_e = size(l_pol)
    @inbounds for j in 1:n_e, i in 1:n_n
        m = d[i, j]
        L += l_pol[i, j] * m
        Nbar += n_grid[i] * m
    end
    B = L - Nbar
    lev = Nbar > T(1e-14) ? L / Nbar : T(NaN)
    Y = Z * (L > zero(T) ? L^alpha : zero(T))
    return Dict{Symbol,T}(:L => L, :N => Nbar, :B => B, :leverage => lev, :Y => Y)
end

"""Capital demand `Kᵈ(rᵏ) = (α Z / rᵏ)^{1/(1-α)}` (H = 1, Q = 1)."""
function _capital_demand(alpha::T, Z::T, rk::T) where {T<:AbstractFloat}
    rk > zero(T) || return T(Inf)
    return (alpha * Z / rk)^(one(T) / (one(T) - alpha))
end

# =============================================================================
# Stationary credit-market equilibrium
# =============================================================================

"""
    IntermediarySteadyState{T<:AbstractFloat} <: AbstractSteadyState

Stationary Bewley-bank credit-market equilibrium containing bank franchise value,
policies, Young cross-sectional distribution over `(n, ξ)`, clearing prices, and aggregates.

# Fields
- `system::IntermediarySystem{T}`: Bewley-bank population specification.
- `V::Matrix{T}`: `n_n × n_xi` stationary franchise value function.
- `l_policy::Matrix{T}`: `n_n × n_xi` optimal lending policy.
- `b_policy::Matrix{T}`: `n_n × n_xi` optimal deposit/borrowing policy.
- `distribution::Matrix{T}`: `n_n × n_xi` stationary Young histogram over `(n, ξ)`.
- `prices::Dict{Symbol,T}`: equilibrium prices (`:R`, `:rk`).
- `aggregates::Dict{Symbol,T}`: aggregate lending (`:L`), net worth (`:N`), leverage, and output (`:Y`).
- `grid::HAGrid{T}`: net-worth and return-shock state grid.
- `xi::IncomeProcess{T}`: idiosyncratic return Markov process.
- `converged::Bool`: `true` if both credit-market bisection and inner VFI converged.
- `iterations::Int`: number of outer bisection iterations performed.
- `excess_demand::T`: final credit-market clearing residual ``L - K^d(r^k)``.

# See Also
[`intermediary_steady_state`](@ref), [`IntermediarySystem`](@ref), [`IntermediaryTransition`](@ref)
"""
struct IntermediarySteadyState{T<:AbstractFloat} <: AbstractSteadyState
    system::IntermediarySystem{T}
    V::Matrix{T}
    l_policy::Matrix{T}
    b_policy::Matrix{T}
    distribution::Matrix{T}
    prices::Dict{Symbol,T}
    aggregates::Dict{Symbol,T}
    grid::HAGrid{T}
    xi::IncomeProcess{T}
    converged::Bool
    iterations::Int
    excess_demand::T
end

"""
    intermediary_steady_state(sys; r_bounds, tol, max_iter, pe_kwargs...)

Bisection on `rᵏ` so bank lending `L = ∫ l(n, ξ) dΓ` equals firm capital
demand `Kᵈ(rᵏ)`. `R` is held at `sys.R` (no deposit-market power).

# Keyword Arguments
- `r_bounds::Union{Nothing,Tuple{<:Real,<:Real}}=nothing`: optional `(lo, hi)` bisection bracket for `rk` (auto-bracketed when `nothing`).
- `tol::Real=1e-4`: credit-market clearing tolerance on `|L - K^d|` and bracket width.
- `max_iter::Int=24`: maximum outer bisection iterations on `rk`.
- `pe_max_iter::Int=200`: maximum Bellman iterations forwarded to [`intermediary_pe`](@ref).
- `pe_tol::Real=1e-6`: inner VFI tolerance forwarded to [`intermediary_pe`](@ref).
- `howard_steps::Int=8`: Howard policy-improvement steps forwarded to [`intermediary_pe`](@ref).
- `n_try::Int=16`: coarse lending-scan density forwarded to [`intermediary_pe`](@ref).
- `l_cap_mult::Real=20`: lending search cap multiplier (`l_cap_mult * n_max`) forwarded to [`intermediary_pe`](@ref).
"""
function intermediary_steady_state(sys::IntermediarySystem{T};
                                   r_bounds::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                                   tol::Real=T(1e-4),
                                   max_iter::Int=24,
                                   pe_max_iter::Int=200,
                                   pe_tol::Real=T(1e-6),
                                   howard_steps::Int=8,
                                   n_try::Int=16,
                                   l_cap_mult::Real=20) where {T<:AbstractFloat}
    R = sys.R
    lo = r_bounds === nothing ? max(R - one(T) + T(0.002), T(0.005)) : T(r_bounds[1])
    hi = r_bounds === nothing ? T(0.60) : T(r_bounds[2])
    hi > lo || throw(ArgumentError(
        "intermediary_steady_state: r_bounds must satisfy lo < hi"))

    V_warm = Ref{Union{Nothing,Matrix{T}}}(nothing)
    pe_last = Ref{Union{Nothing,IntermediaryPE{T}}}(nothing)
    d_last = Ref{Matrix{T}}(fill(one(T) / (length(sys.grid.grids[1]) *
                                           length(sys.xi.states)),
                                 length(sys.grid.grids[1]), length(sys.xi.states)))
    L_last = Ref(zero(T))

    function _eval(rk::T)
        pe = intermediary_pe(sys; R=R, rk=rk, max_iter=pe_max_iter, tol=pe_tol,
                             howard_steps=howard_steps, init_value=V_warm[],
                             n_try=n_try, l_cap_mult=l_cap_mult)
        V_warm[] = pe.V
        pe_last[] = pe
        Λ = _intermediary_transition(pe.l_policy, sys, R, rk)
        dvec, _ = _stationary_dist_young(Λ)
        d = _reshape_dist(dvec, length(sys.grid.grids[1]), length(sys.xi.states))
        d_last[] = d
        L = _agg_from_policy(pe.l_policy, sys.grid.grids[1], d, sys.Z, sys.alpha)[:L]
        L_last[] = L
        Kd = _capital_demand(sys.alpha, sys.Z, rk)
        return L - Kd
    end

    flo = _eval(lo)
    fhi = _eval(hi)
    # Expand the bracket if both residuals have the same sign.
    expand = 0
    while flo * fhi > zero(T) && expand < 6
        if flo < zero(T)
            hi = min(hi * T(1.6), T(2.0))
            fhi = _eval(hi)
        else
            lo = max(lo * T(0.6), T(1e-4))
            flo = _eval(lo)
        end
        expand += 1
    end

    rk = hi
    excess = fhi
    it = 0
    ok = false
    if flo * fhi <= zero(T)
        a, b = lo, hi
        fa, fb = flo, fhi
        for k in 1:max_iter
            it = k
            rk = (a + b) / T(2)
            excess = _eval(rk)
            if abs(excess) < T(tol) || (b - a) < T(tol) * max(one(T), abs(rk))
                ok = true
                break
            end
            if fa * excess <= zero(T)
                b, fb = rk, excess
            else
                a, fa = rk, excess
            end
        end
        ok = ok || abs(excess) < T(10) * T(tol)
    else
        # No sign change: keep the endpoint with smaller |excess|.
        it = expand
        if abs(flo) < abs(fhi)
            rk = lo
            excess = flo
        else
            rk = hi
            excess = fhi
        end
        ok = false
        @warn "intermediary_steady_state: no sign change in the r^k bracket " *
              "[$(lo), $(hi)]; credit market residual at returned point = $(excess). " *
              "Widen r_bounds or check the calibration."
    end

    pe = pe_last[]
    pe === nothing && throw(ConvergenceError(
        "intermediary_steady_state: partial-equilibrium bank problem did not produce a valid evaluation over bracket [$lo, $hi] — widen r_bounds or verify calibration.";
        iters=it, max_iter=max_iter))
    d = d_last[]
    aggs = _agg_from_policy(pe.l_policy, sys.grid.grids[1], d, sys.Z, sys.alpha)
    return IntermediarySteadyState{T}(
        sys, pe.V, pe.l_policy, pe.b_policy, d,
        Dict{Symbol,T}(:R => R, :rk => rk),
        aggs, sys.grid, sys.xi, ok && pe.converged, it, excess)
end

# =============================================================================
# MIT TFP impulse (predetermined capital, Young forward)
# =============================================================================

"""
    IntermediaryTransition{T<:AbstractFloat}

Perfect-foresight MIT transition path of a Bewley-bank economy following a
deterministic aggregate TFP sequence.

# Fields
- `Z::Vector{T}`: exogenous aggregate TFP path.
- `L::Vector{T}`: aggregate bank lending path.
- `Y::Vector{T}`: aggregate output path.
- `K::Vector{T}`: predetermined aggregate capital path (`K[1] = L_ss`, `K[t+1] = L[t]`).
- `rk::Vector{T}`: implied net return on corporate claims along the transition.
- `ss::IntermediarySteadyState{T}`: initial/terminal stationary equilibrium.
- `method::Symbol`: solution tag (`:mit`).
- `converged::Bool`: `true` if all simulated aggregate paths remained finite.

# See Also
[`intermediary_mit`](@ref), [`IntermediarySteadyState`](@ref)
"""
struct IntermediaryTransition{T<:AbstractFloat}
    Z::Vector{T}
    L::Vector{T}
    Y::Vector{T}
    K::Vector{T}
    rk::Vector{T}
    ss::IntermediarySteadyState{T}
    method::Symbol
    converged::Bool
end

"""
    intermediary_mit(ss::IntermediarySteadyState{T}, Z_path::AbstractVector;
                     pe_max_iter=80, pe_tol=1e-5, howard_steps=6,
                     n_try=16, l_cap_mult=20) -> IntermediaryTransition{T}

Compute a one-pass MIT transition path for a Bewley-bank economy.

Capital is predetermined (`K₁ = L_ss`, `K_{t+1} = L_t`), `rᵏ_t = α Z_t K_t^{α-1}`,
banks reoptimize franchise value at each `t` (warm-started), and the Young histogram
is stepped forward with `_forward_iterate`.

# Arguments
- `ss::IntermediarySteadyState{T}`: initial stationary Bewley-bank equilibrium.
- `Z_path::AbstractVector`: positive aggregate TFP path of length `>= 2`.

# Keyword Arguments
- `pe_max_iter::Int=80`: maximum VFI iterations per period forwarded to [`intermediary_pe`](@ref).
- `pe_tol::Real=1e-5`: VFI convergence tolerance per period forwarded to [`intermediary_pe`](@ref).
- `howard_steps::Int=6`: Howard policy-improvement steps per VFI iteration forwarded to [`intermediary_pe`](@ref).
- `n_try::Int=16`: coarse lending-scan density forwarded to [`intermediary_pe`](@ref).
- `l_cap_mult::Real=20`: lending search upper-bound multiplier (`l_cap_mult * n_max`) forwarded to [`intermediary_pe`](@ref).

# Returns
- `IntermediaryTransition{T}`: simulated aggregate transition paths.
"""
function intermediary_mit(ss::IntermediarySteadyState{T}, Z_path::AbstractVector;
                          pe_max_iter::Int=80,
                          pe_tol::Real=T(1e-5),
                          howard_steps::Int=6,
                          n_try::Int=16,
                          l_cap_mult::Real=20) where {T<:AbstractFloat}
    Z = collect(T, Z_path)
    length(Z) >= 2 || throw(ArgumentError("intermediary_mit: Z_path needs at least 2 points"))
    all(>(zero(T)), Z) || throw(ArgumentError("intermediary_mit: every TFP value must be positive"))
    sys = ss.system
    H = length(Z)
    K = zeros(T, H)
    L = zeros(T, H)
    Y = zeros(T, H)
    rk = zeros(T, H)
    K[1] = max(ss.aggregates[:L], T(1e-8))
    d = copy(ss.distribution)
    V = copy(ss.V)
    R = ss.prices[:R]
    n_grid = sys.grid.grids[1]
    for t in 1:H
        Kt = max(K[t], T(1e-8))
        rk[t] = sys.alpha * Z[t] * Kt^(sys.alpha - one(T))
        pe = intermediary_pe(sys; R=R, rk=rk[t], max_iter=pe_max_iter,
                             tol=pe_tol, howard_steps=howard_steps, init_value=V,
                             n_try=n_try, l_cap_mult=l_cap_mult)
        V = pe.V
        L[t] = _agg_from_policy(pe.l_policy, n_grid, d, Z[t], sys.alpha)[:L]
        Y[t] = Z[t] * Kt^sys.alpha
        if t < H
            Λ = _intermediary_transition(pe.l_policy, sys, R, rk[t])
            dvec = _forward_iterate(Λ, vec(d))
            d = _reshape_dist(dvec, size(d, 1), size(d, 2))
            K[t + 1] = max(L[t], T(1e-8))
        end
    end
    ok = all(isfinite, L) && all(isfinite, Y) && all(isfinite, rk)
    return IntermediaryTransition{T}(Z, L, Y, K, rk, ss, :mit, ok)
end

"""
    irf(ss::IntermediarySteadyState, horizon; shock_size=0.01, persist=0.5)

MIT impulse of `L`, `Y`, and `Z` in deviations from the stationary point.
`irf(econ, H)` on an `Economy` containing an `IntermediaryAgentBlock` goes through
`solve` then this method.
"""
function irf(ss::IntermediarySteadyState{T}, horizon::Int;
             shock_size::Real=T(0.01), persist::Real=T(0.5),
             kwargs...) where {T<:AbstractFloat}
    Zpath = _ct_z_path(ss.system.Z, horizon, shock_size, persist)
    tr = intermediary_mit(ss, Zpath; kwargs...)
    Lbar = ss.aggregates[:L]
    Ybar = ss.aggregates[:Y]
    vals = hcat(tr.L .- Lbar, tr.Y .- Ybar, tr.Z .- ss.system.Z)
    return _path_to_irf(vals, ("L", "Y", "Z"), "Z")
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, sys::IntermediarySystem{T}) where {T}
    n_n = sys.grid.n_points[1]
    n_e = length(sys.xi.states)
    print(io, "IntermediarySystem{$T}: Bewley Banks, n×ξ = ", n_n, "×", n_e,
          ", κ = ", sys.kappa, ", λ = ", sys.lambda,
          ", ζ₁ = ", sys.zeta1)
end

function Base.show(io::IO, pe::IntermediaryPE{T}) where {T}
    print(io, "IntermediaryPE{$T}: VFI ", pe.converged ? "converged" : "not converged",
          " in ", pe.iterations, " iters, rᵏ = ",
          round(pe.prices[:rk]; digits=4))
end

function Base.show(io::IO, ss::IntermediarySteadyState{T}) where {T}
    print(io, "IntermediarySteadyState{$T}: L = ",
          round(ss.aggregates[:L]; digits=4),
          ", leverage = ", round(ss.aggregates[:leverage]; digits=3),
          ", rᵏ = ", round(ss.prices[:rk]; digits=4),
          ", converged = ", ss.converged)
end

function report(io::IO, ss::IntermediarySteadyState{T}) where {T}
    spec = Any[
        "Converged"     _yesno(ss.converged);
        "Iterations"    ss.iterations;
        "rᵏ"            _fmt(ss.prices[:rk]; digits=6);
        "L"             _fmt(ss.aggregates[:L]);
        "Leverage"      _fmt(get(ss.aggregates, :leverage, T(NaN)));
        "Excess demand" _fmt(ss.excess_demand; digits=6);
    ]
    _pretty_table(io, spec;
        title="Intermediary Steady State (Bewley Banks)",
        column_labels=["", ""],
        alignment=[:l, :r])
    return nothing
end
report(ss::IntermediarySteadyState) = report(stdout, ss)

function Base.show(io::IO, tr::IntermediaryTransition{T}) where {T}
    print(io, "IntermediaryTransition{$T}: ", length(tr.Z), " periods, method=:",
          tr.method, ", L: ", round(tr.L[1]; digits=4), " → ",
          round(tr.L[end]; digits=4), ", converged=", tr.converged)
end
