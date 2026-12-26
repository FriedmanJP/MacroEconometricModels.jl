# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for Bayesian DSGE estimation — priors, state spaces, particle filter
workspace, SMC state, and posterior result container.
"""

# (`StochasticSingularityError <: MacroModelError` is defined in `src/core/exceptions.jl`.)

# =============================================================================
# DSGEPrior — prior specification for Bayesian DSGE
# =============================================================================

"""
    DSGEPrior{T}

Prior specification for Bayesian DSGE estimation.

# Fields
- `param_names::Vector{Symbol}` — parameter names
- `distributions::Vector{Distribution}` — marginal prior distributions
- `lower::Vector{T}` — lower bounds for truncation / support
- `upper::Vector{T}` — upper bounds for truncation / support
"""
struct DSGEPrior{T<:AbstractFloat}
    param_names::Vector{Symbol}
    distributions::Vector{Distribution}
    lower::Vector{T}
    upper::Vector{T}

    function DSGEPrior{T}(param_names::Vector{Symbol},
                          distributions::Vector{<:Distribution},
                          lower::Vector{T},
                          upper::Vector{T}) where {T<:AbstractFloat}
        n = length(param_names)
        length(distributions) == n || throw(DimensionMismatch(
            "DSGEPrior: distributions length ($(length(distributions))) must match param_names length ($n) — supply one prior distribution per parameter."))
        length(lower) == n || throw(DimensionMismatch(
            "DSGEPrior: lower bounds length ($(length(lower))) must match param_names length ($n) — supply one lower bound per parameter."))
        length(upper) == n || throw(DimensionMismatch(
            "DSGEPrior: upper bounds length ($(length(upper))) must match param_names length ($n) — supply one upper bound per parameter."))
        new{T}(param_names, distributions, lower, upper)
    end
end

"""
    DSGEPrior(priors::Dict{Symbol, Distribution}; lower=Dict{Symbol,Float64}(), upper=Dict{Symbol,Float64}())

Convenience constructor from a Dict mapping parameter names to distributions.
Optional `lower` and `upper` dicts specify parameter bounds (default: -Inf / +Inf).
"""
function DSGEPrior(priors::Dict{Symbol, <:Distribution};
                   lower::Dict{Symbol, <:Real}=Dict{Symbol,Float64}(),
                   upper::Dict{Symbol, <:Real}=Dict{Symbol,Float64}())
    names = collect(keys(priors))
    sort!(names)  # deterministic ordering
    dists = [priors[n] for n in names]
    T = Float64
    lb = T[get(lower, n, T(-Inf)) for n in names]
    ub = T[get(upper, n, T(Inf)) for n in names]
    DSGEPrior{T}(names, dists, lb, ub)
end

# =============================================================================
# DSGEStateSpace — linear state space representation with cached inverses
# =============================================================================

"""
    DSGEStateSpace{T}

Linear state space for the Kalman / particle filter:
    x_{t+1} = G1 * x_t + impact * varepsilon_t
    y_t     = Z * x_t + d + measurement_error

# Fields
- `G1::Matrix{T}` — n_states x n_states transition matrix
- `impact::Matrix{T}` — n_states x n_shocks impact matrix
- `Z::Matrix{T}` — n_obs x n_states observation matrix
- `d::Vector{T}` — n_obs observation intercept
- `H::Matrix{T}` — n_obs x n_obs measurement error covariance
- `Q::Matrix{T}` — n_shocks x n_shocks shock covariance
- `H_inv::Matrix{T}` — pre-computed inverse of H
- `log_det_H::T` — pre-computed log determinant of H
"""
struct DSGEStateSpace{T<:AbstractFloat}
    G1::Matrix{T}
    impact::Matrix{T}
    Z::Matrix{T}
    d::Vector{T}
    H::Matrix{T}
    Q::Matrix{T}
    H_inv::Matrix{T}
    log_det_H::T

    function DSGEStateSpace{T}(G1::Matrix{T}, impact::Matrix{T},
                                Z::Matrix{T}, d::Vector{T},
                                H::Matrix{T}, Q::Matrix{T}) where {T<:AbstractFloat}
        n_obs = size(Z, 1)
        size(H) == (n_obs, n_obs) || throw(DimensionMismatch(
            "DSGEStateSpace: H must be $(n_obs)×$(n_obs), got $(size(H)) — match measurement-error covariance to the $n_obs rows of Z."))
        size(G1, 1) == size(G1, 2) || throw(DimensionMismatch(
            "DSGEStateSpace: G1 must be square, got $(size(G1)) — transition matrix G1 must have equal row and column counts."))
        size(Z, 2) == size(G1, 1) || throw(DimensionMismatch(
            "DSGEStateSpace: Z has $(size(Z, 2)) columns, expected $(size(G1, 1)) to match G1 — align observation matrix Z with state dimension."))
        length(d) == n_obs || throw(DimensionMismatch(
            "DSGEStateSpace: d length ($(length(d))) must match n_obs ($n_obs) — supply one intercept per observable."))
        if all(iszero, H)
            H_inv = zeros(T, n_obs, n_obs)
            log_det_H = T(-Inf)
        else
            H_inv = Matrix{T}(robust_inv(H))
            log_det_H = T(logdet(H))
        end
        new{T}(G1, impact, Z, d, H, Q, H_inv, log_det_H)
    end

    # Fast internal constructor reusing pre-computed H_inv and log_det_H
    function DSGEStateSpace{T}(G1::Matrix{T}, impact::Matrix{T},
                                Z::Matrix{T}, d::Vector{T},
                                H::Matrix{T}, Q::Matrix{T},
                                H_inv::Matrix{T}, log_det_H::T) where {T<:AbstractFloat}
        new{T}(G1, impact, Z, d, H, Q, H_inv, log_det_H)
    end
end

# =============================================================================
# NonlinearStateSpace — for PerturbationSolution (order 1/2/3)
# =============================================================================

"""
    NonlinearStateSpace{T}

Nonlinear state space for particle filtering with higher-order perturbation solutions.

For order k, the state transition is:
- Order 1: x_{t+1} = hx * [x_t; varepsilon_t], z_t = gx * [x_t; varepsilon_t]
- Order 2: + (1/2) * hxx * (v_t kron v_t) + (1/2) * hsigmasigma, etc.
- Order 3: + (1/6) * hxxx * (v_t kron v_t kron v_t) + ...

Observation: y_t = Z * z_full_t + d + measurement_error

# Fields
- `hx::Matrix{T}`: first-order state transition policy matrix.
- `gx::Matrix{T}`: first-order control policy matrix.
- `eta::Matrix{T}`: shock loading matrix.
- `steady_state::Vector{T}`: deterministic steady-state vector.
- `state_indices::Vector{Int}`: indices of state variables in the endogenous vector.
- `control_indices::Vector{Int}`: indices of control variables in the endogenous vector.
- `order::Int`: perturbation order (`1`, `2`, or `3`).
- `hxx::Union{Nothing,Matrix{T}}`: second-order Kronecker state coefficient matrix (`nothing` if `order < 2`).
- `gxx::Union{Nothing,Matrix{T}}`: second-order Kronecker control coefficient matrix (`nothing` if `order < 2`).
- `hsigmasigma::Union{Nothing,Vector{T}}`: second-order state volatility correction (`nothing` if `order < 2`).
- `gsigmasigma::Union{Nothing,Vector{T}}`: second-order control volatility correction (`nothing` if `order < 2`).
- `hxxx::Union{Nothing,Matrix{T}}`: third-order Kronecker state coefficient matrix (`nothing` if `order < 3`).
- `gxxx::Union{Nothing,Matrix{T}}`: third-order Kronecker control coefficient matrix (`nothing` if `order < 3`).
- `hsigmax::Union{Nothing,Matrix{T}}`: third-order state cross term (`nothing` if `order < 3`).
- `gsigmax::Union{Nothing,Matrix{T}}`: third-order control cross term (`nothing` if `order < 3`).
- `hsigmasigmasigma::Union{Nothing,Vector{T}}`: third-order state volatility correction (`nothing` if `order < 3`).
- `gsigmasigmasigma::Union{Nothing,Vector{T}}`: third-order control volatility correction (`nothing` if `order < 3`).
- `Z::Matrix{T}`: `n_obs × n_endog` observation loading matrix.
- `d::Vector{T}`: `n_obs` observation intercept vector.
- `H::Matrix{T}`: `n_obs × n_obs` measurement-error covariance matrix.
- `H_inv::Matrix{T}`: precomputed inverse of `H`.
- `log_det_H::T`: precomputed log-determinant of `H`.
"""
struct NonlinearStateSpace{T<:AbstractFloat}
    # First order
    hx::Matrix{T}
    gx::Matrix{T}
    eta::Matrix{T}
    steady_state::Vector{T}
    state_indices::Vector{Int}
    control_indices::Vector{Int}
    order::Int

    # Second order
    hxx::Union{Nothing, Matrix{T}}
    gxx::Union{Nothing, Matrix{T}}
    hsigmasigma::Union{Nothing, Vector{T}}
    gsigmasigma::Union{Nothing, Vector{T}}

    # Third order
    hxxx::Union{Nothing, Matrix{T}}
    gxxx::Union{Nothing, Matrix{T}}
    hsigmax::Union{Nothing, Matrix{T}}
    gsigmax::Union{Nothing, Matrix{T}}
    hsigmasigmasigma::Union{Nothing, Vector{T}}
    gsigmasigmasigma::Union{Nothing, Vector{T}}

    # Observation
    Z::Matrix{T}
    d::Vector{T}
    H::Matrix{T}
    H_inv::Matrix{T}
    log_det_H::T

    function NonlinearStateSpace{T}(hx, gx, eta, steady_state,
                                     state_indices, control_indices, order,
                                     hxx, gxx, hsigmasigma, gsigmasigma,
                                     hxxx, gxxx, hsigmax, gsigmax,
                                     hsigmasigmasigma, gsigmasigmasigma,
                                     Z, d, H) where {T<:AbstractFloat}
        order in (1, 2, 3) || throw(ArgumentError(
            "NonlinearStateSpace: perturbation order must be 1, 2, or 3, got $order — pass order=1, 2, or 3."))
        n_obs = size(Z, 1)
        size(H) == (n_obs, n_obs) || throw(DimensionMismatch(
            "NonlinearStateSpace: H must be $(n_obs)×$(n_obs), got $(size(H)) — match measurement-error covariance to the $n_obs rows of Z."))
        length(d) == n_obs || throw(DimensionMismatch(
            "NonlinearStateSpace: d length ($(length(d))) must match n_obs ($n_obs) — supply one intercept per observable."))
        if all(iszero, H)
            H_inv = zeros(T, n_obs, n_obs)
            log_det_H = T(-Inf)
        else
            H_inv = Matrix{T}(robust_inv(H))
            log_det_H = T(logdet(H))
        end
        new{T}(hx, gx, eta, steady_state, state_indices, control_indices, order,
               hxx, gxx, hsigmasigma, gsigmasigma,
               hxxx, gxxx, hsigmax, gsigmax, hsigmasigmasigma, gsigmasigmasigma,
               Z, d, H, H_inv, log_det_H)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Projection / PFI state space — global nonlinear policy via Chebyshev basis
# ─────────────────────────────────────────────────────────────────────────────

"""
    ProjectionStateSpace{T}

State space for projection/PFI solutions using Chebyshev polynomial policy
functions. Pre-extracts evaluation primitives from `ProjectionSolution` for
zero-allocation batch particle filter evaluation.

# Fields
- `coefficients` — n_vars × n_basis Chebyshev coefficients
- `multi_indices` — n_basis × nx multi-index matrix (polynomial degrees per basis fn)
- `max_degree` — maximum Chebyshev polynomial degree
- `steady_state` — n_endog full steady state vector
- `state_indices` — indices of state variables in endogenous vector
- `control_indices` — indices of control variables in endogenous vector
- `impact` — n_endog × n_exog shock impact matrix (from first-order solution, cached)
- `state_bounds` — nx × 2 approximation domain bounds per state
- `scale` — pre-computed 2/(b-a) per state dimension
- `shift` — pre-computed -(a+b)/(b-a) per state dimension
- `Z, d, H` — observation equation matrices
- `H_inv, log_det_H` — cached inverse and log-determinant of H
"""
struct ProjectionStateSpace{T<:AbstractFloat}
    coefficients::Matrix{T}
    multi_indices::Matrix{Int}
    max_degree::Int

    steady_state::Vector{T}
    state_indices::Vector{Int}
    control_indices::Vector{Int}
    impact::Matrix{T}
    state_bounds::Matrix{T}

    scale::Vector{T}
    shift::Vector{T}

    Z::Matrix{T}
    d::Vector{T}
    H::Matrix{T}
    H_inv::Matrix{T}
    log_det_H::T

    function ProjectionStateSpace{T}(coefficients, multi_indices, max_degree,
                                      steady_state, state_indices, control_indices,
                                      impact, state_bounds, scale, shift,
                                      Z, d, H) where {T<:AbstractFloat}
        n_obs = size(Z, 1)
        size(H) == (n_obs, n_obs) || throw(DimensionMismatch(
            "ProjectionStateSpace: H must be $(n_obs)×$(n_obs), got $(size(H)) — match measurement-error covariance to the $n_obs rows of Z."))
        length(d) == n_obs || throw(DimensionMismatch(
            "ProjectionStateSpace: d length ($(length(d))) must match n_obs ($n_obs) — supply one intercept per observable."))
        if all(iszero, H)
            H_inv = zeros(T, n_obs, n_obs)
            log_det_H = T(-Inf)
        else
            H_inv = Matrix{T}(robust_inv(H))
            log_det_H = T(logdet(H))
        end
        new{T}(coefficients, multi_indices, max_degree,
               steady_state, state_indices, control_indices,
               impact, state_bounds, scale, shift,
               Z, d, H, H_inv, log_det_H)
    end
end

# =============================================================================
# PFWorkspace — pre-allocated workspace for zero-allocation particle filter
# =============================================================================

"""
    PFWorkspace{T}

Mutable workspace for the bootstrap / conditional SMC particle filter.
All buffers are pre-allocated to avoid allocation in the inner loop.

Core particle buffers:
- `particles, particles_new` — n_states x N current/proposed particles
- `log_weights, weights` — length-N weight vectors
- `ancestors, cumweights` — length-N resampling buffers
- `shocks` — n_shocks x N drawn innovations
- `innovations, tmp_obs` — n_obs x N observation-space temporaries

Higher-order (pruning) buffers:
- `kron_buffer` — nv^2 x N for 2nd-order Kronecker products (nothing if order < 2)
- `kron3_buffer` — nv^3 x N for 3rd-order (nothing if order < 3)
- `kron_cross_buffer` — nv^2 x N for cross-Kronecker kron(vf,vs), 3rd-order (nothing if order < 3)
- `augmented_buffer` — nv x N for building [xf; eps] vectors (nothing if order < 2)
- `transition_scratch` — 3*nx x N scratch for xf_new/xs_new/xt_new in pruned transition (nothing if not nonlinear)
- `particles_fo, particles_so` — 1st/2nd-order pruned state particles, nx x N (nothing if order < 2)
- `particles_to` — 3rd-order pruned state particles, nx x N (nothing if order < 3)

Projection/PFI buffers (Chebyshev batch evaluation):
- `proj_scaled` — nx x N states scaled to [-1,1] (nothing if not projection)
- `proj_cheb_1d` — (max_deg+1) x nx x N 1D Chebyshev polynomial values (nothing if not projection)
- `proj_basis` — n_basis x N tensor-product basis (nothing if not projection)
- `proj_policy` — n_vars x N policy deviations from steady state (nothing if not projection)

Conditional SMC (CSMC):
- `reference_trajectory` — n_states x T_obs reference path (nothing if no CSMC)
- `reference_ancestors` — length-T_obs ancestor indices (nothing if no CSMC)
"""
mutable struct PFWorkspace{T<:AbstractFloat}
    # Core
    particles::Matrix{T}
    particles_new::Matrix{T}
    log_weights::Vector{T}
    weights::Vector{T}
    ancestors::Vector{Int}
    cumweights::Vector{T}
    shocks::Matrix{T}
    innovations::Matrix{T}
    tmp_obs::Matrix{T}

    # Higher-order
    kron_buffer::Union{Nothing, Matrix{T}}
    kron3_buffer::Union{Nothing, Matrix{T}}
    kron_cross_buffer::Union{Nothing, Matrix{T}}
    augmented_buffer::Union{Nothing, Matrix{T}}
    transition_scratch::Union{Nothing, Matrix{T}}
    particles_fo::Union{Nothing, Matrix{T}}
    particles_so::Union{Nothing, Matrix{T}}
    particles_to::Union{Nothing, Matrix{T}}

    # Projection-specific (Chebyshev batch evaluation)
    proj_scaled::Union{Nothing, Matrix{T}}     # nx × N: states scaled to [-1,1]
    proj_cheb_1d::Union{Nothing, Array{T,3}}   # (max_deg+1) × nx × N: 1D Chebyshev values
    proj_basis::Union{Nothing, Matrix{T}}      # n_basis × N: tensor-product basis
    proj_policy::Union{Nothing, Matrix{T}}     # n_vars × N: policy deviations

    # CSMC
    reference_trajectory::Union{Nothing, Matrix{T}}
    reference_ancestors::Union{Nothing, Vector{Int}}
    csmc_particles_hist::Union{Nothing, Array{T,3}}
    csmc_ancestors_hist::Union{Nothing, Matrix{Int}}
end

"""
    _allocate_pf_workspace(::Type{T}, n_states, n_obs, n_shocks, N;
                           nv=0, nx=0, order=1, T_obs=0,
                           proj_nx=0, proj_n_basis=0,
                           proj_max_degree=0, proj_n_vars=0) where {T}

Allocate a PFWorkspace with all required buffers.

Arguments:
- `n_states` — state dimension (n_endog for full endogenous vector)
- `n_obs` — observation dimension
- `n_shocks` — number of structural shocks
- `N` — number of particles
- `nv` — augmented state dimension for Kronecker products (nx + n_shocks)
- `nx` — number of perturbation state variables (for pruning buffers)
- `order` — perturbation order (1, 2, or 3)
- `T_obs` — number of time periods (>0 enables CSMC reference trajectory)
- `proj_nx` — number of projection state variables (>0 enables projection buffers)
- `proj_n_basis` — number of Chebyshev basis functions
- `proj_max_degree` — maximum Chebyshev polynomial degree
- `proj_n_vars` — number of endogenous variables in projection policy
"""
function _allocate_pf_workspace(::Type{T}, n_states::Int, n_obs::Int,
                                 n_shocks::Int, N::Int;
                                 nv::Int=0, nx::Int=0, order::Int=1,
                                 T_obs::Int=0,
                                 proj_nx::Int=0, proj_n_basis::Int=0,
                                 proj_max_degree::Int=0, proj_n_vars::Int=0,
                                 compressed::Bool=false) where {T<:AbstractFloat}
    particles = zeros(T, n_states, N)
    particles_new = zeros(T, n_states, N)
    log_weights = fill(-log(T(N)), N)
    weights = fill(one(T) / N, N)
    ancestors = collect(1:N)
    cumweights = zeros(T, N)
    shocks = zeros(T, n_shocks, N)
    innovations = zeros(T, n_obs, N)
    tmp_obs = zeros(T, n_obs, N)

    # Higher-order buffers — pruning components are nx x N (state variables only)
    # When nx > 0 (nonlinear mode), always allocate particles_fo for state tracking
    nx_eff = nx > 0 ? nx : n_states  # fallback to n_states if nx not specified
    nonlinear = nx > 0
    kron2_rows = compressed ? (nv * (nv + 1) ÷ 2) : (nv * nv)
    kron3_rows = compressed ? (nv * (nv + 1) * (nv + 2) ÷ 6) : (nv * nv * nv)
    kron_buffer = order >= 2 && nv > 0 ? zeros(T, kron2_rows, N) : nothing
    kron3_buffer = order >= 3 && nv > 0 ? zeros(T, kron3_rows, N) : nothing
    kron_cross_buffer = order >= 3 && nv > 0 ? zeros(T, nv * nv, N) : nothing
    augmented_buffer = (order >= 2 || nonlinear) && nv > 0 ? zeros(T, nv, N) : nothing
    # transition_scratch: 3*nx rows for xf_new/xs_new/xt_new in pruned transition
    scratch_rows = nonlinear ? 3 * nx_eff : 0
    transition_scratch = nonlinear ? zeros(T, scratch_rows, N) : nothing
    particles_fo = (order >= 2 || nonlinear) ? zeros(T, nx_eff, N) : nothing
    particles_so = order >= 2 ? zeros(T, nx_eff, N) : nothing
    particles_to = order >= 3 ? zeros(T, nx_eff, N) : nothing

    # Projection buffers
    proj_scaled = proj_nx > 0 ? zeros(T, proj_nx, N) : nothing
    proj_cheb_1d = proj_nx > 0 ? zeros(T, proj_max_degree + 1, proj_nx, N) : nothing
    proj_basis = proj_n_basis > 0 ? zeros(T, proj_n_basis, N) : nothing
    proj_policy = proj_n_vars > 0 ? zeros(T, proj_n_vars, N) : nothing

    # CSMC (history buffers allocated lazily on first _conditional_smc! call)
    ref_traj = T_obs > 0 ? zeros(T, n_states, T_obs) : nothing
    ref_anc = T_obs > 0 ? zeros(Int, T_obs) : nothing

    PFWorkspace{T}(particles, particles_new, log_weights, weights,
                   ancestors, cumweights, shocks, innovations, tmp_obs,
                   kron_buffer, kron3_buffer, kron_cross_buffer,
                   augmented_buffer, transition_scratch,
                   particles_fo, particles_so, particles_to,
                   proj_scaled, proj_cheb_1d, proj_basis, proj_policy,
                   ref_traj, ref_anc, nothing, nothing)
end

"""
    _resize_pf_workspace!(ws::PFWorkspace{T}, N_new::Int) where {T}

Resize all particle-count-dependent buffers in-place for adaptive N in SMC^2.
"""
function _resize_pf_workspace!(ws::PFWorkspace{T}, N_new::Int) where {T}
    n_states = size(ws.particles, 1)
    n_obs = size(ws.tmp_obs, 1)
    n_shocks = size(ws.shocks, 1)

    ws.particles = zeros(T, n_states, N_new)
    ws.particles_new = zeros(T, n_states, N_new)
    ws.log_weights = fill(-log(T(N_new)), N_new)
    ws.weights = fill(one(T) / N_new, N_new)
    ws.ancestors = collect(1:N_new)
    ws.cumweights = zeros(T, N_new)
    ws.shocks = zeros(T, n_shocks, N_new)
    ws.innovations = zeros(T, n_obs, N_new)
    ws.tmp_obs = zeros(T, n_obs, N_new)

    if ws.kron_buffer !== nothing
        nv2 = size(ws.kron_buffer, 1)
        ws.kron_buffer = zeros(T, nv2, N_new)
    end
    if ws.kron3_buffer !== nothing
        nv3 = size(ws.kron3_buffer, 1)
        ws.kron3_buffer = zeros(T, nv3, N_new)
    end
    if ws.kron_cross_buffer !== nothing
        nv2 = size(ws.kron_cross_buffer, 1)
        ws.kron_cross_buffer = zeros(T, nv2, N_new)
    end
    if ws.augmented_buffer !== nothing
        nv = size(ws.augmented_buffer, 1)
        ws.augmented_buffer = zeros(T, nv, N_new)
    end
    if ws.transition_scratch !== nothing
        sr = size(ws.transition_scratch, 1)
        ws.transition_scratch = zeros(T, sr, N_new)
    end
    if ws.particles_fo !== nothing
        nx = size(ws.particles_fo, 1)
        ws.particles_fo = zeros(T, nx, N_new)
    end
    if ws.particles_so !== nothing
        nx = size(ws.particles_so, 1)
        ws.particles_so = zeros(T, nx, N_new)
    end
    if ws.particles_to !== nothing
        nx = size(ws.particles_to, 1)
        ws.particles_to = zeros(T, nx, N_new)
    end

    # Projection buffers
    if ws.proj_scaled !== nothing
        nx_proj = size(ws.proj_scaled, 1)
        ws.proj_scaled = zeros(T, nx_proj, N_new)
    end
    if ws.proj_cheb_1d !== nothing
        deg_p1, nx_proj, _ = size(ws.proj_cheb_1d)
        ws.proj_cheb_1d = zeros(T, deg_p1, nx_proj, N_new)
    end
    if ws.proj_basis !== nothing
        n_basis = size(ws.proj_basis, 1)
        ws.proj_basis = zeros(T, n_basis, N_new)
    end
    if ws.proj_policy !== nothing
        n_vars = size(ws.proj_policy, 1)
        ws.proj_policy = zeros(T, n_vars, N_new)
    end
    ws.csmc_particles_hist = nothing
    ws.csmc_ancestors_hist = nothing
    return ws
end

# =============================================================================
# SMCState — mutable state for Sequential Monte Carlo sampler
# =============================================================================

"""
    SMCState{T}

Mutable state container tracking the SMC^2 parameter particle cloud.

# Fields
- `theta_particles::Matrix{T}` — n_params x N_smc parameter particles
- `log_weights::Vector{T}` — log importance weights
- `log_likelihoods::Vector{T}` — per-particle log-likelihoods
- `log_priors::Vector{T}` — per-particle log-prior values
- `phi_schedule::Vector{T}` — tempering schedule phi_0 < ... < phi_P = 1
- `ess_history::Vector{T}` — effective sample size at each tempering step
- `acceptance_rates::Vector{T}` — MCMC acceptance rates at each step
- `log_marginal_likelihood::T` — cumulative log marginal likelihood estimate
- `pf_workspace_pool::Vector{PFWorkspace{T}}` — reusable PF workspace pool
- `proposal_cov::Matrix{T}` — MCMC mutation proposal covariance
- `n_lik_failures::Int` — number of likelihood evaluations that failed (returned -Inf)
- `n_lik_evals::Int` — total number of likelihood evaluations
- `c_scale::T` — adaptive Herbst–Schorfheide proposal scaling factor `c_n` (initialized to `2.38 / sqrt(n_params)`)
"""
mutable struct SMCState{T<:AbstractFloat}
    theta_particles::Matrix{T}
    log_weights::Vector{T}
    log_likelihoods::Vector{T}
    log_priors::Vector{T}
    phi_schedule::Vector{T}
    ess_history::Vector{T}
    acceptance_rates::Vector{T}
    log_marginal_likelihood::T
    pf_workspace_pool::Vector{PFWorkspace{T}}
    proposal_cov::Matrix{T}
    n_lik_failures::Int
    n_lik_evals::Int
    c_scale::T
end

# =============================================================================
# BayesianDSGE — posterior result container
# =============================================================================

"""
    BayesianDSGE{T} <: AbstractDSGEModel

Bayesian DSGE estimation result container.

# Fields
- `theta_draws::Matrix{T}` — n_draws x n_params posterior draws
- `log_posterior::Vector{T}` — log posterior at each draw
- `param_names::Vector{Symbol}` — parameter names
- `priors::DSGEPrior{T}` — prior specification
- `log_marginal_likelihood::T` — log marginal likelihood (model evidence)
- `method::Symbol` — estimation method (:smc, :rwmh, :csmc, etc.)
- `acceptance_rate::T` — MCMC acceptance rate
- `ess_history::Vector{T}` — ESS history (SMC) or empty (MCMC)
- `phi_schedule::Vector{T}` — tempering schedule (SMC) or empty (MCMC)
- `spec::S` — model specification
- `solution::Sol` — solution at posterior mean / highest-posterior draw
- `state_space::Union{DSGEStateSpace{T}, NonlinearStateSpace{T}, ProjectionStateSpace{T}, Nothing}` — state space at reference solution
- `n_failed_draws::Int` — number of likelihood evaluations that failed during sampling
- `n_lik_evals::Int` — total number of likelihood evaluations during sampling
- `solved_at::Symbol` — which θ the stored `solution`/`state_space` was built at
  (`:posterior_mean` normally; `:highest_posterior_draw` when the posterior-mean solve
  failed and the container was built at the highest-posterior draw instead)
- `data::Matrix{T}` — observed data (n_obs × T_obs) used for estimation (empty if
  the result was built without estimation context, e.g. hand-constructed)
- `observables::Vector{Symbol}` — observed endogenous variables
- `measurement_error::Union{Nothing,Vector{T}}` — measurement error SDs
- `solver::Symbol` — DSGE solver used during estimation
- `solver_kwargs::NamedTuple` — solver keyword arguments used during estimation
- `prefilter::Union{Nothing,PrefilterSpec{T}}` — observable transform applied before
  estimation (`nothing` when `prefilter=:none`); invert with [`invert_prefilter`](@ref)
  to map filtered forecasts back to the observed scale
- `trends::Union{Nothing,ObservationTrends{T}}` — deterministic trends carried in the
  measurement equation (`nothing` when none were specified)
- `n_chains::Int` — number of independent MCMC chains stored in `theta_draws` (constructor keyword `n_chains::Int=1`)
- `manifest::Union{Nothing,ReproManifest}` — seed and environment recorded when
  `estimate_dsge_bayes` was called with `seed=`; `nothing` unless a seed was owned (constructor keyword `manifest=nothing`)
"""
struct BayesianDSGE{T<:AbstractFloat, S, Sol} <: AbstractDSGEModel
    theta_draws::Matrix{T}
    log_posterior::Vector{T}
    param_names::Vector{Symbol}
    priors::DSGEPrior{T}
    log_marginal_likelihood::T
    method::Symbol
    acceptance_rate::T
    ess_history::Vector{T}
    phi_schedule::Vector{T}
    spec::S
    solution::Sol
    state_space::Union{DSGEStateSpace{T}, NonlinearStateSpace{T}, ProjectionStateSpace{T}, Nothing}
    n_failed_draws::Int
    n_lik_evals::Int
    solved_at::Symbol
    data::Matrix{T}
    observables::Vector{Symbol}
    measurement_error::Union{Nothing,Vector{T}}
    solver::Symbol
    solver_kwargs::NamedTuple
    prefilter::Union{Nothing,PrefilterSpec{T}}
    trends::Union{Nothing,ObservationTrends{T}}
    n_chains::Int
    manifest::Union{Nothing,ReproManifest}

    function BayesianDSGE{T,S,Sol}(theta_draws, log_posterior, param_names, priors,
                                   log_marginal_likelihood, method, acceptance_rate,
                                   ess_history, phi_schedule, spec::S, solution::Sol,
                                   state_space, n_failed_draws, n_lik_evals,
                                   solved_at,
                                   data=zeros(T, 0, 0), observables=Symbol[],
                                   measurement_error=nothing, solver=:gensys,
                                   solver_kwargs=NamedTuple(),
                                   prefilter=nothing, trends=nothing;
                                   n_chains::Int=1,
                                   manifest=nothing) where {T<:AbstractFloat, S, Sol}
        n_draws, n_params = size(theta_draws)
        length(log_posterior) == n_draws || throw(DimensionMismatch(
            "BayesianDSGE: log_posterior length ($(length(log_posterior))) must match n_draws ($n_draws) — align posterior log-density vector with draw rows."))
        length(param_names) == n_params || throw(DimensionMismatch(
            "BayesianDSGE: param_names length ($(length(param_names))) must match n_params ($n_params) — supply one name per parameter column."))
        method in (:smc, :rwmh, :csmc, :smc2, :importance, :nuts, :hmc) || throw(ArgumentError(
            "BayesianDSGE: unknown estimation method :$method — use :smc, :rwmh, :csmc, :smc2, :nuts, :hmc, or :importance."))
        solved_at in (:posterior_mean, :highest_posterior_draw) || throw(ArgumentError(
            "BayesianDSGE: solved_at must be :posterior_mean or :highest_posterior_draw, got :$solved_at — pass a valid solution reference symbol."))
        n_chains >= 1 || throw(ArgumentError(
            "BayesianDSGE: n_chains must be >= 1, got $n_chains — pass a positive chain count."))
        me = measurement_error === nothing ? nothing : Vector{T}(measurement_error)
        new{T,S,Sol}(theta_draws, log_posterior, param_names, priors,
                     log_marginal_likelihood, method, acceptance_rate,
                     ess_history, phi_schedule, spec, solution, state_space,
                     n_failed_draws, n_lik_evals, solved_at,
                     Matrix{T}(data), Vector{Symbol}(observables), me,
                     solver, solver_kwargs, prefilter, trends, n_chains, manifest)
    end
end

function BayesianDSGE{T}(theta_draws, log_posterior, param_names, priors,
                         log_marginal_likelihood, method, acceptance_rate,
                         ess_history, phi_schedule, spec, solution,
                         state_space, n_failed_draws, n_lik_evals,
                         solved_at,
                         data=zeros(T, 0, 0), observables=Symbol[],
                         measurement_error=nothing, solver=:gensys,
                         solver_kwargs=NamedTuple(),
                         prefilter=nothing, trends=nothing;
                         n_chains::Int=1,
                         manifest=nothing) where {T<:AbstractFloat}
    return BayesianDSGE{T,typeof(spec),typeof(solution)}(
        theta_draws, log_posterior, param_names, priors,
        log_marginal_likelihood, method, acceptance_rate,
        ess_history, phi_schedule, spec, solution,
        state_space, n_failed_draws, n_lik_evals,
        solved_at, data, observables, measurement_error,
        solver, solver_kwargs, prefilter, trends;
        n_chains=n_chains, manifest=manifest)
end

# =============================================================================
# BayesianDSGESimulation — posterior predictive simulation with credible bands
# =============================================================================

"""
    BayesianDSGESimulation{T}

Posterior predictive simulation result with pointwise quantile bands.

# Fields
- `quantiles::Array{T,3}` — T_periods x n_vars x n_quantiles
- `point_estimate::Matrix{T}` — T_periods x n_vars (posterior median)
- `T_periods::Int` — number of simulation periods
- `variables::Vector{String}` — variable names
- `quantile_levels::Vector{T}` — quantile levels (default `[0.16, 0.5, 0.84]`, `DEFAULT_QUANTILES_MACRO`)
- `all_paths::Array{T,3}` — n_draws x T_periods x n_vars (raw draws)
- `manifest::Union{Nothing,ReproManifest}` — seed and environment recorded when
  `simulate` was called with `seed=`; `nothing` otherwise
"""
struct BayesianDSGESimulation{T<:AbstractFloat}
    quantiles::Array{T,3}
    point_estimate::Matrix{T}
    T_periods::Int
    variables::Vector{String}
    quantile_levels::Vector{T}
    all_paths::Array{T,3}
    manifest::Union{Nothing,ReproManifest}
end

# Backward-compatible 6-arg constructor; `manifest` is keyword-defaulted.
BayesianDSGESimulation{T}(quantiles, point_estimate, T_periods, variables,
                          quantile_levels, all_paths; manifest=nothing) where {T<:AbstractFloat} =
    BayesianDSGESimulation{T}(quantiles, point_estimate, T_periods, variables,
                              quantile_levels, all_paths, manifest)

# =============================================================================
# PosteriorMode — posterior mode + Laplace approximation result
# =============================================================================

"""
    PosteriorMode{T}

Posterior mode result for Bayesian DSGE estimation via gradient/Newton mode optimization.

# Fields
- `mode::Vector{T}` — posterior mode in the natural (constrained) parameter space
- `inv_hessian::Matrix{T}` — inverse Hessian of the negative log posterior at the
  mode (asymptotic posterior covariance); diagonal fallback if the Hessian is not
  positive definite
- `hessian::Matrix{T}` — Hessian of the negative log posterior at the mode
- `log_posterior::T` — log posterior (log-likelihood + log prior) at the mode
- `log_likelihood::T` — log-likelihood at the mode
- `laplace_log_ml::T` — Laplace approximation of the log marginal likelihood
  (`NaN` if the Hessian is not positive definite)
- `param_names::Vector{Symbol}` — parameter names (sorted, matching `DSGEPrior`)
- `converged::Bool` — optimizer convergence flag
- `n_iterations::Int` — optimizer iteration count
- `is_mle::Bool` — `true` when estimated by pure maximum likelihood without priors (`estimate(prob, MLE())` with `prob.priors === nothing`), controlling display labels (`#1144`)
"""
struct PosteriorMode{T<:AbstractFloat}
    mode::Vector{T}
    inv_hessian::Matrix{T}
    hessian::Matrix{T}
    log_posterior::T
    log_likelihood::T
    laplace_log_ml::T
    param_names::Vector{Symbol}
    converged::Bool
    n_iterations::Int
    is_mle::Bool

    function PosteriorMode{T}(mode, inv_hessian, hessian, log_posterior, log_likelihood,
                              laplace_log_ml, param_names, converged, n_iterations,
                              is_mle::Bool=false) where {T<:AbstractFloat}
        new{T}(mode, inv_hessian, hessian, log_posterior, log_likelihood,
               laplace_log_ml, param_names, converged, n_iterations, is_mle)
    end
end
