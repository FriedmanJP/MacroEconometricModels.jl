# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Particle filter compute kernels for Bayesian DSGE estimation.

All functions operate on pre-allocated `PFWorkspace` buffers for zero inner-loop
allocation. Provides the bootstrap particle filter and conditional SMC (Andrieu,
Doucet & Holenstein 2010).

References:
- Gordon, N. J., Salmond, D. J. & Smith, A. F. M. (1993). Novel approach to
  nonlinear/non-Gaussian Bayesian state estimation. IEE Proceedings F, 140(2), 107-113.
- Andrieu, C., Doucet, A. & Holenstein, R. (2010). Particle Markov chain Monte Carlo
  methods. Journal of the Royal Statistical Society: Series B, 72(3), 269-342.
"""


# =============================================================================
# Low-level compute kernels — zero-allocation
# =============================================================================

"""
    _pf_transition_linear!(S_new, S_old, E, G1, impact)

Propagate particles through the linear state transition:
    S_new = G1 * S_old + impact * E

Two BLAS `mul!` calls; zero allocation.
"""
function _pf_transition_linear!(S_new::Matrix{T}, S_old::Matrix{T},
                                 E::Matrix{T}, G1::Matrix{T},
                                 impact::Matrix{T}) where {T<:AbstractFloat}
    mul!(S_new, G1, S_old)
    mul!(S_new, impact, E, one(T), one(T))
    return nothing
end

"""
    _fill_kron_buffer!(buffer, V, nv)

Fill the nv^2 x N Kronecker product buffer: buffer[(i-1)*nv+j, k] = V[i,k] * V[j,k].
"""
function _fill_kron_buffer!(buffer::Matrix{T}, V::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    N = size(V, 2)
    # G-19 (#254): the @inbounds/@simd loop trusts the caller-supplied nv; verify V and the
    # buffer are large enough so a mis-sized call errors cleanly instead of corrupting memory.
    size(V, 1) >= nv || throw(DimensionMismatch("V has $(size(V,1)) rows, need >= nv=$nv"))
    size(buffer, 1) >= nv^2 || throw(DimensionMismatch("buffer has $(size(buffer,1)) rows, need >= nv^2=$(nv^2)"))
    size(buffer, 2) >= N || throw(DimensionMismatch("buffer has $(size(buffer,2)) cols, need >= $N"))
    @inbounds for i in 1:nv, j in 1:nv
        idx = (i - 1) * nv + j
        @simd for k in 1:N
            buffer[idx, k] = V[i, k] * V[j, k]
        end
    end
    return nothing
end

"""
    _fill_kron3_buffer!(buffer, V, nv)

Fill the nv^3 x N triple Kronecker product buffer:
    buffer[(i-1)*nv^2 + (j-1)*nv + l, k] = V[i,k] * V[j,k] * V[l,k].
"""
function _fill_kron3_buffer!(buffer::Matrix{T}, V::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    N = size(V, 2)
    nv2 = nv * nv
    # G-19 (#254): guard the caller-supplied nv before the @inbounds triple loop.
    size(V, 1) >= nv || throw(DimensionMismatch("V has $(size(V,1)) rows, need >= nv=$nv"))
    size(buffer, 1) >= nv2 * nv || throw(DimensionMismatch("buffer has $(size(buffer,1)) rows, need >= nv^3=$(nv2*nv)"))
    size(buffer, 2) >= N || throw(DimensionMismatch("buffer has $(size(buffer,2)) cols, need >= $N"))
    @inbounds for i in 1:nv, j in 1:nv, l in 1:nv
        idx = (i - 1) * nv2 + (j - 1) * nv + l
        @simd for k in 1:N
            buffer[idx, k] = V[i, k] * V[j, k] * V[l, k]
        end
    end
    return nothing
end

@inline _sym2_dim(nv::Int) = nv * (nv + 1) ÷ 2
@inline _sym3_dim(nv::Int) = nv * (nv + 1) * (nv + 2) ÷ 6

"""
    _fill_kron_sym2!(buffer, V, nv)

Fill the compressed symmetric 2nd-order monomial buffer (`nv*(nv+1)÷2 × N`):
`buffer[idx(i, j), k] = V[i, k] * V[j, k]` for unique pairs `1 <= i <= j <= nv`.
"""
function _fill_kron_sym2!(buffer::AbstractMatrix{T}, V::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    N = size(V, 2)
    nsym2 = _sym2_dim(nv)
    size(V, 1) >= nv || throw(DimensionMismatch("V has $(size(V,1)) rows, need >= nv=$nv"))
    size(buffer, 1) >= nsym2 || throw(DimensionMismatch("buffer has $(size(buffer,1)) rows, need >= $nsym2"))
    size(buffer, 2) >= N || throw(DimensionMismatch("buffer has $(size(buffer,2)) cols, need >= $N"))
    idx = 0
    @inbounds for i in 1:nv
        for j in i:nv
            idx += 1
            @simd for k in 1:N
                buffer[idx, k] = V[i, k] * V[j, k]
            end
        end
    end
    return nothing
end

"""
    _fill_kron_sym3!(buffer, V, nv)

Fill the compressed symmetric 3rd-order monomial buffer (`nv*(nv+1)*(nv+2)÷6 × N`):
`buffer[idx(i, j, l), k] = V[i, k] * V[j, k] * V[l, k]` for unique triples
`1 <= i <= j <= l <= nv` (~6× RAM and FLOP savings over full `nv^3 × N`).
"""
function _fill_kron_sym3!(buffer::AbstractMatrix{T}, V::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    N = size(V, 2)
    nsym3 = _sym3_dim(nv)
    size(V, 1) >= nv || throw(DimensionMismatch("V has $(size(V,1)) rows, need >= nv=$nv"))
    size(buffer, 1) >= nsym3 || throw(DimensionMismatch("buffer has $(size(buffer,1)) rows, need >= $nsym3"))
    size(buffer, 2) >= N || throw(DimensionMismatch("buffer has $(size(buffer,2)) cols, need >= $N"))
    idx = 0
    @inbounds for i in 1:nv
        for j in i:nv
            for l in j:nv
                idx += 1
                @simd for k in 1:N
                    buffer[idx, k] = V[i, k] * V[j, k] * V[l, k]
                end
            end
        end
    end
    return nothing
end

"""
    _fold_sym2_matrix(M::Matrix{T}, nv::Int) -> Matrix{T}

Fold an `nrow × nv²` Kronecker coefficient matrix onto the `nv*(nv+1)÷2` unique
symmetric monomials `1 <= i <= j <= nv`, summing columns `(i, j)` and `(j, i)`
for `i < j`. Exact regardless of whether `M` is pre-symmetrized.
"""
function _fold_sym2_matrix(M::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    nrow = size(M, 1)
    nsym2 = _sym2_dim(nv)
    out = Matrix{T}(undef, nrow, nsym2)
    idx = 0
    @inbounds for i in 1:nv
        for j in i:nv
            idx += 1
            if i == j
                c = (i - 1) * nv + i
                @simd for r in 1:nrow
                    out[r, idx] = M[r, c]
                end
            else
                c1 = (i - 1) * nv + j
                c2 = (j - 1) * nv + i
                @simd for r in 1:nrow
                    out[r, idx] = M[r, c1] + M[r, c2]
                end
            end
        end
    end
    return out
end

"""
    _fold_sym3_matrix(M::Matrix{T}, nv::Int) -> Matrix{T}

Fold an `nrow × nv³` triple-Kronecker coefficient matrix onto the
`nv*(nv+1)*(nv+2)÷6` unique symmetric monomials `1 <= i <= j <= l <= nv`,
summing all distinct index permutations of `(i, j, l)`.
"""
function _fold_sym3_matrix(M::Matrix{T}, nv::Int) where {T<:AbstractFloat}
    nrow = size(M, 1)
    nsym3 = _sym3_dim(nv)
    nv2 = nv * nv
    out = Matrix{T}(undef, nrow, nsym3)
    idx = 0
    @inbounds for i in 1:nv
        for j in i:nv
            for l in j:nv
                idx += 1
                if i == j && j == l
                    c = (i - 1) * nv2 + (i - 1) * nv + i
                    @simd for r in 1:nrow
                        out[r, idx] = M[r, c]
                    end
                elseif i == j
                    # 3 distinct permutations: (i,i,l), (i,l,i), (l,i,i)
                    c1 = (i - 1) * nv2 + (i - 1) * nv + l
                    c2 = (i - 1) * nv2 + (l - 1) * nv + i
                    c3 = (l - 1) * nv2 + (i - 1) * nv + i
                    @simd for r in 1:nrow
                        out[r, idx] = M[r, c1] + M[r, c2] + M[r, c3]
                    end
                elseif j == l
                    # 3 distinct permutations: (i,j,j), (j,i,j), (j,j,i)
                    c1 = (i - 1) * nv2 + (j - 1) * nv + j
                    c2 = (j - 1) * nv2 + (i - 1) * nv + j
                    c3 = (j - 1) * nv2 + (j - 1) * nv + i
                    @simd for r in 1:nrow
                        out[r, idx] = M[r, c1] + M[r, c2] + M[r, c3]
                    end
                else
                    # 6 distinct permutations of (i, j, l)
                    c1 = (i - 1) * nv2 + (j - 1) * nv + l
                    c2 = (i - 1) * nv2 + (l - 1) * nv + j
                    c3 = (j - 1) * nv2 + (i - 1) * nv + l
                    c4 = (j - 1) * nv2 + (l - 1) * nv + i
                    c5 = (l - 1) * nv2 + (i - 1) * nv + j
                    c6 = (l - 1) * nv2 + (j - 1) * nv + i
                    @simd for r in 1:nrow
                        out[r, idx] = M[r, c1] + M[r, c2] + M[r, c3] + M[r, c4] + M[r, c5] + M[r, c6]
                    end
                end
            end
        end
    end
    return out
end

struct _SymNonlinearCoeffs{T<:AbstractFloat}
    hxx_sym::Union{Nothing, Matrix{T}}
    gxx_sym::Union{Nothing, Matrix{T}}
    hxxx_sym::Union{Nothing, Matrix{T}}
    gxxx_sym::Union{Nothing, Matrix{T}}
end

function _build_sym_nl_coeffs(nlss::NonlinearStateSpace{T}) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    hxx_s = (nlss.order >= 2 && nlss.hxx !== nothing && nv > 0) ? _fold_sym2_matrix(nlss.hxx, nv) : nothing
    gxx_s = (nlss.order >= 2 && nlss.gxx !== nothing && nv > 0) ? _fold_sym2_matrix(nlss.gxx, nv) : nothing
    hxxx_s = (nlss.order >= 3 && nlss.hxxx !== nothing && nv > 0) ? _fold_sym3_matrix(nlss.hxxx, nv) : nothing
    gxxx_s = (nlss.order >= 3 && nlss.gxxx !== nothing && nv > 0) ? _fold_sym3_matrix(nlss.gxxx, nv) : nothing
    return _SymNonlinearCoeffs{T}(hxx_s, gxx_s, hxxx_s, gxxx_s)
end

# Lazily allocate or reuse CSMC trajectory & ancestor history buffers inside PFWorkspace
function _ensure_csmc_history!(ws::PFWorkspace{T}, n_states::Int, N::Int,
                               T_obs::Int) where {T<:AbstractFloat}
    if ws.csmc_particles_hist === nothing || size(ws.csmc_particles_hist) != (n_states, N, T_obs)
        ws.csmc_particles_hist = Array{T,3}(undef, n_states, N, T_obs)
    end
    if ws.csmc_ancestors_hist === nothing || size(ws.csmc_ancestors_hist) != (N, T_obs)
        ws.csmc_ancestors_hist = Matrix{Int}(undef, N, T_obs)
    end
    return ws.csmc_particles_hist, ws.csmc_ancestors_hist
end

"""
    _pf_log_weights!(log_w, innovations, tmp_obs, S, y_t, Z, d, H_inv, log_det_H)

Compute log importance weights for all N particles under Gaussian observation model:
    log w_k = -0.5 * (inn_k' * H_inv * inn_k + log_det_H)
where inn_k = y_t - Z * s_k - d.

Zero allocation: uses pre-allocated `innovations` and `tmp_obs` buffers.
"""
function _pf_log_weights!(log_w::Vector{T}, innovations::Matrix{T},
                           tmp_obs::Matrix{T}, S::Matrix{T},
                           y_t::AbstractVector{T}, Z::Matrix{T},
                           d::Vector{T}, H_inv::Matrix{T},
                           log_det_H::T) where {T<:AbstractFloat}
    n_obs = length(y_t)
    N = size(S, 2)

    # innovations = y_t .- d (broadcast into each column), then subtract Z * S
    @inbounds for k in 1:N
        @simd for i in 1:n_obs
            innovations[i, k] = y_t[i] - d[i]
        end
    end
    # innovations -= Z * S
    mul!(innovations, Z, S, -one(T), one(T))

    # tmp_obs = H_inv * innovations
    mul!(tmp_obs, H_inv, innovations)

    # log_w[k] = -0.5 * (n_obs*log(2*pi) + log_det_H + inn' H_inv inn)
    half = T(0.5)
    log2pi_const = T(n_obs) * T(log(2 * T(pi)))
    @inbounds for k in 1:N
        dot_val = zero(T)
        @simd for i in 1:n_obs
            dot_val += innovations[i, k] * tmp_obs[i, k]
        end
        log_w[k] = -half * (log2pi_const + log_det_H + dot_val)
    end
    return nothing
end

"""
    _logsumexp(x::AbstractVector{T}) where {T}

Numerically stable log-sum-exp: log(sum(exp(x_i))).
"""
function _logsumexp(x::AbstractVector{T}) where {T<:AbstractFloat}
    m = maximum(x)
    isinf(m) && return m
    s = zero(T)
    @inbounds @simd for i in eachindex(x)
        s += exp(x[i] - m)
    end
    return m + log(s)
end

"""
    _normalize_log_weights!(weights, log_weights)

In-place normalize: weights[i] = exp(log_weights[i] - logsumexp(log_weights)).
"""
function _normalize_log_weights!(weights::Vector{T}, log_weights::Vector{T}) where {T<:AbstractFloat}
    lse = _logsumexp(log_weights)
    @inbounds @simd for i in eachindex(weights)
        weights[i] = exp(log_weights[i] - lse)
    end
    return nothing
end

"""
    _pf_increment!(ws::PFWorkspace) -> T

Unbiased incremental log-likelihood factor under adaptive resampling. `ws.cumweights` holds
the fresh per-particle observation log-densities `log g_t` (written by `_pf_log_weights!`);
fold them into the running unnormalized cumulative log-weights `ws.log_weights` and return the
ratio-form increment `logsumexp(L_t) - logsumexp(L_{t-1})`. The plain `logsumexp(log g_t)-log N`
increment is unbiased only when the incoming weights are uniform (a resample happened last
step); when adaptive resampling skips a step the carried non-uniform weights must be kept, not
overwritten (audit R-... / #128). After a resample the caller resets `ws.log_weights` to
`-log N`, so `lse_prev = 0` here. The caller normalizes `ws.weights` for the ESS test.
"""
function _pf_increment!(ws::PFWorkspace{T}) where {T<:AbstractFloat}
    lse_prev = _logsumexp(ws.log_weights)
    ws.log_weights .+= ws.cumweights
    return _logsumexp(ws.log_weights) - lse_prev
end

"""
    _systematic_resample!(ancestors, weights, cumweights, N, rng)

O(N) systematic resampling into pre-allocated `ancestors` vector.
"""
function _systematic_resample!(ancestors::Vector{Int}, weights::Vector{T},
                                cumweights::Vector{T}, N::Int,
                                rng::AbstractRNG) where {T<:AbstractFloat}
    cumsum!(cumweights, weights)
    # Fix potential floating-point overshoot
    cumweights[N] = one(T)

    u = rand(rng, T) / N
    j = 1
    @inbounds for i in 1:N
        target = u + T(i - 1) / N
        while j < N && cumweights[j] < target
            j += 1
        end
        ancestors[i] = j
    end
    return nothing
end

"""
    _resample_particles!(S_new, S_old, ancestors)

Copy columns of S_old into S_new according to ancestor indices.
"""
function _resample_particles!(S_new::Matrix{T}, S_old::Matrix{T},
                               ancestors::Vector{Int}) where {T<:AbstractFloat}
    n_states = size(S_old, 1)
    N = length(ancestors)
    @inbounds for i in 1:N
        a = ancestors[i]
        @simd for s in 1:n_states
            S_new[s, i] = S_old[s, a]
        end
    end
    return nothing
end

"""
    _pf_initialize_stationary!(ws, ss)

Initialize particles from the stationary distribution of the linear state space.
Computes P0 = solve_lyapunov(G1, impact) when all `|eig(G1)| < 1`, takes Cholesky
factor L, and draws particles[:, i] = L * randn(n_states). For unit roots
(`|eig(G1)| ≥ 1 - 1e-6`) uses `_diffuse_initial_covariance` (κ = 1e6 on the
nonstationary subspace), never a silent 10*I; non-stability errors propagate.
"""
function _pf_initialize_stationary!(ws::PFWorkspace{T},
                                     ss::DSGEStateSpace{T};
                                     rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    n_states = size(ws.particles, 1)
    N = size(ws.particles, 2)

    RQR = ss.impact * ss.Q * ss.impact'
    P0 = if maximum(abs, eigvals(ss.G1)) >= one(T) - T(1e-6)
        _diffuse_initial_covariance(ss.G1, RQR)
    else
        _dlyap(ss.G1, RQR)
    end

    # Ensure symmetry and positive definiteness
    P0 = (P0 + P0') / 2
    C = cholesky(Hermitian(P0); check=false)
    if !issuccess(C)
        P0 += T(1e-6) * I
        C = cholesky(Hermitian(P0))
    end
    L = C.L

    # Draw particles: each column is L * randn(n_states)
    randn!(rng, ws.particles)
    # In-place: particles = L * particles
    # Use particles_new as temp, then swap back
    mul!(ws.particles_new, L, ws.particles)
    copyto!(ws.particles, ws.particles_new)

    # Initialize weights uniformly
    inv_N = one(T) / N
    fill!(ws.weights, inv_N)
    fill!(ws.log_weights, -log(T(N)))

    return nothing
end

# =============================================================================
# Bootstrap Particle Filter
# =============================================================================

"""
    _bootstrap_particle_filter!(ws, ss, data, T_obs; threshold=0.5, rng=Random.default_rng(), store_trajectory=false)

Bootstrap particle filter (Gordon, Salmond & Smith 1993) for linear state space.

Returns the log marginal likelihood estimate: sum_t log(1/N * sum_k w_k).

Arguments:
- `ws` — pre-allocated `PFWorkspace`
- `ss` — `DSGEStateSpace` with transition/observation matrices
- `data` — n_obs x T_obs data matrix
- `T_obs` — number of time periods
- `threshold` — ESS threshold for resampling (fraction of N)
- `rng` — random number generator
- `store_trajectory` — if true, store reference trajectory for CSMC
"""
function _bootstrap_particle_filter!(ws::PFWorkspace{T}, ss::DSGEStateSpace{T},
                                      data::Matrix{T}, T_obs::Int;
                                      threshold::Real=0.5,
                                      rng::AbstractRNG=Random.default_rng(),
                                      store_trajectory::Bool=false) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_obs = size(data, 1)
    log_N = log(T(N))
    inv_N = one(T) / N

    # Initialize from stationary distribution
    _pf_initialize_stationary!(ws, ss; rng=rng)

    log_lik = zero(T)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate: particles_new = G1 * particles + impact * shocks
        _pf_transition_linear!(ws.particles_new, ws.particles, ws.shocks,
                                ss.G1, ss.impact)

        # Swap: particles <-> particles_new
        ws.particles, ws.particles_new = ws.particles_new, ws.particles

        # Compute log weights
        y_t = @view data[:, t]
        # Fresh observation log-densities into the cumweights scratch (do NOT overwrite the
        # carried non-uniform weights — #128); cumweights is free until resampling.
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,
                          ws.particles, y_t, ss.Z, ss.d, ss.H_inv, ss.log_det_H)

        # Accumulate log-likelihood: log(1/N * sum_k exp(log_w_k))
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling
        ess = zero(T)
        @simd for k in 1:N
            ess += ws.weights[k] * ws.weights[k]
        end
        ess = one(T) / ess

        if ess < threshold * N
            _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
            _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
            # Swap back
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
            fill!(ws.weights, inv_N)
            fill!(ws.log_weights, -log_N)
        end

        # Store trajectory if requested (for CSMC initialization)
        if store_trajectory && ws.reference_trajectory !== nothing
            # Pick reference particle (particle N by convention for CSMC)
            @simd for s in 1:size(ws.particles, 1)
                ws.reference_trajectory[s, t] = ws.particles[s, N]
            end
        end
    end

    return log_lik
end

# =============================================================================
# Conditional SMC (Andrieu, Doucet & Holenstein 2010)
# =============================================================================

"""
    _conditional_smc!(ws, ss, data, T_obs; threshold=0.5, rng=Random.default_rng())

Conditional Sequential Monte Carlo (CSMC) for particle Gibbs.

Same as bootstrap PF but particle N is forced to follow the reference trajectory
`ws.reference_trajectory`. After filtering, a new reference trajectory is sampled
from the particle cloud via backward sampling.

Requirements:
- `ws.reference_trajectory` must be set (n_states x T_obs) before calling.

Returns log marginal likelihood estimate.
"""
function _conditional_smc!(ws::PFWorkspace{T}, ss::DSGEStateSpace{T},
                            data::Matrix{T}, T_obs::Int;
                            threshold::Real=0.5,
                            rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_obs = size(data, 1)
    n_states = size(ws.particles, 1)
    log_N = log(T(N))
    inv_N = one(T) / N

    ws.reference_trajectory !== nothing || throw(ArgumentError(
        "reference_trajectory must be set before calling _conditional_smc!"))
    size(ws.reference_trajectory, 2) >= T_obs || throw(ArgumentError(
        "reference_trajectory must have at least T_obs=$T_obs columns"))

    # Initialize from stationary distribution
    _pf_initialize_stationary!(ws, ss; rng=rng)

    # Full trajectory & ancestor history for exact CSMC backward tracing (reused across calls)
    particles_hist, ancestors_hist = _ensure_csmc_history!(ws, n_states, N, T_obs)

    log_lik = zero(T)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate: particles_new = G1 * particles + impact * shocks
        _pf_transition_linear!(ws.particles_new, ws.particles, ws.shocks,
                                ss.G1, ss.impact)

        # Swap
        ws.particles, ws.particles_new = ws.particles_new, ws.particles

        # --- CSMC: force particle N to reference trajectory ---
        @simd for s in 1:n_states
            ws.particles[s, N] = ws.reference_trajectory[s, t]
        end

        # Record particles at time t BEFORE end-of-step resampling
        for k in 1:N
            @simd for s in 1:n_states
                particles_hist[s, k, t] = ws.particles[s, k]
            end
        end

        # Compute log weights
        y_t = @view data[:, t]
        # Fresh observation log-densities into the cumweights scratch (#128).
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,
                          ws.particles, y_t, ss.Z, ss.d, ss.H_inv, ss.log_det_H)

        # Accumulate log-likelihood
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling (skip at final step T_obs so terminal weights align with particles_hist[:,:,T_obs])
        if t < T_obs
            ess = zero(T)
            @simd for k in 1:N
                ess += ws.weights[k] * ws.weights[k]
            end
            ess = one(T) / ess

            if ess < threshold * N
                _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)

                # CSMC: ensure particle N always survives resampling
                ws.ancestors[N] = N

                for k in 1:N
                    ancestors_hist[k, t + 1] = ws.ancestors[k]
                end

                _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
                ws.particles, ws.particles_new = ws.particles_new, ws.particles
                fill!(ws.weights, inv_N)
                fill!(ws.log_weights, -log_N)
            else
                for k in 1:N
                    ancestors_hist[k, t + 1] = k
                end
            end
        end
    end

    # Sample new reference trajectory from final particle cloud and trace full lineage 1:T_obs (#950)
    u = rand(rng, T)
    cumw = zero(T)
    chosen = N  # default to last particle (reference)
    @inbounds for k in 1:N
        cumw += ws.weights[k]
        if cumw >= u
            chosen = k
            break
        end
    end

    idx = chosen
    @inbounds for t in T_obs:-1:1
        @simd for s in 1:n_states
            ws.reference_trajectory[s, t] = particles_hist[s, idx, t]
        end
        if ws.reference_ancestors !== nothing && t <= length(ws.reference_ancestors)
            ws.reference_ancestors[t] = idx
        end
        if t > 1
            idx = ancestors_hist[idx, t]
        end
    end

    return log_lik
end

# =============================================================================
# Nonlinear particle filter — pruned state transitions (Kim et al. 2008,
# Andreasen, Fernandez-Villaverde & Rubio-Ramirez 2018)
# =============================================================================

"""
    _fill_kron_cross_buffer!(buffer, V1, V2, nv)

Fill the nv^2 x N cross-Kronecker buffer: buffer[(i-1)*nv+j, k] = V1[i,k] * V2[j,k].
Used for kron(vf, vs) in 3rd-order pruning.
"""
function _fill_kron_cross_buffer!(buffer::Matrix{T}, V1::Matrix{T}, V2::Matrix{T},
                                    nv::Int) where {T<:AbstractFloat}
    N = size(V1, 2)
    @inbounds for i in 1:nv, j in 1:nv
        idx = (i - 1) * nv + j
        @simd for k in 1:N
            buffer[idx, k] = V1[i, k] * V2[j, k]
        end
    end
    return nothing
end

"""
    _pf_initialize_nonlinear!(ws, nlss; rng)

Initialize particles for nonlinear state space (perturbation solution).

Uses the first-order Lyapunov equation P0 = solve_lyapunov(hx_state, eta_x) to set
the initial dispersion of first-order state particles. Second/third-order corrections
are initialized to zero (at steady state).

The full endogenous vector is assembled from states + controls for observation.
"""
function _pf_initialize_nonlinear!(ws::PFWorkspace{T},
                                     nlss::NonlinearStateSpace{T};
                                     rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    N = size(ws.particles, 2)

    # Extract first-order blocks
    hx_state = nx > 0 ? nlss.hx[:, 1:nx] : zeros(T, 0, 0)
    eta_x = nx > 0 ? nlss.hx[:, nx+1:nv] : zeros(T, 0, n_eps)
    gx_state = ny > 0 ? nlss.gx[:, 1:nx] : zeros(T, 0, nx)

    # Compute P0 from first-order Lyapunov equation (diffuse for unit roots; nx==0 → 0×0).
    RQR_x = eta_x * eta_x'
    P0 = if nx == 0
        zeros(T, 0, 0)
    elseif maximum(abs, eigvals(hx_state)) >= one(T) - T(1e-6)
        _diffuse_initial_covariance(hx_state, RQR_x)
    else
        solve_lyapunov(hx_state, eta_x)
    end
    P0 = (P0 + P0') / 2
    C = cholesky(Hermitian(P0); check=false)
    if !issuccess(C)
        P0 += T(1e-6) * I
        C = cholesky(Hermitian(P0))
    end
    L = C.L

    # Draw first-order state particles: particles_fo[:, k] = L * randn(nx)
    randn!(rng, ws.particles_fo)
    temp = L * ws.particles_fo  # single allocation at init (not hot loop)
    copyto!(ws.particles_fo, temp)

    # Initialize second-order correction to zero (if allocated)
    if ws.particles_so !== nothing
        fill!(ws.particles_so, zero(T))
    end

    # Initialize third-order correction to zero (if allocated)
    if ws.particles_to !== nothing
        fill!(ws.particles_to, zero(T))
    end

    # Assemble initial full endogenous vector (and replicate across any observation lag blocks; #1130)
    # States at state_indices, controls (gx_state * xf) at control_indices
    n_endog = nx + ny
    fill!(ws.particles, zero(T))
    @inbounds for k in 1:N
        for (si_idx, si) in enumerate(nlss.state_indices)
            ws.particles[si, k] = ws.particles_fo[si_idx, k]
        end
    end
    if ny > 0
        # controls = gx_state * particles_fo (first-order, no shocks at init)
        ctrl = gx_state * ws.particles_fo  # single allocation at init
        @inbounds for k in 1:N
            for (ci_idx, ci) in enumerate(nlss.control_indices)
                ws.particles[ci, k] = ctrl[ci_idx, k]
            end
        end
    end
    n_tot = size(ws.particles, 1)
    if n_endog > 0 && n_tot > n_endog && n_tot % n_endog == 0
        n_blocks = div(n_tot, n_endog)
        @inbounds for blk in 2:n_blocks
            off = (blk - 1) * n_endog
            for k in 1:N
                @simd for i in 1:n_endog
                    ws.particles[off + i, k] = ws.particles[i, k]
                end
            end
        end
    end

    # Initialize weights uniformly
    inv_N = one(T) / N
    fill!(ws.weights, inv_N)
    fill!(ws.log_weights, -log(T(N)))

    return nothing
end

"""
    _pf_transition_pruned!(ws, nlss)

Propagate all N particles through the pruned nonlinear transition.

Order 1: standard linear first-order transition.
Order 2: Kim et al. (2008) pruning — tracks xf (1st-order) and xs (2nd-order correction).
Order 3: Andreasen et al. (2018) — additionally tracks xt (3rd-order correction).

After transition, assembles the full endogenous vector (states + controls) into
`ws.particles` for use by `_pf_log_weights!`.

Zero allocation in hot loop (all computation uses pre-allocated workspace buffers).
"""
function _pf_transition_pruned!(ws::PFWorkspace{T},
                                  nlss::NonlinearStateSpace{T};
                                  sym_coeffs::Union{Nothing,_SymNonlinearCoeffs{T}}=nothing) where {T<:AbstractFloat}
    nx = length(nlss.state_indices)
    ny = length(nlss.control_indices)
    n_endog = nx + ny
    n_eps = size(nlss.eta, 2)
    nv = nx + n_eps
    N = size(ws.particles_fo, 2)

    # Extract policy function sub-matrices (views, no allocation)
    hx_state = @view nlss.hx[:, 1:nx]       # nx x nx
    eta_x = @view nlss.hx[:, nx+1:nv]       # nx x n_eps
    gx_state = @view nlss.gx[:, 1:nx]       # ny x nx
    eta_y = @view nlss.gx[:, nx+1:nv]       # ny x n_eps

    # --- First-order state: XF_new = hx_state * XF_old + eta_x * E ---
    # Store XF_new in transition_scratch[1:nx, :]
    xf_new = @view ws.transition_scratch[1:nx, :]
    if nx > 0
        mul!(xf_new, hx_state, ws.particles_fo)
        mul!(xf_new, eta_x, ws.shocks, one(T), one(T))
    end

    # --- Controls (evaluated on LAGGED components XF_old, XS_old, XT_old + current shock E; S-01 / #949) ---
    # Compute controls BEFORE overwriting ws.particles_fo / particles_so / particles_to, reusing
    # the augmented_buffer and compressed symmetric Kronecker buffers built from lagged states.
    ctrl = ny > 0 ? (@view ws.particles_new[1:ny, :]) : nothing
    if ny > 0
        if nx > 0
            mul!(ctrl, gx_state, ws.particles_fo)
            mul!(ctrl, eta_y, ws.shocks, one(T), one(T))
        else
            mul!(ctrl, eta_y, ws.shocks)
        end
    end

    if nlss.order >= 2
        sc = sym_coeffs === nothing ? _build_sym_nl_coeffs(nlss) : sym_coeffs
        nsym2 = _sym2_dim(nv)
        # --- Build augmented vector V = [XF_old; E] and compressed sym2 monomials ---
        kb2 = nothing
        if ws.augmented_buffer !== nothing && ws.kron_buffer !== nothing
            @inbounds for k in 1:N
                @simd for i in 1:nx
                    ws.augmented_buffer[i, k] = ws.particles_fo[i, k]
                end
                @simd for i in 1:n_eps
                    ws.augmented_buffer[nx + i, k] = ws.shocks[i, k]
                end
            end
            kb2 = size(ws.kron_buffer, 1) == nsym2 ? ws.kron_buffer :
                  (@view ws.kron_buffer[1:nsym2, :])
            _fill_kron_sym2!(kb2, ws.augmented_buffer, nv)
        end

        # --- Second-order state: XS_new = hx_state * XS_old + 0.5 * Hxx_sym * kron_sym2 + 0.5 * hσσ ---
        xs_new = @view ws.transition_scratch[nx+1:2*nx, :]
        if nx > 0 && ws.particles_so !== nothing
            mul!(xs_new, hx_state, ws.particles_so)
            if sc.hxx_sym !== nothing && kb2 !== nothing
                mul!(xs_new, sc.hxx_sym, kb2, T(0.5), one(T))
            end
            if nlss.hsigmasigma !== nothing
                @inbounds for k in 1:N
                    @simd for i in 1:nx
                        xs_new[i, k] += T(0.5) * nlss.hsigmasigma[i]
                    end
                end
            end
        end

        # --- Second-order controls on lagged XS_old and sym2(vf_old) ---
        if ny > 0
            if nx > 0 && ws.particles_so !== nothing
                mul!(ctrl, gx_state, ws.particles_so, one(T), one(T))
            end
            if sc.gxx_sym !== nothing && kb2 !== nothing
                mul!(ctrl, sc.gxx_sym, kb2, T(0.5), one(T))
            end
            if nlss.gsigmasigma !== nothing
                @inbounds for k in 1:N
                    @simd for i in 1:ny
                        ctrl[i, k] += T(0.5) * nlss.gsigmasigma[i]
                    end
                end
            end
        end

        if nlss.order >= 3 && ws.particles_to !== nothing
            nsym3 = _sym3_dim(nv)
            # --- 3rd-order: compute kron(vf_old, vs_old) and compressed sym3(vf_old) ---
            if ws.kron_cross_buffer !== nothing && ws.augmented_buffer !== nothing && ws.particles_so !== nothing
                @inbounds for i in 1:nv, j in 1:nv
                    idx = (i - 1) * nv + j
                    @simd for k in 1:N
                        vf_i = ws.augmented_buffer[i, k]
                        vs_j = j <= nx ? ws.particles_so[j, k] : zero(T)
                        ws.kron_cross_buffer[idx, k] = vf_i * vs_j
                    end
                end
            end
            kb3 = nothing
            if ws.kron3_buffer !== nothing && ws.augmented_buffer !== nothing
                kb3 = size(ws.kron3_buffer, 1) == nsym3 ? ws.kron3_buffer :
                      (@view ws.kron3_buffer[1:nsym3, :])
                _fill_kron_sym3!(kb3, ws.augmented_buffer, nv)
            end

            # --- 3rd-order state: XT_new ---
            xt_new = @view ws.transition_scratch[2*nx+1:3*nx, :]
            if nx > 0
                mul!(xt_new, hx_state, ws.particles_to)
                if nlss.hxx !== nothing && ws.kron_cross_buffer !== nothing
                    mul!(xt_new, nlss.hxx, ws.kron_cross_buffer, one(T), one(T))
                end
                if sc.hxxx_sym !== nothing && kb3 !== nothing
                    mul!(xt_new, sc.hxxx_sym, kb3, one(T) / T(6), one(T))
                end
                if nlss.hsigmax !== nothing && ws.augmented_buffer !== nothing
                    mul!(xt_new, nlss.hsigmax, ws.augmented_buffer, T(0.5), one(T))
                end
                if nlss.hsigmasigmasigma !== nothing
                    @inbounds for k in 1:N
                        @simd for i in 1:nx
                            xt_new[i, k] += nlss.hsigmasigmasigma[i] / T(6)
                        end
                    end
                end
            end

            # --- 3rd-order controls on lagged (XT_old, XS_old, VF_old) ---
            if ny > 0
                if nx > 0
                    mul!(ctrl, gx_state, ws.particles_to, one(T), one(T))
                end
                if nlss.gxx !== nothing && ws.kron_cross_buffer !== nothing
                    mul!(ctrl, nlss.gxx, ws.kron_cross_buffer, one(T), one(T))
                end
                if sc.gxxx_sym !== nothing && kb3 !== nothing
                    mul!(ctrl, sc.gxxx_sym, kb3, one(T) / T(6), one(T))
                end
                if nlss.gsigmax !== nothing && ws.augmented_buffer !== nothing
                    mul!(ctrl, nlss.gsigmax, ws.augmented_buffer, T(0.5), one(T))
                end
                if nlss.gsigmasigmasigma !== nothing
                    @inbounds for k in 1:N
                        @simd for i in 1:ny
                            ctrl[i, k] += nlss.gsigmasigmasigma[i] / T(6)
                        end
                    end
                end
            end

            # Commit 3rd-order pruned state AFTER controls used lagged particles_to
            nx > 0 && copyto!(ws.particles_to, xt_new)
        end

        # Commit 2nd-order pruned state AFTER controls used lagged particles_so
        nx > 0 && ws.particles_so !== nothing && copyto!(ws.particles_so, xs_new)
    end

    # Commit 1st-order pruned state AFTER controls used lagged particles_fo
    nx > 0 && copyto!(ws.particles_fo, xf_new)

    # Shift observation-lag blocks [y_t; y_{t-1}; ...] before writing new period-t values (#1130)
    n_tot = size(ws.particles, 1)
    if n_endog > 0 && n_tot > n_endog && n_tot % n_endog == 0
        n_blocks = div(n_tot, n_endog)
        @inbounds for blk in (n_blocks - 1):-1:1
            src_off = (blk - 1) * n_endog
            dst_off = blk * n_endog
            for k in 1:N
                @simd for i in 1:n_endog
                    ws.particles[dst_off + i, k] = ws.particles[src_off + i, k]
                end
            end
        end
    end

    # --- Assemble full endogenous vector (updated states + controls) into ws.particles ---
    @inbounds for k in 1:N
        for (si_idx, si) in enumerate(nlss.state_indices)
            x_total = ws.particles_fo[si_idx, k]  # xf_new
            if nlss.order >= 2 && ws.particles_so !== nothing
                x_total += ws.particles_so[si_idx, k]
            end
            if nlss.order >= 3 && ws.particles_to !== nothing
                x_total += ws.particles_to[si_idx, k]
            end
            ws.particles[si, k] = x_total
        end
    end

    if ny > 0
        @inbounds for k in 1:N
            for (ci_idx, ci) in enumerate(nlss.control_indices)
                ws.particles[ci, k] = ctrl[ci_idx, k]
            end
        end
    end

    return nothing
end

"""
    _pf_resample_pruned!(ws, N, nx, order)

Resample pruned state components (particles_fo, particles_so, particles_to)
alongside the main particles using the same ancestor indices.

Uses `particles_new[1:nx, :]` as scratch buffer — zero allocation.
"""
function _pf_resample_pruned!(ws::PFWorkspace{T}, N::Int, nx::Int,
                                order::Int) where {T<:AbstractFloat}
    # Resample particles_fo
    @inbounds for k in 1:N
        a = ws.ancestors[k]
        @simd for i in 1:nx
            ws.particles_new[i, k] = ws.particles_fo[i, a]
        end
    end
    @inbounds for k in 1:N
        @simd for i in 1:nx
            ws.particles_fo[i, k] = ws.particles_new[i, k]
        end
    end

    # Resample particles_so
    if order >= 2 && ws.particles_so !== nothing
        @inbounds for k in 1:N
            a = ws.ancestors[k]
            @simd for i in 1:nx
                ws.particles_new[i, k] = ws.particles_so[i, a]
            end
        end
        @inbounds for k in 1:N
            @simd for i in 1:nx
                ws.particles_so[i, k] = ws.particles_new[i, k]
            end
        end
    end

    # Resample particles_to
    if order >= 3 && ws.particles_to !== nothing
        @inbounds for k in 1:N
            a = ws.ancestors[k]
            @simd for i in 1:nx
                ws.particles_new[i, k] = ws.particles_to[i, a]
            end
        end
        @inbounds for k in 1:N
            @simd for i in 1:nx
                ws.particles_to[i, k] = ws.particles_new[i, k]
            end
        end
    end

    return nothing
end

# =============================================================================
# Bootstrap Particle Filter — Nonlinear (pruned perturbation)
# =============================================================================

"""
    _bootstrap_particle_filter!(ws, nlss::NonlinearStateSpace, data, T_obs; ...)

Bootstrap particle filter for nonlinear state space (perturbation solutions).

Uses Kim et al. (2008) pruned state transitions for order 2 and Andreasen,
Fernandez-Villaverde & Rubio-Ramirez (2018) for order 3, avoiding the explosive
paths that arise from naive higher-order simulation.

Returns log marginal likelihood estimate.
"""
function _bootstrap_particle_filter!(ws::PFWorkspace{T}, nlss::NonlinearStateSpace{T},
                                       data::Matrix{T}, T_obs::Int;
                                       threshold::Real=0.5,
                                       rng::AbstractRNG=Random.default_rng(),
                                       store_trajectory::Bool=false) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_obs = size(data, 1)
    n_endog = size(ws.particles, 1)
    nx = length(nlss.state_indices)
    log_N = log(T(N))
    inv_N = one(T) / N

    # Initialize from first-order stationary distribution
    _pf_initialize_nonlinear!(ws, nlss; rng=rng)
    sym_coeffs = _build_sym_nl_coeffs(nlss)

    log_lik = zero(T)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate through pruned nonlinear transition (compressed symmetric Kronecker)
        _pf_transition_pruned!(ws, nlss; sym_coeffs=sym_coeffs)

        # Compute log weights using full endogenous particles
        y_t = @view data[:, t]
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,   # scratch, not overwrite (#128)
                          ws.particles, y_t, nlss.Z, nlss.d, nlss.H_inv, nlss.log_det_H)

        # Accumulate log-likelihood
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling
        ess = zero(T)
        @simd for k in 1:N
            ess += ws.weights[k] * ws.weights[k]
        end
        ess = one(T) / ess

        if ess < threshold * N
            _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
            # Resample main particles
            _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
            # Resample pruned components
            _pf_resample_pruned!(ws, N, nx, nlss.order)
            fill!(ws.weights, inv_N)
            fill!(ws.log_weights, -log_N)
        end

        # Store trajectory if requested (for CSMC initialization)
        if store_trajectory && ws.reference_trajectory !== nothing
            @simd for s in 1:n_endog
                ws.reference_trajectory[s, t] = ws.particles[s, N]
            end
        end
    end

    return log_lik
end

# =============================================================================
# Conditional SMC — Nonlinear (pruned perturbation)
# =============================================================================

"""
    _conditional_smc!(ws, nlss::NonlinearStateSpace, data, T_obs; ...)

Conditional SMC for nonlinear state space (particle Gibbs with pruned transitions).

Same as bootstrap PF but particle N is forced to follow the reference trajectory.
Reference trajectory stores the full endogenous vector; pruned components for the
reference particle are approximated (xf = total state, xs = 0, xt = 0).

Returns log marginal likelihood estimate.
"""
function _conditional_smc!(ws::PFWorkspace{T}, nlss::NonlinearStateSpace{T},
                             data::Matrix{T}, T_obs::Int;
                             threshold::Real=0.5,
                             rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_obs = size(data, 1)
    n_endog = size(ws.particles, 1)
    nx = length(nlss.state_indices)
    log_N = log(T(N))
    inv_N = one(T) / N

    ws.reference_trajectory !== nothing || throw(ArgumentError(
        "reference_trajectory must be set before calling _conditional_smc!"))
    size(ws.reference_trajectory, 2) >= T_obs || throw(ArgumentError(
        "reference_trajectory must have at least T_obs=$T_obs columns"))

    # Initialize from first-order stationary distribution
    _pf_initialize_nonlinear!(ws, nlss; rng=rng)
    sym_coeffs = _build_sym_nl_coeffs(nlss)

    # Full trajectory & ancestor history for exact CSMC backward tracing (reused across calls)
    particles_hist, ancestors_hist = _ensure_csmc_history!(ws, n_endog, N, T_obs)

    log_lik = zero(T)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate through pruned nonlinear transition (compressed symmetric Kronecker)
        _pf_transition_pruned!(ws, nlss; sym_coeffs=sym_coeffs)

        # --- CSMC: force particle N to reference trajectory ---
        @simd for s in 1:n_endog
            ws.particles[s, N] = ws.reference_trajectory[s, t]
        end
        # Approximate pruned components for reference particle:
        # xf = total state from reference, xs = 0, xt = 0
        for (si_idx, si) in enumerate(nlss.state_indices)
            ws.particles_fo[si_idx, N] = ws.reference_trajectory[si, t]
        end
        if ws.particles_so !== nothing
            @simd for i in 1:nx
                ws.particles_so[i, N] = zero(T)
            end
        end
        if ws.particles_to !== nothing
            @simd for i in 1:nx
                ws.particles_to[i, N] = zero(T)
            end
        end

        # Record particles at time t BEFORE end-of-step resampling
        for k in 1:N
            @simd for s in 1:n_endog
                particles_hist[s, k, t] = ws.particles[s, k]
            end
        end

        # Compute log weights
        y_t = @view data[:, t]
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,   # scratch, not overwrite (#128)
                          ws.particles, y_t, nlss.Z, nlss.d, nlss.H_inv, nlss.log_det_H)

        # Accumulate log-likelihood
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling (skip at final step T_obs so terminal weights align with particles_hist[:,:,T_obs])
        if t < T_obs
            ess = zero(T)
            @simd for k in 1:N
                ess += ws.weights[k] * ws.weights[k]
            end
            ess = one(T) / ess

            if ess < threshold * N
                _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
                # CSMC: ensure particle N always survives
                ws.ancestors[N] = N
                for k in 1:N
                    ancestors_hist[k, t + 1] = ws.ancestors[k]
                end
                # Resample main particles
                _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
                ws.particles, ws.particles_new = ws.particles_new, ws.particles
                # Resample pruned components
                _pf_resample_pruned!(ws, N, nx, nlss.order)
                fill!(ws.weights, inv_N)
                fill!(ws.log_weights, -log_N)
            else
                for k in 1:N
                    ancestors_hist[k, t + 1] = k
                end
            end
        end
    end

    # Sample new reference trajectory from final particle cloud and trace full lineage 1:T_obs (#950)
    u = rand(rng, T)
    cumw = zero(T)
    chosen = N
    @inbounds for k in 1:N
        cumw += ws.weights[k]
        if cumw >= u
            chosen = k
            break
        end
    end
    idx = chosen
    @inbounds for t in T_obs:-1:1
        @simd for s in 1:n_endog
            ws.reference_trajectory[s, t] = particles_hist[s, idx, t]
        end
        if ws.reference_ancestors !== nothing && t <= length(ws.reference_ancestors)
            ws.reference_ancestors[t] = idx
        end
        if t > 1
            idx = ancestors_hist[idx, t]
        end
    end

    return log_lik
end

# ─────────────────────────────────────────────────────────────────────────────
# Projection / PFI particle filter kernels
# ─────────────────────────────────────────────────────────────────────────────

"""
    _pf_transition_projection!(ws, pss)

Propagate N particles through a global nonlinear Chebyshev policy function.
Zero-allocation: all buffers pre-allocated in ws.

Algorithm:
1. Extract states from particles → scale to [-1,1]
2. Evaluate Chebyshev basis for all N particles (3D buffer, 1D recurrence per dimension)
3. Policy multiply: mul!(proj_policy, coefficients, basis) — BLAS Level 3
4. Assemble particles = policy + steady_state + impact * shocks, clamp states
"""
function _pf_transition_projection!(ws::PFWorkspace{T},
                                      pss::ProjectionStateSpace{T}) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    nx = length(pss.state_indices)
    n_endog = length(pss.steady_state)
    n_eps = size(pss.impact, 2)
    n_basis = size(pss.multi_indices, 1)
    max_deg = pss.max_degree

    # Step 1: Extract states and scale to [-1,1]
    @inbounds for i in 1:nx
        si = pss.state_indices[i]
        sc = pss.scale[i]
        sh = pss.shift[i]
        @simd for k in 1:N
            z = ws.particles[si, k] * sc + sh
            ws.proj_scaled[i, k] = clamp(z, T(-1), T(1))
        end
    end

    # Step 2a: 1D Chebyshev recurrence for all dimensions
    @inbounds for d in 1:nx
        @simd for k in 1:N
            ws.proj_cheb_1d[1, d, k] = one(T)  # T_0 = 1
        end
        if max_deg >= 1
            @simd for k in 1:N
                ws.proj_cheb_1d[2, d, k] = ws.proj_scaled[d, k]  # T_1 = z
            end
        end
        for n in 2:max_deg
            @simd for k in 1:N
                ws.proj_cheb_1d[n+1, d, k] = T(2) * ws.proj_scaled[d, k] * ws.proj_cheb_1d[n, d, k] - ws.proj_cheb_1d[n-1, d, k]
            end
        end
    end

    # Step 2b: Assemble tensor-product basis
    fill!(ws.proj_basis, one(T))
    @inbounds for j in 1:n_basis
        for d in 1:nx
            deg = pss.multi_indices[j, d]
            @simd for k in 1:N
                ws.proj_basis[j, k] *= ws.proj_cheb_1d[deg + 1, d, k]
            end
        end
    end

    # Step 3: Policy evaluation — single BLAS Level 3 call
    mul!(ws.proj_policy, pss.coefficients, ws.proj_basis)

    # Shift observation-lag blocks [y_t; y_{t-1}; ...] before writing new period-t levels (#1130)
    n_tot = size(ws.particles, 1)
    if n_endog > 0 && n_tot > n_endog && n_tot % n_endog == 0
        n_blocks = div(n_tot, n_endog)
        @inbounds for blk in (n_blocks - 1):-1:1
            src_off = (blk - 1) * n_endog
            dst_off = blk * n_endog
            for k in 1:N
                @simd for i in 1:n_endog
                    ws.particles[dst_off + i, k] = ws.particles[src_off + i, k]
                end
            end
        end
    end

    # Step 4: Assemble full endogenous = policy_deviation + steady_state
    @inbounds for i in 1:n_endog
        ss_i = pss.steady_state[i]
        @simd for k in 1:N
            ws.particles[i, k] = ws.proj_policy[i, k] + ss_i
        end
    end

    # Step 5: Add shock impact to all endogenous variables (states + controls; #949)
    @inbounds for i in 1:n_endog
        for j in 1:n_eps
            imp = pss.impact[i, j]
            if imp != zero(T)
                @simd for k in 1:N
                    ws.particles[i, k] += imp * ws.shocks[j, k]
                end
            end
        end
    end

    # Step 6: Clamp states to approximation bounds
    @inbounds for (ii, si) in enumerate(pss.state_indices)
        lb = pss.state_bounds[ii, 1]
        ub = pss.state_bounds[ii, 2]
        @simd for k in 1:N
            ws.particles[si, k] = clamp(ws.particles[si, k], lb, ub)
        end
    end

    return nothing
end

"""
    _pf_initialize_projection!(ws, pss; rng)

Initialize particles from the first-order stationary distribution for a
projection/PFI state space. Draws states from N(ss, P0) where P0 is computed
from the impact matrix, then evaluates the policy function to fill controls.
"""
function _pf_initialize_projection!(ws::PFWorkspace{T},
                                      pss::ProjectionStateSpace{T};
                                      rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    nx = length(pss.state_indices)
    n_endog = length(pss.steady_state)

    # Compute stationary initial covariance P0 via Lyapunov on local Chebyshev policy slope
    # at steady state (falls back to 10 * Sigma_state if nonstationary or singular; #949).
    impact_state = pss.impact[pss.state_indices, :]
    Sigma_state = impact_state * impact_state'
    P0 = T(10) * Sigma_state
    if nx > 0
        # Exact derivative of Chebyshev policy w.r.t. physical states at steady state
        n_basis = size(pss.multi_indices, 1)
        max_deg = pss.max_degree
        z_ss = Vector{T}(undef, nx)
        for d in 1:nx
            si = pss.state_indices[d]
            z_ss[d] = clamp(pss.steady_state[si] * pss.scale[d] + pss.shift[d], T(-1), T(1))
        end
        T_val = Matrix{T}(undef, max_deg + 1, nx)
        dT_val = Matrix{T}(undef, max_deg + 1, nx)
        for d in 1:nx
            zd = z_ss[d]
            T_val[1, d] = one(T)
            dT_val[1, d] = zero(T)
            if max_deg >= 1
                T_val[2, d] = zd
                dT_val[2, d] = one(T)
            end
            for deg in 2:max_deg
                T_val[deg + 1, d] = T(2) * zd * T_val[deg, d] - T_val[deg - 1, d]
                dT_val[deg + 1, d] = T(2) * T_val[deg, d] + T(2) * zd * dT_val[deg, d] - dT_val[deg - 1, d]
            end
        end
        dB = zeros(T, n_basis, nx)
        for j in 1:n_basis
            for d in 1:nx
                prod_val = dT_val[pss.multi_indices[j, d] + 1, d] * pss.scale[d]
                for d2 in 1:nx
                    d2 == d && continue
                    prod_val *= T_val[pss.multi_indices[j, d2] + 1, d2]
                end
                dB[j, d] = prod_val
            end
        end
        hx_local = pss.coefficients[pss.state_indices, :] * dB
        try
            if maximum(abs, eigvals(hx_local)) < one(T) - T(1e-6)
                P_lyap = solve_lyapunov(hx_local, impact_state)
                P_lyap = (P_lyap + P_lyap') / 2
                if all(isfinite, P_lyap) && isposdef(Symmetric(P_lyap + T(1e-12) * I))
                    P0 = P_lyap
                end
            end
        catch
            # keep fallback P0 = 10 * Sigma_state
        end
    end

    # Cholesky for drawing with jitter fallback
    chol_P0 = try
        cholesky(Symmetric(P0))
    catch
        cholesky(Symmetric(P0 + T(1e-8) * I))
    end
    L = chol_P0.L

    # Draw initial states around steady state (stored directly in ws.particles; #949)
    temp = randn(rng, T, nx, N)
    state_draws = L * temp

    # Place in particles at state indices + steady state
    @inbounds for i in 1:n_endog
        ss_i = pss.steady_state[i]
        @simd for k in 1:N
            ws.particles[i, k] = ss_i
        end
    end
    @inbounds for (ii, si) in enumerate(pss.state_indices)
        @simd for k in 1:N
            ws.particles[si, k] = pss.steady_state[si] + state_draws[ii, k]
        end
    end

    # Clamp to bounds
    @inbounds for (ii, si) in enumerate(pss.state_indices)
        lb = pss.state_bounds[ii, 1]
        ub = pss.state_bounds[ii, 2]
        @simd for k in 1:N
            ws.particles[si, k] = clamp(ws.particles[si, k], lb, ub)
        end
    end

    # Replicate initial levels across any observation-lag blocks (#1130)
    n_tot = size(ws.particles, 1)
    if n_endog > 0 && n_tot > n_endog && n_tot % n_endog == 0
        n_blocks = div(n_tot, n_endog)
        @inbounds for blk in 2:n_blocks
            off = (blk - 1) * n_endog
            for k in 1:N
                @simd for i in 1:n_endog
                    ws.particles[off + i, k] = ws.particles[i, k]
                end
            end
        end
    end

    # Reset weights uniformly so reused PFWorkspaces never leak prior-particle weights (#946)
    inv_N = one(T) / N
    fill!(ws.weights, inv_N)
    fill!(ws.log_weights, -log(T(N)))

    return nothing
end

"""
    _bootstrap_particle_filter!(ws, pss::ProjectionStateSpace, data, T_obs; ...)

Bootstrap particle filter for projection/PFI state space.
Uses batch Chebyshev evaluation for the nonlinear policy function.
Same loop structure as linear/nonlinear PF variants.
"""
function _bootstrap_particle_filter!(ws::PFWorkspace{T}, pss::ProjectionStateSpace{T},
                                       data::Matrix{T}, T_obs::Int;
                                       threshold::Real=0.5,
                                       rng::AbstractRNG=Random.default_rng(),
                                       store_trajectory::Bool=false) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_obs = size(data, 1)
    n_states = size(ws.particles, 1)
    log_lik = zero(T)
    log_N = log(T(N))
    inv_N = one(T) / N

    # Initialize from stationary distribution
    _pf_initialize_projection!(ws, pss; rng=rng)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate particles through nonlinear policy
        _pf_transition_projection!(ws, pss)

        # Compute observation log-weights
        y_t = @view data[:, t]
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,   # scratch, not overwrite (#128)
                          ws.particles, y_t, pss.Z, pss.d, pss.H_inv, pss.log_det_H)

        # Accumulate log-likelihood
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling
        ess = zero(T)
        @simd for k in 1:N
            ess += ws.weights[k]^2
        end
        ess = one(T) / ess

        if ess < T(threshold) * T(N)
            _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
            _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
            ws.particles, ws.particles_new = ws.particles_new, ws.particles
            # Resampled particles are uniformly weighted — reset both weights and log_weights (#128 / #946)
            fill!(ws.weights, inv_N)
            fill!(ws.log_weights, -log_N)
        end

        if store_trajectory && ws.reference_trajectory !== nothing && t <= size(ws.reference_trajectory, 2)
            @simd for s in 1:n_states
                ws.reference_trajectory[s, t] = ws.particles[s, N]
            end
        end
    end

    return log_lik
end

# =============================================================================
# Conditional SMC — Projection / PFI
# =============================================================================

"""
    _conditional_smc!(ws, pss::ProjectionStateSpace, data, T_obs; ...)

Conditional SMC (particle Gibbs) for projection/PFI state space.
Forces particle N to follow the reference trajectory at each time step and traces
the full sampled trajectory across `1:T_obs` from an `N × T_obs` ancestor history.
"""
function _conditional_smc!(ws::PFWorkspace{T}, pss::ProjectionStateSpace{T},
                             data::Matrix{T}, T_obs::Int;
                             threshold::Real=0.5,
                             rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    N = size(ws.particles, 2)
    n_states = size(ws.particles, 1)
    log_lik = zero(T)
    log_N = log(T(N))
    inv_N = one(T) / N

    # Initialize
    _pf_initialize_projection!(ws, pss; rng=rng)

    # Initialize reference trajectory if not set (first CSMC pass): store genuine 1:T_obs path (#950)
    if ws.reference_trajectory !== nothing && all(iszero, ws.reference_trajectory)
        ws_init = deepcopy(ws)
        _bootstrap_particle_filter!(ws_init, pss, data, T_obs; rng=rng, store_trajectory=true)
        for t in 1:min(T_obs, size(ws.reference_trajectory, 2))
            @inbounds @simd for s in 1:n_states
                ws.reference_trajectory[s, t] = ws_init.reference_trajectory[s, t]
            end
        end
    end

    # Full trajectory & ancestor history for exact CSMC backward tracing (reused across calls)
    particles_hist, ancestors_hist = _ensure_csmc_history!(ws, n_states, N, T_obs)

    @inbounds for t in 1:T_obs
        # Draw shocks
        randn!(rng, ws.shocks)

        # Propagate particles through nonlinear policy
        _pf_transition_projection!(ws, pss)

        # Force particle N to reference trajectory
        if ws.reference_trajectory !== nothing
            @simd for s in 1:n_states
                ws.particles[s, N] = ws.reference_trajectory[s, t]
            end
        end

        # Record particles at time t BEFORE end-of-step resampling
        for k in 1:N
            @simd for s in 1:n_states
                particles_hist[s, k, t] = ws.particles[s, k]
            end
        end

        # Compute observation log-weights
        y_t = @view data[:, t]
        _pf_log_weights!(ws.cumweights, ws.innovations, ws.tmp_obs,   # scratch, not overwrite (#128)
                          ws.particles, y_t, pss.Z, pss.d, pss.H_inv, pss.log_det_H)

        # Accumulate log-likelihood
        log_lik += _pf_increment!(ws)   # ratio-form increment, correct under adaptive resampling (#128)

        # Normalize weights
        _normalize_log_weights!(ws.weights, ws.log_weights)

        # ESS-based adaptive resampling (skip at final step T_obs so terminal weights align with particles_hist[:,:,T_obs])
        if t < T_obs
            ess = zero(T)
            @simd for k in 1:N
                ess += ws.weights[k]^2
            end
            ess = one(T) / ess

            if ess < T(threshold) * T(N)
                _systematic_resample!(ws.ancestors, ws.weights, ws.cumweights, N, rng)
                ws.ancestors[N] = N  # Reference particle always survives
                for k in 1:N
                    ancestors_hist[k, t + 1] = ws.ancestors[k]
                end
                _resample_particles!(ws.particles_new, ws.particles, ws.ancestors)
                ws.particles, ws.particles_new = ws.particles_new, ws.particles
                fill!(ws.weights, inv_N)
                fill!(ws.log_weights, -log_N)   # uniform after resampling for the ratio-form increment (#128 / #946)
            else
                for k in 1:N
                    ancestors_hist[k, t + 1] = k
                end
            end
        end
    end

    # Sample final particle proportional to terminal weights and trace full lineage 1:T_obs (#950)
    u = rand(rng, T)
    cumw = zero(T)
    chosen = N
    @inbounds for k in 1:N
        cumw += ws.weights[k]
        if cumw >= u
            chosen = k
            break
        end
    end

    idx = chosen
    @inbounds for t in T_obs:-1:1
        if ws.reference_trajectory !== nothing && t <= size(ws.reference_trajectory, 2)
            @simd for s in 1:n_states
                ws.reference_trajectory[s, t] = particles_hist[s, idx, t]
            end
        end
        if ws.reference_ancestors !== nothing && t <= length(ws.reference_ancestors)
            ws.reference_ancestors[t] = idx
        end
        if t > 1
            idx = ancestors_hist[idx, t]
        end
    end

    return log_lik
end
