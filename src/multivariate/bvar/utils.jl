# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Bayesian Processing Utilities for MCMC Chain Analysis.

Provides shared utilities for processing posterior samples across different
Bayesian analysis functions (IRF, FEVD, Historical Decomposition).

The main functions are:
- `process_posterior_samples`: Generic loop over MCMC chain samples
- `compute_posterior_quantiles!`: Compute quantiles and means from samples (in-place)
- `compute_posterior_quantiles_threaded!`: Threaded version for large arrays
"""


# =============================================================================
# Posterior Sample Processing
# =============================================================================

# Explicit allowlist of per-draw BVAR identification methods safe for outer-loop
# `Threads.@threads :dynamic` parallelization (#945). Methods that call non-thread-safe
# C libraries (NLopt, e.g., :robust_bayes) or already spawn heavy internal threading
# (:arias, :uhlig, :markov_switching) stay outer-serial.
const _PARALLEL_SAFE_BVAR_ID_METHODS = (
    :cholesky, :sign, :narrative, :long_run,
    :fastica, :jade, :sobi, :dcov, :hsic, :cvm,
    :student_t, :mixture_normal, :mixture_normal_asym, :pml, :skew_normal,
    :lms, :gmm_moments, :lewis_tvv, :sv_em,
    :garch, :smooth_transition, :external_volatility,
)

@inline _is_parallel_safe_bvar_id_method(method::Symbol) = method in _PARALLEL_SAFE_BVAR_ID_METHODS

function _process_posterior_samples_indexed(post::BVARPosterior, compute_func::Function;
    data::AbstractMatrix=Matrix{Float64}(undef, 0, 0),
    method::Symbol=:cholesky, horizon::Int=20,
    check_func=nothing, narrative_check=nothing, max_draws::Int=5000,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    normalize=nothing, shock_size=nothing,  # peeled: never forwarded to compute_Q
    threaded::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    kwargs...
)
    rng = _resolve_repro_rng(rng, seed)
    _validate_compute_Q_kwargs(method, kwargs; caller="process_posterior_samples", include_common=true)
    use_data = isempty(data) ? post.data : data
    method == :narrative && isempty(use_data) &&
        throw(ArgumentError("Narrative method requires data"))

    samples = post.n_draws
    p, n = post.p, post.n
    b_vecs, sigmas = extract_chain_parameters(post)
    T = eltype(use_data)

    # Match statistical-ID columns to the posterior-mean impact (SID-04). Set-ID
    # methods (:sign, :narrative), recursive/long-run, and :proxy are left unmatched.
    # If the mean model is unidentified, warn and fall back to the first
    # successfully identified draw as P_ref (re-matching that draw is a no-op).
    match_columns = _should_match_columns(method)
    P_ref = nothing
    if match_columns
        m_mean = posterior_mean_model(post; data=use_data)
        try
            Q_mean = compute_Q(m_mean, method; horizon=horizon, check_func=check_func,
                               narrative_check=narrative_check, restrictions=restrictions,
                               max_draws=max_draws, transition_var=transition_var,
                               regime_indicator=regime_indicator, rng=rng, kwargs...)
            P_ref = Matrix{T}(safe_cholesky(m_mean.Sigma) * Q_mean)
        catch e
            e isa IdentificationError || rethrow(e)
            @warn "Column matching skipped because the reference Q could not be identified from the posterior-mean model; using first identified draw as P_ref"
        end
    end

    # Pre-generate per-draw seeds sequentially before the loop so serial (threaded=false)
    # and multi-threaded (threaded=true, any thread count) runs are 100% bit-identical (#945).
    seeds = rand(rng, UInt64, samples)
    # Status per draw: 0 = ok, 1 = non-stationary, 2 = unidentified
    statuses = fill(Int8(2), samples)
    slots = Vector{Any}(undef, samples)

    use_parallel = _should_thread(threaded) && samples > 1 &&
                   _is_parallel_safe_bvar_id_method(method) &&
                   !(match_columns && P_ref === nothing)

    if use_parallel
        P_ref_fixed = P_ref
        _with_parallel_region() do
            Threads.@threads :dynamic for s in 1:samples
                local_rng = Random.Xoshiro(seeds[s])
                m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data)
                if !is_stationary(m)
                    statuses[s] = Int8(1)
                    continue
                end
                try
                    Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                                  narrative_check=narrative_check, restrictions=restrictions,
                                  max_draws=max_draws, transition_var=transition_var,
                                  regime_indicator=regime_indicator, rng=local_rng, kwargs...)
                    Q, _ = _maybe_match_Q(Q, m, P_ref_fixed)
                    slots[s] = compute_func(m, Q, horizon)
                    statuses[s] = Int8(0)
                catch e
                    e isa IdentificationError || rethrow(e)
                    statuses[s] = Int8(2)
                end
            end
        end
    else
        for s in 1:samples
            local_rng = Random.Xoshiro(seeds[s])
            m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data)
            if !is_stationary(m)
                statuses[s] = Int8(1)
                continue
            end
            try
                Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                              narrative_check=narrative_check, restrictions=restrictions,
                              max_draws=max_draws, transition_var=transition_var,
                              regime_indicator=regime_indicator, rng=local_rng, kwargs...)
                if P_ref === nothing && match_columns
                    P_ref = Matrix{T}(safe_cholesky(m.Sigma) * Q)
                end
                Q, _ = _maybe_match_Q(Q, m, P_ref)
                slots[s] = compute_func(m, Q, horizon)
                statuses[s] = Int8(0)
            catch e
                e isa IdentificationError || rethrow(e)
                statuses[s] = Int8(2)
            end
        end
    end

    valid_idx = findall(==(Int8(0)), statuses)
    valid_count = length(valid_idx)
    n_nonstationary = count(==(Int8(1)), statuses)
    n_unidentified = count(==(Int8(2)), statuses)

    valid_count == 0 && throw(IdentificationError(
        "All posterior draws failed identification or were non-stationary " *
        "(unidentified=$n_unidentified, non-stationary=$n_nonstationary)"))
    n_nonstationary > samples ÷ 2 && @warn "$n_nonstationary/$samples posterior draws non-stationary, skipped"
    frac_u = T(n_unidentified) / T(samples)
    frac_u > T(0.5) && @warn "$n_unidentified/$samples posterior draws unidentified ($n_nonstationary non-stationary)"

    # Concrete-typed result container inferred from first valid draw (#210 box A)
    first_res = slots[valid_idx[1]]
    results = Vector{typeof(first_res)}(undef, valid_count)
    @inbounds for (k, s) in enumerate(valid_idx)
        results[k] = slots[s]
    end

    results, valid_count, valid_idx
end

"""
    process_posterior_samples(post::BVARPosterior, compute_func::Function;
                              data, method, horizon, check_func, narrative_check,
                              max_draws, transition_var, regime_indicator,
                              threaded=true, rng=Random.default_rng(), seed=nothing) -> (Vector, Int)

Generic framework for processing posterior samples from `BVARPosterior`.
Extracts chain parameters, skips non-stationary and unidentified draws, runs `compute_func(model, Q, horizon)`
with thread-count-invariant per-draw `Xoshiro` seeds (seeded from `_resolve_repro_rng(rng, seed)`),
and returns `(results, valid_count)`.
"""
function process_posterior_samples(post::BVARPosterior, compute_func::Function; kwargs...)
    results, valid_count, _ = _process_posterior_samples_indexed(post, compute_func; kwargs...)
    return results, valid_count
end

"""
    _process_bvar_setid_weighted(post, method, horizon; ...) -> (irf_draws, weights, valid_idx)

ADRR (2018) importance-weighted posterior sampling for closure-based `method=:sign`
and `method=:narrative` on `BVARPosterior`.

Evaluates all `max_draws` independent Haar rotations `Q` per reduced-form draw `(B^(s), Σ^(s))`
so each draw is weighted by its exact acceptance probability `α̂_s = P_Haar(S ∩ N | B^(s), Σ^(s))`
(and multiplied by `1 / ω̂_s` for `:narrative`), with bit-identical `1T == NT` per-draw seeding.
"""
function _process_bvar_setid_weighted(post::BVARPosterior, method::Symbol, horizon::Int;
                                      use_data::AbstractMatrix,
                                      check_func,
                                      narrative_check=nothing,
                                      max_draws::Int=1000,
                                      n_narrative_sims::Int=200,
                                      threaded::Bool=true,
                                      rng::AbstractRNG=Random.default_rng())
    isnothing(check_func) && throw(ArgumentError(
        method === :narrative ? "Need check_func and narrative_check for narrative" :
                                "Need check_func for sign"))
    method === :narrative && isnothing(narrative_check) &&
        throw(ArgumentError("Need check_func and narrative_check for narrative"))
    n_rot = max(max_draws, 1)
    n_narrative_sims >= 1 || throw(ArgumentError("n_narrative_sims must be ≥ 1"))

    samples = post.n_draws
    p, n = post.p, post.n
    ET = eltype(use_data)
    b_vecs, sigmas = extract_chain_parameters(post)
    seeds = rand(rng, UInt64, samples)

    statuses = fill(Int8(2), samples)   # 0 = ok, 1 = non-stationary, 2 = unidentified
    irf_slots = Vector{Array{ET,3}}(undef, samples)
    w_slots = zeros(ET, samples)

    use_par = _should_thread(threaded) && samples > 1
    _parallel_for(samples; threaded=use_par, greedy=true) do s
        local_rng = Random.Xoshiro(seeds[s])
        m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data)
        if !is_stationary(m)
            statuses[s] = Int8(1)
            return nothing
        end
        L_chol = safe_cholesky(m.Sigma)
        Phi = ma_coefficients(m, horizon)
        n_acc = 0
        kept_Q = Matrix{ET}(undef, 0, 0)
        kept_irf = Array{ET,3}(undef, 0, 0, 0)
        for _ in 1:n_rot
            Q = generate_Q(n, ET; rng=local_rng)
            irf_r = structural_irf(Phi, L_chol, Q, horizon)
            check_func(irf_r) || continue
            if method === :narrative
                shocks = structural_shocks(m, Q)
                narrative_check(shocks) || continue
            end
            n_acc += 1
            if n_acc == 1 || rand(local_rng, 1:n_acc) == 1
                kept_Q = Q
                kept_irf = irf_r
            end
        end
        if n_acc == 0
            statuses[s] = Int8(2)
            return nothing
        end
        alpha_hat = ET(n_acc) / ET(n_rot)
        w_s = alpha_hat
        if method === :narrative && size(m.U, 1) > 0
            T_eff = size(m.U, 1)
            ε_buf = Matrix{ET}(undef, T_eff, n)
            n_ok = 0
            for _ in 1:n_narrative_sims
                randn!(local_rng, ε_buf)
                narrative_check(ε_buf) && (n_ok += 1)
            end
            if n_ok == 0
                statuses[s] = Int8(2)
                return nothing
            end
            w_s *= ET(n_narrative_sims) / ET(n_ok)
        end
        irf_slots[s] = kept_irf
        w_slots[s] = w_s
        statuses[s] = Int8(0)
        return nothing
    end

    valid_idx = findall(==(Int8(0)), statuses)
    valid_count = length(valid_idx)
    n_nonstationary = count(==(Int8(1)), statuses)
    n_unidentified = count(==(Int8(2)), statuses)
    valid_count == 0 && throw(IdentificationError(
        "All posterior draws failed identification or were non-stationary " *
        "(unidentified=$n_unidentified, non-stationary=$n_nonstationary)"))
    n_nonstationary > samples ÷ 2 && @warn "$n_nonstationary/$samples posterior draws non-stationary, skipped"
    ET(n_unidentified) / ET(samples) > ET(0.5) && @warn "$n_unidentified/$samples posterior draws unidentified ($n_nonstationary non-stationary)"

    all_irfs = Array{ET,4}(undef, valid_count, horizon, n, n)
    w_raw = Vector{ET}(undef, valid_count)
    @inbounds for (k, s) in enumerate(valid_idx)
        all_irfs[k, :, :, :] = irf_slots[s]
        w_raw[k] = w_slots[s]
    end
    w_sum = sum(w_raw)
    w_norm = (isfinite(w_sum) && w_sum > zero(ET)) ? (w_raw ./ w_sum) : fill(one(ET) / ET(valid_count), valid_count)
    return all_irfs, w_norm, valid_idx
end

# =============================================================================
# Quantile Computation
# =============================================================================

"""
    compute_posterior_quantiles!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                  samples::AbstractArray{T}, q_vec::AbstractVector{T}) where {T}

Compute quantiles and means from posterior samples (in-place).

Operates over the first dimension (samples) and computes quantiles/means for all other dimensions.

# Arguments
- `quantile_out`: Output array for quantiles, size = (other_dims..., n_quantiles)
- `mean_out`: Output array for means, size = (other_dims...)
- `samples`: Input samples array, size = (n_samples, other_dims...)
- `q_vec`: Vector of quantile levels (e.g., [0.16, 0.5, 0.84])

# Keyword Arguments
- `central::Symbol=:mean`: Central tendency estimator (`:mean` or `:median`) written into `mean_out`.

# Examples
```julia
samples = randn(1000, 20, 3, 3)  # 1000 samples of 20×3×3 IRF
q_out = zeros(20, 3, 3, 3)      # 3 quantiles
m_out = zeros(20, 3, 3)
compute_posterior_quantiles!(q_out, m_out, samples, [0.16, 0.5, 0.84])
```
"""
function compute_posterior_quantiles!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                       samples::AbstractArray{T}, q_vec::AbstractVector;
                                       central::Symbol=:mean) where {T<:AbstractFloat}
    other_dims = size(samples)[2:end]
    n_q = length(q_vec)

    size(quantile_out) == (other_dims..., n_q) || throw(DimensionMismatch(
        "compute_posterior_quantiles!: quantile_out shape $(size(quantile_out)) does not match expected $((other_dims..., n_q))."))
    size(mean_out) == other_dims || throw(DimensionMismatch(
        "compute_posterior_quantiles!: mean_out shape $(size(mean_out)) does not match expected $other_dims."))

    @inbounds for idx in CartesianIndices(other_dims)
        d = @view samples[:, idx]
        mean_out[idx] = central == :median ? median(d) : mean(d)
        for (qi, q) in enumerate(q_vec)
            quantile_out[idx, qi] = quantile(d, q)
        end
    end

    nothing
end

"""
    compute_posterior_quantiles_threaded!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                           samples::AbstractArray{T}, q_vec::AbstractVector{T}) where {T}

Threaded version of quantile computation for large arrays.

Uses `Threads.@threads` to parallelize over the index space.
Recommended when `prod(size(samples)[2:end]) > 1000`.
"""
function compute_posterior_quantiles_threaded!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                                samples::AbstractArray{T}, q_vec::AbstractVector;
                                                central::Symbol=:mean) where {T<:AbstractFloat}
    other_dims = size(samples)[2:end]
    n_q = length(q_vec)

    size(quantile_out) == (other_dims..., n_q) || throw(DimensionMismatch(
        "compute_posterior_quantiles_threaded!: quantile_out shape $(size(quantile_out)) does not match expected $((other_dims..., n_q))."))
    size(mean_out) == other_dims || throw(DimensionMismatch(
        "compute_posterior_quantiles_threaded!: mean_out shape $(size(mean_out)) does not match expected $other_dims."))

    # Flatten to linear indices for threading
    indices = vec(collect(CartesianIndices(other_dims)))

    _parallel_for(indices) do idx
        @inbounds begin
            d = @view samples[:, idx]
            mean_out[idx] = central == :median ? median(d) : mean(d)
            for (qi, q) in enumerate(q_vec)
                quantile_out[idx, qi] = quantile(d, q)
            end
        end
    end

    nothing
end

"""
    compute_posterior_quantiles(samples::AbstractArray{T}, q_vec::AbstractVector;
                                 threaded::Bool=true) where {T}

Compute quantiles and means from posterior samples (allocating version).

# Arguments
- `samples`: Input samples array, size = (n_samples, other_dims...)
- `q_vec`: Vector of quantile levels
- `threaded`: Use threaded version for large arrays

# Returns
- `quantiles`: Array of shape (other_dims..., n_quantiles)
- `means`: Array of shape (other_dims...)
"""
function compute_posterior_quantiles(samples::AbstractArray{T}, q_vec::AbstractVector;
                                      threaded::Bool=true,
                                      central::Symbol=:mean) where {T<:AbstractFloat}
    other_dims = size(samples)[2:end]
    n_q = length(q_vec)
    q_vec_T = T.(q_vec)

    quantile_out = zeros(T, other_dims..., n_q)
    mean_out = zeros(T, other_dims...)

    if threaded && prod(other_dims) > 1000
        compute_posterior_quantiles_threaded!(quantile_out, mean_out, samples, q_vec_T; central=central)
    else
        compute_posterior_quantiles!(quantile_out, mean_out, samples, q_vec_T; central=central)
    end

    quantile_out, mean_out
end

# =============================================================================
# Weighted Quantile Computation (for Arias et al. identification)
# =============================================================================

"""
    compute_weighted_quantiles!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                 samples::AbstractArray{T}, weights::AbstractVector{T},
                                 q_vec::AbstractVector) where {T}

Compute weighted quantiles and weighted means from posterior samples (in-place).

Used for importance-weighted posterior inference (e.g., Arias et al. 2018 SVAR).

# Arguments
- `quantile_out`: Output array for quantiles
- `mean_out`: Output array for weighted means
- `samples`: Input samples array, size = (n_samples, other_dims...)
- `weights`: Importance weights, normalized to sum to 1
- `q_vec`: Vector of quantile levels
"""
function compute_weighted_quantiles!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                      samples::AbstractArray{T}, weights::AbstractVector{T},
                                      q_vec::AbstractVector) where {T<:AbstractFloat}
    other_dims = size(samples)[2:end]
    n_q = length(q_vec)

    size(quantile_out) == (other_dims..., n_q) || throw(DimensionMismatch(
        "compute_weighted_quantiles!: quantile_out shape $(size(quantile_out)) does not match expected $((other_dims..., n_q))."))
    size(mean_out) == other_dims || throw(DimensionMismatch(
        "compute_weighted_quantiles!: mean_out shape $(size(mean_out)) does not match expected $other_dims."))
    length(weights) == size(samples, 1) || throw(DimensionMismatch(
        "compute_weighted_quantiles!: weights length ($(length(weights))) must match sample count ($(size(samples, 1)))."))

    @inbounds for idx in CartesianIndices(other_dims)
        d = @view samples[:, idx]
        mean_out[idx] = sum(weights .* d)
        for (qi, q) in enumerate(q_vec)
            quantile_out[idx, qi] = _weighted_quantile(d, weights, q)
        end
    end

    nothing
end

"""
    compute_weighted_quantiles_threaded!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                          samples::AbstractArray{T}, weights::AbstractVector{T},
                                          q_vec::AbstractVector) where {T}

Threaded version of weighted quantile computation for large arrays.
"""
function compute_weighted_quantiles_threaded!(quantile_out::AbstractArray{T}, mean_out::AbstractArray{T},
                                               samples::AbstractArray{T}, weights::AbstractVector{T},
                                               q_vec::AbstractVector) where {T<:AbstractFloat}
    other_dims = size(samples)[2:end]
    n_q = length(q_vec)

    size(quantile_out) == (other_dims..., n_q) || throw(DimensionMismatch(
        "compute_weighted_quantiles_threaded!: quantile_out shape $(size(quantile_out)) does not match expected $((other_dims..., n_q))."))
    size(mean_out) == other_dims || throw(DimensionMismatch(
        "compute_weighted_quantiles_threaded!: mean_out shape $(size(mean_out)) does not match expected $other_dims."))
    length(weights) == size(samples, 1) || throw(DimensionMismatch(
        "compute_weighted_quantiles_threaded!: weights length ($(length(weights))) must match sample count ($(size(samples, 1)))."))

    indices = vec(collect(CartesianIndices(other_dims)))

    _parallel_for(indices) do idx
        @inbounds begin
            d = @view samples[:, idx]
            mean_out[idx] = sum(weights .* d)
            for (qi, q) in enumerate(q_vec)
                quantile_out[idx, qi] = _weighted_quantile(d, weights, q)
            end
        end
    end

    nothing
end

# =============================================================================
# Helper: Convert IRF/FEVD/HD array to standard format for quantile computation
# =============================================================================

"""
    stack_posterior_results(results::Vector, result_size::Tuple, ::Type{T}=Float64) where {T}

Stack vector of results into single array for quantile computation.

# Arguments
- `results`: Vector of arrays from posterior samples
- `result_size`: Expected size of each result array
- `T`: Element type

# Returns
Array of size (n_samples, result_size...)
"""
function stack_posterior_results(results::Vector, result_size::Tuple, ::Type{T}=Float64) where {T}
    n_samples = length(results)
    stacked = zeros(T, n_samples, result_size...)

    @inbounds for s in 1:n_samples
        stacked[s, axes(stacked)[2:end]...] = results[s]
    end

    stacked
end
