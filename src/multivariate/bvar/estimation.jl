# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Bayesian VAR estimation via conjugate Normal-Inverse-Wishart posterior.

Two samplers:
- `:direct` (default) — i.i.d. draws from the analytical posterior (no burnin needed)
- `:gibbs` — Two-block Gibbs sampler with burnin/thinning (for diagnostics/extensions)
"""

# =============================================================================
# Main Estimation
# =============================================================================

"""
    estimate_bvar(Y, p; n_draws=1000, sampler=:direct, burnin=0, thin=1,
                  prior=:diffuse, hyper=nothing, hyperopt=:glp,
                  varnames=nothing, seed=nothing, rng=Random.default_rng()) -> BVARPosterior

Estimate Bayesian VAR via conjugate Normal-Inverse-Wishart posterior.

# Model
    Y = X B + E,    E ~ MN(0, Σ, I_T)
    Prior: Σ ~ IW(ν₀, S₀),  vec(B)|Σ ~ N(b₀, Σ ⊗ V₀)

# Samplers
- `:direct` (default) — i.i.d. draws from analytical posterior. `burnin` and `thin` are ignored.
- `:gibbs` — Standard two-block Gibbs sampler. `burnin` defaults to 200 if not specified.

# Arguments
- `Y::AbstractMatrix`: T × n data matrix
- `p::Int`: Number of lags

# Keyword Arguments
- `n_draws::Int=1000`: Number of posterior draws to keep
- `sampler::Symbol=:direct`: Sampling algorithm (`:direct` or `:gibbs`)
- `burnin::Int=0`: Burnin period (only for `:gibbs`; defaults to 200 when sampler=:gibbs and burnin=0)
- `thin::Int=1`: Thinning interval (only for `:gibbs`)
- `prior::Symbol=:diffuse`: Prior type (`:diffuse` or `:minnesota`)
- `hyper::Union{Nothing,MinnesotaHyperparameters}=nothing`: Minnesota hyperparameters.
  When `prior=:minnesota` and `hyper=nothing`, they are selected automatically (see
  `hyperopt`). Pass an explicit `MinnesotaHyperparameters(...)` to use fixed values instead.
- `hyperopt::Symbol=:glp`: how hyperparameters are selected when `hyper=nothing`.
  `:glp` runs the full Giannone, Lenza & Primiceri (2015) joint optimization of the
  marginal likelihood plus Gamma hyperpriors over the overall, sum-of-coefficients and
  dummy-initial-observation tightness ([`optimize_hyperparameters_glp`](@ref)); `:grid`
  restores the historical `tau`-only grid ([`optimize_hyperparameters`](@ref)), which
  leaves the other hyperparameters at their defaults.
- `varnames::Union{Vector{String},Nothing}=nothing`: Variable names (defaults to `["y1", ..., "yn"]`).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed for reproducible posterior sampling.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator used when `seed=nothing`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
`BVARPosterior{T}` containing coefficient and covariance draws.

# Examples
```julia
Y = randn(200, 3)
post = estimate_bvar(Y, 2; n_draws=1000)
post_mn = estimate_bvar(Y, 2; prior=:minnesota, n_draws=500)
```
"""
function estimate_bvar(Y::AbstractMatrix{T}, p::Int;
    n_draws::Int=1000, sampler::Symbol=:direct,
    burnin::Int=0, thin::Int=1,
    prior::Symbol=:diffuse,
    hyper::Union{Nothing,MinnesotaHyperparameters}=nothing,
    hyperopt::Symbol=:glp,
    varnames::Union{Vector{String},Nothing}=nothing,
    dates::Union{Nothing,AbstractVector}=nothing,
    seed::Union{Integer,Nothing}=nothing,
    rng::AbstractRNG=Random.default_rng()
) where {T<:AbstractFloat}
    validate_option(prior, "prior", (:diffuse, :minnesota))
    hyperopt in (:glp, :grid) || throw(ArgumentError(
        "hyperopt must be :glp (joint GLP optimization, the default) or :grid " *
        "(tau-only grid); got :$hyperopt"))

    _validate_data(Y, "Y")
    T_obs, n = size(Y)
    validate_var_inputs(T_obs, n, p; allow_underdetermined=(prior == :minnesota))
    dts = _coerce_model_dates(dates; len=T_obs)

    # Reproducibility (T246/#345): when a `seed` is given, own the RNG so the
    # posterior can be reproduced bit-for-bit from the recorded seed.
    rng = _resolve_repro_rng(rng, seed)

    Y_eff, X = construct_var_matrices(Y, p)
    T_eff = size(Y_eff, 1)
    k = size(X, 2)  # 1 + n*p

    # Apply Minnesota prior augmentation if requested.
    # Optimize tau on the full data `Y` (not the already-lagged `Y_eff`): both
    # optimize_hyperparameters and gen_dummy_obs lag `Y` once internally, so passing `Y_eff`
    # would double-lag the marginal-likelihood sample and scale the prior off a shifted sample
    # (audit F-04).
    used_hyper = nothing
    Y_data, X_data = if prior == :minnesota
        # Default: the full Giannone-Lenza-Primiceri (2015) joint optimization over the
        # overall, sum-of-coefficients and initial-observation tightness with their Gamma
        # hyperpriors (T252). `hyperopt=:grid` restores the historical tau-only grid, and an
        # explicit `hyper=` bypasses selection entirely.
        h = if !isnothing(hyper)
            hyper
        elseif hyperopt === :glp
            optimize_hyperparameters_glp(Y, p).hyper
        else
            optimize_hyperparameters(Y, p)
        end
        used_hyper = h
        Y_d, X_d = gen_dummy_obs(Y, p, h)
        (vcat(Y_eff, Y_d), vcat(X, X_d))
    else
        (Y_eff, X)
    end

    T_data = size(Y_data, 1)
    ν_post = T_data - k
    ν_post >= n || throw(ArgumentError(
        "Insufficient observations for BVAR posterior: need T_data - k >= n " *
        "(got T_data=$T_data, k=$k, n=$n). Increase sample length or use prior=:minnesota."))
    if prior == :diffuse && ν_post < n + 2
        @warn "estimate_bvar(; prior=:diffuse): posterior Inverse-Wishart degrees of freedom ν_post=$ν_post < n + 2 = $(n + 2); " *
              "posterior mean E[Σ | Y] does not exist (requires T_eff - k >= n + 2). Increase sample length or use prior=:minnesota."
    end

    # Exact conjugate NIW posterior matching both:
    # - :diffuse: flat Jeffreys prior p(B, Σ) ∝ |Σ|^{-(n+1)/2} (V₀⁻¹ = 0, S₀ = 0, ν = T_eff - k)
    # - :minnesota: Sims-Zha / BGR / GLP dummy-observation prior already stacked in (Y_data, X_data)
    #   with NO second NIW prior added on top, matching log_marginal_likelihood exactly (ν = T_eff + T_d - k).
    V0_inv = zeros(T, k, k)
    B0 = zeros(T, k, n)
    ν0 = -k
    S0 = zeros(T, n, n)

    # Posterior parameters (conjugate update)
    XtX = X_data' * X_data
    XtY = X_data' * Y_data
    V_post_inv = XtX + V0_inv
    V_post = robust_inv(V_post_inv)
    V_post = T(0.5) * (V_post + V_post')  # Ensure symmetry
    B_post = V_post * (XtY + V0_inv * B0)
    E_post = Y_data - X_data * B_post
    B_diff0 = B_post - B0
    S_post = S0 + E_post' * E_post + B_diff0' * V0_inv * B_diff0
    S_post = T(0.5) * (S_post + S_post')  # Ensure symmetry

    vn = something(varnames, ["y$i" for i in 1:n])

    # Effective burn-in (Gibbs defaults 0 → 200); recorded in the manifest so
    # reproduce() re-runs the exact same draw stream.
    eff_burnin = sampler == :gibbs ? (burnin == 0 ? 200 : burnin) : burnin
    settings = Dict{String,Any}("burnin" => eff_burnin, "thin" => thin,
                                "hyperopt" => String(hyperopt))
    if !isnothing(hyper)
        settings["hyper"] = Dict{String,Any}(
            "tau" => Float64(hyper.tau), "decay" => Float64(hyper.decay),
            "lambda" => Float64(hyper.lambda), "mu" => Float64(hyper.mu),
            "omega" => Float64(hyper.omega))
    end
    manifest = capture_manifest(; seed=seed, rng=rng, data=Y, settings=settings)

    post = if sampler == :direct
        _sample_direct(Y, p, n, k, n_draws, B_post, V_post, ν_post, S_post, prior, vn, rng)
    elseif sampler == :gibbs
        _sample_gibbs(Y, p, n, k, n_draws, eff_burnin, thin,
                      Y_data, X_data, V0_inv, B0, ν0, S0, prior, vn, rng)
    else
        throw(ArgumentError("Unknown sampler: $sampler. Use :direct or :gibbs"))
    end

    _bvar_check_boundary_roots("estimate_bvar", post.B_draws, post.n, post.p)

    return BVARPosterior{T}(post.B_draws, post.Sigma_draws, post.n_draws, post.p, post.n,
                            post.data, post.prior, post.sampler, post.varnames;
                            dates=dts, manifest=manifest)
end

@float_fallback estimate_bvar Y

# =============================================================================
# Direct (i.i.d.) Sampler
# =============================================================================

"""Draw i.i.d. samples from the conjugate Normal-Inverse-Wishart posterior."""
function _sample_direct(Y::Matrix{T}, p::Int, n::Int, k::Int, n_draws::Int,
                        B_post::Matrix{T}, V_post::Matrix{T},
                        ν_post::Int, S_post::Matrix{T}, prior::Symbol,
                        varnames::Vector{String},
                        rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}

    B_draws = Array{T,3}(undef, n_draws, k, n)
    Sigma_draws = Array{T,3}(undef, n_draws, n, n)

    # Cholesky of V_post and S_post hoisted once before the loop (parallelized with 1T == NT RNG invariance, #991)
    L_V = safe_cholesky(V_post)
    L_S = Matrix{T}(safe_cholesky(S_post))
    seeds = rand(rng, UInt64, n_draws)
    nw = _should_thread(n_draws >= 32) ? min(n_draws, max(1, Threads.nthreads())) : 1
    Z_pool = [Matrix{T}(undef, k, n) for _ in 1:nw]
    A_iw_pool = [Matrix{T}(undef, n, n) for _ in 1:nw]
    Z_iw_pool = [Matrix{T}(undef, n, n) for _ in 1:nw]

    _parallel_for_worksteal(n_draws; n_workers=nw, threaded=(n_draws >= 32)) do s, w_slot
        local_rng = Random.Xoshiro(seeds[s])
        Z_buf = Z_pool[w_slot]
        # Step 1: Draw Σ ~ IW(ν_post, S_post) and its factor Z_Sigma (Z_Sigma * Z_Sigma' = Σ)
        Sigma, Z_Sigma = _draw_inverse_wishart_from_chol(ν_post, L_S, local_rng;
                                                         A_buf=A_iw_pool[w_slot],
                                                         Z_buf=Z_iw_pool[w_slot])

        # Step 2: Draw B | Σ ~ MN(B_post, V_post, Σ) reusing Z_Sigma directly
        randn!(local_rng, Z_buf)
        B = B_post + L_V * Z_buf * Z_Sigma'

        @inbounds B_draws[s, :, :] = B
        @inbounds Sigma_draws[s, :, :] = Sigma
    end

    BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, Matrix{T}(Y), prior, :direct, varnames)
end

# =============================================================================
# Gibbs Sampler
# =============================================================================

"""Two-block Gibbs sampler for Normal-Inverse-Wishart posterior."""
function _sample_gibbs(Y::Matrix{T}, p::Int, n::Int, k::Int,
                       n_draws::Int, burnin::Int, thin::Int,
                       Y_data::Matrix{T}, X_data::Matrix{T},
                       V0_inv::Matrix{T}, B0::Matrix{T},
                       ν0::Int, S0::Matrix{T}, prior::Symbol,
                       varnames::Vector{String},
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}

    B_draws = Array{T,3}(undef, n_draws, k, n)
    Sigma_draws = Array{T,3}(undef, n_draws, n, n)

    # Initialize from OLS
    B_curr = robust_inv(X_data' * X_data) * (X_data' * Y_data)
    resid = Y_data - X_data * B_curr
    Sigma_curr = (resid' * resid) / size(Y_data, 1)
    Sigma_curr = T(0.5) * (Sigma_curr + Sigma_curr')

    # Posterior for B | Σ, Y — depends only on data (XtX, V0_inv, B0), not Σ
    XtX = X_data' * X_data
    V_post_inv = XtX + V0_inv
    V_post = robust_inv(V_post_inv)
    V_post = T(0.5) * (V_post + V_post')
    B_post = V_post * (X_data' * Y_data + V0_inv * B0)
    L_V = safe_cholesky(V_post)

    # Pre-allocate MCMC workspace
    Z_buf = Matrix{T}(undef, k, n)
    A_iw_buf = Matrix{T}(undef, n, n)
    Z_iw_buf = Matrix{T}(undef, n, n)
    L_Sigma = Matrix{T}(safe_cholesky(Sigma_curr))

    total_iters = burnin + n_draws * thin
    draw_idx = 0

    for s in 1:total_iters
        # Block 1: Draw B | Σ, Y reusing the square-root factor L_Sigma (L_Sigma * L_Sigma' = Σ)
        randn!(rng, Z_buf)
        B_curr = B_post + L_V * Z_buf * L_Sigma'

        # Block 2: Draw Σ | B, Y via single Cholesky + triangular solve (zero robust_inv).
        # Full conditional under conjugate NIW (including flat/dummy-obs ν0 = -k):
        #   Σ | B, Y ~ IW(ν0 + T_data + k, S0 + (Y - X B)'(Y - X B) + (B - B0)' V0⁻¹ (B - B0))
        resid = Y_data - X_data * B_curr
        B_diff = B_curr - B0
        S_cond = S0 + resid' * resid + B_diff' * V0_inv * B_diff
        S_cond = T(0.5) * (S_cond + S_cond')
        ν_cond = ν0 + size(Y_data, 1) + k
        L_S = safe_cholesky(S_cond)
        Sigma_curr, L_Sigma = _draw_inverse_wishart_from_chol(ν_cond, L_S, rng;
                                                              A_buf=A_iw_buf,
                                                              Z_buf=Z_iw_buf)

        # Store after burnin, with thinning
        if s > burnin && (s - burnin - 1) % thin == 0
            draw_idx += 1
            draw_idx > n_draws && break
            B_draws[draw_idx, :, :] = B_curr
            Sigma_draws[draw_idx, :, :] = Sigma_curr
        end
    end

    _check_mcmc_health(_bvar_mcmc_draw_matrix(B_draws, Sigma_draws), "estimate_bvar")

    BVARPosterior{T}(B_draws, Sigma_draws, n_draws, p, n, Matrix{T}(Y), prior, :gibbs, varnames)
end

function _bvar_mcmc_draw_matrix(B_draws::Array{T,3}, Sigma_draws::Array{T,3};
                                max_cols::Int=50) where {T<:AbstractFloat}
    n_draws, k, n = size(B_draws)
    B_flat = reshape(B_draws, n_draws, k * n)
    n_sig = min(size(Sigma_draws, 2), max_cols)
    S_diag = Matrix{T}(undef, n_draws, n_sig)
    @inbounds for j in 1:n_sig, d in 1:n_draws
        S_diag[d, j] = Sigma_draws[d, j, j]
    end
    n_b = min(size(B_flat, 2), max(0, max_cols - n_sig))
    return n_b > 0 ? hcat(S_diag, @view(B_flat[:, 1:n_b])) : S_diag
end

function _bvar_check_boundary_roots(fn::AbstractString, B_draws::Array{T,3},
                                    n::Int, p::Int) where {T<:AbstractFloat}
    (p > 0 && n > 0 && size(B_draws, 1) >= 1) || return nothing
    B_mean = Matrix{T}(dropdims(mean(B_draws; dims=1); dims=1))
    all(isfinite, B_mean) || return nothing
    F = companion_matrix(B_mean, n, p)
    all(isfinite, F) || return nothing
    max_mod = maximum(abs, eigvals(F))
    if isfinite(max_mod) && max_mod >= one(T)
        @warn "$fn: posterior mean VAR companion matrix has maximum eigenvalue modulus $(round(max_mod; digits=5)) (>= 1.0); system may be non-stationary or explosive."
    end
    return nothing
end

# =============================================================================
# Inverse-Wishart Sampler
# =============================================================================

"""
    _draw_inverse_wishart_from_chol(ν, L_S, rng; A_buf=nothing, Z_buf=nothing) -> (Sigma, Z)

Draw `Σ ~ Inverse-Wishart(ν, S)` directly from the lower Cholesky factor `L_S` of `S`
(`S = L_S L_S'`) with zero matrix inversions.

Because `W = L_S⁻ᵀ A A' L_S⁻¹ ~ Wishart(ν, S⁻¹)` for lower-triangular Bartlett factor `A`,
`Σ = W⁻¹ = L_S A⁻ᵀ A⁻¹ L_S' = Z Z'` where `Z = L_S / UpperTriangular(A')`.
Returns `(Sigma, Z)` where `Z * Z' == Sigma` so callers can draw `MN(M, V, Σ)` directly
without recomputing a Cholesky factorization of `Sigma`.
"""
function _draw_inverse_wishart_from_chol(ν::Int, L_S::AbstractMatrix{T},
                                         rng::AbstractRNG=Random.default_rng();
                                         A_buf::Union{Nothing,Matrix{T}}=nothing,
                                         Z_buf::Union{Nothing,Matrix{T}}=nothing) where {T<:AbstractFloat}
    n = size(L_S, 1)
    A = A_buf === nothing ? zeros(T, n, n) : fill!(A_buf, zero(T))
    @inbounds for i in 1:n
        A[i, i] = max(sqrt(rand(rng, Chisq(T(ν - i + 1)))), eps(T))
        for j in 1:(i - 1)
            A[i, j] = randn(rng, T)
        end
    end

    Z = Z_buf === nothing ? Matrix{T}(undef, n, n) : Z_buf
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            Z[i, j] = zero(T)
        end
        for i in j:n
            Z[i, j] = L_S[i, j]
        end
    end
    rdiv!(Z, UpperTriangular(A'))

    Sigma = Z * Z'
    _symmetrize!(Sigma)
    return Sigma, Z
end

"""
Draw from Inverse-Wishart(ν, S) distribution.
Uses the Bartlett decomposition via `_draw_inverse_wishart_from_chol` (single Cholesky
of `S` + one triangular solve, zero matrix inversions).
"""
function _draw_inverse_wishart(ν::Int, S::AbstractMatrix{T},
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    L_S = safe_cholesky(S)
    Sigma, _ = _draw_inverse_wishart_from_chol(ν, L_S, rng)
    return Sigma
end

# =============================================================================
# Chain Parameter Extraction (BVARPosterior interface)
# =============================================================================

"""
    extract_chain_parameters(post::BVARPosterior) -> (b_vecs, sigmas)

Extract coefficient vectors and covariance matrices from posterior draws.
Returns matrices compatible with downstream `parameters_to_model` calls.

- `b_vecs`: n_draws × (k*n) matrix of vectorized coefficients
- `sigmas`: n_draws × (n*n) matrix of vectorized covariance matrices
"""
function extract_chain_parameters(post::BVARPosterior{T}) where {T}
    n_draws = post.n_draws
    k, n = size(post.B_draws, 2), post.n

    b_vecs = Matrix{T}(undef, n_draws, k * n)
    sigmas = Matrix{T}(undef, n_draws, n * n)

    @inbounds for s in 1:n_draws
        b_vecs[s, :] = vec(post.B_draws[s, :, :])
        sigmas[s, :] = vec(post.Sigma_draws[s, :, :])
    end

    (b_vecs, sigmas)
end

"""Convert chain parameters to VARModel. Provide `data` for residual computation."""
function parameters_to_model(b_vec::AbstractVector{T}, sigma_vec::AbstractVector{T},
                             p::Int, n::Int, data::AbstractMatrix{T}=Matrix{T}(undef, 0, 0);
                             varnames::Vector{String}=["y$i" for i in 1:n]) where {T<:AbstractFloat}
    k = 1 + n * p
    B, Sigma = reshape(b_vec, k, n), reshape(sigma_vec, n, n)

    U = if !isempty(data) && size(data, 1) > p
        Y_eff, X = construct_var_matrices(data, p)
        Y_eff - X * B
    else
        Matrix{T}(undef, 0, n)
    end

    VARModel(isempty(data) ? zeros(T, 0, n) : data, p, B, U, Sigma, zero(T), zero(T), zero(T), varnames)
end

function parameters_to_model(b_vec, sigma_vec, p::Int, n::Int, data::AbstractMatrix=Matrix{Float64}(undef, 0, 0);
                             varnames::Vector{String}=["y$i" for i in 1:n])
    T = promote_type(eltype(b_vec), eltype(sigma_vec))
    parameters_to_model(Vector{T}(b_vec), Vector{T}(sigma_vec), p, n, Matrix{T}(data); varnames=varnames)
end

# =============================================================================
# Posterior Summary
# =============================================================================

"""
    posterior_mean_model(post::BVARPosterior{T}; data=Matrix{T}(undef, 0, 0)) -> VARModel{T}

Construct a [`VARModel`](@ref) using the posterior mean of the coefficient and covariance draws.

# Arguments
- `post::BVARPosterior{T}`: Posterior draws returned by [`estimate_bvar`](@ref).

# Keyword Arguments
- `data::AbstractMatrix=Matrix{T}(undef, 0, 0)`: Optional override data matrix; when empty, `post.data` is used.

# Returns
- `VARModel{T}`: Point-estimate VAR model evaluated at the posterior mean.
"""
function posterior_mean_model(post::BVARPosterior{T}; data::AbstractMatrix=Matrix{T}(undef, 0, 0)) where {T}
    use_data = isempty(data) ? post.data : Matrix{T}(data)
    b, s = extract_chain_parameters(post)
    parameters_to_model(vec(mean(b, dims=1)), vec(mean(s, dims=1)), post.p, post.n, use_data;
                        varnames=post.varnames)
end

"""
    posterior_median_model(post::BVARPosterior{T}; data=Matrix{T}(undef, 0, 0)) -> VARModel{T}

Construct a [`VARModel`](@ref) using the elementwise posterior median of the coefficient and covariance draws.

# Arguments
- `post::BVARPosterior{T}`: Posterior draws returned by [`estimate_bvar`](@ref).

# Keyword Arguments
- `data::AbstractMatrix=Matrix{T}(undef, 0, 0)`: Optional override data matrix; when empty, `post.data` is used.

# Returns
- `VARModel{T}`: Point-estimate VAR model evaluated at the posterior median.
"""
function posterior_median_model(post::BVARPosterior{T}; data::AbstractMatrix=Matrix{T}(undef, 0, 0)) where {T}
    use_data = isempty(data) ? post.data : Matrix{T}(data)
    b, s = extract_chain_parameters(post)
    parameters_to_model(vec(median(b, dims=1)), vec(median(s, dims=1)), post.p, post.n, use_data;
                        varnames=post.varnames)
end

# Accessor
varnames(post::BVARPosterior) = post.varnames

# =============================================================================
# BVAR Forecasting
# =============================================================================

"""
    forecast(post::BVARPosterior, h; n_draws=nothing, conf_level=DEFAULT_CI_MACRO,
             point_estimate=:mean, store_draws=false, rng=Random.default_rng(),
             seed=nothing) -> BVARForecast{T}

Forecast from Bayesian VAR using posterior draws.

For each posterior draw, iterates the VAR recursion forward `h` steps.
Returns posterior mean forecast with credible intervals from the
distribution of forecast paths across draws.

# Arguments
- `post::BVARPosterior{T}`: BVAR posterior.
- `h::Int`: Forecast horizon.

# Keyword Arguments
- `n_draws::Union{Nothing,Int}=nothing`: Number of posterior draws to use (`nothing` uses all available draws).
- `conf_level::Real=DEFAULT_CI_MACRO`: Credible interval level (default `0.68`, `DEFAULT_CI_MACRO`).
- `central::Union{Nothing,Symbol}=nothing`: Canonical central tendency estimator (`:mean` or `:median`, overrides `point_estimate` when specified).
- `point_estimate::Symbol=:mean`: Central tendency estimator (`:mean` or `:median`).
- `store_draws::Bool=false`: Retain the raw posterior forecast draws in `_draws`
  (`n_valid × h × n`; default `false` — quantiles only). Consumed by `policy_forecast`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for forecast innovation simulation.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.

# Returns
`BVARForecast{T}` with posterior mean forecast and credible intervals.

# Examples
```julia
post = estimate_bvar(Y, 4; n_draws=1000)
fc = forecast(post, 12)
```
"""
function forecast(post::BVARPosterior{T}, h::Int;
                  n_draws::Union{Nothing,Int}=nothing,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  point_estimate::Symbol=:mean,
                  central::Union{Nothing,Symbol}=nothing,
                  store_draws::Bool=false,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T}
    est_central = _resolve_bvar_central(point_estimate, central)
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)

    n, p = post.n, post.p
    size(post.data, 1) >= p || throw(ArgumentError(
        "forecast(::BVARPosterior): post.data has $(size(post.data, 1)) rows, need at least p=$p observations"))
    n_use = n_draws === nothing ? post.n_draws : min(n_draws, post.n_draws)

    sim = Array{T,3}(undef, n_use, h, n)
    valid = 0

    # Preallocate the companion matrix once. The lower identity sub-block is invariant across
    # Per-worker companion matrices (subdiagonal identity written once) and history ring buffers.
    valid_flags = fill(false, n_use)
    seeds = rand(rng, UInt64, n_use)
    nw = _should_thread() ? max(1, min(n_use, Threads.nthreads())) : 1
    companion_pool = [let c = zeros(T, n * p, n * p)
                          if p > 1
                              c[n+1:end, 1:n*(p-1)] = Matrix{T}(I, n*(p-1), n*(p-1))
                          end
                          c
                      end for _ in 1:nw]
    history_pool = [Matrix{T}(undef, p, n) for _ in 1:nw]
    data_tail = post.data[(end - p + 1):end, :]

    _parallel_for_worksteal(n_use) do s, w
        companion = companion_pool[w]
        history = history_pool[w]
        B_s = post.B_draws[s, :, :]   # k × n
        Sigma_s = post.Sigma_draws[s, :, :]  # n × n

        # Skip non-stationary draws
        A_list = extract_ar_coefficients(B_s, n, p)
        for lag in 1:p
            companion[1:n, (lag-1)*n+1:lag*n] = A_list[lag]
        end
        max_eig = maximum(abs.(eigvals(companion)))
        max_eig >= one(T) && return nothing

        local_rng = Random.Xoshiro(seeds[s])
        intercept = @view B_s[1, :]
        copyto!(history, data_tail)

        # Draw shocks from posterior covariance
        L = safe_cholesky(Sigma_s)

        @inbounds for step in 1:h
            y_hat = copy(intercept)
            for lag in 1:p
                y_hat .+= A_list[lag] * @view(history[end - lag + 1, :])
            end
            y_hat .+= L * randn(local_rng, T, n)
            sim[s, step, :] = y_hat
            # In-place ring shift: drop the oldest row, append `y_hat` as the newest.
            for r in 1:(p - 1)
                @views history[r, :] .= history[r + 1, :]
            end
            @views history[p, :] .= y_hat
        end
        valid_flags[s] = true
    end

    valid_idx = findall(valid_flags)
    valid = length(valid_idx)
    valid == 0 && throw(ConvergenceError(
        "forecast(::BVARPosterior): all $n_use posterior draws were non-stationary (companion max |λ| ≥ 1) — inspect BVAR stability or increase prior shrinkage.";
        iters=n_use))
    valid < n_use ÷ 2 && @warn "$(n_use - valid)/$n_use posterior draws non-stationary, skipped"

    # Compute posterior central tendency and credible intervals from valid draws
    sim_valid = @view sim[valid_idx, :, :]
    alpha_half = (1 - T(conf_level)) / 2
    _central = est_central == :median ? median : mean

    point = Matrix{T}(undef, h, n)
    ci_lower = Matrix{T}(undef, h, n)
    ci_upper = Matrix{T}(undef, h, n)

    @inbounds for hi in 1:h, j in 1:n
        d = @view sim_valid[:, hi, j]
        point[hi, j] = _central(d)
        ci_lower[hi, j] = quantile(d, alpha_half)
        ci_upper[hi, j] = quantile(d, 1 - alpha_half)
    end

    BVARForecast{T}(point, ci_lower, ci_upper, h, T(conf_level), est_central, post.varnames,
                    store_draws ? copy(sim_valid) : nothing, post.dates)
end

# =============================================================================
# Reproducibility (T246 / #345)
# =============================================================================

"""
    reproduce(post::BVARPosterior) -> ReproReport

Re-draw the posterior from the manifest's recorded seed and settings and check it
matches the stored `B_draws`/`Sigma_draws` bit-for-bit. Self-contained: the
posterior stores its data, lag order, prior, and sampler. Requires the posterior
to have been estimated with `estimate_bvar(Y, p; seed=N)`; without a recorded seed
the report's `matched` is `missing`.

```julia
post = estimate_bvar(Y, 2; n_draws=500, seed=20260717)
reproduce(post)   # ReproReport: PASS
```
"""
function reproduce(post::BVARPosterior)
    m = post.manifest
    m === nothing && return _no_manifest_report("BVARPosterior")
    m.seed === nothing && return _no_seed_report(m, "estimate_bvar(Y, p; seed=N)")
    hyperopt = Symbol(get(m.settings, "hyperopt", "glp"))
    hd = get(m.settings, "hyper", nothing)
    hyper = if hd isa AbstractDict
        MinnesotaHyperparameters(;
            tau=Float64(hd["tau"]), decay=Float64(hd["decay"]),
            lambda=Float64(hd["lambda"]), mu=Float64(hd["mu"]),
            omega=Float64(hd["omega"]))
    else
        nothing
    end
    fresh = estimate_bvar(post.data, post.p;
                          n_draws=post.n_draws, sampler=post.sampler, prior=post.prior,
                          hyper=hyper, hyperopt=hyperopt,
                          burnin=Int(get(m.settings, "burnin", 0)),
                          thin=Int(get(m.settings, "thin", 1)),
                          varnames=post.varnames, seed=m.seed)
    diffs = [_repro_field_diff("B_draws", post.B_draws, fresh.B_draws),
             _repro_field_diff("Sigma_draws", post.Sigma_draws, fresh.Sigma_draws)]
    return _finalize_repro(diffs, m)
end
