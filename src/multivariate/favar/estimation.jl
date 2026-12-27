# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Two-step FAVAR estimation following Bernanke, Boivin & Eliasz (2005).

Step 1: Extract r factors from the large panel X via PCA.
Step 2: Remove double-counting by regressing factors on Y_key, keeping residuals
         as "slow-moving" factors F_tilde.
Step 3: Estimate VAR(p) on [F_tilde, Y_key].

References:
- Bernanke, B. S., Boivin, J., & Eliasz, P. (2005). Measuring the Effects of
  Monetary Policy: A Factor-Augmented Vector Autoregressive (FAVAR) Approach.
  Quarterly Journal of Economics, 120(1), 387-422.
"""

# =============================================================================
# Two-Step FAVAR Estimation
# =============================================================================

"""
    estimate_favar(X, Y_key, r, p; method=:two_step, panel_varnames=nothing) -> FAVARModel
    estimate_favar(X, key_indices::Vector{Int}, r, p; ...) -> FAVARModel

Estimate a Factor-Augmented VAR (Bernanke, Boivin & Eliasz, 2005).

# Two-Step Algorithm (BBE 2005)
1. Extract `r` factors from panel `X` via PCA (`estimate_factors`)
2. Remove double-counting: regress each factor on `Y_key`, use residuals
   as slow-moving factors `F_tilde`
3. Estimate VAR(p) on augmented system `[F_tilde, Y_key]`

# Bayesian Algorithm (`method=:bayesian`, BBE 2005 Section IV)
Gibbs sampler over `(B, Σ)`, the loadings `Λ`, and the factor path `F`, with the factors
initialized by PCA and drawn by Carter–Kohn FFBS. The measurement equation is BBE's

    X_t = Λ F_t + Λ_y Y_t^key + e_t

The direct loading `Λ_y` is the Bayesian counterpart of the two-step path's
double-counting removal: it stops the factors from absorbing the key variables' own
variation, which would otherwise leave `F` nearly collinear with `Y_key` and make the VAR
coefficient posterior explode. Its draws are stored as `lambda_y_draws`
(rescaled to the VAR's original `Y_key` units) and `favar_panel_irf` adds the
direct channel `Λ_y · y_irf` to the panel mapping.

Identification uses the BBE normalization `Λ[anchor, :] = I_r`, `Λ_y[anchor, :] = 0`,
where `anchor` is the first `r` columns of `X` that are not key variables. **The ordering
of `X` therefore matters**: put `r` slow-moving series that are informative about, and not
collinear in, the factors first, and read factor `i` as the common component of anchor
series `i`. Estimation throws an `ArgumentError` if that loading block is numerically
singular, or if fewer than `r` non-key columns are available.

# Arguments
- `X`: Panel data matrix (T x N) — large cross-section of macroeconomic variables
- `Y_key`: Key observed variables (T x n_key) or column indices into X
- `r`: Number of latent factors to extract
- `p`: VAR lag order

# Keyword Arguments
- `method::Symbol=:two_step`: Estimation method (`:two_step` or `:bayesian`).
- `panel_varnames::Union{Nothing, Vector{String}}=nothing`: Names for the N panel variables.
- `slow_indices::Union{Nothing, Vector{Int}}=nothing`: Column indices of slow-moving panel series used in BBE (2005) slow-factor rotation (defaults to non-key columns when `nothing`).
- `n_draws::Int=5000`: Number of posterior draws (Bayesian Gibbs path).
- `burnin::Int=1000`: Burn-in draws (Bayesian Gibbs path).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed for reproducible Bayesian Gibbs sampling.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator used when `seed=nothing`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
`FAVARModel{T}` (for `:two_step`) or `BayesianFAVARPosterior{T}` (for `:bayesian`) with estimated VAR on `[F_tilde, Y_key]`, factor loadings,
and panel variable metadata for panel-wide IRF mapping.

# Examples
```julia
X = randn(200, 50)    # 200 obs, 50 variables
Y_key = X[:, [1, 5]]  # 2 key variables
favar = estimate_favar(X, Y_key, 3, 2)

# Or using column indices:
favar = estimate_favar(X, [1, 5], 3, 2)

# IRFs (via to_var delegation):
irf_result = irf(favar, 20)

# Panel-wide IRFs (all 50 variables):
panel_irfs = favar_panel_irf(favar, irf_result)
```
"""
function estimate_favar(X::AbstractMatrix{T}, Y_key::AbstractMatrix{T}, r::Int, p::Int;
    method::Symbol=:two_step,
    panel_varnames::Union{Nothing, Vector{String}}=nothing,
    slow_indices::Union{Nothing, AbstractVector{<:Integer}}=nothing,
    n_draws::Int=5000,
    burnin::Int=1000,
    dates::Union{Nothing, AbstractVector}=nothing,
    seed::Union{Integer,Nothing}=nothing,
    rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)

    # --- Validate inputs ---
    _validate_data(X, "X")
    _validate_data(Y_key, "Y_key")

    T_obs, N = size(X)
    T_key, n_key = size(Y_key)

    T_obs == T_key || throw(ArgumentError(
        "X has $T_obs rows but Y_key has $T_key rows; they must match"))
    r >= 1 || throw(ArgumentError("Number of factors r must be >= 1"))
    r <= N || throw(ArgumentError(
        "Number of factors r=$r exceeds number of panel variables N=$N"))
    p >= 1 || throw(ArgumentError("VAR lag order p must be >= 1"))

    n_aug = r + n_key
    k_aug = 1 + n_aug * p
    T_eff = T_obs - p
    method in (:two_step, :bayesian) || throw(ArgumentError(
        "method must be :two_step or :bayesian, got :$method"))
    min_T_eff = method === :bayesian ? (k_aug + n_aug + 1) : (k_aug + 1)
    T_eff >= min_T_eff || throw(ArgumentError(
        "Not enough observations (T=$T_obs, T_eff=$T_eff) for FAVAR($p) with $n_aug augmented " *
        "variables (k=$k_aug regressors per equation; need T_obs >= $(p + min_T_eff) for method=:$method)"))

    # --- Determine panel variable names ---
    pvn = something(panel_varnames, ["X$i" for i in 1:N])
    length(pvn) == N || throw(ArgumentError(
        "panel_varnames has $(length(pvn)) entries but X has $N columns"))

    # --- Try to identify Y_key columns in X ---
    Y_key_indices = _find_key_indices(X, Y_key)

    # --- Build augmented variable names ---
    factor_names = ["F$i" for i in 1:r]
    key_names = if !isempty(Y_key_indices) && all(idx -> 1 <= idx <= N, Y_key_indices)
        [pvn[idx] for idx in Y_key_indices]
    else
        ["Y$i" for i in 1:n_key]
    end
    aug_varnames = vcat(factor_names, key_names)

    dts = _coerce_model_dates(dates; len=T_obs)

    if method == :bayesian
        result = _estimate_favar_bayesian(Matrix{T}(X), Matrix{T}(Y_key), r, p,
            n_draws, burnin, pvn, Y_key_indices, aug_varnames, rng;
            dates=dts, slow_indices=slow_indices)
        return _with_manifest(result, capture_manifest(; seed=seed,
            settings=Dict{String,Any}("n_draws" => n_draws, "burnin" => burnin,
                                      "method" => "bayesian")))
    end

    # --- Two-Step Estimation (Bernanke, Boivin & Eliasz 2005, §III.A) ---

    # Step 1: Extract r principal components C_hat from full panel X (standardized)
    fm = estimate_factors(X, r; standardize=true, dates=dts)
    F_raw = fm.factors           # T_obs x r

    # Step 2: BBE (2005) slow-moving purging:
    # Extract slow-moving factors F_slow from slow_indices (default: all non-key panel columns),
    # regress C_hat = a + F_slow * b_F + Y_key * b_Y + e, and form F_tilde = C_hat - (Y_key - Y_bar) * b_Y.
    slow_idx = if slow_indices !== nothing
        sidx = collect(Int, slow_indices)
        all(i -> 1 <= i <= N, sidx) || throw(ArgumentError(
            "slow_indices must be in [1, $N]"))
        length(sidx) >= r || throw(ArgumentError(
            "slow_indices must contain at least r=$r variables, got $(length(sidx))"))
        sidx
    else
        setdiff(1:N, Y_key_indices)
    end
    F_slow = length(slow_idx) >= r ?
        estimate_factors(@view(X[:, slow_idx]), r; standardize=true).factors : nothing
    F_tilde, _ = _remove_double_counting(F_raw, Y_key, F_slow)

    # Estimate panel measurement equation on standardized X:
    #   X_std = c_X + F_tilde * Lambda' + (Y_key - Y_bar) * Lambda_y' + e
    # so genuinely slow variables have Lambda_y ≈ 0 while fast variables capture direct Y_key loadings.
    X_std = _standardize(X)
    σ_X = max.(vec(std(X; dims=1)), T(1e-10))
    Y_mean = mean(Y_key; dims=1)
    Y_cent = Y_key .- Y_mean
    W_meas = hcat(ones(T, T_obs), F_tilde, Y_cent)
    WtW_meas_inv = Matrix{T}(robust_inv(Symmetric((W_meas' * W_meas + (W_meas' * W_meas)') / T(2)); silent=true))
    Theta_meas = WtW_meas_inv * (W_meas' * X_std)   # (1 + r + n_key) x N
    Lambda = Matrix{T}(permutedims(Theta_meas[2:(1 + r), :]))
    Lambda_y = Matrix{T}(permutedims(Theta_meas[(2 + r):end, :]))

    # When slow_indices were explicitly specified, impose exact BBE slow-moving restriction
    # Lambda_y[i, :] = 0 for i ∈ slow_idx and re-estimate Lambda[i, :] on [1, F_tilde] alone.
    if slow_indices !== nothing
        W_slow = hcat(ones(T, T_obs), F_tilde)
        WtW_slow_inv = Matrix{T}(robust_inv(Symmetric((W_slow' * W_slow + (W_slow' * W_slow)') / T(2)); silent=true))
        Theta_slow = WtW_slow_inv * (W_slow' * @view(X_std[:, slow_idx]))
        for (pos_s, col_s) in enumerate(slow_idx)
            Lambda[col_s, :] = @view Theta_slow[2:(1 + r), pos_s]
            Lambda_y[col_s, :] .= zero(T)
        end
    end

    # Pin key-variable panel columns to exact identity in standardized X units
    for (k_idx, panel_idx) in enumerate(Y_key_indices)
        (1 <= panel_idx <= N) || continue
        Lambda[panel_idx, :] .= zero(T)
        Lambda_y[panel_idx, :] .= zero(T)
        Lambda_y[panel_idx, k_idx] = one(T) / σ_X[panel_idx]
    end

    # Step 3: Estimate VAR on [F_tilde, Y_key]
    Y_aug = hcat(F_tilde, Y_key)

    var_model = estimate_var(Y_aug, p; check_stability=false, varnames=aug_varnames)

    # Compute log-likelihood
    T_eff = effective_nobs(var_model)
    n_var = n_aug
    Sigma_ml = (var_model.U'var_model.U) / T_eff
    log_det = logdet_safe(Sigma_ml)
    loglik = -T_eff / 2 * (n_var * log(T(2pi)) + log_det + n_var)

    _favar_check_boundary_roots("estimate_favar", var_model.B, n_var, p)

    FAVARModel{T}(
        Y_aug,
        p,
        var_model.B,
        var_model.U,
        var_model.Sigma,
        aug_varnames,
        Matrix{T}(X),
        pvn,
        Y_key_indices,
        r,
        n_key,
        F_tilde,
        Lambda,
        Lambda_y,
        fm,
        var_model.aic,
        var_model.bic,
        loglik,
        dts
    )
end

# =============================================================================
# Column Index Dispatch
# =============================================================================

"""
    estimate_favar(X, key_indices::Vector{Int}, r, p; kwargs...) -> FAVARModel or BayesianFAVARPosterior

Estimate FAVAR where key variables are specified as column indices of X.
"""
function estimate_favar(X::AbstractMatrix{T}, key_indices::AbstractVector{<:Integer}, r::Int, p::Int;
    kwargs...) where {T<:AbstractFloat}

    N = size(X, 2)
    key_idx_vec = collect(Int, key_indices)
    for idx in key_idx_vec
        1 <= idx <= N || throw(ArgumentError(
            "Key variable index $idx is out of range [1, $N]"))
    end

    Y_key = X[:, key_idx_vec]
    # Pass panel_varnames if given in kwargs, and store key_indices
    result = estimate_favar(X, Y_key, r, p; kwargs...)

    # For BayesianFAVARPosterior, Y_key_indices are already set correctly from the main function
    if result isa BayesianFAVARPosterior
        # Override Y_key_indices with the explicit indices
        return BayesianFAVARPosterior{T}(
            result.B_draws,
            result.Sigma_draws,
            result.factor_draws,
            result.loadings_draws,
            result.lambda_y_draws,
            result.X_panel,
            result.panel_varnames,
            key_idx_vec,
            result.n_factors,
            result.n_key,
            result.n,
            result.p,
            result.data,
            result.varnames,
            result.dates,
            result.manifest
        )
    end

    # Override Y_key_indices with the explicit indices for FAVARModel
    FAVARModel{T}(
        result.Y,
        result.p,
        result.B,
        result.U,
        result.Sigma,
        result.varnames,
        result.X_panel,
        result.panel_varnames,
        key_idx_vec,
        result.n_factors,
        result.n_key,
        result.factors,
        result.loadings,
        result.Lambda_y,
        result.factor_model,
        result.aic,
        result.bic,
        result.loglik,
        result.dates
    )
end

estimate_favar(X::AbstractMatrix, key_indices::AbstractVector{<:Integer}, r::Int, p::Int; kwargs...) =
    estimate_favar(Float64.(X), key_indices, r, p; kwargs...)

# Manual float fallback for two AbstractMatrix arguments
# (@float_fallback only handles a single AbstractMatrix argument)
function estimate_favar(X::AbstractMatrix, Y_key::AbstractMatrix, r::Int, p::Int; kwargs...)
    estimate_favar(Float64.(X), Float64.(Y_key), r, p; kwargs...)
end

# =============================================================================
# Internal Helpers
# =============================================================================

"""
    _find_key_indices(X, Y_key) -> Vector{Int}

Try to identify which columns of X correspond to Y_key by exact column matching.
Returns empty vector if no match is found.
"""
function _find_key_indices(X::AbstractMatrix{T}, Y_key::AbstractMatrix{T}) where {T}
    N = size(X, 2)
    n_key = size(Y_key, 2)
    indices = Int[]

    for j in 1:n_key
        y_col = @view Y_key[:, j]
        found = false
        for i in 1:N
            x_col = @view X[:, i]
            if x_col == y_col
                push!(indices, i)
                found = true
                break
            end
        end
        if !found
            push!(indices, 0)
        end
    end

    # Only return valid indices if all were found
    all(idx -> idx > 0, indices) ? indices : Int[]
end

"""
    _remove_double_counting(F_raw, Y_key, F_slow=nothing) -> (F_tilde, B_y)

Remove the direct `Y_key` component from `F_raw` following Bernanke, Boivin & Eliasz (2005, §III.A).
When slow-moving factors `F_slow` are supplied, estimates the multiple regression
`F_raw = α + F_slow * B_F + Y_key * B_y + e` and returns `F_tilde = F_raw - (Y_key - Ȳ) * B_y`,
preserving genuine endogenous co-movement `Cov(F_slow, Y_key)`. When `F_slow === nothing`, falls
back to regressing `F_raw` on `[1, Y_key]`.
"""
function _remove_double_counting(F_raw::Matrix{T}, Y_key::AbstractMatrix{T},
                                 F_slow::Union{Nothing,AbstractMatrix{T}}=nothing) where {T}
    T_obs, r = size(F_raw)
    n_key = size(Y_key, 2)
    Y_mean = mean(Y_key; dims=1)
    Y_cent = Y_key .- Y_mean

    F_tilde = Matrix{T}(undef, T_obs, r)
    B_y = Matrix{T}(undef, n_key, r)

    if F_slow !== nothing && size(F_slow, 1) == T_obs && size(F_slow, 2) >= 1
        r_s = size(F_slow, 2)
        Z = hcat(ones(T, T_obs), F_slow, Y_cent)
        ZtZ = Z' * Z
        ZtZ_inv = Matrix{T}(robust_inv(Symmetric((ZtZ + ZtZ') / T(2)); silent=true))
        for j in 1:r
            f_j = @view F_raw[:, j]
            beta = ZtZ_inv * (Z' * f_j)
            by_j = @view beta[(2 + r_s):end]
            B_y[:, j] = by_j
            F_tilde[:, j] = f_j .- Y_cent * by_j
        end
    else
        Z = hcat(ones(T, T_obs), Y_cent)
        ZtZ = Z' * Z
        ZtZ_inv = Matrix{T}(robust_inv(Symmetric((ZtZ + ZtZ') / T(2)); silent=true))
        for j in 1:r
            f_j = @view F_raw[:, j]
            beta = ZtZ_inv * (Z' * f_j)
            by_j = @view beta[2:end]
            B_y[:, j] = by_j
            F_tilde[:, j] = f_j .- Z * beta
        end
    end

    (F_tilde, B_y)
end

# =============================================================================
# Bayesian FAVAR Estimation (BBE 2005, Section IV)
# =============================================================================

# PSD-robust matrix square root L (L*L' = PSD projection of M) for the FFBS conditional-
# covariance draws. Conditional covariances are PSD in exact arithmetic but a poor Gibbs draw
# (near-singular Σ_ηη or a near-explosive VAR) can make them slightly indefinite; clipping the
# eigenvalues at zero keeps the sampler from throwing on a single bad sweep.
function _favar_state_chol(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    Ms = T(0.5) * (M + M')
    E = eigen(Symmetric(Ms))
    E.vectors * Diagonal(sqrt.(max.(E.values, zero(T))))
end

"""
    _favar_ffbs(X_std, Lambda, A_lags, Sigma_eta, sigma2_e, r, p, drift, rng) -> Matrix

Exact Durbin–Koopman (2002) simulation smoother for the FAVAR factor path
`F_{1:T} | X_std, Λ, A_{1:p}, Σ_η, σ²_e, drift`, handling arbitrary lag order `p ≥ 1`
and singular companion state noise `Q` exactly in O(T).

Uses Jungbacker–Koopman (2015) diagonal-`H` observation collapse onto the `r`-dimensional
sufficient statistic `y_red_t = L_M⁻¹ (Λ' diag(σ²_e⁻¹) y_t)` (reducing per-step innovation
factorizations from O(N³) SVDs to O(r³) Cholesky on `F_t = Z_r P_{11} Z_r' + I_r`),
Joseph-stabilized covariance updates, and the Durbin–Koopman disturbance smoother (zero
`P_{t+1|t}` inversions). Falls back to an exact banded precision-matrix sampler
(Chan & Jeliazkov 2009) only if an explosive VAR draw overflows unconditional simulation.
"""
function _favar_ffbs(X_std::AbstractMatrix{T}, Lambda::AbstractMatrix{T},
                     A_lags::Vector{Matrix{T}}, Sigma_eta::AbstractMatrix{T},
                     sigma2_e::AbstractVector{T}, r::Int, p::Int,
                     drift::AbstractMatrix{T},
                     rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    T_obs, N = size(X_std)
    sd = r * p

    # Companion transition matrix & state covariance
    T_mat = zeros(T, sd, sd)
    @inbounds for l in 1:p
        T_mat[1:r, ((l - 1) * r + 1):(l * r)] = A_lags[l]
    end
    if p > 1
        @inbounds for i in 1:(sd - r)
            T_mat[r + i, i] = one(T)
        end
    end
    Sigma_eta_sym = Matrix{T}(T(0.5) * (Sigma_eta + Sigma_eta'))
    Q = zeros(T, sd, sd)
    Q[1:r, 1:r] = Sigma_eta_sym

    P0 = _compute_unconditional_covariance(T_mat, Q, sd)
    P_init = all(isfinite, P0) ? Matrix{T}(T(0.5) * (P0 + P0')) : Matrix{T}(I, sd, sd) * T(1e6)

    # Diagonal-H sufficient-statistic collapse (O(N r^2) once, zero N × N matrices):
    #   M_obs = Λ' diag(σ²_e⁻¹) Λ = L_M L_M'  (or rank-revealed eigen if Λ is rank-deficient)
    inv_sig2 = Vector{T}(undef, N)
    sd_e = Vector{T}(undef, N)
    @inbounds for j in 1:N
        s2 = max(sigma2_e[j], T(1e-12))
        inv_sig2[j] = one(T) / s2
        sd_e[j] = sqrt(s2)
    end
    Lam_inve = Matrix{T}(undef, N, r)
    @inbounds for k in 1:r, j in 1:N
        Lam_inve[j, k] = Lambda[j, k] * inv_sig2[j]
    end
    M_obs = Matrix{T}(Lambda' * Lam_inve)
    _symmetrize!(M_obs)

    cf_M = cholesky(Symmetric(M_obs); check=false)
    use_chol_M = issuccess(cf_M)
    r_eff = r
    Z_r = Matrix{T}(undef, 0, r)
    M_proj = Matrix{T}(undef, 0, r)   # maps Λ' D⁻¹ y -> y_red (r_eff × r)
    if use_chol_M
        dmin = minimum(abs, diag(cf_M.factors))
        dmax = maximum(abs, diag(cf_M.factors))
        use_chol_M = dmin > T(1e-7) * max(dmax, zero(T)) && dmin > zero(T)
    end
    if use_chol_M
        L_M = cf_M.L
        Z_r = Matrix{T}(L_M')
        # M_proj = L_M⁻¹ so y_red = M_proj * (Lam_inve' * y)
        M_proj = Matrix{T}(I, r, r)
        ldiv!(L_M, M_proj)
    else
        E_M = eigen(Symmetric(M_obs))
        lmax = isempty(E_M.values) ? zero(T) : maximum(E_M.values)
        pos = lmax > zero(T) ? findall(>(T(1e-12) * lmax), E_M.values) : Int[]
        r_eff = length(pos)
        if r_eff > 0
            V_pos = E_M.vectors[:, pos]
            s_pos = sqrt.(E_M.values[pos])
            Z_r = Matrix{T}(Diagonal(s_pos) * V_pos')
            M_proj = Matrix{T}(Diagonal(one(T) ./ s_pos) * V_pos')
        end
    end

    # Step 1: Unconditional simulation (a_plus, y_plus) with zero drift and a_0 = 0
    cf_P0 = cholesky(Symmetric(P_init); check=false)
    L0 = issuccess(cf_P0) ? Matrix{T}(cf_P0.L) : _favar_state_chol(P_init)
    cf_eta = cholesky(Symmetric(Sigma_eta_sym); check=false)
    L_eta = issuccess(cf_eta) ? Matrix{T}(cf_eta.L) : _favar_state_chol(Sigma_eta_sym)

    z_sd = Vector{T}(undef, sd)
    z_r = Vector{T}(undef, r)
    eta_r = Vector{T}(undef, r)
    z_N = Vector{T}(undef, N)
    s_cur = Vector{T}(undef, sd)
    top_r = Vector{T}(undef, r)

    randn!(rng, z_sd)
    mul!(s_cur, L0, z_sd)

    a_plus = Matrix{T}(undef, r, T_obs)
    Y_star = Matrix{T}(undef, N, T_obs)
    max_aplus = zero(T)
    sim_ok = true

    for t in 1:T_obs
        fill!(top_r, zero(T))
        for l in 1:p
            s_block = @view s_cur[((l - 1) * r + 1):(l * r)]
            mul!(top_r, A_lags[l], s_block, one(T), one(T))
        end
        randn!(rng, z_r)
        mul!(eta_r, L_eta, z_r)
        @inbounds for i in 1:r
            top_r[i] += eta_r[i]
        end
        @inbounds for i in sd:-1:(r + 1)
            s_cur[i] = s_cur[i - r]
        end
        @inbounds for i in 1:r
            val = top_r[i]
            s_cur[i] = val
            a_plus[i, t] = val
            av = abs(val)
            if !isfinite(av)
                sim_ok = false
            elseif av > max_aplus
                max_aplus = av
            end
        end
        randn!(rng, z_N)
        @views mul!(Y_star[:, t], Lambda, s_cur[1:r])
        @inbounds for j in 1:N
            Y_star[j, t] = X_std[t, j] - (Y_star[j, t] + sd_e[j] * z_N[j])
        end
    end

    # Explosive-draw guard: fall back to exact banded precision-matrix sampling if
    # unconditional simulation overflowed or would lose floating-point precision.
    if !sim_ok || max_aplus > T(1e7) || !all(isfinite, Y_star)
        return _favar_precision_sample(X_std, Lam_inve, M_obs, A_lags, Sigma_eta_sym,
                                       P_init, r, p, drift, rng)
    end

    # Degenerate zero-loading case: no observation information, smooth = prior mean
    if r_eff == 0
        F_samp = Matrix{T}(undef, T_obs, r)
        a_t = zeros(T, sd)
        a_pred = Vector{T}(undef, sd)
        for t in 1:T_obs
            mul!(a_pred, T_mat, a_t)
            @inbounds for i in 1:r
                a_pred[i] += drift[t, i]
            end
            copyto!(a_t, a_pred)
            @inbounds for i in 1:r
                F_samp[t, i] = a_plus[i, t] + a_t[i]
            end
        end
        return F_samp
    end

    # Collapse Y_star (N × T_obs) -> y_red (r_eff × T_obs) via a single BLAS3 GEMM
    y_red = M_proj * (Lam_inve' * Y_star)

    # Step 2: Forward Kalman filter on collapsed r_eff-dimensional system (H_red = I)
    # with pre-allocated buffers and Joseph covariance updates.
    a_filt = Matrix{T}(undef, sd, T_obs)
    P_filt = Array{T,3}(undef, sd, sd, T_obs)
    finv_v = Matrix{T}(undef, r_eff, T_obs)
    K_store = Array{T,3}(undef, sd, r_eff, T_obs)

    a_t = zeros(T, sd)
    P_t = copy(P_init)
    a_pred = Vector{T}(undef, sd)
    P_pred = Matrix{T}(undef, sd, sd)
    P_tmp = Matrix{T}(undef, sd, sd)
    PZt = Matrix{T}(undef, sd, r_eff)
    F_obs = Matrix{T}(undef, r_eff, r_eff)
    v_t = Vector{T}(undef, r_eff)
    fv_t = Vector{T}(undef, r_eff)
    rhs_K = Matrix{T}(undef, r_eff, sd)
    K_t = Matrix{T}(undef, sd, r_eff)
    IKZ = Matrix{T}(undef, sd, sd)
    KZr = Matrix{T}(undef, sd, r)

    for t in 1:T_obs
        mul!(a_pred, T_mat, a_t)
        @inbounds for i in 1:r
            a_pred[i] += drift[t, i]
        end
        mul!(P_tmp, T_mat, P_t)
        mul!(P_pred, P_tmp, T_mat')
        @inbounds for j in 1:r, i in 1:r
            P_pred[i, j] += Sigma_eta_sym[i, j]
        end
        _symmetrize!(P_pred)

        # Innovation: v_t = y_red[:, t] - Z_r * a_pred[1:r]
        @views mul!(v_t, Z_r, a_pred[1:r])
        @inbounds for i in 1:r_eff
            v_t[i] = y_red[i, t] - v_t[i]
        end

        # Innovation covariance F_obs = Z_r * P_pred[1:r, 1:r] * Z_r' + I_{r_eff} (λ_min ≥ 1)
        @views mul!(PZt, P_pred[:, 1:r], Z_r')
        @views mul!(F_obs, Z_r, PZt[1:r, :])
        @inbounds for i in 1:r_eff
            F_obs[i, i] += one(T)
        end
        _symmetrize!(F_obs)
        L_F = safe_cholesky(F_obs; silent=true)

        # Solve F_obs⁻¹ v_t and K_t = PZt * F_obs⁻¹ via triangular solves
        copyto!(fv_t, v_t)
        ldiv!(L_F, fv_t)
        ldiv!(L_F', fv_t)
        @inbounds finv_v[:, t] = fv_t

        @inbounds for j in 1:sd, i in 1:r_eff
            rhs_K[i, j] = PZt[j, i]
        end
        ldiv!(L_F, rhs_K)
        ldiv!(L_F', rhs_K)
        @inbounds for j in 1:r_eff, i in 1:sd
            K_t[i, j] = rhs_K[j, i]
        end
        @inbounds K_store[:, :, t] = K_t

        # State & Joseph covariance update: P_t = (I - K Z) P_pred (I - K Z)' + K K'
        copyto!(a_t, a_pred)
        mul!(a_t, K_t, v_t, one(T), one(T))

        mul!(KZr, K_t, Z_r)
        fill!(IKZ, zero(T))
        @inbounds for i in 1:sd
            IKZ[i, i] = one(T)
        end
        @inbounds for j in 1:r, i in 1:sd
            IKZ[i, j] -= KZr[i, j]
        end
        mul!(P_tmp, IKZ, P_pred)
        mul!(P_t, P_tmp, IKZ')
        mul!(P_t, K_t, K_t', one(T), one(T))
        _symmetrize!(P_t)

        @inbounds a_filt[:, t] = a_t
        @inbounds P_filt[:, :, t] = P_t
    end

    # Step 3: Durbin–Koopman disturbance smoother (zero P_pred inversions!)
    #   a_{t|T} = a_{t|t} + P_{t|t} r_t^{filt}
    #   r_t^{pred} = r_t^{filt} + Z' (F_t⁻¹ v_t - K_t' r_t^{filt})
    #   r_{t-1}^{filt} = T_mat' r_t^{pred}
    F_samp = Matrix{T}(undef, T_obs, r)
    r_vec = zeros(T, sd)
    r_next = Vector{T}(undef, sd)
    e_t = Vector{T}(undef, r_eff)
    Pr_top = Vector{T}(undef, r)

    for t in T_obs:-1:1
        # Top-r smoothed state of y* added to unconditional draw a_plus
        @views mul!(Pr_top, P_filt[1:r, :, t], r_vec)
        @inbounds for i in 1:r
            F_samp[t, i] = a_plus[i, t] + a_filt[i, t] + Pr_top[i]
        end
        if t > 1
            @views mul!(e_t, K_store[:, :, t]', r_vec)
            @inbounds for i in 1:r_eff
                e_t[i] = finv_v[i, t] - e_t[i]
            end
            @views mul!(r_vec[1:r], Z_r', e_t, one(T), one(T))
            mul!(r_next, T_mat', r_vec)
            copyto!(r_vec, r_next)
        end
    end

    return F_samp
end

# Exact Chan–Jeliazkov (2009) banded precision-matrix fallback for explosive VAR draws
# where unconditional forward simulation would overflow. Uses pure-Julia lower-banded
# Cholesky (column-contiguous) so it works for all AbstractFloat types with zero LAPACK risk.
function _favar_precision_sample(X_std::AbstractMatrix{T}, Lam_inve::Matrix{T},
                                 M_obs::Matrix{T}, A_lags::Vector{Matrix{T}},
                                 Sigma_eta_sym::Matrix{T}, P_init::Matrix{T},
                                 r::Int, p::Int, drift::AbstractMatrix{T},
                                 rng::AbstractRNG) where {T<:AbstractFloat}
    T_obs = size(X_std, 1)
    n_blocks = T_obs + p
    N_z = n_blocks * r
    kd = (p + 1) * r - 1
    LB = zeros(T, kd + 1, N_z)   # lower-band storage: LB[1 + i - j, j] = K[i, j] for i >= j
    rhs = zeros(T, N_z)

    @inline function _add_lower_band!(LB::Matrix{T}, i::Int, j::Int, val::T) where {T}
        if i >= j
            @inbounds LB[1 + i - j, j] += val
        end
    end

    # Prior precision on s_0 = [F_0; F_{-1}; ...; F_{1-p}]; block b ∈ 1:p holds F_{b-p},
    # so companion lag l ∈ 1:p maps to block (p + 1 - l).
    P0_inv = Matrix{T}(robust_inv(Hermitian(P_init); silent=true))
    _symmetrize!(P0_inv)
    for l2 in 1:p, l1 in 1:p
        b1 = p + 1 - l1
        b2 = p + 1 - l2
        r1 = (b1 - 1) * r
        r2 = (b2 - 1) * r
        c1 = (l1 - 1) * r
        c2 = (l2 - 1) * r
        @inbounds for j in 1:r, i in 1:r
            _add_lower_band!(LB, r1 + i, r2 + j, P0_inv[c1 + i, c2 + j])
        end
    end

    # State transitions: F_t - ∑_{l=1}^p A_l F_{t-l} = d_t + η_t, η_t ~ N(0, Σ_η)
    L_eta = safe_cholesky(Sigma_eta_sym; silent=true)
    Sinv = Matrix{T}(I, r, r)
    ldiv!(L_eta, Sinv)
    Sinv = Sinv' * Sinv
    _symmetrize!(Sinv)

    C_blocks = Vector{Matrix{T}}(undef, p + 1)
    C_blocks[1] = Matrix{T}(I, r, r)
    for l in 1:p
        C_blocks[l + 1] = -A_lags[l]
    end
    CtSC = [Matrix{T}(C_blocks[a]' * Sinv * C_blocks[b]) for a in 1:(p + 1), b in 1:(p + 1)]
    CtS = [Matrix{T}(C_blocks[a]' * Sinv) for a in 1:(p + 1)]
    dt_vec = Vector{T}(undef, r)
    rhs_blk = Vector{T}(undef, r)

    for t in 1:T_obs
        @inbounds for i in 1:r
            dt_vec[i] = drift[t, i]
        end
        for a in 0:p
            ba = p + t - a
            oa = (ba - 1) * r
            mul!(rhs_blk, CtS[a + 1], dt_vec)
            @inbounds for i in 1:r
                rhs[oa + i] += rhs_blk[i]
            end
            for b in 0:p
                bb = p + t - b
                ob = (bb - 1) * r
                Mab = CtSC[a + 1, b + 1]
                @inbounds for j in 1:r, i in 1:r
                    _add_lower_band!(LB, oa + i, ob + j, Mab[i, j])
                end
            end
        end
    end

    # Observation likelihood: Λ' D⁻¹ Λ on diagonal block p+t, Λ' D⁻¹ X_t on rhs
    obs_rhs = Lam_inve' * X_std'   # r × T_obs
    for t in 1:T_obs
        o = (p + t - 1) * r
        @inbounds for j in 1:r
            rhs[o + j] += obs_rhs[j, t]
            for i in j:r
                _add_lower_band!(LB, o + i, o + j, M_obs[i, j])
            end
        end
    end

    # In-place lower-banded Cholesky L L' = K_prec
    diag_floor = T(1e-12)
    @inbounds for j in 1:N_z
        d_jj = LB[1, j]
        l_jj = d_jj > diag_floor ? sqrt(d_jj) : sqrt(diag_floor)
        LB[1, j] = l_jj
        inv_l = one(T) / l_jj
        m = min(kd, N_z - j)
        for d in 1:m
            LB[1 + d, j] *= inv_l
        end
        for c in 1:m
            l_kj = LB[1 + c, j]
            k = j + c
            for d in c:m
                LB[1 + d - c, k] -= LB[1 + d, j] * l_kj
            end
        end
    end

    # Forward solve L * y = rhs
    y = copy(rhs)
    @inbounds for j in 1:N_z
        yj = y[j] / LB[1, j]
        y[j] = yj
        m = min(kd, N_z - j)
        for d in 1:m
            y[j + d] -= LB[1 + d, j] * yj
        end
    end

    # Single backward solve L' * x = y + z, z ~ N(0, I) => x ~ N(K_prec⁻¹ rhs, K_prec⁻¹)
    x = Vector{T}(undef, N_z)
    randn!(rng, x)
    @inbounds for i in 1:N_z
        x[i] += y[i]
    end
    @inbounds for j in N_z:-1:1
        s = x[j]
        m = min(kd, N_z - j)
        for d in 1:m
            s -= LB[1 + d, j] * x[j + d]
        end
        x[j] = s / LB[1, j]
    end

    F_samp = Matrix{T}(undef, T_obs, r)
    @inbounds for t in 1:T_obs
        o = (p + t - 1) * r
        for i in 1:r
            F_samp[t, i] = x[o + i]
        end
    end
    return F_samp
end

"""
    _favar_joint_ffbs(X_obs, Lambda, sigma2_e, free_cols, Y_key, B_curr, Sigma_curr, r, p, rng) -> Matrix

Exact Gaussian conditional draw `F_{1:T} | X_{1:T}, Y_{1:T}, Λ, Λ_y, σ²_e, B, Σ` for
Bayesian FAVAR Block 3 via Chan–Jeliazkov (2009) banded precision Cholesky sampling.

Includes BOTH the panel observation equations (over non-key `free_cols`) AND the full joint
VAR(p) likelihood over `[F_t; Y_key,t]` for `t = p+1:T` — capturing `A_{FF}`, `A_{FY}`,
`A_{YF}`, `A_{YY}`, and cross-innovation covariance `Σ_{FY}` exactly, with detailed balance
matching Block 1's `[F_t; Y_key,t]` VAR posterior and zero explosive-draw overflow.
"""
function _favar_joint_ffbs(X_obs::AbstractMatrix{T}, Lambda::AbstractMatrix{T},
                           sigma2_e::AbstractVector{T}, free_cols::Vector{Int},
                           Y_key::AbstractMatrix{T}, B_curr::AbstractMatrix{T},
                           Sigma_curr::AbstractMatrix{T}, r::Int, p::Int,
                           rng::AbstractRNG) where {T<:AbstractFloat}
    T_obs = size(X_obs, 1)
    n_key = size(Y_key, 2)
    n_var = r + n_key
    N_z = T_obs * r
    kd = (p + 1) * r - 1
    LB = zeros(T, kd + 1, N_z)
    rhs = zeros(T, N_z)

    @inline function _add_lb!(LB::Matrix{T}, i::Int, j::Int, val::T) where {T}
        if i >= j
            @inbounds LB[1 + i - j, j] += val
        end
    end

    # Weak initial-period prior on F_{1:p} (Block 1 VAR likelihood conditions on t = 1:p)
    prior_prec = T(1e-2)
    for t in 1:min(p, T_obs)
        o = (t - 1) * r
        @inbounds for i in 1:r
            LB[1, o + i] += prior_prec
        end
    end

    # Panel measurement likelihood over non-key columns: X_obs[t, j] = Λ_j' F_t + e_{tj}
    n_free = length(free_cols)
    if n_free > 0
        Lam_f = Matrix{T}(undef, n_free, r)
        Lam_inve = Matrix{T}(undef, n_free, r)
        X_f = Matrix{T}(undef, T_obs, n_free)
        @inbounds for (idx_f, j) in enumerate(free_cols)
            inv_s2 = one(T) / max(sigma2_e[j], T(1e-12))
            for k in 1:r
                lk = Lambda[j, k]
                Lam_f[idx_f, k] = lk
                Lam_inve[idx_f, k] = lk * inv_s2
            end
            for t in 1:T_obs
                X_f[t, idx_f] = X_obs[t, j]
            end
        end
        M_obs = Matrix{T}(Lam_f' * Lam_inve)
        _symmetrize!(M_obs)
        obs_rhs = Lam_inve' * X_f'   # r × T_obs
        for t in 1:T_obs
            o = (t - 1) * r
            @inbounds for j in 1:r
                rhs[o + j] += obs_rhs[j, t]
                for i in j:r
                    _add_lb!(LB, o + i, o + j, M_obs[i, j])
                end
            end
        end
    end

    # Joint VAR(p) likelihood for t = (p+1):T_obs:
    #   η_t = [F_t - c_F - Σ A_{FF,l} F_{t-l} - Σ A_{FY,l} Y_{t-l};
    #          Y_t - c_Y - Σ A_{YF,l} F_{t-l} - Σ A_{YY,l} Y_{t-l}]
    #       = Σ_{a=0}^p C_a F_{t-a} - g_t ~ N(0, Σ_curr)
    Sigma_sym = Matrix{T}(T(0.5) * (Sigma_curr + Sigma_curr'))
    L_sig = safe_cholesky(Sigma_sym; silent=true)
    Sinv = Matrix{T}(I, n_var, n_var)
    ldiv!(L_sig, Sinv)
    Sinv = Sinv' * Sinv
    _symmetrize!(Sinv)

    C_blocks = Vector{Matrix{T}}(undef, p + 1)
    C0 = zeros(T, n_var, r)
    @inbounds for i in 1:r
        C0[i, i] = one(T)
    end
    C_blocks[1] = C0

    AFY = Vector{Matrix{T}}(undef, p)
    AYY = Vector{Matrix{T}}(undef, p)
    for l in 1:p
        r0 = 2 + (l - 1) * n_var
        Cl = zeros(T, n_var, r)
        # B_curr[r0:(r0+r-1), 1:n_var]' has rows [A_{FF,l}; A_{YF,l}] (n_var × r)
        @views Cl .= -permutedims(B_curr[r0:(r0 + r - 1), 1:n_var])
        C_blocks[l + 1] = Cl
        AFY[l] = permutedims(Matrix{T}(B_curr[(r0 + r):(r0 + n_var - 1), 1:r]))
        AYY[l] = permutedims(Matrix{T}(B_curr[(r0 + r):(r0 + n_var - 1), (r + 1):n_var]))
    end
    c_F = Vector{T}(B_curr[1, 1:r])
    c_Y = Vector{T}(B_curr[1, (r + 1):n_var])

    CtSC = [Matrix{T}(C_blocks[a]' * Sinv * C_blocks[b]) for a in 1:(p + 1), b in 1:(p + 1)]
    CtS = [Matrix{T}(C_blocks[a]' * Sinv) for a in 1:(p + 1)]
    g_t = Vector{T}(undef, n_var)
    rhs_blk = Vector{T}(undef, r)

    for t in (p + 1):T_obs
        @views g_t[1:r] .= c_F
        @views g_t[(r + 1):n_var] .= c_Y .- Y_key[t, :]
        for l in 1:p
            y_lag = @view Y_key[t - l, :]
            @views mul!(g_t[1:r], AFY[l], y_lag, one(T), one(T))
            @views mul!(g_t[(r + 1):n_var], AYY[l], y_lag, one(T), one(T))
        end
        for a in 0:p
            oa = (t - a - 1) * r
            mul!(rhs_blk, CtS[a + 1], g_t)
            @inbounds for i in 1:r
                rhs[oa + i] += rhs_blk[i]
            end
            for b in 0:p
                ob = (t - b - 1) * r
                Mab = CtSC[a + 1, b + 1]
                @inbounds for j in 1:r, i in 1:r
                    _add_lb!(LB, oa + i, ob + j, Mab[i, j])
                end
            end
        end
    end

    # Lower-banded Cholesky L L' = K_prec
    diag_floor = T(1e-12)
    @inbounds for j in 1:N_z
        d_jj = LB[1, j]
        l_jj = d_jj > diag_floor ? sqrt(d_jj) : sqrt(diag_floor)
        LB[1, j] = l_jj
        inv_l = one(T) / l_jj
        m = min(kd, N_z - j)
        for d in 1:m
            LB[1 + d, j] *= inv_l
        end
        for c in 1:m
            l_kj = LB[1 + c, j]
            k = j + c
            for d in c:m
                LB[1 + d - c, k] -= LB[1 + d, j] * l_kj
            end
        end
    end

    # Forward solve L * y = rhs
    y = copy(rhs)
    @inbounds for j in 1:N_z
        yj = y[j] / LB[1, j]
        y[j] = yj
        m = min(kd, N_z - j)
        for d in 1:m
            y[j + d] -= LB[1 + d, j] * yj
        end
    end

    # Backward solve L' * x = y + z, z ~ N(0, I) => x ~ N(K_prec⁻¹ rhs, K_prec⁻¹)
    x = Vector{T}(undef, N_z)
    randn!(rng, x)
    @inbounds for i in 1:N_z
        x[i] += y[i]
    end
    @inbounds for j in N_z:-1:1
        s = x[j]
        m = min(kd, N_z - j)
        for d in 1:m
            s -= LB[1 + d, j] * x[j + d]
        end
        x[j] = s / LB[1, j]
    end

    F_samp = Matrix{T}(undef, T_obs, r)
    @inbounds for t in 1:T_obs
        o = (t - 1) * r
        for i in 1:r
            F_samp[t, i] = x[o + i]
        end
    end
    return F_samp
end

"""
    _estimate_favar_bayesian(X, Y_key, r, p, n_draws, burnin, pvn, Y_key_indices, aug_varnames) -> BayesianFAVARPosterior

Bayesian FAVAR via Gibbs sampling (Bernanke, Boivin & Eliasz 2005, Section IV).

Measurement equation (BBE 2005, eq. 3), on standardized data:

    X_t = Λ F_t + Λ_y Y_t^key + e_t,    e_t ~ N(0, diag(σ²_e))

Algorithm:
1. Initialize F via PCA and (Λ, Λ_y) by regressing X on [F, Y_key], then rotate to the
   normalization below
2. Gibbs sampler iterates:
   - Draw (B, Σ) | F, Y_key from the flat-prior NIW VAR posterior
   - Draw (Λ, Λ_y) | F, X, Y_key equation-by-equation, holding the anchor rows fixed
   - Draw F | Λ, Λ_y, B, Σ, X, Y_key via Carter–Kohn FFBS
3. Store post-burnin draws

Identification (#528). The `anchor` rows — the first `r` panel columns that are not key
variables — are restricted to `Λ[anchor, :] = I_r` and `Λ_y[anchor, :] = 0`. The identity
block fixes the r² free elements of the (F, Λ) rotation/scale indeterminacy, which the
likelihood does not pin down; the zero block is BBE's "slow-moving" restriction. The `Λ_y`
term is what keeps `F` from absorbing the key variables' own variation: without it `F`
comes out nearly collinear with `Y_key` (correlation ≈ 0.9 on the docs panel), the VAR
design matrix on `[F, Y_key]` is near-singular, and the coefficient posterior explodes.
`Λ_y` draws are stored on `BayesianFAVARPosterior.lambda_y_draws`, rescaled per draw to the
VAR's original `Y_key` units so panel mappings can apply them to VAR responses
directly.
"""
function _estimate_favar_bayesian(X::Matrix{T}, Y_key::Matrix{T}, r::Int, p::Int,
    n_draws::Int, burnin::Int, pvn::Vector{String},
    Y_key_indices::Vector{Int}, aug_varnames::Vector{String},
    rng::AbstractRNG=Random.default_rng();
    dates::Union{Nothing,Vector{String}}=nothing,
    slow_indices::Union{Nothing,AbstractVector{<:Integer}}=nothing) where {T<:AbstractFloat}

    T_obs, N = size(X)
    n_key = size(Y_key, 2)
    n_var = r + n_key  # total VAR dimension

    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    burnin >= 0 || throw(ArgumentError("burnin must be >= 0, got $burnin"))
    eff_burnin = burnin
    total_iters = n_draws + eff_burnin

    # --- Anchor rows & slow-moving restriction mask (BBE 2005, §IV) ---
    # When slow_indices is supplied, anchors are drawn from the leading r non-key entries of
    # slow_indices, and every non-key slow series enforces Λ_y[j, :] = 0 in every Gibbs sweep.
    slow_mask = fill(false, N)
    nonkey_pool = if slow_indices !== nothing
        sidx = collect(Int, slow_indices)
        all(i -> 1 <= i <= N, sidx) || throw(ArgumentError(
            "slow_indices must be in [1, $N]"))
        sidx_unique = unique(sidx)
        sidx_nonkey = [i for i in sidx_unique if !(i in Y_key_indices)]
        length(sidx_nonkey) >= r || throw(ArgumentError(
            "slow_indices must contain at least r=$r non-key variables, got $(length(sidx_nonkey))"))
        for i in sidx_nonkey
            slow_mask[i] = true
        end
        sidx_nonkey
    else
        setdiff(1:N, Y_key_indices)
    end
    length(nonkey_pool) >= r || throw(ArgumentError(
        "Bayesian FAVAR needs at least r=$r panel columns that are not key variables to " *
        "anchor the factors, but X has only $(length(nonkey_pool)) (N=$N, of which " *
        "$(length(Y_key_indices)) are key). Supply a larger panel or reduce r."))
    anchor = nonkey_pool[1:r]
    has_extra_slow = any(slow_mask)
    anchor_pos = zeros(Int, N)          # panel row -> anchored factor index (0 = free row)
    for (i, a) in enumerate(anchor)
        anchor_pos[a] = i
    end
    key_pos = zeros(Int, N)             # panel row -> key variable index (0 = non-key row)
    for (k_i, idx_k) in enumerate(Y_key_indices)
        (1 <= idx_k <= N) && (key_pos[idx_k] = k_i)
    end
    free_cols = [j for j in 1:N if key_pos[j] == 0]

    # --- Standardize the panel and the key variables ---
    # X_std feeds both the measurement equation and the idiosyncratic variances; Y_std enters
    # the measurement equation only (the VAR block keeps Y_key on its original scale).
    X_std = Matrix{T}(undef, T_obs, N)
    X_means = vec(mean(X, dims=1))
    X_stds = vec(std(X, dims=1))
    for j in 1:N
        s = max(X_stds[j], T(1e-10))
        @inbounds for t in 1:T_obs
            X_std[t, j] = (X[t, j] - X_means[j]) / s
        end
    end
    Y_std = Matrix{T}(undef, T_obs, n_key)
    Y_means = vec(mean(Y_key, dims=1))
    Y_stds = vec(std(Y_key, dims=1))
    for j in 1:n_key
        s = max(Y_stds[j], T(1e-10))
        @inbounds for t in 1:T_obs
            Y_std[t, j] = (Y_key[t, j] - Y_means[j]) / s
        end
    end

    # --- Step 1: Initialize factors via PCA ---
    fm = estimate_factors(X, r; standardize=true)
    F_curr = Matrix{T}(fm.factors)       # T_obs x r

    # --- Step 2: Initialize (Λ, Λ_y) from the joint regression X = F Λ' + Y Λ_y' + e ---
    # The measurement equation carries a direct Y_key loading Λ_y, as in BBE (2005) eq. (3).
    # Without it the factors have to absorb the key variables' own variation, so F comes out
    # nearly collinear with Y_key; the VAR on [F, Y_key] is then near-singular and its
    # coefficient posterior explodes (#528). Λ_y is the Bayesian counterpart of the two-step
    # path's `_remove_double_counting`; it identifies F, and its draws are stored
    # (rescaled to Y-units) for the panel mapping's direct channel.
    W_init = hcat(F_curr, Y_std)
    coef_init = Matrix{T}(robust_inv(W_init' * W_init)) * (W_init' * X_std)  # (r+n_key) x N
    Lambda_curr = Matrix{T}(permutedims(coef_init[1:r, :]))                  # N x r
    Lambda_y = Matrix{T}(permutedims(coef_init[(r+1):(r+n_key), :]))         # N x n_key
    if has_extra_slow
        FtF_init_inv = Matrix{T}(robust_inv(F_curr' * F_curr))
        for j in 1:N
            if slow_mask[j] && key_pos[j] == 0
                Lambda_curr[j, :] = FtF_init_inv * (F_curr' * @view(X_std[:, j]))
                Lambda_y[j, :] .= zero(T)
            end
        end
    end

    # --- Step 3: BBE (2005, §IV) normalization: Λ[anchor, :] = I_r and Λ_y[anchor, :] = 0 ---
    # The likelihood pins down only the column space of Λ: any invertible r × r rotation G
    # leaves F·Λ' = (F G')·(Λ G⁻¹)' unchanged, so the sampler's factor scale and rotation
    # would wander from sweep to sweep. Anchoring r informational series to unit loadings on
    # one factor each removes exactly the r² free elements of that indeterminacy. Λ_y = 0 on
    # the same rows is BBE's "slow-moving" restriction: the anchor series respond to the key
    # variables only through the factors.
    G = Matrix{T}(Lambda_curr[anchor, :])
    cond_G = cond(G)
    isfinite(cond_G) && cond_G < T(1e10) || throw(ArgumentError(
        "Panel columns $anchor do not identify the $r factors: their loading block is " *
        "numerically singular (cond = $cond_G). The Bayesian FAVAR anchors the factor scale " *
        "on the first $r non-key columns of X (Bernanke, Boivin & Eliasz 2005), so those " *
        "series must load on r distinct factors. Reorder the columns of X so that its " *
        "leading non-key series are informative about, and not collinear in, the factors, " *
        "or reduce r."))
    F_curr = F_curr * G'
    Lambda_curr = Lambda_curr / G
    # Impose the restrictions exactly (the solve is accurate only to rounding).
    Lambda_curr[anchor, :] = Matrix{T}(I, r, r)
    Lambda_y[anchor, :] .= zero(T)
    for j in 1:N
        kp = key_pos[j]
        if kp > 0
            Lambda_curr[j, :] .= zero(T)
            Lambda_y[j, :] .= zero(T)
            Lambda_y[j, kp] = one(T)
        end
    end

    # Initialize idiosyncratic variances from the normalized measurement residuals
    resid_X = X_std - F_curr * Lambda_curr' - Y_std * Lambda_y'
    sigma2_e = Vector{T}(undef, N)
    for j in 1:N
        sigma2_e[j] = max(var(@view(resid_X[:, j])), T(1e-10))
    end

    # Pre-allocate storage for posterior draws
    k = 1 + n_var * p  # number of coefficients per equation in VAR
    B_draws = Array{T,3}(undef, n_draws, k, n_var)
    Sigma_draws = Array{T,3}(undef, n_draws, n_var, n_var)
    factor_draws = Array{T,3}(undef, n_draws, T_obs, r)
    loadings_draws = Array{T,3}(undef, n_draws, N, r)
    # Direct key-variable loadings, stored per draw RESCALED from standardized-Y to the
    # VAR's original Y units (divide column k by sd(Y_k)), so favar_panel_irf can apply
    # them straight to the augmented VAR's Y_key responses (#528 follow-up).
    lambda_y_draws = Array{T,3}(undef, n_draws, N, n_key)
    Y_sds_c = max.(Y_stds, T(1e-10))

    # Pre-allocate workspace
    Y_aug = Matrix{T}(undef, T_obs, n_var)
    # Reused per-sweep standard-normal shock buffers; `randn!` draws from the same global stream
    # as the previous `randn(T, …)` calls, so every draw is unchanged. (#210 box D)
    Z_Bdraw = Matrix{T}(undef, k, n_var)   # Block 1: (B | Σ) matrix-normal shock
    z_lambda = Vector{T}(undef, r + n_key) # Block 2: per-equation (λ, λ_y) loading shock
    W_lam = Matrix{T}(undef, T_obs, r + n_key)  # Block 2 design [F, Y_std]
    W_lam[:, (r+1):(r+n_key)] = Y_std           # the Y_key block never changes
    X_obs = Matrix{T}(undef, T_obs, N)      # Block 3 observation net of the Λ_y term
    draw_idx = 0

    for iter in 1:total_iters
        _suppress_warnings() do
            # === Block 1: Draw (B, Σ) | F, Y_key ===
            # Build augmented system [F, Y_key]
            Y_aug[:, 1:r] = F_curr
            Y_aug[:, (r+1):n_var] = Y_key

            # Flat-prior NIW posterior. Deliberately NOT Minnesota-augmented (#528):
            # `gen_dummy_obs` would recompute its scale moments from the *current
            # draw* of Y_aug every sweep — a state-dependent prior with no fixed
            # invariant distribution — and the shrinking dummies would track the
            # factor scale rather than anchor it. The explosive draws that motivated
            # the dummies were a factor-scale/rotation identification problem; it is
            # fixed by the Λ[1:r, 1:r] = I normalization imposed at initialization and
            # held fixed in Block 2, which leaves this prior free to stay flat.
            Y_data, X_data = construct_var_matrices(Y_aug, p)
            XtX = X_data' * X_data
            XtX_inv = Matrix{T}(robust_inv(XtX))
            XtX_inv = T(0.5) * (XtX_inv + XtX_inv')
            B_hat = XtX_inv * (X_data' * Y_data)
            U_aug = Y_data - X_data * B_hat
            S_post = Matrix{T}(U_aug' * U_aug)
            S_post = T(0.5) * (S_post + S_post')
            T_data = size(Y_data, 1)
            # Degrees of freedom after integrating B: T_data - k (augmented sample length).
            nu_sigma = max(T_data - k, n_var + 2)
            Sigma_curr = _draw_inverse_wishart(nu_sigma, S_post, rng)
            randn!(rng, Z_Bdraw)
            B_curr = B_hat + safe_cholesky(XtX_inv) * Z_Bdraw * safe_cholesky(Sigma_curr)'

            # === Block 2: Draw (Λ, Λ_y) | F, X, Y_key ===
            # Equation-by-equation on the BBE measurement equation
            #   X_i = F λ_i + Y_std λ_y,i + e_i,
            # posterior (λ_i, λ_y,i) ~ N(β_hat_i, σ²_i (W'W)^{-1}) with W = [F, Y_std].
            # The anchor rows are NOT drawn: they stay pinned at λ = e_a, λ_y = 0, which is
            # what fixes the factor scale and rotation (#528). Their idiosyncratic variances
            # are still updated, from the residual X_a − F_a.
            W_lam[:, 1:r] = F_curr
            WtW_inv = Matrix{T}(robust_inv(W_lam' * W_lam))

            # Ensure positive definiteness
            WtW_inv = T(0.5) * (WtW_inv + WtW_inv')
            for i in 1:(r + n_key)
                WtW_inv[i, i] = max(WtW_inv[i, i], T(1e-10))
            end

            L_WtW_inv = safe_cholesky(WtW_inv)

            # Restricted slow-moving design F_curr alone for non-anchor j ∈ slow_indices
            FtF_inv = has_extra_slow ? Matrix{T}(robust_inv(F_curr' * F_curr)) : Matrix{T}(undef, 0, 0)
            if has_extra_slow
                FtF_inv = T(0.5) * (FtF_inv + FtF_inv')
                for i in 1:r
                    FtF_inv[i, i] = max(FtF_inv[i, i], T(1e-10))
                end
            end
            L_FtF_inv = has_extra_slow ? safe_cholesky(FtF_inv) : Matrix{T}(undef, 0, 0)
            z_slow = has_extra_slow ? Vector{T}(undef, r) : T[]

            # Inverse-Gamma prior hyperparameters for measurement variances (BBE 2005 §IV)
            nu0_ig = T(3)
            s0_ig = T(0.01)

            for j in 1:N
                kp = key_pos[j]
                if kp > 0
                    # Key-variable panel row: exact identity Λ_j = 0, Λ_{y,j} = e_k (zero leakage)
                    Lambda_curr[j, :] .= zero(T)
                    Lambda_y[j, :] .= zero(T)
                    Lambda_y[j, kp] = one(T)
                    sigma2_e[j] = T(1e-10)
                    continue
                end

                x_j = @view X_std[:, j]

                a = anchor_pos[j]
                if a > 0
                    # Anchored row: λ_j = e_a and λ_y,j = 0; draw σ²_j from exact Inverse-Gamma posterior
                    resid_j = x_j - @view(F_curr[:, a])
                    ssr_a = dot(resid_j, resid_j)
                    alpha_a = Float64(T(0.5) * (nu0_ig + T(T_obs)))
                    beta_a = T(0.5) * (s0_ig + ssr_a)
                    sigma2_e[j] = clamp(beta_a / T(rand(rng, Gamma(alpha_a, 1.0))), T(1e-10), T(1e6))
                    continue
                end

                if slow_mask[j]
                    # Non-anchor slow-moving series: enforce Λ_y[j, :] = 0 and draw λ_j | F, X_j, σ²_j
                    beta_slow = FtF_inv * (F_curr' * x_j)
                    resid_slow = x_j - F_curr * beta_slow
                    ssr_slow = dot(resid_slow, resid_slow)
                    df_slow = max(T(T_obs - r), one(T))
                    alpha_slow = Float64(T(0.5) * (nu0_ig + df_slow))
                    beta_ig_s = T(0.5) * (s0_ig + ssr_slow)
                    sigma2_j = clamp(beta_ig_s / T(rand(rng, Gamma(alpha_slow, 1.0))), T(1e-10), T(1e6))
                    sigma2_e[j] = sigma2_j
                    randn!(rng, z_slow)
                    Lambda_curr[j, :] = beta_slow + sqrt(sigma2_j) * L_FtF_inv * z_slow
                    Lambda_y[j, :] .= zero(T)
                    continue
                end

                beta_hat = WtW_inv * (W_lam' * x_j)
                resid_j = x_j - W_lam * beta_hat
                ssr_j = dot(resid_j, resid_j)

                # Draw σ²_j | X_j, F, Y_std from exact conjugate Inverse-Gamma posterior
                df_ig = max(T(T_obs - r - n_key), one(T))
                alpha_ig = Float64(T(0.5) * (nu0_ig + df_ig))
                beta_ig = T(0.5) * (s0_ig + ssr_j)
                sigma2_j = clamp(beta_ig / T(rand(rng, Gamma(alpha_ig, 1.0))), T(1e-10), T(1e6))
                sigma2_e[j] = sigma2_j

                # Draw (λ_j, λ_{y,j}) | σ²_j, X_j, F, Y_std from exact Normal conditional posterior
                randn!(rng, z_lambda)
                lam_j = beta_hat + sqrt(sigma2_j) * L_WtW_inv * z_lambda
                Lambda_curr[j, :] = @view lam_j[1:r]
                Lambda_y[j, :] = @view lam_j[(r+1):(r+n_key)]
            end

            # === Block 3: Draw F | Λ, Λ_y, σ²_e, B, Σ, X_std, Y_key via exact joint FFBS ===
            # Net the known Λ_y term out of panel observations, leaving X_obs = Λ F_t + e_t
            # on non-key columns, and condition jointly on BOTH X_obs and the full [F_t; Y_key,t]
            # VAR(p) equations (including A_{YF} and cross-innovation covariance Σ_{FY}).
            mul!(X_obs, Y_std, Lambda_y')
            X_obs .= X_std .- X_obs
            F_curr = _favar_joint_ffbs(X_obs, Lambda_curr, sigma2_e, free_cols,
                                       Y_key, B_curr, Sigma_curr, r, p, rng)

            # === Store draws after burnin ===
            if iter > eff_burnin
                draw_idx += 1
                B_draws[draw_idx, :, :] = B_curr
                Sigma_draws[draw_idx, :, :] = Sigma_curr
                factor_draws[draw_idx, :, :] = F_curr
                loadings_draws[draw_idx, :, :] = Lambda_curr
                lambda_y_draws[draw_idx, :, :] = Lambda_y ./ Y_sds_c'
            end
        end  # _suppress_warnings
    end  # iter

    # Build augmented data from final factor draws (use posterior mean factors)
    F_final = dropdims(mean(factor_draws, dims=1), dims=1)
    data_aug = hcat(F_final, Y_key)
    B_mean = dropdims(mean(B_draws; dims=1); dims=1)
    _favar_check_boundary_roots("estimate_favar", B_mean, n_var, p)

    BayesianFAVARPosterior{T}(
        B_draws,
        Sigma_draws,
        factor_draws,
        loadings_draws,
        lambda_y_draws,
        Matrix{T}(X),
        pvn,
        Y_key_indices,
        r,
        n_key,
        n_var,
        p,
        data_aug,
        aug_varnames;
        dates=dates
    )
end

function _favar_check_boundary_roots(fn::AbstractString, B::AbstractMatrix{T},
                                     n::Int, p::Int) where {T<:AbstractFloat}
    p > 0 && n > 0 && all(isfinite, B) || return nothing
    F = companion_matrix(B, n, p)
    all(isfinite, F) || return nothing
    max_mod = maximum(abs, eigvals(F))
    if isfinite(max_mod) && max_mod >= 0.999
        @warn "$fn: FAVAR companion matrix has maximum eigenvalue modulus $(round(max_mod; digits=5)) (>= 0.999); factor-augmented dynamics may be non-stationary or near unit root."
    end
    return nothing
end
