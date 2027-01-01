# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Standard Errors (CDG Asymptotic Sandwich & Wild Quantile Bootstrap)
# =============================================================================

"""Adaptive residual scale for Powell kernel density bandwidth (Silverman guard for heavy tails)."""
function _qfm_se_resid_scale(v::AbstractVector{T}) where {T<:AbstractFloat}
    sd = T(Statistics.std(v))
    q75 = T(Statistics.quantile(v, 0.75))
    q25 = T(Statistics.quantile(v, 0.25))
    iqr_s = (q75 - q25) / T(1.3489795003921634)
    if isfinite(sd) && sd > zero(T) && isfinite(iqr_s) && iqr_s > zero(T)
        return min(sd, iqr_s)
    elseif isfinite(sd) && sd > zero(T)
        return sd
    elseif isfinite(iqr_s) && iqr_s > zero(T)
        return iqr_s
    else
        return zero(T)
    end
end

"""Safe Newey–West automatic lag selection across columns of score matrix `S`."""
function _qfm_se_nw_bandwidth(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, k = size(S)
    (n < 4 || k == 0) && return 0
    acc = 0
    cnt = 0
    @inbounds for j in 1:k
        col = @view S[:, j]
        r_lag = @view col[1:(n - 1)]
        if dot(r_lag, r_lag) > eps(T)
            acc += optimal_bandwidth_andrews(col; kernel=:bartlett)
            cnt += 1
        end
    end
    return cnt == 0 ? 0 : round(Int, acc / cnt)
end

"""Chen–Dolado–Gonzalo (2021, Theorem 1) Powell/Hall–Sheather asymptotic SEs.

Computes `se_loadings` (`N × r`) with optional Newey–West HAC across time `t`
controlled by `hac_bandwidth`, and cross-sectional `se_factors` (`T_obs × r`).
Operates in standardized `X_proc` units whenever `standardized == true` and
excludes exact LP-interpolated zero residuals from Powell kernel density sums
when sufficient non-zero residuals exist."""
function _qfm_se_asymptotic(X_proc::Matrix{T}, F::Matrix{T}, Λ::Matrix{T},
                            tau::T, hac_bandwidth::Union{Symbol,Int}) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    r = size(F, 2)
    resid_proc = X_proc - F * Λ'

    h_T = _hall_sheather_bandwidth(T_obs, tau, T(0.05))
    h_N = _hall_sheather_bandwidth(N, tau, T(0.05))
    inv_sqrt2pi = inv(sqrt(T(2) * T(pi)))
    bw_floor = max(T(1e-8), sqrt(eps(T)))
    ztol_base = max(T(1e-7), sqrt(eps(T)))

    se_loadings = Matrix{T}(undef, N, r)
    D_t_vec = Vector{T}(undef, T_obs)
    S_i = Matrix{T}(undef, T_obs, r)

    for i in 1:N
        u_i = @view resid_proc[:, i]
        sc_i = _qfm_se_resid_scale(u_i)
        bw_i = max(h_T * sc_i, bw_floor)
        inv_bw = one(T) / bw_i
        ztol_i = ztol_base * max(sc_i, one(T))

        n_nz = 0
        @inbounds for t in 1:T_obs
            if abs(u_i[t]) > ztol_i
                n_nz += 1
            end
        end
        skip_zeros = n_nz >= max(r + 2, div(T_obs, 2))
        denom_T = T(skip_zeros ? n_nz : T_obs)

        @inbounds for t in 1:T_obs
            if skip_zeros && abs(u_i[t]) <= ztol_i
                D_t_vec[t] = zero(T)
            else
                z = u_i[t] * inv_bw
                D_t_vec[t] = exp(-T(0.5) * z * z) * inv_bw * inv_sqrt2pi
            end
            psi = tau - (u_i[t] < zero(T) ? one(T) : zero(T))
            for k in 1:r
                S_i[t, k] = psi * F[t, k]
            end
        end
        Phi_i = ((F .* D_t_vec)' * F) / denom_T
        Phi_i_sym = Symmetric((Phi_i + Phi_i') / T(2))
        Phi_i_inv = Matrix{T}(robust_inv(Phi_i_sym; silent=true))

        bw_hac = hac_bandwidth === :auto ? _qfm_se_nw_bandwidth(S_i) : hac_bandwidth
        Omega_i = if bw_hac == 0
            (S_i' * S_i) / T(T_obs)
        else
            Matrix{T}(_psd_project(_hac_meat(S_i, bw_hac, :bartlett))) / T(T_obs)
        end
        V_i = (Phi_i_inv * Omega_i * Phi_i_inv) / T(T_obs)
        @inbounds for k in 1:r
            se_loadings[i, k] = sqrt(max(V_i[k, k], zero(T)))
        end
    end

    se_factors = Matrix{T}(undef, T_obs, r)
    D_i_vec = Vector{T}(undef, N)
    S_t = Matrix{T}(undef, N, r)

    for t in 1:T_obs
        v_t = @view resid_proc[t, :]
        sc_t = _qfm_se_resid_scale(v_t)
        bw_t = max(h_N * sc_t, bw_floor)
        inv_bw = one(T) / bw_t
        ztol_t = ztol_base * max(sc_t, one(T))

        n_nz = 0
        @inbounds for i in 1:N
            if abs(v_t[i]) > ztol_t
                n_nz += 1
            end
        end
        skip_zeros = n_nz >= max(r + 2, div(N, 2))
        denom_N = T(skip_zeros ? n_nz : N)

        @inbounds for i in 1:N
            if skip_zeros && abs(v_t[i]) <= ztol_t
                D_i_vec[i] = zero(T)
            else
                z = v_t[i] * inv_bw
                D_i_vec[i] = exp(-T(0.5) * z * z) * inv_bw * inv_sqrt2pi
            end
            psi = tau - (v_t[i] < zero(T) ? one(T) : zero(T))
            for k in 1:r
                S_t[i, k] = psi * Λ[i, k]
            end
        end
        Psi_t = ((Λ .* D_i_vec)' * Λ) / denom_N
        Psi_t_sym = Symmetric((Psi_t + Psi_t') / T(2))
        Psi_t_inv = Matrix{T}(robust_inv(Psi_t_sym; silent=true))

        Upsilon_t = (S_t' * S_t) / T(N)
        V_t = (Psi_t_inv * Upsilon_t * Psi_t_inv) / T(N)
        @inbounds for k in 1:r
            se_factors[t, k] = sqrt(max(V_t[k, k], zero(T)))
        end
    end

    return se_loadings, se_factors
end

"""Orthogonal Procrustes alignment of `(F_b, Λ_b)` to reference `F_ref`."""
function _qfm_se_procrustes_align(F_b::Matrix{T}, Λ_b::Matrix{T},
                                  F_ref::Matrix{T}) where {T<:AbstractFloat}
    sv = svd(F_b' * F_ref)
    Q = sv.U * sv.V'
    return F_b * Q, Λ_b * Q
end

"""Asymmetric wild quantile bootstrap SEs (Feng, He & Hu 2011) with Procrustes alignment."""
function _qfm_se_bootstrap(X_proc::Matrix{T}, F_hat::Matrix{T}, Λ_hat::Matrix{T},
                           tau::T, n_boot::Int, method::Symbol, h_smooth::T,
                           kernel::Symbol, max_iter::Int, tol_eff::T,
                           threaded::Bool, rng_use::AbstractRNG) where {T<:AbstractFloat}
    T_obs, N = size(X_proc)
    r = size(F_hat, 2)
    fit_proc = F_hat * Λ_hat'
    dof_scale = T_obs > r ? sqrt(T(T_obs) / T(T_obs - r)) : one(T)
    abs_resid = abs.(X_proc - fit_proc) .* dof_scale
    ztol_base = max(T(1e-7), sqrt(eps(T)))

    # Precompute per-column non-zero |residual| pools so LP-interpolated zeros are not pinned across draws
    col_ztols = Vector{T}(undef, N)
    nz_pools = Vector{Vector{T}}(undef, N)
    for i in 1:N
        col = @view abs_resid[:, i]
        sc_i = _qfm_se_resid_scale(col)
        ztol_i = ztol_base * max(sc_i, one(T))
        col_ztols[i] = ztol_i
        nz_pools[i] = T[x for x in col if x > ztol_i]
    end

    w_neg = -T(2) * tau
    w_pos = T(2) * (one(T) - tau)

    boot_seeds = rand(rng_use, UInt64, n_boot)
    F_draws = Array{T,3}(undef, T_obs, r, n_boot)
    L_draws = Array{T,3}(undef, N, r, n_boot)

    function _run_boot_rep!(b::Int, X_b::Matrix{T}, X_bt::Matrix{T})
        local_rng = Random.Xoshiro(boot_seeds[b])
        @inbounds for i in 1:N
            pool = nz_pools[i]
            ztol_i = col_ztols[i]
            has_pool = !isempty(pool)
            n_pool = length(pool)
            for t in 1:T_obs
                ar = abs_resid[t, i]
                if ar <= ztol_i && has_pool
                    ar = pool[rand(local_rng, 1:n_pool)]
                end
                w = rand(local_rng, T) < tau ? w_neg : w_pos
                X_b[t, i] = fit_proc[t, i] + w * ar
            end
        end
        res_b = if method === :iqr
            transpose!(X_bt, X_b)
            _qfm_iqr_single(X_b, X_bt, F_hat, tau, max_iter, tol_eff, false)
        else
            _qfm_smooth_single(X_b, F_hat, tau, h_smooth, kernel, max_iter, tol_eff)
        end
        F_al, L_al = _qfm_se_procrustes_align(res_b.factors, res_b.loadings, F_hat)
        F_draws[:, :, b] = F_al
        L_draws[:, :, b] = L_al
        return nothing
    end

    if _should_thread(threaded) && n_boot > 1
        n_workers = min(n_boot, Threads.nthreads())
        X_pool = [Matrix{T}(undef, T_obs, N) for _ in 1:n_workers]
        Xt_pool = [Matrix{T}(undef, N, T_obs) for _ in 1:n_workers]
        base, rem = divrem(n_boot, n_workers)
        _with_parallel_region() do
            Threads.@threads :dynamic for c in 1:n_workers
                local X_w = X_pool[c]
                local X_wt = Xt_pool[c]
                start_b = (c - 1) * base + min(c - 1, rem) + 1
                len_b = base + (c <= rem ? 1 : 0)
                for b in start_b:(start_b + len_b - 1)
                    _run_boot_rep!(b, X_w, X_wt)
                end
            end
        end
    else
        X_b_ser = Matrix{T}(undef, T_obs, N)
        X_bt_ser = Matrix{T}(undef, N, T_obs)
        for b in 1:n_boot
            _run_boot_rep!(b, X_b_ser, X_bt_ser)
        end
    end

    se_loadings = Matrix{T}(undef, N, r)
    se_factors = Matrix{T}(undef, T_obs, r)
    @inbounds for j in 1:r
        for i in 1:N
            se_loadings[i, j] = T(Statistics.std(@view(L_draws[i, j, :])))
        end
        for t in 1:T_obs
            se_factors[t, j] = T(Statistics.std(@view(F_draws[t, j, :])))
        end
    end
    return se_loadings, se_factors
end

# =============================================================================
# Public Estimation API
# =============================================================================

"""
    _qfm_iqr_trace(X, r, tau=0.5; ...) -> (QuantileFactorModel{T}, Vector{T})

Internal entry point returning both the fitted [`QuantileFactorModel`](@ref) and the
outer-iteration check-loss trajectory `obj_trace` of the winning start.
"""
function _qfm_iqr_trace(X::AbstractMatrix{T}, r::Int, tau::Real=0.5;
                        standardize::Bool=false,
                        robust_scale::Bool=true,
                        init::Symbol=:pca,
                        n_starts::Int=3,
                        max_iter::Int=200,
                        tol::Real=1e-7,
                        threaded::Bool=true,
                        varnames::Union{Nothing,Vector{String}}=nothing,
                        method::Symbol=:iqr,
                        bandwidth::Union{Symbol,Real}=:auto,
                        kernel::Symbol=:gaussian,
                        se::Symbol=:none,
                        hac_bandwidth::Union{Symbol,Int}=:auto,
                        n_boot::Int=200,
                        rng::AbstractRNG=Random.default_rng(),
                        seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    _validate_data(X, "X")
    T_obs, N = size(X)
    validate_factor_inputs(T_obs, N, r)
    tau_T = T(tau)
    (isfinite(tau) && zero(T) < tau_T < one(T)) ||
        throw(ArgumentError("tau must lie strictly in (0, 1), got $tau"))
    validate_option(init, "init", (:pca, :quantile_svd, :random))
    validate_option(method, "method", (:iqr, :smoothed_iqr))
    validate_option(kernel, "kernel", (:gaussian, :logistic, :epanechnikov))
    validate_option(se, "se", (:none, :asymptotic, :bootstrap))
    if bandwidth isa Symbol
        bandwidth === :auto || throw(ArgumentError(
            "bandwidth must be :auto or a positive Real, got :$bandwidth"))
    else
        (!(bandwidth isa Bool) && isfinite(bandwidth) && bandwidth > 0) ||
            throw(ArgumentError("bandwidth must be :auto or a positive Real, got $bandwidth"))
    end
    if hac_bandwidth isa Symbol
        hac_bandwidth === :auto || throw(ArgumentError(
            "hac_bandwidth must be :auto or a non-negative Int, got :$hac_bandwidth"))
    else
        hac_bandwidth >= 0 || throw(ArgumentError(
            "hac_bandwidth must be :auto or a non-negative Int, got $hac_bandwidth"))
    end
    n_starts >= 1 || throw(ArgumentError("n_starts must be >= 1, got $n_starts"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be > 0, got $tol"))
    if se === :bootstrap
        n_boot >= 2 || throw(ArgumentError("n_boot must be >= 2 when se=:bootstrap, got $n_boot"))
    else
        n_boot >= 1 || throw(ArgumentError("n_boot must be >= 1, got $n_boot"))
    end

    vn = something(varnames, ["Var $i" for i in 1:N])
    length(vn) == N || throw(ArgumentError(
        "varnames has $(length(vn)) entries but X has $N columns"))

    rng_use = _resolve_repro_rng(rng, seed)
    X_orig = Matrix{T}(X)

    if standardize
        X_proc, center, scale = _qfm_standardize(X_orig, robust_scale)
    else
        X_proc = X_orig
        center = zeros(T, N)
        scale = ones(T, N)
    end
    X_proc_t = Matrix{T}(X_proc')

    tol_eff = max(T(tol), T(10) * eps(T))
    seeds = rand(rng_use, UInt64, n_starts)

    F_inits = [_qfm_init_factors(X_proc, r, tau_T, s == 1 ? init : :random, Random.Xoshiro(seeds[s])) for s in 1:n_starts]
    h_smooth = method === :iqr ? zero(T) : _qfm_smooth_bandwidth(X_proc, F_inits[1], bandwidth)
    start_results = Vector{Any}(undef, n_starts)
    outer_thr = threaded && n_starts > 1
    inner_thr = outer_thr ? false : threaded
    _parallel_for(n_starts; threaded=outer_thr, greedy=true) do s
        if method === :iqr
            start_results[s] = _qfm_iqr_single(X_proc, X_proc_t, F_inits[s], tau_T, max_iter, tol_eff, inner_thr)
        else
            start_results[s] = _qfm_smooth_single(X_proc, F_inits[s], tau_T, h_smooth, kernel, max_iter, tol_eff)
        end
    end
    best = start_results[1]
    for s in 2:n_starts
        res = start_results[s]
        if method === :iqr
            res.objective < best.objective && (best = res)
        else
            res.smooth_obj < best.smooth_obj && (best = res)
        end
    end

    fit_proc = best.factors * best.loadings'
    common_component = standardize ? (fit_proc .* scale' .+ center') : fit_proc
    resid = X_orig - common_component
    pr2 = _qfm_pseudo_r2(X_proc, best.factors, best.loadings, tau_T)

    se_loadings, se_factors = if se === :asymptotic
        _qfm_se_asymptotic(X_proc, best.factors, best.loadings, tau_T, hac_bandwidth)
    elseif se === :bootstrap
        _qfm_se_bootstrap(X_proc, best.factors, best.loadings, tau_T, n_boot, method,
                          h_smooth, kernel, max_iter, tol_eff, threaded, rng_use)
    else
        (nothing, nothing)
    end

    model = QuantileFactorModel{T}(
        X_orig, tau_T, best.factors, best.loadings, best.sigma_sq,
        common_component, resid, best.objective, pr2, r, method, standardize,
        best.converged, best.iterations, se_loadings, se_factors, vn, nothing,
    )
    model = _with_manifest(model, capture_manifest(; seed=seed, rng=rng, data=X_orig,
        settings=Dict{String,Any}(
            "r" => r,
            "tau" => Float64(tau),
            "robust_scale" => robust_scale,
            "init" => String(init),
            "n_starts" => n_starts,
            "max_iter" => max_iter,
            "tol" => Float64(tol),
            "threaded" => threaded,
            "method" => String(method),
            "bandwidth" => bandwidth isa Symbol ? String(bandwidth) : Float64(bandwidth),
            "kernel" => String(kernel),
            "se" => String(se),
            "hac_bandwidth" => hac_bandwidth isa Symbol ? String(hac_bandwidth) : Float64(hac_bandwidth),
            "n_boot" => n_boot,
        )))
    return model, best.obj_trace
end

@float_fallback _qfm_iqr_trace X

"""
    estimate_qfm(X, r, tau=0.5; standardize=false, robust_scale=true, init=:pca,
                 n_starts=3, max_iter=200, tol=1e-7, threaded=true,
                 varnames=nothing, method=:iqr, bandwidth=:auto, kernel=:gaussian,
                 cov_type=:none, hac_bandwidth=:auto, n_boot=200,
                 rng=Random.default_rng(), seed=nothing) -> QuantileFactorModel

Estimate a Quantile Factor Model (Chen, Dolado & Gonzalo 2021) at quantile level `tau`
using Iterative Quantile Regression (`:iqr`) or Convolution-Smoothed QFA (`:smoothed_iqr`).

```math
Q_{\\tau}(X_{it} \\mid f_t) = \\lambda_i(\\tau)' f_t(\\tau)
```

where:
- ``X_{it}`` is the panel observation for unit ``i`` at time ``t``
- ``\\tau \\in (0, 1)`` is the quantile level
- ``\\lambda_i(\\tau) \\in \\mathbb{R}^r`` is the quantile loading vector for unit ``i``
- ``f_t(\\tau) \\in \\mathbb{R}^r`` is the quantile factor vector at time ``t``

# Arguments
- `X::AbstractMatrix` — data panel (`T_obs × N`)
- `r::Int` — number of quantile factors (`1 ≤ r ≤ min(T_obs, N)`)
- `tau::Real = 0.5` — quantile level strictly in `(0, 1)`

# Keyword Arguments
- `standardize::Bool = false` — standardize columns before fitting (common component is
  returned in raw `X` units)
- `robust_scale::Bool = true` — when `standardize=true`, use median and normalized IQR
  (with MAD and SD fallbacks) instead of mean and SD
- `init::Symbol = :pca` — start-1 initialization (`:pca`, `:quantile_svd`, or `:random`)
- `n_starts::Int = 3` — number of multi-start initializations (starts `2..n_starts` use
  reproducible random orthonormal Gaussian factors)
- `max_iter::Int = 200` — maximum outer alternating IQR or L-BFGS iterations
- `tol::Real = 1e-7` — convergence tolerance on relative objective / gradient norm
- `threaded::Bool = true` — parallelize batched quantile regressions and bootstrap draws across threads
- `varnames::Union{Nothing,Vector{String}} = nothing` — variable names (default `"Var 1"`, …)
- `method::Symbol = :iqr` — `:iqr` (exact alternating IPM) or `:smoothed_iqr` (convolution-smoothed L-BFGS)
- `bandwidth::Union{Symbol,Real} = :auto` — smoothing bandwidth `h` for `method=:smoothed_iqr`
  (`:auto` uses `max(0.05, std(resid_init) * (log(N * T_obs) / min(N, T_obs))^0.25)`)
- `kernel::Symbol = :gaussian` — smoothing kernel (`:gaussian`, `:logistic`, or `:epanechnikov`)
- `cov_type::Symbol = :none` — standard error / covariance estimator (`:none`, `:asymptotic` CDG Theorem 1 sandwich, or
  `:bootstrap` asymmetric wild quantile bootstrap with Procrustes alignment)
- `hac_bandwidth::Union{Symbol,Int} = :auto` — Newey–West Bartlett lag truncation across `t`
  for `se_loadings` (`:auto` selects via Andrews 1991 plug-in; `0` disables HAC lags)
- `n_boot::Int = 200` — bootstrap replications when `cov_type=:bootstrap`
- `rng::AbstractRNG = Random.default_rng()` — RNG for random starts and bootstrap draws
- `seed::Union{Integer,Nothing} = nothing` — integer seed overriding `rng` via `Xoshiro(seed)`

# Returns
A [`QuantileFactorModel`](@ref) containing normalized factors (`F'F / T = I_r`), loadings
(`Λ'Λ / N = diag(σ₁² ≥ … ≥ σ_r²)`), common component, residuals, check-loss objective,
Koenker–Machado pseudo-R², optional `se_loadings` and `se_factors`, and reproducibility manifest.

# Examples
```julia
X = randn(200, 80)
qfm = estimate_qfm(X, 2, 0.9; method=:smoothed_iqr, cov_type=:asymptotic, seed=42)
report(qfm)
```

# References
- Chen, L., Dolado, J. J., & Gonzalo, J. (2021). Quantile factor models.
  *Econometrica*, 89(2), 875–910.
- Fernandes, M., Guerre, E., & Horta, E. (2021). Smoothing quantile regressions.
  *Journal of Business & Economic Statistics*, 39(1), 338–357.
- He, Y., Kong, X., Yu, L., & Zhang, X. (2023). Quantile factor analysis for
  large-dimensional time series with smoothed quantile regression.
  *Journal of Econometrics*, 232(2), 367–390.
"""
function estimate_qfm(X::AbstractMatrix{T}, r::Int, tau::Real=0.5;
                      standardize::Bool=false,
                      robust_scale::Bool=true,
                      init::Symbol=:pca,
                      n_starts::Int=3,
                      max_iter::Int=200,
                      tol::Real=1e-7,
                      threaded::Bool=true,
                      varnames::Union{Nothing,Vector{String}}=nothing,
                      method::Symbol=:iqr,
                      bandwidth::Union{Symbol,Real}=:auto,
                      kernel::Symbol=:gaussian,
                      cov_type::Symbol=:none,
                      hac_bandwidth::Union{Symbol,Int}=:auto,
                      n_boot::Int=200,
                      rng::AbstractRNG=Random.default_rng(),
                      seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    model, _ = _qfm_iqr_trace(X, r, tau;
                              standardize=standardize,
                              robust_scale=robust_scale,
                              init=init,
                              n_starts=n_starts,
                              max_iter=max_iter,
                              tol=tol,
                              threaded=threaded,
                              varnames=varnames,
                              method=method,
                              bandwidth=bandwidth,
                              kernel=kernel,
                              se=cov_type,
                              hac_bandwidth=hac_bandwidth,
                              n_boot=n_boot,
                              rng=rng,
                              seed=seed)
    model.converged || _warn_nonconvergence(
        "estimate_qfm", model.iterations, max_iter; metric=model.objective)
    return model
end

@float_fallback estimate_qfm X

# =============================================================================
# Accessors & StatsAPI Interface
# =============================================================================

"""Estimated quantile factor matrix (`T_obs × r`, normalized `F'F / T_obs = I_r`)."""
factors(m::QuantileFactorModel) = m.factors

"""Estimated quantile loading matrix (`N × r`, normalized `Λ'Λ / N = diag(sigma_sq)`)."""
loadings(m::QuantileFactorModel) = m.loadings

"""Predicted conditional quantile common component (`T_obs × N`, in raw `X` units)."""
StatsAPI.predict(m::QuantileFactorModel) = m.common_component

"""Fitted conditional quantile common component (`T_obs × N`, in raw `X` units)."""
StatsAPI.fitted(m::QuantileFactorModel) = m.common_component

"""Residuals: `X - common_component`."""
StatsAPI.residuals(m::QuantileFactorModel) = m.residuals

"""Koenker–Machado pseudo-R² for each variable (`length N`)."""
StatsAPI.r2(m::QuantileFactorModel) = m.pseudo_r2

"""Number of time-series observations."""
StatsAPI.nobs(m::QuantileFactorModel) = size(m.X, 1)

"""Effective degrees of freedom: `N*r + T*r - r²`."""
StatsAPI.dof(m::QuantileFactorModel) = size(m.X, 2) * m.r + size(m.X, 1) * m.r - m.r^2

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::QuantileFactorModel{T}) where {T}
    Tobs, N = size(m.X)
    has_se = m.se_loadings !== nothing || m.se_factors !== nothing
    spec = Any[
        "Quantile (τ)"  _fmt(m.tau; digits=3);
        "Factors"       m.r;
        "Variables"     N;
        "Observations"  Tobs;
        "Method"        string(m.method);
        "Standardized"  m.standardized ? "Yes" : "No";
        "Check loss"    _fmt(m.objective; digits=4);
        "Converged"     m.converged ? "Yes" : "No";
        "Iterations"    m.iterations
    ]
    if has_se
        se_str = (m.manifest !== nothing && haskey(m.manifest.settings, "se")) ?
                 string(m.manifest.settings["se"]) : "computed"
        spec = vcat(spec, Any["Std. errors" se_str])
    end
    _pretty_table(io, spec;
        title = "Quantile Factor Model (r=$(m.r), τ=$(_fmt(m.tau; digits=3)))",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    n_show = min(m.r, 5)
    tot_sig = sum(m.sigma_sq)
    sig_data = Matrix{Any}(undef, n_show, 4)
    cum_share = zero(T)
    for j in 1:n_show
        share = tot_sig > zero(T) ? m.sigma_sq[j] / tot_sig : zero(T)
        cum_share += share
        sig_data[j, 1] = "Factor $j"
        sig_data[j, 2] = _fmt(m.sigma_sq[j]; digits=4)
        sig_data[j, 3] = _fmt_pct(share)
        sig_data[j, 4] = _fmt_pct(cum_share)
    end
    _pretty_table(io, sig_data;
        title = "Factor Strength (Λ'Λ / N)",
        column_labels = ["", "σ²", "Share", "Cumulative"],
        alignment = [:l, :r, :r, :r],
    )

    if has_se
        se_sum = Matrix{Any}(undef, n_show, 5)
        for j in 1:n_show
            se_sum[j, 1] = "Factor $j"
            if m.se_loadings !== nothing
                sl = @view m.se_loadings[:, j]
                se_sum[j, 2] = _fmt(Statistics.median(sl); digits=4)
                se_sum[j, 3] = _fmt(maximum(sl); digits=4)
            else
                se_sum[j, 2] = "—"
                se_sum[j, 3] = "—"
            end
            if m.se_factors !== nothing
                sf = @view m.se_factors[:, j]
                se_sum[j, 4] = _fmt(Statistics.median(sf); digits=4)
                se_sum[j, 5] = _fmt(maximum(sf); digits=4)
            else
                se_sum[j, 4] = "—"
                se_sum[j, 5] = "—"
            end
        end
        _pretty_table(io, se_sum;
            title = "Standard Errors Summary",
            column_labels = ["", "Med SE(Λ)", "Max SE(Λ)", "Med SE(F)", "Max SE(F)"],
            alignment = [:l, :r, :r, :r, :r],
        )
    end

    n_factors_show = min(m.r, 3)
    n_top = min(5, N)
    names = m.varnames
    degen_tol = sqrt(eps(T))
    nd = Distributions.Normal()
    for f in 1:n_factors_show
        loadings_f = m.loadings[:, f]
        sorted_idx = sortperm(abs.(loadings_f); rev=true)
        top_idx = sorted_idx[1:n_top]
        if m.se_loadings !== nothing
            se_f = @view m.se_loadings[:, f]
            load_data = Matrix{Any}(undef, n_top, 5)
            for (row, idx) in enumerate(top_idx)
                est = loadings_f[idx]
                sei = se_f[idx]
                load_data[row, 1] = names[idx]
                load_data[row, 2] = _fmt(est)
                load_data[row, 3] = _fmt(sei)
                if !isfinite(est) || !isfinite(sei) || sei <= degen_tol * max(abs(est), one(T))
                    load_data[row, 4] = "—"
                    load_data[row, 5] = "—"
                else
                    zval = est / sei
                    pval = T(2) * (one(T) - T(Distributions.cdf(nd, abs(zval))))
                    load_data[row, 4] = _fmt(zval; digits=3)
                    load_data[row, 5] = _format_pvalue(pval)
                end
            end
            _pretty_table(io, load_data;
                title = "Top Loadings — Factor $f",
                column_labels = ["Variable", "Loading", "Std.Err.", "z", "P>|z|"],
                alignment = [:l, :r, :r, :r, :r],
            )
        else
            load_data = Matrix{Any}(undef, n_top, 2)
            for (row, idx) in enumerate(top_idx)
                load_data[row, 1] = names[idx]
                load_data[row, 2] = _fmt(loadings_f[idx])
            end
            _pretty_table(io, load_data;
                title = "Top Loadings — Factor $f",
                column_labels = ["Variable", "Loading"],
                alignment = [:l, :r],
            )
        end
    end

    mean_pr2 = T(Statistics.mean(m.pseudo_r2))
    med_pr2 = T(Statistics.median(m.pseudo_r2))
    println(io, "Pseudo-R² (Koenker–Machado): mean = ",
            _fmt(mean_pr2; digits=4), ", median = ", _fmt(med_pr2; digits=4))
    _manifest_footer(io, m.manifest)
end

"""
    report(m::QuantileFactorModel; repro=false)

Print a comprehensive summary of the fitted quantile factor model.
Pass `repro=true` to include the reproducibility manifest footer.
"""
report(m::QuantileFactorModel; repro::Bool=false) = report(stdout, m; repro=repro)
report(io::IO, m::QuantileFactorModel; repro::Bool=false) =
    (show(IOContext(io, :repro => repro), m); nothing)

