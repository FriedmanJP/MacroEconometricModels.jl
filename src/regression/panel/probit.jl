# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel probit regression: pooled, random effects (Gauss-Hermite quadrature),
and correlated random effects (Mundlak).
No FE probit (incidental parameters problem -- no conditioning trick for probit).
"""


# =============================================================================
# estimate_panel_probit — Main Entry Point
# =============================================================================

"""
    estimate_panel_probit(pd, depvar, indepvars; model=:pooled, cov_type=:cluster,
                          max_iter=200, tol=1e-8, n_quadrature=12) -> PanelProbitModel{T}

Estimate a panel probit regression model.

# Arguments
- `pd::PanelData{T}` -- panel data container (created via `xtset`)
- `depvar::Symbol` -- binary dependent variable (0/1)
- `indepvars::Vector{Symbol}` -- independent variable names

# Keyword Arguments
- `model::Symbol` -- `:pooled`, `:re`, or `:cre` (default: `:pooled`).
  No `:fe` — the incidental parameters problem has no conditioning trick for probit.
- `cov_type::Symbol` -- covariance type: `:ols` / `:mle` (information inverse) or `:cluster` (default)
- `max_iter::Int` -- maximum iterations (default 200)
- `tol` -- convergence tolerance (default 1e-8)
- `n_quadrature::Int` -- Gauss-Hermite quadrature points for RE/CRE (default 12)

# Returns
`PanelProbitModel{T}` with estimated coefficients and diagnostics.

# Examples
```julia
using DataFrames, Distributions
df = DataFrame(id=repeat(1:50, inner=10), t=repeat(1:10, 50),
               x1=randn(500), x2=randn(500))
p = cdf.(Normal(), 0.8 .* df.x1 .- 0.5 .* df.x2)
df.y = Float64.(rand(500) .< p)
pd = xtset(df, :id, :t)
m = estimate_panel_probit(pd, :y, [:x1, :x2])
m_re = estimate_panel_probit(pd, :y, [:x1, :x2]; model=:re)
```

# References
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
"""
function estimate_panel_probit(pd::PanelData{T}, depvar::Union{Symbol,AbstractString},
                               indepvars::AbstractVector;
                               model::Symbol=:pooled, cov_type::Symbol=:cluster,
                               max_iter::Int=200, tol::Real=default_abstol(T),
                               n_quadrature::Int=12) where {T<:AbstractFloat}
    dep_sym = Symbol(depvar)
    indep_syms = Symbol[Symbol(v) for v in indepvars]
    model in (:pooled, :re, :cre) ||
        throw(ArgumentError("model must be :pooled, :re, or :cre; got :$model (no FE probit — incidental parameters problem)"))
    cov_type in (:ols, :mle, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :mle, or :cluster; got :$cov_type"))

    # ---- Extract data columns ----
    y_idx = findfirst(==(String(dep_sym)), pd.varnames)
    y_idx === nothing && throw(ArgumentError("Variable :$dep_sym not found in panel data. Available: $(pd.varnames)"))

    x_idxs = Int[]
    for v in indep_syms
        idx = findfirst(==(String(v)), pd.varnames)
        idx === nothing && throw(ArgumentError("Variable :$v not found in panel data. Available: $(pd.varnames)"))
        push!(x_idxs, idx)
    end

    pd, _ = _panel_listwise_filter(pd, vcat([y_idx], x_idxs); caller="estimate_panel_probit")
    y = pd.data[:, y_idx]
    X = pd.data[:, x_idxs]
    n = length(y)
    k = length(indep_syms)

    all(yi -> yi == zero(T) || yi == one(T), y) ||
        throw(ArgumentError("Dependent variable must be binary (0/1)"))

    groups = pd.group_id
    unique_groups = sort(unique(groups))
    N = length(unique_groups)

    if model == :pooled
        return _xtprobit_pooled(pd, y, X, groups, unique_groups, N, n, k, indep_syms, cov_type, max_iter, T(tol); depvar_name=string(dep_sym))
    elseif model == :re
        return _xtprobit_re(pd, y, X, groups, unique_groups, N, n, k, indep_syms, cov_type, max_iter, T(tol), n_quadrature; depvar_name=string(dep_sym))
    elseif model == :cre
        return _xtprobit_cre(pd, y, X, groups, unique_groups, N, n, k, indep_syms, cov_type, max_iter, T(tol), n_quadrature; depvar_name=string(dep_sym))
    end
end

# =============================================================================
# Pooled Probit with Cluster SEs
# =============================================================================

function _xtprobit_pooled(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                          groups::Vector{Int}, unique_groups::Vector{Int},
                          N::Int, n::Int, k::Int, indepvars::Vector{Symbol},
                          cov_type::Symbol, maxiter::Int, tol::T;
                          depvar_name::String="y") where {T}
    k_full = k + 1
    n > k_full || throw(ArgumentError(
        "estimate_panel_probit (:pooled): need n > k + 1 (n=$n, k=$k + intercept)"))
    s_y = sum(y)
    (s_y > zero(T) && s_y < T(n)) || throw(ArgumentError(
        "estimate_panel_probit (:pooled): dependent variable has no variation (all 0 or all 1)"))
    X_c = hcat(ones(T, n), X)
    vn = vcat(["_cons"], [String(v) for v in indepvars])

    beta, mu, w, loglik_val, converged, iterations = _irls_probit(y, X_c; max_iter=maxiter, tol=tol)
    converged || _warn_nonconvergence("estimate_xtprobit (:pooled)", iterations, maxiter)

    p_bar = clamp(mean(y), T(1e-10), one(T) - T(1e-10))
    loglik_null = T(n) * (p_bar * log(p_bar) + (one(T) - p_bar) * log(one(T) - p_bar))

    # Recompute exact Fisher scoring weights at the converged beta (_irls_probit exits on
    # log-likelihood tolerance before refreshing w from the penultimate iterate).
    d_std = Normal(zero(T), one(T))
    eta = X_c * beta
    w_final = Vector{T}(undef, n)
    @inbounds for i in 1:n
        mu_i = clamp(T(cdf(d_std, eta[i])), T(1e-12), one(T) - T(1e-12))
        mu[i] = mu_i
        phi_i = T(pdf(d_std, eta[i]))
        denom_i = max(mu_i * (one(T) - mu_i), T(1e-30))
        w_final[i] = max((phi_i * phi_i) / denom_i, T(1e-30))
    end

    W = Diagonal(w_final)
    XtWX = X_c' * W * X_c
    info_inv = robust_inv(XtWX)

    if cov_type == :cluster
        # Exact non-canonical Probit link score factor:
        # s_i = [φ(η_i) / (Φ(η_i)(1 - Φ(η_i)))] * (y_i - Φ(η_i)) * x_i = q_i * λ(q_i * η_i) * x_i
        # where q_i = 2y_i - 1 ∈ {-1, +1} and λ(z) = φ(z)/Φ(z) (RP-C4).
        score_resid = Vector{T}(undef, n)
        @inbounds for i in 1:n
            qi = 2 * y[i] - one(T)
            score_resid[i] = qi * _agh_probit_mills(qi * eta[i])
        end
        vcov_mat = _panel_cluster_vcov(X_c, score_resid, info_inv, groups)
    else
        vcov_mat = info_inv
    end

    pseudo_r2 = one(T) - loglik_val / loglik_null
    aic_val = -2 * loglik_val + 2 * T(k_full)
    bic_val = -2 * loglik_val + log(T(n)) * T(k_full)

    PanelProbitModel{T}(
        beta, vcov_mat, y, X_c, mu,
        loglik_val, loglik_null, pseudo_r2, aic_val, bic_val,
        nothing, nothing,
        vn, :pooled, cov_type, converged, iterations, n, N, pd, depvar_name
    )
end

# =============================================================================
# RE Probit — Adaptive Gauss-Hermite Quadrature & Louis Observed Information
# =============================================================================

@inline function _agh_probit_logcdf(z::S) where {S}
    return logcdf(Normal(zero(S), one(S)), z)
end

"""
    _agh_probit_mills(z) -> λ(z) = φ(z) / Φ(z)

Overflow/underflow-safe inverse Mills ratio for the standard normal. Never clamps tails:
uses exact `exp(logpdf - logcdf)` for `z ∈ [-30, 30]` and the 3-term asymptotic expansion
`-z - 1/z + 2/z³ - 10/z⁵` for `z < -30` (exact to < 1e-10 and ForwardDiff-safe).
"""
@inline function _agh_probit_mills(z::S) where {S}
    if z < S(-30)
        iz = one(S) / z
        iz2 = iz * iz
        return -z - iz * (one(S) - S(2) * iz2 + S(10) * iz2 * iz2)
    elseif z > S(30)
        return zero(S)
    else
        d = Normal(zero(S), one(S))
        return exp(logpdf(d, z) - logcdf(d, z))
    end
end

"""
    _agh_probit_group_mode(eta, yg, inv_s2; maxiter=200) -> alpha

Posterior mode `μ̂` of `h(α) = Σ_j log Φ(q_j(η_j + α)) - α²/(2σ²)` (`q_j = 2y_j - 1`)
by bracketed, cancellation-free safeguarded Newton. Strictly globally concave (`h'' < 0`).
"""
function _agh_probit_group_mode(eta::AbstractVector{S}, yg::AbstractVector{<:Real},
                                inv_s2::S; maxiter::Int=200) where {S}
    probit_parts = function (alpha::S)
        c = zero(S)
        cp = zero(S)
        @inbounds for j in eachindex(eta)
            qj = 2 * S(yg[j]) - one(S)
            zj = qj * (eta[j] + alpha)
            lam = _agh_probit_mills(zj)
            c += qj * lam
            cp -= lam * (lam + zj)
        end
        c, cp
    end
    alpha = zero(S)
    c, cp = probit_parts(alpha)
    hp = c - alpha * inv_s2
    abs(hp) < S(1e-10) && return alpha
    local lo::S, hi::S
    if hp > 0
        lo = alpha
        step = one(S)
        hi = lo + step
        hp_hi = (ch = probit_parts(hi)[1]; ch - hi * inv_s2)
        nexp = 0
        while hp_hi > 0 && nexp < 60
            lo = hi
            step *= 2
            hi = lo + step
            hp_hi = (ch = probit_parts(hi)[1]; ch - hi * inv_s2)
            nexp += 1
        end
        hp_hi > 0 && return hi
    else
        hi = alpha
        step = one(S)
        lo = hi - step
        hp_lo = (cl = probit_parts(lo)[1]; cl - lo * inv_s2)
        nexp = 0
        while hp_lo < 0 && nexp < 60
            hi = lo
            step *= 2
            lo = hi - step
            hp_lo = (cl = probit_parts(lo)[1]; cl - lo * inv_s2)
            nexp += 1
        end
        hp_lo < 0 && return lo
    end
    for _ in 1:maxiter
        denom = max(inv_s2 - cp, eps(one(S)))
        cand = (c - alpha * cp) / denom
        alpha_new = (lo < cand < hi) ? cand : (lo + hi) / 2
        alpha_new == alpha && break
        alpha = alpha_new
        c, cp = probit_parts(alpha)
        hp = c - alpha * inv_s2
        abs(hp) < S(1e-10) && break
        if hp > 0
            lo = alpha
        else
            hi = alpha
        end
    end
    alpha
end

"""
    _re_probit_agh_loglik(theta, y, X_c, unique_groups, group_obs, x_nodes, w_nodes;
                          agh_newton_iters=200) -> S

Adaptive Gauss-Hermite marginal log-likelihood for RE/CRE probit (Liu & Pierce 1994).
Generic in `S` so ForwardDiff computes exact gradients without tail clamping or underflow.
"""
function _re_probit_agh_loglik(theta::AbstractVector{S}, y::Vector{T}, X_c::Matrix{T},
                               unique_groups::Vector{Int}, group_obs::Dict{Int,Vector{Int}},
                               x_nodes::Vector{Float64}, w_nodes::Vector{Float64};
                               agh_newton_iters::Int=200) where {S,T}
    k = size(X_c, 2)
    beta = theta[1:k]
    log_sigma_u = clamp(theta[k + 1], S(-340), S(340))
    inv_s2 = exp(-2 * log_sigma_u)
    nq = length(x_nodes)
    half_log2pi = S(0.5 * log(2π))
    log_sqrt2 = S(0.5 * log(2.0))
    total = zero(S)

    for g in unique_groups
        idx = group_obs[g]
        eta = @view(X_c[idx, :]) * beta
        yg = @view y[idx]

        alpha = _agh_probit_group_mode(eta, yg, inv_s2; maxiter=agh_newton_iters)
        info = inv_s2
        @inbounds for j in eachindex(eta)
            qj = 2 * S(yg[j]) - one(S)
            zj = qj * (eta[j] + alpha)
            lam = _agh_probit_mills(zj)
            info += lam * (lam + zj)
        end
        sighat = one(S) / sqrt(max(info, eps(one(S))))

        logvals = Vector{S}(undef, nq)
        @inbounds for q in 1:nq
            a = alpha + sqrt(S(2)) * sighat * S(x_nodes[q])
            logw = log_sqrt2 + log(sighat) + log(S(w_nodes[q])) + S(x_nodes[q])^2
            ll = zero(S)
            for j in eachindex(eta)
                qj = 2 * S(yg[j]) - one(S)
                ll += _agh_probit_logcdf(qj * (eta[j] + a))
            end
            logphi = -half_log2pi - log_sigma_u - a^2 * inv_s2 / 2
            logvals[q] = logw + ll + logphi
        end
        mx = maximum(logvals)
        acc = zero(S)
        @inbounds for q in 1:nq
            acc += exp(logvals[q] - mx)
        end
        total += mx + log(acc)
    end
    total
end

"""
    _re_probit_agh_score_info(theta, y, X_c, unique_groups, group_obs, x_nodes, w_nodes)
        -> (score, info, group_scores)

Marginal score and Louis (1982) observed information of the RE/CRE probit marginal
log-likelihood via posterior expectations on the same adaptive Gauss-Hermite nodes.
Complete-data derivatives at `θ = [β; ℓ]` (`ℓ = log σ_u`):
`s_β = Σ_j q_j λ_j x_j`, `s_ℓ = α²/σ² - 1`,
`-H_ββ = Σ_j λ_j(λ_j + z_j) x_j x_j'`, `-H_ℓℓ = 2α²/σ²`, `-H_βℓ = 0`.
"""
function _re_probit_agh_score_info(theta::Vector{T}, y::Vector{T}, X_c::Matrix{T},
                                   unique_groups::Vector{Int},
                                   group_obs::Dict{Int,Vector{Int}},
                                   x_nodes::Vector{Float64},
                                   w_nodes::Vector{Float64}) where {T<:AbstractFloat}
    k = size(X_c, 2)
    n_params = k + 1
    log_sigma_u = clamp(theta[k + 1], T(-340), T(340))
    inv_s2 = exp(-2 * log_sigma_u)
    beta = theta[1:k]
    nq = length(x_nodes)
    half_log2pi = T(0.5 * log(2π))
    log_sqrt2 = T(0.5 * log(2.0))
    G = length(unique_groups)

    score = zeros(T, n_params)
    info = zeros(T, n_params, n_params)
    group_scores = zeros(T, n_params, G)
    logvals = Vector{T}(undef, nq)
    a_nodes = Vector{T}(undef, nq)
    s_node = zeros(T, n_params)
    Es = zeros(T, n_params)
    Ess = zeros(T, n_params, n_params)
    EnegH = zeros(T, n_params, n_params)

    for (gi, g) in enumerate(unique_groups)
        idx = group_obs[g]
        X_g = @view X_c[idx, :]
        eta = X_g * beta
        yg = @view y[idx]

        alpha = _agh_probit_group_mode(eta, yg, inv_s2)
        info_h = inv_s2
        @inbounds for j in eachindex(eta)
            qj = 2 * yg[j] - one(T)
            zj = qj * (eta[j] + alpha)
            lam = _agh_probit_mills(zj)
            info_h += lam * (lam + zj)
        end
        sighat = one(T) / sqrt(max(info_h, eps(one(T))))

        @inbounds for q in 1:nq
            a = alpha + sqrt(T(2)) * sighat * T(x_nodes[q])
            a_nodes[q] = a
            logw = log_sqrt2 + log(sighat) + log(T(w_nodes[q])) + T(x_nodes[q])^2
            ll = zero(T)
            for j in eachindex(eta)
                qj = 2 * yg[j] - one(T)
                ll += _agh_probit_logcdf(qj * (eta[j] + a))
            end
            logphi = -half_log2pi - log_sigma_u - a^2 * inv_s2 / 2
            logvals[q] = logw + ll + logphi
        end
        mx = maximum(logvals)
        acc = zero(T)
        @inbounds for q in 1:nq
            acc += exp(logvals[q] - mx)
        end

        fill!(Es, zero(T)); fill!(Ess, zero(T)); fill!(EnegH, zero(T))
        @inbounds for q in 1:nq
            p_q = exp(logvals[q] - mx) / acc
            p_q > 0 || continue
            a = a_nodes[q]
            fill!(s_node, zero(T))
            for j in eachindex(eta)
                qj = 2 * yg[j] - one(T)
                zj = qj * (eta[j] + a)
                lam = _agh_probit_mills(zj)
                r = qj * lam
                w = lam * (lam + zj)
                for c in 1:k
                    s_node[c] += r * X_g[j, c]
                    for c2 in c:k
                        EnegH[c, c2] += p_q * w * X_g[j, c] * X_g[j, c2]
                    end
                end
            end
            s_node[n_params] = a^2 * inv_s2 - one(T)
            EnegH[n_params, n_params] += p_q * 2 * a^2 * inv_s2
            for c in 1:n_params
                Es[c] += p_q * s_node[c]
                for c2 in c:n_params
                    Ess[c, c2] += p_q * s_node[c] * s_node[c2]
                end
            end
        end
        @inbounds for c in 1:n_params, c2 in c:n_params
            v = EnegH[c, c2] - (Ess[c, c2] - Es[c] * Es[c2])
            info[c, c2] += v
            c2 > c && (info[c2, c] += v)
        end
        score .+= Es
        group_scores[:, gi] .= Es
    end
    score, info, group_scores
end

"""Backwards-compatible wrapper returning `(loglik, grad)` via Adaptive GH."""
function _re_probit_loglik(theta::Vector{T}, y::Vector{T}, X_c::Matrix{T},
                           groups::Vector{Int}, unique_groups::Vector{Int},
                           group_obs::Dict{Int,Vector{Int}},
                           nodes::Vector{Float64}, weights::Vector{Float64}) where {T}
    ll = _re_probit_agh_loglik(theta, y, X_c, unique_groups, group_obs, nodes, weights)
    g = ForwardDiff.gradient(
        th -> _re_probit_agh_loglik(th, y, X_c, unique_groups, group_obs, nodes, weights),
        theta)
    return ll, g
end

# Fit the 2-parameter intercept + σ_u random-effects probit null model (H0: β_slopes = 0)
# so LR χ² tests and McFadden pseudo-R² compare against the RE null rather than pooled σ_u=0 (B5).
function _re_probit_null_loglik(y::Vector{T}, unique_groups::Vector{Int},
                                group_obs::Dict{Int,Vector{Int}},
                                nodes::Vector{Float64}, weights::Vector{Float64},
                                maxiter::Int, tol::T) where {T<:AbstractFloat}
    n = length(y)
    p_bar = clamp(mean(y), T(1e-10), one(T) - T(1e-10))
    ll_pooled = T(n) * (p_bar * log(p_bar) + (one(T) - p_bar) * log(one(T) - p_bar))
    X_null = ones(T, n, 1)
    theta0 = T[T(quantile(Normal(), Float64(p_bar))), zero(T)]
    nll_null(th) = -_re_probit_agh_loglik(th, y, X_null, unique_groups, group_obs, nodes, weights)
    ll_re = try
        res_null = _minimize_unconstrained(nll_null, theta0;
            method=:lbfgs, ad=:forward, g_tol=default_abstol(T),
            iterations=min(maxiter, 500), f_reltol=tol)
        th_null, _ = maxiter > 1 ? _agh_newton_polish(nll_null, res_null.minimizer) : (res_null.minimizer, zero(theta0))
        _re_probit_agh_loglik(th_null, y, X_null, unique_groups, group_obs, nodes, weights)
    catch _err
        _is_optimizer_fallback_error(_err) || rethrow(_err)
        ll_pooled
    end
    isfinite(ll_re) ? max(ll_re, ll_pooled) : ll_pooled
end

function _xtprobit_re_core(pd::PanelData{T}, y::Vector{T}, X_c::Matrix{T},
                           vn::Vector{String}, method::Symbol,
                           groups::Vector{Int}, unique_groups::Vector{Int},
                           N::Int, n::Int, cov_type::Symbol, maxiter::Int,
                           tol::T, n_quadrature::Int, depvar_name::String) where {T}
    k_full = size(X_c, 2)
    n_params = k_full + 1
    n > n_params || throw(ArgumentError(
        "estimate_panel_probit (:$method): need n > n_params (n=$n, n_params=$n_params including intercept and log_sigma_u)"))
    s_y = sum(y)
    (s_y > zero(T) && s_y < T(n)) || throw(ArgumentError(
        "estimate_panel_probit (:$method): dependent variable has no variation (all 0 or all 1)"))
    group_obs = _group_index_map(groups)
    nodes, weights = _gauss_hermite_nodes_weights(n_quadrature)

    beta_init, _, _, _, _, _ = _irls_probit(y, X_c; max_iter=50, tol=max(T(1e-6), default_abstol(T)))
    theta0 = vcat(beta_init, zero(T))

    # Maximize adaptive-GH marginal loglik via LBFGS on exact ForwardDiff gradients
    # + damped-Newton polish (matching RE logit, RP-H3).
    nll(th) = -_re_probit_agh_loglik(th, y, X_c, unique_groups, group_obs, nodes, weights)
    res = _minimize_unconstrained(nll, theta0;
        method=:lbfgs, ad=:forward, g_tol=default_abstol(T), iterations=maxiter, f_reltol=tol)
    theta = res.minimizer
    iterations = res.iterations
    if maxiter > 1
        theta, g_pol = _agh_newton_polish(nll, theta)
    else
        g_pol = ForwardDiff.gradient(nll, theta)
    end
    gnorm = norm(g_pol)

    beta = theta[1:k_full]
    sigma_u = exp(theta[k_full + 1])
    loglik_final = _re_probit_agh_loglik(theta, y, X_c, unique_groups, group_obs, nodes, weights)

    # Louis (1982) observed information + per-group scores for FOC check and VCE
    _, info_L, group_scores = _re_probit_agh_score_info(theta, y, X_c, unique_groups,
                                                        group_obs, nodes, weights)

    converged = isfinite(gnorm) && (gnorm < T(1e-5) ||
                                    _agh_foc_stationary(g_pol, info_L, theta))
    converged || _warn_nonconvergence("estimate_xtprobit (:$method)", iterations, maxiter; metric=gnorm)

    n_params = k_full + 1
    vcov_full = _re_logit_vcov(info_L, group_scores, n, cov_type)
    vcov_mat = vcov_full[1:k_full, 1:k_full]

    # Exact closed-form marginal probability for RE/CRE Probit:
    # E_α[Φ(x'β + α)] = Φ(x'β / √(1 + σ_u²))
    d = Normal(zero(T), one(T))
    denom_marg = sqrt(one(T) + sigma_u^2)
    eta_all = X_c * beta
    fitted = T[T(cdf(d, eta_all[i] / denom_marg)) for i in 1:n]

    loglik_null = _re_probit_null_loglik(y, unique_groups, group_obs, nodes, weights, maxiter, tol)

    pseudo_r2 = one(T) - loglik_final / loglik_null
    aic_val = -2 * loglik_final + 2 * T(n_params)
    bic_val = -2 * loglik_final + log(T(n)) * T(n_params)
    rho = sigma_u^2 / (sigma_u^2 + one(T))

    PanelProbitModel{T}(
        beta, vcov_mat, y, X_c, fitted,
        loglik_final, loglik_null, pseudo_r2, aic_val, bic_val,
        sigma_u, rho,
        vn, method, cov_type, converged, iterations, n, N, pd, depvar_name
    )
end

function _xtprobit_re(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                      groups::Vector{Int}, unique_groups::Vector{Int},
                      N::Int, n::Int, k::Int, indepvars::Vector{Symbol},
                      cov_type::Symbol, maxiter::Int, tol::T,
                      n_quadrature::Int; depvar_name::String="y") where {T}
    X_c = hcat(ones(T, n), X)
    vn = vcat(["_cons"], [String(v) for v in indepvars])
    _xtprobit_re_core(pd, y, X_c, vn, :re, groups, unique_groups, N, n,
                      cov_type, maxiter, tol, n_quadrature, depvar_name)
end

"""Backwards-compatible RE/CRE probit VCE helper using Louis observed information."""
function _re_probit_vcov(theta::Vector{T}, y::Vector{T}, X_c::Matrix{T},
                         groups::Vector{Int}, unique_groups::Vector{Int},
                         group_obs::Dict{Int,Vector{Int}},
                         nodes::Vector{Float64}, weights::Vector{Float64},
                         cov_type::Symbol) where {T<:AbstractFloat}
    _, info_L, group_scores = _re_probit_agh_score_info(theta, y, X_c, unique_groups,
                                                        group_obs, nodes, weights)
    _re_logit_vcov(info_L, group_scores, length(y), cov_type)
end

# =============================================================================
# CRE Probit — Mundlak Augmentation + RE
# =============================================================================

function _xtprobit_cre(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                       groups::Vector{Int}, unique_groups::Vector{Int},
                       N::Int, n::Int, k::Int, indepvars::Vector{Symbol},
                       cov_type::Symbol, maxiter::Int, tol::T,
                       n_quadrature::Int; depvar_name::String="y") where {T}
    # Compute group means and prune time-invariant duplicate _mean columns (G4)
    gmap = _group_index_map(groups)
    X_dm, X_gm = _within_demean_matrix(X, groups, unique_groups)
    tv_cols = Int[p for p in 1:k if norm(@view X_dm[:, p]) > T(1e-12) * max(norm(@view X[:, p]), one(T))]

    X_aug = if isempty(tv_cols)
        X
    else
        X_means = zeros(T, n, length(tv_cols))
        for g in unique_groups
            idx = gmap[g]
            gm = X_gm[g]
            @inbounds for i in idx, (mi, p) in enumerate(tv_cols)
                X_means[i, mi] = gm[p]
            end
        end
        hcat(X, X_means)
    end

    vn_orig = [String(v) for v in indepvars]
    vn_mean = [String(indepvars[p]) * "_mean" for p in tv_cols]
    X_c = hcat(ones(T, n), X_aug)
    vn = vcat(["_cons"], vn_orig, vn_mean)

    _xtprobit_re_core(pd, y, X_c, vn, :cre, groups, unique_groups, N, n,
                      cov_type, maxiter, tol, n_quadrature, depvar_name)
end
