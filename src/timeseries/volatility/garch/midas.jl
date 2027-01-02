# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
GARCH-MIDAS estimation (Engle, Ghysels & Sohn 2013): a mixed-frequency
volatility model splitting the conditional variance into a short-run unit-mean
GARCH(1,1) component and a long-run MIDAS-filtered component driven by a
low-frequency macro or realized-variance series.

Reuses the shared volatility helpers (`_volatility_negloglik`,
`_volatility_loglik_contribs`, `_qmle_sandwich_cov`, `_numerical_hessian`,
`_compute_aic_bic`, `_sanitize_init_params`) and EV-01's Beta MIDAS weight
helper `_midas_weights(θ, K, :beta2)` (imported — not re-derived).
"""


# =============================================================================
# MIDAS design: build the retained-sample lagged-regressor matrix Z (n_ret × K)
# =============================================================================

"""
    _garch_midas_design(r, x_lf, K, m_freq, rv, span) -> (Z, ret_idx, n_blocks)

Build the MIDAS regressor design for a GARCH-MIDAS fit. Each **retained**
high-frequency observation `i` gets a length-`K` row `Z[i,:] = [X_{lag1}, …,
X_{lagK}]` (most-recent-first) so that `τ = exp(m + θ·(Z·φ))`.

- `span=:fixed` — one long-run value per calendar block: `X_t` is `x_lf[t]`
  (`rv=:macro`) or the block realized variance `Σ_{i∈block t} r_i²`
  (`rv=:realized`). Block `t` uses lags `X_{t-1},…,X_{t-K}`; the first `K` blocks
  are dropped (ragged edge).
- `span=:rolling` — long-run varies every HF obs via a trailing rolling realized
  variance `RV_i = Σ_{j=0}^{m_freq-1} r_{i-j}²`, with MIDAS lags spaced by
  `m_freq`: `Z[i,:] = [RV_{i-m_freq},…,RV_{i-K·m_freq}]`. The first `(K+1)·m_freq`
  HF obs are dropped.

Returns the `Float64` design `Z`, the retained HF indices `ret_idx` (into `r`),
and the number of complete blocks `n_blocks`.
"""
function _garch_midas_design(r::Vector{Float64}, x_lf::Vector{Float64}, K::Int,
                             m_freq::Int, rv::Symbol, span::Symbol)
    n_hf = length(r)
    n_blocks = fld(n_hf, m_freq)
    n_blocks > K + 1 ||
        throw(ArgumentError("need > K+1 = $(K+1) complete blocks of length m_freq=$m_freq; " *
                            "got $n_blocks (n_hf=$n_hf)"))

    if span === :fixed
        # per-block low-frequency driver X_t, t = 1..n_blocks
        X = Vector{Float64}(undef, n_blocks)
        if rv === :macro
            length(x_lf) >= n_blocks ||
                throw(ArgumentError("rv=:macro needs length(x_lf) ≥ n_blocks=$n_blocks, got $(length(x_lf))"))
            @inbounds for t in 1:n_blocks
                X[t] = x_lf[t]
            end
        elseif rv === :realized
            @inbounds for t in 1:n_blocks
                s = 0.0
                for i in ((t-1)*m_freq+1):(t*m_freq)
                    s += r[i]^2
                end
                X[t] = s
            end
        else
            throw(ArgumentError("rv must be :macro or :realized, got :$rv"))
        end

        ret_idx = Int[]
        rows = Vector{Vector{Float64}}()
        @inbounds for t in (K+1):n_blocks
            xlag = [X[t-k] for k in 1:K]           # most-recent-first
            for i in ((t-1)*m_freq+1):(t*m_freq)
                push!(ret_idx, i)
                push!(rows, xlag)
            end
        end
        Z = Matrix{Float64}(undef, length(ret_idx), K)
        @inbounds for (row, xr) in enumerate(rows)
            Z[row, :] .= xr
        end
        return Z, ret_idx, n_blocks

    elseif span === :rolling
        # Trailing rolling realized variance RV[i] = Σ_{j=0}^{m_freq-1} r[i-j]²
        RV = fill(NaN, n_hf)
        @inbounds for i in m_freq:n_hf
            s = 0.0
            for j in 0:(m_freq-1)
                s += r[i-j]^2
            end
            RV[i] = s
        end
        # Non-overlapping strictly-prior rolling blocks for day i (Engle–Ghysels–Sohn 2013 eq. 10):
        #   lag k=1 covers days (i-1)..(i-m_freq) = RV[i-1],
        #   lag k   covers days (i-(k-1)m_freq-1)..(i-k·m_freq) = RV[i-1-(k-1)*m_freq].
        start = K * m_freq                # smallest i with RV[i-1-(K-1)*m_freq] = RV[m_freq] valid is start+1
        start < n_hf ||
            throw(ArgumentError("rolling span needs n_hf > K·m_freq = $start, got $n_hf"))
        ret_idx = collect((start + 1):n_hf)
        Z = Matrix{Float64}(undef, length(ret_idx), K)
        @inbounds for (row, i) in enumerate(ret_idx)
            for k in 1:K
                Z[row, k] = RV[i - 1 - (k - 1) * m_freq]
            end
        end
        return Z, ret_idx, n_blocks
    else
        throw(ArgumentError("span must be :fixed or :rolling, got :$span"))
    end
end

# =============================================================================
# Core filter (generic in T so ForwardDiff Duals propagate)
# =============================================================================

"""
    _garch_midas_filter(mu, alpha, beta, m, theta, w, r_ret, Z, K)
        -> (tau, g, sigma2)

Compute the long-run `τ`, short-run unit-mean `g`, and total variance `σ² = τ·g`
over the retained sample `r_ret` given the natural parameters and MIDAS design
`Z` (`n_ret × K`). The short-run recursion divides the lagged squared residual by
`τ` (the `√τ` innovation scaling), initialising `g[1]=1`.
"""
function _garch_midas_filter(mu::T, alpha::T, beta::T, m::T, theta::T, w::T,
                             r_ret::AbstractVector, Z::AbstractMatrix, K::Int) where {T}
    n = length(r_ret)
    phi = _midas_weights([one(T), w], K, :beta2)        # length K, sums to 1
    mp = Z * phi                                         # Σ_k φ_k X_{lag k}
    z = m .+ theta .* mp
    z = clamp.(z, T(-50), T(50))                         # guard exp overflow
    tau = exp.(z)
    resid = T.(r_ret) .- mu
    g = Vector{T}(undef, n)
    g[1] = one(T)
    omega_g = one(T) - alpha - beta
    @inbounds for i in 2:n
        g[i] = omega_g + alpha * resid[i-1]^2 / tau[i-1] + beta * g[i-1]
    end
    sigma2 = tau .* g
    return tau, g, sigma2
end

# =============================================================================
# (Negative) log-likelihood
# =============================================================================

# optimization-space params: [μ, log α, log β, m, θ, w̃]  with  w = 1 + exp(w̃)
function _garch_midas_unpack(p::AbstractVector{T}) where {T}
    mu    = p[1]
    alpha = exp(p[2])
    beta  = exp(p[3])
    m     = p[4]
    theta = p[5]
    w     = one(T) + exp(p[6])
    return mu, alpha, beta, m, theta, w
end

function _garch_midas_negloglik(p::AbstractVector{S}, r_ret::AbstractVector,
                                Z::AbstractMatrix, K::Int) where {S<:Real}
    mu, alpha, beta, m, theta, w = _garch_midas_unpack(p)
    (alpha + beta) >= one(S) && return S(1e10)          # short-run stationarity
    _, _, sigma2 = _garch_midas_filter(mu, alpha, beta, m, theta, w, r_ret, Z, K)
    resid = r_ret .- mu
    _volatility_negloglik(sigma2, resid .^ 2, length(r_ret))
end

# per-observation Gaussian log-lik contributions (no stationarity guard — evaluated
# at the stationary optimum). Generic so ForwardDiff.jacobian gives the n×6 score S.
function _garch_midas_loglik_contribs(p, r_ret, Z, K::Int)
    mu, alpha, beta, m, theta, w = _garch_midas_unpack(p)
    _, _, sigma2 = _garch_midas_filter(mu, alpha, beta, m, theta, w, r_ret, Z, K)
    resid = r_ret .- mu
    _volatility_loglik_contribs(sigma2, resid .^ 2)
end

# =============================================================================
# Estimation
# =============================================================================

"""
    estimate_garch_midas(r, x_lf; K=12, m, rv=:macro, span=:fixed, max_iter=1000) -> GARCHMIDASModel

Estimate a GARCH-MIDAS model (Engle, Ghysels & Sohn 2013) by Gaussian QMLE.

The conditional variance is `σ²_{i,t} = τ_t · g_{i,t}` with a unit-mean short-run
GARCH(1,1) `g` on the τ-standardized return and a long-run MIDAS component
`τ_t = exp(m + θ Σ_{k=1}^K φ_k(w) X_{t-k})` (Beta weights, monotone decaying).

# Arguments
- `r`: high-frequency return series.
- `x_lf`: low-frequency driver, one value per block (`rv=:macro`). Ignored — pass
  `Float64[]` — for `rv=:realized`.

# Keyword Arguments
- `K::Int=12`: number of MIDAS lags.
- `m::Int`: high-to-low frequency ratio, i.e. HF observations per LF block (required).
- `rv::Symbol=:macro`: `:macro` (exogenous `x_lf`) or `:realized` (realized variance from `r`).
- `span::Symbol=:fixed`: `:fixed` (calendar-block τ) or `:rolling` (rolling-RV τ, `rv` ignored).
- `max_iter::Int=1000`: maximum optimizer iterations.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
m = estimate_garch_midas(r, x_lf; K=12, m=22)
report(m)
m.variance_ratio            # long-run share of total variance variation
```
"""
function estimate_garch_midas(r::AbstractVector, x_lf::AbstractVector;
                              K::Int=12, m::Int,
                              rv::Symbol=:macro, span::Symbol=:fixed,
                              max_iter::Int=1000,
                              dates::Union{Nothing,AbstractVector}=nothing)
    _validate_data(r, "r")
    _validate_nonconstant_volatility_series(r, "r")
    dts = _coerce_model_dates(dates; len=length(r))
    K >= 2 || throw(ArgumentError("K must be ≥ 2 (Beta MIDAS weights), got K=$K"))
    m >= 1 || throw(ArgumentError("m must be ≥ 1, got $m"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    span in (:fixed, :rolling) || throw(ArgumentError("span must be :fixed or :rolling, got :$span"))
    rv in (:macro, :realized) || throw(ArgumentError("rv must be :macro or :realized, got :$rv"))
    if span === :fixed && rv === :macro
        _validate_data(x_lf, "x_lf")
    end
    r_full = Vector{Float64}(r)
    x_full = Vector{Float64}(x_lf)
    length(r_full) >= 20 || throw(ArgumentError("need at least 20 observations, got $(length(r_full))"))

    Z, ret_idx, n_blocks = _garch_midas_design(r_full, x_full, K, m, rv, span)
    r_ret = r_full[ret_idx]
    dts_ret = dts === nothing ? nothing : dts[ret_idx]
    n_ret = length(r_ret)
    n_ret > 6 || throw(ArgumentError(
        "GARCH-MIDAS retained sample ($n_ret) must exceed parameter count (6); supply more observations or smaller K/m"))
    _validate_nonconstant_volatility_series(r_ret, "retained r")

    # --- initial parameters (optimization space) --------------------------------
    mu0 = mean(r_ret)
    v0 = var(r_ret .- mu0; corrected=false)
    a0, b0 = 0.05, 0.85
    m0 = log(max(v0, eps()))       # θ starts at 0 ⇒ τ ≈ exp(m0) ≈ variance level
    th0 = 0.0
    wt0 = log(2.0)                 # w = 1 + exp(w̃) = 3 (moderate decay)
    p0 = _sanitize_init_params([mu0, log(a0), log(b0), m0, th0, wt0])

    nm_iters = max_iter >= 1000 ? 3 * max_iter : max_iter
    obj = p -> _garch_midas_negloglik(p, r_ret, Z, K)
    res1 = _minimize_unconstrained(obj, p0; method=:nelder_mead, iterations=nm_iters)
    # The long-run MIDAS weight `w` sits on a near-flat ridge, so LBFGS's gradient
    # criterion can stall just shy of tolerance; accept an f/x-based stationary point
    # too so a genuinely-flat direction still counts as converged.
    res2 = _minimize_unconstrained(obj, res1.minimizer; method=:lbfgs,
                                   iterations=max_iter, g_tol=1e-7,
                                   f_reltol=1e-11, x_reltol=1e-10)
    res = _minimize_unconstrained(obj, res2.minimizer; method=:lbfgs,
                                  iterations=max_iter, g_tol=1e-7,
                                  f_reltol=1e-11, x_reltol=1e-10)
    best = res1
    for cand in (res2, res)
        if isfinite(cand.minimum) && cand.minimum <= best.minimum
            best = cand
        end
    end
    p_opt = best.minimizer
    negll = best.minimum
    converged = best.converged
    iters = best.iterations
    mu, alpha, beta, m_const, theta, w = _garch_midas_unpack(p_opt)
    if !isfinite(negll) || negll >= 1e9 || alpha + beta >= 1.0
        converged = false
    end

    tau, g, sigma2 = _garch_midas_filter(mu, alpha, beta, m_const, theta, w, r_ret, Z, K)
    phi = _midas_weights([1.0, w], K, :beta2)
    resid = r_ret .- mu
    std_resid = resid ./ sqrt.(sigma2)

    # variance ratio VR = Var(log τ) / Var(log σ²)
    log_tau = log.(tau)
    log_sig = log.(sigma2)
    vr = var(log_sig; corrected=false) > 0 ?
         var(log_tau; corrected=false) / var(log_sig; corrected=false) : 0.0

    loglik = -negll
    aic_val, bic_val = _compute_aic_bic(loglik, 6, n_ret)

    # QMLE sandwich covariance in optimization space (evaluated at the optimum)
    param_vcov = try
        H = _numerical_hessian(obj, p_opt)
        S = ForwardDiff.jacobian(θ_ -> _garch_midas_loglik_contribs(θ_, r_ret, Z, K), p_opt)
        Matrix{Float64}(_qmle_sandwich_cov(H, S))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(NaN, 6, 6)
    end

    converged || _warn_nonconvergence("estimate_garch_midas", iters, max_iter; metric=loglik)

    GARCHMIDASModel{Float64}(r_full, x_full, mu, alpha, beta, m_const, theta, w,
                             phi, tau, g, sigma2, ret_idx, resid, std_resid, vr,
                             K, m, n_blocks, rv, span, loglik, aic_val, bic_val,
                             :qmle, converged, iters, param_vcov, dts_ret)
end

# convenience: realized-variance driver (no exogenous x_lf needed)
"""
    estimate_garch_midas(r; K=12, m, rv=:realized, span=:fixed, max_iter=1000) -> GARCHMIDASModel

Convenience method with the long-run component driven by realized variance
computed from `r` itself (no exogenous low-frequency series).
"""
function estimate_garch_midas(r::AbstractVector; K::Int=12, m::Int,
                              rv::Symbol=:realized, span::Symbol=:fixed,
                              max_iter::Int=1000,
                              dates::Union{Nothing,AbstractVector}=nothing)
    estimate_garch_midas(r, Float64[]; K=K, m=m, rv=rv, span=span, max_iter=max_iter, dates=dates)
end

# =============================================================================
# Standard errors (delta method: elementwise transform → natural)
# =============================================================================

"""
    StatsAPI.vcov(m::GARCHMIDASModel{T}; cov_type=:robust) -> Matrix{T}

Full delta-method variance-covariance matrix matching `coef(m) = [μ, α, β, m, θ, w]`.
`cov_type`: `:robust` (default, Bollerslev–Wooldridge QMLE sandwich) or `:hessian`.
"""
function StatsAPI.vcov(m::GARCHMIDASModel{T}; cov_type::Symbol=:robust) where {T}
    cov_type in (:robust, :hessian) ||
        throw(ArgumentError("cov_type must be :robust or :hessian, got :$cov_type"))

    lo = floatmin(T)
    p_opt = [m.mu, log(max(m.alpha, lo)), log(max(m.beta, lo)), m.m_const, m.theta, log(max(m.w - one(T), lo))]

    C_opt = if cov_type === :robust && size(m.param_vcov, 1) == 6 && all(isfinite, m.param_vcov)
        m.param_vcov
    else
        Z, ret_idx, _ = _garch_midas_design(Vector{Float64}(m.y), Vector{Float64}(m.x_lf),
                                             m.K, m.m, m.rv, m.span)
        r_ret = Vector{Float64}(m.y[ret_idx])
        obj = p -> _garch_midas_negloglik(p, r_ret, Z, m.K)
        try
            H = _numerical_hessian(obj, p_opt)
            if cov_type === :robust
                S = ForwardDiff.jacobian(θ_ -> _garch_midas_loglik_contribs(θ_, r_ret, Z, m.K), p_opt)
                _qmle_sandwich_cov(H, S)
            else
                _hessian_cov_inv(H)
            end
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return fill(T(NaN), 6, 6)
        end
    end

    jac = T[one(T), m.alpha, m.beta, one(T), one(T), m.w - one(T)]
    V = (jac .* C_opt) .* jac'
    return Matrix{T}(Symmetric(T(0.5) .* (V .+ V')))
end

"""
    StatsAPI.stderror(m::GARCHMIDASModel{T}; cov_type=:robust) -> Vector{T}

Standard errors for `coef(m) = [μ, α, β, m, θ, w]` via the delta method on the
elementwise optimization→natural transform (`α=exp·`, `β=exp·`, `w=1+exp·`).

`cov_type`: `:robust` (default) uses the cached Bollerslev–Wooldridge QMLE
sandwich `H⁻¹(S'S)H⁻¹`; `:hessian` uses inverse observed information `H⁻¹`.
"""
function StatsAPI.stderror(m::GARCHMIDASModel{T}; cov_type::Symbol=:robust) where {T}
    V = StatsAPI.vcov(m; cov_type=cov_type)
    return _vol_diag_se(V)
end

# =============================================================================
# Forecasting
# =============================================================================

"""Compute 1-block/1-step-ahead long-run τ_{T+1} using the already-observed final block."""
function _garch_midas_next_tau(m::GARCHMIDASModel{T}) where {T}
    K, m_freq = m.K, m.m
    x_lags = Vector{T}(undef, K)
    if m.span === :fixed
        if m.rv === :macro && length(m.x_lf) >= m.n_blocks
            @inbounds for k in 1:K
                x_lags[k] = T(m.x_lf[m.n_blocks + 1 - k])
            end
        else
            @inbounds for k in 1:K
                blk = m.n_blocks + 1 - k
                s = zero(T)
                for i in ((blk - 1) * m_freq + 1):(blk * m_freq)
                    s += m.y[i]^2
                end
                x_lags[k] = s
            end
        end
    else
        # span === :rolling: at day n_hf + 1, lag k covers days n_hf-(k-1)*m_freq back m_freq days
        n_hf = length(m.y)
        @inbounds for k in 1:K
            end_i = n_hf - (k - 1) * m_freq
            s = zero(T)
            for j in 0:(m_freq - 1)
                s += m.y[end_i - j]^2
            end
            x_lags[k] = s
        end
    end
    z = clamp(m.m_const + m.theta * dot(m.weights, x_lags), T(-50), T(50))
    return exp(z)
end

"""
    forecast(m::GARCHMIDASModel, h) -> GARCHMIDASForecast{T}

Iterate the GARCH-MIDAS conditional variance `h` steps ahead. The short-run `g`
mean-reverts to 1 at rate `α+β`; the long-run `τ_{T+1}` is updated using the
already-observed final low-frequency block (or trailing rolling RV window at `T`).
Returns a [`GARCHMIDASForecast`](@ref) with `.forecast` (`τ·g`), `.long_run`,
`.short_run`, and `.horizon`.
"""
function forecast(m::GARCHMIDASModel{T}, h::Int) where {T}
    h < 1 && throw(ArgumentError("Forecast horizon must be ≥ 1"))
    tau_last = m.tau[end]
    tau_next = _garch_midas_next_tau(m)
    g_last = m.g[end]
    resid_last = m.residuals[end]
    ab = m.alpha + m.beta
    omega_g = one(T) - ab

    total = Vector{T}(undef, h)
    long_run = fill(tau_next, h)
    short_run = Vector{T}(undef, h)

    # one-step-ahead uses the realized last shock scaled by τ_T; thereafter g mean-reverts to 1
    g_prev = g_last
    g1 = omega_g + m.alpha * resid_last^2 / tau_last + m.beta * g_last
    for k in 1:h
        gk = k == 1 ? g1 : (one(T) + ab * (g_prev - one(T)))
        short_run[k] = gk
        total[k] = tau_next * gk
        g_prev = gk
    end
    return GARCHMIDASForecast{T}(total, long_run, short_run, h, m.dates)
end

StatsAPI.predict(m::GARCHMIDASModel, h::Int) = forecast(m, h).forecast

# =============================================================================
# Display
# =============================================================================

function _show_garch_midas(io::IO, m::GARCHMIDASModel{T}) where {T}
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 6)
    end
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    # short-run block: μ, α, β
    sr_names = String["μ (mean)", "α (ARCH)", "β (GARCH)"]
    sr_vals = T[m.mu, m.alpha, m.beta]
    _coef_table(io, "GARCH-MIDAS ($(m.rv), span=$(m.span), K=$(m.K), m=$(m.m))",
                sr_names, sr_vals, se[1:3]; dist=:z, level=lv)
    # long-run / MIDAS block: m, θ, w
    lr_names = String["m (LR const)", "θ (MIDAS)", "w (Beta shape)"]
    lr_vals = T[m.m_const, m.theta, m.w]
    _coef_table(io, "Long-run (MIDAS) parameters", lr_names, lr_vals, se[4:6]; dist=:z, level=lv)

    fit_data = Any[
        "HF observations"  length(m.y);
        "Retained obs"     length(m.ret_idx);
        "LF blocks"        m.n_blocks;
        "Persistence α+β"  _fmt(persistence(m));
        "Variance ratio"   _fmt(m.variance_ratio);
        "Log-likelihood"   _fmt(m.loglik; digits=4);
        "AIC"              _fmt(m.aic; digits=4);
        "BIC"              _fmt(m.bic; digits=4);
        "Converged"        _yesno(m.converged)
    ]
    _pretty_table(io, fit_data; column_labels=["Fit", "Value"], alignment=[:l, :r])
    _sig_legend(io)
end
