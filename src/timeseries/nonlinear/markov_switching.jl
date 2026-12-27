# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Markov-switching regression and mean-switching autoregression (Hamilton 1989),
estimated by the scaled Hamilton forward filter, the Kim (1994) backward
smoother, EM (Baum–Welch), and an `Optim` maximum-likelihood polish with
delta-method standard errors (EV-07 / #415).

Two public entry points:

- [`estimate_ms`](@ref) — a K-state switching regression `yₜ = xₜ'β_{sₜ} + εₜ`,
  `εₜ ~ N(0, σ²_{sₜ})`, filtered on `K` states.
- [`estimate_ms_ar`](@ref) — the Hamilton (1989) *mean-switching* AR
  `(yₜ − μ_{sₜ}) = Σⱼ φⱼ (y_{t−j} − μ_{s_{t−j}}) + εₜ`, filtered on the `Kᵖ⁺¹`
  expanded regime-path state space and marginalised back to `sₜ`.

This is a DISTINCT code path from `src/nongaussian/heteroskedastic.jl`
(`_hamilton_filter`, variance-regime SVAR identification) and from
`src/filters/hamilton.jl` (`hamilton_filter`, the 2018 detrending filter): here
the mean/level switches. The filter helper is named `_ms_hamilton_filter` to
avoid any symbol collision.

References
- Hamilton, J. D. (1989). A New Approach to the Economic Analysis of
  Nonstationary Time Series and the Business Cycle. *Econometrica* 57(2), 357–384.
- Kim, C.-J. (1994). Dynamic linear models with Markov-switching. *Journal of
  Econometrics* 60(1–2), 1–22.
- Hamilton, J. D. (1994). *Time Series Analysis*, Ch. 22. Princeton Univ. Press.
"""

# =============================================================================
# Scaled Hamilton (1989) forward filter — generic over the number of states M
# =============================================================================

# Recursive primal float extractor: safely unwraps nested ForwardDiff.Duals (e.g. ForwardDiff.hessian).
@inline _ms_primal_float(x::Real) = Float64(x)
@inline _ms_primal_float(x::ForwardDiff.Dual) = _ms_primal_float(ForwardDiff.value(x))

const _MS_SIGMA2_FLOOR = 1e-8

@inline _ms_sig2_from_unconstrained(x::S) where {S} = S(_MS_SIGMA2_FLOOR) + exp(x)
@inline _ms_sig2_to_unconstrained(s2::T) where {T} = log(max(s2 - T(_MS_SIGMA2_FLOOR), T(1e-12)))

"""
    _ms_hamilton_filter(eta, P, xi0) -> (filtered, predicted, loglik)

Scaled Hamilton (1989) forward filter over `M` latent states. `eta` is the
`n × M` matrix of state-conditional densities `η_{t,m} = f(yₜ | sₜ=m, ℱ_{t-1})`,
`P` the `M × M` transition matrix (rows sum to 1), and `xi0` the initial state
distribution (typically the ergodic vector). Returns the filtered probabilities
`Pr(sₜ=m | ℱₜ)`, the one-step predicted probabilities `Pr(sₜ=m | ℱ_{t-1})`, and
the exact log-likelihood `Σₜ log Σₘ ξ_{t|t-1,m} η_{t,m}`.

Element-type-generic (works with `ForwardDiff.Dual` for gradient/Hessian passes).
"""
function _ms_hamilton_filter(eta::AbstractMatrix, P::AbstractMatrix,
                             xi0::AbstractVector)
    n, M = size(eta)
    S = promote_type(eltype(eta), eltype(P), eltype(xi0))
    filtered = Matrix{S}(undef, n, M)
    predicted = Matrix{S}(undef, n, M)
    loglik = zero(S)
    Pt = permutedims(P)                      # column k of Pt = row k of P
    xi_pred = Vector{S}(xi0)
    for t in 1:n
        predicted[t, :] = xi_pred
        joint = xi_pred .* @view eta[t, :]
        margin = sum(joint)
        if _ms_primal_float(margin) > 0.0
            loglik += log(margin)
            f = joint ./ margin
        else
            # Guard against total density underflow without collapsing filtered probabilities to zero
            loglik += S(-700.0)
            f = copy(xi_pred)
        end
        filtered[t, :] = f
        xi_pred = Pt * f
    end
    return filtered, predicted, loglik
end

"""
    _ms_hamilton_filter_log(log_eta, P, xi0) -> (filtered, predicted, loglik)

Log-sum-exp stabilized Hamilton (1989) forward filter operating directly on state-conditional
log-densities `log_eta[t, m] = log f(y_t | s_t = m, ℱ_{t-1})`. Immune to floating-point
underflow on extreme outliers while preserving exact `ForwardDiff.Dual` derivatives.
"""
function _ms_hamilton_filter_log(log_eta::AbstractMatrix, P::AbstractMatrix,
                                 xi0::AbstractVector)
    n, M = size(log_eta)
    S = promote_type(eltype(log_eta), eltype(P), eltype(xi0))
    filtered = Matrix{S}(undef, n, M)
    predicted = Matrix{S}(undef, n, M)
    loglik = zero(S)
    Pt = permutedims(P)
    xi_pred = Vector{S}(xi0)
    scaled = Vector{S}(undef, M)
    for t in 1:n
        predicted[t, :] = xi_pred
        m_max = -Inf
        @inbounds for m in 1:M
            if _ms_primal_float(xi_pred[m]) > 0.0
                lm = _ms_primal_float(log_eta[t, m])
                lm > m_max && (m_max = lm)
            end
        end
        isfinite(m_max) || (m_max = 0.0)
        c_shift = S(m_max)
        denom = zero(S)
        @inbounds for m in 1:M
            val = xi_pred[m] * exp(log_eta[t, m] - c_shift)
            scaled[m] = val
            denom += val
        end
        if _ms_primal_float(denom) > 0.0
            loglik += c_shift + log(denom)
            f = scaled ./ denom
        else
            loglik += c_shift + S(-700.0)
            f = copy(xi_pred)
        end
        filtered[t, :] = f
        xi_pred = Pt * f
    end
    return filtered, predicted, loglik
end

"""
    _ms_kim_smoother(filtered, predicted, P) -> smoothed

Kim (1994) fixed-interval backward smoother. Given the Hamilton-filter output,
returns `Pr(sₜ=m | ℱ_T)` via
`ξ_{t|T} = ξ_{t|t} ⊙ P (ξ_{t+1|T} ⊘ ξ_{t+1|t})` (for row-stochastic `P`),
row-normalised for numerical safety. Run at the estimated parameters only (concrete float type).
"""
function _ms_kim_smoother(filtered::AbstractMatrix{T}, predicted::AbstractMatrix{T},
                          P::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, M = size(filtered)
    smoothed = similar(filtered)
    smoothed[n, :] = filtered[n, :]
    for t in (n - 1):-1:1
        for i in 1:M
            s = zero(T)
            for j in 1:M
                pj = max(predicted[t + 1, j], eps(T))
                s += P[i, j] * smoothed[t + 1, j] / pj
            end
            smoothed[t, i] = filtered[t, i] * s
        end
        tot = sum(@view smoothed[t, :])
        tot > 0 && (smoothed[t, :] ./= tot)
    end
    return smoothed
end

"""
    _ms_ergodic(P) -> Vector

Ergodic (stationary) distribution `π` of the transition matrix `P` (`π'P = π'`,
`Σπ = 1`), computed as the least-squares solution of the constrained linear
system `[P'−I; 1'] π = [0; 1]`, projected onto the simplex. Element-type-generic.
"""
function _ms_ergodic(P::AbstractMatrix)
    S = eltype(P)
    K = size(P, 1)
    A = vcat(permutedims(P) - Matrix{S}(I, K, K), ones(S, 1, K))
    b = vcat(zeros(S, K), one(S))
    xi = try
        (permutedims(A) * A) \ (permutedims(A) * b)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        fill(one(S) / K, K)
    end
    xi = max.(xi, zero(S))
    tot = sum(xi)
    return tot > 0 ? xi ./ tot : fill(one(S) / K, K)
end

# =============================================================================
# Transition-matrix parameterisation (row-wise softmax, last column = reference)
# =============================================================================

"""
    _logits_to_P(l, K) -> Matrix

Map `K·(K−1)` unconstrained logits to a `K × K` row-stochastic transition matrix.
Row `i` uses logits `l_{i,1..K-1}` with the last column as the reference:
`P[i,j] = exp(l_{ij}) / (1 + Σ exp(l))` for `j<K`, `P[i,K] = 1/(1 + Σ exp(l))`.
"""
function _logits_to_P(l::AbstractVector, K::Int)
    S = eltype(l)
    P = Matrix{S}(undef, K, K)
    for i in 1:K
        row = @view l[((i - 1) * (K - 1) + 1):(i * (K - 1))]
        # Max-shifted log-sum-exp softmax (including reference logit 0) prevents exp overflow (EMP-063).
        m = isempty(row) ? zero(S) : max(zero(S), maximum(row))
        ex = exp.(row .- m)
        e_ref = exp(-m)
        denom = e_ref + sum(ex)
        for j in 1:(K - 1)
            P[i, j] = ex[j] / denom
        end
        P[i, K] = e_ref / denom
    end
    return P
end

"""
    _P_to_logits(P, K) -> Vector

Inverse of [`_logits_to_P`](@ref): `l_{ij} = log(P[i,j] / P[i,K])`, with a small
floor on the reference column for stability.
"""
function _P_to_logits(P::AbstractMatrix{T}, K::Int) where {T}
    l = Vector{T}(undef, K * (K - 1))
    for i in 1:K
        ref = max(P[i, K], eps(T))
        for j in 1:(K - 1)
            l[(i - 1) * (K - 1) + j] = log(max(P[i, j], eps(T)) / ref)
        end
    end
    return l
end

# =============================================================================
# Expanded regime-path state space for the mean-switching AR (Hamilton 1989)
# =============================================================================

"""
    _expand_states(K, p) -> (states, allowed)

Enumerate the `M = Kᵖ⁺¹` regime paths `(sₜ, s_{t-1}, …, s_{t-p})`.

- `states::Matrix{Int}` is `M × (p+1)`; `states[a, d]` is the regime in the
  `d`-th path slot (slot 1 = current `sₜ`), with slot-1 varying fastest.
- `allowed::Matrix{Bool}` is `M × M`; `allowed[a,b]` is `true` when path `a` can
  transition to path `b` (the history shifts: `states[b, 2:end] == states[a, 1:end-1]`),
  in which case the expanded transition probability is `P[states[a,1], states[b,1]]`.
"""
function _expand_states(K::Int, p::Int)
    M = K^(p + 1)
    states = Matrix{Int}(undef, M, p + 1)
    for a in 0:(M - 1)
        for d in 1:(p + 1)
            states[a + 1, d] = (a ÷ K^(d - 1)) % K + 1
        end
    end
    allowed = falses(M, M)
    for a in 1:M, b in 1:M
        ok = true
        for d in 1:p
            if states[b, d + 1] != states[a, d]
                ok = false
                break
            end
        end
        allowed[a, b] = ok
    end
    return states, allowed
end

"""
    _expanded_P(P, states, allowed) -> Matrix

Lift the `K × K` regime transition matrix `P` to the `M × M` transition matrix of
the expanded regime-path chain: `Pexp[a,b] = P[states[a,1], states[b,1]]` when
`allowed[a,b]`, else `0`. Element-type-generic.
"""
function _expanded_P(P::AbstractMatrix, states::Matrix{Int}, allowed::BitMatrix)
    S = eltype(P)
    M = size(states, 1)
    Pexp = zeros(S, M, M)
    for a in 1:M, b in 1:M
        if allowed[a, b]
            Pexp[a, b] = P[states[a, 1], states[b, 1]]
        end
    end
    return Pexp
end

# =============================================================================
# Delta-method standard errors
# =============================================================================

"""
    _ms_delta_ses(nll, natmap, theta_hat) -> se

Delta-method standard errors of the natural parameters. `nll` is the negative
log-likelihood in the unconstrained parameter `θ`; `natmap` maps `θ` to the
vector of natural parameters. Returns `sqrt.(diag(J · H⁻¹ · Jᵀ))` where `H` is the
Hessian of `nll` at `θ̂` and `J = ∂natmap/∂θ`.
"""
function _ms_delta_ses(nll, natmap, theta_hat::Vector{T}) where {T}
    H = ForwardDiff.hessian(nll, theta_hat)
    cov_t = Matrix{T}(robust_inv(Hermitian(H); silent=true))
    J = ForwardDiff.jacobian(natmap, theta_hat)
    cov_nat = J * cov_t * permutedims(J)
    return sqrt.(max.(diag(cov_nat), zero(T)))
end

# =============================================================================
# estimate_ms — K-state switching regression (EM + ML polish)
# =============================================================================

"""
    estimate_ms(y, X; k_regimes=2, switching_variance=true, max_iter=1000,
                tol=nothing, xnames=nothing) -> MSModel
    estimate_ms(y; kwargs...) -> MSModel   # intercept-only design

Estimate a K-state Markov-switching regression
`yₜ = xₜ'β_{sₜ} + εₜ`, `εₜ ~ N(0, σ²_{sₜ})`, where every coefficient switches with
the latent regime `sₜ` (a `K`-state first-order Markov chain with transition
matrix `P`) and, when `switching_variance=true`, the variance switches too.

**Estimation.** EM (Baum–Welch): the E-step runs the scaled Hamilton (1989)
forward filter and the Kim (1994) smoother; the M-step re-fits each regime's
coefficients by weighted least squares (smoothed probabilities as weights),
updates the variances, and updates `P` from the Kim joint smoothed
probabilities. The EM optimum is polished by `Optim` (LBFGS on the exact
log-likelihood over the unconstrained parameterisation `[β; log σ²; transition
logits]`) and standard errors are the delta-method SEs from the ML Hessian.

**Labelling.** Regimes are ordered by increasing average fitted mean, so regime 1
is the lowest-mean state — deterministic across RNG seeds (defeats
label-switching).

# Arguments
- `y::AbstractVector`: dependent variable.
- `X::AbstractMatrix`: regressor matrix (`n × kx`); include a constant column for
  a switching intercept. The single-argument form uses `X = ones(n, 1)`.

# Keyword Arguments
- `k_regimes::Int=2`: number of regimes `K`.
- `switching_variance::Bool=true`: switch `σ²` across regimes.
- `max_iter::Int=1000`: EM iteration cap.
- `tol::Union{Nothing,Real}=nothing`: EM log-likelihood convergence tolerance (`nothing` uses `default_abstol(T)`).
- `xnames=nothing`: regressor labels.

Returns an [`MSModel`](@ref) with `model_type = :regression`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_ms(y::AbstractVector, X::AbstractMatrix; k_regimes::Int=2,
                     switching_variance::Bool=true, max_iter::Int=1000,
                     tol::Union{Nothing,Real}=nothing, xnames=nothing,
                     dates::Union{Nothing,AbstractVector}=nothing)
    _validate_data(y, "y")
    _validate_data(X, "X")
    k_regimes >= 2 || throw(ArgumentError("k_regimes must be ≥ 2; got $k_regimes."))
    max_iter >= 1 || throw(ArgumentError("max_iter must be ≥ 1; got $max_iter."))
    T = float(promote_type(eltype(y), eltype(X)))
    tol = tol === nothing ? default_abstol(T) : T(tol)
    yv = Vector{T}(y)
    Xm = Matrix{T}(X)
    n, kx = size(Xm)
    length(yv) == n || throw(DimensionMismatch(
        "length(y)=$(length(yv)) must equal size(X,1)=$n."))
    K = k_regimes
    nσ = switching_variance ? K : 1
    (n > K * kx + nσ + K * (K - 1)) || throw(ArgumentError(
        "sample too small for a $K-regime switching regression with $kx regressors."))

    # --- EM initialisation: quantile bins of y for regime assignment ---
    B = Matrix{T}(undef, kx, K)
    sig2 = Vector{T}(undef, K)
    order = sortperm(yv)
    binsz = cld(n, K)
    for k in 1:K
        idx = order[((k - 1) * binsz + 1):min(k * binsz, n)]
        Xk = Xm[idx, :]; yk = yv[idx]
        bk = Matrix{T}(robust_inv(Hermitian(Xk' * Xk); silent=true)) * (Xk' * yk)
        rk = yk .- Xk * bk
        B[:, k] = bk
        sig2[k] = max(var(rk), T(1e-4))
    end
    P = fill(T(0.2) / (K - 1), K, K)
    for i in 1:K
        P[i, i] = T(0.8)
    end

    # --- EM loop ---
    ll_old = T(-Inf)
    converged = false
    iters = 0
    filtered = predicted = smoothed = Matrix{T}(undef, n, K)
    for it in 1:max_iter
        iters = it
        log_eta = _ms_reg_log_eta(yv, Xm, B, sig2, K)
        filtered, predicted, ll = _ms_hamilton_filter_log(log_eta, P, _ms_ergodic(P))
        smoothed = _ms_kim_smoother(filtered, predicted, P)
        if isfinite(ll) && all(isfinite, B) && all(isfinite, sig2) &&
           abs(ll - ll_old) < tol * (abs(ll_old) + one(T))
            converged = true
            break
        end
        ll_old = ll
        # M-step: WLS coefficients + variances.
        pooled_num = zero(T); pooled_den = zero(T)
        for k in 1:K
            w = max.(smoothed[:, k], eps(T))
            W = Diagonal(w)
            XtWX = Hermitian(Xm' * W * Xm)
            bk = Matrix{T}(robust_inv(XtWX; silent=true)) * (Xm' * (w .* yv))
            B[:, k] = bk
            rk = yv .- Xm * bk
            wr2 = sum(w .* rk .^ 2)
            sig2[k] = max(wr2 / sum(w), T(_MS_SIGMA2_FLOOR))
            pooled_num += wr2; pooled_den += sum(w)
        end
        if !switching_variance
            sig2 .= max(pooled_num / pooled_den, T(_MS_SIGMA2_FLOOR))
        end
        P = _ms_update_P(smoothed, filtered, predicted, P, K)
    end

    # --- ML polish over unconstrained θ = [vec(B); log(σ² - floor)(nσ); logits] ---
    theta0 = vcat(vec(B), _ms_sig2_to_unconstrained.(switching_variance ? sig2 : sig2[1:1]),
                  _P_to_logits(P, K))
    nll = θ -> _ms_reg_nll(θ, yv, Xm, K, nσ, kx)
    theta_hat = theta0
    try
        res = _minimize_unconstrained(nll, theta0;
            method=:lbfgs, ad=:forward, f_reltol=1e-10, g_tol=1e-7, iterations=500)
        cand = res.minimizer
        if isfinite(nll(cand)) && nll(cand) <= nll(theta0)
            theta_hat = cand
            converged = converged || res.converged
        end
    catch err
        err isa InterruptException && rethrow()
    end

    # --- Unpack, filter/smooth at θ̂, order regimes by mean ---
    B = reshape(theta_hat[1:(kx * K)], kx, K)
    off = kx * K
    sig2 = switching_variance ? _ms_sig2_from_unconstrained.(theta_hat[(off + 1):(off + K)]) :
                                fill(_ms_sig2_from_unconstrained(theta_hat[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta_hat[(off + 1):end], K)

    means = T[mean(Xm * B[:, k]) for k in 1:K]
    perm = sortperm(means)
    B = B[:, perm]; sig2 = sig2[perm]; means = means[perm]
    P = P[perm, perm]

    log_eta = _ms_reg_log_eta(yv, Xm, B, sig2, K)
    filtered, predicted, loglik = _ms_hamilton_filter_log(log_eta, P, _ms_ergodic(P))
    smoothed = _ms_kim_smoother(filtered, predicted, P)

    # --- Delta-method SEs (compute in θ̂ order, then apply perm) ---
    natmap = θ -> _ms_reg_nat(θ, K, nσ, kx)
    se_nat = _ms_delta_ses(nll, natmap, Vector{T}(theta_hat))
    se_B = reshape(se_nat[1:(kx * K)], kx, K)[:, perm]
    se_sig2 = (switching_variance ? se_nat[(kx * K + 1):(kx * K + K)] :
               fill(se_nat[kx * K + 1], K))[perm]

    # --- Diagnostics ---
    fitmean = [dot(smoothed[t, :], [dot(Xm[t, :], B[:, k]) for k in 1:K]) for t in 1:n]
    resid = yv .- fitmean
    # Real-time analogue: the same weighted mean under the FILTERED probabilities (#510).
    fitmean_filt = [dot(filtered[t, :], [dot(Xm[t, :], B[:, k]) for k in 1:K]) for t in 1:n]
    ergodic = _ms_ergodic(P)
    durations = T[one(T) / max(one(T) - P[k, k], eps(T)) for k in 1:K]
    n_params = K * kx + nσ + K * (K - 1)
    aic = -2 * loglik + 2 * n_params
    bic = -2 * loglik + log(T(n)) * n_params
    xnms = xnames === nothing ? _ms_default_xnames(kx) : collect(String.(xnames))

    converged || _warn_nonconvergence("estimate_ms", iters, max_iter; metric=loglik)
    m_out = MSModel{T}(:regression, yv, Xm, K, 0, means, B, se_B, T[], T[],
        Vector{T}(sig2), Vector{T}(se_sig2), P, ergodic, durations,
        filtered, smoothed, resid, loglik, aic, bic, n, n_params,
        switching_variance, false, converged, iters, xnms, "y";
        fitted=Vector{T}(fitmean), fitted_filtered=Vector{T}(fitmean_filt))
    return dates === nothing ? m_out : _with_dates(m_out, _coerce_model_dates(dates))
end

estimate_ms(y::AbstractVector; kwargs...) =
    estimate_ms(y, ones(float(eltype(y)), length(y), 1); xnames=["const"], kwargs...)

function _ms_default_xnames(kx::Int)
    kx == 1 && return ["const"]
    return vcat("const", ["x$i" for i in 1:(kx - 1)])
end

# State-conditional Gaussian log-densities for the regression model (n × K).
function _ms_reg_log_eta(y::AbstractVector, X::AbstractMatrix, B::AbstractMatrix,
                         sig2::AbstractVector, K::Int)
    S = promote_type(eltype(B), eltype(sig2))
    n = length(y)
    log_eta = Matrix{S}(undef, n, K)
    c = log(S(2π))
    for k in 1:K
        r = y .- X * @view B[:, k]
        s2 = sig2[k]
        @. log_eta[:, k] = -S(0.5) * (c + log(s2) + r^2 / s2)
    end
    return log_eta
end

# State-conditional Gaussian densities for the regression model (n × K).
_ms_reg_eta(y::AbstractVector, X::AbstractMatrix, B::AbstractMatrix,
            sig2::AbstractVector, K::Int) = exp.(_ms_reg_log_eta(y, X, B, sig2, K))

# Negative log-likelihood for the switching regression (ForwardDiff-friendly, LSE-stabilized).
function _ms_reg_nll(theta::AbstractVector, y, X, K::Int, nσ::Int, kx::Int)
    B = reshape(theta[1:(kx * K)], kx, K)
    off = kx * K
    sig2 = nσ == K ? _ms_sig2_from_unconstrained.(theta[(off + 1):(off + K)]) :
                     fill(_ms_sig2_from_unconstrained(theta[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta[(off + 1):end], K)
    log_eta = _ms_reg_log_eta(y, X, B, sig2, K)
    _, _, ll = _ms_hamilton_filter_log(log_eta, P, _ms_ergodic(P))
    return -ll
end

# Natural-parameter map for the regression model: [vec(B); σ²(K); vec(P)].
function _ms_reg_nat(theta::AbstractVector, K::Int, nσ::Int, kx::Int)
    B = theta[1:(kx * K)]
    off = kx * K
    sig2 = nσ == K ? _ms_sig2_from_unconstrained.(theta[(off + 1):(off + K)]) :
                     fill(_ms_sig2_from_unconstrained(theta[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta[(off + 1):end], K)
    return vcat(B, sig2, vec(P))
end

# Kim (1994) transition-matrix EM update from joint smoothed probabilities.
function _ms_update_P(smoothed::AbstractMatrix{T}, filtered::AbstractMatrix{T},
                      predicted::AbstractMatrix{T}, P::AbstractMatrix{T},
                      K::Int) where {T}
    n = size(smoothed, 1)
    Pn = zeros(T, K, K)
    for t in 2:n, i in 1:K, j in 1:K
        pj = max(predicted[t, j], eps(T))
        Pn[i, j] += smoothed[t, j] * P[i, j] * filtered[t - 1, i] / pj
    end
    for i in 1:K
        rs = sum(@view Pn[i, :])
        rs > 0 ? (Pn[i, :] ./= rs) : (Pn[i, :] .= one(T) / K)
    end
    return Pn
end

# =============================================================================
# estimate_ms_ar — Hamilton (1989) mean-switching autoregression
# =============================================================================

"""
    estimate_ms_ar(y, p; k_regimes=2, switching_variance=true, max_iter=1000,
                   tol=nothing, yname="y") -> MSModel

Estimate the Hamilton (1989) mean-switching Markov-switching autoregression

```math
(y_t - μ_{s_t}) = \\sum_{j=1}^{p} φ_j (y_{t-j} - μ_{s_{t-j}}) + ε_t,
\\qquad ε_t \\sim N(0, σ²_{s_t}),
```

where only the level `μ` switches with the latent `K`-state Markov chain `sₜ`; the
autoregressive coefficients `φ` are common across regimes, and the variance
switches when `switching_variance=true`.

**Estimation.** Because the conditional density depends on the regime *path*
`(sₜ, s_{t-1}, …, s_{t-p})`, the model is filtered on the `Kᵖ⁺¹` expanded state
space (Hamilton 1989). Parameters `[μ; φ; log σ²; transition logits]` are
estimated by maximum likelihood (`Optim` LBFGS with a `ForwardDiff` gradient),
initialised from a linear AR(`p`) fit and quantile-spread means. Standard errors
are the delta-method SEs from the ML Hessian. Filtered/smoothed *regime*
probabilities are the marginals of the expanded-state probabilities over `sₜ`.

**Labelling.** Regimes are ordered by increasing `μ`, so regime 1 is the
low-growth (recession) state and regime `K` the high-growth (expansion) state.

# Arguments
- `y::AbstractVector`: the series.
- `p::Int`: autoregressive order.

# Keyword Arguments
- `k_regimes::Int=2`: number of regimes `K`.
- `switching_variance::Bool=true`: switch `σ²` across regimes (set `false` for the homoskedastic Hamilton 1989 form).
- `max_iter::Int=1000`: optimiser iteration cap.
- `tol::Union{Nothing,Real}=nothing`: optimiser convergence tolerance (`nothing` uses `default_abstol(T)`).
- `yname::String="y"`: dependent-variable label.

Returns an [`MSModel`](@ref) with `model_type = :ms_ar`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
ts = load_example(:gnp_hamilton)
m  = estimate_ms_ar(vec(ts.data), 4)     # μ̂ ≈ (-0.36, 1.16), p₁₁≈0.75, p₂₂≈0.90
report(m)
```
"""
function estimate_ms_ar(y::AbstractVector, p::Int; k_regimes::Int=2,
                        switching_variance::Bool=true, max_iter::Int=1000,
                        tol::Union{Nothing,Real}=nothing, yname::String="y",
                        dates::Union{Nothing,AbstractVector}=nothing)
    _validate_data(y, "y")
    p >= 1 || throw(ArgumentError("AR order p must be ≥ 1; got $p."))
    k_regimes >= 2 || throw(ArgumentError("k_regimes must be ≥ 2; got $k_regimes."))
    max_iter >= 1 || throw(ArgumentError("max_iter must be ≥ 1; got $max_iter."))
    T = float(eltype(y))
    tol_T = tol === nothing ? T(1e-7) : T(tol)
    yv = Vector{T}(y)
    n_full = length(yv)
    K = k_regimes
    nσ = switching_variance ? K : 1
    n = n_full - p                                   # effective sample
    n > K + p + nσ + K * (K - 1) + 1 || throw(ArgumentError(
        "series too short for a $K-regime MS-AR($p)."))

    states, allowed = _expand_states(K, p)
    allowed_bm = BitMatrix(allowed)

    # --- Initialisation: linear AR(p) + quantile-spread regime means ---
    Xlin = Matrix{T}(undef, n, p + 1)
    Xlin[:, 1] .= one(T)
    ylin = yv[(p + 1):n_full]
    for j in 1:p
        Xlin[:, j + 1] = yv[(p + 1 - j):(n_full - j)]
    end
    blin = Matrix{T}(robust_inv(Hermitian(Xlin' * Xlin); silent=true)) * (Xlin' * ylin)
    phi0 = blin[2:end]
    rlin = ylin .- Xlin * blin
    s2_0 = max(var(rlin), T(1e-3))
    qs = T.(quantile(yv, range(0.1, 0.9, length=K)))
    mu0 = collect(qs)
    P0 = fill(T(0.15) / (K - 1), K, K)
    for i in 1:K
        P0[i, i] = T(0.85)
    end
    theta0 = vcat(mu0, phi0, _ms_sig2_to_unconstrained.(switching_variance ? fill(s2_0, K) : [s2_0]),
                  _P_to_logits(P0, K))

    nll = θ -> _ms_ar_nll(θ, yv, p, K, nσ, states, allowed_bm)
    theta_hat = theta0
    converged = false
    iters = 0
    try
        res = _minimize_unconstrained(nll, theta0;
            method=:lbfgs, ad=:forward, f_reltol=1e-11, g_tol=tol_T, iterations=max_iter)
        cand = res.minimizer
        iters = res.iterations
        if isfinite(nll(cand)) && nll(cand) <= nll(theta0)
            theta_hat = cand
            converged = res.converged
        end
    catch err
        err isa InterruptException && rethrow()
    end

    # --- Unpack ---
    mu = theta_hat[1:K]
    phi = theta_hat[(K + 1):(K + p)]
    off = K + p
    sig2 = switching_variance ? _ms_sig2_from_unconstrained.(theta_hat[(off + 1):(off + K)]) :
                                fill(_ms_sig2_from_unconstrained(theta_hat[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta_hat[(off + 1):end], K)

    # --- Order regimes by increasing μ ---
    perm = sortperm(mu)
    mu = mu[perm]; sig2 = sig2[perm]; P = P[perm, perm]

    # --- Filter/smooth at θ̂ (expanded state), marginalise to regimes ---
    log_eta = _ms_ar_log_eta(yv, mu, phi, sig2, p, K, states)
    Pexp = _expanded_P(P, states, allowed_bm)
    xi0 = _ms_ergodic(Pexp)
    filtered_e, predicted_e, loglik = _ms_hamilton_filter_log(log_eta, Pexp, xi0)
    smoothed_e = _ms_kim_smoother(filtered_e, predicted_e, Pexp)
    filtered = _ms_marginalise(filtered_e, states, K)
    smoothed = _ms_marginalise(smoothed_e, states, K)

    # --- Delta-method SEs (θ̂ order, then permute the switching pieces) ---
    natmap = θ -> _ms_ar_nat(θ, K, p, nσ)
    se_nat = _ms_delta_ses(nll, natmap, Vector{T}(theta_hat))
    se_mu = se_nat[1:K][perm]
    se_phi = se_nat[(K + 1):(K + p)]
    se_sig2 = (switching_variance ? se_nat[(K + p + 1):(K + p + K)] :
               fill(se_nat[K + p + 1], K))[perm]

    # --- Diagnostics ---
    # Smoothed conditional mean at each t (over expanded paths).
    fitmean = Vector{T}(undef, n)
    fitmean_filt = Vector{T}(undef, n)     # #510: filtered-probability weighting
    for tau in 1:n
        t = p + tau
        m_t = zero(T)
        m_f = zero(T)
        for a in 1:size(states, 1)
            i0 = states[a, 1]
            mval = mu[i0]                     # NB: perm applied to mu already
            # reconstruct using ORIGINAL-order state means requires care; use
            # the ordered μ consistently since we re-filtered with ordered P/μ.
            for j in 1:p
                mval += phi[j] * (yv[t - j] - mu[states[a, j + 1]])
            end
            m_t += smoothed_e[tau, a] * mval
            m_f += filtered_e[tau, a] * mval
        end
        fitmean[tau] = m_t
        fitmean_filt[tau] = m_f
    end
    # smoothed_e was computed with ORDERED μ/P, and `states` index regimes in the
    # ordered labelling — consistent, so fitmean is correct.
    resid = yv[(p + 1):n_full] .- fitmean
    ergodic = _ms_ergodic(P)
    durations = T[one(T) / max(one(T) - P[k, k], eps(T)) for k in 1:K]
    n_params = K + p + nσ + K * (K - 1)
    aic = -2 * loglik + 2 * n_params
    bic = -2 * loglik + log(T(n)) * n_params

    X_eff = Xlin                              # [1, y_{t-1}, …, y_{t-p}]
    xnms = vcat("const", ["y[t-$i]" for i in 1:p])
    coefs = reshape(Vector{T}(mu), 1, K)
    se_coefs = reshape(Vector{T}(se_mu), 1, K)

    fitted = Vector{T}(fitmean)
    fitted_filtered = Vector{T}(fitmean_filt)
    converged || _warn_nonconvergence("estimate_ms_ar", iters, max_iter; metric=loglik)
    m_out = MSModel{T}(:ms_ar, yv[(p + 1):n_full], X_eff, K, p, Vector{T}(mu),
        coefs, se_coefs, Vector{T}(phi), Vector{T}(se_phi),
        Vector{T}(sig2), Vector{T}(se_sig2), P, ergodic, durations,
        filtered, smoothed, resid, loglik, aic, bic, n, n_params,
        switching_variance, false, converged, iters, xnms, yname;
        fitted=fitted, fitted_filtered=fitted_filtered)
    return dates === nothing ? m_out : _with_dates(m_out, _coerce_model_dates(dates))
end

# Marginalise expanded-state probabilities (n × M) to regime marginals (n × K).
function _ms_marginalise(prob_e::AbstractMatrix{T}, states::Matrix{Int}, K::Int) where {T}
    n, M = size(prob_e)
    out = zeros(T, n, K)
    for t in 1:n, a in 1:M
        out[t, states[a, 1]] += prob_e[t, a]
    end
    return out
end

# Expanded-state Gaussian log-densities for the mean-switching AR (n_eff × M).
function _ms_ar_log_eta(y::AbstractVector, mu::AbstractVector, phi::AbstractVector,
                        sig2::AbstractVector, p::Int, K::Int, states::Matrix{Int})
    S = promote_type(eltype(mu), eltype(phi), eltype(sig2))
    n_full = length(y)
    n = n_full - p
    M = size(states, 1)
    log_eta = Matrix{S}(undef, n, M)
    c = log(S(2π))
    for tau in 1:n
        t = p + tau
        for a in 1:M
            i0 = states[a, 1]
            dev = y[t] - mu[i0]
            for j in 1:p
                dev -= phi[j] * (y[t - j] - mu[states[a, j + 1]])
            end
            s2 = sig2[i0]
            log_eta[tau, a] = -S(0.5) * (c + log(s2) + dev^2 / s2)
        end
    end
    return log_eta
end

_ms_ar_eta(y::AbstractVector, mu::AbstractVector, phi::AbstractVector,
           sig2::AbstractVector, p::Int, K::Int, states::Matrix{Int}) =
    exp.(_ms_ar_log_eta(y, mu, phi, sig2, p, K, states))

# Negative log-likelihood for the mean-switching AR (ForwardDiff-friendly, LSE-stabilized).
function _ms_ar_nll(theta::AbstractVector, y, p::Int, K::Int, nσ::Int,
                    states::Matrix{Int}, allowed::BitMatrix)
    mu = theta[1:K]
    phi = theta[(K + 1):(K + p)]
    off = K + p
    sig2 = nσ == K ? _ms_sig2_from_unconstrained.(theta[(off + 1):(off + K)]) :
                     fill(_ms_sig2_from_unconstrained(theta[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta[(off + 1):end], K)
    log_eta = _ms_ar_log_eta(y, mu, phi, sig2, p, K, states)
    Pexp = _expanded_P(P, states, allowed)
    xi0 = _ms_ergodic(Pexp)
    _, _, ll = _ms_hamilton_filter_log(log_eta, Pexp, xi0)
    return -ll
end

# Natural-parameter map for the mean-switching AR: [μ(K); φ(p); σ²(K); vec(P)].
function _ms_ar_nat(theta::AbstractVector, K::Int, p::Int, nσ::Int)
    mu = theta[1:K]
    phi = theta[(K + 1):(K + p)]
    off = K + p
    sig2 = nσ == K ? _ms_sig2_from_unconstrained.(theta[(off + 1):(off + K)]) :
                     fill(_ms_sig2_from_unconstrained(theta[off + 1]), K)
    off += nσ
    P = _logits_to_P(theta[(off + 1):end], K)
    return vcat(mu, phi, sig2, vec(P))
end

# =============================================================================
# Forecasting (#510)
# =============================================================================

"""
    _ms_predicted_regimes(m, h) -> Matrix{T}

`h × K` matrix of predicted regime probabilities `ξ_{t+s|t} = (P')^s ξ_{t|t}`, `s = 1…h`,
started from the last filtered probability vector.
"""
function _ms_predicted_regimes(m::MSModel{T}, h::Int) where {T<:AbstractFloat}
    K = m.k_regimes
    xi = Vector{T}(m.filtered_prob[end, :])
    Pt = transpose(m.P)
    out = Matrix{T}(undef, h, K)
    @inbounds for s in 1:h
        xi = Pt * xi
        xi ./= sum(xi)                       # guard against drift from repeated products
        out[s, :] = xi
    end
    out
end

"""
    forecast(m::MSModel, h; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng()) -> MSForecast
    forecast(m::MSModel, X_new; n_sim=1000, conf_level=DEFAULT_CI_MACRO, seed=nothing, rng=Random.default_rng()) -> MSForecast

Multi-step forecast of a Markov-switching model (Hamilton 1994, ch. 22; Krolzig 1997).

Regime probabilities are propagated through the transition matrix,
`ξ_{t+h|t} = (P')^h ξ_{t|t}`, and the regime-specific conditional means are mixed with those
weights. Which signature applies depends on the model:

- **`model_type = :ms_ar`** — call `forecast(m, h)`. The Hamilton form is written in
  deviations from regime-dependent means, and `z_t = y_t − μ_{s_t}` follows a *regime-free*
  AR(p), so the exact `h`-step mean is

  ```math
  E[y_{t+h} \\mid \\mathcal F_t] = \\sum_{j=1}^{p}\\varphi_j\\, E[z_{t+h-j}\\mid\\mathcal F_t]
                                   + \\sum_k \\xi_{t+h\\mid t,k}\\,\\mu_k,
  ```

  with `E[z_s | ℱ_t] = y_s − Σ_k Pr(s_s = k | ℱ_t) μ_k` for the observed tail. No expansion
  of the `K^{p+1}` state space is needed for the mean, and no simulation error enters it.

- **`model_type = :regression`** — call `forecast(m, X_new)` with an `h × k` matrix of future
  regressors, since `y_t = x_t'β_{s_t} + ε_t` cannot be projected without them. The mean is
  `Σ_k ξ_{t+h|t,k}·x_{t+h}'β_k`.

The `forecast` field is that exact analytic mean. Because the predictive density is a
Gaussian **mixture** over regime paths, the `conf_level` bands and `se` are obtained by
simulating `n_sim` regime paths (drawn jointly with the terminal latent regime history
`(s_T, …, s_{T-p+1})`) with their own `N(0, σ²_{s})` innovations; `regime_prob` returns
the propagated regime probabilities.

# Examples
```julia
m = estimate_ms_ar(y; k_regimes=2, p=1)
f = forecast(m, 8)
f.forecast          # exact mean path
f.regime_prob       # 8 x 2 predicted regime probabilities
```

# References
- Hamilton, J. D. (1994). *Time Series Analysis*, ch. 22. Princeton University Press.
- Krolzig, H.-M. (1997). *Markov-Switching Vector Autoregressions*. Springer.
"""
function forecast(m::MSModel{T}, h::Int; n_sim::Int=1000,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  seed::Union{Integer,Nothing}=nothing,
                  rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    m.model_type === :ms_ar || throw(ArgumentError(
        "forecast(m, h) is defined for :ms_ar models. A switching REGRESSION needs future " *
        "regressors — call forecast(m, X_new) with an h x k matrix instead."))
    h >= 1 || throw(ArgumentError("horizon h must be >= 1."))
    lv = _validate_conf_level(conf_level)

    K = m.k_regimes; p = m.p
    mu = m.mu; phi = m.ar; sig = sqrt.(m.sigma2)
    xi_h = _ms_predicted_regimes(m, h)

    # Observed tail of z_s = y_s - mu_{s_s}, replacing the unobserved regime by its
    # smoothed expectation given the full sample (which is F_t at the end of the sample).
    n = length(m.y)
    z_hist = Vector{T}(undef, p)
    @inbounds for j in 1:p
        idx = n - p + j
        z_hist[j] = m.y[idx] - dot(view(m.smoothed_prob, idx, :), mu)
    end

    # Exact mean recursion on z, then add back the mixed regime mean.
    zbuf = copy(z_hist)                      # zbuf[end] is the most recent
    fmean = Vector{T}(undef, h)
    @inbounds for s in 1:h
        znext = zero(T)
        for j in 1:p
            znext += phi[j] * zbuf[end - j + 1]
        end
        push!(zbuf, znext)
        fmean[s] = znext + dot(view(xi_h, s, :), mu)
    end

    # Bands: draw terminal expanded regime path (s_T, …, s_{T-p+1}) jointly from the exact
    # filtered distribution so z_{T-p+1:T} = y_{T-p+1:T} - μ_{s_{T-p+1:T}} is properly coupled
    # to the drawn terminal state s_T (preserving Cov(z_T, μ_{s_{T+1}}) and Var(z_T | F_T)).
    paths = Matrix{T}(undef, n_sim, h)
    has_full_y = size(m.X, 2) >= p + 1 && size(m.X, 1) >= 1
    y_full = has_full_y ? vcat(Vector{T}(m.X[1, (p + 1):-1:2]), m.y) : copy(m.y)
    states_exp, allowed_exp = _expand_states(K, p)
    xi_exp_T = if has_full_y && length(y_full) == n + p
        log_eta_f = _ms_ar_log_eta(y_full, mu, phi, m.sigma2, p, K, states_exp)
        Pexp = _expanded_P(m.P, states_exp, BitMatrix(allowed_exp))
        filt_e, _, _ = _ms_hamilton_filter_log(log_eta_f, Pexp, _ms_ergodic(Pexp))
        Vector{T}(filt_e[end, :])
    else
        nothing
    end
    xi0 = Vector{T}(m.filtered_prob[end, :])
    path_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do r
        local_rng = Random.Xoshiro(path_seeds[r])
        zb = Vector{T}(undef, p)
        if xi_exp_T !== nothing
            a_draw = _ms_draw_categorical(local_rng, xi_exp_T)
            state = states_exp[a_draw, 1]
            @inbounds for j in 1:p
                # j = 1..p corresponds to time T - p + j, i.e. lag (p - j) from T -> slot (p - j + 1)
                zb[j] = m.y[n - p + j] - mu[states_exp[a_draw, p - j + 1]]
            end
        else
            state = _ms_draw_categorical(local_rng, xi0)
            copyto!(zb, z_hist)
            zb[end] = m.y[end] - mu[state]
        end
        @inbounds for s in 1:h
            state = _ms_draw_categorical(local_rng, view(m.P, state, :))
            znext = zero(T)
            for j in 1:p
                znext += phi[j] * zb[end - j + 1]
            end
            znext += sig[state] * randn(local_rng, T)
            push!(zb, znext)
            paths[r, s] = znext + mu[state]
        end
    end

    fc = _ms_bands(fmean, paths, xi_h, h, lv, n_sim; dates=m.dates)
    return _with_manifest(fc, capture_manifest(; seed=seed, rng=rng, data=m,
        settings=Dict{String,Any}("n_sim" => n_sim, "conf_level" => Float64(lv),
                                  "h" => h)))
end

function forecast(m::MSModel{T}, X_new::AbstractMatrix; n_sim::Int=1000,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  seed::Union{Integer,Nothing}=nothing,
                  rng::Random.AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    m.model_type === :regression || throw(ArgumentError(
        "forecast(m, X_new) is defined for switching REGRESSIONS. An :ms_ar model " *
        "projects itself — call forecast(m, h)."))
    _validate_data(X_new, "X_new")
    Xf = Matrix{T}(X_new)
    size(Xf, 2) == size(m.coefs, 1) || throw(ArgumentError(
        "X_new must have $(size(m.coefs, 1)) columns (got $(size(Xf, 2)))."))
    h = size(Xf, 1)
    h >= 1 || throw(ArgumentError("X_new must have at least one row."))
    lv = _validate_conf_level(conf_level)

    K = m.k_regimes
    B = m.coefs; sig = sqrt.(m.sigma2)
    xi_h = _ms_predicted_regimes(m, h)

    # Exact mean: mix the regime-specific means with the propagated probabilities.
    fmean = Vector{T}(undef, h)
    @inbounds for s in 1:h
        acc = zero(T)
        for k in 1:K
            acc += xi_h[s, k] * dot(view(Xf, s, :), view(B, :, k))
        end
        fmean[s] = acc
    end

    paths = Matrix{T}(undef, n_sim, h)
    xi0 = Vector{T}(m.filtered_prob[end, :])
    path_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do r
        local_rng = Random.Xoshiro(path_seeds[r])
        state = _ms_draw_categorical(local_rng, xi0)
        @inbounds for s in 1:h
            state = _ms_draw_categorical(local_rng, view(m.P, state, :))
            paths[r, s] = dot(view(Xf, s, :), view(B, :, state)) + sig[state] * randn(local_rng, T)
        end
    end

    fc = _ms_bands(fmean, paths, xi_h, h, lv, n_sim; dates=m.dates)
    return _with_manifest(fc, capture_manifest(; seed=seed, rng=rng, data=(m, Xf),
        settings=Dict{String,Any}("n_sim" => n_sim, "conf_level" => Float64(lv),
                                  "mode" => "regression")))
end

# Draw a categorical index from a probability vector.
@inline function _ms_draw_categorical(rng::Random.AbstractRNG, w::AbstractVector{T}) where {T}
    u = rand(rng, T) * sum(w)
    acc = zero(T)
    @inbounds for k in eachindex(w)
        acc += w[k]
        u <= acc && return k
    end
    return lastindex(w)
end

# Assemble an MSForecast from the analytic mean and the simulated mixture paths.
function _ms_bands(fmean::Vector{T}, paths::Matrix{T}, xi_h::Matrix{T},
                   h::Int, level::Real, reps::Int;
                   dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    alpha = (1 - level) / 2
    fse = vec(std(paths; dims=1))
    lo = T[Statistics.quantile(view(paths, :, s), alpha) for s in 1:h]
    hi = T[Statistics.quantile(view(paths, :, s), 1 - alpha) for s in 1:h]
    MSForecast{T}(fmean, lo, hi, fse, xi_h, h, T(level), reps; dates=dates)
end

"""
    _ms_vcov(m::MSModel{T}) -> Matrix{T}

Full inverse-Hessian MLE covariance matrix for `coef(m)` (`[μ; φ]` for `:ms_ar`,
`vec(coefs)` for `:regression`), preserving all cross-parameter and cross-regime
covariances.
"""
function _ms_vcov(m::MSModel{T}) where {T<:AbstractFloat}
    K = m.k_regimes
    nσ = m.switching_var ? K : 1
    sig_u = _ms_sig2_to_unconstrained.(m.switching_var ? m.sigma2 : m.sigma2[1:1])
    logits = _P_to_logits(m.P, K)
    if m.model_type === :ms_ar
        p = m.p
        n_coef = K + p
        y_full = (size(m.X, 2) >= p + 1 && size(m.X, 1) >= 1) ?
                 vcat(Vector{T}(m.X[1, (p + 1):-1:2]), m.y) : copy(m.y)
        states, allowed = _expand_states(K, p)
        allowed_bm = BitMatrix(allowed)
        theta_hat = vcat(m.mu, m.ar, sig_u, logits)
        nll = θ -> _ms_ar_nll(θ, y_full, p, K, nσ, states, allowed_bm)
    else
        kx = size(m.coefs, 1)
        n_coef = kx * K
        theta_hat = vcat(vec(m.coefs), sig_u, logits)
        nll = θ -> _ms_reg_nll(θ, m.y, m.X, K, nσ, kx)
    end
    H = ForwardDiff.hessian(nll, theta_hat)
    if !all(isfinite, H)
        return fill(T(NaN), n_coef, n_coef)
    end
    cov_t = Matrix{T}(robust_inv(Hermitian(H); silent=true))
    V = Matrix{T}(@view cov_t[1:n_coef, 1:n_coef])
    V_sym = Matrix{T}(Symmetric(T(0.5) .* (V .+ V')))
    # Guard against indefinite / non-PD Hessian at boundary or unidentified saddle points:
    # never return negative variances or an indefinite covariance block.
    if !all(isfinite, V_sym)
        return fill(T(NaN), n_coef, n_coef)
    end
    dV = diag(V_sym)
    tol_neg = sqrt(eps(T)) * max(one(T), maximum(abs, dV))
    if any(d -> d < -tol_neg, dV) || minimum(eigvals(Symmetric(V_sym))) < -tol_neg
        return fill(T(NaN), n_coef, n_coef)
    end
    for i in 1:n_coef
        if V_sym[i, i] < zero(T)
            V_sym[i, i] = zero(T)
        end
    end
    return V_sym
end
