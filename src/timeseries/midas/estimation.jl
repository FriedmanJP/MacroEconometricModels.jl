# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
MIDAS estimation: frequency alignment (`_align_hf`) and the NLS/OLS estimator
`estimate_midas`.
"""


# =============================================================================
# Frequency alignment
# =============================================================================

"""
    _align_hf(y_lf, X_hf; m, K) -> (Xlags, retained)

Build, for each low-frequency period `t`, the stacked high-frequency regressor
block `[x_{t,m}, x_{t,m−1}, …, x_{t,m−K+1}]` (most-recent-first). The last
low-frequency observation is anchored to the last high-frequency observation, so
any leading ragged edge (incomplete early blocks) is dropped automatically.

Returns the `n×K` lag matrix `Xlags` and the vector of retained low-frequency
indices `retained` (`1 ≤ t ≤ length(y_lf)`).
"""
function _align_hf(y_lf::AbstractVector{T}, X_hf::AbstractVector{T};
                   m::Int, K::Int) where {T<:AbstractFloat}
    m >= 1 || throw(ArgumentError("m must be ≥ 1 (got m=$m)"))
    K >= 1 || throw(ArgumentError("K must be ≥ 1 (got K=$K)"))
    T_lf = length(y_lf)
    len_hf = length(X_hf)
    retained = Int[]
    rows = Vector{Vector{T}}()
    for t in 1:T_lf
        hi = len_hf - (T_lf - t) * m          # HF index of most-recent obs in LF period t
        lo = hi - K + 1
        (lo >= 1 && hi <= len_hf) || continue
        push!(retained, t)
        push!(rows, collect(X_hf[hi:-1:lo]))  # most-recent-first
    end
    isempty(retained) && throw(ArgumentError(
        "no complete high-frequency blocks: need ≥ $K HF obs before a low-frequency period"))
    Xlags = Matrix{T}(undef, length(retained), K)
    @inbounds for i in eachindex(rows)
        Xlags[i, :] = rows[i]
    end
    return Xlags, retained
end

# =============================================================================
# AR-lag block
# =============================================================================

"""
    _ar_block(y_lf, retained, p_ar; h=1) -> (Wlin, keep, y_used)

Assemble the linear block `[1, y_{t-1}, …, y_{t-p_ar}]` for the retained
low-frequency periods that also have `p_ar` available own-lags. Returns the
`n×(1+p_ar)` matrix, the sub-index into `retained` that was kept, and the
aligned target vector.

When `h > 1`, implements the direct multi-step regression of `y_{t+h-1}` on
information dated `t` (#574): the HF lag block at period `t` predicts the
low-frequency outcome `h−1` periods ahead. `h=1` is the nowcast of `y_t`.
"""
function _ar_block(y_lf::AbstractVector{T}, retained::Vector{Int}, p_ar::Int;
                   h::Int=1) where {T<:AbstractFloat}
    h >= 1 || throw(ArgumentError("h must be ≥ 1 (got h=$h)"))
    T_lf = length(y_lf)
    keep = Int[]
    for (i, t) in enumerate(retained)
        # Need AR lags of y at t and the direct-h target y_{t+h-1} in sample.
        t - p_ar >= 1 && (t + h - 1) <= T_lf && push!(keep, i)
    end
    isempty(keep) && throw(ArgumentError(
        "no periods with $p_ar autoregressive lags and direct horizon h=$h available"))
    n = length(keep)
    Wlin = Matrix{T}(undef, n, 1 + p_ar)
    y_used = Vector{T}(undef, n)
    @inbounds for (r, i) in enumerate(keep)
        t = retained[i]
        Wlin[r, 1] = one(T)
        for j in 1:p_ar
            Wlin[r, 1 + j] = y_lf[t - j]
        end
        y_used[r] = y_lf[t + h - 1]
    end
    return Wlin, keep, y_used
end

# =============================================================================
# Profiled SSR objective (concentrated linear params)
# =============================================================================

# Map between unconstrained optimizer coordinates `u` and natural MIDAS weight
# parameters `theta`:
#   - :beta2  -> u = [log(θ₁), log(θ₂)] enforcing θ₁, θ₂ > 0 smoothly
#   - :beta3  -> u = [log(θ₁), log(θ₂), θ₃] enforcing θ₁, θ₂ > 0 smoothly
#   - :almon  -> u = θ[2:end] with θ₁ ≡ 1 fixed to remove the radial scale redundancy
#   - :expalmon -> identity
function _midas_to_opt(theta::AbstractVector{T}, kind::Symbol) where {T<:AbstractFloat}
    if kind === :beta2
        return T[log(max(theta[1], T(1e-6))), log(max(theta[2], T(1e-6)))]
    elseif kind === :beta3
        return T[log(max(theta[1], T(1e-6))), log(max(theta[2], T(1e-6))), theta[3]]
    elseif kind === :almon
        return length(theta) > 1 ? collect(T, @view(theta[2:end])) : T[]
    else
        return collect(T, theta)
    end
end

function _midas_from_opt(u::AbstractVector{T}, kind::Symbol) where {T<:AbstractFloat}
    if kind === :beta2
        return T[exp(clamp(u[1], T(-12), T(6))), exp(clamp(u[2], T(-12), T(6)))]
    elseif kind === :beta3
        return T[exp(clamp(u[1], T(-12), T(6))), exp(clamp(u[2], T(-12), T(6))), u[3]]
    elseif kind === :almon
        return vcat(one(T), collect(T, u))
    else
        return collect(T, u)
    end
end

# Given θ, build s = Xlags·w(θ), design M = [Wlin  s], solve β̂ = M \ y by OLS.
# Returns (ssr, beta, resid, s, w, M).
function _midas_profile(theta::AbstractVector{T}, Xlags::Matrix{T}, Wlin::Matrix{T},
                        y::Vector{T}, K::Int, kind::Symbol) where {T<:AbstractFloat}
    w = _midas_weights(theta, K, kind)
    if !all(isfinite, w)
        n = length(y)
        p_lin = size(Wlin, 2) + 1
        return T(Inf), fill(T(NaN), p_lin), fill(T(NaN), n), fill(T(NaN), n), w, Matrix{T}(undef, n, p_lin)
    end
    s = Xlags * w
    # design: intercept & AR lags in Wlin (col 1 = const), s inserted as β₁ column.
    # Ordering: [const, s, AR…] to match varnames [β₀, β₁, ρ…].
    M = hcat(Wlin[:, 1], s, Wlin[:, 2:end])
    beta = M \ y
    resid = y - M * beta
    ssr = dot(resid, resid)
    return ssr, beta, resid, s, w, M
end

# =============================================================================
# Estimator
# =============================================================================

"""
    estimate_midas(y_lf, X_hf; m, K, weights=:expalmon, p_ar=0, poly_degree=2,
                   h=1, max_iter=500, dates=nothing) -> MIDASModel{T}

Estimate a (restricted) MIDAS / ADL-MIDAS regression of the low-frequency target
`y_lf` on `K` high-frequency lags of the single indicator `X_hf`, aggregated
through the weight function `weights`.

# Arguments
- `y_lf::AbstractVector` — low-frequency target.
- `X_hf::AbstractVector` — high-frequency indicator (chronological; the last obs
  aligns to the last target period). Multi-indicator MIDAS is future work.

# Keyword Arguments
- `m::Int` — high/low frequency ratio (3 = monthly→quarterly, ≈66 = daily→quarterly).
- `K::Int` — number of high-frequency lags.
- `weights::Symbol=:expalmon` — `:expalmon` (default), `:beta2`, `:beta3`, `:almon`, `:umidas`.
- `p_ar::Int=0` — autoregressive lags of the target (ADL-MIDAS).
- `poly_degree::Int=2` — polynomial degree for `:almon`.
- `h::Int=1` — direct multi-step horizon: regress `y_{t+h-1}` on HF lags dated `t`
  (`h=1` = nowcast of `y_t`).
- `max_iter::Int=500` — LBFGS iteration cap per start.
- `dates::Union{Nothing,Vector{String}}=nothing` — optional date labels aligned with `y_lf`.

# Method
Restricted MIDAS is nonlinear least squares: the linear coefficients `(β₀,β₁,ρ)`
are concentrated out by OLS given `θ`, and the profiled SSR is minimized over
`θ` with `Optim.LBFGS` from a documented multi-start grid (the profiled surface
has flat ridges). `:umidas` is plain OLS on the `K` stacked lags
(Foroni–Marcellino–Schumacher 2015). Standard errors use the Gauss–Newton
sandwich `robust_inv(Hermitian(J'J))·σ̂²`.

# References
- Ghysels, Sinko & Valkanov (2007). *Econometric Reviews* 26(1), 53-90.
- Foroni, Marcellino & Schumacher (2015). *JRSS-A* 178(1), 57-82.
"""
function estimate_midas(y_lf::AbstractVector, X_hf::AbstractVector;
                        m::Int, K::Int, weights::Symbol=:expalmon,
                        p_ar::Int=0, poly_degree::Int=2, h::Int=1,
                        max_iter::Int=500,
                        dates::Union{Nothing,Vector{String}}=nothing)
    T = float(promote_type(eltype(y_lf), eltype(X_hf), Float64))
    yv = convert(Vector{T}, collect(y_lf))
    xv = convert(Vector{T}, collect(X_hf))
    _validate_data(yv, "y_lf")
    _validate_data(xv, "X_hf")
    K >= 1 || throw(ArgumentError("K must be ≥ 1"))
    p_ar >= 0 || throw(ArgumentError("p_ar must be ≥ 0"))
    poly_degree >= 0 || throw(ArgumentError("poly_degree must be ≥ 0 (got $poly_degree)"))
    h >= 1 || throw(ArgumentError("h must be ≥ 1 (got h=$h)"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be ≥ 1 (got max_iter=$max_iter)"))
    dates !== nothing && length(dates) != length(yv) && throw(ArgumentError(
        "dates length ($(length(dates))) must equal low-frequency series length ($(length(yv)))"))
    Xlags_all, retained = _align_hf(yv, xv; m=m, K=K)
    Wlin, keep, y = _ar_block(yv, retained, p_ar; h=h)
    Xlags = Xlags_all[keep, :]
    n = length(y)
    dts = dates === nothing ? nothing : String[dates[retained[i] + h - 1] for i in keep]

    if weights === :umidas
        return _estimate_umidas(y, Xlags, Wlin, m, K, p_ar, h; dates=dts)
    end

    # Free parameter count: :almon fixes θ₁ = 1 (radial normalization), leaving poly_degree free params.
    n_theta_free = weights === :almon ? poly_degree : _n_theta(weights, poly_degree)
    p_free = (2 + p_ar) + n_theta_free
    n > p_free || throw(ArgumentError(
        "estimate_midas (:$weights): effective sample size n=$n must exceed number of free parameters p=$p_free."))

    # ---- restricted MIDAS: NLS by profiling ----
    starts = _midas_theta_starts(weights, poly_degree)
    best_ssr = T(Inf)
    best_theta = convert(Vector{T}, starts[1])
    best_conv = false
    best_iters = 0

    if weights === :almon && poly_degree == 0
        # Degree-0 normalized Almon has constant equal weights (no nonlinear parameters to optimize).
        best_theta = T[one(T)]
        best_ssr = _midas_profile(best_theta, Xlags, Wlin, y, K, weights)[1]
        best_conv = isfinite(best_ssr)
        best_iters = 0
    else
        for st in starts
            u0 = _midas_to_opt(convert(Vector{T}, st), weights)
            f = u -> begin
                if (weights === :beta2 || weights === :beta3) && (u[1] < T(-12) || u[1] > T(6) || u[2] < T(-12) || u[2] > T(6))
                    return T(Inf)
                end
                θ = _midas_from_opt(u, weights)
                _midas_profile(θ, Xlags, Wlin, y, K, weights)[1]
            end
            function g!(G, u)
                θ = _midas_from_opt(u, weights)
                ssr, beta, resid, s, w, M = _midas_profile(θ, Xlags, Wlin, y, K, weights)
                if !isfinite(ssr)
                    fill!(G, zero(T))
                    return G
                end
                Jw = _midas_weights_jac(θ, K, weights)      # K×p_theta
                b1 = beta[2]                                 # β₁ multiplies the s-column
                XJ = Xlags * Jw                              # n×p_theta : ∂s/∂θ
                # ∂SSR/∂θ = -2 β₁ · rᵀ (Xlags·Jw)
                G_th = (-T(2) * b1) .* (XJ' * resid)
                if weights === :beta2
                    G[1] = G_th[1] * θ[1]
                    G[2] = G_th[2] * θ[2]
                elseif weights === :beta3
                    G[1] = G_th[1] * θ[1]
                    G[2] = G_th[2] * θ[2]
                    G[3] = G_th[3]
                elseif weights === :almon
                    G .= @view G_th[2:end]
                else
                    G .= G_th
                end
                return G
            end
            local res
            try
                res = _suppress_warnings(() -> _minimize_unconstrained(
                    f, u0; method=:lbfgs, grad! = g!,
                    iterations=max_iter, g_tol=1e-8))
            catch _err
                _is_optimizer_fallback_error(_err) || rethrow(_err)
                continue
            end
            ssr_st = res.minimum
            if isfinite(ssr_st) && ssr_st < best_ssr
                best_ssr = ssr_st
                best_theta = _midas_from_opt(convert(Vector{T}, res.minimizer), weights)
                best_conv = res.converged
                best_iters = res.iterations
            end
        end
    end

    isfinite(best_ssr) || throw(ConvergenceError(
        "estimate_midas: nonlinear least-squares optimization failed to converge from any starting value (best_ssr=$best_ssr)."))

    ssr, beta, resid, s, w, M = _midas_profile(best_theta, Xlags, Wlin, y, K, weights)
    theta = best_theta

    # ---- Gauss-Newton SEs on full parameter vector [β; θ] ----
    # f_i(φ) = M_i·β ; ∂f/∂β = M, ∂f/∂θ_l = β₁·(Xlags·Jw)[:,l]
    Jw = _midas_weights_jac(theta, K, weights)
    if weights === :beta3 && theta[3] <= zero(T)
        Jw[:, 3] .= zero(T)
    end
    Jtheta = beta[2] .* (Xlags * Jw)              # n×p_theta
    Jfull = hcat(M, Jtheta)                        # n×(p_lin+p_theta)
    p_full = size(Jfull, 2)
    p_lin = size(M, 2)
    dofres = max(n - p_free, 1)
    sigma2 = ssr / T(dofres)
    col_tol = sqrt(eps(T)) * max(norm(M), one(T))
    active = Bool[norm(@view(Jfull[:, j])) > col_tol for j in 1:p_full]
    if weights === :beta3 && theta[3] <= zero(T)
        active[end] = false
    elseif weights === :almon
        # θ₁ ≡ 1 is fixed by radial normalization; exclude it so the identified block is full rank.
        active[p_lin + 1] = false
    end
    vcov = zeros(T, p_full, p_full)
    if any(active)
        act_idx = findall(active)
        Jact = Jfull[:, act_idx]
        JtJ = Hermitian(Jact' * Jact)
        # Spectral Gauss-Newton inverse on the identified subspace: projects out
        # analytical boundary nullspaces (e.g. `:beta3` at `(θ₁, θ₂) = (1, 1)` where
        # `base ≡ 1` coincides with the level floor) while matching `inv(J'J)` on
        # full-rank problems.
        eig = eigen(JtJ)
        lam_max = isempty(eig.values) ? zero(T) : maximum(eig.values)
        eig_tol = sqrt(eps(T)) * max(lam_max, eps(T))
        inv_vals = T[lam > eig_tol ? one(T) / lam : zero(T) for lam in eig.values]
        inv_act = eig.vectors * Diagonal(inv_vals) * eig.vectors'
        vcov[act_idx, act_idx] .= Matrix{T}(Symmetric(inv_act)) .* sigma2
    end

    fitted = M * beta
    best_conv || _warn_nonconvergence("estimate_midas", best_iters, max_iter; metric=best_ssr)
    return _finalize_midas(y, Xlags, Wlin, theta, beta, vcov, weights, m, K,
                           p_ar, poly_degree, h, w, fitted, resid, ssr, sigma2,
                           best_conv, n, p_free; dates=dts)
end

# --- U-MIDAS: plain OLS on the K stacked lags (+ AR) --------------------------
function _estimate_umidas(y::Vector{T}, Xlags::Matrix{T}, Wlin::Matrix{T},
                          m::Int, K::Int, p_ar::Int, h::Int;
                          dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    n = length(y)
    # design: [const, x_lag1…x_lagK, AR…]
    M = hcat(Wlin[:, 1], Xlags, Wlin[:, 2:end])
    p = size(M, 2)
    n > p || throw(ArgumentError(
        "estimate_midas (:umidas): effective sample size n=$n must exceed number of parameters p=$p (1 + K + p_ar)."))
    beta = M \ y
    resid = y - M * beta
    ssr = dot(resid, resid)
    dofres = max(n - p, 1)
    sigma2 = ssr / T(dofres)
    vcov = Matrix{T}(robust_inv(Hermitian(M' * M)) .* sigma2)
    fitted = M * beta
    # realized "weight curve" = the K unrestricted lag coefficients
    w = beta[2:(1 + K)]
    return _finalize_midas(y, Xlags, Wlin, T[], beta, vcov, :umidas, m, K,
                           p_ar, 0, h, w, fitted, resid, ssr, sigma2, true, n, p; dates=dates)
end

# --- shared finalizer: names, R², IC, construct MidasModel --------------------
function _finalize_midas(y::Vector{T}, Xlags::Matrix{T}, Wlin::Matrix{T},
                         theta::Vector{T}, beta::Vector{T}, vcov::Matrix{T},
                         kind::Symbol, m::Int, K::Int, p_ar::Int, poly_degree::Int,
                         h::Int, w::Vector{T}, fitted::Vector{T}, resid::Vector{T},
                         ssr::T, sigma2::T, converged::Bool, n::Int, p::Int;
                         dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    ybar = mean(y)
    tss = sum(abs2, y .- ybar)
    r2 = tss > 0 ? one(T) - ssr / tss : zero(T)
    adj_r2 = n > p ? one(T) - (one(T) - r2) * T(n - 1) / T(n - p) : r2
    loglik = -T(0.5) * n * (log(T(2π)) + log(max(ssr / n, floatmin(T))) + one(T))
    aic = T(2) * p - T(2) * loglik
    bic = T(log(n)) * p - T(2) * loglik

    varnames = String[]
    if kind === :umidas
        push!(varnames, _INTERCEPT_LABEL)
        for k in 1:K
            push!(varnames, "L$k.HF")
        end
        for j in 1:p_ar
            push!(varnames, "L$j.y")
        end
    else
        push!(varnames, _INTERCEPT_LABEL)
        push!(varnames, "β₁ (HF loading)")
        for j in 1:p_ar
            push!(varnames, "L$j.y")
        end
        for l in 1:length(theta)
            push!(varnames, "θ$l")
        end
    end

    return MIDASModel{T}(y, Xlags, Wlin, theta, beta, vcov, kind, m, K, p_ar,
                         poly_degree, h, w, fitted, resid, ssr, sigma2, r2,
                         adj_r2, loglik, aic, bic, varnames, converged, dates)
end

# =============================================================================
# Display
# =============================================================================

const _MIDAS_KIND_LABEL = Dict(
    :expalmon => "Exponential Almon",
    :beta2    => "Beta (2-param)",
    :beta3    => "Beta (3-param)",
    :almon    => "Polynomial Almon",
    :umidas   => "U-MIDAS (unrestricted)",
)

function Base.show(io::IO, m::MIDASModel{T}) where {T}
    n = nobs(m)
    p_lin = length(m.beta)
    p = dof(m)
    kind_str = get(_MIDAS_KIND_LABEL, m.weights_kind, string(m.weights_kind))

    conv_label = m.weights_kind === :umidas ? "Method" : "Converged"
    conv_value = m.weights_kind === :umidas ? "OLS (closed form)" :
                 _yesno(m.converged)  # U-MIDAS is closed-form OLS (#575)
    banner = (m.weights_kind !== :umidas && !m.converged) ?
        "Warning: NLS optimization did not converge; parameter estimates may not reflect the optimum." :
        nothing
    sample_span = (m.dates !== nothing && length(m.dates) >= n && n > 0) ?
        "$(m.dates[1]) – $(m.dates[n])" : "1 – $(n)"
    left_spec = Pair[
        "Weight scheme"         => kind_str,
        "Frequency (m) / K"     => "$(m.m) / $(m.K)",
        "AR lags / Horizon (h)" => "$(m.p_ar) / $(m.h)",
        "Sample (adjusted)"     => sample_span,
        "Included observations" => n,
        "Parameters"            => p,
        conv_label              => conv_value,
    ]
    right_spec = Pair[
        "R-squared"      => _fmt(m.r2),
        "Adj. R-sq."     => _fmt(m.adj_r2),
        "SSR"            => _fmt(m.ssr; digits=4),
        "Log-likelihood" => _fmt(m.loglik; digits=2),
        "AIC"            => _fmt(m.aic; digits=2),
        "BIC"            => _fmt(m.bic; digits=2),
    ]
    _estimation_header(io, "MIDAS Regression", left_spec, right_spec;
                       banner_warning=banner)

    se = stderror(m)
    dofr = dof_residual(m)

    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    lin_names = m.varnames[1:p_lin]
    _coef_table(io, "Coefficients", lin_names, m.beta, se[1:p_lin];
                dist = :t, dof_r = max(dofr, 1), level = lv)

    if !isempty(m.theta)
        th_names = m.varnames[(p_lin + 1):end]
        _coef_table(io, "Weight parameters (θ)", th_names, m.theta,
                    se[(p_lin + 1):end]; dist = :t, dof_r = max(dofr, 1),
                    level = lv)
    end
    _sig_legend(io)
end

report(m::MIDASModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::MIDASModel; conf_level::Real=default_ci_level(m)) =
    (show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m); nothing)
