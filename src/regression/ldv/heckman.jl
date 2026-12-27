# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Heckman (1979) sample-selection (incidental-truncation) model — EV-18 (#426).

The continuous outcome `y` is observed only where a binary selection indicator `d == 1`
(wages for labor-force participants, export prices for exporters, loan rates for approved
applicants). Two estimators are provided:

  * **Two-step (Heckit)** — probit of `d` on `Z` (via `estimate_probit`), form the inverse-Mills
    ratio `λ̂ = φ(z'γ̂)/Φ(z'γ̂)` with the EV-17 helper [`_mills`](@ref), then OLS of `y` on
    `[X λ̂]` over the selected subsample. The coefficient on `λ̂` is `ρσ`; `σ` is recovered from
    the `δ̂`-corrected residual variance and the covariance is the Greene corrected two-step
    covariance (generated-regressor + selection-induced heteroskedasticity).
  * **Full-information ML** — the bivariate-normal selection log-likelihood, with `ρ = tanh(a)`
    and `σ = exp(s)` for unconstrained optimization (`Optim.optimize`), started at the two-step
    estimates, with delta-method standard errors.

References: Heckman (1979) *Econometrica*; Greene, *Econometric Analysis* (sample-selection
chapter); data (Mroz 1987, *Econometrica*, via `load_example(:mroz)`).
"""


# =============================================================================
# Log-likelihood (bivariate-normal selection model), shared by :mle and the
# two-step profile evaluation.
# =============================================================================

# Negative log-likelihood in the unconstrained parameterization
#   par = [γ (pg); β (kb); s=log σ; a=atanh ρ].
# `Zsel`, `Xsel`, `ysel` cover the SELECTED subsample; `Zuns` the unselected rows.
function _heckman_negll(par::AbstractVector{S}, Zsel::Matrix{T}, Xsel::Matrix{T},
                        ysel::Vector{T}, Zuns::Matrix{T}) where {S,T<:AbstractFloat}
    pg = size(Zsel, 2); kb = size(Xsel, 2)
    γ = view(par, 1:pg)
    β = view(par, pg+1:pg+kb)
    s = par[pg+kb+1]; a = par[pg+kb+2]
    σ = exp(s); ρ = tanh(a)
    N = Normal(zero(S), one(S))
    ll = zero(S)
    # Unselected: log Φ(−z'γ)
    if !isempty(Zuns)
        zgu = Zuns * γ
        @inbounds for i in eachindex(zgu)
            ll += logcdf(N, -zgu[i])
        end
    end
    # Selected: log[ φ(u/σ)/σ · Φ( (z'γ + (ρ/σ) u) / √(1−ρ²) ) ], u = y − x'β
    zgs = Zsel * γ
    resid = ysel .- Xsel * β
    denom = sqrt(one(S) - ρ^2)
    @inbounds for i in eachindex(ysel)
        u = resid[i]
        arg = (zgs[i] + (ρ / σ) * u) / denom
        ll += logpdf(N, u / σ) - log(σ) + logcdf(N, arg)
    end
    -ll
end

# Single-observation Heckman log-likelihood (unselected rows never read y_i or x_i).
function _heckman_obs_ll(par::AbstractVector{S}, di::T, yi::T,
                         xi::AbstractVector{T}, zi::AbstractVector{T}) where {S,T<:AbstractFloat}
    pg = length(zi); kb = length(xi)
    γ = @view par[1:pg]
    N = Normal(zero(S), one(S))
    zg = zero(S)
    @inbounds for j in 1:pg
        zg += zi[j] * γ[j]
    end
    if di == zero(T)
        return logcdf(N, -zg)
    end
    β = @view par[pg+1:pg+kb]
    s = par[pg+kb+1]; a = par[pg+kb+2]
    σ = exp(s); ρ = tanh(a)
    xb = zero(S)
    @inbounds for j in 1:kb
        xb += xi[j] * β[j]
    end
    u = S(yi) - xb
    arg = (zg + (ρ / σ) * u) / sqrt(one(S) - ρ^2)
    return logpdf(N, u / σ) - s + logcdf(N, arg)
end

# =============================================================================
# estimate_heckman
# =============================================================================

"""
    estimate_heckman(y, X, d, Z; method=:two_step, cov_type=:mle, clusters=nothing,
                     outcome_names=nothing, select_names=nothing, max_iter=1000,
                     tol=default_abstol(T), depvar="y") -> HeckmanModel{T}

Estimate a Heckman (1979) sample-selection model. `y` is the (full-length) outcome, observed
only where the binary selection indicator `d == 1` (entries of `y` for `d == 0` are ignored and
may be `NaN`). `X` is the outcome-equation design matrix and `Z` the selection-equation design
matrix, both full-length and **including their own intercept columns**. For identification `Z`
should contain at least one regressor excluded from `X` (an exclusion restriction); if `Z` lies
entirely in the column space of `X`, identification rests solely on the nonlinearity of the
Mills ratio and a warning is emitted.

# Keyword Arguments
- `method::Symbol=:two_step`: `:two_step` (Heckit: probit selection followed by inverse-Mills-augmented OLS with Greene-corrected covariance) or `:mle` (full-information bivariate-normal ML started at the two-step estimates).
- `cov_type::Symbol=:mle`: covariance estimator (`:mle` or `:ols` for classical Greene/information SEs, `:hc0`, `:hc1`, or `:cluster` for robust/clustered Murphy–Topel two-step or MLE score-sandwich SEs).
- `clusters::Union{Nothing,AbstractVector}=nothing`: cluster assignments (length `n`, required when `cov_type == :cluster`).
- `outcome_names::Union{Nothing,Vector{String}}=nothing`: display names for outcome-equation regressors `X`.
- `select_names::Union{Nothing,Vector{String}}=nothing`: display names for selection-equation regressors `Z`.
- `max_iter::Int=1000`: maximum optimizer iterations for `:mle`.
- `tol::Real=default_abstol(T)`: convergence tolerance for `:mle`.
- `depvar::String="y"`: dependent variable display name.

# Examples
```julia
using MacroEconometricModels
d = load_example(:mroz)
inlf = d[:, "inlf"]
lwage = d[:, "lwage"]
X = hcat(ones(753), d[:, "educ"], d[:, "exper"], d[:, "expersq"])
Z = hcat(ones(753), d[:, "nwifeinc"], d[:, "educ"], d[:, "exper"],
         d[:, "expersq"], d[:, "age"], d[:, "kidslt6"], d[:, "kidsge6"])
m = estimate_heckman(lwage, X, inlf, Z; method=:two_step)
report(m)
```

# References
- Heckman, J. J. (1979). *Econometrica* 47(1), 153-161.
- Greene, W. H. *Econometric Analysis* (sample-selection chapter).
"""
function estimate_heckman(y::AbstractVector{T}, X::AbstractMatrix{T},
                          d::AbstractVector, Z::AbstractMatrix{T};
                          method::Symbol=:two_step,
                          cov_type::Symbol=:mle,
                          clusters::Union{Nothing,AbstractVector}=nothing,
                          outcome_names::Union{Nothing,Vector{String}}=nothing,
                          select_names::Union{Nothing,Vector{String}}=nothing,
                          max_iter::Int=1000, tol::Real=default_abstol(T),
                          depvar::String="y") where {T<:AbstractFloat}
    method_norm = method === :twostep ? :two_step : method
    method_norm in (:two_step, :mle) ||
        throw(ArgumentError("method must be :two_step or :mle; got :$method"))
    cov_type in (:mle, :ols, :hc0, :hc1, :cluster) ||
        throw(ArgumentError("cov_type must be :mle, :ols, :hc0, :hc1, or :cluster; got :$cov_type"))
    n = length(y)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))
    size(Z, 1) == n || throw(ArgumentError("Z must have $n rows (got $(size(Z, 1)))"))
    length(d) == n || throw(ArgumentError("d must have length $n (got $(length(d)))"))
    if cov_type === :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end
    k = size(X, 2); p = size(Z, 2)

    Xm = Matrix{T}(X); Zm = Matrix{T}(Z)
    dv = Vector{T}(float.(d))
    all(v -> v == zero(T) || v == one(T), dv) ||
        throw(ArgumentError("selection indicator d must be binary (0/1)"))
    on = something(outcome_names, ["x$i" for i in 1:k])
    sn = something(select_names, ["z$i" for i in 1:p])
    length(on) == k || throw(ArgumentError("outcome_names must have length $k"))
    length(sn) == p || throw(ArgumentError("select_names must have length $p"))

    sel = findall(==(one(T)), dv)
    n1 = length(sel)
    n1 > k + 1 || throw(ArgumentError("need more selected obs than outcome params (n_sel=$n1, k=$k)"))
    n1 < n || throw(ArgumentError("Heckman selection requires unselected observations (d == 0); all $n observations are selected"))
    ys = Vector{T}(y[sel])
    all(isfinite, ys) || throw(ArgumentError("y has non-finite values among selected (d==1) observations"))
    Xs = Xm[sel, :]
    Zs = Zm[sel, :]
    all(isfinite, Xs) || throw(ArgumentError("X has non-finite values among selected (d==1) observations"))
    all(isfinite, Zm) || throw(ArgumentError("Z has non-finite values"))

    # ---- Exclusion-restriction diagnostic on selected rows (unselected X rows may be NaN) ----
    _warn_no_exclusion(Xs, Zs)

    # ---- Step 1: probit selection ----
    is_mle_cov = (cov_type === :mle || cov_type === :ols)
    probit_cov = is_mle_cov ? :ols : cov_type
    probit_max_iter = method_norm === :two_step ? max_iter : max(max_iter, 100)
    probit = estimate_probit(dv, Zm; cov_type=probit_cov, clusters=clusters,
                             varnames=sn, max_iter=probit_max_iter)
    γ = probit.beta
    Vγ = Matrix{T}(probit.vcov_mat)

    zg = Zm * γ                       # z'γ for all obs
    mills_all = _mills.(zg)           # inverse Mills ratio φ/Φ (EV-17 helper)
    mills_s = mills_all[sel]
    zg_s = zg[sel]

    # ---- Step 2: OLS of y on [X  λ̂] over the selected subsample ----
    W = hcat(Xs, mills_s)             # n1 × (k+1)
    WtW = Symmetric(W' * W)
    WtW_inv = robust_inv(WtW)
    βstar = WtW_inv * (W' * ys)
    β = βstar[1:k]
    βλ = βstar[k+1]
    resid = ys .- W * βstar

    # σ̂² recovery with the δ̂-correction; ρ̂ = β_λ / σ̂
    δ = mills_s .* (mills_s .+ zg_s)          # 0 < δ_i < 1
    δbar = mean(δ)
    σ2 = dot(resid, resid) / n1 + δbar * βλ^2
    σ = sqrt(max(σ2, sqrt(eps(T))))
    ρ = βλ / σ
    ρ = clamp(ρ, -one(T) + sqrt(eps(T)), one(T) - sqrt(eps(T)))
    λ = βλ

    # ---- Two-step covariance of β* ----
    # Classical Greene (1981): V = (W'W)⁻¹ [ σ² W'(I − ρ̂²Δ)W + β_λ² (W'ΔZ_s) V_γ (Z_s'ΔW) ] (W'W)⁻¹.
    # Uses unclamped β_λ² for first-stage variance feedback Q_feedback so clamping ρ at ±1
    # never attenuates first-stage uncertainty; robust/cluster uses the stacked Murphy-Topel
    # per-observation influence score s̃_i = d_i w_i e_i + β_λ (W'ΔZ_s) V_{γ,bread} s_{γ,i}.
    Δ = Diagonal(δ)
    WtDW = W' * Δ * W
    WtDZ = W' * Δ * Zs                        # (k+1) × p
    if is_mle_cov
        Q_feedback = (βλ^2) * (WtDZ * Vγ * WtDZ')
        mid = Symmetric(σ2 .* (Matrix(WtW) .- (ρ^2) .* WtDW) .+ Q_feedback)
        Vstar = Symmetric(WtW_inv * mid * WtW_inv)
    else
        dist_n = Normal(zero(T), one(T))
        w_probit = Vector{T}(undef, n)
        s_probit = Vector{T}(undef, n)
        @inbounds for i in 1:n
            ei = zg[i]
            lp = T(logpdf(dist_n, ei))
            lam1 = exp(lp - T(logcdf(dist_n, ei)))
            lam0 = exp(lp - T(logccdf(dist_n, ei)))
            s_probit[i] = dv[i] == one(T) ? lam1 : -lam0
            wi = lam1 * lam0
            w_probit[i] = isfinite(wi) ? max(wi, T(1e-12)) : T(1e-12)
        end
        Vγ_bread = Matrix{T}(robust_inv(Symmetric(Zm' * Diagonal(w_probit) * Zm)))
        A_mt = (βλ .* WtDZ) * Vγ_bread        # (k+1) × p
        S_mt = zeros(T, n, k + 1)
        @inbounds for i in 1:n
            si = s_probit[i]
            for r in 1:(k + 1)
                acc = zero(T)
                for c in 1:p
                    acc += A_mt[r, c] * Zm[i, c]
                end
                S_mt[i, r] = si * acc
            end
        end
        @inbounds for (s_idx, i) in enumerate(sel)
            ri = resid[s_idx]
            for r in 1:(k + 1)
                S_mt[i, r] += W[s_idx, r] * ri
            end
        end
        B_mt = if cov_type === :cluster
            _score_cluster_meat(S_mt, clusters; df_corr=true)[1]
        elseif cov_type === :hc1
            (T(n1) / T(max(n1 - (k + 1), 1))) .* (S_mt' * S_mt)
        else
            S_mt' * S_mt
        end
        Vstar = Symmetric(WtW_inv * B_mt * WtW_inv)
    end
    Vfull = Matrix{T}(Vstar)
    vcov_beta = Vfull[1:k, 1:k]
    λ_se = sqrt(max(Vfull[k+1, k+1], zero(T)))

    if method_norm === :two_step
        # Two-step Heckit is a limited-information moment/OLS estimator, not MLE;
        # leave likelihood-based diagnostics (loglik, AIC, BIC) as NaN.
        return HeckmanModel{T}(β, vcov_beta, on, γ, Vγ, sn, ρ, σ, λ,
                               T(NaN), T(NaN), λ_se, mills_s, :two_step,
                               T(NaN), T(NaN), T(NaN), n1, n, ys, Xs,
                               probit.converged, depvar, cov_type)
    end

    # ---- Full-information ML, started at the two-step estimates ----
    Zuns = Zm[dv .== zero(T), :]
    # Keep initial atanh(ρ) away from flat tanh saturation when two-step ρ hits ±1
    ρ_init = clamp(ρ, T(-0.9), T(0.9))
    par0 = vcat(γ, β, log(σ), atanh(ρ_init))
    obj = par -> _heckman_negll(par, Zs, Xs, ys, Zuns)
    # The selection likelihood flattens as ρ → 0 (the two-step is then near-singular), so a
    # strict gradient tolerance can fail to flag convergence at a genuine optimum; 1e-6 is ample
    # for delta-method SEs and lets the flat-ρ case converge.
    res = _minimize_unconstrained(obj, par0;
        method=:bfgs, ad=:forward, iterations=max_iter, g_tol=max(T(1e-6), T(tol)))
    p̂ = res.minimizer
    converged = res.converged
    converged || _warn_nonconvergence("estimate_heckman", res.iterations, max_iter)

    γ̂ = p̂[1:p]; β̂ = p̂[p+1:p+k]; ŝ = p̂[p+k+1]; â = p̂[p+k+2]
    σ̂ = exp(ŝ); ρ̂ = tanh(â); λ̂ = ρ̂ * σ̂

    H = ForwardDiff.hessian(obj, p̂)
    Vp_bread = Matrix{T}(robust_inv(Symmetric(H)))
    Vp = if is_mle_cov
        Vp_bread
    else
        npar_ml = p + k + 2
        S_ml = Matrix{T}(undef, n, npar_ml)
        @inbounds for i in 1:n
            di = dv[i]
            yi = di == one(T) ? T(y[i]) : zero(T)
            xi = @view Xm[i, :]
            zi = @view Zm[i, :]
            S_ml[i, :] .= ForwardDiff.gradient(
                par -> _heckman_obs_ll(par, di, yi, xi, zi), p̂)
        end
        B_ml = if cov_type === :cluster
            _score_cluster_meat(S_ml, clusters; df_corr=true)[1]
        elseif cov_type === :hc1
            (T(n) / T(max(n - npar_ml, 1))) .* (S_ml' * S_ml)
        else
            S_ml' * S_ml
        end
        Matrix{T}(Symmetric(Vp_bread * B_ml * Vp_bread))
    end
    vcov_gamma_ml = Vp[1:p, 1:p]
    vcov_beta_ml = Vp[p+1:p+k, p+1:p+k]
    # Delta-method SEs for (σ, ρ, λ) from the (s, a) block.
    Vsa = Vp[p+k+1:p+k+2, p+k+1:p+k+2]
    σ_se = σ̂ * sqrt(max(Vsa[1, 1], zero(T)))          # ∂σ/∂s = σ
    dρ = one(T) - ρ̂^2                                  # ∂ρ/∂a
    ρ_se = dρ * sqrt(max(Vsa[2, 2], zero(T)))
    gλ = [λ̂, σ̂ * dρ]                                   # ∂λ/∂s = λ, ∂λ/∂a = σ(1−ρ²)
    λ_se_ml = sqrt(max(dot(gλ, Vsa * gλ), zero(T)))

    loglik = -res.minimum
    mills_ml = _mills.(Zs * γ̂)
    npar = p + k + 2
    aic = -2 * loglik + 2 * T(npar)
    bic = -2 * loglik + log(T(n)) * T(npar)
    return HeckmanModel{T}(β̂, vcov_beta_ml, on, γ̂, vcov_gamma_ml, sn, ρ̂, σ̂, λ̂,
                           ρ_se, σ_se, λ_se_ml, mills_ml, :mle,
                           loglik, aic, bic, n1, n, ys, Xs,
                           converged, depvar, cov_type)
end

# Float fallback
function estimate_heckman(y::AbstractVector, X::AbstractMatrix, d::AbstractVector,
                          Z::AbstractMatrix; kwargs...)
    estimate_heckman(Float64.(y), Float64.(X), d, Float64.(Z); kwargs...)
end

# Warn when Z adds no exclusion restriction beyond X (Z ⊆ span(X)).
# Uses O(n1 * k) matrix-free projection X * (XtX_inv * (X' * zj)) instead of dense n1 × n1 P.
function _warn_no_exclusion(X::Matrix{T}, Z::Matrix{T}) where {T<:AbstractFloat}
    tol = sqrt(eps(T))
    XtX_inv = Matrix{T}(robust_inv(Symmetric(X' * X); silent=true))
    spanned = true
    for j in axes(Z, 2)
        zj = @view Z[:, j]
        r = zj .- X * (XtX_inv * (X' * zj))
        nz = norm(zj)
        if norm(r) > tol * max(nz, one(T))
            spanned = false
            break
        end
    end
    spanned && @warn("Heckman: selection regressors Z lie in the column space of the outcome " *
                     "regressors X (no exclusion restriction). Identification then rests solely " *
                     "on the nonlinearity of the inverse-Mills ratio and is fragile.")
    nothing
end

# =============================================================================
# StatsAPI interface
# =============================================================================

StatsAPI.coef(m::HeckmanModel) = m.beta
StatsAPI.vcov(m::HeckmanModel) = m.vcov_beta
StatsAPI.stderror(m::HeckmanModel) =
    sqrt.(max.(diag(m.vcov_beta), zero(eltype(m.beta))))
StatsAPI.nobs(m::HeckmanModel) = m.n_selected
StatsAPI.dof(m::HeckmanModel) = length(m.beta) + length(m.gamma) + 2
StatsAPI.dof_residual(m::HeckmanModel) = m.n_selected - length(m.beta)
StatsAPI.loglikelihood(m::HeckmanModel) = m.loglik
StatsAPI.aic(m::HeckmanModel) = m.aic
StatsAPI.bic(m::HeckmanModel) = m.bic
StatsAPI.islinear(::HeckmanModel) = false
StatsAPI.predict(m::HeckmanModel) = m.X * m.beta
function StatsAPI.predict(m::HeckmanModel{T}, X_new::AbstractMatrix) where {T<:AbstractFloat}
    k = length(m.beta)
    size(X_new, 2) == k ||
        throw(ArgumentError("X_new must have $k columns (got $(size(X_new, 2)))"))
    Matrix{T}(X_new) * m.beta
end
StatsAPI.residuals(m::HeckmanModel) = m.y .- m.X * m.beta

function StatsAPI.confint(m::HeckmanModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se = stderror(m)
    crit = T(_conf_z(lv))
    hcat(m.beta .- crit .* se, m.beta .+ crit .* se)
end

# Selection-equation (probit) standard errors.
_selection_stderror(m::HeckmanModel{T}) where {T} =
    sqrt.(max.(diag(m.vcov_gamma), zero(T)))

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::HeckmanModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    meth = m.method === :two_step ? "Two-step (Heckit)" : "Maximum likelihood"
    cov_str = if m.method === :two_step
        m.cov_type in (:mle, :ols) ? "Greene two-step" :
            "Greene two-step ($(_label(m.cov_type)))"
    else
        _label(m.cov_type)
    end
    banner = m.converged ? nothing : "Warning: Optimization did not converge."
    df_m, w_stat, w_pval = _reg_wald_chi2(m.beta, vcov(m), m.X)

    left_pairs = Pair{String,Any}[
        "Dependent variable" => m.depvar,
        "Estimator"          => meth,
        "Cov. type"          => cov_str,
        "Converged"          => _yesno(m.converged),
    ]
    if isfinite(m.loglik)
        push!(left_pairs, "Log-likelihood" => _fmt(m.loglik))
        push!(left_pairs, "AIC / BIC" => "$(_fmt(m.aic)) / $(_fmt(m.bic))")
    end
    right_pairs = Pair{String,Any}[
        "Number of obs"       => m.n_total,
        "Selected / Censored" => "$(m.n_selected) / $(m.n_total - m.n_selected)",
        "Wald χ²($df_m)"      => _fmt(w_stat),
        "Prob > χ²"           => _format_pvalue(w_pval),
        "rho / sigma"         => "$(_fmt(m.rho)) / $(_fmt(m.sigma))",
        "lambda (rho*sigma)"  => _fmt(m.lambda),
    ]
    _estimation_header(io, "Heckman Selection Model", left_pairs, right_pairs;
                       banner_warning=banner)
    _coef_table(io, "Selection equation (probit)", _display_intercept.(m.select_names), m.gamma,
                _selection_stderror(m); dist=:z, level=conf_level)
    _coef_table(io, "Outcome equation", _display_intercept.(m.outcome_names), m.beta, stderror(m);
                dist=:z, level=conf_level)

    # Selection footer: ρ/σ/λ and the H₀: no selection test.
    if m.method === :mle && isfinite(m.rho_se) && m.rho_se > 0
        w = m.rho / m.rho_se
        pw = 2 * ccdf(Normal(), abs(w))
        _show_note(io, "Selection: rho = $(_fmt(m.rho)) (se $(_fmt(m.rho_se))), " *
                       "Wald H0: rho=0  z = $(_fmt(w)), p = $(_format_pvalue(T(pw)))")
    elseif isfinite(m.lambda_se) && m.lambda_se > 0
        tl = m.lambda / m.lambda_se
        pl = 2 * ccdf(Normal(), abs(tl))
        _show_note(io, "Selection: lambda = $(_fmt(m.lambda)) (se $(_fmt(m.lambda_se))), " *
                       "H0: no selection  z = $(_fmt(tl)), p = $(_format_pvalue(T(pl)))")
    end
    _sig_legend(io)
end
