# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
News impact curve for GARCH-family models.
"""

"""
    news_impact_curve(m; range=(-3.0, 3.0), n_points=200) -> NamedTuple

Compute the news impact curve: how a shock εₜ₋₁ maps to σ²ₜ, holding all else at unconditional values.

# Arguments
- `m::AbstractVolatilityModel`: Fitted volatility model (`ARCHModel`, `GARCHModel`, `GJRGARCHModel`,
  `EGARCHModel`, `IGARCHModel`, `CGARCHModel`, `APARCHModel`, `FIGARCHModel`, or `FIEGARCHModel`).

# Keyword Arguments
- `range::Tuple{Real,Real}=(-3.0, 3.0)`: Lower and upper shock bounds in multiples of the unconditional standard deviation.
- `n_points::Int=200`: Number of evenly spaced grid points along `range`.

# Returns
- `(shocks, variance)::NamedTuple`: Shock grid and implied one-step conditional variances, each of length `n_points`.
"""
function news_impact_curve(m::GARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    # Anchor on unconditional variance when stationary, else sample variance (avoid Inf -> NaN grid)
    uv = unconditional_variance(m)
    h_bar = isfinite(uv) ? uv : var(m.y)
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))

    # Engle & Ng (1993): hold lags i = 2..q and j = 1..p at h_bar
    base = m.omega
    for i in 2:m.q
        base += m.alpha[i] * h_bar
    end
    for j in 1:m.p
        base += m.beta[j] * h_bar
    end

    variance = map(shocks) do e
        max(base + m.alpha[1] * e^2, eps(T))
    end

    (shocks=shocks, variance=variance)
end

function news_impact_curve(m::ARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    uv = unconditional_variance(m)
    h_bar = isfinite(uv) ? uv : var(m.y)
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))

    base = m.omega
    for i in 2:m.q
        base += m.alpha[i] * h_bar
    end

    variance = map(shocks) do e
        max(base + m.alpha[1] * e^2, eps(T))
    end

    (shocks=shocks, variance=variance)
end

function news_impact_curve(m::GJRGARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    uv = unconditional_variance(m)
    h_bar = isfinite(uv) ? uv : var(m.y)
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))

    base = m.omega
    for i in 2:m.q
        base += (m.alpha[i] + m.gamma[i] / T(2)) * h_bar
    end
    for j in 1:m.p
        base += m.beta[j] * h_bar
    end

    variance = map(shocks) do e
        indicator = e < zero(T) ? one(T) : zero(T)
        ht = base + (m.alpha[1] + m.gamma[1] * indicator) * e^2
        max(ht, eps(T))
    end

    (shocks=shocks, variance=variance)
end

function news_impact_curve(m::EGARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    uv = unconditional_variance(m)
    h_bar = isfinite(uv) ? uv : var(m.y)
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))
    E_abs_z = _vol_expected_abs_z(m.dist, isfinite(m.shape) ? m.shape : zero(T))

    sb = sum(m.beta)
    log_h_bar = (_roots_inside_unit_circle(m.beta) && sb < one(T)) ? m.omega / (one(T) - sb) : log(h_bar)

    variance = map(shocks) do e
        z = e / sigma
        log_ht = m.omega
        log_ht += m.alpha[1] * (abs(z) - E_abs_z) + m.gamma[1] * z
        for j in 1:m.p
            log_ht += m.beta[j] * log_h_bar
        end
        exp(clamp(log_ht, T(-50), T(50)))
    end

    (shocks=shocks, variance=variance)
end

# =============================================================================
# News impact curves — IGARCH / APARCH / Component-GARCH (EV-15, #423)
# =============================================================================

function news_impact_curve(m::IGARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    # IGARCH has divergent unconditional variance — anchor on the sample variance.
    h_bar = var(m.y)
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))
    base = m.omega
    for i in 2:m.q
        base += m.alpha[i] * h_bar
    end
    for j in 1:m.p
        base += m.beta[j] * h_bar
    end
    variance = map(shocks) do e
        max(base + m.alpha[1] * e^2, eps(T))
    end
    (shocks=shocks, variance=variance)
end

function news_impact_curve(m::APARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    uv = unconditional_variance(m)
    hbar = isfinite(uv) ? uv : var(m.y)
    sigbar = sqrt(hbar)
    p_ap = persistence(m)
    sdelta_bar = (isfinite(p_ap) && p_ap < one(T)) ? m.omega / (one(T) - p_ap) : sigbar^m.delta
    shocks = collect(LinRange(T(range[1]) * sigbar, T(range[2]) * sigbar, n_points))
    base = m.omega
    for i in 2:m.q
        base += m.alpha[i] * T(_aparch_kappa(m.gamma[i], m.delta)) * sdelta_bar
    end
    for j in 1:m.p
        base += m.beta[j] * sdelta_bar
    end
    variance = map(shocks) do e
        st = base + m.alpha[1] * (abs(e) - m.gamma[1] * e)^m.delta
        max(st, eps(T))^(2 / m.delta)
    end
    (shocks=shocks, variance=variance)
end

function news_impact_curve(m::CGARCHModel{T}; range::Tuple{Real,Real}=(-3.0,3.0), n_points::Int=200) where {T}
    # Engle & Lee (1999): anchor q_{t-1} = σ²_{t-1} = ω ⇒
    #   q_t = ω + φ(e² - ω),  σ²_t = q_t + α(e² - ω) = ω + (α + φ)(e² - ω).
    h_bar = m.omega
    sigma = sqrt(h_bar)
    shocks = collect(LinRange(T(range[1]) * sigma, T(range[2]) * sigma, n_points))
    variance = map(shocks) do e
        ht = m.omega + (m.alpha + m.phi) * (e^2 - m.omega)
        max(ht, eps(T))
    end
    (shocks=shocks, variance=variance)
end

# =============================================================================
# Engle–Ng (1993) sign-bias / size-bias test
# =============================================================================

"""
    SignBiasTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Engle & Ng (1993) sign-bias and size-bias diagnostic test result returned by
[`test_sign_bias`](@ref).

# Fields
- `sign_bias::T`: coefficient on the negative-shock indicator `S⁻_{t-1}`
- `sign_bias_t::T`, `sign_bias_p::T`: individual t-statistic and p-value for sign bias
- `neg_size_t::T`, `neg_size_p::T`: negative size-bias t-statistic and p-value
- `pos_size_t::T`, `pos_size_p::T`: positive size-bias t-statistic and p-value
- `joint_statistic::T`: joint LM `χ²(3)` test statistic `(n-1) R²`
- `joint_pvalue::T`: joint p-value (`χ²(3)`)
- `dof::Int`: joint test degrees of freedom (`3`)
"""
struct SignBiasTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    sign_bias::T
    sign_bias_t::T
    sign_bias_p::T
    neg_size_t::T
    neg_size_p::T
    pos_size_t::T
    pos_size_p::T
    joint_statistic::T
    joint_pvalue::T
    dof::Int
end

StatsAPI.pvalue(r::SignBiasTestResult) = r.joint_pvalue
StatsAPI.dof(r::SignBiasTestResult) = r.dof

function Base.show(io::IO, r::SignBiasTestResult{T}) where {T}
    _hypothesis_test_table(io, "Engle–Ng (1993) Sign & Size Bias Test";
        h0 = "No remaining asymmetric volatility response",
        h1 = "Sign or size bias present in squared standardized residuals",
        spec_rows = Pair{String,Any}["Degrees of freedom" => r.dof],
        statistic = r.joint_statistic,
        stat_label = "Joint LM χ²($(r.dof))",
        dist_label = "χ²($(r.dof))",
        pvalue = r.joint_pvalue,
        extra_rows = Pair{String,Any}[
            "Sign bias t (p)"          => "$(_fmt(r.sign_bias_t)) ($(_format_pvalue(r.sign_bias_p)))",
            "Negative size bias t (p)" => "$(_fmt(r.neg_size_t)) ($(_format_pvalue(r.neg_size_p)))",
            "Positive size bias t (p)" => "$(_fmt(r.pos_size_t)) ($(_format_pvalue(r.pos_size_p)))",
        ],
        reject_direction = :greater,
    )
end

Base.show(io::IO, ::MIME"text/plain", r::SignBiasTestResult) = show(io, r)
report(r::SignBiasTestResult) = show(stdout, r)
report(io::IO, r::SignBiasTestResult) = show(io, r)

"""
    NyblomTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Nyblom (1989) / Hansen (1992) parameter-stability test result returned by
[`test_nyblom`](@ref).

# Fields
- `individual::Vector{T}`: per-parameter stability statistics `Lᵢ`
- `joint::T`: joint parameter-stability statistic `L_C`
- `k::Int`: number of parameters tested
- `cv_individual::T`: Hansen (1992) 5% individual critical value (`0.470`)
- `cv_joint::T`: Hansen (1992) 5% joint critical value for `k` parameters
- `param_names::Vector{String}`: parameter labels matching `individual`
"""
struct NyblomTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    individual::Vector{T}
    joint::T
    k::Int
    cv_individual::T
    cv_joint::T
    param_names::Vector{String}
end

StatsAPI.dof(r::NyblomTestResult) = r.k

function Base.show(io::IO, r::NyblomTestResult{T}) where {T}
    data = Matrix{Any}(undef, r.k, 3)
    for i in 1:r.k
        data[i, 1] = r.param_names[i]
        data[i, 2] = _fmt(r.individual[i])
        data[i, 3] = isfinite(r.individual[i]) && r.individual[i] > r.cv_individual ? "Reject (5%)" : "Do not reject"
    end
    _pretty_table(io, data;
        title = "Nyblom–Hansen Parameter Stability Test (Joint L_C = $(_fmt(r.joint)), 5% CV = $(_fmt(r.cv_joint)))",
        column_labels = ["Parameter", "L_i", "5% Decision (CV=$(_fmt(r.cv_individual)))"],
        alignment = [:l, :r, :l])
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", r::NyblomTestResult) = show(io, r)
report(r::NyblomTestResult) = show(stdout, r)
report(io::IO, r::NyblomTestResult) = show(io, r)

"""
    test_sign_bias(z_or_model) -> SignBiasTestResult

Engle & Ng (1993) sign-bias and size-bias diagnostic for asymmetry left in a
fitted volatility model. Regresses the squared standardized residuals `ẑ²ₜ` on a
constant and three asymmetry regressors built from the lagged standardized shock
`ẑₜ₋₁`:

    ẑ²ₜ = b₀ + b₁ S⁻ₜ₋₁ + b₂ S⁻ₜ₋₁ ẑₜ₋₁ + b₃ S⁺ₜ₋₁ ẑₜ₋₁ + uₜ

where `S⁻ₜ₋₁ = 1(ẑₜ₋₁ < 0)`, `S⁺ₜ₋₁ = 1 − S⁻ₜ₋₁`. `b₁` is the **sign bias**, `b₂`
the **negative size bias**, `b₃` the **positive size bias**. The joint test
statistic is `(n−1)·R² ~ χ²(3)` under H₀ (no remaining asymmetry). Individual
`t`-statistics use the OLS covariance.

# Arguments
- `z_or_model`: standardized-residual vector, or any `AbstractVolatilityModel`
  (including `SVModel`, `ARCHModel`, `GARCHModel`, `FIGARCHModel`, `GARCHMIDASModel`).

# Returns
[`SignBiasTestResult{T}`](@ref) (`<: StatsAPI.HypothesisTest`).

# References
- Engle & Ng (1993). *Journal of Finance* 48(5), 1749–1778.
"""
function test_sign_bias(z::AbstractVector{T}) where {T<:AbstractFloat}
    _validate_data(z, "z")
    n = length(z)
    n < 10 && throw(ArgumentError("Need at least 10 observations for sign-bias test"))
    zsq = z .^ 2
    y = zsq[2:n]
    zlag = z[1:n-1]
    neff = n - 1
    Sneg = T.(zlag .< zero(T))
    Spos = one(T) .- Sneg
    X = hcat(ones(T, neff), Sneg, Sneg .* zlag, Spos .* zlag)

    XtX_inv = robust_inv(X' * X)
    b = XtX_inv * (X' * y)
    resid = y .- X * b
    ss_res = sum(abs2, resid)
    ss_tot = sum(abs2, y .- mean(y))
    r2 = ss_tot <= floatmin(T) ? zero(T) : clamp(one(T) - ss_res / ss_tot, zero(T), one(T))

    joint = max(T(neff) * r2, zero(T))
    pj = one(T) - cdf(Chisq(3), joint)

    kX = size(X, 2)
    sigma2 = max(ss_res / (neff - kX), zero(T))
    V = sigma2 * XtX_inv
    se = sqrt.(max.(diag(V), zero(T)))
    tdist = TDist(neff - kX)
    tstat = Vector{T}(undef, kX)
    pind = Vector{T}(undef, kX)
    for i in 1:kX
        if se[i] > floatmin(T)
            tstat[i] = b[i] / se[i]
            pind[i] = T(2 * (one(T) - cdf(tdist, abs(tstat[i]))))
        else
            tstat[i] = zero(T)
            pind[i] = one(T)
        end
    end

    SignBiasTestResult{T}(b[2], tstat[2], pind[2],
                          tstat[3], pind[3],
                          tstat[4], pind[4],
                          joint, pj, 3)
end

test_sign_bias(m::AbstractVolatilityModel) = test_sign_bias(m.standardized_residuals)
test_sign_bias(z::AbstractVector) = test_sign_bias(Float64.(z))

# =============================================================================
# Nyblom (1989) / Hansen (1992) parameter-stability test
# =============================================================================

# Hansen (1992, JBES) Table 1 asymptotic 5% critical values for the joint L_C
# statistic, indexed by the number of parameters (1..20).
const _NYBLOM_JOINT_CV5 = (0.470, 0.749, 1.01, 1.24, 1.47, 1.68, 1.90, 2.11, 2.32,
                           2.54, 2.75, 2.96, 3.15, 3.34, 3.54, 3.75, 3.95, 4.14,
                           4.33, 4.52)
function _nyblom_joint_cv5(k::Int)
    if k > length(_NYBLOM_JOINT_CV5)
        @warn "test_nyblom: joint parameter count k=$k exceeds Hansen (1992) Table 1 maximum ($(length(_NYBLOM_JOINT_CV5))); clamping critical value to k=$(length(_NYBLOM_JOINT_CV5))."
    end
    return _NYBLOM_JOINT_CV5[clamp(k, 1, length(_NYBLOM_JOINT_CV5))]
end

# Per-observation score matrix (n×k) at the MLE, in each model's free transform space.
# Clamp zero/boundary lags at sqrt(floatmin(T)) before log/logit so ForwardDiff scores stay
# normal (non-subnormal) and scale cleanly under column normalization in `test_nyblom`.
function _volatility_nyblom_scores(m::ARCHModel{T}) where {T}
    lo = sqrt(floatmin(T))
    free = vcat(m.mu, log(max(m.omega, lo)), log.(max.(m.alpha, lo)))
    ForwardDiff.jacobian(θ -> _arch_loglik_contribs(θ, m.y, m.q), free)
end
function _volatility_nyblom_scores(m::GARCHModel{T}) where {T}
    lo = sqrt(floatmin(T))
    free = vcat(m.mu, log(max(m.omega, lo)),
                log.(max.(m.alpha, lo)), log.(max.(m.beta, lo)))
    m.dist === :normal || (free = vcat(free, _vol_shape_inverse(m.shape, m.dist)))
    ForwardDiff.jacobian(θ -> _garch_loglik_contribs(θ, m.y, m.p, m.q; dist=m.dist), free)
end
function _volatility_nyblom_scores(m::EGARCHModel)
    free = vcat(m.mu, m.omega, m.alpha, m.gamma, m.beta)
    m.dist === :normal || (free = vcat(free, _vol_shape_inverse(m.shape, m.dist)))
    ForwardDiff.jacobian(θ -> _egarch_loglik_contribs(θ, m.y, m.p, m.q; dist=m.dist), free)
end
function _volatility_nyblom_scores(m::GJRGARCHModel{T}) where {T}
    lo = sqrt(floatmin(T))
    free = vcat(m.mu, log(max(m.omega, lo)),
                log.(max.(m.alpha, lo)), m.gamma, log.(max.(m.beta, lo)))
    m.dist === :normal || (free = vcat(free, _vol_shape_inverse(m.shape, m.dist)))
    ForwardDiff.jacobian(θ -> _gjr_loglik_contribs(θ, m.y, m.p, m.q; dist=m.dist), free)
end
function _volatility_nyblom_scores(m::IGARCHModel)
    free = _igarch_reconstruct_free(m)
    ForwardDiff.jacobian(θ -> _igarch_loglik_contribs(θ, m.y, m.p, m.q), free)
end
function _volatility_nyblom_scores(m::CGARCHModel)
    free = _cgarch_reconstruct_free(m)
    ForwardDiff.jacobian(θ -> _cgarch_loglik_contribs(θ, m.y), free)
end
function _volatility_nyblom_scores(m::APARCHModel)
    lay = _APARCHLayout(m.q, m.p,
        m.fixed_delta ? Float64(m.delta) : nothing,
        m.fixed_gamma ? Float64(m.gamma[1]) : nothing)
    free = _aparch_reconstruct_free(m, lay)
    ForwardDiff.jacobian(θ -> _aparch_loglik_contribs(θ, m.y, lay), free)
end
function _volatility_nyblom_scores(m::FIGARCHModel{T}) where {T}
    lo, hi = sqrt(floatmin(T)), one(T) - eps(T)
    free = vcat(m.mu, log(max(m.omega, lo)),
                _logit.(clamp.(m.phi, lo, hi)), _logit.(clamp.(m.beta, lo, hi)),
                _logit(clamp(m.d, lo, hi)))
    _fd_jacobian(θ -> _figarch_loglik_contribs(θ, m.y, m.p, m.q, m.truncation), free)
end
function _volatility_nyblom_scores(m::FIEGARCHModel{T}) where {T}
    lo, hi = sqrt(floatmin(T)), one(T) - eps(T)
    free = vcat(m.mu, m.omega, m.theta, m.gamma,
                _logit.(clamp.(m.phi, lo, hi)), _logit.(clamp.(m.beta, lo, hi)),
                _logit(clamp(T(2) * m.d, lo, hi)))
    _fd_jacobian(θ -> _fiegarch_loglik_contribs(θ, m.y, m.p, m.q, m.truncation), free)
end
function _volatility_nyblom_scores(m::GARCHMIDASModel{T}) where {T}
    Z, ret_idx, _ = _garch_midas_design(Vector{Float64}(m.y), Vector{Float64}(m.x_lf),
                                         m.K, m.m, m.rv, m.span)
    r_ret = Vector{Float64}(m.y[ret_idx])
    lo = sqrt(floatmin(T))
    free = [m.mu, log(max(m.alpha, lo)), log(max(m.beta, lo)),
            m.m_const, m.theta, log(max(m.w - one(T), lo))]
    ForwardDiff.jacobian(θ -> _garch_midas_loglik_contribs(θ, r_ret, Z, m.K), free)
end

"""
    test_nyblom(m::AbstractVolatilityModel) -> NyblomTestResult

Nyblom (1989) / Hansen (1992) test for parameter stability of a fitted volatility
model against the alternative that parameters follow a martingale (random-walk)
process. Using the per-observation score matrix `sₜ = ∇_θ ℓₜ` evaluated at the MLE
(in the model's free transform space):

    Lᵢ = (1/n) Σₜ (Σ_{j≤t} s̃_{j,i})² / Vᵢᵢ ,   L_C = (1/n) Σₜ Ŝₜ' V⁻¹ Ŝₜ

with `s̃` the centered scores, `Ŝₜ = Σ_{j≤t} s̃ⱼ` the cumulative score, and
`V = Σₜ s̃ₜ s̃ₜ'`. Large `Lᵢ`/`L_C` reject stability. Critical values are the
Hansen (1992) asymptotic values (individual 5% ≈ 0.470; joint from the Table 1
`L_C` column, indexed by the number of parameters).

# Returns
[`NyblomTestResult{T}`](@ref) (`<: StatsAPI.HypothesisTest`).

# References
- Nyblom (1989). *Journal of the American Statistical Association* 84(405), 223–230.
- Hansen (1992). *Journal of Business & Economic Statistics* 10(3), 321–335.
"""
function test_nyblom(m::AbstractVolatilityModel)
    T = eltype(m.y)
    S = _volatility_nyblom_scores(m)::Matrix
    S = Matrix{T}(S)
    n, k = size(S)
    Sc = S .- (sum(S, dims=1) ./ n)         # center the scores
    # Column-normalize scores by Euclidean norm (using scaled `norm`, immune to underflow
    # when boundary parameters like α = 0 rescale log-space scores by sqrt(floatmin)).
    # Both Lᵢ and L_C are strictly invariant to positive column rescaling D:
    #   S̃_t' (S̃'S̃)⁻¹ S̃_t = (D⁻¹S̃_t)' (U'U)⁻¹ (D⁻¹S̃_t).
    col_norms = T[norm(@view Sc[:, i]) for i in 1:k]
    U = zeros(T, n, k)
    active = Int[]
    for i in 1:k
        ni = col_norms[i]
        if isfinite(ni) && ni > zero(T)
            @views U[:, i] .= Sc[:, i] ./ ni
            push!(active, i)
        end
    end
    cumU = cumsum(U, dims=1)                 # n×k normalized cumulative scores

    Li = Vector{T}(undef, k)
    for i in 1:k
        Li[i] = (isfinite(col_norms[i]) && col_norms[i] > zero(T)) ?
                sum(abs2, @view cumU[:, i]) / T(n) : zero(T)
    end

    Lc = zero(T)
    if !isempty(active)
        U_act = @view U[:, active]
        R = Matrix{T}(U_act' * U_act)
        Rinv = _hessian_cov_inv(R)
        cum_act = @view cumU[:, active]
        @inbounds for t in 1:n
            ct = @view cum_act[t, :]
            Lc += dot(ct, Rinv * ct)
        end
        Lc /= T(n)
    end

    param_names = _volatility_param_names(m)
    NyblomTestResult{T}(Li, Lc, k, T(0.470), T(_nyblom_joint_cv5(k)), param_names)
end

# Free-space parameter labels (match the score-matrix column order).
_volatility_param_names(m::ARCHModel) =
    vcat("μ", "ω", ["α$i" for i in 1:m.q])
function _volatility_param_names(m::GARCHModel)
    v = vcat("μ", "ω", ["α$i" for i in 1:m.q], ["β$j" for j in 1:m.p])
    m.dist === :normal || push!(v, m.dist === :student_t ? "ν" : "κ")
    return v
end
function _volatility_param_names(m::EGARCHModel)
    v = vcat("μ", "ω", ["α$i" for i in 1:m.q], ["γ$i" for i in 1:m.q], ["β$j" for j in 1:m.p])
    m.dist === :normal || push!(v, m.dist === :student_t ? "ν" : "κ")
    return v
end
function _volatility_param_names(m::GJRGARCHModel)
    v = vcat("μ", "ω", ["α$i" for i in 1:m.q], ["γ$i" for i in 1:m.q], ["β$j" for j in 1:m.p])
    m.dist === :normal || push!(v, m.dist === :student_t ? "ν" : "κ")
    return v
end
_volatility_param_names(m::IGARCHModel) =
    vcat("μ", "ω", ["w$i" for i in 1:(m.q + m.p - 1)])
_volatility_param_names(::CGARCHModel) = ["μ", "ω", "ρ", "φ", "α", "β"]
function _volatility_param_names(m::APARCHModel)
    v = ["μ", "ω"]
    append!(v, ["α$i" for i in 1:m.q])
    m.fixed_gamma || append!(v, ["γ$i" for i in 1:m.q])
    append!(v, ["β$j" for j in 1:m.p])
    m.fixed_delta || push!(v, "δ")
    v
end
_volatility_param_names(m::FIGARCHModel) =
    vcat("μ", "ω", ["φ$i" for i in 1:m.q], ["β$j" for j in 1:m.p], "d")
_volatility_param_names(m::FIEGARCHModel) =
    vcat("μ", "ω", "θ", "γ", ["φ$i" for i in 1:m.q], ["β$j" for j in 1:m.p], "d")
_volatility_param_names(::GARCHMIDASModel) = ["μ", "α", "β", "m", "θ", "w"]
