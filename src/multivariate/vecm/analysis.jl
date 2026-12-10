# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
IRF, FEVD, and Historical Decomposition dispatch for VECM via VAR conversion.

Cholesky, sign, narrative, and statistical methods route through `to_var()`.
`method=:svec` and `method=:long_run` go through [`identify_svec`](@ref)
(KPSW permanent/transitory identification).
"""

const _SVEC_IDENT_KW = (:long_run_zeros, :short_run_zeros, :pattern,
                        :n_starts, :max_iter, :rng)

function _vecm_svec_ident_kwargs(kwargs)
    Pair{Symbol,Any}[k => kwargs[k] for k in _SVEC_IDENT_KW if haskey(kwargs, k)]
end

function _filter_shock_names(kwargs)
    return pairs(NamedTuple(k => v for (k, v) in pairs(kwargs) if k !== :shock_names))
end

function _vecm_svec_Q(vecm::VECMModel{T}; kwargs...) where {T}
    return identify_svec(vecm; _vecm_svec_ident_kwargs(kwargs)...).Q
end

function _vecm_reject_svec_ci(kwargs, method::Symbol)
    ci = get(kwargs, :ci_method, :none)
    if ci === :bootstrap || ci === :theoretical
        throw(ArgumentError(
            "ci_method=:$ci is not supported for VECM method=:$method: " *
            "bands would reuse a frozen SVEC rotation rather than re-identifying " *
            "each draw. Point IRFs with ci_method=:none remain available."))
    end
    nothing
end

"""
    irf(vecm::VECMModel, horizon; method=:cholesky, kwargs...) -> ImpulseResponse

Compute IRFs for a VECM. Cholesky, sign, narrative, and statistical methods
convert to the levels VAR. `method=:svec` and `method=:long_run` use
[`identify_svec`](@ref); levels IRFs of permanent shocks converge to the
corresponding column of ``Ξ B_0``. `ci_method=:bootstrap` and
`ci_method=:theoretical` throw `ArgumentError` on those methods: the levels-VAR
resampler would inject a frozen SVEC rotation into every draw.
"""
function irf(
    vecm::VECMModel{T}, horizon::Int; method::Symbol=:cholesky, kwargs...,
) where {T}
    if method === :svec || method === :long_run
        _vecm_reject_svec_ci(kwargs, method)
        Q = _vecm_svec_Q(vecm; kwargs...)
        snames = get(
            kwargs, :shock_names,
            _svec_default_shock_names(nvars(vecm) - vecm.rank, vecm.rank),
        )
        other_kw = _filter_shock_names(kwargs)
        return irf(
            to_var(vecm), horizon; method=:svec, _svec_Q=Q,
            shock_names=snames, other_kw...,
        )
    end
    return irf(to_var(vecm), horizon; method=method, kwargs...)
end

"""
    fevd(vecm::VECMModel, horizon; method=:cholesky, kwargs...) -> FEVD

Compute FEVD for a VECM by converting to VAR representation.
`method=:svec` and `method=:long_run` use [`identify_svec`](@ref).
"""
function fevd(
    vecm::VECMModel{T}, horizon::Int; method::Symbol=:cholesky, kwargs...,
) where {T}
    if method === :svec || method === :long_run
        Q = _vecm_svec_Q(vecm; kwargs...)
        snames = get(
            kwargs, :shock_names,
            _svec_default_shock_names(nvars(vecm) - vecm.rank, vecm.rank),
        )
        other_kw = _filter_shock_names(kwargs)
        return fevd(
            to_var(vecm), horizon; method=:svec, _svec_Q=Q,
            shock_names=snames, other_kw...,
        )
    end
    return fevd(to_var(vecm), horizon; method=method, kwargs...)
end

"""
    historical_decomposition(vecm::VECMModel, horizon; method=:cholesky, kwargs...) ->
        HistoricalDecomposition

Compute historical decomposition for a VECM by converting to VAR representation.
`method=:svec` and `method=:long_run` use [`identify_svec`](@ref).
"""
function historical_decomposition(
    vecm::VECMModel{T}, horizon::Int=effective_nobs(vecm);
    method::Symbol=:cholesky, kwargs...,
) where {T}
    if method === :svec || method === :long_run
        Q = _vecm_svec_Q(vecm; kwargs...)
        snames = get(
            kwargs, :shock_names,
            _svec_default_shock_names(nvars(vecm) - vecm.rank, vecm.rank),
        )
        other_kw = _filter_shock_names(kwargs)
        return historical_decomposition(
            to_var(vecm), horizon; method=:svec, _svec_Q=Q,
            shock_names=snames, other_kw...,
        )
    end
    return historical_decomposition(to_var(vecm), horizon; method=method, kwargs...)
end

"""
    irf(svec::SVECResult, horizon::Int; kwargs...) -> ImpulseResponse

Compute IRFs directly from a [`SVECResult`](@ref).
"""
function irf(svec::SVECResult, horizon::Int; kwargs...)
    snames = get(kwargs, :shock_names, svec.shock_names)
    other_kw = _filter_shock_names(kwargs)
    return irf(
        to_var(svec.vecm), horizon; method=:svec, _svec_Q=svec.Q,
        shock_names=snames, other_kw...,
    )
end

"""
    fevd(svec::SVECResult, horizon::Int; kwargs...) -> FEVD

Compute FEVD directly from a [`SVECResult`](@ref).
"""
function fevd(svec::SVECResult, horizon::Int; kwargs...)
    snames = get(kwargs, :shock_names, svec.shock_names)
    other_kw = _filter_shock_names(kwargs)
    return fevd(
        to_var(svec.vecm), horizon; method=:svec, _svec_Q=svec.Q,
        shock_names=snames, other_kw...,
    )
end

"""
    historical_decomposition(svec::SVECResult, horizon; kwargs...) ->
        HistoricalDecomposition

Compute historical decomposition directly from a [`SVECResult`](@ref).
"""
function historical_decomposition(
    svec::SVECResult, horizon::Int=effective_nobs(svec.vecm); kwargs...,
)
    snames = get(kwargs, :shock_names, svec.shock_names)
    other_kw = _filter_shock_names(kwargs)
    return historical_decomposition(
        to_var(svec.vecm), horizon; method=:svec, _svec_Q=svec.Q,
        shock_names=snames, other_kw...,
    )
end

# =============================================================================
# VECM restriction testing — Johansen LR on the cointegrating structure
# (EV-38 / #446). References: Johansen (1991, 1995); Johansen & Juselius (1990).
# =============================================================================


"""
    _grr_eigen(Saa, Sab, Sbb) -> (values, vectors)

Solve the generalized reduced-rank eigenproblem `|λ Saa − Sab Sbb⁻¹ Sba| = 0`
(with `Sba = Sab'`) by whitening `Saa` with a `safe_cholesky` factor and solving
the resulting symmetric eigenproblem. Returns real eigenvalues sorted descending
(clamped to `[0, 1)`) and their eigenvectors expressed in the `Saa` coordinate
system. Imaginary parts are numerically zero for the correct pencil.
"""
function _grr_eigen(Saa::AbstractMatrix{T}, Sab::AbstractMatrix{T},
                    Sbb::AbstractMatrix{T}) where {T<:AbstractFloat}
    Sba = Matrix{T}(Sab')
    Mm = Sab * (robust_inv(Sbb) * Sba)
    Mm = (Mm + Mm') / 2
    L = safe_cholesky(Matrix{T}(Saa); silent=true)   # Saa ≈ L L'
    Linv = robust_inv(Matrix{T}(L))
    W = Linv * Mm * Linv'
    W = (W + W') / 2
    e = eigen(Symmetric(W))
    idx = sortperm(e.values, rev=true)
    vals = clamp.(e.values[idx], zero(T), one(T) - eps(T))
    vecs = Matrix{T}(Linv' * e.vectors[:, idx])       # back to Saa-space
    (vals, vecs)
end

# Phillips normalization: first r rows form the identity (matches estimate_vecm).
_phillips_normalize(B::AbstractMatrix{T}, r::Int) where {T} = B * robust_inv(Matrix{T}(B[1:r, :]))

# LR statistic  T Σ_{i=1}^r ln[(1−λ*_i)/(1−λ_i)]  (paired descending; clamped ≥ 0).
function _vecm_lr(lamstar::AbstractVector{T}, lam::AbstractVector{T}, r::Int, Teff::Int) where {T}
    s = sum(log((one(T) - lamstar[i]) / (one(T) - lam[i])) for i in 1:r)
    max(T(Teff) * s, zero(T))
end

function _chisq_pvalue(lr::T, df::Int) where {T<:AbstractFloat}
    df <= 0 && return one(T)
    T(ccdf(Chisq(df), max(Float64(lr), 0.0)))
end

# Unrestricted reduced-rank eigenvalues/β-vectors and the moment matrices.
function _vecm_unrestricted_eigen(m::VECMModel{T}) where {T}
    mom = _johansen_moments(m)
    S10 = Matrix{T}(mom.S01')
    vals, vecs = _grr_eigen(mom.S11, S10, mom.S00)
    (vals, vecs, mom)
end

# Restricted eigenvalues for α = Aψ (β free) via the CONDITIONAL (partial-system)
# reduced-rank regression: the A_⊥ innovations A_⊥'R0 have no error-correction, so
# condition the A-block A'R0 (and R1) on them and solve the reduced-rank problem in
# the conditional moments. Closed-form and identical to the switching MLE.
function _alpha_restricted_eigen(mom, A::AbstractMatrix{T}, r::Int) where {T}
    R0 = mom.R0; R1 = mom.R1; Teff = mom.T_eff
    Aperp = nullspace(Matrix{T}(A'))                       # n × (n-a)
    if size(Aperp, 2) == 0                                 # a = n: no restriction
        S10 = Matrix{T}(mom.S01')
        vals, _ = _grr_eigen(mom.S11, S10, mom.S00)
        return vals
    end
    w = R0 * Aperp                                         # Teff × (n-a): A_⊥'R0
    Pw = w * (robust_inv(w'w) * w')
    R0a = (R0 * A) - Pw * (R0 * A)                         # Teff × a, conditioned
    R1e = R1 - Pw * R1                                     # Teff × n, conditioned
    Skk = (R0a'R0a) / Teff
    S1k = (R1e'R0a) / Teff                                 # n × a
    S11e = (R1e'R1e) / Teff
    vals, _ = _grr_eigen(S11e, S1k, Skk)                   # |λ S11.w − S1k Skk⁻¹ Sk1|
    vals
end

# Resolve variable references (Int / String / Symbol, or vectors thereof) to indices.
function _vecm_varindices(m::VECMModel, vars)
    vv = vars isa Union{AbstractVector,Tuple} ? collect(vars) : [vars]
    idx = Int[]
    for v in vv
        if v isa Integer
            push!(idx, Int(v))
        else
            name = String(v)
            j = findfirst(==(name), m.varnames)
            j === nothing && throw(ArgumentError("Variable '$name' not found. Available: $(m.varnames)"))
            push!(idx, j)
        end
    end
    idx
end

# Rebuild a VECMModel with β fixed to `beta_r`; α, Γ, μ, Σ re-estimated by OLS.
# If `alpha_basis` A is given, α is restricted to span(A) (projection) and the
# short-run/deterministic block is refit holding α fixed.
function _refit_vecm_beta(
    m::VECMModel{T},
    beta_r::AbstractMatrix{T};
    alpha_basis::Union{Nothing,AbstractMatrix{T}}=nothing,
    rho_r::Union{Nothing,AbstractVector{T}}=nothing,
) where {T}
    n = nvars(m); r = m.rank; p = m.p
    mom = _johansen_moments(m)
    Y_lag = mom.Y_lag; dY_lags = mom.dY_lags; dY_eff = mom.dY_eff; T_eff = mom.T_eff
    br = Matrix{T}(beta_r)
    case = mom.case

    local alpha::Matrix{T}
    local Gamma::Vector{Matrix{T}}
    local mu::Vector{T}
    local U::Matrix{T}

    if case == 2
        # Case 2: restricted constant
        rho = if rho_r !== nothing
            Vector{T}(rho_r)
        else
            zeros(T, r)
        end
        ecm = Y_lag * br + ones(T, T_eff) * rho'
        beta_aug = [br; rho']
        b_norm = beta_aug' * mom.S11 * beta_aug
        alpha_raw = mom.S01 * beta_aug * robust_inv(Matrix{T}(b_norm))
        if alpha_basis !== nothing
            A = Matrix{T}(alpha_basis)
            alpha = A * (robust_inv(A' * A) * (A' * alpha_raw))
        else
            alpha = Matrix{T}(alpha_raw)
        end
        mu = vec(alpha * rho)
        target = dY_eff - ecm * alpha'
        if size(dY_lags, 2) > 0
            Bsr = robust_inv(dY_lags' * dY_lags) * (dY_lags' * target)
            U = target - dY_lags * Bsr
            Gamma = Matrix{T}[]
            col = 1
            for _ in 1:(p-1)
                push!(Gamma, Matrix{T}(Bsr[col:col+n-1, :]'))
                col += n
            end
        else
            U = target
            Gamma = Matrix{T}[]
        end
    else
        ecm = Y_lag * br
        has_const = case ∈ (2, 3, 4, 5)
        has_trend = case ∈ (4, 5)

        Xsr = dY_lags
        if has_const
            Xsr = size(Xsr, 2) > 0 ? hcat(Xsr, ones(T, T_eff)) : ones(T, T_eff, 1)
        end
        has_trend && (Xsr = hcat(Xsr, T.(1:T_eff)))

        RHS = size(Xsr, 2) > 0 ? hcat(ecm, Xsr) : ecm
        B_full = robust_inv(RHS' * RHS) * (RHS' * dY_eff)
        alpha = Matrix{T}(B_full[1:r, :]')

        if alpha_basis !== nothing
            A = Matrix{T}(alpha_basis)
            alpha = A * (robust_inv(A' * A) * (A' * alpha))
            target = dY_eff - ecm * alpha'
            if size(Xsr, 2) > 0
                Bsr = robust_inv(Xsr' * Xsr) * (Xsr' * target)
                U = target - Xsr * Bsr
                Gamma, mu = _split_shortrun(Bsr, n, p, has_const)
            else
                U = target; Gamma = Matrix{T}[]; mu = zeros(T, n)
            end
        else
            U = dY_eff - RHS * B_full
            Bsr = size(Xsr, 2) > 0 ? B_full[r+1:end, :] : zeros(T, 0, n)
            Gamma, mu = _split_shortrun(Bsr, n, p, has_const)
        end
    end

    Pi = alpha * br'
    Sigma = (U' * U) / T_eff
    log_det = logdet_safe(Sigma)
    has_const = case ∈ (2, 3, 4, 5)
    has_trend = case ∈ (4, 5)
    k_total = r * n + n * n * (p - 1) + (has_const ? n : 0) + (has_trend ? n : 0)
    loglik = -T(T_eff * n / 2) * log(T(2π)) - T(T_eff / 2) * log_det - T(T_eff * n / 2)
    aic_val = log_det + 2 * k_total / T_eff
    bic_val = log_det + k_total * log(T_eff) / T_eff
    hqic_val = log_det + 2 * k_total * log(log(T_eff)) / T_eff

    return VECMModel{T}(
        m.Y, p, r, alpha, br, Pi, Gamma, mu, U, Sigma,
        aic_val, bic_val, hqic_val, loglik,
        m.deterministic, m.method, m.johansen_result, m.varnames,
    )
end

# Split a short-run+deterministic OLS coefficient block into (Γ list, μ).
function _split_shortrun(Bsr::AbstractMatrix{T}, n::Int, p::Int, has_const::Bool) where {T}
    Gamma = Matrix{T}[]
    c = 1
    for _ in 1:(p-1)
        push!(Gamma, Matrix{T}(Bsr[c:c+n-1, :]'))
        c += n
    end
    mu = has_const ? vec(Bsr[c, :]) : zeros(T, n)
    (Gamma, mu)
end

"""
    test_beta_restriction(m::VECMModel, H) -> VECMRestrictionTest

Johansen LR test that every cointegrating vector lies in a known space,
`β = Hφ`, where `H` is `p × s` (`p = nvars(m)`, `s ≥ r = cointegrating_rank(m)`).

The restricted eigenvalues `λ*_i` solve the transformed eigenproblem
`|λ H′S₁₁H − H′S₁₀ S₀₀⁻¹ S₀₁H| = 0`; the statistic is
`LR = T Σ_{i=1}^r ln[(1−λ*_i)/(1−λ_i)] ∼ χ²(df)` with **`df = r(p − s)`**.
The non-binding case `H = Iₚ` (`s = p`) returns `LR ≈ 0`, `df = 0`.

The returned test carries a re-estimated `restricted_model` whose `β` lies in
`span(H)`, ready for `irf`/`fevd`/`historical_decomposition`.
"""
function test_beta_restriction(m::VECMModel{T}, H::AbstractMatrix) where {T<:AbstractFloat}
    n = nvars(m)
    r = m.rank
    r >= 1 || throw(ArgumentError(
        "β restriction test requires cointegrating rank ≥ 1 (got r=$r)"
    ))
    Hc = Matrix{T}(H)
    size(Hc, 1) == n || throw(DimensionMismatch(
        "H must have $n rows (nvars), got $(size(Hc, 1))"
    ))
    s = size(Hc, 2)
    s >= r || throw(ArgumentError("H must have at least r=$r columns, got s=$s"))
    lam, _, mom = _vecm_unrestricted_eigen(m)
    S10 = Matrix{T}(mom.S01')

    is_augmented = size(mom.S11, 1) == n + 1
    Hstar = if is_augmented
        H_aug = zeros(T, n + 1, s + 1)
        H_aug[1:n, 1:s] .= Hc
        H_aug[n+1, s+1] = one(T)
        H_aug
    else
        Hc
    end

    lamstar, phivecs = _grr_eigen(Hstar' * mom.S11 * Hstar, Hstar' * S10, mom.S00)
    df = r * (n - s)
    lr = _vecm_lr(lamstar, lam, r, mom.T_eff)
    pval = _chisq_pvalue(lr, df)
    raw_beta = Hstar * phivecs[:, 1:r]
    norm_beta = raw_beta * robust_inv(Matrix{T}(raw_beta[1:r, :]))
    beta_r = Matrix{T}(norm_beta[1:n, :])
    rho_r = is_augmented ? vec(norm_beta[n+1, :]) : nothing
    rmodel = _refit_vecm_beta(m, beta_r; rho_r=rho_r)
    return VECMRestrictionTest{T}(
        :beta, lr, df, pval, r,
        "β = Hφ (restricted to span(H), s=$s)", beta_r, m.beta,
        lamstar[1:r], lam[1:r], true, rmodel,
    )
end

"""
    test_alpha_restriction(m::VECMModel, A) -> VECMRestrictionTest

Johansen LR test that all adjustment vectors lie in a known space, `α = Aψ`,
where `A` is `p × a` (`a ≥ r`). Solved on the dual reduced-rank device
`|λ A′S₀₀A − A′S₀₁ S₁₁⁻¹ S₁₀A| = 0`; `LR = T Σ_{i=1}^r ln[(1−λ*_i)/(1−λ_i)]
∼ χ²(df)` with **`df = r(p − a)`**.

The `restricted_model` keeps the (superconsistent) unrestricted `β` and projects
`α` onto `span(A)`.
"""
function test_alpha_restriction(m::VECMModel{T}, A::AbstractMatrix) where {T<:AbstractFloat}
    n = nvars(m)
    r = m.rank
    r >= 1 || throw(ArgumentError(
        "α restriction test requires cointegrating rank ≥ 1 (got r=$r)"
    ))
    Ac = Matrix{T}(A)
    size(Ac, 1) == n || throw(DimensionMismatch(
        "A must have $n rows (nvars), got $(size(Ac, 1))"
    ))
    a = size(Ac, 2)
    a >= r || throw(ArgumentError("A must have at least r=$r columns, got a=$a"))
    lam, betavecs, mom = _vecm_unrestricted_eigen(m)
    lamstar = _alpha_restricted_eigen(mom, Ac, r)
    df = r * (n - a)
    lr = _vecm_lr(lamstar, lam, r, mom.T_eff)
    pval = _chisq_pvalue(lr, df)

    is_augmented = size(mom.S11, 1) == n + 1
    rho_r = if is_augmented
        raw_beta = betavecs[:, 1:r]
        norm_beta = raw_beta * robust_inv(Matrix{T}(raw_beta[1:r, :]))
        vec(norm_beta[n+1, :])
    else
        nothing
    end
    rmodel = _refit_vecm_beta(m, m.beta; alpha_basis=Ac, rho_r=rho_r)
    return VECMRestrictionTest{T}(
        :alpha, lr, df, pval, r,
        "α = Aψ (restricted to span(A), a=$a)", m.beta, m.beta,
        lamstar[1:r], lam[1:r], true, rmodel,
    )
end

"""
    test_weak_exogeneity(m::VECMModel, vars) -> VECMRestrictionTest

Test weak exogeneity of the named `vars` (indices, names, or a vector thereof)
for the long-run parameters — the headline central-bank question, e.g. *is the
policy rate weakly exogenous for the cointegrating relations?* It is the leading
`α`-restriction special case in which the `α` rows of `vars` are zero; `A` selects
the complementary (error-correcting) rows. With `m = length(vars)`,
**`df = r·m`**.
"""
function test_weak_exogeneity(m::VECMModel{T}, vars) where {T<:AbstractFloat}
    n = nvars(m); r = m.rank
    r >= 1 || throw(ArgumentError("weak-exogeneity test requires cointegrating rank ≥ 1 (got r=$r)"))
    ex_idx = _vecm_varindices(m, vars)
    all(1 .<= ex_idx .<= n) || throw(ArgumentError("variable index out of range 1:$n"))
    keep = setdiff(1:n, ex_idx)                        # error-correcting rows
    isempty(keep) && throw(ArgumentError("cannot make all variables weakly exogenous"))
    A = zeros(T, n, length(keep))
    for (j, k) in enumerate(keep); A[k, j] = one(T); end
    base = test_alpha_restriction(m, A)
    labels = join([m.varnames[i] for i in ex_idx], ", ")
    VECMRestrictionTest{T}(:weak_exogeneity, base.lr_stat, base.df, base.pvalue, r,
        "Weak exogeneity of {$labels} (α rows = 0, df = r·m)",
        base.beta_restricted, base.beta_unrestricted,
        base.eigenvalues_restricted, base.eigenvalues_unrestricted,
        base.converged, base.restricted_model)
end

"""
    test_known_beta(m::VECMModel, b) -> VECMRestrictionTest

Johansen LR test of a fully specified cointegrating space `β = b`, where `b` is
`p × r`. Uses the transformed eigenproblem with `H = b` (degenerate `s = r`
case); **`df = r(p − r)`**. Setting `b = m.beta` (the estimated β) returns
`LR ≈ 0`.
"""
function test_known_beta(m::VECMModel{T}, b::AbstractMatrix) where {T<:AbstractFloat}
    n = nvars(m)
    r = m.rank
    r >= 1 || throw(ArgumentError(
        "known-β test requires cointegrating rank ≥ 1 (got r=$r)"
    ))
    bc = Matrix{T}(b)
    size(bc, 1) == n || throw(DimensionMismatch(
        "b must have $n rows (nvars), got $(size(bc, 1))"
    ))
    size(bc, 2) == r || throw(DimensionMismatch(
        "b must have exactly r=$r columns, got $(size(bc, 2))"
    ))
    lam, _, mom = _vecm_unrestricted_eigen(m)
    S10 = Matrix{T}(mom.S01')

    is_augmented = size(mom.S11, 1) == n + 1
    b_star = if is_augmented
        b_aug = zeros(T, n + 1, r + 1)
        b_aug[1:n, 1:r] .= bc
        b_aug[n+1, r+1] = one(T)
        b_aug
    else
        bc
    end

    lamstar, phivecs = _grr_eigen(b_star' * mom.S11 * b_star, b_star' * S10, mom.S00)
    df = r * (n - r)
    lr = _vecm_lr(lamstar, lam, r, mom.T_eff)
    pval = _chisq_pvalue(lr, df)
    beta_r = _phillips_normalize(bc, r)
    raw_beta = b_star * phivecs[:, 1:r]
    norm_beta = raw_beta * robust_inv(Matrix{T}(raw_beta[1:r, :]))
    rho_r = is_augmented ? vec(norm_beta[n+1, :]) : nothing
    rmodel = _refit_vecm_beta(m, beta_r; rho_r=rho_r)
    return VECMRestrictionTest{T}(
        :known_beta, lr, df, pval, r,
        "β = b (fully known cointegrating space)", beta_r, m.beta,
        lamstar[1:r], lam[1:r], true, rmodel,
    )
end

"""
    test_joint_restriction(m::VECMModel, H, A; max_iter=1000, tol=default_abstol(T)) -> VECMRestrictionTest

Joint LR test of ``\\beta = H \\phi`` **and** ``\\alpha = A \\psi``, estimated by the Johansen–Juselius
switching algorithm (alternating ``\\beta`` given ``\\alpha`` and ``\\alpha`` given ``\\beta`` until the restricted
log-likelihood change is below `tol`). The statistic compares the restricted and
unrestricted Gaussian log-likelihoods, ``\\text{LR} = T (\\ln|\\hat{\\Omega}_r| - \\ln|\\hat{\\Omega}_u|) \\sim \\chi^2(\\text{df})``
with ``\\text{df} = r(p - s) + r(p - a)``. Non-convergence within `max_iter` sets
`converged = false` and emits a warning.

# Arguments
- `m::VECMModel{T}`: Estimated VECM with cointegrating rank `r >= 1`.
- `H::AbstractMatrix`: `n × s` design matrix imposing linear restrictions on `beta` (`s >= r`).
- `A::AbstractMatrix`: `n × a` design matrix imposing linear restrictions on `alpha` (`a >= r`).

# Keyword Arguments
- `max_iter::Int=1000`: Maximum Johansen–Juselius switching iterations.
- `tol::Real=default_abstol(T)`: Log-likelihood convergence tolerance.

# Returns
- `VECMRestrictionTest{T}`: Likelihood-ratio test statistic, degrees of freedom, p-value, restricted estimates, and convergence flag.
"""
function test_joint_restriction(
    m::VECMModel{T},
    H::AbstractMatrix,
    A::AbstractMatrix;
    max_iter::Int=1000,
    tol::Real=default_abstol(T),
) where {T<:AbstractFloat}
    n = nvars(m)
    r = m.rank
    r >= 1 || throw(ArgumentError(
        "joint restriction test requires cointegrating rank ≥ 1 (got r=$r)"
    ))
    Hc = Matrix{T}(H)
    Ac = Matrix{T}(A)
    size(Hc, 1) == n || throw(DimensionMismatch(
        "H must have $n rows, got $(size(Hc, 1))"
    ))
    size(Ac, 1) == n || throw(DimensionMismatch(
        "A must have $n rows, got $(size(Ac, 1))"
    ))
    s = size(Hc, 2)
    a = size(Ac, 2)
    (s >= r && a >= r) || throw(ArgumentError(
        "need s ≥ r and a ≥ r (got s=$s, a=$a, r=$r)"
    ))

    lam, betavecs, mom = _vecm_unrestricted_eigen(m)
    S00 = mom.S00
    S11 = mom.S11
    S01 = mom.S01
    S10 = Matrix{T}(S01')
    Teff = mom.T_eff
    logdet_u = logdet_safe(S00) + sum(log(one(T) - lam[i]) for i in 1:r)

    is_augmented = size(mom.S11, 1) == n + 1
    Hstar = if is_augmented
        H_aug = zeros(T, n + 1, s + 1)
        H_aug[1:n, 1:s] .= Hc
        H_aug[n+1, s+1] = one(T)
        H_aug
    else
        Hc
    end
    s_star = size(Hstar, 2)

    # initialize β by projecting the unrestricted β onto span(Hstar)
    beta = _phillips_normalize(
        Hstar * (robust_inv(Hstar' * Hstar) * (Hstar' * betavecs[:, 1:r])),
        r,
    )
    Omega = Matrix{T}(S00)
    ll_prev = T(-Inf)
    converged = false
    local alpha = zeros(T, n, r)

    for _ in 1:max_iter
        # α = Aψ given (β, Ω)
        Oi = robust_inv(Omega)
        bSb = beta' * S11 * beta
        rhs_a = Ac' * Oi * (S01 * beta)
        psi = reshape(
            robust_inv(kron(bSb, Ac' * Oi * Ac)) * vec(rhs_a),
            a,
            r,
        )
        alpha = Ac * psi
        Omega = S00 - alpha * (beta' * S10) - (S01 * beta) * alpha' + alpha * bSb * alpha'
        Omega = (Omega + Omega') / 2

        # β = Hφ given (α, Ω)
        Oi = robust_inv(Omega)
        aOa = alpha' * Oi * alpha
        rhs_b = Hstar' * S10 * Oi * alpha
        phi = reshape(
            robust_inv(kron(aOa, Hstar' * S11 * Hstar)) * vec(rhs_b),
            s_star,
            r,
        )
        beta = _phillips_normalize(Hstar * phi, r)

        bSb = beta' * S11 * beta
        Omega = S00 - alpha * (beta' * S10) - (S01 * beta) * alpha' + alpha * bSb * alpha'
        Omega = (Omega + Omega') / 2
        ll = -logdet_safe(Omega)
        if abs(ll - ll_prev) < tol
            converged = true
            break
        end
        ll_prev = ll
    end
    converged || @warn "test_joint_restriction: switching algorithm did not " *
        "converge in $max_iter iterations"

    lr = max(T(Teff) * (logdet_safe(Omega) - logdet_u), zero(T))
    df = r * (n - s) + r * (n - a)
    pval = _chisq_pvalue(lr, df)
    beta_norm = _phillips_normalize(beta, r)
    beta_r = Matrix{T}(beta_norm[1:n, :])
    rho_r = is_augmented ? vec(beta_norm[n+1, :]) : nothing
    rmodel = _refit_vecm_beta(m, beta_r; alpha_basis=Ac, rho_r=rho_r)
    return VECMRestrictionTest{T}(
        :joint, lr, df, pval, r,
        "Joint β=Hφ (s=$s), α=Aψ (a=$a) via switching", beta_r, m.beta,
        T[], lam[1:r], converged, rmodel,
    )
end
