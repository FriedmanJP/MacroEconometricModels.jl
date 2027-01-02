# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Seemingly-unrelated regressions (SUR) via feasible GLS (Zellner 1962), with
optional iteration to the Gaussian MLE and linear cross-equation restrictions.
"""


# =============================================================================
# Shared system-GLS building blocks (reused by SUR and 3SLS)
# =============================================================================

"""
    _normalize_eqs(eqs) -> (ys, Xs, varnames)

Validate a vector of `(y, X)` (or `(y, X, names)`) equation tuples and convert to
concrete `Vector{Vector{T}}` / `Vector{Matrix{T}}`. Every equation must share the
same number of observations `T` (SUR/3SLS require a balanced panel of equations).
"""
function _normalize_eqs(eqs::AbstractVector)
    isempty(eqs) && throw(ArgumentError("eqs must contain at least one equation"))
    M = length(eqs)
    ys = Vector{Vector{Float64}}(undef, M)
    Xs = Vector{Matrix{Float64}}(undef, M)
    vns = Vector{Vector{String}}(undef, M)
    Tn = -1
    for (j, e) in enumerate(eqs)
        (e isa Tuple && (length(e) == 2 || length(e) == 3)) ||
            throw(ArgumentError("equation $j must be a (y, X) or (y, X, names) tuple"))
        y = Float64.(collect(e[1]))
        X = Matrix{Float64}(e[2])
        _validate_data(y, "y (equation $j)")
        _validate_data(X, "X (equation $j)")
        length(y) == size(X, 1) ||
            throw(ArgumentError("equation $j: length(y)=$(length(y)) ≠ rows(X)=$(size(X, 1))"))
        size(X, 1) > size(X, 2) ||
            throw(ArgumentError("equation $j requires T > k (got T=$(size(X, 1)), k=$(size(X, 2)))"))
        if Tn < 0
            Tn = length(y)
        else
            Tn == length(y) ||
                throw(ArgumentError("all equations must share the same T; equation $j has $(length(y)), expected $Tn"))
        end
        ys[j] = y
        Xs[j] = X
        vns[j] = if length(e) == 3
            names = String.(collect(e[3]))
            length(names) == size(X, 2) ||
                throw(ArgumentError("equation $j: $(length(names)) names for $(size(X, 2)) regressors"))
            names
        else
            ["eq$(j)_x$(i)" for i in 1:size(X, 2)]
        end
    end
    (ys, Xs, vns)
end

"""
    _sigma_from_resids(resids, T) -> Σ̂

Residual cross-covariance with the classical Zellner divisor `T`:
`Σ̂_ij = ûᵢ'ûⱼ / T`. The divisor is a common scalar across all `(i,j)`, so the SUR/3SLS
*point estimates* are invariant to it; only the reported `Σ̂` and standard errors scale.
"""
function _sigma_from_resids(resids::Vector{Vector{T}}, Tn::Int) where {T<:AbstractFloat}
    M = length(resids)
    S = Matrix{T}(undef, M, M)
    @inbounds for i in 1:M, j in i:M
        s = dot(resids[i], resids[j]) / T(Tn)
        S[i, j] = s
        S[j, i] = s
    end
    S
end

"""
    _gls_normal_eqs(Ws, Xs, ys, Sigmainv) -> (A, rhs)

Assemble the system normal-equation blocks `A = W'(Σ̂⁻¹⊗I)X` and `rhs = W'(Σ̂⁻¹⊗I)y`
WITHOUT materializing the `MT×MT` Kronecker product: loop over the `M×M` equation blocks
and scale each cross-product `Wᵢ'Xⱼ` / `Wᵢ'yⱼ` by the scalar `Σ̂⁻¹_ij`. For SUR pass
`Ws = Xs`; for 3SLS pass the projected regressors `Ws = X̂s` (so `A = X̂'(Σ̂⁻¹⊗I)X̂`).
"""
function _gls_normal_eqs(Ws::Vector{Matrix{T}}, Xs::Vector{Matrix{T}},
                         ys::Vector{Vector{T}}, Sigmainv::Matrix{T}) where {T<:AbstractFloat}
    M = length(Xs)
    ks = [size(X, 2) for X in Xs]
    offs = cumsum(vcat(0, ks))            # block offsets; total K = offs[end]
    K = offs[end]
    A = zeros(T, K, K)
    rhs = zeros(T, K)
    @inbounds for i in 1:M
        ri = (offs[i] + 1):offs[i + 1]
        for j in 1:M
            cj = (offs[j] + 1):offs[j + 1]
            sij = Sigmainv[i, j]
            sij == zero(T) && continue
            A[ri, cj] .+= sij .* (Ws[i]' * Xs[j])
            rhs[ri] .+= sij .* (Ws[i]' * ys[j])
        end
    end
    (A, rhs)
end

"""
    _mcelroy_r2(resids, ys, Sigmainv) -> T

McElroy (1977) system R²: `1 − [û'(Σ̂⁻¹⊗I)û] / [ỹ'(Σ̂⁻¹⊗I)ỹ]`, where `ỹ` demeans each
equation's dependent variable. Both quadratic forms are evaluated block-wise.
"""
function _mcelroy_r2(resids::Vector{Vector{T}}, ys::Vector{Vector{T}},
                     Sigmainv::Matrix{T}) where {T<:AbstractFloat}
    M = length(resids)
    ytil = [y .- mean(y) for y in ys]
    num = zero(T)
    den = zero(T)
    @inbounds for i in 1:M, j in 1:M
        s = Sigmainv[i, j]
        num += s * dot(resids[i], resids[j])
        den += s * dot(ytil[i], ytil[j])
    end
    den <= zero(T) && return T(NaN)
    one(T) - num / den
end

"""
    _split_beta(beta, Xs) -> Vector{Vector{T}}

Split a stacked coefficient vector into per-equation blocks by regressor count.
"""
function _split_beta(beta::Vector{T}, Xs::Vector{Matrix{T}}) where {T<:AbstractFloat}
    ks = [size(X, 2) for X in Xs]
    offs = cumsum(vcat(0, ks))
    [beta[(offs[j] + 1):offs[j + 1]] for j in eachindex(Xs)]
end

# =============================================================================
# SUR estimation
# =============================================================================

"""
    estimate_sur(eqs; iterate=false, tol=default_abstol(Float64), max_iter=100,
                 restrict=nothing, eqnames=nothing, collinearity=:omit) -> SURModel

Estimate a seemingly-unrelated regressions system (Zellner 1962) by feasible GLS.

# Arguments
- `eqs::Vector{<:Tuple}` — one `(y, X)` (or `(y, X, names)`) tuple per equation. Each `X`
  must include its own intercept column if wanted; all equations must share the same `T`.

# Keyword Arguments
- `iterate::Bool=false` — if `true`, alternate between updating `Σ̂` from the current FGLS
  residuals and re-estimating `β̂` until `max|Δβ| < tol`, which converges to the Gaussian MLE
  (iterated FGLS ≡ SUR/FIML for the linear system; Oberhofer & Kmenta 1974).
- `tol::Real=default_abstol(Float64)` — convergence tolerance for iterated SUR.
- `max_iter::Int=100` — maximum number of iterated SUR updates.
- `restrict::Union{Nothing,Tuple{<:AbstractMatrix,<:AbstractVector}}=nothing` — linear
  cross-equation restriction `R·vec(B) = r` imposed via restricted GLS
  `β̂_R = β̂ + A R'(R A R')⁻¹(r − Rβ̂)`, `A = (X'(Σ̂⁻¹⊗I)X)⁻¹`. `R` has `q` rows and
  `K = Σ kᵢ` columns (`vec(B)` stacks the equations' coefficients in order).
- `eqnames::Union{Nothing,Vector{String}}=nothing` — equation labels.
- `collinearity::Symbol=:omit` — rank-deficiency handling per equation (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).

# Returns
`SURModel{T}` — per-equation `betas`/`ses`, the residual cross-covariance `Sigma`
(classical divisor `T`), the McElroy system R², the Gaussian log-likelihood, and the
iteration count.

# Estimator
Stacking `y = Xβ + u` with `X = blkdiag(X₁,…,X_M)` and `Cov(u) = Σ ⊗ I_T`,

    Σ̂_ij = ûᵢ'ûⱼ / T           (from equation-by-equation OLS residuals)
    β̂    = (X'(Σ̂⁻¹⊗I)X)⁻¹ X'(Σ̂⁻¹⊗I)y
    V̂(β̂) = (X'(Σ̂⁻¹⊗I)X)⁻¹

Identical regressors across equations ⇒ `β̂ = OLS` exactly (Kruskal 1968). The Kronecker
product is never materialized; the normal equations are assembled block-wise.

# Examples
```julia
pd = load_example(:grunfeld)          # 10-firm investment panel
ge = group_data(pd, "General Electric")
wh = group_data(pd, "Westinghouse")
Xge = hcat(ones(20), ge.data[:, 2], ge.data[:, 3])   # [1, value, capital]
Xwh = hcat(ones(20), wh.data[:, 2], wh.data[:, 3])
m = estimate_sur([(ge.data[:, 1], Xge, ["const", "value", "capital"]),
                  (wh.data[:, 1], Xwh, ["const", "value", "capital"])];
                 eqnames = ["GE", "Westinghouse"])
report(m)
```

# References
- Zellner, A. (1962). *Journal of the American Statistical Association* 57(298), 348-368.
- Kruskal, W. (1968). *Annals of Mathematical Statistics* 39(1), 70-75.
- Oberhofer, W. & Kmenta, J. (1974). *Econometrica* 42(3), 579-590.
- McElroy, M. B. (1977). *Journal of Econometrics* 6(3), 381-387.

!!! note "Scope"
    Full-information maximum likelihood (FIML) is not implemented as a separate joint
    optimizer; iterated FGLS reaches the same Gaussian MLE for the linear SUR system.
"""
function estimate_sur(eqs::AbstractVector; iterate::Bool=false, tol::Real=default_abstol(Float64),
                      max_iter::Int=100,
                      restrict::Union{Nothing,Tuple{<:AbstractMatrix,<:AbstractVector}}=nothing,
                      eqnames::Union{Nothing,AbstractVector}=nothing,
                      collinearity::Symbol=:omit)
    ys64, Xs64, vns = _normalize_eqs(eqs)
    T = Float64
    ys = Vector{Vector{T}}(ys64)
    Xs = Vector{Matrix{T}}(Xs64)
    M = length(Xs)
    Tn = length(ys[1])
    K = sum(size(X, 2) for X in Xs)

    enames = eqnames === nothing ? ["eq$(j)" for j in 1:M] : String.(collect(eqnames))
    length(enames) == M || throw(ArgumentError("eqnames must have length $M"))

    restricted = restrict !== nothing
    keep_masks = Vector{BitVector}(undef, M)
    Xs_eff = Vector{Matrix{T}}(undef, M)
    keep_global = Int[]
    g_off = 0
    for j in 1:M
        kj = size(Xs[j], 2)
        km_j, omit_j, cond_j = _resolve_collinearity(Xs[j], vns[j], collinearity;
                                                     caller="estimate_sur (eq $(enames[j]))")
        keep_masks[j] = km_j
        kidx_j = findall(km_j)
        isempty(kidx_j) && throw(SingularSystemError(
            "estimate_sur: equation $(enames[j]) has no linearly independent regressors.";
            cond=cond_j, collinear_vars=omit_j))
        if restricted && !all(km_j)
            throw(ArgumentError(
                "estimate_sur: equation $(enames[j]) contains collinear columns " *
                "($(join(omit_j, ", "))) while cross-equation restriction `restrict` is supplied; " *
                "remove redundant regressors or pass collinearity=:error."))
        end
        Xs_eff[j] = all(km_j) ? Xs[j] : Xs[j][:, kidx_j]
        append!(keep_global, g_off .+ kidx_j)
        g_off += kj
    end
    K_eff = length(keep_global)
    all_kept = (K_eff == K)

    # ---- Equation-by-equation OLS → starting β and Σ̂ ----
    # QR-based backslash (`X \ y`) is used for every point-estimate solve: it operates on the
    # design directly (condition κ(X)), never squaring it to κ(X)²=κ(X'X) as `inv(X'X)` would.
    # Grunfeld's raw-scale regressors give κ(X'X)≈1e8, which trips robust_inv's pinv fallback and
    # returns the wrong minimum-norm fit; the covariance inverse below relaxes rcond_tol so a
    # well-posed (merely large-scale) system is inverted rather than regularized.
    betas0 = [X \ y for (X, y) in zip(Xs_eff, ys)]
    resids = [ys[j] .- Xs_eff[j] * betas0[j] for j in 1:M]

    R = Matrix{T}(undef, 0, K)
    r = Vector{T}(undef, 0)
    if restricted
        R = Matrix{T}(restrict[1])
        r = Vector{T}(restrict[2])
        size(R, 2) == K || throw(ArgumentError(
            "restriction R must have $K columns (= total regressors); got $(size(R, 2))"))
        size(R, 1) == length(r) || throw(ArgumentError(
            "R has $(size(R, 1)) rows but r has length $(length(r))"))
    end

    beta_eff = vcat(betas0...)
    Sigma = _sigma_from_resids(resids, Tn)
    A_eff = Matrix{T}(undef, K_eff, K_eff)
    iters = 1
    converged = !iterate
    delta = T(Inf)
    eff_maxiter = max(max_iter, 1)
    for it in 1:eff_maxiter
        Sinv = Matrix{T}(robust_inv(Hermitian(Sigma); rcond_tol=eps(T)))
        Amat, rhs = _gls_normal_eqs(Xs_eff, Xs_eff, ys, Sinv)
        A_eff = Matrix{T}(robust_inv(Symmetric(Amat); rcond_tol=eps(T)))
        beta_new = A_eff * rhs
        if restricted
            RAR = Symmetric(R * A_eff * R')
            RARi = Matrix{T}(robust_inv(RAR; rcond_tol=eps(T)))
            beta_new = beta_new .+ A_eff * R' * (RARi * (r .- R * beta_new))
            # Restricted covariance: A − A R'(R A R')⁻¹ R A.
            A_eff = A_eff .- A_eff * R' * RARi * (R * A_eff)
            A_eff = T(0.5) .* (A_eff .+ A_eff')
        end
        betablk_eff = _split_beta(beta_new, Xs_eff)
        resids = [ys[j] .- Xs_eff[j] * betablk_eff[j] for j in 1:M]
        if !iterate
            beta_eff = beta_new
            iters = 1
            converged = true
            # Update Σ̂ from restricted residuals so det_sigma / loglik reflect Rβ = r.
            # (Unrestricted 1-step preserves the classical Zellner Stage-1 OLS Σ̂.)
            if restricted
                Sigma = _sigma_from_resids(resids, Tn)
            end
            break
        end
        delta = maximum(abs.(beta_new .- beta_eff))
        beta_eff = beta_new
        iters = it
        # Update Σ̂ for the next sweep (iterated FGLS → Gaussian MLE, restricted or unrestricted).
        Sigma = _sigma_from_resids(resids, Tn)
        if delta < tol
            converged = true
            break
        end
    end
    converged || _warn_nonconvergence("estimate_sur", iters, eff_maxiter; metric=delta)

    if all_kept
        beta = beta_eff
        A = A_eff
    else
        beta = zeros(T, K)
        beta[keep_global] .= beta_eff
        A = zeros(T, K, K)
        A[keep_global, keep_global] .= A_eff
    end
    betablk = _split_beta(beta, Xs)
    fitted = [Xs[j] * betablk[j] for j in 1:M]

    Sinv = Matrix{T}(robust_inv(Hermitian(Sigma); rcond_tol=eps(T)))
    ses = [_safe_diag_se(diag(A)[_block_range(Xs, j)]) for j in 1:M]
    det_sigma = det(Sigma)
    mcr2 = _mcelroy_r2(resids, ys, Sinv)
    # Exact Gaussian system log-likelihood at (β̂_FGLS, Σ̂):
    #   ℓ(β̂, Σ̂) = -(MT/2) ln(2π) - (T/2) ln|Σ̂| - (T/2) tr(Σ̂⁻¹ S_FGLS),
    # where S_FGLS = U(β̂)'U(β̂)/T. When Σ̂ = S_FGLS (iterated MLE / restricted),
    # tr(Σ̂⁻¹ S_FGLS) = M and this collapses to -(MT/2)(1 + ln 2π) - (T/2) ln|Σ̂|.
    S_fgls = _sigma_from_resids(resids, Tn)
    loglik = -T(M * Tn) / 2 * log(T(2π)) - T(Tn) / 2 * log(max(det_sigma, T(1e-300))) -
             T(Tn) / 2 * tr(Sinv * S_fgls)

    SURModel{T}(enames, vns, betablk, ses, A, Sigma, resids, fitted, Tn,
                det_sigma, mcr2, loglik, iters, iterate, restricted)
end

# Per-equation index range into the stacked coefficient vector.
function _block_range(Xs::Vector{Matrix{T}}, j::Int) where {T}
    ks = [size(X, 2) for X in Xs]
    offs = cumsum(vcat(0, ks))
    (offs[j] + 1):offs[j + 1]
end
