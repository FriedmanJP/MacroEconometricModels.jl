# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Three-stage least squares (3SLS) for simultaneous systems (Zellner & Theil 1962):
instrument-project every equation's regressors, then apply the SUR GLS step.
"""


"""
    estimate_3sls(eqs, Z; instruments=:common, eqnames=nothing, collinearity=:omit) -> ThreeSLSModel

Estimate a simultaneous system by three-stage least squares (Zellner & Theil 1962).

# Arguments
- `eqs::Vector{<:Tuple}` — one `(y, X)` (or `(y, X, names)`) tuple per equation. `X`
  contains the equation's own regressors (endogenous and included exogenous); include an
  intercept column if wanted. All equations must share the same `T`.
- `Z` — instruments. Either a single `AbstractMatrix` shared by every equation
  (`instruments=:common`, the default) or a `Vector{<:AbstractMatrix}` of per-equation
  instrument matrices (`instruments=:perequation`). Each instrument block must have at least
  as many columns as its equation's regressors (order condition).

# Keyword Arguments
- `instruments::Symbol=:common` — `:common` or `:perequation`; must match the shape of `Z`.
- `eqnames::Union{Nothing,Vector{String}}=nothing` — equation labels.
- `collinearity::Symbol=:omit` — rank-deficiency handling per equation (`:omit` to drop collinear columns or `:error` to throw `SingularSystemError`).

# Returns
`ThreeSLSModel{T}` — per-equation `betas`/`ses`, the 2SLS-residual cross-covariance `Sigma`
(divisor `T`), the McElroy system R², and the per-equation instrument count.

# Estimator
For common instruments (`Z_1 = … = Z_M = Z`), project each equation's regressors onto `Z`,
`X̂ᵢ = P_Z Xᵢ`, form the cross-equation covariance from equation-by-equation 2SLS residuals
`Σ̂_ij = ûᵢ'ûⱼ / T`, and solve the system GLS normal equations

    β̂ = (X̂'(Σ̂⁻¹⊗I)X̂)⁻¹ X̂'(Σ̂⁻¹⊗I)y,   V̂(β̂) = (X̂'(Σ̂⁻¹⊗I)X̂)⁻¹.

For per-equation instruments (`Z_i ≠ Z_j`), form the block-diagonal instrument matrix
`Z_blk = blkdiag(Q₁,…,Q_M)` from orthonormal bases `Qᵢ` of each `Zᵢ`, and compute the
consistent GMM-3SLS estimator (Hayashi 2000; Wooldridge 2010):

    β̂ = ((Z_blk'X)' W (Z_blk'X))⁻¹ (Z_blk'X)' W (Z_blk'y),
    W = (Z_blk'(Σ̂ ⊗ I)Z_blk)⁻¹,   V̂(β̂) = ((Z_blk'X)' W (Z_blk'X))⁻¹.

Residuals are always taken from the ORIGINAL `Xᵢ`. When instruments are common and span
every regressor (`P_Z Xᵢ = Xᵢ`), 3SLS equals SUR; when every equation is exactly identified,
3SLS equals equation-by-equation 2SLS.

# Examples
```julia
pd = load_example(:grunfeld)
ge = group_data(pd, "General Electric")
wh = group_data(pd, "Westinghouse")
Xge = hcat(ones(20), ge.data[:, 2], ge.data[:, 3])   # [1, value, capital]
Xwh = hcat(ones(20), wh.data[:, 2], wh.data[:, 3])
Z   = hcat(ones(20), ge.data[:, 3], wh.data[:, 3])   # common instruments [1, C_ge, C_wh]
m = estimate_3sls([(ge.data[:, 1], Xge, ["const", "value", "capital"]),
                   (wh.data[:, 1], Xwh, ["const", "value", "capital"])], Z;
                  eqnames = ["GE", "Westinghouse"])
report(m)
```

# References
- Zellner, A. & Theil, H. (1962). *Econometrica* 30(1), 54-78.
- McElroy, M. B. (1977). *Journal of Econometrics* 6(3), 381-387.
"""
function estimate_3sls(eqs::AbstractVector, Z;
                       instruments::Symbol=:common,
                       eqnames::Union{Nothing,AbstractVector}=nothing,
                       collinearity::Symbol=:omit)
    ys64, Xs64, vns = _normalize_eqs(eqs)
    T = Float64
    ys = Vector{Vector{T}}(ys64)
    Xs = Vector{Matrix{T}}(Xs64)
    M = length(Xs)
    Tn = length(ys[1])

    # ---- Resolve instrument blocks (common vs per-equation) ----
    instruments in (:common, :perequation) ||
        throw(ArgumentError("instruments must be :common or :perequation; got :$instruments"))
    Zs = Vector{Matrix{T}}(undef, M)
    if Z isa AbstractMatrix
        instruments == :common || throw(ArgumentError(
            "instruments=:perequation requires Z to be a vector of matrices"))
        Zc = Matrix{T}(Z)
        _validate_data(Zc, "Z")
        size(Zc, 1) == Tn || throw(ArgumentError("Z must have $Tn rows; got $(size(Zc, 1))"))
        for j in 1:M
            Zs[j] = Zc
        end
    elseif Z isa AbstractVector
        length(Z) == M || throw(ArgumentError(
            "per-equation Z must have $M instrument matrices; got $(length(Z))"))
        for j in 1:M
            Zj = Matrix{T}(Z[j])
            _validate_data(Zj, "Z[$j]")
            size(Zj, 1) == Tn || throw(ArgumentError("Z[$j] must have $Tn rows; got $(size(Zj, 1))"))
            Zs[j] = Zj
        end
    else
        throw(ArgumentError("Z must be an AbstractMatrix (common) or a Vector of matrices"))
    end

    for j in 1:M
        Tn > size(Zs[j], 2) || throw(ArgumentError(
            "equation $j requires T > number of instruments (got T=$Tn, m=$(size(Zs[j], 2)))"))
        size(Zs[j], 2) >= size(Xs[j], 2) || throw(ArgumentError(
            "equation $j order condition violated: $(size(Zs[j], 2)) instruments < $(size(Xs[j], 2)) regressors"))
    end

    enames = eqnames === nothing ? ["eq$(j)" for j in 1:M] : String.(collect(eqnames))
    length(enames) == M || throw(ArgumentError("eqnames must have length $M"))

    # ---- Per-equation collinearity check (#1181) ----
    Xs_eff = Vector{Matrix{T}}(undef, M)
    keep_global = Int[]
    g_off = 0
    for j in 1:M
        kj = size(Xs[j], 2)
        km_j, omit_j, cond_j = _resolve_collinearity(Xs[j], vns[j], collinearity;
                                                     caller="estimate_3sls (eq $(enames[j]))")
        kidx_j = findall(km_j)
        isempty(kidx_j) && throw(SingularSystemError(
            "estimate_3sls: equation $(enames[j]) has no linearly independent regressors.";
            cond=cond_j, collinear_vars=omit_j))
        Xs_eff[j] = all(km_j) ? Xs[j] : Xs[j][:, kidx_j]
        append!(keep_global, g_off .+ kidx_j)
        g_off += kj
    end
    K_full = g_off
    all_kept = (length(keep_global) == K_full)

    # ---- Stage 1: rank verification & projection onto instrument space, X̂ᵢ = P_{Zᵢ} Xᵢ ----
    Xhat = Vector{Matrix{T}}(undef, M)
    Qs = Vector{Matrix{T}}(undef, M)
    for j in 1:M
        Zj = Zs[j]
        sv_z = svd(Zj)
        tol_z = 1e-10 * max(maximum(sv_z.S; init=0.0), 1.0)
        rz = count(>(tol_z), sv_z.S)
        k_j = size(Xs_eff[j], 2)
        if rz == 0
            throw(IdentificationError(
                "estimate_3sls: equation $j instrument matrix has zero numerical rank; " *
                "cannot identify $k_j regressor(s).";
                rank=0, required_rank=k_j))
        end
        Q_z = sv_z.U[:, 1:rz]
        Qs[j] = Q_z
        Xhat_j = Q_z * (Q_z' * Xs_eff[j])
        sv_x = svdvals(Xhat_j)
        tol_x = 1e-10 * max(norm(Xs_eff[j]), 1.0)
        rank_j = count(>(tol_x), sv_x)
        if rank_j < k_j
            throw(IdentificationError(
                "estimate_3sls: equation $j rank condition violated — rank(P_Z X_$j) = $rank_j < $k_j regressors " *
                "(check for zero, duplicate, or collinear instruments).";
                rank=rank_j, required_rank=k_j))
        end
        # Weak-IV check: partial first-stage F for excluded instruments on endogenous regressors
        incl_j = Int[]
        endog_j = Int[]
        for c in 1:k_j
            xc = @view Xs_eff[j][:, c]
            resid_c = xc .- Q_z * (Q_z' * xc)
            if norm(resid_c) <= 1e-10 * max(norm(xc), 1.0)
                push!(incl_j, c)
            else
                push!(endog_j, c)
            end
        end
        if !isempty(endog_j)
            q_j = rz - length(incl_j)
            df2_j = Tn - rz
            if q_j > 0 && df2_j > 0
                W_j = Xs_eff[j][:, incl_j]
                f_min_j = T(Inf)
                for e in endog_j
                    xe = @view Xs_eff[j][:, e]
                    resid_u = xe .- Q_z * (Q_z' * xe)
                    ssr_u = dot(resid_u, resid_u)
                    if ssr_u > zero(T)
                        resid_r = isempty(incl_j) ? xe : (xe .- W_j * (W_j \ xe))
                        ssr_r = dot(resid_r, resid_r)
                        f_e = ((ssr_r - ssr_u) / T(q_j)) / (ssr_u / T(df2_j))
                        f_min_j = min(f_min_j, f_e)
                    end
                end
                if isfinite(f_min_j) && f_min_j < T(10)
                    @warn "estimate_3sls: weak instruments in equation $(enames[j]) " *
                          "(first-stage F = $(round(f_min_j, digits=2)) < 10; Stock & Yogo 2005). " *
                          "3SLS estimates may be biased and standard errors unreliable."
                end
            end
        end
        Xhat[j] = Xhat_j
    end

    # ---- Stage 2: equation-by-equation 2SLS → Σ̂  (β = (X̂'X̂)⁻¹X̂'y = X̂ \ y) ----
    betas2 = [Xhat[j] \ ys[j] for j in 1:M]
    resids2 = [ys[j] .- Xs_eff[j] * betas2[j] for j in 1:M]
    Sigma = _sigma_from_resids(resids2, Tn)

    # ---- Stage 3: unified whitened-QR GMM-3SLS (exact for both common and per-equation Z) ----
    Sinv = Matrix{T}(robust_inv(Hermitian(Sigma); rcond_tol=eps(T)))
    rs = [size(Qs[j], 2) for j in 1:M]
    roffs = cumsum(vcat(0, rs))
    R_tot = roffs[end]
    ks = [size(Xs_eff[j], 2) for j in 1:M]
    koffs = cumsum(vcat(0, ks))
    K_tot = koffs[end]

    S_QQ = zeros(T, R_tot, R_tot)
    @inbounds for i in 1:M
        ri = (roffs[i] + 1):roffs[i + 1]
        for j in i:M
            rj = (roffs[j] + 1):roffs[j + 1]
            if i == j
                for d in 1:rs[i]
                    S_QQ[roffs[i] + d, roffs[i] + d] = Sigma[i, i]
                end
            else
                blk = Sigma[i, j] .* (Qs[i]' * Qs[j])
                S_QQ[ri, rj] .= blk
                S_QQ[rj, ri] .= blk'
            end
        end
    end

    QtX = zeros(T, R_tot, K_tot)
    Qty = zeros(T, R_tot)
    @inbounds for j in 1:M
        rj = (roffs[j] + 1):roffs[j + 1]
        kj = (koffs[j] + 1):koffs[j + 1]
        QtX[rj, kj] .= Qs[j]' * Xs_eff[j]
        Qty[rj] .= Qs[j]' * ys[j]
    end

    C_sqq = cholesky(Hermitian(S_QQ); check=false)
    if issuccess(C_sqq)
        MX = C_sqq.L \ QtX
        My = C_sqq.L \ Qty
        F_qr = qr(MX)
        R_mat = UpperTriangular(F_qr.R)
        dR = abs.(diag(R_mat))
        if !isempty(dR) && minimum(dR) > sqrt(eps(T)) * maximum(dR)
            beta_eff = Vector{T}(F_qr \ My)
            Rinv = R_mat \ Matrix{T}(I, K_tot, K_tot)
            A_eff = Matrix{T}(Symmetric(Rinv * Rinv'))
        else
            A_eff = Matrix{T}(robust_inv(Symmetric(MX' * MX); rcond_tol=eps(T)))
            beta_eff = A_eff * (MX' * My)
        end
    else
        W_Q = Matrix{T}(robust_inv(Hermitian(S_QQ); rcond_tol=eps(T)))
        Amat = QtX' * W_Q * QtX
        rhs = QtX' * (W_Q * Qty)
        A_eff = Matrix{T}(robust_inv(Symmetric(Amat); rcond_tol=eps(T)))
        beta_eff = A_eff * rhs
    end

    if all_kept
        beta = beta_eff
        A = A_eff
    else
        beta = zeros(T, K_full)
        beta[keep_global] .= beta_eff
        A = zeros(T, K_full, K_full)
        A[keep_global, keep_global] .= A_eff
    end

    betablk = _split_beta(beta, Xs)
    resids = [ys[j] .- Xs[j] * betablk[j] for j in 1:M]   # residuals from ORIGINAL X
    fitted = [Xs[j] * betablk[j] for j in 1:M]
    ses = [_safe_diag_se(diag(A)[_block_range(Xs, j)]) for j in 1:M]

    det_sigma = det(Sigma)
    mcr2 = _mcelroy_r2(resids, ys, Sinv)
    n_instr = [size(Zs[j], 2) for j in 1:M]

    ThreeSLSModel{T}(enames, vns, betablk, ses, A, Sigma, resids, fitted, Tn,
                     det_sigma, mcr2, n_instr)
end
