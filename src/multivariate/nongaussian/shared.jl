# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Shared helper functions for statistical SVAR identification via higher moments (Lewis 2025).

These utilities are used across non-Gaussianity (ICA, ML) and heteroskedasticity-based
identification methods:
- `_whiten`: PCA-based pre-whitening
- `_givens_to_orthogonal` / `_orthogonal_to_givens`: rotation parameterization
- `_ica_to_svar`: convert ICA unmixing to structural form
- `_eigendecomposition_id`: heteroskedasticity-based identification

References:
- Lewis, D. J. (2025). "Identification based on higher moments in macroeconometrics."
"""


"""Pre-whiten data via PCA: Z = W_white * U' such that Cov(Z) = I."""
function _whiten(U::Matrix{T}) where {T<:AbstractFloat}
    mu = mean(U, dims=1)
    Uc = U .- mu
    Sigma = Symmetric(Uc' * Uc / size(Uc, 1))
    E = eigen(Sigma)
    idx = sortperm(E.values, rev=true)
    vals = E.values[idx]
    vecs = E.vectors[:, idx]

    # Only keep components with positive eigenvalues
    k = sum(vals .> eps(T) * maximum(vals) * 100)
    D_inv_sqrt = Diagonal(T(1) ./ sqrt.(vals[1:k]))
    W_white = D_inv_sqrt * vecs[:, 1:k]'
    dewhiten = vecs[:, 1:k] * Diagonal(sqrt.(vals[1:k]))

    Z = Matrix{T}((W_white * Uc')')  # T × k
    (Z, Matrix{T}(W_white), Matrix{T}(dewhiten))
end

# =============================================================================
# Givens Rotation Parameterization
# =============================================================================

"""Convert n(n-1)/2 Givens angles to n × n orthogonal matrix."""
function _givens_to_orthogonal(angles::AbstractVector{T}, n::Int) where {T<:Real}
    Q = Matrix{T}(I, n, n)
    idx = 1
    for i in 1:n-1
        for j in (i+1):n
            c, s = cos(angles[idx]), sin(angles[idx])
            G = Matrix{T}(I, n, n)
            G[i, i], G[j, j] = c, c
            G[i, j], G[j, i] = -s, s
            Q = Q * G
            idx += 1
        end
    end
    Q
end

"""Extract n(n-1)/2 Givens angles from orthogonal matrix Q ∈ SO(n)."""
function _orthogonal_to_givens(Q::AbstractMatrix{T}, n::Int) where {T<:Real}
    Tf = float(T)
    n_angles = n * (n - 1) ÷ 2
    angles = zeros(Tf, n_angles)
    n <= 1 && return angles
    R = Matrix{Tf}(Q)
    idx = 1
    for i in 1:(n-1)
        for j in (i+1):n
            θ = atan(R[j, i], R[i, i])
            angles[idx] = θ
            c, s = cos(θ), sin(θ)
            @inbounds for k in 1:n
                a, b = R[i, k], R[j, k]
                R[i, k] = c * a + s * b
                R[j, k] = -s * a + c * b
            end
            idx += 1
        end
    end
    angles
end

# =============================================================================
# Shared Covariance & Delta-Method SE Helpers
# =============================================================================

function _finite_se!(se::AbstractMatrix{T}) where {T<:AbstractFloat}
    @inbounds for i in eachindex(se)
        v = se[i]
        se[i] = isfinite(v) && v >= zero(T) ? v : T(NaN)
    end
    se
end

function _spd_inv(H::AbstractMatrix{T}) where {T<:AbstractFloat}
    Hs = Matrix{T}((H + H') / 2)
    λmin = try
        eigmin(Symmetric(Hs))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        T(-1)
    end
    if !isfinite(λmin) || λmin <= T(1e-10)
        jitter = T(1e-8)
        if isfinite(λmin) && λmin < zero(T)
            jitter += -λmin
        end
        Hs = Hs + jitter * I
    end
    Matrix{T}(robust_inv(Hs; silent=true))
end

function _delta_B0_se(params::AbstractVector{T}, V::AbstractMatrix{T}, B0_fn, n::Int) where {T<:AbstractFloat}
    if isempty(params) || size(V, 1) == 0 || size(V, 2) == 0 || all(x -> !isfinite(x) || iszero(x), V)
        return fill(T(NaN), n, n), zeros(T, 0, 0)
    end
    J = ForwardDiff.jacobian(p -> vec(B0_fn(p)), Vector{T}(params))
    VB = J * V * J'
    se = reshape(sqrt.(max.(diag(VB), zero(T))), n, n)
    _finite_se!(se)
    se, Matrix{T}(VB)
end

# =============================================================================
# Stage-1 Cholesky Influence & Two-Step Murphy–Topel Joint Covariance Helpers
# =============================================================================

"""Pack the `n(n+1)/2` lower-triangular entries of `L` in column-major order. Dual-safe."""
function _vech_lower(L::AbstractMatrix{T}) where {T<:Real}
    n = size(L, 1)
    v = Vector{T}(undef, n * (n + 1) ÷ 2)
    idx = 1
    @inbounds for j in 1:n, i in j:n
        v[idx] = L[i, j]
        idx += 1
    end
    v
end

"""Unpack `n(n+1)/2` column-major lower-triangular entries into an `n × n` matrix. Dual-safe."""
function _unpack_lower(v::AbstractVector{T}, n::Int) where {T<:Real}
    L = zeros(T, n, n)
    idx = 1
    @inbounds for j in 1:n, i in j:n
        L[i, j] = v[idx]
        idx += 1
    end
    L
end

"""
Distribution-free Stage-1 influence matrix `Delta1` (`T_obs × n_L`) for the sample
Cholesky factor `p_L = _vech_lower(L)` satisfying `L L' = Σ̂`.

Row `t` equals `(1 / T_obs) * A₁₁⁻¹ m₁,ₜ` where `m₁,ₜ = vech(uₜ uₜ' - Σ̂)` (centered)
and `A₁₁ = ∂vech(L L') / ∂p_L'`, so `Σₜ Delta1[t, :] = 0` and `Delta1' * Delta1` is the
exact non-Gaussian asymptotic covariance `V_LL` of `vech(L̂)`.
"""
function _stage1_cholesky_influence(U::AbstractMatrix{T}, L::AbstractMatrix{T}) where {T<:AbstractFloat}
    T_obs, n = size(U)
    Lm = Matrix{T}(L)
    p_L = _vech_lower(Lm)
    n_L = length(p_L)
    Sigma_L = Lm * transpose(Lm)

    M1 = Matrix{T}(undef, T_obs, n_L)
    @inbounds for t in 1:T_obs
        idx = 1
        for j in 1:n
            uj = U[t, j]
            for i in j:n
                M1[t, idx] = U[t, i] * uj - Sigma_L[i, j]
                idx += 1
            end
        end
    end
    M1 .-= mean(M1; dims=1)

    A11 = Matrix{T}(ForwardDiff.jacobian(
        p -> begin
            Lp = _unpack_lower(p, n)
            _vech_lower(Lp * transpose(Lp))
        end, p_L))
    A11_inv = Matrix{T}(robust_inv(A11; silent=true))
    Delta1 = Matrix{T}((M1 * transpose(A11_inv)) ./ T(T_obs))
    (p_L, Delta1)
end

"""Compute symmetric PSD covariance from influence matrix `Psi` (`T_obs × k`)."""
function _influence_cov(Psi::AbstractMatrix{T}; hac::Bool=false,
                        bandwidth::Int=0) where {T<:AbstractFloat}
    T_obs = size(Psi, 1)
    if !hac || T_obs < 2
        V = transpose(Psi) * Psi
        return Matrix{T}((V .+ transpose(V)) .* T(0.5))
    end
    bw = bandwidth == 0 ? :andrews : bandwidth
    Omega = lrcov(Psi; bandwidth=bw, kernel=:bartlett, demean=true)
    V = Omega .* T(T_obs)
    Matrix{T}((V .+ transpose(V)) .* T(0.5))
end

"""
Assemble guaranteed-PSD two-step Murphy–Topel joint covariance of `[ϕ; p_L]`
given Stage-1 Cholesky influence `Delta1` (`T_obs × n_L`), Stage-2 per-obs scores
`G_t` (`T_obs × n_2`), negative Stage-2 Hessian `H_22` (`n_2 × n_2`), and
negative cross-Hessian `H_21 = -∂²ℓ / ∂ϕ ∂p_L'` (`n_2 × n_L`).
"""
function _twostep_ml_joint_vcov(Delta1::AbstractMatrix{T}, G_t::AbstractMatrix{T},
                                H_22::AbstractMatrix{T}, H_21::AbstractMatrix{T},
                                eff_type::Symbol) where {T<:AbstractFloat}
    n_2 = size(G_t, 2)
    n_L = size(Delta1, 2)
    if eff_type === :sandwich
        H_inv = _spd_inv(H_22)
        Delta2 = (G_t .- Delta1 * transpose(H_21)) * transpose(H_inv)
        Psi = hcat(Delta2, Delta1)
        return _influence_cov(Psi; hac=false)
    elseif eff_type === :opg
        J_raw = transpose(G_t) * G_t
        J_opg = Matrix{T}((J_raw .+ transpose(J_raw)) .* T(0.5))
        J_inv = _spd_inv(J_opg)
        Delta2 = (G_t .- Delta1 * transpose(H_21)) * transpose(J_inv)
        Psi = hcat(Delta2, Delta1)
        return _influence_cov(Psi; hac=false)
    else  # :hessian
        H_inv = _spd_inv(H_22)
        V_LL = _influence_cov(Delta1; hac=false)
        V_LL_inv = _spd_inv(V_LL)
        C_12 = transpose(Delta1) * G_t
        R = V_LL_inv * C_12
        S_proj = transpose(R) * V_LL * R
        S_rem = Matrix{T}(((H_22 .- S_proj) .+ transpose(H_22 .- S_proj)) .* T(0.5))
        E_rem = eigen(Symmetric(S_rem))
        S_plus = E_rem.vectors * Diagonal(max.(E_rem.values, zero(T))) * transpose(E_rem.vectors)
        K_21 = H_inv * (transpose(R) .- H_21)
        V_22 = H_inv * S_plus * transpose(H_inv) .+ K_21 * V_LL * transpose(K_21)
        V_2L = K_21 * V_LL
        V_joint = Matrix{T}(undef, n_2 + n_L, n_2 + n_L)
        V_joint[1:n_2, 1:n_2] .= V_22
        V_joint[1:n_2, (n_2 + 1):end] .= V_2L
        V_joint[(n_2 + 1):end, 1:n_2] .= transpose(V_2L)
        V_joint[(n_2 + 1):end, (n_2 + 1):end] .= V_LL
        return Matrix{T}((V_joint .+ transpose(V_joint)) .* T(0.5))
    end
end

"""
Assemble two-step Newey–McFadden / Murphy–Topel joint covariance of `[θ; p_L]`
for Stage-2 GMM on Cholesky-whitened residuals `Z(p_L) = U / L(p_L)'`.

`moment_from_Z(theta, Z)` returns the `T_m × q` per-observation moment matrix
corresponding to rows `(row_offset + 1):T_obs` of `U`.
"""
function _twostep_gmm_joint_vcov(theta::AbstractVector{T}, W::AbstractMatrix{T},
                                 moment_from_Z, U::AbstractMatrix{T},
                                 L::AbstractMatrix{T}, n::Int;
                                 hac::Bool=true, bandwidth::Int=0,
                                 row_offset::Int=0) where {T<:AbstractFloat}
    T_obs = size(U, 1)
    p_L, Delta1 = _stage1_cholesky_influence(U, L)
    n_angles = length(theta)
    n_L = length(p_L)

    moment_from_L = (ϑ, pl) -> begin
        Lp = _unpack_lower(pl, n)
        Zp = transpose(LowerTriangular(Lp) \ transpose(U))
        moment_from_Z(ϑ, Zp)
    end

    M2 = Matrix{T}(moment_from_L(theta, p_L))
    T_m, q = size(M2)
    M2c = M2 .- mean(M2; dims=1)

    G_theta = Matrix{T}(ForwardDiff.jacobian(
        ϑ -> vec(mean(moment_from_L(ϑ, p_L); dims=1)), Vector{T}(theta)))
    G_L = Matrix{T}(ForwardDiff.jacobian(
        pl -> vec(mean(moment_from_L(theta, pl); dims=1)), p_L))

    Wm = Matrix{T}(W)
    bread = transpose(G_theta) * Wm * G_theta
    B_inv = _spd_inv(bread)
    K_g = B_inv * transpose(G_theta) * Wm

    M2_pad = if row_offset == 0 && T_m == T_obs
        M2c
    else
        pad = zeros(T, T_obs, q)
        pad[(row_offset + 1):(row_offset + T_m), :] .= M2c
        pad
    end
    Delta2 = -(M2_pad * transpose(K_g)) ./ T(T_m) .- Delta1 * transpose(K_g * G_L)
    Psi = hcat(Delta2, Delta1)
    V_joint = _influence_cov(Psi; hac=hac, bandwidth=bandwidth)
    (p_L, V_joint)
end

"""
Symmetric Hessian via 4-point central Richardson finite differences of an exact
1st-order `ForwardDiff.gradient`. Eliminates nested `Dual{Dual}` compile/runtime
overhead while retaining O(ε^{4/5}) precision (~1e-13 in Float64, ~1e-6 in Float32).
"""
function _fd_hessian_from_grad(f::F, x::AbstractVector{T}) where {F,T<:AbstractFloat}
    xv = Vector{T}(x)
    m = length(xv)
    H = zeros(T, m, m)
    m == 0 && return H
    cfg = ForwardDiff.GradientConfig(f, xv)
    h4 = eps(T)^(one(T) / T(5))
    xp1 = copy(xv)
    xm1 = copy(xv)
    xp2 = copy(xv)
    xm2 = copy(xv)
    gp1 = Vector{T}(undef, m)
    gm1 = Vector{T}(undef, m)
    gp2 = Vector{T}(undef, m)
    gm2 = Vector{T}(undef, m)
    @inbounds for j in 1:m
        hj = h4 * max(T(0.25), abs(xv[j]))
        xp1[j] = xv[j] + hj
        xm1[j] = xv[j] - hj
        xp2[j] = xv[j] + T(2) * hj
        xm2[j] = xv[j] - T(2) * hj
        ForwardDiff.gradient!(gp1, f, xp1, cfg)
        ForwardDiff.gradient!(gm1, f, xm1, cfg)
        ForwardDiff.gradient!(gp2, f, xp2, cfg)
        ForwardDiff.gradient!(gm2, f, xm2, cfg)
        inv12h = one(T) / (T(12) * hj)
        for i in 1:m
            H[i, j] = (-gp2[i] + T(8) * gp1[i] - T(8) * gm1[i] + gm2[i]) * inv12h
        end
        xp1[j] = xv[j]
        xm1[j] = xv[j]
        xp2[j] = xv[j]
        xm2[j] = xv[j]
    end
    Matrix{T}((H .+ transpose(H)) .* T(0.5))
end

"""
Cross-Hessian `H_21 = ∂²f / (∂phi ∂pl)` via 4-point central Richardson finite
differences in `pl` of the exact 1st-order `ForwardDiff.gradient` w.r.t. `phi`.
Keeps `LowerTriangular(Lp) \\ U'` in plain BLAS arithmetic (zero nested `Dual{Dual}`)
and scales steps relative to `pl` so positive diagonal entries of `L` stay strictly positive.
"""
function _fd_cross_hessian_from_grad(grad_phi_at_pl::G, p_L::AbstractVector{T},
                                     n_2::Int) where {G,T<:AbstractFloat}
    plv = Vector{T}(p_L)
    n_L = length(plv)
    H_21 = zeros(T, n_2, n_L)
    (n_2 == 0 || n_L == 0) && return H_21
    h4 = eps(T)^(one(T) / T(5))
    rms = max(norm(plv) / sqrt(T(n_L)), one(T))
    plp1 = copy(plv)
    plm1 = copy(plv)
    plp2 = copy(plv)
    plm2 = copy(plv)
    @inbounds for j in 1:n_L
        aj = abs(plv[j])
        hj = aj > zero(T) ? min(h4 * aj, T(0.05) * aj) : h4 * rms
        plp1[j] = plv[j] + hj
        plm1[j] = plv[j] - hj
        plp2[j] = plv[j] + T(2) * hj
        plm2[j] = plv[j] - T(2) * hj
        gp1 = grad_phi_at_pl(plp1)
        gm1 = grad_phi_at_pl(plm1)
        gp2 = grad_phi_at_pl(plp2)
        gm2 = grad_phi_at_pl(plm2)
        inv12h = one(T) / (T(12) * hj)
        for i in 1:n_2
            H_21[i, j] = (-gp2[i] + T(8) * gp1[i] - T(8) * gm1[i] + gm2[i]) * inv12h
        end
        plp1[j] = plv[j]
        plm1[j] = plv[j]
        plp2[j] = plv[j]
        plm2[j] = plv[j]
    end
    H_21
end

"""
Build the unconditional orthogonal rotation `Q_u` (`Q_u' Q_u = I`) consistent with
heteroskedastic regime-1 impact `B₀` and sample-average shock variances `lambda_bar`.

Defines `B_u = B₀ * Diagonal(sqrt.(lambda_bar))` (preserving every column direction and
sign of `B₀` for unit-variance unconditional shocks) and `Q_u = chol(B_u B_u')⁻¹ B_u`,
so `chol(model.Sigma) * Q_u ≈ B₀ * Diagonal(sqrt.(lambda_bar))` without regime-1 vs.
unconditional Cholesky rotation mismatch.
"""
function _heteroskedastic_uncond_Q(B0::AbstractMatrix{T},
                                   lambda_bar::AbstractVector{T}) where {T<:AbstractFloat}
    n = size(B0, 1)
    scale = sqrt.(max.(Vector{T}(lambda_bar), eps(T)))
    B_u = Matrix{T}(B0) * Diagonal(scale)
    Sigma_u = Matrix{T}(Symmetric(B_u * transpose(B_u)))
    L_u = Matrix{T}(safe_cholesky(Sigma_u; silent=true))
    Q_u = L_u \ B_u
    F = svd(Q_u)
    Q_orth = Matrix{T}(F.U * F.Vt)
    @inbounds for j in 1:n
        if dot(@view(Q_orth[:, j]), @view(Q_u[:, j])) < zero(T)
            Q_orth[:, j] .*= -one(T)
        end
    end
    Q_orth
end
"""Convert ICA unmixing matrix to SVAR representation: B₀, Q, shocks."""
function _ica_to_svar(W_ica::Matrix{T}, model::VARModel{T}) where {T<:AbstractFloat}
    n = nvars(model)
    L = safe_cholesky(model.Sigma)

    # Full unmixing: W_full * u_t = ε_t, so B₀ = W_full⁻¹
    # From whitened: W_ica * W_white * u_t = ε_t
    # W_full = W_ica * W_white (if Z = W_white * U')
    # But we want B₀ = L * Q where Q is orthogonal

    # Compute B₀ = W_full⁻¹
    B0_raw = robust_inv(W_ica)

    # Extract Q: Q = L⁻¹ B₀
    L_inv = robust_inv(Matrix(L))
    Q_raw = L_inv * B0_raw

    # Enforce orthogonality via polar decomposition
    F = svd(Q_raw)
    Q = F.U * F.Vt

    # Recompute B₀ from L and Q for consistency
    B0 = Matrix(L) * Q

    # Structural shocks
    shocks = (robust_inv(B0) * model.U')'

    # Normalize: make diagonal of B₀ positive (sign convention)
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] *= -one(T)
            Q[:, j] *= -one(T)
            shocks[:, j] *= -one(T)
        end
    end

    (B0, Q, shocks)
end

"""
Identify B₀ from two covariance matrices via the symmetric generalized eigenproblem.

Given Σ₁, Σ₂:
  L₁ = chol(Σ₁)
  L₁⁻¹ Σ₂ L₁⁻ᵀ = W Λ W'
  B₀ = L₁ W

Eigenvalues Λ are sorted ascending. Columns of Q = W are unit-norm and B₀ is
signed so that its diagonal is positive. Identification requires distinct
eigenvalues; a relative gap below 1e-8 throws `IdentificationError`.

Returns `(B₀, Q, Λ)`.
"""
function _eigendecomposition_id(Sigma1::Matrix{T}, Sigma2::Matrix{T}) where {T<:AbstractFloat}
    n = size(Sigma1, 1)
    L1 = safe_cholesky(Sigma1)
    L1M = Matrix(L1)
    M = Symmetric(L1M \ Sigma2 / L1M')
    E = eigen(M)
    λ = real.(E.values)
    Q = real.(E.vectors)
    idx = sortperm(λ)
    λ = λ[idx]
    Q = Q[:, idx]
    for j in 1:n
        nrm = norm(Q[:, j])
        nrm > zero(T) && (Q[:, j] ./= nrm)
        if dot(Q[:, j], Q[:, j]) > 0 && Q[j, j] < 0
            Q[:, j] .*= -one(T)
        end
    end
    B0 = L1M * Q
    for j in 1:n
        if B0[j, j] < 0
            B0[:, j] .*= -one(T)
            Q[:, j] .*= -one(T)
        end
    end
    gap = n == 1 ? one(T) : minimum(abs(λ[i] - λ[j]) for i in 1:n, j in 1:n if i != j) / max(maximum(abs.(λ)), eps(T))
    gap < T(1e-8) && throw(IdentificationError(
        "heteroskedastic identification requires distinct λ; relative gap=$gap"))
    (B0, Q, λ)
end
