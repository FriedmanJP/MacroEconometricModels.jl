# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Precision-scaled QZ / Sims determinacy defaults: exact Float64 thresholds
# (`rank_rtol = 1e-8`, `div = 1 + 1e-8`, `cluster_tol = 1e-6`, `lead_rtol = 1e-10`)
# are preserved identically while lower-precision types (e.g. Float32) scale above eps(T).
@inline _qz_default_rank_rtol(::Type{T}) where {T<:Number} =
    default_abstol(real(float(T)))
@inline _qz_default_div(::Type{T}) where {T<:AbstractFloat} =
    one(T) + max(T(1e-8), T(10) * eps(T))
@inline _qz_default_div(::Type{Float64}) = 1.0 + 1e-8
@inline _qz_default_cluster_tol(::Type{T}) where {T<:AbstractFloat} =
    max(T(1e-6), T(100) * eps(T))
@inline _qz_default_cluster_tol(::Type{Float64}) = 1e-6
@inline _qz_default_lead_rtol(::Type{T}) where {T<:AbstractFloat} =
    max(T(1e-10), T(100) * eps(T))
@inline _qz_default_lead_rtol(::Type{Float64}) = 1e-10

"""
    _place_divhat(mags, div, cluster_tol) -> divhat

Determinacy boundary for stable-root counting. `mags` are the moduli of the generalized
eigenvalues. Returns the caller's nominal `div` unchanged, but emits a WARNING when MULTIPLE
eigenvalues cluster within `cluster_tol` of the unit circle — the case where the
stable/unstable split is numerically delicate and the count can flip under tiny perturbations.

The nominal `div = 1 + 1e-8` is the Sims (2002) convention that treats a lone unit root as
non-explosive (stable); deliberately reclassifying every `|λ| = 1` as unstable would break
legitimate unit-root models (e.g. a random-walk technology, or a knife-edge ρ+β=1 forward
model), so the resolution is left to the caller: pass an explicit `div` (e.g. `div < 1`) to
`_solve_qz_quadratic`/`gensys`/`klein`/`blanchard_kahn` to force a strict split, and read the
warning to know when it matters.

This is the SINGLE boundary helper shared by `gensys()` and `_solve_qz_quadratic`, so every
determinacy path agrees on the threshold and the warning.
"""
function _place_divhat(mags::AbstractVector{<:Real}, div::Real, cluster_tol::Real;
                       warn_cluster::Bool=true)
    Tf = float(promote_type(eltype(mags), typeof(div), typeof(cluster_tol)))
    dv = Tf(div)
    finite = filter(isfinite, mags)
    isempty(finite) && return dv
    near_unit = count(m -> abs(m - one(Tf)) <= Tf(cluster_tol), finite)
    warn_cluster && near_unit >= 2 && @warn "DSGE determinacy: $near_unit generalized eigenvalues cluster " *
        "within cluster_tol=$cluster_tol of |λ|=1; the stable/unstable split is numerically " *
        "delicate — pass an explicit `div` to force a deterministic classification."
    dv
end

# =============================================================================
# Sims (2002) existence / uniqueness rank conditions
# =============================================================================
#
# The determinacy verdict `eu` used to be a Blanchard-Kahn ROOT COUNT: compare the number of
# stable generalized eigenvalues against the number of states. That count is a theorem only
# under a rank condition that root-counting never checks, and it misclassifies exactly the cases
# where the rank condition bites — redundant expectational errors, shocks that load on the
# unstable block in a direction the errors cannot absorb, and other degenerate configurations.
# Sims (2002) states existence and uniqueness directly as rank conditions on the QZ-decomposed
# system, and that is what is computed here ([T267]).

"""
    _orth_basis(A, rtol) → (U_r, V_r, rank)

Orthonormal bases for the COLUMN space (`U_r`) and ROW space (`V_r`) of `A`, together with the
numerical rank, taken from the singular vectors whose singular values clear a **scale-relative**
threshold `rtol · σ_max` (`rtol < 0` selects the default `max(size(A)) · eps`). The threshold is
relative because an absolute cutoff would make the determinacy verdict depend on the units the
model happens to be written in.
"""
function _orth_basis(A::AbstractMatrix, rtol::Real)
    m, k = size(A)
    if m == 0 || k == 0
        C = eltype(A)
        return (zeros(C, m, 0), zeros(C, k, 0), 0)
    end
    F = svd(A)
    smax = maximum(F.S; init=zero(eltype(F.S)))
    RT = real(float(eltype(A)))
    tol = (rtol < 0 ? maximum(size(A)) * eps(RT) : RT(rtol)) * smax
    r = count(s -> s > tol, F.S)
    return (F.U[:, 1:r], F.V[:, 1:r], r)
end

"""
    _sims_rank_eu(Qp, nstab, Psi, Pi; rank_rtol=1e-8) → NamedTuple

Sims (2002) existence/uniqueness verdict from an ORDERED generalized Schur decomposition, with
the stable block first. `Qp` is `Q'` from `schur(Γ0, Γ1)` (so `Q'Γ0 Z = S`), `nstab` the number
of stable generalized eigenvalues, and `Psi`/`Pi` the shock and expectational-error loadings of
`Γ0 s_t = Γ1 s_{t-1} + Ψ ε_t + Π η_t`.

Premultiplying the system by `Q'` splits it into a stable block (rows `1:nstab`) and an unstable
block (rows `nstab+1:end`). The unstable block must be killed for the solution to be bounded,
which turns into two conditions:

**Existence** — for every shock realization there must exist an expectational error that offsets
it on the unstable block, i.e. `Q₂Ψ v = -Q₂Π η` must be solvable for every `v`:

```
col span(Q₂Ψ) ⊆ col span(Q₂Π)
```

Sims's own `gensys.m` tests the stronger `rank(Q₂Π) ≥ n_unstable` (full row rank), which is
sufficient but not necessary — it declares non-existence for models where `Q₂Ψ` happens to lie
in a deficient span. Both are reported: `existence` is the span condition, `full_row_rank` the
sufficient one.

**Uniqueness** — no expectational-error direction may move the stable block while being left
free by the unstable block:

```
row span(Q₁Π) ⊆ row span(Q₂Π)
```

The singular values of the residual `V₁ − V₂V₂ᴴV₁` (with `V₁`, `V₂` orthonormal bases of the two
row spaces) are the **sines of the principal angles** between them, so they live in `[0, 1]` and
`rank_rtol` is a genuine angle cutoff rather than a scale-dependent guess: a truly loose
direction registers a singular value near 1, orders of magnitude above any sane threshold.

Returns `(eu, n_loose, rank_Q2Pi, rank_Q1Pi, existence_residual, full_row_rank)`, where
`eu = [existence, uniqueness]` with `1 = yes`.
"""
function _sims_rank_eu(Qp::AbstractMatrix, nstab::Int, Psi::AbstractMatrix,
                       Pi::AbstractMatrix;
                       rank_rtol::Real=_qz_default_rank_rtol(
                           promote_type(eltype(Qp), eltype(Psi), eltype(Pi))))
    N = size(Qp, 1)
    nunstab = N - nstab
    Q1 = Qp[1:nstab, :]
    Q2 = Qp[nstab+1:N, :]
    Q2Pi = Q2 * Pi
    Q2Psi = Q2 * Psi
    Q1Pi = Q1 * Pi

    U2, V2, r2 = _orth_basis(Q2Pi, rank_rtol)

    # --- Existence: is every column of Q₂Ψ in the column span of Q₂Π? ---
    # A zero `nz` means the unstable block carries no shock at all, so there is nothing to
    # offset and existence is automatic (this also covers nunstab == 0, where Q₂Ψ is empty).
    nz = norm(Q2Psi)
    exist_resid = nz > 0 ? norm(Q2Psi - U2 * (U2' * Q2Psi)) / nz :
                           zero(real(float(promote_type(eltype(Qp), eltype(Psi)))))
    exists = exist_resid <= rank_rtol

    # --- Uniqueness: is the row span of Q₁Π inside the row span of Q₂Π? ---
    _, V1, r1 = _orth_basis(Q1Pi, rank_rtol)
    n_loose = if r1 == 0
        0                          # no expectational error reaches the stable block
    elseif r2 == 0
        r1                         # ... and none of them is pinned down
    else
        loose = V1 - V2 * (V2' * V1)
        # Singular values here are sines of principal angles ∈ [0,1]; no rescaling needed.
        sv = svdvals(loose)
        count(s -> s > rank_rtol, sv)
    end

    return (eu=[exists ? 1 : 0, n_loose == 0 ? 1 : 0],
            n_loose=n_loose, rank_Q2Pi=r2, rank_Q1Pi=r1,
            existence_residual=exist_resid, full_row_rank=(r2 >= nunstab))
end

"""
    _sims_augmented_system(f_0, f_1, f_lead, f_ε; lead_rtol=1e-10) → (Γ0, Γ1, Ψ, Π, fwd)

Rewrite `f_lead·E_t[y_{t+1}] + f_0·y_t + f_1·y_{t-1} + f_ε·ε_t = 0` in the Sims canonical form
`Γ0 s_t = Γ1 s_{t-1} + Ψ ε_t + Π η_t`, which is what the rank conditions are stated over.

With `ξ_t = E_t[y_{t+1}]` restricted to the variables that ACTUALLY appear with a lead
(`fwd = {j : f_lead[:,j] ≠ 0}`, `k = |fwd|`) and `s_t = [y_t; ξ_t]`:

```
Γ0 = [ f_0     f_lead[:,fwd] ]   Γ1 = [ -f_1   0  ]   Ψ = [ -f_ε ]   Π = [ 0  ]
     [ E_fwd   0             ]        [  0     I  ]       [  0   ]       [ I_k ]
```

where the second block row is the definition `y_t[fwd] = ξ_{t-1} + η_t`.

Restricting to `fwd` is not an optimization — it is required for correctness. Giving every
variable an expectational error would hand the uniqueness test `k = n` free errors, most of them
attached to no lead at all, and those spurious errors register as loose directions: the model
would be declared indeterminate purely because of how the system was written down ([T124]).

The pencil `(Γ1, Γ0)` has the same finite generalized eigenvalues as the companion pencil of the
quadratic, since `det(Γ1 − μΓ0) = ±det(f_lead·μ² + f_0·μ + f_1)`.
"""
function _sims_augmented_system(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
                                f_lead::AbstractMatrix{T}, f_ε::AbstractMatrix{T};
                                lead_rtol::Real=_qz_default_lead_rtol(T)) where {T<:AbstractFloat}
    n = size(f_0, 1)
    scale = maximum(abs, f_lead; init=zero(T))
    tol = T(lead_rtol) * max(one(T), scale)
    fwd = [j for j in 1:n if maximum(abs, view(f_lead, :, j); init=zero(T)) > tol]
    k = length(fwd)
    n_eps = size(f_ε, 2)

    Gamma0 = zeros(T, n + k, n + k)
    Gamma0[1:n, 1:n] = f_0
    Gamma1 = zeros(T, n + k, n + k)
    Gamma1[1:n, 1:n] = -f_1
    Psi = zeros(T, n + k, n_eps)
    Psi[1:n, :] = -f_ε
    Pi = zeros(T, n + k, k)
    @inbounds for (i, j) in enumerate(fwd)
        Gamma0[1:n, n+i] = view(f_lead, :, j)
        Gamma0[n+i, j] = one(T)          # E_fwd selection row
        Gamma1[n+i, n+i] = one(T)        # ξ_{t-1}
        Pi[n+i, i] = one(T)              # η_t
    end
    return (Gamma0, Gamma1, Psi, Pi, fwd)
end

"""
    _static_eliminate_qr(f0, f1, flead, fε; lead_rtol=1e-10) → NamedTuple

Identify static variables `S` (zero columns in both `f1` and `flead`) and eliminate them
via pivoted Householder QR of `f0[:, S]` when well-conditioned (#1053).

Multiplying `f_lead·E_t[y_{t+1}] + f_0·y_t + f_1·y_{t-1} + f_ε·ε_t = 0` on the left by `Q'`
decouples the system into `n_s` triangular static recovery equations (top rows) and a
reduced `n_d × n_d` dynamic quadratic (`n_d = n - n_s`, bottom rows). Both the dynamic
solvent and the Sims (2002) rank conditions are algebraically invariant under this orthogonal
reduction.
"""
function _static_eliminate_qr(f0::Matrix{T}, f1::Matrix{T},
                              flead::Matrix{T}, fε::Matrix{T};
                              lead_rtol::Real=_qz_default_lead_rtol(T)) where {T<:AbstractFloat}
    n = size(f0, 1)
    n == 0 && return (eliminated=false, S=Int[], D=Int[], F_qr=nothing,
                      Q1_f0D=zeros(T, 0, 0), Q1_f1D=zeros(T, 0, 0),
                      Q1_flD=zeros(T, 0, 0), Q1_fe=zeros(T, 0, size(fε, 2)),
                      f0_d=f0, f1_d=f1, fl_d=flead, fε_d=fε)

    scale_f1 = maximum(abs, f1; init=zero(T))
    scale_fl = maximum(abs, flead; init=zero(T))
    tol_1 = max(T(1e-14), T(10) * eps(T)) * max(one(T), scale_f1)
    tol_l = T(lead_rtol) * max(one(T), scale_fl)

    S = Int[]
    D = Int[]
    @inbounds for j in 1:n
        has_lag = maximum(abs, view(f1, :, j); init=zero(T)) > tol_1
        has_lead = maximum(abs, view(flead, :, j); init=zero(T)) > tol_l
        if !has_lag && !has_lead
            push!(S, j)
        else
            push!(D, j)
        end
    end

    n_s = length(S)
    n_d = length(D)
    if n_s == 0
        return (eliminated=false, S=S, D=D, F_qr=nothing,
                Q1_f0D=zeros(T, 0, n), Q1_f1D=zeros(T, 0, n),
                Q1_flD=zeros(T, 0, n), Q1_fe=zeros(T, 0, size(fε, 2)),
                f0_d=f0, f1_d=f1, fl_d=flead, fε_d=fε)
    end

    F_qr = qr(f0[:, S], ColumnNorm())
    r_max = abs(F_qr.R[1, 1])
    r_min = abs(F_qr.R[n_s, n_s])
    if !(r_max > zero(T) && r_min > _qz_default_lead_rtol(T) * r_max)
        # Rank-deficient or ill-conditioned static block — keep full dynamic system.
        return (eliminated=false, S=Int[], D=collect(1:n), F_qr=nothing,
                Q1_f0D=zeros(T, 0, n), Q1_f1D=zeros(T, 0, n),
                Q1_flD=zeros(T, 0, n), Q1_fe=zeros(T, 0, size(fε, 2)),
                f0_d=f0, f1_d=f1, fl_d=flead, fε_d=fε)
    end

    Q_fe = lmul!(F_qr.Q', copy(fε))
    if n_d == 0
        return (eliminated=true, S=S, D=D, F_qr=F_qr,
                Q1_f0D=zeros(T, n_s, 0), Q1_f1D=zeros(T, n_s, 0),
                Q1_flD=zeros(T, n_s, 0), Q1_fe=Q_fe,
                f0_d=zeros(T, 0, 0), f1_d=zeros(T, 0, 0),
                fl_d=zeros(T, 0, 0), fε_d=zeros(T, 0, size(fε, 2)))
    end

    Q_f0D = lmul!(F_qr.Q', f0[:, D])
    Q_f1D = lmul!(F_qr.Q', f1[:, D])
    Q_flD = lmul!(F_qr.Q', flead[:, D])

    top = 1:n_s
    bot = (n_s + 1):n
    return (eliminated=true, S=S, D=D, F_qr=F_qr,
            Q1_f0D=Q_f0D[top, :], Q1_f1D=Q_f1D[top, :],
            Q1_flD=Q_flD[top, :], Q1_fe=Q_fe[top, :],
            f0_d=Q_f0D[bot, :], f1_d=Q_f1D[bot, :],
            fl_d=Q_flD[bot, :], fε_d=Q_fe[bot, :])
end

"""
    _select_real_subspace_blocks(S, mags, nstab_red, target) → Union{Nothing,BitVector}

Select `target` stable columns from the first `nstab_red` columns of an ordered real Schur
matrix `S` without splitting any `2 × 2` conjugate-eigenvalue block, preferring smallest
eigenvalue moduli. Used only on indeterminate systems (`nstab_red > n_d`).
"""
function _select_real_subspace_blocks(S::AbstractMatrix{T}, mags::AbstractVector{<:Real},
                                      nstab_red::Int, target::Int) where {T<:AbstractFloat}
    N = size(S, 1)
    blocks1 = Tuple{Float64,Int}[]
    blocks2 = Tuple{Float64,Int}[]
    i = 1
    while i <= nstab_red
        if i < nstab_red && !iszero(S[i + 1, i])
            push!(blocks2, (Float64(max(mags[i], mags[i + 1])), i))
            i += 2
        else
            push!(blocks1, (Float64(mags[i]), i))
            i += 1
        end
    end
    sort!(blocks1; by = first)
    sort!(blocks2; by = first)

    # Parity check: a real invariant subspace of odd dimension requires at least one 1×1 block.
    if isodd(target) && isempty(blocks1)
        return nothing
    end

    sel = falses(N)
    chosen = 0
    i1 = 1
    i2 = 1
    n1 = length(blocks1)
    n2 = length(blocks2)
    while chosen < target
        rem = target - chosen
        can1 = i1 <= n1
        can2 = (i2 <= n2) && (rem >= 2)
        # Keep parity feasible if picking a 1×1 block leaves an odd remainder with no 1×1 left.
        if can1 && can2
            if blocks1[i1][1] <= blocks2[i2][1]
                if rem - 1 == 0 || (i1 + 1 <= n1) || iseven(rem - 1)
                    sel[blocks1[i1][2]] = true
                    i1 += 1
                    chosen += 1
                else
                    # Taking the smaller 1×1 root leaves an odd remainder with no 1×1
                    # block left — fall through to complex Schur to split the 2×2 block
                    # (e.g., defective double unit root λ·(λ-1)²) instead of dropping λ=0.
                    return nothing
                end
            else
                idx = blocks2[i2][2]
                sel[idx] = true
                sel[idx + 1] = true
                i2 += 1
                chosen += 2
            end
        elseif can1
            sel[blocks1[i1][2]] = true
            i1 += 1
            chosen += 1
        elseif can2
            idx = blocks2[i2][2]
            sel[idx] = true
            sel[idx + 1] = true
            i2 += 1
            chosen += 2
        else
            return nothing
        end
    end
    return sel
end

"""
    _extract_solvent_from_real_schur(Fo, f0_d, f1_d, fl_d, n_d, nstab_red) → (G_d, zy_ok)

Extract the dynamic solvent `G_d = Z_y · (T_11⁻¹ S_11) · Z_y⁻¹` directly from the ordered
real generalized Schur decomposition `Fo` of `(Γ1_d, Γ0_d)` (#1053).
"""
function _extract_solvent_from_real_schur(Fo, f0_d::Matrix{T}, f1_d::Matrix{T},
                                          fl_d::Matrix{T}, n_d::Int,
                                          nstab_red::Int) where {T<:AbstractFloat}
    n_d == 0 && return (zeros(T, 0, 0), true)
    scale_d = max(norm(f0_d, Inf), norm(f1_d, Inf), norm(fl_d, Inf), one(T))

    function _solve_from_block(Z_sub::AbstractMatrix{T}, S_sub::AbstractMatrix{T},
                               T_sub::AbstractMatrix{T})
        F_T = lu(Matrix{T}(T_sub); check=false)
        issuccess(F_T) || return (zeros(T, n_d, n_d), false)
        F_Z = lu(Matrix{T}(Z_sub); check=false)
        issuccess(F_Z) || return (zeros(T, n_d, n_d), false)
        dZ = abs.(diag(F_Z.U))
        zmax = maximum(dZ; init=zero(T))
        zmin = minimum(dZ; init=zero(T))
        z_rtol = max(T(1e-9), T(100) * eps(T))
        if !(zmax > zero(T)) || (zmin <= z_rtol * zmax && rank(Z_sub) < n_d)
            return (zeros(T, n_d, n_d), false)
        end
        H = F_T \ Matrix{T}(S_sub)
        G_try = (Matrix{T}(Z_sub) * H) / F_Z
        all(isfinite, G_try) || return (zeros(T, n_d, n_d), false)
        return (Matrix{T}(G_try), true)
    end

    if nstab_red == n_d
        return _solve_from_block(view(Fo.Z, 1:n_d, 1:n_d),
                                 view(Fo.S, 1:n_d, 1:n_d),
                                 view(Fo.T, 1:n_d, 1:n_d))
    end

    # Indeterminate case (nstab_red > n_d): first try a real n_d-dim invariant subspace.
    sel = _select_real_subspace_blocks(Fo.S, abs.(Fo.values), nstab_red, n_d)
    if sel !== nothing
        Fo_sub = LinearAlgebra.ordschur(Fo, sel)
        G_try, ok = _solve_from_block(view(Fo_sub.Z, 1:n_d, 1:n_d),
                                      view(Fo_sub.S, 1:n_d, 1:n_d),
                                      view(Fo_sub.T, 1:n_d, 1:n_d))
        if ok
            res_d = maximum(abs.(fl_d * (G_try * G_try) + f0_d * G_try + f1_d); init=zero(T))
            res_tol_d = max(T(1e-6), T(10) * default_abstol(T))
            if res_d <= res_tol_d * scale_d
                return (G_try, true)
            end
        end
    end

    # Complex fallback on the compact nstab_red × nstab_red stable block (handles defective
    # double unit roots whose 2×2 real Schur block splits a Jordan chain, e.g. λ·(λ-1)²).
    CT = Complex{T}
    S_st = Matrix{CT}(view(Fo.S, 1:nstab_red, 1:nstab_red))
    T_st = Matrix{CT}(view(Fo.T, 1:nstab_red, 1:nstab_red))
    Fc = LinearAlgebra.schur(S_st, T_st)
    ord = sortperm(abs.(Fc.values))
    sel_c = falses(nstab_red)
    for k in 1:n_d
        sel_c[ord[k]] = true
    end
    Fco = LinearAlgebra.ordschur(Fc, sel_c)
    Zy_c = Matrix{CT}(view(Fo.Z, 1:n_d, 1:nstab_red)) * view(Fco.Z, :, 1:n_d)
    if rank(Zy_c) < n_d
        return (zeros(T, n_d, n_d), false)
    end
    F_Tc = lu(Matrix{CT}(view(Fco.T, 1:n_d, 1:n_d)); check=false)
    issuccess(F_Tc) || return (zeros(T, n_d, n_d), false)
    H_c = F_Tc \ Matrix{CT}(view(Fco.S, 1:n_d, 1:n_d))
    G_c = (Zy_c * H_c) / Zy_c
    G_real = Matrix{T}(real.(G_c))
    return (G_real, all(isfinite, G_real))
end

"""
    _sims_existence_uniqueness(f_0, f_1, f_lead, f_ε; divhat, rank_rtol=1e-8) → NamedTuple

Sims (2002) determinacy verdict for the quadratic system `f_lead·G² + f_0·G + f_1 = 0`.
Eliminates static variables via pivoted QR (`_static_eliminate_qr`), builds the reduced
Sims canonical form (`_sims_augmented_system`), orders its real QZ by the stable/unstable
split at `divhat`, and applies the rank conditions (`_sims_rank_eu`).

`divhat` is passed in already placed by `_place_divhat` so the caller's near-unit-root
warning fires exactly once.
"""
function _sims_existence_uniqueness(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
                                    f_lead::AbstractMatrix{T}, f_ε::AbstractMatrix{T};
                                    divhat::Real,
                                    rank_rtol::Real=_qz_default_rank_rtol(T)) where {T<:AbstractFloat}
    n = size(f_0, 1)
    n == 0 && return (eu=[1, 1], n_loose=0, rank_Q2Pi=0, rank_Q1Pi=0,
                      existence_residual=0.0, full_row_rank=true, nstab=0, n_expect=0)

    elim = _static_eliminate_qr(Matrix{T}(f_0), Matrix{T}(f_1),
                                Matrix{T}(f_lead), Matrix{T}(f_ε))
    n_s = length(elim.S)
    n_s_stab = zero(T) < T(divhat) ? n_s : 0

    if isempty(elim.D)
        return (eu=[1, 1], n_loose=0, rank_Q2Pi=0, rank_Q1Pi=0,
                existence_residual=0.0, full_row_rank=true, nstab=n_s_stab, n_expect=0)
    end

    Gamma0, Gamma1, Psi, Pi, fwd = _sims_augmented_system(
        elim.f0_d, elim.f1_d, elim.fl_d, elim.fε_d)
    F = LinearAlgebra.schur(Matrix{T}(Gamma1), Matrix{T}(Gamma0))
    stable = BitVector(abs.(F.values) .< divhat)
    Fo = LinearAlgebra.ordschur(F, stable)
    nstab_red = count(stable)

    res = _sims_rank_eu(Fo.Q', nstab_red, Psi, Pi; rank_rtol=rank_rtol)
    return (res..., nstab=nstab_red + n_s_stab, n_expect=length(fwd))
end

"""
    _solve_qz_quadratic(f_0, f_1, f_lead, f_ε; div=1.0 + 1e-8, cluster_tol=1e-6)
        → (G, impact, eigenvalues, n_stable, eu, residual, eu_count, sims, sparse)

Solve the quadratic matrix equation `f_lead·G² + f_0·G + f_1 = 0` for the unique stable
solvent `G` (`n × n`) and recover the shock impact `M = -(f_0 + f_lead·G)⁻¹·f_ε`.

Eliminates static variables (zero in both `f_1` and `f_lead`) via pivoted orthogonal QR
(`_static_eliminate_qr`), then performs a **single real generalized Schur (QZ) decomposition**
of the reduced `(n_d + k) × (n_d + k)` Sims canonical pencil `(Γ1_d, Γ0_d)` to extract BOTH
the Sims (2002) existence/uniqueness rank verdict (`_sims_rank_eu`) and the dynamic solvent
`G_d = Z_y·(T_11⁻¹·S_11)·Z_y⁻¹`, followed by triangular static back-recovery (#1053).

Determinacy `eu` is the **Sims (2002) existence/uniqueness rank verdict**, not a root count.
`eu_count` (`n_stable == n` → `[1,1]`; `> n` → `[1,0]`; `< n` → `[0,0]`) is retained for
diagnostics. `residual = ‖f_lead·G² + f_0·G + f_1‖∞` self-certifies the recovered `G`.
"""
function _solve_qz_quadratic(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
        f_lead::AbstractMatrix{T}, f_ε::AbstractMatrix{T};
        div::Real=_qz_default_div(T), cluster_tol::Real=_qz_default_cluster_tol(T),
        rank_rtol::Real=_qz_default_rank_rtol(T), sparse::Union{Bool,Symbol}=:auto,
        warn_cluster::Bool=true) where {T<:AbstractFloat}
    f0 = Matrix{T}(f_0); f1 = Matrix{T}(f_1); flead = Matrix{T}(f_lead); fε = Matrix{T}(f_ε)
    n = size(f0, 1)
    n_ε = size(fε, 2)

    # Sparse/structured route ([T270], #1055): preconditioned Newton-GMRES on the quadratic.
    # Only accepted when certified (small residual AND stable solvent); otherwise falls through
    # to the single real QZ core below.
    sparse in (true, false, :auto) || throw(ArgumentError(
        "sparse must be true, false, or :auto; got $sparse"))
    use_sparse = sparse === true ? true :
                 sparse === false ? false : _should_use_sparse_klein(f0, f1, flead)
    if use_sparse
        G_sp, sp_info = _newton_solvent(f0, f1, flead; div=div)
        if G_sp !== nothing
            return _qz_quadratic_finish(f0, f1, flead, fε, G_sp, div, cluster_tol,
                                        rank_rtol, sp_info; warn_cluster=warn_cluster)
        end
        sparse === true && @warn "Sparse Klein did not certify ($(sp_info.reason), relative " *
            "residual $(sp_info.residual)); falling back to the dense QZ core."
    end

    if n == 0
        sims0 = (eu=[1, 1], n_loose=0, rank_Q2Pi=0, rank_Q1Pi=0,
                 existence_residual=0.0, full_row_rank=true, nstab=0, n_expect=0)
        return (G=zeros(T, 0, 0), impact=zeros(T, 0, n_ε), eigenvalues=ComplexF64[],
                n_stable=0, eu=[1, 1], residual=zero(T),
                eu_count=[1, 1], sims=sims0, sparse=nothing)
    end

    scale = max(norm(f0, Inf), norm(f1, Inf), norm(flead, Inf), one(T))

    function _solve_dense_core(use_static_elim::Bool)
        elim = use_static_elim ?
               _static_eliminate_qr(f0, f1, flead, fε) :
               (eliminated=false, S=Int[], D=collect(1:n), F_qr=nothing,
                Q1_f0D=zeros(T, 0, n), Q1_f1D=zeros(T, 0, n),
                Q1_flD=zeros(T, 0, n), Q1_fe=zeros(T, 0, n_ε),
                f0_d=f0, f1_d=f1, fl_d=flead, fε_d=fε)

        S_idx = elim.S
        D_idx = elim.D
        n_s = length(S_idx)
        n_d = length(D_idx)

        # Purely static model (f_1 == 0, f_lead == 0): direct triangular solve, zero QZ.
        if n_d == 0
            divhat = _place_divhat(zeros(T, n_s), div, cluster_tol; warn_cluster=warn_cluster)
            n_stable = zero(T) < T(divhat) ? n_s : 0
            eu_count = n_stable == n ? [1, 1] : [0, 0]
            sims = (eu=copy(eu_count), n_loose=0, rank_Q2Pi=0, rank_Q1Pi=0,
                    existence_residual=0.0, full_row_rank=true,
                    nstab=n_stable, n_expect=0)
            G = zeros(T, n, n)
            impact = zeros(T, n, n_ε)
            if n_ε > 0
                R11 = UpperTriangular(view(elim.F_qr.R, 1:n_s, 1:n_s))
                impact[S_idx[elim.F_qr.p], :] = -(R11 \ elim.Q1_fe)
            end
            return (G=G, impact=impact, eigenvalues=zeros(ComplexF64, n_s),
                    n_stable=n_stable, eu=copy(eu_count), residual=zero(T),
                    eu_count=eu_count, sims=sims, sparse=nothing, zy_ok=true)
        end

        # Single real QZ on the reduced (n_d + k) × (n_d + k) Sims canonical pencil (#1053).
        Gamma0_d, Gamma1_d, Psi_d, Pi_d, fwd_d = _sims_augmented_system(
            elim.f0_d, elim.f1_d, elim.fl_d, elim.fε_d)
        F = LinearAlgebra.schur(Matrix{T}(Gamma1_d), Matrix{T}(Gamma0_d))
        mags = abs.(F.values)
        divhat = _place_divhat(mags, div, cluster_tol; warn_cluster=warn_cluster)

        stable_red = BitVector(mags .< T(divhat))
        nstab_red = count(stable_red)
        n_s_stab = zero(T) < T(divhat) ? n_s : 0
        n_stable = nstab_red + n_s_stab

        Fo = LinearAlgebra.ordschur(F, stable_red)
        sims_res = _sims_rank_eu(Fo.Q', nstab_red, Psi_d, Pi_d; rank_rtol=rank_rtol)
        sims = (sims_res..., nstab=n_stable, n_expect=length(fwd_d))
        eu = copy(sims.eu)
        eu_count = n_stable == n ? [1, 1] : (n_stable > n ? [1, 0] : [0, 0])

        G = zeros(T, n, n)
        zy_ok = true
        G_d = zeros(T, n_d, n_d)
        if nstab_red >= n_d
            G_d, zy_ok = _extract_solvent_from_real_schur(
                Fo, elim.f0_d, elim.f1_d, elim.fl_d, n_d, nstab_red)
            if zy_ok
                G[D_idx, D_idx] .= G_d
                if elim.eliminated
                    R11 = UpperTriangular(view(elim.F_qr.R, 1:n_s, 1:n_s))
                    rhs_G_s = -(elim.Q1_flD * (G_d * G_d) + elim.Q1_f0D * G_d + elim.Q1_f1D)
                    G[S_idx[elim.F_qr.p], D_idx] = R11 \ rhs_G_s
                end
            else
                eu = [eu[1], 0]
            end
        else
            # Fewer stable roots than dynamic states: no stable solvent exists.
            eu = [0, 0]
        end

        impact = if n_ε == 0
            zeros(T, n, 0)
        elseif elim.eliminated && nstab_red >= n_d && zy_ok
            try
                A_d = elim.f0_d + elim.fl_d * G_d
                M_d = Matrix{T}(-(A_d \ elim.fε_d))
                R11 = UpperTriangular(view(elim.F_qr.R, 1:n_s, 1:n_s))
                rhs_M_s = -((elim.Q1_flD * G_d + elim.Q1_f0D) * M_d + elim.Q1_fe)
                M_full = zeros(T, n, n_ε)
                M_full[D_idx, :] .= M_d
                M_full[S_idx[elim.F_qr.p], :] = R11 \ rhs_M_s
                M_full
            catch
                fill(T(NaN), n, n_ε)
            end
        else
            A = f0 + flead * G
            try
                Matrix{T}(-(A \ fε))
            catch
                fill(T(NaN), n, n_ε)
            end
        end

        residual = maximum(abs.(flead * G * G + f0 * G + f1); init=zero(T))
        eigs = n_s > 0 ? vcat(Vector{ComplexF64}(F.values), zeros(ComplexF64, n_s)) :
                         Vector{ComplexF64}(F.values)
        return (G=G, impact=impact, eigenvalues=eigs, n_stable=n_stable, eu=eu,
                residual=residual, eu_count=eu_count, sims=sims, sparse=nothing,
                zy_ok=zy_ok)
    end

    res = _solve_dense_core(true)
    # Safety net: if static elimination ever degraded accuracy on an edge-case pencil, retry
    # on the unreduced (n + k) real Sims pencil.
    res_tol = max(T(1e-6), T(10) * default_abstol(T))
    if res.n_stable >= n && res.zy_ok &&
       (!isfinite(res.residual) || res.residual > res_tol * scale)
        res_full = _solve_dense_core(false)
        if isfinite(res_full.residual) && res_full.residual < res.residual
            res = res_full
        end
    end

    return (G=res.G, impact=res.impact, eigenvalues=res.eigenvalues,
            n_stable=res.n_stable, eu=res.eu, residual=res.residual,
            eu_count=res.eu_count, sims=res.sims, sparse=nothing)
end

"""
    _qz_quadratic_finish(f0, f1, flead, fε, G, div, cluster_tol, rank_rtol, sparse_info) → NamedTuple

Assemble the `_solve_qz_quadratic` return value from an already-computed solvent `G`, used by
the sparse route ([T270]).

The determinacy verdict and the diagnostic eigenvalues still come from the same places as on
the dense route — `eu` from the Sims (2002) rank test, the eigenvalues from `G` itself — so the
two routes agree on everything but how `G` was found. `n_stable` is reported as the number of
stable eigenvalues of `G` (which is `n` by construction, since an unstable solvent is rejected),
and `eu_count` is the Blanchard-Kahn reading of that.
"""
function _qz_quadratic_finish(f0::Matrix{T}, f1::Matrix{T}, flead::Matrix{T}, fε::Matrix{T},
                              G::Matrix{T}, div::Real, cluster_tol::Real, rank_rtol::Real,
                              sparse_info; warn_cluster::Bool=true) where {T<:AbstractFloat}
    n = size(f0, 1)
    divhat = _place_divhat(abs.(eigvals(G)), div, cluster_tol; warn_cluster=warn_cluster)
    sims = _sims_existence_uniqueness(f0, f1, flead, fε; divhat=divhat, rank_rtol=rank_rtol)

    A = f0 + flead * G
    impact = try
        Matrix{T}(-(A \ fε))
    catch
        fill(T(NaN), n, size(fε, 2))
    end
    residual = maximum(abs.(flead * G * G + f0 * G + f1); init = zero(T))
    eigs = Vector{ComplexF64}(eigvals(G))
    n_stable = count(<(divhat), abs.(eigs))

    return (G=G, impact=impact, eigenvalues=eigs, n_stable=n_stable,
            eu=copy(sims.eu), residual=residual,
            eu_count=(n_stable == n ? [1, 1] : [1, 0]), sims=sims, sparse=sparse_info)
end

"""
    _zy_t_invertible(Z_sub, T_sub, n_d) -> Bool

Fast invertibility check matching `_extract_solvent_from_real_schur`'s `zy_ok`
predicate without forming the dynamic solvent `G_d` or shock impact.
"""
@inline function _zy_t_invertible(Z_sub::AbstractMatrix{T},
                                  T_sub::AbstractMatrix{T},
                                  n_d::Int) where {T<:AbstractFloat}
    F_T = lu(Matrix{T}(T_sub); check=false)
    issuccess(F_T) || return false
    F_Z = lu(Matrix{T}(Z_sub); check=false)
    issuccess(F_Z) || return false
    dZ = abs.(diag(F_Z.U))
    zmax = maximum(dZ; init=zero(T))
    zmin = minimum(dZ; init=zero(T))
    z_rtol = max(T(1e-9), T(100) * eps(T))
    if !(zmax > zero(T)) || (zmin <= z_rtol * zmax && rank(Z_sub) < n_d)
        return false
    end
    return true
end

"""
    _solve_qz_eu_only(f_0, f_1, f_lead, f_ε; div=1.0+1e-8, cluster_tol=1e-6,
                      rank_rtol=1e-8) -> Vector{Int}

Compute only the Sims (2002) `[existence, uniqueness]` determinacy pair `eu`
for `f_lead·G² + f_0·G + f_1 = 0`, matching `_solve_qz_quadratic(...).eu`
while skipping full solvent extraction, static back-recovery, shock impact,
quadratic residual evaluation, `eigvals(G1)`, and UC fallback (#1085).
"""
function _solve_qz_eu_only(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
                           f_lead::AbstractMatrix{T}, f_ε::AbstractMatrix{T};
                           div::Real=_qz_default_div(T),
                           cluster_tol::Real=_qz_default_cluster_tol(T),
                           rank_rtol::Real=_qz_default_rank_rtol(T),
                           warn_cluster::Bool=false) where {T<:AbstractFloat}
    f0 = Matrix{T}(f_0); f1 = Matrix{T}(f_1); flead = Matrix{T}(f_lead); fε = Matrix{T}(f_ε)
    n = size(f0, 1)
    n == 0 && return [1, 1]

    elim = _static_eliminate_qr(f0, f1, flead, fε)
    n_s = length(elim.S)
    n_d = length(elim.D)

    if n_d == 0
        divhat = _place_divhat(zeros(T, n_s), div, cluster_tol; warn_cluster=warn_cluster)
        n_stable = zero(T) < T(divhat) ? n_s : 0
        return n_stable == n ? [1, 1] : [0, 0]
    end

    Gamma0_d, Gamma1_d, Psi_d, Pi_d, _ = _sims_augmented_system(
        elim.f0_d, elim.f1_d, elim.fl_d, elim.fε_d)
    F = LinearAlgebra.schur(Matrix{T}(Gamma1_d), Matrix{T}(Gamma0_d))
    mags = abs.(F.values)
    divhat = _place_divhat(mags, div, cluster_tol; warn_cluster=warn_cluster)

    stable_red = BitVector(mags .< T(divhat))
    nstab_red = count(stable_red)
    Fo = LinearAlgebra.ordschur(F, stable_red)
    sims_res = _sims_rank_eu(Fo.Q', nstab_red, Psi_d, Pi_d; rank_rtol=rank_rtol)
    eu = copy(sims_res.eu)

    if nstab_red < n_d
        return [0, 0]
    end
    if eu[2] == 1
        zy_ok = if nstab_red == n_d
            _zy_t_invertible(view(Fo.Z, 1:n_d, 1:n_d), view(Fo.T, 1:n_d, 1:n_d), n_d)
        else
            _, ok = _extract_solvent_from_real_schur(
                Fo, elim.f0_d, elim.f1_d, elim.fl_d, n_d, nstab_red)
            ok
        end
        zy_ok || (eu = [eu[1], 0])
    end
    return eu
end

"""
    _gensys_qz(spec, ld) -> (; G, impact, eu, …)

Route a linearized DSGE through the companion-QZ core ([`_solve_qz_quadratic`]). `gensys()`
counts determinacy from the (Γ0,Γ1) pencil, which folds the lead Jacobian into Π and drops it,
so its `eu`/`G1`/`impact` are wrong for any forward-looking model. This recovers the raw
Jacobians (`f_0 = Γ0`, `f_1 = -Γ1`, `f_lead` directly from `spec`, `f_ε = -Ψ`) and solves the
correct companion pencil — mirroring the split already used in `solve(:gensys)`. Use `.G` (not
`.G1`), `.impact`, `.eu`.
"""
function _gensys_qz(spec::_CompiledSpec{T}, ld::LinearDSGE{T};
                    div::Real=_qz_default_div(T),
                    cluster_tol::Real=_qz_default_cluster_tol(T),
                    rank_rtol::Real=_qz_default_rank_rtol(T),
                    warn_cluster::Bool=true) where {T<:AbstractFloat}
    f_0, f_1, f_ε, _ = _extract_raw_jacobians(ld)
    f_lead = _dsge_jacobian(spec, spec.steady_state, :lead)
    return _solve_qz_quadratic(f_0, f_1, f_lead, f_ε;
                               div=div, cluster_tol=cluster_tol,
                               rank_rtol=rank_rtol, warn_cluster=warn_cluster)
end
