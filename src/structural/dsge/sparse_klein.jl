# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — sparse/structured linear DSGE solution ([T270], #1055)
#
# Solves the quadratic matrix equation
#
#     f_lead·G² + f_0·G + f_1 = 0
#
# via left-preconditioned Newton-GMRES restricted to the lagged-state columns `L_idx`
# (`G[:, j] = 0` identically whenever `f_1[:, j] = 0`). At iterate `G_k`, the Newton step
#
#     A_k·ΔG_L + f_lead[:, F_idx]·(ΔG_L[F_idx, :]·G_LL) = −R_L,    A_k = f_0 + f_lead·G_k
#
# is left-preconditioned by `F_A = lu(A_k)`, yielding
#
#     ΔG_L + B_F·(ΔG_L[F_idx, :]·G_LL) = −F_A⁻¹·R_L,    B_F = F_A⁻¹·f_lead[:, F_idx].
#
# For any well-separated determinate model (`|λ_stable| < 1 < |λ_unstable|`), the eigenvalues
# of the preconditioned operator lie in the disk `|z − 1| ≤ ρ_stable / ρ_unstable < 1`, so
# Krylov convergence takes only a handful of BLAS-3 matvecs per Newton step. When a model has
# unit roots or near-unit-circle eigenvalues that stall GMRES or Newton, tight stagnation and
# matvec budgets abort quickly and hand off to the dense QZ core instead of hanging (#1055).
#
# ## Why this is safe
#
# Newton finds *a* solvent, not necessarily the stable one, and its basin depends on the
# starting point (`G = 0` here). So the result is only accepted when it is certified: the
# residual must be small AND `G` must be stable (`max|eig(G)| < div`). Otherwise the dense
# QZ core runs and its answer is used. The determinacy verdict is never taken from this path.
#
# References:
#   Klein, P. (2000). Using the generalized Schur form to solve a multivariate linear rational
#     expectations model. Journal of Economic Dynamics and Control 24(10), 1405-1423.
#   Kamenik, O. (2005). Solving SDGE models: a new algorithm for the Sylvester equation.
#     Computational Economics 25(1-2), 167-187.


"""
    _sparse_density(mats...) → Float64

Fraction of structurally nonzero entries across the supplied matrices. Used by the routing
heuristic; returns `1.0` for empty input so a degenerate model never looks sparse.
"""
function _sparse_density(mats...)
    total = 0
    nz = 0
    for A in mats
        total += length(A)
        nz += count(!iszero, A)
    end
    return total == 0 ? 1.0 : nz / total
end

"""
    _dynamic_pencil_dim(f_1, f_lead; lead_rtol=1e-14) → (n_d, n_fwd)

Count dynamic variables `n_d` (columns nonzero in `f_1` or `f_lead`, i.e., remaining
after static-variable elimination) and forward-looking variables `n_fwd` (columns
nonzero in `f_lead`). The post-elimination real Sims QZ pencil has dimension `n_d + n_fwd`.
"""
function _dynamic_pencil_dim(f_1::AbstractMatrix, f_lead::AbstractMatrix;
                             lead_rtol::Real=1e-14)
    n = size(f_1, 2)
    n == 0 && return (0, 0)
    scale_f1 = maximum(abs, f_1; init=0.0)
    scale_fl = maximum(abs, f_lead; init=0.0)
    tol_1 = 1e-14 * max(1.0, scale_f1)
    tol_l = Float64(lead_rtol) * max(1.0, scale_fl)
    n_d = 0
    n_fwd = 0
    @inbounds for j in 1:n
        has_lag = maximum(abs, view(f_1, :, j); init=0.0) > tol_1
        has_lead = maximum(abs, view(f_lead, :, j); init=0.0) > tol_l
        (has_lag || has_lead) && (n_d += 1)
        has_lead && (n_fwd += 1)
    end
    return (n_d, n_fwd)
end

"""
    _should_use_sparse_klein(f_0, f_1, f_lead; min_n=600, max_density=0.05) → Bool

Routing heuristic for the `:auto` sparse path (#1083): gate on the post-elimination
dynamic Sims QZ pencil size `n_d + n_fwd >= min_n` (calibrated to the real reduced-QZ
crossover) and structural sparsity `<= max_density`, so models like FRB/US (`n = 428`,
`n_d + n_fwd ≈ 336`) go straight to the fast reduced real QZ core without paying
`_newton_solvent` fallback overhead. Explicit `sparse=true` remains available at any size.
"""
function _should_use_sparse_klein(f_0::AbstractMatrix, f_1::AbstractMatrix,
                                  f_lead::AbstractMatrix;
                                  min_n::Int=600, max_density::Real=0.05)
    n_d, n_fwd = _dynamic_pencil_dim(f_1, f_lead)
    (n_d + n_fwd) >= min_n || return false
    return _sparse_density(f_0, f_1, f_lead) <= max_density
end

"""
    _sparse_klein_gmres!(matvec!, rhs, total; tol, restart, max_outer, max_matvecs)
        → (x, ok, rel_resid, matvecs)

Silent, stagnation-guarded restarted GMRES dedicated to `_newton_solvent` (#1055).
Never emits perturbation `@warn` messages and exits immediately on breakdown, non-finite
residuals, insufficient outer residual reduction (`> 0.7×` over a full restart cycle), or
matvec-budget exhaustion so callers can cleanly fall back to the dense QZ core.
"""
function _sparse_klein_gmres!(matvec!, rhs::AbstractVector{T}, total::Int;
                              tol::T=default_abstol(T), restart::Int=min(30, total),
                              max_outer::Int=4, max_matvecs::Int=120) where {T<:AbstractFloat}
    rhs_norm = norm(rhs)
    rhs_norm == 0 && return (zeros(T, total), true, zero(T), 0)
    isfinite(rhs_norm) || return (zeros(T, total), false, T(Inf), 0)

    m = max(1, min(restart, total))
    x = zeros(T, total)
    r = copy(rhs)
    buf = similar(r)
    V = Matrix{T}(undef, total, m + 1)
    H = zeros(T, m + 1, m)
    cs = Vector{T}(undef, m)
    sn = Vector{T}(undef, m)
    g = Vector{T}(undef, m + 1)
    y = Vector{T}(undef, m)

    abs_tol = tol * rhs_norm
    beta_prev = rhs_norm
    matvecs = 0

    for outer in 1:max_outer
        if outer == 1
            beta = rhs_norm
        else
            matvec!(buf, x)
            matvecs += 1
            r .= rhs .- buf
            beta = norm(r)
            isfinite(beta) || return (x, false, T(Inf), matvecs)
            beta <= abs_tol && return (x, true, beta / rhs_norm, matvecs)
            # Stagnation / divergence guard: abort if a full restart cycle did not meaningfully
            # reduce the residual (characteristic of unit-root / near-singular pencils).
            if beta > T(2) * beta_prev || (outer >= 2 && beta > T(0.75) * beta_prev)
                return (x, false, beta / rhs_norm, matvecs)
            end
            beta_prev = beta
        end

        matvecs >= max_matvecs && return (x, false, beta / rhs_norm, matvecs)

        fill!(H, zero(T))
        fill!(g, zero(T))
        @views V[:, 1] .= r ./ beta
        g[1] = beta

        k = 0
        for j in 1:m
            matvecs >= max_matvecs && break
            k = j
            vj1 = view(V, :, j + 1)
            matvec!(vj1, view(V, :, j))
            matvecs += 1

            for i in 1:j
                vi = view(V, :, i)
                hij = dot(vi, vj1)
                H[i, j] = hij
                @. vj1 -= hij * vi
            end
            hnext = norm(vj1)
            H[j + 1, j] = hnext
            if !isfinite(hnext)
                return (x, false, T(Inf), matvecs)
            end
            if hnext > eps(T) * max(one(T), beta)
                vj1 ./= hnext
            end

            for i in 1:(j - 1)
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            end

            denom = hypot(H[j, j], H[j + 1, j])
            if !(denom > eps(T) * max(one(T), beta))
                k = j - 1
                break
            end
            cs[j] = H[j, j] / denom
            sn[j] = H[j + 1, j] / denom
            H[j, j] = denom
            H[j + 1, j] = zero(T)
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            abs(g[j + 1]) <= abs_tol && break
        end

        k == 0 && return (x, false, beta / rhs_norm, matvecs)

        @inbounds for i in k:-1:1
            acc = g[i]
            for l in (i + 1):k
                acc -= H[i, l] * y[l]
            end
            piv = H[i, i]
            if !(abs(piv) > eps(T) * max(one(T), beta))
                return (x, false, beta / rhs_norm, matvecs)
            end
            y[i] = acc / piv
        end

        mul!(x, view(V, :, 1:k), view(y, 1:k), one(T), one(T))

        if abs(g[k + 1]) <= abs_tol
            matvec!(buf, x)
            matvecs += 1
            r .= rhs .- buf
            beta_chk = norm(r)
            isfinite(beta_chk) || return (x, false, T(Inf), matvecs)
            rel = beta_chk / rhs_norm
            rel <= tol && return (x, true, rel, matvecs)
            beta_prev = beta_chk
        end
    end

    matvec!(buf, x)
    matvecs += 1
    rel = norm(rhs .- buf) / rhs_norm
    return (x, isfinite(rel) && rel <= tol, isfinite(rel) ? rel : T(Inf), matvecs)
end

"""
    _newton_solvent(f_0, f_1, f_lead; div, tol=1e-11, maxiter=25, gmres_tol=1e-10,
                    max_matvecs=250) → (G, info)

Stable solvent of `f_lead·G² + f_0·G + f_1 = 0` by left-preconditioned Newton-GMRES restricted
to the lagged-state columns of `G`, starting from `G = 0`.

Returns `(G, info)` with `info` carrying `:ok`, `:residual`, `:iterations`, `:spectral_radius`
and `:reason`. `G` is `nothing` unless the solve **certifies**: the relative residual must
reach `tol` and the spectral radius must be below `div`, because Newton converges to whichever
solvent its basin contains and only the stable one is the model's solution. Stagnation,
singular Jacobians, or matvec-budget exhaustion abort promptly so the caller falls back to
the dense QZ core without hanging (#1055).
"""
function _newton_solvent(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
                         f_lead::AbstractMatrix{T};
                         div::Real=_qz_default_div(T),
                         tol::Real=(T === Float64 ? 1e-11 : max(T(1e-11), T(100) * eps(T))),
                         maxiter::Int=25,
                         gmres_tol::Real=_qz_default_lead_rtol(T), max_matvecs::Int=250) where {T<:AbstractFloat}
    n = size(f_0, 1)
    n == 0 && return (zeros(T, 0, 0),
                      (ok=true, residual=zero(T), iterations=0, spectral_radius=zero(T),
                       reason=:empty))

    scale = max(norm(f_1, Inf), norm(f_0, Inf), one(T))

    # G[:, j] == 0 identically whenever column j of f_1 is zero (non-predetermined variables),
    # and f_lead * X only reads rows F_idx where f_lead has nonzero columns.
    L_idx = Int[j for j in 1:n if any(!iszero, view(f_1, :, j))]
    n_lag = length(L_idx)
    if n_lag == 0
        # Purely forward-looking / static: G = 0 is the exact unique stable solvent.
        return (zeros(T, n, n),
                (ok=true, residual=zero(T), iterations=0, spectral_radius=zero(T),
                 reason=:converged))
    end

    F_idx = Int[j for j in 1:n if any(!iszero, view(f_lead, :, j))]
    n_fwd = length(F_idx)

    f0s = sparse(f_0)
    f1_L = Matrix{T}(f_1[:, L_idx])

    # Step 1 (G = 0): exact linear solve f_0 * G_L = -f_1[:, L_idx] (0 GMRES iterations).
    F0 = T === Float64 ? lu(f0s; check=false) : lu(Matrix{T}(f_0); check=false)
    if !issuccess(F0)
        return (nothing, (ok=false, residual=T(Inf), iterations=1,
                          spectral_radius=T(NaN), reason=:singular_jacobian))
    end
    G_L = -(F0 \ f1_L)
    if !all(isfinite, G_L) || norm(G_L, Inf) > T(1e8) * scale
        return (nothing, (ok=false, residual=T(Inf), iterations=1,
                          spectral_radius=T(Inf), reason=:diverged))
    end

    if n_fwd == 0
        # Purely backward-looking: one linear solve yields the exact solvent.
        resid0 = norm(f0s * G_L + f1_L, Inf) / scale
        if !(resid0 <= tol)
            return (nothing, (ok=false, residual=resid0, iterations=1,
                              spectral_radius=T(NaN), reason=:not_converged))
        end
        G_LL = G_L[L_idx, :]
        rho = maximum(abs, eigvals(G_LL); init=zero(T))
        rho < div || return (nothing, (ok=false, residual=resid0, iterations=1,
                                       spectral_radius=rho, reason=:unstable_solvent))
        G = zeros(T, n, n)
        G[:, L_idx] .= G_L
        return (G, (ok=true, residual=resid0, iterations=1, spectral_radius=rho,
                    reason=:converged))
    end

    fl_F = Matrix{T}(f_lead[:, F_idx])
    G_LL = Matrix{T}(undef, n_lag, n_lag)
    G_FL = Matrix{T}(undef, n_fwd, n_lag)
    R_L = Matrix{T}(undef, n, n_lag)
    A_dense = Matrix{T}(undef, n, n)
    X_F_buf = Matrix{T}(undef, n_fwd, n_lag)
    W_buf = Matrix{T}(undef, n_fwd, n_lag)
    Y_buf = Matrix{T}(undef, n, n_lag)
    total_sub = n * n_lag

    resid = T(Inf)
    best_resid = T(Inf)
    prev_resid = T(Inf)
    stagnant_steps = 0
    total_matvecs = 0
    iters = 1

    for it in 2:maxiter
        iters = it
        @inbounds for c in 1:n_lag
            for r in 1:n_lag
                G_LL[r, c] = G_L[L_idx[r], c]
            end
            for r in 1:n_fwd
                G_FL[r, c] = G_L[F_idx[r], c]
            end
        end
        mul!(W_buf, G_FL, G_LL)
        mul!(R_L, fl_F, W_buf)
        R_L .+= f0s * G_L
        R_L .+= f1_L

        all(isfinite, R_L) || return (nothing, (ok=false, residual=T(Inf), iterations=it,
                                                spectral_radius=T(Inf), reason=:diverged))
        resid = norm(R_L, Inf) / scale
        resid <= tol && break

        if resid < best_resid
            best_resid = resid
        end
        if it > 2
            if resid > T(100) * max(best_resid, one(T))
                return (nothing, (ok=false, residual=resid, iterations=it,
                                  spectral_radius=T(Inf), reason=:diverged))
            end
            if resid >= T(0.8) * prev_resid
                stagnant_steps += 1
                if stagnant_steps >= 2
                    return (nothing, (ok=false, residual=resid, iterations=it,
                                      spectral_radius=T(NaN), reason=:stagnated))
                end
            else
                stagnant_steps = 0
            end
        end
        prev_resid = resid

        rem_budget = max_matvecs - total_matvecs
        rem_budget <= 0 && return (nothing, (ok=false, residual=resid, iterations=it,
                                             spectral_radius=T(NaN), reason=:budget_exhausted))

        # Left preconditioner: A = f_0 + f_lead * G (only columns L_idx change).
        copyto!(A_dense, f_0)
        mul!(view(A_dense, :, L_idx), fl_F, G_FL, one(T), one(T))
        F_A = lu!(A_dense; check=false)
        if !issuccess(F_A)
            return (nothing, (ok=false, residual=resid, iterations=it,
                              spectral_radius=T(NaN), reason=:singular_jacobian))
        end

        rhs_pre = F_A \ (-R_L)
        B_F = F_A \ fl_F
        if !all(isfinite, rhs_pre) || !all(isfinite, B_F)
            return (nothing, (ok=false, residual=resid, iterations=it,
                              spectral_radius=T(Inf), reason=:diverged))
        end

        matvec! = function (y::AbstractVector{T}, x::AbstractVector{T})
            X = reshape(x, n, n_lag)
            @inbounds for c in 1:n_lag
                for r in 1:n_fwd
                    X_F_buf[r, c] = X[F_idx[r], c]
                end
            end
            mul!(W_buf, X_F_buf, G_LL)
            mul!(Y_buf, B_F, W_buf)
            Y_buf .+= X
            copyto!(y, vec(Y_buf))
            return y
        end

        # Adaptive inexact-Newton Krylov tolerance: loose while far from solution, tight near it.
        inner_tol = clamp(T(0.1) * resid, T(gmres_tol), T(1e-3))
        step, gmres_ok, gmres_rel, mv = _sparse_klein_gmres!(
            matvec!, vec(rhs_pre), total_sub;
            tol=inner_tol, restart=min(30, total_sub),
            max_outer=4, max_matvecs=min(120, rem_budget))
        total_matvecs += mv

        if !all(isfinite, step)
            return (nothing, (ok=false, residual=resid, iterations=it,
                              spectral_radius=T(Inf), reason=:diverged))
        end
        if !gmres_ok && gmres_rel > T(0.05)
            return (nothing, (ok=false, residual=resid, iterations=it,
                              spectral_radius=T(NaN), reason=:gmres_stagnated))
        end

        G_L .+= reshape(step, n, n_lag)
        if !all(isfinite, G_L) || norm(G_L, Inf) > T(1e8) * scale
            return (nothing, (ok=false, residual=T(Inf), iterations=it,
                              spectral_radius=T(Inf), reason=:diverged))
        end
    end

    if !(resid <= tol)
        return (nothing, (ok=false, residual=resid, iterations=iters,
                          spectral_radius=T(NaN), reason=:not_converged))
    end

    # Newton finds A solvent; only the stable one is the model's solution.
    # Because G[:, j] == 0 outside L_idx, the nonzero eigenvalues of G equal eigvals(G_LL).
    @inbounds for c in 1:n_lag, r in 1:n_lag
        G_LL[r, c] = G_L[L_idx[r], c]
    end
    rho = maximum(abs, eigvals(G_LL); init=zero(T))
    rho < div || return (nothing, (ok=false, residual=resid, iterations=iters,
                                   spectral_radius=rho, reason=:unstable_solvent))
    G = zeros(T, n, n)
    G[:, L_idx] .= G_L
    return (G, (ok=true, residual=resid, iterations=iters, spectral_radius=rho,
                reason=:converged))
end
