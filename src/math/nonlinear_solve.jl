# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia nonlinear root-finding kernels (Powell Dogleg Trust-Region with Moré
column scaling and OpenBLAS column-pivoted QR Levenberg–Marquardt fallback).
"""

"""
    NonlinearSolveResult{T<:AbstractFloat}

Result of solving a nonlinear system `F(u) = 0` via the built-in pure-Julia
trust-region solver.
"""
struct NonlinearSolveResult{T<:AbstractFloat}
    u::Vector{T}
    resid::Vector{T}
    resnorm::T
    converged::Bool
    iterations::Int
    retcode::Symbol
end

"""Safely evaluate `f!(F, x)` catching `DomainError`/`InexactError` and non-finite entries."""
function _safe_eval_residual!(f!::F, resid::Vector{T}, x::AbstractVector{T}) where {F,T<:AbstractFloat}
    try
        f!(resid, x)
    catch e
        (e isa DomainError || e isa InexactError) && return false
        rethrow(e)
    end
    return all(isfinite, resid)
end

"""
    _safe_fd_jacobian!(J, f!, x, F0, Fp, Fm, x_tmp) -> Bool

Finite-difference Jacobian of `f!(F, x)` at `(x, F0)` with automatic one-sided
fallback and step-size shrinking near domain boundaries (e.g., `k <= 0` in CRRA
models). Returns `false` only if no valid finite difference can be evaluated for
some column.
"""
function _safe_fd_jacobian!(J::Matrix{T}, f!::F, x::Vector{T}, F0::Vector{T},
                            Fp::Vector{T}, Fm::Vector{T},
                            x_tmp::Vector{T}) where {F,T<:AbstractFloat}
    n = length(x)
    copyto!(x_tmp, x)
    @inbounds for j in 1:n
        xj = x[j]
        h_step = default_reltol(T)
        h = max(h_step, h_step * abs(xj))
        done = false
        for _attempt in 1:5
            x_tmp[j] = xj + h
            ok_p = _safe_eval_residual!(f!, Fp, x_tmp)
            x_tmp[j] = xj - h
            ok_m = _safe_eval_residual!(f!, Fm, x_tmp)
            x_tmp[j] = xj

            if ok_p && ok_m
                inv2h = inv(T(2) * h)
                for i in 1:n
                    J[i, j] = (Fp[i] - Fm[i]) * inv2h
                end
                done = true
                break
            elseif ok_p
                invh = inv(h)
                for i in 1:n
                    J[i, j] = (Fp[i] - F0[i]) * invh
                end
                done = true
                break
            elseif ok_m
                invh = inv(h)
                for i in 1:n
                    J[i, j] = (F0[i] - Fm[i]) * invh
                end
                done = true
                break
            end
            h *= T(0.1)
        end
        done || return false
    end
    return all(isfinite, J)
end

"""
    _solve_nonlinear_dogleg(f!, x0; jac!=nothing, abstol=default_abstol(T),
                            xtol=default_reltol(T), maxiters=500, delta0=0) -> NonlinearSolveResult{T}

Solve `F(x) = 0` via a hardened Powell Dogleg Trust-Region method with:
- Moré (1978) diagonal column scaling `D_k = diag(‖J_{:,j}‖₂)`
- `DomainError`/`InexactError`/non-finite guards with trust-region shrinking and
  one-sided finite-difference Jacobian fallback near domain boundaries
- OpenBLAS column-pivoted QR (`LinearAlgebra.qr!(..., ColumnNorm())`) Newton
  step with stacked `(2n × n)` Levenberg–Marquardt fallback for rank-deficient
  or singular Jacobians (zero `MKL_jll` dependency).
"""
function _solve_nonlinear_dogleg(f!::F, x0::AbstractVector{T};
                                 jac! = nothing,
                                 abstol::Real=default_abstol(T),
                                 xtol::Real=default_reltol(T),
                                 maxiters::Int=500,
                                 delta0::Real=zero(T)) where {F,T<:AbstractFloat}
    n = length(x0)
    x = Vector{T}(x0)
    F_curr = Vector{T}(undef, n)
    if n == 0
        return NonlinearSolveResult{T}(x, F_curr, zero(T), true, 0, :Success)
    end

    if !_safe_eval_residual!(f!, F_curr, x)
        fill!(F_curr, T(NaN))
        return NonlinearSolveResult{T}(x, F_curr, T(Inf), false, 0, :DomainFailure)
    end

    abstol_T = T(abstol)
    xtol_T = T(xtol)
    resnorm = maximum(abs, F_curr)
    if resnorm <= abstol_T
        return NonlinearSolveResult{T}(x, F_curr, resnorm, true, 0, :Success)
    end

    J = Matrix{T}(undef, n, n)
    J_hat = Matrix{T}(undef, n, n)
    Fp = Vector{T}(undef, n)
    Fm = Vector{T}(undef, n)
    x_tmp = Vector{T}(undef, n)
    x_trial = Vector{T}(undef, n)
    F_trial = Vector{T}(undef, n)
    Jp = Vector{T}(undef, n)
    A_aug = Matrix{T}(undef, 2n, n)
    b_aug = Vector{T}(undef, 2n)
    d = ones(T, n)
    dx_buf = Vector{T}(undef, n)

    function _eval_jac!(J_out, x_in, F_in)
        if jac! !== nothing
            try
                jac!(J_out, x_in)
                return all(isfinite, J_out)
            catch e
                (e isa DomainError || e isa InexactError) || rethrow(e)
            end
        end
        return _safe_fd_jacobian!(J_out, f!, x_in, F_in, Fp, Fm, x_tmp)
    end

    if !_eval_jac!(J, x, F_curr)
        return NonlinearSolveResult{T}(x, F_curr, resnorm, false, 0, :DomainFailure)
    end

    # Initial Moré (1978) diagonal column scaling
    cn_floor = max(T(1e-12), eps(T))
    @inbounds for j in 1:n
        cn = norm(@view J[:, j])
        d[j] = (isfinite(cn) && cn > cn_floor) ? clamp(cn, T(1e-6), T(1e6)) : one(T)
    end
    @inbounds for j in 1:n
        inv_dj = inv(d[j])
        for i in 1:n
            J_hat[i, j] = J[i, j] * inv_dj
        end
    end

    @. dx_buf = d * x
    Δ = delta0 > 0 ? T(delta0) : max(one(T), norm(dx_buf))
    retcode = :MaxIters
    iters = 0
    r_tol_factor = sqrt(eps(T))

    for k in 1:maxiters
        iters = k

        g_hat = J_hat' * F_curr
        g_norm2 = dot(g_hat, g_hat)
        g_norm = sqrt(g_norm2)
        f_norm2 = dot(F_curr, F_curr)
        f_norm = sqrt(f_norm2)

        if !isfinite(g_norm) || g_norm <= max(T(1e-15), eps(T)) * max(one(T), f_norm)
            retcode = resnorm <= abstol_T ? :Success : :Stalled
            break
        end

        # Cauchy (steepest descent) step in scaled coordinates
        Jg = J_hat * g_hat
        Jg_norm2 = dot(Jg, Jg)
        if Jg_norm2 > zero(T) && isfinite(Jg_norm2)
            p_U = -(g_norm2 / Jg_norm2) .* g_hat
        else
            p_U = -(Δ / g_norm) .* g_hat
        end
        p_U_norm = norm(p_U)

        # OpenBLAS column-pivoted QR on J_hat (zero MKL_jll, singular-safe)
        F_qr = LinearAlgebra.qr!(copy(J_hat), LinearAlgebra.ColumnNorm())
        R = F_qr.R
        r_max = zero(T)
        r_min = T(Inf)
        @inbounds for i in 1:n
            ai = abs(R[i, i])
            ai > r_max && (r_max = ai)
            ai < r_min && (r_min = ai)
        end

        well_cond = r_max > zero(T) && isfinite(r_max) && isfinite(r_min) &&
                    r_min > r_tol_factor * r_max

        use_dogleg = false
        local p_N::Vector{T}
        if well_cond
            p_N = F_qr \ (-F_curr)
            if all(isfinite, p_N) && dot(g_hat, p_N) < zero(T)
                use_dogleg = true
            end
        end

        local p_hat::Vector{T}
        if use_dogleg
            p_N_norm = norm(p_N)
            if p_N_norm <= Δ
                p_hat = p_N
            elseif p_U_norm >= Δ
                p_hat = -(Δ / g_norm) .* g_hat
            else
                diff = p_N .- p_U
                a = dot(diff, diff)
                b = dot(p_U, diff)
                c = p_U_norm^2 - Δ^2
                disc = max(zero(T), b * b - a * c)
                τ = a > zero(T) ? clamp((-b + sqrt(disc)) / a, zero(T), one(T)) : zero(T)
                p_hat = p_U .+ τ .* diff
            end
        else
            # Rank-deficient or non-descent fallback: Levenberg–Marquardt via
            # stacked (2n × n) column-pivoted QR
            λ = max(T(1e-6) * max(r_max * r_max, one(T)), T(1e-8))
            p_hat = p_U_norm <= Δ ? p_U : -(Δ / g_norm) .* g_hat
            for _lm in 1:8
                @inbounds begin
                    for j in 1:n, i in 1:n
                        A_aug[i, j] = J_hat[i, j]
                        A_aug[n + i, j] = zero(T)
                    end
                    sλ = sqrt(λ)
                    for i in 1:n
                        A_aug[n + i, i] = sλ
                        b_aug[i] = -F_curr[i]
                        b_aug[n + i] = zero(T)
                    end
                end
                cand = LinearAlgebra.qr!(copy(A_aug), LinearAlgebra.ColumnNorm()) \ b_aug
                if all(isfinite, cand) && dot(g_hat, cand) < zero(T)
                    cnorm = norm(cand)
                    if cnorm <= Δ
                        p_hat = cand
                        break
                    else
                        p_hat = cand .* (Δ / cnorm)
                    end
                end
                λ *= T(4)
            end
        end

        p_norm = norm(p_hat)
        if !isfinite(p_norm) || p_norm == zero(T)
            retcode = :Stalled
            break
        end

        p = p_hat ./ d
        @. x_trial = x + p

        if !_safe_eval_residual!(f!, F_trial, x_trial)
            Δ = min(T(0.25) * Δ, T(0.5) * p_norm)
            @. dx_buf = d * x
            if Δ <= T(1e-14) * max(one(T), norm(dx_buf))
                retcode = :Stalled
                break
            end
            continue
        end

        mul!(Jp, J, p)
        f_curr_half = T(0.5) * f_norm2
        f_trial_half = T(0.5) * dot(F_trial, F_trial)
        model_res2 = zero(T)
        @inbounds for i in 1:n
            v = F_curr[i] + Jp[i]
            model_res2 += v * v
        end
        pred = f_curr_half - T(0.5) * model_res2
        ared = f_curr_half - f_trial_half
        ρ = pred > zero(T) ? (ared / pred) : (ared > zero(T) ? one(T) : -one(T))

        trial_resnorm = maximum(abs, F_trial)
        accepted = (ρ > T(1e-4)) || (trial_resnorm < resnorm)

        if ρ < T(0.25)
            Δ = accepted ? min(T(0.25) * Δ, T(0.5) * p_norm) : T(0.25) * min(Δ, p_norm)
        elseif ρ > T(0.75) && p_norm >= T(0.95) * Δ
            Δ = min(T(2.0) * Δ, T(1e10))
        end

        if accepted
            copyto!(x, x_trial)
            copyto!(F_curr, F_trial)
            resnorm = trial_resnorm
            if resnorm <= abstol_T
                return NonlinearSolveResult{T}(x, F_curr, resnorm, true, iters, :Success)
            end
            if !_eval_jac!(J, x, F_curr)
                retcode = :DomainFailure
                break
            end
            # Refresh Moré (1978) diagonal column scaling to current Jacobian scale
            @inbounds for j in 1:n
                cn = norm(@view J[:, j])
                d[j] = (isfinite(cn) && cn > cn_floor) ? clamp(cn, T(1e-6), T(1e6)) : one(T)
                inv_dj = inv(d[j])
                for i in 1:n
                    J_hat[i, j] = J[i, j] * inv_dj
                end
            end
        end

        @. dx_buf = d * x
        if Δ <= xtol_T * max(one(T), norm(dx_buf))
            retcode = resnorm <= abstol_T ? :Success : :Stalled
            break
        end
    end

    return NonlinearSolveResult{T}(x, F_curr, resnorm, resnorm <= abstol_T, iters, retcode)
end
