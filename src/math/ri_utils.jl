# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Shared numerical primitives for Rational Inattention, dynamic optimization, and
fixed-point acceleration (`src/math/ri_utils.jl`, #1031):

- `_symmetrize`, `_project_psd`, `_psd_sqrt`
- `_brent_root`, `_bracket_decreasing_root`
- `_anderson_accelerate` (Walker & Ni 2011)
- `_solve_control_dare` (discounted LQR / Miao–Wu–Young 2022 separation DARE)
"""

# =============================================================================
# Symmetric / PSD Matrix Primitives
# =============================================================================

@inline _symmetrize(M::AbstractMatrix{T}) where {T<:AbstractFloat} =
    Matrix{T}((M + M') / 2)

function _project_psd(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    Ms = _symmetrize(M)
    if size(Ms, 1) == 1
        v = Ms[1, 1]
        v >= zero(T) && return Ms, true
        return zeros(T, 1, 1), v >= -T(1e-10)
    end
    Fc = cholesky(Symmetric(Ms); check=false)
    if issuccess(Fc)
        return Ms, true
    end
    F = eigen(Symmetric(Ms))
    min_ev = minimum(F.values)
    if min_ev >= zero(T)
        return Ms, true
    end
    scale = max(maximum(F.values), one(T))
    ok = min_ev >= -T(1e-10) * scale
    vals = max.(F.values, zero(T))
    R = F.vectors * Diagonal(vals) * F.vectors'
    return _symmetrize(R), ok
end

function _psd_sqrt(::Type{TW}, Q::AbstractMatrix{<:Real}) where {TW<:AbstractFloat}
    Qm = _symmetrize(Matrix{TW}(Q))
    n = size(Qm, 1)
    size(Qm, 2) == n || throw(DimensionMismatch("Q must be square, got $(size(Qm))"))
    if n == 1
        val = Qm[1, 1]
        val >= -TW(1e-12) || throw(ArgumentError("Q must be positive semi-definite, got $val"))
        return fill(sqrt(max(val, zero(TW))), 1, 1)
    end
    F = eigen(Symmetric(Qm))
    tol_ev = TW(1e-12) * max(maximum(abs, F.values), one(TW))
    minimum(F.values) >= -tol_ev || throw(ArgumentError(
        "Q must be positive semi-definite, minimum eigenvalue $(minimum(F.values))"))
    vals = max.(F.values, zero(TW))
    return Matrix{TW}(F.vectors * Diagonal(sqrt.(vals)))
end

# =============================================================================
# Unified 1D Brent Root-Finder & Monotone Bracketing
# =============================================================================

"""
    _brent_root(f, a, b, fa, fb; tol, ftol=tol*0.1, max_eval=100) -> (root, froot, evals)

Brent's 1D root-finder on a valid bracket `[a, b]` with `fa * fb <= 0`.
"""
function _brent_root(
    f,
    a::T,
    b::T,
    fa::T,
    fb::T;
    tol::T,
    ftol::T=tol * T(0.1),
    max_eval::Int=100,
) where {T<:AbstractFloat}
    fa == zero(T) && return a, fa, 0
    fb == zero(T) && return b, fb, 0
    fa * fb < zero(T) || throw(ArgumentError(
        "Brent root-finder requires opposite signs at bracket endpoints"))

    c = a
    fc = fa
    d = b - a
    e = d
    eps_T = eps(T)
    evals = 0

    for _ in 1:max_eval
        if (fb > zero(T) && fc > zero(T)) || (fb < zero(T) && fc < zero(T))
            c = a
            fc = fa
            d = b - a
            e = d
        end
        if abs(fc) < abs(fb)
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        end

        tol_act = T(2) * eps_T * abs(b) + tol * max(abs(b), one(T)) / T(2)
        m = (c - b) / T(2)

        if abs(m) <= tol_act || abs(fb) <= ftol
            return b, fb, evals
        end

        if abs(e) >= tol_act && abs(fa) > abs(fb)
            s = fb / fa
            if a == c
                p = T(2) * m * s
                q = one(T) - s
            else
                q = fa / fc
                r = fb / fc
                p = s * (T(2) * m * q * (q - r) - (b - a) * (r - one(T)))
                q = (q - one(T)) * (r - one(T)) * (s - one(T))
            end
            if p > zero(T)
                q = -q
            else
                p = -p
            end
            s = e
            e = d
            if T(2) * p < min(T(3) * m * q - abs(tol_act * q), abs(s * q))
                d = p / q
            else
                d = m
                e = d
            end
        else
            d = m
            e = d
        end

        a = b
        fa = fb
        if abs(d) > tol_act
            b += d
        else
            b += m > zero(T) ? tol_act : -tol_act
        end
        fb = f(b)
        evals += 1
    end
    return b, fb, evals
end

"""
    _bracket_decreasing_root(f, x_init; step_up=2, step_down=0.25,
                             lo_min=floatmin(T)*1e4, max_steps=60,
                             warm=false, x_hi_known=nothing, f_hi_known=nothing)
        -> (x_lo, x_hi, f_lo, f_hi)

Bracket a root of a monotone decreasing function `f(x)` on `x > 0` (such as
excess mutual information `I(ω) - κ`). Handles `NaN` / non-finite evaluations
at large `x` gracefully by damping upward steps when an unstable mode diverges.
"""
function _bracket_decreasing_root(
    f,
    x_init::T;
    step_up::T=T(2),
    step_down::T=T(0.25),
    lo_min::T=floatmin(T) * T(1e4),
    max_steps::Int=60,
    warm::Bool=false,
    x_hi_known::Union{Nothing,T}=nothing,
    f_hi_known::Union{Nothing,T}=nothing,
    err_msg::String="Failed to bracket root for capacity constraint.",
) where {T<:AbstractFloat}
    if x_hi_known !== nothing && f_hi_known !== nothing
        x_hi = x_hi_known
        f_hi = f_hi_known
        x_lo = max(x_init, lo_min)
        f_lo = f(x_lo)
        for _ in 1:max_steps
            isfinite(f_lo) && f_lo >= zero(T) && return (x_lo, x_hi, f_lo, f_hi)
            if isfinite(f_lo)
                x_hi = x_lo
                f_hi = f_lo
            end
            x_next = max(x_lo * step_down, lo_min)
            x_next == x_lo && break
            x_lo = x_next
            f_lo = f(x_lo)
        end
        (isfinite(f_lo) && f_lo >= zero(T)) || throw(ArgumentError(err_msg))
        return (x_lo, x_hi, f_lo, f_hi)
    end

    x_c = max(x_init, lo_min)
    f_c = f(x_c)
    for _ in 1:40
        isfinite(f_c) && break
        x_next = max(x_c * step_down, lo_min)
        x_next == x_c && break
        x_c = x_next
        f_c = f(x_c)
    end
    isfinite(f_c) || throw(ArgumentError(err_msg))

    if f_c == zero(T)
        return (x_c, x_c, zero(T), zero(T))
    elseif f_c > zero(T)
        x_lo, f_lo = x_c, f_c
        x_hi, f_hi = x_c, f_c
        step = warm ? T(1.06) : step_up
        found = false
        for _ in 1:max_steps
            x_try = x_hi * step
            f_try = f(x_try)
            if isfinite(f_try)
                if f_try <= zero(T)
                    x_hi = x_try
                    f_hi = f_try
                    found = true
                    break
                else
                    x_lo = x_try
                    f_lo = f_try
                    x_hi = x_try
                    step = warm ? min(step * T(1.5), T(2.0)) : min(step * T(1.3), T(4.0))
                end
            else
                step = sqrt(step)
                step > one(T) + T(1e-4) || break
            end
        end
        found || throw(ArgumentError(err_msg))
        return (x_lo, x_hi, f_lo, f_hi)
    else
        x_hi, f_hi = x_c, f_c
        x_lo, f_lo = x_c, f_c
        step = warm ? T(0.94) : step_down
        found = false
        for _ in 1:max_steps
            x_try = max(x_lo * step, lo_min)
            x_try == x_lo && break
            f_try = f(x_try)
            if isfinite(f_try)
                if f_try >= zero(T)
                    x_lo = x_try
                    f_lo = f_try
                    found = true
                    break
                else
                    x_hi = x_try
                    f_hi = f_try
                    x_lo = x_try
                    warm && (step = max(step * step, step_down))
                end
            else
                x_lo = x_try
            end
        end
        found || throw(ArgumentError(err_msg))
        return (x_lo, x_hi, f_lo, f_hi)
    end
end

# =============================================================================
# Anderson Acceleration (Walker & Ni 2011)
# =============================================================================

"""
    _anderson_accelerate(history, residuals, m; beta=1.0, cond_max=1e10, safeguard_factor=10.0) -> Vector{T}

Compute a safeguarded thin-QR Anderson-accelerated iterate from the last `m` iterates
(Walker & Ni 2011; Pollock et al. 2019).

Given iterates `x_k` and residuals `r_k = g(x_k) - x_k`, solves
`min ‖r_last - DR · γ‖₂` via thin QR factorization of `DR` (avoiding normal-equation
condition squaring `DR' * DR`), dropping oldest columns whenever the condition estimate
of `R` exceeds `cond_max`, and returns `x_new = Σ αᵢ (xᵢ + β rᵢ)` with fallback to the
damped Picard step `x_last + β r_last` if weights are ill-behaved or non-finite.
"""
function _anderson_accelerate(
    history::Vector{Vector{T}},
    residuals::Vector{Vector{T}},
    m::Int;
    beta::Real=one(T),
    cond_max::Real=T(1e10),
    safeguard_factor::Real=T(10),
) where {T<:AbstractFloat}
    n_hist = length(history)
    m_eff = min(m, n_hist)
    β = T(beta)

    picard = history[end] .+ β .* residuals[end]
    if m_eff <= 1
        return picard
    end

    start_idx = n_hist - m_eff + 1
    r_last = residuals[end]
    n_dim = length(r_last)

    if m_eff == 2
        dr = residuals[end] .- residuals[start_idx]
        dr_norm_sq = dot(dr, dr)
        if !isfinite(dr_norm_sq) || dr_norm_sq <= eps(T) * max(dot(r_last, r_last), one(T))
            return picard
        end
        gamma1 = dot(dr, r_last) / dr_norm_sq
        alpha = T[gamma1, one(T) - gamma1]
        if !all(isfinite, alpha) || sum(abs, alpha) > T(safeguard_factor) * T(2)
            return picard
        end
    else
        # Build difference matrix DR[:, j] = r_{j+1} - r_j and solve via thin QR,
        # dropping oldest columns while cond(R) > cond_max (Walker & Ni 2011).
        cmax = T(cond_max)
        local alpha::Vector{T}
        solved = false
        while m_eff >= 2
            n_col = m_eff - 1
            DR = Matrix{T}(undef, n_dim, n_col)
            @inbounds for j in 1:n_col
                r_prev = residuals[start_idx + j - 1]
                r_next = residuals[start_idx + j]
                for i in 1:n_dim
                    DR[i, j] = r_next[i] - r_prev[i]
                end
            end

            F = qr(DR)
            R_mat = F.R
            n_diag = min(size(R_mat, 1), size(R_mat, 2))
            if n_diag == n_col && n_diag > 0
                dmax = zero(T)
                dmin = T(Inf)
                @inbounds for i in 1:n_diag
                    av = abs(R_mat[i, i])
                    av > dmax && (dmax = av)
                    av < dmin && (dmin = av)
                end
                if isfinite(dmax) && dmax > eps(T) && dmin * cmax >= dmax
                    qtr = Matrix{T}(F.Q)' * r_last
                    gamma = UpperTriangular(R_mat[1:n_col, 1:n_col]) \ qtr[1:n_col]
                    if all(isfinite, gamma)
                        alpha = Vector{T}(undef, m_eff)
                        alpha[1] = gamma[1]
                        @inbounds for j in 2:n_col
                            alpha[j] = gamma[j] - gamma[j - 1]
                        end
                        alpha[m_eff] = one(T) - gamma[n_col]
                        if all(isfinite, alpha) && sum(abs, alpha) <= T(safeguard_factor) * T(m_eff)
                            solved = true
                            break
                        end
                    end
                end
            end
            # Drop oldest column and retry with a smaller well-conditioned window
            start_idx += 1
            m_eff -= 1
        end
        solved || return picard
    end

    x_new = zeros(T, n_dim)
    @inbounds for j in 1:m_eff
        idx = start_idx + j - 1
        aj = alpha[j]
        hj = history[idx]
        rj = residuals[idx]
        for i in 1:n_dim
            x_new[i] += aj * (hj[i] + β * rj[i])
        end
    end

    return all(isfinite, x_new) ? x_new : picard
end

# =============================================================================
# Discounted LQR Control DARE (Miao, Wu & Young 2022, Theorem 1)
# =============================================================================

"""
    _solve_control_dare(A, B_u, Q_x, N_xu, R_u, beta) -> (P, F_LQR, M_eff)

Solve the discounted discrete-time control algebraic Riccati equation:

```math
P = Q_x + \\beta A' P A - (N_{xu} + \\beta A' P B_u)(R_u + \\beta B_u' P B_u)^{-1}(N_{xu} + \\beta A' P B_u)'
```

yielding the stabilizing symmetric PSD value matrix `P`, optimal LQR feedback
policy `F_LQR = -(R_u + β B_u' P B_u)⁻¹ (N_xu' + β B_u' P A)`, and effective
quadratic action-deviation weight `M_eff = R_u + β B_u' P B_u`.

Uses the exact transpose duality with `_solve_dare` (`src/core/kalman.jl`),
with a damped Riccati value-iteration fallback when needed, and verifies
closed-loop stability `ρ(A + B_u * F_LQR) < 1`.
"""
function _solve_control_dare(
    A::AbstractMatrix{<:Real},
    B_u::AbstractMatrix{<:Real},
    Q_x::AbstractMatrix{<:Real},
    N_xu::AbstractMatrix{<:Real},
    R_u::AbstractMatrix{<:Real},
    beta::Real;
    tol::Real=1e-12,
    max_iter::Int=2000,
)
    TW = float(promote_type(eltype(A), eltype(B_u), eltype(Q_x), eltype(N_xu), eltype(R_u), typeof(beta)))
    TW <: AbstractFloat || (TW = Float64)
    Am = Matrix{TW}(A)
    Bum = Matrix{TW}(B_u)
    Qm = _symmetrize(Matrix{TW}(Q_x))
    Nm = Matrix{TW}(N_xu)
    Rm = _symmetrize(Matrix{TW}(R_u))
    bt = TW(beta)
    n = size(Am, 1)

    # Exact zero-cost tracking shortcut: when Q_x - N R⁻¹ N' == 0 AND A - B_u R⁻¹ N' is stable, P = 0 is exact.
    F0 = try
        -(Rm \ Nm')
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        nothing
    end
    if F0 !== nothing && all(isfinite, F0)
        Q_tilde = _symmetrize(Qm + Nm * F0)
        scale_Q = max(opnorm(Qm, Inf), one(TW))
        if opnorm(Q_tilde, Inf) <= TW(1e-13) * scale_Q
            rho0 = maximum(abs, eigvals(Am + Bum * F0); init=zero(TW))
            if rho0 < one(TW)
                return zeros(TW, n, n), Matrix{TW}(F0), Rm
            end
        end
    end

    # Primary solver: exact transpose dual via symplectic/Van Dooren `_solve_dare`
    sb = sqrt(bt)
    P_sol = nothing
    try
        P_d, _, _, res_d = _solve_dare(sb * Matrix{TW}(Am'), Qm, sb * Matrix{TW}(Bum'), Rm; S=Nm)
        if all(isfinite, P_d) && res_d < TW(1e-6)
            P_cand, _ = _project_psd(Matrix{TW}(P_d))
            S_cand = _symmetrize(Rm + bt * (Bum' * P_cand * Bum))
            F_cand = -(S_cand \ (Nm' + bt * (Bum' * P_cand * Am)))
            rho_cand = maximum(abs, eigvals(Am + Bum * F_cand); init=zero(TW))
            if all(isfinite, F_cand) && rho_cand < one(TW)
                P_sol = P_cand
            end
        end
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        P_sol = nothing
    end

    # Fallback: Riccati value iteration (for borderline singular Q_tilde or mild conditioning)
    if P_sol === nothing
        P = copy(Qm)
        if norm(P) <= TW(1e-14)
            P = Matrix{TW}(I, n, n) * TW(1e-4)
        end
        tol_w = TW(tol)
        for _ in 1:max_iter
            S_mat = _symmetrize(Rm + bt * (Bum' * P * Bum))
            G_mat = Nm' + bt * (Bum' * P * Am)
            F_k = -(S_mat \ G_mat)
            P_new = _symmetrize(Qm + bt * (Am' * P * Am) + (Nm + bt * (Am' * P * Bum)) * F_k)
            P_new, _ = _project_psd(P_new)
            scale_p = max(one(TW), maximum(abs, P_new))
            if maximum(abs, P_new .- P) < tol_w * scale_p
                P = P_new
                break
            end
            P = P_new
        end
        P_sol = P
    end

    M_eff = _symmetrize(Rm + bt * (Bum' * P_sol * Bum))
    F_LQR = -(M_eff \ (Nm' + bt * (Bum' * P_sol * Am)))
    all(isfinite, F_LQR) || throw(ArgumentError(
        "Control DARE failed to produce a finite LQR feedback matrix F_LQR."))
    rho_cl = maximum(abs, eigvals(Am + Bum * F_LQR); init=zero(TW))
    rho_cl < one(TW) || throw(ArgumentError(
        "Closed-loop LQG transition A + B_u * F_LQR is unstable (ρ = $(rho_cl) ≥ 1); " *
        "(A, B_u) may be unstabilizable."))
    return P_sol, Matrix{TW}(F_LQR), M_eff
end
