# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Steady-state LQG Rational Inattention Kalman filter solvers (Sims 2003;
Afrouzi & Yang 2021; Miao, Wu & Young 2022).

Implements dual fixed-point solvers with full LQG Separation Principle support
(`B_u !== nothing` and/or general `(Q_x, N_xu, R_u)`), boundary fast paths
(`capacity = 0.0`, `capacity = Inf`, `omega = 0.0`, `omega = Inf`), consistent
`:bits`/`:nats` conversion on both capacity and cost, and public `warm_state`:
- `:water_filling`: exact whitened water-filling operator with Anderson acceleration.
- `:logdet_barrier`: Cholesky precision-factorization barrier solved via
  `src/math/optimize.jl` (`_minimize_unconstrained` with `ForwardDiff` + `DiffResults`).
"""

# =============================================================================
# Internal Packing & Whitened Spectral Helpers
# =============================================================================

function _ri_pack_pair(S::Matrix{T}, X::Matrix{T}) where {T<:AbstractFloat}
    n = size(S, 1)
    m = div(n * (n + 1), 2)
    v = Vector{T}(undef, 2 * m)
    s2 = sqrt(T(2))
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        w = (i == j) ? one(T) : s2
        v[idx] = w * S[i, j]
        v[m + idx] = w * X[i, j]
    end
    return v
end

function _ri_unpack_pair(v::Vector{T}, n::Int) where {T<:AbstractFloat}
    m = div(n * (n + 1), 2)
    S = Matrix{T}(undef, n, n)
    X = Matrix{T}(undef, n, n)
    inv_s2 = one(T) / sqrt(T(2))
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        if i == j
            S[i, i] = v[idx]
            X[i, i] = v[m + idx]
        else
            vs = inv_s2 * v[idx]
            vx = inv_s2 * v[m + idx]
            S[i, j] = vs
            S[j, i] = vs
            X[i, j] = vx
            X[j, i] = vx
        end
    end
    return S, X
end

function _ri_pack_tril(L::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(L, 1)
    v = Vector{T}(undef, div(n * (n + 1), 2))
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        v[idx] = L[i, j]
    end
    return v
end

function _ri_unpack_tril(theta::AbstractVector{E}, n::Int) where {E}
    L = zeros(E, n, n)
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        L[i, j] = theta[idx]
    end
    return L
end

function _ri_canonicalize_eigvecs!(V::Matrix{T}) where {T<:AbstractFloat}
    nrows, ncols = size(V)
    for j in 1:ncols
        pivot = 0
        for i in 1:nrows
            if abs(V[i, j]) > T(1e-8)
                pivot = i
                break
            end
        end
        if pivot == 0
            pivot = argmax(abs, @view V[:, j])
        end
        if V[pivot, j] < zero(T)
            @views V[:, j] .*= -one(T)
        end
    end
    return V
end

function _ri_whitened_modes(Sp::Matrix{T}, Oeff::Matrix{T}) where {T<:AbstractFloat}
    n = size(Sp, 1)
    if n == 1
        sp = max(Sp[1, 1], zero(T))
        sh = sqrt(sp)
        return fill(sh, 1, 1), ones(T, 1, 1), T[sp * Oeff[1, 1]], T[sp]
    end
    Fc = cholesky(Symmetric(Sp); check=false)
    if issuccess(Fc)
        L = Matrix{T}(Fc.L)
        M_w = _symmetrize(L' * Oeff * L)
        Fe = eigen(Symmetric(M_w))
        perm = n:-1:1
        d = Fe.values[perm]
        U = Matrix{T}(Fe.vectors[:, perm])
        return L, U, d, T[]
    end
    Fp = eigen(Symmetric(Sp))
    ep = max.(Fp.values, zero(T))
    S_half = _symmetrize(Fp.vectors * Diagonal(sqrt.(ep)) * Fp.vectors')
    M_w = _symmetrize(S_half * Oeff * S_half)
    Fe = eigen(Symmetric(M_w))
    perm = n:-1:1
    d = Fe.values[perm]
    U = Matrix{T}(Fe.vectors[:, perm])
    return S_half, U, d, ep
end

# =============================================================================
# Single-Step Inner Operators (:water_filling and :logdet_barrier)
# =============================================================================

function _ri_wf_step(Sp::Matrix{T}, Oeff::Matrix{T}, omega::T) where {T<:AbstractFloat}
    n = size(Sp, 1)
    S_fac, U, d, _ = _ri_whitened_modes(Sp, Oeff)
    if n == 0 || isinf(omega) || T(2) * d[1] <= omega
        return copy(Sp), copy(Oeff), zero(T)
    end
    if omega == zero(T)
        return zeros(T, n, n), zeros(T, n, n), T(Inf)
    end

    half_om = omega / T(2)
    Z = S_fac * U
    w_sqrt = ones(T, n)
    Xi_new = copy(Oeff)
    Inats = zero(T)

    @inbounds for i in 1:n
        di = d[i]
        if T(2) * di > omega
            w_sqrt[i] = sqrt(omega / (T(2) * di))
            z = @view Z[:, i]
            v = (Oeff * z) / di
            Xi_new .-= (di - half_om) .* (v * v')
            Inats += T(0.5) * log(T(2) * di / omega)
        else
            break
        end
    end

    Z_scaled = Z .* transpose(w_sqrt)
    Spost_psd = _symmetrize(Z_scaled * Z_scaled')
    Xi_sym = _symmetrize(Xi_new)
    if any(i -> Xi_sym[i, i] < zero(T), 1:n)
        Xi_sym, _ = _project_psd(Xi_sym)
    end
    return Spost_psd, Xi_sym, Inats
end

function _ri_lb_step(
    Sp::Matrix{T},
    Oeff::Matrix{T},
    omega::T,
    L_init::Union{Nothing,Matrix{T}},
    g_tol::T,
) where {T<:AbstractFloat}
    n = size(Sp, 1)
    s_scale = sqrt(max(tr(Sp) / n, T(1e-30)))
    o_scale = max(tr(Oeff * Sp) / n, omega)
    Sp_hat = _symmetrize(Sp / (s_scale * s_scale))
    Oeff_hat = _symmetrize(Oeff * (s_scale * s_scale) / o_scale)
    omega_hat = omega / o_scale
    base_loss_hat = tr(Oeff_hat * Sp_hat)
    tie = T(1e-16)

    function f_barrier(theta::AbstractVector{E}) where {E}
        L = _ri_unpack_tril(theta, n)
        P = Sp_hat * L
        W = L' * P
        @inbounds for i in 1:n
            W[i, i] += one(E)
        end
        W_sym = (W + W') / 2
        Cw_L = safe_cholesky(Symmetric(W_sym); silent=true)
        logdetW = T(2) * sum(i -> log(Cw_L[i, i]), 1:n)
        Z = Cw_L \ P'
        return base_loss_hat - sum(Z .* (Z * Oeff_hat)) +
               (omega_hat / T(2)) * logdetW + tie * sum(abs2, theta)
    end

    L0_hat = L_init === nothing ? (T(0.5) * Matrix{T}(I, n, n)) : (L_init * s_scale)
    th0 = _ri_pack_tril(L0_hat)
    lbfgs_m = min(max(12, 2 * n), 30)

    res = _minimize_unconstrained(f_barrier, th0;
        method=:lbfgs, m=lbfgs_m, ad=:forward, g_tol=g_tol, iterations=600)

    if res.minimum >= base_loss_hat - T(1e-15)
        zeros_mat = zeros(T, n, n)
        return copy(Sp), copy(Oeff), zero(T), zeros_mat, zeros_mat
    end

    Lstar = _ri_unpack_tril(res.minimizer, n) / s_scale
    Wstar = Lstar' * Sp * Lstar
    @inbounds for i in 1:n
        Wstar[i, i] += one(T)
    end
    Wsym = _symmetrize(Wstar)
    Cw_L = safe_cholesky(Symmetric(Wsym); silent=true)
    Z = Cw_L \ (Lstar' * Sp)
    Spost_lb, _ = _project_psd(Sp - Z' * Z)

    Fp_s = eigen(Symmetric(Spost_lb))
    Sh_post = _symmetrize(
        Fp_s.vectors * Diagonal(sqrt.(max.(Fp_s.values, zero(T)))) * Fp_s.vectors')
    lam_max = eigmax(Symmetric(_symmetrize(Sh_post * Oeff * Sh_post)))
    if lam_max > (omega / T(2)) * (one(T) + T(1e-7))
        th_fresh = _ri_pack_tril(Lstar * s_scale + T(0.25) * Matrix{T}(I, n, n))
        res2 = _minimize_unconstrained(f_barrier, th_fresh;
            method=:lbfgs, m=lbfgs_m, ad=:forward, g_tol=g_tol, iterations=600)
        if res2.minimum < res.minimum
            Lstar = _ri_unpack_tril(res2.minimizer, n) / s_scale
            Wstar = Lstar' * Sp * Lstar
            @inbounds for i in 1:n
                Wstar[i, i] += one(T)
            end
            Wsym = _symmetrize(Wstar)
            Cw_L = safe_cholesky(Symmetric(Wsym); silent=true)
            Z = Cw_L \ (Lstar' * Sp)
            Spost_lb, _ = _project_psd(Sp - Z' * Z)
        end
    end

    L_env = (T(2) / omega) * Oeff * Spost_lb * Lstar
    Delta_lb = _symmetrize(L_env * L_env')
    Xi_lb, _ = _project_psd(Oeff - (omega / T(2)) * Delta_lb)
    Inats = sum(i -> log(Cw_L[i, i]), 1:n)
    return Spost_lb, Xi_lb, Inats, Lstar, L_env
end

# =============================================================================
# Fixed-ω Steady-State Fixed-Point Solver
# =============================================================================

function _ri_solve_fixed_omega(
    A::Matrix{T},
    B::Matrix{T},
    Q::Matrix{T},
    Obase::Matrix{T},
    beta::T,
    omega::T,
    method::Symbol,
    tol::T,
    max_iter::Int;
    Sigma_uncond::Union{Nothing,Matrix{T}}=nothing,
    Xi_zero::Union{Nothing,Matrix{T}}=nothing,
    warm_state::Union{Nothing,Tuple{Matrix{T},Matrix{T},Union{Nothing,Matrix{T}}}}=nothing,
) where {T<:AbstractFloat}
    n = size(A, 1)
    rho_A = maximum(abs, eigvals(A); init=zero(T))
    is_stable = rho_A < one(T)

    if is_stable
        Su = Sigma_uncond === nothing ? solve_lyapunov(A, B) : Sigma_uncond
        Xz = Xi_zero === nothing ?
            _dlyap(sqrt(beta) * Matrix{T}(A'), Obase; tol=T(1e-13), warn_label="solve_ri_kalman") :
            Xi_zero
        Su_sym = _symmetrize(Su)
        Xz_sym = _symmetrize(Xz)

        if isinf(omega) || norm(Su_sym) <= T(1e-30) || norm(Obase) <= T(1e-30)
            return (
                Sigma_prior = Su_sym,
                Sigma_post = copy(Su_sym),
                Xi = Xz_sym,
                Omega_eff = copy(Xz_sym),
                Inats = zero(T),
                L_star = zeros(T, n, n),
                L_env = zeros(T, n, n),
                converged = true,
                iterations = 1,
            )
        end

        _, _, d0, _ = _ri_whitened_modes(Su_sym, Xz_sym)
        if isempty(d0) || T(2) * d0[1] <= omega * (one(T) + T(1e-9))
            return (
                Sigma_prior = Su_sym,
                Sigma_post = copy(Su_sym),
                Xi = Xz_sym,
                Omega_eff = copy(Xz_sym),
                Inats = zero(T),
                L_star = zeros(T, n, n),
                L_env = zeros(T, n, n),
                converged = true,
                iterations = 1,
            )
        end
    end

    # Exact 1D closed-form steady state for :water_filling
    if n == 1 && method === :water_filling && Q[1, 1] > T(1e-30) && Obase[1, 1] > T(1e-30)
        a = A[1, 1]
        a2 = a * a
        q = Q[1, 1]
        h2m = Obase[1, 1]
        c2 = T(2) * h2m
        c1 = (beta - one(T)) * a2 * omega - T(2) * q * h2m
        c0 = -beta * a2 * q * omega
        disc = c1 * c1 - T(4) * c2 * c0
        if disc >= zero(T)
            sqrt_disc = sqrt(disc)
            sp = c1 < zero(T) ? (-c1 + sqrt_disc) / (T(2) * c2) :
                 (c0 == zero(T) ? zero(T) : (-T(2) * c0) / (c1 + sqrt_disc))
            S_lim1 = T(1e18) * max(q, one(T))
            if isfinite(sp) && sp > zero(T) && sp <= S_lim1
                oeff = h2m + beta * a2 * omega / (T(2) * sp)
                ratio = T(2) * sp * oeff / omega
                if isfinite(ratio) && ratio > one(T)
                    spost = omega / (T(2) * oeff)
                    xi = omega / (T(2) * sp)
                    return (
                        Sigma_prior = fill(sp, 1, 1),
                        Sigma_post = fill(spost, 1, 1),
                        Xi = fill(xi, 1, 1),
                        Omega_eff = fill(oeff, 1, 1),
                        Inats = T(0.5) * log(ratio),
                        L_star = zeros(T, 1, 1),
                        L_env = zeros(T, 1, 1),
                        converged = true,
                        iterations = 1,
                    )
                end
            end
        end
    end

    Spost, Xi, L_prev = if warm_state !== nothing && size(warm_state[1]) == (n, n) && size(warm_state[2]) == (n, n)
        copy(warm_state[1]), copy(warm_state[2]),
        (warm_state[3] === nothing || size(warm_state[3]) != (n, n)) ? nothing : copy(warm_state[3])
    elseif is_stable
        copy(Sigma_uncond === nothing ? solve_lyapunov(A, B) : Sigma_uncond),
        copy(Xi_zero === nothing ?
            _dlyap(sqrt(beta) * Matrix{T}(A'), Obase; tol=T(1e-13), warn_label="solve_ri_kalman") :
            Xi_zero),
        nothing
    else
        max(norm(Q), one(T)) * Matrix{T}(I, n, n), copy(Obase), nothing
    end

    hist = Vector{T}[]
    resids = Vector{T}[]
    damp = T(0.6)
    g_tol_lb = min(tol * T(0.01), T(1e-13))

    safe_x = nothing
    safe_g = nothing
    safe_L = nothing
    safe_rnorm = T(Inf)
    cached_wf = nothing

    S_limit = T(1e18) * max(norm(Q), one(T))

    for iter in 1:max_iter
        if cached_wf !== nothing
            Sp, Oeff, Sn, Xn, Inats = cached_wf
            cached_wf = nothing
            Lstar = zeros(T, n, n)
            L_env = zeros(T, n, n)
        else
            Sp = _symmetrize(A * Spost * A' + Q)
            Oeff = _symmetrize(Obase + beta * (A' * Xi * A))

            if method === :water_filling
                Sn, Xn, Inats = _ri_wf_step(Sp, Oeff, omega)
                Lstar = zeros(T, n, n)
                L_env = zeros(T, n, n)
            else
                Sn, Xn, Inats, Lstar, L_env = _ri_lb_step(Sp, Oeff, omega, L_prev, g_tol_lb)
                L_prev = Lstar
            end
        end

        if !all(isfinite, Sn) || !all(isfinite, Xn) || norm(Sn) > S_limit
            throw(ArgumentError(
                "RI steady-state covariance diverged (unstable mode may be undetectable through H or ω too large to stabilize)."))
        end

        scale_s = max(norm(Sn), norm(Sp), norm(Q), T(1e-30))
        scale_x = max(norm(Xn), norm(Oeff), norm(Obase), T(1e-30))
        rel_err = max(norm(Sn - Spost) / scale_s, norm(Xn - Xi) / scale_x)

        if rel_err < tol
            Xn_final, _ = _project_psd(Xn)
            Sp_final = _symmetrize(A * Sn * A' + Q)
            Oeff_final = _symmetrize(Obase + beta * (A' * Xn_final * A))
            return (
                Sigma_prior = Sp_final,
                Sigma_post = Sn,
                Xi = Xn_final,
                Omega_eff = Oeff_final,
                Inats = Inats,
                L_star = Lstar,
                L_env = L_env,
                converged = true,
                iterations = iter,
            )
        end

        xk = _ri_pack_pair(Spost, Xi)
        gk = _ri_pack_pair(Sn, Xn)
        rk = gk - xk
        rnorm = norm(rk)

        if method === :logdet_barrier && safe_x !== nothing && rnorm > T(2) * safe_rnorm
            empty!(hist)
            empty!(resids)
            xd = (one(T) - damp) * safe_x + damp * safe_g
            Spost, Xi = _ri_unpack_pair(xd, n)
            L_prev = safe_L
            safe_x = nothing
            safe_rnorm = T(Inf)
            continue
        end

        safe_x = xk
        safe_g = gk
        safe_L = L_prev
        safe_rnorm = rnorm

        push!(hist, xk)
        push!(resids, rk)
        if length(hist) > 8
            popfirst!(hist)
            popfirst!(resids)
        end

        allow_aa = length(hist) >= 2 && (is_stable || Inats > T(1e-12))
        if allow_aa
            xc = _anderson_accelerate(hist, resids, 6)
            Sc_raw, Xc_raw = _ri_unpack_pair(xc, n)
            Sc, okS = _project_psd(Sc_raw)
            Xc, okX = _project_psd(Xc_raw)
            if okS && okX && norm(Sc) < S_limit
                if method === :water_filling
                    Spc = _symmetrize(A * Sc * A' + Q)
                    Oeffc = _symmetrize(Obase + beta * (A' * Xc * A))
                    Snc, Xnc, Inats_c = _ri_wf_step(Spc, Oeffc, omega)
                    rc_norm = norm(_ri_pack_pair(Snc, Xnc) - _ri_pack_pair(Sc, Xc))
                    if isfinite(rc_norm) && rc_norm <= rnorm
                        Spost = Sc
                        Xi = Xc
                        cached_wf = (Spc, Oeffc, Snc, Xnc, Inats_c)
                        continue
                    end
                else
                    Spost = Sc
                    Xi = Xc
                    continue
                end
            end
            empty!(hist)
            empty!(resids)
        end

        Spost = (one(T) - damp) * Spost + damp * Sn
        Xi = (one(T) - damp) * Xi + damp * Xn
    end

    if cached_wf !== nothing
        Sp_last, Oeff_last, Sn, Xn, Inats = cached_wf
        Lstar = zeros(T, n, n)
        L_env = zeros(T, n, n)
    else
        Sp_last = _symmetrize(A * Spost * A' + Q)
        Oeff_last = _symmetrize(Obase + beta * (A' * Xi * A))
        if method === :water_filling
            Sn, Xn, Inats = _ri_wf_step(Sp_last, Oeff_last, omega)
            Lstar = zeros(T, n, n)
            L_env = zeros(T, n, n)
        else
            Sn, Xn, Inats, Lstar, L_env = _ri_lb_step(Sp_last, Oeff_last, omega, L_prev, g_tol_lb)
        end
    end
    Xn_last, _ = _project_psd(Xn)
    return (
        Sigma_prior = Sp_last,
        Sigma_post = Sn,
        Xi = Xn_last,
        Omega_eff = Oeff_last,
        Inats = Inats,
        L_star = Lstar,
        L_env = L_env,
        converged = false,
        iterations = max_iter,
    )
end

# =============================================================================
# Endogenous Signal Extraction & Detectability Check
# =============================================================================

function _ri_extract_signals(
    Sigma_prior::Matrix{T},
    Sigma_post::Matrix{T},
    Omega_eff::Matrix{T},
    omega::T,
    method::Symbol,
    L_env::Matrix{T},
) where {T<:AbstractFloat}
    n = size(Sigma_prior, 1)
    if omega == zero(T)
        return (
            Sigma_post_out = zeros(T, n, n),
            signal_rank = n,
            Y_signal = Matrix{T}(I, n, n),
            Sigma_psi = zeros(T, n, n),
            K_gain = Matrix{T}(I, n, n),
            capacity_nats = T(Inf),
            capacity_bits = T(Inf),
        )
    end
    if isinf(omega)
        return (
            Sigma_post_out = copy(Sigma_prior),
            signal_rank = 0,
            Y_signal = zeros(T, n, 0),
            Sigma_psi = zeros(T, 0, 0),
            K_gain = zeros(T, n, 0),
            capacity_nats = zero(T),
            capacity_bits = zero(T),
        )
    end

    S_half, U, d, _ = _ri_whitened_modes(Sigma_prior, Omega_eff)
    act = findall(i -> T(2) * d[i] > omega * (one(T) + T(1e-9)), 1:n)
    r_s = length(act)

    if r_s == 0
        return (
            Sigma_post_out = copy(Sigma_prior),
            signal_rank = 0,
            Y_signal = zeros(T, n, 0),
            Sigma_psi = zeros(T, 0, 0),
            K_gain = zeros(T, n, 0),
            capacity_nats = zero(T),
            capacity_bits = zero(T),
        )
    end

    Delta_prec = if method === :logdet_barrier
        Symmetric(_symmetrize(L_env * L_env'))
    else
        V_prec = Matrix{T}(undef, n, r_s)
        for (k, idx) in enumerate(act)
            z = S_half * @view U[:, idx]
            V_prec[:, k] .= (Omega_eff * z) ./ d[idx]
        end
        w_prec = (T(2) .* d[act] ./ omega) .- one(T)
        Symmetric(_symmetrize(V_prec * Diagonal(w_prec) * V_prec'))
    end

    F_dp = eigen(Delta_prec)
    top_idx = n:-1:(n - r_s + 1)
    lam_p = max.(F_dp.values[top_idx], T(1e-30))
    V_s = Matrix{T}(F_dp.vectors[:, top_idx])
    _ri_canonicalize_eigvecs!(V_s)

    Sigma_psi = Matrix{T}(Diagonal(one(T) ./ lam_p))
    K_gain = Matrix{T}(Sigma_post * V_s * Diagonal(lam_p))
    capacity_nats = T(0.5) * sum(i -> log(T(2) * d[i] / omega), act)
    capacity_bits = capacity_nats / log(T(2))

    return (
        Sigma_post_out = Sigma_post,
        signal_rank = r_s,
        Y_signal = V_s,
        Sigma_psi = Sigma_psi,
        K_gain = K_gain,
        capacity_nats = capacity_nats,
        capacity_bits = capacity_bits,
    )
end

function _ri_check_detectable(A::Matrix{T}, B::Matrix{T}, Obase::Matrix{T}) where {T<:AbstractFloat}
    n = size(A, 1)
    vals = eigvals(A)
    scale_A = max(opnorm(A, Inf), one(T))
    scale_O = max(opnorm(Obase, Inf), one(T))
    scale_B = max(opnorm(B, Inf), one(T))
    tol_pbh = sqrt(eps(T)) * max(scale_A, scale_O)
    tol_eig = sqrt(eps(T)) * scale_A
    Ac = Matrix{Complex{T}}(A)
    Oc = Matrix{Complex{T}}(Obase)
    Bc = Matrix{Complex{T}}(B)
    Ic = Matrix{Complex{T}}(I, n, n)

    for lam in vals
        abs(lam) >= one(T) || continue
        M_pbh = vcat(lam * Ic - Ac, Oc)
        sv = svd(M_pbh)
        null_idx = findall(<=(tol_pbh), sv.S)
        isempty(null_idx) && continue
        svA = svd(lam * Ic - Ac)
        left_idx = findall(<=(tol_eig), svA.S)
        isempty(left_idx) && continue
        U_L = svA.U[:, left_idx]
        V_R = sv.V[:, null_idx]
        if opnorm(U_L' * V_R, Inf) > sqrt(eps(T)) && opnorm(U_L' * Bc, Inf) > sqrt(eps(T)) * scale_B
            throw(ArgumentError(
                "RI problem has an undetectable unstable mode at λ = $(lam) excited by shocks; " *
                "no finite steady-state covariance exists."))
        end
    end
    return nothing
end

function _ri_normalize_warm_state(::Type{TW}, warm_state, n::Int) where {TW<:AbstractFloat}
    warm_state === nothing && return nothing
    if warm_state isa SimsKalmanSolution
        size(warm_state.Sigma_post) == (n, n) || return nothing
        Sp = Matrix{TW}(warm_state.Sigma_prior)
        Oeff = Matrix{TW}(warm_state.Omega_benefit)
        om = TW(warm_state.omega)
        if isfinite(om) && om > zero(TW)
            _, Xi_w, _ = _ri_wf_step(Sp, Oeff, om)
            return (Matrix{TW}(warm_state.Sigma_post), Xi_w, nothing)
        else
            return (Matrix{TW}(warm_state.Sigma_post), Oeff, nothing)
        end
    elseif warm_state isa Tuple && length(warm_state) == 3
        S1 = Matrix{TW}(warm_state[1])
        X1 = Matrix{TW}(warm_state[2])
        L1 = warm_state[3] === nothing ? nothing : Matrix{TW}(warm_state[3])
        (size(S1) == (n, n) && size(X1) == (n, n)) || return nothing
        return (S1, X1, L1)
    elseif warm_state isa Tuple && length(warm_state) == 2
        S1 = Matrix{TW}(warm_state[1])
        X1 = Matrix{TW}(warm_state[2])
        (size(S1) == (n, n) && size(X1) == (n, n)) || return nothing
        return (S1, X1, nothing)
    end
    throw(ArgumentError(
        "warm_state must be nothing, a SimsKalmanSolution, or a (Sigma_post, Xi[, L_star]) Tuple."))
end

# =============================================================================
# Public API: solve_ri_kalman & Unified solve Dispatch
# =============================================================================

"""
    solve_ri_kalman(prob::RationalInattentionProblem{T};
                    method::Symbol=:water_filling,
                    tol::Real=1e-11,
                    max_iter::Int=2000,
                    warm_state=nothing) where {T<:AbstractFloat} -> SimsKalmanSolution{T}

Solve a steady-state LQG Rational Inattention Kalman filter problem (Sims 2003;
Afrouzi & Yang 2021; Miao, Wu & Young 2022) with full LQG Separation Principle
support whenever `B_u !== nothing` or general `(Q_x, N_xu, R_u)` is supplied.

Supports boundary values (`capacity = 0.0`, `capacity = Inf`, `omega = 0.0`,
`omega = Inf`), consistent `:bits`/`:nats` conversion on both capacity and cost,
and optional `warm_state` (either a previous [`SimsKalmanSolution`](@ref) or a
`(Sigma_post, Xi[, L_star])` tuple).

# Keyword Arguments
- `method::Symbol=:water_filling`: LQG RI solver algorithm (`:water_filling` or `:logdet_barrier`).
- `tol::Real=1e-11`: convergence tolerance for the fixed-point Riccati / water-filling iteration.
- `max_iter::Int=2000`: maximum number of solver iterations.
- `warm_state=nothing`: optional warm-start state (`SimsKalmanSolution` or `(Sigma_post, Xi[, L_star])` tuple).
"""
function solve_ri_kalman(
    prob::RationalInattentionProblem{T};
    method::Symbol=:water_filling,
    tol::Real=1e-11,
    max_iter::Int=2000,
    warm_state=nothing,
) where {T<:AbstractFloat}
    method in (:water_filling, :logdet_barrier) || throw(ArgumentError(
        "method must be :water_filling or :logdet_barrier, got :$method"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))

    TW = T <: Union{Float16, Float32} ? Float64 : T
    ws = _ri_normalize_warm_state(TW, warm_state, size(prob.A, 1))
    return _solve_ri_kalman_impl(TW, prob, method, max(TW(tol), TW(10) * eps(TW)), max_iter; warm_state=ws)
end

solve(prob::RationalInattentionProblem; kwargs...) = solve_ri_kalman(prob; kwargs...)

function _solve_ri_kalman_impl(
    ::Type{TW},
    prob::RationalInattentionProblem{T},
    method::Symbol,
    tol_w::TW,
    max_iter::Int;
    warm_state::Union{Nothing,Tuple{Matrix{TW},Matrix{TW},Union{Nothing,Matrix{TW}}}}=nothing,
) where {T<:AbstractFloat, TW<:AbstractFloat}
    lqg = _ri_effective_lqg(TW, prob)
    A = lqg.A
    B = lqg.B
    Q = lqg.Q
    Obase = lqg.Obase
    F_policy = lqg.F_policy
    beta = lqg.beta
    n = size(A, 1)

    eigs_A = eigvals(A)
    rho_A = maximum(abs, eigs_A; init=zero(TW))
    is_stable = rho_A < one(TW)

    # ---- Fast path 1: Full Information (capacity == Inf or omega == 0.0) ----
    is_fire = (prob.capacity !== nothing && isinf(prob.capacity)) ||
              (prob.omega !== nothing && prob.omega == zero(T))
    if is_fire
        return SimsKalmanSolution{T}(
            prob,
            Matrix{T}(Q),
            zeros(T, n, n),
            Matrix{T}(Obase),
            zero(T),
            T(Inf),
            T(Inf),
            n,
            Matrix{T}(I, n, n),
            zeros(T, n, n),
            Matrix{T}(I, n, n),
            Matrix{T}(F_policy),
            zero(T),
            true,
            0,
            method,
        )
    end

    # ---- Fast path 2: Zero Attention (capacity == 0.0 or omega == Inf) ----
    is_zero_att = (prob.capacity !== nothing && prob.capacity == zero(T)) ||
                  (prob.omega !== nothing && isinf(prob.omega))
    if is_zero_att
        is_stable || throw(ArgumentError(
            "Zero Shannon attention (capacity = 0 or omega = Inf) cannot stabilize an unstable state transition A (ρ = $rho_A ≥ 1)."))
        Su = _symmetrize(solve_lyapunov(A, B))
        Xz = _symmetrize(_dlyap(sqrt(beta) * Matrix{TW}(A'), Obase;
                                tol=TW(1e-13), warn_label="solve_ri_kalman"))
        _, _, d0, _ = _ri_whitened_modes(Su, Xz)
        om_out = (prob.omega !== nothing && isinf(prob.omega)) ? T(Inf) :
                 T(isempty(d0) ? zero(TW) : TW(2) * max(d0[1], zero(TW)))
        return SimsKalmanSolution{T}(
            prob,
            Matrix{T}(Su),
            Matrix{T}(Su),
            Matrix{T}(Xz),
            om_out,
            zero(T),
            zero(T),
            0,
            zeros(T, n, 0),
            zeros(T, 0, 0),
            zeros(T, n, 0),
            Matrix{T}(F_policy),
            T(tr(Obase * Su)),
            true,
            0,
            method,
        )
    end

    is_stable || _ri_check_detectable(A, B, Obase)

    Sigma_uncond = is_stable ? _symmetrize(solve_lyapunov(A, B)) : nothing
    Xi_zero = is_stable ?
        _symmetrize(_dlyap(sqrt(beta) * Matrix{TW}(A'), Obase;
                           tol=TW(1e-13), warn_label="solve_ri_kalman")) :
        nothing

    local omega_star::TW
    local res_fp
    total_iters = 0

    if prob.omega !== nothing
        # Consistent units conversion: ω_nat = ω_bit / ln(2) when units == :bits
        omega_star = _info_cost_to_per_nat(TW(prob.omega), prob.units)
        res_fp = _ri_solve_fixed_omega(
            A, B, Q, Obase, beta, omega_star, method, tol_w, max_iter;
            Sigma_uncond=Sigma_uncond, Xi_zero=Xi_zero, warm_state=warm_state,
        )
        total_iters = res_fp.iterations
    else
        kappa_nats = _info_cap_to_nats(TW(prob.capacity), prob.units)

        if !is_stable
            min_rate = sum(ev -> log(max(abs(ev), one(TW))), eigs_A)
            kappa_nats <= min_rate && throw(ArgumentError(
                "Insufficient Shannon capacity κ = $(kappa_nats) nats to stabilize unstable " *
                "state transition (minimum required > $(min_rate) nats)."))
        end

        # Exact 1D closed-form steady state in capacity mode for :water_filling
        solved_1d = false
        if n == 1 && method === :water_filling
            if is_stable && (norm(Sigma_uncond) <= TW(1e-30) || norm(Obase) <= TW(1e-30))
                throw(ArgumentError(
                    "Cannot allocate positive Shannon capacity κ > 0 when shock covariance Q " *
                    "or tracking payoff Ω_base is zero."))
            end
            q1 = Q[1, 1]
            h2m1 = Obase[1, 1]
            if q1 > TW(1e-30) && h2m1 > TW(1e-30)
                if kappa_nats >= TW(150)
                    # Near-FIRE asymptotic precision limit without exp(2κ) overflow
                    return SimsKalmanSolution{T}(
                        prob,
                        Matrix{T}(Q),
                        zeros(T, 1, 1),
                        Matrix{T}(Obase),
                        zero(T),
                        T(kappa_nats / log(TW(2))),
                        T(kappa_nats),
                        1,
                        ones(T, 1, 1),
                        zeros(T, 1, 1),
                        ones(T, 1, 1),
                        Matrix{T}(F_policy),
                        zero(T),
                        true,
                        1,
                        method,
                    )
                end
                a1 = A[1, 1]
                a2 = a1 * a1
                r_info = exp(TW(2) * kappa_nats)
                denom_s = one(TW) - a2 / r_info
                denom_o = one(TW) - beta * a2 / r_info
                if denom_s > zero(TW) && denom_o > zero(TW)
                    sp = q1 / denom_s
                    spost = sp / r_info
                    oeff = h2m1 / denom_o
                    xi = oeff / r_info
                    om_1d = TW(2) * sp * oeff / r_info
                    if isfinite(sp) && isfinite(om_1d) && om_1d > zero(TW)
                        omega_star = om_1d
                        res_fp = (
                            Sigma_prior = fill(sp, 1, 1),
                            Sigma_post = fill(spost, 1, 1),
                            Xi = fill(xi, 1, 1),
                            Omega_eff = fill(oeff, 1, 1),
                            Inats = kappa_nats,
                            L_star = zeros(TW, 1, 1),
                            L_env = zeros(TW, 1, 1),
                            converged = true,
                            iterations = 1,
                        )
                        total_iters = 1
                        solved_1d = true
                    end
                end
            end
        end

        if !solved_1d
            inner_tol = min(tol_w, TW(1e-12)) * TW(0.05)
            brent_tol = min(tol_w, TW(1e-12))
            warm_ref = Ref{Union{Nothing,Tuple{Matrix{TW},Matrix{TW},Union{Nothing,Matrix{TW}}}}}(warm_state)

            function eval_excess_info(om::TW)
                r = try
                    _ri_solve_fixed_omega(
                        A, B, Q, Obase, beta, om, method, inner_tol, max_iter;
                        Sigma_uncond=Sigma_uncond, Xi_zero=Xi_zero, warm_state=warm_ref[],
                    )
                catch e
                    (e isa ArgumentError && occursin("diverged", e.msg)) && return TW(NaN)
                    rethrow()
                end
                if r.converged
                    warm_ref[] = (r.Sigma_post, r.Xi, method === :logdet_barrier ? r.L_star : nothing)
                end
                total_iters += 1
                return r.Inats - kappa_nats
            end

            local om_lo::TW, om_hi::TW, f_lo::TW, f_hi::TW
            if is_stable
                if norm(Sigma_uncond) <= TW(1e-30) || norm(Obase) <= TW(1e-30)
                    throw(ArgumentError(
                        "Cannot allocate positive Shannon capacity κ > 0 when shock covariance Q " *
                        "or tracking payoff Ω_base is zero."))
                end
                _, _, d0, _ = _ri_whitened_modes(Sigma_uncond, Xi_zero)
                om_zero = isempty(d0) ? zero(TW) : TW(2) * d0[1]
                om_zero <= TW(1e-30) && throw(ArgumentError(
                    "Zero-attention threshold ω_zero is zero; cannot allocate positive capacity κ > 0."))

                om_init = max(om_zero * exp(-TW(2) * kappa_nats / max(n, 1)) * TW(0.5),
                              om_zero * TW(1e-12))
                om_lo, om_hi, f_lo, f_hi = _bracket_decreasing_root(
                    eval_excess_info, om_init;
                    step_down=TW(0.25),
                    x_hi_known=om_zero, f_hi_known=-kappa_nats,
                    err_msg="Failed to bracket Shannon capacity κ = $(kappa_nats) nats from below.",
                )
            else
                om_try = max(tr(Obase * Q), norm(Obase) * max(norm(Q), one(TW)), one(TW))
                om_lo, om_hi, f_lo, f_hi = _bracket_decreasing_root(
                    eval_excess_info, om_try;
                    step_up=TW(4), step_down=TW(0.25),
                    err_msg="Failed to bracket Shannon capacity κ = $(kappa_nats) nats.",
                )
            end

            omega_star, _, _ = _brent_root(
                eval_excess_info, om_lo, om_hi, f_lo, f_hi;
                tol=brent_tol, max_eval=100,
            )
            res_fp = _ri_solve_fixed_omega(
                A, B, Q, Obase, beta, omega_star, method, tol_w, max_iter;
                Sigma_uncond=Sigma_uncond, Xi_zero=Xi_zero, warm_state=warm_ref[],
            )
            total_iters = max(total_iters, res_fp.iterations)
        end
    end

    sig = _ri_extract_signals(
        res_fp.Sigma_prior,
        res_fp.Sigma_post,
        res_fp.Omega_eff,
        omega_star,
        method,
        res_fp.L_env,
    )

    expected_loss = TW(tr(Obase * sig.Sigma_post_out))

    return SimsKalmanSolution{T}(
        prob,
        Matrix{T}(res_fp.Sigma_prior),
        Matrix{T}(sig.Sigma_post_out),
        Matrix{T}(res_fp.Omega_eff),
        T(omega_star),
        T(sig.capacity_bits),
        T(sig.capacity_nats),
        sig.signal_rank,
        Matrix{T}(sig.Y_signal),
        Matrix{T}(sig.Sigma_psi),
        Matrix{T}(sig.K_gain),
        Matrix{T}(F_policy),
        T(expected_loss),
        res_fp.converged,
        total_iters,
        method,
    )
end
