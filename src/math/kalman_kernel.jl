# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Consolidated Parametric Kalman Kernel (T147 / #246)
# =============================================================================
# One correct forward filter shared by the domain-specific wrappers (ARIMA, BN,
# factor DFM, nowcast, DSGE). Predict-then-update, Joseph-stabilized covariance,
# `safe_cholesky` + triangular solves for the gain with the log-det taken from the
# SAME factor, an always-add likelihood (a degenerate innovation covariance is
# regularized + warned, never silently dropped), NaN entries treated as missing
# (row-dropped per step), and a scalar / rank-1 specialization for single-obs series.
#
# System (time-invariant matrices):
#     x_t = b + Tt x_{t-1} + η_t ,   Cov(η) = RQR   (RQR = R Q R', pre-formed by caller)
#     y_t = d + Z  x_t      + ν_t ,   Cov(ν) = Hobs
#
# Naming trap (R1): the core `_kalman_update(x_pred,P_pred,y,H,R)` names the
# OBSERVATION matrix `H` and the OBSERVATION-noise covariance `R`. Here `Z` is the
# observation matrix and `Hobs` the observation-noise covariance (Harvey convention).
# The kernel's inlined update is numerically identical to
# `_kalman_update(x_pred, P_pred, y-d, Z, Hobs)` plus the log-det from the same factor.

@inline _kalman_val(x::AbstractFloat) = x
@inline _kalman_val(x::ForwardDiff.Dual) = ForwardDiff.value(x)
@inline _kalman_eps(::Type{T}) where {T<:AbstractFloat} = eps(T)
@inline _kalman_eps(::Type{D}) where {D<:ForwardDiff.Dual} = eps(ForwardDiff.valtype(D))
@inline _kalman_eps(::Type{T}) where {T<:Real} = eps(float(T))
@inline _kalman_valtype(::Type{T}) where {T<:AbstractFloat} = T
@inline _kalman_valtype(::Type{D}) where {D<:ForwardDiff.Dual} = ForwardDiff.valtype(D)

@inline function _is_diag_matrix(A::AbstractMatrix)
    A isa Diagonal && return true
    n, m = size(A)
    n == m || return false
    @inbounds for j in 1:n, i in 1:n
        i != j && !iszero(A[i, j]) && return false
    end
    return true
end

@inline function _symmetrize!(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    half = T(0.5)
    @inbounds for j in 1:n
        for i in 1:(j - 1)
            v = half * (A[i, j] + A[j, i])
            A[i, j] = v
            A[j, i] = v
        end
    end
    return A
end

@inline function _max_abs_diff(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T<:AbstractFloat}
    md = zero(T)
    @inbounds for i in eachindex(A, B)
        d = abs(A[i] - B[i])
        isfinite(d) || return T(Inf)
        if d > md
            md = d
        end
    end
    return md
end

@inline function _riccati_converged(P_curr::AbstractMatrix{T}, P_prev::AbstractMatrix{T},
                                    eps_T::T) where {T<:AbstractFloat}
    p_scale = zero(T)
    @inbounds for i in eachindex(P_curr)
        a = abs(P_curr[i])
        isfinite(a) || return false
        a > p_scale && (p_scale = a)
    end
    p_scale == zero(T) && return all(iszero, P_prev)
    tol = max(T(1e-12), T(100) * eps_T) * p_scale
    return _max_abs_diff(P_curr, P_prev) < tol
end

@inline function _all_diag_pos(A::AbstractMatrix)
    n = size(A, 1)
    @inbounds for i in 1:n
        v = _kalman_val(A[i, i])
        (isfinite(v) && v > zero(v)) || return false
    end
    return true
end

"""
    _kalman_init(mode, Tt, RQR, n_state; a0=nothing, P0=nothing, kappa=1e6, stationary_tol=1e-6)
        -> (a0::Vector{T}, P0::Matrix{T})

Build the forward filter's initial `(mean, covariance)`. Modes:
- `:explicit`   — pass `a0`,`P0` through (caller-supplied, e.g. nowcast).
- `:stationary` — `a0=0`; `P0` solves `P = Tt P Tt' + RQR` via `_dlyap` (doubling, residual-checked, Bartels-Stewart fallback). Errors if `Tt` is not stable.
- `:diffuse`    — `a0=0`; `P0 = _diffuse_initial_covariance(Tt, RQR; kappa, tol)` (κ on the unit-root subspace, finite Lyapunov on the stationary complement). Collapses to `:stationary` when `Tt` is fully stable.
- `:kappa`      — `a0=0`; `P0 = kappa·I` (flat large-variance prior; the bit-compat bridge for the old `1e6·I` / `10·I` / `P[1,1]=1e6` fallbacks).
"""
function _kalman_init(mode::Symbol, Tt::AbstractMatrix{T}, RQR::AbstractMatrix{T},
                      n_state::Integer; a0=nothing, P0=nothing,
                      kappa::Real=1e6, stationary_tol::Real=1e-6) where {T<:Real}
    if mode === :explicit
        (a0 === nothing || P0 === nothing) &&
            throw(ArgumentError("Kalman init :explicit requires both a0 and P0"))
        return Vector{T}(a0), Matrix{T}(P0)
    end
    a_init = a0 === nothing ? zeros(T, n_state) : Vector{T}(a0)
    if mode === :kappa
        return a_init, Matrix{T}(T(kappa) * Matrix{T}(I, n_state, n_state))
    end
    if T <: AbstractFloat
        if mode === :stationary
            rho = maximum(abs, eigvals(Matrix(Tt)))
            rho >= one(T) - T(stationary_tol) &&
                throw(ArgumentError("Kalman init :stationary but the transition is not stable " *
                    "(max|eig| = $(rho) ≥ 1); use :diffuse or :kappa."))
            return a_init, Matrix{T}(_dlyap(Matrix{T}(Tt), Matrix{T}(RQR);
                                            warn_label="Kalman :stationary init"))
        elseif mode === :diffuse
            return a_init, Matrix{T}(_diffuse_initial_covariance(Tt, RQR; kappa=T(kappa), tol=T(stationary_tol), warn=false))
        end
    else
        V = _kalman_valtype(T)
        Tt_val = Matrix{V}(_kalman_val.(Tt))
        if mode === :stationary
            rho = maximum(abs, eigvals(Tt_val))
            rho >= one(V) - V(stationary_tol) &&
                throw(ArgumentError("Kalman init :stationary but the transition is not stable " *
                    "(max|eig| = $(rho) ≥ 1); use :diffuse or :kappa."))
            return a_init, Matrix{T}(_dlyap_generic(Matrix{T}(Tt), Matrix{T}(RQR)))
        elseif mode === :diffuse
            Sch = schur(Tt_val)
            nonstat = abs.(Sch.values) .>= (one(V) - V(stationary_tol))
            d_ns = count(nonstat)
            if d_ns == 0
                return a_init, Matrix{T}(_dlyap_generic(Matrix{T}(Tt), Matrix{T}(RQR)))
            elseif d_ns == n_state
                return a_init, Matrix{T}(T(kappa) * Matrix{T}(I, n_state, n_state))
            else
                ordschur!(Sch, nonstat)
                U = Sch.Z
                Prot = zeros(T, n_state, n_state)
                @inbounds for i in 1:d_ns
                    Prot[i, i] = T(kappa)
                end
                U2 = @view U[:, (d_ns + 1):n_state]
                S22 = Matrix{T}(U2' * Tt * U2)
                Q22 = Matrix{T}(U2' * RQR * U2)
                _symmetrize!(Q22)
                Prot[(d_ns + 1):n_state, (d_ns + 1):n_state] .= _dlyap_generic(S22, Q22)
                P_out = Matrix{T}(U * Prot * U')
                _symmetrize!(P_out)
                return a_init, P_out
            end
        end
    end
    throw(ArgumentError("Unknown Kalman init mode :$mode " *
        "(expected :explicit, :stationary, :diffuse, or :kappa)"))
end

# =============================================================================
# Exact Koopman–Durbin (2003) / Durbin–Koopman (2012, Ch. 5) Diffuse Kalman
# =============================================================================

"""
    _diffuse_partition(G1, RQR; tol=1e-6) -> (d::Int, P_inf::Matrix{T}, P_star::Matrix{T})

Ordered real-Schur decomposition of initial state covariance `P_0(κ) = P_* + κ P_∞`
into the rank-`d` diffuse projector `P_∞ = U_1 U_1'` (nonstationary eigenvalues
`|λ| ≥ 1 - tol`) and stationary Lyapunov covariance `P_* = U_2 P_22 U_2'` on the
orthogonal complement (Durbin & Koopman 2012, Ch. 5). Generic over `AbstractFloat`
and `ForwardDiff.Dual` (including exact Sylvester invariant-subspace derivatives),
with zero per-draw `@warn` emissions (A17).
"""
function _diffuse_partition(G1::AbstractMatrix{T}, RQR::AbstractMatrix{T};
                            tol::Real=1e-6) where {T<:Real}
    n = size(G1, 1)
    n == 0 && return 0, zeros(T, 0, 0), zeros(T, 0, 0)
    V = _kalman_valtype(T)
    tol_eff = max(V(tol), V(100) * eps(V))
    G1_val = Matrix{V}(_kalman_val.(G1))
    Sch = schur(G1_val)
    nonstat = abs.(Sch.values) .>= (one(V) - tol_eff)
    d = count(nonstat)
    if d == 0
        P_star = T <: AbstractFloat ?
            Matrix{T}(_dlyap(Matrix{T}(G1), Matrix{T}(RQR))) :
            Matrix{T}(_dlyap_generic(Matrix{T}(G1), Matrix{T}(RQR)))
        _symmetrize!(P_star)
        return 0, zeros(T, n, n), P_star
    end
    ordschur!(Sch, nonstat)
    U = Matrix{V}(Sch.Z)
    U1_v = Matrix{V}(@view U[:, 1:d])
    if d == n
        P_inf = Matrix{T}(I, n, n)
        return d, P_inf, zeros(T, n, n)
    end
    U2_v = Matrix{V}(@view U[:, (d + 1):n])
    if T <: AbstractFloat
        P_inf = Matrix{T}(U1_v * U1_v')
        _symmetrize!(P_inf)
        S22 = Matrix{T}(U2_v' * G1 * U2_v)
        Q22 = Matrix{T}(U2_v' * RQR * U2_v)
        _symmetrize!(Q22)
        P22 = Matrix{T}(_dlyap(S22, Q22))
        P_star = Matrix{T}(U2_v * P22 * U2_v')
        _symmetrize!(P_star)
        return d, P_inf, P_star
    end

    # ForwardDiff.Dual path: propagate exact invariant-subspace rotation δU via Sylvester
    # S22 * X - X * S11 = -U2' * δG1 * U1 whenever U2' * δG1 * U1 ≠ 0.
    m = n - d
    S11_v = Matrix{V}(@view Sch.T[1:d, 1:d])
    S22_v = Matrix{V}(@view Sch.T[(d + 1):n, (d + 1):n])
    N_p = ForwardDiff.npartials(first(G1))
    Tag = ForwardDiff.tagtype(T)
    K_syl = kron(Matrix{V}(I, d, d), S22_v) - kron(Matrix{V}(S11_v'), Matrix{V}(I, m, m))
    K_lu = lu(K_syl; check=false)
    dU1 = Vector{Matrix{V}}(undef, N_p)
    dU2 = Vector{Matrix{V}}(undef, N_p)
    for k in 1:N_p
        dG1_k = Matrix{V}(ForwardDiff.partials.(G1, k))
        rhs = -(U2_v' * dG1_k * U1_v)
        if !all(iszero, rhs) && issuccess(K_lu)
            Xk = reshape(K_lu \ vec(rhs), m, d)
            dU1[k] = U2_v * Xk
            dU2[k] = -(U1_v * Xk')
        else
            dU1[k] = zeros(V, n, d)
            dU2[k] = zeros(V, n, m)
        end
    end
    U1_d = Matrix{T}(undef, n, d)
    @inbounds for j in 1:d, i in 1:n
        pt = ForwardDiff.Partials{N_p,V}(ntuple(k -> dU1[k][i, j], Val(N_p)))
        U1_d[i, j] = ForwardDiff.Dual{Tag}(U1_v[i, j], pt)
    end
    U2_d = Matrix{T}(undef, n, m)
    @inbounds for j in 1:m, i in 1:n
        pt = ForwardDiff.Partials{N_p,V}(ntuple(k -> dU2[k][i, j], Val(N_p)))
        U2_d[i, j] = ForwardDiff.Dual{Tag}(U2_v[i, j], pt)
    end
    P_inf = Matrix{T}(U1_d * U1_d')
    _symmetrize!(P_inf)
    S22 = Matrix{T}(U2_d' * G1 * U2_d)
    Q22 = Matrix{T}(U2_d' * RQR * U2_d)
    _symmetrize!(Q22)
    P22 = Matrix{T}(_dlyap_generic(S22, Q22))
    P_star = Matrix{T}(U2_d * P22 * U2_d')
    _symmetrize!(P_star)
    return d, P_inf, P_star
end

function _diffuse_partition_full(G1::AbstractMatrix{T}, RQR::AbstractMatrix{T};
                                 tol::Real=1e-6) where {T<:AbstractFloat}
    n = size(G1, 1)
    n == 0 && return (d=0, P_inf=zeros(T, 0, 0), P_star=zeros(T, 0, 0),
                      U1=zeros(T, 0, 0), U2=zeros(T, 0, 0),
                      S11=zeros(T, 0, 0), S12=zeros(T, 0, 0),
                      S22=zeros(T, 0, 0), P22=zeros(T, 0, 0))
    Sch = schur(Matrix{T}(G1))
    nonstat = abs.(Sch.values) .>= (one(T) - T(tol))
    d = count(nonstat)
    if d == 0
        P_star = Matrix{T}(_dlyap(Matrix{T}(G1), Matrix{T}(RQR)))
        _symmetrize!(P_star)
        return (d=0, P_inf=zeros(T, n, n), P_star=P_star,
                U1=zeros(T, n, 0), U2=Matrix{T}(I, n, n),
                S11=zeros(T, 0, 0), S12=zeros(T, 0, n),
                S22=Matrix{T}(G1), P22=P_star)
    end
    ordschur!(Sch, nonstat)
    U = Matrix{T}(Sch.Z)
    U1 = Matrix{T}(@view U[:, 1:d])
    U2 = Matrix{T}(@view U[:, (d + 1):n])
    S11 = Matrix{T}(@view Sch.T[1:d, 1:d])
    S12 = Matrix{T}(@view Sch.T[1:d, (d + 1):n])
    S22 = Matrix{T}(@view Sch.T[(d + 1):n, (d + 1):n])
    P_inf = d == n ? Matrix{T}(I, n, n) : Matrix{T}(U1 * U1')
    _symmetrize!(P_inf)
    P22 = if d < n
        Q22 = Matrix{T}(U2' * RQR * U2)
        _symmetrize!(Q22)
        Matrix{T}(_dlyap(S22, Q22))
    else
        zeros(T, 0, 0)
    end
    P_star = d < n ? Matrix{T}(U2 * P22 * U2') : zeros(T, n, n)
    _symmetrize!(P_star)
    return (d=d, P_inf=P_inf, P_star=P_star, U1=U1, U2=U2,
            S11=S11, S12=S12, S22=S22, P22=P22)
end

function _kalman_init_diffuse(Tt::AbstractMatrix{T}, RQR::AbstractMatrix{T},
                              n_state::Integer; a0=nothing,
                              stationary_tol::Real=1e-6) where {T<:Real}
    a_init = a0 === nothing ? zeros(T, n_state) : Vector{T}(a0)
    d, P_inf, P_star = _diffuse_partition(Tt, RQR; tol=stationary_tol)
    return a_init, P_star, P_inf, d
end

# Generic in-place lower Cholesky for small Dual matrices inside diffuse whitening
function _diffuse_small_chol(H::Matrix{T}) where {T<:Real}
    k = size(H, 1)
    L = zeros(T, k, k)
    V = _kalman_valtype(T)
    @inbounds for j in 1:k
        s = H[j, j]
        for p in 1:(j - 1)
            s -= L[j, p] * L[j, p]
        end
        sv = _kalman_val(s)
        (sv > zero(V) && isfinite(sv)) || return L, false
        Ljj = sqrt(s)
        L[j, j] = Ljj
        inv_Ljj = one(T) / Ljj
        for i in (j + 1):k
            s2 = H[i, j]
            for p in 1:(j - 1)
                s2 -= L[i, p] * L[j, p]
            end
            L[i, j] = s2 * inv_Ljj
        end
    end
    return L, true
end

"""
    _kalman_exact_diffuse_prefix!(store, y, Z, Tt, RQR, Hobs, d, b,
                                  a0, P_star0, P_inf0;
                                  predict_first=true, G=nothing, kappa=1e6)
        -> (ll::T, x_out::Vector{T}, P_out::Matrix{T}, t_next::Int)

Exact Koopman–Durbin (2003) / Durbin–Koopman (2012, Ch. 5) sequential diffuse
Kalman filter prefix. Advances `(a, P_*, P_∞)` period-by-period until `P_∞ ≈ 0`
(or `t > T_obs`), accumulating the exact `κ`-invariant diffuse log-likelihood
`lim_{κ→∞} [log L(κ) + (d_obs/2) log κ]` without any finite-`κ` approximation
error or per-iteration warnings (A17). Supports missing `NaN` entries, diagonal
and non-diagonal `Hobs`, optional correlated state-measurement noise `G`,
optional `KalmanFilterStore` recording, and `ForwardDiff.Dual` arithmetic.
"""
function _kalman_exact_diffuse_prefix!(store, y::AbstractMatrix,
                                       Zm::Matrix{T}, Tm::Matrix{T},
                                       RQRm::Matrix{T}, Hm::Matrix{T},
                                       d_vec, b_vec,
                                       a0::Vector{T}, P_star0::Matrix{T},
                                       P_inf0::Matrix{T};
                                       predict_first::Bool=true,
                                       G::Union{Nothing,Matrix{T}}=nothing,
                                       kappa::Real=1e6) where {T<:Real}
    n_obs, T_obs = size(y)
    n_state = length(a0)
    V = _kalman_valtype(T)
    eps_V = eps(V)
    log2pi = T(log(2 * pi))
    half_T = T(0.5)
    tol_inf = max(V(1e-10), V(500) * eps_V)
    tol_F_rel = max(V(1e-12), V(500) * eps_V)
    tol_F_floor = max(V(1e-14), V(100) * eps_V)
    tol_rem = max(V(1e-10), V(500) * eps_V)
    tol_rem_abs = max(V(1e-8), V(5000) * eps_V)

    x = copy(a0)
    P_star = copy(P_star0)
    P_inf = copy(P_inf0)
    _symmetrize!(P_star)
    _symmetrize!(P_inf)

    # For correlated G, follow _kalman_filter_impl! convention: carry (x_pred, P_pred) across steps
    x_pred_corr = Vector{T}(undef, n_state)
    Ps_pred_corr = Matrix{T}(undef, n_state, n_state)
    Pi_pred_corr = Matrix{T}(undef, n_state, n_state)
    if G !== nothing
        if predict_first
            x_pred_corr = Tm * x
            if b_vec !== nothing
                x_pred_corr .+= b_vec
            end
            Pi_pred_corr = Tm * P_inf * Tm'
            Ps_pred_corr = Tm * P_star * Tm' .+ RQRm
            _symmetrize!(Pi_pred_corr)
            _symmetrize!(Ps_pred_corr)
        else
            copyto!(x_pred_corr, x)
            copyto!(Ps_pred_corr, P_star)
            copyto!(Pi_pred_corr, P_inf)
        end
    end

    ll = zero(T)
    t_next = 1
    keep_innov = store !== nothing && store.v !== nothing

    for t in 1:T_obs
        Pi_check = G === nothing ? P_inf : Pi_pred_corr
        max_inf = maximum(abs, _kalman_val.(Pi_check); init=zero(V))
        if max_inf <= tol_inf
            break
        end
        t_next = t + 1

        local x_pred::Vector{T}, Pi_pred::Matrix{T}, Ps_pred::Matrix{T}
        if G === nothing
            if t == 1 && !predict_first
                x_pred = copy(x)
                Pi_pred = copy(P_inf)
                Ps_pred = copy(P_star)
            else
                x_pred = Tm * x
                if b_vec !== nothing
                    x_pred .+= b_vec
                end
                Pi_pred = Tm * P_inf * Tm'
                Ps_pred = Tm * P_star * Tm' .+ RQRm
            end
            _symmetrize!(Pi_pred)
            _symmetrize!(Ps_pred)
        else
            x_pred = copy(x_pred_corr)
            Pi_pred = copy(Pi_pred_corr)
            Ps_pred = copy(Ps_pred_corr)
        end

        obs_idx = Int[]
        @inbounds for i in 1:n_obs
            !isnan(_kalman_val(y[i, t])) && push!(obs_idx, i)
        end
        k = length(obs_idx)

        a = copy(x_pred)
        Pi = copy(Pi_pred)
        Ps = copy(Ps_pred)

        # Correlated-noise accumulators for t -> t+1 prediction
        x_eta_shift = G === nothing ? Vector{T}(undef, 0) : zeros(T, n_state)
        RQR_rem = G === nothing ? Matrix{T}(undef, 0, 0) : copy(RQRm)
        C_cov = G === nothing ? Matrix{T}(undef, 0, 0) : zeros(T, n_state, n_state)
        v_raw_store = keep_innov ? zeros(V, k) : Vector{V}(undef, 0)
        F_store = keep_innov ? zeros(V, k, k) : Matrix{V}(undef, 0, 0)
        K_eff_store = keep_innov ? zeros(V, n_state, k) : Matrix{V}(undef, 0, 0)

        if k > 0
            Z_t = Zm[obs_idx, :]
            y_t = T[T(y[i, t]) - (d_vec === nothing ? zero(T) : d_vec[i]) for i in obs_idx]
            H_t = Hm[obs_idx, obs_idx]
            G_t = G === nothing ? nothing : G[:, obs_idx]
            if keep_innov
                v_raw = y_t .- Z_t * x_pred
                v_raw_store .= _kalman_val.(v_raw)
                P_comb = Ps_pred .+ T(kappa) .* Pi_pred
                F_comb = Z_t * P_comb * Z_t' .+ H_t
                @inbounds for j in 1:k, i in 1:k
                    F_store[i, j] = _kalman_val(F_comb[i, j])
                end
                _symmetrize!(F_store)
            end

            local Z_tilde::Matrix{T}, y_tilde::Vector{T}, h_tilde::Vector{T}
            local G_tilde::Union{Nothing,Matrix{T}}
            local W_mat::Matrix{V}
            if _is_diag_matrix(H_t)
                Z_tilde = Z_t
                y_tilde = y_t
                h_tilde = T[H_t[i, i] for i in 1:k]
                G_tilde = G_t
                W_mat = keep_innov ? Matrix{V}(I, k, k) : Matrix{V}(undef, 0, 0)
            elseif T <: AbstractFloat
                H_sym = Matrix{T}(half_T .* (H_t .+ H_t'))
                E_h = eigen(Symmetric(H_sym))
                U_H = Matrix{T}(E_h.vectors)
                Z_tilde = U_H' * Z_t
                y_tilde = U_H' * y_t
                h_tilde = T[max(ev, zero(T)) for ev in E_h.values]
                G_tilde = G_t === nothing ? nothing : G_t * U_H
                W_mat = keep_innov ? Matrix{V}(U_H') : Matrix{V}(undef, 0, 0)
            else
                H_sym = Matrix{T}(half_T .* (H_t .+ H_t'))
                L_H, ok_h = _diffuse_small_chol(H_sym)
                if ok_h
                    Z_tilde = LowerTriangular(L_H) \ Z_t
                    y_tilde = LowerTriangular(L_H) \ y_t
                    h_tilde = ones(T, k)
                    G_tilde = G_t === nothing ? nothing : Matrix{T}((LowerTriangular(L_H) \ G_t')')
                    W_mat = keep_innov ? Matrix{V}(LowerTriangular(_kalman_val.(L_H)) \ Matrix{V}(I, k, k)) : Matrix{V}(undef, 0, 0)
                    for i in 1:k
                        ll -= log(L_H[i, i])
                    end
                else
                    H_val = Matrix{V}(_kalman_val.(H_sym))
                    E_h = eigen(Symmetric(H_val))
                    U_H = Matrix{T}(E_h.vectors)
                    Z_tilde = U_H' * Z_t
                    y_tilde = U_H' * y_t
                    H_rot = U_H' * H_sym * U_H
                    h_tilde = T[H_rot[i, i] for i in 1:k]
                    G_tilde = G_t === nothing ? nothing : G_t * U_H
                    W_mat = keep_innov ? Matrix{V}(E_h.vectors') : Matrix{V}(undef, 0, 0)
                end
            end

            pi_scale_period = maximum(abs, _kalman_val.(Pi); init=zero(V))
            for i in 1:k
                z_i = Vector{T}(@view Z_tilde[i, :])
                h_i = h_tilde[i]
                v_i = y_tilde[i] - dot(z_i, a)
                M_inf = Pi * z_i
                F_inf = dot(z_i, M_inf)
                M_star = Ps * z_i
                F_star = dot(z_i, M_star) + h_i
                z_norm2 = dot(_kalman_val.(z_i), _kalman_val.(z_i))
                tol_F = max(tol_F_rel * max(pi_scale_period, one(V)) * max(z_norm2, one(V)), tol_F_floor)

                local k_step_v::Vector{V}
                if _kalman_val(F_inf) > tol_F
                    K0 = M_inf ./ F_inf
                    if G_tilde !== nothing
                        c_i = C_cov * z_i .+ Vector{T}(@view G_tilde[:, i])
                        C_cov = C_cov .- c_i * K0'
                    end
                    a = a .+ K0 .* v_i
                    Pi = Pi .- K0 * M_inf'
                    _symmetrize!(Pi)
                    Ps = Ps .- K0 * M_star' .- M_star * K0' .+ F_star .* (K0 * K0')
                    _symmetrize!(Ps)
                    ll += -half_T * (log2pi + log(F_inf))
                    keep_innov && (k_step_v = _kalman_val.(K0))
                else
                    if _kalman_val(F_star) <= zero(V)
                        F_star = max(F_star, T(eps_V))
                    end
                    K_r = M_star ./ F_star
                    if G_tilde !== nothing
                        c_i = C_cov * z_i .+ Vector{T}(@view G_tilde[:, i])
                        L_i = c_i ./ F_star
                        x_eta_shift = x_eta_shift .+ L_i .* v_i
                        RQR_rem = RQR_rem .- L_i * c_i'
                        _symmetrize!(RQR_rem)
                        C_cov = C_cov .- c_i * K_r'
                    end
                    a = a .+ K_r .* v_i
                    A_j = Ps .- K_r * M_star'
                    w_j = A_j * z_i
                    Ps = A_j .- half_T .* (w_j * K_r' .+ K_r * w_j') .+ h_i .* (K_r * K_r')
                    _symmetrize!(Ps)
                    ll += -half_T * (log2pi + log(F_star) + (v_i * v_i) / F_star)
                    keep_innov && (k_step_v = _kalman_val.(K_r))
                end
                if keep_innov
                    row_i = @view(W_mat[i:i, :]) .- reshape(_kalman_val.(z_i), 1, n_state) * K_eff_store
                    K_eff_store .+= k_step_v * row_i
                end
            end

            # Zero numerical noise in P_inf once diffuse subspace has collapsed
            rem_inf = maximum(abs, _kalman_val.(Pi); init=zero(V))
            if rem_inf <= tol_rem * max(pi_scale_period, one(V)) && rem_inf <= tol_rem_abs
                fill!(Pi, zero(T))
            end
        end

        if store !== nothing
            @inbounds store.a_pred[:, t] = _kalman_val.(x_pred)
            @inbounds store.P_pred[:, :, t] = _kalman_val.(Ps_pred .+ T(kappa) .* Pi_pred)
            @inbounds store.a_filt[:, t] = _kalman_val.(a)
            @inbounds store.P_filt[:, :, t] = _kalman_val.(Ps .+ T(kappa) .* Pi)
            if keep_innov
                store.v[t] = v_raw_store
                store.F[t] = F_store
                store.K[t] = K_eff_store
            end
        end

        if G === nothing
            x = a
            P_inf = Pi
            P_star = Ps
        else
            x = a
            P_inf = Pi
            P_star = Ps
            if t < T_obs
                x_pred_corr = Tm * a .+ x_eta_shift
                if b_vec !== nothing
                    x_pred_corr .+= b_vec
                end
                Pi_pred_corr = Tm * Pi * Tm'
                Ps_pred_corr = Tm * Ps * Tm' .+ RQR_rem .+ Tm * C_cov' .+ C_cov * Tm'
                _symmetrize!(Pi_pred_corr)
                _symmetrize!(Ps_pred_corr)
            end
        end
    end

    if G === nothing
        return ll, x, P_star, t_next
    else
        return ll, x_pred_corr, Ps_pred_corr, t_next
    end
end

"""
    KalmanFilterStore{T}(n_state, T_obs; innovations=false)

Time-last (`[:,:,t]`) storage sink for the forward filter's predicted/filtered
moments — `a_pred`/`P_pred` (`a_{t|t-1}`, `P_{t|t-1}`) and `a_filt`/`P_filt`
(`a_{t|t}`, `P_{t|t}`) — consumed by `_rts_smoother`. When `innovations=true` it
also keeps per-step innovation `v`, innovation covariance `F`, and gain `K`
(ragged over the missing-data mask). Pass `store=nothing` to `_kalman_filter!`
for a log-likelihood-only run with zero storage allocation.
"""
mutable struct KalmanFilterStore{T<:AbstractFloat}
    a_pred::Matrix{T}
    P_pred::Array{T,3}
    a_filt::Matrix{T}
    P_filt::Array{T,3}
    v::Union{Nothing,Vector{Vector{T}}}
    F::Union{Nothing,Vector{Matrix{T}}}
    K::Union{Nothing,Vector{Matrix{T}}}
end
function KalmanFilterStore{T}(n_state::Integer, T_obs::Integer;
                             innovations::Bool=false) where {T<:AbstractFloat}
    KalmanFilterStore{T}(
        zeros(T, n_state, T_obs), zeros(T, n_state, n_state, T_obs),
        zeros(T, n_state, T_obs), zeros(T, n_state, n_state, T_obs),
        innovations ? Vector{Vector{T}}(undef, T_obs) : nothing,
        innovations ? Vector{Matrix{T}}(undef, T_obs) : nothing,
        innovations ? Vector{Matrix{T}}(undef, T_obs) : nothing,
    )
end

# =============================================================================
# Steady-State Kalman Filter
# =============================================================================

"""
    SteadyStateKalman{T<:AbstractFloat}

Steady-state Kalman filter solution obtained by solving the discrete-time algebraic
Riccati equation (DARE) for the one-step-ahead predicted state covariance.

# Fields
- `P_pred::Matrix{T}` — steady-state predicted state covariance `P_{∞|∞-1}` (`n_state × n_state`)
- `P_filt::Matrix{T}` — steady-state filtered state covariance `P_{∞|∞}` (`n_state × n_state`)
- `K_gain::Matrix{T}` — steady-state filtered Kalman gain `P_pred Z' F_innov^{-1}` (`n_state × n_obs`)
- `F_innov::Matrix{T}` — steady-state innovation covariance `Z P_pred Z' + H` (`n_obs × n_obs`)
- `closed_loop_eigs::Vector{Complex{T}}` — closed-loop transition eigenvalues `eigvals(Tt - K_dare * Z)`
"""
struct SteadyStateKalman{T<:AbstractFloat}
    P_pred::Matrix{T}
    P_filt::Matrix{T}
    K_gain::Matrix{T}
    F_innov::Matrix{T}
    closed_loop_eigs::Vector{Complex{T}}
end

function Base.show(io::IO, ssk::SteadyStateKalman{T}) where {T}
    n_state, n_obs = size(ssk.K_gain)
    rho = isempty(ssk.closed_loop_eigs) ? zero(T) : maximum(abs, ssk.closed_loop_eigs)
    print(io, "SteadyStateKalman{$T}(n_state=$(n_state), n_obs=$(n_obs), max|eig|=$(_fmt(rho; digits=4)))")
end

"""
    steady_state_kalman(Z, H, Tt, RQR; G=nothing) -> SteadyStateKalman

Compute the steady-state Kalman filter for the time-invariant linear-Gaussian system
(Durbin & Koopman 2012, §4.11; Anderson & Moore 1979, §5.5):

    α_{t+1} = b + Tt α_t + η_t,   y_t = d + Z α_t + ν_t,   Cov(η_t, ν_t) = G

Maps directly to `_solve_dare` with `(A=Tt, Q=RQR, C=Z, R=H, S=G)`, returning
the steady-state predicted covariance `P_pred`, filtered covariance `P_filt`, filtered
Kalman gain `K_gain = P_pred * Z' * F_innov^{-1}` (matching `store.K[end]` in
`_kalman_filter!`), innovation covariance `F_innov = Z * P_pred * Z' + H`, and closed-loop
eigenvalues of `Tt - K_dare * Z` where `K_dare = (Tt * P_pred * Z' + G) * F_innov^{-1}`.
"""
function steady_state_kalman(Z::AbstractMatrix, H::AbstractMatrix,
                             Tt::AbstractMatrix, RQR::AbstractMatrix;
                             G::Union{Nothing,AbstractMatrix}=nothing)
    n_obs, n_state = size(Z)
    size(H) == (n_obs, n_obs) || throw(ArgumentError("H must be $n_obs×$n_obs, got $(size(H))"))
    size(Tt) == (n_state, n_state) || throw(ArgumentError("Tt must be $n_state×$n_state, got $(size(Tt))"))
    size(RQR) == (n_state, n_state) || throw(ArgumentError("RQR must be $n_state×$n_state, got $(size(RQR))"))
    if G !== nothing
        size(G) == (n_state, n_obs) || throw(ArgumentError("G must be $n_state×$n_obs, got $(size(G))"))
    end

    T = G === nothing ?
        float(promote_type(eltype(Z), eltype(H), eltype(Tt), eltype(RQR))) :
        float(promote_type(eltype(Z), eltype(H), eltype(Tt), eltype(RQR), eltype(G)))

    Zm = Matrix{T}(Z)
    Hraw = Matrix{T}(H)
    Hm = Matrix{T}((Hraw + Hraw') / 2)
    Tm = Matrix{T}(Tt)
    RQRraw = Matrix{T}(RQR)
    RQRm = Matrix{T}((RQRraw + RQRraw') / 2)
    Gm = G === nothing ? nothing : Matrix{T}(G)

    P_pred, K_dare, F_innov, _ = _solve_dare(Tm, RQRm, Zm, Hm; S=Gm)

    K_gain = if n_obs == 0
        zeros(T, n_state, 0)
    else
        try
            cf = cholesky(Hermitian(F_innov))
            Matrix{T}((cf.L' \ (cf.L \ (Zm * P_pred')))')
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            luF = lu(F_innov; check=false)
            if issuccess(luF)
                Matrix{T}((luF \ (Zm * P_pred'))')
            else
                Matrix{T}(P_pred * Zm' * Matrix{T}(robust_inv(Hermitian(F_innov); silent=true)))
            end
        end
    end

    IKZ = Matrix{T}(I, n_state, n_state) - K_gain * Zm
    P_filt_raw = IKZ * P_pred * IKZ' + K_gain * Hm * K_gain'
    P_filt = Matrix{T}((P_filt_raw + P_filt_raw') / 2)
    closed_loop_eigs = Vector{Complex{T}}(eigvals(Tm - K_dare * Zm))

    return SteadyStateKalman{T}(P_pred, P_filt, K_gain, F_innov, closed_loop_eigs)
end

"""
    _kalman_filter!(store, y, Z, Tt, RQR, Hobs; d=nothing, b=nothing, a0, P0,
                    scalar=(size(y,1)==1), predict_first=true, G=nothing) -> loglik::T

Forward prediction-error-decomposition filter for
`x_{t+1} = b + Tt x_t + η_t` (`Cov η = RQR`), `y_t = d + Z x_t + ν_t` (`Cov ν = Hobs`),
with optional cross-covariance `G = Cov(η_t, ν_t)` (Durbin & Koopman 2012, §4.11;
Anderson & Moore 1979, §5.5), and `NaN` entries of `y` treated as missing (row-dropped per
step). `y` is `n_obs × T_obs` (columns = periods). Returns `Σ_t log p(y_t | y_{1:t-1})`
and, when `store !== nothing`, fills the `KalmanFilterStore`. `scalar` forces the rank-1
observation specialization (auto for `n_obs == 1`). When `G === nothing`, executes the
uncorrelated fast path bit-for-bit.
"""
function _kalman_filter!(store, y::AbstractMatrix{<:Real}, Z::AbstractMatrix{<:Real},
                         Tt::AbstractMatrix{<:Real}, RQR::AbstractMatrix{<:Real},
                         Hobs::AbstractMatrix{<:Real};
                         d=nothing, b=nothing, a0::AbstractVector{<:Real}, P0::AbstractMatrix{<:Real},
                         scalar::Bool=(size(y, 1) == 1),
                         predict_first::Bool=true,
                         G::Union{Nothing,AbstractMatrix}=nothing,
                         P_inf::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                         init_mode::Union{Nothing,Symbol}=nothing,
                         kappa::Real=1e6,
                         diffuse_kappa::Union{Nothing,Real}=nothing)
    T = float(promote_type(eltype(y), eltype(Z), eltype(Tt), eltype(RQR), eltype(Hobs),
                           eltype(a0), eltype(P0),
                           d === nothing ? Bool : eltype(d),
                           b === nothing ? Bool : eltype(b),
                           G === nothing ? Bool : eltype(G),
                           P_inf === nothing ? Bool : eltype(P_inf)))
    if P_inf !== nothing || init_mode === :diffuse || diffuse_kappa !== nothing
        n_obs, T_obs = size(y)
        n_obs == 0 && return zero(T)
        n_state = length(a0)
        Zm = Matrix{T}(Z)
        Tm = Matrix{T}(Tt)
        RQRm = Matrix{T}(RQR)
        Hm = Matrix{T}(Hobs)
        d_vec = d === nothing ? nothing : Vector{T}(d)
        b_vec = b === nothing ? nothing : Vector{T}(b)
        Gm = G === nothing ? nothing : Matrix{T}(G)
        local P_star0::Matrix{T}, P_inf0::Matrix{T}
        if P_inf !== nothing
            P_star0 = Matrix{T}(P0)
            P_inf0 = Matrix{T}(P_inf)
        else
            _, P_inf0, P_star0 = _diffuse_partition(Tm, RQRm; tol=1e-6)
        end
        k_eff = diffuse_kappa === nothing ? kappa : diffuse_kappa
        ll_d, x_after, P_after, t_next = _kalman_exact_diffuse_prefix!(
            store, y, Zm, Tm, RQRm, Hm, d_vec, b_vec,
            Vector{T}(a0), P_star0, P_inf0;
            predict_first=predict_first, G=Gm, kappa=k_eff)
        t_next > T_obs && return ll_d
        rem_len = T_obs - t_next + 1
        V = _kalman_valtype(T)
        keep_innov = store !== nothing && store.v !== nothing
        sub_store = store === nothing ? nothing : KalmanFilterStore{V}(n_state, rem_len; innovations=keep_innov)
        predict_rem = (G === nothing) ? (t_next > 1 || predict_first) : false
        ll_rem = _kalman_filter_impl!(sub_store, @view(y[:, t_next:T_obs]), Z, Tt, RQR, Hobs,
                                      d, b, x_after, P_after, scalar, predict_rem, G, T)
        if store !== nothing
            @inbounds for j in 1:rem_len
                tt = t_next + j - 1
                store.a_pred[:, tt] = sub_store.a_pred[:, j]
                store.P_pred[:, :, tt] = sub_store.P_pred[:, :, j]
                store.a_filt[:, tt] = sub_store.a_filt[:, j]
                store.P_filt[:, :, tt] = sub_store.P_filt[:, :, j]
                if keep_innov
                    store.v[tt] = sub_store.v[j]
                    store.F[tt] = sub_store.F[j]
                    store.K[tt] = sub_store.K[j]
                end
            end
        end
        return ll_d + ll_rem
    end
    return _kalman_filter_impl!(store, y, Z, Tt, RQR, Hobs, d, b, a0, P0,
                                scalar, predict_first, G, T)
end

function _kalman_filter_impl!(store, y::AbstractMatrix, Z::AbstractMatrix,
                              Tt::AbstractMatrix, RQR::AbstractMatrix, Hobs::AbstractMatrix,
                              d, b, a0::AbstractVector, P0::AbstractMatrix,
                              scalar::Bool, predict_first::Bool,
                              G::Union{Nothing,AbstractMatrix}, ::Type{T}) where {T<:Real}
    n_obs, T_obs = size(y)
    n_obs == 0 && return zero(T)
    n_state = length(a0)
    Zm = Matrix{T}(Z)
    Tm = Matrix{T}(Tt)
    RQRm = Matrix{T}(RQR)
    x = Vector{T}(a0)
    P = Matrix{T}(P0)
    x_pred = Vector{T}(undef, n_state)
    P_pred = Matrix{T}(undef, n_state, n_state)
    P_tmp = Matrix{T}(undef, n_state, n_state)
    d_vec = d === nothing ? nothing : Vector{T}(d)
    b_vec = b === nothing ? nothing : Vector{T}(b)
    ll = zero(T)
    log2pi = T(log(2 * pi))
    keep_innov = store !== nothing && store.v !== nothing
    allow_freeze = T <: AbstractFloat
    has_any_nan = any(isnan, y)
    eps_T = _kalman_eps(T)

    if G === nothing
        P_prev_pred = allow_freeze ? Matrix{T}(undef, n_state, n_state) : Matrix{T}(undef, 0, 0)
        frozen = false
        freeze_streak = 0
        has_prev_pred = false

        if scalar
            Zv = Vector{T}(vec(Zm))
            h11 = T(Hobs[1, 1])
            d1 = d_vec === nothing ? zero(T) : @inbounds d_vec[1]
            PZv = Vector{T}(undef, n_state)
            Kv = Vector{T}(undef, n_state)
            w_vec = Vector{T}(undef, n_state)
            f = zero(T)
            inv_f = zero(T)
            log_f = zero(T)

            for t in 1:T_obs
                if t == 1 && !predict_first
                    copyto!(x_pred, x)
                    copyto!(P_pred, P)
                    _symmetrize!(P_pred)
                else
                    mul!(x_pred, Tm, x)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred[i] += b_vec[i]
                        end
                    end
                    if !frozen
                        mul!(P_tmp, Tm, P)
                        mul!(P_pred, P_tmp, Tm')
                        @inbounds for i in eachindex(P_pred, RQRm)
                            P_pred[i] += RQRm[i]
                        end
                        _symmetrize!(P_pred)
                    end
                end

                yi = @inbounds T(y[1, t])
                if has_any_nan && isnan(yi)
                    frozen = false
                    freeze_streak = 0
                    has_prev_pred = false
                    copyto!(x, x_pred)
                    copyto!(P, P_pred)
                else
                    if !frozen
                        mul!(PZv, P_pred, Zv)
                        f = dot(Zv, PZv) + h11
                        if f <= zero(T)
                            f = max(f, T(eps_T))
                        end
                        inv_f = one(T) / f
                        log_f = log(f)
                        @inbounds for i in 1:n_state
                            Kv[i] = PZv[i] * inv_f
                        end
                        # O(n_state^2) exact Joseph update: A = P_pred - Kv * PZv',
                        # P = sym(A - (A * Zv) * Kv' + h11 * Kv * Kv')
                        copyto!(P, P_pred)
                        @inbounds for j in 1:n_state, i in 1:n_state
                            P[i, j] -= Kv[i] * PZv[j]
                        end
                        mul!(w_vec, P, Zv)
                        @inbounds for j in 1:n_state
                            kj = Kv[j]
                            wj = w_vec[j]
                            for i in 1:j
                                val = P[i, j] - T(0.5) * (w_vec[i] * kj + Kv[i] * wj) + h11 * Kv[i] * kj
                                P[i, j] = val
                                P[j, i] = val
                            end
                        end
                        if allow_freeze && (predict_first || t > 1)
                            if has_prev_pred && _riccati_converged(P_pred, P_prev_pred, eps_T)
                                freeze_streak += 1
                                freeze_streak >= 2 && (frozen = true)
                            else
                                freeze_streak = 0
                            end
                            copyto!(P_prev_pred, P_pred)
                            has_prev_pred = true
                        end
                    end

                    vi = yi - d1 - dot(Zv, x_pred)
                    @inbounds for i in 1:n_state
                        x[i] = x_pred[i] + Kv[i] * vi
                    end
                    ll += -T(0.5) * (log2pi + log_f + (vi * vi) * inv_f)
                    if keep_innov
                        store.v[t] = T[vi]
                        store.F[t] = fill(T(f), 1, 1)
                        store.K[t] = reshape(copy(Kv), :, 1)
                    end
                end
                if store !== nothing
                    @inbounds store.a_pred[:, t] = x_pred
                    @inbounds store.P_pred[:, :, t] = P_pred
                    @inbounds store.a_filt[:, t] = x
                    @inbounds store.P_filt[:, :, t] = P
                end
            end
            return ll
        end

        # Diagonal-H sequential Koopman–Durbin (2000) fast path: O(N r^2) vs O(N^3),
        # handles arbitrary NaN patterns with zero submatrix allocations, and freezes to O(N r)
        # once steady-state Riccati converges on complete data.
        if !keep_innov && n_obs > n_state && _is_diag_matrix(Hobs) && _all_diag_pos(Hobs)
            h_diag = Vector{T}(undef, n_obs)
            @inbounds for i in 1:n_obs
                h_diag[i] = T(Hobs[i, i])
            end
            Zt_mat = Matrix{T}(Zm')                          # n_state × n_obs (column-contiguous rows of Z)
            u_vec = Vector{T}(undef, n_state)
            k_vec = Vector{T}(undef, n_state)
            w_vec = Vector{T}(undef, n_state)
            inv_f_freeze = allow_freeze ? Vector{T}(undef, n_obs) : Vector{T}(undef, 0)
            K_freeze = allow_freeze ? Matrix{T}(undef, n_state, n_obs) : Matrix{T}(undef, 0, 0)
            logdet_freeze = zero(T)

            for t in 1:T_obs
                yt = view(y, :, t)
                col_has_nan = has_any_nan && any(isnan, yt)
                if col_has_nan && frozen
                    frozen = false
                    freeze_streak = 0
                    has_prev_pred = false
                end

                if t == 1 && !predict_first
                    copyto!(x_pred, x)
                    copyto!(P_pred, P)
                    _symmetrize!(P_pred)
                else
                    mul!(x_pred, Tm, x)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred[i] += b_vec[i]
                        end
                    end
                    if !frozen
                        mul!(P_tmp, Tm, P)
                        mul!(P_pred, P_tmp, Tm')
                        @inbounds for i in eachindex(P_pred, RQRm)
                            P_pred[i] += RQRm[i]
                        end
                        _symmetrize!(P_pred)
                    end
                end

                if frozen
                    copyto!(x, x_pred)
                    quad_t = zero(T)
                    @inbounds for i in 1:n_obs
                        zi = @view Zt_mat[:, i]
                        di = d_vec === nothing ? zero(T) : d_vec[i]
                        vi = T(yt[i]) - di - dot(zi, x)
                        quad_t += (vi * vi) * inv_f_freeze[i]
                        for s in 1:n_state
                            x[s] += K_freeze[s, i] * vi
                        end
                    end
                    ll += -T(0.5) * (n_obs * log2pi + logdet_freeze + quad_t)
                else
                    copyto!(x, x_pred)
                    copyto!(P, P_pred)
                    obs_count = 0
                    logdet_t = zero(T)
                    quad_t = zero(T)
                    @inbounds for i in 1:n_obs
                        yi = T(yt[i])
                        col_has_nan && isnan(yi) && continue
                        obs_count += 1
                        zi = @view Zt_mat[:, i]
                        mul!(u_vec, P, zi)
                        hi = h_diag[i]
                        fi = dot(zi, u_vec) + hi
                        if fi <= zero(T)
                            fi = max(fi, max(hi, T(eps_T)))
                        end
                        inv_fi = one(T) / fi
                        for s in 1:n_state
                            k_vec[s] = u_vec[s] * inv_fi
                        end
                        di = d_vec === nothing ? zero(T) : d_vec[i]
                        vi = yi - di - dot(zi, x)
                        for s in 1:n_state
                            x[s] += k_vec[s] * vi
                        end
                        logdet_t += log(fi)
                        quad_t += (vi * vi) * inv_fi
                        # O(n_state^2) exact Joseph rank-1 update
                        for b_idx in 1:n_state, a_idx in 1:n_state
                            P[a_idx, b_idx] -= k_vec[a_idx] * u_vec[b_idx]
                        end
                        mul!(w_vec, P, zi)
                        for b_idx in 1:n_state
                            kb = k_vec[b_idx]
                            wb = w_vec[b_idx]
                            for a_idx in 1:b_idx
                                val = P[a_idx, b_idx] - T(0.5) * (w_vec[a_idx] * kb + k_vec[a_idx] * wb) + hi * k_vec[a_idx] * kb
                                P[a_idx, b_idx] = val
                                P[b_idx, a_idx] = val
                            end
                        end
                        if allow_freeze && !col_has_nan
                            inv_f_freeze[i] = inv_fi
                            for s in 1:n_state
                                K_freeze[s, i] = k_vec[s]
                            end
                        end
                    end
                    if obs_count > 0
                        ll += -T(0.5) * (obs_count * log2pi + logdet_t + quad_t)
                    end
                    if allow_freeze && !col_has_nan && (predict_first || t > 1)
                        if has_prev_pred && _riccati_converged(P_pred, P_prev_pred, eps_T)
                            freeze_streak += 1
                            if freeze_streak >= 2
                                frozen = true
                                logdet_freeze = logdet_t
                            end
                        else
                            freeze_streak = 0
                        end
                        copyto!(P_prev_pred, P_pred)
                        has_prev_pred = true
                    elseif col_has_nan
                        freeze_streak = 0
                        has_prev_pred = false
                    end
                end
                if store !== nothing
                    @inbounds store.a_pred[:, t] = x_pred
                    @inbounds store.P_pred[:, :, t] = P_pred
                    @inbounds store.a_filt[:, t] = x
                    @inbounds store.P_filt[:, :, t] = P
                end
            end
            return ll
        end

        # General multivariate path (pre-allocated workspace + fast no-NaN branch + Riccati freeze)
        Hm = Matrix{T}(Hobs)
        v_full = Vector{T}(undef, n_obs)
        w_full = Vector{T}(undef, n_obs)
        ZP_full = Matrix{T}(undef, n_obs, n_state)
        S_full = Matrix{T}(undef, n_obs, n_obs)
        Kt_full = Matrix{T}(undef, n_state, n_obs)
        IKH = Matrix{T}(undef, n_state, n_state)
        KH_buf = Matrix{T}(undef, n_state, n_obs)
        L_frozen = nothing
        logdetS_frozen = zero(T)

        for t in 1:T_obs
            yt = view(y, :, t)
            col_has_nan = has_any_nan && any(isnan, yt)
            if col_has_nan && frozen
                frozen = false
                freeze_streak = 0
                has_prev_pred = false
            end

            if t == 1 && !predict_first
                copyto!(x_pred, x)
                copyto!(P_pred, P)
                _symmetrize!(P_pred)
            else
                mul!(x_pred, Tm, x)
                if b_vec !== nothing
                    @inbounds for i in 1:n_state
                        x_pred[i] += b_vec[i]
                    end
                end
                if !frozen
                    mul!(P_tmp, Tm, P)
                    mul!(P_pred, P_tmp, Tm')
                    @inbounds for i in eachindex(P_pred, RQRm)
                        P_pred[i] += RQRm[i]
                    end
                    _symmetrize!(P_pred)
                end
            end

            if !col_has_nan
                mul!(v_full, Zm, x_pred)
                @inbounds for i in 1:n_obs
                    di = d_vec === nothing ? zero(T) : d_vec[i]
                    v_full[i] = T(yt[i]) - di - v_full[i]
                end
                if !frozen
                    mul!(ZP_full, Zm, P_pred)
                    mul!(S_full, ZP_full, Zm')
                    @inbounds for i in eachindex(S_full, Hm)
                        S_full[i] += Hm[i]
                    end
                    _symmetrize!(S_full)
                    L = safe_cholesky(S_full)
                    logdetS = T(2) * sum(log, diag(L))
                    # Solve S_full * Kt_full' = ZP_full in-place via triangular solves
                    ldiv!(L, ZP_full)
                    ldiv!(L', ZP_full)
                    @inbounds for j in 1:n_obs, i in 1:n_state
                        Kt_full[i, j] = ZP_full[j, i]
                    end
                    copyto!(x, x_pred)
                    mul!(x, Kt_full, v_full, one(T), one(T))
                    # Joseph covariance update in-place
                    mul!(IKH, Kt_full, Zm, -one(T), zero(T))
                    @inbounds for i in 1:n_state
                        IKH[i, i] += one(T)
                    end
                    mul!(P_tmp, IKH, P_pred)
                    mul!(P, P_tmp, IKH')
                    mul!(KH_buf, Kt_full, Hm)
                    mul!(P, KH_buf, Kt_full', one(T), one(T))
                    _symmetrize!(P)
                    copyto!(w_full, v_full)
                    ldiv!(L, w_full)
                    ll += -T(0.5) * (n_obs * log2pi + logdetS + dot(w_full, w_full))
                    if keep_innov
                        store.v[t] = copy(v_full)
                        store.F[t] = copy(S_full)
                        store.K[t] = copy(Kt_full)
                    end
                    if allow_freeze && (predict_first || t > 1)
                        if has_prev_pred && _riccati_converged(P_pred, P_prev_pred, eps_T)
                            freeze_streak += 1
                            if freeze_streak >= 2
                                frozen = true
                                L_frozen = L
                                logdetS_frozen = logdetS
                            end
                        else
                            freeze_streak = 0
                        end
                        copyto!(P_prev_pred, P_pred)
                        has_prev_pred = true
                    end
                else
                    copyto!(x, x_pred)
                    mul!(x, Kt_full, v_full, one(T), one(T))
                    copyto!(w_full, v_full)
                    ldiv!(L_frozen, w_full)
                    ll += -T(0.5) * (n_obs * log2pi + logdetS_frozen + dot(w_full, w_full))
                    if keep_innov
                        store.v[t] = copy(v_full)
                        store.F[t] = copy(S_full)
                        store.K[t] = copy(Kt_full)
                    end
                end
            else
                mask = .!isnan.(yt)
                m = count(mask)
                if m == 0
                    copyto!(x, x_pred)
                    copyto!(P, P_pred)
                else
                    Zt = Zm[mask, :]
                    Ht = Hm[mask, mask]
                    yobs = Vector{T}(yt[mask])
                    dt = d_vec === nothing ? zeros(T, m) : d_vec[mask]
                    v = yobs - dt - Zt * x_pred
                    S = Zt * P_pred * Zt' + Ht
                    _symmetrize!(S)
                    L = safe_cholesky(S)
                    logdetS = T(2) * sum(log, diag(L))
                    ZPt = Zt * P_pred'
                    ldiv!(L, ZPt)
                    ldiv!(L', ZPt)
                    Kt = Matrix{T}(ZPt')
                    copyto!(x, x_pred)
                    mul!(x, Kt, v, one(T), one(T))
                    mul!(IKH, Kt, Zt, -one(T), zero(T))
                    @inbounds for i in 1:n_state
                        IKH[i, i] += one(T)
                    end
                    mul!(P_tmp, IKH, P_pred)
                    mul!(P, P_tmp, IKH')
                    mul!(P, Kt * Ht, Kt', one(T), one(T))
                    _symmetrize!(P)
                    w = L \ v
                    ll += -T(0.5) * (m * log2pi + logdetS + dot(w, w))
                    if keep_innov
                        store.v[t] = v
                        store.F[t] = S
                        store.K[t] = Kt
                    end
                end
                freeze_streak = 0
                has_prev_pred = false
            end

            if store !== nothing
                @inbounds store.a_pred[:, t] = x_pred
                @inbounds store.P_pred[:, :, t] = P_pred
                @inbounds store.a_filt[:, t] = x
                @inbounds store.P_filt[:, :, t] = P
            end
        end
        return ll
    end

    # Correlated state-measurement noise path (G = Cov(η_t, ν_t), DK §4.11 / AM §5.5)
    Gm = Matrix{T}(G)
    size(Gm) == (n_state, n_obs) ||
        throw(ArgumentError("G must be n_state×n_obs = $((n_state, n_obs)), got $(size(Gm))"))
    Hm = Matrix{T}(Hobs)

    if predict_first
        mul!(x_pred, Tm, x)
        if b_vec !== nothing
            @inbounds for i in 1:n_state
                x_pred[i] += b_vec[i]
            end
        end
        mul!(P_tmp, Tm, P)
        mul!(P_pred, P_tmp, Tm')
        @inbounds for i in eachindex(P_pred, RQRm)
            P_pred[i] += RQRm[i]
        end
        _symmetrize!(P_pred)
    else
        copyto!(x_pred, x)
        copyto!(P_pred, P)
        _symmetrize!(P_pred)
    end

    x_filt = Vector{T}(undef, n_state)
    P_filt = Matrix{T}(undef, n_state, n_state)
    x_pred_next = Vector{T}(undef, n_state)
    P_pred_next = Matrix{T}(undef, n_state, n_state)
    IKH = Matrix{T}(undef, n_state, n_state)
    IKZp = Matrix{T}(undef, n_state, n_state)
    P_prev_pred = allow_freeze ? Matrix{T}(undef, n_state, n_state) : Matrix{T}(undef, 0, 0)
    frozen = false
    freeze_streak = 0
    has_prev_pred = false

    if scalar
        Zv = Vector{T}(vec(Zm))
        Gv = Vector{T}(vec(Gm))
        d1 = d_vec === nothing ? zero(T) : @inbounds d_vec[1]
        h11 = @inbounds Hm[1, 1]
        PZv = Vector{T}(undef, n_state)
        Kv = Vector{T}(undef, n_state)
        Kpv = Vector{T}(undef, n_state)
        w_vec = Vector{T}(undef, n_state)
        f = zero(T)
        inv_f = zero(T)
        log_f = zero(T)

        for t in 1:T_obs
            yi = @inbounds T(y[1, t])
            if has_any_nan && isnan(yi)
                frozen = false
                freeze_streak = 0
                has_prev_pred = false
                copyto!(x_filt, x_pred)
                copyto!(P_filt, P_pred)
                if t < T_obs
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i]
                        end
                    end
                    mul!(P_tmp, Tm, P_pred)
                    mul!(P_pred_next, P_tmp, Tm')
                    @inbounds for i in eachindex(P_pred_next, RQRm)
                        P_pred_next[i] += RQRm[i]
                    end
                    _symmetrize!(P_pred_next)
                end
            else
                if !frozen
                    mul!(PZv, P_pred, Zv)
                    f = dot(Zv, PZv) + h11
                    if f <= zero(T)
                        f = max(f, T(eps_T))
                    end
                    inv_f = one(T) / f
                    log_f = log(f)
                    @inbounds for i in 1:n_state
                        Kv[i] = PZv[i] * inv_f
                    end
                    copyto!(P_filt, P_pred)
                    @inbounds for j in 1:n_state, i in 1:n_state
                        P_filt[i, j] -= Kv[i] * PZv[j]
                    end
                    mul!(w_vec, P_filt, Zv)
                    @inbounds for j in 1:n_state
                        kj = Kv[j]
                        wj = w_vec[j]
                        for i in 1:j
                            val = P_filt[i, j] - T(0.5) * (w_vec[i] * kj + Kv[i] * wj) + h11 * Kv[i] * kj
                            P_filt[i, j] = val
                            P_filt[j, i] = val
                        end
                    end
                    mul!(Kpv, Tm, PZv)
                    @inbounds for i in 1:n_state
                        Kpv[i] = (Kpv[i] + Gv[i]) * inv_f
                    end
                    if t < T_obs
                        @inbounds for j in 1:n_state, i in 1:n_state
                            IKZp[i, j] = Tm[i, j] - Kpv[i] * Zv[j]
                        end
                        mul!(P_tmp, IKZp, P_pred)
                        mul!(P_pred_next, P_tmp, IKZp')
                        @inbounds for j in 1:n_state, i in 1:n_state
                            P_pred_next[i, j] += RQRm[i, j] + h11 * Kpv[i] * Kpv[j] - Gv[i] * Kpv[j] - Kpv[i] * Gv[j]
                        end
                        _symmetrize!(P_pred_next)
                        if allow_freeze
                            if has_prev_pred && _riccati_converged(P_pred_next, P_pred, eps_T)
                                freeze_streak += 1
                                freeze_streak >= 2 && (frozen = true)
                            else
                                freeze_streak = 0
                            end
                            copyto!(P_prev_pred, P_pred)
                            has_prev_pred = true
                        end
                    end
                else
                    copyto!(P_pred_next, P_pred)
                end

                vi = yi - d1 - dot(Zv, x_pred)
                @inbounds for i in 1:n_state
                    x_filt[i] = x_pred[i] + Kv[i] * vi
                end
                ll += -T(0.5) * (log2pi + log_f + (vi * vi) * inv_f)
                if keep_innov
                    store.v[t] = T[vi]
                    store.F[t] = fill(T(f), 1, 1)
                    store.K[t] = reshape(copy(Kv), :, 1)
                end
                if t < T_obs
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i] + Kpv[i] * vi
                        end
                    else
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += Kpv[i] * vi
                        end
                    end
                end
            end

            if store !== nothing
                @inbounds store.a_pred[:, t] = x_pred
                @inbounds store.P_pred[:, :, t] = P_pred
                @inbounds store.a_filt[:, t] = x_filt
                @inbounds store.P_filt[:, :, t] = P_filt
            end
            if t < T_obs
                copyto!(x_pred, x_pred_next)
                !frozen && copyto!(P_pred, P_pred_next)
            end
        end
        return ll
    end

    # Multivariate correlated path
    v_full = Vector{T}(undef, n_obs)
    w_full = Vector{T}(undef, n_obs)
    ZP_full = Matrix{T}(undef, n_obs, n_state)
    S_full = Matrix{T}(undef, n_obs, n_obs)
    Kt_full = Matrix{T}(undef, n_state, n_obs)
    K_pred_full = Matrix{T}(undef, n_state, n_obs)
    TPZt_G = Matrix{T}(undef, n_state, n_obs)
    rhs_pred = Matrix{T}(undef, n_obs, n_state)
    KH_buf = Matrix{T}(undef, n_state, n_obs)
    L_frozen = nothing
    logdetS_frozen = zero(T)

    for t in 1:T_obs
        yt = view(y, :, t)
        col_has_nan = has_any_nan && any(isnan, yt)
        if col_has_nan && frozen
            frozen = false
            freeze_streak = 0
            has_prev_pred = false
        end

        if !col_has_nan
            mul!(v_full, Zm, x_pred)
            @inbounds for i in 1:n_obs
                di = d_vec === nothing ? zero(T) : d_vec[i]
                v_full[i] = T(yt[i]) - di - v_full[i]
            end
            if !frozen
                mul!(ZP_full, Zm, P_pred)
                mul!(S_full, ZP_full, Zm')
                @inbounds for i in eachindex(S_full, Hm)
                    S_full[i] += Hm[i]
                end
                _symmetrize!(S_full)
                L = safe_cholesky(S_full)
                logdetS = T(2) * sum(log, diag(L))
                # TPZt_G = Tm * ZP_full' + Gm before overwriting ZP_full
                mul!(TPZt_G, Tm, ZP_full')
                @inbounds for i in eachindex(TPZt_G, Gm)
                    TPZt_G[i] += Gm[i]
                end
                ldiv!(L, ZP_full)
                ldiv!(L', ZP_full)
                @inbounds for j in 1:n_obs, i in 1:n_state
                    Kt_full[i, j] = ZP_full[j, i]
                end
                copyto!(x_filt, x_pred)
                mul!(x_filt, Kt_full, v_full, one(T), one(T))
                mul!(IKH, Kt_full, Zm, -one(T), zero(T))
                @inbounds for i in 1:n_state
                    IKH[i, i] += one(T)
                end
                mul!(P_tmp, IKH, P_pred)
                mul!(P_filt, P_tmp, IKH')
                mul!(KH_buf, Kt_full, Hm)
                mul!(P_filt, KH_buf, Kt_full', one(T), one(T))
                _symmetrize!(P_filt)
                copyto!(w_full, v_full)
                ldiv!(L, w_full)
                ll += -T(0.5) * (n_obs * log2pi + logdetS + dot(w_full, w_full))
                if keep_innov
                    store.v[t] = copy(v_full)
                    store.F[t] = copy(S_full)
                    store.K[t] = copy(Kt_full)
                end
                if t < T_obs
                    @inbounds for j in 1:n_state, i in 1:n_obs
                        rhs_pred[i, j] = TPZt_G[j, i]
                    end
                    ldiv!(L, rhs_pred)
                    ldiv!(L', rhs_pred)
                    @inbounds for j in 1:n_obs, i in 1:n_state
                        K_pred_full[i, j] = rhs_pred[j, i]
                    end
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i]
                        end
                    end
                    mul!(x_pred_next, K_pred_full, v_full, one(T), one(T))
                    copyto!(IKZp, Tm)
                    mul!(IKZp, K_pred_full, Zm, -one(T), one(T))
                    mul!(P_tmp, IKZp, P_pred)
                    mul!(P_pred_next, P_tmp, IKZp')
                    mul!(KH_buf, K_pred_full, Hm)
                    mul!(P_pred_next, KH_buf, K_pred_full', one(T), one(T))
                    mul!(P_pred_next, Gm, K_pred_full', -one(T), one(T))
                    mul!(P_pred_next, K_pred_full, Gm', -one(T), one(T))
                    @inbounds for i in eachindex(P_pred_next, RQRm)
                        P_pred_next[i] += RQRm[i]
                    end
                    _symmetrize!(P_pred_next)
                    if allow_freeze
                        if has_prev_pred && _riccati_converged(P_pred_next, P_pred, eps_T)
                            freeze_streak += 1
                            if freeze_streak >= 2
                                frozen = true
                                L_frozen = L
                                logdetS_frozen = logdetS
                            end
                        else
                            freeze_streak = 0
                        end
                        copyto!(P_prev_pred, P_pred)
                        has_prev_pred = true
                    end
                end
            else
                copyto!(x_filt, x_pred)
                mul!(x_filt, Kt_full, v_full, one(T), one(T))
                copyto!(w_full, v_full)
                ldiv!(L_frozen, w_full)
                ll += -T(0.5) * (n_obs * log2pi + logdetS_frozen + dot(w_full, w_full))
                if keep_innov
                    store.v[t] = copy(v_full)
                    store.F[t] = copy(S_full)
                    store.K[t] = copy(Kt_full)
                end
                if t < T_obs
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i]
                        end
                    end
                    mul!(x_pred_next, K_pred_full, v_full, one(T), one(T))
                end
            end
        else
            mask = .!isnan.(yt)
            m = count(mask)
            if m == 0
                copyto!(x_filt, x_pred)
                copyto!(P_filt, P_pred)
                if t < T_obs
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i]
                        end
                    end
                    mul!(P_tmp, Tm, P_pred)
                    mul!(P_pred_next, P_tmp, Tm')
                    @inbounds for i in eachindex(P_pred_next, RQRm)
                        P_pred_next[i] += RQRm[i]
                    end
                    _symmetrize!(P_pred_next)
                end
            else
                Zt = Zm[mask, :]
                Ht = Hm[mask, mask]
                Gt = Gm[:, mask]
                yobs = Vector{T}(yt[mask])
                dt = d_vec === nothing ? zeros(T, m) : d_vec[mask]
                v = yobs - dt - Zt * x_pred
                S = Zt * P_pred * Zt' + Ht
                _symmetrize!(S)
                L = safe_cholesky(S)
                logdetS = T(2) * sum(log, diag(L))
                ZPt = Zt * P_pred'
                ldiv!(L, ZPt)
                ldiv!(L', ZPt)
                Kt = Matrix{T}(ZPt')
                copyto!(x_filt, x_pred)
                mul!(x_filt, Kt, v, one(T), one(T))
                mul!(IKH, Kt, Zt, -one(T), zero(T))
                @inbounds for i in 1:n_state
                    IKH[i, i] += one(T)
                end
                mul!(P_tmp, IKH, P_pred)
                mul!(P_filt, P_tmp, IKH')
                mul!(P_filt, Kt * Ht, Kt', one(T), one(T))
                _symmetrize!(P_filt)
                w = L \ v
                ll += -T(0.5) * (m * log2pi + logdetS + dot(w, w))
                if keep_innov
                    store.v[t] = v
                    store.F[t] = S
                    store.K[t] = Kt
                end
                if t < T_obs
                    TPZt_Gm = Tm * P_pred * Zt' + Gt
                    rhs_m = Matrix{T}(TPZt_Gm')
                    ldiv!(L, rhs_m)
                    ldiv!(L', rhs_m)
                    K_pred = Matrix{T}(rhs_m')
                    mul!(x_pred_next, Tm, x_pred)
                    if b_vec !== nothing
                        @inbounds for i in 1:n_state
                            x_pred_next[i] += b_vec[i]
                        end
                    end
                    mul!(x_pred_next, K_pred, v, one(T), one(T))
                    copyto!(IKZp, Tm)
                    mul!(IKZp, K_pred, Zt, -one(T), one(T))
                    mul!(P_tmp, IKZp, P_pred)
                    mul!(P_pred_next, P_tmp, IKZp')
                    mul!(P_pred_next, K_pred * Ht, K_pred', one(T), one(T))
                    mul!(P_pred_next, Gt, K_pred', -one(T), one(T))
                    mul!(P_pred_next, K_pred, Gt', -one(T), one(T))
                    @inbounds for i in eachindex(P_pred_next, RQRm)
                        P_pred_next[i] += RQRm[i]
                    end
                    _symmetrize!(P_pred_next)
                end
            end
            freeze_streak = 0
            has_prev_pred = false
        end

        if store !== nothing
            @inbounds store.a_pred[:, t] = x_pred
            @inbounds store.P_pred[:, :, t] = P_pred
            @inbounds store.a_filt[:, t] = x_filt
            @inbounds store.P_filt[:, :, t] = P_filt
        end
        if t < T_obs
            copyto!(x_pred, x_pred_next)
            !frozen && copyto!(P_pred, P_pred_next)
        end
    end
    return ll
end

function _rts_solve_gain!(Jt::Matrix{T}, rhs::Matrix{T}, Psym::Matrix{T},
                          P_pred::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(P_pred, 1)
    @inbounds for j in 1:n, i in 1:n
        Psym[i, j] = T(0.5) * (P_pred[i, j] + P_pred[j, i])
    end
    cf = cholesky!(Symmetric(Psym); check=false)
    if issuccess(cf)
        dmin = T(Inf)
        dmax = zero(T)
        @inbounds for i in 1:n
            di = abs(cf.factors[i, i])
            di < dmin && (dmin = di)
            di > dmax && (dmax = di)
        end
        if dmin > T(1e-6) * max(dmax, zero(T)) && dmin > zero(T)
            ldiv!(cf, rhs)
            @inbounds for j in 1:n, i in 1:n
                Jt[i, j] = rhs[j, i]
            end
            return Jt
        end
    end
    P_pred_inv = Matrix{T}(robust_inv(Hermitian(P_pred); silent=true))
    mul!(Jt, rhs', P_pred_inv)
    return Jt
end

"""
    _rts_smoother(store, Tt; nlag=0, G=nothing, y=nothing) -> (a_smooth, P_smooth, Plag)

Rauch-Tung-Striebel fixed-interval smoother consuming a `KalmanFilterStore` filled by
`_kalman_filter!` (needs `a_pred`/`P_pred`/`a_filt`/`P_filt`). Time-last `[:,:,t]`
layout. The stored `a_pred` already includes any state intercept `b` (the kernel added
it during prediction), so no intercept is threaded here:

    a_{t|T} = a_{t|t} + J_t (a_{t+1|T} - a_{t+1|t}),   J_t = P_{t|t} Tt' P_{t+1|t}^{-1}
    P_{t|T} = P_{t|t} + J_t (P_{t+1|T} - P_{t+1|t}) J_t'

When `G !== nothing` (correlated noise `Cov(η_t, ν_t) = G`), `store` must be constructed
with `innovations=true` (so `store.K` is populated), and `J_t = (P_{t|t} Tt' - K_t^{filt} G_t') P_{t+1|t}^{-1}`
(pass `y` if partial `NaN` missingness occurs).

`nlag > 0` additionally returns lag-`j` smoothed cross-covariances `Plag[j]` with
`Plag[j][:,:,t] = Cov(x_t, x_{t-j} | Y_T)`, via the backward-Markov recursion
`Plag[1][:,:,t] = P_{t|T} J_{t-1}'`, `Plag[j][:,:,t] = Plag[j-1][:,:,t] J_{t-j}'`
(consumed e.g. by the DFM EM M-step and nowcast news decomposition). `Plag` is empty
when `nlag == 0`.
"""
function _rts_smoother(store::KalmanFilterStore{T}, Tt::AbstractMatrix{T};
                       nlag::Int=0,
                       G::Union{Nothing,AbstractMatrix}=nothing,
                       y::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    n_state, T_obs = size(store.a_filt)
    Tm = Matrix{T}(Tt)
    a_smooth = similar(store.a_filt)
    P_smooth = similar(store.P_filt)
    J = nlag > 0 ? Array{T,3}(undef, n_state, n_state, T_obs) : Array{T,3}(undef, 0, 0, 0)
    @inbounds a_smooth[:, T_obs] = store.a_filt[:, T_obs]
    @inbounds P_smooth[:, :, T_obs] = store.P_filt[:, :, T_obs]

    Psym = Matrix{T}(undef, n_state, n_state)
    rhs = Matrix{T}(undef, n_state, n_state)
    Jt = Matrix{T}(undef, n_state, n_state)
    dP = Matrix{T}(undef, n_state, n_state)
    tmp = Matrix{T}(undef, n_state, n_state)
    Ps = Matrix{T}(undef, n_state, n_state)
    da = Vector{T}(undef, n_state)

    if G === nothing
        for t in (T_obs - 1):-1:1
            Pf = @view store.P_filt[:, :, t]
            Pp = @view store.P_pred[:, :, t + 1]
            mul!(rhs, Tm, Pf)
            _rts_solve_gain!(Jt, rhs, Psym, Pp)
            nlag > 0 && (@inbounds J[:, :, t] = Jt)
            @inbounds for i in 1:n_state
                da[i] = a_smooth[i, t + 1] - store.a_pred[i, t + 1]
            end
            @views mul!(a_smooth[:, t], Jt, da)
            @inbounds for i in 1:n_state
                a_smooth[i, t] += store.a_filt[i, t]
            end
            @inbounds for j in 1:n_state, i in 1:n_state
                dP[i, j] = P_smooth[i, j, t + 1] - Pp[i, j]
            end
            mul!(tmp, Jt, dP)
            mul!(Ps, tmp, Jt')
            @inbounds for j in 1:n_state, i in 1:n_state
                Ps[i, j] += Pf[i, j]
            end
            _symmetrize!(Ps)
            @inbounds P_smooth[:, :, t] = Ps
        end
    else
        store.K === nothing &&
            throw(ArgumentError("_rts_smoother with G !== nothing requires KalmanFilterStore(..., innovations=true)"))
        Gm = Matrix{T}(G)
        size(Gm, 1) == n_state ||
            throw(ArgumentError("G must have n_state=$n_state rows, got $(size(Gm, 1))"))
        n_obs_G = size(Gm, 2)
        for t in (T_obs - 1):-1:1
            Pf = @view store.P_filt[:, :, t]
            Pp = @view store.P_pred[:, :, t + 1]
            mul!(rhs, Tm, Pf)
            if isassigned(store.K, t)
                Kt = store.K[t]
                Gt = if size(Kt, 2) == n_obs_G
                    Gm
                else
                    y === nothing &&
                        throw(ArgumentError("_rts_smoother with partial NaNs and G !== nothing requires y keyword argument"))
                    mask = .!isnan.(view(y, :, t))
                    Gm[:, mask]
                end
                mul!(rhs, Gt, Kt', -one(T), one(T))
            end
            _rts_solve_gain!(Jt, rhs, Psym, Pp)
            nlag > 0 && (@inbounds J[:, :, t] = Jt)
            @inbounds for i in 1:n_state
                da[i] = a_smooth[i, t + 1] - store.a_pred[i, t + 1]
            end
            @views mul!(a_smooth[:, t], Jt, da)
            @inbounds for i in 1:n_state
                a_smooth[i, t] += store.a_filt[i, t]
            end
            @inbounds for j in 1:n_state, i in 1:n_state
                dP[i, j] = P_smooth[i, j, t + 1] - Pp[i, j]
            end
            mul!(tmp, Jt, dP)
            mul!(Ps, tmp, Jt')
            @inbounds for j in 1:n_state, i in 1:n_state
                Ps[i, j] += Pf[i, j]
            end
            _symmetrize!(Ps)
            @inbounds P_smooth[:, :, t] = Ps
        end
    end
    Plag = Vector{Array{T,3}}(undef, nlag)
    for j in 1:nlag
        Plag[j] = zeros(T, n_state, n_state, T_obs)
    end
    if nlag >= 1
        @inbounds for t in 2:T_obs
            @views mul!(Plag[1][:, :, t], P_smooth[:, :, t], J[:, :, t - 1]')
        end
        @inbounds for j in 2:nlag, t in (j + 1):T_obs
            @views mul!(Plag[j][:, :, t], Plag[j - 1][:, :, t], J[:, :, t - j]')
        end
    end
    return a_smooth, P_smooth, Plag
end

"""
    _simulation_smoother(rng, y, Z, Tt, RQR, Hobs; d=nothing, b=nothing, a0, P0, G=nothing)
        -> draw::Matrix{T}

Durbin–Koopman (2002) simulation smoother: one draw `α̃ ~ p(α | y)` from the
smoothing distribution, reusing the consolidated kernel (no new filter math).
Simulate an unconditional path `α⁺` (from the same `(a0, P0)` prior) and the
observations `y⁺` it implies, RTS-smooth both `y` and `y⁺` with identical linear
operations, and mean-correct: `α̃ = E[α|y] + (α⁺ − E[α⁺|y⁺])`. `y` is
`n_obs × T_obs` (columns = periods, `NaN` = missing); the draw is
`n_state × T_obs`. When `G !== nothing`, `(η_t, ν_t)` are drawn jointly from
`[RQR G; G' Hobs]` via `_psd_sqrt` and passed to the correlated filter and RTS smoother.
"""
function _simulation_smoother(rng::AbstractRNG, y::AbstractMatrix{T}, Z::AbstractMatrix{T},
                              Tt::AbstractMatrix{T}, RQR::AbstractMatrix{T},
                              Hobs::AbstractMatrix{T};
                              d=nothing, b=nothing,
                              a0::AbstractVector{T}, P0::AbstractMatrix{T},
                              G::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    n_obs, T_obs = size(y)
    n_state = length(a0)
    Zm, Tm = Matrix{T}(Z), Matrix{T}(Tt)
    L0 = _psd_sqrt(Matrix{T}(P0))
    d_vec = d === nothing ? zeros(T, n_obs) : Vector{T}(d)
    b_vec = b === nothing ? zeros(T, n_state) : Vector{T}(b)

    use_corr = false
    Gm = zeros(T, n_state, n_obs)
    if G !== nothing
        Gm = Matrix{T}(G)
        size(Gm) == (n_state, n_obs) ||
            throw(ArgumentError("G must be n_state×n_obs = $((n_state, n_obs)), got $(size(Gm))"))
        use_corr = !iszero(Gm)
    end

    RQRm = Matrix{T}(RQR)
    Hm = Matrix{T}(Hobs)

    if !use_corr
        Lq = try
            Matrix{T}(cholesky(Symmetric(Matrix{T}((RQRm + RQRm') / 2))).L)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            _psd_sqrt(RQRm)
        end
        Lh = try
            Matrix{T}(cholesky(Symmetric(Matrix{T}((Hm + Hm') / 2))).L)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            _psd_sqrt(Hm)
        end
        # --- 1. unconditional forward simulation from the same prior (predict_first=true) ---
        a_plus = Matrix{T}(undef, n_state, T_obs)
        y_plus = Matrix{T}(undef, n_obs, T_obs)
        a = b_vec + Tm * (Vector{T}(a0) + L0 * randn(rng, T, n_state)) + Lq * randn(rng, T, n_state)
        for t in 1:T_obs
            @inbounds a_plus[:, t] = a
            @inbounds y_plus[:, t] = d_vec + Zm * a + Lh * randn(rng, T, n_obs)
            if t < T_obs
                a = b_vec + Tm * a + Lq * randn(rng, T, n_state)
            end
        end
        if any(isnan, y)
            y_plus[isnan.(y)] .= T(NaN)
        end
        # --- 2. smooth y and y⁺ with identical linear operations ---
        store = KalmanFilterStore{T}(n_state, T_obs)
        _kalman_filter!(store, Matrix{T}(y), Zm, Tm, RQRm, Hm;
                        d=d === nothing ? nothing : d_vec, b=b === nothing ? nothing : b_vec,
                        a0=Vector{T}(a0), P0=Matrix{T}(P0))
        a_smooth, _, _ = _rts_smoother(store, Tm)
        store_plus = KalmanFilterStore{T}(n_state, T_obs)
        _kalman_filter!(store_plus, y_plus, Zm, Tm, RQRm, Hm;
                        d=d === nothing ? nothing : d_vec, b=b === nothing ? nothing : b_vec,
                        a0=Vector{T}(a0), P0=Matrix{T}(P0))
        a_plus_smooth, _, _ = _rts_smoother(store_plus, Tm)
        # --- 3. mean correction: the draw inherits Cov(α|y) exactly in expectation ---
        return a_smooth + (a_plus - a_plus_smooth)
    end

    Jnt = [RQRm Gm; Gm' Hm]
    L_joint = _psd_sqrt(Matrix{T}((Jnt + Jnt') / 2))

    a_plus = Matrix{T}(undef, n_state, T_obs)
    y_plus = Matrix{T}(undef, n_obs, T_obs)
    w0 = L_joint * randn(rng, T, n_state + n_obs)
    a = b_vec + Tm * (Vector{T}(a0) + L0 * randn(rng, T, n_state)) + w0[1:n_state]
    for t in 1:T_obs
        w = L_joint * randn(rng, T, n_state + n_obs)
        @inbounds a_plus[:, t] = a
        @inbounds y_plus[:, t] = d_vec + Zm * a + view(w, (n_state+1):(n_state+n_obs))
        a = b_vec + Tm * a + view(w, 1:n_state)
    end
    if any(isnan, y)
        y_plus[isnan.(y)] .= T(NaN)
    end

    ym = Matrix{T}(y)
    d_arg = d === nothing ? nothing : d_vec
    b_arg = b === nothing ? nothing : b_vec
    a0_arg = Vector{T}(a0)
    P0_arg = Matrix{T}(P0)

    store = KalmanFilterStore{T}(n_state, T_obs; innovations=true)
    _kalman_filter!(store, ym, Zm, Tm, RQRm, Hm;
                    d=d_arg, b=b_arg, a0=a0_arg, P0=P0_arg, G=Gm)
    a_smooth, _, _ = _rts_smoother(store, Tm; G=Gm, y=ym)

    store_plus = KalmanFilterStore{T}(n_state, T_obs; innovations=true)
    _kalman_filter!(store_plus, y_plus, Zm, Tm, RQRm, Hm;
                    d=d_arg, b=b_arg, a0=a0_arg, P0=P0_arg, G=Gm)
    a_plus_smooth, _, _ = _rts_smoother(store_plus, Tm; G=Gm, y=y_plus)

    return a_smooth + (a_plus - a_plus_smooth)
end
