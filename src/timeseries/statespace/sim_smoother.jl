# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Exact Durbin–Koopman (2002) state-space simulation smoother with PSD-safe
square-root factorizations, optional posterior observation completion, antithetic
variance reduction, and thread-count-invariant RNG streams.
"""

# -----------------------------------------------------------------------------
# PSD-safe square root and conditional regression gain helpers
# -----------------------------------------------------------------------------
function _sim_psd_sqrt(M::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(M, 1)
    size(M, 2) == n || throw(DimensionMismatch("covariance matrix must be square, got $(size(M))"))
    n == 0 && return zeros(T, 0, 0)
    Ms = Matrix{T}(M)
    _symmetrize!(Ms)
    scale = zero(T)
    @inbounds for i in eachindex(Ms)
        a = abs(Ms[i])
        a > scale && (scale = a)
    end
    scale == zero(T) && return zeros(T, n, 0)
    cf = cholesky(Symmetric(Ms); check=false)
    if issuccess(cf)
        return Matrix{T}(cf.L)
    end
    E = eigen(Symmetric(Ms))
    max_abs = maximum(abs, E.values)
    tol = max(T(1e-15), T(10) * eps(T)) * max(max_abs, zero(T))
    idx = findall(v -> v > tol, E.values)
    isempty(idx) && return zeros(T, n, 0)
    return Matrix{T}(E.vectors[:, idx] * Diagonal(sqrt.(E.values[idx])))
end

function _sim_cond_gain(C::AbstractMatrix{T}, S::AbstractMatrix{T}) where {T<:AbstractFloat}
    m_c, k = size(C)
    (m_c == 0 || k == 0) && return zeros(T, m_c, k)
    Ss = Matrix{T}(S)
    _symmetrize!(Ss)
    scale = zero(T)
    @inbounds for i in eachindex(Ss)
        a = abs(Ss[i])
        a > scale && (scale = a)
    end
    scale == zero(T) && return zeros(T, m_c, k)
    cf = cholesky(Symmetric(Ss); check=false)
    if issuccess(cf)
        dmax = maximum(abs, diag(cf.factors))
        dmin = minimum(abs, diag(cf.factors))
        if dmax > zero(T) && dmin > cbrt(eps(T)) * dmax
            return Matrix{T}((cf \ Matrix{T}(C'))')
        end
    end
    E = eigen(Symmetric(Ss))
    max_abs = maximum(abs, E.values)
    tol = max(T(1e-12), T(100) * eps(T)) * max(max_abs, zero(T))
    idx = findall(v -> v > tol, E.values)
    isempty(idx) && return zeros(T, m_c, k)
    V = @view E.vectors[:, idx]
    inv_vals = one(T) ./ E.values[idx]
    return Matrix{T}((C * V) * (Diagonal(inv_vals) * V'))
end

# Compute conditional residual correction W_cond[t] * u_t for missing observations at t
function _sim_residual_vector(t::Int, T_obs::Int, a_traj::AbstractMatrix{T},
                              y_mat::AbstractMatrix{T}, Zm::Matrix{T}, Tm::Matrix{T},
                              c_vec::Union{Nothing,Vector{T}}, d_vec::Union{Nothing,Vector{T}},
                              obs_t::Vector{Int}, use_corr::Bool) where {T<:AbstractFloat}
    n_o = length(obs_t)
    if !use_corr
        n_o == 0 && return zeros(T, 0)
        res = Vector{T}(undef, n_o)
        @inbounds for (j, row) in enumerate(obs_t)
            di = d_vec === nothing ? zero(T) : d_vec[row]
            val = y_mat[row, t] - di
            acc = zero(T)
            for s in axes(Zm, 2)
                acc += Zm[row, s] * a_traj[s, t]
            end
            res[j] = val - acc
        end
        return res
    end
    n_state = size(Tm, 1)
    if t < T_obs
        res = Vector{T}(undef, n_state + n_o)
        @inbounds for i in 1:n_state
            ci = c_vec === nothing ? zero(T) : c_vec[i]
            acc = zero(T)
            for s in 1:n_state
                acc += Tm[i, s] * a_traj[s, t]
            end
            res[i] = a_traj[i, t + 1] - ci - acc
        end
        @inbounds for (j, row) in enumerate(obs_t)
            di = d_vec === nothing ? zero(T) : d_vec[row]
            acc = zero(T)
            for s in 1:n_state
                acc += Zm[row, s] * a_traj[s, t]
            end
            res[n_state + j] = y_mat[row, t] - di - acc
        end
        return res
    end
    n_o == 0 && return zeros(T, 0)
    res = Vector{T}(undef, n_o)
    @inbounds for (j, row) in enumerate(obs_t)
        di = d_vec === nothing ? zero(T) : d_vec[row]
        acc = zero(T)
        for s in 1:n_state
            acc += Zm[row, s] * a_traj[s, t]
        end
        res[j] = y_mat[row, t] - di - acc
    end
    return res
end

# -----------------------------------------------------------------------------
# Public API: kalman_simulation_smoother
# -----------------------------------------------------------------------------
"""
    kalman_simulation_smoother(Y, Z, T_mat, R, H, Q, a1, P1; c=nothing, d=nothing,
                               G=nothing, predict_first=false, n_draws=1,
                               draw_obs=false, antithetic=false, rng=nothing,
                               seed=nothing, threaded=true)

Draw exact posterior state (and optionally completed observation) trajectories from a
linear-Gaussian state-space model using the Durbin and Koopman (2002) mean-correction
simulation smoother:

    α̃⁽ˢ⁾ = α̂(Y) + (α⁺⁽ˢ⁾ − α̂(Y⁺⁽ˢ⁾_masked))

where `(α⁺⁽ˢ⁾, Y⁺⁽ˢ⁾)` is an unconditional zero-mean perturbation simulation with the
exact same `(i, t)` `NaN` mask as `Y`. Initial, state, and observation covariance square
roots use Cholesky with symmetric eigendecomposition fallback so rank-deficient `RQR'`
and noiseless `H = 0` are handled without `PosDefException`.

Uses the Kalman kernel observation orientation `Y::n_obs × T_obs` (columns = periods).
When `predict_first=false` (default), `α₁ ~ N(a1, P1)` and `αₜ₊₁ = c + T αₜ + R ηₜ`;
when `predict_first=true`, `α₀ ~ N(a1, P1)` and `αₜ = c + T αₜ₋₁ + R ηₜ`.

# Arguments
- `Y::AbstractMatrix{<:Real}`: observation matrix (`n_obs × T_obs`, `NaN` for missing).
- `Z::AbstractMatrix{<:Real}`: observation loading matrix (`n_obs × n_state`).
- `T_mat::AbstractMatrix{<:Real}`: state transition matrix (`n_state × n_state`).
- `R::AbstractMatrix{<:Real}`: state innovation loading matrix (`n_state × r`).
- `H::AbstractMatrix{<:Real}`: observation noise covariance (`n_obs × n_obs`, PSD).
- `Q::AbstractMatrix{<:Real}`: state innovation covariance (`r × r`, PSD).
- `a1::AbstractVector{<:Real}`: initial state mean (`n_state`).
- `P1::AbstractMatrix{<:Real}`: initial state covariance (`n_state × n_state`, PSD).

# Keyword Arguments
- `c::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional state intercept (`n_state`).
- `d::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional observation intercept (`n_obs`).
- `G::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: optional cross-covariance `Cov(ηₜ, εₜ)` (`r × n_obs`).
- `predict_first::Bool=false`: if `true`, apply one transition before `t = 1`.
- `n_draws::Int=1`: number of posterior draws (`>= 1`).
- `draw_obs::Bool=false`: if `true`, also return completed observation draws preserving observed entries bit-exact.
- `antithetic::Bool=false`: if `true`, generate paired `(α̂ + δ, α̂ - δ)` draws (half the smoother runs; exact posterior mean for even `n_draws`).
- `rng::Union{Nothing,AbstractRNG}=nothing`: random number generator (`nothing` uses `Random.default_rng()`).
- `seed::Union{Nothing,Integer}=nothing`: optional integer seed overriding `rng` via `Xoshiro(seed)`.
- `threaded::Bool=true`: parallelize independent trajectories across threads with bit-exact `1T == NT` per-trajectory seeds.

# Returns
- When `draw_obs=false`: `states::Array{T,3}` of size `(n_state, T_obs, n_draws)`.
- When `draw_obs=true`: `NamedTuple` `(states=states, obs=obs)` where `obs::Array{T,3}` has size `(n_obs, T_obs, n_draws)`.

# References
- Durbin, J., & Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. *Biometrika*, 89(3), 603–616.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
"""
function kalman_simulation_smoother(
    Y::AbstractMatrix{<:Real},
    Z::AbstractMatrix{<:Real},
    T_mat::AbstractMatrix{<:Real},
    R::AbstractMatrix{<:Real},
    H::AbstractMatrix{<:Real},
    Q::AbstractMatrix{<:Real},
    a1::AbstractVector{<:Real},
    P1::AbstractMatrix{<:Real};
    c::Union{Nothing,AbstractVector{<:Real}}=nothing,
    d::Union{Nothing,AbstractVector{<:Real}}=nothing,
    G::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
    predict_first::Bool=false,
    n_draws::Int=1,
    draw_obs::Bool=false,
    antithetic::Bool=false,
    rng::Union{Nothing,AbstractRNG}=nothing,
    seed::Union{Nothing,Integer}=nothing,
    threaded::Bool=true,
)
    n_obs, T_obs = size(Y)
    n_obs >= 1 || throw(ArgumentError(
        "kalman_simulation_smoother: Y must have at least 1 observed series, got $n_obs"))
    T_obs >= 1 || throw(ArgumentError(
        "kalman_simulation_smoother: Y must have at least 1 time period, got $T_obs"))
    n_draws >= 1 || throw(ArgumentError(
        "kalman_simulation_smoother: n_draws must be >= 1, got $n_draws"))
    any(isinf, Y) && throw(DataValidationError(
        "kalman_simulation_smoother: Y contains Inf/-Inf values; use NaN for missing observations."))

    n_state = size(Z, 2)
    r_q = size(R, 2)
    size(Z, 1) == n_obs || throw(DimensionMismatch(
        "Z must have n_obs=$n_obs rows, got $(size(Z, 1))"))
    size(T_mat) == (n_state, n_state) || throw(DimensionMismatch(
        "T_mat must be $((n_state, n_state)), got $(size(T_mat))"))
    size(R, 1) == n_state || throw(DimensionMismatch(
        "R must have n_state=$n_state rows, got $(size(R, 1))"))
    size(H) == (n_obs, n_obs) || throw(DimensionMismatch(
        "H must be $((n_obs, n_obs)), got $(size(H))"))
    size(Q) == (r_q, r_q) || throw(DimensionMismatch(
        "Q must be $((r_q, r_q)), got $(size(Q))"))
    length(a1) == n_state || throw(DimensionMismatch(
        "a1 must have length n_state=$n_state, got $(length(a1))"))
    size(P1) == (n_state, n_state) || throw(DimensionMismatch(
        "P1 must be $((n_state, n_state)), got $(size(P1))"))
    c === nothing || length(c) == n_state || throw(DimensionMismatch(
        "c must have length n_state=$n_state, got $(length(c))"))
    d === nothing || length(d) == n_obs || throw(DimensionMismatch(
        "d must have length n_obs=$n_obs, got $(length(d))"))
    G === nothing || size(G) == (r_q, n_obs) || throw(DimensionMismatch(
        "G must be $((r_q, n_obs)), got $(size(G))"))

    T = float(promote_type(
        eltype(Y), eltype(Z), eltype(T_mat), eltype(R), eltype(H), eltype(Q),
        eltype(a1), eltype(P1),
        c === nothing ? Bool : eltype(c),
        d === nothing ? Bool : eltype(d),
        G === nothing ? Bool : eltype(G),
    ))
    Ym = Matrix{T}(Y)
    Zm = Matrix{T}(Z)
    Tm = Matrix{T}(T_mat)
    Rm = Matrix{T}(R)
    Hm = Matrix{T}(H)
    _symmetrize!(Hm)
    Qm = Matrix{T}(Q)
    _symmetrize!(Qm)
    RQRm = Matrix{T}(Rm * Qm * Rm')
    _symmetrize!(RQRm)
    a1m = Vector{T}(a1)
    P1m = Matrix{T}(P1)
    _symmetrize!(P1m)
    c_vec = (c === nothing || all(iszero, c)) ? nothing : Vector{T}(c)
    d_vec = (d === nothing || all(iszero, d)) ? nothing : Vector{T}(d)

    use_corr = false
    Gm = zeros(T, r_q, n_obs)
    G_kern = nothing
    if G !== nothing
        Gm = Matrix{T}(G)
        if !iszero(Gm)
            Gk = Matrix{T}(Rm * Gm)
            if !iszero(Gk)
                G_kern = Gk
                use_corr = true
            end
        end
    end

    is_diag_h = _is_diag_matrix(Hm)
    has_nan = any(isnan, Ym)
    miss_cols = Vector{Vector{Int}}(undef, T_obs)
    obs_cols = Vector{Vector{Int}}(undef, T_obs)
    @inbounds for t in 1:T_obs
        if has_nan
            mt = Int[]
            ot = Int[]
            for i in 1:n_obs
                if isnan(Ym[i, t])
                    push!(mt, i)
                else
                    push!(ot, i)
                end
            end
            miss_cols[t] = mt
            obs_cols[t] = ot
        else
            miss_cols[t] = Int[]
            obs_cols[t] = collect(1:n_obs)
        end
    end

    # Baseline RTS smooth on observed Y
    store_base = KalmanFilterStore{T}(n_state, T_obs; innovations=use_corr)
    _kalman_filter!(store_base, Ym, Zm, Tm, RQRm, Hm;
                    d=d_vec, b=c_vec, a0=a1m, P0=P1m,
                    scalar=(n_obs == 1), predict_first=predict_first, G=G_kern)
    a_smooth, _, _ = _rts_smoother(store_base, Tm; G=G_kern, y=(use_corr ? Ym : nothing))

    # Precompute conditional observation-noise gains and baseline completed y_hat
    need_cond_gain = draw_obs && has_nan && (use_corr || !is_diag_h)
    W_cond = need_cond_gain ? Vector{Matrix{T}}(undef, T_obs) : Matrix{T}[]
    y_hat = draw_obs ? copy(Ym) : Matrix{T}(undef, 0, 0)
    if draw_obs && has_nan
        for t in 1:T_obs
            mt = miss_cols[t]
            isempty(mt) && continue
            ot = obs_cols[t]
            @inbounds for row in mt
                val = d_vec === nothing ? zero(T) : d_vec[row]
                for s in 1:n_state
                    val += Zm[row, s] * a_smooth[s, t]
                end
                y_hat[row, t] = val
            end
            if need_cond_gain
                if !use_corr
                    W_t = isempty(ot) ? zeros(T, length(mt), 0) :
                          _sim_cond_gain(Hm[mt, ot], Hm[ot, ot])
                    W_cond[t] = W_t
                    if !isempty(ot)
                        u_t = _sim_residual_vector(t, T_obs, a_smooth, Ym, Zm, Tm,
                                                   c_vec, d_vec, ot, false)
                        y_hat[mt, t] .+= W_t * u_t
                    end
                elseif t < T_obs
                    G_mo = G_kern[:, mt]
                    if isempty(ot)
                        S_t = RQRm
                        C_t = Matrix{T}(G_mo')
                    else
                        G_oo = G_kern[:, ot]
                        S_t = [RQRm G_oo; G_oo' Hm[ot, ot]]
                        C_t = [Matrix{T}(G_mo') Hm[mt, ot]]
                    end
                    W_t = _sim_cond_gain(C_t, S_t)
                    W_cond[t] = W_t
                    u_t = _sim_residual_vector(t, T_obs, a_smooth, Ym, Zm, Tm,
                                               c_vec, d_vec, ot, true)
                    y_hat[mt, t] .+= W_t * u_t
                else
                    W_t = isempty(ot) ? zeros(T, length(mt), 0) :
                          _sim_cond_gain(Hm[mt, ot], Hm[ot, ot])
                    W_cond[t] = W_t
                    if !isempty(ot)
                        u_t = _sim_residual_vector(t, T_obs, a_smooth, Ym, Zm, Tm,
                                                   c_vec, d_vec, ot, true)
                        y_hat[mt, t] .+= W_t * u_t
                    end
                end
            end
        end
    end

    # Pre-factor PSD square roots once (shared read-only across tasks)
    L0 = _sim_psd_sqrt(P1m)
    k_0 = size(L0, 2)
    RLq = Matrix{T}(Rm * _sim_psd_sqrt(Qm))
    k_q = size(RLq, 2)
    Lh = use_corr ? zeros(T, n_obs, 0) : _sim_psd_sqrt(Hm)
    k_h = size(Lh, 2)
    L_joint = use_corr ? _sim_psd_sqrt([Qm Gm; Gm' Hm]) : zeros(T, r_q + n_obs, 0)
    k_joint = size(L_joint, 2)
    R_Ljoint_state = use_corr ? Matrix{T}(Rm * @view(L_joint[1:r_q, :])) : zeros(T, n_state, 0)
    Ljoint_obs = use_corr ? Matrix{T}(@view(L_joint[(r_q + 1):(r_q + n_obs), :])) : zeros(T, n_obs, 0)

    # Pre-draw independent per-trajectory seeds sequentially for 1T == NT bit-exactness
    rng_eff = _resolve_repro_rng(rng === nothing ? Random.default_rng() : rng, seed)
    n_pairs = antithetic ? div(n_draws, 2) : 0
    has_extra = antithetic && isodd(n_draws)
    n_indep = antithetic ? (n_pairs + (has_extra ? 1 : 0)) : n_draws
    seeds = rand(rng_eff, UInt64, n_indep)

    states = Array{T,3}(undef, n_state, T_obs, n_draws)
    obs = draw_obs ? Array{T,3}(undef, n_obs, T_obs, n_draws) : Array{T,3}(undef, 0, 0, 0)
    a0_zero = zeros(T, n_state)

    _parallel_for(1:n_indep; threaded=threaded) do j
        rng_j = Random.Xoshiro(seeds[j])
        a_plus = Matrix{T}(undef, n_state, T_obs)
        y_plus_0 = Matrix{T}(undef, n_obs, T_obs)
        eps_plus = (draw_obs && has_nan) ? Matrix{T}(undef, n_obs, T_obs) : Matrix{T}(undef, 0, 0)

        a_cur = k_0 > 0 ? L0 * randn(rng_j, T, k_0) : zeros(T, n_state)
        if predict_first
            if k_q > 0
                a_cur = Tm * a_cur + RLq * randn(rng_j, T, k_q)
            else
                a_cur = Tm * a_cur
            end
        end

        if !use_corr
            for t in 1:T_obs
                @inbounds a_plus[:, t] = a_cur
                eps_t = k_h > 0 ? Lh * randn(rng_j, T, k_h) : zeros(T, n_obs)
                @inbounds y_plus_0[:, t] = Zm * a_cur + eps_t
                if draw_obs && has_nan
                    @inbounds eps_plus[:, t] = eps_t
                end
                if t < T_obs
                    if k_q > 0
                        a_cur = Tm * a_cur + RLq * randn(rng_j, T, k_q)
                    else
                        a_cur = Tm * a_cur
                    end
                end
            end
        else
            for t in 1:T_obs
                @inbounds a_plus[:, t] = a_cur
                if k_joint > 0
                    z_t = randn(rng_j, T, k_joint)
                    eps_t = Ljoint_obs * z_t
                    eta_t = t < T_obs ? R_Ljoint_state * z_t : zeros(T, n_state)
                else
                    eps_t = zeros(T, n_obs)
                    eta_t = zeros(T, n_state)
                end
                @inbounds y_plus_0[:, t] = Zm * a_cur + eps_t
                if draw_obs && has_nan
                    @inbounds eps_plus[:, t] = eps_t
                end
                if t < T_obs
                    a_cur = Tm * a_cur + eta_t
                end
            end
        end

        y_plus_masked = has_nan ? copy(y_plus_0) : y_plus_0
        if has_nan
            @inbounds for t in 1:T_obs
                for row in miss_cols[t]
                    y_plus_masked[row, t] = T(NaN)
                end
            end
        end

        store_j = KalmanFilterStore{T}(n_state, T_obs; innovations=use_corr)
        _kalman_filter!(store_j, y_plus_masked, Zm, Tm, RQRm, Hm;
                        d=nothing, b=nothing, a0=a0_zero, P0=P1m,
                        scalar=(n_obs == 1), predict_first=predict_first, G=G_kern)
        a_plus_smooth, _, _ = _rts_smoother(store_j, Tm; G=G_kern, y=(use_corr ? y_plus_masked : nothing))
        delta_a = a_plus .- a_plus_smooth

        is_pair = antithetic && j <= n_pairs
        slot1 = is_pair ? (2 * j - 1) : (antithetic ? n_draws : j)
        @inbounds for t in 1:T_obs, s in 1:n_state
            states[s, t, slot1] = a_smooth[s, t] + delta_a[s, t]
        end
        if is_pair
            slot2 = 2 * j
            @inbounds for t in 1:T_obs, s in 1:n_state
                states[s, t, slot2] = a_smooth[s, t] - delta_a[s, t]
            end
        end

        if draw_obs
            @inbounds for t in 1:T_obs, i in 1:n_obs
                obs[i, t, slot1] = Ym[i, t]
            end
            if is_pair
                slot2 = 2 * j
                @inbounds for t in 1:T_obs, i in 1:n_obs
                    obs[i, t, slot2] = Ym[i, t]
                end
            end
            if has_nan
                for t in 1:T_obs
                    mt = miss_cols[t]
                    isempty(mt) && continue
                    ot = obs_cols[t]
                    dy = Zm[mt, :] * @view(delta_a[:, t]) .+ @view(eps_plus[mt, t])
                    if need_cond_gain && size(W_cond[t], 2) > 0
                        u_plus = _sim_residual_vector(t, T_obs, a_plus_smooth, y_plus_0,
                                                      Zm, Tm, nothing, nothing, ot, use_corr)
                        dy .-= W_cond[t] * u_plus
                    end
                    @inbounds for (k_i, row) in enumerate(mt)
                        obs[row, t, slot1] = y_hat[row, t] + dy[k_i]
                    end
                    if is_pair
                        slot2 = 2 * j
                        @inbounds for (k_i, row) in enumerate(mt)
                            obs[row, t, slot2] = y_hat[row, t] - dy[k_i]
                        end
                    end
                end
            end
        end
    end

    return draw_obs ? (states=states, obs=obs) : states
end

# Time-varying observation matrix Z_tv (n_obs × n_state × T_obs) Kalman filter & smoother helpers
function _tvz_kalman_filter!(store::KalmanFilterStore{T}, Ym::AbstractMatrix{T},
                              Z_tv::AbstractArray{T,3}, Tm::AbstractMatrix{T},
                              RQRm::AbstractMatrix{T}, Hm::AbstractMatrix{T};
                              d::Union{Nothing,Vector{T}}=nothing,
                              b::Union{Nothing,Vector{T}}=nothing,
                              a0::AbstractVector{T}, P0::AbstractMatrix{T},
                              predict_first::Bool=false) where {T<:AbstractFloat}
    n_obs, T_obs = size(Ym)
    n_state = length(a0)
    keep_innov = store.v !== nothing
    a = Vector{T}(a0)
    P = Matrix{T}(P0)
    _symmetrize!(P)
    ap = Vector{T}(undef, n_state)
    Pp = Matrix{T}(undef, n_state, n_state)
    ll = zero(T)
    log2pi = T(log(2π))
    eps_T = eps(T)

    for t in 1:T_obs
        if t == 1 && !predict_first
            copyto!(ap, a)
            copyto!(Pp, P)
            _symmetrize!(Pp)
        else
            mul!(ap, Tm, a)
            if b !== nothing
                @inbounds for i in 1:n_state
                    ap[i] += b[i]
                end
            end
            Pp = Tm * P * Tm' .+ RQRm
            _symmetrize!(Pp)
        end
        @inbounds store.a_pred[:, t] = ap
        @inbounds store.P_pred[:, :, t] = Pp

        obs_idx = findall(i -> !isnan(Ym[i, t]), 1:n_obs)
        k = length(obs_idx)
        if k == 0
            copyto!(a, ap)
            copyto!(P, Pp)
            if keep_innov
                store.v[t] = zeros(T, 0)
                store.F[t] = zeros(T, 0, 0)
                store.K[t] = zeros(T, n_state, 0)
            end
        elseif n_obs == 1 && k == 1
            zt = Vector{T}(@view Z_tv[1, :, t])
            PZ = Pp * zt
            h11 = Hm[1, 1]
            f = dot(zt, PZ) + h11
            f = f > zero(T) ? f : eps_T
            di = d === nothing ? zero(T) : d[1]
            v = Ym[1, t] - di - dot(zt, ap)
            Kk = PZ ./ f
            a = ap .+ Kk .* v
            IKZ = Matrix{T}(I, n_state, n_state) .- Kk * zt'
            P = IKZ * Pp * IKZ' .+ h11 .* (Kk * Kk')
            _symmetrize!(P)
            ll += -T(0.5) * (log2pi + log(f) + (v * v) / f)
            if keep_innov
                store.v[t] = T[v]
                store.F[t] = fill(f, 1, 1)
                store.K[t] = reshape(copy(Kk), n_state, 1)
            end
        else
            Zt = Matrix{T}(@view Z_tv[obs_idx, :, t])
            Ht = Matrix{T}(Hm[obs_idx, obs_idx])
            dt = d === nothing ? zeros(T, k) : d[obs_idx]
            v = Vector{T}(Ym[obs_idx, t]) .- dt .- Zt * ap
            F = Zt * Pp * Zt' .+ Ht
            _symmetrize!(F)
            L = safe_cholesky(F)
            logdetF = T(2) * sum(log, diag(L))
            ZPt = Zt * Pp'
            ldiv!(L, ZPt)
            ldiv!(L', ZPt)
            Kt = Matrix{T}(ZPt')
            a = ap .+ Kt * v
            IKZ = Matrix{T}(I, n_state, n_state) .- Kt * Zt
            P = IKZ * Pp * IKZ' .+ Kt * Ht * Kt'
            _symmetrize!(P)
            w = L \ v
            ll += -T(0.5) * (k * log2pi + logdetF + dot(w, w))
            if keep_innov
                store.v[t] = v
                store.F[t] = F
                store.K[t] = Kt
            end
        end
        @inbounds store.a_filt[:, t] = a
        @inbounds store.P_filt[:, :, t] = P
    end
    return ll
end

function _tvz_simulation_smoother(
    Ym::Matrix{T}, Z_tv::Array{T,3}, Tm::Matrix{T}, Rm::Matrix{T},
    Hm::Matrix{T}, Qm::Matrix{T}, a1m::Vector{T}, P1m::Matrix{T};
    c::Union{Nothing,Vector{T}}=nothing,
    d::Union{Nothing,Vector{T}}=nothing,
    predict_first::Bool=false,
    n_draws::Int=1,
    draw_obs::Bool=false,
    antithetic::Bool=false,
    rng::Union{Nothing,AbstractRNG}=nothing,
    seed::Union{Nothing,Integer}=nothing,
    threaded::Bool=true,
) where {T<:AbstractFloat}
    n_obs, T_obs = size(Ym)
    n_state = length(a1m)
    _symmetrize!(Hm)
    _symmetrize!(Qm)
    RQRm = Matrix{T}(Rm * Qm * Rm')
    _symmetrize!(RQRm)
    _symmetrize!(P1m)
    c_vec = (c === nothing || all(iszero, c)) ? nothing : c
    d_vec = (d === nothing || all(iszero, d)) ? nothing : d

    is_diag_h = _is_diag_matrix(Hm)
    has_nan = any(isnan, Ym)
    miss_cols = [has_nan ? findall(i -> isnan(Ym[i, t]), 1:n_obs) : Int[] for t in 1:T_obs]
    obs_cols = [has_nan ? findall(i -> !isnan(Ym[i, t]), 1:n_obs) : collect(1:n_obs) for t in 1:T_obs]

    store_base = KalmanFilterStore{T}(n_state, T_obs)
    _tvz_kalman_filter!(store_base, Ym, Z_tv, Tm, RQRm, Hm;
                        d=d_vec, b=c_vec, a0=a1m, P0=P1m, predict_first=predict_first)
    a_smooth, _, _ = _rts_smoother(store_base, Tm)

    need_cond_gain = draw_obs && has_nan && !is_diag_h
    W_cond = need_cond_gain ? Vector{Matrix{T}}(undef, T_obs) : Matrix{T}[]
    y_hat = draw_obs ? copy(Ym) : Matrix{T}(undef, 0, 0)
    if draw_obs && has_nan
        for t in 1:T_obs
            mt = miss_cols[t]
            isempty(mt) && continue
            ot = obs_cols[t]
            Zt = @view Z_tv[:, :, t]
            @inbounds for row in mt
                val = d_vec === nothing ? zero(T) : d_vec[row]
                for s in 1:n_state
                    val += Zt[row, s] * a_smooth[s, t]
                end
                y_hat[row, t] = val
            end
            if need_cond_gain
                W_t = isempty(ot) ? zeros(T, length(mt), 0) :
                      _sim_cond_gain(Hm[mt, ot], Hm[ot, ot])
                W_cond[t] = W_t
                if !isempty(ot)
                    u_t = _sim_residual_vector(t, T_obs, a_smooth, Ym, Matrix{T}(Zt), Tm,
                                               c_vec, d_vec, ot, false)
                    y_hat[mt, t] .+= W_t * u_t
                end
            end
        end
    end

    L0 = _sim_psd_sqrt(P1m)
    k_0 = size(L0, 2)
    RLq = Matrix{T}(Rm * _sim_psd_sqrt(Qm))
    k_q = size(RLq, 2)
    Lh = _sim_psd_sqrt(Hm)
    k_h = size(Lh, 2)

    rng_eff = _resolve_repro_rng(rng === nothing ? Random.default_rng() : rng, seed)
    n_pairs = antithetic ? div(n_draws, 2) : 0
    has_extra = antithetic && isodd(n_draws)
    n_indep = antithetic ? (n_pairs + (has_extra ? 1 : 0)) : n_draws
    seeds = rand(rng_eff, UInt64, n_indep)

    states = Array{T,3}(undef, n_state, T_obs, n_draws)
    obs = draw_obs ? Array{T,3}(undef, n_obs, T_obs, n_draws) : Array{T,3}(undef, 0, 0, 0)
    a0_zero = zeros(T, n_state)

    _parallel_for(1:n_indep; threaded=threaded) do j
        rng_j = Random.Xoshiro(seeds[j])
        a_plus = Matrix{T}(undef, n_state, T_obs)
        y_plus_0 = Matrix{T}(undef, n_obs, T_obs)
        eps_plus = (draw_obs && has_nan) ? Matrix{T}(undef, n_obs, T_obs) : Matrix{T}(undef, 0, 0)

        a_cur = k_0 > 0 ? L0 * randn(rng_j, T, k_0) : zeros(T, n_state)
        if predict_first
            a_cur = k_q > 0 ? (Tm * a_cur + RLq * randn(rng_j, T, k_q)) : (Tm * a_cur)
        end
        for t in 1:T_obs
            @inbounds a_plus[:, t] = a_cur
            eps_t = k_h > 0 ? Lh * randn(rng_j, T, k_h) : zeros(T, n_obs)
            @inbounds y_plus_0[:, t] = (@view Z_tv[:, :, t]) * a_cur + eps_t
            if draw_obs && has_nan
                @inbounds eps_plus[:, t] = eps_t
            end
            if t < T_obs
                a_cur = k_q > 0 ? (Tm * a_cur + RLq * randn(rng_j, T, k_q)) : (Tm * a_cur)
            end
        end

        y_plus_masked = has_nan ? copy(y_plus_0) : y_plus_0
        if has_nan
            @inbounds for t in 1:T_obs, row in miss_cols[t]
                y_plus_masked[row, t] = T(NaN)
            end
        end

        store_j = KalmanFilterStore{T}(n_state, T_obs)
        _tvz_kalman_filter!(store_j, y_plus_masked, Z_tv, Tm, RQRm, Hm;
                            d=nothing, b=nothing, a0=a0_zero, P0=P1m, predict_first=predict_first)
        a_plus_smooth, _, _ = _rts_smoother(store_j, Tm)
        delta_a = a_plus .- a_plus_smooth

        is_pair = antithetic && j <= n_pairs
        slot1 = is_pair ? (2 * j - 1) : (antithetic ? n_draws : j)
        @inbounds for t in 1:T_obs, s in 1:n_state
            states[s, t, slot1] = a_smooth[s, t] + delta_a[s, t]
        end
        if is_pair
            slot2 = 2 * j
            @inbounds for t in 1:T_obs, s in 1:n_state
                states[s, t, slot2] = a_smooth[s, t] - delta_a[s, t]
            end
        end

        if draw_obs
            @inbounds for t in 1:T_obs, i in 1:n_obs
                obs[i, t, slot1] = Ym[i, t]
            end
            if is_pair
                slot2 = 2 * j
                @inbounds for t in 1:T_obs, i in 1:n_obs
                    obs[i, t, slot2] = Ym[i, t]
                end
            end
            if has_nan
                for t in 1:T_obs
                    mt = miss_cols[t]
                    isempty(mt) && continue
                    ot = obs_cols[t]
                    Zt = @view Z_tv[:, :, t]
                    dy = Zt[mt, :] * @view(delta_a[:, t]) .+ @view(eps_plus[mt, t])
                    if need_cond_gain && size(W_cond[t], 2) > 0
                        u_plus = _sim_residual_vector(t, T_obs, a_plus_smooth, y_plus_0,
                                                      Matrix{T}(Zt), Tm, nothing, nothing, ot, false)
                        dy .-= W_cond[t] * u_plus
                    end
                    @inbounds for (k_i, row) in enumerate(mt)
                        obs[row, t, slot1] = y_hat[row, t] + dy[k_i]
                    end
                    if is_pair
                        slot2 = 2 * j
                        @inbounds for (k_i, row) in enumerate(mt)
                            obs[row, t, slot2] = y_hat[row, t] - dy[k_i]
                        end
                    end
                end
            end
        end
    end

    return draw_obs ? (states=states, obs=obs) : states
end

"""
    kalman_simulation_smoother(ssm::StateSpaceModel; n_draws=1, draw_obs=false,
                               antithetic=false, rng=nothing, seed=nothing,
                               threaded=true)

Draw exact posterior state (and optionally completed observation) trajectories from a
fitted [`StateSpaceModel`](@ref) via the Durbin and Koopman (2002) simulation smoother.

# Arguments
- `ssm::StateSpaceModel`: fitted state-space model (`isfitted(ssm) == true`).

# Keyword Arguments
- `n_draws::Int=1`: number of posterior draws (`>= 1`).
- `draw_obs::Bool=false`: if `true`, also return completed observation draws preserving observed `ssm.y` entries bit-exact.
- `antithetic::Bool=false`: if `true`, generate paired `(α̂ + δ, α̂ - δ)` draws.
- `rng::Union{Nothing,AbstractRNG}=nothing`: random number generator.
- `seed::Union{Nothing,Integer}=nothing`: optional integer seed overriding `rng`.
- `threaded::Bool=true`: parallelize trajectories with bit-exact `1T == NT` reproducibility.

# Returns
- When `draw_obs=false`: `states::Array{T,3}` of size `(T_obs, n_state, n_draws)`.
- When `draw_obs=true`: `NamedTuple` `(states=states, obs=obs)` where `obs::Array{T,3}` has size `(T_obs, n_obs, n_draws)`.

# References
- Durbin, J., & Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. *Biometrika*, 89(3), 603–616.
"""
function kalman_simulation_smoother(
    ssm::StateSpaceModel{T};
    n_draws::Int=1,
    draw_obs::Bool=false,
    antithetic::Bool=false,
    rng::Union{Nothing,AbstractRNG}=nothing,
    seed::Union{Nothing,Integer}=nothing,
    threaded::Bool=true,
) where {T<:AbstractFloat}
    isfitted(ssm) || throw(ArgumentError(
        "kalman_simulation_smoother requires a fitted StateSpaceModel (call estimate_statespace / estimate_local_level / … first)"))
    res = if ssm.Z_tv !== nothing && size(ssm.Z_tv, 3) == ssm.T_obs && ssm.G === nothing
        n_draws >= 1 || throw(ArgumentError(
            "kalman_simulation_smoother: n_draws must be >= 1, got $n_draws"))
        any(isinf, ssm.y) && throw(DataValidationError(
            "kalman_simulation_smoother: Y contains Inf/-Inf values; use NaN for missing observations."))
        _tvz_simulation_smoother(
            Matrix{T}(permutedims(ssm.y)), ssm.Z_tv, ssm.Tt, ssm.R, ssm.H, ssm.Q, ssm.a1, ssm.P1;
            c=ssm.c, d=ssm.d, predict_first=false,
            n_draws=n_draws, draw_obs=draw_obs, antithetic=antithetic,
            rng=rng, seed=seed, threaded=threaded,
        )
    else
        kalman_simulation_smoother(
            Matrix{T}(permutedims(ssm.y)), ssm.Z, ssm.Tt, ssm.R, ssm.H, ssm.Q, ssm.a1, ssm.P1;
            c=ssm.c, d=ssm.d, G=ssm.G, predict_first=false,
            n_draws=n_draws, draw_obs=draw_obs, antithetic=antithetic,
            rng=rng, seed=seed, threaded=threaded,
        )
    end
    if draw_obs
        return (states=permutedims(res.states, (2, 1, 3)),
                obs=permutedims(res.obs, (2, 1, 3)))
    end
    return permutedims(res, (2, 1, 3))
end

"""
    kalman_simulation_smoother(ndfm::NowcastDFM; n_draws=1, draw_obs=false,
                               antithetic=false, rng=nothing, seed=nothing,
                               threaded=true)

Draw exact posterior latent-factor (and optionally unstandardized completed observation)
trajectories from an estimated [`NowcastDFM`](@ref) via the Durbin and Koopman (2002)
simulation smoother.

# Arguments
- `ndfm::NowcastDFM`: estimated dynamic factor nowcasting model.

# Keyword Arguments
- `n_draws::Int=1`: number of posterior draws (`>= 1`).
- `draw_obs::Bool=false`: if `true`, also return completed observation draws on the original data scale preserving observed `ndfm.data` entries bit-exact.
- `antithetic::Bool=false`: if `true`, generate paired `(F̂ + δ, F̂ - δ)` draws.
- `rng::Union{Nothing,AbstractRNG}=nothing`: random number generator.
- `seed::Union{Nothing,Integer}=nothing`: optional integer seed overriding `rng`.
- `threaded::Bool=true`: parallelize trajectories with bit-exact `1T == NT` reproducibility.

# Returns
- When `draw_obs=false`: `states::Array{T,3}` of size `(T_obs, state_dim, n_draws)`.
- When `draw_obs=true`: `NamedTuple` `(states=states, obs=obs)` where `obs::Array{T,3}` has size `(T_obs, N, n_draws)` on the original data scale.

# References
- Bańbura, M., & Modugno, M. (2014). Maximum likelihood estimation of factor models on datasets with arbitrary pattern of missing data. *Journal of Applied Econometrics*, 29(1), 133–160.
- Durbin, J., & Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. *Biometrika*, 89(3), 603–616.
"""
function kalman_simulation_smoother(
    ndfm::NowcastDFM{T};
    n_draws::Int=1,
    draw_obs::Bool=false,
    antithetic::Bool=false,
    rng::Union{Nothing,AbstractRNG}=nothing,
    seed::Union{Nothing,Integer}=nothing,
    threaded::Bool=true,
) where {T<:AbstractFloat}
    T_obs, N = size(ndfm.data)
    T_obs >= 1 || throw(ArgumentError(
        "kalman_simulation_smoother: NowcastDFM has empty data"))
    any(isinf, ndfm.data) && throw(DataValidationError(
        "kalman_simulation_smoother: NowcastDFM data contains Inf/-Inf values; use NaN for missing observations."))
    state_dim = length(ndfm.Z_0)
    xNaN = Matrix{T}(undef, T_obs, N)
    @inbounds for j in 1:N
        mj = ndfm.Mx[j]
        wj = ndfm.Wx[j]
        inv_w = wj == zero(T) ? one(T) : one(T) / wj
        for t in 1:T_obs
            val = ndfm.data[t, j]
            xNaN[t, j] = isnan(val) ? T(NaN) : (val - mj) * inv_w
        end
    end
    R_id = Matrix{T}(I, state_dim, state_dim)
    res = kalman_simulation_smoother(
        Matrix{T}(permutedims(xNaN)), ndfm.C, ndfm.A, R_id, ndfm.R, ndfm.Q, ndfm.Z_0, ndfm.V_0;
        predict_first=true, n_draws=n_draws, draw_obs=draw_obs, antithetic=antithetic,
        rng=rng, seed=seed, threaded=threaded,
    )
    if draw_obs
        states_out = permutedims(res.states, (2, 1, 3))
        obs_std = res.obs
        obs_out = Array{T,3}(undef, T_obs, N, n_draws)
        @inbounds for s in 1:n_draws, j in 1:N
            mj = ndfm.Mx[j]
            wj = ndfm.Wx[j]
            for t in 1:T_obs
                val = ndfm.data[t, j]
                obs_out[t, j, s] = isnan(val) ? (obs_std[j, t, s] * wj + mj) : val
            end
        end
        return (states=states_out, obs=obs_out)
    end
    return permutedims(res, (2, 1, 3))
end
