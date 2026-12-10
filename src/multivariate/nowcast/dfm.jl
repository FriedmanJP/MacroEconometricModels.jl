# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
DFM-based nowcasting via EM algorithm (Bańbura & Modugno 2014).

Handles mixed-frequency data with arbitrary missing patterns. Quarterly
variables use the Mariano-Murasawa [1 2 3 2 1] temporal aggregation.
"""

# =============================================================================
# Public API
# =============================================================================

"""
    estimate_nowcast_dfm(Y, nM, nQ; r=2, p=1, idio=:ar1, blocks=nothing,
                         max_iter=100, tol=nothing) -> NowcastDFM{T}

Estimate a dynamic factor model on mixed-frequency data with missing values.

The first `nM` columns of `Y` are monthly variables; the next `nQ` columns
are quarterly variables (observed every 3rd month, NaN otherwise).

# Arguments
- `Y::AbstractMatrix` — T_obs × N data matrix (NaN for missing)
- `nM::Int` — number of monthly variables
- `nQ::Int` — number of quarterly variables

# Keyword Arguments
- `r::Int=2` — number of factors
- `p::Int=1` — VAR lags in factor dynamics
- `idio::Symbol=:ar1` — idiosyncratic component (`:ar1` or `:iid`)
- `blocks::Union{Matrix{Int},Nothing}=nothing` — block structure (N × n_blocks)
- `max_iter::Int=100` — maximum EM iterations
- `tol::Union{Nothing,Real}=nothing` — convergence threshold (relative log-likelihood change; default `1e-4`)
- `dates::Union{Nothing,Vector{String}}=nothing` — optional observation date labels attached to the returned result

# Returns
`NowcastDFM{T}` with smoothed data, factors, and state-space parameters.

# References
- Bańbura, M. & Modugno, M. (2014). Maximum Likelihood Estimation of Factor
  Models on Datasets with Arbitrary Pattern of Missing Data.
"""
function estimate_nowcast_dfm(Y::AbstractMatrix, nM::Int, nQ::Int;
                     r::Int=2, p::Int=1, idio::Symbol=:ar1,
                     blocks::Union{Matrix{Int},Nothing}=nothing,
                     max_iter::Int=100, tol::Union{Nothing,Real}=nothing,
                     dates::Union{Nothing,Vector{String}}=nothing)
    T_obs, N = size(Y)
    N == nM + nQ || throw(ArgumentError("nM ($nM) + nQ ($nQ) must equal number of columns ($N)"))
    r >= 1 || throw(ArgumentError("r must be >= 1, got $r"))
    p >= 1 || throw(ArgumentError("p must be >= 1, got $p"))
    idio ∈ (:ar1, :iid) || throw(ArgumentError("idio must be :ar1 or :iid, got $idio"))

    Tf = eltype(Y) <: AbstractFloat ? eltype(Y) : Float64
    tol_eff = tol === nothing ? max(Tf(1e-4), default_abstol(Tf)) : Tf(tol)
    Ymat = Matrix{Tf}(Y)

    # Default block structure: single block for all variables
    if blocks === nothing
        blocks = ones(Int, N, 1)
    end
    n_blocks = size(blocks, 2)
    size(blocks, 1) == N || throw(ArgumentError("blocks must have $N rows, got $(size(blocks, 1))"))

    # Standardize data (compute on non-NaN entries)
    Mx = zeros(Tf, N)
    Wx = ones(Tf, N)
    for j in 1:N
        valid = filter(!isnan, Ymat[:, j])
        if !isempty(valid)
            Mx[j] = mean(valid)
            s = std(valid)
            Wx[j] = s > Tf(1e-10) ? s : one(Tf)
        end
    end
    xNaN = (Ymat .- Mx') ./ Wx'

    # Indices for idiosyncratic components
    i_idio_M = idio == :ar1 ? collect(1:nM) : Int[]
    i_idio_Q = nM < N ? collect((nM + 1):N) : Int[]
    i_idio = vcat(i_idio_M, i_idio_Q)

    # Initialize state-space matrices
    A, C, Q, R, Z_0, V_0 = _dfm_init_cond(xNaN, r, p, blocks, nQ, i_idio, idio)

    # EM iterations
    prev_loglik = Tf(-Inf)
    loglik = Tf(-Inf)
    n_iter = 0
    converged = false
    warned_dec = false

    for iter in 1:max_iter
        # E-step: Kalman smoother
        # M-step: update parameters
        A, C, Q, R, Z_0, V_0, loglik_new = _dfm_em_step(
            xNaN, A, C, Q, R, Z_0, V_0, r, p, nQ, i_idio, blocks, idio)

        # Check convergence
        if iter > 1
            if _em_converged(loglik_new, prev_loglik, tol_eff; warn=!warned_dec)
                loglik = loglik_new
                n_iter = iter
                converged = true
                break
            elseif loglik_new < prev_loglik - Tf(1e-6) * max(one(Tf), abs(prev_loglik))
                warned_dec = true
            end
        end
        prev_loglik = loglik_new
        loglik = loglik_new
        n_iter = iter
    end

    # Final smoother run for smoothed states and data
    state_dim = size(A, 1)
    y_t = xNaN'  # N × T_obs
    x_smooth, _, _, _ = _kalman_smoother_missing(y_t, A, C, Q, R, Z_0, V_0)

    # Extract factors (first r*p states are factors)
    F = x_smooth[1:min(r * p, state_dim), :]'  # T_obs × r*p

    # Reconstruct smoothed data: X_sm = C * x_smooth (in standardized space)
    X_sm_std = (C * x_smooth)'  # T_obs × N

    # Unstandardize
    X_sm = X_sm_std .* Wx' .+ Mx'

    # For observed values, keep originals
    for t in 1:T_obs, j in 1:N
        if !isnan(Ymat[t, j])
            X_sm[t, j] = Ymat[t, j]
        end
    end

    converged || _warn_nonconvergence("nowcast_dfm", n_iter, max_iter; metric=loglik)
    NowcastDFM{Tf}(X_sm, F, C, A, Q, R, Mx, Wx, Z_0, V_0,
                   r, p, blocks, loglik, n_iter, nM, nQ, idio, Ymat,
                   converged, n_iter, dates === nothing ? nothing : copy(dates))
end

# =============================================================================
# EM Convergence Check
# =============================================================================

"""Check EM convergence via relative log-likelihood change."""
function _em_converged(loglik::T, prev_loglik::T, thresh::T; warn::Bool=true) where {T}
    prev_loglik == T(-Inf) && return false
    if loglik < prev_loglik - T(1e-6) * max(one(T), abs(prev_loglik))
        warn && @warn "nowcast_dfm: EM log-likelihood decreased from $(round(prev_loglik; digits=4)) to $(round(loglik; digits=4)); ignoring step for convergence."
        return false
    end
    denom = abs(prev_loglik)
    denom < T(1e-10) && (denom = one(T))
    return abs((loglik - prev_loglik) / denom) < thresh
end

# =============================================================================
# Initial Conditions via PCA
# =============================================================================

"""
    _dfm_init_cond(xNaN, r, p, blocks, nQ, i_idio, idio)

Initialize state-space matrices via PCA on balanced panel.

Uses spline interpolation to fill NaN for initial PCA, then sets up
monthly loadings, quarterly loadings with [1 2 3 2 1] constraint,
and idiosyncratic AR(1) initialization.
"""
function _dfm_init_cond(xNaN::Matrix{T}, r::Int, p::Int, blocks::Matrix{Int},
                        nQ::Int, i_idio::Vector{Int}, idio::Symbol) where {T<:AbstractFloat}
    T_obs, N = size(xNaN)
    nM = N - nQ
    n_blocks = size(blocks, 2)

    # Fill NaN for initial PCA via column mean interpolation
    xBal = copy(xNaN)
    for j in 1:N
        col = xBal[:, j]
        valid = filter(!isnan, col)
        m = isempty(valid) ? zero(T) : mean(valid)
        for i in 1:T_obs
            isnan(col[i]) && (xBal[i, j] = m)
        end
    end

    # PCA for initial factors
    n_factors_total = r * n_blocks
    Xc = xBal .- mean(xBal, dims=1)
    Cx = Xc' * Xc / T_obs
    eig = eigen(Symmetric(Cx), sortby = x -> -x)
    n_eig = min(n_factors_total, length(eig.values))
    F0 = Xc * eig.vectors[:, 1:n_eig]  # T_obs × n_eig
    Lambda0 = eig.vectors[:, 1:n_eig]  # N × n_eig
    # Number of factors actually extractable given N series. The EM M-step MUST use the
    # SAME value (= min(r*n_blocks, N)) or its factor-block indexing diverges from init
    # whenever N < r*n_blocks. Computed once here and mirrored in `_dfm_em_step`.
    n_f = min(n_eig, r * n_blocks)

    # Build state dimension
    # Mariano-Murasawa [1,2,3,2,1] requires 5 factor lags for quarterly variables
    p_eff = nQ > 0 ? max(p, 5) : p
    # State vector: [block_factors (r*n_blocks*p_eff), idio_M (if ar1), idio_Q (5*nQ)]
    n_idio_M = idio == :ar1 ? nM : 0
    n_idio_Q = 5 * nQ  # 5 states for quarterly temporal aggregation
    state_dim = r * n_blocks * p_eff + n_idio_M + n_idio_Q

    # State transition matrix
    A = zeros(T, state_dim, state_dim)

    # Factor VAR: estimate from initial factors
    if n_eig >= 1
        if T_obs > p + 1
            # Simple VAR(p) on initial factors
            Y_f = F0[(p + 1):end, 1:n_f]
            X_f = ones(T, size(Y_f, 1), 1)
            for lag in 1:p
                X_f = hcat(X_f, F0[(p + 1 - lag):(end - lag), 1:n_f])
            end
            rtol_f = T === Float64 ? 1e-10 : Float64(max(T(1e-10), T(100) * eps(T)))
            sv_f = svdvals(Matrix{Float64}(X_f))
            if size(X_f, 1) < size(X_f, 2) || isempty(sv_f) || sv_f[1] == 0.0 ||
               !isfinite(sv_f[1]) || sv_f[end] <= rtol_f * sv_f[1]
                c_f = (size(X_f, 1) < size(X_f, 2) || isempty(sv_f) || sv_f[end] == 0.0) ? Inf : sv_f[1] / sv_f[end]
                throw(SingularSystemError(
                    "nowcast_dfm: initial factor VAR design matrix X_f is rank-deficient or singular";
                    cond=c_f,
                ))
            end
            XtX_f = X_f' * X_f
            B_f = _singular_guard(
                () -> XtX_f \ (X_f' * Y_f),
                XtX_f,
                "nowcast_dfm",
                "initial factor VAR design matrix X_f'X_f is singular",
            )
            for lag in 1:p
                row_start = (lag - 1) * n_f + 1
                row_end = lag * n_f
                A[1:n_f, row_start:row_end] = B_f[(1 + (lag - 1) * n_f + 1):(1 + lag * n_f), :]'
            end
            # Companion form for all lagged factors (p_eff lags for temporal aggregation)
            if p_eff > 1
                A[(n_f + 1):(n_f * p_eff), 1:(n_f * (p_eff - 1))] = Matrix{T}(I, n_f * (p_eff - 1), n_f * (p_eff - 1))
            end
        end
    end

    factor_block_end = n_f * p_eff

    # Idiosyncratic AR(1) for monthly variables
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            # OLS AR(1) on residuals
            n_use = min(n_f, size(F0, 2), size(Lambda0, 2))
            resid_i = xBal[:, i] - F0[:, 1:n_use] * Lambda0[i, 1:n_use]
            if length(resid_i) > 2
                rho = dot(resid_i[2:end], resid_i[1:end-1]) / max(dot(resid_i[1:end-1], resid_i[1:end-1]), T(1e-10))
                A[idx, idx] = clamp(rho, T(-0.99), T(0.99))
            end
        end
    end

    # Quarterly idiosyncratic: 5-state companion for [1 2 3 2 1] aggregation
    for q in 1:nQ
        base = factor_block_end + n_idio_M + (q - 1) * 5
        # Shift register for temporal aggregation
        if base + 4 <= state_dim
            for s in 2:5
                A[base + s, base + s - 1] = one(T)
            end
        end
    end

    # Observation matrix
    C = zeros(T, N, state_dim)

    # Monthly loadings: direct mapping to factors
    for i in 1:nM
        for b in 1:n_blocks
            if blocks[i, b] == 1
                col_start = (b - 1) * r + 1
                col_end = b * r
                if col_end <= n_f
                    C[i, col_start:col_end] = Lambda0[i, col_start:col_end]
                elseif col_start <= n_f
                    C[i, col_start:n_f] = Lambda0[i, col_start:n_f]
                end
            end
        end
        # Idiosyncratic loading
        if idio == :ar1
            C[i, factor_block_end + i] = one(T)
        end
    end

    # Quarterly loadings with [1 2 3 2 1] Mariano-Murasawa temporal aggregation
    mw_weights = T[1, 2, 3, 2, 1]
    for q in 1:nQ
        i = nM + q
        base = factor_block_end + n_idio_M + (q - 1) * 5

        # Factor loadings via temporal aggregation on lagged factor states
        for b in 1:n_blocks
            if blocks[i, b] == 1
                col_start = (b - 1) * r + 1
                col_end = min(b * r, n_f)
                if col_start <= n_f
                    for c in col_start:col_end
                        load = Lambda0[i, c]
                        # Apply [1,2,3,2,1] weights to f_t, f_{t-1}, ..., f_{t-4}
                        for k in 0:4
                            state_idx = k * n_f + c
                            if state_idx <= n_f * p_eff
                                C[i, state_idx] = mw_weights[k + 1] * load
                            end
                        end
                    end
                end
            end
        end

        # Quarterly idiosyncratic with [1 2 3 2 1] weights
        if base + 4 <= state_dim
            C[i, base + 1] = one(T)
            C[i, base + 2] = T(2)
            C[i, base + 3] = T(3)
            C[i, base + 4] = T(2)
            C[i, base + 5] = one(T)
        end
    end

    # State noise covariance
    Q_mat = zeros(T, state_dim, state_dim)
    for i in 1:min(n_f, state_dim)
        Q_mat[i, i] = one(T)
    end
    # Idiosyncratic noise
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            Q_mat[idx, idx] = one(T)
        end
    end
    for q in 1:nQ
        base = factor_block_end + n_idio_M + (q - 1) * 5
        if base + 1 <= state_dim
            Q_mat[base + 1, base + 1] = one(T)
        end
    end

    # Observation noise covariance (diagonal)
    R_mat = Matrix{T}(T(0.5) * I(N))

    # Initial state
    Z_0 = zeros(T, state_dim)
    V_0 = Matrix{T}(I(state_dim))

    return A, C, Q_mat, R_mat, Z_0, V_0
end

# =============================================================================
# EM Step
# =============================================================================

"""
    _dfm_em_step(xNaN, A, C, Q, R, Z_0, V_0, r, p, nQ, i_idio, blocks, idio)

One EM iteration: E-step (Kalman smoother) + M-step (parameter updates).

Returns updated (A, C, Q, R, Z_0, V_0, loglik).
"""
function _dfm_em_step(xNaN::Matrix{T}, A::Matrix{T}, C::Matrix{T},
                      Q::Matrix{T}, R::Matrix{T}, Z_0::Vector{T},
                      V_0::Matrix{T}, r::Int, p::Int, nQ::Int,
                      i_idio::Vector{Int}, blocks::Matrix{Int},
                      idio::Symbol) where {T<:AbstractFloat}
    T_obs, N = size(xNaN)
    nM = N - nQ
    state_dim = size(A, 1)
    n_blocks = size(blocks, 2)
    # Mirror _dfm_init_cond exactly: min(r*n_blocks, N), NOT min(r*n_blocks, state_dim).
    # state_dim ≥ r*n_blocks always, so the old form ignored the N < r*n_blocks case and
    # disagreed with the factor block that init actually built.
    n_f = min(r * n_blocks, N)
    p_eff = nQ > 0 ? max(p, 5) : p

    # E-step: Kalman smoother
    y_t = xNaN'  # N × T_obs
    x_smooth, P_smooth, PP_smooth, loglik = _kalman_smoother_missing(
        y_t, A, C, Q, R, Z_0, V_0)

    # Sufficient statistics
    # EZZ = sum_t E[z_t z_t']  (state × state)
    # EZZ_lag = sum_t E[z_t z_{t-1}']
    EZZ = zeros(T, state_dim, state_dim)
    EZZ_lag = zeros(T, state_dim, state_dim)
    EZZ_prev = zeros(T, state_dim, state_dim)

    for t in 1:T_obs
        EZZ += @view(P_smooth[:, :, t]) + @view(x_smooth[:, t]) * @view(x_smooth[:, t])'
        if t > 1
            EZZ_lag += @view(PP_smooth[:, :, t])
            EZZ_prev += @view(P_smooth[:, :, t - 1]) + @view(x_smooth[:, t - 1]) * @view(x_smooth[:, t - 1])'
        end
    end

    # M-step: Update transition matrix A for factor block (VAR(p) coefficients only)
    if n_f >= 1 && T_obs > 1
        factor_var_end = n_f * p  # VAR(p) uses p lags (not p_eff)
        if factor_var_end <= state_dim
            # Update factor VAR coefficients
            fi = 1:n_f
            fi_var = 1:factor_var_end
            EZZ_lag_f = EZZ_lag[fi, fi_var]
            EZZ_prev_f = EZZ_prev[fi_var, fi_var]
            EZZ_prev_reg = EZZ_prev_f + T(1e-8) * I(length(fi_var))
            A_new_f = _singular_guard(
                () -> EZZ_lag_f / EZZ_prev_reg,
                EZZ_prev_reg,
                "_dfm_em_step",
                "factor VAR covariance matrix EZZ_prev is singular",
            )
            A[fi, fi_var] = A_new_f
        end
    end

    # M-step: Update idiosyncratic AR(1) coefficients
    n_idio_M = idio == :ar1 ? nM : 0
    factor_block_end = n_f * p_eff  # Full factor block includes temporal aggregation lags
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            if idx <= state_dim
                num = EZZ_lag[idx, idx]
                den = EZZ_prev[idx, idx] + T(1e-10)
                A[idx, idx] = clamp(num / den, T(-0.99), T(0.99))
            end
        end
    end

    # M-step: Update factor noise covariance Q
    if n_f >= 1
        fi = 1:n_f
        factor_var_end = n_f * p
        Q_new = (EZZ[fi, fi] - A[fi, 1:factor_var_end] * EZZ_lag[fi, 1:factor_var_end]') / T(T_obs)
        Q_new = (Q_new + Q_new') / T(2)  # Symmetrize
        for i in fi
            Q[i, i] = max(Q_new[i, i], T(1e-6))
        end
        # Off-diagonal
        for i in fi, j in fi
            if i != j
                Q[i, j] = Q_new[i, j]
            end
        end
    end

    # Update idiosyncratic noise in Q
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            if idx <= state_dim
                q_idio = (EZZ[idx, idx] - A[idx, idx]^2 * EZZ_prev[idx, idx]) / T(T_obs)
                Q[idx, idx] = max(q_idio, T(1e-6))
            end
        end
    end
    for q_idx in 1:nQ
        base = factor_block_end + n_idio_M + (q_idx - 1) * 5
        idx = base + 1
        if idx <= state_dim
            Q[idx, idx] = max(EZZ[idx, idx] / T(T_obs), T(1e-6))
        end
    end

    # M-step: Update observation loadings C (per-variable OLS)
    for i in 1:N
        # Find observed time points for variable i
        obs_t = findall(!isnan, xNaN[:, i])
        isempty(obs_t) && continue

        if i <= nM
            # Monthly variable: C[i,:] loads on factor block + idio
            # Determine which states this variable loads on
            load_idx = Int[]
            for b in 1:n_blocks
                if blocks[i, b] == 1
                    append!(load_idx, ((b - 1) * r + 1):min(b * r, n_f))
                end
            end
            if idio == :ar1
                push!(load_idx, factor_block_end + i)
            end
            isempty(load_idx) && continue

            # OLS: C[i, load_idx] = (sum x*z') / (sum z*z')
            xz = zeros(T, length(load_idx))
            zz = zeros(T, length(load_idx), length(load_idx))
            for t in obs_t
                z_t = x_smooth[load_idx, t]
                xz += xNaN[t, i] * z_t
                zz += P_smooth[load_idx, load_idx, t] + z_t * z_t'
            end
            zz_reg = zz + T(1e-8) * I(length(load_idx))
            C[i, load_idx] = _singular_guard(
                () -> zz_reg \ xz,
                zz_reg,
                "_dfm_em_step",
                "monthly loading normal-equation matrix is singular",
            )
        else
            # Quarterly variable: Mariano-Murasawa [1,2,3,2,1] constrained loadings
            # Estimate base loading Lambda_i via OLS on aggregated factor
            mw_w = T[1, 2, 3, 2, 1]
            load_idx = Int[]
            for b in 1:n_blocks
                if blocks[i, b] == 1
                    append!(load_idx, ((b - 1) * r + 1):min(b * r, n_f))
                end
            end
            isempty(load_idx) && continue

            n_load = length(load_idx)
            # Compute aggregated factor: z_agg[c] = sum_k w_k * f_{t-k}[c]
            xz = zeros(T, n_load)
            zz = zeros(T, n_load, n_load)
            for t in obs_t
                # Aggregated smoothed factor mean
                z_agg = zeros(T, n_load)
                for (ci, c) in enumerate(load_idx)
                    for k in 0:4
                        s_idx = k * n_f + c
                        if s_idx <= state_dim
                            z_agg[ci] += mw_w[k + 1] * x_smooth[s_idx, t]
                        end
                    end
                end
                # Aggregated covariance
                P_agg = zeros(T, n_load, n_load)
                for (ci1, c1) in enumerate(load_idx)
                    for (ci2, c2) in enumerate(load_idx)
                        for k1 in 0:4, k2 in 0:4
                            s1 = k1 * n_f + c1
                            s2 = k2 * n_f + c2
                            if s1 <= state_dim && s2 <= state_dim
                                P_agg[ci1, ci2] += mw_w[k1 + 1] * mw_w[k2 + 1] * P_smooth[s1, s2, t]
                            end
                        end
                    end
                end
                xz += xNaN[t, i] * z_agg
                zz += P_agg + z_agg * z_agg'
            end
            zz_reg = zz + T(1e-8) * I(n_load)
            Lambda_i = _singular_guard(
                () -> zz_reg \ xz,
                zz_reg,
                "_dfm_em_step",
                "quarterly loading normal-equation matrix is singular",
            )

            # Write structured loadings: C[i, k*n_f + c] = w_k * Lambda_i[c]
            # First clear old factor loadings
            for k in 0:4
                for (ci, c) in enumerate(load_idx)
                    s_idx = k * n_f + c
                    if s_idx <= state_dim
                        C[i, s_idx] = mw_w[k + 1] * Lambda_i[ci]
                    end
                end
            end
        end
    end

    # M-step: Update observation noise R (diagonal)
    for i in 1:N
        obs_t = findall(!isnan, xNaN[:, i])
        isempty(obs_t) && continue

        sse = zero(T)
        for t in obs_t
            resid = xNaN[t, i] - dot(C[i, :], x_smooth[:, t])
            sse += resid^2 + dot(C[i, :], P_smooth[:, :, t] * C[i, :])
        end
        R[i, i] = max(sse / T(length(obs_t)), T(1e-4))
    end

    # Update initial conditions
    Z_0_new = x_smooth[:, 1]
    V_0_new = P_smooth[:, :, 1]
    V_0_new = (V_0_new + V_0_new') / T(2)
    for i in 1:state_dim
        V_0_new[i, i] = max(V_0_new[i, i], T(1e-6))
    end

    return A, C, Q, R, Z_0_new, V_0_new, loglik
end
