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
- `varnames`: optional variable display names overriding default column labels.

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
                     dates::Union{Nothing,AbstractVector}=nothing,
                     varnames::Union{Nothing,Vector{String}}=nothing)
    return _estimate_nowcast_dfm_core(Y, nM, nQ; r=r, p=p, idio=idio,
                                      blocks=blocks, max_iter=max_iter, tol=tol,
                                      dates=dates, varnames=varnames, strict_init=true)
end

function _estimate_nowcast_dfm_core(Y::AbstractMatrix, nM::Int, nQ::Int;
                     r::Int=2, p::Int=1, idio::Symbol=:ar1,
                     blocks::Union{Matrix{Int},Nothing}=nothing,
                     max_iter::Int=100, tol::Union{Nothing,Real}=nothing,
                     dates::Union{Nothing,AbstractVector}=nothing,
                     varnames::Union{Nothing,Vector{String}}=nothing,
                     strict_init::Bool=true,
                     warn_nonconvergence::Bool=true)
    T_obs, N = size(Y)
    nM >= 1 || throw(ArgumentError("nM must be >= 1, got $nM"))
    nQ >= 0 || throw(ArgumentError("nQ must be >= 0, got $nQ"))
    N == nM + nQ || throw(ArgumentError("nM ($nM) + nQ ($nQ) must equal number of columns ($N)"))
    r >= 1 || throw(ArgumentError("r must be >= 1, got $r"))
    p >= 1 || throw(ArgumentError("p must be >= 1, got $p"))
    T_obs > p + 1 || throw(ArgumentError(
        "Not enough observations (T=$T_obs) for p=$p lags (need T > $(p + 1))"))
    any(isinf, Y) && throw(ArgumentError("Y contains Inf/-Inf values; use NaN for missing observations"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    tol === nothing || (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be finite and > 0, got $tol"))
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
    A, C, Q, R, Z_0, V_0 = _dfm_init_cond(xNaN, r, p, blocks, nQ, i_idio, idio;
                                          strict_init=strict_init)

    # EM iterations (Monotone SQUAREM wrapping exact EM; Varadhan & Roland 2008)
    y_t = xNaN'  # N × T_obs
    n_f = min(r * n_blocks, N)
    p_eff = nQ > 0 ? max(p, 5) : p
    factor_block_end = n_f * p_eff
    prev_loglik = Tf(-Inf)
    loglik = Tf(-Inf)
    n_iter = 0
    converged = false
    warned_dec = false

    for iter in 1:max_iter
        # First exact EM step
        A1, C1, Q1, R1, Z01, V01, _ = _dfm_em_step(
            xNaN, A, C, Q, R, Z_0, V_0, r, p, nQ, i_idio, blocks, idio)

        if iter == 1 || max_iter <= 2
            A, C, Q, R, Z_0, V_0 = A1, C1, Q1, R1, Z01, V01
            _, _, _, _, loglik_new = _kalman_filter_missing(y_t, A, C, Q, R, Z_0, V_0)
        else
            # Second exact EM step + monotone SQUAREM extrapolation on free parameters
            A2, C2, Q2, R2, Z02, V02, ll1 = _dfm_em_step(
                xNaN, A1, C1, Q1, R1, Z01, V01, r, p, nQ, i_idio, blocks, idio)
            p0 = _dfm_pack_params(A, C, Q, R, n_f, p, nM, nQ, factor_block_end, n_blocks, r, blocks, idio)
            p1 = _dfm_pack_params(A1, C1, Q1, R1, n_f, p, nM, nQ, factor_block_end, n_blocks, r, blocks, idio)
            p2 = _dfm_pack_params(A2, C2, Q2, R2, n_f, p, nM, nQ, factor_block_end, n_blocks, r, blocks, idio)
            rv = p1 .- p0
            vv = (p2 .- p1) .- rv
            nr = norm(rv)
            nv = norm(vv)

            accepted = false
            loglik_new = Tf(-Inf)
            if isfinite(nr) && isfinite(nv) && nv > Tf(1e-12) && nr > Tf(1e-12)
                alpha = -clamp(nr / nv, one(Tf), Tf(25))
                for _ in 1:2
                    p_sq = p0 .- (Tf(2) * alpha) .* rv .+ (alpha * alpha) .* vv
                    if all(isfinite, p_sq)
                        A_sq, C_sq, Q_sq, R_sq = copy(A2), copy(C2), copy(Q2), copy(R2)
                        _dfm_unpack_params!(A_sq, C_sq, Q_sq, R_sq, p_sq,
                                            n_f, p, nM, nQ, factor_block_end, n_blocks, r, blocks, idio)
                        _, _, _, _, ll_pre = _kalman_filter_missing(y_t, A_sq, C_sq, Q_sq, R_sq, Z02, V02)
                        if isfinite(ll_pre) && ll_pre >= ll1 - Tf(5)
                            A_st, C_st, Q_st, R_st, Z0_st, V0_st, _ = _dfm_em_step(
                                xNaN, A_sq, C_sq, Q_sq, R_sq, Z02, V02, r, p, nQ, i_idio, blocks, idio)
                            _, _, _, _, ll_st = _kalman_filter_missing(
                                y_t, A_st, C_st, Q_st, R_st, Z0_st, V0_st)
                            if isfinite(ll_st) && ll_st >= max(ll1, prev_loglik)
                                A, C, Q, R, Z_0, V_0 = A_st, C_st, Q_st, R_st, Z0_st, V0_st
                                loglik_new = ll_st
                                accepted = true
                                break
                            end
                        end
                    end
                    alpha = Tf(0.5) * (alpha - one(Tf))
                end
            end
            if !accepted
                A, C, Q, R, Z_0, V_0 = A2, C2, Q2, R2, Z02, V02
                _, _, _, _, loglik_new = _kalman_filter_missing(y_t, A, C, Q, R, Z_0, V_0)
            end
        end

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
    x_smooth, _, _, loglik_final = _kalman_smoother_missing(y_t, A, C, Q, R, Z_0, V_0)
    isfinite(loglik_final) && (loglik = loglik_final)

    # Extract contemporaneous smoothed factors across all blocks (T_obs × n_f)
    F = Matrix{Tf}(x_smooth[1:min(n_f, state_dim), :]')  # T_obs × n_f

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

    dts = _coerce_model_dates(dates; len=T_obs)
    vns = varnames === nothing ? nothing : (length(varnames) == N ? Vector{String}(varnames) :
          throw(ArgumentError("varnames length ($(length(varnames))) must match N ($N)")))
    (converged || !warn_nonconvergence) ||
        _warn_nonconvergence("nowcast_dfm", n_iter, max_iter; metric=loglik)
    NowcastDFM{Tf}(X_sm, F, C, A, Q, R, Mx, Wx, Z_0, V_0,
                   r, p, blocks, loglik, n_iter, nM, nQ, idio, Ymat,
                   converged, n_iter, dts, vns)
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
                        nQ::Int, i_idio::Vector{Int}, idio::Symbol;
                        strict_init::Bool=true) where {T<:AbstractFloat}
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

    # Number of factors actually extractable given N series. The EM M-step MUST use the
    # SAME value (= min(r*n_blocks, N)) or its factor-block indexing diverges from init
    # whenever N < r*n_blocks. Computed once here and mirrored in `_dfm_em_step`.
    n_factors_total = r * n_blocks
    n_f = min(n_factors_total, N)
    n_eig = n_f

    # Initial factor extraction (Bańbura & Modugno 2014 Appendix B):
    # - single block: PCA on monthly variables when nM >= n_f (avoids 67%-zero quarterly attenuation)
    # - multi-block: sequential block-residual PCA per block
    F0 = zeros(T, T_obs, n_f)
    if n_f >= 1
        if n_blocks == 1
            use_cols = (nM >= n_f && nM > 0) ? collect(1:nM) : collect(1:N)
            Xc = xBal[:, use_cols] .- mean(xBal[:, use_cols], dims=1)
            Cx = Xc' * Xc / T_obs
            eig = eigen(Symmetric(Cx), sortby = x -> -x)
            k_take = min(n_f, length(eig.values))
            F0[:, 1:k_take] = Xc * eig.vectors[:, 1:k_take]
        else
            X_res = xBal .- mean(xBal, dims=1)
            for b in 1:n_blocks
                f_start = (b - 1) * r + 1
                f_end = min(b * r, n_f)
                f_start > f_end && continue
                rb = f_end - f_start + 1
                b_cols_m = [i for i in 1:nM if blocks[i, b] == 1]
                b_cols = length(b_cols_m) >= rb ? b_cols_m : [i for i in 1:N if blocks[i, b] == 1]
                if length(b_cols) < rb
                    b_cols = collect(1:N)
                end
                Xb = X_res[:, b_cols]
                eig_b = eigen(Symmetric(Xb' * Xb / T_obs), sortby = x -> -x)
                kb = min(rb, length(eig_b.values))
                Fb = Xb * eig_b.vectors[:, 1:kb]
                F0[:, f_start:(f_start + kb - 1)] = Fb
                FtF = Fb' * Fb + T(1e-8) * I(kb)
                for i in 1:N
                    if blocks[i, b] == 1
                        coef = FtF \ (Fb' * X_res[:, i])
                        X_res[:, i] .-= Fb * coef
                    end
                end
            end
        end
    end

    # Build state dimension
    # Mariano-Murasawa [1,2,3,2,1] requires 5 factor lags for quarterly variables
    p_eff = nQ > 0 ? max(p, 5) : p
    # State vector: [block_factors (r*n_blocks*p_eff), idio_M (if ar1), idio_Q (5*nQ)]
    n_idio_M = idio == :ar1 ? nM : 0
    n_idio_Q = 5 * nQ  # 5 states for quarterly temporal aggregation
    state_dim = r * n_blocks * p_eff + n_idio_M + n_idio_Q

    # State transition and noise matrices
    A = zeros(T, state_dim, state_dim)
    Q_mat = zeros(T, state_dim, state_dim)

    # Factor VAR: estimate block-diagonally from initial factors and whiten each block so
    # Q_f = I (eliminates unidentified factor-scale drift in EM)
    if n_eig >= 1
        if T_obs > p + 1
            if n_blocks == 1
                # Single-block VAR(p) on initial factors with full rank check (DIAG-04)
                Y_f = F0[(p + 1):end, 1:n_f]
                X_f = ones(T, size(Y_f, 1), 1)
                for lag in 1:p
                    X_f = hcat(X_f, F0[(p + 1 - lag):(end - lag), 1:n_f])
                end
                rtol_f = T === Float64 ? 1e-10 : Float64(max(T(1e-10), T(100) * eps(T)))
                sv_f = svdvals(Matrix{Float64}(X_f))
                singular_f = size(X_f, 1) < size(X_f, 2) || isempty(sv_f) || sv_f[1] == 0.0 ||
                             !isfinite(sv_f[1]) || sv_f[end] <= rtol_f * sv_f[1]
                B_f = if singular_f
                    if strict_init
                        c_f = (size(X_f, 1) < size(X_f, 2) || isempty(sv_f) || sv_f[end] == 0.0) ? Inf : sv_f[1] / sv_f[end]
                        throw(SingularSystemError(
                            "nowcast_dfm: initial factor VAR design matrix X_f is rank-deficient or singular";
                            cond=c_f,
                        ))
                    end
                    (X_f' * X_f + T(1e-4) * I(size(X_f, 2))) \ (X_f' * Y_f)
                else
                    XtX_f = X_f' * X_f
                    _singular_guard(
                        () -> XtX_f \ (X_f' * Y_f),
                        XtX_f,
                        "nowcast_dfm",
                        "initial factor VAR design matrix X_f'X_f is singular",
                    )
                end
                # Whiten F0 so factor VAR innovation covariance is exactly I_{n_f}
                res_f = Y_f - X_f * B_f
                Q_f0 = (res_f' * res_f) / T(size(res_f, 1))
                Q_f0 = T(0.5) * (Q_f0 + Q_f0')
                ev_f = eigen(Symmetric(Q_f0))
                ev_scales = if strict_init
                    one(T) ./ sqrt.(max.(ev_f.values, T(1e-4)))
                else
                    T[v > T(1e-10) ? one(T) / sqrt(max(v, T(1e-4))) : one(T) for v in ev_f.values]
                end
                W_f = ev_f.vectors * Diagonal(ev_scales) * ev_f.vectors'
                F0[:, 1:n_f] = F0[:, 1:n_f] * W_f

                Y_fw = F0[(p + 1):end, 1:n_f]
                X_fw = hcat([F0[(p + 1 - lag):(end - lag), 1:n_f] for lag in 1:p]...)
                B_fw = (X_fw' * X_fw + T(1e-8) * I(size(X_fw, 2))) \ (X_fw' * Y_fw)
                for lag in 1:p
                    row_start = (lag - 1) * n_f + 1
                    row_end = lag * n_f
                    A[1:n_f, row_start:row_end] = B_fw[((lag - 1) * n_f + 1):(lag * n_f), :]'
                end
            else
                # Multi-block: whiten and estimate each block's VAR(p) independently (block-diagonal A)
                for b in 1:n_blocks
                    f_start = (b - 1) * r + 1
                    f_end = min(b * r, n_f)
                    f_start > f_end && continue
                    fb = collect(f_start:f_end)
                    rb = length(fb)
                    Y_fb = F0[(p + 1):end, fb]
                    X_fb = hcat([F0[(p + 1 - lag):(end - lag), fb] for lag in 1:p]...)
                    B_fb = try
                        (X_fb' * X_fb + T(1e-8) * I(size(X_fb, 2))) \ (X_fb' * Y_fb)
                    catch _err
                        _is_numerical_fallback_error(_err) || rethrow(_err)
                        zeros(T, size(X_fb, 2), rb)
                    end
                    res_fb = Y_fb - X_fb * B_fb
                    Q_fb = (res_fb' * res_fb) / T(size(res_fb, 1))
                    Q_fb = T(0.5) * (Q_fb + Q_fb')
                    ev_fb = eigen(Symmetric(Q_fb))
                    W_fb = ev_fb.vectors * Diagonal(one(T) ./ sqrt.(max.(ev_fb.values, T(1e-4)))) * ev_fb.vectors'
                    F0[:, fb] = F0[:, fb] * W_fb

                    Y_fb2 = F0[(p + 1):end, fb]
                    X_fb2 = hcat([F0[(p + 1 - lag):(end - lag), fb] for lag in 1:p]...)
                    B_fb2 = try
                        (X_fb2' * X_fb2 + T(1e-8) * I(size(X_fb2, 2))) \ (X_fb2' * Y_fb2)
                    catch _err
                        _is_numerical_fallback_error(_err) || rethrow(_err)
                        zeros(T, size(X_fb2, 2), rb)
                    end
                    for lag in 1:p
                        lag_cols = ((lag - 1) * n_f) .+ fb
                        b_rows = ((lag - 1) * rb + 1):(lag * rb)
                        A[fb, lag_cols] = B_fb2[b_rows, :]'
                    end
                end
            end
            # Companion form for all lagged factors (p_eff lags for temporal aggregation)
            if p_eff > 1
                A[(n_f + 1):(n_f * p_eff), 1:(n_f * (p_eff - 1))] = Matrix{T}(I, n_f * (p_eff - 1), n_f * (p_eff - 1))
            end
        end
    end

    for i in 1:min(n_f, state_dim)
        Q_mat[i, i] = one(T)
    end

    factor_block_end = n_f * p_eff
    mw_weights = T[1, 2, 3, 2, 1] ./ T(3)

    # Observation matrix
    C = zeros(T, N, state_dim)

    # Monthly loadings (OLS on assigned block factors) + idiosyncratic AR(1) initialization
    for i in 1:nM
        load_idx = Int[]
        for b in 1:n_blocks
            if blocks[i, b] == 1
                col_start = (b - 1) * r + 1
                col_end = min(b * r, n_f)
                col_start <= col_end && append!(load_idx, col_start:col_end)
            end
        end
        obs_t = findall(!isnan, xNaN[:, i])
        if !isempty(load_idx) && !isempty(obs_t)
            Z_m = F0[obs_t, load_idx]
            lam_m = (Z_m' * Z_m + T(1e-6) * I(length(load_idx))) \ (Z_m' * xNaN[obs_t, i])
            C[i, load_idx] = lam_m
            if idio == :ar1
                idx = factor_block_end + i
                if idx <= state_dim
                    C[i, idx] = one(T)
                    resid_i = xNaN[obs_t, i] - Z_m * lam_m
                    if length(resid_i) > 2
                        rho = dot(resid_i[2:end], resid_i[1:end-1]) / max(dot(resid_i[1:end-1], resid_i[1:end-1]), T(1e-10))
                        rho_c = clamp(rho, T(-0.95), T(0.95))
                        A[idx, idx] = rho_c
                        e_innov = resid_i[2:end] .- rho_c .* resid_i[1:end-1]
                        Q_mat[idx, idx] = max(mean(abs2, e_innov), T(1e-4))
                    else
                        Q_mat[idx, idx] = T(0.5)
                    end
                end
            end
        elseif idio == :ar1
            idx = factor_block_end + i
            if idx <= state_dim
                C[i, idx] = one(T)
                Q_mat[idx, idx] = T(0.5)
            end
        end
    end

    # Quarterly loadings: OLS on Mariano-Murasawa [1, 2, 3, 2, 1]/3 aggregated initial factors
    # (Bańbura & Modugno 2014 Appendix B) + 5-state quarterly idiosyncratic companion
    for q in 1:nQ
        i = nM + q
        base = factor_block_end + n_idio_M + (q - 1) * 5
        if base + 1 <= state_dim && idio == :ar1
            A[base + 1, base + 1] = T(0.3)
        end
        if base + 5 <= state_dim
            for s in 2:5
                A[base + s, base + s - 1] = one(T)
            end
        end

        load_idx = Int[]
        for b in 1:n_blocks
            if blocks[i, b] == 1
                col_start = (b - 1) * r + 1
                col_end = min(b * r, n_f)
                col_start <= col_end && append!(load_idx, col_start:col_end)
            end
        end
        obs_t = filter(t -> t >= 5 && !isnan(xNaN[t, i]), 1:T_obs)
        if !isempty(load_idx) && length(obs_t) >= length(load_idx)
            n_load = length(load_idx)
            Z_agg = zeros(T, length(obs_t), n_load)
            for (s, t) in enumerate(obs_t), (ci, c) in enumerate(load_idx), k in 0:4
                Z_agg[s, ci] += mw_weights[k + 1] * F0[t - k, c]
            end
            lam_q = (Z_agg' * Z_agg + T(1e-6) * I(n_load)) \ (Z_agg' * xNaN[obs_t, i])
            for k in 0:4, (ci, c) in enumerate(load_idx)
                state_idx = k * n_f + c
                if state_idx <= n_f * p_eff
                    C[i, state_idx] = mw_weights[k + 1] * lam_q[ci]
                end
            end
            res_q = xNaN[obs_t, i] - Z_agg * lam_q
            if base + 1 <= state_dim
                Q_mat[base + 1, base + 1] = max(mean(abs2, res_q) / sum(abs2, mw_weights), T(1e-4))
            end
        else
            if base + 1 <= state_dim
                Q_mat[base + 1, base + 1] = T(0.5)
            end
        end

        # Quarterly idiosyncratic with normalized [1, 2, 3, 2, 1] / 3 weights
        if base + 5 <= state_dim
            for k in 0:4
                C[i, base + k + 1] = mw_weights[k + 1]
            end
        end
    end

    # Observation noise covariance (diagonal; fixed tiny ridge when idiosyncratic state absorbs noise)
    R_mat = zeros(T, N, N)
    for i in 1:nM
        R_mat[i, i] = idio == :ar1 ? T(1e-4) : T(0.5)
    end
    for i in (nM + 1):N
        R_mat[i, i] = T(1e-4)
    end

    # Initial state (zero mean for standardized observables; kept fixed in EM to prevent t=1 divergence)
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

    # E-step: exact Shumway-Stoffer Kalman smoother (t = 0..T_obs)
    y_t = xNaN'  # N × T_obs
    x_smooth, P_smooth, PP_smooth, x0_smooth, P0_smooth, loglik = _kalman_smoother_missing_em(
        y_t, A, C, Q, R, Z_0, V_0)

    A_new = copy(A)
    C_new = copy(C)
    Q_new_mat = copy(Q)
    R_new = copy(R)

    # Exact aligned sufficient statistics over all transition steps t = 1..T_obs:
    #   EZZ_curr = sum_{t=1}^T E[z_t z_t']
    #   EZZ_lag  = sum_{t=1}^T E[z_t z_{t-1}']
    #   EZZ_prev = sum_{t=1}^T E[z_{t-1} z_{t-1}']
    EZZ_curr = zeros(T, state_dim, state_dim)
    EZZ_lag = zeros(T, state_dim, state_dim)
    EZZ_prev = P0_smooth + x0_smooth * x0_smooth'

    for t in 1:T_obs
        xt = @view(x_smooth[:, t])
        EZZ_curr += @view(P_smooth[:, :, t]) + xt * xt'
        EZZ_lag += @view(PP_smooth[:, :, t])
        if t < T_obs
            EZZ_prev += @view(P_smooth[:, :, t]) + xt * xt'
        end
    end

    # M-step: Block-diagonal update of factor VAR transition A; keep Q_f = I for scale
    # identification (prevents unidentified scale drift against fixed initial covariance V_0)
    if n_f >= 1 && T_obs >= 1
        factor_var_end = n_f * p
        if factor_var_end <= state_dim
            A_new[1:n_f, 1:factor_var_end] .= zero(T)
            Q_new_mat[1:n_f, 1:n_f] .= zero(T)
            for b in 1:n_blocks
                f_start = (b - 1) * r + 1
                f_end = min(b * r, n_f)
                f_start > f_end && continue
                fb = collect(f_start:f_end)
                fb_lags = Int[(lag - 1) * n_f + c for lag in 1:p for c in fb]
                EZZ_lag_b = EZZ_lag[fb, fb_lags]
                EZZ_prev_b = EZZ_prev[fb_lags, fb_lags]
                EZZ_prev_reg = EZZ_prev_b + T(1e-10) * I(length(fb_lags))
                A_b = _singular_guard(
                    () -> EZZ_lag_b / EZZ_prev_reg,
                    EZZ_prev_reg,
                    "_dfm_em_step",
                    "factor VAR covariance matrix EZZ_prev is singular",
                )
                A_new[fb, fb_lags] = A_b
                for idx in fb
                    Q_new_mat[idx, idx] = one(T)
                end
            end
        end
    end

    # M-step: Update monthly and quarterly idiosyncratic AR(1) coefficients and innovation variances
    n_idio_M = idio == :ar1 ? nM : 0
    factor_block_end = n_f * p_eff
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            if idx <= state_dim
                rho_m = clamp(EZZ_lag[idx, idx] / max(EZZ_prev[idx, idx], T(1e-10)), T(-0.99), T(0.99))
                A_new[idx, idx] = rho_m
                q_idio = (EZZ_curr[idx, idx] - T(2) * rho_m * EZZ_lag[idx, idx] +
                          rho_m^2 * EZZ_prev[idx, idx]) / T(T_obs)
                Q_new_mat[idx, idx] = max(q_idio, T(1e-6))
            end
        end
    end
    for q_idx in 1:nQ
        base = factor_block_end + n_idio_M + (q_idx - 1) * 5
        idx = base + 1
        if idx <= state_dim
            if idio == :ar1
                rho_q = clamp(EZZ_lag[idx, idx] / max(EZZ_prev[idx, idx], T(1e-10)), T(-0.99), T(0.99))
                A_new[idx, idx] = rho_q
                q_val = (EZZ_curr[idx, idx] - T(2) * rho_q * EZZ_lag[idx, idx] +
                         rho_q^2 * EZZ_prev[idx, idx]) / T(T_obs)
                Q_new_mat[idx, idx] = max(q_val, T(1e-6))
            else
                A_new[idx, idx] = zero(T)
                Q_new_mat[idx, idx] = max(EZZ_curr[idx, idx] / T(T_obs), T(1e-6))
            end
        end
    end

    # M-step: Update observation loadings C (keeping idiosyncratic loadings fixed at identified values)
    mw_w = T[1, 2, 3, 2, 1] ./ T(3)
    for i in 1:N
        obs_t = findall(!isnan, xNaN[:, i])
        isempty(obs_t) && continue

        if i <= nM
            # Monthly variable: load on assigned factor block(s); keep idio loading fixed at 1.0 under :ar1
            load_idx = Int[]
            for b in 1:n_blocks
                if blocks[i, b] == 1
                    append!(load_idx, ((b - 1) * r + 1):min(b * r, n_f))
                end
            end
            isempty(load_idx) && continue

            idio_idx = factor_block_end + i
            xz = zeros(T, length(load_idx))
            zz = zeros(T, length(load_idx), length(load_idx))
            for t in obs_t
                z_t = @view(x_smooth[load_idx, t])
                xz += xNaN[t, i] * z_t
                if idio == :ar1 && idio_idx <= state_dim
                    xz -= @view(P_smooth[load_idx, idio_idx, t]) + z_t * x_smooth[idio_idx, t]
                end
                zz += @view(P_smooth[load_idx, load_idx, t]) + z_t * z_t'
            end
            zz_reg = zz + T(1e-8) * I(length(load_idx))
            C_new[i, load_idx] = _singular_guard(
                () -> zz_reg \ xz,
                zz_reg,
                "_dfm_em_step",
                "monthly loading normal-equation matrix is singular",
            )
            if idio == :ar1 && idio_idx <= state_dim
                C_new[i, idio_idx] = one(T)
            end
        else
            # Quarterly variable: normalized Mariano-Murasawa [1, 2, 3, 2, 1]/3 constrained loadings
            q_idx = i - nM
            base = factor_block_end + n_idio_M + (q_idx - 1) * 5
            load_idx = Int[]
            for b in 1:n_blocks
                if blocks[i, b] == 1
                    append!(load_idx, ((b - 1) * r + 1):min(b * r, n_f))
                end
            end
            isempty(load_idx) && continue

            n_load = length(load_idx)
            xz = zeros(T, n_load)
            zz = zeros(T, n_load, n_load)
            has_q_idio = base + 5 <= state_dim
            for t in obs_t
                z_agg = zeros(T, n_load)
                for (ci, c) in enumerate(load_idx)
                    for k in 0:4
                        s_idx = k * n_f + c
                        if s_idx <= state_dim
                            z_agg[ci] += mw_w[k + 1] * x_smooth[s_idx, t]
                        end
                    end
                end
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
                # Subtract E[z_agg_t * e_{q,t}^Q | Y] where e_{q,t}^Q = sum_{k=0}^4 w_k e_{q,t-k}
                if has_q_idio
                    e_q_mean = zero(T)
                    for k2 in 0:4
                        e_q_mean += mw_w[k2 + 1] * x_smooth[base + k2 + 1, t]
                    end
                    cov_ze = zeros(T, n_load)
                    for (ci, c) in enumerate(load_idx)
                        acc = zero(T)
                        for k1 in 0:4
                            s1 = k1 * n_f + c
                            s1 > state_dim && continue
                            w1 = mw_w[k1 + 1]
                            for k2 in 0:4
                                acc += w1 * mw_w[k2 + 1] * P_smooth[s1, base + k2 + 1, t]
                            end
                        end
                        cov_ze[ci] = acc
                    end
                    xz -= cov_ze + z_agg * e_q_mean
                end
                zz += P_agg + z_agg * z_agg'
            end
            zz_reg = zz + T(1e-8) * I(n_load)
            Lambda_i = _singular_guard(
                () -> zz_reg \ xz,
                zz_reg,
                "_dfm_em_step",
                "quarterly loading normal-equation matrix is singular",
            )

            for k in 0:4
                for (ci, c) in enumerate(load_idx)
                    s_idx = k * n_f + c
                    if s_idx <= state_dim
                        C_new[i, s_idx] = mw_w[k + 1] * Lambda_i[ci]
                    end
                end
            end
            if has_q_idio
                for k in 0:4
                    C_new[i, base + k + 1] = mw_w[k + 1]
                end
            end
        end
    end

    # M-step: Update observation noise R (diagonal) for IID monthly series; keep tiny ridge
    # fixed when the idiosyncratic state component already absorbs observation noise.
    for i in 1:N
        if i <= nM && idio == :iid
            obs_t = findall(!isnan, xNaN[:, i])
            isempty(obs_t) && continue
            ci_vec = C_new[i, :]
            sse = zero(T)
            for t in obs_t
                resid = xNaN[t, i] - dot(ci_vec, @view(x_smooth[:, t]))
                sse += resid^2 + dot(ci_vec, @view(P_smooth[:, :, t]) * ci_vec)
            end
            R_new[i, i] = max(sse / T(length(obs_t)), T(1e-4))
        else
            R_new[i, i] = T(1e-4)
        end
    end

    # Keep initial prior (Z_0, V_0) fixed for standardized zero-mean states (updating Z_0
    # freely against fixed V_0 = I causes an unbounded t=1 ridge |Z_0| -> ∞, rho_e -> 0)
    Z_0_new = copy(Z_0)
    V_0_new = copy(V_0)

    # Collapsed-e ECME candidate for loadings C (and consistent monthly AR(1) rho/q):
    # overcomes the O(R/Q) loading freeze when R = 1e-4 << Q_idio, accepting strictly iff
    # observed-data log-likelihood beats the standard EM update (guaranteed monotonicity).
    if idio == :ar1 || nQ > 0
        C_coll = copy(C_new)
        A_coll = copy(A_new)
        Q_coll = copy(Q_new_mat)
        for i in 1:N
            obs_t = findall(!isnan, xNaN[:, i])
            isempty(obs_t) && continue
            load_idx = Int[]
            for b in 1:n_blocks
                if blocks[i, b] == 1
                    col_start = (b - 1) * r + 1
                    col_end = min(b * r, n_f)
                    col_start <= col_end && append!(load_idx, col_start:col_end)
                end
            end
            isempty(load_idx) && continue
            nl = length(load_idx)

            if i <= nM && idio == :ar1 && (factor_block_end + i) <= state_dim
                idx = factor_block_end + i
                rho = A_new[idx, idx]
                w_gap = max(one(T) - rho * rho, T(1e-4))
                obs_set = Set(obs_t)
                zz = zeros(T, nl, nl)
                xz = zeros(T, nl)
                for t in obs_t
                    zt = @view(x_smooth[load_idx, t])
                    Mtt = @view(P_smooth[load_idx, load_idx, t]) + zt * zt'
                    if t > 1 && (t - 1) in obs_set
                        zt1 = @view(x_smooth[load_idx, t - 1])
                        Mt1t1 = @view(P_smooth[load_idx, load_idx, t - 1]) + zt1 * zt1'
                        Mtt1 = @view(PP_smooth[load_idx, load_idx, t])
                        ztilde = zt .- rho .* zt1
                        xtilde = xNaN[t, i] - rho * xNaN[t - 1, i]
                        zz .+= Mtt .- rho .* (Mtt1 .+ Mtt1') .+ (rho * rho) .* Mt1t1
                        xz .+= xtilde .* ztilde
                    else
                        zz .+= w_gap .* Mtt
                        xz .+= (w_gap * xNaN[t, i]) .* zt
                    end
                end
                lam_i = (zz + T(1e-8) * I(nl)) \ xz
                C_coll[i, load_idx] = lam_i
                C_coll[i, idx] = one(T)

                s_11 = zero(T); s_10 = zero(T); s_00 = zero(T); n_pairs = 0
                for t in obs_t
                    if t > 1 && (t - 1) in obs_set
                        zt = @view(x_smooth[load_idx, t])
                        zt1 = @view(x_smooth[load_idx, t - 1])
                        Mtt = @view(P_smooth[load_idx, load_idx, t]) + zt * zt'
                        Mt1t1 = @view(P_smooth[load_idx, load_idx, t - 1]) + zt1 * zt1'
                        Mtt1 = @view(PP_smooth[load_idx, load_idx, t])
                        xt = xNaN[t, i]; xt1 = xNaN[t - 1, i]
                        s_11 += xt * xt - T(2) * xt * dot(lam_i, zt) + dot(lam_i, Mtt * lam_i)
                        s_00 += xt1 * xt1 - T(2) * xt1 * dot(lam_i, zt1) + dot(lam_i, Mt1t1 * lam_i)
                        s_10 += xt * xt1 - xt * dot(lam_i, zt1) - xt1 * dot(lam_i, zt) + dot(lam_i, Mtt1 * lam_i)
                        n_pairs += 1
                    end
                end
                if n_pairs >= 2 && s_00 > T(1e-10)
                    rho_c = clamp(s_10 / s_00, T(-0.99), T(0.99))
                    q_c = max((s_11 - T(2) * rho_c * s_10 + rho_c * rho_c * s_00) / T(n_pairs), T(1e-6))
                    A_coll[idx, idx] = rho_c
                    Q_coll[idx, idx] = q_c
                end
            elseif i > nM
                q_idx = i - nM
                base = factor_block_end + n_idio_M + (q_idx - 1) * 5
                zz = zeros(T, nl, nl)
                xz = zeros(T, nl)
                for t in obs_t
                    z_agg = zeros(T, nl)
                    for (ci, c) in enumerate(load_idx), k in 0:4
                        s_idx = k * n_f + c
                        s_idx <= state_dim && (z_agg[ci] += mw_w[k + 1] * x_smooth[s_idx, t])
                    end
                    P_agg = zeros(T, nl, nl)
                    for (ci1, c1) in enumerate(load_idx), (ci2, c2) in enumerate(load_idx), k1 in 0:4, k2 in 0:4
                        s1 = k1 * n_f + c1; s2 = k2 * n_f + c2
                        if s1 <= state_dim && s2 <= state_dim
                            P_agg[ci1, ci2] += mw_w[k1 + 1] * mw_w[k2 + 1] * P_smooth[s1, s2, t]
                        end
                    end
                    xz .+= xNaN[t, i] .* z_agg
                    zz .+= P_agg .+ z_agg * z_agg'
                end
                lam_q = (zz + T(1e-8) * I(nl)) \ xz
                for k in 0:4, (ci, c) in enumerate(load_idx)
                    s_idx = k * n_f + c
                    s_idx <= state_dim && (C_coll[i, s_idx] = mw_w[k + 1] * lam_q[ci])
                end
                if base + 5 <= state_dim
                    for k in 0:4
                        C_coll[i, base + k + 1] = mw_w[k + 1]
                    end
                end
            end
        end

        _, _, _, _, ll_coll = _kalman_filter_missing(y_t, A_coll, C_coll, Q_coll, R_new, Z_0_new, V_0_new)
        _, _, _, _, ll_std = _kalman_filter_missing(y_t, A_new, C_new, Q_new_mat, R_new, Z_0_new, V_0_new)
        if isfinite(ll_coll) && ll_coll >= max(ll_std, loglik)
            return A_coll, C_coll, Q_coll, R_new, Z_0_new, V_0_new, loglik
        end
    end

    return A_new, C_new, Q_new_mat, R_new, Z_0_new, V_0_new, loglik
end

# =============================================================================
# SQUAREM Parameter Packing Helpers (unconstrained transforms for feasible steps)
# =============================================================================

function _dfm_pack_params(A::Matrix{T}, C::Matrix{T}, Q::Matrix{T}, R::Matrix{T},
                          n_f::Int, p::Int, nM::Int, nQ::Int, factor_block_end::Int,
                          n_blocks::Int, r::Int, blocks::Matrix{Int},
                          idio::Symbol) where {T<:AbstractFloat}
    state_dim = size(A, 1)
    v = T[]
    if n_f >= 1 && n_f * p <= state_dim
        for b in 1:n_blocks
            f_start = (b - 1) * r + 1
            f_end = min(b * r, n_f)
            f_start > f_end && continue
            fb = f_start:f_end
            for lag in 1:p, c in fb, row in fb
                push!(v, A[row, (lag - 1) * n_f + c])
            end
        end
    end
    n_idio_M = idio == :ar1 ? nM : 0
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            idx <= state_dim || continue
            push!(v, atanh(clamp(A[idx, idx], T(-0.99), T(0.99))))
            push!(v, log(max(Q[idx, idx], T(1e-6))))
        end
    else
        for i in 1:nM
            push!(v, log(max(R[i, i], T(1e-4))))
        end
    end
    for q in 1:nQ
        idx = factor_block_end + n_idio_M + (q - 1) * 5 + 1
        idx <= state_dim || continue
        if idio == :ar1
            push!(v, atanh(clamp(A[idx, idx], T(-0.99), T(0.99))))
        end
        push!(v, log(max(Q[idx, idx], T(1e-6))))
    end
    for i in 1:nM
        for b in 1:n_blocks
            if blocks[i, b] == 1
                for c in ((b - 1) * r + 1):min(b * r, n_f)
                    c <= state_dim && push!(v, C[i, c])
                end
            end
        end
    end
    for q in 1:nQ
        i = nM + q
        for b in 1:n_blocks
            if blocks[i, b] == 1
                for c in ((b - 1) * r + 1):min(b * r, n_f)
                    c <= state_dim && push!(v, C[i, c] * T(3))
                end
            end
        end
    end
    return v
end

function _dfm_unpack_params!(A::Matrix{T}, C::Matrix{T}, Q::Matrix{T}, R::Matrix{T},
                             v::Vector{T}, n_f::Int, p::Int, nM::Int, nQ::Int,
                             factor_block_end::Int, n_blocks::Int, r::Int,
                             blocks::Matrix{Int}, idio::Symbol) where {T<:AbstractFloat}
    state_dim = size(A, 1)
    k = 0
    if n_f >= 1 && n_f * p <= state_dim
        for b in 1:n_blocks
            f_start = (b - 1) * r + 1
            f_end = min(b * r, n_f)
            f_start > f_end && continue
            fb = f_start:f_end
            for lag in 1:p, c in fb, row in fb
                k += 1
                A[row, (lag - 1) * n_f + c] = v[k]
            end
        end
    end
    n_idio_M = idio == :ar1 ? nM : 0
    if idio == :ar1
        for i in 1:nM
            idx = factor_block_end + i
            idx <= state_dim || continue
            k += 1
            A[idx, idx] = clamp(tanh(v[k]), T(-0.99), T(0.99))
            k += 1
            Q[idx, idx] = clamp(exp(v[k]), T(1e-6), T(1e4))
        end
    else
        for i in 1:nM
            k += 1
            R[i, i] = clamp(exp(v[k]), T(1e-4), T(1e4))
        end
    end
    for q in 1:nQ
        idx = factor_block_end + n_idio_M + (q - 1) * 5 + 1
        idx <= state_dim || continue
        if idio == :ar1
            k += 1
            A[idx, idx] = clamp(tanh(v[k]), T(-0.99), T(0.99))
        end
        k += 1
        Q[idx, idx] = clamp(exp(v[k]), T(1e-6), T(1e4))
    end
    mw_w = T[1, 2, 3, 2, 1] ./ T(3)
    for i in 1:nM
        for b in 1:n_blocks
            if blocks[i, b] == 1
                for c in ((b - 1) * r + 1):min(b * r, n_f)
                    if c <= state_dim
                        k += 1
                        C[i, c] = v[k]
                    end
                end
            end
        end
    end
    for q in 1:nQ
        i = nM + q
        for b in 1:n_blocks
            if blocks[i, b] == 1
                for c in ((b - 1) * r + 1):min(b * r, n_f)
                    if c <= state_dim
                        k += 1
                        lam = v[k]
                        for lag in 0:4
                            s_idx = lag * n_f + c
                            s_idx <= state_dim && (C[i, s_idx] = mw_w[lag + 1] * lam)
                        end
                    end
                end
            end
        end
    end
    return nothing
end
