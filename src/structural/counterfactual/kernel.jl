# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — weighted policy-projection kernel (CF-03, #383)
#
# Every counterfactual in the series (McKay-Wolf rule counterfactuals CF-10,
# optimal policy CF-11, Barnichon-Mesters OPP CF-13, CMW model averaging CF-17)
# reduces to this single weighted projection with a different (M, b, W, c).
# Matrices in, NamedTuple out: no RNG, no globals, no CF-01 type dependencies.

# Prepared factorization for repeated policy projections with invariant (M, W).
# Stores read-only thin-Q, R, and column-permutation arrays rather than `QRPivoted`
# directly because `ldiv!(::QRPivoted, b)` mutates `jpvt` internally and is not
# thread-safe under concurrent `_apply_projection` calls.
struct _PreparedProjection{T<:AbstractFloat, FE}
    M::Matrix{T}
    W::Union{Nothing,Matrix{T}}
    C::Union{Nothing,Matrix{T}}
    A::Union{Nothing,Matrix{T}}
    F_exact::FE
    Q_thin::Union{Nothing,Matrix{T}}
    R_mat::Union{Nothing,Matrix{T}}
    qr_p::Union{Nothing,Vector{Int}}
    Uk::Union{Nothing,Matrix{T}}
    Vk::Union{Nothing,Matrix{T}}
    Sk::Union{Nothing,Vector{T}}
    rank::Int
    deficient::Bool
    mode::Symbol
    method::Symbol
    rank_rtol::T
    ridge_rows::Int
    ridge::T
    C_ridge::Union{Nothing,Matrix{T}}
end

function _pp_ridge_factor(::Type{T}, n_s::Int, ridge_weights) where {T<:AbstractFloat}
    ridge_weights === nothing && return Matrix{T}(I, n_s, n_s)
    if ridge_weights isa Real
        rw = T(ridge_weights)
        (isfinite(rw) && rw >= zero(T)) || throw(ArgumentError(
            "ridge_weights: expected finite non-negative scalar, got $ridge_weights"))
        return Matrix{T}(sqrt(rw) * I, n_s, n_s)
    elseif ridge_weights isa AbstractVector
        length(ridge_weights) == n_s || throw(ArgumentError(
            "ridge_weights: expected length $n_s, got $(length(ridge_weights))"))
        w = Vector{T}(undef, n_s)
        @inbounds for j in 1:n_s
            wj = T(ridge_weights[j])
            (isfinite(wj) && wj >= zero(T)) || throw(ArgumentError(
                "ridge_weights[$j]: expected finite non-negative weight, got $(ridge_weights[j])"))
            w[j] = sqrt(wj)
        end
        return Matrix{T}(Diagonal(w))
    elseif ridge_weights isa AbstractMatrix
        size(ridge_weights) == (n_s, n_s) || throw(ArgumentError(
            "ridge_weights: expected size ($n_s, $n_s), got $(size(ridge_weights))"))
        all(isfinite, ridge_weights) || throw(ArgumentError(
            "ridge_weights: entries must be finite"))
        S = Symmetric((Matrix{T}(ridge_weights) + Matrix{T}(ridge_weights)') ./ T(2))
        F = cholesky(S; check=false)
        issuccess(F) && return Matrix{T}(F.U)
        E = eigen(S)
        lmax = maximum(E.values; init=zero(T))
        lmin = minimum(E.values; init=zero(T))
        tol_neg = max(abs(lmax), one(T)) * n_s * T(100) * eps(T)
        lmin < -tol_neg && throw(ArgumentError(
            "ridge_weights: expected symmetric PSD matrix, smallest eigenvalue is $lmin"))
        keep = findall(>(max(lmax, one(T)) * n_s * eps(T)), E.values)
        isempty(keep) && return zeros(T, 0, n_s)
        return Matrix{T}(Diagonal(sqrt.(E.values[keep])) * E.vectors[:, keep]')
    else
        throw(ArgumentError(
            "ridge_weights: expected nothing, non-negative Real, length-$n_s Vector, or ($n_s, $n_s) PSD Matrix"))
    end
end

"""
    _prepare_projection(M; W=nothing, method=:auto, rank_rtol=0.0, has_c=false,
                        ridge=0.0, ridge_weights=nothing)
        -> _PreparedProjection

Precompute the weight factor `C` (`W = C'C`), optional Tikhonov ridge augmentation
`√λ_ν C_ν` (`Ω_ν = C_ν' C_ν`), and the LU, column-pivoted QR, or minimum-norm SVD
factorization once for reuse across multiple baseline vectors `b` via
[`_apply_projection`](@ref).
"""
function _prepare_projection(M::AbstractMatrix{T};
                             W::Union{Nothing,AbstractMatrix{T}}=nothing,
                             method::Symbol=:auto,
                             rank_rtol::Real=0.0,
                             has_c::Bool=false,
                             ridge::Real=0.0,
                             ridge_weights=nothing) where {T<:AbstractFloat}
    m, n_s = size(M)
    W === nothing || size(W) == (m, m) || throw(ArgumentError(
        "W: expected size ($m, $m), got $(size(W))"))
    method in (:auto, :ls, :exact, :minnorm) || throw(ArgumentError(
        "method: expected :auto, :ls, :exact or :minnorm, got :$method"))
    (isfinite(ridge) && ridge >= 0) || throw(ArgumentError(
        "ridge: expected finite non-negative penalty λ_ν >= 0, got $ridge"))
    ridge_T = T(ridge)
    C_ridge = (ridge_T > zero(T) || ridge_weights !== nothing) ?
              _pp_ridge_factor(T, n_s, ridge_weights) : nothing

    if method == :exact
        has_c && throw(ArgumentError(
            "method = :exact is incompatible with a linear term c (the exact solve ignores W and c); use :auto or :ls"))
        ridge_T > zero(T) && throw(ArgumentError(
            "method = :exact is incompatible with ridge > 0; use :auto, :ls or :minnorm"))
        m == n_s || throw(ArgumentError(
            "method = :exact requires a square M, got ($m, $n_s)"))
    end

    M_mat = Matrix{T}(M)
    rtol_T = T(rank_rtol)

    # --- exact square solve (W-independent: M ν = −b holds exactly) ---
    if !has_c && ridge_T == zero(T) && (method == :exact || (method == :auto && m == n_s))
        kappa = try
            cond(M_mat, 1)
        catch
            T(Inf)
        end
        if isfinite(kappa) && kappa <= 1 / sqrt(eps(T))
            F_ex = lu(M_mat; check=false)
            if issuccess(F_ex)
                W_mat = W === nothing ? nothing : Matrix{T}(W)
                return _PreparedProjection{T,typeof(F_ex)}(
                    M_mat, W_mat, nothing, nothing, F_ex, nothing, nothing, nothing,
                    nothing, nothing, nothing, n_s, false, :exact, method, rtol_T,
                    0, zero(T), nothing)
            end
        else
            @warn "policy projection: square M is ill-conditioned (cond ≈ $(_cf_fmt_diag(kappa)) > 1/sqrt(eps)); falling back to least squares. Consider capping the news-shock horizon (truncation-edge columns are the usual culprit)."
        end
    end

    # --- whiten by W = C'C and append √ridge * C_ridge if active ---
    C = W === nothing ? nothing : _pp_weight_factor(W)
    A_base = C === nothing ? M_mat : C * M_mat
    ridge_rows = 0
    if ridge_T > zero(T) && C_ridge !== nothing && size(C_ridge, 1) > 0
        R_blk = sqrt(ridge_T) .* C_ridge
        ridge_rows = size(R_blk, 1)
        A = vcat(A_base, R_blk)
    else
        A = A_base
    end

    # --- rank detection via column-pivoted QR ---
    F_qr = qr(A, ColumnNorm())
    Rdiag = abs.(diag(F_qr.R))
    dmax = isempty(Rdiag) ? zero(T) : maximum(Rdiag)
    tol = (rtol_T > 0 ? rtol_T : T(maximum(size(A))) * eps(T)) * dmax
    r = dmax == zero(T) ? 0 : count(>(tol), Rdiag)
    m_orig = m + ridge_rows
    full_rank = min(m_orig, n_s)

    if r == n_s && method !== :minnorm
        Q_thin = Matrix{T}(F_qr.Q)
        R_mat = Matrix{T}(F_qr.R)
        qr_p = Vector{Int}(F_qr.p)
        return _PreparedProjection{T,Nothing}(
            M_mat, W === nothing ? nothing : Matrix{T}(W), C, A, nothing, Q_thin, R_mat, qr_p,
            nothing, nothing, nothing, n_s, false, :ls, method, rtol_T,
            ridge_rows, ridge_T, C_ridge)
    elseif r == full_rank && (m_orig < n_s || method === :minnorm)
        # Fat full-row-rank underdetermined system (m_eff < n_s) or explicit :minnorm:
        # solve exact minimum-norm projection via SVD without false rank-deficiency warning.
        SV = svd(A)
        smax = isempty(SV.S) ? zero(T) : SV.S[1]
        stol = (rtol_T > 0 ? rtol_T : T(maximum(size(A))) * eps(T)) * smax
        keep = findall(>(stol), SV.S)
        r_svd = length(keep)
        Uk = Matrix{T}(SV.U[:, keep])
        Vk = Matrix{T}(SV.V[:, keep])
        Sk = Vector{T}(SV.S[keep])
        return _PreparedProjection{T,Nothing}(
            M_mat, W === nothing ? nothing : Matrix{T}(W), C, A, nothing, nothing, nothing, nothing,
            Uk, Vk, Sk, r_svd, false, :minnorm, method, rtol_T,
            ridge_rows, ridge_T, C_ridge)
    else
        deficient_cols = sort(F_qr.p[r+1:end])
        @warn "policy projection: M is rank-deficient (rank $r < $full_rank; near-collinear shock columns $(deficient_cols)); returning the minimum-norm solution. Near-collinear identified shocks (e.g. two transitory policy-shock paths) are the usual cause."
        SV = svd(A)
        smax = isempty(SV.S) ? zero(T) : SV.S[1]
        stol = (rtol_T > 0 ? rtol_T : T(maximum(size(A))) * eps(T)) * smax
        keep = findall(>(stol), SV.S)
        r_svd = length(keep)
        Uk = Matrix{T}(SV.U[:, keep])
        Vk = Matrix{T}(SV.V[:, keep])
        Sk = Vector{T}(SV.S[keep])
        return _PreparedProjection{T,Nothing}(
            M_mat, W === nothing ? nothing : Matrix{T}(W), C, A, nothing, nothing, nothing, nothing,
            Uk, Vk, Sk, r_svd, true, :ls_minnorm, method, rtol_T,
            ridge_rows, ridge_T, C_ridge)
    end
end

"""
    _apply_projection(prep::_PreparedProjection, b; c=nothing)
        -> (; nu, error_path, rel_residual, rank, deficient, method_used)

Apply a prepared policy projection `prep` (from [`_prepare_projection`](@ref)) to
baseline vector `b` and optional linear term `c`, reusing the cached weight and
QR/LU/SVD factorizations.
"""
function _apply_projection(prep::_PreparedProjection{T}, b::AbstractVector{T};
                           c::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    m, n_s = size(prep.M)
    length(b) == m || throw(ArgumentError(
        "b: expected length $m (= rows of M), got $(length(b))"))
    c === nothing || length(c) == n_s || throw(ArgumentError(
        "c: expected length $n_s (= columns of M), got $(length(c))"))
    if prep.method == :exact && c !== nothing
        throw(ArgumentError(
            "method = :exact is incompatible with a linear term c (the exact solve ignores W and c); use :auto or :ls"))
    end

    if prep.mode === :exact
        if c !== nothing
            return _policy_projection(prep.M, b; W=prep.W, c=c, method=:ls, rank_rtol=prep.rank_rtol)
        end
        nu = prep.F_exact \ (-b)
        error_path = prep.M * nu + b
        return (nu=nu, error_path=error_path,
                rel_residual=_pp_rel_residual(error_path, b),
                rank=prep.rank, deficient=false, method_used=:exact)
    end

    btil0 = prep.C === nothing ? Vector{T}(b) : prep.C * b
    btil = prep.ridge_rows > 0 ? vcat(btil0, zeros(T, prep.ridge_rows)) : btil0
    local nu::Vector{T}
    if prep.mode === :ls
        R_mat = prep.R_mat::Matrix{T}
        p = prep.qr_p::Vector{Int}
        if c === nothing
            Q_thin = prep.Q_thin::Matrix{T}
            v = UpperTriangular(R_mat) \ (Q_thin' * (-btil))
        else
            # FOC (A'A) ν = −(A'b̃ + c) through the R factor: A'A = Π R'R Π'
            rhs2 = -(prep.A' * btil + c)
            y = LowerTriangular(R_mat') \ rhs2[p]
            v = UpperTriangular(R_mat) \ y
        end
        nu = Vector{T}(undef, n_s)
        @inbounds for j in 1:n_s
            nu[p[j]] = v[j]
        end
    else
        Sk = prep.Sk::Vector{T}
        if isempty(Sk)
            nu = zeros(T, n_s)
        elseif c === nothing
            Uk = prep.Uk::Matrix{T}
            Vk = prep.Vk::Matrix{T}
            nu = Vk * ((Uk' * (-btil)) ./ Sk)
        else
            Vk = prep.Vk::Matrix{T}
            rhs2 = -(prep.A' * btil + c)
            nu = Vk * ((Vk' * rhs2) ./ (Sk .^ 2))
        end
    end

    error_path = prep.M * nu + b
    return (nu=nu, error_path=error_path,
            rel_residual=_pp_rel_residual(error_path, b),
            rank=prep.rank, deficient=prep.deficient, method_used=prep.mode)
end

"""
    _policy_projection(M, b; W=nothing, c=nothing, method=:auto, rank_rtol=0.0)
        -> (; nu, error_path, rel_residual, rank, deficient, method_used)

Choose the policy-shock vector `ν ∈ R^{n_s}` minimizing

`(Mν + b)' W (Mν + b)`   (with `W = I` when `W === nothing`),

or, when the linear term `c` is supplied (the instrument-smoothing
initial-condition `wedge_term` of CF-02),

`ν'(M'WM)ν/2 + (M'Wb + c)'ν`.

`M` (`m × n_s`) maps shocks into rule violations (or stacked target responses)
and `b` (`m`) is the baseline violation (or stacked baseline/forecast path).

**Sign convention**: the returned `nu` INCLUDES the minus —
`ν* = −(M'WM)⁻¹M'W·b` (and `−(M'WM)⁻¹(M'Wb + c)` with a linear term). This is
the Barnichon–Mesters pitfall: the OPP is **minus** the WLS coefficient of the
gap forecast on the shock IRFs; dropping the sign *worsens* the loss. `b` is
built with CF-02's wedge convention: `b = Σᵢ A_x[i]·x_base[i] + Σₖ
A_z[k]·z_base[k] − wedge`.

# Regimes
- **`:ls`** — thin over-determined `n_s ≪ m` (the empirical case) or forced via
  `method = :ls`: whitened column-pivoted QR least squares. `(M'M)⁻¹M'` is never
  formed literally.
- **`:exact`** — `method = :exact`, or `:auto` with square `M` and no `c`:
  direct solve `ν = M \\ (−b)` (the rule then holds exactly and the solution is
  `W`-independent). Guarded by a condition estimate: `cond(M, 1) >
  1/sqrt(eps(T))` warns (ill-conditioning near the truncation edge — CMW cap
  their news columns for exactly this reason) and falls back to `:ls`.
- **`:ls_minnorm`** — rank-deficient `M` (near-collinear identified shocks —
  this WILL occur on real data): warns naming the deficient columns, then
  returns the minimum-norm solution (SVD, equivalent to `pinv`), `deficient =
  true`.

# Weights
`W` may be PSD-singular (pure-AIT weights are, by construction): a plain
Cholesky is tried first and, on failure, `W` is eigen-reduced with eigenvalues
below `maximum(λ)·m·eps(T)` dropped. (`safe_cholesky` is deliberately NOT used
here — its auto-jitter would silently assign ~eps weight to the null
directions of a singular `W`.)

# Diagnostics — the honesty signal
`error_path = M·ν* + b` is the implementation error: a large path means the
counterfactual is NOT enforceable with the available shocks (McKay–Wolf's
failed rate-peg case). It is always computed on the ORIGINAL (unwhitened)
`(M, b)` and must be surfaced by every caller, never hidden.
`rel_residual = ‖error_path‖ / max(‖b‖, floatmin(T)^{1/4})`, defined as 0 when
`‖b‖ ≈ 0`.
"""
function _policy_projection(M::AbstractMatrix{T}, b::AbstractVector{T};
                            W::Union{Nothing,AbstractMatrix{T}}=nothing,
                            c::Union{Nothing,AbstractVector{T}}=nothing,
                            method::Symbol=:auto,
                            rank_rtol::Real=0.0,
                            ridge::Real=0.0,
                            ridge_weights=nothing) where {T<:AbstractFloat}
    m, n_s = size(M)
    length(b) == m || throw(ArgumentError(
        "b: expected length $m (= rows of M), got $(length(b))"))
    c === nothing || length(c) == n_s || throw(ArgumentError(
        "c: expected length $n_s (= columns of M), got $(length(c))"))
    prep = _prepare_projection(M; W=W, method=method, rank_rtol=rank_rtol,
                               has_c=(c !== nothing), ridge=ridge,
                               ridge_weights=ridge_weights)
    return _apply_projection(prep, b; c=c)
end

# Relative implementation-error residual; 0 when the baseline violation is ~0.
function _pp_rel_residual(error_path::AbstractVector{T}, b::AbstractVector{T}) where {T<:AbstractFloat}
    nb = norm(b)
    nb <= eps(T) && return zero(T)
    return T(norm(error_path) / max(nb, floatmin(T)^(1 // 4)))
end

# Factor W = C'C. Plain Cholesky when PD; eigen-reduction when PSD-singular
# (pure-AIT weights). Deliberately not safe_cholesky: its auto-jitter would
# silently give ~eps weight to the null directions of a singular W.
# When `allow_zero=true`, an identically zero PSD block yields a 0×H factor
# (dropping zero-weighted outcomes cleanly without rejecting strict targeting; #1138).
function _pp_weight_factor(W::AbstractMatrix{T}; allow_zero::Bool=false) where {T<:AbstractFloat}
    S = Symmetric(Matrix{T}(W))
    F = cholesky(S; check=false)
    issuccess(F) && return Matrix{T}(F.U)
    E = eigen(S)
    lmin = minimum(E.values)
    lmax = maximum(E.values)
    neg_tol = max(one(T), abs(lmax)) * size(W, 1) * sqrt(eps(T))
    lmin < -neg_tol && throw(ArgumentError(
        "W: expected a PSD weight matrix, found negative eigenvalue $lmin"))
    if lmax <= zero(T)
        allow_zero && return zeros(T, 0, size(W, 1))
        throw(ArgumentError(
            "W: expected a PSD weight matrix with at least one positive eigenvalue, largest eigenvalue is $lmax"))
    end
    keep = findall(>(lmax * size(W, 1) * eps(T)), E.values)
    return Matrix{T}(Diagonal(sqrt.(E.values[keep])) * E.vectors[:, keep]')
end
