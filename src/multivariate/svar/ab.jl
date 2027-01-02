# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
AB-model SVAR (Amisano–Giannini 1997; Lütkepohl 2005, ch. 9): ``A u_t = B ε_t``
with ``ε_t \\sim (0, I)``, estimated by concentrated ML on a zero/fixed pattern.
"""

# =============================================================================
# Pattern
# =============================================================================

"""
    SVARPattern{T}

Zero/fixed pattern for the AB-model ``A u_t = B ε_t``.

Entries of `A` and `B` are `NaN` (free) or a finite number (fixed). Optional
`long_run` is accepted only for the Blanchard–Quah closed form (upper-triangular
zeros on ``C(1)B`` with ``A = I`` and ``B`` free). Mixed short- and long-run
patterns throw `ArgumentError` (SID-16 SVEC).

# Fields
- `A::Matrix{T}`: contemporaneous left-hand matrix
- `B::Matrix{T}`: contemporaneous shock matrix
- `long_run::Union{Nothing,Matrix{T}}`: long-run pattern, or `nothing`
"""
struct SVARPattern{T<:AbstractFloat}
    A::Matrix{T}
    B::Matrix{T}
    long_run::Union{Nothing,Matrix{T}}
    function SVARPattern(A::AbstractMatrix, B::AbstractMatrix;
                         long_run=nothing)
        size(A, 1) == size(A, 2) || throw(ArgumentError("A must be square"))
        size(A) == size(B) || throw(ArgumentError("A and B must have the same size"))
        T = promote_type(float(eltype(A)), float(eltype(B)))
        Af = Matrix{T}(A)
        Bf = Matrix{T}(B)
        lr = if long_run === nothing
            nothing
        else
            size(long_run) == size(A) ||
                throw(ArgumentError("long_run must be n×n, same as A and B"))
            Matrix{T}(long_run)
        end
        new{T}(Af, Bf, lr)
    end
end

function _ab_promote(pattern::SVARPattern, ::Type{T}) where {T<:AbstractFloat}
    eltype(pattern.A) === T && return pattern
    lr = pattern.long_run === nothing ? nothing : Matrix{T}(pattern.long_run)
    SVARPattern(Matrix{T}(pattern.A), Matrix{T}(pattern.B); long_run=lr)
end

"""
    recursive_pattern(n) -> SVARPattern

Just-identified recursive (Cholesky) AB pattern: `A` is unit lower-triangular
(ones on the diagonal, zeros above, free below) and `B` is diagonal (free
diagonal, zeros off-diagonal). The MLE reproduces [`identify_cholesky`](@ref)
(`Q ≈ I`, `lr_df == 0`).
"""
function recursive_pattern(n::Integer)
    n >= 1 || throw(ArgumentError("n must be positive"))
    T = Float64
    A = Matrix{T}(I, n, n)
    @inbounds for i in 2:n, j in 1:i-1
        A[i, j] = T(NaN)
    end
    B = zeros(T, n, n)
    @inbounds for i in 1:n
        B[i, i] = T(NaN)
    end
    SVARPattern(A, B)
end

"""
    a_model_pattern(A::AbstractMatrix) -> SVARPattern

Construct an A-model structural VAR identification pattern ``A u_t = \\varepsilon_t`` with
supplied restriction pattern `A` and fixed identity matrix ``B = I``.

# Arguments
- `A::AbstractMatrix`: ``n \\times n`` pattern matrix where `NaN` marks free parameters and finite entries fix parameter values.

# Returns
- `SVARPattern`: identification pattern passed to [`check_identification`](@ref) or [`estimate_svar`](@ref).

# See Also
[`b_model_pattern`](@ref), [`ab_model_pattern`](@ref), [`estimate_svar`](@ref)
"""
function a_model_pattern(A::AbstractMatrix)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("A must be square"))
    T = float(eltype(A))
    SVARPattern(A, Matrix{T}(I, n, n))
end

"""
    b_model_pattern(B::AbstractMatrix) -> SVARPattern

Construct a B-model structural VAR identification pattern ``u_t = B \\varepsilon_t`` with
fixed identity matrix ``A = I`` and supplied restriction pattern `B`.

# Arguments
- `B::AbstractMatrix`: ``n \\times n`` pattern matrix where `NaN` marks free parameters and finite entries fix parameter values.

# Returns
- `SVARPattern`: identification pattern passed to [`check_identification`](@ref) or [`estimate_svar`](@ref).

# See Also
[`a_model_pattern`](@ref), [`ab_model_pattern`](@ref), [`estimate_svar`](@ref)
"""
function b_model_pattern(B::AbstractMatrix)
    n = size(B, 1)
    size(B, 2) == n || throw(ArgumentError("B must be square"))
    T = float(eltype(B))
    SVARPattern(Matrix{T}(I, n, n), B)
end

"""
    ab_model_pattern(A::AbstractMatrix, B::AbstractMatrix; long_run=nothing) -> SVARPattern

Construct a general Amisano–Giannini AB-model structural VAR identification pattern
``A u_t = B \\varepsilon_t`` with supplied patterns on both `A` and `B`.

# Arguments
- `A::AbstractMatrix`: ``n \\times n`` pattern matrix for ``A`` (`NaN` for free entries, finite values for fixed restrictions).
- `B::AbstractMatrix`: ``n \\times n`` pattern matrix for ``B`` (`NaN` for free entries, finite values for fixed restrictions).

# Keyword Arguments
- `long_run=nothing`: optional ``n \\times n`` long-run restriction pattern matrix on ``C(1) A^{-1} B`` (`0.0` for zero restrictions, `NaN` for unrestricted entries).

# Returns
- `SVARPattern`: identification pattern passed to [`check_identification`](@ref) or [`estimate_svar`](@ref).

# See Also
[`a_model_pattern`](@ref), [`b_model_pattern`](@ref), [`blanchard_quah_pattern`](@ref), [`estimate_svar`](@ref)
"""
ab_model_pattern(A::AbstractMatrix, B::AbstractMatrix; long_run=nothing) =
    SVARPattern(A, B; long_run=long_run)

"""
    blanchard_quah_pattern(n) -> SVARPattern

Just-identified Blanchard–Quah long-run pattern: `A = I`, `B` free, and
``C(1) B`` lower triangular (zeros strictly above the diagonal). The MLE
reproduces [`identify_long_run`](@ref) on a stationary VAR.
"""
function blanchard_quah_pattern(n::Integer)
    n >= 1 || throw(ArgumentError("n must be positive"))
    T = Float64
    A = Matrix{T}(I, n, n)
    B = fill(T(NaN), n, n)
    lr = fill(T(NaN), n, n)
    @inbounds for i in 1:n, j in i+1:n
        lr[i, j] = zero(T)
    end
    SVARPattern(A, B; long_run=lr)
end

# =============================================================================
# Result
# =============================================================================

"""
    SVARModel{T} <: AbstractAnalysisResult

Maximum-likelihood AB-model SVAR.

# Fields
- `A`, `B`: estimated contemporaneous matrices
- `Q`: rotation ``Q = L^{-1} A^{-1} B`` with ``L = \\mathrm{chol}(\\hat\\Sigma)``
- `vcov`: covariance of the free-parameter vector, or `nothing`
- `se`: ``n \\times 2n`` matrix `[se_A se_B]` (`NaN` on fixed entries), or `nothing`
- `loglik`: concentrated log-likelihood
- `lr_stat`, `lr_df`, `lr_pvalue`: overidentification LR test
- `pattern`: the restriction pattern
- `identification`: [`IdentificationStatus`](@ref)
- `varnames`: variable labels
- `shock_names`: structural shock labels
- `model`: underlying reduced-form [`VARModel`](@ref), or `nothing`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct SVARModel{T<:AbstractFloat} <: AbstractAnalysisResult
    A::Matrix{T}
    B::Matrix{T}
    Q::Matrix{T}
    vcov::Union{Nothing,Matrix{T}}
    se::Union{Nothing,Matrix{T}}
    loglik::T
    lr_stat::T
    lr_df::Int
    lr_pvalue::T
    pattern::SVARPattern{T}
    identification::IdentificationStatus
    varnames::Vector{String}
    shock_names::Vector{String}
    model::Union{Nothing,VARModel{T}}
    dates::Union{Nothing,Vector{String}}
end

SVARModel{T}(A, B, Q, vcov, se, loglik, lr_stat, lr_df, lr_pvalue, pattern,
             identification, varnames, shock_names,
             model::Union{Nothing,VARModel{T}}=nothing) where {T<:AbstractFloat} =
    SVARModel{T}(A, B, Q, vcov, se, loglik, lr_stat, lr_df, lr_pvalue, pattern,
                 identification, varnames, shock_names, model,
                 model === nothing ? nothing : model.dates)

function SVARModel(A::AbstractMatrix{T}, B::AbstractMatrix{T}, Q::AbstractMatrix{T},
                   vcov, se, loglik::Real, lr_stat::Real, lr_df::Integer,
                   lr_pvalue::Real, pattern::SVARPattern{T},
                   identification::IdentificationStatus, varnames::Vector{String},
                   shock_names::Vector{String}=_default_shock_names(length(varnames)),
                   model::Union{Nothing,VARModel{T}}=nothing,
                   dates::Union{Nothing,Vector{String}}=(model === nothing ? nothing : model.dates)) where {T<:AbstractFloat}
    return SVARModel{T}(
        Matrix{T}(A), Matrix{T}(B), Matrix{T}(Q), vcov, se, T(loglik), T(lr_stat),
        Int(lr_df), T(lr_pvalue), pattern, identification, varnames, shock_names,
        model, dates,
    )
end

# =============================================================================
# Free parameters
# =============================================================================

_ab_is_free(x) = isnan(x)

function _ab_n_free(pattern::SVARPattern)
    nA = count(_ab_is_free, pattern.A)
    nB = count(_ab_is_free, pattern.B)
    nA + nB
end

function _ab_n_lr(pattern::SVARPattern)
    pattern.long_run === nothing && return 0
    count(isfinite, pattern.long_run)
end

function _ab_pack(A::AbstractMatrix{S}, B::AbstractMatrix{S},
                  pattern::SVARPattern) where {S}
    n = size(A, 1)
    θ = Vector{S}(undef, _ab_n_free(pattern))
    k = 0
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.A[i, j])
            k += 1
            θ[k] = A[i, j]
        end
    end
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.B[i, j])
            k += 1
            θ[k] = B[i, j]
        end
    end
    θ
end

function _ab_unpack(θ::AbstractVector{S}, pattern::SVARPattern) where {S}
    n = size(pattern.A, 1)
    A = Matrix{S}(undef, n, n)
    B = Matrix{S}(undef, n, n)
    k = 0
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.A[i, j])
            k += 1
            A[i, j] = θ[k]
        else
            A[i, j] = S(pattern.A[i, j])
        end
    end
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.B[i, j])
            k += 1
            B[i, j] = θ[k]
        else
            B[i, j] = S(pattern.B[i, j])
        end
    end
    (A, B)
end

function _ab_free_names(pattern::SVARPattern)
    n = size(pattern.A, 1)
    names = String[]
    @inbounds for j in 1:n, i in 1:n
        _ab_is_free(pattern.A[i, j]) && push!(names, "A[$i,$j]")
    end
    @inbounds for j in 1:n, i in 1:n
        _ab_is_free(pattern.B[i, j]) && push!(names, "B[$i,$j]")
    end
    names
end

function _ab_orders(pattern::SVARPattern)
    n = size(pattern.A, 1)
    orders = zeros(Int, n)
    @inbounds for j in 1:n, i in 1:n
        aij = pattern.A[i, j]
        isfinite(aij) && aij == 0 && (orders[j] += 1)
        bij = pattern.B[i, j]
        isfinite(bij) && bij == 0 && (orders[j] += 1)
        if pattern.long_run !== nothing
            lij = pattern.long_run[i, j]
            isfinite(lij) && lij == 0 && (orders[j] += 1)
        end
    end
    orders
end

function _ab_fill(pattern::SVARPattern{T}, A_src::AbstractMatrix,
                  B_src::AbstractMatrix) where {T}
    n = size(pattern.A, 1)
    A = copy(pattern.A)
    B = copy(pattern.B)
    @inbounds for j in 1:n, i in 1:n
        _ab_is_free(pattern.A[i, j]) && (A[i, j] = T(A_src[i, j]))
        _ab_is_free(pattern.B[i, j]) && (B[i, j] = T(B_src[i, j]))
    end
    (A, B)
end

function _is_recursive_pattern(pattern::SVARPattern)
    pattern.long_run === nothing || return false
    n = size(pattern.A, 1)
    @inbounds for i in 1:n, j in 1:n
        aij, bij = pattern.A[i, j], pattern.B[i, j]
        if i == j
            (isfinite(aij) && aij == 1) || return false
            _ab_is_free(bij) || return false
        elseif i > j
            _ab_is_free(aij) || return false
            (isfinite(bij) && bij == 0) || return false
        else
            (isfinite(aij) && aij == 0) || return false
            (isfinite(bij) && bij == 0) || return false
        end
    end
    true
end

function _is_bq_pattern(pattern::SVARPattern)
    pattern.long_run !== nothing || return false
    n = size(pattern.A, 1)
    pattern.A ≈ I(n) || return false
    all(_ab_is_free, pattern.B) || return false
    lr = pattern.long_run
    @inbounds for i in 1:n, j in 1:n
        if i < j
            (isfinite(lr[i, j]) && lr[i, j] == 0) || return false
        else
            _ab_is_free(lr[i, j]) || return false
        end
    end
    true
end

function _ab_require_bq_long_run(pattern::SVARPattern)
    pattern.long_run === nothing && return nothing
    _is_bq_pattern(pattern) && return nothing
    throw(ArgumentError(
        "Only Blanchard–Quah long-run identification is supported as a closed form " *
        "(use blanchard_quah_pattern). Mixed short- and long-run restrictions are a " *
        "quadratic penalty, not a constraint; structural VECM long-run is SID-16."))
end

# Empty U (theoretical CI shells) is not a zero sample; use reduced-form nobs.
function _ab_nobs(model::VARModel)
    nu = size(model.U, 1)
    nu > 0 && return nu
    ne = effective_nobs(model)
    ne > 0 ? ne : 1
end

# =============================================================================
# Likelihood
# =============================================================================

function _ab_concentrated_nll(A::AbstractMatrix{S}, B::AbstractMatrix{S},
                              Sigma::AbstractMatrix, Tobs::Real) where {S}
    ldA, sA = logabsdet(A)
    ldB, sB = logabsdet(B)
    (!isfinite(ldA) || !isfinite(ldB) || sA == 0 || sB == 0) && return S(Inf)
    K = try
        B \ A
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return S(Inf)
    end
    any(!isfinite, K) && return S(Inf)
    KS = K * Sigma
    trterm = zero(S)
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:n
        trterm += KS[i, j] * K[i, j]
    end
    S(Tobs) * (ldB - ldA + trterm / 2)
end

function _ab_lr_penalty(A::AbstractMatrix{S}, B::AbstractMatrix{S},
                        C1::AbstractMatrix, lr::AbstractMatrix) where {S}
    B0 = try
        A \ B
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return S(Inf)
    end
    any(!isfinite, B0) && return S(Inf)
    LR = C1 * B0
    s = zero(S)
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:n
        tij = lr[i, j]
        isfinite(tij) && (s += (LR[i, j] - S(tij))^2)
    end
    s
end

function _ab_nll_theta(θ::AbstractVector{S}, pattern::SVARPattern,
                       Sigma::AbstractMatrix, Tobs::Real,
                       C1, penalty::Real) where {S}
    A, B = _ab_unpack(θ, pattern)
    nll = _ab_concentrated_nll(A, B, Sigma, Tobs)
    if pattern.long_run !== nothing && C1 !== nothing && isfinite(nll)
        nll += S(penalty) * _ab_lr_penalty(A, B, C1, pattern.long_run)
    end
    nll
end

function _ab_sigma_r(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T}
    B0 = A \ B
    B0 * B0'
end

# =============================================================================
# Identification (Amisano–Giannini rank/order)
# =============================================================================

function _ab_mapping(θ::AbstractVector{S}, pattern::SVARPattern, C1) where {S}
    A, B = _ab_unpack(θ, pattern)
    B0 = A \ B
    v = _vech(B0 * B0')
    if pattern.long_run !== nothing && C1 !== nothing
        LR = C1 * B0
        g = S[]
        n = size(A, 1)
        @inbounds for j in 1:n, i in 1:n
            isfinite(pattern.long_run[i, j]) && push!(g, LR[i, j])
        end
        return vcat(v, g)
    end
    v
end

function _ab_jacobian_rank(θ::AbstractVector{T}, pattern::SVARPattern,
                           C1) where {T<:AbstractFloat}
    isempty(θ) && return 0
    J = try
        ForwardDiff.jacobian(x -> _ab_mapping(x, pattern, C1), θ)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return 0
    end
    any(!isfinite, J) && return 0
    _matrix_rank(J)
end

function _ab_chol_start(pattern::SVARPattern{T}, Sigma::AbstractMatrix{T}) where {T}
    L = safe_cholesky(Matrix{T}(Sigma))
    n = size(L, 1)
    d = diag(L)
    diag_floor = sqrt(eps(T))
    d_safe = [max(abs(d[i]), diag_floor) for i in 1:n]
    L_unit = L / Diagonal(d_safe)
    A_src = L_unit \ Matrix{T}(I, n, n)
    B_src = Matrix{T}(L)
    _ab_fill(pattern, A_src, B_src)
end

function _ab_classify(n_free::Int, n_lr::Int, n_cov::Int, rank_J::Int,
                      orders::Vector{Int})
    n_over = max(n_cov + n_lr - n_free, 0)
    status = if n_free > n_cov + n_lr || rank_J < n_free
        :under
    elseif n_over > 0
        :over
    else
        :exact
    end
    ranks = copy(orders)
    IdentificationStatus(status, ranks, orders, n_over)
end

"""
    check_identification(model::VARModel, pattern::SVARPattern;
                         n_points::Int=10, rng::AbstractRNG=Random.default_rng(),
                         seed::Union{Integer,Nothing}=nothing,
                         long_run_matrix=nothing) -> IdentificationStatus
    check_identification(n::Integer, pattern::SVARPattern) -> IdentificationStatus

Evaluate the Amisano–Giannini (1997) order and local rank conditions for an AB-model
pattern. The order condition is ``n_{\\mathrm{free}} \\le n(n+1)/2 + n_{\\mathrm{LR}}``.
The rank condition is that the Jacobian of ``(\\mathrm{vech}(A^{-1}BB'A^{-T}), g_{\\mathrm{LR}})``
with respect to the free parameters has full column rank at a generic point.

`:under` means the pattern cannot identify ``(A, B)``. Overidentified patterns
are `:over` and remain estimable (LR test).

# Keyword Arguments
- `n_points::Int=10`: number of random parameter draws used to evaluate the generic Jacobian rank.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for generic rank evaluation points.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `long_run_matrix=nothing`: optional ``n \\times n`` long-run multiplier matrix ``C(1)`` overriding the VAR-implied value.
"""
function check_identification(n::Integer, pattern::SVARPattern;
                              n_points::Int=10,
                              rng::AbstractRNG=Random.Xoshiro(0x5a4152),
                              seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    n_int = Int(n)
    n_int >= 1 || throw(ArgumentError("n must be positive"))
    n_points >= 1 || throw(ArgumentError("n_points must be ≥ 1, got $n_points"))
    size(pattern.A, 1) == n_int || throw(ArgumentError(
        "Pattern dimension ($(size(pattern.A, 1))) must match n=$n_int"))
    _ab_require_bq_long_run(pattern)
    pat_f = _ab_promote(pattern, Float64)
    n_free = _ab_n_free(pat_f)
    n_lr = _ab_n_lr(pat_f)
    n_cov = n_int * (n_int + 1) ÷ 2
    orders = _ab_orders(pat_f)
    rank_J = 0
    if n_free > 0 && n_free <= n_cov + n_lr
        if n_free == n_cov + n_lr && (_is_recursive_pattern(pat_f) || _is_bq_pattern(pat_f))
            rank_J = n_free
        else
            for _ in 1:n_points
                try
                    θ = randn(rng, Float64, n_free)
                    A, B = _ab_unpack(θ, pat_f)
                    @inbounds for i in 1:n_int
                        _ab_is_free(pat_f.A[i, i]) && (A[i, i] += Float64(2 * n_int))
                        _ab_is_free(pat_f.B[i, i]) && (B[i, i] += Float64(n_int))
                    end
                    θ = _ab_pack(A, B, pat_f)
                    C1 = pat_f.long_run === nothing ? nothing :
                         (randn(rng, Float64, n_int, n_int) + Float64(2 * n_int) * I)
                    rank_J = max(rank_J, _ab_jacobian_rank(θ, pat_f, C1))
                    rank_J == n_free && break
                catch err
                    _is_rejectable_draw_error(err) || rethrow(err)
                    continue
                end
            end
        end
    end
    _ab_classify(n_free, n_lr, n_cov, rank_J, orders)
end

function check_identification(model::VARModel{T}, pattern::SVARPattern;
                              n_points::Int=10,
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing,
                              long_run_matrix=nothing,
                              _allow_general_lr::Bool=false,
                              kwargs...) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    n_points >= 1 || throw(ArgumentError("n_points must be ≥ 1, got $n_points"))
    pattern = _ab_promote(pattern, T)
    size(pattern.A, 1) == n || throw(ArgumentError(
        "Pattern dimension ($(size(pattern.A, 1))) must match model ($n)"))
    (!_allow_general_lr) && _ab_require_bq_long_run(pattern)
    n_free = _ab_n_free(pattern)
    n_lr = _ab_n_lr(pattern)
    n_cov = n * (n + 1) ÷ 2
    orders = _ab_orders(pattern)
    C1 = if long_run_matrix !== nothing
        Matrix{T}(long_run_matrix)
    elseif pattern.long_run === nothing
        nothing
    else
        _C1_from_B(model.B, n, model.p)
    end
    rank_J = 0
    if n_free > 0 && n_free <= n_cov + n_lr
        try
            A0, B0 = _ab_chol_start(pattern, model.Sigma)
            θ0 = _ab_pack(A0, B0, pattern)
            rank_J = max(rank_J, _ab_jacobian_rank(θ0, pattern, C1))
        catch err
            _is_rejectable_draw_error(err) || rethrow(err)
        end
        for _ in 1:n_points
            try
                θ = randn(rng, T, n_free)
                A, B = _ab_unpack(θ, pattern)
                @inbounds for i in 1:n
                    _ab_is_free(pattern.A[i, i]) && (A[i, i] += T(2n))
                    _ab_is_free(pattern.B[i, i]) && (B[i, i] += T(n))
                end
                θ = _ab_pack(A, B, pattern)
                rank_J = max(rank_J, _ab_jacobian_rank(θ, pattern, C1))
            catch err
                _is_rejectable_draw_error(err) || rethrow(err)
                continue
            end
        end
    elseif n_free == 0
        rank_J = 0
    end
    # Closed-form just-identified patterns are identified independently of a
    # noisy generic Jacobian (recursive ≡ Cholesky; BQ ≡ identify_long_run).
    if n_free == n_cov + n_lr && (_is_recursive_pattern(pattern) || _is_bq_pattern(pattern))
        rank_J = n_free
    end
    return _ab_classify(n_free, n_lr, n_cov, rank_J, orders)
end

# =============================================================================
# Estimation
# =============================================================================

function _ab_sign_normalize!(A::Matrix{T}, B::Matrix{T}, pattern::SVARPattern{T},
                             C1) where {T<:AbstractFloat}
    n = size(A, 1)
    B0 = A \ B
    target = if pattern.long_run !== nothing && C1 !== nothing
        C1 * B0
    else
        B0
    end
    @inbounds for j in 1:n
        target[j, j] >= 0 && continue
        # Flip B[:, j] only if every nonzero fixed entry in that column is free
        # (preserves all fixed constraints and Σ_r = (A\B)(A\B)').
        b_col_flippable = any(i -> _ab_is_free(pattern.B[i, j]), 1:n) &&
                          all(i -> _ab_is_free(pattern.B[i, j]) || pattern.B[i, j] == zero(T), 1:n)
        if b_col_flippable
            B[:, j] .*= -one(T)
            continue
        end
        # Flip A[j, :] only if every nonzero entry in row j is free AND B is diagonal
        # in row/col j so negating A[j, :] negates column j of A^{-1}B and preserves Σ_r.
        a_row_flippable = any(i -> _ab_is_free(pattern.A[j, i]), 1:n) &&
                          all(i -> _ab_is_free(pattern.A[j, i]) || pattern.A[j, i] == zero(T), 1:n) &&
                          all(i -> i == j || (B[j, i] == zero(T) && B[i, j] == zero(T)), 1:n)
        if a_row_flippable
            A[j, :] .*= -one(T)
        end
    end
    (A, B)
end

function _ab_lr_constraints(θ::AbstractVector{S}, pattern::SVARPattern,
                            C1::AbstractMatrix) where {S}
    A, B = _ab_unpack(θ, pattern)
    LR = C1 * (A \ B)
    g = S[]
    n = size(A, 1)
    @inbounds for j in 1:n, i in 1:n
        tij = pattern.long_run[i, j]
        isfinite(tij) && push!(g, LR[i, j] - S(tij))
    end
    g
end

function _ab_vech_to_sym(v::AbstractVector{S}, n::Int) where {S}
    M = Matrix{S}(undef, n, n)
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        M[i, j] = v[idx]
        M[j, i] = v[idx]
    end
    M
end

function _ab_duplication_matrix(::Type{T}, n::Int) where {T<:AbstractFloat}
    m = n * (n + 1) ÷ 2
    D = zeros(T, n * n, m)
    idx = 0
    @inbounds for j in 1:n, i in j:n
        idx += 1
        D[i + (j - 1) * n, idx] = one(T)
        i != j && (D[j + (i - 1) * n, idx] = one(T))
    end
    D
end

"""
Exact delta-method asymptotic covariance of Blanchard–Quah impact matrix `B0 = C(1)⁻¹ chol(C(1) Σ C(1)')`
over the joint reduced-form parameter vector `(vec(B̂), vech(Σ̂))` (Lütkepohl 2005, §9.3),
accounting for `Ĉ(1) = (I - ∑ Â_l)⁻¹` estimation uncertainty when `C1_override === nothing`.
"""
function _bq_se(model::VARModel{T}, pattern::SVARPattern{T}, Sigma::Matrix{T},
                Tobs::T, C1_override) where {T<:AbstractFloat}
    n = nvars(model)
    p = model.p
    _, X = construct_var_matrices(model.Y, p)
    k = size(X, 2)
    B_rf = Matrix{T}(model.B)
    s_vech = _vech(Sigma)

    # Joint map (vec(B), vech(Σ)) -> vec(B0) with B0 = C1⁻¹ chol(C1 Σ C1')
    bq_map_B = bvec -> begin
        Sb = eltype(bvec)
        Bmat = reshape(bvec, k, n)
        A_sum = zeros(Sb, n, n)
        for l in 1:p
            A_sum .+= transpose(@view Bmat[(2 + (l - 1) * n):(1 + l * n), :])
        end
        M_lr = Matrix{Sb}(I, n, n) - A_sum
        C1 = inv(M_lr)
        F_lr = C1 * Matrix{Sb}(Sigma) * transpose(C1)
        D = cholesky(Symmetric(Matrix{Sb}((F_lr + transpose(F_lr)) / 2))).L
        vec(M_lr * D)
    end
    bq_map_S = svec -> begin
        Ss = eltype(svec)
        Smat = _ab_vech_to_sym(svec, n)
        M_lr = if C1_override !== nothing
            inv(Matrix{Ss}(C1_override))
        else
            A_sum = zeros(Ss, n, n)
            for l in 1:p
                A_sum .+= transpose(@view B_rf[(2 + (l - 1) * n):(1 + l * n), :])
            end
            Matrix{Ss}(I, n, n) - A_sum
        end
        C1 = C1_override !== nothing ? Matrix{Ss}(C1_override) : inv(M_lr)
        F_lr = C1 * Smat * transpose(C1)
        D = cholesky(Symmetric(Matrix{Ss}((F_lr + transpose(F_lr)) / 2))).L
        vec(M_lr * D)
    end

    V_tot = try
        XtX_inv = Matrix{T}(robust_inv(Symmetric(Matrix{T}(transpose(X) * X)); silent=true))
        V_B = kron(Sigma, XtX_inv)
        D_n = _ab_duplication_matrix(T, n)
        D_pinv = pinv(D_n)
        V_S = (T(2) / max(Tobs, one(T))) .* (D_pinv * kron(Sigma, Sigma) * transpose(D_pinv))
        J_S = Matrix{T}(ForwardDiff.jacobian(bq_map_S, s_vech))
        V = J_S * V_S * transpose(J_S)
        if C1_override === nothing
            J_B = Matrix{T}(ForwardDiff.jacobian(bq_map_B, vec(B_rf)))
            V = V + J_B * V_B * transpose(J_B)
        end
        Matrix{T}(Symmetric((V + transpose(V)) / T(2)))
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return nothing, nothing
    end
    (any(!isfinite, V_tot) || any(<(-T(1e-10)), diag(V_tot))) && return nothing, nothing
    seAB = fill(T(NaN), n, 2n)
    idx = 0
    @inbounds for j in 1:n, i in 1:n
        idx += 1
        seAB[i, n + j] = sqrt(max(V_tot[idx, idx], zero(T)))
    end
    (V_tot, seAB)
end

function _ab_se(θ::Vector{T}, pattern::SVARPattern{T}, Sigma::Matrix{T},
                Tobs::T, C1, penalty::T) where {T<:AbstractFloat}
    isempty(θ) && return nothing, nothing
    # Always differentiate the UNPENALIZED concentrated log-likelihood.
    # For long-run equality constraints g_LR(θ) = 0, use the exact Silvey (1959)
    # constrained observed-information covariance V = N (N' H₀ N)⁻¹ N' on the
    # tangent space N = nullspace(∂g_LR/∂θ), avoiding arbitrary penalty curvature.
    obj_unpen = x -> _ab_nll_theta(x, pattern, Sigma, Tobs, nothing, zero(T))
    H = try
        ForwardDiff.hessian(obj_unpen, θ)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        return nothing, nothing
    end
    any(!isfinite, H) && return nothing, nothing
    H = Matrix{T}((H + H') / 2)
    V = if pattern.long_run !== nothing && C1 !== nothing
        G = try
            ForwardDiff.jacobian(x -> _ab_lr_constraints(x, pattern, C1), θ)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return nothing, nothing
        end
        any(!isfinite, G) && return nothing, nothing
        N = nullspace(G)
        size(N, 2) == 0 && return nothing, nothing
        Hn = Matrix{T}(Symmetric(transpose(N) * H * N))
        Vn = try
            Matrix{T}(robust_inv(Hermitian(Hn); silent=true))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return nothing, nothing
        end
        Matrix{T}(Symmetric(N * Vn * transpose(N)))
    else
        try
            Matrix{T}(robust_inv(Hermitian(H); silent=true))
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return nothing, nothing
        end
    end
    any(<(-T(1e-10)), diag(V)) && return nothing, nothing
    n = size(pattern.A, 1)
    seAB = fill(T(NaN), n, 2n)
    k = 0
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.A[i, j])
            k += 1
            seAB[i, j] = sqrt(max(V[k, k], zero(T)))
        end
    end
    @inbounds for j in 1:n, i in 1:n
        if _ab_is_free(pattern.B[i, j])
            k += 1
            seAB[i, n + j] = sqrt(max(V[k, k], zero(T)))
        end
    end
    (V, seAB)
end

function _ab_optimize(θ0::Vector{T}, pattern::SVARPattern{T}, Sigma::Matrix{T},
                      Tobs::T, C1, penalty::T, max_iter::Int) where {T<:AbstractFloat}
    obj = θ -> _ab_nll_theta(θ, pattern, Sigma, Tobs, C1, penalty)
    return _minimize_unconstrained(obj, θ0; method=:lbfgs, ad=:forward,
                                   iterations=max_iter, g_tol=default_abstol(T),
                                   f_reltol=T(1e-12), allow_f_increases=true)
end

"""
    estimate_svar(model::VARModel, pattern::SVARPattern;
                  n_starts::Int=5, max_iter::Int=400,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing,
                  long_run_matrix=nothing,
                  shock_names::Union{Nothing,Vector{String}}=nothing) -> SVARModel

Maximum-likelihood estimation of the AB-model ``A u_t = B ε_t``
(Amisano–Giannini 1997). The concentrated log-likelihood is

```math
\\ell(A,B) = -\\frac{T}{2}\\bigl[\\log|B|^2 - \\log|A|^2
+ \\mathrm{tr}(B^{-1} A \\hat\\Sigma A' B^{-T})\\bigr]
```

[`check_identification`](@ref) is called first; `:under` throws
[`IdentificationError`](@ref). Just-identified recursive and Blanchard–Quah
patterns use the Cholesky / long-run closed form (reproducing
[`identify_cholesky`](@ref) and [`identify_long_run`](@ref)). Non-BQ `long_run`
patterns throw `ArgumentError`. General contemporaneous patterns are maximised
with `Optim.LBFGS` and `ForwardDiff.gradient` from `n_starts` starting values.
Column signs are normalised so the impact (or long-run impact) diagonal is
positive.

The overidentification statistic is
``\\mathrm{LR} = T\\bigl(\\log|\\hat\\Sigma_r| - \\log|\\hat\\Sigma| + \\mathrm{tr}(\\hat\\Sigma_r^{-1}\\hat\\Sigma) - n\\bigr) \\sim \\chi^2(n_{\\mathrm{over}})``.

# Keyword Arguments
- `n_starts::Int=5`: number of random starting points for L-BFGS optimization.
- `max_iter::Int=400`: maximum L-BFGS iterations per start.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for multi-start initialization.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `long_run_matrix=nothing`: optional ``n \\times n`` long-run multiplier matrix ``C(1)`` overriding the VAR-implied value.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
function estimate_svar(model::VARModel{T}, pattern::SVARPattern;
                       n_starts::Int=5,
                       max_iter::Int=400,
                       rng::AbstractRNG=Random.default_rng(),
                       seed::Union{Integer,Nothing}=nothing,
                       long_run_matrix=nothing,
                       shock_names::Union{Nothing,Vector{String}}=nothing,
                       dates::Union{Nothing,AbstractVector}=nothing,
                       _allow_general_lr::Bool=false,
                       kwargs...) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    n_starts >= 1 || throw(ArgumentError("n_starts must be ≥ 1, got $n_starts"))
    pattern = _ab_promote(pattern, T)
    size(pattern.A, 1) == n || throw(ArgumentError(
        "Pattern dimension ($(size(pattern.A, 1))) must match model ($n)"))
    (!_allow_general_lr) && _ab_require_bq_long_run(pattern)
    st = check_identification(model, pattern; rng=copy(rng),
                              long_run_matrix=long_run_matrix,
                              _allow_general_lr=_allow_general_lr)
    if st.status === :under
        throw(IdentificationError(
            "SVAR is underidentified by the AB rank/order condition " *
            "(status=:under; n_free=$(_ab_n_free(pattern)), " *
            "n_lr=$(_ab_n_lr(pattern)), n_cov=$(n * (n + 1) ÷ 2))."))
    end

    Sigma = Matrix{T}(model.Sigma)
    Tobs = T(_ab_nobs(model))
    C1 = if long_run_matrix !== nothing
        Matrix{T}(long_run_matrix)
    elseif pattern.long_run === nothing
        nothing
    else
        _C1_from_B(model.B, n, model.p)
    end
    penalty = Tobs * T(1e6)

    A = Matrix{T}(undef, n, n)
    B = Matrix{T}(undef, n, n)
    used_closed = false
    if _is_recursive_pattern(pattern)
        A, B = _ab_chol_start(pattern, Sigma)
        used_closed = true
    elseif _is_bq_pattern(pattern)
        L = cholesky_factor(model)
        A = Matrix{T}(I, n, n)
        if long_run_matrix !== nothing
            size(C1) == (n, n) || throw(ArgumentError(
                "long_run_matrix must be $n × $n, got $(size(C1))"))
            F_lr = Matrix{T}(Symmetric(C1 * Sigma * C1'))
            F_chol = Matrix{T}(safe_cholesky(F_lr))
            B = Matrix{T}(C1 \ F_chol)
        else
            Q_lr = identify_long_run(model)
            B = L * Q_lr
        end
        used_closed = true
    end

    n_free = _ab_n_free(pattern)
    if !used_closed && n_free > 0
        A_s, B_s = _ab_chol_start(pattern, Sigma)
        θ_chol = _ab_pack(A_s, B_s, pattern)
        start_seeds = rand(rng, UInt64, n_starts)
        nll_slots = fill(T(Inf), n_starts)
        theta_slots = Vector{Union{Nothing,Vector{T}}}(nothing, n_starts)
        err_slots = Vector{Any}(nothing, n_starts)
        _parallel_for(n_starts; greedy=true) do s
            local_rng = Random.Xoshiro(start_seeds[s])
            θ0 = s == 1 ? copy(θ_chol) :
                 θ_chol .+ T(0.25) .* randn(local_rng, T, n_free)
            try
                result = _ab_optimize(θ0, pattern, Sigma, Tobs, C1, penalty, max_iter)
                nll_s = T(result.minimum)
                if isfinite(nll_s)
                    nll_slots[s] = nll_s
                    theta_slots[s] = Vector{T}(result.minimizer)
                end
            catch err
                _is_rejectable_draw_error(err) || (err_slots[s] = err)
            end
        end
        for s in 1:n_starts
            err_slots[s] !== nothing && throw(err_slots[s])
        end
        best_nll = T(Inf)
        best_θ = copy(θ_chol)
        for s in 1:n_starts
            if isfinite(nll_slots[s]) && nll_slots[s] < best_nll
                best_nll = nll_slots[s]
                best_θ = theta_slots[s]
            end
        end
        isfinite(best_nll) || throw(ConvergenceError(
            "estimate_svar failed to converge from $n_starts starts"))
        A, B = _ab_unpack(best_θ, pattern)
    elseif n_free == 0
        A = copy(pattern.A)
        B = copy(pattern.B)
    end

    _ab_sign_normalize!(A, B, pattern, C1)

    L = cholesky_factor(model)
    Q = L \ (A \ B)
    nll = _ab_concentrated_nll(A, B, Sigma, Tobs)
    loglik = -nll
    Sigma_r = _ab_sigma_r(A, B)
    ld_r = logabsdet(Hermitian(Sigma_r))[1]
    ld_u = logabsdet(Hermitian(Sigma))[1]
    tr_term = tr(Matrix{T}(Hermitian(Sigma_r) \ Sigma))
    lr_stat = max(Tobs * (ld_r - ld_u + tr_term - T(n)), zero(T))
    lr_df = st.n_overidentifying
    lr_pvalue = lr_df == 0 ? one(T) : T(ccdf(Chisq(lr_df), Float64(lr_stat)))

    θ = n_free > 0 ? _ab_pack(A, B, pattern) : T[]
    vcov, se = if _is_bq_pattern(pattern) && size(model.Y, 1) > model.p
        _bq_se(model, pattern, Sigma, Tobs, long_run_matrix !== nothing ? C1 : nothing)
    else
        _ab_se(θ, pattern, Sigma, Tobs, C1, penalty)
    end

    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)",
        ))
        Vector{String}(shock_names)
    else
        _default_shock_names(n)
    end

    dts_eff = dates !== nothing ? _coerce_model_dates(dates; len=size(model.Y, 1)) : model.dates
    return SVARModel{T}(
        A, B, Matrix{T}(Q), vcov, se, T(loglik), T(lr_stat), lr_df,
        T(lr_pvalue), pattern, st, copy(model.varnames), snames, model, dts_eff,
    )
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::SVARModel{T}) where {T}
    n = size(m.A, 1)
    spec = Any[
        "Variables"          n;
        "Identification"     String(m.identification.status);
        "Over-ID df"         m.lr_df;
        "Log-likelihood"     _fmt(m.loglik);
        "LR statistic"       _fmt(m.lr_stat);
        "LR p-value"         _fmt(m.lr_pvalue; digits=4)
    ]
    _pretty_table(io, spec;
        title = "AB-Model SVAR",
        column_labels = ["", ""],
        alignment = [:l, :r])
    names = _ab_free_names(m.pattern)
    if !isempty(names)
        coefs = _ab_pack(m.A, m.B, m.pattern)
        ses = if m.vcov !== nothing
            _safe_diag_se(m.vcov)
        else
            fill(T(NaN), length(coefs))
        end
        lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
        _coef_table(io, "Free elements", names, coefs, ses; level=lv)
        _sig_legend(io)
    end
    _matrix_table(io, m.A, "A"; row_labels=m.varnames, col_labels=m.varnames)
    _matrix_table(io, m.B, "B"; row_labels=m.varnames, col_labels=m.shock_names)
    return nothing
end

# =============================================================================
# Impulse Response, FEVD, and Historical Decomposition for SVARModel
# =============================================================================

function irf(svar::SVARModel{T}, horizon::Int; kwargs...) where {T}
    svar.model === nothing && throw(ArgumentError(
        "irf(svar): SVARModel was constructed without an underlying VARModel",
    ))
    kw = Dict{Symbol,Any}(pairs(kwargs))
    if !haskey(kw, :shock_names) || kw[:shock_names] === nothing
        kw[:shock_names] = svar.shock_names
    end
    ci_m = get(kw, :ci_method, :none)
    if ci_m === :bootstrap || ci_m === :theoretical
        # Re-estimate (A, B) from svar.pattern on every bootstrap/simulated draw
        # rather than freezing point-estimate Q across replications.
        return irf(svar.model, horizon; method=:ab, pattern=svar.pattern, kw...)
    end
    return irf(svar.model, horizon; method=:svar, _svar_Q=svar.Q, kw...)
end

function fevd(svar::SVARModel{T}, horizon::Int; kwargs...) where {T}
    svar.model === nothing && throw(ArgumentError(
        "fevd(svar): SVARModel was constructed without an underlying VARModel",
    ))
    kw = Dict{Symbol,Any}(pairs(kwargs))
    if !haskey(kw, :shock_names) || kw[:shock_names] === nothing
        kw[:shock_names] = svar.shock_names
    end
    return fevd(svar.model, horizon; method=:svar, _svar_Q=svar.Q, kw...)
end

"""
    historical_decomposition(svar::SVARModel, horizon=effective_nobs(svar.model);
                             ci_method=:none, n_boot=200, dof_adjust=true, ...)

Compute point or residual-bootstrap historical decomposition for an AB-identified
[`SVARModel`](@ref), re-estimating `svar.pattern` on each bootstrap replication.

# Keyword Arguments
- `dof_adjust::Bool=true`: Center residuals and apply Stine (1987) `sqrt(T_eff / (T_eff - k))` finite-sample degrees-of-freedom rescaling before resampling.
"""
function historical_decomposition(svar::SVARModel{T},
                                  horizon::Int=effective_nobs(svar.model);
                                  ci_method::Symbol=:none,
                                  n_boot::Int=200,
                                  quantiles::AbstractVector{<:Real}=[0.16, 0.5, 0.84],
                                  central::Symbol=:mean,
                                  bootstrap::Symbol=:iid,
                                  block_length::Int=0,
                                  wild_dist::Symbol=:rademacher,
                                  dof_adjust::Bool=true,
                                  stationary_only::Bool=false,
                                  seed::Union{Integer,Nothing}=nothing,
                                  rng::AbstractRNG=Random.default_rng(),
                                  shock_names::Union{Nothing,Vector{String}}=nothing,
                                  normalize::Union{Nothing,Symbol}=nothing,
                                  shock_size::Union{Nothing,Pair}=nothing,
                                  kwargs...) where {T}
    svar.model === nothing && throw(ArgumentError(
        "historical_decomposition(svar): SVARModel was constructed without " *
        "an underlying VARModel",
    ))
    snames = shock_names === nothing ? copy(svar.shock_names) : Vector{String}(shock_names)
    src_dates = svar.dates !== nothing ? svar.dates : svar.model.dates
    if ci_method === :none
        hd0 = historical_decomposition(
            svar.model, horizon; method=:svar, _svar_Q=svar.Q,
            shock_names=snames, normalize=normalize, shock_size=shock_size,
            seed=seed, rng=rng, kwargs...,
        )
        if hd0.dates === nothing && src_dates !== nothing
            T_eff0 = effective_nobs(svar.model)
            T_out0 = min(horizon, T_eff0)
            s_idx0 = (T_eff0 - T_out0 + 1):T_eff0
            if length(src_dates) >= size(svar.model.Y, 1)
                return _attach_dates(hd0, copy(src_dates[(svar.model.p + s_idx0[1]):(svar.model.p + s_idx0[end])]))
            elseif length(src_dates) >= T_out0
                return _attach_dates(hd0, copy(src_dates[(end - T_out0 + 1):end]))
            end
        end
        return hd0
    end
    ci_method === :bootstrap || throw(ArgumentError(
        "historical_decomposition(::SVARModel): ci_method must be :none or :bootstrap, got :$ci_method"))
    central in (:mean, :median) || throw(ArgumentError(
        "central must be :mean or :median, got :$central"))
    bootstrap in (:iid, :wild, :block) || throw(ArgumentError(
        "bootstrap must be :iid, :wild, or :block, got :$bootstrap"))
    wild_dist in (:rademacher, :mammen) || throw(ArgumentError(
        "wild_dist must be :rademacher or :mammen, got :$wild_dist"))
    n_boot >= 1 || throw(ArgumentError("n_boot must be ≥ 1, got $n_boot"))
    horizon >= 1 || throw(ArgumentError("horizon must be positive, got $horizon"))
    _validate_compute_Q_kwargs(:ab, kwargs; caller="historical_decomposition(::SVARModel)", include_common=false)

    model = svar.model
    n, p = nvars(model), model.p
    length(snames) == n || throw(ArgumentError(
        "shock_names length ($(length(snames))) must match n ($n)"))
    T_eff = effective_nobs(model)
    T_out = min(horizon, T_eff)
    slice_idx = (T_eff - T_out + 1):T_eff
    Y_eff, X_obs = construct_var_matrices(model.Y, p)
    actual_full = model.Y[(p + 1):end, :]
    actual_out = T_out == T_eff ? actual_full : actual_full[slice_idx, :]
    hd_dates = if src_dates !== nothing && length(src_dates) >= size(model.Y, 1)
        copy(src_dates[(p + slice_idx[1]):(p + slice_idx[end])])
    elseif src_dates !== nothing && length(src_dates) >= T_out
        copy(src_dates[(end - T_out + 1):end])
    else
        nothing
    end
    Y_init = model.Y[1:p, :]
    U_pool = _bootstrap_residual_pool(model.U, ncoefs(model); center=true, dof_adjust=dof_adjust)
    apply_ue = _unit_effect_requested(normalize)
    rng = _resolve_repro_rng(rng, seed)
    seeds = rand(rng, UInt64, n_boot)
    ab_kw = (; pairs(kwargs)...)

    all_contributions = zeros(T, n_boot, T_out, n, n)
    all_initial = zeros(T, n_boot, T_out, n)
    all_shocks = zeros(T, n_boot, T_out, n)
    passed = fill(false, n_boot)

    _parallel_for(n_boot; greedy=true) do r
        local_rng = Random.Xoshiro(seeds[r])
        _suppress_warnings() do
            U_boot = _resample_residuals(U_pool, bootstrap, local_rng;
                                         block_length=block_length, wild_dist=wild_dist,
                                         k=0, center=false, dof_adjust=false)
            Y_boot = _simulate_var(Y_init, model.B, U_boot, T_eff + p)
            m_boot = estimate_var(Y_boot, p; check_stability=false)
            if stationary_only && !is_stationary(m_boot)
                return nothing
            end
            try
                # Re-estimate AB pattern on every bootstrap draw (not freezing point svar.Q).
                Q_boot = compute_Q(m_boot, :ab; pattern=svar.pattern, rng=local_rng, ab_kw...)
                if apply_ue
                    Q_boot = _apply_irf_scale(Q_boot, m_boot, _unit_effect_specs(Q_boot, m_boot, shock_size))
                end
                # Evaluate structural decomposition on observed historical data with (B*, Σ*, Q*).
                U_eval = Y_eff - X_obs * m_boot.B
                m_eval = VARModel(model.Y, p, m_boot.B, U_eval, m_boot.Sigma,
                                  zero(T), zero(T), zero(T), model.varnames)
                contrib, init, shk = _hd_from_Q(m_eval, Q_boot, T_out, actual_full)
                all_contributions[r, :, :, :] = contrib
                all_initial[r, :, :] = init
                all_shocks[r, :, :] = shk
                passed[r] = true
            catch e
                (e isa IdentificationError || e isa ConvergenceError) && return nothing
                rethrow(e)
            end
        end
        return nothing
    end

    valid_idx = findall(passed)
    valid_count = length(valid_idx)
    valid_count == 0 && throw(ConvergenceError(
        "historical_decomposition(::SVARModel): all $n_boot bootstrap draws failed " *
        "AB re-estimation or stationarity filtering"; iters=n_boot, max_iter=n_boot))
    valid_count < n_boot && @warn "Only $valid_count/$n_boot :ab bootstrap HD draws succeeded"

    @inbounds for (k, r) in enumerate(valid_idx)
        if k != r
            all_contributions[k, :, :, :] = @view all_contributions[r, :, :, :]
            all_initial[k, :, :] = @view all_initial[r, :, :]
            all_shocks[k, :, :] = @view all_shocks[r, :, :]
        end
    end

    q_vec = T.(quantiles)
    nq = length(q_vec)
    contrib_q = zeros(T, T_out, n, n, nq)
    contrib_m = zeros(T, T_out, n, n)
    initial_q = zeros(T, T_out, n, nq)
    initial_m = zeros(T, T_out, n)
    shocks_m = zeros(T, T_out, n)
    _central = central === :median ? median : mean
    @inbounds for t in 1:T_out, i in 1:n
        d_init = @view all_initial[1:valid_count, t, i]
        initial_q[t, i, :] = quantile(d_init, q_vec)
        initial_m[t, i] = _central(d_init)
        d_shock = @view all_shocks[1:valid_count, t, i]
        shocks_m[t, i] = _central(d_shock)
        for j in 1:n
            d = @view all_contributions[1:valid_count, t, i, j]
            contrib_q[t, i, j, :] = quantile(d, q_vec)
            contrib_m[t, i, j] = _central(d)
        end
    end

    result = BayesianHistoricalDecomposition{T}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual_out, T_out,
        copy(model.varnames), snames, q_vec, :ab,
        n_boot, valid_count, n_boot - valid_count;
        dates=hd_dates
    )
    return _with_manifest(result, capture_manifest(; seed=seed, rng=rng, data=model,
        settings=Dict{String,Any}("method" => "ab", "ci_method" => "bootstrap",
                                  "n_boot" => n_boot, "bootstrap" => String(bootstrap))))
end
