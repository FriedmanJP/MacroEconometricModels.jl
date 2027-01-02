# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Utility functions for MacroEconometricModels.jl - numerical routines, matrix operations, helpers.
"""


# =============================================================================
# Input Validation
# =============================================================================

"""Validate VAR inputs: p ≥ 1, n ≥ 1, T > p + min_obs_factor, and (unless `allow_underdetermined=true`) T - p > 1 + n*p."""
function validate_var_inputs(T_obs::Int, n::Int, p::Int;
                             min_obs_factor::Int=1,
                             allow_underdetermined::Bool=false)
    p < 1 && throw(ArgumentError("Number of lags p must be positive, got p=$p"))
    T_obs <= p + min_obs_factor && throw(ArgumentError(
        "Not enough observations (T=$T_obs) for p=$p lags. Need T > $(p + min_obs_factor)."))
    n < 1 && throw(ArgumentError("Number of variables must be positive, got n=$n"))
    !allow_underdetermined && (T_obs - p <= 1 + n * p) && throw(ArgumentError(
        "Underdetermined VAR($p) system: effective observations T_eff = $(T_obs - p) must exceed parameters per equation k = 1 + n*p = $(1 + n * p) (need T > $(1 + (n + 1) * p))."))
end

"""Validate factor model inputs: 1 ≤ r ≤ min(T, N)."""
function validate_factor_inputs(T_obs::Int, N::Int, r::Int; context::String="factors")
    r < 1 && throw(ArgumentError("Number of $context r must be at least 1, got r=$r"))
    r > min(T_obs, N) && throw(ArgumentError(
        "Number of $context r must be at most min(T, N) = $(min(T_obs, N)), got r=$r"))
end

"""Validate dynamic factor model inputs."""
function validate_dynamic_factor_inputs(T_obs::Int, N::Int, r::Int, p::Int)
    validate_factor_inputs(T_obs, N, r)
    p < 1 && throw(ArgumentError("Number of lags p must be at least 1, got p=$p"))
    p >= T_obs - r && throw(ArgumentError(
        "Number of lags p must be less than T - r = $(T_obs - r), got p=$p"))
    T_obs - p <= 1 + r * p && throw(ArgumentError(
        "Underdetermined dynamic factor VAR($p): effective observations T_eff = $(T_obs - p) must exceed 1 + r*p = $(1 + r * p) (need T > $(1 + (r + 1) * p))."))
end

"""Validate value > 0."""
validate_positive(value::Real, name::String) =
    value <= 0 && throw(ArgumentError("$name must be positive, got $value"))

"""Validate lo ≤ value ≤ hi."""
validate_in_range(value::Real, name::String, lo::Real, hi::Real) =
    (value < lo || value > hi) && throw(ArgumentError("$name must be in [$lo, $hi], got $value"))

"""Validate value ≥ 0."""
validate_nonnegative(value::Real, name::String) =
    value < 0 && throw(ArgumentError("$name must be non-negative, got $value"))

"""Validate lag order: p ≥ 1."""
validate_lags(p::Int; name::String="p") =
    p < 1 && throw(ArgumentError("Number of lags $name must be ≥ 1, got $p"))

"""Validate horizon: h ≥ min_val (default 1)."""
validate_horizon(h::Int; min_val::Int=1) =
    h < min_val && throw(ArgumentError("Horizon must be ≥ $min_val, got $h"))

"""Validate symbol is in valid_options."""
validate_option(value::Symbol, name::String, valid_options::Tuple) =
    value ∉ valid_options && throw(ArgumentError("$name must be one of $valid_options, got :$value"))

"""Validate data contains no NaN or Inf values."""
function _validate_data(Y::AbstractMatrix, name::String="data")
    nan_count = count(isnan, Y)
    inf_count = count(isinf, Y)
    if nan_count > 0 || inf_count > 0
        nan_rows = isempty(findall(isnan, Y)) ? Int[] : unique(getindex.(findall(isnan, Y), 1))
        inf_rows = isempty(findall(isinf, Y)) ? Int[] : unique(getindex.(findall(isinf, Y), 1))
        bad_rows = sort(unique(vcat(nan_rows, inf_rows)))
        row_info = length(bad_rows) <= 5 ? " in rows $(bad_rows)" : " in $(length(bad_rows)) rows"
        throw(DataValidationError(
            "_validate_data: $name contains $nan_count NaN and $inf_count Inf values$row_info — remove or impute non-finite entries before estimation.";
            n_missing=nan_count + inf_count))
    end
end

function _validate_data(y::AbstractVector, name::String="data")
    nan_count = count(isnan, y)
    inf_count = count(isinf, y)
    if nan_count > 0 || inf_count > 0
        throw(DataValidationError(
            "_validate_data: $name contains $nan_count NaN and $inf_count Inf values — remove or impute non-finite entries before estimation.";
            n_missing=nan_count + inf_count))
    end
    return nothing
end

# =============================================================================
# Type Conversion Macro
# =============================================================================

"""
    @float_fallback func_name arg_name

Generate fallback method converting AbstractMatrix to Float64.
Usage: `@float_fallback estimate_var Y`
"""
macro float_fallback(func_name, arg_name)
    quote
        function $(esc(func_name))($(esc(arg_name))::AbstractMatrix, args...; kwargs...)
            if eltype($(esc(arg_name))) === Float64
                throw(MethodError($(esc(func_name)), ($(esc(arg_name)), args...)))
            end
            Yf = Float64.($(esc(arg_name)))
            hasmethod($(esc(func_name)), Tuple{typeof(Yf), typeof.(args)...}) ||
                throw(MethodError($(esc(func_name)), ($(esc(arg_name)), args...)))
            $(esc(func_name))(Yf, args...; kwargs...)
        end
    end
end

# =============================================================================
# Warning Suppression / structured logging
# =============================================================================
# `_MinLevelLogger`, `_suppress_warnings`, `with_log_level`, and `set_log_level`
# live in `core/logging.jl` (included immediately after this file). See T249/#348.

# =============================================================================
# Matrix Utilities
# =============================================================================

function _equilibrate_inv(A::AbstractMatrix{T}, rt::T) where {T<:AbstractFloat}
    n = size(A, 1)
    (n > 0 && size(A, 2) == n) || return (nothing, T(Inf))
    amax = zero(T)
    @inbounds for j in 1:n, i in 1:n
        v = abs(A[i, j])
        v > amax && (amax = v)
    end
    (amax > zero(T) && isfinite(amax)) || return (nothing, T(Inf))
    # Never scale up rows/columns that are floating-point round-off noise (e.g. projected
    # rank-deficient Gram matrices Zt'Zt where null columns have O(eps * amax) entries).
    noise_floor = T(100) * eps(T) * amax
    if A isa Symmetric || A isa Hermitian
        d = Vector{T}(undef, n)
        @inbounds for i in 1:n
            cmax = zero(T)
            for j in 1:n
                v = abs(A[j, i])
                v > cmax && (cmax = v)
            end
            (cmax > noise_floor && isfinite(cmax)) || return (nothing, T(Inf))
            d[i] = one(T) / sqrt(cmax)
        end
        A_eq = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            A_eq[i, j] = d[i] * A[i, j] * d[j]
        end
        A_eq_sym = T(0.5) .* (A_eq .+ A_eq')
        A_eq_wrap = A isa Hermitian ? Hermitian(A_eq_sym) : Symmetric(A_eq_sym)
        Ai_eq = try
            inv(A_eq_wrap)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return (nothing, T(Inf))
        end
        kappa_eq = opnorm(A_eq_wrap, 1) * opnorm(Ai_eq, 1)
        if isfinite(kappa_eq) && kappa_eq <= one(T) / rt
            out = Matrix{T}(undef, n, n)
            @inbounds for j in 1:n, i in 1:n
                out[i, j] = d[i] * Ai_eq[i, j] * d[j]
            end
            out_sym = T(0.5) .* (out .+ out')
            return (A isa Hermitian ? Hermitian(out_sym) : Symmetric(out_sym), kappa_eq)
        end
        return (nothing, kappa_eq)
    else
        dr = Vector{T}(undef, n)
        dc = Vector{T}(undef, n)
        @inbounds for i in 1:n
            rmax = zero(T)
            for j in 1:n
                v = abs(A[i, j])
                v > rmax && (rmax = v)
            end
            (rmax > noise_floor && isfinite(rmax)) || return (nothing, T(Inf))
            dr[i] = one(T) / rmax
        end
        A_r = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            A_r[i, j] = dr[i] * A[i, j]
        end
        col_floor = T(100) * eps(T)
        @inbounds for j in 1:n
            cmax = zero(T)
            for i in 1:n
                v = abs(A_r[i, j])
                v > cmax && (cmax = v)
            end
            (cmax > col_floor && isfinite(cmax)) || return (nothing, T(Inf))
            dc[j] = one(T) / cmax
        end
        A_eq = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            A_eq[i, j] = A_r[i, j] * dc[j]
        end
        Ai_eq = try
            inv(A_eq)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            return (nothing, T(Inf))
        end
        kappa_eq = opnorm(A_eq, 1) * opnorm(Ai_eq, 1)
        if isfinite(kappa_eq) && kappa_eq <= one(T) / rt
            out = Matrix{T}(undef, n, n)
            @inbounds for j in 1:n, i in 1:n
                out[i, j] = dc[i] * Ai_eq[i, j] * dr[j]
            end
            return (out, kappa_eq)
        end
        return (nothing, kappa_eq)
    end
end

"""Compute inverse with fallback to pseudo-inverse for singular OR near-singular matrices.

The near-singular guard uses the 1-norm condition estimate `κ = ‖A‖₁‖A⁻¹‖₁` (reusing the
already-computed inverse, O(n²)). When `κ > 1/rcond_tol`, it first checks whether the
ill-conditioning is purely due to covariate/unit scaling via diagonal equilibration; only
matrices that remain near-singular after equilibration warn and switch to `pinv`. Pass
`rcond_tol=0` to disable the guard (hot loops), `silent=true` to suppress the warning.
The caught exception set is narrowed to genuine singularity types (no bare `ErrorException`)."""
function robust_inv(A::AbstractMatrix{T}; silent::Bool=false,
                    rcond_tol::Real=eps(T)^(T(3) / T(4))) where {T<:AbstractFloat}
    rt = T(rcond_tol)
    try
        Ai = inv(A)
        # Fast path: well-conditioned unscaled matrix returns exact `inv(A)` (preserves type & == inv(A)).
        kappa = opnorm(A, 1) * opnorm(Ai, 1)
        if isfinite(kappa) && (rt <= zero(T) || kappa <= one(T) / rt)
            return Ai
        end
        # Equilibrated rescue: avoid false positives and pinv truncation from pure unit-scale mismatch.
        if rt > zero(T)
            Ai_eq, kappa_eq = _equilibrate_inv(A, rt)
            Ai_eq !== nothing && return Ai_eq
            k_rep = isfinite(kappa_eq) ? kappa_eq : kappa
            silent || @warn "Matrix near-singular (1-norm cond ≈ $(k_rep)). Using pseudo-inverse."
        else
            silent || @warn "Matrix near-singular (1-norm cond ≈ $(kappa)). Using pseudo-inverse."
        end
        return pinv(A; rtol=rt)
    catch e
        if e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
            silent || @warn "Matrix singular. Using pseudo-inverse."
            return pinv(A; rtol=rt)
        else
            rethrow(e)
        end
    end
end
robust_inv(A::AbstractMatrix; kwargs...) = robust_inv(float.(A); kwargs...)

# ForwardDiff.Dual is not AbstractFloat; `float.(Dual)` would strip partials.
function robust_inv(A::AbstractMatrix{D}; silent::Bool=false,
                    rcond_tol::Real=0) where {D<:ForwardDiff.Dual}
    try
        return inv(A)
    catch e
        if e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
            silent || @warn "Matrix singular. Using pseudo-inverse."
            return pinv(A)
        else
            rethrow(e)
        end
    end
end

"""
    safe_cholesky_jitter(A; rel_jitter=1e-10, silent=false) -> (L, applied_jitter)

Lower Cholesky factor of `A` with **scale-relative** jitter. If `cholesky(Hermitian(A))`
fails, adds `applied·I` where the base jitter is `rel_jitter · tr(A)/n` — proportional to
the matrix's magnitude rather than a fixed absolute constant — escalating by ×10 until it
factors. Returns the factor together with the actual jitter applied (`0` when none was
needed). For a degenerate (non-positive mean-diagonal) input, falls back to an absolute
`rel_jitter` floor. Pass `silent=true` to suppress the warning."""
function safe_cholesky_jitter(A::AbstractMatrix{T}; rel_jitter::Real=1e-10,
                              silent::Bool=false) where {T<:AbstractFloat}
    rj = T(rel_jitter)
    try
        return cholesky(Hermitian(A)).L, zero(T)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        n = size(A, 1)
        s = tr(A) / n                                   # mean diagonal = matrix scale
        base = s > zero(T) ? rj * s : rj
        s_ref = s > zero(T) ? s : one(T)
        # Escalate up to 1e5·base so the worst-case ceiling matches the old absolute path
        # (old: 1e-8·[1..1000] = 1e-5 for a scale-1 matrix; new: 1e-10·[1..1e5] = 1e-5).
        for scale in (1, 10, 100, 1_000, 10_000, 100_000)
            applied = T(scale) * base
            try
                L = cholesky(Hermitian(A + applied * I)).L
                silent || @warn "Covariance matrix required jitter (absolute=$(applied), relative=$(applied / s_ref), mean diagonal=$(s)) for Cholesky decomposition. Results may be affected by near-collinearity."
                return L, applied
            catch _err
                _is_numerical_fallback_error(_err) || rethrow(_err)
                continue
            end
        end
        c = try Float64(cond(A)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError("safe_cholesky_jitter: Cholesky decomposition failed even with scale-relative regularization (max_jitter=$(T(100_000) * base))."; cond=c))
    end
end
safe_cholesky_jitter(A::AbstractMatrix; kwargs...) = safe_cholesky_jitter(float.(A); kwargs...)

"""Cholesky decomposition with automatic scale-relative jitter for numerical stability.
Returns the lower factor `L`; the `rel_jitter` kwarg is the relative coefficient (∝ tr(A)/n).
Use `MacroEconometricModels.safe_cholesky_jitter` to also obtain the applied jitter. Pass `silent=true`
to suppress the warning."""
function safe_cholesky(A::AbstractMatrix{T}; rel_jitter::Real=1e-10, silent::Bool=false) where {T<:AbstractFloat}
    L, _ = safe_cholesky_jitter(A; rel_jitter=rel_jitter, silent=silent)
    return L
end
safe_cholesky(A::AbstractMatrix; kwargs...) = safe_cholesky(float.(A); kwargs...)

function safe_cholesky(A::AbstractMatrix{D}; rel_jitter::Union{Nothing,Real}=nothing,
                       silent::Bool=false) where {D<:ForwardDiff.Dual}
    try
        return cholesky(Symmetric(A)).L
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        n = size(A, 1)
        A_val = ForwardDiff.value.(A)
        T_val = float(eltype(A_val))
        s = T_val(tr(A_val)) / n
        rel = rel_jitter === nothing ? T_val(1e-10) : T_val(rel_jitter)
        base = s > zero(T_val) ? rel * s : rel
        s_ref = s > zero(T_val) ? s : one(T_val)
        for scale in (1, 10, 100, 1_000, 10_000, 100_000, 1_000_000)
            applied = T_val(scale) * base
            try
                L = cholesky(Symmetric(A + applied * I)).L
                silent || @warn "Covariance matrix required jitter (absolute=$(applied), relative=$(applied / s_ref), mean diagonal=$(s)) for Cholesky decomposition. Results may be affected by near-collinearity."
                return L
            catch _err
                _is_numerical_fallback_error(_err) || rethrow(_err)
                continue
            end
        end
        c = try Float64(cond(A_val)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
        throw(SingularSystemError(
            "safe_cholesky (Dual): Cholesky decomposition failed even with scale-relative regularization (max_jitter=$(T_val(1_000_000) * base)).";
            cond=c))
    end
end

"""
    _validate_nonconstant_series(y::AbstractVector{<:Real}, caller::AbstractString)

Throw `DataValidationError` when `y` has zero variance (all elements identical or
range within floating-point rounding of `first(y)`), so unit-root tests and
regression estimators fail clearly instead of leaking `SingularException`.
"""
function _validate_nonconstant_series(y::AbstractVector{<:Real}, caller::AbstractString)
    length(y) < 2 && return nothing
    y0 = first(y)
    ymin, ymax = extrema(y)
    tol = 10 * eps(float(max(one(eltype(y)), abs(float(y0)))))
    if all(==(y0), y) || (ymax - ymin) <= tol
        throw(DataValidationError(
            "$caller: input series has zero variance (constant value = $(y0)) — requires time-varying data."))
    end
    return nothing
end

"""
    _singular_guard(f, A, caller::AbstractString, msg::AbstractString)

Execute linear-algebra operation `f()`, catching `SingularException`, `PosDefException`,
or `LAPACKException` and rethrowing a typed `SingularSystemError` with estimated `cond(A)`.
"""
function _singular_guard(f, A, caller::AbstractString, msg::AbstractString)
    try
        return f()
    catch e
        if e isa LinearAlgebra.SingularException ||
           e isa LinearAlgebra.PosDefException ||
           e isa LinearAlgebra.LAPACKException
            c = try
                A_num = eltype(A) <: ForwardDiff.Dual ? ForwardDiff.value.(A) : A
                Float64(cond(A_num))
            catch _err
                _is_numerical_fallback_error(_err) || rethrow(_err)
                Inf
            end
            throw(SingularSystemError("$caller: $msg"; cond=c))
        end
        rethrow(e)
    end
end

"""Log determinant with eigenvalue fallback for numerical issues."""
function logdet_safe(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    try
        logdet(A)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        @warn "logdet_safe: matrix not positive-definite; returning pseudo-logdet (sum of logs of positive eigenvalues only); downstream likelihood values are approximate."
        eigenvals = eigvals(Hermitian(A))
        pos = filter(x -> x > zero(T), eigenvals)
        isempty(pos) ? T(-Inf) : sum(log, pos)
    end
end

# VAR matrix construction helpers live in `src/multivariate/var/utils.jl` (#1024).

# =============================================================================
# Statistical Utilities
# =============================================================================

"""AR(1) residual standard deviation for Minnesota prior scaling."""
function univariate_ar_variance(y::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(y)
    n < 3 && return std(y)

    y_lag, y_curr = @view(y[1:end-1]), @view(y[2:end])
    X = hcat(ones(T, n-1), y_lag)
    std(y_curr - X * (X \ y_curr); corrected=true)
end

# =============================================================================
# Compound Validation Helpers
# =============================================================================

"""Resolve variable/shock names to indices, throwing on invalid names."""
function _validate_var_shock_indices(var::String, shock::String,
                                     variables::Vector{String}, shocks::Vector{String})
    vi = findfirst(==(var), variables)
    si = findfirst(==(shock), shocks)
    isnothing(vi) && throw(ArgumentError("Variable '$var' not found"))
    isnothing(si) && throw(ArgumentError("Shock '$shock' not found"))
    (vi, si)
end

"""Validate that narrative method has required data matrix."""
function _validate_narrative_data(method::Symbol, data::AbstractMatrix)
    method == :narrative && isempty(data) &&
        throw(ArgumentError("Narrative method requires data matrix"))
end

# =============================================================================
# Name Generation
# =============================================================================

"""Generate default names: ["prefix 1", "prefix 2", ...]"""
_default_names(n::Int, prefix::String) = ["$prefix $i" for i in 1:n]
default_var_names(n::Int; prefix::String="Var") = _default_names(n, prefix)
default_shock_names(n::Int; prefix::String="Shock") = _default_names(n, prefix)

# =============================================================================
# Importance-Sampling Diagnostics
# =============================================================================

"""
    _effective_sample_size(weights) -> T

Kish's (1965) **effective sample size** of a set of importance weights:

```math
\\mathrm{ESS} = \\frac{\\left(\\sum_s w_s\\right)^2}{\\sum_s w_s^2}
```

The ratio is scale-invariant, so `weights` may be normalized or not — for
normalized weights it reduces to `1 / Σ w̄²`. `ESS` equals `n` when the weights
are uniform and approaches 1 when a single draw carries all the mass, so
`ESS / n` measures how much of the nominal sample the weighting actually buys.

Returns `zero(T)` when the weights are empty or sum to zero (no usable sample).
Negative weights are rejected: the formula is meaningless for them and their
presence signals an upstream error rather than a degenerate sample.
"""
function _effective_sample_size(weights::AbstractVector{T}) where {T<:Real}
    isempty(weights) && return zero(float(T))
    any(w -> w < 0, weights) && throw(ArgumentError(
        "importance weights must be non-negative; got minimum $(minimum(weights))"))
    s1 = sum(weights)
    s2 = sum(abs2, weights)
    (s1 <= 0 || s2 <= 0) && return zero(float(T))
    float(s1)^2 / float(s2)
end

"""Weighted quantile via linear interpolation on the cumulative weight."""
function _weighted_quantile(vals::AbstractVector{T}, weights::AbstractVector{S}, q::Real) where {T,S}
    perm = sortperm(vals)
    sv, sw = vals[perm], weights[perm]
    cw = cumsum(sw)
    cw ./= cw[end]
    idx = searchsortedfirst(cw, q)
    idx == 1 && return sv[1]
    idx > length(sv) && return sv[end]
    t = (q - cw[idx-1]) / (cw[idx] - cw[idx-1] + eps(T))
    (1 - t) * sv[idx-1] + t * sv[idx]
end

"""True when every weight equals the first (including the empty / singleton case)."""
function _weights_are_uniform(w::AbstractVector)
    n = length(w)
    n <= 1 && return true
    w1 = w[1]
    @inbounds for i in 2:n
        w[i] == w1 || return false
    end
    true
end

# =============================================================================
# Lazy Process-Scoped Dictionaries (OncePerProcess-backed, #988)
# =============================================================================

"""
    _LazyDict{K,V,F} <: AbstractDict{K,V}

Read-only dictionary backed by a `Base.OncePerProcess{Dict{K,V},F}` loader so
large static lookup tables (bibliographic references, critical values) live in
`data/*.toml` and are parsed on first access without bloating pkgimage `.dylib`.
"""
struct _LazyDict{K,V,F} <: AbstractDict{K,V}
    loader::Base.OncePerProcess{Dict{K,V},F}
end
_LazyDict{K,V}(f::F) where {K,V,F} = _LazyDict{K,V,F}(Base.OncePerProcess{Dict{K,V}}(f))

@inline _materialize(d::_LazyDict) = d.loader()
Base.getindex(d::_LazyDict, k) = _materialize(d)[k]
Base.get(d::_LazyDict, k, default) = get(_materialize(d), k, default)
Base.get(f::Base.Callable, d::_LazyDict, k) = get(f, _materialize(d), k)
Base.haskey(d::_LazyDict, k) = haskey(_materialize(d), k)
Base.keys(d::_LazyDict) = keys(_materialize(d))
Base.values(d::_LazyDict) = values(_materialize(d))
Base.length(d::_LazyDict) = length(_materialize(d))
Base.isempty(d::_LazyDict) = isempty(_materialize(d))
Base.iterate(d::_LazyDict) = iterate(_materialize(d))
Base.iterate(d::_LazyDict, state) = iterate(_materialize(d), state)
Base.pairs(d::_LazyDict) = pairs(_materialize(d))
Base.copy(d::_LazyDict) = copy(_materialize(d))

# =============================================================================
# Scoped Single-Thread BLAS & Dynamic Work-Stealing Pool (#945, #947, #948, #988)
# =============================================================================

mutable struct _BlasPinState
    depth::Int
    prev_threads::Int
end
const _BLAS_PIN_STATE = Base.Lockable(_BlasPinState(0, 1), ReentrantLock())

"""
    _with_single_blas_thread(f)

Execute `f()` with `BLAS.set_num_threads(1)` whenever `BLAS.get_num_threads() > 1`,
restoring the previous BLAS thread count on exit. Reentrant and safe under
concurrent tasks (refcounted behind `Base.Lockable`) so nested or parallel
callers never race on `BLAS.set_num_threads`.
"""
function _with_single_blas_thread(f::F) where {F}
    lock(_BLAS_PIN_STATE) do st
        if st.depth == 0
            prev = BLAS.get_num_threads()
            st.prev_threads = prev
            prev > 1 && BLAS.set_num_threads(1)
        end
        st.depth += 1
    end
    try
        return f()
    finally
        lock(_BLAS_PIN_STATE) do st
            st.depth -= 1
            if st.depth == 0 && st.prev_threads > 1
                BLAS.set_num_threads(st.prev_threads)
            end
        end
    end
end

const _IN_PARALLEL_REGION = Base.ScopedValues.ScopedValue(false)

function _detect_apple_pcores()::Union{Nothing,Int}
    Sys.isapple() || return nothing
    try
        val = Ref{Cint}(0)
        len = Ref{Csize_t}(sizeof(Cint))
        ret = ccall(:sysctlbyname, Cint,
                    (Cstring, Ref{Cint}, Ref{Csize_t}, Ptr{Cvoid}, Csize_t),
                    "hw.perflevel0.physicalcpu", val, len, C_NULL, 0)
        if ret == 0 && val[] >= 1
            return Int(val[])
        end
    catch _err
        (_err isa SystemError || _err isa ErrorException) || rethrow(_err)
    end
    return nothing
end

const _APPLE_PCORE_COUNT = Base.OncePerProcess{Union{Nothing,Int}}(_detect_apple_pcores)

"""
    _default_qz_threads() -> Int

Default concurrency cap for LAPACK-QZ-heavy (`schur`/`dgges`) threaded loops
such as DSGE `RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`, and `determinacy_region`.

Honors `ENV["MEM_QZ_MAX_THREADS"]` when set to a positive integer. Otherwise, on
hybrid Apple Silicon (`Sys.isapple()`), defaults to the cached performance-core
count (`hw.perflevel0.physicalcpu`) clamped to `Threads.nthreads()` so running
`julia --threads=auto` keeps pure-Julia/BVAR/HA loops on all cores without
regressing QZ-heavy DSGE loops on efficiency cores.
"""
function _default_qz_threads()::Int
    nt = max(Threads.nthreads(), 1)
    env_raw = strip(get(ENV, "MEM_QZ_MAX_THREADS", ""))
    if !isempty(env_raw)
        parsed = tryparse(Int, env_raw)
        if parsed !== nothing && parsed >= 1
            return min(parsed, nt)
        end
    end
    if Sys.isapple()
        pcores = _APPLE_PCORE_COUNT()
        if pcores !== nothing && pcores >= 1
            return min(pcores, nt)
        end
    end
    return nt
end

"""
    _should_thread(threaded::Bool=true) -> Bool

Return `true` when outer parallelism should be used: `threaded` is requested,
multiple Julia threads are available, and the current task is not already
inside a parallel region (`_IN_PARALLEL_REGION[] == false`).
"""
@inline _should_thread(threaded::Bool=true) =
    threaded && Threads.nthreads() > 1 && !_IN_PARALLEL_REGION[]

"""
    _with_parallel_region(f)

Execute `f()` with `BLAS.set_num_threads(1)` and `_IN_PARALLEL_REGION => true`
(propagated dynamically via `Base.ScopedValues` to all child tasks), preventing
BLAS oversubscription and nested thread-pool contention.
"""
function _with_parallel_region(f::F) where {F}
    _with_single_blas_thread() do
        Base.ScopedValues.with(_IN_PARALLEL_REGION => true) do
            f()
        end
    end
end

"""
    _parallel_for(f, indices; threaded=true, greedy=false, max_threads=nothing)
    _parallel_for(f, N::Int; threaded=true, greedy=false, max_threads=nothing)

Execute `f(idx)` for each `idx` in `indices` (or `1:N`). Runs serially whenever
`!_should_thread(threaded)`, `length(indices) <= 1`, or `max_threads == 1`;
when `max_threads` caps concurrency below `Threads.nthreads()`, runs a bounded
work-stealing task pool of `min(max_threads, Threads.nthreads(), length(indices))`
tasks inside `_with_parallel_region()`. Otherwise uses `Threads.@threads :greedy`
(for skewed / variable-cost iterations) or `Threads.@threads :dynamic`.
"""
function _parallel_for(f::F, indices::AbstractVector;
                       threaded::Bool=true, greedy::Bool=false,
                       max_threads::Union{Nothing,Int}=nothing) where {F}
    max_threads === nothing || max_threads >= 1 || throw(ArgumentError(
        "_parallel_for: max_threads must be >= 1 or nothing, got $max_threads."))
    n_items = length(indices)
    nt = Threads.nthreads()
    nw = max_threads === nothing ? min(nt, n_items) : min(max_threads, nt, n_items)
    if !_should_thread(threaded) || n_items <= 1 || nw <= 1
        for idx in indices
            f(idx)
        end
        return nothing
    end
    _with_parallel_region() do
        if max_threads !== nothing && nw < nt
            next_k = Threads.Atomic{Int}(1)
            @sync for _ in 1:nw
                Threads.@spawn begin
                    while true
                        k = Threads.atomic_add!(next_k, 1)
                        k > n_items && break
                        f(@inbounds indices[k])
                    end
                end
            end
        elseif greedy
            Threads.@threads :greedy for idx in indices
                f(idx)
            end
        else
            Threads.@threads :dynamic for idx in indices
                f(idx)
            end
        end
    end
    return nothing
end

@inline _parallel_for(f::F, N::Int; threaded::Bool=true, greedy::Bool=false,
                      max_threads::Union{Nothing,Int}=nothing) where {F} =
    _parallel_for(f, 1:N; threaded=threaded, greedy=greedy, max_threads=max_threads)

"""
    _parallel_for_worksteal(f, N::Int; n_workers::Int=Threads.nthreads(), threaded::Bool=true)

Dynamic work-stealing loop over `1:N`. Calls `f(j, w)`
where `j ∈ 1:N` is the item index and `w ∈ 1:nw` is a stable worker-slot index
owned exclusively by one task for the entire run (never `Threads.threadid()`),
eliminating static-chunk stragglers and `threadid()` migration hazards. Respects
`_should_thread(threaded)` and wraps worker execution in `_with_parallel_region()`.
"""
function _parallel_for_worksteal(f::F, N::Int;
                                 n_workers::Int=Threads.nthreads(),
                                 threaded::Bool=true) where {F}
    N <= 0 && return nothing
    nw = min(max(n_workers, 1), N)
    if !_should_thread(threaded) || nw <= 1
        for j in 1:N
            f(j, 1)
        end
        return nothing
    end
    _with_parallel_region() do
        next_j = Threads.Atomic{Int}(1)
        @sync for w in 1:nw
            Threads.@spawn begin
                while true
                    j = Threads.atomic_add!(next_j, 1)
                    j > N && break
                    f(j, w)
                end
            end
        end
    end
    return nothing
end

# =============================================================================
# Optional Distributed Multi-Process Dispatch Hooks (#1088)
# =============================================================================

const _DIST_SESSION_COUNTER = Threads.Atomic{UInt64}(UInt64(0))
const _DIST_WORKER_SESSIONS = Base.Lockable(Dict{UInt64,Any}(), ReentrantLock())

@inline _next_dist_session_id() = Threads.atomic_add!(_DIST_SESSION_COUNTER, UInt64(1)) + UInt64(1)

function _dist_session_put!(id::UInt64, payload)
    @lock _DIST_WORKER_SESSIONS begin
        _DIST_WORKER_SESSIONS[][id] = payload
    end
    return nothing
end

function _dist_session_get(id::UInt64)
    @lock _DIST_WORKER_SESSIONS begin
        return _DIST_WORKER_SESSIONS[][id]
    end
end

function _dist_session_delete!(id::UInt64)
    @lock _DIST_WORKER_SESSIONS begin
        delete!(_DIST_WORKER_SESSIONS[], id)
    end
    return nothing
end

function _dist_session_count()::Int
    @lock _DIST_WORKER_SESSIONS begin
        return length(_DIST_WORKER_SESSIONS[])
    end
end

function _dist_session_init_worker(sid::UInt64, init_fn, init_args::Tuple)
    payload = _with_single_blas_thread() do
        init_fn(init_args...)
    end
    _dist_session_put!(sid, payload)
    return nothing
end

function _dist_session_run_worker(worker_fn, sid::UInt64, item)
    payload = _dist_session_get(sid)
    return _with_single_blas_thread() do
        worker_fn(payload, item)
    end
end

struct _DistSessionCall{F}
    worker_fn::F
    sid::UInt64
end

@inline (c::_DistSessionCall)(item) = _dist_session_run_worker(c.worker_fn, c.sid, item)

struct _DistSingleBlasCall{F}
    fn::F
end

@inline (c::_DistSingleBlasCall)(item) = _with_single_blas_thread() do
    c.fn(item)
end

# Empty extension hooks implemented by `ext/MacroEconometricModelsDistributedExt.jl`
# (zero method overwrites during precompilation; matches NonlinearSolve/Ipopt/PATH extensions).
function _distributed_nworkers_ext end
function _distributed_map_ext end
function _distributed_session_open_ext end
function _distributed_session_map_ext end
function _distributed_session_close_ext end

@inline _distributed_available() = hasmethod(_distributed_nworkers_ext, Tuple{})

@inline function _distributed_nworkers()::Int
    _distributed_available() || return 0
    return Base.invokelatest(_distributed_nworkers_ext)::Int
end

function _validate_parallel_kwargs(parallel::Symbol,
                                   workers::Union{Nothing,AbstractVector{Int}})
    parallel in (:threads, :distributed, :auto) || throw(ArgumentError(
        "parallel must be :threads, :distributed, or :auto; got :$parallel."))
    if workers !== nothing
        isempty(workers) && throw(ArgumentError(
            "workers must be a non-empty vector of positive worker IDs or nothing."))
        all(>(0), workers) || throw(ArgumentError(
            "workers must contain positive worker IDs, got $workers."))
    end
    return nothing
end

function _resolve_parallel_backend(parallel::Symbol,
                                   workers::Union{Nothing,AbstractVector{Int}};
                                   auto_distributed::Bool=true)
    _validate_parallel_kwargs(parallel, workers)
    if parallel === :threads
        return :threads
    elseif parallel === :distributed
        _distributed_available() || throw(ArgumentError(
            "parallel=:distributed requires the Distributed stdlib to be loaded " *
            "(`using Distributed; addprocs(N); @everywhere using MacroEconometricModels`)."))
        return :distributed
    else  # :auto
        if _distributed_available() &&
           (workers !== nothing || (auto_distributed && _distributed_nworkers() > 1))
            return :distributed
        end
        return :threads
    end
end

function _distributed_map_impl(f, items::AbstractVector,
                               workers::Union{Nothing,AbstractVector{Int}})
    _distributed_available() || throw(ArgumentError(
        "parallel=:distributed requires the Distributed stdlib to be loaded " *
        "(`using Distributed; addprocs(N); @everywhere using MacroEconometricModels`)."))
    return Base.invokelatest(_distributed_map_ext, f, items, workers)
end

function _distributed_session_open(init_fn, init_args::Tuple,
                                   workers::Union{Nothing,AbstractVector{Int}})
    _distributed_available() || throw(ArgumentError(
        "parallel=:distributed requires the Distributed stdlib to be loaded " *
        "(`using Distributed; addprocs(N); @everywhere using MacroEconometricModels`)."))
    return Base.invokelatest(_distributed_session_open_ext, init_fn, init_args, workers)
end

function _distributed_session_map(worker_fn, sid::UInt64, items::AbstractVector,
                                  wpids::Vector{Int})
    _distributed_available() || throw(ArgumentError(
        "parallel=:distributed requires the Distributed stdlib to be loaded " *
        "(`using Distributed; addprocs(N); @everywhere using MacroEconometricModels`)."))
    return Base.invokelatest(_distributed_session_map_ext, worker_fn, sid, items, wpids)
end

function _distributed_session_close(sid::UInt64, wpids::Vector{Int})
    _distributed_available() || return nothing
    return Base.invokelatest(_distributed_session_close_ext, sid, wpids)
end

"""
    _parallel_map_backend(f, items; parallel=:threads, workers=nothing,
                          max_threads=nothing, threaded=true, greedy=false)

Unified parallel map hook dispatching across single-process Julia threads
(`parallel=:threads`, default) or multi-process `Distributed` workers when
`MacroEconometricModelsDistributedExt` is loaded (`parallel=:distributed`, or
`parallel=:auto` when `Distributed.nworkers() > 1`).
"""
function _parallel_map_backend(f::F, items::AbstractVector;
                               parallel::Symbol=:threads,
                               workers::Union{Nothing,AbstractVector{Int}}=nothing,
                               max_threads::Union{Nothing,Int}=nothing,
                               threaded::Bool=true,
                               greedy::Bool=false) where {F}
    backend = _resolve_parallel_backend(parallel, workers)
    n = length(items)
    n == 0 && return Any[]
    if backend === :distributed
        return _distributed_map_impl(f, items, workers)
    end
    out = Vector{Any}(undef, n)
    _parallel_for(n; threaded=threaded, greedy=greedy, max_threads=max_threads) do i
        out[i] = f(items[i])
    end
    return out
end

# =============================================================================
# Sparse LU Factorization Reuse Helper (#992)
# =============================================================================

"""
    _sparse_lu_reuse!(F_ref, cp_ref, rv_ref, B::SparseMatrixCSC{T,Int})

Return a factorization of sparse matrix `B`, reusing UMFPACK's symbolic
factorization via `SparseArrays.lu!(F, B)` when `T === Float64` and `B`'s CSC
sparsity pattern (`colptr`, `rowval`) matches the previous call. Falls back to
a fresh `SparseArrays.lu(B)` when the sparsity pattern changes (e.g., upwind
drift flips in HJB iterations) and to `LinearAlgebra.factorize(B)` for
non-`Float64` element types.
"""
function _sparse_lu_reuse!(F_ref::Base.RefValue{Any},
                           cp_ref::Base.RefValue{Vector{Int}},
                           rv_ref::Base.RefValue{Vector{Int}},
                           B::SparseMatrixCSC{T,Int}) where {T<:AbstractFloat}
    if T === Float64
        F = F_ref[]
        if F !== nothing && B.colptr == cp_ref[] && B.rowval == rv_ref[]
            SparseArrays.lu!(F, B)
            return F
        end
        F_new = SparseArrays.lu(B)
        F_ref[] = F_new
        cp_ref[] = copy(B.colptr)
        rv_ref[] = copy(B.rowval)
        return F_new
    end
    return LinearAlgebra.factorize(B)
end

# =============================================================================
# Safe Diagonal Standard Errors & Collinearity Detection (#980, #1181)
# =============================================================================

"""
    _safe_diag_se(V::AbstractMatrix{T}; warn_caller=nothing) -> Vector{float(T)}
    _safe_diag_se(d::AbstractVector{T}; warn_caller=nothing) -> Vector{float(T)}

Compute standard errors from covariance diagonal entries without silently masking
genuinely negative variances as zero. Negative entries within floating-point
round-off (`v >= -1000 * eps(float(T)) * max(scale, 1)`, where `scale` is the
maximum finite `abs(d_i)`) clamp to `0`; strictly more negative or non-finite
entries return `NaN` (emitting a single warning when `warn_caller !== nothing`).
"""
function _safe_diag_se(d::AbstractVector{T};
                       warn_caller::Union{Nothing,AbstractString}=nothing) where {T<:Real}
    Tf = float(T)
    scale = max(maximum(x -> isfinite(x) ? abs(Tf(x)) : zero(Tf), d; init=zero(Tf)), one(Tf))
    tol = Tf(1000) * eps(Tf) * scale
    out = Vector{Tf}(undef, length(d))
    n_neg = 0
    min_neg = zero(Tf)
    @inbounds for (idx, raw) in enumerate(d)
        v = Tf(raw)
        if !isfinite(v)
            out[idx] = Tf(NaN)
        elseif v >= zero(Tf)
            out[idx] = sqrt(v)
        elseif v >= -tol
            out[idx] = zero(Tf)
        else
            out[idx] = Tf(NaN)
            n_neg += 1
            if n_neg == 1 || v < min_neg
                min_neg = v
            end
        end
    end
    if n_neg > 0 && warn_caller !== nothing
        @warn "$warn_caller: $n_neg diagonal variance estimate(s) are negative (min = $min_neg, tol = -$tol); returning NaN standard error(s)."
    end
    return out
end

function _safe_diag_se(V::AbstractMatrix{T};
                       warn_caller::Union{Nothing,AbstractString}=nothing) where {T<:Real}
    return _safe_diag_se(diag(V); warn_caller=warn_caller)
end

# Compute the 2-norm condition number of column-equilibrated `X` (non-zero
# columns scaled to unit norm) so pure unit-scale mismatches do not inflate κ.
function _equilibrated_cond(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, k = size(X)
    k == 0 && return 1.0
    (n == 0 || n < k) && return Inf
    X_eq = Matrix{Float64}(undef, n, k)
    @inbounds for j in 1:k
        col = @view X[:, j]
        cn = norm(col)
        if !isfinite(cn)
            return Inf
        elseif cn == zero(T)
            fill!(@view(X_eq[:, j]), 0.0)
        else
            cn64 = Float64(cn)
            for i in 1:n
                v = Float64(col[i])
                isfinite(v) || return Inf
                X_eq[i, j] = v / cn64
            end
        end
    end
    sv = svdvals(X_eq)
    return isempty(sv) ? 1.0 : (sv[end] > 0.0 ? sv[1] / sv[end] : Inf)
end

"""
    _detect_collinear_columns(X, varnames; rtol=sqrt(eps(T))) -> (keep_mask, omitted_names, cond_est)

Order-preserving two-pass modified Gram–Schmidt collinearity detection on
column-equilibrated columns. Columns are orthogonalized sequentially in user
order `1:k`, so earlier columns (such as an intercept and primary regressors)
are retained while trailing zero or linearly dependent columns are flagged in
`keep_mask` (`false`). The effective orthogonalization threshold is
`max(T(rtol), sqrt(eps(T)))` so designs where `X'X` loses full precision are
detected reliably, and `cond_est` reports the column-equilibrated 2-norm
condition number.
"""
function _detect_collinear_columns(X::AbstractMatrix{T},
                                   varnames::AbstractVector{<:AbstractString};
                                   rtol::Real=T(1e-10)) where {T<:AbstractFloat}
    n, k = size(X)
    k == 0 && return trues(0), String[], 1.0
    length(varnames) == k || throw(DimensionMismatch(
        "_detect_collinear_columns: expected $k varnames, got $(length(varnames))."))
    col_norms = T[norm(@view X[:, j]) for j in 1:k]
    max_norm = maximum(col_norms)
    zero_tol = eps(T) * max(max_norm, one(T))
    keep_mask = trues(k)
    Q = Matrix{T}(undef, n, k)
    ncols = 0
    eff_rtol = max(T(rtol), sqrt(eps(T)))
    v = Vector{T}(undef, n)

    for j in 1:k
        cnorm = col_norms[j]
        if !isfinite(cnorm) || cnorm <= zero_tol
            keep_mask[j] = false
            continue
        end
        @inbounds for i in 1:n
            v[i] = X[i, j] / cnorm
        end
        if !all(isfinite, v)
            keep_mask[j] = false
            continue
        end
        # Second pass preserves orthogonality under finite-precision arithmetic
        for _pass in 1:2
            for i in 1:ncols
                qi = @view Q[:, i]
                v .-= dot(qi, v) .* qi
            end
        end
        res_norm = norm(v)
        if !isfinite(res_norm) || res_norm <= eff_rtol
            keep_mask[j] = false
        else
            ncols += 1
            @views Q[:, ncols] .= v ./ res_norm
        end
    end

    omitted_names = String[String(varnames[j]) for j in 1:k if !keep_mask[j]]
    cond_est = _equilibrated_cond(X)
    return keep_mask, omitted_names, cond_est
end

"""
    _resolve_collinearity(X, varnames, collinearity; caller="estimation", rtol=1e-10, emit_notes=true)

Validate `collinearity` (`:omit` or `:error`), run order-preserving equilibrated
MGS collinearity detection on `X`, and either emit a `@warn` diagnostic (`:omit`)
or throw `SingularSystemError` (`:error`). Also rejects kept submatrices whose
column-equilibrated condition number exceeds `1 / sqrt(eps(T))` under `:error`.
"""
function _resolve_collinearity(X::AbstractMatrix{T},
                               varnames::AbstractVector{<:AbstractString},
                               collinearity::Symbol;
                               caller::AbstractString="estimation",
                               rtol::Real=T(1e-10),
                               emit_notes::Bool=true) where {T<:AbstractFloat}
    collinearity in (:omit, :error) || throw(ArgumentError(
        "$caller: collinearity must be :omit or :error, got :$collinearity."))
    keep_mask, omitted_names, cond_est = _detect_collinear_columns(X, varnames; rtol=rtol)
    if !isempty(omitted_names)
        if collinearity === :error
            throw(SingularSystemError(
                "$caller: design matrix is rank-deficient (collinear columns: " *
                "$(join(omitted_names, ", "))); remove redundant regressors or pass collinearity=:omit.";
                cond=cond_est, collinear_vars=omitted_names))
        elseif emit_notes
            @warn "Collinearity detected in $caller: omitted $(join(omitted_names, ", ")) (equilibrated cond ≈ $(round(cond_est; sigdigits=3)))."
        end
    elseif collinearity === :error
        cond_kept = _equilibrated_cond(@view X[:, keep_mask])
        cond_limit = Float64(one(T) / sqrt(eps(T)))
        if !isfinite(cond_kept) || cond_kept > cond_limit
            throw(SingularSystemError(
                "$caller: design matrix is numerically near-singular after column equilibration " *
                "(equilibrated cond ≈ $(round(cond_kept; sigdigits=3)) > $(round(cond_limit; sigdigits=3))); " *
                "remove nearly collinear regressors or pass collinearity=:omit.";
                cond=cond_kept, collinear_vars=String[]))
        end
    end
    return keep_mask, omitted_names, cond_est
end

"""
    _infer_omitted_mask(X, beta, vcov_mat=nothing) -> BitVector

Recover the collinearity-omitted regressor mask for model structs that do not store
an `omitted` field (preserving JLD2 v2 struct layouts). Uses an O(k) fast path when
no entry has `iszero(beta[j])` (and `iszero(vcov_mat[j, j])` when provided), and
otherwise delegates to [`_detect_collinear_columns`](@ref) so noiseless full-rank
fits (`y = X * β` with true `β_j == 0` and `vcov == 0`) preserve full `dof = k`.
"""
function _infer_omitted_mask(X::AbstractMatrix{T},
                             beta::AbstractVector,
                             vcov_mat::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    k = length(beta)
    (k == 0 || size(X, 2) != k) && return falses(k)
    has_candidate = false
    @inbounds for j in 1:k
        v_zero = vcov_mat === nothing ||
                 (size(vcov_mat, 1) >= j && size(vcov_mat, 2) >= j && iszero(vcov_mat[j, j]))
        if iszero(beta[j]) && v_zero
            has_candidate = true
            break
        end
    end
    has_candidate || return falses(k)
    names = String["x$j" for j in 1:k]
    keep_mask, _, _ = _detect_collinear_columns(X, names)
    om = .!keep_mask
    @inbounds for j in 1:k
        if om[j]
            v_zero = vcov_mat === nothing ||
                     (size(vcov_mat, 1) >= j && size(vcov_mat, 2) >= j && iszero(vcov_mat[j, j]))
            om[j] = iszero(beta[j]) && v_zero
        end
    end
    return om
end

function _infer_omitted_mask(X::AbstractMatrix{T},
                             beta::AbstractMatrix,
                             stderr::Union{Nothing,AbstractMatrix}=nothing) where {T<:AbstractFloat}
    k = size(beta, 1)
    (k == 0 || size(X, 2) != k) && return falses(k)
    has_candidate = false
    @inbounds for j in 1:k
        s_zero = stderr === nothing ||
                 (size(stderr, 1) >= j && all(iszero, @view stderr[j, :]))
        if all(iszero, @view beta[j, :]) && s_zero
            has_candidate = true
            break
        end
    end
    has_candidate || return falses(k)
    names = String["x$j" for j in 1:k]
    keep_mask, _, _ = _detect_collinear_columns(X, names)
    om = .!keep_mask
    @inbounds for j in 1:k
        if om[j]
            s_zero = stderr === nothing ||
                     (size(stderr, 1) >= j && all(iszero, @view stderr[j, :]))
            om[j] = all(iszero, @view beta[j, :]) && s_zero
        end
    end
    return om
end

"""
    _infer_system_omitted_masks(betas, ses, vcov_mat; restricted=false) -> Vector{BitVector}

Recover per-equation collinearity-omitted column masks for multi-equation system
models (`SURModel`, `ThreeSLSModel`) that do not store design matrices or `omitted`
fields. Restricted SUR forbids collinearity (`restricted=true`) and noiseless fits
(`all(iszero, diag(vcov_mat))` or zero-SE equations/non-zero coefficients) return
all-`false` masks to preserve full `dof`.
"""
function _infer_system_omitted_masks(betas::AbstractVector{<:AbstractVector},
                                     ses::AbstractVector{<:AbstractVector},
                                     vcov_mat::AbstractMatrix;
                                     restricted::Bool=false)
    M = length(betas)
    if restricted || all(iszero, diag(vcov_mat))
        return BitVector[falses(length(betas[j])) for j in 1:M]
    end
    masks = Vector{BitVector}(undef, M)
    g_off = 0
    for j in 1:M
        bj = betas[j]
        sj = ses[j]
        kj = length(bj)
        om = falses(kj)
        # Every equation retains >= 1 regressor; all-zero SE or any nonzero coef with
        # zero SE signals a noiseless equation rather than collinear omission.
        has_nz_zero_se = any(i -> !iszero(bj[i]) && iszero(sj[i]), 1:kj)
        if !all(iszero, sj) && !has_nz_zero_se
            @inbounds for i in 1:kj
                g = g_off + i
                if iszero(bj[i]) && iszero(sj[i]) &&
                   g <= size(vcov_mat, 1) && g <= size(vcov_mat, 2) &&
                   iszero(@view vcov_mat[g, :]) && iszero(@view vcov_mat[:, g])
                    om[i] = true
                end
            end
        end
        masks[j] = om
        g_off += kj
    end
    return masks
end

"""
    _check_iv_rank(W, X_endog, Z; caller="IV estimation", rtol=1e-10) -> (rank_endog, Z_eff, keep_z)

Drop zero/collinear columns of `Z`, project `X_endog` onto `col(Z_eff)` partialed
out by `W`, and verify full numerical rank (`>= size(X_endog, 2)`). Throws
`IdentificationError` on rank deficiency.
"""
function _check_iv_rank(W::AbstractMatrix{T}, X_endog::AbstractMatrix{T},
                        Z::AbstractMatrix{T};
                        caller::AbstractString="IV estimation",
                        rtol::Real=T(1e-10)) where {T<:AbstractFloat}
    k_endog = size(X_endog, 2)
    znames = String["z$i" for i in 1:size(Z, 2)]
    keep_z, omit_z, _ = _detect_collinear_columns(Z, znames; rtol=rtol)
    Z_eff = Matrix{T}(Z[:, keep_z])
    if size(Z_eff, 2) == 0
        throw(IdentificationError(
            "$caller: all instrument columns have zero norm or are collinear; " *
            "cannot identify $k_endog endogenous regressor(s).";
            rank=0, required_rank=k_endog))
    end
    sv_z = svd(Z_eff)
    tol_z = T(rtol) * max(maximum(sv_z.S; init=zero(T)), one(T))
    rz = count(>(tol_z), sv_z.S)
    Q_z = sv_z.U[:, 1:rz]
    X_hat_endog = Q_z * (Q_z' * X_endog)

    if size(W, 2) > 0
        sv_w = svd(Matrix{T}(W))
        tol_w = T(rtol) * max(maximum(sv_w.S; init=zero(T)), one(T))
        rw = count(>(tol_w), sv_w.S)
        if rw > 0
            X_hat_w = Q_z * (Q_z' * W)
            sv_wh = svd(X_hat_w)
            rwh = count(>(tol_w), sv_wh.S)
            if rwh > 0
                Q_wh = sv_wh.U[:, 1:rwh]
                X_hat_endog = X_hat_endog - Q_wh * (Q_wh' * X_hat_endog)
            end
        end
    end

    sv_r = svdvals(X_hat_endog)
    tol_r = T(rtol) * max(norm(X_endog), one(T))
    r_endog = count(>(tol_r), sv_r)
    if r_endog < k_endog
        detail = isempty(omit_z) ? "" : " Zero/collinear instrument column(s): $(join(omit_z, ", "))."
        throw(IdentificationError(
            "$caller: rank condition violated — projected endogenous design has numerical rank " *
            "$r_endog < $k_endog endogenous regressor(s).$detail Provide linearly independent relevant instruments.";
            rank=r_endog, required_rank=k_endog))
    end
    return r_endog, Z_eff, keep_z
end
