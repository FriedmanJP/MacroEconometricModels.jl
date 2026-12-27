# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Structural identification: Cholesky, sign restrictions, narrative, long-run, proxy, Arias et al. (2018).
"""


# =============================================================================
# Cholesky Identification
# =============================================================================

"""
    identify_cholesky(model::VARModel{T}) -> Matrix{T}

Identify structural shocks via recursive Cholesky ordering of the reduced-form
innovation covariance matrix ``\\Sigma = L L'``.

# Arguments
- `model::VARModel{T}`: estimated reduced-form VAR model.

# Returns
- `Matrix{T}`: ``n \\times n`` identity rotation matrix ``Q = I_n`` such that ``B_0 = L Q = L``.

# See Also
[`cholesky_factor`](@ref), [`compute_Q`](@ref)
"""
identify_cholesky(model::VARModel{T}) where {T<:AbstractFloat} =
    Matrix{T}(I, nvars(model), nvars(model))

"""
    cholesky_factor(model::VARModel{T}) -> Matrix{T}

Compute the lower-triangular Cholesky factor ``L`` of the reduced-form innovation
covariance matrix ``\\Sigma = L L'`` using `safe_cholesky`.

# Arguments
- `model::VARModel{T}`: estimated reduced-form VAR model.

# Returns
- `Matrix{T}`: ``n \\times n`` lower-triangular impact matrix ``L``.

# See Also
[`identify_cholesky`](@ref), [`compute_irf`](@ref)
"""
cholesky_factor(model::VARModel{T}) where {T<:AbstractFloat} = safe_cholesky(model.Sigma)

_default_shock_names(n::Integer) = ["Shock $j" for j in 1:n]

# =============================================================================
# External-instrument (proxy) identification
# =============================================================================

"""
    ProxySVARResult{T<:AbstractFloat} <: AbstractAnalysisResult

Proxy / external-instrument SVAR identification result (Mertens & Ravn 2013; Stock &
Watson 2018). The first `k` columns of `Q` (after `shocks` placement) are
identified; remaining columns are an orthogonal complement (`is_partial=true`
when `k < n`).

# Fields
- `Q::Matrix{T}`: ``n \\times n`` rotation / scaling matrix (identified columns placed at `shocks`, completed by an orthogonal complement).
- `B0::Matrix{T}`: ``n \\times n`` structural impact matrix ``B_0 = L Q``.
- `k::Int`: number of external instruments (identified structural shocks).
- `first_stage_F::T`: first-stage relevance F-statistic (values below `10` indicate a weak instrument).
- `reliability::T`: Mertens–Ravn instrument reliability measure in ``[0, 1]``.
- `instrument_names::Vector{String}`: names of the external instruments.
- `varnames::Vector{String}`: endogenous VAR variable names.
- `shock_names::Vector{String}`: structural shock names.
- `is_partial::Bool`: `true` when `k < n` (only a subset of shocks is identified).
- `shocks::Vector{Int}`: 1-based column indices in `B0` / `Q` corresponding to the `k` identified proxy shocks.

# See Also
[`identify_proxy`](@ref), [`proxy_ar_band`](@ref)
"""
struct ProxySVARResult{T<:AbstractFloat} <: AbstractAnalysisResult
    Q::Matrix{T}
    B0::Matrix{T}
    k::Int
    first_stage_F::T
    reliability::T
    instrument_names::Vector{String}
    varnames::Vector{String}
    shock_names::Vector{String}
    is_partial::Bool
    shocks::Vector{Int}
end

function _infer_proxy_shock_indices(Q::AbstractMatrix, k::Int, shock_names::Vector{String})
    n = size(Q, 2)
    k >= n && return collect(1:n)
    non_unit = [j for j in 1:n if abs(norm(@view(Q[:, j])) - 1.0) > 1e-6]
    length(non_unit) == k && return non_unit
    by_proxy = [j for (j, s) in enumerate(shock_names) if occursin("Proxy", s)]
    length(by_proxy) == k && return by_proxy
    by_non_unid = [j for (j, s) in enumerate(shock_names) if !startswith(s, "Unidentified")]
    length(by_non_unid) == k && return by_non_unid
    return collect(1:min(k, n))
end

function ProxySVARResult{T}(Q::Matrix{T}, B0::Matrix{T}, k::Int,
                            first_stage_F::T, reliability::T,
                            instrument_names::Vector{String}, varnames::Vector{String},
                            shock_names::Vector{String}, is_partial::Bool) where {T<:AbstractFloat}
    return ProxySVARResult{T}(
        Q, B0, k, first_stage_F, reliability,
        instrument_names, varnames, shock_names, is_partial,
        _infer_proxy_shock_indices(Q, k, shock_names),
    )
end

function ProxySVARResult(Q::AbstractMatrix{T}, B0::AbstractMatrix{T}, k::Int,
                         first_stage_F::Real, reliability::Real,
                         instrument_names::Vector{String}, varnames::Vector{String},
                         shock_names::Vector{String}, is_partial::Bool,
                         shocks::AbstractVector{<:Integer}=_infer_proxy_shock_indices(Q, k, shock_names)) where {T<:AbstractFloat}
    return ProxySVARResult{T}(
        Matrix{T}(Q), Matrix{T}(B0), k, T(first_stage_F), T(reliability),
        Vector{String}(instrument_names), Vector{String}(varnames),
        Vector{String}(shock_names), is_partial, Vector{Int}(shocks),
    )
end

function Base.show(io::IO, r::ProxySVARResult{T}) where {T}
    n = size(r.B0, 1)
    spec = Any[
        "Variables"        n;
        "Instruments (k)"  r.k;
        "Partial"          r.is_partial ? "Yes" : "No";
        "First-stage F"    _fmt(r.first_stage_F; digits=2);
        "Reliability"      _fmt(r.reliability; digits=3);
        "Instruments"      join(r.instrument_names, ", ")
    ]
    _pretty_table(io, spec;
        title = "Proxy SVAR Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _matrix_table(io, r.B0, "Structural Impact Matrix (B₀)";
        row_labels=r.varnames,
        col_labels=r.shock_names)
    r.first_stage_F < T(10) && println(io,
        "Weak instrument: first-stage F < 10 (Montiel Olea, Stock & Watson 2021).")
    r.is_partial && println(io,
        "Partial identification: FEVD/HD of unidentified shocks are not identified.")
    return nothing
end

"""
    identify_proxy(model::VARModel, z::AbstractVector;
                   normalize::Int=1, normalize_value::Real=1) -> NamedTuple

External-instrument identification of the first structural shock (Stock & Watson
2012; Mertens & Ravn 2013). `z` is aligned to the VAR residual sample (`T_eff`
rows, or the full `T` with the first `p` observations dropped). Missing/`NaN`
rows are dropped pairwise.

# Keyword Arguments
- `normalize::Int=1`: index of the variable whose contemporaneous impact response is normalized.
- `normalize_value::Real=1`: target impact response of variable `normalize` to the identified shock.

# Returns
- `NamedTuple`: `(Q, b1, first_stage_F, z_eff)` where `Q` is the rotation matrix with the first column identified, `b1` is the normalized impact vector, and `first_stage_F` is the first-stage OLS F-statistic (warns if below `10`).
"""
function identify_proxy(model::VARModel{T}, z::AbstractVector;
                        normalize::Int=1, normalize_value::Real=one(T),
                        kwargs...) where {T<:AbstractFloat}
    isempty(kwargs) || throw(ArgumentError(
        "identify_proxy: unknown keyword argument(s): $(join(keys(kwargs), ", "))"))
    n = nvars(model)
    (1 <= normalize <= n) || throw(ArgumentError("normalize must be in 1:$n"))
    U = model.U
    T_eff = size(U, 1)
    z_eff = _align_instrument(z, size(model.Y, 1), model.p, T_eff, T)
    mask = [isfinite(z_eff[t]) && all(isfinite, @view U[t, :]) for t in 1:T_eff]
    count(mask) < 8 && throw(ArgumentError("instrument has too few finite observations"))
    Uu = U[mask, :]
    zz = z_eff[mask]
    zc = zz .- mean(zz)
    Uc = Uu .- mean(Uu; dims=1)
    nobs = length(zz)
    Suz = vec(Uc' * zc) / T(nobs - 1)
    P = safe_cholesky(model.Sigma)
    denom = Suz[normalize]
    abs(denom) < T(1e-12) && throw(ArgumentError(
        "instrument is uncorrelated with residual $normalize; cannot normalise"))
    b1 = Suz ./ denom .* T(normalize_value)
    Q = _complete_proxy_Q(P, b1, n, T)
    B0 = P * Q
    scale = B0[normalize, 1]
    abs(scale) < T(1e-12) && throw(ArgumentError("proxy impact on the normalising variable is zero"))
    Q[:, 1] .*= T(normalize_value) / scale
    Fstat = _proxy_first_stage_F(Uu, reshape(zz, :, 1), normalize)
    if Fstat < T(10)
        @warn "Weak instrument: first-stage F = $(round(Fstat, digits=2)) < 10 (Montiel Olea, Stock & Watson 2021)"
    end
    (Q=Q, b1=Vector{T}(b1), first_stage_F=T(Fstat), z_eff=Vector{T}(z_eff))
end

"""
    identify_proxy(model::VARModel, Z::AbstractMatrix;
                   shocks=1:size(Z, 2), normalize::Symbol=:unit_effect,
                   align::Bool=true, normalize_var::Int=1,
                   instrument_names=nothing, shock_names=nothing) -> ProxySVARResult

Proxy SVAR with `k = size(Z, 2)` instruments for `k` shocks (Mertens & Ravn 2013,
Appendix A). `k = 1` is the closed form; `k > 1` identifies the column space of
the instrumented impacts up to a `k × k` rotation. Missing/`NaN` rows are dropped
pairwise when `align=true`.

# Keyword Arguments
- `shocks=1:size(Z, 2)`: target column indices in `Q` / `B0` where the `k` identified shocks are placed.
- `normalize::Symbol=:unit_effect`: `:unit_effect` scales identified column `j` so variable `normalize_var` (`k = 1`) or variable `j` (`k > 1`) responds by one on impact; `:unit_variance` returns an orthogonal `Q` with `B₀ = chol(Σ) Q`.
- `align::Bool=true`: drop missing/`NaN` rows pairwise across VAR residuals and `Z`.
- `normalize_var::Int=1`: variable index normalized to unit impact when `k == 1` and `normalize == :unit_effect`.
- `instrument_names::Union{Nothing,Vector{String}}=nothing`: optional length-`k` vector of external instrument labels.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.
"""
function identify_proxy(model::VARModel{T}, Z::AbstractMatrix;
                        shocks=1:size(Z, 2),
                        normalize::Symbol=:unit_effect,
                        align::Bool=true,
                        normalize_var::Int=1,
                        normalize_value::Real=one(T),
                        instrument_names::Union{Nothing,Vector{String}}=nothing,
                        shock_names::Union{Nothing,Vector{String}}=nothing,
                        kwargs...) where {T<:AbstractFloat}
    isempty(kwargs) || throw(ArgumentError(
        "identify_proxy: unknown keyword argument(s): $(join(keys(kwargs), ", "))"))
    n = nvars(model)
    k = size(Z, 2)
    k < 1 && throw(ArgumentError("need at least one instrument"))
    k > n && throw(ArgumentError("k=$k instruments exceeds n=$n variables"))
    normalize in (:unit_effect, :unit_variance) || throw(ArgumentError(
        "normalize must be :unit_effect or :unit_variance, got :$normalize"))
    sh = collect(Int, shocks)
    length(sh) == k || throw(ArgumentError("shocks must have length k=$k"))
    allunique(sh) || throw(ArgumentError("shocks must be unique"))
    all(1 .<= sh .<= n) || throw(ArgumentError("shocks must be in 1:$n"))
    (1 <= normalize_var <= n) || throw(ArgumentError("normalize_var must be in 1:$n"))

    Uu, ZZ, _, nobs = _proxy_complete_cases(model, Z; align=align)
    Uc = Uu .- mean(Uu; dims=1)
    Zc = ZZ .- mean(ZZ; dims=1)
    df = T(nobs - 1)
    Suz = Matrix{T}((Uc' * Zc) / df)
    Sigmaz = Matrix{T}((Zc' * Zc) / df)
    P = safe_cholesky(model.Sigma)

    if k == 1
        if normalize === :unit_variance
            Qid = _complete_proxy_Q(P, Suz, n, T)
        else
            denom = Suz[normalize_var, 1]
            abs(denom) < T(1e-12) && throw(ArgumentError(
                "instrument is uncorrelated with residual $normalize_var; cannot normalise"))
            b1 = vec(Suz) ./ denom
            Qid = _complete_proxy_Q(P, b1, n, T)
        end
    else
        # Mertens & Ravn (2013, Appendix A) k > 1 lower-triangular ordering on top k×k block:
        # 1) Orthonormal basis Uk for colspace(P \ Suz)
        # 2) Rotate by G ∈ O(k) via QR of (P * Uk)[1:k, :]' so (P * Uk * G)[1:k, 1:k] is
        #    LOWER-TRIANGULAR with positive diagonal (unique and invariant to Z -> Z * M).
        Qk_raw = P \ Suz
        Fk = qr(Qk_raw)
        Uk = Matrix{T}(Fk.Q)[:, 1:k]
        B_basis = P * Uk
        F_top = qr(Matrix{T}(transpose(B_basis[1:k, :])))
        for j in 1:k
            abs(F_top.R[j, j]) < T(1e-12) && throw(ArgumentError(
                "proxy instruments are rank-deficient for the first $k residuals"))
        end
        G = Matrix{T}(F_top.Q)
        sg = [F_top.R[j, j] < zero(T) ? -one(T) : one(T) for j in 1:k]
        G = G * Diagonal(sg)
        Q_unit_k = Uk * G
        if k == n
            Qid = Q_unit_k
        else
            F_comp = svd(Matrix{T}(transpose(Q_unit_k)); full=true)
            Q_comp = Matrix{T}(transpose(F_comp.Vt))[:, (k + 1):n]
            Qid = hcat(Q_unit_k, Q_comp)
        end
    end

    Btmp = P * Qid
    if normalize === :unit_effect
        for j in 1:k
            i = k == 1 ? normalize_var : j
            sc = Btmp[i, j]
            abs(sc) < T(1e-12) && throw(ArgumentError(
                "proxy impact on the normalising variable is zero"))
            Qid[:, j] .*= T(normalize_value) / sc
        end
    else
        for j in 1:k
            i = k == 1 ? normalize_var : j
            Btmp[i, j] < 0 && (Qid[:, j] .*= -one(T))
        end
    end

    Q = _place_proxy_columns(Qid, sh, n, k)
    B0 = P * Q

    Fstat = k == 1 ? _proxy_first_stage_F(Uu, ZZ, normalize_var) :
                     minimum(_proxy_first_stage_F(Uu, ZZ, j) for j in 1:k)
    if Fstat < T(10)
        @warn "Weak instrument: first-stage F = $(round(Fstat, digits=2)) < 10 (Montiel Olea, Stock & Watson 2021)"
    end
    rel = _proxy_reliability(Suz, Matrix{T}((Uc' * Uc) / df), Sigmaz)

    inames = something(instrument_names, ["z$i" for i in 1:k])
    length(inames) == k || throw(ArgumentError("instrument_names must have length k=$k"))
    snames = something(shock_names, _default_proxy_shock_names(n, k, sh))
    length(snames) == n || throw(ArgumentError("shock_names must have length n=$n"))

    return ProxySVARResult{T}(
        Matrix{T}(Q), Matrix{T}(B0), k, T(Fstat), T(rel),
        Vector{String}(inames), copy(model.varnames),
        Vector{String}(snames), k < n, Vector{Int}(sh),
    )
end

"""
    identify_proxy(model::VARModel; instrument=nothing, instruments=nothing,
                   instrument_names=nothing, shock_names=nothing, kwargs...) -> ProxySVARResult

Keyword dispatch for external-instrument SVAR identification. Accepts `instrument` or
`instruments` (as a 1D vector or 2D matrix) and delegates to the matrix estimator.
"""
function identify_proxy(model::VARModel{T};
                        instrument=nothing,
                        instruments=nothing,
                        instrument_names::Union{Nothing,Vector{String}}=nothing,
                        shock_names::Union{Nothing,Vector{String}}=nothing,
                        kwargs...) where {T<:AbstractFloat}
    inst = instruments !== nothing ? instruments : instrument
    inst === nothing && throw(ArgumentError(
        "identify_proxy requires instrument or instruments keyword argument",
    ))
    Z = inst isa AbstractVector ? reshape(inst, :, 1) : inst
    return identify_proxy(
        model, Z;
        instrument_names=instrument_names,
        shock_names=shock_names,
        kwargs...,
    )
end

function _default_proxy_shock_names(n::Int, k::Int, sh::Vector{Int})
    sn = Vector{String}(undef, n)
    fill!(sn, "")
    for j in 1:k
        sn[sh[j]] = k == 1 ? "Proxy" : "Proxy $j"
    end
    u = 1
    for i in 1:n
        if isempty(sn[i])
            sn[i] = "Unidentified $u"
            u += 1
        end
    end
    sn
end

function _coerce_missing_val(::Type{T}, x) where {T<:AbstractFloat}
    ismissing(x) && return T(NaN)
    x isa Real && return T(x)
    throw(ArgumentError("instrument entries must be Real or Missing, got $(typeof(x))"))
end

function _proxy_complete_cases(model::VARModel{T}, Z::AbstractMatrix;
                               align::Bool=true) where {T<:AbstractFloat}
    U = model.U
    T_eff = size(U, 1)
    T_obs = size(model.Y, 1)
    p = model.p
    Z_eff = if align
        _align_instrument(Z, T_obs, p, T_eff, T)
    else
        size(Z, 1) == T_eff || throw(ArgumentError(
            "align=false requires instruments with $T_eff rows (residual sample); got $(size(Z, 1))"))
        T[_coerce_missing_val(T, Z[i, j]) for i in axes(Z, 1), j in axes(Z, 2)]
    end
    mask = [all(isfinite, @view Z_eff[t, :]) && all(isfinite, @view U[t, :]) for t in 1:T_eff]
    count(mask) < 8 && throw(ArgumentError("instrument has too few finite observations"))
    Uu = U[mask, :]
    ZZ = Z_eff[mask, :]
    Uu, ZZ, Z_eff, size(ZZ, 1)
end

function _proxy_first_stage_F(Uc::AbstractMatrix{T}, Zc::AbstractMatrix{T},
                              i_norm::Int) where {T<:AbstractFloat}
    y = Vector{T}(@view Uc[:, i_norm])
    controls = Matrix{T}(undef, length(y), 0)
    first_stage_regression(y, Zc, controls).F_stat
end

function _proxy_reliability(Suz::AbstractMatrix{T}, Sigma::AbstractMatrix{T},
                            Sigmaz::AbstractMatrix{T}) where {T<:AbstractFloat}
    Sinv = Matrix{T}(robust_inv(Hermitian(Matrix{T}(Sigma))))
    G = Suz' * Sinv * Suz
    Zinv = Matrix{T}(robust_inv(Hermitian(Matrix{T}(Sigmaz))))
    Rmat = G * Zinv
    k = size(Rmat, 1)
    val = tr(Rmat) / T(k)
    T(clamp(real(val), zero(T), one(T)))
end

function _place_proxy_columns(Q::AbstractMatrix{T}, shocks::Vector{Int},
                              n::Int, k::Int) where {T}
    shocks == collect(1:k) && return Q
    Qout = similar(Q)
    used = falses(n)
    for j in 1:k
        Qout[:, shocks[j]] = Q[:, j]
        used[shocks[j]] = true
    end
    c = k + 1
    for i in 1:n
        if !used[i]
            Qout[:, i] = Q[:, c]
            c += 1
        end
    end
    Qout
end

function _align_instrument(z::AbstractVector, T_obs::Int, p::Int, T_eff::Int,
                           ::Type{T}=Float64) where {T<:AbstractFloat}
    n = length(z)
    out = if n == T_eff
        T[_coerce_missing_val(T, z[i]) for i in eachindex(z)]
    elseif n == T_obs
        T[_coerce_missing_val(T, z[i]) for i in (firstindex(z) + p):lastindex(z)]
    else
        throw(ArgumentError(
            "instrument length $n must equal residual sample $T_eff or full sample $T_obs"))
    end
    return out
end

function _align_instrument(Z::AbstractMatrix, T_obs::Int, p::Int, T_eff::Int,
                           ::Type{T}=Float64) where {T<:AbstractFloat}
    nrows = size(Z, 1)
    if nrows == T_eff
        return T[_coerce_missing_val(T, Z[i, j]) for i in axes(Z, 1), j in axes(Z, 2)]
    elseif nrows == T_obs
        return T[_coerce_missing_val(T, Z[i, j]) for i in (first(axes(Z, 1)) + p):last(axes(Z, 1)), j in axes(Z, 2)]
    else
        throw(ArgumentError(
            "instrument rows $nrows must equal residual sample $T_eff or full sample $T_obs"))
    end
end

"""Dual-compatible vector recursion `v_h = Φ_h(B) * gamma` for MSW (2021) SVAR-IV AR bands."""
function _svar_phi_dot_gamma(b_vec::AbstractVector{S}, gamma::AbstractVector{T},
                             n::Int, p::Int, horizon::Int) where {S,T}
    k = 1 + n * p
    Bmat = reshape(b_vec, k, n)
    A_mats = [transpose(@view Bmat[(2 + (l - 1) * n):(1 + l * n), :]) for l in 1:p]
    V = Vector{Vector{S}}(undef, horizon + 1)
    V[1] = S.(gamma)
    for h in 1:horizon
        vh = zeros(S, n)
        for l in 1:min(h, p)
            vh .+= A_mats[l] * V[h - l + 1]
        end
        V[h + 1] = vh
    end
    reduce(vcat, V)
end

"""Sample covariance of 2-column influence matrix (White if bw == 0, Newey–West Bartlett if bw > 0)."""
function _msw_2x2_cov(psi_num::AbstractVector{T}, psi_den::AbstractVector{T}, bw::Int) where {T<:AbstractFloat}
    Te = length(psi_num)
    v11 = dot(psi_num, psi_num) / T(Te)
    v12 = dot(psi_num, psi_den) / T(Te)
    v22 = dot(psi_den, psi_den) / T(Te)
    if bw > 0
        for l in 1:min(bw, Te - 1)
            w = one(T) - T(l) / T(bw + 1)
            g11 = dot(@view(psi_num[(l + 1):Te]), @view(psi_num[1:(Te - l)])) / T(Te)
            g22 = dot(@view(psi_den[(l + 1):Te]), @view(psi_den[1:(Te - l)])) / T(Te)
            g12 = (dot(@view(psi_num[(l + 1):Te]), @view(psi_den[1:(Te - l)])) +
                   dot(@view(psi_den[(l + 1):Te]), @view(psi_num[1:(Te - l)]))) / T(Te)
            v11 += T(2) * w * g11
            v22 += T(2) * w * g22
            v12 += w * g12
        end
    end
    # Return asymptotic variance of √T-scaled mean divided by T (finite-sample scale 1/Te)
    (max(v11 / T(Te), zero(T)), v12 / T(Te), max(v22 / T(Te), zero(T)))
end

"""
    proxy_ar_band(model::VARModel, z;
                  horizon::Int=0, normalize_var::Int=1,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  n_grid::Int=401, span::Real=20, bandwidth::Int=0,
                  responses=nothing) -> LPIVARBand

Weak-instrument-robust Montiel Olea, Stock & Watson (2021) Anderson–Rubin confidence
bands for a `k = 1` Proxy SVAR (`SVAR-IV`).

Inverts the exact quadratic Anderson–Rubin test of
``H_0: e_i' \\Phi_h(A) \\Gamma - \\lambda \\Gamma_{k_{\\mathrm{norm}}} = 0``
accounting for joint estimation uncertainty in reduced-form VAR coefficients ``B``
and instrument covariances ``\\Gamma = \\mathrm{Cov}(u_t, z_t)`` (Fieller/MSW closed form,
never truncating unbounded rays). Point estimates match `irf(model; method=:proxy)`
identically at every horizon.

# Keyword Arguments
- `horizon::Int=0`: maximum impulse-response horizon (`h = 0, ..., horizon`).
- `normalize_var::Int=1`: index of the endogenous variable normalized to unit contemporaneous effect.
- `conf_level::Real=DEFAULT_CI_MACRO`: confidence level for the Anderson–Rubin confidence set (default `0.68`).
- `n_grid::Int=401`: retained for API compatibility (analytical Fieller/MSW inversion is exact).
- `span::Real=20`: retained for API compatibility.
- `bandwidth::Int=0`: Newey–West HAC truncation lag (`0` uses White/EHW covariance per MSW 2021).
- `responses=nothing`: optional subset of response variable indices to evaluate (`nothing` evaluates all variables).
"""
function proxy_ar_band(model::VARModel{T}, z;
                       horizon::Int=0, normalize_var::Int=1,
                       conf_level::Real=DEFAULT_CI_MACRO,
                       n_grid::Int=401, span::Real=20, bandwidth::Int=0,
                       responses=nothing) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    horizon >= 0 || throw(ArgumentError("horizon must be ≥ 0, got $horizon"))
    bandwidth >= 0 || throw(ArgumentError("bandwidth must be ≥ 0, got $bandwidth"))
    Z = if z isa AbstractVector
        reshape(T[_coerce_missing_val(T, z[i]) for i in eachindex(z)], :, 1)
    else
        T[_coerce_missing_val(T, z[i, j]) for i in axes(z, 1), j in axes(z, 2)]
    end
    size(Z, 2) == 1 || throw(ArgumentError("Anderson-Rubin bands require k=1 instrument"))
    Y = model.Y
    T_obs = size(Y, 1)
    n = nvars(model)
    p = model.p
    T_eff = size(model.U, 1)
    T_eff >= 8 || throw(ArgumentError("proxy_ar_band requires at least 8 effective observations"))
    Z_eff = _align_instrument(Z, T_obs, p, T_eff, T)
    any(!isfinite, Z_eff) && throw(ArgumentError(
        "proxy_ar_band requires a fully observed instrument; drop missing rows first"))
    any(!isfinite, Y) && throw(ArgumentError("proxy_ar_band requires fully observed Y"))
    (1 <= normalize_var <= n) || throw(ArgumentError(
        "normalize_var must be in 1:$n"))

    resp_idx = if responses === nothing
        collect(1:n)
    else
        ri = collect(Int, responses)
        isempty(ri) && throw(ArgumentError("responses must be nonempty"))
        all(r -> 1 <= r <= n, ri) || throw(ArgumentError("responses must be in 1:$n"))
        ri
    end
    n_resp = length(resp_idx)

    # Joint SVAR-IV influence functions (Montiel Olea, Stock & Watson 2021, §2.2 & Prop. 2)
    U = Matrix{T}(model.U)
    _, X = construct_var_matrices(Y, p)
    k_var = size(X, 2)
    zc = vec(Z_eff) .- mean(Z_eff)
    Sxx_inv = Matrix{T}(robust_inv(Symmetric(Matrix{T}((transpose(X) * X) / T(T_eff))); silent=true))
    # FWL residualized instrument z̃ = zc - X * ((X'X)⁻¹ X' zc) captures ∂Γ/∂B exactly
    w_zx = Sxx_inv * ((transpose(X) * zc) / T(T_eff))
    z_tilde = zc .- X * w_zx
    gamma_hat = vec((transpose(U) * z_tilde) / T(T_eff))
    # Influence of Γ̂: ψ_{Γ,t} = u_t z̃_t - Γ̂
    psi_gamma = U .* z_tilde .- transpose(gamma_hat)

    Phi = ma_coefficients(model, horizon + 1)
    J_B = ForwardDiff.jacobian(bv -> _svar_phi_dot_gamma(bv, gamma_hat, n, p, horizon),
                               vec(Matrix{T}(model.B)))

    crit = T(quantile(Chisq(1), Float64(lv)))
    z_crit = sqrt(crit)
    b_hat = gamma_hat[normalize_var]
    psi_den = @view psi_gamma[:, normalize_var]

    H1 = horizon + 1
    lower = fill(T(NaN), H1, n_resp)
    upper = fill(T(NaN), H1, n_resp)
    sets = Matrix{Vector{Tuple{T,T}}}(undef, H1, n_resp)
    bounded = fill(false, H1, n_resp)
    is_empty = fill(false, H1, n_resp)
    wald_lower = fill(T(NaN), H1, n_resp)
    wald_upper = fill(T(NaN), H1, n_resp)
    point = zeros(T, H1, n_resp)
    bw_mat = fill(bandwidth, H1, n_resp)

    for h in 0:horizon
        Phi_h = Phi[h + 1]
        a_vec = Phi_h * gamma_hat
        for (ci, resp_i) in enumerate(resp_idx)
            row_idx = h + 1
            if h == 0 && resp_i == normalize_var
                point[row_idx, ci] = one(T)
                lower[row_idx, ci] = one(T)
                upper[row_idx, ci] = one(T)
                sets[row_idx, ci] = Tuple{T,T}[(one(T), one(T))]
                bounded[row_idx, ci] = true
                is_empty[row_idx, ci] = false
                wald_lower[row_idx, ci] = one(T)
                wald_upper[row_idx, ci] = one(T)
                continue
            end
            a_hat = a_vec[resp_i]
            lam_hat = abs(b_hat) > T(1e-14) ? a_hat / b_hat : T(NaN)
            point[row_idx, ci] = lam_hat

            # Influence function of a_hat = e_i' Φ_h(B̂) Γ̂:
            # ψ_{num,t} = (e_i' Φ_h) ψ_{Γ,t} + (∂a_hat / ∂vec(B))' ψ_{B,t}
            psi_num = psi_gamma * Vector{T}(@view Phi_h[resp_i, :])
            if h > 0
                jrow = h * n + resp_i
                G_mat = reshape(@view(J_B[jrow, :]), k_var, n)
                S_G = Sxx_inv * G_mat
                XSG = X * S_G
                @inbounds for t in 1:T_eff
                    acc = zero(T)
                    for c in 1:n
                        acc += XSG[t, c] * U[t, c]
                    end
                    psi_num[t] += acc
                end
            end

            v11, v12, v22 = _msw_2x2_cov(psi_num, psi_den, bandwidth)
            if isfinite(lam_hat) && abs(b_hat) > T(1e-14)
                se_w = sqrt(max((v11 - T(2) * lam_hat * v12 + lam_hat^2 * v22) / (b_hat^2), zero(T)))
                wald_lower[row_idx, ci] = lam_hat - z_crit * se_w
                wald_upper[row_idx, ci] = lam_hat + z_crit * se_w
            end

            # Exact Fieller / MSW (2021) Prop. 2 quadratic inversion: A λ² + B λ + C ≤ 0
            A_q = b_hat^2 - crit * v22
            B_q = -T(2) * (a_hat * b_hat - crit * v12)
            C_q = a_hat^2 - crit * v11
            disc = B_q^2 - T(4) * A_q * C_q

            if A_q > T(1e-15)
                sd = sqrt(max(disc, zero(T)))
                r1 = (-B_q - sd) / (T(2) * A_q)
                r2 = (-B_q + sd) / (T(2) * A_q)
                lo_r, hi_r = min(r1, r2), max(r1, r2)
                lower[row_idx, ci] = lo_r
                upper[row_idx, ci] = hi_r
                sets[row_idx, ci] = Tuple{T,T}[(lo_r, hi_r)]
                bounded[row_idx, ci] = true
            elseif A_q < -T(1e-15)
                if disc <= zero(T)
                    lower[row_idx, ci] = T(-Inf)
                    upper[row_idx, ci] = T(Inf)
                    sets[row_idx, ci] = Tuple{T,T}[(T(-Inf), T(Inf))]
                    bounded[row_idx, ci] = false
                else
                    sd = sqrt(disc)
                    r1 = (-B_q + sd) / (T(2) * A_q)
                    r2 = (-B_q - sd) / (T(2) * A_q)
                    lo_ray, hi_ray = min(r1, r2), max(r1, r2)
                    lower[row_idx, ci] = T(-Inf)
                    upper[row_idx, ci] = T(Inf)
                    sets[row_idx, ci] = Tuple{T,T}[(T(-Inf), lo_ray), (hi_ray, T(Inf))]
                    bounded[row_idx, ci] = false
                end
            else
                if abs(B_q) > T(1e-15)
                    r0 = -C_q / B_q
                    if B_q > zero(T)
                        lower[row_idx, ci] = T(-Inf)
                        upper[row_idx, ci] = r0
                        sets[row_idx, ci] = Tuple{T,T}[(T(-Inf), r0)]
                    else
                        lower[row_idx, ci] = r0
                        upper[row_idx, ci] = T(Inf)
                        sets[row_idx, ci] = Tuple{T,T}[(r0, T(Inf))]
                    end
                    bounded[row_idx, ci] = false
                else
                    if C_q <= zero(T)
                        lower[row_idx, ci] = T(-Inf)
                        upper[row_idx, ci] = T(Inf)
                        sets[row_idx, ci] = Tuple{T,T}[(T(-Inf), T(Inf))]
                        bounded[row_idx, ci] = false
                    else
                        is_empty[row_idx, ci] = true
                        sets[row_idx, ci] = Tuple{T,T}[]
                        bounded[row_idx, ci] = true
                    end
                end
            end
        end
    end

    response_names = String[model.varnames[r] for r in resp_idx]
    shock_name = model.varnames[normalize_var]
    LPIVARBand{T}(lower, upper, sets, bounded, is_empty, wald_lower, wald_upper,
                  point, bw_mat, horizon, T(lv), crit, 1, response_names, shock_name)
end

function _ols_first_stage_F(y::AbstractVector{T}, zc::AbstractVector{T}) where {T<:AbstractFloat}
    n = length(y)
    n < 3 && return zero(T)
    denom = dot(zc, zc)
    denom <= zero(T) && return zero(T)
    b = dot(zc, y) / denom
    fitted = b .* zc
    yc = y .- mean(y)
    sse = dot(yc - fitted, yc - fitted)
    ssr = dot(fitted, fitted)
    sse <= zero(T) && return T(Inf)
    T((ssr / 1) / (sse / (n - 2)))
end

function _complete_proxy_Q(P::AbstractMatrix{T}, b1::AbstractVector{T}, n::Int, ::Type{T}) where {T}
    q1 = P \ b1
    nrm = norm(q1)
    nrm < T(1e-12) && throw(ArgumentError("proxy impact column is numerically zero"))
    M = Matrix{T}(I, n, n)
    M[:, 1] = q1 ./ nrm
    Fq = qr(M)
    Q = Matrix{T}(Fq.Q)
    s = [Fq.R[i, i] < zero(T) ? -one(T) : one(T) for i in 1:n]
    Q * Diagonal(s)
end

function _complete_proxy_Q(P::AbstractMatrix{T}, Bcols::AbstractMatrix{T}, n::Int, ::Type{T}) where {T}
    k = size(Bcols, 2)
    k == 1 && return _complete_proxy_Q(P, vec(Bcols), n, T)
    size(Bcols, 1) == n || throw(ArgumentError("proxy impact has incompatible size"))
    (1 <= k <= n) || throw(ArgumentError("proxy impact has incompatible size"))
    Qk = P \ Bcols
    Fk = qr(Qk)
    Qon = Matrix{T}(Fk.Q)
    sk = [i <= k && Fk.R[i, i] < zero(T) ? -one(T) : one(T) for i in 1:k]
    M = Matrix{T}(I, n, n)
    M[:, 1:k] = Qon[:, 1:k] * Diagonal(sk)
    Fq = qr(M)
    Q = Matrix{T}(Fq.Q)
    s = [Fq.R[i, i] < zero(T) ? -one(T) : one(T) for i in 1:n]
    Q * Diagonal(s)
end

# =============================================================================
# Random Orthogonal Matrix
# =============================================================================

"""
    generate_Q(n::Int, ::Type{T}=Float64;
               rng::AbstractRNG=Random.default_rng(),
               seed::Union{Integer,Nothing}=nothing) -> Matrix{T}

Generate a Haar-uniform random orthogonal matrix ``Q \\in O(n)`` via QR decomposition.

For small `n ≤ 16`, uses in-place pure-Julia re-orthogonalized modified Gram-Schmidt
(exact Mezzadri 2007 Haar measure with positive `R` diagonal) to avoid OpenBLAS/LAPACK
mutex contention inside multi-threaded BVAR sign-restriction loops.

# Keyword Arguments
- `rng::AbstractRNG=Random.default_rng()`: random number generator for the standard normal draw.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function generate_Q(n::Int, ::Type{T}=Float64; rng::AbstractRNG=Random.default_rng(),
                    seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    X = randn(rng, T, n, n)
    if n <= 16
        Q = copy(X)
        ok = true
        @inbounds for j in 1:n
            # Two passes of modified Gram-Schmidt for machine-precision orthogonality
            for _ in 1:2
                for k in 1:(j - 1)
                    dot_kj = zero(T)
                    @simd for i in 1:n
                        dot_kj += Q[i, k] * Q[i, j]
                    end
                    @simd for i in 1:n
                        Q[i, j] -= dot_kj * Q[i, k]
                    end
                end
            end
            nrm2 = zero(T)
            @simd for i in 1:n
                nrm2 += Q[i, j] * Q[i, j]
            end
            if !(nrm2 > zero(T)) || !isfinite(nrm2)
                ok = false
                break
            end
            inv_nrm = one(T) / sqrt(nrm2)
            @simd for i in 1:n
                Q[i, j] *= inv_nrm
            end
        end
        ok && return Q
    end
    Q_fac, R = qr(X)
    # Sign-normalize columns by the QR pivots. Use an explicit ±1 map (not `sign`, whose
    # sign(0.0)=0.0 would zero an entire rotation column when a pivot is exactly 0).
    d = [r < zero(T) ? -one(T) : one(T) for r in diag(R)]
    Matrix(Q_fac) * Diagonal(d)
end

"""Haar-uniform draw from O(n); alias of [`generate_Q`](@ref)."""
# Legacy `haar_orthogonal` alias removed in v2.0.0 (#993); use `generate_Q`.

# =============================================================================
# IRF Computation
# =============================================================================

"""
    compute_irf(model::VARModel{T}, Q::AbstractMatrix{T}, horizon::Int) -> Array{T,3}

Compute structural impulse response functions for an estimated `VARModel` given an
identification rotation matrix `Q`.

# Arguments
- `model::VARModel{T}`: estimated reduced-form VAR model.
- `Q::AbstractMatrix{T}`: ``n \\times n`` structural rotation matrix mapping Cholesky shocks to structural shocks (``B_0 = L Q``).
- `horizon::Int`: number of impulse-response horizons (``h = 0, \\ldots, \\text{horizon} - 1``).

# Returns
- `Array{T,3}`: `(horizon × n × n)` array where `IRF[h, i, j]` is the response of variable `i` to shock `j` at horizon `h - 1`.
"""
function compute_irf(model::VARModel{T}, Q::AbstractMatrix{T}, horizon::Int) where {T<:AbstractFloat}
    n, p = nvars(model), model.p
    P = safe_cholesky(model.Sigma) * Q
    A = extract_ar_coefficients(model.B, n, p)      # Vector{Matrix{T}} (contiguous n×n)

    IRF = zeros(T, horizon, n, n)
    Phi = [zeros(T, n, n) for _ in 1:horizon]       # per-horizon contiguous buffers
    temp = zeros(T, n, n)
    scratch = zeros(T, n, n)
    copyto!(Phi[1], I(n))
    IRF[1, :, :] = P

    @inbounds for h in 2:horizon
        fill!(temp, zero(T))
        for j in 1:min(p, h-1)
            mul!(scratch, A[j], Phi[h-j])           # in-place gemm, no A[j]*view alloc
            temp .+= scratch
        end
        Phi[h] .= temp
        mul!(scratch, temp, P)
        IRF[h, :, :] = scratch
    end
    IRF
end

"""
    structural_shocks(model::VARModel, Q::AbstractMatrix) -> Matrix

Recover structural shocks from reduced-form residuals `u`. When `Q` is orthogonal
(`Q'Q = I`; Cholesky, sign, Arias) this is `ε = Q' L⁻¹ u` via a triangular
backsolve. When `Q` is not orthogonal (proxy unit-effect scaling of identified
columns) it is `ε = (L Q)⁻¹ u`, i.e. `B₀ \\ u`.
"""
function structural_shocks(model::VARModel{T}, Q::AbstractMatrix) where {T<:AbstractFloat}
    Qm = Q isa AbstractMatrix{T} ? Q : Matrix{T}(Q)
    L = safe_cholesky(model.Sigma)
    U = model.U
    if _q_is_orthogonal(Qm)
        (Qm' * (L \ U'))'                      # orthogonal: Q' L⁻¹ u
    else
        ((L * Qm) \ U')'                       # B₀ \ u (unit-effect proxy)
    end
end

"""True when `Q` is square and `‖Q'Q − I‖ < 1e-6` (same tolerance as `_assert_orthogonal`)."""
function _q_is_orthogonal(Q::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(Q, 1)
    size(Q, 2) == n || return false
    norm(Q' * Q - I(n)) < T(1e-6)
end

# =============================================================================
# Sign Restrictions
# =============================================================================

"""
    identify_sign(model::VARModel, check_func::Function, horizon::Int;
                  max_draws::Int=1000, store_all::Bool=false,
                  shock_names=nothing, seed=nothing,
                  rng=Random.default_rng())

Find orthogonal rotation matrix `Q` satisfying sign restrictions via random Haar draws.

With `store_all=false` (default), returns `(Q, irf)` — the first valid rotation.
With `store_all=true`, returns a `SignIdentifiedSet` containing ALL accepted
rotations and their IRFs (Baumeister & Hamilton 2015).

# Keyword Arguments
- `max_draws::Int=1000`: maximum number of candidate Haar orthogonal draws tested.
- `store_all::Bool=false`: when `true`, collect every accepted draw into a `SignIdentifiedSet` instead of stopping at the first valid rotation.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for candidate rotations.
"""
function identify_sign(model::VARModel{T}, check_func::Function, horizon::Int;
                       max_draws::Int=1000, store_all::Bool=false,
                       shock_names::Union{Nothing,Vector{String}}=nothing,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)",
        ))
        Vector{String}(shock_names)
    else
        _default_shock_names(n)
    end

    # Precompute reduced-form MA * Cholesky factor Phi_L[h] = Phi[h] * L once per model
    # (independent of Q), avoiding redundant Cholesky + MA recursion + BLAS lock contention
    # across up to `max_draws` candidate rotations (#945).
    p = model.p
    L_chol = Matrix{T}(safe_cholesky(model.Sigma))
    A = extract_ar_coefficients(model.B, n, p)
    Phi = [zeros(T, n, n) for _ in 1:horizon]
    Phi_L = [zeros(T, n, n) for _ in 1:horizon]
    copyto!(Phi[1], I(n))
    copyto!(Phi_L[1], L_chol)
    temp = zeros(T, n, n)
    scratch = zeros(T, n, n)
    @inbounds for h in 2:horizon
        fill!(temp, zero(T))
        for j in 1:min(p, h - 1)
            mul!(scratch, A[j], Phi[h - j])
            temp .+= scratch
        end
        Phi[h] .= temp
        mul!(Phi_L[h], temp, L_chol)
    end

    @inline function _fill_rotated_irf!(irf_buf::Array{T,3}, Q::Matrix{T})
        @inbounds for h in 1:horizon
            M = Phi_L[h]
            for j in 1:n, i in 1:n
                s = zero(T)
                @simd for k in 1:n
                    s += M[i, k] * Q[k, j]
                end
                irf_buf[h, i, j] = s
            end
        end
        return irf_buf
    end

    if !store_all
        # Original behavior: return first valid Q
        irf_buf = Array{T,3}(undef, horizon, n, n)
        for _ in 1:max_draws
            Q = generate_Q(n, T; rng=rng)
            _fill_rotated_irf!(irf_buf, Q)
            check_func(irf_buf) && return Q, irf_buf
        end
        throw(IdentificationError("No valid Q found after $max_draws draws"))
    end

    # Full identified set: collect ALL valid rotations
    accepted_Q = Matrix{T}[]
    accepted_irf_list = Array{T,3}[]
    irf_buf = Array{T,3}(undef, horizon, n, n)

    for _ in 1:max_draws
        Q = generate_Q(n, T; rng=rng)
        _fill_rotated_irf!(irf_buf, Q)
        if check_func(irf_buf)
            push!(accepted_Q, Q)
            push!(accepted_irf_list, copy(irf_buf))
        end
    end

    n_accepted = length(accepted_Q)
    n_accepted == 0 && throw(IdentificationError("No valid Q found after $max_draws draws"))

    # Stack IRFs into 4D array (n_accepted × horizon × n × n)
    irf_draws = zeros(T, n_accepted, horizon, n, n)
    for (i, irf_i) in enumerate(accepted_irf_list)
        irf_draws[i, :, :, :] = irf_i
    end

    acceptance_rate = T(n_accepted) / T(max_draws)
    w_unif = fill(one(T) / T(n_accepted), n_accepted)
    return SignIdentifiedSet{T}(
        accepted_Q, irf_draws, n_accepted, max_draws, acceptance_rate,
        model.varnames, snames, w_unif, T(n_accepted), one(T), nothing,
    )
end

"""Pointwise IRF quantiles from a draw stack. Uniform weights use `quantile` so
the result matches the pre-SID-17 unweighted identified set; otherwise Kish-weighted."""
function _irf_percentiles_from_draws(irf_draws::Array{T,4}, weights::AbstractVector,
                                     quantiles::AbstractVector;
                                     uniform_unweighted::Bool=true) where {T<:AbstractFloat}
    n_draws, H, nv, ns = size(irf_draws)
    length(weights) == n_draws || throw(ArgumentError(
        "weights length ($(length(weights))) must match n_draws ($n_draws)"))
    pct = zeros(T, H, nv, ns, length(quantiles))
    use_unw = uniform_unweighted && _weights_are_uniform(weights)
    @inbounds for h in 1:H, i in 1:nv, j in 1:ns
        vals = @view irf_draws[:, h, i, j]
        for (pi, p) in enumerate(quantiles)
            pct[h, i, j, pi] = use_unw ? quantile(vals, T(p)) : _weighted_quantile(vals, weights, p)
        end
    end
    pct
end

"""Cell quantile of an identified-set draw vector (unweighted `quantile` if weights are uniform)."""
function _setid_quantile(vals::AbstractVector{T}, weights::AbstractVector, q::Real;
                         uniform_unweighted::Bool=true) where {T<:AbstractFloat}
    (uniform_unweighted && _weights_are_uniform(weights)) ? quantile(vals, T(q)) :
        _weighted_quantile(vals, weights, q)
end

"""Identified-set standard deviation per cell. Uniform weights use `Statistics.std`."""
function _setid_std(vals::AbstractVector{T}, weights::AbstractVector;
                    uniform_unweighted::Bool=true) where {T<:AbstractFloat}
    n = length(vals)
    n <= 1 && return zero(T)
    if uniform_unweighted && _weights_are_uniform(weights)
        return std(vals)
    end
    s = sum(weights)
    s <= 0 && return zero(T)
    μ = zero(T)
    @inbounds for i in eachindex(vals)
        μ += T(weights[i]) * vals[i]
    end
    μ /= T(s)
    v = zero(T)
    @inbounds for i in eachindex(vals)
        δ = vals[i] - μ
        v += T(weights[i]) * δ * δ
    end
    sqrt(v / T(s))
end

"""
    irf_percentiles(s::SignIdentifiedSet; quantiles=[0.16, 0.5, 0.84]) -> Array{T,4}

Pointwise IRF quantiles over the identified set (horizon × n × n × nq).
Uniform weights reproduce `Statistics.quantile`; non-uniform weights use
the shared weighted-quantile helper.
"""
function irf_percentiles(s::SignIdentifiedSet{T}; quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) where {T}
    _irf_percentiles_from_draws(s.irf_draws, s.weights, quantiles; uniform_unweighted=true)
end

"""
    irf_bounds(s::SignIdentifiedSet{T}; quantiles=[0.16, 0.84]) -> (lower, upper)

Compute pointwise bounds (or quantile bands) over the identified set.
"""
function irf_bounds(s::SignIdentifiedSet{T}; quantiles=[0.16, 0.84]) where {T}
    pct = irf_percentiles(s; quantiles=Float64[quantiles[1], quantiles[2]])
    (pct[:, :, :, 1], pct[:, :, :, 2])
end

"""
    irf_median(s::SignIdentifiedSet{T}) -> Array{T,3}

Compute the pointwise median impulse response function across all accepted draws
in a `SignIdentifiedSet`.

# Arguments
- `s::SignIdentifiedSet{T}`: set of accepted sign- or narrative-identified rotations and IRFs.

# Returns
- `Array{T,3}`: `(horizon × n × n)` array of pointwise 50th-percentile impulse responses.

# See Also
[`irf_bounds`](@ref), [`irf_percentiles`](@ref), [`irf_mean`](@ref)
"""
function irf_median(s::SignIdentifiedSet{T}) where {T}
    irf_percentiles(s; quantiles=[0.5])[:, :, :, 1]
end

# =============================================================================
# Narrative Restrictions
# =============================================================================

"""
    identify_narrative(model::VARModel, sign_check::Function,
                       narrative_check::Function, horizon::Int;
                       max_draws::Int=1000, store_all::Bool=false,
                       shock_names=nothing, seed=nothing,
                       rng=Random.default_rng())

Combine sign and narrative restrictions via closures (set-aware `compute_Q(:narrative)`).

With `store_all=false` (default), returns `(Q, irf, shocks)` — the first valid rotation.
With `store_all=true`, returns a `SignIdentifiedSet` of every accepted rotation (same shape
as [`identify_sign`](@ref)).

Typed ADRR restrictions belong on [`identify_arias`](@ref) / the
`identify_narrative(model, restrictions::SVARRestrictions, horizon)` wrapper.

# Keyword Arguments
- `max_draws::Int=1000`: maximum number of candidate Haar orthogonal draws tested.
- `store_all::Bool=false`: when `true`, collect every accepted draw into a `SignIdentifiedSet` instead of returning the first valid rotation.
- `compute_weights::Bool=true`: when `true` (with `store_all=true`), estimate Antolín-Díaz and Rubio-Ramírez (2018) narrative importance weights across accepted draws.
- `n_narrative_sims::Int=1000`: Monte Carlo structural shock replications per accepted draw used to approximate the narrative likelihood weight.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for candidate rotations.
"""
function identify_narrative(model::VARModel{T}, sign_check::Function,
                            narrative_check::Function, horizon::Int;
                            max_draws::Int=1000,
                            store_all::Bool=false,
                            compute_weights::Bool=true,
                            n_narrative_sims::Int=1000,
                            shock_names::Union{Nothing,Vector{String}}=nothing,
                            seed::Union{Integer,Nothing}=nothing,
                            rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n_narrative_sims >= 1 || throw(ArgumentError("n_narrative_sims must be ≥ 1"))
    n = nvars(model)
    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)",
        ))
        Vector{String}(shock_names)
    else
        _default_shock_names(n)
    end

    if !store_all
        for _ in 1:max_draws
            Q = generate_Q(n, T; rng=rng)
            irf_result = compute_irf(model, Q, horizon)
            if sign_check(irf_result)
                shocks = structural_shocks(model, Q)
                narrative_check(shocks) && return Q, irf_result, shocks
            end
        end
        throw(IdentificationError("No valid Q found after $max_draws draws"))
    end

    accepted_Q = Matrix{T}[]
    accepted_irf_list = Array{T,3}[]
    for _ in 1:max_draws
        Q = generate_Q(n, T; rng=rng)
        irf_result = compute_irf(model, Q, horizon)
        if sign_check(irf_result)
            shocks = structural_shocks(model, Q)
            if narrative_check(shocks)
                push!(accepted_Q, Q)
                push!(accepted_irf_list, irf_result)
            end
        end
    end

    n_accepted = length(accepted_Q)
    n_accepted == 0 && throw(IdentificationError("No valid Q found after $max_draws draws"))

    T_eff = size(model.U, 1)
    w_norm = fill(one(T) / T(n_accepted), n_accepted)
    if compute_weights && T_eff > 0
        # ADRR (2018) importance weights w_i ∝ 1 / ω(B, Σ, Q_i), where
        # ω = P_{ε* ~ N(0, I)}(narrative_check(ε*)).
        w_seeds = rand(rng, UInt64, n_accepted)
        w_raw = zeros(T, n_accepted)
        ε_buf = Matrix{T}(undef, T_eff, n)
        for i in 1:n_accepted
            omega_rng = Random.Xoshiro(w_seeds[i])
            n_ok = 0
            for _ in 1:n_narrative_sims
                randn!(omega_rng, ε_buf)
                narrative_check(ε_buf) && (n_ok += 1)
            end
            w_raw[i] = n_ok > 0 ? (T(n_narrative_sims) / T(n_ok)) : zero(T)
        end
        keep_idx = findall(>(zero(T)), w_raw)
        if !isempty(keep_idx)
            if length(keep_idx) < n_accepted
                accepted_Q = accepted_Q[keep_idx]
                accepted_irf_list = accepted_irf_list[keep_idx]
                w_raw = w_raw[keep_idx]
                n_accepted = length(accepted_Q)
            end
            w_norm = w_raw ./ sum(w_raw)
        else
            @warn "identify_narrative: Monte Carlo ω̂ was 0 for all accepted draws; falling back to uniform weights. Increase n_narrative_sims."
        end
    end

    irf_draws = zeros(T, n_accepted, horizon, n, n)
    for (i, irf_i) in enumerate(accepted_irf_list)
        irf_draws[i, :, :, :] = irf_i
    end

    acceptance_rate = T(n_accepted) / T(max_draws)
    ess = T(_effective_sample_size(w_norm))
    ess_frac = ess / T(n_accepted)
    return SignIdentifiedSet{T}(
        accepted_Q, irf_draws, n_accepted, max_draws, acceptance_rate,
        model.varnames, snames, w_norm, ess, ess_frac, nothing,
    )
end

# =============================================================================
# Long-Run Restrictions (Blanchard-Quah)
# =============================================================================

"""Long-run multiplier ``C(1) = (I - \\sum A_i)^{-1}`` and the BQ rotation `Q`.

Throws [`IdentificationError`](@ref) when ``Q`` would be non-orthogonal (SID-08).
"""
function _long_run_multiplier(B::AbstractMatrix{T}, Sigma::AbstractMatrix{T},
                              n::Int, p::Int) where {T<:AbstractFloat}
    A_sum = sum(extract_ar_coefficients(B, n, p))
    M = Matrix{T}(I(n) - A_sum)
    cM = cond(M)
    C1 = robust_inv(M; silent=true)
    V_LR = C1 * Sigma * C1'
    D = Matrix(safe_cholesky(V_LR))
    @inbounds for j in 1:n
        D[j, j] < zero(T) && (@views D[:, j] .*= -one(T))
    end
    P = M * D
    Q = Matrix(safe_cholesky(Sigma) \ P)
    ortho = norm(Q' * Q - I(n))
    if ortho >= T(1e-8)
        throw(IdentificationError(
            "identify_long_run: (I − ΣAᵢ) is singular or Q is not orthogonal " *
            "(cond=$(cM), ‖Q'Q−I‖=$ortho). Use a structural VECM (identify_svec) " *
            "or difference the data."))
    end
    cM > one(T) / sqrt(eps(T)) && @warn "identify_long_run: (I − ΣAᵢ) is near-singular (cond ≈ $(cM)); the VAR is near a unit root, so the long-run impact matrix is numerically unstable."
    C1, Q
end

"""
Identify via long-run restrictions (Blanchard–Quah): the long-run cumulative impact matrix is
lower triangular. Shocks are sign-normalized so each permanent shock has a non-negative long-run
effect on its own variable (a positive diagonal of the long-run cumulative impact matrix) — the
standard BQ normalization, applied explicitly so shock signs are deterministic (the
reference `iresponse_longrun.m` normalizes only the impact sign of the first shock).
"""
function identify_long_run(model::VARModel{T}) where {T<:AbstractFloat}
    n, p = nvars(model), model.p
    _, Q = _long_run_multiplier(model.B, model.Sigma, n, p)
    Q
end

# Identification registry (SID-19). Flags used by SID-04/05/06 and FEVD.
"""
    IdentificationMethod(name, needs_residuals, is_set_identified, is_partial; compute_fn=nothing)

Registry metadata entry describing a `compute_Q` / `irf` structural identification scheme.

# Fields
- `name::Symbol`: canonical identification method token registered in `IDENTIFICATION_REGISTRY`.
- `needs_residuals::Bool`: `true` when the identification kernel reads reduced-form residuals `model.U`.
- `is_set_identified::Bool`: `true` for set-identified schemes (sign, narrative, Arias).
- `is_partial::Bool`: `true` for partial-identification schemes (proxy, max-share) where some columns are unidentified.
- `compute_fn::Union{Nothing,Function}`: optional custom solver callback `(model; ...)` returning an ``n \\times n`` rotation matrix `Q` for user-registered identification schemes.

# See Also
[`register_identification!`](@ref), [`compute_Q`](@ref)
"""
struct IdentificationMethod
    name::Symbol
    needs_residuals::Bool
    is_set_identified::Bool
    is_partial::Bool
    compute_fn::Union{Nothing,Function}
end

IdentificationMethod(name::Symbol, needs_residuals::Bool, is_set_identified::Bool,
                     is_partial::Bool; compute_fn::Union{Nothing,Function}=nothing) =
    IdentificationMethod(name, needs_residuals, is_set_identified, is_partial, compute_fn)

const IDENTIFICATION_REGISTRY = Dict{Symbol,IdentificationMethod}()

"""
    register_identification!(m::IdentificationMethod) -> IdentificationMethod

Insert an [`IdentificationMethod`](@ref) descriptor into `IDENTIFICATION_REGISTRY`
keyed by `m.name`. Built-in schemes are registered at load time; user-defined
identification schemes use the same hook.

# Arguments
- `m::IdentificationMethod`: metadata descriptor for the identification method.

# Returns
- `IdentificationMethod`: the registered entry `m`.

# See Also
[`IdentificationMethod`](@ref), [`compute_Q`](@ref)
"""
register_identification!(m::IdentificationMethod) = (IDENTIFICATION_REGISTRY[m.name] = m)

function _identification_method(method::Symbol)
    get(IDENTIFICATION_REGISTRY, method) do
        throw(ArgumentError("Unknown method: $method"))
    end
end

_needs_residuals(method::Symbol) = _identification_method(method).needs_residuals
_is_set_identified(method::Symbol) = _identification_method(method).is_set_identified
_is_partial(method::Symbol) = _identification_method(method).is_partial

# Statistical-ID Q is identified only up to signed permutation. Match bootstrap /
# posterior columns to a point-estimate impact. Skip recursive/long-run, set-ID,
# :proxy, and :max_share (identified columns are already labeled).
_should_match_columns(method::Symbol) =
    _needs_residuals(method) && !_is_set_identified(method) &&
    method !== :proxy && method !== :max_share

"""
    _match_columns(P_ref, P_b) -> (perm, signs)

Signed permutation aligning impact columns of `P_b` to `P_ref`. Exhaustive for
`n ≤ 8` (maximising `Σᵢ |corr(P_ref[:,i], P_b[:,perm[i]])|`); greedy otherwise.
Signs are `sign.(diag(P_ref' P_b[:, perm]))` with zeros mapped to `+1`.
"""
function _match_columns(P_ref::AbstractMatrix{T}, P_b::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(P_ref, 2)
    size(P_b, 2) == n || throw(ArgumentError("_match_columns: column counts differ"))
    # |corr| = |⟨ref_i, b_k⟩| / (‖ref_i‖ ‖b_k‖). Copy norms first so row/col
    # scaling does not compound (the naive in-place loop would double-divide).
    ref_norms = [norm(view(P_ref, :, j)) + eps(T) for j in 1:n]
    b_norms   = [norm(view(P_b, :, j)) + eps(T) for j in 1:n]
    S = abs.(P_ref' * P_b)
    @inbounds for k in 1:n
        S[:, k] ./= b_norms[k]
    end
    @inbounds for i in 1:n
        S[i, :] ./= ref_norms[i]
    end
    best_perm = collect(1:n)
    best_score = -T(Inf)
    if n <= 8
        for perm in _permutations(n)
            sc = zero(T)
            @inbounds for i in 1:n
                sc += S[i, perm[i]]
            end
            if sc > best_score
                best_score = sc
                best_perm = collect(perm)
            end
        end
    else
        used = falses(n)
        best_perm = zeros(Int, n)
        for i in 1:n
            k = argmax(j -> used[j] ? -T(Inf) : S[i, j], 1:n)
            best_perm[i] = k
            used[k] = true
        end
    end
    aligned = P_b[:, best_perm]
    signs = [dot(view(P_ref, :, i), view(aligned, :, i)) >= 0 ? 1 : -1 for i in 1:n]
    (best_perm, signs)
end

"""Apply `_match_columns` to a rotation `Q`. Returns `(Q_aligned, relabeled)`."""
function _maybe_match_Q(Q::AbstractMatrix{T}, m::VARModel{T},
                        P_ref::Union{Nothing,AbstractMatrix{T}}) where {T<:AbstractFloat}
    P_ref === nothing && return Q, false
    P_b = safe_cholesky(m.Sigma) * Q
    perm, signs = _match_columns(P_ref, P_b)
    Qm = Q[:, perm]
    n = size(Qm, 2)
    @inbounds for j in 1:n
        Qm[:, j] .*= signs[j]
    end
    Qm, !(perm == 1:n && all(==(1), signs))
end

# =============================================================================
# Unified Interface
# =============================================================================

function _assert_orthogonal(Q::AbstractMatrix, method::Symbol)
    # Overidentified AB-models have Σ_r ≠ Σ, so Q = L^{-1} A^{-1} B need not
    # be orthogonal. IRFs still use B₀ = L Q = A^{-1} B.
    (_is_partial(method) || method === :ab || method === :svec) && return Q
    n = size(Q, 1)
    size(Q, 2) == n || return Q
    d = norm(Q' * Q - I(n))
    d < 1e-6 || throw(IdentificationError("compute_Q(:$method) returned non-orthogonal Q (‖Q'Q−I‖=$d)"))
    Q
end

# Allowed method-specific extra keyword arguments forwarded by `compute_Q`.
const _COMPUTE_Q_METHOD_KWARGS = Dict{Symbol,Tuple{Vararg{Symbol}}}(
    :cholesky            => (),
    :long_run            => (),
    :sign                => (),
    :narrative           => (),
    :arias               => (:n_draws, :n_rotations, :compute_weights, :normalize_weights,
                             :setup, :check_id, :n_narrative_sims, :shock_names),
    :uhlig               => (:shock_names, :n_starts, :n_refine, :max_iter_coarse,
                             :max_iter_fine, :tol_coarse, :tol_fine, :penalty_weight, :scale),
    :fastica             => (:contrast, :approach, :max_iter, :tol),
    :jade                => (:max_iter, :tol),
    :sobi                => (:lags, :max_iter, :tol),
    :dcov                => (:max_iter, :tol),
    :hsic                => (:kernel, :sigma, :max_iter, :tol),
    :cvm                 => (:max_iter, :n_starts, :tol),
    :student_t           => (:max_iter, :tol, :cov_type, :n_starts),
    :mixture_normal      => (:n_components, :asymmetric, :max_iter, :tol, :cov_type, :n_starts),
    :mixture_normal_asym => (:n_components, :max_iter, :tol, :cov_type, :n_starts),
    :pml                 => (:max_iter, :tol, :cov_type, :n_starts),
    :skew_normal         => (:max_iter, :tol, :cov_type, :n_starts),
    :nongaussian_ml      => (:distribution, :asymmetric, :max_iter, :tol, :cov_type, :n_starts),
    :lms                 => (:distributions, :lms_method, :cov_type, :n_starts, :max_iter, :tol, :shock_names),
    :gmm_moments         => (:moments, :weighting, :cov_type, :hac, :bandwidth, :max_iter, :tol, :n_starts),
    :lewis_tvv           => (:K, :lags, :weighting, :hac, :bandwidth, :n_starts, :max_iter, :tol),
    :sv_em               => (:varnames, :shock_names, :hetero, :smoother, :max_iter, :tol,
                             :b_iter, :gibbs_burn, :gibbs_draws, :init, :phi_init, :s_init,
                             :theta_grid, :c),
    :markov_switching    => (:n_regimes, :max_iter, :tol, :n_starts),
    :garch               => (:max_iter, :tol),
    :smooth_transition   => (:max_iter, :tol),
    :external_volatility => (:regimes,),
    :proxy               => (:instruments, :instrument, :shocks, :normalize, :align,
                             :normalize_var, :normalize_value, :instrument_names, :shock_names),
    :ab                  => (:pattern, :n_starts, :max_iter, :long_run_matrix, :shock_names),
    :svar                => (:_svar_Q,),
    :max_share           => (:target, :horizons, :band, :cumulative, :n_shocks,
                             :previous, :n_quad, :shock_names),
    :svec                => (:_svec_Q,),
)

# Common `compute_Q` named arguments that callers (`irf`, `fevd`, `historical_decomposition`,
# `process_posterior_samples`) may pass through `kwargs...`.
const _COMPUTE_Q_COMMON_KWARGS = (
    :Q, :horizon, :restrictions, :check_func, :narrative_check, :max_draws,
    :transition_var, :regime_indicator, :rng, :seed,
)

function _check_unknown_kwargs(caller::AbstractString, kwargs, allowed::Tuple{Vararg{Symbol}})
    isempty(kwargs) && return nothing
    bad = Symbol[k for k in keys(kwargs) if !(k in allowed)]
    isempty(bad) && return nothing
    throw(ArgumentError("$caller: unknown keyword argument(s): $(join(bad, ", "))"))
end

function _validate_compute_Q_kwargs(method::Symbol, kwargs;
                                    caller::AbstractString="compute_Q(:$method)",
                                    include_common::Bool=true)
    entry = _identification_method(method)
    # Custom registered methods validate kwargs against their own callback signature.
    entry.compute_fn !== nothing && return nothing
    isempty(kwargs) && return nothing
    allowed = get(_COMPUTE_Q_METHOD_KWARGS, method, ())
    bad = Symbol[]
    for k in keys(kwargs)
        if !(k in allowed) && !(include_common && (k in _COMPUTE_Q_COMMON_KWARGS))
            push!(bad, k)
        end
    end
    isempty(bad) || throw(ArgumentError(
        "$caller: unknown keyword argument(s) for method=:$method: $(join(bad, ", "))"))
    nothing
end

function _invoke_custom_compute_fn(fn::Function, model::VARModel{T};
                                   horizon::Int=1,
                                   rng::AbstractRNG=Random.default_rng(),
                                   kwargs...) where {T<:AbstractFloat}
    user_kw = (; pairs(kwargs)...)
    accepts_any_kw = false
    accepted_syms = Set{Symbol}()
    for m in methods(fn, Tuple{typeof(model)})
        kws = try Base.kwarg_decl(m) catch _err; (_err isa ArgumentError || _err isa ErrorException) || rethrow(_err); Symbol[] end
        for k in kws
            if endswith(String(k), "...")
                accepts_any_kw = true
            else
                push!(accepted_syms, k)
            end
        end
    end
    Q_raw = if accepts_any_kw
        fn(model; horizon=horizon, rng=rng, user_kw...)
    elseif !isempty(accepted_syms)
        pass = Pair{Symbol,Any}[]
        :horizon in accepted_syms && push!(pass, :horizon => horizon)
        :rng in accepted_syms && push!(pass, :rng => rng)
        for (k, v) in pairs(user_kw)
            k in accepted_syms || throw(ArgumentError(
                "Custom identification callback does not accept keyword argument :$k"))
            push!(pass, k => v)
        end
        fn(model; pass...)
    else
        isempty(user_kw) || throw(ArgumentError(
            "Custom identification callback does not accept keyword argument(s): $(join(keys(user_kw), ", "))"))
        fn(model)
    end
    return Matrix{T}(Q_raw)
end

function _importance_resample_index(weights::AbstractVector{T}, rng::AbstractRNG) where {T<:AbstractFloat}
    n = length(weights)
    n <= 1 && return 1
    wsum = sum(weights)
    if !(wsum > zero(T)) || !isfinite(wsum)
        return rand(rng, 1:n)
    end
    u = rand(rng, T) * wsum
    acc = zero(T)
    @inbounds for i in 1:n
        acc += weights[i]
        acc >= u && return i
    end
    return n
end

@inline _as_mat_T(::Type{T}, A::Matrix{T}) where {T} = A
@inline _as_mat_T(::Type{T}, A::AbstractMatrix) where {T} = Matrix{T}(A)

function _compute_Q_sign(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.check_func) && throw(ArgumentError("Need check_func for sign"))
    _as_mat_T(T, identify_sign(model, ctx.check_func, ctx.horizon; max_draws=ctx.max_draws, rng=ctx.rng)[1])
end
function _compute_Q_narrative(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    (isnothing(ctx.check_func) || isnothing(ctx.narrative_check)) &&
        throw(ArgumentError("Need check_func and narrative_check for narrative"))
    _as_mat_T(T, identify_narrative(model, ctx.check_func, ctx.narrative_check, ctx.horizon;
                                    max_draws=ctx.max_draws, rng=ctx.rng)[1])
end
function _compute_Q_arias(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.restrictions) && throw(ArgumentError("arias requires restrictions"))
    needs_imp = !isempty(ctx.restrictions.zeros) || _has_narrative(ctx.restrictions)
    default_nd = needs_imp ? min(max(ctx.max_draws, 1), 32) : 1
    s = identify_arias(model, ctx.restrictions, ctx.horizon;
                       _arias_freq_kwargs(ctx.max_draws; default_n_draws=default_nd, rng=ctx.rng, ctx.kwargs...)...)
    idx = _importance_resample_index(s.weights, ctx.rng)
    _as_mat_T(T, s.Q_draws[idx])
end
function _compute_Q_uhlig(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.restrictions) && throw(ArgumentError("uhlig requires restrictions"))
    _as_mat_T(T, identify_uhlig(model, ctx.restrictions, ctx.horizon; rng=ctx.rng, ctx.kwargs...).Q)
end
_compute_Q_fastica(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_fastica(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_jade(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_jade(model; ctx.kwargs...).Q)
_compute_Q_sobi(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_sobi(model; ctx.kwargs...).Q)
_compute_Q_dcov(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_dcov(model; ctx.kwargs...).Q)
_compute_Q_hsic(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_hsic(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_cvm(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_cvm(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_student_t(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_student_t(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_mixture_normal(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_mixture_normal(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_mixture_normal_asym(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_mixture_normal(model; asymmetric=true, rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_pml(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_pml(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_skew_normal(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_skew_normal(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_nongaussian_ml(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_nongaussian_ml(model; rng=ctx.rng, ctx.kwargs...).Q)
function _compute_Q_lms(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    lms_kw = Pair{Symbol,Any}[]
    for (k, v) in pairs(ctx.kwargs)
        push!(lms_kw, (k === :lms_method ? :method : k) => v)
    end
    _as_mat_T(T, estimate_lms_svar(model; rng=ctx.rng, lms_kw...).Q)
end
_compute_Q_gmm_moments(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_gmm_moments(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_lewis_tvv(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_lewis_tvv(model; rng=ctx.rng, ctx.kwargs...).Q)
function _compute_Q_sv_em(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    # Q/B given model.Sigma; VAR-slope re-estimation inside the EM is
    # ignored at this layer (full (A,B,SV) object via estimate_sv_svar / identify_sv_svar).
    B_sv = identify_sv_svar(model; rng=ctx.rng, ctx.kwargs...).B
    Matrix{T}(Matrix{T}(safe_cholesky(model.Sigma)) \ B_sv)
end
_compute_Q_markov_switching(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_markov_switching(model; rng=ctx.rng, ctx.kwargs...).Q)
_compute_Q_garch(model::VARModel{T}, ctx) where {T<:AbstractFloat} =
    _as_mat_T(T, identify_garch(model; ctx.kwargs...).Q)
function _compute_Q_smooth_transition(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.transition_var) &&
        throw(ArgumentError("smooth_transition requires transition_var kwarg"))
    res_st = identify_smooth_transition(model, ctx.transition_var; ctx.kwargs...)
    G_bar = mean(res_st.G_values)
    lambda_bar = (one(T) - G_bar) .* res_st.Lambda[1] .+ G_bar .* res_st.Lambda[2]
    _as_mat_T(T, _heteroskedastic_uncond_Q(res_st.B0, lambda_bar))
end
function _compute_Q_external_volatility(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.regime_indicator) &&
        throw(ArgumentError("external_volatility requires regime_indicator kwarg"))
    _as_mat_T(T, identify_external_volatility(model, ctx.regime_indicator; ctx.kwargs...).Q)
end
function _compute_Q_proxy(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    inst = ctx.instruments !== nothing ? ctx.instruments : ctx.instrument
    inst === nothing && throw(ArgumentError("proxy requires instruments"))
    Z = inst isa AbstractVector ? reshape(inst, :, 1) : inst
    _as_mat_T(T, identify_proxy(model, Z; ctx.kwargs...).Q)
end
function _compute_Q_ab(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.pattern) && throw(ArgumentError("ab requires pattern"))
    _as_mat_T(T, estimate_svar(model, ctx.pattern; rng=ctx.rng, ctx.kwargs...).Q)
end
function _compute_Q_svar(::VARModel{T}, ctx) where {T<:AbstractFloat}
    Qs = get(ctx.kwargs, :_svar_Q, nothing)
    Qs === nothing && throw(ArgumentError("method=:svar requires _svar_Q"))
    Matrix{T}(Qs)
end
function _compute_Q_max_share(model::VARModel{T}, ctx) where {T<:AbstractFloat}
    isnothing(ctx.target) && throw(ArgumentError("max_share requires target"))
    _as_mat_T(T, identify_max_share(model; target=ctx.target, ctx.kwargs...).Q)
end
function _compute_Q_svec(::VARModel{T}, ctx) where {T<:AbstractFloat}
    Qs = get(ctx.kwargs, :_svec_Q, nothing)
    Qs === nothing && throw(ArgumentError(
        "method=:svec requires a VECMModel; use irf(vecm; method=:svec) or identify_svec"))
    Matrix{T}(Qs)
end

# Read-only compiler firewall: keeps :cholesky / :long_run inline fast paths decoupled
# from the 29 heavy SVAR / non-Gaussian / heteroskedastic identification backends.
const _BUILTIN_Q_DISPATCH = Dict{Symbol,Function}(
    :sign                => _compute_Q_sign,
    :narrative           => _compute_Q_narrative,
    :arias               => _compute_Q_arias,
    :uhlig               => _compute_Q_uhlig,
    :fastica             => _compute_Q_fastica,
    :jade                => _compute_Q_jade,
    :sobi                => _compute_Q_sobi,
    :dcov                => _compute_Q_dcov,
    :hsic                => _compute_Q_hsic,
    :cvm                 => _compute_Q_cvm,
    :student_t           => _compute_Q_student_t,
    :mixture_normal      => _compute_Q_mixture_normal,
    :mixture_normal_asym => _compute_Q_mixture_normal_asym,
    :pml                 => _compute_Q_pml,
    :skew_normal         => _compute_Q_skew_normal,
    :nongaussian_ml      => _compute_Q_nongaussian_ml,
    :lms                 => _compute_Q_lms,
    :gmm_moments         => _compute_Q_gmm_moments,
    :lewis_tvv           => _compute_Q_lewis_tvv,
    :sv_em               => _compute_Q_sv_em,
    :markov_switching    => _compute_Q_markov_switching,
    :garch               => _compute_Q_garch,
    :smooth_transition   => _compute_Q_smooth_transition,
    :external_volatility => _compute_Q_external_volatility,
    :proxy               => _compute_Q_proxy,
    :ab                  => _compute_Q_ab,
    :svar                => _compute_Q_svar,
    :max_share           => _compute_Q_max_share,
    :svec                => _compute_Q_svec,
)

"""
    compute_Q(model, method; horizon=1, restrictions=nothing, check_func=nothing,
              narrative_check=nothing, max_draws=1000, rng, ...)

Compute identification matrix Q for structural VAR analysis.

# Methods
- `:cholesky` — recursive ordering (`Q = I`; impact is `cholesky_factor(model)`)
- `:sign` — Sign restrictions (requires `check_func`)
- `:narrative` — Narrative restrictions (requires `check_func` and `narrative_check`)
- `:long_run` — Long-run restrictions (Blanchard-Quah)
- `:arias` — Arias, Rubio-Ramírez & Waggoner (2018) (requires `restrictions`)
- `:uhlig` — Mountford & Uhlig (2009) penalty function (requires `restrictions`)
- `:fastica` — FastICA (Hyvärinen 1999)
- `:jade` — JADE (Cardoso & Souloumiac 1993)
- `:sobi` — SOBI (Belouchrani et al. 1997)
- `:dcov` — Distance covariance ICA (Matteson & Tsay 2017)
- `:hsic` — HSIC independence ICA (Gretton et al. 2005)
- `:cvm` — Cramér–von Mises empirical-copula ICA (Herwartz & Plödt 2016)
- `:student_t` — Student-t ML (Lanne, Meitz & Saikkonen 2017)
- `:mixture_normal` — Mixture of normals ML (Lanne & Lütkepohl 2010)
- `:mixture_normal_asym` — Asymmetric mixture of normals ML (Gouriéroux, Monfort & Renne 2020)
- `:pml` — Pseudo-ML with Pearson Type IV (Gouriéroux, Monfort & Renne 2017)
- `:skew_normal` — Skew-normal ML (Azzalini 1985 density)
- `:nongaussian_ml` — Unified non-Gaussian ML dispatcher (default: Student-t)
- `:lms` — Lanne–Meitz–Saikkonen (2017) complete ID + 1/3-step non-Gaussian ML
- `:lewis_tvv` — Time-varying-volatility ID, GMM on lagged cross-moments (Lewis 2021)
- `:sv_em` — Stochastic-volatility SVAR via EM (Bertsche & Braun 2022); Q/B given `model.Sigma`
- `:markov_switching` — Markov-switching heteroskedasticity (Lanne, Lütkepohl & Maciejowska 2010)
- `:garch` — GARCH-based heteroskedasticity (Normandin & Phaneuf 2004)
- `:smooth_transition` — Smooth-transition heteroskedasticity (requires `transition_var`)
- `:external_volatility` — External volatility regimes (requires `regime_indicator`)
- `:proxy` — External instruments (requires `instruments`)
- `:ab` — AB-model ML (requires `pattern::SVARPattern`)
- `:max_share` — Max-share / news-shock (requires `target`; `horizons` or `band`)
- `:svec` — structural VECM (KPSW); pass `_svec_Q` or call `irf(vecm; method=:svec)`

# Keyword Arguments
- `horizon::Int=1`: IRF horizon for sign/narrative/Arias/Uhlig.
- `restrictions=nothing`: `SVARRestrictions` for `:arias` / `:uhlig`.
- `check_func=nothing`: predicate `irf -> Bool` for `:sign` and `:narrative`.
- `narrative_check=nothing`: predicate `shocks -> Bool` for `:narrative`.
- `instruments=nothing`: instrument vector or matrix for `:proxy`.
- `instrument=nothing`: single-instrument alias for `instruments` under `:proxy`.
- `pattern=nothing`: `SVARPattern` for `:ab`.
- `target=nothing`: variable index or name for `:max_share`.
- `max_draws::Int=1000`: maximum draws for sign/narrative/Arias.
- `transition_var=nothing`: transition variable for `:smooth_transition`.
- `regime_indicator=nothing`: regime indicator for `:external_volatility`.
- `horizons`: time-domain window forwarded to `:max_share` (default `0:20`).
- `band`: frequency band `(ω₁, ω₂)` forwarded to `:max_share`.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for stochastic identification schemes.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function compute_Q(model::VARModel{T}, method::Symbol;
                   horizon::Int=1, restrictions=nothing, check_func=nothing,
                   narrative_check=nothing, instruments=nothing, instrument=nothing,
                   pattern=nothing, target=nothing, max_draws::Int=1000,
                   transition_var=nothing, regime_indicator=nothing,
                   Q::Union{Nothing,AbstractMatrix}=nothing,
                   rng::AbstractRNG=Random.default_rng(),
                   seed::Union{Integer,Nothing}=nothing,
                   kwargs...) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    if Q !== nothing
        method === :cholesky || throw(ArgumentError(
            "compute_Q: cannot supply both custom rotation Q and method=:$method"))
        _check_unknown_kwargs("compute_Q(Q=...)", kwargs, ())
        size(Q) == (n, n) || throw(DimensionMismatch(
            "compute_Q: custom Q must be $n × $n, got $(size(Q))"))
        Qm = Matrix{T}(Q)
        d = norm(Qm' * Qm - I(n))
        d < T(1e-6) || throw(IdentificationError(
            "compute_Q(Q=...): custom Q must be orthogonal (‖Q'Q−I‖=$d)"))
        return Qm
    end
    entry = _identification_method(method)
    if entry.compute_fn !== nothing
        Q_custom = _invoke_custom_compute_fn(entry.compute_fn, model;
                                             horizon=horizon, rng=rng, kwargs...)
        return _assert_orthogonal(Q_custom, method)
    end
    _validate_compute_Q_kwargs(method, kwargs; caller="compute_Q", include_common=false)
    Q_out = if method === :cholesky
        identify_cholesky(model)
    elseif method === :long_run
        identify_long_run(model)
    else
        handler = get(_BUILTIN_Q_DISPATCH, method, nothing)
        handler === nothing && throw(ArgumentError("Unknown method: $method"))
        ctx = (horizon=horizon, restrictions=restrictions, check_func=check_func,
               narrative_check=narrative_check, instruments=instruments, instrument=instrument,
               pattern=pattern, target=target, max_draws=max_draws,
               transition_var=transition_var, regime_indicator=regime_indicator,
               rng=rng, kwargs=kwargs)
        (handler(model, ctx))::Matrix{T}
    end
    _assert_orthogonal(Q_out, method)
end

function _register_builtin_identification!()
    specs = (
        (:cholesky, false, false, false),
        (:long_run, false, false, false),
        (:sign, false, true, false),
        (:narrative, true, true, false),
        (:fastica, true, false, false),
        (:jade, true, false, false),
        (:sobi, true, false, false),
        (:dcov, true, false, false),
        (:hsic, true, false, false),
        (:cvm, true, false, false),
        (:student_t, true, false, false),
        (:mixture_normal, true, false, false),
        (:mixture_normal_asym, true, false, false),
        (:pml, true, false, false),
        (:skew_normal, true, false, false),
        (:nongaussian_ml, true, false, false),
        (:lms, true, false, false),
        (:gmm_moments, true, false, false),
        (:lewis_tvv, true, false, false),
        (:sv_em, true, false, false),
        (:markov_switching, true, false, false),
        (:garch, true, false, false),
        (:smooth_transition, true, false, false),
        (:external_volatility, true, false, false),
        (:arias, false, true, false),
        (:uhlig, false, false, false),
        (:proxy, true, false, true),
        (:ab, false, false, false),
        (:svar, false, false, false),
        (:max_share, false, false, true),
        (:svec, false, false, false),
    )
    for (name, needs_resid, set_id, partial) in specs
        register_identification!(IdentificationMethod(name, needs_resid, set_id, partial))
    end
    nothing
end
_register_builtin_identification!()


# Arias et al. (2018) identification — extracted to arias.jl
include("arias.jl")
include("robust_bayes.jl")   # SID-18 Giacomini–Kitagawa robust Bayes

# =============================================================================
# Set-identification summaries (Fry–Pagan / Inoue–Kilian; SID-17)
# =============================================================================

const _SetIdentifiedSVAR{T} = Union{SignIdentifiedSet{T}, AriasSVARResult{T}, BayesianSetIdentifiedSVAR{T}}

function _setid_uniform_unweighted(::SignIdentifiedSet)
    true
end
_setid_uniform_unweighted(::AriasSVARResult) = false
_setid_uniform_unweighted(::BayesianSetIdentifiedSVAR) = false

function _median_irf(s::_SetIdentifiedSVAR{T}) where {T<:AbstractFloat}
    _irf_percentiles_from_draws(s.irf_draws, s.weights, [0.5];
                                uniform_unweighted=_setid_uniform_unweighted(s))[:, :, :, 1]
end

"""Fry–Pagan (2011) standardised L2 distance of each draw to the pointwise median."""
function _median_target_distances(irf_draws::Array{T,4}, med::Array{T,3}, σ::Array{T,3}) where {T<:AbstractFloat}
    n_d = size(irf_draws, 1)
    H, nv, ns = size(med)
    dists = zeros(T, n_d)
    _parallel_for(n_d) do d
        acc = zero(T)
        @inbounds for h in 1:H, i in 1:nv, j in 1:ns
            s = σ[h, i, j]
            δ = irf_draws[d, h, i, j] - med[h, i, j]
            acc += s > 0 ? (δ / s)^2 : δ * δ
        end
        dists[d] = acc
    end
    dists
end

"""
    median_target(s) -> (Q, irf, index)

Fry–Pagan (2011) median-target rotation: the single admissible `Q` in `s.Q_draws`
whose IRF is closest to the pointwise median in standardised Euclidean distance
across `(h, i, j)`. Location and scale are weighted when `s.weights` are
non-uniform.
"""
function median_target(s::_SetIdentifiedSVAR{T}) where {T<:AbstractFloat}
    n_d = size(s.irf_draws, 1)
    n_d == 0 && throw(ArgumentError("identified set has no draws"))
    uw = _setid_uniform_unweighted(s)
    med = _median_irf(s)
    n_d == 1 && return (Q=s.Q_draws[1], irf=s.irf_draws[1, :, :, :], index=1)
    H, nv, ns = size(med)
    σ = similar(med)
    @inbounds for h in 1:H, i in 1:nv, j in 1:ns
        σ[h, i, j] = _setid_std(view(s.irf_draws, :, h, i, j), s.weights; uniform_unweighted=uw)
    end
    idx = argmin(_median_target_distances(s.irf_draws, med, σ))
    (Q=s.Q_draws[idx], irf=s.irf_draws[idx, :, :, :], index=idx)
end

"""Row-order-invariant, deterministic multivariate Silverman/Scott KDE bandwidth
using the intrinsic participation-ratio dimension ``d_{\\mathrm{eff}} = (\\sum s_j^2)^2 / \\sum s_j^4``
so bimodal/multimodal IRF distributions resolve modes rather than over-smoothing into the mean trough.
"""
function _default_kde_bandwidth(X::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, k = size(X)
    (n <= 1 || k == 0) && return one(T)
    mu = mean(X; dims=1)
    Xc = X .- mu
    G = n <= k ? Symmetric(Xc * transpose(Xc)) : Symmetric(transpose(Xc) * Xc)
    lam = max.(eigvals(G), zero(T))
    sum_s2 = sum(lam)
    sum_s2 <= T(1e-24) && return one(T)
    sum_s4 = sum(abs2, lam)
    d_max = T(max(min(n - 1, k), 1))
    d_eff = sum_s4 > zero(T) ? clamp((sum_s2 * sum_s2) / sum_s4, one(T), d_max) : one(T)
    r_rms = sqrt(sum_s2 / T(n))
    sigma_eff = r_rms / sqrt(d_eff)
    h = sigma_eff * (T(4) / ((d_eff + T(2)) * T(n)))^(one(T) / (d_eff + T(4)))
    (isfinite(h) && h > T(1e-6)) ? h : one(T)
end

"""Inoue–Kilian kernel density evaluated at each draw (Gaussian kernel, weighted)."""
function _kde_at_draws(X::AbstractMatrix{T}, weights::AbstractVector, h::T) where {T<:AbstractFloat}
    n = size(X, 1)
    dens = zeros(T, n)
    inv2h2 = one(T) / (T(2) * h * h)
    _parallel_for(n) do i
        s = zero(T)
        @inbounds for j in 1:n
            d2 = zero(T)
            for p in axes(X, 2)
                δ = X[i, p] - X[j, p]
                d2 += δ * δ
            end
            s += T(weights[j]) * exp(-d2 * inv2h2)
        end
        dens[i] = s
    end
    dens
end

"""
    modal_model(s; bandwidth=nothing) -> (Q, irf, index)

Inoue–Kilian (2013) modal model: the stored draw at which a Gaussian KDE over
vectorised, cell-standardised IRFs attains its maximum (weighted by `s.weights`).
Default `bandwidth` uses a deterministic, row-order-invariant Silverman/Scott
bandwidth scaled by the intrinsic participation-ratio dimension of the draws.
"""
function modal_model(s::_SetIdentifiedSVAR{T}; bandwidth::Union{Nothing,Real}=nothing) where {T<:AbstractFloat}
    n_d = size(s.irf_draws, 1)
    n_d == 0 && throw(ArgumentError("identified set has no draws"))
    n_d == 1 && return (Q=s.Q_draws[1], irf=s.irf_draws[1, :, :, :], index=1)
    H, nv, ns = size(s.irf_draws, 2), size(s.irf_draws, 3), size(s.irf_draws, 4)
    k = H * nv * ns
    X = Matrix{T}(undef, n_d, k)
    @inbounds for d in 1:n_d
        X[d, :] = vec(s.irf_draws[d, :, :, :])
    end
    uw = _setid_uniform_unweighted(s)
    w_tot = uw ? T(n_d) : sum(s.weights)
    @inbounds for p in 1:k
        col = view(X, :, p)
        μp = uw ? mean(col) : sum(s.weights[d] * col[d] for d in 1:n_d) / w_tot
        σp = _setid_std(col, s.weights; uniform_unweighted=uw)
        if σp > zero(T)
            for d in 1:n_d
                X[d, p] = (X[d, p] - μp) / σp
            end
        else
            for d in 1:n_d
                X[d, p] = zero(T)
            end
        end
    end
    h = bandwidth === nothing ? _default_kde_bandwidth(X) : T(bandwidth)
    h > 0 || throw(ArgumentError("bandwidth must be positive, got $h"))
    idx = argmax(_kde_at_draws(X, s.weights, h))
    (Q=s.Q_draws[idx], irf=s.irf_draws[idx, :, :, :], index=idx)
end

"""
    joint_band(s; conf_level=DEFAULT_CI_MACRO, loss=:absolute) -> (lower, upper)

Inoue–Kilian (2022) joint credible set: the componentwise envelope of the
lowest-loss draws whose (positive) weights sum to at least `conf_level`,
always including the median-target IRF. Draws with non-positive weight are skipped
when accumulating the HPD set. A draw is inside the band iff every `(h, i, j)`
entry lies in `[lower, upper]`. Supports `loss=:absolute` (standardized L1) and
`loss=:quadratic` / `:squared` (standardized L2).
"""
function joint_band(s::_SetIdentifiedSVAR{T}; conf_level::Real=DEFAULT_CI_MACRO,
                    loss::Symbol=:absolute) where {T<:AbstractFloat}
    loss in (:absolute, :quadratic, :squared) || throw(ArgumentError(
        "loss must be :absolute, :quadratic, or :squared, got :$loss"))
    lv = _validate_conf_level(conf_level)
    n_d = size(s.irf_draws, 1)
    n_d == 0 && throw(ArgumentError("identified set has no draws"))
    med = _median_irf(s)
    H, nv, ns = size(med)
    n_d == 1 && return (s.irf_draws[1, :, :, :], s.irf_draws[1, :, :, :])
    uw = _setid_uniform_unweighted(s)
    σ = similar(med)
    @inbounds for h in 1:H, i in 1:nv, j in 1:ns
        σ[h, i, j] = _setid_std(view(s.irf_draws, :, h, i, j), s.weights; uniform_unweighted=uw)
    end
    is_quad = (loss === :quadratic || loss === :squared)
    losses = zeros(T, n_d)
    _parallel_for(n_d) do d
        acc = zero(T)
        @inbounds for h in 1:H, i in 1:nv, j in 1:ns
            s_ij = σ[h, i, j]
            δ = s_ij > zero(T) ? (s.irf_draws[d, h, i, j] - med[h, i, j]) / s_ij :
                                 (s.irf_draws[d, h, i, j] - med[h, i, j])
            acc += is_quad ? δ * δ : abs(δ)
        end
        losses[d] = acc
    end
    mt = median_target(s)
    order = sortperm(losses)
    wsum = sum(s.weights)
    target = T(lv) * T(wsum)
    kept = falses(n_d)
    cum = zero(T)
    @inbounds for idx in order
        kept[idx] && continue
        w = T(s.weights[idx])
        w <= 0 && continue
        kept[idx] = true
        cum += w
        cum >= target && break
    end
    kept[mt.index] = true
    lower = fill(T(Inf), H, nv, ns)
    upper = fill(T(-Inf), H, nv, ns)
    @inbounds for d in 1:n_d
        kept[d] || continue
        for h in 1:H, i in 1:nv, j in 1:ns
            v = s.irf_draws[d, h, i, j]
            lower[h, i, j] = min(lower[h, i, j], v)
            upper[h, i, j] = max(upper[h, i, j], v)
        end
    end
    (lower, upper)
end

"""
    sup_t_band(s; conf_level=DEFAULT_CI_MACRO) -> (lower, upper)

Montiel Olea–Plagborg-Møller (2019) sup-t simultaneous band for the identified
set: `median ± c · σ`, where `c` is the `conf_level` quantile of
`max_{h,i,j} |IRF − median| / σ` across draws.
"""
function sup_t_band(s::_SetIdentifiedSVAR{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n_d = size(s.irf_draws, 1)
    n_d == 0 && throw(ArgumentError("identified set has no draws"))
    med = _median_irf(s)
    n_d == 1 && return (s.irf_draws[1, :, :, :], s.irf_draws[1, :, :, :])
    uw = _setid_uniform_unweighted(s)
    H, nv, ns = size(med)
    σ = similar(med)
    @inbounds for h in 1:H, i in 1:nv, j in 1:ns
        σ[h, i, j] = _setid_std(view(s.irf_draws, :, h, i, j), s.weights; uniform_unweighted=uw)
    end
    supt = zeros(T, n_d)
    _parallel_for(n_d) do d
        m = zero(T)
        @inbounds for h in 1:H, i in 1:nv, j in 1:ns
            s_ij = σ[h, i, j]
            t = s_ij > 0 ? abs(s.irf_draws[d, h, i, j] - med[h, i, j]) / s_ij : zero(T)
            m = max(m, t)
        end
        supt[d] = m
    end
    c = _setid_quantile(supt, s.weights, lv; uniform_unweighted=uw)
    (med .- c .* σ, med .+ c .* σ)
end

function _setid_irfs_at_horizon(model::VARModel{T}, Q_draws, irf_draws::Array{T,4},
                                H::Int) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("horizon must be ≥ 1, got $H"))
    H_stored = size(irf_draws, 2)
    n_acc = length(Q_draws)
    n = nvars(model)
    if H == H_stored && size(irf_draws, 1) == n_acc && size(irf_draws, 3) == n
        return irf_draws
    elseif H < H_stored && size(irf_draws, 1) == n_acc && size(irf_draws, 3) == n
        return irf_draws[:, 1:H, :, :]
    end
    draws = zeros(T, n_acc, H, n, n)
    _parallel_for(n_acc) do i
        draws[i, :, :, :] = compute_irf(model, Q_draws[i], H)
    end
    draws
end

"""Weighted-quantile summary of structural shocks across identified-set draws."""
function _structural_shocks_from_Qs(model::VARModel{T}, Q_draws, weights;
                                    quantiles::Vector{Float64}=[0.16, 0.5, 0.84],
                                    uniform_unweighted::Bool=true) where {T<:AbstractFloat}
    n_d = length(Q_draws)
    n_d == 0 && throw(ArgumentError("identified set has no draws"))
    s1 = structural_shocks(model, Q_draws[1])
    T_eff, n = size(s1)
    all_shocks = zeros(T, n_d, T_eff, n)
    all_shocks[1, :, :] = s1
    _parallel_for(2:n_d) do i
        all_shocks[i, :, :] = structural_shocks(model, Q_draws[i])
    end
    qv = T.(quantiles)
    nq = length(qv)
    qarr = zeros(T, T_eff, n, nq)
    @inbounds for t in 1:T_eff, j in 1:n
        vals = @view all_shocks[:, t, j]
        for (qi, q) in enumerate(qv)
            qarr[t, j, qi] = _setid_quantile(vals, weights, q; uniform_unweighted=uniform_unweighted)
        end
    end
    imid = findfirst(q -> q == T(0.5) || q == 0.5, qv)
    med = imid === nothing ? [_setid_quantile(view(all_shocks, :, t, j), weights, T(0.5);
                                              uniform_unweighted=uniform_unweighted)
                              for t in 1:T_eff, j in 1:n] : qarr[:, :, imid]
    (median=med, lower=qarr[:, :, 1], upper=qarr[:, :, nq], quantiles=qarr)
end

"""
    structural_shocks(model, s::SignIdentifiedSet; quantiles=[0.16, 0.5, 0.84])

Weighted-quantile summary of structural shocks recovered at each stored rotation.
Returns `(median, lower, upper, quantiles)`.
"""
function structural_shocks(model::VARModel{T}, s::SignIdentifiedSet{T};
                           quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) where {T<:AbstractFloat}
    _structural_shocks_from_Qs(model, s.Q_draws, s.weights; quantiles=quantiles,
                               uniform_unweighted=true)
end

function structural_shocks(model::VARModel{T}, s::AriasSVARResult{T};
                           quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) where {T<:AbstractFloat}
    _structural_shocks_from_Qs(model, s.Q_draws, s.weights; quantiles=quantiles,
                               uniform_unweighted=false)
end

"""
    structural_shocks(result)

Stored structural shocks of a statistical identification result. Types without a
`shocks` series (Markov-switching, external volatility) throw; recover them with
`structural_shocks(model, result.Q)`.
"""
function structural_shocks(result::AbstractNonGaussianSVAR)
    if hasfield(typeof(result), :shocks)
        sh = getfield(result, :shocks)
        !isempty(sh) && return sh
    end
    if hasfield(typeof(result), :residuals)
        U = getfield(result, :residuals)
        if !isempty(U)
            B0 = hasfield(typeof(result), :B0) ? getfield(result, :B0) : getfield(result, :B)
            return Matrix((B0 \ U')')
        end
    end
    throw(ArgumentError(
        "structural_shocks(result): $(typeof(result).name.name) does not store shocks; " *
        "use structural_shocks(model, result.Q)"))
end

# =============================================================================
# SID-20: shock labels (signed permutation of B₀)
# =============================================================================

"""
    label_shocks(result::AbstractNonGaussianSVAR;
                 by::Symbol=:restrictions, restrictions=nothing, B_ref=nothing,
                 variables=nothing, shock_names=nothing,
                 sign_convention::Symbol=:positive_diagonal) -> typeof(result)

Relabel statistically identified shocks by a signed permutation of the columns
of `B₀` (and of `Q`, stored shocks, and column-tied `Λ`).

# Keyword Arguments
- `by::Symbol=:restrictions`: matching rule — `:restrictions` maximizes satisfied impact-sign restrictions (`n ≤ 8` exhaustive; greedy otherwise), `:max_impact` assigns column `j` to the shock with largest `|B₀[var_j, ·]|` relative to column norm, and `:reference` aligns columns to `B_ref`.
- `restrictions=nothing`: sign matrix (`±1`/`0`), `SVARRestrictions`, or vector of horizon-0 `SignRestriction`s (required when `by == :restrictions`).
- `B_ref=nothing`: reference ``n \\times n`` structural impact matrix (required when `by == :reference`).
- `variables=nothing`: length-`n` variable indices or names for `by == :max_impact` (defaults to `1:n`).
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.
- `sign_convention::Symbol=:positive_diagonal`: post-permutation sign rule for `by == :max_impact` (`:positive_diagonal` ensures `B₀[j, j] > 0`, `:unit_effect` ensures positive impact on `variables[j]`, `:none` leaves signs unchanged; not applied under `by == :restrictions` or `by == :reference`).
"""
function label_shocks(result::AbstractNonGaussianSVAR;
                      by::Symbol=:restrictions,
                      restrictions=nothing,
                      B_ref=nothing,
                      variables=nothing,
                      shock_names::Union{Nothing,Vector{String}}=nothing,
                      sign_convention::Symbol=:positive_diagonal)
    B0 = hasfield(typeof(result), :B0) ? getfield(result, :B0) : getfield(result, :B)
    n = size(B0, 2)
    size(B0, 1) == n || throw(ArgumentError("label_shocks: B₀ must be square"))
    by in (:restrictions, :max_impact, :reference) || throw(ArgumentError(
        "by must be :restrictions, :max_impact, or :reference, got :$by"))
    sign_convention in (:positive_diagonal, :unit_effect, :none) || throw(ArgumentError(
        "sign_convention must be :positive_diagonal, :unit_effect, or :none, got :$sign_convention"))

    vars = _label_variables(variables, result, n)
    perm, signs = if by === :restrictions
        restrictions === nothing && throw(ArgumentError(
            "by=:restrictions requires restrictions (sign matrix or SVARRestrictions)"))
        _label_by_restrictions(B0, restrictions)
    elseif by === :max_impact
        _label_by_max_impact(B0, vars)
    else
        B_ref === nothing && throw(ArgumentError("by=:reference requires B_ref"))
        size(B_ref) == size(B0) || throw(ArgumentError("B_ref size must match B₀"))
        _match_columns(Matrix{eltype(B0)}(B_ref), Matrix{eltype(B0)}(B0))
    end

    # `:reference` signs come from `_match_columns`; do not overwrite a negative
    # own-effect that the reference impact itself carries.
    if by === :max_impact && sign_convention !== :none
        signs = _apply_sign_convention(B0, perm, signs, sign_convention, vars)
    end

    names = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names must have length $n, got $(length(shock_names))"))
        Vector{String}(shock_names)
    elseif by === :max_impact && variables isa AbstractVector &&
           !isempty(variables) && variables[1] isa AbstractString
        String[String(v) for v in variables]
    else
        nothing
    end
    _signed_perm_result(result, perm, signs; shock_names=names)
end

function _label_variables(variables, result, n::Int)
    variables === nothing && return collect(1:n)
    length(variables) == n || throw(ArgumentError(
        "variables must have length $n, got $(length(variables))"))
    if eltype(variables) <: Integer
        v = Int[Int(i) for i in variables]
        all(1 .<= v .<= n) || throw(ArgumentError("variables must be in 1:$n"))
        return v
    end
    names = hasfield(typeof(result), :varnames) ? getfield(result, :varnames) :
            String["Var $i" for i in 1:n]
    [_resolve_var_index(v, names, n) for v in variables]
end

function _resolve_var_index(var, names::Vector{String}, n::Int)
    if var isa Integer
        (1 <= Int(var) <= n) || throw(ArgumentError("variable index $var not in 1:$n"))
        return Int(var)
    elseif var isa AbstractString || var isa Symbol
        s = String(var)
        idx = findfirst(==(s), names)
        idx === nothing && throw(ArgumentError("variable \"$s\" not in $names"))
        return idx
    end
    throw(ArgumentError("variable must be an index or name, got $(typeof(var))"))
end

function _restriction_sign_matrix(restrictions::AbstractMatrix, n::Int)
    size(restrictions) == (n, n) || throw(ArgumentError(
        "restriction matrix must be $n × $n, got $(size(restrictions))"))
    Int.(sign.(restrictions))
end

function _restriction_sign_matrix(restrictions::SVARRestrictions, n::Int)
    n == restrictions.n_vars || throw(ArgumentError(
        "SVARRestrictions.n_vars=$(restrictions.n_vars) does not match n=$n"))
    S = zeros(Int, n, n)
    for r in restrictions.signs
        if r isa SignRestriction && r.horizon == 0
            S[r.variable, r.shock] = r.sign
        end
    end
    S
end

function _restriction_sign_matrix(restrictions, n::Int)
    S = zeros(Int, n, n)
    rs = restrictions isa AbstractSVARRestriction ? (restrictions,) : restrictions
    for item in rs
        r = item
        if r isa AbstractVector
            for rr in r
                if rr isa SignRestriction && rr.horizon == 0
                    S[rr.variable, rr.shock] = rr.sign
                end
            end
        elseif r isa SignRestriction && r.horizon == 0
            S[r.variable, r.shock] = r.sign
        end
    end
    S
end

function _col_restriction_score(Bcol::AbstractVector, j::Int, S::AbstractMatrix)
    sc = 0
    @inbounds for i in eachindex(Bcol)
        sij = S[i, j]
        sij == 0 && continue
        sc += Int(sign(Bcol[i]) == sij)
    end
    sc
end

function _label_by_restrictions(B0::AbstractMatrix{T}, restrictions) where {T<:AbstractFloat}
    n = size(B0, 2)
    S = _restriction_sign_matrix(restrictions, n)
    n_restr = count(!iszero, S)
    n_restr == 0 && throw(ArgumentError("restrictions contain no horizon-0 sign restrictions"))
    best_perm = collect(1:n)
    best_signs = ones(Int, n)
    best_score = -1
    n_ties = 0
    if n <= 8
        for perm in _permutations(n)
            signs = ones(Int, n)
            sc = 0
            @inbounds for j in 1:n
                col = view(B0, :, perm[j])
                s_plus = _col_restriction_score(col, j, S)
                s_minus = _col_restriction_score(-col, j, S)
                if s_minus > s_plus
                    signs[j] = -1
                    sc += s_minus
                else
                    signs[j] = 1
                    sc += s_plus
                end
            end
            if sc > best_score
                best_score = sc
                best_perm = collect(perm)
                best_signs = signs
                n_ties = 1
            elseif sc == best_score
                n_ties += 1
            end
        end
    else
        used = falses(n)
        best_perm = zeros(Int, n)
        best_signs = ones(Int, n)
        best_score = 0
        for j in 1:n
            bk, bs, bsc = 0, 1, -1
            for k in 1:n
                used[k] && continue
                col = view(B0, :, k)
                s_plus = _col_restriction_score(col, j, S)
                s_minus = _col_restriction_score(-col, j, S)
                if s_minus > s_plus && s_minus > bsc
                    bk, bs, bsc = k, -1, s_minus
                elseif s_plus >= bsc
                    bk, bs, bsc = k, 1, s_plus
                end
            end
            best_perm[j] = bk
            best_signs[j] = bs
            used[bk] = true
            best_score += bsc
        end
        n_ties = 1
    end
    if best_score < n_restr
        @warn "label_shocks: $(n_restr - best_score) of $n_restr sign restrictions remain unsatisfied"
    end
    n_ties > 1 && @warn "label_shocks: $n_ties signed permutations attain the same restriction score; labels are ambiguous"
    (best_perm, best_signs)
end

function _label_by_max_impact(B0::AbstractMatrix{T}, variables::Vector{Int}) where {T<:AbstractFloat}
    n = size(B0, 2)
    coln = [norm(view(B0, :, k)) + eps(T) for k in 1:n]
    S = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, k in 1:n
        S[j, k] = abs(B0[variables[j], k]) / coln[k]
    end
    best_perm = collect(1:n)
    best_score = -T(Inf)
    n_ties = 0
    if n <= 8
        for perm in _permutations(n)
            sc = zero(T)
            @inbounds for j in 1:n
                sc += S[j, perm[j]]
            end
            if sc > best_score + T(10) * eps(T)
                best_score = sc
                best_perm = collect(perm)
                n_ties = 1
            elseif abs(sc - best_score) <= T(10) * eps(T)
                n_ties += 1
            end
        end
    else
        used = falses(n)
        best_perm = zeros(Int, n)
        for j in 1:n
            k = argmax(i -> used[i] ? -T(Inf) : S[j, i], 1:n)
            best_perm[j] = k
            used[k] = true
        end
        n_ties = 1
    end
    n_ties > 1 && @warn "label_shocks: max-impact assignment is ambiguous"
    signs = ones(Int, n)
    (best_perm, signs)
end

function _apply_sign_convention(B0::AbstractMatrix{T}, perm::Vector{Int}, signs::Vector{Int},
                                 convention::Symbol, variables::Vector{Int}) where {T<:AbstractFloat}
    n = length(perm)
    out = copy(signs)
    @inbounds for j in 1:n
        col = view(B0, :, perm[j])
        i = convention === :unit_effect ? variables[j] : j
        s = out[j]
        impact = s * col[i]
        if impact < 0
            out[j] = -s
        end
    end
    out
end

function _col_signed(M::AbstractMatrix{T}, perm::Vector{Int}, signs::Vector{Int}) where {T}
    out = Matrix{T}(M[:, perm])
    @inbounds for j in eachindex(perm)
        signs[j] < 0 && (out[:, j] .*= -one(T))
    end
    out
end

function _row_signed(M::AbstractMatrix{T}, perm::Vector{Int}, signs::Vector{Int}) where {T}
    out = Matrix{T}(M[perm, :])
    @inbounds for j in eachindex(perm)
        signs[j] < 0 && (out[j, :] .*= -one(T))
    end
    out
end

function _permute_dist_params(d::Dict, perm::Vector{Int}, signs::Vector{Int}, n::Int)
    out = Dict{Symbol,Any}()
    for (k, v) in d
        if k === :all_params && v isa AbstractVector && !isempty(v) && length(v) % n == 0
            nblk = length(v) ÷ n
            parts = [v[((b - 1) * n + 1):(b * n)][perm] for b in 1:nblk]
            if (haskey(d, :alpha) && nblk == 1) || (haskey(d, :kappa) && nblk == 2)
                @inbounds for j in 1:n
                    signs[j] < 0 && (parts[1][j] = -parts[1][j])
                end
            elseif haskey(d, :mu1) && nblk == 3
                @inbounds for j in 1:n
                    signs[j] < 0 && (parts[2][j] = -parts[2][j])
                end
            end
            out[k] = vcat(parts...)
        elseif v isa AbstractVector && length(v) == n
            vv = v[perm]
            if k === :alpha || k === :kappa || k === :mu1 || k === :mu2
                vv = copy(vv)
                @inbounds for j in 1:n
                    signs[j] < 0 && (vv[j] = -vv[j])
                end
            end
            out[k] = vv
        else
            out[k] = v
        end
    end
    out
end

function _permute_statid_field(f::Symbol, v, perm::Vector{Int}, signs::Vector{Int},
                                n::Int, shock_names, Q_new, theta_from_q::Bool)
    f === :B0 && return _col_signed(v, perm, signs)
    f === :Q && return Q_new === nothing ? _col_signed(v, perm, signs) : Q_new
    f === :W && return _row_signed(v, perm, signs)
    f === :se && return (v isa AbstractMatrix && size(v) == (n, n)) ?
        _col_signed(v, perm, ones(Int, n)) : v
    f === :shocks && return (v isa AbstractMatrix && size(v, 2) == n) ?
        _col_signed(v, perm, signs) : v
    f === :cond_var && return (v isa AbstractMatrix && size(v, 2) == n) ? v[:, perm] : v
    f === :garch_params && return (v isa AbstractMatrix && size(v, 1) == n) ? v[perm, :] : v
    if f === :Lambda && v isa AbstractVector
        return [λ isa AbstractVector && length(λ) == n ? λ[perm] : λ for λ in v]
    end
    f === :shock_names && return shock_names
    if f === :theta
        Q_new === nothing && return v
        theta_from_q && return _orthogonal_to_givens(Q_new, n)
        # Givens angles parameterize SO(n); an improper rotation is not reconstructed.
        return fill(eltype(v)(NaN), length(v))
    end
    f === :dist_params && return v isa Dict ? _permute_dist_params(v, perm, signs, n) : v
    v
end

_transform_statid_vcov(result, perm::Vector{Int}, signs::Vector{Int}, n::Int, Q_new) =
    hasfield(typeof(result), :vcov) ? getfield(result, :vcov) : nothing

function _signed_perm_result(result::R, perm::Vector{Int}, signs::Vector{Int};
                             shock_names::Union{Nothing,Vector{String}}=nothing) where {R}
    n = size(result.B0, 2)
    Q_new = hasfield(R, :Q) ? _col_signed(getfield(result, :Q), perm, signs) : nothing
    theta_from_q = Q_new !== nothing && det(Q_new) > 0
    if hasfield(R, :theta) && Q_new !== nothing && !theta_from_q
        @warn "label_shocks: det(Q) < 0 after signed permutation; Givens angles (theta) " *
              "parameterize SO(n) and are set to NaN. Use Q as the source of truth."
    end
    vcov_new = hasfield(R, :vcov) ? _transform_statid_vcov(result, perm, signs, n, Q_new) : nothing
    names_new = if shock_names !== nothing
        Vector{String}(shock_names)
    elseif hasfield(R, :shock_names)
        getfield(result, :shock_names)[perm]
    else
        _default_shock_names(n)
    end
    vals = ntuple(fieldcount(R)) do i
        f = fieldname(R, i)
        v = getfield(result, f)
        f === :vcov && vcov_new !== nothing ? vcov_new :
            _permute_statid_field(f, v, perm, signs, n, names_new, Q_new, theta_from_q)
    end
    R(vals...)
end

# =============================================================================
# SID-20: unit-effect IRF scaling of Q
# =============================================================================

"""Scale rotation columns so selected impact entries equal `value`."""
function _unit_effect_specs(Q::AbstractMatrix{T}, model::VARModel{T},
                            shock_size) where {T<:AbstractFloat}
    n = size(Q, 2)
    L = safe_cholesky(model.Sigma)
    B0 = Matrix{T}(L * Q)
    if shock_size === nothing
        return Tuple{Int,Int,T}[(j, j, one(T)) for j in 1:n]
    end
    shock_size isa Pair || throw(ArgumentError(
        "shock_size must be a Pair (variable => value), got $(typeof(shock_size))"))
    k = _resolve_var_index(shock_size.first, model.varnames, n)
    value = T(shock_size.second)
    j = Int(argmax(abs.(view(B0, k, :))))
    Tuple{Int,Int,T}[(k, j, value)]
end

function _apply_irf_scale(Q::AbstractMatrix{T}, model::VARModel{T},
                          specs) where {T<:AbstractFloat}
    specs === nothing && return Q
    Qs = Matrix{T}(Q)
    L = safe_cholesky(model.Sigma)
    for (k, j, value) in specs
        b = (L * Qs)[k, j]
        abs(b) < T(100) * eps(T) && throw(ArgumentError(
            "unit-effect normalisation: impact of shock $j on variable $k is zero"))
        Qs[:, j] .*= value / b
    end
    Qs
end

function _scale_irf_values!(vals::AbstractArray{T,3}, specs) where {T<:AbstractFloat}
    specs === nothing && return vals
    for (k, j, value) in specs
        b = vals[1, k, j]
        abs(b) < T(100) * eps(T) && continue
        vals[:, :, j] .*= value / b
    end
    vals
end

function _scale_irf_draws!(draws::AbstractArray{T,4}, specs) where {T<:AbstractFloat}
    specs === nothing && return draws
    n_acc = size(draws, 1)
    @inbounds for i in 1:n_acc
        for (k, j, value) in specs
            b = draws[i, 1, k, j]
            abs(b) < T(100) * eps(T) && continue
            draws[i, :, :, j] .*= value / b
        end
    end
    draws
end

function _unit_effect_requested(normalize)
    eff = normalize === nothing ? :unit_variance : normalize
    eff in (:unit_variance, :unit_effect) || throw(ArgumentError(
        "normalize must be :unit_variance or :unit_effect, got :$eff"))
    eff === :unit_effect
end

function _unit_effect_specs_from_irf(irfvals::AbstractArray{T,3}, varnames::Vector{String},
                                     shock_size) where {T<:AbstractFloat}
    n = size(irfvals, 3)
    if shock_size === nothing
        return Tuple{Int,Int,T}[(j, j, one(T)) for j in 1:n]
    end
    shock_size isa Pair || throw(ArgumentError(
        "shock_size must be a Pair (variable => value), got $(typeof(shock_size))"))
    k = _resolve_var_index(shock_size.first, varnames, n)
    value = T(shock_size.second)
    j = Int(argmax(abs.(view(irfvals, 1, k, :))))
    Tuple{Int,Int,T}[(k, j, value)]
end
_unit_effect_specs_from_irf(irfvals::AbstractArray{T,3}, model::VARModel{T},
                            shock_size) where {T<:AbstractFloat} =
    _unit_effect_specs_from_irf(irfvals, model.varnames, shock_size)

function _infer_quantile_level(draws::Array{T,4}, bound::Array{T,3}, default_q::T) where {T<:AbstractFloat}
    n_d, H, nv, ns = size(draws)
    n_d <= 1 && return default_q
    qs = T[]
    @inbounds for h in 1:H, i in 1:nv, j in 1:ns
        b = bound[h, i, j]
        isfinite(b) || continue
        v = sort!(Vector{T}(@view draws[:, h, i, j]))
        span = v[end] - v[1]
        span <= T(100) * eps(T) && continue
        idx = searchsortedlast(v, b)
        if 1 <= idx < n_d
            dv = v[idx + 1] - v[idx]
            frac = dv > zero(T) ? clamp((b - v[idx]) / dv, zero(T), one(T)) : zero(T)
            push!(qs, (T(idx - 1) + frac) / T(n_d - 1))
        elseif idx == n_d && abs(b - v[n_d]) <= T(100) * eps(T) * max(one(T), abs(b))
            push!(qs, one(T))
        end
    end
    isempty(qs) ? default_q : clamp(median(qs), zero(T), one(T))
end

function _scale_setid_irf(med, lo, hi, draws, specs;
                          conf_level::Union{Nothing,Real}=nothing,
                          weights::Union{Nothing,AbstractVector}=nothing)
    specs === nothing && return med, lo, hi, draws
    T = eltype(med)
    if draws !== nothing && size(draws, 1) >= 1
        # Normalize EACH accepted draw individually by its own contemporaneous impact
        # so h=0 impact on the target variable is identically `value` across all draws.
        q_lo, q_hi = if conf_level !== nothing
            a = (one(T) - T(conf_level)) / T(2)
            (a, one(T) - a)
        else
            (_infer_quantile_level(draws, lo, (one(T) - T(DEFAULT_CI_MACRO)) / T(2)),
             _infer_quantile_level(draws, hi, (one(T) + T(DEFAULT_CI_MACRO)) / T(2)))
        end
        dc = copy(draws)
        _scale_irf_draws!(dc, specs)
        H, nv, ns = size(med)
        medc = similar(med)
        loc = similar(lo)
        hic = similar(hi)
        use_w = weights !== nothing && length(weights) == size(dc, 1)
        @inbounds for h in 1:H, i in 1:nv, j in 1:ns
            v = @view dc[:, h, i, j]
            if use_w
                loc[h, i, j] = _weighted_quantile(v, weights, q_lo)
                medc[h, i, j] = _weighted_quantile(v, weights, T(0.5))
                hic[h, i, j] = _weighted_quantile(v, weights, q_hi)
            else
                loc[h, i, j] = quantile(v, q_lo)
                medc[h, i, j] = quantile(v, T(0.5))
                hic[h, i, j] = quantile(v, q_hi)
            end
        end
        return medc, loc, hic, dc
    end
    medc = copy(med)
    loc = copy(lo)
    hic = copy(hi)
    for (k, j, value) in specs
        b = medc[1, k, j]
        abs(b) < T(100) * eps(T) && continue
        sc = value / b
        medc[:, :, j] .*= sc
        loc[:, :, j] .*= sc
        hic[:, :, j] .*= sc
        if sc < 0
            tmp = copy(loc[:, :, j])
            loc[:, :, j] = hic[:, :, j]
            hic[:, :, j] = tmp
        end
    end
    medc, loc, hic, nothing
end
