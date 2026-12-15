# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Max-share identification (Uhlig 2003; Francis, Owyang, Roush & DiCecio 2014;
Barsky & Sims 2011; Angeletos, Collard & Dellas 2020).
"""

# =============================================================================
# Result
# =============================================================================

"""
    MaxShareResult{T} <: AbstractAnalysisResult

Max-share (forecast-error-variance / spectral-share) identification of one or
more structural shocks. The first `n_shocks` columns of `Q` are identified;
remaining columns are an orthogonal complement (`is_partial=true` when that
complement is nonempty).

# Fields
- `Q`: orthogonal rotation; identified columns occupy the leading positions
- `q`: first identified column of `Q`
- `target`: index of the target variable
- `horizons`: time-domain window (`nothing` under frequency-domain identification)
- `band`: frequency band `(ω₁, ω₂)` (`nothing` under time-domain identification)
- `share`: leading eigenvalue of `S` divided by `tr(S)`
- `eigvals`: eigenvalues of `S` in descending order
- `varnames`, `shock_names`
- `is_partial`: `true` when unidentified columns remain
"""
struct MaxShareResult{T<:AbstractFloat} <: AbstractAnalysisResult
    Q::Matrix{T}
    q::Vector{T}
    target::Int
    horizons::Union{UnitRange{Int},Nothing}
    band::Union{Tuple{T,T},Nothing}
    share::T
    eigvals::Vector{T}
    varnames::Vector{String}
    shock_names::Vector{String}
    is_partial::Bool
end

function Base.show(io::IO, r::MaxShareResult{T}) where {T}
    n = size(r.Q, 1)
    window = if r.band !== nothing
        "band ($(round(r.band[1]; digits=3)), $(round(r.band[2]; digits=3)))"
    else
        "horizons $(r.horizons)"
    end
    spec = Any[
        "Variables"     n;
        "Target"        "$(r.varnames[r.target]) ($(r.target))";
        "Window"        window;
        "FEV share"     _fmt(r.share; digits=3);
        "Partial"       r.is_partial ? "Yes" : "No";
    ]
    _pretty_table(io, spec;
        title = "Max-Share Identification Result",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    _matrix_table(io, r.Q, "Rotation Matrix (Q)";
        row_labels=r.varnames,
        col_labels=r.shock_names)
    r.is_partial && println(io,
        "Partial identification: FEVD/HD of unidentified shocks are not identified.")
end

# =============================================================================
# Public entry
# =============================================================================

"""
    identify_max_share(model::VARModel; target, horizons=nothing, band=nothing,
                       cumulative::Bool=false, n_shocks::Int=1, previous=nothing,
                       n_quad::Int=32, shock_names=nothing) -> MaxShareResult

Identify the shock (or `n_shocks` shocks) that maximises the forecast-error
variance of `target` over `horizons`, or the spectral mass of `target` on
`band=(ω₁, ω₂)`.

Time domain (Francis, Owyang, Roush & DiCecio 2014; Barsky & Sims 2011):

```math
S = \\sum_{h \\in \\mathcal{H}} (e_i' \\Phi_h L)'(e_i' \\Phi_h L), \\qquad
q_1 = \\arg\\max_{q'q=1} q'Sq
```

Frequency domain (Angeletos, Collard & Dellas 2020): Gauss–Legendre quadrature
of the same quadratic form with the VAR transfer function on `band`.

`previous` (a vector or `n × k` matrix of earlier rotation columns) restricts
the maximisation to the orthogonal complement — the Barsky–Sims news-shock
construction after a surprise-TFP column. Sign-normalise so the target impact
is positive. Complete `Q` with an orthogonal complement; remaining columns are
unidentified.

# Keyword Arguments
- `target::Union{Int,AbstractString}`: index or name of the target variable whose variance share is maximized.
- `horizons::Union{Nothing,UnitRange{Int},AbstractVector{<:Integer}}=nothing`: forecast horizons in the time domain (defaults to `0:20` when `band === nothing`).
- `band::Union{Nothing,Tuple{<:Real,<:Real}}=nothing`: frequency band `(ω₁, ω₂)` for spectral max-share identification (mutually exclusive with `horizons`).
- `cumulative::Bool=false`: when `true`, maximize the variance share of the cumulative response rather than the level response at each horizon.
- `n_shocks::Int=1`: number of orthogonal shocks to identify sequentially as leading eigenvectors of `S`.
- `previous::Union{Nothing,AbstractVector,AbstractMatrix}=nothing`: previously identified rotation column(s) to project out of the search space.
- `n_quad::Int=32`: number of Gauss–Legendre quadrature nodes used for frequency-domain integration on `band`.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock names.
"""
function identify_max_share(model::VARModel{T};
                           target::Union{Int,AbstractString},
                           horizons::Union{Nothing,UnitRange{Int},AbstractVector{<:Integer}}=nothing,
                           band::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
                           cumulative::Bool=false,
                           n_shocks::Int=1,
                           previous::Union{Nothing,AbstractVector,AbstractMatrix}=nothing,
                           n_quad::Int=32,
                           shock_names::Union{Nothing,Vector{String}}=nothing,
                           kwargs...) where {T<:AbstractFloat}
    isempty(kwargs) || throw(ArgumentError(
        "identify_max_share: unknown keyword argument(s): $(join(keys(kwargs), ", "))"))
    n = nvars(model)
    tgt = _maxshare_resolve_target(target, model.varnames, n)
    n_shocks >= 1 || throw(ArgumentError("n_shocks must be ≥ 1"))
    n_quad >= 1 || throw(ArgumentError("n_quad must be ≥ 1"))

    Qprev = previous === nothing ? nothing : _maxshare_orthonormal_previous(previous, n, T)
    kprev = Qprev === nothing ? 0 : size(Qprev, 2)
    n_shocks + kprev <= n || throw(ArgumentError(
        "n_shocks=$n_shocks plus $(kprev) previous columns exceeds n=$n"))

    if band !== nothing && horizons !== nothing
        throw(ArgumentError("specify either horizons or band, not both"))
    end
    if band !== nothing && cumulative
        throw(ArgumentError("cumulative=true is not supported with frequency-domain band identification"))
    end

    L = cholesky_factor(model)
    A = extract_ar_coefficients(model.B, n, model.p)

    hs_store, band_store, S, Phi_ref = if band !== nothing
        ω1, ω2 = T(band[1]), T(band[2])
        (isfinite(ω1) && isfinite(ω2) && zero(T) <= ω1 < ω2 <= T(π) + T(1e-12)) ||
            throw(ArgumentError("band must satisfy 0 ≤ ω₁ < ω₂ ≤ π, got ($ω1, $ω2)"))
        ω2 = min(ω2, T(π))
        Sω = _maxshare_S_frequency(A, L, tgt, ω1, ω2, n_quad, T)
        # Reference terminal-horizon IRF matrix for sign normalization if impact is zero
        h_ref = clamp(round(Int, Float64(π) / max(Float64(ω1 + ω2) / 2, 1e-3)), 1, 20)
        Phi_f = ma_coefficients(model, h_ref + 1)
        nothing, (ω1, ω2), Sω, Matrix{T}(Phi_f[h_ref + 1] * L)
    else
        hs = _maxshare_horizons(horizons)
        Hmax = maximum(hs)
        Phi = ma_coefficients(model, Hmax + 1)
        St = _maxshare_S_time(Phi, L, tgt, hs, cumulative, T)
        pref = if cumulative
            PsiL = zeros(T, n, n)
            for h in 0:Hmax
                PsiL .+= Phi[h + 1] * L
            end
            PsiL
        else
            Matrix{T}(Phi[Hmax + 1] * L)
        end
        _maxshare_unitrange(hs), nothing, St, pref
    end

    S = Matrix{T}((S + S') / T(2))
    # Total target variance over the chosen window/band BEFORE projecting out `previous`
    trS_total = tr(S)
    trS_total > T(1e-14) || throw(IdentificationError(
        "max-share criterion matrix S is numerically zero for the chosen window"))

    evals, evecs = if Qprev !== nothing
        # Work in an explicit orthonormal basis N_orth of span(Qprev)^⊥ (dim n - kprev)
        # so zero eigenvalues inside span(Qprev) can never leak into leading eigenvectors.
        F_prev = svd(Matrix{T}(transpose(Qprev)); full=true)
        N_orth = Matrix{T}(transpose(F_prev.Vt))[:, (kprev + 1):n]
        S_red = Matrix{T}((transpose(N_orth) * S * N_orth + (transpose(N_orth) * S * N_orth)') / T(2))
        tr(S_red) > T(1e-14) || throw(IdentificationError(
            "max-share criterion matrix S is numerically zero in the orthogonal complement of previous"))
        ev_red, ec_red = _maxshare_leading(S_red, n_shocks, T)
        vcat(ev_red, zeros(T, kprev)), N_orth * ec_red
    else
        _maxshare_leading(S, n_shocks, T)
    end

    for j in 1:n_shocks
        _maxshare_sign_normalize!(view(evecs, :, j), L, tgt; Phi_ref=Phi_ref)
    end
    Q = _complete_maxshare_Q(evecs, n; Qprev=Qprev)
    share = evals[1] / trS_total
    share = T(clamp(share, zero(T), one(T)))

    snames = something(shock_names, _maxshare_shock_names(n, n_shocks))
    length(snames) == n || throw(ArgumentError("shock_names must have length n=$n"))

    MaxShareResult{T}(Q, Vector{T}(Q[:, 1]), tgt, hs_store, band_store,
                      T(share), evals, copy(model.varnames), Vector{String}(snames),
                      n_shocks < n)
end

identify_max_share(model::VARModel, target::Union{Int,AbstractString}; kwargs...) =
    identify_max_share(model; target=target, kwargs...)

# =============================================================================
# Internals
# =============================================================================

function _maxshare_resolve_target(target::Integer, varnames::Vector{String}, n::Int)
    (1 <= target <= n) || throw(ArgumentError("target must be in 1:$n"))
    Int(target)
end

function _maxshare_resolve_target(target::AbstractString, varnames::Vector{String}, n::Int)
    idx = findfirst(==(String(target)), varnames)
    idx === nothing && throw(ArgumentError(
        "target \"$target\" is not in varnames $(varnames)"))
    idx
end

function _maxshare_horizons(horizons::Nothing)
    0:20
end

function _maxshare_horizons(horizons::UnitRange{Int})
    first(horizons) >= 0 || throw(ArgumentError("horizons must be ≥ 0"))
    isempty(horizons) && throw(ArgumentError("horizons must be nonempty"))
    horizons
end

function _maxshare_horizons(horizons::AbstractVector{<:Integer})
    isempty(horizons) && throw(ArgumentError("horizons must be nonempty"))
    hs = sort!(unique(Int.(horizons)))
    first(hs) >= 0 || throw(ArgumentError("horizons must be ≥ 0"))
    hs
end

function _maxshare_unitrange(hs::UnitRange{Int})
    hs
end

function _maxshare_unitrange(hs::AbstractVector{Int})
    r = first(hs):last(hs)
    length(r) == length(hs) || throw(ArgumentError(
        "horizons must be a contiguous unit range (got a gapped vector)"))
    r
end

function _maxshare_orthonormal_previous(previous, n::Int, ::Type{T}) where {T<:AbstractFloat}
    M = previous isa AbstractVector ? reshape(Vector{T}(previous), :, 1) : Matrix{T}(previous)
    size(M, 1) == n || throw(ArgumentError("previous must have $n rows, got $(size(M, 1))"))
    k = size(M, 2)
    k < 1 && throw(ArgumentError("previous has no columns"))
    k < n || throw(ArgumentError("previous has too many columns"))
    F = qr(M)
    Q = Matrix{T}(F.Q)
    s = [i <= k && F.R[i, i] < zero(T) ? -one(T) : one(T) for i in 1:k]
    Q[:, 1:k] * Diagonal(s)
end

function _maxshare_S_time(Phi::Vector{<:AbstractMatrix{T}}, L::AbstractMatrix{T},
                          target::Int, horizons, cumulative::Bool,
                          ::Type{T}) where {T<:AbstractFloat}
    n = size(L, 1)
    S = zeros(T, n, n)
    v = zeros(T, n)
    if cumulative
        PsiL = zeros(T, n, n)
        hmax = maximum(horizons)
        @inbounds for h in 0:hmax
            mul!(PsiL, Phi[h + 1], L, one(T), one(T))
            if h in horizons
                v .= @view PsiL[target, :]
                S .+= v * v'
            end
        end
    else
        scratch = zeros(T, n, n)
        @inbounds for h in horizons
            mul!(scratch, Phi[h + 1], L)
            v .= @view scratch[target, :]
            S .+= v * v'
        end
    end
    S
end

function _maxshare_S_frequency(A::Vector{<:AbstractMatrix{T}}, L::AbstractMatrix{T},
                               target::Int, ω1::T, ω2::T, n_quad::Int,
                               ::Type{T}) where {T<:AbstractFloat}
    n = size(L, 1)
    p = length(A)
    nodes, weights = _gauss_legendre_interval(n_quad, ω1, ω2)
    S = zeros(T, n, n)
    Lc = Matrix{Complex{T}}(L)
    @inbounds for i in eachindex(nodes)
        ω = nodes[i]
        w = weights[i]
        M = Matrix{Complex{T}}(I, n, n)
        zk = one(Complex{T})
        z = cis(-ω)
        for j in 1:p
            zk *= z
            M .-= A[j] .* zk
        end
        CL = M \ Lc
        r = CL[target, :]
        S .+= w .* real.(r * r')
    end
    S
end

function _maxshare_leading(S::AbstractMatrix{T}, n_shocks::Int,
                           ::Type{T}) where {T<:AbstractFloat}
    F = eigen(Symmetric(S))
    idx = sortperm(F.values; rev=true)
    evals = Vector{T}(F.values[idx])
    evecs = Matrix{T}(F.vectors[:, idx[1:n_shocks]])
    for j in 1:n_shocks
        nrm = norm(view(evecs, :, j))
        nrm < T(1e-12) && throw(IdentificationError(
            "max-share eigenvector $j is numerically zero"))
        evecs[:, j] ./= nrm
    end
    evals, evecs
end

function _maxshare_sign_normalize!(q::AbstractVector{T}, L::AbstractMatrix{T},
                                   target::Int;
                                   Phi_ref::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    impact = dot(view(L, target, :), q)
    tol = T(1e-10) * max(norm(view(L, target, :)), one(T))
    if abs(impact) > tol
        impact < zero(T) && (q .*= -one(T))
        return q
    end
    # Contemporaneous impact is zero (e.g., Barsky–Sims news shock): normalize
    # so the target variable responds positively at the terminal horizon.
    if Phi_ref !== nothing
        term_resp = dot(view(Phi_ref, target, :), q)
        tol_ref = T(1e-10) * max(norm(view(Phi_ref, target, :)), one(T))
        if abs(term_resp) > tol_ref
            term_resp < zero(T) && (q .*= -one(T))
            return q
        end
    end
    k = findfirst(x -> abs(x) > T(1e-12), q)
    k !== nothing && q[k] < zero(T) && (q .*= -one(T))
    q
end

function _complete_maxshare_Q(Qid::AbstractMatrix{T}, n::Int;
                              Qprev::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    k = size(Qid, 2)
    k == n && return Matrix{T}(Qid)
    base = Qprev === nothing ? Matrix{T}(Qid) : hcat(Matrix{T}(Qid), Matrix{T}(Qprev))
    kb = size(base, 2)
    if kb == n
        return base
    end
    F_svd = svd(Matrix{T}(transpose(base)); full=true)
    comp = Matrix{T}(transpose(F_svd.Vt))[:, (kb + 1):n]
    hcat(base, comp)
end

function _maxshare_shock_names(n::Int, n_shocks::Int)
    sn = Vector{String}(undef, n)
    @inbounds for j in 1:n_shocks
        sn[j] = n_shocks == 1 ? "Max-share" : "Max-share $j"
    end
    u = 1
    @inbounds for i in (n_shocks + 1):n
        sn[i] = "Unidentified $u"
        u += 1
    end
    sn
end
