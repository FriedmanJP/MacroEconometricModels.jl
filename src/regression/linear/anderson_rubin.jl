# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Anderson-Rubin weak-instrument-robust inference (T244 / #343).

Weak instruments do not merely inflate the first-stage F: they invalidate the 2SLS Wald
confidence interval, whose coverage can be far below nominal no matter how large the
sample. The Anderson-Rubin (1949) test has correct size **regardless of instrument
strength**, and inverting it gives a confidence set with correct coverage. This completes
the weak-IV suite begun with the partial first-stage F, Cragg-Donald, Kleibergen-Paap and
Stock-Yogo critical values.

Provides:
- `AndersonRubinTest` / `test_anderson_rubin` — the test at a hypothesized value
- `AndersonRubinCI` / `anderson_rubin_ci` — the confidence set obtained by inverting it

References:
- Anderson, T. W. & Rubin, H. (1949). Estimation of the Parameters of a Single Equation in
  a Complete System of Stochastic Equations. *Annals of Mathematical Statistics*, 20(1), 46-63.
- Andrews, I., Stock, J. H. & Sun, L. (2019). Weak Instruments in Instrumental Variables
  Regression: Theory and Practice. *Annual Review of Economics*, 11, 727-753.
"""


# =============================================================================
# Result containers
# =============================================================================

"""
    AndersonRubinTest{T}

Anderson-Rubin test of `H₀: β_endog = β₀`, valid under arbitrarily weak instruments.

# Fields
- `beta0::Vector{T}` — the hypothesized coefficient vector on the endogenous regressors
- `statistic::T` — the AR statistic in `F` form (Wald divided by `q`)
- `p_value::T` — p-value under the reference distribution
- `df1::Int` — `q`, the number of excluded instruments
- `df2::Int` — residual degrees of freedom `n − m` (`F` reference only)
- `distribution::Symbol` — `:F` (homoskedastic) or `:chisq` (robust / clustered)
- `cov_type::Symbol` — covariance used to weight the statistic
- `endog_names::Vector{String}` — names of the endogenous regressors
"""
struct AndersonRubinTest{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    beta0::Vector{T}
    statistic::T
    p_value::T
    df1::Int
    df2::Int
    distribution::Symbol
    cov_type::Symbol
    endog_names::Vector{String}
end

StatsAPI.pvalue(r::AndersonRubinTest) = r.p_value

function Base.show(io::IO, t::AndersonRubinTest{T}) where {T}
    dist = t.distribution === :F ? "F($(t.df1), $(t.df2))" : "χ²($(t.df1))/$(t.df1)"
    h0 = join(["$(n) = $(_fmt(b))" for (n, b) in zip(t.endog_names, t.beta0)], ", ")
    h1 = join(["$(n) ≠ $(_fmt(b))" for (n, b) in zip(t.endog_names, t.beta0)], " or ")
    _hypothesis_test_table(io, "Anderson-Rubin Test (weak-instrument robust)";
        h0 = h0,
        h1 = h1,
        spec_rows = Pair{String,Any}[
            "Covariance" => _label(t.cov_type),
            "Excluded instruments" => t.df1,
        ],
        statistic = t.statistic,
        stat_label = "AR statistic",
        dist_label = dist,
        pvalue = t.p_value,
        reject_direction = :greater,
    )
end

"""
    AndersonRubinCI{T}

Anderson-Rubin confidence set for the coefficient on a single endogenous regressor,
obtained by inverting [`test_anderson_rubin`](@ref) over a grid.

Unlike a Wald interval, an AR confidence set need not be a bounded interval. Under weak
identification it can be **unbounded** on one or both sides, a **union** of disjoint
components, the **whole real line**, or **empty** (the last signalling that no value of
`β` is consistent with the over-identifying restrictions). All of these are represented
rather than collapsed into a `[lo, hi]`.

# Fields
- `intervals::Vector{Tuple{T,T}}` — the connected components, in increasing order. An
  unbounded side carries `-Inf` / `Inf`
- `is_empty::Bool` — no value in the searched range is accepted
- `is_whole_line::Bool` — every value in the searched range is accepted
- `bounded::Bool` — the set is contained strictly inside the searched range
- `level::T` — nominal coverage
- `critical_value::T` — the AR critical value at `level`
- `grid_lo::T` / `grid_hi::T` — the searched range
- `wald_lower::T` / `wald_upper::T` — the 2SLS Wald interval, for comparison
- `estimate::T` — the 2SLS point estimate
- `df1::Int` — `q`, the number of excluded instruments
- `distribution::Symbol` — `:F` or `:chisq`
- `endog_name::String` — name of the endogenous regressor
"""
struct AndersonRubinCI{T<:AbstractFloat}
    intervals::Vector{Tuple{T,T}}
    is_empty::Bool
    is_whole_line::Bool
    bounded::Bool
    level::T
    critical_value::T
    grid_lo::T
    grid_hi::T
    wald_lower::T
    wald_upper::T
    estimate::T
    df1::Int
    distribution::Symbol
    endog_name::String
end

"""Render a confidence set as `[a, b]`, `[a, b] ∪ [c, d]`, `(-∞, ∞)`, or `∅`."""
function _ar_set_string(ci::AndersonRubinCI)
    ci.is_empty && return "∅ (empty)"
    ci.is_whole_line && return "(-∞, ∞)"
    parts = String[]
    for (a, b) in ci.intervals
        lo = isfinite(a) ? _fmt(a) : "-∞"
        hi = isfinite(b) ? _fmt(b) : "∞"
        push!(parts, (isfinite(a) ? "[" : "(") * lo * ", " * hi * (isfinite(b) ? "]" : ")"))
    end
    return join(parts, " ∪ ")
end

function Base.show(io::IO, ci::AndersonRubinCI{T}) where {T}
    pct = round(Int, 100 * ci.level)
    shape = ci.is_empty ? "empty" :
            ci.is_whole_line ? "whole line" :
            !ci.bounded ? "unbounded" :
            length(ci.intervals) > 1 ? "disjoint ($(length(ci.intervals)) components)" :
            "bounded interval"
    data = Any[
        "Endogenous regressor"  ci.endog_name;
        "2SLS estimate"         _fmt(ci.estimate);
        "$(pct)% AR set"        _ar_set_string(ci);
        "Shape"                 shape;
        "$(pct)% Wald CI"       "[$(_fmt(ci.wald_lower)), $(_fmt(ci.wald_upper))]";
        "Excluded instruments"  ci.df1;
        "Critical value"        _fmt(ci.critical_value);
        "Searched range"        "[$(_fmt(ci.grid_lo)), $(_fmt(ci.grid_hi))]"
    ]
    _pretty_table(io, data;
        title = "Anderson-Rubin Confidence Set",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    if !ci.bounded && !ci.is_empty
        println(io, "Note: the AR set reaches the edge of the searched range — the " *
                    "instruments are weak enough that the set is unbounded. Trust the AR " *
                    "set, not the Wald interval.")
    end
    return nothing
end

# =============================================================================
# Core machinery
# =============================================================================

"""
    _ar_excluded_basis(X, Z, endogenous) -> (Zb, W, q)

Orthonormal basis `Zb` (n × q) of the excluded-instrument space `M_W Z`, where `W` holds
the included exogenous regressors. Working in this basis makes the AR auxiliary regression
an orthogonal projection (`Zb'Zb = I`) and sidesteps the rank deficiency of `M_W Z`.
"""
function _ar_excluded_basis(X::Matrix{T}, Z::Matrix{T},
                            endogenous::Vector{Int}) where {T<:AbstractFloat}
    n = size(Z, 1)
    k = size(X, 2)
    incl = setdiff(1:k, endogenous)
    W = X[:, incl]
    Zt = isempty(incl) ? Z : _partial_out(Z, W)
    U, S, _ = svd(Zt)
    tol = maximum(S) * n * eps(T)
    q = count(>(tol), S)
    q == 0 && throw(ArgumentError(
        "no excluded instruments: every instrument is spanned by the included exogenous " *
        "regressors, so the Anderson-Rubin test is not defined"))
    return Matrix{T}(U[:, 1:q]), W, q
end

const _AR_VALID_COVS = (:ols, :hc0, :hc1, :hc2, :hc3, :cluster, :twoway, :driscoll_kraay)

"""One-way cluster score outer-product meat for AR auxiliary regression."""
function _ar_cluster_meat(Zb::Matrix{T}, resid::Vector{T},
                          ids::AbstractVector) where {T<:AbstractFloat}
    n, q = size(Zb)
    buckets = _cluster_buckets(ids)
    G = length(buckets)
    G >= 2 || throw(ArgumentError("Need at least 2 clusters, got $G"))
    V = zeros(T, q, q)
    score = Vector{T}(undef, q)
    for idx in buckets
        fill!(score, zero(T))
        @inbounds for i in idx
            ri = resid[i]
            for a in 1:q
                score[a] += Zb[i, a] * ri
            end
        end
        BLAS.ger!(one(T), score, score, V)
    end
    return V, G
end

"""O(n) check whether every level of `fe_ids` maps to a single cluster in `cl`."""
function _ar_fe_nested_in_clusters(fe_ids::AbstractVector, cl::AbstractVector)
    seen = Dict{Any,Any}()
    @inbounds for i in eachindex(fe_ids, cl)
        g = fe_ids[i]
        c = cl[i]
        prev = get(seen, g, nothing)
        if prev === nothing
            seen[g] = c
        elseif prev != c
            return false
        end
    end
    return true
end

"""Row-wise projection leverages `h_i = h_absorb[i] + (P_W)_ii + ||Zb_i||^2`."""
function _ar_hat_diag(W::Matrix{T}, Zb::Matrix{T},
                      h_absorb::Union{Nothing,Vector{T}}=nothing) where {T<:AbstractFloat}
    n, q = size(Zb)
    hw = zeros(T, n)
    if !isempty(W)
        Uw, Sw, _ = svd(W)
        tol_w = maximum(Sw; init=zero(T)) * n * eps(T)
        rw = count(>(tol_w), Sw)
        @inbounds for i in 1:n
            acc = zero(T)
            for c in 1:rw
                acc += Uw[i, c]^2
            end
            hw[i] = acc
        end
    end
    h = Vector{T}(undef, n)
    @inbounds for i in 1:n
        acc_z = zero(T)
        for a in 1:q
            acc_z += Zb[i, a]^2
        end
        ha = h_absorb === nothing ? zero(T) : h_absorb[i]
        h[i] = clamp(ha + hw[i] + acc_z, zero(T), one(T))
    end
    return h
end

"""
Moore–Penrose Wald quadratic form `gamma' V⁺ gamma` on the orthonormal `Zb` basis.
When `psd_project=true` (Cameron–Gelbach–Miller 2011 `:twoway` / `:driscoll_kraay`),
negative eigenvalues are projected to `0` (never floored to `+1e-12`). Eigenvalues
`<= rcond_tol * λ_max` are zeroed out and `df_eff` returns the retained rank.
"""
function _ar_psd_wald(gamma::Vector{T}, V::Matrix{T};
                      psd_project::Bool=false) where {T<:AbstractFloat}
    Vs = T(0.5) .* (V .+ V')
    F_c = eigen(Symmetric(Vs))
    lam_max = maximum(F_c.values; init=zero(T))
    lam_max <= zero(T) && return (zero(T), 0)
    rcond_tol = eps(T)^(T(3) / T(4))
    lam_floor = rcond_tol * lam_max
    wald = zero(T)
    df_eff = 0
    @inbounds for j in eachindex(F_c.values)
        lam = F_c.values[j]
        if lam > lam_floor
            proj = dot(@view(F_c.vectors[:, j]), gamma)
            wald += (proj * proj) / lam
            df_eff += 1
        end
    end
    return (max(wald, zero(T)), df_eff)
end

function _ar_stat_with_df(y::Vector{T}, Xen::Matrix{T}, W::Matrix{T}, Zb::Matrix{T},
                          beta0::Vector{T}, cov_type::Symbol, m::Int;
                          clusters::Union{Nothing,AbstractVector}=nothing,
                          bandwidth::Int=0,
                          df_absorb::Int=0,
                          h_absorb::Union{Nothing,Vector{T}}=nothing,
                          time_ids::Union{Nothing,AbstractVector}=nothing,
                          entity_nested::Bool=false) where {T<:AbstractFloat}
    n, q = size(Zb)
    ytil = y .- Xen * beta0
    ytil_perp = isempty(W) ? ytil : _partial_out(ytil, W)
    gamma = Zb' * ytil_perp                     # Zb'Zb = I ⇒ these are the OLS coefficients
    resid = ytil_perp .- Zb * gamma
    df2 = n - m - df_absorb

    if cov_type === :ols
        df2 > 0 || throw(ArgumentError("n − m − df_absorb must be positive for the homoskedastic AR test"))
        if dot(gamma, gamma) <= eps(T)^2 && dot(resid, resid) <= eps(T)^2
            return zero(T), q, df2, :F
        end
        s2 = dot(resid, resid) / T(df2)
        stat = dot(gamma, gamma) / (T(q) * s2)
        return stat, q, df2, :F
    end

    if cov_type === :cluster || cov_type === :twoway
        clusters === nothing && throw(ArgumentError(
            "cov_type=:$cov_type requires the clusters keyword"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end
    if cov_type === :twoway || cov_type === :driscoll_kraay
        time_ids === nothing && throw(ArgumentError(
            "cov_type=:$cov_type requires time_ids (available on PanelIVModel)"))
        length(time_ids) == n || throw(ArgumentError("time_ids must have length $n"))
    end

    if dot(gamma, gamma) <= eps(T)^2 && dot(resid, resid) <= eps(T)^2
        return zero(T), q, df2, :chisq
    end

    if cov_type === :hac
        # Heteroskedasticity- and autocorrelation-robust meat, for serially correlated
        # residuals (LP-IV at horizon h has MA(h) overlap). newey_west returns the full
        # sandwich; with an orthonormal Zb the bread is the identity, so the sandwich IS
        # the meat and no rescaling is needed.
        Vs = Matrix{T}(newey_west(Zb, resid; bandwidth=bandwidth))
        wald_hac, df_eff = _ar_psd_wald(gamma, Vs; psd_project=true)
        df_use = df_eff > 0 ? df_eff : q
        return (df_eff > 0 ? wald_hac / T(df_eff) : zero(T)), df_use, df2, :chisq
    end

    V = zeros(T, q, q)
    psd_proj = false
    if cov_type === :cluster
        V_raw, G = _ar_cluster_meat(Zb, resid, clusters)
        V .= V_raw .* (T(G) / T(G - 1) * T(n - 1) / T(max(df2, 1)))
    elseif cov_type === :twoway
        Ve, Ge = _ar_cluster_meat(Zb, resid, clusters)
        Vt, Gt = _ar_cluster_meat(Zb, resid, time_ids)
        pairs = [(clusters[i], time_ids[i]) for i in 1:n]
        Vet, Get = _ar_cluster_meat(Zb, resid, pairs)
        df_e = max(n - m - (entity_nested ? 0 : df_absorb), 1)
        df_nonnested = max(df2, 1)
        V .= (T(Ge) / T(Ge - 1) * T(n - 1) / T(df_e)) .* Ve .+
             (T(Gt) / T(Gt - 1) * T(n - 1) / T(df_nonnested)) .* Vt .-
             (T(Get) / T(Get - 1) * T(n - 1) / T(df_nonnested)) .* Vet
        psd_proj = true
    elseif cov_type === :driscoll_kraay
        utimes = sort(unique(time_ids))
        Tu = length(utimes)
        tpos = Dict(tval => ti for (ti, tval) in enumerate(utimes))
        St = zeros(T, Tu, q)
        @inbounds for i in 1:n
            ti = tpos[time_ids[i]]
            ri = resid[i]
            for a in 1:q
                St[ti, a] += Zb[i, a] * ri
            end
        end
        L_dk = bandwidth > 0 ? bandwidth : max(1, floor(Int, 4 * (Tu / 100.0)^(2 / 9)))
        V .= St' * St
        for l in 1:min(L_dk, Tu - 1)
            wl = one(T) - T(l) / T(L_dk + 1)
            Gl = St[(l + 1):end, :]' * St[1:(end - l), :]
            V .+= wl .* (Gl .+ Gl')
        end
        psd_proj = true
    elseif cov_type === :hc0 || cov_type === :hc1 || cov_type === :hc2 || cov_type === :hc3
        h = (cov_type === :hc2 || cov_type === :hc3) ? _ar_hat_diag(W, Zb, h_absorb) : nothing
        lev_tol = T(100) * eps(T)
        @inbounds for i in 1:n
            ri2 = resid[i]^2
            w2 = if cov_type === :hc2 || cov_type === :hc3
                omh = one(T) - h[i]
                if omh <= lev_tol
                    zero(T)
                elseif cov_type === :hc2
                    ri2 / omh
                else
                    ri2 / (omh * omh)
                end
            else
                ri2
            end
            w2 == zero(T) && continue
            for a in 1:q, b in 1:q
                V[a, b] += Zb[i, a] * Zb[i, b] * w2
            end
        end
        cov_type === :hc1 && df2 > 0 && (V .*= T(n) / T(df2))
    else
        throw(ArgumentError(
            "cov_type must be one of $_AR_VALID_COVS or :hac; got :$cov_type"))
    end
    wald, df_eff = _ar_psd_wald(gamma, V; psd_project=psd_proj)
    df_eff == 0 && return (dot(gamma, gamma) <= eps(T)^2 ? zero(T) : T(NaN)), 0, df2, :chisq
    return wald / T(df_eff), df_eff, df2, :chisq
end

"""
    _ar_stat(y, Xen, W, Zb, beta0, cov_type, m; clusters=nothing, bandwidth=0,
             df_absorb=0, h_absorb=nothing, time_ids=nothing) -> (stat, df2, dist)

The AR statistic at `beta0`.

Form `ỹ = y − X_en β₀`; under `H₀` this is `Wγ + u`, so the excluded instruments have zero
coefficients in the auxiliary regression of `ỹ` on `[W, Z_excl]`. The statistic is the Wald
test of that restriction, divided by `q`:

- `:ols` — the classical homoskedastic AR, `(γ'γ/q) / (r'r/(n−m−df_absorb))`, referred to `F(q, df2)`
- `:hc0`–`:hc3` — heteroskedasticity-robust meat with exact leverage adjustments for `:hc2`/`:hc3`, referred to `χ²_q/q`
- `:cluster` — cluster meat `Σ_g (Zb_g'r_g)(Zb_g'r_g)'`, referred to `χ²_q/q`
- `:twoway` — Cameron-Gelbach-Miller two-way cluster meat (`V_ent + V_time - V_pair`), `χ²_q/q`
- `:driscoll_kraay` — time-aggregated Bartlett HAC meat, `χ²_q/q`
- `:hac` — Newey-West meat at `bandwidth`, for serially correlated residuals, `χ²_q/q`

Its size is correct at any instrument strength because `γ = 0` under `H₀` whatever the
first stage looks like.
"""
function _ar_stat(y::Vector{T}, Xen::Matrix{T}, W::Matrix{T}, Zb::Matrix{T},
                  beta0::Vector{T}, cov_type::Symbol, m::Int;
                  kwargs...) where {T<:AbstractFloat}
    stat, _, df2, dist = _ar_stat_with_df(y, Xen, W, Zb, beta0, cov_type, m; kwargs...)
    return stat, df2, dist
end

_ar_pvalue(stat::T, q::Int, df2::Int, dist::Symbol) where {T} =
    q <= 0 ? (isnan(stat) ? T(NaN) : one(T)) :
    (dist === :F ? T(ccdf(FDist(q, df2), stat)) : T(ccdf(Chisq(q), stat * q)))

_ar_critical(level::Real, q::Int, df2::Int, dist::Symbol, ::Type{T}) where {T} =
    dist === :F ? T(quantile(FDist(q, df2), level)) : T(quantile(Chisq(q), level) / q)

# =============================================================================
# Model unpacking
# =============================================================================

"""Pull transformed `(y, X, Z, endog_t, orig_endog, cov_type, varnames, default_clusters, time_ids, df_absorb, h_absorb)` out of an IV-fitted model."""
function _ar_unpack(m::RegModel{T}) where {T<:AbstractFloat}
    m.Z === nothing && throw(ArgumentError(
        "the model was not estimated by IV — test_anderson_rubin requires a model from " *
        "estimate_iv"))
    m.endogenous === nothing && throw(ArgumentError("the model carries no endogenous indices"))
    endog = Vector{Int}(m.endogenous)
    return (Vector{T}(m.y), Matrix{T}(m.X), Matrix{T}(m.Z),
            endog, endog, m.cov_type, m.varnames,
            nothing, nothing, 0, nothing)
end

function _ar_unpack(m::PanelIVModel{T}) where {T<:AbstractFloat}
    orig_endog = [findfirst(==(nm), m.varnames) for nm in m.endog_names]
    any(isnothing, orig_endog) && throw(ArgumentError(
        "could not locate endogenous regressors $(m.endog_names) among $(m.varnames)"))
    orig_endog_v = Vector{Int}(orig_endog)
    groups = m.data.group_id
    times = m.data.time_id
    g_buckets = _cluster_buckets(groups)

    if m.method === :fe_iv
        # Within-demean raw (y, X, Z) by entity so fixed effects are eliminated
        y_raw = Vector{T}(m.y)
        X_raw = Matrix{T}(m.X)
        Z_raw = Matrix{T}(m.Z)
        n = length(y_raw)
        k_x = size(X_raw, 2)
        k_z = size(Z_raw, 2)
        y_t = similar(y_raw)
        X_t = similar(X_raw)
        Z_t = similar(Z_raw)
        h_abs = zeros(T, n)
        for idx in g_buckets
            invTg = one(T) / T(length(idx))
            ym = mean(@view y_raw[idx])
            xm = vec(mean(@view(X_raw[idx, :]); dims=1))
            zm = vec(mean(@view(Z_raw[idx, :]); dims=1))
            @inbounds for i in idx
                h_abs[i] = invTg
                y_t[i] = y_raw[i] - ym
                for c in 1:k_x
                    X_t[i, c] = X_raw[i, c] - xm[c]
                end
                for c in 1:k_z
                    Z_t[i, c] = Z_raw[i, c] - zm[c]
                end
            end
        end
        return (y_t, X_t, Z_t, orig_endog_v, orig_endog_v, m.cov_type, m.varnames,
                groups, times, length(g_buckets), h_abs)
    elseif m.method === :fd_iv
        # m.y, m.X, m.Z are already first-differenced without intercept; prepend constant
        n_fd = length(m.y)
        y_t = Vector{T}(m.y)
        X_t = hcat(ones(T, n_fd), Matrix{T}(m.X))
        Z_t = hcat(ones(T, n_fd), Matrix{T}(m.Z))
        all_times = sort(unique(times))
        time_pos = Dict(t => i for (i, t) in enumerate(all_times))
        dgroups = Int[]
        dtimes = Int[]
        for idx in g_buckets
            g = groups[idx[1]]
            perm = sortperm(@view times[idx])
            t_sorted = times[idx[perm]]
            for j in 2:length(idx)
                if time_pos[t_sorted[j]] == time_pos[t_sorted[j - 1]] + 1
                    push!(dgroups, g)
                    push!(dtimes, t_sorted[j])
                end
            end
        end
        if length(dgroups) != n_fd
            empty!(dgroups)
            empty!(dtimes)
            for idx in g_buckets
                g = groups[idx[1]]
                perm = sortperm(@view times[idx])
                t_sorted = times[idx[perm]]
                for j in 2:length(idx)
                    if t_sorted[j] == t_sorted[j - 1] + 1
                        push!(dgroups, g)
                        push!(dtimes, t_sorted[j])
                    end
                end
            end
        end
        def_cl = length(dgroups) == n_fd ? dgroups : nothing
        def_tm = length(dtimes) == n_fd ? dtimes : nothing
        return (y_t, X_t, Z_t, orig_endog_v .+ 1, orig_endog_v, m.cov_type, m.varnames,
                def_cl, def_tm, 0, nothing)
    elseif m.method === :re_iv || m.method === :hausman_taylor
        # Quasi-demean raw (y, X, Z) with entity-specific GLS θ_i = 1 - sqrt(σ_e² / (T_i σ_u² + σ_e²))
        y_raw = Vector{T}(m.y)
        X_raw = Matrix{T}(m.X)
        Z_raw = Matrix{T}(m.Z)
        n = length(y_raw)
        k_x = size(X_raw, 2)
        k_z = size(Z_raw, 2)
        su2 = m.sigma_u^2
        se2 = m.sigma_e^2
        y_qd = similar(y_raw)
        X_qd = similar(X_raw)
        Z_qd = similar(Z_raw)
        Z_bar = m.method === :re_iv ? zeros(T, n, k_z) : Matrix{T}(undef, 0, 0)
        c_qd = Vector{T}(undef, n)
        for idx in g_buckets
            Tg = length(idx)
            denom = T(Tg) * su2 + se2
            th = denom > zero(T) ? one(T) - sqrt(se2 / denom) : zero(T)
            ym = mean(@view y_raw[idx])
            xm = vec(mean(@view(X_raw[idx, :]); dims=1))
            zm = vec(mean(@view(Z_raw[idx, :]); dims=1))
            @inbounds for i in idx
                c_qd[i] = one(T) - th
                y_qd[i] = y_raw[i] - th * ym
                for c in 1:k_x
                    X_qd[i, c] = X_raw[i, c] - th * xm[c]
                end
                for c in 1:k_z
                    Z_qd[i, c] = Z_raw[i, c] - th * zm[c]
                end
                if m.method === :re_iv
                    for c in 1:k_z
                        Z_bar[i, c] = zm[c]
                    end
                end
            end
        end
        X_t = hcat(c_qd, X_qd)
        Z_t = m.method === :re_iv ? hcat(c_qd, Z_qd, Z_bar) : hcat(c_qd, Z_qd)
        return (y_qd, X_t, Z_t, orig_endog_v .+ 1, orig_endog_v, m.cov_type, m.varnames,
                groups, times, 0, nothing)
    else
        return (Vector{T}(m.y), Matrix{T}(m.X), Matrix{T}(m.Z),
                orig_endog_v, orig_endog_v, m.cov_type, m.varnames,
                groups, times, 0, nothing)
    end
end

"""Effective rank of `[W, Z]` (= rank(W) + q) so redundant instrument columns do not distort df2."""
function _ar_inst_rank(W::Matrix{T}, q::Int) where {T<:AbstractFloat}
    isempty(W) && return q
    Sw = svdvals(W)
    tol_w = maximum(Sw; init=zero(T)) * size(W, 1) * eps(T)
    return count(>(tol_w), Sw) + q
end

# =============================================================================
# Public API
# =============================================================================

"""
    test_anderson_rubin(model, beta0; cov_type=nothing, clusters=nothing)
        -> AndersonRubinTest

Anderson-Rubin (1949) test of `H₀: β_endog = beta0` on an IV-fitted model, valid under
arbitrarily weak instruments.

Subtracting the hypothesized effect gives `ỹ = y − X_endog β₀`, which under `H₀` depends on
the excluded instruments only through the error. The AR statistic is the Wald test that
the excluded instruments' coefficients are jointly zero in the auxiliary regression of `ỹ`
on the full instrument set. Because that restriction holds under `H₀` whatever the first
stage looks like, the test's size is correct at any instrument strength — unlike the 2SLS
Wald test.

# Arguments
- `model` — a [`RegModel`](@ref) from `estimate_iv`, or a [`PanelIVModel`](@ref)
- `beta0` — hypothesized value(s): a scalar for one endogenous regressor, else a vector

# Keyword Arguments
- `cov_type::Union{Nothing,Symbol}=nothing` — `:ols` (classical `F`), `:hc0`–`:hc3`, or `:cluster`; defaults to
  the covariance the model was fitted with, so the test matches the reported standard errors
- `clusters::Union{Nothing,AbstractVector}=nothing` — required when `cov_type=:cluster`

# Returns
[`AndersonRubinTest`](@ref).

# References
- Anderson, T. W. & Rubin, H. (1949). *Annals of Mathematical Statistics*, 20(1), 46-63.
"""
function test_anderson_rubin(model, beta0;
                             cov_type::Union{Nothing,Symbol}=nothing,
                             clusters::Union{Nothing,AbstractVector}=nothing)
    y, X, Z, endog_t, orig_endog, model_cov, varnames, def_cl, time_ids, df_absorb, h_absorb =
        _ar_unpack(model)
    T = eltype(y)
    ct = cov_type === nothing ? model_cov : cov_type
    ct in _AR_VALID_COVS || throw(ArgumentError(
        "cov_type must be one of $_AR_VALID_COVS; got :$ct"))

    eff_clusters = clusters === nothing ? def_cl : clusters

    b0 = beta0 isa Number ? T[T(beta0)] : Vector{T}(beta0)
    length(b0) == length(endog_t) || throw(ArgumentError(
        "beta0 has length $(length(b0)) but the model has $(length(endog_t)) endogenous " *
        "regressors"))

    Zb, W, q = _ar_excluded_basis(X, Z, endog_t)
    m_inst = _ar_inst_rank(W, q)
    entity_nested = df_absorb > 0 && def_cl !== nothing && eff_clusters !== nothing &&
                    length(eff_clusters) == length(def_cl) &&
                    _ar_fe_nested_in_clusters(def_cl, eff_clusters)
    stat, df_eff, df2, dist = _ar_stat_with_df(y, X[:, endog_t], W, Zb, b0, ct, m_inst;
                                               clusters=eff_clusters, df_absorb=df_absorb,
                                               h_absorb=h_absorb, time_ids=time_ids,
                                               entity_nested=entity_nested)
    p = _ar_pvalue(stat, df_eff, df2, dist)
    return AndersonRubinTest{T}(b0, stat, p, df_eff, df2, dist, ct, varnames[orig_endog])
end

"""
    anderson_rubin_ci(model; conf_level=DEFAULT_CI_MICRO, n_grid=1001, span=20,
                      grid=nothing, cov_type=nothing, clusters=nothing) -> AndersonRubinCI

Anderson-Rubin confidence set for the coefficient on a **single** endogenous regressor,
obtained by inverting [`test_anderson_rubin`](@ref): the set of `β₀` the AR test does not
reject at `conf_level`.

The set is **not forced to be an interval**. With weak instruments it is routinely
unbounded on one or both sides, and with over-identification it can be a union of disjoint
components or empty. The result reports whichever shape actually obtains, plus the 2SLS
Wald interval for comparison — the contrast between the two is the diagnostic.

The default search range spans `β̂ ± span·se` around the 2SLS estimate. Components touching
the edge of that range are reported as unbounded; widen `span` or pass an explicit `grid`
to search further. Component boundaries strictly inside the range are refined by bisection.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MICRO` — nominal coverage (default `0.90`)
- `n_grid::Int=1001` — grid points over the search range
- `span::Real=20` — half-width of the default range, in 2SLS standard errors
- `grid::Union{Nothing,AbstractVector}=nothing` — explicit grid, overriding `span`/`n_grid`
- `cov_type::Union{Nothing,Symbol}=nothing`, `clusters::Union{Nothing,AbstractVector}=nothing` — as in [`test_anderson_rubin`](@ref)

# Returns
[`AndersonRubinCI`](@ref).
"""
function anderson_rubin_ci(model;
                           conf_level::Real=DEFAULT_CI_MICRO,
                           n_grid::Int=1001,
                           span::Real=20,
                           grid::Union{Nothing,AbstractVector}=nothing,
                           cov_type::Union{Nothing,Symbol}=nothing,
                           clusters::Union{Nothing,AbstractVector}=nothing)
    y, X, Z, endog_t, orig_endog, model_cov, varnames, def_cl, time_ids, df_absorb, h_absorb =
        _ar_unpack(model)
    T = eltype(y)
    length(endog_t) == 1 || throw(ArgumentError(
        "anderson_rubin_ci inverts over a single endogenous coefficient; this model has " *
        "$(length(endog_t)). Use test_anderson_rubin at specific vectors instead."))
    lv = _validate_conf_level(conf_level)
    n_grid >= 5 || throw(ArgumentError("n_grid must be at least 5"))

    ct = cov_type === nothing ? model_cov : cov_type
    ct in _AR_VALID_COVS || throw(ArgumentError(
        "cov_type must be one of $_AR_VALID_COVS; got :$ct"))
    eff_clusters = clusters === nothing ? def_cl : clusters

    j = orig_endog[1]
    Zb, W, q = _ar_excluded_basis(X, Z, endog_t)
    Xen = X[:, endog_t]
    m_inst = _ar_inst_rank(W, q)

    entity_nested = df_absorb > 0 && def_cl !== nothing && eff_clusters !== nothing &&
                    length(eff_clusters) == length(def_cl) &&
                    _ar_fe_nested_in_clusters(def_cl, eff_clusters)
    alpha = one(T) - T(lv)
    function ar_accept(b0)
        stat_b, df_eff_b, df2_b, dist_b = _ar_stat_with_df(
            y, Xen, W, Zb, T[b0], ct, m_inst;
            clusters=eff_clusters, df_absorb=df_absorb,
            h_absorb=h_absorb, time_ids=time_ids,
            entity_nested=entity_nested)
        df_eff_b == 0 && return isfinite(stat_b) && stat_b == zero(T)
        p_b = _ar_pvalue(stat_b, df_eff_b, df2_b, dist_b)
        return isfinite(p_b) && p_b >= alpha
    end
    _, df2, dist = _ar_stat(y, Xen, W, Zb, T[zero(T)], ct, m_inst;
                            clusters=eff_clusters, df_absorb=df_absorb,
                            h_absorb=h_absorb, time_ids=time_ids,
                            entity_nested=entity_nested)
    crit = _ar_critical(lv, q, df2, dist, T)

    beta_hat = T(coef(model)[j])
    se_hat = T(stderror(model)[j])
    z = T(quantile(Normal(), (1 + lv) / 2))
    wald_lo, wald_hi = beta_hat - z * se_hat, beta_hat + z * se_hat

    gvec = if grid === nothing
        half = isfinite(se_hat) && se_hat > 0 ? T(span) * se_hat : T(span)
        collect(range(beta_hat - half, beta_hat + half; length=n_grid))
    else
        sort(Vector{T}(grid))
    end
    glo, ghi = first(gvec), last(gvec)

    inside = [ar_accept(b) for b in gvec]

    if !any(inside)
        return AndersonRubinCI{T}(Tuple{T,T}[], true, false, true, T(lv), crit,
                                  glo, ghi, wald_lo, wald_hi, beta_hat, q, dist,
                                  varnames[j])
    end
    if all(inside)
        return AndersonRubinCI{T}([(T(-Inf), T(Inf))], false, true, false, T(lv), crit,
                                  glo, ghi, wald_lo, wald_hi, beta_hat, q, dist,
                                  varnames[j])
    end

    # Refine a boundary between an accepted and a rejected grid point
    function refine(a, b)
        for _ in 1:40
            mid = (a + b) / 2
            if ar_accept(mid)
                a = mid
            else
                b = mid
            end
        end
        return a          # last accepted point
    end

    intervals = Tuple{T,T}[]
    i = 1
    N = length(gvec)
    while i <= N
        if inside[i]
            first_in = i
            while i < N && inside[i+1]
                i += 1
            end
            last_in = i
            lo = first_in == 1 ? T(-Inf) : refine(gvec[first_in], gvec[first_in-1])
            hi = last_in == N ? T(Inf) : refine(gvec[last_in], gvec[last_in+1])
            push!(intervals, (lo, hi))
        end
        i += 1
    end
    bounded = all(t -> isfinite(t[1]) && isfinite(t[2]), intervals)

    return AndersonRubinCI{T}(intervals, false, false, bounded, T(lv), crit,
                              glo, ghi, wald_lo, wald_hi, beta_hat, q, dist, varnames[j])
end
