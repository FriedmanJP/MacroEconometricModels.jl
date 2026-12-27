# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Longitudinal panel operators: cross-sectional slicing (`cross_section_at`),
cross-container aggregation (`collapse_panel`), fixed-effect and forward
orthogonal deviation transformations (`transform_within`, `transform_between`,
`transform_fod`), Mundlak entity means (`add_mundlak_means`), and staggered
adoption event-time builders (`add_event_time`, `make_event_indicators`).
"""

# =============================================================================
# Internal Panel Operator Helpers
# =============================================================================

const _COLLAPSE_STATS = (:mean, :median, :std, :var, :iqr, :p10, :p90, :min, :max, :sum, :count)

function _resolve_panel_vars(pd::PanelData, vars)::Vector{Int}
    vars === nothing && return collect(1:pd.n_vars)
    vars isa Bool && throw(ArgumentError("invalid variable selector: $vars of type Bool"))
    if vars isa Union{Int,Symbol,AbstractString}
        return Int[_resolve_col_index(pd, vars)]
    end
    return collect(Int, _resolve_col_indices(pd, vars))
end

function _panel_group_sorted_rows(pd::PanelData)::Vector{Vector{Int}}
    buckets = [Int[] for _ in 1:pd.n_groups]
    @inbounds for i in 1:pd.T_obs
        push!(buckets[pd.group_id[i]], i)
    end
    for g in 1:pd.n_groups
        length(buckets[g]) > 1 && sort!(buckets[g]; by = i -> pd.time_id[i])
    end
    return buckets
end

function _panel_unique_time_labels(pd::PanelData, tids::Vector{Int})
    if pd.time_labels !== nothing
        lbl_map = Dict{Int,eltype(pd.time_labels)}()
        @inbounds for i in 1:pd.T_obs
            t = pd.time_id[i]
            haskey(lbl_map, t) || (lbl_map[t] = pd.time_labels[i])
        end
        return eltype(pd.time_labels)[lbl_map[t] for t in tids]
    elseif !isempty(tids) && (pd.frequency == Yearly || all(y -> 1000 <= y <= 3000, tids))
        return String[string(y) for y in tids]
    else
        return nothing
    end
end

function _panel_resolve_period(pd::PanelData, period)::Int
    period isa Bool && throw(ArgumentError("Boolean value is not a valid panel period"))
    if period isa Integer
        tval = Int(period)
        any(==(tval), pd.time_id) ||
            throw(ArgumentError("Period $tval not found in panel time_id"))
        return tval
    elseif period isa Union{Dates.Date,Dates.DateTime}
        if pd.time_labels !== nothing
            et = eltype(pd.time_labels)
            if et <: Union{Dates.Date,Dates.DateTime}
                target = Dates.Date(period)
                @inbounds for i in 1:pd.T_obs
                    Dates.Date(pd.time_labels[i]) == target && return pd.time_id[i]
                end
            end
            pstr = _format_date(period, pd.frequency)
            @inbounds for i in 1:pd.T_obs
                _panel_label_key(pd.time_labels[i], pd.frequency) == pstr && return pd.time_id[i]
            end
        end
        throw(ArgumentError("Period $period not found in panel time_labels"))
    elseif period isa AbstractString
        pstr = String(period)
        if pd.time_labels !== nothing
            @inbounds for i in 1:pd.T_obs
                _panel_label_key(pd.time_labels[i], pd.frequency) == pstr && return pd.time_id[i]
            end
        end
        parsed = tryparse(Int, pstr)
        if parsed !== nothing && any(==(parsed), pd.time_id)
            return parsed
        end
        throw(ArgumentError("Period '$pstr' not found in panel time_labels or time_id"))
    else
        throw(ArgumentError("Unsupported period type: $(typeof(period))"))
    end
end

function _resolve_panel_weights(pd::PanelData{T}, weights)::Union{Nothing,Vector{T}} where {T<:AbstractFloat}
    weights === nothing && return nothing
    wv = if weights isa Union{Int,Symbol,AbstractString}
        col = _resolve_col_index(pd, weights)
        Vector{T}(@view pd.data[:, col])
    elseif weights isa AbstractVector{<:Real} && !(weights isa AbstractVector{Bool})
        length(weights) == pd.T_obs ||
            throw(ArgumentError("weights length ($(length(weights))) must match T_obs ($(pd.T_obs))"))
        T[T(x) for x in weights]
    else
        throw(ArgumentError("weights must be nothing, a column selector, or a numeric vector"))
    end
    all(x -> isfinite(x) && x >= zero(T), wv) ||
        throw(DataValidationError("Panel weights must be finite and non-negative"))
    sum(wv) > zero(T) ||
        throw(DataValidationError("Panel weights must have strictly positive sum"))
    return wv
end

function _panel_weighted_quantile(vals::Vector{T}, ws::Vector{T}, q::Real) where {T<:AbstractFloat}
    perm = sortperm(vals)
    v_s = vals[perm]
    w_s = ws[perm]
    w_tot = sum(w_s)
    cum_p = (cumsum(w_s) .- T(0.5) .* w_s) ./ w_tot
    qf = T(q)
    qf <= cum_p[1] && return v_s[1]
    qf >= cum_p[end] && return v_s[end]
    hi = searchsortedfirst(cum_p, qf)
    lo = hi - 1
    denom = cum_p[hi] - cum_p[lo]
    denom <= zero(T) && return v_s[hi]
    frac = (qf - cum_p[lo]) / denom
    return v_s[lo] + frac * (v_s[hi] - v_s[lo])
end

function _panel_agg_stat(data::Matrix{T}, rows::Vector{Int}, col::Int,
                         ws::Union{Nothing,Vector{T}}, stat::Symbol)::T where {T<:AbstractFloat}
    if ws === nothing
        v = T[]
        @inbounds for r in rows
            x = data[r, col]
            isfinite(x) && push!(v, x)
        end
        stat == :count && return T(length(v))
        isempty(v) && return T(NaN)
        if stat == :mean
            return T(mean(v))
        elseif stat == :sum
            return T(sum(v))
        elseif stat == :min
            return T(minimum(v))
        elseif stat == :max
            return T(maximum(v))
        elseif stat == :var
            return length(v) >= 2 ? T(var(v)) : T(NaN)
        elseif stat == :std
            return length(v) >= 2 ? T(std(v)) : T(NaN)
        elseif stat == :median
            return T(quantile(v, 0.5))
        elseif stat == :p10
            return T(quantile(v, 0.1))
        elseif stat == :p90
            return T(quantile(v, 0.9))
        elseif stat == :iqr
            return T(quantile(v, 0.75) - quantile(v, 0.25))
        end
    else
        v = T[]
        w = T[]
        @inbounds for r in rows
            x = data[r, col]
            wr = ws[r]
            if isfinite(x) && wr > zero(T)
                push!(v, x)
                push!(w, wr)
            end
        end
        stat == :count && return T(length(v))
        isempty(v) && return T(NaN)
        wsum = sum(w)
        if stat == :mean
            return T(dot(w, v) / wsum)
        elseif stat == :sum
            return T(dot(w, v))
        elseif stat == :min
            return T(minimum(v))
        elseif stat == :max
            return T(maximum(v))
        elseif stat == :var || stat == :std
            length(v) >= 2 || return T(NaN)
            mu = dot(w, v) / wsum
            denom = wsum - sum(abs2, w) / wsum
            denom > zero(T) || return T(NaN)
            vv = zero(T)
            @inbounds for k in eachindex(v)
                d = v[k] - mu
                vv += w[k] * d * d
            end
            vr = max(vv / denom, zero(T))
            return stat == :var ? vr : sqrt(vr)
        elseif stat == :median
            return _panel_weighted_quantile(v, w, 0.5)
        elseif stat == :p10
            return _panel_weighted_quantile(v, w, 0.1)
        elseif stat == :p90
            return _panel_weighted_quantile(v, w, 0.9)
        elseif stat == :iqr
            return _panel_weighted_quantile(v, w, 0.75) - _panel_weighted_quantile(v, w, 0.25)
        end
    end
    throw(ArgumentError("Unsupported collapse statistic :$stat"))
end

function _weighted_hdfe_sweep!(V::Matrix{T}, idxsets::Vector{Vector{Vector{Int}}},
                               w::Vector{T}, buf::Vector{T}) where {T<:AbstractFloat}
    ncol = size(V, 2)
    @inbounds for sets in idxsets
        for idx in sets
            wsum = zero(T)
            for i in idx
                wsum += w[i]
            end
            wsum > zero(T) || continue
            for j in 1:ncol
                s = zero(T)
                for i in idx
                    s += w[i] * V[i, j]
                end
                buf[j] = s / wsum
            end
            for j in 1:ncol
                b = buf[j]
                for i in idx
                    V[i, j] -= b
                end
            end
        end
    end
    return V
end

function _weighted_twoway_within(M::Matrix{T}, g_ids::Vector{Int}, t_ids::Vector{Int},
                                 w::Vector{T}; tol::Real=1e-12, max_iter::Int=2000) where {T<:AbstractFloat}
    n, k = size(M)
    c1, G1 = _hdfe_codes(g_ids)
    c2, G2 = _hdfe_codes(t_ids)
    idxsets = [_hdfe_index_sets(c1, G1), _hdfe_index_sets(c2, G2)]

    V = copy(M)
    scales = ones(T, k)
    for j in 1:k
        nj_sq = zero(T)
        @inbounds for i in 1:n
            nj_sq += w[i] * V[i, j] * V[i, j]
        end
        nj = sqrt(nj_sq)
        if nj > zero(T) && isfinite(nj)
            scales[j] = nj
            @views V[:, j] ./= nj
        end
    end

    ref_sq = zero(T)
    @inbounds for j in 1:k, i in 1:n
        ref_sq += w[i] * V[i, j] * V[i, j]
    end
    ref = max(sqrt(ref_sq), sqrt(eps(T)))
    buf = Vector{T}(undef, k)
    Vprev = similar(V)
    Vy = similar(V)
    tolT = T(tol)
    converged = false
    iters = 0
    change = T(Inf)

    for iter in 1:max_iter
        iters = iter
        copyto!(Vprev, V)
        _weighted_hdfe_sweep!(V, idxsets, w, buf)

        delta_sq = zero(T)
        @inbounds for j in 1:k, i in 1:n
            d = V[i, j] - Vprev[i, j]
            delta_sq += w[i] * d * d
        end
        change = sqrt(delta_sq) / ref

        copyto!(Vy, V)
        _weighted_hdfe_sweep!(V, idxsets, w, buf)

        num = zero(T)
        den = zero(T)
        @inbounds for j in 1:k, i in 1:n
            d1 = V[i, j] - Vy[i, j]
            d2 = V[i, j] - T(2) * Vy[i, j] + Vprev[i, j]
            num += w[i] * d1 * d2
            den += w[i] * d2 * d2
        end
        if den > zero(T) && isfinite(num) && isfinite(den)
            c = num / den
            cur_sq = zero(T)
            cand_sq = zero(T)
            @inbounds for j in 1:k, i in 1:n
                vi = V[i, j]
                cand = vi - c * (vi - Vy[i, j])
                cur_sq += w[i] * vi * vi
                cand_sq += w[i] * cand * cand
            end
            if isfinite(cand_sq) && cand_sq <= cur_sq
                @inbounds for j in 1:k, i in 1:n
                    V[i, j] -= c * (V[i, j] - Vy[i, j])
                end
            end
        end

        if change <= tolT
            converged = true
            break
        end
    end
    converged || _warn_nonconvergence("transform_within", iters, max_iter; metric=change)

    for j in 1:k
        @views V[:, j] .*= scales[j]
    end
    return V
end

function _oneway_within!(M::Matrix{T}, ids::Vector{Int},
                        w::Union{Nothing,Vector{T}}) where {T<:AbstractFloat}
    n, k = size(M)
    codes, G = _hdfe_codes(ids)
    sets = _hdfe_index_sets(codes, G)
    @inbounds for idx in sets
        if w === nothing
            m = length(idx)
            m == 0 && continue
            for j in 1:k
                s = zero(T)
                for i in idx
                    s += M[i, j]
                end
                mu = s / m
                for i in idx
                    M[i, j] -= mu
                end
            end
        else
            wsum = zero(T)
            for i in idx
                wsum += w[i]
            end
            wsum > zero(T) || continue
            for j in 1:k
                s = zero(T)
                for i in idx
                    s += w[i] * M[i, j]
                end
                mu = s / wsum
                for i in idx
                    M[i, j] -= mu
                end
            end
        end
    end
    return M
end

function _validate_new_panel_names(existing::Vector{String}, new_names::Vector{String}, caller::AbstractString)
    ex_set = Set(existing)
    seen = Set{String}()
    for nm in new_names
        nm in ex_set && throw(ArgumentError("$caller: column '$nm' already exists in PanelData"))
        nm in seen && throw(ArgumentError("$caller: duplicate generated column name '$nm'"))
        push!(seen, nm)
    end
    return nothing
end

# =============================================================================
# 1. cross_section_at
# =============================================================================

"""
    cross_section_at(pd::PanelData{T}, period; vars=nothing) -> CrossSectionData{T}

Extract a single-period cross-section from a [`PanelData`](@ref) container as a
[`CrossSectionData`](@ref), transferring entity labels from `pd.group_names` to
`obs_labels` and entity indices to `obs_id`.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `period`: target integer `time_id` or calendar label (`AbstractString`, `Date`, `DateTime`).

# Keyword Arguments
- `vars=nothing`: optional column selector subset (default: all variables).

# Returns
- `CrossSectionData{T}`: cross-sectional slice sorted by entity ID.

# Examples
```julia
pd = load_example(:ddcg)
cs = cross_section_at(pd, 2000)
obs_labels(cs)
```
"""
function cross_section_at(pd::PanelData{T}, period; vars=nothing) where {T<:AbstractFloat}
    t_val = _panel_resolve_period(pd, period)
    col_idxs = _resolve_panel_vars(pd, vars)
    isempty(col_idxs) && throw(ArgumentError("cross_section_at: vars selection cannot be empty"))

    rows = findall(==(t_val), pd.time_id)
    isempty(rows) && throw(ArgumentError("cross_section_at: period $period has no observations"))
    sort!(rows; by = i -> pd.group_id[i])

    mat = pd.data[rows, col_idxs]
    gids = pd.group_id[rows]
    obs_lbls = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g) for g in gids]
    vns = pd.varnames[col_idxs]
    vd = Dict{String,String}(v => pd.vardesc[v] for v in vns if haskey(pd.vardesc, v))

    return CrossSectionData{T}(mat, vns, gids, length(rows), length(col_idxs),
                               pd.desc, vd, copy(pd.source_refs), obs_lbls, nothing)
end

# =============================================================================
# 2. collapse_panel
# =============================================================================

"""
    collapse_panel(pd::PanelData{T}; by=:group, stats=[:mean], vars=nothing,
                   weights=nothing)

Collapse a [`PanelData`](@ref) container into entity-level (`CrossSectionData`),
period-level (`TimeSeriesData`), or cohort-time (`PanelData`) summary statistics.

# Arguments
- `pd::PanelData{T}`: input panel data container.

# Keyword Arguments
- `by::Symbol=:group`: aggregation axis (`:group`, `:time`, or `:cohort`).
  `:cohort` requires `pd.cohort_id !== nothing`.
- `stats=[:mean]`: statistic symbol or vector of symbols drawn from
  `(:mean, :median, :std, :var, :iqr, :p10, :p90, :min, :max, :sum, :count)`.
- `vars=nothing`: optional column selector subset (default: all variables).
- `weights=nothing`: optional non-negative observation weights (column selector or vector).

# Returns
- `CrossSectionData{T}` when `by == :group` (with `obs_labels = pd.group_names`),
- `TimeSeriesData{T}` when `by == :time` (preserving `frequency` and `time_labels`),
- `PanelData{T}` when `by == :cohort` (cohort-by-time panel).

# Examples
```julia
pd = load_example(:ddcg)
cs_means = collapse_panel(pd; by=:group, stats=[:mean])
ts_macro = collapse_panel(pd; by=:time, stats=[:mean, :p10, :p90], vars=[:y])
```
"""
function collapse_panel(pd::PanelData{T}; by::Symbol=:group,
                        stats=[:mean],
                        vars=nothing,
                        weights=nothing) where {T<:AbstractFloat}
    by in (:group, :time, :cohort) ||
        throw(ArgumentError("by must be :group, :time, or :cohort, got :$by"))
    by == :cohort && pd.cohort_id === nothing &&
        throw(ArgumentError("collapse_panel: by=:cohort requires pd.cohort_id to be populated"))

    stat_list = if stats isa Symbol
        Symbol[stats]
    elseif stats isa AbstractVector
        Symbol[s isa Symbol ? s : Symbol(s) for s in stats]
    else
        throw(ArgumentError("stats must be a Symbol or vector of Symbols, got $(typeof(stats))"))
    end
    isempty(stat_list) && throw(ArgumentError("collapse_panel: stats cannot be empty"))
    for s in stat_list
        s in _COLLAPSE_STATS ||
            throw(ArgumentError("Unsupported collapse statistic :$s; expected one of $_COLLAPSE_STATS"))
    end

    col_idxs = _resolve_panel_vars(pd, vars)
    isempty(col_idxs) && throw(ArgumentError("collapse_panel: vars selection cannot be empty"))
    w_vec = _resolve_panel_weights(pd, weights)

    use_bare = (length(stat_list) == 1 && stat_list[1] == :mean)
    out_vns = String[]
    out_vd = Dict{String,String}()
    out_tcode = Int[]
    for c in col_idxs
        vname = pd.varnames[c]
        base_desc = get(pd.vardesc, vname, vname)
        for s in stat_list
            cname = use_bare ? vname : "$(vname)_$(s)"
            push!(out_vns, cname)
            out_vd[cname] = use_bare ? base_desc : "$(s) of $(base_desc)"
            push!(out_tcode, s == :mean ? pd.tcode[c] : 1)
        end
    end
    n_out_vars = length(out_vns)

    if by == :group
        buckets = [Int[] for _ in 1:pd.n_groups]
        @inbounds for i in 1:pd.T_obs
            push!(buckets[pd.group_id[i]], i)
        end
        g_list = Int[g for g in 1:pd.n_groups if !isempty(buckets[g])]
        n_g = length(g_list)
        mat = Matrix{T}(undef, n_g, n_out_vars)
        for (ri, g) in enumerate(g_list)
            rows = buckets[g]
            oj = 0
            for c in col_idxs, s in stat_list
                oj += 1
                mat[ri, oj] = _panel_agg_stat(pd.data, rows, c, w_vec, s)
            end
        end
        obs_lbls = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g) for g in g_list]
        return CrossSectionData{T}(mat, out_vns, g_list, n_g, n_out_vars,
                                   pd.desc, out_vd, copy(pd.source_refs), obs_lbls, nothing)
    elseif by == :time
        t_buckets = Dict{Int,Vector{Int}}()
        @inbounds for i in 1:pd.T_obs
            push!(get!(t_buckets, pd.time_id[i], Int[]), i)
        end
        t_list = sort!(collect(keys(t_buckets)))
        n_t = length(t_list)
        mat = Matrix{T}(undef, n_t, n_out_vars)
        for (ri, t) in enumerate(t_list)
            rows = t_buckets[t]
            oj = 0
            for c in col_idxs, s in stat_list
                oj += 1
                mat[ri, oj] = _panel_agg_stat(pd.data, rows, c, w_vec, s)
            end
        end
        dts = _panel_unique_time_labels(pd, t_list)
        return TimeSeriesData(mat; varnames=out_vns, frequency=pd.frequency,
                              tcode=out_tcode, time_index=t_list,
                              desc=pd.desc, vardesc=out_vd,
                              source_refs=copy(pd.source_refs), dates=dts)
    else
        ct_buckets = Dict{Tuple{Int,Int},Vector{Int}}()
        @inbounds for i in 1:pd.T_obs
            key = (pd.cohort_id[i], pd.time_id[i])
            push!(get!(ct_buckets, key, Int[]), i)
        end
        keys_sorted = sort!(collect(keys(ct_buckets)))
        c_vals = sort!(unique(Int[k[1] for k in keys_sorted]))
        cmap = Dict{Int,Int}(cv => idx for (idx, cv) in enumerate(c_vals))
        n_rows = length(keys_sorted)
        mat = Matrix{T}(undef, n_rows, n_out_vars)
        out_gid = Vector{Int}(undef, n_rows)
        out_tid = Vector{Int}(undef, n_rows)
        out_cid = Vector{Int}(undef, n_rows)
        for (ri, (cv, tv)) in enumerate(keys_sorted)
            out_gid[ri] = cmap[cv]
            out_tid[ri] = tv
            out_cid[ri] = cv
            rows = ct_buckets[(cv, tv)]
            oj = 0
            for c in col_idxs, s in stat_list
                oj += 1
                mat[ri, oj] = _panel_agg_stat(pd.data, rows, c, w_vec, s)
            end
        end
        gnames = String[cv == 0 ? "never_treated" : string(cv) for cv in c_vals]
        n_cohorts = length(c_vals)
        balanced = _panel_is_balanced(out_gid, out_tid, n_cohorts)
        out_tl = if pd.time_labels === nothing
            nothing
        else
            tl_map = Dict{Int,eltype(pd.time_labels)}()
            @inbounds for i in 1:pd.T_obs
                t = pd.time_id[i]
                haskey(tl_map, t) || (tl_map[t] = pd.time_labels[i])
            end
            eltype(pd.time_labels)[tl_map[t] for t in out_tid]
        end
        return PanelData{T}(mat, out_vns, pd.frequency, out_tcode,
                            out_gid, out_tid, out_cid, gnames,
                            n_cohorts, n_out_vars, n_rows, balanced,
                            pd.desc, out_vd, copy(pd.source_refs), out_tl)
    end
end

# =============================================================================
# 3. transform_within & transform_between
# =============================================================================

"""
    transform_within(pd::PanelData{T}; effect=:twoway, vars=nothing,
                     weights=nothing, tol=1e-12, max_iter=2000) -> PanelData{T}

Apply entity (`:group`), time (`:time`), or two-way (`:twoway`) fixed-effect
within demeaning to a [`PanelData`](@ref) container. For unbalanced two-way
panels, delegates to alternating projections ([`absorb_fe`](@ref) when
unweighted, or `W`-orthogonal Irons-Tuck alternating projections when weighted)
rather than naive balanced double-demeaning.

# Arguments
- `pd::PanelData{T}`: input panel data container.

# Keyword Arguments
- `effect::Symbol=:twoway`: fixed-effect dimension (`:group`, `:time`, or `:twoway`).
- `vars=nothing`: optional column subset to transform (default: all variables;
  unselected columns are retained unchanged).
- `weights=nothing`: optional non-negative observation weights (column selector or vector).
- `tol::Real=1e-12`: convergence tolerance for `:twoway` alternating projections.
- `max_iter::Int=2000`: maximum alternating-projection iterations for `:twoway`.

# Returns
- `PanelData{T}`: transformed panel container with `tcode` reset to `1` on transformed columns.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_w = transform_within(pd; effect=:twoway)
```
"""
function transform_within(pd::PanelData{T}; effect::Symbol=:twoway,
                          vars=nothing,
                          weights=nothing,
                          tol::Real=1e-12,
                          max_iter::Int=2000) where {T<:AbstractFloat}
    effect in (:group, :time, :twoway) ||
        throw(ArgumentError("effect must be :group, :time, or :twoway, got :$effect"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be finite and > 0, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))

    col_idxs = _resolve_panel_vars(pd, vars)
    isempty(col_idxs) && throw(ArgumentError("transform_within: vars selection cannot be empty"))
    w_vec = _resolve_panel_weights(pd, weights)

    new_data = copy(pd.data)
    new_tcode = copy(pd.tcode)
    for c in col_idxs
        new_tcode[c] = 1
    end

    if effect == :group
        if all(c -> all(isfinite, @view new_data[:, c]), col_idxs)
            sub = new_data[:, col_idxs]
            _oneway_within!(sub, pd.group_id, w_vec)
            new_data[:, col_idxs] = sub
        else
            for c in col_idxs
                ok = findall(isfinite, @view new_data[:, c])
                isempty(ok) && continue
                sub = reshape(new_data[ok, c], :, 1)
                w_ok = w_vec === nothing ? nothing : w_vec[ok]
                _oneway_within!(sub, pd.group_id[ok], w_ok)
                new_data[ok, c] = @view sub[:, 1]
            end
        end
    elseif effect == :time
        if all(c -> all(isfinite, @view new_data[:, c]), col_idxs)
            sub = new_data[:, col_idxs]
            _oneway_within!(sub, pd.time_id, w_vec)
            new_data[:, col_idxs] = sub
        else
            for c in col_idxs
                ok = findall(isfinite, @view new_data[:, c])
                isempty(ok) && continue
                sub = reshape(new_data[ok, c], :, 1)
                w_ok = w_vec === nothing ? nothing : w_vec[ok]
                _oneway_within!(sub, pd.time_id[ok], w_ok)
                new_data[ok, c] = @view sub[:, 1]
            end
        end
    else
        if all(c -> all(isfinite, @view new_data[:, c]), col_idxs)
            sub = new_data[:, col_idxs]
            if w_vec === nothing
                if length(unique(pd.group_id)) == pd.T_obs || length(unique(pd.time_id)) == pd.T_obs
                    sub .= zero(T)
                else
                    k = length(col_idxs)
                    X_rest = k >= 2 ? sub[:, 2:end] : Matrix{T}(undef, pd.T_obs, 0)
                    res = absorb_fe(@view(sub[:, 1]), X_rest, [pd.group_id, pd.time_id];
                                    tol=tol, max_iter=max_iter, accel=true, drop_singletons=false)
                    sub[:, 1] = res.y
                    if k >= 2
                        sub[:, 2:end] = res.X
                    end
                end
            else
                sub = _weighted_twoway_within(sub, pd.group_id, pd.time_id, w_vec;
                                              tol=tol, max_iter=max_iter)
            end
            new_data[:, col_idxs] = sub
        else
            for c in col_idxs
                ok = findall(isfinite, @view new_data[:, c])
                isempty(ok) && continue
                g_ok = pd.group_id[ok]
                t_ok = pd.time_id[ok]
                if length(unique(g_ok)) == length(ok) || length(unique(t_ok)) == length(ok)
                    new_data[ok, c] .= zero(T)
                elseif w_vec === nothing
                    res = absorb_fe(new_data[ok, c], Matrix{T}(undef, length(ok), 0), [g_ok, t_ok];
                                    tol=tol, max_iter=max_iter, accel=true, drop_singletons=false)
                    new_data[ok, c] = res.y
                else
                    sub = _weighted_twoway_within(reshape(new_data[ok, c], :, 1), g_ok, t_ok,
                                                  w_vec[ok]; tol=tol, max_iter=max_iter)
                    new_data[ok, c] = @view sub[:, 1]
                end
            end
        end
    end

    return PanelData{T}(new_data, copy(pd.varnames), pd.frequency, new_tcode,
                        copy(pd.group_id), copy(pd.time_id),
                        pd.cohort_id === nothing ? nothing : copy(pd.cohort_id),
                        copy(pd.group_names),
                        pd.n_groups, pd.n_vars, pd.T_obs, isbalanced(pd),
                        pd.desc, copy(pd.vardesc), copy(pd.source_refs),
                        pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

"""
    transform_between(pd::PanelData{T}; vars=nothing, weights=nothing) -> CrossSectionData{T}

Compute entity-level time means across a [`PanelData`](@ref) container and return a
[`CrossSectionData`](@ref) with `obs_labels = pd.group_names`. Equivalent to
`collapse_panel(pd; by=:group, stats=[:mean], vars=vars, weights=weights)`.

# Arguments
- `pd::PanelData{T}`: input panel data container.

# Keyword Arguments
- `vars=nothing`: optional column subset to average (default: all variables).
- `weights=nothing`: optional non-negative observation weights (column selector or vector).

# Returns
- `CrossSectionData{T}`: between-entity cross-sectional summary.

# Examples
```julia
pd = xtset(df, :id, :t)
cs_b = transform_between(pd)
```
"""
function transform_between(pd::PanelData{T}; vars=nothing, weights=nothing) where {T<:AbstractFloat}
    return collapse_panel(pd; by=:group, stats=[:mean], vars=vars, weights=weights)
end

# =============================================================================
# 4. transform_fod (Arellano & Bover 1995)
# =============================================================================

"""
    transform_fod(pd::PanelData{T}; vars=nothing) -> PanelData{T}

Compute Arellano & Bover (1995) orthonormal forward orthogonal deviations (FOD)
within each entity ordered chronologically by `time_id`:

```math
y_{i,k}^* = \\sqrt{\\frac{T_i - k}{T_i - k + 1}}
            \\left(y_{i,k} - \\frac{1}{T_i - k} \\sum_{s=k+1}^{T_i} y_{i,s}\\right),
\\qquad k = 1, \\dots, T_i - 1.
```

Drops the final observation of each entity (and any entity with fewer than 2
observations), preserving exact orthogonality ``F_i \\mathbf{1} = 0`` and
``F_i F_i' = I_{T_i - 1}``.

# Arguments
- `pd::PanelData{T}`: input panel data container.

# Keyword Arguments
- `vars=nothing`: optional column subset to transform (default: all variables;
  unselected columns are sliced to the same retained rows).

# Returns
- `PanelData{T}`: forward-orthogonal-deviations panel with `tcode` reset to `1`
  on transformed columns.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_fod = transform_fod(pd)
```
"""
function transform_fod(pd::PanelData{T}; vars=nothing) where {T<:AbstractFloat}
    col_idxs = _resolve_panel_vars(pd, vars)
    isempty(col_idxs) && throw(ArgumentError("transform_fod: vars selection cannot be empty"))
    col_set = Set(col_idxs)

    buckets = _panel_group_sorted_rows(pd)
    kept_groups = Int[g for g in 1:pd.n_groups if length(buckets[g]) >= 2]
    isempty(kept_groups) &&
        throw(DataValidationError("transform_fod: no entity has at least 2 observations"))

    total_rows = sum(length(buckets[g]) - 1 for g in kept_groups)
    new_data = Matrix{T}(undef, total_rows, pd.n_vars)
    new_gid = Vector{Int}(undef, total_rows)
    new_tid = Vector{Int}(undef, total_rows)
    new_cid = pd.cohort_id === nothing ? nothing : Vector{Int}(undef, total_rows)
    new_tl = pd.time_labels === nothing ? nothing : Vector{eltype(pd.time_labels)}(undef, total_rows)
    new_gnames = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g) for g in kept_groups]

    offset = 0
    for (gi, g) in enumerate(kept_groups)
        rows = buckets[g]
        Tg = length(rows)
        ng = Tg - 1

        # Copy metadata and unselected columns for k = 1:(Tg - 1)
        @inbounds for k in 1:ng
            dst = offset + k
            src = rows[k]
            new_gid[dst] = gi
            new_tid[dst] = pd.time_id[src]
            new_cid !== nothing && (new_cid[dst] = pd.cohort_id[src])
            new_tl !== nothing && (new_tl[dst] = pd.time_labels[src])
            for j in 1:pd.n_vars
                j in col_set || (new_data[dst, j] = pd.data[src, j])
            end
        end

        # Transform each selected column in O(Tg) when finite (finite-subset FOD when NaN present)
        for j in col_idxs
            all_fin = true
            @inbounds for k in 1:Tg
                if !isfinite(pd.data[rows[k], j])
                    all_fin = false
                    break
                end
            end
            if all_fin
                suf_sum = pd.data[rows[Tg], j]
                @inbounds for k in (Tg - 1):-1:1
                    m = Tg - k
                    yk = pd.data[rows[k], j]
                    scale = sqrt(T(m) / T(m + 1))
                    new_data[offset + k, j] = scale * (yk - suf_sum / T(m))
                    suf_sum += yk
                end
            else
                suf_sum = zero(T)
                suf_cnt = 0
                @inbounds for k in Tg:-1:1
                    yk = pd.data[rows[k], j]
                    if k < Tg
                        if isfinite(yk) && suf_cnt >= 1
                            scale = sqrt(T(suf_cnt) / T(suf_cnt + 1))
                            new_data[offset + k, j] = scale * (yk - suf_sum / T(suf_cnt))
                        else
                            new_data[offset + k, j] = T(NaN)
                        end
                    end
                    if isfinite(yk)
                        suf_sum += yk
                        suf_cnt += 1
                    end
                end
            end
        end
        offset += ng
    end

    new_tcode = copy(pd.tcode)
    for c in col_idxs
        new_tcode[c] = 1
    end
    balanced = _panel_is_balanced(new_gid, new_tid, length(kept_groups))
    return PanelData{T}(new_data, copy(pd.varnames), pd.frequency, new_tcode,
                        new_gid, new_tid, new_cid, new_gnames,
                        length(kept_groups), pd.n_vars, total_rows, balanced,
                        pd.desc, copy(pd.vardesc), copy(pd.source_refs), new_tl)
end

# =============================================================================
# 5. add_mundlak_means
# =============================================================================

"""
    add_mundlak_means(pd::PanelData{T}; vars=nothing, prefix="mean_") -> PanelData{T}

Append entity-level time-mean columns `"\$(prefix)\$(var)"` for correlated
random-effects (Mundlak 1978) panel specifications.

# Arguments
- `pd::PanelData{T}`: input panel data container.

# Keyword Arguments
- `vars=nothing`: optional column subset to average (default: all variables).
- `prefix::String="mean_"`: prefix for appended entity-mean columns.

# Returns
- `PanelData{T}`: new panel container with entity time-means appended.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_cre = add_mundlak_means(pd; vars=[:x])
```
"""
function add_mundlak_means(pd::PanelData{T}; vars=nothing,
                           prefix::String="mean_") where {T<:AbstractFloat}
    col_idxs = _resolve_panel_vars(pd, vars)
    isempty(col_idxs) && throw(ArgumentError("add_mundlak_means: vars selection cannot be empty"))

    new_names = String["$(prefix)$(pd.varnames[c])" for c in col_idxs]
    _validate_new_panel_names(pd.varnames, new_names, "add_mundlak_means")

    n_new = length(col_idxs)
    mean_cols = fill(T(NaN), pd.T_obs, n_new)
    buckets = _panel_group_sorted_rows(pd)

    for g in 1:pd.n_groups
        rows = buckets[g]
        isempty(rows) && continue
        for (kj, c) in enumerate(col_idxs)
            s = zero(T)
            cnt = 0
            @inbounds for r in rows
                x = pd.data[r, c]
                if isfinite(x)
                    s += x
                    cnt += 1
                end
            end
            if cnt > 0
                mu = s / T(cnt)
                @inbounds for r in rows
                    mean_cols[r, kj] = mu
                end
            end
        end
    end

    new_vd = copy(pd.vardesc)
    for (kj, c) in enumerate(col_idxs)
        base_desc = get(pd.vardesc, pd.varnames[c], pd.varnames[c])
        new_vd[new_names[kj]] = "Entity mean of $(base_desc)"
    end

    return PanelData{T}(hcat(pd.data, mean_cols),
                        vcat(copy(pd.varnames), new_names),
                        pd.frequency,
                        vcat(copy(pd.tcode), ones(Int, n_new)),
                        copy(pd.group_id), copy(pd.time_id),
                        pd.cohort_id === nothing ? nothing : copy(pd.cohort_id),
                        copy(pd.group_names),
                        pd.n_groups, pd.n_vars + n_new, pd.T_obs, isbalanced(pd),
                        pd.desc, new_vd, copy(pd.source_refs),
                        pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

# =============================================================================
# 6. add_event_time & make_event_indicators
# =============================================================================

"""
    add_event_time(pd::PanelData{T}; name="event_time") -> PanelData{T}

Append relative event-time column `t - g_i` computed from `pd.time_id` and
`pd.cohort_id`. Never-treated observations (`cohort_id == 0`) receive `NaN`.
Negative adoption periods are valid treated cohorts (matching [`xtset`](@ref)).

# Arguments
- `pd::PanelData{T}`: input panel data container with `cohort_id !== nothing`.

# Keyword Arguments
- `name::String="event_time"`: name of the appended event-time column.

# Returns
- `PanelData{T}`: new panel container with event-time column appended.

# Examples
```julia
pd = xtset(df, :id, :t; cohort=:g)
pd_et = add_event_time(pd)
```
"""
function add_event_time(pd::PanelData{T}; name::String="event_time") where {T<:AbstractFloat}
    pd.cohort_id === nothing &&
        throw(ArgumentError("add_event_time requires pd.cohort_id to be populated"))
    _validate_new_panel_names(pd.varnames, [name], "add_event_time")

    et_col = Vector{T}(undef, pd.T_obs)
    @inbounds for i in 1:pd.T_obs
        cid = pd.cohort_id[i]
        et_col[i] = cid == 0 ? T(NaN) : T(pd.time_id[i] - cid)
    end

    new_vd = copy(pd.vardesc)
    new_vd[name] = "Relative event time (time_id - cohort_id)"
    return PanelData{T}(hcat(pd.data, et_col),
                        vcat(copy(pd.varnames), [name]),
                        pd.frequency,
                        vcat(copy(pd.tcode), [1]),
                        copy(pd.group_id), copy(pd.time_id),
                        copy(pd.cohort_id),
                        copy(pd.group_names),
                        pd.n_groups, pd.n_vars + 1, pd.T_obs, isbalanced(pd),
                        pd.desc, new_vd, copy(pd.source_refs),
                        pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

"""
    make_event_indicators(pd::PanelData{T}; window=-4:8, ref=-1,
                          bin_endpoints=true, prefix="event_") -> PanelData{T}

Append staggered-adoption event-study indicator columns from `pd.cohort_id`,
omitting the reference period `ref`, optionally binning observations outside
`window` into the endpoint indicators, and mapping never-treated observations
(`cohort_id == 0`) to `0.0` on every indicator. Negative adoption periods are
valid treated cohorts (matching [`xtset`](@ref)).

Negative relative times `e < 0` are named `"\$(prefix)m\$(abs(e))"` and
non-negative times `e >= 0` are named `"\$(prefix)\$(e)"`.

# Arguments
- `pd::PanelData{T}`: input panel data container with `cohort_id !== nothing`.

# Keyword Arguments
- `window::AbstractUnitRange{<:Integer}=-4:8`: relative event-time window.
- `ref::Union{Int,Nothing}=-1`: omitted reference period (or `nothing` to keep all).
- `bin_endpoints::Bool=true`: bin `et <= first(window)` and `et >= last(window)` into endpoint dummies.
- `prefix::String="event_"`: column name prefix.

# Returns
- `PanelData{T}`: new panel container with event-time indicator columns appended.

# Examples
```julia
pd = xtset(df, :id, :t; cohort=:g)
pd_ind = make_event_indicators(pd; window=-3:5, ref=-1)
```
"""
function make_event_indicators(pd::PanelData{T};
                               window::AbstractUnitRange{<:Integer}=-4:8,
                               ref::Union{Int,Nothing}=-1,
                               bin_endpoints::Bool=true,
                               prefix::String="event_") where {T<:AbstractFloat}
    pd.cohort_id === nothing &&
        throw(ArgumentError("make_event_indicators requires pd.cohort_id to be populated"))
    isempty(window) && throw(ArgumentError("make_event_indicators: window cannot be empty"))

    lo = Int(first(window))
    hi = Int(last(window))
    kept_events = ref === nothing ? Int[Int(e) for e in window] :
                  Int[Int(e) for e in window if Int(e) != ref]
    isempty(kept_events) &&
        throw(ArgumentError("make_event_indicators: no event indicators remain after omitting ref=$ref"))

    new_names = String[e < 0 ? "$(prefix)m$(abs(e))" : "$(prefix)$(e)" for e in kept_events]
    _validate_new_panel_names(pd.varnames, new_names, "make_event_indicators")

    n_ev = length(kept_events)
    ind_mat = zeros(T, pd.T_obs, n_ev)
    @inbounds for i in 1:pd.T_obs
        cid = pd.cohort_id[i]
        cid == 0 && continue
        et = pd.time_id[i] - cid
        for j in 1:n_ev
            e = kept_events[j]
            hit = if bin_endpoints && e == lo
                et <= lo
            elseif bin_endpoints && e == hi
                et >= hi
            else
                et == e
            end
            hit && (ind_mat[i, j] = one(T))
        end
    end

    new_vd = copy(pd.vardesc)
    for (j, e) in enumerate(kept_events)
        if bin_endpoints && e == lo
            new_vd[new_names[j]] = "Event-time indicator (t - g <= $(lo))"
        elseif bin_endpoints && e == hi
            new_vd[new_names[j]] = "Event-time indicator (t - g >= $(hi))"
        else
            new_vd[new_names[j]] = "Event-time indicator (t - g == $(e))"
        end
    end

    return PanelData{T}(hcat(pd.data, ind_mat),
                        vcat(copy(pd.varnames), new_names),
                        pd.frequency,
                        vcat(copy(pd.tcode), ones(Int, n_ev)),
                        copy(pd.group_id), copy(pd.time_id),
                        copy(pd.cohort_id),
                        copy(pd.group_names),
                        pd.n_groups, pd.n_vars + n_ev, pd.T_obs, isbalanced(pd),
                        pd.desc, new_vd, copy(pd.source_refs),
                        pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end
