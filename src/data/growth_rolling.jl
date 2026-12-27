# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Gap-safe and entity-boundary-safe lag, lead, difference, growth-rate,
rolling-window, cumulation, and ratio operators for `TimeSeriesData`,
`PanelData`, and `CrossSectionData` containers.
"""

# =============================================================================
# Internal Helpers (_gr_*)
# =============================================================================

function _gr_resolve_vars(d::AbstractMacroData, vars)::Vector{Int}
    vars === nothing && return collect(1:d.n_vars)
    vars isa Colon && return collect(1:d.n_vars)
    vars isa Bool && throw(ArgumentError("invalid variable selector: $vars of type Bool"))
    if vars isa Union{Int,Symbol,AbstractString}
        return Int[_resolve_col_index(d, vars)]
    end
    idxs = collect(Int, _resolve_col_indices(d, vars))
    length(Set(idxs)) == length(idxs) ||
        throw(ArgumentError("Duplicate variable selectors are not allowed: $(d.varnames[idxs])"))
    return idxs
end

function _gr_seasonal_factor(freq::Frequency)::Int
    freq == Quarterly && return 4
    freq == Monthly && return 12
    freq == SemiAnnual && return 2
    freq == Weekly && return 52
    freq == Daily && return 252
    freq == Yearly && return 1
    return 1
end

function _gr_check_unique!(seen::Set{String}, name::String)
    name in seen && throw(ArgumentError(
        "Duplicate variable name '$name' would be created; supply a custom name/suffix " *
        "or drop conflicting columns first."))
    push!(seen, name)
    return nothing
end

function _gr_weekday_ordinal(dt::Dates.Date)::Int
    # Dates.Date(1, 1, 1) is Monday (value = 1). Subtract 1 so Monday aligns at remainder 0.
    z = Dates.value(dt) - 1
    return 5 * div(z, 7) + rem(z, 7)
end

function _gr_date_to_coord(dt::Union{Dates.Date,Dates.DateTime}, freq::Frequency, business_daily::Bool)::Int
    d = Dates.Date(dt)
    if freq == Yearly
        return Dates.year(d)
    elseif freq == Quarterly
        return Dates.year(d) * 4 + div(Dates.month(d) - 1, 3)
    elseif freq == SemiAnnual
        return Dates.year(d) * 2 + div(Dates.month(d) - 1, 6)
    elseif freq == Monthly
        return Dates.year(d) * 12 + Dates.month(d) - 1
    elseif freq == Weekly
        monday = d - Dates.Day(Dates.dayofweek(d) - 1)
        return div(Dates.value(monday) - 1, 7)
    elseif freq == Daily
        return business_daily ? _gr_weekday_ordinal(d) : Dates.value(d)
    else
        return Dates.value(d)
    end
end

function _gr_parse_date_string(s::AbstractString, freq::Frequency)::Union{Nothing,Tuple{Symbol,Int}}
    st = strip(s)
    isempty(st) && return nothing

    m_q = match(r"^(\d{4})-?[Qq]([1-4])$", st)
    if m_q !== nothing
        yr = parse(Int, m_q.captures[1])
        q = parse(Int, m_q.captures[2])
        return (:quarterly, yr * 4 + q - 1)
    end

    m_h = match(r"^(\d{4})-?[Hh]([1-2])$", st)
    if m_h !== nothing
        yr = parse(Int, m_h.captures[1])
        h = parse(Int, m_h.captures[2])
        return (:semiannual, yr * 2 + h - 1)
    end

    m_m = match(r"^(\d{4})(?:-|[Mm])(0?[1-9]|1[0-2])$", st)
    if m_m !== nothing
        yr = parse(Int, m_m.captures[1])
        mo = parse(Int, m_m.captures[2])
        return (:monthly, yr * 12 + mo - 1)
    end

    if occursin(r"^\d{4}$", st)
        return (:yearly, parse(Int, st))
    end

    dt = tryparse(Dates.Date, st)
    if dt !== nothing
        return (:iso_date, Dates.value(dt))
    end

    return nothing
end

function _gr_consistent_month_day(ud::Vector{Dates.Date})::Bool
    max_d = maximum(Dates.day(d) for d in ud)
    return all(d -> Dates.day(d) == max_d || (max_d >= 29 && d == Dates.lastdayofmonth(d)), ud)
end

function _gr_infer_date_frequency(dts::AbstractVector{<:Union{Dates.Date,Dates.DateTime}})::Frequency
    ud = sort!(unique(Dates.Date[Dates.Date(x) for x in dts]))
    length(ud) <= 1 && return Daily
    m0 = Dates.month(ud[1])
    same_md = _gr_consistent_month_day(ud)
    if same_md
        all(d -> Dates.month(d) == m0, ud) && return Yearly
        all(d -> mod(Dates.month(d) - m0, 6) == 0, ud) && return SemiAnnual
        all(d -> mod(Dates.month(d) - m0, 3) == 0, ud) && return Quarterly
        return Monthly
    end
    d0 = Dates.value(ud[1])
    all(d -> (Dates.value(d) - d0) % 7 == 0, ud) && return Weekly
    return Daily
end

function _gr_parse_dates_to_coords(dts::_DateVector, freq::Frequency)::Union{Nothing,Tuple{Vector{Int},Bool}}
    n = length(dts)
    n == 0 && return nothing
    explicit_cal = freq in (Yearly, Quarterly, SemiAnnual, Monthly, Weekly, Daily)
    if dts isa Vector{Dates.Date} || dts isa Vector{Dates.DateTime}
        if dts isa Vector{Dates.DateTime} && !explicit_cal
            dvals = Dates.Date[Dates.Date(x) for x in dts]
            length(unique(dvals)) == n || return nothing
        end
        eff_freq = explicit_cal ? freq : _gr_infer_date_frequency(dts)
        bd = eff_freq == Daily && all(x -> Dates.dayofweek(Dates.Date(x)) <= 5, dts)
        coords = Int[_gr_date_to_coord(x, eff_freq, bd) for x in dts]
        return coords, true
    end
    first_p = _gr_parse_date_string(dts[1], freq)
    first_p === nothing && return nothing
    kind0 = first_p[1]
    if kind0 === :iso_date
        parsed_dates = Vector{Dates.Date}(undef, n)
        for i in 1:n
            dt = tryparse(Dates.Date, strip(dts[i]))
            dt === nothing && return nothing
            parsed_dates[i] = dt
        end
        eff_freq = explicit_cal ? freq : _gr_infer_date_frequency(parsed_dates)
        bd = eff_freq == Daily && all(x -> Dates.dayofweek(x) <= 5, parsed_dates)
        coords = Int[_gr_date_to_coord(x, eff_freq, bd) for x in parsed_dates]
        return coords, true
    end
    coords = Vector{Int}(undef, n)
    coords[1] = first_p[2]
    for i in 2:n
        pi = _gr_parse_date_string(dts[i], freq)
        (pi === nothing || pi[1] !== kind0) && return nothing
        coords[i] = pi[2]
    end
    return coords, true
end

function _gr_ts_coords(d::TimeSeriesData)::Tuple{Vector{Int},Bool}
    parsed = _gr_parse_dates_to_coords(d.dates, d.frequency)
    parsed !== nothing && return parsed
    return copy(d.time_index), d.frequency in (Yearly, Quarterly, SemiAnnual, Monthly, Weekly, Daily)
end

function _gr_panel_coords(pd::PanelData)::Tuple{Vector{Int},Bool}
    if pd.time_labels !== nothing && !isempty(pd.time_labels)
        parsed = _gr_parse_dates_to_coords(pd.time_labels, pd.frequency)
        parsed !== nothing && return parsed
    end
    return copy(pd.time_id), pd.frequency in (Quarterly, SemiAnnual, Monthly, Weekly, Daily)
end

function _gr_validate_unique_coords(coords::Vector{Int})
    seen = Set{Int}()
    sizehint!(seen, length(coords))
    @inbounds for c in coords
        if c in seen
            throw(DataValidationError(
                "Duplicate time coordinate ($c) detected; cannot unambiguously align lags or leads."))
        end
        push!(seen, c)
    end
    return nothing
end

function _gr_mode_positive_diff(diffs::Vector{Int}, is_calendar_dated::Bool)::Int
    isempty(diffs) && return 1
    # Calendar-dated series always step by 1 canonical calendar unit regardless of gaps.
    is_calendar_dated && return 1
    counts = Dict{Int,Int}()
    @inbounds for dv in diffs
        counts[dv] = get(counts, dv, 0) + 1
    end
    best_diff = first(keys(counts))
    best_count = counts[best_diff]
    for (dv, cnt) in counts
        if cnt > best_count || (cnt == best_count && dv < best_diff)
            best_diff = dv
            best_count = cnt
        end
    end
    return best_diff
end

function _gr_infer_ts_step(coords::Vector{Int}, step::Symbol, is_calendar_dated::Bool)::Int
    step == :unit && return 1
    step == :auto || throw(ArgumentError("step must be :auto or :unit, got :$step"))
    length(coords) <= 1 && return 1
    sc = issorted(coords) ? coords : sort(coords)
    diffs = Int[]
    sizehint!(diffs, length(sc) - 1)
    @inbounds for i in 2:length(sc)
        dv = sc[i] - sc[i - 1]
        dv > 0 && push!(diffs, dv)
    end
    return _gr_mode_positive_diff(diffs, is_calendar_dated)
end

function _gr_group_rows(pd::PanelData, coords::Vector{Int})::Vector{Vector{Int}}
    grows = [Int[] for _ in 1:pd.n_groups]
    @inbounds for i in 1:pd.T_obs
        g = pd.group_id[i]
        push!(grows[g], i)
    end
    for g in 1:pd.n_groups
        rows = grows[g]
        if length(rows) > 1 && !issorted(rows; by=r -> coords[r])
            sort!(rows; by=r -> coords[r])
        end
    end
    return grows
end

function _gr_infer_panel_step(coords::Vector{Int}, grows::Vector{Vector{Int}},
                              is_cal::Bool, step::Symbol)::Int
    step == :unit && return 1
    step == :auto || throw(ArgumentError("step must be :auto or :unit, got :$step"))
    diffs = Int[]
    for rows in grows
        @inbounds for k in 2:length(rows)
            dv = coords[rows[k]] - coords[rows[k - 1]]
            dv > 0 && push!(diffs, dv)
        end
    end
    if isempty(diffs)
        ut = sort!(unique(coords))
        @inbounds for k in 2:length(ut)
            dv = ut[k] - ut[k - 1]
            dv > 0 && push!(diffs, dv)
        end
    end
    return _gr_mode_positive_diff(diffs, is_cal)
end

function _gr_build_ts_shift_map(coords::Vector{Int}, offset::Int)::Vector{Int}
    n = length(coords)
    c2r = Dict{Int,Int}()
    sizehint!(c2r, n)
    @inbounds for i in 1:n
        c2r[coords[i]] = i
    end
    src = zeros(Int, n)
    @inbounds for i in 1:n
        src[i] = get(c2r, coords[i] + offset, 0)
    end
    return src
end

function _gr_build_panel_shift_map(pd::PanelData, grows::Vector{Vector{Int}},
                                   coords::Vector{Int}, offset::Int)::Vector{Int}
    src = zeros(Int, pd.T_obs)
    for rows in grows
        t2r = Dict{Int,Int}()
        sizehint!(t2r, length(rows))
        @inbounds for r in rows
            cid = coords[r]
            if haskey(t2r, cid)
                throw(DataValidationError(
                    "Duplicate (group_id, time_coord)=($(pd.group_id[r]), $cid) detected in PanelData."))
            end
            t2r[cid] = r
        end
        @inbounds for r in rows
            src[r] = get(t2r, coords[r] + offset, 0)
        end
    end
    return src
end

function _gr_filter_complete_rows(mat::Matrix{T})::Vector{Int} where {T<:AbstractFloat}
    nr, nc = size(mat)
    keep = Int[]
    sizehint!(keep, nr)
    @inbounds for i in 1:nr
        ok = true
        for j in 1:nc
            if !isfinite(mat[i, j])
                ok = false
                break
            end
        end
        ok && push!(keep, i)
    end
    isempty(keep) && throw(DataValidationError(
        "No complete observations remain after drop_na=true."))
    return keep
end

function _gr_build_ts_out(d::TimeSeriesData{T}, mat::Matrix{T}, names::Vector{String},
                          tcodes::Vector{Int}, vdesc::Dict{String,String};
                          drop_na::Bool=false)::TimeSeriesData{T} where {T<:AbstractFloat}
    if drop_na
        keep = _gr_filter_complete_rows(mat)
        sub_mat = mat[keep, :]
        sub_ti = d.time_index[keep]
        sub_dt = isempty(d.dates) ? String[] : d.dates[keep]
        return TimeSeriesData{T}(sub_mat, names, d.frequency, tcodes, sub_ti,
                                 length(keep), length(names), d.desc, vdesc,
                                 copy(d.source_refs), sub_dt)
    end
    return TimeSeriesData{T}(mat, names, d.frequency, tcodes, copy(d.time_index),
                             d.T_obs, length(names), d.desc, vdesc,
                             copy(d.source_refs), copy(d.dates))
end

function _gr_build_panel_out(pd::PanelData{T}, mat::Matrix{T}, names::Vector{String},
                             tcodes::Vector{Int}, vdesc::Dict{String,String};
                             drop_na::Bool=false)::PanelData{T} where {T<:AbstractFloat}
    if drop_na
        keep = _gr_filter_complete_rows(mat)
        sub_mat = mat[keep, :]
        old_gid = pd.group_id[keep]
        kept_groups = sort!(unique(old_gid))
        gid_map = Dict{Int,Int}(g => idx for (idx, g) in enumerate(kept_groups))
        new_gid = Int[gid_map[g] for g in old_gid]
        new_tid = pd.time_id[keep]
        new_cid = pd.cohort_id === nothing ? nothing : pd.cohort_id[keep]
        new_gnames = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g)
                            for g in kept_groups]
        new_tl = pd.time_labels === nothing ? nothing : pd.time_labels[keep]
        ng = length(kept_groups)
        bal = _panel_is_balanced(new_gid, new_tid, ng)
        return PanelData{T}(sub_mat, names, pd.frequency, tcodes, new_gid, new_tid,
                            new_cid, new_gnames, ng, length(names), length(keep),
                            bal, pd.desc, vdesc, copy(pd.source_refs), new_tl)
    end
    return PanelData{T}(mat, names, pd.frequency, tcodes, copy(pd.group_id),
                        copy(pd.time_id),
                        pd.cohort_id === nothing ? nothing : copy(pd.cohort_id),
                        copy(pd.group_names), pd.n_groups, length(names), pd.T_obs,
                        pd.balanced, pd.desc, vdesc, copy(pd.source_refs),
                        pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

function _gr_normalize_lags(k::Union{Integer,AbstractVector{<:Integer}})::Tuple{Vector{Int},Bool}
    k isa Bool && throw(ArgumentError("Lag/lead order k cannot be Bool"))
    if k isa Integer
        k >= 0 || throw(ArgumentError("Lag/lead order k must be non-negative, got $k"))
        return Int[Int(k)], true
    end
    any(x -> x isa Bool, k) && throw(ArgumentError("Lag/lead order vector cannot contain Bool values"))
    isempty(k) && throw(ArgumentError("Lag/lead order vector k cannot be empty"))
    ks = Int[Int(x) for x in k]
    all(>=(0), ks) || throw(ArgumentError("All lag/lead orders must be non-negative, got $ks"))
    return ks, false
end

function _gr_shift_metadata(d::AbstractMacroData, col_idxs::Vector{Int}, ks::Vector{Int},
                            is_scalar_k::Bool, dir::Symbol, keep_original::Bool,
                            suffix::Union{Nothing,String})
    dir_lbl = dir === :lag ? "Lag" : "Lead"
    dir_tag = dir === :lag ? "lag" : "lead"

    out_names = String[]
    out_tcodes = Int[]
    out_vdesc = Dict{String,String}()
    seen = Set{String}()

    has_tcodes = d isa TimeSeriesData || d isa PanelData

    if keep_original
        for j in 1:d.n_vars
            nm = d.varnames[j]
            _gr_check_unique!(seen, nm)
            push!(out_names, nm)
            has_tcodes && push!(out_tcodes, d.tcode[j])
            if haskey(d.vardesc, nm)
                out_vdesc[nm] = d.vardesc[nm]
            end
        end
    end

    for ki in ks
        for j in col_idxs
            base = d.varnames[j]
            nm = if !keep_original && is_scalar_k
                suffix === nothing ? base : "$(base)$(suffix)"
            elseif suffix === nothing
                "$(base)_$(dir_tag)$(ki)"
            elseif is_scalar_k
                "$(base)$(suffix)"
            else
                "$(base)$(suffix)$(ki)"
            end
            _gr_check_unique!(seen, nm)
            push!(out_names, nm)
            has_tcodes && push!(out_tcodes, d.tcode[j])
            base_desc = get(d.vardesc, base, "")
            out_vdesc[nm] = isempty(base_desc) ? "$dir_lbl $ki of $base" :
                            "$dir_lbl $ki of $base ($base_desc)"
        end
    end
    return out_names, out_tcodes, out_vdesc
end

function _gr_shift_impl(d::TimeSeriesData{T}, k, dir::Symbol;
                        vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                        keep_original::Bool=false,
                        suffix::Union{Nothing,String}=nothing)::TimeSeriesData{T} where {T<:AbstractFloat}
    ks, is_scalar_k = _gr_normalize_lags(k)
    col_idxs = _gr_resolve_vars(d, vars)
    coords, is_cal = _gr_ts_coords(d)
    _gr_validate_unique_coords(coords)
    s_unit = _gr_infer_ts_step(coords, step, is_cal)
    sgn = dir === :lag ? -1 : 1

    out_names, out_tcodes, out_vdesc = _gr_shift_metadata(
        d, col_idxs, ks, is_scalar_k, dir, keep_original, suffix)
    n_out = length(out_names)
    out_mat = fill(T(NaN), d.T_obs, n_out)

    col_ptr = 0
    if keep_original
        @inbounds out_mat[:, 1:d.n_vars] .= d.data
        col_ptr = d.n_vars
    end

    for ki in ks
        src = _gr_build_ts_shift_map(coords, sgn * ki * s_unit)
        for j in col_idxs
            col_ptr += 1
            @inbounds for i in 1:d.T_obs
                si = src[i]
                si > 0 && (out_mat[i, col_ptr] = d.data[si, j])
            end
        end
    end

    return _gr_build_ts_out(d, out_mat, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
end

function _gr_shift_impl(pd::PanelData{T}, k, dir::Symbol;
                        vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                        keep_original::Bool=false,
                        suffix::Union{Nothing,String}=nothing)::PanelData{T} where {T<:AbstractFloat}
    ks, is_scalar_k = _gr_normalize_lags(k)
    col_idxs = _gr_resolve_vars(pd, vars)
    coords, is_cal = _gr_panel_coords(pd)
    grows = _gr_group_rows(pd, coords)
    s_unit = _gr_infer_panel_step(coords, grows, is_cal, step)
    sgn = dir === :lag ? -1 : 1

    out_names, out_tcodes, out_vdesc = _gr_shift_metadata(
        pd, col_idxs, ks, is_scalar_k, dir, keep_original, suffix)
    n_out = length(out_names)
    out_mat = fill(T(NaN), pd.T_obs, n_out)

    col_ptr = 0
    if keep_original
        @inbounds out_mat[:, 1:pd.n_vars] .= pd.data
        col_ptr = pd.n_vars
    end

    for ki in ks
        src = _gr_build_panel_shift_map(pd, grows, coords, sgn * ki * s_unit)
        for j in col_idxs
            col_ptr += 1
            @inbounds for i in 1:pd.T_obs
                si = src[i]
                si > 0 && (out_mat[i, col_ptr] = pd.data[si, j])
            end
        end
    end

    return _gr_build_panel_out(pd, out_mat, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
end

# =============================================================================
# Public Lag & Lead Operators
# =============================================================================

"""
    lag_data(d::Union{TimeSeriesData,PanelData}, k::Union{Int,AbstractVector{<:Integer}}=1;
             vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
             keep_original::Bool=false, suffix::Union{Nothing,String}=nothing)

Compute calendar-gap-safe and entity-boundary-safe lagged variables for a
[`TimeSeriesData`](@ref) or [`PanelData`](@ref) container.

Observations whose target period is missing across a calendar hole (or precedes the start
of an entity series) are assigned `NaN` rather than bridging across gaps or bleeding
between panel entities.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.
- `k::Union{Int,AbstractVector{<:Integer}}=1`: non-negative lag order or vector of lag orders.

# Keyword Arguments
- `vars=nothing`: variable selector (`nothing`/`:` for all, single index/`Symbol`/`String`, or vector).
- `step::Symbol=:auto`: cadence detection (`:auto` infers regular multi-period spacing such as 5-year panels while still flagging irregular gaps as `NaN`; `:unit` enforces exact unit index steps).
- `drop_na::Bool=false`: if `true`, drop rows containing any non-finite value in the output.
- `keep_original::Bool=false`: if `true`, retain all original columns and append lagged columns named `"\$(v)_lag\$(k)"`.
- `suffix::Union{Nothing,String}=nothing`: optional custom suffix for generated column names.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` matching the input container type.

# Examples
```julia
ts = TimeSeriesData(reshape(1.0:10.0, 10, 1); varnames=["y"])
ts_l = lag_data(ts, [1, 2]; keep_original=true)
```
"""
function lag_data(d::Union{TimeSeriesData{T},PanelData{T}},
                  k::Union{Integer,AbstractVector{<:Integer}}=1;
                  vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                  keep_original::Bool=false,
                  suffix::Union{Nothing,String}=nothing) where {T<:AbstractFloat}
    return _gr_shift_impl(d, k, :lag; vars=vars, step=step, drop_na=drop_na,
                          keep_original=keep_original, suffix=suffix)
end

"""
    lead_data(d::Union{TimeSeriesData,PanelData}, k::Union{Int,AbstractVector{<:Integer}}=1;
              vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
              keep_original::Bool=false, suffix::Union{Nothing,String}=nothing)

Compute calendar-gap-safe and entity-boundary-safe lead variables for a
[`TimeSeriesData`](@ref) or [`PanelData`](@ref) container.

Observations whose target period is missing across a calendar hole (or exceeds the end of
an entity series) are assigned `NaN` rather than bridging across gaps or bleeding between
panel entities.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.
- `k::Union{Int,AbstractVector{<:Integer}}=1`: non-negative lead order or vector of lead orders.

# Keyword Arguments
- `vars=nothing`: variable selector (`nothing`/`:` for all, single index/`Symbol`/`String`, or vector).
- `step::Symbol=:auto`: cadence detection (`:auto` infers regular multi-period spacing while flagging irregular gaps as `NaN`; `:unit` enforces exact unit index steps).
- `drop_na::Bool=false`: if `true`, drop rows containing any non-finite value in the output.
- `keep_original::Bool=false`: if `true`, retain all original columns and append lead columns named `"\$(v)_lead\$(k)"`.
- `suffix::Union{Nothing,String}=nothing`: optional custom suffix for generated column names.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` matching the input container type.

# Examples
```julia
ts = TimeSeriesData(reshape(1.0:10.0, 10, 1); varnames=["y"])
ts_f = lead_data(ts, 1; keep_original=true)
```
"""
function lead_data(d::Union{TimeSeriesData{T},PanelData{T}},
                   k::Union{Integer,AbstractVector{<:Integer}}=1;
                   vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                   keep_original::Bool=false,
                   suffix::Union{Nothing,String}=nothing) where {T<:AbstractFloat}
    return _gr_shift_impl(d, k, :lead; vars=vars, step=step, drop_na=drop_na,
                          keep_original=keep_original, suffix=suffix)
end

# =============================================================================
# Public Difference Operators
# =============================================================================

"""
    diff_data(d::Union{TimeSeriesData,PanelData}; k::Int=1, order::Int=1,
              log_diff::Bool=false, vars=nothing, step::Symbol=:auto,
              drop_na::Bool=false, strict::Bool=false)

Compute calendar-gap-safe and entity-boundary-safe `order`-th differences at lag `k`
for selected variables in a [`TimeSeriesData`](@ref) or [`PanelData`](@ref) container.

Applies ``(1 - L^k)^{\\text{order}} y_t`` (or ``(1 - L^k)^{\\text{order}} \\log(y_t)``
when `log_diff=true`) with `NaN` inserted across calendar holes and entity boundaries.
Output `tcode` entries are reset to `1`.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.

# Keyword Arguments
- `k::Int=1`: positive lag span for each differencing step.
- `order::Int=1`: positive number of repeated differencing steps.
- `log_diff::Bool=false`: if `true`, take natural logarithms prior to differencing.
- `vars=nothing`: variable selector (`nothing`/`:` for all, single selector, or vector).
- `step::Symbol=:auto`: cadence detection (`:auto` or `:unit`).
- `drop_na::Bool=false`: if `true`, drop rows containing any non-finite value in the output.
- `strict::Bool=false`: if `true` and `log_diff=true`, throw [`DataValidationError`](@ref) on non-positive finite values instead of emitting `NaN`.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` with differenced columns and `tcode` reset to `1`.

# Examples
```julia
ts = TimeSeriesData(exp.(0.02 .* (1:12)); varnames=["gdp"], frequency=Quarterly)
dy = diff_data(ts; log_diff=true)
```
"""
function diff_data(d::Union{TimeSeriesData{T},PanelData{T}};
                   k::Int=1, order::Int=1, log_diff::Bool=false,
                   vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                   strict::Bool=false) where {T<:AbstractFloat}
    k >= 1 || throw(ArgumentError("Difference lag k must be >= 1, got $k"))
    order >= 1 || throw(ArgumentError("Difference order must be >= 1, got $order"))
    col_idxs = _gr_resolve_vars(d, vars)
    n_sel = length(col_idxs)
    nr = nobs(d)

    if d isa TimeSeriesData
        coords, is_cal = _gr_ts_coords(d)
        _gr_validate_unique_coords(coords)
        s_unit = _gr_infer_ts_step(coords, step, is_cal)
        src = _gr_build_ts_shift_map(coords, -k * s_unit)
    else
        coords, is_cal = _gr_panel_coords(d)
        grows = _gr_group_rows(d, coords)
        s_unit = _gr_infer_panel_step(coords, grows, is_cal, step)
        src = _gr_build_panel_shift_map(d, grows, coords, -k * s_unit)
    end

    cur = Matrix{T}(undef, nr, n_sel)
    @inbounds for (jj, j) in enumerate(col_idxs)
        for i in 1:nr
            v = d.data[i, j]
            if log_diff
                if isfinite(v)
                    if v <= zero(T)
                        strict && throw(DataValidationError(
                            "diff_data(log_diff=true) requires strictly positive values; " *
                            "found $v in '$(d.varnames[j])' at row $i."))
                        cur[i, jj] = T(NaN)
                    else
                        cur[i, jj] = log(v)
                    end
                else
                    cur[i, jj] = T(NaN)
                end
            else
                cur[i, jj] = isfinite(v) ? v : T(NaN)
            end
        end
    end

    nxt = similar(cur)
    for _ in 1:order
        fill!(nxt, T(NaN))
        @inbounds for jj in 1:n_sel
            for i in 1:nr
                si = src[i]
                if si > 0
                    a = cur[i, jj]
                    b = cur[si, jj]
                    if isfinite(a) && isfinite(b)
                        nxt[i, jj] = a - b
                    end
                end
            end
        end
        cur, nxt = nxt, cur
    end

    out_names = String[d.varnames[j] for j in col_idxs]
    out_tcodes = ones(Int, n_sel)
    prefix = log_diff ? "Log-diff" : "Diff"
    out_vdesc = Dict{String,String}()
    for nm in out_names
        base_desc = get(d.vardesc, nm, "")
        tag = "$prefix(k=$k, order=$order) of $nm"
        out_vdesc[nm] = isempty(base_desc) ? tag : "$tag ($base_desc)"
    end

    if d isa TimeSeriesData
        return _gr_build_ts_out(d, cur, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
    else
        return _gr_build_panel_out(d, cur, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
    end
end

"""
    Base.diff(d::Union{TimeSeriesData,PanelData}; dims::Int=1, k::Int=1, order::Int=1)

Compute gap-safe and entity-boundary-safe `order`-th differences along the time dimension
(`dims=1`). Delegates to [`diff_data`](@ref).

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.

# Keyword Arguments
- `dims::Int=1`: dimension along which to difference (only `dims=1` is supported).
- `k::Int=1`: positive lag span.
- `order::Int=1`: positive differencing order.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` with differenced columns.
"""
function Base.diff(d::Union{TimeSeriesData{T},PanelData{T}};
                   dims::Int=1, k::Int=1, order::Int=1) where {T<:AbstractFloat}
    dims == 1 || throw(ArgumentError(
        "Only dims=1 (time dimension) is supported for $(typeof(d)), got dims=$dims"))
    return diff_data(d; k=k, order=order)
end

# =============================================================================
# Public Growth-Rate Operator
# =============================================================================

"""
    compute_growth(d::Union{TimeSeriesData,PanelData}; kind::Symbol=:pct,
                   span::Union{Nothing,Int}=nothing, scale::Real=100.0,
                   annualize_factor::Union{Nothing,Real}=nothing,
                   vars=nothing, step::Symbol=:auto, drop_na::Bool=false,
                   strict::Bool=false)

Compute calendar-gap-safe and entity-boundary-safe growth rates on a
[`TimeSeriesData`](@ref) or [`PanelData`](@ref) container.

The seasonal/annualization factor `m` is inferred from `frequency(d)`
(`Quarterly => 4`, `Monthly => 12`, `SemiAnnual => 2`, `Weekly => 52`,
`Daily => 252`, `Yearly => 1`) unless overridden via `annualize_factor`.

| `kind` | Formula (`s = span`, default `1` or `m` for `:yoy_*`) |
|--------|--------------------------------------------------------|
| `:log` | ``\\text{scale} \\cdot (\\log y_t - \\log y_{t-s})`` |
| `:pct` | ``\\text{scale} \\cdot (y_t / y_{t-s} - 1)`` |
| `:ann_log` | ``(m / s) \\cdot \\text{scale} \\cdot (\\log y_t - \\log y_{t-s})`` |
| `:ann_pct` | ``\\text{scale} \\cdot ((y_t / y_{t-s})^{m / s} - 1)`` |
| `:yoy_log` | ``\\text{scale} \\cdot (\\log y_t - \\log y_{t-m})`` |
| `:yoy_pct` | ``\\text{scale} \\cdot (y_t / y_{t-m} - 1)`` |

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.

# Keyword Arguments
- `kind::Symbol=:pct`: growth-rate formula in `(:log, :pct, :ann_log, :ann_pct, :yoy_log, :yoy_pct)`.
- `span::Union{Nothing,Int}=nothing`: integer lag span `s` (defaults to `1`, or `m` for `:yoy_log`/`:yoy_pct`).
- `scale::Real=100.0`: multiplicative scaling factor (e.g., `100.0` for percentages, `1.0` for decimals).
- `annualize_factor::Union{Nothing,Real}=nothing`: override annualization factor `m > 0`.
- `vars=nothing`: variable selector (`nothing`/`:` for all, single selector, or vector).
- `step::Symbol=:auto`: cadence detection (`:auto` or `:unit`).
- `drop_na::Bool=false`: if `true`, drop rows containing any non-finite value in the output.
- `strict::Bool=false`: if `true`, throw [`DataValidationError`](@ref) on non-positive values (log kinds) or zero denominators instead of emitting `NaN`.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` with growth-rate columns and `tcode` reset to `1`.

# Examples
```julia
ts = TimeSeriesData(100.0 .* (1.01 .^ (0:11)); varnames=["gdp"], frequency=Quarterly)
g_ann = compute_growth(ts; kind=:ann_pct)
```
"""
function compute_growth(d::Union{TimeSeriesData{T},PanelData{T}};
                        kind::Symbol=:pct,
                        span::Union{Nothing,Int}=nothing,
                        scale::Real=100.0,
                        annualize_factor::Union{Nothing,Real}=nothing,
                        vars=nothing,
                        step::Symbol=:auto,
                        drop_na::Bool=false,
                        strict::Bool=false) where {T<:AbstractFloat}
    kind in (:log, :pct, :ann_log, :ann_pct, :yoy_log, :yoy_pct) ||
        throw(ArgumentError(
            "kind must be one of (:log, :pct, :ann_log, :ann_pct, :yoy_log, :yoy_pct), got :$kind"))
    isfinite(scale) || throw(ArgumentError("scale must be finite, got $scale"))

    m_f64 = if annualize_factor === nothing
        Float64(_gr_seasonal_factor(d.frequency))
    else
        annualize_factor isa Bool && throw(ArgumentError("annualize_factor cannot be Bool"))
        mf = Float64(annualize_factor)
        (isfinite(mf) && mf > 0.0) || throw(ArgumentError(
            "annualize_factor must be finite and positive, got $annualize_factor"))
        mf
    end

    s = if span !== nothing
        span isa Bool && throw(ArgumentError("span cannot be Bool"))
        span >= 1 || throw(ArgumentError("span must be >= 1, got $span"))
        Int(span)
    elseif kind in (:yoy_log, :yoy_pct)
        isinteger(m_f64) || throw(ArgumentError(
            "annualize_factor ($m_f64) is not an integer; specify integer span explicitly for kind=:$kind"))
        Int(round(m_f64))
    else
        1
    end

    col_idxs = _gr_resolve_vars(d, vars)
    n_sel = length(col_idxs)
    nr = nobs(d)

    if d isa TimeSeriesData
        coords, is_cal = _gr_ts_coords(d)
        _gr_validate_unique_coords(coords)
        s_unit = _gr_infer_ts_step(coords, step, is_cal)
        src = _gr_build_ts_shift_map(coords, -s * s_unit)
    else
        coords, is_cal = _gr_panel_coords(d)
        grows = _gr_group_rows(d, coords)
        s_unit = _gr_infer_panel_step(coords, grows, is_cal, step)
        src = _gr_build_panel_shift_map(d, grows, coords, -s * s_unit)
    end

    is_log_kind = kind in (:log, :ann_log, :yoy_log)
    if strict && is_log_kind
        for j in col_idxs
            @inbounds for i in 1:nr
                v = d.data[i, j]
                if isfinite(v) && v <= zero(T)
                    throw(DataValidationError(
                        "compute_growth(kind=:$kind) requires strictly positive values; " *
                        "found $v in '$(d.varnames[j])' at row $i."))
                end
            end
        end
    end

    sc = T(scale)
    ratio_exp = m_f64 / Float64(s)
    ratio_exp_T = T(ratio_exp)
    ann_log_scale = T(ratio_exp) * sc

    out_mat = fill(T(NaN), nr, n_sel)
    @inbounds for (jj, j) in enumerate(col_idxs)
        for i in 1:nr
            si = src[i]
            si > 0 || continue
            cur = d.data[i, j]
            prev = d.data[si, j]
            (isfinite(cur) && isfinite(prev)) || continue
            if kind === :log || kind === :yoy_log
                if cur > zero(T) && prev > zero(T)
                    out_mat[i, jj] = sc * (log(cur) - log(prev))
                end
            elseif kind === :ann_log
                if cur > zero(T) && prev > zero(T)
                    out_mat[i, jj] = ann_log_scale * (log(cur) - log(prev))
                end
            elseif kind === :pct || kind === :yoy_pct
                if iszero(prev)
                    strict && throw(DataValidationError(
                        "compute_growth(kind=:$kind) encountered zero denominator in '$(d.varnames[j])' at row $si."))
                else
                    out_mat[i, jj] = sc * (cur / prev - one(T))
                end
            else  # :ann_pct
                if iszero(prev)
                    strict && throw(DataValidationError(
                        "compute_growth(kind=:ann_pct) encountered zero denominator in '$(d.varnames[j])' at row $si."))
                else
                    r = cur / prev
                    if r < zero(T) && ratio_exp != 1.0
                        strict && throw(DataValidationError(
                            "compute_growth(kind=:ann_pct) encountered negative gross ratio ($r) " *
                            "under compounding exponent ($ratio_exp) in '$(d.varnames[j])' at row $i."))
                    else
                        out_mat[i, jj] = sc * (r^ratio_exp_T - one(T))
                    end
                end
            end
        end
    end

    out_names = String[d.varnames[j] for j in col_idxs]
    out_tcodes = ones(Int, n_sel)
    out_vdesc = Dict{String,String}()
    for nm in out_names
        base_desc = get(d.vardesc, nm, "")
        tag = "Growth(:$kind, span=$s, scale=$(Float64(scale)), m=$m_f64) of $nm"
        out_vdesc[nm] = isempty(base_desc) ? tag : "$tag ($base_desc)"
    end

    if d isa TimeSeriesData
        return _gr_build_ts_out(d, out_mat, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
    else
        return _gr_build_panel_out(d, out_mat, out_names, out_tcodes, out_vdesc; drop_na=drop_na)
    end
end

# =============================================================================
# Public Rolling-Window Operators
# =============================================================================

function _gr_eval_window_stat(buf::Vector{T}, cnt::Int, stat::Symbol, q::Float64)::T where {T<:AbstractFloat}
    v = @view buf[1:cnt]
    if stat === :mean
        s = zero(T)
        @inbounds for i in 1:cnt
            s += v[i]
        end
        return s / T(cnt)
    elseif stat === :sum
        s = zero(T)
        @inbounds for i in 1:cnt
            s += v[i]
        end
        return s
    elseif stat === :min
        m = v[1]
        @inbounds for i in 2:cnt
            v[i] < m && (m = v[i])
        end
        return m
    elseif stat === :max
        m = v[1]
        @inbounds for i in 2:cnt
            v[i] > m && (m = v[i])
        end
        return m
    elseif stat === :var
        return cnt >= 2 ? T(Statistics.var(v; corrected=true)) : T(NaN)
    elseif stat === :std
        return cnt >= 2 ? T(Statistics.std(v; corrected=true)) : T(NaN)
    elseif stat === :median
        return T(Statistics.median!(v))
    elseif stat === :quantile
        return T(Statistics.quantile!(v, q))
    else  # :iqr
        sort!(v)
        return T(Statistics.quantile!(v, 0.75; sorted=true) -
                 Statistics.quantile!(v, 0.25; sorted=true))
    end
end

function _gr_roll_series!(out_col::AbstractVector{T}, data::AbstractMatrix{T}, col::Int,
                          order::Vector{Int}, window::Int, min_obs::Int, align::Symbol,
                          stat, q::Float64, buf::Vector{T}) where {T<:AbstractFloat}
    n = length(order)
    left = div(window, 2)
    right = window - 1 - left
    is_fn = stat isa Function
    @inbounds for i in 1:n
        lo = align === :right ? max(1, i - window + 1) : max(1, i - left)
        hi = align === :right ? i : min(n, i + right)
        cnt = 0
        for p in lo:hi
            val = data[order[p], col]
            if isfinite(val)
                cnt += 1
                buf[cnt] = val
            end
        end
        row = order[i]
        if cnt < min_obs
            out_col[row] = T(NaN)
        elseif is_fn
            out_col[row] = T(stat(buf[1:cnt]))
        else
            out_col[row] = _gr_eval_window_stat(buf, cnt, stat::Symbol, q)
        end
    end
    return nothing
end

"""
    rolling_stats(d::Union{TimeSeriesData,PanelData}, window::Int;
                  stat::Union{Symbol,Function}=:mean, q::Real=0.5,
                  min_obs::Int=window, align::Symbol=:right, vars=nothing)

Compute within-series (and strictly within-entity for [`PanelData`](@ref)) rolling-window
statistics over `window` consecutive observations.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.
- `window::Int`: positive window length.

# Keyword Arguments
- `stat::Union{Symbol,Function}=:mean`: statistic symbol in `(:mean, :std, :var, :median, :quantile, :min, :max, :sum, :iqr)` or a custom callable mapping a finite `Vector{T}` to a real scalar.
- `q::Real=0.5`: quantile probability in `[0, 1]` used when `stat === :quantile`.
- `min_obs::Int=window`: minimum number of finite observations required in a window (`1 <= min_obs <= window`); windows with fewer finite values emit `NaN`.
- `align::Symbol=:right`: window alignment (`:right` trailing window ending at `t`, or `:center` centered window around `t`).
- `vars=nothing`: variable selector (`nothing`/`:` for all, single selector, or vector).

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` with rolling statistic columns and `tcode` reset to `1`.

# Examples
```julia
ts = TimeSeriesData(reshape(1.0:10.0, 10, 1); varnames=["x"])
rm = rolling_stats(ts, 3; stat=:mean)
```
"""
function rolling_stats(d::Union{TimeSeriesData{T},PanelData{T}}, window::Int;
                       stat::Union{Symbol,Function}=:mean, q::Real=0.5,
                       min_obs::Int=window, align::Symbol=:right,
                       vars=nothing) where {T<:AbstractFloat}
    window >= 1 || throw(ArgumentError("window must be >= 1, got $window"))
    1 <= min_obs <= window || throw(ArgumentError(
        "min_obs must be in 1:$window, got $min_obs"))
    align in (:right, :center) || throw(ArgumentError(
        "align must be :right or :center, got :$align"))
    if stat isa Symbol
        stat in (:mean, :std, :var, :median, :quantile, :min, :max, :sum, :iqr) ||
            throw(ArgumentError(
                "stat must be one of (:mean, :std, :var, :median, :quantile, :min, :max, :sum, :iqr) " *
                "or a Function, got :$stat"))
    end
    q_f64 = Float64(q)
    if stat === :quantile
        (isfinite(q_f64) && 0.0 <= q_f64 <= 1.0) ||
            throw(ArgumentError("q must be in [0, 1], got $q"))
    end

    col_idxs = _gr_resolve_vars(d, vars)
    n_sel = length(col_idxs)
    nr = nobs(d)
    out_mat = fill(T(NaN), nr, n_sel)
    buf = Vector{T}(undef, window)

    if d isa TimeSeriesData
        coords, _ = _gr_ts_coords(d)
        order = issorted(coords) ? collect(1:nr) : sortperm(coords)
        for (jj, j) in enumerate(col_idxs)
            _gr_roll_series!(@view(out_mat[:, jj]), d.data, j, order, window, min_obs,
                             align, stat, q_f64, buf)
        end
    else
        coords, _ = _gr_panel_coords(d)
        grows = _gr_group_rows(d, coords)
        for rows in grows
            isempty(rows) && continue
            for (jj, j) in enumerate(col_idxs)
                _gr_roll_series!(@view(out_mat[:, jj]), d.data, j, rows, window, min_obs,
                                 align, stat, q_f64, buf)
            end
        end
    end

    out_names = String[d.varnames[j] for j in col_idxs]
    out_tcodes = ones(Int, n_sel)
    stat_lbl = stat isa Symbol ? ":$stat" : string(nameof(stat))
    out_vdesc = Dict{String,String}()
    for nm in out_names
        base_desc = get(d.vardesc, nm, "")
        tag = "Rolling $stat_lbl (window=$window, min_obs=$min_obs, align=:$align) of $nm"
        out_vdesc[nm] = isempty(base_desc) ? tag : "$tag ($base_desc)"
    end

    if d isa TimeSeriesData
        return _gr_build_ts_out(d, out_mat, out_names, out_tcodes, out_vdesc)
    else
        return _gr_build_panel_out(d, out_mat, out_names, out_tcodes, out_vdesc)
    end
end

function _gr_roll_corr_series!(out_col::AbstractVector{T}, data::AbstractMatrix{T},
                               c1::Int, c2::Int, order::Vector{Int}, window::Int,
                               min_obs::Int, align::Symbol,
                               bx::Vector{T}, by::Vector{T}) where {T<:AbstractFloat}
    n = length(order)
    left = div(window, 2)
    right = window - 1 - left
    @inbounds for i in 1:n
        lo = align === :right ? max(1, i - window + 1) : max(1, i - left)
        hi = align === :right ? i : min(n, i + right)
        cnt = 0
        for p in lo:hi
            r = order[p]
            xv = data[r, c1]
            yv = data[r, c2]
            if isfinite(xv) && isfinite(yv)
                cnt += 1
                bx[cnt] = xv
                by[cnt] = yv
            end
        end
        row = order[i]
        if cnt < min_obs
            out_col[row] = T(NaN)
            continue
        end
        sx = zero(T)
        sy = zero(T)
        for k in 1:cnt
            sx += bx[k]
            sy += by[k]
        end
        mx = sx / T(cnt)
        my = sy / T(cnt)
        sxy = zero(T)
        sxx = zero(T)
        syy = zero(T)
        for k in 1:cnt
            dx = bx[k] - mx
            dy = by[k] - my
            sxy += dx * dy
            sxx += dx * dx
            syy += dy * dy
        end
        if sxx <= zero(T) || syy <= zero(T)
            out_col[row] = T(NaN)
        else
            out_col[row] = clamp(sxy / sqrt(sxx * syy), -one(T), one(T))
        end
    end
    return nothing
end

"""
    rolling_corr(d::Union{TimeSeriesData,PanelData}, var1, var2, window::Int;
                 min_obs::Int=window, align::Symbol=:right,
                 name::Union{Nothing,String}=nothing)

Compute rolling-window Pearson correlations in `[-1, 1]` between two variables within a
[`TimeSeriesData`](@ref) or strictly within each entity of a [`PanelData`](@ref) container.

Uses two-pass centered sums of squares for numerical stability under large offsets; windows
with fewer than `min_obs` paired finite observations or zero variance emit `NaN`.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.
- `var1`, `var2`: column index, `Symbol`, or `String` identifying the two variables.
- `window::Int`: rolling window length (`>= 2`).

# Keyword Arguments
- `min_obs::Int=window`: minimum paired finite observations required (`2 <= min_obs <= window`).
- `align::Symbol=:right`: window alignment (`:right` or `:center`).
- `name::Union{Nothing,String}=nothing`: output column name (default `"corr_\$(var1)_\$(var2)"`).

# Returns
- Single-column `TimeSeriesData{T}` or `PanelData{T}` with `tcode = [1]`.

# Examples
```julia
ts = TimeSeriesData(hcat(1.0:10.0, 2.0 .* (1.0:10.0)); varnames=["x", "y"])
rc = rolling_corr(ts, :x, :y, 4)
```
"""
function rolling_corr(d::Union{TimeSeriesData{T},PanelData{T}}, var1, var2, window::Int;
                      min_obs::Int=window, align::Symbol=:right,
                      name::Union{Nothing,String}=nothing) where {T<:AbstractFloat}
    (var1 isa Bool || var2 isa Bool) && throw(ArgumentError("Variable selector cannot be Bool"))
    c1 = _resolve_col_index(d, var1)
    c2 = _resolve_col_index(d, var2)
    window >= 2 || throw(ArgumentError("window must be >= 2 for rolling_corr, got $window"))
    2 <= min_obs <= window || throw(ArgumentError(
        "min_obs must be in 2:$window, got $min_obs"))
    align in (:right, :center) || throw(ArgumentError(
        "align must be :right or :center, got :$align"))

    nr = nobs(d)
    out_mat = fill(T(NaN), nr, 1)
    bx = Vector{T}(undef, window)
    by = Vector{T}(undef, window)

    if d isa TimeSeriesData
        coords, _ = _gr_ts_coords(d)
        order = issorted(coords) ? collect(1:nr) : sortperm(coords)
        _gr_roll_corr_series!(@view(out_mat[:, 1]), d.data, c1, c2, order,
                              window, min_obs, align, bx, by)
    else
        coords, _ = _gr_panel_coords(d)
        grows = _gr_group_rows(d, coords)
        for rows in grows
            isempty(rows) && continue
            _gr_roll_corr_series!(@view(out_mat[:, 1]), d.data, c1, c2, rows,
                                  window, min_obs, align, bx, by)
        end
    end

    n1 = d.varnames[c1]
    n2 = d.varnames[c2]
    out_name = name === nothing ? "corr_$(n1)_$(n2)" : String(name)
    out_vdesc = Dict{String,String}(
        out_name => "Rolling Pearson correlation (window=$window, min_obs=$min_obs, align=:$align) of $n1 and $n2")

    if d isa TimeSeriesData
        return _gr_build_ts_out(d, out_mat, String[out_name], Int[1], out_vdesc)
    else
        return _gr_build_panel_out(d, out_mat, String[out_name], Int[1], out_vdesc)
    end
end

# =============================================================================
# Public Cumulation Operator
# =============================================================================

function _gr_cumulate_series!(out_col::AbstractVector{T}, data::AbstractMatrix{T},
                              col::Int, order::Vector{Int}, op::Symbol,
                              skip_nan::Bool, strict::Bool, varname::String) where {T<:AbstractFloat}
    acc = op === :prod ? one(T) : zero(T)
    poisoned = false
    @inbounds for r in order
        v = data[r, col]
        if poisoned
            out_col[r] = T(NaN)
            continue
        end
        if !isfinite(v)
            if !skip_nan
                poisoned = true
            end
            out_col[r] = T(NaN)
            continue
        end
        if op === :sum
            acc += v
            out_col[r] = acc
        elseif op === :prod
            acc *= v
            out_col[r] = acc
        else  # :log_return: cumulative log(1 + r_t) using log1p for small-return precision
            if v <= -one(T)
                strict && throw(DataValidationError(
                    "cumulate_data(op=:log_return) requires values > -1; found $v in '$varname' at row $r."))
                if !skip_nan
                    poisoned = true
                end
                out_col[r] = T(NaN)
            else
                acc += log1p(v)
                out_col[r] = acc
            end
        end
    end
    return nothing
end

"""
    cumulate_data(d::Union{TimeSeriesData,PanelData}; op::Symbol=:sum,
                  vars=nothing, skip_nan::Bool=true, strict::Bool=false)

Compute cumulative sums, products, or log returns along the sorted time axis, resetting
cleanly at every entity boundary on [`PanelData`](@ref).

For `op === :log_return`, inputs are interpreted as simple net returns ``r_t > -1`` and
accumulated via ``\\sum_{s \\le t} \\log(1 + r_s)`` using `log1p`, satisfying
``\\exp(\\text{out}_t) = \\prod_{s \\le t} (1 + r_s)``.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input time-series or panel container.

# Keyword Arguments
- `op::Symbol=:sum`: cumulation operator in `(:sum, :prod, :log_return)`.
- `vars=nothing`: variable selector (`nothing`/`:` for all, single selector, or vector).
- `skip_nan::Bool=true`: if `true`, missing entries emit `NaN` in place without poisoning subsequent periods; if `false`, `NaN` propagates forward.
- `strict::Bool=false`: if `true` and `op === :log_return`, throw [`DataValidationError`](@ref) when a value is `<= -1`.

# Returns
- `TimeSeriesData{T}` or `PanelData{T}` with cumulated columns and `tcode` reset to `1`.

# Examples
```julia
ts = TimeSeriesData([0.02, -0.01, 0.03]; varname="r")
cr = cumulate_data(ts; op=:log_return)
```
"""
function cumulate_data(d::Union{TimeSeriesData{T},PanelData{T}};
                       op::Symbol=:sum, vars=nothing,
                       skip_nan::Bool=true, strict::Bool=false) where {T<:AbstractFloat}
    op in (:sum, :prod, :log_return) ||
        throw(ArgumentError("op must be one of (:sum, :prod, :log_return), got :$op"))
    col_idxs = _gr_resolve_vars(d, vars)
    n_sel = length(col_idxs)
    nr = nobs(d)
    out_mat = fill(T(NaN), nr, n_sel)

    if d isa TimeSeriesData
        coords, _ = _gr_ts_coords(d)
        order = issorted(coords) ? collect(1:nr) : sortperm(coords)
        for (jj, j) in enumerate(col_idxs)
            _gr_cumulate_series!(@view(out_mat[:, jj]), d.data, j, order, op,
                                 skip_nan, strict, d.varnames[j])
        end
    else
        coords, _ = _gr_panel_coords(d)
        grows = _gr_group_rows(d, coords)
        for rows in grows
            isempty(rows) && continue
            for (jj, j) in enumerate(col_idxs)
                _gr_cumulate_series!(@view(out_mat[:, jj]), d.data, j, rows, op,
                                     skip_nan, strict, d.varnames[j])
            end
        end
    end

    out_names = String[d.varnames[j] for j in col_idxs]
    out_tcodes = ones(Int, n_sel)
    out_vdesc = Dict{String,String}()
    for nm in out_names
        base_desc = get(d.vardesc, nm, "")
        tag = "Cumulative(:$op) of $nm"
        out_vdesc[nm] = isempty(base_desc) ? tag : "$tag ($base_desc)"
    end

    if d isa TimeSeriesData
        return _gr_build_ts_out(d, out_mat, out_names, out_tcodes, out_vdesc)
    else
        return _gr_build_panel_out(d, out_mat, out_names, out_tcodes, out_vdesc)
    end
end

# =============================================================================
# Public Ratio Operator
# =============================================================================

"""
    compute_ratio(d::AbstractMacroData, num, den; log_scale::Bool=false,
                  scale::Real=1.0, name::Union{Nothing,String}=nothing,
                  append::Bool=true, strict::Bool=false)

Compute the elementwise ratio `scale * (num / den)` (or `scale * log(num / den)` when
`log_scale=true`) across a [`TimeSeriesData`](@ref), [`PanelData`](@ref), or
[`CrossSectionData`](@ref) container.

Zero denominators (and non-positive ratios when `log_scale=true`) emit `NaN` by default,
or throw [`DataValidationError`](@ref) when `strict=true`.

# Arguments
- `d::AbstractMacroData`: input time-series, panel, or cross-section container.
- `num`, `den`: numerator and denominator column index, `Symbol`, or `String`.

# Keyword Arguments
- `log_scale::Bool=false`: if `true`, compute `scale * log(num / den)`.
- `scale::Real=1.0`: finite multiplicative scaling constant (e.g. `100.0` for shares in percent).
- `name::Union{Nothing,String}=nothing`: output column name (default `"\$(num)_to_\$(den)"` or `"log_\$(num)_to_\$(den)"`).
- `append::Bool=true`: if `true`, return a copy of `d` with the ratio column appended; if `false`, return a single-column container.
- `strict::Bool=false`: if `true`, throw [`DataValidationError`](@ref) on zero denominators or non-positive log ratios.

# Returns
- Same container type as `d` (`TimeSeriesData{T}`, `PanelData{T}`, or `CrossSectionData{T}`).

# Examples
```julia
cs = CrossSectionData([10.0 2.0; 15.0 5.0]; varnames=["debt", "gdp"])
cs_r = compute_ratio(cs, :debt, :gdp; scale=100.0, name="debt_pct_gdp")
```
"""
function compute_ratio(d::AbstractMacroData, num, den;
                       log_scale::Bool=false, scale::Real=1.0,
                       name::Union{Nothing,String}=nothing,
                       append::Bool=true, strict::Bool=false)
    (num isa Bool || den isa Bool) && throw(ArgumentError("Variable selector cannot be Bool"))
    isfinite(scale) || throw(ArgumentError("scale must be finite, got $scale"))
    c_num = _resolve_col_index(d, num)
    c_den = _resolve_col_index(d, den)
    T = eltype(d.data)
    nr = nobs(d)
    sc = T(scale)

    n_num = d.varnames[c_num]
    n_den = d.varnames[c_den]
    default_name = log_scale ? "log_$(n_num)_to_$(n_den)" : "$(n_num)_to_$(n_den)"
    out_name = name === nothing ? default_name : String(name)

    ratio_col = fill(T(NaN), nr)
    @inbounds for i in 1:nr
        nv = d.data[i, c_num]
        dv = d.data[i, c_den]
        (isfinite(nv) && isfinite(dv)) || continue
        if iszero(dv)
            strict && throw(DataValidationError(
                "compute_ratio encountered zero denominator in '$n_den' at row $i."))
            continue
        end
        r = nv / dv
        if log_scale
            if r <= zero(T)
                strict && throw(DataValidationError(
                    "compute_ratio(log_scale=true) encountered non-positive ratio ($r) at row $i."))
                continue
            end
            ratio_col[i] = sc * log(r)
        else
            ratio_col[i] = sc * r
        end
    end

    if append
        seen = Set{String}(d.varnames)
        _gr_check_unique!(seen, out_name)
        out_mat = hcat(d.data, ratio_col)
        out_names = vcat(d.varnames, out_name)
        out_vdesc = copy(d.vardesc)
    else
        out_mat = reshape(ratio_col, nr, 1)
        out_names = String[out_name]
        out_vdesc = Dict{String,String}()
    end

    ratio_desc = log_scale ?
        "$(Float64(scale)) * log($n_num / $n_den)" :
        "$(Float64(scale)) * ($n_num / $n_den)"
    out_vdesc[out_name] = ratio_desc

    if d isa TimeSeriesData{T}
        out_tcodes = append ? vcat(d.tcode, 1) : Int[1]
        return TimeSeriesData{T}(out_mat, out_names, d.frequency, out_tcodes,
                                 copy(d.time_index), d.T_obs, length(out_names),
                                 d.desc, out_vdesc, copy(d.source_refs), copy(d.dates))
    elseif d isa PanelData{T}
        out_tcodes = append ? vcat(d.tcode, 1) : Int[1]
        return PanelData{T}(out_mat, out_names, d.frequency, out_tcodes,
                            copy(d.group_id), copy(d.time_id),
                            d.cohort_id === nothing ? nothing : copy(d.cohort_id),
                            copy(d.group_names), d.n_groups, length(out_names),
                            d.T_obs, d.balanced, d.desc, out_vdesc,
                            copy(d.source_refs),
                            d.time_labels === nothing ? nothing : copy(d.time_labels))
    else
        cs = d::CrossSectionData{T}
        out_lbls = copy(cs.obs_labels)
        out_wts = cs.weights === nothing ? nothing : copy(cs.weights)
        return CrossSectionData{T}(out_mat, out_names, copy(cs.obs_id),
                                   cs.N_obs, length(out_names), cs.desc,
                                   out_vdesc, copy(cs.source_refs), out_lbls, out_wts)
    end
end
