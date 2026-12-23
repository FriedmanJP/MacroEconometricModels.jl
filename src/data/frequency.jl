# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Frequency conversion, econometric temporal disaggregation (Denton, Denton–Cholette,
Chow–Lin, Fernández, Litterman), mixed-frequency calendar alignment, and ragged-edge
utilities for `TimeSeriesData` and `PanelData` containers.
"""

# =============================================================================
# Calendar Hierarchy, Parsing & Stepping Helpers
# =============================================================================

@inline function _freq_rank(freq::Frequency)::Int
    freq == Daily      && return 1
    freq == Weekly     && return 2
    freq == Monthly    && return 3
    freq == Quarterly  && return 4
    freq == SemiAnnual && return 5
    freq == Yearly     && return 6
    return 0
end

@inline _is_ordered_freq(freq::Frequency)::Bool = _freq_rank(freq) > 0

function _disagg_factor(low::Frequency, high::Frequency)::Int
    low == Yearly     && high == SemiAnnual && return 2
    low == Yearly     && high == Quarterly  && return 4
    low == Yearly     && high == Monthly    && return 12
    low == SemiAnnual && high == Quarterly  && return 2
    low == SemiAnnual && high == Monthly    && return 6
    low == Quarterly  && high == Monthly    && return 3
    throw(ArgumentError(
        "Unsupported fixed-ratio frequency pair: $low <-> $high. " *
        "Supported pairs are Yearly<->SemiAnnual/Quarterly/Monthly, " *
        "SemiAnnual<->Quarterly/Monthly, and Quarterly<->Monthly."))
end

function _parse_period_date(x, freq::Frequency=Other)::Union{Nothing,Dates.Date}
    x isa Dates.Date && return x
    x isa Dates.DateTime && return Dates.Date(x)
    x isa Bool && return nothing
    if x isa Integer
        xi = Int(x)
        (freq == Yearly || (1000 <= xi <= 3000)) && return Dates.Date(xi, 1, 1)
        return nothing
    end
    if x isa Real
        xf = Float64(x)
        isfinite(xf) || return nothing
        if 1000.0 <= xf <= 3000.0
            return _parse_period_date(_format_date(xf, freq), freq)
        end
        return nothing
    end
    s = strip(string(x))
    isempty(s) && return nothing

    m_q = match(r"^(\d{4})(?:-?)Q([1-4])$"i, s)
    if m_q !== nothing
        yr = parse(Int, m_q.captures[1])
        q = parse(Int, m_q.captures[2])
        return Dates.Date(yr, 3 * (q - 1) + 1, 1)
    end
    m_h = match(r"^(\d{4})(?:-?)H([1-2])$"i, s)
    if m_h !== nothing
        yr = parse(Int, m_h.captures[1])
        h = parse(Int, m_h.captures[2])
        return Dates.Date(yr, 6 * (h - 1) + 1, 1)
    end
    m_ym = match(r"^(\d{4})(?:-|M)(\d{2})$"i, s)
    if m_ym !== nothing
        yr = parse(Int, m_ym.captures[1])
        mo = parse(Int, m_ym.captures[2])
        1 <= mo <= 12 && return Dates.Date(yr, mo, 1)
    end
    m_y = match(r"^(\d{4})$", s)
    if m_y !== nothing
        return Dates.Date(parse(Int, m_y.captures[1]), 1, 1)
    end
    dt_iso = tryparse(Dates.Date, s)
    dt_iso !== nothing && return dt_iso
    parts = split(s, '/')
    if length(parts) == 3
        mo = tryparse(Int, parts[1])
        dy = tryparse(Int, parts[2])
        yr = tryparse(Int, parts[3])
        if mo !== nothing && dy !== nothing && yr !== nothing && 1 <= mo <= 12 && 1 <= dy <= 31
            return tryparse(Dates.Date, Printf.@sprintf("%04d-%02d-%02d", yr, mo, dy))
        end
    end
    return nothing
end

function _bucket_ordinal(dt::Dates.Date, freq::Frequency)::Int
    if freq == Yearly
        return Dates.year(dt)
    elseif freq == SemiAnnual
        return Dates.year(dt) * 2 + (cld(Dates.month(dt), 6) - 1)
    elseif freq == Quarterly
        return Dates.year(dt) * 4 + (cld(Dates.month(dt), 3) - 1)
    elseif freq == Monthly
        return Dates.year(dt) * 12 + (Dates.month(dt) - 1)
    elseif freq == Weekly
        mon = Dates.firstdayofweek(dt)
        return div(Dates.days(mon) - 1, 7)
    else
        return Dates.days(dt)
    end
end

function _ordinal_to_date(ord::Int, freq::Frequency)::Dates.Date
    if freq == Yearly
        return Dates.Date(ord, 1, 1)
    elseif freq == SemiAnnual
        return Dates.Date(fld(ord, 2), mod(ord, 2) * 6 + 1, 1)
    elseif freq == Quarterly
        return Dates.Date(fld(ord, 4), mod(ord, 4) * 3 + 1, 1)
    elseif freq == Monthly
        return Dates.Date(fld(ord, 12), mod(ord, 12) + 1, 1)
    elseif freq == Weekly
        return Dates.Date(Dates.UTD(ord * 7 + 1))
    else
        return Dates.Date(Dates.UTD(ord))
    end
end

function _period_bounds(dt::Dates.Date, freq::Frequency)::Tuple{Dates.Date,Dates.Date}
    y = Dates.year(dt)
    m = Dates.month(dt)
    if freq == Yearly
        return (Dates.Date(y, 1, 1), Dates.Date(y, 12, 31))
    elseif freq == SemiAnnual
        h = cld(m, 6)
        m1 = 6 * (h - 1) + 1
        m2 = 6 * h
        return (Dates.Date(y, m1, 1), Dates.lastdayofmonth(Dates.Date(y, m2, 1)))
    elseif freq == Quarterly
        q = cld(m, 3)
        m1 = 3 * (q - 1) + 1
        m2 = 3 * q
        return (Dates.Date(y, m1, 1), Dates.lastdayofmonth(Dates.Date(y, m2, 1)))
    elseif freq == Monthly
        return (Dates.Date(y, m, 1), Dates.lastdayofmonth(Dates.Date(y, m, 1)))
    elseif freq == Weekly
        mon = Dates.firstdayofweek(dt)
        return (mon, mon + Dates.Day(6))
    else
        return (dt, dt)
    end
end

function _anchor_date_to_target(dt::Dates.Date, src_freq::Frequency,
                                tgt_freq::Frequency, anchor::Symbol)::Dates.Date
    sr = _freq_rank(src_freq)
    tr = _freq_rank(tgt_freq)
    if sr > tr
        d_start, d_end = _period_bounds(dt, src_freq)
        return anchor == :end ? d_end : d_start
    end
    return dt
end

function _count_weekdays(d1::Dates.Date, d2::Dates.Date)::Int
    n = 0
    d = d1
    while d <= d2
        Dates.dayofweek(d) <= 5 && (n += 1)
        d += Dates.Day(1)
    end
    return n
end

function _is_bucket_complete(bucket_dates::Vector{Dates.Date}, src_freq::Frequency,
                             tgt_freq::Frequency, has_weekends::Bool)::Bool
    isempty(bucket_dates) && return false
    d_start, d_end = _period_bounds(bucket_dates[1], tgt_freq)
    if src_freq in (Monthly, Quarterly, SemiAnnual)
        expected = _disagg_factor(tgt_freq, src_freq)
        ords = unique(_bucket_ordinal(d, src_freq) for d in bucket_dates)
        return length(ords) == expected
    elseif src_freq == Daily
        if has_weekends
            expected_days = Dates.value(d_end - d_start) + 1
            return length(unique(bucket_dates)) == expected_days
        else
            exp_bd = _count_weekdays(d_start, d_end)
            n_u = length(unique(bucket_dates))
            d_min = minimum(bucket_dates)
            d_max = maximum(bucket_dates)
            if tgt_freq == Weekly
                return n_u >= 4
            elseif tgt_freq == Monthly
                return Dates.value(d_min - d_start) <= 4 &&
                       Dates.value(d_end - d_max) <= 4 &&
                       n_u >= max(1, exp_bd - 3)
            elseif tgt_freq == Quarterly
                return Dates.value(d_min - d_start) <= 5 &&
                       Dates.value(d_end - d_max) <= 5 &&
                       n_u >= max(1, exp_bd - 8)
            elseif tgt_freq == SemiAnnual
                return Dates.value(d_min - d_start) <= 6 &&
                       Dates.value(d_end - d_max) <= 6 &&
                       n_u >= max(1, exp_bd - 14)
            else
                return Dates.value(d_min - d_start) <= 7 &&
                       Dates.value(d_end - d_max) <= 7 &&
                       n_u >= max(1, exp_bd - 20)
            end
        end
    elseif src_freq == Weekly
        n_w = length(unique(_bucket_ordinal(d, Weekly) for d in bucket_dates))
        d_min = minimum(bucket_dates)
        d_max = maximum(bucket_dates)
        if tgt_freq == Monthly
            return n_w >= 4 && Dates.value(d_min - d_start) <= 7 && Dates.value(d_end - d_max) <= 7
        elseif tgt_freq == Quarterly
            return n_w >= 12 && Dates.value(d_min - d_start) <= 7 && Dates.value(d_end - d_max) <= 7
        elseif tgt_freq == SemiAnnual
            return n_w >= 25 && Dates.value(d_min - d_start) <= 7 && Dates.value(d_end - d_max) <= 7
        else
            return n_w >= 50 && Dates.value(d_min - d_start) <= 7 && Dates.value(d_end - d_max) <= 7
        end
    end
    return false
end

function _infer_date_step(dates::AbstractVector{Dates.Date})::Dates.Period
    length(dates) < 2 && return Dates.Month(1)
    n_tail = min(length(dates), 16)
    deltas = Float64[]
    for k in (length(dates) - n_tail + 2):length(dates)
        dd = Dates.value(dates[k] - dates[k - 1])
        dd > 0 && push!(deltas, Float64(dd))
    end
    isempty(deltas) && return Dates.Month(1)
    med_d = median(deltas)
    med_d >= 350.0 && return Dates.Year(1)
    170.0 <= med_d <= 195.0 && return Dates.Month(6)
    80.0 <= med_d <= 100.0 && return Dates.Month(3)
    27.0 <= med_d <= 32.0 && return Dates.Month(1)
    6.0 <= med_d <= 8.0 && return Dates.Week(1)
    1.0 <= med_d <= 4.0 && return Dates.Day(1)
    return Dates.Day(max(1, round(Int, med_d)))
end

function _freq_step_period(freq::Frequency, dates::AbstractVector{Dates.Date})::Dates.Period
    freq == Yearly     && return Dates.Year(1)
    freq == SemiAnnual && return Dates.Month(6)
    freq == Quarterly  && return Dates.Month(3)
    freq == Monthly    && return Dates.Month(1)
    freq == Weekly     && return Dates.Week(1)
    freq == Daily      && return Dates.Day(1)
    return _infer_date_step(dates)
end

function _extrapolate_date_labels(hist_dates::_DateVector, horizon::Int,
                                  freq::Frequency)::_DateVector
    if hist_dates isa Vector{Dates.Date}
        last_d = hist_dates[end]
        step = _freq_step_period(freq, hist_dates)
        return Dates.Date[last_d + step * h for h in 1:horizon]
    elseif hist_dates isa Vector{Dates.DateTime}
        last_dt = hist_dates[end]
        d_only = Dates.Date[Dates.Date(x) for x in hist_dates]
        step = _freq_step_period(freq, d_only)
        return Dates.DateTime[last_dt + step * h for h in 1:horizon]
    end
    # Vector{String}
    last_s = strip(hist_dates[end])
    m_q = match(r"^(\d{4})(-?)Q([1-4])$"i, last_s)
    if m_q !== nothing
        yr, sep, q = parse(Int, m_q.captures[1]), m_q.captures[2], parse(Int, m_q.captures[3])
        return String[let tq = yr * 4 + (q - 1) + h
            "$(fld(tq, 4))$(sep)Q$(mod(tq, 4) + 1)"
        end for h in 1:horizon]
    end
    m_h = match(r"^(\d{4})(-?)H([1-2])$"i, last_s)
    if m_h !== nothing
        yr, sep, half = parse(Int, m_h.captures[1]), m_h.captures[2], parse(Int, m_h.captures[3])
        return String[let th = yr * 2 + (half - 1) + h
            "$(fld(th, 2))$(sep)H$(mod(th, 2) + 1)"
        end for h in 1:horizon]
    end
    m_ymd = match(r"^(\d{4})-(\d{2})-(\d{2})$", last_s)
    if m_ymd !== nothing
        dt = tryparse(Dates.Date, last_s)
        if dt !== nothing
            parsed = Dates.Date[]
            n_tail = min(length(hist_dates), 16)
            for k in (length(hist_dates) - n_tail + 1):length(hist_dates)
                dk = tryparse(Dates.Date, strip(hist_dates[k]))
                dk !== nothing && push!(parsed, dk)
            end
            step = _freq_step_period(freq, parsed)
            return String[Dates.format(dt + step * h, "yyyy-mm-dd") for h in 1:horizon]
        end
    end
    m_ym = match(r"^(\d{4})(-|M)(\d{2})$"i, last_s)
    if m_ym !== nothing
        yr, sep, mo = parse(Int, m_ym.captures[1]), m_ym.captures[2], parse(Int, m_ym.captures[3])
        return String[let tm = yr * 12 + (mo - 1) + h
            "$(fld(tm, 12))$(sep)$(lpad(mod(tm, 12) + 1, 2, '0'))"
        end for h in 1:horizon]
    end
    m_y = match(r"^(\d{4})$", last_s)
    if m_y !== nothing
        yr = parse(Int, m_y.captures[1])
        return String[string(yr + h) for h in 1:horizon]
    end
    return String["+$h" for h in 1:horizon]
end

function _resolve_freq_vars(d::TimeSeriesData, vars)::Vector{Int}
    vars === nothing && return collect(1:d.n_vars)
    if vars isa Union{Symbol,AbstractString} || (vars isa Integer && !(vars isa Bool))
        return Int[_resolve_col_index(d, vars)]
    end
    return collect(_resolve_col_indices(d, vars))
end

function _extract_parsed_dates(d::TimeSeriesData)::Union{Nothing,Vector{Dates.Date}}
    if !isempty(d.dates)
        out = Vector{Dates.Date}(undef, d.T_obs)
        for i in 1:d.T_obs
            p = _parse_period_date(d.dates[i], d.frequency)
            p === nothing && throw(DataValidationError(
                "Could not parse calendar date '$(d.dates[i])' at row $i"))
            out[i] = p
        end
        return out
    elseif d.frequency == Yearly && all(y -> 1000 <= y <= 3000, d.time_index)
        return Dates.Date[Dates.Date(y, 1, 1) for y in d.time_index]
    end
    return nothing
end

function _dedup_varnames!(used::Set{String}, raw_names::Vector{String},
                          rename_duplicates::Bool)::Vector{String}
    out = Vector{String}(undef, length(raw_names))
    for (i, nm) in enumerate(raw_names)
        if !(nm in used)
            out[i] = nm
            push!(used, nm)
        else
            rename_duplicates || throw(ArgumentError(
                "Duplicate variable name '$nm' during align_data"))
            k = 2
            cand = "$(nm)_$k"
            while cand in used
                k += 1
                cand = "$(nm)_$k"
            end
            out[i] = cand
            push!(used, cand)
        end
    end
    return out
end

function _normalize_agg_methods(varnames::Vector{String}, agg)::Vector{Symbol}
    valid = (:mean, :sum, :last, :first, :median, :min, :max)
    n = length(varnames)
    if agg isa Symbol
        agg in valid || throw(ArgumentError(
            "Unknown aggregation method :$agg. Choose from $valid."))
        return fill(agg, n)
    elseif agg isa AbstractVector{Symbol}
        length(agg) == n || throw(ArgumentError(
            "agg vector length ($(length(agg))) must match n_vars ($n)"))
        for s in agg
            s in valid || throw(ArgumentError(
                "Unknown aggregation method :$s. Choose from $valid."))
        end
        return Vector{Symbol}(agg)
    elseif agg isa AbstractDict
        name_to_idx = Dict(v => i for (i, v) in enumerate(varnames))
        out = fill(:mean, n)
        for (k, v) in agg
            ks = string(k)
            haskey(name_to_idx, ks) || throw(ArgumentError(
                "Unknown variable '$ks' in agg dictionary"))
            v isa Symbol && v in valid || throw(ArgumentError(
                "Unknown aggregation method :$v for '$ks'. Choose from $valid."))
            out[name_to_idx[ks]] = v
        end
        return out
    end
    throw(ArgumentError("Unsupported agg specification of type $(typeof(agg))"))
end

function _apply_agg_op(vals::Vector{T}, method::Symbol,
                       complete_only::Bool)::T where {T<:AbstractFloat}
    isempty(vals) && return T(NaN)
    if method == :first
        if complete_only
            return vals[1]
        end
        idx = findfirst(isfinite, vals)
        return idx === nothing ? T(NaN) : vals[idx]
    elseif method == :last
        if complete_only
            return vals[end]
        end
        idx = findlast(isfinite, vals)
        return idx === nothing ? T(NaN) : vals[idx]
    end
    if complete_only
        all(isfinite, vals) || return T(NaN)
        fv = vals
    else
        fv = T[v for v in vals if isfinite(v)]
        isempty(fv) && return T(NaN)
    end
    method == :mean   && return T(mean(fv))
    method == :sum    && return T(sum(fv))
    method == :median && return T(median(fv))
    method == :min    && return T(minimum(fv))
    method == :max    && return T(maximum(fv))
    return T(NaN)
end

# =============================================================================
# 1. Frequency Aggregation (TimeSeriesData & PanelData)
# =============================================================================

"""
    aggregate_frequency(d::Union{TimeSeriesData,PanelData}, target::Frequency;
                        agg=:mean, complete_only=true)

Aggregate a higher-frequency [`TimeSeriesData`](@ref) or [`PanelData`](@ref) container
to a lower calendar frequency `target`.

Supports `Daily` to `Weekly`/`Monthly`/`Quarterly`/`SemiAnnual`/`Yearly`, `Weekly` to
`Monthly`/`Quarterly`/`SemiAnnual`/`Yearly`, `Monthly` to `Quarterly`/`SemiAnnual`/`Yearly`,
`Quarterly` to `SemiAnnual`/`Yearly`, and `SemiAnnual` to `Yearly`. On `PanelData`,
aggregation is performed strictly within each entity and `cohort_id` is mapped to the
corresponding target-frequency period encoding.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: input container with an ordered calendar frequency.
- `target::Frequency`: target lower frequency (`Weekly`, `Monthly`, `Quarterly`, `SemiAnnual`, or `Yearly`).

# Keyword Arguments
- `agg::Union{Symbol,AbstractDict,AbstractVector{Symbol}}=:mean`: aggregation rule (`:mean`, `:sum`, `:last`, `:first`, `:median`, `:min`, `:max`), per-variable dictionary, or vector aligned with `varnames`.
- `complete_only::Bool=true`: when `true`, drop incomplete boundary buckets (for example trailing 1–2 months of a partial quarter) and propagate `NaN` inside complete buckets for `:mean`, `:sum`, `:median`, `:min`, and `:max`.

# Returns
- Aggregated [`TimeSeriesData`](@ref) or [`PanelData`](@ref) with `frequency == target`.

# Examples
```julia
q_data = aggregate_frequency(load_example(:fred_md), Quarterly; agg=:mean)
```
"""
function aggregate_frequency(d::TimeSeriesData{T}, target::Frequency;
                             agg::Union{Symbol,AbstractDict,AbstractVector{Symbol}}=:mean,
                             complete_only::Bool=true)::TimeSeriesData{T} where {T<:AbstractFloat}
    sr = _freq_rank(d.frequency)
    tr = _freq_rank(target)
    (sr > 0 && tr > 0) || throw(ArgumentError(
        "aggregate_frequency requires ordered calendar frequencies, got $(d.frequency) -> $target"))
    tr > sr || throw(ArgumentError(
        "Target frequency ($target) must be strictly lower than source frequency ($(d.frequency))"))
    methods = _normalize_agg_methods(d.varnames, agg)
    parsed_dates = _extract_parsed_dates(d)

    if parsed_dates !== nothing
        has_weekends = d.frequency == Daily && any(dt -> Dates.dayofweek(dt) >= 6, parsed_dates)
        buckets = Dict{Int,Vector{Int}}()
        for i in 1:d.T_obs
            ord = _bucket_ordinal(parsed_dates[i], target)
            push!(get!(buckets, ord, Int[]), i)
        end
        sorted_ords = sort!(collect(keys(buckets)))
        kept_ords = Int[]
        for ord in sorted_ords
            rows = buckets[ord]
            sort!(rows; by=r -> parsed_dates[r])
            if !complete_only || _is_bucket_complete(parsed_dates[rows], d.frequency, target, has_weekends)
                push!(kept_ords, ord)
            end
        end
        isempty(kept_ords) && throw(DataValidationError(
            "No complete $target buckets available when aggregating from $(d.frequency)"))
        n_out = length(kept_ords)
        mat = Matrix{T}(undef, n_out, d.n_vars)
        buf = T[]
        for (bi, ord) in enumerate(kept_ords)
            rows = buckets[ord]
            resize!(buf, length(rows))
            for j in 1:d.n_vars
                @inbounds for k in eachindex(rows)
                    buf[k] = d.data[rows[k], j]
                end
                mat[bi, j] = _apply_agg_op(buf, methods[j], complete_only)
            end
        end
        out_dates = Dates.Date[_ordinal_to_date(ord, target) for ord in kept_ords]
        ti = Int[ord - kept_ords[1] + 1 for ord in kept_ords]
        return TimeSeriesData{T}(mat, copy(d.varnames), target, copy(d.tcode), ti,
                                 n_out, d.n_vars, d.desc, copy(d.vardesc),
                                 copy(d.source_refs), out_dates)
    end

    # Undated fixed-ratio integer aggregation
    s = _disagg_factor(target, d.frequency)
    row_order = sortperm(d.time_index)
    t0 = d.time_index[row_order[1]]
    buckets_i = Dict{Int,Vector{Int}}()
    for r in row_order
        ord = fld(d.time_index[r] - t0, s) + 1
        push!(get!(buckets_i, ord, Int[]), r)
    end
    sorted_ords = sort!(collect(keys(buckets_i)))
    kept_ords = Int[]
    for ord in sorted_ords
        rows = buckets_i[ord]
        if !complete_only || length(unique(d.time_index[r] for r in rows)) == s
            push!(kept_ords, ord)
        end
    end
    isempty(kept_ords) && throw(DataValidationError(
        "No complete $target buckets available when aggregating from $(d.frequency)"))
    n_out = length(kept_ords)
    mat = Matrix{T}(undef, n_out, d.n_vars)
    buf = T[]
    for (bi, ord) in enumerate(kept_ords)
        rows = buckets_i[ord]
        resize!(buf, length(rows))
        for j in 1:d.n_vars
            @inbounds for k in eachindex(rows)
                buf[k] = d.data[rows[k], j]
            end
            mat[bi, j] = _apply_agg_op(buf, methods[j], complete_only)
        end
    end
    return TimeSeriesData{T}(mat, copy(d.varnames), target, copy(d.tcode),
                             Int[ord - kept_ords[1] + 1 for ord in kept_ords],
                             n_out, d.n_vars, d.desc, copy(d.vardesc),
                             copy(d.source_refs), String[])
end

function aggregate_frequency(d::PanelData{T}, target::Frequency;
                             agg::Union{Symbol,AbstractDict,AbstractVector{Symbol}}=:mean,
                             complete_only::Bool=true)::PanelData{T} where {T<:AbstractFloat}
    sr = _freq_rank(d.frequency)
    tr = _freq_rank(target)
    (sr > 0 && tr > 0) || throw(ArgumentError(
        "aggregate_frequency requires ordered calendar frequencies, got $(d.frequency) -> $target"))
    tr > sr || throw(ArgumentError(
        "Target frequency ($target) must be strictly lower than source frequency ($(d.frequency))"))
    methods = _normalize_agg_methods(d.varnames, agg)

    parsed_dates = if d.time_labels !== nothing
        out = Vector{Dates.Date}(undef, d.T_obs)
        for i in 1:d.T_obs
            p = _parse_period_date(d.time_labels[i], d.frequency)
            p === nothing && throw(DataValidationError(
                "Could not parse panel time label '$(d.time_labels[i])' at row $i"))
            out[i] = p
        end
        out
    elseif d.frequency == Yearly && all(y -> 1000 <= y <= 3000, d.time_id)
        Dates.Date[Dates.Date(y, 1, 1) for y in d.time_id]
    else
        nothing
    end

    out_rows = Vector{T}[]
    out_gids = Int[]
    out_tids = Int[]
    out_cids = d.cohort_id === nothing ? nothing : Int[]
    out_lbls = parsed_dates === nothing ? nothing : Dates.Date[]
    buf = T[]

    if parsed_dates !== nothing
        has_weekends = d.frequency == Daily && any(dt -> Dates.dayofweek(dt) >= 6, parsed_dates)
        # Precompute mapping from raw time_id to cohort bucket ordinal if cohort_id is used
        tid_to_ord = Dict{Int,Int}()
        if d.cohort_id !== nothing
            for i in 1:d.T_obs
                tid_to_ord[d.time_id[i]] = _bucket_ordinal(parsed_dates[i], target)
            end
        end
        for g in 1:d.n_groups
            g_rows = findall(==(g), d.group_id)
            isempty(g_rows) && continue
            c_ord = 0
            if d.cohort_id !== nothing
                cv = d.cohort_id[g_rows[1]]
                if cv != 0
                    c_ord = if haskey(tid_to_ord, cv)
                        tid_to_ord[cv]
                    else
                        pc = _parse_period_date(cv, d.frequency)
                        pc === nothing ? cv : _bucket_ordinal(pc, target)
                    end
                end
            end
            buckets = Dict{Int,Vector{Int}}()
            for r in g_rows
                ord = _bucket_ordinal(parsed_dates[r], target)
                push!(get!(buckets, ord, Int[]), r)
            end
            for ord in sort!(collect(keys(buckets)))
                rows = buckets[ord]
                sort!(rows; by=r -> parsed_dates[r])
                if !complete_only || _is_bucket_complete(parsed_dates[rows], d.frequency, target, has_weekends)
                    row_vals = Vector{T}(undef, d.n_vars)
                    resize!(buf, length(rows))
                    for j in 1:d.n_vars
                        @inbounds for k in eachindex(rows)
                            buf[k] = d.data[rows[k], j]
                        end
                        row_vals[j] = _apply_agg_op(buf, methods[j], complete_only)
                    end
                    push!(out_rows, row_vals)
                    push!(out_gids, g)
                    push!(out_tids, ord)
                    push!(out_lbls, _ordinal_to_date(ord, target))
                    out_cids !== nothing && push!(out_cids, c_ord)
                end
            end
        end
    else
        s = _disagg_factor(target, d.frequency)
        t0 = minimum(d.time_id)
        for g in 1:d.n_groups
            g_rows = findall(==(g), d.group_id)
            isempty(g_rows) && continue
            sort!(g_rows; by=r -> d.time_id[r])
            c_ord = 0
            if d.cohort_id !== nothing
                cv = d.cohort_id[g_rows[1]]
                c_ord = cv == 0 ? 0 : fld(cv - t0, s) + 1
            end
            buckets_i = Dict{Int,Vector{Int}}()
            for r in g_rows
                ord = fld(d.time_id[r] - t0, s) + 1
                push!(get!(buckets_i, ord, Int[]), r)
            end
            for ord in sort!(collect(keys(buckets_i)))
                rows = buckets_i[ord]
                if !complete_only || length(unique(d.time_id[r] for r in rows)) == s
                    row_vals = Vector{T}(undef, d.n_vars)
                    resize!(buf, length(rows))
                    for j in 1:d.n_vars
                        @inbounds for k in eachindex(rows)
                            buf[k] = d.data[rows[k], j]
                        end
                        row_vals[j] = _apply_agg_op(buf, methods[j], complete_only)
                    end
                    push!(out_rows, row_vals)
                    push!(out_gids, g)
                    push!(out_tids, ord)
                    out_cids !== nothing && push!(out_cids, c_ord)
                end
            end
        end
    end

    isempty(out_rows) && throw(DataValidationError(
        "No complete $target buckets available when aggregating panel from $(d.frequency)"))
    n_out = length(out_rows)
    mat = Matrix{T}(undef, n_out, d.n_vars)
    for i in 1:n_out
        mat[i, :] = out_rows[i]
    end
    kept_groups = sort!(unique(out_gids))
    n_groups_out = length(kept_groups)
    if n_groups_out < d.n_groups
        gid_map = Dict(g => i for (i, g) in enumerate(kept_groups))
        out_gids = Int[gid_map[g] for g in out_gids]
    end
    out_group_names = d.group_names[kept_groups]
    bal = _panel_is_balanced(out_gids, out_tids, n_groups_out)
    return PanelData{T}(mat, copy(d.varnames), target, copy(d.tcode),
                        out_gids, out_tids, out_cids, out_group_names,
                        n_groups_out, d.n_vars, n_out, bal, d.desc,
                        copy(d.vardesc), copy(d.source_refs), out_lbls)
end

# =============================================================================
# 2. Temporal Disaggregation (Denton, Denton-Cholette, Chow-Lin, Fernandez, Litterman)
# =============================================================================

function _build_aggregation_matrix(T_L::Int, T_H::Int, s::Int,
                                   conversion::Symbol)::Matrix{Float64}
    C = zeros(Float64, T_L, T_H)
    for i in 1:T_L
        c0 = (i - 1) * s + 1
        c1 = i * s
        if conversion == :sum
            @inbounds for c in c0:c1
                C[i, c] = 1.0
            end
        elseif conversion == :mean
            inv_s = 1.0 / s
            @inbounds for c in c0:c1
                C[i, c] = inv_s
            end
        elseif conversion == :first
            C[i, c0] = 1.0
        elseif conversion == :last
            C[i, c1] = 1.0
        end
    end
    return C
end

function _build_sparse_agg_matrix(T_L::Int, T_H::Int, s::Int,
                                  conversion::Symbol)::SparseMatrixCSC{Float64,Int}
    I_idx = Int[]
    J_idx = Int[]
    V_idx = Float64[]
    if conversion == :sum || conversion == :mean
        w = conversion == :sum ? 1.0 : 1.0 / s
        sizehint!(I_idx, T_L * s)
        sizehint!(J_idx, T_L * s)
        sizehint!(V_idx, T_L * s)
        for i in 1:T_L
            c0 = (i - 1) * s + 1
            for c in c0:(c0 + s - 1)
                push!(I_idx, i)
                push!(J_idx, c)
                push!(V_idx, w)
            end
        end
    elseif conversion == :first
        for i in 1:T_L
            push!(I_idx, i)
            push!(J_idx, (i - 1) * s + 1)
            push!(V_idx, 1.0)
        end
    else
        for i in 1:T_L
            push!(I_idx, i)
            push!(J_idx, i * s)
            push!(V_idx, 1.0)
        end
    end
    return sparse(I_idx, J_idx, V_idx, T_L, T_H)
end

function _build_diff_sparse(T_H::Int, cholette::Bool)::SparseMatrixCSC{Float64,Int}
    if cholette
        if T_H <= 1
            return spzeros(Float64, 0, T_H)
        end
        I_idx = Vector{Int}(undef, 2 * (T_H - 1))
        J_idx = Vector{Int}(undef, 2 * (T_H - 1))
        V_idx = Vector{Float64}(undef, 2 * (T_H - 1))
        k = 1
        for t in 1:(T_H - 1)
            I_idx[k] = t; J_idx[k] = t;     V_idx[k] = -1.0; k += 1
            I_idx[k] = t; J_idx[k] = t + 1; V_idx[k] =  1.0; k += 1
        end
        return sparse(I_idx, J_idx, V_idx, T_H - 1, T_H)
    else
        I_idx = Vector{Int}(undef, 2 * T_H - 1)
        J_idx = Vector{Int}(undef, 2 * T_H - 1)
        V_idx = Vector{Float64}(undef, 2 * T_H - 1)
        I_idx[1] = 1; J_idx[1] = 1; V_idx[1] = 1.0
        k = 2
        for t in 2:T_H
            I_idx[k] = t; J_idx[k] = t - 1; V_idx[k] = -1.0; k += 1
            I_idx[k] = t; J_idx[k] = t;     V_idx[k] =  1.0; k += 1
        end
        return sparse(I_idx, J_idx, V_idx, T_H, T_H)
    end
end

function _solve_denton_col(y_L::Vector{Float64}, p::Union{Nothing,Vector{Float64}},
                           C::SparseMatrixCSC{Float64,Int},
                           D::SparseMatrixCSC{Float64,Int},
                           cholette::Bool)::Vector{Float64}
    T_L, T_H = size(C)
    M = D' * D
    y_max = maximum(abs, y_L)
    sy = y_max > 0 ? y_max : 1.0
    y_s = y_L ./ sy

    if p === nothing
        # No indicator: benchmark is ones for Denton-Cholette (flat constant),
        # zeros for classical Denton (1971) which exhibits the t=1 initial jump.
        K = [M C'; C spzeros(Float64, T_L, T_L)]
        rhs = vcat(zeros(Float64, T_H), y_s)
        sol = K \ rhs
        return sol[1:T_H] .* sy
    end

    p_max = maximum(abs, p)
    p_max > 0 || throw(DataValidationError("Indicator series is identically zero for Denton disaggregation"))

    if all(>(0.0), p)
        if cholette
            # Proportional Denton-Cholette is invariant to positive rescaling of p
            p_s = p ./ p_max
            A = C * spdiagm(0 => p_s)
            K = [M A'; A spzeros(Float64, T_L, T_L)]
            rhs = vcat(zeros(Float64, T_H), y_s)
            r = (K \ rhs)[1:T_H]
            return (p_s .* r) .* sy
        else
            # Proportional Denton (1971): share scale sc so y_L == C*p recovers y_hat == p exactly
            sc = y_max > 0 ? y_max : p_max
            y_sc = y_L ./ sc
            p_sc = p ./ sc
            A = C * spdiagm(0 => p_sc)
            K = [M A'; A spzeros(Float64, T_L, T_L)]
            rhs = vcat(zeros(Float64, T_H), y_sc .- (C * p_sc))
            u = (K \ rhs)[1:T_H]
            return (p_sc .* (1.0 .+ u)) .* sc
        end
    else
        # Additive Denton / Denton-Cholette for zero/negative indicator values (shared scale sc)
        sc = max(y_max, p_max, 1.0)
        y_sc = y_L ./ sc
        p_sc = p ./ sc
        K = [M C'; C spzeros(Float64, T_L, T_L)]
        rhs = vcat(zeros(Float64, T_H), y_sc .- (C * p_sc))
        u = (K \ rhs)[1:T_H]
        return (p_sc .+ u) .* sc
    end
end

function _ar1_cov_matrix(T_H::Int, rho::Float64)::Matrix{Float64}
    Sigma = Matrix{Float64}(undef, T_H, T_H)
    pows = Vector{Float64}(undef, T_H)
    pows[1] = 1.0
    for k in 2:T_H
        pows[k] = pows[k - 1] * rho
    end
    @inbounds for j in 1:T_H, i in 1:T_H
        Sigma[i, j] = pows[abs(i - j) + 1]
    end
    return Sigma
end

function _rw_cov_matrix(T_H::Int)::Matrix{Float64}
    Sigma = Matrix{Float64}(undef, T_H, T_H)
    @inbounds for j in 1:T_H, i in 1:T_H
        Sigma[i, j] = Float64(min(i, j))
    end
    return Sigma
end

function _litterman_cov_matrix(T_H::Int, rho::Float64)::Matrix{Float64}
    # Lower triangular L = (H_rho * D)^{-1}: entry (i, j) = sum_{m=0}^{i-j} rho^m for i >= j
    L = zeros(Float64, T_H, T_H)
    csum = Vector{Float64}(undef, T_H)
    csum[1] = 1.0
    pk = 1.0
    for k in 2:T_H
        pk *= rho
        csum[k] = csum[k - 1] + pk
    end
    @inbounds for j in 1:T_H, i in j:T_H
        L[i, j] = csum[i - j + 1]
    end
    return L * L'
end

function _safe_cholesky_spd(A::Matrix{Float64})
    As = Symmetric(0.5 .* (A .+ A'))
    F = cholesky(As; check=false)
    issuccess(F) && return F
    scale = max(mean(abs, diag(As)), 1.0)
    jitter = 1e-12 * scale
    for _ in 1:8
        F = cholesky(Symmetric(Matrix(As) + jitter * I); check=false)
        issuccess(F) && return F
        jitter *= 10.0
    end
    throw(SingularSystemError("Temporal disaggregation covariance matrix is not positive definite"))
end

function _gls_disagg_eval(y_s::Vector{Float64}, X::Matrix{Float64}, X_L::Matrix{Float64},
                          C::Matrix{Float64}, Sigma_H::Matrix{Float64})
    T_L = length(y_s)
    V_L = C * Sigma_H * C'
    F = _safe_cholesky_spd(V_L)
    L = F.L
    w_y = L \ y_s
    w_X = L \ X_L
    beta = w_X \ w_y
    r_w = w_y .- w_X * beta
    Q = dot(r_w, r_w)
    logdet_V = 2.0 * sum(log, diag(L))
    sigma2 = max(Q / T_L, 1e-30)
    neg_ll = T_L * log(sigma2) + logdet_V
    return (neg_ll=neg_ll, beta=beta, Q=Q, F=F, V_L_inv_r=F \ (y_s .- X_L * beta))
end

function _solve_gls_disagg_col(y_L::Vector{Float64}, X::Matrix{Float64},
                               C::Matrix{Float64}, method::Symbol,
                               rho_in::Union{Nothing,Real})::Vector{Float64}
    T_L, T_H = size(C)
    k = size(X, 2)
    T_L >= k || throw(ArgumentError(
        "Number of low-frequency observations ($T_L) must be >= number of regressors ($k)"))
    y_max = maximum(abs, y_L)
    sy = y_max > 0 ? y_max : 1.0
    y_s = y_L ./ sy
    X_L = C * X

    if method == :fernandez
        Sigma_H = _rw_cov_matrix(T_H)
        ev = _gls_disagg_eval(y_s, X, X_L, C, Sigma_H)
        y_hat = X * ev.beta .+ Sigma_H * (C' * ev.V_L_inv_r)
        return y_hat .* sy
    end

    cov_fn = method == :chow_lin ? _ar1_cov_matrix : _litterman_cov_matrix
    rho_opt = if rho_in !== nothing
        rv = Float64(rho_in)
        (-1.0 < rv < 1.0) || throw(ArgumentError("rho must lie strictly in (-1, 1), got $rv"))
        rv
    else
        obj = r -> _gls_disagg_eval(y_s, X, X_L, C, cov_fn(T_H, r)).neg_ll
        grid = range(-0.95, 0.98; length=40)
        best_r = 0.0
        best_val = Inf
        best_i = 1
        for (idx, rg) in enumerate(grid)
            val = obj(rg)
            if val < best_val
                best_val = val
                best_r = rg
                best_i = idx
            end
        end
        # Check exact noiseless fit where any rho yields identical exact reconstruction
        ev_best = _gls_disagg_eval(y_s, X, X_L, C, cov_fn(T_H, best_r))
        if ev_best.Q <= 1e-24 * max(1.0, dot(y_s, y_s))
            best_r
        else
            lo = best_i == 1 ? -0.98 : grid[best_i - 1]
            hi = best_i == length(grid) ? 0.995 : grid[best_i + 1]
            res = Optim.optimize(obj, lo, hi, Optim.Brent())
            Optim.minimizer(res)
        end
    end

    Sigma_H = cov_fn(T_H, rho_opt)
    ev = _gls_disagg_eval(y_s, X, X_L, C, Sigma_H)
    y_hat = X * ev.beta .+ Sigma_H * (C' * ev.V_L_inv_r)
    return y_hat .* sy
end

# Align optional high-frequency indicator series to the low-frequency target window.
function _align_disagg_indicators(d_low::TimeSeriesData, indicators::TimeSeriesData,
                                  target::Frequency, s::Int)
    T_L = d_low.T_obs
    T_core = T_L * s
    if indicators.frequency != Other && indicators.frequency != target
        throw(ArgumentError(
            "indicators frequency ($(indicators.frequency)) must match target frequency ($target)"))
    end
    d_low_dates = _extract_parsed_dates(d_low)
    ind_dates = _extract_parsed_dates(indicators)

    if d_low_dates !== nothing && ind_dates !== nothing
        # Verify low-frequency periods are contiguous
        low_ords = [_bucket_ordinal(dt, d_low.frequency) for dt in d_low_dates]
        for i in 2:T_L
            low_ords[i] == low_ords[i - 1] + 1 || throw(DataValidationError(
                "d_low has non-contiguous calendar periods between rows $(i-1) and $i"))
        end
        # First high-frequency period inside d_low[1]
        d0_start, _ = _period_bounds(d_low_dates[1], d_low.frequency)
        start_ord = _bucket_ordinal(d0_start, target)
        ind_ords = [_bucket_ordinal(dt, target) for dt in ind_dates]
        start_idx = findfirst(==(start_ord), ind_ords)
        start_idx === nothing && throw(DataValidationError(
            "indicators do not cover initial high-frequency period $(_format_date(d0_start, target))"))
        T_H = indicators.T_obs - start_idx + 1
        T_H >= T_core || throw(DataValidationError(
            "indicators provide only $T_H periods from start; need at least $T_core to cover d_low"))
        for k in 2:T_H
            ind_ords[start_idx + k - 1] == ind_ords[start_idx + k - 2] + 1 ||
                throw(DataValidationError("indicators contain non-contiguous calendar periods"))
        end
        out_mat = Float64.(indicators.data[start_idx:end, :])
        out_dates = copy(indicators.dates[start_idx:end])
        return out_mat, out_dates, T_H
    end

    T_H = indicators.T_obs
    T_H >= T_core || throw(DataValidationError(
        "indicators have $T_H rows; need at least $T_core ($T_L × $s)"))
    out_dates = if d_low_dates !== nothing
        d0_start, _ = _period_bounds(d_low_dates[1], d_low.frequency)
        step = _freq_step_period(target, Dates.Date[])
        Dates.Date[d0_start + step * (k - 1) for k in 1:T_H]
    else
        String[]
    end
    return Float64.(indicators.data), out_dates, T_H
end

"""
    disaggregate_frequency(d_low::TimeSeriesData, target::Frequency;
                           indicators=nothing, method=:denton_cholette,
                           conversion=:sum, rho=nothing,
                           include_intercept=true) -> TimeSeriesData

Temporally disaggregate a low-frequency [`TimeSeriesData`](@ref) series to a higher
frequency `target` subject to exact linear temporal aggregation constraints
`C * y_high ≈ y_low`.

Supported fixed-ratio pairs are `Yearly` to `SemiAnnual`/`Quarterly`/`Monthly`,
`SemiAnnual` to `Quarterly`/`Monthly`, and `Quarterly` to `Monthly`. When `indicators`
extends beyond the final low-frequency observation, trailing high-frequency periods
are extrapolated automatically.

# Arguments
- `d_low::TimeSeriesData`: low-frequency input container (complete finite observations).
- `target::Frequency`: target higher frequency.

# Keyword Arguments
- `indicators::Union{TimeSeriesData,Nothing}=nothing`: optional high-frequency indicator container aligned with `target`.
- `method::Symbol=:denton_cholette`: disaggregation method (`:denton_cholette`, `:denton`, `:chow_lin`, `:fernandez`, or `:litterman`).
- `conversion::Symbol=:sum`: temporal aggregation constraint (`:sum`, `:mean`, `:last`, or `:first`).
- `rho::Union{Nothing,Real}=nothing`: optional AR(1) autocorrelation parameter in `(-1, 1)` for `:chow_lin` and `:litterman` (estimated by profiled Gaussian ML when `nothing`).
- `include_intercept::Bool=true`: include a constant regressor in `:chow_lin`, `:fernandez`, and `:litterman`.

# Returns
- High-frequency [`TimeSeriesData`](@ref) satisfying `C * y_high ≈ y_low` for every variable.

# References
- Chow, Gregory C., and An-loh Lin. 1971. "Best Linear Unbiased Interpolation, Distribution, and Extrapolation of Time Series by Related Series." *Review of Economics and Statistics* 53 (4): 372–375.
- Denton, Frank T. 1971. "Adjustment of Monthly or Quarterly Series to Annual Totals: An Approach Based on Quadratic Minimization." *Journal of the American Statistical Association* 66 (333): 99–102.
- Cholette, Pierre A. 1984. "Adjusting Sub-Annual Series to Yearly Benchmarks." *Survey Methodology* 10 (1): 35–49.
- Fernández, Roque B. 1981. "A Methodological Note on the Estimation of Time Series." *Review of Economics and Statistics* 63 (3): 471–476.
- Litterman, Robert B. 1983. "A Random Walk, Markov Model for the Distribution of Time Series." *Journal of Business & Economic Statistics* 1 (2): 169–173.
"""
function disaggregate_frequency(d_low::TimeSeriesData{T}, target::Frequency;
                                indicators::Union{TimeSeriesData,Nothing}=nothing,
                                method::Symbol=:denton_cholette,
                                conversion::Symbol=:sum,
                                rho::Union{Nothing,Real}=nothing,
                                include_intercept::Bool=true)::TimeSeriesData{T} where {T<:AbstractFloat}
    _is_ordered_freq(d_low.frequency) && _is_ordered_freq(target) || throw(ArgumentError(
        "disaggregate_frequency requires ordered calendar frequencies, got $(d_low.frequency) -> $target"))
    _freq_rank(target) < _freq_rank(d_low.frequency) || throw(ArgumentError(
        "Target frequency ($target) must be strictly higher than source frequency ($(d_low.frequency))"))
    s = _disagg_factor(d_low.frequency, target)
    valid_methods = (:denton_cholette, :denton, :chow_lin, :fernandez, :litterman)
    method in valid_methods || throw(ArgumentError(
        "Unknown disaggregation method :$method. Choose from $valid_methods."))
    valid_conv = (:sum, :mean, :last, :first)
    conversion in valid_conv || throw(ArgumentError(
        "Unknown conversion rule :$conversion. Choose from $valid_conv."))

    all(isfinite, d_low.data) || throw(DataValidationError(
        "d_low must contain only finite observations for disaggregate_frequency"))

    T_L = d_low.T_obs
    d_low_dates = _extract_parsed_dates(d_low)

    if indicators !== nothing
        X_ind, out_dates, T_H = _align_disagg_indicators(d_low, indicators, target, s)
        all(isfinite, X_ind) || throw(DataValidationError(
            "indicators must contain only finite observations over the disaggregation window"))
    else
        T_H = T_L * s
        X_ind = nothing
        out_dates = if d_low_dates !== nothing
            d0_start, _ = _period_bounds(d_low_dates[1], d_low.frequency)
            step = _freq_step_period(target, Dates.Date[])
            Dates.Date[d0_start + step * (k - 1) for k in 1:T_H]
        else
            String[]
        end
    end

    out_mat = Matrix{T}(undef, T_H, d_low.n_vars)

    if method == :denton_cholette || method == :denton
        cholette = method == :denton_cholette
        C_sp = _build_sparse_agg_matrix(T_L, T_H, s, conversion)
        D_sp = _build_diff_sparse(T_H, cholette)
        if X_ind !== nothing
            n_ind = size(X_ind, 2)
            (n_ind == 1 || n_ind == d_low.n_vars) || throw(ArgumentError(
                "For :$method, indicators must have either 1 column or match d_low.n_vars ($(d_low.n_vars)), got $n_ind"))
        end
        for j in 1:d_low.n_vars
            y_L = Float64.(d_low.data[:, j])
            p_j = X_ind === nothing ? nothing : (size(X_ind, 2) == 1 ? X_ind[:, 1] : X_ind[:, j])
            out_mat[:, j] = T.(_solve_denton_col(y_L, p_j, C_sp, D_sp, cholette))
        end
    else
        X_reg = if X_ind === nothing
            include_intercept || throw(ArgumentError(
                "method=:$method requires indicators when include_intercept=false"))
            ones(Float64, T_H, 1)
        elseif include_intercept
            hcat(ones(Float64, T_H, 1), X_ind)
        else
            X_ind
        end
        C_mat = _build_aggregation_matrix(T_L, T_H, s, conversion)
        for j in 1:d_low.n_vars
            y_L = Float64.(d_low.data[:, j])
            out_mat[:, j] = T.(_solve_gls_disagg_col(y_L, X_reg, C_mat, method, rho))
        end
    end

    return TimeSeriesData{T}(out_mat, copy(d_low.varnames), target, copy(d_low.tcode),
                             collect(1:T_H), T_H, d_low.n_vars, d_low.desc,
                             copy(d_low.vardesc), copy(d_low.source_refs), out_dates)
end

# =============================================================================
# 3. Calendar & Mixed-Frequency Alignment, merge, hcat & vcat
# =============================================================================

"""
    align_data(datasets::TimeSeriesData...; join=:outer, target_frequency=nothing,
               low_freq_anchor=:end, rename_duplicates=true) -> TimeSeriesData
    align_data(datasets::AbstractVector{<:TimeSeriesData}; kwargs...) -> TimeSeriesData

Align two or more [`TimeSeriesData`](@ref) containers onto a common calendar or integer
time grid. Supports same-frequency relational joins (`:outer`, `:inner`, `:left`, `:right`)
and mixed-frequency assembly (for example `Monthly` and `Quarterly` series placed on a
common monthly grid with `NaN` in non-release months).

# Arguments
- `datasets`: two or more [`TimeSeriesData`](@ref) containers (varargs or vector).

# Keyword Arguments
- `join::Symbol=:outer`: row join mode (`:outer`, `:inner`, `:left`, or `:right`).
- `target_frequency::Union{Nothing,Frequency}=nothing`: output frequency (defaults to the highest ordered frequency among inputs).
- `low_freq_anchor::Symbol=:end`: placement of lower-frequency observations inside higher-frequency periods (`:end` places quarterly releases in months 3/6/9/12; `:start` places them in months 1/4/7/10).
- `rename_duplicates::Bool=true`: disambiguate duplicate variable names with numeric suffixes (`_2`, `_3`, ...); when `false`, throw `ArgumentError`.

# Returns
- Aligned [`TimeSeriesData`](@ref) container ready for multivariate or mixed-frequency estimation.
"""
function align_data(datasets::AbstractVector{<:TimeSeriesData};
                    join::Symbol=:outer,
                    target_frequency::Union{Nothing,Frequency}=nothing,
                    low_freq_anchor::Symbol=:end,
                    rename_duplicates::Bool=true)
    isempty(datasets) && throw(ArgumentError("align_data requires at least one TimeSeriesData container"))
    join in (:outer, :inner, :left, :right) || throw(ArgumentError(
        "Unknown join mode :$join. Choose from (:outer, :inner, :left, :right)."))
    low_freq_anchor in (:end, :start) || throw(ArgumentError(
        "Unknown low_freq_anchor :$low_freq_anchor. Choose from (:end, :start)."))

    n_ds = length(datasets)
    if n_ds == 1
        d = datasets[1]
        tf = something(target_frequency, d.frequency)
        return TimeSeriesData{eltype(d.data)}(copy(d.data), copy(d.varnames), tf,
                                              copy(d.tcode), copy(d.time_index),
                                              d.T_obs, d.n_vars, d.desc,
                                              copy(d.vardesc), copy(d.source_refs),
                                              copy(d.dates))
    end

    parsed_list = [_extract_parsed_dates(d) for d in datasets]
    has_dates = [p !== nothing for p in parsed_list]
    if any(has_dates) && !all(has_dates)
        throw(ArgumentError("Cannot align dated and undated TimeSeriesData containers together"))
    end

    Tout = foldl(promote_type, (eltype(d.data) for d in datasets))
    used_names = Set{String}()
    out_varnames = String[]
    out_tcodes = Int[]
    out_vardesc = Dict{String,String}()
    out_refs = Symbol[]
    out_descs = String[]
    col_ranges = Vector{UnitRange{Int}}(undef, n_ds)
    c_pos = 1
    for (k, d) in enumerate(datasets)
        new_nms = _dedup_varnames!(used_names, d.varnames, rename_duplicates)
        append!(out_varnames, new_nms)
        append!(out_tcodes, d.tcode)
        for (old_n, new_n) in zip(d.varnames, new_nms)
            if haskey(d.vardesc, old_n)
                out_vardesc[new_n] = d.vardesc[old_n]
            end
        end
        for sr in d.source_refs
            sr in out_refs || push!(out_refs, sr)
        end
        !isempty(d.desc) && !(d.desc in out_descs) && push!(out_descs, d.desc)
        col_ranges[k] = c_pos:(c_pos + d.n_vars - 1)
        c_pos += d.n_vars
    end
    n_total_vars = length(out_varnames)
    out_desc = join_strings_nonempty(out_descs)

    if all(has_dates)
        freqs = [d.frequency for d in datasets]
        target_freq = if target_frequency !== nothing
            _is_ordered_freq(target_frequency) || throw(ArgumentError(
                "target_frequency must be an ordered calendar frequency, got $target_frequency"))
            target_frequency
        elseif all(_is_ordered_freq, freqs)
            ranks = [_freq_rank(f) for f in freqs]
            freqs[argmin(ranks)]
        elseif all(==(freqs[1]), freqs)
            freqs[1]
        else
            throw(ArgumentError(
                "Mixed frequencies require ordered calendar frequencies or explicit target_frequency"))
        end

        key_maps = Vector{Dict{Int,Int}}(undef, n_ds)
        for k in 1:n_ds
            d = datasets[k]
            pd = parsed_list[k]::Vector{Dates.Date}
            km = Dict{Int,Int}()
            same_or_higher = !_is_ordered_freq(d.frequency) || !_is_ordered_freq(target_freq) ||
                             _freq_rank(d.frequency) >= _freq_rank(target_freq)
            order = sortperm(pd)
            for r in order
                dt_use = if _is_ordered_freq(d.frequency) && _is_ordered_freq(target_freq)
                    _anchor_date_to_target(pd[r], d.frequency, target_freq, low_freq_anchor)
                else
                    pd[r]
                end
                ord = _is_ordered_freq(target_freq) ? _bucket_ordinal(dt_use, target_freq) : Dates.days(dt_use)
                if haskey(km, ord)
                    if same_or_higher
                        throw(DataValidationError(
                            "Duplicate aligned date '$(_format_date(dt_use, target_freq))' in dataset $k"))
                    end
                    # Aggregating finer series onto coarser target_frequency
                    if low_freq_anchor == :end
                        km[ord] = r
                    end
                else
                    km[ord] = r
                end
            end
            key_maps[k] = km
        end

        kept_ords = _resolve_join_keys(key_maps, join)
        isempty(kept_ords) && throw(DataValidationError(
            "align_data with join=:$join produced 0 overlapping periods"))
        T_out = length(kept_ords)
        mat = fill(Tout(NaN), T_out, n_total_vars)
        for k in 1:n_ds
            km = key_maps[k]
            dk = datasets[k]
            cr = col_ranges[k]
            for (ti, ord) in enumerate(kept_ords)
                r = get(km, ord, 0)
                if r > 0
                    @inbounds mat[ti, cr] .= Tout.(view(dk.data, r, :))
                end
            end
        end
        out_dates = Dates.Date[_is_ordered_freq(target_freq) ?
                               _ordinal_to_date(ord, target_freq) :
                               Dates.Date(Dates.UTD(ord)) for ord in kept_ords]
        ti_out = _is_ordered_freq(target_freq) ? Int[ord - kept_ords[1] + 1 for ord in kept_ords] : collect(1:T_out)
        return TimeSeriesData{Tout}(mat, out_varnames, target_freq, out_tcodes, ti_out,
                                    T_out, n_total_vars, out_desc, out_vardesc,
                                    out_refs, out_dates)
    end

    # Undated integer time_index join
    freqs = [d.frequency for d in datasets]
    all(==(freqs[1]), freqs) || throw(ArgumentError(
        "Mixed-frequency align_data requires calendar dates on all inputs"))
    target_freq = something(target_frequency, freqs[1])
    key_maps_i = Vector{Dict{Int,Int}}(undef, n_ds)
    for k in 1:n_ds
        d = datasets[k]
        km = Dict{Int,Int}()
        for r in 1:d.T_obs
            t_val = d.time_index[r]
            haskey(km, t_val) && throw(DataValidationError(
                "Duplicate time_index $t_val in dataset $k"))
            km[t_val] = r
        end
        key_maps_i[k] = km
    end
    kept_keys = _resolve_join_keys(key_maps_i, join)
    isempty(kept_keys) && throw(DataValidationError(
        "align_data with join=:$join produced 0 overlapping periods"))
    T_out = length(kept_keys)
    mat = fill(Tout(NaN), T_out, n_total_vars)
    for k in 1:n_ds
        km = key_maps_i[k]
        dk = datasets[k]
        cr = col_ranges[k]
        for (ti, key) in enumerate(kept_keys)
            r = get(km, key, 0)
            if r > 0
                @inbounds mat[ti, cr] .= Tout.(view(dk.data, r, :))
            end
        end
    end
    return TimeSeriesData{Tout}(mat, out_varnames, target_freq, out_tcodes, kept_keys,
                                T_out, n_total_vars, out_desc, out_vardesc,
                                out_refs, String[])
end

@inline function join_strings_nonempty(parts::Vector{String})::String
    isempty(parts) && return ""
    length(parts) == 1 && return parts[1]
    return Base.join(parts, " | ")
end

function _resolve_join_keys(key_maps::Vector{Dict{Int,Int}}, join_mode::Symbol)::Vector{Int}
    if join_mode == :outer
        u = Set{Int}()
        for km in key_maps
            union!(u, keys(km))
        end
        return sort!(collect(u))
    elseif join_mode == :inner
        inter = Set{Int}(keys(key_maps[1]))
        for k in 2:length(key_maps)
            intersect!(inter, keys(key_maps[k]))
        end
        return sort!(collect(inter))
    elseif join_mode == :left
        return sort!(collect(keys(key_maps[1])))
    else
        return sort!(collect(keys(key_maps[end])))
    end
end

function align_data(d1::TimeSeriesData, rest::TimeSeriesData...; kwargs...)
    return align_data(TimeSeriesData[d1, rest...]; kwargs...)
end

"""
    merge(d1::TimeSeriesData, d2::TimeSeriesData, rest::TimeSeriesData...; kwargs...) -> TimeSeriesData

Align and merge two or more [`TimeSeriesData`](@ref) containers by forwarding to
[`align_data`](@ref).
"""
function Base.merge(d1::TimeSeriesData, d2::TimeSeriesData, rest::TimeSeriesData...; kwargs...)
    return align_data(TimeSeriesData[d1, d2, rest...]; kwargs...)
end

"""
    hcat(d1::TimeSeriesData, rest::TimeSeriesData...) -> TimeSeriesData

Horizontally concatenate [`TimeSeriesData`](@ref) containers on their common inner
calendar or integer time index via `align_data(...; join=:inner)`.
"""
function Base.hcat(d1::TimeSeriesData, rest::TimeSeriesData...)
    return align_data(TimeSeriesData[d1, rest...]; join=:inner)
end

"""
    vcat(d1::TimeSeriesData, rest::TimeSeriesData...) -> TimeSeriesData

Chronologically stack [`TimeSeriesData`](@ref) containers sharing identical `varnames`
and `frequency`. Rejects overlapping duplicate dates when dated inputs are supplied.
"""
function Base.vcat(d1::TimeSeriesData, rest::TimeSeriesData...)
    datasets = TimeSeriesData[d1, rest...]
    n_ds = length(datasets)
    if n_ds == 1
        return TimeSeriesData{eltype(d1.data)}(copy(d1.data), copy(d1.varnames), d1.frequency,
                                              copy(d1.tcode), copy(d1.time_index),
                                              d1.T_obs, d1.n_vars, d1.desc,
                                              copy(d1.vardesc), copy(d1.source_refs),
                                              copy(d1.dates))
    end
    ref_vars = d1.varnames
    ref_freq = d1.frequency
    for k in 2:n_ds
        dk = datasets[k]
        dk.varnames == ref_vars || throw(ArgumentError(
            "vcat requires matching varnames; dataset 1 has $ref_vars, dataset $k has $(dk.varnames)"))
        dk.frequency == ref_freq || throw(ArgumentError(
            "vcat requires matching frequency; dataset 1 has $ref_freq, dataset $k has $(dk.frequency)"))
    end

    parsed_list = [_extract_parsed_dates(d) for d in datasets]
    has_dates = [p !== nothing for p in parsed_list]
    if any(has_dates) && !all(has_dates)
        throw(ArgumentError("Cannot vcat dated and undated TimeSeriesData containers together"))
    end

    Tout = foldl(promote_type, (eltype(d.data) for d in datasets))
    T_total = sum(d.T_obs for d in datasets)
    mat_raw = Matrix{Tout}(undef, T_total, d1.n_vars)
    out_refs = Symbol[]
    row_pos = 1
    for d in datasets
        r_end = row_pos + d.T_obs - 1
        mat_raw[row_pos:r_end, :] .= Tout.(d.data)
        row_pos = r_end + 1
        for sr in d.source_refs
            sr in out_refs || push!(out_refs, sr)
        end
    end

    if all(has_dates)
        all_pd = Dates.Date[]
        for p in parsed_list
            append!(all_pd, p::Vector{Dates.Date})
        end
        seen = Set{Dates.Date}()
        for dt in all_pd
            dt in seen && throw(DataValidationError(
                "vcat encountered overlapping duplicate date '$(_format_date(dt, ref_freq))'"))
            push!(seen, dt)
        end
        ord = sortperm(all_pd)
        sorted_pd = all_pd[ord]
        mat_sorted = mat_raw[ord, :]
        ti_out = if _is_ordered_freq(ref_freq)
            ords = Int[_bucket_ordinal(dt, ref_freq) for dt in sorted_pd]
            Int[o - ords[1] + 1 for o in ords]
        else
            collect(1:T_total)
        end
        return TimeSeriesData{Tout}(mat_sorted, copy(ref_vars), ref_freq, copy(d1.tcode),
                                    ti_out, T_total, d1.n_vars, d1.desc,
                                    copy(d1.vardesc), out_refs, sorted_pd)
    end

    # Undated stacking: preserve non-overlapping strictly ordered time_index, else renumber 1:T_total
    all_ti = Int[]
    for d in datasets
        append!(all_ti, d.time_index)
    end
    if length(unique(all_ti)) == T_total
        ord = sortperm(all_ti)
        return TimeSeriesData{Tout}(mat_raw[ord, :], copy(ref_vars), ref_freq, copy(d1.tcode),
                                    all_ti[ord], T_total, d1.n_vars, d1.desc,
                                    copy(d1.vardesc), out_refs, String[])
    end
    return TimeSeriesData{Tout}(mat_raw, copy(ref_vars), ref_freq, copy(d1.tcode),
                                collect(1:T_total), T_total, d1.n_vars, d1.desc,
                                copy(d1.vardesc), out_refs, String[])
end

# =============================================================================
# 4. Ragged-Edge Diagnostics, Trimming, Balanced Core & Horizon Padding
# =============================================================================

function _longest_balanced_run(mat::AbstractMatrix, cols::AbstractVector{Int})::Tuple{Int,Int}
    T_obs = size(mat, 1)
    best_start = 0
    best_end = 0
    best_len = 0
    cur_start = 0
    for t in 1:T_obs
        ok = true
        @inbounds for j in cols
            if !isfinite(mat[t, j])
                ok = false
                break
            end
        end
        if ok
            if cur_start == 0
                cur_start = t
            end
            cur_len = t - cur_start + 1
            if cur_len > best_len
                best_len = cur_len
                best_start = cur_start
                best_end = t
            end
        else
            cur_start = 0
        end
    end
    return (best_start, best_end)
end

"""
    inspect_ragged_edge(d::TimeSeriesData{T}) -> RaggedEdgeSummary{T}

Compute per-variable sample availability, leading pre-inception missing counts,
interior gaps, trailing ragged-edge counts, observed percentage, and the longest
contiguous balanced core of a [`TimeSeriesData`](@ref) container.
"""
function inspect_ragged_edge(d::TimeSeriesData{T})::RaggedEdgeSummary{T} where {T<:AbstractFloat}
    T_obs = d.T_obs
    n_vars = d.n_vars
    dts = _ts_dates(d)

    first_obs = Vector{Int}(undef, n_vars)
    last_obs = Vector{Int}(undef, n_vars)
    first_dates = Vector{String}(undef, n_vars)
    last_dates = Vector{String}(undef, n_vars)
    n_leading = Vector{Int}(undef, n_vars)
    n_trailing = Vector{Int}(undef, n_vars)
    n_interior = Vector{Int}(undef, n_vars)
    pct_observed = Vector{T}(undef, n_vars)

    for j in 1:n_vars
        f = findfirst(t -> isfinite(d.data[t, j]), 1:T_obs)
        l = findlast(t -> isfinite(d.data[t, j]), 1:T_obs)
        if f === nothing || l === nothing
            first_obs[j] = 0
            last_obs[j] = 0
            first_dates[j] = ""
            last_dates[j] = ""
            n_leading[j] = T_obs
            n_trailing[j] = 0
            n_interior[j] = 0
            pct_observed[j] = zero(T)
        else
            first_obs[j] = f
            last_obs[j] = l
            first_dates[j] = dts === nothing ? "" : dts[f]
            last_dates[j] = dts === nothing ? "" : dts[l]
            n_leading[j] = f - 1
            n_trailing[j] = T_obs - l
            n_int = count(t -> !isfinite(d.data[t, j]), f:l)
            n_interior[j] = n_int
            n_fin = (l - f + 1) - n_int
            pct_observed[j] = T(100) * T(n_fin) / T(T_obs)
        end
    end

    b_start, b_end = _longest_balanced_run(d.data, 1:n_vars)
    return RaggedEdgeSummary{T}(copy(d.varnames), first_obs, last_obs,
                                first_dates, last_dates, n_leading,
                                n_trailing, n_interior, pct_observed,
                                b_start, b_end, T_obs, d.frequency)
end

function Base.show(io::IO, s::RaggedEdgeSummary)
    freq_str = s.frequency != Other ? " — $(s.frequency)" : ""
    n = length(s.varnames)
    println(io, "Ragged-Edge Summary$freq_str ($(s.T_obs) obs × $n vars)")
    if s.balanced_start > 0
        blen = s.balanced_end - s.balanced_start + 1
        println(io, "  Balanced core: rows $(s.balanced_start):$(s.balanced_end) ($blen obs)")
    else
        println(io, "  Balanced core: none")
    end
    data = Matrix{Any}(undef, n, 7)
    for i in 1:n
        data[i, 1] = s.varnames[i]
        data[i, 2] = !isempty(s.first_dates[i]) ? s.first_dates[i] : (s.first_obs[i] > 0 ? string(s.first_obs[i]) : "-")
        data[i, 3] = !isempty(s.last_dates[i]) ? s.last_dates[i] : (s.last_obs[i] > 0 ? string(s.last_obs[i]) : "-")
        data[i, 4] = s.n_leading[i]
        data[i, 5] = s.n_interior[i]
        data[i, 6] = s.n_trailing[i]
        data[i, 7] = _fmt(s.pct_observed[i]; digits=1) * "%"
    end
    _pretty_table(io, data;
        column_labels = ["Variable", "First", "Last", "Lead", "Interior", "Trail", "Obs %"],
        alignment = [:l, :r, :r, :r, :r, :r, :r])
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", s::RaggedEdgeSummary) = show(io, s)
report(s::RaggedEdgeSummary) = show(stdout, s)
report(io::IO, s::RaggedEdgeSummary) = show(io, s)

Tables.istable(::Type{<:RaggedEdgeSummary}) = true
Tables.columnaccess(::Type{<:RaggedEdgeSummary}) = true
Tables.rowaccess(::Type{<:RaggedEdgeSummary}) = true

function Tables.schema(::RaggedEdgeSummary{T}) where {T}
    return Tables.Schema(
        (:variable, :first_obs, :last_obs, :first_date, :last_date,
         :n_leading, :n_interior, :n_trailing, :pct_observed),
        (String, Int, Int, String, String, Int, Int, Int, T))
end

function Tables.columns(s::RaggedEdgeSummary)
    return (
        variable     = copy(s.varnames),
        first_obs    = copy(s.first_obs),
        last_obs     = copy(s.last_obs),
        first_date   = copy(s.first_dates),
        last_date    = copy(s.last_dates),
        n_leading    = copy(s.n_leading),
        n_interior   = copy(s.n_interior),
        n_trailing   = copy(s.n_trailing),
        pct_observed = copy(s.pct_observed),
    )
end

Tables.rows(s::RaggedEdgeSummary) = Tables.rows(Tables.columns(s))

"""
    trim_ragged_edge(d::TimeSeriesData{T}; mode=:balanced_core, vars=nothing) -> TimeSeriesData{T}

Trim leading and trailing ragged-edge missing rows from a [`TimeSeriesData`](@ref)
container while keeping interior observations and holes intact.

# Keyword Arguments
- `mode::Symbol=:balanced_core`: `:balanced_core` trims leading/trailing rows where any selected variable is non-finite; `:all_missing` trims only leading/trailing rows where all selected variables are non-finite.
- `vars=nothing`: subset of variables to check (defaults to all columns).
"""
function trim_ragged_edge(d::TimeSeriesData{T};
                          mode::Symbol=:balanced_core,
                          vars=nothing)::TimeSeriesData{T} where {T<:AbstractFloat}
    mode in (:all_missing, :balanced_core) || throw(ArgumentError(
        "Unknown trim_ragged_edge mode :$mode. Choose from (:all_missing, :balanced_core)."))
    cols = _resolve_freq_vars(d, vars)
    pred = if mode == :balanced_core
        t -> all(j -> isfinite(d.data[t, j]), cols)
    else
        t -> any(j -> isfinite(d.data[t, j]), cols)
    end
    r1 = findfirst(pred, 1:d.T_obs)
    r2 = findlast(pred, 1:d.T_obs)
    (r1 === nothing || r2 === nothing) && throw(DataValidationError(
        "trim_ragged_edge with mode=:$mode found no qualifying rows"))
    new_dates = isempty(d.dates) ? String[] : copy(d.dates[r1:r2])
    n_out = r2 - r1 + 1
    return TimeSeriesData{T}(copy(d.data[r1:r2, :]), copy(d.varnames), d.frequency,
                             copy(d.tcode), copy(d.time_index[r1:r2]), n_out, d.n_vars,
                             d.desc, copy(d.vardesc), copy(d.source_refs), new_dates)
end

"""
    extract_balanced(d::TimeSeriesData{T}; vars=nothing) -> TimeSeriesData{T}

Extract the longest contiguous subperiod in which all selected variables are finite.

# Keyword Arguments
- `vars=nothing`: subset of variables to require finite (defaults to all columns).
"""
function extract_balanced(d::TimeSeriesData{T};
                          vars=nothing)::TimeSeriesData{T} where {T<:AbstractFloat}
    cols = _resolve_freq_vars(d, vars)
    b1, b2 = _longest_balanced_run(d.data, cols)
    b1 == 0 && throw(DataValidationError(
        "extract_balanced found no row with all selected variables finite"))
    new_dates = isempty(d.dates) ? String[] : copy(d.dates[b1:b2])
    n_out = b2 - b1 + 1
    return TimeSeriesData{T}(copy(d.data[b1:b2, :]), copy(d.varnames), d.frequency,
                             copy(d.tcode), copy(d.time_index[b1:b2]), n_out, d.n_vars,
                             d.desc, copy(d.vardesc), copy(d.source_refs), new_dates)
end

"""
    pad_horizon(d::TimeSeriesData{T}, horizon::Int) -> TimeSeriesData{T}

Append `horizon` trailing `NaN` rows with frequency-aware extrapolated calendar dates
and extended integer `time_index`.

# Arguments
- `d::TimeSeriesData{T}`: input time-series container.
- `horizon::Int`: non-negative number of trailing forecast periods to append.

# Returns
- [`TimeSeriesData`](@ref) of length `nobs(d) + horizon` with copied historical values,
  trailing `NaN` rows, extended `time_index`, and extrapolated calendar `dates` (when dated).

# Throws
- `ArgumentError`: if `horizon < 0`.
"""
function pad_horizon(d::TimeSeriesData{T}, horizon::Int)::TimeSeriesData{T} where {T<:AbstractFloat}
    horizon >= 0 || throw(ArgumentError("horizon must be >= 0, got $horizon"))
    if horizon == 0
        return TimeSeriesData{T}(copy(d.data), copy(d.varnames), d.frequency,
                                 copy(d.tcode), copy(d.time_index), d.T_obs, d.n_vars,
                                 d.desc, copy(d.vardesc), copy(d.source_refs), copy(d.dates))
    end
    n_out = d.T_obs + horizon
    mat = fill(T(NaN), n_out, d.n_vars)
    mat[1:d.T_obs, :] .= d.data
    ti_last = d.time_index[end]
    new_ti = vcat(d.time_index, collect((ti_last + 1):(ti_last + horizon)))
    new_dates = if isempty(d.dates)
        String[]
    else
        ext = _extrapolate_date_labels(d.dates, horizon, d.frequency)
        vcat(d.dates, ext)
    end
    return TimeSeriesData{T}(mat, copy(d.varnames), d.frequency, copy(d.tcode),
                             new_ti, n_out, d.n_vars, d.desc, copy(d.vardesc),
                             copy(d.source_refs), new_dates)
end
