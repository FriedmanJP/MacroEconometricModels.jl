# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Data container ergonomics: cross-section labels and weights, inclusive calendar
interval windowing (`Pair` indexing without `Base.:(:)` piracy), `Base.view`,
side-effect-free `drop_missing`, `subset_data`, and immutable column operators
(`with_vars`, `keep_vars`, `drop_vars`, `rename_vars`).
"""

# =============================================================================
# CrossSectionData Observation Labels & Weights
# =============================================================================

"""
    obs_labels(d::CrossSectionData) -> Vector{String}

Return the string observation labels attached to `d` (empty if unlabelled).

# Arguments
- `d::CrossSectionData`: cross-sectional data container.

# Returns
- `Vector{String}`: observation labels of length `d.N_obs`, or an empty `String[]`.

# See Also
[`with_obs_labels`](@ref), [`obs_id`](@ref), [`with_weights`](@ref)
"""
obs_labels(d::CrossSectionData) = d.obs_labels

"""
    with_obs_labels(d::CrossSectionData{T}, labels::AbstractVector{<:AbstractString}) -> CrossSectionData{T}

Return a new [`CrossSectionData`](@ref) copying `d.data` and metadata with
observation labels replaced by `labels`. Passing an empty vector clears labels.

# Arguments
- `d::CrossSectionData{T}`: source cross-sectional container.
- `labels::AbstractVector{<:AbstractString}`: replacement labels of length `0` or `d.N_obs`.

# Returns
- `CrossSectionData{T}`: independent container copy with updated `obs_labels`.

# Throws
- `ArgumentError`: if `length(labels)` is neither `0` nor `d.N_obs`.

# See Also
[`obs_labels`](@ref), [`with_weights`](@ref)
"""
function with_obs_labels(d::CrossSectionData{T},
                         labels::AbstractVector{<:AbstractString}) where {T}
    lbls = String[String(s) for s in labels]
    (isempty(lbls) || length(lbls) == d.N_obs) ||
        throw(ArgumentError("obs_labels length ($(length(lbls))) must be 0 or match N_obs ($(d.N_obs))"))
    return CrossSectionData{T}(
        copy(d.data), copy(d.varnames), copy(d.obs_id), d.N_obs, d.n_vars,
        d.desc, copy(d.vardesc), copy(d.source_refs), lbls,
        d.weights === nothing ? nothing : copy(d.weights),
    )
end

"""
    with_weights(d::CrossSectionData{T}, weights::Union{Nothing,AbstractVector{<:Real}}) -> CrossSectionData{T}

Return a new [`CrossSectionData`](@ref) copying `d.data` and metadata with
sampling/survey weights replaced by `weights`. Pass `nothing` to remove weights.

# Arguments
- `d::CrossSectionData{T}`: source cross-sectional container.
- `weights::Union{Nothing,AbstractVector{<:Real}}`: non-negative finite weights of length `d.N_obs` with strictly positive sum, or `nothing`.

# Returns
- `CrossSectionData{T}`: independent container copy with updated `weights`.

# Throws
- `ArgumentError`: if `weights` is boolean or its length does not match `d.N_obs`.
- `DataValidationError`: if any weight is negative/non-finite or total weight is not positive.

# See Also
[`with_obs_labels`](@ref), [`obs_labels`](@ref)
"""
function with_weights(d::CrossSectionData{T},
                      weights::Union{Nothing,AbstractVector{<:Real}}) where {T}
    if weights !== nothing
        (eltype(weights) === Bool || any(x -> x isa Bool, weights)) &&
            throw(ArgumentError("weights must be numeric, not Bool"))
    end
    wts = weights === nothing ? nothing : T[T(x) for x in weights]
    return CrossSectionData{T}(
        copy(d.data), copy(d.varnames), copy(d.obs_id), d.N_obs, d.n_vars,
        d.desc, copy(d.vardesc), copy(d.source_refs), copy(d.obs_labels), wts,
    )
end

# =============================================================================
# Internal Container Rebuild & Selector Helpers
# =============================================================================

function _resolve_vars_arg(d::AbstractMacroData, ::Colon)
    return collect(1:d.n_vars)
end

function _resolve_vars_arg(d::AbstractMacroData, v::Bool)
    throw(ArgumentError("invalid column selector: $v of type Bool"))
end

function _resolve_vars_arg(d::AbstractMacroData, v::Union{Integer,Symbol,AbstractString})
    return Int[_resolve_col_index(d, v)]
end

function _resolve_vars_arg(d::AbstractMacroData, vs::AbstractVector)
    if vs isa AbstractVector{Bool}
        return _resolve_col_indices(d, vs)
    end
    isempty(vs) && throw(ArgumentError("vars must not be empty"))
    return Int[_resolve_col_index(d, v) for v in vs]
end

function _resolve_vars_arg(::AbstractMacroData, vs)
    throw(ArgumentError("Unsupported variable selector type: $(typeof(vs))"))
end

function _rebuild_with_cols(d::TimeSeriesData{T}, new_data::Matrix{T},
                            new_varnames::Vector{String},
                            new_tcode::Vector{Int},
                            new_vd::Dict{String,String}) where {T}
    return TimeSeriesData{T}(
        new_data, new_varnames, d.frequency, new_tcode, copy(d.time_index),
        d.T_obs, size(new_data, 2), d.desc, new_vd, copy(d.source_refs), copy(d.dates),
    )
end

function _rebuild_with_cols(d::PanelData{T}, new_data::Matrix{T},
                            new_varnames::Vector{String},
                            new_tcode::Vector{Int},
                            new_vd::Dict{String,String}) where {T}
    return PanelData{T}(
        new_data, new_varnames, d.frequency, new_tcode,
        copy(d.group_id), copy(d.time_id),
        d.cohort_id === nothing ? nothing : copy(d.cohort_id),
        copy(d.group_names), d.n_groups, size(new_data, 2), d.T_obs, d.balanced,
        d.desc, new_vd, copy(d.source_refs),
        d.time_labels === nothing ? nothing : copy(d.time_labels),
    )
end

function _rebuild_with_cols(d::CrossSectionData{T}, new_data::Matrix{T},
                            new_varnames::Vector{String},
                            ::Vector{Int},
                            new_vd::Dict{String,String}) where {T}
    return CrossSectionData{T}(
        new_data, new_varnames, copy(d.obs_id), d.N_obs, size(new_data, 2),
        d.desc, new_vd, copy(d.source_refs), copy(d.obs_labels),
        d.weights === nothing ? nothing : copy(d.weights),
    )
end

_container_tcode(d::TimeSeriesData) = d.tcode
_container_tcode(d::PanelData) = d.tcode
_container_tcode(d::CrossSectionData) = ones(Int, d.n_vars)

# =============================================================================
# Calendar Interval Windowing (Pair endpoints — zero Base.:(:) piracy)
# =============================================================================

const _PanelGroupSel = Union{
    Colon,
    Integer,
    Symbol,
    AbstractString,
    AbstractVector{Bool},
    AbstractVector{<:Integer},
    AbstractVector{<:Union{Symbol,AbstractString}},
}

function _calendar_span(x::Dates.Date)::Union{Tuple{Dates.Date,Dates.Date},Nothing}
    return (x, x)
end

function _calendar_span(x::Dates.DateTime)::Union{Tuple{Dates.Date,Dates.Date},Nothing}
    dt = Dates.Date(x)
    return (dt, dt)
end

function _calendar_span(x::AbstractString)::Union{Tuple{Dates.Date,Dates.Date},Nothing}
    s = strip(x)
    m = match(r"^(\d{4})-?[Qq]([1-4])$", s)
    if m !== nothing
        y = parse(Int, m.captures[1])
        q = parse(Int, m.captures[2])
        d0 = Dates.Date(y, 3 * q - 2, 1)
        d1 = Dates.lastdayofmonth(Dates.Date(y, 3 * q, 1))
        return (d0, d1)
    end
    m = match(r"^(\d{4})-?[Hh]([1-2])$", s)
    if m !== nothing
        y = parse(Int, m.captures[1])
        h = parse(Int, m.captures[2])
        d0 = Dates.Date(y, 6 * h - 5, 1)
        d1 = Dates.lastdayofmonth(Dates.Date(y, 6 * h, 1))
        return (d0, d1)
    end
    m = match(r"^(\d{4})[-Mm](\d{1,2})$", s)
    if m !== nothing
        y = parse(Int, m.captures[1])
        mo = parse(Int, m.captures[2])
        if 1 <= mo <= 12
            d0 = Dates.Date(y, mo, 1)
            return (d0, Dates.lastdayofmonth(d0))
        end
    end
    m = match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if m !== nothing
        y = parse(Int, m.captures[1])
        mo = parse(Int, m.captures[2])
        dy = parse(Int, m.captures[3])
        if 1 <= mo <= 12 && 1 <= dy <= Dates.daysinmonth(y, mo)
            dt = Dates.Date(y, mo, dy)
            return (dt, dt)
        end
    end
    m = match(r"^(\d{4})$", s)
    if m !== nothing
        y = parse(Int, m.captures[1])
        return (Dates.Date(y, 1, 1), Dates.Date(y, 12, 31))
    end
    if occursin(r"^\d{4}-\d{2}-\d{2}[T ]", s)
        dt = tryparse(Dates.DateTime, replace(s, ' ' => 'T'))
        dt !== nothing && return (Dates.Date(dt), Dates.Date(dt))
    end
    return nothing
end

function _validate_window_endpoint(ep)
    ep isa Bool && throw(ArgumentError("Boolean value is not a valid window endpoint"))
    (ep isa Integer || ep isa AbstractString || ep isa Dates.Date || ep isa Dates.DateTime) ||
        throw(ArgumentError("Unsupported window endpoint type: $(typeof(ep))"))
    return nothing
end

function _window_mask_from_dates(dts::_DateVector, freq::Frequency, window::Pair)::BitVector
    a, b = window.first, window.second
    _validate_window_endpoint(a)
    _validate_window_endpoint(b)
    n = length(dts)
    n == 0 && throw(ArgumentError("No dates set. Use `with_dates` or `set_dates!` first."))

    # Exact DateTime comparison preserves sub-day precision when both sides are DateTime
    if dts isa Vector{Dates.DateTime} && a isa Dates.DateTime && b isa Dates.DateTime
        a <= b || throw(ArgumentError("Window start ($a) must not exceed window end ($b)"))
        mask = BitVector(undef, n)
        @inbounds for i in 1:n
            mask[i] = a <= dts[i] <= b
        end
        return mask
    end

    if (a isa AbstractString || a isa Dates.Date || a isa Dates.DateTime) &&
       (b isa AbstractString || b isa Dates.Date || b isa Dates.DateTime)
        sa = _calendar_span(a)
        sb = _calendar_span(b)
        if sa !== nothing && sb !== nothing
            lo = sa[1]
            hi = sb[2]
            lo <= hi || throw(ArgumentError("Window start ($a) must not exceed window end ($b)"))
            mask = falses(n)
            parsed_any = false
            @inbounds for i in 1:n
                sr = _calendar_span(dts[i])
                if sr !== nothing
                    parsed_any = true
                    mask[i] = lo <= sr[1] <= hi
                end
            end
            if parsed_any
                return mask
            end
        end
        # Fallback for opaque non-calendar string labels present verbatim
        idx_lo = _find_date_index(dts, a, freq)
        idx_hi = _find_date_index(dts, b, freq)
        (idx_lo === nothing || idx_hi === nothing) &&
            throw(ArgumentError("Window endpoints ($a => $b) could not be resolved against container dates"))
        idx_lo <= idx_hi || throw(ArgumentError("Window start ($a) must not exceed window end ($b)"))
        mask = falses(n)
        mask[idx_lo:idx_hi] .= true
        return mask
    end

    throw(ArgumentError("Incompatible window endpoint types: $(typeof(a)) => $(typeof(b))"))
end

function _window_mask_from_time_id(time_id::Vector{Int}, freq::Frequency, window::Pair)::BitVector
    a, b = window.first, window.second
    _validate_window_endpoint(a)
    _validate_window_endpoint(b)
    n = length(time_id)

    if a isa Integer && b isa Integer
        lo, hi = Int(a), Int(b)
        lo <= hi || throw(ArgumentError("Window start ($lo) must not exceed window end ($hi)"))
        mask = BitVector(undef, n)
        @inbounds for i in 1:n
            mask[i] = lo <= time_id[i] <= hi
        end
        return mask
    end

    looks_like_years = !isempty(time_id) && (freq == Yearly || all(y -> 1000 <= y <= 3000, time_id))
    if looks_like_years &&
       (a isa AbstractString || a isa Dates.Date || a isa Dates.DateTime) &&
       (b isa AbstractString || b isa Dates.Date || b isa Dates.DateTime)
        sa = _calendar_span(a)
        sb = _calendar_span(b)
        if sa !== nothing && sb !== nothing
            lo, hi = sa[1], sb[2]
            lo <= hi || throw(ArgumentError("Window start ($a) must not exceed window end ($b)"))
            mask = BitVector(undef, n)
            @inbounds for i in 1:n
                y = time_id[i]
                mask[i] = lo <= Dates.Date(y, 1, 1) <= hi
            end
            return mask
        end
    end

    throw(ArgumentError("No dates set for non-integer window endpoints ($a => $b). Use `with_dates` or `set_dates!` first."))
end

function _resolve_window_rows(d::TimeSeriesData, window::Pair)::Vector{Int}
    a, b = window.first, window.second
    _validate_window_endpoint(a)
    _validate_window_endpoint(b)
    mask = if a isa Integer && b isa Integer
        _window_mask_from_time_id(d.time_index, d.frequency, window)
    elseif isempty(d.dates)
        _window_mask_from_time_id(d.time_index, d.frequency, window)
    else
        _window_mask_from_dates(d.dates, d.frequency, window)
    end
    idxs = findall(mask)
    isempty(idxs) && throw(ArgumentError("No observations found in window $a => $b"))
    return idxs
end

function _resolve_panel_window_mask(pd::PanelData, window::Pair)::BitVector
    a, b = window.first, window.second
    _validate_window_endpoint(a)
    _validate_window_endpoint(b)
    if a isa Integer && b isa Integer
        return _window_mask_from_time_id(pd.time_id, pd.frequency, window)
    elseif pd.time_labels !== nothing
        return _window_mask_from_dates(pd.time_labels, pd.frequency, window)
    else
        return _window_mask_from_time_id(pd.time_id, pd.frequency, window)
    end
end

function _resolve_panel_group_mask(pd::PanelData, ::Colon)::BitVector
    return trues(pd.n_groups)
end

function _resolve_panel_group_mask(pd::PanelData, g::Bool)
    throw(ArgumentError("invalid group index: $g of type Bool"))
end

function _resolve_panel_group_mask(pd::PanelData, g::Integer)::BitVector
    (1 <= g <= pd.n_groups) || throw(BoundsError(pd.group_names, Int(g)))
    mask = falses(pd.n_groups)
    mask[Int(g)] = true
    return mask
end

function _resolve_panel_group_mask(pd::PanelData, g::Union{Symbol,AbstractString})::BitVector
    gstr = String(g)
    idx = findfirst(==(gstr), pd.group_names)
    idx === nothing && throw(ArgumentError("Group '$gstr' not found. Available: $(pd.group_names)"))
    mask = falses(pd.n_groups)
    mask[idx] = true
    return mask
end

function _resolve_panel_group_mask(pd::PanelData, gs::AbstractVector{Bool})::BitVector
    length(gs) == pd.n_groups ||
        throw(ArgumentError("boolean group mask length ($(length(gs))) must match n_groups ($(pd.n_groups))"))
    any(gs) || throw(ArgumentError("No groups selected"))
    return BitVector(gs)
end

function _resolve_panel_group_mask(pd::PanelData, gs::AbstractVector{<:Integer})::BitVector
    isempty(gs) && throw(ArgumentError("No groups selected"))
    mask = falses(pd.n_groups)
    for g in gs
        (1 <= g <= pd.n_groups) || throw(BoundsError(pd.group_names, Int(g)))
        mask[Int(g)] = true
    end
    return mask
end

function _resolve_panel_group_mask(pd::PanelData,
                                   gs::AbstractVector{<:Union{Symbol,AbstractString}})::BitVector
    isempty(gs) && throw(ArgumentError("No groups selected"))
    mask = falses(pd.n_groups)
    for g in gs
        gstr = String(g)
        idx = findfirst(==(gstr), pd.group_names)
        idx === nothing && throw(ArgumentError("Group '$gstr' not found. Available: $(pd.group_names)"))
        mask[idx] = true
    end
    return mask
end

function _resolve_panel_window_rows(pd::PanelData, groups, window::Pair)::Vector{Int}
    gmask = _resolve_panel_group_mask(pd, groups)
    wmask = _resolve_panel_window_mask(pd, window)
    idxs = Int[]
    @inbounds for i in 1:pd.T_obs
        if gmask[pd.group_id[i]] && wmask[i]
            push!(idxs, i)
        end
    end
    isempty(idxs) && throw(ArgumentError("No observations found for selected groups in window $(window.first) => $(window.second)"))
    return idxs
end

"""
    Base.getindex(d::TimeSeriesData, window::Pair, cols=Colon())

Extract an inclusive calendar or `time_index` interval window from `d` using
`start => stop` syntax (e.g., `d["1985Q1" => "2019Q4", :]`), avoiding any
`Base.:(:)` piracy on strings.

# Arguments
- `d::TimeSeriesData`: source time-series container.
- `window::Pair`: inclusive `start => stop` endpoints (`AbstractString`, `Dates.Date`, `Dates.DateTime`, or integer `time_index`).
- `cols`: column selector (`:` by default, vector, or single column returning `Vector{T}`).

# Returns
- `TimeSeriesData{T}` for collection column selectors, or `Vector{T}` for a single column.

# Throws
- `ArgumentError`: if endpoints are invalid, inverted, unresolved, or yield zero rows.
"""
function Base.getindex(d::TimeSeriesData, window::Pair, cols::_TSColColl=Colon())
    row_idxs = _resolve_window_rows(d, window)
    return d[row_idxs, cols]
end

function Base.getindex(d::TimeSeriesData, window::Pair, col::_TSColScalar)
    row_idxs = _resolve_window_rows(d, window)
    return d[row_idxs, col]
end

"""
    Base.getindex(pd::PanelData, window::Pair, cols=Colon())
    Base.getindex(pd::PanelData, groups, window::Pair, cols=Colon())

Extract an inclusive calendar or `time_id` interval window from `pd`, optionally
restricted to selected `groups` (`:`, integer group ID, group name, or vector).

# Arguments
- `pd::PanelData`: source panel container.
- `groups`: entity selector (`:`, integer ID, `Symbol`/`String` name, or vector/boolean mask).
- `window::Pair`: inclusive `start => stop` endpoints (`AbstractString`, `Dates.Date`, `Dates.DateTime`, or integer `time_id`).
- `cols`: column selector (`:` by default, vector, or single column returning `Vector{T}`).

# Returns
- `PanelData{T}` (densely re-indexed groups with recomputed balance) for collection column selectors, or `Vector{T}` for a single column.

# Throws
- `ArgumentError`: if groups or window endpoints are invalid, inverted, or yield zero rows.
"""
function Base.getindex(pd::PanelData, window::Pair, cols::_TSColColl=Colon())
    row_idxs = _resolve_panel_window_rows(pd, Colon(), window)
    return pd[row_idxs, cols]
end

function Base.getindex(pd::PanelData, window::Pair, col::_TSColScalar)
    row_idxs = _resolve_panel_window_rows(pd, Colon(), window)
    return pd[row_idxs, col]
end

function Base.getindex(pd::PanelData, groups::_PanelGroupSel, window::Pair, cols::_TSColColl=Colon())
    row_idxs = _resolve_panel_window_rows(pd, groups, window)
    return pd[row_idxs, cols]
end

function Base.getindex(pd::PanelData, groups::_PanelGroupSel, window::Pair, col::_TSColScalar)
    row_idxs = _resolve_panel_window_rows(pd, groups, window)
    return pd[row_idxs, col]
end

# =============================================================================
# Base.view (Zero-Copy SubArray Views into d.data)
# =============================================================================

"""
    Base.view(d::AbstractMacroData, rows, cols=Colon())

Return a zero-copy `SubArray` view directly into `d.data` using container row
(including `Pair` calendar windows on time-series and panel containers) and
column selectors.

# Arguments
- `d::AbstractMacroData`: `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.
- `rows`: row selector (integer, vector, boolean mask, `:`, date label, or `Pair` window).
- `cols`: column selector (`:` by default, integer, `Symbol`, `String`, or vector).

# Returns
- `SubArray`: zero-copy view sharing storage with `d.data`.
"""
function Base.view(d::TimeSeriesData, rows::_TSRowColl, cols::_TSColColl=Colon())
    return @view d.data[_resolve_ts_row_indices(d, rows), _resolve_col_indices(d, cols)]
end

function Base.view(d::TimeSeriesData, rows::_TSRowColl, col::_TSColScalar)
    return @view d.data[_resolve_ts_row_indices(d, rows), _resolve_col_index(d, col)]
end

function Base.view(d::TimeSeriesData, row::_TSRowScalar, cols::_TSColColl=Colon())
    return @view d.data[_resolve_ts_row_index(d, row), _resolve_col_indices(d, cols)]
end

function Base.view(d::TimeSeriesData, row::_TSRowScalar, col::_TSColScalar)
    return @view d.data[_resolve_ts_row_index(d, row), _resolve_col_index(d, col)]
end

function Base.view(d::TimeSeriesData, window::Pair, cols::_TSColColl=Colon())
    return @view d.data[_resolve_window_rows(d, window), _resolve_col_indices(d, cols)]
end

function Base.view(d::TimeSeriesData, window::Pair, col::_TSColScalar)
    return @view d.data[_resolve_window_rows(d, window), _resolve_col_index(d, col)]
end

function Base.view(d::PanelData, rows::_PlainRowColl, cols::_TSColColl=Colon())
    return @view d.data[_resolve_plain_row_indices(d, rows), _resolve_col_indices(d, cols)]
end

function Base.view(d::PanelData, rows::_PlainRowColl, col::_TSColScalar)
    return @view d.data[_resolve_plain_row_indices(d, rows), _resolve_col_index(d, col)]
end

function Base.view(d::PanelData, row::_PlainRowScalar, cols::_TSColColl=Colon())
    return @view d.data[_resolve_plain_row_index(d, row), _resolve_col_indices(d, cols)]
end

function Base.view(d::PanelData, row::_PlainRowScalar, col::_TSColScalar)
    return @view d.data[_resolve_plain_row_index(d, row), _resolve_col_index(d, col)]
end

function Base.view(d::PanelData, window::Pair, cols::_TSColColl=Colon())
    return @view d.data[_resolve_panel_window_rows(d, Colon(), window), _resolve_col_indices(d, cols)]
end

function Base.view(d::PanelData, window::Pair, col::_TSColScalar)
    return @view d.data[_resolve_panel_window_rows(d, Colon(), window), _resolve_col_index(d, col)]
end

function Base.view(d::PanelData, groups::_PanelGroupSel, window::Pair, cols::_TSColColl=Colon())
    return @view d.data[_resolve_panel_window_rows(d, groups, window), _resolve_col_indices(d, cols)]
end

function Base.view(d::PanelData, groups::_PanelGroupSel, window::Pair, col::_TSColScalar)
    return @view d.data[_resolve_panel_window_rows(d, groups, window), _resolve_col_index(d, col)]
end

function Base.view(d::CrossSectionData, rows::_PlainRowColl, cols::_TSColColl=Colon())
    return @view d.data[_resolve_plain_row_indices(d, rows), _resolve_col_indices(d, cols)]
end

function Base.view(d::CrossSectionData, rows::_PlainRowColl, col::_TSColScalar)
    return @view d.data[_resolve_plain_row_indices(d, rows), _resolve_col_index(d, col)]
end

function Base.view(d::CrossSectionData, row::_PlainRowScalar, cols::_TSColColl=Colon())
    return @view d.data[_resolve_plain_row_index(d, row), _resolve_col_indices(d, cols)]
end

function Base.view(d::CrossSectionData, row::_PlainRowScalar, col::_TSColScalar)
    return @view d.data[_resolve_plain_row_index(d, row), _resolve_col_index(d, col)]
end

# =============================================================================
# Side-Effect-Free Row Filtering: drop_missing & subset_data
# =============================================================================

"""
    drop_missing(d::AbstractMacroData; vars=nothing) -> AbstractMacroData

Return a new container keeping only rows where all checked variables are finite
(`!isnan` and `isfinite`), preserving all container metadata (`dates`,
`time_index`, `group_names`, `cohort_id`, `time_labels`, `obs_labels`, `weights`)
and re-evaluating `balanced` on [`PanelData`](@ref).

# Arguments
- `d::AbstractMacroData`: source `TimeSeriesData`, `PanelData`, or `CrossSectionData`.

# Keyword Arguments
- `vars=nothing`: subset of variables to inspect (default: all variables). Accepts a column index, `Symbol`, `String`, or vector/mask of selectors.

# Returns
- Container of the same concrete type as `d` with complete rows only.

# Throws
- `DataValidationError`: if no complete rows remain.

# See Also
[`subset_data`](@ref), [`dropna`](@ref)
"""
function drop_missing(d::AbstractMacroData; vars=nothing)
    cidx = vars === nothing ? (1:d.n_vars) : _resolve_vars_arg(d, vars)
    nr = nobs(d)
    kept = Int[]
    @inbounds for i in 1:nr
        ok = true
        for j in cidx
            if !isfinite(d.data[i, j])
                ok = false
                break
            end
        end
        ok && push!(kept, i)
    end
    isempty(kept) && throw(DataValidationError("All rows contain missing or non-finite values — no data remaining"))
    return d[kept, :]
end

function _build_row_nt_spec(d::TimeSeriesData)
    vsyms = Symbol[Symbol(v) for v in d.varnames]
    used = Set(vsyms)
    add_date = !isempty(d.dates) && !(:date in used)
    add_date && push!(used, :date)
    add_ti = !(:time_index in used)
    keys_vec = copy(vsyms)
    add_date && push!(keys_vec, :date)
    add_ti && push!(keys_vec, :time_index)
    return Tuple(keys_vec), (add_date, add_ti)
end

function _build_row_nt_spec(d::PanelData)
    vsyms = Symbol[Symbol(v) for v in d.varnames]
    used = Set(vsyms)
    add_g = !(:group in used)
    add_g && push!(used, :group)
    add_t = !(:time in used)
    add_t && push!(used, :time)
    add_c = d.cohort_id !== nothing && !(:cohort in used)
    keys_vec = copy(vsyms)
    add_g && push!(keys_vec, :group)
    add_t && push!(keys_vec, :time)
    add_c && push!(keys_vec, :cohort)
    return Tuple(keys_vec), (add_g, add_t, add_c)
end

function _build_row_nt_spec(d::CrossSectionData)
    vsyms = Symbol[Symbol(v) for v in d.varnames]
    used = Set(vsyms)
    add_id = !(:obs_id in used)
    add_id && push!(used, :obs_id)
    add_lbl = !isempty(d.obs_labels) && !(:obs_label in used)
    add_lbl && push!(used, :obs_label)
    add_w = d.weights !== nothing && !(:weight in used)
    keys_vec = copy(vsyms)
    add_id && push!(keys_vec, :obs_id)
    add_lbl && push!(keys_vec, :obs_label)
    add_w && push!(keys_vec, :weight)
    return Tuple(keys_vec), (add_id, add_lbl, add_w)
end

function _eval_row_predicate(d::TimeSeriesData, pred::Function, ::Val{KS}, flags::Tuple{Bool,Bool}) where {KS}
    add_date, add_ti = flags
    nv = d.n_vars
    kept = Int[]
    @inbounds for i in 1:d.T_obs
        vvals = ntuple(j -> d.data[i, j], nv)
        extra = if add_date && add_ti
            (d.dates[i], d.time_index[i])
        elseif add_date
            (d.dates[i],)
        elseif add_ti
            (d.time_index[i],)
        else
            ()
        end
        nt = NamedTuple{KS}((vvals..., extra...))
        res = pred(nt)
        res isa Bool || throw(ArgumentError("Row predicate must return Bool, got $(typeof(res)) at row $i"))
        res && push!(kept, i)
    end
    return kept
end

function _eval_row_predicate(d::PanelData, pred::Function, ::Val{KS}, flags::Tuple{Bool,Bool,Bool}) where {KS}
    add_g, add_t, add_c = flags
    nv = d.n_vars
    kept = Int[]
    @inbounds for i in 1:d.T_obs
        vvals = ntuple(j -> d.data[i, j], nv)
        gval = add_g ? (d.group_names[d.group_id[i]],) : ()
        tval = add_t ? (d.time_labels === nothing ? d.time_id[i] : d.time_labels[i],) : ()
        cval = add_c ? (d.cohort_id[i],) : ()
        nt = NamedTuple{KS}((vvals..., gval..., tval..., cval...))
        res = pred(nt)
        res isa Bool || throw(ArgumentError("Row predicate must return Bool, got $(typeof(res)) at row $i"))
        res && push!(kept, i)
    end
    return kept
end

function _eval_row_predicate(d::CrossSectionData, pred::Function, ::Val{KS}, flags::Tuple{Bool,Bool,Bool}) where {KS}
    add_id, add_lbl, add_w = flags
    nv = d.n_vars
    kept = Int[]
    @inbounds for i in 1:d.N_obs
        vvals = ntuple(j -> d.data[i, j], nv)
        ival = add_id ? (d.obs_id[i],) : ()
        lval = add_lbl ? (d.obs_labels[i],) : ()
        wval = add_w ? (d.weights[i],) : ()
        nt = NamedTuple{KS}((vvals..., ival..., lval..., wval...))
        res = pred(nt)
        res isa Bool || throw(ArgumentError("Row predicate must return Bool, got $(typeof(res)) at row $i"))
        res && push!(kept, i)
    end
    return kept
end

"""
    subset_data(d::AbstractMacroData, pred_or_rows; vars=nothing) -> AbstractMacroData

Return a new container containing rows selected by `pred_or_rows` (boolean mask,
integer row indices, `Pair` calendar/time window on time-series and panel data,
or row predicate `fn(row::NamedTuple) -> Bool`) and optionally restricted to `vars`.
Preserves all container metadata without mutating `d`.

# Arguments
- `d::AbstractMacroData`: source container.
- `pred_or_rows`: `AbstractVector{Bool}`, `AbstractVector{<:Integer}`, `Pair`, or `Function`.

# Keyword Arguments
- `vars=nothing`: optional column subset selector (default: all variables).

# Returns
- Container of the same concrete type as `d`.

# Throws
- `ArgumentError`: if `pred_or_rows` is unsupported, yields zero rows, or returns a non-`Bool`.

# See Also
[`drop_missing`](@ref), [`keep_vars`](@ref), [`drop_vars`](@ref)
"""
function subset_data(d::AbstractMacroData, pred_or_rows; vars=nothing)
    row_idxs = if pred_or_rows isa AbstractVector{Bool}
        _resolve_plain_row_indices(d, pred_or_rows)
    elseif pred_or_rows isa AbstractVector{<:Integer}
        _resolve_plain_row_indices(d, pred_or_rows)
    elseif pred_or_rows isa Pair
        if d isa TimeSeriesData
            _resolve_window_rows(d, pred_or_rows)
        elseif d isa PanelData
            _resolve_panel_window_rows(d, Colon(), pred_or_rows)
        else
            throw(ArgumentError("Pair window subsetting is not supported on CrossSectionData"))
        end
    elseif pred_or_rows isa Function
        ks, flags = _build_row_nt_spec(d)
        idxs = _eval_row_predicate(d, pred_or_rows, Val(ks), flags)
        isempty(idxs) && throw(ArgumentError("Row predicate matched zero observations"))
        idxs
    else
        throw(ArgumentError("Unsupported subset selector type: $(typeof(pred_or_rows))"))
    end
    col_sel = vars === nothing ? Colon() : _resolve_vars_arg(d, vars)
    return d[row_idxs, col_sel]
end

# =============================================================================
# Immutable Column Operators: with_vars, keep_vars, drop_vars, rename_vars
# =============================================================================

function _materialize_new_col(d::AbstractMacroData, ::Type{T}, name::String, val) where {T}
    nr = nobs(d)
    if val isa AbstractVector
        length(val) == nr || throw(ArgumentError(
            "Column '$name' length ($(length(val))) must match nobs ($nr)"))
        out = Vector{T}(undef, nr)
        @inbounds for i in 1:nr
            x = val[i]
            if ismissing(x)
                out[i] = T(NaN)
            elseif x isa Bool
                out[i] = x ? one(T) : zero(T)
            elseif x isa Real
                out[i] = T(x)
            else
                throw(ArgumentError("Column '$name' must contain numeric or missing values, got $(typeof(x)) at row $i"))
            end
        end
        return out
    elseif val isa Function
        ks, flags = _build_row_nt_spec(d)
        return _eval_col_fn(d, T, name, val, Val(ks), flags)
    else
        throw(ArgumentError("Column '$name' value must be an AbstractVector or row Function, got $(typeof(val))"))
    end
end

function _eval_col_fn(d::TimeSeriesData, ::Type{T}, name::String, fn::Function, ::Val{KS}, flags::Tuple{Bool,Bool}) where {T,KS}
    add_date, add_ti = flags
    out = Vector{T}(undef, d.T_obs)
    @inbounds for i in 1:d.T_obs
        vvals = ntuple(j -> d.data[i, j], d.n_vars)
        extra = add_date && add_ti ? (d.dates[i], d.time_index[i]) :
                add_date ? (d.dates[i],) :
                add_ti ? (d.time_index[i],) : ()
        x = fn(NamedTuple{KS}((vvals..., extra...)))
        out[i] = ismissing(x) ? T(NaN) : x isa Bool ? (x ? one(T) : zero(T)) :
                 x isa Real ? T(x) :
                 throw(ArgumentError("Function for column '$name' must return Real or missing, got $(typeof(x))"))
    end
    return out
end

function _eval_col_fn(d::PanelData, ::Type{T}, name::String, fn::Function, ::Val{KS}, flags::Tuple{Bool,Bool,Bool}) where {T,KS}
    add_g, add_t, add_c = flags
    out = Vector{T}(undef, d.T_obs)
    @inbounds for i in 1:d.T_obs
        vvals = ntuple(j -> d.data[i, j], d.n_vars)
        gval = add_g ? (d.group_names[d.group_id[i]],) : ()
        tval = add_t ? (d.time_labels === nothing ? d.time_id[i] : d.time_labels[i],) : ()
        cval = add_c ? (d.cohort_id[i],) : ()
        x = fn(NamedTuple{KS}((vvals..., gval..., tval..., cval...)))
        out[i] = ismissing(x) ? T(NaN) : x isa Bool ? (x ? one(T) : zero(T)) :
                 x isa Real ? T(x) :
                 throw(ArgumentError("Function for column '$name' must return Real or missing, got $(typeof(x))"))
    end
    return out
end

function _eval_col_fn(d::CrossSectionData, ::Type{T}, name::String, fn::Function, ::Val{KS}, flags::Tuple{Bool,Bool,Bool}) where {T,KS}
    add_id, add_lbl, add_w = flags
    out = Vector{T}(undef, d.N_obs)
    @inbounds for i in 1:d.N_obs
        vvals = ntuple(j -> d.data[i, j], d.n_vars)
        ival = add_id ? (d.obs_id[i],) : ()
        lval = add_lbl ? (d.obs_labels[i],) : ()
        wval = add_w ? (d.weights[i],) : ()
        x = fn(NamedTuple{KS}((vvals..., ival..., lval..., wval...)))
        out[i] = ismissing(x) ? T(NaN) : x isa Bool ? (x ? one(T) : zero(T)) :
                 x isa Real ? T(x) :
                 throw(ArgumentError("Function for column '$name' must return Real or missing, got $(typeof(x))"))
    end
    return out
end

function _collect_new_var_pairs(args::Tuple)::Vector{Pair{String,Any}}
    out = Pair{String,Any}[]
    for arg in args
        if arg isa Pair
            arg.first isa Union{Symbol,AbstractString} ||
                throw(ArgumentError("Variable name must be Symbol or AbstractString, got $(typeof(arg.first))"))
            push!(out, String(arg.first) => arg.second)
        elseif arg isa NamedTuple
            for k in keys(arg)
                push!(out, String(k) => getfield(arg, k))
            end
        elseif arg isa AbstractDict
            for (k, v) in arg
                k isa Union{Symbol,AbstractString} ||
                    throw(ArgumentError("Variable name must be Symbol or AbstractString, got $(typeof(k))"))
                push!(out, String(k) => v)
            end
        else
            throw(ArgumentError("with_vars expects Pair, NamedTuple, or AbstractDict arguments, got $(typeof(arg))"))
        end
    end
    return out
end

"""
    with_vars(d::AbstractMacroData, pairs_or_nt...; vardesc=nothing) -> AbstractMacroData

Return a new container adding or replacing columns specified as `name => values`
pairs, `NamedTuple`s, or dictionaries, copying all underlying data and metadata.
Column values may be numeric vectors (with `missing` mapped to `NaN` and `Bool`
to `0`/`1`) or row callables `fn(row::NamedTuple) -> Real`.

# Arguments
- `d::AbstractMacroData`: source container.
- `pairs_or_nt...`: one or more `Pair`, `NamedTuple`, or `AbstractDict` column definitions.

# Keyword Arguments
- `vardesc::Union{Nothing,AbstractDict}=nothing`: optional per-variable descriptions to merge into the returned container's `vardesc`.

# Returns
- Independent container copy of the same concrete type as `d`.

# Throws
- `ArgumentError`: if a vector length does not match `nobs(d)` or an argument has an unsupported type.

# See Also
[`keep_vars`](@ref), [`drop_vars`](@ref), [`rename_vars`](@ref)
"""
function with_vars(d::AbstractMacroData, pairs_or_nt...;
                   vardesc::Union{Nothing,AbstractDict}=nothing)
    T = eltype(d.data)
    specs = _collect_new_var_pairs(pairs_or_nt)
    nr = nobs(d)
    new_names = copy(d.varnames)
    new_tc = copy(_container_tcode(d))
    new_vd = copy(d.vardesc)
    cols = Vector{Vector{T}}(undef, d.n_vars)
    @inbounds for j in 1:d.n_vars
        cols[j] = d.data[:, j]
    end
    name_pos = Dict{String,Int}(nm => j for (j, nm) in enumerate(new_names))
    dirty = false
    cur = d
    for (nm, val) in specs
        if val isa Function && dirty
            nc = length(cols)
            tmp_mat = Matrix{T}(undef, nr, nc)
            @inbounds for j in 1:nc
                copyto!(view(tmp_mat, :, j), cols[j])
            end
            cur = _rebuild_with_cols(d, tmp_mat, copy(new_names), copy(new_tc), copy(new_vd))
            dirty = false
        end
        vec_t = _materialize_new_col(cur, T, nm, val)
        if haskey(name_pos, nm)
            cols[name_pos[nm]] = vec_t
        else
            push!(new_names, nm)
            push!(new_tc, 1)
            push!(cols, vec_t)
            name_pos[nm] = length(new_names)
        end
        dirty = true
    end
    nc = length(cols)
    new_mat = Matrix{T}(undef, nr, nc)
    @inbounds for j in 1:nc
        copyto!(view(new_mat, :, j), cols[j])
    end
    if vardesc !== nothing
        for (k, v) in vardesc
            new_vd[String(k)] = String(v)
        end
    end
    return _rebuild_with_cols(d, new_mat, new_names, new_tc, new_vd)
end

"""
    keep_vars(d::AbstractMacroData, vars) -> AbstractMacroData

Return a new container retaining only the variables in `vars` (in the specified
order), preserving all row metadata without mutating `d`.

# Arguments
- `d::AbstractMacroData`: source container.
- `vars`: single column selector (`Integer`, `Symbol`, `AbstractString`) or vector/mask of selectors.

# Returns
- Independent container copy containing only the requested variables.

# Throws
- `ArgumentError`: if `vars` is empty, contains duplicates, or names an unknown variable.

# See Also
[`drop_vars`](@ref), [`with_vars`](@ref), [`rename_vars`](@ref)
"""
function keep_vars(d::AbstractMacroData, vars)
    cidx = _resolve_vars_arg(d, vars)
    length(unique(cidx)) == length(cidx) ||
        throw(ArgumentError("keep_vars received duplicate column selectors"))
    return d[:, cidx]
end

"""
    drop_vars(d::AbstractMacroData, vars) -> AbstractMacroData

Return a new container omitting the variables in `vars`, preserving all row
metadata without mutating `d`.

# Arguments
- `d::AbstractMacroData`: source container.
- `vars`: single column selector (`Integer`, `Symbol`, `AbstractString`) or vector/mask of selectors.

# Returns
- Independent container copy with the specified variables removed.

# Throws
- `ArgumentError`: if any selector is invalid or dropping `vars` leaves zero columns.

# See Also
[`keep_vars`](@ref), [`with_vars`](@ref), [`rename_vars`](@ref)
"""
function drop_vars(d::AbstractMacroData, vars)
    drop_idx = Set(_resolve_vars_arg(d, vars))
    kept = Int[j for j in 1:d.n_vars if !(j in drop_idx)]
    isempty(kept) && throw(ArgumentError("drop_vars cannot remove all variables"))
    return d[:, kept]
end

"""
    rename_vars(d::AbstractMacroData, pairs_or_names...) -> AbstractMacroData

Non-mutating counterpart to [`rename_vars!`](@ref). Accepts one or more
`old => new` pairs (supporting simultaneous swaps such as `:a => :b, :b => :a`),
a full replacement vector of variable names, or a dictionary of renamings.
Updates `vardesc` keys cleanly without mutating `d`.

# Arguments
- `d::AbstractMacroData`: source container.
- `pairs_or_names...`: `Pair`(s), `AbstractVector` of length `d.n_vars`, or `AbstractDict`.

# Returns
- Independent container copy with renamed variables and remapped `vardesc` keys.

# Throws
- `ArgumentError`: if a source variable is missing, replacement length mismatches, or resulting variable names contain duplicates.

# See Also
[`rename_vars!`](@ref), [`with_vars`](@ref), [`keep_vars`](@ref), [`drop_vars`](@ref)
"""
function rename_vars(d::AbstractMacroData,
                     names::AbstractVector{<:Union{Symbol,AbstractString}})
    length(names) == d.n_vars ||
        throw(ArgumentError("names length ($(length(names))) must match n_vars ($(d.n_vars))"))
    new_names = String[String(nm) for nm in names]
    length(unique(new_names)) == length(new_names) ||
        throw(ArgumentError("rename_vars produced duplicate variable names: $new_names"))
    new_vd = Dict{String,String}()
    for (old_nm, new_nm) in zip(d.varnames, new_names)
        if haskey(d.vardesc, old_nm)
            new_vd[new_nm] = d.vardesc[old_nm]
        end
    end
    return _rebuild_with_cols(d, copy(d.data), new_names, copy(_container_tcode(d)), new_vd)
end

function rename_vars(d::AbstractMacroData, mapping::AbstractDict)
    ps = Pair[k => v for (k, v) in mapping]
    return rename_vars(d, ps...)
end

function rename_vars(d::AbstractMacroData,
                     pairs::Pair{<:Union{Integer,Symbol,AbstractString},<:Union{Symbol,AbstractString}}...)
    new_names = copy(d.varnames)
    touched = Set{Int}()
    for p in pairs
        idx = _resolve_col_index(d, p.first)
        idx in touched && throw(ArgumentError("Variable '$(d.varnames[idx])' renamed more than once"))
        push!(touched, idx)
        new_names[idx] = String(p.second)
    end
    length(unique(new_names)) == length(new_names) ||
        throw(ArgumentError("rename_vars produced duplicate variable names: $new_names"))
    new_vd = Dict{String,String}()
    for (idx, new_nm) in enumerate(new_names)
        old_nm = d.varnames[idx]
        if haskey(d.vardesc, old_nm)
            new_vd[new_nm] = d.vardesc[old_nm]
        end
    end
    return _rebuild_with_cols(d, copy(d.data), new_names, copy(_container_tcode(d)), new_vd)
end
