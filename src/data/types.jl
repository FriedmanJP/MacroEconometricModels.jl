# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Data container types for MacroEconometricModels.jl — Frequency enum,
TimeSeriesData, PanelData, CrossSectionData with constructors and accessors.
"""

# =============================================================================
# Frequency Enum
# =============================================================================

"""
    Frequency

Data-frequency enumeration for [`TimeSeriesData`](@ref) and [`PanelData`](@ref) containers.

Used as informational metadata for dataset labeling, summary tables, and plot titles.
Estimation routines and filter bandwidths remain explicitly parameterized.

# Values
- [`Daily`](@ref): Daily observation frequency (business days or calendar days)
- [`Weekly`](@ref): Weekly observation frequency
- [`Monthly`](@ref): Monthly observation frequency (e.g., FRED-MD)
- [`Quarterly`](@ref): Quarterly observation frequency (e.g., FRED-QD)
- [`SemiAnnual`](@ref): Semi-annual (half-yearly) observation frequency
- [`Yearly`](@ref): Annual observation frequency (e.g., Penn World Table)
- [`Mixed`](@ref): Mixed-frequency data combining series with different sampling intervals
- [`Other`](@ref): Unspecified, irregular, or custom observation frequency (default)
"""
@enum Frequency begin
    Daily
    Monthly
    Quarterly
    Yearly
    Mixed
    Other
    Weekly
    SemiAnnual
end

"""
    Daily

Daily observation frequency instance of [`Frequency`](@ref).

Used for daily time series and panel datasets (e.g., business-day financial series or
7-day calendar data).
"""
Daily

"""
    Monthly

Monthly observation frequency instance of [`Frequency`](@ref).

Used for monthly time series and panel datasets, such as the FRED-MD macroeconomic
database loaded via [`load_example`](@ref)`(:fred_md)`.
"""
Monthly

"""
    Quarterly

Quarterly observation frequency instance of [`Frequency`](@ref).

Used for quarterly time series and panel datasets, such as the FRED-QD macroeconomic
database loaded via [`load_example`](@ref)`(:fred_qd)`.
"""
Quarterly

"""
    Yearly

Annual (yearly) observation frequency instance of [`Frequency`](@ref).

Used for annual time series and panel datasets, such as the Penn World Table loaded
via [`load_example`](@ref)`(:pwt)` or the Nile river flow series loaded via
[`load_example`](@ref)`(:nile)`.
"""
Yearly

"""
    Mixed

Mixed observation frequency instance of [`Frequency`](@ref).

Used for datasets combining series observed at different sampling rates (e.g., monthly
indicators paired with quarterly aggregates in mixed-frequency VARs or MIDAS regressions).
"""
Mixed

"""
    Other

Unspecified, irregular, or custom observation frequency instance of [`Frequency`](@ref).

Default frequency in [`TimeSeriesData`](@ref) and [`PanelData`](@ref) constructors when
no explicit frequency is specified.
"""
Other

"""
    Weekly

Weekly observation frequency instance of [`Frequency`](@ref).

Used for weekly macroeconomic, financial, and high-frequency indicator series.

# See Also
[`Frequency`](@ref), [`Daily`](@ref), [`Monthly`](@ref)
"""
Weekly

"""
    SemiAnnual

Semi-annual (half-yearly, `H1`/`H2`) observation frequency instance of [`Frequency`](@ref).

Used for datasets sampled twice per calendar year.

# See Also
[`Frequency`](@ref), [`Quarterly`](@ref), [`Yearly`](@ref)
"""
SemiAnnual


# =============================================================================
# Date Vector Type Aliases & Canonical Frequency-Aware Formatting
# =============================================================================

const _DateVector = Union{Vector{String}, Vector{Dates.Date}, Vector{Dates.DateTime}}
const _OptionalDateVector = Union{Vector{String}, Vector{Dates.Date}, Vector{Dates.DateTime}, Nothing}
const _DateInput = Union{
    AbstractVector{<:AbstractString},
    AbstractVector{Dates.Date},
    AbstractVector{Dates.DateTime},
    AbstractVector{<:Real},
    Nothing,
}

"""
    _format_date(dt, freq::Frequency=Other) -> String

Format a calendar date, timestamp, string, or numeric/fractional period into a canonical
frequency-aware calendar label (`"YYYYQn"` for `Quarterly`, `"YYYYHn"` for `SemiAnnual`,
`"YYYY-MM"` for `Monthly`, `"YYYY"` for `Yearly`, `"YYYY-MM-DD"` for `Daily`/`Weekly`).
"""
function _format_date(dt::Dates.Date, freq::Frequency=Other)::String
    y = Dates.year(dt)
    m = Dates.month(dt)
    if freq == Quarterly
        return "$(y)Q$(cld(m, 3))"
    elseif freq == SemiAnnual
        return "$(y)H$(cld(m, 6))"
    elseif freq == Monthly
        return Printf.@sprintf("%04d-%02d", y, m)
    elseif freq == Yearly
        return string(y)
    else
        return Dates.format(dt, "yyyy-mm-dd")
    end
end

function _format_date(dt::Dates.DateTime, freq::Frequency=Other)::String
    if freq in (Quarterly, SemiAnnual, Monthly, Yearly, Daily, Weekly)
        return _format_date(Dates.Date(dt), freq)
    end
    return Dates.Time(dt) == Dates.Time(0) ? Dates.format(Dates.Date(dt), "yyyy-mm-dd") : string(dt)
end

function _format_date(x::Bool, ::Frequency=Other)::String
    throw(ArgumentError("Boolean value cannot be formatted as a calendar date"))
end

function _format_date(x::Integer, ::Frequency=Other)::String
    return string(Int(x))
end

function _format_date(x::Real, freq::Frequency=Other)::String
    xf = Float64(x)
    isfinite(xf) || throw(ArgumentError("Date period must be finite, got $x"))
    if freq == Quarterly
        tq = round(Int, xf * 4)
        return "$(fld(tq, 4))Q$(mod(tq, 4) + 1)"
    elseif freq == SemiAnnual
        th = round(Int, xf * 2)
        return "$(fld(th, 2))H$(mod(th, 2) + 1)"
    elseif freq == Monthly
        tm = round(Int, xf * 12)
        return Printf.@sprintf("%04d-%02d", fld(tm, 12), mod(tm, 12) + 1)
    elseif freq == Yearly
        return isinteger(xf) ? string(round(Int, xf)) : string(xf)
    else
        isinteger(xf) && return string(round(Int, xf))
        if 1000.0 <= xf <= 3000.0 && abs(xf * 4 - round(xf * 4)) < 1e-6
            tq = round(Int, xf * 4)
            return "$(fld(tq, 4))Q$(mod(tq, 4) + 1)"
        elseif 1000.0 <= xf <= 3000.0 && abs(xf * 12 - round(xf * 12)) < 1e-5
            tm = round(Int, xf * 12)
            return Printf.@sprintf("%04d-%02d", fld(tm, 12), mod(tm, 12) + 1)
        end
        return string(xf)
    end
end

function _format_date(s::AbstractString, freq::Frequency=Other)::String
    st = strip(s)
    if freq in (Quarterly, SemiAnnual, Monthly, Yearly) && occursin(r"^\d{4}-\d{2}-\d{2}$", st)
        dt = tryparse(Dates.Date, st)
        dt !== nothing && return _format_date(dt, freq)
    end
    return String(s)
end

function _format_period_vector(vals::AbstractVector{<:Real}, freq::Frequency=Other)::Vector{String}
    eltype(vals) === Bool && throw(ArgumentError("Boolean vector is not a valid date vector"))
    any(x -> x isa Bool, vals) && throw(ArgumentError("Boolean values are not valid calendar dates"))
    isempty(vals) && return String[]
    all(isfinite, vals) || throw(ArgumentError("Numeric date periods must be finite"))
    eff_freq = freq
    if freq == Other && !(eltype(vals) <: Integer) && any(v -> !isinteger(Float64(v)), vals)
        if all(v -> 1000.0 <= Float64(v) <= 3000.0 && abs(Float64(v) * 4 - round(Float64(v) * 4)) < 1e-6, vals)
            has_q24 = any(v -> let r = mod(round(Int, Float64(v) * 4), 4); r == 1 || r == 3 end, vals)
            eff_freq = has_q24 ? Quarterly : SemiAnnual
        elseif all(v -> 1000.0 <= Float64(v) <= 3000.0 && abs(Float64(v) * 12 - round(Float64(v) * 12)) < 1e-5, vals)
            eff_freq = Monthly
        end
    end
    return String[_format_date(v, eff_freq) for v in vals]
end

function _normalize_dates(::Nothing, ::Int, ::Frequency=Other)
    return String[]
end

function _normalize_dates(dates::AbstractVector{Dates.Date}, T_obs::Int, ::Frequency=Other)
    dt = Vector{Dates.Date}(dates)
    !isempty(dt) && length(dt) != T_obs && throw(ArgumentError(
        "dates length ($(length(dt))) must match T_obs ($T_obs)"))
    return dt
end

function _normalize_dates(dates::AbstractVector{Dates.DateTime}, T_obs::Int, ::Frequency=Other)
    dt = Vector{Dates.DateTime}(dates)
    !isempty(dt) && length(dt) != T_obs && throw(ArgumentError(
        "dates length ($(length(dt))) must match T_obs ($T_obs)"))
    return dt
end

function _normalize_dates(dates::AbstractVector{<:AbstractString}, T_obs::Int, ::Frequency=Other)
    dt = String[String(x) for x in dates]
    !isempty(dt) && length(dt) != T_obs && throw(ArgumentError(
        "dates length ($(length(dt))) must match T_obs ($T_obs)"))
    return dt
end

function _normalize_dates(::AbstractVector{Bool}, ::Int, ::Frequency=Other)
    throw(ArgumentError("Boolean vector is not a valid date vector"))
end

function _normalize_dates(dates::AbstractVector{<:Real}, T_obs::Int, freq::Frequency=Other)
    !isempty(dates) && length(dates) != T_obs && throw(ArgumentError(
        "dates length ($(length(dates))) must match T_obs ($T_obs)"))
    isempty(dates) && return String[]
    return _format_period_vector(dates, freq)
end

"""
    _coerce_model_dates(dates; len=nothing, frequency=Other) -> Union{Nothing,Vector{String}}

Coerce an optional date vector (`Vector{String}`, `Vector{Date}`, `Vector{DateTime}`, or
numeric/fractional period vector) into a canonical `Vector{String}` for model/result storage.
Returns `nothing` when `dates === nothing` or empty. Validates `length == len` when `len !== nothing`.
"""
_coerce_model_dates(::Nothing; len::Union{Int,Nothing}=nothing, frequency::Frequency=Other) = nothing

function _coerce_model_dates(dates::AbstractVector;
                             len::Union{Int,Nothing}=nothing,
                             frequency::Frequency=Other)::Union{Nothing,Vector{String}}
    isempty(dates) && return nothing
    out = if eltype(dates) <: Real
        _format_period_vector(dates, frequency)
    else
        String[_format_date(d, frequency) for d in dates]
    end
    if len !== nothing && length(out) != len
        throw(ArgumentError("dates length ($(length(out))) must match sample length ($len)"))
    end
    return out
end

"""
    _attach_dates(x, dts::Union{Nothing,Vector{String}})

Rebuild an immutable model or result struct `x` replacing its `:dates` field with `dts`,
preserving trailing `:manifest` and all other fields intact.
"""
function _attach_dates(x, dts::Union{Nothing,Vector{String}})
    dts === nothing && return x
    Tx = typeof(x)
    hasfield(Tx, :dates) || return x
    ns = fieldnames(Tx)
    args = ntuple(i -> ns[i] === :dates ? dts : getfield(x, i), length(ns))
    return Tx(args...)
end

# =============================================================================
# TimeSeriesData
# =============================================================================

"""
    TimeSeriesData{T<:AbstractFloat} <: AbstractMacroData

Container for time series data with metadata.

# Fields
- `data::Matrix{T}` — T_obs × n_vars data matrix
- `varnames::Vector{String}` — variable names
- `frequency::Frequency` — data frequency
- `tcode::Vector{Int}` — FRED transformation codes per variable (default: all 1 = levels)
- `time_index::Vector{Int}` — integer time identifiers (default: 1:T)
- `T_obs::Int` — number of observations
- `n_vars::Int` — number of variables
- `desc::String` — dataset description (use [`with_desc`](@ref) to update)
- `vardesc::Dict{String,String}` — per-variable descriptions keyed by variable name
- `source_refs::Vector{Symbol}` — reference keys for bibliographic citations (see `refs()`)
- `dates::Union{Vector{String},Vector{Dates.Date},Vector{Dates.DateTime}}` — date labels or typed calendar dates (default: empty `String[]`; use [`with_dates`](@ref) or [`set_dates!`](@ref) to populate)

# Constructors
```julia
TimeSeriesData(data::Matrix; varnames=nothing, frequency=Other, tcode=nothing,
               time_index=nothing, desc="", vardesc=nothing,
               source_refs=Symbol[], dates=nothing)
TimeSeriesData(data::Vector; varname="x1", frequency=Other, tcode=1,
               time_index=nothing, desc="", vardesc=nothing,
               source_refs=Symbol[], dates=nothing)
TimeSeriesData(df::DataFrame; frequency=Other, varnames=nothing, tcode=nothing,
               time_index=nothing, desc="", vardesc=nothing,
               source_refs=Symbol[], dates=nothing)
```

# Keyword Arguments
- `varname::String="x1"`: variable name for the univariate vector constructor.
- `varnames::Union{Vector{String},Nothing}=nothing`: variable names for matrix or `DataFrame` constructors.
- `frequency::Frequency=Other`: observation frequency enum value.
- `tcode::Union{Int,Vector{Int},Nothing}=nothing`: FRED transformation code(s) in `1:7` (defaults to `1` for levels).
- `time_index::Union{Vector{Int},Nothing}=nothing`: integer time identifiers (defaults to `1:T_obs`).
- `desc::AbstractString=""`: dataset description.
- `vardesc::Union{Dict{String,String},Nothing}=nothing`: per-variable descriptions keyed by variable name.
- `source_refs::Vector{Symbol}=Symbol[]`: bibliographic citation keys.
- `dates=nothing`: date labels (`Vector{String}`) or typed calendar dates (`Vector{Dates.Date}` / `Vector{Dates.DateTime}`).
"""
mutable struct TimeSeriesData{T<:AbstractFloat} <: AbstractMacroData
    data::Matrix{T}
    varnames::Vector{String}
    frequency::Frequency
    tcode::Vector{Int}
    time_index::Vector{Int}
    T_obs::Int
    n_vars::Int
    desc::String
    vardesc::Dict{String,String}
    source_refs::Vector{Symbol}
    dates::_DateVector

    function TimeSeriesData{T}(data, varnames, frequency, tcode, time_index,
                               T_obs, n_vars, desc::AbstractString, vardesc,
                               source_refs, dates::_DateVector) where {T<:AbstractFloat}
        new{T}(data, varnames, frequency, tcode, time_index, T_obs, n_vars,
               String(desc), vardesc, source_refs, dates)
    end
end

function TimeSeriesData{T}(data, varnames, frequency, tcode, time_index,
                           T_obs, n_vars, desc::AbstractVector{<:AbstractString},
                           vardesc, source_refs, dates::_DateVector) where {T<:AbstractFloat}
    TimeSeriesData{T}(data, varnames, frequency, tcode, time_index, T_obs, n_vars,
                      isempty(desc) ? "" : String(first(desc)), vardesc, source_refs, dates)
end

# Matrix constructor
function TimeSeriesData(data::AbstractMatrix{T};
                        varnames::Union{Vector{String},Nothing}=nothing,
                        frequency::Frequency=Other,
                        tcode::Union{Vector{Int},Nothing}=nothing,
                        time_index::Union{Vector{Int},Nothing}=nothing,
                        desc::AbstractString="",
                        vardesc::Union{Dict{String,String},Nothing}=nothing,
                        source_refs::Vector{Symbol}=Symbol[],
                        dates::_DateInput=nothing) where {T<:AbstractFloat}
    T_obs, n_vars = size(data)
    T_obs < 1 && throw(DataValidationError("Data must have at least 1 observation, got $T_obs"))
    n_vars < 1 && throw(DataValidationError("Data must have at least 1 variable, got $n_vars"))
    vn = something(varnames, ["x$i" for i in 1:n_vars])
    length(vn) != n_vars && throw(ArgumentError("varnames length ($(length(vn))) must match n_vars ($n_vars)"))
    tc = something(tcode, ones(Int, n_vars))
    length(tc) != n_vars && throw(ArgumentError("tcode length ($(length(tc))) must match n_vars ($n_vars)"))
    all(t -> 1 <= t <= 7, tc) || throw(ArgumentError("tcode values must be in 1:7"))
    ti = something(time_index, collect(1:T_obs))
    length(ti) != T_obs && throw(ArgumentError("time_index length ($(length(ti))) must match T_obs ($T_obs)"))
    dt = _normalize_dates(dates, T_obs, frequency)
    vd = something(vardesc, Dict{String,String}())
    TimeSeriesData{T}(Matrix{T}(data), vn, frequency, tc, ti, T_obs, n_vars, String(desc), vd, source_refs, dt)
end

# Non-float matrix fallback
function TimeSeriesData(data::AbstractMatrix; kwargs...)
    TimeSeriesData(Float64.(data); kwargs...)
end

# Vector constructor (univariate)
function TimeSeriesData(data::AbstractVector{T};
                        varname::String="x1",
                        frequency::Frequency=Other,
                        tcode::Union{Int,AbstractVector{<:Integer}}=1,
                        time_index::Union{Vector{Int},Nothing}=nothing,
                        desc::AbstractString="",
                        vardesc::Union{Dict{String,String},Nothing}=nothing,
                        source_refs::Vector{Symbol}=Symbol[],
                        dates::_DateInput=nothing) where {T<:AbstractFloat}
    tc_vec = tcode isa Integer ? Int[Int(tcode)] : Int[Int(x) for x in tcode]
    length(tc_vec) == 1 || throw(ArgumentError("tcode length must be 1 for univariate TimeSeriesData"))
    TimeSeriesData(reshape(data, :, 1); varnames=[varname], frequency=frequency,
                   tcode=tc_vec, time_index=time_index, desc=desc, vardesc=vardesc,
                   source_refs=source_refs, dates=dates)
end

# Non-float vector fallback
function TimeSeriesData(data::AbstractVector; kwargs...)
    TimeSeriesData(Float64.(data); kwargs...)
end

# DataFrame constructor
function TimeSeriesData(df::DataFrame;
                        frequency::Frequency=Other,
                        varnames::Union{Vector{String},Nothing}=nothing,
                        tcode::Union{Vector{Int},Nothing}=nothing,
                        time_index::Union{Vector{Int},Nothing}=nothing,
                        desc::AbstractString="",
                        vardesc::Union{Dict{String,String},Nothing}=nothing,
                        source_refs::Vector{Symbol}=Symbol[],
                        dates::_DateInput=nothing)
    # Select numeric columns (excluding Bool, since Bool <: Number in Julia)
    num_cols = [n for n in names(df) if let et = Base.nonmissingtype(eltype(df[!, n]))
        et <: Number && !(et <: Bool)
    end]
    isempty(num_cols) && throw(DataValidationError("DataFrame has no numeric columns"))

    # Auto-detect typed Date/DateTime column (or string "date" column) when dates === nothing
    dt = dates
    if dt === nothing
        for n in names(df)
            col = df[!, n]
            et = Base.nonmissingtype(eltype(col))
            if et <: Dates.Date && !any(ismissing, col)
                dt = Dates.Date[Dates.Date(x) for x in col]
                break
            elseif et <: Dates.DateTime && !any(ismissing, col)
                dt = Dates.DateTime[Dates.DateTime(x) for x in col]
                break
            end
        end
        if dt === nothing && "date" in names(df)
            col = df[!, "date"]
            et = Base.nonmissingtype(eltype(col))
            if et <: AbstractString && !any(ismissing, col)
                dt = String[String(x) for x in col]
            end
        end
    end

    # Convert to matrix, replacing missing with NaN
    mat = Matrix{Float64}(undef, nrow(df), length(num_cols))
    for (j, col) in enumerate(num_cols)
        for i in 1:nrow(df)
            v = df[i, col]
            mat[i, j] = ismissing(v) ? NaN : Float64(v)
        end
    end

    vn = something(varnames, num_cols)
    TimeSeriesData(mat; varnames=vn, frequency=frequency, tcode=tcode,
                   time_index=time_index, desc=desc, vardesc=vardesc,
                   source_refs=source_refs, dates=dt)
end

"""
    _ts_dates(d::TimeSeriesData) -> Union{Nothing,Vector{String}}

Extract canonical frequency-aware calendar date strings from a [`TimeSeriesData`](@ref)
container (falling back to 4-digit calendar years stored in `d.time_index` when `d.dates`
is empty, e.g. annual series extracted from integer-year panels).
"""
function _ts_dates(d::TimeSeriesData)::Union{Nothing,Vector{String}}
    if !isempty(d.dates)
        return String[_format_date(x, d.frequency) for x in d.dates]
    elseif !isempty(d.time_index) && (d.frequency == Yearly || all(y -> 1000 <= y <= 3000, d.time_index))
        return String[string(y) for y in d.time_index]
    end
    return nothing
end

# =============================================================================
# PanelData
# =============================================================================

"""
    PanelData{T<:AbstractFloat} <: AbstractMacroData

Container for panel (longitudinal) data with group and time identifiers.

# Fields
- `data::Matrix{T}` — stacked data matrix (sum of obs across groups × n_vars)
- `varnames::Vector{String}` — variable names
- `frequency::Frequency` — data frequency
- `tcode::Vector{Int}` — FRED transformation codes per variable
- `group_id::Vector{Int}` — group identifier per row
- `time_id::Vector{Int}` — time identifier per row
- `cohort_id::Union{Vector{Int}, Nothing}` — treatment cohort per row (`nothing` if unused)
- `group_names::Vector{String}` — unique group labels
- `n_groups::Int` — number of groups
- `n_vars::Int` — number of variables
- `T_obs::Int` — total number of rows
- `balanced::Bool` — true if all groups have same number of observations
- `desc::String` — dataset description (use [`with_desc`](@ref) to update)
- `vardesc::Dict{String,String}` — per-variable descriptions keyed by variable name
- `source_refs::Vector{Symbol}` — reference keys for bibliographic citations (see `refs()`)
- `time_labels::Union{Vector{String},Vector{Dates.Date},Vector{Dates.DateTime},Nothing}` — original non-integer time labels preserved from `xtset` (or `nothing` when integer time IDs were supplied)
"""
struct PanelData{T<:AbstractFloat} <: AbstractMacroData
    data::Matrix{T}
    varnames::Vector{String}
    frequency::Frequency
    tcode::Vector{Int}
    group_id::Vector{Int}
    time_id::Vector{Int}
    cohort_id::Union{Vector{Int}, Nothing}
    group_names::Vector{String}
    n_groups::Int
    n_vars::Int
    T_obs::Int
    balanced::Bool
    desc::String
    vardesc::Dict{String,String}
    source_refs::Vector{Symbol}
    time_labels::_OptionalDateVector

    function PanelData{T}(data, varnames, frequency, tcode, group_id, time_id,
                          cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
                          desc::AbstractString, vardesc, source_refs,
                          time_labels::_OptionalDateVector) where {T<:AbstractFloat}
        all(t -> 1 <= t <= 7, tcode) || throw(ArgumentError("tcode values must be in 1:7"))
        if time_labels !== nothing && length(time_labels) != T_obs
            throw(ArgumentError(
                "time_labels length ($(length(time_labels))) must match T_obs ($T_obs)"))
        end
        new{T}(data, varnames, frequency, tcode, group_id, time_id,
               cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
               String(desc), vardesc, source_refs, time_labels)
    end
end

function PanelData{T}(data, varnames, frequency, tcode, group_id, time_id,
                      cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
                      desc::AbstractVector{<:AbstractString}, vardesc, source_refs,
                      time_labels::_OptionalDateVector) where {T<:AbstractFloat}
    PanelData{T}(data, varnames, frequency, tcode, group_id, time_id,
                 cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
                 isempty(desc) ? "" : String(first(desc)), vardesc, source_refs,
                 time_labels)
end

function PanelData{T}(data, varnames, frequency, tcode, group_id, time_id,
                      cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
                      desc::Union{AbstractString,AbstractVector{<:AbstractString}},
                      vardesc, source_refs) where {T<:AbstractFloat}
    d_str = desc isa AbstractString ? String(desc) : (isempty(desc) ? "" : String(first(desc)))
    PanelData{T}(data, varnames, frequency, tcode, group_id, time_id,
                 cohort_id, group_names, n_groups, n_vars, T_obs, balanced,
                 d_str, vardesc, source_refs, nothing)
end

# =============================================================================
# CrossSectionData
# =============================================================================

"""
    CrossSectionData{T<:AbstractFloat} <: AbstractMacroData

Container for cross-sectional data (single time point, multiple observations).

# Fields
- `data::Matrix{T}`: `N_obs × n_vars` data matrix.
- `varnames::Vector{String}`: variable names (`n_vars`).
- `obs_id::Vector{Int}`: integer observation identifiers (`N_obs`).
- `N_obs::Int`: number of observations.
- `n_vars::Int`: number of variables.
- `desc::String`: dataset description (use [`with_desc`](@ref) to update).
- `vardesc::Dict{String,String}`: per-variable descriptions keyed by variable name.
- `source_refs::Vector{Symbol}`: reference keys for bibliographic citations (see `refs()`).
- `obs_labels::Vector{String}`: string observation labels (e.g. ISO codes, FIPS, tickers; empty when unlabelled).
- `weights::Union{Nothing,Vector{T}}`: optional non-negative sampling/survey weights (`N_obs`).

# Keyword Arguments
- `varnames::Union{Vector{String},Nothing}=nothing`: variable names for matrix or `DataFrame` constructors.
- `obs_id::Union{Vector{Int},Nothing}=nothing`: integer observation identifiers (defaults to `1:N_obs`).
- `obs_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing`: optional string observation labels.
- `weights::Union{AbstractVector{<:Real},Nothing}=nothing`: optional finite non-negative sampling/survey weights.
- `id_col::Union{Symbol,AbstractString,Nothing}=nothing`: `DataFrame` column name extracted into `obs_labels` and excluded from numeric columns.
- `weight_col::Union{Symbol,AbstractString,Nothing}=nothing`: `DataFrame` column name extracted into `weights` and excluded from numeric columns.
- `desc::AbstractString=""`: dataset description.
- `vardesc::Union{Dict{String,String},Nothing}=nothing`: per-variable descriptions keyed by variable name.
- `source_refs::Vector{Symbol}=Symbol[]`: bibliographic citation keys.
"""
struct CrossSectionData{T<:AbstractFloat} <: AbstractMacroData
    data::Matrix{T}
    varnames::Vector{String}
    obs_id::Vector{Int}
    N_obs::Int
    n_vars::Int
    desc::String
    vardesc::Dict{String,String}
    source_refs::Vector{Symbol}
    obs_labels::Vector{String}
    weights::Union{Nothing,Vector{T}}

    function CrossSectionData{T}(data, varnames, obs_id, N_obs, n_vars,
                                 desc::AbstractString, vardesc, source_refs,
                                 obs_labels::AbstractVector{<:AbstractString},
                                 weights::Union{Nothing,AbstractVector}) where {T<:AbstractFloat}
        lbls = String[String(s) for s in obs_labels]
        (isempty(lbls) || length(lbls) == N_obs) ||
            throw(ArgumentError("obs_labels length ($(length(lbls))) must be 0 or match N_obs ($N_obs)"))
        w_vec = if weights === nothing
            nothing
        else
            length(weights) == N_obs ||
                throw(ArgumentError("weights length ($(length(weights))) must match N_obs ($N_obs)"))
            wv = T[T(x) for x in weights]
            all(x -> isfinite(x) && x >= zero(T), wv) ||
                throw(DataValidationError("CrossSectionData weights must be finite and non-negative"))
            sum(wv) > zero(T) ||
                throw(DataValidationError("CrossSectionData weights must have positive sum"))
            wv
        end
        new{T}(Matrix{T}(data), Vector{String}(varnames), Vector{Int}(obs_id),
               Int(N_obs), Int(n_vars), String(desc), Dict{String,String}(vardesc),
               Vector{Symbol}(source_refs), lbls, w_vec)
    end
end

function CrossSectionData{T}(data, varnames, obs_id, N_obs, n_vars,
                             desc::AbstractVector{<:AbstractString}, vardesc, source_refs,
                             obs_labels::AbstractVector{<:AbstractString},
                             weights::Union{Nothing,AbstractVector}) where {T<:AbstractFloat}
    CrossSectionData{T}(data, varnames, obs_id, N_obs, n_vars,
                        isempty(desc) ? "" : String(first(desc)), vardesc, source_refs,
                        obs_labels, weights)
end

function CrossSectionData{T}(data, varnames, obs_id, N_obs, n_vars,
                             desc::Union{AbstractString,AbstractVector{<:AbstractString}},
                             vardesc, source_refs) where {T<:AbstractFloat}
    d_str = desc isa AbstractString ? String(desc) : (isempty(desc) ? "" : String(first(desc)))
    CrossSectionData{T}(data, varnames, obs_id, N_obs, n_vars, d_str, vardesc, source_refs,
                        String[], nothing)
end

function CrossSectionData(data::AbstractMatrix{T};
                          varnames::Union{Vector{String},Nothing}=nothing,
                          obs_id::Union{Vector{Int},Nothing}=nothing,
                          obs_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                          weights::Union{AbstractVector{<:Real},Nothing}=nothing,
                          desc::AbstractString="",
                          vardesc::Union{Dict{String,String},Nothing}=nothing,
                          source_refs::Vector{Symbol}=Symbol[]) where {T<:AbstractFloat}
    N_obs, n_vars = size(data)
    N_obs < 1 && throw(DataValidationError("Data must have at least 1 observation"))
    n_vars < 1 && throw(DataValidationError("Data must have at least 1 variable"))
    vn = something(varnames, ["x$i" for i in 1:n_vars])
    length(vn) != n_vars && throw(ArgumentError("varnames length must match n_vars"))
    oid = something(obs_id, collect(1:N_obs))
    length(oid) != N_obs && throw(ArgumentError("obs_id length must match N_obs"))
    lbls = obs_labels === nothing ? String[] : String[String(s) for s in obs_labels]
    vd = something(vardesc, Dict{String,String}())
    CrossSectionData{T}(Matrix{T}(data), vn, oid, N_obs, n_vars, String(desc), vd,
                        source_refs, lbls, weights)
end

function CrossSectionData(data::AbstractMatrix; kwargs...)
    CrossSectionData(Float64.(data); kwargs...)
end

function CrossSectionData(df::DataFrame;
                          varnames::Union{Vector{String},Nothing}=nothing,
                          obs_id::Union{Vector{Int},Nothing}=nothing,
                          obs_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                          weights::Union{AbstractVector{<:Real},Nothing}=nothing,
                          id_col::Union{Symbol,AbstractString,Nothing}=nothing,
                          weight_col::Union{Symbol,AbstractString,Nothing}=nothing,
                          desc::AbstractString="",
                          vardesc::Union{Dict{String,String},Nothing}=nothing,
                          source_refs::Vector{Symbol}=Symbol[])
    id_name = id_col === nothing ? nothing : String(id_col)
    wt_name = weight_col === nothing ? nothing : String(weight_col)
    if id_name !== nothing && !(id_name in names(df))
        throw(ArgumentError("id_col '$id_name' not found in DataFrame columns $(names(df))"))
    end
    if wt_name !== nothing && !(wt_name in names(df))
        throw(ArgumentError("weight_col '$wt_name' not found in DataFrame columns $(names(df))"))
    end
    lbls = if obs_labels !== nothing
        String[String(s) for s in obs_labels]
    elseif id_name !== nothing
        String[ismissing(v) ? "" : string(v) for v in df[!, id_name]]
    else
        String[]
    end
    wts = if weights !== nothing
        Float64[Float64(x) for x in weights]
    elseif wt_name !== nothing
        Float64[ismissing(v) ? NaN : Float64(v) for v in df[!, wt_name]]
    else
        nothing
    end
    excluded = Set{String}()
    id_name !== nothing && push!(excluded, id_name)
    wt_name !== nothing && push!(excluded, wt_name)
    num_cols = [n for n in names(df) if !(n in excluded) && let et = Base.nonmissingtype(eltype(df[!, n]))
        et <: Number && !(et <: Bool)
    end]
    isempty(num_cols) && throw(DataValidationError("DataFrame has no numeric columns"))
    mat = Matrix{Float64}(undef, nrow(df), length(num_cols))
    for (j, col) in enumerate(num_cols)
        for i in 1:nrow(df)
            v = df[i, col]
            mat[i, j] = ismissing(v) ? NaN : Float64(v)
        end
    end
    vn = something(varnames, num_cols)
    CrossSectionData(mat; varnames=vn, obs_id=obs_id, obs_labels=lbls, weights=wts,
                     desc=desc, vardesc=vardesc, source_refs=source_refs)
end

# =============================================================================
# Accessors
# =============================================================================

"""
    StatsAPI.nobs(d::AbstractMacroData)

Return the number of observations.
"""
StatsAPI.nobs(d::TimeSeriesData) = d.T_obs
StatsAPI.nobs(d::PanelData) = d.T_obs
StatsAPI.nobs(d::CrossSectionData) = d.N_obs

"""
    nvars(d::AbstractMacroData)

Return the number of variables.
"""
nvars(d::TimeSeriesData) = d.n_vars
nvars(d::PanelData) = d.n_vars
nvars(d::CrossSectionData) = d.n_vars

"""
    varnames(d::AbstractMacroData) -> Vector{String}

Return the variable names stored in data container `d`.

# Arguments
- `d::AbstractMacroData`: a [`TimeSeriesData`](@ref), [`PanelData`](@ref), or [`CrossSectionData`](@ref) container.

# Returns
- `Vector{String}`: ordered variable names matching the columns of `d.data`.
"""
varnames(d::AbstractMacroData) = d.varnames

"""
    frequency(d::TimeSeriesData) -> Frequency
    frequency(d::PanelData) -> Frequency

Return the sampling [`Frequency`](@ref) metadata of container `d`.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: time-series or panel data container.

# Returns
- `Frequency`: data frequency enum value (e.g., `Quarterly`, `Monthly`, `Annual`, `Other`).
"""
frequency(d::TimeSeriesData) = d.frequency
frequency(d::PanelData) = d.frequency

"""
    time_index(d::TimeSeriesData) -> Vector{Int}

Return the integer time index vector of `d`.

# Arguments
- `d::TimeSeriesData`: time-series data container.

# Returns
- `Vector{Int}`: integer time identifiers of length `d.T_obs`.
"""
time_index(d::TimeSeriesData) = d.time_index

"""
    dates(d::TimeSeriesData) -> Union{Vector{String},Vector{Dates.Date},Vector{Dates.DateTime}}

Return the date labels or typed calendar dates attached to `d`.

# Arguments
- `d::TimeSeriesData`: time-series data container.

# Returns
- `Vector{String}`, `Vector{Dates.Date}`, or `Vector{Dates.DateTime}`: calendar dates of length `d.T_obs`, or an empty `String[]` if unset.

# See Also
[`with_dates`](@ref), [`set_dates!`](@ref)
"""
dates(d::TimeSeriesData) = d.dates

"""
    time_labels(d::PanelData) -> Union{Vector{String},Vector{Dates.Date},Vector{Dates.DateTime},Nothing}

Return the original non-integer time labels preserved by [`xtset`](@ref).

# Arguments
- `d::PanelData`: panel data container.

# Returns
- `Vector{String}`, `Vector{Dates.Date}`, `Vector{Dates.DateTime}`, or `nothing`: original time labels when non-integer time values were supplied to [`xtset`](@ref), or `nothing` for integer time IDs.
"""
time_labels(d::PanelData) = d.time_labels

"""
    obs_id(d::CrossSectionData) -> Vector{Int}

Return the observation identifier vector of cross-sectional container `d`.

# Arguments
- `d::CrossSectionData`: cross-sectional data container.

# Returns
- `Vector{Int}`: integer observation identifiers of length `d.N_obs`.
"""
obs_id(d::CrossSectionData) = d.obs_id

"""
    desc(d::AbstractMacroData) -> String

Return the dataset description. Returns `""` if no description has been set.

# Examples
```julia
d = TimeSeriesData(randn(100, 3); desc="US macro quarterly data")
desc(d)  # "US macro quarterly data"
```
"""
desc(d::AbstractMacroData) = d.desc

"""
    vardesc(d::AbstractMacroData) -> Dict{String,String}

Return the dictionary of per-variable descriptions.

# Examples
```julia
d = TimeSeriesData(randn(100, 2); varnames=["GDP","CPI"],
    vardesc=Dict("GDP" => "Real GDP growth", "CPI" => "Consumer prices"))
vardesc(d)  # Dict("GDP" => "Real GDP growth", "CPI" => "Consumer prices")
```
"""
vardesc(d::AbstractMacroData) = d.vardesc

"""
    vardesc(d::AbstractMacroData, name::Union{Int,Symbol,AbstractString}) -> String

Return the description for variable `name` (by column index, `Symbol`, or `String`).
Throws `ArgumentError` if no description exists for that variable.

# Examples
```julia
vardesc(d, "GDP")  # "Real GDP growth"
vardesc(d, :GDP)   # "Real GDP growth"
```
"""
function vardesc(d::AbstractMacroData, name::Union{Int,Symbol,AbstractString})
    key = name isa Integer ? d.varnames[_resolve_col_index(d, name)] : String(name)
    haskey(d.vardesc, key) || throw(ArgumentError(
        "No description for variable '$key'. Available: $(collect(keys(d.vardesc)))"))
    d.vardesc[key]
end

# =============================================================================
# Matrix/Vector Conversion
# =============================================================================

Base.Matrix(d::TimeSeriesData) = d.data
Base.Matrix(d::PanelData) = d.data
Base.Matrix(d::CrossSectionData) = d.data

function Base.Vector(d::TimeSeriesData)
    d.n_vars == 1 || throw(ArgumentError("Vector conversion requires exactly 1 variable, got $(d.n_vars)"))
    d.data[:, 1]
end

# =============================================================================
# Indexing
# =============================================================================

# Array interface methods
Base.axes(d::TimeSeriesData) = (Base.OneTo(d.T_obs), Base.OneTo(d.n_vars))

function Base.axes(d::TimeSeriesData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    if dim == 1
        return Base.OneTo(d.T_obs)
    elseif dim == 2
        return Base.OneTo(d.n_vars)
    else
        return Base.OneTo(1)
    end
end

Base.firstindex(d::TimeSeriesData) = 1

function Base.firstindex(d::TimeSeriesData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    return 1
end

Base.lastindex(d::TimeSeriesData) = d.T_obs * d.n_vars

function Base.lastindex(d::TimeSeriesData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    if dim == 1
        return d.T_obs
    elseif dim == 2
        return d.n_vars
    else
        return 1
    end
end

function Base.size(d::TimeSeriesData, dim::Integer)
    if dim == 1
        return d.T_obs
    elseif dim == 2
        return d.n_vars
    else
        return 1
    end
end

# Internal index category aliases
const _TSRowScalar = Union{Integer, AbstractString, Dates.Date, Dates.DateTime}
const _TSColScalar = Union{Integer, Symbol, AbstractString}
const _TSRowColl = Union{
    Colon,
    AbstractVector{<:Integer},
    AbstractVector{Bool},
    AbstractVector{<:AbstractString},
    AbstractVector{Dates.Date},
    AbstractVector{Dates.DateTime},
}
const _TSColColl = Union{
    Colon,
    AbstractVector{<:Integer},
    AbstractVector{Bool},
    AbstractVector{Symbol},
    AbstractVector{<:AbstractString},
}
const _PlainRowScalar = Integer
const _PlainRowColl = Union{
    Colon,
    AbstractVector{<:Integer},
    AbstractVector{Bool},
}

# --- Shared Column Resolvers (TimeSeriesData / PanelData / CrossSectionData) ---

function _resolve_col_index(d::AbstractMacroData, col::Bool)
    throw(ArgumentError("invalid index: $col of type Bool"))
end

function _resolve_col_index(d::AbstractMacroData, col::Integer)
    (1 <= col <= d.n_vars) || throw(BoundsError(d, (:, col)))
    return Int(col)
end

function _resolve_col_index(d::AbstractMacroData, col::Symbol)
    col_str = String(col)
    idx = findfirst(==(col_str), d.varnames)
    idx === nothing && throw(ArgumentError(
        "Variable '$col' not found. Available: $(d.varnames)",
    ))
    return idx
end

function _resolve_col_index(d::AbstractMacroData, col::AbstractString)
    idx = findfirst(==(col), d.varnames)
    idx === nothing && throw(ArgumentError(
        "Variable '$col' not found. Available: $(d.varnames)",
    ))
    return idx
end

function _resolve_col_index(d::AbstractMacroData, col)
    throw(ArgumentError("Unsupported column index type: $(typeof(col))"))
end

_resolve_col_indices(d::AbstractMacroData, ::Colon) = 1:d.n_vars

function _resolve_col_indices(d::AbstractMacroData, cols::AbstractVector{Bool})
    length(cols) == d.n_vars || throw(ArgumentError(
        "boolean column mask length ($(length(cols))) must match n_vars ($(d.n_vars))",
    ))
    idxs = findall(cols)
    isempty(idxs) && throw(ArgumentError("No columns selected"))
    return idxs
end

function _resolve_col_indices(d::AbstractMacroData, cols::AbstractVector{<:Integer})
    isempty(cols) && throw(ArgumentError("No columns selected"))
    idxs = Vector{Int}(undef, length(cols))
    @inbounds for (i, j) in enumerate(cols)
        (1 <= j <= d.n_vars) || throw(BoundsError(d, (:, cols)))
        idxs[i] = Int(j)
    end
    return idxs
end

function _resolve_col_indices(d::AbstractMacroData, cols::AbstractVector{Symbol})
    isempty(cols) && throw(ArgumentError("No columns selected"))
    idxs = Vector{Int}(undef, length(cols))
    @inbounds for (i, s) in enumerate(cols)
        s_str = String(s)
        idx = findfirst(==(s_str), d.varnames)
        idx === nothing && throw(ArgumentError(
            "Variable '$s' not found. Available: $(d.varnames)",
        ))
        idxs[i] = idx
    end
    return idxs
end

function _resolve_col_indices(d::AbstractMacroData, cols::AbstractVector{<:AbstractString})
    isempty(cols) && throw(ArgumentError("No columns selected"))
    idxs = Vector{Int}(undef, length(cols))
    @inbounds for (i, s) in enumerate(cols)
        idx = findfirst(==(s), d.varnames)
        idx === nothing && throw(ArgumentError(
            "Variable '$s' not found. Available: $(d.varnames)",
        ))
        idxs[i] = idx
    end
    return idxs
end

function _resolve_col_indices(d::AbstractMacroData, cols)
    throw(ArgumentError("Unsupported column index type: $(typeof(cols))"))
end

# Keep legacy helper aliases for internal callers
_resolve_ts_col_index(d::TimeSeriesData, col) = _resolve_col_index(d, col)
_resolve_ts_col_indices(d::TimeSeriesData, cols) = _resolve_col_indices(d, cols)

# --- Plain Row Resolvers (PanelData / CrossSectionData) ---

function _resolve_plain_row_index(d::AbstractMacroData, row::Bool)
    throw(ArgumentError("invalid index: $row of type Bool"))
end

function _resolve_plain_row_index(d::AbstractMacroData, row::Integer)
    nr = nobs(d)
    (1 <= row <= nr) || throw(BoundsError(d, (row, :)))
    return Int(row)
end

_resolve_plain_row_indices(d::AbstractMacroData, ::Colon) = 1:nobs(d)

function _resolve_plain_row_indices(d::AbstractMacroData, rows::AbstractVector{Bool})
    nr = nobs(d)
    length(rows) == nr || throw(ArgumentError(
        "boolean row mask length ($(length(rows))) must match nobs ($nr)",
    ))
    idxs = findall(rows)
    isempty(idxs) && throw(ArgumentError("No rows selected"))
    return idxs
end

function _resolve_plain_row_indices(d::AbstractMacroData, rows::AbstractVector{<:Integer})
    isempty(rows) && throw(ArgumentError("No rows selected"))
    nr = nobs(d)
    idxs = Vector{Int}(undef, length(rows))
    @inbounds for (i, r) in enumerate(rows)
        (1 <= r <= nr) || throw(BoundsError(d, (rows, :)))
        idxs[i] = Int(r)
    end
    return idxs
end

# --- TimeSeriesData Row Resolvers ---

function _resolve_ts_row_index(d::TimeSeriesData, row::Bool)
    throw(ArgumentError("invalid index: $row of type Bool"))
end

function _resolve_ts_row_index(d::TimeSeriesData, row::Integer)
    (1 <= row <= d.T_obs) || throw(BoundsError(d, (row, :)))
    return Int(row)
end

function _find_date_index(dts::_DateVector, target::AbstractString, freq::Frequency=Other)
    idx = if dts isa Vector{String}
        findfirst(==(target), dts)
    else
        findfirst(x -> string(x) == target, dts)
    end
    if idx === nothing && freq != Other
        idx = findfirst(x -> _format_date(x, freq) == target, dts)
    end
    return idx
end

function _find_date_index(dts::_DateVector, target::Union{Dates.Date, Dates.DateTime}, freq::Frequency=Other)
    if dts isa Vector{String}
        tstr = string(target)
        idx = findfirst(==(tstr), dts)
        if idx === nothing && freq != Other
            tfmt = _format_date(target, freq)
            idx = findfirst(==(tfmt), dts)
        end
        return idx
    else
        return findfirst(==(target), dts)
    end
end

function _resolve_ts_row_index(d::TimeSeriesData, row::Union{AbstractString, Dates.Date, Dates.DateTime})
    isempty(d.dates) && throw(ArgumentError("No dates set. Use `with_dates` or `set_dates!` first."))
    idx = _find_date_index(d.dates, row, d.frequency)
    idx === nothing && throw(ArgumentError(
        "Date '$row' not found. Available: $(d.dates[1]):$(d.dates[end])",
    ))
    return idx
end

function _resolve_ts_row_index(d::TimeSeriesData, row)
    throw(ArgumentError("Unsupported row index type: $(typeof(row))"))
end

_resolve_ts_row_indices(d::TimeSeriesData, ::Colon) = 1:d.T_obs

function _resolve_ts_row_indices(d::TimeSeriesData, rows::AbstractVector{Bool})
    length(rows) == d.T_obs || throw(ArgumentError(
        "boolean row mask length ($(length(rows))) must match T_obs ($(d.T_obs))",
    ))
    idxs = findall(rows)
    isempty(idxs) && throw(ArgumentError("No rows selected"))
    return idxs
end

function _resolve_ts_row_indices(d::TimeSeriesData, rows::AbstractVector{<:Integer})
    isempty(rows) && throw(ArgumentError("No rows selected"))
    idxs = Vector{Int}(undef, length(rows))
    @inbounds for (i, r) in enumerate(rows)
        (1 <= r <= d.T_obs) || throw(BoundsError(d, (rows, :)))
        idxs[i] = Int(r)
    end
    return idxs
end

function _resolve_ts_row_indices(d::TimeSeriesData,
                                 rows::Union{AbstractVector{<:AbstractString},
                                             AbstractVector{Dates.Date},
                                             AbstractVector{Dates.DateTime}})
    isempty(d.dates) && throw(ArgumentError("No dates set. Use `with_dates` or `set_dates!` first."))
    isempty(rows) && throw(ArgumentError("No rows selected"))
    idxs = Vector{Int}(undef, length(rows))
    @inbounds for (i, dt) in enumerate(rows)
        idx = _find_date_index(d.dates, dt, d.frequency)
        idx === nothing && throw(ArgumentError("Date '$dt' not found."))
        idxs[i] = idx
    end
    return idxs
end

function _resolve_ts_row_indices(d::TimeSeriesData, rows)
    throw(ArgumentError("Unsupported row index type: $(typeof(rows))"))
end

# --- 2D getindex Methods: TimeSeriesData ---

"""
    Base.getindex(d::TimeSeriesData, rows, cols)

2D indexing on `TimeSeriesData` supporting 4 combinations of row and column selectors:
1. `(collection, collection)` -> returns a sub-`TimeSeriesData` preserving metadata
2. `(collection, single)`     -> returns `Vector{T}` across rows for selected column
3. `(single, collection)`     -> returns `Vector{T}` across columns for selected row
4. `(single, single)`         -> returns scalar `T` element
"""
function Base.getindex(
    d::TimeSeriesData{T},
    rows::_TSRowColl,
    cols::_TSColColl,
) where {T}
    row_idxs = _resolve_ts_row_indices(d, rows)
    col_idxs = _resolve_col_indices(d, cols)
    isempty(row_idxs) && throw(ArgumentError("No rows selected"))
    isempty(col_idxs) && throw(ArgumentError("No columns selected"))
    sub_varnames = d.varnames[col_idxs]
    sub_vd = Dict{String,String}(
        k => d.vardesc[k] for k in sub_varnames if haskey(d.vardesc, k)
    )
    sub_dates = isempty(d.dates) ? similar(d.dates, 0) : d.dates[row_idxs]
    return TimeSeriesData{T}(
        d.data[row_idxs, col_idxs],
        sub_varnames,
        d.frequency,
        d.tcode[col_idxs],
        d.time_index[row_idxs],
        length(row_idxs),
        length(col_idxs),
        d.desc,
        sub_vd,
        copy(d.source_refs),
        sub_dates,
    )
end

function Base.getindex(
    d::TimeSeriesData{T},
    rows::_TSRowColl,
    col::_TSColScalar,
) where {T}
    row_idxs = _resolve_ts_row_indices(d, rows)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idxs, col_idx]
end

function Base.getindex(
    d::TimeSeriesData{T},
    row::_TSRowScalar,
    cols::_TSColColl,
) where {T}
    row_idx = _resolve_ts_row_index(d, row)
    col_idxs = _resolve_col_indices(d, cols)
    return d.data[row_idx, col_idxs]
end

function Base.getindex(
    d::TimeSeriesData{T},
    row::_TSRowScalar,
    col::_TSColScalar,
) where {T}
    row_idx = _resolve_ts_row_index(d, row)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idx, col_idx]
end

# --- Array interface & 2D getindex Methods: CrossSectionData ---

Base.axes(d::CrossSectionData) = (Base.OneTo(d.N_obs), Base.OneTo(d.n_vars))

function Base.axes(d::CrossSectionData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.N_obs), Base.OneTo(d.n_vars)), dim))
    return dim == 1 ? Base.OneTo(d.N_obs) : dim == 2 ? Base.OneTo(d.n_vars) : Base.OneTo(1)
end

Base.firstindex(d::CrossSectionData) = 1

function Base.firstindex(d::CrossSectionData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.N_obs), Base.OneTo(d.n_vars)), dim))
    return 1
end

Base.lastindex(d::CrossSectionData) = d.N_obs * d.n_vars

function Base.lastindex(d::CrossSectionData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.N_obs), Base.OneTo(d.n_vars)), dim))
    return dim == 1 ? d.N_obs : dim == 2 ? d.n_vars : 1
end

function Base.size(d::CrossSectionData, dim::Integer)
    return dim == 1 ? d.N_obs : dim == 2 ? d.n_vars : 1
end

"""
    Base.getindex(d::CrossSectionData, rows, cols)

2D indexing on `CrossSectionData` supporting 4 combinations of row and column selectors:
1. `(collection, collection)` -> returns a sub-`CrossSectionData` preserving metadata
2. `(collection, single)`     -> returns `Vector{T}` across rows for selected column
3. `(single, collection)`     -> returns `Vector{T}` across columns for selected row
4. `(single, single)`         -> returns scalar `T` element
"""
function Base.getindex(
    d::CrossSectionData{T},
    rows::_PlainRowColl,
    cols::_TSColColl,
) where {T}
    row_idxs = _resolve_plain_row_indices(d, rows)
    col_idxs = _resolve_col_indices(d, cols)
    sub_varnames = d.varnames[col_idxs]
    sub_vd = Dict{String,String}(
        k => d.vardesc[k] for k in sub_varnames if haskey(d.vardesc, k)
    )
    sub_lbls = isempty(d.obs_labels) ? String[] : d.obs_labels[row_idxs]
    sub_wts = d.weights === nothing ? nothing : d.weights[row_idxs]
    return CrossSectionData{T}(
        d.data[row_idxs, col_idxs],
        sub_varnames,
        d.obs_id[row_idxs],
        length(row_idxs),
        length(col_idxs),
        d.desc,
        sub_vd,
        copy(d.source_refs),
        sub_lbls,
        sub_wts,
    )
end

function Base.getindex(
    d::CrossSectionData{T},
    rows::_PlainRowColl,
    col::_TSColScalar,
) where {T}
    row_idxs = _resolve_plain_row_indices(d, rows)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idxs, col_idx]
end

function Base.getindex(
    d::CrossSectionData{T},
    row::_PlainRowScalar,
    cols::_TSColColl,
) where {T}
    row_idx = _resolve_plain_row_index(d, row)
    col_idxs = _resolve_col_indices(d, cols)
    return d.data[row_idx, col_idxs]
end

function Base.getindex(
    d::CrossSectionData{T},
    row::_PlainRowScalar,
    col::_TSColScalar,
) where {T}
    row_idx = _resolve_plain_row_index(d, row)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idx, col_idx]
end

# --- Array interface & 2D getindex Methods: PanelData ---

Base.axes(d::PanelData) = (Base.OneTo(d.T_obs), Base.OneTo(d.n_vars))

function Base.axes(d::PanelData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    return dim == 1 ? Base.OneTo(d.T_obs) : dim == 2 ? Base.OneTo(d.n_vars) : Base.OneTo(1)
end

Base.firstindex(d::PanelData) = 1

function Base.firstindex(d::PanelData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    return 1
end

Base.lastindex(d::PanelData) = d.T_obs * d.n_vars

function Base.lastindex(d::PanelData, dim::Integer)
    dim >= 1 || throw(BoundsError((Base.OneTo(d.T_obs), Base.OneTo(d.n_vars)), dim))
    return dim == 1 ? d.T_obs : dim == 2 ? d.n_vars : 1
end

function Base.size(d::PanelData, dim::Integer)
    return dim == 1 ? d.T_obs : dim == 2 ? d.n_vars : 1
end

"""
    Base.getindex(d::PanelData, rows, cols)

2D indexing on `PanelData` supporting 4 combinations of row and column selectors:
1. `(collection, collection)` -> returns a sub-`PanelData` with densely re-indexed groups
   and preserved `time_id`, `time_labels`, `cohort_id`, and variable metadata
2. `(collection, single)`     -> returns `Vector{T}` across rows for selected column
3. `(single, collection)`     -> returns `Vector{T}` across columns for selected row
4. `(single, single)`         -> returns scalar `T` element
"""
function Base.getindex(
    d::PanelData{T},
    rows::_PlainRowColl,
    cols::_TSColColl,
) where {T}
    row_idxs = _resolve_plain_row_indices(d, rows)
    col_idxs = _resolve_col_indices(d, cols)
    sub_varnames = d.varnames[col_idxs]
    sub_vd = Dict{String,String}(
        k => d.vardesc[k] for k in sub_varnames if haskey(d.vardesc, k)
    )
    old_gid = d.group_id[row_idxs]
    kept_orig_groups = sort(unique(old_gid))
    gid_map = Dict{Int,Int}(g => j for (j, g) in enumerate(kept_orig_groups))
    new_gid = Int[gid_map[g] for g in old_gid]
    new_gnames = String[1 <= g <= length(d.group_names) ? d.group_names[g] : string(g)
                        for g in kept_orig_groups]
    n_groups_new = length(kept_orig_groups)
    new_tid = d.time_id[row_idxs]
    balanced = _panel_is_balanced(new_gid, new_tid, n_groups_new)
    new_cid = d.cohort_id === nothing ? nothing : d.cohort_id[row_idxs]
    new_tl = d.time_labels === nothing ? nothing : d.time_labels[row_idxs]
    return PanelData{T}(
        d.data[row_idxs, col_idxs],
        sub_varnames,
        d.frequency,
        d.tcode[col_idxs],
        new_gid,
        new_tid,
        new_cid,
        new_gnames,
        n_groups_new,
        length(col_idxs),
        length(row_idxs),
        balanced,
        d.desc,
        sub_vd,
        copy(d.source_refs),
        new_tl,
    )
end

function Base.getindex(
    d::PanelData{T},
    rows::_PlainRowColl,
    col::_TSColScalar,
) where {T}
    row_idxs = _resolve_plain_row_indices(d, rows)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idxs, col_idx]
end

function Base.getindex(
    d::PanelData{T},
    row::_PlainRowScalar,
    cols::_TSColColl,
) where {T}
    row_idx = _resolve_plain_row_index(d, row)
    col_idxs = _resolve_col_indices(d, cols)
    return d.data[row_idx, col_idxs]
end

function Base.getindex(
    d::PanelData{T},
    row::_PlainRowScalar,
    col::_TSColScalar,
) where {T}
    row_idx = _resolve_plain_row_index(d, row)
    col_idx = _resolve_col_index(d, col)
    return d.data[row_idx, col_idx]
end

# =============================================================================
# Rename
# =============================================================================

"""
    rename_vars!(d::AbstractMacroData, old => new)
    rename_vars!(d::AbstractMacroData, names::AbstractVector)

Rename variables in a data container. With a `Pair`, renames a single variable
selected by index (`Int`), `Symbol`, or `AbstractString` to `String(new)`.
With an `AbstractVector` of `Symbol`/`AbstractString`, replaces all variable names.
Also updates `vardesc` keys.
"""
function rename_vars!(d::AbstractMacroData,
                      pair::Pair{<:Union{Int,Symbol,AbstractString},<:Union{Symbol,AbstractString}})
    idx = _resolve_col_index(d, pair.first)
    old_name = d.varnames[idx]
    new_name = String(pair.second)
    if new_name != old_name && new_name in d.varnames
        throw(ArgumentError("rename_vars!: duplicate variable name '$new_name'"))
    end
    d.varnames[idx] = new_name
    if old_name != new_name && haskey(d.vardesc, old_name)
        d.vardesc[new_name] = pop!(d.vardesc, old_name)
    end
    d
end

function rename_vars!(d::AbstractMacroData, names::AbstractVector{<:Union{Symbol,AbstractString}})
    length(names) != d.n_vars && throw(ArgumentError("names length must match n_vars"))
    new_names = String[String(nm) for nm in names]
    allunique(new_names) || throw(ArgumentError(
        "rename_vars!: duplicate variable names are not allowed: $new_names"))
    old_set = Set(d.varnames)
    new_vardesc = Dict{String,String}(k => v for (k, v) in d.vardesc if !(k in old_set))
    for (old, new) in zip(d.varnames, new_names)
        if haskey(d.vardesc, old)
            new_vardesc[new] = d.vardesc[old]
        end
    end
    empty!(d.vardesc)
    merge!(d.vardesc, new_vardesc)
    copy!(d.varnames, new_names)
    d
end

# =============================================================================
# Setters
# =============================================================================

"""
    set_time_index!(d::TimeSeriesData, idx::Vector{Int}) -> TimeSeriesData

Overwrite the integer time index of `d` in place and return `d`.

# Arguments
- `d::TimeSeriesData`: time-series data container to update.
- `idx::Vector{Int}`: replacement integer time identifiers of length `d.T_obs`.

# Throws
- `ArgumentError`: if `length(idx) != d.T_obs`.
"""
function set_time_index!(d::TimeSeriesData, idx::Vector{Int})
    length(idx) != d.T_obs && throw(ArgumentError("time_index length must match T_obs"))
    copy!(d.time_index, idx)
    d
end

"""
    set_obs_id!(d::CrossSectionData, ids::Vector{Int}) -> CrossSectionData

Overwrite the observation identifiers of `d` in place and return `d`.

# Arguments
- `d::CrossSectionData`: cross-sectional data container to update.
- `ids::Vector{Int}`: replacement integer observation identifiers of length `d.N_obs`.

# Throws
- `ArgumentError`: if `length(ids) != d.N_obs`.
"""
function set_obs_id!(d::CrossSectionData, ids::Vector{Int})
    length(ids) != d.N_obs && throw(ArgumentError("obs_id length must match N_obs"))
    copy!(d.obs_id, ids)
    d
end

"""
    with_dates(d::TimeSeriesData{T}, dates) -> TimeSeriesData{T}

Return a new [`TimeSeriesData`](@ref) with updated date labels or typed calendar dates
(`Vector{String}`, `Vector{Dates.Date}`, `Vector{Dates.DateTime}`, or empty vector to clear).
Unlike [`set_dates!`](@ref), `with_dates` works across date element types (e.g., upgrading
from empty `String[]` to `Vector{Dates.Date}`) without mutating the original container.

# Examples
```julia
using Dates
d = TimeSeriesData(randn(4, 2))
d2 = with_dates(d, Date(2020, 1, 1):Month(3):Date(2020, 10, 1))
dates(d2)
```
"""
function with_dates(d::TimeSeriesData{T}, dt::_DateInput) where {T}
    new_dt = _normalize_dates(dt, d.T_obs, d.frequency)
    return TimeSeriesData{T}(
        copy(d.data), copy(d.varnames), d.frequency, copy(d.tcode), copy(d.time_index),
        d.T_obs, d.n_vars, d.desc, copy(d.vardesc), copy(d.source_refs), new_dt,
    )
end

"""
    set_dates!(d::TimeSeriesData, dates) -> TimeSeriesData

Set or replace the calendar dates on `d` in place (`Vector{String}`, `Vector{Date}`,
`Vector{DateTime}`, numeric/fractional period vectors, or empty vector / `nothing` to clear).
Upgrades the underlying `d.dates` storage seamlessly across date element types (e.g.,
upgrading a default `String[]`-initialized `TimeSeriesData` to `Vector{Date}`).

# Examples
```julia
d = TimeSeriesData(randn(4, 2))
set_dates!(d, ["2020Q1", "2020Q2", "2020Q3", "2020Q4"])
dates(d)  # ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]
```
"""
function set_dates!(d::TimeSeriesData, dt::_DateInput)
    dt_norm = _normalize_dates(dt, d.T_obs, d.frequency)
    if typeof(d.dates) === typeof(dt_norm)
        resize!(d.dates, length(dt_norm))
        copy!(d.dates, dt_norm)
    else
        d.dates = dt_norm
    end
    return d
end

"""
    with_desc(d::AbstractMacroData, text::AbstractString) -> AbstractMacroData

Return a new data container of the same type with its dataset description replaced
by `String(text)`. Does not mutate the original container.

# Examples
```julia
d = TimeSeriesData(randn(100, 3))
d2 = with_desc(d, "US macroeconomic quarterly data 1959-2024")
desc(d2)  # "US macroeconomic quarterly data 1959-2024"
```
"""
function with_desc(d::TimeSeriesData{T}, text::AbstractString) where {T}
    TimeSeriesData{T}(copy(d.data), copy(d.varnames), d.frequency, copy(d.tcode),
                      copy(d.time_index), d.T_obs, d.n_vars, String(text),
                      copy(d.vardesc), copy(d.source_refs), copy(d.dates))
end

function with_desc(d::PanelData{T}, text::AbstractString) where {T}
    PanelData{T}(copy(d.data), copy(d.varnames), d.frequency, copy(d.tcode),
                 copy(d.group_id), copy(d.time_id),
                 d.cohort_id === nothing ? nothing : copy(d.cohort_id),
                 copy(d.group_names), d.n_groups, d.n_vars, d.T_obs, d.balanced,
                 String(text), copy(d.vardesc), copy(d.source_refs),
                 d.time_labels === nothing ? nothing : copy(d.time_labels))
end

function with_desc(d::CrossSectionData{T}, text::AbstractString) where {T}
    CrossSectionData{T}(copy(d.data), copy(d.varnames), copy(d.obs_id), d.N_obs, d.n_vars,
                        String(text), copy(d.vardesc), copy(d.source_refs),
                        copy(d.obs_labels),
                        d.weights === nothing ? nothing : copy(d.weights))
end

"""
    set_desc!(d::AbstractMacroData, text::AbstractString) -> AbstractMacroData

Return a new container with updated dataset description `text` (delegates to
[`with_desc`](@ref) since `desc` is an immutable `String` field in v2.0+).

# Examples
```julia
d = TimeSeriesData(randn(100, 3))
d = set_desc!(d, "US macroeconomic quarterly data 1959-2024")
desc(d)  # "US macroeconomic quarterly data 1959-2024"
```
"""
set_desc!(d::AbstractMacroData, text::AbstractString) = with_desc(d, text)

"""
    set_vardesc!(d::AbstractMacroData, name::Union{Int,Symbol,AbstractString}, text::AbstractString)

Set the description for a single variable (by column index, `Symbol`, or `String`).
The variable must exist in the data.

# Examples
```julia
d = TimeSeriesData(randn(100, 2); varnames=["GDP", "CPI"])
set_vardesc!(d, "GDP", "Real Gross Domestic Product, seasonally adjusted")
set_vardesc!(d, :CPI, "Consumer Price Index for All Urban Consumers")
vardesc(d, "GDP")  # "Real Gross Domestic Product, seasonally adjusted"
```
"""
function set_vardesc!(d::AbstractMacroData, name::Union{Int,Symbol,AbstractString}, text::AbstractString)
    idx = _resolve_col_index(d, name)
    d.vardesc[d.varnames[idx]] = String(text)
    d
end

"""
    set_vardesc!(d::AbstractMacroData, descriptions::Dict{String,String})

Set descriptions for multiple variables at once. All keys must be valid variable names.

# Examples
```julia
set_vardesc!(d, Dict("GDP" => "Real GDP", "CPI" => "Consumer prices"))
```
"""
function set_vardesc!(d::AbstractMacroData, descriptions::Dict{String,String})
    for name in keys(descriptions)
        name ∈ d.varnames || throw(ArgumentError(
            "Variable '$name' not found. Available: $(d.varnames)"))
    end
    merge!(d.vardesc, descriptions)
    d
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, d::TimeSeriesData{T}) where {T}
    print(io, "TimeSeriesData{$T}: $(d.T_obs) obs × $(d.n_vars) vars")
    if d.frequency != Other
        print(io, " ($(d.frequency))")
    end
    if d.n_vars <= 10
        print(io, " [", join(d.varnames, ", "), "]")
    end
    if !isempty(d.desc)
        print(io, "\n  ", d.desc)
    end
end

function Base.show(io::IO, ::MIME"text/plain", d::TimeSeriesData{T}) where {T}
    show(io, d)
end

function Base.show(io::IO, d::PanelData{T}) where {T}
    print(io, "PanelData{$T}: $(d.T_obs) obs × $(d.n_vars) vars, $(d.n_groups) groups")
    if d.frequency != Other
        print(io, " ($(d.frequency))")
    end
    print(io, d.balanced ? " [balanced]" : " [unbalanced]")
    if d.cohort_id !== nothing
        n_cohorts = length(unique(d.cohort_id))
        print(io, ", $n_cohorts cohorts")
    end
    if !isempty(d.desc)
        print(io, "\n  ", d.desc)
    end
end

function Base.show(io::IO, ::MIME"text/plain", d::PanelData{T}) where {T}
    show(io, d)
end

function Base.show(io::IO, d::CrossSectionData{T}) where {T}
    print(io, "CrossSectionData{$T}: $(d.N_obs) obs × $(d.n_vars) vars")
    if d.n_vars <= 10
        print(io, " [", join(d.varnames, ", "), "]")
    end
    if !isempty(d.desc)
        print(io, "\n  ", d.desc)
    end
end

function Base.show(io::IO, ::MIME"text/plain", d::CrossSectionData{T}) where {T}
    show(io, d)
end

# =============================================================================
# Size and iteration helpers
# =============================================================================

Base.size(d::TimeSeriesData) = (d.T_obs, d.n_vars)
Base.size(d::PanelData) = (d.T_obs, d.n_vars)
Base.size(d::CrossSectionData) = (d.N_obs, d.n_vars)
Base.length(d::TimeSeriesData) = d.T_obs * d.n_vars
Base.length(d::PanelData) = d.T_obs * d.n_vars
Base.length(d::CrossSectionData) = d.N_obs * d.n_vars
