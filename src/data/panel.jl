# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel data support for MacroEconometricModels.jl — `xtset`,
balanced/unbalanced detection, group extraction.
"""

"""
    _panel_is_balanced(group_id, time_id, n_groups) -> Bool

Return `true` iff `n_groups ≥ 1`, no entity is empty or has duplicate time periods,
and every entity `1:n_groups` is observed over the **exact same aligned set** of
time periods (not merely equal row counts).
"""
function _panel_is_balanced(group_id::AbstractVector{Int},
                            time_id::AbstractVector{Int},
                            n_groups::Int)
    n_groups <= 0 && return false
    isempty(group_id) && return false
    group_times = [Int[] for _ in 1:n_groups]
    @inbounds for i in eachindex(group_id, time_id)
        g = group_id[i]
        (1 <= g <= n_groups) || return false
        push!(group_times[g], time_id[i])
    end
    ref = sort!(group_times[1])
    isempty(ref) && return false
    @inbounds for i in 2:length(ref)
        ref[i] == ref[i - 1] && return false
    end
    for g in 2:n_groups
        gt = sort!(group_times[g])
        gt == ref || return false
    end
    return true
end

# =============================================================================
# xtset — construct PanelData from DataFrame
# =============================================================================

"""
    xtset(df::DataFrame, group_col, time_col;
          varnames=nothing, frequency=Other, tcode=nothing,
          desc="", vardesc=nothing, cohort=nothing) -> PanelData{Float64}

Construct a `PanelData` container from a DataFrame (`xtset`).

Extracts all numeric columns (excluding `group_col`, `time_col`, and `cohort`),
sorts by (group, time), validates no duplicate (group, time) pairs, and detects
whether the panel is balanced.

# Arguments
- `df::DataFrame` — input data
- `group_col::Union{Symbol,AbstractString}` — column name identifying groups (entities)
- `time_col::Union{Symbol,AbstractString}` — column name identifying time periods

# Keyword Arguments
- `varnames::Union{Vector{String},Nothing}=nothing` — override variable names (default: column names)
- `frequency::Frequency=Other` — data frequency (default: `Other`)
- `tcode::Union{Vector{Int},Nothing}=nothing` — transformation codes per variable
- `desc::String=""` — optional dataset description
- `vardesc::Union{Dict{String,String},Nothing}=nothing` — per-variable descriptions keyed by variable name
- `cohort::Union{Symbol,AbstractString,Nothing}=nothing` — column name identifying treatment-cohort adoption
  periods (default: `nothing`). Stored in the same integer encoding as `time_id`
  so DiD estimators can compare `cohort_id` to `time_id` directly. Convention:
  `0` (and missing) = never-treated; every other value is an adoption period, including
  negative ones on event-time panels. Calendar-year cohorts (e.g. `2004`) are kept as-is
  when times are integer years — they are **not** rank-encoded. Values that match no
  sample period (out-of-window adoption years, categorical group labels for
  `absorb=:cohort`) are stored verbatim and warned about once.

# Examples
```julia
using DataFrames
df = DataFrame(id=repeat(1:3, inner=50), t=repeat(1:50, 3),
               x=randn(150), y=randn(150))
pd = xtset(df, :id, :t)
```
"""
function xtset(df::DataFrame, group_col::Union{Symbol,AbstractString},
               time_col::Union{Symbol,AbstractString};
               varnames::Union{Vector{String},Nothing}=nothing,
               frequency::Frequency=Other,
               tcode::Union{Vector{Int},Nothing}=nothing,
               desc::String="",
               vardesc::Union{Dict{String,String},Nothing}=nothing,
               cohort::Union{Symbol,AbstractString,Nothing}=nothing)
    gcol = Symbol(group_col)
    tcol = Symbol(time_col)
    ccol = cohort === nothing ? nothing : Symbol(cohort)
    hasproperty(df, gcol) || throw(ArgumentError("Column :$gcol not found in DataFrame"))
    hasproperty(df, tcol) || throw(ArgumentError("Column :$tcol not found in DataFrame"))

    # Sort by (group, time)
    sorted = sort(df, [gcol, tcol])

    # Validate cohort column if specified
    if ccol !== nothing
        hasproperty(df, ccol) || throw(ArgumentError("Column :$ccol not found in DataFrame"))
    end

    # Extract numeric columns excluding group, time, and cohort
    exclude = Set([string(gcol), string(tcol)])
    if ccol !== nothing
        push!(exclude, string(ccol))
    end
    num_cols = [n for n in names(sorted)
                if n ∉ exclude && eltype(sorted[!, n]) <: Union{Missing, Number}]
    isempty(num_cols) && throw(DataValidationError("No numeric variable columns found"))

    n_vars = length(num_cols)
    T_total = nrow(sorted)

    # Build data matrix
    mat = Matrix{Float64}(undef, T_total, n_vars)
    for (j, col) in enumerate(num_cols)
        for i in 1:T_total
            v = sorted[i, col]
            mat[i, j] = ismissing(v) ? NaN : Float64(v)
        end
    end

    # Group and time IDs
    raw_groups = sorted[!, gcol]
    raw_times = sorted[!, tcol]

    # Map groups to integer IDs
    unique_groups = unique(raw_groups)
    group_map = Dict(g => i for (i, g) in enumerate(unique_groups))
    group_id = [group_map[g] for g in raw_groups]
    group_names = [string(g) for g in unique_groups]
    n_groups = length(unique_groups)

    # Map times to integer IDs. Integer times (e.g. calendar years) are kept
    # verbatim so DiD estimators can compare cohort adoption periods against
    # time_id directly. Non-integer times are ranked 1..T and their original
    # labels/dates are preserved in `time_labels`.
    times_are_integer = eltype(raw_times) <: Integer
    local time_map  # used below for non-integer cohort mapping
    local tlabels::_OptionalDateVector
    if times_are_integer
        time_id = Int.(raw_times)
        time_map = nothing
        tlabels = nothing
    else
        unique_times = sort(unique(raw_times))
        et_t = Base.nonmissingtype(eltype(raw_times))
        # Map regular parseable calendar labels onto an exact calendar-spaced integer
        # period grid (e.g. 2020Q1, 2020Q2, 2020Q4 -> [1, 2, 4]) so interior gaps are
        # preserved in time_id and step=:unit matches lag_data/lead_data/diff_data.
        cal_coords = nothing
        if !any(ismissing, raw_times) &&
           (et_t <: Dates.Date || et_t <: Dates.DateTime || et_t <: AbstractString)
            u_vec = if et_t <: Dates.Date
                Dates.Date[Dates.Date(t) for t in unique_times]
            elseif et_t <: Dates.DateTime
                Dates.DateTime[Dates.DateTime(t) for t in unique_times]
            else
                String[String(t) for t in unique_times]
            end
            parsed = _gr_parse_dates_to_coords(u_vec, frequency)
            if parsed !== nothing && allunique(parsed[1])
                cal_coords = parsed[1]
            end
        end
        if cal_coords !== nothing
            c0 = minimum(cal_coords)
            time_map = Dict(unique_times[i] => 1 + (cal_coords[i] - c0) for i in eachindex(unique_times))
        else
            time_map = Dict(t => i for (i, t) in enumerate(unique_times))
        end
        time_id = [time_map[t] for t in raw_times]
        if et_t <: Dates.Date && !any(ismissing, raw_times)
            tlabels = Dates.Date[Dates.Date(t) for t in raw_times]
        elseif et_t <: Dates.DateTime && !any(ismissing, raw_times)
            tlabels = Dates.DateTime[Dates.DateTime(t) for t in raw_times]
        elseif et_t <: Real && !(et_t <: Bool) && !any(ismissing, raw_times)
            tlabels = _format_period_vector(Float64[Float64(t) for t in raw_times], frequency)
        else
            tlabels = String[string(t) for t in raw_times]
        end
    end
    valid_time_values = Set(time_id)

    # Validate: no duplicate (group, time) pairs
    seen = Set{Tuple{Int,Int}}()
    for i in 1:T_total
        pair = (group_id[i], time_id[i])
        pair ∈ seen && throw(DataValidationError(
            "Duplicate (group, time) pair: group=$(group_names[group_id[i]]), time=$(time_id[i])"))
        push!(seen, pair)
    end

    # Detect balanced/unbalanced (exact aligned time-period set across all entities)
    balanced = _panel_is_balanced(group_id, time_id, n_groups)

    vn = something(varnames, num_cols)
    length(vn) != n_vars && throw(ArgumentError("varnames length must match n_vars"))
    tc = something(tcode, ones(Int, n_vars))
    length(tc) != n_vars && throw(ArgumentError("tcode length must match n_vars"))

    vd = something(vardesc, Dict{String,String}())

    # Extract cohort IDs if specified.
    # DiD consumers compare cohort_id to time_id as adoption periods, so we
    # must store values in the same integer encoding as time_id — NOT ranks of
    # unique cohort labels. Convention: 0 (and missing) = never-treated; every
    # other value is an adoption period in the time_id scale, INCLUDING negative
    # ones (event-time panels are indexed from a negative period).
    cohort_id_vec = if ccol !== nothing
        raw_cohorts = sorted[!, ccol]
        mapped = Vector{Int}(undef, T_total)
        unmatched = Set{Any}()
        for i in 1:T_total
            c = raw_cohorts[i]
            if ismissing(c) || (c isa Number && (isnan(c) || isinf(c))) ||
               (c isa Number && iszero(c))
                mapped[i] = 0
                continue
            end
            # Map into time_id encoding: prefer an exact key match in the raw-time →
            # rank map, else read c as an already-ranked integer period.
            local cid::Int
            if time_map !== nothing && haskey(time_map, c)
                cid = time_map[c]
            elseif c isa Number
                cid = Int(round(Float64(c)))
            else
                throw(ArgumentError(
                    "Cohort value $c (::$(typeof(c))) is neither numeric nor a value of " *
                    "the time column, so it cannot be encoded as an adoption period"))
            end
            # Out-of-sample adoption periods and categorical group labels are kept
            # verbatim (absorb=:cohort consumes them); only DiD grouping needs them
            # to land on a sample period.
            cid ∉ valid_time_values && push!(unmatched, c)
            mapped[i] = cid
        end
        if !isempty(unmatched)
            @warn "Cohort value(s) $(join(sort!(collect(unmatched); by=string), ", ")) do " *
                  "not match any period in the sample. They are stored as given (usable as " *
                  "categorical group labels, e.g. absorb=:cohort), but DiD estimators will " *
                  "not form a treatment group for them. Adoption periods must use the same " *
                  "encoding as time_id, with 0 for never-treated."
        end
        # 0 is the never-treated sentinel, so on a panel whose periods include 0 — an
        # event-time layout centred on the treatment date — "adopted at period 0" and
        # "never treated" are the same stored value and cannot be told apart downstream.
        # Negative adoption periods on such a panel are fine; only 0 is ambiguous. (#598)
        if 0 in valid_time_values && any(iszero, mapped)
            @warn "Cohort value 0 is the never-treated sentinel, but 0 is also a period of " *
                  "this panel, so units adopting at period 0 are indistinguishable from " *
                  "never-treated ones and DiD estimators will treat them as controls. " *
                  "Shift the time axis (e.g. periods 1:T) so that 0 is reserved."
        end
        mapped
    else
        nothing
    end

    PanelData{Float64}(mat, vn, frequency, tc, group_id, time_id,
                        cohort_id_vec, group_names, n_groups, n_vars, T_total, balanced,
                        desc, vd, Symbol[], tlabels)
end

"""
    PanelData(df::DataFrame, group_col, time_col; kwargs...) -> PanelData{Float64}

Construct a [`PanelData`](@ref) container directly from a `DataFrame`. Delegates to
[`xtset`](@ref).
"""
PanelData(df::DataFrame, group_col::Union{Symbol,AbstractString},
          time_col::Union{Symbol,AbstractString}; kwargs...) =
    xtset(df, group_col, time_col; kwargs...)

# =============================================================================
# Panel accessors
# =============================================================================

"""
    isbalanced(d::PanelData) -> Bool

Return `true` if every entity in `d` is observed over the exact same aligned set of
time periods (verified against `d.group_id` and `d.time_id`).

# Arguments
- `d::PanelData`: panel data container.

# Returns
- `Bool`: `true` iff all entities share the exact same non-empty set of time periods.
"""
isbalanced(d::PanelData) = _panel_is_balanced(d.group_id, d.time_id, d.n_groups)

"""
    groups(d::PanelData) -> Vector{String}

Return the entity (group) names in panel container `d`.

# Arguments
- `d::PanelData`: panel data container.

# Returns
- `Vector{String}`: ordered group names matching `1:d.n_groups`.
"""
groups(d::PanelData) = d.group_names

"""
    ngroups(d::PanelData) -> Int

Return the number of distinct entities (groups) in panel container `d`.

# Arguments
- `d::PanelData`: panel data container.

# Returns
- `Int`: number of groups (`d.n_groups`).
"""
ngroups(d::PanelData) = d.n_groups

"""
    group_data(d::PanelData, g) -> TimeSeriesData

Extract data for a single group as a `TimeSeriesData` container.

`g` can be an integer group index or a string group name.

# Examples
```julia
pd = xtset(df, :id, :t)
g1 = group_data(pd, 1)       # by index
g1 = group_data(pd, "1")     # by name
```
"""
function group_data(d::PanelData{T}, g::Int) where {T}
    1 <= g <= d.n_groups || throw(ArgumentError("Group index $g out of range 1:$(d.n_groups)"))
    rows = findall(==(g), d.group_id)
    if length(rows) > 1 && !issorted(rows; by = i -> d.time_id[i])
        sort!(rows; by = i -> d.time_id[i])
    end
    ti = d.time_id[rows]
    dt = if d.time_labels !== nothing
        d.time_labels[rows]
    elseif !isempty(ti) && ((all(y -> 1000 <= y <= 3000, ti)) || (d.frequency == Yearly && minimum(ti) >= 100))
        String[string(y) for y in ti]
    else
        nothing
    end
    TimeSeriesData(d.data[rows, :];
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=copy(d.tcode),
                   time_index=ti,
                   desc=desc(d),
                   vardesc=copy(d.vardesc),
                   source_refs=copy(d.source_refs),
                   dates=dt)
end

function group_data(d::PanelData{T}, g::Union{Symbol,AbstractString}) where {T}
    gstr = String(g)
    idx = findfirst(==(gstr), d.group_names)
    idx === nothing && throw(ArgumentError("Group '$gstr' not found. Available: $(d.group_names)"))
    group_data(d, idx)
end

# =============================================================================
# PanelSummary & panel_summary (API-02 / #1024)
# =============================================================================

"""
    PanelSummary

Structured summary of a [`PanelData`](@ref) container's panel dimensions and balance status.

# Fields
- `n_groups::Int`: number of cross-sectional groups
- `T_obs::Int`: total panel observations
- `n_vars::Int`: number of variables
- `balanced::Bool`: whether all groups share the exact same aligned set of time periods
- `min_obs::Int`: minimum observations per group
- `avg_obs::Float64`: mean observations per group
- `max_obs::Int`: maximum observations per group
- `varnames::Vector{String}`: variable names
- `n_cohorts::Union{Int,Nothing}`: number of distinct cohort IDs (or `nothing` if unset)
- `frequency::Frequency`: data frequency
"""
struct PanelSummary
    n_groups::Int
    T_obs::Int
    n_vars::Int
    balanced::Bool
    min_obs::Int
    avg_obs::Float64
    max_obs::Int
    varnames::Vector{String}
    n_cohorts::Union{Int,Nothing}
    frequency::Frequency
end

function Base.show(io::IO, s::PanelSummary)
    if get(io, :compact, false)
        print(io, "PanelSummary($(s.n_groups) groups, $(s.T_obs) obs, ",
              s.balanced ? "balanced" : "unbalanced", ")")
        return nothing
    end
    println(io, "Panel Structure: $(s.n_groups) groups, $(s.T_obs) total observations")
    println(io, "  Balance: ", s.balanced ? "balanced" : "unbalanced")
    println(io, "  Obs/group: min=$(s.min_obs), avg=$(round(s.avg_obs, digits=1)), max=$(s.max_obs)")
    println(io, "  Variables: ", join(s.varnames, ", "))
    if s.n_cohorts !== nothing
        println(io, "  Cohorts: $(s.n_cohorts)")
    end
    if s.frequency != Other
        println(io, "  Frequency: $(s.frequency)")
    end
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", s::PanelSummary) = show(io, s)
report(s::PanelSummary) = show(stdout, s)
report(io::IO, s::PanelSummary) = show(io, s)

"""
    panel_summary(d::PanelData) -> PanelSummary
    panel_summary(io::IO, d::PanelData) -> PanelSummary

Compute a structured [`PanelSummary`](@ref) of the panel structure (number of groups,
observations per group, balance status, variables, cohorts, and frequency).
The 1-argument method is side-effect free; the 2-argument method also prints to `io`.

# Examples
```julia
pd = xtset(df, :id, :t)
ps = panel_summary(pd)
```
"""
function panel_summary(d::PanelData)
    obs_per_group = [count(==(g), d.group_id) for g in 1:d.n_groups]
    min_obs = isempty(obs_per_group) ? 0 : minimum(obs_per_group)
    max_obs = isempty(obs_per_group) ? 0 : maximum(obs_per_group)
    avg_obs = isempty(obs_per_group) ? 0.0 : Float64(mean(obs_per_group))
    n_cohorts = d.cohort_id === nothing ? nothing : length(unique(d.cohort_id))
    return PanelSummary(d.n_groups, d.T_obs, d.n_vars, isbalanced(d),
                        min_obs, avg_obs, max_obs, copy(d.varnames),
                        n_cohorts, d.frequency)
end

function panel_summary(io::IO, d::PanelData)
    s = panel_summary(d)
    show(io, s)
    return s
end

# =============================================================================
# balance_panel — Fill missing data using DFM-based nowcasting
# =============================================================================

# Internal helper: detect strictly binary {0, 1} observed values in a vector/view
function _panel_is_binary_col(col::AbstractVector{T}) where {T<:AbstractFloat}
    seen_any = false
    @inbounds for x in col
        if isfinite(x)
            seen_any = true
            (x == zero(T) || x == one(T)) || return false
        end
    end
    return seen_any
end

# Internal helper: match a string/Date/DateTime window endpoint against a panel time label
function _panel_label_key(lbl, freq::Frequency)
    return lbl isa Dates.Date ? _format_date(lbl, freq) :
           lbl isa Dates.DateTime ? _format_date(lbl, freq) :
           String(lbl)
end

function _panel_window_mask(pd::PanelData, window)::Vector{Bool}
    window === nothing && return trues(pd.T_obs)
    if window isa AbstractVector{<:Integer} && !(window isa AbstractVector{Bool})
        wset = Set{Int}(Int(x) for x in window)
        return Bool[pd.time_id[i] in wset for i in 1:pd.T_obs]
    elseif window isa Pair
        lo, hi = window
        if lo isa Bool || hi isa Bool
            throw(ArgumentError("window endpoints cannot be Bool"))
        elseif lo isa Integer && hi isa Integer
            lo <= hi || throw(ArgumentError("window start ($lo) must be <= end ($hi)"))
            return Bool[Int(lo) <= pd.time_id[i] <= Int(hi) for i in 1:pd.T_obs]
        elseif (lo isa Union{AbstractString,Dates.Date,Dates.DateTime}) &&
               (hi isa Union{AbstractString,Dates.Date,Dates.DateTime})
            t_unique = sort(unique(pd.time_id))
            lbl_map = Dict{Int,Any}()
            if pd.time_labels !== nothing
                @inbounds for i in 1:pd.T_obs
                    haskey(lbl_map, pd.time_id[i]) || (lbl_map[pd.time_id[i]] = pd.time_labels[i])
                end
            end
            use_date = (lo isa Union{Dates.Date,Dates.DateTime}) && (hi isa Union{Dates.Date,Dates.DateTime}) &&
                       pd.time_labels !== nothing && eltype(pd.time_labels) <: Union{Dates.Date,Dates.DateTime}
            if use_date
                lo_dt = Dates.Date(lo)
                hi_dt = Dates.Date(hi)
                lo_dt <= hi_dt || throw(ArgumentError("window start ($lo) must be <= end ($hi)"))
                keep_t = Set{Int}(t for t in t_unique if lo_dt <= Dates.Date(lbl_map[t]) <= hi_dt)
            else
                lo_s = lo isa AbstractString ? String(lo) : _format_date(lo, pd.frequency)
                hi_s = hi isa AbstractString ? String(hi) : _format_date(hi, pd.frequency)
                t_strs = String[haskey(lbl_map, t) ? _panel_label_key(lbl_map[t], pd.frequency) : string(t)
                                for t in t_unique]
                lo_idx = findfirst(==(lo_s), t_strs)
                hi_idx = findlast(==(hi_s), t_strs)
                if lo_idx !== nothing && hi_idx !== nothing
                    lo_idx <= hi_idx || throw(ArgumentError("window start ($lo) must be <= end ($hi)"))
                    keep_t = Set{Int}(t_unique[lo_idx:hi_idx])
                else
                    lo_s <= hi_s || throw(ArgumentError("window start ($lo) must be <= end ($hi)"))
                    keep_t = Set{Int}(t_unique[j] for j in eachindex(t_unique) if lo_s <= t_strs[j] <= hi_s)
                end
            end
            return Bool[pd.time_id[i] in keep_t for i in 1:pd.T_obs]
        else
            throw(ArgumentError("Unsupported window Pair endpoint types: ($(typeof(lo)), $(typeof(hi)))"))
        end
    else
        throw(ArgumentError("window must be nothing, a Pair, or an integer range/vector; got $(typeof(window))"))
    end
end

# Internal helper: align panel onto common periods across entities (non-imputing)
function _panel_align_intersect(pd::PanelData{T}; min_periods::Int=1) where {T}
    group_tsets = [Set{Int}() for _ in 1:pd.n_groups]
    @inbounds for i in 1:pd.T_obs
        push!(group_tsets[pd.group_id[i]], pd.time_id[i])
    end
    nonempty_groups = Int[g for g in 1:pd.n_groups if length(group_tsets[g]) >= min_periods && !isempty(group_tsets[g])]
    isempty(nonempty_groups) &&
        throw(DataValidationError("balance_panel: no entities satisfy min_periods=$min_periods"))

    if isbalanced(pd) && length(nonempty_groups) == pd.n_groups
        return pd
    end

    common = reduce(intersect, group_tsets[nonempty_groups])
    if !isempty(common)
        length(common) >= min_periods ||
            throw(DataValidationError("balance_panel: common period overlap ($(length(common))) < min_periods ($min_periods)"))
        keep_groups = Set(nonempty_groups)
        keep_rows = Bool[(pd.group_id[i] ∈ keep_groups) && (pd.time_id[i] ∈ common)
                         for i in 1:pd.T_obs]
        return _panel_subset_rows(pd, keep_rows)
    elseif length(nonempty_groups) == 1
        keep_rows = Bool[pd.group_id[i] == nonempty_groups[1] for i in 1:pd.T_obs]
        return _panel_subset_rows(pd, keep_rows)
    else
        # Disjoint entity spans: drop incomplete/disjoint entities by finding the
        # maximum-coverage common period set across at least 2 entities.
        period_groups = Dict{Int,Vector{Int}}()
        for g in nonempty_groups
            for t in group_tsets[g]
                push!(get!(period_groups, t, Int[]), g)
            end
        end
        max_cov = maximum(length, values(period_groups))
        max_cov < 2 && throw(DataValidationError(
            "balance_panel: entities have no overlapping time periods to form a balanced panel"))

        best_groups = Int[]
        best_common = Set{Int}()
        for (_, gs) in period_groups
            length(gs) == max_cov || continue
            csub = reduce(intersect, group_tsets[gs])
            if length(csub) > length(best_common)
                best_groups = gs
                best_common = csub
            end
        end
        length(best_common) >= min_periods ||
            throw(DataValidationError("balance_panel: maximum overlapping period span ($(length(best_common))) < min_periods ($min_periods)"))
        dropped = setdiff(nonempty_groups, best_groups)
        if !isempty(dropped)
            @warn "balance_panel: dropping $(length(dropped)) entity/entities with disjoint " *
                  "time periods to form a balanced panel over $(length(best_common)) common periods."
        end
        keep_gset = Set(best_groups)
        keep_rows = Bool[(pd.group_id[i] ∈ keep_gset) && (pd.time_id[i] ∈ best_common)
                         for i in 1:pd.T_obs]
        return _panel_subset_rows(pd, keep_rows)
    end
end

# Internal helper: expand panel onto full sorted G × T Cartesian grid with NaN padding
function _panel_pad_nan(pd::PanelData{T}; min_periods::Int=1) where {T}
    group_counts = zeros(Int, pd.n_groups)
    @inbounds for i in 1:pd.T_obs
        group_counts[pd.group_id[i]] += 1
    end
    kept_orig = Int[g for g in 1:pd.n_groups if group_counts[g] >= min_periods && group_counts[g] > 0]
    isempty(kept_orig) &&
        throw(DataValidationError("balance_panel: no entities satisfy min_periods=$min_periods"))
    gid_map = Dict{Int,Int}(g => j for (j, g) in enumerate(kept_orig))
    kept_gset = Set(kept_orig)

    all_times = sort!(unique(Int[pd.time_id[i] for i in 1:pd.T_obs if pd.group_id[i] in kept_gset]))
    isempty(all_times) && throw(DataValidationError("balance_panel: panel has no time periods"))
    tid_map = Dict{Int,Int}(t => j for (j, t) in enumerate(all_times))

    G = length(kept_orig)
    T_grid = length(all_times)
    N_out = G * T_grid
    new_data = fill(T(NaN), N_out, pd.n_vars)
    new_gid = Vector{Int}(undef, N_out)
    new_tid = Vector{Int}(undef, N_out)
    @inbounds for gi in 1:G, ti in 1:T_grid
        row = (gi - 1) * T_grid + ti
        new_gid[row] = gi
        new_tid[row] = all_times[ti]
    end

    cohort_by_g = pd.cohort_id === nothing ? nothing : fill(0, G)
    cohort_seen = pd.cohort_id === nothing ? nothing : falses(G)
    tlabel_map = if pd.time_labels === nothing
        nothing
    else
        Dict{Int,eltype(pd.time_labels)}()
    end

    @inbounds for i in 1:pd.T_obs
        og = pd.group_id[i]
        og in kept_gset || continue
        gi = gid_map[og]
        ti = tid_map[pd.time_id[i]]
        row = (gi - 1) * T_grid + ti
        for j in 1:pd.n_vars
            new_data[row, j] = pd.data[i, j]
        end
        if cohort_by_g !== nothing && !cohort_seen[gi]
            cohort_by_g[gi] = pd.cohort_id[i]
            cohort_seen[gi] = true
        end
        if tlabel_map !== nothing && !haskey(tlabel_map, pd.time_id[i])
            tlabel_map[pd.time_id[i]] = pd.time_labels[i]
        end
    end

    new_cid = cohort_by_g === nothing ? nothing : Int[cohort_by_g[new_gid[r]] for r in 1:N_out]
    new_gnames = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g) for g in kept_orig]
    new_tl = if tlabel_map === nothing
        nothing
    else
        eltype(pd.time_labels)[tlabel_map[new_tid[r]] for r in 1:N_out]
    end

    return PanelData{T}(new_data, copy(pd.varnames), pd.frequency, copy(pd.tcode),
                        new_gid, new_tid, new_cid, new_gnames,
                        G, pd.n_vars, N_out, true,
                        pd.desc, copy(pd.vardesc), copy(pd.source_refs), new_tl)
end

# Internal helper: univariate Kalman local-linear-trend smoother with non-unit time-gap awareness
function _balance_univariate_kalman(col::AbstractVector{T},
                                    times::Union{Nothing,AbstractVector{<:Integer}}=nothing;
                                    preserve_binary::Bool=true,
                                    is_binary::Bool=false) where {T<:AbstractFloat}
    n = length(col)
    work = T[isfinite(x) ? x : T(NaN) for x in col]
    obs = findall(isfinite, work)
    isempty(obs) && throw(DataValidationError("balance_series: series is entirely missing"))
    if length(obs) == 1
        val = work[obs[1]]
        out = fill(val, n)
        if preserve_binary && is_binary
            out .= val >= T(0.5) ? one(T) : zero(T)
        end
        return out
    end
    first_val = work[obs[1]]
    if all(i -> work[i] == first_val, obs)
        return fill(first_val, n)
    end
    out = copy(work)
    if length(obs) >= 3 && n >= 4
        use_grid = times !== nothing && length(times) == n &&
                   issorted(times) && allunique(times) &&
                   any(>(1), diff(times)) &&
                   (times[end] - times[1] + 1) <= max(10 * n, 50) &&
                   (times[end] - times[1] + 1) <= 5000
        if use_grid
            t0 = times[1]
            span = times[end] - t0 + 1
            grid = fill(T(NaN), span)
            @inbounds for i in 1:n
                grid[times[i] - t0 + 1] = work[i]
            end
            ssm = estimate_local_linear_trend(grid)
            @inbounds for i in 1:n
                if isnan(out[i])
                    v = ssm.smoothed_state[times[i] - t0 + 1, 1]
                    isfinite(v) && (out[i] = T(v))
                end
            end
        else
            ssm = estimate_local_linear_trend(work)
            @inbounds for i in 1:n
                if isnan(out[i])
                    v = ssm.smoothed_state[i, 1]
                    isfinite(v) && (out[i] = T(v))
                end
            end
        end
    end
    if any(isnan, out)
        _interpolate_column!(out, times)
    end
    if preserve_binary && is_binary
        @inbounds for i in 1:n
            if isnan(work[i])
                out[i] = out[i] >= T(0.5) ? one(T) : zero(T)
            end
        end
    end
    return out
end

# Internal helper: two-way FE + rank-r EM-PCA on a single variable's G × T_p matrix
function _panel_twoway_em_pca!(Y_mat::Matrix{T}, r::Int;
                               tol::T=T(1e-12), max_iter::Int=500,
                               times::Union{Nothing,AbstractVector{<:Integer}}=nothing) where {T<:AbstractFloat}
    G, Tp = size(Y_mat)
    obs_mask = isfinite.(Y_mat)
    any(obs_mask) || return Y_mat
    all(obs_mask) && return Y_mat

    obs_vals = Y_mat[obs_mask]
    gmean = mean(obs_vals)
    gscale = std(obs_vals)
    if !isfinite(gscale) || gscale <= T(1e-10)
        @inbounds for idx in eachindex(Y_mat)
            obs_mask[idx] || (Y_mat[idx] = gmean)
        end
        return Y_mat
    end

    obs_rows = findall(i -> any(@view obs_mask[i, :]), 1:G)
    obs_cols = findall(j -> any(@view obs_mask[:, j]), 1:Tp)
    Gr = length(obs_rows)
    Tc = length(obs_cols)

    Y_sub = Matrix{T}(Y_mat[obs_rows, obs_cols])
    M_sub = obs_mask[obs_rows, obs_cols]
    miss_idx = findall(!, M_sub)

    # Seed missing entries with period means (falling back to global mean)
    col_means = Vector{T}(undef, Tc)
    for j in 1:Tc
        cvals = T[Y_sub[i, j] for i in 1:Gr if M_sub[i, j]]
        col_means[j] = isempty(cvals) ? gmean : mean(cvals)
    end
    @inbounds for idx in miss_idx
        Y_sub[idx] = col_means[idx[2]]
    end

    r_eff = min(Gr, Tc) <= 2 ? 0 : clamp(r, 1, min(Gr, Tc) - 2)
    mu = zero(T)
    alpha = zeros(T, Gr)
    gamma = zeros(T, Tc)
    Y_hat = copy(Y_sub)
    tol_scaled = max(tol, T(10) * eps(T)) * max(one(T), gscale)

    for _ in 1:max_iter
        mu = mean(Y_sub)
        @inbounds for i in 1:Gr
            alpha[i] = mean(@view Y_sub[i, :]) - mu
        end
        @inbounds for j in 1:Tc
            gamma[j] = mean(@view Y_sub[:, j]) - mu
        end
        if r_eff >= 1
            R_mat = Matrix{T}(undef, Gr, Tc)
            @inbounds for j in 1:Tc, i in 1:Gr
                R_mat[i, j] = Y_sub[i, j] - mu - alpha[i] - gamma[j]
            end
            sv = svd(R_mat)
            k = min(r_eff, length(sv.S))
            L_mat = (@view sv.U[:, 1:k]) * Diagonal(@view sv.S[1:k]) * (@view sv.Vt[1:k, :])
            @inbounds for j in 1:Tc, i in 1:Gr
                Y_hat[i, j] = mu + alpha[i] + gamma[j] + L_mat[i, j]
            end
        else
            @inbounds for j in 1:Tc, i in 1:Gr
                Y_hat[i, j] = mu + alpha[i] + gamma[j]
            end
        end

        max_diff = zero(T)
        @inbounds for idx in miss_idx
            d = abs(Y_hat[idx] - Y_sub[idx])
            d > max_diff && (max_diff = d)
            Y_sub[idx] = Y_hat[idx]
        end
        max_diff <= tol_scaled && break
    end

    # Write observed-row/observed-col completion back (keeping observed entries bit-exact)
    @inbounds for (jj, j) in enumerate(obs_cols), (ii, i) in enumerate(obs_rows)
        if !obs_mask[i, j]
            Y_mat[i, j] = Y_sub[ii, jj]
        end
    end

    # Fill completely missing entities with common time profile (mu + gamma_t)
    full_gamma = fill(mu, Tp)
    @inbounds for (jj, j) in enumerate(obs_cols)
        full_gamma[j] = mu + gamma[jj]
    end
    if length(obs_cols) < Tp
        miss_cols = setdiff(1:Tp, obs_cols)
        if length(obs_cols) >= 2
            tmp = fill(T(NaN), Tp)
            @inbounds for j in obs_cols
                tmp[j] = full_gamma[j]
            end
            _interpolate_column!(tmp, times)
            full_gamma .= tmp
        end
        @inbounds for j in miss_cols, i in 1:G
            obs_mask[i, j] || (Y_mat[i, j] = full_gamma[j])
        end
    end
    @inbounds for i in 1:G
        if !any(@view obs_mask[i, :])
            for j in 1:Tp
                Y_mat[i, j] = full_gamma[j]
            end
        end
    end
    return Y_mat
end

# Internal helper: global cross-entity DFM/EM-PCA imputation on aligned balanced panel
function _panel_global_dfm_impute!(new_data::Matrix{T}, pd_aligned::PanelData{T},
                                   r::Int, p::Int;
                                   preserve_binary::Bool=true,
                                   tol::T=T(1e-12),
                                   max_iter::Int=500) where {T<:AbstractFloat}
    G = pd_aligned.n_groups
    n_vars = pd_aligned.n_vars
    t_unique = sort!(unique(pd_aligned.time_id))
    Tp = length(t_unique)
    tid_map = Dict{Int,Int}(t => j for (j, t) in enumerate(t_unique))

    # Build group × time row index lookup (G × Tp)
    row_grid = zeros(Int, G, Tp)
    @inbounds for i in 1:pd_aligned.T_obs
        row_grid[pd_aligned.group_id[i], tid_map[pd_aligned.time_id[i]]] = i
    end

    binary_cols = Bool[preserve_binary && _panel_is_binary_col(@view new_data[:, j]) for j in 1:n_vars]

    for j in 1:n_vars
        col_view = @view new_data[:, j]
        any(isnan, col_view) || continue

        Y_v = Matrix{T}(undef, G, Tp)
        @inbounds for ti in 1:Tp, gi in 1:G
            Y_v[gi, ti] = new_data[row_grid[gi, ti], j]
        end
        obs_mask = isfinite.(Y_v)
        any(obs_mask) || throw(DataValidationError(
            "balance_panel: variable '$(pd_aligned.varnames[j])' is entirely missing across all entities"))

        obs_vals = Y_v[obs_mask]
        if all(==(obs_vals[1]), obs_vals)
            c = obs_vals[1]
            @inbounds for ti in 1:Tp, gi in 1:G
                obs_mask[gi, ti] || (new_data[row_grid[gi, ti], j] = c)
            end
            continue
        end

        if G >= 2 && Tp >= 2
            _panel_twoway_em_pca!(Y_v, r; tol=tol, max_iter=max_iter, times=t_unique)
        elseif G == 1
            # Single-entity panel: route to univariate Kalman trend smoother
            Y_v[1, :] = _balance_univariate_kalman(@view(Y_v[1, :]), t_unique;
                                                   preserve_binary=preserve_binary,
                                                   is_binary=binary_cols[j])
        else
            # Tp == 1 cross-section: fill missing with cross-entity mean
            gm = mean(obs_vals)
            @inbounds for gi in 1:G
                obs_mask[gi, 1] || (Y_v[gi, 1] = gm)
            end
        end

        # Write back only originally missing entries (keeping observed entries bit-exact)
        @inbounds for ti in 1:Tp, gi in 1:G
            if !obs_mask[gi, ti]
                val = Y_v[gi, ti]
                if binary_cols[j]
                    val = val >= T(0.5) ? one(T) : zero(T)
                end
                new_data[row_grid[gi, ti], j] = val
            end
        end
    end
    return new_data
end

# Internal helper: within-entity DFM imputation with constant/binary/rank guards
function _panel_within_dfm_impute!(new_data::Matrix{T}, pd_aligned::PanelData{T},
                                   r::Int, p::Int;
                                   preserve_binary::Bool=true) where {T<:AbstractFloat}
    n_vars = pd_aligned.n_vars
    binary_cols = Bool[preserve_binary && _panel_is_binary_col(@view new_data[:, j]) for j in 1:n_vars]
    global_means = Union{Nothing,T}[
        let fv = filter(isfinite, @view(new_data[:, j]))
            isempty(fv) ? nothing : T(mean(fv))
        end
        for j in 1:n_vars
    ]

    for g in 1:pd_aligned.n_groups
        gidx = findall(==(g), pd_aligned.group_id)
        perm = sortperm(@view pd_aligned.time_id[gidx])
        gidx_s = gidx[perm]
        gdata = new_data[gidx_s, :]
        any(isnan, gdata) || continue

        gtimes = @view pd_aligned.time_id[gidx_s]
        miss_mask = isnan.(gdata)
        active_cols = Int[]

        for j in 1:n_vars
            col = @view gdata[:, j]
            if all(isnan, col)
                gm = global_means[j]
                gm === nothing && throw(DataValidationError(
                    "balance_panel: variable '$(pd_aligned.varnames[j])' is entirely missing across all entities"))
                col .= binary_cols[j] ? (gm >= T(0.5) ? one(T) : zero(T)) : gm
            else
                obs_v = filter(isfinite, col)
                if length(obs_v) >= 2 && std(obs_v) > T(1e-10)
                    push!(active_cols, j)
                elseif any(isnan, col)
                    # Constant or single-observation column: fill with observed constant
                    fill_v = obs_v[1]
                    @inbounds for i in eachindex(col)
                        isnan(col[i]) && (col[i] = fill_v)
                    end
                end
            end
        end

        if !isempty(active_cols) && any(isnan, @view gdata[:, active_cols])
            T_g = size(gdata, 1)
            n_act = length(active_cols)
            if T_g >= 4 && n_act >= 2
                sub = gdata[:, active_cols]
                # Determine numerical rank on mean-centered active columns
                sub_fill = copy(sub)
                for jj in 1:n_act
                    cv = filter(isfinite, @view sub_fill[:, jj])
                    m_jj = isempty(cv) ? zero(T) : mean(cv)
                    @inbounds for ii in 1:T_g
                        isnan(sub_fill[ii, jj]) && (sub_fill[ii, jj] = m_jj)
                    end
                    sub_fill[:, jj] .-= m_jj
                end
                sv = svdvals(sub_fill)
                rank_eff = isempty(sv) || sv[1] == zero(T) ? 0 :
                           count(s -> s > T(1e-8) * sv[1], sv)
                p_use = max(min(p, T_g ÷ 3), 1)
                if rank_eff >= 1 && T_g > p_use + 1
                    r_use = clamp(min(r, rank_eff, n_act - 1, T_g - 1), 1, n_act - 1)
                    dfm_res = _estimate_nowcast_dfm_core(sub, n_act, 0; r=r_use, p=p_use,
                                                         max_iter=50, tol=T(1e-3),
                                                         strict_init=false,
                                                         warn_nonconvergence=false)
                    gdata[:, active_cols] = Matrix{T}(dfm_res.X_sm)
                end
            elseif T_g >= 4 && n_act == 1
                j = active_cols[1]
                gdata[:, j] = _balance_univariate_kalman(@view(gdata[:, j]), gtimes;
                                                         preserve_binary=preserve_binary,
                                                         is_binary=binary_cols[j])
            end
            # Guard any residual NaN
            if any(isnan, @view gdata[:, active_cols])
                for j in active_cols
                    any(isnan, @view gdata[:, j]) && _interpolate_column!(view(gdata, :, j), gtimes)
                end
            end
        end

        @inbounds for j in 1:n_vars, i in 1:size(gdata, 1)
            if miss_mask[i, j]
                val = gdata[i, j]
                if binary_cols[j]
                    val = val >= T(0.5) ? one(T) : zero(T)
                end
                new_data[gidx_s[i], j] = val
            end
        end
    end
    return new_data
end

"""
    balance_panel(pd::PanelData; method=:dfm, scope=:global, window=nothing,
                  min_periods=1, r=3, p=2, preserve_binary=true,
                  tol=1e-12, max_iter=500) -> PanelData

Balance a [`PanelData`](@ref) container using either imputation (`:dfm`) or
non-imputing structural alignment (`:intersect`, `:inner`, `:complete_groups`, `:pad_nan`).

# Arguments
- `pd::PanelData`: input panel data (may be unbalanced or contain `NaN`/`Inf`).

# Keyword Arguments
- `method::Symbol=:dfm`: balancing mode:
  - `:dfm`: align onto common periods and impute missing cells using either
    cross-entity two-way FE + common-factor EM-PCA (`scope=:global`, default)
    or within-entity dynamic factor smoothing (`scope=:within_entity`).
  - `:intersect` / `:inner`: non-imputing intersection of observed periods across
    surviving entities (dropping disjoint entities only when global overlap is empty).
  - `:complete_groups`: non-imputing filter retaining only entities observed across
    every period in `window` (or full sample time grid when `window === nothing`).
  - `:pad_nan`: non-imputing expansion onto the full sorted `G × T` Cartesian grid,
    inserting `NaN` rows for missing `(group, time)` pairs and propagating `group_names`,
    `time_labels`, and entity-level `cohort_id`.
- `scope::Symbol=:global`: imputation scope for `method=:dfm` (`:global` or `:within_entity`).
- `window=nothing`: optional inclusive period filter (`Pair`, integer range/vector, or `nothing`).
- `min_periods::Int=1`: minimum period count required for an entity to be retained.
- `r::Int=3`: number of common factors for `method=:dfm`.
- `p::Int=2`: factor VAR lag order for `method=:dfm` (`scope=:within_entity`).
- `preserve_binary::Bool=true`: keep imputed cells of binary `{0, 1}` columns strictly in `{0, 1}`.
- `tol::Real=1e-12`: convergence tolerance for `scope=:global` EM-PCA.
- `max_iter::Int=500`: maximum EM-PCA iterations for `scope=:global`.

# Returns
New balanced `PanelData` with `isbalanced(pd_bal) == true`.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_bal = balance_panel(pd; r=2, p=1)
pd_sub = balance_panel(pd; method=:intersect)
pd_pad = balance_panel(pd; method=:pad_nan)
```
"""
function balance_panel(pd::PanelData{T}; method::Symbol=:dfm,
                       scope::Symbol=:global,
                       window=nothing,
                       min_periods::Int=1,
                       r::Int=3, p::Int=2,
                       preserve_binary::Bool=true,
                       tol::Real=1e-12,
                       max_iter::Int=500) where {T}
    method in (:dfm, :intersect, :inner, :complete_groups, :pad_nan) ||
        throw(ArgumentError("method must be :dfm, :intersect, :inner, :complete_groups, or :pad_nan, got :$method"))
    scope in (:global, :within_entity) ||
        throw(ArgumentError("scope must be :global or :within_entity, got :$scope"))
    min_periods >= 1 || throw(ArgumentError("min_periods must be >= 1, got $min_periods"))
    if method == :dfm
        r >= 1 || throw(ArgumentError("r must be >= 1, got $r"))
        p >= 1 || throw(ArgumentError("p must be >= 1, got $p"))
        (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be finite and > 0, got $tol"))
        max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    end
    (pd.n_groups == 0 || pd.T_obs == 0) &&
        throw(DataValidationError("balance_panel: panel has no observations"))

    pd_w = if window === nothing
        pd
    else
        wmask = _panel_window_mask(pd, window)
        any(wmask) || throw(DataValidationError("balance_panel: no observations fall inside window=$window"))
        _panel_subset_rows(pd, wmask)
    end

    if method == :intersect || method == :inner
        return _panel_align_intersect(pd_w; min_periods=min_periods)
    elseif method == :complete_groups
        target_times = Set{Int}(unique(pd_w.time_id))
        length(target_times) >= min_periods ||
            throw(DataValidationError("balance_panel: window has $(length(target_times)) period(s) < min_periods ($min_periods)"))
        group_tsets = [Set{Int}() for _ in 1:pd_w.n_groups]
        @inbounds for i in 1:pd_w.T_obs
            push!(group_tsets[pd_w.group_id[i]], pd_w.time_id[i])
        end
        keep_g = Set{Int}(g for g in 1:pd_w.n_groups if issubset(target_times, group_tsets[g]))
        isempty(keep_g) &&
            throw(DataValidationError("balance_panel: no entities are observed across all $(length(target_times)) target period(s)"))
        keep_rows = Bool[pd_w.group_id[i] in keep_g for i in 1:pd_w.T_obs]
        return _panel_subset_rows(pd_w, keep_rows)
    elseif method == :pad_nan
        return _panel_pad_nan(pd_w; min_periods=min_periods)
    end

    # Step 1: Align entities onto a common time-period set
    pd_aligned = _panel_align_intersect(pd_w; min_periods=min_periods)

    # Step 2: Replace ±Inf with NaN and impute if needed
    new_data = copy(pd_aligned.data)
    @inbounds for i in eachindex(new_data)
        isinf(new_data[i]) && (new_data[i] = T(NaN))
    end

    if any(isnan, new_data)
        if scope == :global
            _panel_global_dfm_impute!(new_data, pd_aligned, r, p;
                                      preserve_binary=preserve_binary,
                                      tol=T(tol), max_iter=max_iter)
        else
            _panel_within_dfm_impute!(new_data, pd_aligned, r, p;
                                      preserve_binary=preserve_binary)
        end
    end

    balanced = _panel_is_balanced(pd_aligned.group_id, pd_aligned.time_id, pd_aligned.n_groups)

    PanelData{T}(new_data, copy(pd_aligned.varnames), pd_aligned.frequency, copy(pd_aligned.tcode),
                 copy(pd_aligned.group_id), copy(pd_aligned.time_id),
                 pd_aligned.cohort_id !== nothing ? copy(pd_aligned.cohort_id) : nothing,
                 copy(pd_aligned.group_names),
                 pd_aligned.n_groups, pd_aligned.n_vars, pd_aligned.T_obs, balanced,
                 pd_aligned.desc, copy(pd_aligned.vardesc), copy(pd_aligned.source_refs),
                 pd_aligned.time_labels === nothing ? nothing : copy(pd_aligned.time_labels))
end

# =============================================================================
# Panel lag / lead / diff utilities
# =============================================================================

function _panel_varindex(pd::PanelData, var::Union{Int,Symbol,AbstractString})
    return _resolve_col_index(pd, var)
end

"""
    panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
              step::Symbol=:unit) -> Vector{T}

Compute within-group lag of variable `var` by `k` periods, returning a vector of
length `T_obs` with `NaN` where the lag is unavailable.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lag.
- `k::Int=1`: non-negative lag order.

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` matches exact `time_id - k`; `:auto`
  delegates to [`lag_data`](@ref) for multi-year cadence and `time_labels` gap awareness).

# Returns
- `Vector{T}`: within-entity lagged values aligned to `pd`'s rows.

# Examples
```julia
pd = load_example(:ddcg)
lag1_y = panel_lag(pd, :y, 1)    # L.y
lag4_y = panel_lag(pd, :y, 4)    # L4.y
```
"""
function panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                   step::Symbol=:unit) where {T<:AbstractFloat}
    k >= 0 || throw(ArgumentError("Lag order k must be non-negative, got $k"))
    step in (:unit, :auto) || throw(ArgumentError("step must be :unit or :auto, got :$step"))
    col = _panel_varindex(pd, var)
    if step == :auto
        return vec(lag_data(pd, k; vars=[col], step=:auto, drop_na=false, keep_original=false).data)
    end
    result = fill(T(NaN), pd.T_obs)

    group_times = Dict{Int, Vector{Tuple{Int,Int}}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(group_times, g)
            group_times[g] = Tuple{Int,Int}[]
        end
        push!(group_times[g], (t, i))
    end

    for g in 1:pd.n_groups
        haskey(group_times, g) || continue
        gt = sort(group_times[g]; by=first)
        time_to_row = Dict{Int,Int}(t => r for (t, r) in gt)
        for (t, row) in gt
            lag_time = t - k
            if haskey(time_to_row, lag_time)
                result[row] = pd.data[time_to_row[lag_time], col]
            end
        end
    end
    result
end

"""
    panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
               step::Symbol=:unit) -> Vector{T}

Compute within-group lead of variable `var` by `k` periods, returning a vector of
length `T_obs` with `NaN` where the lead is unavailable.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lead.
- `k::Int=1`: non-negative lead order.

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` matches exact `time_id + k`; `:auto`
  delegates to [`lead_data`](@ref) for multi-year cadence and `time_labels` gap awareness).

# Returns
- `Vector{T}`: within-entity lead values aligned to `pd`'s rows.

# Examples
```julia
pd = load_example(:ddcg)
lead1_y = panel_lead(pd, :y, 1)  # F.y
```
"""
function panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                    step::Symbol=:unit) where {T<:AbstractFloat}
    k >= 0 || throw(ArgumentError("Lead order k must be non-negative, got $k"))
    step in (:unit, :auto) || throw(ArgumentError("step must be :unit or :auto, got :$step"))
    col = _panel_varindex(pd, var)
    if step == :auto
        return vec(lead_data(pd, k; vars=[col], step=:auto, drop_na=false, keep_original=false).data)
    end
    result = fill(T(NaN), pd.T_obs)

    group_times = Dict{Int, Vector{Tuple{Int,Int}}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(group_times, g)
            group_times[g] = Tuple{Int,Int}[]
        end
        push!(group_times[g], (t, i))
    end

    for g in 1:pd.n_groups
        haskey(group_times, g) || continue
        gt = sort(group_times[g]; by=first)
        time_to_row = Dict{Int,Int}(t => r for (t, r) in gt)
        for (t, row) in gt
            lead_time = t + k
            if haskey(time_to_row, lead_time)
                result[row] = pd.data[time_to_row[lead_time], col]
            end
        end
    end
    result
end

"""
    panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
               step::Symbol=:unit) -> Vector{T}

Compute within-group `k`-period difference `var_t - var_{t-k}` with `NaN` at
missing lags or calendar gaps.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to difference.
- `k::Int=1`: positive lag span for differencing.

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` matches exact `time_id - k`; `:auto`
  delegates to [`diff_data`](@ref) for multi-year cadence and `time_labels` gap awareness).

# Returns
- `Vector{T}`: within-entity differenced values aligned to `pd`'s rows.

# Examples
```julia
pd = load_example(:ddcg)
d_dem = panel_diff(pd, :dem)      # D.dem (switching indicator)
d4_y = panel_diff(pd, :y, 4)      # 4-period difference
```
"""
function panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                    step::Symbol=:unit) where {T<:AbstractFloat}
    k >= 1 || throw(ArgumentError("Difference lag k must be >= 1, got $k"))
    step in (:unit, :auto) || throw(ArgumentError("step must be :unit or :auto, got :$step"))
    col = _panel_varindex(pd, var)
    if step == :auto
        return vec(diff_data(pd; k=k, order=1, vars=[col], step=:auto, drop_na=false).data)
    end
    lag_vals = panel_lag(pd, col, k; step=:unit)
    result = fill(T(NaN), pd.T_obs)
    for i in 1:pd.T_obs
        if isfinite(lag_vals[i]) && isfinite(pd.data[i, col])
            result[i] = pd.data[i, col] - lag_vals[i]
        end
    end
    result
end

"""
    add_panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                  step::Symbol=:unit) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity `k`-period lagged column
named `"lag{k}_{var}"` appended and its `vardesc` populated.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lag.
- `k::Int=1`: non-negative lag order (missing periods are filled with `NaN`).

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` or `:auto`; see [`panel_lag`](@ref)).

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                       step::Symbol=:unit) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    lag_col = panel_lag(pd, col, k; step=step)
    orig = pd.varnames[col]
    varname = "lag$(k)_$(orig)"
    base_desc = get(pd.vardesc, orig, orig)
    col_desc = step == :auto ? "Lag $(k) (auto step) of $(base_desc)" : "Lag $(k) of $(base_desc)"
    _append_panel_column(pd, lag_col, varname, col_desc)
end

"""
    add_panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                   step::Symbol=:unit) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity `k`-period lead column
named `"lead{k}_{var}"` appended and its `vardesc` populated.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lead.
- `k::Int=1`: non-negative lead order (out-of-range periods are filled with `NaN`).

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` or `:auto`; see [`panel_lead`](@ref)).

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                        step::Symbol=:unit) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    lead_col = panel_lead(pd, col, k; step=step)
    orig = pd.varnames[col]
    varname = "lead$(k)_$(orig)"
    base_desc = get(pd.vardesc, orig, orig)
    col_desc = step == :auto ? "Lead $(k) (auto step) of $(base_desc)" : "Lead $(k) of $(base_desc)"
    _append_panel_column(pd, lead_col, varname, col_desc)
end

"""
    add_panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                   step::Symbol=:unit) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity `k`-period differenced
column named `"d_{var}"` (for `k == 1`) or `"d{k}_{var}"` (for `k > 1`) appended and
its `vardesc` populated.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to difference.
- `k::Int=1`: positive lag span for differencing.

# Keyword Arguments
- `step::Symbol=:unit`: cadence mode (`:unit` or `:auto`; see [`panel_diff`](@ref)).

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1;
                        step::Symbol=:unit) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    diff_col = panel_diff(pd, col, k; step=step)
    orig = pd.varnames[col]
    varname = k == 1 ? "d_$(orig)" : "d$(k)_$(orig)"
    base_desc = get(pd.vardesc, orig, orig)
    col_desc = step == :auto ? "Difference lag $(k) (auto step) of $(base_desc)" : "Difference lag $(k) of $(base_desc)"
    _append_panel_column(pd, diff_col, varname, col_desc)
end

function _append_panel_column(pd::PanelData{T}, col::Vector{T}, name::String,
                              desc::Union{Nothing,String}=nothing) where {T<:AbstractFloat}
    name in pd.varnames && throw(ArgumentError(
        "Column '$name' already exists in PanelData; duplicate panel column names are not allowed"))
    new_data = hcat(pd.data, col)
    new_varnames = [pd.varnames; name]
    new_tcode = [pd.tcode; 1]
    new_vd = copy(pd.vardesc)
    desc !== nothing && (new_vd[name] = desc)
    PanelData{T}(new_data, new_varnames, pd.frequency, new_tcode,
                 copy(pd.group_id), copy(pd.time_id),
                 pd.cohort_id === nothing ? nothing : copy(pd.cohort_id),
                 copy(pd.group_names),
                 pd.n_groups, pd.n_vars + 1, pd.T_obs, isbalanced(pd),
                 pd.desc, new_vd, copy(pd.source_refs),
                 pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

"""
    balance_series(ts::TimeSeriesData; method=:dfm, r=3, p=2, preserve_binary=true) -> TimeSeriesData

Fill missing values (`NaN` or `±Inf`) in a [`TimeSeriesData`](@ref) container.

For univariate series (`n_vars == 1`), routes through the local-linear-trend
Kalman smoother ([`estimate_local_linear_trend`](@ref)) so trending series are
recovered without zero-mean stationary pull. For multivariate series (`n_vars >= 2`),
uses dynamic factor model Kalman smoothing ([`estimate_nowcast_dfm`](@ref)) on
non-constant columns while preserving binary `{0, 1}` columns when
`preserve_binary=true`.

# Arguments
- `ts::TimeSeriesData`: input time-series container (returned unchanged if all entries are finite).

# Keyword Arguments
- `method::Symbol=:dfm`: balancing method (`:dfm`).
- `r::Int=3`: number of latent dynamic factors (clamped to available rank).
- `p::Int=2`: VAR lag order for factor dynamics (clamped to `1:(T_obs ÷ 3)`).
- `preserve_binary::Bool=true`: keep imputed cells of binary `{0, 1}` columns strictly in `{0, 1}`.

# Returns
- `TimeSeriesData{T}`: balanced time-series container with finite entries.

# Examples
```julia
ts = TimeSeriesData(randn(100, 3))
ts.data[95:100, 2] .= NaN
ts_bal = balance_series(ts; r=2)
```
"""
function balance_series(ts::TimeSeriesData{T}; method::Symbol=:dfm,
                        r::Int=3, p::Int=2,
                        preserve_binary::Bool=true) where {T}
    method == :dfm || throw(ArgumentError("method must be :dfm, got :$method"))

    if !any(!isfinite, ts.data)
        return ts  # already clean & balanced
    end

    work = copy(ts.data)
    @inbounds for i in eachindex(work)
        isinf(work[i]) && (work[i] = T(NaN))
    end
    miss_mask = isnan.(work)
    n_vars = ts.n_vars
    binary_cols = Bool[preserve_binary && _panel_is_binary_col(@view work[:, j]) for j in 1:n_vars]

    for j in 1:n_vars
        any(isfinite, @view work[:, j]) || throw(DataValidationError(
            "balance_series: variable '$(ts.varnames[j])' is entirely missing"))
    end

    if n_vars == 1
        work[:, 1] = _balance_univariate_kalman(@view(work[:, 1]), ts.time_index;
                                                preserve_binary=preserve_binary,
                                                is_binary=binary_cols[1])
        return TimeSeriesData{T}(work, copy(ts.varnames), ts.frequency,
                                 copy(ts.tcode), copy(ts.time_index), ts.T_obs, ts.n_vars,
                                 ts.desc, copy(ts.vardesc), copy(ts.source_refs), copy(ts.dates))
    end

    # Multivariate path: separate constant/single-obs columns from varying columns
    active_cols = Int[]
    for j in 1:n_vars
        obs_v = filter(isfinite, @view work[:, j])
        if length(obs_v) >= 2 && std(obs_v) > T(1e-10)
            push!(active_cols, j)
        elseif any(isnan, @view work[:, j])
            fill_v = obs_v[1]
            @inbounds for i in 1:ts.T_obs
                isnan(work[i, j]) && (work[i, j] = fill_v)
            end
        end
    end

    if length(active_cols) >= 2 && ts.T_obs >= 4
        sub = work[:, active_cols]
        n_act = length(active_cols)
        p_use = max(min(p, ts.T_obs ÷ 3), 1)
        r_use = clamp(min(r, n_act - 1, ts.T_obs - 1), 1, n_act - 1)
        dfm_result = _estimate_nowcast_dfm_core(sub, n_act, 0; r=r_use, p=p_use,
                                                max_iter=50, tol=T(1e-3),
                                                strict_init=false,
                                                warn_nonconvergence=false)
        work[:, active_cols] = Matrix{T}(dfm_result.X_sm)
    elseif length(active_cols) == 1
        j = active_cols[1]
        work[:, j] = _balance_univariate_kalman(@view(work[:, j]), ts.time_index;
                                                preserve_binary=preserve_binary,
                                                is_binary=binary_cols[j])
    end

    for j in 1:n_vars
        any(isnan, @view work[:, j]) && _interpolate_column!(view(work, :, j), ts.time_index)
        if binary_cols[j]
            @inbounds for i in 1:ts.T_obs
                if miss_mask[i, j]
                    work[i, j] = work[i, j] >= T(0.5) ? one(T) : zero(T)
                end
            end
        end
    end

    TimeSeriesData{T}(work, copy(ts.varnames), ts.frequency,
                      copy(ts.tcode), copy(ts.time_index), ts.T_obs, ts.n_vars,
                      ts.desc, copy(ts.vardesc), copy(ts.source_refs), copy(ts.dates))
end

# =============================================================================
# Row Subsetting & Listwise Missing-Value Filtering (#980)
# =============================================================================

"""
    _panel_subset_rows(pd::PanelData{T}, keep::AbstractVector{Bool}) -> PanelData{T}

Slice `pd` to rows where `keep[i]` is `true` and densely re-index `group_id` to
`1:n_groups` while preserving entity names and cohort encoding.
"""
function _panel_subset_rows(pd::PanelData{T}, keep::AbstractVector{Bool}) where {T}
    idx = findall(keep)
    n_kept = length(idx)
    new_mat = pd.data[idx, :]
    old_gid = pd.group_id[idx]
    new_tid = pd.time_id[idx]
    new_cid = pd.cohort_id === nothing ? nothing : pd.cohort_id[idx]
    kept_orig_groups = sort(unique(old_gid))
    gid_map = Dict{Int,Int}(g => j for (j, g) in enumerate(kept_orig_groups))
    new_gid = Int[gid_map[g] for g in old_gid]
    new_gnames = String[1 <= g <= length(pd.group_names) ? pd.group_names[g] : string(g)
                        for g in kept_orig_groups]
    n_groups_new = length(kept_orig_groups)
    balanced = _panel_is_balanced(new_gid, new_tid, n_groups_new)
    new_tl = pd.time_labels === nothing ? nothing : pd.time_labels[idx]
    PanelData{T}(new_mat, copy(pd.varnames), pd.frequency, copy(pd.tcode),
                 new_gid, new_tid, new_cid, new_gnames, n_groups_new, pd.n_vars,
                 n_kept, balanced, pd.desc, copy(pd.vardesc), copy(pd.source_refs),
                 new_tl)
end

"""
    _panel_listwise_filter(pd::PanelData{T}, cols; caller="panel estimation") -> (PanelData{T}, Int)

Drop rows containing non-finite (`NaN`/`Inf`) entries across column indices
`cols`, returning the cleaned `PanelData` and number of excluded observations.
Throws `DataValidationError` when zero complete rows remain and emits a structured
`@info` note whenever rows are excluded.
"""
function _panel_listwise_filter(pd::PanelData{T}, cols::AbstractVector{Int};
                                caller::AbstractString="panel estimation") where {T}
    all_ok = true
    @inbounds for j in cols
        for i in 1:pd.T_obs
            if !isfinite(pd.data[i, j])
                all_ok = false
                break
            end
        end
        all_ok || break
    end
    all_ok && return (pd, 0)

    keep = Bool[all(j -> isfinite(pd.data[i, j]), cols) for i in 1:pd.T_obs]
    n_kept = count(keep)
    n_dropped = pd.T_obs - n_kept
    if n_kept == 0
        throw(DataValidationError(
            "$caller: all $(pd.T_obs) observations contain non-finite (NaN/Inf) entries in the selected variables — " *
            "no complete observations remain for estimation.";
            n_missing=n_dropped, columns=String[pd.varnames[j] for j in cols]))
    end
    @info "Note: $n_dropped observations with missing values excluded (effective sample N = $n_kept)."
    return (_panel_subset_rows(pd, keep), n_dropped)
end
