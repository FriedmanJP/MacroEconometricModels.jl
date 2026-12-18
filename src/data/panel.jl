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
        time_map = Dict(t => i for (i, t) in enumerate(unique_times))
        time_id = [time_map[t] for t in raw_times]
        et_t = Base.nonmissingtype(eltype(raw_times))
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
    mask = d.group_id .== g
    ti = d.time_id[mask]
    dt = if d.time_labels !== nothing
        d.time_labels[mask]
    elseif !isempty(ti) && ((all(y -> 1000 <= y <= 3000, ti)) || (d.frequency == Yearly && minimum(ti) >= 100))
        String[string(y) for y in ti]
    else
        nothing
    end
    TimeSeriesData(d.data[mask, :];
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

"""
    balance_panel(pd::PanelData; method=:dfm, r=3, p=2) -> PanelData

Balance a panel dataset by:
1. Aligning entities onto a common set of time periods — intersecting the time-period
   sets of all entities (or, when disjoint spans leave the global intersection empty,
   dropping disjoint/incomplete entities to keep the largest overlapping entity set;
   throws [`DataValidationError`](@ref) if no two entities share any period).
2. Filling any missing (`NaN`) or non-finite (`±Inf`) values within each entity via
   DFM-based Kalman smoothing (`estimate_nowcast_dfm`, falling back to global column
   mean / chronological linear interpolation on short or all-`NaN` entity columns).

Guarantees `isbalanced(balance_panel(pd)) == true` whenever it returns.

# Arguments
- `pd::PanelData` — input panel data (may be unbalanced or have `NaN`/`Inf`)

# Keyword Arguments
- `method::Symbol=:dfm` — fill method (currently only `:dfm`)
- `r::Int=3` — number of factors for DFM
- `p::Int=2` — VAR lags in DFM factor dynamics

# Returns
New balanced `PanelData` with `isbalanced(pd_bal) == true` and all finite entries.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_bal = balance_panel(pd; r=2, p=1)
isbalanced(pd_bal)  # true
```
"""
function balance_panel(pd::PanelData{T}; method::Symbol=:dfm,
                       r::Int=3, p::Int=2) where {T}
    method == :dfm || throw(ArgumentError("method must be :dfm, got :$method"))
    (pd.n_groups == 0 || pd.T_obs == 0) &&
        throw(DataValidationError("balance_panel: panel has no observations"))

    # Step 1: Align entities onto a common time-period set so the returned panel is
    # genuinely balanced (all surviving entities share the exact same time_id set).
    pd_aligned = if isbalanced(pd)
        pd
    else
        group_tsets = [Set{Int}() for _ in 1:pd.n_groups]
        @inbounds for i in 1:pd.T_obs
            push!(group_tsets[pd.group_id[i]], pd.time_id[i])
        end
        nonempty_groups = findall(!isempty, group_tsets)
        isempty(nonempty_groups) &&
            throw(DataValidationError("balance_panel: panel has no observations"))

        common = reduce(intersect, group_tsets[nonempty_groups])
        if !isempty(common)
            keep_groups = Set(nonempty_groups)
            keep_rows = Bool[(pd.group_id[i] ∈ keep_groups) && (pd.time_id[i] ∈ common)
                             for i in 1:pd.T_obs]
            _panel_subset_rows(pd, keep_rows)
        elseif length(nonempty_groups) == 1
            keep_rows = Bool[pd.group_id[i] == nonempty_groups[1] for i in 1:pd.T_obs]
            _panel_subset_rows(pd, keep_rows)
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
            dropped = setdiff(nonempty_groups, best_groups)
            if !isempty(dropped)
                @warn "balance_panel: dropping $(length(dropped)) entity/entities with disjoint " *
                      "time periods to form a balanced panel over $(length(best_common)) common periods."
            end
            keep_gset = Set(best_groups)
            keep_rows = Bool[(pd.group_id[i] ∈ keep_gset) && (pd.time_id[i] ∈ best_common)
                             for i in 1:pd.T_obs]
            _panel_subset_rows(pd, keep_rows)
        end
    end

    # Step 2: Replace ±Inf with NaN and fill missing values per entity
    new_data = copy(pd_aligned.data)
    @inbounds for i in eachindex(new_data)
        isinf(new_data[i]) && (new_data[i] = T(NaN))
    end

    n_vars = pd_aligned.n_vars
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

        if any(isnan, gdata)
            # Fill any entity column that is 100% missing with the global column mean
            for j in 1:n_vars
                if all(isnan, @view(gdata[:, j]))
                    gm = global_means[j]
                    gm === nothing && throw(DataValidationError(
                        "balance_panel: variable '$(pd_aligned.varnames[j])' is entirely missing across all entities"))
                    gdata[:, j] .= gm
                end
            end

            if any(isnan, gdata)
                T_g = size(gdata, 1)
                if T_g >= 4 && n_vars >= 2
                    r_use = max(min(r, n_vars - 1, T_g - 1), 1)
                    p_use = max(min(p, T_g ÷ 3), 1)
                    dfm_result = estimate_nowcast_dfm(gdata, n_vars, 0; r=r_use, p=p_use,
                                                      max_iter=50, tol=T(1e-3))
                    gdata = Matrix{T}(dfm_result.X_sm)
                end
                # Guard any residual NaN (e.g., short T_g < 4 or univariate n_vars == 1)
                if any(isnan, gdata)
                    gtimes = @view pd_aligned.time_id[gidx_s]
                    for j in 1:n_vars
                        _interpolate_column!(view(gdata, :, j), gtimes)
                    end
                end
            end
            new_data[gidx_s, :] = gdata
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
    panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) -> Vector{T}

Compute within-group lag of variable `var` by `k` periods.

Returns a vector of length `T_obs` with NaN where the lag is unavailable
(first `k` observations per group, or when there is a time gap).

# Examples
```julia
pd = load_example(:ddcg)
lag1_y = panel_lag(pd, :y, 1)    # L.y
lag4_y = panel_lag(pd, :y, 4)    # L4.y
```
"""
function panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) where {T<:AbstractFloat}
    k >= 0 || throw(ArgumentError("Lag order k must be non-negative, got $k"))
    col = _panel_varindex(pd, var)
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
    panel_lead(pd::PanelData{T}, var::Union{String,Symbol}, k::Int=1) -> Vector{T}

Compute within-group lead of variable `var` by `k` periods.
NaN where the lead is unavailable.

# Examples
```julia
pd = load_example(:ddcg)
lead1_y = panel_lead(pd, :y, 1)  # F.y
```
"""
function panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) where {T<:AbstractFloat}
    k >= 0 || throw(ArgumentError("Lead order k must be non-negative, got $k"))
    col = _panel_varindex(pd, var)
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
    panel_diff(pd::PanelData{T}, var::Union{String,Symbol}) -> Vector{T}

Compute within-group first difference: `D.var = var_t - var_{t-1}`.
NaN at the first observation of each group or when there is a time gap.

# Examples
```julia
pd = load_example(:ddcg)
d_dem = panel_diff(pd, :dem)  # D.dem (switching indicator)
```
"""
function panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    lag_vals = panel_lag(pd, var, 1)
    result = fill(T(NaN), pd.T_obs)
    for i in 1:pd.T_obs
        if isfinite(lag_vals[i]) && isfinite(pd.data[i, col])
            result[i] = pd.data[i, col] - lag_vals[i]
        end
    end
    result
end

"""
    add_panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity `k`-period lagged column
named `"lag{k}_{var}"` appended.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lag.
- `k::Int=1`: lag order (positive integer; missing periods are filled with `NaN`).

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_lag(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    lag_col = panel_lag(pd, col, k)
    varname = "lag$(k)_$(pd.varnames[col])"
    _append_panel_column(pd, lag_col, varname)
end

"""
    add_panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity `k`-period lead column
named `"lead{k}_{var}"` appended.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to lead.
- `k::Int=1`: lead order (positive integer; out-of-range periods are filled with `NaN`).

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_lead(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}, k::Int=1) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    lead_col = panel_lead(pd, col, k)
    varname = "lead$(k)_$(pd.varnames[col])"
    _append_panel_column(pd, lead_col, varname)
end

"""
    add_panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}) -> PanelData{T}

Return a new [`PanelData`](@ref) container with a within-entity first-differenced column
named `"d_{var}"` appended.

# Arguments
- `pd::PanelData{T}`: input panel data container.
- `var::Union{Int,Symbol,AbstractString}`: column index or variable name to difference.

# Returns
- `PanelData{T}`: new panel container with `pd.n_vars + 1` variables.
"""
function add_panel_diff(pd::PanelData{T}, var::Union{Int,Symbol,AbstractString}) where {T<:AbstractFloat}
    col = _panel_varindex(pd, var)
    diff_col = panel_diff(pd, col)
    varname = "d_$(pd.varnames[col])"
    _append_panel_column(pd, diff_col, varname)
end

function _append_panel_column(pd::PanelData{T}, col::Vector{T}, name::String) where {T<:AbstractFloat}
    new_data = hcat(pd.data, col)
    new_varnames = [pd.varnames; name]
    new_tcode = [pd.tcode; 1]
    PanelData{T}(new_data, new_varnames, pd.frequency, new_tcode,
                 copy(pd.group_id), copy(pd.time_id),
                 pd.cohort_id === nothing ? nothing : copy(pd.cohort_id),
                 copy(pd.group_names),
                 pd.n_groups, pd.n_vars + 1, pd.T_obs, isbalanced(pd),
                 pd.desc, copy(pd.vardesc), copy(pd.source_refs),
                 pd.time_labels === nothing ? nothing : copy(pd.time_labels))
end

"""
    balance_series(ts::TimeSeriesData; method=:dfm, r=3, p=2) -> TimeSeriesData

Fill missing values (`NaN`) in a [`TimeSeriesData`](@ref) container using DFM nowcasting.

# Arguments
- `ts::TimeSeriesData`: input multivariate time-series container (returned unchanged if no `NaN` values exist).

# Keyword Arguments
- `method::Symbol=:dfm`: balancing method (currently `:dfm` dynamic factor model smoother).
- `r::Int=3`: number of latent dynamic factors (clamped to `1:min(n_vars-1, T_obs-1)`).
- `p::Int=2`: VAR lag order for factor dynamics (clamped to `1:(T_obs ÷ 3)`).

# Examples
```julia
ts = TimeSeriesData(randn(100, 3))
ts.data[95:100, 2] .= NaN
ts_bal = balance_series(ts; r=2)
```
"""
function balance_series(ts::TimeSeriesData{T}; method::Symbol=:dfm,
                        r::Int=3, p::Int=2) where {T}
    method == :dfm || throw(ArgumentError("method must be :dfm, got :$method"))

    if !any(!isfinite, ts.data)
        return ts  # already clean & balanced
    end

    work = copy(ts.data)
    @inbounds for i in eachindex(work)
        isinf(work[i]) && (work[i] = T(NaN))
    end

    n_vars = ts.n_vars
    r_use = min(r, n_vars - 1, ts.T_obs - 1)
    r_use = max(r_use, 1)
    p_use = min(p, ts.T_obs ÷ 3)
    p_use = max(p_use, 1)

    dfm_result = estimate_nowcast_dfm(work, n_vars, 0; r=r_use, p=p_use,
                              max_iter=50, tol=T(1e-3))

    TimeSeriesData{T}(dfm_result.X_sm, copy(ts.varnames), ts.frequency,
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
