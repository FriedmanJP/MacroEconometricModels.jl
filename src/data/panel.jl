# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel data support for MacroEconometricModels.jl — `xtset`,
balanced/unbalanced detection, group extraction.
"""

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

    # Detect balanced/unbalanced
    obs_per_group = [count(==(g), group_id) for g in 1:n_groups]
    balanced = all(==(obs_per_group[1]), obs_per_group)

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

Return `true` if every entity in `d` is observed over the same set of time periods.

# Arguments
- `d::PanelData`: panel data container.

# Returns
- `Bool`: balance indicator stored in `d.balanced`.
"""
isbalanced(d::PanelData) = d.balanced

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
    dt = d.time_labels === nothing ? nothing : d.time_labels[mask]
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
- `balanced::Bool`: whether all groups have equal observation counts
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
    return PanelSummary(d.n_groups, d.T_obs, d.n_vars, d.balanced,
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

Balance a panel dataset by filling missing values (NaN) using DFM-based
nowcasting to estimate missing observations.

For each group with missing data, runs `estimate_nowcast_dfm` treating all variables
as monthly (nM = n_vars, nQ = 0) to obtain Kalman-smoothed estimates.

# Arguments
- `pd::PanelData` — input panel data (may be unbalanced or have NaN)

# Keyword Arguments
- `method::Symbol=:dfm` — fill method (currently only `:dfm`)
- `r::Int=3` — number of factors for DFM
- `p::Int=2` — VAR lags in DFM factor dynamics

# Returns
New `PanelData` with NaN filled and `balanced=true` if applicable.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_bal = balance_panel(pd; r=2, p=1)
isbalanced(pd_bal)
```
"""
function balance_panel(pd::PanelData{T}; method::Symbol=:dfm,
                       r::Int=3, p::Int=2) where {T}
    method == :dfm || throw(ArgumentError("method must be :dfm, got :$method"))

    new_data = copy(pd.data)
    has_nan = false

    for g in 1:pd.n_groups
        mask = pd.group_id .== g
        gdata = pd.data[mask, :]

        if any(isnan, gdata)
            has_nan = true
            n_vars = size(gdata, 2)
            # Use DFM to fill NaN (all monthly, no quarterly)
            r_use = min(r, n_vars - 1, size(gdata, 1) - 1)
            r_use = max(r_use, 1)
            p_use = min(p, size(gdata, 1) ÷ 3)
            p_use = max(p_use, 1)

            dfm_result = estimate_nowcast_dfm(gdata, n_vars, 0; r=r_use, p=p_use,
                                      max_iter=50, tol=T(1e-3))
            new_data[mask, :] = dfm_result.X_sm
        end
    end

    # Recompute balance status
    obs_per_group = [count(==(g), pd.group_id) for g in 1:pd.n_groups]
    balanced = all(==(obs_per_group[1]), obs_per_group)

    PanelData{T}(new_data, copy(pd.varnames), pd.frequency, copy(pd.tcode),
                 copy(pd.group_id), copy(pd.time_id),
                 pd.cohort_id !== nothing ? copy(pd.cohort_id) : nothing,
                 copy(pd.group_names),
                 pd.n_groups, pd.n_vars, pd.T_obs, balanced,
                 pd.desc, copy(pd.vardesc), copy(pd.source_refs),
                 pd.time_labels === nothing ? nothing : copy(pd.time_labels))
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
        if !isnan(lag_vals[i]) && !isnan(pd.data[i, col])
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
                 pd.group_id, pd.time_id, pd.cohort_id, pd.group_names,
                 pd.n_groups, pd.n_vars + 1, pd.T_obs, pd.balanced,
                 pd.desc, pd.vardesc, pd.source_refs, pd.time_labels)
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

    if !any(isnan, ts.data)
        return ts  # already balanced
    end

    n_vars = ts.n_vars
    r_use = min(r, n_vars - 1, ts.T_obs - 1)
    r_use = max(r_use, 1)
    p_use = min(p, ts.T_obs ÷ 3)
    p_use = max(p_use, 1)

    dfm_result = estimate_nowcast_dfm(ts.data, n_vars, 0; r=r_use, p=p_use,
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
    obs_per_group = [count(==(g), new_gid) for g in 1:n_groups_new]
    balanced = n_groups_new > 0 && all(==(obs_per_group[1]), obs_per_group)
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
