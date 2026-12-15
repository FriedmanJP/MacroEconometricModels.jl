# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
FRED transformation codes (tcodes 1–7) for MacroEconometricModels.jl.

| tcode | Name              | Formula                 |
|-------|-------------------|-------------------------|
| 1     | Level             | x_t                     |
| 2     | First difference  | Δx_t                    |
| 3     | Second difference | Δ²x_t                   |
| 4     | Log               | log(x_t)                |
| 5     | Diff of log       | Δlog(x_t)               |
| 6     | Second diff of log| Δ²log(x_t)              |
| 7     | Delta pct change  | Δ(x_t/x_{t-1} − 1)     |
"""

# =============================================================================
# Univariate apply_tcode
# =============================================================================

"""
    apply_tcode(y::AbstractVector{T}, tcode::Int) -> Vector{T}

Apply FRED transformation code to a univariate series, preserving floating-point
element type `T` (non-float real vectors are promoted to `Float64`).

Codes 4–6 require strictly positive data and code 7 requires non-zero lagged values
(`x_{t-1} ≠ 0`, allowing negative or sign-changing values as in FRED-MD `NONBORRES`);
violations throw [`DataValidationError`](@ref).
The output vector is shorter than the input for difference-based codes:
- tcode 1, 4: same length (levels / log levels)
- tcode 2, 5: length T-1
- tcode 3, 6, 7: length T-2

# Examples
```julia
y = [100.0, 102.0, 105.0, 103.0, 108.0]
apply_tcode(y, 5)  # log first differences (approx growth rates)
```
"""
function apply_tcode(y::AbstractVector{T}, tcode::Int) where {T<:AbstractFloat}
    1 <= tcode <= 7 || throw(ArgumentError("tcode must be in 1:7, got $tcode"))
    x = Vector{T}(y)

    if tcode in (4, 5, 6)
        any(v -> v <= zero(T), x) && throw(DataValidationError(
            "tcode $tcode requires strictly positive data"))
    elseif tcode == 7
        length(x) < 2 && return T[]
        any(iszero, @view(x[1:end-1])) && throw(DataValidationError(
            "tcode 7 requires non-zero lagged values (division by zero at x_{t-1} == 0)"))
    end

    if tcode == 1
        return x
    elseif tcode == 2
        return diff(x)
    elseif tcode == 3
        return diff(diff(x))
    elseif tcode == 4
        return log.(x)
    elseif tcode == 5
        return diff(log.(x))
    elseif tcode == 6
        return diff(diff(log.(x)))
    else  # tcode == 7: Δ(x_t / x_{t-1} - 1); valid for negative/sign-changing x_t
        pct = x[2:end] ./ x[1:end-1] .- one(T)
        return diff(pct)
    end
end

function apply_tcode(y::AbstractVector{<:Real}, tcode::Int)
    apply_tcode(Float64.(y), tcode)
end

# =============================================================================
# Data container apply_tcode
# =============================================================================

function _apply_tcode_ts(d::TimeSeriesData{T}, tcodes::Vector{Int}) where {T}
    n = d.n_vars
    length(tcodes) != n && throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($n)"))
    all(tc -> 1 <= tc <= 7, tcodes) || throw(ArgumentError(
        "All tcodes must be in 1:7, got $tcodes"))

    # Compute the number of rows lost per tcode (#588: tcode 4 = log levels, no row loss)
    function _rows_lost(tc::Int)
        tc ∈ (1, 4) && return 0
        tc ∈ (2, 5) && return 1
        tc ∈ (3, 6, 7) && return 2
        return 0
    end

    # Transform each column first; a column with non-positive values falls back to
    # tcode 2, which loses a row the declared code did not (e.g. 4 → 2), so the row
    # budget must come from the EFFECTIVE codes, not the declared ones (#588).
    effective_tcodes = copy(tcodes)
    cols = Vector{Vector{T}}(undef, n)
    fallback_labels = String[]
    for j in 1:n
        cols[j] = try
            apply_tcode(d.data[:, j], tcodes[j])
        catch e
            if (e isa DataValidationError || e isa ArgumentError) && tcodes[j] >= 4
                push!(fallback_labels, "'$(d.varnames[j])' (tcode=$(tcodes[j]))")
                effective_tcodes[j] = 2
                apply_tcode(d.data[:, j], 2)
            else
                rethrow(e)
            end
        end
    end

    max_lost = maximum(_rows_lost(tc) for tc in effective_tcodes)
    new_T = d.T_obs - max_lost
    new_T < 1 && throw(DataValidationError("Not enough observations after transformation"))

    # Align every column to the common length (take the last new_T elements)
    new_data = Matrix{T}(undef, new_T, n)
    for j in 1:n
        offset = length(cols[j]) - new_T
        new_data[:, j] = cols[j][(offset + 1):end]
    end

    # Trim time_index to match
    new_ti = d.time_index[(max_lost + 1):end]

    new_dates = isempty(d.dates) ? nothing : d.dates[(max_lost + 1):end]
    ts = TimeSeriesData(new_data;
                        varnames=copy(d.varnames),
                        frequency=d.frequency,
                        tcode=effective_tcodes,
                        time_index=new_ti,
                        desc=desc(d),
                        vardesc=copy(d.vardesc),
                        source_refs=copy(d.source_refs),
                        dates=new_dates)
    return ts, fallback_labels
end

"""
    apply_tcode(d::TimeSeriesData, tcodes::Vector{Int}) -> TimeSeriesData

Apply per-variable FRED transformation codes to a `TimeSeriesData` container,
trimming leading rows consistently to the shortest transformed series.

# Arguments
- `d::TimeSeriesData{T}`: Input time-series container.
- `tcodes::Vector{Int}`: Per-variable FRED transformation codes (length `d.n_vars`).

# Returns
- `TimeSeriesData{T}`: Transformed time-series container with updated `tcode` metadata.

# Examples
```julia
d = TimeSeriesData(rand(200, 3) .+ 1; varnames=["GDP","CPI","FFR"])
d2 = apply_tcode(d, [5, 5, 1])
```

# See Also
[`inverse_tcode`](@ref)
"""
function apply_tcode(d::TimeSeriesData{T}, tcodes::Vector{Int}) where {T}
    ts, fallback_labels = _apply_tcode_ts(d, tcodes)
    if !isempty(fallback_labels)
        @warn "apply_tcode: non-positive values in $(join(fallback_labels, ", ")) — " *
              "falling back to tcode 2 (first difference)."
    end
    return ts
end

"""
    apply_tcode(d::TimeSeriesData, tcode::Int) -> TimeSeriesData

Apply the same FRED transformation code to all variables.
"""
function apply_tcode(d::TimeSeriesData, tcode::Int)
    apply_tcode(d, fill(tcode, d.n_vars))
end

"""
    apply_tcode(d::TimeSeriesData) -> TimeSeriesData

Convenience method: apply the transformation codes stored in `d.tcode`.
Equivalent to `apply_tcode(d, d.tcode)`.

# Examples
```julia
d = load_example(:fred_md)  # tcode already set
d_transformed = apply_tcode(d)
```
"""
apply_tcode(d::TimeSeriesData) = apply_tcode(d, d.tcode)

# =============================================================================
# PanelData apply_tcode (group-by-group)
# =============================================================================

"""
    apply_tcode(d::PanelData, tcodes::Vector{Int}) -> PanelData

Apply per-variable FRED transformation codes to a `PanelData` container,
processing each group independently. Each group is trimmed to its own
common length after transformation, then reassembled.

# Examples
```julia
pd = xtset(df, :id, :t)
pd2 = apply_tcode(pd, [5, 5, 1])  # log-diff first two vars, leave third in levels
```
"""
function apply_tcode(d::PanelData{T}, tcodes::Vector{Int}) where {T}
    n = d.n_vars
    length(tcodes) != n && throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($n)"))
    all(tc -> 1 <= tc <= 7, tcodes) || throw(ArgumentError(
        "All tcodes must be in 1:7, got $tcodes"))

    # Resolve effective tcodes uniformly across ALL entities before transforming any
    # group so a panel column NEVER mixes log-diffs (tcode 5/6) with level-diffs
    # (tcode 2) across groups, and balanced panels stay balanced under fallback.
    effective_tcodes = copy(tcodes)
    fallback_labels = String[]
    for j in 1:n
        tc = tcodes[j]
        needs_fallback = false
        if tc in (4, 5, 6)
            needs_fallback = any(v -> v <= zero(T), @view(d.data[:, j]))
        elseif tc == 7
            for g in 1:d.n_groups
                gidx = findall(==(g), d.group_id)
                if length(gidx) >= 2 && any(i -> iszero(d.data[i, j]), @view(gidx[1:end-1]))
                    needs_fallback = true
                    break
                end
            end
        end
        if needs_fallback
            push!(fallback_labels, "'$(d.varnames[j])' (tcode=$tc)")
            effective_tcodes[j] = 2
        end
    end
    if !isempty(fallback_labels)
        @warn "apply_tcode: non-positive or zero values in $(join(fallback_labels, ", ")) — " *
              "falling back uniformly to tcode 2 (first difference) across all groups."
    end

    # Transform each group with the exact same effective_tcodes
    group_datas = Vector{TimeSeriesData{T}}(undef, d.n_groups)
    for g in 1:d.n_groups
        gd = group_data(d, g)
        gd_t, _ = _apply_tcode_ts(gd, effective_tcodes)
        group_datas[g] = gd_t
    end

    # Reassemble into PanelData preserving element type T and time_labels
    total_rows = sum(nobs(gd) for gd in group_datas)
    new_data = Matrix{T}(undef, total_rows, n)
    new_group_id = Vector{Int}(undef, total_rows)
    new_time_id = Vector{Int}(undef, total_rows)
    new_time_labels = d.time_labels === nothing ? nothing :
        similar(d.time_labels, total_rows)

    row = 1
    for g in 1:d.n_groups
        gd = group_datas[g]
        nr = nobs(gd)
        new_data[row:row+nr-1, :] = gd.data
        new_group_id[row:row+nr-1] .= g
        new_time_id[row:row+nr-1] = gd.time_index
        if new_time_labels !== nothing
            new_time_labels[row:row+nr-1] = gd.dates
        end
        row += nr
    end

    balanced = _panel_is_balanced(new_group_id, new_time_id, d.n_groups)

    new_cohort_id = if d.cohort_id !== nothing
        group_cohort = Dict{Int, Int}()
        for i in 1:d.T_obs
            group_cohort[d.group_id[i]] = d.cohort_id[i]
        end
        cid = Vector{Int}(undef, total_rows)
        r = 1
        for g in 1:d.n_groups
            nr = nobs(group_datas[g])
            cid[r:r+nr-1] .= group_cohort[g]
            r += nr
        end
        cid
    else
        nothing
    end

    PanelData{T}(new_data, copy(d.varnames), d.frequency, effective_tcodes,
                 new_group_id, new_time_id, new_cohort_id, copy(d.group_names),
                 d.n_groups, n, total_rows, balanced,
                 d.desc, copy(d.vardesc), copy(d.source_refs), new_time_labels)
end

"""
    apply_tcode(d::PanelData, tcode::Int) -> PanelData

Apply the same FRED transformation code to all variables in a PanelData container.
"""
function apply_tcode(d::PanelData, tcode::Int)
    apply_tcode(d, fill(tcode, d.n_vars))
end

"""
    apply_tcode(d::PanelData) -> PanelData

Convenience method: apply the transformation codes stored in `d.tcode` group-by-group.
Equivalent to `apply_tcode(d, d.tcode)`.
"""
apply_tcode(d::PanelData) = apply_tcode(d, d.tcode)

# =============================================================================
# Inverse transformation
# =============================================================================

"""
    inverse_tcode(y::AbstractVector{<:Real}, tcode::Int;
                  x_prev::Union{AbstractVector{<:Real},Nothing}=nothing) -> Vector{Float64}

Undo a FRED transformation to recover the original series.

For difference-based codes (2, 3, 5, 6, 7), `x_prev` must supply the initial values
needed for reconstruction:
- tcode 2: `x_prev = [x₀]` (1 value)
- tcode 3: `x_prev = [x₀, x₁]` (2 values, original levels)
- tcode 5: `x_prev = [x₀]` (1 value, original level)
- tcode 6: `x_prev = [x₀, x₁]` (2 values, original levels)
- tcode 7: `x_prev = [x₀, x₁]` (2 values, original levels)

# Examples
```julia
y = [100.0, 102.0, 105.0]
yd = apply_tcode(y, 2)                        # [2.0, 3.0]
inverse_tcode(yd, 2; x_prev=[100.0])          # [102.0, 105.0]
```
"""
function inverse_tcode(y::AbstractVector{T}, tcode::Int;
                       x_prev::Union{AbstractVector{<:Real},Nothing}=nothing) where {T<:AbstractFloat}
    1 <= tcode <= 7 || throw(ArgumentError("tcode must be in 1:7, got $tcode"))
    z = Vector{T}(y)
    n = length(z)

    if tcode == 1
        return z
    elseif tcode == 4
        return exp.(z)
    elseif tcode == 2
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 2"))
        length(x_prev) < 1 && throw(ArgumentError("x_prev must have at least 1 value"))
        out = Vector{T}(undef, n)
        prev = T(x_prev[end])
        for i in 1:n
            prev = prev + z[i]
            out[i] = prev
        end
        return out
    elseif tcode == 3
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 3"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        x0 = T(x_prev[end-1])
        x1 = T(x_prev[end])
        d1_prev = x1 - x0
        d1 = Vector{T}(undef, n)
        prev_d = d1_prev
        for i in 1:n
            prev_d = prev_d + z[i]
            d1[i] = prev_d
        end
        out = Vector{T}(undef, n)
        prev_x = x1
        for i in 1:n
            prev_x = prev_x + d1[i]
            out[i] = prev_x
        end
        return out
    elseif tcode == 5
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 5"))
        length(x_prev) < 1 && throw(ArgumentError("x_prev must have at least 1 value"))
        xp0 = T(x_prev[end])
        xp0 <= zero(T) && throw(DataValidationError("x_prev must be strictly positive for inverse tcode 5"))
        log_prev = log(xp0)
        out = Vector{T}(undef, n)
        for i in 1:n
            log_prev = log_prev + z[i]
            out[i] = exp(log_prev)
        end
        return out
    elseif tcode == 6
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 6"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        xp0 = T(x_prev[end-1])
        xp1 = T(x_prev[end])
        (xp0 <= zero(T) || xp1 <= zero(T)) &&
            throw(DataValidationError("x_prev must be strictly positive for inverse tcode 6"))
        lx0 = log(xp0)
        lx1 = log(xp1)
        dlog_prev = lx1 - lx0
        out = Vector{T}(undef, n)
        log_prev = lx1
        for i in 1:n
            dlog_prev = dlog_prev + z[i]
            log_prev = log_prev + dlog_prev
            out[i] = exp(log_prev)
        end
        return out
    else  # tcode == 7
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 7"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        xm2 = T(x_prev[end-1])
        xm1 = T(x_prev[end])
        iszero(xm2) && throw(DataValidationError("x_prev[end-1] must be non-zero for inverse tcode 7"))
        pct_prev = xm1 / xm2 - one(T)
        out = Vector{T}(undef, n)
        prev_x = xm1
        for i in 1:n
            pct_prev = pct_prev + z[i]
            prev_x = prev_x * (one(T) + pct_prev)
            out[i] = prev_x
        end
        return out
    end
end

function inverse_tcode(y::AbstractVector{<:Real}, tcode::Int;
                       x_prev::Union{AbstractVector{<:Real},Nothing}=nothing)
    inverse_tcode(Float64.(y), tcode; x_prev=x_prev)
end

"""
    inverse_tcode(d::TimeSeriesData{T}, tcodes::AbstractVector{<:Integer}=d.tcode;
                  x_prev::Union{AbstractMatrix{<:Real},Nothing}=nothing) -> TimeSeriesData{T}

Invert FRED transformation codes column-by-column on a [`TimeSeriesData`](@ref) container.
When any column uses a difference-based code (2, 3, 5, 6, 7), supply initial level rows in
`x_prev` (an `m × n_vars` matrix with `m ≥ 1` for first differences and `m ≥ 2` for second
differences).
"""
function inverse_tcode(d::TimeSeriesData{T}, tcodes::AbstractVector{<:Integer}=d.tcode;
                       x_prev::Union{AbstractMatrix{<:Real},Nothing}=nothing) where {T}
    length(tcodes) == d.n_vars || throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($(d.n_vars))"))
    if x_prev !== nothing && size(x_prev, 2) != d.n_vars
        throw(ArgumentError("x_prev column count ($(size(x_prev, 2))) must match n_vars ($(d.n_vars))"))
    end
    new_data = Matrix{T}(undef, d.T_obs, d.n_vars)
    for j in 1:d.n_vars
        xp = x_prev === nothing ? nothing : @view(x_prev[:, j])
        new_data[:, j] = inverse_tcode(@view(d.data[:, j]), Int(tcodes[j]); x_prev=xp)
    end
    new_dates = isempty(d.dates) ? nothing : copy(d.dates)
    TimeSeriesData(new_data;
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=ones(Int, d.n_vars),
                   time_index=copy(d.time_index),
                   desc=desc(d),
                   vardesc=copy(d.vardesc),
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

"""
    inverse_tcode(d::PanelData{T}, tcodes::AbstractVector{<:Integer}=d.tcode;
                  x_prev::Union{AbstractDict,Nothing}=nothing) -> PanelData{T}

Invert FRED transformation codes group-by-group on a [`PanelData`](@ref) container.
For difference-based codes, pass `x_prev` as a `Dict` mapping group index (`Int`) or group
name (`String`) to an `m × n_vars` matrix of initial level rows.
"""
function inverse_tcode(d::PanelData{T}, tcodes::AbstractVector{<:Integer}=d.tcode;
                       x_prev::Union{AbstractDict,Nothing}=nothing) where {T}
    length(tcodes) == d.n_vars || throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($(d.n_vars))"))
    new_data = Matrix{T}(undef, d.T_obs, d.n_vars)
    for g in 1:d.n_groups
        mask = d.group_id .== g
        gd = group_data(d, g)
        xp_g = if x_prev === nothing
            nothing
        elseif haskey(x_prev, g)
            x_prev[g]
        elseif haskey(x_prev, d.group_names[g])
            x_prev[d.group_names[g]]
        else
            nothing
        end
        gd_inv = inverse_tcode(gd, tcodes; x_prev=xp_g)
        new_data[mask, :] = gd_inv.data
    end
    PanelData{T}(new_data, copy(d.varnames), d.frequency, ones(Int, d.n_vars),
                 copy(d.group_id), copy(d.time_id),
                 d.cohort_id === nothing ? nothing : copy(d.cohort_id),
                 copy(d.group_names), d.n_groups, d.n_vars, d.T_obs, d.balanced,
                 d.desc, copy(d.vardesc), copy(d.source_refs),
                 d.time_labels === nothing ? nothing : copy(d.time_labels))
end
