# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
FRED transformation codes (tcodes 1–7) and reversible `DataTransform` pipelines
(scaling, demeaning, polynomial/broken-trend detrending, index rebasing, and
level/IRF inversion) across `TimeSeriesData`, `PanelData`, and `CrossSectionData`.

| tcode | Name               | Formula                |
|-------|--------------------|------------------------|
| 1     | Level              | x_t                    |
| 2     | First difference   | Δx_t                   |
| 3     | Second difference  | Δ²x_t                  |
| 4     | Log                | log(x_t)               |
| 5     | Diff of log        | Δlog(x_t)              |
| 6     | Second diff of log | Δ²log(x_t)             |
| 7     | Delta pct change   | Δ(x_t/x_{t-1} − 1)     |
"""

# =============================================================================
# Internal Helpers: tcode Row Budget, Calendar Steps & Provenance
# =============================================================================

@inline function _tcode_rows_lost(tc::Int)::Int
    tc ∈ (1, 4) && return 0
    tc ∈ (2, 5) && return 1
    tc ∈ (3, 6, 7) && return 2
    return 0
end

function _parse_date_period_num(dt, freq::Frequency)::Union{Int,Nothing}
    if dt isa Dates.Date || dt isa Dates.DateTime
        d_dt = Dates.Date(dt)
        y = Dates.year(d_dt)
        m = Dates.month(d_dt)
        freq == Yearly && return y
        freq == SemiAnnual && return 2 * y + (cld(m, 6) - 1)
        freq == Quarterly && return 4 * y + (cld(m, 3) - 1)
        freq == Monthly && return 12 * y + (m - 1)
        if freq == Weekly
            monday = d_dt - Dates.Day(Dates.dayofweek(d_dt) - 1)
            return div(Dates.value(monday) - 1, 7)
        end
        freq == Daily && return Dates.value(d_dt)
        return nothing
    elseif dt isa AbstractString
        s = strip(dt)
        if freq == Yearly
            m = match(r"^(\d{4})$", s)
            m !== nothing && return parse(Int, m.captures[1])
            md = match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
            md !== nothing && return parse(Int, md.captures[1])
        elseif freq == SemiAnnual
            m = match(r"^(\d{4})H([12])$"i, s)
            m !== nothing && return 2 * parse(Int, m.captures[1]) + (parse(Int, m.captures[2]) - 1)
            md = match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
            md !== nothing && return 2 * parse(Int, md.captures[1]) + (cld(parse(Int, md.captures[2]), 6) - 1)
        elseif freq == Quarterly
            m = match(r"^(\d{4})Q([1-4])$"i, s)
            m !== nothing && return 4 * parse(Int, m.captures[1]) + (parse(Int, m.captures[2]) - 1)
            md = match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
            md !== nothing && return 4 * parse(Int, md.captures[1]) + (cld(parse(Int, md.captures[2]), 3) - 1)
        elseif freq == Monthly
            m = match(r"^(\d{4})[-M](\d{2})$"i, s)
            m !== nothing && return 12 * parse(Int, m.captures[1]) + (parse(Int, m.captures[2]) - 1)
            md = match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
            md !== nothing && return 12 * parse(Int, md.captures[1]) + (parse(Int, md.captures[2]) - 1)
        end
    end
    return nothing
end

function _is_default_time_index(ti::AbstractVector{Int})::Bool
    @inbounds for i in eachindex(ti)
        ti[i] == i || return false
    end
    return true
end

function _ts_period_numbers(d::TimeSeriesData)::Vector{Int}
    # Honor explicit non-unit gaps already encoded in time_index.
    if _has_nonunit_gaps(d.time_index)
        return d.time_index
    end
    # Prefer parsed calendar periods whenever all dates parse under d.frequency,
    # even if time_index is shifted (e.g. sliced ts[10:20, :] or dated panel groups).
    if !isempty(d.dates) && d.frequency in (Yearly, SemiAnnual, Quarterly, Monthly)
        nums = Vector{Int}(undef, d.T_obs)
        all_ok = true
        @inbounds for i in 1:d.T_obs
            p = _parse_date_period_num(d.dates[i], d.frequency)
            if p === nothing
                all_ok = false
                break
            end
            nums[i] = p
        end
        all_ok && return nums
    end
    return d.time_index
end

function _has_nonunit_gaps(periods::AbstractVector{Int})::Bool
    @inbounds for i in 2:length(periods)
        periods[i] - periods[i - 1] == 1 || return true
    end
    return false
end

function _apply_tcode_vec_gapped(x::AbstractVector{T}, tcode::Int,
                                 periods::AbstractVector{Int}) where {T<:AbstractFloat}
    n = length(x)
    if tcode == 1
        return Vector{T}(x)
    elseif tcode == 4
        any(v -> v <= zero(T), x) && throw(DataValidationError(
            "tcode 4 requires strictly positive data"))
        return log.(x)
    elseif tcode == 2
        n < 2 && return T[]
        out = fill(T(NaN), n - 1)
        @inbounds for i in 2:n
            if periods[i] - periods[i - 1] == 1
                out[i - 1] = x[i] - x[i - 1]
            end
        end
        return out
    elseif tcode == 5
        n < 2 && return T[]
        any(v -> v <= zero(T), x) && throw(DataValidationError(
            "tcode 5 requires strictly positive data"))
        out = fill(T(NaN), n - 1)
        @inbounds for i in 2:n
            if periods[i] - periods[i - 1] == 1
                out[i - 1] = log(x[i]) - log(x[i - 1])
            end
        end
        return out
    elseif tcode == 3
        n < 3 && return T[]
        out = fill(T(NaN), n - 2)
        @inbounds for i in 3:n
            if periods[i] - periods[i - 1] == 1 && periods[i - 1] - periods[i - 2] == 1
                out[i - 2] = (x[i] - x[i - 1]) - (x[i - 1] - x[i - 2])
            end
        end
        return out
    elseif tcode == 6
        n < 3 && return T[]
        any(v -> v <= zero(T), x) && throw(DataValidationError(
            "tcode 6 requires strictly positive data"))
        out = fill(T(NaN), n - 2)
        @inbounds for i in 3:n
            if periods[i] - periods[i - 1] == 1 && periods[i - 1] - periods[i - 2] == 1
                out[i - 2] = (log(x[i]) - log(x[i - 1])) - (log(x[i - 1]) - log(x[i - 2]))
            end
        end
        return out
    else  # tcode == 7
        n < 3 && return T[]
        @inbounds for i in 3:n
            if periods[i] - periods[i - 1] == 1 && periods[i - 1] - periods[i - 2] == 1
                (iszero(x[i - 1]) || iszero(x[i - 2])) && throw(DataValidationError(
                    "tcode 7 requires non-zero lagged values (division by zero at x_{t-1} == 0)"))
            end
        end
        out = fill(T(NaN), n - 2)
        @inbounds for i in 3:n
            if periods[i] - periods[i - 1] == 1 && periods[i - 1] - periods[i - 2] == 1
                out[i - 2] = (x[i] / x[i - 1] - one(T)) - (x[i - 1] / x[i - 2] - one(T))
            end
        end
        return out
    end
end

function _record_tcode_vardesc(vd::Dict{String,String}, varnames::Vector{String},
                               orig_tcodes::Vector{Int}, eff_tcodes::Vector{Int})::Dict{String,String}
    out = copy(vd)
    for j in eachindex(varnames)
        tc = orig_tcodes[j]
        eff = eff_tcodes[j]
        (tc == 1 && eff == 1) && continue
        tag = eff == tc ? "[tcode=$eff]" : "[tcode=$tc->$eff]"
        nm = varnames[j]
        prev = get(out, nm, "")
        out[nm] = isempty(prev) ? tag : (prev * " " * tag)
    end
    return out
end

function _tcode_needs_fallback(x::AbstractVector{T}, tc::Int,
                               periods::Union{Nothing,AbstractVector{Int}}=nothing)::Bool where {T<:AbstractFloat}
    if tc in (4, 5, 6)
        return any(v -> v <= zero(T), x)
    elseif tc == 7
        n = length(x)
        n < 2 && return false
        if periods === nothing || !_has_nonunit_gaps(periods)
            return any(iszero, @view(x[1:end-1]))
        else
            @inbounds for i in 3:n
                if periods[i] - periods[i - 1] == 1 && periods[i - 1] - periods[i - 2] == 1
                    (iszero(x[i - 1]) || iszero(x[i - 2])) && return true
                end
            end
            return false
        end
    end
    return false
end

# =============================================================================
# Univariate apply_tcode
# =============================================================================

"""
    apply_tcode(y::AbstractVector{T}, tcode::Int) -> Vector{T}

Apply a stationarity transformation code (`1:7`) to a univariate series, preserving
floating-point element type `T` (non-float real vectors are promoted to `Float64`).

# Arguments
- `y::AbstractVector`: Input series in levels.
- `tcode::Int`: Transformation code in `1:7`.

# Returns
- `Vector{T}`: Transformed series (`length(y)` for codes 1 and 4, `length(y) - 1` for
  codes 2 and 5, and `length(y) - 2` for codes 3, 6, and 7).

# Throws
- `ArgumentError`: If `tcode` is outside `1:7`.
- `DataValidationError`: If codes 4–6 receive non-positive values or code 7 encounters
  zero lagged values (`x_{t-1} == 0`).

# Examples
```julia
y = [100.0, 102.0, 105.0, 103.0, 108.0]
apply_tcode(y, 5)
```

# See Also
[`inverse_tcode`](@ref), [`transform_tcode`](@ref)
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

function _apply_tcode_ts_with_codes(d::TimeSeriesData{T}, tcodes::Vector{Int};
                                   strict::Bool=false) where {T}
    n = d.n_vars
    length(tcodes) != n && throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($n)"))
    all(tc -> 1 <= tc <= 7, tcodes) || throw(ArgumentError(
        "All tcodes must be in 1:7, got $tcodes"))

    periods = _ts_period_numbers(d)
    gapped = _has_nonunit_gaps(periods)

    effective_tcodes = copy(tcodes)
    cols = Vector{Vector{T}}(undef, n)
    fallback_labels = String[]
    for j in 1:n
        col = @view(d.data[:, j])
        tc = tcodes[j]
        cols[j] = try
            if gapped
                _apply_tcode_vec_gapped(col, tc, periods)
            else
                apply_tcode(col, tc)
            end
        catch e
            if !strict && (e isa DataValidationError || e isa ArgumentError) && tc >= 4
                push!(fallback_labels, "'$(d.varnames[j])' (tcode=$tc)")
                effective_tcodes[j] = 2
                gapped ? _apply_tcode_vec_gapped(col, 2, periods) : apply_tcode(col, 2)
            else
                rethrow(e)
            end
        end
    end

    max_lost = maximum(_tcode_rows_lost(tc) for tc in effective_tcodes)
    new_T = d.T_obs - max_lost
    new_T < 1 && throw(DataValidationError("Not enough observations after transformation"))

    new_data = Matrix{T}(undef, new_T, n)
    for j in 1:n
        offset = length(cols[j]) - new_T
        new_data[:, j] = cols[j][(offset + 1):end]
    end

    new_ti = d.time_index[(max_lost + 1):end]
    new_dates = isempty(d.dates) ? nothing : d.dates[(max_lost + 1):end]
    new_vd = _record_tcode_vardesc(d.vardesc, d.varnames, tcodes, effective_tcodes)

    # Reset output tcode to 1 so calling apply_tcode(apply_tcode(d)) is idempotent.
    ts = TimeSeriesData(new_data;
                        varnames=copy(d.varnames),
                        frequency=d.frequency,
                        tcode=ones(Int, n),
                        time_index=new_ti,
                        desc=desc(d),
                        vardesc=new_vd,
                        source_refs=copy(d.source_refs),
                        dates=new_dates)
    return ts, fallback_labels, effective_tcodes
end

function _apply_tcode_ts(d::TimeSeriesData{T}, tcodes::Vector{Int};
                         strict::Bool=false) where {T}
    ts, fallback_labels, _ = _apply_tcode_ts_with_codes(d, tcodes; strict=strict)
    return ts, fallback_labels
end

"""
    apply_tcode(d::TimeSeriesData, tcodes::Vector{Int}; strict::Bool=false) -> TimeSeriesData
    apply_tcode(d::TimeSeriesData, tcode::Int; strict::Bool=false) -> TimeSeriesData
    apply_tcode(d::TimeSeriesData; strict::Bool=false) -> TimeSeriesData

Apply per-variable stationarity transformation codes to a [`TimeSeriesData`](@ref)
container, inserting `NaN` across non-unit calendar gaps in `time_index` or `dates`
rather than differencing across holes. The returned container resets `tcode` to all
`1`s so repeated `apply_tcode(apply_tcode(d))` is idempotent, while recording applied
codes (`[tcode=eff]` or `[tcode=tc->eff]`) in `vardesc`.

# Arguments
- `d::TimeSeriesData`: Input time-series container.
- `tcodes::Vector{Int}`: Per-variable transformation codes in `1:7` (defaults to `d.tcode`).

# Keyword Arguments
- `strict::Bool=false`: When `true`, throw [`DataValidationError`](@ref) on non-positive
  values under codes 4–6 or zero lags under code 7 instead of falling back to code 2.

# Returns
- `TimeSeriesData{T}`: Transformed container with `tcode` reset to `ones(Int, n_vars)` and
  leading rows trimmed uniformly to the shortest transformed series.

# Examples
```julia
d = TimeSeriesData(rand(50, 3) .+ 1.0; varnames=["GDP", "CPI", "FFR"], tcode=[5, 5, 1])
d_tr = apply_tcode(d)
```

# See Also
[`inverse_tcode`](@ref), [`transform_tcode`](@ref)
"""
function apply_tcode(d::TimeSeriesData{T}, tcodes::Vector{Int};
                     strict::Bool=false) where {T}
    ts, fallback_labels = _apply_tcode_ts(d, tcodes; strict=strict)
    if !isempty(fallback_labels)
        @warn "apply_tcode: non-positive values in $(join(fallback_labels, ", ")) — " *
              "falling back to tcode 2 (first difference)."
    end
    return ts
end

function apply_tcode(d::TimeSeriesData, tcode::Int; strict::Bool=false)
    apply_tcode(d, fill(tcode, d.n_vars); strict=strict)
end

apply_tcode(d::TimeSeriesData; strict::Bool=false) = apply_tcode(d, d.tcode; strict=strict)

# =============================================================================
# PanelData apply_tcode (group-by-group, uniform effective codes, gap-aware)
# =============================================================================

function _apply_tcode_panel_with_codes(d::PanelData{T}, tcodes::Vector{Int};
                                       strict::Bool=false) where {T}
    n = d.n_vars
    length(tcodes) != n && throw(ArgumentError(
        "tcodes length ($(length(tcodes))) must match n_vars ($n)"))
    all(tc -> 1 <= tc <= 7, tcodes) || throw(ArgumentError(
        "All tcodes must be in 1:7, got $tcodes"))

    # Resolve effective tcodes uniformly across ALL entities so a column NEVER
    # mixes log-diffs and level-diffs across groups.
    effective_tcodes = copy(tcodes)
    fallback_labels = String[]
    for j in 1:n
        tc = tcodes[j]
        needs_fallback = false
        if tc in (4, 5, 6)
            needs_fallback = any(v -> v <= zero(T), @view(d.data[:, j]))
        elseif tc == 7
            for g in 1:d.n_groups
                gd = group_data(d, g)
                periods = _ts_period_numbers(gd)
                if _tcode_needs_fallback(@view(gd.data[:, j]), 7, periods)
                    needs_fallback = true
                    break
                end
            end
        end
        if needs_fallback
            if strict
                throw(DataValidationError(
                    "tcode $tc failed domain validation for variable '$(d.varnames[j])'"))
            end
            push!(fallback_labels, "'$(d.varnames[j])' (tcode=$tc)")
            effective_tcodes[j] = 2
        end
    end

    if !isempty(fallback_labels)
        @warn "apply_tcode: non-positive or zero values in $(join(fallback_labels, ", ")) — " *
              "falling back uniformly to tcode 2 (first difference) across all groups."
    end

    group_datas = Vector{TimeSeriesData{T}}(undef, d.n_groups)
    orig_rows = Vector{Vector{Int}}(undef, d.n_groups)
    for g in 1:d.n_groups
        rows_g = findall(==(g), d.group_id)
        if length(rows_g) > 1 && !issorted(rows_g; by = i -> d.time_id[i])
            sort!(rows_g; by = i -> d.time_id[i])
        end
        orig_rows[g] = rows_g
        gd = group_data(d, g)
        gd_t, _ = _apply_tcode_ts(gd, effective_tcodes; strict=true)
        group_datas[g] = gd_t
    end

    # Assemble surviving rows; if input was unsorted, restore original input row order.
    total_rows = sum(nobs(gd) for gd in group_datas)
    surv = Vector{Tuple{Int,Int,Int}}(undef, total_rows)
    pos = 0
    for g in 1:d.n_groups
        gd = group_datas[g]
        nr = nobs(gd)
        rows_g = orig_rows[g]
        lost = length(rows_g) - nr
        @inbounds for j in 1:nr
            pos += 1
            surv[pos] = (rows_g[lost + j], g, j)
        end
    end
    if !issorted(surv; by=first)
        sort!(surv; by=first)
    end
    new_data = Matrix{T}(undef, total_rows, n)
    new_group_id = Vector{Int}(undef, total_rows)
    new_time_id = Vector{Int}(undef, total_rows)
    new_time_labels = d.time_labels === nothing ? nothing :
        similar(d.time_labels, total_rows)
    new_cohort_id = d.cohort_id === nothing ? nothing : Vector{Int}(undef, total_rows)
    @inbounds for r in 1:total_rows
        orig_i, g, j = surv[r]
        gd = group_datas[g]
        new_data[r, :] = @view gd.data[j, :]
        new_group_id[r] = g
        new_time_id[r] = gd.time_index[j]
        if new_time_labels !== nothing
            new_time_labels[r] = gd.dates[j]
        end
        if new_cohort_id !== nothing
            new_cohort_id[r] = d.cohort_id[orig_i]
        end
    end

    balanced = _panel_is_balanced(new_group_id, new_time_id, d.n_groups)

    new_vd = _record_tcode_vardesc(d.vardesc, d.varnames, tcodes, effective_tcodes)
    pd = PanelData{T}(new_data, copy(d.varnames), d.frequency, ones(Int, n),
                      new_group_id, new_time_id, new_cohort_id, copy(d.group_names),
                      d.n_groups, n, total_rows, balanced,
                      d.desc, new_vd, copy(d.source_refs), new_time_labels)
    return pd, effective_tcodes
end

"""
    apply_tcode(d::PanelData, tcodes::Vector{Int}; strict::Bool=false) -> PanelData
    apply_tcode(d::PanelData, tcode::Int; strict::Bool=false) -> PanelData
    apply_tcode(d::PanelData; strict::Bool=false) -> PanelData

Apply per-variable stationarity transformation codes to a [`PanelData`](@ref) container
entity-by-entity, inserting `NaN` across non-unit gaps in `time_id`. Resolves fallback
codes uniformly across all entities when `strict=false`, resets output `tcode` to all
`1`s for idempotence, and records applied codes in `vardesc`.

# Arguments
- `d::PanelData`: Input panel data container.
- `tcodes::Vector{Int}`: Per-variable transformation codes in `1:7` (defaults to `d.tcode`).

# Keyword Arguments
- `strict::Bool=false`: Throw [`DataValidationError`](@ref) on domain violations instead
  of falling back uniformly to code 2.

# Returns
- `PanelData{T}`: Transformed panel with `tcode` reset to `ones(Int, n_vars)`.

# Examples
```julia
pd = xtset(df, :id, :t)
pd_tr = apply_tcode(pd, [5, 2, 1])
```

# See Also
[`inverse_tcode`](@ref), [`transform_tcode`](@ref)
"""
function apply_tcode(d::PanelData{T}, tcodes::Vector{Int}; strict::Bool=false) where {T}
    pd, _ = _apply_tcode_panel_with_codes(d, tcodes; strict=strict)
    return pd
end

function apply_tcode(d::PanelData, tcode::Int; strict::Bool=false)
    apply_tcode(d, fill(tcode, d.n_vars); strict=strict)
end

apply_tcode(d::PanelData; strict::Bool=false) = apply_tcode(d, d.tcode; strict=strict)

# =============================================================================
# Inverse transformation (tcode)
# =============================================================================

"""
    inverse_tcode(y::AbstractVector{<:Real}, tcode::Int;
                  x_prev::Union{AbstractVector{<:Real},Nothing}=nothing) -> Vector{T}

Undo a stationarity transformation code (`1:7`) to recover the original level series.

# Arguments
- `y::AbstractVector`: Transformed series.
- `tcode::Int`: Transformation code in `1:7` that produced `y`.

# Keyword Arguments
- `x_prev::Union{AbstractVector{<:Real},Nothing}=nothing`: Initial level anchors required
  for difference-based codes (`[x₀]` for codes 2 and 5; `[x₀, x₁]` for codes 3, 6, and 7).

# Returns
- `Vector{T}`: Reconstructed series in original units.

# Throws
- `ArgumentError`: If `tcode` is outside `1:7` or `x_prev` is missing or too short.
- `DataValidationError`: If `x_prev` violates positivity (codes 5–6) or non-zero (code 7).

# Examples
```julia
y = [100.0, 102.0, 105.0]
yd = apply_tcode(y, 2)
inverse_tcode(yd, 2; x_prev=[100.0])
```

# See Also
[`apply_tcode`](@ref), [`transform_tcode`](@ref), [`invert_transform`](@ref)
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
        @inbounds for i in 1:n
            prev = prev + z[i]
            out[i] = prev
        end
        return out
    elseif tcode == 3
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 3"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        x0 = T(x_prev[end - 1])
        x1 = T(x_prev[end])
        prev_d = x1 - x0
        prev_x = x1
        out = Vector{T}(undef, n)
        @inbounds for i in 1:n
            prev_d = prev_d + z[i]
            prev_x = prev_x + prev_d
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
        @inbounds for i in 1:n
            log_prev = log_prev + z[i]
            out[i] = exp(log_prev)
        end
        return out
    elseif tcode == 6
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 6"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        xp0 = T(x_prev[end - 1])
        xp1 = T(x_prev[end])
        (xp0 <= zero(T) || xp1 <= zero(T)) &&
            throw(DataValidationError("x_prev must be strictly positive for inverse tcode 6"))
        dlog_prev = log(xp1) - log(xp0)
        log_prev = log(xp1)
        out = Vector{T}(undef, n)
        @inbounds for i in 1:n
            dlog_prev = dlog_prev + z[i]
            log_prev = log_prev + dlog_prev
            out[i] = exp(log_prev)
        end
        return out
    else  # tcode == 7
        x_prev === nothing && throw(ArgumentError("x_prev required for inverse tcode 7"))
        length(x_prev) < 2 && throw(ArgumentError("x_prev must have at least 2 values"))
        xm2 = T(x_prev[end - 1])
        xm1 = T(x_prev[end])
        iszero(xm2) && throw(DataValidationError("x_prev[end-1] must be non-zero for inverse tcode 7"))
        pct_prev = xm1 / xm2 - one(T)
        prev_x = xm1
        out = Vector{T}(undef, n)
        @inbounds for i in 1:n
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

const _TCODE_TAG_RE = r"(?:^|\s+)\[tcode=(\d+)(?:->(\d+))?\]$"

function _resolve_inverse_tcodes(d::AbstractMacroData,
                                 tcodes::Union{AbstractVector{<:Integer},Nothing})::Vector{Int}
    if tcodes !== nothing
        length(tcodes) == nvars(d) || throw(ArgumentError(
            "tcodes length ($(length(tcodes))) must match n_vars ($(nvars(d)))"))
        return Int[Int(tc) for tc in tcodes]
    end
    if any(!=(1), d.tcode)
        return copy(d.tcode)
    end
    inferred = ones(Int, nvars(d))
    for j in 1:nvars(d)
        txt = get(d.vardesc, d.varnames[j], "")
        isempty(txt) && continue
        m = match(_TCODE_TAG_RE, txt)
        if m !== nothing
            inferred[j] = m.captures[2] !== nothing ? parse(Int, m.captures[2]) : parse(Int, m.captures[1])
        end
    end
    return inferred
end

function _strip_tcode_vardesc(vd::Dict{String,String}, varnames::Vector{String},
                              tcodes::Vector{Int})::Dict{String,String}
    out = copy(vd)
    for j in eachindex(varnames)
        tcodes[j] == 1 && continue
        nm = varnames[j]
        haskey(out, nm) || continue
        cleaned = replace(out[nm], _TCODE_TAG_RE => "")
        if isempty(cleaned)
            delete!(out, nm)
        else
            out[nm] = cleaned
        end
    end
    return out
end

"""
    inverse_tcode(d::TimeSeriesData{T}, tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing;
                  x_prev::Union{AbstractMatrix{<:Real},Nothing}=nothing) -> TimeSeriesData{T}

Invert transformation codes column-by-column on a [`TimeSeriesData`](@ref) container.
When `tcodes` is omitted (`nothing`), uses `d.tcode` if any entry differs from `1`,
otherwise infers effective codes from trailing `[tcode=eff]` / `[tcode=tc->eff]`
provenance tags written to `d.vardesc` by [`apply_tcode`](@ref) and strips the
consumed tags from the reconstructed `vardesc`.

# Arguments
- `d::TimeSeriesData`: Transformed time-series container.
- `tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing`: Applied codes per column (or `nothing` to infer from `d.tcode` / `d.vardesc`).

# Keyword Arguments
- `x_prev::Union{AbstractMatrix{<:Real},Nothing}=nothing`: Initial level rows (`m × n_vars`).

# Returns
- `TimeSeriesData{T}`: Reconstructed level container with `tcode` set to `ones(Int, n_vars)`.
"""
function inverse_tcode(d::TimeSeriesData{T},
                       tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing;
                       x_prev::Union{AbstractMatrix{<:Real},Nothing}=nothing) where {T}
    eff_tc = _resolve_inverse_tcodes(d, tcodes)
    if x_prev !== nothing && size(x_prev, 2) != d.n_vars
        throw(ArgumentError("x_prev column count ($(size(x_prev, 2))) must match n_vars ($(d.n_vars))"))
    end
    new_data = Matrix{T}(undef, d.T_obs, d.n_vars)
    for j in 1:d.n_vars
        xp = x_prev === nothing ? nothing : @view(x_prev[:, j])
        new_data[:, j] = inverse_tcode(@view(d.data[:, j]), eff_tc[j]; x_prev=xp)
    end
    new_dates = isempty(d.dates) ? nothing : copy(d.dates)
    new_vd = _strip_tcode_vardesc(d.vardesc, d.varnames, eff_tc)
    TimeSeriesData(new_data;
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=ones(Int, d.n_vars),
                   time_index=copy(d.time_index),
                   desc=desc(d),
                   vardesc=new_vd,
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

"""
    inverse_tcode(d::PanelData{T}, tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing;
                  x_prev::Union{AbstractDict,Nothing}=nothing) -> PanelData{T}

Invert transformation codes group-by-group on a [`PanelData`](@ref) container.
When `tcodes` is omitted (`nothing`), uses `d.tcode` if any entry differs from `1`,
otherwise infers effective codes from trailing `[tcode=eff]` / `[tcode=tc->eff]`
provenance tags written to `d.vardesc` by [`apply_tcode`](@ref) and strips the
consumed tags from the reconstructed `vardesc`.

# Arguments
- `d::PanelData`: Transformed panel data container.
- `tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing`: Applied codes per column (or `nothing` to infer from `d.tcode` / `d.vardesc`).

# Keyword Arguments
- `x_prev::Union{AbstractDict,Nothing}=nothing`: Dictionary mapping group index (`Int`) or
  group name (`String`) to an `m × n_vars` anchor matrix.

# Returns
- `PanelData{T}`: Reconstructed level panel with `tcode` set to `ones(Int, n_vars)`.
"""
function inverse_tcode(d::PanelData{T},
                       tcodes::Union{AbstractVector{<:Integer},Nothing}=nothing;
                       x_prev::Union{AbstractDict,Nothing}=nothing) where {T}
    eff_tc = _resolve_inverse_tcodes(d, tcodes)
    new_data = Matrix{T}(undef, d.T_obs, d.n_vars)
    for g in 1:d.n_groups
        rows = findall(==(g), d.group_id)
        if length(rows) > 1 && !issorted(rows; by = i -> d.time_id[i])
            sort!(rows; by = i -> d.time_id[i])
        end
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
        gd_inv = inverse_tcode(gd, eff_tc; x_prev=xp_g)
        new_data[rows, :] = gd_inv.data
    end
    new_vd = _strip_tcode_vardesc(d.vardesc, d.varnames, eff_tc)
    PanelData{T}(new_data, copy(d.varnames), d.frequency, ones(Int, d.n_vars),
                 copy(d.group_id), copy(d.time_id),
                 d.cohort_id === nothing ? nothing : copy(d.cohort_id),
                 copy(d.group_names), d.n_groups, d.n_vars, d.T_obs, d.balanced,
                 d.desc, new_vd, copy(d.source_refs),
                 d.time_labels === nothing ? nothing : copy(d.time_labels))
end

# =============================================================================
# Reversible DataTransform Helpers: Containers, Masks, Quantiles, Basis
# =============================================================================

_container_kind(::TimeSeriesData) = :timeseries
_container_kind(::PanelData) = :panel
_container_kind(::CrossSectionData) = :cross_section

_dt_eltype(::DataTransform{T}) where {T} = T
_data_eltype(::TimeSeriesData{T}) where {T} = T
_data_eltype(::PanelData{T}) where {T} = T
_data_eltype(::CrossSectionData{T}) where {T} = T

function _replace_container_data(d::TimeSeriesData{T}, new_data::Matrix{T}) where {T}
    return TimeSeriesData{T}(new_data, copy(d.varnames), d.frequency, copy(d.tcode),
                             copy(d.time_index), d.T_obs, d.n_vars, d.desc,
                             copy(d.vardesc), copy(d.source_refs),
                             isempty(d.dates) ? String[] : copy(d.dates))
end

function _replace_container_data(d::PanelData{T}, new_data::Matrix{T}) where {T}
    return PanelData{T}(new_data, copy(d.varnames), d.frequency, copy(d.tcode),
                        copy(d.group_id), copy(d.time_id),
                        d.cohort_id === nothing ? nothing : copy(d.cohort_id),
                        copy(d.group_names), d.n_groups, d.n_vars, d.T_obs, d.balanced,
                        d.desc, copy(d.vardesc), copy(d.source_refs),
                        d.time_labels === nothing ? nothing : copy(d.time_labels))
end

function _replace_container_data(d::CrossSectionData{T}, new_data::Matrix{T}) where {T}
    return CrossSectionData{T}(new_data, copy(d.varnames), copy(d.obs_id),
                               d.N_obs, d.n_vars, d.desc, copy(d.vardesc),
                               copy(d.source_refs), copy(d.obs_labels),
                               d.weights === nothing ? nothing : copy(d.weights))
end

function _make_single_transform(varnames::Vector{String}, ckind::Symbol,
                                skind::Symbol, smethod::Symbol,
                                active::Vector{Bool},
                                centers::Matrix{T}, scales::Matrix{T};
                                group_keys::Vector{String}=String[],
                                time_keys::Vector{Int}=Int[],
                                tcodes::Vector{Int}=ones(Int, length(varnames)),
                                x_prevs::Dict{String,Matrix{T}}=Dict{String,Matrix{T}}(),
                                trend_degree::Int=0,
                                trend_breaks::Vector{Int}=Int[],
                                trend_coefs::Dict{String,Matrix{T}}=Dict{String,Matrix{T}}(),
                                trend_meta::Dict{String,Vector{T}}=Dict{String,Vector{T}}()) where {T<:AbstractFloat}
    return DataTransform{T}(
        copy(varnames), ckind,
        Symbol[skind], Symbol[smethod],
        Vector{Bool}[active],
        Matrix{T}[centers], Matrix{T}[scales],
        Vector{String}[group_keys], Vector{Int}[time_keys],
        Vector{Int}[tcodes],
        Dict{String,Matrix{T}}[x_prevs],
        Int[trend_degree],
        Vector{Int}[trend_breaks],
        Dict{String,Matrix{T}}[trend_coefs],
        Dict{String,Vector{T}}[trend_meta],
    )
end

function _resolve_transform_mask(d::AbstractMacroData, vars, exclude)::Vector{Bool}
    n = nvars(d)
    mask = if vars === nothing
        fill(true, n)
    else
        m = fill(false, n)
        if vars isa AbstractVector
            for idx in _resolve_col_indices(d, vars)
                m[idx] = true
            end
        else
            m[_resolve_col_index(d, vars)] = true
        end
        m
    end
    if exclude !== nothing
        if exclude isa AbstractVector
            for idx in _resolve_col_indices(d, exclude)
                mask[idx] = false
            end
        else
            mask[_resolve_col_index(d, exclude)] = false
        end
    end
    return mask
end

function _is_binary_col(x::AbstractVector{<:AbstractFloat})::Bool
    has_finite = false
    @inbounds for v in x
        if isfinite(v)
            has_finite = true
            (v == 0 || v == 1) || return false
        end
    end
    return has_finite
end

function _weighted_quantile_sorted(xs::Vector{Float64}, ws::Vector{Float64}, q::Float64)::Float64
    n = length(xs)
    n == 1 && return xs[1]
    cw = cumsum(ws)
    mid = cw .- 0.5 .* ws
    q <= mid[1] && return xs[1]
    q >= mid[end] && return xs[end]
    @inbounds for i in 1:(n - 1)
        if q <= mid[i + 1]
            denom = mid[i + 1] - mid[i]
            t = denom > 0.0 ? (q - mid[i]) / denom : 0.0
            return xs[i] + t * (xs[i + 1] - xs[i])
        end
    end
    return xs[end]
end

function _validate_scale_weights(weights, n::Int)::Vector{Float64}
    length(weights) == n || throw(ArgumentError(
        "weights length ($(length(weights))) must match nobs ($n)"))
    wv = Float64[Float64(x) for x in weights]
    all(x -> isfinite(x) && x >= 0.0, wv) || throw(DataValidationError(
        "weights must be finite and non-negative"))
    sum(wv) > 0.0 || throw(DataValidationError("weights must have positive sum"))
    return wv
end

function _col_center_scale(col::AbstractVector{T}, w::Union{Nothing,AbstractVector{Float64}},
                           method::Symbol)::Tuple{T,T,Bool} where {T<:AbstractFloat}
    xs = Float64[]
    ws = w === nothing ? nothing : Float64[]
    @inbounds for i in eachindex(col)
        v = Float64(col[i])
        if isfinite(v)
            if w === nothing
                push!(xs, v)
            else
                wi = w[i]
                if isfinite(wi) && wi >= 0.0
                    push!(xs, v)
                    push!(ws, wi)
                end
            end
        end
    end
    isempty(xs) && return (zero(T), one(T), false)
    if ws !== nothing
        wsum = sum(ws)
        wsum <= 0.0 && return (zero(T), one(T), false)
        ws ./= wsum
        # Keep positive-weight observations for extrema and weighted quantiles
        pos = findall(>(0.0), ws)
        xs = xs[pos]
        ws = ws[pos]
    end

    n = length(xs)
    if method == :demean
        mu = ws === nothing ? mean(xs) : sum(ws .* xs)
        return (T(mu), one(T), true)
    elseif method == :zscore
        mu = ws === nothing ? mean(xs) : sum(ws .* xs)
        v = if n <= 1
            0.0
        elseif ws === nothing
            var(xs; mean=mu, corrected=true)
        else
            denom = 1.0 - sum(abs2, ws)
            denom > eps(Float64) ? sum(ws .* abs2.(xs .- mu)) / denom : 0.0
        end
        sd = sqrt(max(v, 0.0))
        sc = (isfinite(sd) && sd > 0.0) ? sd : 1.0
        return (T(mu), T(sc), true)
    elseif method == :minmax
        lo = minimum(xs)
        hi = maximum(xs)
        rng = hi - lo
        sc = (isfinite(rng) && rng > 0.0) ? rng : 1.0
        return (T(lo), T(sc), true)
    elseif method == :iqr
        if ws === nothing
            med = median(xs)
            q25 = quantile(xs, 0.25)
            q75 = quantile(xs, 0.75)
        else
            perm = sortperm(xs)
            xp = xs[perm]
            wp = ws[perm]
            med = _weighted_quantile_sorted(xp, wp, 0.5)
            q25 = _weighted_quantile_sorted(xp, wp, 0.25)
            q75 = _weighted_quantile_sorted(xp, wp, 0.75)
        end
        iqr_val = q75 - q25
        sc = (isfinite(iqr_val) && iqr_val > 0.0) ? iqr_val : 1.0
        return (T(med), T(sc), true)
    elseif method == :mad
        if ws === nothing
            med = median(xs)
            mad_val = median(abs.(xs .- med))
        else
            perm = sortperm(xs)
            xp = xs[perm]
            wp = ws[perm]
            med = _weighted_quantile_sorted(xp, wp, 0.5)
            ad = abs.(xp .- med)
            ap = sortperm(ad)
            mad_val = _weighted_quantile_sorted(ad[ap], wp[ap], 0.5)
        end
        # Consistency factor 1 / Phi^{-1}(0.75)
        s = 1.482602218505602 * mad_val
        sc = (isfinite(s) && s > 0.0) ? s : 1.0
        return (T(med), T(sc), true)
    else
        throw(ArgumentError(
            "Unknown scaling method :$method. Choose :zscore, :demean, :minmax, :iqr, or :mad."))
    end
end

# Polynomial + structural-break trend design matrix
function _trend_basis(t_vals::AbstractVector{<:Real}, degree::Int,
                      breaks::Vector{Int}, t0::Float64, t_scale::Float64)::Matrix{Float64}
    n = length(t_vals)
    nb = length(breaks)
    n_cols = (degree + 1) + nb * (degree + 1)
    X = Matrix{Float64}(undef, n, n_cols)
    inv_sc = t_scale > 0.0 ? inv(t_scale) : 1.0
    @inbounds for i in 1:n
        ti = Float64(t_vals[i])
        tau = (ti - t0) * inv_sc
        X[i, 1] = 1.0
        p = 1.0
        for k in 1:degree
            p *= tau
            X[i, k + 1] = p
        end
        col = degree + 2
        for b in breaks
            bf = Float64(b)
            if ti >= bf
                taub = (ti - bf) * inv_sc
                X[i, col] = 1.0
                pb = 1.0
                for k in 1:degree
                    pb *= taub
                    X[i, col + k] = pb
                end
            else
                for k in 0:degree
                    X[i, col + k] = 0.0
                end
            end
            col += degree + 1
        end
    end
    return X
end

function _median_pos_step(t_vals::AbstractVector{<:Real})::Float64
    diffs = Float64[]
    @inbounds for i in 2:length(t_vals)
        dt = Float64(t_vals[i]) - Float64(t_vals[i - 1])
        dt > 0.0 && push!(diffs, dt)
    end
    return isempty(diffs) ? 1.0 : median(diffs)
end

function _fit_poly_trend(y::AbstractVector{T}, degree::Int;
                         breaks::Vector{Int}=Int[],
                         t_vals::AbstractVector{<:Real}=1:length(y)) where {T<:AbstractFloat}
    degree >= 0 || throw(ArgumentError("degree must be >= 0, got $degree"))
    n = length(y)
    length(t_vals) == n || throw(ArgumentError(
        "t_vals length ($(length(t_vals))) must match series length ($n)"))
    t_min = Float64(minimum(t_vals))
    t_max = Float64(maximum(t_vals))
    t_scale = max(t_max - t_min, 1.0)
    t_last = Float64(t_vals[end])
    step_est = _median_pos_step(t_vals)
    X = _trend_basis(t_vals, degree, breaks, t_min, t_scale)
    ok = findall(isfinite, y)
    coefs = if isempty(ok)
        zeros(Float64, size(X, 2))
    else
        X[ok, :] \ Float64.(y[ok])
    end
    tr_vec = T.(X * coefs)
    cyc_vec = Vector{T}(undef, n)
    @inbounds for i in 1:n
        cyc_vec[i] = isfinite(y[i]) ? (y[i] - tr_vec[i]) : T(NaN)
    end
    meta = T[T(t_min), T(t_scale), T(t_last), T(step_est), T(n)]
    return tr_vec, cyc_vec, T.(coefs), meta
end

function _resolve_break_positions(breaks, t_vals::Vector{Int},
                                  dts::Union{Nothing,_DateVector},
                                  freq::Frequency;
                                  date_t_ids::Union{Nothing,Vector{Int}}=nothing)::Vector{Int}
    breaks === nothing && return Int[]
    raw = breaks isa AbstractVector ? breaks : [breaks]
    isempty(raw) && return Int[]
    t_set = Set(t_vals)
    t_min, t_max = extrema(t_vals)
    dt_ids = date_t_ids === nothing ? t_vals : date_t_ids
    out = Int[]
    for b in raw
        pos = if b isa Integer && !(b isa Bool)
            bi = Int(b)
            if bi in t_set
                bi
            elseif 1 <= bi <= length(t_vals)
                t_vals[bi]
            else
                throw(ArgumentError("Break position $bi is outside time range [$t_min, $t_max] and row range 1:$(length(t_vals))"))
            end
        elseif b isa AbstractString || b isa Dates.Date || b isa Dates.DateTime
            (dts === nothing || isempty(dts)) && throw(ArgumentError(
                "Calendar break '$b' requires dates or time_labels metadata"))
            idx = _find_date_index(dts, b, freq)
            idx === nothing && throw(ArgumentError("Break date '$b' not found in dates"))
            dt_ids[idx]
        else
            throw(ArgumentError("Unsupported break specification of type $(typeof(b))"))
        end
        (t_min < pos <= t_max) && push!(out, pos)
    end
    return sort!(unique!(out))
end

function _resolve_base_rows(d::TimeSeriesData, base; strict_time_id::Bool=false)::Vector{Int}
    use_time_id = strict_time_id || !_is_default_time_index(d.time_index)
    if base isa Pair
        a, b = base.first, base.second
        if (a isa Integer && !(a isa Bool)) && (b isa Integer && !(b isa Bool))
            ai, bi = Int(a), Int(b)
            ai <= bi || throw(ArgumentError("Rebase window start ($ai) must be <= end ($bi)"))
            idxs = if use_time_id
                findall(t -> ai <= t <= bi, d.time_index)
            else
                findall(i -> ai <= i <= bi, 1:d.T_obs)
            end
            isempty(idxs) && throw(ArgumentError("No observations in rebase window $ai => $bi"))
            return idxs
        elseif (a isa AbstractString || a isa Dates.Date || a isa Dates.DateTime) &&
               (b isa AbstractString || b isa Dates.Date || b isa Dates.DateTime)
            isempty(d.dates) && throw(ArgumentError("Calendar rebase window requires dates metadata"))
            pa = _parse_date_period_num(a, d.frequency)
            pb = _parse_date_period_num(b, d.frequency)
            if pa !== nothing && pb !== nothing && d.frequency in (Yearly, SemiAnnual, Quarterly, Monthly)
                pa <= pb || throw(ArgumentError("Rebase window start '$a' must be <= end '$b'"))
                idxs = Int[]
                for i in 1:d.T_obs
                    pi = _parse_date_period_num(d.dates[i], d.frequency)
                    if pi !== nothing && pa <= pi <= pb
                        push!(idxs, i)
                    end
                end
                isempty(idxs) && throw(ArgumentError("No observations in rebase window '$a' => '$b'"))
                return idxs
            else
                ia = _find_date_index(d.dates, a, d.frequency)
                ib = _find_date_index(d.dates, b, d.frequency)
                (ia === nothing || ib === nothing) && throw(ArgumentError(
                    "Rebase window endpoint '$a' => '$b' not found in dates"))
                ia <= ib || throw(ArgumentError("Rebase window start '$a' must be <= end '$b'"))
                return collect(ia:ib)
            end
        else
            throw(ArgumentError("Unsupported rebase window pair: $(typeof(a)) => $(typeof(b))"))
        end
    elseif base isa Integer && !(base isa Bool)
        bi = Int(base)
        if use_time_id
            idx = findfirst(==(bi), d.time_index)
            idx !== nothing && return Int[idx]
            throw(ArgumentError("Rebase period $bi not found in time_index"))
        elseif 1 <= bi <= d.T_obs
            return Int[bi]
        else
            throw(ArgumentError("Rebase index $bi out of bounds 1:$(d.T_obs)"))
        end
    elseif base isa AbstractString || base isa Dates.Date || base isa Dates.DateTime
        isempty(d.dates) && throw(ArgumentError("Calendar rebase base '$base' requires dates metadata"))
        idx = _find_date_index(d.dates, base, d.frequency)
        idx === nothing && throw(ArgumentError("Rebase date '$base' not found in dates"))
        return Int[idx]
    else
        throw(ArgumentError("Unsupported rebase base specification of type $(typeof(base))"))
    end
end

# =============================================================================
# Public Reversible Preprocessing: scale_data, demean_data, detrend_data,
# rebase_index, transform_tcode, compose_transforms
# =============================================================================

"""
    scale_data(d::AbstractMacroData; method=:zscore, vars=nothing, exclude=nothing,
               skip_binary=true, by_group=false, by_time=false, weights=nothing)
        -> (d_scaled, DataTransform{T})

Scale variables in a [`TimeSeriesData`](@ref), [`PanelData`](@ref), or
[`CrossSectionData`](@ref) container and return both the transformed container and a
serializable [`DataTransform`](@ref) pipeline for exact out-of-sample application and
level/IRF inversion.

# Arguments
- `d::AbstractMacroData`: Input time-series, panel, or cross-section container.

# Keyword Arguments
- `method::Symbol=:zscore`: Scaling method (`:zscore`, `:demean`, `:minmax`, `:iqr`, or `:mad`).
- `vars=nothing`: Variable names or column indices to transform (default: all variables).
- `exclude=nothing`: Variable names or column indices to exclude.
- `skip_binary::Bool=true`: Leave `{0, 1}` binary indicator columns unchanged.
- `by_group::Bool=false`: Compute separate parameters per entity on [`PanelData`](@ref).
- `by_time::Bool=false`: Compute separate cross-sectional parameters per period on [`PanelData`](@ref).
- `weights=nothing`: Optional non-negative weights (defaults to `d.weights` on weighted [`CrossSectionData`](@ref)).

# Returns
- `Tuple{typeof(d), DataTransform{T}}`: Scaled data container and reversible transform object.

# Throws
- `ArgumentError`: On unknown `method`, conflicting `by_group`/`by_time`, or length mismatches.
- `DataValidationError`: On negative, non-finite, or zero-sum weights.

# Examples
```julia
d = TimeSeriesData(randn(50, 2) .* 10.0 .+ 5.0; varnames=["y", "x"])
d_sc, tr = scale_data(d; method=:zscore)
d_rec = invert_transform(d_sc, tr)
```

# See Also
[`demean_data`](@ref), [`detrend_data`](@ref), [`rebase_index`](@ref), [`apply_transform`](@ref), [`invert_transform`](@ref)
"""
function scale_data(d::AbstractMacroData;
                    method::Symbol=:zscore,
                    vars=nothing,
                    exclude=nothing,
                    skip_binary::Bool=true,
                    by_group::Bool=false,
                    by_time::Bool=false,
                    weights=nothing)
    method in (:zscore, :demean, :minmax, :iqr, :mad) || throw(ArgumentError(
        "Unknown scaling method :$method. Choose :zscore, :demean, :minmax, :iqr, or :mad."))
    if by_group && by_time
        throw(ArgumentError("by_group and by_time cannot both be true"))
    end
    if (by_group || by_time) && !(d isa PanelData)
        throw(ArgumentError("by_group and by_time are only supported for PanelData"))
    end

    T = _data_eltype(d)
    n = nvars(d)
    n_r = nobs(d)
    active = _resolve_transform_mask(d, vars, exclude)
    if skip_binary
        for j in 1:n
            active[j] && _is_binary_col(@view(d.data[:, j])) && (active[j] = false)
        end
    end

    w_full = if weights !== nothing
        _validate_scale_weights(weights, n_r)
    elseif d isa CrossSectionData && d.weights !== nothing
        Float64.(d.weights)
    else
        nothing
    end

    new_data = copy(d.data)
    if by_group
        pd = d::PanelData{T}
        G = pd.n_groups
        centers = zeros(T, G, n)
        scales = ones(T, G, n)
        for g in 1:G
            idx = findall(==(g), pd.group_id)
            w_sub = w_full === nothing ? nothing : w_full[idx]
            for j in 1:n
                active[j] || continue
                c, s, ok = _col_center_scale(@view(pd.data[idx, j]), w_sub, method)
                if ok
                    centers[g, j] = c
                    scales[g, j] = s
                    inv_s = inv(s)
                    @inbounds for r in idx
                        v = pd.data[r, j]
                        new_data[r, j] = isfinite(v) ? (v - c) * inv_s : v
                    end
                end
            end
        end
        tr = _make_single_transform(d.varnames, :panel, :scale, method, active,
                                    centers, scales; group_keys=copy(pd.group_names))
        return _replace_container_data(pd, new_data), tr
    elseif by_time
        pd = d::PanelData{T}
        tkeys = sort!(unique(pd.time_id))
        Tu = length(tkeys)
        centers = zeros(T, Tu, n)
        scales = ones(T, Tu, n)
        for (ti_pos, tv) in enumerate(tkeys)
            idx = findall(==(tv), pd.time_id)
            w_sub = w_full === nothing ? nothing : w_full[idx]
            for j in 1:n
                active[j] || continue
                c, s, ok = _col_center_scale(@view(pd.data[idx, j]), w_sub, method)
                if ok
                    centers[ti_pos, j] = c
                    scales[ti_pos, j] = s
                    inv_s = inv(s)
                    @inbounds for r in idx
                        v = pd.data[r, j]
                        new_data[r, j] = isfinite(v) ? (v - c) * inv_s : v
                    end
                end
            end
        end
        tr = _make_single_transform(d.varnames, :panel, :scale, method, active,
                                    centers, scales; time_keys=tkeys)
        return _replace_container_data(pd, new_data), tr
    else
        centers = zeros(T, 1, n)
        scales = ones(T, 1, n)
        for j in 1:n
            active[j] || continue
            c, s, ok = _col_center_scale(@view(d.data[:, j]), w_full, method)
            if ok
                centers[1, j] = c
                scales[1, j] = s
                inv_s = inv(s)
                @inbounds for r in 1:n_r
                    v = d.data[r, j]
                    new_data[r, j] = isfinite(v) ? (v - c) * inv_s : v
                end
            end
        end
        tr = _make_single_transform(d.varnames, _container_kind(d), :scale, method,
                                    active, centers, scales)
        return _replace_container_data(d, new_data), tr
    end
end

"""
    demean_data(d::AbstractMacroData; vars=nothing, exclude=nothing,
                skip_binary=true, by_group=false, by_time=false, weights=nothing)
        -> (d_demeaned, DataTransform{T})

Subtract column means (globally, by group, or by time) from a data container and return
the demeaned container paired with its reversible [`DataTransform`](@ref).

# Arguments
- `d::AbstractMacroData`: Input time-series, panel, or cross-section container.

# Keyword Arguments
- `vars=nothing`: Variable names or column indices to demean (default: all).
- `exclude=nothing`: Variable names or column indices to exclude.
- `skip_binary::Bool=true`: Leave `{0, 1}` binary indicator columns unchanged.
- `by_group::Bool=false`: Demean within each entity on [`PanelData`](@ref).
- `by_time::Bool=false`: Demean within each period on [`PanelData`](@ref).
- `weights=nothing`: Optional non-negative weights (defaults to `d.weights` on weighted [`CrossSectionData`](@ref)).

# Returns
- `Tuple{typeof(d), DataTransform{T}}`: Demeaned container and transform object.

# Examples
```julia
d = TimeSeriesData(randn(40, 2) .+ 3.0; varnames=["y", "x"])
d_dm, tr = demean_data(d)
```

# See Also
[`scale_data`](@ref), [`invert_transform`](@ref)
"""
function demean_data(d::AbstractMacroData;
                     vars=nothing,
                     exclude=nothing,
                     skip_binary::Bool=true,
                     by_group::Bool=false,
                     by_time::Bool=false,
                     weights=nothing)
    return scale_data(d; method=:demean, vars=vars, exclude=exclude,
                      skip_binary=skip_binary, by_group=by_group,
                      by_time=by_time, weights=weights)
end

"""
    detrend_data(d::Union{TimeSeriesData,PanelData}; degree=1, breaks=nothing, vars=nothing)
        -> (d_detrended, DataTransform{T})

Remove an OLS polynomial trend (with optional structural breaks) from a
[`TimeSeriesData`](@ref) or [`PanelData`](@ref) container and store basis coefficients
and time-axis metadata in [`DataTransform`](@ref) for exact in-sample and out-of-sample
forecast trend reconstruction.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: Input time-series or panel container.

# Keyword Arguments
- `degree::Int=1`: Polynomial trend degree (`0` = constant, `1` = linear, `2` = quadratic, ...).
- `breaks=nothing`: Optional structural break position(s) or calendar date label(s).
- `vars=nothing`: Variable names or column indices to detrend (default: all).

# Returns
- `Tuple{typeof(d), DataTransform{T}}`: Detrended container and reversible transform object.

# Throws
- `ArgumentError`: If `degree < 0` or a break date/position is invalid.

# Examples
```julia
d = TimeSeriesData(collect(1.0:50.0) .+ 2.0; varname="y")
d_dt, tr = detrend_data(d; degree=1)
d_rec = invert_transform(d_dt, tr)
```

# See Also
[`scale_data`](@ref), [`apply_filter`](@ref), [`invert_transform`](@ref)
"""
function detrend_data(d::TimeSeriesData{T};
                      degree::Int=1,
                      breaks=nothing,
                      vars=nothing) where {T}
    degree >= 0 || throw(ArgumentError("degree must be >= 0, got $degree"))
    n = d.n_vars
    active = _resolve_transform_mask(d, vars, nothing)
    dts = isempty(d.dates) ? nothing : d.dates
    brk = _resolve_break_positions(breaks, d.time_index, dts, d.frequency)
    n_basis = (degree + 1) * (1 + length(brk))

    new_data = copy(d.data)
    coef_mat = zeros(T, n_basis, n)
    t_vals = d.time_index
    t_min = Float64(minimum(t_vals))
    t_max = Float64(maximum(t_vals))
    t_scale = max(t_max - t_min, 1.0)
    t_last = t_max
    step_est = _median_pos_step(t_vals)
    p0 = (!isempty(d.dates) && d.frequency in (Yearly, SemiAnnual, Quarterly, Monthly, Weekly, Daily)) ?
         _parse_date_period_num(d.dates[1], d.frequency) : nothing
    meta_vec = if p0 !== nothing
        T[T(t_min), T(t_scale), T(t_last), T(step_est), T(d.T_obs), T(p0), T(Int(d.frequency))]
    else
        T[T(t_min), T(t_scale), T(t_last), T(step_est), T(d.T_obs)]
    end

    for j in 1:n
        active[j] || continue
        _, cyc, cf, _ = _fit_poly_trend(@view(d.data[:, j]), degree; breaks=brk, t_vals=t_vals)
        new_data[:, j] = cyc
        coef_mat[:, j] = cf
    end

    tcoefs = Dict{String,Matrix{T}}("__ts__" => coef_mat)
    tmeta = Dict{String,Vector{T}}("__ts__" => meta_vec)
    tr = _make_single_transform(d.varnames, :timeseries, :detrend, :polynomial, active,
                                zeros(T, 1, n), ones(T, 1, n);
                                trend_degree=degree, trend_breaks=brk,
                                trend_coefs=tcoefs, trend_meta=tmeta)
    return _replace_container_data(d, new_data), tr
end

function detrend_data(d::PanelData{T};
                      degree::Int=1,
                      breaks=nothing,
                      vars=nothing) where {T}
    degree >= 0 || throw(ArgumentError("degree must be >= 0, got $degree"))
    n = d.n_vars
    active = _resolve_transform_mask(d, vars, nothing)
    brk_all = _resolve_break_positions(breaks, sort!(unique(d.time_id)), d.time_labels, d.frequency;
                                       date_t_ids=d.time_id)
    n_basis = (degree + 1) * (1 + length(brk_all))

    new_data = copy(d.data)
    tcoefs = Dict{String,Matrix{T}}()
    tmeta = Dict{String,Vector{T}}()

    for g in 1:d.n_groups
        mask = findall(==(g), d.group_id)
        t_vals = d.time_id[mask]
        gn = d.group_names[g]
        t_min = Float64(minimum(t_vals))
        t_max = Float64(maximum(t_vals))
        t_scale = max(t_max - t_min, 1.0)
        t_last = t_max
        step_est = _median_pos_step(t_vals)
        meta_vec = T[T(t_min), T(t_scale), T(t_last), T(step_est), T(length(mask))]
        coef_mat = zeros(T, n_basis, n)
        for j in 1:n
            active[j] || continue
            col = d.data[mask, j]
            _, cyc, cf, _ = _fit_poly_trend(col, degree; breaks=brk_all, t_vals=t_vals)
            new_data[mask, j] = cyc
            coef_mat[:, j] = cf
        end
        tcoefs[gn] = coef_mat
        tmeta[gn] = meta_vec
    end

    tr = _make_single_transform(d.varnames, :panel, :detrend, :polynomial, active,
                                zeros(T, d.n_groups, n), ones(T, d.n_groups, n);
                                group_keys=copy(d.group_names),
                                trend_degree=degree, trend_breaks=brk_all,
                                trend_coefs=tcoefs, trend_meta=tmeta)
    return _replace_container_data(d, new_data), tr
end

"""
    rebase_index(d::Union{TimeSeriesData,PanelData}, base; base_value=100.0, vars=nothing)
        -> (d_rebased, DataTransform{T})

Rebase index series so that the specified base observation or inclusive period-average
window equals `base_value` (per entity on [`PanelData`](@ref)), returning the rebased
container and its reversible [`DataTransform`](@ref).

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: Input time-series or panel container.
- `base`: Row index, integer period, calendar label (`String`/`Date`/`DateTime`), or
  inclusive `Pair` window (e.g., `"2019Q1" => "2019Q4"`).

# Keyword Arguments
- `base_value::Real=100.0`: Target index level at the base period(s) (must be `> 0`).
- `vars=nothing`: Variable names or column indices to rebase (default: all).

# Returns
- `Tuple{typeof(d), DataTransform{T}}`: Rebased container and reversible transform object.

# Throws
- `ArgumentError`: If `base_value <= 0` or `base` cannot be matched.
- `DataValidationError`: If a selected variable's base average is zero or missing.

# Examples
```julia
d = TimeSeriesData([80.0 50.0; 100.0 60.0; 120.0 75.0]; varnames=["P", "Q"])
d_idx, tr = rebase_index(d, 2; base_value=100.0)
```

# See Also
[`scale_data`](@ref), [`invert_transform`](@ref)
"""
function rebase_index(d::TimeSeriesData{T}, base;
                      base_value::Real=100.0,
                      vars=nothing) where {T}
    base_value > 0 || throw(ArgumentError("base_value must be > 0, got $base_value"))
    bv = T(base_value)
    n = d.n_vars
    active = _resolve_transform_mask(d, vars, nothing)
    brows = _resolve_base_rows(d, base)

    centers = zeros(T, 1, n)
    scales = ones(T, 1, n)
    new_data = copy(d.data)
    for j in 1:n
        active[j] || continue
        vals = @view(d.data[brows, j])
        fin = filter(isfinite, vals)
        isempty(fin) && throw(DataValidationError(
            "rebase_index: no finite observations in base period for '$(d.varnames[j])'"))
        bmean = T(mean(fin))
        (isfinite(bmean) && !iszero(bmean)) || throw(DataValidationError(
            "rebase_index: zero or non-finite base mean for '$(d.varnames[j])'"))
        sc = bmean / bv
        scales[1, j] = sc
        inv_sc = inv(sc)
        @inbounds for r in 1:d.T_obs
            v = d.data[r, j]
            new_data[r, j] = isfinite(v) ? v * inv_sc : v
        end
    end
    tr = _make_single_transform(d.varnames, :timeseries, :rebase, :rebase,
                                active, centers, scales)
    return _replace_container_data(d, new_data), tr
end

function rebase_index(d::PanelData{T}, base;
                      base_value::Real=100.0,
                      vars=nothing) where {T}
    base_value > 0 || throw(ArgumentError("base_value must be > 0, got $base_value"))
    bv = T(base_value)
    n = d.n_vars
    G = d.n_groups
    active = _resolve_transform_mask(d, vars, nothing)
    centers = zeros(T, G, n)
    scales = ones(T, G, n)
    new_data = copy(d.data)

    for g in 1:G
        mask = findall(==(g), d.group_id)
        gd = group_data(d, g)
        gn = d.group_names[g]
        brows = try
            _resolve_base_rows(gd, base; strict_time_id=true)
        catch e
            throw(DataValidationError(
                "rebase_index: group '$gn' lacks base period $base ($(sprint(showerror, e)))"))
        end
        for j in 1:n
            active[j] || continue
            fin = filter(isfinite, @view(gd.data[brows, j]))
            isempty(fin) && throw(DataValidationError(
                "rebase_index: no finite observations in base period for group '$gn', variable '$(d.varnames[j])'"))
            bmean = T(mean(fin))
            (isfinite(bmean) && !iszero(bmean)) || throw(DataValidationError(
                "rebase_index: zero or non-finite base mean for group '$gn', variable '$(d.varnames[j])'"))
            sc = bmean / bv
            scales[g, j] = sc
            inv_sc = inv(sc)
            @inbounds for r in mask
                v = d.data[r, j]
                new_data[r, j] = isfinite(v) ? v * inv_sc : v
            end
        end
    end

    tr = _make_single_transform(d.varnames, :panel, :rebase, :rebase,
                                active, centers, scales; group_keys=copy(d.group_names))
    return _replace_container_data(d, new_data), tr
end

"""
    transform_tcode(d::Union{TimeSeriesData,PanelData}; tcodes=nothing, strict=false)
        -> (d_tr, DataTransform{T})

Apply stationarity transformation codes (`1:7`) and capture pre-sample and end-of-sample
level anchors in a reversible [`DataTransform`](@ref) pipeline so both in-sample data and
out-of-sample forecasts can be inverted back to original levels.

# Arguments
- `d::Union{TimeSeriesData,PanelData}`: Input time-series or panel container.

# Keyword Arguments
- `tcodes=nothing`: Integer code, vector of per-variable codes in `1:7`, or `nothing`
  (defaults to `d.tcode`).
- `strict::Bool=false`: Throw [`DataValidationError`](@ref) on domain violations instead
  of falling back to code 2.

# Returns
- `Tuple{typeof(d), DataTransform{T}}`: Transformed container (with `tcode` reset to all
  `1`s) and reversible transform object storing anchors.

# Examples
```julia
d = TimeSeriesData(exp.(cumsum(fill(0.02, 40), dims=1)); varnames=["y"])
d_tr, tr = transform_tcode(d; tcodes=[5])
d_rec = invert_transform(d_tr, tr)
```

# See Also
[`apply_tcode`](@ref), [`inverse_tcode`](@ref), [`compose_transforms`](@ref), [`invert_transform`](@ref)
"""
function transform_tcode(d::TimeSeriesData{T};
                         tcodes=nothing,
                         strict::Bool=false) where {T}
    n = d.n_vars
    tcs = tcodes === nothing ? copy(d.tcode) :
          (tcodes isa Integer ? fill(Int(tcodes), n) : Int[Int(c) for c in tcodes])
    d_tr, fallback_labels, eff_tc = _apply_tcode_ts_with_codes(d, tcs; strict=strict)
    if !isempty(fallback_labels)
        @warn "transform_tcode: non-positive values in $(join(fallback_labels, ", ")) — " *
              "falling back to tcode 2 (first difference)."
    end
    max_lost = maximum(_tcode_rows_lost(tc) for tc in eff_tc)
    xprev_dict = Dict{String,Matrix{T}}(
        "__ts__" => (max_lost > 0 ? d.data[1:max_lost, :] : zeros(T, 0, n)),
        "__tail__" => d.data[max(1, d.T_obs - 1):d.T_obs, :],
        "__end_ti__" => reshape(T[T(d.time_index[end])], 1, 1),
    )
    active = Bool[tc != 1 for tc in eff_tc]
    tr = _make_single_transform(d.varnames, :timeseries, :tcode, :tcode, active,
                                zeros(T, 1, n), ones(T, 1, n);
                                tcodes=eff_tc, x_prevs=xprev_dict)
    return d_tr, tr
end

function transform_tcode(d::PanelData{T};
                         tcodes=nothing,
                         strict::Bool=false) where {T}
    n = d.n_vars
    tcs = tcodes === nothing ? copy(d.tcode) :
          (tcodes isa Integer ? fill(Int(tcodes), n) : Int[Int(c) for c in tcodes])
    pd_tr, eff_tc = _apply_tcode_panel_with_codes(d, tcs; strict=strict)
    max_lost = maximum(_tcode_rows_lost(tc) for tc in eff_tc)
    xprev_dict = Dict{String,Matrix{T}}()
    for g in 1:d.n_groups
        gd = group_data(d, g)
        gn = d.group_names[g]
        xprev_dict[gn] = max_lost > 0 ? gd.data[1:max_lost, :] : zeros(T, 0, n)
        xprev_dict["__tail__:" * gn] = gd.data[max(1, gd.T_obs - 1):gd.T_obs, :]
        xprev_dict["__end_ti__:" * gn] = reshape(T[T(gd.time_index[end])], 1, 1)
    end
    active = Bool[tc != 1 for tc in eff_tc]
    tr = _make_single_transform(d.varnames, :panel, :tcode, :tcode, active,
                                zeros(T, d.n_groups, n), ones(T, d.n_groups, n);
                                group_keys=copy(d.group_names),
                                tcodes=eff_tc, x_prevs=xprev_dict)
    return pd_tr, tr
end

"""
    compose_transforms(trs::DataTransform...) -> DataTransform

Compose one or more [`DataTransform`](@ref) pipelines in forward application order so
[`apply_transform`](@ref) runs `trs[1]`, `trs[2]`, ..., `trs[end]` and
[`invert_transform`](@ref) unwinds them in exact reverse order.

# Arguments
- `trs::DataTransform...`: One or more compatible transforms sharing `varnames` and
  `container_kind`.

# Returns
- `DataTransform{T}`: Combined transform pipeline promoted to the common float type `T`.

# Throws
- `ArgumentError`: If no transforms are supplied or `varnames`/`container_kind` differ.

# Examples
```julia
d = TimeSeriesData(exp.(cumsum(fill(0.02, 40), dims=1)); varnames=["y"])
d1, t1 = transform_tcode(d; tcodes=[5])
d2, t2 = scale_data(d1; method=:zscore)
tr = compose_transforms(t1, t2)
d_rec = invert_transform(d2, tr)
```

# See Also
[`apply_transform`](@ref), [`invert_transform`](@ref)
"""
function compose_transforms(trs::DataTransform...)
    isempty(trs) && throw(ArgumentError("compose_transforms requires at least one DataTransform"))
    ref_vn = trs[1].varnames
    ref_ck = trs[1].container_kind
    T = promote_type(_dt_eltype.(trs)...)
    for (k, tr) in enumerate(trs)
        tr.varnames == ref_vn || throw(ArgumentError(
            "Transform $k varnames $(tr.varnames) do not match $ref_vn"))
        tr.container_kind == ref_ck || throw(ArgumentError(
            "Transform $k container_kind :$(tr.container_kind) does not match :$ref_ck"))
    end

    skinds = Symbol[]
    smethods = Symbol[]
    amasks = Vector{Bool}[]
    centers = Matrix{T}[]
    scales = Matrix{T}[]
    gkeys = Vector{String}[]
    tkeys = Vector{Int}[]
    tcodes = Vector{Int}[]
    xprevs = Dict{String,Matrix{T}}[]
    tdegs = Int[]
    tbrks = Vector{Int}[]
    tcoefs = Dict{String,Matrix{T}}[]
    tmeta = Dict{String,Vector{T}}[]

    for tr in trs
        append!(skinds, tr.stage_kinds)
        append!(smethods, tr.stage_methods)
        for m in tr.active_masks; push!(amasks, copy(m)); end
        for c in tr.centers; push!(centers, Matrix{T}(c)); end
        for s in tr.scales; push!(scales, Matrix{T}(s)); end
        for gk in tr.group_keys; push!(gkeys, copy(gk)); end
        for tk in tr.time_keys; push!(tkeys, copy(tk)); end
        for tc in tr.tcodes; push!(tcodes, copy(tc)); end
        for xp in tr.x_prevs
            push!(xprevs, Dict{String,Matrix{T}}(k => Matrix{T}(v) for (k, v) in xp))
        end
        append!(tdegs, tr.trend_degrees)
        for tb in tr.trend_breaks; push!(tbrks, copy(tb)); end
        for tcf in tr.trend_coefs
            push!(tcoefs, Dict{String,Matrix{T}}(k => Matrix{T}(v) for (k, v) in tcf))
        end
        for tm in tr.trend_meta
            push!(tmeta, Dict{String,Vector{T}}(k => Vector{T}(v) for (k, v) in tm))
        end
    end

    return DataTransform{T}(copy(ref_vn), ref_ck, skinds, smethods, amasks,
                            centers, scales, gkeys, tkeys, tcodes, xprevs,
                            tdegs, tbrks, tcoefs, tmeta)
end

# =============================================================================
# Forward & Inverse Stage Application Engines
# =============================================================================

function _group_row_lookup(keys::Vector{String})::Dict{String,Int}
    return Dict{String,Int}(k => i for (i, k) in enumerate(keys))
end

function _time_row_lookup(keys::Vector{Int})::Dict{Int,Int}
    return Dict{Int,Int}(k => i for (i, k) in enumerate(keys))
end

function _apply_scale_matrix!(mat::Matrix{Td}, tr::DataTransform{Tt}, s::Int,
                              kind::Symbol, inverse::Bool) where {Td<:AbstractFloat,Tt<:AbstractFloat}
    n = length(tr.varnames)
    size(mat, 2) == n || throw(ArgumentError(
        "Matrix column count ($(size(mat, 2))) must match transform n_vars ($n)"))
    cmat = tr.centers[s]
    smat = tr.scales[s]
    (isempty(tr.group_keys[s]) && isempty(tr.time_keys[s]) && size(cmat, 1) == 1) ||
        throw(ArgumentError("Cannot apply/invert by_group or by_time transform on an unindexed matrix"))
    active = tr.active_masks[s]
    use_center = (kind == :levels)
    @inbounds for j in 1:n
        active[j] || continue
        cj = use_center ? Td(cmat[1, j]) : zero(Td)
        sj = Td(smat[1, j])
        if inverse
            for r in 1:size(mat, 1)
                v = mat[r, j]
                isfinite(v) && (mat[r, j] = cj + sj * v)
            end
        else
            inv_s = inv(sj)
            for r in 1:size(mat, 1)
                v = mat[r, j]
                isfinite(v) && (mat[r, j] = (v - cj) * inv_s)
            end
        end
    end
    return mat
end

function _apply_scale_container!(new_data::Matrix{Td}, d::AbstractMacroData,
                                 tr::DataTransform{Tt}, s::Int,
                                 kind::Symbol, inverse::Bool) where {Td<:AbstractFloat,Tt<:AbstractFloat}
    cmat = tr.centers[s]
    smat = tr.scales[s]
    gkeys = tr.group_keys[s]
    tkeys = tr.time_keys[s]
    active = tr.active_masks[s]
    n = length(tr.varnames)
    use_center = (kind == :levels)

    if !isempty(gkeys)
        d isa PanelData || throw(ArgumentError("by_group transform requires PanelData"))
        glook = _group_row_lookup(gkeys)
        @inbounds for r in 1:nobs(d)
            gname = d.group_names[d.group_id[r]]
            gi = get(glook, gname, 0)
            gi == 0 && throw(ArgumentError("Group '$gname' not found in DataTransform parameters"))
            for j in 1:n
                active[j] || continue
                v = new_data[r, j]
                isfinite(v) || continue
                cj = use_center ? Td(cmat[gi, j]) : zero(Td)
                sj = Td(smat[gi, j])
                new_data[r, j] = inverse ? (cj + sj * v) : ((v - cj) / sj)
            end
        end
    elseif !isempty(tkeys)
        d isa PanelData || throw(ArgumentError("by_time transform requires PanelData"))
        tlook = _time_row_lookup(tkeys)
        @inbounds for r in 1:nobs(d)
            tv = d.time_id[r]
            ti = get(tlook, tv, 0)
            ti == 0 && throw(ArgumentError("Time period $tv not found in DataTransform parameters"))
            for j in 1:n
                active[j] || continue
                v = new_data[r, j]
                isfinite(v) || continue
                cj = use_center ? Td(cmat[ti, j]) : zero(Td)
                sj = Td(smat[ti, j])
                new_data[r, j] = inverse ? (cj + sj * v) : ((v - cj) / sj)
            end
        end
    else
        _apply_scale_matrix!(new_data, tr, s, kind, inverse)
    end
    return new_data
end

function _eval_trend_matrix(tr::DataTransform, s::Int, key::String,
                            t_vals::AbstractVector{<:Real})::Matrix{Float64}
    meta = tr.trend_meta[s][key]
    coefs = tr.trend_coefs[s][key]
    t0 = Float64(meta[1])
    t_scale = Float64(meta[2])
    X = _trend_basis(t_vals, tr.trend_degrees[s], tr.trend_breaks[s], t0, t_scale)
    return X * Float64.(coefs)
end

function _apply_detrend_container!(new_data::Matrix{Td}, d::AbstractMacroData,
                                   tr::DataTransform, s::Int,
                                   inverse::Bool) where {Td<:AbstractFloat}
    active = tr.active_masks[s]
    n = length(tr.varnames)
    sgn = inverse ? one(Td) : -one(Td)
    if d isa TimeSeriesData
        haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
            "DataTransform detrend stage lacks time-series parameters"))
        meta = tr.trend_meta[s]["__ts__"]
        t_eval = d.time_index
        # Align OOS dated TimeSeriesData whose default time_index=1:T was not shifted.
        if !isempty(d.dates) && length(meta) >= 7 && isfinite(meta[6]) &&
           Int(round(meta[7])) == Int(d.frequency) && _is_default_time_index(d.time_index)
            p_oos = Vector{Int}(undef, d.T_obs)
            all_ok = true
            @inbounds for r in 1:d.T_obs
                pr = _parse_date_period_num(d.dates[r], d.frequency)
                if pr === nothing
                    all_ok = false
                    break
                end
                p_oos[r] = pr
            end
            p0_tr = Float64(meta[6])
            if all_ok && (Float64(p_oos[1]) != p0_tr || _has_nonunit_gaps(p_oos))
                t_eval = Float64(meta[1]) .+ (Float64.(p_oos) .- p0_tr) .* Float64(meta[4])
            end
        end
        trend_mat = _eval_trend_matrix(tr, s, "__ts__", t_eval)
        @inbounds for j in 1:n
            active[j] || continue
            for r in 1:d.T_obs
                v = new_data[r, j]
                isfinite(v) && (new_data[r, j] = v + sgn * Td(trend_mat[r, j]))
            end
        end
    elseif d isa PanelData
        for g in 1:d.n_groups
            gn = d.group_names[g]
            haskey(tr.trend_coefs[s], gn) || throw(ArgumentError(
                "Group '$gn' not found in DataTransform detrend parameters"))
            mask = findall(==(g), d.group_id)
            trend_mat = _eval_trend_matrix(tr, s, gn, d.time_id[mask])
            @inbounds for j in 1:n
                active[j] || continue
                for (k, r) in enumerate(mask)
                    v = new_data[r, j]
                    isfinite(v) && (new_data[r, j] = v + sgn * Td(trend_mat[k, j]))
                end
            end
        end
    else
        throw(ArgumentError("Cannot apply/invert detrend stage on $(typeof(d))"))
    end
    return new_data
end

function _apply_tcode_stage_fwd(d::AbstractMacroData, tr::DataTransform, s::Int)
    eff_tc = tr.tcodes[s]
    xp_dict = tr.x_prevs[s]
    max_lost = maximum(_tcode_rows_lost(tc) for tc in eff_tc)
    if d isa TimeSeriesData
        T = _data_eltype(d)
        end_ti = haskey(xp_dict, "__end_ti__") ? Int(round(xp_dict["__end_ti__"][1, 1])) : typemax(Int)
        if max_lost > 0 && haskey(xp_dict, "__tail__") && d.time_index[1] > end_ti
            # Out-of-sample continuation: prepend last max_lost level rows so output keeps all T_obs rows.
            tail = Matrix{T}(xp_dict["__tail__"])
            k = min(max_lost, size(tail, 1))
            aug_data = vcat(tail[(end - k + 1):end, :], d.data)
            aug_ti = vcat(collect((end_ti - k + 1):end_ti), d.time_index)
            aug_ts = TimeSeriesData(aug_data; varnames=copy(d.varnames), frequency=d.frequency,
                                    tcode=ones(Int, d.n_vars), time_index=aug_ti,
                                    desc=d.desc, vardesc=copy(d.vardesc),
                                    source_refs=copy(d.source_refs), dates=nothing)
            out_ts, _ = _apply_tcode_ts(aug_ts, eff_tc; strict=true)
            # Restore exact input dates/time_index length
            return TimeSeriesData(out_ts.data[(end - d.T_obs + 1):end, :];
                                  varnames=copy(d.varnames), frequency=d.frequency,
                                  tcode=ones(Int, d.n_vars), time_index=copy(d.time_index),
                                  desc=d.desc, vardesc=copy(out_ts.vardesc),
                                  source_refs=copy(d.source_refs),
                                  dates=isempty(d.dates) ? nothing : copy(d.dates))
        else
            out_ts, _ = _apply_tcode_ts(d, eff_tc; strict=true)
            return out_ts
        end
    elseif d isa PanelData
        T = _data_eltype(d)
        n = d.n_vars
        group_datas = Vector{TimeSeriesData{T}}(undef, d.n_groups)
        orig_rows = Vector{Vector{Int}}(undef, d.n_groups)
        for g in 1:d.n_groups
            rows_g = findall(==(g), d.group_id)
            if length(rows_g) > 1 && !issorted(rows_g; by = i -> d.time_id[i])
                sort!(rows_g; by = i -> d.time_id[i])
            end
            orig_rows[g] = rows_g
            gd = group_data(d, g)
            gn = d.group_names[g]
            ekey = "__end_ti__:" * gn
            tkey = "__tail__:" * gn
            end_ti = haskey(xp_dict, ekey) ? Int(round(xp_dict[ekey][1, 1])) : typemax(Int)
            if max_lost > 0 && haskey(xp_dict, tkey) && gd.time_index[1] > end_ti
                tail = Matrix{T}(xp_dict[tkey])
                k = min(max_lost, size(tail, 1))
                aug_data = vcat(tail[(end - k + 1):end, :], gd.data)
                aug_ti = vcat(collect((end_ti - k + 1):end_ti), gd.time_index)
                aug_ts = TimeSeriesData(aug_data; varnames=copy(gd.varnames), frequency=gd.frequency,
                                        tcode=ones(Int, n), time_index=aug_ti,
                                        desc=gd.desc, vardesc=copy(gd.vardesc),
                                        source_refs=copy(gd.source_refs), dates=nothing)
                out_ts, _ = _apply_tcode_ts(aug_ts, eff_tc; strict=true)
                group_datas[g] = TimeSeriesData(out_ts.data[(end - gd.T_obs + 1):end, :];
                                                varnames=copy(gd.varnames), frequency=gd.frequency,
                                                tcode=ones(Int, n), time_index=copy(gd.time_index),
                                                desc=gd.desc, vardesc=copy(out_ts.vardesc),
                                                source_refs=copy(gd.source_refs),
                                                dates=isempty(gd.dates) ? nothing : copy(gd.dates))
            else
                gd_t, _ = _apply_tcode_ts(gd, eff_tc; strict=true)
                group_datas[g] = gd_t
            end
        end
        total_rows = sum(nobs(gd) for gd in group_datas)
        surv = Vector{Tuple{Int,Int,Int}}(undef, total_rows)
        pos = 0
        for g in 1:d.n_groups
            gd = group_datas[g]
            nr = nobs(gd)
            rows_g = orig_rows[g]
            lost = length(rows_g) - nr
            @inbounds for j in 1:nr
                pos += 1
                surv[pos] = (rows_g[lost + j], g, j)
            end
        end
        if !issorted(surv; by=first)
            sort!(surv; by=first)
        end
        new_data = Matrix{T}(undef, total_rows, n)
        new_group_id = Vector{Int}(undef, total_rows)
        new_time_id = Vector{Int}(undef, total_rows)
        new_time_labels = d.time_labels === nothing ? nothing : similar(d.time_labels, total_rows)
        new_cohort_id = d.cohort_id === nothing ? nothing : Vector{Int}(undef, total_rows)
        @inbounds for r in 1:total_rows
            orig_i, g, j = surv[r]
            gd = group_datas[g]
            new_data[r, :] = @view gd.data[j, :]
            new_group_id[r] = g
            new_time_id[r] = gd.time_index[j]
            if new_time_labels !== nothing
                new_time_labels[r] = gd.dates[j]
            end
            if new_cohort_id !== nothing
                new_cohort_id[r] = d.cohort_id[orig_i]
            end
        end
        balanced = _panel_is_balanced(new_group_id, new_time_id, d.n_groups)
        return PanelData{T}(new_data, copy(d.varnames), d.frequency, ones(Int, n),
                            new_group_id, new_time_id, new_cohort_id, copy(d.group_names),
                            d.n_groups, n, total_rows, balanced,
                            d.desc, copy(d.vardesc), copy(d.source_refs), new_time_labels)
    else
        throw(ArgumentError("Cannot apply tcode stage to $(typeof(d))"))
    end
end

function _apply_tcode_stage_inv(d::AbstractMacroData, tr::DataTransform, s::Int, kind::Symbol)
    eff_tc = tr.tcodes[s]
    xp_dict = tr.x_prevs[s]
    if kind == :irf
        # IRF Jacobian cumulative integration for differenced codes
        n = length(tr.varnames)
        new_data = copy(d.data)
        if d isa TimeSeriesData
            for j in 1:n
                tc = eff_tc[j]
                if tc in (2, 5)
                    new_data[:, j] = cumsum(@view(new_data[:, j]))
                elseif tc in (3, 6, 7)
                    new_data[:, j] = cumsum(cumsum(@view(new_data[:, j])))
                end
            end
        elseif d isa PanelData
            for g in 1:d.n_groups
                mask = findall(==(g), d.group_id)
                if length(mask) > 1 && !issorted(mask; by = i -> d.time_id[i])
                    sort!(mask; by = i -> d.time_id[i])
                end
                for j in 1:n
                    tc = eff_tc[j]
                    if tc in (2, 5)
                        new_data[mask, j] = cumsum(@view(new_data[mask, j]))
                    elseif tc in (3, 6, 7)
                        new_data[mask, j] = cumsum(cumsum(@view(new_data[mask, j])))
                    end
                end
            end
        end
        return _replace_container_data(d, new_data)
    end

    if d isa TimeSeriesData
        end_ti = haskey(xp_dict, "__end_ti__") ? Int(round(xp_dict["__end_ti__"][1, 1])) : typemax(Int)
        use_tail = haskey(xp_dict, "__tail__") && d.time_index[1] > end_ti
        xp = use_tail ? xp_dict["__tail__"] : get(xp_dict, "__ts__", nothing)
        return inverse_tcode(d, eff_tc; x_prev=xp)
    elseif d isa PanelData
        xp_map = Dict{String,Matrix{eltype(d.data)}}()
        for g in 1:d.n_groups
            gn = d.group_names[g]
            gd = group_data(d, g)
            ekey = "__end_ti__:" * gn
            tkey = "__tail__:" * gn
            end_ti = haskey(xp_dict, ekey) ? Int(round(xp_dict[ekey][1, 1])) : typemax(Int)
            use_tail = haskey(xp_dict, tkey) && gd.time_index[1] > end_ti
            if use_tail
                xp_map[gn] = Matrix{eltype(d.data)}(xp_dict[tkey])
            elseif haskey(xp_dict, gn)
                xp_map[gn] = Matrix{eltype(d.data)}(xp_dict[gn])
            end
        end
        return inverse_tcode(d, eff_tc; x_prev=xp_map)
    else
        throw(ArgumentError("Cannot invert tcode stage on $(typeof(d))"))
    end
end

# =============================================================================
# Public apply_transform & invert_transform (Containers & Matrices)
# =============================================================================

"""
    apply_transform(d, tr::DataTransform)

Apply a fitted [`DataTransform`](@ref) pipeline forward without refitting any parameters.
Supports [`TimeSeriesData`](@ref), [`PanelData`](@ref), [`CrossSectionData`](@ref), and
`AbstractMatrix` inputs.

# Arguments
- `d`: Input data container or numeric matrix with column count matching `tr.varnames`.
- `tr::DataTransform`: Fitted transform pipeline.

# Returns
- Transformed object of the same container or matrix type as `d`.

# Throws
- `ArgumentError`: If variable names or column counts do not match `tr`.

# Examples
```julia
d_train = TimeSeriesData(randn(40, 2) .+ 5.0; varnames=["y", "x"])
d_test = TimeSeriesData(randn(10, 2) .+ 5.0; varnames=["y", "x"], time_index=collect(41:50))
_, tr = scale_data(d_train; method=:zscore)
d_test_sc = apply_transform(d_test, tr)
```

# See Also
[`invert_transform`](@ref), [`compose_transforms`](@ref)
"""
function apply_transform(d::AbstractMacroData, tr::DataTransform)
    d.varnames == tr.varnames || throw(ArgumentError(
        "Container varnames $(d.varnames) do not match DataTransform varnames $(tr.varnames)"))
    cur = d
    for s in 1:length(tr.stage_kinds)
        sk = tr.stage_kinds[s]
        if sk == :tcode
            cur = _apply_tcode_stage_fwd(cur, tr, s)
        elseif sk == :detrend
            nd = copy(cur.data)
            _apply_detrend_container!(nd, cur, tr, s, false)
            cur = _replace_container_data(cur, nd)
        elseif sk == :scale || sk == :rebase
            nd = copy(cur.data)
            _apply_scale_container!(nd, cur, tr, s, :levels, false)
            cur = _replace_container_data(cur, nd)
        else
            throw(ArgumentError("Unknown DataTransform stage kind :$sk"))
        end
    end
    return cur
end

function apply_transform(M::AbstractMatrix{Tm}, tr::DataTransform) where {Tm<:Real}
    T = float(Tm)
    size(M, 2) == length(tr.varnames) || throw(ArgumentError(
        "Matrix column count ($(size(M, 2))) must match DataTransform n_vars ($(length(tr.varnames)))"))
    cur = Matrix{T}(M)
    for s in 1:length(tr.stage_kinds)
        sk = tr.stage_kinds[s]
        if sk == :tcode
            eff_tc = tr.tcodes[s]
            max_lost = maximum(_tcode_rows_lost(tc) for tc in eff_tc)
            new_T = size(cur, 1) - max_lost
            new_T < 1 && throw(DataValidationError("Not enough rows for tcode stage"))
            out = Matrix{T}(undef, new_T, size(cur, 2))
            for j in 1:size(cur, 2)
                c = apply_tcode(@view(cur[:, j]), eff_tc[j])
                off = length(c) - new_T
                out[:, j] = c[(off + 1):end]
            end
            cur = out
        elseif sk == :detrend
            haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
                "Cannot apply panel detrend stage to raw matrix"))
            meta = tr.trend_meta[s]["__ts__"]
            t_vals = Float64(meta[1]) .+ Float64(meta[4]) .* (0:(size(cur, 1) - 1))
            tmat = _eval_trend_matrix(tr, s, "__ts__", t_vals)
            active = tr.active_masks[s]
            @inbounds for j in 1:size(cur, 2)
                active[j] || continue
                for r in 1:size(cur, 1)
                    isfinite(cur[r, j]) && (cur[r, j] -= T(tmat[r, j]))
                end
            end
        elseif sk == :scale || sk == :rebase
            _apply_scale_matrix!(cur, tr, s, :levels, false)
        else
            throw(ArgumentError("Unknown DataTransform stage kind :$sk"))
        end
    end
    return cur
end

"""
    invert_transform(x, tr::DataTransform; kind=:levels)

Invert a [`DataTransform`](@ref) pipeline in exact reverse stage order.

Supports [`TimeSeriesData`](@ref), [`PanelData`](@ref), [`CrossSectionData`](@ref),
`AbstractMatrix`, [`AbstractForecastResult`](@ref) (default `kind=:levels`, mapping point
forecasts and monotone confidence bounds back to original units), and
[`AbstractImpulseResponse`](@ref) (default `kind=:irf`, applying Jacobian scale factors
without adding location centers or deterministic trends).

# Arguments
- `x`: Transformed container, matrix, forecast result, or impulse response result.
- `tr::DataTransform`: Fitted transform pipeline to invert.

# Keyword Arguments
- `kind::Symbol`: Inversion mode (`:levels` or `:irf`). Defaults to `:irf` for
  [`AbstractImpulseResponse`](@ref) and `:levels` for all other inputs.

# Returns
- Reconstructed object matching the type of `x`.

# Throws
- `ArgumentError`: If `kind` is invalid, variable dimensions mismatch, or a group/time
  transform cannot be inverted on an unindexed object.

# Examples
```julia
d = TimeSeriesData(randn(40, 2) .* 5.0 .+ 10.0; varnames=["y", "x"])
d_sc, tr = scale_data(d; method=:zscore)
d_rec = invert_transform(d_sc, tr)
```

# See Also
[`apply_transform`](@ref), [`compose_transforms`](@ref), [`scale_data`](@ref), [`detrend_data`](@ref), [`rebase_index`](@ref)
"""
function invert_transform(d::AbstractMacroData, tr::DataTransform; kind::Symbol=:levels)
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    d.varnames == tr.varnames || throw(ArgumentError(
        "Container varnames $(d.varnames) do not match DataTransform varnames $(tr.varnames)"))
    cur = d
    for s in length(tr.stage_kinds):-1:1
        sk = tr.stage_kinds[s]
        if sk == :tcode
            cur = _apply_tcode_stage_inv(cur, tr, s, kind)
        elseif sk == :detrend
            if kind == :levels
                nd = copy(cur.data)
                _apply_detrend_container!(nd, cur, tr, s, true)
                cur = _replace_container_data(cur, nd)
            end
        elseif sk == :scale || sk == :rebase
            nd = copy(cur.data)
            _apply_scale_container!(nd, cur, tr, s, kind, true)
            cur = _replace_container_data(cur, nd)
        else
            throw(ArgumentError("Unknown DataTransform stage kind :$sk"))
        end
    end
    return cur
end

function invert_transform(M::AbstractMatrix{Tm}, tr::DataTransform;
                          kind::Symbol=:levels) where {Tm<:Real}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    T = float(Tm)
    size(M, 2) == length(tr.varnames) || throw(ArgumentError(
        "Matrix column count ($(size(M, 2))) must match DataTransform n_vars ($(length(tr.varnames)))"))
    cur = Matrix{T}(M)
    tcode_row_offset = 0
    for s in length(tr.stage_kinds):-1:1
        sk = tr.stage_kinds[s]
        if sk == :tcode
            eff_tc = tr.tcodes[s]
            if kind == :irf
                for j in 1:size(cur, 2)
                    tc = eff_tc[j]
                    if tc in (2, 5)
                        cur[:, j] = cumsum(@view(cur[:, j]))
                    elseif tc in (3, 6, 7)
                        cur[:, j] = cumsum(cumsum(@view(cur[:, j])))
                    end
                end
            else
                xp = get(tr.x_prevs[s], "__ts__", nothing)
                out = Matrix{T}(undef, size(cur, 1), size(cur, 2))
                for j in 1:size(cur, 2)
                    xpj = xp === nothing ? nothing : @view(xp[:, j])
                    out[:, j] = inverse_tcode(@view(cur[:, j]), eff_tc[j]; x_prev=xpj)
                end
                cur = out
                tcode_row_offset += maximum(_tcode_rows_lost(tc) for tc in eff_tc)
            end
        elseif sk == :detrend
            if kind == :levels
                haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
                    "Cannot invert panel detrend stage on raw matrix"))
                meta = tr.trend_meta[s]["__ts__"]
                t_vals = Float64(meta[1]) .+ Float64(meta[4]) .* (tcode_row_offset:(tcode_row_offset + size(cur, 1) - 1))
                tmat = _eval_trend_matrix(tr, s, "__ts__", t_vals)
                active = tr.active_masks[s]
                @inbounds for j in 1:size(cur, 2)
                    active[j] || continue
                    for r in 1:size(cur, 1)
                        isfinite(cur[r, j]) && (cur[r, j] += T(tmat[r, j]))
                    end
                end
            end
        elseif sk == :scale || sk == :rebase
            _apply_scale_matrix!(cur, tr, s, kind, true)
        else
            throw(ArgumentError("Unknown DataTransform stage kind :$sk"))
        end
    end
    return cur
end

# Note: concrete AbstractForecastResult and AbstractImpulseResponse
# invert_transform dispatches live in src/data/filter.jl (included in
# data/includes_late.jl after all forecast and IRF result types are defined).

# =============================================================================
# Display & report(::DataTransform)
# =============================================================================

function Base.show(io::IO, tr::DataTransform{T}) where {T}
    ns = length(tr.stage_kinds)
    nv = length(tr.varnames)
    if get(io, :compact, false)
        print(io, "DataTransform{$T}(n_vars=$nv, stages=$ns, kind=:$(tr.container_kind))")
        return
    end
    stage_seq = ns == 0 ? "(identity)" : join(string.(tr.stage_methods), " -> ")
    left = Pair[
        "Container" => ":$(tr.container_kind)",
        "Variables" => nv,
    ]
    right = Pair[
        "Stages"   => ns,
        "Pipeline" => stage_seq,
    ]
    _estimation_header(io, "DataTransform Pipeline", left, right)

    for s in 1:ns
        sk = tr.stage_kinds[s]
        sm = tr.stage_methods[s]
        active = tr.active_masks[s]
        n_rows = nv
        if sk == :tcode
            data = Matrix{Any}(undef, n_rows, 4)
            anchor_n = haskey(tr.x_prevs[s], "__ts__") ? size(tr.x_prevs[s]["__ts__"], 1) :
                       length(tr.group_keys[s])
            for j in 1:nv
                data[j, 1] = tr.varnames[j]
                data[j, 2] = active[j] ? "yes" : "no"
                data[j, 3] = tr.tcodes[s][j]
                data[j, 4] = anchor_n
            end
            _pretty_table(io, data;
                title="Stage $s: :$sk (:$sm)",
                column_labels=["Variable", "Active", "tcode", "Anchors"],
                alignment=[:l, :c, :r, :r])
        elseif sk == :detrend
            scope = isempty(tr.group_keys[s]) ? "global" : "$(length(tr.group_keys[s])) groups"
            data = Matrix{Any}(undef, n_rows, 5)
            for j in 1:nv
                data[j, 1] = tr.varnames[j]
                data[j, 2] = active[j] ? "yes" : "no"
                data[j, 3] = tr.trend_degrees[s]
                data[j, 4] = length(tr.trend_breaks[s])
                data[j, 5] = scope
            end
            _pretty_table(io, data;
                title="Stage $s: :$sk (:$sm)",
                column_labels=["Variable", "Active", "Degree", "Breaks", "Scope"],
                alignment=[:l, :c, :r, :r, :c])
        else
            is_grp = !isempty(tr.group_keys[s])
            is_tm = !isempty(tr.time_keys[s])
            data = Matrix{Any}(undef, n_rows, 4)
            for j in 1:nv
                data[j, 1] = tr.varnames[j]
                data[j, 2] = active[j] ? "yes" : "no"
                if is_grp
                    data[j, 3] = "$(length(tr.group_keys[s])) groups"
                    data[j, 4] = "$(length(tr.group_keys[s])) groups"
                elseif is_tm
                    data[j, 3] = "$(length(tr.time_keys[s])) periods"
                    data[j, 4] = "$(length(tr.time_keys[s])) periods"
                else
                    data[j, 3] = _fmt(tr.centers[s][1, j]; digits=4)
                    data[j, 4] = _fmt(tr.scales[s][1, j]; digits=4)
                end
            end
            _pretty_table(io, data;
                title="Stage $s: :$sk (:$sm)",
                column_labels=["Variable", "Active", "Center", "Scale"],
                alignment=[:l, :c, :r, :r])
        end
    end
end

Base.show(io::IO, ::MIME"text/plain", tr::DataTransform) = show(io, tr)

"""
    report(tr::DataTransform)
    report(io::IO, tr::DataTransform)

Print a fixed-decimal summary table of every stage in a [`DataTransform`](@ref) pipeline.
"""
report(io::IO, tr::DataTransform) = (show(io, tr); nothing)
report(tr::DataTransform) = report(stdout, tr)
