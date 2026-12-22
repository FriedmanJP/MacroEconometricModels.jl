# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Data validation and diagnostics for MacroEconometricModels.jl —
diagnose data issues, fix them, and validate compatibility with model types.
"""

# =============================================================================
# DataDiagnostic
# =============================================================================

"""
    DataDiagnostic

Result of `diagnose(d)` — per-variable issue counts and overall cleanliness.

# Fields
- `n_nan::Vector{Int}` — NaN count per variable
- `n_inf::Vector{Int}` — Inf count per variable
- `is_constant::Vector{Bool}` — true if variable has zero variance
- `is_short::Bool` — true if series has fewer than 10 observations
- `varnames::Vector{String}` — variable names
- `is_clean::Bool` — true if no issues detected
"""
struct DataDiagnostic
    n_nan::Vector{Int}
    n_inf::Vector{Int}
    is_constant::Vector{Bool}
    is_short::Bool
    varnames::Vector{String}
    is_clean::Bool
end

function Base.show(io::IO, d::DataDiagnostic)
    if d.is_clean
        println(io, "DataDiagnostic: clean (no issues detected)")
        return
    end
    println(io, "DataDiagnostic: issues detected")
    n = length(d.varnames)
    # Build table data
    rows = Any[]
    for i in 1:n
        has_issue = d.n_nan[i] > 0 || d.n_inf[i] > 0 || d.is_constant[i]
        if has_issue
            push!(rows, Any[d.varnames[i], d.n_nan[i], d.n_inf[i],
                           d.is_constant[i] ? "yes" : "no"])
        end
    end
    if !isempty(rows)
        data = Matrix{Any}(undef, length(rows), 4)
        for (k, r) in enumerate(rows)
            for j in 1:4
                data[k, j] = r[j]
            end
        end
        _pretty_table(io, data;
            column_labels = ["Variable", "NaN", "Inf", "Constant"],
            alignment = [:l, :r, :r, :c])
    end
    if d.is_short
        println(io, "  Warning: series has fewer than 10 observations")
    end
end

function Base.show(io::IO, ::MIME"text/plain", d::DataDiagnostic)
    show(io, d)
end

# =============================================================================
# diagnose
# =============================================================================

"""
    diagnose(d::AbstractMacroData) -> DataDiagnostic

Scan data for NaN, Inf, constant columns, and very short series.

# Examples
```julia
d = TimeSeriesData(randn(100, 3))
diag = diagnose(d)
diag.is_clean  # true if no issues
```
"""
function diagnose(d::AbstractMacroData)
    mat = Matrix(d)
    T_obs, n = size(mat)
    vn = varnames(d)

    n_nan = [count(isnan, @view(mat[:, j])) for j in 1:n]
    n_inf = [count(isinf, @view(mat[:, j])) for j in 1:n]

    is_const = Vector{Bool}(undef, n)
    for j in 1:n
        col = @view(mat[:, j])
        finite_vals = filter(x -> isfinite(x), col)
        if length(finite_vals) <= 1
            is_const[j] = true
        else
            is_const[j] = all(x -> x == finite_vals[1], finite_vals)
        end
    end

    short = T_obs < 10

    clean = all(==(0), n_nan) && all(==(0), n_inf) && !any(is_const) && !short

    DataDiagnostic(n_nan, n_inf, is_const, short, copy(vn), clean)
end

# =============================================================================
# Binary column helpers (shared with src/data/outliers.jl)
# =============================================================================

"""Return `true` iff `col` has at least one finite value and all finite values lie in `{0, 1}`."""
function _is_binary_col(col::AbstractVector{<:Real})::Bool
    seen_finite = false
    @inbounds for x in col
        if isfinite(x)
            seen_finite = true
            if x != zero(x) && x != one(x)
                return false
            end
        end
    end
    return seen_finite
end

"""Return the mode (`0` or `1`, breaking ties to `1`) of finite values in a binary column."""
function _binary_mode(col::AbstractVector{T})::T where {T<:AbstractFloat}
    n1 = 0
    n0 = 0
    @inbounds for x in col
        if isfinite(x)
            if x == one(T)
                n1 += 1
            else
                n0 += 1
            end
        end
    end
    return n1 >= n0 ? one(T) : zero(T)
end

# =============================================================================
# fix
# =============================================================================

"""
    fix(d::TimeSeriesData; method=:listwise, drop_constant=true, preserve_binary=true) -> TimeSeriesData

Fix data issues and return a clean copy.

# Arguments
- `d::TimeSeriesData`: input time-series container.

# Keyword Arguments
- `method::Symbol=:listwise`: missing-value handling strategy — `:listwise` (drop rows with any `NaN` or `Inf`), `:interpolate` (linear interpolation for interior `NaN` with forward/backward-filled edges), or `:mean` (replace `NaN` with the column mean of finite values).
- `drop_constant::Bool=true`: when `true`, drop constant (or all-`NaN`) columns with a warning; when `false`, retain all columns so column indices remain unchanged.
- `preserve_binary::Bool=true`: when `true`, impute binary `{0, 1}` columns via mode (for `:mean`) or nearest `{0, 1}` rounding of interpolated entries (for `:interpolate`) instead of fractional values.

# Returns
- `TimeSeriesData{T}`: cleaned copy of `d` preserving metadata.

# Throws
- `ArgumentError`: if `method` is not one of `:listwise`, `:interpolate`, or `:mean`.
- `DataValidationError`: if no rows remain after `:listwise` deletion or all columns are dropped when `drop_constant=true`.

`Inf` values are always replaced with `NaN` first (then handled by the chosen method).

# Examples
```julia
d = TimeSeriesData([1.0 NaN; 2.0 3.0; 3.0 4.0])
d_clean = fix(d; method=:listwise)  # drops row 1
```
"""
function fix(d::TimeSeriesData{T};
             method::Symbol=:listwise,
             drop_constant::Bool=true,
             preserve_binary::Bool=true) where {T}
    method ∈ (:listwise, :interpolate, :mean) ||
        throw(ArgumentError("method must be :listwise, :interpolate, or :mean, got :$method"))

    mat = copy(d.data)
    T_obs, n = size(mat)

    # Replace Inf with NaN
    for j in 1:n, i in 1:T_obs
        if isinf(mat[i, j])
            mat[i, j] = T(NaN)
        end
    end

    is_bin = preserve_binary ? Bool[_is_binary_col(@view(mat[:, j])) for j in 1:n] : falses(n)

    if method == :listwise
        good_rows = [!any(isnan, @view(mat[i, :])) for i in 1:T_obs]
        any(good_rows) || throw(DataValidationError(
            "No complete observations remaining after listwise deletion"))
        n_dropped = count(!, good_rows)
        if n_dropped > 0
            @info "Note: $n_dropped observations with missing values excluded (effective sample N = $(T_obs - n_dropped))."
        end
        mat = mat[good_rows, :]
        ti = d.time_index[good_rows]
        new_dates = isempty(d.dates) ? nothing : d.dates[good_rows]
    elseif method == :interpolate
        for j in 1:n
            was_nan = is_bin[j] ? Bool[isnan(mat[i, j]) for i in 1:T_obs] : Bool[]
            _interpolate_column!(view(mat, :, j), d.time_index)
            if is_bin[j]
                @inbounds for i in 1:T_obs
                    if was_nan[i] && isfinite(mat[i, j])
                        mat[i, j] = mat[i, j] >= T(0.5) ? one(T) : zero(T)
                    end
                end
            end
        end
        ti = copy(d.time_index)
        new_dates = isempty(d.dates) ? nothing : copy(d.dates)
    elseif method == :mean
        for j in 1:n
            col = @view(mat[:, j])
            if is_bin[j]
                fill_val = _binary_mode(col)
                @inbounds for i in 1:T_obs
                    isnan(col[i]) && (col[i] = fill_val)
                end
            else
                finite_vals = filter(isfinite, col)
                if !isempty(finite_vals)
                    m = T(mean(finite_vals))
                    @inbounds for i in 1:T_obs
                        isnan(col[i]) && (col[i] = m)
                    end
                end
            end
        end
        ti = copy(d.time_index)
        new_dates = isempty(d.dates) ? nothing : copy(d.dates)
    end

    # Optionally drop constant columns
    if drop_constant
        keep_cols = Int[]
        for j in 1:size(mat, 2)
            col = @view(mat[:, j])
            finite_vals = filter(isfinite, col)
            if length(finite_vals) > 1 && !all(x -> x == finite_vals[1], finite_vals)
                push!(keep_cols, j)
            else
                @warn "Dropping constant column '$(d.varnames[j])'"
            end
        end
        if isempty(keep_cols)
            throw(DataValidationError("All columns are constant after fixing — no data remaining"))
        end
    else
        keep_cols = collect(1:size(mat, 2))
    end

    kept_names = d.varnames[keep_cols]
    sub_vd = Dict(k => v for (k, v) in d.vardesc if k in kept_names)
    TimeSeriesData(mat[:, keep_cols];
                   varnames=kept_names,
                   frequency=d.frequency,
                   tcode=d.tcode[keep_cols],
                   time_index=ti,
                   desc=desc(d),
                   vardesc=sub_vd,
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

"""Linear interpolation for interior NaN (time-aware when `times` is supplied), backward-fill for leading NaN, and forward-fill for trailing NaN."""
function _interpolate_column!(col::AbstractVector{T},
                              times::Union{Nothing,AbstractVector{<:Real}}=nothing) where {T}
    n = length(col)
    n == 0 && return

    # Find first and last finite values
    first_finite = findfirst(isfinite, col)
    last_finite = findlast(isfinite, col)
    first_finite === nothing && return  # all NaN — handled by caller

    # Backward-fill leading NaN from first finite value
    for i in 1:(first_finite - 1)
        col[i] = col[first_finite]
    end
    # Forward-fill trailing NaN from last finite value
    for i in (last_finite + 1):n
        col[i] = col[last_finite]
    end

    # Linear interpolation for interior NaN
    i = first_finite + 1
    while i <= last_finite
        if isnan(col[i])
            # Find next finite value
            j = i + 1
            while j <= last_finite && isnan(col[j])
                j += 1
            end
            # Interpolate between col[i-1] and col[j] using time spacing when available
            span_idx = T(j - (i - 1))
            span_t = times !== nothing ? T(times[j] - times[i - 1]) : zero(T)
            use_times = times !== nothing && span_t > zero(T)
            for k in i:(j - 1)
                frac = use_times ? T(times[k] - times[i - 1]) / span_t : T(k - (i - 1)) / span_idx
                col[k] = col[i - 1] + frac * (col[j] - col[i - 1])
            end
            i = j + 1
        else
            i += 1
        end
    end
end

"""
    fix(d::PanelData; method=:listwise, drop_constant=true, preserve_binary=true) -> PanelData

Fix data issues and return a clean copy.

# Arguments
- `d::PanelData`: input panel container.

# Keyword Arguments
- `method::Symbol=:listwise`: `:listwise` (drop rows with any `NaN` or `Inf`, pruning empty groups and densely re-indexing `group_id`), `:interpolate` (time-aware linear interpolation within each group with global fallback when an entity column is entirely missing), or `:mean` (within-group mean imputation with global fallback).
- `drop_constant::Bool=true`: when `true`, drop constant (or globally all-`NaN`) columns with a warning; when `false`, retain all columns.
- `preserve_binary::Bool=true`: when `true`, preserve binary `{0, 1}` columns using mode (for `:mean` and all-`NaN` entity fallbacks) or nearest `{0, 1}` rounding (for `:interpolate`).

# Returns
- `PanelData{T}`: cleaned copy of `d` preserving entity and time metadata.

# Throws
- `ArgumentError`: if `method` is invalid.
- `DataValidationError`: if no rows remain after `:listwise` deletion or all columns are dropped when `drop_constant=true`.

`Inf` values are replaced with `NaN` first.
"""
function fix(d::PanelData{T};
             method::Symbol=:listwise,
             drop_constant::Bool=true,
             preserve_binary::Bool=true) where {T}
    method ∈ (:listwise, :interpolate, :mean) ||
        throw(ArgumentError("method must be :listwise, :interpolate, or :mean, got :$method"))

    mat = copy(d.data)
    T_obs = d.T_obs

    # Replace Inf with NaN
    for j in 1:d.n_vars, i in 1:T_obs
        isinf(mat[i, j]) && (mat[i, j] = T(NaN))
    end

    is_bin = preserve_binary ? Bool[_is_binary_col(@view(mat[:, j])) for j in 1:d.n_vars] : falses(d.n_vars)

    if method == :listwise
        good = [all(x -> !isnan(x), @view(mat[i, :])) for i in 1:T_obs]
        idx = findall(good)
        isempty(idx) && throw(DataValidationError("No rows remaining after listwise deletion"))
        n_dropped = T_obs - length(idx)
        if n_dropped > 0
            @info "Note: $n_dropped observations with missing values excluded (effective sample N = $(length(idx)))."
        end
        new_mat = mat[idx, :]
        old_gid = d.group_id[idx]
        kept_orig_groups = sort(unique(old_gid))
        gid_map = Dict{Int,Int}(g => k for (k, g) in enumerate(kept_orig_groups))
        new_gid = Int[gid_map[g] for g in old_gid]
        new_gnames = String[1 <= g <= length(d.group_names) ? d.group_names[g] : string(g)
                            for g in kept_orig_groups]
        n_groups_new = length(kept_orig_groups)
        new_tid = d.time_id[idx]
        new_cid = d.cohort_id === nothing ? nothing : d.cohort_id[idx]
        new_tl = d.time_labels === nothing ? nothing : d.time_labels[idx]
    elseif method == :interpolate
        # Precompute global finite column fills (mode for binary, mean otherwise)
        global_fills = Union{Nothing,T}[
            if is_bin[j]
                _binary_mode(@view(mat[:, j]))
            else
                fv = filter(isfinite, @view(mat[:, j]))
                isempty(fv) ? nothing : T(mean(fv))
            end
            for j in 1:d.n_vars
        ]
        for g in 1:d.n_groups
            gidx = findall(==(g), d.group_id)
            isempty(gidx) && continue
            perm = sortperm(@view d.time_id[gidx])
            gidx_s = gidx[perm]
            gtimes = @view d.time_id[gidx_s]
            for j in 1:d.n_vars
                col = view(mat, gidx_s, j)
                was_nan = is_bin[j] ? Bool[isnan(col[k]) for k in eachindex(col)] : Bool[]
                _interpolate_column!(col, gtimes)
                if is_bin[j]
                    @inbounds for k in eachindex(col)
                        if was_nan[k] && isfinite(col[k])
                            col[k] = col[k] >= T(0.5) ? one(T) : zero(T)
                        end
                    end
                end
                if any(isnan, col) && global_fills[j] !== nothing
                    gf = global_fills[j]
                    @warn "fix(:interpolate): variable '$(d.varnames[j])' is entirely missing " *
                          "for group '$(d.group_names[g])' — falling back to global column mean."
                    fill!(col, gf)
                end
            end
        end
        new_mat = mat
        new_gid = copy(d.group_id)
        new_gnames = copy(d.group_names)
        n_groups_new = d.n_groups
        new_tid = copy(d.time_id)
        new_cid = d.cohort_id === nothing ? nothing : copy(d.cohort_id)
        new_tl = d.time_labels === nothing ? nothing : copy(d.time_labels)
    elseif method == :mean
        global_fills = Union{Nothing,T}[
            if is_bin[j]
                _binary_mode(@view(mat[:, j]))
            else
                fv = filter(isfinite, @view(mat[:, j]))
                isempty(fv) ? nothing : T(mean(fv))
            end
            for j in 1:d.n_vars
        ]
        for g in 1:d.n_groups
            gidx = findall(==(g), d.group_id)
            isempty(gidx) && continue
            for j in 1:d.n_vars
                col = @view(mat[gidx, j])
                finite_vals = filter(isfinite, col)
                if !isempty(finite_vals)
                    fill_val = is_bin[j] ? _binary_mode(col) : T(mean(finite_vals))
                    @inbounds for i in eachindex(col)
                        isnan(col[i]) && (col[i] = fill_val)
                    end
                elseif global_fills[j] !== nothing
                    gf = global_fills[j]
                    @warn "fix(:mean): variable '$(d.varnames[j])' is entirely missing " *
                          "for group '$(d.group_names[g])' — falling back to global column mean."
                    fill!(col, gf)
                end
            end
        end
        new_mat = mat
        new_gid = copy(d.group_id)
        new_gnames = copy(d.group_names)
        n_groups_new = d.n_groups
        new_tid = copy(d.time_id)
        new_cid = d.cohort_id === nothing ? nothing : copy(d.cohort_id)
        new_tl = d.time_labels === nothing ? nothing : copy(d.time_labels)
    end

    # Optionally drop constant (or globally all-NaN) columns
    if drop_constant
        keep_cols = Int[]
        for j in 1:size(new_mat, 2)
            col = @view(new_mat[:, j])
            finite_vals = filter(isfinite, col)
            if length(finite_vals) > 1 && !all(x -> x == finite_vals[1], finite_vals)
                push!(keep_cols, j)
            else
                @warn "Dropping constant column '$(d.varnames[j])'"
            end
        end
        isempty(keep_cols) && throw(DataValidationError("All columns constant after fixing — no data remaining"))
    else
        keep_cols = collect(1:size(new_mat, 2))
    end

    kept_names = d.varnames[keep_cols]
    sub_vd = Dict(k => v for (k, v) in d.vardesc if k in kept_names)
    n_new = size(new_mat, 1)
    balanced = _panel_is_balanced(new_gid, new_tid, n_groups_new)

    PanelData{T}(new_mat[:, keep_cols], kept_names, d.frequency, d.tcode[keep_cols],
                  new_gid, new_tid, new_cid, new_gnames,
                  n_groups_new, length(kept_names), n_new, balanced,
                  d.desc, sub_vd, copy(d.source_refs), new_tl)
end

"""
    fix(d::CrossSectionData; method=:listwise, drop_constant=true, preserve_binary=true) -> CrossSectionData

Fix data issues and return a clean copy while preserving `obs_labels` and `weights`.

# Arguments
- `d::CrossSectionData`: input cross-sectional container.

# Keyword Arguments
- `method::Symbol=:listwise`: `:listwise` (drop rows with any `NaN` or `Inf`), `:mean` (replace `NaN` with column mean of finite values), or `:interpolate` (same as `:mean`, as cross-sections have no time ordering).
- `drop_constant::Bool=true`: when `true`, drop constant (or all-`NaN`) columns with a warning; when `false`, retain all columns.
- `preserve_binary::Bool=true`: when `true`, impute binary `{0, 1}` columns using the sample mode (`0` or `1`, ties broken to `1`) instead of fractional means.

# Returns
- `CrossSectionData{T}`: cleaned copy of `d` preserving `obs_labels`, `weights`, and metadata.

# Throws
- `ArgumentError`: if `method` is invalid.
- `DataValidationError`: if no rows remain after `:listwise` deletion or all columns are dropped when `drop_constant=true`.

`Inf` values are replaced with `NaN` first.
"""
function fix(d::CrossSectionData{T};
             method::Symbol=:listwise,
             drop_constant::Bool=true,
             preserve_binary::Bool=true) where {T}
    method ∈ (:listwise, :interpolate, :mean) ||
        throw(ArgumentError("method must be :listwise, :interpolate, or :mean, got :$method"))

    effective = method == :interpolate ? :mean : method

    mat = copy(d.data)
    N_obs = d.N_obs

    # Replace Inf with NaN
    for j in 1:d.n_vars, i in 1:N_obs
        isinf(mat[i, j]) && (mat[i, j] = T(NaN))
    end

    is_bin = preserve_binary ? Bool[_is_binary_col(@view(mat[:, j])) for j in 1:d.n_vars] : falses(d.n_vars)

    if effective == :listwise
        good = [all(x -> !isnan(x), @view(mat[i, :])) for i in 1:N_obs]
        idx = findall(good)
        isempty(idx) && throw(DataValidationError("No rows remaining after listwise deletion"))
        n_dropped = N_obs - length(idx)
        if n_dropped > 0
            @info "Note: $n_dropped observations with missing values excluded (effective sample N = $(length(idx)))."
        end
        new_mat = mat[idx, :]
        new_oid = d.obs_id[idx]
        new_lbls = isempty(d.obs_labels) ? String[] : d.obs_labels[idx]
        new_w = d.weights === nothing ? nothing : d.weights[idx]
    elseif effective == :mean
        for j in 1:d.n_vars
            col = @view(mat[:, j])
            if is_bin[j]
                fill_val = _binary_mode(col)
                @inbounds for i in 1:N_obs
                    isnan(col[i]) && (col[i] = fill_val)
                end
            else
                finite_vals = filter(isfinite, col)
                if !isempty(finite_vals)
                    m = T(mean(finite_vals))
                    @inbounds for i in 1:N_obs
                        isnan(col[i]) && (col[i] = m)
                    end
                end
            end
        end
        new_mat = mat
        new_oid = copy(d.obs_id)
        new_lbls = copy(d.obs_labels)
        new_w = d.weights === nothing ? nothing : copy(d.weights)
    end

    # Optionally drop constant columns
    if drop_constant
        keep_cols = Int[]
        for j in 1:size(new_mat, 2)
            col = @view(new_mat[:, j])
            finite_vals = filter(isfinite, col)
            if length(finite_vals) > 1 && !all(x -> x == finite_vals[1], finite_vals)
                push!(keep_cols, j)
            else
                @warn "Dropping constant column '$(d.varnames[j])'"
            end
        end
        isempty(keep_cols) && throw(DataValidationError("All columns constant after fixing — no data remaining"))
    else
        keep_cols = collect(1:size(new_mat, 2))
    end

    kept_names = d.varnames[keep_cols]
    sub_vd = Dict(k => v for (k, v) in d.vardesc if k in kept_names)
    CrossSectionData(new_mat[:, keep_cols];
                     varnames=kept_names,
                     obs_id=new_oid,
                     obs_labels=new_lbls,
                     weights=new_w,
                     desc=desc(d),
                     vardesc=sub_vd,
                     source_refs=copy(d.source_refs))
end

# =============================================================================
# dropna
# =============================================================================

"""
    dropna(d::TimeSeriesData; vars=nothing) -> TimeSeriesData
    dropna(d::PanelData; vars=nothing) -> PanelData
    dropna(d::CrossSectionData; vars=nothing) -> CrossSectionData

Drop rows containing NaN or Inf values and return a new data container.

# Keyword Arguments
- `vars::Union{AbstractVector, Nothing}` — check only these variables (elements may be `Int`, `Symbol`, or `AbstractString`; default: all)

# Examples
```julia
d_clean = dropna(d)                 # drop rows with any NaN/Inf
d_clean = dropna(d; vars=["GDP"])   # drop only if GDP is NaN/Inf
d_clean = dropna(d; vars=[:GDP])    # Symbol or Int selectors also supported
```
"""
function dropna(d::TimeSeriesData{T}; vars::Union{AbstractVector,Nothing}=nothing) where {T}
    mat = d.data
    if vars === nothing
        good = [all(isfinite, @view(mat[i, :])) for i in 1:d.T_obs]
    else
        cidx = Int[_resolve_col_index(d, v) for v in vars]
        good = [all(isfinite, @view(mat[i, cidx])) for i in 1:d.T_obs]
    end
    idx = findall(good)
    isempty(idx) && throw(DataValidationError("All rows contain NaN or Inf — no data remaining"))
    new_dates = isempty(d.dates) ? nothing : d.dates[idx]
    TimeSeriesData(mat[idx, :];
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=copy(d.tcode),
                   time_index=d.time_index[idx],
                   desc=desc(d),
                   vardesc=copy(d.vardesc),
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

function dropna(d::PanelData{T}; vars::Union{AbstractVector,Nothing}=nothing) where {T}
    mat = d.data
    if vars === nothing
        good = Bool[all(isfinite, @view(mat[i, :])) for i in 1:d.T_obs]
    else
        cidx = Int[_resolve_col_index(d, v) for v in vars]
        good = Bool[all(isfinite, @view(mat[i, cidx])) for i in 1:d.T_obs]
    end
    any(good) || throw(DataValidationError("All rows contain NaN or Inf — no data remaining"))
    # Prune empty ghost groups, densely re-index group_id, and recompute exact balance
    return _panel_subset_rows(d, good)
end

function dropna(d::CrossSectionData{T}; vars::Union{AbstractVector,Nothing}=nothing) where {T}
    mat = d.data
    if vars === nothing
        good = [all(isfinite, @view(mat[i, :])) for i in 1:d.N_obs]
    else
        cidx = Int[_resolve_col_index(d, v) for v in vars]
        good = [all(isfinite, @view(mat[i, cidx])) for i in 1:d.N_obs]
    end
    idx = findall(good)
    isempty(idx) && throw(DataValidationError("All rows contain NaN or Inf — no data remaining"))
    new_lbls = isempty(d.obs_labels) ? String[] : d.obs_labels[idx]
    new_w = d.weights === nothing ? nothing : d.weights[idx]
    CrossSectionData(mat[idx, :];
                     varnames=copy(d.varnames),
                     obs_id=d.obs_id[idx],
                     obs_labels=new_lbls,
                     weights=new_w,
                     desc=desc(d),
                     vardesc=copy(d.vardesc),
                     source_refs=copy(d.source_refs))
end

# =============================================================================
# keeprows
# =============================================================================

"""
    keeprows(d, mask::AbstractVector{Bool})
    keeprows(d, indices::AbstractVector{<:Integer})

Keep only the specified rows and return a new data container.

# Examples
```julia
d2 = keeprows(d, d[:, "GDP"] .> 0)         # Boolean mask
d2 = keeprows(d, [1, 3, 5, 7])             # integer indices (or UnitRange)
```
"""
function keeprows(d::TimeSeriesData{T}, mask::AbstractVector{Bool}) where {T}
    length(mask) == d.T_obs || throw(ArgumentError(
        "mask length ($(length(mask))) must match T_obs ($(d.T_obs))"))
    keeprows(d, findall(mask))
end

function keeprows(d::TimeSeriesData{T}, idx::AbstractVector{<:Integer}) where {T}
    isempty(idx) && throw(ArgumentError("No rows selected — empty result"))
    all(i -> 1 <= i <= d.T_obs, idx) || throw(BoundsError(d, idx))
    new_dates = isempty(d.dates) ? nothing : d.dates[idx]
    TimeSeriesData(d.data[idx, :];
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=copy(d.tcode),
                   time_index=d.time_index[idx],
                   desc=desc(d),
                   vardesc=copy(d.vardesc),
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

function keeprows(d::PanelData{T}, mask::AbstractVector{Bool}) where {T}
    length(mask) == d.T_obs || throw(ArgumentError(
        "mask length ($(length(mask))) must match T_obs ($(d.T_obs))"))
    keeprows(d, findall(mask))
end

function keeprows(d::PanelData{T}, idx::AbstractVector{<:Integer}) where {T}
    isempty(idx) && throw(ArgumentError("No rows selected — empty result"))
    all(i -> 1 <= i <= d.T_obs, idx) || throw(BoundsError(d, idx))
    old_gid = d.group_id[idx]
    new_tid = d.time_id[idx]
    new_cid = d.cohort_id === nothing ? nothing : d.cohort_id[idx]
    new_tl = d.time_labels === nothing ? nothing : d.time_labels[idx]
    kept_orig_groups = sort(unique(old_gid))
    gid_map = Dict{Int,Int}(g => k for (k, g) in enumerate(kept_orig_groups))
    new_gid = Int[gid_map[g] for g in old_gid]
    new_gnames = String[1 <= g <= length(d.group_names) ? d.group_names[g] : string(g)
                        for g in kept_orig_groups]
    n_groups_new = length(kept_orig_groups)
    balanced = _panel_is_balanced(new_gid, new_tid, n_groups_new)
    PanelData{T}(d.data[idx, :], copy(d.varnames), d.frequency, copy(d.tcode),
                  new_gid, new_tid, new_cid, new_gnames,
                  n_groups_new, d.n_vars, length(idx), balanced,
                  d.desc, copy(d.vardesc), copy(d.source_refs), new_tl)
end

function keeprows(d::CrossSectionData{T}, mask::AbstractVector{Bool}) where {T}
    length(mask) == d.N_obs || throw(ArgumentError(
        "mask length ($(length(mask))) must match N_obs ($(d.N_obs))"))
    keeprows(d, findall(mask))
end

function keeprows(d::CrossSectionData{T}, idx::AbstractVector{<:Integer}) where {T}
    isempty(idx) && throw(ArgumentError("No rows selected — empty result"))
    all(i -> 1 <= i <= d.N_obs, idx) || throw(BoundsError(d, idx))
    new_lbls = isempty(d.obs_labels) ? String[] : d.obs_labels[idx]
    new_w = d.weights === nothing ? nothing : d.weights[idx]
    CrossSectionData(d.data[idx, :];
                     varnames=copy(d.varnames),
                     obs_id=d.obs_id[idx],
                     obs_labels=new_lbls,
                     weights=new_w,
                     desc=desc(d),
                     vardesc=copy(d.vardesc),
                     source_refs=copy(d.source_refs))
end

# =============================================================================
# validate_for_model
# =============================================================================

"""
    validate_for_model(d::AbstractMacroData, model_type::Symbol)

Check that `d` is compatible with the specified model type. Throws
[`DataValidationError`](@ref) when data dimensions or container kind do not
match the model's requirements, and `ArgumentError` when `model_type` is unknown.

# Model categories
- **Multivariate time series** (`n_vars ≥ 2`): `:var`, `:vecm`, `:bvar`, `:favar`,
  `:tvp_var`, `:qvar`, `:factors`, `:dynamic_factors`, `:gdfm`, `:fhlz`, `:nowcast`,
  `:svar`, `:dsge`, `:bayesian_dsge`, `:dsge_var`, `:johansen`, `:granger`
- **Univariate time series** (`n_vars == 1`): `:arima`, `:ar`, `:ma`, `:arma`, `:sarima`,
  `:arch`, `:garch`, `:egarch`, `:gjr_garch`, `:sv`, `:hp_filter`, `:hamilton_filter`,
  `:beveridge_nelson`, `:baxter_king`, `:boosted_hp`, `:bk_filter`, `:bn_filter`,
  `:adf`, `:kpss`, `:pp`, `:za`, `:ngperron`, `:fourier_adf`, `:fourier_kpss`,
  `:gls_adf`, `:ers`, `:lm_unitroot`, `:star`, `:threshold`, `:markov_switching`,
  `:gar`, `:spectral`
- **Panel models** (`PanelData` required): `:xtreg`, `:xtlogit`, `:xtprobit`, `:xtiv`,
  `:xtgmm`, `:xtabond`, `:pvar`, `:did`, `:lpdid`, `:pmg`, `:panel_coint`, `:pedroni`,
  `:westerlund`, `:kao`, `:fisher_johansen`, `:panic`, `:pesaran_cips`, `:moon_perron`,
  `:dh_causality`
- **Cross-sectional / regression models** (`n_vars ≥ 2`): `:ols`, `:reg`, `:wls`, `:iv`,
  `:logit`, `:probit`, `:ologit`, `:oprobit`, `:mlogit`, `:poisson`, `:negbin`, `:tobit`,
  `:heckman`, `:qreg`, `:robust_reg`, `:rdd`, `:sur`, `:sls3`, `:nonparametric`
- **Flexible models** (any dimensionality): `:lp`, `:lp_iv`, `:smooth_lp`, `:state_lp`,
  `:propensity_lp`, `:local_projection`, `:gmm`, `:ardl`, `:midas`, `:cointreg`

# Examples
```julia
d = TimeSeriesData(randn(100, 3))
validate_for_model(d, :var)    # OK
validate_for_model(d, :arima)  # throws DataValidationError
```
"""
function validate_for_model(d::AbstractMacroData, model_type::Symbol)
    n = nvars(d)

    multivariate = (
        :var, :vecm, :bvar, :favar, :tvp_var, :qvar, :factors, :dynamic_factors,
        :gdfm, :fhlz, :nowcast, :svar, :dsge, :bayesian_dsge, :dsge_var,
        :johansen, :granger,
    )
    univariate = (
        :arima, :ar, :ma, :arma, :sarima, :arch, :garch, :egarch, :gjr_garch, :sv,
        :hp_filter, :hamilton_filter, :beveridge_nelson, :baxter_king, :boosted_hp,
        :bk_filter, :bn_filter, :adf, :kpss, :pp, :za, :ngperron,
        :fourier_adf, :fourier_kpss, :gls_adf, :ers, :lm_unitroot,
        :star, :threshold, :markov_switching, :gar, :spectral,
    )
    panel = (
        :xtreg, :xtlogit, :xtprobit, :xtiv, :xtgmm, :xtabond, :pvar, :did, :lpdid,
        :pmg, :panel_coint, :pedroni, :westerlund, :kao, :fisher_johansen,
        :panic, :pesaran_cips, :moon_perron, :dh_causality,
    )
    regression = (
        :ols, :reg, :wls, :iv, :logit, :probit, :ologit, :oprobit, :mlogit,
        :poisson, :negbin, :tobit, :heckman, :qreg, :robust_reg, :rdd,
        :sur, :sls3, :nonparametric,
    )
    flexible = (
        :lp, :lp_iv, :smooth_lp, :state_lp, :propensity_lp, :local_projection,
        :gmm, :ardl, :midas, :cointreg,
    )

    if model_type ∈ multivariate
        n < 2 && throw(DataValidationError(
            "Model :$model_type requires multivariate data (n_vars ≥ 2), got n_vars=$n"))
    elseif model_type ∈ univariate
        n != 1 && throw(DataValidationError(
            "Model :$model_type requires univariate data (n_vars == 1), got n_vars=$n"))
    elseif model_type ∈ panel
        d isa PanelData || throw(DataValidationError(
            "Model :$model_type requires PanelData, got $(typeof(d))"))
    elseif model_type ∈ regression
        n < 2 && throw(DataValidationError(
            "Model :$model_type requires at least 2 variables (outcome + regressor), got n_vars=$n"))
    elseif model_type ∉ flexible
        throw(ArgumentError("Unknown model type :$model_type"))
    end

    nothing
end
