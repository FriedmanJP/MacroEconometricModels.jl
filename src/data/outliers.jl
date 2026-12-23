# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Outlier screening, cleaning, winsorization, and trimming across
`TimeSeriesData`, `PanelData`, and `CrossSectionData` (#1119).
"""

# =============================================================================
# Internal Helpers
# =============================================================================

function _outlier_col_indices(d::AbstractMacroData, vars)::Vector{Int}
    vars === nothing && return collect(1:d.n_vars)
    if vars isa Colon
        return collect(1:d.n_vars)
    elseif vars isa Union{Integer,Symbol,AbstractString}
        return Int[_resolve_col_index(d, vars)]
    end
    return collect(Int, _resolve_col_indices(d, vars))
end

function _outlier_resolve_weights(d::AbstractMacroData, weights, ::Type{T}) where {T<:AbstractFloat}
    n = nobs(d)
    raw = if weights !== nothing
        weights
    elseif d isa CrossSectionData && d.weights !== nothing
        return d.weights
    else
        return nothing
    end
    length(raw) == n || throw(ArgumentError(
        "weights length ($(length(raw))) must match number of observations ($n)"))
    wv = Vector{T}(undef, n)
    @inbounds for i in 1:n
        v = T(raw[i])
        (isfinite(v) && v >= zero(T)) ||
            throw(DataValidationError("weights must be finite and non-negative"))
        wv[i] = v
    end
    sum(wv) > zero(T) ||
        throw(DataValidationError("weights must have strictly positive sum"))
    return wv
end

function _outlier_slices(d::AbstractMacroData, by_group::Bool, by_time::Bool)::Vector{Vector{Int}}
    n = nobs(d)
    if !(by_group || by_time)
        return [collect(1:n)]
    end
    if !(d isa PanelData)
        by_group && throw(ArgumentError("by_group=true requires PanelData, got $(typeof(d))"))
        throw(ArgumentError("by_time=true requires PanelData, got $(typeof(d))"))
    end
    if by_group && by_time
        bucket = Dict{Tuple{Int,Int},Vector{Int}}()
        keys_ord = Tuple{Int,Int}[]
        @inbounds for i in 1:d.T_obs
            k = (d.group_id[i], d.time_id[i])
            if haskey(bucket, k)
                push!(bucket[k], i)
            else
                bucket[k] = Int[i]
                push!(keys_ord, k)
            end
        end
        sort!(keys_ord)
        return Vector{Int}[bucket[k] for k in keys_ord]
    elseif by_group
        bucket = Dict{Int,Vector{Int}}()
        keys_ord = Int[]
        @inbounds for i in 1:d.T_obs
            k = d.group_id[i]
            if haskey(bucket, k)
                push!(bucket[k], i)
            else
                bucket[k] = Int[i]
                push!(keys_ord, k)
            end
        end
        sort!(keys_ord)
        return Vector{Int}[bucket[k] for k in keys_ord]
    else
        bucket = Dict{Int,Vector{Int}}()
        keys_ord = Int[]
        @inbounds for i in 1:d.T_obs
            k = d.time_id[i]
            if haskey(bucket, k)
                push!(bucket[k], i)
            else
                bucket[k] = Int[i]
                push!(keys_ord, k)
            end
        end
        sort!(keys_ord)
        return Vector{Int}[bucket[k] for k in keys_ord]
    end
end

function _local_median_slices(d::AbstractMacroData)::Vector{Vector{Int}}
    if d isa PanelData
        slices = Vector{Vector{Int}}()
        for g in 1:d.n_groups
            gidx = findall(==(g), d.group_id)
            isempty(gidx) && continue
            perm = sortperm(@view d.time_id[gidx])
            push!(slices, gidx[perm])
        end
        return slices
    else
        return [collect(1:nobs(d))]
    end
end

"""
Compute `(lower, upper, active)` screening thresholds for finite observations `fv`.
Guards degenerate zero-IQR, zero-MAD, and zero-SD tie regimes by disabling screening
(`active = false`, `(-Inf, Inf)`) instead of dividing by zero or flagging finite ties.
"""
function _outlier_bounds(fv::AbstractVector{T}, method::Symbol, thresh::T)::Tuple{T,T,Bool} where {T<:AbstractFloat}
    length(fv) < 3 && return (T(-Inf), T(Inf), false)
    if method == :iqr
        q25 = T(Statistics.quantile(fv, 0.25))
        q50 = T(Statistics.median(fv))
        q75 = T(Statistics.quantile(fv, 0.75))
        iqr = q75 - q25
        if !isfinite(iqr) || iqr <= eps(T) * max(one(T), abs(q50))
            return (T(-Inf), T(Inf), false)
        end
        return (q50 - thresh * iqr, q50 + thresh * iqr, true)
    elseif method == :mad
        med = T(Statistics.median(fv))
        abs_dev = Vector{T}(undef, length(fv))
        @inbounds for i in eachindex(fv)
            abs_dev[i] = abs(fv[i] - med)
        end
        mad_s = T(1.4826) * T(Statistics.median(abs_dev))
        if !isfinite(mad_s) || mad_s <= eps(T) * max(one(T), abs(med))
            return (T(-Inf), T(Inf), false)
        end
        return (med - thresh * mad_s, med + thresh * mad_s, true)
    else # :zscore
        mu = T(Statistics.mean(fv))
        sd = T(Statistics.std(fv))
        if !isfinite(sd) || sd <= eps(T) * max(one(T), abs(mu))
            return (T(-Inf), T(Inf), false)
        end
        return (mu - thresh * sd, mu + thresh * sd, true)
    end
end

"""
Weighted midpoint-CDF empirical quantile (`Q(p) = -Q_{-x}(1 - p)`, scale-invariant in `w`).
Excludes non-finite values and non-positive weights.
"""
function _weighted_quantile_pair(vals::Vector{T}, w::Vector{T},
                                 p_lo::Float64, p_hi::Float64)::Tuple{T,T,Bool} where {T<:AbstractFloat}
    n = length(vals)
    n == 0 && return (T(NaN), T(NaN), false)
    perm = sortperm(vals)
    vs = Vector{T}(undef, n)
    ws = Vector{Float64}(undef, n)
    total_w = 0.0
    @inbounds for k in 1:n
        idx = perm[k]
        vs[k] = vals[idx]
        wk = Float64(w[idx])
        ws[k] = wk
        total_w += wk
    end
    total_w <= 0.0 && return (T(NaN), T(NaN), false)
    if n == 1
        return (vs[1], vs[1], true)
    end
    # Midpoint CDF probabilities q_k = (cumw_k - 0.5 * w_k) / total_w
    qs = Vector{Float64}(undef, n)
    cw = 0.0
    @inbounds for k in 1:n
        cw += ws[k]
        qs[k] = (cw - 0.5 * ws[k]) / total_w
    end

    @inline function _interp_q(p::Float64)::T
        p <= qs[1] && return vs[1]
        p >= qs[n] && return vs[n]
        hi_idx = searchsortedfirst(qs, p)
        lo_idx = hi_idx - 1
        denom = qs[hi_idx] - qs[lo_idx]
        denom <= 0.0 && return vs[hi_idx]
        frac = T((p - qs[lo_idx]) / denom)
        return vs[lo_idx] + frac * (vs[hi_idx] - vs[lo_idx])
    end

    return (_interp_q(p_lo), _interp_q(p_hi), true)
end

function _slice_quantile_pair(mat::Matrix{T}, idx::Vector{Int}, j::Int,
                              w::Union{Nothing,Vector{T}},
                              p_lo::Float64, p_hi::Float64)::Tuple{T,T,Bool} where {T<:AbstractFloat}
    if w === nothing
        fv = T[]
        sizehint!(fv, length(idx))
        @inbounds for i in idx
            v = mat[i, j]
            isfinite(v) && push!(fv, v)
        end
        isempty(fv) && return (T(NaN), T(NaN), false)
        lo = T(Statistics.quantile(fv, p_lo))
        hi = T(Statistics.quantile(fv, p_hi))
        return (lo, hi, true)
    else
        fv = T[]
        fw = T[]
        sizehint!(fv, length(idx))
        sizehint!(fw, length(idx))
        @inbounds for i in idx
            v = mat[i, j]
            wi = w[i]
            if isfinite(v) && wi > zero(T)
                push!(fv, v)
                push!(fw, wi)
            end
        end
        return _weighted_quantile_pair(fv, fw, p_lo, p_hi)
    end
end

function _rebuild_with_matrix(d::TimeSeriesData{T}, mat::Matrix{T}) where {T}
    new_dates = isempty(d.dates) ? nothing : copy(d.dates)
    return TimeSeriesData(mat;
        varnames=copy(d.varnames),
        frequency=d.frequency,
        tcode=copy(d.tcode),
        time_index=copy(d.time_index),
        desc=d.desc,
        vardesc=copy(d.vardesc),
        source_refs=copy(d.source_refs),
        dates=new_dates)
end

function _rebuild_with_matrix(d::PanelData{T}, mat::Matrix{T}) where {T}
    new_cid = d.cohort_id === nothing ? nothing : copy(d.cohort_id)
    new_tl = d.time_labels === nothing ? nothing : copy(d.time_labels)
    return PanelData{T}(mat, copy(d.varnames), d.frequency, copy(d.tcode),
        copy(d.group_id), copy(d.time_id), new_cid, copy(d.group_names),
        d.n_groups, d.n_vars, d.T_obs, d.balanced,
        d.desc, copy(d.vardesc), copy(d.source_refs), new_tl)
end

function _rebuild_with_matrix(d::CrossSectionData{T}, mat::Matrix{T}) where {T}
    new_w = d.weights === nothing ? nothing : copy(d.weights)
    return CrossSectionData{T}(mat, copy(d.varnames), copy(d.obs_id),
        d.N_obs, d.n_vars, d.desc, copy(d.vardesc), copy(d.source_refs),
        copy(d.obs_labels), new_w)
end

# =============================================================================
# Display, report & Tables.jl conformance for OutlierDiagnostic
# =============================================================================

function report(io::IO, od::OutlierDiagnostic{T}) where {T}
    println(io, "Outlier Diagnostic — method=:$(od.method), threshold=$(_fmt(od.threshold)), n_obs=$(od.n_obs)")
    n_tot = sum(od.n_outliers)
    n_v = length(od.varnames)
    println(io, "  Total flagged cells: $n_tot")
    if n_v == 0
        return nothing
    end
    tbl = Matrix{Any}(undef, n_v, 5)
    for j in 1:n_v
        tbl[j, 1] = od.varnames[j]
        tbl[j, 2] = od.n_outliers[j]
        tbl[j, 3] = _fmt_pct(od.pct_outliers[j] / T(100))
        tbl[j, 4] = _fmt(od.lower_bounds[j])
        tbl[j, 5] = _fmt(od.upper_bounds[j])
    end
    _pretty_table(io, tbl;
        column_labels = ["Variable", "Flagged", "Pct", "Lower", "Upper"],
        alignment = [:l, :r, :r, :r, :r])
    return nothing
end

report(od::OutlierDiagnostic) = report(stdout, od)
Base.show(io::IO, od::OutlierDiagnostic) = report(io, od)
Base.show(io::IO, ::MIME"text/plain", od::OutlierDiagnostic) = report(io, od)

Tables.istable(::Type{<:OutlierDiagnostic}) = true
Tables.columnaccess(::Type{<:OutlierDiagnostic}) = true
Tables.rowaccess(::Type{<:OutlierDiagnostic}) = true

function Tables.schema(od::OutlierDiagnostic{T}) where {T}
    return Tables.Schema(
        (:variable, :n_outliers, :pct_outliers, :lower_bound, :upper_bound),
        (String, Int, T, T, T),
    )
end

function Tables.columns(od::OutlierDiagnostic)
    return (
        variable = copy(od.varnames),
        n_outliers = copy(od.n_outliers),
        pct_outliers = copy(od.pct_outliers),
        lower_bound = copy(od.lower_bounds),
        upper_bound = copy(od.upper_bounds),
    )
end

Tables.rows(od::OutlierDiagnostic) = Tables.rows(Tables.columns(od))

# =============================================================================
# detect_outliers
# =============================================================================

"""
    detect_outliers(d::AbstractMacroData; method=:iqr, threshold=10.0, skip_binary=true,
                    by_group=false, by_time=false, vars=nothing) -> OutlierDiagnostic

Screen observations for extreme values using the McCracken–Ng interquartile-range
rule (`:iqr`, with zero-IQR tie protection), scaled median absolute deviation
(`:mad`, `1.4826 × MAD`), or sample z-score (`:zscore`).

# Arguments
- `d::AbstractMacroData`: input `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.

# Keyword Arguments
- `method::Symbol=:iqr`: screening criterion (`:iqr`, `:mad`, or `:zscore`).
- `threshold::Real=10.0`: positive dispersion multiplier cutoff (default `10.0` for McCracken–Ng `10 × IQR`).
- `skip_binary::Bool=true`: when `true`, skip columns whose finite entries lie solely in `{0, 1}`.
- `by_group::Bool=false`: compute thresholds separately within each entity (`PanelData` only).
- `by_time::Bool=false`: compute thresholds separately within each time period (`PanelData` only).
- `vars=nothing`: subset of variables to screen (default: all variables).

# Returns
- `OutlierDiagnostic{T}`: per-variable counts, percentages (`0..100`), screening bounds, and cell-level `BitMatrix` mask (`true` at flagged finite entries).

# Throws
- `ArgumentError`: if `method` is invalid, `threshold <= 0` or non-finite, or `by_group`/`by_time` is requested on non-`PanelData`.

# Examples
```julia
d = TimeSeriesData(vcat(collect(1.0:20.0), [500.0]))
od = detect_outliers(d; method=:iqr, threshold=10.0)
od.n_outliers
```

# References
McCracken, Michael W., and Serena Ng. 2016. "FRED-MD: A Monthly Database for Macroeconomic Research." *Journal of Business & Economic Statistics* 34 (4): 574–589.
"""
function detect_outliers(d::AbstractMacroData;
                         method::Symbol=:iqr,
                         threshold::Real=10.0,
                         skip_binary::Bool=true,
                         by_group::Bool=false,
                         by_time::Bool=false,
                         vars=nothing)
    method ∈ (:iqr, :mad, :zscore) ||
        throw(ArgumentError("method must be :iqr, :mad, or :zscore, got :$method"))
    (isfinite(threshold) && threshold > 0) ||
        throw(ArgumentError("threshold must be finite and strictly positive, got $threshold"))

    mat = d.data
    T = eltype(mat)
    thresh = T(threshold)
    n_obs, n_vars = size(mat)
    cidx = _outlier_col_indices(d, vars)
    slices = _outlier_slices(d, by_group, by_time)

    mask = falses(n_obs, n_vars)
    n_out = zeros(Int, n_vars)
    pct_out = zeros(T, n_vars)
    lo_b = fill(T(-Inf), n_vars)
    hi_b = fill(T(Inf), n_vars)

    for j in cidx
        col = @view mat[:, j]
        if skip_binary && _is_binary_col(col)
            continue
        end
        active_los = T[]
        active_his = T[]
        for idx in slices
            fv = T[]
            sizehint!(fv, length(idx))
            @inbounds for i in idx
                v = col[i]
                isfinite(v) && push!(fv, v)
            end
            lo, hi, active = _outlier_bounds(fv, method, thresh)
            active || continue
            push!(active_los, lo)
            push!(active_his, hi)
            @inbounds for i in idx
                v = col[i]
                if isfinite(v) && (v < lo || v > hi)
                    mask[i, j] = true
                    n_out[j] += 1
                end
            end
        end
        if !isempty(active_los)
            lo_b[j] = T(Statistics.median(active_los))
            hi_b[j] = T(Statistics.median(active_his))
        end
        n_fin = count(isfinite, col)
        pct_out[j] = n_fin == 0 ? zero(T) : T(100) * T(n_out[j]) / T(n_fin)
    end

    return OutlierDiagnostic{T}(copy(d.varnames), method, thresh, n_out, pct_out,
                                lo_b, hi_b, mask, n_obs)
end

# =============================================================================
# clean_outliers
# =============================================================================

"""
    clean_outliers(d::AbstractMacroData; method=:iqr, threshold=10.0, action=:nan,
                   window=5, skip_binary=true, by_group=false, by_time=false, vars=nothing)

Detect outliers via [`detect_outliers`](@ref) and replace flagged finite cells
without modifying the original container.

# Arguments
- `d::AbstractMacroData`: input `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.

# Keyword Arguments
- `method::Symbol=:iqr`: screening rule (`:iqr`, `:mad`, or `:zscore`).
- `threshold::Real=10.0`: positive dispersion multiplier cutoff.
- `action::Symbol=:nan`: replacement rule — `:nan` (mask to `NaN`), `:clip` (clamp to screening bounds), `:median` (replace with slice median), or `:local_median` (replace with median of non-flagged finite neighbors within `±max(1, window ÷ 2)` inside each series/panel entity).
- `window::Int=5`: positive window span for `action=:local_median`.
- `skip_binary::Bool=true`: skip `{0, 1}` indicator columns when `true`.
- `by_group::Bool=false`: compute thresholds separately per entity (`PanelData` only).
- `by_time::Bool=false`: compute thresholds separately per period (`PanelData` only).
- `vars=nothing`: subset of variables to clean (default: all variables).

# Returns
- Cleaned container of the same concrete type as `d` preserving all metadata.

# Throws
- `ArgumentError`: if `action`, `method`, `threshold`, or `window` is invalid, or if `by_group`/`by_time` is used on non-`PanelData`.

# Examples
```julia
d = TimeSeriesData(vcat(collect(1.0:20.0), [500.0]))
d_clean = clean_outliers(d; method=:iqr, threshold=10.0, action=:nan)
```
"""
function clean_outliers(d::AbstractMacroData;
                        method::Symbol=:iqr,
                        threshold::Real=10.0,
                        action::Symbol=:nan,
                        window::Int=5,
                        skip_binary::Bool=true,
                        by_group::Bool=false,
                        by_time::Bool=false,
                        vars=nothing)
    action ∈ (:nan, :clip, :median, :local_median) ||
        throw(ArgumentError("action must be :nan, :clip, :median, or :local_median, got :$action"))
    window >= 1 || throw(ArgumentError("window must be >= 1, got $window"))

    od = detect_outliers(d; method=method, threshold=threshold,
                         skip_binary=skip_binary, by_group=by_group,
                         by_time=by_time, vars=vars)
    orig = d.data
    mat = copy(orig)
    T = eltype(mat)
    thresh = T(threshold)
    cidx = _outlier_col_indices(d, vars)

    if action == :nan
        for j in cidx
            @inbounds for i in 1:size(mat, 1)
                od.mask[i, j] && (mat[i, j] = T(NaN))
            end
        end
    elseif action == :clip || action == :median
        slices = _outlier_slices(d, by_group, by_time)
        for j in cidx
            for idx in slices
                any(i -> od.mask[i, j], idx) || continue
                fv = T[]
                sizehint!(fv, length(idx))
                @inbounds for i in idx
                    v = orig[i, j]
                    isfinite(v) && push!(fv, v)
                end
                if action == :clip
                    lo, hi, active = _outlier_bounds(fv, method, thresh)
                    active || continue
                    @inbounds for i in idx
                        od.mask[i, j] && (mat[i, j] = clamp(orig[i, j], lo, hi))
                    end
                else
                    med = T(Statistics.median(fv))
                    @inbounds for i in idx
                        od.mask[i, j] && (mat[i, j] = med)
                    end
                end
            end
        end
    else # :local_median (always entity-isolated on PanelData)
        loc_slices = _local_median_slices(d)
        half = max(1, window ÷ 2)
        for j in cidx
            for sidx in loc_slices
                m = length(sidx)
                any(i -> od.mask[i, j], sidx) || continue
                for pos in 1:m
                    row = sidx[pos]
                    od.mask[row, j] || continue
                    lo_p = max(1, pos - half)
                    hi_p = min(m, pos + half)
                    nb = T[]
                    @inbounds for k in lo_p:hi_p
                        rk = sidx[k]
                        vk = orig[rk, j]
                        if !od.mask[rk, j] && isfinite(vk)
                            push!(nb, vk)
                        end
                    end
                    if isempty(nb)
                        @inbounds for k in 1:m
                            rk = sidx[k]
                            vk = orig[rk, j]
                            if !od.mask[rk, j] && isfinite(vk)
                                push!(nb, vk)
                            end
                        end
                    end
                    if isempty(nb)
                        @inbounds for k in 1:m
                            vk = orig[sidx[k], j]
                            isfinite(vk) && push!(nb, vk)
                        end
                    end
                    isempty(nb) || (mat[row, j] = T(Statistics.median(nb)))
                end
            end
        end
    end

    return _rebuild_with_matrix(d, mat)
end

# =============================================================================
# winsorize_data & trim_data
# =============================================================================

"""
    winsorize_data(d::AbstractMacroData; limits=(0.01, 0.99), by_group=false,
                   by_time=false, weights=nothing, skip_binary=true, vars=nothing)

Clamp finite values outside empirical (or survey-weighted) quantile cutoffs
`limits = (p_low, p_high)` to the boundary quantiles without mutating `d`.

# Arguments
- `d::AbstractMacroData`: input `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.

# Keyword Arguments
- `limits::Tuple{Real,Real}=(0.01, 0.99)`: lower and upper tail probabilities with `0 <= p_low < p_high <= 1`.
- `by_group::Bool=false`: compute quantiles within each entity (`PanelData` only).
- `by_time::Bool=false`: compute quantiles within each period (`PanelData` only).
- `weights=nothing`: optional non-negative observation weights (defaults to `d.weights` on `CrossSectionData` when present).
- `skip_binary::Bool=true`: skip `{0, 1}` indicator columns when `true`.
- `vars=nothing`: subset of variables to winsorize (default: all variables).

# Returns
- Winsorized container of the same concrete type as `d` preserving all metadata.

# Throws
- `ArgumentError`: if `limits` is invalid or `by_group`/`by_time` is used on non-`PanelData`.
- `DataValidationError`: if `weights` contains non-finite, negative, or zero-sum entries.

# Examples
```julia
d = CrossSectionData(reshape(vcat(collect(1.0:99.0), [1000.0]), :, 1))
dw = winsorize_data(d; limits=(0.05, 0.95))
```
"""
function winsorize_data(d::AbstractMacroData;
                        limits::Tuple{Real,Real}=(0.01, 0.99),
                        by_group::Bool=false,
                        by_time::Bool=false,
                        weights=nothing,
                        skip_binary::Bool=true,
                        vars=nothing)
    p_lo, p_hi = Float64(limits[1]), Float64(limits[2])
    (isfinite(p_lo) && isfinite(p_hi) && 0.0 <= p_lo < p_hi <= 1.0) ||
        throw(ArgumentError("limits must satisfy 0 <= low < high <= 1, got $limits"))

    mat = copy(d.data)
    T = eltype(mat)
    w = _outlier_resolve_weights(d, weights, T)
    cidx = _outlier_col_indices(d, vars)
    slices = _outlier_slices(d, by_group, by_time)

    for j in cidx
        if skip_binary && _is_binary_col(@view(mat[:, j]))
            continue
        end
        for idx in slices
            lo, hi, ok = _slice_quantile_pair(mat, idx, j, w, p_lo, p_hi)
            ok || continue
            @inbounds for i in idx
                v = mat[i, j]
                isfinite(v) && (mat[i, j] = clamp(v, lo, hi))
            end
        end
    end

    return _rebuild_with_matrix(d, mat)
end

"""
    trim_data(d::AbstractMacroData; limits=(0.01, 0.99), by_group=false,
              by_time=false, weights=nothing, skip_binary=true, vars=nothing, drop_rows=false)

Mask finite values strictly outside empirical (or survey-weighted) quantile
cutoffs `limits = (p_low, p_high)` to `NaN` (or drop affected rows when
`drop_rows=true`) without mutating `d`.

# Arguments
- `d::AbstractMacroData`: input `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.

# Keyword Arguments
- `limits::Tuple{Real,Real}=(0.01, 0.99)`: lower and upper tail probabilities with `0 <= p_low < p_high <= 1`.
- `by_group::Bool=false`: compute quantiles within each entity (`PanelData` only).
- `by_time::Bool=false`: compute quantiles within each period (`PanelData` only).
- `weights=nothing`: optional non-negative observation weights (defaults to `d.weights` on `CrossSectionData` when present).
- `skip_binary::Bool=true`: skip `{0, 1}` indicator columns when `true`.
- `vars=nothing`: subset of variables to trim (default: all variables).
- `drop_rows::Bool=false`: when `false`, replace out-of-bounds values with `NaN` (preserving calendar rows); when `true`, drop rows containing any trimmed value via [`keeprows`](@ref).

# Returns
- Trimmed container of the same concrete type as `d` preserving all metadata.

# Throws
- `ArgumentError`: if `limits` is invalid or `by_group`/`by_time` is used on non-`PanelData`.
- `DataValidationError`: if `weights` is invalid or if `drop_rows=true` removes every row.

# Examples
```julia
d = CrossSectionData(reshape(vcat(collect(1.0:99.0), [1000.0]), :, 1))
dt = trim_data(d; limits=(0.05, 0.95), drop_rows=true)
```
"""
function trim_data(d::AbstractMacroData;
                   limits::Tuple{Real,Real}=(0.01, 0.99),
                   by_group::Bool=false,
                   by_time::Bool=false,
                   weights=nothing,
                   skip_binary::Bool=true,
                   vars=nothing,
                   drop_rows::Bool=false)
    p_lo, p_hi = Float64(limits[1]), Float64(limits[2])
    (isfinite(p_lo) && isfinite(p_hi) && 0.0 <= p_lo < p_hi <= 1.0) ||
        throw(ArgumentError("limits must satisfy 0 <= low < high <= 1, got $limits"))

    mat = copy(d.data)
    T = eltype(mat)
    w = _outlier_resolve_weights(d, weights, T)
    cidx = _outlier_col_indices(d, vars)
    slices = _outlier_slices(d, by_group, by_time)
    trimmed_row = falses(size(mat, 1))

    for j in cidx
        if skip_binary && _is_binary_col(@view(mat[:, j]))
            continue
        end
        for idx in slices
            lo, hi, ok = _slice_quantile_pair(mat, idx, j, w, p_lo, p_hi)
            ok || continue
            @inbounds for i in idx
                v = mat[i, j]
                if isfinite(v) && (v < lo || v > hi)
                    mat[i, j] = T(NaN)
                    trimmed_row[i] = true
                end
            end
        end
    end

    if drop_rows
        keep = .!trimmed_row
        any(keep) || throw(DataValidationError("All rows removed by trim_data(drop_rows=true)"))
        return keeprows(d, keep)
    end
    return _rebuild_with_matrix(d, mat)
end
