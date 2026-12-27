# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Apply time series filters (HP, Hamilton, BN, BK, Boosted HP) to variables in
`TimeSeriesData` and `PanelData` containers.

Provides `apply_filter` which applies filters per-variable, extracts trend or
cycle components, aligns output to a common valid range, and preserves metadata.
"""

# =============================================================================
# Polynomial / Linear Detrend Filter Helper (#1119)
# =============================================================================

struct _PolynomialFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    degree::Int
    coefs::Vector{T}
    T_obs::Int
end

trend(r::_PolynomialFilterResult) = r.trend
cycle(r::_PolynomialFilterResult) = r.cycle

function _filter_polynomial(y::AbstractVector{T}; degree::Int=1,
                            breaks=nothing) where {T<:AbstractFloat}
    degree >= 0 || throw(ArgumentError("degree must be >= 0, got $degree"))
    n = length(y)
    n >= 1 || throw(DataValidationError("Input series must be non-empty"))
    t_vals = collect(1:n)
    brk = _resolve_break_positions(breaks, t_vals, nothing, Other)
    tr_vec, cyc_vec, coefs, _ = _fit_poly_trend(y, degree; breaks=brk, t_vals=t_vals)
    return _PolynomialFilterResult{T}(tr_vec, cyc_vec, degree, coefs, n)
end

_filter_polynomial(y::AbstractVector{<:Real}; kwargs...) = _filter_polynomial(Float64.(y); kwargs...)
_filter_linear(y::AbstractVector; breaks=nothing) = _filter_polynomial(y; degree=1, breaks=breaks)

# =============================================================================
# Filter symbol → function mapping
# =============================================================================

const _FILTER_MAP = Dict{Symbol, Function}(
    :hp               => filter_hp,
    :hamilton         => filter_hamilton,
    :beveridge_nelson => filter_beveridge_nelson,
    :baxter_king      => filter_baxter_king,
    :boosted_hp       => filter_boosted_hp,
    :x13              => filter_x13,
    :bandpass         => filter_bandpass,
    :polynomial       => _filter_polynomial,
    :linear           => _filter_linear,
)

# =============================================================================
# Valid range helpers — determine which indices into the original series are valid
# =============================================================================

_filter_valid_range(r::HPFilterResult)              = 1:r.T_obs
_filter_valid_range(r::HamiltonFilterResult)        = r.valid_range
_filter_valid_range(r::BeveridgeNelsonFilterResult) = 1:r.T_obs
_filter_valid_range(r::BaxterKingFilterResult)      = r.valid_range
_filter_valid_range(r::BoostedHPFilterResult)       = 1:r.T_obs
_filter_valid_range(r::X13FilterResult)             = 1:r.T_obs
_filter_valid_range(r::BandpassFilterResult)        = 1:r.T_obs
_filter_valid_range(r::_PolynomialFilterResult)     = 1:r.T_obs

# =============================================================================
# Extract component from a filter result
# =============================================================================

function _extract_component(r::AbstractFilterResult, component::Symbol)
    if component == :cycle
        return cycle(r)
    elseif component == :trend
        return trend(r)
    elseif component == :adjusted && r isa X13FilterResult
        return adjusted(r)
    elseif component == :seasonal && r isa X13FilterResult
        return seasonal(r)
    else
        allowed = r isa X13FilterResult ? ":cycle, :trend, :adjusted, or :seasonal" : ":cycle or :trend"
        throw(ArgumentError("component must be $allowed, got :$component"))
    end
end

# =============================================================================
# Parse a single filter specification
# =============================================================================

"""
    _parse_filter_spec(spec, component::Symbol) -> (filter_or_result_or_nothing, component_sym)

Parse a single element of the filter specification vector.

- `spec::Symbol` → look up in `_FILTER_MAP`, use `component`
- `spec::AbstractFilterResult` → use directly with `component`
- `spec::Tuple{<:Any, Symbol}` → parse first element, use second as component
- `spec::Nothing` → pass-through (no filtering)
"""
function _parse_filter_spec(spec::Symbol, component::Symbol)
    haskey(_FILTER_MAP, spec) || throw(ArgumentError(
        "Unknown filter symbol :$spec. Available: $(collect(keys(_FILTER_MAP)))"))
    return (_FILTER_MAP[spec], component)
end

function _parse_filter_spec(spec::AbstractFilterResult, component::Symbol)
    return (spec, component)
end

function _parse_filter_spec(spec::Tuple, component::Symbol)
    length(spec) == 2 || throw(ArgumentError(
        "Tuple filter spec must have 2 elements (filter, component), got $(length(spec))"))
    filter_part, comp_part = spec
    comp_part isa Symbol || throw(ArgumentError(
        "Second element of tuple must be a Symbol (:cycle or :trend), got $(typeof(comp_part))"))
    parsed_filter, _ = _parse_filter_spec(filter_part, comp_part)
    return (parsed_filter, comp_part)
end

function _parse_filter_spec(spec::Nothing, component::Symbol)
    return (nothing, :none)
end

# =============================================================================
# Core: apply_filter for TimeSeriesData with per-variable specs vector
# =============================================================================

"""
    apply_filter(d::TimeSeriesData, specs::AbstractVector; component=:cycle, kwargs...)

Apply per-variable filter specifications to a `TimeSeriesData` container.

Each element of `specs` can be:
- `Symbol` — filter name (`:hp`, `:hamilton`, `:beveridge_nelson`, `:baxter_king`, `:boosted_hp`, `:x13`, `:bandpass`, `:polynomial`, `:linear`)
- `AbstractFilterResult` — a pre-computed filter result
- `Tuple{filter, Symbol}` — filter with per-variable component override (e.g., `(:hp, :trend)`)
- `nothing` — pass-through (no filtering for this variable)

The output is trimmed to the intersection of valid ranges across all variables.

# Arguments
- `d::TimeSeriesData` — input data
- `specs::AbstractVector` — per-variable filter specifications (length must equal `n_vars`)

# Keyword Arguments
- `component::Symbol=:cycle` — default component to extract (`:cycle` or `:trend`)
- Additional kwargs are forwarded to filter functions

# Returns
A new `TimeSeriesData` with filtered data, trimmed to the common valid range.

# Examples
```julia
d = TimeSeriesData(cumsum(randn(200, 3), dims=1); varnames=["GDP","CPI","FFR"])

# Per-variable: HP cycle for GDP, Hamilton cycle for CPI, pass-through FFR
d2 = apply_filter(d, [:hp, :hamilton, nothing])

# Per-variable component overrides via tuples
d3 = apply_filter(d, [(:hp, :trend), (:hamilton, :cycle), nothing])
```
"""
function apply_filter(d::TimeSeriesData{T}, specs::AbstractVector;
                      component::Symbol=:cycle, kwargs...) where {T}
    n = d.n_vars
    length(specs) != n && throw(ArgumentError(
        "specs length ($(length(specs))) must match n_vars ($n)"))

    # Parse all specs
    parsed = [_parse_filter_spec(specs[j], component) for j in 1:n]

    # Run filters and collect results + valid ranges
    results = Vector{Union{Nothing, AbstractFilterResult}}(undef, n)
    components = Vector{Union{Nothing, Vector}}(undef, n)
    valid_ranges = Vector{UnitRange{Int}}(undef, n)

    for j in 1:n
        filter_fn_or_result, comp = parsed[j]

        if filter_fn_or_result === nothing
            # Pass-through: raw column, full range
            components[j] = nothing
            valid_ranges[j] = 1:d.T_obs
        elseif filter_fn_or_result isa AbstractFilterResult
            # Pre-computed result
            result = filter_fn_or_result
            results[j] = result
            components[j] = _extract_component(result, comp)
            valid_ranges[j] = _filter_valid_range(result)
        else
            # filter_fn_or_result is a Function — run it
            col = d.data[:, j]
            result = filter_fn_or_result(col; kwargs...)
            results[j] = result
            components[j] = _extract_component(result, comp)
            valid_ranges[j] = _filter_valid_range(result)
        end
    end

    # Compute common valid range intersection
    common_start = maximum(r.start for r in valid_ranges)
    common_end = minimum(r.stop for r in valid_ranges)
    common_start > common_end && throw(DataValidationError(
        "No common valid range after filtering. Ranges: $valid_ranges"))
    new_T = common_end - common_start + 1

    # Build aligned data matrix preserving element type T
    new_data = Matrix{T}(undef, new_T, n)
    for j in 1:n
        if components[j] === nothing
            # Pass-through: use raw data in common range
            new_data[:, j] = d.data[common_start:common_end, j]
        else
            # Filtered: offset into the component vector
            vr = valid_ranges[j]
            offset_start = common_start - vr.start + 1
            offset_end = offset_start + new_T - 1
            new_data[:, j] = T.(components[j][offset_start:offset_end])
        end
    end

    # Trim time index
    new_ti = d.time_index[common_start:common_end]

    new_dates = isempty(d.dates) ? nothing : d.dates[common_start:common_end]
    TimeSeriesData(new_data;
                   varnames=copy(d.varnames),
                   frequency=d.frequency,
                   tcode=copy(d.tcode),
                   time_index=new_ti,
                   desc=desc(d),
                   vardesc=copy(d.vardesc),
                   source_refs=copy(d.source_refs),
                   dates=new_dates)
end

# =============================================================================
# Convenience: single filter symbol/result for all (or selected) variables
# =============================================================================

"""
    apply_filter(d::TimeSeriesData, spec::Union{Symbol, AbstractFilterResult};
                 component=:cycle, vars=nothing, kwargs...)

Apply a single filter to all variables (or a subset specified by `vars`).

Variables not in `vars` are passed through unchanged.

# Arguments
- `d::TimeSeriesData` — input data
- `spec` — filter symbol (`:hp`, `:hamilton`, `:beveridge_nelson`, `:baxter_king`, `:boosted_hp`, `:x13`, `:bandpass`, `:polynomial`, `:linear`) or pre-computed result

# Keyword Arguments
- `component::Symbol=:cycle` — component to extract (`:cycle` or `:trend`)
- `vars::Union{Nothing, Vector{String}, Vector{Int}}` — variables to filter (default: all)
- Additional kwargs are forwarded to filter functions

# Examples
```julia
d = TimeSeriesData(cumsum(randn(200, 3), dims=1); varnames=["GDP","CPI","FFR"])

# HP cycle for all variables
d_hp = apply_filter(d, :hp)

# HP trend for selected variables only
d_sel = apply_filter(d, :hp; vars=["GDP", "CPI"], component=:trend)
```
"""
function apply_filter(d::TimeSeriesData, spec::Union{Symbol, AbstractFilterResult};
                      component::Symbol=:cycle,
                      vars::Union{Nothing, AbstractVector}=nothing,
                      kwargs...)
    if vars === nothing
        # Apply to all variables
        specs = fill(spec, d.n_vars)
    else
        # Build specs vector with nothing for non-selected vars
        specs = Vector{Any}(nothing, d.n_vars)
        for v in vars
            idx = _resolve_col_index(d, v)
            specs[idx] = spec
        end
    end
    apply_filter(d, specs; component=component, kwargs...)
end

# =============================================================================
# PanelData: apply filter group-by-group
# =============================================================================

"""
    apply_filter(d::PanelData, spec; component=:cycle, vars=nothing, kwargs...)

Apply filters to a `PanelData` container group-by-group.

Each group is extracted via `group_data`, filtered, and the results are
reassembled into a new `PanelData`. Each group is trimmed independently
to its own common valid range (groups may have different resulting lengths
if unbalanced).

# Arguments
- `d::PanelData` — input panel data
- `spec` — filter specification: a single `Symbol`, `AbstractFilterResult`,
  or `AbstractVector` of per-variable specs (same formats as `TimeSeriesData`)

# Keyword Arguments
- `component::Symbol=:cycle` — component to extract
- `vars` — variables to filter (others pass-through)
- Additional kwargs forwarded to filter functions

# Examples
```julia
pd = xtset(df, :id, :t)
pd_hp = apply_filter(pd, :hp; component=:cycle)
pd_sel = apply_filter(pd, :hp; vars=["GDP"], component=:trend)
```
"""
function apply_filter(d::PanelData{T}, spec;
                      component::Symbol=:cycle,
                      vars::Union{Nothing, AbstractVector}=nothing,
                      kwargs...) where {T}
    # Collect filtered group data (group_data sorts each entity chronologically by time_id)
    group_datas = Vector{TimeSeriesData{T}}(undef, d.n_groups)
    orig_by_gt = Vector{Dict{Int,Int}}(undef, d.n_groups)
    for g in 1:d.n_groups
        gmap = Dict{Int,Int}()
        @inbounds for i in 1:d.T_obs
            d.group_id[i] == g && (gmap[d.time_id[i]] = i)
        end
        orig_by_gt[g] = gmap
        gd = group_data(d, g)
        if spec isa AbstractVector
            group_datas[g] = apply_filter(gd, spec; component=component, kwargs...)
        else
            group_datas[g] = apply_filter(gd, spec; component=component, vars=vars, kwargs...)
        end
    end

    # Reassemble into PanelData preserving element type T, time_labels, and input row order.
    total_rows = sum(nobs(gd) for gd in group_datas)
    n_v = d.n_vars
    surv = Vector{Tuple{Int,Int,Int}}(undef, total_rows)
    pos = 0
    for g in 1:d.n_groups
        gd = group_datas[g]
        gmap = orig_by_gt[g]
        nr = nobs(gd)
        @inbounds for j in 1:nr
            pos += 1
            surv[pos] = (gmap[gd.time_index[j]], g, j)
        end
    end
    if !issorted(surv; by=first)
        sort!(surv; by=first)
    end
    new_data = Matrix{T}(undef, total_rows, n_v)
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

    # Detect balanced using exact aligned time-period sets across all groups
    balanced = _panel_is_balanced(new_group_id, new_time_id, d.n_groups)

    PanelData{T}(new_data, copy(d.varnames), d.frequency, copy(d.tcode),
                 new_group_id, new_time_id, new_cohort_id, copy(d.group_names),
                 d.n_groups, n_v, total_rows, balanced,
                 d.desc, copy(d.vardesc), copy(d.source_refs), new_time_labels)
end

# =============================================================================
# Forecast & IRF invert_transform Dispatches (#1119)
# (Placed here in data/includes_late.jl after all forecast & IRF types exist.)
# =============================================================================

function _match_var_cols(names::Vector{String}, tr_names::Vector{String})::Vector{Int}
    lookup = Dict{String,Int}(nm => i for (i, nm) in enumerate(tr_names))
    cols = Vector{Int}(undef, length(names))
    for (k, nm) in enumerate(names)
        idx = get(lookup, nm, 0)
        idx == 0 && throw(ArgumentError(
            "Variable '$nm' not found in DataTransform varnames $tr_names"))
        cols[k] = idx
    end
    return cols
end

function _assert_global_stage(tr::DataTransform, s::Int)
    (isempty(tr.group_keys[s]) && isempty(tr.time_keys[s]) && size(tr.centers[s], 1) == 1) ||
        throw(ArgumentError(
            "Cannot invert group- or time-indexed DataTransform stage on a forecast/IRF object"))
end

function _cumsum_matrix_op(H1::Int, order::Int)::Matrix{Float64}
    L = Matrix(LowerTriangular(ones(Float64, H1, H1)))
    return order == 1 ? L : (L * L)
end

# Invert a single stage on an h × k matrix mapped to columns `cols` of `tr`
function _invert_forecast_matrix_stage(mat::Matrix{T}, tr::DataTransform, s::Int,
                                       cols::Vector{Int}, kind::Symbol;
                                       is_bound::Bool=false,
                                       is_se::Bool=false,
                                       point_ref::Union{Nothing,Matrix{T}}=nothing) where {T<:AbstractFloat}
    sk = tr.stage_kinds[s]
    h, _ = size(mat)
    out = copy(mat)
    if sk == :scale || sk == :rebase
        _assert_global_stage(tr, s)
        active = tr.active_masks[s]
        cmat = tr.centers[s]
        smat = tr.scales[s]
        @inbounds for (local_j, j) in enumerate(cols)
            active[j] || continue
            sj = T(smat[1, j])
            if is_se
                asj = abs(sj)
                for r in 1:h
                    isfinite(out[r, local_j]) && (out[r, local_j] *= asj)
                end
            else
                cj = (kind == :levels) ? T(cmat[1, j]) : zero(T)
                for r in 1:h
                    isfinite(out[r, local_j]) && (out[r, local_j] = cj + sj * out[r, local_j])
                end
            end
        end
    elseif sk == :detrend
        if kind == :levels && !is_se
            haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
                "Cannot invert panel detrend stage on a forecast object"))
            meta = tr.trend_meta[s]["__ts__"]
            t_last = Float64(meta[3])
            step_est = Float64(meta[4])
            t_oos = t_last .+ step_est .* (1:h)
            tmat = _eval_trend_matrix(tr, s, "__ts__", t_oos)
            active = tr.active_masks[s]
            @inbounds for (local_j, j) in enumerate(cols)
                active[j] || continue
                for r in 1:h
                    isfinite(out[r, local_j]) && (out[r, local_j] += T(tmat[r, j]))
                end
            end
        end
    elseif sk == :tcode
        eff_tc = tr.tcodes[s]
        if kind == :irf
            for (local_j, j) in enumerate(cols)
                tc = eff_tc[j]
                if tc in (2, 5)
                    if is_se
                        fill!(@view(out[:, local_j]), T(NaN))
                    else
                        out[:, local_j] = cumsum(@view(out[:, local_j]))
                    end
                elseif tc in (3, 6, 7)
                    if is_se
                        fill!(@view(out[:, local_j]), T(NaN))
                    else
                        out[:, local_j] = cumsum(cumsum(@view(out[:, local_j])))
                    end
                end
            end
        else
            xp_dict = tr.x_prevs[s]
            xp = get(xp_dict, "__tail__", get(xp_dict, "__ts__", nothing))
            for (local_j, j) in enumerate(cols)
                tc = eff_tc[j]
                if is_se
                    if tc == 4 && point_ref !== nothing
                        @inbounds for r in 1:h
                            out[r, local_j] = exp(point_ref[r, local_j]) * out[r, local_j]
                        end
                    elseif tc != 1
                        fill!(@view(out[:, local_j]), T(NaN))
                    end
                else
                    xpj = xp === nothing ? nothing : @view(xp[:, j])
                    out[:, local_j] = inverse_tcode(@view(out[:, local_j]), tc; x_prev=xpj)
                end
            end
        end
    end
    return out
end

function _invert_forecast_arrays(fc_mat::Matrix{T}, lo_mat::Union{Nothing,Matrix{T}},
                                 hi_mat::Union{Nothing,Matrix{T}}, se_mat::Union{Nothing,Matrix{T}},
                                 draws::Union{Nothing,Array{T,3}},
                                 tr::DataTransform, cols::Vector{Int}, kind::Symbol) where {T<:AbstractFloat}
    cur_fc = copy(fc_mat)
    cur_lo = lo_mat === nothing ? nothing : copy(lo_mat)
    cur_hi = hi_mat === nothing ? nothing : copy(hi_mat)
    cur_se = se_mat === nothing ? nothing : copy(se_mat)
    cur_dr = draws === nothing ? nothing : copy(draws)

    for s in length(tr.stage_kinds):-1:1
        ref_fc = copy(cur_fc)
        cur_fc = _invert_forecast_matrix_stage(cur_fc, tr, s, cols, kind)
        if cur_lo !== nothing && cur_hi !== nothing
            cur_lo = _invert_forecast_matrix_stage(cur_lo, tr, s, cols, kind; is_bound=true)
            cur_hi = _invert_forecast_matrix_stage(cur_hi, tr, s, cols, kind; is_bound=true)
            @inbounds for j in axes(cur_lo, 2), r in axes(cur_lo, 1)
                if isfinite(cur_lo[r, j]) && isfinite(cur_hi[r, j]) && cur_lo[r, j] > cur_hi[r, j]
                    cur_lo[r, j], cur_hi[r, j] = cur_hi[r, j], cur_lo[r, j]
                end
            end
        end
        if cur_se !== nothing
            cur_se = _invert_forecast_matrix_stage(cur_se, tr, s, cols, kind;
                                                   is_se=true, point_ref=ref_fc)
        end
        if cur_dr !== nothing
            nd = size(cur_dr, 1)
            new_dr = similar(cur_dr)
            for d in 1:nd
                slice = Matrix{T}(@view(cur_dr[d, :, :]))
                new_dr[d, :, :] = _invert_forecast_matrix_stage(slice, tr, s, cols, kind)
            end
            cur_dr = new_dr
        end
    end
    return cur_fc, cur_lo, cur_hi, cur_se, cur_dr
end

function _invert_forecast_vec(fc_v::Vector{T}, lo_v::Union{Nothing,Vector{T}},
                              hi_v::Union{Nothing,Vector{T}}, se_v::Union{Nothing,Vector{T}},
                              tr::DataTransform, kind::Symbol) where {T<:AbstractFloat}
    length(tr.varnames) == 1 || throw(ArgumentError(
        "Univariate forecast inversion requires a 1-variable DataTransform, got $(length(tr.varnames))"))
    fc_m, lo_m, hi_m, se_m, _ = _invert_forecast_arrays(
        reshape(fc_v, :, 1),
        lo_v === nothing ? nothing : reshape(lo_v, :, 1),
        hi_v === nothing ? nothing : reshape(hi_v, :, 1),
        se_v === nothing ? nothing : reshape(se_v, :, 1),
        nothing, tr, [1], kind)
    return vec(fc_m),
           lo_m === nothing ? nothing : vec(lo_m),
           hi_m === nothing ? nothing : vec(hi_m),
           se_m === nothing ? nothing : vec(se_m)
end

function _has_cumulative_tcode(tr::DataTransform, cols::Vector{Int})::Bool
    for s in 1:length(tr.stage_kinds)
        tr.stage_kinds[s] == :tcode || continue
        eff_tc = tr.tcodes[s]
        any(j -> eff_tc[j] in (2, 3, 5, 6, 7), cols) && return true
    end
    return false
end

function _weighted_quantile_vec(vals::AbstractVector{<:Real}, w::AbstractVector{<:Real}, q::Real)::Float64
    perm = sortperm(vals)
    vs = Float64.(vals[perm])
    ws = Float64.(w[perm])
    wt = sum(ws)
    (wt > 0.0 && isfinite(wt)) || return Float64(quantile(vals, q))
    cp = (cumsum(ws) .- 0.5 .* ws) ./ wt
    qf = Float64(q)
    qf <= cp[1] && return vs[1]
    qf >= cp[end] && return vs[end]
    hi = searchsortedfirst(cp, qf)
    lo = hi - 1
    t = (qf - cp[lo]) / (cp[hi] - cp[lo])
    return vs[lo] + t * (vs[hi] - vs[lo])
end

function _recompute_ci_from_draws_3d!(lo::Matrix{T}, hi::Matrix{T},
                                      dr::Array{T,3}, conf_level::Real) where {T<:AbstractFloat}
    alpha = 1.0 - Float64(conf_level)
    ql, qh = alpha / 2.0, 1.0 - alpha / 2.0
    for j in axes(lo, 2), h in axes(lo, 1)
        col = @view dr[:, h, j]
        if all(isfinite, col)
            lo[h, j] = T(quantile(col, ql))
            hi[h, j] = T(quantile(col, qh))
        else
            lo[h, j] = T(NaN)
            hi[h, j] = T(NaN)
        end
    end
    return lo, hi
end

function _recompute_ci_from_draws_4d!(lo::Array{T,3}, hi::Array{T,3},
                                      dr::Array{T,4}, conf_level::Real,
                                      weights::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    alpha = 1.0 - Float64(conf_level)
    ql, qh = alpha / 2.0, 1.0 - alpha / 2.0
    for sh in axes(lo, 3), j in axes(lo, 2), h in axes(lo, 1)
        col = @view dr[:, h, j, sh]
        if all(isfinite, col)
            if weights !== nothing
                lo[h, j, sh] = T(_weighted_quantile_vec(col, weights, ql))
                hi[h, j, sh] = T(_weighted_quantile_vec(col, weights, qh))
            else
                lo[h, j, sh] = T(quantile(col, ql))
                hi[h, j, sh] = T(quantile(col, qh))
            end
        else
            lo[h, j, sh] = T(NaN)
            hi[h, j, sh] = T(NaN)
        end
    end
    return lo, hi
end

function invert_transform(fc::VARForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(fc.varnames, tr.varnames)
    has_ci = fc.ci_method != :none
    f_out, lo_out, hi_out, _, dr_out = _invert_forecast_arrays(
        fc.forecast, has_ci ? fc.ci_lower : nothing, has_ci ? fc.ci_upper : nothing,
        nothing, fc._draws, tr, cols, kind)
    if has_ci && dr_out !== nothing && _has_cumulative_tcode(tr, cols)
        _recompute_ci_from_draws_3d!(lo_out, hi_out, dr_out, fc.conf_level)
    end
    return VARForecast{T}(f_out,
                          has_ci ? lo_out : copy(fc.ci_lower),
                          has_ci ? hi_out : copy(fc.ci_upper),
                          fc.horizon, fc.ci_method, fc.conf_level,
                          copy(fc.varnames), dr_out,
                          fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::BVARForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(fc.varnames, tr.varnames)
    f_out, lo_out, hi_out, _, dr_out = _invert_forecast_arrays(
        fc.forecast, fc.ci_lower, fc.ci_upper, nothing, fc._draws, tr, cols, kind)
    if dr_out !== nothing && _has_cumulative_tcode(tr, cols)
        _recompute_ci_from_draws_3d!(lo_out, hi_out, dr_out, fc.conf_level)
    end
    return BVARForecast{T}(f_out, lo_out, hi_out, fc.horizon, fc.conf_level,
                           fc.point_estimate, copy(fc.varnames), dr_out,
                           fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::VECMForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(fc.varnames, tr.varnames)
    has_ci = fc.ci_method != :none
    f_out, lo_out, hi_out, _, _ = _invert_forecast_arrays(
        fc.levels, has_ci ? fc.ci_lower : nothing, has_ci ? fc.ci_upper : nothing,
        nothing, nothing, tr, cols, kind)
    d_out = copy(fc.differences)
    H = size(d_out, 1)
    if _has_cumulative_tcode(tr, cols) && kind == :levels
        # Under cumulative tcodes, recover level differences directly from inverted levels.
        xp_last = nothing
        for s in 1:length(tr.stage_kinds)
            if tr.stage_kinds[s] == :tcode
                xp_dict = tr.x_prevs[s]
                xp_cand = get(xp_dict, "__tail__", get(xp_dict, "__ts__", nothing))
                if xp_cand !== nothing && size(xp_cand, 1) >= 1
                    xp_last = xp_cand[end, cols]
                end
                break
            end
        end
        @inbounds for (lj, _) in enumerate(cols)
            d_out[1, lj] = xp_last === nothing ? T(NaN) : (f_out[1, lj] - T(xp_last[lj]))
            for h in 2:H
                d_out[h, lj] = f_out[h, lj] - f_out[h - 1, lj]
            end
        end
    else
        for s in length(tr.stage_kinds):-1:1
            sk = tr.stage_kinds[s]
            if sk == :scale || sk == :rebase
                _assert_global_stage(tr, s)
                active = tr.active_masks[s]
                smat = tr.scales[s]
                @inbounds for (lj, j) in enumerate(cols)
                    active[j] || continue
                    sj = T(smat[1, j])
                    for h in 1:H
                        isfinite(d_out[h, lj]) && (d_out[h, lj] *= sj)
                    end
                end
            elseif sk == :detrend && kind == :levels
                haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
                    "Cannot invert panel detrend stage on a forecast object"))
                meta = tr.trend_meta[s]["__ts__"]
                t_grid = Float64(meta[3]) .+ Float64(meta[4]) .* (0:H)
                tmat = _eval_trend_matrix(tr, s, "__ts__", t_grid)
                active = tr.active_masks[s]
                @inbounds for (lj, j) in enumerate(cols)
                    active[j] || continue
                    for h in 1:H
                        isfinite(d_out[h, lj]) && (d_out[h, lj] += T(tmat[h + 1, j] - tmat[h, j]))
                    end
                end
            elseif sk == :tcode && kind == :irf
                eff_tc = tr.tcodes[s]
                for (lj, j) in enumerate(cols)
                    tc = eff_tc[j]
                    if tc in (2, 5)
                        d_out[:, lj] = cumsum(@view(d_out[:, lj]))
                    elseif tc in (3, 6, 7)
                        d_out[:, lj] = cumsum(cumsum(@view(d_out[:, lj])))
                    end
                end
            end
        end
    end
    return VECMForecast{T}(f_out, d_out,
                           has_ci ? lo_out : copy(fc.ci_lower),
                           has_ci ? hi_out : copy(fc.ci_upper),
                           fc.horizon, fc.ci_method, fc.conf_level,
                           copy(fc.varnames),
                           fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::FactorForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    size(fc.observables, 2) == length(tr.varnames) || throw(ArgumentError(
        "FactorForecast observable count ($(size(fc.observables, 2))) must match DataTransform n_vars ($(length(tr.varnames)))"))
    cols = collect(1:length(tr.varnames))
    has_ci = fc.ci_method != :none
    obs_out, lo_out, hi_out, se_out, _ = _invert_forecast_arrays(
        fc.observables, has_ci ? fc.observables_lower : nothing,
        has_ci ? fc.observables_upper : nothing, fc.observables_se,
        nothing, tr, cols, kind)
    return FactorForecast{T}(copy(fc.factors), obs_out,
                             copy(fc.factors_lower), copy(fc.factors_upper),
                             has_ci ? lo_out : copy(fc.observables_lower),
                             has_ci ? hi_out : copy(fc.observables_upper),
                             copy(fc.factors_se), se_out,
                             fc.horizon, fc.conf_level, fc.ci_method,
                             fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::LPForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    resp_names = length(fc.varnames) == length(fc.response_vars) ? fc.varnames :
                 fc.varnames[fc.response_vars]
    cols = _match_var_cols(resp_names, tr.varnames)
    has_ci = fc.ci_method != :none
    f_out, lo_out, hi_out, se_out, _ = _invert_forecast_arrays(
        fc.forecast, has_ci ? fc.ci_lower : nothing, has_ci ? fc.ci_upper : nothing,
        fc.se, nothing, tr, cols, kind)
    return LPForecast{T}(f_out,
                         has_ci ? lo_out : copy(fc.ci_lower),
                         has_ci ? hi_out : copy(fc.ci_upper),
                         se_out, fc.horizon, copy(fc.response_vars),
                         fc.shock_var, copy(fc.shock_path), fc.conf_level,
                         fc.ci_method, copy(fc.varnames),
                         fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::StateSpaceForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    size(fc.mean, 2) == length(tr.varnames) || throw(ArgumentError(
        "StateSpaceForecast observable count ($(size(fc.mean, 2))) must match DataTransform n_vars ($(length(tr.varnames)))"))
    cols = collect(1:length(tr.varnames))
    m_out, lo_out, hi_out, se_out, _ = _invert_forecast_arrays(
        fc.mean, fc.ci_lower, fc.ci_upper, fc.se, nothing, tr, cols, kind)
    return StateSpaceForecast{T}(m_out, se_out, lo_out, hi_out,
                                 copy(fc.state), copy(fc.state_cov), copy(fc.obs_cov),
                                 fc.horizon, fc.conf_level,
                                 fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::ConditionalForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(fc.varnames, tr.varnames)
    f_out, lo_out, hi_out, _, _ = _invert_forecast_arrays(
        fc.forecast, fc.ci_lower, fc.ci_upper, nothing, nothing, tr, cols, kind)
    u_out, _, _, _, _ = _invert_forecast_arrays(
        fc.unconditional, nothing, nothing, nothing, nothing, tr, cols, kind)
    return ConditionalForecast{T}(f_out, lo_out, hi_out, fc.horizon, fc.conf_level,
                                  copy(fc.varnames), copy(fc.conditions), u_out,
                                  copy(fc.shocks), fc.identification, fc.n_draws,
                                  copy(fc.driving_shocks), fc.kl_divergence,
                                  fc.kl_plausibility, fc.manifest)
end

function invert_transform(fc::NowcastForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    if fc.values isa AbstractVector
        idx = if fc.target_var !== nothing
            [fc.target_var]
        else
            length(tr.varnames) == 1 ? [1] :
                throw(ArgumentError("Vector NowcastForecast requires target_var or 1-variable DataTransform"))
        end
        m_out, _, _, _, _ = _invert_forecast_arrays(
            reshape(fc.values, :, 1), nothing, nothing, nothing, nothing, tr, idx, kind)
        v_out = vec(m_out)
    else
        cols = fc.varnames !== nothing ? _match_var_cols(fc.varnames, tr.varnames) :
               (size(fc.values, 2) == length(tr.varnames) ? collect(1:length(tr.varnames)) :
                throw(ArgumentError("NowcastForecast column count does not match DataTransform")))
        v_out, _, _, _, _ = _invert_forecast_arrays(
            fc.values, nothing, nothing, nothing, nothing, tr, cols, kind)
    end
    return NowcastForecast{T}(v_out, fc.h, fc.target_var,
                              fc.varnames === nothing ? nothing : copy(fc.varnames),
                              fc.dates === nothing ? nothing : copy(fc.dates),
                              fc.frequency)
end

function invert_transform(fc::ARIMAForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return ARIMAForecast{T}(f_out, lo_out, hi_out, se_out, fc.horizon, fc.conf_level,
                            fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::ThresholdForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return ThresholdForecast{T}(f_out, lo_out, hi_out, se_out, fc.horizon, fc.conf_level,
                                fc.reps, fc.dates === nothing ? nothing : copy(fc.dates),
                                fc.manifest)
end

function invert_transform(fc::STARForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return STARForecast{T}(f_out, lo_out, hi_out, se_out, fc.horizon, fc.conf_level,
                           fc.reps, fc.dates === nothing ? nothing : copy(fc.dates),
                           fc.manifest)
end

function invert_transform(fc::MSForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return MSForecast{T}(f_out, lo_out, hi_out, se_out, copy(fc.regime_prob),
                         fc.horizon, fc.conf_level, fc.reps,
                         fc.dates === nothing ? nothing : copy(fc.dates),
                         fc.manifest)
end

function invert_transform(fc::MIDASForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return MIDASForecast{T}(f_out, lo_out, hi_out, se_out, fc.horizon, fc.conf_level,
                            fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::VolatilityForecast{T}, tr::DataTransform; kind::Symbol=:levels) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    f_out, lo_out, hi_out, se_out = _invert_forecast_vec(
        fc.forecast, fc.ci_lower, fc.ci_upper, fc.se, tr, kind)
    return VolatilityForecast{T}(f_out, lo_out, hi_out, se_out, fc.horizon, fc.conf_level,
                                 fc.model_type, fc.dates === nothing ? nothing : copy(fc.dates))
end

function invert_transform(fc::AbstractForecastResult, ::DataTransform; kind::Symbol=:levels)
    throw(ArgumentError("invert_transform does not support forecast type $(typeof(fc))"))
end

function _invert_irf_3d_stage(arr::Array{T,3}, tr::DataTransform, s::Int,
                              cols::Vector{Int}, kind::Symbol) where {T<:AbstractFloat}
    sk = tr.stage_kinds[s]
    H, _, ns = size(arr)
    out = copy(arr)
    if sk == :scale || sk == :rebase
        _assert_global_stage(tr, s)
        active = tr.active_masks[s]
        cmat = tr.centers[s]
        smat = tr.scales[s]
        @inbounds for (lj, j) in enumerate(cols)
            active[j] || continue
            cj = (kind == :levels) ? T(cmat[1, j]) : zero(T)
            sj = T(smat[1, j])
            for sh in 1:ns, h in 1:H
                v = out[h, lj, sh]
                isfinite(v) && (out[h, lj, sh] = cj + sj * v)
            end
        end
    elseif sk == :detrend
        if kind == :levels
            haskey(tr.trend_coefs[s], "__ts__") || throw(ArgumentError(
                "Cannot invert panel detrend stage on an IRF object"))
            meta = tr.trend_meta[s]["__ts__"]
            t_oos = Float64(meta[3]) .+ Float64(meta[4]) .* (1:H)
            tmat = _eval_trend_matrix(tr, s, "__ts__", t_oos)
            active = tr.active_masks[s]
            @inbounds for (lj, j) in enumerate(cols)
                active[j] || continue
                for sh in 1:ns, h in 1:H
                    v = out[h, lj, sh]
                    isfinite(v) && (out[h, lj, sh] = v + T(tmat[h, j]))
                end
            end
        end
    elseif sk == :tcode
        eff_tc = tr.tcodes[s]
        for (lj, j) in enumerate(cols)
            tc = eff_tc[j]
            if tc in (2, 5)
                for sh in 1:ns
                    out[:, lj, sh] = cumsum(@view(out[:, lj, sh]))
                end
            elseif tc in (3, 6, 7)
                for sh in 1:ns
                    out[:, lj, sh] = cumsum(cumsum(@view(out[:, lj, sh])))
                end
            end
        end
    end
    return out
end

function _swap_inverted_bounds_3d!(lo::Array{T,3}, hi::Array{T,3}) where {T}
    @inbounds for i in eachindex(lo, hi)
        if isfinite(lo[i]) && isfinite(hi[i]) && lo[i] > hi[i]
            lo[i], hi[i] = hi[i], lo[i]
        end
    end
    return lo, hi
end

function invert_transform(ir::ImpulseResponse{T}, tr::DataTransform; kind::Symbol=:irf) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(ir.variables, tr.varnames)
    has_ci = ir.ci_type != :none
    vals = copy(ir.values)
    lo = copy(ir.ci_lower)
    hi = copy(ir.ci_upper)
    dr = ir._draws === nothing ? nothing : copy(ir._draws)

    for s in length(tr.stage_kinds):-1:1
        vals = _invert_irf_3d_stage(vals, tr, s, cols, kind)
        if has_ci
            lo = _invert_irf_3d_stage(lo, tr, s, cols, kind)
            hi = _invert_irf_3d_stage(hi, tr, s, cols, kind)
            _swap_inverted_bounds_3d!(lo, hi)
        end
        if dr !== nothing
            nd = size(dr, 1)
            new_dr = similar(dr)
            for d in 1:nd
                new_dr[d, :, :, :] = _invert_irf_3d_stage(Array{T,3}(@view(dr[d, :, :, :])), tr, s, cols, kind)
            end
            dr = new_dr
        end
    end
    w = _get_irf_weights(ir)
    if has_ci && dr !== nothing && _has_cumulative_tcode(tr, cols)
        _recompute_ci_from_draws_4d!(lo, hi, dr, ir._conf_level, w)
    end
    return ImpulseResponse{T}(vals, lo, hi, ir.horizon, copy(ir.variables),
                              copy(ir.shocks), ir.ci_type, dr, ir._conf_level;
                              _weights=w, manifest=ir.manifest)
end

function invert_transform(ir::BayesianImpulseResponse{T}, tr::DataTransform; kind::Symbol=:irf) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(ir.variables, tr.varnames)
    pe = copy(ir.point_estimate)
    qs = copy(ir.quantiles)
    dr = ir._draws === nothing ? nothing : copy(ir._draws)
    nq = size(qs, 4)

    for s in length(tr.stage_kinds):-1:1
        pe = _invert_irf_3d_stage(pe, tr, s, cols, kind)
        new_qs = similar(qs)
        for q in 1:nq
            new_qs[:, :, :, q] = _invert_irf_3d_stage(Array{T,3}(@view(qs[:, :, :, q])), tr, s, cols, kind)
        end
        if tr.stage_kinds[s] in (:scale, :rebase) && any(<(0), @view(tr.scales[s][1, cols]))
            @inbounds for sh in axes(new_qs, 3), j in axes(new_qs, 2), h in axes(new_qs, 1)
                sort!(@view(new_qs[h, j, sh, :]))
            end
        end
        qs = new_qs
        if dr !== nothing
            nd = size(dr, 1)
            new_dr = similar(dr)
            for d in 1:nd
                new_dr[d, :, :, :] = _invert_irf_3d_stage(Array{T,3}(@view(dr[d, :, :, :])), tr, s, cols, kind)
            end
            dr = new_dr
        end
    end
    if dr !== nothing && _has_cumulative_tcode(tr, cols)
        bw = ir._weights
        for q in 1:nq
            qlv = ir.quantile_levels[q]
            for sh in axes(qs, 3), j in axes(qs, 2), h in axes(qs, 1)
                col = @view dr[:, h, j, sh]
                if all(isfinite, col)
                    qs[h, j, sh, q] = bw !== nothing ?
                        T(_weighted_quantile_vec(col, bw, qlv)) : T(quantile(col, qlv))
                else
                    qs[h, j, sh, q] = T(NaN)
                end
            end
        end
    end
    return BayesianImpulseResponse{T}(qs, pe, ir.horizon, copy(ir.variables),
                                      copy(ir.shocks), copy(ir.quantile_levels), dr,
                                      ir.n_requested, ir.n_effective, ir.n_failed,
                                      ir._weights === nothing ? nothing : copy(ir._weights),
                                      ir._draw_indices === nothing ? nothing : copy(ir._draw_indices))
end

function invert_transform(ir::LPImpulseResponse{T}, tr::DataTransform; kind::Symbol=:irf) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(ir.response_vars, tr.varnames)
    v_out, lo_out, hi_out, se_out, _ = _invert_forecast_arrays(
        ir.values, ir.ci_lower, ir.ci_upper, ir.se, nothing, tr, cols, kind)
    H1 = size(ir.values, 1)
    has_cum_tc = _has_cumulative_tcode(tr, cols)
    cc_out = if ir._cross_cov === nothing
        nothing
    else
        res = Vector{Matrix{T}}(undef, length(cols))
        for (lj, j) in enumerate(cols)
            cc_j = Matrix{Float64}(ir._cross_cov[lj])
            cur_fc_j = Matrix{T}(@view(ir.values[:, lj:lj]))
            for s in length(tr.stage_kinds):-1:1
                sk = tr.stage_kinds[s]
                ref_fc_j = copy(cur_fc_j)
                cur_fc_j = _invert_forecast_matrix_stage(cur_fc_j, tr, s, [j], kind)
                if sk in (:scale, :rebase) && tr.active_masks[s][j]
                    sc = Float64(tr.scales[s][1, j])
                    cc_j .*= (sc * sc)
                elseif sk == :tcode
                    tc = tr.tcodes[s][j]
                    if kind == :irf
                        if tc in (2, 5)
                            L = _cumsum_matrix_op(H1, 1)
                            cc_j = L * cc_j * L'
                            cc_j .= 0.5 .* (cc_j .+ cc_j')
                        elseif tc in (3, 6, 7)
                            L2 = _cumsum_matrix_op(H1, 2)
                            cc_j = L2 * cc_j * L2'
                            cc_j .= 0.5 .* (cc_j .+ cc_j')
                        end
                    else
                        if tc == 4
                            D = Diagonal(exp.(Float64.(vec(ref_fc_j))))
                            cc_j = Matrix{Float64}(D * cc_j * D)
                            cc_j .= 0.5 .* (cc_j .+ cc_j')
                        elseif tc in (2, 3)
                            L = _cumsum_matrix_op(H1, tc == 2 ? 1 : 2)
                            cc_j = L * cc_j * L'
                            cc_j .= 0.5 .* (cc_j .+ cc_j')
                        elseif tc in (5, 6, 7)
                            fill!(cc_j, NaN)
                        end
                    end
                end
            end
            res[lj] = T.(cc_j)
            se_out[:, lj] = T[isfinite(cc_j[h, h]) ? sqrt(max(cc_j[h, h], 0.0)) : NaN for h in 1:H1]
        end
        res
    end
    # Never return cumsummed pointwise CI bounds on cumulative tcode transforms:
    # recompute from exact transformed SEs (or NaN when cross-horizon covariance is unavailable).
    if has_cum_tc
        z_crit = T(Distributions.quantile(Distributions.Normal(), 0.5 + 0.5 * Float64(ir.conf_level)))
        @inbounds for lj in eachindex(cols), h in 1:H1
            if isfinite(v_out[h, lj]) && isfinite(se_out[h, lj])
                lo_out[h, lj] = v_out[h, lj] - z_crit * se_out[h, lj]
                hi_out[h, lj] = v_out[h, lj] + z_crit * se_out[h, lj]
            else
                lo_out[h, lj] = T(NaN)
                hi_out[h, lj] = T(NaN)
            end
        end
    end
    return LPImpulseResponse{T}(v_out, lo_out, hi_out, se_out, ir.horizon,
                                copy(ir.response_vars), ir.shock_var,
                                ir.cov_type, ir.conf_level, cc_out)
end

function invert_transform(ir::QuantileImpulseResponse{T}, tr::DataTransform; kind::Symbol=:irf) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(ir.variables, tr.varnames)
    has_ci = ir.ci_type != :none
    vals = copy(ir.values)
    lo = copy(ir.ci_lower)
    hi = copy(ir.ci_upper)
    for s in length(tr.stage_kinds):-1:1
        vals = _invert_irf_3d_stage(vals, tr, s, cols, kind)
        if has_ci
            lo = _invert_irf_3d_stage(lo, tr, s, cols, kind)
            hi = _invert_irf_3d_stage(hi, tr, s, cols, kind)
            _swap_inverted_bounds_3d!(lo, hi)
        end
    end
    return QuantileImpulseResponse{T}(vals, lo, hi, ir.horizon, copy(ir.tau_profile),
                                      ir.baseline_tau, ir.shock_size, ir.method,
                                      ir.ci_type, ir.conf_level,
                                      copy(ir.variables), copy(ir.shocks))
end

function invert_transform(ir::OccBinIRF{T}, tr::DataTransform; kind::Symbol=:irf) where {T}
    kind in (:levels, :irf) || throw(ArgumentError("kind must be :levels or :irf, got :$kind"))
    cols = _match_var_cols(ir.varnames, tr.varnames)
    lin_out, _, _, _, _ = _invert_forecast_arrays(ir.linear, nothing, nothing, nothing, nothing, tr, cols, kind)
    pw_out, _, _, _, _ = _invert_forecast_arrays(ir.piecewise, nothing, nothing, nothing, nothing, tr, cols, kind)
    return OccBinIRF{T}(lin_out, pw_out, copy(ir.regime_history), copy(ir.varnames), ir.shock_name)
end

function invert_transform(ir::AbstractImpulseResponse, ::DataTransform; kind::Symbol=:irf)
    throw(ArgumentError("invert_transform does not support impulse response type $(typeof(ir))"))
end
