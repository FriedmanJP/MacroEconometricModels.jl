# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Cross-sectional and design-matrix preprocessing operators:
`encode_dummies`, `add_interactions`, `add_polynomials`, and `bin_quantiles`.
"""

# =============================================================================
# Internal Helpers
# =============================================================================

@inline function _format_level_label(v)::String
    if v isa AbstractFloat && isfinite(v) && isinteger(v) && abs(v) < 1e15
        return string(round(Int, v))
    elseif v isa Integer && !(v isa Bool)
        return string(Int(v))
    end
    return string(v)
end

@inline function _levels_equal(a, b)::Bool
    if a isa Number && b isa Number && !(a isa Bool) && !(b isa Bool)
        return Float64(a) == Float64(b)
    end
    return a == b
end

function _sorted_unique_levels(col::AbstractVector)
    vals = Any[]
    is_num = true
    for x in col
        if ismissing(x)
            continue
        elseif x isa Number && !(x isa Bool)
            isfinite(x) || continue
            push!(vals, x)
        else
            is_num = false
            push!(vals, x)
        end
    end
    isempty(vals) && return Any[]
    if is_num
        seen = Float64[]
        uniq = Any[]
        for x in vals
            xf = Float64(x)
            if !(xf in seen)
                push!(seen, xf)
                push!(uniq, x)
            end
        end
        sort!(uniq; by=x -> Float64(x))
        return uniq
    else
        seen = Set{Any}()
        uniq = Any[]
        for x in vals
            if !(x in seen)
                push!(seen, x)
                push!(uniq, x)
            end
        end
        sort!(uniq; by=string)
        return uniq
    end
end

function _resolve_ref_level(ref, col_name::String, n_cols::Int)
    ref === nothing && return nothing
    if ref isa AbstractDict
        if haskey(ref, col_name)
            return ref[col_name]
        elseif haskey(ref, Symbol(col_name))
            return ref[Symbol(col_name)]
        end
        return nothing
    end
    n_cols == 1 || throw(ArgumentError(
        "Scalar `ref` is only valid when encoding a single column; pass a Dict mapping column names to reference levels"))
    return ref
end

function _encode_single_column(::Type{T}, col::AbstractVector, col_name::String;
                               drop_first::Bool, ref_val, prefix::Bool) where {T<:AbstractFloat}
    levels = _sorted_unique_levels(col)
    isempty(levels) && throw(ArgumentError(
        "Column '$col_name' has no non-missing finite values to encode"))

    ref_idx = if ref_val !== nothing
        idx = findfirst(lv -> _levels_equal(lv, ref_val), levels)
        idx === nothing && throw(ArgumentError(
            "Reference level '$ref_val' not found in column '$col_name'. Available levels: $(levels)"))
        idx
    elseif drop_first
        1
    else
        0
    end

    keep_indices = Int[k for k in eachindex(levels) if k != ref_idx]
    nr = length(col)
    if isempty(keep_indices)
        return String[], Matrix{T}(undef, nr, 0), Dict{String,String}()
    end

    ref_note = ref_idx > 0 ? " (ref=$(_format_level_label(levels[ref_idx])))" : ""
    dum_names = Vector{String}(undef, length(keep_indices))
    dum_mat = Matrix{T}(undef, nr, length(keep_indices))
    dum_vd = Dict{String,String}()

    for (pos, k) in enumerate(keep_indices)
        lv = levels[k]
        lbl = _format_level_label(lv)
        nm = prefix ? "$(col_name)_$(lbl)" : lbl
        dum_names[pos] = nm
        dum_vd[nm] = "Indicator: $(col_name) == $(lbl)$(ref_note)"
        @inbounds for i in 1:nr
            x = col[i]
            if ismissing(x) || (x isa Number && !(x isa Bool) && !isfinite(x))
                dum_mat[i, pos] = T(NaN)
            else
                dum_mat[i, pos] = _levels_equal(x, lv) ? one(T) : zero(T)
            end
        end
    end
    return dum_names, dum_mat, dum_vd
end

function _append_unique_columns!(names_out::Vector{String}, mats_out::Vector,
                                 vd_out::Dict{String,String},
                                 new_names::Vector{String}, new_mat::AbstractMatrix,
                                 new_vd::Dict{String,String})
    existing = Set(names_out)
    for nm in new_names
        nm in existing && throw(ArgumentError("Duplicate column name '$nm' generated"))
        push!(existing, nm)
    end
    append!(names_out, new_names)
    push!(mats_out, new_mat)
    merge!(vd_out, new_vd)
    return nothing
end

function _hcat_columns(::Type{T}, nr::Int, mats::Vector)::Matrix{T} where {T}
    nc = sum(m -> size(m, 2), mats; init=0)
    out = Matrix{T}(undef, nr, nc)
    pos = 1
    for m in mats
        k = size(m, 2)
        if k > 0
            copyto!(view(out, :, pos:(pos + k - 1)), m)
            pos += k
        end
    end
    return out
end

function _weighted_mean_finite(x::AbstractVector, w::Union{Nothing,AbstractVector})::Float64
    num = 0.0
    den = 0.0
    @inbounds for i in eachindex(x)
        xi = Float64(x[i])
        if isfinite(xi)
            wi = w === nothing ? 1.0 : Float64(w[i])
            if isfinite(wi) && wi >= 0.0
                num += wi * xi
                den += wi
            end
        end
    end
    den > 0.0 || throw(DataValidationError("No finite observations with positive total weight for centering"))
    return num / den
end

# =============================================================================
# 1. encode_dummies
# =============================================================================

"""
    encode_dummies(d::Union{CrossSectionData,PanelData}, cols;
                   drop_first=true, ref=nothing, prefix=true, keep_original=false)
    encode_dummies(df::DataFrame, cols;
                   drop_first=true, ref=nothing, prefix=true, keep_original=false,
                   obs_id=nothing, id_col=nothing, weight_col=nothing,
                   obs_labels=nothing, weights=nothing, desc="",
                   vardesc=nothing, source_refs=Symbol[])

Expand categorical or discrete variable(s) `cols` into deterministic sorted
binary indicator columns. Missing or non-finite values propagate `NaN` across
all generated indicator columns for that variable rather than defaulting to
the omitted reference category.

# Arguments
- `d::Union{CrossSectionData,PanelData,DataFrame}`: source data container or `DataFrame`.
- `cols`: single column selector (`Int`, `Symbol`, `AbstractString`) or vector of selectors.

# Keyword Arguments
- `drop_first::Bool=true`: omit the first sorted category level to prevent collinearity with an intercept.
- `ref=nothing`: explicit reference category to omit (scalar for one column, or `Dict` mapping column name to reference level).
- `prefix::Bool=true`: prefix generated column names with `"<col>_<level>"` (`false` uses `"<level>"`).
- `keep_original::Bool=false`: retain original encoded numeric columns alongside the dummy columns.
- `obs_id=nothing`, `id_col=nothing`, `weight_col=nothing`, `obs_labels=nothing`, `weights=nothing`, `desc=""`, `vardesc=nothing`, `source_refs=Symbol[]`: optional metadata arguments when `d isa DataFrame`.

# Returns
- `CrossSectionData` when input is `CrossSectionData` or `DataFrame` (preserving `obs_labels` and `weights`), or `PanelData` when input is `PanelData`.

# Throws
- `ArgumentError`: if a column or `ref` level is missing, duplicate column names arise, a non-numeric `DataFrame` column is requested with `keep_original=true`, or zero columns remain.

# See Also
[`add_interactions`](@ref), [`add_polynomials`](@ref), [`bin_quantiles`](@ref)
"""
function encode_dummies(d::Union{CrossSectionData{T},PanelData{T}}, cols;
                        drop_first::Bool=true,
                        ref=nothing,
                        prefix::Bool=true,
                        keep_original::Bool=false) where {T}
    cidx = _resolve_vars_arg(d, cols)
    length(unique(cidx)) == length(cidx) ||
        throw(ArgumentError("encode_dummies received duplicate column selectors"))
    cset = Set(cidx)
    nr = nobs(d)

    names_out = String[]
    mats_out = Any[]
    vd_out = Dict{String,String}()
    tc_src = _container_tcode(d)
    tc_out = Int[]

    for j in 1:d.n_vars
        if keep_original || !(j in cset)
            nm = d.varnames[j]
            push!(names_out, nm)
            push!(mats_out, d.data[:, j:j])
            push!(tc_out, tc_src[j])
            if haskey(d.vardesc, nm)
                vd_out[nm] = d.vardesc[nm]
            end
        end
    end

    for j in cidx
        cname = d.varnames[j]
        ref_val = _resolve_ref_level(ref, cname, length(cidx))
        dnames, dmat, dvd = _encode_single_column(
            T, @view(d.data[:, j]), cname;
            drop_first=drop_first, ref_val=ref_val, prefix=prefix,
        )
        if isempty(dnames)
            @warn "Column '$cname' has only one category level; no dummy columns added after omitting reference"
            continue
        end
        _append_unique_columns!(names_out, mats_out, vd_out, dnames, dmat, dvd)
        append!(tc_out, ones(Int, length(dnames)))
    end

    isempty(names_out) && throw(ArgumentError("No columns remain after dummy encoding"))
    new_mat = _hcat_columns(T, nr, mats_out)
    return _rebuild_with_cols(d, new_mat, names_out, tc_out, vd_out)
end

function encode_dummies(df::DataFrame, cols;
                        drop_first::Bool=true,
                        ref=nothing,
                        prefix::Bool=true,
                        keep_original::Bool=false,
                        obs_id::Union{Vector{Int},Nothing}=nothing,
                        obs_labels::Union{AbstractVector{<:AbstractString},Nothing}=nothing,
                        weights::Union{AbstractVector{<:Real},Nothing}=nothing,
                        id_col::Union{Symbol,AbstractString,Nothing}=nothing,
                        weight_col::Union{Symbol,AbstractString,Nothing}=nothing,
                        desc::AbstractString="",
                        vardesc::Union{Dict{String,String},Nothing}=nothing,
                        source_refs::Vector{Symbol}=Symbol[])
    df_names = names(df)
    raw_cols = (cols isa Union{Symbol,AbstractString} || (cols isa Integer && !(cols isa Bool))) ? Any[cols] :
               cols isa AbstractVector ? collect(Any, cols) :
               throw(ArgumentError("Unsupported column selector type for DataFrame: $(typeof(cols))"))
    isempty(raw_cols) && throw(ArgumentError("cols must not be empty"))

    encode_names = String[]
    for c in raw_cols
        cname = if c isa Integer && !(c isa Bool)
            (1 <= c <= length(df_names)) || throw(BoundsError(df_names, Int(c)))
            df_names[Int(c)]
        elseif c isa Union{Symbol,AbstractString}
            nm = String(c)
            nm in df_names || throw(ArgumentError("Column '$nm' not found in DataFrame columns $df_names"))
            nm
        else
            throw(ArgumentError("Unsupported column selector: $c of type $(typeof(c))"))
        end
        cname in encode_names && throw(ArgumentError("encode_dummies received duplicate column '$cname'"))
        push!(encode_names, cname)
    end
    encode_set = Set(encode_names)

    id_name = id_col === nothing ? nothing : String(id_col)
    wt_name = weight_col === nothing ? nothing : String(weight_col)
    if id_name !== nothing && !(id_name in df_names)
        throw(ArgumentError("id_col '$id_name' not found in DataFrame columns $df_names"))
    end
    if wt_name !== nothing && !(wt_name in df_names)
        throw(ArgumentError("weight_col '$wt_name' not found in DataFrame columns $df_names"))
    end
    excluded = Set{String}()
    id_name !== nothing && push!(excluded, id_name)
    wt_name !== nothing && push!(excluded, wt_name)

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

    nr = nrow(df)
    names_out = String[]
    mats_out = Any[]
    vd_out = vardesc === nothing ? Dict{String,String}() : copy(vardesc)

    for nm in df_names
        nm in excluded && continue
        col = df[!, nm]
        et = Base.nonmissingtype(eltype(col))
        is_num = et <: Number && !(et <: Bool)
        if nm in encode_set
            if keep_original
                is_num || throw(ArgumentError(
                    "keep_original=true requires numeric column '$nm' when returning CrossSectionData"))
                vmat = Matrix{Float64}(undef, nr, 1)
                @inbounds for i in 1:nr
                    v = col[i]
                    vmat[i, 1] = ismissing(v) ? NaN : Float64(v)
                end
                push!(names_out, nm)
                push!(mats_out, vmat)
            end
        elseif is_num
            vmat = Matrix{Float64}(undef, nr, 1)
            @inbounds for i in 1:nr
                v = col[i]
                vmat[i, 1] = ismissing(v) ? NaN : Float64(v)
            end
            push!(names_out, nm)
            push!(mats_out, vmat)
        end
    end

    for cname in encode_names
        ref_val = _resolve_ref_level(ref, cname, length(encode_names))
        dnames, dmat, dvd = _encode_single_column(
            Float64, df[!, cname], cname;
            drop_first=drop_first, ref_val=ref_val, prefix=prefix,
        )
        if isempty(dnames)
            @warn "Column '$cname' has only one category level; no dummy columns added after omitting reference"
            continue
        end
        _append_unique_columns!(names_out, mats_out, vd_out, dnames, dmat, dvd)
    end

    isempty(names_out) && throw(ArgumentError("No columns remain after dummy encoding"))
    new_mat = _hcat_columns(Float64, nr, mats_out)
    return CrossSectionData(
        new_mat; varnames=names_out, obs_id=obs_id, obs_labels=lbls,
        weights=wts, desc=desc, vardesc=vd_out, source_refs=source_refs,
    )
end

# =============================================================================
# 2. add_interactions
# =============================================================================

function _normalize_interaction_specs(pairs)::Vector{Vector{Any}}
    specs = Vector{Any}[]
    if pairs isa Pair
        push!(specs, Any[pairs.first, pairs.second])
    elseif pairs isa Tuple
        length(pairs) >= 2 || throw(ArgumentError("Each interaction tuple must contain at least 2 variables"))
        push!(specs, Any[pairs...])
    elseif pairs isa AbstractVector
        isempty(pairs) && throw(ArgumentError("pairs must not be empty"))
        for p in pairs
            if p isa Pair
                push!(specs, Any[p.first, p.second])
            elseif p isa Tuple
                length(p) >= 2 || throw(ArgumentError("Each interaction tuple must contain at least 2 variables"))
                push!(specs, Any[p...])
            else
                throw(ArgumentError("Interaction element must be a Pair or Tuple, got $(typeof(p))"))
            end
        end
    else
        throw(ArgumentError("pairs must be a Pair, Tuple, or AbstractVector of Pairs/Tuples, got $(typeof(pairs))"))
    end
    return specs
end

"""
    add_interactions(d::Union{CrossSectionData,PanelData,TimeSeriesData}, pairs;
                     center=false, weighted=true)

Append interaction product columns (`"x1:x2"`, or multi-way `"x1:x2:x3"`) to
`d` without mutating the source container, populating descriptive `vardesc`
entries. Missing values (`NaN`) propagate cleanly.

# Arguments
- `d::Union{CrossSectionData,PanelData,TimeSeriesData}`: source container.
- `pairs`: single `Pair`/`Tuple`, or vector of `Pair`s/`Tuple`s specifying variable interactions.

# Keyword Arguments
- `center::Bool=false`: demean each component variable over finite observations before multiplying.
- `weighted::Bool=true`: use `d.weights` for centering when `d isa CrossSectionData && d.weights !== nothing`.

# Returns
- Independent container copy with interaction columns appended.

# Throws
- `ArgumentError`: if a variable is missing, a tuple has fewer than two elements, or an interaction column name collides with an existing variable.

# See Also
[`encode_dummies`](@ref), [`add_polynomials`](@ref), [`bin_quantiles`](@ref)
"""
function add_interactions(d::Union{CrossSectionData{T},PanelData{T},TimeSeriesData{T}}, pairs;
                          center::Bool=false,
                          weighted::Bool=true) where {T}
    specs = _normalize_interaction_specs(pairs)
    nr = nobs(d)
    w = (d isa CrossSectionData && weighted && d.weights !== nothing) ? d.weights : nothing
    means_cache = Dict{Int,Float64}()

    names_out = copy(d.varnames)
    tc_out = copy(_container_tcode(d))
    vd_out = copy(d.vardesc)
    new_cols = Matrix{T}(undef, nr, length(specs))
    new_names = Vector{String}(undef, length(specs))
    existing = Set(names_out)

    for (k, spec) in enumerate(specs)
        cidxs = Int[_resolve_col_index(d, v) for v in spec]
        cnames = String[d.varnames[j] for j in cidxs]
        iname = join(cnames, ":")
        iname in existing && throw(ArgumentError("Duplicate column name '$iname' generated"))
        push!(existing, iname)
        new_names[k] = iname
        vd_out[iname] = center ?
            "Centered interaction: $(join(cnames, " × "))" :
            "Interaction: $(join(cnames, " × "))"

        mus = if center
            Float64[get!(means_cache, j) do
                _weighted_mean_finite(@view(d.data[:, j]), w)
            end for j in cidxs]
        else
            zeros(Float64, length(cidxs))
        end

        @inbounds for i in 1:nr
            prod_val = 1.0
            for (m, j) in enumerate(cidxs)
                v = Float64(d.data[i, j])
                if !isfinite(v)
                    prod_val = NaN
                    break
                end
                prod_val *= (v - mus[m])
            end
            new_cols[i, k] = T(prod_val)
        end
    end

    append!(names_out, new_names)
    append!(tc_out, ones(Int, length(specs)))
    new_mat = hcat(d.data, new_cols)
    return _rebuild_with_cols(d, new_mat, names_out, tc_out, vd_out)
end

# =============================================================================
# 3. add_polynomials
# =============================================================================

function _orthogonal_poly_basis(x::AbstractVector, degree::Int)::Matrix{Float64}
    n = length(x)
    n >= degree + 1 || throw(DataValidationError(
        "Need at least $(degree + 1) finite observations for orthogonal polynomials of degree $degree, got $n"))
    mu = mean(x)
    s = std(x; corrected=false)
    (isfinite(s) && s > 0.0) || throw(DataValidationError(
        "Variable has zero variance; cannot construct orthogonal polynomials"))
    z = Float64[(Float64(xi) - mu) / s for xi in x]

    Q = Matrix{Float64}(undef, n, degree + 1)
    inv_sqn = 1.0 / sqrt(Float64(n))
    @inbounds for i in 1:n
        Q[i, 1] = inv_sqn
    end

    w = Vector{Float64}(undef, n)
    for p in 1:degree
        @inbounds for i in 1:n
            w[i] = z[i] * Q[i, p]
        end
        # Double-pass Modified Gram-Schmidt for machine-precision orthogonality
        for _ in 1:2
            for j in 1:p
                proj = 0.0
                @inbounds for i in 1:n
                    proj += Q[i, j] * w[i]
                end
                @inbounds for i in 1:n
                    w[i] -= proj * Q[i, j]
                end
            end
        end
        nrm = norm(w)
        (isfinite(nrm) && nrm > 1e-12) || throw(DataValidationError(
            "Variable lacks enough distinct finite values for orthogonal polynomials of degree $degree"))
        inv_nrm = 1.0 / nrm
        @inbounds for i in 1:n
            Q[i, p + 1] = w[i] * inv_nrm
        end
    end
    return Q[:, 3:(degree + 1)]
end

"""
    add_polynomials(d::Union{CrossSectionData,PanelData,TimeSeriesData}, vars;
                    degree=2, orthogonal=false)

Append polynomial basis columns `"x^2"`, ..., `"x^degree"` for each variable in
`vars` without mutating `d`. When `orthogonal=true`, uses double-pass Modified
Gram-Schmidt over standardized finite observations so the added polynomial columns
are unit-norm, mutually orthogonal, and orthogonal to both a constant and `x`.

# Arguments
- `d::Union{CrossSectionData,PanelData,TimeSeriesData}`: source container.
- `vars`: single column selector or vector of column selectors.

# Keyword Arguments
- `degree::Int=2`: maximum polynomial degree (must satisfy `degree >= 2`).
- `orthogonal::Bool=false`: construct empirical orthonormal polynomials when `true`.

# Returns
- Independent container copy with polynomial columns appended and `vardesc` populated.

# Throws
- `ArgumentError`: if `degree < 2`, a variable is missing, or a generated name collides with an existing column.
- `DataValidationError`: if `orthogonal=true` and a variable lacks enough distinct finite values.

# See Also
[`add_interactions`](@ref), [`encode_dummies`](@ref), [`bin_quantiles`](@ref)
"""
function add_polynomials(d::Union{CrossSectionData{T},PanelData{T},TimeSeriesData{T}}, vars;
                         degree::Int=2,
                         orthogonal::Bool=false) where {T}
    degree >= 2 || throw(ArgumentError("degree must be >= 2, got $degree"))
    cidx = _resolve_vars_arg(d, vars)
    nr = nobs(d)
    n_add_per = degree - 1

    names_out = copy(d.varnames)
    tc_out = copy(_container_tcode(d))
    vd_out = copy(d.vardesc)
    existing = Set(names_out)
    new_names = String[]
    mats_out = Any[d.data]

    for j in cidx
        vname = d.varnames[j]
        col_names = Vector{String}(undef, n_add_per)
        for p in 2:degree
            pname = "$(vname)^$(p)"
            pname in existing && throw(ArgumentError("Duplicate column name '$pname' generated"))
            push!(existing, pname)
            col_names[p - 1] = pname
            vd_out[pname] = orthogonal ?
                "Orthogonal polynomial term (degree $p): $vname" :
                "Polynomial term: $(vname)^$(p)"
        end

        pmat = fill(T(NaN), nr, n_add_per)
        if orthogonal
            fidx = findall(isfinite, @view(d.data[:, j]))
            xf = Float64[Float64(d.data[i, j]) for i in fidx]
            Q = _orthogonal_poly_basis(xf, degree)
            @inbounds for p in 1:n_add_per, (pos, i) in enumerate(fidx)
                pmat[i, p] = T(Q[pos, p])
            end
        else
            @inbounds for i in 1:nr
                xi = Float64(d.data[i, j])
                if isfinite(xi)
                    pow_val = xi
                    for p in 2:degree
                        pow_val *= xi
                        pmat[i, p - 1] = T(pow_val)
                    end
                end
            end
        end

        append!(new_names, col_names)
        push!(mats_out, pmat)
    end

    append!(names_out, new_names)
    append!(tc_out, ones(Int, length(new_names)))
    new_mat = _hcat_columns(T, nr, mats_out)
    return _rebuild_with_cols(d, new_mat, names_out, tc_out, vd_out)
end

# =============================================================================
# 4. bin_quantiles
# =============================================================================

function _assign_weighted_quantile_bins!(out::Vector{T}, x::AbstractVector,
                                         rows::AbstractVector{Int}, n_bins::Int,
                                         w::Union{Nothing,AbstractVector},
                                         labels::Symbol) where {T<:AbstractFloat}
    frows = Int[]
    @inbounds for i in rows
        xi = Float64(x[i])
        if isfinite(xi)
            if w === nothing
                push!(frows, i)
            else
                wi = Float64(w[i])
                (isfinite(wi) && wi >= 0.0) && push!(frows, i)
            end
        end
    end
    isempty(frows) && return nothing

    # Sort finite rows by value and collapse exact ties so tied values share one bin
    order = sortperm(frows; by=i -> Float64(x[i]))
    sorted_rows = frows[order]

    total_w = 0.0
    @inbounds for i in sorted_rows
        total_w += w === nothing ? 1.0 : Float64(w[i])
    end
    total_w > 0.0 || throw(DataValidationError("Total weight for finite observations in bin_quantiles must be positive"))

    bin_ids = Vector{Int}(undef, length(sorted_rows))
    cum_w = 0.0
    k = 1
    m = length(sorted_rows)
    while k <= m
        v = Float64(x[sorted_rows[k]])
        grp_w = 0.0
        k_end = k
        while k_end <= m && Float64(x[sorted_rows[k_end]]) == v
            grp_w += w === nothing ? 1.0 : Float64(w[sorted_rows[k_end]])
            k_end += 1
        end
        cum_lo = cum_w / total_w
        b = clamp(floor(Int, cum_lo * n_bins + 1e-12) + 1, 1, n_bins)
        @inbounds for s in k:(k_end - 1)
            bin_ids[s] = b
        end
        cum_w += grp_w
        k = k_end
    end

    if labels === :index
        @inbounds for s in 1:m
            out[sorted_rows[s]] = T(bin_ids[s])
        end
    else
        wsum = zeros(Float64, n_bins)
        wxsum = zeros(Float64, n_bins)
        cnt = zeros(Int, n_bins)
        xsum = zeros(Float64, n_bins)
        @inbounds for s in 1:m
            i = sorted_rows[s]
            b = bin_ids[s]
            xi = Float64(x[i])
            wi = w === nothing ? 1.0 : Float64(w[i])
            wsum[b] += wi
            wxsum[b] += wi * xi
            cnt[b] += 1
            xsum[b] += xi
        end
        mids = Vector{T}(undef, n_bins)
        @inbounds for b in 1:n_bins
            mids[b] = wsum[b] > 0.0 ? T(wxsum[b] / wsum[b]) :
                      cnt[b] > 0 ? T(xsum[b] / cnt[b]) : T(NaN)
        end
        @inbounds for s in 1:m
            out[sorted_rows[s]] = mids[bin_ids[s]]
        end
    end
    return nothing
end

"""
    bin_quantiles(d::Union{CrossSectionData,PanelData}, var, n_bins::Int=5;
                  by=nothing, weights=nothing, labels=:index, name=nothing)

Assign empirical-CDF quantile bins (respecting survey weights and exact value
ties) for variable `var`, appending the binned column to a copy of `d`.
Non-finite (`NaN`/`Inf`) entries remain `NaN`.

# Arguments
- `d::Union{CrossSectionData,PanelData}`: source container.
- `var`: variable selector (`Int`, `Symbol`, or `AbstractString`).
- `n_bins::Int=5`: number of quantile bins (must satisfy `n_bins >= 2`).

# Keyword Arguments
- `by::Union{Nothing,Symbol}=nothing`: on [`PanelData`](@ref), `:time` computes within-period cross-sectional bins and `:group` computes within-entity bins.
- `weights::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional non-negative observation weights (defaults to `d.weights` on [`CrossSectionData`](@ref) when present).
- `labels::Symbol=:index`: `:index` writes bin numbers `1..n_bins`; `:midpoint` writes each bin's weighted mean.
- `name::Union{Nothing,String}=nothing`: output column name (defaults to `"<var>_q<n_bins>"`).

# Returns
- Independent container copy with the quantile-bin column appended.

# Throws
- `ArgumentError`: if `n_bins < 2`, `labels` or `by` is invalid, `by` is used on `CrossSectionData`, weights are boolean/wrong-length, or the output column name already exists.
- `DataValidationError`: if weights are negative/non-finite or total finite weight is not positive.

# See Also
[`encode_dummies`](@ref), [`add_interactions`](@ref), [`add_polynomials`](@ref)
"""
function bin_quantiles(d::Union{CrossSectionData{T},PanelData{T}}, var, n_bins::Int=5;
                       by::Union{Nothing,Symbol}=nothing,
                       weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       labels::Symbol=:index,
                       name::Union{Nothing,String}=nothing) where {T}
    n_bins >= 2 || throw(ArgumentError("n_bins must be >= 2, got $n_bins"))
    labels in (:index, :midpoint) ||
        throw(ArgumentError("labels must be :index or :midpoint, got :$labels"))
    if d isa CrossSectionData
        by === nothing || throw(ArgumentError("`by` grouping is only supported on PanelData, got :$by"))
    else
        by in (nothing, :time, :group) ||
            throw(ArgumentError("`by` must be nothing, :time, or :group, got :$by"))
    end

    j = _resolve_col_index(d, var)
    vname = d.varnames[j]
    out_name = something(name, "$(vname)_q$(n_bins)")
    out_name in d.varnames && throw(ArgumentError("Duplicate column name '$out_name'"))

    nr = nobs(d)
    w = if weights !== nothing
        (eltype(weights) === Bool || any(x -> x isa Bool, weights)) &&
            throw(ArgumentError("weights must be numeric, not Bool"))
        length(weights) == nr || throw(ArgumentError("weights length ($(length(weights))) must match nobs ($nr)"))
        wv = Float64[Float64(x) for x in weights]
        all(x -> isfinite(x) && x >= 0.0, wv) ||
            throw(DataValidationError("weights must be finite and non-negative"))
        wv
    elseif d isa CrossSectionData && d.weights !== nothing
        d.weights
    else
        nothing
    end

    x = @view d.data[:, j]
    bins = fill(T(NaN), nr)
    if by === nothing
        _assign_weighted_quantile_bins!(bins, x, 1:nr, n_bins, w, labels)
    elseif by === :time
        pd = d::PanelData{T}
        groups_map = Dict{Int,Vector{Int}}()
        @inbounds for i in 1:nr
            push!(get!(groups_map, pd.time_id[i], Int[]), i)
        end
        for rows in values(groups_map)
            _assign_weighted_quantile_bins!(bins, x, rows, n_bins, w, labels)
        end
    else
        pd = d::PanelData{T}
        groups_map = Dict{Int,Vector{Int}}()
        @inbounds for i in 1:nr
            push!(get!(groups_map, pd.group_id[i], Int[]), i)
        end
        for rows in values(groups_map)
            _assign_weighted_quantile_bins!(bins, x, rows, n_bins, w, labels)
        end
    end

    names_out = vcat(d.varnames, [out_name])
    tc_out = vcat(_container_tcode(d), [1])
    vd_out = copy(d.vardesc)
    vd_out[out_name] = "Quantile bin ($n_bins bins, $labels) of $vname" *
        (by === nothing ? "" : " by $by")
    new_mat = hcat(d.data, reshape(bins, :, 1))
    return _rebuild_with_cols(d, new_mat, names_out, tc_out, vd_out)
end
