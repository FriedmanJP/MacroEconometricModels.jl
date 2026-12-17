# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Six universal parametric contract harnesses (`TEST-02`, #1019) verifying
cross-cutting package invariants across all 11 pillars:

1. `contract_statsapi(m)` — `StatsAPI.jl` dimension parity, `coeftable`, `fitted`/`residuals`
2. `contract_tables(x)` — `Tables.jl` column/row access, O(1) `schema`, `DataFrame`, RFC-4180 `write_csv`
3. `contract_serialization_v2(x)` — JLD2 v2 `save_model`/`model_info`/`load_model`, SHA-256 tamper, bundles, consumers
4. `contract_repro(x, sources...)` — `ReproManifest`, primitive-only settings, `export_manifest`, `reproduce`, 1T==NT
5. `contract_reporting(x)` — tri-backend `:text`/`:latex`/`:html` parity, zero `stdout` leak, `_manifest_footer`
6. `contract_plotting(x)` — in-memory HTML/fragment, strict embedded JSON, `:default`/`:dark` pure-Julia `PX` SVG XML
"""
module TestContracts

using Test, Random, LinearAlgebra, Statistics, DataFrames, StatsAPI, Tables, JLD2, TOML
using MacroEconometricModels

export contract_statsapi, contract_tables, contract_serialization_v2,
       contract_repro, contract_reporting, contract_plotting,
       ContractEntry, run_contract_entry, _deep_equal

const _MEM = MacroEconometricModels
const _TRADEMARK_RE = r"\b(?:Stata(?!\s+Journal)|EViews|MATLAB|Gretl|OxMetrics|SPSS|RATS)\b"

# =============================================================================
# Introspection & structural equality helpers
# =============================================================================

function _has_own_method(f::Function, args::Tuple)
    sig = Tuple{map(typeof, args)...}
    hasmethod(f, sig) || return false
    return which(f, sig).module === _MEM
end
_has_own_method(f::Function, x) = _has_own_method(f, (x,))

function _has_specific_reproduce(x, source_args...)
    sig = Tuple{typeof(x), map(typeof, source_args)...}
    hasmethod(reproduce, sig) || return false
    m = which(reproduce, sig)
    return m.sig != Tuple{typeof(reproduce), Any}
end

"""
    _deep_equal(a, b; skip=()) -> Bool

Recursive, NaN-aware structural equality over public fields of package structs,
arrays, dicts, named tuples, ranges, and tuples.
"""
function _deep_equal(a, b; skip::Tuple=())
    a === nothing && return b === nothing
    a isa Missing && return b isa Missing
    a isa Function && return b isa Function
    a isa _MEM._SSPlanCache && return b isa _MEM._SSPlanCache
    a isa _MEM._BlockKernelCache && return b isa _MEM._BlockKernelCache
    if a isa Expr
        b isa Expr || return false
        return Base.remove_linenums!(deepcopy(a)) == Base.remove_linenums!(deepcopy(b))
    end
    if a isa Number
        b isa Number || return false
        (isnan(a) && isnan(b)) && return true
        return a == b
    end
    (a isa AbstractString || a isa Symbol || a isa Enum || a isa Bool) && return isequal(a, b)
    if a isa NamedTuple
        b isa NamedTuple || return false
        (keys(a) === keys(b) || keys(a) == keys(b)) || return false
        return all(_deep_equal(a[k], b[k]; skip=skip) for k in keys(a))
    end
    a isa AbstractRange && return isequal(a, b)
    if a isa AbstractArray
        b isa AbstractArray || return false
        size(a) == size(b) || return false
        return all(_deep_equal(a[i], b[i]; skip=skip) for i in eachindex(a))
    end
    if a isa AbstractDict
        b isa AbstractDict || return false
        Set(keys(a)) == Set(keys(b)) || return false
        return all(_deep_equal(a[k], b[k]; skip=skip) for k in keys(a))
    end
    a isa Tuple && return length(a) == length(b) &&
        all(_deep_equal(a[i], b[i]; skip=skip) for i in eachindex(a))
    if isstructtype(typeof(a)) && parentmodule(typeof(a)) === _MEM
        typeof(a).name === typeof(b).name || return false
        for f in fieldnames(typeof(a))
            f in skip && continue
            _deep_equal(getfield(a, f), getfield(b, f); skip=skip) || return false
        end
        return true
    end
    return isequal(a, b)
end

function _from_serializable_is_generic(::Type{T}) where {T}
    return which(_MEM._from_serializable, Tuple{Type{T}, AbstractDict, Int}).sig isa UnionAll &&
           which(_MEM.serial_construct, Tuple{Type{T}, NamedTuple}).sig isa UnionAll
end

function _check_generic_construct(m)
    T = typeof(m)
    Tw = Base.typename(T).wrapper
    haskey(_MEM._SERIALIZABLE_TYPES, string(nameof(T))) || return nothing
    _from_serializable_is_generic(Tw) || return nothing
    args = Any[getfield(m, i) for i in 1:nfields(m)]
    rebuilt = _MEM._generic_construct(Tw, args)
    @test typeof(rebuilt).name === T.name
    return nothing
end

include(joinpath(@__DIR__, "contract_parsers.jl"))

# =============================================================================
# 1. contract_statsapi (#1011)
# =============================================================================

"""
    contract_statsapi(m; check_decomp=:auto, atol=1e-5)

Universal `StatsAPI.jl` contract gate verifying `isfitted`, `nobs`, `coef`,
`coefnames`, `islinear`, `vcov`, `stderror`, `confint`, `coeftable`, `fitted`,
`residuals`, and `fitted + residuals ≈ response` where defined.
"""
_all_isfinite(x::Number) = isfinite(x)
_all_isfinite(x) = all(_all_isfinite, x)

function contract_statsapi(m; check_decomp::Union{Bool,Symbol}=:auto, atol::Real=1e-5)
    @test StatsAPI.isfitted(m) === true
    if _has_own_method(StatsAPI.nobs, m)
        @test StatsAPI.nobs(m) > 0
    end
    b = StatsAPI.coef(m)
    nb = length(b)
    @test nb >= 1
    if _has_own_method(StatsAPI.coefnames, m)
        cn = StatsAPI.coefnames(m)
        @test cn isa AbstractVector{<:AbstractString}
        @test length(cn) == nb
        @test all(!isempty, cn)
    end
    @test StatsAPI.islinear(m) isa Bool

    finite_b = _all_isfinite(b)
    has_vcov = _has_own_method(StatsAPI.vcov, m)
    V_mat = false
    if m isa Union{RDDResult, EventStudyLP, LPDiDResult}
        # ADR-02: models without estimated cross-parameter covariance reject vcov() honestly
        @test_throws ArgumentError StatsAPI.vcov(m)
    elseif has_vcov
        V = StatsAPI.vcov(m)
        if V isa AbstractMatrix
            V_mat = true
            @test size(V) == (nb, nb)
            if finite_b
                @test all(v -> !isnan(v) && v >= -1e-10, diag(V))
            end
        elseif V isa AbstractVector{<:AbstractMatrix}
            @test !isempty(V)
            for Vk in V
                isempty(Vk) && continue
                @test size(Vk, 1) == size(Vk, 2)
                if finite_b
                    @test all(v -> !isnan(v) && v >= -1e-10, diag(Vk))
                end
            end
        end
    end
    has_se = _has_own_method(StatsAPI.stderror, m) || (has_vcov && V_mat)
    if has_se
        se = StatsAPI.stderror(m)
        @test length(se) == nb
        if finite_b
            @test all(s -> !isnan(s) && s >= 0, se)
        end
    end
    if _has_own_method(StatsAPI.confint, m)
        ci = StatsAPI.confint(m)
        if ndims(ci) == 2
            @test size(ci) == (nb, 2)
            @test all(i -> !(isfinite(ci[i, 1]) && isfinite(ci[i, 2])) ||
                           ci[i, 1] <= ci[i, 2] + 1e-10, 1:nb)
        elseif ndims(ci) == 3
            @test size(ci, 2) == 2
            @test size(ci, 1) * size(ci, 3) == nb
            @test all(k -> all(i -> !(isfinite(ci[i, 1, k]) && isfinite(ci[i, 2, k])) ||
                                    ci[i, 1, k] <= ci[i, 2, k] + 1e-10, 1:size(ci, 1)),
                      1:size(ci, 3))
        end
    end
    if _has_own_method(StatsAPI.coef, m) && _has_own_method(StatsAPI.coeftable, m)
        ct = StatsAPI.coeftable(m)
        @test ct isa ModelCoefTable
        @test Tables.istable(ct)
        @test length(ct.cols) == length(ct.colnms)
        @test all(col -> length(col) == length(ct.rownms), ct.cols)
        @test !isempty(sprint(show, ct))
    end

    has_fit = _has_own_method(StatsAPI.fitted, m)
    has_res = _has_own_method(StatsAPI.residuals, m)
    has_fit && (@test StatsAPI.fitted(m) !== nothing)
    has_res && (@test StatsAPI.residuals(m) !== nothing)

    do_decomp = check_decomp === true || (
        check_decomp === :auto && StatsAPI.islinear(m) &&
        has_fit && has_res && _has_own_method(StatsAPI.response, m) &&
        !(m isa Union{PanelRegModel, PanelIVModel, LPModel, LPIVModel,
                      SmoothLPModel, StateLPModel, PropensityLPModel,
                      SURModel, ThreeSLSModel, FAVARModel, VECMModel,
                      ARDLModel, NARDLModel, CointRegModel})
    )
    if do_decomp
        fit_v = StatsAPI.fitted(m)
        res_v = StatsAPI.residuals(m)
        resp_v = StatsAPI.response(m)
        if fit_v isa AbstractVecOrMat{<:Number} && res_v isa AbstractVecOrMat{<:Number} &&
           resp_v isa AbstractVecOrMat{<:Number} && size(fit_v) == size(res_v) &&
           size(resp_v, 2) == size(fit_v, 2) && size(resp_v, 1) >= size(fit_v, 1)
            resp_eff = resp_v isa AbstractVector ?
                resp_v[(end - length(fit_v) + 1):end] :
                resp_v[(end - size(fit_v, 1) + 1):end, :]
            @test isapprox(fit_v .+ res_v, resp_eff; rtol=1e-4, atol=atol)
        end
    end
    return m
end

# =============================================================================
# 2. contract_tables (#1010)
# =============================================================================

"""
    contract_tables(x; check_o1_schema=:auto)

Universal `Tables.jl` contract gate verifying `istable`, `columnaccess`,
`rowaccess`, O(1) `schema` (for data containers & O(1)-schema models),
`DataFrame(x)` materialization, and RFC-4180 `write_csv` round-trip.
"""
function contract_tables(x; check_o1_schema::Union{Bool,Symbol}=:auto)
    T = typeof(x)
    @test Tables.istable(x) === true
    @test Tables.istable(T) === true
    @test Tables.columnaccess(T) === true
    @test Tables.rowaccess(T) === true

    cols = Tables.columns(x)
    cnames = collect(Tables.columnnames(cols))
    @test !isempty(cnames)

    sch = Tables.schema(x)
    @test sch isa Tables.Schema
    @test collect(sch.names) == cnames

    do_o1 = check_o1_schema === true || (
        check_o1_schema === :auto &&
        x isa Union{TimeSeriesData, CrossSectionData, PanelData, IOData,
                    DataSummary, DataDiagnostic, VARModel, ObservableSearchResult}
    )
    if do_o1
        Tables.schema(x)  # warm up JIT
        # O(1) in row count (bounded linearly by column-tuple metadata only, never row data)
        @test (@allocated Tables.schema(x)) <= 512 + 256 * length(cnames)
    end

    df = DataFrame(x)
    @test df isa DataFrame
    @test ncol(df) == length(cnames)
    @test length(collect(Tables.rows(x))) == nrow(df)

    ref_cols = Tables.columns(_MEM._tabular(x))
    ref_names = collect(Tables.columnnames(ref_cols))
    ref_nrow = isempty(ref_names) ? 0 : length(Tables.getcolumn(ref_cols, ref_names[1]))
    mktempdir() do dir
        csv_path = joinpath(dir, "table.csv")
        @test write_csv(x, csv_path) == csv_path
        @test isfile(csv_path)
        records = _parse_rfc4180_csv(read(csv_path, String))
        @test length(records) == ref_nrow + 1
        @test records[1] == String[string(c) for c in ref_names]
    end
    return df
end

# =============================================================================
# 3. contract_serialization_v2 (#1008)
# =============================================================================

"""
    contract_serialization_v2(x; mode=:standard, skip_fields=Symbol[], check_consumers=true)

Universal Serial v2 contract gate verifying registry membership, generic
construction, plain payload + SHA-256 header, atomic JLD2 `save_model` ->
`model_info` -> `load_model` field-type & numerical parity, plus (for
`mode=:full`) corrupt-payload `model_info` survival, SHA-256 tamper rejection,
bundle selective load, and post-load consumer checks (`report`, `Tables`,
`plot_result`, `predict`).
"""
function contract_serialization_v2(x; mode::Symbol=:standard,
                                   skip_fields::Vector{Symbol}=Symbol[],
                                   check_consumers::Bool=true,
                                   plot_kwargs::NamedTuple=(;))
    T = typeof(x)
    tname = string(nameof(T))
    @test haskey(_MEM._SERIALIZABLE_TYPES, tname)
    @test !haskey(_MEM._SERIALIZATION_EXCLUDED, tname)
    _check_generic_construct(x)

    c = _MEM._build_container(x)
    _MEM._assert_plain_payload(c)
    hdr, _ = _MEM._split_header_payload(c)
    @test hdr["format_version"] == SERIALIZATION_FORMAT_VERSION == 2
    @test haskey(hdr, "payload_sha256") && ncodeunits(hdr["payload_sha256"]) == 64

    x2 = mktempdir() do dir
        path = joinpath(dir, "model.jld2")
        save_model(x, path)
        info = model_info(path)
        @test info["type"] == tname
        @test info["format_version"] == 2
        @test info["bundle"] === false

        loaded = load_model(path)
        @test typeof(loaded).name === T.name
        for f in fieldnames(T)
            f in skip_fields && continue
            @test _deep_equal(getfield(x, f), getfield(loaded, f))
        end

        if mode === :full
            # Corrupt payload: O(1) model_info survives, SHA-256 rejects load_model
            tampered = joinpath(dir, "tampered.jld2")
            cp(path, tampered)
            JLD2.jldopen(tampered, "r+") do f
                delete!(f, "payload")
                f["payload"] = Dict{String,Any}("__tampered__" => true)
            end
            tinfo = model_info(tampered)
            @test tinfo["type"] == tname
            @test tinfo["format_version"] == 2
            @test_throws SerializationError load_model(tampered)

            # Bundle save_model + list_bundle_keys + selective load_model(path, key)
            bpath = joinpath(dir, "bundle.jld2")
            save_model(Dict("target" => x, "extra" => x), bpath; note="contract")
            @test list_bundle_keys(bpath) == ["extra", "target"]
            xb = load_model(bpath, "target")
            @test typeof(xb).name === T.name
            for f in fieldnames(T)
                f in skip_fields && continue
                @test _deep_equal(getfield(x, f), getfield(xb, f))
            end
        end
        loaded
    end

    if check_consumers && isempty(skip_fields)
        has_rep = _has_own_method(report, (IOBuffer(), x))
        has_show = _has_own_method(Base.show, (IOBuffer(), x))
        if has_rep || has_show
            render_txt(v) = has_rep ? sprint(io -> report(io, v)) : sprint(show, v)
            with_display_backend(:text) do
                @test render_txt(x) == render_txt(x2)
            end
        end
        if Tables.istable(T)
            @test isequal(DataFrame(x), DataFrame(x2))
        end
        if mode === :full && _has_own_method(plot_result, x)
            pa, pb = _MEM._with_plot_id_lock() do
                c0 = _MEM._get_plot_counter()
                p1 = plot_result(x; plot_kwargs...)
                _MEM._set_plot_counter!(c0)
                p2 = plot_result(x2; plot_kwargs...)
                p1, p2
            end
            @test pa.html == pb.html
        end
        if _has_own_method(StatsAPI.predict, x)
            @test _deep_equal(StatsAPI.predict(x), StatsAPI.predict(x2))
        end
    end
    return x2
end

# =============================================================================
# 4. contract_repro (#1009)
# =============================================================================

"""
    contract_repro(x, source_args...; check_reproduce=:auto, parallel_fn=nothing)

Universal Repro v2 contract gate verifying `has_manifest`, trailing `:manifest`
field, primitive-only `settings`, 64-hex `data_sha256`, `export_manifest`
TOML/JSON validity, `diff_manifests`, `repro_script`, exact `reproduce` parity,
and `1T == NT` invariance for parallel algorithms.
"""
function contract_repro(x, source_args...;
                        check_reproduce::Union{Bool,Symbol}=:auto,
                        parallel_fn::Union{Nothing,Function}=nothing)
    @test has_manifest(x) === true
    m = manifest(x)
    @test m isa ReproManifest
    @test fieldnames(typeof(x))[end] === :manifest

    @test m.settings isa Dict{String,Any}
    for (_, v) in m.settings
        @test _MEM._is_primitive_setting_value(v)
        @test !(v isa AbstractMacroData)
        @test !(v isa AbstractMatrix)
        @test !(v isa AbstractArray && length(v) > 64)
        @test !(isstructtype(typeof(v)) && parentmodule(typeof(v)) === _MEM && !(v isa Enum))
    end

    m.data_sha256 !== nothing && (@test occursin(r"^[0-9a-f]{64}$", m.data_sha256))
    m.spec_sha256 !== nothing && (@test occursin(r"^[0-9a-f]{64}$", m.spec_sha256))

    mktempdir() do dir
        tp = joinpath(dir, "manifest.toml")
        export_manifest(x, tp)
        dt = TOML.parsefile(tp)
        @test dt isa Dict
        @test dt["package_version"] == m.package_version
        @test dt["julia_version"] == m.julia_version

        jp = joinpath(dir, "manifest.json")
        export_manifest(x, jp)
        dj = _parse_strict_json(read(jp, String))
        @test dj isa AbstractDict
        @test dj["package_version"] == m.package_version
        @test dj["julia_version"] == m.julia_version
    end

    @test isempty(diff_manifests(x, x))
    @test !isempty(repro_script(x))

    do_repro = check_reproduce === true || (
        check_reproduce === :auto && m.seed !== nothing &&
        _has_specific_reproduce(x, source_args...)
    )
    if do_repro
        rep = reproduce(x, source_args...)
        @test rep isa ReproReport
        if check_reproduce === true
            @test rep.matched === true
            @test all(d -> d.matched, rep.fields)
        else
            @test rep.matched === true || (isempty(source_args) && rep.matched === missing)
            @test all(d -> d.matched, rep.fields)
        end
    end

    if parallel_fn !== nothing
        r_nt = parallel_fn()
        r_1t = _MEM._with_parallel_region(() -> parallel_fn())
        @test _deep_equal(r_1t, r_nt; skip=(:manifest,))
    end
    return m
end

# =============================================================================
# 5. contract_reporting (RPT + #1012)
# =============================================================================

"""
    contract_reporting(x; expect_table=:auto, check_stdout=true)

Universal reporting contract gate verifying 2-arg `report(io, x)`, zero
`stdout` leakage, tri-backend `:text`/`:latex`/`:html` parity, opt-in
`_manifest_footer` under `repro=true`, and `coeftable` column consistency.
"""
function contract_reporting(x; expect_table::Union{Bool,Symbol}=:auto,
                            check_stdout::Bool=true)
    @test _has_own_method(report, (IOBuffer(), x))

    if check_stdout
        buf = IOBuffer()
        leaked = _capture_stdout_bytes() do
            with_display_backend(:text) do
                report(buf, x)
            end
        end
        @test position(buf) > 0
        @test isempty(leaked)
    end

    s_txt = with_display_backend(:text) do
        sprint(io -> report(io, x))
    end
    @test !isempty(strip(s_txt))
    @test !occursin(_TRADEMARK_RE, s_txt)
    @test !occursin(r"-0\.0+(?![0-9])", s_txt)

    s_tex = with_display_backend(:latex) do
        sprint(io -> report(io, x))
    end
    @test !isempty(strip(s_tex))

    s_html = with_display_backend(:html) do
        sprint(io -> report(io, x))
    end
    @test !isempty(strip(s_html))

    is_tbl = expect_table === true || (
        expect_table === :auto &&
        (occursin("\\begin{tabular}", s_tex) || occursin("<table", s_html))
    )
    if is_tbl
        @test occursin("\\begin{tabular}", s_tex)
        @test occursin("\\toprule", s_tex) || occursin("\\midrule", s_tex)
        @test occursin("\\bottomrule", s_tex)
        @test !occursin("═", s_tex)
        @test occursin("<table", s_html)
        @test count("<table", s_html) == count("</table>", s_html)
    end

    if has_manifest(x)
        @test !occursin("Reproducibility: seed=", s_txt)
        s_repro = with_display_backend(:text) do
            sprint(io -> report(io, x; repro=true))
        end
        @test occursin("Reproducibility: seed=", s_repro)
    end

    if _has_own_method(StatsAPI.coef, x) && _has_own_method(StatsAPI.coeftable, x)
        ct = StatsAPI.coeftable(x)
        @test length(ct.cols) == length(ct.colnms)
        @test all(col -> length(col) == length(ct.rownms), ct.cols)
    end
    return s_txt
end

# =============================================================================
# 6. contract_plotting (PX + PDES)
# =============================================================================

"""
    contract_plotting(x; plot_kwargs...)

Universal plotting contract gate verifying `PlotOutput` HTML/fragment, offline
self-containment, strict embedded JSON literals, and `:default`/`:dark` pure-Julia
`PX` static SVG XML well-formedness — 100% in memory with zero disk temp-file churn.
"""
function contract_plotting(x; plot_kwargs...)
    p = plot_result(x; plot_kwargs...)
    @test p isa PlotOutput
    @test length(p.html) >= 500
    @test startswith(lstrip(p.html), "<!DOCTYPE html>")
    @test occursin("append('svg')", p.html)
    @test !isempty(p.fragment) && !occursin("<!DOCTYPE", p.fragment)

    # Offline self-containment (no external http(s) src/href)
    for m in eachmatch(r"(?:src|href)\s*=\s*[\"']([^\"']+)[\"']", p.html)
        u = m.captures[1]
        @test !(startswith(u, "http://") || startswith(u, "https://"))
    end

    # Strict JSON validation across all embedded data literals
    for (_, lit) in _extract_json_blocks(p.html)
        err = nothing
        try
            _parse_strict_json(lit)
        catch e
            err = sprint(showerror, e)
        end
        @test err === nothing
    end

    # Pure-Julia PX structured scene spec & :default / :dark SVG XML checks
    @test p.spec !== nothing
    svg_def = render_svg(p; theme=:default)
    svg_dark = render_svg(p; theme=:dark)
    _assert_svg_xml_wellformed(svg_def)
    _assert_svg_xml_wellformed(svg_dark)
    @test svg_def != svg_dark
    return p
end

# =============================================================================
# Declarative 1-line contract registration runner
# =============================================================================

struct ContractEntry
    pillar::Symbol
    name::String
    build::Function
    serial::Bool
    serial_mode::Symbol
    skip_fields::Vector{Symbol}
    statsapi::Union{Bool,Symbol}
    check_decomp::Union{Bool,Symbol}
    tables::Union{Bool,Symbol}
    repro::Union{Bool,Symbol}
    repro_sources::Function
    parallel_fn::Union{Nothing,Function}
    reporting::Union{Bool,Symbol}
    reporting_table::Union{Bool,Symbol}
    plotting::Union{Bool,Symbol}
    plot_kwargs::NamedTuple
end

function _run_contract_entry_impl(e::ContractEntry)
    @testset "$(e.pillar)/$(e.name)" begin
        obj = _MEM._suppress_warnings() do
            e.build()
        end
        @test string(nameof(typeof(obj))) == e.name

        if e.serial
            contract_serialization_v2(obj; mode=e.serial_mode, skip_fields=e.skip_fields,
                                      plot_kwargs=e.plot_kwargs)
        end
        if e.statsapi === true || (e.statsapi === :auto &&
                obj isa _MEM._MEM_STAT_MODEL_UNION && _has_own_method(StatsAPI.coef, obj))
            contract_statsapi(obj; check_decomp=e.check_decomp)
        end
        if e.tables === true || (e.tables === :auto && Tables.istable(typeof(obj)))
            contract_tables(obj)
        end
        if e.repro === true || (e.repro === :auto && has_manifest(obj))
            contract_repro(obj, e.repro_sources()...;
                           check_reproduce=(e.repro === true ? true : :auto),
                           parallel_fn=e.parallel_fn)
        end
        if e.reporting === true || (e.reporting === :auto && _has_own_method(report, (IOBuffer(), obj)))
            contract_reporting(obj; expect_table=e.reporting_table)
        end
        if e.plotting === true || (e.plotting === :auto && _has_own_method(plot_result, obj))
            contract_plotting(obj; e.plot_kwargs...)
        end
    end
end

run_contract_entry(e::ContractEntry) = Base.invokelatest(_run_contract_entry_impl, e)

end # module TestContracts
