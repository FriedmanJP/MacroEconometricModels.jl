# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# Bundles, selective entry loading & O(1) header inspection (INFRA-01 / #1008)
# ─────────────────────────────────────────────────────────────────────────────

function _bundle_slot(k::AbstractString)::String
    s = String(k)
    s == ""   && return "%00"
    s == "."  && return "%2E"
    s == ".." && return "%2E%2E"
    return replace(s, "%" => "%25", "/" => "%2F")
end

function _save_model_bundle(objs::AbstractDict{String,<:Any}, path::AbstractString;
                            note::AbstractString="", compress::Bool=false,
                            bundle_kind::String="dict",
                            bundle_length::Union{Nothing,Int}=nothing)
    entries = Dict{String,Any}()
    for (k, v) in objs
        try
            entries[k] = _build_container(v)
        catch e
            e isa SerializationError && throw(SerializationError("bundle key '$k': $(e.msg)"))
            rethrow()
        end
    end
    container = Dict{String,Any}(
        "format_version"  => SERIALIZATION_FORMAT_VERSION,
        "bundle"          => true,
        "bundle_kind"     => bundle_kind,
        "note"            => String(note),
        "package_version" => _repro_package_version(),
        "julia_version"   => string(VERSION),
        "created"         => _repro_timestamp(),
        "entries"         => entries,
    )
    bundle_length !== nothing && (container["bundle_length"] = bundle_length)
    _write_model_container(String(path), container; compress=compress)
    return path
end

function save_model(objs::AbstractDict{String,<:Any}, path::AbstractString;
                    note::AbstractString="", compress::Bool=false)
    return _save_model_bundle(objs, path; note=note, compress=compress, bundle_kind="dict")
end

function save_model(objs::AbstractVector, path::AbstractString;
                    note::AbstractString="", compress::Bool=false)
    dict_objs = Dict{String,Any}(string(i) => v for (i, v) in enumerate(objs))
    return _save_model_bundle(dict_objs, path; note=note, compress=compress,
                              bundle_kind="vector", bundle_length=length(objs))
end

function _load_bundle_entry_jld2(f, header::AbstractDict, key::String; verify_integrity::Bool=true)
    slots = get(header, "entry_slots", Dict{String,String}())
    slot = get(slots, key, _bundle_slot(key))
    eh_path = "entries/$slot/header"
    ep_path = "entries/$slot/payload"
    eh = haskey(f, eh_path) ? f[eh_path] : get(get(header, "entries", Dict{String,Any}()), key, nothing)
    eh isa AbstractDict || throw(SerializationError("bundle key '$key': entry header is missing"))
    haskey(f, ep_path) || throw(SerializationError("bundle key '$key': entry payload is missing"))
    ep = f[ep_path]
    try
        return _reconstruct_from_header_payload(eh, ep; verify_integrity=verify_integrity)
    catch e
        e isa SerializationError && throw(SerializationError("bundle key '$key': $(e.msg)"))
        rethrow()
    end
end

function _load_bundle_jld2(f, header::AbstractDict; verify_integrity::Bool=true)
    src = get(header, "entries", nothing)
    src isa AbstractDict || throw(SerializationError("serialized bundle has no entries dict"))
    if get(header, "bundle_kind", "dict") == "vector"
        n = haskey(header, "bundle_length") ? Int(header["bundle_length"]) : length(src)
        return Any[_load_bundle_entry_jld2(f, header, string(i); verify_integrity=verify_integrity)
                   for i in 1:n]
    end
    out = Dict{String,Any}()
    for k in keys(src)
        key = String(k)
        out[key] = _load_bundle_entry_jld2(f, header, key; verify_integrity=verify_integrity)
    end
    return out
end

function _load_bundle(container::AbstractDict; verify_integrity::Bool=false)
    _validate_format_version(container)
    src = get(container, "entries", nothing)
    src isa AbstractDict || throw(SerializationError("serialized bundle has no entries dict"))
    if get(container, "bundle_kind", "dict") == "vector"
        n = haskey(container, "bundle_length") ? Int(container["bundle_length"]) : length(src)
        out_v = Vector{Any}(undef, n)
        for i in 1:n
            key = string(i)
            try
                haskey(src, key) || throw(SerializationError("missing vector entry '$key'"))
                v = src[key]
                v isa AbstractDict || throw(SerializationError("entry is not a model container"))
                out_v[i] = _reconstruct_from_container(v; verify_integrity=verify_integrity)
            catch e
                e isa SerializationError && throw(SerializationError("bundle key '$key': $(e.msg)"))
                rethrow()
            end
        end
        return out_v
    end
    out = Dict{String,Any}()
    for (k, v) in src
        key = string(k)
        try
            v isa AbstractDict || throw(SerializationError("entry is not a model container"))
            out[key] = _reconstruct_from_container(v; verify_integrity=verify_integrity)
        catch e
            e isa SerializationError && throw(SerializationError("bundle key '$key': $(e.msg)"))
            rethrow()
        end
    end
    return out
end

function load_model(path::AbstractString, key::AbstractString; verify_integrity::Bool=true)
    isfile(path) || throw(SerializationError("no such model file: $path"))
    JLD2.jldopen(String(path), "r") do f
        header = _read_jld2_header(f, path)
        _validate_format_version(header)
        get(header, "bundle", false) === true || throw(SerializationError(
            "file '$path' is a single-object model file, not a bundle; call load_model(path) without a key"))
        entries = get(header, "entries", nothing)
        (entries isa AbstractDict && haskey(entries, String(key))) || throw(SerializationError(
            "bundle '$path' has no key '$key'; available keys: " *
            join(sort(collect(keys(entries isa AbstractDict ? entries : Dict{String,Any}()))), ", ")))
        return _load_bundle_entry_jld2(f, header, String(key); verify_integrity=verify_integrity)
    end
end

"""
    list_bundle_keys(path) -> Vector{String}

Return the sorted list of entry keys stored in a bundle file saved by
[`save_model`](@ref), reading only `f["header"]` in O(1) time without touching
any entry payloads.
"""
function list_bundle_keys(path::AbstractString)::Vector{String}
    isfile(path) || throw(SerializationError("no such model file: $path"))
    JLD2.jldopen(String(path), "r") do f
        header = _read_jld2_header(f, path)
        get(header, "bundle", false) === true || throw(SerializationError(
            "file '$path' is not a bundle file"))
        entries = get(header, "entries", nothing)
        entries isa AbstractDict || throw(SerializationError("serialized bundle has no entries dict"))
        ks = String[string(k) for k in keys(entries)]
        if get(header, "bundle_kind", "dict") == "vector"
            return sort!(ks; by=k -> something(tryparse(Int, k), typemax(Int)))
        end
        return sort!(ks)
    end
end

const _MODEL_INFO_KEYS = ("format_version", "package_version", "julia_version",
                          "created", "type", "type_params", "manifest", "payload_sha256")

function _container_header(c::AbstractDict; top::Bool=true)
    info = Dict{String,Any}()
    for k in _MODEL_INFO_KEYS
        haskey(c, k) && (info[k] = c[k])
    end
    info["note"] = haskey(c, "note") ? String(c["note"]) : ""
    top || return info
    is_bundle = haskey(c, "bundle") && c["bundle"] === true
    info["bundle"] = is_bundle
    is_bundle || return info
    haskey(c, "bundle_kind") && (info["bundle_kind"] = String(c["bundle_kind"]))
    haskey(c, "bundle_length") && (info["bundle_length"] = Int(c["bundle_length"]))
    src = get(c, "entries", nothing)
    entries = Dict{String,Any}()
    if src isa AbstractDict
        for (k, v) in src
            entries[string(k)] = v isa AbstractDict ? _container_header(v; top=false) :
                                 Dict{String,Any}()
        end
    end
    info["entries"] = entries
    return info
end

"""
    model_info(path) -> Dict{String,Any}

Read the metadata header (`f["header"]`) of a file written by [`save_model`](@ref)
in O(1) time without reading or reconstructing `f["payload"]`. Returns
`format_version`, `package_version`, `julia_version`, `created`, `note`,
`manifest`, `payload_sha256`, and `bundle`. For bundles (`bundle === true`),
returns `entries` with per-entry headers only, so corrupt or huge payloads do
not affect inspection.
"""
function model_info(path::AbstractString)
    isfile(path) || throw(SerializationError("no such model file: $path"))
    JLD2.jldopen(String(path), "r") do f
        header = _read_jld2_header(f, path)
        return _container_header(header)
    end
end
