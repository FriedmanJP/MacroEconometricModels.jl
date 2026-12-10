# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# Bundles, selective entry loading & O(1) header inspection (INFRA-01 / #1008)
# ─────────────────────────────────────────────────────────────────────────────

_bundle_slot(k::AbstractString) = replace(String(k), "%" => "%25", "/" => "%2F")

function save_model(objs::AbstractDict{String,<:Any}, path::AbstractString;
                    note::AbstractString="", compress::Bool=false)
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
        "note"            => String(note),
        "package_version" => _repro_package_version(),
        "julia_version"   => string(VERSION),
        "created"         => _repro_timestamp(),
        "entries"         => entries,
    )
    _write_model_container(String(path), container; compress=compress)
    return path
end

function save_model(objs::AbstractVector, path::AbstractString;
                    note::AbstractString="", compress::Bool=false)
    save_model(Dict(string(i) => objs[i] for i in eachindex(objs)), path;
               note=note, compress=compress)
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
        return sort!(String[string(k) for k in keys(entries)])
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
