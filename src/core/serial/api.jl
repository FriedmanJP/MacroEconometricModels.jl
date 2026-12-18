# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# Deterministic canonical SHA-256 payload checksum (INFRA-01 / #1008)
# ─────────────────────────────────────────────────────────────────────────────

@inline function _sha256_update_int64!(ctx::SHA.SHA256_CTX, n::Integer)
    v = Int64(n)
    SHA.update!(ctx, reinterpret(UInt8, Int64[v]))
    return nothing
end

@inline _sha256_typename(T) = sprint(print, T; context=(:module => @__MODULE__))

function _sha256_update!(ctx::SHA.SHA256_CTX, x)
    if x isa AbstractDict
        SHA.update!(ctx, UInt8[0x01])
        _sha256_update_int64!(ctx, length(x))
        ks = sort!(collect(keys(x)); by=string)
        for k in ks
            _sha256_update!(ctx, k)
            _sha256_update!(ctx, x[k])
        end
    elseif x isa AbstractArray
        SHA.update!(ctx, UInt8[0x02])
        et = _sha256_typename(eltype(x))
        _sha256_update_int64!(ctx, ncodeunits(et))
        SHA.update!(ctx, codeunits(et))
        _sha256_update_int64!(ctx, ndims(x))
        for d in 1:ndims(x)
            _sha256_update_int64!(ctx, size(x, d))
        end
        if isbitstype(eltype(x))
            if !isempty(x)
                SHA.update!(ctx, reinterpret(UInt8, vec(collect(x))))
            end
        else
            for v in x
                _sha256_update!(ctx, v)
            end
        end
    elseif x isa Tuple
        SHA.update!(ctx, UInt8[0x03])
        _sha256_update_int64!(ctx, length(x))
        for v in x
            _sha256_update!(ctx, v)
        end
    elseif x isa Bool
        SHA.update!(ctx, UInt8[0x0b, x ? 0x01 : 0x00])
    elseif x isa Number
        SHA.update!(ctx, UInt8[0x04])
        tn = _sha256_typename(typeof(x))
        _sha256_update_int64!(ctx, ncodeunits(tn))
        SHA.update!(ctx, codeunits(tn))
        if isbitstype(typeof(x))
            SHA.update!(ctx, reinterpret(UInt8, [x]))
        else
            s = string(x)
            _sha256_update_int64!(ctx, ncodeunits(s))
            SHA.update!(ctx, codeunits(s))
        end
    elseif x isa AbstractString
        SHA.update!(ctx, UInt8[0x05])
        s = String(x)
        _sha256_update_int64!(ctx, ncodeunits(s))
        SHA.update!(ctx, codeunits(s))
    elseif x isa Symbol
        SHA.update!(ctx, UInt8[0x06])
        s = String(x)
        _sha256_update_int64!(ctx, ncodeunits(s))
        SHA.update!(ctx, codeunits(s))
    elseif x isa Char
        SHA.update!(ctx, UInt8[0x07])
        SHA.update!(ctx, reinterpret(UInt8, UInt32[UInt32(x)]))
    elseif x isa Enum
        SHA.update!(ctx, UInt8[0x08])
        tn = _sha256_typename(typeof(x))
        _sha256_update_int64!(ctx, ncodeunits(tn))
        SHA.update!(ctx, codeunits(tn))
        _sha256_update_int64!(ctx, Integer(x))
    elseif x === nothing
        SHA.update!(ctx, UInt8[0x09])
    elseif x isa Missing
        SHA.update!(ctx, UInt8[0x0a])
    else
        SHA.update!(ctx, UInt8[0x0f])
        s = sprint(print, _sha256_typename(typeof(x)), ":", x; context=(:module => @__MODULE__))
        _sha256_update_int64!(ctx, ncodeunits(s))
        SHA.update!(ctx, codeunits(s))
    end
    return nothing
end

function _payload_sha256(payload)::String
    ctx = SHA.SHA256_CTX()
    _sha256_update!(ctx, payload)
    return bytes2hex(SHA.digest!(ctx))
end

function _verify_payload_sha256(header::AbstractDict, payload)
    expected = get(header, "payload_sha256", nothing)
    expected === nothing && return nothing
    actual = _payload_sha256(payload)
    actual == String(expected) || throw(SerializationError(
        "payload SHA-256 integrity check failed (expected $(expected), got $(actual)); " *
        "file may be corrupted or tampered with (pass verify_integrity=false to bypass)."))
    return nothing
end

# ─────────────────────────────────────────────────────────────────────────────
# Container assembly + validation (single-copy ReproManifest)
# ─────────────────────────────────────────────────────────────────────────────

_to_serializable(m) = _capture_fields(m)
function _to_serializable(c::FunctionConstraint)
    _assert_named_function_constraint(c)
    return _capture_fields(c)
end

function _split_header_payload(c::AbstractDict)
    header = Dict{String,Any}()
    for (k, v) in c
        k == "payload" && continue
        header[String(k)] = v
    end
    return header, get(c, "payload", nothing)
end

function _build_container(m; note::AbstractString="")
    tname = string(nameof(typeof(m)))
    haskey(_SERIALIZABLE_TYPES, tname) || throw(SerializationError(
        "save_model does not support $(typeof(m)); supported types: " *
        join(sort(collect(keys(_SERIALIZABLE_TYPES))), ", ")))
    payload = _to_serializable(m)
    # Single-copy ReproManifest: stored once in header["manifest"], omitted from payload.
    hasfield(typeof(m), :manifest) && delete!(payload, "manifest")
    return Dict{String,Any}(
        "format_version"  => SERIALIZATION_FORMAT_VERSION,
        "package_version" => _repro_package_version(),
        "julia_version"   => string(VERSION),
        "created"         => _repro_timestamp(),
        "type"            => tname,
        "type_params"     => _encode_type_params(typeof(m)),
        "note"            => String(note),
        "bundle"          => false,
        "manifest"        => _manifest_to_dict(_extract_manifest(m)),
        "payload_sha256"  => _payload_sha256(payload),
        "payload"         => payload,
    )
end

function _validate_format_version(header::AbstractDict)
    ver = get(header, "format_version", nothing)
    ver isa Integer || throw(SerializationError(
        "not a MacroEconometricModels model file: missing or non-integer format_version"))
    ver == SERIALIZATION_FORMAT_VERSION || throw(SerializationError(
        "unsupported serialization format_version $ver: this build reads version " *
        "$SERIALIZATION_FORMAT_VERSION. Re-save with the current release, or load with a " *
        "package version whose SERIALIZATION_FORMAT_VERSION == $ver."))
    return Int(ver)
end

function _reconstruct_from_header_payload(header::AbstractDict, payload; verify_integrity::Bool=true)
    ver = _validate_format_version(header)
    tname = get(header, "type", nothing)
    tname isa AbstractString || throw(SerializationError("serialized model is missing its type tag"))
    haskey(_SERIALIZABLE_TYPES, tname) || throw(SerializationError(
        "serialized type '$tname' is not loadable by this build; supported: " *
        join(sort(collect(keys(_SERIALIZABLE_TYPES))), ", ")))
    payload isa AbstractDict || throw(SerializationError("serialized model '$tname' has no payload"))
    verify_integrity && _verify_payload_sha256(header, payload)

    T = _SERIALIZABLE_TYPES[tname]
    body = Base.unwrap_unionall(T)
    work = payload
    needs_manifest = hasfield(body, :manifest) && !haskey(payload, "manifest")
    tp = get(header, "type_params", nothing)
    needs_tp = tp !== nothing && !haskey(payload, "__type_params__")
    if needs_manifest || needs_tp
        work = Dict{String,Any}(String(k) => v for (k, v) in payload)
        needs_manifest && (work["manifest"] = get(header, "manifest", nothing))
        needs_tp && (work["__type_params__"] = tp)
    end
    return _from_serializable(T, work, ver)
end

function _reconstruct_from_container(container::AbstractDict; verify_integrity::Bool=false)
    return _reconstruct_from_header_payload(container, get(container, "payload", nothing);
                                            verify_integrity=verify_integrity)
end

# ─────────────────────────────────────────────────────────────────────────────
# Atomic group-structured JLD2 backend
# ─────────────────────────────────────────────────────────────────────────────

function _write_jld2_atomic(write_fn::Function, path::AbstractString; compress::Bool=false)
    abs_path = abspath(String(path))
    dir = dirname(abs_path)
    tmp = joinpath(dir, ".$(basename(abs_path)).tmp.$(getpid()).$(time_ns())")
    try
        JLD2.jldopen(tmp, "w"; compress=compress) do f
            write_fn(f)
        end
        mv(tmp, abs_path; force=true)
    catch e
        isfile(tmp) && try rm(tmp; force=true) catch; end
        if compress
            msg = sprint(showerror, e)
            if occursin(r"compress|CodecZlib|Filter"i, msg)
                throw(SerializationError(
                    "save_model(...; compress=true) failed ($msg). JLD2 compress= uses CodecZlib; " *
                    "check that a JLD2 0.4–0.6 build with CodecZlib is loaded."))
            end
        end
        rethrow()
    end
    return path
end

function _write_model_container(path::AbstractString, container::AbstractDict; compress::Bool=false)
    _write_jld2_atomic(path; compress=compress) do f
        if get(container, "bundle", false) === true
            src = get(container, "entries", Dict{String,Any}())
            entry_headers = Dict{String,Any}()
            entry_slots = Dict{String,String}()
            for (k, v) in src
                key = String(k)
                slot = _bundle_slot(key)
                eh, ep = _split_header_payload(v)
                entry_headers[key] = eh
                entry_slots[key] = slot
                f["entries/$slot/header"] = eh
                f["entries/$slot/payload"] = ep
            end
            header = Dict{String,Any}(
                "format_version"  => get(container, "format_version", SERIALIZATION_FORMAT_VERSION),
                "bundle"          => true,
                "bundle_kind"     => String(get(container, "bundle_kind", "dict")),
                "note"            => String(get(container, "note", "")),
                "package_version" => get(container, "package_version", _repro_package_version()),
                "julia_version"   => get(container, "julia_version", string(VERSION)),
                "created"         => get(container, "created", _repro_timestamp()),
                "entries"         => entry_headers,
                "entry_slots"     => entry_slots,
            )
            haskey(container, "bundle_length") && (header["bundle_length"] = Int(container["bundle_length"]))
            f["header"] = header
        else
            header, payload = _split_header_payload(container)
            f["header"] = header
            f["payload"] = payload
        end
    end
    return path
end

function _read_jld2_header(f, path::AbstractString)
    if haskey(f, "header")
        h = f["header"]
        h isa AbstractDict || throw(SerializationError(
            "file '$path' has a malformed header (expected Dict)"))
        return h
    end
    # Clean rejection for legacy v1 monolithic `f["container"]` files.
    if haskey(f, "container")
        c = f["container"]
        if c isa AbstractDict
            _validate_format_version(c)
        end
    end
    throw(SerializationError(
        "file '$path' is not a MacroEconometricModels v2 model file (missing 'header' group)"))
end

function _read_model_container(path::AbstractString)
    JLD2.jldopen(String(path), "r") do f
        header = _read_jld2_header(f, path)
        out = Dict{String,Any}(String(k) => v for (k, v) in header)
        if get(header, "bundle", false) === true
            slots = get(header, "entry_slots", Dict{String,String}())
            entries = Dict{String,Any}()
            for (k, eh) in get(header, "entries", Dict{String,Any}())
                key = String(k)
                slot = get(slots, key, _bundle_slot(key))
                ec = Dict{String,Any}(String(ek) => ev for (ek, ev) in eh)
                ep_key = "entries/$slot/payload"
                ec["payload"] = haskey(f, ep_key) ? f[ep_key] : nothing
                entries[key] = ec
            end
            out["entries"] = entries
        else
            out["payload"] = haskey(f, "payload") ? f["payload"] : nothing
        end
        return out
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Public save_model / load_model API
# ─────────────────────────────────────────────────────────────────────────────

"""
    save_model(model, path; note="", compress=false) -> path
    save_model(objs::AbstractDict{String}, path; note="", compress=false) -> path
    save_model(objs::AbstractVector, path; note="", compress=false) -> path

Persist a fitted `model`, data container, or named bundle to `path` in a
group-structured, version-tagged JLD2 v2 container (`f["header"]` + `f["payload"]`,
or per-entry `f["entries/<key>/{header,payload}"]` for bundles).

Writes are atomic (temp sibling file + rename), store a single copy of
[`ReproManifest`](@ref) in `header["manifest"]`, and attach a canonical SHA-256 digest
(`header["payload_sha256"]`) verified automatically by [`load_model`](@ref).

# Arguments
- `model` / `objs`: fitted model, data container, `AbstractDict{String}`, or vector of
  objects to serialize.
- `path::AbstractString`: destination file path for the JLD2 container.

# Keyword Arguments
- `note::AbstractString=""`: optional free-text annotation stored in the container header.
- `compress::Bool=false`: enable JLD2 dataset compression when writing the payload.

# Returns
- `path`: the destination path passed in.

# Throws
- [`SerializationError`](@ref): if the object contains unsupported anonymous closures or cannot be serialized.

# See Also
[`load_model`](@ref), [`model_info`](@ref), [`SerializationError`](@ref)
"""
function save_model(model, path::AbstractString; note::AbstractString="", compress::Bool=false)
    container = _build_container(model; note=note)
    _write_model_container(String(path), container; compress=compress)
    return path
end

"""
    load_model(path; verify_integrity=true) -> model
    load_model(path, key; verify_integrity=true) -> entry

Reconstruct a model or bundle saved by [`save_model`](@ref). Validates
`format_version`, type tag, and canonical SHA-256 payload integrity (disable
checksum verification via `verify_integrity=false`).

The 2-argument form `load_model(path, key)` selectively deserializes only the
requested entry from a bundle file without reading sibling payloads.
"""
function load_model(path::AbstractString; verify_integrity::Bool=true)
    isfile(path) || throw(SerializationError("no such model file: $path"))
    JLD2.jldopen(String(path), "r") do f
        header = _read_jld2_header(f, path)
        _validate_format_version(header)
        if get(header, "bundle", false) === true
            return _load_bundle_jld2(f, header; verify_integrity=verify_integrity)
        end
        haskey(f, "payload") || throw(SerializationError(
            "serialized model file '$path' is missing its 'payload' dataset"))
        payload = f["payload"]
        return _reconstruct_from_header_payload(header, payload; verify_integrity=verify_integrity)
    end
end
