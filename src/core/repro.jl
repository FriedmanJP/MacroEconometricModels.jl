# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Reproducibility manifest (T246 / #345)
# =============================================================================
# Records HOW a randomized result was produced — the RNG seed, thread count,
# software versions, OS, a UTC timestamp, and the package git revision — so a
# published IRF, posterior, or bootstrap band can later be reproduced and
# audited. For institutional publication workflows (central banks, journals,
# regulators) this provenance is the difference between "a number" and "a number
# I can defend".
#
# The manifest is CHEAP and ALWAYS-ON: the session-constant environment (versions,
# threads, git SHA) is captured once and memoized, so `capture_manifest` costs a
# timestamp lookup after the first call and never slows an estimator. It NEVER
# throws — git discovery degrades to "unknown" outside a checkout.
#
# A seed is NOT recoverable from an `AbstractRNG`, so bit-for-bit reproduction
# requires the estimator to OWN the seed: pass `seed=N` to a randomized estimator
# (`estimate_bvar`, bootstrap `irf`) and it seeds a fresh `Xoshiro(N)`,
# records `N` in the manifest, and `reproduce(result)` reconstructs it.
#
# This file is included EARLY (before the result-type definitions) because
# `ReproManifest` is a field type of `ImpulseResponse` and `BVARPosterior`. The
# per-type `reproduce` methods live next to their estimators (`core/irf.jl`,
# `bvar/estimation.jl`), where both the type and the estimator are in scope.

"""
    ReproManifest

Provenance record attached to a randomized result. Captures the RNG state, compute
environment, package versions, git state, hashes, and primitive call settings needed to
verify and audit how a published number was produced.

# Fields
- `seed::Union{Int,Nothing}`: canonical RNG seed actually used (`nothing` when the caller
  passed an `rng` directly rather than an explicit `seed`).
- `rng_type::String`: concrete RNG type name (e.g. `"Xoshiro"`, `"TaskLocalRNG"`).
- `n_threads::Int`: `Threads.nthreads()` at compute time.
- `blas_config::String`: active BLAS/LAPACK backend configuration (`BLAS.lbt_get_config()` / `BLAS.get_config()`).
- `blas_threads::Int`: `BLAS.get_num_threads()` at compute time.
- `julia_version::String`: Julia runtime version string.
- `package_version::String`: `MacroEconometricModels` package version string.
- `dependency_versions::Dict{String,String}`: auto-discovered versions of active package `[deps]`.
- `os::String`: operating system kernel (`Sys.KERNEL`).
- `machine::String`: host machine architecture (`Sys.MACHINE`).
- `timestamp::String`: UTC ISO-8601 capture timestamp.
- `git_sha::String`: package git commit SHA, registry tree digest (`"tree:<sha1>"`), or `"unknown"`.
- `git_dirty::Bool`: whether the package working tree had uncommitted modifications.
- `data_sha256::Union{String,Nothing}`: optional canonical SHA-256 hex digest of the input
  data or source model.
- `spec_sha256::Union{String,Nothing}`: optional canonical SHA-256 hex digest of the model
  specification or prior configuration.
- `settings::Dict{String,Any}`: primitive-only call parameters needed to re-run
  (scalars, strings, symbols, booleans, small 1-D primitive vectors/tuples, and shallow
  primitive dicts).

# See Also
[`capture_manifest`](@ref), [`manifest`](@ref), [`has_manifest`](@ref),
[`export_manifest`](@ref), [`diff_manifests`](@ref), [`repro_script`](@ref), [`reproduce`](@ref)
"""
struct ReproManifest
    seed::Union{Int,Nothing}
    rng_type::String
    n_threads::Int
    blas_config::String
    blas_threads::Int
    julia_version::String
    package_version::String
    dependency_versions::Dict{String,String}
    os::String
    machine::String
    timestamp::String
    git_sha::String
    git_dirty::Bool
    data_sha256::Union{String,Nothing}
    spec_sha256::Union{String,Nothing}
    settings::Dict{String,Any}
end

# ─────────────────────────────────────────────────────────────────────────────
# Environment capture (compile-time fallbacks + memoized runtime capture, #1185)
# ─────────────────────────────────────────────────────────────────────────────

const _REPRO_PKG_UUID = "14a6ec33-bcac-448e-845f-2fb6769698f1"
const _REPRO_SRC_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

struct _ReproAutoVal end

function _read_project_version(proj_path::Union{AbstractString,Nothing})::String
    (proj_path !== nothing && isfile(proj_path)) || return ""
    try
        proj = TOML.parsefile(proj_path)
        v = get(proj, "version", "")
        return v isa AbstractString ? String(strip(v)) : string(v)
    catch
        return ""
    end
end

function _read_project_deps(proj_path::Union{AbstractString,Nothing})::Dict{String,String}
    out = Dict{String,String}()
    (proj_path !== nothing && isfile(proj_path)) || return out
    try
        proj = TOML.parsefile(proj_path)
        deps = get(proj, "deps", Dict{String,Any}())
        for (name, uuid_str) in deps
            out[String(name)] = String(uuid_str)
        end
    catch
    end
    return out
end

function _capture_dep_versions_from_map(deps::AbstractDict{String,String})::Dict{String,String}
    out = Dict{String,String}()
    for (name_s, uuid_s) in deps
        ver = "unknown"
        try
            pid = Base.PkgId(Base.UUID(uuid_s), name_s)
            mod = get(Base.loaded_modules, pid, nothing)
            if mod !== nothing
                v = Base.pkgversion(mod)
                ver = v === nothing ? "stdlib" : string(v)
            end
        catch
        end
        out[name_s] = ver
    end
    return out
end

function _default_manifest_candidates()::Vector{String}
    out = String[]
    try
        ap = Base.active_project()
        if ap !== nothing
            pdir = dirname(ap)
            push!(out, joinpath(pdir, "Manifest-v$(VERSION.major).$(VERSION.minor).toml"))
            push!(out, joinpath(pdir, "Manifest.toml"))
        end
    catch
    end
    return out
end

function _discover_git_tree_sha1(dir::Union{AbstractString,Nothing};
                                 manifest_paths::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)::Union{String,Nothing}
    paths = if manifest_paths !== nothing
        String[String(p) for p in manifest_paths]
    elseif dir !== nothing && isdir(dir)
        _default_manifest_candidates()
    else
        String[]
    end
    for mp in paths
        isfile(mp) || continue
        try
            parsed = TOML.parsefile(mp)
            entries = let d = get(parsed, "deps", nothing)
                if d isa AbstractDict && haskey(d, "MacroEconometricModels")
                    d["MacroEconometricModels"]
                elseif haskey(parsed, "MacroEconometricModels")
                    parsed["MacroEconometricModels"]
                else
                    nothing
                end
            end
            entries === nothing && continue
            list = entries isa AbstractDict ? Any[entries] :
                   (entries isa AbstractVector ? entries : Any[])
            for entry in list
                entry isa AbstractDict || continue
                if haskey(entry, "uuid") && String(entry["uuid"]) != _REPRO_PKG_UUID
                    continue
                end
                tsha = get(entry, "git-tree-sha1", nothing)
                if tsha isa AbstractString
                    s = String(strip(tsha))
                    !isempty(s) && return "tree:" * s
                end
            end
        catch
        end
    end
    return nothing
end

function _discover_pkg_slug(dir::Union{AbstractString,Nothing})::Union{String,Nothing}
    dir === nothing && return nothing
    parts = splitpath(normpath(String(dir)))
    if length(parts) >= 3 &&
       parts[end - 2] == "packages" &&
       parts[end - 1] == "MacroEconometricModels" &&
       occursin(r"^[A-Za-z0-9]{4,8}$", parts[end])
        return "slug:" * parts[end]
    end
    return nothing
end

function _probe_git_info(dir::Union{AbstractString,Nothing};
                         manifest_paths::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)::Tuple{String,Bool}
    if dir !== nothing && isdir(dir) && ispath(joinpath(dir, ".git"))
        sha = try
            strip(read(pipeline(`git -C $dir rev-parse HEAD`; stderr=devnull), String))
        catch
            ""
        end
        if !isempty(sha)
            dirty = try
                !isempty(strip(read(pipeline(`git -C $dir status --porcelain`; stderr=devnull), String)))
            catch
                false
            end
            return (String(sha), dirty)
        end
    end
    tree_sha = _discover_git_tree_sha1(dir; manifest_paths=manifest_paths)
    tree_sha !== nothing && return (tree_sha, false)
    slug = _discover_pkg_slug(dir)
    slug !== nothing && return (slug, false)
    return ("unknown", false)
end

# Captured at precompile/include time so relocated PackageCompiler binaries
# (where Project.toml and .git/ are absent at runtime) preserve provenance (#1185).
# Register Project.toml as a precompile dependency so version/[deps] bumps invalidate .ji.
let _p = joinpath(_REPRO_SRC_ROOT, "Project.toml")
    isfile(_p) && Base.include_dependency(_p)
end
const _REPRO_COMPILED_PKG_VERSION::String =
    _read_project_version(joinpath(_REPRO_SRC_ROOT, "Project.toml"))
const _REPRO_COMPILED_DEPS::Dict{String,String} =
    _read_project_deps(joinpath(_REPRO_SRC_ROOT, "Project.toml"))
const _REPRO_COMPILED_DEP_VERSIONS::Dict{String,String} =
    _capture_dep_versions_from_map(_REPRO_COMPILED_DEPS)
const _REPRO_COMPILED_GIT_INFO::Tuple{String,Bool} =
    _probe_git_info(_REPRO_SRC_ROOT)

_repro_verstr(m::Module) = (v = try Base.pkgversion(m) catch; nothing end;
                            v === nothing ? "unknown" : string(v))

function _repro_package_version(; runtime_ver=_ReproAutoVal(),
                                  compiled_ver::AbstractString=_REPRO_COMPILED_PKG_VERSION)
    rv = runtime_ver isa _ReproAutoVal ?
         (try Base.pkgversion(@__MODULE__) catch; nothing end) : runtime_ver
    if rv !== nothing
        rs = String(string(rv))
        !isempty(rs) && return rs
    end
    cs = String(strip(compiled_ver))
    return isempty(cs) ? "unknown" : cs
end

# Auto-discover active `[deps]` versions from Project.toml if present, falling
# back to compile-time `_REPRO_COMPILED_DEPS` / `_REPRO_COMPILED_DEP_VERSIONS`
# for relocated apps lacking Project.toml at runtime.
function _repro_dependency_versions(; dir=_ReproAutoVal(),
                                    compiled_deps::AbstractDict{String,String}=_REPRO_COMPILED_DEPS,
                                    compiled_versions::AbstractDict{String,String}=_REPRO_COMPILED_DEP_VERSIONS)
    out = Dict{String,String}()
    try
        d = dir isa _ReproAutoVal ? (try pkgdir(@__MODULE__) catch; nothing end) : dir
        proj_path = d === nothing ? nothing : joinpath(String(d), "Project.toml")
        deps = _read_project_deps(proj_path)
        if isempty(deps) && !isempty(compiled_deps)
            deps = Dict{String,String}(compiled_deps)
        end
        for (name_s, uuid_s) in deps
            ver = get(compiled_versions, name_s, "unknown")
            try
                pid = Base.PkgId(Base.UUID(uuid_s), name_s)
                mod = get(Base.loaded_modules, pid, nothing)
                if mod !== nothing
                    v = Base.pkgversion(mod)
                    if v !== nothing
                        ver = string(v)
                    elseif ver == "unknown"
                        ver = "stdlib"
                    end
                end
            catch
            end
            out[name_s] = ver
        end
    catch
    end
    return out
end

function _repro_blas_config()
    if isdefined(LinearAlgebra.BLAS, :lbt_get_config)
        try
            cfg = replace(strip(string(LinearAlgebra.BLAS.lbt_get_config())), r"\s+" => " ")
            !isempty(cfg) && return cfg
        catch
        end
    end
    try
        cfg = replace(strip(string(LinearAlgebra.BLAS.get_config())), r"\s+" => " ")
        return isempty(cfg) ? "unknown" : cfg
    catch
        return "unknown"
    end
end

function _repro_blas_threads()
    try
        return Int(LinearAlgebra.BLAS.get_num_threads())
    catch
        return 0
    end
end

function _repro_rng_type(rng, seed)
    if seed !== nothing
        return "Xoshiro"
    elseif rng !== nothing
        return string(nameof(typeof(rng)))
    else
        return string(nameof(typeof(Random.default_rng())))
    end
end

# Package git revision + dirty flag, via `git -C <pkgdir>`. Falls back to
# Manifest.toml `git-tree-sha1`, Pkg directory slug, and compile-time
# `_REPRO_COMPILED_GIT_INFO` outside a checkout; never throws.
function _compute_git_info(; dir=_ReproAutoVal(),
                           fallback::Tuple{String,Bool}=_REPRO_COMPILED_GIT_INFO,
                           manifest_paths::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)
    d = dir isa _ReproAutoVal ? (try pkgdir(@__MODULE__) catch; nothing end) : dir
    sha, dirty = _probe_git_info(d; manifest_paths=manifest_paths)
    return sha == "unknown" ? fallback : (sha, dirty)
end

# Session-constant environment (versions/os/git/blas_config — NOT thread counts,
# which are runtime properties). Memoized once at runtime so `capture_manifest`
# stays cheap.
function _compute_static_env()
    sha, dirty = _compute_git_info()
    return (julia_version = string(VERSION),
            package_version = _repro_package_version(),
            dependency_versions = _repro_dependency_versions(),
            blas_config = _repro_blas_config(),
            os = string(Sys.KERNEL),
            machine = string(Sys.MACHINE),
            git_sha = sha,
            git_dirty = dirty)
end

const _ReproStaticEnv = NamedTuple{
    (:julia_version, :package_version, :dependency_versions, :blas_config,
     :os, :machine, :git_sha, :git_dirty),
    Tuple{String, String, Dict{String,String}, String, String, String, String, Bool},
}
const _REPRO_ENV_CACHE = Base.OncePerProcess{_ReproStaticEnv}(_compute_static_env)
_repro_static_env() = _REPRO_ENV_CACHE()

_repro_timestamp() = try
    Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-dd\THH:MM:SS\Z")
catch
    "unknown"
end

# ─────────────────────────────────────────────────────────────────────────────
# Canonical SHA-256 digests for data / source models / specifications
# ─────────────────────────────────────────────────────────────────────────────

@inline function _repro_hash_int64!(ctx::SHA.SHA256_CTX, n::Int64)
    SHA.update!(ctx, reinterpret(UInt8, [htol(n)]))
end

@inline function _repro_hash_uint64!(ctx::SHA.SHA256_CTX, u::UInt64)
    SHA.update!(ctx, reinterpret(UInt8, [htol(u)]))
end

@inline function _repro_hash_float64!(ctx::SHA.SHA256_CTX, x::Float64)
    u = if isnan(x)
        0x7ff8000000000000
    elseif x == 0.0
        0x0000000000000000
    else
        reinterpret(UInt64, x)
    end
    _repro_hash_uint64!(ctx, u)
end

@inline function _repro_hash_str!(ctx::SHA.SHA256_CTX, s::AbstractString)
    str = String(s)
    _repro_hash_int64!(ctx, Int64(ncodeunits(str)))
    SHA.update!(ctx, Vector{UInt8}(codeunits(str)))
end

function _repro_hash_update!(ctx::SHA.SHA256_CTX, x, depth::Int=0)
    depth > 16 && return nothing
    if x === nothing
        SHA.update!(ctx, UInt8[0x00])
    elseif x === missing
        SHA.update!(ctx, UInt8[0x01])
    elseif x isa Bool
        SHA.update!(ctx, UInt8[0x02, x ? 0x01 : 0x00])
    elseif x isa Integer
        SHA.update!(ctx, UInt8[0x03])
        _repro_hash_int64!(ctx, Int64(x))
    elseif x isa AbstractFloat
        SHA.update!(ctx, UInt8[0x04])
        _repro_hash_float64!(ctx, Float64(x))
    elseif x isa AbstractString
        SHA.update!(ctx, UInt8[0x05])
        _repro_hash_str!(ctx, x)
    elseif x isa Symbol
        SHA.update!(ctx, UInt8[0x06])
        _repro_hash_str!(ctx, String(x))
    elseif x isa Dates.TimeType
        SHA.update!(ctx, UInt8[0x07])
        _repro_hash_str!(ctx, string(nameof(typeof(x))))
        _repro_hash_int64!(ctx, Int64(Dates.value(x)))
    elseif x isa AbstractArray{<:AbstractFloat}
        SHA.update!(ctx, UInt8[0x08])
        _repro_hash_int64!(ctx, Int64(ndims(x)))
        for d in 1:ndims(x)
            _repro_hash_int64!(ctx, Int64(size(x, d)))
        end
        buf = Vector{UInt64}(undef, length(x))
        idx = 0
        @inbounds for v in x
            idx += 1
            fv = Float64(v)
            u = isnan(fv) ? 0x7ff8000000000000 : (fv == 0.0 ? 0x0000000000000000 : reinterpret(UInt64, fv))
            buf[idx] = htol(u)
        end
        SHA.update!(ctx, reinterpret(UInt8, buf))
    elseif x isa AbstractArray
        SHA.update!(ctx, UInt8[0x09])
        _repro_hash_int64!(ctx, Int64(ndims(x)))
        for d in 1:ndims(x)
            _repro_hash_int64!(ctx, Int64(size(x, d)))
        end
        for v in x
            _repro_hash_update!(ctx, v, depth + 1)
        end
    elseif x isa Tuple
        SHA.update!(ctx, UInt8[0x0a])
        _repro_hash_int64!(ctx, Int64(length(x)))
        for v in x
            _repro_hash_update!(ctx, v, depth + 1)
        end
    elseif x isa NamedTuple
        SHA.update!(ctx, UInt8[0x0b])
        ks = sort(collect(keys(x)); by=string)
        _repro_hash_int64!(ctx, Int64(length(ks)))
        for k in ks
            _repro_hash_str!(ctx, String(k))
            _repro_hash_update!(ctx, getfield(x, k), depth + 1)
        end
    elseif x isa AbstractDict
        SHA.update!(ctx, UInt8[0x0c])
        pairs_sorted = sort(collect(pairs(x)); by=p -> string(first(p)))
        _repro_hash_int64!(ctx, Int64(length(pairs_sorted)))
        for (k, v) in pairs_sorted
            _repro_hash_str!(ctx, string(k))
            _repro_hash_update!(ctx, v, depth + 1)
        end
    elseif x isa Function || x isa LinearAlgebra.Factorization || x isa Random.AbstractRNG ||
           x isa ReproManifest || x isa Module || x isa Type
        SHA.update!(ctx, UInt8[0x0d])
        _repro_hash_str!(ctx, string(typeof(x)))
    elseif x isa DataFrames.AbstractDataFrame
        SHA.update!(ctx, UInt8[0x0e])
        ns = DataFrames.names(x)
        _repro_hash_int64!(ctx, Int64(length(ns)))
        for nm in ns
            _repro_hash_str!(ctx, nm)
            _repro_hash_update!(ctx, x[!, nm], depth + 1)
        end
    elseif isstructtype(typeof(x)) && nfields(x) > 0
        SHA.update!(ctx, UInt8[0x0f])
        T = typeof(x)
        _repro_hash_str!(ctx, string(nameof(T)))
        fns = fieldnames(T)
        for fn in fns
            fn === :manifest && continue
            _repro_hash_str!(ctx, String(fn))
            if isdefined(x, fn)
                _repro_hash_update!(ctx, getfield(x, fn), depth + 1)
            else
                SHA.update!(ctx, UInt8[0xff])
            end
        end
    else
        SHA.update!(ctx, UInt8[0x10])
        _repro_hash_str!(ctx, string(x))
    end
    return nothing
end

_repro_data_sha256(::Nothing) = nothing
function _repro_data_sha256(x)
    ctx = SHA.SHA256_CTX()
    _repro_hash_update!(ctx, x, 0)
    return bytes2hex(SHA.digest!(ctx))
end

function _verify_repro_source_hash(man::ReproManifest, source, label::AbstractString)
    man.data_sha256 === nothing && return nothing
    got = _repro_data_sha256(source)
    got == man.data_sha256 && return nothing
    return ReproReport(
        false,
        [ReproFieldDiff("data_sha256", false, NaN)],
        man.seed,
        man.n_threads,
        Threads.nthreads(),
        "source $(label) SHA-256 mismatch: expected $(first(man.data_sha256, 12))…, " *
        "got $(first(got, 12))…; pass the exact source object used during estimation.",
    )
end

# ─────────────────────────────────────────────────────────────────────────────
# Primitive-only validation for manifest.settings (INFRA-02 / #1009)
# ─────────────────────────────────────────────────────────────────────────────

const _MAX_SETTINGS_VECTOR_LEN = 256
const _MAX_SETTINGS_TUPLE_LEN = 64

function _is_primitive_setting_scalar(v)
    return v === nothing || v === missing || v isa Bool || v isa Number ||
           v isa AbstractString || v isa Symbol
end

function _is_primitive_setting_value(v, depth::Int=0)
    _is_primitive_setting_scalar(v) && return true
    depth >= 3 && return false
    if v isa AbstractVector
        length(v) <= _MAX_SETTINGS_VECTOR_LEN || return false
        return all(el -> _is_primitive_setting_value(el, depth + 1), v)
    elseif v isa Tuple
        length(v) <= _MAX_SETTINGS_TUPLE_LEN || return false
        return all(el -> _is_primitive_setting_value(el, depth + 1), v)
    elseif v isa NamedTuple
        return all(el -> _is_primitive_setting_value(el, depth + 1), values(v))
    elseif v isa AbstractDict
        for (k, val) in v
            (k isa AbstractString || k isa Symbol) || return false
            _is_primitive_setting_value(val, depth + 1) || return false
        end
        return true
    end
    return false
end

function _validate_primitive_settings(settings::AbstractDict)
    out = Dict{String,Any}()
    for (k, v) in settings
        ks = String(k)
        if !_is_primitive_setting_value(v, 0)
            throw(ArgumentError(
                "manifest.settings[\"$ks\"] must contain only primitive metadata " *
                "(scalars, strings, symbols, small 1-D primitive vectors/tuples, or " *
                "shallow primitive dicts); got $(typeof(v)). Pass large data or source " *
                "objects via `data=` to record `data_sha256` instead."))
        end
        out[ks] = v
    end
    return out
end

"""
    capture_manifest(; seed=nothing, rng=nothing, data=nothing, spec=nothing,
                       data_sha256=nothing, spec_sha256=nothing,
                       settings=Dict{String,Any}()) -> ReproManifest

Capture a [`ReproManifest`](@ref) for the current environment.

- `seed`: canonical RNG seed passed to the estimator (`nothing` if an `rng` was
  passed directly without a seed).
- `rng`: optional `AbstractRNG` used to record `rng_type` when `seed === nothing`.
- `data`: optional input data or source object hashed into `data_sha256`.
- `spec`: optional model specification hashed into `spec_sha256`.
- `settings`: primitive-only dictionary of extra call parameters needed to re-run
  (throws `ArgumentError` if non-primitive structs, matrices, or large vectors are
  passed).

The static environment portion is memoized via `Base.OncePerProcess`, so
`capture_manifest` is cheap to call on every randomized estimate.
"""
function capture_manifest(; seed::Union{Integer,Nothing}=nothing,
                            rng=nothing,
                            data=nothing,
                            spec=nothing,
                            data_sha256::Union{AbstractString,Nothing}=nothing,
                            spec_sha256::Union{AbstractString,Nothing}=nothing,
                            settings::AbstractDict=Dict{String,Any}())
    validated = _validate_primitive_settings(settings)
    env = _repro_static_env()
    d_hash = data_sha256 !== nothing ? String(data_sha256) : _repro_data_sha256(data)
    s_hash = spec_sha256 !== nothing ? String(spec_sha256) : _repro_data_sha256(spec)
    return ReproManifest(
        seed === nothing ? nothing : Int(seed),
        _repro_rng_type(rng, seed),
        Threads.nthreads(),                # runtime thread count (never cached)
        env.blas_config,
        _repro_blas_threads(),             # runtime BLAS thread count (never cached)
        env.julia_version,
        env.package_version,
        env.dependency_versions,
        env.os,
        env.machine,
        _repro_timestamp(),
        env.git_sha,
        env.git_dirty,
        d_hash,
        s_hash,
        validated,
    )
end

"""
    manifest(x) -> Union{ReproManifest,Nothing}

Return the [`ReproManifest`](@ref) attached to `x`, or `nothing` if `x` carries none.
When `x` is already a `ReproManifest`, returns `x` directly.

# Arguments
- `x`: any model, result object, or [`ReproManifest`](@ref).

# Returns
- `Union{ReproManifest,Nothing}`: attached provenance manifest or `nothing`.

# See Also
[`has_manifest`](@ref), [`ReproManifest`](@ref), [`diff_manifests`](@ref)
"""
manifest(m::ReproManifest) = m
manifest(x) = hasfield(typeof(x), :manifest) ? getfield(x, :manifest) : nothing

"""
    has_manifest(x) -> Bool

Check whether `x` carries an attached [`ReproManifest`](@ref).

# Arguments
- `x`: any model or analysis result object.

# Returns
- `Bool`: `true` if `manifest(x)` is a `ReproManifest`, `false` otherwise.

# See Also
[`manifest`](@ref), [`ReproManifest`](@ref)
"""
has_manifest(x) = manifest(x) isa ReproManifest

"""
    _resolve_repro_rng(rng, seed) -> AbstractRNG

If `seed` is given, return a fresh `Xoshiro(seed)` (so the draw stream is
reproducible from the recorded seed); otherwise return `rng` unchanged. This is
the single seed-injection point every randomized estimator routes through.
"""
_resolve_repro_rng(rng, seed::Integer) = Random.Xoshiro(seed)
_resolve_repro_rng(rng, ::Nothing) = rng

"""Rebuild `x` replacing its trailing `manifest` field. Used by randomized
estimators so existing construction sites stay at the old arity."""
function _with_manifest(x, m::Union{ReproManifest,Nothing})
    ns = fieldnames(typeof(x))
    ns[end] === :manifest || throw(ArgumentError(
        "_with_manifest: last field of $(typeof(x)) is :$(ns[end]), expected :manifest"))
    args = ntuple(i -> getfield(x, i), length(ns) - 1)
    return typeof(x)(args..., m)
end

# Flatten a NamedTuple (solver_kwargs, ha_kwargs) to a plain Dict so a
# ReproManifest payload stays numbers/strings/bools.
function _plain_nt_settings(nt::NamedTuple)
    d = Dict{String,Any}()
    for (k, v) in pairs(nt)
        d[String(k)] = v isa Symbol ? String(v) : v
    end
    return d
end
function _nt_from_settings(d::AbstractDict)
    isempty(d) && return NamedTuple()
    ks = Symbol[Symbol(k) for k in keys(d)]
    vs = Tuple(d[string(k)] for k in ks)
    return NamedTuple{Tuple(ks)}(vs)
end

# ─────────────────────────────────────────────────────────────────────────────
# Manifest ↔ Dict (plain primitives only — for versioned serialization, #347)
# ─────────────────────────────────────────────────────────────────────────────

function _manifest_to_dict(m::ReproManifest)
    settings = Dict{String,Any}()
    for (k, v) in m.settings
        settings[String(k)] = _ser_field(v)
    end
    return Dict{String,Any}(
        "__manifest__"        => true,
        "seed"                => m.seed,
        "rng_type"            => m.rng_type,
        "n_threads"           => m.n_threads,
        "blas_config"         => m.blas_config,
        "blas_threads"        => m.blas_threads,
        "julia_version"       => m.julia_version,
        "package_version"     => m.package_version,
        "dependency_versions" => Dict{String,Any}(m.dependency_versions),
        "os"                  => m.os,
        "machine"             => m.machine,
        "timestamp"           => m.timestamp,
        "git_sha"             => m.git_sha,
        "git_dirty"           => m.git_dirty,
        "data_sha256"         => m.data_sha256,
        "spec_sha256"         => m.spec_sha256,
        "settings"            => settings,
    )
end
_manifest_to_dict(::Nothing) = nothing

function _manifest_from_dict(d::AbstractDict)
    depv = Dict{String,String}()
    for (k, v) in get(d, "dependency_versions", Dict{String,Any}())
        depv[String(k)] = String(v)
    end
    seed = get(d, "seed", nothing)
    d_hash = get(d, "data_sha256", nothing)
    s_hash = get(d, "spec_sha256", nothing)
    return ReproManifest(
        seed === nothing ? nothing : Int(seed),
        String(get(d, "rng_type", "unknown")),
        Int(get(d, "n_threads", 0)),
        String(get(d, "blas_config", "unknown")),
        Int(get(d, "blas_threads", 0)),
        String(get(d, "julia_version", "unknown")),
        String(get(d, "package_version", "unknown")),
        depv,
        String(get(d, "os", "unknown")),
        String(get(d, "machine", "unknown")),
        String(get(d, "timestamp", "unknown")),
        String(get(d, "git_sha", "unknown")),
        Bool(get(d, "git_dirty", false)),
        d_hash === nothing ? nothing : String(d_hash),
        s_hash === nothing ? nothing : String(s_hash),
        begin
            raw = get(d, "settings", Dict{String,Any}())
            s = Dict{String,Any}()
            for (k, v) in raw
                s[String(k)] = _deser_field(v)
            end
            s
        end,
    )
end
_manifest_from_dict(::Nothing) = nothing

# ─────────────────────────────────────────────────────────────────────────────
# Export, diff & standalone reproduction script (INFRA-02 / #1009)
# ─────────────────────────────────────────────────────────────────────────────

function _plain_export_value(v; drop_nothing::Bool=false)
    if v === nothing || v === missing
        return nothing
    elseif v isa Symbol
        return String(v)
    elseif v isa Bool || v isa Integer || v isa AbstractString
        return v
    elseif v isa AbstractFloat
        return isfinite(v) ? Float64(v) : string(v)
    elseif v isa AbstractVector || v isa Tuple
        return Any[_plain_export_value(el; drop_nothing=drop_nothing) for el in v]
    elseif v isa NamedTuple
        out = Dict{String,Any}()
        for (k, val) in pairs(v)
            pv = _plain_export_value(val; drop_nothing=drop_nothing)
            (drop_nothing && pv === nothing) && continue
            out[String(k)] = pv
        end
        return out
    elseif v isa AbstractDict
        out = Dict{String,Any}()
        for (k, val) in v
            pv = _plain_export_value(val; drop_nothing=drop_nothing)
            (drop_nothing && pv === nothing) && continue
            out[String(k)] = pv
        end
        return out
    else
        return string(v)
    end
end

function _manifest_export_dict(m::ReproManifest; drop_nothing::Bool=false)
    d = Dict{String,Any}(
        "rng_type"            => m.rng_type,
        "n_threads"           => m.n_threads,
        "blas_config"         => m.blas_config,
        "blas_threads"        => m.blas_threads,
        "julia_version"       => m.julia_version,
        "package_version"     => m.package_version,
        "dependency_versions" => Dict{String,Any}(m.dependency_versions),
        "os"                  => m.os,
        "machine"             => m.machine,
        "timestamp"           => m.timestamp,
        "git_sha"             => m.git_sha,
        "git_dirty"           => m.git_dirty,
        "settings"            => _plain_export_value(m.settings; drop_nothing=drop_nothing),
    )
    if !drop_nothing || m.seed !== nothing
        d["seed"] = m.seed
    end
    if !drop_nothing || m.data_sha256 !== nothing
        d["data_sha256"] = m.data_sha256
    end
    if !drop_nothing || m.spec_sha256 !== nothing
        d["spec_sha256"] = m.spec_sha256
    end
    return d
end

function _json_escape_string(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\b'
            print(io, "\\b")
        elseif c == '\f'
            print(io, "\\f")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif codepoint(c) < 0x20
            Printf.@printf(io, "\\u%04x", codepoint(c))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function _write_json(io::IO, v, indent::Int=0)
    if v === nothing || v === missing
        print(io, "null")
    elseif v isa Bool
        print(io, v ? "true" : "false")
    elseif v isa Integer
        print(io, v)
    elseif v isa AbstractFloat
        if isfinite(v)
            print(io, v)
        else
            _json_escape_string(io, string(v))
        end
    elseif v isa AbstractString
        _json_escape_string(io, v)
    elseif v isa Symbol
        _json_escape_string(io, String(v))
    elseif v isa AbstractVector || v isa Tuple
        if isempty(v)
            print(io, "[]")
        else
            print(io, '[')
            for (i, el) in enumerate(v)
                i > 1 && print(io, ", ")
                _write_json(io, el, indent)
            end
            print(io, ']')
        end
    elseif v isa AbstractDict
        if isempty(v)
            print(io, "{}")
        else
            println(io, '{')
            ks = sort(collect(keys(v)); by=string)
            pad = " "^(indent + 2)
            for (i, k) in enumerate(ks)
                print(io, pad)
                _json_escape_string(io, string(k))
                print(io, ": ")
                _write_json(io, v[k], indent + 2)
                i < length(ks) && print(io, ',')
                println(io)
            end
            print(io, " "^indent, '}')
        end
    else
        _json_escape_string(io, string(v))
    end
end

"""
    export_manifest(x, path::AbstractString; format::Symbol=:auto) -> String

Export the [`ReproManifest`](@ref) of `x` (or a `ReproManifest` directly) to
`path` as TOML (`:toml`) or RFC 8259 JSON (`:json`). When `format == :auto`,
`.json` paths emit JSON and all other paths emit TOML. Returns `String(path)`.
"""
function export_manifest(x, path::AbstractString; format::Symbol=:auto)
    m = manifest(x)
    m === nothing && throw(ArgumentError(
        "export_manifest: $(typeof(x)) has no attached ReproManifest"))
    fmt = if format === :auto
        endswith(lowercase(String(path)), ".json") ? :json : :toml
    elseif format === :toml || format === :json
        format
    else
        throw(ArgumentError("export_manifest: unsupported format :$format (expected :auto, :toml, or :json)"))
    end
    out_path = String(path)
    dir = dirname(abspath(out_path))
    isdir(dir) || mkpath(dir)
    tmp_path, io = mktemp(dir)
    try
        if fmt === :toml
            d = _manifest_export_dict(m; drop_nothing=true)
            TOML.print(io, d; sorted=true)
        else
            d = _manifest_export_dict(m; drop_nothing=false)
            _write_json(io, d, 0)
            println(io)
        end
        close(io)
        mv(tmp_path, out_path; force=true)
    catch
        try close(io) catch end
        isfile(tmp_path) && try rm(tmp_path; force=true) catch end
        rethrow()
    end
    return out_path
end

"""
    diff_manifests(m1, m2; include_timestamp::Bool=false) -> Dict{String,Tuple{Any,Any}}

Compare two [`ReproManifest`](@ref) records (or manifest-bearing results) and return a
dictionary mapping each differing field or nested key (`"settings.<k>"`,
`"dependency_versions.<pkg>"`) to `(left_value, right_value)`.

# Arguments
- `m1`: first [`ReproManifest`](@ref) or manifest-bearing result object.
- `m2`: second [`ReproManifest`](@ref) or manifest-bearing result object.

# Keyword Arguments
- `include_timestamp::Bool=false`: when `true`, include differences in the UTC
  `timestamp` field in the returned diff dictionary.

# Returns
- `Dict{String,Tuple{Any,Any}}`: differing entries mapped to `(left_value, right_value)`,
  or an empty dictionary when the manifests match.

# Throws
- `ArgumentError`: if either argument does not carry a `ReproManifest`.

# See Also
[`ReproManifest`](@ref), [`manifest`](@ref), [`reproduce`](@ref)
"""
function diff_manifests(x1, x2; include_timestamp::Bool=false)
    m1 = manifest(x1)
    m2 = manifest(x2)
    m1 === nothing && throw(ArgumentError("diff_manifests: first argument ($(typeof(x1))) has no ReproManifest"))
    m2 === nothing && throw(ArgumentError("diff_manifests: second argument ($(typeof(x2))) has no ReproManifest"))
    diffs = Dict{String,Tuple{Any,Any}}()
    scalar_fields = (:seed, :rng_type, :n_threads, :blas_config, :blas_threads,
                     :julia_version, :package_version, :os, :machine,
                     :git_sha, :git_dirty, :data_sha256, :spec_sha256)
    for fn in scalar_fields
        v1 = getfield(m1, fn)
        v2 = getfield(m2, fn)
        isequal(v1, v2) || (diffs[String(fn)] = (v1, v2))
    end
    if include_timestamp && m1.timestamp != m2.timestamp
        diffs["timestamp"] = (m1.timestamp, m2.timestamp)
    end
    for k in union(keys(m1.dependency_versions), keys(m2.dependency_versions))
        v1 = get(m1.dependency_versions, k, nothing)
        v2 = get(m2.dependency_versions, k, nothing)
        isequal(v1, v2) || (diffs["dependency_versions." * k] = (v1, v2))
    end
    for k in union(keys(m1.settings), keys(m2.settings))
        v1 = get(m1.settings, k, nothing)
        v2 = get(m2.settings, k, nothing)
        isequal(v1, v2) || (diffs["settings." * k] = (v1, v2))
    end
    return diffs
end

# Per-type overrides for source-dependent results live in `src/core/repro_methods.jl`.
_repro_script_body(x, m::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\nrep = reproduce(res)"

"""
    repro_script(x; path::AbstractString="model.jld2") -> String

Generate a standalone, runnable Julia script that loads a saved result from
`path`, checks environment provenance, and verifies bit-for-bit reproduction via
[`reproduce`](@ref). For source-dependent result types (e.g., `ImpulseResponse`,
`DIDResult`, `MSForecast`, `SovereignMoments`, `QFMICResult`), emits a valid
multi-argument `reproduce(res, source)` template.
"""
function repro_script(x; path::AbstractString="model.jld2")
    m = manifest(x)
    m === nothing && throw(ArgumentError(
        "repro_script: $(typeof(x)) has no attached ReproManifest"))
    tname = x isa ReproManifest ? "Result" : string(nameof(typeof(x)))
    buf = IOBuffer()
    println(buf, "# Standalone reproduction script for ", tname)
    println(buf, "# Captured: ", m.timestamp)
    println(buf, "# Environment: MacroEconometricModels v", m.package_version,
                 " | Julia ", m.julia_version,
                 " | Threads=", m.n_threads,
                 " | BLAS=", m.blas_threads, "t (", m.blas_config, ")")
    println(buf, "# Git: ", m.git_sha, m.git_dirty ? " (dirty)" : "")
    println(buf, "# RNG: ", m.rng_type, " | seed=", m.seed === nothing ? "unset" : m.seed)
    m.data_sha256 !== nothing && println(buf, "# data_sha256: ", m.data_sha256)
    m.spec_sha256 !== nothing && println(buf, "# spec_sha256: ", m.spec_sha256)
    println(buf, "# Run with: JULIA_NUM_THREADS=", m.n_threads, " julia --project=. reproduce.jl")
    println(buf)
    println(buf, "using MacroEconometricModels")
    println(buf)
    println(buf, _repro_script_body(x, m, path))
    println(buf, "report(rep)")
    println(buf, "@assert rep.matched === true \"Reproduction failed: \$(rep.note)\"")
    return String(take!(buf))
end

# ─────────────────────────────────────────────────────────────────────────────
# reproduce() — re-run a randomized result and compare bit-for-bit
# ─────────────────────────────────────────────────────────────────────────────

"""
    ReproFieldDiff

Per-field comparison record comparing an original result field against its recomputation
during [`reproduce`](@ref).

# Fields
- `name::String`: field name inspected on the result struct.
- `matched::Bool`: `true` if the recomputed field equals the original field (`isequal`).
- `max_abs_diff::Float64`: maximum elementwise absolute difference (`NaN` for non-numeric
  or shape-mismatched fields).

# See Also
[`ReproReport`](@ref), [`reproduce`](@ref)
"""
struct ReproFieldDiff
    name::String
    matched::Bool
    max_abs_diff::Float64   # NaN for non-numeric / shape-mismatched fields
end

"""
    ReproReport

Verification report returned by [`reproduce`](@ref) after re-running a randomized result
from its [`ReproManifest`](@ref) and comparing outputs field by field.

# Fields
- `matched::Union{Bool,Missing}`: `true` or `false` when recomputation ran, or `missing`
  when reproduction could not be attempted (no manifest, no recorded seed, or missing source object).
- `fields::Vector{ReproFieldDiff}`: per-field equality and numerical discrepancy records.
- `seed::Union{Int,Nothing}`: recorded RNG seed used for recomputation, if any.
- `threads_captured::Int`: thread count recorded when the original result was computed.
- `threads_current::Int`: current `Threads.nthreads()` during verification.
- `note::String`: explanatory message describing a mismatch, skipped check, or thread-count caveat.

# See Also
[`ReproFieldDiff`](@ref), [`ReproManifest`](@ref), [`reproduce`](@ref)
"""
struct ReproReport
    matched::Union{Bool,Missing}
    fields::Vector{ReproFieldDiff}
    seed::Union{Int,Nothing}
    threads_captured::Int
    threads_current::Int
    note::String
end

function _repro_field_diff(name::AbstractString, a, b)
    if a isa AbstractArray{<:Real} && b isa AbstractArray{<:Real} && size(a) == size(b)
        d = isempty(a) ? 0.0 : Float64(maximum(abs.(Float64.(a) .- Float64.(b))))
        return ReproFieldDiff(String(name), isequal(a, b), d)
    end
    return ReproFieldDiff(String(name), isequal(a, b), NaN)
end

# Finalize a report from per-field diffs, attaching the thread-count caveat the
# acceptance criteria require (mismatch under a changed thread count is flagged,
# not silently passed).
function _finalize_repro(diffs::Vector{ReproFieldDiff}, m::ReproManifest)
    matched = all(d.matched for d in diffs)
    tc = Threads.nthreads()
    note = if !matched && tc != m.n_threads
        "output differs AND the thread count changed ($(m.n_threads) → $tc); if this " *
        "algorithm is thread-count-sensitive that likely explains the mismatch — re-run " *
        "with JULIA_NUM_THREADS=$(m.n_threads)."
    elseif !matched
        "output differs at the same thread count ($tc); the code or a dependency version " *
        "may have changed since capture."
    elseif tc != m.n_threads
        "matched despite a thread-count change ($(m.n_threads) → $tc): this computation is " *
        "thread-count-invariant."
    else
        "matched bit-for-bit."
    end
    return ReproReport(matched, diffs, m.seed, m.n_threads, tc, note)
end

_no_manifest_report(what::AbstractString) =
    ReproReport(missing, ReproFieldDiff[], nothing, 0, Threads.nthreads(),
        "$what carries no reproducibility manifest; re-run the estimator with a `seed=` " *
        "kwarg to record one.")

_no_seed_report(m::ReproManifest, howto::AbstractString) =
    ReproReport(missing, ReproFieldDiff[], nothing, m.n_threads, Threads.nthreads(),
        "manifest has no recorded seed (an `rng` was passed instead of a `seed`); re-run " *
        "as `$howto` to enable bit-for-bit reproduction.")

_needs_source_report(what::AbstractString, howto::AbstractString) =
    ReproReport(missing, ReproFieldDiff[], nothing, 0, Threads.nthreads(),
        "reproducing a $what needs its source model, which is not retained on the result; " *
        "call `$howto`.")

_needs_callable_report(what::AbstractString, howto::AbstractString) =
    ReproReport(missing, ReproFieldDiff[], nothing, 0, Threads.nthreads(),
        "reproducing a $what requires a non-serializable callable, restriction, or external " *
        "series that is not retained on the result; pass it explicitly via `$howto`.")

"""
    reproduce(result[, source...]; kwargs...) -> ReproReport

Re-run the randomized computation that produced `result` from its stored
reproducibility manifest (same seed) and check the output matches bit-for-bit.
This is the "did my published number actually come from this code" check.

Supported: [`BVARPosterior`](@ref) (self-contained), [`BayesianDSGE`](@ref),
[`KrusellSmithSolution`](@ref), [`ImpulseResponse`](@ref) via `reproduce(ir, model)`,
[`QuantileFactorGrid`](@ref), [`StructuralDFM`](@ref), [`StructuralLP`](@ref),
[`LMSSVARResult`](@ref), [`LanneLuotoGMMResult`](@ref), [`SovereignMoments`](@ref),
[`SovereignEventStudy`](@ref), [`QFMICResult`](@ref), [`GMMMomentSelectionResult`](@ref),
and all other randomized estimators that record a [`ReproManifest`](@ref).
When a result used non-serializable callables, structured restrictions, or external
series, pass `check_func`, `narrative_check`, `restrictions`, `sign_check`,
`sign_restrictions`, `instruments`, `instrument`, `transition_var`, or
`regime_indicator` as keywords. Returns a [`ReproReport`](@ref); `matched` is
`missing` when reproduction cannot be attempted.

# Keyword Arguments
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `z_wedge`: optional additive instrument-path wedge vector entering the counterfactual policy loss or rule.
"""
reproduce(x) = ReproReport(missing, ReproFieldDiff[], nothing, 0, Threads.nthreads(),
    "reproduce() is not implemented for $(typeof(x)); supported: BVARPosterior, " *
    "BayesianDSGE, KrusellSmithSolution, bootstrap ImpulseResponse (reproduce(ir, model)), " *
    "and randomized estimators that record a ReproManifest.")

# ─────────────────────────────────────────────────────────────────────────────
# Display
# ─────────────────────────────────────────────────────────────────────────────

"""Append a one-line reproducibility footer to a result's `show`/`report`. Plain
text (not a table) so it cannot inherit PrettyTables horizontal-crop truncation,
mirroring `_sig_legend`. A no-op when no manifest is attached.

**Opt-in** (#521): emitted only when the `:repro` IOContext key is `true`. The
line pins a git revision and a `+dirty` flag, so leaving it off by default keeps
it out of durable artifacts — built documentation, committed fixtures, golden
files — where a hash goes stale on the next commit. `report(x; repro = true)`
sets the key; so does `show(IOContext(io, :repro => true), x)` for a direct
`show`. The manifest itself is always attached and always inspectable via
`x.manifest`; only this display line is gated."""
function _manifest_footer(io::IO, m::ReproManifest)
    get(io, :repro, false) === true || return nothing
    seedstr = m.seed === nothing ? "unset" : string(m.seed)
    shastr = m.git_sha == "unknown" ? "unknown" :
             first(m.git_sha, 8) * (m.git_dirty ? "+dirty" : "")
    println(io, "Reproducibility: seed=", seedstr, ", threads=", m.n_threads,
                ", pkg v", m.package_version, ", julia ", m.julia_version, ", git ", shastr)
end
_manifest_footer(::IO, ::Nothing) = nothing

function Base.show(io::IO, m::ReproManifest)
    if get(io, :compact, false)
        seedstr = m.seed === nothing ? "unset" : string(m.seed)
        print(io, "ReproManifest(seed=", seedstr, ", rng=", m.rng_type,
              ", threads=", m.n_threads, ", pkg=v", m.package_version, ")")
        return
    end
    rows = Any[
        "seed"         (m.seed === nothing ? "unset" : m.seed);
        "rng"          m.rng_type;
        "threads"      m.n_threads;
        "blas threads" m.blas_threads;
        "julia"        m.julia_version;
        "package"      string("v", m.package_version);
    ]
    # The git line is the only volatile field: it pins a revision that goes stale
    # and flags a dirty tree. `:repro => false` drops it so built docs and other
    # durable artifacts stay stable across commits (#521).
    if get(io, :repro, true) !== false
        rows = vcat(rows, Any["git" string(m.git_sha, m.git_dirty ? " (dirty)" : "")])
    end
    if m.data_sha256 !== nothing
        rows = vcat(rows, Any["data sha256" first(m.data_sha256, 12)])
    end
    if m.spec_sha256 !== nothing
        rows = vcat(rows, Any["spec sha256" first(m.spec_sha256, 12)])
    end
    rows = vcat(rows, Any[
        "os / machine" string(m.os, " / ", m.machine);
        "captured"     m.timestamp;
    ])
    _pretty_table(io, rows;
        title="ReproManifest",
        column_labels=["", ""],
        alignment=[:l, :r])
end

function Base.show(io::IO, r::ReproReport)
    status = r.matched === missing ? "N/A" : (r.matched ? "PASS" : "FAIL")
    if get(io, :compact, false)
        print(io, "ReproReport(", status, ")")
        return
    end
    spec = Any["Status" status]
    if r.seed !== nothing
        spec = vcat(spec, Any["Seed" r.seed])
    end
    if r.threads_captured > 0
        spec = vcat(spec, Any[
            "Threads (captured)" r.threads_captured;
            "Threads (current)"  r.threads_current;
        ])
    end
    _pretty_table(io, spec;
        title="ReproReport",
        column_labels=["", ""],
        alignment=[:l, :r])
    if !isempty(r.fields)
        fdata = Matrix{Any}(undef, length(r.fields), 3)
        for (i, d) in enumerate(r.fields)
            fdata[i, 1] = d.name
            fdata[i, 2] = _yesno(d.matched)
            fdata[i, 3] = isnan(d.max_abs_diff) ? "—" : _fmt(d.max_abs_diff)
        end
        _pretty_table(io, fdata;
            title="Field Verification",
            column_labels=["Field", "Matched", "Max |Δ|"],
            alignment=[:l, :l, :r])
    end
    isempty(strip(r.note)) || _show_note(io, r.note)
end
