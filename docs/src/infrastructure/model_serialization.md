# [Model Serialization](@id model_serialization)

Durable model persistence stores fitted econometric models, Bayesian posteriors, compiled structural `Economy` objects, and named multi-model study bundles inside group-structured, version-tagged JLD2 v2 containers with atomic writes and SHA-256 integrity checking [kilian_lutkepohl2017](@cite), [sims1980](@cite). This page documents `save_model`, `load_model`, `model_info`, `list_bundle_keys`, `SERIALIZATION_FORMAT_VERSION`, and the module-public schema hooks `serial_fields` and `serial_construct`.

## Syntax

```julia
# Persist a single model, data container, or named bundle (atomic write)
save_model(model, path::AbstractString; note="", compress=false) -> String
save_model(objs::Union{AbstractDict{String,<:Any},AbstractVector}, path::AbstractString;
           note="", compress=false) -> String

# Reconstruct a single model, full bundle, or one selective bundle entry
obj   = load_model(path::AbstractString; verify_integrity=true)
entry = load_model(path::AbstractString, key::AbstractString; verify_integrity=true)

# O(1) header metadata and bundle key inspection (never touches payload datasets)
info  = model_info(path::AbstractString) -> Dict{String,Any}
keys  = list_bundle_keys(path::AbstractString) -> Vector{String}

# Declarative serialization schema hooks (module-public API)
MacroEconometricModels.serial_fields(::Type{T}) -> Tuple{Vararg{Symbol}}
MacroEconometricModels.serial_construct(::Type{T}, nt::NamedTuple; type_params=nothing) -> T
```

## Quick Start

Save the empirical US monetary `VARModel` with compression and reload it with automatic SHA-256 payload verification, printing the reconstructed model report:

```@example inf_serial
using MacroEconometricModels, DataFrames, JLD2

mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)
reloaded_var = mktempdir() do d
    path = joinpath(d, "monetary_var.jld2")
    save_model(var_m, path; note="us-monetary-var2", compress=true)
    load_model(path)
end
report(reloaded_var)
```

Bundle multiple models into one archive, inspect bundle keys in ``O(1)`` time without touching payloads, and selectively load only the `"bvar"` posterior:

```@example inf_serial
bvar_post = estimate_bvar(mp, 2; n_draws=30, seed=20260717)

var_only, bundle_df = mktempdir() do d
    bpath = joinpath(d, "monetary_bundle.jld2")
    save_model(Dict("var" => var_m, "bvar" => bvar_post), bpath; note="paired-study")
    klist = list_bundle_keys(bpath)
    info = model_info(bpath)
    v_loaded = load_model(bpath, "var")
    df = DataFrame(Check = ["Format version", "Bundle flag", "Stored keys", "Exact B matrix match"],
                   Value = [string(info["format_version"]),
                            string(info["bundle"]),
                            join(klist, ", "),
                            string(v_loaded.B == var_m.B && v_loaded.Sigma == var_m.Sigma)])
    (v_loaded, df)
end
report(var_only)
report(bundle_df)
```

## Model Specification

Raw Julia `Serialization.serialize` embeds compiler-internal type layouts that break across Julia minor releases and struct revisions. `save_model` instead reduces every registered struct into plain primitives (numbers, strings, symbols, booleans, arrays, `nothing`, and tagged dictionaries) stored in a group-structured JLD2 v2 container (`SERIALIZATION_FORMAT_VERSION == 2`) protected by a deterministic canonical SHA-256 payload digest [litterman1986](@cite):

```math
h(P) = \operatorname{SHA256}\!\bigl(\operatorname{enc}(P)\bigr) \in \{0, 1\}^{256}
```

where:
- ``P`` is the flattened plain-data payload dictionary written to `f["payload"]` (or `f["entries/<slot>/payload"]` in bundles), with any trailing `ReproManifest` stored once in `header["manifest"]` and omitted from ``P``,
- ``\operatorname{enc}(P)`` is the domain-tagged, key-sorted recursive byte encoding covering dictionaries, typed arrays, tuples, scalars, enums, and strings,
- ``h(P)`` is the 64-character lowercase hexadecimal digest recorded in `header["payload_sha256"]` and verified automatically on `load_model(...; verify_integrity=true)`.

| File Mode | JLD2 Group Paths | Read Complexity and Invariants |
|---|---|---|
| Single object | `f["header"]`, `f["payload"]` | `model_info` reads only `f["header"]` (`O(1)`); single-copy `manifest` lives in `header["manifest"]` |
| Named bundle (`Dict` / `Vector`) | `f["header"]`, `f["entries/<slot>/header"]`, `f["entries/<slot>/payload"]` | `list_bundle_keys` and `model_info` touch only `f["header"]`; `load_model(path, key)` loads one entry without reading siblings |

## Empirical Usage

### Compressed Containers and Zero-Eval DSL Round-Trips

Saving a compiled structural `Economy` persists only its pure-data intermediate representation (`(:name, :blocks, :ir)`) and recompiles its `TapeKernel` deterministically upon `load_model` with zero runtime `eval`, reproducing the perturbation solution to machine precision:

```@example inf_serial
nk_econ = @model SerNK linear=true begin
    @parameters begin
        β = 0.99
        κ = 0.3
        φ_π = 1.5
        ρ = 0.8
        σ = 0.01
    end
    @variables y, π_inf, d
    @shocks ε ~ Normal(0, σ)
    @equations begin
        :is   => y[t] = 𝔼[y[t + 1]] - (φ_π * π_inf[t] - 𝔼[π_inf[t + 1]]) + d[t]
        :nkpc => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :dem  => d[t] = ρ * d[t - 1] + ε[t]
    end
end
sol_orig = solve(nk_econ)

econ_rt, rt_df = mktempdir() do d
    p_raw  = joinpath(d, "bvar_raw.jld2")
    p_cmp  = joinpath(d, "bvar_cmp.jld2")
    p_econ = joinpath(d, "nk_econ.jld2")
    save_model(bvar_post, p_raw; note="uncompressed")
    save_model(bvar_post, p_cmp; note="compressed", compress=true)
    save_model(nk_econ, p_econ; note="compiled-dsl")

    has_groups = JLD2.jldopen(p_cmp, "r") do f
        haskey(f, "header") && haskey(f, "payload") && !haskey(f["payload"], "manifest")
    end
    e_loaded = load_model(p_econ)
    sol_diff = maximum(abs, sol_orig.G1 .- solve(e_loaded).G1)

    df = DataFrame(Property = ["JLD2 v2 groups & single-copy manifest",
                               "Compressed size < uncompressed size",
                               "Economy G1 max round-trip diff",
                               "Economy serial_fields"],
                   Result = [string(has_groups),
                             string(filesize(p_cmp) < filesize(p_raw)),
                             string(round(sol_diff; digits=14)),
                             string(MacroEconometricModels.serial_fields(Economy))])
    (e_loaded, df)
end
report(econ_rt)
report(rt_df)
```

### Atomic Writes and Header Inspection

Every `save_model` call streams into a hidden sibling temporary file (`.<name>.tmp.<pid>.<ns>`) and commits via atomic filesystem rename (`mv(tmp, abs_path; force=true)`), leaving pre-existing archives intact if serialization fails mid-write. Inspecting `model_info(path)` returns metadata (`format_version`, `package_version`, `julia_version`, `created`, `type`, `type_params`, `note`, `bundle`, `manifest`, `payload_sha256`) without allocating payload arrays:

```@example inf_serial
hdr_df = mktempdir() do d
    path = joinpath(d, "bvar_hdr.jld2")
    save_model(bvar_post, path; note="baseline-niw", compress=true)
    info = model_info(path)
    DataFrame(Header_Key = ["format_version", "type", "note", "bundle", "payload_sha256 (prefix)"],
              Value = [string(info["format_version"]),
                       info["type"],
                       info["note"],
                       string(info["bundle"]),
                       first(info["payload_sha256"], 16)])
end
report(hdr_df)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `note` | `AbstractString` | `""` | Free-form annotation stored in `header["note"]` by `save_model`. |
| `compress` | `Bool` | `false` | Enable zlib dataset compression when writing JLD2 payloads in `save_model`. |
| `verify_integrity` | `Bool` | `true` | Verify `header["payload_sha256"]` against the loaded payload in `load_model`. |

## Stored Results

| Symbol / Function | Return Type / Value | Role |
|---|---|---|
| `SERIALIZATION_FORMAT_VERSION` | `2` (`Int` constant) | Active container schema version validated strictly by `load_model` |
| `save_model(obj, path; ...)` | `String` | Writes atomic JLD2 v2 container and returns `path` |
| `load_model(path[, key]; ...)` | Original model, `Dict{String,Any}` bundle, or selected entry | Validates schema version and SHA-256 digest before reconstructing |
| `model_info(path)` | `Dict{String,Any}` | `O(1)` header metadata dictionary (includes per-entry headers under `"entries"` for bundles) |
| `list_bundle_keys(path)` | `Vector{String}` | Sorted entry keys read from `f["header"]` without touching payloads |

## Methodology

### Declarative Schema Protocol and Leaf Codecs

The module-public hooks `MacroEconometricModels.serial_fields(::Type{T})` (defaulting to `fieldnames(T)`) and `MacroEconometricModels.serial_construct(::Type{T}, nt; type_params=nothing)` govern flattening and reconstruction across all registered types:

| Value Kind | On-Disk Representation | Reconstruction Policy |
|---|---|---|
| Nested package structs | Tagged `Dict` (`__struct__`) | Recursive `serial_construct` dispatch by type name |
| `SparseMatrixCSC` | Tagged `Dict` (`__sparse__`) | Rebuilt from `m`, `n`, `colptr`, `rowval`, `nzval` |
| `Distributions.jl` objects | Tagged `Dict` (`__distribution__`) | Named distribution reconstruction; custom `<: Distribution` rejected |
| `Economy` and `EconomyIR` | Pure-data IR (`:name`, `:blocks`, `:ir`) | Recompiles `TapeKernel` deterministically with zero `eval` |
| Named functions / callable structs | Module + symbol tag or `__struct__` | Resolved from `MacroEconometricModels`, `Base`, or `Main`; anonymous closures rejected |
| `LinearAlgebra.Factorization` caches | Dropped (`nothing`) | Recomputed lazily on demand |

### Error Diagnostics

`save_model`, `load_model`, `model_info`, and `list_bundle_keys` raise typed `SerializationError <: MacroModelError` on every persistence failure:

- Attempting to serialize an unregistered type or an anonymous closure (such as `x -> x + 1`).
- Opening a non-existent path, malformed JLD2 file lacking `"header"`, or legacy `format_version != 2` container (naming expected versus found version).
- Requesting `load_model(path, key)` on a single-object file or with a key absent from the bundle (listing available keys).
- Detecting payload tampering or corruption where the recomputed SHA-256 digest disagrees with `header["payload_sha256"]` (when `verify_integrity = true`).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Reproducibility Provenance](@ref reproducibility_provenance), [Error Taxonomy](@ref error_diagnostics), [Formatted Estimation Tables](@ref estimation_reporting), [Bayesian VAR](@ref bvar), [Core Infrastructure API](@ref api_core).
