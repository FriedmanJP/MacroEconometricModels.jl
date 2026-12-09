# [Serialization v2 & Reproducibility Provenance](@id serialization_repro)

Durable model persistence and bit-for-bit empirical auditability are built directly into the core infrastructure of **MacroEconometricModels.jl**. This page documents versioned JLD2 v2 group-structured persistence (`save_model`, `load_model`, `model_info`, `list_bundle_keys`, `SERIALIZATION_FORMAT_VERSION`, and the `public` schema hooks `serial_fields` and `serial_construct`) alongside reproducibility provenance (`ReproManifest`, `capture_manifest`, `manifest`, `has_manifest`, `reproduce`, `ReproReport`, `ReproFieldDiff`, `export_manifest`, `diff_manifests`, `repro_script`) and thread-count-invariant `Xoshiro` seeding.

```@setup ser_repro
using MacroEconometricModels, JLD2, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

# Synthetic stationary 2-variable VAR(1) dataset
T_obs = 80
A_true = [0.55 0.12; -0.08 0.45]
Y_sim = zeros(T_obs, 2)
for t in 2:T_obs
    Y_sim[t, :] = A_true * Y_sim[t - 1, :] .+ 0.5 .* randn(rng, 2)
end
var_m = estimate_var(Y_sim, 1; varnames=["output", "inflation"])
bvar_post = estimate_bvar(Y_sim, 1; n_draws=25, seed=20260717)
ir_boot = irf(var_m, 6; ci_method=:bootstrap, n_boot=12, seed=123)

# Compact linear NK Economy to verify zero-eval TapeKernel reconstruction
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
```

## Syntax

```julia
# Versioned JLD2 v2 persistence, bundles, and O(1) header inspection
save_model(model, path::AbstractString; note="", compress=false) -> String
save_model(objs::Union{AbstractDict{String,<:Any},AbstractVector}, path::AbstractString;
           note="", compress=false) -> String
load_model(path::AbstractString; verify_integrity=true)
load_model(path::AbstractString, key::AbstractString; verify_integrity=true)
model_info(path::AbstractString) -> Dict{String,Any}
list_bundle_keys(path::AbstractString) -> Vector{String}

# Declarative serialization schema protocol (module-public hooks)
MacroEconometricModels.serial_fields(::Type{T}) -> Tuple{Vararg{Symbol}}
MacroEconometricModels.serial_construct(::Type{T}, nt::NamedTuple; type_params=nothing) -> T

# Reproducibility manifests, verification, export, diffing, and script generation
capture_manifest(; seed=nothing, rng=nothing, data=nothing, spec=nothing,
                   data_sha256=nothing, spec_sha256=nothing,
                   settings=Dict{String,Any}()) -> ReproManifest
manifest(x) -> Union{ReproManifest,Nothing}
has_manifest(x) -> Bool
reproduce(result) -> ReproReport
reproduce(result, source) -> ReproReport
export_manifest(x, path::AbstractString; format=:auto) -> String
diff_manifests(x1, x2; include_timestamp=false) -> Dict{String,Tuple{Any,Any}}
repro_script(x; path="model.jld2") -> String
```

## Quick Start

Persist a seeded Bayesian VAR posterior to a versioned JLD2 v2 container, inspect its header in `O(1)` time without reading the payload, reload it with SHA-256 integrity checking, and verify bit-for-bit reproduction:

```@example ser_repro
rep = mktempdir() do d
    path = joinpath(d, "bvar.jld2")
    save_model(bvar_post, path; note="baseline-niw", compress=true)
    info = model_info(path)
    reloaded = load_model(path)
    reproduce(reloaded)
end
rep
```

Save multiple models into one named bundle, list stored keys without loading any payload, and selectively deserialize a single entry:

```@example ser_repro
mktempdir() do d
    bpath = joinpath(d, "study_bundle.jld2")
    save_model(Dict("var" => var_m, "bvar" => bvar_post), bpath; note="paired-run")
    keys_found = list_bundle_keys(bpath)
    var_only = load_model(bpath, "var")
    (keys = keys_found,
     var_exact = var_only.B == var_m.B && var_only.Sigma == var_m.Sigma,
     header_bundle = model_info(bpath)["bundle"])
end
```

Export an attached `ReproManifest` to TOML and JSON and diff provenance against an alternative run:

```@example ser_repro
bvar_alt = estimate_bvar(Y_sim, 1; n_draws=25, seed=999)
mktempdir() do d
    toml_p = export_manifest(bvar_post, joinpath(d, "manifest.toml"))
    json_p = export_manifest(bvar_post, joinpath(d, "manifest.json"))
    diffs = diff_manifests(bvar_post, bvar_alt)
    (toml_bytes = filesize(toml_p),
     json_bytes = filesize(json_p),
     diff_keys = sort(collect(keys(diffs))),
     seed_pair = diffs["seed"])
end
```

## Specification & Usage

### Group-Structured JLD2 v2 Container & Atomic Persistence

Raw Julia `Serialization.serialize` is fragile across Julia minor releases and struct field additions. `save_model` instead reduces every model, result, and data container to plain primitives (numbers, strings, symbols, booleans, arrays, `nothing`, and tagged dictionaries) written into a group-structured JLD2 v2 container (`SERIALIZATION_FORMAT_VERSION == 2`):

| File Mode | JLD2 Group Paths | Read Complexity & Invariants |
|---|---|---|
| Single object | `f["header"]`, `f["payload"]` | `model_info` reads only `f["header"]` (`O(1)`); single-copy `manifest` lives in `header["manifest"]` and is omitted from `payload` |
| Named bundle (`Dict` / `Vector`) | `f["header"]`, `f["entries/<slot>/header"]`, `f["entries/<slot>/payload"]` | `list_bundle_keys` and `model_info` touch only `f["header"]`; `load_model(path, key)` loads one entry without touching siblings |

Every write streams into a hidden sibling temporary file and commits via atomic rename (`mv(tmp, abs_path; force=true)`), leaving any pre-existing file untouched if serialization fails. Integrity verification hashes the canonical recursive representation of the payload with SHA-256 and checks bit-for-bit equality during `reproduce`:

```math
h(P) = \operatorname{SHA256}\!\bigl(\operatorname{enc}(P)\bigr) \in \{0, 1\}^{256}, \qquad \Delta_f = \max_{i} \left| a_{f,i} - \tilde{a}_{f,i} \right|
```

where:
- ``P`` is the flattened plain-data payload dictionary produced by `_to_serializable`
- ``\operatorname{enc}(P)`` is the domain-tagged, key-sorted canonical byte stream encoding container tags, array element types, dimensions, and normalized values
- ``h(P)`` is the 64-character lowercase hexadecimal digest stored in `header["payload_sha256"]` and verified by `load_model(...; verify_integrity=true)`
- ``\Delta_f`` is the per-field maximum absolute discrepancy recorded in `ReproFieldDiff` (`0.0` with `matched == true` under exact reproduction)

```@example ser_repro
mktempdir() do d
    p_raw = joinpath(d, "bvar_raw.jld2")
    p_cmp = joinpath(d, "bvar_cmp.jld2")
    p_econ = joinpath(d, "nk_econ.jld2")
    save_model(bvar_post, p_raw; note="uncompressed")
    save_model(bvar_post, p_cmp; note="compressed", compress=true)
    save_model(nk_econ, p_econ; note="compiled-dsl")

    jld_groups = JLD2.jldopen(p_cmp, "r") do f
        (has_header = haskey(f, "header"), has_payload = haskey(f, "payload"),
         payload_no_manifest = !haskey(f["payload"], "manifest"))
    end
    econ_rt = load_model(p_econ)
    sol_diff = maximum(abs, sol_orig.G1 .- solve(econ_rt).G1)
    closure_err = try
        save_model(Dict("bad" => (x -> x + 1)), joinpath(d, "bad.jld2"))
        nothing
    catch e
        typeof(e)
    end
    (format_ver = model_info(p_cmp)["format_version"],
     jld_groups = jld_groups,
     compressed_smaller = filesize(p_cmp) < filesize(p_raw),
     econ_sol_diff = sol_diff,
     closure_rejected = closure_err)
end
```

### Reproducibility Manifests & Thread-Count-Invariant Seeding

Randomized estimators (`estimate_bvar`, bootstrap `irf`, `estimate_sv`, `estimate_tvpvar`, `estimate_dsge_bayes`, `estimate_did`, Markov-switching and threshold forecasts, and others) accept an explicit `seed` keyword, construct a fresh `Random.Xoshiro(seed)`, and attach a `ReproManifest` as their trailing struct field. Session-constant environment details (Julia version, package version, `[deps]` versions, BLAS configuration, OS/machine, and git revision) are memoized once per process via `Base.OncePerProcess`, while `n_threads`, `blas_threads`, and UTC `timestamp` are captured live on each call.

To ensure parallel Monte Carlo, bootstrap, and SMC loops produce identical draws regardless of `Threads.nthreads()`, randomized loops pre-draw per-item seeds sequentially before spawning parallel workers:

```math
s_1, \dots, s_N \sim \operatorname{Xoshiro}(s_0), \qquad \mathcal{R}_i = \operatorname{Xoshiro}(s_i) \quad (i = 1, \dots, N)
```

where:
- ``s_0`` is the canonical integer `seed` recorded in `ReproManifest.seed`
- ``s_i \in \{0, \dots, 2^{64}-1\}`` is the ``i``-th `UInt64` sub-seed drawn sequentially from the root generator before parallel dispatch
- ``\mathcal{R}_i`` is the thread-local `Xoshiro` generator instantiated inside work item ``i``, guaranteeing thread-count invariance (``1\text{T} = N\text{T}``)

When a result does not retain its source input (such as a bootstrap `ImpulseResponse` or `DIDResult`), `ReproManifest` stores `data_sha256` and `reproduce(result, source)` verifies the source object's canonical SHA-256 digest before re-running. Passing `repro=true` to `report` appends an opt-in one-line provenance footer while keeping default printed tables free of volatile git hashes.

```@example ser_repro
m = manifest(bvar_post)
rep_irf = reproduce(ir_boot, var_m)
script_txt = repro_script(bvar_post; path="bvar.jld2")
(has_man = has_manifest(bvar_post),
 seed = m.seed,
 rng_type = m.rng_type,
 irf_repro_matched = rep_irf.matched,
 settings_keys = sort(collect(keys(m.settings))),
 var_serial_fields = MacroEconometricModels.serial_fields(VARModel),
 econ_serial_fields = MacroEconometricModels.serial_fields(Economy),
 script_has_assert = occursin("@assert rep.matched === true", script_txt))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `note` | `AbstractString` | `""` | Free-form human-readable annotation stored in `header["note"]` by `save_model` |
| `compress` | `Bool` | `false` | Enable zlib compression on JLD2 datasets written by `save_model` |
| `verify_integrity` | `Bool` | `true` | Verify `header["payload_sha256"]` against the loaded payload in `load_model` |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Canonical RNG seed recorded by `capture_manifest` (`nothing` when an `rng` object was passed directly) |
| `rng` | `Any` | `nothing` | Optional `AbstractRNG` whose concrete type name populates `rng_type` when `seed === nothing` |
| `data` | `Any` | `nothing` | Input data or source model hashed into `data_sha256` by `capture_manifest` |
| `spec` | `Any` | `nothing` | Model specification or prior hashed into `spec_sha256` by `capture_manifest` |
| `data_sha256` | `Union{AbstractString,Nothing}` | `nothing` | Explicit hex digest overriding automatic hashing of `data` |
| `spec_sha256` | `Union{AbstractString,Nothing}` | `nothing` | Explicit hex digest overriding automatic hashing of `spec` |
| `settings` | `AbstractDict` | `Dict{String,Any}()` | Primitive-only dictionary of estimator settings stored in `ReproManifest` |
| `format` | `Symbol` | `:auto` | Output format in `export_manifest`: `:auto` (`.json` → JSON, otherwise TOML), `:toml`, or `:json` |
| `include_timestamp` | `Bool` | `false` | Include UTC `timestamp` differences in `diff_manifests` |
| `path` | `AbstractString` | `"model.jld2"` | Target model filename embedded inside the script emitted by `repro_script` |

## Stored Results

| Symbol / Type | Key Fields / Keys | Accessors & Behavior |
|---|---|---|
| `SERIALIZATION_FORMAT_VERSION` | `2` (`Int` constant) | Schema version checked strictly by `load_model` |
| `model_info(path)` | `Dict{String,Any}` with keys `"format_version"`, `"package_version"`, `"julia_version"`, `"created"`, `"type"`, `"type_params"`, `"note"`, `"bundle"`, `"manifest"`, `"payload_sha256"` (plus `"entries"` for bundles) | Reads `f["header"]` only in `O(1)` time without touching payloads |
| `ReproManifest` | `seed`, `rng_type`, `n_threads`, `blas_config`, `blas_threads`, `julia_version`, `package_version`, `dependency_versions`, `os`, `machine`, `timestamp`, `git_sha`, `git_dirty`, `data_sha256`, `spec_sha256`, `settings` | `manifest(x)`, `has_manifest(x)`, `export_manifest`, `diff_manifests`, `repro_script`, `show` |
| `ReproReport` | `matched::Union{Bool,Missing}`, `fields::Vector{ReproFieldDiff}`, `seed::Union{Int,Nothing}`, `threads_captured::Int`, `threads_current::Int`, `note::String` | Returned by `reproduce`; displays summary and per-field table via `show` |
| `ReproFieldDiff` | `name::String`, `matched::Bool`, `max_abs_diff::Float64` | Per-field numerical comparison (`NaN` for non-numeric or shape-mismatched fields) |

## Methods & Formulas

### Declarative Schema Protocol & Zero-Eval Reconstruction

The module-public hooks `serial_fields(::Type{T})` (defaulting to `fieldnames(T)`) and `serial_construct(::Type{T}, nt; type_params=nothing)` govern how every registered type flattens and reconstructs across leaf codecs:

| Value Kind | On-Disk Representation | Reconstruction Policy |
|---|---|---|
| Nested package structs | Tagged `Dict` (`__struct__`) | Recursive `serial_construct` dispatch by type name |
| `SparseMatrixCSC` | Tagged `Dict` (`__sparse__`) | Rebuilt from `m`, `n`, `colptr`, `rowval`, `nzval` |
| `Distributions.jl` objects | Tagged `Dict` (`__distribution__`) | Named distribution reconstruction; custom `<: Distribution` rejected |
| `Economy` / `EconomyIR` | Pure-data IR (`:name`, `:blocks`, `:ir`) | Recompiles `TapeKernel` deterministically on load with zero `eval` |
| Named functions / callable structs | Module + symbol tag or `__struct__` | Resolved from `MacroEconometricModels`, `Base`, or `Main`; anonymous closures rejected |
| `LinearAlgebra.Factorization` caches | Dropped (`nothing`) | Recomputed on demand by state-space / SSJ constructors |

### Provenance Guards & Typed Error Diagnostics

`capture_manifest` enforces a primitive-only schema on `settings` (scalars, strings, symbols, 1-D primitive vectors up to 256 elements, tuples up to 64 elements, and shallow primitive dicts), rejecting matrices or model structs with `ArgumentError` so manifests stay lightweight and export cleanly to TOML and JSON. Hash normalization canonicalizes all IEEE-754 `NaN` payloads to `0x7ff8000000000000` and signed `-0.0` to `+0.0` in little-endian byte order so digests match across architectures.

- `SerializationError`: raised by `save_model`, `load_model`, `model_info`, and `list_bundle_keys` on unsupported types, anonymous closures, missing files, legacy format versions (`format_version != 2`), missing bundle keys, malformed containers, or SHA-256 payload mismatch.
- `ArgumentError`: raised by `export_manifest`, `diff_manifests`, and `repro_script` when an argument lacks an attached `ReproManifest`, when `format` is invalid, or when `settings` contains non-primitive objects.
- `ReproReport(matched=missing, ...)`: returned without throwing when `reproduce` is called on a result with no manifest, no recorded `seed` (caller passed an `rng`), or a missing required source model.

## References

- [kilian_lutkepohl2017](@cite)
- [litterman1986](@cite)
- [sims1980](@cite)

**See also:** [Reporting, Tables & Bibliographic Output](@ref reporting_tables), [Diagnostics, Scoped Logging & Math Kernels](@ref diagnostics_math), [VAR & Bayesian VAR](@ref var_bvar), [DSL & Model Specification](@ref dsl_overview), [API Reference](@ref api_page).
