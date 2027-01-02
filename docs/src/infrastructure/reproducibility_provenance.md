# [Reproducibility Provenance](@id reproducibility_provenance)

Bit-for-bit empirical auditability attaches a lightweight provenance record (`ReproManifest`) to randomized estimation and inference results, recording the RNG seed, compute environment, package dependency versions, git revision, input data hashes, and call parameters [kilian_lutkepohl2017](@cite), [litterman1986](@cite). This page documents `ReproManifest`, `capture_manifest`, `manifest`, `has_manifest`, bit-for-bit verification (`reproduce`, `ReproReport`, `ReproFieldDiff`), manifest export (`export_manifest`), provenance diffing (`diff_manifests`), and standalone script generation (`repro_script`).

## Syntax

```julia
# Capture, inspect, and verify reproducibility provenance
m   = capture_manifest(; seed=nothing, rng=nothing, data=nothing, spec=nothing,
                         data_sha256=nothing, spec_sha256=nothing,
                         settings=Dict{String,Any}()) -> ReproManifest
m   = manifest(x) -> Union{ReproManifest,Nothing}
ok  = has_manifest(x) -> Bool
rep = reproduce(result) -> ReproReport
rep = reproduce(result, source) -> ReproReport

# Export, compare, and generate standalone replication scripts
p   = export_manifest(x, path::AbstractString; format=:auto) -> String
dif = diff_manifests(x1, x2; include_timestamp=false) -> Dict{String,Tuple{Any,Any}}
scr = repro_script(x; path="model.jld2") -> String
```

## Quick Start

Inspect the `ReproManifest` automatically attached to the seeded Bayesian VAR posterior:

```@example inf_repro
using MacroEconometricModels, DataFrames

mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
bvar_post = estimate_bvar(mp, 2; n_draws=30, seed=20260717)
report(manifest(bvar_post))
```

Re-run the Bayesian VAR posterior from its stored seed and settings and verify bit-for-bit field equality via `reproduce`:

```@example inf_repro
rep_bvar = reproduce(bvar_post)
report(rep_bvar)
```

Verify a bootstrap `ImpulseResponse` by supplying its source `VARModel` (checked against `manifest.data_sha256` before re-running):

```@example inf_repro
var_m = estimate_var(mp, 2)
ir_boot = irf(var_m, 8; ci_method=:bootstrap, n_boot=30, seed=123)
rep_irf = reproduce(ir_boot, var_m)
report(rep_irf)
```

## Model Specification

To guarantee identical stochastic draws regardless of `Threads.nthreads()` (`1T == NT` invariance), parallel Monte Carlo, bootstrap, and SMC loops draw per-item `UInt64` sub-seeds sequentially from a freshly seeded `Random.Xoshiro(seed)` root generator before dispatching parallel workers, and `reproduce` measures per-field numerical discrepancy against the saved result [sims1980](@cite), [kilian_lutkepohl2017](@cite):

```math
s_1, \dots, s_N \sim \operatorname{Xoshiro}(s_0), \qquad \mathcal{R}_i = \operatorname{Xoshiro}(s_i), \qquad \Delta_f = \max_{k} \left| a_{f,k} - \tilde{a}_{f,k} \right|
```

where:
- ``s_0 \in \mathbb{Z}`` is the canonical integer `seed` stored in `ReproManifest.seed`,
- ``s_i \in \{0, \ldots, 2^{64}-1\}`` is the ``i``-th `UInt64` sub-seed drawn sequentially before parallel execution,
- ``\mathcal{R}_i`` is the independent thread-local `Xoshiro` generator used inside work item ``i``,
- ``\Delta_f`` is the maximum absolute field difference recorded in `ReproFieldDiff` (`0.0` with `matched == true` under exact reproduction).

## Empirical Usage

### Exporting Manifests and Diffing Provenance Across Runs

`export_manifest` writes a `ReproManifest` atomically to TOML or RFC 8259 JSON, while `diff_manifests` identifies every scalar, dependency version, or `settings` entry that changed between two runs (ignoring volatile UTC timestamps by default):

```@example inf_repro
bvar_alt = estimate_bvar(mp, 2; n_draws=30, seed=999)

diff_df = mktempdir() do d
    p_toml = export_manifest(bvar_post, joinpath(d, "manifest.toml"))
    p_json = export_manifest(bvar_post, joinpath(d, "manifest.json"))
    diffs = diff_manifests(bvar_post, bvar_alt)
    DataFrame(Artifact = ["manifest.toml", "manifest.json", "Changed keys (bvar_post vs bvar_alt)", "Seed diff"],
              Detail = ["$(filesize(p_toml)) bytes",
                        "$(filesize(p_json)) bytes",
                        join(sort(collect(keys(diffs))), ", "),
                        string(diffs["seed"])])
end
report(diff_df)
```

### Round-Trip Persistence and Standalone Replication Scripts

`repro_script(result; path=...)` emits a self-contained Julia script documenting the exact software versions, thread count, git revision, data SHA-256 digest, and `reproduce` assertion suitable for journal replication packages:

```@example inf_repro
script_txt = repro_script(bvar_post; path="monetary_bvar.jld2")
report(DataFrame(Check = ["Records package and Julia environment",
                          "Loads monetary_bvar.jld2",
                          "Includes @assert rep.matched === true",
                          "Source hash present on bootstrap IRF"],
                 Verified = [occursin("# Environment:", script_txt),
                             occursin("load_model(\"monetary_bvar.jld2\")", script_txt),
                             occursin("@assert rep.matched === true", script_txt),
                             manifest(ir_boot).data_sha256 !== nothing]))
```

### Capturing Custom Provenance Manifests

Custom simulation scripts can build standalone `ReproManifest` records directly via `capture_manifest`, hashing arbitrary datasets or model specifications and attaching primitive-only configuration metadata:

```@example inf_repro
custom_m = capture_manifest(; seed=42, data=mp,
                            settings=Dict("lags" => 2, "horizon" => 12, "ci_method" => :bootstrap))
report(custom_m)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seed` | `Union{Integer,Nothing}` | `nothing` | Canonical integer RNG seed recorded by `capture_manifest` (`nothing` when an `rng` object was passed directly). |
| `rng` | `Any` | `nothing` | Optional `AbstractRNG` whose concrete type name populates `rng_type` when `seed === nothing`. |
| `data` | `Any` | `nothing` | Input data or source model hashed into `data_sha256` by `capture_manifest`. |
| `spec` | `Any` | `nothing` | Model specification or prior hashed into `spec_sha256` by `capture_manifest`. |
| `data_sha256` | `Union{AbstractString,Nothing}` | `nothing` | Explicit hex digest overriding automatic canonical hashing of `data`. |
| `spec_sha256` | `Union{AbstractString,Nothing}` | `nothing` | Explicit hex digest overriding automatic canonical hashing of `spec`. |
| `settings` | `AbstractDict` | `Dict{String,Any}()` | Primitive-only dictionary of estimator call settings stored in `ReproManifest`. |
| `format` | `Symbol` | `:auto` | Output format in `export_manifest`: `:auto` (`.json` emits JSON; otherwise TOML), `:toml`, or `:json`. |
| `include_timestamp` | `Bool` | `false` | Include UTC `timestamp` differences in `diff_manifests`. |
| `path` | `AbstractString` | `"model.jld2"` | Target model filename embedded inside the script generated by `repro_script`. |

## Stored Results

| Type | Key Fields | Accessors |
|---|---|---|
| `ReproManifest` | `seed::Union{Int,Nothing}`, `rng_type::String`, `n_threads::Int`, `blas_config::String`, `blas_threads::Int`, `julia_version::String`, `package_version::String`, `dependency_versions::Dict{String,String}`, `os::String`, `machine::String`, `timestamp::String`, `git_sha::String`, `git_dirty::Bool`, `data_sha256::Union{String,Nothing}`, `spec_sha256::Union{String,Nothing}`, `settings::Dict{String,Any}` | `report`, `manifest`, `has_manifest`, `export_manifest`, `diff_manifests`, `repro_script`, `show` |
| `ReproReport` | `matched::Union{Bool,Missing}`, `fields::Vector{ReproFieldDiff}`, `seed::Union{Int,Nothing}`, `threads_captured::Int`, `threads_current::Int`, `note::String` | `report`, `show` |
| `ReproFieldDiff` | `name::String`, `matched::Bool`, `max_abs_diff::Float64` | Element of `ReproReport.fields` |

## Methodology

### Memoized Environment Capture and Canonical Hashing

Session-constant metadata (Julia version, package version, `[deps]` versions discovered from `Project.toml` and `Base.loaded_modules`, BLAS configuration via `LinearAlgebra.BLAS.lbt_get_config()` when available, OS/machine, and git commit SHA) is captured once per process via `Base.OncePerProcess`, while runtime `n_threads`, `blas_threads`, and UTC ISO-8601 `timestamp` are queried live on each call. Compile-time fallback constants capture the package version, `[deps]` versions, and git or manifest `git-tree-sha1` / package-slug provenance at include time so relocated binaries lacking `Project.toml` or `.git/` retain complete provenance metadata. Canonical SHA-256 hashing normalizes all IEEE-754 `NaN` bit patterns to `0x7ff8000000000000` and signed `-0.0` to `+0.0` in little-endian byte order so digests match across architectures.

`capture_manifest` enforces a strict primitive-only schema on `settings` (scalars, strings, symbols, 1-D primitive vectors up to 256 elements, tuples up to 64 elements, and shallow primitive dicts), preventing large matrices or model structs from bloating manifest files or breaking TOML/JSON export.

### Error Diagnostics

- `capture_manifest` throws `ArgumentError` if any entry in `settings` contains non-primitive objects (such as matrices, models, or oversized vectors), directing callers to hash them via `data=` instead.
- `export_manifest`, `diff_manifests`, and `repro_script` throw `ArgumentError` if an argument carries no `ReproManifest`, or if `format` is not in `(:auto, :toml, :json)`.
- `reproduce` never throws on missing provenance; it returns `ReproReport(matched=missing, ...)` with an actionable `note` when a result lacks a manifest, lacks a recorded `seed`, or requires a source model argument, and returns `ReproReport(matched=false, ...)` if `data_sha256` disagrees with the supplied source object.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Model Serialization](@ref model_serialization), [Formatted Estimation Tables](@ref estimation_reporting), [Error Taxonomy](@ref error_diagnostics), [Core Infrastructure API](@ref api_core).
