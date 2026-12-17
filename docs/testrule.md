# MacroEconometricModels.jl Test Constitution (`docs/testrule.md`)

This constitution defines the architecture, execution tiers, isolation invariants,
and authoring rules for the `MacroEconometricModels.jl` test suite (`v2.0.0+`,
Julia `>= 1.13`). Static rules in this document are enforced automatically by
`test/harness/hygiene_lint.jl` on every `:unit` and CI run.

---

## 1. Runner Architecture (`ParallelTestRunner.jl`)

`test/runtests.jl` orchestrates tests using **`ParallelTestRunner.jl`** (MIT license):

- **Persistent multi-process workers**: Workers are spawned once via `Malt.jl`,
  initialize `Main.TestFixtures` once per worker (`init_worker_code`), and process
  discovered test files longest-first (LPT scheduling) using persisted run histories.
- **Per-file module isolation**: Every test file executes inside its own fresh
  `gensym` sandbox module under the worker's `Main`. Top-level definitions,
  constants, and bindings never leak across files.
- **Shared sandbox prelude (`init_code`)**: Every sandbox receives
  `Test`, `Random`, `LinearAlgebra`, `Statistics`, `Distributions`, `DataFrames`,
  `MacroEconometricModels`, `Main.TestFixtures`, `Main.TestContracts`, and
  `const TEST_ROOT::String`.
- **Dedicated isolated workers (`ISOLATED_TESTS`)**: Files that toggle
  process-global display state (`reporting/test_display_backends`) run on
  dedicated workers that are shut down immediately after the file finishes.
  Optional `[weakdeps]` extension tests live in their own isolated sub-project
  (`test/ext/Project.toml` + `test/ext/LocalPreferences.toml`) and never pollute
  root `[targets].test`.
- **Bounds-check & coverage propagation**: `--check-bounds=yes` and
  `Pkg.test(coverage=true)` propagate automatically from the parent Julia process
  to every worker via `Base.julia_cmd()`.
- **Worker threading**: Each worker runs with `--threads=2` by default (override
  with `--worker-threads=N`) and single-threaded OpenBLAS (`OPENBLAS_NUM_THREADS=1`),
  preventing BLAS thread oversubscription across workers.

---

## 2. Running Tests

Always run local verification with `--check-bounds=yes` to match Ubuntu/macOS CI:

```bash
# Fast local TDD loop (:unit tier, < 60 s)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--unit"])'

# Full default suite (:unit + :integration, zero skips, zero weakdeps)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--jobs=auto"])'

# Full suite including :slow studies (or strictly :slow via --slow-only)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--slow", "--jobs=auto"])'
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--slow-only", "--jobs=auto"])'

# Specific balanced CI pillar shard (structural-ra | structural-ha | multivariate | econometrics)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--suite=econometrics", "--jobs=auto"])'

# Isolated optional weakdep extensions (JuMP/Ipopt, PATHSolver, NonlinearSolve, XLSX, ZipFile)
OPENBLAS_NUM_THREADS=1 julia --project=test/ext -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project=test/ext --check-bounds=yes test/ext/runtests.jl

# Single file or prefix filter (bypasses tier & suite filtering)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["core/test_kalman", "--jobs=1"])'

# Exclude a prefix with '!'
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["core/", "!core/test_aqua"])'

# List all discovered tests alphabetically
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["--list"])'
```

### Supported CLI Flags

| Flag | Meaning |
|---|---|
| `--unit` | Run only `:unit` tier tests (`< 60 s` local TDD loop). Mutually exclusive with `--slow` and `--slow-only`. |
| `--slow` | Run all tiers (`:unit` + `:integration` + `:slow`). |
| `--slow-only` | Run strictly `:slow` tier studies (used by nightly / pre-release CI). |
| `--suite=<name>` | Filter to one balanced CI pillar shard: `structural-ra`, `structural-ha`, `multivariate`, or `econometrics`. |
| `--worker-threads=N` | Override Julia thread count per worker process (default `2`). |
| `--jobs=N\|auto` | Number of parallel worker processes (`auto` uses `ParallelTestRunner.default_njobs()`; also via `PTR_NUM_JOBS`). |
| `--list` | Print all discovered tests alphabetically and exit. |
| `--verbose` / `--quickfail` | Verbose worker output / stop immediately on first failure. |
| `[!]PREFIX...` | Positional prefix include / `!` exclude filters (bypass tier & suite filters). |

### Standalone DGP White-Noise Lint

Run directly after editing any test file:

```bash
julia --project=. test/data/dgp/test_dgp_lint.jl
```

---

## 3. Execution Tiers & Discovery (`test/harness/tiers.jl`)

Discovery walks `test/`, skipping out-of-suite directories (`ext/`, `fixtures/`,
`fixtures_data/`). Every `test_*.jl` file outside those directories plus
`harness/*_lint.jl` and `harness/ci_defaults_audit.jl` is discovered automatically.

- **`:unit`** (`< 60 s` wall time): Fast deterministic unit tests, IR/DSL checks,
  and all static lint gates (`harness/api_lint`, `harness/hygiene_lint`,
  `harness/test_contracts_smoke`, `core/test_keyword_lint`,
  `core/test_diagnostic_lint`, `data/dgp/test_dgp_lint`, `core/test_exceptions`,
  `core/test_logging`, `math/test_quadrature`, `structural/test_dsl_ir`).
- **`:integration`** (default tier; mandatory PR CI): Every 11-pillar domain test,
  estimation recovery check, promoted CSV oracle check (`test/fixtures_data/`),
  and contract harness with zero skipped assertions.
- **`:slow`** (`--slow`; nightly / pre-release): Heavy MCMC convergence diagnostics,
  200-replication Monte Carlo size/power studies, and multi-minute numerical
  studies (`multivariate/svar/test_svar_mc_slow`,
  `multivariate/nongaussian/test_nongaussian_mc_slow`, etc.).

---

## 4. Isolation & Hygiene Laws (Enforced by `test/harness/hygiene_lint.jl`)

1. **100% `GPL-3.0-only` Headers**: Every `.jl` file under `test/` (including
   helper, oracle, and replication scripts) must contain the standard 5-line header
   with `# Licensed under GPL-3.0-only. See LICENSE for details.` and must never
   use the `-or-later` variant.
2. **Zero `Main.` Namespace Coupling**: Never access `Main.*` or call
   `isdefined(Main, ...)` inside test files. Use the sandbox-injected `TEST_ROOT`
   constant (or `@isdefined(TEST_ROOT)` in standalone-runnable lint scripts).
3. **Zero Conditional `return` Inside `@testset`**: `@testset` lowers to
   `let`/`try`/`finally`, not a function — a conditional `return` (such as
   `FAST && return`) exits the enclosing block and silently skips all subsequent
   sibling `@testset`s. Always guard optional blocks with `if !FAST ... end` or
   split heavy studies into `:slow`.
4. **Zero `ENV`-Based Tiering**: Never read `MACRO_FAST_TESTS`, `MACRO_CI_SUITE`,
   `MACRO_SERIAL_TESTS`, `MACRO_MULTIPROCESS_TESTS`, or `MACRO_CHECK_BOUNDS` inside
   test files. Only explicit opt-in tooling keys (`MACRO_UPDATE_GOLDENS`,
   `MACRO_ORACLE_TESTS`, `BVAR_TOOLBOX`) are permitted.
5. **Zero `Random.seed!` in New Tests**: Never mutate global RNG state. Create a
   local deterministic RNG named literally `rng = Xoshiro(<seed>)` (required by
   `test/data/dgp/test_dgp_lint.jl`) and pass `rng` explicitly to all draws and
   estimators.
6. **Zero Runtime `@eval using` / `@eval import`**: Optional weakdep extension
   tests live strictly in the isolated `test/ext/Project.toml` sub-project
   (with `test/ext/LocalPreferences.toml` pinning `LinearSolve.LoadMKL_JLL = false`
   and `FFTW.provider = "fftw"`). Root `[targets].test` stays strictly
   `["Aqua", "ParallelTestRunner", "Test"]`.
7. **Zero `BLAS.set_num_threads` Mutations**: Workers already pin single-threaded
   OpenBLAS. Only `structural/dsge/test_dsge_constraints.jl` is allowlisted to verify the
   `MadNLPCore` BLAS thread-preservation contract (`#944`) inside `try ... finally`.
8. **Zero `Base.IOError` Swallowing**: Never catch and ignore `Base.IOError` as a
   passing test or silent print fallback.
9. **Temporary File Isolation**: Always write temporary files inside
   `mktempdir() do dir ... end` or `mktemp() do path, io ... end` so parallel
   workers never collide on fixed filenames.
10. **File Size Cap (`<= 800` LOC)**: Keep every test file at or below 800 lines;
    split large domain suites into focused pillar files.
11. **Contract-Harness Requirement (`TEST-02`)**: Cross-cutting contracts
    (serialization round-trip, `Tables.jl`, `StatsAPI.jl`, `reproduce()`,
    `report()`/`show()`, `plot_result()`) belong in universal contract harnesses
    under `test/harness/` rather than duplicated per-model boilerplate files.

### Hygiene Ratchets (Emptied in `TEST-04` / `#1021`, `--fast` Retired in `TEST-05` / `#1022`)

All three bidirectional ratchet sets inside `test/harness/hygiene_lint.jl`
(`_TEST01_PENDING_SEED_FILES`, `_TEST01_PENDING_FAST_FILES`,
`_TEST01_PENDING_OVERSIZE_FILES`) are permanently empty (`Set{String}()`):
zero files across `test/` use `Random.seed!`, reference `FAST`, or exceed 800
LOC, and the transitional `--fast` flag has been retired from `test/runtests.jl`
and `.github/workflows/CI.yml`. Any new violation fails `harness/hygiene_lint`
immediately.

---

## 5. Worker-Cached Fixtures (`test/harness/fixtures.jl`)

`TestFixtures` is loaded once per worker process and imported into every test
sandbox. Treat cached fixture returns as **read-only** (never mutate in place).

- **Pure DGP generators** (explicit `seed` -> local `Xoshiro`):
  `make_var1_data`, `make_ar1_data`, `make_random_walk`, `make_cointegrated_data`,
  `make_factor_data`, `simulate_arch1`, `simulate_garch11`, `_tprint`.
- **Worker-cached datasets** (`Base.Lockable` cache):
  `fixture_dataset(name::Symbol)`, `fixture_fred_md()`, `fixture_fred_qd()`,
  `fixture_pwt()`.
- **Worker-cached canonical models** (`Base.OncePerProcess`):
  `fixture_var()`, `fixture_bvar()`, `fixture_reg()`, `fixture_panel()`,
  `fixture_nk_econ()`, `fixture_dsge_nk()`, `fixture_ha_huggett()`, `fixture_ha_ss()`.
- **Declarative contract catalog (`register_contract!`)**:
  All 5 pillar catalogs (`catalog_data_ts.jl`, `catalog_multivariate.jl`,
  `catalog_reg_teststat_io.jl`, `catalog_structural_dsl_ra.jl`,
  `catalog_structural_ha.jl`) load lazily per pillar on first access via
  `all_contract_entries()` or `contract_entries(pillars...)`, registering lazy
  `ContractEntry` builders via `register_contract!`.

---

## 6. Six Universal Parametric Contract Harnesses (`test/harness/contracts.jl`)

`TestContracts` is loaded once per worker alongside `TestFixtures` and imported
into every test sandbox (`using Main.TestContracts`). Rather than duplicating
per-model boilerplate across 20+ domain `*_serialization.jl` files, every new
exported model or result type registers a 1-line `register_contract!` entry in
its pillar catalog, automatically running all applicable universal gates:

1. **`contract_statsapi(m; check_decomp=:auto, atol=1e-5)`**:
   Verifies `StatsAPI.isfitted`, `nobs > 0`, `coef`/`coefnames` dimension parity,
   `islinear`, `vcov`/`stderror`/`confint` consistency, `ModelCoefTable` schema
   & `Tables.istable`, `fitted`/`residuals`, and `fitted + residuals ≈ response`
   for linear models with direct response decomposition.
2. **`contract_tables(x; check_o1_schema=:auto)`**:
   Verifies `Tables.istable`/`columnaccess`/`rowaccess`, `Tables.schema` column
   parity (with `<= 512` B zero-recomputation allocation budget on data
   containers & $O(1)$-schema models), `DataFrame(x)` materialization, row
   iterator length, and RFC-4180 `write_csv` round-trip.
3. **`contract_serialization_v2(x; mode=:standard, skip_fields=Symbol[], check_consumers=true)`**:
   Verifies `_SERIALIZABLE_TYPES` registration (and exclusion disjointness),
   generic struct construction, plain-payload & 64-hex `payload_sha256` header,
   JLD2 v2 `save_model` -> `model_info` -> `load_model` recursive field equality,
   and (under `mode=:full`) corrupt-payload `model_info` survival, SHA-256
   tamper rejection, bundle `list_bundle_keys`/selective load, and post-load
   consumer parity (`report`, `DataFrame`, `plot_result`, `predict`).
4. **`contract_repro(x, sources...; check_reproduce=:auto, parallel_fn=nothing)`**:
   Verifies `has_manifest`, trailing `:manifest` field, primitive-only
   `ReproManifest.settings`, 64-hex SHA-256 hashes, TOML & strict-JSON
   `export_manifest`, `diff_manifests`, `repro_script`, exact `reproduce`, and
   `1T == NT` invariance via `_with_parallel_region`.
5. **`contract_reporting(x; expect_table=:auto, check_stdout=true)`**:
   Verifies 2-arg `report(io, x)`, zero `stdout` leakage (in-memory `Pipe` +
   `@async read`), tri-backend `:text`/`:latex`/`:html` parity (trademark-clean,
   no `-0.0`, balanced `<table>`/`</table>`, booktabs LaTeX rules), opt-in
   `repro=true` manifest footer, and `coeftable` parity.
6. **`contract_plotting(x; plot_kwargs...)`**:
   Verifies `PlotOutput` HTML/fragment structure, offline self-containment (no
   external `http(s)://` URLs), strict embedded JSON parsing across all data
   literals, and pure-Julia `PX` `:default`/`:dark` SVG XML well-formedness —
   100% in memory with zero temp-file churn.

### 100% Registry Completeness Invariant

Both `test/harness/test_contracts_smoke.jl` (`:unit` tier) and
`test/core/test_serialization.jl` assert that the set of registered
`serial=true` catalog entries equals `Set(keys(_SERIALIZABLE_TYPES))` (442/442)
with zero duplicates, guaranteeing that no serializable type can ever be added
without live contract coverage.
