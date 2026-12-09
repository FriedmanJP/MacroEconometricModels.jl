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
  `MacroEconometricModels`, `Main.TestFixtures`, `const FAST::Bool`, and
  `const TEST_ROOT::String`.
- **Dedicated isolated workers (`ISOLATED_TESTS`)**: Files that load optional
  weakdeps (`ext/test_constrained_ext`, `io/test_io_ext_parse`,
  `io/test_io_source_parse`) or toggle process-global display state
  (`core/test_display_backends`) run on dedicated workers that are shut down
  immediately after the file finishes.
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

# Full default suite (:unit + :integration, zero skips)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--jobs=4"])'

# Full suite including :slow studies
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--slow", "--jobs=4"])'

# Reduced-sampling smoke mode (transitional --fast flag)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--fast", "--jobs=4"])'

# Specific CI suite partition (dsge | empirical | empirical2 | serialization)
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--suite=empirical", "--jobs=4"])'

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
| `--unit` | Run only `:unit` tier tests (`< 60 s` local TDD loop). Mutually exclusive with `--slow`. |
| `--slow` | Run all tiers (`:unit` + `:integration` + `:slow`). |
| `--fast` | Inject `const FAST = true` into sandboxes (transitional flag; removed in `TEST-03`/`TEST-04`). |
| `--suite=<name>` | Filter to one CI partition: `dsge`, `empirical`, `empirical2`, or `serialization`. |
| `--worker-threads=N` | Override Julia thread count per worker process (default `2`). |
| `--jobs=N` | Number of parallel worker processes (also configurable via `PTR_NUM_JOBS`). |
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

Discovery walks `test/`, skipping out-of-suite directories (`oracle/`,
`dynare_replication/`, `fixtures/`) and `INCLUDED_ONLY` sub-files (currently
`multivariate/factor/test_sdfm_recovery`, which is included by
`multivariate/factor/test_structural_dfm.jl`). Every `test_*.jl` file outside
those directories plus `harness/*_lint.jl` and `harness/ci_defaults_audit.jl` is
discovered automatically.

- **`:unit`** (`< 60 s` wall time): Fast deterministic unit tests, IR/DSL checks,
  and all static lint gates (`harness/api_lint`, `harness/hygiene_lint`,
  `core/test_keyword_lint`, `core/test_diagnostic_lint`,
  `data/dgp/test_dgp_lint`, and fast core unit files).
- **`:integration`** (default tier; mandatory PR CI): Every 11-pillar domain test,
  estimation recovery check, and contract harness with zero skipped assertions.
- **`:slow`** (`--slow`; nightly / pre-release): Heavy MCMC convergence diagnostics,
  Monte Carlo power curves, and multi-minute numerical studies.

---

## 4. Isolation & Hygiene Laws (Enforced by `test/harness/hygiene_lint.jl`)

1. **100% `GPL-3.0-only` Headers**: Every `.jl` file under `test/` (including
   helper, oracle, and replication scripts) must contain the standard 5-line header
   with `# Licensed under GPL-3.0-only. See LICENSE for details.` and must never
   reference `GPL-3.0-or-later`.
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
6. **Zero Runtime `@eval using` / `@eval import`**: Optional test dependencies
   must be imported at top level in files listed in `ISOLATED_TESTS` (and will move
   to isolated `test/ext/Project.toml` in `TEST-05`).
7. **Zero `BLAS.set_num_threads` Mutations**: Workers already pin single-threaded
   OpenBLAS. Only `structural/dsge/test_dsge.jl` is allowlisted to verify the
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

### Transitional Ratchets (`TEST-03` / `TEST-04`)

Legacy files predating `v2.0.0` that still reference `Random.seed!`, `FAST`, or
exceed 800 LOC are frozen in bidirectional ratchet sets inside
`test/harness/hygiene_lint.jl` (`_TEST01_PENDING_SEED_FILES`,
`_TEST01_PENDING_FAST_FILES`, `_TEST01_PENDING_OVERSIZE_FILES`). New violations
fail immediately, and cleaned-up files must be removed from their ratchet set in
the same commit. All three ratchets and the transitional `--fast` flag will be
emptied and removed across `TEST-03` (`#1020`) and `TEST-04` (`#1021`).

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
  `FIXTURE_NK_ECON`, `fixture_dsge_nk()`.
- **HA-DSGE fixtures**: Deferred to `TEST-02` (`#1019`) alongside the 6 universal
  contract harnesses.
