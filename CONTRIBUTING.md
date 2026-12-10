# Contributing to MacroEconometricModels.jl

Thank you for your interest in contributing. This guide explains how to report bugs, request features, and submit pull requests.

## Reporting Bugs

Open an [issue](https://github.com/FriedmanJP/MacroEconometricModels.jl/issues) with:

- A clear, descriptive title
- Minimal reproducible example (MWE)
- Expected vs. actual behavior
- Julia version (`versioninfo()`) and package version (`Pkg.status("MacroEconometricModels")`)

## Requesting New Features or Models

Open an [issue](https://github.com/FriedmanJP/MacroEconometricModels.jl/issues) with:

- A description of the feature or econometric model
- Key references (papers, textbooks) for new models
- A brief explanation of why it would be useful

## Pull Requests

Pull requests are welcome for bug fixes and new models/features. Before starting significant work, please open an issue first to discuss the approach.

### Setup

```bash
git clone https://github.com/FriedmanJP/MacroEconometricModels.jl.git
cd MacroEconometricModels.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Workflow

1. Fork the repository and create a branch from `main`
2. Make your changes
3. Add tests in the appropriate `test/` subdirectory (mirror the `src/` structure)
4. Run the test suite and confirm all tests pass:
   ```bash
   # Fast local unit & lint loop (< 60 s)
   julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["--unit"])'

   # Full default suite
   julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"])'
   ```
5. Submit a pull request against `main`

### Guidelines

- Follow existing code conventions: `T<:AbstractFloat` type parameters, `robust_inv` over raw `inv`, `_` prefix for internal helpers
- Use `Optim.optimize` / `Optim.LBFGS()` (qualified calls, not bare names)
- Add docstrings for all public functions
- New models should include: types in `types.jl`, estimation, analysis functions, tests, and a documentation page
- Keep PRs focused — one feature or fix per PR

### Test Architecture

Tests run via `ParallelTestRunner.jl` in isolated per-file sandbox modules across
persistent multi-process workers, organized into three tiers (`:unit`, `:integration`,
`:slow`) and four CI suite partitions (`dsge`, `empirical`, `empirical2`, `serialization`).
See [`docs/testrule.md`](docs/testrule.md) for the full test constitution, fixture
library, and hygiene rules.

Common invocations:
```bash
# Run a single file or directory prefix sequentially for debugging
julia --project=. -e 'using Pkg; Pkg.test(; julia_args=["--check-bounds=yes"], test_args=["core/test_kalman", "--jobs=1"])'

# List all discovered tests
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["--list"])'

# Run the standalone DGP white-noise lint after editing test files
julia --project=. test/data/dgp/test_dgp_lint.jl
```

### Code Architecture

`src/` and `test/` share an identical **11-pillar layout**: `core`, `math`, `data`,
`timeseries`, `multivariate`, `regression`, `teststat`, `structural`, `io`, `reporting`,
and `plotting`. Governance contracts live in [`docs/apirule.md`](docs/apirule.md),
[`docs/docrule.md`](docs/docrule.md), [`docs/plotrule.md`](docs/plotrule.md),
[`docs/diagnosticrule.md`](docs/diagnosticrule.md), and [`docs/testrule.md`](docs/testrule.md).

Key conventions to follow when contributing:

- **Include order matters**: Source files follow explicit dependency ordering in `src/MacroEconometricModels.jl` across the 11 pillars
- **Zero-`[weakdeps]` core**: Every core solver must run without optional weak dependencies (`NonlinearSolve`, `JuMP`/`Ipopt`/`PATHSolver`, `XLSX`, `ZipFile`) installed
- **Verb-first API grammar**: Use `estimate_*`, `identify_*`, `select_*`, `test_*`, `filter_*`, `dgp_*`, and `io_*`, and pure generic verbs (`irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`, `report`, `plot_result`) for post-estimation dispatch
- **Qualified optimization imports**: `Optim`, `NLopt`, and `ForwardDiff` are `import`ed; always qualify calls (`Optim.optimize`, `Optim.LBFGS()`, `NLopt.Opt`, `ForwardDiff.gradient`)
- **Numerical safety**: Use `robust_inv(A)` instead of `inv(A)`, `safe_cholesky(A)` instead of `cholesky(A)`
- **Internal helpers**: Prefix with `_` (e.g., `_unpack_arma_params`, `_numerical_hessian`) and never place helpers between a public docstring and its target definition
- **Type parameters**: Use `T<:AbstractFloat` throughout; accept `AbstractMatrix`/`AbstractVector` in public APIs
- **Variable naming**: Never use `eps` (shadows `Base.eps`) — use `resid` instead

### Branch Workflow

- Development happens on the `dev` branch
- Pull requests target `main`
- Always run the relevant test tier and lint gates before submitting a PR
- The CI pipeline runs on Ubuntu, macOS, and Windows with **Julia 1.13+**

### Running Documentation Locally

```bash
# Mechanical docrule + AST docstring lint (zero package load, < 2 s)
julia --project=docs docs/lint_docs.jl --strict
julia --project=docs docs/test/test_docrule_suite.jl

# Fast draft build checking @ref, @cite, and checkdocs=:exports (~35 s)
DOCS_DRAFT=true julia -O0 --project=docs docs/make.jl

# Full cached build (content-addressed build_cache.jl; < 90 s cold, < 20 s incremental)
julia -O0 --project=docs docs/make.jl
```

> **Note (Julia 1.13)**: If you run `Pkg.develop(path=".")` inside `docs/`, Julia 1.13 writes a machine-local `[sources]` section into `docs/Project.toml`. Revert it with `git checkout -- docs/Project.toml` before committing.

## Code of Conduct

Be respectful and constructive. We are all here to build good econometric tools.

## License

By contributing, you agree that your contributions will be licensed under the [GNU General Public License v3.0](LICENSE).
In short, when you submit a contribution, you agree to grant the project a non-exclusive, worldwide, royalty-free license to use, reproduce, modify, and distribute your contribution under the terms of the GNU General Public License v3.0 (`GPL-3.0-only`). You retain copyright ownership of your original contributions.
