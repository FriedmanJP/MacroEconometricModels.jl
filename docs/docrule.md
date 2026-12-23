# MacroEconometricModels.jl v2.0.0 Documentation Constitution (`docrule.md`)

This constitution establishes the reference anatomy, docstring standards, and mechanical verification gates for `MacroEconometricModels.jl` `v2.0.0`. It sits alongside `docs/apirule.md` (API grammar and canonical keywords), `docs/plotrule.md` (pure-Julia `PX` graphics), `docs/diagnosticrule.md` (`MacroModelError` taxonomy and logging), and `docs/testrule.md` (test suite hygiene), and is enforced automatically by `docs/lint_docs.jl` and `docs/test/test_docrule_suite.jl`.

---

## 1. Pillar Hierarchy and Single-Theme Taxonomy (`R1`–`R5`)

### R1 — Five Page Classifications and Pillar Subchapters

Every page under `docs/src/` belongs to one classification and lives inside a three-level navigation hierarchy (`Chapter (Pillar) => Subchapter => Single-Theme Page`) in `docs/make.jl`:

| Class | Scope | Skeleton and Content Budget |
|---|---|---|
| **Landing** | Site front page (`index.md`): 11-pillar overview table plus `@contents` tree | Bespoke; `<= 450` prose lines, `<= 600` total lines |
| **Guide** | Single-theme onboarding, routing, migration, extensibility, or front-matter page (`installation.md`, `first_workflow.md`, `choosing_a_model.md`, `migration_v2.md`, `dsge_migration_v2.md`, `extending_blocks.md`, `notation.md`, `bibliography.md`, `changelog.md`, `citation.md`) | Focused prose/tables; `<= 450` prose lines, `<= 2,800` total lines (exempt: `bibliography.md`, `changelog.md`) |
| **Method** | Dedicated page for **one** econometric estimator, filter, test, solver, input-output model, or runtime subsystem grouped under a cohesive pillar subchapter (`docs/src/<pillar>/<topic>.md`) | 8-section Method skeleton (`R6`); `<= 450` prose lines, `<= 2,400` total lines |
| **Grammar** | Dedicated DSL or model-specification language reference (`docs/src/structural/dsl_overview.md`) | 6-section Grammar skeleton (`R7`); `<= 450` prose lines, `<= 2,800` total lines |
| **Reference** | `api.md` overview plus 11 single-pillar pages `docs/src/api/<pillar>.md` | `@autodocs` / `@docs` only (`R15`) |

### R2 — Single-Theme Decomposition (Zero Ampersand Bundling)

- **Zero `&` or multi-theme bundling**: Never use `&` (or multi-topic lists such as `"A, B & C"` or `"A and B"` joining distinct methods) in `docs/make.jl` sidebar labels, `.md` page H1 titles (`#`), section headings (`##`), or subsection headings (`###`).
- **Decompose and deepen**: Never combine two or more distinct themes, estimators, filters, tests, or solvers into a single `.md` file, `##` section, or `###` subsection. Split each theme into its own dedicated unit and provide a deeper, self-contained treatment (full mathematical specification, dedicated `report(...)` workflow, complete keyword/result tables, and substantive interpretation).
- **Subchapter grouping for decomposed `.md` files**: Whenever a multi-theme `.md` file is decomposed into single-theme `.md` files, group those files under a natural, single-concept **Subchapter** beneath the parent **Chapter (Pillar)** in `docs/make.jl` (e.g., `"IV. Multivariate Time Series" => ["Vector Autoregressions" => ["Reduced-Form VAR" => "multivariate/var.md", "Bayesian VAR" => "multivariate/bvar.md", ...]]`).

### R3 — Heading Hierarchy, Anchors, and Prose-First Content Budgets

- Exactly one H1 per page carrying an explicit anchor: `# Page Title (@id slug)`.
- Use single-theme H2 (`##`) headings for canonical sections and single-theme H3 (`###`) headings for sub-workflows or derivations; **zero `H4+` (`####`) headings** on narrative pages.
- Separate narrative prose from declarative code, equations, and reference tables (`bibliography.md` and `changelog.md` exempt):
  - **Narrative prose budget (`[PROSE_BUDGET]`)**: At most **450 non-fenced, non-table prose lines** per page, keeping explanations crisp without penalizing readable multi-line `@model`/`@block`/`@agent` DSL declarations, KaTeX blocks, or complete `Options` and `Stored Results` tables.
  - **Class-tiered total-file ceiling (`[LINE_CAP]`)**: `<= 600` total lines for `Landing`, `<= 2,400` for `Method`, and `<= 2,800` for `Grammar` and `Guide` — accommodating visible first-block preparation and readable `@example <grp>` workflows (`R8`) while keeping pages focused via single-theme subchapter decomposition (`R2`).
  - **Readable executable chunks (`[EXAMPLE_BLOCK_CAP]`)**: Each individual `@example` block MUST stay at or below **220 code lines**, splitting distinct stages into focused `###` subsections rather than one monolithic script.

### R4 — Terminal Section Discipline

Every `Method` and `Grammar` page ends with `## References` (containing `[key](@cite)` citations and a **See also** `@ref` list). Nothing may be bolted after `## References`.

### R5 — Timeless, Trademark-Clean Prose

- **Zero version archaeology**: Never write `"Added in v0.x"`, `"New in v1.x"`, or `"Since v0.x"` outside `changelog.md` and dedicated `*migration_v2.md` guides.
- **Zero internal ticket leaks**: Never mention issue numbers, audit IDs, or tracking tags (`EV-12`, `T123`, `(#508)`, `audit F-03`) in narrative pages or docstrings.
- **Zero third-party software trademarks**: Never name proprietary econometric or external software products in identifiers, prose, or non-bibliographic docstrings. Peer-reviewed academic journal and book titles in `## References` / `# References` / `references.bib` are preserved verbatim.
- **Zero hardcoded dynamic counts**: Never hardcode volatile dispatch or result-type counts in prose; generate them inside `@eval` or omit the numeral.

---

## 2. Narrative Reference Skeletons (`R6`–`R7`)

### R6 — Method Entry Skeleton (Eight Single-Theme Sections)

Every `Method` page documents **one** cohesive method family and follows this exact top-level H2 order (zero `&` headings):

1. `# Title (@id slug)` — single-theme title and 1–2 sentence scope statement.
2. `## Syntax` — canonical Julia call signature(s) matching `docs/apirule.md`.
3. `## Quick Start` — opening `@example <grp>` block visibly imports `MacroEconometricModels` (plus page stdlibs), loads/prepares the page's dataset or baseline structural specification, and runs the canonical baseline workflow ending with `report(...)`.
4. `## Model Specification` — mathematical model (```` ```math ```` followed immediately by a `where:` symbol list) and identifying assumptions.
5. `## Empirical Usage` — detailed runnable `@example <grp>` workflow(s) reusing the shared page sandbox and displaying visible `report(...)` output (decomposed into single-theme `###` subsections per stage; never ad-hoc `NamedTuple`/tuple field dumps) and substantive interpretation.
6. `## Options` — AST-verified markdown table (`| Keyword | Type | Default | Description |`) using canonical `docs/apirule.md` keywords and exact live defaults.
7. `## Stored Results` — markdown table of returned struct type(s), field names, element types, and `StatsAPI` / `Tables.jl` accessors.
8. `## Methodology` — estimator/solver algorithm, asymptotic or convergence properties, and typed `MacroModelError` diagnostics (`docs/diagnosticrule.md`), organized into single-theme `###` subsections when multiple derivations apply.
9. `## References` — AEA `[key](@cite)` bibliographic entries (`R11`) and **See also** `@ref` links to sibling subchapter pages and `docs/src/api/<pillar>.md`.

### R7 — Grammar Entry Skeleton (Six Single-Theme Sections)

Every `Grammar` page follows this exact top-level H2 order (zero `&` headings):

1. `# Title (@id slug)` — single-theme title and 1–2 sentence scope statement.
2. `## Syntax` — formal EBNF grammar block.
3. `## Declarations` — semantics of `@block`, `@model`, `@agent`, `@information`, `Economy`, `@optimize`, `@calibrate`, `@constraints`, `@observe`, and `@priors` (decomposed into single-theme `###` subsections).
4. `## Compilation Pipeline` — IR stages (`EconomyIR`, internal compiler passes, bytecode kernel lowering), perturbation/global/SSJ lowering, and open capability traits.
5. `## Diagnostics` — compile-time and solve-time `MacroModelError` checks (`SpecificationError`, `DSGESolveError`, determinacy).
6. `## Worked Example` — complete runnable `@example <grp>` workflow rendering visible `report(...)` output.
7. `## References` — AEA `[key](@cite)` entries (`R11`) and **See also** `@ref` links.

---

## 3. Executable Blocks, Mathematics, Figures, and Citations (`R8`–`R11`)

### R8 — Fast Deterministic `@example` Sandboxes

- **Visible first-block preparation and single named `@example <grp>` sandbox (`[NO_SETUP_BLOCK]`, `[GROUP]`, `[FIRST_BLOCK_PREP]`)**: Never use hidden `@setup` blocks or unnamed ```` ```@example ```` fences on narrative pages, and never put `# hide` on non-comment code lines (unnamed fences spawn separate `Module`s per block, multiplying closure/`@model`/`ForwardDiff` JIT compilation and duplicating expensive baseline estimations). Share **one** named `@example <grp>` group per page (`1` sandbox `Module` per page):
  - **Opening preparation block (`Block 1`)**: The first `@example <grp>` block on the page (`## Quick Start` on `Method` pages, `## Worked Example` on `Grammar` pages, or the opening runnable section on `Guide` pages) visibly imports `MacroEconometricModels` (plus all stdlibs used anywhere on that page), visibly loads/prepares the primary dataset or baseline `@model`/`@agent`/`Economy`, runs the canonical baseline fit/solve once, and ends with `report(...)`.
  - **Downstream subsection blocks (`Blocks 2..K`)**: Subsequent `@example <grp>` blocks reuse `<grp>` directly without repeating `using MacroEconometricModels` (`import MacroEconometricModels: foo` method extensions are allowed), re-loading baseline datasets, redefining identical `@model`/`@agent`/`struct` types in the same `Module`, or re-estimating baseline fits — defining only subsection-specific variants or second datasets visibly.
- Seed all random generation explicitly with `rng = Xoshiro(seed)` inside the opening `@example <grp>` block (or the first block using randomness).
- **Ergonomic user-facing syntax (`[VERBOSE_PAIR]`)**: Never write verbose `Pair{...}[...]` or `Pair[...]` boilerplate in narrative `@example` or `julia` blocks; use first-class keyword arguments (e.g., `Economy(...; unknowns=..., targets=..., ge_shocks=..., exogenous=..., bounds=..., initial_guess=..., shock_rho=..., shock_sigma=...)`), `NamedTuple`s, `Dict`s, or plain `[:k => v]` literals.
- **Realistic empirical datasets and calibrated structural models**: Every `@example` block MUST showcase a realistic empirical dataset (`load_example`) or an economically calibrated structural model tailored to that estimator, test, or solver that genuinely works, identifies the target parameters, and converges cleanly for that case (never degenerate, trivial, or unconverged toy inputs).
- Every `@example` block MUST execute in **`<= 3.0` seconds** while sizing synthetic samples and solver budgets so every showcased estimator converges cleanly (e.g., well-conditioned DGPs with `T = 150–250`, unchoked `max_iter`, sufficient MCMC `n_draws`/`burnin`, or explicit `n_boot` on small-sample tests).
- **Mandatory visible `report(...)` output in every `@example <grp>` block — zero silent blocks or ad-hoc `NamedTuple` dumps**: Every `@example <grp>` block MUST produce visible output by calling `report(result)` (or multi-model `report(m1, m2, ...)`; return results out of `mktempdir() do ... end` before calling `report(...)`), and `docs/build_cache.jl` MUST preserve captured `stdout` alongside any non-`nothing` return value so `report(...)` tables are never dropped. Never place `report(...)` or dangling un-runnable `plot_result(...)` stubs inside static ```` ```julia ```` fences outside `## Syntax`, **never** return ad-hoc `NamedTuple`, `Tuple`, `Dict`, or array dumps of manually extracted/rounded fields in place of `report(...)`, and never use `println(...)` or `@printf` inside `@example`. If a public result or diagnostic type lacks a `report(...)` dispatch, implement `report` in `src/reporting/` rather than working around it in `docs/src/`.
- **Zero warnings and mandatory convergence in rendered outputs (`[EXAMPLE_WARN]`)**: Captured `@example` outputs MUST contain **zero** `@warn` / `Warning:` log lines (no `"Matrix singular"`, `"Matrix near-singular"`, `"did not converge"`, MCMC poor-mixing, or small-sample asymptotic warnings) and zero unconverged (`Converged: No`) estimation tables, unless a dedicated `## Diagnostics` block carries an explicit `# lint: allow-warn` annotation. Never choke `max_iter`, `n_draws`, or `T` below convergence, and **never** wrap narrative `@example` code in `with_log_level(:error)` / `set_log_level(:error)` to mask warnings.
- **Analytical boundary and loop singularity hygiene in `src/`**: Handle deterministic structural identities (e.g., unit-normalized `h = 0` own-shock responses) and active inequality boundaries (e.g., inactive floor parameters with zero Jacobian columns) analytically in `src/` rather than falling into internal `MacroEconometricModels.robust_inv` warning fallbacks; internal grid-search and bootstrap loops must never emit `O(N)` per-iteration `@warn` lines (handle rank deficiency silently per draw and emit at most one post-loop summary `@warn` when degradation is genuine).
- Zero `TODO`, `FIXME`, `XXX`, or bare `...` placeholders inside code or math fences.
- `.documenter-example-output` MUST remain visible in site CSS (`display != none`, `0` `!important` rules, WCAG 2.1 AA contrast `>= 4.5:1`).

### R9 — KaTeX Math Rendering

- Configure Documenter with `Documenter.KaTeX()`.
- Use ```` ```math ```` for display equations and double-backtick `` ``...`` `` for inline math. Bare `$...$` math syntax is **forbidden** in both markdown pages and `src/` docstrings.
- Every non-chained ```` ```math ```` block on `Method` and `Grammar` pages is followed immediately by a `where:` symbol definition list.

### R10 — Pure-Julia `PX` Light/Dark SVG Figures

- Embed narrative plots via `.plot-frame` or paired Markdown images referencing native pure-Julia `PX` SVG light/dark pairs (`assets/plots/<name>.svg` and `<name>_dark.svg`) generated by `docs/generate_plots.jl`.
- **Runnable `plot_result(...)` code before every embedded figure (`[PLOT_CALL]`)**: Never paste an embedded `assets/plots/<name>.svg` figure without showing how to generate it in a preceding runnable `@example <grp>` block (`fig = plot_result(obj; ...)` matching `docs/generate_plots.jl`). Place `fig = plot_result(...)` **before** the block's trailing `report(...)` call so `docs/build_cache.jl` verifies the live `plot_result` dispatch at build time without emitting a duplicate light-only inline `PlotOutput` SVG above the responsive light/dark PX SVG pair.
- Never embed duplicated inline-D3 `<iframe>` files on rewritten narrative pages, never embed the same figure twice on one page, and verify every referenced asset exists on disk under both `prettyurls=true` and `prettyurls=false`.

### R11 — AEA Bibliographic Citations with Hyperlink Preservation (`DocumenterCitations.jl`)

All citations and reference lists follow the **American Economic Association (AEA)** author–date style backed by `docs/src/references.bib` (generated programmatically from `data/references.toml`) while preserving full `DocumenterCitations.jl` hyperlink navigation:

- **In-text citations (AEA author–date)**: Use `[key](@cite)` for parenthetical citations — `(Sims 1980)`, `(Blanchard and Quah 1989)`, `(Sims 1980; Litterman 1986)` — with **no comma** before the year and `"and"` (never `"&"`), and `[key](@citet)` for narrative citations — `Sims (1980)`. List all surnames for 1–3 authors (with an Oxford comma before `"and"` for 3 authors, e.g., `Arias, Rubio-Ramírez, and Waggoner (2018)`); for 4+ authors, use the first surname followed by plain (non-italicized) `et al.` (`Acemoglu et al. (2019)`).
- **Bibliography & reference entries (AEA format)**: Invert only the first author (`Last, First M.`) and write subsequent coauthors in normal order (`First M. Last`) with an Oxford comma before `"and"` (list all authors up to 10; for 11+, list the first 7 followed by `, et al.`). Follow with the unparenthesized year (`YYYY.`), quoted article/chapter/working-paper title (`"Title."`), and italicized container:
  - *Article*: `Last, First M., and First M. Last. YYYY. "Article Title." *Journal Title* Volume (Issue): Start–End.`
  - *Book*: `Last, First M. YYYY. *Book Title*. Publisher.`
  - *Chapter*: `Last, First M. YYYY. "Chapter Title." In *Book Title*, Start–End. Publisher.`
  - *Working paper*: `Last, First M. YYYY. "Paper Title." Institution Working Paper Number.`
- **Hyperlink preservation**: Every in-text `[key](@cite)` / `[key](@citet)` reference and per-page `## References` entry MUST remain a live link resolving to its canonical `#key` anchor on `docs/src/bibliography.md` (rendered via `@bibliography`), retaining DOI/URL links and citation backlinks (`↩`) to citing sections. Never replace `@cite` / `@bibliography` links with unlinked plain text.

---

## 4. Canonical Docstring Constitution and Eleven-Pillar API Reference (`R12`–`R16`)

### R12 — Complete Public Coverage and Adjacent Placement

Every `export` and Julia 1.11+ `public` binding in `MacroEconometricModels` (including `Presets` exports) MUST carry a substantive docstring (`>= 4` lines) placed **immediately above** its definition. Never insert a helper function between a docstring and the public symbol it documents.

### R13 — Function and Macro Docstring Constitution

All `export` and `public` functions and macros follow one canonical section order and exact heading spellings:

```markdown
    verb_name(arg1, arg2; kw1=default1, ...) -> ReturnType

One-sentence econometric or computational specification.

# Arguments
- `arg1::Type`: description, dimensions, and domain constraints.

# Keyword Arguments
- `kw1::Type=default1`: description and valid lowercase `Symbol` tokens (`apirule.md`).

# Returns
- `ReturnType{T}`: concise summary of returned value or struct.

# Throws
- `ArgumentError` / `<SubType <: MacroModelError>`: failure condition (`diagnosticrule.md`).

# References
- Last, First M., and First M. Last. YYYY. "Article Title." *Journal Title* Volume (Issue): Start–End.

# See Also
[`related_fn`](@ref), [`RelatedType`](@ref)
```

Omit `# Arguments`, `# Keyword Arguments`, `# Throws`, or `# References` only when empty. Format every entry under `# References` in AEA style matching `R11` (first author `Last, First M.`, coauthors `First M. Last` with Oxford comma before `"and"`, unparenthesized `YYYY.`, quoted article/chapter/working-paper title, and italicized `*Journal Title* Volume (Issue): Start–End.` or `*Book Title*. Publisher.`). Every keyword declared in any public method signature MUST appear in `# Keyword Arguments` with its exact default. Never use non-canonical headings (`# Keywords`, `# Keyword arguments`, `# Example`, `# Reference`, `**Reference**`).

### R14 — Struct and Abstract Type Docstring Constitution

All `export` and `public` types follow:

```markdown
    StructName{T<:AbstractFloat} <: AbstractSupertype{T}

One-sentence role in the model or result hierarchy.

# Fields
- `field1::Type1`: description and dimensions.

# Accessors
- Primary constructors or `StatsAPI` / `Tables.jl` accessors (when applicable).

# See Also
[`estimate_fn`](@ref)
```

`# Fields` is **mandatory** for every non-empty concrete struct and MUST document every struct field.

### R15 — Zero-Leak `@autodocs` Eleven-Pillar Partition

- **100% of `@autodocs` blocks MUST specify `Private = false`.**
- Narrative pages MUST NOT contain `@docs` blocks; every exported and `public` symbol renders on exactly one of the 11 pillar API pages (`docs/src/api/{core,math,data,timeseries,multivariate,regression,teststat,structural,io,reporting,plotting}.md`), cleanly partitioned into **Exported Public API** and **Module-Public (`public`) API** with zero `_`-prefixed internal leaks and zero duplicate docstring renders.

### R16 — Automated Mechanical Enforcement

| Rule(s) | Linter Rule ID(s) (`docs/lint_docs.jl`, `docs/build_cache.jl`) | Gate Scope |
|---|---|---|
| `R1`–`R4`, `R6`–`R7` | `[DOCRULE]`, `[AMPERSAND_BAN]`, `[H1_ANCHOR]`, `[H4_BAN]`, `[LINE_CAP]`, `[PROSE_BUDGET]`, `[EXAMPLE_BLOCK_CAP]`, `[SKELETON_V2]` | `docs/docrule.md`, `docs/make.jl`, `docs/src/**/*.md` |
| `R5` | `[COUNT]`, `[PAGE_TRADEMARK]`, `[PAGE_TICKET]`, `[VERSION_NOTE]`, `[DOC_TRADEMARK]`, `[DOC_TICKET]` | `docs/src/**/*.md`, `src/**/*.jl` |
| `R8`–`R10` | `[GROUP]`, `[NO_SETUP_BLOCK]`, `[FIRST_BLOCK_PREP]`, `[VERBOSE_PAIR]`, `[EXAMPLE_WARN]`, `[NO_TUPLE_DUMP]`, `[PRINTLN]`, `[STATIC_REPORT]`, `[PLACEHOLDER]`, `[MATH_WHERE]`, `[PAGE_MATH]`, `[PLOT_ASSET]`, `[PLOT_CALL]`, `[DUP_FIGURE]`, `[NO_IFRAME]`, `[KWDEFAULT]` | `docs/src/**/*.md`, `docs/build/**/*.html`, `src/**/*.jl` |
| `R12`–`R15` | `[AUTODOCS_PRIVATE]`, `[NARRATIVE_DOCS]`, `[DOC_ATTACHED]`, `[DOC_DETACHED]`, `[DOC_MATH]`, `[DOC_STUB]`, `[DOC_HEADINGS]`, `[DOC_FIELDS]`, `[DOC_KWARGS]` | `docs/src/api/*.md`, `src/**/*.jl` |
