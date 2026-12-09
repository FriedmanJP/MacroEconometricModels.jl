# MacroEconometricModels.jl v2.0.0 Documentation Constitution (`docrule.md`)

This constitution establishes the reference anatomy, docstring standards, and mechanical verification gates for `MacroEconometricModels.jl` `v2.0.0`. It sits alongside `docs/apirule.md` (API grammar and canonical keywords), `docs/plotrule.md` (pure-Julia `PX` graphics), `docs/diagnosticrule.md` (`MacroModelError` taxonomy and logging), and `docs/testrule.md` (test suite hygiene), and is enforced automatically by `docs/lint_docs.jl` and `docs/test/test_docrule_suite.jl`.

---

## 1. Page Taxonomy & Anti-Bloat Discipline (`R1`–`R5`)

### R1 — Five Page Classifications

Every page under `docs/src/` belongs to exactly one classification:

| Class | Scope & Examples | Skeleton & Line Cap |
|---|---|---|
| **Landing** | Site front page (`index.md`): 11-pillar overview table + complete `@contents` tree | Bespoke; `<= 450` lines |
| **Guide** | Onboarding, routing, migration, extensibility, and front-matter (`getting_started.md`, `choosing_a_model.md`, `migration_v2.md`, `dsge_migration_v2.md`, `extending_blocks.md`, `notation.md`, `bibliography.md`, `changelog.md`, `citation.md`) | Focused prose/tables; `<= 450` lines (exempt: `bibliography.md`, `changelog.md`) |
| **Method** | Default for all econometric, structural solver, input-output, reporting, and plotting pages | 8-section Method skeleton (`R6`); `<= 450` lines |
| **Grammar** | DSL and model-specification language references (e.g., `dsl_overview.md`) | 6-section Grammar skeleton (`R7`); `<= 450` lines |
| **Reference** | `api.md` landing overview + 11 pillar pages `docs/src/api/<pillar>.md` | `@autodocs` / `@docs` only (`R15`) |

### R2 — Heading Hierarchy & Anchors

- Exactly one H1 per page carrying an explicit anchor: `# Page Title (@id slug)`.
- Use H2 (`##`) for major sections and H3 (`###`) for subsections.
- **Zero `H4+` (`####`) headings** on narrative pages; flatten deep structure with bold lead-ins or tables.

### R3 — Strict 450-Line Narrative Cap

Every narrative page (`Landing`, `Guide`, `Method`, `Grammar`, excluding `bibliography.md` and `changelog.md`) MUST stay at or below **450 lines**. Split distinct estimator or solver subfamilies into sibling pages rather than accumulating kitchen-sink chapters.

### R4 — Terminal Section Discipline

Every `Method` and `Grammar` page ends with `## References` (containing `[key](@cite)` citations and a **See also** `@ref` list). Nothing may be bolted after `## References`.

### R5 — Timeless, Trademark-Clean Prose

- **Zero version archaeology**: Never write `"Added in v0.x"`, `"New in v1.x"`, or `"Since v0.x"` outside `changelog.md` and dedicated `*migration_v2.md` guides.
- **Zero internal ticket leaks**: Never mention issue numbers, audit IDs, or tracking tags (`EV-12`, `T123`, `(#508)`, `audit F-03`) in narrative pages or docstrings.
- **Zero third-party software trademarks**: Never name proprietary econometric or external software products in identifiers, prose, or non-bibliographic docstrings. Peer-reviewed academic journal and book titles in `## References` / `# References` / `references.bib` are preserved verbatim.
- **Zero hardcoded dynamic counts**: Never hardcode volatile dispatch or result-type counts in prose; generate them inside `@eval` or omit the numeral.

---

## 2. Narrative Reference Skeletons (`R6`–`R7`)

### R6 — Method Entry Skeleton (8 Compact Sections)

Every `Method` page follows this exact top-level H2 order:

1. `# Title (@id slug)` — 1–2 sentence scope statement naming the estimator, filter, test, or workflow.
2. `## Syntax` — canonical Julia call signature(s) or concise EBNF synopsis matching `docs/apirule.md`.
3. `## Quick Start` — 2–3 terse runnable calls (each 2–4 lines) covering standard usage.
4. `## Specification & Usage` — mathematical model (```` ```math ```` followed immediately by a `where:` symbol list), runnable `@example <grp>` block displaying visible `report()` or accessor output, and 2–3 sentences of substantive interpretation.
5. `## Options` — AST-verified markdown table (`| Keyword | Type | Default | Description |`) using canonical `docs/apirule.md` keywords and exact live defaults.
6. `## Stored Results` — markdown table of returned struct type(s), field names, element types, and `StatsAPI` / `Tables.jl` accessors.
7. `## Methods & Formulas` — concise estimator/solver algorithm notes, identification or convergence conditions, and typed `MacroModelError` diagnostics (`docs/diagnosticrule.md`).
8. `## References` — `[key](@cite)` bibliographic entries and **See also** `@ref` links to related pages and `docs/src/api/<pillar>.md`.

### R7 — Grammar Entry Skeleton (DSL & Model Specifications)

Every `Grammar` page follows this exact top-level H2 order:

1. `# Title (@id slug)` — 1–2 sentence scope statement.
2. `## Syntax` — formal EBNF grammar block.
3. `## Declarations` — semantics of `@block`, `@model`, `@agent`, `@information`, `Economy`, `@optimize`, `@calibrate`, `@constraints`, `@observe`, and `@priors`.
4. `## Pipeline & Lowering Contract` — IR compilation stages (`EconomyIR`, `ExpectationLiftPass`, `TapeKernel`), perturbation/global/SSJ lowering, and open capability traits.
5. `## Diagnostics & Example` — `SpecificationError`, `DSGESolveError`, and determinacy checks paired with a runnable `@example <grp>` workflow rendering visible output.
6. `## References` — `[key](@cite)` entries and **See also** `@ref` links.

---

## 3. Executable Blocks, Math, Figures & Styling (`R8`–`R11`)

### R8 — Fast Deterministic `@example` Sandboxes

- Use **one named sandbox group** (`@setup <grp>` / `@example <grp>`) per page.
- Seed all random generation explicitly with `rng = Xoshiro(seed)` inside `@setup`.
- Every `@example` block MUST execute in **`<= 3.0` seconds** (size synthetic samples and draw counts compactly in `@setup`, e.g., `T <= 200`, `n_draws <= 300`, `n_boot <= 100`).
- Always call `report(...)` inside runnable `@example` blocks (never static ```` ```julia ````); never use `println(...)` to print estimation tables inside `@example`.
- Zero `TODO`, `FIXME`, `XXX`, or bare `...` placeholders inside code or math fences.
- `.documenter-example-output` MUST remain visible in site CSS (`display != none`, `0` `!important` rules, WCAG 2.1 AA contrast `>= 4.5:1`).

### R9 — KaTeX Math Rendering

- Configure Documenter with `Documenter.KaTeX()`.
- Use ```` ```math ```` for display equations and double-backtick `` ``...`` `` for inline math. Bare `$...$` math syntax is **forbidden** in both markdown pages and `src/` docstrings.
- Every non-chained ```` ```math ```` block on `Method` and `Grammar` pages is followed immediately by a `where:` symbol definition list.

### R10 — Pure-Julia `PX` Light/Dark SVG Figures

- Embed narrative plots via `.plot-frame` referencing native pure-Julia `PX` SVG light/dark pairs (`assets/plots/<name>.svg` and `<name>_dark.svg`) generated by `docs/generate_plots.jl`.
- Never embed duplicated inline-D3 `<iframe>` files on rewritten narrative pages, never embed the same figure twice on one page, and verify every referenced asset exists on disk under both `prettyurls=true` and `prettyurls=false`.

### R11 — Bibliographic Citations (`DocumenterCitations.jl`)

Cite academic literature via `[key](@cite)` or `[key](@citet)` backed by `docs/src/references.bib` (generated programmatically from `data/references.toml`) and rendered on `docs/src/bibliography.md` via `@bibliography`.

---

## 4. Canonical Docstring Constitution & 11-Pillar API Reference (`R12`–`R16`)

### R12 — Complete Public Coverage & Adjacent Placement

Every `export` and Julia 1.11+ `public` binding in `MacroEconometricModels` (including `Presets` exports) MUST carry a substantive docstring (`>= 4` lines) placed **immediately above** its definition. Never insert a helper function between a docstring and the public symbol it documents.

### R13 — Function & Macro Docstring Constitution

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
- Author, A. (Year). Title. *Journal*, vol(issue), pages.

# See Also
[`related_fn`](@ref), [`RelatedType`](@ref)
```

Omit `# Arguments`, `# Keyword Arguments`, `# Throws`, or `# References` only when empty. Every keyword declared in any public method signature MUST appear in `# Keyword Arguments` with its exact default. Never use non-canonical headings (`# Keywords`, `# Keyword arguments`, `# Example`, `# Reference`, `**Reference**`).

### R14 — Type & Struct Docstring Constitution

All `export` and `public` types follow:

```markdown
    StructName{T<:AbstractFloat} <: AbstractSupertype{T}

One-sentence role in the model or result hierarchy.

# Fields
- `field1::Type1`: description and dimensions.

# Constructors / Accessors
- Primary constructors or `StatsAPI` / `Tables.jl` accessors (when applicable).

# See Also
[`estimate_fn`](@ref)
```

`# Fields` is **mandatory** for every non-empty concrete struct and MUST document every struct field.

### R15 — Zero-Leak `@autodocs` & 11-Pillar API Partition

- **100% of `@autodocs` blocks MUST specify `Private = false`.**
- Narrative pages MUST NOT contain `@docs` blocks; every exported and `public` symbol renders on exactly one of the 11 pillar API pages (`docs/src/api/{core,math,data,timeseries,multivariate,regression,teststat,structural,io,reporting,plotting}.md`), cleanly partitioned into **Exported Public API** and **Module-Public (`public`) API** with zero `_`-prefixed internal leaks and zero duplicate docstring renders.

### R16 — Automated Mechanical Enforcement

| Rule(s) | Linter Rule ID(s) (`docs/lint_docs.jl`) | Gate Scope |
|---|---|---|
| `R1`–`R4`, `R6`–`R7` | `[DOCRULE]`, `[H1_ANCHOR]`, `[H4_BAN]`, `[LINE_CAP]`, `[SKELETON_V2]` | `docs/docrule.md`, `docs/src/**/*.md` |
| `R5` | `[COUNT]`, `[PAGE_TRADEMARK]`, `[PAGE_TICKET]`, `[VERSION_NOTE]`, `[DOC_TRADEMARK]`, `[DOC_TICKET]` | `docs/src/**/*.md`, `src/**/*.jl` |
| `R8`–`R10` | `[GROUP]`, `[PRINTLN]`, `[STATIC_REPORT]`, `[PLACEHOLDER]`, `[MATH_WHERE]`, `[PAGE_MATH]`, `[PLOT_ASSET]`, `[DUP_FIGURE]`, `[NO_IFRAME]`, `[KWDEFAULT]` | `docs/src/**/*.md`, `src/**/*.jl` |
| `R12`–`R15` | `[AUTODOCS_PRIVATE]`, `[NARRATIVE_DOCS]`, `[DOC_ATTACHED]`, `[DOC_DETACHED]`, `[DOC_MATH]`, `[DOC_STUB]`, `[DOC_HEADINGS]`, `[DOC_FIELDS]`, `[DOC_KWARGS]` | `docs/src/api/*.md`, `src/**/*.jl` |
