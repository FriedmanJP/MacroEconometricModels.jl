# [Runtime Method Citations](@id runtime_citations)

Every fitted model, test result, data container, and econometric method symbol in **MacroEconometricModels.jl** carries programmatic academic citations accessible at runtime through `refs` [sims1980](@cite), [johansen1991](@cite). This page documents instance and symbol dispatch for `refs`, variant-aware citation resolution across estimation options, and the four canonical output formats (`:text`, `:latex`, `:bibtex`, and `:html`).

```@setup inf_refs
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202615)

# Empirical Danish money-demand dataset for VAR + Johansen cointegration citations
den = load_example(:denmark)
joh = test_johansen(den[:, ["LRM", "LRY", "IBO", "IDE"]], 2)

# Stationary US monetary panel for VAR(2) instance citations
mp = dropna(load_example(:mp_shocks)[:, ["ygap", "infl", "ffr"]])
var_m = estimate_var(mp, 2)

# Grunfeld panel for method-sensitive panel regression citations (FE vs RE)
grun = load_example(:grunfeld)
fe_m = estimate_panel_reg(grun, :invest, [:value, :capital]; model=:fe)
re_m = estimate_panel_reg(grun, :invest, [:value, :capital]; model=:re)
```

## Syntax

```julia
# Instance dispatch on any fitted model, test, filter, IO result, or dataset
refs(x; format=get_display_backend())
refs(io::IO, x; format=get_display_backend())

# Symbol dispatch on method keys (e.g., :johansen, :fastica, :newey_west, :minnesota)
refs(method::Symbol; format=get_display_backend())
refs(io::IO, method::Symbol; format=get_display_backend())

# Vector of raw bibliography keys
refs(io::IO, keys::Vector{Symbol}; format=get_display_backend())
```

## Quick Start

Emit AEA-formatted plain-text references directly from a fitted `VARModel`:

```@example inf_refs
refs(var_m; format=:text)
```

Print BibTeX entries for the Johansen cointegration test result ready to paste into a `.bib` file:

```@example inf_refs
refs(joh; format=:bibtex)
```

Look up method references directly by symbol without instantiating a model:

```@example inf_refs
refs(:newey_west; format=:text)
```

## Model Specification

Runtime citation resolution maps each model type ``\tau``, active algorithmic variant ``\nu(\theta)``, or method symbol ``s`` to an ordered list of canonical keys ``K(\tau, \nu) \subset \mathcal{B}`` stored in the bundled TOML bibliography ``\mathcal{B}`` (`data/references.toml`) and renders every entry through a deterministic format map [lutkepohl2005](@cite), [wooldridge2010](@cite):

```math
\mathcal{R}(x, f) = \bigoplus_{k \in K(\operatorname{type}(x),\, \nu(x))} \Phi_f\bigl(\mathcal{B}[k]\bigr), \qquad f \in \{\text{:text},\; \text{:latex},\; \text{:bibtex},\; \text{:html}\}
```

where:
- ``K(\operatorname{type}(x), \nu(x))`` combines base references for the result type with variant-specific citations reflecting estimation choices (such as `:re`/`:cre` Mundlak terms in `PanelRegModel`, ICA algorithms in `ICASVARResult`, error distributions in `NonGaussianMLResult`, or specific residual tests in `RegDiagnosticResult`),
- ``\mathcal{B}[k]`` is the immutable bibliographic record parsed lazily once per Julia process via `Base.OncePerProcess`,
- ``\Phi_f`` formats authors in American Economic Association (AEA) style (inverting only the first author, normal order for coauthors with an Oxford comma before `"and"`), followed by unparenthesized year, quoted article title, italicized container, and DOI or ISBN link.

## Empirical Usage

### Variant-Sensitive Citation Dispatch

Model instances inspect their own fitted configuration before resolving references. Comparing `refs(fe_m)` against `refs(re_m)` on the Grunfeld investment panel shows that random-effects estimation automatically appends the correlated random-effects literature alongside the baseline panel references:

```@example inf_refs
refs(re_m; format=:text)
```

Similarly, `RegModel` distinguishes OLS from IV and LIML/Fuller k-class estimators, `PenalizedRegModel` distinguishes Ridge, LASSO, Elastic Net, Adaptive LASSO, and Post-LASSO, `ICASVARResult` appends the exact ICA algorithm citation (`:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`, `:cvm`), and `RegDiagnosticResult` resolves the exact diagnostic test executed (`White`, `Breusch-Pagan`, `Glejser`, `Harvey`, `Breusch-Godfrey`, `Ramsey`, or `Chow`).

### Multi-Format Bibliography Export

The two-argument `refs(io, x; format=...)` overload writes to any `IO` stream (such as `IOBuffer` via `sprint` or an open file handle) across all four formats:

```@example inf_refs
refs(var_m; format=:latex)
```

```@example inf_refs
txt_out = sprint(io -> refs(io, var_m; format=:text))
tex_out = sprint(io -> refs(io, var_m; format=:latex))
bib_out = sprint(io -> refs(io, var_m; format=:bibtex))
htm_out = sprint(io -> refs(io, var_m; format=:html))
DataFrame(Format = [":text", ":latex", ":bibtex", ":html"],
          Marker_Found = [occursin("DOI:", txt_out),
                          occursin("\\bibitem{", tex_out),
                          occursin("@article{", bib_out) || occursin("@book{", bib_out),
                          occursin("<em>", htm_out)],
          Bytes = [ncodeunits(txt_out), ncodeunits(tex_out),
                   ncodeunits(bib_out), ncodeunits(htm_out)])
```

### Dataset Source Citations

Data containers loaded via `load_example` carry `source_refs` metadata, allowing `refs(dataset)` to cite the original empirical source paper directly:

```@example inf_refs
refs(grun; format=:text)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `format` | `Symbol` | `get_display_backend()` | Output bibliography format: `:text` (AEA plain text), `:latex` (`\bibitem`), `:bibtex` (`@article`/`@book`), or `:html` (HTML with clickable DOI links). |

## Stored Results

| Call Pattern | Return Value | Behavior |
|---|---|---|
| `refs(x; format=...)` | `Nothing` | Prints formatted citations directly to `stdout` (matches `report(x)` ergonomics in REPL and notebooks) |
| `refs(io::IO, x; format=...)` | `Nothing` | Writes formatted citations to `io` for programmatic capture via `sprint` or file export |

## Methodology

### Lazy Process-Wide Caching and Format Synchronization

Parsing the full TOML bibliography happens lazily on first call to `refs` inside a `Base.OncePerProcess` cache (`_REFS_TOML_CACHE`), keeping package load time unaffected and guaranteeing thread-safe read access across concurrent tasks. Because `format` defaults to `get_display_backend()`, wrapping both `report(m)` and `refs(m)` inside `with_display_backend(:latex)` emits matching LaTeX tables and `\bibitem` bibliography entries in a single pass.

### Error Diagnostics

- Passing an unsupported `format` outside `(:text, :latex, :html, :bibtex)` throws `ArgumentError` listing the four valid tokens.
- Passing an unknown reference key or unmapped method `Symbol` throws `ArgumentError`.
- Calling `refs` on a custom `AbstractMacroData` container constructed without `source_refs` throws `ArgumentError` instructing the caller to supply `source_refs` or use `load_example`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Formatted Estimation Tables](@ref estimation_reporting), [Result Table Extraction](@ref tidy_result_tables), [How to Cite](@ref citation), [Bibliography](@ref bibliography), [Publication Reporting API](@ref api_reporting).
