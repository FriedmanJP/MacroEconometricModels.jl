# [Bibliography](@id bibliography)

The complete, canonical bibliography for **MacroEconometricModels.jl**, rendered in American Economic Association (AEA) author-date style from `data/references.toml` via `DocumenterCitations.jl`. Every in-text `[key](@cite)` or `[key](@citet)` citation and every per-page `## References` entry across the manual resolves to its canonical entry below, preserving DOI links and citation backlinks.

For model- or estimator-specific AEA references at runtime, call `refs(model)` or `refs(io, :method)` in `:text`, `:latex`, `:bibtex`, or `:html` format (see [Runtime Method Citations](@ref runtime_citations) and [How to Cite](@ref citation)).

```@bibliography
Canonical = true
```
