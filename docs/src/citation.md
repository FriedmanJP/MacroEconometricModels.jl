# [How to Cite](@id citation)

If you use **MacroEconometricModels.jl** in published research, please cite the software. Citing the package supports continued development and lets readers reproduce your empirical and structural workflows against a specific release.

## Software Citation

Plain-text (AEA style):

> Chung, Wookyung. 2026. *MacroEconometricModels.jl*, version 2.0.1. Zenodo. [https://doi.org/10.5281/zenodo.18439170](https://doi.org/10.5281/zenodo.18439170).

BibTeX:

```bibtex
@misc{chung2026macroeconometricmodels,
  author    = {Chung, Wookyung},
  title     = {{MacroEconometricModels.jl}},
  year      = {2026},
  doi       = {10.5281/zenodo.18439170},
  url       = {https://doi.org/10.5281/zenodo.18439170},
  publisher = {Zenodo}
}
```

Citation metadata is kept at the repository root in both `CITATION.cff` (Citation File Format 1.2.0 for GitHub and Zenodo) and `CITATION.bib`. The DOI resolves to the Zenodo concept record for the software; cite the version-specific DOI listed there for the exact release you used (see [Changelog](@ref changelog) for the release history).

## Methodological Citations

Each estimator, filter, test, and structural solver implements one or more published econometric methods. Cite the original papers alongside the software. The [Bibliography](@ref bibliography) collects every work referenced in the documentation in AEA format, and every method page carries its own topic-scoped `## References` section.

At runtime, `refs(model)` emits AEA-formatted references for the specific methods a fitted model uses, and `refs(io, :method)` does the same for an Input-Output method. Both accept a `format` keyword returning `:text`, `:latex`, `:bibtex`, or `:html`:

```julia
refs(model)                    # AEA plain-text (default)
refs(model; format = :bibtex)  # BibTeX entries
refs(io, :multipliers; format = :latex)
```

See [Runtime Method Citations](@ref runtime_citations) and [Publication Reporting API](@ref api_reporting) for complete `refs` usage.

## Package Metadata

| Field | Value |
|---|---|
| Author | Wookyung Chung (`chung@friedman.jp`) |
| Version | 2.0.1 |
| Repository | [github.com/FriedmanJP/MacroEconometricModels.jl](https://github.com/FriedmanJP/MacroEconometricModels.jl) |
| License | GPL-3.0-only |
| Software DOI | [10.5281/zenodo.18439170](https://doi.org/10.5281/zenodo.18439170) |

The version above tracks `Project.toml` and is updated at each release; `pkgversion(MacroEconometricModels)` reports the installed version at runtime.
