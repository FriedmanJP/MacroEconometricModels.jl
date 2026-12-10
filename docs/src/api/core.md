# [Core Infrastructure API](@id api_core)

Core abstract hierarchies, `MacroModelError` diagnostic exceptions, `ScopedValue` logging controls, `StatsAPI` conformance, JLD2 v2 serialization, `ReproManifest` v2 provenance, and `AbstractInformationStructure` primitives. See [Model Serialization](@ref model_serialization), [Reproducibility Provenance](@ref reproducibility_provenance), and [Error Taxonomy](@ref error_diagnostics) for guides and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/core/bootstrap_schemes.jl",
    "src/core/ci_defaults.jl",
    "src/core/ci_dispatch.jl",
    "src/core/covariance.jl",
    "src/core/exceptions.jl",
    "src/core/includes.jl",
    "src/core/includes_cov.jl",
    "src/core/includes_late.jl",
    "src/core/information.jl",
    "src/core/interface.jl",
    "src/core/logging.jl",
    "src/core/lrvar.jl",
    "src/core/repro.jl",
    "src/core/repro_methods.jl",
    "src/core/serial.jl",
    "src/core/serial/api.jl",
    "src/core/serial/bundles.jl",
    "src/core/serial/codecs.jl",
    "src/core/serial/reconstruct.jl",
    "src/core/serial/registry.jl",
    "src/core/statsapi.jl",
    "src/core/tolerances.jl",
    "src/core/types.jl",
    "src/core/utils.jl",
    "src/license_notices.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

Non-exported `public` bindings declared in `MacroEconometricModels` for the `core` pillar (accessible via qualified `MacroEconometricModels.<name>`):

```@docs
MacroEconometricModels.serial_fields
MacroEconometricModels.serial_construct
```
