# [Utilities & Display API](@id api_utilities)

HAC and robust covariance estimators, the long-run-variance toolkit, output and display infrastructure, bibliographic references, logging, reproducibility manifests, model serialization, and low-level numerical utilities.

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
    "src/math/includes.jl",
    "src/math/kalman.jl",
    "src/math/kalman_kernel.jl",
    "src/math/nonlinear_solve.jl",
    "src/math/optimize.jl",
    "src/math/quadrature.jl",
    "src/math/ri_utils.jl",
    "src/reporting/display.jl",
    "src/reporting/includes.jl",
    "src/reporting/summary.jl",
    "src/reporting/summary_display.jl",
    "src/reporting/summary_nowcast.jl",
    "src/reporting/summary_refs.jl",
    "src/reporting/tables_core.jl",
    "src/reporting/tables_reg.jl",
    "src/reporting/tables_ts.jl",
    "src/reporting/tables_v2.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
