# [Numerical Kernels API](@id api_math)

Pure-Julia Kalman filter and RTS smoother kernels, Powell Dogleg trust-region root-finder, unified optimization facade, Gauss–Hermite and Gauss–Legendre quadrature, long-run variance and HAC covariance estimators, and rational-inattention linear algebra. See [Linear Algebra Kernels](@ref linear_kalman_kernels), [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature), and [Unobserved Components Models](@ref unobserved_components) for theory and examples.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/math/includes.jl",
    "src/math/kalman.jl",
    "src/math/kalman_kernel.jl",
    "src/math/nonlinear_solve.jl",
    "src/math/optimize.jl",
    "src/math/quadrature.jl",
    "src/math/ri_utils.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```

## Module-Public API

All public bindings in `src/math/` are exported into `MacroEconometricModels` and documented under **Exported Public API** above.
