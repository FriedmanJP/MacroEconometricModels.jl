# [Structural & Statistical Identification API](@id api_structural)

Six restriction-based identification schemes (Cholesky, sign, long-run, narrative, Arias, Uhlig), AB-model ML, proxy / external-instrument identification, max-share / news-shock identification, structural VECM (KPSW), Giacomini–Kitagawa robust Bayes, and 15 statistical identification methods that exploit non-Gaussianity or heteroskedasticity instead of restrictions. See [Structural Identification](@ref structural_identification_page), [AB-Model SVAR](@ref id_ab_page), [Proxy SVAR](@ref id_proxy_page), [Max-Share Identification](@ref id_maxshare_page), [Vector Error Correction Models](@ref vecm_page), and [Statistical Identification](@ref nongaussian_page) for theory and examples. The `method=` keyword of `irf` / `fevd` / `historical_decomposition` accepts twenty-five symbols.

In applied use these are reached through `irf(model, H; method=...)` rather than called directly; the entries below document the identification routines themselves.

## Exported Public API

```@autodocs
Modules = [MacroEconometricModels]
Pages   = [
    "src/multivariate/nongaussian/gmm.jl",
    "src/multivariate/nongaussian/heteroskedastic.jl",
    "src/multivariate/nongaussian/hypothesis.jl",
    "src/multivariate/nongaussian/ica.jl",
    "src/multivariate/nongaussian/lanne_luoto_gmm.jl",
    "src/multivariate/nongaussian/lanne_luoto_moments.jl",
    "src/multivariate/nongaussian/lewis_tvv.jl",
    "src/multivariate/nongaussian/lms.jl",
    "src/multivariate/nongaussian/ml.jl",
    "src/multivariate/nongaussian/shared.jl",
    "src/multivariate/nongaussian/sv_svar.jl",
    "src/multivariate/nongaussian/tests.jl",
    "src/multivariate/nongaussian/tvv_common.jl",
    "src/multivariate/svar/ab.jl",
    "src/multivariate/svar/arias.jl",
    "src/multivariate/svar/identification.jl",
    "src/multivariate/svar/maxshare.jl",
    "src/multivariate/svar/robust_bayes.jl",
    "src/multivariate/svar/uhlig.jl",
]
Order   = [:module, :constant, :type, :function, :macro]
Private = false
```
