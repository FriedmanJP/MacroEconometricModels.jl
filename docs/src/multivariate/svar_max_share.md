# [Max-Share FEVD Identification](@id svar_max_share)

Max-share identification extracts the structural shock or orthogonal shock subspace that accounts for the largest share of forecast-error variance of a target variable over a chosen horizon window or business-cycle frequency band [barsky_sims2011, francis_owyang_roush_dicecio2014, angeletos_collard_dellas2020](@cite). This entry documents time-domain horizon-window and frequency-domain spectral max-share identification (`identify_max_share`), sequential orthogonalization against previously identified shocks, and downstream innovation accounting.

## Syntax

```julia
ms = identify_max_share(model; target, horizons=nothing, band=nothing,
                        cumulative=false, n_shocks=1, previous=nothing,
                        n_quad=32, shock_names=nothing)
```

## Quick Start

```@setup svar_maxshare_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260414)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
var_fit = estimate_var(us_mp, 4)
```

Extract the dominant medium-run business-cycle shock explaining the largest share of US output-gap forecast-error variance over horizons 0–16 quarters on the quarterly monetary VAR from [mckay_wolf2023](@citet) and display the identification summary:

```@example svar_maxshare_page
ms_time = identify_max_share(var_fit; target="ygap", horizons=0:16,
                             shock_names=["MainCycle", "Unid 1", "Unid 2"])
report(ms_time)
```

## Model Specification

Given a reduced-form VAR with Cholesky factor ``L = \operatorname{chol}(\hat{\Sigma}_u)`` and moving-average impulse matrices ``\Phi_h``, any unit-length rotation column ``q \in \mathbb{R}^n`` (``q' q = 1``) defines a candidate structural shock ``\varepsilon_{1,t} = q' L^{-1} u_t``. Time-domain max-share identification selects ``q`` to maximize the quadratic form measuring cumulative forecast-error variance contribution to target variable ``i`` over horizon window ``\mathcal{H}`` [barsky_sims2011, francis_owyang_roush_dicecio2014](@cite):

```math
S_{\mathcal{H}} = \sum_{h \in \mathcal{H}} \left(e_i' \tilde{\Phi}_h L\right)' \left(e_i' \tilde{\Phi}_h L\right), \qquad q_1 = \arg\max_{q' q = 1,\, P_{\perp}' q = q} q' S_{\mathcal{H}} q
```

where:
- ``e_i \in \mathbb{R}^n`` selects the `target` variable row,
- ``\tilde{\Phi}_h = \Phi_h`` in levels (`cumulative=false`) or ``\tilde{\Phi}_h = \sum_{s=0}^{h} \Phi_s`` for cumulative responses (`cumulative=true`),
- ``P_{\perp}`` projects onto the orthogonal complement of any previously identified shock columns passed in `previous`, ensuring sequentially extracted shocks remain mutually orthogonal.

In the frequency-domain business-cycle formulation of [angeletos_collard_dellas2020](@citet), the quadratic form integrates the structural spectral density of target variable ``i`` over a frequency band ``[\omega_1, \omega_2] \subset [0, \pi]``:

```math
S_{[\omega_1, \omega_2]} = \frac{1}{\pi} \int_{\omega_1}^{\omega_2} \operatorname{Re}\!\left[\left(e_i' \Phi(e^{-i\omega}) L\right)^{*} \left(e_i' \Phi(e^{-i\omega}) L\right)\right] d\omega, \qquad \Phi(e^{-i\omega}) = \left(I_n - \sum_{\ell=1}^{p} A_\ell e^{-i\omega \ell}\right)^{-1}
```

where:
- ``\omega_1, \omega_2`` are angular frequencies in radians per period (for quarterly data, standard business-cycle periodicities of 6 to 32 quarters correspond to ``\omega_1 = 2\pi / 32`` and ``\omega_2 = 2\pi / 6``),
- the integral is evaluated to high accuracy via `n_quad`-point Gauss–Legendre quadrature, and the dominant eigenvector ``q_1`` maximizes the share of business-cycle spectral power explained in variable ``i``.

## Empirical Usage

### Business-Cycle Frequency-Domain Identification

Targeting business-cycle frequencies ``[2\pi / 32,\, 2\pi / 6]`` (periodicities between 6 and 32 quarters) directly isolates the "main business-cycle shock" of [angeletos_collard_dellas2020](@citet) without choosing an arbitrary finite forecast horizon:

```@example svar_maxshare_page
ms_freq = identify_max_share(var_fit; target="ygap",
                             band=(2pi / 32, 2pi / 6),
                             shock_names=["MBC", "Unid 1", "Unid 2"])
report(ms_freq)
```

Passing `method=:max_share` with the same `target` and `band` to `irf` traces out the co-movement of output gap, inflation, and the federal funds rate induced by the main business-cycle shock (for point impulse arrays from a precomputed rotation matrix, call `compute_irf(var_fit, ms_freq.Q, 12)`):

```@example svar_maxshare_page
ir_mbc = irf(var_fit, 12; method=:max_share, target="ygap",
             band=(2pi / 32, 2pi / 6), shock_names=ms_freq.shock_names)
report(ir_mbc)
```

### Sequential News-Shock Extraction

Following [barsky_sims2011](@citet), news shocks are often extracted in two steps: first identify a contemporaneous surprise shock (or short-run shock), then pass its rotation column via `previous` so `identify_max_share` finds the shock orthogonal to the surprise shock that maximizes medium-to-long-horizon variance of the target variable:

```@example svar_maxshare_page
# Step 1: surprise shock maximizing impact-horizon variance of output gap (h = 0)
ms_surprise = identify_max_share(var_fit; target="ygap", horizons=0:0,
                                 shock_names=["Surprise", "Unid 1", "Unid 2"])
# Step 2: news shock orthogonal to surprise maximizing horizons 4:20
ms_news = identify_max_share(var_fit; target="ygap", horizons=4:20,
                             previous=ms_surprise.q,
                             shock_names=["News", "Unid 1", "Unid 2"])
report(ms_news)
```

Inspecting `ms_news.share` and `ms_news.eigvals` quantifies what share of residual forecast-error variance is captured by the orthogonal news shock versus the remaining unidentified subspace.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `target` | `Union{Int,AbstractString}` | required | Target variable index or name whose forecast-error variance or spectral mass is maximized. |
| `horizons` | `Union{Nothing,UnitRange{Int},AbstractVector{<:Integer}}` | `nothing` | Non-negative horizon set for time-domain max-share (`nothing` defaults to `0:20` when `band` is also `nothing`). |
| `band` | `Union{Nothing,Tuple{<:Real,<:Real}}` | `nothing` | Angular frequency interval ``(\omega_1, \omega_2) \subset [0, \pi]`` for spectral max-share (mutually exclusive with `horizons`). |
| `cumulative` | `Bool` | `false` | Accumulate responses ``\sum_{s=0}^h \Phi_s`` before forming ``S_{\mathcal{H}}`` (time-domain mode only). |
| `n_shocks` | `Int` | `1` | Number of leading orthogonal eigenvectors extracted from the criterion matrix. |
| `previous` | `Union{Nothing,AbstractVector,AbstractMatrix}` | `nothing` | Previously identified rotation column(s) whose span is projected out before eigendecomposition. |
| `n_quad` | `Int` | `32` | Gauss–Legendre quadrature nodes for frequency-domain spectral integration. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional length-`n` structural shock labels. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `MaxShareResult{T}` | `Q`, `q`, `target`, `horizons`, `band`, `share`, `eigvals`, `varnames`, `shock_names`, `is_partial` | `point_estimate`, `report` |

## Methodology

### Constrained Symmetric Eigendecomposition

Let ``U_\perp \in \mathbb{R}^{n \times d}`` form an orthonormal basis for the subspace orthogonal to `previous` (with ``U_\perp = I_n`` when `previous === nothing`). `identify_max_share` solves the reduced symmetric eigenproblem ``U_\perp' S U_\perp v_k = \lambda_k v_k``, maps the top `n_shocks` eigenvectors back via ``q_k = U_\perp v_k``, normalizes the sign of each column so the target impact (or cumulative response) is non-negative, and completes ``Q \in O(n)`` with an orthonormal complement. Whenever `n_shocks < n`, `is_partial` is set to `true` to indicate that only the leading `n_shocks` columns are structurally identified.

### Error Diagnostics

- Specifying both `horizons` and `band` simultaneously, passing `band` outside ``[0, \pi]`` with ``\omega_1 \ge \omega_2``, passing negative horizons, or selecting an unknown `target` throws `ArgumentError`.
- Requesting more shocks than the remaining orthogonal dimension (`n_shocks > n - size(previous, 2)`) or encountering a numerically zero criterion matrix throws `ArgumentError` or `IdentificationError`.
- Applying frequency-domain `band` identification to a non-stationary VAR whose companion matrix has eigenvalues on the unit circle throws `ArgumentError` or `SingularSystemError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Proxy SVAR](@ref svar_proxy), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Impulse Response Analysis](@ref impulse_responses), [Spectral Density Estimation](@ref spectral_density), [Multivariate Time Series API](@ref api_multivariate).
