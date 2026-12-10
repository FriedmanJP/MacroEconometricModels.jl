# [Structural VECM](@id svec)

Structural vector error correction models (SVECs) exploit cointegrating relations to separate permanent common-trend shocks from transitory shocks with zero long-run level effects [king_plosser_stock_watson1991, warne1993, gonzalo_ng2001](@cite). This entry documents KPSW and custom long-run/short-run zero-restricted SVEC identification (`identify_svec`), permanent-versus-transitory historical level decomposition (`permanent_transitory`), and structural innovation accounting (`irf`, `fevd`, `historical_decomposition`).

## Syntax

```julia
svec = identify_svec(vecm; shock_names=nothing, long_run_zeros=nothing,
                     short_run_zeros=nothing, pattern=nothing,
                     n_starts=5, max_iter=400,
                     rng=Random.default_rng(), seed=nothing)

pt   = permanent_transitory(vecm; method=:gonzalo_ng)

ir   = irf(svec, horizon; kwargs...)
fv   = fevd(svec, horizon; kwargs...)
hd   = historical_decomposition(svec; kwargs...)
```

## Quick Start

```@setup svec_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260408)
den = load_example(:denmark)
den_md = den[:, ["LRM", "LRY", "IBO", "IDE"]]
vecm_fit = estimate_vecm(den_md, 2; rank=1, deterministic=:constant)
```

Identify the 3 permanent common-trend shocks and 1 transitory error-correction shock in the Danish money-demand VECM [johansen_juselius1990](@cite) and display the structural impact and long-run multiplier matrices:

```@example svec_page
svec_res = identify_svec(vecm_fit;
                         shock_names=["Perm1", "Perm2", "Perm3", "Trans"])
report(svec_res)
```

## Model Specification

By Granger's representation theorem, an ``n``-variable VECM with cointegrating rank ``r`` has ``n - r`` common stochastic trends driven by permanent shocks and ``r`` stationary cointegrating combinations driven by transitory shocks [johansen1995, king_plosser_stock_watson1991](@cite). The reduced-form long-run impact matrix ``\Xi`` of rank ``n - r`` maps reduced-form innovations into cumulative permanent level shifts:

```math
\Xi = \beta_\perp \left(\alpha_\perp' \Psi \beta_\perp\right)^{-1} \alpha_\perp', \qquad \Psi = I_n - \sum_{i=1}^{p-1} \Gamma_i, \qquad \Xi B_0 = \begin{bmatrix} C_{\mathrm{perm}} & 0_{n \times r} \end{bmatrix}
```

where:
- ``\alpha_\perp, \beta_\perp \in \mathbb{R}^{n \times (n - r)}`` are full-column-rank orthogonal complements satisfying ``\alpha' \alpha_\perp = 0`` and ``\beta' \beta_\perp = 0``,
- ``\Psi`` is the lag polynomial of short-run difference matrices evaluated at ``z = 1``,
- ``B_0 = L Q`` is the contemporaneous structural impact matrix satisfying ``B_0 B_0' = \Sigma_u`` whose leading ``n - r`` columns represent permanent shocks and whose trailing ``r`` columns satisfy ``\Xi b_j = 0`` identically.

Because the cointegrating rank ``r`` supplies only ``r(n - r)`` independent zero restrictions automatically through ``\operatorname{rank}(\Xi) = n - r``, full point identification requires ``(n - r)(n - r - 1)/2`` additional restrictions among the permanent shocks and ``r(r - 1)/2`` additional restrictions among the transitory shocks [warne1993, lutkepohl2005](@cite). Under the default just-identified specification, `identify_svec` applies the [gonzalo_ng2001](@citet) transformation ``G = [\alpha_\perp'; \beta']`` followed by a triangular QR rotation of the permanent block.

## Empirical Usage

### Structural Impulse Responses

Computing structural impulse responses directly from `SVECResult` confirms that permanent shocks converge to the non-zero long-run multipliers ``\Xi B_0``, whereas the transitory shock (`Trans`) decays monotonically to zero in levels:

```@example svec_page
ir_svec = irf(svec_res, 16)
report(ir_svec)
```

![Structural VECM permanent and transitory impulse responses](../assets/plots/vecm_irf.svg)
![Structural VECM permanent and transitory impulse responses (dark)](../assets/plots/vecm_irf_dark.svg)

### Structural Variance Decomposition

Passing `SVECResult` to `fevd` quantifies how much of each variable's multi-horizon forecast-error variance stems from permanent common trends versus the transitory money-demand shock:

```@example svec_page
fv_svec = fevd(svec_res, 16)
report(fv_svec)
```

At short horizons transitory disturbances can explain substantial variation in money balances and interest spreads, while at long horizons permanent shocks asymptotically dominate every ``I(1)`` series.

### Custom Zero-Restriction Patterns

When economic theory pins down specific permanent shocks beyond triangular ordering—for example, imposing that the third permanent shock has zero long-run effect on real income `LRY`—supply explicit ``n \times n`` mask matrices (`0.0` fixed zero, `NaN` free) via `long_run_zeros` and `short_run_zeros`:

```@example svec_page
# Impose triangular long-run structure among the 3 permanent shocks plus zero long-run transitory block
LR_mask = fill(NaN, 4, 4)
LR_mask[:, 4] .= 0.0
LR_mask[1, 2:3] .= 0.0
LR_mask[2, 3] = 0.0
svec_lr = identify_svec(vecm_fit; long_run_zeros=LR_mask,
                        shock_names=["RealTrend", "IncomeTrend", "RateTrend", "Trans"],
                        n_starts=4, max_iter=200, rng=rng)
report(svec_lr)
```

The `permanent_transitory(vecm_fit; method=:gonzalo_ng)` helper complements structural impulse responses by decomposing observed historical level series ``y_t = y_t^{\mathrm{perm}} + y_t^{\mathrm{trans}}`` into Gonzalo–Ng or KPSW permanent and transitory components without requiring further rotation assumptions.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional length-`n` structural shock labels (`nothing` labels permanent and transitory shocks automatically). |
| `long_run_zeros` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` pattern (`0` fixed zero, `NaN` free) constraining entries of ``\Xi B_0``. |
| `short_run_zeros` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` pattern (`0` fixed zero, `NaN` free) constraining contemporaneous entries of ``B_0``. |
| `pattern` | `Union{Nothing,SVARPattern}` | `nothing` | Optional pre-built structural restriction pattern overriding `long_run_zeros` and `short_run_zeros`. |
| `n_starts` | `Int` | `5` | Multi-start optimization initializations when custom zero patterns are provided. |
| `max_iter` | `Int` | `400` | Maximum LBFGS iterations per start for custom SVEC concentrated ML estimation. |
| `method` | `Symbol` | `:gonzalo_ng` | Permanent–transitory level decomposition rule in `permanent_transitory` (`:gonzalo_ng` or `:kpsw`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for multi-start optimization when custom masks are supplied. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible multi-start draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `SVECResult{T}` | `B0`, `Q`, `Xi`, `n_permanent`, `vecm`, `identification`, `shock_names` | `point_estimate`, `irf`, `fevd`, `historical_decomposition`, `report` |
| `ImpulseResponse{T}` | `values`, `ci_lower`, `ci_upper`, `horizon`, `variables`, `shocks`, `method`, `ci_type`, `conf_level` | `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |
| `FEVD{T}` | `proportions`, `horizon`, `variables`, `shocks`, `method` | `point_estimate`, `report`, `plot_result` |

## Methodology

### Gonzalo–Ng Transformation

For the default just-identified SVEC, `identify_svec` forms ``G = [\alpha_\perp'; \beta']``, solves ``B_0 = G^{-1} \operatorname{chol}(G \Sigma_u G')``, and applies an orthogonal QR rotation to the leading ``n - r`` permanent columns so ``\Xi B_0`` is lower-triangular on the permanent block while its trailing ``r`` columns vanish identically [gonzalo_ng2001](@cite). When explicit `long_run_zeros` or `short_run_zeros` masks are supplied, `identify_svec` verifies rank and order identification conditions on the combined short-run and long-run zero constraints before maximizing the concentrated Gaussian log-likelihood over admissible orthogonal rotations.

### Error Diagnostics

- Calling `identify_svec` on a VECM with degenerate cointegrating rank (`rank == 0` or `rank == n`) where permanent and transitory subspaces do not coexist throws `ArgumentError`.
- Underidentified custom zero patterns failing the combined short-run and long-run rank condition throw `IdentificationError`, and dimension mismatches in `long_run_zeros`, `short_run_zeros`, or `shock_names` throw `ArgumentError` or `DimensionMismatch`.
- Requesting bootstrap or theoretical error bands via `irf(vecm, H; method=:svec, ci_method=:bootstrap)` throws `ArgumentError` because re-estimating unrestricted levels VAR bootstrap draws breaks the cointegrating rotation.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Vector Error Correction Models](@ref vecm), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Impulse Response Analysis](@ref impulse_responses), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Multivariate Time Series API](@ref api_multivariate).
