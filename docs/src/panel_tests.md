# [Panel Unit Root, Cointegration & Dependence Tests](@id panel_tests)

Pooling cross-sectional and time-series dimensions sharpens integration, cointegration, causality, and specification tests, but introduces cross-sectional dependence (CSD), heterogeneous slopes, and unobserved entity effects. This page covers first-generation panel unit-root and stationarity tests (`test_llc`, `test_ips`, `test_breitung`, `test_fisher_panel`, `test_hadri`), second-generation CSD-robust tests (`test_pesaran_cips`, `test_panic`, `test_moon_perron`, `panel_unit_root_summary`), panel cointegration tests (`test_pedroni`, `test_kao`, `test_westerlund`, `test_fisher_johansen`), heterogeneous panel Granger non-causality (`test_dh_causality`), and panel regression diagnostics (`test_pesaran_cd`, `test_hausman`, `test_breusch_pagan_lm`, `test_fixed_effects`, `test_wooldridge_ar`, `test_modified_wald`, `test_arellano_bond_ar`, `test_hansen_j`).

```@setup panel_tests
using MacroEconometricModels, DataFrames, Random, Statistics
rng = Xoshiro(202604)

# Compact balanced panel matrices (T = 40, N = 10) for unit-root tests
T_p, N_p = 40, 10
f_common = cumsum(randn(rng, T_p))
lam = 0.5 .+ 0.8 .* rand(rng, N_p)
X_ur = [f_common[t] * lam[i] for t in 1:T_p, i in 1:N_p] .+ cumsum(0.5 .* randn(rng, T_p, N_p); dims=1)
X_st = 0.5 .* randn(rng, T_p, N_p)

# Compact PanelData (N = 8, T = 40) with cointegrated (y, x) and causal link x -> w
N_c, T_c = 8, 40
ids_c = Int[]; ts_c = Int[]; yc = Float64[]; xc = Float64[]; zc = Float64[]
for i in 1:N_c
    xi = cumsum(randn(rng, T_c))
    ui = zeros(T_c)
    zi = zeros(T_c)
    for t in 2:T_c
        ui[t] = 0.3 * ui[t - 1] + 0.4 * randn(rng)
        zi[t] = 0.4 * zi[t - 1] + 0.6 * (xi[t - 1] - (t > 2 ? xi[t - 2] : 0.0)) + 0.4 * randn(rng)
    end
    yi = 1.0 + 0.2 * i .+ 1.5 .* xi .+ ui
    append!(ids_c, fill(i, T_c))
    append!(ts_c, collect(1:T_c))
    append!(yc, yi); append!(xc, xi); append!(zc, zi)
end
pd_coint = xtset(DataFrame(id=ids_c, time=ts_c, y=yc, x=xc, z=zc), :id, :time)

# Compact PanelData (N = 12, T = 20) for static FE/RE specification diagnostics
N_r, T_r = 12, 20
ids_r = Int[]; ts_r = Int[]; yr = Float64[]; x1r = Float64[]; x2r = Float64[]
mu_x1 = randn(rng, N_r) .* 2.0
mu_x2 = randn(rng, N_r) .* 2.0
alpha_i = 0.7 .* mu_x1 .+ 0.8 .* randn(rng, N_r)
for i in 1:N_r
    x1 = mu_x1[i] .+ randn(rng, T_r)
    x2 = mu_x2[i] .+ randn(rng, T_r)
    e  = randn(rng, T_r) .* (0.7 + 0.08 * i)
    yi = alpha_i[i] .+ 1.5 .* x1 .- 0.8 .* x2 .+ e
    append!(ids_r, fill(i, T_r))
    append!(ts_r, collect(1:T_r))
    append!(yr, yi); append!(x1r, x1); append!(x2r, x2)
end
pd_reg = xtset(DataFrame(id=ids_r, time=ts_r, y=yr, x1=x1r, x2=x2r), :id, :time)
m_fe = estimate_panel_reg(pd_reg, :y, [:x1, :x2]; model=:fe)
m_re = estimate_panel_reg(pd_reg, :y, [:x1, :x2]; model=:re)
```

## Syntax

```julia
# First-generation panel unit root & stationarity tests (X::AbstractMatrix or PanelData)
r_llc  = test_llc(X; trend=:constant, lags=:auto, max_lags=nothing, criterion=:aic, cs_demean=false)
r_ips  = test_ips(X; trend=:constant, lags=:auto, max_lags=nothing, criterion=:aic, cs_demean=false)
r_br   = test_breitung(X; trend=:constant, lags=0, cs_demean=false)
r_fish = test_fisher_panel(X; base=:adf, combine=:mw, lags=:auto, trend=:constant, cs_demean=false)
r_had  = test_hadri(X; trend=:constant, hetero=true, cs_demean=false)

# Second-generation CSD-robust tests & unified 8-test battery
r_cips = test_pesaran_cips(X; lags=:auto, trend=:constant)
r_pan  = test_panic(X; r=:auto, method=:pooled)
r_mp   = test_moon_perron(X; r=:auto)
s_pur  = panel_unit_root_summary(X; r=:auto, lags=:auto)

# Panel cointegration & heterogeneous Granger non-causality (PanelData)
r_ped  = test_pedroni(pd, :y, :x; trend=:constant, bandwidth=:auto, lags=2)
r_kao  = test_kao(pd, :y, :x; lags=:auto, bandwidth=:auto)
r_west = test_westerlund(pd, :y, :x; trend=:constant, lags=1, leads=0, bandwidth=2,
                         n_boot=0, seed=nothing, rng=Random.default_rng())
r_fjoh = test_fisher_johansen(pd, :y, :x; trend=:constant, lags=2, combine=:mw)
r_dh   = test_dh_causality(pd, :cause, :effect; lags=1, n_boot=0, seed=nothing,
                           rng=Random.default_rng())

# Panel regression specification, dependence & dynamic-panel GMM tests
r_cd   = test_pesaran_cd(m::PanelRegModel)
r_hau  = test_hausman(fe::PanelRegModel, re::PanelRegModel)   # also (eff::PMGModel, con::PMGModel)
r_bp   = test_breusch_pagan_lm(re::PanelRegModel)
r_fe   = test_fixed_effects(fe::PanelRegModel)
r_wool = test_wooldridge_ar(fe::PanelRegModel)
r_mw   = test_modified_wald(fe::PanelRegModel)
r_ab   = test_arellano_bond_ar(m::PanelRegModel; order=2)
r_hj   = test_hansen_j(model::PVARModel)
```

## Quick Start

Run Pesaran's cross-sectionally augmented CIPS test on the factor-driven nonstationary panel `X_ur`:

```@example panel_tests
r_cips = test_pesaran_cips(X_ur; lags=1, trend=:constant)
report(r_cips)
```

Test for panel cointegration between `:y` and `:x` in `pd_coint` using Pedroni's seven statistics:

```@example panel_tests
r_ped = test_pedroni(pd_coint, :y, :x; trend=:constant, lags=2)
report(r_ped)
```

Screen entity effects, FE-versus-RE consistency, cross-sectional dependence, serial correlation, and groupwise heteroskedasticity on `(m_fe, m_re)`:

```@example panel_tests
r_hau  = test_hausman(m_fe, m_re)
r_cd   = test_pesaran_cd(m_fe)
r_wool = test_wooldridge_ar(m_fe)
r_mw   = test_modified_wald(m_fe)
(hausman_p = round(r_hau.pvalue; digits=4),
 cd_stat = round(r_cd.statistic; digits=3), cd_p = round(r_cd.pvalue; digits=4),
 wooldridge_p = round(r_wool.pvalue; digits=4),
 mod_wald_p = round(r_mw.pvalue; digits=4))
```

## Specification & Usage

### First- & Second-Generation Panel Unit Root Tests

First-generation tests assume cross-sectional independence across units ``i = 1, \dots, N``. `test_llc` [levin_lin_chu2002](@cite) and `test_breitung` [breitung2000](@cite) pool a homogeneous autoregressive root, whereas `test_ips` [im_pesaran_shin2003](@cite) and `test_fisher_panel` [maddala_wu1999](@cite), [choi2001](@cite) allow unit-specific roots under ``H_1``. `test_hadri` [hadri2000](@cite) reverses the null to panel **stationarity** (right-tailed). When common shocks induce cross-sectional dependence, second-generation tests replace independence with a factor structure: `test_pesaran_cips` [pesaran2007](@cite) augments each unit's ADF equation with cross-sectional averages ``\bar{y}_{t-1}`` and ``\Delta\bar{y}_t``, `test_panic` [bai_ng2004](@cite), [bai_ng2010](@cite) tests differenced-PCA common factors and recumulated idiosyncratic residuals separately, and `test_moon_perron` [moon_perron2004](@cite) projects out common factors via ``Q_\perp`` before forming modified pooled ``t``-statistics:

```math
W_{\bar{t}} = \frac{\sqrt{N}\big(\bar{t} - \frac{1}{N}\sum_{i=1}^N \mathbb{E}[t_{iT}]\big)}{\sqrt{\frac{1}{N}\sum_{i=1}^N \operatorname{Var}[t_{iT}]}}, \qquad \Delta y_{it} = d_{it}'\beta_i + b_i y_{i,t-1} + c_i \bar{y}_{t-1} + \sum_{j=0}^{p} d_{ij} \Delta\bar{y}_{t-j} + \sum_{j=1}^{p} \delta_{ij} \Delta y_{i,t-j} + \varepsilon_{it}
```

where:
- ``\bar{t} = N^{-1}\sum_{i=1}^N t_i`` averages unit-level ADF ``t``-statistics standardized by finite-sample moments in `test_ips`
- ``\bar{y}_t = N^{-1}\sum_{i=1}^N y_{it}`` proxies unobserved common factors in `test_pesaran_cips`, whose CIPS statistic averages the truncated individual CADF ``t``-ratios on ``b_i``
- `panel_unit_root_summary` executes all eight first- and second-generation tests in one call and stores every result inside a `PanelUnitRootSummary`

```@example panel_tests
r_llc  = test_llc(X_st; trend=:constant, lags=1)
r_ips  = test_ips(X_st; trend=:constant, lags=1)
r_br   = test_breitung(X_st; trend=:constant, lags=0)
r_fish = test_fisher_panel(X_st; base=:adf, combine=:mw, lags=1)
r_had  = test_hadri(X_st; trend=:constant)
r_pan  = test_panic(X_ur; r=1)
r_mp   = test_moon_perron(X_ur; r=1)
(llc_p = round(r_llc.pvalue; digits=4), ips_p = round(r_ips.pvalue; digits=4),
 breitung_p = round(r_br.pvalue; digits=4), fisher_p = round(r_fish.pvalue; digits=4),
 hadri_p = round(r_had.pvalue; digits=4),
 panic_factor_p = round.(r_pan.factor_adf_pvalues; digits=4),
 panic_pooled_p = round(r_pan.pooled_pvalue; digits=4),
 mp_pa = round(r_mp.pvalue_a; digits=4))
```

On the stationary panel `X_st`, all four unit-root tests reject strongly while `test_hadri` fails to reject stationarity. On the common-factor unit-root panel `X_ur`, `test_panic` correctly flags nonstationarity in both the common factor and idiosyncratic components, and `test_moon_perron` fails to reject.

### Panel Cointegration & Heterogeneous Granger Causality

Four complementary panel cointegration tests test ``H_0\colon`` no cointegration on `PanelData`: `test_pedroni` [pedroni1999](@cite), [pedroni2004](@cite) computes four within-dimension and three between-dimension residual statistics (`panel-v` is **right-tailed**; the other six are left-tailed), `test_kao` [kao1999](@cite) imposes a homogeneous cointegrating slope, `test_westerlund` [westerlund2007](@cite), [persyn_westerlund2008](@cite) tests the error-correction speed ``\alpha_i = 0`` directly with optional CSD-robust bootstrap p-values, and `test_fisher_johansen` [maddala_wu1999](@cite), [johansen1991](@cite) combines per-unit Johansen rank p-values. For directional predictive causality across heterogeneous units, `test_dh_causality` [dumitrescu_hurlin2012](@cite) averages unit-level Wald statistics ``W_i``:

```math
\Delta y_{it} = \delta_i' d_t + \alpha_i (y_{i,t-1} - \beta_i' x_{i,t-1}) + \sum_{j=1}^{p} \alpha_{ij}\Delta y_{i,t-j} + \sum_{j=-q}^{p} \gamma_{ij}\Delta x_{i,t-j} + e_{it}, \qquad \bar{Z} = \sqrt{\frac{N}{2p}}(\bar{W} - p)
```

where:
- ``\alpha_i < 0`` denotes error correction tested via group-mean (``G_t, G_a``) and pooled (``P_t, P_a``) statistics in `test_westerlund`
- ``\bar{W} = N^{-1}\sum_{i=1}^N W_i`` averages unit-specific ``\chi^2(p)`` Granger Wald tests in `test_dh_causality`, reported alongside both the asymptotic ``\bar{Z}`` and small-``T`` moment-adjusted ``\tilde{Z}``

```@example panel_tests
r_west = test_westerlund(pd_coint, :y, :x; trend=:constant, lags=1, leads=0, n_boot=15, rng=rng)
report(r_west)
```

```@example panel_tests
r_kao  = test_kao(pd_coint, :y, :x; lags=1)
r_fjoh = test_fisher_johansen(pd_coint, :y, :x; trend=:constant, lags=2, combine=:mw)
r_dh   = test_dh_causality(pd_coint, :x, :z; lags=1, n_boot=15, rng=rng)
(kao_adf_p = round(r_kao.pvalues[end]; digits=4),
 fjoh_rank = r_fjoh.rank, fjoh_trace_p = round.(r_fjoh.trace_pvalues; digits=4),
 dh_Ztilde = round(r_dh.Ztilde; digits=2), dh_p = round(r_dh.Ztilde_pvalue; digits=4),
 dh_boot_p = round(r_dh.bootstrap_pvalue; digits=4))
```

All four panel cointegration tests reject no cointegration on `pd_coint` (`test_fisher_johansen` selects rank ``r = 1``), and `test_dh_causality` detects Granger causality from `:x` to `:z` under both the small-``T`` ``\tilde{Z}`` and block-bootstrap p-values.

### Panel Regression Specification, Dependence & Dynamic-Panel Tests

For fitted `PanelRegModel` objects ([Panel Regression Models](@ref panel_models)), six diagnostic tests cover the full specification workflow: `test_fixed_effects` [baltagi2021](@cite) (joint significance of entity effects), `test_breusch_pagan_lm` [breusch_pagan1980](@cite) (pooled OLS vs random effects), `test_hausman` (FE vs RE consistency, plus PMG vs MG on `PMGModel`), `test_pesaran_cd` (pairwise residual cross-sectional dependence), `test_wooldridge_ar` [wooldridge2010](@cite) (first-differenced FE residual AR(1) test against ``\rho = -0.5``), and `test_modified_wald` [greene2018](@cite) (groupwise heteroskedasticity):

```math
\text{CD} = \sqrt{\frac{2}{N(N-1)}}\sum_{i=1}^{N-1}\sum_{j=i+1}^{N}\sqrt{T_{ij}}\,\hat{\rho}_{ij}, \qquad H = (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}})'(\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})^{+}(\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}})
```

where:
- ``\hat{\rho}_{ij}`` is the sample correlation between residuals of units ``i`` and ``j`` over their ``T_{ij}`` overlapping periods (``\text{CD} \xrightarrow{d} \mathcal{N}(0, 1)`` under weak/no CSD)
- ``(\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}})^{+}`` is the Moore–Penrose generalized inverse with degrees of freedom equal to its positive numerical rank

```@example panel_tests
r_fe = test_fixed_effects(m_fe)
r_bp = test_breusch_pagan_lm(m_re)
report(r_hau)
```

```@example panel_tests
(fe_F = round(r_fe.statistic; digits=2), fe_p = round(r_fe.pvalue; digits=4),
 bp_lm = round(r_bp.statistic; digits=2), bp_p = round(r_bp.pvalue; digits=4))
```

Because `x1` in `pd_reg` correlates with the entity effect ``\alpha_i``, `test_fixed_effects`, `test_breusch_pagan_lm`, and `test_hausman` all reject at ``p < 0.01``, pointing cleanly to fixed effects; `test_modified_wald` detects the unit-varying error scales. For dynamic-panel GMM models (`model=:ab`/`:bb`), `test_arellano_bond_ar(m; order=2)` [arellano_bond1991](@cite) checks first-differenced residual autocorrelation of order 1 or 2, and `test_hansen_j(model::PVARModel)` [hansen1982](@cite) evaluates overidentifying moment validity for Panel VARs ([VECM & Panel VAR](@ref vecm_pvar)).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` | Deterministic terms: `:none`, `:constant`, or `:trend` (`:constant`/`:trend` only for `test_ips` and `test_hadri`). |
| `lags` | `Union{Int,Symbol}` | `:auto` (`0` Breitung, `2` Pedroni/Fisher-Johansen, `1` Westerlund/DH) | Augmentation or VAR lag order (`:auto` selects by IC or ``\lfloor T^{1/3}\rfloor`` / ``\text{round}(4(T/100)^{2/9})``). |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Cap for automatic lag selection in `test_llc` and `test_ips`. |
| `criterion` | `Symbol` | `:aic` | Information criterion (`:aic`, `:bic`, `:hqic`) for `:auto` lag selection in `test_llc` and `test_ips`. |
| `cs_demean` | `Bool` | `false` | Subtract cross-sectional means before first-generation unit-root tests (prefer CIPS/PANIC for genuine CSD). |
| `base` | `Symbol` | `:adf` | Per-unit test in `test_fisher_panel`: `:adf` or `:pp`. |
| `combine` | `Symbol` | `:mw` | Combination rule: `:mw`, `:choi`, `:logit`, `:pm` in `test_fisher_panel`; `:mw` or `:choi` in `test_fisher_johansen`. |
| `hetero` | `Bool` | `true` | Use unit-specific variance ``\hat{\sigma}_i^2`` (`true`) vs pooled variance (`false`) in `test_hadri`. |
| `r` | `Union{Int,Symbol}` | `:auto` | Common factor count in `test_panic`, `test_moon_perron`, and `panel_unit_root_summary` (`:auto` uses Bai–Ng ``\text{IC}_2`` on ``\Delta X``). |
| `method` | `Symbol` | `:pooled` | Idiosyncratic testing mode in `test_panic` (`:pooled` or `:individual`). |
| `bandwidth` | `Union{Int,Symbol}` | `:auto` (`2` Westerlund) | Newey–West / Bartlett truncation lag for `test_pedroni`, `test_kao`, and `test_westerlund`. |
| `leads` | `Int` | `0` | Short-run lead order ``q`` of ``\Delta x`` in `test_westerlund`. |
| `n_boot` | `Int` | `0` | Bootstrap replications for CSD-robust p-values in `test_westerlund` and `test_dh_causality` (`0` skips bootstrap). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for `test_westerlund` and `test_dh_causality` bootstraps. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit RNG passed to `test_westerlund` and `test_dh_causality`. |
| `order` | `Int` | `2` | Autocorrelation order (`1` or `2`) tested in `test_arellano_bond_ar`. |

## Stored Results

| Result Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `LLCResult{T}` / `IPSResult{T}` | `statistic`, `pvalue`, `lags`, `deterministic`, `nobs`, `n_units`; plus `delta`/`S_N` (`LLC`) or `tbar`/`individual_t` (`IPS`) | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `BreitungPanelResult{T}` / `HadriResult{T}` | `statistic`, `pvalue`, `deterministic`, `nobs`, `n_units`; plus `lags` (`Breitung`) or `LM`/`hetero` (`Hadri`) | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FisherPanelResult{T}` | `statistic`, `pvalue`, `P`, `P_pvalue`, `Z`, `Z_pvalue`, `Lstar`, `Lstar_pvalue`, `Pm`, `Pm_pvalue`, `individual_pvalues`, `base`, `combine`, `nobs`, `n_units` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PesaranCIPSResult{T}` | `cips_statistic`, `pvalue`, `individual_cadf_stats`, `critical_values`, `lags`, `deterministic`, `nobs`, `n_units` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PANICResult{T}` / `MoonPerronResult{T}` | `factor_adf_stats`, `pooled_statistic`, `pooled_pvalue`, `individual_stats` (`PANIC`); `t_a_statistic`, `t_b_statistic`, `pvalue_a`, `pvalue_b` (`MoonPerron`); `n_factors`, `nobs`, `n_units` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PanelUnitRootSummary` | `panic`, `cips`, `moon_perron`, `llc`, `ips`, `breitung`, `fisher`, `hadri`, `errors` | `report`, `show` |
| `PedroniResult{T}` / `KaoResult{T}` / `WesterlundResult{T}` | `names`, `statistics`, `pvalues`, `n_regressors`, `nobs`, `n_units`; plus `raw`/`trend` (`Pedroni`/`Westerlund`), `bootstrap_pvalues` (`Westerlund`) | `report`, `plot_result`, `pvalue` (min p-value), `nobs`, `dof`, `Tables.columntable` |
| `FisherJohansenResult{T}` | `ranks`, `trace_statistics`, `trace_pvalues`, `max_statistics`, `max_pvalues`, `individual_trace_pvalues`, `combine`, `rank`, `n_units`, `n_series` | `report`, `pvalue` (`trace_pvalues[1]`), `dof`, `Tables.columntable` |
| `DumitrescuHurlinResult{T}` | `Wbar`, `Zbar`, `Zbar_pvalue`, `Ztilde`, `Ztilde_pvalue`, `W_i`, `p`, `N`, `nobs`, `n_skipped`, `bootstrap`, `bootstrap_pvalue`, `cause`, `effect` | `report`, `pvalue` (`Ztilde_pvalue`), `nobs`, `dof`, `Tables.columntable` |
| `PanelTestResult{T}` | `test_name`, `statistic`, `pvalue`, `df`, `description` | `report`, `plot_result`, `pvalue` |
| `ArellanoBondARTestResult{T}` / `PVARTestResult{T}` | `statistic`, `pvalue`, `order` (`AB`); `test_name`, `statistic`, `pvalue`, `df`, `n_instruments`, `n_params` (`PVAR`) | `report`, `pvalue`, `plot_result` (`PVAR`) |

## Methods & Formulas

- **Differenced PCA for CSD-robust unit roots**: Both `test_panic` and `test_moon_perron` extract common factors via PCA on **first differences** ``\Delta X`` (without rescaling) and recumulate / project raw levels so nonstationary common trends never confound idiosyncratic unit-root inference. `test_pesaran_cips` truncates individual CADF statistics at ``\pm 6.19`` before averaging and looking up Pesaran's ``(N, T)`` tables [pesaran2007](@cite).
- **Small-``T`` and CSD-robust bootstrap guards**: `test_dh_causality` automatically skips units with effective sample ``T_i \le 2p + 5`` (where finite-sample moments of ``W_i`` are undefined) and resamples joint cross-sectional time blocks when `n_boot > 0`. `test_westerlund` enforces ``1 \le k \le 6`` regressors matching tabulated moment surfaces.
- **Generalized Hausman & panel error handling**: When ``\hat{V}_{\text{FE}} - \hat{V}_{\text{RE}}`` is finite-sample indefinite, `test_hausman` warns explicitly and evaluates the Moore–Penrose generalized quadratic form with ``\text{df} = \text{rank}^+(\Delta V)`` rather than masking negative forms. Mismatched estimator types (`test_fixed_effects` / `test_wooldridge_ar` / `test_modified_wald` require `model=:fe`, `test_breusch_pagan_lm` requires `:re`, `test_arellano_bond_ar` requires `:ab`/`:bb`, `test_hansen_j` rejects `:fe_ols`) and undersized panels raise `ArgumentError`.

## References

- [arellano_bond1991](@cite)
- [bai_ng2004](@cite)
- [bai_ng2010](@cite)
- [baltagi2021](@cite)
- [breitung2000](@cite)
- [breusch_pagan1980](@cite)
- [choi2001](@cite)
- [dumitrescu_hurlin2012](@cite)
- [greene2018](@cite)
- [hadri2000](@cite)
- [hansen1982](@cite)
- [im_pesaran_shin2003](@cite)
- [johansen1991](@cite)
- [kao1999](@cite)
- [levin_lin_chu2002](@cite)
- [maddala_wu1999](@cite)
- [moon_perron2004](@cite)
- [pedroni1999](@cite)
- [pedroni2004](@cite)
- [persyn_westerlund2008](@cite)
- [pesaran2007](@cite)
- [westerlund2007](@cite)
- [wooldridge2010](@cite)

**See also:** [Panel Regression Models](@ref panel_models), [Unit Root, Long-Memory & Bubble Tests](@ref unit_root), [Cointegration Tests](@ref cointegration_tests), [VECM & Panel VAR](@ref vecm_pvar), [Data Containers & Panel Setup](@ref data_containers), [API Reference](@ref api_page).
