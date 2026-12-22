# [Biproportional Matrix Balancing](@id matrix_balancing)

Biproportional scaling updates historical input-output transaction matrices to match newly published sectoral row and column margins while minimizing information distortion relative to the prior structure [bacharach1970](@cite), [junius_oosterhaven2003](@cite). This page documents classical non-negative RAS (`ras`), sign-preserving Generalized RAS (`gras`), the `RASResult` container, and accounting repair of unbalanced `IOData` tables (`io_balance`), demonstrated by updating the 2017 US BEA 15-sector accounts to 2022 published margins including naturally signed private inventory changes [bea_io2024](@cite).

```@setup io_ras
using MacroEconometricModels

io17 = load_example(:bea_io_2017)
io22 = load_example(:bea_io_2022)

# Target 2022 intermediate-flow margins implied by BEA published accounts
u22 = vec(sum(io22.Z; dims=2))
v22 = vec(sum(io22.Z; dims=1))

# Real 15 x 17 signed matrices combining intermediate flows Z with PCE and Change in Private Inventories
M17_signed = hcat(io17.Z, io17.Y[:, [1, 3]])
M22_signed = hcat(io22.Z, io22.Y[:, [1, 3]])
u_signed22 = vec(sum(M22_signed; dims=2))
v_signed22 = vec(sum(M22_signed; dims=1))

# Unbalanced vintage-mismatch table pairing 2017 Z with 2022 Y, va, and gross output x
io_vintage = IOData(copy(io17.Z), copy(io22.Y), copy(io22.x);
                    va=copy(io22.va), sectors=copy(io22.sectors),
                    regions=copy(io22.regions), fd_cats=copy(io22.fd_cats),
                    va_cats=copy(io22.va_cats), unit=io22.unit,
                    year=2022, source="BEA 2017 prior / 2022 margins", check=false)
for (name, ext) in io22.extensions
    add_extension!(io_vintage, name, ext.F;
                   stressors=ext.stressors, unit=ext.unit, F_Y=ext.F_Y)
end
```

## Syntax

```julia
# Classical non-negative biproportional scaling (Bacharach)
res  = ras(A0, u, v; tol=nothing, max_iter=1000)

# Sign-preserving generalized RAS for matrices with negative entries
res  = gras(A0, u, v; tol=nothing, max_iter=1000)

# Repair intermediate flows of an unbalanced IOData table
io_b = io_balance(io; method=:ras, tol=1e-10, max_iter=1000)
```

## Quick Start

Update the 2017 US BEA ``15 \times 15`` intermediate-flow matrix `io17.Z` to match published 2022 row and column totals with classical `ras`:

```@example io_ras
res_ras = ras(io17.Z, u22, v22; tol=1e-7)
report(res_ras)
```

Balance the signed ``15 \times 17`` BEA matrix combining `io17.Z`, `PCE`, and naturally signed `Change in Private Inventories` to 2022 margins with `gras`:

```@example io_ras
res_gras = gras(M17_signed, u_signed22, v_signed22; tol=1e-7)
report(res_gras)
```

Repair the vintage-mismatch `IOData` table (`io17.Z` paired with 2022 `Y`, `va`, and `x`) directly via `io_balance`:

```@example io_ras
io_fixed = io_balance(io_vintage; method=:ras, tol=1e-7)
report(io_fixed)
```

## Model Specification

Given a prior matrix ``A_0 \in \mathbb{R}^{m \times n}`` and consistent target row sums ``u \in \mathbb{R}^m`` and column sums ``v \in \mathbb{R}^n`` satisfying ``\sum_{i=1}^{m} u_i = \sum_{j=1}^{n} v_j``, classical **RAS** assumes ``A_0 \ge 0``, ``u \ge 0``, ``v \ge 0`` and minimizes Kullback–Leibler cross-entropy divergence subject to the margin constraints by alternating row and column scaling [bacharach1970](@cite):

```math
\min_{X \ge 0} \sum_{i,j} X_{ij} \log\!\left(\frac{X_{ij}}{A_{0,ij}}\right) \quad \text{s.t.}\quad X\mathbf{1} = u,\; X'\mathbf{1} = v \quad \Longrightarrow \quad X = \hat{r}\, A_0\, \hat{s}
```

where:
- ``r \in \mathbb{R}_{++}^m`` and ``s \in \mathbb{R}_{++}^n`` are cumulative positive row and column scaling multipliers updated via ``r_i \leftarrow u_i / \sum_j X_{ij}`` and ``s_j \leftarrow v_j / \sum_i X_{ij}``,
- zero entries in ``A_0`` remain identically zero throughout iteration (structure preservation).

When the prior matrix ``A_0`` contains negative entries—such as inventory drawdowns in BEA's `Change in Private Inventories` column or net production subsidies—**Generalized RAS (GRAS)** decomposes ``A_0 = P - N`` into elementwise disjoint nonnegative parts and solves the sign-preserving minimum-information problem using the corrected closed-form quadratic root of [lenzen_wood_gallego2007](@citet) and [temurshoev_miller_bouwmeester2013](@citet) [junius_oosterhaven2003](@cite):

```math
A_0 = P - N, \qquad X = \hat{r}\, P\, \hat{s} - \hat{r}^{-1}\, N\, \hat{s}^{-1}, \qquad r_i = \frac{u_i + \sqrt{u_i^2 + 4 p_i n_i}}{2 p_i}
```

where:
- ``P = \max(A_0, 0)`` and ``N = \max(-A_0, 0)`` partition positive and negative prior flows elementwise,
- ``p_i = (P s)_i`` and ``n_i = (N s^{-1})_i`` are the current row positive and negative masses (column multipliers ``s_j`` follow the symmetric formula using ``(P' r)_j`` and ``(N' r^{-1})_j``),
- multiplying ``P`` by ``r_i s_j > 0`` and ``N`` by ``(r_i s_j)^{-1} > 0`` preserves the sign of every positive, negative, and zero entry identically.

When repairing an `IOData` table, `io_balance` holds published gross output ``x``, final demand ``Y``, and value added ``V`` fixed and balances intermediate flows ``Z`` against the implied margins [miller_blair_2009](@cite):

```math
u = x - Y\mathbf{1}, \qquad v = x - V'\mathbf{1}
```

where:
- ``u`` is the vector of target intermediate sales by supplying sector,
- ``v`` is the vector of target intermediate purchases by using sector.

## Empirical Usage

### Sign and Zero Preservation on BEA Private Inventories

In the 2017 US BEA accounts, column 3 (`"Change in Private Inventories"`) contains six negative inventory drawdowns (`Agriculture`, `Mining`, `Utilities`, `Transportation`, `Information`, and `Finance & Real Estate`) and two structural zeros (`Construction` and `Education & Health`). Checking `res_gras.X` directly confirms that GRAS converges cleanly in roughly 25 iterations while preserving every positive sign, negative drawdown sign, structural zero, and 2022 margin constraint:

```@example io_ras
@assert res_gras.converged
@assert all(sign.(res_gras.X) .== sign.(M17_signed))
@assert isapprox(vec(sum(res_gras.X; dims=2)), u_signed22; rtol=1e-7)
@assert isapprox(vec(sum(res_gras.X; dims=1)), v_signed22; rtol=1e-7)
report(res_gras)
```

Notice that passing `M17_signed` to classical `ras` fails immediately with an `ArgumentError` directing callers to `gras`, because biproportional scaling on signed matrices cannot maintain negative inventory drawdowns.

### Repairing Vintage-Mismatch Input-Output Tables

Once `io_balance(io_vintage; method=:ras, tol=1e-7)` updates the stale 2017 intermediate flows to match published 2022 margins, all attached EPA and BLS extensions remain intact and downstream Leontief modeling executes cleanly with `check = true`:

```@example io_ras
lm_fixed = leontief(io_fixed)
report(lm_fixed)
```

### Generalized Balancing Inside `io_balance`

Passing `method = :gras` to `io_balance` dispatches the balancing step through `gras` while preserving labels, metadata, and satellite extensions. When `io.Z >= 0` as in the BEA intermediate block, GRAS reduces to a reparameterization of classical RAS and matches the same margin-balanced table:

```@example io_ras
io_fixed_gras = io_balance(io_vintage; method=:gras, tol=1e-7)
@assert isapprox(io_fixed_gras.Z, io_fixed.Z; rtol=1e-6)
report(io_fixed_gras)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `tol` | `Union{Nothing,Real}` | `nothing` | Margin convergence tolerance in `ras`/`gras` (`1e-10` for `Float64`, `default_abstol(T)` otherwise; `io_balance` defaults directly to `1e-10` for `Float64` scaled by `64 * eps(T) * scale`). |
| `max_iter` | `Integer` | `1000` | Maximum alternating row/column scaling iterations in `ras`, `gras`, and `io_balance`. |
| `method` | `Symbol` | `:ras` | Balancing algorithm in `io_balance`: `:ras` (non-negative `Z`) or `:gras` (sign-preserving). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `RASResult{T}` | `X::Matrix{T}`, `r::Vector{T}`, `s::Vector{T}`, `iterations::Int`, `converged::Bool`, `method::Symbol`, `residual_u::Vector{T}`, `residual_v::Vector{T}` | `report`, `plot_result`, `save_model` |
| `IOData{T}` (`io_balance`) | Balanced `Z`, preserved `Y`, `va`, `x`, labels, `extensions`, and `meta` (`check = true`) | `report`, `leontief`, `ghosh`, `Tables.jl`, `save_model` |

## Methodology

### Biproportional Fixed-Point Convergence

For any nonnegative prior whose sparsity pattern supports a positive feasible flow, alternating RAS scaling converges linearly to the unique Kullback–Leibler projection [bacharach1970](@cite). For signed priors, GRAS uses the cancellation-free positive quadratic root computed via `hypot(t, 2 * sqrt(p * n))` (evaluating ``(t + d)/(2p)`` for ``t \ge 0`` and ``(2n)/(-t + d)`` for ``t < 0``) whenever ``p > 0``, and the exact pure-negative limit ``r = -n / t`` when ``p = 0, n > 0, t < 0`` [temurshoev_miller_bouwmeester2013](@cite). Because US BEA flows are denominated in million USD (totals near ``5 \times 10^6``), choosing `tol = 1e-7` matches double-precision rounding cleanly inside 30 iterations.

In `io_balance`, minor floating-point discrepancies between ``\sum u`` and ``\sum v`` (up to ``10^{-4}`` relative) arising from published rounding are reconciled by midpoint rescaling before invoking `ras` or `gras`, and every attached `IOExtension` is preserved on the balanced output.

### Error Diagnostics

- `ras` and `gras` throw `ArgumentError` if `max_iter < 1`, `length(u) != size(A0, 1)`, `length(v) != size(A0, 2)`, or `abs(sum(u) - sum(v))` exceeds tolerance.
- `ras` throws `ArgumentError` if `A0`, `u`, or `v` contains negative values (directing callers to `gras`), or if a nonzero target margin faces a zero-sum row or column.
- `gras` throws `ArgumentError` on infeasible pure-negative rows/columns with non-negative target margins, negative targets with pure-positive mass, or zero-mass rows/columns with nonzero targets.
- `io_balance` throws `ArgumentError` if `method` is neither `:ras` nor `:gras`, or if `abs(sum(u) - sum(v))` exceeds `1e-4 * max(1, |sum(u)|, |sum(v)|)`. If balancing does not converge within `max_iter`, `ras`, `gras`, and `io_balance` emit a non-convergence `@warn`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Official Input-Output Databases](@ref official_io_databases), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
