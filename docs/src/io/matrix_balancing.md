# [Biproportional Matrix Balancing](@id matrix_balancing)

Biproportional scaling updates historical input-output transaction matrices to match newly published sectoral row and column margins while minimizing information distortion relative to the prior structure [bacharach1970](@cite), [junius_oosterhaven2003](@cite). This page documents classical non-negative RAS (`ras`), sign-preserving Generalized RAS (`gras`), the `RASResult` container, and accounting repair of unbalanced `IOData` tables (`io_balance`).

```@setup io_ras
using MacroEconometricModels, DataFrames, LinearAlgebra, Random
rng = Xoshiro(202612)

# Unbalanced IOData table created by perturbing intermediate flows of the benchmark table
io_ref = load_example(:wiot)
Z_dirty = io_ref.Z .* [1.07 0.94;
                       0.92 1.09]
io_dirty = IOData(Z_dirty, io_ref.Y, io_ref.x;
                  va=copy(io_ref.va), sectors=io_ref.sectors,
                  regions=io_ref.regions, fd_cats=io_ref.fd_cats,
                  va_cats=io_ref.va_cats, unit=io_ref.unit, check=false)

# Signed national-accounts flow matrix with a negative inventory cell and structural zero
A_signed = [12.0 -2.0 5.0;
             4.0 10.0 0.0;
             3.0  1.0 9.0]
u_tgt = [18.0, 15.0, 14.0]
v_tgt = [20.0, 11.0, 16.0]
```

## Syntax

```julia
# Classical non-negative biproportional scaling (Bacharach / Stone)
res  = ras(A0, u, v; tol=nothing, max_iter=1000)

# Sign-preserving generalized RAS for matrices with negative entries
res  = gras(A0, u, v; tol=nothing, max_iter=1000)

# Repair intermediate flows of an unbalanced IOData table
io_b = io_balance(io; method=:ras, tol=1e-10, max_iter=1000)
```

## Quick Start

Balance a non-negative intermediate flow matrix to match new target row totals `u` and column totals `v` with classical `ras`:

```@example io_ras
u_ref = io_dirty.x .- vec(sum(io_dirty.Y; dims=2))
v_ref = io_dirty.x .- vec(sum(io_dirty.va; dims=1))
res_ras = ras(io_dirty.Z, u_ref, v_ref)
report(res_ras)
```

Balance a signed transaction matrix containing negative cells and structural zeros with `gras`:

```@example io_ras
res_gras = gras(A_signed, u_tgt, v_tgt)
report(res_gras)
```

Repair an unbalanced `IOData` container in place of manual margin extraction using `io_balance`:

```@example io_ras
io_fixed = io_balance(io_dirty; method=:ras)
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

When the prior matrix ``A_0`` contains negative entries (such as inventory drawdowns or net production subsidies), **Generalized RAS (GRAS)** decomposes ``A_0 = P - N`` into elementwise disjoint nonnegative positive and negative parts and solves the sign-preserving minimum-information problem using the corrected closed-form quadratic root of [lenzen_wood_gallego2007](@citet) and [temurshoev_miller_bouwmeester2013](@citet) [junius_oosterhaven2003](@cite):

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

### Sign Preservation and Zero Preservation in GRAS

Inspecting the balanced matrix `res_gras.X` alongside target margins verifies that cell `(1, 2)` remains strictly negative, the structural zero `(2, 3)` remains exactly zero, and both row and column sums match `u_tgt` and `v_tgt` to machine tolerance:

```@example io_ras
DataFrame(Row = ["Row 1", "Row 2", "Row 3"],
          Col1 = round.(res_gras.X[:, 1]; digits=4),
          Col2 = round.(res_gras.X[:, 2]; digits=4),
          Col3 = round.(res_gras.X[:, 3]; digits=4),
          RowSum = round.(vec(sum(res_gras.X; dims=2)); digits=4),
          Target_u = u_tgt)
```

### Repairing Unbalanced Input-Output Tables

After `io_balance(io_dirty; method=:ras)` adjusts `Z` to satisfy the accounting identities implied by `io_dirty.x`, `io_dirty.Y`, and `io_dirty.va`, downstream Leontief and multiplier workflows execute seamlessly with `check = true`:

```@example io_ras
lm_fixed = leontief(io_fixed)
report(lm_fixed)
```

### Balancing Signed Input-Output Tables

Passing `method = :gras` to `io_balance` repairs tables whose intermediate matrix `Z` contains negative flows while copying all labels, metadata, and satellite extensions onto the newly validated `IOData` container:

```@example io_ras
io_fixed_gras = io_balance(io_dirty; method=:gras)
report(io_fixed_gras)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `tol` | `Union{Nothing,Real}` | `nothing` | Margin/multiplier convergence tolerance in `ras`/`gras` (`1e-10` for `Float64`; `default_abstol(T)` otherwise). |
| `max_iter` | `Integer` | `1000` | Maximum alternating row/column scaling iterations in `ras`, `gras`, and `io_balance`. |
| `method` | `Symbol` | `:ras` | Balancing algorithm in `io_balance`: `:ras` (non-negative `Z`) or `:gras` (sign-preserving). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `RASResult{T}` | `X::Matrix{T}`, `r::Vector{T}`, `s::Vector{T}`, `iterations::Int`, `converged::Bool`, `method::Symbol`, `residual_u::Vector{T}`, `residual_v::Vector{T}` | `report`, `plot_result`, `save_model` |
| `IOData{T}` (`io_balance`) | Balanced `Z`, preserved `Y`, `va`, `x`, labels, `extensions`, and `meta` (`check = true`) | `report`, `leontief`, `ghosh`, `Tables.jl`, `save_model` |

## Methodology

### Biproportional Fixed-Point Convergence

For any nonnegative prior whose sparsity pattern supports a positive feasible flow, alternating RAS scaling converges linearly to the unique Kullback–Leibler projection [bacharach1970](@cite). For signed priors, GRAS uses the strictly positive quadratic root ``r_i = (u_i + \sqrt{u_i^2 + 4 p_i n_i}) / (2 p_i)`` whenever ``p_i > 0`` and the exact negative-mass limit ``r_i = -n_i / u_i`` when ``p_i = 0, n_i > 0, u_i < 0`` [temurshoev_miller_bouwmeester2013](@cite). Both `ras` and `gras` treat an already-balanced matrix as a fixed point.

In `io_balance`, minor floating-point discrepancies between ``\sum u`` and ``\sum v`` (up to ``10^{-4}`` relative) arising from published rounding are reconciled by midpoint rescaling before invoking `ras` or `gras`, and every attached `IOExtension` is preserved on the balanced output.

### Error Diagnostics

- `ras` and `gras` throw `ArgumentError` if `length(u) != size(A0, 1)`, `length(v) != size(A0, 2)`, or `abs(sum(u) - sum(v))` exceeds tolerance.
- `ras` throws `ArgumentError` if `A0`, `u`, or `v` contains negative values (directing callers to `gras`), or if a nonzero target margin faces a zero-sum row or column.
- `gras` throws `ArgumentError` on infeasible pure-negative rows/columns with non-negative target margins or zero-mass rows/columns with nonzero targets.
- `io_balance` throws `ArgumentError` if `method` is neither `:ras` nor `:gras`, or if `abs(sum(u) - sum(v))` exceeds `1e-4 * max(1, |sum(u)|, |sum(v)|)`. If balancing does not converge within `max_iter`, `io_balance` emits a non-convergence `@warn`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Official Input-Output Databases](@ref official_io_databases), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Input-Output Analysis API](@ref api_io).
