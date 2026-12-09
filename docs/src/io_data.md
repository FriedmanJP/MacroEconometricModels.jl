# [Official IO Data Parsers & Balancing](@id io_data)

Reproducible input-output workflows separate archive acquisition and cryptographic verification from format parsing, biproportional matrix balancing, and table aggregation. This page covers the MRIO source registry and offline-injectable downloaders (`list_io_sources`, `download_io`, `download_icio`, `download_wiod`, `download_exiobase3`, `download_gloria`, `io_file_digest`), typed source and file-format parsers (`parse_io`, `parse_icio`, `parse_wiod`), RAS and sign-preserving GRAS balancing (`ras`, `gras`, `io_balance`), and region/sector aggregation (`io_aggregate`).

```@setup io_data
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(202604)

work_dir = mktempdir()

# Synthetic OECD ICIO CSV fixture (2 countries × 2 sectors, balanced)
icio_csv = joinpath(work_dir, "ICIO2023_2020.csv")
write(icio_csv, """
,USA_S1,USA_S2,CHN_S1,CHN_S2,USA_HFCE,CHN_HFCE,OUT
USA_S1,10,5,1,0,20,2,38
USA_S2,3,15,0,1,25,1,45
CHN_S1,1,1,12,4,2,28,48
CHN_S2,0,0,3,10,1,22,36
VA,24,24,32,21,0,0,101
OUT,38,45,48,36,48,53,268
""")

# Synthetic ICIO fixture with CN1/CN2 sub-national processing blocks
icio_cnmx = joinpath(work_dir, "ICIO2023_cnmx_2020.csv")
write(icio_cnmx, """
,USA_S1,CN1_S1,CN2_S1,USA_HFCE,CN1_HFCE,CN2_HFCE,OUT
USA_S1,10,2,1,20,3,1,37
CN1_S1,1,8,2,2,14,1,28
CN2_S1,0,1,6,1,2,13,23
VA,26,17,14,0,0,0,57
OUT,37,28,23,23,19,15,145
""")

# Generic rectangular [Z Y] CSV fixture (Miller & Blair 2-sector block)
generic_csv = joinpath(work_dir, "generic_2sec.csv")
write(generic_csv, "150.0,500.0,350.0\n200.0,100.0,1700.0\n")

# Perturbed (unbalanced) IOData table for io_balance demonstration
io_ref = load_example(:wiot)
Z_dirty = io_ref.Z .* (1.0 .+ 0.08 .* randn(rng, 2, 2))
io_dirty = IOData(Z_dirty, io_ref.Y, io_ref.x;
                  va=copy(io_ref.va), sectors=io_ref.sectors,
                  regions=io_ref.regions, fd_cats=io_ref.fd_cats,
                  va_cats=io_ref.va_cats, check=false)
```

## Syntax

```julia
# Source registry, downloaders (fetch-only), and SHA-256 digest
tbl  = list_io_sources()
meta = download_io(source::Symbol, folder; years=nothing, overwrite=false,
                   version=nothing, kwargs...)
meta = download_icio(folder; version="v2023", years=nothing, overwrite=false,
                     fetch=fetch_file, verify=true)
meta = download_wiod(folder; years=nothing, overwrite=false,
                     fetch=fetch_file, fetch_text=fetch_text, verify=true)
meta = download_exiobase3(folder; years=nothing, system=:pxp, overwrite=false,
                          fetch=fetch_file, fetch_text=fetch_text, verify=true)
meta = download_gloria(folder; years=nothing, overwrite=false,
                       fetch=fetch_file, verify=true)
hex  = io_file_digest(path)

# Typed source recipes and format-dispatched parsers
io   = parse_io(path; source=:generic, year=nothing, kwargs...)
io   = parse_icio(path; year=nothing, member="", aggregate_cn_mx=true,
                  check=false, unit="Million USD")
io   = parse_wiod(path; year=nothing, sheet=1, last_interind_code="c35",
                  check=false, names=:isic)

# Matrix balancing (RAS / sign-preserving GRAS) and aggregation
res  = ras(A0, u, v; tol=nothing, max_iter=1000)
res  = gras(A0, u, v; tol=nothing, max_iter=1000)
io_b = io_balance(io; method=:ras, tol=1e-10, max_iter=1000)
io_a = io_aggregate(io; region_map=nothing, sector_map=nothing)
```

## Quick Start

Inspect the built-in MRIO download registry:

```@example io_data
list_io_sources()
```

Parse a labeled OECD ICIO CSV table via `parse_io(...; source=:icio)` and summarize the resulting `IOData` container:

```@example io_data
io_icio = parse_io(icio_csv; source=:icio, check=true)
report(io_icio)
```

Repair an unbalanced `IOData` table using biproportional RAS scaling (`io_balance`):

```@example io_data
io_fixed = io_balance(io_dirty; method=:ras)
(row_err = maximum(abs, vec(sum(io_fixed.Z; dims=2)) .+ vec(sum(io_fixed.Y; dims=2)) .- io_fixed.x),
 col_err = maximum(abs, vec(sum(io_fixed.Z; dims=1)) .+ vec(sum(io_fixed.va; dims=1)) .- io_fixed.x))
```

## Specification & Usage

### Source Registry, Injectable Downloaders, and Integrity Verification

`list_io_sources` catalogues the four automated, credential-free MRIO sources (`:icio`, `:wiod`, `:exiobase3`, `:gloria`). Downloaders only **fetch** raw archives via Julia's `Downloads` standard library (sending an honest package `User-Agent`), record every fetched `url => filename` pair and timestamp inside an `IOMetadata` audit log, and skip existing files unless `overwrite = true`. Both `fetch` and `fetch_text` are injectable function keywords so unit tests, offline mirrors, and reproducible pipelines run with zero network access.

Every fetched file is checked against `MacroEconometricModels.IO_CHECKSUMS` (a `Dict{String,String}` keyed by exact download URL) whenever `verify = true`: a matching SHA-256 hex digest passes silently, a mismatch throws `DataValidationError`, and an unregistered URL emits a warning. Use `io_file_digest` to compute the SHA-256 hash of a verified archive:

```@example io_data
dl_dir = joinpath(work_dir, "dl")
stub_fetch(url, dest; kwargs...) = (mkpath(dirname(dest)); write(dest, "local-archive-bytes"); dest)

meta_mock = download_io(:icio, dl_dir; version="v2016", years=[2000],
                        fetch=stub_fetch, verify=false)
saved_file = joinpath(dl_dir, meta_mock.files[1].second)
digest = io_file_digest(saved_file)
url_2000 = meta_mock.files[1].first

verified_files = try
    MacroEconometricModels.IO_CHECKSUMS[url_2000] = digest
    download_icio(dl_dir; version="v2016", years=[2000],
                  fetch=stub_fetch, verify=true).files
finally
    delete!(MacroEconometricModels.IO_CHECKSUMS, url_2000)
end

(source = meta_mock.source, version = meta_mock.version,
 digest_prefix = digest[1:16], verified = verified_files)
```

For scraping sources (`:wiod` and `:exiobase3`), pass both `fetch` and `fetch_text` to test or mirror HTML release indices locally without external HTTP traffic.

### Typed Format Dispatch and Official Source Recipes

`parse_io` routes first by `source` (`:icio` calls `parse_icio`; `:wiod` calls `parse_wiod`) and otherwise dispatches on file extension:

| Route | Formats | Dependency | Layout & Capabilities |
|---|---|---|---|
| `source = :icio` (`parse_icio`) | `.csv`, `.zip`, directory | Core CSV; `ZipFile` for `.zip` | Labeled `REGION_SECTOR` MRIO; drops `OUT`/`TOTAL`; collapses `CN*`/`MX*` blocks (and destination FD columns) when `aggregate_cn_mx = true` |
| `source = :wiod` (`parse_wiod`) | `.xlsx`, `.xls`, directory | `XLSX` extension | WIOD 2013 four-row/four-column header layout; normalizes `ROM` to `ROU`; skips totals `r60`/`r69`; selects `:isic`, `:full`, or `:c_codes` |
| `source = :generic` (`.csv`, `.tsv`, `.txt`) | Delimited text | Core (`DelimitedFiles`) | Rectangular `[Z Y]` numeric block (`n_sectors` required, `n_fd` columns); derives single VA row from column balance |
| `source = :generic` (`.zip`) | Compressed delimited | `ZipFile` extension | Reads selected `member` with a 1 GB `max_uncompressed` zip-bomb guard into `[Z Y]` block |
| `source = :generic` (`.xlsx`, `.xls`) | Spreadsheet workbook | `XLSX` extension | Reads `sheet` used range into `[Z Y]` block with non-numeric cells coalesced to zero |

Because the generic CSV, TSV, ZIP, and XLSX entry points accept any rectangular `[Z Y]` table, external releases exported from EXIOBASE 3, GLORIA, FIGARO, ADB MRIO, Eora, BEA, or Eurostat can be ingested directly with `parse_io` and augmented with `IOData` labels and `add_extension!` satellite accounts.

```@example io_data
io_gen  = parse_io(generic_csv; n_sectors=2, n_fd=1,
                   sectors=["Agriculture", "Manufacturing"])
io_cn   = parse_icio(icio_cnmx; year=2020, aggregate_cn_mx=true, check=false)
io_cn_r = parse_icio(icio_cnmx; year=2020, aggregate_cn_mx=false, check=false)
ed_cn   = export_decomposition(io_cn, "USA")
(generic_x = io_gen.x,
 merged_regions = io_cn.regions,
 raw_regions = io_cn_r.regions,
 merged_fd_cats = io_cn.fd_cats,
 usa_final_dva_T1 = round(ed_cn.terms[1]; digits=3))
```

Notice that `aggregate_cn_mx = true` merges both industry blocks (`CN1`/`CN2` into `CHN`) and their destination final-demand columns (`CHN_HFCE`), keeping `Y` destination-blocked so downstream KWW final-export terms (`terms[1]`) remain accurately identified.

### Biproportional Matrix Balancing (RAS and GRAS)

Updating a prior intermediate matrix ``A_0`` to match new row totals ``u`` and column totals ``v`` (``\sum_i u_i = \sum_j v_j``) is handled by classical RAS for non-negative matrices [bacharach1970](@cite) and by sign-preserving Generalized RAS (GRAS) when negative entries (inventory drawdowns or net subsidies) appear [junius_oosterhaven2003](@cite), [lenzen_wood_gallego2007](@cite), [temurshoev_miller_bouwmeester2013](@cite):

```math
\text{RAS:}\quad X = \hat{r}\, A_0\, \hat{s}, \qquad \text{GRAS:}\quad A_0 = P - N, \quad X = \hat{r}\,P\,\hat{s} - \hat{r}^{-1}\,N\,\hat{s}^{-1}, \quad r_i = \frac{u_i + \sqrt{u_i^2 + 4 p_i n_i}}{2 p_i}
```

where:
- ``P = \max(A_0, 0)`` and ``N = \max(-A_0, 0)`` partition the prior into disjoint non-negative and absolute negative parts,
- ``r > 0`` and ``s > 0`` are row and column multipliers updated alternately until residuals fall below `tol`,
- ``p_i = (P s)_i`` and ``n_i = (N s^{-1})_i`` are the current row positive and negative masses (column multipliers ``s_j`` obey the symmetric formula).

For an `IOData` table whose intermediate block ``Z`` violates accounting identities, `io_balance` holds published ``x``, ``Y``, and ``V`` fixed and balances ``Z`` against the implied intermediate margins:

```math
u = x - Y\mathbf{1}, \qquad v = x - V'\mathbf{1}
```

where:
- ``u`` is the target vector of row sums (total intermediate sales by sector),
- ``v`` is the target vector of column sums (total intermediate purchases by sector).

```@example io_data
A_signed = [12.0 -2.0 5.0; 4.0 10.0 0.0; 3.0 1.0 9.0]
u_tgt = [18.0, 15.0, 14.0]
v_tgt = [20.0, 11.0, 16.0]
res_gras = gras(A_signed, u_tgt, v_tgt)
report(res_gras)
```

```@example io_data
res_ras = ras(io_dirty.Z,
              io_dirty.x .- vec(sum(io_dirty.Y; dims=2)),
              io_dirty.x .- vec(sum(io_dirty.va; dims=1)))
(ras_converged = res_ras.converged,
 gras_sign_preserved = (res_gras.X[1, 2] < 0),
 gras_zero_preserved = (res_gras.X[2, 3] == 0.0),
 max_gras_err = round(max(maximum(abs, res_gras.residual_u),
                          maximum(abs, res_gras.residual_v)); digits=12))
```

GRAS converges cleanly while keeping the negative cell `(1, 2)` strictly negative and the structural zero `(2, 3)` identically zero.

### Region and Sector Aggregation

`io_aggregate` sums flows across regions and sector types on any balanced `IOData` table, re-blocking destination final demand when regions collapse and carrying all attached satellite extensions along:

```@example io_data
io_agg = io_aggregate(io_icio; sector_map=Dict("USA_S1" => "All", "USA_S2" => "All"))
report(io_agg)
```

```@example io_data
(orig_dim = size(io_icio.Z), agg_dim = size(io_agg.Z),
 output_conserved = isapprox(sum(io_icio.x), sum(io_agg.x); atol=1e-12))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `source` | `Symbol` | `:generic` | Parser route in `parse_io`: `:icio`, `:wiod`, or `:generic` (extension dispatch). |
| `year` | `Union{Int,Nothing}` | `nothing` | Table year metadata and directory/member selector for `parse_io`, `parse_icio`, and `parse_wiod`. |
| `years` | `Union{AbstractVector,Nothing}` | `nothing` | Year filter for `download_io` and per-source downloaders (`nothing` fetches all available years). |
| `version` | `AbstractString` | `"v2023"` | OECD ICIO release in `download_icio` (`"v2016"`, `"v2018"`, `"v2021"`, `"v2023"`). |
| `overwrite` | `Bool` | `false` | Re-download files that already exist on disk in `download_io` / `fetch_file`. |
| `verify` | `Bool` | `true` | Verify downloaded archive SHA-256 digests against `IO_CHECKSUMS`. |
| `system` | `Symbol` | `:pxp` | EXIOBASE 3 accounting system in `download_exiobase3`: `:pxp` (product-by-product) or `:ixi` (industry-by-industry). |
| `member` | `AbstractString` | `""` | Archive member filename inside `.zip` files (`""` auto-selects by `year` or first CSV). |
| `aggregate_cn_mx` | `Bool` | `true` | Collapse OECD ICIO `CN*`/`MX*` sub-national blocks and destination FD columns into `CHN`/`MEX`. |
| `unit` | `AbstractString` | `"Million USD"` | Stored monetary unit string in `parse_icio`. |
| `sheet` | `Union{Integer,AbstractString}` | `1` | Worksheet index or name in `parse_wiod` and generic `.xlsx` parsing. |
| `last_interind_code` | `AbstractString` | `"c35"` | Final interindustry c-code marker in `parse_wiod` (`"c35"` for official 35-sector WIOTs). |
| `names` | `Symbol` | `:isic` | Sector naming mode in `parse_wiod`: `:isic`, `:full`, or `:c_codes`. |
| `n_sectors` | `Int` | — | Number of intermediate sectors (required for generic CSV/TSV; defaults to `0` = all rows for ZIP/XLSX). |
| `n_fd` | `Int` | `1` | Number of final-demand columns following `Z` in generic delimited/ZIP/XLSX parsing. |
| `delim` | `AbstractChar` | `','` | Field delimiter for generic delimited/ZIP parsing (e.g. `'\t'` for `.tsv`). |
| `max_uncompressed` | `Integer` | `1_000_000_000` (1 GB) | Declared uncompressed byte ceiling enforced by the `ZipFile` extension zip-bomb guard. |
| `method` | `Symbol` | `:ras` | Balancing algorithm in `io_balance`: `:ras` (non-negative `Z`) or `:gras` (sign-preserving). |
| `tol` | `Union{Nothing,Real}` | `nothing` | Margin/multiplier convergence tolerance (`1e-10` for `Float64`; `default_abstol(T)` otherwise). |
| `max_iter` | `Integer` | `1000` | Maximum outer iterations for `ras`, `gras`, and `io_balance`. |
| `check` | `Bool` | `false` | Validate accounting identities on parsed tables in `parse_icio` / `parse_wiod` (`false` by default because raw published tables often have rounding discrepancies). |
| `region_map` | `Union{AbstractDict,Nothing}` | `nothing` | Region collapse map (`old => new`) in `io_aggregate`. |
| `sector_map` | `Union{AbstractDict,Nothing}` | `nothing` | Sector-type collapse map (`old => new`) in `io_aggregate`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `IOSourceTable` | `rows` | `show` (tabular registry summary) |
| `IOMetadata` | `source`, `version`, `history`, `files` | Embedded in `IOData.meta` |
| `IOData{T}` | `Z`, `Y`, `va`, `x`, `sectors`, `regions`, `fd_cats`, `va_cats`, `extensions`, `unit`, `year`, `source`, `meta` | `report`, `nsectors`, `nregions`, `labels`, `Tables.jl`, `save_model` |
| `RASResult{T}` | `X`, `r`, `s`, `iterations`, `converged`, `method`, `residual_u`, `residual_v` | `report`, `plot_result`, `save_model` |

## Methods & Formulas

- **Zero-`[weakdeps]` core transport and parsing**: HTTP transport uses Julia's `Downloads` stdlib, SHA-256 verification uses `SHA`, and delimited parsing uses `DelimitedFiles` with zero external dependencies. Loading optional `ZipFile` or `XLSX` packages activates the corresponding package extensions automatically for `.zip` and `.xlsx` archives; calling `.zip` or `.xlsx` paths without those packages loaded raises an actionable `ArgumentError`.
- **Entropy minimization and margin feasibility**: Classical RAS minimizes the Kullback–Leibler information divergence ``\sum_{i,j} X_{ij}\log(X_{ij}/A_{0,ij})`` subject to row and column sum constraints [bacharach1970](@cite), while GRAS extends this minimum-information update to signed priors using the corrected closed-form quadratic root of [lenzen_wood_gallego2007](@cite) and [temurshoev_miller_bouwmeester2013](@cite). In `io_balance`, tiny floating-point discrepancies between ``\sum u`` and ``\sum v`` (``\le 10^{-4}`` relative) are equalized by a midpoint rescaling before balancing; larger discrepancies throw an `ArgumentError`.
- **Cross-platform filenames and zip safety**: `_url_filename` strips query strings (such as `?dl=0` on GLORIA URLs) so saved archive paths remain valid on POSIX and Windows filesystems, while the `ZipFile` extension refuses members declaring more than `max_uncompressed` bytes.
- **Typed error diagnostics**: `DataValidationError` is thrown on SHA-256 checksum mismatch against `IO_CHECKSUMS` or when a zip member exceeds `max_uncompressed`. `ArgumentError` is thrown on unknown download sources or ICIO versions, missing optional `ZipFile`/`XLSX` extensions, unsupported file extensions, mismatched margin totals (`sum(u) != sum(v)`), negative entries passed to `ras`, or infeasible zero-mass margins.

## References

- Bacharach, M. (1970): [bacharach1970](@cite)
- Junius, T., & Oosterhaven, J. (2003): [junius_oosterhaven2003](@cite)
- Lenzen, M., Wood, R., & Gallego, B. (2007): [lenzen_wood_gallego2007](@cite)
- Miller, R. E., & Blair, P. D. (2009): [miller_blair_2009](@cite)
- Temurshoev, U., Miller, R. E., & Bouwmeester, M. C. (2013): [temurshoev_miller_bouwmeester2013](@cite)

**See also:** [Classical, Regional & Environmental Input-Output](@ref io_classical_env), [Multi-Regional Input-Output & GVC Accounting](@ref io_mrio), [Production Networks & Nonlinear Aggregation](@ref io_baqaee_farhi), [Data Containers](@ref data_containers), [Serialization & Reproducibility](@ref serialization_repro), [API Reference](@ref api_page).
