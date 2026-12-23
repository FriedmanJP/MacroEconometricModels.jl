# [Official Input-Output Databases](@id official_io_databases)

Reproducible empirical input-output pipelines separate raw archive acquisition and cryptographic verification from structured table parsing [miller_blair_2009](@cite). This page documents the built-in MRIO source registry (`list_io_sources`, `IOSourceTable`), offline-injectable archive downloaders for four credential-free databases (`download_io`, `download_icio`, `download_wiod`, `download_exiobase3`, `download_gloria`, `IOMetadata`), SHA-256 digest verification (`io_file_digest`, `IO_CHECKSUMS`), and built-in table parsers for OECD ICIO, WIOD, and generic delimited or spreadsheet tables (`parse_io`, `parse_icio`, `parse_wiod`). For offline empirical work without external downloads, the package bundles both `:wiod_mrio` (2009 WIOD 5-region × 6-sector MRIO, CC-BY-4.0) [timmer_etal2015](@cite) and `:bea_io` (US BEA 15-sector accounts for 2017 and 2022, Public Domain) [bea_io2024](@cite).

## Syntax

```julia
# MRIO source registry, fetch-only downloaders, and SHA-256 verification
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

# Source-aware and extension-dispatched table parsers
io   = parse_io(path; source=:generic, year=nothing, kwargs...)
io   = parse_icio(path; year=nothing, member="", aggregate_cn_mx=true,
                  check=false, unit="Million USD")
io   = parse_wiod(path; year=nothing, sheet=1, last_interind_code="c35",
                  check=false, names=:isic)
```

## Quick Start

Inspect the four credential-free MRIO databases registered in the package:

```@example io_db
using MacroEconometricModels

report(list_io_sources())
```

Parse the full 30-industry OECD-ICIO-formatted WIOD table via `parse_io(...; source=:icio, check=true)` and verify its recovered dimensions and balance:

```@example io_db
mrio = load_example(:wiod_mrio)
function write_icio_csv(path, io_tbl, fd_labels)
    n = length(io_tbl.x)
    x_tot = sum(io_tbl.x)
    open(path, "w") do f
        write(f, "," * join(vcat(io_tbl.sectors, fd_labels, ["OUT"]), ","), '\n')
        for i in 1:n
            vals = vcat(io_tbl.Z[i, :], io_tbl.Y[i, :], [io_tbl.x[i]])
            write(f, io_tbl.sectors[i] * "," * join(vals, ","), '\n')
        end
        n_fd = size(io_tbl.Y, 2)
        for k in 1:size(io_tbl.va, 1)
            vrow = io_tbl.va[k, :]
            write(f, "VALU_" * io_tbl.va_cats[k] * "," *
                     join(vcat(vrow, zeros(n_fd), [sum(vrow)]), ","), '\n')
        end
        out_cols = vcat(io_tbl.x, vec(sum(io_tbl.Y; dims=1)), [x_tot])
        write(f, "OUT," * join(out_cols, ","), '\n')
    end
    return path
end
fd_map = c -> replace(replace(replace(c, "_Consumption" => "_HFCE"),
                              "_Government" => "_GGFC"),
                      "_Investment" => "_GFCF")
io_icio = mktempdir() do work_dir
    icio_csv = write_icio_csv(joinpath(work_dir, "ICIO2023_2009.csv"),
                              mrio, fd_map.(mrio.fd_cats))
    parse_io(icio_csv; source=:icio, check=true)
end
report(io_icio)
```

Parse the generic rectangular 15-sector US BEA 2022 `[Z Y]` CSV file into an `IOData` container:

```@example io_db
bea = load_example(:bea_io)
io_bea = mktempdir() do work_dir
    bea_csv = joinpath(work_dir, "bea_2022_block.csv")
    open(bea_csv, "w") do f
        M = hcat(bea.Z, bea.Y)
        for r in 1:size(M, 1)
            write(f, join(M[r, :], ","), '\n')
        end
    end
    parse_io(bea_csv; n_sectors=15, n_fd=6, sectors=bea.sectors,
             source=:generic, year=2022)
end
report(io_bea)
```

## Model Specification

Official MRIO databases ship as heterogeneous flat tables combining intermediate deliveries ``Z``, final-demand destination columns ``Y``, primary value-added rows ``V``, and summary margin rows or columns (`OUT`, `TOTAL`, `r60`, `r69`). Each source parser extracts the square ``n \times n`` inter-industry block and aligns it to the package's column-oriented balance convention [miller_blair_2009](@cite):

```math
M_{\text{raw}} \longmapsto \bigl(Z \in \mathbb{R}^{n \times n},\; Y \in \mathbb{R}^{n \times n_{\text{fd}}},\; V \in \mathbb{R}^{n_{\text{va}} \times n}\bigr), \qquad h(f) = \operatorname{SHA256}(\text{bytes}(f)) \in \{0, 1\}^{256}
```

where:
- ``M_{\text{raw}}`` is the raw delimited CSV, compressed ZIP member, or spreadsheet worksheet matrix with publisher total rows and columns stripped,
- ``(Z, Y, V)`` are stored in column orientation (`Z[i, j]` equals sales from industry ``i`` to industry ``j``) inside `IOData`,
- ``h(f)`` (`io_file_digest`) is the 64-character lowercase hexadecimal SHA-256 checksum compared against `MacroEconometricModels.IO_CHECKSUMS[url]` whenever `verify = true`.

For OECD ICIO tables containing sub-national China (`CN1`, `CN2`) and Mexico (`MX1`, `MX2`) processing-trade splits, `aggregate_cn_mx = true` collapses both producing industry blocks and destination final-demand columns into unified `CHN` and `MEX` blocks so downstream multilateral GVC decompositions preserve exact destination blocking [koopman_wang_wei2014](@cite).

## Empirical Usage

### Injectable Offline Downloaders and SHA-256 Verification

Every downloader separates network transport (`fetch` and `fetch_text`) from URL resolution and checksum auditing so institutional mirrors and offline pipelines run deterministically without external HTTP traffic. Registering the SHA-256 digest of the WIOD-derived ICIO file in `IO_CHECKSUMS` enables strict cryptographic verification under `verify = true`:

```@example io_db
meta_verified = mktempdir() do work_dir
    icio_csv = write_icio_csv(joinpath(work_dir, "ICIO2023_2009.csv"),
                              mrio, fd_map.(mrio.fd_cats))
    dl_dir = joinpath(work_dir, "dl")
    local_fetch(url, dest; kwargs...) = (mkpath(dirname(dest)); write(dest, read(icio_csv)); dest)

    meta_fetch = download_io(:icio, dl_dir; version="v2016", years=[2009],
                             fetch=local_fetch, verify=false)
    saved_file = joinpath(dl_dir, meta_fetch.files[1].second)
    digest = io_file_digest(saved_file)
    url_2009 = meta_fetch.files[1].first

    try
        MacroEconometricModels.IO_CHECKSUMS[url_2009] = digest
        download_icio(dl_dir; version="v2016", years=[2009],
                      fetch=local_fetch, verify=true)
    finally
        delete!(MacroEconometricModels.IO_CHECKSUMS, url_2009)
    end
end
report(meta_verified)
```

### Sub-National OECD ICIO Block Aggregation

Parsing `icio_cnmx` (constructed by proportionally splitting the `CHN` block of `:wiod_mrio` into `CN1` and `CN2` processing blocks at `60%` and `40%` while preserving exact accounting closure) with `aggregate_cn_mx = true` recovers the unified `CHN` industries and destination final-demand columns (`CHN_HFCE`, `CHN_GGFC`, `CHN_GFCF`), enabling immediate Koopman–Wang–Wei export decomposition:

```@example io_db
ed_cn = mktempdir() do work_dir
    sec_2 = Dict("Agriculture" => "Goods", "Mining_Utilities" => "Goods",
                 "Light_Mfg" => "Goods", "Heavy_HiTech_Mfg" => "Goods",
                 "Trade_Transport" => "Services", "Finance_Services" => "Services")
    m3 = io_aggregate(mrio; region_map=Dict("EUR" => "ROW", "JPN" => "ROW"),
                      sector_map=sec_2)
    idx_s = [1, 2, 3, 4, 3, 4, 5, 6]
    w_s   = [1.0, 1.0, 0.6, 0.6, 0.4, 0.4, 1.0, 1.0]
    f_s   = [1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9]
    wf_s  = [1.0, 1.0, 1.0, 0.6, 0.6, 0.6, 0.4, 0.4, 0.4, 1.0, 1.0, 1.0]
    Z_cn  = (w_s .* m3.Z[idx_s, idx_s]) .* w_s'
    Y_cn  = (w_s .* m3.Y[idx_s, f_s]) .* wf_s'
    va_cn = m3.va[:, idx_s] .* w_s'
    secs_cn = ["USA_Goods", "USA_Services", "CN1_Goods", "CN1_Services",
               "CN2_Goods", "CN2_Services", "ROW_Goods", "ROW_Services"]
    fd_cn = ["USA_HFCE", "USA_GGFC", "USA_GFCF", "CN1_HFCE", "CN1_GGFC",
             "CN1_GFCF", "CN2_HFCE", "CN2_GGFC", "CN2_GFCF",
             "ROW_HFCE", "ROW_GGFC", "ROW_GFCF"]
    io_cn_src = IOData(Z_cn, Y_cn, va_cn; sectors=secs_cn,
                       regions=["USA", "CN1", "CN2", "ROW"],
                       fd_cats=fd_cn, va_cats=m3.va_cats, unit=m3.unit, year=2009)
    icio_cnmx = write_icio_csv(joinpath(work_dir, "ICIO2023_cnmx_2009.csv"),
                               io_cn_src, fd_cn)
    io_cn = parse_icio(icio_cnmx; year=2009, aggregate_cn_mx=true, check=true)
    export_decomposition(io_cn, "USA")
end
report(ed_cn)
```

### Format Dispatch Matrix

`download_io` fetches archives for all four registered databases (`:icio`, `:wiod`, `:exiobase3`, and `:gloria`), while `parse_io` provides dedicated source parsers for OECD ICIO (`source = :icio`, invoking `parse_icio`) and WIOD 2013 (`source = :wiod`, invoking `parse_wiod`) and dispatches all other tables on file extension (`source = :generic`). EXIOBASE 3 and GLORIA are currently downloader-only without dedicated built-in parsers; parse extracted numeric blocks via `source = :generic` with explicit `n_sectors` and `n_fd`:

| Route | Formats | Dependency | Layout Capabilities |
|---|---|---|---|
| `source = :icio` (`parse_icio`) | `.csv`, `.zip`, directory | Core CSV; `ZipFile` for `.zip` | Labeled `REGION_SECTOR` MRIO; drops `OUT`/`TOTAL`; collapses `CN*`/`MX*` blocks when `aggregate_cn_mx = true` |
| `source = :wiod` (`parse_wiod`) | `.xlsx`, `.xls`, directory | `XLSX` extension | WIOD 2013 four-row/four-column header layout; normalizes `ROM` to `ROU`; skips totals `r60`/`r69` |
| `source = :generic` (`.csv`, `.tsv`, `.txt`) | Delimited text | Core (`DelimitedFiles`) | Rectangular `[Z Y]` numeric block (`n_sectors`, `n_fd`); derives single value-added row from column balance |
| `source = :generic` (`.zip`) | Compressed delimited | `ZipFile` extension | Reads selected `member` under a 1 GB `max_uncompressed` zip-bomb ceiling |
| `source = :generic` (`.xlsx`, `.xls`) | Spreadsheet workbook | `XLSX` extension | Reads worksheet `sheet` used range into `[Z Y]` block with non-numeric cells coalesced to zero |

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `source` | `Symbol` | `:generic` | Parser route in `parse_io`: `:icio`, `:wiod`, or `:generic` (extension dispatch). |
| `year` | `Union{Int,Nothing}` | `nothing` | Table year metadata and directory/member selector in `parse_io`, `parse_icio`, and `parse_wiod`. |
| `years` | `Union{AbstractVector,Nothing}` | `nothing` | Year filter for `download_io` and per-source downloaders (`nothing` fetches all available years). |
| `version` | `AbstractString` | `"v2023"` | OECD ICIO release in `download_icio` (`"v2016"`, `"v2018"`, `"v2021"`, `"v2023"`). |
| `overwrite` | `Bool` | `false` | Re-download and replace existing files in `folder` when `true`. |
| `verify` | `Bool` | `true` | Verify downloaded archive SHA-256 digests against `IO_CHECKSUMS`. |
| `system` | `Symbol` | `:pxp` | EXIOBASE 3 accounting system in `download_exiobase3`: `:pxp` (product-by-product) or `:ixi` (industry-by-industry). |
| `member` | `AbstractString` | `""` | Archive member filename inside `.zip` files (`""` auto-selects by `year` or first CSV). |
| `aggregate_cn_mx` | `Bool` | `true` | Collapse OECD ICIO `CN*`/`MX*` sub-national blocks and destination final-demand columns into `CHN`/`MEX`. |
| `unit` | `AbstractString` | `"Million USD"` | Monetary unit label recorded on tables returned by `parse_icio`. |
| `sheet` | `Union{Integer,AbstractString}` | `1` | Worksheet index or name in `parse_wiod` and generic `.xlsx` parsing. |
| `last_interind_code` | `AbstractString` | `"c35"` | Final inter-industry c-code marker in `parse_wiod` (`"c35"` for standard 35-sector WIOTs). |
| `names` | `Symbol` | `:isic` | Sector naming mode in `parse_wiod`: `:isic`, `:full`, or `:c_codes`. |
| `n_sectors` | `Int` | `0` | Number of intermediate sectors (`0` infers `size(raw, 1)` for generic `.csv`/`.tsv`/`.txt` parsing). |
| `n_fd` | `Int` | `1` | Number of final-demand columns following `Z` in generic delimited/ZIP/XLSX parsing. |
| `delim` | `AbstractChar` | `','` | Field delimiter for generic delimited parsing (e.g., `'\t'` for `.tsv`). |
| `max_uncompressed` | `Integer` | `1_000_000_000` | Declared uncompressed byte ceiling enforced by the `ZipFile` extension zip-bomb guard. |
| `check` | `Bool` | `false` | Validate row and column accounting identities in `parse_icio` and `parse_wiod` (`false` by default for raw published tables). |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `IOSourceTable` | `rows::Vector{Tuple{Symbol,NamedTuple}}` | `report`, `show` |
| `IOMetadata` | `source::String`, `version::String`, `history::Vector{String}`, `files::Vector{Pair{String,String}}` | `report`, stored in `IOData.meta` |
| `IOData{T}` | `Z::Matrix{T}`, `Y::Matrix{T}`, `va::Matrix{T}`, `x::Vector{T}`, `sectors::Vector{String}`, `regions::Vector{String}`, `fd_cats::Vector{String}`, `va_cats::Vector{String}`, `extensions::Dict{String,IOExtension{T}}`, `unit::String`, `year::Union{Int,Nothing}`, `source::String`, `meta::IOMetadata` | `report`, `nsectors`, `nregions`, `labels`, `Tables.jl`, `save_model` |

## Methodology

### Zero-Weakdep Transport and Archive Hardening

Core HTTP downloads use Julia's `Downloads` standard library, SHA-256 hashing uses `SHA`, and delimited parsing uses `DelimitedFiles` with zero external dependencies. Loading optional `ZipFile` or `XLSX` packages activates the corresponding package extensions automatically for `.zip` and `.xlsx` archives without adding GPL-incompatible or heavy dependencies to `[deps]`. Query strings (such as `?dl=0` on archive URLs) are stripped from destination filenames for POSIX and Windows path portability, and the `ZipFile` extension refuses archive members whose declared uncompressed size exceeds `max_uncompressed`.

Because published official MRIO tables frequently exhibit minor rounding discrepancies between gross output margins and intermediate sums, `parse_icio` and `parse_wiod` default to `check = false`; pair them with [Biproportional Matrix Balancing](@ref matrix_balancing) (`io_balance`) to enforce exact accounting closure before running Leontief or GVC calculations.

### Error Diagnostics

- `DataValidationError` is thrown on SHA-256 checksum mismatch against `IO_CHECKSUMS` or when a `.zip` member exceeds `max_uncompressed`.
- `ArgumentError` is thrown on unknown download sources, invalid OECD ICIO `version` strings, invalid `system` tokens outside `(:pxp, :ixi)` in `download_exiobase3`, invalid `names` tokens outside `(:isic, :full, :c_codes)` in `parse_wiod`, missing optional `ZipFile`/`XLSX` extensions when reading `.zip`/`.xlsx` files, unsupported file extensions, missing directory `year` selectors, or non-square inter-industry blocks.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Biproportional Matrix Balancing](@ref matrix_balancing), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Global Value Chain Decomposition](@ref gvc_decomposition), [Input-Output Analysis API](@ref api_io).
