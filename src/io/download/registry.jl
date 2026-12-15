# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# registry.jl — registry of downloadable MRIO sources (pymrio-derived catalog)

"Catalog of downloadable IO/MRIO sources. Per-version URL tables live in `sources.jl`."
const IO_SOURCES = Dict{Symbol,NamedTuple}(
    :icio => (name="OECD ICIO", needs_credentials=false,
              versions=["v2016", "v2018", "v2021", "v2023"],
              note="Inter-Country Input-Output tables; fixed per-version URLs."),
    :wiod => (name="WIOD 2013", needs_credentials=false,
              versions=["2013"],
              note="World Input-Output Database; HTML scrape for wiot*.xlsx."),
    :exiobase3 => (name="EXIOBASE 3", needs_credentials=false,
              versions=["3.8.2"],
              note="Zenodo-hosted; downloader only (no built-in parser yet)."),
    :gloria => (name="GLORIA", needs_credentials=false,
              versions=["053"],
              note="Global Resource Input-Output Assessment; downloader only (no built-in parser yet)."),
)

"""
    IOSourceTable

Printable summary table of registered downloadable IO/MRIO data sources returned by
[`list_io_sources`](@ref).

# Fields
- `rows::Vector{Tuple{Symbol,NamedTuple}}`: sorted `(source_key, metadata)` pairs describing
  each registered database, its available versions, credential requirements, and notes.

# See Also
[`list_io_sources`](@ref), [`download_io`](@ref)
"""
struct IOSourceTable
    rows::Vector{Tuple{Symbol,NamedTuple}}
end

"""
    list_io_sources() -> IOSourceTable

List the downloadable Input-Output and MRIO databases known to [`download_io`](@ref),
including supported release versions and credential requirements.

# Returns
- [`IOSourceTable`](@ref): printable table of registered sources and metadata.

# See Also
[`IOSourceTable`](@ref), [`download_io`](@ref)
"""
list_io_sources() = IOSourceTable([(k, IO_SOURCES[k]) for k in sort(collect(keys(IO_SOURCES)))])

function Base.show(io::IO, t::IOSourceTable)
    if get(io, :compact, false)
        print(io, "IOSourceTable($(length(t.rows)) sources)")
        return
    end
    n = length(t.rows)
    data = Matrix{Any}(undef, n, 5)
    for (i, (k, v)) in enumerate(t.rows)
        data[i, 1] = string(k)
        data[i, 2] = v.name
        data[i, 3] = join(v.versions, ", ")
        data[i, 4] = _yesno(v.needs_credentials)
        data[i, 5] = v.note
    end
    _pretty_table(io, data;
        title="Available IO/MRIO Sources",
        column_labels=["Key", "Source", "Versions", "Credentials", "Notes"],
        alignment=[:l, :l, :l, :l, :l])
end

# --- Integrity verification (#250) -------------------------------------------

"""
    IO_CHECKSUMS :: Dict{String,String}

Registry of expected SHA-256 digests (lowercase hex) for downloadable MRIO
archives, keyed by their exact download URL. **Empty by default** — real digests
require a maintainer to fetch each archive once and record its hash. A URL that is
absent from this registry is still downloaded, but its integrity is NOT verified
and a warning is emitted (see the `verify` keyword of [`download_io`](@ref)).

Populate an entry with [`io_file_digest`](@ref):

```julia
MacroEconometricModels.IO_CHECKSUMS[url] = io_file_digest("downloaded_archive.zip")
```
"""
const IO_CHECKSUMS = Dict{String,String}()

"""
    io_file_digest(path::AbstractString) -> String

Compute and return the lowercase hexadecimal SHA-256 digest of the file at `path`.
Used to verify downloaded MRIO archives against internal `IO_CHECKSUMS` records.

# Arguments
- `path::AbstractString`: path to an existing local file.

# Returns
- `String`: 64-character lowercase hexadecimal SHA-256 digest.

# See Also
[`download_io`](@ref), [`list_io_sources`](@ref)
"""
io_file_digest(path::AbstractString) = bytes2hex(SHA.sha256(read(path)))

"""
    _verify_download(url, path; registry=IO_CHECKSUMS) -> path

Check the downloaded file at `path` against the expected SHA-256 for `url`:

- registered digest **matches** → return `path`;
- registered digest **mismatches** → throw an error naming `url` with expected
  vs. actual (the archive is corrupt or has been substituted);
- **no** registered digest → emit a warning and return `path` (download allowed
  but unverified — the honest default while `IO_CHECKSUMS` is unpopulated).
"""
function _verify_download(url::AbstractString, path::AbstractString; registry=IO_CHECKSUMS)
    expected = get(registry, String(url), nothing)
    if expected === nothing
        @warn "No registered SHA-256 checksum for $url; the downloaded file is NOT " *
              "integrity-verified. Populate MacroEconometricModels.IO_CHECKSUMS to enable verification."
        return path
    end
    actual = io_file_digest(path)
    actual == expected || throw(DataValidationError(
        "SHA-256 checksum mismatch for $url\n" *
        "  expected: $expected\n" *
        "  actual:   $actual\n" *
        "The downloaded file is corrupt or has been substituted; refusing to use it."))
    path
end
