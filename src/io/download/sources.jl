# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# sources.jl — per-source downloaders (URL tables transcribed from pymrio)

# --- OECD ICIO fixed URL tables (verbatim from pymrio iodownloader OECD_CONFIG) --
const _OECD_FILEVIEW = "https://stats.oecd.org/wbos/fileview2.aspx?IDFile="
const OECD_URLS = Dict(
    "v2016" => Dict(string(y) => "https://www.oecd.org/sti/ind/ICIO2016_$(y).zip"
                    for y in 1995:2011),
    "v2018" => Dict(
        "2005" => _OECD_FILEVIEW * "1f134869-1820-49ce-b8b8-3973ec8db607",
        "2006" => _OECD_FILEVIEW * "da62c835-f4fa-4450-bf19-1dd60f88a385",
        "2007" => _OECD_FILEVIEW * "c4d4c21d-00db-48d8-9f9a-f722fcdca494",
        "2008" => _OECD_FILEVIEW * "1fd2fc03-c140-46f4-818e-9a66b671ff70",
        "2009" => _OECD_FILEVIEW * "4cc79090-d1ee-48b6-a252-e75312d32a1c",
        "2010" => _OECD_FILEVIEW * "16d04830-3c27-47a5-bc03-e429d27f585e",
        "2011" => _OECD_FILEVIEW * "dc48c8c0-f200-487a-aecb-0c2c17fe3ddf",
        "2012" => _OECD_FILEVIEW * "cfd03495-8a90-4449-8097-a30f06853cab",
        "2013" => _OECD_FILEVIEW * "8c8ac674-1b6c-4c8e-94d1-158f06285659",
        "2014" => _OECD_FILEVIEW * "0190bd9d-31d0-4171-bd1c-82d96b88e469",
        "2015" => _OECD_FILEVIEW * "9f579ef3-4685-45e4-a0ba-d1acbd9755a6",
    ),
    "v2021" => Dict(
        "1995-1999" => _OECD_FILEVIEW * "91d8e84b-7406-46b9-af5f-ec096242755c",
        "2000-2004" => _OECD_FILEVIEW * "8adf89dd-18b4-40fe-bc7f-c822052eb961",
        "2005-2009" => _OECD_FILEVIEW * "fe218690-0a3b-44aa-a82c-b3e3da6d24db",
        "2010-2014" => _OECD_FILEVIEW * "2c2f499f-5703-4034-9457-2f7518e8f2fc",
        "2015-2018" => _OECD_FILEVIEW * "59a3d7f2-3f23-40d5-95ca-48da84c0f861",
    ),
    "v2023" => Dict(
        "1995-2000" => _OECD_FILEVIEW * "d26ad811-5b58-4f0c-a4e3-06a1469e475c",
        "2001-2005" => _OECD_FILEVIEW * "7cb93dae-e491-4cfd-ac67-889eb7016a4a",
        "2006-2010" => _OECD_FILEVIEW * "ea165bfb-3a85-4e0a-afee-6ba8e6c16052",
        "2011-2015" => _OECD_FILEVIEW * "1f791bc6-befb-45c5-8b34-668d08a1702a",
        "2016-2020" => _OECD_FILEVIEW * "d1ab2315-298c-4e93-9a81-c6f2273139fe",
    ),
)

const WIOD_VIEW = "https://www.wiod.org/database/wiots13"
const WIOD_REGEX = r"https://www\.wiod\.org/protected3/data13/[^\"\s<>]*?wiot\d\d[^\"\s<>]+?xlsx"
const EXIO3_ZENODO = "https://zenodo.org/records/5589597"    # EXIOBASE 3.8.2 record
const EXIO3_REGEX = r"https://zenodo\.org/records?/\d+/files/IOT_\d{4}_[ip]x[ip]\.zip"
# Representative GLORIA release-053 MRIO zip URLs (subset transcribed from pymrio;
# extend with additional years as needed).
const _GLORIA_BASE = "https://dl.dropboxusercontent.com/sh/o4fxq94n7grvdbk/"
const GLORIA_URLS = String[
    _GLORIA_BASE * "AACPnp0qOD1N7CSjv0reFKSba/previous_releases/053/MRIO/GLORIA_MRIOs_53_2006.zip?dl=0",
    _GLORIA_BASE * "AACD6UmIBqbmkAQiAOfX7U_fa/previous_releases/053/MRIO/GLORIA_MRIOs_53_1997.zip?dl=0",
    _GLORIA_BASE * "AAD6y_13ul9SZnJkPV1GhZCza/previous_releases/053/MRIO/GLORIA_MRIOs_53_2013.zip?dl=0",
    _GLORIA_BASE * "AAB3PLbnxPHIP2MGN8S36ZUBa/previous_releases/053/MRIO/GLORIA_MRIOs_53_2007.zip?dl=0",
    _GLORIA_BASE * "AABIfGIVZkelhq58Ij1DKO1Va/previous_releases/053/MRIO/GLORIA_MRIOs_53_2012.zip?dl=0",
]

_as_year_int(y::Integer) = Int(y)
_as_year_int(y) = parse(Int, strip(string(y)))

# A year filter matches when `years` is nothing, or any requested year falls inside
# a "YYYY-YYYY" range key (e.g. OECD ICIO v2021/v2023 "2016-2020"), or matches a
# single-year key.
function _match_year(key::AbstractString, years)
    years === nothing && return true
    skey = strip(key)
    m = match(r"^(\d{4})-(\d{4})$", skey)
    if m !== nothing
        lo = parse(Int, m.captures[1])
        hi = parse(Int, m.captures[2])
        return any(lo <= _as_year_int(y) <= hi for y in years)
    end
    return any(string(y) == skey || occursin(string(y), skey) for y in years)
end

function _wiod_url_year(fn::AbstractString)
    m = match(r"wiot(\d{2})", lowercase(fn))
    if m !== nothing
        yy = parse(Int, m.captures[1])
        return yy >= 50 ? 1900 + yy : 2000 + yy
    end
    m4 = match(r"(?<!\d)((?:19|20)\d{2})(?!\d)", fn)
    return m4 === nothing ? nothing : parse(Int, m4.captures[1])
end

"""
    download_icio(folder; version="v2023", years=nothing, overwrite=false,
                  fetch=fetch_file, verify=true) -> IOMetadata

Download OECD Inter-Country Input-Output (ICIO) archive files for `version` into `folder`.

# Arguments
- `folder::AbstractString`: destination directory for downloaded ZIP archives.

# Keyword Arguments
- `version::AbstractString="v2023"`: OECD ICIO release key (`"v2016"`, `"v2018"`, `"v2021"`, or `"v2023"`).
- `years=nothing`: optional collection of years to filter matching archive keys (`nothing` downloads all).
- `overwrite::Bool=false`: re-download and overwrite existing files in `folder` when `true`.
- `fetch=fetch_file`: callable `(url, dest; overwrite)` performing the file transfer.
- `verify::Bool=true`: verify downloaded archives against `IO_CHECKSUMS`.

# Returns
- [`IOMetadata`](@ref): download log recording source, version, URLs, and filenames.

# Throws
- `ArgumentError`: if `version` is not a recognized OECD ICIO release.

# See Also
[`download_io`](@ref), [`parse_icio`](@ref), [`IOMetadata`](@ref)
"""
function download_icio(folder::AbstractString; version::AbstractString="v2023", years=nothing,
                       overwrite::Bool=false, fetch=fetch_file, verify::Bool=true)
    haskey(OECD_URLS, version) ||
        throw(ArgumentError("unknown OECD ICIO version $version; have $(sort(collect(keys(OECD_URLS))))"))
    meta = IOMetadata(; source="OECD ICIO", version=version)
    for (key, url) in sort(collect(OECD_URLS[version]))
        _match_year(key, years) || continue
        fn = "ICIO_$(version)_$(key).zip"
        dest = joinpath(folder, fn)
        mkpath(dirname(dest))
        fetch(url, dest; overwrite=overwrite)
        verify && _verify_download(url, dest)
        _log_download!(meta, url, fn)
    end
    meta
end

"""
    download_wiod(folder; years=nothing, overwrite=false,
                  fetch=fetch_file, fetch_text=fetch_text, verify=true) -> IOMetadata

Download World Input-Output Database (WIOD) 2013 release tables (`wiot*.xlsx`) into `folder`.

# Arguments
- `folder::AbstractString`: destination directory for downloaded Excel workbooks.

# Keyword Arguments
- `years=nothing`: optional collection of years to filter matching `wiotYY*.xlsx` files (`nothing` downloads all).
- `overwrite::Bool=false`: re-download and overwrite existing files in `folder` when `true`.
- `fetch=fetch_file`: callable `(url, dest; overwrite)` performing binary file transfers.
- `fetch_text=fetch_text`: callable `(url)` retrieving the WIOD index HTML page.
- `verify::Bool=true`: verify downloaded files against `IO_CHECKSUMS`.

# Returns
- [`IOMetadata`](@ref): download provenance log.

# See Also
[`download_io`](@ref), [`parse_wiod`](@ref), [`IOMetadata`](@ref)
"""
function download_wiod(folder::AbstractString; years=nothing, overwrite::Bool=false,
                       fetch=fetch_file, fetch_text=fetch_text, verify::Bool=true)
    meta = IOMetadata(; source="WIOD 2013", version="2013")
    html = fetch_text(WIOD_VIEW)
    for url in scrape_links(html, WIOD_REGEX)
        fn = _url_filename(url)
        if years !== nothing
            yr = _wiod_url_year(fn)
            (yr !== nothing && _match_year(string(yr), years)) || continue
        end
        dest = joinpath(folder, fn)
        mkpath(dirname(dest))
        fetch(url, dest; overwrite=overwrite)
        verify && _verify_download(url, dest)
        _log_download!(meta, url, fn)
    end
    meta
end

"""
    download_exiobase3(folder; years=nothing, system=:pxp, overwrite=false,
                       fetch=fetch_file, fetch_text=fetch_text, verify=true) -> IOMetadata

Download EXIOBASE 3 multi-regional Input-Output ZIP archives from Zenodo into `folder`.

# Arguments
- `folder::AbstractString`: destination directory for downloaded archives.

# Keyword Arguments
- `years=nothing`: optional collection of years matching `IOT_YYYY_*.zip` (`nothing` downloads all).
- `system::Symbol=:pxp`: accounting system, `:pxp` (product-by-product) or `:ixi` (industry-by-industry).
- `overwrite::Bool=false`: re-download and overwrite existing files when `true`.
- `fetch=fetch_file`: callable `(url, dest; overwrite)` performing archive downloads.
- `fetch_text=fetch_text`: callable `(url)` retrieving the Zenodo record page HTML.
- `verify::Bool=true`: verify downloaded archives against `IO_CHECKSUMS`.

# Returns
- [`IOMetadata`](@ref): download provenance log.

# Throws
- `ArgumentError`: if `system` is neither `:pxp` nor `:ixi`.

# See Also
[`download_io`](@ref), [`IOMetadata`](@ref)
"""
function download_exiobase3(folder::AbstractString; years=nothing, system::Symbol=:pxp,
                            overwrite::Bool=false,
                            fetch=fetch_file, fetch_text=fetch_text, verify::Bool=true)
    system in (:pxp, :ixi) || throw(ArgumentError(
        "download_exiobase3: system must be :pxp or :ixi, got :$system"))
    sys_str = String(system)
    meta = IOMetadata(; source="EXIOBASE3", version="3.8.2")
    html = fetch_text(EXIO3_ZENODO)
    for url in scrape_links(html, EXIO3_REGEX)
        occursin(sys_str, url) || continue
        m = match(r"IOT_(\d{4})_", url)
        (m === nothing || _match_year(m.captures[1], years)) || continue
        fn = _url_filename(url)
        dest = joinpath(folder, fn)
        mkpath(dirname(dest))
        fetch(url, dest; overwrite=overwrite)
        verify && _verify_download(url, dest)
        _log_download!(meta, url, fn)
    end
    meta
end

"""
    download_gloria(folder; years=nothing, overwrite=false,
                    fetch=fetch_file, verify=true) -> IOMetadata

Download GLORIA release-053 multi-regional Input-Output ZIP archives into `folder`.

# Arguments
- `folder::AbstractString`: destination directory for downloaded archives.

# Keyword Arguments
- `years=nothing`: optional collection of years to filter matching `GLORIA_MRIOs_53_YYYY.zip` archives (`nothing` downloads all).
- `overwrite::Bool=false`: re-download and overwrite existing files when `true`.
- `fetch=fetch_file`: callable `(url, dest; overwrite)` performing archive downloads.
- `verify::Bool=true`: verify downloaded archives against `IO_CHECKSUMS`.

# Returns
- [`IOMetadata`](@ref): download provenance log.

# See Also
[`download_io`](@ref), [`IOMetadata`](@ref)
"""
function download_gloria(folder::AbstractString; years=nothing, overwrite::Bool=false,
                         fetch=fetch_file, verify::Bool=true)
    meta = IOMetadata(; source="GLORIA", version="053")
    for url in GLORIA_URLS
        fn = _url_filename(url)
        if years !== nothing
            m = match(r"(?<!\d)((?:19|20)\d{2})(?!\d)", fn)
            (m !== nothing && _match_year(m.captures[1], years)) || continue
        end
        dest = joinpath(folder, fn)
        mkpath(dirname(dest))
        fetch(url, dest; overwrite=overwrite)
        verify && _verify_download(url, dest)
        _log_download!(meta, url, fn)
    end
    meta
end

"""
    download_io(source, folder; years=nothing, overwrite=false, version=nothing, kwargs...) -> IOMetadata

Dispatch to the per-source downloader for `source` (`:icio`, `:wiod`, `:exiobase3`, or
`:gloria`) saving archives into `folder` and returning an [`IOMetadata`](@ref) log.

# Arguments
- `source::Symbol`: registered database key (`:icio`, `:wiod`, `:exiobase3`, or `:gloria`).
- `folder::AbstractString`: destination directory for downloaded files.

# Keyword Arguments
- `years=nothing`: optional collection of years to filter downloads (`nothing` fetches all available).
- `overwrite::Bool=false`: re-download and replace existing files when `true`.
- `version=nothing`: optional source release version (for `:icio`, defaults to `"v2023"` when `nothing`).
- `kwargs...`: additional downloader options such as `verify=true` (check SHA-256 against
  `IO_CHECKSUMS`), `system=:pxp` (for `:exiobase3`), `fetch`, or `fetch_text`.

# Returns
- [`IOMetadata`](@ref): provenance log recording source, version, URLs, and downloaded filenames.

# Throws
- `ArgumentError`: if `source` is not a recognized database key (see [`list_io_sources`](@ref)).

# See Also
[`list_io_sources`](@ref), [`download_icio`](@ref), [`download_wiod`](@ref), [`download_exiobase3`](@ref), [`download_gloria`](@ref)
"""
function download_io(source::Symbol, folder::AbstractString; years=nothing,
                     overwrite::Bool=false, version=nothing, kwargs...)
    if source == :icio
        download_icio(folder; version=something(version, "v2023"),
                      years=years, overwrite=overwrite, kwargs...)
    elseif source == :wiod
        download_wiod(folder; years=years,
                      overwrite=overwrite, kwargs...)
    elseif source == :exiobase3
        download_exiobase3(folder; years=years,
                           overwrite=overwrite, kwargs...)
    elseif source == :gloria
        download_gloria(folder; years=years,
                        overwrite=overwrite, kwargs...)
    else
        throw(ArgumentError("unknown source :$source; see list_io_sources()"))
    end
end
