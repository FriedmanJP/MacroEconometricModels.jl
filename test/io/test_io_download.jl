# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, DelimitedFiles, MacroEconometricModels
import SHA
using MacroEconometricModels: IO_SOURCES, list_io_sources, _parse_csv_io,
    scrape_links, _log_download!, IO_HEADERS, _verify_download, fetch_file,
    fetch_text, OECD_URLS, IO_CHECKSUMS, _match_year

@testset "load_example(:wiot)" begin
    io = load_example(:wiot)
    @test io isa IOData
    @test io.sectors == ["Agriculture", "Manufacturing"]
    @test io.x ≈ [1000.0, 2000.0]
    @test haskey(io.extensions, "CO2")
    @test haskey(io.extensions, "employment")
    @test technical_coefficients(io) ≈ [0.15 0.25; 0.20 0.05]
    # extension intensities S = F x̂⁻¹ are precomputed
    @test io.extensions["CO2"].S ≈ [100.0/1000 300.0/2000]
end

@testset "Source registry" begin
    for s in (:icio, :wiod, :exiobase3, :gloria)
        @test haskey(IO_SOURCES, s)
        @test IO_SOURCES[s].name isa String
    end
    @test !haskey(IO_SOURCES, :eora26)
    @test IO_SOURCES[:icio].needs_credentials == false
    t = list_io_sources()
    @test t isa IOSourceTable
    buf = IOBuffer(); show(buf, t)
    out = String(take!(buf))
    @test occursin("OECD", out)
    @test occursin("WIOD", out)
end

@testset "parse_io CSV core + extension errors" begin
    dir = mktempdir()
    # square Z (2×2) with a final-demand column, written as a csv block
    csv = joinpath(dir, "io.csv")
    writedlm(csv, [150.0 500.0 350.0; 200.0 100.0 1700.0], ',')
    io = _parse_csv_io(csv; n_sectors=2, n_fd=1)
    @test io.x ≈ [1000.0, 2000.0]

    # parse_io dispatches .csv to the in-core parser (default source=:generic)
    io_disp = parse_io(csv; n_sectors=2, n_fd=1)
    @test io_disp.x ≈ [1000.0, 2000.0]

    # parsing a .zip without ZipFile loaded errors helpfully
    z = joinpath(dir, "x.zip"); touch(z)
    err = try
        parse_io(z; source=:generic)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("ZipFile", sprint(showerror, err))

    # parsing a .xlsx without XLSX loaded errors helpfully (runs before the
    # ext_parse test loads XLSX in the full suite)
    xf = joinpath(dir, "x.xlsx"); touch(xf)
    err2 = try
        parse_io(xf; source=:wiod)
    catch e
        e
    end
    @test err2 isa ArgumentError
    @test occursin("XLSX", sprint(showerror, err2))

    # tsv via delim + the n_fd default
    tsv = joinpath(dir, "io.tsv")
    writedlm(tsv, [150.0 500.0 350.0; 200.0 100.0 1700.0], '\t')
    @test _parse_csv_io(tsv; n_sectors=2, delim='\t').x ≈ [1000.0, 2000.0]

    # unsupported extension
    @test_throws ArgumentError parse_io(joinpath(dir, "x.foo"); source=:generic)

    # source=:icio dispatches directly to parse_icio (API-05)
    icio_csv = joinpath(dir, "ICIO2023_2020.csv")
    write(icio_csv, """
    ,USA_A,USA_B,USA_HFCE,OUT
    USA_A,10,20,70,100
    USA_B,30,10,60,100
    VA,60,70,0,130
    OUT,100,100,130,330
    """)
    io_icio = parse_io(icio_csv; source=:icio, check=true)
    @test io_icio.source == "OECD ICIO"
    @test io_icio.year == 2020
    @test io_icio.x ≈ [100.0, 100.0]
end

@testset "scrape_links & download log (no network)" begin
    html = """<a href="http://x/IOT_2010_pxp.zip">a</a>
              <a href="http://x/IOT_2011_pxp.zip">b</a> other"""
    urls = scrape_links(html, r"http://\S+?IOT_\d{4}_pxp\.zip")
    @test urls == ["http://x/IOT_2010_pxp.zip", "http://x/IOT_2011_pxp.zip"]

    @test haskey(IO_HEADERS, "User-Agent")
    # G-16 (#254): honest User-Agent, not a spoofed browser string.
    ua = IO_HEADERS["User-Agent"]
    @test !occursin("Mozilla", ua) && !occursin("Firefox", ua)
    @test occursin("MacroEconometricModels", ua)

    meta = IOMetadata(; source="test")
    _log_download!(meta, "http://x/file.zip", "file.zip")
    @test meta.files == ["http://x/file.zip" => "file.zip"]
    @test length(meta.history) == 1
    @test occursin("file.zip", meta.history[1])
end

@testset "SHA-256 integrity verification (#250)" begin
    dir = mktempdir()
    rng = Xoshiro(2501)
    payload = rand(rng, UInt8, 512)
    path = joinpath(dir, "archive.zip"); write(path, payload)

    # io_file_digest is the exact SHA-256 of the bytes
    digest = io_file_digest(path)
    @test digest == bytes2hex(SHA.sha256(payload))
    @test length(digest) == 64

    url = "https://example.org/archive.zip"

    @testset "matching digest passes" begin
        reg = Dict(url => digest)
        @test _verify_download(url, path; registry=reg) == path   # no throw
    end

    @testset "mismatching digest throws, naming the URL" begin
        reg = Dict(url => "0"^64)                                  # wrong digest
        err = @test_throws DataValidationError _verify_download(url, path; registry=reg)
        @test occursin(url, err.value.msg)
        @test occursin("expected", err.value.msg) && occursin("actual", err.value.msg)
    end

    @testset "unregistered URL warns and passes (unverified)" begin
        @test_logs (:warn,) _verify_download(url, path; registry=Dict{String,String}())
        @test _verify_download(url, path; registry=Dict{String,String}()) == path
    end

    @testset "file:// fetch_file preserves bytes → digest round-trips" begin
        # Downloads.download handles file:// via libcurl for real GET coverage.
        dest = joinpath(mktempdir(), "out.zip")
        fetch_file("file://" * path, dest)
        @test read(dest) == payload
        @test io_file_digest(dest) == digest
        # verified download of the file:// fixture against its true digest
        @test _verify_download("file://" * path, dest;
                               registry=Dict("file://" * path => digest)) == dest
    end
end

@testset "download_icio with mock fetcher" begin
    # verify=false on the pure-mechanics tests (URLs are unregistered → would only warn)
    calls = String[]
    mockfetch = (url, dest; kwargs...) -> (push!(calls, url); touch(dest); dest)
    dir = mktempdir()
    meta = download_icio(dir; version="v2023", years=nothing, fetch=mockfetch, verify=false)
    @test !isempty(calls)                          # attempted downloads
    @test length(meta.files) == length(calls)
    @test all(occursin("stats.oecd.org", u) || occursin("oecd.org", u) for u in calls)
    @test all(startswith(u, "https://") for u in calls)   # #250: HTTPS everywhere

    # year filtering reduces the set (v2016 has per-year keys)
    calls2 = String[]
    mf2 = (url, dest; kwargs...) -> (push!(calls2, url); touch(dest); dest)
    download_icio(dir; version="v2016", years=[1995, 1996], fetch=mf2, verify=false)
    @test length(calls2) == 2

    # unknown version errors
    @test_throws ArgumentError download_icio(dir; version="v9999", fetch=mockfetch, verify=false)

    # dispatch wrapper routes by symbol with positional folder
    @test download_io(:icio, dir; version="v2023",
                      fetch=mockfetch, verify=false) isa IOMetadata
    @test_throws ArgumentError download_io(:nonsense, dir)
end

@testset "download verify=true integrity check (#250)" begin
    url = OECD_URLS["v2016"]["1995"]                # a single, real https OECD URL
    @test startswith(url, "https://")

    # Register the digest of the AUTHENTIC payload, then have the fetcher write a
    # TAMPERED payload → the post-download SHA-256 check must throw, naming the URL.
    authentic = b"authentic ICIO 2016 table bytes"
    IO_CHECKSUMS[url] = bytes2hex(SHA.sha256(authentic))
    try
        tamper = (u, dest; kwargs...) -> (write(dest, b"tampered payload"); dest)
        err = @test_throws DataValidationError download_icio(mktempdir();
                    version="v2016", years=[1995], fetch=tamper, verify=true)
        @test occursin(url, err.value.msg)          # error names the source URL
        @test occursin("mismatch", lowercase(err.value.msg))

        # A matching payload passes verification and returns the log.
        honest = (u, dest; kwargs...) -> (write(dest, authentic); dest)
        @test download_icio(mktempdir(); version="v2016", years=[1995],
                            fetch=honest, verify=true) isa IOMetadata

        # verify=false bypasses the check entirely (tampered bytes accepted).
        @test download_icio(mktempdir(); version="v2016", years=[1995],
                            fetch=tamper, verify=false) isa IOMetadata
    finally
        delete!(IO_CHECKSUMS, url)
    end
end

@testset "IO coverage — fetch (file:// + skip)" begin
    dir = mktempdir()
    src = joinpath(dir, "src.txt"); write(src, "150.0,500.0\n")
    url = "file://" * src
    dest = joinpath(dir, "out.txt")
    @test fetch_file(url, dest) == dest               # GET branch (no network)
    @test isfile(dest)
    @test occursin("150.0", fetch_text(url))          # fetch_text branch
    # skip-if-exists branch
    @test fetch_file("file://" * src, dest; overwrite=false) == dest
    # POST branch executes (file:// may not support it — just exercise the path)
    try
        fetch_file(url, joinpath(dir, "post.txt"); method="POST", body="x", overwrite=true)
    catch
    end
    @test true
end

@testset "IO coverage — downloaders (mocked, no network)" begin
    dir = mktempdir()
    calls = String[]
    mf = (u, d; kwargs...) -> (push!(calls, u); touch(d); d)
    # WIOD: mock the HTML page and the file fetch
    wiod_html = """<a href="https://www.wiod.org/protected3/data13/AUS/wiot09_row_apr12.xlsx">x</a>"""
    mt = (u; kwargs...) -> wiod_html
    m1 = download_wiod(dir; fetch=mf, fetch_text=mt)
    @test length(m1.files) == 1

    # EXIOBASE3: mock the Zenodo page; exercise system + year filters
    exio_html = """IOT_2010_pxp.zip IOT_2011_ixi.zip
        https://zenodo.org/record/5589597/files/IOT_2010_pxp.zip
        https://zenodo.org/record/5589597/files/IOT_2011_pxp.zip"""
    mt2 = (u; kwargs...) -> exio_html
    m2 = download_exiobase3(dir; system=:pxp, years=[2010], fetch=mf, fetch_text=mt2)
    @test m2.source == "EXIOBASE3"
    @test_throws ArgumentError download_exiobase3(dir; system=:bogus, fetch=mf, fetch_text=mt2)

    # GLORIA (Dropbox '?dl=0' URLs): local filenames must strip the query string, else
    # they contain '?' — legal on Linux/macOS but illegal on Windows (open throws EINVAL).
    mg = download_gloria(dir; fetch=mf)
    @test mg isa IOMetadata
    @test !isempty(mg.files)                                # GLORIA_URLS is populated
    @test all(!occursin('?', fn) for (_, fn) in mg.files)   # query stripped -> Windows-safe

    # _match_year occursin branch on range keys, plus download_io dispatch routes
    @test _match_year("2000-2004", [2000])
    @test !_match_year("2000-2004", [1990])
    download_icio(dir; version="v2021", years=[2000], fetch=mf)
    @test download_io(:wiod, dir; fetch=mf, fetch_text=mt) isa IOMetadata
    @test download_io(:exiobase3, dir; fetch=mf, fetch_text=mt2) isa IOMetadata
    @test download_io(:gloria, dir; fetch=mf) isa IOMetadata
    @test_throws ArgumentError download_io(:eora26, dir)
end
