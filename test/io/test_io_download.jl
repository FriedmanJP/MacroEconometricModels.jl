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

@testset "IO Downloaders, Registry, Integrity & Dispatch (6-Pillar Rigor)" begin
    @testset "1. load_example(:wiot) & source registry" begin
        io = load_example(:wiot)
        @test io isa IOData && io.sectors == ["Agriculture", "Manufacturing"]
        @test io.x ≈ [1000.0, 2000.0] && haskey(io.extensions, "CO2") && haskey(io.extensions, "employment")
        @test technical_coefficients(io) ≈ [0.15 0.25; 0.20 0.05]
        @test io.extensions["CO2"].S ≈ [100.0 / 1000 300.0 / 2000]

        for s in (:icio, :wiod, :exiobase3, :gloria)
            @test haskey(IO_SOURCES, s) && IO_SOURCES[s].name isa String
        end
        @test !haskey(IO_SOURCES, :eora26)
        @test IO_SOURCES[:icio].needs_credentials == false
        @test occursin("downloader only", lowercase(IO_SOURCES[:exiobase3].note))
        @test occursin("downloader only", lowercase(IO_SOURCES[:gloria].note))

        t = list_io_sources()
        @test t isa IOSourceTable
        out = sprint(show, t)
        @test occursin("OECD", out) && occursin("WIOD", out)
    end

    @testset "2. parse_io dispatch, honest unsupported-parser errors & .xls guard (IO-H2, M-5)" begin
        mktempdir() do dir
            csv = joinpath(dir, "io.csv")
            writedlm(csv, [150.0 500.0 350.0; 200.0 100.0 1700.0], ',')
            # Both explicit n_sectors and default n_sectors=0 work
            @test _parse_csv_io(csv; n_sectors=2, n_fd=1).x ≈ [1000.0, 2000.0]
            @test _parse_csv_io(csv).x ≈ [1000.0, 2000.0]
            @test parse_io(csv; n_sectors=2, n_fd=1).x ≈ [1000.0, 2000.0]

            tsv = joinpath(dir, "io.tsv")
            writedlm(tsv, [150.0 500.0 350.0; 200.0 100.0 1700.0], '\t')
            @test _parse_csv_io(tsv; n_sectors=2, delim='\t').x ≈ [1000.0, 2000.0]

            # ZipFile / XLSX extension-absent actionable errors
            z = joinpath(dir, "x.zip"); touch(z)
            err_z = try parse_io(z; source=:generic); nothing catch e; e end
            @test err_z isa ArgumentError && occursin("ZipFile", sprint(showerror, err_z))

            xf = joinpath(dir, "x.xlsx"); touch(xf)
            err_x = try parse_io(xf; source=:wiod); nothing catch e; e end
            @test err_x isa ArgumentError && occursin("XLSX", sprint(showerror, err_x))

            # IO-H2: Honest error when calling parse_io with downloader-only sources
            for src in (:exiobase3, :gloria)
                err = try parse_io(z; source=src); nothing catch e; e end
                @test err isa ArgumentError
                msg = lowercase(sprint(showerror, err))
                @test occursin("no built-in parser", msg) && occursin(string(src), msg)
            end

            # M-5: Legacy binary .xls rejected honestly
            xls = joinpath(dir, "legacy.xls"); touch(xls)
            err_xls = try parse_io(xls; source=:generic); nothing catch e; e end
            @test err_xls isa ArgumentError && occursin(".xls", sprint(showerror, err_xls))

            @test_throws ArgumentError parse_io(joinpath(dir, "x.foo"); source=:generic)

            # source=:icio dispatches directly to parse_icio
            icio_csv = joinpath(dir, "ICIO2023_2020.csv")
            write(icio_csv, """
            ,USA_A,USA_B,USA_HFCE,OUT
            USA_A,10,20,70,100
            USA_B,30,10,60,100
            VA,60,70,0,130
            OUT,100,100,130,330
            """)
            io_icio = parse_io(icio_csv; source=:icio, check=true)
            @test io_icio.source == "OECD ICIO" && io_icio.year == 2020 && io_icio.x ≈ [100.0, 100.0]
        end
    end

    @testset "3. _match_year ranges & downloader years= filtering (IO-H2)" begin
        # Range matching for OECD ICIO v2021 / v2023 multi-year keys
        @test _match_year("2016-2020", [2018])
        @test _match_year("2016-2020", [2016])
        @test _match_year("2016-2020", [2020])
        @test _match_year("2016-2020", ["2018"])
        @test !_match_year("2016-2020", [2015])
        @test !_match_year("2016-2020", [2021])
        @test _match_year("2016-2020", nothing)
        @test !_match_year("2016-2020", Int[])
        @test _match_year("1995", [1995]) && !_match_year("1995", [1996])

        mktempdir() do dir
            # OECD ICIO v2023 interior year [2018] MUST match bundle "2016-2020" (not 0 calls!)
            calls_v23 = String[]
            mf_v23 = (u, d; kw...) -> (push!(calls_v23, u); touch(d); d)
            meta_v23 = download_icio(dir; version="v2023", years=[2018], fetch=mf_v23, verify=false)
            @test length(calls_v23) == 1
            @test length(meta_v23.files) == 1 && occursin("2016-2020", meta_v23.files[1].second)

            # OECD ICIO v2021 interior years [2002, 2017] match 2 distinct bundles
            calls_v21 = String[]
            mf_v21 = (u, d; kw...) -> (push!(calls_v21, u); touch(d); d)
            meta_v21 = download_icio(dir; version="v2021", years=[2002, 2017], fetch=mf_v21, verify=false)
            @test length(calls_v21) == 2 && length(meta_v21.files) == 2

            # Full v2023 and per-year v2016
            calls_all = String[]
            mf_all = (u, d; kw...) -> (push!(calls_all, u); touch(d); d)
            download_icio(dir; version="v2023", years=nothing, fetch=mf_all, verify=false)
            @test length(calls_all) == 5 && all(startswith(u, "https://") for u in calls_all)
            calls_v16 = String[]
            mf_v16 = (u, d; kw...) -> (push!(calls_v16, u); touch(d); d)
            download_icio(dir; version="v2016", years=[1995, 1996], fetch=mf_v16, verify=false)
            @test length(calls_v16) == 2
            @test_throws ArgumentError download_icio(dir; version="v9999", fetch=mf_all, verify=false)

            # WIOD honors years= filter (previously ignored!)
            wiod_html = """
                <a href="https://www.wiod.org/protected3/data13/wiot95_row_apr12.xlsx">95</a>
                <a href="https://www.wiod.org/protected3/data13/wiot09_row_apr12.xlsx">09</a>
                <a href="https://www.wiod.org/protected3/data13/wiot11_row_apr12.xlsx">11</a>
            """
            mt_w = (u; kw...) -> wiod_html
            calls_w1 = String[]
            mw1 = download_wiod(dir; years=[2009], fetch=(u, d; kw...) -> (push!(calls_w1, u); touch(d); d),
                                fetch_text=mt_w, verify=false)
            @test length(calls_w1) == 1 && occursin("wiot09", calls_w1[1]) && length(mw1.files) == 1
            calls_w2 = String[]
            download_wiod(dir; years=[1995, 2011], fetch=(u, d; kw...) -> (push!(calls_w2, u); touch(d); d),
                          fetch_text=mt_w, verify=false)
            @test length(calls_w2) == 2
            calls_wall = String[]
            download_wiod(dir; years=nothing, fetch=(u, d; kw...) -> (push!(calls_wall, u); touch(d); d),
                          fetch_text=mt_w, verify=false)
            @test length(calls_wall) == 3

            # GLORIA honors years= filter (previously downloaded all 5!) & strips '?dl=0'
            calls_g1 = String[]
            mg1 = download_gloria(dir; years=[2013],
                                  fetch=(u, d; kw...) -> (push!(calls_g1, u); touch(d); d), verify=false)
            @test length(calls_g1) == 1 && occursin("2013", mg1.files[1].second)
            @test all(!occursin('?', fn) for (_, fn) in mg1.files)
            calls_gall = String[]
            mg_all = download_gloria(dir; years=nothing,
                                     fetch=(u, d; kw...) -> (push!(calls_gall, u); touch(d); d), verify=false)
            @test length(calls_gall) == 5 && all(!occursin('?', fn) for (_, fn) in mg_all.files)

            # EXIOBASE3 matches both /record/ and /records/ Zenodo URLs + system/years filters
            exio_html = """
                https://zenodo.org/record/5589597/files/IOT_2010_pxp.zip
                https://zenodo.org/records/5589597/files/IOT_2011_pxp.zip
                https://zenodo.org/records/5589597/files/IOT_2011_ixi.zip
            """
            mt_e = (u; kw...) -> exio_html
            calls_e = String[]
            me = download_exiobase3(dir; system=:pxp, years=[2010, 2011],
                                    fetch=(u, d; kw...) -> (push!(calls_e, u); touch(d); d),
                                    fetch_text=mt_e, verify=false)
            @test me.source == "EXIOBASE3" && length(calls_e) == 2
            @test_throws ArgumentError download_exiobase3(dir; system=:bogus, fetch=mf_all, fetch_text=mt_e)

            # download_io dispatch routes & unknown source error
            @test download_io(:icio, dir; version="v2023", years=[2018], fetch=mf_v23, verify=false) isa IOMetadata
            @test download_io(:wiod, dir; years=[2009], fetch=mf_v23, fetch_text=mt_w, verify=false) isa IOMetadata
            @test download_io(:exiobase3, dir; years=[2011], fetch=mf_v23, fetch_text=mt_e, verify=false) isa IOMetadata
            @test download_io(:gloria, dir; years=[2013], fetch=mf_v23, verify=false) isa IOMetadata
            @test_throws ArgumentError download_io(:eora26, dir)
            @test_throws ArgumentError download_io(:nonsense, dir)
        end
    end

    @testset "4. SHA-256 integrity verification (#250) & fetch helpers" begin
        html = """<a href="http://x/IOT_2010_pxp.zip">a</a><a href="http://x/IOT_2011_pxp.zip">b</a>"""
        @test scrape_links(html, r"http://\S+?IOT_\d{4}_pxp\.zip") ==
              ["http://x/IOT_2010_pxp.zip", "http://x/IOT_2011_pxp.zip"]
        ua = IO_HEADERS["User-Agent"]
        @test !occursin("Mozilla", ua) && !occursin("Firefox", ua) && occursin("MacroEconometricModels", ua)

        meta = IOMetadata(; source="test")
        _log_download!(meta, "http://x/file.zip", "file.zip")
        @test meta.files == ["http://x/file.zip" => "file.zip"] && length(meta.history) == 1

        mktempdir() do dir
            payload = let rng = Xoshiro(2501); rand(rng, UInt8, 512); end
            path = joinpath(dir, "archive.zip"); write(path, payload)
            digest = io_file_digest(path)
            @test digest == bytes2hex(SHA.sha256(payload)) && length(digest) == 64

            url = "https://example.org/archive.zip"
            @test _verify_download(url, path; registry=Dict(url => digest)) == path
            err = @test_throws DataValidationError _verify_download(url, path; registry=Dict(url => "0"^64))
            @test occursin(url, err.value.msg) && occursin("expected", err.value.msg)
            @test_logs (:warn,) _verify_download(url, path; registry=Dict{String,String}())

            # file:// fetch_file + fetch_text + skip-if-exists round-trip
            dest = joinpath(dir, "out.zip")
            @test fetch_file("file://" * path, dest) == dest
            @test read(dest) == payload && io_file_digest(dest) == digest
            @test fetch_file("file://" * path, dest; overwrite=false) == dest

            src = joinpath(dir, "src.txt"); write(src, "150.0,500.0\n")
            @test occursin("150.0", fetch_text("file://" * src))

            # Tamper detection through download_icio(verify=true)
            u95 = OECD_URLS["v2016"]["1995"]
            authentic = b"authentic ICIO 2016 table bytes"
            IO_CHECKSUMS[u95] = bytes2hex(SHA.sha256(authentic))
            try
                tamper = (u, d; kw...) -> (write(d, b"tampered payload"); d)
                honest = (u, d; kw...) -> (write(d, authentic); d)
                e_t = @test_throws DataValidationError download_icio(
                    joinpath(dir, "t1"); version="v2016", years=[1995], fetch=tamper, verify=true)
                @test occursin(u95, e_t.value.msg) && occursin("mismatch", lowercase(e_t.value.msg))
                @test download_icio(joinpath(dir, "t2"); version="v2016", years=[1995],
                                    fetch=honest, verify=true) isa IOMetadata
                @test download_icio(joinpath(dir, "t3"); version="v2016", years=[1995],
                                    fetch=tamper, verify=false) isa IOMetadata
            finally
                delete!(IO_CHECKSUMS, u95)
            end
        end
    end
end
