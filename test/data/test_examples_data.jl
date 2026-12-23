# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Dates
using MacroEconometricModels
using Random
using Test

@testset "Metadata Descriptions, Source Refs & Bundled Example Datasets" begin

    # =========================================================================
    # 1. Descriptions (desc / vardesc) & Propagation
    # =========================================================================
    @testset "Descriptions (desc / vardesc)" begin
        rng = Xoshiro(1101)

        # At construction & default empty
        d_d = TimeSeriesData(randn(rng, 50, 2); varnames=["GDP", "CPI"], desc="US macro data")
        @test desc(d_d) == "US macro data"
        @test desc(TimeSeriesData(randn(rng, 50, 2))) == ""

        # set_desc! / with_desc
        d_m = TimeSeriesData(randn(rng, 50, 2))
        d_m = set_desc!(d_m, "Updated description")
        @test desc(d_m) == "Updated description"
        d_m = with_desc(d_m, "")
        @test desc(d_m) == ""

        # vardesc at construction, default empty, single & dict setters
        vd = Dict("GDP" => "Real GDP growth", "CPI" => "Consumer prices")
        d_vd = TimeSeriesData(randn(rng, 50, 2); varnames=["GDP", "CPI"], vardesc=vd)
        @test vardesc(d_vd) == vd
        @test vardesc(d_vd, "GDP") == "Real GDP growth"
        @test vardesc(d_vd, "CPI") == "Consumer prices"

        d_empty = TimeSeriesData(randn(rng, 50, 2); varnames=["GDP", "CPI"])
        @test isempty(vardesc(d_empty))
        @test_throws ArgumentError vardesc(d_empty, "GDP")

        set_vardesc!(d_empty, "GDP", "Real GDP")
        @test vardesc(d_empty, "GDP") == "Real GDP"
        @test_throws ArgumentError set_vardesc!(d_empty, "NONEXISTENT", "x")
        set_vardesc!(d_empty, Dict("GDP" => "Real GDP", "CPI" => "CPI index"))
        @test vardesc(d_empty, "CPI") == "CPI index"
        @test_throws ArgumentError set_vardesc!(d_empty, Dict("BAD" => "x"))

        # Propagation through subsetting
        vd3 = Dict("GDP" => "Real GDP", "CPI" => "Consumer prices", "FFR" => "Fed rate")
        d3 = TimeSeriesData(randn(rng, 50, 3); varnames=["GDP", "CPI", "FFR"],
                            desc="US macro", vardesc=vd3)
        sub = d3[:, ["GDP", "FFR"]]
        @test desc(sub) == "US macro"
        @test vardesc(sub, "GDP") == "Real GDP"
        @test vardesc(sub, "FFR") == "Fed rate"
        @test !haskey(vardesc(sub), "CPI")

        # Propagation through apply_tcode (records [tcode=eff] for tcode != 1; round-trips via inverse_tcode)
        d_src = TimeSeriesData(rand(rng, 50, 2) .+ 1.0;
                               varnames=["a", "b"], desc="test data",
                               vardesc=Dict("a" => "Variable a", "b" => "Variable b"))
        d_tc = apply_tcode(d_src, [5, 1])
        @test desc(d_tc) == "test data"
        @test vardesc(d_tc, "a") == "Variable a [tcode=5]"
        @test vardesc(d_tc, "b") == "Variable b"
        d_inv = inverse_tcode(d_tc; x_prev=d_src.data[1:1, :])
        @test desc(d_inv) == "test data"
        @test vardesc(d_inv, "a") == "Variable a"
        @test vardesc(d_inv, "b") == "Variable b"
        @test d_inv.data ≈ d_src.data[2:end, :] atol=1e-12

        # Propagation through fix
        mat = [1.0 2.0; NaN 3.0; 4.0 5.0; 6.0 7.0; 8.0 9.0;
               10.0 11.0; 12.0 13.0; 14.0 15.0; 16.0 17.0; 18.0 19.0;
               20.0 21.0; 22.0 23.0]
        d_fix = fix(TimeSeriesData(mat; desc="with desc",
                                   vardesc=Dict("x1" => "First var", "x2" => "Second var"));
                    method=:listwise)
        @test desc(d_fix) == "with desc"
        @test vardesc(d_fix, "x1") == "First var"

        # Propagation through group_data
        df = DataFrame(id=repeat(1:2; inner=10), t=repeat(1:10, 2),
                       x=randn(rng, 20), y=randn(rng, 20))
        pd = xtset(df, :id, :t; desc="Panel dataset",
                   vardesc=Dict("x" => "X variable", "y" => "Y variable"))
        @test desc(pd) == "Panel dataset" && vardesc(pd, "x") == "X variable"
        g1 = group_data(pd, 1)
        @test desc(g1) == "Panel dataset"
        @test vardesc(g1, "x") == "X variable" && vardesc(g1, "y") == "Y variable"

        # rename_vars! updates vardesc keys
        d_rn = TimeSeriesData(randn(rng, 20, 2); varnames=["a", "b"],
                              vardesc=Dict("a" => "Alpha variable", "b" => "Beta variable"))
        rename_vars!(d_rn, "a" => "x")
        @test vardesc(d_rn, "x") == "Alpha variable" && !haskey(vardesc(d_rn), "a")
        rename_vars!(d_rn, ["p", "q"])
        @test vardesc(d_rn, "p") == "Alpha variable" && vardesc(d_rn, "q") == "Beta variable"

        # CrossSectionData desc/vardesc
        cs = CrossSectionData(randn(rng, 30, 2); varnames=["inc", "age"],
                              desc="Survey data",
                              vardesc=Dict("inc" => "Income", "age" => "Age in years"))
        @test desc(cs) == "Survey data" && vardesc(cs, "inc") == "Income"
        cs = set_desc!(cs, "Updated survey")
        @test desc(cs) == "Updated survey"

        # desc in show output, Vector & DataFrame constructors
        d_sh = TimeSeriesData(randn(rng, 50, 2); varnames=["GDP", "CPI"],
                              desc="Quarterly US data")
        @test occursin("Quarterly US data", sprint(show, d_sh))

        d_vec = TimeSeriesData(randn(rng, 50); varname="GDP",
                               desc="GDP series", vardesc=Dict("GDP" => "Real GDP"))
        @test desc(d_vec) == "GDP series" && vardesc(d_vec, "GDP") == "Real GDP"

        d_df = TimeSeriesData(DataFrame(x=randn(rng, 20), y=randn(rng, 20));
                              desc="From DataFrame",
                              vardesc=Dict("x" => "X col", "y" => "Y col"))
        @test desc(d_df) == "From DataFrame" && vardesc(d_df, "x") == "X col"
    end

    # =========================================================================
    # 2. source_refs field & propagation
    # =========================================================================
    @testset "source_refs" begin
        rng = Xoshiro(1401)
        d = TimeSeriesData(randn(rng, 50, 3))
        @test d.source_refs == Symbol[]
        @test_throws ArgumentError refs(d)

        d2 = TimeSeriesData(randn(rng, 50, 2); source_refs=[:mccracken_ng2016])
        @test d2.source_refs == [:mccracken_ng2016]

        d3 = TimeSeriesData(rand(rng, 50, 2) .+ 1.0; source_refs=[:mccracken_ng2016])
        @test apply_tcode(d3, [5, 5]).source_refs == [:mccracken_ng2016]

        mat = randn(rng, 50, 2); mat[3, 1] = NaN
        @test fix(TimeSeriesData(mat; source_refs=[:mccracken_ng2016])).source_refs == [:mccracken_ng2016]

        d5 = TimeSeriesData(randn(rng, 50, 3); varnames=["a", "b", "c"],
                            source_refs=[:mccracken_ng2016])
        @test d5[:, ["a", "b"]].source_refs == [:mccracken_ng2016]

        cs = CrossSectionData(randn(rng, 30, 2); source_refs=[:mccracken_ng2016])
        @test cs.source_refs == [:mccracken_ng2016]
    end

    # =========================================================================
    # 3. Example datasets (Nile, FRED-MD, FRED-QD, PWT, UTF-8 & License #932)
    # =========================================================================
    @testset "Example datasets" begin
        @test_throws ArgumentError load_example(:nonexistent)

        @testset "Runtime data directory (#869)" begin
            MEM = MacroEconometricModels
            @test !isdefined(MEM, :_DATA_DIR)
            @test MEM._data_dir() == joinpath(pkgdir(MEM), "data")
            @test isdir(MEM._data_dir())
            @test length(MEM._EXAMPLE_DATASETS) == 23
            nile = load_example(:nile)
            @test nile isa TimeSeriesData{Float64}
            @test nobs(nile) == 100
        end

        @testset "FRED-MD" begin
            md = load_example(:fred_md)
            @test md isa TimeSeriesData{Float64}
            @test nobs(md) == 804
            @test nvars(md) == 114
            @test frequency(md) == Monthly
            expected_desc =
                "FRED-MD Monthly Database, January 2026 Vintage (McCracken & Ng 2016)"
            @test desc(md) == expected_desc
            @test length(md.tcode) == 114
            @test all(t -> 1 <= t <= 7, md.tcode)

            # Commercial third-party series excluded (#932)
            md_names = Set(varnames(md))
            for forbidden in ("S&P 500", "S&P div yield", "S&P PE ratio",
                              "AAA", "BAA", "AAAFFM", "BAAFFM",
                              "UMCSENTx", "VIXCLSx", "HWI", "HWIURATIO", "OILPRICEx")
                @test !(forbidden in md_names)
            end

            @test vardesc(md, "INDPRO") == "IP Index"
            @test vardesc(md, "RPI") == "Real Personal Income"
            @test length(vardesc(md)) == 114
            @test md.source_refs == [:mccracken_ng2016]

            s = sprint(refs, md)
            @test occursin("McCracken", s) && occursin("FRED-MD", s)
            @test s == sprint(refs, :fred_md)

            @test !all(isnan, md.data[:, 1])
            @test size(md.data) == (804, 114)

            sub = md[:, ["INDPRO", "UNRATE"]]
            @test sub.source_refs == [:mccracken_ng2016] && nvars(sub) == 2
        end

        @testset "FRED-QD" begin
            qd = load_example(:fred_qd)
            @test qd isa TimeSeriesData{Float64}
            @test nobs(qd) == 268
            @test nvars(qd) == 226
            @test frequency(qd) == Quarterly
            @test occursin("FRED-QD", desc(qd))
            @test all(t -> 1 <= t <= 7, qd.tcode)

            # Commercial third-party series excluded (#932)
            qd_names = Set(varnames(qd))
            for forbidden in ("S&P 500", "S&P div yield", "S&P PE ratio",
                              "SPCS10RSA", "SPCS20RSA", "AAA", "BAA", "BAA10YM", "AAAFFM",
                              "MORTGAGE30US", "MORTG10YRx", "UMCSENTx", "VIXCLSx",
                              "USEPUINDXM", "NIKKEI225", "NASDAQCOM", "HWIx", "HWIURATIOx",
                              "OILPRICEx")
                @test !(forbidden in qd_names)
            end

            @test occursin("Gross Domestic Product", vardesc(qd, "GDPC1"))
            @test length(vardesc(qd)) == 226
            @test qd.source_refs == [:mccracken_ng2020]

            s = sprint(refs, qd)
            @test occursin("McCracken", s) && occursin("FRED-QD", s)
            @test size(qd.data) == (268, 226)
        end

        @testset "Dataset UTF-8 & License Metadata (#932)" begin
            data_dir = MacroEconometricModels._data_dir()
            for f in readdir(data_dir)
                endswith(f, ".toml") || continue
                bytes = read(joinpath(data_dir, f))
                @test isvalid(String, bytes)
            end
            pwt_raw = MacroEconometricModels.TOML.parsefile(joinpath(data_dir, "pwt.toml"))
            @test pwt_raw["metadata"]["license"] == "CC-BY-4.0"
            @test occursin("creativecommons.org/licenses/by/4.0", pwt_raw["metadata"]["license_url"])
            @test haskey(pwt_raw["metadata"], "modifications")
            @test isfile(joinpath(pkgdir(MacroEconometricModels), "DATA_LICENSES.md"))
            @test isfile(joinpath(pkgdir(MacroEconometricModels), "THIRD_PARTY_LICENSES.md"))
        end

        @testset "Penn World Table" begin
            pwt = load_example(:pwt)
            @test pwt isa PanelData{Float64}
            @test nobs(pwt) == 2812  # 38 countries × 74 years
            @test nvars(pwt) == 42
            @test ngroups(pwt) == 38
            @test isbalanced(pwt)
            @test frequency(pwt) == Yearly
            @test occursin("Penn World Table", desc(pwt))

            g = groups(pwt)
            @test length(g) == 38
            for c in ("AUS", "USA", "JPN", "DEU")
                @test c ∈ g
            end

            vn = varnames(pwt)
            for col in ("rgdpna", "pop", "emp", "hc", "avh", "xr")
                @test col ∈ vn
            end

            @test occursin("hours worked", vardesc(pwt, "avh"))
            @test occursin("GDP", vardesc(pwt, "rgdpna"))
            @test length(vardesc(pwt)) == 42
            @test pwt.source_refs == [:feenstra_etal2015]

            s = sprint(refs, pwt)
            @test occursin("Feenstra", s) && occursin("Penn World Table", s)
            @test s == sprint(refs, :pwt)
            @test size(pwt.data) == (2812, 42)

            usa = group_data(pwt, "USA")
            @test usa isa TimeSeriesData{Float64}
            @test nobs(usa) == 74 && nvars(usa) == 42
            @test usa.time_index[1] == 1950 && usa.time_index[end] == 2023
            @test usa.source_refs == [:feenstra_etal2015]

            rgdpna_idx = findfirst(==("rgdpna"), varnames(pwt))
            @test !all(isnan, pwt.data[:, rgdpna_idx])
            @test all(x -> !isnan(x) ? x > 0 : true, usa[:, "rgdpna"])

            aus = group_data(pwt, 1)
            @test aus isa TimeSeriesData{Float64} && nobs(aus) == 74
        end
    end

    @testset "Relocated MEMS_DATA_DIR override (#1044)" begin
        real_dir = MacroEconometricModels._data_dir()
        withenv("MEMS_DATA_DIR" => real_dir) do
            @test MacroEconometricModels._data_dir() == real_dir
            nile = load_example(:nile)
            @test nile isa TimeSeriesData{Float64}
        end
        withenv("MEMS_DATA_DIR" => joinpath(tempdir(), "mems_nonexistent_data_dir_1044")) do
            @test_throws DataValidationError MacroEconometricModels._data_dir()
        end
    end

    @testset "Wave 5B J5: bundled calendar dates & mpdta cohort_id" begin
        md = load_example(:fred_md)
        @test dates(md) isa Vector{Date}
        @test length(dates(md)) == nobs(md)
        @test first(dates(md)) == Date(1959, 1, 1) && last(dates(md)) == Date(2025, 12, 1)

        qd = load_example(:fred_qd)
        @test dates(qd) isa Vector{Date} && length(dates(qd)) == nobs(qd)
        @test first(dates(qd)) == Date(1959, 3, 1) && last(dates(qd)) == Date(2025, 12, 1)

        nile = load_example(:nile)
        @test dates(nile) isa Vector{Date} && length(dates(nile)) == 100
        @test first(dates(nile)) == Date(1871, 1, 1) && last(dates(nile)) == Date(1970, 1, 1)

        den = load_example(:denmark)
        @test dates(den) isa Vector{Date} && length(dates(den)) == 55
        @test first(dates(den)) == Date(1974, 1, 1) && last(dates(den)) == Date(1987, 7, 1)

        gnp = load_example(:gnp_hamilton)
        @test dates(gnp) isa Vector{Date} && length(dates(gnp)) == 135
        @test first(dates(gnp)) == Date(1951, 4, 1) && last(dates(gnp)) == Date(1984, 10, 1)

        mps = load_example(:mp_shocks)
        @test dates(mps) isa Vector{Date} && length(dates(mps)) == 240
        @test first(dates(mps)) == Date(1960, 1, 1) && last(dates(mps)) == Date(2019, 10, 1)

        mp = load_example(:mpdta)
        @test mp.cohort_id !== nothing
        @test length(mp.cohort_id) == nobs(mp)
        @test sort(unique(mp.cohort_id)) == [0, 2004, 2006, 2007]
    end
end
