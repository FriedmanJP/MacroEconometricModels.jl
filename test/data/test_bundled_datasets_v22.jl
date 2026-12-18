# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# V22-W5 (#1122 Part 1): Verification suite for the 6 public-domain (17 U.S.C. § 105)
# and CC-BY-4.0 empirical benchmark datasets (:bea_io / :bea_io_2017 / :bea_io_2022,
# :wiod_mrio, :frb_daily, :us_nsa / :us_nsa_q, :head_start_rd, :us_counties, :nls_wages).

using Test
using MacroEconometricModels
using Dates
using LinearAlgebra
using Random
using Statistics

const _W5_MEM = MacroEconometricModels

@testset "V22-W5 (#1122 Part 1): Bundled Public-Domain & CC-BY-4.0 Benchmark Datasets" begin

    @testset "1. UTF-8, TOML Validity, License Compliance & DATA_LICENSES.md Coverage" begin
        data_dir = _W5_MEM._data_dir()
        new_tomls = (
            "bea_io.toml",
            "wiod_mrio.toml",
            "frb_daily.toml",
            "us_nsa.toml",
            "head_start_rd.toml",
            "us_counties.toml",
            "nls_wages.toml",
        )
        forbidden_series = Set([
            "S&P 500", "S&P div yield", "S&P PE ratio", "SPCS10RSA", "SPCS20RSA",
            "AAA", "BAA", "BAA10YM", "AAAFFM", "MORTGAGE30US", "MORTG10YRx",
            "UMCSENTx", "VIXCLSx", "USEPUINDXM", "NIKKEI225", "NASDAQCOM",
            "HWI", "HWIx", "HWIURATIO", "HWIURATIOx", "OILPRICEx", "DCOILWTICO",
        ])

        lic_md = read(joinpath(pkgdir(MacroEconometricModels), "DATA_LICENSES.md"), String)
        @test occursin("CC-BY-4.0", lic_md)
        @test occursin("17 U.S.C.", lic_md)
        @test occursin("doi.org/10.1111/roie.12178", lic_md)
        @test occursin("doi.org/10.34894/XDTAUZ", lic_md)

        for fname in new_tomls
            fpath = joinpath(data_dir, fname)
            @test isfile(fpath)
            raw_bytes = read(fpath)
            @test isvalid(String, raw_bytes)
            @test 5_000 <= length(raw_bytes) <= 130_000
            parsed = _W5_MEM.TOML.parsefile(fpath)
            @test haskey(parsed, "metadata")
            meta = parsed["metadata"]
            @test haskey(meta, "license") && !isempty(String(meta["license"]))
            @test haskey(meta, "source") && !isempty(String(meta["source"]))
            @test occursin(fname, lic_md)
            if haskey(parsed, "variables")
                vnames = Set(String.(parsed["variables"]["names"]))
                @test isempty(intersect(vnames, forbidden_series))
            end
        end

        # Explicit CC-BY-4.0 attribution fields on WIOD MRIO
        wiod_raw = _W5_MEM.TOML.parsefile(joinpath(data_dir, "wiod_mrio.toml"))
        wiod_meta = wiod_raw["metadata"]
        @test wiod_meta["license"] == "CC-BY-4.0"
        @test occursin("creativecommons.org/licenses/by/4.0", String(wiod_meta["license_url"]))
        @test occursin("10.1111/roie.12178", String(wiod_meta["doi"]))
        @test occursin("10.34894/XDTAUZ", String(wiod_meta["dataset_doi"]))
        @test haskey(wiod_meta, "modifications") && !isempty(String(wiod_meta["modifications"]))

        # Bibliographic refs(:key) across all 4 formats for every new dataset symbol
        new_keys = (
            :bea_io, :bea_io_2017, :bea_io_2022, :wiod_mrio,
            :frb_daily, :us_nsa, :us_nsa_q,
            :head_start_rd, :us_counties, :nls_wages,
        )
        for k in new_keys
            @test haskey(_W5_MEM._EXAMPLE_DATASETS, k)
            for fmt in (:text, :latex, :bibtex, :html)
                txt = sprint(io -> refs(io, k; format=fmt))
                @test !isempty(strip(txt))
            end
        end
    end

    @testset "2. :bea_io (US BEA 15-Sector IO Accounts 2017 & 2022 + Downstream IO Suite)" begin
        io22 = load_example(:bea_io)
        io22_kw = load_example(:bea_io; year=2022)
        io22_alias = load_example(:bea_io_2022)
        io17 = load_example(:bea_io; year=2017)
        io17_alias = load_example(:bea_io_2017)

        @test io22 isa IOData{Float64}
        @test io17 isa IOData{Float64}
        @test io22.year == 2022 && io22_kw.year == 2022 && io22_alias.year == 2022
        @test io17.year == 2017 && io17_alias.year == 2017
        @test io22.Z == io22_kw.Z == io22_alias.Z
        @test io17.Z == io17_alias.Z

        # Keyword validation error paths
        @test_throws ArgumentError load_example(:bea_io; year=1999)
        @test_throws ArgumentError load_example(:bea_io_2017; year=2022)
        @test_throws ArgumentError load_example(:bea_io_2022; year=2017)
        @test_throws ArgumentError load_example(:bea_io; frequency=:quarterly)

        for io in (io17, io22)
            @test length(io.sectors) == 15
            @test io.regions == ["USA"]
            @test io.va_cats == ["Compensation", "Net Production Taxes", "Gross Operating Surplus"]
            @test io.fd_cats == [
                "PCE", "Fixed Investment", "Change in Private Inventories",
                "Exports", "Imports", "Government",
            ]
            @test size(io.Z) == (15, 15)
            @test size(io.Y) == (15, 6)
            @test size(io.va) == (3, 15)
            @test all(>=(0.0), io.Z)
            @test all(>(0.0), io.x)

            # Naturally signed Change in Private Inventories (col 3) & competitive Imports (col 5)
            inv_col = io.Y[:, 3]
            @test any(<(0.0), inv_col) && any(>(0.0), inv_col)
            @test any(<(0.0), io.Y[:, 5])

            # Flow conservation: Z*1 + Y*1 == x and 1'*Z + 1'*va == x'
            row_tot = vec(sum(io.Z; dims=2)) .+ vec(sum(io.Y; dims=2))
            col_tot = vec(sum(io.Z; dims=1)) .+ vec(sum(io.va; dims=1))
            @test isapprox(row_tot, io.x; rtol=1e-10, atol=1e-6)
            @test isapprox(col_tot, io.x; rtol=1e-10, atol=1e-6)

            # Hawkins-Simon productivity condition: spectral radius ρ(A) < 1
            A = technical_coefficients(io)
            rho = maximum(abs, eigvals(A))
            @test 0.3 < rho < 0.85

            # Authentic EPA CO2 and BLS employment satellite accounts
            @test haskey(io.extensions, "CO2") && haskey(io.extensions, "employment")
            @test size(io.extensions["CO2"].F) == (1, 15)
            @test size(io.extensions["employment"].F) == (1, 15)
            @test all(>(0.0), io.extensions["CO2"].F)
            @test all(>(0.0), io.extensions["employment"].F)
        end

        # Nominal US gross output expanded meaningfully from 2017 to 2022
        @test sum(io22.x) > 1.2 * sum(io17.x)

        # Leontief, Ghosh, Multipliers, Linkages & Environmental Footprints
        leo = leontief(io22)
        gho = ghosh(io22)
        mult = io_multipliers(io22)
        lnk = io_linkages(io22)
        fp_co2 = io_footprint(io22, "CO2")
        @test all(>=(0.0), leo.L)
        @test all(>=(0.0), gho.G)
        @test all(>(1.0), vec(sum(leo.L; dims=1)))
        @test length(lnk.backward) == 15 && length(lnk.forward) == 15
        @test all(>(1.0), lnk.backward)
        @test isapprox(mean(lnk.Ui), 1.0; atol=1e-10)
        @test isapprox(mean(lnk.Uj), 1.0; atol=1e-10)
        # Production-side total CO2 equals net consumption-based footprint across FD categories
        @test isapprox(sum(fp_co2.total), sum(io22.extensions["CO2"].F); rtol=1e-8)
        @test !isempty(sprint(refs, io22)) && !isempty(sprint(refs, leo))

        # Structural Decomposition Analysis (2017 -> 2022 output & CO2 emissions)
        sda_out = sda(io17, io22)
        @test isapprox(sda_out.effects[:technology] .+ sda_out.effects[:final_demand],
                       sda_out.total; rtol=1e-9, atol=1e-6)
        @test isapprox(sda_out.total, io22.x .- io17.x; rtol=1e-9, atol=1e-6)
        @test maximum(abs, sda_out.residual) < 1e-6

        sda_co2 = sda(io17, io22; on="CO2")
        co2_sum = sda_co2.effects[:intensity] .+ sda_co2.effects[:technology] .+ sda_co2.effects[:final_demand]
        @test isapprox(co2_sum, sda_co2.total; rtol=1e-9, atol=1e-6)

        # RAS (nonnegative Z update) & GRAS (signed matrix with inventory changes)
        u22 = vec(sum(io22.Z; dims=2))
        v22 = vec(sum(io22.Z; dims=1))
        ras_res = ras(io17.Z, u22, v22; tol=1e-7)
        @test ras_res.converged
        @test isapprox(vec(sum(ras_res.X; dims=2)), u22; rtol=1e-7)
        @test isapprox(vec(sum(ras_res.X; dims=1)), v22; rtol=1e-7)

        M17_signed = hcat(io17.Z, io17.Y[:, [1, 3]])
        M22_signed = hcat(io22.Z, io22.Y[:, [1, 3]])
        @test any(<(0.0), M17_signed)
        gras_res = gras(M17_signed, vec(sum(M22_signed; dims=2)), vec(sum(M22_signed; dims=1)); tol=1e-7)
        @test gras_res.converged
        @test isapprox(vec(sum(gras_res.X; dims=2)), vec(sum(M22_signed; dims=2)); rtol=1e-7)
        @test isapprox(vec(sum(gras_res.X; dims=1)), vec(sum(M22_signed; dims=1)); rtol=1e-7)

        # Baqaee-Farhi Production Network, Nonlinear Equilibrium & Misallocation
        net = production_network(io22; theta=0.9, sigma=0.6)
        @test net.n == 15
        @test sum(net.lambda) > 1.5  # aggregate Domar sum exceeds 1 due to intermediate inputs
        eq = bf_equilibrium(net; dlogA=fill(0.01, 15))
        @test eq.converged
        @test eq.dlogY > 0.015       # Hulten network amplification > 1%

        net_dist = production_network(io22; mu=vcat(fill(1.10, 5), fill(1.02, 10)))
        mis = bf_misallocation(net_dist)
        @test isfinite(mis.distance) && mis.distance >= -1e-10
        @test isfinite(mis.second_order) && mis.second_order >= -1e-10
    end

    @testset "3. :wiod_mrio (Timmer et al. 2015 CC-BY-4.0 Global MRIO & KWW GVC Suite)" begin
        mrio = load_example(:wiod_mrio)
        @test mrio isa IOData{Float64}
        @test mrio.year == 2009
        @test mrio.regions == ["USA", "CHN", "EUR", "JPN", "ROW"]
        @test length(mrio.sectors) == 30
        @test length(mrio.fd_cats) == 15
        @test mrio.va_cats == ["Labor", "Capital"]
        @test size(mrio.Z) == (30, 30)
        @test size(mrio.Y) == (30, 15)
        @test size(mrio.va) == (2, 30)

        # Flow conservation & Hawkins-Simon productivity
        @test isapprox(vec(sum(mrio.Z; dims=2)) .+ vec(sum(mrio.Y; dims=2)), mrio.x; rtol=1e-10, atol=1e-6)
        @test isapprox(vec(sum(mrio.Z; dims=1)) .+ vec(sum(mrio.va; dims=1)), mrio.x; rtol=1e-10, atol=1e-6)
        @test 0.4 < maximum(abs, eigvals(technical_coefficients(mrio))) < 0.9
        @test haskey(mrio.extensions, "CO2") && haskey(mrio.extensions, "employment")

        # Bilateral trade, Vertical Specialization & KWW (2014) 9-term export decomposition
        bt_cu = bilateral_trade(mrio, "CHN", "USA")
        bt_ue = bilateral_trade(mrio, "USA", "EUR")
        @test bt_cu.total > 0.0 && isapprox(bt_cu.intermediate + bt_cu.final, bt_cu.total; rtol=1e-10)
        @test bt_ue.total > 0.0 && isapprox(bt_ue.intermediate + bt_ue.final, bt_ue.total; rtol=1e-10)

        vs_chn = vertical_specialization(mrio, "CHN")
        @test 0.05 < vs_chn.vs_share < 0.60
        @test isapprox(vs_chn.vs + vs_chn.domestic_content, vs_chn.gross_exports; rtol=1e-10)

        for reg in ("USA", "CHN", "EUR", "JPN")
            ed = export_decomposition(mrio, reg)
            @test ed.region == reg
            @test length(ed.terms) == 9
            @test ed.gross_exports > 0.0
            @test isapprox(sum(ed.terms), ed.gross_exports; rtol=1e-8)
            @test isapprox(ed.dva + ed.rdv + ed.fva + ed.pdc, ed.gross_exports; rtol=1e-8)
            @test 0.4 < ed.vax_ratio < 1.0
            @test size(ed.by_sector) == (6, 4)
            @test isapprox(vec(sum(ed.by_sector; dims=1)), [ed.dva, ed.rdv, ed.fva, ed.pdc]; rtol=1e-8)
        end

        # Regional CO2 footprint: global production emissions == global consumption emissions
        reg_fp = io_footprint(mrio, "CO2"; by=:region)
        @test reg_fp.regions == ["USA", "CHN", "EUR", "JPN", "ROW"]
        @test isapprox(sum(reg_fp.production), sum(reg_fp.consumption); rtol=1e-8)
        # China is a net exporter of embodied CO2 while USA/EUR are net importers in 2009 WIOD
        @test reg_fp.production[1, 2] > reg_fp.consumption[1, 2]
        @test reg_fp.consumption[1, 1] > reg_fp.production[1, 1]

        # MRIO regional aggregation preserves accounting balance
        agg = io_aggregate(mrio; region_map=Dict("CHN" => "EastAsia", "JPN" => "EastAsia"))
        @test agg.regions == ["USA", "EastAsia", "EUR", "ROW"]
        @test size(agg.Z) == (24, 24) && size(agg.Y) == (24, 12)
        @test isapprox(vec(sum(agg.Z; dims=2)) .+ vec(sum(agg.Y; dims=2)), agg.x; rtol=1e-9)

        # Legacy textbook :wiot remains intact
        wiot = load_example(:wiot)
        @test size(wiot.Z) == (2, 2)
    end

    @testset "4. :frb_daily (FRB H.10 Daily FX & H.15 Treasury Yields + GARCH/FIGARCH)" begin
        frb = load_example(:frb_daily)
        @test frb isa TimeSeriesData{Float64}
        @test frequency(frb) == Daily
        @test nobs(frb) == 1743
        @test nvars(frb) == 7
        @test varnames(frb) == ["DEXUSEU", "DEXJPUS", "DEXUSUK", "DEXSZUS", "DGS3MO", "DGS2", "DGS10"]
        @test frb.tcode == [5, 5, 5, 5, 2, 2, 2]
        @test !any(isnan, frb.data)
        @test all(>(0.0), frb.data[:, 1:4])
        @test dates(frb) isa Vector{Date}
        @test first(dates(frb)) == Date(2019, 1, 2)
        @test last(dates(frb)) == Date(2025, 12, 31)
        @test issorted(dates(frb))
        @test occursin("Euro", vardesc(frb, "DEXUSEU"))
        @test occursin("10-Year", vardesc(frb, "DGS10"))
        @test occursin("Federal Reserve", sprint(refs, frb))
        @test_throws ArgumentError load_example(:frb_daily; year=2022)
        @test_throws ArgumentError load_example(:frb_daily; frequency=:monthly)

        # Daily EUR/USD percentage log returns -> GARCH(1,1), GJR-GARCH(1,1), FIGARCH(1,d,1)
        r_eur = 100.0 .* diff(log.(frb[:, "DEXUSEU"]))
        g11 = estimate_garch(r_eur, 1, 1)
        gjr = estimate_gjr_garch(r_eur, 1, 1)
        fig = estimate_figarch(r_eur, 1, 1)
        @test isfinite(g11.loglik) && all(>(0.0), g11.conditional_variance)
        @test isfinite(gjr.loglik) && all(>(0.0), gjr.conditional_variance)
        @test isfinite(fig.loglik) && all(>(0.0), fig.conditional_variance)
        @test 0.0 < fig.d < 1.0
    end

    @testset "5. :us_nsa & :us_nsa_q (Census Monthly & BEA Quarterly NSA + X-13/SARIMA/HEGY)" begin
        nsa_m = load_example(:us_nsa)
        nsa_m2 = load_example(:us_nsa; frequency=:monthly)
        nsa_q = load_example(:us_nsa; frequency=:quarterly)
        nsa_q2 = load_example(:us_nsa_q)

        @test nsa_m isa TimeSeriesData{Float64}
        @test nsa_q isa TimeSeriesData{Float64}
        @test frequency(nsa_m) == Monthly && frequency(nsa_m2) == Monthly
        @test frequency(nsa_q) == Quarterly && frequency(nsa_q2) == Quarterly
        @test nsa_m.data == nsa_m2.data
        @test nsa_q.data == nsa_q2.data

        @test nobs(nsa_m) == 408 && nvars(nsa_m) == 2
        @test varnames(nsa_m) == ["RSXFSN", "HOUSTNSA"]
        @test !any(isnan, nsa_m.data) && all(>(0.0), nsa_m.data)
        @test first(dates(nsa_m)) == Date(1992, 1, 1) && last(dates(nsa_m)) == Date(2025, 12, 1)

        @test nobs(nsa_q) == 96 && nvars(nsa_q) == 1
        @test varnames(nsa_q) == ["ND000334Q"]
        @test !any(isnan, nsa_q.data) && all(>(0.0), nsa_q.data)
        @test first(dates(nsa_q)) == Date(2002, 1, 1) && last(dates(nsa_q)) == Date(2025, 10, 1)

        @test_throws ArgumentError load_example(:us_nsa; frequency=:daily)
        @test_throws ArgumentError load_example(:us_nsa_q; frequency=:monthly)

        # X-13ARIMA-SEATS on monthly retail sales (last 15 years for speed) & quarterly real GDP
        x13_m = filter_x13(nsa_m[(end - 179):end, "RSXFSN"]; frequency=12, outliers=false)
        x13_q = filter_x13(nsa_q[:, "ND000334Q"]; frequency=4, outliers=false)
        @test length(x13_m.adjusted) == 180 && all(isfinite, x13_m.adjusted)
        @test length(x13_q.adjusted) == 96 && all(isfinite, x13_q.adjusted)
        # Seasonal adjustment dampens raw December retail spikes / Q4 GDP seasonality
        @test std(diff(log.(x13_m.adjusted))) < std(diff(log.(nsa_m[(end - 179):end, "RSXFSN"])))
        @test std(diff(log.(x13_q.adjusted))) < std(diff(log.(nsa_q[:, "ND000334Q"])))

        # Airline SARIMA(0,1,1)(0,1,1)_12 & HEGY quarterly seasonal unit-root test
        sar = estimate_sarima(log.(nsa_m[(end - 179):end, "RSXFSN"]), 0, 1, 1, 0, 1, 1, 12)
        @test isfinite(sar.loglik)
        hegy = test_hegy(log.(nsa_q[:, "ND000334Q"]); frequency=4)
        @test isfinite(hegy.t_zero) && isfinite(hegy.t_nyquist) && isfinite(hegy.F_seasonal)
    end

    @testset "6. :head_start_rd (Ludwig & Miller 2007 Sharp & Fuzzy RD Benchmark)" begin
        hs = load_example(:head_start_rd)
        @test hs isa CrossSectionData{Float64}
        @test nobs(hs) == 639
        @test nvars(hs) == 10
        @test !any(isnan, hs.data)
        for col in ("povrate60", "mort_hs", "mort_injury", "mort_pre", "assist", "hs_spend_68", "hs_part_72")
            @test col in varnames(hs)
        end
        @test occursin("Ludwig", sprint(refs, hs))

        # County identifiers preserved in TOML metadata table
        hs_raw = _W5_MEM.TOML.parsefile(joinpath(_W5_MEM._data_dir(), "head_start_rd.toml"))
        @test length(hs_raw["counties"]["oldcode"]) == 639
        @test length(hs_raw["counties"]["labels"]) == 639
        @test hs_raw["metadata"]["cutoff"] == 59.1984

        # Sharp RD: Ludwig & Miller (2007, Table III) h=9 uniform-kernel negative mortality jump
        rd_lm = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=59.1984, h=9.0, kernel=:uniform)
        @test rd_lm.design == :sharp
        @test -3.0 < rd_lm.tau_conventional < -1.0
        @test rd_lm.n_left > 200 && rd_lm.n_right > 150

        # CCT automatic MSE-optimal sharp RD
        rd_cct = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=59.1984)
        @test rd_cct.design == :sharp
        @test rd_cct.tau_conventional < 0.0 && isfinite(rd_cct.se_robust)

        # Fuzzy RD using actual 1968 NARA OEO Head Start funding per 4-year-old
        rd_fuz = estimate_rdd(hs, :mort_hs, :povrate60; cutoff=59.1984, fuzzy=hs[:, "hs_spend_68"])
        @test rd_fuz.design == :fuzzy
        @test rd_fuz.first_stage !== nothing && rd_fuz.first_stage > 50.0
        @test isfinite(rd_fuz.tau_conventional) && isfinite(rd_fuz.se_robust)
    end

    @testset "7. :us_counties & :nls_wages (Count Exposure, Spatial Conley, Wild Cluster & Hausman-Taylor)" begin
        # --- :us_counties ---
        cnty = load_example(:us_counties)
        @test cnty isa CrossSectionData{Float64}
        @test nobs(cnty) == 238
        @test nvars(cnty) == 9
        @test !any(isnan, cnty.data)
        for col in ("establishments", "mfg_plants", "population", "log_pc_income",
                    "unemp_rate", "lat", "lon", "land_area", "state_fips")
            @test col in varnames(cnty)
        end
        # Contiguous US bounding box for authentic Gazetteer degrees
        @test all(x -> 24.0 <= x <= 50.0, cnty[:, "lat"])
        @test all(x -> -126.0 <= x <= -66.0, cnty[:, "lon"])
        @test length(unique(Int.(cnty[:, "state_fips"]))) >= 45

        # Negative Binomial count regression with county population exposure
        nb = estimate_negbin(cnty, :mfg_plants, [:log_pc_income, :unemp_rate];
                             exposure=cnty[:, "population"])
        @test nb.converged
        @test nb.alpha > 0.0
        @test all(isfinite, nb.beta) && all(>(0.0), sqrt.(diag(nb.vcov_mat)))

        # OLS + Haversine spatial HAC (Conley 1999) + state-clustered wild bootstrap
        ols_c = estimate_reg(cnty, :log_pc_income, [:unemp_rate, :land_area])
        coords = hcat(cnty[:, "lat"], cnty[:, "lon"])
        res_conley = conley_se(ols_c; coords=coords, cutoff=250.0, metric=:haversine)
        @test length(res_conley.se) == 3 && all(x -> isfinite(x) && x > 0.0, res_conley.se)

        wcb = wild_cluster_bootstrap(ols_c, :unemp_rate;
                                     clusters=Int.(cnty[:, "state_fips"]),
                                     n_boot=199, ci=false, rng=Xoshiro(1122))
        @test wcb.n_clusters >= 45
        @test 0.0 <= wcb.p_value <= 1.0

        # --- :nls_wages ---
        nls = load_example(:nls_wages)
        @test nls isa PanelData{Float64}
        @test nobs(nls) == 1920
        @test ngroups(nls) == 320
        @test isbalanced(nls)
        @test nvars(nls) == 10
        @test !any(isnan, nls.data)
        for col in ("lwage", "exper", "tenure", "union", "hours", "south", "married", "age", "educ", "black")
            @test col in varnames(nls)
        end
        @test occursin("Longitudinal", sprint(refs, nls))

        # Verify strict within-individual constancy of time-invariant educ & black
        educ_v = nls[:, "educ"]
        black_v = nls[:, "black"]
        for g in 1:ngroups(nls)
            idx = (6 * (g - 1) + 1):(6 * g)
            @test allequal(educ_v[idx])
            @test allequal(black_v[idx])
        end

        # Hausman-Taylor (1981) identifying return to time-invariant schooling
        ht = estimate_panel_iv(nls, :lwage,
                               [:exper, :hours, :south, :married],
                               [:tenure, :union];
                               model=:hausman_taylor,
                               time_invariant_exog=[:black],
                               time_invariant_endog=[:educ])
        @test ht.method == :hausman_taylor
        @test ht.n_obs == 1920 && ht.n_groups == 320
        @test ht.first_stage_f > 10.0
        educ_pos = findfirst(==("educ"), ht.varnames)
        @test educ_pos !== nothing && 0.05 < ht.beta[educ_pos] < 0.20

        # Standard FE-IV and RE-IV with external age instrument for tenure
        fe_iv = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure], [:age]; model=:fe)
        re_iv = estimate_panel_iv(nls, :lwage, [:union, :south, :married], [:tenure], [:age]; model=:re)
        @test fe_iv.method == :fe_iv && fe_iv.first_stage_f > 10.0 && all(isfinite, fe_iv.beta)
        @test re_iv.method == :re_iv && re_iv.first_stage_f > 10.0 && all(isfinite, re_iv.beta)
    end
end
