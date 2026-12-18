# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Example dataset loader for MacroEconometricModels.jl.

Loads built-in datasets stored as TOML files in the `data/` directory.
"""


# Data directory (package root / data), resolved at RUNTIME on every call — never
# frozen at precompile time. Baking the depot path into a sysimage breaks
# `load_example` in installed sysimages (#869); `MEMS_DATA_DIR` lets relocated
# PackageCompiler standalone bundles stage `data/` explicitly (#1044).
function _data_dir()
    override = strip(get(ENV, "MEMS_DATA_DIR", ""))
    if !isempty(override)
        isdir(override) || throw(DataValidationError(
            "MEMS_DATA_DIR points to a non-existent directory: $override"))
        return override
    end
    root = pkgdir(@__MODULE__)
    if root === nothing
        throw(DataValidationError(
            "load_example: package data directory unavailable (pkgdir returned nothing; set MEMS_DATA_DIR in relocated standalone builds)."))
    end
    return joinpath(root, "data")
end

# Available datasets — maps name to (filename, type)
const _EXAMPLE_DATASETS = Dict{Symbol, Tuple{String, Symbol}}(
    :fred_md => ("fred_md.toml", :timeseries),
    :fred_qd => ("fred_qd.toml", :timeseries),
    :pwt => ("pwt.toml", :panel),
    :ddcg => ("ddcg.toml", :panel),
    :mpdta => ("mpdta.toml", :panel),
    :wiot => ("wiot.toml", :io),
    :nile => ("nile.toml", :timeseries),  # EV-13 (#421); shared with EV-37
    :mroz => ("mroz.toml", :crosssection),  # EV-18 (#426): Mroz (1987) labor supply
    # EV-07 (#415): Hamilton (1989) GNP growth
    :gnp_hamilton => ("gnp_hamilton.toml", :timeseries),
    # EV-40 (#448): Brownlee (1965) stack loss
    :stackloss => ("stackloss.toml", :crosssection),
    # EV-35 (#443): Grunfeld (1958) 10-firm investment panel
    :grunfeld => ("grunfeld.toml", :panel),
    # EV-38 (#446): Johansen & Juselius (1990) Danish money demand
    :denmark => ("denmark.toml", :timeseries),
    # CF-20 (#400): US monetary panel + published policy-shock series
    :mp_shocks => ("mp_shocks.toml", :timeseries),
    # V22-W5 (#1122): Public-domain (17 U.S.C. § 105) & CC-BY-4.0 empirical benchmarks
    :bea_io => ("bea_io.toml", :io),
    :bea_io_2017 => ("bea_io.toml", :io),
    :bea_io_2022 => ("bea_io.toml", :io),
    :wiod_mrio => ("wiod_mrio.toml", :io),
    :frb_daily => ("frb_daily.toml", :timeseries),
    :us_nsa => ("us_nsa.toml", :timeseries),
    :us_nsa_q => ("us_nsa.toml", :timeseries),
    :head_start_rd => ("head_start_rd.toml", :crosssection),
    :us_counties => ("us_counties.toml", :crosssection),
    :nls_wages => ("nls_wages.toml", :panel),
)

# Parse frequency string to Frequency enum
function _parse_frequency(s::String)
    s == "Monthly"   && return Monthly
    s == "Quarterly" && return Quarterly
    s == "Yearly"    && return Yearly
    s == "Daily"     && return Daily
    return Other
end

function _normalize_frequency_kw(f)
    f === nothing && return nothing
    f isa Frequency && return f
    if f isa Symbol || f isa AbstractString
        s = lowercase(strip(String(f)))
        s in ("monthly", "m")           && return Monthly
        s in ("quarterly", "q")         && return Quarterly
        s in ("yearly", "annual", "y")  && return Yearly
        s in ("daily", "d")             && return Daily
    end
    throw(ArgumentError(
        "Unsupported frequency keyword $(repr(f)). Expected :monthly or :quarterly (or Monthly / Quarterly)."))
end

"""
    load_example(name::Symbol; year=nothing, frequency=nothing) -> AbstractMacroData

Load a built-in empirical or textbook benchmark dataset.

# Keyword Arguments
- `year::Union{Integer,Nothing}=nothing` — select a reference year for multi-year Input-Output
  datasets (`:bea_io` supports `year=2017` and `year=2022`, defaulting to `2022`).
- `frequency::Union{Symbol,Frequency,Nothing}=nothing` — select a sampling frequency for
  multi-frequency seasonal datasets (`:us_nsa` defaults to `:monthly` and supports
  `frequency=:quarterly`).

# Available Datasets
- `:fred_md` — FRED-MD Monthly Database, January 2026 vintage (US federal public-domain subset:
  114 variables × 804 months; commercial third-party series excluded, see `DATA_LICENSES.md`) → `TimeSeriesData`
- `:fred_qd` — FRED-QD Quarterly Database, January 2026 vintage (US federal public-domain subset:
  226 variables × 268 quarters; commercial third-party series excluded, see `DATA_LICENSES.md`) → `TimeSeriesData`
- `:frb_daily` — Federal Reserve Board H.10 daily spot FX rates (`DEXUSEU`, `DEXJPUS`, `DEXUSUK`,
  `DEXSZUS`) and H.15 daily Constant Maturity US Treasury yields (`DGS3MO`, `DGS2`, `DGS10`),
  2019–2025 (1,743 trading days, `Daily`, ISO `"YYYY-MM-DD"` dates; 17 U.S.C. § 105) → `TimeSeriesData`
- `:us_nsa` / `:us_nsa_q` — US Federal Not-Seasonally-Adjusted seasonal benchmark (17 U.S.C. § 105):
  `load_example(:us_nsa)` (or `frequency=:monthly`) returns US Census monthly NSA Retail Sales
  (`RSXFSN`) and NSA Housing Starts (`HOUSTNSA`), 1992M01–2025M12 (408 months) → `TimeSeriesData`;
  `load_example(:us_nsa; frequency=:quarterly)` and `load_example(:us_nsa_q)` return BEA NIPA
  Table 8.1.6 quarterly NSA Real GDP (`ND000334Q`), 2002Q1–2025Q4 (96 quarters) → `TimeSeriesData`
- `:bea_io` / `:bea_io_2017` / `:bea_io_2022` — Primary single-country Input-Output benchmark:
  US Bureau of Economic Analysis 15-Sector Industry-by-Industry IO Accounts for `2017` and `2022`
  (3 value-added components: `Compensation`, `Net Production Taxes`, `Gross Operating Surplus`;
  6 final-demand categories including naturally signed `Change in Private Inventories` for GRAS;
  paired with BLS sectoral `employment` and EPA sectoral `CO2` satellite accounts; 17 U.S.C. § 105).
  `load_example(:bea_io)` returns `2022` by default; pass `year=2017` or `year=2022` (or use
  `:bea_io_2017` / `:bea_io_2022`) → `IOData`
- `:wiod_mrio` — Primary global Multi-Regional Input-Output (MRIO) benchmark: World Input-Output
  Database (Timmer et al. 2015, CC-BY-4.0) 5-region (`USA`, `CHN`, `EUR`, `JPN`, `ROW`) × 6-sector
  table (`30 × 30` `Z`, `30 × 15` destination-blocked `Y`, `2 × 30` `Labor`/`Capital` `va`, plus
  `CO2` and `employment` satellite accounts) for GVC / Koopman–Wang–Wei export decomposition and
  regional environmental footprints → `IOData`
- `:wiot` — Pedagogical two-sector hypothetical input-output table (Miller & Blair 2009,
  Table 2.3), retained for textbook unit examples (`:bea_io` and `:wiod_mrio` are the primary
  empirical IO/MRIO benchmarks) → `IOData`. See [`IOData`](@ref).
- `:pwt` — Penn World Table 10.01 (CC-BY-4.0), 38 OECD countries
  (42 variables × 74 years, 1950–2023) → `PanelData`
- `:ddcg` — Acemoglu et al. (2019) Democracy-GDP Panel
  (2 variables × 9,384 obs, 184 countries × 51 years) → `PanelData`
- `:mpdta` — Callaway & Sant'Anna (2021) Minimum Wage Panel
  (3 variables × 2,500 obs, 500 counties × 5 years) → `PanelData`
- `:nls_wages` — US Bureau of Labor Statistics National Longitudinal Survey of Young Women
  public-use wage panel (320 individuals × 6 post-schooling waves = 1,920 obs, 1980–1988;
  time-varying `lwage`, `exper`, `tenure`, `union`, `hours`, `south`, `married`, `age` plus
  time-invariant `educ` and `black` for Hausman–Taylor and FE/RE panel IV; 17 U.S.C. § 105) → `PanelData`
- `:head_start_rd` — Ludwig & Miller (2007, *QJE*) US County Head Start Regression Discontinuity
  benchmark (639 complete-case counties around the `59.1984%` 1960 Census poverty cutoff; NCHS
  post-Head-Start child mortality `mort_hs`, injury & pre-program placebos `mort_injury` / `mort_pre`,
  sharp OEO eligibility `assist`, and NARA OEO Head Start funding/participation `hs_spend_68` /
  `hs_part_72` supporting both sharp and fuzzy RD; 17 U.S.C. § 105) → `CrossSectionData`
- `:us_counties` — US County Business, Spatial & Labor-Market Cross-Section, 2022 (238 counties
  across 48 contiguous states + DC; Census CBP `establishments` and `mfg_plants`, BEA `population`
  exposure and `log_pc_income`, BLS LAUS `unemp_rate`, Census Gazetteer centroid `lat`/`lon` for
  Haversine `conley_se`, and `state_fips` clusters for `wild_cluster_bootstrap`; 17 U.S.C. § 105) → `CrossSectionData`
- `:nile` — Annual flow of the river Nile at Aswan, 1871–1970
  (100 obs, 10^8 m^3) → `TimeSeriesData`
- `:mroz` — Mroz (1987) female labor-supply extract (753 obs × 22 vars;
  `lwage`/`wage` are `NaN` for the 325 non-participants) → `CrossSectionData`.
  Used for the Heckman selection model.
- `:gnp_hamilton` — Hamilton (1989) US real GNP growth, 1951Q2–1984Q4
  (135 obs, 100×quarterly log-diff) → `TimeSeriesData`. The canonical
  Markov-switching AR business-cycle dataset.
- `:stackloss` — Brownlee (1965) stack-loss plant data (21 obs × 4 vars:
  Air.Flow, Water.Temp, Acid.Conc., stack.loss) → `CrossSectionData`.
  The canonical robust-regression outlier example.
- `:grunfeld` — Grunfeld (1958) investment panel: 10 firms × 20 years (1935–1954),
  variables `invest`, `value`, `capital` → `PanelData`. The canonical SUR/3SLS
  dataset; General Electric and Westinghouse form the classic Zellner (1962)
  two-equation system.
- `:denmark` — Johansen & Juselius (1990) Danish money demand, 1974Q1–1987Q3
  (55 obs × 5 vars: `LRM`, `LRY`, `LPY`, `IBO`, `IDE`) → `TimeSeriesData`.
  The canonical cointegration money-demand dataset for VECM restriction testing
  (public domain; ships with R `urca`).
- `:mp_shocks` — US quarterly monetary panel, 1960Q1–2019Q4 (240 obs × 8 vars),
  from the McKay & Wolf (2023, ECMA) published data appendix → `TimeSeriesData`.
  Macro block: `ygap` (HP-filtered log real GDP gap, %; from 1969Q1), `infl`
  (GDP-deflator inflation, 400×Δlog, %), `ffr` (federal funds rate, %), `lpcom`
  (log commodity prices). Shock block (**`NaN` outside each series' published
  sample — NaN is NOT zero; zero is a valid shock value**): `rr` (Romer–Romer
  narrative, Wieland–Yang update, 1969Q1–2007Q4), `mp1` (Gertler–Karadi
  tight-window HF surprise, 1988Q4–2012Q2), `ad` (Aruoba–Drechsel, 1982Q4–2008Q3),
  `bzk_ist` (Ben Zeev–Khan IST news — the McKay–Wolf baseline *non-policy* shock,
  through 2012Q1). Raw units are kept; transformations (demeaning, filtering)
  belong in examples. Zero-filling shock gaps is an estimation-time choice
  (the CMW IV-zero convention), not a data property.

For time series datasets, the returned `TimeSeriesData` includes variable names,
transformation codes, frequency, per-variable descriptions (via `vardesc`),
dataset description (via `desc`), and bibliographic references (via `refs`).

For panel datasets, the returned `PanelData` includes entity/country identifiers as
groups, year identifiers as time index, variable descriptions, and references.

# Examples
```julia
# Load FRED-MD (114 US federal public-domain series)
md = load_example(:fred_md)
nobs(md)       # 804
nvars(md)      # 114
desc(md)       # "FRED-MD Monthly Database, January 2026 Vintage (McCracken & Ng 2016)"
vardesc(md, "INDPRO")  # "IP Index"
refs(md)       # McCracken & Ng (2016)

# Load US BEA 15-Sector IO Accounts (2022 default, or 2017) & WIOD Global MRIO
io22 = load_example(:bea_io)
io17 = load_example(:bea_io; year=2017)
mrio = load_example(:wiod_mrio)

# Load US NSA Monthly Retail/Housing and Quarterly Real GDP
nsa_m = load_example(:us_nsa)
nsa_q = load_example(:us_nsa; frequency=:quarterly)

# Load Penn World Table (panel data)
pwt = load_example(:pwt)
```
"""
function load_example(name::Symbol;
                      year::Union{Integer,Nothing}=nothing,
                      frequency=nothing)
    haskey(_EXAMPLE_DATASETS, name) || throw(ArgumentError(
        "Unknown dataset :$name. Available: $(sort(collect(keys(_EXAMPLE_DATASETS))))"))

    filename, dtype = _EXAMPLE_DATASETS[name]
    toml_file = joinpath(_data_dir(), filename)
    isfile(toml_file) || throw(DataValidationError(
        "load_example: dataset file not found at '$toml_file'."))

    d = TOML.parsefile(toml_file)
    freq_req = _normalize_frequency_kw(frequency)

    if dtype == :io
        freq_req === nothing || throw(ArgumentError(
            "Keyword `frequency` is not supported for Input-Output dataset :$name."))
        yr_eff = if name == :bea_io_2017
            (year === nothing || Int(year) == 2017) || throw(ArgumentError(
                "Dataset :bea_io_2017 fixes year=2017; call load_example(:bea_io; year=$year) instead."))
            2017
        elseif name == :bea_io_2022
            (year === nothing || Int(year) == 2022) || throw(ArgumentError(
                "Dataset :bea_io_2022 fixes year=2022; call load_example(:bea_io; year=$year) instead."))
            2022
        else
            year === nothing ? nothing : Int(year)
        end
        return _load_io_example(d; year=yr_eff)
    end

    year === nothing || throw(ArgumentError(
        "Keyword `year` is only supported for multi-year Input-Output datasets (e.g. :bea_io); got :$name."))

    if dtype == :panel
        freq_req === nothing || throw(ArgumentError(
            "Keyword `frequency` is not supported for panel dataset :$name."))
        return _load_panel_example(d)
    elseif dtype == :crosssection
        freq_req === nothing || throw(ArgumentError(
            "Keyword `frequency` is not supported for cross-sectional dataset :$name."))
        return _load_crosssection_example(d)
    else
        if name == :us_nsa_q
            (freq_req === nothing || freq_req == Quarterly) || throw(ArgumentError(
                "Dataset :us_nsa_q fixes frequency=:quarterly; call load_example(:us_nsa; frequency=$(repr(frequency))) instead."))
            return _load_timeseries_example(d["quarterly"])
        elseif name == :us_nsa
            if freq_req === nothing || freq_req == Monthly
                return _load_timeseries_example(d)
            elseif freq_req == Quarterly
                return _load_timeseries_example(d["quarterly"])
            else
                throw(ArgumentError(
                    "Dataset :us_nsa supports frequency=:monthly or :quarterly; got $(repr(frequency))."))
            end
        else
            if freq_req !== nothing
                native_freq = _parse_frequency(String(d["metadata"]["frequency"]))
                freq_req == native_freq || throw(ArgumentError(
                    "Dataset :$name only provides $(d["metadata"]["frequency"]) data; got frequency=$(repr(frequency))."))
            end
            return _load_timeseries_example(d)
        end
    end
end

# Build an (r×c) Float64 matrix from a TOML array-of-rows.
function _toml_matrix(rows, r::Int, c::Int)
    M = zeros(Float64, r, c)
    for i in 1:r, j in 1:c
        M[i, j] = Float64(rows[i][j])
    end
    return M
end

# Load an Input-Output example (:bea_io, :wiod_mrio, :wiot). Builds an `IOData`
# with value added, final demand, metadata, and any satellite extensions declared in the TOML.
function _load_io_example(d::Dict; year::Union{Integer,Nothing}=nothing)
    meta = d["metadata"]
    dims = d["dims"]
    sub = if haskey(d, "years")
        yr_int = year === nothing ? Int(get(meta, "default_year", get(meta, "year", 0))) : Int(year)
        yr_key = string(yr_int)
        haskey(d["years"], yr_key) || throw(ArgumentError(
            "Dataset :$(get(meta, "name", "io")) does not contain year=$yr_int. " *
            "Available years: $(sort(parse.(Int, collect(keys(d["years"])))))"))
        d["years"][yr_key]
    else
        tbl_yr = get(meta, "year", nothing)
        if year !== nothing && tbl_yr !== nothing && Int(year) != Int(tbl_yr)
            throw(ArgumentError(
                "Dataset :$(get(meta, "name", "io")) only provides year=$tbl_yr; got year=$(Int(year))."))
        end
        d
    end
    flows = sub["flows"]
    exts = get(sub, "extensions", get(d, "extensions", Any[]))
    yr_val = get(sub, "year", get(meta, "year", nothing))
    secs = String.(dims["sectors"])
    n = length(secs)
    Z = _toml_matrix(flows["Z"], n, n)
    Y = _toml_matrix(flows["Y"], n, length(dims["fd_cats"]))
    va = _toml_matrix(flows["va"], length(dims["va_cats"]), n)
    src_str = get(meta, "source", "")
    io_meta = IOMetadata(; source=src_str, version=yr_val === nothing ? "" : string(yr_val))
    if haskey(meta, "license")
        push!(io_meta.history, "license: $(meta["license"])")
    end
    io = IOData(Z, Y, va;
                sectors=secs, regions=String.(dims["regions"]),
                fd_cats=String.(dims["fd_cats"]), va_cats=String.(dims["va_cats"]),
                unit=get(meta, "unit", ""), year=yr_val,
                source=src_str, meta=io_meta)
    # Build IOExtension structs directly (avoids depending on add_extension!,
    # which is defined in a later-included file).
    T = eltype(io.x)
    for ext in exts
        F = Matrix{T}(_toml_matrix(ext["F"], length(ext["stressors"]), n))
        S = F * Diagonal(_invdiag(io.x))
        io.extensions[String(ext["name"])] = IOExtension{T}(
            F, zeros(T, size(F, 1), size(io.Y, 2)), S,
            String.(ext["stressors"]), String.(ext["unit"]))
    end
    return io
end

# Parse calendar dates for bundled TimeSeriesData TOML files (J5).
function _parse_example_dates(d::Dict, n_obs::Int, freq::Frequency)
    if haskey(d, "dates") && d["dates"] isa AbstractDict && haskey(d["dates"], "values")
        raw = d["dates"]["values"]
        if length(raw) == n_obs
            dts = Vector{Dates.Date}(undef, n_obs)
            ok = true
            for i in 1:n_obs
                s = strip(String(raw[i]))
                parts = split(s, '/')
                if length(parts) == 3
                    m_i = tryparse(Int, parts[1])
                    d_i = tryparse(Int, parts[2])
                    y_i = tryparse(Int, parts[3])
                    if m_i !== nothing && d_i !== nothing && y_i !== nothing
                        dts[i] = Dates.Date(y_i, m_i, d_i)
                        continue
                    end
                end
                dt_iso = tryparse(Dates.Date, s)
                if dt_iso !== nothing
                    dts[i] = dt_iso
                else
                    ok = false
                    break
                end
            end
            return ok ? dts : String[String(x) for x in raw]
        end
    end
    meta = d["metadata"]
    sy = get(meta, "start_year", nothing)
    sy isa Integer || return nothing
    if freq == Yearly
        return Dates.Date[Dates.Date(Int(sy) + i - 1, 1, 1) for i in 1:n_obs]
    elseif freq == Quarterly
        ds = String(get(meta, "desc", ""))
        m_q = match(r"(\d{4})Q([1-4])", ds)
        start_y, start_q = m_q !== nothing ?
            (parse(Int, m_q.captures[1]), parse(Int, m_q.captures[2])) : (Int(sy), 1)
        start_dt = Dates.Date(start_y, 3 * (start_q - 1) + 1, 1)
        return Dates.Date[start_dt + Dates.Month(3 * (i - 1)) for i in 1:n_obs]
    elseif freq == Monthly
        start_dt = Dates.Date(Int(sy), 1, 1)
        return Dates.Date[start_dt + Dates.Month(i - 1) for i in 1:n_obs]
    end
    return nothing
end

# Load a time series example (FRED-MD, FRED-QD, Nile, Denmark, Hamilton GNP, MP Shocks)
function _load_timeseries_example(d::Dict)
    meta = d["metadata"]
    vars = d["variables"]
    descs = get(d, "descriptions", Dict{String,Any}())
    data_dict = d["data"]

    varnames = String.(vars["names"])
    tcodes = Int.(vars["tcodes"])
    n_vars = length(varnames)
    n_obs = meta["n_obs"]

    # Build data matrix column by column
    mat = Matrix{Float64}(undef, n_obs, n_vars)
    for (j, vn) in enumerate(varnames)
        col = data_dict[vn]
        for i in 1:n_obs
            mat[i, j] = Float64(col[i])
        end
    end

    freq = _parse_frequency(meta["frequency"])
    sr = Symbol.(get(meta, "source_refs", String[]))
    vardesc_dict = Dict{String,String}(String(k) => String(v) for (k, v) in descs)
    ds = get(meta, "desc", "")
    dts = _parse_example_dates(d, n_obs, freq)

    return TimeSeriesData(mat;
                          varnames=varnames,
                          frequency=freq,
                          tcode=tcodes,
                          desc=ds,
                          vardesc=vardesc_dict,
                          source_refs=sr,
                          dates=dts)
end

# Load a cross-sectional example (:mroz). Returns CrossSectionData; columns with
# missing values (e.g. lwage/wage for non-participants) carry NaN.
function _load_crosssection_example(d::Dict)
    meta = d["metadata"]
    vars = d["variables"]
    descs = get(d, "descriptions", Dict{String,Any}())
    data_dict = d["data"]

    varnames = String.(vars["names"])
    n_vars = length(varnames)
    n_obs = meta["n_obs"]

    mat = Matrix{Float64}(undef, n_obs, n_vars)
    for (j, vn) in enumerate(varnames)
        col = data_dict[vn]
        for i in 1:n_obs
            mat[i, j] = Float64(col[i])
        end
    end

    sr = Symbol.(get(meta, "source_refs", String[]))
    vardesc_dict = Dict{String,String}(String(k) => String(v) for (k, v) in descs)
    ds = get(meta, "desc", "")

    return CrossSectionData(mat; varnames=varnames, desc=ds, vardesc=vardesc_dict,
                            source_refs=sr)
end

# Load a panel example (Penn World Table)
function _load_panel_example(d::Dict)
    meta = d["metadata"]
    vars = d["variables"]
    descs = get(d, "descriptions", Dict{String,Any}())
    countries = d["countries"]
    data_dict = d["data"]

    varnames = String.(vars["names"])
    n_vars = length(varnames)
    country_codes = String.(countries["codes"])
    country_names_raw = String.(get(countries, "names", country_codes))
    n_countries = meta["n_countries"]
    n_years = meta["n_years"]
    years = Int.(meta["years"])
    n_total = n_countries * n_years

    # Build data matrix: rows are stacked (country_1 years, country_2 years, ...)
    mat = Matrix{Float64}(undef, n_total, n_vars)
    for (j, vn) in enumerate(varnames)
        col = data_dict[vn]
        for i in 1:n_total
            mat[i, j] = Float64(col[i])
        end
    end

    # Build group_id and time_id
    group_id = Vector{Int}(undef, n_total)
    time_id = Vector{Int}(undef, n_total)
    idx = 0
    for g in 1:n_countries
        for t in 1:n_years
            idx += 1
            group_id[idx] = g
            time_id[idx] = years[t]
        end
    end

    freq = _parse_frequency(meta["frequency"])
    sr = Symbol.(get(meta, "source_refs", String[]))
    vardesc_dict = Dict{String,String}(String(k) => String(v) for (k, v) in descs)
    ds = get(meta, "desc", "")
    cohort_id = if "first_treat" in varnames
        ft_col = data_dict["first_treat"]
        Int[round(Int, Float64(ft_col[i])) for i in 1:n_total]
    else
        nothing
    end

    return PanelData{Float64}(mat, varnames, freq, ones(Int, n_vars),
                              group_id, time_id, cohort_id, country_codes,
                              n_countries, n_vars, n_total, true,
                              ds, vardesc_dict, sr, nothing)
end
