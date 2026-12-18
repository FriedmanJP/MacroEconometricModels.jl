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
)

# Parse frequency string to Frequency enum
function _parse_frequency(s::String)
    s == "Monthly"   && return Monthly
    s == "Quarterly" && return Quarterly
    s == "Yearly"    && return Yearly
    s == "Daily"     && return Daily
    return Other
end

"""
    load_example(name::Symbol) -> AbstractMacroData

Load a built-in example dataset.

# Available Datasets
- `:fred_md` — FRED-MD Monthly Database, January 2026 vintage (US federal public-domain subset:
  114 variables × 804 months; commercial third-party series excluded, see `DATA_LICENSES.md`) → `TimeSeriesData`
- `:fred_qd` — FRED-QD Quarterly Database, January 2026 vintage (US federal public-domain subset:
  226 variables × 268 quarters; commercial third-party series excluded, see `DATA_LICENSES.md`) → `TimeSeriesData`
- `:pwt` — Penn World Table 10.01 (CC-BY-4.0), 38 OECD countries
  (42 variables × 74 years, 1950–2023) → `PanelData`
- `:ddcg` — Acemoglu et al. (2019) Democracy-GDP Panel
  (2 variables × 9,384 obs, 184 countries × 51 years) → `PanelData`
- `:mpdta` — Callaway & Sant'Anna (2021) Minimum Wage Panel
  (3 variables × 2,500 obs, 500 counties × 5 years) → `PanelData`
- `:wiot` — Hypothetical two-sector input-output table (Miller & Blair 2009,
  Table 2.3), with `employment` and `CO2` satellite accounts attached → `IOData`.
  See [`IOData`](@ref).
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

For panel datasets, the returned `PanelData` includes country identifiers as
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

# Apply recommended transformations
md_transformed = apply_tcode(md, md.tcode)

# Load FRED-QD
qd = load_example(:fred_qd)

# Load Penn World Table (panel data)
pwt = load_example(:pwt)
nobs(pwt)         # 2812 (38 countries × 74 years)
nvars(pwt)        # 42
ngroups(pwt)      # 38
groups(pwt)       # ["AUS", "AUT", ..., "USA"]
isbalanced(pwt)   # true
g = group_data(pwt, "USA")  # extract single country as TimeSeriesData
refs(pwt)         # Feenstra, Inklaar & Timmer (2015)
```
"""
function load_example(name::Symbol)
    haskey(_EXAMPLE_DATASETS, name) || throw(ArgumentError(
        "Unknown dataset :$name. Available: $(sort(collect(keys(_EXAMPLE_DATASETS))))"))

    filename, dtype = _EXAMPLE_DATASETS[name]
    toml_file = joinpath(_data_dir(), filename)
    isfile(toml_file) || throw(DataValidationError(
        "load_example: dataset file not found at '$toml_file'."))

    d = TOML.parsefile(toml_file)

    if dtype == :panel
        return _load_panel_example(d)
    elseif dtype == :io
        return _load_io_example(d)
    elseif dtype == :crosssection
        return _load_crosssection_example(d)
    else
        return _load_timeseries_example(d)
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

# Load an Input-Output example (:wiot). Builds an `IOData` with value added,
# final demand, and any satellite extensions declared in the TOML.
function _load_io_example(d::Dict)
    meta = d["metadata"]; dims = d["dims"]; flows = d["flows"]
    secs = String.(dims["sectors"])
    n = length(secs)
    Z = _toml_matrix(flows["Z"], n, n)
    Y = _toml_matrix(flows["Y"], n, length(dims["fd_cats"]))
    va = _toml_matrix(flows["va"], length(dims["va_cats"]), n)
    io = IOData(Z, Y, va;
                sectors=secs, regions=String.(dims["regions"]),
                fd_cats=String.(dims["fd_cats"]), va_cats=String.(dims["va_cats"]),
                unit=get(meta, "unit", ""), year=get(meta, "year", nothing),
                source=get(meta, "source", ""))
    # Build IOExtension structs directly (avoids depending on add_extension!,
    # which is defined in a later-included file).
    T = eltype(io.x)
    for ext in get(d, "extensions", Any[])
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
    country_names_raw = String.(countries["names"])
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
