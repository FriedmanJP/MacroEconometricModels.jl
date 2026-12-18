# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Critical value tables for unit root tests.
"""

# =============================================================================
# Critical Value Tables
# =============================================================================

# Cheung & Lai (1995) / tspdlib response surface coefficients for ADF critical values
# Format: (β₀, β₁, β₂, β₃, β₄) for τ = β₀ + β₁/T + β₂/T² + β₃·(p/T) + β₄·(p/T)²
const MACKINNON_ADF_COEFS = Dict(
    # No constant, no trend (nc)
    :none => Dict(
        1  => (-2.564, -2.906, -29.773, 0.599, -1.580),
        5  => (-1.931, -1.289,  -5.719, 0.380, -0.722),
        10 => (-1.609, -0.285,  -4.090, 0.321, -0.525)
    ),
    # Constant only (c)
    :constant => Dict(
        1  => (-3.430, -4.959, -72.303, 0.842, -2.090),
        5  => (-2.857, -2.675, -23.558, 0.748, -1.077),
        10 => (-2.566, -1.319, -15.086, 0.667, -0.650)
    ),
    # Constant and trend (ct)
    :trend => Dict(
        1  => (-3.958, -7.448, -104.947, 1.327, -3.753),
        5  => (-3.406, -4.060,  -40.552, 1.021, -1.501),
        10 => (-3.122, -2.850,  -15.813, 0.907, -0.804)
    )
)

# =============================================================================
# MacKinnon (1996) response-surface p-value coefficients for the ADF/DF τ statistic
# (asymptotic, N=1). The asymptotic CDF is P(τ ≤ x) = Φ(P(x)) with a low-order
# polynomial link P: a quadratic in the small-p region (τ ≤ τ*) and a cubic in the
# large-p region (τ > τ*). Values transcribe statsmodels tsa/adfvalues.py (BSD-licensed,
# itself a transcription of MacKinnon 1996). Keyed by the deterministic case
# (:none = "nc", :constant = "c", :trend = "ct"). Shared by ADF and Phillips-Perron
# (same Dickey-Fuller limiting distribution). The small-p coefficients reproduce the
# tabulated 0.01/0.05/0.10 quantiles at the asymptotic critical values.
const MACKINNON_PVAL_SMALLP = Dict(
    :none     => (0.6344, 1.2378, 0.032496),
    :constant => (2.1659, 1.4412, 0.038269),
    :trend    => (3.2512, 1.6047, 0.049588),
)
const MACKINNON_PVAL_LARGEP = Dict(
    :none     => (0.4797, 0.935570, -0.069990,  0.033066),
    :constant => (1.7339, 0.932020, -0.127450, -0.010368),
    :trend    => (2.5261, 0.616540, -0.379560, -0.060285),
)
const MACKINNON_PVAL_TAUSTAR = Dict(:none => -1.04,   :constant => -1.61,   :trend => -2.89)
const MACKINNON_PVAL_TAUMIN  = Dict(:none => -19.04,  :constant => -18.83,  :trend => -16.18)
const MACKINNON_PVAL_TAUMAX  = Dict(:none => Inf,     :constant => 2.74,    :trend => 0.70)

# KPSS critical values (Kwiatkowski et al. 1992, Table 1)
const KPSS_CRITICAL_VALUES = Dict(
    :constant => Dict(1 => 0.739, 5 => 0.463, 10 => 0.347),
    :trend    => Dict(1 => 0.216, 5 => 0.146, 10 => 0.119)
)

# Zivot-Andrews critical values (Zivot & Andrews 1992, Tables 2–4)
const ZA_CRITICAL_VALUES = Dict(
    :constant => Dict(1 => -5.34, 5 => -4.80, 10 => -4.58),
    :trend    => Dict(1 => -4.93, 5 => -4.42, 10 => -4.11),
    :both     => Dict(1 => -5.57, 5 => -5.08, 10 => -4.82)
)

# Ng-Perron critical values (Ng & Perron 2001, Table 1)
const NGPERRON_CRITICAL_VALUES = Dict(
    :constant => Dict(
        :MZa => Dict(1 => -13.8, 5 => -8.1, 10 => -5.7),
        :MZt => Dict(1 => -2.58, 5 => -1.98, 10 => -1.62),
        :MSB => Dict(1 => 0.174, 5 => 0.233, 10 => 0.275),
        :MPT => Dict(1 => 1.78, 5 => 3.17, 10 => 4.45)
    ),
    :trend => Dict(
        :MZa => Dict(1 => -23.8, 5 => -17.3, 10 => -14.2),
        :MZt => Dict(1 => -3.42, 5 => -2.91, 10 => -2.62),
        :MSB => Dict(1 => 0.143, 5 => 0.168, 10 => 0.185),
        :MPT => Dict(1 => 4.03, 5 => 5.48, 10 => 6.67)
    )
)

# Johansen critical values (Osterwald-Lenum 1992)
# Format: [10%, 5%, 1%] for each n-r (number of common trends)

# Case 1 (:none) — No deterministic terms (MacKinnon-Haug-Michelis 1999 / Osterwald-Lenum 1992, Table 0)
# Trace test critical values
const JOHANSEN_TRACE_CV_NONE = Dict(
    1 => [2.98, 4.13, 6.94],
    2 => [10.47, 12.32, 16.36],
    3 => [21.78, 24.28, 29.51],
    4 => [37.03, 40.17, 46.57],
    5 => [56.28, 60.06, 67.64],
    6 => [79.53, 83.94, 92.71],
    7 => [106.74, 111.78, 121.74],
    8 => [138.00, 143.67, 154.80],
    9 => [173.23, 179.52, 191.81],
    10 => [212.47, 219.41, 232.83]
)

# Case 1 — Max eigenvalue test critical values
const JOHANSEN_MAX_CV_NONE = Dict(
    1 => [2.98, 4.13, 6.94],
    2 => [9.47, 11.22, 15.09],
    3 => [15.72, 17.80, 22.25],
    4 => [21.84, 24.16, 29.06],
    5 => [27.92, 30.44, 35.74],
    6 => [33.93, 36.63, 42.23],
    7 => [39.91, 42.77, 48.66],
    8 => [45.89, 48.88, 55.03],
    9 => [51.85, 54.96, 61.34],
    10 => [57.80, 61.04, 67.64]
)

# Case 2 (:constant) — Restricted constant in cointegrating relation
# Trace test critical values (Osterwald-Lenum 1992, Table 1*)
const JOHANSEN_TRACE_CV_CONSTANT = Dict(
    1 => [7.52, 9.24, 12.97],
    2 => [17.85, 19.96, 24.60],
    3 => [32.00, 34.91, 41.07],
    4 => [49.65, 53.12, 60.16],
    5 => [71.86, 76.07, 84.45],
    6 => [97.18, 102.14, 111.01],
    7 => [126.58, 131.70, 143.09],
    8 => [159.48, 165.58, 177.20],
    9 => [196.37, 202.92, 215.74],
    10 => [236.54, 244.15, 257.68]
)

# Case 2 — Max eigenvalue test critical values
const JOHANSEN_MAX_CV_CONSTANT = Dict(
    1 => [7.52, 9.24, 12.97],
    2 => [13.75, 15.67, 20.20],
    3 => [19.77, 22.00, 26.81],
    4 => [25.56, 28.14, 33.24],
    5 => [31.66, 34.40, 39.79],
    6 => [37.45, 40.30, 46.82],
    7 => [43.25, 46.45, 51.91],
    8 => [49.18, 52.00, 57.95],
    9 => [54.71, 57.42, 63.71],
    10 => [60.29, 63.57, 69.94]
)

# Case 4 (:trend) — Restricted trend in cointegrating relation, unrestricted constant
# Trace test critical values (Osterwald-Lenum 1992, Table 2*)
const JOHANSEN_TRACE_CV_TREND = Dict(
    1 => [10.49, 12.53, 16.31],
    2 => [22.76, 25.32, 30.45],
    3 => [39.06, 42.44, 48.45],
    4 => [59.14, 62.99, 70.05],
    5 => [83.20, 87.31, 96.58],
    6 => [110.42, 114.90, 124.75],
    7 => [141.01, 146.76, 155.36],
    8 => [175.16, 182.82, 192.89],
    9 => [212.66, 222.21, 233.13],
    10 => [254.46, 264.22, 277.71]
)

# Case 4 — Max eigenvalue test critical values
const JOHANSEN_MAX_CV_TREND = Dict(
    1 => [10.49, 12.53, 16.31],
    2 => [16.85, 18.96, 23.65],
    3 => [23.11, 25.54, 30.34],
    4 => [29.12, 31.46, 36.65],
    5 => [34.75, 37.52, 42.36],
    6 => [40.91, 43.97, 48.94],
    7 => [46.32, 49.51, 54.71],
    8 => [52.16, 55.24, 61.57],
    9 => [57.87, 60.81, 66.76],
    10 => [63.37, 66.91, 72.64]
)


# =============================================================================
# Externalized Critical-Value Tables (data/critical_values.toml, #988)
# =============================================================================
# Large static tables (Andrews/Hansen, Bai-Perron, Pesaran CIPS, Fourier, ERS,
# HEGY, LM/ADF 2-break, Gregory-Hansen) are parsed once per process from
# data/critical_values.toml via Base.OncePerProcess + _LazyDict to keep the
# compiled pkgimage lean.

const _CV_TOML_CACHE = Base.OncePerProcess{Dict{String,Any}}() do
    TOML.parsefile(joinpath(_data_dir(), "critical_values.toml"))
end

_cv_dec_mat(d::AbstractDict) = reshape(Float64.(d["data"]), Int(d["rows"]), Int(d["cols"]))
_cv_dec_if(d::AbstractDict) = Dict{Int,Float64}(parse(Int, k) => Float64(v) for (k, v) in d)
_cv_dec_i_if(d::AbstractDict) = Dict{Int,Dict{Int,Float64}}(parse(Int, k) => _cv_dec_if(v) for (k, v) in d)
_cv_dec_s_i_if(d::AbstractDict) = Dict{Symbol,Dict{Int,Dict{Int,Float64}}}(Symbol(k) => _cv_dec_i_if(v) for (k, v) in d)
_cv_dec_s_i_i_if(d::AbstractDict) = Dict{Symbol,Dict{Int,Dict{Int,Dict{Int,Float64}}}}(
    Symbol(k) => Dict{Int,Dict{Int,Dict{Int,Float64}}}(parse(Int, k2) => _cv_dec_i_if(v2) for (k2, v2) in v)
    for (k, v) in d
)
_cv_dec_s_s_if(d::AbstractDict) = Dict{Symbol,Dict{Symbol,Dict{Int,Float64}}}(
    Symbol(k) => Dict{Symbol,Dict{Int,Float64}}(Symbol(k2) => _cv_dec_if(v2) for (k2, v2) in v)
    for (k, v) in d
)
_cv_dec_bp(d::AbstractDict) = Dict{Float64,Dict{Float64,Matrix{Float64}}}(
    parse(Float64, k) => Dict{Float64,Matrix{Float64}}(parse(Float64, k2) => _cv_dec_mat(v2) for (k2, v2) in v)
    for (k, v) in d
)

const HANSEN_ANDREWS_CV = _LazyDict{Int,Dict{Int,Float64}}(() -> _cv_dec_i_if(_CV_TOML_CACHE()["HANSEN_ANDREWS_CV"]))
const ANDREWS_PLOBERGER_EXP_CV = _LazyDict{Int,Dict{Int,Float64}}(() -> _cv_dec_i_if(_CV_TOML_CACHE()["ANDREWS_PLOBERGER_EXP_CV"]))
const ANDREWS_PLOBERGER_MEAN_CV = _LazyDict{Int,Dict{Int,Float64}}(() -> _cv_dec_i_if(_CV_TOML_CACHE()["ANDREWS_PLOBERGER_MEAN_CV"]))
const BAIPERRON_SUPF_CV_Q = _LazyDict{Float64,Dict{Float64,Matrix{Float64}}}(() -> _cv_dec_bp(_CV_TOML_CACHE()["BAIPERRON_SUPF_CV_Q"]))
const BAIPERRON_SEQF_CV_Q = _LazyDict{Float64,Dict{Float64,Matrix{Float64}}}(() -> _cv_dec_bp(_CV_TOML_CACHE()["BAIPERRON_SEQF_CV_Q"]))
const PESARAN_CIPS_CV = _LazyDict{Symbol,Dict{Tuple{Int,Int},Dict{Int,Float64}}}() do
    Dict{Symbol,Dict{Tuple{Int,Int},Dict{Int,Float64}}}(
        Symbol(det) => Dict{Tuple{Int,Int},Dict{Int,Float64}}(
            let p = split(k, ","); (parse(Int, p[1]), parse(Int, p[2])) => _cv_dec_if(v) end
            for (k, v) in sub
        ) for (det, sub) in _CV_TOML_CACHE()["PESARAN_CIPS_CV"]
    )
end
const FOURIER_ADF_CV = _LazyDict{Symbol,Dict{Int,Dict{Int,Dict{Int,Float64}}}}(() -> _cv_dec_s_i_i_if(_CV_TOML_CACHE()["FOURIER_ADF_CV"]))
const FOURIER_F_CV = _LazyDict{Symbol,Dict{Int,Dict{Int,Float64}}}(() -> _cv_dec_s_i_if(_CV_TOML_CACHE()["FOURIER_F_CV"]))
const FOURIER_KPSS_CV = _LazyDict{Symbol,Dict{Int,Dict{Int,Dict{Int,Float64}}}}(() -> _cv_dec_s_i_i_if(_CV_TOML_CACHE()["FOURIER_KPSS_CV"]))
const ERS_PT_CV = _LazyDict{Symbol,Dict{Int,Dict{Int,Float64}}}(() -> _cv_dec_s_i_if(_CV_TOML_CACHE()["ERS_PT_CV"]))
const HEGY_CV_QUARTERLY = _LazyDict{Symbol,Dict{Symbol,Dict{Int,Float64}}}(() -> _cv_dec_s_s_if(_CV_TOML_CACHE()["HEGY_CV_QUARTERLY"]))
const HEGY_CV_MONTHLY = _LazyDict{Symbol,Dict{Symbol,Dict{Int,Float64}}}(() -> _cv_dec_s_s_if(_CV_TOML_CACHE()["HEGY_CV_MONTHLY"]))
const LM_UNITROOT_SIM_CV = _LazyDict{Tuple{Int,Symbol},Matrix{Float64}}() do
    Dict{Tuple{Int,Symbol},Matrix{Float64}}(
        let p = split(k, ","); (parse(Int, p[1]), Symbol(p[2])) => _cv_dec_mat(v) end
        for (k, v) in _CV_TOML_CACHE()["LM_UNITROOT_SIM_CV"]
    )
end
const ADF_2BREAK_SIM_CV = _LazyDict{Symbol,Matrix{Float64}}() do
    Dict{Symbol,Matrix{Float64}}(Symbol(k) => _cv_dec_mat(v) for (k, v) in _CV_TOML_CACHE()["ADF_2BREAK_SIM_CV"])
end
const GREGORY_HANSEN_CV = _LazyDict{Tuple{Symbol,Int},Dict{Symbol,Dict{Int,Float64}}}() do
    Dict{Tuple{Symbol,Int},Dict{Symbol,Dict{Int,Float64}}}(
        let p = split(k, ","); (Symbol(p[1]), parse(Int, p[2])) => Dict{Symbol,Dict{Int,Float64}}(Symbol(k2) => _cv_dec_if(v2) for (k2, v2) in v) end
        for (k, v) in _CV_TOML_CACHE()["GREGORY_HANSEN_CV"]
    )
end


# =============================================================================
# DF-GLS & ERS Critical Values
# =============================================================================

# DF-GLS Response Surface
# Format: regression => level => (c, 1/T, 1/T^2, 1/T^3, 1/T^4, p/T, (p/T)^2, (p/T)^3, (p/T)^4)
# :constant follows Elliott, Rothenberg & Stock (1996) Table 1 / Fuller (1976) Table 8.5.2
# (no-constant DF limiting distribution: -2.566, -1.941, -1.617; -1.944 at 5%, T=100)
# with Cheung & Lai (1995) lag adjustment terms; :trend follows ERS (1996) / Otero & Baum (2017).
const DFGLS_RSF_COEFS = Dict(
    :constant => Dict(
        1  => (-2.566, -2.900, -29.000, 0.0, 0.0, 0.599, -1.580, 0.0, 0.0),
        5  => (-1.941, -0.300,  -2.500, 0.0, 0.0, 0.380, -0.722, 0.0, 0.0),
        10 => (-1.617,  0.050,  -4.000, 0.0, 0.0, 0.321, -0.525, 0.0, 0.0)
    ),
    :trend => Dict(
        1  => (-3.405, -23.650, 251.500, 0.0, 0.0, 0.404, 1.327, 0.0, 0.0),
        5  => (-2.844, -23.823, 477.700, 0.0, 0.0, 0.328, 0.885, 0.0, 0.0),
        10 => (-2.555, -24.288, 563.500, 0.0, 0.0, 0.268, 0.632, 0.0, 0.0)
    )
)

# Becker, Enders & Lee (2006) Table 1 — Stationary-null F-test critical values for Fourier KPSS
# Keyed by deterministic regression (:constant, :trend) => sample-size bracket (1: T <= 150, 2: T > 150) => level
const FOURIER_KPSS_F_CV = Dict(
    :constant => Dict(
        1 => Dict(1 => 6.730, 5 => 4.929, 10 => 4.133),
        2 => Dict(1 => 6.281, 5 => 4.651, 10 => 3.935),
    ),
    :trend => Dict(
        1 => Dict(1 => 6.873, 5 => 4.972, 10 => 4.162),
        2 => Dict(1 => 6.281, 5 => 4.651, 10 => 3.935),
    ),
)


const BREAK_TEST_SIM_T = (100, 150, 250, 500)

# =============================================================================
# Doornik (1998) gamma-approximation response surfaces — Johansen p-values
# =============================================================================
# Doornik (1998, Journal of Economic Surveys 12(5), 573-593) approximates the
# asymptotic Johansen trace / max-eigenvalue distributions by Gamma
# distributions whose mean and variance follow response surfaces in
# m = n - r (common trends under the null). Response-surface coefficients
# follow Doornik (1998); they reproduce the MacKinnon-Haug-Michelis (1999)
# quantiles to simulation accuracy.
# Rows = Johansen deterministic cases 1..5: no constant, restricted constant,
# unrestricted constant, restricted trend, unrestricted trend.
# Trace regressors: [m^2, m, 1, m==1, m==2, sqrt(m)];
# max-eigenvalue regressors: [m, 1, m==1, m==2, sqrt(m)].

const JOHANSEN_TRACE_M_COEF = [
    2.0  -1.00   0.07   0.07   0.00  0.00;
    2.0   2.01   0.00   0.06   0.05  0.00;
    2.0   1.05  -1.55  -0.50  -0.23  0.00;
    2.0   4.05   0.50  -0.23  -0.07  0.00;
    2.0   2.85  -5.10  -0.10  -0.06  1.35
]

const JOHANSEN_TRACE_V_COEF = [
    3.0  -0.33  -0.55   0.0   0.00  0.0;
    3.0   3.60   0.75  -0.4  -0.30  0.0;
    3.0   1.80   0.00  -2.8  -1.10  0.0;
    3.0   5.70   3.20  -1.3  -0.50  0.0;
    3.0   4.00   0.80  -5.8  -2.66  0.0
]

const JOHANSEN_MAXEV_M_COEF = [
    6.0019  -2.75580   0.67185   0.114900  -2.77640;
    5.9498   0.43402   0.04836   0.018198  -2.36690;
    5.8271  -1.64870  -1.61180  -0.259490  -1.56660;
    5.8658   2.55950  -0.34443  -0.077991  -1.75520;
    5.6364  -0.90531  -3.51660  -0.479660  -0.21447
]

const JOHANSEN_MAXEV_V_COEF = [
    1.8806  -15.4990   1.11360   0.070508  14.714;
    2.2231   -7.9064   0.58592  -0.034324  12.058;
    2.0785   -9.7846  -3.36800  -0.245280  13.074;
    1.9955   -5.5428   1.24250   0.419490  12.841;
    2.0899   -5.3303  -7.15230  -0.252600  12.393
]

# =============================================================================
# MacKinnon (1996/2010) COINTEGRATION response-surface p-value coefficients (EV-11)
# =============================================================================
# For residual-based cointegration tests (Engle–Granger, Phillips–Ouliaris Ẑ_t) the
# asymptotic distribution of the residual ADF/DF t (or PP Ẑ_t) statistic depends on
# `N` = the number of I(1) series entering the cointegrating vector (dependent + `k`
# stochastic regressors, so `N = k + 1`) — NOT the plain univariate ADF surface. Each
# row `N` (N = 1..6) holds a distinct polynomial link `P` with `p = Φ(P(τ))`: a quadratic
# in the small-p region (τ ≤ τ*) and a cubic in the large-p region (τ > τ*), saturating
# to 0/1 outside `[τ_min, τ_max]`. Keyed by deterministic case of the cointegrating
# regression: `:none` ("n"), `:constant` ("c"), `:trend` ("ct").
#
# Values transcribe statsmodels tsa/adfvalues.py `_tau_smallps`/`_tau_largeps`/`_tau_stars`/
# `_tau_mins`/`_tau_maxs` (BSD-licensed; itself MacKinnon 1996/2010). Verified: for N=1 these
# reproduce the univariate ADF surface, and `_mackinnon_coint_pvalue` matches
# `statsmodels.tsa.adfvalues.mackinnonp(stat, regression, N)` to <1e-12 across a τ grid.
const MACKINNON_COINT_SMALLP = Dict(
    :none => [
        0.6344 1.2378 0.032496;
        1.9129 1.3857 0.035322;
        2.7648 1.4502 0.034186;
        3.4336 1.4835 0.031900;
        4.0999 1.5533 0.035900;
        4.5388 1.5344 0.029807],
    :constant => [
        2.1659 1.4412 0.038269;
        2.9200 1.5012 0.039796;
        3.4699 1.4856 0.031640;
        3.9673 1.4777 0.026315;
        4.5509 1.5338 0.029545;
        5.1399 1.6036 0.034445],
    :trend => [
        3.2512 1.6047 0.049588;
        3.6646 1.5419 0.036448;
        4.0983 1.5173 0.029898;
        4.5844 1.5338 0.028796;
        5.0722 1.5634 0.029472;
        5.5300 1.5914 0.030392],
)
const MACKINNON_COINT_LARGEP = Dict(
    :none => [
        0.4797 0.935570 -0.069990  0.033066;
        1.5578 0.855800 -0.208300 -0.033549;
        2.2268 0.680930 -0.323620 -0.054448;
        2.7654 0.645020 -0.308110 -0.044946;
        3.2684 0.680510 -0.267780 -0.034972;
        3.7268 0.716700 -0.236480 -0.028288],
    :constant => [
        1.7339 0.932020 -0.127450 -0.010368;
        2.1945 0.646950 -0.291980 -0.042377;
        2.5893 0.451680 -0.365290 -0.050074;
        3.0387 0.454520 -0.336660 -0.041921;
        3.5049 0.520980 -0.291580 -0.033468;
        3.9489 0.589330 -0.253590 -0.027210],
    :trend => [
        2.5261 0.616540 -0.379560 -0.060285;
        2.8500 0.527200 -0.366220 -0.051695;
        3.2210 0.525500 -0.326850 -0.041501;
        3.6520 0.597580 -0.274830 -0.032081;
        4.0712 0.664280 -0.234640 -0.025460;
        4.4735 0.717570 -0.206810 -0.021196],
)
const MACKINNON_COINT_TAUSTAR = Dict(
    :none     => [-1.04, -1.53, -2.68, -3.09, -3.07, -3.77],
    :constant => [-1.61, -2.62, -3.13, -3.47, -3.78, -3.93],
    :trend    => [-2.89, -3.19, -3.50, -3.65, -3.80, -4.36],
)
const MACKINNON_COINT_TAUMIN = Dict(
    :none     => [-19.04, -19.62, -21.21, -23.25, -21.63, -25.74],
    :constant => [-18.83, -18.86, -23.48, -28.07, -25.96, -23.27],
    :trend    => [-16.18, -21.15, -25.37, -26.63, -26.53, -26.18],
)
const MACKINNON_COINT_TAUMAX = Dict(
    :none     => [Inf, 1.51, 0.86, 0.88, 1.05, 1.24],
    :constant => [2.74, 0.92, 0.55, 0.61, 0.79, 1.00],
    :trend    => [0.70, 0.63, 0.71, 0.93, 1.19, 1.42],
)

# =============================================================================
# Monte-Carlo critical values for statistics without a MacKinnon surface (EV-11)
# =============================================================================
# Phillips–Ouliaris normalized-bias Ẑ_α and Hansen's Lc have no closed-form response
# surface. These tables are Monte-Carlo null-distribution quantiles of *this package's own*
# estimators (so they are self-consistent oracles), generated by
# `scripts/ev11_mc_cv.jl` — independent Gaussian random walks (no cointegration) for PO_ZA_CV,
# and stable cointegrated DGPs (β=1, I(0) iid errors) for HANSEN_LC_CV — with
# reps = 20_000, T = 1000, seed = 20260716, Bartlett kernel, ⌊4(T/100)^{1/4}⌋ bandwidth.
# PO_ZA_CV[:case][N] = (q01, q05, q10) lower quantiles of Ẑ_α (reject if Ẑ_α ≤ cv), N = k+1.
# HANSEN_LC_CV[:case][k] = (q90, q95, q99) upper quantiles of Lc (reject if Lc ≥ cv).
# Spot-checks vs published values: PO Ẑ_α 5% (constant, N=2) ≈ −20.5 matches Phillips–Ouliaris
# (1990) Table Ib; Lc 5% (constant, k=1) ≈ 0.57 matches Hansen (1992) Table 1. MC SE ~1%.
const PO_ZA_CV = Dict(
    :none => [(-23.29, -15.874, -12.678), (-23.29, -15.874, -12.678), (-30.649, -22.844, -19.065), (-37.844, -28.855, -24.639), (-44.619, -34.458, -29.902), (-50.593, -40.156, -35.316)],
    :constant => [(-28.926, -21.037, -17.438), (-28.926, -21.037, -17.438), (-35.795, -27.325, -23.122), (-42.518, -33.232, -28.891), (-48.583, -38.635, -33.964), (-54.88, -44.332, -39.3)],
    :trend => [(-36.316, -27.929, -23.881), (-36.316, -27.929, -23.881), (-42.714, -33.628, -29.173), (-47.735, -38.443, -33.9), (-55.867, -44.632, -39.538), (-60.872, -49.906, -44.356)],
)
const HANSEN_LC_CV = Dict(
    :none => [(0.257, 0.348, 0.576), (0.427, 0.543, 0.836), (0.569, 0.701, 1.031), (0.723, 0.877, 1.257), (0.867, 1.044, 1.461)],
    :constant => [(0.459, 0.59, 0.894), (0.587, 0.739, 1.097), (0.716, 0.878, 1.239), (0.845, 1.014, 1.438), (0.986, 1.173, 1.571)],
    :trend => [(0.515, 0.652, 1.003), (0.654, 0.808, 1.165), (0.81, 0.97, 1.377), (0.947, 1.119, 1.529), (1.1, 1.287, 1.737)],
)
