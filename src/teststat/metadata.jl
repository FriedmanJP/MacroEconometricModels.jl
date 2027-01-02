# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Specification metadata trait (`DataFrames.metadata`) across all hypothesis-test
and diagnostic result structs in `src/teststat/`.
"""

const _TestMetadataResult = Union{
    AbstractUnitRootTest,
    EqualityTestResult,
    CorTestResult,
    NormalityTestResult,
    GrangerCausalityResult,
    LjungBoxResult,
    BoxPierceResult,
    DurbinWatsonResult,
    LRTestResult,
    LMTestResult,
    ArellanoBondARTestResult,
    VARStationarityResult,
    PanelUnitRootSummary,
    NormalityTestSuite,
}

@inline function _build_test_metadata(;
        h0::String,
        h1::String,
        cv_source::Symbol,
        pvalue_method::Symbol,
        tail::Symbol,
        nobs::Union{Int,Nothing}=nothing,
        lags::Union{Int,Nothing}=nothing,
        bandwidth::Union{Real,Nothing}=nothing,
        kernel::Union{Symbol,Nothing}=nothing,
        deterministic::Union{Symbol,Nothing}=nothing,
        reference::String)
    return (
        h0 = h0,
        h1 = h1,
        cv_source = cv_source,
        pvalue_method = pvalue_method,
        tail = tail,
        nobs = nobs,
        lags = lags,
        bandwidth = bandwidth,
        kernel = kernel,
        deterministic = deterministic,
        reference = reference,
    )
end

@inline function _infer_adf_cv_source(cv::Dict{Int,<:Real}, regression::Symbol, nobs::Int, lags::Int)
    mk10 = adf_critical_values(regression, nobs, lags, Float64; cv_method=:mackinnon2010)
    cl = adf_critical_values(regression, nobs, lags, Float64; cv_method=:cheung_lai)
    if all(lvl -> haskey(cv, lvl), (1, 5, 10))
        d_mk = maximum(lvl -> abs(Float64(cv[lvl]) - mk10[lvl]), (1, 5, 10))
        d_cl = maximum(lvl -> abs(Float64(cv[lvl]) - cl[lvl]), (1, 5, 10))
        d_mk <= 1e-5 && d_mk < d_cl && return :mackinnon2010
    end
    return :cheung_lai
end

function _test_metadata(r::ADFResult)
    src = _infer_adf_cv_source(r.critical_values, r.regression, r.nobs, r.lags)
    ref = src === :mackinnon2010 ?
        "Dickey & Fuller (1979); MacKinnon (1994, 1996, 2010)" :
        "Dickey & Fuller (1979); Cheung & Lai (1995); MacKinnon (1996)"
    pmeth = src === :mackinnon2010 ? :mackinnon1996_asymptotic : :mackinnon1996_cheung_lai
    _build_test_metadata(
        h0="Series has a unit root (non-stationary)",
        h1="Series is stationary",
        cv_source=src, pvalue_method=pmeth, tail=:left,
        nobs=r.nobs, lags=r.lags, deterministic=r.regression, reference=ref)
end

function _test_metadata(r::PPResult)
    src = _infer_adf_cv_source(r.critical_values, r.regression, r.nobs, 0)
    ref = src === :mackinnon2010 ?
        "Phillips & Perron (1988); MacKinnon (1994, 1996, 2010)" :
        "Phillips & Perron (1988); Cheung & Lai (1995); MacKinnon (1996)"
    pmeth = src === :mackinnon2010 ? :mackinnon1996_asymptotic : :mackinnon1996_cheung_lai
    _build_test_metadata(
        h0="Series has a unit root (non-stationary)",
        h1="Series is stationary",
        cv_source=src, pvalue_method=pmeth, tail=:left,
        nobs=r.nobs, bandwidth=r.bandwidth, kernel=:bartlett,
        deterministic=r.regression, reference=ref)
end

_test_metadata(r::KPSSResult) = _build_test_metadata(
    h0=r.regression === :constant ? "Series is level stationary" : "Series is trend stationary",
    h1="Series has a unit root",
    cv_source=:kpss1992, pvalue_method=:probit_cv_interp, tail=:right,
    nobs=r.nobs, bandwidth=r.bandwidth, kernel=:bartlett, deterministic=r.regression,
    reference="Kwiatkowski, Phillips, Schmidt & Shin (1992)")

_test_metadata(r::ZAResult) = _build_test_metadata(
    h0="Series has a unit root without structural break",
    h1="Series is stationary with one structural break",
    cv_source=:zivot_andrews1992, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.regression,
    reference="Zivot & Andrews (1992)")

_test_metadata(r::NgPerronResult) = _build_test_metadata(
    h0="Series has a unit root (non-stationary)",
    h1="Series is stationary",
    cv_source=:ng_perron2001, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, kernel=:ar_spectral, deterministic=r.regression,
    reference="Ng & Perron (2001)")

_test_metadata(r::DFGLSResult) = _build_test_metadata(
    h0="Series has a unit root (non-stationary)",
    h1="Series is stationary",
    cv_source=:ers1996_ng_perron2001, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, kernel=:ar_spectral, deterministic=r.regression,
    reference="Elliott, Rothenberg & Stock (1996); Ng & Perron (2001)")

_test_metadata(r::ERSResult) = _build_test_metadata(
    h0="Series has a unit root (non-stationary)",
    h1="Series is stationary",
    cv_source=:ers1996, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, kernel=:ar_spectral, deterministic=r.regression,
    reference="Elliott, Rothenberg & Stock (1996)")

_test_metadata(r::FourierADFResult) = _build_test_metadata(
    h0="Series has a unit root",
    h1="Series is stationary (with smooth Fourier break)",
    cv_source=:enders_lee2012, pvalue_method=:cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.regression,
    reference="Enders & Lee (2012)")

_test_metadata(r::FourierKPSSResult) = _build_test_metadata(
    h0=r.regression === :constant ?
        "Series is level stationary (with smooth Fourier break)" :
        "Series is trend stationary (with smooth Fourier break)",
    h1="Series has a unit root",
    cv_source=:becker_enders_lee2006, pvalue_method=:cv_interp, tail=:right,
    nobs=r.nobs, bandwidth=r.bandwidth, kernel=:bartlett, deterministic=r.regression,
    reference="Becker, Enders & Lee (2006)")

_test_metadata(r::LMUnitRootResult) = _build_test_metadata(
    h0="Series has a unit root (breaks under H₀)",
    h1="Series is stationary",
    cv_source=:simulated_lm_unitroot, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.regression,
    reference="Schmidt & Phillips (1992); Lee & Strazicich (2003, 2013)")

_test_metadata(r::ADF2BreakResult) = _build_test_metadata(
    h0="Series has a unit root with two breaks",
    h1="Series is stationary with two breaks",
    cv_source=:simulated_adf_2break, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.model,
    reference="Narayan & Popp (2010); Lumsdaine & Papell (1997)")

_test_metadata(r::HEGYResult) = _build_test_metadata(
    h0="Unit root present at each frequency",
    h1="Stationary at each frequency",
    cv_source=(r.frequency == 4 ? :hegy1990 : :beaulieu_miron1993),
    pvalue_method=:probit_cv_interp, tail=:mixed,
    nobs=r.nobs, lags=r.lags, deterministic=r.deterministic,
    reference=(r.frequency == 4 ?
        "Hylleberg, Engle, Granger & Yoo (1990)" :
        "Beaulieu & Miron (1993)"))

_test_metadata(r::BubbleResult) = _build_test_metadata(
    h0="Unit root (no explosive behaviour)",
    h1="Mildly explosive root (bubble)",
    cv_source=r.cv_method, pvalue_method=:monte_carlo, tail=:right,
    nobs=r.nobs, lags=r.adflag,
    reference=(r.kind === :sadf ?
        "Phillips, Wu & Yu (2011)" :
        "Phillips, Shi & Yu (2015); Phillips & Shi (2020)"))

_test_metadata(r::VarianceRatioResult) = _build_test_metadata(
    h0="Series is a random walk (VR(q) = 1 for all q)",
    h1="Increments are serially dependent (VR(q) ≠ 1)",
    cv_source=:chow_denning_smm,
    pvalue_method=(r.bootstrap > 0 ? :wild_bootstrap : :asymptotic_normal),
    tail=:two_sided, nobs=r.nobs, deterministic=r.method,
    reference="Lo & MacKinlay (1988); Chow & Denning (1993); Wright (2000); Kim (2006)")

_test_metadata(r::BDSResult) = _build_test_metadata(
    h0="Observations are i.i.d.",
    h1="Observations exhibit serial or nonlinear dependence",
    cv_source=:asymptotic_normal,
    pvalue_method=(r.bootstrap > 0 ? :permutation_bootstrap : :asymptotic_normal),
    tail=:two_sided, nobs=r.nobs,
    reference="Brock, Dechert, Scheinkman & LeBaron (1996)")

_test_metadata(r::JohansenResult) = _build_test_metadata(
    h0="Cointegration rank ≤ r",
    h1="Cointegration rank > r",
    cv_source=:osterwald_lenum1992, pvalue_method=:doornik1998_gamma, tail=:right,
    nobs=r.nobs, lags=r.lags, deterministic=r.deterministic,
    reference="Johansen (1991, 1995); Osterwald-Lenum (1992); Doornik (1998)")

_test_metadata(r::EngleGrangerResult) = _build_test_metadata(
    h0="No cointegration (unit root in residuals)",
    h1="Cointegration",
    cv_source=:mackinnon1996_coint, pvalue_method=:mackinnon1996_coint, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.regression,
    reference="Engle & Granger (1987); MacKinnon (1996, 2010)")

_test_metadata(r::PhillipsOuliarisResult) = _build_test_metadata(
    h0="No cointegration",
    h1="Cointegration",
    cv_source=:mackinnon1996_coint_po_mc, pvalue_method=:mackinnon1996_coint, tail=:left,
    nobs=r.nobs, bandwidth=r.bandwidth, kernel=r.kernel, deterministic=r.regression,
    reference="Phillips & Ouliaris (1990); MacKinnon (1996, 2010)")

_test_metadata(r::HansenInstabilityResult) = _build_test_metadata(
    h0="Cointegration with stable coefficients",
    h1="Parameter instability / no cointegration",
    cv_source=:hansen1992_mc, pvalue_method=:cv_interp, tail=:right,
    nobs=r.nobs, deterministic=r.regression,
    reference="Hansen (1992)")

_test_metadata(r::ParkAddedResult) = _build_test_metadata(
    h0="Genuine cointegration (I(0) errors)",
    h1="Spurious regression (I(1) errors)",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs, deterministic=r.regression,
    reference="Park (1990)")

_test_metadata(r::GregoryHansenResult) = _build_test_metadata(
    h0="No cointegration",
    h1="Cointegration with a structural break",
    cv_source=:gregory_hansen1996, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, deterministic=r.model,
    reference="Gregory & Hansen (1996)")

_test_metadata(r::AndrewsResult) = _build_test_metadata(
    h0="No structural break",
    h1="Single structural break at unknown date",
    cv_source=:hansen1997_andrews, pvalue_method=:hansen1997_approx, tail=:right,
    nobs=r.nobs, deterministic=r.test_type,
    reference="Andrews (1993); Andrews & Ploberger (1994); Hansen (1997)")

_test_metadata(r::BaiPerronResult) = _build_test_metadata(
    h0="No additional structural break",
    h1="Additional structural breaks present",
    cv_source=:bai_perron1998_2003, pvalue_method=:cv_interp, tail=:right,
    nobs=r.nobs,
    reference="Bai & Perron (1998, 2003)")

_test_metadata(r::FactorBreakResult) = _build_test_metadata(
    h0="Factor loadings are stable over time",
    h1="Structural break in factor loadings",
    cv_source=r.method, pvalue_method=:sup_reference, tail=:right,
    nobs=r.nobs, deterministic=r.method,
    reference="Breitung & Eickmeier (2011); Chen, Dolado & Gonzalo (2014); Han & Inoue (2015)")

_test_metadata(r::LLCResult) = _build_test_metadata(
    h0="All panels have a unit root (non-stationary)",
    h1="All panels are stationary",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:left,
    nobs=r.nobs, deterministic=r.deterministic,
    reference="Levin, Lin & Chu (2002)")

_test_metadata(r::IPSResult) = _build_test_metadata(
    h0="All panels have a unit root (non-stationary)",
    h1="Some panels are stationary",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:left,
    nobs=r.nobs, deterministic=r.deterministic,
    reference="Im, Pesaran & Shin (2003)")

_test_metadata(r::BreitungPanelResult) = _build_test_metadata(
    h0="All panels have a unit root (non-stationary)",
    h1="All panels are stationary",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.deterministic,
    reference="Breitung (2000)")

_test_metadata(r::FisherPanelResult) = _build_test_metadata(
    h0="All panels have a unit root (non-stationary)",
    h1="Some panels are stationary",
    cv_source=r.combine, pvalue_method=:fisher_combination,
    tail=(r.combine in (:choi, :logit) ? :left : :right),
    nobs=r.nobs, deterministic=r.base,
    reference="Maddala & Wu (1999); Choi (2001)")

_test_metadata(r::HadriResult) = _build_test_metadata(
    h0="All panels are stationary",
    h1="Some panels have a unit root (non-stationary)",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:right,
    nobs=r.nobs, deterministic=r.deterministic,
    reference="Hadri (2000)")

_test_metadata(r::PANICResult) = _build_test_metadata(
    h0="Panel common/idiosyncratic components have unit roots",
    h1="Components are stationary",
    cv_source=:bai_ng2004_2010, pvalue_method=:asymptotic, tail=:left,
    nobs=r.nobs, deterministic=r.method,
    reference="Bai & Ng (2004, 2010)")

_test_metadata(r::PesaranCIPSResult) = _build_test_metadata(
    h0="All panels have a unit root under cross-sectional dependence",
    h1="Some panels are stationary",
    cv_source=:pesaran2007, pvalue_method=:probit_cv_interp, tail=:left,
    nobs=r.nobs, lags=r.lags, deterministic=r.deterministic,
    reference="Pesaran (2007)")

_test_metadata(r::MoonPerronResult) = _build_test_metadata(
    h0="All panels have a unit root under cross-sectional dependence",
    h1="Some panels are stationary",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:left,
    nobs=r.nobs,
    reference="Moon & Perron (2004)")

_test_metadata(r::PedroniResult) = _build_test_metadata(
    h0="No cointegration in any panel",
    h1="Cointegration in panel",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:mixed,
    nobs=r.nobs, lags=r.adf_lags, bandwidth=r.bandwidth, kernel=:bartlett,
    deterministic=r.trend,
    reference="Pedroni (1999, 2004)")

_test_metadata(r::KaoResult) = _build_test_metadata(
    h0="No cointegration (unit root in pooled residual)",
    h1="Cointegration (homogeneous vector)",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:left,
    nobs=r.nobs, lags=r.lags, bandwidth=r.kernel_lags, kernel=:bartlett,
    reference="Kao (1999)")

_test_metadata(r::WesterlundResult) = _build_test_metadata(
    h0="No error correction (no cointegration)",
    h1="Error correction (cointegration)",
    cv_source=:asymptotic_normal,
    pvalue_method=(r.bootstrap > 0 ? :bootstrap_and_normal : :asymptotic_normal),
    tail=:left, nobs=r.nobs, lags=r.lags, bandwidth=r.lrwindow, kernel=:bartlett,
    deterministic=r.trend,
    reference="Westerlund (2007)")

_test_metadata(r::FisherJohansenResult) = _build_test_metadata(
    h0="Cointegration rank ≤ r across panel",
    h1="Cointegration rank > r",
    cv_source=r.combine, pvalue_method=:fisher_combination,
    tail=(r.combine in (:choi, :logit) ? :left : :right),
    lags=r.lags, deterministic=r.deterministic,
    reference="Maddala & Wu (1999); Choi (2001); Johansen (1995)")

_test_metadata(r::DumitrescuHurlinResult) = _build_test_metadata(
    h0="$(r.cause) does not Granger-cause $(r.effect) for any unit",
    h1="$(r.cause) Granger-causes $(r.effect) for some units",
    cv_source=:asymptotic_normal,
    pvalue_method=(r.bootstrap > 0 ? :block_bootstrap_and_normal : :asymptotic_normal),
    tail=:right, nobs=r.nobs, lags=r.p,
    reference="Dumitrescu & Hurlin (2012)")

_test_metadata(r::EDFTestResult) = _build_test_metadata(
    h0="Data follow the $(r.dist) distribution",
    h1="Data do not follow the $(r.dist) distribution",
    cv_source=:edf_table, pvalue_method=:edf_table_interp, tail=:right,
    nobs=r.nobs, deterministic=r.params,
    reference="Stephens (1974); D'Agostino & Stephens (1986)")

_test_metadata(r::EqualityTestResult) = _build_test_metadata(
    h0="Groups share a common distribution or parameter",
    h1="Groups differ",
    cv_source=(r.exact ? :exact : :asymptotic),
    pvalue_method=(r.exact ? :exact : :asymptotic),
    tail=:two_sided, nobs=sum(r.group_sizes), deterministic=r.test_name,
    reference="Student (1908); Welch (1947); Mann & Whitney (1947); Kruskal & Wallis (1952); Levene (1960)")

_test_metadata(r::CorTestResult) = _build_test_metadata(
    h0="No association (coefficient = 0)",
    h1="Nonzero association",
    cv_source=(r.exact ? :exact : :asymptotic),
    pvalue_method=(r.exact ? :exact : :asymptotic),
    tail=:two_sided, nobs=r.n, deterministic=r.method,
    reference="Pearson (1895); Spearman (1904); Kendall (1938); Knight (1966)")

_test_metadata(r::NormalityTestResult) = _build_test_metadata(
    h0="Residuals are multivariate normal",
    h1="Residuals are non-normal",
    cv_source=:asymptotic, pvalue_method=:asymptotic, tail=:right,
    nobs=r.n_obs, deterministic=r.test_name,
    reference="Jarque & Bera (1980); Mardia (1970); Doornik & Hansen (2008); Henze & Zirkler (1990)")

_test_metadata(r::GrangerCausalityResult) = _build_test_metadata(
    h0="Excluded lags are jointly zero (no Granger causality)",
    h1="At least one excluded lag coefficient is nonzero",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs, lags=r.p, deterministic=r.test_type,
    reference="Granger (1969)")

_test_metadata(r::LjungBoxResult) = _build_test_metadata(
    h0="No autocorrelation up to lag $(r.lags)",
    h1="Autocorrelation present within lags 1:$(r.lags)",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs, lags=r.lags,
    reference="Ljung & Box (1978)")

_test_metadata(r::BoxPierceResult) = _build_test_metadata(
    h0="No autocorrelation up to lag $(r.lags)",
    h1="Autocorrelation present within lags 1:$(r.lags)",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs, lags=r.lags,
    reference="Box & Pierce (1970)")

_test_metadata(r::DurbinWatsonResult) = _build_test_metadata(
    h0="No first-order autocorrelation",
    h1="First-order autocorrelation present",
    cv_source=:durbin_watson, pvalue_method=:approximate, tail=:two_sided,
    nobs=r.nobs, lags=1,
    reference="Durbin & Watson (1950, 1951)")

_test_metadata(r::LRTestResult) = _build_test_metadata(
    h0="Restricted model is correctly specified",
    h1="Unrestricted model fits significantly better",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs_unrestricted,
    reference="Wilks (1938)")

_test_metadata(r::LMTestResult) = _build_test_metadata(
    h0="Parameter restrictions hold",
    h1="Parameter restrictions are violated",
    cv_source=:asymptotic_chisq, pvalue_method=:asymptotic_chisq, tail=:right,
    nobs=r.nobs,
    reference="Rao (1948); Engle (1982)")

_test_metadata(r::ArellanoBondARTestResult) = _build_test_metadata(
    h0="No order-$(r.order) serial correlation in differenced residuals",
    h1="Order-$(r.order) serial correlation present",
    cv_source=:asymptotic_normal, pvalue_method=:asymptotic_normal, tail=:two_sided,
    lags=r.order,
    reference="Arellano & Bond (1991)")

_test_metadata(r::VARStationarityResult) = _build_test_metadata(
    h0="All companion eigenvalues lie strictly inside the unit circle",
    h1="At least one companion eigenvalue has modulus ≥ 1",
    cv_source=:unit_circle, pvalue_method=:eigenvalue_modulus, tail=:right,
    reference="Lutkepohl (2005)")

function _test_metadata(r::PanelUnitRootSummary)
    n_obs = nothing
    for sub in (r.panic, r.cips, r.moon_perron, r.llc, r.ips, r.breitung, r.fisher, r.hadri)
        if sub !== nothing
            n_obs = sub.nobs
            break
        end
    end
    _build_test_metadata(
        h0="Panel unit-root battery (mixed H₀: unit root vs Hadri stationarity null)",
        h1="Stationary panel (unit root for Hadri)",
        cv_source=:panel_unit_root_battery, pvalue_method=:mixed, tail=:mixed,
        nobs=n_obs,
        reference="Bai & Ng (2004); Pesaran (2007); Moon & Perron (2004); Levin, Lin & Chu (2002); Im, Pesaran & Shin (2003); Breitung (2000); Maddala & Wu (1999); Hadri (2000)")
end

_test_metadata(r::NormalityTestSuite) = _build_test_metadata(
    h0="Residuals are multivariate normal",
    h1="Residuals are non-normal",
    cv_source=:asymptotic, pvalue_method=:asymptotic, tail=:right,
    nobs=r.n_obs,
    reference="Jarque & Bera (1980); Mardia (1970); Doornik & Hansen (2008); Henze & Zirkler (1990)")

# =============================================================================
# DataFrames / DataAPI Metadata Interface
# =============================================================================

"""
    metadata(r::TestResult; style::Bool=false) -> NamedTuple
    metadata(r::TestResult, key::Union{Symbol,AbstractString}; style::Bool=false)
    metadata(r::TestResult, key::Union{Symbol,AbstractString}, default; style::Bool=false)

Return test specification metadata `(h0, h1, cv_source, pvalue_method, tail, nobs,
lags, bandwidth, kernel, deterministic, reference)` for any hypothesis-test or
diagnostic result struct in `src/teststat/`. When `style=true`, each value `v` is
wrapped as `(v, :note)` following the `DataAPI.metadata` convention.
"""
function DataFrames.metadata(r::_TestMetadataResult; style::Bool=false)
    nt = _test_metadata(r)
    style || return nt
    return NamedTuple{keys(nt)}(map(v -> (v, :note), values(nt)))
end

function DataFrames.metadata(r::_TestMetadataResult, key::Union{Symbol,AbstractString};
                             style::Bool=false)
    nt = _test_metadata(r)
    k = key isa Symbol ? key : Symbol(key)
    hasproperty(nt, k) || throw(KeyError(key))
    v = getproperty(nt, k)
    return style ? (v, :note) : v
end

function DataFrames.metadata(r::_TestMetadataResult, key::Union{Symbol,AbstractString},
                             default; style::Bool=false)
    nt = _test_metadata(r)
    k = key isa Symbol ? key : Symbol(key)
    hasproperty(nt, k) || return (style ? (default, :note) : default)
    v = getproperty(nt, k)
    return style ? (v, :note) : v
end

const _TEST_METADATA_KEYS = ("h0", "h1", "cv_source", "pvalue_method", "tail",
                             "nobs", "lags", "bandwidth", "kernel", "deterministic", "reference")

DataFrames.metadatakeys(::_TestMetadataResult) = _TEST_METADATA_KEYS
DataFrames.DataAPI.metadatasupport(::Type{<:_TestMetadataResult}) = (read=true, write=false)
