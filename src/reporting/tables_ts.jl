# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ── Test battery (#860) ───────────────────────────────────────────────────────
# Uniform one-row-per-test (or per-hypothesis) tables: test label, statistic,
# p-value, 5% decision mirroring show() (critical-value comparison with the
# show() tail when the type carries CVs, else p < 0.05), and 1/5/10% CVs.
# Test-specific findings (breaks, ranks, estimates) ride in extra columns;
# spec metadata (h0, h1, lags, df, nobs, kernels, cv_source, pvalue_method,
# reference) is exposed via `metadata(r; style=false)` alongside struct fields.

function _new_test_cols()
    return (
        test=String[],
        statistic=Float64[],
        p_value=Union{Missing,Float64}[],
        decision=Union{Missing,String}[],
        cv_1pct=Union{Missing,Float64}[],
        cv_5pct=Union{Missing,Float64}[],
        cv_10pct=Union{Missing,Float64}[],
    )
end

function _test_p(p)
    return (p === nothing || p === missing || !isfinite(Float64(p))) ? missing : Float64(p)
end

# Push one hypothesis row. `tail` is :left / :right for CV-based decisions
# (mirroring show()) or :p to decide by p-value even when CVs are printed.
function _test_push!(c, label, stat, p, cv, tail::Symbol)
    push!(c.test, label)
    push!(c.statistic, Float64(stat))
    pv = _test_p(p)
    push!(c.p_value, pv)
    hascv = cv !== nothing && !isempty(cv)
    if hascv
        push!(c.cv_1pct, Float64(cv[1]))
        push!(c.cv_5pct, Float64(cv[5]))
        push!(c.cv_10pct, Float64(cv[10]))
    else
        push!(c.cv_1pct, missing)
        push!(c.cv_5pct, missing)
        push!(c.cv_10pct, missing)
    end
    dec = if hascv && tail !== :p
        hit = tail === :left ? Float64(stat) < Float64(cv[5]) :
                               Float64(stat) > Float64(cv[5])
        hit ? "reject" : "fail to reject"
    elseif pv !== missing
        pv < 0.05 ? "reject" : "fail to reject"
    else
        missing
    end
    push!(c.decision, dec)
    return c
end

# --- Single-hypothesis tests: unit roots, breaks, panel, serial, others ---

function _coef_nt(r::ADFResult)
    return _test_push!(
        _new_test_cols(), "ADF", r.statistic, r.pvalue, r.critical_values, :left,
    )
end
function _coef_nt(r::KPSSResult)
    return _test_push!(
        _new_test_cols(), "KPSS", r.statistic, r.pvalue, r.critical_values, :right,
    )
end
function _coef_nt(r::PPResult)
    return _test_push!(
        _new_test_cols(), "Phillips-Perron", r.statistic, r.pvalue, r.critical_values,
        :left,
    )
end
function _coef_nt(r::ERSResult)
    return _test_push!(
        _new_test_cols(), "ERS point-optimal", r.P_T, r.pvalue, r.critical_values, :left,
    )
end

_idx_break_date(dts::Nothing, ::Any) = missing
_idx_break_date(dts::AbstractVector{<:AbstractString}, ::Nothing) = missing
_idx_break_date(dts::AbstractVector{<:AbstractString}, ::Missing) = missing
_idx_break_date(dts::AbstractVector{<:AbstractString}, idx::Integer) =
    (1 <= idx <= length(dts)) ? String(dts[idx]) : missing

function _coef_nt(r::ZAResult)
    c = _test_push!(
        _new_test_cols(), "Zivot-Andrews", r.statistic, r.pvalue, r.critical_values, :left,
    )
    base = merge(
        c, (break_index=[r.break_index], break_fraction=[Float64(r.break_fraction)]),
    )
    r.dates === nothing && return base
    return merge(base, (break_date=[_idx_break_date(r.dates, r.break_index)],))
end

function _coef_nt(r::AndrewsResult)
    c = _test_push!(
        _new_test_cols(), "Andrews $(r.test_type)", r.statistic, r.pvalue,
        r.critical_values, :p,
    )
    base = merge(
        c, (break_index=[r.break_index], break_fraction=[Float64(r.break_fraction)]),
    )
    r.dates === nothing && return base
    return merge(base, (break_date=[_idx_break_date(r.dates, r.break_index)],))
end

function _coef_nt(r::ADF2BreakResult)
    c = _test_push!(
        _new_test_cols(), "ADF two-break", r.statistic, r.pvalue, r.critical_values, :left,
    )
    base = merge(
        c,
        (
            break_1=[r.break1],
            break_2=[r.break2],
            breakfrac_1=[Float64(r.break1_fraction)],
            breakfrac_2=[Float64(r.break2_fraction)],
        ),
    )
    r.dates === nothing && return base
    bd1 = _idx_break_date(r.dates, r.break1)
    bd2 = _idx_break_date(r.dates, r.break2)
    bds = collect(skipmissing((bd1, bd2)))
    return merge(
        base,
        (
            break_date=[isempty(bds) ? missing : join(bds, ", ")],
            break_date_1=[bd1],
            break_date_2=[bd2],
        ),
    )
end

function _coef_nt(r::LMUnitRootResult)
    c = _test_push!(
        _new_test_cols(), "LM unit root", r.statistic, r.pvalue, r.critical_values, :left,
    )
    gd(i) = length(r.break_dates) >= i ? r.break_dates[i] : missing
    gf(i) = length(r.break_fractions) >= i ? Float64(r.break_fractions[i]) : missing
    base = merge(
        c,
        (break_1=[gd(1)], break_2=[gd(2)], breakfrac_1=[gf(1)], breakfrac_2=[gf(2)]),
    )
    r.dates === nothing && return base
    bd1 = _idx_break_date(r.dates, gd(1))
    bd2 = _idx_break_date(r.dates, gd(2))
    bds = collect(skipmissing((bd1, bd2)))
    return merge(
        base,
        (
            break_date=[isempty(bds) ? missing : join(bds, ", ")],
            break_date_1=[bd1],
            break_date_2=[bd2],
        ),
    )
end

function _coef_nt(r::FactorBreakResult)
    c = _test_push!(
        _new_test_cols(), "Factor break $(r.method)", r.statistic, r.pvalue, nothing, :p,
    )
    base = merge(c, (break_index=[r.break_date === nothing ? missing : r.break_date],))
    r.dates === nothing && return base
    return merge(base, (break_date=[_idx_break_date(r.dates, r.break_date)],))
end

function _coef_nt(r::LLCResult)
    return _test_push!(
        _new_test_cols(), "Levin-Lin-Chu", r.statistic, r.pvalue, _NORMAL_LEFT_CV, :left,
    )
end
function _coef_nt(r::IPSResult)
    return _test_push!(
        _new_test_cols(), "Im-Pesaran-Shin", r.statistic, r.pvalue, _NORMAL_LEFT_CV, :left,
    )
end
function _coef_nt(r::BreitungPanelResult)
    return _test_push!(
        _new_test_cols(), "Breitung", r.statistic, r.pvalue, _NORMAL_LEFT_CV, :left,
    )
end
function _coef_nt(r::HadriResult)
    return _test_push!(
        _new_test_cols(), "Hadri", r.statistic, r.pvalue, _NORMAL_RIGHT_CV, :right,
    )
end
function _coef_nt(r::PesaranCIPSResult)
    return _test_push!(
        _new_test_cols(), "Pesaran CIPS", r.cips_statistic, r.pvalue, r.critical_values,
        :left,
    )
end

function _coef_nt(r::FisherTestResult)
    return merge(
        _test_push!(
            _new_test_cols(), "Fisher periodicity", r.statistic, r.pvalue, nothing, :p,
        ),
        (peak_freq=[Float64(r.peak_freq)],),
    )
end
function _coef_nt(r::BartlettWhiteNoiseResult)
    return _test_push!(
        _new_test_cols(), "Bartlett white noise", r.statistic, r.pvalue, nothing, :p,
    )
end
function _coef_nt(r::LjungBoxResult)
    return _test_push!(_new_test_cols(), "Ljung-Box", r.statistic, r.pvalue, nothing, :p)
end
function _coef_nt(r::BoxPierceResult)
    return _test_push!(_new_test_cols(), "Box-Pierce", r.statistic, r.pvalue, nothing, :p)
end
function _coef_nt(r::DurbinWatsonResult)
    return _test_push!(
        _new_test_cols(), "Durbin-Watson", r.statistic, r.pvalue, nothing, :p,
    )
end

function _coef_nt(r::GrangerCausalityResult)
    c = _test_push!(
        _new_test_cols(), "Granger causality", r.statistic, r.pvalue, nothing, :p,
    )
    return merge(c, (cause=[join(string.(r.cause), ",")], effect=[r.effect]))
end

function _coef_nt(r::LRTestResult)
    return _test_push!(
        _new_test_cols(), "Likelihood ratio", r.statistic, r.pvalue, nothing, :p,
    )
end
function _coef_nt(r::LMTestResult)
    return _test_push!(
        _new_test_cols(), "Lagrange multiplier", r.statistic, r.pvalue, nothing, :p,
    )
end
function _coef_nt(r::EngleGrangerResult)
    return _test_push!(
        _new_test_cols(), "Engle-Granger", r.statistic, r.pvalue, nothing, :p,
    )
end
function _coef_nt(r::HansenInstabilityResult)
    return _test_push!(
        _new_test_cols(), "Hansen instability", r.statistic, r.pvalue, nothing, :p,
    )
end
function _coef_nt(r::ParkAddedResult)
    return _test_push!(
        _new_test_cols(), "Park added variables", r.statistic, r.pvalue, nothing, :p,
    )
end

function _coef_nt(r::BubbleResult)
    c = _test_push!(
        _new_test_cols(), r.kind == :sadf ? "SADF" : "GSADF",
        r.statistic, r.pvalue, r.critical_values, :right,
    )
    r.dates === nothing && return c
    eps_str = String[
        "$(r.dates[s])..$(r.dates[min(e, length(r.dates))])"
        for (s, e) in r.episodes if 1 <= s <= length(r.dates)
    ]
    return merge(c, (break_date=[isempty(eps_str) ? missing : join(eps_str, "; ")],))
end

function _coef_nt(r::EDFTestResult)
    label = get(_EDF_TEST_LABEL, r.test, string(r.test)) * " (" *
            get(_EDF_DIST_LABEL, r.dist, string(r.dist)) * ")"
    c = _test_push!(_new_test_cols(), label, r.statistic, r.pvalue, r.critical_values, :p)
    return merge(c, (raw_statistic=[Float64(r.raw_statistic)],))
end

function _coef_nt(r::EqualityTestResult)
    label = get(_EQ_TEST_LABELS, r.test_name, string(r.test_name))
    return _test_push!(_new_test_cols(), label, r.statistic, r.pvalue, nothing, :p)
end
function _coef_nt(r::PanelTestResult)
    return _test_push!(_new_test_cols(), r.test_name, r.statistic, r.pvalue, nothing, :p)
end
function _coef_nt(r::PVARTestResult)
    return _test_push!(_new_test_cols(), r.test_name, r.statistic, r.pvalue, nothing, :p)
end
function _coef_nt(r::NormalityTestResult)
    return _test_push!(
        _new_test_cols(), _normality_test_label(r), r.statistic, r.pvalue, nothing, :p,
    )
end

function _coef_nt(r::CorTestResult)
    method = if r.method === :pearson
        "Pearson"
    elseif r.method === :spearman
        "Spearman"
    else
        "Kendall"
    end
    c = _test_push!(
        _new_test_cols(), "Correlation ($method)", r.statistic, r.pvalue, nothing, :p,
    )
    hasci = r.method === :pearson && isfinite(r.ci_lower) && isfinite(r.ci_upper)
    return merge(
        c,
        (
            estimate=[Float64(r.estimate)],
            ci_lower=[hasci ? Float64(r.ci_lower) : missing],
            ci_upper=[hasci ? Float64(r.ci_upper) : missing],
        ),
    )
end

function _coef_nt(r::RegDiagnosticResult)
    c = _test_push!(_new_test_cols(), r.test_name, r.statistic, r.pvalue, nothing, :p)
    return merge(
        c,
        (
            f_stat=[r.f_stat === nothing ? missing : Float64(r.f_stat)],
            f_pvalue=[r.f_pvalue === nothing ? missing : Float64(r.f_pvalue)],
            aux_r2=[Float64(r.aux_r2)],
        ),
    )
end

function _coef_nt(r::DMTestResult)
    c = _test_push!(_new_test_cols(), "Diebold-Mariano", r.statistic, r.pvalue, nothing, :p)
    return merge(c, (dbar=[Float64(r.dbar)], lrvar=[Float64(r.lrvar)]))
end

function _coef_nt(r::ClarkWestResult)
    c = _test_push!(_new_test_cols(), "Clark-West", r.statistic, r.pvalue, nothing, :p)
    return merge(c, (fbar=[Float64(r.fbar)], lrvar=[Float64(r.lrvar)]))
end

function _coef_nt(r::ForecastEncompassingResult)
    c = _test_push!(
        _new_test_cols(), "Forecast encompassing", r.tstat, r.pvalue, nothing, :p,
    )
    return merge(c, (b1=[Float64(r.b1)], b2=[Float64(r.b2)]))
end

# --- Multi-hypothesis tests: named statistics, trace/max pairs, paths ---

function _test_named_rows!(c, prefix, names, stats, pvals)
    for s in eachindex(names, stats, pvals)
        _test_push!(c, "$prefix $(names[s])", stats[s], pvals[s], nothing, :p)
    end
    return c
end

function _coef_nt(r::KaoResult)
    return _test_named_rows!(_new_test_cols(), "Kao", r.names, r.statistics, r.pvalues)
end

function _coef_nt(r::PedroniResult)
    c = _test_named_rows!(_new_test_cols(), "Pedroni", r.names, r.statistics, r.pvalues)
    return merge(c, (raw=Float64.(collect(r.raw)),))
end

function _coef_nt(r::WesterlundResult)
    c = _test_named_rows!(_new_test_cols(), "Westerlund", r.names, r.statistics, r.pvalues)
    hasb = r.bootstrap > 0 && length(r.bootstrap_pvalues) == length(r.names)
    bp = Union{Missing,Float64}[
        hasb ? Float64(r.bootstrap_pvalues[s]) : missing for s in eachindex(r.names)
    ]
    return merge(c, (bootstrap_p=bp,))
end

function _coef_nt(r::FisherPanelResult)
    c = _new_test_cols()
    _test_push!(c, "P (Maddala-Wu)", r.P, r.P_pvalue, nothing, :p)
    _test_push!(c, "Z (Choi)", r.Z, r.Z_pvalue, nothing, :p)
    _test_push!(c, "L* (Choi)", r.Lstar, r.Lstar_pvalue, nothing, :p)
    _test_push!(c, "Pm (Choi)", r.Pm, r.Pm_pvalue, nothing, :p)
    return c
end

function _coef_nt(r::MoonPerronResult)
    c = _new_test_cols()
    _test_push!(c, "Moon-Perron t*_a", r.t_a_statistic, r.pvalue_a, nothing, :p)
    _test_push!(c, "Moon-Perron t*_b", r.t_b_statistic, r.pvalue_b, nothing, :p)
    return c
end

function _coef_nt(r::PhillipsOuliarisResult)
    c = _new_test_cols()
    _test_push!(c, "Phillips-Ouliaris Zt", r.statistic, r.pvalue, nothing, :p)
    _test_push!(c, "Phillips-Ouliaris Za", r.z_alpha, r.z_alpha_pvalue, nothing, :p)
    return c
end

function _coef_nt(r::DumitrescuHurlinResult)
    c = _new_test_cols()
    _test_push!(c, "Dumitrescu-Hurlin Zbar", r.Zbar, r.Zbar_pvalue, nothing, :p)
    _test_push!(c, "Dumitrescu-Hurlin Ztilde", r.Ztilde, r.Ztilde_pvalue, nothing, :p)
    bp = if r.bootstrap > 0 && isfinite(r.bootstrap_pvalue)
        Float64(r.bootstrap_pvalue)
    else
        missing
    end
    return merge(
        c,
        (
            Wbar=[Float64(r.Wbar), Float64(r.Wbar)],
            boot_p=[bp, missing],
            cause=[string(r.cause), string(r.cause)],
            effect=[string(r.effect), string(r.effect)],
        ),
    )
end

function _coef_nt(r::MincerZarnowitzResult)
    c = _new_test_cols()
    _test_push!(c, "Mincer-Zarnowitz Wald", r.wald, r.pvalue_wald, nothing, :p)
    _test_push!(c, "Mincer-Zarnowitz F", r.fstat, r.pvalue_f, nothing, :p)
    return merge(
        c,
        (
            a=[Float64(r.a), Float64(r.a)],
            b=[Float64(r.b), Float64(r.b)],
            se_a=[Float64(r.se[1]), Float64(r.se[1])],
            se_b=[Float64(r.se[2]), Float64(r.se[2])],
        ),
    )
end

function _coef_nt(r::FourierADFResult)
    c = _new_test_cols()
    _test_push!(c, "Fourier ADF", r.statistic, r.pvalue, r.critical_values, :left)
    _test_push!(c, "Fourier ADF F", r.f_statistic, r.f_pvalue, r.f_critical_values, :right)
    return merge(c, (frequency=[r.frequency, r.frequency],))
end

function _coef_nt(r::FourierKPSSResult)
    c = _new_test_cols()
    _test_push!(c, "Fourier KPSS", r.statistic, r.pvalue, r.critical_values, :right)
    _test_push!(c, "Fourier KPSS F", r.f_statistic, r.f_pvalue, r.f_critical_values, :right)
    return merge(c, (frequency=[r.frequency, r.frequency],))
end

function _coef_nt(r::GregoryHansenResult)
    c = _new_test_cols()
    brk = Int[]
    _test_push!(
        c, "Gregory-Hansen ADF*", r.adf_statistic, r.adf_pvalue, r.adf_critical_values,
        :left,
    )
    push!(brk, r.adf_break)
    _test_push!(
        c, "Gregory-Hansen Zt*", r.zt_statistic, r.zt_pvalue, r.adf_critical_values, :left,
    )
    push!(brk, r.zt_break)
    _test_push!(
        c, "Gregory-Hansen Za*", r.za_statistic, r.za_pvalue, r.za_critical_values, :left,
    )
    push!(brk, r.za_break)
    base = merge(c, (break_index=brk,))
    r.dates === nothing && return base
    return merge(base, (break_date=[_idx_break_date(r.dates, b) for b in brk],))
end

function _coef_nt(r::NgPerronResult)
    c = _new_test_cols()
    pvals = _ng_perron_pvalues(r)
    for (i, (nm, st)) in enumerate((("MZa", r.MZa), ("MZt", r.MZt), ("MSB", r.MSB), ("MPT", r.MPT)))
        _test_push!(c, "Ng-Perron $nm", st, pvals[i], r.critical_values[Symbol(nm)], :left)
    end
    return c
end

function _coef_nt(r::DFGLSResult)
    c = _new_test_cols()
    _test_push!(c, "DF-GLS τ", r.statistic, r.pvalue, r.critical_values, :left)
    _test_push!(c, "ERS Pt", r.pt_statistic, r.pt_pvalue, r.pt_critical_values, :left)
    m_pvals = _dfgls_m_pvalues(r)
    for (i, (nm, st)) in enumerate((("MZa", r.MZa), ("MZt", r.MZt), ("MSB", r.MSB), ("MPT", r.MPT)))
        _test_push!(c, "DF-GLS $nm", st, m_pvals[i], r.mgls_critical_values[Symbol(nm)], :left)
    end
    return c
end

function _coef_nt(r::JohansenResult)
    c = _new_test_cols()
    rk = Int[]
    kd = String[]
    for i in eachindex(r.trace_stats)
        rank = i - 1
        cvt = Dict(
            1 => r.critical_values_trace[i, 3],
            5 => r.critical_values_trace[i, 2],
            10 => r.critical_values_trace[i, 1],
        )
        _test_push!(
            c, "Johansen trace (rank ≤ $rank)",
            r.trace_stats[i], r.trace_pvalues[i], cvt, :right,
        )
        push!(rk, rank)
        push!(kd, "trace")
        cvm = Dict(
            1 => r.critical_values_max[i, 3],
            5 => r.critical_values_max[i, 2],
            10 => r.critical_values_max[i, 1],
        )
        _test_push!(
            c, "Johansen max (rank = $rank)",
            r.max_eigen_stats[i], r.max_eigen_pvalues[i], cvm, :right,
        )
        push!(rk, rank)
        push!(kd, "max")
    end
    return merge(c, (rank=rk, kind=kd))
end

function _coef_nt(r::FisherJohansenResult)
    c = _new_test_cols()
    rk = Int[]
    kd = String[]
    for j in eachindex(r.ranks)
        _test_push!(
            c, "Fisher-Johansen trace (rank ≤ $(r.ranks[j]))",
            r.trace_statistics[j], r.trace_pvalues[j], nothing, :p,
        )
        push!(rk, r.ranks[j])
        push!(kd, "trace")
        _test_push!(
            c, "Fisher-Johansen max (rank = $(r.ranks[j]))",
            r.max_statistics[j], r.max_pvalues[j], nothing, :p,
        )
        push!(rk, r.ranks[j])
        push!(kd, "max")
    end
    return merge(c, (rank=rk, kind=kd))
end

function _coef_nt(r::PANICResult)
    c = _new_test_cols()
    for j in 1:r.n_factors
        _test_push!(
            c, "PANIC factor $j",
            r.factor_adf_stats[j], r.factor_adf_pvalues[j], nothing, :p,
        )
    end
    _test_push!(c, "PANIC pooled", r.pooled_statistic, r.pooled_pvalue, nothing, :p)
    return c
end

function _coef_nt(r::HEGYResult)
    c = _new_test_cols()
    pvals = _hegy_pvalues(r)
    idx = 1
    _test_push!(c, "HEGY t(0)", r.t_zero, pvals[idx], r.t_zero_cv, :left)
    idx += 1
    _test_push!(c, "HEGY t(π)", r.t_nyquist, pvals[idx], r.t_nyquist_cv, :left)
    idx += 1
    for (i, F) in enumerate(r.pair_F)
        freq_s = round(r.pair_freqs[i]; digits=3)
        _test_push!(c, "HEGY F(ω=$freq_s)", F, pvals[idx], r.pair_F_cv, :right)
        idx += 1
    end
    _test_push!(c, "HEGY F seasonal", r.F_seasonal, idx <= length(pvals) ? pvals[idx] : missing, nothing, :p)
    idx += 1
    _test_push!(c, "HEGY F all", r.F_all, idx <= length(pvals) ? pvals[idx] : missing, nothing, :p)
    return c
end

function _coef_nt(r::VarianceRatioResult)
    c = _new_test_cols()
    qv = Union{Missing,Int}[]
    vrv = Union{Missing,Float64}[]
    boot = Union{Missing,Float64}[]
    nq = length(r.q)
    for i in 1:nq
        _test_push!(c, "VR Z(q=$(r.q[i]))", r.z[i], r.z_pvalue[i], nothing, :p)
        push!(qv, r.q[i])
        push!(vrv, Float64(r.vr[i]))
        push!(boot, missing)
        has_zb = r.bootstrap > 0 && length(r.z_star_boot_pvalue) >= i &&
                 isfinite(r.z_star_boot_pvalue[i])
        zb = has_zb ? Float64(r.z_star_boot_pvalue[i]) : missing
        _test_push!(c, "VR Z*(q=$(r.q[i]))", r.z_star[i], r.z_star_pvalue[i], nothing, :p)
        push!(qv, r.q[i])
        push!(vrv, Float64(r.vr[i]))
        push!(boot, zb)
    end
    if r.wright
        for i in 1:nq
            for (nm, st, pv) in (
                ("R1", r.R1, r.R1_pvalue),
                ("R2", r.R2, r.R2_pvalue),
                ("S1", r.S1, r.S1_pvalue),
            )
                _test_push!(c, "Wright $nm(q=$(r.q[i]))", st[i], pv[i], nothing, :p)
                push!(qv, r.q[i])
                push!(vrv, missing)
                push!(boot, missing)
            end
        end
    end
    cdb = isfinite(r.cd_boot_pvalue) ? Float64(r.cd_boot_pvalue) : missing
    _test_push!(c, "Chow-Denning CD", r.cd_stat, r.cd_pvalue, nothing, :p)
    push!(qv, missing)
    push!(vrv, missing)
    push!(boot, cdb)
    _test_push!(c, "Chow-Denning CD*", r.cd_star_stat, r.cd_star_pvalue, nothing, :p)
    push!(qv, missing)
    push!(vrv, missing)
    push!(boot, cdb)
    return merge(c, (q=qv, vr=vrv, boot_p=boot))
end

function _coef_nt(r::BDSResult)
    c = _new_test_cols()
    mv = Int[]
    ev = Float64[]
    cvv = Float64[]
    boot = Union{Missing,Float64}[]
    for (im, m) in enumerate(r.m), (je, eps_val) in enumerate(r.eps)
        _test_push!(c, "BDS", r.statistic[im, je], r.pvalue[im, je], nothing, :p)
        push!(mv, m)
        push!(ev, Float64(eps_val))
        push!(cvv, Float64(r.C[im, je]))
        bp = r.boot_pvalue[im, je]
        push!(boot, isfinite(bp) ? Float64(bp) : missing)
    end
    return merge(c, (m=mv, eps=ev, C_m=cvv, boot_p=boot))
end

function _coef_nt(r::BaiPerronResult)
    c = _new_test_cols()
    for l in eachindex(r.supf_stats)
        _test_push!(
            c, "Bai-Perron sup-F($l)", r.supf_stats[l], r.supf_pvalues[l], nothing, :p,
        )
    end
    for i in eachindex(r.sequential_stats)
        _test_push!(
            c, "Bai-Perron seq($(i + 1)|$i)",
            r.sequential_stats[i], r.sequential_pvalues[i], nothing, :p,
        )
    end
    r.dates === nothing && return c
    bds = String[r.dates[b] for b in r.break_dates if 1 <= b <= length(r.dates)]
    bd_val = isempty(bds) ? missing : join(bds, ", ")
    return merge(c, (break_date=fill(bd_val, length(c.test)),))
end

# --- Battery suites (stacked member rows) + stability paths ---

function _stack_test_rows!(c, nt)
    append!(c.test, nt.test)
    append!(c.statistic, nt.statistic)
    append!(c.p_value, nt.p_value)
    append!(c.decision, nt.decision)
    append!(c.cv_1pct, nt.cv_1pct)
    append!(c.cv_5pct, nt.cv_5pct)
    append!(c.cv_10pct, nt.cv_10pct)
    return c
end

function _coef_nt(s::NormalityTestSuite)
    c = _new_test_cols()
    for r in s.results
        _stack_test_rows!(c, _coef_nt(r))
    end
    return c
end

function _coef_nt(s::PanelUnitRootSummary)
    c = _new_test_cols()
    for m in (s.panic, s.cips, s.moon_perron, s.llc, s.ips, s.breitung, s.fisher, s.hadri)
        m === nothing && continue
        _stack_test_rows!(c, _coef_nt(m))
    end
    return c
end

# --- DSGE / HA-DSGE solutions and simulations (#861) ---

# First-order policy functions in long (block, equation, variable) shape;
# v = [states; shocks] columns use state names then `spec.exog` shock names.
# Higher-order tensors and the steady state keep their native shapes (fields).
function _coef_nt(sol::PerturbationSolution)
    states = sol.spec.varnames[sol.state_indices]
    controls = sol.spec.varnames[sol.control_indices]
    vnames = vcat(states, string.(sol.spec.exog))
    block = String[]
    equation = String[]
    variable = String[]
    coef = Float64[]
    for i in axes(sol.gx, 1), j in axes(sol.gx, 2)
        push!(block, "g")
        push!(equation, controls[i])
        push!(variable, vnames[j])
        push!(coef, Float64(sol.gx[i, j]))
    end
    for i in axes(sol.hx, 1), j in axes(sol.hx, 2)
        push!(block, "h")
        push!(equation, states[i])
        push!(variable, vnames[j])
        push!(coef, Float64(sol.hx[i, j]))
    end
    return (block=block, equation=equation, variable=variable, coefficient=coef)
end

# Linear law of motion y = C + G1·y₋ + impact·ε in the same long shape; the
# constant block completes the law (variable == "constant").
function _coef_nt(sol::DSGESolution)
    vn = sol.spec.varnames
    sn = string.(sol.spec.exog)
    block = String[]
    equation = String[]
    variable = String[]
    coef = Float64[]
    for i in axes(sol.G1, 1), j in axes(sol.G1, 2)
        push!(block, "G1")
        push!(equation, vn[i])
        push!(variable, vn[j])
        push!(coef, Float64(sol.G1[i, j]))
    end
    for i in axes(sol.impact, 1), j in axes(sol.impact, 2)
        push!(block, "impact")
        push!(equation, vn[i])
        push!(variable, sn[j])
        push!(coef, Float64(sol.impact[i, j]))
    end
    for i in eachindex(sol.C_sol)
        push!(block, "C")
        push!(equation, vn[i])
        push!(variable, "constant")
        push!(coef, Float64(sol.C_sol[i]))
    end
    return (block=block, equation=equation, variable=variable, coefficient=coef)
end

# Equilibrium scalars: prices and aggregates, name-sorted for determinism.
function _coef_nt(ss::HASteadyState)
    block = String[]
    name = String[]
    value = Float64[]
    for (k, v) in sort!(collect(ss.prices); by=first)
        push!(block, "price")
        push!(name, string(k))
        push!(value, Float64(v))
    end
    for (k, v) in sort!(collect(ss.aggregates); by=first)
        push!(block, "aggregate")
        push!(name, string(k))
        push!(value, Float64(v))
    end
    return (block=block, name=name, value=value)
end

# Posterior simulation fan in (period, variable) long shape with outer bands.
function _coef_nt(s::BayesianDSGESimulation)
    Tp, nv = size(s.point_estimate)
    nq = size(s.quantiles, 3)
    period = Int[]
    variable = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for t in 1:Tp, v in 1:nv
        push!(period, t)
        push!(variable, s.variables[v])
        push!(value, Float64(s.point_estimate[t, v]))
        push!(lower, nq > 0 ? Float64(s.quantiles[t, v, 1]) : missing)
        push!(upper, nq > 0 ? Float64(s.quantiles[t, v, nq]) : missing)
    end
    return (period=period, variable=variable, value=value, lower=lower, upper=upper)
end

function _coef_nt(pf::PerfectForesightPath)
    Tp, nv = size(pf.path)
    period = Int[]
    variable = String[]
    level = Float64[]
    deviation = Float64[]
    for t in 1:Tp, v in 1:nv
        push!(period, t)
        push!(variable, pf.spec.varnames[v])
        push!(level, Float64(pf.path[t, v]))
        push!(deviation, Float64(pf.deviations[t, v]))
    end
    return (period=period, variable=variable, level=level, deviation=deviation)
end

function _coef_nt(sol::OccBinSolution)
    Tp, nv = size(sol.piecewise_path)
    period = Int[]
    variable = String[]
    linear = Float64[]
    piecewise = Float64[]
    for t in 1:Tp, v in 1:nv
        push!(period, t)
        push!(variable, sol.varnames[v])
        push!(linear, Float64(sol.linear_path[t, v]))
        push!(piecewise, Float64(sol.piecewise_path[t, v]))
    end
    return (period=period, variable=variable, linear=linear, piecewise=piecewise)
end

function _coef_nt(oirf::OccBinIRF)
    H, nv = size(oirf.piecewise)
    horizon = Int[]
    variable = String[]
    shock = String[]
    linear = Float64[]
    piecewise = Float64[]
    for h in 1:H, v in 1:nv
        push!(horizon, h - 1)
        push!(variable, oirf.varnames[v])
        push!(shock, oirf.shock_name)
        push!(linear, Float64(oirf.linear[h, v]))
        push!(piecewise, Float64(oirf.piecewise[h, v]))
    end
    return (
        horizon=horizon, variable=variable, shock=shock,
        linear=linear, piecewise=piecewise,
    )
end

# CUSUM path in (period) long shape with per-point band breaches.
function _coef_nt(r::StabilityResult)
    n = length(r.tindex)
    stat = Float64.(collect(r.stat_path))
    upper = Float64.(collect(r.upper))
    lower = Float64.(collect(r.lower))
    breached = Bool[
        !isnan(s) && (s < lo || s > up) for (s, lo, up) in zip(stat, lower, upper)
    ]
    return (
        period=collect(r.tindex), kind=fill(string(r.kind), n), stat=stat,
        upper=upper, lower=lower, breached=breached,
    )
end

# Companion eigenvalues in (eigen) long shape.
function _coef_nt(r::VARStationarityResult)
    n = length(r.eigenvalues)
    return (
        test=fill("VAR stationarity", n),
        eigen_index=collect(1:n),
        re=Float64[real(e) for e in r.eigenvalues],
        im=Float64[imag(e) for e in r.eigenvalues],
        modulus=Float64[abs(e) for e in r.eigenvalues],
        is_stationary=fill(r.is_stationary, n),
    )
end

# ─────────────────────────────────────────────────────────────────────────────
# Tables.jl source interface for coefficient-bearing types
# ─────────────────────────────────────────────────────────────────────────────

const _COEF_TABLE_TYPES = (
    RegModel, LogitModel, ProbitModel, PanelRegModel, PanelIVModel,
    PanelLogitModel, PanelProbitModel, MarginalEffects, OrderedLogitModel,
    OrderedProbitModel, MultinomialLogitModel, VARModel, DIDResult, DIDAggResult, PoissonModel,
    NegBinModel, QuantileRegModel, RDDResult, SURModel, ThreeSLSModel, EventStudyLP,
    LPDiDResult, BaconDecomposition, MultinomialMarginalEffects, ForecastEvaluation,
    ForecastCombination, PolicyCounterfactual, CounterfactualMoments,
    CounterfactualHistory, BaselinePath, OPPSequence,
    ForecastSufficiency, OPPResult, ConstrainedOPPResult, PolicyCausalEffects,
    ModelBankMember, SpanningDiagnostic, WoldRepresentation,
    ModestyDiagnostic, LucasWedgeDecomposition,
    LeontiefModel, GhoshModel, LinkageResult, IOMultipliers,
    FootprintResult, SDAResult, RegionalFootprintResult,
)

const _SIMPLE_COEF_SCHEMA = Tables.Schema(
    (:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _SIMPLE_OMITTED_COEF_SCHEMA = Tables.Schema(
    (:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper, :omitted),
    (String, Float64, Float64, Float64, Float64, Float64, Float64, Bool),
)
const _VAR_COEF_SCHEMA = Tables.Schema(
    (:equation, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (String, String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _BLOCK_COEF_SCHEMA = Tables.Schema(
    (:block, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (String, String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _ALT_COEF_SCHEMA = Tables.Schema(
    (:alternative, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (String, String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _TAU_COEF_SCHEMA = Tables.Schema(
    (:tau, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (Float64, String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _EVENT_COEF_SCHEMA = Tables.Schema(
    (:event_time, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper),
    (Int, String, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _EVENT_BAND_COEF_SCHEMA = Tables.Schema(
    (:event_time, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper,
     :omitted, :band_type, :crit_value, :conf_level),
    (Int, String, Float64, Float64, Float64, Float64, Float64, Float64,
     Bool, Symbol, Float64, Float64),
)
const _DID_AGG_COEF_SCHEMA = Tables.Schema(
    (:type, :coord, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper,
     :band_type, :crit_value, :conf_level),
    (Symbol, Union{Missing,Int}, String, Float64, Float64, Float64, Float64, Float64, Float64,
     Symbol, Float64, Float64),
)
const _RDD_COEF_SCHEMA = Tables.Schema(
    (:term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper, :h, :b),
    (String, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64),
)
const _SUR_COEF_SCHEMA = Tables.Schema(
    (:equation, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper,
     :nobs, :mcelroy_r2, :det_sigma, :loglik),
    (String, String, Float64, Float64, Float64, Float64, Float64, Float64,
     Int, Float64, Float64, Float64),
)
const _THREESLS_COEF_SCHEMA = Tables.Schema(
    (:equation, :term, :estimate, :std_error, :stat, :p_value, :ci_lower, :ci_upper,
     :nobs, :mcelroy_r2, :det_sigma, :n_instruments),
    (String, String, Float64, Float64, Float64, Float64, Float64, Float64,
     Int, Float64, Float64, Int),
)

const _STATIC_COEF_SCHEMAS = Dict{Type,Tables.Schema}(
    RegModel => _SIMPLE_OMITTED_COEF_SCHEMA,
    PanelRegModel => _SIMPLE_OMITTED_COEF_SCHEMA,
    PanelIVModel => _SIMPLE_COEF_SCHEMA,
    LogitModel => _SIMPLE_COEF_SCHEMA,
    ProbitModel => _SIMPLE_COEF_SCHEMA,
    PanelLogitModel => _SIMPLE_COEF_SCHEMA,
    PanelProbitModel => _SIMPLE_COEF_SCHEMA,
    MarginalEffects => _SIMPLE_COEF_SCHEMA,
    PoissonModel => _SIMPLE_COEF_SCHEMA,
    VARModel => _VAR_COEF_SCHEMA,
    OrderedLogitModel => _BLOCK_COEF_SCHEMA,
    OrderedProbitModel => _BLOCK_COEF_SCHEMA,
    NegBinModel => _BLOCK_COEF_SCHEMA,
    MultinomialLogitModel => _ALT_COEF_SCHEMA,
    QuantileRegModel => _TAU_COEF_SCHEMA,
    DIDResult => _EVENT_BAND_COEF_SCHEMA,
    DIDAggResult => _DID_AGG_COEF_SCHEMA,
    EventStudyLP => _EVENT_COEF_SCHEMA,
    RDDResult => _RDD_COEF_SCHEMA,
    SURModel => _SUR_COEF_SCHEMA,
    ThreeSLSModel => _THREESLS_COEF_SCHEMA,
)

for MT in _COEF_TABLE_TYPES
    @eval Tables.istable(::Type{<:$MT}) = true
    @eval Tables.columnaccess(::Type{<:$MT}) = true
    @eval Tables.rowaccess(::Type{<:$MT}) = true
    @eval Tables.columns(m::$MT) = _coef_nt(m)
    @eval Tables.rows(m::$MT) = Tables.rows(Tables.columns(m))
    if haskey(_STATIC_COEF_SCHEMAS, MT)
        sch = _STATIC_COEF_SCHEMAS[MT]
        @eval Tables.schema(::$MT) = $sch
    else
        @eval Tables.schema(m::$MT) = Tables.schema(_coef_nt(m))
    end
end

# Test-battery result types share the same Tables.jl wiring; their `_coef_nt`
# builders emit the uniform one-row-per-hypothesis shape (#860).
const _TEST_TABLE_TYPES = (
    ADFResult, KPSSResult, PPResult, ERSResult,
    ZAResult, AndrewsResult, ADF2BreakResult, LMUnitRootResult, FactorBreakResult,
    LLCResult, IPSResult, BreitungPanelResult, HadriResult, PesaranCIPSResult,
    FisherTestResult, BartlettWhiteNoiseResult, LjungBoxResult, BoxPierceResult,
    DurbinWatsonResult, GrangerCausalityResult, LRTestResult, LMTestResult,
    EngleGrangerResult, HansenInstabilityResult, ParkAddedResult, BubbleResult,
    EDFTestResult, EqualityTestResult, PanelTestResult, PVARTestResult,
    NormalityTestResult, CorTestResult, RegDiagnosticResult, DMTestResult,
    ClarkWestResult, ForecastEncompassingResult, KaoResult, PedroniResult,
    WesterlundResult, FisherPanelResult, MoonPerronResult, PhillipsOuliarisResult,
    DumitrescuHurlinResult, MincerZarnowitzResult, FourierADFResult,
    FourierKPSSResult, GregoryHansenResult, NgPerronResult, DFGLSResult,
    JohansenResult, FisherJohansenResult, PANICResult, HEGYResult,
    VarianceRatioResult, BDSResult, BaiPerronResult, NormalityTestSuite,
    PanelUnitRootSummary, StabilityResult, VARStationarityResult,
)

for MT in _TEST_TABLE_TYPES
    @eval Tables.istable(::Type{<:$MT}) = true
    @eval Tables.columnaccess(::Type{<:$MT}) = true
    @eval Tables.rowaccess(::Type{<:$MT}) = true
    @eval Tables.columns(m::$MT) = _coef_nt(m)
    @eval Tables.rows(m::$MT) = Tables.rows(Tables.columns(m))
    @eval Tables.schema(m::$MT) = Tables.schema(_coef_nt(m))
end

# DSGE / HA-DSGE solutions and simulations (#861).
const _DSGE_TABLE_TYPES = (
    PerturbationSolution, DSGESolution, HASteadyState,
    BayesianDSGESimulation, PerfectForesightPath, OccBinSolution, OccBinIRF,
)

for MT in _DSGE_TABLE_TYPES
    @eval Tables.istable(::Type{<:$MT}) = true
    @eval Tables.columnaccess(::Type{<:$MT}) = true
    @eval Tables.rowaccess(::Type{<:$MT}) = true
    @eval Tables.columns(m::$MT) = _coef_nt(m)
    @eval Tables.rows(m::$MT) = Tables.rows(Tables.columns(m))
    @eval Tables.schema(m::$MT) = Tables.schema(_coef_nt(m))
end

