# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Publication-quality show methods for unit root, cointegration, independence,
and equality test results using shared `_hypothesis_test_table` and PrettyTables utilities.
"""

# =============================================================================
# Shared Internal Helpers for Test Displays
# =============================================================================

"""
    _cv_bounded_display(stat, pval, cv; reject_direction=:less) -> (pval_str, stars)

Format a CV-interpolated p-value and matching significance stars against 1%/5%/10%
critical values so that bounded strings (`"<0.01"`, `">0.10"`), stars, and
`_graded_test_conclusion` always agree.
"""
function _cv_bounded_display(stat::Real, pval::Real, cv::Dict{Int,<:Real};
                             reject_direction::Symbol=:less)
    c1, c5, c10 = cv[1], cv[5], cv[10]
    if reject_direction === :less
        stars = stat < c1 ? "***" : (stat < c5 ? "**" : (stat < c10 ? "*" : ""))
        pval_str = stat < c1 ? "<0.01" : (stat > c10 ? ">0.10" : _format_pvalue(pval))
    else
        stars = stat > c1 ? "***" : (stat > c5 ? "**" : (stat > c10 ? "*" : ""))
        pval_str = stat > c1 ? "<0.01" : (stat < c10 ? ">0.10" : _format_pvalue(pval))
    end
    return pval_str, stars
end

"""Canonical `1% | 5% | 10%` critical-value Pair vector from a Dict{Int}."""
_cv_pairs(cv::Dict{Int,<:Real}) = Pair{String,Any}[
    "1%" => cv[1],
    "5%" => cv[5],
    "10%" => cv[10],
]

"""Compute `(stars, decision_label)` for a row in a multi-statistic CV table."""
function _cv_decision(stat::Real, cv1::Real, cv5::Real, cv10::Real;
                      reject_direction::Symbol=:greater)
    s = float(stat)
    r1  = reject_direction === :less ? (s < float(cv1))  : (s > float(cv1))
    r5  = reject_direction === :less ? (s < float(cv5))  : (s > float(cv5))
    r10 = reject_direction === :less ? (s < float(cv10)) : (s > float(cv10))
    r1  && return ("***", "Reject (1%)")
    r5  && return ("**",  "Reject (5%)")
    r10 && return ("*",   "Reject (10%)")
    return ("", "Fail to reject")
end

"""Render a two-row `1% | 5% | 10%` critical-value table and standard significance note."""
function _two_row_cv_table(io::IO, cv1::Dict{Int,<:Real}, cv2::Dict{Int,<:Real},
                           row_labels::Vector{String})
    cv_mat = Matrix{Any}(undef, 2, 3)
    for (i, cv) in enumerate((cv1, cv2))
        cv_mat[i, 1] = _fmt(cv[1]; digits=4)
        cv_mat[i, 2] = _fmt(cv[5]; digits=4)
        cv_mat[i, 3] = _fmt(cv[10]; digits=4)
    end
    _pretty_table(io, cv_mat;
        title = "Critical Values",
        column_labels = ["1%", "5%", "10%"],
        alignment = :r,
        row_labels = row_labels,
    )
    _show_note(io, "*** p<0.01, ** p<0.05, * p<0.10")
    return nothing
end

"""Render the specification block for multi-statistic hypothesis tests."""
function _multi_test_spec_table(io::IO, title::AbstractString, h0::AbstractString,
                                h1::AbstractString, spec_rows::AbstractVector{<:Pair})
    spec = Vector{Pair{String,Any}}()
    push!(spec, "Null hypothesis (H₀)" => String(h0))
    !isempty(h1) && push!(spec, "Alternative (H₁)" => String(h1))
    for p in spec_rows
        push!(spec, string(first(p)) => last(p))
    end
    mat = Matrix{Any}(undef, length(spec), 2)
    for (i, p) in enumerate(spec)
        mat[i, 1] = first(p)
        mat[i, 2] = last(p)
    end
    _pretty_table(io, mat; title=String(title), column_labels=["", ""], alignment=[:l, :r])
    return nothing
end

"""Render conclusion row + backend-aware note for multi-statistic hypothesis tests."""
function _multi_test_footer(io::IO, conclusion::AbstractString;
                            note::AbstractString="*** p<0.01, ** p<0.05, * p<0.10")
    _pretty_table(io, Any["Conclusion" String(conclusion)];
                  column_labels=["", ""], alignment=[:l, :l])
    !isempty(note) && _show_note(io, note)
    return nothing
end

"""Format a statistic value with trailing significance stars."""
_stat_with_stars(val::Real, stars::AbstractString; digits::Int=4) =
    isempty(stars) ? _fmt(val; digits=digits) : string(_fmt(val; digits=digits), " ", stars)

"""Format a 1-based break observation index with optional calendar date string."""
@inline function _fmt_break_obs(dates::Union{Nothing,Vector{String}}, idx::Int)
    (dates !== nothing && 1 <= idx <= length(dates)) ? string(dates[idx], " (obs ", idx, ")") : string("obs ", idx)
end

function _johansen_det_name(d::Symbol)
    d === :none ? "No deterministic terms" :
    d === :constant ? "Constant in cointegrating equation" :
    d === :unrestricted_constant ? "Unrestricted constant" :
    d === :trend ? "Linear trend in cointegrating equation" :
    d === :unrestricted_trend ? "Unrestricted linear trend" : string(d)
end

# =============================================================================
# Single-Series Unit Root & Stationarity Tests
# =============================================================================

function Base.show(io::IO, r::ADFResult)
    _hypothesis_test_table(io, "Augmented Dickey-Fuller Unit Root Test";
        h0 = "Series has a unit root (non-stationary)",
        h1 = "Series is stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Lag length" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Test statistic (τ)",
        dist_label = "Dickey-Fuller (MacKinnon)",
        pvalue = r.pvalue,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::KPSSResult)
    stationarity_type = r.regression == :constant ? "level" : "trend"
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:greater)
    _hypothesis_test_table(io, "KPSS Stationarity Test";
        h0 = string("Series is ", stationarity_type, " stationary"),
        h1 = "Series has a unit root",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Bandwidth (Bartlett)" => r.bandwidth,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "LM statistic",
        dist_label = "KPSS asymptotic",
        pvalue = pval_str,
        stars = stars,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :greater,
    )
end

function Base.show(io::IO, r::PPResult)
    _hypothesis_test_table(io, "Phillips-Perron Unit Root Test";
        h0 = "Series has a unit root (non-stationary)",
        h1 = "Series is stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Bandwidth (Newey-West)" => r.bandwidth,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Adj. t-statistic (Zₜ)",
        dist_label = "Dickey-Fuller (MacKinnon)",
        pvalue = r.pvalue,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::ZAResult)
    break_type = r.regression == :constant ? "intercept" :
                 r.regression == :trend ? "trend" : "intercept and trend"
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    has_cal = r.dates !== nothing && 1 <= r.break_index <= length(r.dates)
    brk_pair = has_cal ? ("Break date" => string(r.dates[r.break_index], " (obs ", r.break_index, ")")) :
                         ("Break index" => r.break_index)
    _hypothesis_test_table(io, "Zivot-Andrews Unit Root Test with Structural Break";
        h0 = "Series has a unit root without structural break",
        h1 = string("Series is stationary with break in ", break_type),
        spec_rows = Pair{String,Any}[
            "Break type" => _regression_name(r.regression),
            "Lag length" => r.lags,
            "Observations" => r.nobs,
            brk_pair,
            "Break location" => string(_fmt_pct(r.break_fraction; digits=1), " of sample"),
        ],
        statistic = r.statistic,
        stat_label = "Minimum t-statistic",
        dist_label = "Zivot-Andrews (1992)",
        pvalue = pval_str,
        stars = stars,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::NgPerronResult)
    _multi_test_spec_table(io, "Ng-Perron Unit Root Tests (GLS Detrended)",
        "Series has a unit root (non-stationary)",
        "Series is stationary",
        Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Observations" => r.nobs,
        ])

    specs = (
        ("MZα", r.MZa, r.critical_values[:MZa]),
        ("MZₜ", r.MZt, r.critical_values[:MZt]),
        ("MSB", r.MSB, r.critical_values[:MSB]),
        ("MPT", r.MPT, r.critical_values[:MPT]),
    )
    stats_data = Matrix{Any}(undef, 4, 6)
    n_reject_5 = 0
    for (i, (lbl, val, cv)) in enumerate(specs)
        stars, dec = _cv_decision(val, cv[1], cv[5], cv[10]; reject_direction=:less)
        val < cv[5] && (n_reject_5 += 1)
        stats_data[i, 1] = lbl
        stats_data[i, 2] = _stat_with_stars(val, stars)
        stats_data[i, 3] = _fmt(cv[1]; digits=4)
        stats_data[i, 4] = _fmt(cv[5]; digits=4)
        stats_data[i, 5] = _fmt(cv[10]; digits=4)
        stats_data[i, 6] = dec
    end
    _pretty_table(io, stats_data;
        title = "Test Statistics",
        column_labels = ["Statistic", "Value", "1% CV", "5% CV", "10% CV", "Decision"],
        alignment = [:l, :r, :r, :r, :r, :l],
    )
    mzt_cv = r.critical_values[:MZt]
    concl = string(_graded_test_conclusion(
        statistic = r.MZt,
        cv_1 = mzt_cv[1], cv_5 = mzt_cv[5], cv_10 = mzt_cv[10],
        reject_direction = :less,
    ), " (MZₜ; ", n_reject_5, "/4 statistics reject at 5%)")
    _multi_test_footer(io, concl)
end

function Base.show(io::IO, r::JohansenResult)
    n = length(r.trace_stats)
    _multi_test_spec_table(io, "Johansen Cointegration Test",
        "No cointegration (rank ≤ r)",
        "Cointegration (rank > r)",
        Pair{String,Any}[
            "Deterministic terms" => _johansen_det_name(r.deterministic),
            "VAR lags (levels)" => r.lags,
            "VECM diff lags" => r.lags - 1,
            "Observations" => r.nobs,
            "Number of variables" => n,
        ])

    for (title, hdr, stats, pvals, cvs) in (
        ("Trace Test", "H₀: rank ≤ r", r.trace_stats, r.trace_pvalues, r.critical_values_trace),
        ("Maximum Eigenvalue Test", "H₀: rank = r", r.max_eigen_stats, r.max_eigen_pvalues, r.critical_values_max),
    )
        tbl = Matrix{Any}(undef, n, 7)
        for i in 1:n
            rank = i - 1
            stat = stats[i]
            cv10, cv5, cv1 = cvs[i, 1], cvs[i, 2], cvs[i, 3]
            stars, dec = _cv_decision(stat, cv1, cv5, cv10; reject_direction=:greater)
            tbl[i, 1] = rank
            tbl[i, 2] = _stat_with_stars(stat, stars)
            tbl[i, 3] = _fmt(cv1; digits=4)
            tbl[i, 4] = _fmt(cv5; digits=4)
            tbl[i, 5] = _fmt(cv10; digits=4)
            tbl[i, 6] = _format_pvalue(pvals[i])
            tbl[i, 7] = dec
        end
        _pretty_table(io, tbl;
            title = title,
            column_labels = [hdr, "Statistic", "1% CV", "5% CV", "10% CV", "P-value", "Decision"],
            alignment = [:r, :r, :r, :r, :r, :r, :l],
        )
    end

    eig_data = Matrix{Any}(undef, 1, n)
    for i in 1:n
        eig_data[1, i] = _fmt(r.eigenvalues[i]; digits=4)
    end
    _pretty_table(io, eig_data;
        title = "Eigenvalues",
        column_labels = ["λ$i" for i in 1:n],
        alignment = :r,
        row_labels = [""],
    )

    conclusion = if r.rank == 0
        string(_graded_test_conclusion(
            statistic = r.trace_stats[1],
            cv_1 = r.critical_values_trace[1, 3],
            cv_5 = r.critical_values_trace[1, 2],
            cv_10 = r.critical_values_trace[1, 1],
            reject_direction = :greater,
        ), " (rank = 0; no cointegrating relationships)")
    elseif r.rank == n
        string(_graded_test_conclusion(
            statistic = r.trace_stats[n],
            cv_1 = r.critical_values_trace[n, 3],
            cv_5 = r.critical_values_trace[n, 2],
            cv_10 = r.critical_values_trace[n, 1],
            reject_direction = :greater,
        ), " — all variables stationary (full rank = ", n, ")")
    else
        string(_graded_test_conclusion(
            statistic = r.trace_stats[r.rank],
            cv_1 = r.critical_values_trace[r.rank, 3],
            cv_5 = r.critical_values_trace[r.rank, 2],
            cv_10 = r.critical_values_trace[r.rank, 1],
            reject_direction = :greater,
        ), " (H₀: rank ≤ ", r.rank - 1, ") — estimated cointegration rank = ", r.rank)
    end
    _multi_test_footer(io, conclusion)
end

function Base.show(io::IO, r::VARStationarityResult)
    n_eigs = length(r.eigenvalues)
    n_show = min(n_eigs, 10)
    moduli = abs.(r.eigenvalues)
    sorted_idx = sortperm(moduli, rev=true)
    nrows = n_eigs > 10 ? n_show + 1 : n_show
    eig_data = Matrix{Any}(undef, nrows, 3)
    for i in 1:n_show
        idx = sorted_idx[i]
        λ = r.eigenvalues[idx]
        mod = moduli[idx]
        eig_data[i, 1] = i
        if imag(λ) ≈ 0
            eig_data[i, 2] = _fmt(real(λ); digits=4)
        else
            sign_str = imag(λ) >= 0 ? "+" : "-"
            eig_data[i, 2] = string(_fmt(real(λ); digits=4), sign_str, _fmt(abs(imag(λ)); digits=4), "i")
        end
        eig_data[i, 3] = _fmt(mod; digits=4)
    end
    if n_eigs > 10
        eig_data[nrows, 1] = "..."
        eig_data[nrows, 2] = string("(", n_eigs - 10, " more)")
        eig_data[nrows, 3] = ""
    end
    _pretty_table(io, eig_data;
        title = "VAR Model Stationarity Test — Companion Matrix Eigenvalues",
        column_labels = ["Index", "Eigenvalue", "Modulus"],
        alignment = [:r, :r, :r],
    )
    result_str = r.is_stationary ?
        "VAR is STATIONARY (all eigenvalue moduli < 1)" :
        "VAR is NON-STATIONARY (maximum eigenvalue modulus ≥ 1)"
    summary_data = Any[
        "Maximum modulus" _fmt(r.max_modulus; digits=6);
        "Number of eigenvalues" n_eigs;
        "Stationary" _yesno(r.is_stationary);
        "Result" result_str
    ]
    _pretty_table(io, summary_data;
        title = "Summary",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::FourierADFResult)
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    f_pval_str, f_stars = _cv_bounded_display(r.f_statistic, r.f_pvalue, r.f_critical_values;
                                              reject_direction=:greater)
    concl = _graded_test_conclusion(
        statistic = r.statistic,
        cv_1 = r.critical_values[1],
        cv_5 = r.critical_values[5],
        cv_10 = r.critical_values[10],
        reject_direction = :less,
    )
    _hypothesis_test_table(io, "Fourier ADF Unit Root Test (Enders & Lee 2012)";
        h0 = "Series has a unit root",
        h1 = "Series is stationary (with smooth breaks)",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Fourier frequency (k)" => r.frequency,
            "Lag length" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "ADF statistic (τ)",
        dist_label = "Enders & Lee (2012)",
        pvalue = pval_str,
        stars = stars,
        extra_rows = Pair{String,Any}[
            "F-statistic (Fourier terms)" => _stat_with_stars(r.f_statistic, f_stars),
            "F P-value" => f_pval_str,
        ],
        conclusion = concl,
        reject_direction = :less,
        note = nothing,
    )
    _two_row_cv_table(io, r.critical_values, r.f_critical_values, ["ADF τ", "F-test"])
end

function Base.show(io::IO, r::FourierKPSSResult)
    stationarity_type = r.regression == :constant ? "level" : "trend"
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:greater)
    f_pval_str, f_stars = _cv_bounded_display(r.f_statistic, r.f_pvalue, r.f_critical_values;
                                              reject_direction=:greater)
    concl = _graded_test_conclusion(
        statistic = r.statistic,
        cv_1 = r.critical_values[1],
        cv_5 = r.critical_values[5],
        cv_10 = r.critical_values[10],
        reject_direction = :greater,
    )
    _hypothesis_test_table(io, "Fourier KPSS Stationarity Test (Becker, Enders & Lee 2006)";
        h0 = string("Series is ", stationarity_type, " stationary (with smooth breaks)"),
        h1 = "Series has a unit root",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Fourier frequency (k)" => r.frequency,
            "Bandwidth (Bartlett)" => r.bandwidth,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "KPSS statistic",
        dist_label = "Becker, Enders & Lee (2006)",
        pvalue = pval_str,
        stars = stars,
        extra_rows = Pair{String,Any}[
            "F-statistic (Fourier terms)" => _stat_with_stars(r.f_statistic, f_stars),
            "F P-value" => f_pval_str,
        ],
        conclusion = concl,
        reject_direction = :greater,
        note = nothing,
    )
    _two_row_cv_table(io, r.critical_values, r.f_critical_values, ["KPSS", "F-test"])
end

function Base.show(io::IO, r::DFGLSResult)
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    pt_pval_str, pt_stars = _cv_bounded_display(r.pt_statistic, r.pt_pvalue, r.pt_critical_values;
                                                reject_direction=:less)
    concl = _graded_test_conclusion(
        statistic = r.statistic,
        cv_1 = r.critical_values[1],
        cv_5 = r.critical_values[5],
        cv_10 = r.critical_values[10],
        reject_direction = :less,
    )
    _hypothesis_test_table(io, "DF-GLS Unit Root Test (Elliott, Rothenberg & Stock 1996)";
        h0 = "Series has a unit root",
        h1 = "Series is stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Lag length" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "DF-GLS τ statistic",
        dist_label = "Elliott-Rothenberg-Stock (1996)",
        pvalue = pval_str,
        stars = stars,
        extra_rows = Pair{String,Any}[
            "ERS Pt statistic" => _stat_with_stars(r.pt_statistic, pt_stars),
            "Pt P-value" => pt_pval_str,
            "MZα" => _fmt(r.MZa),
            "MZt" => _fmt(r.MZt),
            "MSB" => _fmt(r.MSB),
            "MPT" => _fmt(r.MPT),
        ],
        conclusion = concl,
        reject_direction = :less,
        note = nothing,
    )
    _two_row_cv_table(io, r.critical_values, r.pt_critical_values, ["DF-GLS τ", "ERS Pt"])
end

function Base.show(io::IO, r::LMUnitRootResult)
    break_desc = r.breaks == 0 ? "None" : string(r.breaks)
    reg_desc = r.regression == :level ? "Level shift" : "Level + trend shift"
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    spec_rows = Pair{String,Any}[
        "Structural breaks" => break_desc,
        "Break type" => reg_desc,
        "Lag length" => r.lags,
        "Observations" => r.nobs,
    ]
    for i in 1:r.breaks
        push!(spec_rows, "Break $i" => string(_fmt_break_obs(r.dates, r.break_dates[i]),
                                              " (", _fmt_pct(r.break_fractions[i]; digits=1), ")"))
    end
    _hypothesis_test_table(io, "LM Unit Root Test (Lee & Strazicich)";
        h0 = "Series has a unit root (breaks under H₀)",
        h1 = "Series is stationary",
        spec_rows = spec_rows,
        statistic = r.statistic,
        stat_label = "LM statistic (τ)",
        dist_label = "Lee & Strazicich",
        pvalue = pval_str,
        stars = stars,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::ADF2BreakResult)
    model_desc = r.model == :level ? "level shifts" : "level + trend shifts"
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    _hypothesis_test_table(io, "Two-Break ADF Unit Root Test (Narayan & Popp 2010)";
        h0 = "Series has a unit root with two breaks",
        h1 = string("Series is stationary with two breaks (", model_desc, ")"),
        spec_rows = Pair{String,Any}[
            "Model" => (r.model == :level ? "A (level shifts)" : "C (level + trend shifts)"),
            "Lag length" => r.lags,
            "Observations" => r.nobs,
            "Break 1" => string(_fmt_break_obs(r.dates, r.break1), " (", _fmt_pct(r.break1_fraction; digits=1), ")"),
            "Break 2" => string(_fmt_break_obs(r.dates, r.break2), " (", _fmt_pct(r.break2_fraction; digits=1), ")"),
        ],
        statistic = r.statistic,
        stat_label = "Minimum t-statistic",
        dist_label = "Narayan & Popp (2010)",
        pvalue = pval_str,
        stars = stars,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::GregoryHansenResult)
    model_desc = if r.model === :const || r.model === :C
        "C (level shift)"
    elseif r.model === :const_trend || r.model === :CT
        "C/T (level + trend shift)"
    elseif r.model === :regime_shift || r.model === :CS
        "C/S (regime shift)"
    elseif r.model === :regime_trend || r.model === :CST
        "C/S/T (regime shift with trend)"
    else
        string(r.model)
    end
    _multi_test_spec_table(io, "Gregory-Hansen Cointegration Test with Structural Break",
        "No cointegration",
        "Cointegration with a structural break",
        Pair{String,Any}[
            "Model" => model_desc,
            "Regressors (m)" => r.n_regressors,
            "Observations" => r.nobs,
        ])

    adf_pval, adf_stars = _cv_bounded_display(r.adf_statistic, r.adf_pvalue, r.adf_critical_values; reject_direction=:less)
    zt_pval, zt_stars = _cv_bounded_display(r.zt_statistic, r.zt_pvalue, r.adf_critical_values; reject_direction=:less)
    za_pval, za_stars = _cv_bounded_display(r.za_statistic, r.za_pvalue, r.za_critical_values; reject_direction=:less)
    _gh_brk(b::Int) = (r.dates !== nothing && 1 <= b <= length(r.dates)) ?
                      string(r.dates[b], " (obs ", b, ")") : b
    stats_data = Any[
        "ADF*" _stat_with_stars(r.adf_statistic, adf_stars) _gh_brk(r.adf_break) adf_pval;
        "Zt*"  _stat_with_stars(r.zt_statistic, zt_stars)   _gh_brk(r.zt_break)  zt_pval;
        "Za*"  _stat_with_stars(r.za_statistic, za_stars)   _gh_brk(r.za_break)  za_pval
    ]
    _pretty_table(io, stats_data;
        title = "Test Statistics",
        column_labels = ["Statistic", "Value", "Break", "P-value"],
        alignment = [:l, :r, :r, :r],
    )
    _two_row_cv_table(io, r.adf_critical_values, r.za_critical_values, ["ADF*/Zt*", "Za*"])
    n_reject_5 = count((
        r.adf_statistic < r.adf_critical_values[5],
        r.zt_statistic < r.adf_critical_values[5],
        r.za_statistic < r.za_critical_values[5],
    ))
    base_concl = _graded_test_conclusion(
        statistic = r.adf_statistic,
        cv_1 = r.adf_critical_values[1],
        cv_5 = r.adf_critical_values[5],
        cv_10 = r.adf_critical_values[10],
        reject_direction = :less,
    )
    _pretty_table(io, Any["Conclusion" string(base_concl, " (ADF*; ", n_reject_5, "/3 statistics reject at 5%)")];
                  column_labels=["", ""], alignment=[:l, :l])
end

# =============================================================================
# First-Generation Panel Unit Root Tests (EV-20, #428)
# =============================================================================

const _NORMAL_LEFT_CV = Dict(1 => -2.326, 5 => -1.645, 10 => -1.282)
const _NORMAL_RIGHT_CV = Dict(1 => 2.326, 5 => 1.645, 10 => 1.282)

function Base.show(io::IO, r::LLCResult{T}) where {T}
    _hypothesis_test_table(io, "Levin-Lin-Chu (2002) Panel Unit Root Test";
        h0 = "All panels have a unit root (non-stationary)",
        h1 = "All panels are stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic" => _regression_name(r.deterministic),
            "Avg. lags (p̄)" => _fmt(mean(r.lags); digits=2),
            "Adj. sample (T̃)" => _fmt(r.T_tilde; digits=2),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Adjusted t*",
        dist_label = "N(0,1)",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Unadjusted t" => _fmt(r.t_unadjusted),
        ],
        critical_values = _cv_pairs(_NORMAL_LEFT_CV),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::IPSResult{T}) where {T}
    _hypothesis_test_table(io, "Im-Pesaran-Shin (2003) Panel Unit Root Test";
        h0 = "All panels have a unit root (non-stationary)",
        h1 = "Some panels are stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic" => _regression_name(r.deterministic),
            "Avg. lags (p̄)" => _fmt(mean(r.lags); digits=2),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "W_t-bar",
        dist_label = "N(0,1)",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "t-bar" => _fmt(r.tbar),
        ],
        critical_values = _cv_pairs(_NORMAL_LEFT_CV),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::BreitungPanelResult{T}) where {T}
    _hypothesis_test_table(io, "Breitung (2000) Panel Unit Root Test";
        h0 = "All panels have a unit root (non-stationary)",
        h1 = "All panels are stationary",
        spec_rows = Pair{String,Any}[
            "Deterministic" => _regression_name(r.deterministic),
            "Prewhitening lags" => r.lags,
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "λ statistic",
        dist_label = "N(0,1)",
        pvalue = r.pvalue,
        critical_values = _cv_pairs(_NORMAL_LEFT_CV),
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::FisherPanelResult{T}) where {T}
    base_name = r.base == :adf ? "ADF (Dickey-Fuller)" : "Phillips-Perron"
    _multi_test_spec_table(io, "Fisher-type (Maddala-Wu / Choi) Panel Unit Root Test",
        "All panels have a unit root (non-stationary)",
        "Some panels are stationary",
        Pair{String,Any}[
            "Per-unit test" => base_name,
            "Primary combination" => string(":", r.combine),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ])
    results_data = Any[
        "P (Maddala-Wu, χ²(2N))"  _stat_with_stars(r.P, _significance_stars(r.P_pvalue))          _format_pvalue(r.P_pvalue);
        "Z (Choi inv-normal)"     _stat_with_stars(r.Z, _significance_stars(r.Z_pvalue))          _format_pvalue(r.Z_pvalue);
        "L* (Choi logit, t)"      _stat_with_stars(r.Lstar, _significance_stars(r.Lstar_pvalue))  _format_pvalue(r.Lstar_pvalue);
        "Pm (Choi modified)"      _stat_with_stars(r.Pm, _significance_stars(r.Pm_pvalue))        _format_pvalue(r.Pm_pvalue)
    ]
    _pretty_table(io, results_data;
        title = "Combination Statistics (primary: :$(r.combine))",
        column_labels = ["Statistic", "Value", "P-value"],
        alignment = [:l, :r, :r],
    )
    concl = string(_graded_test_conclusion(pvalue=r.pvalue), " (:", r.combine, ")")
    _multi_test_footer(io, concl)
end

function Base.show(io::IO, r::HadriResult{T}) where {T}
    _hypothesis_test_table(io, "Hadri (2000) LM Panel Stationarity Test";
        h0 = "All panels are stationary",
        h1 = "Some panels have a unit root (non-stationary)",
        spec_rows = Pair{String,Any}[
            "Deterministic" => _regression_name(r.deterministic),
            "Variance" => (r.hetero ? "Heteroskedastic (per-unit σ̂²)" : "Homoskedastic (pooled σ̂²)"),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Z statistic",
        dist_label = "N(0,1) (right-tailed)",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "LM-bar" => _fmt(r.LM),
        ],
        critical_values = _cv_pairs(_NORMAL_RIGHT_CV),
        reject_direction = :greater,
    )
end

# =============================================================================
# Panel Cointegration Tests (EV-21, #429)
# =============================================================================

function Base.show(io::IO, r::PedroniResult{T}) where {T}
    _multi_test_spec_table(io, "Pedroni (1999, 2004) Residual-Based Panel Cointegration Test",
        "No cointegration in any panel",
        "Cointegration (homogeneous / heterogeneous)",
        Pair{String,Any}[
            "Deterministic" => _regression_name(r.trend),
            "Regressors (k)" => r.n_regressors,
            "NW bandwidth" => r.bandwidth,
            "ADF lags" => r.adf_lags,
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ])
    nstat = length(r.names)
    results_data = Matrix{Any}(undef, nstat, 4)
    for s in 1:nstat
        tail = s == 1 ? "right" : "left"
        results_data[s, 1] = r.names[s]
        results_data[s, 2] = _fmt(r.raw[s])
        results_data[s, 3] = _stat_with_stars(r.statistics[s], _significance_stars(r.pvalues[s]))
        results_data[s, 4] = string(_format_pvalue(r.pvalues[s]), " (", tail, ")")
    end
    _pretty_table(io, results_data;
        title = "Statistics (standardized N(0,1); panel-v right-tailed)",
        column_labels = ["Statistic", "Raw", "Std (z)", "P-value"],
        alignment = [:l, :r, :r, :r],
    )
    concl = string(_graded_test_conclusion(pvalue=r.pvalues[4]), " (panel-ADF)")
    _multi_test_footer(io, concl)
end

function Base.show(io::IO, r::KaoResult{T}) where {T}
    _multi_test_spec_table(io, "Kao (1999) Residual-Based Panel Cointegration Test",
        "No cointegration (unit root in pooled residual)",
        "Cointegration (homogeneous vector)",
        Pair{String,Any}[
            "Regressors (k)" => r.n_regressors,
            "ADF lags (p)" => r.lags,
            "Kernel lags" => r.kernel_lags,
            "ρ̂ (pooled)" => _fmt(r.rho),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ])
    nstat = length(r.names)
    results_data = Matrix{Any}(undef, nstat, 3)
    for s in 1:nstat
        results_data[s, 1] = r.names[s]
        results_data[s, 2] = _stat_with_stars(r.statistics[s], _significance_stars(r.pvalues[s]))
        results_data[s, 3] = _format_pvalue(r.pvalues[s])
    end
    _pretty_table(io, results_data;
        title = "Statistics (all N(0,1), left-tailed)",
        column_labels = ["Statistic", "Value", "P-value"],
        alignment = [:l, :r, :r],
    )
    concl = string(_graded_test_conclusion(pvalue=r.pvalues[end]), " (ADF)")
    _multi_test_footer(io, concl)
end

function Base.show(io::IO, r::WesterlundResult{T}) where {T}
    has_boot = r.bootstrap > 0
    _multi_test_spec_table(io, "Westerlund (2007) ECM Panel Cointegration Test",
        "No error correction (no cointegration)",
        "Error correction (cointegration)",
        Pair{String,Any}[
            "Deterministic" => _regression_name(r.trend),
            "Regressors (k)" => r.n_regressors,
            "Lags / Leads" => string(r.lags, " / ", r.leads),
            "LR window" => r.lrwindow,
            "Bootstrap" => (has_boot ? "$(r.bootstrap) reps (seed $(r.seed))" : "none"),
            "Units (N)" => r.n_units,
            "Time (T)" => r.nobs,
        ])
    nstat = length(r.names)
    ncol = has_boot ? 4 : 3
    results_data = Matrix{Any}(undef, nstat, ncol)
    for s in 1:nstat
        results_data[s, 1] = r.names[s]
        results_data[s, 2] = _stat_with_stars(r.statistics[s], _significance_stars(r.pvalues[s]))
        results_data[s, 3] = _format_pvalue(r.pvalues[s])
        if has_boot
            results_data[s, 4] = _format_pvalue(r.bootstrap_pvalues[s])
        end
    end
    labels = has_boot ? ["Statistic", "Z", "P-value", "Boot P"] :
                        ["Statistic", "Z", "P-value"]
    align = has_boot ? [:l, :r, :r, :r] : [:l, :r, :r]
    _pretty_table(io, results_data;
        title = "Statistics (Gt/Ga group-mean, Pt/Pa pooled; left-tailed)",
        column_labels = labels,
        alignment = align,
    )
    concl = string(_graded_test_conclusion(pvalue=r.pvalues[1]), " (Gt)")
    _multi_test_footer(io, concl)
end

function Base.show(io::IO, r::FisherJohansenResult{T}) where {T}
    combine_name = r.combine == :mw ? "Maddala-Wu (χ²(2N))" : "Choi (inv-normal Z)"
    _multi_test_spec_table(io, "Fisher-Type (Maddala-Wu / Choi) Panel Johansen Cointegration Test",
        "rank ≤ r",
        "rank > r",
        Pair{String,Any}[
            "Combination" => combine_name,
            "Deterministic" => _johansen_det_name(r.deterministic),
            "VAR lags (p)" => r.lags,
            "Series (n)" => r.n_series,
            "Units (N)" => r.n_units,
            "Est. rank" => r.rank,
        ])
    nr = length(r.ranks)
    results_data = Matrix{Any}(undef, nr, 5)
    for j in 1:nr
        results_data[j, 1] = "r ≤ $(r.ranks[j])"
        results_data[j, 2] = _fmt(r.trace_statistics[j])
        results_data[j, 3] = string(_format_pvalue(r.trace_pvalues[j]), " ",
                                    _significance_stars(r.trace_pvalues[j]))
        results_data[j, 4] = _fmt(r.max_statistics[j])
        results_data[j, 5] = string(_format_pvalue(r.max_pvalues[j]), " ",
                                    _significance_stars(r.max_pvalues[j]))
    end
    _pretty_table(io, results_data;
        title = "Combined Statistics per Rank Hypothesis (primary: :$(r.combine))",
        column_labels = ["H₀", "Trace stat", "Trace p", "Max stat", "Max p"],
        alignment = [:l, :r, :r, :r, :r],
    )
    concl = if r.rank == 0
        string(_graded_test_conclusion(pvalue=r.trace_pvalues[1]), " (rank = 0)")
    else
        string(_graded_test_conclusion(pvalue=r.trace_pvalues[min(r.rank, nr)]),
               " — estimated cointegration rank = $(r.rank) (first non-rejected trace test at 5%)")
    end
    _multi_test_footer(io, concl)
end

# =============================================================================
# Residual-based / parameter-stability cointegration tests (EV-11)
# =============================================================================

function Base.show(io::IO, r::EngleGrangerResult)
    _hypothesis_test_table(io, "Engle-Granger Two-Step Cointegration Test";
        h0 = "No cointegration (unit root in residuals)",
        h1 = "Cointegration",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "I(1) series (N=k+1)" => r.N,
            "Augmenting lags" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "ADF statistic (τ)",
        dist_label = "MacKinnon cointegration",
        pvalue = r.pvalue,
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::PhillipsOuliarisResult)
    _hypothesis_test_table(io, "Phillips-Ouliaris Cointegration Test";
        h0 = "No cointegration",
        h1 = "Cointegration",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "I(1) series (N=k+1)" => r.N,
            "Kernel / bandwidth" => string(r.kernel, " / ", _fmt(r.bandwidth; digits=2)),
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Ẑ_t statistic",
        dist_label = "MacKinnon cointegration",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Ẑ_α statistic" => _stat_with_stars(r.z_alpha, _significance_stars(r.z_alpha_pvalue)),
            "Ẑ_α P-value (MC table)" => _format_pvalue(r.z_alpha_pvalue),
        ],
        reject_direction = :less,
    )
end

function Base.show(io::IO, r::HansenInstabilityResult)
    kc = clamp(r.k, 1, 5)
    cv_tup = HANSEN_LC_CV[r.regression][kc]   # (cv10, cv5, cv1)
    cv_dict = Dict{Int,Float64}(1 => cv_tup[3], 5 => cv_tup[2], 10 => cv_tup[1])
    pval_str, stars = _cv_bounded_display(r.statistic, r.pvalue, cv_dict;
                                          reject_direction=:greater)
    concl = _graded_test_conclusion(
        statistic = r.statistic,
        cv_1 = cv_dict[1], cv_5 = cv_dict[5], cv_10 = cv_dict[10],
        reject_direction = :greater,
    )
    _hypothesis_test_table(io, "Hansen (1992) Lc Parameter-Instability Test";
        h0 = "Cointegration with stable coefficients",
        h1 = "Parameter instability / no cointegration",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Parameters (p=d+k)" => r.nparam,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Lc statistic",
        dist_label = "Hansen (1992) MC table",
        pvalue = pval_str,
        stars = stars,
        conclusion = concl,
        reject_direction = :greater,
    )
end

function Base.show(io::IO, r::ParkAddedResult)
    _hypothesis_test_table(io, "Park (1990) Added-Variables H(p,q) Test";
        h0 = "Genuine cointegration (I(0) errors)",
        h1 = "Spurious regression (I(1) errors)",
        spec_rows = Pair{String,Any}[
            "Deterministic terms" => _regression_name(r.regression),
            "Superfluous trends (q_add)" => r.q_add,
            "Base trend order (p)" => r.base_order,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "H(p,q) statistic",
        dist_label = "χ²($(r.q_add))",
        pvalue = r.pvalue,
        reject_direction = :greater,
    )
end

# =============================================================================
# Dumitrescu-Hurlin panel Granger non-causality test (EV-24, #432)
# =============================================================================

function Base.show(io::IO, r::DumitrescuHurlinResult{T}) where {T}
    has_boot = r.bootstrap > 0 && isfinite(r.bootstrap_pvalue)
    _multi_test_spec_table(io, "Dumitrescu-Hurlin (2012) Panel Granger Non-Causality Test",
        "$(r.cause) does not Granger-cause $(r.effect) for any unit",
        "$(r.cause) Granger-causes $(r.effect) for some units",
        Pair{String,Any}[
            "Lag order (p)" => r.p,
            "Units used (N)" => r.N,
            "Eff. sample (T̄)" => r.nobs,
            "Units skipped" => r.n_skipped,
            "Bootstrap" => (has_boot ? "$(r.bootstrap) reps (seed $(r.seed))" : "none"),
        ])

    results_data = Any[
        "W̄ (avg Wald, χ²(p))"  _fmt(r.Wbar);
        "Z̄ (asymptotic)"       _stat_with_stars(r.Zbar, _significance_stars(r.Zbar_pvalue));
        "  P-value (Z̄)"        _format_pvalue(r.Zbar_pvalue);
        "Z̃ (small-T)"          _stat_with_stars(r.Ztilde, _significance_stars(r.Ztilde_pvalue));
        "  P-value (Z̃)"        _format_pvalue(r.Ztilde_pvalue)
    ]
    if has_boot
        results_data = vcat(results_data,
            Any["Bootstrap P (Z̄)"  _format_pvalue(r.bootstrap_pvalue)])
    end
    _pretty_table(io, results_data;
        title = "Results (right-tailed)",
        column_labels = ["Statistic", "Value"],
        alignment = [:l, :r],
    )

    concl = string(_graded_test_conclusion(pvalue=r.Ztilde_pvalue), " (on Z̃)")
    _multi_test_footer(io, concl; note="*** p<0.01, ** p<0.05, * p<0.10 (on Z̃)")
end

# =============================================================================
# EDF goodness-of-fit battery (EV-26, #434)
# =============================================================================

function Base.show(io::IO, r::EDFTestResult{T}) where {T}
    param_mode = r.params == :estimate ? "estimated (ML)" : "specified"
    theta_str = isempty(r.theta) ? "—" :
        join([_fmt(t; digits=4) for t in r.theta], ", ")
    has_p = isfinite(r.pvalue)
    has_cv = !isempty(r.critical_values)
    is_bounded_interp = has_p && has_cv && (
        (r.params === :specified && r.test in (:cvm, :watson)) ||
        (r.params === :estimate && r.dist === :normal && r.test === :watson)
    )
    pval_arg, stars_arg, concl_arg = if !has_p
        ("n/a (no null table)", "", "Inconclusive — no published null table for this estimated family")
    elseif is_bounded_interp
        pstr, st = _cv_bounded_display(r.statistic, r.pvalue, r.critical_values; reject_direction=:greater)
        cc = _graded_test_conclusion(
            statistic = r.statistic,
            cv_1 = r.critical_values[1],
            cv_5 = r.critical_values[5],
            cv_10 = r.critical_values[10],
            reject_direction = :greater,
        )
        (pstr, st, cc)
    else
        (r.pvalue, _significance_stars(r.pvalue), _graded_test_conclusion(pvalue=r.pvalue))
    end

    _hypothesis_test_table(io, "EDF Goodness-of-Fit Test";
        h0 = "Data follow the $(_EDF_DIST_LABEL[r.dist]) distribution",
        h1 = "Data do not follow the $(_EDF_DIST_LABEL[r.dist]) distribution",
        spec_rows = Pair{String,Any}[
            "Statistic" => _EDF_TEST_LABEL[r.test],
            "Distribution" => _EDF_DIST_LABEL[r.dist],
            "Parameters" => "$param_mode: $theta_str",
            "Null case" => r.case,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = (r.statistic == r.raw_statistic ? "Statistic" : "Modified statistic"),
        dist_label = "EDF (right-tailed)",
        pvalue = pval_arg,
        stars = stars_arg,
        extra_rows = Pair{String,Any}[
            "Raw EDF statistic" => _fmt(r.raw_statistic),
        ],
        critical_values = (has_cv ? _cv_pairs(r.critical_values) : nothing),
        conclusion = concl_arg,
        reject_direction = :greater,
    )
end

# =============================================================================
# Equality-of-distribution + rank-correlation "Basic statistics" battery (EV-34, #442)
# =============================================================================

const _EQ_TEST_LABELS = Dict{Symbol,String}(
    :one_sample_t         => "One-Sample t-Test",
    :two_sample_t         => "Two-Sample t-Test (pooled)",
    :welch_t              => "Welch Two-Sample t-Test",
    :paired_t             => "Paired t-Test",
    :anova                => "One-Way ANOVA (F)",
    :welch_anova          => "Welch ANOVA (F)",
    :mann_whitney         => "Mann-Whitney U Test",
    :wilcoxon_signed_rank => "Wilcoxon Signed-Rank Test",
    :kruskal_wallis       => "Kruskal-Wallis H Test",
    :van_der_waerden      => "van der Waerden Normal-Scores Test",
    :median_chisq         => "Mood Median (χ²) Test",
    :variance_f           => "Two-Group Variance F-Test",
    :bartlett             => "Bartlett's Test",
    :levene               => "Levene's Test (center = mean)",
    :brown_forsythe       => "Brown-Forsythe Test (center = median)",
    :siegel_tukey         => "Siegel-Tukey Test",
)

const _EQ_STAT_LABELS = Dict{Symbol,String}(
    :one_sample_t         => "t statistic",
    :two_sample_t         => "t statistic",
    :welch_t              => "t statistic",
    :paired_t             => "t statistic",
    :anova                => "F statistic",
    :welch_anova          => "F statistic",
    :mann_whitney         => "U statistic",
    :wilcoxon_signed_rank => "V statistic",
    :kruskal_wallis       => "H statistic",
    :van_der_waerden      => "T statistic (χ²)",
    :median_chisq         => "χ² statistic",
    :variance_f           => "F statistic",
    :bartlett             => "χ² statistic",
    :levene               => "F statistic",
    :brown_forsythe       => "F statistic",
    :siegel_tukey         => "Rank-sum (group 1)",
)

_eq_is_ftest(name::Symbol) = name in (:anova, :welch_anova, :variance_f, :levene, :brown_forsythe)

function Base.show(io::IO, ::MIME"text/plain", r::EqualityTestResult{T}) where {T}
    isf = _eq_is_ftest(r.test_name)
    df_str = isf ? string("(", _fmt(r.df1), ", ", _fmt(r.df2), ")") : _fmt(r.df1)
    _hypothesis_test_table(io, "Equality Test: $(get(_EQ_TEST_LABELS, r.test_name, string(r.test_name)))";
        h0 = "Groups share a common distribution / parameter",
        h1 = "Groups differ",
        spec_rows = Pair{String,Any}[
            "Method" => r.detail,
            "Groups" => r.n_groups,
            "Group sizes" => string(r.group_sizes),
            "Null" => (r.exact ? "exact" : "asymptotic approximation"),
        ],
        statistic = r.statistic,
        stat_label = get(_EQ_STAT_LABELS, r.test_name, "Statistic"),
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => df_str,
        ],
        reject_direction = :greater,
    )
end

# =============================================================================
# Variance-ratio / random-walk tests (EV-27, #435)
# =============================================================================

function Base.show(io::IO, r::VarianceRatioResult{T}) where {T}
    has_boot = r.bootstrap > 0 && isfinite(r.cd_boot_pvalue)
    _multi_test_spec_table(io, "Variance-Ratio (Random-Walk) Test",
        "Series is a random walk (VR(q)=1 ∀ q)",
        "Increments serially dependent (VR(q)≠1)",
        Pair{String,Any}[
            "Method" => (r.method === :wright ? "Lo-MacKinlay + Wright ranks/signs" : "Lo-MacKinlay"),
            "Aggregations (q)" => string(r.q),
            "Observations" => r.nobs,
            "Bootstrap" => (has_boot ? "$(r.bootstrap) reps, $(r.boot_weights) (seed $(r.seed))" : "none"),
        ])

    nq = length(r.q)
    ncol = has_boot ? 6 : 5
    vr_data = Matrix{Any}(undef, nq, ncol)
    for i in 1:nq
        vr_data[i, 1] = r.q[i]
        vr_data[i, 2] = _fmt(r.vr[i])
        vr_data[i, 3] = _stat_with_stars(r.z[i], _significance_stars(r.z_pvalue[i]))
        vr_data[i, 4] = _stat_with_stars(r.z_star[i], _significance_stars(r.z_star_pvalue[i]))
        vr_data[i, 5] = _format_pvalue(r.z_star_pvalue[i])
        has_boot && (vr_data[i, 6] = _format_pvalue(r.z_star_boot_pvalue[i]))
    end
    vr_labels = has_boot ?
        ["q", "VR(q)", "Z(q)", "Z*(q)", "P(Z*)", "P(boot)"] :
        ["q", "VR(q)", "Z(q)", "Z*(q)", "P(Z*)"]
    _pretty_table(io, vr_data;
        title = "Lo-MacKinlay Variance Ratios",
        column_labels = vr_labels,
        alignment = fill(:r, ncol),
    )

    if r.wright
        w_data = Matrix{Any}(undef, nq, 7)
        for i in 1:nq
            w_data[i, 1] = r.q[i]
            w_data[i, 2] = _stat_with_stars(r.R1[i], _significance_stars(r.R1_pvalue[i]))
            w_data[i, 3] = _format_pvalue(r.R1_pvalue[i])
            w_data[i, 4] = _stat_with_stars(r.R2[i], _significance_stars(r.R2_pvalue[i]))
            w_data[i, 5] = _format_pvalue(r.R2_pvalue[i])
            w_data[i, 6] = _stat_with_stars(r.S1[i], _significance_stars(r.S1_pvalue[i]))
            w_data[i, 7] = _format_pvalue(r.S1_pvalue[i])
        end
        _pretty_table(io, w_data;
            title = "Wright (2000) Rank / Sign Statistics (simulated null)",
            column_labels = ["q", "R1", "P(R1)", "R2", "P(R2)", "S1", "P(S1)"],
            alignment = fill(:r, 7),
        )
    end

    primary_asy = r.robust ? r.cd_star_pvalue : r.cd_pvalue
    joint_data = Any[
        "CD (homoskedastic)"  _stat_with_stars(r.cd_stat, _significance_stars(r.cd_pvalue));
        "  P-value (SMM)"     _format_pvalue(r.cd_pvalue);
        "CD* (robust)"        _stat_with_stars(r.cd_star_stat, _significance_stars(r.cd_star_pvalue));
        "  P-value (SMM)"     _format_pvalue(r.cd_star_pvalue)
    ]
    if has_boot
        joint_data = vcat(joint_data,
            Any["  P-value (wild boot)"  _format_pvalue(r.cd_boot_pvalue)])
    end
    _pretty_table(io, joint_data;
        title = "Chow-Denning Joint Test (max|Z|)",
        column_labels = ["Statistic", "Value"],
        alignment = [:l, :r],
    )

    pv = has_boot ? r.cd_boot_pvalue : primary_asy
    branch = r.robust ? "robust" : "homoskedastic"
    concl = string(_graded_test_conclusion(pvalue=pv), " ($branch Chow-Denning)")
    _multi_test_footer(io, concl; note="*** p<0.01, ** p<0.05, * p<0.10 (two-sided)")
end

# =============================================================================
# BDS independence test (Brock-Dechert-Scheinkman-LeBaron 1996) — EV-28 (#436)
# =============================================================================

function Base.show(io::IO, r::BDSResult{T}) where {T}
    has_boot = r.bootstrap > 0
    _multi_test_spec_table(io, "BDS Independence Test (Brock-Dechert-Scheinkman-LeBaron 1996)",
        "Observations are iid (independent)",
        "Observations are not iid (nonlinear dependence / chaos)",
        Pair{String,Any}[
            "Embedding dims (m)" => string(collect(r.m)),
            "ε multipliers" => string("[", join(_fmt.(r.eps_frac), ", "), "] × sd"),
            "Sample sd" => _fmt(r.sd),
            "Observations (T)" => r.nobs,
            "Bootstrap" => (has_boot ? "$(r.bootstrap) reps (seed $(r.seed))" : "none"),
        ])

    ncol = has_boot ? 6 : 5
    rows = length(r.m) * length(r.eps)
    data = Matrix{Any}(undef, rows, ncol)
    ri = 0
    for (im, m) in enumerate(r.m)
        for (je, eps) in enumerate(r.eps)
            ri += 1
            w = r.statistic[im, je]
            p = r.pvalue[im, je]
            data[ri, 1] = m
            data[ri, 2] = _fmt(eps)
            data[ri, 3] = _fmt(r.C[im, je])
            data[ri, 4] = isfinite(w) ? _stat_with_stars(w, _significance_stars(p)) : "NaN"
            data[ri, 5] = isfinite(p) ? _format_pvalue(p) : "NaN"
            if has_boot
                pb = r.boot_pvalue[im, je]
                data[ri, 6] = isfinite(pb) ? _format_pvalue(pb) : "NaN"
            end
        end
    end
    labels = has_boot ? ["m", "ε", "C_m", "w (z)", "P-value", "Boot P"] :
                        ["m", "ε", "C_m", "w (z)", "P-value"]
    _pretty_table(io, data;
        title = "Results (two-sided N(0,1); one row per (m, ε))",
        column_labels = labels,
        alignment = fill(:r, ncol),
    )

    pmin = minimum(r.pvalue)
    concl = string(_graded_test_conclusion(pvalue=pmin), " (min P-value across (m, ε))")
    note = r.small_sample ? "T<200: asymptotic p-values unreliable — prefer bootstrap; *** p<0.01, ** p<0.05, * p<0.10" :
                            "*** p<0.01, ** p<0.05, * p<0.10"
    _multi_test_footer(io, concl; note=note)
end

# =============================================================================
# Rank/association correlation tests (EV-34, #442)
# =============================================================================

function Base.show(io::IO, ::MIME"text/plain", r::CorTestResult{T}) where {T}
    method_name = r.method === :pearson ? "Pearson product-moment" :
                  r.method === :spearman ? "Spearman rank" : "Kendall rank"
    coef_label = r.method === :pearson ? "Correlation r" :
                 r.method === :spearman ? "Correlation ρ" :
                 (r.exact ? "τ_a" : "τ_b")
    stat_label = r.method === :pearson ? "t statistic" :
                 r.method === :spearman ? "S statistic" :
                 (r.exact ? "T (concordant)" : "z statistic")
    extra_rows = Pair{String,Any}[
        coef_label => _fmt(r.estimate),
    ]
    if r.method === :pearson && isfinite(r.ci_lower)
        push!(extra_rows, "$(_ci_pct(r.conf_level))% CI" =>
            string("[", _fmt(r.ci_lower), ", ", _fmt(r.ci_upper), "]"))
    end
    _hypothesis_test_table(io, "Correlation Test: $(method_name)";
        h0 = "No association (coefficient = 0)",
        h1 = "Nonzero association",
        spec_rows = Pair{String,Any}[
            "Method" => r.detail,
            "Observations" => r.n,
            "Null" => (r.exact ? "exact" : "asymptotic approximation"),
        ],
        statistic = r.statistic,
        stat_label = stat_label,
        pvalue = r.pvalue,
        extra_rows = extra_rows,
        reject_direction = :abs,
    )
end

Base.show(io::IO, r::EqualityTestResult) = show(io, MIME"text/plain"(), r)
Base.show(io::IO, r::CorTestResult) = show(io, MIME"text/plain"(), r)

# =============================================================================
# Explosive / rational-bubble detection (EV-30, #438)
# =============================================================================

function Base.show(io::IO, r::BubbleResult)
    kind_name = r.kind == :sadf ? "Supremum ADF (SADF)" : "Generalized Supremum ADF (GSADF)"
    provenance = r.kind == :sadf ? "Phillips-Wu-Yu (2011)" : "Phillips-Shi-Yu (2015)"
    cv_label = r.cv_method == :wildboot ? "wild bootstrap (Phillips-Shi 2020)" : "asymptotic MC"
    _hypothesis_test_table(io, string(kind_name, " Bubble Test — ", provenance);
        h0 = "Unit root (no explosive behaviour)",
        h1 = "Mildly explosive root (bubble) — right-tailed",
        spec_rows = Pair{String,Any}[
            "Statistic" => kind_name,
            "Min. window r₀" => _fmt(r.r0),
            "Augmenting lags" => r.adflag,
            "Critical values" => string(cv_label, ", ", r.mc_reps, " reps"),
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Sup statistic",
        dist_label = string("Right-tailed (", cv_label, ")"),
        pvalue = r.pvalue,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :greater,
        note = "Reject when statistic > CV (right-tailed); *** p<0.01, ** p<0.05, * p<0.10",
    )

    if isempty(r.episodes)
        ep_data = Any["No bubble episodes stamped" string("(min duration ", max(1, ceil(Int, log(r.nobs))), " obs)")]
        _pretty_table(io, ep_data; title="Date-Stamped Bubble Episodes",
            column_labels=["", ""], alignment=[:l, :r])
    else
        has_ep_dates = r.dates !== nothing && !isempty(r.dates)
        ep_rows = Matrix{Any}(undef, length(r.episodes), 3)
        for (i, (s, e)) in enumerate(r.episodes)
            ep_rows[i, 1] = i
            if has_ep_dates && 1 <= s <= length(r.dates) && 1 <= e <= length(r.dates)
                ep_rows[i, 2] = string(r.dates[s], " (obs ", s, ") – ", r.dates[e], " (obs ", e, ")")
            else
                ep_rows[i, 2] = string(s, " – ", e)
            end
            ep_rows[i, 3] = e - s + 1
        end
        _pretty_table(io, ep_rows;
            title = string("Date-Stamped Bubble Episodes (", length(r.episodes), ")"),
            column_labels = ["#", has_ep_dates ? "Episode range" : "Index range", "Duration"],
            alignment = [:r, :c, :r],
        )
    end
    return nothing
end

# =============================================================================
# Seasonal unit roots (HEGY) + ERS point-optimal test — EV-29 (#437)
# =============================================================================

function _hegy_deterministic_name(d::Symbol)
    d == :none ? "None" :
    d == :const ? "Constant" :
    d == :const_seas ? "Constant + Seasonal dummies" :
    d == :const_trend ? "Constant + Trend" :
    d == :const_trend_seas ? "Constant + Trend + Seasonal dummies" : string(d)
end

function Base.show(io::IO, r::HEGYResult)
    label = r.frequency == 4 ? "Quarterly (HEGY 1990)" : "Monthly (Beaulieu-Miron 1993)"
    _multi_test_spec_table(io, "HEGY Seasonal Unit Root Test",
        "Unit root present at each frequency",
        "Stationary at each frequency",
        Pair{String,Any}[
            "Periodicity" => label,
            "Deterministic terms" => _hegy_deterministic_name(r.deterministic),
            "Augmenting lags" => r.lags,
            "Observations" => r.nobs,
        ])

    nrows = 2 + length(r.pair_F) + 2
    tbl = Matrix{Any}(undef, nrows, 7)

    function fill_cv_row!(row_idx::Int, freq_lbl::String, stat_lbl::String,
                          val::Real, cv::Dict{Int,<:Real}, dir::Symbol)
        stars, dec = _cv_decision(val, cv[1], cv[5], cv[10]; reject_direction=dir)
        tbl[row_idx, 1] = freq_lbl
        tbl[row_idx, 2] = stat_lbl
        tbl[row_idx, 3] = _stat_with_stars(val, stars)
        tbl[row_idx, 4] = _fmt(cv[1]; digits=4)
        tbl[row_idx, 5] = _fmt(cv[5]; digits=4)
        tbl[row_idx, 6] = _fmt(cv[10]; digits=4)
        tbl[row_idx, 7] = dec
    end

    fill_cv_row!(1, "ω = 0 (zero)", "t(π₁)", r.t_zero, r.t_zero_cv, :less)
    fill_cv_row!(2, "ω = π (Nyquist)", "t(π₂)", r.t_nyquist, r.t_nyquist_cv, :less)
    n_seas_rej = Int(r.t_nyquist < r.t_nyquist_cv[5])
    for (i, F) in enumerate(r.pair_F)
        fill_cv_row!(2 + i, string("ω = ", _fmt(r.pair_freqs[i]; digits=3)),
                     "F(pair)", F, r.pair_F_cv, :greater)
        F > r.pair_F_cv[5] && (n_seas_rej += 1)
    end
    tbl[end-1, :] = ["all seasonal", "F₍seas₎", _fmt(r.F_seasonal), "—", "—", "—", "—"]
    tbl[end, :]   = ["all frequencies", "F₍all₎", _fmt(r.F_all), "—", "—", "—", "—"]

    _pretty_table(io, tbl;
        title = "Frequency-by-frequency statistics",
        column_labels = ["Frequency", "Stat", "Value", "1% CV", "5% CV", "10% CV", "Decision"],
        alignment = [:l, :l, :r, :r, :r, :r, :l],
    )

    zero_concl = _graded_test_conclusion(
        statistic = r.t_zero,
        cv_1 = r.t_zero_cv[1], cv_5 = r.t_zero_cv[5], cv_10 = r.t_zero_cv[10],
        reject_direction = :less,
    )
    n_seas_total = 1 + length(r.pair_F)
    concl = string("Zero freq.: ", zero_concl, "; seasonal: ", n_seas_rej, "/", n_seas_total, " reject at 5%")
    _multi_test_footer(io, concl;
        note = "t < CV (left tail) for ω = 0, π; F > CV (right tail) for pairs; *** p<0.01, ** p<0.05, * p<0.10. Seasonal Δ_$(r.frequency) over-differences if all nulls reject.")
end

function Base.show(io::IO, r::ERSResult)
    pval_str, stars = _cv_bounded_display(r.P_T, r.pvalue, r.critical_values;
                                          reject_direction=:less)
    _hypothesis_test_table(io, "ERS Point-Optimal Unit Root Test (Elliott-Rothenberg-Stock 1996)";
        h0 = "Series has a unit root",
        h1 = "Series is stationary",
        spec_rows = Pair{String,Any}[
            "Detrending" => _regression_name(r.regression),
            "Observations" => r.nobs,
        ],
        statistic = r.P_T,
        stat_label = "Point-optimal Pₜ",
        dist_label = "Elliott-Rothenberg-Stock (1996)",
        pvalue = pval_str,
        stars = stars,
        critical_values = _cv_pairs(r.critical_values),
        reject_direction = :less,
        note = "Small Pₜ rejects H₀ (left-tailed); *** p<0.01, ** p<0.05, * p<0.10",
    )
end
