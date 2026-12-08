# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Display methods for spectral analysis and diagnostic test results.
"""

# =============================================================================
# ACFResult
# =============================================================================

function Base.show(io::IO, r::ACFResult{T}) where {T}
    # Determine what we have
    has_acf = any(!iszero, r.acf)
    has_pacf = any(!iszero, r.pacf)
    has_ccf = r.ccf !== nothing
    has_q = any(!iszero, r.q_stats)

    if has_ccf
        # CCF display
        title = "Cross-Correlation Function (n=$(r.nobs))"
        n_lags = length(r.lags)
        n_show = min(n_lags, 30)
        # Show representative lags
        if n_show < n_lags
            indices = unique(vcat(1:min(5, n_lags),
                                  div(n_lags, 2)-2:div(n_lags, 2)+2,
                                  max(1, n_lags-4):n_lags))
            indices = sort(filter(i -> 1 <= i <= n_lags, indices))
        else
            indices = 1:n_lags
        end
        data = Matrix{Any}(undef, length(indices), 2)
        for (row, i) in enumerate(indices)
            data[row, 1] = r.lags[i]
            data[row, 2] = _fmt(r.ccf[i])
        end
        _pretty_table(io, data;
            title = title,
            column_labels = ["Lag", "CCF"],
            alignment = [:r, :r],
        )
        ci_lv = 1 - 2 * ccdf(Normal(), Float64(r.ci) * sqrt(Float64(r.nobs)))
        note = Any["CI ($(_ci_pct(ci_lv))%)" _fmt(r.ci)]
        _pretty_table(io, note; column_labels=["",""], alignment=[:l,:r])
        return
    end

    # ACF/PACF display (publication-style correlogram)
    if has_acf && has_pacf
        title = "Correlogram (n=$(r.nobs))"
    elseif has_acf
        title = "Autocorrelation Function (n=$(r.nobs))"
    else
        title = "Partial Autocorrelation Function (n=$(r.nobs))"
    end

    n_lags = length(r.lags)
    n_show = min(n_lags, 40)

    if has_acf && has_pacf && has_q
        data = Matrix{Any}(undef, n_show, 5)
        for i in 1:n_show
            data[i, 1] = r.lags[i]
            data[i, 2] = _fmt(r.acf[i])
            data[i, 3] = _fmt(r.pacf[i])
            data[i, 4] = _fmt(r.q_stats[i]; digits=2)
            data[i, 5] = _format_pvalue(r.q_pvalues[i])
        end
        _pretty_table(io, data;
            title = title,
            column_labels = ["Lag", "AC", "PAC", "Q-Stat", "Prob"],
            alignment = [:r, :r, :r, :r, :r],
        )
    elseif has_acf && has_q
        data = Matrix{Any}(undef, n_show, 4)
        for i in 1:n_show
            data[i, 1] = r.lags[i]
            data[i, 2] = _fmt(r.acf[i])
            data[i, 3] = _fmt(r.q_stats[i]; digits=2)
            data[i, 4] = _format_pvalue(r.q_pvalues[i])
        end
        _pretty_table(io, data;
            title = title,
            column_labels = ["Lag", "AC", "Q-Stat", "Prob"],
            alignment = [:r, :r, :r, :r],
        )
    elseif has_pacf
        data = Matrix{Any}(undef, n_show, 2)
        for i in 1:n_show
            data[i, 1] = r.lags[i]
            data[i, 2] = _fmt(r.pacf[i])
        end
        _pretty_table(io, data;
            title = title,
            column_labels = ["Lag", "PAC"],
            alignment = [:r, :r],
        )
    else
        data = Matrix{Any}(undef, n_show, 2)
        for i in 1:n_show
            data[i, 1] = r.lags[i]
            data[i, 2] = _fmt(r.acf[i])
        end
        _pretty_table(io, data;
            title = title,
            column_labels = ["Lag", "AC"],
            alignment = [:r, :r],
        )
    end

    ci_lv = 1 - 2 * ccdf(Normal(), Float64(r.ci) * sqrt(Float64(r.nobs)))
    note_data = Any["CI ($(_ci_pct(ci_lv))%)" _fmt(r.ci)]
    _pretty_table(io, note_data; column_labels=["",""], alignment=[:l,:r])
end

# =============================================================================
# SpectralDensityResult
# =============================================================================

function Base.show(io::IO, r::SpectralDensityResult{T}) where {T}
    n_freq = length(r.freq)
    # Show summary stats
    spec = Any[
        "Method"       string(r.method);
        "Observations" r.nobs;
        "Frequencies"  n_freq;
        "Bandwidth"    _fmt(r.bandwidth);
        "Peak density" _fmt(maximum(r.density));
        "Peak freq"    _fmt(r.freq[argmax(r.density)])
    ]
    _pretty_table(io, spec;
        title = "Spectral Density Estimate",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

# =============================================================================
# CrossSpectrumResult
# =============================================================================

function Base.show(io::IO, r::CrossSpectrumResult{T}) where {T}
    n_freq = length(r.freq)
    peak_coh_idx = argmax(r.coherence)
    spec = Any[
        "Observations"   r.nobs;
        "Frequencies"    n_freq;
        "Max coherence"  _fmt(r.coherence[peak_coh_idx]);
        "at frequency"   _fmt(r.freq[peak_coh_idx])
    ]
    _pretty_table(io, spec;
        title = "Cross-Spectral Analysis",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

# =============================================================================
# TransferFunctionResult
# =============================================================================

function Base.show(io::IO, r::TransferFunctionResult{T}) where {T}
    n_freq = length(r.freq)
    spec = Any[
        "Filter"         string(r.filter);
        "Frequencies"    n_freq;
        "Max gain"       _fmt(maximum(r.gain));
        "Min gain"       _fmt(minimum(r.gain))
    ]
    _pretty_table(io, spec;
        title = "Transfer Function: $(r.filter)",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

# =============================================================================
# LjungBoxResult
# =============================================================================

function Base.show(io::IO, r::LjungBoxResult{T}) where {T}
    _hypothesis_test_table(io, "Ljung-Box Q Test";
        h0 = "No serial correlation up to lag $(r.lags)",
        h1 = "Serial correlation present",
        spec_rows = Pair{String,Any}[
            "Lags" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Q-Statistic",
        dist_label = "χ²($(r.df))",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => r.df,
        ],
        reject_direction = :greater,
    )
end

# =============================================================================
# BoxPierceResult
# =============================================================================

function Base.show(io::IO, r::BoxPierceResult{T}) where {T}
    _hypothesis_test_table(io, "Box-Pierce Q₀ Test";
        h0 = "No serial correlation up to lag $(r.lags)",
        h1 = "Serial correlation present",
        spec_rows = Pair{String,Any}[
            "Lags" => r.lags,
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Q₀-Statistic",
        dist_label = "χ²($(r.df))",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => r.df,
        ],
        reject_direction = :greater,
    )
end

# =============================================================================
# DurbinWatsonResult
# =============================================================================

function Base.show(io::IO, r::DurbinWatsonResult{T}) where {T}
    interp = if r.statistic < 1.5
        "Positive autocorrelation (DW < 2)"
    elseif r.statistic > 2.5
        "Negative autocorrelation (DW > 2)"
    else
        "No strong evidence of autocorrelation (DW ≈ 2)"
    end
    _hypothesis_test_table(io, "Durbin-Watson Test";
        h0 = "No first-order autocorrelation",
        h1 = "First-order autocorrelation present",
        spec_rows = Pair{String,Any}[
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "DW Statistic",
        dist_label = "Normal approx. (E[DW] = 2)",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Interpretation" => interp,
        ],
        reject_direction = :abs,
        note = "DW ∈ [0,4]; 2 = no autocorrelation; *** p<0.01, ** p<0.05, * p<0.10",
    )
end

# =============================================================================
# FisherTestResult
# =============================================================================

function Base.show(io::IO, r::FisherTestResult{T}) where {T}
    _hypothesis_test_table(io, "Fisher's Test for Periodicity";
        h0 = "No hidden periodicity (white noise)",
        h1 = "Dominant periodic component present",
        spec_rows = Pair{String,Any}[
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "Fisher's g",
        dist_label = "Exact Fisher periodogram",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Peak frequency" => _fmt(r.peak_freq),
        ],
        reject_direction = :greater,
    )
end

# =============================================================================
# BartlettWhiteNoiseResult
# =============================================================================

function Base.show(io::IO, r::BartlettWhiteNoiseResult{T}) where {T}
    _hypothesis_test_table(io, "Bartlett's White Noise Test";
        h0 = "Series is white noise",
        h1 = "Series is not white noise",
        spec_rows = Pair{String,Any}[
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "KS Statistic",
        dist_label = "Kolmogorov–Smirnov",
        pvalue = r.pvalue,
        reject_direction = :greater,
    )
end
