# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Shared PrettyTables formatting utilities for publication-quality display.

Provides a unified borderless table format, backend switching (text/LaTeX/HTML),
and common formatting helpers used across all show methods in the package.
"""


# =============================================================================
# Display Backend Configuration
# =============================================================================

# Display backend (:text, :latex, :html). Hybrid design (#249, finding G-08):
#   _DISPLAY_BACKEND_DEFAULT — process-wide default, set by `set_display_backend`
#                              (mutating; preserves the historical top-level API).
#   _DISPLAY_BACKEND         — per-task scoped override set by `with_display_backend`;
#                              `nothing` ⇒ fall back to the process default.
# `get_display_backend` reads the scoped value FIRST, so two concurrent tasks each
# under their own `with_display_backend` scope never collide (a `ScopedValue` is
# task-inherited; the old single `Ref` was shared and order-dependent).
const _DISPLAY_BACKEND_DEFAULT = Ref{Symbol}(:text)
const _DISPLAY_BACKEND = ScopedValue{Union{Nothing,Symbol}}(nothing)

"""
    set_display_backend(backend::Symbol)

Set the process-wide default PrettyTables output backend. Options: `:text` (default),
`:latex`, `:html`. For a task-local, concurrency-safe override use
[`with_display_backend`](@ref) instead.

# Examples
```julia
set_display_backend(:latex)   # all show() methods now emit LaTeX
set_display_backend(:html)    # switch to HTML tables
set_display_backend(:text)    # back to terminal-friendly text
```
"""
function set_display_backend(backend::Symbol)
    backend ∈ (:text, :latex, :html) ||
        throw(ArgumentError("backend must be :text, :latex, or :html, got :$backend"))
    return _DISPLAY_BACKEND_DEFAULT[] = backend
end

"""
    get_display_backend() -> Symbol

Return the PrettyTables display backend in effect (`:text`, `:latex`, or `:html`):
the task-scoped override from an enclosing [`with_display_backend`](@ref) if one is
active, otherwise the process default set by [`set_display_backend`](@ref).
"""
get_display_backend() = something(_DISPLAY_BACKEND[], _DISPLAY_BACKEND_DEFAULT[])

"""
    with_display_backend(f, backend::Symbol)

Run `f()` with the PrettyTables display backend set to `backend` for the current task
(and any tasks it spawns) only, restoring the previous setting on exit. Unlike
[`set_display_backend`](@ref), this is concurrency-safe: two tasks may render under
different backends simultaneously without interfering with one another.

# Examples
```julia
latex_str = with_display_backend(:latex) do
    sprint(show, model)   # emits LaTeX regardless of the process default
end
```
"""
function with_display_backend(f, backend::Symbol)
    backend ∈ (:text, :latex, :html) ||
        throw(ArgumentError("backend must be :text, :latex, or :html, got :$backend"))
    return with(f, _DISPLAY_BACKEND => backend)
end

# Shared borderless text table format
const _TEXT_TABLE_FORMAT = TextTableFormat(
    borders=text_table_borders__borderless,
    horizontal_line_after_column_labels=true,
)

"""
    _pretty_table(io::IO, data; kwargs...)

Central PrettyTables wrapper that respects the global display backend.

For `:text` backend, applies `_TEXT_TABLE_FORMAT` automatically.
For `:latex` and `:html` backends, omits text-only formatting options.
"""
function _pretty_table(io::IO, data; kwargs...)
    kw = Dict{Symbol,Any}(kwargs)
    # Suppress the column-label row entirely when every label is empty (spec/stationarity/
    # note blocks pass column_labels=["",""]); otherwise PrettyTables prints a stray empty
    # header row plus its separator rule → multi-blank-line bands after every title. Only
    # fully-empty label vectors are suppressed — _coef_table (["","Coef.",…]) and
    # _matrix_table (vcat([""],labels)) keep their real headers. (S7/T162)
    if !haskey(kw, :show_column_labels) && haskey(kw, :column_labels)
        cl = kw[:column_labels]
        if !isempty(cl) && all(isequal(""), cl)
            kw[:show_column_labels] = false
        end
    end
    # Publication tables never show PrettyTables' eltype subheader row. In
    # PrettyTables v3 there is no `show_subheader` switch: Tables.jl/dict inputs
    # without explicit `column_labels` get a second header row of type names via
    # `_guess_column_labels` — so pin single-row name labels here. Matrices are
    # unaffected (they never get a type row). (#852)
    if !haskey(kw, :column_labels) && !(data isa AbstractVecOrMat)
        if data isa AbstractDict
            kw[:column_labels] = ["Keys", "Values"]
        elseif Tables.istable(data)
            cnames = try
                Tables.columnnames(data)
            catch
                nothing
            end
            cnames !== nothing && (kw[:column_labels] = string.(collect(cnames)))
        end
    end
    be = get_display_backend()
    # Latex/HTML backends reject text-only kwargs (`display_size` from PanelReg
    # show, fit-to-display flags). A leaked `set_display_backend(:latex)` from
    # a sibling threaded group would otherwise MethodError.
    if be != :text
        delete!(kw, :display_size)
        delete!(kw, :fit_table_in_display_horizontally)
        delete!(kw, :fit_table_in_display_vertically)
    end
    if be == :text
        # Disable PrettyTables v3 fit-to-display cropping so significance/CI columns and
        # note rows are never silently dropped in non-TTY output (files, pipes, Documenter,
        # CI logs). A publication table must never truncate its own stars column. (S1/T161)
        pretty_table(
            io, data;
            backend=:text,
            table_format=_TEXT_TABLE_FORMAT,
            fit_table_in_display_horizontally=false,
            fit_table_in_display_vertically=false,
            kw...,
        )
    elseif be == :latex
        # Booktabs rules (no vertical bars, matching the borderless text aesthetic),
        # math-mode any OT1-unsafe header, and math-mode p-value cells. (S10/T175)
        if haskey(kw, :column_labels)
            kw[:column_labels] = map(_latex_header, kw[:column_labels])
        end
        _f = get(kw, :formatters, nothing)
        kw[:formatters] = if _f === nothing
            Any[_latex_mathify_cell]
        else
            vcat(_f, _latex_mathify_cell)
        end
        pretty_table(
            io, data;
            backend=:latex,
            table_format=PrettyTables.latex_table_format__booktabs,
            kw...,
        )
    else
        pretty_table(io, data; backend=:html, kw...)
    end
    return nothing
end

# =============================================================================
# Formatting Helpers — Two-Tier Publication Formatting Rule (#1124)
# =============================================================================
#
# All `Base.show` and `report()` methods across MacroEconometricModels.jl MUST
# follow a strict two-tier number formatting rule across `:text`, `:latex`, and
# `:html` backends:
#
#   Tier 1 — Fixed-Decimal Publication Formatter (`_fmt(x; digits=4)` -> `"0.0000"`):
#     Used for ALL economic quantities: model parameters & coefficients, standard
#     errors, t/z/F/χ²/LM statistics & critical values, confidence/credible bounds,
#     DSGE/HA/CT/OLG steady-state levels & ratios, IRFs, LPs, historical
#     decompositions, forecasts, summary moments, counterfactual paths/losses, and
#     IO flows/multipliers (including 1e6–1e8 macro/IO aggregates). Sub-threshold
#     magnitudes `|x| < 0.5 * 10^(-digits)` render as unsigned `"0.0000"` (never
#     `2.3e-07` or `"-0.0000"`), and only astronomical magnitudes `|x| >= 1e9`
#     fall back to `"%.2e"` overflow notation. P-values use `_format_pvalue`
#     (`<0.0001` / `>0.9999` / `%.4f`) and percentages/shares use `_fmt_pct`.
#
#   Tier 2 — Solver & Conditioning Diagnostic Formatter (`_fmt_diag(x; digits=2)` -> `"1.23e-10"`):
#     Reserved STRICTLY AND EXCLUSIVELY for numerical convergence & conditioning
#     diagnostics where order-of-magnitude precision below 1e-4 is the object of
#     interest: equation/Bellman/HJB/KFE/Euler/FOC/market-clearing residual norms,
#     optimizer tolerances & relative log-likelihood step sizes, and smallest
#     Jacobian/information singular values. Never use `round(x; sigdigits=...)`
#     or raw `round(x; digits=...)` floats in table cells.

"""
    _fmt(x::Real; digits::Int=4) -> String

Tier-1 fixed-decimal publication string formatter for table cells and economic
quantities (S2/T163, #1124). Always returns a `String` with `digits` decimals so
column decimal points align, renders sub-threshold magnitudes
`|x| < 0.5 * 10.0^(-digits)` as unsigned `"0.0000"` (`"0." * "0"^digits`, or `"0"`
when `digits == 0`), strips any residual leading minus on `"-0.0000"`, and guards
terminal layout against exploded fits `|x| >= 1e9` via `"%.2e"`. `NaN`/`Inf`
render as `"NaN"`/`"Inf"`/`"-Inf"`.
"""
function _fmt(x::Real; digits::Int=4)
    digits >= 0 || throw(ArgumentError("digits must be >= 0, got $digits"))
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    xf = float(x)
    ax = abs(xf)
    if ax < 0.5 * 10.0^(-digits)
        return digits == 0 ? "0" : ("0." * ("0"^digits))
    end
    if ax >= 1e9
        return Printf.@sprintf("%.2e", xf)
    end
    s = Printf.format(Printf.Format("%.$(digits)f"), xf)
    # Strip residual leading minus when a boundary tie rounds to "-0" / "-0.0000".
    if startswith(s, "-") && all(c -> c == '0' || c == '.', @view s[nextind(s, 1):end])
        s = s[nextind(s, 1):end]
    end
    return s
end

"""
    _fmt_diag(x::Real; digits::Int=2) -> String

Tier-2 scientific diagnostic formatter (`"1.23e-10"`) reserved exclusively for
numerical solver/optimizer convergence residuals, tolerances, and matrix
conditioning diagnostics (#1124). Normalizes exact/signed zero to `"0.00e+00"`
and non-finite values to `"NaN"` / `"Inf"` / `"-Inf"`.
"""
function _fmt_diag(x::Real; digits::Int=2)
    digits >= 0 || throw(ArgumentError("digits must be >= 0, got $digits"))
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    fmt = Printf.Format("%.$(digits)e")
    x == 0 && return Printf.format(fmt, 0.0)
    return Printf.format(fmt, float(x))
end
function _fmt_pct(x::Real; digits::Int=1)
    isnan(x) && return "NaN%"
    isinf(x) && return x > 0 ? "Inf%" : "-Inf%"
    xf = float(x) * 100.0
    xf == 0 && (xf = 0.0)
    s = Printf.format(Printf.Format("%.$(digits)f"), xf)
    if startswith(s, "-") && all(c -> c == '0' || c == '.', @view s[nextind(s, 1):end])
        s = s[nextind(s, 1):end]
    end
    return s * "%"
end

function _format_pvalue(pval::Real)
    isnan(pval) && return "NaN"
    isinf(pval) && return pval > 0 ? "Inf" : "-Inf"
    p = float(pval)
    p < 1e-4 && return "<0.0001"
    p > 0.9999 && return ">0.9999"
    return Printf.@sprintf("%.4f", p)
end

function _significance_stars(pvalue::Real)
    pvalue < 0.01 && return "***"
    pvalue < 0.05 && return "**"
    pvalue < 0.10 && return "*"
    return ""
end

# =============================================================================
# Shared display conventions (S8/T166)
# =============================================================================

const _LABELS = Dict{Symbol,String}(
    :hc0 => "HC0 (robust)", :hc1 => "HC1 (robust)",
    :hc2 => "HC2 (robust)", :hc3 => "HC3 (robust)",
    :ols => "OLS", :cluster => "Cluster-robust",
    :newey_west => "Newey–West (HAC)", :robust => "Robust (QMLE)",
    # Panel-only covariance types (#407). ":twoway" is two-way *clustering*, which the bare
    # "Two-way" would confuse with the two-way fixed effects already shown on the Method
    # row.
    :twoway => "Two-way cluster-robust", :driscoll_kraay => "Driscoll–Kraay (HAC)",
    :pcse => "Panel-corrected (Beck–Katz)",
    :css => "CSS", :mle => "MLE", :css_mle => "CSS-MLE",
    :normal => "Normal", :direct => "Direct (NIW)",
    :gibbs => "Gibbs", :minnesota => "Minnesota",
    :ar1 => "AR(1)", :iid => "i.i.d.", :none => "None",
    :jarque_bera => "Jarque–Bera", :doornik_hansen => "Doornik–Hansen",
    :mardia_skewness => "Mardia skewness", :mardia_kurtosis => "Mardia kurtosis",
    :henze_zirkler => "Henze–Zirkler",
)

"""
    _label(s) -> String

Map a publication Symbol/String to a human-readable display name (S8/T166). Unknown
symbols are prettified (title-case, underscores→spaces) rather than dumped raw.
"""
_label(s::Symbol) = get(_LABELS, s) do
    join(uppercasefirst.(split(String(s), '_')), " ")
end
_label(s::AbstractString) = _label(Symbol(s))

"""Render a Bool as Yes/No for publication tables (S8/T166)."""
_yesno(b::Bool) = b ? "Yes" : "No"

# Single canonical p-value formatter name (S8/T166); _format_pvalue is the implementation.
const _fmt_pvalue = _format_pvalue

# Intercept display convention (S8/T166): show "(Intercept)" everywhere. Internal tokens
# ("const"/"_cons") stay intact for margins/detection logic — map only at render time.
const _INTERCEPT_LABEL = "(Intercept)"
function _display_intercept(name::AbstractString)
    return name in ("const", "_cons", "Intercept (c)", "(Intercept)") ?
        _INTERCEPT_LABEL : name
end

# ---- LaTeX-safe rendering (S10/T175) ----
# `<`, `>`, `|` misrender under OT1 (as ¡ ¿ —); wrap any header/cell containing them in
# math mode so the :latex backend compiles. LatexCell is a raw passthrough that bypasses
# PrettyTables' own escaping (which correctly handles % & _ #).
_needs_math(s::AbstractString) = occursin('<', s) || occursin('>', s) || occursin('|', s)
function _latex_header(s::AbstractString)
    return _needs_math(s) ? PrettyTables.LatexCell("\$" * s * "\$") : s
end
_latex_header(s) = s
# PrettyTables cell formatter (v, i, j): math-mode p-value cells like "<0.001"/">0.999".
function _latex_mathify_cell(v, _i, _j)
    return (v isa AbstractString && _needs_math(v)) ?
        PrettyTables.LatexCell("\$" * v * "\$") : v
end

"""Select representative horizons for display.

Anchors are filtered to `<= H` before `H` is appended, so the result never exceeds `H`:
callers index an `H`-sized dimension with these values, and the unfiltered `8` anchor made
every IRF/FEVD/LP `show` throw `BoundsError` at `H ∈ 6:7` (#601). `unique` then drops the
duplicated endpoint when `H` coincides with an anchor (e.g. `H=8` gave `[1,4,8,8]` → a
doubled row in forecast/IRF tables); it preserves first-occurrence order and never
reorders. (B2/T165)"""
function _select_horizons(H::Int)
    H <= 5 && return collect(1:H)
    anchors = if H <= 12
        [1, 4, 8]
    elseif H <= 24
        [1, 4, 8, 12]
    else
        [1, 4, 8, 12, 24]
    end
    return unique(vcat(filter(<=(H), anchors), H))
end

"""
    _coef_table(io, title, names, coefs, se; dist=:z, dof_r=0, level=DEFAULT_CI_MICRO,
                ref_rows=nothing, omitted_rows=nothing, coef_label="Coef.",
                ci_lower=nothing, ci_upper=nothing)

Publication-quality 7-column coefficient table.

Columns: Name | Coef. | Std.Err. | z/t | P>|z/t| | <pct>% CI Low | <pct>% CI High | stars

When `ci_lower` and `ci_upper` are provided (e.g. Callaway–Sant'Anna simultaneous
uniform confidence bands), those stored bounds are printed verbatim in place of
pointwise `est ± z·se`.
"""
function _coef_table(io::IO, title::String, names::Vector{String},
                     coefs::Vector{T}, se::Vector{T};
                     dist::Symbol=:z, dof_r::Int=0, level::Real=DEFAULT_CI_MICRO,
                     ref_rows::Union{Nothing,AbstractVector{Int}}=nothing,
                     omitted_rows::Union{Nothing,AbstractVector{Int}}=nothing,
                     coef_label::String="Coef.",
                     ci_lower::Union{Nothing,AbstractVector}=nothing,
                     ci_upper::Union{Nothing,AbstractVector}=nothing) where {T}
    lv = _validate_conf_level(level)
    n = length(names)
    alpha = 1 - lv
    z_crit = dist == :z ? T(quantile(Normal(), 1 - alpha / 2)) :
                          T(quantile(TDist(dof_r), 1 - alpha / 2))
    stat_label = dist == :z ? "z" : "t"
    tol = sqrt(eps(T))
    has_custom_ci = ci_lower !== nothing && ci_upper !== nothing &&
                    length(ci_lower) == n && length(ci_upper) == n

    data = Matrix{Any}(undef, n, 8)
    for i in 1:n
        est = coefs[i]
        se_i = se[i]
        is_ref = ref_rows !== nothing && i in ref_rows
        is_omit = omitted_rows !== nothing && i in omitted_rows
        # Guard against "significant zero" rows (S6/T164): a row is degenerate when it is a
        # reference period or omitted collinear regressor, when its z-ratio would be
        # astronomically large (se is dust relative to |est|), when both est and se are ~0,
        # or when either is non-finite. Degenerate rows must never print a computed stat/p/stars.
        degen = is_ref || is_omit ||
                se_i <= tol * max(abs(est), one(T)) ||
                (abs(est) <= tol && se_i <= tol) ||
                !isfinite(est) || !isfinite(se_i)
        if degen
            data[i, 1] = is_ref ? names[i] * " (ref)" :
                         is_omit ? names[i] * " (omitted)" : names[i]
            # ref/omitted rows carry no estimate; keep raw dust otherwise
            data[i, 2] = (is_ref || is_omit) ? "—" : _fmt(est)
            data[i, 3] = (is_ref || is_omit || !isfinite(se_i)) ? "—" : _fmt(se_i)
            data[i, 4] = "—"        # stat
            data[i, 5] = "—"        # p-value
            data[i, 6] = "—"        # CI lower (meaningless here)
            data[i, 7] = "—"        # CI upper
            data[i, 8] = ""         # no stars
        else
            stat = est / se_i
            pval = dist == :z ? T(2) * (one(T) - cdf(Normal(), abs(stat))) :
                                T(2) * (one(T) - cdf(TDist(dof_r), abs(stat)))
            lo_val = has_custom_ci ? T(ci_lower[i]) : (est - z_crit * se_i)
            hi_val = has_custom_ci ? T(ci_upper[i]) : (est + z_crit * se_i)
            data[i, 1] = names[i]
            data[i, 2] = _fmt(est)
            data[i, 3] = _fmt(se_i)
            data[i, 4] = string(_fmt(stat))
            data[i, 5] = _format_pvalue(pval)
            data[i, 6] = isfinite(lo_val) ? _fmt(lo_val) : "—"
            data[i, 7] = isfinite(hi_val) ? _fmt(hi_val) : "—"
            data[i, 8] = _significance_stars(pval)
        end
    end

    pct = _ci_pct(lv)
    col_labels = [
        "", coef_label, "Std.Err.", stat_label,
        "P>|$stat_label|", "$(pct)% CI Low", "$(pct)% CI High", "",
    ]
    _pretty_table(
        io, data;
        title=title,
        column_labels=col_labels,
        alignment=[:l, :r, :r, :r, :r, :r, :r, :l],
    )
    return nothing
end

_esc_html_display(s::AbstractString) = replace(String(s),
    "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;", "'" => "&#39;")

"""
    _show_note(io::IO, text::AbstractString)

Render a table footer note or warning banner in a backend-aware manner: plain text on
`:text`, `% ...` LaTeX comments on `:latex`, and `<p class="table-note">...</p>` on
`:html` (RPT-01 / #971).
"""
function _show_note(io::IO, text::AbstractString)
    be = get_display_backend()
    if be === :latex
        for ln in split(String(text), '\n')
            println(io, "% ", ln)
        end
    elseif be === :html
        println(io, "<p class=\"table-note\">", _esc_html_display(text), "</p>")
    else
        println(io, text)
    end
    return nothing
end

"""Print the significance legend in a backend-safe single line."""
function _sig_legend(io::IO)
    _show_note(io, "Significance: *** p<0.01, ** p<0.05, * p<0.10")
    return nothing
end

"""Emit a one-line degenerate-fit warning when any coefficient is non-finite or exploded
(`|coef| > 1e10`) — a symptom of perfect separation or severe collinearity."""
function _degenerate_fit_banner(io::IO, coefs::AbstractVector)
    if any(!isfinite, coefs) || any(c -> abs(c) > 1e10, coefs)
        _show_note(
            io,
            "WARNING: degenerate fit — non-finite or exploded coefficients " *
            "(possible perfect separation / collinearity); standard errors unreliable.",
        )
    end
    return nothing
end

"""
    _estimation_header(io::IO, title, left_pairs, right_pairs; banner_warning=nothing)

Render a compact two-column borderless estimation header block (`LeftKey | LeftVal |
RightKey | RightVal`) across `:text`, `:latex`, and `:html` backends, optionally
preceded by a backend-safe warning banner when `banner_warning` is set (RPT-01 / #971).
"""
function _estimation_header(io::IO, title::AbstractString,
                            left_pairs::AbstractVector{<:Pair},
                            right_pairs::AbstractVector{<:Pair};
                            banner_warning::Union{Nothing,AbstractString}=nothing)
    if banner_warning !== nothing && !isempty(strip(String(banner_warning)))
        _show_note(io, banner_warning)
    end
    nl = length(left_pairs)
    nr = length(right_pairs)
    nrows = max(nl, nr)
    nrows == 0 && return nothing
    data = Matrix{Any}(undef, nrows, 4)
    for i in 1:nrows
        if i <= nl
            data[i, 1] = string(first(left_pairs[i]))
            data[i, 2] = last(left_pairs[i])
        else
            data[i, 1] = ""
            data[i, 2] = ""
        end
        if i <= nr
            data[i, 3] = string(first(right_pairs[i]))
            data[i, 4] = last(right_pairs[i])
        else
            data[i, 3] = ""
            data[i, 4] = ""
        end
    end
    _pretty_table(
        io, data;
        title=String(title),
        column_labels=["", "", "", ""],
        alignment=[:l, :r, :l, :r],
    )
    return nothing
end

"""Compute a graded 1% / 5% / 10% hypothesis-test conclusion string."""
function _graded_test_conclusion(; pvalue::Union{Real,Nothing}=nothing,
                                 statistic::Union{Real,Nothing}=nothing,
                                 cv_1::Union{Real,Nothing}=nothing,
                                 cv_5::Union{Real,Nothing}=nothing,
                                 cv_10::Union{Real,Nothing}=nothing,
                                 reject_direction::Symbol=:greater)
    if pvalue !== nothing && isfinite(pvalue)
        p = float(pvalue)
        p < 0.01 && return "Reject H₀ at 1% significance level"
        p < 0.05 && return "Reject H₀ at 5% significance level"
        p < 0.10 && return "Reject H₀ at 10% significance level"
        return "Fail to reject H₀ at 10% significance level"
    elseif statistic !== nothing && isfinite(statistic)
        s = float(statistic)
        rej(c) = c === nothing || !isfinite(c) ? false :
                 reject_direction === :less ? (s < float(c)) :
                 reject_direction === :abs  ? (abs(s) > abs(float(c))) : (s > float(c))
        rej(cv_1) && return "Reject H₀ at 1% significance level"
        rej(cv_5) && return "Reject H₀ at 5% significance level"
        rej(cv_10) && return "Reject H₀ at 10% significance level"
        return "Fail to reject H₀ at 10% significance level"
    end
    return "Inconclusive"
end

"""
    _hypothesis_test_table(io::IO, title; h0, h1="", statistic, stat_label="Test statistic",
                           dist_label="", pvalue=nothing, stars=nothing,
                           critical_values=nothing, spec_rows=[], extra_rows=[],
                           conclusion=nothing, reject_direction=:greater,
                           note="*** p<0.01, ** p<0.05, * p<0.10")

Canonical statistical hypothesis test renderer enforcing Unicode `H₀`/`H₁`, fixed-decimal
`_fmt` statistic formatting, `_format_pvalue`, strictly ordered `1% | 5% | 10%` critical
values (when supplied), and graded `1% / 5% / 10%` conclusions (RPT-01 / #971).
"""
function _hypothesis_test_table(io::IO, title::AbstractString;
                                h0::AbstractString,
                                h1::AbstractString="",
                                statistic::Real,
                                stat_label::AbstractString="Test statistic",
                                dist_label::AbstractString="",
                                pvalue::Union{Real,AbstractString,Nothing}=nothing,
                                stars::Union{Nothing,AbstractString}=nothing,
                                critical_values::Union{Nothing,AbstractVector{<:Pair}}=nothing,
                                spec_rows::AbstractVector{<:Pair}=Pair{String,Any}[],
                                extra_rows::AbstractVector{<:Pair}=Pair{String,Any}[],
                                conclusion::Union{Nothing,AbstractString}=nothing,
                                reject_direction::Symbol=:greater,
                                note::Union{Nothing,AbstractString}="*** p<0.01, ** p<0.05, * p<0.10")
    spec = Vector{Pair{String,Any}}()
    push!(spec, "Null hypothesis (H₀)" => String(h0))
    !isempty(h1) && push!(spec, "Alternative (H₁)" => String(h1))
    for p in spec_rows
        push!(spec, string(first(p)) => last(p))
    end
    spec_mat = Matrix{Any}(undef, length(spec), 2)
    for (i, p) in enumerate(spec)
        spec_mat[i, 1] = first(p)
        spec_mat[i, 2] = last(p)
    end
    _pretty_table(io, spec_mat; title=String(title),
                  column_labels=["", ""], alignment=[:l, :r])

    stars_eff = if stars !== nothing
        String(stars)
    elseif pvalue isa Real && isfinite(pvalue)
        _significance_stars(pvalue)
    else
        ""
    end
    stat_str = _fmt(statistic; digits=4)
    stat_cell = isempty(stars_eff) ? stat_str : string(stat_str, " ", stars_eff)

    res_rows = Vector{Pair{String,Any}}()
    push!(res_rows, String(stat_label) => stat_cell)
    !isempty(dist_label) && push!(res_rows, "Distribution" => String(dist_label))
    if pvalue !== nothing
        pval_cell = pvalue isa AbstractString ? String(pvalue) : _format_pvalue(pvalue)
        push!(res_rows, "P-value" => pval_cell)
    end
    for p in extra_rows
        push!(res_rows, string(first(p)) => last(p))
    end

    # Parse 1%/5%/10% CVs in canonical order if supplied
    cv_ordered = Pair{String,Any}[]
    cv1 = nothing; cv5 = nothing; cv10 = nothing
    if critical_values !== nothing && !isempty(critical_values)
        cv_map = Dict{String,Any}()
        for p in critical_values
            k = strip(string(first(p)))
            cv_map[k] = last(p)
        end
        for k in ("1%", "5%", "10%")
            if haskey(cv_map, k)
                push!(cv_ordered, k => cv_map[k])
            end
        end
        isempty(cv_ordered) && append!(cv_ordered, [string(first(p)) => last(p) for p in critical_values])
        cv1 = get(cv_map, "1%", nothing)
        cv5 = get(cv_map, "5%", nothing)
        cv10 = get(cv_map, "10%", nothing)
    end

    concl_eff = if conclusion !== nothing
        String(conclusion)
    else
        _graded_test_conclusion(
            pvalue=(pvalue isa Real ? pvalue : nothing),
            statistic=statistic,
            cv_1=(cv1 isa Real ? cv1 : nothing),
            cv_5=(cv5 isa Real ? cv5 : nothing),
            cv_10=(cv10 isa Real ? cv10 : nothing),
            reject_direction=reject_direction,
        )
    end
    push!(res_rows, "Conclusion" => concl_eff)

    res_mat = Matrix{Any}(undef, length(res_rows), 2)
    for (i, p) in enumerate(res_rows)
        res_mat[i, 1] = first(p)
        res_mat[i, 2] = last(p)
    end
    _pretty_table(io, res_mat; title="Results",
                  column_labels=["", ""], alignment=[:l, :r])

    if !isempty(cv_ordered)
        cv_mat = Matrix{Any}(undef, 1, length(cv_ordered))
        cv_lbls = String[]
        for (j, p) in enumerate(cv_ordered)
            push!(cv_lbls, first(p))
            v = last(p)
            cv_mat[1, j] = v isa Real ? _fmt(v; digits=4) : string(v)
        end
        _pretty_table(io, cv_mat; title="Critical Values",
                      column_labels=cv_lbls, alignment=fill(:r, length(cv_ordered)))
    end

    if note !== nothing && !isempty(note)
        _show_note(io, note)
    end
    return nothing
end

"""
    _forecast_horizon_table(io::IO, title, horizons, point;
                            se=nothing, lower=nothing, upper=nothing,
                            conf_level=DEFAULT_CI_MACRO, point_label="Forecast",
                            lo_label=nothing, hi_label=nothing, digits=4)

Unified forecast horizon table renderer across `:text`, `:latex`, and `:html` backends
(RPT-01 / #971, RPT-03 / #973). Omits `"Std.Err."` when `se === nothing` and omits band
columns when `lower === nothing || upper === nothing`.
"""
function _forecast_horizon_table(io::IO, title::AbstractString,
                                 horizons::AbstractVector,
                                 point::AbstractVector;
                                 se::Union{Nothing,AbstractVector}=nothing,
                                 lower::Union{Nothing,AbstractVector}=nothing,
                                 upper::Union{Nothing,AbstractVector}=nothing,
                                 conf_level::Real=DEFAULT_CI_MACRO,
                                 point_label::AbstractString="Forecast",
                                 lo_label::Union{Nothing,AbstractString}=nothing,
                                 hi_label::Union{Nothing,AbstractString}=nothing,
                                 digits::Int=4)
    nh = length(horizons)
    has_se = se !== nothing
    has_ci = lower !== nothing && upper !== nothing
    lv = _validate_conf_level(conf_level)
    pct = _ci_pct(lv)
    lo_hdr = lo_label === nothing ? "$(pct)% Lower" : String(lo_label)
    hi_hdr = hi_label === nothing ? "$(pct)% Upper" : String(hi_label)

    col_labels = String["Horizon", String(point_label)]
    has_se && push!(col_labels, "Std.Err.")
    has_ci && (push!(col_labels, lo_hdr); push!(col_labels, hi_hdr))

    ncols = length(col_labels)
    data = Matrix{Any}(undef, nh, ncols)
    for i in 1:nh
        data[i, 1] = horizons[i]
        data[i, 2] = _fmt(point[i]; digits=digits)
        col = 2
        if has_se
            col += 1
            data[i, col] = _fmt(se[i]; digits=digits)
        end
        if has_ci
            data[i, col + 1] = _fmt(lower[i]; digits=digits)
            data[i, col + 2] = _fmt(upper[i]; digits=digits)
        end
    end
    _pretty_table(io, data; title=String(title),
                  column_labels=col_labels, alignment=fill(:r, ncols))
    return nothing
end

"""
    _bayesian_summary_table(io::IO, title, names, means, stds, q_lo_vals, q_med_vals, q_hi_vals;
                            conf_level=DEFAULT_CI_MACRO, lo_label=nothing, hi_label=nothing,
                            ess=nothing, rhat=nothing, digits=4)

Unified Bayesian posterior parameter summary table with canonical column order
`Parameter | Mean | Std.Dev. | <lo>% | 50% | <hi>%` (+ optional `ESS` / `R-hat`),
fixed-decimal `_fmt` formatting, and `DEFAULT_CI_MACRO` default (RPT-01 / #971, RPT-03 / #973).
"""
function _bayesian_summary_table(io::IO, title::AbstractString,
                                 names::AbstractVector{<:AbstractString},
                                 means::AbstractVector,
                                 stds::AbstractVector,
                                 q_lo_vals::AbstractVector,
                                 q_med_vals::AbstractVector,
                                 q_hi_vals::AbstractVector;
                                 conf_level::Real=DEFAULT_CI_MACRO,
                                 lo_label::Union{Nothing,AbstractString}=nothing,
                                 hi_label::Union{Nothing,AbstractString}=nothing,
                                 ess::Union{Nothing,AbstractVector}=nothing,
                                 rhat::Union{Nothing,AbstractVector}=nothing,
                                 digits::Int=4)
    qs = _conf_level_to_quantiles(conf_level)
    lo_hdr = lo_label === nothing ? _quantile_pct_label(qs[1]) : String(lo_label)
    hi_hdr = hi_label === nothing ? _quantile_pct_label(qs[3]) : String(hi_label)
    col_labels = String["Parameter", "Mean", "Std.Dev.", lo_hdr, "50%", hi_hdr]
    has_ess = ess !== nothing
    has_rhat = rhat !== nothing
    has_ess && push!(col_labels, "ESS")
    has_rhat && push!(col_labels, "R-hat")

    n = length(names)
    data = Matrix{Any}(undef, n, length(col_labels))
    for i in 1:n
        data[i, 1] = String(names[i])
        data[i, 2] = _fmt(means[i]; digits=digits)
        data[i, 3] = _fmt(stds[i]; digits=digits)
        data[i, 4] = _fmt(q_lo_vals[i]; digits=digits)
        data[i, 5] = _fmt(q_med_vals[i]; digits=digits)
        data[i, 6] = _fmt(q_hi_vals[i]; digits=digits)
        col = 6
        if has_ess
            col += 1
            ev = ess[i]
            data[i, col] = (ev === nothing || !isfinite(ev)) ? "—" : string(round(Int, ev))
        end
        if has_rhat
            col += 1
            rv = rhat[i]
            data[i, col] = (rv === nothing || !isfinite(rv)) ? "—" : _fmt(rv; digits=3)
        end
    end
    _pretty_table(io, data; title=String(title),
                  column_labels=col_labels,
                  alignment=vcat([:l], fill(:r, length(col_labels) - 1)))
    return nothing
end

"""Representative IRF/forecast horizons including the impact period `h=0`. (S4/T168)"""
_irf_horizons(H::Int) = unique!(sort(vcat([0], _select_horizons(H))))

"""
    _irf_horizon_table(io, values, se, row_labels, title; horizons, conf_level=DEFAULT_CI_MACRO, z=nothing)

Shared horizon-summary renderer for IRFs/forecasts with band-exclusion marks (S4/T168).
`values` and `se` are `(H+1) × n_row`, indexed from `h=0` (row `h+1`). A cell is marked
`*` when `|value| > z_eff·se`, where `z_eff = z === nothing ? _conf_z(conf_level) : Float64(z)`.
Callers append `_show_note(io, ...)`.
"""
function _irf_horizon_table(io::IO, values::AbstractMatrix, se::AbstractMatrix,
                            row_labels::Vector{String}, title::String;
                            horizons::Vector{Int}=_irf_horizons(size(values, 1) - 1),
                            conf_level::Real=DEFAULT_CI_MACRO,
                            z::Union{Nothing,Real}=nothing)
    z_eff = z === nothing ? _conf_z(conf_level) : Float64(z)
    n_row = size(values, 2)
    data = Matrix{Any}(undef, n_row, length(horizons) + 1)
    for r in 1:n_row
        data[r, 1] = row_labels[r]
        for (c, h) in enumerate(horizons)
            v = values[h + 1, r]
            s = se[h + 1, r]
            star = (isfinite(s) && s > 0 && abs(v) > z_eff * s) ? "*" : ""
            data[r, c + 1] = string(_fmt(v), star)
        end
    end
    _pretty_table(
        io, data;
        title=title,
        column_labels=vcat([""], ["h=$h" for h in horizons]),
        alignment=vcat([:l], fill(:r, length(horizons))),
    )
    return nothing
end

"""Values-only horizon-summary renderer (no SE, no significance marks) — for point IRFs
(Uhlig/Arias). `values` is `(H+1) × n_row`, indexed from `h=0`. (S4/T168)"""
function _irf_points_table(io::IO, values::AbstractMatrix,
                           row_labels::Vector{String}, title::String;
                           horizons::Vector{Int}=_irf_horizons(size(values, 1) - 1))
    n_row = size(values, 2)
    data = Matrix{Any}(undef, n_row, length(horizons) + 1)
    for r in 1:n_row
        data[r, 1] = row_labels[r]
        for (c, h) in enumerate(horizons)
            data[r, c + 1] = _fmt(values[h + 1, r])
        end
    end
    _pretty_table(
        io, data;
        title=title,
        column_labels=vcat([""], ["h=$h" for h in horizons]),
        alignment=vcat([:l], fill(:r, length(horizons))),
    )
    return nothing
end

"""Print a labeled matrix as a PrettyTables table."""
function _matrix_table(io::IO, M::AbstractMatrix, title::String;
                       row_labels=nothing, col_labels=nothing, digits::Int=4)
    n, m = size(M)
    row_labels = something(row_labels, ["[$i]" for i in 1:n])
    col_labels = something(col_labels, ["[$j]" for j in 1:m])
    data = Matrix{Any}(undef, n, m + 1)
    for i in 1:n
        data[i, 1] = row_labels[i]
        for j in 1:m
            # Share the fixed-decimal convention (S2/T163)
            data[i, j + 1] = _fmt(M[i, j]; digits=digits)
        end
    end
    _pretty_table(
        io, data;
        title=title,
        column_labels=vcat([""], col_labels),
        alignment=vcat([:l], fill(:r, m)),
    )
    return nothing
end
