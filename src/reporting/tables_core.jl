# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Tables.jl integration (T247 / #346)
# =============================================================================
# Make result objects programmatically tabular so `DataFrame(result)`, CSV export,
# and R/Python hand-off work uniformly.
#
#   1. Single-shape results implement the Tables.jl *source* interface: coefficient
#      tables for models (RegModel, Logit/Probit, Ordered/Multinomial, the
#      PanelReg family, VARModel, MarginalEffects, DIDResult, count models,
#      QuantileRegModel, RDDResult, SUR/3SLS, DiD event-study results,
#      MultinomialMarginalEffects), metric/weight tables for forecast evaluation
#      and combination, path/moment tables for policy counterfactuals, and
#      sector tables for input-output results — so `DataFrame(m)` returns the
#      same numbers `report(m)` prints.
#   2. Array-valued results (IRF, FEVD, forecasts) expose a tidy/long table via
#      `long_table(result)` — one row per cell, with explicit horizon/variable/shock
#      keys — since a single rectangular shape is ambiguous.
#   3. `write_csv(result, path)` writes any of the above to RFC-4180 CSV using
#      pure `Base` I/O (no `CSV.jl` or `DelimitedFiles` dependency).
#
# This is purely additive: `report()` output is unchanged. The Tables source
# interface is implemented; DataFrames is reached only through Tables, so no direct
# DataFrames dependency is required for `DataFrame(result)` to work.

# ─────────────────────────────────────────────────────────────────────────────
# Numeric coefficient columns (raw Float64, not the display strings of _coef_table)
# ─────────────────────────────────────────────────────────────────────────────

# Normalize an omitted-column mask to length `n`: empty legacy masks mean all active.
function _resolve_omitted_mask(om::AbstractVector{Bool}, n::Int)
    isempty(om) && return fill(false, n)
    length(om) == n || throw(ArgumentError(
        "omitted mask length ($(length(om))) must match coefficient length ($n)."))
    return Vector{Bool}(om)
end

# Build the tidy NamedTuple of coefficient columns from the same (names, coef, se)
# inputs a type's `report()` feeds `_coef_table`, computing stat/p/CI numerically.
function _coef_nt_simple(names, coefs, se, dist::Symbol, dof_r::Int;
                         level::Real=DEFAULT_CI_MICRO,
                         omitted::Union{Nothing,AbstractVector{Bool}}=nothing)
    lv = _validate_conf_level(level)
    est = Float64.(collect(coefs))
    s_raw = Float64.(collect(se))
    n = length(est)
    has_om = omitted !== nothing
    om = has_om ? _resolve_omitted_mask(omitted, n) : fill(false, n)
    # Align degeneracy semantics with `_coef_table` in display.jl (#1181):
    # omitted rows or rows with zero/non-finite SE must never emit std_error=0
    # with collapsed CIs [est, est] claiming infinite precision.
    s = Float64[(om[i] || !isfinite(s_raw[i]) || s_raw[i] <= 0.0) ? NaN : s_raw[i] for i in 1:n]
    stat = Float64[(om[i] || !isfinite(s[i]) || !isfinite(est[i])) ? NaN : est[i] / s[i] for i in 1:n]
    a = 1.0 - lv
    use_t = dist === :t && dof_r >= 1          # fall back to z when dof is degenerate
    if use_t
        zc = quantile(TDist(dof_r), 1 - a / 2)
        pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(TDist(dof_r), abs(z))) for z in stat]
    else
        zc = quantile(Normal(), 1 - a / 2)
        pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
    end
    ci_lo = Float64[(om[i] || !isfinite(s[i]) || !isfinite(est[i])) ? NaN : est[i] - zc * s[i] for i in 1:n]
    ci_hi = Float64[(om[i] || !isfinite(s[i]) || !isfinite(est[i])) ? NaN : est[i] + zc * s[i] for i in 1:n]
    nt = (
        term=string.(collect(names)),
        estimate=est,
        std_error=s,
        stat=stat,
        p_value=pval,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
    )
    return has_om ? merge(nt, (omitted=om,)) : nt
end

# Single-block StatsAPI models — reuse coef/stderror/dof_residual + varnames.
function _coef_nt(m::RegModel; level::Real=default_ci_level(m))
    b = coef(m)
    return _coef_nt_simple(m.varnames, b, stderror(m), :t, dof_residual(m);
                           level=level, omitted=_resolve_omitted_mask(m.omitted, length(b)))
end
function _coef_nt(m::PanelRegModel; level::Real=default_ci_level(m))
    b = coef(m)
    return _coef_nt_simple(m.varnames, b, stderror(m), :t, dof_residual(m);
                           level=level, omitted=_resolve_omitted_mask(m.omitted, length(b)))
end
function _coef_nt(m::PanelIVModel; level::Real=default_ci_level(m))
    return _coef_nt_simple(m.varnames, coef(m), stderror(m), :t, dof_residual(m); level=level)
end
_coef_nt(m::LogitModel; level::Real=default_ci_level(m)) =
    _coef_nt_simple(m.varnames, coef(m), stderror(m), :z, 0; level=level)
_coef_nt(m::ProbitModel; level::Real=default_ci_level(m)) =
    _coef_nt_simple(m.varnames, coef(m), stderror(m), :z, 0; level=level)
_coef_nt(m::PanelLogitModel; level::Real=default_ci_level(m)) =
    _coef_nt_simple(m.varnames, coef(m), stderror(m), :z, 0; level=level)
_coef_nt(m::PanelProbitModel; level::Real=default_ci_level(m)) =
    _coef_nt_simple(m.varnames, coef(m), stderror(m), :z, 0; level=level)

# MarginalEffects — every column is precomputed; drop the non-finite (intercept) rows
# exactly as `report()` does. Recompute bounds when a different `level` is requested.
function _coef_nt(me::MarginalEffects; level::Real=default_ci_level(me))
    lv = _validate_conf_level(level)
    keep = findall(isfinite, me.effects)
    est = Float64.(me.effects[keep])
    s_raw = Float64.(me.se[keep])
    m = length(keep)
    degen = Bool[!isfinite(s_raw[i]) || s_raw[i] <= 0.0 for i in 1:m]
    s = Float64[degen[i] ? NaN : s_raw[i] for i in 1:m]
    stat = Float64[degen[i] ? NaN : Float64(me.z_stat[keep[i]]) for i in 1:m]
    pval = Float64[degen[i] ? NaN : Float64(me.p_values[keep[i]]) for i in 1:m]
    if isapprox(lv, Float64(me.conf_level); atol=1e-12)
        lo_raw = Float64.(me.ci_lower[keep])
        hi_raw = Float64.(me.ci_upper[keep])
        lo = Float64[degen[i] ? NaN : lo_raw[i] for i in 1:m]
        hi = Float64[degen[i] ? NaN : hi_raw[i] for i in 1:m]
    else
        zc = _conf_z(lv)
        lo = Float64[degen[i] ? NaN : est[i] - zc * s[i] for i in 1:m]
        hi = Float64[degen[i] ? NaN : est[i] + zc * s[i] for i in 1:m]
    end
    return (
        term=me.varnames[keep],
        estimate=est,
        std_error=s,
        stat=stat,
        p_value=pval,
        ci_lower=lo,
        ci_upper=hi,
    )
end

# DIDResult — event-study coefficients keyed by event time; CI bounds are stored,
# and rescaled analytically (or via CS simultaneous sup-t bands) when a different
# `level` is requested. Exposes `omitted`, `band_type`, `crit_value`, `conf_level` (#1181, #1184).
function _coef_nt(r::DIDResult; level::Real=default_ci_level(r))
    lv = _validate_conf_level(level)
    est = Float64.(collect(r.att))
    n = length(est)
    om = _resolve_omitted_mask(r.omitted, n)
    s_raw = Float64.(collect(r.se))
    is_degen = Bool[om[i] || !isfinite(s_raw[i]) || s_raw[i] <= 0.0 for i in 1:n]
    s = Float64[is_degen[i] ? NaN : s_raw[i] for i in 1:n]
    stat = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : est[i] / s[i] for i in 1:n]
    pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
    same_lvl = isapprox(lv, Float64(r.conf_level); atol=1e-12)
    if same_lvl
        lo_raw = Float64.(collect(r.ci_lower))
        hi_raw = Float64.(collect(r.ci_upper))
        crit_lv = Float64(r.crit_value)
    else
        ci = StatsAPI.confint(r; level=lv)
        lo_raw = Float64.(ci[:, 1])
        hi_raw = Float64.(ci[:, 2])
        act = findfirst(i -> !is_degen[i] && isfinite(est[i]) &&
                             isfinite(lo_raw[i]) && isfinite(hi_raw[i]), 1:n)
        crit_lv = act !== nothing ? (hi_raw[act] - lo_raw[act]) / (2.0 * s[act]) : _conf_z(lv)
    end
    lo = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : lo_raw[i] for i in 1:n]
    hi = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : hi_raw[i] for i in 1:n]
    return (
        event_time=collect(r.event_times),
        term=["e=$(e)" for e in r.event_times],
        estimate=est,
        std_error=s,
        stat=stat,
        p_value=pval,
        ci_lower=lo,
        ci_upper=hi,
        omitted=om,
        band_type=fill(r.band_type, n),
        crit_value=fill(crit_lv, n),
        conf_level=fill(Float64(lv), n),
    )
end

# DIDAggResult — Callaway-Sant'Anna (2021) Table 1 aggregated treatment effects (#1184).
function _coef_nt(r::DIDAggResult; level::Real=default_ci_level(r))
    lv = _validate_conf_level(level)
    same_lvl = isapprox(lv, Float64(r.conf_level); atol=1e-12)
    if r.type === :simple
        est = Float64[Float64(r.overall_att)]
        s_raw = Float64[Float64(r.overall_se)]
        is_degen = Bool[!isfinite(s_raw[1]) || s_raw[1] <= 0.0]
        s = Float64[is_degen[1] ? NaN : s_raw[1]]
        stat = Float64[(is_degen[1] || !isfinite(est[1])) ? NaN : est[1] / s[1]]
        pval = Float64[isnan(stat[1]) ? NaN : 2 * (1 - cdf(Normal(), abs(stat[1])))]
        z_ov = _conf_z(lv)
        lo_val = same_lvl ? Float64(r.overall_ci_lower) : (est[1] - z_ov * s[1])
        hi_val = same_lvl ? Float64(r.overall_ci_upper) : (est[1] + z_ov * s[1])
        lo = Float64[(is_degen[1] || !isfinite(est[1])) ? NaN : lo_val]
        hi = Float64[(is_degen[1] || !isfinite(est[1])) ? NaN : hi_val]
        crit_lv = same_lvl ? Float64(r.crit_value) : z_ov
        return (
            type=Symbol[:simple],
            coord=Union{Missing,Int}[missing],
            term=String["overall"],
            estimate=est,
            std_error=s,
            stat=stat,
            p_value=pval,
            ci_lower=lo,
            ci_upper=hi,
            band_type=Symbol[r.band_type],
            crit_value=Float64[crit_lv],
            conf_level=Float64[Float64(lv)],
        )
    end
    est = Float64.(collect(r.att))
    n = length(est)
    s_raw = Float64.(collect(r.se))
    is_degen = Bool[!isfinite(s_raw[i]) || s_raw[i] <= 0.0 for i in 1:n]
    s = Float64[is_degen[i] ? NaN : s_raw[i] for i in 1:n]
    stat = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : est[i] / s[i] for i in 1:n]
    pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
    if same_lvl
        lo_raw = Float64.(collect(r.ci_lower))
        hi_raw = Float64.(collect(r.ci_upper))
        crit_lv = Float64(r.crit_value)
    else
        ci = StatsAPI.confint(r; level=lv)
        lo_raw = Float64.(ci[:, 1])
        hi_raw = Float64.(ci[:, 2])
        act = findfirst(i -> !is_degen[i] && isfinite(est[i]) &&
                             isfinite(lo_raw[i]) && isfinite(hi_raw[i]), 1:n)
        crit_lv = act !== nothing ? (hi_raw[act] - lo_raw[act]) / (2.0 * s[act]) : _conf_z(lv)
    end
    lo = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : lo_raw[i] for i in 1:n]
    hi = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : hi_raw[i] for i in 1:n]
    pfx = r.type === :group ? "g=" : r.type === :calendar ? "t=" : "e="
    coords = Union{Missing,Int}[c for c in r.coords]
    terms = String["$(pfx)$(c)" for c in r.coords]
    return (
        type=fill(r.type, n),
        coord=coords,
        term=terms,
        estimate=est,
        std_error=s,
        stat=stat,
        p_value=pval,
        ci_lower=lo,
        ci_upper=hi,
        band_type=fill(r.band_type, n),
        crit_value=fill(crit_lv, n),
        conf_level=fill(Float64(lv), n),
    )
end

# Ordered logit/probit — two blocks (slopes + cutpoints) tagged by a `block` column.
_coef_nt(m::OrderedLogitModel; level::Real=default_ci_level(m)) = _coef_nt_ordered(m; level=level)
_coef_nt(m::OrderedProbitModel; level::Real=default_ci_level(m)) = _coef_nt_ordered(m; level=level)
function _coef_nt_ordered(m; level::Real=default_ci_level(m))
    K = length(m.beta)
    J = length(m.cutpoints)
    names = vcat(String.(m.varnames), ["cut$j" for j in 1:J])
    coefs = vcat(collect(m.beta), collect(m.cutpoints))
    se = stderror(m)                       # joint SE vector, length K + J
    block = vcat(fill("coef", K), fill("cutpoint", J))
    base = _coef_nt_simple(names, coefs, se, :z, 0; level=level)
    return merge((block=block,), base)
end

# Multinomial logit — one block of K rows per non-base alternative, tagged by `alternative`.
function _coef_nt(m::MultinomialLogitModel; level::Real=default_ci_level(m))
    K = length(m.varnames)
    # length K*(J-1), column-major over alternatives
    se_all = stderror(m)
    J_1 = size(m.beta, 2)
    # base category = alts[1]; categories may be Int/Symbol/String
    alts = string.(m.categories)
    terms = String[]
    alt = String[]
    est = Float64[]
    s = Float64[]
    for j in 1:J_1
        off = (j - 1) * K
        append!(terms, String.(m.varnames))
        append!(alt, fill("$(alts[j + 1]) vs $(alts[1])", K))
        append!(est, Float64.(m.beta[:, j]))
        append!(s, Float64.(se_all[(off + 1):(off + K)]))
    end
    base = _coef_nt_simple(terms, est, s, :z, 0; level=level)
    return merge((alternative=alt,), base)
end

# VARModel — one row per (equation, term); SEs delegate to StatsAPI.stderror(model)
# (dof-adjusted Σ_dof = U'U / (T_eff - k)), matching `report(::VARModel)` exactly.
function _coef_nt(model::VARModel; level::Real=default_ci_level(model))
    n = nvars(model)
    p = model.p
    k = ncoefs(model)
    coef_names = vcat(
        _INTERCEPT_LABEL,
        ["L$l.$(model.varnames[v])" for l in 1:p for v in 1:n],
    )
    dof_r = effective_nobs(model) - k
    se_mat = reshape(Float64.(stderror(model)), k, n)
    eqs = String[]
    terms = String[]
    est = Float64[]
    s = Float64[]
    for j in 1:n
        append!(eqs, fill(model.varnames[j], length(coef_names)))
        append!(terms, coef_names)
        append!(est, Float64.(model.B[:, j]))
        append!(s, se_mat[:, j])
    end
    base = _coef_nt_simple(terms, est, s, :t, dof_r; level=level)
    return merge((equation=eqs,), base)
end

# ── TIDY batch (v1.0.2, #853 series) ──────────────────────────────────────────

# Count models — z-based, mirroring `report()`. NegBin appends the dispersion
# row tagged by `block`, like the ordered two-block shape. (#854)
_coef_nt(m::PoissonModel; level::Real=default_ci_level(m)) =
    _coef_nt_simple(m.varnames, coef(m), stderror(m), :z, 0; level=level)
function _coef_nt(m::NegBinModel; level::Real=default_ci_level(m))
    k = length(m.beta)
    base = _coef_nt_simple(
        vcat(String.(m.varnames), ["alpha"]),
        vcat(Float64.(m.beta), [Float64(m.alpha)]),
        vcat(Float64.(stderror(m)), [Float64(m.alpha_se)]),
        :z,
        0;
        level=level,
    )
    block = vcat(fill("coef", k), ["dispersion"])
    return merge((block=block,), base)
end

# Quantile regression — one block per tau tagged by a `tau` column; same
# t-distributed inference (dof n-k) as each per-quantile `report()` table. (#855, #936)
function _coef_nt(m::QuantileRegModel; level::Real=default_ci_level(m))
    dof_r = StatsAPI.dof_residual(m)
    taus = Float64[]
    terms = String[]
    est = Float64[]
    s = Float64[]
    for (j, t) in enumerate(m.taus)
        append!(taus, fill(Float64(t), length(m.varnames)))
        append!(terms, String.(m.varnames))
        append!(est, Float64.(m.beta[:, j]))
        append!(s, Float64.(m.stderr[:, j]))
    end
    base = _coef_nt_simple(terms, est, s, :t, dof_r; level=level)
    return merge((tau=taus,), base)
end

# RDD — conventional + robust treatment-effect rows at the stored level, with
# the main/pilot bandwidths attached. (#855)
function _coef_nt(r::RDDResult; level::Real=default_ci_level(r))
    base = _coef_nt_simple(
        ["Conventional", "Robust (bias-corrected)"],
        [r.tau_conventional, r.tau_bias_corrected],
        [r.se_conventional, r.se_robust],
        :z,
        0;
        level=level,
    )
    return merge(base, (h=fill(Float64(r.h), 2), b=fill(Float64(r.b), 2)))
end

# SUR / 3SLS — one row per (equation, term); dof varies per equation so each
# block is built separately, mirroring the per-equation `report()` tables. (#856)
function _coef_nt_eqstack(eqnames, varnames, betas, ses, nobs;
                          level::Real=DEFAULT_CI_MICRO,
                          om_masks=nothing)
    eqs = String[]
    terms = String[]
    est = Float64[]
    s = Float64[]
    stat = Float64[]
    pval = Float64[]
    lo = Float64[]
    hi = Float64[]
    for j in eachindex(eqnames)
        k_act = om_masks === nothing ? length(betas[j]) : count(!, om_masks[j])
        blk = _coef_nt_simple(
            varnames[j], betas[j], ses[j], :t, max(nobs - k_act, 1);
            level=level,
        )
        append!(eqs, fill(eqnames[j], length(blk.term)))
        append!(terms, blk.term)
        append!(est, blk.estimate)
        append!(s, blk.std_error)
        append!(stat, blk.stat)
        append!(pval, blk.p_value)
        append!(lo, blk.ci_lower)
        append!(hi, blk.ci_upper)
    end
    return (
        equation=eqs, term=terms, estimate=est, std_error=s, stat=stat,
        p_value=pval, ci_lower=lo, ci_upper=hi,
    )
end

function _coef_nt(m::SURModel; level::Real=default_ci_level(m))
    oms = _infer_system_omitted_masks(m.betas, m.ses, m.vcov_mat; restricted=m.restricted)
    base = _coef_nt_eqstack(m.eqnames, m.varnames, m.betas, m.ses, m.nobs;
                            level=level, om_masks=oms)
    n = length(base.term)
    return merge(
        base,
        (
            nobs=fill(m.nobs, n),
            mcelroy_r2=fill(Float64(m.mcelroy_r2), n),
            det_sigma=fill(Float64(m.det_sigma), n),
            loglik=fill(Float64(m.loglik), n),
        ),
    )
end

function _coef_nt(m::ThreeSLSModel; level::Real=default_ci_level(m))
    oms = _infer_system_omitted_masks(m.betas, m.ses, m.vcov_mat)
    base = _coef_nt_eqstack(m.eqnames, m.varnames, m.betas, m.ses, m.nobs;
                            level=level, om_masks=oms)
    n = length(base.term)
    ni = Int[]
    for j in eachindex(m.eqnames)
        append!(ni, fill(m.n_instruments[j], length(m.betas[j])))
    end
    return merge(
        base,
        (
            nobs=fill(m.nobs, n),
            mcelroy_r2=fill(Float64(m.mcelroy_r2), n),
            det_sigma=fill(Float64(m.det_sigma), n),
            n_instruments=ni,
        ),
    )
end

# EventStudyLP — event-time coefficients keyed by event time; CIs are stored,
# like `DIDResult`. (#866, #1181)
function _coef_nt(r::EventStudyLP; level::Real=default_ci_level(r))
    lv = _validate_conf_level(level)
    est = Float64.(collect(r.coefficients))
    n = length(est)
    s_raw = Float64.(collect(r.se))
    is_degen = Bool[!isfinite(s_raw[i]) || s_raw[i] <= 0.0 for i in 1:n]
    s = Float64[is_degen[i] ? NaN : s_raw[i] for i in 1:n]
    stat = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : est[i] / s[i] for i in 1:n]
    pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
    if isapprox(lv, Float64(r.conf_level); atol=1e-12)
        lo_raw = Float64.(collect(r.ci_lower))
        hi_raw = Float64.(collect(r.ci_upper))
    else
        ci = StatsAPI.confint(r; level=lv)
        lo_raw = Float64.(ci[:, 1])
        hi_raw = Float64.(ci[:, 2])
    end
    lo = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : lo_raw[i] for i in 1:n]
    hi = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : hi_raw[i] for i in 1:n]
    return (
        event_time=collect(r.event_times),
        term=["h=$(e)" for e in r.event_times],
        estimate=est,
        std_error=s,
        stat=stat,
        p_value=pval,
        ci_lower=lo,
        ci_upper=hi,
    )
end

# LPDiDResult — dynamic rows plus pooled rows tagged by `block`; pooled rows
# carry `missing` event times. (#866, #1181)
function _coef_nt(r::LPDiDResult; level::Real=default_ci_level(r))
    lv = _validate_conf_level(level)
    et = Union{Missing,Int}[e for e in r.event_times]
    term = ["h=$(e)" for e in r.event_times]
    est = Float64.(collect(r.coefficients))
    s_raw = Float64.(collect(r.se))
    same_lvl = isapprox(lv, Float64(r.conf_level); atol=1e-12)
    zc = same_lvl ? 0.0 : _conf_z(lv)
    if same_lvl
        lo_raw = Float64.(collect(r.ci_lower))
        hi_raw = Float64.(collect(r.ci_upper))
    else
        ci = StatsAPI.confint(r; level=lv)
        lo_raw = Float64.(ci[:, 1])
        hi_raw = Float64.(ci[:, 2])
    end
    block = fill("dynamic", length(term))
    for (nm, pool) in (("Pre-pooled", r.pooled_pre), ("Post-pooled", r.pooled_post))
        pool === nothing && continue
        push!(et, missing)
        push!(term, nm)
        p_est = Float64(pool.coef)
        p_se = Float64(pool.se)
        push!(est, p_est)
        push!(s_raw, p_se)
        if same_lvl
            push!(lo_raw, Float64(pool.ci_lower))
            push!(hi_raw, Float64(pool.ci_upper))
        else
            push!(lo_raw, p_est - zc * p_se)
            push!(hi_raw, p_est + zc * p_se)
        end
        push!(block, "pooled")
    end
    n = length(est)
    is_degen = Bool[!isfinite(s_raw[i]) || s_raw[i] <= 0.0 for i in 1:n]
    s = Float64[is_degen[i] ? NaN : s_raw[i] for i in 1:n]
    stat = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : est[i] / s[i] for i in 1:n]
    pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
    lo = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : lo_raw[i] for i in 1:n]
    hi = Float64[(is_degen[i] || !isfinite(est[i])) ? NaN : hi_raw[i] for i in 1:n]
    return (
        block=block, event_time=et, term=term, estimate=est, std_error=s,
        stat=stat, p_value=pval, ci_lower=lo, ci_upper=hi,
    )
end

# BaconDecomposition — one row per 2x2 comparison. (#866)
function _coef_nt(r::BaconDecomposition)
    return (
        type=string.(r.comparison_type),
        cohort_i=collect(r.cohort_i),
        cohort_j=collect(r.cohort_j),
        estimate=Float64.(collect(r.estimates)),
        weight=Float64.(collect(r.weights)),
    )
end

# Per-category marginal effects — long (variable, category) rows with z-based
# inference. `se === nothing` (model covariance unavailable) yields NaN
# inference columns, matching the NaN fallback of the ordered AME. (#863)
function _marginal_effects_long(
    effects::AbstractMatrix, se, varnames, categories; skip_first::Bool,
    level::Real=DEFAULT_CI_MICRO,
)
    keep = findall(v -> _display_intercept(v) != _INTERCEPT_LABEL, varnames)
    isempty(keep) && (keep = collect(1:size(effects, 1)))
    jrange = skip_first ? (2:size(effects, 2)) : (1:size(effects, 2))
    variable = String[]
    category = String[]
    est = Float64[]
    s = Float64[]
    for j in jrange, i in keep
        push!(variable, string(varnames[i]))
        push!(category, string(categories[j]))
        push!(est, Float64(effects[i, j]))
        push!(s, se === nothing ? NaN : Float64(se[i, j]))
    end
    base = _coef_nt_simple(variable, est, s, :z, 0; level=level)
    return (
        variable=base.term, category=category, estimate=base.estimate,
        std_error=base.std_error, stat=base.stat, p_value=base.p_value,
        ci_lower=base.ci_lower, ci_upper=base.ci_upper,
    )
end

# Multinomial/ordered AME keeps all J categories (including category 1) so
# DataFrame(me) and coef_table(me) match long_table(me) and sum_j AME_j == 0.
function _coef_nt(me::MultinomialMarginalEffects; level::Real=default_ci_level(me))
    return _marginal_effects_long(
        me.effects, me.se, me.varnames, me.categories; skip_first=false, level=level,
    )
end

# ── Forecast evaluation & combination (#857) ──────────────────────────────────

# One row per model: accuracy metrics plus the Theil decomposition shares.
function _coef_nt(ev::ForecastEvaluation)
    m = length(ev.models)
    cols = Any[collect(ev.models)]
    names = Symbol[:model]
    for (k, mt) in enumerate(ev.metrics)
        push!(names, Symbol(mt))
        push!(cols, Float64.(ev.values[:, k]))
    end
    append!(names, [:theil_bias, :theil_variance, :theil_covariance, :n])
    push!(cols, Float64.(ev.decomp[:, 1]))
    push!(cols, Float64.(ev.decomp[:, 2]))
    push!(cols, Float64.(ev.decomp[:, 3]))
    push!(cols, fill(ev.n, m))
    return NamedTuple{tuple(names...)}(tuple(cols...))
end

# One row per combined model: weight and individual MSE, method repeated.
function _coef_nt(c::ForecastCombination)
    n = length(c.models)
    return (
        model=collect(c.models), weight=Float64.(collect(c.weights)),
        mse=Float64.(collect(c.mse)), method=fill(string(c.method), n),
    )
end

# ── Policy counterfactuals (#858) ─────────────────────────────────────────────

# Long (period, variable) path rows for outcome/instrument paths with baselines,
# counterfactuals, and first/last draw bands.
function _cf_push_paths!(
    period, variable, role, baseline, counterfactual, lower, upper,
    names, rolename, base, cf, bands,
)
    for (i, nm) in enumerate(names)
        b = base[i]
        cc = cf[i]
        Bd = bands === nothing ? nothing : bands[i]
        nq = Bd === nothing ? 0 : size(Bd, 2)
        for h in eachindex(b)
            push!(period, h)
            push!(variable, string(nm))
            push!(role, rolename)
            push!(baseline, Float64(b[h]))
            push!(counterfactual, Float64(cc[h]))
            push!(lower, nq > 0 ? Float64(Bd[h, 1]) : missing)
            push!(upper, nq > 0 ? Float64(Bd[h, nq]) : missing)
        end
    end
    return nothing
end

function _coef_nt(pc::PolicyCounterfactual)
    period = Int[]
    variable = String[]
    role = String[]
    baseline = Float64[]
    counterfactual = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    _cf_push_paths!(
        period, variable, role, baseline, counterfactual, lower, upper,
        pc.outcomes, "outcome", pc.x_base, pc.x_cf, pc.x_bands,
    )
    _cf_push_paths!(
        period, variable, role, baseline, counterfactual, lower, upper,
        pc.instruments, "instrument", pc.z_base, pc.z_cf, pc.z_bands,
    )
    return (
        period=period, variable=variable, role=role, baseline=baseline,
        counterfactual=counterfactual, lower=lower, upper=upper,
    )
end

# Second moments in pair grain: covariances and correlations, baseline vs cf.
function _coef_nt(cm::CounterfactualMoments)
    n = length(cm.varnames)
    vi = String[]
    vj = String[]
    cb = Float64[]
    cc = Float64[]
    rb = Float64[]
    rc = Float64[]
    for i in 1:n, j in 1:n
        push!(vi, string(cm.varnames[i]))
        push!(vj, string(cm.varnames[j]))
        push!(cb, Float64(cm.Sigma_base[i, j]))
        push!(cc, Float64(cm.Sigma_cf[i, j]))
        push!(rb, Float64(cm.corr_base[i, j]))
        push!(rc, Float64(cm.corr_cf[i, j]))
    end
    return (
        variable_i=vi, variable_j=vj, cov_base=cb, cov_cf=cc,
        corr_base=rb, corr_cf=rc,
    )
end

# Realized vs counterfactual panel in (date, variable) long shape; the per-date
# implementation residual repeats across variables.
function _coef_nt(ch::CounterfactualHistory)
    nd, nv = size(ch.realized)
    date = String[]
    variable = String[]
    realized = Float64[]
    counterfactual = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    relres = Float64[]
    nq = ch.cf_bands === nothing ? 0 : size(ch.cf_bands, 3)
    for d in 1:nd, v in 1:nv
        push!(date, ch.dates[d])
        push!(variable, string(ch.varnames[v]))
        push!(realized, Float64(ch.realized[d, v]))
        push!(counterfactual, Float64(ch.cf[d, v]))
        push!(lower, nq > 0 ? Float64(ch.cf_bands[d, v, 1]) : missing)
        push!(upper, nq > 0 ? Float64(ch.cf_bands[d, v, nq]) : missing)
        push!(relres, Float64(ch.rel_residual[d]))
    end
    return (
        date=date, variable=variable, realized=realized,
        counterfactual=counterfactual, cf_lower=lower, cf_upper=upper,
        rel_residual=relres,
    )
end

function _coef_nt(bp::BaselinePath)
    period = Int[]
    variable = String[]
    role = String[]
    value = Float64[]
    for (i, nm) in enumerate(bp.outcomes), h in eachindex(bp.x[i])
        push!(period, h)
        push!(variable, string(nm))
        push!(role, "outcome")
        push!(value, Float64(bp.x[i][h]))
    end
    for (k, nm) in enumerate(bp.instruments), h in eachindex(bp.z[k])
        push!(period, h)
        push!(variable, string(nm))
        push!(role, "instrument")
        push!(value, Float64(bp.z[k][h]))
    end
    return (period=period, variable=variable, role=role, value=value)
end

function _coef_nt(pf::PolicyForecast)
    period = Int[]
    variable = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    lo_m = lower_bound(pf)
    hi_m = upper_bound(pf)
    has_ci = lo_m !== nothing && hi_m !== nothing
    for (i, nm) in enumerate(pf.outcomes), h in eachindex(pf.values[i])
        push!(period, h)
        push!(variable, string(nm))
        push!(value, Float64(pf.values[i][h]))
        push!(lower, has_ci ? Float64(lo_m[h, i]) : missing)
        push!(upper, has_ci ? Float64(hi_m[h, i]) : missing)
    end
    return (period=period, variable=variable, value=value, lower=lower, upper=upper)
end

# OPP at every decision date with the news/preference/aging revision split.
function _coef_nt(sq::OPPSequence)
    ns, nd = size(sq.delta)
    date = String[]
    shock = String[]
    delta = Float64[]
    delta_tc = Float64[]
    news = Float64[]
    pref = Float64[]
    aging = Float64[]
    for t in 1:nd, s in 1:ns
        push!(date, sq.dates[t])
        push!(shock, sq.shock_labels[s])
        push!(delta, Float64(sq.delta[s, t]))
        push!(delta_tc, Float64(sq.delta_tc[s, t]))
        push!(news, Float64(sq.news_part[s, t]))
        push!(pref, Float64(sq.pref_part[s, t]))
        push!(aging, Float64(sq.aging_part[s, t]))
    end
    return (
        date=date, shock=shock, delta=delta, delta_tc=delta_tc,
        news=news, pref=pref, aging=aging,
    )
end

function _coef_nt(fs::ForecastSufficiency)
    H, no = size(fs.fev_ratio)
    horizon = Int[]
    observable = String[]
    fev_ratio = Float64[]
    one_step_ratio = Float64[]
    for h in 1:H, o in 1:no
        push!(horizon, h)
        push!(observable, string(fs.observables[o]))
        push!(fev_ratio, Float64(fs.fev_ratio[h, o]))
        push!(one_step_ratio, Float64(fs.one_step_ratio[o]))
    end
    return (
        horizon=horizon, observable=observable, fev_ratio=fev_ratio,
        one_step_ratio=one_step_ratio,
    )
end

function _coef_nt(r::OPPResult)
    ns = length(r.delta)
    shock = String[r.shock_labels[k] for k in 1:ns]
    delta = Float64[Float64(r.delta[k]) for k in 1:ns]
    delta_plugin = Float64[Float64(r.delta_plugin[k]) for k in 1:ns]
    gradient = Float64[Float64(r.gradient[k]) for k in 1:ns]
    ci_lower = Union{Missing,Float64}[]
    ci_upper = Union{Missing,Float64}[]
    if r.bands !== nothing && !isempty(r.bands)
        B = r.bands[maximum(keys(r.bands))]
        for k in 1:ns
            push!(ci_lower, Float64(B[k, 1]))
            push!(ci_upper, Float64(B[k, 2]))
        end
    else
        for _ in 1:ns
            push!(ci_lower, missing)
            push!(ci_upper, missing)
        end
    end
    return (shock=shock, delta=delta, delta_plugin=delta_plugin,
            gradient=gradient, ci_lower=ci_lower, ci_upper=ci_upper)
end

_coef_nt(cr::ConstrainedOPPResult) = _coef_nt(cr.result)

function _coef_nt(ce::PolicyCausalEffects)
    horizon = Int[]
    variable = String[]
    role = String[]
    shock = String[]
    value = Float64[]
    ci_lower = Union{Missing,Float64}[]
    ci_upper = Union{Missing,Float64}[]
    qlo = 0.5 * (1.0 - Float64(DEFAULT_CI_MACRO))
    qhi = 1.0 - qlo
    ns = n_shocks(ce)
    for (i, sym) in enumerate(ce.outcomes), s in 1:ns, h in 1:ce.H
        push!(horizon, h - 1)
        push!(variable, string(sym))
        push!(role, "outcome")
        push!(shock, ce.shock_labels[s])
        push!(value, Float64(ce.Theta_x[i][h, s]))
        if ce.Theta_x_draws !== nothing && size(ce.Theta_x_draws[i], 3) >= 2
            dr = @view ce.Theta_x_draws[i][h, s, :]
            push!(ci_lower, Float64(quantile(dr, qlo)))
            push!(ci_upper, Float64(quantile(dr, qhi)))
        else
            push!(ci_lower, missing)
            push!(ci_upper, missing)
        end
    end
    for (k, sym) in enumerate(ce.instruments), s in 1:ns, h in 1:ce.H
        push!(horizon, h - 1)
        push!(variable, string(sym))
        push!(role, "instrument")
        push!(shock, ce.shock_labels[s])
        push!(value, Float64(ce.Theta_z[k][h, s]))
        if ce.Theta_z_draws !== nothing && size(ce.Theta_z_draws[k], 3) >= 2
            dr = @view ce.Theta_z_draws[k][h, s, :]
            push!(ci_lower, Float64(quantile(dr, qlo)))
            push!(ci_upper, Float64(quantile(dr, qhi)))
        else
            push!(ci_lower, missing)
            push!(ci_upper, missing)
        end
    end
    return (horizon=horizon, variable=variable, role=role, shock=shock,
            value=value, ci_lower=ci_lower, ci_upper=ci_upper)
end

function _coef_nt(mb::ModelBankMember)
    np = length(mb.param_names)
    parameter = String[string(mb.param_names[p]) for p in 1:np]
    median_v = Float64[]
    q16 = Float64[]
    q84 = Float64[]
    for p in 1:np
        col = @view mb.theta_draws[:, p]
        push!(median_v, Float64(median(col)))
        push!(q16, Float64(quantile(col, 0.16)))
        push!(q84, Float64(quantile(col, 0.84)))
    end
    return (parameter=parameter, median=median_v, ci_lower=q16, ci_upper=q84,
            log_marglik=fill(Float64(mb.log_marglik), np))
end

function _coef_nt(sd::SpanningDiagnostic)
    outcome = String[]
    horizon = Int[]
    x_cf_emp = Float64[]
    x_cf_full = Float64[]
    max_gap = Float64[]
    rel_gap = Float64[]
    for (i, sym) in enumerate(sd.outcomes), h in eachindex(sd.x_cf_emp[i])
        push!(outcome, string(sym))
        push!(horizon, h)
        push!(x_cf_emp, Float64(sd.x_cf_emp[i][h]))
        push!(x_cf_full, Float64(sd.x_cf_full[i][h]))
        push!(max_gap, Float64(sd.gap[i]))
        push!(rel_gap, Float64(sd.gap_rel[i]))
    end
    return (outcome=outcome, horizon=horizon, x_cf_emp=x_cf_emp, x_cf_full=x_cf_full,
            max_gap=max_gap, rel_gap=rel_gap)
end

function _coef_nt(wr::WoldRepresentation)
    H, nv, ns = size(wr.Theta)
    horizon = Int[]
    variable = String[]
    innovation = String[]
    value = Float64[]
    for s in 1:ns, v in 1:nv, h in 1:H
        push!(horizon, h - 1)
        push!(variable, wr.varnames[v])
        push!(innovation, "e_$s")
        push!(value, Float64(wr.Theta[h, v, s]))
    end
    return (horizon=horizon, variable=variable, innovation=innovation, value=value)
end

function _coef_nt(md::ModestyDiagnostic)
    horizon = Int[]
    outcome = String[]
    eta = Float64[]
    forecast_se = Float64[]
    threshold = Float64[]
    modest = Bool[]
    for (i, sym) in enumerate(md.varnames), h in 1:md.H
        push!(horizon, h)
        push!(outcome, string(sym))
        ev = Float64(md.eta[h, i])
        push!(eta, ev)
        push!(forecast_se, Float64(md.forecast_se[h, i]))
        push!(threshold, Float64(md.threshold))
        push!(modest, abs(ev) <= Float64(md.threshold))
    end
    return (horizon=horizon, outcome=outcome, eta=eta, forecast_se=forecast_se,
            threshold=threshold, modest=modest)
end

function _coef_nt(lw::LucasWedgeDecomposition)
    horizon = Int[]
    outcome = String[]
    baseline = Float64[]
    surprise = Float64[]
    news = Float64[]
    wedge = Float64[]
    for (i, sym) in enumerate(lw.outcomes), h in 1:lw.H
        push!(horizon, h)
        push!(outcome, string(sym))
        push!(baseline, Float64(lw.x_base[i][h]))
        push!(surprise, Float64(lw.x_surprise[i][h]))
        push!(news, Float64(lw.x_news[i][h]))
        push!(wedge, Float64(lw.x_wedge[i][h]))
    end
    return (horizon=horizon, outcome=outcome, baseline=baseline,
            surprise=surprise, news=news, wedge=wedge)
end

# ── Input-output (#859) ───────────────────────────────────────────────────────

function _coef_nt(m::LeontiefModel)
    n = length(m.x)
    si = String[]
    sj = String[]
    av = Float64[]
    lv = Float64[]
    for i in 1:n, j in 1:n
        push!(si, string(m.io.sectors[i]))
        push!(sj, string(m.io.sectors[j]))
        push!(av, Float64(m.A[i, j]))
        push!(lv, Float64(m.L[i, j]))
    end
    return (sector_i=si, sector_j=sj, A=av, L=lv)
end

function _coef_nt(m::GhoshModel)
    n = length(m.x)
    si = String[]
    sj = String[]
    bv = Float64[]
    gv = Float64[]
    for i in 1:n, j in 1:n
        push!(si, string(m.io.sectors[i]))
        push!(sj, string(m.io.sectors[j]))
        push!(bv, Float64(m.B[i, j]))
        push!(gv, Float64(m.G[i, j]))
    end
    return (sector_i=si, sector_j=sj, B=bv, G=gv)
end

function _coef_nt(r::LinkageResult)
    return (
        sector=collect(r.sectors), backward=Float64.(collect(r.backward)),
        forward=Float64.(collect(r.forward)), Ui=Float64.(collect(r.Ui)),
        Uj=Float64.(collect(r.Uj)), classification=string.(r.classification),
    )
end

function _coef_nt(m::IOMultipliers)
    n = length(m.sectors)
    return (
        sector=collect(m.sectors), value=Float64.(collect(m.values)),
        kind=fill(string(m.kind), n), type=fill(string(m.type), n),
    )
end

# Per-stressor, per-sector contributions; `total` repeats the show() headline
# (consumption total summed over final-demand categories).
function _coef_nt(fp::FootprintResult)
    ns, nsec = size(fp.by_sector)
    totals = [sum(@view fp.total[i, :]) for i in 1:ns]
    stressor = String[]
    sector = Int[]
    value = Float64[]
    total = Float64[]
    for i in 1:ns, j in 1:nsec
        push!(stressor, fp.stressors[i])
        push!(sector, j)
        push!(value, Float64(fp.by_sector[i, j]))
        push!(total, Float64(totals[i]))
    end
    return (stressor=stressor, sector=sector, value=value, total=total)
end

# One row per (factor, index); factor order mirrors `show()` (r.factors first,
# then extra keys sorted). `total`/`residual` repeat across factors.
function _coef_nt(r::SDAResult)
    fkeys = [k for k in r.factors if haskey(r.effects, k)]
    append!(fkeys, sort!(setdiff!(collect(keys(r.effects)), r.factors)))
    factor = String[]
    index = Int[]
    effect = Float64[]
    total = Float64[]
    residual = Float64[]
    for k in fkeys
        v = r.effects[k]
        for i in eachindex(v)
            push!(factor, string(k))
            push!(index, i)
            push!(effect, Float64(v[i]))
            push!(total, Float64(r.total[i]))
            push!(residual, Float64(r.residual[i]))
        end
    end
    m = length(factor)
    return (
        factor=factor, index=index, effect=effect, total=total,
        residual=residual, method=fill(string(r.method), m), on=fill(string(r.on), m),
    )
end

function _coef_nt(fp::RegionalFootprintResult)
    ns, ng = size(fp.production)
    stressor = String[]
    region = String[]
    production = Float64[]
    consumption = Float64[]
    for i in 1:ns, r in 1:ng
        push!(stressor, fp.stressors[i])
        push!(region, fp.regions[r])
        push!(production, Float64(fp.production[i, r]))
        push!(consumption, Float64(fp.consumption[i, r]))
    end
    return (
        stressor=stressor, region=region, production=production,
        consumption=consumption,
    )
end

