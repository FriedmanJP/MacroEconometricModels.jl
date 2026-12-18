# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Lag order selection for Panel VAR via Andrews-Lu MMSC criteria.
"""

"""
    select_gmm_mmsc(model::PVARModel{T}; hq_criterion::Real=2.1) -> NamedTuple

Compute Andrews–Lu (2001) Model and Moment Selection Criteria (MMSC-BIC, MMSC-AIC,
MMSC-HQIC) based on the Hansen J-statistic of a GMM-estimated [`PVARModel`](@ref).

```math
\\text{MMSC}_{\\text{BIC}} = J - (c - b)\\log(n), \\qquad
\\text{MMSC}_{\\text{AIC}} = J - 2(c - b), \\qquad
\\text{MMSC}_{\\text{HQIC}} = J - Q(c - b)\\log(\\log(n))
```

Lower values are preferred.

# Arguments
- `model::PVARModel{T}`: Estimated Panel VAR model.

# Keyword Arguments
- `hq_criterion::Real=2.1`: Scaling constant ``Q > 2`` for the Hannan–Quinn MMSC penalty.

# Returns
- `NamedTuple`: MMSC criteria values (`bic`, `aic`, `hqic`) and underlying Hansen J components.
"""
function select_gmm_mmsc(model::PVARModel{T}; hq_criterion::Real=2.1) where {T}
    j = test_hansen_j(model)
    # Pass system-wide counts (m * q, m * K) matching system-wide Hansen J (df = m*(q - K))
    andrews_lu_mmsc(j.statistic, j.n_instruments, j.n_params, model.n_obs;
                    hq_criterion=hq_criterion)
end

"""
    select_pvar_lags(d::PanelData{T}, max_p::Int; dependent_vars=nothing, kwargs...) -> NamedTuple

Select optimal PVAR lag order by estimating models for `p = 1, ..., max_p`
and comparing Andrews–Lu MMSC criteria.

# Arguments
- `d::PanelData{T}`: Panel dataset.
- `max_p::Int`: Maximum candidate lag order (`>= 1`).

# Keyword Arguments
- `dependent_vars::Union{Vector{String},Nothing}=nothing`: Subset of variable names in `d` included as endogenous variables (`nothing` uses all variables).
- `kwargs...`: Additional keyword arguments forwarded to [`estimate_pvar`](@ref).

# Returns
NamedTuple with:
- `table::Matrix` — comparison table (`max_p × 4`: `p`, `BIC`, `AIC`, `HQIC`)
- `best_bic::Int`, `best_aic::Int`, `best_hqic::Int` — optimal lag orders
- `models::Vector{Union{PVARModel{T},Nothing}}` — estimated models

# Examples
```julia
sel = select_pvar_lags(pd, 4)
sel.best_bic  # optimal lag by BIC
```
"""
function select_pvar_lags(d::PanelData{T}, max_p::Int;
                          dependent_vars::Union{Vector{String},Nothing}=nothing,
                          kwargs...) where {T}
    max_p < 1 && throw(ArgumentError("max_p must be at least 1"))

    # Use Union{Nothing,...} so failed orders are `nothing` rather than
    # undef slots that throw UndefRefError on access (issue #585).
    models = Vector{Union{PVARModel{T}, Nothing}}(nothing, max_p)
    criteria = fill(T(Inf), max_p, 3)  # BIC, AIC, HQIC

    # Evaluate every candidate p_try on the exact common transformed sample t >= max_p + 2
    # while preserving full level history so every candidate shares the same instrument set Z
    # (Andrews & Lu 2001 nested MMSC comparison).
    for p_try in 1:max_p
        try
            m = _estimate_pvar_impl(d, p_try; dependent_vars=dependent_vars,
                                    common_sample_skip=max_p - p_try, kwargs...)
            models[p_try] = m
            mmsc = select_gmm_mmsc(m)
            criteria[p_try, 1] = mmsc.bic
            criteria[p_try, 2] = mmsc.aic
            criteria[p_try, 3] = mmsc.hqic
        catch _err
            (_is_numerical_fallback_error(_err) || _err isa ArgumentError || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err)
            # Estimation failed for this lag — leave criteria at Inf / model nothing
        end
    end

    # Find best among finite criteria
    valid = [isfinite(criteria[p, 1]) for p in 1:max_p]
    best_bic = any(valid) ? argmin(criteria[:, 1]) : 1
    best_aic = any(valid) ? argmin(criteria[:, 2]) : 1
    best_hqic = any(valid) ? argmin(criteria[:, 3]) : 1

    # Build table
    tbl = Matrix{Any}(undef, max_p, 4)
    for p_try in 1:max_p
        tbl[p_try, 1] = p_try
        tbl[p_try, 2] = isfinite(criteria[p_try, 1]) ? _fmt(criteria[p_try, 1]) : "—"
        tbl[p_try, 3] = isfinite(criteria[p_try, 2]) ? _fmt(criteria[p_try, 2]) : "—"
        tbl[p_try, 4] = isfinite(criteria[p_try, 3]) ? _fmt(criteria[p_try, 3]) : "—"
    end

    (table=tbl, best_bic=best_bic, best_aic=best_aic, best_hqic=best_hqic,
     models=models)
end
