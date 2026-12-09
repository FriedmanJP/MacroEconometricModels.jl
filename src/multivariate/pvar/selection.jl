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

Andrews-Lu (2001) Model and Moment Selection Criteria based on Hansen J-statistic.

MMSC_BIC  = J - (c - b) × log(n)
MMSC_AIC  = J - (c - b) × 2
MMSC_HQIC = J - Q(c - b) × log(log(n))

Lower values are preferred.
"""
function select_gmm_mmsc(model::PVARModel{T}; hq_criterion::Real=2.1) where {T}
    j = test_hansen_j(model)
    K = size(model.Phi, 2)
    andrews_lu_mmsc(j.statistic, model.n_instruments, K, model.n_obs;
                    hq_criterion=hq_criterion)
end

"""
    select_pvar_lags(d::PanelData{T}, max_p::Int; kwargs...) -> NamedTuple

Select optimal PVAR lag order by estimating models for p = 1, ..., max_p
and comparing Andrews-Lu MMSC criteria.

# Returns
NamedTuple with:
- `table::Matrix` — comparison table (max_p × 4: p, BIC, AIC, HQIC)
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

    for p_try in 1:max_p
        try
            m = estimate_pvar(d, p_try; dependent_vars=dependent_vars, kwargs...)
            models[p_try] = m
            mmsc = select_gmm_mmsc(m)
            criteria[p_try, 1] = mmsc.bic
            criteria[p_try, 2] = mmsc.aic
            criteria[p_try, 3] = mmsc.hqic
        catch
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
