# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Diagnostic tools for Difference-in-Differences estimation.

- `bacon_decomposition`: Goodman-Bacon (2021) decomposition of TWFE
- `test_pretrend`: Joint Wald test for parallel trends
- `test_negative_weights`: de Chaisemartin & D'Haultfoeuille (2020) negative weight diagnostic
"""


# =============================================================================
# Bacon Decomposition (Goodman-Bacon 2021)
# =============================================================================

"""
    bacon_decomposition(pd::PanelData{T}, outcome::Union{String,Symbol},
                        treatment::Union{String,Symbol}) where {T}

Decompose the TWFE DiD estimator into a weighted average of all 2x2 DiD comparisons.

Each weight reflects the subsample size and variance of treatment within the comparison.

# Returns
`BaconDecomposition{T}` with estimates, weights, and comparison types.

# References
- Goodman-Bacon, A. (2021). "Difference-in-Differences with Variation in Treatment Timing."
  *JoE* 225(2), 254-277.
"""
function bacon_decomposition(pd::PanelData{T}, outcome::Union{String,Symbol},
                             treatment::Union{String,Symbol}) where {T<:AbstractFloat}
    outcome_col = _resolve_varindex(pd, outcome)
    treat_col = _resolve_varindex(pd, treatment)
    timing = _extract_treatment_timing(pd, treat_col)

    # Override timing with cohort_id if present
    if pd.cohort_id !== nothing
        for g in 1:pd.n_groups
            mask = pd.group_id .== g
            timing[g] = pd.cohort_id[findfirst(mask)]
        end
    end

    all_times = sort(unique(pd.time_id))
    n_times = length(all_times)

    # Build panel lookup
    panel = Dict{Int, Dict{Int, T}}()
    for i in 1:pd.T_obs
        g = pd.group_id[i]
        t = pd.time_id[i]
        if !haskey(panel, g)
            panel[g] = Dict{Int, T}()
        end
        panel[g][t] = pd.data[i, outcome_col]
    end

    cohorts = _cohort_set(timing)
    never_treated = [g for (g, t) in timing if t == 0]
    n_total = pd.n_groups

    estimates = T[]
    weights = T[]
    comp_types = Symbol[]
    c_i = Int[]
    c_j = Int[]

    # 2x2 comparisons
    for (idx_k, g_k) in enumerate(cohorts)
        units_k = [g for (g, t) in timing if t == g_k]
        n_k = length(units_k)

        # Treated vs Never-treated
        if !isempty(never_treated)
            dd, w = _bacon_2x2(panel, units_k, never_treated, g_k, all_times, n_total)
            if !isnan(dd)
                push!(estimates, dd)
                push!(weights, w)
                push!(comp_types, :treated_vs_untreated)
                push!(c_i, g_k)
                push!(c_j, 0)
            end
        end

        # Earlier vs Later and Later vs Earlier
        for (idx_l, g_l) in enumerate(cohorts)
            g_k == g_l && continue
            units_l = [g for (g, t) in timing if t == g_l]
            n_l = length(units_l)

            if g_k < g_l
                # Earlier treated (k) vs Later treated (l) -- use pre-l period
                dd, w = _bacon_2x2_timing(panel, units_k, units_l, g_k, g_l,
                                          all_times, n_total)
                if !isnan(dd)
                    push!(estimates, dd)
                    push!(weights, w)
                    push!(comp_types, :earlier_vs_later)
                    push!(c_i, g_k)
                    push!(c_j, g_l)
                end

                # Later treated (l) vs Earlier treated (k) -- post-k period
                # where k is already treated and l is newly treated
                dd2, w2 = _bacon_2x2_later_vs_earlier(panel, units_l, units_k,
                                                       g_l, g_k, all_times, n_total)
                if !isnan(dd2)
                    push!(estimates, dd2)
                    push!(weights, w2)
                    push!(comp_types, :later_vs_earlier)
                    push!(c_i, g_l)
                    push!(c_j, g_k)
                end
            end
        end
    end

    # Normalize weights
    w_total = sum(weights)
    if w_total > 0
        weights ./= w_total
    end

    overall = sum(estimates .* weights)

    BaconDecomposition{T}(estimates, weights, comp_types, c_i, c_j, overall)
end

"""2x2 DiD: treated group vs never-treated group."""
function _bacon_2x2(panel, treated, control, g_time, all_times, n_total)
    T_type = eltype(first(values(first(values(panel)))))

    # Pre-treatment mean difference
    pre_treat = T_type[]
    pre_ctrl = T_type[]
    post_treat = T_type[]
    post_ctrl = T_type[]

    for t in all_times
        for u in treated
            haskey(panel[u], t) || continue
            if t < g_time
                push!(pre_treat, panel[u][t])
            else
                push!(post_treat, panel[u][t])
            end
        end
        for u in control
            haskey(panel[u], t) || continue
            if t < g_time
                push!(pre_ctrl, panel[u][t])
            else
                push!(post_ctrl, panel[u][t])
            end
        end
    end

    if isempty(pre_treat) || isempty(pre_ctrl) || isempty(post_treat) || isempty(post_ctrl)
        return T_type(NaN), zero(T_type)
    end

    dd = (mean(post_treat) - mean(pre_treat)) - (mean(post_ctrl) - mean(pre_ctrl))

    # Goodman-Bacon (2021) weight s^k_kU = n_sub² · p(1-p) · D̄_k(1-D̄_k):
    # subsample treatment-share variance p(1-p) TIMES the treated-time-share variance
    # D̄_k(1-D̄_k) that the old formula omitted. (Global 1/n_total drop: normalized below.)
    n_k = length(treated)
    n_u = length(control)
    n_sub = n_k + n_u
    p_k = n_k / n_sub
    n_times = length(all_times)
    Dk = count(t -> t >= g_time, all_times) / n_times
    w = T_type(n_sub)^2 * p_k * (1 - p_k) * Dk * (1 - Dk)

    dd, w
end

"""2x2 DiD: earlier vs later treated groups."""
function _bacon_2x2_timing(panel, early_units, late_units, g_early, g_late,
                           all_times, n_total)
    T_type = eltype(first(values(first(values(panel)))))

    # Use the period [g_early, g_late) where early is treated but late is not
    pre_early = T_type[]
    post_early = T_type[]
    pre_late = T_type[]
    post_late = T_type[]

    for t in all_times
        t >= g_late && continue  # Only use pre-late period

        for u in early_units
            haskey(panel[u], t) || continue
            if t < g_early
                push!(pre_early, panel[u][t])
            else
                push!(post_early, panel[u][t])
            end
        end
        for u in late_units
            haskey(panel[u], t) || continue
            if t < g_early
                push!(pre_late, panel[u][t])
            else
                push!(post_late, panel[u][t])
            end
        end
    end

    if isempty(pre_early) || isempty(pre_late) || isempty(post_early) || isempty(post_late)
        return T_type(NaN), zero(T_type)
    end

    dd = (mean(post_early) - mean(pre_early)) - (mean(post_late) - mean(pre_late))

    # Goodman-Bacon (2021) earlier-vs-later weight s^k_kl = n_sub² · p(1-p) · (1-D̄_k)(D̄_k-D̄_l),
    # early is treated / late not-yet in the [g_early, g_late) window. D̄_k>D̄_l>0 ⇒ w>0.
    n_e = length(early_units)
    n_l = length(late_units)
    n_sub = n_e + n_l
    p_e = n_e / n_sub
    n_times = length(all_times)
    Dk = count(t -> t >= g_early, all_times) / n_times
    Dl = count(t -> t >= g_late, all_times) / n_times
    w = T_type(n_sub)^2 * p_e * (1 - p_e) * (1 - Dk) * (Dk - Dl)

    dd, w
end

"""2x2 DiD: later vs earlier treated groups (post-early period)."""
function _bacon_2x2_later_vs_earlier(panel, late_units, early_units, g_late, g_early,
                                      all_times, n_total)
    T_type = eltype(first(values(first(values(panel)))))

    # Use the period [g_early, end) where early is already treated
    # Late group becomes treated at g_late; pre = [g_early, g_late), post = [g_late, end)
    pre_late = T_type[]
    post_late = T_type[]
    pre_early = T_type[]
    post_early = T_type[]

    for t in all_times
        t < g_early && continue  # Only use post-early period

        for u in late_units
            haskey(panel[u], t) || continue
            if t < g_late
                push!(pre_late, panel[u][t])
            else
                push!(post_late, panel[u][t])
            end
        end
        for u in early_units
            haskey(panel[u], t) || continue
            if t < g_late
                push!(pre_early, panel[u][t])
            else
                push!(post_early, panel[u][t])
            end
        end
    end

    if isempty(pre_late) || isempty(pre_early) || isempty(post_late) || isempty(post_early)
        return T_type(NaN), zero(T_type)
    end

    dd = (mean(post_late) - mean(pre_late)) - (mean(post_early) - mean(pre_early))

    # Goodman-Bacon (2021) later-vs-earlier weight s^l_kl = n_sub² · p(1-p) · D̄_l(D̄_k-D̄_l),
    # late is treated / early already treated in the [g_late, end) window. p(1-p) symmetric.
    n_l = length(late_units)
    n_e = length(early_units)
    n_sub = n_l + n_e
    p_l = n_l / n_sub
    n_times = length(all_times)
    Dk = count(t -> t >= g_early, all_times) / n_times
    Dl = count(t -> t >= g_late, all_times) / n_times
    w = T_type(n_sub)^2 * p_l * (1 - p_l) * Dl * (Dk - Dl)

    dd, w
end

# =============================================================================
# Pre-trend Test
# =============================================================================

"""
    test_pretrend(result::DIDResult{T}) where {T}
    test_pretrend(result::EventStudyLP{T}) where {T}
    test_pretrend(result::LPDiDResult{T}) where {T}

Joint Wald test for parallel trends: H0: beta_{-K} = beta_{-K+1} = ... = beta_{-2} = 0.

Tests whether pre-treatment event-time coefficients are jointly zero.
High p-value -> no evidence against parallel trends.

# Returns
`PretrendTestResult{T}` with Wald statistic and p-value.
"""
function test_pretrend(result::DIDResult{T}) where {T<:AbstractFloat}
    # Under :varying the e=−1 cell is an estimated adjacent-period placebo, so it belongs
    # in the pre-trend test; under :universal it is a structural zero and must be dropped.
    pre_mask = result.base_period == :varying ? result.event_times .< 0 :
               result.event_times .< 0 .&& result.event_times .!= result.reference_period
    pre_coefs = result.att[pre_mask]
    pre_ses = result.se[pre_mask]
    # Prefer the full-covariance joint Wald when the estimator supplies a cross-horizon
    # covariance; fall back to the diagonal form otherwise (no covariance available).
    if result.att_vcov !== nothing
        pre_V = result.att_vcov[pre_mask, pre_mask]
        return _compute_pretrend_test(pre_coefs, pre_ses, pre_V)
    end
    _compute_pretrend_test(pre_coefs, pre_ses)
end

function test_pretrend(result::EventStudyLP{T}) where {T<:AbstractFloat}
    pre_mask = result.event_times .< 0 .&& result.event_times .!= result.reference_period
    pre_coefs = result.coefficients[pre_mask]
    pre_ses = result.se[pre_mask]
    _compute_pretrend_test(pre_coefs, pre_ses)
end

function test_pretrend(result::LPDiDResult{T}) where {T<:AbstractFloat}
    pre_mask = result.event_times .< 0 .&& result.event_times .!= result.reference_period
    pre_coefs = result.coefficients[pre_mask]
    pre_ses = result.se[pre_mask]
    _compute_pretrend_test(pre_coefs, pre_ses)
end

function _compute_pretrend_test(pre_coefs::Vector{T}, pre_ses::Vector{T}) where {T<:AbstractFloat}
    K = length(pre_coefs)
    K == 0 && return PretrendTestResult{T}(zero(T), one(T), 0, pre_coefs, pre_ses, :f_test)

    # Diagonal-only Wald fallback (used only when no cross-horizon covariance is available):
    # W = Σ(bᵢ/seᵢ)². This ignores off-diagonal covariance and is NOT conservative — under
    # positively-correlated, same-sign pre-coefs it OVERSTATES W. The covariance-aware method
    # below (with att_vcov) is exact; this branch is the graceful degradation.
    valid = isfinite.(pre_coefs) .& isfinite.(pre_ses) .& (pre_ses .> 0)
    if !any(valid)
        return PretrendTestResult{T}(zero(T), one(T), K, pre_coefs, pre_ses, :wald)
    end

    wald_stat = sum((pre_coefs[valid] ./ pre_ses[valid]) .^ 2)
    pval = 1 - cdf(Chisq(count(valid)), wald_stat)

    PretrendTestResult{T}(wald_stat, T(pval), count(valid), pre_coefs, pre_ses, :wald)
end

"""
    _compute_pretrend_test(pre_coefs, pre_ses, pre_V) -> PretrendTestResult

Covariance-aware joint pre-trend Wald: W = b' V⁻¹ b ~ χ²(df), where `V` is the FULL
covariance of the pre-period event-study coefficients (its off-diagonal Cov(bᵢ,bⱼ) is the
information the diagonal `Σ(bᵢ/seᵢ)²` form throws away). `V` is symmetrized and inverted with
`robust_inv`; coefficients with a zero or non-finite SE (e.g. the reference period) are dropped.
"""
function _compute_pretrend_test(pre_coefs::Vector{T}, pre_ses::Vector{T},
                                pre_V::AbstractMatrix{T}) where {T<:AbstractFloat}
    K = length(pre_coefs)
    K == 0 && return PretrendTestResult{T}(zero(T), one(T), 0, pre_coefs, pre_ses, :wald)

    valid = isfinite.(pre_coefs) .& isfinite.(pre_ses) .& (pre_ses .> 0)
    if !any(valid)
        return PretrendTestResult{T}(zero(T), one(T), K, pre_coefs, pre_ses, :wald)
    end

    b = pre_coefs[valid]
    Vv = pre_V[valid, valid]
    Vsym = Symmetric((Vv .+ Vv') ./ 2)
    Vinv = robust_inv(Vsym; silent=true)
    wald_stat = max(dot(b, Vinv * b), zero(T))
    df = count(valid)
    pval = 1 - cdf(Chisq(df), wald_stat)

    PretrendTestResult{T}(T(wald_stat), T(pval), df, pre_coefs, pre_ses, :wald)
end

# =============================================================================
# Negative Weight Check
# =============================================================================

"""
    test_negative_weights(pd::PanelData{T}, treatment::Union{String,Symbol}) where {T} -> NegativeWeightResult{T}

de Chaisemartin & D'Haultfoeuille (2020) negative weight diagnostic.

Checks whether the TWFE estimator assigns negative weights to some group-time cells.
Negative weights can cause the overall DiD estimate to have the opposite sign of
all underlying ATT(g,t).

# Returns
`NegativeWeightResult{T}`.

# References
- de Chaisemartin, C. & D'Haultfoeuille, X. (2020). *AER* 110(9), 2964-2996.
"""
function test_negative_weights(pd::PanelData{T}, treatment::Union{String,Symbol}) where {T<:AbstractFloat}
    treat_col = _resolve_varindex(pd, treatment)
    timing = _extract_treatment_timing(pd, treat_col)

    # Override timing with cohort_id if present
    if pd.cohort_id !== nothing
        for g in 1:pd.n_groups
            mask = pd.group_id .== g
            timing[g] = pd.cohort_id[findfirst(mask)]
        end
    end

    all_times = sort(unique(pd.time_id))
    cohorts = _cohort_set(timing)

    # de Chaisemartin & D'Haultfoeuille (2020, AER, Theorem 1):
    # Regress D_{it} on unit + time fixed effects via exact two-way demeaning to obtain
    # residuals ε_{it} (for balanced panels: D_{it} - D̄_{i·} - D̄_{·t} + D̄_{··}).
    # The TWFE cell weight on treated cohort-time cell (g, t) is
    #     W_{g,t} = (Σ_{i∈g} ε_{i,t}) / (Σ_{(i,s): D_{is}=1} ε_{i,s})
    #             = (N_{g,t}/N_1) * e_{g,t} / Σ_{(g',t'): D=1} (N_{g',t'}/N_1) * e_{g',t'},
    # so Σ_{(g,t): D=1} W_{g,t} == 1 and β_TWFE == Σ_{(g,t): D=1} W_{g,t} * ATT(g, t).
    N_obs = pd.T_obs
    D_obs = Vector{T}(undef, N_obs)
    @inbounds for i in 1:N_obs
        g_time = timing[pd.group_id[i]]
        D_obs[i] = (g_time != 0 && pd.time_id[i] >= g_time) ? one(T) : zero(T)
    end

    eps_obs = _double_demean(D_obs, pd.group_id, pd.time_id)

    # Accumulate two-way residuals per treated (cohort, time) cell and overall denominator
    cell_eps_sum = Dict{Tuple{Int,Int}, T}()
    denom = zero(T)
    @inbounds for i in 1:N_obs
        D_obs[i] == one(T) || continue
        g_time = timing[pd.group_id[i]]
        t = pd.time_id[i]
        e_i = eps_obs[i]
        denom += e_i
        key = (g_time, t)
        cell_eps_sum[key] = get(cell_eps_sum, key, zero(T)) + e_i
    end

    weights_vec = T[]
    pairs = Tuple{Int,Int}[]
    if denom > eps(T) * max(one(T), T(N_obs))
        for g_time in cohorts
            for t in all_times
                key = (g_time, t)
                haskey(cell_eps_sum, key) || continue
                w = cell_eps_sum[key] / denom
                push!(weights_vec, w)
                push!(pairs, key)
            end
        end
    end

    neg_tol = T(1e-12)
    n_neg = count(w -> w < -neg_tol, weights_vec)
    total_neg = sum(w for w in weights_vec if w < -neg_tol; init=zero(T))

    NegativeWeightResult{T}(n_neg > 0, n_neg, total_neg, weights_vec, pairs)
end
