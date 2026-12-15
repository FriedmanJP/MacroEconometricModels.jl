# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Shared DGP helpers and dataset cache for DiD test files (plain definitions only).

using Random
using MacroEconometricModels

# =============================================================================
# DGP Helper: staggered adoption panel
# =============================================================================

"""
    _make_did_panel(; n_units=50, n_periods=20, treat_effect=2.0,
                      n_cohorts=2, seed=42)

Create a PanelData with staggered treatment adoption for DiD testing.

- `n_cohorts` treatment cohorts + 1 never-treated group
- Treatment effect grows slightly over time: te * (1 + 0.1*(t - g_i))
- Returns (pd, treat_effect)
"""
function _make_did_panel(; n_units=50, n_periods=20, treat_effect=2.0,
                           n_cohorts=2, seed=42)
    rng = Random.Xoshiro(seed)
    T_type = Float64

    units_per_group = n_units ÷ (n_cohorts + 1)
    treat_times = zeros(Int, n_units)
    cohort_periods = [5 + 3*(c-1) for c in 1:n_cohorts]
    for c in 1:n_cohorts
        for u in ((c-1)*units_per_group + 1):(c*units_per_group)
            treat_times[u] = cohort_periods[c]
        end
    end
    # Remaining units (units_per_group*(n_cohorts)+1 : n_units) are never-treated (treat_times=0)

    N_obs = n_units * n_periods
    data = Matrix{T_type}(undef, N_obs, 3)
    group_id = Vector{Int}(undef, N_obs)
    time_id = Vector{Int}(undef, N_obs)

    row = 1
    for i in 1:n_units
        alpha_i = randn(rng)
        for t in 1:n_periods
            gamma_t = 0.1 * t
            te = (treat_times[i] > 0 && t >= treat_times[i]) ? treat_effect : 0.0
            if te > 0
                te *= (1.0 + 0.1 * (t - treat_times[i]))
            end
            y = alpha_i + gamma_t + te + 0.5 * randn(rng)
            data[row, 1] = y
            data[row, 2] = T_type(treat_times[i])
            data[row, 3] = randn(rng)  # covariate
            group_id[row] = i
            time_id[row] = t
            row += 1
        end
    end

    group_names = ["unit_$i" for i in 1:n_units]
    pd = PanelData{T_type}(data, ["outcome", "treat_time", "covariate"],
                            Quarterly, [1, 1, 1], group_id, time_id,
                            nothing, group_names, n_units, 3, N_obs, true,
                            ["DiD test panel"], Dict{String,String}(), Symbol[])
    pd, treat_effect
end

const _MPDTA = load_example(:mpdta)

"""
    _make_custom_did_panel(cohorts_per_unit, times, y_fn;
                           cov_fn=nothing, binary_treat=false,
                           use_cohort_id=false, zero_treat_col=false)

Compact deterministic/seeded panel builder for exact DiD oracle & bug-regression tests.
`y_fn(u, t, g)` returns the outcome; optional `cov_fn(u, t, g)` returns a scalar covariate.
"""
function _make_custom_did_panel(cohorts_per_unit::AbstractVector{Int},
                                times::AbstractVector{Int}, y_fn;
                                cov_fn=nothing,
                                binary_treat::Bool=false,
                                use_cohort_id::Bool=false,
                                zero_treat_col::Bool=false)
    n_u = length(cohorts_per_unit)
    n_t = length(times)
    N = n_u * n_t
    has_cov = cov_fn !== nothing
    n_vars = has_cov ? 3 : 2
    data = Matrix{Float64}(undef, N, n_vars)
    gid = Vector{Int}(undef, N)
    tid = Vector{Int}(undef, N)
    coh = use_cohort_id ? Vector{Int}(undef, N) : nothing
    row = 1
    for u in 1:n_u
        g = cohorts_per_unit[u]
        for t in times
            data[row, 1] = Float64(y_fn(u, t, g))
            if zero_treat_col
                data[row, 2] = 0.0
            elseif binary_treat
                data[row, 2] = (g != 0 && t >= g) ? 1.0 : 0.0
            else
                data[row, 2] = Float64(g)
            end
            has_cov && (data[row, 3] = Float64(cov_fn(u, t, g)))
            gid[row] = u
            tid[row] = t
            use_cohort_id && (coh[row] = g)
            row += 1
        end
    end
    vnames = has_cov ? ["outcome", "treat_time", "x"] : ["outcome", "treat_time"]
    PanelData{Float64}(data, vnames, Quarterly, ones(Int, n_vars),
                       gid, tid, coh, ["u$i" for i in 1:n_u],
                       n_u, n_vars, N, true, ["custom DiD panel"],
                       Dict{String,String}(), Symbol[])
end


