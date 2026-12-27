# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Group-level (block) bootstrap for Panel VAR impulse response confidence intervals.

Resamples groups (entities) with replacement, re-estimates the PVAR, computes
IRFs, and constructs pointwise quantile-based confidence intervals.
"""

# =============================================================================
# Bootstrap IRF
# =============================================================================

"""
    _pvar_bootstrap_irf(model::PVARModel{T}, H::Int;
                        method::Symbol=:oirf, n_boot::Int=500,
                        conf_level::Real=DEFAULT_CI_MACRO, seed=nothing,
                        rng::AbstractRNG=Random.default_rng()) -> NamedTuple

Group-level block bootstrap for PVAR impulse response confidence intervals.

Resamples N groups with replacement, re-estimates the PVAR, computes IRFs, and collects
pointwise quantiles.

# Arguments
- `model::PVARModel`: Estimated PVAR model.
- `H::Int`: Maximum IRF horizon.

# Keyword Arguments
- `method::Symbol=:oirf`: Impulse response type (`:oirf` or `:girf`).
- `n_boot::Int=500`: Number of bootstrap replications.
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level (default `0.68`).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.

# Returns
NamedTuple with:
- `irf::Array{T,3}` — point estimate (`(H + 1) × m × m`)
- `lower::Array{T,3}` — lower CI bound
- `upper::Array{T,3}` — upper CI bound
- `draws::Array{T,4}` — all bootstrap draws (`n_boot × (H + 1) × m × m`)
"""
function _pvar_bootstrap_irf(model::PVARModel{T}, H::Int;
                              method::Symbol=:oirf,
                              n_boot::Int=500,
                              conf_level::Real=DEFAULT_CI_MACRO,
                              seed::Union{Integer,Nothing}=nothing,
                              rng::AbstractRNG=Random.default_rng()) where {T}
    rng = _resolve_repro_rng(rng, seed)
    H < 0 && throw(ArgumentError("Horizon H must be non-negative"))
    validate_option(method, "method", (:oirf, :girf))
    ci = _validate_conf_level(conf_level)

    m_dim = model.m
    N = model.n_groups
    alpha = 1 - ci

    # Point estimate
    irf_point = method === :oirf ? _pvar_oirf(model, H) : _pvar_girf(model, H)

    # Collect bootstrap draws (track failed replications instead of replacing with point estimate)
    # Vector{Bool} (not BitVector/falses) so concurrent _parallel_for writes cannot race on 64-bit chunks.
    draws = Array{T}(undef, n_boot, H + 1, m_dim, m_dim)
    valid_mask = fill(false, n_boot)

    d = model.data
    dep_names = model.varnames
    predet_names = model.predet_names
    exog_names = model.exog_names

    # Pre-index surviving active group rows (avoids resampling dropped short groups)
    ag = length(model.active_groups) == N ? model.active_groups : collect(1:N)
    group_rows = [findall(d.group_id .== g_id) for g_id in ag]

    # Pre-generate seeds for thread-safe RNG (must be done before threaded loop)
    boot_seeds = rand(rng, UInt64, n_boot)

    _parallel_for(n_boot) do b
        local_rng = Random.Xoshiro(boot_seeds[b])

        # Resample groups with replacement
        sampled_groups = rand(local_rng, 1:N, N)

        # Build new PanelData from resampled groups (O(total_rows) preallocation, #990)
        total_rows = 0
        @inbounds for orig_g in sampled_groups
            total_rows += length(group_rows[orig_g])
        end
        new_data = Matrix{T}(undef, total_rows, d.n_vars)
        new_gid = Vector{Int}(undef, total_rows)
        new_tid = Vector{Int}(undef, total_rows)

        pos = 1
        @inbounds for (new_g, orig_g) in enumerate(sampled_groups)
            ridx = group_rows[orig_g]
            nr = length(ridx)
            rng_slice = pos:(pos + nr - 1)
            @views new_data[rng_slice, :] .= d.data[ridx, :]
            @views new_gid[rng_slice] .= new_g
            @views new_tid[rng_slice] .= d.time_id[ridx]
            pos += nr
        end

        d_boot = PanelData{T}(
            new_data, copy(d.varnames), d.frequency, copy(d.tcode),
            new_gid, new_tid, nothing, [string(i) for i in 1:N],
            N, d.n_vars, size(new_data, 1),
            d.balanced, d.desc, copy(d.vardesc), copy(d.source_refs), nothing
        )

        # Re-estimate
        try
            _suppress_warnings() do
                model_b = if model.method == :fe_ols
                    estimate_pvar_feols(d_boot, model.p;
                                        dependent_vars=dep_names,
                                        predet_vars=predet_names,
                                        exog_vars=exog_names)
                else
                    estimate_pvar(d_boot, model.p;
                                  dependent_vars=dep_names,
                                  predet_vars=predet_names,
                                  exog_vars=exog_names,
                                  transformation=model.transformation,
                                  steps=model.steps,
                                  system_instruments=(model.method == :system_gmm),
                                  system_constant=model.system_constant,
                                  min_lag_endo=model.min_lag_endo,
                                  max_lag_endo=model.max_lag_endo,
                                  collapse=model.collapse,
                                  pca_instruments=model.pca_instruments,
                                  pca_max_components=model.pca_max_components)
                end

                irf_b = method === :oirf ? _pvar_oirf(model_b, H) : _pvar_girf(model_b, H)
                if all(isfinite, irf_b)
                    draws[b, :, :, :] = irf_b
                    valid_mask[b] = true
                end
            end
        catch _err
            (_is_recoverable_draw_error(_err) || _err isa ArgumentError || _err isa DataValidationError) || rethrow(_err)
            # Leave valid_mask[b] = false so failed replications are excluded rather than
            # anti-conservatively collapsing CIs toward irf_point
        end
    end

    n_valid = count(valid_mask)
    n_valid == 0 && throw(ConvergenceError(
        "All $n_boot PVAR bootstrap replications failed."; iters=n_boot))
    if n_valid < n_boot
        @warn "_pvar_bootstrap_irf: $(n_boot - n_valid) of $n_boot bootstrap replications failed and were excluded from confidence intervals."
    end
    valid_draws = n_valid == n_boot ? draws : draws[valid_mask, :, :, :]

    # Compute quantile-based CIs strictly over valid replications
    lower = Array{T}(undef, H + 1, m_dim, m_dim)
    upper = Array{T}(undef, H + 1, m_dim, m_dim)

    @inbounds for h in 1:(H+1), i in 1:m_dim, j in 1:m_dim
        vals = sort(@view valid_draws[:, h, i, j])
        lower[h, i, j] = quantile(vals, alpha / 2)
        upper[h, i, j] = quantile(vals, 1 - alpha / 2)
    end

    manifest = capture_manifest(; seed=seed, settings=Dict{String,Any}(
        "H" => H, "method" => String(method), "n_boot" => n_boot, "conf_level" => Float64(ci)))
    updated = PVARModel{T}(
        model.Phi, model.Sigma, model.se, model.pvalues,
        model.m, model.p, model.n_predet, model.n_exog,
        model.varnames, model.predet_names, model.exog_names,
        model.method, model.transformation, model.steps, model.system_constant,
        model.min_lag_endo, model.max_lag_endo, model.collapse,
        model.pca_instruments, model.pca_max_components,
        model.n_groups, model.n_periods, model.n_obs, model.obs_per_group,
        model.instruments, model.residuals_transformed, model.weighting_matrix,
        model.n_instruments, model.data, model.coef_vcov;
        weighting_matrices=model.weighting_matrices,
        boot_irf=irf_point, boot_lower=lower, boot_upper=upper, boot_draws=valid_draws,
        dates=model.dates, active_groups=copy(ag), manifest=manifest)
    (irf=irf_point, lower=lower, upper=upper, draws=valid_draws, model=updated, manifest=manifest)
end
