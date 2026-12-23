# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — McKay-Wolf rule counterfactuals (CF-10, #390)
#
# Given baseline paths of (x, z) to a non-policy shock and causal effects of
# policy (news) shocks — all under the PREVAILING rule — construct the paths
# under an alternative rule, Lucas-robustly, via the date-0 policy-shock
# vector nu that enforces the new rule (McKay & Wolf 2023 Prop. 1; CMW A.5).
# All shocks are dated 0: one nu, applied once. Re-solving period-by-period
# with fresh shocks would be Sims-Zha, NOT Lucas-robust — the API deliberately
# has no such path.

include("lcp_zlb.jl")

# Detect whether all causal-effect draws in `ce` are identical (so M is draw-invariant).
function _cf_ce_draws_invariant(ce::PolicyCausalEffects{T}) where {T<:AbstractFloat}
    nd = n_draws(ce)
    nd <= 1 && return true
    if ce.Theta_x_draws !== nothing
        for arr in ce.Theta_x_draws
            ref = @view arr[:, :, 1]
            for d in 2:nd
                @view(arr[:, :, d]) == ref || return false
            end
        end
    end
    if ce.Theta_z_draws !== nothing
        for arr in ce.Theta_z_draws
            ref = @view arr[:, :, 1]
            for d in 2:nd
                @view(arr[:, :, d]) == ref || return false
            end
        end
    end
    return true
end

# Shared draw-propagation loop (CF-10 rule counterfactuals, CF-11 optimal
# policy, CF-13 OPP). `solve_fn(Tx_d, Tz_d, xb_d, zb_d)` returns the kernel
# NamedTuple (needs .nu and .rel_residual) or throws; non-finite/errored
# draws are dropped and counted (BayesianImpulseResponse honesty precedent).
function _cf_draw_bands(ce::PolicyCausalEffects{T}, base::BaselinePath{T},
                        baseline_draws::Symbol, xb::Vector{Vector{T}},
                        zb::Vector{Vector{T}}, qlev::Vector{T},
                        solve_fn) where {T<:AbstractFloat}
    nd = n_draws(ce)
    H = ce.H
    nb = n_draws(base)
    baseline_draws == :match && nb != nd && throw(ArgumentError(
        "baseline_draws = :match requires matching draw counts, got baseline $nb vs container $nd (use :fixed when the two come from different estimations)"))
    baseline_draws == :match && !isempty(ce.instruments) && base.z_draws === nothing &&
        throw(ArgumentError(
            "baseline_draws = :match requires instrument draws on the baseline (z_draws is missing)"))
    xd = [Matrix{T}(undef, H, nd) for _ in ce.outcomes]
    zd = [Matrix{T}(undef, H, nd) for _ in ce.instruments]
    rrd = Vector{T}(undef, nd)
    keep = fill(false, nd)
    ce_const = _cf_ce_draws_invariant(ce)
    Tx_const = ce_const ? [Matrix{T}(@view(ce.Theta_x_draws[i][:, :, 1])) for i in eachindex(ce.outcomes)] : Matrix{T}[]
    Tz_const = ce_const ? [Matrix{T}(@view(ce.Theta_z_draws[k][:, :, 1])) for k in eachindex(ce.instruments)] : Matrix{T}[]
    _parallel_for(nd) do d
        Tx_d = ce_const ? Tx_const : [Matrix{T}(@view(ce.Theta_x_draws[i][:, :, d])) for i in eachindex(ce.outcomes)]
        Tz_d = ce_const ? Tz_const : [Matrix{T}(@view(ce.Theta_z_draws[k][:, :, d])) for k in eachindex(ce.instruments)]
        xb_d = baseline_draws == :fixed ? xb :
               [Vector{T}(base.x_draws[findfirst(==(s), base.outcomes)][:, d]) for s in ce.outcomes]
        zb_d = baseline_draws == :fixed ? zb :
               [Vector{T}(base.z_draws[findfirst(==(s), base.instruments)][:, d]) for s in ce.instruments]
        ok = true
        _suppress_warnings() do
            try
                r_d = solve_fn(Tx_d, Tz_d, xb_d, zb_d)
                ok = all(isfinite, r_d.nu)
                if ok
                    for i in eachindex(ce.outcomes)
                        xd[i][:, d] = xb_d[i] + Tx_d[i] * r_d.nu
                    end
                    for k in eachindex(ce.instruments)
                        zd[k][:, d] = zb_d[k] + Tz_d[k] * r_d.nu
                    end
                    rrd[d] = r_d.rel_residual
                end
            catch
                ok = false
            end
        end
        keep[d] = ok
    end
    used = findall(keep)
    n_used = length(used)
    n_failed = nd - n_used
    n_failed > 0 && @warn "draw propagation: $n_failed of $nd draws failed (non-finite or errored solves) and were dropped"
    x_bands = nothing
    z_bands = nothing
    rr_bands = nothing
    if n_used > 0
        x_bands = [Matrix{T}([quantile(@view(xd[i][h, used]), q) for h in 1:H, q in qlev])
                   for i in eachindex(ce.outcomes)]
        z_bands = [Matrix{T}([quantile(@view(zd[k][h, used]), q) for h in 1:H, q in qlev])
                   for k in eachindex(ce.instruments)]
        rr_bands = [T(quantile(rrd[used], q)) for q in qlev]
    end
    return (x_bands, z_bands, rr_bands, n_used, n_failed)
end

# Align rule symbols to container/baseline entries and assemble (M, b).
function _mw_assemble(base::BaselinePath{T}, ce::PolicyCausalEffects{T},
                      rule::PolicyRule{T};
                      Theta_x=ce.Theta_x, Theta_z=ce.Theta_z,
                      x_base=base.x, z_base=base.z) where {T<:AbstractFloat}
    m_r = _rule_nrows(rule)
    n_s = size(Theta_x[1], 2)
    M = zeros(T, m_r, n_s)
    b = -copy(rule.wedge)
    for (i, sym) in enumerate(rule.outcomes)
        ci = findfirst(==(sym), ce.outcomes)
        bi = findfirst(==(sym), base.outcomes)
        M .+= rule.A_x[i] * Theta_x[ci]
        b .+= rule.A_x[i] * x_base[bi]
    end
    for (k, sym) in enumerate(rule.instruments)
        ck = findfirst(==(sym), ce.instruments)
        bk = findfirst(==(sym), base.instruments)
        M .+= rule.A_z[k] * Theta_z[ck]
        b .+= rule.A_z[k] * z_base[bk]
    end
    return M, b
end

# Assemble only the baseline violation vector `b` when M is pre-factored.
# `x_base` / `z_base` are aligned to `ce.outcomes` / `ce.instruments` (as passed by `_cf_draw_bands`).
function _mw_assemble_b(ce::PolicyCausalEffects{T}, rule::PolicyRule{T};
                        x_base, z_base) where {T<:AbstractFloat}
    b = -copy(rule.wedge)
    for (i, sym) in enumerate(rule.outcomes)
        ci = findfirst(==(sym), ce.outcomes)
        b .+= rule.A_x[i] * x_base[ci]
    end
    for (k, sym) in enumerate(rule.instruments)
        ck = findfirst(==(sym), ce.instruments)
        b .+= rule.A_z[k] * z_base[ck]
    end
    return b
end

"""
    counterfactual_rule(base::BaselinePath, ce::PolicyCausalEffects,
                        rule::PolicyRule; method=:auto, draws=:auto,
                        baseline_draws=:fixed, quantiles=(0.16, 0.5, 0.84),
                        spanned_tol=0.05) -> PolicyCounterfactual

McKay–Wolf rule counterfactual: find the date-0 policy-shock vector

`ν* = argmin ‖M·ν + b‖`,  `M = Σᵢ A_x[i]·Θ_x[i] + Σₖ A_z[k]·Θ_z[k]`,
`b = Σᵢ A_x[i]·x_base[i] + Σₖ A_z[k]·z_base[k] − wedge`,

and report `x_cf = x_base + Θ_x·ν*`, `z_cf = z_base + Θ_z·ν*` — the paths
under the alternative `rule`, Lucas-robust because only the policy-shock
composition changes. With a **square** container (model news menu, CF-07) the
solve is exact and the rule holds exactly; with a **thin** empirical container
it is a least-squares projection and the implementation-error path is the
honesty signal.

- Rule symbols are matched to `ce`/`base` entries **by symbol**; every
  container variable gets a counterfactual path, but only rule-referenced ones
  enter `(M, b)`.
- `method` is forwarded to the projection kernel (`:auto` picks the exact
  solve for square containers).
- `draws = :auto` propagates uncertainty when `ce` carries draws (`:on`
  forces, `:off` disables). `baseline_draws = :fixed` holds the baseline at
  its point (the MW replication convention when baseline and policy IRFs come
  from different estimations); `:match` pairs baseline draw `d` with container
  draw `d` (correct when both come from the same posterior; requires equal
  draw counts).
- `spanned = rel_residual < spanned_tol` is a reporting convenience; the
  honest object is `rel_residual` itself. An un-enforceable rule triggers a
  warning, never a silent approximation.

Existence caveat: the construction assumes the counterfactual rule induces a
unique equilibrium (MW Assumption 2); a huge `rel_residual` in the *square*
case signals non-existence — it is surfaced, not crashed on.

# Keyword Arguments
- `method::Symbol=:auto`: solver strategy forwarded to the projection kernel (`:auto` uses exact inversion for square containers).
- `draws::Symbol=:auto`: uncertainty propagation mode (`:auto`, `:on`, or `:off`).
- `baseline_draws::Symbol=:fixed`: how baseline draws combine with causal-effect draws (`:fixed` or `:match`).
- `quantiles::Union{Tuple,AbstractVector}=(0.16, 0.5, 0.84)`: posterior/bootstrap quantiles computed across counterfactual draws.
- `spanned_tol::Real=0.05`: threshold on `rel_residual` below which the rule is flagged as `spanned`.
- `floor`: optional Hebden–Winkler sequence-space lower-bound floor (`Real` scalar or length-`H` vector, e.g. `0.0` for a ZLB/ELB) enforced via active-set LCP (`nothing` when unconstrained).
- `mode`: expectation regime (`:news` for anticipated McKay–Wolf sequence-space policy news, or `:surprise` for Sims–Zha sequential unanticipated shocks).
- `ridge`: non-negative McKay–Wolf (2023) ridge penalty scalar `λ_ν >= 0` stabilizing ill-conditioned policy-shock projections.
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `rule_weights`: optional horizon/equation weighting vector or PSD matrix `W_rule` for over-identified policy-rule matching.
"""
function counterfactual_rule(base::BaselinePath{T}, ce::PolicyCausalEffects{T},
                               rule::PolicyRule{T};
                               method::Symbol=:auto,
                               mode::Symbol=:news,
                               floor=nothing,
                               rule_weights=nothing,
                               ridge::Real=0.0,
                               ridge_weights=nothing,
                               draws::Symbol=:auto,
                               baseline_draws::Symbol=:fixed,
                               quantiles::Union{Tuple,AbstractVector}=(0.16, 0.5, 0.84),
                               spanned_tol::Real=0.05) where {T<:AbstractFloat}
    H = ce.H
    base.H == H || throw(ArgumentError(
        "baseline H = $(base.H) does not match the container H = $H"))
    _rule_horizon(rule) == H || throw(ArgumentError(
        "rule H = $(_rule_horizon(rule)) does not match the container H = $H"))
    draws in (:auto, :on, :off) || throw(ArgumentError(
        "draws: expected :auto, :on or :off, got :$draws"))
    baseline_draws in (:fixed, :match) || throw(ArgumentError(
        "baseline_draws: expected :fixed or :match, got :$baseline_draws"))
    ce_eff = _cf_mode_transform(ce, mode)
    m_r = _rule_nrows(rule)
    W_rule = _cf_normalize_rule_weights(T, m_r, H, rule_weights)
    floors = _cf_normalize_floors(T, ce_eff.instruments, H, floor)

    for sym in rule.outcomes
        sym in ce_eff.outcomes || throw(ArgumentError(
            "rule outcome :$sym not found in the container outcomes $(ce_eff.outcomes)"))
        sym in base.outcomes || throw(ArgumentError(
            "rule outcome :$sym not found in the baseline outcomes $(base.outcomes)"))
    end
    for sym in rule.instruments
        sym in ce_eff.instruments || throw(ArgumentError(
            "rule instrument :$sym not found in the container instruments $(ce_eff.instruments)"))
        sym in base.instruments || throw(ArgumentError(
            "rule instrument :$sym not found in the baseline instruments $(base.instruments)"))
    end
    for sym in ce_eff.outcomes
        sym in base.outcomes || throw(ArgumentError(
            "container outcome :$sym has no baseline path in $(base.outcomes)"))
    end
    for sym in ce_eff.instruments
        sym in base.instruments || throw(ArgumentError(
            "container instrument :$sym has no baseline path in $(base.instruments)"))
    end

    # aligned baselines in container order
    xb = [Vector{T}(base.x[findfirst(==(s), base.outcomes)]) for s in ce_eff.outcomes]
    zb = [Vector{T}(base.z[findfirst(==(s), base.instruments)]) for s in ce_eff.instruments]

    # --- point solve ---
    M, b = _mw_assemble(base, ce_eff, rule)
    res = if isempty(floors)
        _policy_projection(M, b; W=W_rule, method=method, ridge=ridge,
                           ridge_weights=ridge_weights)
    else
        _cf_solve_rule_with_floor(M, b, rule, ce_eff.instruments, ce_eff.Theta_z, zb, floors;
                                  W=W_rule, method=method, ridge=ridge,
                                  ridge_weights=ridge_weights)
    end
    nu = res.nu
    x_cf = [xb[i] + ce_eff.Theta_x[i] * nu for i in eachindex(ce_eff.outcomes)]
    z_cf = [zb[k] + ce_eff.Theta_z[k] * nu for k in eachindex(ce_eff.instruments)]
    spanned = res.rel_residual < T(spanned_tol)
    spanned || @warn "the alternative rule \"$(rule.name)\" is not enforceable within the span of the supplied policy shocks (rel_residual = $(_cf_fmt_diag(res.rel_residual))); the counterfactual is a best approximation — inspect error_path/rel_residual"

    # --- draw propagation ---
    nd = n_draws(ce_eff)
    use_draws = draws == :on || (draws == :auto && nd > 0)
    use_draws && nd == 0 && throw(ArgumentError(
        "draws = :on requires a draws-bearing container"))
    qlev = collect(T, quantiles)
    x_bands = nothing
    z_bands = nothing
    rr_bands = nothing
    n_used = 0
    n_failed = 0
    if use_draws
        prep_hoisted = if isempty(floors) && _cf_ce_draws_invariant(ce_eff)
            Tx_1 = [Matrix{T}(@view(ce_eff.Theta_x_draws[i][:, :, 1])) for i in eachindex(ce_eff.outcomes)]
            Tz_1 = [Matrix{T}(@view(ce_eff.Theta_z_draws[k][:, :, 1])) for k in eachindex(ce_eff.instruments)]
            M_1, _ = _mw_assemble(base, ce_eff, rule; Theta_x=Tx_1, Theta_z=Tz_1, x_base=xb, z_base=zb)
            _suppress_warnings() do
                try
                    _prepare_projection(M_1; W=W_rule, method=method,
                                        ridge=ridge, ridge_weights=ridge_weights)
                catch
                    nothing
                end
            end
        else
            nothing
        end
        solve_d = if prep_hoisted !== nothing
            (_Tx_d, _Tz_d, xb_d, zb_d) -> begin
                b_d = _mw_assemble_b(ce_eff, rule; x_base=xb_d, z_base=zb_d)
                _apply_projection(prep_hoisted, b_d)
            end
        elseif isempty(floors)
            (Tx_d, Tz_d, xb_d, zb_d) -> begin
                M_d, b_d = _mw_assemble(base, ce_eff, rule;
                                        Theta_x=Tx_d, Theta_z=Tz_d,
                                        x_base=xb_d, z_base=zb_d)
                _policy_projection(M_d, b_d; W=W_rule, method=method,
                                   ridge=ridge, ridge_weights=ridge_weights)
            end
        else
            (Tx_d, Tz_d, xb_d, zb_d) -> begin
                M_d, b_d = _mw_assemble(base, ce_eff, rule;
                                        Theta_x=Tx_d, Theta_z=Tz_d,
                                        x_base=xb_d, z_base=zb_d)
                _cf_solve_rule_with_floor(M_d, b_d, rule, ce_eff.instruments, Tz_d, zb_d, floors;
                                          W=W_rule, method=method, ridge=ridge,
                                          ridge_weights=ridge_weights)
            end
        end
        x_bands, z_bands, rr_bands, n_used, n_failed =
            _cf_draw_bands(ce_eff, base, baseline_draws, xb, zb, qlev, solve_d)
    end

    PolicyCounterfactual{T}(copy(ce_eff.outcomes), copy(ce_eff.instruments),
                            xb, zb, x_cf, z_cf, x_bands, z_bands,
                            nu, copy(ce_eff.shock_labels),
                            res.error_path, res.rel_residual, rr_bands, spanned,
                            rule.name, H, qlev, n_used, n_failed,
                            T(NaN), T(NaN), T(NaN))
end
