# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — Sims-Zha / BGW surprise-shock mode, Lucas-critique
# expectations-wedge decomposition, rule weighting, and Hebden-Winkler
# sequence-space ZLB/ELB active-set LCP & constrained-QP solvers (#1120).

# ---------------------------------------------------------------------------
# Sims & Zha (1998) / BGW (1997) unanticipated (:surprise) causal-effect menu
# ---------------------------------------------------------------------------

function _cf_lower_toeplitz(col::AbstractVector{T}) where {T<:AbstractFloat}
    H = length(col)
    M = zeros(T, H, H)
    @inbounds for s in 1:H, t in s:H
        M[t, s] = col[t - s + 1]
    end
    return M
end

function _cf_surprise_cols(ce::PolicyCausalEffects)
    H = ce.H
    n_s = n_shocks(ce)
    n_z = length(ce.instruments)
    if n_z > 1 && n_s == n_z * H
        return collect(1:H:(n_z * H))
    elseif n_z > 1 && n_s == n_z
        return collect(1:n_z)
    else
        return [1]
    end
end

"""
    _cf_mode_transform(ce::PolicyCausalEffects, mode::Symbol) -> PolicyCausalEffects

Return `ce` unchanged when `mode === :news` (McKay & Wolf 2023 date-0 anticipated
news shocks), or build the lower-triangular Toeplitz unanticipated-shock menu
from the contemporaneous policy shock column(s) when `mode === :surprise`
(Sims & Zha 1998; Bernanke, Gertler & Watson 1997).
"""
function _cf_mode_transform(ce::PolicyCausalEffects{T}, mode::Symbol) where {T<:AbstractFloat}
    mode in (:news, :surprise) || throw(ArgumentError(
        "mode: expected :news or :surprise, got :$mode"))
    mode === :news && return ce
    H = ce.H
    cols = _cf_surprise_cols(ce)
    Tx_s = [reduce(hcat, (_cf_lower_toeplitz(@view(M[:, c])) for c in cols)) for M in ce.Theta_x]
    Tz_s = [reduce(hcat, (_cf_lower_toeplitz(@view(M[:, c])) for c in cols)) for M in ce.Theta_z]
    nd = n_draws(ce)
    Tx_d = nothing
    Tz_d = nothing
    if ce.Theta_x_draws !== nothing && nd > 0
        n_sc = length(cols) * H
        Tx_d = [Array{T,3}(undef, H, n_sc, nd) for _ in ce.outcomes]
        for i in eachindex(ce.outcomes), d in 1:nd
            Tx_d[i][:, :, d] = reduce(hcat, (_cf_lower_toeplitz(@view(ce.Theta_x_draws[i][:, c, d])) for c in cols))
        end
    end
    if ce.Theta_z_draws !== nothing && nd > 0
        n_sc = length(cols) * H
        Tz_d = [Array{T,3}(undef, H, n_sc, nd) for _ in ce.instruments]
        for k in eachindex(ce.instruments), d in 1:nd
            Tz_d[k][:, :, d] = reduce(hcat, (_cf_lower_toeplitz(@view(ce.Theta_z_draws[k][:, c, d])) for c in cols))
        end
    end
    labels = String[]
    for c in cols
        base_lbl = ce.shock_labels[c]
        for h in 1:H
            push!(labels, "$(base_lbl)_surprise_t$(h)")
        end
    end
    return PolicyCausalEffects{T}(copy(ce.outcomes), copy(ce.instruments),
                                  Tx_s, Tz_s, Tx_d, Tz_d, H, labels, ce.source, ce.manifest)
end

# ---------------------------------------------------------------------------
# Rule-space weight normalization (`rule_weights`)
# ---------------------------------------------------------------------------

function _cf_normalize_rule_weights(::Type{T}, m::Int, H::Int, rule_weights) where {T<:AbstractFloat}
    rule_weights === nothing && return nothing
    if rule_weights isa AbstractVector
        len = length(rule_weights)
        w_raw = if len == m
            Vector{T}(rule_weights)
        elseif len == H && m % H == 0
            repeat(Vector{T}(rule_weights), m ÷ H)
        else
            throw(ArgumentError(
                "rule_weights: expected length $m (or H = $H), got $len"))
        end
        all(w -> isfinite(w) && w >= zero(T), w_raw) || throw(ArgumentError(
            "rule_weights: expected finite non-negative weights"))
        any(>(zero(T)), w_raw) || throw(ArgumentError(
            "rule_weights: expected at least one strictly positive weight"))
        return Matrix{T}(Diagonal(w_raw))
    elseif rule_weights isa AbstractMatrix
        size(rule_weights) == (m, m) || throw(ArgumentError(
            "rule_weights: expected size ($m, $m), got $(size(rule_weights))"))
        all(isfinite, rule_weights) || throw(ArgumentError(
            "rule_weights: entries must be finite"))
        W = Matrix{T}(rule_weights)
        return (W + W') ./ T(2)
    else
        throw(ArgumentError(
            "rule_weights: expected nothing, Vector, or ($m, $m) PSD Matrix"))
    end
end

# ---------------------------------------------------------------------------
# Floor specification normalization (ZLB / ELB lower bounds on instruments)
# ---------------------------------------------------------------------------

struct _NormalizedFloor{T<:AbstractFloat}
    inst_idx::Int
    instrument::Symbol
    bound::Vector{T}      # length H (Contains T(-Inf) on unconstrained horizons)
    active_h::Vector{Int} # horizons with finite lower bound
end

function _cf_normalize_floors(::Type{T}, instruments::Vector{Symbol}, H::Int, floor) where {T<:AbstractFloat}
    floor === nothing && return _NormalizedFloor{T}[]
    isempty(instruments) && throw(ArgumentError(
        "floor constraint requires at least one policy instrument in the container"))

    specs = _NormalizedFloor{T}[]
    function _add_floor!(sym::Symbol, bvec::Vector{T})
        k = findfirst(==(sym), instruments)
        k === nothing && throw(ArgumentError(
            "floor: instrument :$sym not found in container instruments $instruments"))
        act_h = [h for h in 1:H if isfinite(bvec[h]) || bvec[h] == T(Inf)]
        any(h -> bvec[h] == T(Inf) || isnan(bvec[h]), 1:H) && throw(ArgumentError(
            "floor: bound for :$sym cannot be +Inf or NaN"))
        isempty(act_h) && return
        existing = findfirst(s -> s.inst_idx == k, specs)
        if existing === nothing
            push!(specs, _NormalizedFloor{T}(k, sym, bvec, act_h))
        else
            b_old = specs[existing].bound
            b_merged = [max(b_old[h], bvec[h]) for h in 1:H]
            act_m = [h for h in 1:H if isfinite(b_merged[h])]
            specs[existing] = _NormalizedFloor{T}(k, sym, b_merged, act_m)
        end
    end

    if floor isa Real
        length(instruments) == 1 || throw(ArgumentError(
            "scalar floor = $floor requires a single-instrument container (got $instruments); pass Pairs [:inst => floor]"))
        fl = T(floor)
        (isnan(fl) || fl == T(Inf)) && throw(ArgumentError("floor: expected finite Real or -Inf, got $floor"))
        fl > T(-Inf) && _add_floor!(instruments[1], fill(fl, H))
    elseif floor isa AbstractVector{<:Real}
        length(instruments) == 1 || throw(ArgumentError(
            "vector floor requires a single-instrument container (got $instruments); pass Pairs [:inst => floor_vec]"))
        length(floor) == H || throw(ArgumentError(
            "floor: expected length H = $H, got $(length(floor))"))
        _add_floor!(instruments[1], Vector{T}(floor))
    elseif floor isa PathFloorConstraint
        bvec = fill(T(-Inf), H)
        hs = intersect(floor.horizons, 1:H)
        bvec[hs] .= T(floor.floor)
        _add_floor!(floor.instrument, bvec)
    elseif floor isa AbstractVector{<:PathFloorConstraint}
        for cn in floor
            bvec = fill(T(-Inf), H)
            hs = intersect(cn.horizons, 1:H)
            bvec[hs] .= T(cn.floor)
            _add_floor!(cn.instrument, bvec)
        end
    elseif floor isa AbstractVector{<:Pair}
        for p in floor
            sym = Symbol(first(p))
            val = last(p)
            if val isa Real
                bvec = fill(T(val), H)
                _add_floor!(sym, bvec)
            elseif val isa AbstractVector{<:Real}
                length(val) == H || throw(ArgumentError(
                    "floor[:$sym]: expected length H = $H, got $(length(val))"))
                _add_floor!(sym, Vector{T}(val))
            else
                throw(ArgumentError(
                    "floor[:$sym]: expected Real or length-$H Vector, got $(typeof(val))"))
            end
        end
    else
        throw(ArgumentError(
            "floor: expected nothing, Real, Vector{<:Real}, Vector{<:Pair}, or PathFloorConstraint"))
    end
    return specs
end

function _cf_curb_retrench!(new_act::Vector{Bool}, old_act::Vector{Bool})
    relaxed = false
    @inbounds for t in length(old_act):-1:1
        if old_act[t] && !new_act[t]
            if relaxed
                new_act[t] = true
            else
                relaxed = true
            end
        end
    end
    return new_act
end

# Identify whether each constrained instrument `nf` maps cleanly to an H-row
# block of `rule` with non-zero diagonal A_z entries (enabling exact sequence-space
# regime-switching LCP matching OccBin).
function _cf_rule_lcp_mapping(rule::PolicyRule{T}, ce_instruments::Vector{Symbol},
                              floors::Vector{_NormalizedFloor{T}}, H::Int, n_s::Int) where {T<:AbstractFloat}
    m = _rule_nrows(rule)
    m == n_s || return nothing
    n_r = m ÷ H
    row_map = Dict{Int,Tuple{UnitRange{Int},Vector{T}}}()
    for nf in floors
        rk = findfirst(==(nf.instrument), rule.instruments)
        rk === nothing && return nothing
        Az_k = rule.A_z[rk]
        chosen_blk = 0
        chosen_diag = T[]
        for blk in 1:n_r
            rows = ((blk - 1) * H + 1):(blk * H)
            sub = @view Az_k[rows, :]
            d = T[sub[t, t] for t in 1:H]
            if all(h -> abs(d[h]) > T(1e-12), nf.active_h)
                # Ensure no other constrained instrument shares this equation block
                already = any(v -> first(v) == rows, values(row_map))
                if !already
                    chosen_blk = blk
                    chosen_diag = d
                    break
                end
            end
        end
        chosen_blk == 0 && return nothing
        row_map[nf.inst_idx] = (((chosen_blk - 1) * H + 1):(chosen_blk * H), chosen_diag)
    end
    return row_map
end

# Solve strictly convex QP:
#   min_nu  0.5 * ||A_obj * nu + b_obj||^2 + c_obj' * nu
#   s.t.    Tz[k][h, :]' * nu >= bound[h] - zb[k][h]
function _cf_solve_floor_qp(A_obj::Matrix{T}, b_obj::Vector{T},
                            c_obj::Union{Nothing,Vector{T}},
                            Tz::Vector{Matrix{T}}, zb::Vector{Vector{T}},
                            floors::Vector{_NormalizedFloor{T}},
                            nu_init::Vector{T}) where {T<:AbstractFloat}
    n_s = size(A_obj, 2)
    # Collect linear inequality rows: G * nu >= rhs
    g_rows = Vector{Vector{Float64}}()
    g_rhs = Float64[]
    for nf in floors
        k = nf.inst_idx
        for h in nf.active_h
            push!(g_rows, Float64.(Tz[k][h, :]))
            push!(g_rhs, Float64(nf.bound[h] - zb[k][h]))
        end
    end
    isempty(g_rows) && return (nu=nu_init, kkt=zero(T), binding_mask=Bool[])
    G64 = Matrix{Float64}(reduce(hcat, g_rows)')
    n_c = length(g_rhs)

    # Check warm-start feasibility first
    nu0_64 = Float64.(nu_init)
    slacks0 = G64 * nu0_64 .- g_rhs
    if minimum(slacks0) >= -1e-10
        A64 = Float64.(A_obj)
        b64 = Float64.(b_obj)
        c64 = c_obj === nothing ? zeros(Float64, n_s) : Float64.(c_obj)
        gL0 = A64' * (A64 * nu0_64 + b64) .+ c64
        return (nu=nu_init, kkt=T(norm(gL0)), binding_mask=fill(false, n_c))
    end

    A64 = Float64.(A_obj)
    b64 = Float64.(b_obj)
    c64 = c_obj === nothing ? zeros(Float64, n_s) : Float64.(c_obj)
    H64 = Symmetric(A64' * A64 + 1e-14 * I)
    f64 = A64' * b64 .+ c64

    opt = NLopt.Opt(:LD_SLSQP, n_s)
    NLopt.min_objective!(opt, (x, g) -> begin
        if length(g) > 0
            mul!(g, H64, x)
            g .+= f64
        end
        return 0.5 * sum(abs2, A64 * x + b64) + dot(c64, x)
    end)
    for i in 1:n_c
        let gi = Vector{Float64}(G64[i, :]), ri = g_rhs[i]
            NLopt.inequality_constraint!(opt, (x, g) -> begin
                if length(g) > 0
                    g .= -gi
                end
                return ri - dot(gi, x)
            end, 1e-11)
        end
    end
    NLopt.xtol_rel!(opt, 1e-13)
    NLopt.ftol_rel!(opt, 1e-14)
    NLopt.maxeval!(opt, 4000)

    _, xopt, _ = NLopt.optimize(opt, nu0_64)
    x_best = Vector{Float64}(xopt)
    slacks = G64 * x_best .- g_rhs
    if minimum(slacks) < -1e-6
        # Retry from zero vector
        _, xopt2, _ = try
            NLopt.optimize(opt, zeros(Float64, n_s))
        catch
            (Inf, x_best, :FAILURE)
        end
        slacks2 = G64 * Vector{Float64}(xopt2) .- g_rhs
        if minimum(slacks2) > minimum(slacks)
            x_best = Vector{Float64}(xopt2)
            slacks = slacks2
        end
    end
    if minimum(slacks) < -1e-5
        iw = argmin(slacks)
        throw(ArgumentError(
            "sequence-space floor constraint is infeasible within the supplied policy-shock span (worst slack = $(_cf_fmt_diag(slacks[iw])))"))
    end
    bmask = Bool[abs(s) <= 1e-6 for s in slacks]
    gL = H64 * x_best .+ f64
    kkt = if !any(bmask)
        norm(gL)
    else
        Gact = G64[bmask, :]
        lam = (Gact * Gact' + 1e-12 * I) \ (Gact * gL)
        norm(gL - Gact' * max.(lam, 0.0))
    end
    return (nu=T.(x_best), kkt=T(kkt), binding_mask=bmask)
end

# Exact sequence-space ZLB/ELB solver for `counterfactual_rule`:
# - Uses active-set piecewise-linear LCP (Hebden & Winkler 2021/2024; exact match
#   to `occbin_irf` on DSGE news menus) when `m == n_s`, `ridge == 0`, and each
#   constrained instrument maps to a rule equation block with non-zero diagonal A_z.
# - Falls back seamlessly to the strictly convex inequality-constrained QP for
#   thin empirical shock menus (`n_s < m`), `ridge > 0`, or target-only rules.
function _cf_solve_rule_with_floor(M_rule::Matrix{T}, b_rule::Vector{T},
                                   rule::PolicyRule{T}, ce_instruments::Vector{Symbol},
                                   Tz::Vector{Matrix{T}}, zb::Vector{Vector{T}},
                                   floors::Vector{_NormalizedFloor{T}};
                                   W::Union{Nothing,Matrix{T}}=nothing,
                                   method::Symbol=:auto,
                                   ridge::Real=0.0,
                                   ridge_weights=nothing,
                                   maxiter::Int=150) where {T<:AbstractFloat}
    m, n_s = size(M_rule)
    H = _rule_horizon(rule)
    row_map = (ridge == 0 && method in (:auto, :exact, :ls)) ?
              _cf_rule_lcp_mapping(rule, ce_instruments, floors, H, n_s) : nothing

    if row_map !== nothing
        # Build floor replacement rows aligned to `M_rule` rows
        M_fl = copy(M_rule)
        b_fl = copy(b_rule)
        can_bind = fill(false, m)
        row_inst = zeros(Int, m)
        row_h = zeros(Int, m)
        row_diag = ones(T, m)
        row_bound = fill(T(-Inf), m)
        for nf in floors
            rows, dvec = row_map[nf.inst_idx]
            k = nf.inst_idx
            for h in nf.active_h
                r_idx = rows[h]
                M_fl[r_idx, :] .= @view Tz[k][h, :]
                b_fl[r_idx] = zb[k][h] - nf.bound[h]
                can_bind[r_idx] = true
                row_inst[r_idx] = k
                row_h[r_idx] = h
                row_diag[r_idx] = dvec[h]
                row_bound[r_idx] = nf.bound[h]
            end
        end

        act = fill(false, m)
        seen = Set{Vector{Bool}}()
        M_sys = similar(M_rule)
        b_sys = similar(b_rule)
        nu = zeros(T, n_s)
        converged = false
        for _ in 1:maxiter
            old_act = copy(act)
            use_curb = old_act in seen
            push!(seen, copy(old_act))
            @inbounds for r_idx in 1:m
                if old_act[r_idx]
                    M_sys[r_idx, :] .= @view M_fl[r_idx, :]
                    b_sys[r_idx] = b_fl[r_idx]
                else
                    M_sys[r_idx, :] .= @view M_rule[r_idx, :]
                    b_sys[r_idx] = b_rule[r_idx]
                end
            end
            res_it = _policy_projection(M_sys, b_sys; method=:auto)
            nu = res_it.nu
            z_cf = [zb[k] + Tz[k] * nu for k in eachindex(Tz)]
            r_uncon = M_rule * nu + b_rule

            new_act = fill(false, m)
            @inbounds for r_idx in 1:m
                can_bind[r_idx] || continue
                k = row_inst[r_idx]
                h = row_h[r_idx]
                bnd = row_bound[r_idx]
                tol_c = T(1e-11) * max(one(T), abs(bnd))
                if old_act[r_idx]
                    z_notional = z_cf[k][h] - r_uncon[r_idx] / row_diag[r_idx]
                    new_act[r_idx] = z_notional < bnd - tol_c
                else
                    new_act[r_idx] = z_cf[k][h] < bnd - tol_c
                end
            end
            if use_curb
                for nf in floors
                    rows, _ = row_map[nf.inst_idx]
                    sub_new = new_act[rows]
                    sub_old = old_act[rows]
                    _cf_curb_retrench!(sub_new, sub_old)
                    new_act[rows] .= sub_new
                end
            end
            if new_act == old_act
                act = new_act
                converged = true
                break
            end
            act = new_act
        end
        if converged
            @inbounds for r_idx in 1:m
                if act[r_idx]
                    M_sys[r_idx, :] .= @view M_fl[r_idx, :]
                    b_sys[r_idx] = b_fl[r_idx]
                else
                    M_sys[r_idx, :] .= @view M_rule[r_idx, :]
                    b_sys[r_idx] = b_rule[r_idx]
                end
            end
            err_p = M_sys * nu + b_sys
            return (nu=nu, error_path=err_p,
                    rel_residual=_pp_rel_residual(err_p, b_sys),
                    rank=n_s, deficient=false, method_used=:lcp)
        end
    end

    # Thin-menu / ridge / non-converged LCP fallback: strictly convex floor QP
    res0 = _policy_projection(M_rule, b_rule; W=W, method=(method === :exact ? :ls : method),
                              ridge=ridge, ridge_weights=ridge_weights)
    C_w = W === nothing ? nothing : _pp_weight_factor(W)
    A_base = C_w === nothing ? M_rule : C_w * M_rule
    b_base = C_w === nothing ? b_rule : C_w * b_rule
    if T(ridge) > zero(T)
        C_r = _pp_ridge_factor(T, n_s, ridge_weights)
        A_qp = vcat(A_base, sqrt(T(ridge)) .* C_r)
        b_qp = vcat(b_base, zeros(T, size(C_r, 1)))
    else
        A_qp = A_base
        b_qp = b_base
    end
    qp = _cf_solve_floor_qp(A_qp, b_qp, nothing, Tz, zb, floors, res0.nu)
    err_p = M_rule * qp.nu + b_rule
    return (nu=qp.nu, error_path=err_p,
            rel_residual=_pp_rel_residual(err_p, b_rule),
            rank=res0.rank, deficient=res0.deficient, method_used=:floor_qp)
end

"""
    lucas_wedge_decomposition(base::BaselinePath, ce::PolicyCausalEffects,
                              rule::PolicyRule; floor=nothing, method=:auto,
                              rule_weights=nothing, ridge=0.0,
                              ridge_weights=nothing) -> LucasWedgeDecomposition

Decompose a policy-rule counterfactual into the Sims & Zha (1998) / Bernanke,
Gertler & Watson (1997) unanticipated-shock path (`mode=:surprise`) and the
McKay & Wolf (2023) rational-expectations anticipation wedge
`x_wedge = x_news - x_surprise` (so `x_news == x_surprise + x_wedge` holds
identically).

# Keyword Arguments
- `floor`: optional Hebden–Winkler sequence-space lower-bound floor (`Real` scalar or length-`H` vector, e.g. `0.0` for a ZLB/ELB) enforced via active-set LCP (`nothing` when unconstrained).
- `method`: algorithm or solver selector symbol.
- `ridge`: non-negative McKay–Wolf (2023) ridge penalty scalar `λ_ν >= 0` stabilizing ill-conditioned policy-shock projections.
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `rule_weights`: optional horizon/equation weighting vector or PSD matrix `W_rule` for over-identified policy-rule matching.
"""
function lucas_wedge_decomposition(base::BaselinePath{T}, ce::PolicyCausalEffects{T},
                                   rule::PolicyRule{T};
                                   floor=nothing,
                                   method::Symbol=:auto,
                                   rule_weights=nothing,
                                   ridge::Real=0.0,
                                   ridge_weights=nothing) where {T<:AbstractFloat}
    pc_news = _suppress_warnings() do
        counterfactual_rule(base, ce, rule; mode=:news, floor=floor, method=method,
                            rule_weights=rule_weights, ridge=ridge,
                            ridge_weights=ridge_weights, draws=:off)
    end
    pc_surp = _suppress_warnings() do
        counterfactual_rule(base, ce, rule; mode=:surprise, floor=floor,
                            method=(method === :exact ? :auto : method),
                            rule_weights=rule_weights, ridge=ridge,
                            ridge_weights=ridge_weights, draws=:off)
    end
    x_wedge = [pc_news.x_cf[i] - pc_surp.x_cf[i] for i in eachindex(ce.outcomes)]
    z_wedge = [pc_news.z_cf[k] - pc_surp.z_cf[k] for k in eachindex(ce.instruments)]
    shares = Vector{T}(undef, length(ce.outcomes))
    @inbounds for i in eachindex(ce.outcomes)
        nw = norm(x_wedge[i])
        ndiff = norm(pc_news.x_cf[i] - pc_news.x_base[i])
        shares[i] = ndiff <= sqrt(eps(T)) ? zero(T) : T(nw / ndiff)
    end
    return LucasWedgeDecomposition{T}(
        copy(ce.outcomes), copy(ce.instruments),
        pc_news.x_base, pc_news.z_base,
        pc_news.x_cf, pc_news.z_cf,
        pc_surp.x_cf, pc_surp.z_cf,
        x_wedge, z_wedge,
        pc_news.nu, pc_surp.nu,
        shares, rule.name, ce.H)
end
