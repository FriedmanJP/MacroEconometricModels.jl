# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — historical-evolution and conditional-forecast
# counterfactuals via forecast revisions (CF-18, #398)
#
# CMW (2025) App. A.2(ii)-A.3: the per-date input is the forecast REVISION
# (E_t − E_{t−1})[y_{t+h}] — what date-t news implied — re-solved under the
# alternative policy and rolled forward:  path ← [path[2:end]; 0] + d̃_t.
# This reconstructs the counterfactual without ever identifying individual
# structural shocks; only forecast revisions are needed (this is where
# invertibility / forecast-sufficiency earns its keep). Raw forecasts would
# DOUBLE-COUNT — only revisions enter the per-date solve (CMW subtlety #9);
# the end-to-end linear oracle in the tests catches any violation.

# H-step point forecast path from the last p rows of `hist` under coefficient
# matrix B ((1+np)×n, row 1 = intercept).
function _var_forecast_path(B::AbstractMatrix{T}, hist::AbstractMatrix{T},
                            p::Int, H::Int) where {T<:AbstractFloat}
    n = size(B, 2)
    A = extract_ar_coefficients(Matrix{T}(B), n, p)
    c = Vector{T}(B[1, :])
    buf = Matrix{T}(undef, p + H, n)
    buf[1:p, :] = hist[end-p+1:end, :]
    for h in 1:H
        y = copy(c)
        for l in 1:p
            y .+= A[l] * @view(buf[p+h-l, :])
        end
        buf[p+h, :] = y
    end
    return buf[p+1:end, :]
end

# Forecast-revision matrix at origin t (rows r = 1…H, columns = variables):
# row 1 = y_t − ŷ_{t|t−1} (the period-t innovation content), row r ≥ 2 =
# ŷ_{t+r−1|t} − ŷ_{t+r−1|t−1}. The t−1 forecast is advanced one period so
# horizons refer to the same calendar dates (the classic off-by-one).
# Deterministic components cancel by construction (tested on a trended AR(1)).
function _forecast_revisions(B::AbstractMatrix{T}, data::AbstractMatrix{T},
                             t::Int, p::Int, H::Int) where {T<:AbstractFloat}
    t > p || throw(ArgumentError(
        "forecast revisions need t > p (origin t = $t, lags p = $p)"))
    f_prev = _var_forecast_path(B, @view(data[1:t-1, :]), p, H)   # ŷ_{t-1+r|t-1}
    d = Matrix{T}(undef, H, size(data, 2))
    d[1, :] = data[t, :] - f_prev[1, :]
    if H > 1
        f_now = _var_forecast_path(B, @view(data[1:t, :]), p, H - 1)  # ŷ_{t+h|t}
        for r in 2:H
            d[r, :] = f_now[r-1, :] - f_prev[r, :]
        end
    end
    return d
end

_cf18_point_B(m::VARModel) = m.B
_cf18_point_B(post::BVARPosterior) = dropdims(mean(post.B_draws, dims=1), dims=1)
_cf18_p(m::VARModel) = m.p
_cf18_p(post::BVARPosterior) = post.p
_cf18_varnames(m::VARModel) = m.varnames
_cf18_varnames(post::BVARPosterior) = post.varnames

function _var_unconditional_mean(B::AbstractMatrix{T}, p::Int) where {T<:AbstractFloat}
    n = size(B, 2)
    A = extract_ar_coefficients(Matrix{T}(B), n, p)
    c = Vector{T}(B[1, :])
    all(iszero, c) && return zeros(T, n)
    A_sum = zeros(T, n, n)
    for l in 1:p
        A_sum .+= A[l]
    end
    I_minus_A = Matrix{T}(I, n, n) - A_sum
    kappa = try
        cond(I_minus_A, 1)
    catch
        T(Inf)
    end
    if isfinite(kappa) && kappa <= T(1e8)
        F = lu(I_minus_A; check=false)
        issuccess(F) && return Vector{T}(F \ c)
    end
    return zeros(T, n)
end

function _cf18_extract_data_and_dates(::Type{T}, data, t_range::Union{Nothing,AbstractUnitRange{Int}},
                                      dates) where {T<:AbstractFloat}
    if data isa TimeSeriesData
        dat = Matrix{T}(data.data)
        vn_ts = String.(data.varnames)
        auto_dts = if dates !== nothing
            String[string(d) for d in dates]
        elseif t_range !== nothing && !isempty(data.dates)
            last(t_range) <= length(data.dates) || throw(ArgumentError(
                "t_range exceeds TimeSeriesData length $(length(data.dates))"))
            String[string(data.dates[t]) for t in t_range]
        elseif t_range !== nothing
            String[string("t", t) for t in t_range]
        else
            String[]
        end
        return dat, auto_dts, vn_ts
    elseif data isa AbstractMatrix{<:Real}
        dat = Matrix{T}(data)
        dts = if dates !== nothing
            String[string(d) for d in dates]
        elseif t_range !== nothing
            String[string("t", t) for t in t_range]
        else
            String[]
        end
        return dat, dts, nothing
    else
        throw(ArgumentError(
            "data: expected AbstractMatrix{<:Real} or TimeSeriesData, got $(typeof(data))"))
    end
end

function _cf18_resolve_targets(::Type{T}, targets, out_syms::Vector{Symbol},
                               out_idx::Vector{Int}, mu_var::Vector{T}) where {T<:AbstractFloat}
    targets === nothing && return T[mu_var[j] for j in out_idx]
    if targets isa AbstractVector{<:Pair}
        tmap = Dict{Symbol,T}(Symbol(first(p)) => T(last(p)) for p in targets)
        return T[get(tmap, s, mu_var[out_idx[i]]) for (i, s) in enumerate(out_syms)]
    elseif targets isa AbstractVector{<:Real}
        length(targets) == length(out_syms) || throw(ArgumentError(
            "targets: expected length $(length(out_syms)), got $(length(targets))"))
        return Vector{T}(targets)
    else
        throw(ArgumentError("targets: expected nothing, Vector{<:Real}, or Vector{<:Pair}"))
    end
end

# Residual bootstrap of VAR coefficient matrix B ((1+np) × n) using a pre-drawn local RNG.
function _cf18_bootstrap_var_B(m::VARModel{T}, dat::Matrix{T}, local_rng::AbstractRNG;
                               dof_adjust::Bool=true,
                               U_pool::Union{Nothing,Matrix{T}}=nothing) where {T<:AbstractFloat}
    T_obs, n = size(dat)
    p = m.p
    T_eff = T_obs - p
    T_eff > n * p + 1 || return Matrix{T}(m.B)
    A = extract_ar_coefficients(m.B, n, p)
    c = Vector{T}(m.B[1, :])
    U_cent = if U_pool !== nothing
        U_pool
    else
        U = size(m.U, 1) > 0 ? m.U : begin
            Y_dep, X_reg = construct_var_matrices(dat, p)
            Y_dep - X_reg * m.B
        end
        all(iszero, U) && return Matrix{T}(m.B)
        k_eq = size(m.B, 1)
        _bootstrap_residual_pool(U, k_eq; center=true, dof_adjust=dof_adjust)
    end
    n_u = size(U_cent, 1)
    n_u == 0 && return Matrix{T}(m.B)
    all(iszero, U_cent) && return Matrix{T}(m.B)
    Y_sim = Matrix{T}(undef, T_obs, n)
    Y_sim[1:p, :] .= @view dat[1:p, :]
    buf = Vector{T}(undef, n)
    for t in (p + 1):T_obs
        copyto!(buf, c)
        for l in 1:p
            mul!(buf, A[l], @view(Y_sim[t - l, :]), one(T), one(T))
        end
        idx = rand(local_rng, 1:n_u)
        @inbounds for j in 1:n
            Y_sim[t, j] = buf[j] + U_cent[idx, j]
        end
    end
    Y_b, X_b = construct_var_matrices(Y_sim, p)
    F = qr(X_b, ColumnNorm())
    return Matrix{T}(F \ Y_b)
end

# Build the revision BaselinePath (+ the carry-over forecast for add-back) for explicit B.
function _revision_baseline_B(B::AbstractMatrix{T}, vn::Vector{String}, p::Int,
                              data::AbstractMatrix{T}, t::Int, H::Int,
                              out_pairs, ins_pairs, label::String) where {T<:AbstractFloat}
    d = _forecast_revisions(B, data, t, p, H)
    out_syms = Symbol[first(q) for q in out_pairs]
    out_idx = Int[_cf_resolve(last(q), vn, "variable") for q in out_pairs]
    ins_syms = Symbol[first(q) for q in ins_pairs]
    ins_idx = Int[_cf_resolve(last(q), vn, "variable") for q in ins_pairs]
    base = BaselinePath{T}(out_syms, ins_syms,
                           [Vector{T}(d[:, j]) for j in out_idx],
                           [Vector{T}(d[:, j]) for j in ins_idx],
                           nothing, nothing, H, label)
    carry = _var_forecast_path(B, @view(data[1:t-1, :]), p, H)
    return base, carry, out_idx, ins_idx
end

function _revision_baseline(m, data::AbstractMatrix{T}, t::Int, H::Int,
                            outcomes, instruments, label::String) where {T<:AbstractFloat}
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    return _revision_baseline_B(Matrix{T}(_cf18_point_B(m)), _cf18_varnames(m),
                                _cf18_p(m), data, t, H, out_pairs, ins_pairs, label)
end

_cf18_solve(base, ce, policy::PolicyRule; draws, z_wedge, mode=:news, floor=nothing,
            ridge=0.0, ridge_weights=nothing, rule_weights=nothing) =
    counterfactual_rule(base, ce, policy; draws=draws, mode=mode, floor=floor,
                        ridge=ridge, ridge_weights=ridge_weights,
                        rule_weights=rule_weights)
_cf18_solve(base, ce, policy::PolicyLoss; draws, z_wedge, mode=:news, floor=nothing,
            ridge=0.0, ridge_weights=nothing, rule_weights=nothing) =
    optimal_policy(base, ce, policy; draws=draws, z_wedge=z_wedge, mode=mode,
                   floor=floor, ridge=ridge, ridge_weights=ridge_weights)

"""
    counterfactual_forecast(m, data_through_tstar, ce, policy;
                            outcomes, instruments=[], H=ce.H,
                            wedge_init=nothing, draws=:auto,
                            add_back=:forecast) -> PolicyCounterfactual

Conditional-forecast counterfactual at one decision date `t*` (the last row
of `data_through_tstar`): the date-`t*` forecast **revision** is re-solved
under `policy` (a `PolicyRule` via [`counterfactual_rule`](@ref), a
`PolicyLoss` via [`optimal_policy`](@ref)) and, with `add_back = :forecast`,
added back onto the pre-existing trajectory `E_{t*−1}[y]` — CMW's
`E_{t*}[ỹ] = Θ̃·ε_{t*} + ỹ*`. `add_back = :none` returns the pure revision
response. `m` is a `VARModel` or `BVARPosterior` (posterior mean
coefficients; CMW condition on the full-sample estimate and vary only the
conditioning data). `wedge_init` supplies a smoothing-penalty `z_wedge`
vector set (losses only).

# Keyword Arguments
- `outcomes::AbstractVector{<:Pair}`: mapping from outcome symbols to data columns (`Symbol => Int` or `Symbol => String`).
- `instruments::AbstractVector{<:Pair}=Pair{Symbol,Int}[]`: optional mapping from policy instrument symbols to data columns.
- `H::Int=ce.H`: forecast horizon (must match `ce.H`).
- `wedge_init::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing`: optional initial smoothing-penalty wedge passed to `optimal_policy`.
- `draws::Symbol=:auto`: uncertainty propagation mode (`:auto`, `:on`, or `:off`).
- `add_back::Symbol=:forecast`: whether to add the revision back onto the pre-existing forecast (`:forecast`) or return the pure revision (`:none`).
- `floor`: optional Hebden–Winkler sequence-space lower-bound floor (`Real` scalar or length-`H` vector, e.g. `0.0` for a ZLB/ELB) enforced via active-set LCP (`nothing` when unconstrained).
- `mode`: expectation regime (`:news` for anticipated McKay–Wolf sequence-space policy news, or `:surprise` for Sims–Zha sequential unanticipated shocks).
- `ridge`: non-negative McKay–Wolf (2023) ridge penalty scalar `λ_ν >= 0` stabilizing ill-conditioned policy-shock projections.
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `rule_weights`: optional horizon/equation weighting vector or PSD matrix `W_rule` for over-identified policy-rule matching.
- `targets`: optional subset of target variable names or indices included in the counterfactual evaluation.
"""
function counterfactual_forecast(m::Union{VARModel{T},BVARPosterior{T}},
                                 data_through_tstar::Union{AbstractMatrix{<:Real},TimeSeriesData},
                                 ce::PolicyCausalEffects{T},
                                 policy::Union{PolicyRule{T},PolicyLoss{T}};
                                 outcomes::AbstractVector,
                                 instruments::AbstractVector=Pair{Symbol,Int}[],
                                 H::Int=ce.H,
                                 wedge_init::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing,
                                 targets=nothing,
                                 mode::Symbol=:news,
                                 floor=nothing,
                                 ridge::Real=0.0,
                                 ridge_weights=nothing,
                                 rule_weights=nothing,
                                 draws::Symbol=:auto,
                                 add_back::Symbol=:forecast) where {T<:AbstractFloat}
    add_back in (:forecast, :none) || throw(ArgumentError(
        "add_back: expected :forecast or :none, got :$add_back"))
    H == ce.H || throw(ArgumentError(
        "H = $H must equal the container H = $(ce.H)"))
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    data, _, _ = _cf18_extract_data_and_dates(T, data_through_tstar, nothing, nothing)
    t = size(data, 1)
    B_pt = Matrix{T}(_cf18_point_B(m))
    p = _cf18_p(m)
    vn = _cf18_varnames(m)
    base, carry, out_idx, ins_idx = _revision_baseline_B(B_pt, vn, p, data, t, H,
                                                         out_pairs, ins_pairs,
                                                         "forecast revision @t*=$t")
    if add_back == :none
        return _cf18_solve(base, ce, policy; draws=draws,
                           z_wedge=(policy isa PolicyLoss ? wedge_init : nothing),
                           mode=mode, floor=floor, ridge=ridge,
                           ridge_weights=ridge_weights, rule_weights=rule_weights)
    end

    shift_x = [Vector{T}(carry[:, j]) for j in out_idx]
    shift_z = [Vector{T}(carry[:, j]) for j in ins_idx]

    # When `policy isa PolicyLoss` with smoothing penalty (`W_z` / `wedge_init`)
    # or `floor !== nothing`, evaluate the quadratic loss on total outcome gaps
    # (carry_x - targets + d_x) and instrument levels (carry_z + d_z) so steady-state
    # instrument levels cancel cleanly against `wedge_init` without compounding.
    use_total_loss = policy isa PolicyLoss && (policy.W_z !== nothing || wedge_init !== nothing || floor !== nothing)
    if use_total_loss
        mu_var = _var_unconditional_mean(B_pt, p)
        mu_x = _cf18_resolve_targets(T, targets, base.outcomes, out_idx, mu_var)
        base_tot = BaselinePath{T}(base.outcomes, base.instruments,
                                   [(shift_x[i] .- mu_x[i]) + base.x[i] for i in eachindex(shift_x)],
                                   [shift_z[k] + base.z[k] for k in eachindex(shift_z)],
                                   nothing, nothing, H, base.label)
        pc = _cf18_solve(base_tot, ce, policy; draws=draws, z_wedge=wedge_init,
                         mode=mode, floor=floor, ridge=ridge,
                         ridge_weights=ridge_weights, rule_weights=rule_weights)
        xb = [pc.x_base[i] .+ mu_x[i] for i in eachindex(shift_x)]
        x_cf = [pc.x_cf[i] .+ mu_x[i] for i in eachindex(shift_x)]
        xbands = pc.x_bands === nothing ? nothing :
                 [pc.x_bands[i] .+ mu_x[i] for i in eachindex(shift_x)]
        return PolicyCounterfactual{T}(pc.outcomes, pc.instruments, xb, pc.z_base, x_cf, pc.z_cf,
                                       xbands, pc.z_bands, pc.nu, pc.shock_labels,
                                       pc.error_path, pc.rel_residual, pc.rel_residual_bands,
                                       pc.spanned, pc.rule_name, pc.H, pc.quantile_levels,
                                       pc.n_draws_used, pc.n_draws_failed,
                                       pc.loss_base, pc.loss_cf, pc.foc_norm)
    end

    # For PolicyRule with a level floor under add_back=:forecast, shift the floor into revision space
    floor_rev = if floor !== nothing && policy isa PolicyRule
        fls = _cf_normalize_floors(T, base.instruments, H, floor)
        Pair{Symbol,Vector{T}}[nf.instrument => (nf.bound - shift_z[nf.inst_idx]) for nf in fls]
    else
        floor
    end

    pc = _cf18_solve(base, ce, policy; draws=draws,
                     z_wedge=(policy isa PolicyLoss ? wedge_init : nothing),
                     mode=mode, floor=floor_rev, ridge=ridge,
                     ridge_weights=ridge_weights, rule_weights=rule_weights)

    xb = [pc.x_base[i] + shift_x[i] for i in eachindex(shift_x)]
    zb = [pc.z_base[k] + shift_z[k] for k in eachindex(shift_z)]
    x_cf = [pc.x_cf[i] + shift_x[i] for i in eachindex(shift_x)]
    z_cf = [pc.z_cf[k] + shift_z[k] for k in eachindex(shift_z)]
    xbands = pc.x_bands === nothing ? nothing :
             [pc.x_bands[i] .+ shift_x[i] for i in eachindex(shift_x)]
    zbands = pc.z_bands === nothing ? nothing :
             [pc.z_bands[k] .+ shift_z[k] for k in eachindex(shift_z)]
    PolicyCounterfactual{T}(pc.outcomes, pc.instruments, xb, zb, x_cf, z_cf,
                            xbands, zbands, pc.nu, pc.shock_labels,
                            pc.error_path, pc.rel_residual, pc.rel_residual_bands,
                            pc.spanned, pc.rule_name, pc.H, pc.quantile_levels,
                            pc.n_draws_used, pc.n_draws_failed,
                            pc.loss_base, pc.loss_cf, pc.foc_norm)
end

counterfactual_forecast(m::VARModel, ce::PolicyCausalEffects, policy::Union{PolicyRule,PolicyLoss}; kwargs...) =
    counterfactual_forecast(m, m.Y, ce, policy; kwargs...)
counterfactual_forecast(post::BVARPosterior, ce::PolicyCausalEffects, policy::Union{PolicyRule,PolicyLoss}; kwargs...) =
    counterfactual_forecast(post, post.data, ce, policy; kwargs...)

# One pass of the historical-evolution recursion for a fixed (B_use, ce_use) pair.
# Top-level helper (zero closure captures / zero Core.Box sharing across _parallel_for threads).
function _cf18_run_single_history(B_use::AbstractMatrix{T},
                                  ce_use::PolicyCausalEffects{T},
                                  dat::Matrix{T},
                                  t_range::AbstractUnitRange{Int},
                                  p::Int,
                                  H::Int,
                                  vn::Vector{String},
                                  out_pairs,
                                  ins_pairs,
                                  out_syms::Vector{Symbol},
                                  out_idx::Vector{Int},
                                  ins_idx::Vector{Int},
                                  policy::Union{PolicyRule{T},PolicyLoss{T}},
                                  wedge_builder,
                                  targets,
                                  floor,
                                  ridge::Real,
                                  ridge_weights,
                                  rule_weights,
                                  use_total_loss::Bool;
                                  record::Bool=false) where {T<:AbstractFloat}
    n_d = length(t_range)
    n_x = length(ce_use.outcomes)
    n_v = n_x + length(ce_use.instruments)
    n_s = n_shocks(ce_use)
    rolled_raw = zeros(T, H, n_v)
    rolled_cf = zeros(T, H, n_v)
    cf_out = Matrix{T}(undef, n_d, n_v)
    realized_out = Matrix{T}(undef, n_d, n_v)
    nus_out = record ? Matrix{T}(undef, n_s, n_d) : Matrix{T}(undef, 0, 0)
    rrs_out = record ? Vector{T}(undef, n_d) : T[]
    # Initialize z_lag from the actual pre-window realized instrument level
    # dat[first(t_range) - 1, ins_idx[1]] (equals 0 when pre-window state is 0).
    z_lag = (wedge_builder !== nothing && !isempty(ins_idx)) ?
            dat[first(t_range) - 1, ins_idx[1]] : zero(T)
    mu_var = use_total_loss ? _var_unconditional_mean(B_use, p) : T[]
    mu_x = use_total_loss ? _cf18_resolve_targets(T, targets, out_syms, out_idx, mu_var) : T[]
    all_idx = vcat(out_idx, ins_idx)

    for (j, t) in enumerate(t_range)
        base, carry, _, _ = _revision_baseline_B(B_use, vn, p, dat, t, H, out_pairs,
                                                 ins_pairs, "revision @t=$t")
        # Advance pre-date-t accumulators onto date-t's calendar BEFORE solving
        for M_acc in (rolled_raw, rolled_cf)
            M_acc[1:end-1, :] = M_acc[2:end, :]
            M_acc[end, :] .= zero(T)
        end

        # Counterfactual pre-date-t carry-over forecast trajectory in levels
        carry_cf_x = [Vector{T}(carry[:, out_idx[i]]) - rolled_raw[:, i] + rolled_cf[:, i]
                      for i in eachindex(out_idx)]
        carry_cf_z = [Vector{T}(carry[:, ins_idx[k]]) - rolled_raw[:, n_x + k] + rolled_cf[:, n_x + k]
                      for k in eachindex(ins_idx)]

        zw = wedge_builder === nothing ? nothing : [Vector{T}(wedge_builder(z_lag))]

        local nu_t::Vector{T}
        local rr_t::T
        local x_rev_cf::Vector{Vector{T}}
        local z_rev_cf::Vector{Vector{T}}
        if use_total_loss
            # Solve smoothing / floor loss on total counterfactual outcome gaps &
            # instrument levels so z_lag matches instrument units without drift.
            base_tot = BaselinePath{T}(base.outcomes, base.instruments,
                                       [(carry_cf_x[i] .- mu_x[i]) + base.x[i] for i in eachindex(out_idx)],
                                       [carry_cf_z[k] + base.z[k] for k in eachindex(ins_idx)],
                                       nothing, nothing, H, base.label)
            pc_tot = _suppress_warnings() do
                _cf18_solve(base_tot, ce_use, policy; draws=:off, z_wedge=zw,
                            mode=:news, floor=floor, ridge=ridge,
                            ridge_weights=ridge_weights, rule_weights=rule_weights)
            end
            nu_t = pc_tot.nu
            rr_t = pc_tot.rel_residual
            x_rev_cf = [base.x[i] + ce_use.Theta_x[i] * nu_t for i in eachindex(ce_use.outcomes)]
            z_rev_cf = [base.z[k] + ce_use.Theta_z[k] * nu_t for k in eachindex(ce_use.instruments)]
        else
            floor_rev = if floor !== nothing
                fls = _cf_normalize_floors(T, ce_use.instruments, H, floor)
                Pair{Symbol,Vector{T}}[nf.instrument => (nf.bound - carry_cf_z[nf.inst_idx]) for nf in fls]
            else
                nothing
            end
            pc = _suppress_warnings() do
                _cf18_solve(base, ce_use, policy; draws=:off, z_wedge=zw,
                            mode=:news, floor=floor_rev, ridge=ridge,
                            ridge_weights=ridge_weights, rule_weights=rule_weights)
            end
            nu_t = pc.nu
            rr_t = pc.rel_residual
            x_rev_cf = pc.x_cf
            z_rev_cf = pc.z_cf
        end

        for i in eachindex(ce_use.outcomes)
            rolled_raw[:, i] .+= base.x[i]
            rolled_cf[:, i] .+= x_rev_cf[i]
        end
        for k in eachindex(ce_use.instruments)
            rolled_raw[:, n_x + k] .+= base.z[k]
            rolled_cf[:, n_x + k] .+= z_rev_cf[k]
        end
        for (v, col) in enumerate(all_idx)
            realized_out[j, v] = dat[t, col]
            cf_out[j, v] = dat[t, col] - rolled_raw[1, v] + rolled_cf[1, v]
        end
        if record
            nus_out[:, j] = nu_t
            rrs_out[j] = rr_t
        end
        if wedge_builder !== nothing
            z_lag = cf_out[j, n_x + 1]
        end
    end
    return realized_out, cf_out, nus_out, rrs_out
end

"""
    counterfactual_history(m, data, t_range, ce, policy;
                           outcomes, instruments=[], H=ce.H, dates=nothing,
                           wedge_builder=nothing, draws=:auto,
                           quantiles=(0.16, 0.5, 0.84)) -> CounterfactualHistory

Historical-evolution counterfactual (CMW `get_historical_evol.m`): had
`policy` been in place from `first(t_range)` through `last(t_range)`, what
path would the mapped variables have followed? Per date `t ∈ t_range`: the
forecast revision is computed from the full-sample coefficients, re-solved
under the policy, and rolled forward (`path ← [path[2:end]; 0] + d̃_t`) for
BOTH the raw and the counterfactual revisions; the counterfactual level is
`data_t − rolled_raw₁ + rolled_cf₁`. When the policy equals the
data-generating rule the two rolls coincide and the counterfactual IS the
realized data.

- `t_range` holds integer row indices into `data` (each must exceed the lag
  order); `dates` are optional display labels.
- `wedge_builder`: for smoothing-penalty losses, a closure
  `z_lag -> wedge_term::Vector` (e.g. built from [`smoothing_penalty`](@ref))
  — the per-date `z_lag` is threaded automatically as the PREVIOUS date's
  counterfactual instrument level from the rolled path, never realized data.
  (Deviation from the issue's `wedge_init=:auto` literal: a builder closure
  is required because λ/β cannot be recovered from a general `W_z`.)
- `draws = :auto`: with a draws-bearing `ce`, each container draw is held
  fixed across the whole window (paired accumulation) and quantile bands on
  the counterfactual levels are reported; failed draws are dropped whole and
  counted. Window length must not exceed `H − 1` (the roll would truncate).

ZLB-era wedge adjustments are a documentation-level pattern: use
`wedge_builder` and per-date rule wedges rather than any special-casing.

# Keyword Arguments
- `outcomes::AbstractVector{<:Pair}`: mapping from outcome symbols to data columns.
- `instruments::AbstractVector{<:Pair}=Pair{Symbol,Int}[]`: optional mapping from policy instrument symbols to data columns.
- `H::Int=ce.H`: forecast horizon (must match `ce.H`, with `length(t_range) <= H - 1`).
- `dates::Union{Nothing,AbstractVector{<:AbstractString}}=nothing`: optional display date labels corresponding to `t_range`.
- `wedge_builder::Union{Nothing,Function}=nothing`: closure `z_lag -> wedge_term::Vector` threading lagged counterfactual instrument levels for smoothing-penalty losses.
- `draws::Symbol=:auto`: uncertainty propagation mode (`:auto`, `:on`, or `:off`).
- `quantiles::Union{Tuple,AbstractVector}=(0.16, 0.5, 0.84)`: quantile levels computed across counterfactual path draws.
- `floor`: optional Hebden–Winkler sequence-space lower-bound floor (`Real` scalar or length-`H` vector, e.g. `0.0` for a ZLB/ELB) enforced via active-set LCP (`nothing` when unconstrained).
- `mode`: expectation regime (`:news` for anticipated McKay–Wolf sequence-space policy news, or `:surprise` for Sims–Zha sequential unanticipated shocks).
- `ridge`: non-negative McKay–Wolf (2023) ridge penalty scalar `λ_ν >= 0` stabilizing ill-conditioned policy-shock projections.
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `rng`: explicit `AbstractRNG` stream used for deterministic simulation or resampling.
- `rule_weights`: optional horizon/equation weighting vector or PSD matrix `W_rule` for over-identified policy-rule matching.
- `seed`: optional integer seed overriding `rng` via `_resolve_repro_rng` for deterministic execution.
- `targets`: optional subset of target variable names or indices included in the counterfactual evaluation.
- `var_boot`: number of residual-bootstrap draws used to construct frequentist `VARModel` historical counterfactual bands (`0` disables bands).
"""
function counterfactual_history(m::Union{VARModel{T},BVARPosterior{T}},
                                data::Union{AbstractMatrix{<:Real},TimeSeriesData},
                                t_range::AbstractUnitRange{Int},
                                ce::PolicyCausalEffects{T},
                                policy::Union{PolicyRule{T},PolicyLoss{T}};
                                outcomes::AbstractVector,
                                instruments::AbstractVector=Pair{Symbol,Int}[],
                                H::Int=ce.H,
                                dates::Union{Nothing,AbstractVector}=nothing,
                                wedge_builder::Union{Nothing,Function}=nothing,
                                targets=nothing,
                                mode::Symbol=:news,
                                floor=nothing,
                                ridge::Real=0.0,
                                ridge_weights=nothing,
                                rule_weights=nothing,
                                draws::Symbol=:auto,
                                var_boot::Int=0,
                                quantiles::Union{Tuple,AbstractVector}=(0.16, 0.5, 0.84),
                                seed::Union{Integer,Nothing}=nothing,
                                rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    H == ce.H || throw(ArgumentError(
        "H = $H must equal the container H = $(ce.H)"))
    var_boot >= 0 || throw(ArgumentError("var_boot: expected >= 0, got $var_boot"))
    n_d = length(t_range)
    n_d >= 1 || throw(ArgumentError("t_range: expected at least one date"))
    dat, dts, _ = _cf18_extract_data_and_dates(T, data, t_range, dates)
    last(t_range) <= size(dat, 1) || throw(ArgumentError(
        "t_range exceeds the data length $(size(dat, 1))"))
    p = _cf18_p(m)
    first(t_range) > p || throw(ArgumentError(
        "forecast revisions need t > p (origin t = $(first(t_range)), lags p = $p)"))
    n_d <= H - 1 || throw(ArgumentError(
        "window length $(n_d) exceeds H − 1 = $(H - 1): the revision roll would truncate — increase H"))
    length(dts) == n_d || throw(ArgumentError(
        "dates: expected $n_d labels, got $(length(dts))"))
    wedge_builder !== nothing && !(policy isa PolicyLoss) && throw(ArgumentError(
        "wedge_builder applies to PolicyLoss policies only"))
    (wedge_builder !== nothing && length(ce.instruments) != 1) && throw(ArgumentError(
        "wedge_builder threading requires exactly one instrument"))
    draws in (:auto, :on, :off) || throw(ArgumentError(
        "draws: expected :auto, :on or :off, got :$draws"))

    ce_eff = _cf_mode_transform(ce, mode)
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    vn = _cf18_varnames(m)
    out_syms = Symbol[first(q) for q in out_pairs]
    out_idx = Int[_cf_resolve(last(q), vn, "variable") for q in out_pairs]
    ins_syms = Symbol[first(q) for q in ins_pairs]
    ins_idx = Int[_cf_resolve(last(q), vn, "variable") for q in ins_pairs]
    _ = _cf_normalize_floors(T, ce_eff.instruments, H, floor)

    nd_ce = n_draws(ce_eff)
    nd_bvar = m isa BVARPosterior ? size(m.B_draws, 1) : 0
    nd_boot = (m isa VARModel && var_boot > 0) ? var_boot : 0
    has_any_draws = nd_ce > 0 || nd_bvar > 0 || nd_boot > 0
    use_draws = draws == :on || (draws == :auto && has_any_draws)
    use_draws && !has_any_draws && throw(ArgumentError(
        "draws = :on requires a draws-bearing container, a BVARPosterior, or var_boot > 0"))

    vars = vcat(ce_eff.outcomes, ce_eff.instruments)
    n_v = length(vars)
    n_x = length(ce_eff.outcomes)
    n_s = n_shocks(ce_eff)
    qlev = collect(T, quantiles)
    B_pt = Matrix{T}(_cf18_point_B(m))

    use_total_loss = policy isa PolicyLoss &&
                     (wedge_builder !== nothing || policy.W_z !== nothing || floor !== nothing)

    realized, cf, nus, rrs = _cf18_run_single_history(
        B_pt, ce_eff, dat, t_range, p, H, vn, out_pairs, ins_pairs,
        out_syms, out_idx, ins_idx, policy, wedge_builder, targets,
        floor, ridge, ridge_weights, rule_weights, use_total_loss; record=true)

    cf_bands = nothing
    n_used = 0
    n_failed = 0
    if use_draws
        nd_tot = nd_ce > 0 ? (nd_boot > 0 ? max(nd_ce, nd_boot) : nd_ce) :
                 (nd_bvar > 0 ? nd_bvar : nd_boot)
        # Pre-draw deterministic per-simulation seeds (1T == NT invariant)
        draw_seeds = rand(rng, UInt64, nd_tot)
        B_boot_draws = if nd_boot > 0
            Bs = Vector{Matrix{T}}(undef, nd_boot)
            b_seeds = rand(rng, UInt64, nd_boot)
            U_pool = if size(dat, 1) - p > size(dat, 2) * p + 1
                U_raw = size(m.U, 1) > 0 ? m.U : begin
                    Y_dep, X_reg = construct_var_matrices(dat, p)
                    Y_dep - X_reg * m.B
                end
                all(iszero, U_raw) ? Matrix{T}(undef, 0, size(dat, 2)) :
                    _bootstrap_residual_pool(U_raw, size(m.B, 1); center=true, dof_adjust=true)
            else
                Matrix{T}(undef, 0, size(dat, 2))
            end
            _parallel_for(nd_boot) do b
                Bs[b] = _cf18_bootstrap_var_B(m::VARModel{T}, dat, Random.Xoshiro(b_seeds[b]);
                                               U_pool=U_pool)
            end
            Bs
        else
            Matrix{T}[]
        end

        sims = Array{T,3}(undef, n_d, n_v, nd_tot)
        keep = fill(false, nd_tot)
        _parallel_for(nd_tot) do d
            local_rng = Random.Xoshiro(draw_seeds[d])
            d_ce = nd_ce == 0 ? 0 : (nd_ce == nd_tot ? d : rand(local_rng, 1:nd_ce))
            ce_d = d_ce == 0 ? ce_eff :
                   PolicyCausalEffects{T}(ce_eff.outcomes, ce_eff.instruments,
                                          [Matrix{T}(@view(ce_eff.Theta_x_draws[i][:, :, d_ce])) for i in eachindex(ce_eff.outcomes)],
                                          [Matrix{T}(@view(ce_eff.Theta_z_draws[k][:, :, d_ce])) for k in eachindex(ce_eff.instruments)],
                                          nothing, nothing, H, ce_eff.shock_labels, ce_eff.source)
            B_d = if nd_bvar > 0
                d_b = nd_bvar == nd_tot ? d : rand(local_rng, 1:nd_bvar)
                Matrix{T}(@view((m::BVARPosterior{T}).B_draws[d_b, :, :]))
            elseif nd_boot > 0
                d_b = nd_boot == nd_tot ? d : rand(local_rng, 1:nd_boot)
                B_boot_draws[d_b]
            else
                B_pt
            end
            try
                _, cf_d, _, _ = _cf18_run_single_history(
                    B_d, ce_d, dat, t_range, p, H, vn, out_pairs, ins_pairs,
                    out_syms, out_idx, ins_idx, policy, wedge_builder, targets,
                    floor, ridge, ridge_weights, rule_weights, use_total_loss; record=false)
                if all(isfinite, cf_d)
                    sims[:, :, d] = cf_d
                    keep[d] = true
                end
            catch
                keep[d] = false
            end
        end
        used = findall(keep)
        n_used = length(used)
        n_failed = nd_tot - n_used
        n_failed > 0 && @warn "counterfactual_history: $n_failed of $nd_tot draws failed and were dropped"
        if n_used > 0
            cf_bands = Array{T,3}(undef, n_d, n_v, length(qlev))
            for j in 1:n_d, v in 1:n_v, (qi, q) in enumerate(qlev)
                cf_bands[j, v, qi] = T(quantile(@view(sims[j, v, used]), q))
            end
        end
    end

    CounterfactualHistory{T}(dts, vars, realized, cf, cf_bands, nus, rrs,
                             policy.name, H, qlev, n_used, n_failed)
end

counterfactual_history(m::VARModel, t_range::AbstractUnitRange{Int},
                       ce::PolicyCausalEffects, policy::Union{PolicyRule,PolicyLoss}; kwargs...) =
    counterfactual_history(m, m.Y, t_range, ce, policy; kwargs...)

counterfactual_history(post::BVARPosterior, t_range::AbstractUnitRange{Int},
                       ce::PolicyCausalEffects, policy::Union{PolicyRule,PolicyLoss}; kwargs...) =
    counterfactual_history(post, post.data, t_range, ce, policy; kwargs...)
