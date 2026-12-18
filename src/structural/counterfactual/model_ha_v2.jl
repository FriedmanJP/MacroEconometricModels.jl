# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — native v2 multi-block / heterogeneous-agent SSJ
# adapters (`Economy`, `MultiBlockSteadyState`, `SSJEconomySolution`,
# `SSJImpulseResponse`, `HADSGESolution`, `OccBinIRF`) (#1120).

# Compute exact full-GE Th × Th sequence-space Jacobian ∂v / ∂ps from an
# `SSJEconomySolution` for any shock `ps` in `sol.shocks` and any DAG variable `v`.
function _ssj_ge_shock_jacobian(sol::SSJEconomySolution{T}, ps::Symbol, v::Symbol) where {T<:AbstractFloat}
    iz = findfirst(==(ps), sol.shocks)
    iz === nothing && throw(ArgumentError(
        "policy shock :$ps not found in SSJEconomySolution shocks $(sol.shocks)"))
    Th = sol.T_horizon
    z_cols = ((iz - 1) * Th + 1):(iz * Th)
    if v == ps
        return Matrix{T}(I, Th, Th)
    end
    ui = findfirst(==(v), sol.unknowns)
    if ui !== nothing
        u_rows = ((ui - 1) * Th + 1):(ui * Th)
        return Matrix{T}(@view sol.G_U[u_rows, z_cols])
    end
    acc = zeros(T, Th, Th)
    found = false
    J_vz = get(sol.total_J, (v, ps), nothing)
    if J_vz !== nothing
        acc .+= J_vz
        found = true
    end
    for (k, u) in enumerate(sol.unknowns)
        J_vu = get(sol.total_J, (v, u), nothing)
        if J_vu !== nothing
            u_rows = ((k - 1) * Th + 1):(k * Th)
            mul!(acc, J_vu, @view(sol.G_U[u_rows, z_cols]), one(T), one(T))
            found = true
        end
    end
    if !found
        avail = sort!(unique(vcat(sol.unknowns, sol.shocks, [first(k) for k in keys(sol.total_J)])))
        throw(ArgumentError(
            "variable :$v not found in SSJEconomySolution DAG variables $avail"))
    end
    return acc
end

# Evaluate open-loop per-block Jacobians across all blocks of a v2 `Economy` at `ss`.
function _v2_economy_block_jacobians(econ::Economy, ss::MultiBlockSteadyState,
                                     T_horizon::Int; dx::Real=1e-4)
    order = validate_block_dag(econ.blocks)
    n_blk = length(econ.blocks)
    jacs = Vector{Dict{Tuple{Symbol,Symbol},Matrix{Float64}}}(undef, n_blk)
    for idx in order
        blk = econ.blocks[idx]
        blk_ss = get(ss.block_states, block_name(blk), ss.aggregates)
        jacs[idx] = block_jacobian(blk, T_horizon;
                                   inputs=ss.aggregates, params=ss.params,
                                   ss=blk_ss, eps=Float64(dx))
    end
    return order, jacs
end

function _v2_default_rate_symbol(econ::Economy)
    for b in econ.blocks
        ports = block_ports(b)
        if b isa AbstractAgentBlock
            :r_b in ports.inputs && return :r_b
            :r in ports.inputs && return :r
            :R in ports.inputs && return :R
        end
    end
    for b in econ.blocks
        ports = block_ports(b)
        :r_b in ports.inputs && return :r_b
        :r in ports.inputs && return :r
        :i in ports.outputs && return :i
    end
    return :r
end

"""
    sequence_jacobian(sol::SSJEconomySolution, input::Symbol, output::Symbol) -> Matrix
    sequence_jacobian(econ::Economy, [ss::MultiBlockSteadyState,] input::Symbol, output::Symbol;
                      T_horizon=300, dx=1e-4) -> Matrix

Sequence-space Jacobian ``\\partial \\text{output}_t / \\partial \\text{input}_s``
on v2 heterogeneous-agent and multi-block economies (1-asset HANK, 2-asset HANK,
Krusell–Smith, Huggett, continuous-time HJB-KFE HA, Bewley Banks, Khan–Thomas,
and HANK-RI).

On an [`SSJEconomySolution`](@ref), returns the full general-equilibrium Jacobian
when `input in sol.shocks`, or the DAG / block Jacobian otherwise. On an
[`Economy`](@ref), evaluates the open-loop DAG Jacobian from `input` to `output`
at `ss` (computing `steady_state(econ)` automatically when `ss` is omitted).

# Keyword Arguments
- `T_horizon`: sequence-space truncation horizon `T` used when computing Jacobians or forecast sufficiency.
"""
function sequence_jacobian(sol::SSJEconomySolution{T}, input::Symbol, output::Symbol) where {T<:AbstractFloat}
    if input in sol.shocks
        return _ssj_ge_shock_jacobian(sol, input, output)
    end
    J_tot = get(sol.total_J, (output, input), nothing)
    J_tot !== nothing && return copy(J_tot)
    return sequence_jacobian(sol.economy, sol.steady_state, input, output;
                             T_horizon=sol.T_horizon)
end

function sequence_jacobian(econ::Economy, ss::MultiBlockSteadyState,
                           input::Symbol, output::Symbol;
                           T_horizon::Int=300, dx::Real=1e-4)
    T_horizon >= 1 || throw(ArgumentError("T_horizon: expected >= 1, got $T_horizon"))
    order, jacs = _v2_economy_block_jacobians(econ, ss, T_horizon; dx=dx)
    # Direct block lookup first, then feed-forward DAG chain rule from `input`
    total = Dict{Symbol,Matrix{Float64}}(input => Matrix{Float64}(I, T_horizon, T_horizon))
    input_seen = false
    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        input in ports.inputs && (input_seen = true)
        J_blk = jacs[idx]
        for out in ports.outputs
            acc = get(total, out, nothing)
            for inp in ports.inputs
                Jin = get(total, inp, nothing)
                Jin === nothing && continue
                Joi = get(J_blk, (out, inp), nothing)
                Joi === nothing && continue
                if acc === nothing
                    acc = Joi * Jin
                else
                    mul!(acc, Joi, Jin, 1.0, 1.0)
                end
            end
            acc !== nothing && (total[out] = acc)
        end
    end
    input_seen || throw(ArgumentError(
        "sequence_jacobian: input :$input is not an input port of any block in economy :$(econ.name)"))
    J_out = get(total, output, nothing)
    J_out === nothing && throw(ArgumentError(
        "sequence_jacobian: output :$output is not reachable from input :$input in economy :$(econ.name)"))
    return J_out
end

sequence_jacobian(econ::Economy, input::Symbol, output::Symbol;
                  T_horizon::Int=300, dx::Real=1e-4) =
    sequence_jacobian(econ, steady_state(econ), input, output; T_horizon=T_horizon, dx=dx)

# ---------------------------------------------------------------------------
# Full-GE Policy News Menus from SSJEconomySolution (explicit policy shock(s))
# ---------------------------------------------------------------------------

"""
    policy_causal_effects(sol::SSJEconomySolution, policy_shocks, outcomes, instruments=[];
                          H=min(sol.T_horizon, 100)) -> PolicyCausalEffects

Extract the exact full-GE sequence-space policy news menu (`source = :hank`,
`n_s = length(policy_shocks) * H`) from a solved v2 [`SSJEconomySolution`](@ref)
(1-asset HANK, 2-asset HANK, Krusell–Smith, CT HJB-KFE HA, or HANK-RI).
"""
function policy_causal_effects(sol::SSJEconomySolution{T}, policy_shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Symbol}[];
                               H::Int=min(sol.T_horizon, 100)) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    H <= sol.T_horizon || throw(ArgumentError(
        "H = $H exceeds SSJEconomySolution.T_horizon = $(sol.T_horizon); re-solve with SSJ(T_horizon >= $H)"))
    out_pairs = _cf_normalize_dsge_pairs(outcomes)
    ins_pairs = _cf_normalize_dsge_pairs(instruments)
    isempty(out_pairs) && throw(ArgumentError("outcomes: expected at least one outcome"))

    pol_syms, _ = _cf_resolve_dsge_shocks(policy_shocks, sol.shocks)
    out_syms = Symbol[first(p) for p in out_pairs]
    ins_syms = Symbol[first(p) for p in ins_pairs]

    n_pol = length(pol_syms)
    n_s = n_pol * H
    Theta_x = [Matrix{T}(undef, H, n_s) for _ in out_pairs]
    Theta_z = [Matrix{T}(undef, H, n_s) for _ in ins_pairs]

    for (q, ps) in enumerate(pol_syms)
        cols = ((q - 1) * H + 1):(q * H)
        for (i, p) in enumerate(out_pairs)
            J_full = _ssj_ge_shock_jacobian(sol, ps, last(p))
            Theta_x[i][:, cols] = @view J_full[1:H, 1:H]
        end
        for (k, p) in enumerate(ins_pairs)
            J_full = _ssj_ge_shock_jacobian(sol, ps, last(p))
            Theta_z[k][:, cols] = @view J_full[1:H, 1:H]
        end
    end

    labels = String[]
    for ps in pol_syms, s in 1:H
        push!(labels, s == 1 ? "$(ps) (s=0)" : "$(ps) news (s=$(s-1))")
    end
    return PolicyCausalEffects{T}(out_syms, ins_syms, Theta_x, Theta_z,
                                  nothing, nothing, H, labels, :hank)
end

policy_news_matrix(sol::SSJEconomySolution, policy_shocks, outcomes::AbstractVector,
                   instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_causal_effects(sol, policy_shocks, outcomes, instruments; kwargs...)

# ---------------------------------------------------------------------------
# Rate-Wedge Policy Causal Effects on v2 Economy / MultiBlockSteadyState
# (`rule_closure = :administered | :market`, works on 1-asset & 2-asset presets)
# ---------------------------------------------------------------------------

function policy_causal_effects(econ::Economy, ss::MultiBlockSteadyState;
                               outcomes::AbstractVector,
                               instruments::Union{Nothing,AbstractVector}=nothing,
                               H::Union{Nothing,Int}=nothing,
                               T_horizon::Union{Nothing,Int}=nothing,
                               rule_closure::Symbol=:administered,
                               closure::Union{Nothing,Symbol}=nothing,
                               dx::Real=1e-4)
    rc = closure === nothing ? rule_closure : closure
    rc in (:administered, :market) || throw(ArgumentError(
        "rule_closure: expected :administered or :market, got :$rc"))
    H_eff = H === nothing ? (T_horizon === nothing ? 50 : min(50, T_horizon)) : H
    Th_eff = T_horizon === nothing ? max(300, H_eff + 50) : T_horizon
    H_eff >= 1 || throw(ArgumentError("H: expected H >= 1, got $H_eff"))
    Th_eff >= H_eff || throw(ArgumentError("T_horizon = $Th_eff must be >= H = $H_eff"))
    if T_horizon === nothing && Th_eff < H_eff + 50
        @warn "T_horizon = $Th_eff < H + 50 = $(H_eff + 50): truncation-edge bias in news columns near H — increase T_horizon"
    end
    H = H_eff
    T_horizon = Th_eff
    rule_closure = rc

    def_rate = _v2_default_rate_symbol(econ)
    ins_in = instruments === nothing ? [Pair{Symbol,Symbol}(:rate, def_rate)] : instruments
    out_pairs = _cf_normalize_dsge_pairs(outcomes)
    ins_pairs = _cf_normalize_dsge_pairs(ins_in)
    isempty(out_pairs) && throw(ArgumentError("outcomes: expected at least one outcome"))
    length(ins_pairs) == 1 || throw(ArgumentError(
        "rate-wedge policy_causal_effects expects 1 policy rate instrument, got $(length(ins_pairs)); for multi-shock HANK menus, pass an explicit policy-shock SSJEconomySolution"))

    rate_var = last(ins_pairs[1])
    out_syms = Symbol[first(p) for p in out_pairs]
    ins_syms = Symbol[first(p) for p in ins_pairs]

    if rule_closure === :administered
        Theta_x = [Matrix{Float64}(sequence_jacobian(econ, ss, rate_var, last(p);
                                                     T_horizon=T_horizon, dx=dx)[1:H, 1:H])
                   for p in out_pairs]
        Theta_z = [Matrix{Float64}(I, H, H)]
        labels = [s == 1 ? "m (s=0)" : "m news (s=$(s-1))" for s in 1:H]
        return PolicyCausalEffects{Float64}(out_syms, ins_syms, Theta_x, Theta_z,
                                            nothing, nothing, H, labels, :hank)
    end

    # `rule_closure === :market`: full-GE rate-wedge perturbation (+m added to
    # household/agent blocks reading `rate_var`, cleared through H_U * dU = -H_m).
    ge = _econ_ge_defaults(econ)
    unknowns = ge.unknowns
    targets = ge.targets
    shocks = ge.shocks
    isempty(unknowns) && throw(ArgumentError(
        "economy :$(econ.name) has no GE unknowns declared for rule_closure = :market"))

    order, blk_jacs = _v2_economy_block_jacobians(econ, ss, T_horizon; dx=dx)
    asm = _assemble_ssj_from_block_jacs(econ, order, blk_jacs, T_horizon, unknowns, targets, shocks)

    # Forward-propagate additive wedge `+m` entering agent blocks that read `rate_var`
    d_m = Dict{Symbol,Matrix{Float64}}()
    IT = Matrix{Float64}(I, T_horizon, T_horizon)
    any_agent_rate = false
    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        J_blk = blk_jacs[idx]
        is_hh = blk isa AbstractAgentBlock && (rate_var in ports.inputs)
        is_hh && (any_agent_rate = true)
        for out in ports.outputs
            acc = zeros(Float64, T_horizon, T_horizon)
            nz = false
            if is_hh
                J_or = get(J_blk, (out, rate_var), nothing)
                if J_or !== nothing
                    acc .+= J_or
                    nz = true
                end
            end
            for inp in ports.inputs
                Jm_in = get(d_m, inp, nothing)
                Jm_in === nothing && continue
                J_oi = get(J_blk, (out, inp), nothing)
                J_oi === nothing && continue
                mul!(acc, J_oi, Jm_in, 1.0, 1.0)
                nz = true
            end
            nz && (d_m[out] = acc)
        end
    end
    any_agent_rate || throw(ArgumentError(
        "rule_closure = :market: no heterogeneous-agent block reads rate :$rate_var in economy :$(econ.name)"))

    nU = length(unknowns)
    H_m = zeros(Float64, nU * T_horizon, T_horizon)
    for (ti, tgt) in enumerate(targets)
        Jm_t = get(d_m, tgt, nothing)
        Jm_t === nothing && continue
        r_slice = ((ti - 1) * T_horizon + 1):(ti * T_horizon)
        H_m[r_slice, :] .= Jm_t
    end
    dU_m = -(asm.H_U \ H_m) # (nU * Th) × Th

    function _ge_wedge_response(v::Symbol)
        ui = findfirst(==(v), unknowns)
        resp = if ui !== nothing
            Matrix{Float64}(@view dU_m[((ui - 1) * T_horizon + 1):(ui * T_horizon), :])
        else
            acc = copy(get(d_m, v, zeros(Float64, T_horizon, T_horizon)))
            found = haskey(d_m, v)
            for (k, u) in enumerate(unknowns)
                J_vu = get(asm.total_J, (v, u), nothing)
                if J_vu !== nothing
                    u_rows = ((k - 1) * T_horizon + 1):(k * T_horizon)
                    mul!(acc, J_vu, @view(dU_m[u_rows, :]), 1.0, 1.0)
                    found = true
                end
            end
            found || throw(ArgumentError(
                "variable :$v not found in DAG outputs of economy :$(econ.name)"))
            acc
        end
        # Effective rate faced by households includes the direct wedge +m
        v == rate_var && (resp = resp + IT)
        return resp
    end

    Theta_x = [Matrix{Float64}(_ge_wedge_response(last(p))[1:H, 1:H]) for p in out_pairs]
    Theta_z = [Matrix{Float64}(_ge_wedge_response(rate_var)[1:H, 1:H])]
    labels = [s == 1 ? "m (s=0)" : "m news (s=$(s-1))" for s in 1:H]
    return PolicyCausalEffects{Float64}(out_syms, ins_syms, Theta_x, Theta_z,
                                        nothing, nothing, H, labels, :hank)
end

policy_causal_effects(econ::Economy; kwargs...) =
    policy_causal_effects(econ, steady_state(econ); kwargs...)

policy_causal_effects(sol::SSJEconomySolution; H::Int=min(sol.T_horizon, 50),
                      rule_closure::Symbol=:market, kwargs...) =
    policy_causal_effects(sol.economy, sol.steady_state; H=H, T_horizon=sol.T_horizon,
                          rule_closure=rule_closure, kwargs...)

# Also dispatch 4-arg `policy_causal_effects` on RA/DSGE models & solutions
policy_causal_effects(econ::Economy, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(econ, policy_shocks, outcomes, instruments; kwargs...)

policy_causal_effects(ss::EconomySteadyState, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(ss.economy, policy_shocks, outcomes, instruments; kwargs...)

policy_causal_effects(sol::DSGESolution, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(sol, policy_shocks, outcomes, instruments; kwargs...)

policy_causal_effects(sol::PerturbationSolution, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(sol, policy_shocks, outcomes, instruments; kwargs...)

policy_causal_effects(post::BayesianDSGE, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(post, policy_shocks, outcomes, instruments; kwargs...)

policy_causal_effects(sol::HADSGESolution, policy_shocks, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(sol.linear_solution, policy_shocks, outcomes, instruments; kwargs...)

# ---------------------------------------------------------------------------
# `baseline_path` on v2 Structural Solutions (`SSJEconomySolution`, `SSJImpulseResponse`,
# `Economy`, `DSGESolution`, `PerturbationSolution`, `HADSGESolution`, `OccBinIRF`)
# ---------------------------------------------------------------------------

function _ssj_shock_irf_vec(sol::SSJEconomySolution{T}, zsym::Symbol, v::Symbol, H::Int) where {T<:AbstractFloat}
    p_map = get(sol.irf_paths, zsym, nothing)
    if p_map !== nothing && haskey(p_map, v)
        return copy(Vector{T}(@view p_map[v][1:H]))
    end
    # Reconstruct exact sequence-space response to the stored shock path `p_map[zsym]`
    z_vec = p_map !== nothing && haskey(p_map, zsym) ? p_map[zsym] : begin
        v0 = zeros(T, sol.T_horizon)
        v0[1] = one(T)
        v0
    end
    J_full = _ssj_ge_shock_jacobian(sol, zsym, v)
    return Vector{T}((@view J_full[1:H, :]) * z_vec)
end

function baseline_path(sol::SSJEconomySolution{T}, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Union{Nothing,Int}=nothing,
                       negate::Bool=false) where {T<:AbstractFloat}
    H_use = H === nothing ? sol.T_horizon : H
    1 <= H_use <= sol.T_horizon || throw(ArgumentError(
        "H = $H_use out of bounds 1:$(sol.T_horizon)"))
    zsym = shock isa Integer ? sol.shocks[Int(shock)] : Symbol(shock)
    zsym in sol.shocks || throw(ArgumentError(
        "shock :$zsym not found in SSJEconomySolution shocks $(sol.shocks)"))
    out_pairs = _cf_normalize_dsge_pairs(outcomes)
    ins_pairs = _cf_normalize_dsge_pairs(instruments)
    sgn = negate ? -one(T) : one(T)
    x = [sgn .* _ssj_shock_irf_vec(sol, zsym, last(p), H_use) for p in out_pairs]
    z = [sgn .* _ssj_shock_irf_vec(sol, zsym, last(p), H_use) for p in ins_pairs]
    lbl = negate ? "$(zsym) (negated)" : string(zsym)
    return BaselinePath{T}(Symbol[first(p) for p in out_pairs],
                           Symbol[first(p) for p in ins_pairs],
                           x, z, nothing, nothing, H_use, lbl)
end

function baseline_path(ir::SSJImpulseResponse{T}, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Union{Nothing,Int}=nothing,
                       negate::Bool=false,
                       label::AbstractString="ssj_irf") where {T<:AbstractFloat}
    H_use = H === nothing ? ir.T_horizon : H
    1 <= H_use <= ir.T_horizon || throw(ArgumentError(
        "H = $H_use out of bounds 1:$(ir.T_horizon)"))
    out_pairs = _cf_normalize_dsge_pairs(outcomes)
    ins_pairs = _cf_normalize_dsge_pairs(instruments)
    sgn = negate ? -one(T) : one(T)
    function _get_p(v::Symbol)
        haskey(ir.paths, v) || throw(ArgumentError(
            "variable :$v not found in SSJImpulseResponse paths $(collect(keys(ir.paths)))"))
        return sgn .* Vector{T}(@view ir.paths[v][1:H_use])
    end
    lbl = negate ? "$(label) (negated)" : String(label)
    return BaselinePath{T}(Symbol[first(p) for p in out_pairs],
                           Symbol[first(p) for p in ins_pairs],
                           [_get_p(last(p)) for p in out_pairs],
                           [_get_p(last(p)) for p in ins_pairs],
                           nothing, nothing, H_use, lbl)
end

baseline_path(ir::SSJImpulseResponse, shock, outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    baseline_path(ir, outcomes, instruments; label=string(shock), kwargs...)

function _bp_from_dsge_news_col1(ce::PolicyCausalEffects{T}, shock, negate::Bool) where {T<:AbstractFloat}
    sgn = negate ? -one(T) : one(T)
    x = [sgn .* Vector{T}(@view M[:, 1]) for M in ce.Theta_x]
    z = [sgn .* Vector{T}(@view M[:, 1]) for M in ce.Theta_z]
    xd = ce.Theta_x_draws === nothing ? nothing :
         [sgn .* Matrix{T}(@view D[:, 1, :]) for D in ce.Theta_x_draws]
    zd = (ce.Theta_z_draws === nothing || isempty(ce.instruments)) ? nothing :
         [sgn .* Matrix{T}(@view D[:, 1, :]) for D in ce.Theta_z_draws]
    raw_lbl = isempty(ce.shock_labels) ? string(shock) : replace(ce.shock_labels[1], " (s=0)" => "")
    lbl = negate ? "$raw_lbl (negated)" : raw_lbl
    return BaselinePath{T}(ce.outcomes, ce.instruments, x, z, xd, zd, ce.H, lbl)
end

function baseline_path(sol::DSGESolution{T}, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false) where {T<:AbstractFloat}
    shock isa AbstractVector && throw(ArgumentError("baseline_path expects a single non-policy shock"))
    ce = policy_news_matrix(sol, shock, outcomes, instruments; H=H)
    return _bp_from_dsge_news_col1(ce, shock, negate)
end

function baseline_path(spec::_CompiledSpec{T}, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false,
                       solver::Symbol=:gensys,
                       method::Union{Nothing,Symbol}=nothing) where {T<:AbstractFloat}
    shock isa AbstractVector && throw(ArgumentError("baseline_path expects a single non-policy shock"))
    ce = policy_news_matrix(spec, shock, outcomes, instruments; H=H, solver=solver, method=method)
    return _bp_from_dsge_news_col1(ce, shock, negate)
end

function baseline_path(sol::PerturbationSolution{T}, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false,
                       from::Symbol=:deterministic_ss,
                       state::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       solver::Symbol=:gensys,
                       method::Union{Nothing,Symbol}=nothing) where {T<:AbstractFloat}
    shock isa AbstractVector && throw(ArgumentError("baseline_path expects a single non-policy shock"))
    ce = policy_news_matrix(sol, shock, outcomes, instruments;
                            H=H, from=from, state=state, solver=solver, method=method)
    return _bp_from_dsge_news_col1(ce, shock, negate)
end

function baseline_path(post::BayesianDSGE{T}, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false,
                       solver::Symbol=(post.solver in (:gensys, :klein, :blanchard_kahn) ? post.solver : :gensys),
                       method::Union{Nothing,Symbol}=nothing,
                       max_draws::Int=200,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    shock isa AbstractVector && throw(ArgumentError("baseline_path expects a single non-policy shock"))
    ce = policy_news_matrix(post, shock, outcomes, instruments;
                            H=H, solver=solver, method=method,
                            max_draws=max_draws, seed=seed, rng=rng)
    return _bp_from_dsge_news_col1(ce, shock, negate)
end

function baseline_path(sol::HADSGESolution,
                       shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false, irf_kwargs...)
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    ir = irf(sol, H; irf_kwargs...)
    return baseline_path(ir, shock, outcomes, instruments; H=H, negate=negate)
end

function baseline_path(econ::Economy, shock, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Int=40, negate::Bool=false, T_horizon::Int=max(H, 200),
                       solver::Symbol=:gensys, method::Union{Nothing,Symbol}=nothing)
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    shock isa AbstractVector && throw(ArgumentError("baseline_path expects a single non-policy shock"))
    if any(b -> b isa AbstractAgentBlock, econ.blocks)
        sol_ssj = solve(econ, SSJ(; T_horizon=max(T_horizon, H)))
        return baseline_path(sol_ssj, shock, outcomes, instruments; H=H, negate=negate)
    end
    ce = policy_news_matrix(econ, shock, outcomes, instruments; H=H, solver=solver, method=method)
    return _bp_from_dsge_news_col1(ce, shock, negate)
end

baseline_path(ss::EconomySteadyState, shock, outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    baseline_path(ss.economy, shock, outcomes, instruments; kwargs...)

function baseline_path(occ::OccBinIRF{T}, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Symbol}[];
                       H::Union{Nothing,Int}=nothing,
                       negate::Bool=false) where {T<:AbstractFloat}
    n_p = size(occ.piecewise, 1)
    H_use = H === nothing ? n_p : H
    1 <= H_use <= n_p || throw(ArgumentError(
        "H = $H_use out of bounds 1:$n_p for OccBinIRF"))
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    vn = occ.varnames
    sgn = negate ? -one(T) : one(T)
    x = [sgn .* Vector{T}(@view occ.piecewise[1:H_use, _cf_resolve(last(p), vn, "variable")])
         for p in out_pairs]
    z = [sgn .* Vector{T}(@view occ.piecewise[1:H_use, _cf_resolve(last(p), vn, "variable")])
         for p in ins_pairs]
    lbl = negate ? "$(occ.shock_name) (negated)" : occ.shock_name
    return BaselinePath{T}(Symbol[first(p) for p in out_pairs],
                           Symbol[first(p) for p in ins_pairs],
                           x, z, nothing, nothing, H_use, lbl)
end

baseline_path(occ::OccBinIRF, ::Union{Symbol,AbstractString,Integer}, outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    baseline_path(occ, outcomes, instruments; kwargs...)

function policy_causal_effects(occ::OccBinIRF{T}, outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Symbol}[];
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none) where {T<:AbstractFloat}
    n_p = size(occ.piecewise, 1)
    H_use = H === nothing ? n_p : H
    1 <= H_use <= n_p || throw(ArgumentError(
        "H = $H_use out of bounds 1:$n_p for OccBinIRF"))
    normalize in (:none, :instrument_impact) || throw(ArgumentError(
        "normalize: expected :none or :instrument_impact, got :$normalize"))
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    isempty(out_pairs) && throw(ArgumentError("outcomes: expected at least one outcome"))
    normalize === :instrument_impact && isempty(ins_pairs) && throw(ArgumentError(
        "normalize = :instrument_impact requires at least one instrument"))
    vn = occ.varnames
    Tx = [reshape(Vector{T}(@view occ.piecewise[1:H_use, _cf_resolve(last(p), vn, "variable")]), H_use, 1)
          for p in out_pairs]
    Tz = [reshape(Vector{T}(@view occ.piecewise[1:H_use, _cf_resolve(last(p), vn, "variable")]), H_use, 1)
          for p in ins_pairs]
    if normalize === :instrument_impact
        sc = Tz[1][1, 1]
        abs(sc) <= sqrt(eps(T)) && throw(ArgumentError(
            "OccBinIRF impact on instrument :$(first(ins_pairs[1])) is ~0 ($sc)"))
        for M in Tx; M ./= sc; end
        for M in Tz; M ./= sc; end
    end
    return PolicyCausalEffects{T}(Symbol[first(p) for p in out_pairs],
                                  Symbol[first(p) for p in ins_pairs],
                                  Tx, Tz, nothing, nothing, H_use, [occ.shock_name], :dsge)
end

# ---------------------------------------------------------------------------
# `forecast_sufficiency` on SSJEconomySolution, HADSGESolution, Economy
# ---------------------------------------------------------------------------

function forecast_sufficiency(sol::SSJEconomySolution{T},
                              observables::AbstractVector;
                              H::Int=min(sol.T_horizon, 40)) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    isempty(observables) && throw(ArgumentError("observables: expected at least one observable"))
    obs_syms = Symbol[Symbol(s) for s in observables]
    idx = Int[]
    for s in obs_syms
        i = findfirst(==(string(s)), sol.obs_names)
        i === nothing && throw(ArgumentError(
            "observable :$s not found in SSJEconomySolution observables $(sol.obs_names)"))
        push!(idx, i)
    end
    # Lift ABCD state space (x_{t+1} = G1 x_t + B ε_t, y_t = C x_t + D ε_t) into
    # contemporaneous state ξ_t = [x_t; ε_t] so ξ_t = A_lift ξ_{t-1} + B_lift ε_t, y_t = [C, D] ξ_t.
    nx = size(sol.G1, 1)
    ne = size(sol.impact, 2)
    n_lift = nx + ne
    n_obs = length(idx)
    A_lift = zeros(T, n_lift, n_lift)
    A_lift[1:nx, 1:nx] .= sol.G1
    A_lift[1:nx, (nx + 1):n_lift] .= sol.impact
    B_lift = zeros(T, n_lift, ne)
    for j in 1:ne
        B_lift[nx + j, j] = one(T)
    end
    C_lift = hcat(Matrix{T}(@view sol.C_obs[idx, :]), Matrix{T}(@view sol.D_obs[idx, :]))
    Q = B_lift * B_lift'

    fev_full = Matrix{T}(undef, H, n_obs)
    acc = zeros(T, n_lift, n_lift)
    Al = Matrix{T}(I, n_lift, n_lift)
    for h in 1:H
        acc .+= Al * Q * Al'
        fev_full[h, :] = diag(C_lift * acc * C_lift')
        Al = A_lift * Al
    end

    WT = promote_type(T, Float64)
    _, K_w, F_innov_w, _ = _solve_dare(
        Matrix{WT}(A_lift), Matrix{WT}(Q), Matrix{WT}(C_lift), zeros(WT, n_obs, n_obs),
    )
    Sigma_i = Matrix{T}((F_innov_w + F_innov_w') / 2)
    Kg = Matrix{T}(K_w)

    fev_wold = Matrix{T}(undef, H, n_obs)
    accw = Matrix{T}(Sigma_i)
    fev_wold[1, :] = diag(accw)
    Psi_l = C_lift * Kg
    Apow = Matrix{T}(I, n_lift, n_lift)
    for h in 2:H
        accw = accw + Psi_l * Sigma_i * Psi_l'
        fev_wold[h, :] = diag(accw)
        Apow = A_lift * Apow
        Psi_l = C_lift * Apow * Kg
    end

    tinyv = floatmin(T)^(1 // 2)
    ratio = Matrix{T}(undef, H, n_obs)
    for h in 1:H, j in 1:n_obs
        r = fev_wold[h, j] / max(fev_full[h, j], tinyv)
        ratio[h, j] = (r < 1 && r > 1 - T(1e-8)) ? one(T) : r
    end
    one_step = ratio[1, :]
    invertible = maximum(abs.(one_step .- 1)) < T(1e-6)
    return ForecastSufficiency{T}(obs_syms, ratio, Vector{T}(one_step), invertible, H)
end

forecast_sufficiency(sol::HADSGESolution, observables::AbstractVector; H::Int=40) =
    forecast_sufficiency(sol.linear_solution, Symbol[Symbol(s) for s in observables]; H=H)

function forecast_sufficiency(econ::Economy, observables::AbstractVector;
                              H::Int=40, T_horizon::Int=max(H, 200))
    if any(b -> b isa AbstractAgentBlock, econ.blocks)
        return forecast_sufficiency(solve(econ, SSJ(; T_horizon=max(T_horizon, H))), observables; H=H)
    end
    return forecast_sufficiency(solve(econ), Symbol[Symbol(s) for s in observables]; H=H)
end
