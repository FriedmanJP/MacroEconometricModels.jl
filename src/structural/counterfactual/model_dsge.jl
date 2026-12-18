# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — model-implied news-shock menus (CF-07, #387 / #1120)
#
# Exact O(n^3 + n^2 H) forward-operator news recursion directly on the linearized
# dynamic system  f_lead E_t[y_{t+1}] + f_0 y_t + f_1 y_{t-1} + J_shock ε_t = 0
# solved via `:gensys`, `:klein`, or `:blanchard_kahn`.
#
# Given the n × n transition matrix G_1 satisfying (f_0 + f_lead G_1) G_1 + f_1 = 0,
# let A_0 = f_0 + f_lead G_1 (factored once in O(n^3)). An anticipated unit impulse
# to structural policy shock `p` announced at date 1 for arrival horizon `s` (s >= 1)
# induces date-1 impact vector ψ_{s-1} given by the O(n^2 H) forward recursion
#
#     ψ_0 = -A_0^{-1} j_p,     ψ_k = -A_0^{-1} (f_lead ψ_{k-1})   (k = 1 … H - 1),
#
# where j_p is column `p` of the raw structural shock Jacobian `J_shock` scaled by
# shock `p`'s marginal standard deviation σ_p (completely immune to off-diagonal
# Cholesky `shock_L` cross-contamination when `@shocks` has correlated innovations).
# By the sequence-space fake-news identity (Auclert et al. 2021), the H × H fake-news
# matrix of endogenous variable `v` has rank at most `n`:
#
#     FN_v[t, s] = (e_v' G_1^{t-1}) ψ_{s-1},
#
# from which `_rebuild_from_fake_news(FN_v)` recovers the exact H × H news menu Θ_v
# in O(H^2) additions without augmenting the QZ state vector or allocating closures.

function _cf_normalize_dsge_pairs(pairs::AbstractVector)
    out = Pair{Symbol,Symbol}[]
    for p in pairs
        if p isa Pair
            push!(out, Symbol(first(p)) => Symbol(last(p)))
        elseif p isa Symbol
            push!(out, p => p)
        elseif p isa AbstractString
            s = Symbol(p)
            push!(out, s => s)
        else
            throw(ArgumentError(
                "variable selector must be Symbol, String, or Symbol => Symbol/String Pair, got $(typeof(p))"))
        end
    end
    return out
end

function _cf_resolve_dsge_shocks(policy_shocks, exog::Vector{Symbol})
    raw_items = policy_shocks isa Union{Symbol,AbstractString,Integer} ? Any[policy_shocks] :
                policy_shocks isa AbstractVector ? collect(Any, policy_shocks) :
                throw(ArgumentError("policy_shock must be Symbol, String, Integer, or Vector of shocks"))
    isempty(raw_items) && throw(ArgumentError("policy_shocks: expected at least one policy shock"))
    idxs = Int[]
    syms = Symbol[]
    for item in raw_items
        if item isa Integer
            idx = Int(item)
            1 <= idx <= length(exog) || throw(ArgumentError(
                "policy_shock index $idx out of bounds 1:$(length(exog))"))
            push!(idxs, idx)
            push!(syms, exog[idx])
        else
            ps = Symbol(item)
            idx = findfirst(==(ps), exog)
            idx === nothing && throw(ArgumentError(
                "policy_shock :$ps not found in spec.exog = $exog"))
            push!(idxs, idx)
            push!(syms, ps)
        end
    end
    return syms, idxs
end

# Extract (f_0, f_lead, J_shock_raw, shock_stds) around `y_ss` using compiled
# sparse-colored TapeKernel Jacobians when available, falling back to `_dsge_jacobian`.
function _cf_raw_dyn_jacobians(spec::_CompiledSpec{T}, y_ss::Vector{T}) where {T<:AbstractFloat}
    n = spec.n_endog
    n_e = spec.n_exog
    eps_zero = zeros(T, n_e)

    f_0 = nothing
    f_lead = nothing
    J_shock = nothing

    if _can_use_compiled_kernel(spec)
        ce_k = spec.compiled::CompiledEconomy
        theta_full = _spec_theta_full(spec, ce_k)
        try
            _, J_cur, J_ld, J_sh = _colored_kernel_jacobians_dyn(ce_k, y_ss, eps_zero, theta_full)
            if all(isfinite, J_cur) && all(isfinite, J_ld) && all(isfinite, J_sh)
                f_0 = J_cur
                f_lead = J_ld
                J_shock = J_sh
            end
        catch e
            (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
        end
    end

    if f_0 === nothing
        f_0 = _dsge_jacobian(spec, y_ss, :current)
        f_lead = _dsge_jacobian(spec, y_ss, :lead)
        # `_dsge_jacobian_shocks` multiplies by `spec.shock_L`; strip `shock_L` temporarily
        # so off-diagonal shock correlations never contaminate the isolated policy shock.
        spec_raw = spec.shock_L === nothing ? spec : _copy_compiled_spec(spec; shock_L=nothing)
        J_shock = _dsge_jacobian_shocks(spec_raw, y_ss)
    end

    # Marginal standard deviation of each structural shock (diagonal of Sigma = L * L'),
    # preserving shock scale without off-diagonal Cholesky cross-contamination.
    stds = ones(T, n_e)
    L_e = spec.shock_L
    if L_e !== nothing && size(L_e) == (n_e, n_e)
        @inbounds for j in 1:n_e
            s2 = sum(abs2, @view(L_e[j, :]))
            sd = sqrt(max(s2, zero(T)))
            stds[j] = sd > zero(T) ? T(sd) : one(T)
        end
    end
    return f_0::Matrix{T}, f_lead::Matrix{T}, J_shock::Matrix{T}, stds
end

function _cf_check_determinacy(eu::AbstractVector{<:Integer})
    (length(eu) >= 2 && eu[1] == 1 && eu[2] == 1) || throw(ArgumentError(
        "the system is not determinate (eu = $eu); the baseline closure rule must induce determinacy — close the model with ANY determinacy-inducing rule; the closure is immaterial for the counterfactual (McKay–Wolf Prop. 1, CMW §2.2)"))
    return nothing
end

# Core O(n^3 + n^2 H) forward-operator news builder from a solved transition G1 and spec.
function _cf_forward_news_from_solution(spec::_CompiledSpec{T}, G1::AbstractMatrix{T},
                                        eu::AbstractVector{<:Integer},
                                        policy_shocks,
                                        outcomes::AbstractVector,
                                        instruments::AbstractVector,
                                        H::Int;
                                        y_ref::Union{Nothing,Vector{T}}=nothing) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    _cf_check_determinacy(eu)

    out_pairs = _cf_normalize_dsge_pairs(outcomes)
    ins_pairs = _cf_normalize_dsge_pairs(instruments)
    isempty(out_pairs) && throw(ArgumentError("outcomes: expected at least one outcome"))

    base_vars = spec.augmented ? spec.original_endog : spec.endog
    out_syms = Symbol[first(p) for p in out_pairs]
    ins_syms = Symbol[first(p) for p in ins_pairs]
    model_vars = vcat([last(p) for p in out_pairs], [last(p) for p in ins_pairs])
    var_indices = Int[]
    for v in model_vars
        v in base_vars || throw(ArgumentError(
            "model variable :$v not found among the spec's original endogenous $base_vars"))
        vi = findfirst(==(v), spec.endog)
        vi === nothing && throw(ArgumentError(
            "internal: model variable :$v not found in spec.endog"))
        push!(var_indices, vi)
    end

    pol_syms, pol_idxs = _cf_resolve_dsge_shocks(policy_shocks, spec.exog)
    n = spec.n_endog
    y_ss = if y_ref !== nothing
        y_ref
    elseif !isempty(spec.steady_state)
        spec.steady_state
    elseif spec.linear
        zeros(T, n)
    else
        ((_COMPILED_SOLVE_HOOKS[:compute_ss](spec))::_CompiledSpec{T}).steady_state
    end

    f_0, f_lead, J_shock, stds = _cf_raw_dyn_jacobians(spec, y_ss)
    G1_mat = Matrix{T}(@view G1[1:n, 1:n])
    A0 = f_0 + f_lead * G1_mat
    F_A0 = lu(A0; check=false)
    use_lu = issuccess(F_A0)
    A0_pinv = use_lu ? Matrix{T}(undef, 0, 0) : pinv(A0)

    # Precompute row powers (e_vi' * G1^(t-1)) for each requested variable once: O(n_vars * n^2 * H)
    n_vars = length(var_indices)
    G_rows = Vector{Matrix{T}}(undef, n_vars)
    G1_tr = Matrix{T}(G1_mat')
    for (v, vi) in enumerate(var_indices)
        R_v = zeros(T, H, n)
        R_v[1, vi] = one(T)
        @inbounds for t in 2:H
            mul!(@view(R_v[t, :]), G1_tr, @view(R_v[t - 1, :]))
        end
        G_rows[v] = R_v
    end

    n_pol = length(pol_idxs)
    n_s = n_pol * H
    menu = [Matrix{T}(undef, H, n_s) for _ in 1:n_vars]
    psis = Matrix{T}(undef, n, H)
    tmp_rhs = Vector{T}(undef, n)

    for (q, pidx) in enumerate(pol_idxs)
        cols = ((q - 1) * H + 1):(q * H)
        j_pol = stds[pidx] .* @view(J_shock[:, pidx])
        if use_lu
            psis[:, 1] = -(F_A0 \ Vector{T}(j_pol))
            @inbounds for k in 2:H
                mul!(tmp_rhs, f_lead, @view(psis[:, k - 1]))
                psis[:, k] = -(F_A0 \ tmp_rhs)
            end
        else
            psis[:, 1] = -(A0_pinv * Vector{T}(j_pol))
            @inbounds for k in 2:H
                mul!(tmp_rhs, f_lead, @view(psis[:, k - 1]))
                psis[:, k] = -(A0_pinv * tmp_rhs)
            end
        end
        for v in 1:n_vars
            FN_v = G_rows[v] * psis
            menu[v][:, cols] = _rebuild_from_fake_news(FN_v)
        end
    end

    labels = String[]
    for ps in pol_syms
        for s in 1:H
            push!(labels, s == 1 ? "$(ps) (s=0)" : "$(ps) news (s=$(s-1))")
        end
    end
    n_x = length(out_syms)
    return PolicyCausalEffects{T}(out_syms, ins_syms,
                                  menu[1:n_x], menu[(n_x + 1):end],
                                  nothing, nothing, H, labels, :dsge)
end

"""
    policy_news_matrix(spec, policy_shock, outcomes, instruments=[];
                       H=100, solver=:gensys, chunk=0) -> PolicyCausalEffects

Assemble the model-implied **square** news menu ``\\Theta_\\nu`` (McKay & Wolf 2023
Prop. 1; CMW 2025 §2.2) in ``O(n^3 + n^2 H)`` operations via the compiled
`TapeKernel` forward-operator recursion ``F_{\\text{fwd}} = -(f_0 + f_{\\text{lead}} G_1)^{-1} f_{\\text{lead}}``.

Accepts `_CompiledSpec`, v2 `Economy` (honoring `@information` / `with_information`
and heterogeneous-agent SSJ DAGs), `DSGESolution`, `BayesianDSGE` (returning
posterior menu draws), and `PerturbationSolution` (order 1, 2, or 3, around the
deterministic steady state, pruned stochastic steady state, or an arbitrary `state`).
`policy_shock` may be a single shock (`Symbol`/`String`) or a vector of policy
shocks (`n_s = length(policy_shocks) * H`).

# Keyword Arguments
- `H`: impulse-response or policy-news horizon (`1..H`).
- `T_horizon`: sequence-space truncation horizon `T` used when computing Jacobians or forecast sufficiency.
- `chunk`: ForwardDiff dual chunk size used during Jacobian evaluation.
- `from`: representation source (`:solution` or `:economy`) for extracting policy news matrices.
- `max_draws`: maximum number of posterior parameter draws evaluated.
- `method`: algorithm or solver selector symbol.
- `rng`: explicit `AbstractRNG` stream used for deterministic simulation or resampling.
- `seed`: optional integer seed overriding `rng` via `_resolve_repro_rng` for deterministic execution.
- `solver`: linear rational-expectations solver (`:gensys`, `:klein`, or `:blanchard_kahn`).
- `sticky_trunc`: sticky-information cohort truncation horizon.
"""
function policy_news_matrix(spec::_CompiledSpec{T}, policy_shock,
                            outcomes::AbstractVector,
                            instruments::AbstractVector=Pair{Symbol,Symbol}[];
                            H::Int=100, solver::Symbol=:gensys,
                            chunk::Int=0) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    chunk >= 0 || throw(ArgumentError("chunk: expected chunk >= 0, got $chunk"))
    solver in (:gensys, :klein, :blanchard_kahn) || throw(ArgumentError(
        "policy_news_matrix supports the linear solvers :gensys/:klein/:blanchard_kahn on _CompiledSpec (pass a PerturbationSolution for higher-order local news menus), got :$solver"))
    isempty(outcomes) && throw(ArgumentError("outcomes: expected at least one outcome"))
    # Validate shocks and variables before solving so error messages remain fast & clean
    _cf_resolve_dsge_shocks(policy_shock, spec.exog)
    sol = solve(spec; method=solver)
    return _cf_forward_news_from_solution(sol.spec, sol.G1, sol.eu, policy_shock,
                                          outcomes, instruments, H)
end

function policy_news_matrix(sol::DSGESolution{T}, policy_shock,
                            outcomes::AbstractVector,
                            instruments::AbstractVector=Pair{Symbol,Symbol}[];
                            H::Int=100, chunk::Int=0) where {T<:AbstractFloat}
    chunk >= 0 || throw(ArgumentError("chunk: expected chunk >= 0, got $chunk"))
    return _cf_forward_news_from_solution(sol.spec, sol.G1, sol.eu, policy_shock,
                                          outcomes, instruments, H)
end

function policy_news_matrix(econ::Economy, policy_shock,
                            outcomes::AbstractVector,
                            instruments::AbstractVector=Pair{Symbol,Symbol}[];
                            H::Int=100, solver::Symbol=:gensys,
                            method::Union{Nothing,Symbol}=nothing,
                            chunk::Int=0, T_horizon::Int=max(H, 200),
                            sticky_trunc::Int=max(40, min(H, 80)))
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    solv = method === nothing ? solver : method
    # 1. Heterogeneous-agent / multi-block SSJ economies -> route to v2 SSJ news menu
    if any(b -> b isa AbstractAgentBlock, econ.blocks)
        sol_ssj = solve(econ, SSJ(; T_horizon=max(T_horizon, H)))
        return policy_causal_effects(sol_ssj, policy_shock, outcomes, instruments; H=H)
    end
    # 2. Equation-level Mankiw-Reis StickyInfo expectations -> finite cohort lowering
    if _has_sticky_info_spec(econ)
        econ_tr = lower_sticky_truncation(econ; trunc=sticky_trunc)
        return policy_news_matrix(_economy_to_compiled_spec(econ_tr), policy_shock,
                                  outcomes, instruments; H=H, solver=solv, chunk=chunk)
    end
    # 3. Multi-block RA DAG with per-block `with_information` and explicit GE metadata -> SSJ
    has_nonfire_blk = any(b -> !(block_information(b) isa FullInformation), econ.blocks)
    meta_dict = Dict{Symbol,Any}(econ.ir.metadata)
    if has_nonfire_blk && length(econ.blocks) > 1 && haskey(meta_dict, :ge_unknowns)
        sol_ssj = solve(econ, SSJ(; T_horizon=max(T_horizon, H)))
        return policy_causal_effects(sol_ssj, policy_shock, outcomes, instruments; H=H)
    end
    # 4. Flat / compiled RA DSGE economy (+ post-menu decoupled behavioral friction if decorated)
    ce_fire = policy_news_matrix(_economy_to_compiled_spec(econ), policy_shock,
                                 outcomes, instruments; H=H, solver=solv, chunk=chunk)
    if has_nonfire_blk
        for b in econ.blocks
            info_b = block_information(b)
            if !(info_b isa FullInformation)
                ce_fire = apply_behavioral(ce_fire, info_b; decouple=true)
            end
        end
    end
    return ce_fire
end

policy_news_matrix(ss::EconomySteadyState, policy_shock,
                   outcomes::AbstractVector,
                   instruments::AbstractVector=Pair{Symbol,Symbol}[]; kwargs...) =
    policy_news_matrix(ss.economy, policy_shock, outcomes, instruments; kwargs...)

function _cf_perturbation_sss_point(sol::PerturbationSolution{T}; burn::Int=500) where {T<:AbstractFloat}
    sol.order <= 1 && return copy(sol.steady_state)
    pss = pruned_state_space(sol)
    dev = _pss_simulate_dev(pss, zeros(T, burn, nshocks(sol)))
    return Vector{T}(dev[end, :] .+ sol.steady_state)
end

function policy_news_matrix(sol::PerturbationSolution{T}, policy_shock,
                            outcomes::AbstractVector,
                            instruments::AbstractVector=Pair{Symbol,Symbol}[];
                            H::Int=100,
                            from::Symbol=:deterministic_ss,
                            state::Union{Nothing,AbstractVector{<:Real}}=nothing,
                            solver::Symbol=:gensys,
                            method::Union{Nothing,Symbol}=nothing) where {T<:AbstractFloat}
    slv = method === nothing ? solver : method
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    from in (:deterministic_ss, :stochastic_ss) || throw(ArgumentError(
        "from: expected :deterministic_ss or :stochastic_ss, got :$from"))
    slv in (:gensys, :klein, :blanchard_kahn) || throw(ArgumentError(
        "solver: expected :gensys, :klein, or :blanchard_kahn, got :$slv"))
    _cf_check_determinacy(sol.eu)

    n = sol.spec.n_endog
    y_ref = if state !== nothing
        length(state) == n || throw(ArgumentError(
            "state: expected length $n (= n_endog), got $(length(state))"))
        Vector{T}(state)
    elseif from === :stochastic_ss
        _cf_perturbation_sss_point(sol)
    else
        copy(sol.steady_state)
    end

    spec_loc = _copy_compiled_spec(sol.spec; steady_state=y_ref)
    sol_loc = solve(spec_loc; method=slv)
    return _cf_forward_news_from_solution(spec_loc, sol_loc.G1, sol_loc.eu, policy_shock,
                                          outcomes, instruments, H; y_ref=y_ref)
end

function policy_news_matrix(post::BayesianDSGE{T}, policy_shock,
                            outcomes::AbstractVector,
                            instruments::AbstractVector=Pair{Symbol,Symbol}[];
                            H::Int=100,
                            solver::Symbol=(post.solver in (:gensys, :klein, :blanchard_kahn) ? post.solver : :gensys),
                            method::Union{Nothing,Symbol}=nothing,
                            max_draws::Int=200,
                            seed::Union{Integer,Nothing}=nothing,
                            rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    slv = method === nothing ? solver : method
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    max_draws >= 0 || throw(ArgumentError("max_draws: expected >= 0, got $max_draws"))

    base_spec = post.spec isa Economy ? _economy_to_compiled_spec(post.spec) : post.spec
    ce_pt = if post.solution isa DSGESolution
        policy_news_matrix(post.solution, policy_shock, outcomes, instruments; H=H)
    elseif post.solution isa PerturbationSolution
        policy_news_matrix(post.solution, policy_shock, outcomes, instruments; H=H, solver=slv)
    else
        policy_news_matrix(base_spec, policy_shock, outcomes, instruments; H=H, solver=slv)
    end
    max_draws == 0 && return ce_pt

    nd_raw = size(post.theta_draws, 1)
    nd_raw == 0 && return ce_pt
    idxs = if nd_raw <= max_draws
        collect(1:nd_raw)
    elseif seed !== nothing
        rng_use = _resolve_repro_rng(rng, seed)
        sort!(Random.randperm(rng_use, nd_raw)[1:max_draws])
    else
        stride = max(1, nd_raw ÷ max_draws)
        collect(1:stride:nd_raw)[1:max_draws]
    end
    nd = length(idxs)
    n_x = length(ce_pt.outcomes)
    n_z = length(ce_pt.instruments)
    n_s = n_shocks(ce_pt)

    Dx = [Array{T,3}(undef, H, n_s, nd) for _ in 1:n_x]
    Dz = [Array{T,3}(undef, H, n_s, nd) for _ in 1:n_z]
    keep = fill(false, nd)
    pnames = post.param_names

    _parallel_for(nd) do k
        d = idxs[k]
        pv = copy(base_spec.param_values)
        @inbounds for (j, pn) in enumerate(pnames)
            pv[pn] = T(post.theta_draws[d, j])
        end
        try
            spec_d = _respec(base_spec, pv)
            ce_d = _suppress_warnings() do
                policy_news_matrix(spec_d, policy_shock, outcomes, instruments; H=H, solver=slv)
            end
            for i in 1:n_x
                Dx[i][:, :, k] = ce_d.Theta_x[i]
            end
            for m_i in 1:n_z
                Dz[m_i][:, :, k] = ce_d.Theta_z[m_i]
            end
            keep[k] = true
        catch
            keep[k] = false
        end
    end

    used = findall(keep)
    isempty(used) && return ce_pt
    Dx_u = [D[:, :, used] for D in Dx]
    Dz_u = n_z == 0 ? nothing : [D[:, :, used] for D in Dz]
    return PolicyCausalEffects{T}(ce_pt.outcomes, ce_pt.instruments,
                                  ce_pt.Theta_x, ce_pt.Theta_z,
                                  Dx_u, Dz_u, H, ce_pt.shock_labels, :dsge)
end
