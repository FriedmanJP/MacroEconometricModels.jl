# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Search and Matching labor market primitives:
# 1. Endogenous aggregate-driven Markov transition processes (AbstractEndogenousProcess,
#    TwoStateEmployment, MarkovTransition) and fast-path fake-news SSJ heterogeneous-agent
#    block (EndogenousMarkovHAAgentBlock) supporting HANK-SAM.
# 2. Modular Diamond–Mortensen–Pissarides (DMP) and New Keynesian Search & Matching
#    (NK-SAM) EquationBlock builders: Cobb–Douglas and Den Haan–Ramey–Watson (2000)
#    matching functions, labor-flow & optional Mortensen–Pissarides (1994) endogenous
#    separation, free-entry job creation with optional vacancy ZLB complementarity
#    (Petrosky-Nadeau & Zhang 2017), and swappable wage-setting blocks (Nash, Hall 2005,
#    Gertler & Trigari 2009, and Christiano, Eichenbaum & Trabandt 2016 alternating-offer).

# =============================================================================
# Part B: Endogenous Aggregate-Driven Markov Processes
# =============================================================================

"""
    AbstractEndogenousProcess <: AbstractStochasticProcess

Abstract supertype for idiosyncratic stochastic processes whose Markov transition
matrix ``\\Pi_t = \\Pi(I_t)`` varies smoothly with aggregate inputs ``I_t``
(such as job-finding probability ``f_t`` and separation probability ``s_t``).

Concrete subtypes implement [`evaluate_transition`](@ref) and
[`discretize_process`](@ref), enabling both [`@agent`](@ref) blocks and
[`EndogenousMarkovHAAgentBlock`](@ref) to propagate endogenous transition risk
through fake-news sequence-space Jacobians and nonlinear MIT transition paths.

# See Also
[`TwoStateEmployment`](@ref), [`MarkovTransition`](@ref),
[`evaluate_transition`](@ref), [`EndogenousMarkovHAAgentBlock`](@ref)
"""
abstract type AbstractEndogenousProcess <: AbstractStochasticProcess end

"""
    evaluate_transition(proc::AbstractEndogenousProcess, inputs::AbstractDict) -> Matrix{Float64}

Evaluate the row-stochastic idiosyncratic Markov transition matrix ``\\Pi(I_t)``
of `proc` at aggregate input dictionary `inputs`.

# Arguments
- `proc::AbstractEndogenousProcess`: endogenous Markov process specification.
- `inputs::AbstractDict`: aggregate input values keyed by `Symbol`.

# Returns
- `Matrix{Float64}`: row-stochastic transition matrix of size `n_states × n_states`.

# See Also
[`AbstractEndogenousProcess`](@ref), [`TwoStateEmployment`](@ref), [`MarkovTransition`](@ref)
"""
function evaluate_transition(proc::AbstractEndogenousProcess, inputs::AbstractDict)
    throw(SpecificationError(
        "evaluate_transition is not implemented for $(typeof(proc)).";
        context="AbstractEndogenousProcess"))
end

"""
    TwoStateEmployment{T<:AbstractFloat} <: AbstractEndogenousProcess

Two-state `{unemployed, employed}` idiosyncratic labor-market transition process
driven by aggregate job-finding probability `find_sym` (default `:f`) and
separation probability `sep_sym` (default `:s`).

State `1` represents unemployment with income/endowment `u_income` and state `2`
represents employment with productivity `e_income`. When `rematch == false`
(default), the transition matrix is
```math
\\Pi(f_t, s_t) = \\begin{pmatrix} 1 - f_t & f_t \\\\ s_t & 1 - s_t \\end{pmatrix},
```
and when `rematch == true` (within-period rematching of newly separated workers),
row 2 is `[s_t * (1 - f_t), 1 - s_t * (1 - f_t)]`.

# Fields
- `find_sym::Symbol`: aggregate input port symbol for job-finding probability ``f_t``.
- `sep_sym::Symbol`: aggregate input port symbol for separation probability ``s_t``.
- `f_ss::T`: steady-state job-finding probability in `(0, 1)`.
- `s_ss::T`: steady-state separation probability in `(0, 1)`.
- `u_income::T`: unemployment income/endowment level in state 1 (`u_income > 0`).
- `e_income::T`: employment productivity/endowment level in state 2 (`e_income > 0`).
- `rematch::Bool`: if `true`, newly separated workers can rematch within the same period.

# Accessors
- `TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034, u_income=0.4, e_income=1.0, rematch=false)`

# Keyword Arguments
- `find::Symbol=:f`: aggregate input port symbol for job-finding probability.
- `sep::Symbol=:s`: aggregate input port symbol for separation probability.
- `f_ss::Real=0.45`: steady-state job-finding probability in `(0, 1)`.
- `s_ss::Real=0.034`: steady-state separation probability in `(0, 1)`.
- `u_income::Real=0.4`: unemployment income level (`> 0`).
- `e_income::Real=1.0`: employment productivity level (`> 0`).
- `rematch::Bool=false`: allow newly separated workers to rematch within the same period.

# See Also
[`AbstractEndogenousProcess`](@ref), [`MarkovTransition`](@ref), [`evaluate_transition`](@ref)
"""
struct TwoStateEmployment{T<:AbstractFloat} <: AbstractEndogenousProcess
    find_sym::Symbol
    sep_sym::Symbol
    f_ss::T
    s_ss::T
    u_income::T
    e_income::T
    rematch::Bool

    function TwoStateEmployment{T}(
        find_sym::Symbol, sep_sym::Symbol, f_ss::T, s_ss::T,
        u_income::T, e_income::T, rematch::Bool,
    ) where {T<:AbstractFloat}
        (zero(T) < f_ss < one(T)) || throw(ArgumentError(
            "TwoStateEmployment: f_ss must lie in (0, 1), got $f_ss."))
        (zero(T) < s_ss < one(T)) || throw(ArgumentError(
            "TwoStateEmployment: s_ss must lie in (0, 1), got $s_ss."))
        u_income > zero(T) || throw(ArgumentError(
            "TwoStateEmployment: u_income must be > 0, got $u_income."))
        e_income > zero(T) || throw(ArgumentError(
            "TwoStateEmployment: e_income must be > 0, got $e_income."))
        new{T}(find_sym, sep_sym, f_ss, s_ss, u_income, e_income, rematch)
    end
end

TwoStateEmployment(find_sym::Symbol, sep_sym::Symbol, f_ss::T, s_ss::T,
                   u_income::T, e_income::T, rematch::Bool) where {T<:AbstractFloat} =
    TwoStateEmployment{T}(find_sym, sep_sym, f_ss, s_ss, u_income, e_income, rematch)

function TwoStateEmployment(;
    find::Symbol=:f,
    sep::Symbol=:s,
    f_ss::Real=0.45,
    s_ss::Real=0.034,
    u_income::Real=0.4,
    e_income::Real=1.0,
    rematch::Bool=false,
)
    T = float(promote_type(typeof(f_ss), typeof(s_ss), typeof(u_income), typeof(e_income)))
    return TwoStateEmployment{T}(find, sep, T(f_ss), T(s_ss), T(u_income), T(e_income), rematch)
end

function Base.:(==)(a::TwoStateEmployment, b::TwoStateEmployment)
    return a.find_sym === b.find_sym && a.sep_sym === b.sep_sym &&
           a.f_ss == b.f_ss && a.s_ss == b.s_ss &&
           a.u_income == b.u_income && a.e_income == b.e_income &&
           a.rematch == b.rematch
end

function evaluate_transition(p::TwoStateEmployment{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    f_raw = Float64(get(inputs, p.find_sym, p.f_ss))
    s_raw = Float64(get(inputs, p.sep_sym, p.s_ss))
    f = clamp(f_raw, 1e-8, 1.0 - 1e-8)
    s = clamp(s_raw, 1e-8, 1.0 - 1e-8)
    p_eu = p.rematch ? clamp(s * (1.0 - f), 1e-8, 1.0 - 1e-8) : s
    return Float64[
        1.0 - f   f
        p_eu      1.0 - p_eu
    ]
end

function discretize_process(p::TwoStateEmployment{T}) where {T<:AbstractFloat}
    Pi = evaluate_transition(p, Dict{Symbol,Float64}(p.find_sym => Float64(p.f_ss),
                                                     p.sep_sym => Float64(p.s_ss)))
    states = Float64[Float64(p.u_income), Float64(p.e_income)]
    sd = _stationary_distribution(Pi)
    return IncomeProcess{Float64}(Pi, states, sd, :employment)
end

"""
    MarkovTransition{T<:AbstractFloat, F} <: AbstractEndogenousProcess

General user-defined endogenous Markov transition process mapping aggregate
inputs to an `n × n` row-stochastic transition matrix ``\\Pi(I_t)`` over discrete
state levels `states` (supporting multi-rung job ladders, cyclical income risk,
or custom labor-market flows).

# Fields
- `states::Vector{T}`: discrete idiosyncratic state values (length `n >= 2`).
- `inputs::Vector{Symbol}`: aggregate input symbols read by `transition_fn`.
- `transition_fn::F`: callable `inputs::AbstractDict -> AbstractMatrix` returning an `n × n` row-stochastic matrix.
- `default_inputs::Dict{Symbol,T}`: baseline steady-state aggregate inputs used by [`discretize_process`](@ref).

# Accessors
- `MarkovTransition(transition_fn; states, inputs=Symbol[], default_inputs=Dict{Symbol,Float64}())`
- `MarkovTransition(states, transition_fn; inputs=Symbol[], default_inputs=Dict{Symbol,Float64}())`

# Keyword Arguments
- `states::AbstractVector{<:Real}`: discrete idiosyncratic state values (`length >= 2`).
- `inputs::AbstractVector{Symbol}=Symbol[]`: aggregate input symbols read by `transition_fn`.
- `default_inputs::AbstractDict=Dict{Symbol,Float64}()`: baseline steady-state aggregate inputs.

# See Also
[`AbstractEndogenousProcess`](@ref), [`TwoStateEmployment`](@ref), [`evaluate_transition`](@ref)
"""
struct MarkovTransition{T<:AbstractFloat, F} <: AbstractEndogenousProcess
    states::Vector{T}
    inputs::Vector{Symbol}
    transition_fn::F
    default_inputs::Dict{Symbol,T}

    function MarkovTransition{T,F}(
        states::Vector{T}, inputs::Vector{Symbol}, transition_fn::F,
        default_inputs::Dict{Symbol,T},
    ) where {T<:AbstractFloat, F}
        length(states) >= 2 || throw(ArgumentError(
            "MarkovTransition: requires at least 2 states, got $(length(states))."))
        new{T,F}(states, inputs, transition_fn, default_inputs)
    end
end

function MarkovTransition(
    transition_fn;
    states::AbstractVector{<:Real},
    inputs::AbstractVector{Symbol}=Symbol[],
    default_inputs::AbstractDict=Dict{Symbol,Float64}(),
)
    T = float(eltype(states))
    T <: AbstractFloat || (T = Float64)
    st = collect(T, states)
    inps = collect(Symbol, inputs)
    def = Dict{Symbol,T}(Symbol(k) => T(v) for (k, v) in default_inputs)
    return MarkovTransition{T,typeof(transition_fn)}(st, inps, transition_fn, def)
end

function MarkovTransition(
    states::AbstractVector{<:Real},
    transition_fn;
    inputs::AbstractVector{Symbol}=Symbol[],
    default_inputs::AbstractDict=Dict{Symbol,Float64}(),
)
    return MarkovTransition(transition_fn; states=states, inputs=inputs, default_inputs=default_inputs)
end

function evaluate_transition(p::MarkovTransition, inputs::AbstractDict)
    eff = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in p.default_inputs)
    for (k, v) in inputs
        eff[Symbol(k)] = Float64(v)
    end
    Pi = Matrix{Float64}(p.transition_fn(eff))
    n = length(p.states)
    size(Pi) == (n, n) || throw(DimensionMismatch(
        "MarkovTransition: transition_fn returned size $(size(Pi)), expected ($n, $n)."))
    @inbounds for i in 1:n
        rs = 0.0
        for j in 1:n
            v = Pi[i, j]
            (isfinite(v) && v >= -1e-12) || throw(ArgumentError(
                "MarkovTransition: transition matrix entry ($i, $j) = $v must be finite and non-negative."))
            v < 0.0 && (Pi[i, j] = 0.0)
            rs += Pi[i, j]
        end
        rs > 0.0 || throw(ArgumentError("MarkovTransition: row $i of transition matrix sums to zero."))
        for j in 1:n
            Pi[i, j] /= rs
        end
    end
    return Pi
end

function discretize_process(p::MarkovTransition)
    Pi = evaluate_transition(p, p.default_inputs)
    st = Float64.(p.states)
    sd = _stationary_distribution(Pi)
    return IncomeProcess{Float64}(Pi, st, sd, :endogenous_markov)
end

# Connect AbstractEndogenousProcess into generic @agent (`AgentBlock`) lowering
_eval_proc_transition(p::AbstractEndogenousProcess, inputs::AbstractDict, ::Matrix{Float64}) =
    evaluate_transition(p, inputs)

# =============================================================================
# Fast-Path Endogenous-Markov Heterogeneous-Agent Block (HANK-SAM)
# =============================================================================

# Module-level serializable budget function for HANK-SAM households
function _sam_hh_budget(a::Real, e::Real, prices::AbstractDict)
    r = prices[:r]
    w = get(prices, :w, one(r))
    tau = get(prices, :tau, zero(r))
    div_inc = get(prices, :div, zero(r))
    return (one(r) + r) * a + w * e - tau + div_inc
end

"""
    EndogenousMarkovHAAgentBlock{T<:AbstractFloat, P<:AbstractEndogenousProcess, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path one-asset heterogeneous-agent block whose idiosyncratic income Markov
transition matrix ``\\Pi_t = \\Pi(I_t)`` depends smoothly on aggregate inputs
(such as job-finding rate `f` and separation rate `s`), supporting exact
endogenous-transition fake-news sequence-space Jacobians (`HasFakeNewsSSJ`),
nonlinear MIT transitions (`HasMITTransition`), and pre-GE information
decorations.

# Fields
- `name::Symbol`: unique block identifier within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `[:r, :w, :f, :s]`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `[:A, :C]`).
- `individual::IndividualProblem{T}`: household preference, budget, and borrowing-constraint specification.
- `grid::HAGrid{T}`: one-dimensional asset discretization grid.
- `process::P`: [`AbstractEndogenousProcess`](@ref) computing ``\\Pi(I_t)``.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to Jacobians before GE closure.
- `dx::T`: default finite-difference step size for fake-news SSJ differentiation.

# See Also
[`AbstractEndogenousProcess`](@ref), [`TwoStateEmployment`](@ref),
[`MarkovTransition`](@ref), [`SSJ`](@ref)
"""
struct EndogenousMarkovHAAgentBlock{
    T<:AbstractFloat,
    P<:AbstractEndogenousProcess,
    I<:AbstractInformationStructure,
} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    individual::IndividualProblem{T}
    grid::HAGrid{T}
    process::P
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::EndogenousMarkovHAAgentBlock) = b.name
block_ports(b::EndogenousMarkovHAAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::EndogenousMarkovHAAgentBlock) =
    Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::EndogenousMarkovHAAgentBlock) = b.information
block_information(b::EndogenousMarkovHAAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::EndogenousMarkovHAAgentBlock) =
    _append_info_caps((HasFakeNewsSSJ(), HasMitSSJ(), HasMITTransition(), HasGlobalVFI()), b.information)

function _endo_markov_prices(b::EndogenousMarkovHAAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    prices = Dict{Symbol,T}()
    for (k, v) in inputs
        prices[Symbol(k)] = T(v)
    end
    haskey(prices, :r) || (prices[:r] = T(get(b.params, :r_ss, 0.005)))
    haskey(prices, :w) || (prices[:w] = T(get(b.params, :w_ss, 1.0)))
    if b.process isa TwoStateEmployment
        haskey(prices, b.process.find_sym) || (prices[b.process.find_sym] = T(b.process.f_ss))
        haskey(prices, b.process.sep_sym) || (prices[b.process.sep_sym] = T(b.process.s_ss))
    elseif b.process isa MarkovTransition
        for (k, v) in b.process.default_inputs
            haskey(prices, k) || (prices[k] = T(v))
        end
    end
    return prices
end

function _endo_markov_income_at(proc::AbstractEndogenousProcess, prices::AbstractDict, ::Type{T}) where {T<:AbstractFloat}
    base_inc = discretize_process(proc)
    Pi = Matrix{T}(evaluate_transition(proc, prices))
    states = Vector{T}(base_inc.states)
    sd = _stationary_distribution(Pi)
    return IncomeProcess{T}(Pi, states, sd, base_inc.labels)
end

function _endo_markov_outcome(o::Symbol, c_pol::AbstractMatrix{T}, a_pol::AbstractMatrix{T},
                              n_pol, inc::IncomeProcess{T}) where {T<:AbstractFloat}
    if o === :U_rate || o === :u_hh
        n_a, n_e = size(a_pol)
        v = zeros(T, n_a * n_e)
        @inbounds for i in 1:n_a
            v[i] = one(T)
        end
        return v
    elseif o === :N_emp || o === :n_hh
        n_a, n_e = size(a_pol)
        v = ones(T, n_a * n_e)
        @inbounds for i in 1:n_a
            v[i] = zero(T)
        end
        return v
    end
    return _ssj_outcome_vector(o, c_pol, a_pol, n_pol, inc)
end

function _endo_markov_ha_pe(b::EndogenousMarkovHAAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    prices = _endo_markov_prices(b, inputs)
    inc = _endo_markov_income_at(b.process, prices, T)
    c_pol, a_pol, conv = _egm_solve(b.individual, b.grid, inc, prices;
                                    max_iter=1000, tol=T(1e-11))
    Lam = _build_transition_matrix(a_pol, b.grid, inc.transition)
    D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=T(1e-12))
    n_a, n_e = length(b.grid.grids[1]), length(inc.states)
    D_r = reshape(copy(D), n_a, n_e)
    n_pol = b.individual.labor !== nothing ? labor_policy(b.individual, b.grid, inc, prices, c_pol) : nothing
    policies = Dict{Symbol,Array{T}}(:consumption => c_pol, :savings => a_pol)
    n_pol === nothing || (policies[:labor] = n_pol)
    aggs = Dict{Symbol,T}(
        o => dot(_endo_markov_outcome(o, c_pol, a_pol, n_pol, inc), D)
        for o in b.outputs
    )
    V = _policy_value_fn(c_pol, a_pol, b.individual, b.grid, inc)
    ss = HASteadyState{T}(policies, D_r, V, prices, aggs, b.grid, inc, conv, 0, zero(T), zero(T))
    return aggs, ss, inc
end

function block_steady_state(b::EndogenousMarkovHAAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    aggs, _, _ = _endo_markov_ha_pe(b, inputs)
    return Dict{Symbol,Float64}(o => Float64(aggs[o]) for o in b.outputs)
end

function block_transition(b::EndogenousMarkovHAAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    ha_ss, inc_ss = if ss isa HASteadyState{T}
        ss, ss.income
    else
        in_ss = Dict{Symbol,T}()
        for inp in b.inputs
            if ss isa AbstractDict && haskey(ss, inp)
                in_ss[inp] = T(ss[inp])
            elseif haskey(input_paths, inp)
                in_ss[inp] = T(input_paths[inp][end])
            end
        end
        _, s, inc = _endo_markov_ha_pe(b, in_ss)
        s, inc
    end

    Th = T_horizon
    D = _normalized_distribution(ha_ss)
    c_store = Vector{Matrix{T}}(undef, Th)
    a_store = Vector{Matrix{T}}(undef, Th)
    Pi_store = Vector{Matrix{T}}(undef, Th)
    c_next = ha_ss.policies[:consumption]
    prices_next = copy(ha_ss.prices)
    for t in Th:-1:1
        prices_t = copy(ha_ss.prices)
        for inp in b.inputs
            haskey(input_paths, inp) && (prices_t[inp] = T(input_paths[inp][t]))
        end
        Pi_t = Matrix{T}(evaluate_transition(b.process, prices_t))
        Pi_store[t] = Pi_t
        c_now, a_now = _egm_backward_step(b.individual, b.grid, inc_ss, prices_t, c_next;
                                          prices_next=prices_next, Pi=Pi_t)
        c_store[t] = c_now
        a_store[t] = a_now
        c_next = c_now
        prices_next = prices_t
    end

    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, Th) for o in b.outputs)
    want_lab = any(_ssj_needs_labor, b.outputs)
    for t in 1:Th
        n_t = nothing
        if want_lab
            p_t = copy(ha_ss.prices)
            for inp in b.inputs
                haskey(input_paths, inp) && (p_t[inp] = T(input_paths[inp][t]))
            end
            n_t = labor_policy(b.individual, b.grid, inc_ss, p_t, c_store[t])
        end
        for o in b.outputs
            out[o][t] = Float64(dot(_endo_markov_outcome(o, c_store[t], a_store[t], n_t, inc_ss), D))
        end
        if t < Th
            D = _build_transition_matrix(a_store[t], b.grid, Pi_store[t]) * D
        end
    end
    return out
end

function _endo_markov_ssj_pair(
    ha_ss::HASteadyState{T}, ip::IndividualProblem{T}, grid::HAGrid{T},
    inc_ss::IncomeProcess{T}, proc::AbstractEndogenousProcess,
    inp::Symbol, out::Symbol, T_horizon::Int, dx_T::T,
) where {T<:AbstractFloat}
    tfn = pr -> Matrix{T}(evaluate_transition(proc, pr))
    if out === :U_rate || out === :u_hh || out === :N_emp || out === :n_hh
        # Direct fake-news for employment/unemployment indicator outcome
        Th = T_horizon
        prices_ss = copy(ha_ss.prices)
        c_pol_ss = ha_ss.policies[:consumption]
        a_pol_ss = ha_ss.policies[:savings]
        D_ss = _normalized_distribution(ha_ss)
        Pi_ss = tfn(prices_ss)
        Lambda_ss = _build_transition_matrix(a_pol_ss, grid, Pi_ss)
        y_out_ss = _endo_markov_outcome(out, c_pol_ss, a_pol_ss, nothing, inc_ss)
        curlyE = Vector{Vector{T}}(undef, Th)
        curlyE[1] = copy(y_out_ss)
        for u in 2:Th
            curlyE[u] = Lambda_ss' * curlyE[u - 1]
        end
        prices_p = copy(prices_ss); prices_p[inp] += dx_T
        prices_m = copy(prices_ss); prices_m[inp] -= dx_T
        Pi_p = tfn(prices_p); Pi_m = tfn(prices_m)
        inv2dx = inv(T(2) * dx_T)
        dD = Vector{Vector{T}}(undef, Th)
        c_cp = c_pol_ss; c_cm = c_pol_ss
        for s in 1:Th
            pr_p = s == 1 ? prices_p : prices_ss
            pr_m = s == 1 ? prices_m : prices_ss
            Pip = s == 1 ? Pi_p : Pi_ss
            Pim = s == 1 ? Pi_m : Pi_ss
            cp, ap = _egm_backward_step(ip, grid, inc_ss, pr_p, c_cp; Pi=Pip)
            cm, am = _egm_backward_step(ip, grid, inc_ss, pr_m, c_cm; Pi=Pim)
            dD[s] = (_build_transition_matrix(ap, grid, Pip) * D_ss .-
                     _build_transition_matrix(am, grid, Pim) * D_ss) .* inv2dx
            c_cp = cp; c_cm = cm
        end
        F = zeros(T, Th, Th)
        @inbounds for t in 2:Th
            e = curlyE[t - 1]
            for s in 1:Th
                F[t, s] = dot(e, dD[s])
            end
        end
        J = zeros(T, Th, Th)
        @inbounds for t in 2:Th
            J[t, 1] = F[t, 1]
            for s in 2:Th
                J[t, s] = J[t - 1, s - 1] + F[t, s]
            end
        end
        return Matrix{Float64}(J)
    end
    M = _ssj_jacobian(ha_ss, ip, grid, inc_ss, inp, out;
                      T_horizon=T_horizon, dx=dx_T,
                      transition_fn=tfn, central=true)
    return Matrix{Float64}(M)
end

function block_jacobian(b::EndogenousMarkovHAAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    ha_ss, inc_ss = if ss isa HASteadyState{T}
        ss, ss.income
    else
        in_ss = Dict{Symbol,T}()
        if inputs !== nothing
            for inp in b.inputs
                haskey(inputs, inp) && (in_ss[inp] = T(inputs[inp]))
            end
        end
        _, s, inc = _endo_markov_ha_pe(b, in_ss)
        s, inc
    end
    pairs = Tuple{Symbol,Symbol}[(o, i) for o in b.outputs for i in b.inputs]
    mats = Vector{Matrix{Float64}}(undef, length(pairs))
    dx_T = T(eps)
    ip_loc = b.individual
    grid_loc = b.grid
    proc_loc = b.process
    info_loc = b.information
    _parallel_for(length(pairs); greedy=true) do idx
        o, i = pairs[idx]
        Mf = _endo_markov_ssj_pair(ha_ss, ip_loc, grid_loc, inc_ss, proc_loc, i, o, T_horizon, dx_T)
        mats[idx] = info_loc isa FullInformation ? Mf : Matrix{Float64}(apply_information(Mf, info_loc))
    end
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (idx, oi) in enumerate(pairs)
        out[oi] = mats[idx]
    end
    return out
end

function _block_fire_jacobian(blk::EndogenousMarkovHAAgentBlock{T,P}, T_horizon::Int;
                              inputs, params, ss, eps) where {T<:AbstractFloat, P<:AbstractEndogenousProcess}
    b_fi = EndogenousMarkovHAAgentBlock{T,P,FullInformation}(
        blk.name, blk.inputs, blk.outputs, blk.individual, blk.grid,
        blk.process, blk.params, FullInformation(), blk.dx)
    return block_jacobian(b_fi, T_horizon; inputs=inputs, params=params, ss=ss, eps=eps)
end

# =============================================================================
# Part A: Modular RA-DMP & NK-SAM EquationBlock Primitives
# =============================================================================

"""
    cobb_douglas_matching_block(; mu=1.355, alpha_m=0.72, name=:matching,
                                  dag_ports=false) -> EquationBlock

Composable Cobb–Douglas matching-function block defining matches
``m_t = \\mu u_t^{\\alpha_m} v_t^{1 - \\alpha_m}``, labor-market tightness
``\\theta_t = v_t / u_t``, job-finding rate ``f_t = m_t / u_t``, and
vacancy-filling rate ``q_t = m_t / v_t``.

Pass `dag_ports=true` when composing inside a sequence-space HANK-SAM DAG;
keep `dag_ports=false` (default) when composing flat simultaneous RA-DMP /
NK-SAM DSGE economies.

# Keyword Arguments
- `mu::Real=1.355`: matching-efficiency scale parameter (`mu > 0`).
- `alpha_m::Real=0.72`: unemployment elasticity of matches in `(0, 1)`.
- `name::Symbol=:matching`: block identifier in the composed [`Economy`](@ref).
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# See Also
[`drw_matching_block`](@ref), [`check_matching_probabilities`](@ref),
[`dmp_labor_flow_block`](@ref), [`dmp_job_creation_block`](@ref)
"""
function cobb_douglas_matching_block(;
    mu::Real=1.355,
    alpha_m::Real=0.72,
    name::Symbol=:matching,
    dag_ports::Bool=false,
)
    mu > 0 || throw(ArgumentError("cobb_douglas_matching_block: mu must be > 0, got $mu."))
    (0 < alpha_m < 1) || throw(ArgumentError("cobb_douglas_matching_block: alpha_m must lie in (0, 1), got $alpha_m."))
    inps = dag_ports ? Symbol[:u, :v] : Symbol[]
    outs = dag_ports ? Symbol[:m, :theta, :f, :q] : Symbol[]
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[:mu => Float64(mu), :alpha_m => Float64(alpha_m)],
        variables=Symbol[:u, :v, :m, :theta, :f, :q],
        equations=Any[
            :matches      => :(m[t] = mu * u[t]^alpha_m * v[t]^(1.0 - alpha_m)),
            :tightness    => :(theta[t] * u[t] = v[t]),
            :job_finding  => :(f[t] * u[t] = m[t]),
            :vacancy_fill => :(q[t] * v[t] = m[t]),
        ],
    )
end

"""
    drw_matching_block(; nu=1.27, name=:matching, dag_ports=false) -> EquationBlock

Den Haan, Ramey & Watson (2000) probability-bounded matching-function block
```math
m_t = \\frac{u_t v_t}{(u_t^\\nu + v_t^\\nu)^{1/\\nu}} \\in [0, \\min(u_t, v_t)],
```
guaranteeing valid probabilities ``f_t = (1 + \\theta_t^{-\\nu})^{-1/\\nu} \\in (0, 1)``
and ``q_t = (1 + \\theta_t^\\nu)^{-1/\\nu} \\in (0, 1)`` globally without clipping
discontinuities.

# Keyword Arguments
- `nu::Real=1.27`: Den Haan–Ramey–Watson matching curvature parameter (`nu > 0`).
- `name::Symbol=:matching`: block identifier in the composed [`Economy`](@ref).
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# References
- Den Haan, Wouter J., Garey Ramey, and Joel Watson. 2000. "Job Destruction and
  Propagation of Shocks." *American Economic Review* 90 (3): 482–498.

# See Also
[`cobb_douglas_matching_block`](@ref), [`dmp_labor_flow_block`](@ref),
[`dmp_job_creation_block`](@ref)
"""
function drw_matching_block(;
    nu::Real=1.27,
    name::Symbol=:matching,
    dag_ports::Bool=false,
)
    nu > 0 || throw(ArgumentError("drw_matching_block: nu must be > 0, got $nu."))
    inps = dag_ports ? Symbol[:u, :v] : Symbol[]
    outs = dag_ports ? Symbol[:m, :theta, :f, :q] : Symbol[]
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[:nu => Float64(nu)],
        variables=Symbol[:u, :v, :m, :theta, :f, :q],
        equations=Any[
            :matches      => :(m[t] = (u[t] * v[t]) / (u[t]^nu + v[t]^nu)^(1.0 / nu)),
            :tightness    => :(theta[t] * u[t] = v[t]),
            :job_finding  => :(f[t] = (1.0 + theta[t]^(-nu))^(-1.0 / nu)),
            :vacancy_fill => :(q[t] = (1.0 + theta[t]^nu)^(-1.0 / nu)),
        ],
    )
end

"""
    check_matching_probabilities(f_path::AbstractVector, q_path::AbstractVector;
                                 warn=true) -> NamedTuple

Validate that simulated job-finding (`f_path`) and vacancy-filling (`q_path`)
probabilities remain inside `[0, 1]`, emitting a single summary warning when
Cobb–Douglas linearization or large shocks breach probability bounds.

# Keyword Arguments
- `warn::Bool=true`: emit a summary `@warn` when any entry lies outside `[0, 1]`.

# Returns
- `NamedTuple{(:valid, :n_f_violations, :n_q_violations, :f_range, :q_range)}`
"""
function check_matching_probabilities(
    f_path::AbstractVector{<:Real},
    q_path::AbstractVector{<:Real};
    warn::Bool=true,
)
    nf = count(x -> !isfinite(x) || x < 0.0 || x > 1.0, f_path)
    nq = count(x -> !isfinite(x) || x < 0.0 || x > 1.0, q_path)
    f_rng = isempty(f_path) ? (NaN, NaN) : (Float64(minimum(f_path)), Float64(maximum(f_path)))
    q_rng = isempty(q_path) ? (NaN, NaN) : (Float64(minimum(q_path)), Float64(maximum(q_path)))
    ok = (nf == 0 && nq == 0)
    if !ok && warn
        @warn "Matching probabilities breached [0, 1] ($nf f-violations, $nq q-violations); consider `drw_matching_block()` for globally bounded matching probabilities." f_range=f_rng q_range=q_rng
    end
    return (valid=ok, n_f_violations=nf, n_q_violations=nq, f_range=f_rng, q_range=q_rng)
end

"""
    dmp_labor_flow_block(; s_bar=0.034, endogenous_separation=false,
                           sep_elasticity=1.5, name=:labor_flow,
                           dag_ports=false) -> EquationBlock

Composable search-and-matching labor-flow block tracking beginning-of-period
job-seekers ``u_t = 1 - (1 - s_t) n_{t-1}``, post-matching employment
``n_t = (1 - s_t) n_{t-1} + m_t``, and exogenous or Mortensen–Pissarides (1994)
endogenous countercyclical job separation ``s_t``.

# Keyword Arguments
- `s_bar::Real=0.034`: baseline steady-state separation probability in `(0, 1)`.
- `endogenous_separation::Bool=false`: if `true`, makes `s[t]` vary smoothly with match value `J[t]` around steady state (Mortensen–Pissarides 1994 threshold channel).
- `sep_elasticity::Real=1.5`: semi-elasticity of endogenous separation with respect to match value when `endogenous_separation=true`.
- `name::Symbol=:labor_flow`: block identifier in the composed [`Economy`](@ref).
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# See Also
[`cobb_douglas_matching_block`](@ref), [`drw_matching_block`](@ref),
[`dmp_job_creation_block`](@ref)
"""
function dmp_labor_flow_block(;
    s_bar::Real=0.034,
    endogenous_separation::Bool=false,
    sep_elasticity::Real=1.5,
    name::Symbol=:labor_flow,
    dag_ports::Bool=false,
)
    (0 < s_bar < 1) || throw(ArgumentError("dmp_labor_flow_block: s_bar must lie in (0, 1), got $s_bar."))
    inps = dag_ports ? Symbol[:m] : Symbol[]
    outs = dag_ports ? Symbol[:u, :n, :s] : Symbol[]
    if endogenous_separation
        return EquationBlock(
            name;
            inputs=inps,
            outputs=outs,
            params=Any[:s_bar => Float64(s_bar), :sep_elast => Float64(sep_elasticity)],
            variables=Symbol[:u, :n, :m, :s, :J, :mpl],
            equations=Any[
                :unemployment => :(u[t] = 1.0 - (1.0 - s[t]) * n[t - 1]),
                :employment   => :(n[t] = (1.0 - s[t]) * n[t - 1] + m[t]),
                :separation   => :(s[t] = s_bar * exp(-sep_elast * (mpl[t] - 1.0))),
            ],
        )
    end
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[:s_bar => Float64(s_bar)],
        variables=Symbol[:u, :n, :m, :s],
        equations=Any[
            :unemployment => :(u[t] = 1.0 - (1.0 - s[t]) * n[t - 1]),
            :employment   => :(n[t] = (1.0 - s[t]) * n[t - 1] + m[t]),
            :separation   => :(s[t] = s_bar),
        ],
    )
end

"""
    dmp_job_creation_block(; kappa_v=0.213, beta=0.99, vacancy_zlb=false,
                             use_sdf=false, name=:job_creation,
                             dag_ports=false) -> EquationBlock

Composable DMP free-entry job-creation block defining the firm match value
``J_t = \\text{mpl}_t - w_t + \\beta (1 - s_{t+1}) \\mathbb{E}_t[J_{t+1}]`` and
vacancy posting condition ``\\kappa_v = q_t J_t``.

When `vacancy_zlb=true`, registers the unified `@constraints` complementarity
`(v[t] >= 0.0) ⟂ :free_entry` for global crisis zero-vacancy dynamics
(Petrosky-Nadeau & Zhang 2017).

# Keyword Arguments
- `kappa_v::Real=0.213`: per-period vacancy posting cost (`kappa_v > 0`).
- `beta::Real=0.99`: firm subjective discount factor in `(0, 1)`.
- `vacancy_zlb::Bool=false`: attach non-negativity complementarity `(v[t] >= 0) ⟂ :free_entry`.
- `use_sdf::Bool=false`: multiply continuation value by time-varying stochastic discount factor `sdf[t + 1]` instead of constant `beta`.
- `name::Symbol=:job_creation`: block identifier in the composed [`Economy`](@ref).
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# See Also
[`nash_wage_block`](@ref), [`hall_wage_norm_block`](@ref),
[`gertler_trigari_wage_block`](@ref), [`cet_alternating_offer_wage_block`](@ref)
"""
function dmp_job_creation_block(;
    kappa_v::Real=0.213,
    beta::Real=0.99,
    vacancy_zlb::Bool=false,
    use_sdf::Bool=false,
    name::Symbol=:job_creation,
    dag_ports::Bool=false,
)
    kappa_v > 0 || throw(ArgumentError("dmp_job_creation_block: kappa_v must be > 0, got $kappa_v."))
    (0 < beta < 1) || throw(ArgumentError("dmp_job_creation_block: beta must lie in (0, 1), got $beta."))
    inps = dag_ports ? Symbol[:mpl, :w, :q, :s] : Symbol[]
    outs = dag_ports ? Symbol[:J] : Symbol[]
    vars = use_sdf ? Symbol[:J, :mpl, :w, :q, :s, :v, :sdf] : Symbol[:J, :mpl, :w, :q, :s, :v]
    j_eq = use_sdf ?
        :(J[t] = mpl[t] - w[t] + sdf[t + 1] * (1.0 - s[t + 1]) * J[t + 1]) :
        :(J[t] = mpl[t] - w[t] + beta * (1.0 - s[t + 1]) * J[t + 1])
    cons = ConstraintIR[]
    if vacancy_zlb
        push!(cons, ConstraintIR(:vacancy_zlb, :complementarity,
                                 sym_var(:v, 0), :>=, sym_const(0.0);
                                 target_eq=:free_entry))
    end
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[:kappa_v => Float64(kappa_v), :beta => Float64(beta)],
        variables=vars,
        equations=Any[
            :free_entry => :(kappa_v = q[t] * J[t]),
            :job_value  => j_eq,
        ],
        constraints=cons,
    )
end

"""
    nash_wage_block(; eta=0.72, b_ui=0.40, kappa_v=0.213,
                      name=:wage, dag_ports=false) -> EquationBlock

Continuous period-by-period Nash wage-bargaining block:
```math
w_t = \\eta (\\text{mpl}_t + \\kappa_v \\theta_t) + (1 - \\eta) b_{\\text{ui}}
```
covering both Shimer (2005; ``\\eta = 0.72, b = 0.40``) and Hagedorn &
Manovskii (2008; ``\\eta = 0.052, b = 0.955``) calibrations.

# Keyword Arguments
- `eta::Real=0.72`: worker Nash bargaining power in `(0, 1)`.
- `b_ui::Real=0.40`: worker flow unemployment / outside-option value.
- `kappa_v::Real=0.213`: vacancy posting cost entering hiring-cost savings.
- `name::Symbol=:wage`: block identifier.
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# See Also
[`hall_wage_norm_block`](@ref), [`gertler_trigari_wage_block`](@ref),
[`cet_alternating_offer_wage_block`](@ref)
"""
function nash_wage_block(;
    eta::Real=0.72,
    b_ui::Real=0.40,
    kappa_v::Real=0.213,
    name::Symbol=:wage,
    dag_ports::Bool=false,
)
    (0 < eta < 1) || throw(ArgumentError("nash_wage_block: eta must lie in (0, 1), got $eta."))
    inps = dag_ports ? Symbol[:mpl, :theta] : Symbol[]
    outs = dag_ports ? Symbol[:w] : Symbol[]
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[:eta => Float64(eta), :b_ui => Float64(b_ui), :kappa_v => Float64(kappa_v)],
        variables=Symbol[:w, :mpl, :theta],
        equations=Any[
            :wage => :(w[t] = eta * (mpl[t] + kappa_v * theta[t]) + (1.0 - eta) * b_ui),
        ],
    )
end

"""
    hall_wage_norm_block(; gamma_w=0.80, w_norm=nothing, eta=0.50,
                           b_ui=0.40, kappa_v=0.213, name=:wage,
                           dag_ports=false) -> EquationBlock

Hall (2005) sticky real-wage norm / social-custom block:
```math
w_t = \\gamma_w w_{\\text{norm}, t} + (1 - \\gamma_w)\\bigl[\\eta(\\text{mpl}_t + \\kappa_v \\theta_t) + (1 - \\eta) b_{\\text{ui}}\\bigr],
```
where ``w_{\\text{norm}, t} = w_{t-1}`` when `w_norm === nothing` (adaptive social
norm preserving the Nash steady state) or a fixed constant `w_norm`.

# Keyword Arguments
- `gamma_w::Real=0.80`: weight on the sticky wage norm in `[0, 1)`.
- `w_norm::Union{Nothing,Real}=nothing`: fixed wage norm level (`nothing` uses `w[t - 1]`).
- `eta::Real=0.50`: worker Nash bargaining share in `(0, 1)`.
- `b_ui::Real=0.40`: unemployment outside-option value.
- `kappa_v::Real=0.213`: vacancy posting cost.
- `name::Symbol=:wage`: block identifier.
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# References
- Hall, Robert E. 2005. "Employment Fluctuations with Equilibrium Wage
  Stickiness." *American Economic Review* 95 (1): 50–65.

# See Also
[`nash_wage_block`](@ref), [`gertler_trigari_wage_block`](@ref),
[`cet_alternating_offer_wage_block`](@ref)
"""
function hall_wage_norm_block(;
    gamma_w::Real=0.80,
    w_norm::Union{Nothing,Real}=nothing,
    eta::Real=0.50,
    b_ui::Real=0.40,
    kappa_v::Real=0.213,
    name::Symbol=:wage,
    dag_ports::Bool=false,
)
    (0 <= gamma_w < 1) || throw(ArgumentError("hall_wage_norm_block: gamma_w must lie in [0, 1), got $gamma_w."))
    (0 < eta < 1) || throw(ArgumentError("hall_wage_norm_block: eta must lie in (0, 1), got $eta."))
    inps = dag_ports ? Symbol[:mpl, :theta] : Symbol[]
    outs = dag_ports ? Symbol[:w] : Symbol[]
    ps = Any[:gamma_w => Float64(gamma_w), :eta => Float64(eta),
             :b_ui => Float64(b_ui), :kappa_v => Float64(kappa_v)]
    eq = if w_norm === nothing
        :(w[t] = gamma_w * w[t - 1] + (1.0 - gamma_w) * (eta * (mpl[t] + kappa_v * theta[t]) + (1.0 - eta) * b_ui))
    else
        push!(ps, :w_norm => Float64(w_norm))
        :(w[t] = gamma_w * w_norm + (1.0 - gamma_w) * (eta * (mpl[t] + kappa_v * theta[t]) + (1.0 - eta) * b_ui))
    end
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=ps,
        variables=Symbol[:w, :mpl, :theta],
        equations=Any[:wage => eq],
    )
end

"""
    gertler_trigari_wage_block(; lambda_w=0.75, eta=0.50, b_ui=0.70,
                                 beta=0.99, s_bar=0.034, kappa_v=0.213,
                                 name=:wage, dag_ports=false) -> EquationBlock

Gertler & Trigari (2009) Calvo staggered multi-period Nash wage-bargaining block:
each period a fraction ``1 - \\lambda_w`` of matches renegotiate to the
forward-looking contract wage ``w_t^*``, while existing wages persist at
``w_t = \\lambda_w w_{t-1} + (1 - \\lambda_w) w_t^*``.

# Keyword Arguments
- `lambda_w::Real=0.75`: probability that a match wage does not renegotiate in `[0, 1)`.
- `eta::Real=0.50`: worker Nash bargaining share in `(0, 1)`.
- `b_ui::Real=0.70`: unemployment outside-option value.
- `beta::Real=0.99`: discount factor.
- `s_bar::Real=0.034`: steady-state separation probability.
- `kappa_v::Real=0.213`: vacancy posting cost.
- `name::Symbol=:wage`: block identifier.
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# References
- Gertler, Mark, and Antonella Trigari. 2009. "Unemployment Fluctuations with
  Staggered Nash Wage Bargaining." *Journal of Political Economy* 117 (1): 38–86.

# See Also
[`nash_wage_block`](@ref), [`hall_wage_norm_block`](@ref),
[`cet_alternating_offer_wage_block`](@ref)
"""
function gertler_trigari_wage_block(;
    lambda_w::Real=0.75,
    eta::Real=0.50,
    b_ui::Real=0.70,
    beta::Real=0.99,
    s_bar::Real=0.034,
    kappa_v::Real=0.213,
    name::Symbol=:wage,
    dag_ports::Bool=false,
)
    (0 <= lambda_w < 1) || throw(ArgumentError("gertler_trigari_wage_block: lambda_w must lie in [0, 1), got $lambda_w."))
    (0 < eta < 1) || throw(ArgumentError("gertler_trigari_wage_block: eta must lie in (0, 1), got $eta."))
    inps = dag_ports ? Symbol[:mpl, :theta] : Symbol[]
    outs = dag_ports ? Symbol[:w, :w_star] : Symbol[]
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[
            :lambda_w => Float64(lambda_w),
            :eta      => Float64(eta),
            :b_ui     => Float64(b_ui),
            :beta     => Float64(beta),
            :s_bar    => Float64(s_bar),
            :kappa_v  => Float64(kappa_v),
        ],
        variables=Symbol[:w, :w_star, :mpl, :theta],
        equations=Any[
            :wage       => :(w[t] = lambda_w * w[t - 1] + (1.0 - lambda_w) * w_star[t]),
            :wage_reset => :(w_star[t] = (1.0 - beta * (1.0 - s_bar) * lambda_w) * (eta * (mpl[t] + kappa_v * theta[t]) + (1.0 - eta) * b_ui) + beta * (1.0 - s_bar) * lambda_w * w_star[t + 1]),
        ],
    )
end

"""
    cet_alternating_offer_wage_block(; gamma_ao=0.04, delta_ao=0.05,
                                       b_ui=0.70, beta=0.99,
                                       name=:wage, dag_ports=false) -> EquationBlock

Christiano, Eichenbaum & Trabandt (2016) alternating-offer wage-bargaining block
(building on Hall & Milgrom 2008), replacing continuous Nash threat points with
subgame-perfect alternating offers featuring firm counteroffer delay cost
`gamma_ao` and per-round exogenous breakdown probability `delta_ao`.

# Keyword Arguments
- `gamma_ao::Real=0.04`: firm per-round counteroffer delay cost (`gamma_ao >= 0`).
- `delta_ao::Real=0.05`: per-round exogenous bargaining breakdown probability in `(0, 1)`.
- `b_ui::Real=0.70`: worker flow outside-option payoff during unemployment/delay.
- `beta::Real=0.99`: discount factor in `(0, 1)`.
- `name::Symbol=:wage`: block identifier.
- `dag_ports::Bool=false`: expose acyclic DAG `@inputs`/`@outputs` ports.

# References
- Christiano, Lawrence J., Martin S. Eichenbaum, and Mathias Trabandt. 2016.
  "Unemployment and Business Cycles." *Econometrica* 84 (4): 1523–1569.
- Hall, Robert E., and Paul R. Milgrom. 2008. "The Limited Influence of
  Unemployment on the Wage Bargain." *American Economic Review* 98 (4): 1653–1674.

# See Also
[`nash_wage_block`](@ref), [`hall_wage_norm_block`](@ref),
[`gertler_trigari_wage_block`](@ref)
"""
function cet_alternating_offer_wage_block(;
    gamma_ao::Real=0.04,
    delta_ao::Real=0.05,
    b_ui::Real=0.70,
    beta::Real=0.99,
    name::Symbol=:wage,
    dag_ports::Bool=false,
)
    gamma_ao >= 0 || throw(ArgumentError("cet_alternating_offer_wage_block: gamma_ao must be >= 0, got $gamma_ao."))
    (0 < delta_ao < 1) || throw(ArgumentError("cet_alternating_offer_wage_block: delta_ao must lie in (0, 1), got $delta_ao."))
    inps = dag_ports ? Symbol[:J, :f, :s] : Symbol[]
    outs = dag_ports ? Symbol[:w, :S_w] : Symbol[]
    return EquationBlock(
        name;
        inputs=inps,
        outputs=outs,
        params=Any[
            :gamma_ao => Float64(gamma_ao),
            :delta_ao => Float64(delta_ao),
            :b_ui     => Float64(b_ui),
            :beta     => Float64(beta),
        ],
        variables=Symbol[:w, :S_w, :J, :f, :s],
        equations=Any[
            :ao_split => :(S_w[t] = (1.0 - delta_ao) * J[t] + (2.0 - delta_ao) * gamma_ao),
            :wage     => :(S_w[t] = w[t] - b_ui + beta * (1.0 - s[t + 1] - delta_ao * f[t + 1]) * S_w[t + 1]),
        ],
    )
end
