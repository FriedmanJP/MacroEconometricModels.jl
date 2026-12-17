# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Zero-`eval` [`TapeKernel`](@ref)-backed lowering and execution for domain-agnostic
[`AgentBlock`](@ref)s (1-asset/2-asset HA, continuous-time HJB-KFE, finite-age
OLG, discrete-continuous DCEGM, and generic non-convex optimization) plus
fast-path [`AbstractAgentBlock`](@ref) adapters for [`Presets`](@ref) (`DSL-03`, #999).
"""

# =============================================================================
# Open-World Process Discretization Protocol Implementations
# =============================================================================

function discretize_process(p::RouwenhorstProcess{T}) where {T<:AbstractFloat}
    raw = rouwenhorst(Float64(p.rho), Float64(p.sigma), p.n; sigma_is=p.sigma_is)
    if p.normalize_mean
        e = exp.(raw.states)
        e ./= dot(raw.stationary_dist, e)
        return IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
    end
    return raw
end

function discretize_process(p::TauchenProcess{T}) where {T<:AbstractFloat}
    raw = tauchen(Float64(p.rho), Float64(p.sigma), p.n; m=Float64(p.m), sigma_is=p.sigma_is)
    if p.normalize_mean
        e = exp.(raw.states)
        e ./= dot(raw.stationary_dist, e)
        return IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
    end
    return raw
end

function discretize_process(p::DiscreteMarkov{T}) where {T<:AbstractFloat}
    return IncomeProcess{Float64}(
        Matrix{Float64}(p.transition),
        Vector{Float64}(p.states),
        Vector{Float64}(p.stationary_dist),
        :income,
    )
end

function discretize_process(p::UniformProcess{T}) where {T<:AbstractFloat}
    n = p.n
    lo, hi = Float64(p.low), Float64(p.high)
    states = n == 1 ? Float64[0.5 * (lo + hi)] :
             Float64[lo + (hi - lo) * (i - 0.5) / n for i in 1:n]
    P = fill(1.0 / n, n, n)
    sd = fill(1.0 / n, n)
    return IncomeProcess{Float64}(P, states, sd, :uniform)
end

function discretize_process(p::PoissonJump{T}) where {T<:AbstractFloat}
    return CTPoissonIncome{Float64}(Vector{Float64}(p.states), Vector{Float64}(p.rates))
end

# =============================================================================
# Shared Zero-Eval TapeKernel Helpers for Generic AgentBlock Lowering
# =============================================================================

function _agent_rewrite_symexpr(se::SymExpr, var_idx::Dict{Symbol,Int},
                                param_idx::Dict{Symbol,Int})::SymExpr
    if se.kind === :const
        return se
    elseif se.kind === :ident
        s = se.val::Symbol
        if haskey(var_idx, s)
            return sym_var(s, 0)
        elseif haskey(param_idx, s)
            return sym_param(s)
        elseif s === :pi || s === :π
            return sym_const(Float64(pi))
        elseif s === :ℯ
            return sym_const(Float64(ℯ))
        else
            throw(SpecificationError(
                "AgentBlock: undeclared identifier `:$s` in expression.";
                context="AgentBlock"))
        end
    elseif se.kind === :ref
        s, _ = se.val::Tuple{Symbol,Int}
        if haskey(var_idx, s)
            return sym_var(s, 0)
        elseif haskey(param_idx, s)
            return sym_param(s)
        else
            throw(SpecificationError(
                "AgentBlock: undeclared reference `:$s` in expression.";
                context="AgentBlock"))
        end
    elseif se.kind === :var
        s, _ = se.val::Tuple{Symbol,Int}
        haskey(var_idx, s) && return sym_var(s, 0)
        haskey(param_idx, s) && return sym_param(s)
        throw(SpecificationError("AgentBlock: undeclared variable `:$s`."; context="AgentBlock"))
    elseif se.kind === :param
        return se
    elseif se.kind === :call
        return sym_call(se.val::Symbol, SymExpr[_agent_rewrite_symexpr(a, var_idx, param_idx) for a in se.args])
    elseif se.kind === :expect
        return _agent_rewrite_symexpr(se.args[1], var_idx, param_idx)
    end
    return se
end

function _compile_agent_scalar_tape(se::SymExpr, var_idx::Dict{Symbol,Int},
                                    param_idx::Dict{Symbol,Int})::TapeKernel
    rw = _agent_rewrite_symexpr(se, var_idx, param_idx)
    return compile_tape(SymExpr[rw], var_idx, Dict{Symbol,Int}(), param_idx;
                        n_endog=length(var_idx), n_exog=0, n_params=length(param_idx))
end

@inline function _eval_agent_tape(
    k::TapeKernel,
    v::Vector{Float64},
    θ::Vector{Float64},
    regs::Vector{Float64},
)::Float64
    ops = k.ops
    consts = k.consts
    out = 0.0
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            out = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, v, v, v, _EMPTY_FLOAT64_VEC, θ)
        end
    end
    return out
end

@inline function _eval_agent_tape(k::TapeKernel, v::AbstractVector{T}, θ::AbstractVector{Float64}) where {T}
    F = Vector{T}(undef, 1)
    residual!(F, k, v, v, v, _EMPTY_FLOAT64_VEC, θ)
    return @inbounds F[1]
end

struct _CompiledAgentBlockKernels
    pnames::Vector{Symbol}
    pidx::Dict{Symbol,Int}
    derived_kernels::Vector{Tuple{Int,TapeKernel}}
    discount_kernel::Union{Nothing,TapeKernel}
    vnames::Vector{Symbol}
    vidx::Dict{Symbol,Int}
    flow_kernel::Union{Nothing,TapeKernel}
    trans_kernels::Vector{Pair{Symbol,TapeKernel}}
    zero_trans_kernel::TapeKernel
    ctrl_or_state_trans_kernel::Union{Nothing,TapeKernel}
    terminal_kernel::Union{Nothing,TapeKernel}
    agg_kernels::Vector{Pair{Symbol,TapeKernel}}
    max_regs::Int
end

function _agent_collect_pnames(ir::AgentBlockIR, params::AbstractDict)::Vector{Symbol}
    pnames = Symbol[]
    seen = Set{Symbol}()
    for p in ir.parameters
        if !(p.name in seen)
            push!(pnames, p.name)
            push!(seen, p.name)
        end
    end
    extra = Symbol[]
    for k in keys(params)
        sk = Symbol(k)
        if !(sk in seen)
            push!(extra, sk)
            push!(seen, sk)
        end
    end
    if !isempty(extra)
        sort!(extra)
        append!(pnames, extra)
    end
    return pnames
end

function _build_compiled_agent_kernels(ir::AgentBlockIR, pnames::Vector{Symbol})::_CompiledAgentBlockKernels
    pidx = Dict{Symbol,Int}(pnames[i] => i for i in eachindex(pnames))
    empty_vidx = Dict{Symbol,Int}()
    max_regs = 1

    derived_kernels = Tuple{Int,TapeKernel}[]
    for p in ir.parameters
        if p.derived_expr !== nothing
            kd = _compile_agent_scalar_tape(p.derived_expr, empty_vidx, pidx)
            max_regs = max(max_regs, kd.n_regs)
            push!(derived_kernels, (pidx[p.name], kd))
        end
    end

    discount_kernel = if ir.discount === nothing
        nothing
    else
        kdisc = _compile_agent_scalar_tape(ir.discount, empty_vidx, pidx)
        max_regs = max(max_regs, kdisc.n_regs)
        kdisc
    end

    vnames, vidx = _agent_symbol_table(ir)
    flow_kernel = if ir.flow === nothing
        nothing
    else
        kf = _compile_agent_scalar_tape(ir.flow, vidx, pidx)
        max_regs = max(max_regs, kf.n_regs)
        kf
    end

    trans_kernels = Pair{Symbol,TapeKernel}[]
    for (tname, tse) in ir.transitions
        kt = _compile_agent_scalar_tape(tse, vidx, pidx)
        max_regs = max(max_regs, kt.n_regs)
        push!(trans_kernels, tname => kt)
    end
    zero_trans_kernel = _compile_agent_scalar_tape(sym_const(0.0), vidx, pidx)
    max_regs = max(max_regs, zero_trans_kernel.n_regs)

    cstates = [s for s in ir.states if !s.discrete]
    ctrl_or_state_trans_kernel = if isempty(ir.transitions) && !isempty(cstates)
        fb_se = sym_ident(isempty(ir.controls) ? cstates[1].name : ir.controls[1])
        kcs = _compile_agent_scalar_tape(fb_se, vidx, pidx)
        max_regs = max(max_regs, kcs.n_regs)
        kcs
    else
        nothing
    end

    terminal_kernel = if ir.terminal === nothing
        nothing
    else
        kterm = _compile_agent_scalar_tape(ir.terminal, vidx, pidx)
        max_regs = max(max_regs, kterm.n_regs)
        kterm
    end

    agg_kernels = Pair{Symbol,TapeKernel}[]
    for (oname, agg_se) in ir.aggregates
        ka = _compile_agent_scalar_tape(agg_se, vidx, pidx)
        max_regs = max(max_regs, ka.n_regs)
        push!(agg_kernels, oname => ka)
    end

    return _CompiledAgentBlockKernels(
        pnames, pidx, derived_kernels, discount_kernel,
        vnames, vidx, flow_kernel, trans_kernels,
        zero_trans_kernel, ctrl_or_state_trans_kernel,
        terminal_kernel, agg_kernels, max_regs,
    )
end

function _get_compiled_agent_kernels(b::AgentBlock, params::AbstractDict)::_CompiledAgentBlockKernels
    pnames = _agent_collect_pnames(b.ir, params)
    cache = b.kernel_cache
    c = @atomic :acquire cache.payload
    if c !== nothing
        ck = c::_CompiledAgentBlockKernels
        ck.pnames == pnames && return ck
    end
    return lock(cache.lock) do
        c2 = @atomic :monotonic cache.payload
        if c2 !== nothing
            ck2 = c2::_CompiledAgentBlockKernels
            ck2.pnames == pnames && return ck2
        end
        built = _build_compiled_agent_kernels(b.ir, pnames)
        @atomic :release cache.payload = built
        return built
    end
end

function _agent_eval_params(
    ir::AgentBlockIR,
    ck::_CompiledAgentBlockKernels,
    params::AbstractDict,
    regs::Vector{Float64},
)::Vector{Float64}
    pnames = ck.pnames
    np = length(pnames)
    θ = zeros(Float64, np)
    pidx = ck.pidx
    for p in ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            θ[pidx[p.name]] = p.value
        end
    end
    for (k, v) in params
        θ[pidx[Symbol(k)]] = Float64(v)
    end
    for (dst_idx, kd) in ck.derived_kernels
        θ[dst_idx] = _eval_agent_tape(kd, _EMPTY_FLOAT64_VEC, θ, regs)
    end
    return θ
end

function _agent_eval_discount(
    ir::AgentBlockIR,
    ck::_CompiledAgentBlockKernels,
    θ::Vector{Float64},
    regs::Vector{Float64},
)::Float64
    ck.discount_kernel === nothing && return ir.clock === :continuous ? 0.05 : 0.96
    return _eval_agent_tape(ck.discount_kernel::TapeKernel, _EMPTY_FLOAT64_VEC, θ, regs)
end

function _agent_require_flow_kernel(ir::AgentBlockIR, ck::_CompiledAgentBlockKernels)::TapeKernel
    ck.flow_kernel === nothing && throw(SpecificationError(
        "AgentBlock `:$(ir.name)`: missing `@objective flow=...`."; context="AgentBlock"))
    return ck.flow_kernel::TapeKernel
end

function _agent_param_vector(ir::AgentBlockIR, params::AbstractDict)
    pnames = _agent_collect_pnames(ir, params)
    pidx = Dict{Symbol,Int}(pnames[i] => i for i in eachindex(pnames))
    pdict = Dict{Symbol,Float64}()
    for p in ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            pdict[p.name] = p.value
        end
    end
    for (k, v) in params
        pdict[Symbol(k)] = Float64(v)
    end
    θ = Float64[get(pdict, p, 0.0) for p in pnames]
    for p in ir.parameters
        if p.derived_expr !== nothing
            k = _compile_agent_scalar_tape(p.derived_expr, Dict{Symbol,Int}(), pidx)
            θ[pidx[p.name]] = _eval_agent_tape(k, _EMPTY_FLOAT64_VEC, θ)
            pdict[p.name] = θ[pidx[p.name]]
        end
    end
    return pnames, pidx, θ, pdict
end

function _agent_symbol_table(ir::AgentBlockIR)
    vnames = Symbol[]
    seen = Set{Symbol}()
    add_sym!(s::Symbol) = if !(s in seen); push!(vnames, s); push!(seen, s); end
    for st in ir.states
        add_sym!(st.name)
        if st.discrete
            for opt in st.values
                add_sym!(opt)
            end
        end
    end
    for (pname, _) in ir.processes
        add_sym!(pname)
    end
    for sh in ir.shocks
        add_sym!(sh.name)
    end
    for c in ir.controls
        add_sym!(c)
    end
    for inp in ir.inputs
        add_sym!(inp)
    end
    # Also register standard age-profile helper symbol `:age_earnings` if finite-horizon
    if ir.horizon === :finite
        add_sym!(:age)
        add_sym!(:kappa_age)
        add_sym!(:retired)
        add_sym!(:working)
    end
    vidx = Dict{Symbol,Int}(vnames[i] => i for i in eachindex(vnames))
    return vnames, vidx
end

function _agent_get_discount(ir::AgentBlockIR, pidx::Dict{Symbol,Int}, θ::Vector{Float64})::Float64
    ir.discount === nothing && return ir.clock === :continuous ? 0.05 : 0.96
    k = _compile_agent_scalar_tape(ir.discount, Dict{Symbol,Int}(), pidx)
    return _eval_agent_tape(k, Float64[], θ)
end

function _agent_discretize_shocks(ir::AgentBlockIR)
    if isempty(ir.processes)
        return (nothing, IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial))
    end
    sname, proc = ir.processes[1]
    if proc isa AbstractStochasticProcess
        return (sname, discretize_process(proc))
    elseif proc isa IncomeProcess
        return (sname, proc)
    elseif proc isa CTPoissonIncome
        return (sname, proc)
    else
        throw(SpecificationError(
            "AgentBlock `:$(ir.name)`: shock `:$sname` must be an `AbstractStochasticProcess`, got $(typeof(proc)).";
            context="AgentBlock"))
    end
end

function _agent_young_matrix_1d(a_pol::AbstractMatrix{Float64}, a_grid::Vector{Float64},
                                Pi::Matrix{Float64})
    n_a, n_e = size(a_pol)
    N = n_a * n_e
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    sizehint!(rows, 2 * N * n_e)
    sizehint!(cols, 2 * N * n_e)
    sizehint!(vals, 2 * N * n_e)
    @inbounds for j in 1:n_e
        for i in 1:n_a
            col = (j - 1) * n_a + i
            ap = clamp(a_pol[i, j], a_grid[1], a_grid[end])
            if ap <= a_grid[1]
                i_lo, i_hi, w_hi = 1, 1, 0.0
            elseif ap >= a_grid[end]
                i_lo, i_hi, w_hi = n_a, n_a, 0.0
            else
                idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                i_lo = idx
                i_hi = idx + 1
                denom = a_grid[i_hi] - a_grid[i_lo]
                w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
            end
            w_lo = 1.0 - w_hi
            for jp in 1:n_e
                p = Pi[j, jp]
                p == 0.0 && continue
                base = (jp - 1) * n_a
                if i_lo == i_hi
                    push!(rows, base + i_lo); push!(cols, col); push!(vals, p)
                else
                    if w_lo > 0.0
                        push!(rows, base + i_lo); push!(cols, col); push!(vals, p * w_lo)
                    end
                    if w_hi > 0.0
                        push!(rows, base + i_hi); push!(cols, col); push!(vals, p * w_hi)
                    end
                end
            end
        end
    end
    return sparse(rows, cols, vals, N, N)
end

@inline function _interp_1d_col(a_grid::Vector{Float64}, EV::Matrix{Float64},
                                j::Int, ap::Float64)
    n_a = length(a_grid)
    @inbounds begin
        ap <= a_grid[1] && return EV[1, j]
        ap >= a_grid[n_a] && return EV[n_a, j]
        idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
        denom = a_grid[idx + 1] - a_grid[idx]
        w = denom > 0.0 ? (ap - a_grid[idx]) / denom : 0.0
        return (1.0 - w) * EV[idx, j] + w * EV[idx + 1, j]
    end
end

function _agent_solve_1d_bellman_step!(
    V_new::Matrix{Float64},
    pol_idx::Matrix{Int},
    c_pol::Matrix{Float64},
    a_pol::Matrix{Float64},
    V_next::Matrix{Float64},
    a_grid::Vector{Float64},
    e_vals::Vector{Float64},
    Pi::Matrix{Float64},
    beta::Float64,
    k_flow::TapeKernel,
    k_trans::TapeKernel,
    v_template::Vector{Float64},
    θ::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    c_in_trans::Bool,
    regs::Vector{Float64}=Vector{Float64}(undef, max(1, k_flow.n_regs, k_trans.n_regs)),
)
    n_a, n_e = size(V_next)
    EV = V_next * Pi'   # n_a × n_e
    vbuf = copy(v_template)
    invphi = (sqrt(5.0) - 1.0) * 0.5
    @inbounds for j in 1:n_e
        if idx_e > 0
            vbuf[idx_e] = e_vals[j]
        end
        for i in 1:n_a
            vbuf[idx_a] = a_grid[i]
            best_val = -Inf
            best_k = 1
            best_c = 1e-8
            best_ap = a_grid[1]

            if c_in_trans && idx_c > 0
                # Probe affine slope of transition w.r.t. control c
                vbuf[idx_c] = 0.0
                t0 = _eval_agent_tape(k_trans, vbuf, θ, regs)
                vbuf[idx_c] = 1.0
                t1 = _eval_agent_tape(k_trans, vbuf, θ, regs)
                slope = t1 - t0
                if abs(slope) > 1e-12
                    for k in 1:n_a
                        ap = a_grid[k]
                        c_val = (ap - t0) / slope
                        c_val > 1e-10 || continue
                        vbuf[idx_c] = c_val
                        u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                        isfinite(u_val) || continue
                        cand = u_val + beta * EV[k, j]
                        if cand > best_val
                            best_val = cand
                            best_k = k
                            best_c = c_val
                            best_ap = ap
                        end
                    end
                    # Continuous golden-section refinement around best grid node
                    if isfinite(best_val) && n_a >= 3
                        lo_ap = a_grid[max(1, best_k - 1)]
                        hi_ap = a_grid[min(n_a, best_k + 1)]
                        # Respect feasibility c > 1e-10
                        if slope < 0.0
                            max_feas = t0 + slope * 1e-9
                            hi_ap = min(hi_ap, max_feas)
                        elseif slope > 0.0
                            min_feas = t0 + slope * 1e-9
                            lo_ap = max(lo_ap, min_feas)
                        end
                        if hi_ap > lo_ap + 1e-10
                            x1 = hi_ap - invphi * (hi_ap - lo_ap)
                            x2 = lo_ap + invphi * (hi_ap - lo_ap)
                            c1 = (x1 - t0) / slope
                            c2 = (x2 - t0) / slope
                            f1 = -Inf
                            if c1 > 1e-10
                                vbuf[idx_c] = c1
                                u1 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                isfinite(u1) && (f1 = u1 + beta * _interp_1d_col(a_grid, EV, j, x1))
                            end
                            f2 = -Inf
                            if c2 > 1e-10
                                vbuf[idx_c] = c2
                                u2 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                isfinite(u2) && (f2 = u2 + beta * _interp_1d_col(a_grid, EV, j, x2))
                            end
                            for _ in 1:14
                                if f1 < f2
                                    lo_ap = x1
                                    x1 = x2; f1 = f2; c1 = c2
                                    x2 = lo_ap + invphi * (hi_ap - lo_ap)
                                    c2 = (x2 - t0) / slope
                                    f2 = -Inf
                                    if c2 > 1e-10
                                        vbuf[idx_c] = c2
                                        u2 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                        isfinite(u2) && (f2 = u2 + beta * _interp_1d_col(a_grid, EV, j, x2))
                                    end
                                else
                                    hi_ap = x2
                                    x2 = x1; f2 = f1; c2 = c1
                                    x1 = hi_ap - invphi * (hi_ap - lo_ap)
                                    c1 = (x1 - t0) / slope
                                    f1 = -Inf
                                    if c1 > 1e-10
                                        vbuf[idx_c] = c1
                                        u1 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                        isfinite(u1) && (f1 = u1 + beta * _interp_1d_col(a_grid, EV, j, x1))
                                    end
                                end
                            end
                            if f1 >= f2 && f1 > best_val
                                best_val = f1; best_ap = x1; best_c = c1
                            elseif f2 > best_val
                                best_val = f2; best_ap = x2; best_c = c2
                            end
                        end
                    end
                end
            else
                # Control directly selects next-state grid point (e.g. non-convex firm/bank)
                for k in 1:n_a
                    ap = a_grid[k]
                    if idx_c > 0
                        vbuf[idx_c] = ap
                    end
                    u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                    isfinite(u_val) || continue
                    cand = u_val + beta * EV[k, j]
                    if cand > best_val
                        best_val = cand
                        best_k = k
                        best_c = ap
                        best_ap = ap
                    end
                end
            end

            if !isfinite(best_val)
                best_val = -1e12
                best_k = 1
                best_c = 1e-8
                best_ap = a_grid[1]
            end
            V_new[i, j] = best_val
            pol_idx[i, j] = best_k
            c_pol[i, j] = best_c
            a_pol[i, j] = best_ap
        end
    end
    return nothing
end

function _agent_eval_aggregates_1d(
    agg_kernels::Vector{Pair{Symbol,TapeKernel}},
    a_grid::Vector{Float64},
    e_vals::Vector{Float64},
    a_pol::Matrix{Float64},
    c_pol::Matrix{Float64},
    D::AbstractVector{Float64},
    v_template::Vector{Float64},
    θ::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    regs::Vector{Float64},
)
    n_a, n_e = size(a_pol)
    out = Dict{Symbol,Float64}()
    vbuf = copy(v_template)
    for (oname, k_agg) in agg_kernels
        acc = 0.0
        @inbounds for j in 1:n_e
            if idx_e > 0
                vbuf[idx_e] = e_vals[j]
            end
            for i in 1:n_a
                w = D[(j - 1) * n_a + i]
                w == 0.0 && continue
                # For asset aggregates `∫(a)`, evaluate on end-of-period savings a_pol (steady state matches a_grid)
                vbuf[idx_a] = a_pol[i, j]
                if idx_c > 0
                    vbuf[idx_c] = c_pol[i, j]
                end
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end
    return out
end

_eval_proc_transition(::Any, ::AbstractDict, default_Pi::Matrix{Float64}) = default_Pi

function _agent_solve_discrete_1d_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                     max_iter::Int=400, tol::Float64=1e-7, howard_steps::Int=15)
    ir = b.ir
    st = only([s for s in ir.states if !s.discrete])
    a_grid = build_grid(st.grid, st.bounds[1], st.bounds[2], st.n_points)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    raw_proc = isempty(ir.processes) ? nothing : ir.processes[1].second
    Pi = _eval_proc_transition(raw_proc, inputs, inc.transition)
    n_a, n_e = length(a_grid), length(e_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.ctrl_or_state_trans_kernel::TapeKernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        if haskey(inputs, inp)
            v_template[vidx[inp]] = Float64(inputs[inp])
        end
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]

    # Detect whether control enters transition nontrivially vs directly choosing next state
    c_in_trans = false
    if idx_c > 0 && !isempty(ir.transitions)
        v_probe = copy(v_template)
        v_probe[idx_a] = a_grid[cld(n_a, 2)]
        idx_e > 0 && (v_probe[idx_e] = e_vals[1])
        v_probe[idx_c] = 0.0
        t0 = _eval_agent_tape(k_trans, v_probe, θ, regs)
        v_probe[idx_c] = 1.0
        t1 = _eval_agent_tape(k_trans, v_probe, θ, regs)
        # If trans(c=1) - trans(c=0) ≈ -1 (standard budget), invert c; if trans(c) == c (direct next-state choice), use direct grid search
        c_in_trans = abs(t1 - t0) > 1e-12 && !(abs(t0) < 1e-12 && abs(t1 - 1.0) < 1e-12)
    end

    V = zeros(Float64, n_a, n_e)
    V_new = zeros(Float64, n_a, n_e)
    pol_idx = ones(Int, n_a, n_e)
    c_pol = zeros(Float64, n_a, n_e)
    a_pol = zeros(Float64, n_a, n_e)
    u_pol = zeros(Float64, n_a, n_e)

    for iter in 1:max_iter
        _agent_solve_1d_bellman_step!(V_new, pol_idx, c_pol, a_pol, V,
                                      a_grid, e_vals, Pi, beta, k_flow, k_trans,
                                      v_template, θ, idx_a, idx_e, idx_c, c_in_trans, regs)
        diff = maximum(abs, V_new .- V)
        copyto!(V, V_new)
        diff < tol && break

        # Howard policy evaluation steps (with continuous linear interpolation at a_pol)
        if howard_steps > 0
            vbuf = copy(v_template)
            h_lo = Matrix{Int}(undef, n_a, n_e)
            h_hi = Matrix{Int}(undef, n_a, n_e)
            h_w = Matrix{Float64}(undef, n_a, n_e)
            @inbounds for j in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for i in 1:n_a
                    vbuf[idx_a] = a_grid[i]
                    idx_c > 0 && (vbuf[idx_c] = c_pol[i, j])
                    u_pol[i, j] = _eval_agent_tape(k_flow, vbuf, θ, regs)
                    ap = a_pol[i, j]
                    if ap <= a_grid[1]
                        h_lo[i, j] = 1; h_hi[i, j] = 1; h_w[i, j] = 0.0
                    elseif ap >= a_grid[n_a]
                        h_lo[i, j] = n_a; h_hi[i, j] = n_a; h_w[i, j] = 0.0
                    else
                        idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                        denom = a_grid[idx + 1] - a_grid[idx]
                        h_lo[i, j] = idx
                        h_hi[i, j] = idx + 1
                        h_w[i, j] = denom > 0.0 ? clamp((ap - a_grid[idx]) / denom, 0.0, 1.0) : 0.0
                    end
                end
            end
            for _ in 1:howard_steps
                EV = V * Pi'
                @inbounds for j in 1:n_e, i in 1:n_a
                    w_hi = h_w[i, j]
                    ev_int = (1.0 - w_hi) * EV[h_lo[i, j], j] + w_hi * EV[h_hi[i, j], j]
                    V_new[i, j] = u_pol[i, j] + beta * ev_int
                end
                copyto!(V, V_new)
            end
        end
    end

    Lambda = _agent_young_matrix_1d(a_pol, a_grid, Pi)
    D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)
    aggs = _agent_eval_aggregates_1d(ck.agg_kernels, a_grid, e_vals, a_pol, c_pol, D,
                                     v_template, θ, idx_a, idx_e, idx_c, regs)
    return (outputs=aggs, V=V, c_pol=c_pol, a_pol=a_pol, dist=D,
            a_grid=a_grid, inc=inc, c_in_trans=c_in_trans,
            vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta,
            k_flow=k_flow, k_trans=k_trans, agg_kernels=ck.agg_kernels,
            max_regs=ck.max_regs, idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_solve_discrete_2d_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                     max_iter::Int=120, tol::Float64=1e-6, howard_steps::Int=8)
    ir = b.ir
    cstates = [s for s in ir.states if !s.discrete]
    st1, st2 = cstates[1], cstates[2]
    g1 = build_grid(st1.grid, st1.bounds[1], st1.bounds[2], st1.n_points)
    g2 = build_grid(st2.grid, st2.bounds[1], st2.bounds[2], st2.n_points)
    n1, n2 = length(g1), length(g2)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_e = length(e_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    tmap = Dict{Symbol,TapeKernel}(ck.trans_kernels...)
    k_t1 = get(tmap, st1.name, ck.trans_kernels[1].second)
    k_t2 = length(ck.trans_kernels) >= 2 ? get(tmap, st2.name, ck.trans_kernels[2].second) : k_t1

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_1 = vidx[st1.name]
    idx_2 = vidx[st2.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    idx_d = length(ir.controls) >= 2 ? vidx[ir.controls[2]] : 0

    V = zeros(Float64, n1, n2, n_e)
    V_new = zeros(Float64, n1, n2, n_e)
    p1_idx = ones(Int, n1, n2, n_e)
    p2_idx = ones(Int, n1, n2, n_e)
    c_pol = fill(1e-4, n1, n2, n_e)
    d_pol = zeros(Float64, n1, n2, n_e)
    s1_pol = fill(g1[1], n1, n2, n_e)
    s2_pol = fill(g2[1], n1, n2, n_e)
    u_pol = zeros(Float64, n1, n2, n_e)
    vbuf = copy(v_template)

    for iter in 1:max_iter
        EV = zeros(Float64, n1, n2, n_e)
        @inbounds for j in 1:n_e, jp in 1:n_e
            p = Pi[j, jp]
            p == 0.0 && continue
            for i2 in 1:n2, i1 in 1:n1
                EV[i1, i2, j] += p * V[i1, i2, jp]
            end
        end
        @inbounds for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i2 in 1:n2, i1 in 1:n1
                vbuf[idx_1] = g1[i1]
                vbuf[idx_2] = g2[i2]
                best_val = -Inf
                best_k1, best_k2 = 1, 1
                best_c, best_d = 1e-8, 0.0
                for k2 in 1:n2
                    # Invert second control d from second transition if present
                    d_val = 0.0
                    if idx_d > 0
                        vbuf[idx_d] = 0.0
                        q0 = _eval_agent_tape(k_t2, vbuf, θ, regs)
                        vbuf[idx_d] = 1.0
                        q1 = _eval_agent_tape(k_t2, vbuf, θ, regs)
                        sl2 = q1 - q0
                        d_val = abs(sl2) > 1e-12 ? (g2[k2] - q0) / sl2 : 0.0
                        vbuf[idx_d] = d_val
                    end
                    if idx_c > 0
                        vbuf[idx_c] = 0.0
                        t0 = _eval_agent_tape(k_t1, vbuf, θ, regs)
                        vbuf[idx_c] = 1.0
                        t1 = _eval_agent_tape(k_t1, vbuf, θ, regs)
                        sl1 = t1 - t0
                        abs(sl1) > 1e-12 || continue
                        for k1 in 1:n1
                            c_val = (g1[k1] - t0) / sl1
                            c_val > 1e-10 || continue
                            vbuf[idx_c] = c_val
                            u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                            isfinite(u_val) || continue
                            cand = u_val + beta * EV[k1, k2, j]
                            if cand > best_val
                                best_val = cand; best_k1 = k1; best_k2 = k2
                                best_c = c_val; best_d = d_val
                            end
                        end
                    end
                end
                if !isfinite(best_val)
                    best_val = -1e12
                end
                V_new[i1, i2, j] = best_val
                p1_idx[i1, i2, j] = best_k1
                p2_idx[i1, i2, j] = best_k2
                c_pol[i1, i2, j] = best_c
                d_pol[i1, i2, j] = best_d
                s1_pol[i1, i2, j] = g1[best_k1]
                s2_pol[i1, i2, j] = g2[best_k2]
            end
        end
        diff = maximum(abs, V_new .- V)
        copyto!(V, V_new)
        diff < tol && break
        if howard_steps > 0
            @inbounds for j in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for i2 in 1:n2, i1 in 1:n1
                    vbuf[idx_1] = g1[i1]; vbuf[idx_2] = g2[i2]
                    idx_c > 0 && (vbuf[idx_c] = c_pol[i1, i2, j])
                    idx_d > 0 && (vbuf[idx_d] = d_pol[i1, i2, j])
                    u_pol[i1, i2, j] = _eval_agent_tape(k_flow, vbuf, θ, regs)
                end
            end
            for _ in 1:howard_steps
                fill!(EV, 0.0)
                @inbounds for j in 1:n_e, jp in 1:n_e
                    p = Pi[j, jp]; p == 0.0 && continue
                    for i2 in 1:n2, i1 in 1:n1
                        EV[i1, i2, j] += p * V[i1, i2, jp]
                    end
                end
                @inbounds for j in 1:n_e, i2 in 1:n2, i1 in 1:n1
                    V_new[i1, i2, j] = u_pol[i1, i2, j] + beta * EV[p1_idx[i1, i2, j], p2_idx[i1, i2, j], j]
                end
                copyto!(V, V_new)
            end
        end
    end

    # Sparse transition matrix on discrete grid indices
    N = n1 * n2 * n_e
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, N * n_e); sizehint!(cols, N * n_e); sizehint!(vals, N * n_e)
    @inbounds for j in 1:n_e, i2 in 1:n2, i1 in 1:n1
        col = ((j - 1) * n2 + (i2 - 1)) * n1 + i1
        k1 = p1_idx[i1, i2, j]; k2 = p2_idx[i1, i2, j]
        for jp in 1:n_e
            p = Pi[j, jp]; p == 0.0 && continue
            row = ((jp - 1) * n2 + (k2 - 1)) * n1 + k1
            push!(rows, row); push!(cols, col); push!(vals, p)
        end
    end
    Lambda = sparse(rows, cols, vals, N, N)
    D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        @inbounds for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i2 in 1:n2, i1 in 1:n1
                w = D[((j - 1) * n2 + (i2 - 1)) * n1 + i1]
                w == 0.0 && continue
                vbuf[idx_1] = s1_pol[i1, i2, j]
                vbuf[idx_2] = s2_pol[i1, i2, j]
                idx_c > 0 && (vbuf[idx_c] = c_pol[i1, i2, j])
                idx_d > 0 && (vbuf[idx_d] = d_pol[i1, i2, j])
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end
    return (outputs=out, V=V, c_pol=c_pol, d_pol=d_pol, s1_pol=s1_pol, s2_pol=s2_pol,
            dist=D, g1=g1, g2=g2, inc=inc, vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            beta=beta, k_flow=k_flow, k_t1=k_t1, k_t2=k_t2,
            idx_1=idx_1, idx_2=idx_2, idx_e=idx_e, idx_c=idx_c, idx_d=idx_d)
end

function _agent_invert_uprime(k_flow::TapeKernel, v_base::Vector{Float64},
                              θ::Vector{Float64}, idx_c::Int, target_mu::Float64,
                              c_guess::Float64)::Float64
    target = max(target_mu, 1e-12)
    x = log(max(c_guess, 1e-6))
    for _ in 1:18
        c = exp(clamp(x, -25.0, 25.0))
        # Exact ForwardDiff derivative u'(c) and u''(c) in one Dual pass
        f_mu = function (cc)
            vt = Vector{typeof(cc)}(v_base)
            vt[idx_c] = cc
            return _eval_agent_tape(k_flow, vt, θ)
        end
        mu = ForwardDiff.derivative(f_mu, c)
        mu <= 0.0 && (x -= 0.5; continue)
        res = log(mu) - log(target)
        abs(res) < 1e-11 && return c
        # Numerical derivative of log(mu) w.r.t. log(c) (CRRA elasticity ≈ -σ)
        c2 = c * 1.0001
        mu2 = ForwardDiff.derivative(f_mu, c2)
        dlogmu = (log(max(mu2, 1e-30)) - log(mu)) / log(1.0001)
        slope = (isfinite(dlogmu) && dlogmu < -1e-6) ? dlogmu : -2.0
        x -= clamp(res / slope, -2.0, 2.0)
    end
    return exp(clamp(x, -25.0, 25.0))
end

function _agent_solve_ct_hjb_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                max_iter::Int=200, tol::Float64=1e-7, dt::Float64=1000.0)
    ir = b.ir
    st = only([s for s in ir.states if !s.discrete])
    # Uniform grid for clean upwind finite-difference HJB-KFE
    I = st.n_points
    a_grid = collect(range(st.bounds[1], st.bounds[2]; length=I))
    da = a_grid[2] - a_grid[1]

    sname, proc_disc = _agent_discretize_shocks(ir)
    z_vals, lam = if proc_disc isa CTPoissonIncome
        proc_disc.z, proc_disc.lambda
    elseif proc_disc isa IncomeProcess
        proc_disc.states, fill(0.5, length(proc_disc.states))
    else
        [0.1, 0.2], [0.5, 0.5]
    end
    nz = length(z_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    rho = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_drift = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]

    # Precompute zero-consumption drift (income flow y(a, z)) and control slope
    y_flow = zeros(Float64, I, nz)
    vbuf = copy(v_template)
    for j in 1:nz
        idx_e > 0 && (vbuf[idx_e] = z_vals[j])
        for i in 1:I
            vbuf[idx_a] = a_grid[i]
            idx_c > 0 && (vbuf[idx_c] = 0.0)
            y_flow[i, j] = _eval_agent_tape(k_drift, vbuf, θ, regs)
        end
    end

    # Poisson switching generator Aswitch (I*nz × I*nz)
    N = I * nz
    s_rows = Int[]; s_cols = Int[]; s_vals = Float64[]
    if nz == 2
        for i in 1:I
            push!(s_rows, i); push!(s_cols, i); push!(s_vals, -lam[1])
            push!(s_rows, i); push!(s_cols, I + i); push!(s_vals, lam[1])
            push!(s_rows, I + i); push!(s_cols, i); push!(s_vals, lam[2])
            push!(s_rows, I + i); push!(s_cols, I + i); push!(s_vals, -lam[2])
        end
    else
        for j in 1:nz, i in 1:I
            row = (j - 1) * I + i
            rate_out = lam[j]
            push!(s_rows, row); push!(s_cols, row); push!(s_vals, -rate_out)
            for jp in 1:nz
                jp == j && continue
                push!(s_rows, row); push!(s_cols, (jp - 1) * I + i); push!(s_vals, rate_out / (nz - 1))
            end
        end
    end
    Aswitch = sparse(s_rows, s_cols, s_vals, N, N)

    # Initial value guess: stay put forever c = max(y_flow, 1e-4)
    v = zeros(Float64, I, nz)
    for j in 1:nz
        idx_e > 0 && (vbuf[idx_e] = z_vals[j])
        for i in 1:I
            vbuf[idx_a] = a_grid[i]
            idx_c > 0 && (vbuf[idx_c] = max(y_flow[i, j], 1e-4))
            v[i, j] = _eval_agent_tape(k_flow, vbuf, θ, regs) / max(rho, 1e-4)
        end
    end

    c_pol = max.(y_flow, 1e-4)
    s_pol = zeros(Float64, I, nz)
    A_gen = spzeros(Float64, N, N)

    for iter in 1:max_iter
        # Upwind finite-difference HJB step
        rows = Int[]; cols = Int[]; vals = Float64[]
        sizehint!(rows, 3 * N); sizehint!(cols, 3 * N); sizehint!(vals, 3 * N)
        u_vec = Vector{Float64}(undef, N)

        for j in 1:nz
            idx_e > 0 && (vbuf[idx_e] = z_vals[j])
            for i in 1:I
                vbuf[idx_a] = a_grid[i]
                dvf = i < I ? (v[i + 1, j] - v[i, j]) / da : 0.0
                dvb = i > 1 ? (v[i, j] - v[i - 1, j]) / da : 0.0
                # Boundary conditions
                if i == I
                    vbuf[idx_c] = max(y_flow[I, j], 1e-6)
                    dvf = ForwardDiff.derivative(cc -> (vt = Vector{typeof(cc)}(vbuf); vt[idx_c] = cc; _eval_agent_tape(k_flow, vt, θ)), max(y_flow[I, j], 1e-6))
                elseif i == 1
                    vbuf[idx_c] = max(y_flow[1, j], 1e-6)
                    dvb = ForwardDiff.derivative(cc -> (vt = Vector{typeof(cc)}(vbuf); vt[idx_c] = cc; _eval_agent_tape(k_flow, vt, θ)), max(y_flow[1, j], 1e-6))
                end
                cf = _agent_invert_uprime(k_flow, vbuf, θ, idx_c, max(dvf, 1e-10), c_pol[i, j])
                cb = _agent_invert_uprime(k_flow, vbuf, θ, idx_c, max(dvb, 1e-10), c_pol[i, j])
                sf = y_flow[i, j] - cf
                sb = y_flow[i, j] - cb
                c0 = max(y_flow[i, j], 1e-6)

                If = sf > 0.0
                Ib = sb < 0.0 && !If
                I0 = !If && !Ib
                c_star = If ? cf : (Ib ? cb : c0)
                s_star = y_flow[i, j] - c_star
                c_pol[i, j] = c_star
                s_pol[i, j] = s_star

                vbuf[idx_c] = c_star
                idx_flat = (j - 1) * I + i
                u_vec[idx_flat] = _eval_agent_tape(k_flow, vbuf, θ, regs)

                # Upwind tridiagonal entries
                x_m = -min(sb, 0.0) / da
                z_p = max(sf, 0.0) / da
                y_d = -(x_m + z_p)
                push!(rows, idx_flat); push!(cols, idx_flat); push!(vals, y_d)
                if i > 1 && x_m != 0.0
                    push!(rows, idx_flat); push!(cols, idx_flat - 1); push!(vals, x_m)
                end
                if i < I && z_p != 0.0
                    push!(rows, idx_flat); push!(cols, idx_flat + 1); push!(vals, z_p)
                end
            end
        end

        A_gen = sparse(rows, cols, vals, N, N) + Aswitch
        B_mat = spdiagm(0 => fill(1.0 / dt + rho, N)) - A_gen
        v_new_vec = B_mat \ (u_vec .+ vec(v) ./ dt)
        diff = maximum(abs, v_new_vec .- vec(v))
        v = reshape(v_new_vec, I, nz)
        diff < tol && break
    end

    # Stationary KFE: A' g = 0, ∫ g da = 1
    AT = sparse(A_gen')
    AT_mod = copy(AT)
    for col in 1:N
        AT_mod[1, col] = 0.0
    end
    AT_mod[1, 1] = 1.0
    rhs = zeros(Float64, N)
    rhs[1] = 0.1
    g_vec = max.(AT_mod \ rhs, 0.0)
    g_sum = sum(g_vec) * da
    g_sum > 0.0 && (g_vec ./= g_sum)
    g = reshape(g_vec, I, nz)

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        for j in 1:nz
            idx_e > 0 && (vbuf[idx_e] = z_vals[j])
            for i in 1:I
                w = g[i, j] * da
                w == 0.0 && continue
                vbuf[idx_a] = a_grid[i]
                idx_c > 0 && (vbuf[idx_c] = c_pol[i, j])
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end
    return (outputs=out, v=v, c_pol=c_pol, s_pol=s_pol, g=g, A=A_gen, Aswitch=Aswitch,
            a_grid=a_grid, da=da, z_vals=z_vals, rho=rho,
            vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            k_flow=k_flow, k_drift=k_drift, idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_solve_finite_olg_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict)
    ir = b.ir
    st = only([s for s in ir.states if !s.discrete])
    a_grid = build_grid(st.grid, st.bounds[1], st.bounds[2], st.n_points)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_a, n_e = length(a_grid), length(e_vals)

    ages = ir.ages === nothing ? (1:10) : ir.ages
    J = length(ages)
    demo = Dict{Symbol,Any}(ir.demographics...)
    surv_raw = get(demo, :survival, 0.99)
    surv = surv_raw isa AbstractVector ? Float64.(surv_raw) : fill(Float64(surv_raw), J)
    length(surv) == J || (surv = fill(Float64(surv[1]), J))
    surv[end] = 0.0
    n_pop = Float64(get(demo, :n_pop, 0.0))
    retire_age = Int(get(demo, :retire_age, max(2, cld(3 * J, 4))))
    earn_raw = get(demo, :earnings, nothing)
    earnings = earn_raw isa AbstractVector ? Float64.(earn_raw) : _lifecycle_earnings(J, retire_age)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel
    k_term = ck.terminal_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    idx_age = get(vidx, :age, 0)
    idx_kap = get(vidx, :kappa_age, 0)
    idx_ret = get(vidx, :retired, 0)
    idx_wrk = get(vidx, :working, 0)

    V_age = zeros(Float64, n_a, n_e, J)
    c_age = zeros(Float64, n_a, n_e, J)
    a_age = zeros(Float64, n_a, n_e, J)
    pol_idx = ones(Int, n_a, n_e)
    V_next = zeros(Float64, n_a, n_e)

    # Terminal continuation value (if @terminal is supplied)
    if k_term !== nothing
        vbuf = copy(v_template)
        for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i in 1:n_a
                vbuf[idx_a] = a_grid[i]
                V_next[i, j] = _eval_agent_tape(k_term, vbuf, θ, regs)
            end
        end
    end

    # Backward induction from age J down to 1
    for age_j in J:-1:1
        v_age = copy(v_template)
        idx_age > 0 && (v_age[idx_age] = Float64(age_j))
        idx_kap > 0 && (v_age[idx_kap] = earnings[age_j])
        is_ret = age_j >= retire_age
        idx_ret > 0 && (v_age[idx_ret] = is_ret ? 1.0 : 0.0)
        idx_wrk > 0 && (v_age[idx_wrk] = is_ret ? 0.0 : 1.0)
        beta_eff = age_j == J ? (k_term === nothing ? 0.0 : beta) : beta * surv[age_j]
        V_cur = zeros(Float64, n_a, n_e)
        c_cur = zeros(Float64, n_a, n_e)
        a_cur = zeros(Float64, n_a, n_e)
        _agent_solve_1d_bellman_step!(V_cur, pol_idx, c_cur, a_cur, V_next,
                                      a_grid, e_vals, Pi, beta_eff, k_flow, k_trans,
                                      v_age, θ, idx_a, idx_e, idx_c, true, regs)
        V_age[:, :, age_j] .= V_cur
        c_age[:, :, age_j] .= c_cur
        a_age[:, :, age_j] .= a_cur
        V_next = V_cur
    end

    # Stationary cohort mass and age-by-age Young forward pass
    cohort = ones(Float64, J)
    for j in 2:J
        cohort[j] = cohort[j - 1] * surv[j - 1] / (1.0 + n_pop)
    end
    cohort ./= sum(cohort)

    dist_age = zeros(Float64, n_a, n_e, J)
    # Newborns start at lower asset bound with stationary income distribution
    for je in 1:n_e
        dist_age[1, je, 1] = inc.stationary_dist[je]
    end
    for age_j in 1:(J - 1)
        Lam = _agent_young_matrix_1d(a_age[:, :, age_j], a_grid, Pi)
        d_next = Lam * vec(dist_age[:, :, age_j])
        dist_age[:, :, age_j + 1] .= reshape(d_next, n_a, n_e)
    end

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        vbuf = copy(v_template)
        for age_j in 1:J
            idx_age > 0 && (vbuf[idx_age] = Float64(age_j))
            idx_kap > 0 && (vbuf[idx_kap] = earnings[age_j])
            is_ret = age_j >= retire_age
            idx_ret > 0 && (vbuf[idx_ret] = is_ret ? 1.0 : 0.0)
            idx_wrk > 0 && (vbuf[idx_wrk] = is_ret ? 0.0 : 1.0)
            mj = cohort[age_j]
            for je in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[je])
                for ia in 1:n_a
                    w = mj * dist_age[ia, je, age_j]
                    w == 0.0 && continue
                    vbuf[idx_a] = a_age[ia, je, age_j]
                    idx_c > 0 && (vbuf[idx_c] = c_age[ia, je, age_j])
                    acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
        end
        out[oname] = acc
    end
    return (outputs=out, V_age=V_age, c_age=c_age, a_age=a_age, dist_age=dist_age,
            cohort=cohort, surv=surv, earnings=earnings, retire_age=retire_age,
            a_grid=a_grid, inc=inc, vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            beta=beta, k_flow=k_flow, k_trans=k_trans, k_term=k_term,
            idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_solve_dcegm_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                               max_iter::Int=120, tol::Float64=1e-6)
    ir = b.ir
    st_c = only([s for s in ir.states if !s.discrete])
    st_d = only([s for s in ir.states if s.discrete])
    a_grid = build_grid(st_c.grid, st_c.bounds[1], st_c.bounds[2], st_c.n_points)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_a, n_e = length(a_grid), length(e_vals)
    opts = st_d.values
    n_d = length(opts)
    absorbing_mask = Bool[o in st_d.absorbing for o in opts]
    sigma_taste = st_d.taste_scale

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st_c.name]
    idx_d = vidx[st_d.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    opt_vidxs = Int[vidx[o] for o in opts]

    is_finite = ir.horizon === :finite && ir.ages !== nothing
    J = is_finite ? length(ir.ages) : 1

    # Resolve optional @information Shannon(...) for DCEGM-RI (Steiner, Stewart & Matějka 2017)
    pdict_info = block_parameters(b)
    for (k, v) in params
        pdict_info[Symbol(k)] = Float64(v)
    end
    blk_info = block_information(b, pdict_info)
    is_ri_dc = blk_info isa Shannon
    ri_omega = if is_ri_dc
        sh = blk_info::Shannon
        if sh.cost !== nothing
            Float64(information_cost_per_nat(sh))
        elseif sh.capacity !== nothing && isinf(sh.capacity)
            0.0
        elseif sh.capacity !== nothing && sh.capacity == 0.0
            Inf
        else
            1.0
        end
    else
        0.0
    end
    ri_cap_nats = (is_ri_dc && (blk_info::Shannon).capacity !== nothing) ?
                  Float64(information_capacity_nats(blk_info::Shannon)) : nothing

    function _dcegm_step(V_next_all::Array{Float64,3},
                         prior_p::Vector{Float64}=fill(1.0 / n_d, n_d),
                         om_nat::Float64=ri_omega)
        # V_next_all is (n_a, n_e, n_d): value entering next period in discrete state d'
        V_choice = zeros(Float64, n_a, n_e, n_d)
        c_choice = zeros(Float64, n_a, n_e, n_d)
        a_choice = zeros(Float64, n_a, n_e, n_d)
        pol_idx = ones(Int, n_a, n_e)
        for d_idx in 1:n_d
            v_d = copy(v_template)
            v_d[idx_d] = Float64(d_idx)
            for k in 1:n_d
                v_d[opt_vidxs[k]] = k == d_idx ? 1.0 : 0.0
            end
            Vc = zeros(Float64, n_a, n_e)
            cc = zeros(Float64, n_a, n_e)
            ac = zeros(Float64, n_a, n_e)
            _agent_solve_1d_bellman_step!(Vc, pol_idx, cc, ac, V_next_all[:, :, d_idx],
                                          a_grid, e_vals, Pi, beta, k_flow, k_trans,
                                          v_d, θ, idx_a, idx_e, idx_c, true, regs)
            V_choice[:, :, d_idx] .= Vc
            c_choice[:, :, d_idx] .= cc
            a_choice[:, :, d_idx] .= ac
        end

        # Upper discrete-choice envelope respecting absorbing states & Shannon RI priors
        V_out = zeros(Float64, n_a, n_e, n_d)
        choice_prob = zeros(Float64, n_a, n_e, n_d, n_d) # (a, e, cur_d, chosen_d)
        @inbounds for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
            if absorbing_mask[d_cur]
                V_out[i, j, d_cur] = V_choice[i, j, d_cur]
                choice_prob[i, j, d_cur, d_cur] = 1.0
            elseif is_ri_dc && om_nat > 0.0 && isfinite(om_nat)
                lmax = -Inf
                for dc in 1:n_d
                    if prior_p[dc] > 0.0 && isfinite(V_choice[i, j, dc])
                        lv = V_choice[i, j, dc] / om_nat + log(prior_p[dc])
                        lv > lmax && (lmax = lv)
                    end
                end
                if isfinite(lmax)
                    s_exp = 0.0
                    for dc in 1:n_d
                        if prior_p[dc] > 0.0 && isfinite(V_choice[i, j, dc])
                            w = exp(V_choice[i, j, dc] / om_nat + log(prior_p[dc]) - lmax)
                            choice_prob[i, j, d_cur, dc] = w
                            s_exp += w
                        end
                    end
                    V_out[i, j, d_cur] = om_nat * (lmax + log(s_exp))
                    for dc in 1:n_d
                        choice_prob[i, j, d_cur, dc] /= s_exp
                    end
                else
                    best_v = -Inf; best_d = 1
                    for dc in 1:n_d
                        V_choice[i, j, dc] > best_v && (best_v = V_choice[i, j, dc]; best_d = dc)
                    end
                    V_out[i, j, d_cur] = best_v
                    choice_prob[i, j, d_cur, best_d] = 1.0
                end
            elseif is_ri_dc && isinf(om_nat)
                acc_v = 0.0
                for dc in 1:n_d
                    choice_prob[i, j, d_cur, dc] = prior_p[dc]
                    acc_v += prior_p[dc] * V_choice[i, j, dc]
                end
                V_out[i, j, d_cur] = acc_v
            elseif !is_ri_dc && sigma_taste > 0.0
                vmax = maximum(V_choice[i, j, dc] for dc in 1:n_d)
                s_exp = 0.0
                for dc in 1:n_d
                    s_exp += exp((V_choice[i, j, dc] - vmax) / sigma_taste)
                end
                V_out[i, j, d_cur] = vmax + sigma_taste * log(s_exp)
                for dc in 1:n_d
                    choice_prob[i, j, d_cur, dc] = exp((V_choice[i, j, dc] - vmax) / sigma_taste) / s_exp
                end
            else
                best_v = -Inf; best_d = 1
                for dc in 1:n_d
                    if V_choice[i, j, dc] > best_v
                        best_v = V_choice[i, j, dc]; best_d = dc
                    end
                end
                V_out[i, j, d_cur] = best_v
                choice_prob[i, j, d_cur, best_d] = 1.0
            end
        end
        return V_out, V_choice, c_choice, a_choice, choice_prob
    end

    if is_finite
        V_next = zeros(Float64, n_a, n_e, n_d)
        c_all = Vector{Array{Float64,3}}(undef, J)
        a_all = Vector{Array{Float64,3}}(undef, J)
        p_all = Vector{Array{Float64,4}}(undef, J)
        for age_j in J:-1:1
            V_out, _, cc, ac, cp = _dcegm_step(V_next)
            c_all[age_j] = cc; a_all[age_j] = ac; p_all[age_j] = cp
            V_next = V_out
        end
        # Forward distribution across ages 1..J (start in regime 1 at a_grid[1])
        dist = zeros(Float64, n_a, n_e, n_d, J)
        for je in 1:n_e
            dist[1, je, 1, 1] = inc.stationary_dist[je]
        end
        for age_j in 1:(J - 1)
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = dist[i, j, d_cur, age_j]
                mass == 0.0 && continue
                for dc in 1:n_d
                    prob = p_all[age_j][i, j, d_cur, dc]
                    prob == 0.0 && continue
                    ap = clamp(a_all[age_j][i, j, dc], a_grid[1], a_grid[end])
                    idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                    i_lo, i_hi = idx, min(idx + 1, n_a)
                    denom = a_grid[i_hi] - a_grid[i_lo]
                    w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
                    w_lo = 1.0 - w_hi
                    for jp in 1:n_e
                        mp = mass * prob * Pi[j, jp]
                        dist[i_lo, jp, dc, age_j + 1] += mp * w_lo
                        dist[i_hi, jp, dc, age_j + 1] += mp * w_hi
                    end
                end
            end
        end
        out = Dict{Symbol,Float64}()
        for (oname, k_agg) in ck.agg_kernels
            acc = 0.0
            vbuf = copy(v_template)
            w_age = 1.0 / J
            for age_j in 1:J, d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = w_age * dist[i, j, d_cur, age_j]
                mass == 0.0 && continue
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for dc in 1:n_d
                    prob = p_all[age_j][i, j, d_cur, dc]
                    prob == 0.0 && continue
                    vbuf[idx_d] = Float64(dc)
                    for k in 1:n_d; vbuf[opt_vidxs[k]] = k == dc ? 1.0 : 0.0; end
                    vbuf[idx_a] = a_all[age_j][i, j, dc]
                    idx_c > 0 && (vbuf[idx_c] = c_all[age_j][i, j, dc])
                    acc += mass * prob * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
        return (outputs=out, finite=true, J=J, c_all=c_all, a_all=a_all, p_all=p_all,
                dist=dist, a_grid=a_grid, inc=inc, opts=opts,
                vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta)
    else
        V = zeros(Float64, n_a, n_e, n_d)
        V_ch = zeros(Float64, n_a, n_e, n_d)
        c_ch = zeros(Float64, n_a, n_e, n_d)
        a_ch = zeros(Float64, n_a, n_e, n_d)
        p_ch = zeros(Float64, n_a, n_e, n_d, n_d)
        prior_p = fill(1.0 / n_d, n_d)
        cur_om = ri_omega
        N = n_a * n_e * n_d
        D = fill(1.0 / N, N)
        nonabs = findall(!, absorbing_mask)

        n_outer = (is_ri_dc && n_d > 1 && !isempty(nonabs) && cur_om > 0.0) ? 25 : 1
        for outer in 1:n_outer
            for _ in 1:max_iter
                V_new, V_ch, c_ch, a_ch, p_ch = _dcegm_step(V, prior_p, cur_om)
                diff = maximum(abs, V_new .- V)
                V = V_new
                diff < tol && break
            end
            # Joint stationary distribution over (a, e, d)
            rows = Int[]; cols = Int[]; vals = Float64[]
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                col = ((d_cur - 1) * n_e + (j - 1)) * n_a + i
                for dc in 1:n_d
                    prob = p_ch[i, j, d_cur, dc]
                    prob == 0.0 && continue
                    ap = clamp(a_ch[i, j, dc], a_grid[1], a_grid[end])
                    idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                    i_lo, i_hi = idx, min(idx + 1, n_a)
                    denom = a_grid[i_hi] - a_grid[i_lo]
                    w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
                    w_lo = 1.0 - w_hi
                    for jp in 1:n_e
                        p = prob * Pi[j, jp]
                        p == 0.0 && continue
                        base = ((dc - 1) * n_e + (jp - 1)) * n_a
                        push!(rows, base + i_lo); push!(cols, col); push!(vals, p * w_lo)
                        push!(rows, base + i_hi); push!(cols, col); push!(vals, p * w_hi)
                    end
                end
            end
            Lambda = sparse(rows, cols, vals, N, N)
            D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)
            if !is_ri_dc || n_outer == 1
                break
            end
            # Blahut–Arimoto endogenous prior P(d) = E[P(d | s)] update over stationary D
            S_cnt = n_a * n_e
            U_mat = Matrix{Float64}(undef, n_d, S_cnt)
            mu_vec = zeros(Float64, S_cnt)
            col_s = 0
            for j in 1:n_e, i in 1:n_a
                col_s += 1
                for d0 in nonabs
                    mu_vec[col_s] += D[((d0 - 1) * n_e + (j - 1)) * n_a + i]
                end
                for dc in 1:n_d
                    U_mat[dc, col_s] = isfinite(V_ch[i, j, dc]) ? V_ch[i, j, dc] : -1e12
                end
            end
            wt_s = sum(mu_vec)
            if wt_s <= 1e-15
                fill!(mu_vec, 1.0 / S_cnt)
            else
                mu_vec ./= wt_s
            end
            pos = findall(>(1e-15), mu_vec)
            U_pos = U_mat[:, pos]
            mu_pos = mu_vec[pos]
            mu_pos ./= sum(mu_pos)
            if ri_cap_nats !== nothing && isfinite(ri_cap_nats) && ri_cap_nats > 0.0
                lo_o, hi_o = 1e-5, 1e3
                for _ in 1:30
                    mid_o = sqrt(lo_o * hi_o)
                    rm = _solve_ri_discrete_kernel(U_pos, mu_pos, mid_o; tol=1e-10, max_iter=2000)
                    if abs(rm.mutual_info_nats - ri_cap_nats) < 1e-6 * max(1.0, ri_cap_nats)
                        cur_om = mid_o; break
                    elseif rm.mutual_info_nats > ri_cap_nats
                        lo_o = mid_o
                    else
                        hi_o = mid_o
                    end
                    cur_om = mid_o
                end
            end
            ba = _solve_ri_discrete_kernel(U_pos, mu_pos, cur_om; tol=1e-11, max_iter=3000)
            p_new = ba.uncond_probs
            dp = maximum(abs, p_new .- prior_p)
            prior_p .= 0.8 .* p_new .+ 0.2 .* prior_p
            prior_p ./= sum(prior_p)
            dp < 1e-7 && break
        end
        if is_ri_dc
            for dc in 1:n_d
                prior_p[dc] < 1e-7 && (prior_p[dc] = 0.0)
            end
            sum(prior_p) > 0.0 && (prior_p ./= sum(prior_p))
        end
        cset = Int[dc for dc in 1:n_d if prior_p[dc] > 0.0]
        out = Dict{Symbol,Float64}()
        for (oname, k_agg) in ck.agg_kernels
            acc = 0.0
            vbuf = copy(v_template)
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = D[((d_cur - 1) * n_e + (j - 1)) * n_a + i]
                mass == 0.0 && continue
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for dc in 1:n_d
                    prob = p_ch[i, j, d_cur, dc]
                    prob == 0.0 && continue
                    vbuf[idx_d] = Float64(dc)
                    for k in 1:n_d; vbuf[opt_vidxs[k]] = k == dc ? 1.0 : 0.0; end
                    vbuf[idx_a] = a_ch[i, j, dc]
                    idx_c > 0 && (vbuf[idx_c] = c_ch[i, j, dc])
                    acc += mass * prob * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
        return (outputs=out, finite=false, V=V, c_ch=c_ch, a_ch=a_ch, p_ch=p_ch,
                dist=D, a_grid=a_grid, inc=inc, opts=opts,
                uncond_probs=prior_p, consideration_set=cset, ri_omega_nat=cur_om,
                vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta)
    end
end

function _agent_full_steady_state(b::AgentBlock, inputs::AbstractDict, params::AbstractDict)
    ir = b.ir
    has_disc = any(s -> s.discrete, ir.states)
    n_cont = count(s -> !s.discrete, ir.states)
    if has_disc
        return _agent_solve_dcegm_ss(b, inputs, params)
    elseif ir.clock === :continuous
        return _agent_solve_ct_hjb_ss(b, inputs, params)
    elseif ir.horizon === :finite
        return _agent_solve_finite_olg_ss(b, inputs, params)
    elseif n_cont == 2
        return _agent_solve_discrete_2d_ss(b, inputs, params)
    elseif n_cont == 1
        return _agent_solve_discrete_1d_ss(b, inputs, params)
    else
        throw(SpecificationError(
            "AgentBlock `:$(ir.name)`: expected 1 or 2 continuous states, got $n_cont.";
            context="AgentBlock"))
    end
end

function block_steady_state(b::AgentBlock, inputs::AbstractDict, params::AbstractDict)
    return _agent_full_steady_state(b, inputs, params).outputs
end

function block_transition(b::AgentBlock, input_paths::AbstractDict, ss,
                          params::AbstractDict, T::Int)
    ir = b.ir
    in_ss = Dict{Symbol,Float64}()
    for inp in ir.inputs
        if ss isa AbstractDict && haskey(ss, inp)
            in_ss[inp] = Float64(ss[inp])
        elseif haskey(input_paths, inp)
            in_ss[inp] = Float64(input_paths[inp][end])
        else
            in_ss[inp] = 0.0
        end
    end
    full_ss = _agent_full_steady_state(b, in_ss, params)

    has_disc = any(s -> s.discrete, ir.states)
    n_cont = count(s -> !s.discrete, ir.states)

    # Fast exact backward-forward pass for discrete 1D infinite-horizon HA
    if !has_disc && ir.clock === :discrete && ir.horizon === :infinite && n_cont == 1
        n_a, n_e = length(full_ss.a_grid), length(full_ss.inc.states)
        raw_proc = isempty(ir.processes) ? nothing : ir.processes[1].second
        Pi_store = Vector{Matrix{Float64}}(undef, T)
        c_store = Vector{Matrix{Float64}}(undef, T)
        a_store = Vector{Matrix{Float64}}(undef, T)
        V_next = copy(full_ss.V)
        V_cur = similar(V_next)
        pol_idx = ones(Int, n_a, n_e)
        v_t = zeros(Float64, length(full_ss.vnames))
        inp_t = Dict{Symbol,Float64}()
        regs_tr = Vector{Float64}(undef, max(1, full_ss.max_regs))
        for t in T:-1:1
            for inp in ir.inputs
                val = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
                v_t[full_ss.vidx[inp]] = val
                inp_t[inp] = val
            end
            Pi_t = _eval_proc_transition(raw_proc, inp_t, full_ss.inc.transition)
            Pi_store[t] = Pi_t
            c_now = zeros(Float64, n_a, n_e)
            a_now = zeros(Float64, n_a, n_e)
            _agent_solve_1d_bellman_step!(V_cur, pol_idx, c_now, a_now, V_next,
                                          full_ss.a_grid, full_ss.inc.states, Pi_t,
                                          full_ss.beta, full_ss.k_flow, full_ss.k_trans,
                                          v_t, full_ss.θ, full_ss.idx_a, full_ss.idx_e, full_ss.idx_c,
                                          full_ss.c_in_trans, regs_tr)
            c_store[t] = c_now
            a_store[t] = a_now
            V_next = copy(V_cur)
        end
        D = copy(full_ss.dist)
        out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
        for t in 1:T
            for inp in ir.inputs
                v_t[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
            end
            aggs_t = _agent_eval_aggregates_1d(full_ss.agg_kernels, full_ss.a_grid, full_ss.inc.states,
                                               a_store[t], c_store[t], D, v_t, full_ss.θ,
                                               full_ss.idx_a, full_ss.idx_e, full_ss.idx_c, regs_tr)
            for o in ir.outputs
                out[o][t] = aggs_t[o]
            end
            if t < T
                Lam = _agent_young_matrix_1d(a_store[t], full_ss.a_grid, Pi_store[t])
                D = Lam * D
            end
        end
        return out
    end

    # General period-by-period path evaluation for 2D / CT / OLG / DCEGM generic AgentBlocks
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
    for t in 1:T
        inp_t = Dict{Symbol,Float64}(
            inp => (haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp])
            for inp in ir.inputs
        )
        # Reuse steady state when input equals in_ss
        if all(inp -> inp_t[inp] == in_ss[inp], ir.inputs)
            for o in ir.outputs
                out[o][t] = full_ss.outputs[o]
            end
        else
            ss_t = _agent_full_steady_state(b, inp_t, params)
            for o in ir.outputs
                out[o][t] = ss_t.outputs[o]
            end
        end
    end
    return out
end

function block_jacobian(b::AgentBlock, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=1e-4)
    has_capability(b, HasMitSSJ) || has_capability(b, HasFakeNewsSSJ) || throw(SpecificationError(
        "block_jacobian: AgentBlock `:$(b.ir.name)` has discrete-choice kinks and does not support sequence-space linearization; use `transition` instead.";
        context="block_jacobian"))
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    param_dict = block_parameters(b)
    if params !== nothing
        for (k, v) in params
            param_dict[Symbol(k)] = Float64(v)
        end
    end
    info = block_information(b, param_dict)
    info isa FullInformation && return J
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (k, M) in J
        out[k] = Matrix{Float64}(apply_information(M, info))
    end
    return out
end

# =============================================================================
# Fast-Path AbstractAgentBlock Adapters (Unified params, Full 6-Method Protocol)
# =============================================================================

"""
    DiscreteHAAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path discrete-time one-asset or two-asset heterogeneous household block
backed by EGM / nested-EGM, Young (2010) histogram iteration, and fake-news
sequence-space Jacobians, sharing unified parameter storage `params` and
optional pre-GE `information`.

# Fields
- `name::Symbol`: unique identifier of the agent block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`, or `:r_a`, `:r_b`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:A`, `:B`, `:C`).
- `individual::IndividualProblem{T}`: household preference, budget, and labor-supply specification.
- `grid::HAGrid{T}`: one- or two-dimensional asset discretization grid.
- `income::IncomeProcess{T}`: discretized idiosyncratic productivity Markov process.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `model::Symbol`: model variant tag used by the heterogeneous-agent backend.
- `distribution::Symbol`: cross-sectional distribution representation (e.g., `:young` or `:winberry`).
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for Jacobian evaluation.

# See Also
[`AbstractAgentBlock`](@ref), [`@agent`](@ref), [`EGM`](@ref), [`TwoAssetEGM`](@ref), [`SSJ`](@ref)
"""
struct DiscreteHAAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    individual::IndividualProblem{T}
    grid::HAGrid{T}
    income::IncomeProcess{T}
    params::Dict{Symbol,T}
    model::Symbol
    distribution::Symbol
    information::I
    dx::T
end

block_name(b::DiscreteHAAgentBlock) = b.name
block_ports(b::DiscreteHAAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::DiscreteHAAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::DiscreteHAAgentBlock) = b.information
block_information(b::DiscreteHAAgentBlock, ::AbstractDict) = b.information
function block_capabilities(b::DiscreteHAAgentBlock)
    caps = AbstractBlockCapability[HasFakeNewsSSJ(), HasMitSSJ(), HasMITTransition(), HasGlobalVFI()]
    if b.grid.n_dims == 1
        push!(caps, HasReiter())
        b.distribution === :winberry && push!(caps, HasWinberry())
    end
    return _append_info_caps(Tuple(caps), b.information)
end

function _discrete_ha_pe(b::DiscreteHAAgentBlock{T}, inputs::AbstractDict;
                         hh_solver::Symbol=:egm) where {T<:AbstractFloat}
    prices = Dict{Symbol,T}(Symbol(k) => T(v) for (k, v) in inputs)
    haskey(prices, :w) || (prices[:w] = one(T))
    haskey(prices, :r) || (prices[:r] = get(prices, :r_a, T(0.01)))
    if b.grid.n_dims == 2
        haskey(prices, :r_a) || (prices[:r_a] = prices[:r])
        haskey(prices, :r_b) || (prices[:r_b] = prices[:r] - T(0.01))
        c_pol, b_pol, a_pol, conv, V = _two_asset_hh_solve(
            b.individual, b.grid, b.income, prices;
            hh_solver=hh_solver, max_iter=300, tol=T(1e-7), howard_steps=10)
        Lam = _build_transition_matrix(b_pol, a_pol, b.grid, b.income)
        D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=T(1e-11))
        n_b, n_a, n_e = length(b.grid.grids[1]), length(b.grid.grids[2]), length(b.income.states)
        D_r = reshape(copy(D), n_b, n_a, n_e)
        policies = Dict{Symbol,Array{T}}(:consumption => c_pol, :liquid_savings => b_pol, :illiquid_savings => a_pol)
        aggs = Dict{Symbol,T}(
            o => dot(_ssj_outcome_vector_two_asset(o, c_pol, b_pol, a_pol), D)
            for o in b.outputs
        )
        ss = HASteadyState{T}(policies, D_r, V, prices, aggs, b.grid, b.income, conv, 0, zero(T), zero(T))
        return aggs, ss
    else
        c_pol, a_pol, conv = _egm_solve(b.individual, b.grid, b.income, prices;
                                        max_iter=1000, tol=T(1e-10))
        Lam = _build_transition_matrix(a_pol, b.grid, b.income)
        D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=T(1e-12))
        n_a, n_e = length(b.grid.grids[1]), length(b.income.states)
        D_r = reshape(copy(D), n_a, n_e)
        n_pol = b.individual.labor !== nothing ? labor_policy(b.individual, b.grid, b.income, prices, c_pol) : nothing
        policies = Dict{Symbol,Array{T}}(:consumption => c_pol, :savings => a_pol)
        n_pol === nothing || (policies[:labor] = n_pol)
        aggs = Dict{Symbol,T}(
            o => dot(_ssj_outcome_vector(o, c_pol, a_pol, n_pol, b.income), D)
            for o in b.outputs
        )
        V = _policy_value_fn(c_pol, a_pol, b.individual, b.grid, b.income)
        ss = HASteadyState{T}(policies, D_r, V, prices, aggs, b.grid, b.income, conv, 0, zero(T), zero(T))
        return aggs, ss
    end
end

function block_steady_state(b::DiscreteHAAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    aggs, _ = _discrete_ha_pe(b, inputs)
    return Dict{Symbol,Float64}(o => Float64(aggs[o]) for o in b.outputs)
end

function block_transition(b::DiscreteHAAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    ha_ss = if ss isa HASteadyState{T}
        ss
    else
        in_ss = Dict{Symbol,T}(
            inp => (ss isa AbstractDict && haskey(ss, inp) ? T(ss[inp]) : T(input_paths[inp][end]))
            for inp in b.inputs
        )
        _, s = _discrete_ha_pe(b, in_ss)
        s
    end
    hb = HetBlock(ha_ss, b.individual, b.grid, b.income;
                  inputs=b.inputs, outputs=b.outputs, name=b.name, dx=b.dx)
    ipaths = Dict{Symbol,Vector{T}}(inp => T.(input_paths[inp]) for inp in b.inputs)
    raw = _block_evaluate(hb, ipaths, T_horizon)
    return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in b.outputs)
end

function block_jacobian(b::DiscreteHAAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    ha_ss = if ss isa HASteadyState{T}
        ss
    else
        in_ss = Dict{Symbol,T}()
        if inputs !== nothing
            for inp in b.inputs
                haskey(inputs, inp) && (in_ss[inp] = T(inputs[inp]))
            end
        end
        _, s = _discrete_ha_pe(b, in_ss)
        s
    end
    hb = HetBlock(ha_ss, b.individual, b.grid, b.income;
                  inputs=b.inputs, outputs=b.outputs, name=b.name, dx=T(eps))
    J_raw = block_jacobian(hb, T_horizon)
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (k, M) in J_raw
        Mf = Matrix{Float64}(M)
        out[k] = b.information isa FullInformation ? Mf : Matrix{Float64}(apply_information(Mf, b.information))
    end
    return out
end

"""
    ContinuousTimeAgentBlock{T<:AbstractFloat, M, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path continuous-time HJB-KFE heterogeneous household block wrapping a
one-asset (`CTAiyagari`) or two-asset (`CTTwoAsset`) continuous-time model.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`, or `:r_a`, `:r_b`, `:tau`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:B`, `:C`).
- `model::M`: underlying continuous-time HJB-KFE model (`CTAiyagari{T}` or `CTTwoAsset{T}`).
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dt::T`: transition time-step size used for continuous-time MIT transitions.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`UpwindHJB`](@ref), [`PoissonJump`](@ref), [`@agent`](@ref)
"""
struct ContinuousTimeAgentBlock{T<:AbstractFloat, M, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    model::M
    params::Dict{Symbol,T}
    information::I
    dt::T
    dx::T
end

block_name(b::ContinuousTimeAgentBlock) = b.name
block_ports(b::ContinuousTimeAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::ContinuousTimeAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::ContinuousTimeAgentBlock) = b.information
block_information(b::ContinuousTimeAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::ContinuousTimeAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ()), b.information)

function block_steady_state(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}},
                            inputs::AbstractDict, params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r = T(get(inputs, :r, T(0.03)))
    w = T(get(inputs, :w, one(T)))
    v, c, s, A, a, _ = ct_hjb(m, r, w)
    da = a[2] - a[1]
    g = ct_kfe(A, m.I, da)
    K_val = Float64(sum(a .* vec(sum(g; dims=2))) * da)
    C_val = Float64(sum(c .* g) * da)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : K_val
    end
    return out
end

function block_steady_state(b::ContinuousTimeAgentBlock{T,CTTwoAsset{T}},
                            inputs::AbstractDict, params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r_a = T(get(inputs, :r_a, m.r_a))
    r_b = T(get(inputs, :r_b, m.r_b))
    w = T(get(inputs, :w, m.w))
    tau = T(get(inputs, :tau, m.tau))
    m_loc = CTTwoAsset{T}(
        m.sigma, m.rho, r_a, r_b, m.chi, w, m.income,
        m.b_max, m.a_max, m.Ib, m.Ia, m.cost, m.chi0, m.chi1, m.chi2,
        m.a_kink, m.dmax, m.a_power, m.b_power, tau, m.alpha, m.delta, m.Z, m.B_supply)
    sol = ct_two_asset_solve(m_loc; tol=T(1e-6), max_iter=200, check_stationarity=false)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:B, :liquid, :liquid_savings)
            out[o] = Float64(sol.B)
        elseif o in (:C, :c, :consumption)
            out[o] = Float64(sol.C)
        else
            out[o] = Float64(sol.K)
        end
    end
    return out
end

function block_transition(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}},
                          input_paths::AbstractDict, ss, params::AbstractDict,
                          T_horizon::Int) where {T<:AbstractFloat}
    m = b.model
    r0 = ss isa AbstractDict && haskey(ss, :r) ? T(ss[:r]) : T(input_paths[:r][end])
    w0 = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) : T(input_paths[:w][end])
    v, c, s, A, a, conv = ct_hjb(m, r0, w0)
    da = a[2] - a[1]
    g = ct_kfe(A, m.I, da)
    K_ss = T(sum(a .* vec(sum(g; dims=2))) * da)
    L_ss = T(sum(m.income.z[j] * sum(@view g[:, j]) * da for j in 1:2))
    ct_ss = CTSteadyState{T}(r0, w0, K_ss, L_ss, a, g, v, c, s, A, conv)
    ipaths = Dict{Symbol,Vector{T}}(
        :r => haskey(input_paths, :r) ? T.(input_paths[:r]) : fill(r0, T_horizon),
        :w => haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w0, T_horizon),
    )
    raw = _ct_block_eval(m, ct_ss, b.outputs, b.dt, ipaths, T_horizon)
    return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in b.outputs)
end

function block_jacobian(b::ContinuousTimeAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    LifeCycleAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path finite-age overlapping-generations household block wrapping
`LifeCycleOLG{T}` with backward-induction life-cycle policies and age-cohort
distributions.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:C`).
- `model::LifeCycleOLG{T}`: underlying finite-horizon life-cycle OLG model specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`LifeCycleEGM`](@ref), [`@agent`](@ref)
"""
struct LifeCycleAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    model::LifeCycleOLG{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::LifeCycleAgentBlock) = b.name
block_ports(b::LifeCycleAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::LifeCycleAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::LifeCycleAgentBlock) = b.information
block_information(b::LifeCycleAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::LifeCycleAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ()), b.information)

function block_steady_state(b::LifeCycleAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r = T(get(inputs, :r, T(0.03)))
    w = T(get(inputs, :w, one(T)))
    cohort = _lc_cohort_mass(m)
    L_agg = _lc_labor(m, cohort)
    tau, pen = _lc_ss_budget(m, w, L_agg, cohort)
    c_pol, a_pol = lifecycle_policies(m, r, w; tau=tau, pension=pen, bequest=zero(T))
    dist = lifecycle_distribution(m, a_pol)
    K_val = Float64(_lc_aggregate_K(m.grid.grids[1], dist))
    C_val = Float64(_lc_aggregate_X(c_pol, dist))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : K_val
    end
    return out
end

function block_transition(b::LifeCycleAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    m = b.model
    r0 = ss isa AbstractDict && haskey(ss, :r) ? T(ss[:r]) : T(input_paths[:r][end])
    w0 = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) : T(input_paths[:w][end])
    cohort = _lc_cohort_mass(m)
    L_agg = _lc_labor(m, cohort)
    tau, pen = _lc_ss_budget(m, w0, L_agg, cohort)
    c_pol, a_pol = lifecycle_policies(m, r0, w0; tau=tau, pension=pen, bequest=zero(T))
    dist = lifecycle_distribution(m, a_pol)
    K_ss = _lc_aggregate_K(m.grid.grids[1], dist)
    Y_ss = m.Z * max(K_ss, T(1e-8))^m.alpha * L_agg^(one(T) - m.alpha)
    a_prof = T[sum(m.grid.grids[1] .* vec(sum(@view(dist[:, :, j]); dims=2))) / max(cohort[j], T(1e-15)) for j in 1:m.J]
    c_prof = T[sum(@view(c_pol[:, :, j]) .* @view(dist[:, :, j])) / max(cohort[j], T(1e-15)) for j in 1:m.J]
    inc_prof = T[j < m.J_retire ? (one(T) - tau) * w0 * m.earnings[j] : pen for j in 1:m.J]
    lc_ss = LifeCycleSteadyState{T}(
        r0, w0, K_ss, L_agg, Y_ss, tau, pen, zero(T),
        c_pol, a_pol, dist, cohort, a_prof, c_prof, inc_prof,
        true, 0, zero(T), m)
    ipaths = Dict{Symbol,Vector{T}}(
        :r => haskey(input_paths, :r) ? T.(input_paths[:r]) : fill(r0, T_horizon),
        :w => haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w0, T_horizon),
    )
    raw = _lifecycle_block_eval(m, lc_ss, b.outputs, ipaths, T_horizon)
    return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in b.outputs)
end

function block_jacobian(b::LifeCycleAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    DCEGMAgentBlock{T<:AbstractFloat, P<:DCEGMProblem{T}, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path discrete-continuous choice block wrapping `DCEGMProblem`. Advertises
strictly `(HasMITTransition(),)` so `solve(econ, SSJ())` errors loudly on
discrete-choice kinks while `steady_state` and `transition` work seamlessly.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:A`, `:C`).
- `problem::P`: underlying `DCEGMProblem{T}` specification of discrete options, preferences, and constraints.
- `firm::DCEGMFirm{T}`: companion firm pricing block used to close partial/general equilibrium prices.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) attached to the block.

# See Also
[`AbstractAgentBlock`](@ref), [`DCEGM`](@ref), [`HasMITTransition`](@ref)
"""
struct DCEGMAgentBlock{T<:AbstractFloat, P<:DCEGMProblem{T}, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    problem::P
    firm::DCEGMFirm{T}
    params::Dict{Symbol,T}
    information::I
end

block_name(b::DCEGMAgentBlock) = b.name
block_ports(b::DCEGMAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::DCEGMAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::DCEGMAgentBlock) = b.information
block_information(b::DCEGMAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::DCEGMAgentBlock) = _append_info_caps((HasMITTransition(),), b.information)

function block_steady_state(b::DCEGMAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    r = T(get(inputs, :r, b.problem.R - one(T)))
    w = T(get(inputs, :w, one(T)))
    work_opt = :work in b.problem.options ? :work : b.problem.options[end]
    prob_rw = _dcegm_source_problem(b.problem, one(T) + r, w;
                                    reprice_wage=true, work_option=work_opt)
    if b.information isa Shannon && !(prob_rw.information isa Shannon)
        prob_rw = _dcegm_with_R(prob_rw, prob_rw.R, prob_rw.income; information=b.information)
    end
    sol = dcegm_solve(prob_rw)
    dist = dcegm_simulate(sol; start_option=work_opt)
    A_val = Float64(dist.aggregates[:A])
    C_val = Float64(get(dist.aggregates, :C, A_val))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : A_val
    end
    return out
end

function block_transition(b::DCEGMAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        inp_t = Dict{Symbol,Float64}(
            inp => Float64(input_paths[inp][t]) for inp in b.inputs if haskey(input_paths, inp)
        )
        res_t = block_steady_state(b, inp_t, params)
        for o in b.outputs
            out[o][t] = res_t[o]
        end
    end
    return out
end

function block_jacobian(b::DCEGMAgentBlock, T_horizon::Int; kwargs...)
    throw(SpecificationError(
        "block_jacobian: DCEGM block `:$(b.name)` has discrete-choice kinks and does not support sequence-space linearization (MIT-only); use `transition(econ, shock_path)`.";
        context="block_jacobian"))
end

"""
    LumpyFirmAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path heterogeneous-plant lumpy-investment block wrapping `FirmSystem{T}`
(Khan & Thomas 2008), composing cleanly in standalone and mixed-agent
(`Household + Firm + Bank`) [`Economy`](@ref) DAGs.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:w`, `:Z`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:N`, `:Y`, `:I`, `:C`).
- `firm::FirmSystem{T}`: underlying heterogeneous-plant lumpy-investment specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`HowardVFI`](@ref), [`UniformProcess`](@ref), [`IntermediaryAgentBlock`](@ref)
"""
struct LumpyFirmAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    firm::FirmSystem{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::LumpyFirmAgentBlock) = b.name
block_ports(b::LumpyFirmAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::LumpyFirmAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::LumpyFirmAgentBlock) = b.information
block_information(b::LumpyFirmAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::LumpyFirmAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ(), HasGlobalVFI()), b.information)

function _lumpy_firm_pe(b::LumpyFirmAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    fs = b.firm
    w = T(get(inputs, :w, _kt_frictionless_wage(fs)))
    z = T(get(inputs, :Z, fs.Z))
    pol = _kt_plant_vfi(fs, w, z; p=one(T), max_iter=200, tol=T(1e-6), howard_steps=10)
    Lam = _kt_transition(fs, pol.k_star, pol.k_constrained, pol.adj_prob)
    mu, _ = _kt_stationary(Lam)
    agg = _kt_aggregates(fs, mu, pol, w, z)
    return pol, mu, agg
end

function block_steady_state(b::LumpyFirmAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    _, _, agg = _lumpy_firm_pe(b, inputs)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:K, :K_f, :K_firm, :capital)
            out[o] = Float64(agg.K)
        elseif o in (:N, :L, :L_f, :L_firm, :labor)
            out[o] = Float64(agg.N)
        elseif o in (:Y, :Y_f, :output)
            out[o] = Float64(agg.Y)
        elseif o in (:I, :I_f, :investment)
            out[o] = Float64(agg.I)
        elseif o in (:C, :C_f)
            out[o] = Float64(agg.C)
        else
            out[o] = Float64(agg.Y)
        end
    end
    return out
end

function block_transition(b::LumpyFirmAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    fs = b.firm
    w_ss = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) :
           (haskey(input_paths, :w) ? T(input_paths[:w][end]) : _kt_frictionless_wage(fs))
    z_ss = ss isa AbstractDict && haskey(ss, :Z) ? T(ss[:Z]) :
           (haskey(input_paths, :Z) ? T(input_paths[:Z][end]) : fs.Z)
    pol_ss, mu_ss, _ = _lumpy_firm_pe(b, Dict(:w => w_ss, :Z => z_ss))

    w_path = haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w_ss, T_horizon)
    z_path = haskey(input_paths, :Z) ? T.(input_paths[:Z]) : fill(z_ss, T_horizon)

    V_next = copy(pol_ss.value)
    pols = Vector{NamedTuple}(undef, T_horizon)
    for t in T_horizon:-1:1
        pol = _kt_plant_vfi(fs, w_path[t], z_path[t]; p=one(T), max_iter=1,
                            tol=T(1e-6), howard_steps=0, init_value=V_next)
        pols[t] = pol
        V_next = pol.value
    end

    mu = copy(mu_ss)
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        agg = _kt_aggregates(fs, mu, pols[t], w_path[t], z_path[t])
        for o in b.outputs
            if o in (:K, :K_f, :K_firm, :capital)
                out[o][t] = Float64(agg.K)
            elseif o in (:N, :L, :L_f, :L_firm, :labor)
                out[o][t] = Float64(agg.N)
            elseif o in (:Y, :Y_f, :output)
                out[o][t] = Float64(agg.Y)
            elseif o in (:I, :I_f, :investment)
                out[o][t] = Float64(agg.I)
            elseif o in (:C, :C_f)
                out[o][t] = Float64(agg.C)
            else
                out[o][t] = Float64(agg.Y)
            end
        end
        if t < T_horizon
            Lam = _kt_transition(fs, pols[t].k_star, pols[t].k_constrained, pols[t].adj_prob)
            mu = Lam * mu
        end
    end
    return out
end

function block_jacobian(b::LumpyFirmAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    IntermediaryAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path heterogeneous financial intermediary block wrapping
`IntermediarySystem{T}` (Jamilov & Monacelli 2026 Bewley Banks), composing
cleanly in standalone and mixed-agent (`Household + Firm + Bank`)
[`Economy`](@ref) DAGs.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:R` or `:r`, `:rk`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:L`, `:N`, `:B`, `:Y`).
- `system::IntermediarySystem{T}`: underlying heterogeneous financial intermediary specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`LumpyFirmAgentBlock`](@ref), [`DiscreteHAAgentBlock`](@ref)
"""
struct IntermediaryAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    system::IntermediarySystem{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::IntermediaryAgentBlock) = b.name
block_ports(b::IntermediaryAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::IntermediaryAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::IntermediaryAgentBlock) = b.information
block_information(b::IntermediaryAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::IntermediaryAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ(), HasGlobalVFI()), b.information)

function _intermediary_block_pe(b::IntermediaryAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    sys = b.system
    R = T(get(inputs, :R, haskey(inputs, :r) ? one(T) + T(inputs[:r]) : sys.R))
    rk = T(get(inputs, :rk, sys.rk))
    pe = intermediary_pe(sys; R=R, rk=rk, max_iter=160, tol=T(1e-5), howard_steps=8)
    Lam = _intermediary_transition(pe.l_policy, sys, R, rk)
    dvec, _ = _stationary_dist_young(Lam)
    d = _reshape_dist(dvec, length(sys.grid.grids[1]), length(sys.xi.states))
    aggs = _agg_from_policy(pe.l_policy, sys.grid.grids[1], d, sys.Z, sys.alpha)
    return pe, d, aggs
end

function block_steady_state(b::IntermediaryAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    _, _, aggs = _intermediary_block_pe(b, inputs)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:L, :L_bank, :lending, :credit)
            out[o] = Float64(aggs[:L])
        elseif o in (:N, :N_bank, :net_worth)
            out[o] = Float64(aggs[:N])
        elseif o in (:B, :B_bank, :deposits)
            out[o] = Float64(aggs[:B])
        elseif o in (:Y, :Y_bank)
            out[o] = Float64(aggs[:Y])
        else
            out[o] = Float64(get(aggs, o, aggs[:L]))
        end
    end
    return out
end

function block_transition(b::IntermediaryAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    sys = b.system
    R_ss = ss isa AbstractDict && haskey(ss, :R) ? T(ss[:R]) :
           (ss isa AbstractDict && haskey(ss, :r) ? one(T) + T(ss[:r]) : sys.R)
    rk_ss = ss isa AbstractDict && haskey(ss, :rk) ? T(ss[:rk]) : sys.rk
    pe_ss, d_ss, _ = _intermediary_block_pe(b, Dict(:R => R_ss, :rk => rk_ss))

    R_path = haskey(input_paths, :R) ? T.(input_paths[:R]) :
             (haskey(input_paths, :r) ? one(T) .+ T.(input_paths[:r]) : fill(R_ss, T_horizon))
    rk_path = haskey(input_paths, :rk) ? T.(input_paths[:rk]) : fill(rk_ss, T_horizon)

    V_next = copy(pe_ss.V)
    l_store = Vector{Matrix{T}}(undef, T_horizon)
    for t in T_horizon:-1:1
        pe_t = intermediary_pe(sys; R=R_path[t], rk=rk_path[t], max_iter=1,
                               tol=T(1e-5), howard_steps=0, init_value=V_next)
        l_store[t] = pe_t.l_policy
        V_next = pe_t.V
    end

    d = copy(d_ss)
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        aggs = _agg_from_policy(l_store[t], sys.grid.grids[1], d, sys.Z, sys.alpha)
        for o in b.outputs
            if o in (:L, :L_bank, :lending, :credit)
                out[o][t] = Float64(aggs[:L])
            elseif o in (:N, :N_bank, :net_worth)
                out[o][t] = Float64(aggs[:N])
            elseif o in (:B, :B_bank, :deposits)
                out[o][t] = Float64(aggs[:B])
            elseif o in (:Y, :Y_bank)
                out[o][t] = Float64(aggs[:Y])
            else
                out[o][t] = Float64(get(aggs, o, aggs[:L]))
            end
        end
        if t < T_horizon
            Lam = _intermediary_transition(l_store[t], sys, R_path[t], rk_path[t])
            dvec = _forward_iterate(Lam, vec(d))
            d = _reshape_dist(dvec, size(d, 1), size(d, 2))
        end
    end
    return out
end

function block_jacobian(b::IntermediaryAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end
