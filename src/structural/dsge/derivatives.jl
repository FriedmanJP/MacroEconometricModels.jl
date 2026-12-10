# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Exact higher-order derivatives for DSGE residual functions.

Computes Hessians (second derivatives) and third-derivative tensors of the residual
functions `f_i(y_t, y_{t-1}, y_{t+1}, ε, θ)` via **nested ForwardDiff** on the stacked map
`R(v)`, `v = [y_t; y_lag; y_lead; ε]`. This is machine-accurate (no finite-difference step
error) and builds one full `n × N × N` (resp. `n × N × N × N`) tensor per order that the
per-slot blocks are sliced from.

The derivative dimensions correspond to the four argument slots:
- `:current`  — y_t      (n variables)
- `:lag`      — y_{t-1}  (n variables)
- `:lead`     — y_{t+1}  (n variables)
- `:shock`    — ε_t      (n_ε shocks)

`_step_size_*` and `_make_args*` are retained for the finite-difference helpers exercised by
the coverage tests; they are no longer used by the derivative computation itself.
"""

# =============================================================================
# Helpers — argument slot dimensions and perturbation application
# =============================================================================

"""
    _slot_dim(spec::_CompiledSpec, which::Symbol) → Int

Return the dimension of the given argument slot.
"""
function _slot_dim(spec::_CompiledSpec{T}, which::Symbol) where {T}
    if which == :shock
        return spec.n_exog
    else
        return spec.n_endog
    end
end

"""
    _slot_offset(spec, which) → Int

Offset of the given argument slot within the stacked vector `v = [y_t; y_lag; y_lead; ε]`.
"""
function _slot_offset(spec::_CompiledSpec, which::Symbol)
    n = spec.n_endog
    which === :current ? 0 :
    which === :lag     ? n :
    which === :lead    ? 2n : 3n   # :shock
end

"""
    _stacked_residual(spec) → (v -> R(v))

Stacked residual map `R(v) = [f_i(y_t, y_lag, y_lead, ε, θ)]` with `v = [y_t; y_lag; y_lead; ε]`,
generic in `eltype(v)` so it can be differentiated by (nested) ForwardDiff.
"""
function _stacked_residual(spec::_CompiledSpec{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values
    fns = spec.residual_fns
    return function (v)
        y_t    = v[1:n]
        y_lag  = v[(n + 1):(2n)]
        y_lead = v[(2n + 1):(3n)]
        ε      = v[(3n + 1):(3n + n_ε)]
        [fns[i](y_t, y_lag, y_lead, ε, θ) for i in 1:n]
    end
end

"""
    _equation_active_indices(spec::_CompiledSpec{T}) -> Vector{Vector{Int}}

Return for each equation `i ∈ 1:n` the sorted active argument indices inside the
stacked vector `v = [y_t; y_lag; y_lead; ε]` of length `N = 3n + n_ε`.

When `spec` was compiled from a v2.0 `EconomyIR` (`spec.compiled !== nothing`),
reads exact compile-time boolean incidence `(S_cur, S_lag, S_lead, S_shock)`
propagated through `spec.shock_L`. For small uncompiled specs (`N <= 30`),
retains all `1:N` indices to preserve exactness for arbitrary closures.
"""
function _equation_active_indices(spec::_CompiledSpec{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    N = 3n + n_ε
    ce = spec.compiled
    if ce !== nothing && length(ce.endog) == n && length(ce.exog) == n_ε &&
       size(ce.sparsity.S_cur) == (n, n)
        sp = ce.sparsity
        Lc = spec.shock_L
        has_L = Lc !== nothing && size(Lc) == (n_ε, n_ε)
        active = Vector{Vector{Int}}(undef, n)
        for i in 1:n
            act = Int[]
            for j in 1:n
                sp.S_cur[i, j] && push!(act, j)
            end
            for j in 1:n
                sp.S_lag[i, j] && push!(act, n + j)
            end
            for j in 1:n
                sp.S_lead[i, j] && push!(act, 2n + j)
            end
            for j in 1:n_ε
                is_act = if !has_L
                    sp.S_shock[i, j]
                else
                    any(m -> sp.S_shock[i, m] && !iszero(Lc[m, j]), 1:n_ε)
                end
                is_act && push!(act, 3n + j)
            end
            active[i] = act
        end
        return active
    end
    return [collect(1:N) for _ in 1:n]
end

struct _TapeEqEval{T<:AbstractFloat}
    kernel::TapeKernel
    θ::Vector{T}
    L::Matrix{T}
    is_id_L::Bool
    n::Int
    n_ε::Int
end

function (ev::_TapeEqEval{T})(v::AbstractVector{S}) where {T,S<:Real}
    nn = ev.n
    ne = ev.n_ε
    y_t    = @view v[1:nn]
    y_lag  = @view v[(nn + 1):(2nn)]
    y_lead = @view v[(2nn + 1):(3nn)]
    ε_raw  = @view v[(3nn + 1):(3nn + ne)]
    ε_eff  = ev.is_id_L ? ε_raw : (ev.L * ε_raw)
    F = Vector{S}(undef, 1)
    regs = Vector{S}(undef, ev.kernel.n_regs)
    residual!(F, ev.kernel, y_t, y_lag, y_lead, ε_eff, ev.θ; regs=regs)
    return F[1]
end

struct _SliceEval{E,T<:AbstractFloat}
    eval::E
    act::Vector{Int}
    v_base::Vector{T}
end

function (se::_SliceEval)(u::AbstractVector{S}) where {S<:Real}
    v = Vector{S}(se.v_base)
    act = se.act
    @inbounds for m in eachindex(act)
        v[act[m]] = u[m]
    end
    return se.eval(v)
end

struct _HessVecEval{E,T<:AbstractFloat}
    slice::_SliceEval{E,T}
end

function (hv::_HessVecEval)(u::AbstractVector)
    cfg = ForwardDiff.HessianConfig(hv.slice, u, ForwardDiff.Chunk{1}())
    return vec(ForwardDiff.hessian(hv.slice, u, cfg))
end

"""
    _per_eq_residual_evaluators(spec::_CompiledSpec{T}) -> Vector

Build fast single-equation residual evaluators `eval_i(v)` where `v = [y_t; y_lag; y_lead; ε]`.
When `spec.compiled !== nothing`, compiles an individual 1-output `TapeKernel` per equation
wrapped in a single concrete `_TapeEqEval{T}` struct so nested `ForwardDiff` compiles only once.
"""
function _per_eq_residual_evaluators(spec::_CompiledSpec{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    ce = spec.compiled
    if ce !== nothing && length(ce.endog) == n && length(ce.exog) == n_ε
        eqs_ir = ce.lowered_ir.blocks[1].equations
        if length(eqs_ir) == n
            θ_full = T[T(spec.param_values[p]) for p in ce.partition.all_params]
            Lc = spec.shock_L === nothing ? Matrix{T}(I, n_ε, n_ε) : Matrix{T}(spec.shock_L)
            is_id_L = (n_ε == 0) || (Lc == Matrix{T}(I, n_ε, n_ε))
            np = length(θ_full)
            evals = Vector{_TapeEqEval{T}}(undef, n)
            for i in 1:n
                ki = compile_tape(
                    SymExpr[residual_expr(eqs_ir[i])],
                    ce.endog_index, ce.exog_index, ce.param_index;
                    n_endog=n, n_exog=n_ε, n_params=np,
                )
                evals[i] = _TapeEqEval{T}(ki, θ_full, Lc, is_id_L, n, n_ε)
            end
            return evals
        end
    end
    θ = spec.param_values
    fns = spec.residual_fns
    return Function[
        let f_i = fns[i], θ_loc = θ, nn = n, ne = n_ε
            function (v)
                y_t    = v[1:nn]
                y_lag  = v[(nn + 1):(2nn)]
                y_lead = v[(2nn + 1):(3nn)]
                ε      = v[(3nn + 1):(3nn + ne)]
                return f_i(y_t, y_lag, y_lead, ε, θ_loc)
            end
        end
        for i in 1:n
    ]
end

"""
    _sparse_hessian_entries(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) -> Vector{Tuple{Int,Int,Int,T}}

Compute all nonzero second-derivative entries `(eq, a, b, val)` of `∂²R_eq / ∂v_a ∂v_b`
using per-equation active-slice `ForwardDiff.hessian` (`O(∑_i k_i²)` instead of `O(n·N²)`).
"""
function _sparse_hessian_entries(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    v0 = vcat(Vector{T}(y_ss), Vector{T}(y_ss), Vector{T}(y_ss), zeros(T, n_ε))
    active = _equation_active_indices(spec)
    evals = _per_eq_residual_evaluators(spec)
    entries = Tuple{Int,Int,Int,T}[]

    for i in 1:n
        act = active[i]
        k = length(act)
        k == 0 && continue
        u0 = v0[act]
        sl = _SliceEval(evals[i], act, v0)
        cfg = ForwardDiff.HessianConfig(sl, u0, ForwardDiff.Chunk{1}())
        Hi = ForwardDiff.hessian(sl, u0, cfg)
        @inbounds for a in 1:k
            ga = act[a]
            for b in 1:k
                val = T(Hi[a, b])
                iszero(val) && continue
                push!(entries, (i, ga, act[b], val))
            end
        end
    end
    return entries
end

"""
    _sparse_third_entries(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) -> Vector{Tuple{Int,Int,Int,Int,T}}

Compute all nonzero third-derivative entries `(eq, a, b, c, val)` of `∂³R_eq / ∂v_a ∂v_b ∂v_c`
using per-equation active-slice nested `ForwardDiff` (`O(∑_i k_i³)` instead of `O(n·N³)`).
"""
function _sparse_third_entries(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    v0 = vcat(Vector{T}(y_ss), Vector{T}(y_ss), Vector{T}(y_ss), zeros(T, n_ε))
    active = _equation_active_indices(spec)
    evals = _per_eq_residual_evaluators(spec)
    entries = Tuple{Int,Int,Int,Int,T}[]

    for i in 1:n
        act = active[i]
        k = length(act)
        k == 0 && continue
        u0 = v0[act]
        sl = _SliceEval(evals[i], act, v0)
        hv = _HessVecEval(sl)
        jcfg = ForwardDiff.JacobianConfig(hv, u0, ForwardDiff.Chunk{1}())
        D3flat = ForwardDiff.jacobian(hv, u0, jcfg)
        D3i = reshape(D3flat, k, k, k)
        @inbounds for a in 1:k
            ga = act[a]
            for b in 1:k
                gb = act[b]
                for c in 1:k
                    val = T(D3i[a, b, c])
                    iszero(val) && continue
                    push!(entries, (i, ga, gb, act[c], val))
                end
            end
        end
    end
    return entries
end

"""
    _full_hessian(spec, y_ss) → Array{T,3}    # n × N × N,  N = 3·n_endog + n_exog

Exact second-derivative tensor `∂²R_i/∂v_a ∂v_b` of the stacked residual via
per-equation sparse active-slice `ForwardDiff`.
"""
function _full_hessian(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) where {T}
    n = spec.n_endog
    N = 3n + spec.n_exog
    Hfull = zeros(T, n, N, N)
    for (eq, a, b, val) in _sparse_hessian_entries(spec, y_ss)
        @inbounds Hfull[eq, a, b] = val
    end
    return Hfull
end

"""
    _full_third(spec, y_ss) → Array{T,4}      # n × N × N × N

Exact third-derivative tensor `∂³R_i/∂v_a ∂v_b ∂v_c` via per-equation sparse
active-slice nested `ForwardDiff`.
"""
function _full_third(spec::_CompiledSpec{T}, y_ss::AbstractVector{T}) where {T}
    n = spec.n_endog
    N = 3n + spec.n_exog
    D3full = zeros(T, n, N, N, N)
    for (eq, a, b, c, val) in _sparse_third_entries(spec, y_ss)
        @inbounds D3full[eq, a, b, c] = val
    end
    return D3full
end

"""
    _step_size_hessian(::Type{T}, y_ss::Vector{T}, which::Symbol, j::Int) → T

Compute the step size for Hessian computation. Uses adaptive scaling for
variable dimensions and a fixed step for shocks.
"""
function _step_size_hessian(::Type{T}, y_ss::Vector{T}, which::Symbol, j::Int) where {T}
    if which == :shock
        return T(1e-5)
    else
        return max(T(1e-5), T(1e-5) * abs(y_ss[j]))
    end
end

"""
    _step_size_third(::Type{T}, y_ss::Vector{T}, which::Symbol, j::Int) → T

Compute the step size for third-derivative computation.
"""
function _step_size_third(::Type{T}, y_ss::Vector{T}, which::Symbol, j::Int) where {T}
    if which == :shock
        return T(1e-4)
    else
        return max(T(1e-4), T(1e-4) * abs(y_ss[j]))
    end
end

"""
    _make_args(y_ss, ε_zero, which, j, h) → (y_t, y_lag, y_lead, ε)

Build the 4-tuple of arguments with a perturbation of size `h` applied to
element `j` of the `which` slot. All other slots stay at steady state / zero.
"""
function _make_args(y_ss::Vector{T}, ε_zero::Vector{T},
                    which::Symbol, j::Int, h::T) where {T}
    y_t = copy(y_ss)
    y_lag = copy(y_ss)
    y_lead = copy(y_ss)
    ε = copy(ε_zero)

    if which == :current
        y_t[j] += h
    elseif which == :lag
        y_lag[j] += h
    elseif which == :lead
        y_lead[j] += h
    else  # :shock
        ε[j] += h
    end
    (y_t, y_lag, y_lead, ε)
end

"""
    _make_args_two(y_ss, ε_zero, w1, j1, h1, w2, j2, h2) → (y_t, y_lag, y_lead, ε)

Build the 4-tuple with perturbations applied to TWO slots simultaneously.
When both perturbations target the same slot, both are applied additively.
"""
function _make_args_two(y_ss::Vector{T}, ε_zero::Vector{T},
                        w1::Symbol, j1::Int, h1::T,
                        w2::Symbol, j2::Int, h2::T) where {T}
    y_t = copy(y_ss)
    y_lag = copy(y_ss)
    y_lead = copy(y_ss)
    ε = copy(ε_zero)

    # Apply first perturbation
    if w1 == :current
        y_t[j1] += h1
    elseif w1 == :lag
        y_lag[j1] += h1
    elseif w1 == :lead
        y_lead[j1] += h1
    else
        ε[j1] += h1
    end

    # Apply second perturbation
    if w2 == :current
        y_t[j2] += h2
    elseif w2 == :lag
        y_lag[j2] += h2
    elseif w2 == :lead
        y_lead[j2] += h2
    else
        ε[j2] += h2
    end

    (y_t, y_lag, y_lead, ε)
end

"""
    _make_args_three(y_ss, ε_zero, w1, j1, h1, w2, j2, h2, w3, j3, h3)

Build the 4-tuple with perturbations applied to THREE slots simultaneously.
"""
function _make_args_three(y_ss::Vector{T}, ε_zero::Vector{T},
                          w1::Symbol, j1::Int, h1::T,
                          w2::Symbol, j2::Int, h2::T,
                          w3::Symbol, j3::Int, h3::T) where {T}
    y_t = copy(y_ss)
    y_lag = copy(y_ss)
    y_lead = copy(y_ss)
    ε = copy(ε_zero)

    for (w, j, h) in ((w1, j1, h1), (w2, j2, h2), (w3, j3, h3))
        if w == :current
            y_t[j] += h
        elseif w == :lag
            y_lag[j] += h
        elseif w == :lead
            y_lead[j] += h
        else
            ε[j] += h
        end
    end

    (y_t, y_lag, y_lead, ε)
end

# =============================================================================
# Hessian (second derivatives)
# =============================================================================

"""
    _compute_hessian(spec::_CompiledSpec{T}, y_ss::Vector{T}, which1::Symbol, which2::Symbol)
        → Array{T, 3}   # n × dim1 × dim2

Compute the Hessian ∂²f_i / ∂a_j ∂b_k for all residual equations i, using the
4-point central difference stencil:

    H[i,j,k] = (f(+h_j,+h_k) - f(+h_j,-h_k) - f(-h_j,+h_k) + f(-h_j,-h_k)) / (4 h_j h_k)

Arguments:
- `which1`, `which2` — argument slots (`:current`, `:lag`, `:lead`, `:shock`)
"""
function _compute_hessian(spec::_CompiledSpec{T}, y_ss::Vector{T},
                          which1::Symbol, which2::Symbol) where {T}
    Hfull = _full_hessian(spec, y_ss)
    o1 = _slot_offset(spec, which1)
    o2 = _slot_offset(spec, which2)
    d1 = _slot_dim(spec, which1)
    d2 = _slot_dim(spec, which2)
    Hfull[:, (o1 + 1):(o1 + d1), (o2 + 1):(o2 + d2)]
end

"""
    _compute_all_hessians(spec::_CompiledSpec{T}, y_ss::Vector{T})
        → Dict{Tuple{Symbol,Symbol}, Array{T,3}}

Compute all 10 unique Hessian blocks for the 4 argument slots
{current, lag, lead, shock}. Only the unique pairs (with which1 ≤ which2 in
canonical ordering) are computed; transpose can be obtained by permuting axes 2–3.

Returns a dictionary mapping `(which1, which2) => H` where `H` is `n × dim1 × dim2`.
"""
function _compute_all_hessians(spec::_CompiledSpec{T}, y_ss::Vector{T}) where {T}
    Hfull = _full_hessian(spec, y_ss)          # build the full tensor ONCE, slice all blocks
    slots = [:current, :lag, :lead, :shock]
    result = Dict{Tuple{Symbol,Symbol}, Array{T,3}}()

    for (a, s1) in enumerate(slots)
        o1 = _slot_offset(spec, s1)
        d1 = _slot_dim(spec, s1)
        for b in a:length(slots)
            s2 = slots[b]
            o2 = _slot_offset(spec, s2)
            d2 = _slot_dim(spec, s2)
            result[(s1, s2)] = Hfull[:, (o1 + 1):(o1 + d1), (o2 + 1):(o2 + d2)]
        end
    end

    result
end

# =============================================================================
# Third derivatives
# =============================================================================

"""
    _third_derivative(spec::_CompiledSpec{T}, y_ss::Vector{T},
                      w1::Symbol, w2::Symbol, w3::Symbol)
        → Array{T, 4}   # n × dim1 × dim2 × dim3

Compute the third derivative ∂³f_i / ∂a_j ∂b_k ∂c_l using the 8-point stencil:

    D3[i,j,k,l] = Σ_{s1,s2,s3 ∈ {-1,+1}} s1·s2·s3 · f(s1·h_j, s2·h_k, s3·h_l) / (8 h_j h_k h_l)

Arguments:
- `w1`, `w2`, `w3` — argument slots (`:current`, `:lag`, `:lead`, `:shock`)
"""
function _third_derivative(spec::_CompiledSpec{T}, y_ss::Vector{T},
                           w1::Symbol, w2::Symbol, w3::Symbol) where {T}
    D3full = _full_third(spec, y_ss)
    o1 = _slot_offset(spec, w1)
    o2 = _slot_offset(spec, w2)
    o3 = _slot_offset(spec, w3)
    d1 = _slot_dim(spec, w1)
    d2 = _slot_dim(spec, w2)
    d3 = _slot_dim(spec, w3)
    D3full[:, (o1 + 1):(o1 + d1), (o2 + 1):(o2 + d2), (o3 + 1):(o3 + d3)]
end
