# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — determinacy-region mapping over parameter grids ([T268])
#
# "Over what region of the parameter space is the equilibrium determinate?" is one of the
# standard questions asked of a linear DSGE model — the Taylor principle being the canonical
# instance. Answering it means re-solving the model at every point of a parameter grid and
# recording the existence/uniqueness verdict, which users otherwise hand-roll around `solve`.
#
# The verdict itself is the Sims (2002) rank test ([T267]); this file only sweeps and packages.
#
# References:
#   Sims, C. A. (2002). Solving linear rational expectations models.
#     Computational Economics 20(1-2), 1-20.
#   Lubik, T. A. & Schorfheide, F. (2003). Computing sunspot equilibria in linear rational
#     expectations models. Journal of Economic Dynamics and Control 28(2), 273-285.
#   Lubik, T. A. & Schorfheide, F. (2004). Testing for indeterminacy: an application to
#     U.S. monetary policy. American Economic Review 94(1), 190-217.

"""
Verdict codes stored in [`DeterminacyMap`](@ref)`.verdict`. Ordered, so a sequential colour
ramp over them is meaningful: worse outcomes are more negative.

| Code | Meaning | `eu` |
|------|---------|------|
| `1` | determinate — a unique stable solution | `[1, 1]` |
| `0` | indeterminate — a continuum of stable solutions (sunspots) | `[1, 0]` |
| `-1` | no stable solution | `[0, ·]` |
| `-2` | the model could not be solved at this grid point | — |
"""
const DETERMINACY_CODES = (determinate=1, indeterminate=0, no_solution=-1, failed=-2)

"""
    determinacy_label(code::Integer) -> String

Return the human-readable verdict name for a [`DETERMINACY_CODES`](@ref) integer code.

# Arguments
- `code::Integer`: verdict code (`1`, `0`, `-1`, or `-2`).

# Returns
- `String`: one of `"determinate"`, `"indeterminate"`, `"no stable solution"`, or `"solve failed"`.

# Throws
- `ArgumentError`: if `code` is not a recognized [`DETERMINACY_CODES`](@ref) value.

# See Also
[`DETERMINACY_CODES`](@ref), [`DeterminacyMap`](@ref), [`determinacy_region`](@ref)
"""
function determinacy_label(code::Integer)
    code == 1 && return "determinate"
    code == 0 && return "indeterminate"
    code == -1 && return "no stable solution"
    code == -2 && return "solve failed"
    throw(ArgumentError("unknown determinacy code $code"))
end

"""
    DeterminacyMap{T}

Result of [`determinacy_region`](@ref): the determinacy verdict of a DSGE model over a grid of
one or two parameters.

# Fields
- `params::Vector{Symbol}` — the swept parameter name(s), 1 or 2 of them
- `axes::Vector{Vector{T}}` — grid values, one vector per swept parameter
- `verdict::Matrix{Int}` — `length(axes[1]) × length(axes[2])` verdict codes
  ([`DETERMINACY_CODES`](@ref)); the second dimension is `1` for a one-parameter sweep
- `eu::Array{Int,3}` — the raw Sims `[existence, uniqueness]` pair at each cell,
  `size(verdict)..., 2`; `[-1, -1]` where the solve failed
- `failures::Dict{Tuple{Int,Int},String}` — error message at each failed cell, keyed by
  grid index
- `base_values::Dict{Symbol,T}` — the parameter vector the sweep varies around
- `div::Float64` — the stable/unstable eigenvalue boundary used
- `method::Symbol` — the linear solver used at each grid point
"""
struct DeterminacyMap{T<:AbstractFloat}
    params::Vector{Symbol}
    axes::Vector{Vector{T}}
    verdict::Matrix{Int}
    eu::Array{Int,3}
    failures::Dict{Tuple{Int,Int},String}
    base_values::Dict{Symbol,T}
    div::Float64
    method::Symbol
end

"""
    is_1d(m::DeterminacyMap) → Bool

`true` when only one parameter was swept.
"""
_dm_is_1d(m::DeterminacyMap) = length(m.params) == 1

# Minimum QZ sweep work (`n1 * n2 * n_endog^3`) before `parallel=:auto` routes
# `determinacy_region` to `Distributed` workers instead of in-process threads (#1093).
const _DETERMINACY_AUTO_DIST_WORK = 1.2e7

@inline _determinacy_auto_distributed(n1::Int, n2::Int, n_endog::Int)::Bool =
    Float64(n1) * Float64(n2) * Float64(n_endog)^3 >= _DETERMINACY_AUTO_DIST_WORK

@inline function _determinacy_n_chunks(n_workers::Int, n_total::Int,
                                       use_kernel_fast::Bool)::Int
    target = use_kernel_fast ? max(n_workers, 1) : max(2 * n_workers, 1)
    return min(target, n_total)
end

function _determinacy_kernel_fast_info(spec::_CompiledSpec{T},
                                       base::Dict{Symbol,T},
                                       pnames::Vector{Symbol}) where {T<:AbstractFloat}
    if T === Float64 && _can_use_compiled_kernel(spec)
        ce = spec.compiled::CompiledEconomy
        free_params = ce.partition.free_params
        s_idx = Int[something(findfirst(==(p), free_params), 0) for p in pnames]
        if all(>(0), s_idx)
            btf = Float64[
                haskey(base, free_params[k]) ? Float64(base[free_params[k]]) : ce.param_values[k]
                for k in eachindex(free_params)
            ]
            # Confirm theta_base did not manually override a derived parameter away from its formula.
            derived_ok = try
                chk_full = Float64.(_build_full_params(ce, btf))
                all(base) do (k, v)
                    ik = get(ce.param_index, k, 0)
                    ik == 0 || isapprox(chk_full[ik], Float64(v); rtol=1e-12, atol=1e-12)
                end
            catch err
                err isa InterruptException && rethrow()
                false
            end
            if derived_ok
                return (true, ce, btf, s_idx)
            end
        end
    end
    return (false, nothing, Float64[], Int[])
end

function _determinacy_prep_state(spec::_CompiledSpec{T},
                                 base::Dict{Symbol,T},
                                 pnames::Vector{Symbol},
                                 gaxes::Vector{Vector{T}},
                                 div::Real,
                                 rank_rtol::Real;
                                 pre_coloring::Union{Nothing,Tuple{Vector{Int},Int}}=nothing) where {T<:AbstractFloat}
    n1 = length(gaxes[1])
    n2 = length(pnames) == 2 ? length(gaxes[2]) : 1

    base_ss = if !isempty(spec.steady_state) && length(spec.steady_state) == spec.n_endog
        copy(spec.steady_state)
    elseif spec.linear && spec.ss_fn === nothing
        zeros(T, spec.n_endog)
    else
        T[]
    end

    ss_tol = T(1e-10)
    if !isempty(base_ss) && !(spec.linear && spec.ss_fn === nothing)
        base_r = try
            rn, _ = _ss_residual_norm(spec, base_ss)
            rn
        catch err
            err isa InterruptException && rethrow()
            T(Inf)
        end
        if isfinite(base_r) && base_r <= T(SS_RESIDUAL_TOL)
            ss_tol = min(T(SS_RESIDUAL_TOL), max(T(1e-10), T(10) * base_r))
        end
    end

    use_kernel_fast, ce_opt, base_theta_free, swept_free_idx =
        _determinacy_kernel_fast_info(spec, base, pnames)
    ε0 = Float64[]
    coloring = nothing

    if use_kernel_fast
        ce = ce_opt::CompiledEconomy
        ε0 = zeros(Float64, length(ce.exog))
        coloring = if pre_coloring !== nothing
            pre_coloring
        else
            sp = ce.sparsity
            _greedy_column_coloring(hcat(sp.S_lag, sp.S_cur, sp.S_lead, sp.S_shock))
        end
    end

    return (
        spec=spec, base=base, pnames=pnames, gaxes=gaxes,
        n1=n1, n2=n2, div=T(div), rank_rtol=T(rank_rtol),
        base_ss=base_ss, ss_tol=ss_tol,
        use_kernel_fast=use_kernel_fast, ce=ce_opt,
        base_theta_free=base_theta_free, swept_free_idx=swept_free_idx,
        ε0=ε0, pre_coloring=coloring,
    )
end

function _determinacy_solve_ss_warm(sp_pt::_CompiledSpec{T},
                                    base_ss::Vector{T}) where {T<:AbstractFloat}
    if !isempty(base_ss) && sp_pt.ss_fn === nothing
        try
            return compute_steady_state(sp_pt; initial_guess=base_ss)
        catch err
            err isa InterruptException && rethrow()
        end
    end
    return compute_steady_state(sp_pt)
end

function _determinacy_eval_point(st, idx::Int)
    n1 = st.n1
    i = ((idx - 1) % n1) + 1
    j = ((idx - 1) ÷ n1) + 1
    spec = st.spec
    T = eltype(st.base_ss)
    pnames = st.pnames
    gaxes = st.gaxes
    n_swept = length(pnames)

    try
        local e::Vector{Int}
        if st.use_kernel_fast
            ce = st.ce::CompiledEconomy
            θ_free = copy(st.base_theta_free)
            θ_free[st.swept_free_idx[1]] = gaxes[1][i]
            n_swept == 2 && (θ_free[st.swept_free_idx[2]] = gaxes[2][j])
            θ_full = Float64.(_build_full_params(ce, θ_free))

            y_ss = if spec.linear && spec.ss_fn === nothing
                st.base_ss
            else
                reuse_ok = false
                if !isempty(st.base_ss)
                    try
                        F_ss = residual(ce.kernel, st.base_ss, st.base_ss, st.base_ss, st.ε0, θ_full)
                        reuse_ok = all(isfinite, F_ss) && maximum(abs, F_ss; init=0.0) <= st.ss_tol
                    catch err
                        err isa InterruptException && rethrow()
                        reuse_ok = false
                    end
                end
                if reuse_ok
                    st.base_ss
                else
                    pv = copy(st.base)
                    pv[pnames[1]] = gaxes[1][i]
                    n_swept == 2 && (pv[pnames[2]] = gaxes[2][j])
                    sp_solved = _determinacy_solve_ss_warm(_respec(spec, pv), st.base_ss)
                    sp_solved.steady_state
                end
            end

            used_fast_jac = false
            local J_lag::Matrix{Float64}, J_cur::Matrix{Float64}, J_lead::Matrix{Float64}, J_shock::Matrix{Float64}
            try
                J_lag, J_cur, J_lead, J_shock = _colored_kernel_jacobians_dyn(
                    ce, y_ss, st.ε0, θ_full; coloring=st.pre_coloring)
                used_fast_jac = all(isfinite, J_cur) && all(isfinite, J_lag) &&
                                all(isfinite, J_lead) && all(isfinite, J_shock)
            catch err
                (err isa MethodError || err isa DomainError || err isa TypeError || err isa InexactError) || rethrow()
                used_fast_jac = false
            end

            if used_fast_jac
                _, L_ε = _shock_covariance_from_ce(ce, θ_full)
                f_ε = isempty(ce.exog) ? J_shock : Matrix{Float64}(J_shock * L_ε)
                e = _solve_qz_eu_only(J_cur, J_lag, J_lead, f_ε;
                                      div=st.div, cluster_tol=1e-6, rank_rtol=st.rank_rtol)
            else
                pv = copy(st.base)
                pv[pnames[1]] = gaxes[1][i]
                n_swept == 2 && (pv[pnames[2]] = gaxes[2][j])
                sp_pt = _update_steady_state(_respec(spec, pv), copy(y_ss))
                ld, f_lead = _linearize_with_lead(sp_pt)
                f_0_pt, f_1_pt, f_ε_pt, _ = _extract_raw_jacobians(ld)
                e = _solve_qz_eu_only(f_0_pt, f_1_pt, f_lead, f_ε_pt;
                                      div=st.div, cluster_tol=1e-6, rank_rtol=st.rank_rtol)
            end
        else
            pv = copy(st.base)
            pv[pnames[1]] = gaxes[1][i]
            n_swept == 2 && (pv[pnames[2]] = gaxes[2][j])
            sp_pt = _respec(spec, pv)
            if sp_pt.linear && sp_pt.ss_fn === nothing
                sp_pt = _update_steady_state(sp_pt, zeros(T, sp_pt.n_endog))
            elseif !isempty(st.base_ss)
                reuse_ok = try
                    rn, _ = _ss_residual_norm(sp_pt, st.base_ss)
                    isfinite(rn) && rn <= st.ss_tol
                catch err
                    err isa InterruptException && rethrow()
                    false
                end
                sp_pt = reuse_ok ? _update_steady_state(sp_pt, copy(st.base_ss)) :
                                   _determinacy_solve_ss_warm(sp_pt, st.base_ss)
            else
                sp_pt = compute_steady_state(sp_pt)
            end
            ld, f_lead = _linearize_with_lead(sp_pt)
            f_0_pt, f_1_pt, f_ε_pt, _ = _extract_raw_jacobians(ld)
            e = _solve_qz_eu_only(f_0_pt, f_1_pt, f_lead, f_ε_pt;
                                  div=st.div, cluster_tol=T(1e-6), rank_rtol=st.rank_rtol)
        end

        v = e[1] == 0 ? DETERMINACY_CODES.no_solution :
            (e[2] == 1 ? DETERMINACY_CODES.determinate :
                         DETERMINACY_CODES.indeterminate)
        return (v, e[1], e[2], nothing)
    catch err
        err isa InterruptException && rethrow()
        return (DETERMINACY_CODES.failed, -1, -1, sprint(showerror, err))
    end
end

function _dist_determinacy_init_ir(ir::EconomyIR, ce::CompiledEconomy,
                                   y_ss::Vector{Float64}, linear::Bool,
                                   varnames::Union{Nothing,Vector{String}},
                                   base::Dict{Symbol,Float64},
                                   pnames::Vector{Symbol},
                                   gaxes::Vector{Vector{Float64}},
                                   div::Float64, rank_rtol::Float64,
                                   verbose::Bool,
                                   pre_coloring::Union{Nothing,Tuple{Vector{Int},Int}}=nothing)
    free_params = ce.partition.free_params
    θ_free = Float64[
        haskey(base, free_params[k]) ? base[free_params[k]] : ce.param_values[k]
        for k in eachindex(free_params)
    ]
    spec = _compiled_spec_from_ir(
        ir, ce, θ_free, y_ss;
        linear=linear,
        include_steady_state=!isempty(y_ss),
        varnames=varnames,
    )
    st = _determinacy_prep_state(spec, base, pnames, gaxes, div, rank_rtol;
                                 pre_coloring=pre_coloring)
    return (st=st, verbose=verbose)
end

function _dist_determinacy_init_spec(spec::_CompiledSpec, base, pnames::Vector{Symbol},
                                     gaxes, div::Real, rank_rtol::Real, verbose::Bool,
                                     pre_coloring::Union{Nothing,Tuple{Vector{Int},Int}}=nothing)
    st = _determinacy_prep_state(spec, base, pnames, gaxes, div, rank_rtol;
                                 pre_coloring=pre_coloring)
    return (st=st, verbose=verbose)
end

function _dist_determinacy_chunk(payload, rng_chunk::UnitRange{Int})
    st = payload.st
    m = length(rng_chunk)
    v_out = Vector{Int}(undef, m)
    e1_out = Vector{Int}(undef, m)
    e2_out = Vector{Int}(undef, m)
    fail_out = Tuple{Int,String}[]
    eval_fn = () -> begin
        @inbounds for (k, idx) in enumerate(rng_chunk)
            v, e1, e2, msg = _determinacy_eval_point(st, idx)
            v_out[k] = v
            e1_out[k] = e1
            e2_out[k] = e2
            msg !== nothing && push!(fail_out, (idx, msg))
        end
    end
    payload.verbose ? eval_fn() : _suppress_warnings(eval_fn)
    return (rng_chunk, v_out, e1_out, e2_out, fail_out)
end

"""
    determinacy_region(spec, θ_base=spec.param_values; params, grids, …) → DeterminacyMap

Sweep one or two parameters of a DSGE model and record the determinacy verdict at each grid
point.

# Arguments
- `spec::_CompiledSpec` — the model. It is re-specified at each grid point through the shared
  `_respec` helper, so `linear=`, augmentation metadata and the steady-state function are
  preserved; the steady state is recomputed per point by `solve`.
- `θ_base` — parameter values to hold fixed away from the swept dimensions. Defaults to the
  model's own values.

# Keyword Arguments
- `params` — a `Symbol` or a 1-2 element collection of `Symbol`s to sweep
- `grids` — matching grid values: one vector for a single parameter, or a 2-element
  collection of vectors
- `div::Real=1.0+1e-8` — stable/unstable eigenvalue boundary, forwarded to the solver so
  knife-edge classification is controllable
- `rank_rtol::Real=default_abstol(T)` — relative tolerance of the Sims rank tests
- `method::Symbol=:gensys` — linear solver (`:gensys`, `:klein`, `:blanchard_kahn`)
- `threaded::Bool=true` — evaluate grid points on all available threads. Each point builds
  its own spec and solution, so there is no shared mutable state; results are written to
  disjoint indices and are therefore identical to the serial sweep.
- `verbose::Bool=false` — when `false` (default), suppress per-point solver warnings across
  determinacy boundaries; every non-determinate cell is still recorded in `verdict` and
  every failure in `failures`.
- `parallel::Symbol=:threads` — execution backend (`:threads`, `:distributed`, or `:auto`
  switching to `Distributed` workers when `workers` is specified or when
  `Distributed.nworkers() > 1` and the QZ sweep work `n1 * n2 * n_endog^3 >= 1.2e7`).
- `workers::Union{Nothing,AbstractVector{Int}}=nothing` — optional explicit worker process
  IDs used when `parallel` resolves to `:distributed`.

# Failures
A grid point that cannot be solved at all — a steady state that does not converge, a singular
system, a parameter value outside the model's domain — is recorded as code `-2` with its error
message in `failures`, and the sweep continues. Only `InterruptException` propagates.

# Examples
```julia
spec = compute_steady_state(nk_spec)
m = determinacy_region(spec; params=:phi_pi, grids=range(0.0, 3.0; length=61))
report(m)                       # boundary at the Taylor principle
```
"""
function determinacy_region(spec::_CompiledSpec{T},
                            theta_base::AbstractDict{Symbol,<:Real}=spec.param_values;
                            params,
                            grids,
                            div::Real=_qz_default_div(T),
                            rank_rtol::Real=default_abstol(T),
                            method::Symbol=:gensys,
                            threaded::Bool=true,
                            verbose::Bool=false,
                            parallel::Symbol=:threads,
                            workers::Union{Nothing,AbstractVector{Int}}=nothing) where {T<:AbstractFloat}
    _validate_parallel_kwargs(parallel, workers)
    pnames = params isa Symbol ? [params] : collect(Symbol.(params))
    (1 <= length(pnames) <= 2) || throw(ArgumentError(
        "determinacy_region sweeps 1 or 2 parameters, got $(length(pnames))"))
    for p in pnames
        p in spec.params || throw(ArgumentError(
            "parameter :$p is not a parameter of this model (have $(spec.params))"))
    end
    length(unique(pnames)) == length(pnames) || throw(ArgumentError(
        "the swept parameters must be distinct, got $pnames"))
    method in (:gensys, :klein, :blanchard_kahn) || throw(ArgumentError(
        "method must be :gensys, :klein, or :blanchard_kahn; got :$method"))

    # A bare vector is the natural spelling for one parameter; a collection of vectors for two.
    gaxes = if length(pnames) == 1 && !(grids isa Tuple) &&
               !(grids isa AbstractVector{<:AbstractVector})
        [collect(T, grids)]
    else
        [collect(T, g) for g in grids]
    end
    length(gaxes) == length(pnames) || throw(ArgumentError(
        "got $(length(pnames)) parameter(s) but $(length(gaxes)) grid(s)"))
    all(!isempty, gaxes) || throw(ArgumentError("grids must be non-empty"))

    base = Dict{Symbol,T}(k => T(v) for (k, v) in theta_base)
    n1 = length(gaxes[1])
    n2 = length(pnames) == 2 ? length(gaxes[2]) : 1

    auto_dist = _determinacy_auto_distributed(n1, n2, spec.n_endog)
    backend = _resolve_parallel_backend(parallel, workers; auto_distributed=auto_dist)

    verdict = Matrix{Int}(undef, n1, n2)
    eu = Array{Int,3}(undef, n1, n2, 2)
    msgs = Vector{Union{Nothing,String}}(nothing, n1 * n2)   # flat ⇒ no lock when threaded

    if backend === :distributed
        n_total = n1 * n2
        use_kernel_fast, ce_opt, _, _ = _determinacy_kernel_fast_info(spec, base, pnames)
        pre_coloring = if use_kernel_fast
            sp = (ce_opt::CompiledEconomy).sparsity
            _greedy_column_coloring(hcat(sp.S_lag, sp.S_cur, sp.S_lead, sp.S_shock))
        else
            nothing
        end
        sid, wpids = if T === Float64 && spec.ir isa EconomyIR && spec.compiled isa CompiledEconomy
            _distributed_session_open(
                _dist_determinacy_init_ir,
                (spec.ir, spec.compiled, copy(spec.steady_state), spec.linear,
                 spec.varnames, base, pnames, gaxes, Float64(div), Float64(rank_rtol),
                 verbose, pre_coloring),
                workers)
        else
            _distributed_session_open(
                _dist_determinacy_init_spec,
                (spec, base, pnames, gaxes, div, rank_rtol, verbose, pre_coloring),
                workers)
        end
        n_chunks = _determinacy_n_chunks(length(wpids), n_total, use_kernel_fast)
        chunks = _chunk_ranges(n_total, n_chunks)
        outs = try
            _distributed_session_map(_dist_determinacy_chunk, sid, chunks, wpids)
        finally
            _distributed_session_close(sid, wpids)
        end
        for (rng_chunk, v_out, e1_out, e2_out, fail_out) in outs
            @inbounds for (k, idx) in enumerate(rng_chunk)
                i = ((idx - 1) % n1) + 1
                j = ((idx - 1) ÷ n1) + 1
                verdict[i, j] = v_out[k]
                eu[i, j, 1] = e1_out[k]
                eu[i, j, 2] = e2_out[k]
            end
            for (idx, msg) in fail_out
                msgs[idx] = msg
            end
        end
    else
        st = _determinacy_prep_state(spec, base, pnames, gaxes, div, rank_rtol)

        function evaluate!(idx::Int)
            i = ((idx - 1) % n1) + 1
            j = ((idx - 1) ÷ n1) + 1
            v, e1, e2, msg = _determinacy_eval_point(st, idx)
            verdict[i, j] = v
            eu[i, j, 1] = e1
            eu[i, j, 2] = e2
            msg !== nothing && (msgs[idx] = msg)
            return nothing
        end

        run_sweep() = _parallel_for(evaluate!, n1 * n2; threaded=threaded, greedy=true,
                                    max_threads=_default_qz_threads())
        verbose ? run_sweep() : _suppress_warnings(run_sweep)
    end

    failures = Dict{Tuple{Int,Int},String}()
    for idx in 1:(n1 * n2)
        m = msgs[idx]
        m === nothing && continue
        failures[(((idx - 1) % n1) + 1, ((idx - 1) ÷ n1) + 1)] = m
    end

    return DeterminacyMap{T}(pnames, gaxes, verdict, eu, failures, base,
                             Float64(div), method)
end

"""
    determinacy_boundary(m::DeterminacyMap) → Vector

For a ONE-parameter sweep, the grid values at which the verdict changes, reported as the
midpoint of each bracketing pair. Empty when the verdict is constant across the grid.

Pairs involving a **failed** grid point are skipped: a solve failure is missing information, not
a determinacy region, so the step from "failed" to "determinate" is not a boundary crossing and
reporting it as one would invent a frontier out of a numerical gap.

The resolution of a boundary located this way is the grid spacing — refine the grid to sharpen
it. Errors for a two-parameter sweep, where the boundary is a curve rather than a set of points.
"""
function determinacy_boundary(m::DeterminacyMap{T}) where {T}
    _dm_is_1d(m) || throw(ArgumentError(
        "determinacy_boundary is defined for a one-parameter sweep; this map sweeps " *
        "$(length(m.params)) parameters — read `verdict` directly."))
    g = m.axes[1]
    v = vec(m.verdict)
    fail = DETERMINACY_CODES.failed
    return T[(g[i] + g[i+1]) / 2 for i in 1:(length(g)-1)
             if v[i] != v[i+1] && v[i] != fail && v[i+1] != fail]
end

"""
    _dm_counts(m::DeterminacyMap) → Vector{Pair{String,Int}}

Cell counts per verdict category, in code order, omitting empty categories.
"""
function _dm_counts(m::DeterminacyMap)
    out = Pair{String,Int}[]
    for code in (1, 0, -1, -2)
        c = count(==(code), m.verdict)
        c > 0 && push!(out, determinacy_label(code) => c)
    end
    return out
end

# Single characters for the terminal map; `report` prints the legend alongside.
_dm_char(code::Integer) = code == 1 ? 'D' : code == 0 ? 'I' : code == -1 ? '.' : 'x'

function Base.show(io::IO, m::DeterminacyMap{T}) where {T}
    dims = join(string.(length.(m.axes)), "×")
    print(io, "DeterminacyMap{$T}: ", join(string.(m.params), " × "), " ($dims grid), ",
          count(==(1), m.verdict), "/", length(m.verdict), " determinate")
end

"""
    report(m::DeterminacyMap)

Print the determinacy sweep: setup, verdict counts, an ASCII map of the grid, and — for a
one-parameter sweep — the located boundary.

The map is drawn with the first parameter on the vertical axis (ascending downward) and the
second on the horizontal, so the printed layout matches `m.verdict` element for element.
"""
function report(io::IO, m::DeterminacyMap{T}) where {T}
    n1, n2 = size(m.verdict)

    setup = Any[
        "Swept parameters"  join(string.(m.params), ", ");
        "Grid"              join(string.(length.(m.axes)), " × ");
        "Range"             join([string(_fmt(first(a); digits=4), " … ",
                                         _fmt(last(a); digits=4)) for a in m.axes], ",  ");
        "Solver"            ":$(m.method)";
        "div"               _fmt(m.div; digits=10)
    ]
    _pretty_table(io, setup; title="Determinacy Region", column_labels=["", ""],
                  alignment=[:l, :r])

    total = length(m.verdict)
    counts = _dm_counts(m)
    cdata = Matrix{Any}(undef, length(counts), 3)
    for (r, p) in enumerate(counts)
        cdata[r, 1] = first(p)
        cdata[r, 2] = last(p)
        cdata[r, 3] = _fmt(100 * last(p) / total; digits=1) * "%"
    end
    _pretty_table(io, cdata; title="Verdicts", column_labels=["Region", "Cells", "Share"],
                  alignment=[:l, :r, :r])

    # ASCII map. Wide grids are printed in full — truncating a determinacy map would hide
    # exactly the boundary the user is looking for.
    println(io)
    println(io, "  Map  (D determinate, I indeterminate, . no stable solution, x solve failed)")
    if _dm_is_1d(m)
        println(io, "  ", String([_dm_char(v) for v in vec(m.verdict)]))
        println(io, "  ", string(m.params[1]), ": ", _fmt(first(m.axes[1]); digits=4),
                " → ", _fmt(last(m.axes[1]); digits=4))
        b = determinacy_boundary(m)
        if isempty(b)
            println(io, "  No determinacy boundary located on this grid.")
        else
            println(io, "  Boundary at ", join([_fmt(x; digits=4) for x in b], ", "),
                    "  (± half a grid step)")
        end
    else
        for i in 1:n1
            println(io, "  ", String([_dm_char(m.verdict[i, j]) for j in 1:n2]))
        end
        println(io, "  rows: ", string(m.params[1]), " ", _fmt(first(m.axes[1]); digits=4),
                " → ", _fmt(last(m.axes[1]); digits=4), " (top→bottom)")
        println(io, "  cols: ", string(m.params[2]), " ", _fmt(first(m.axes[2]); digits=4),
                " → ", _fmt(last(m.axes[2]); digits=4), " (left→right)")
    end

    if !isempty(m.failures)
        println(io)
        println(io, "  $(length(m.failures)) grid point(s) failed to solve; first message:")
        k = first(sort(collect(keys(m.failures))))
        println(io, "    at ", k, ": ", first(split(m.failures[k], '\n')))
    end
    return nothing
end

report(m::DeterminacyMap) = report(stdout, m)
