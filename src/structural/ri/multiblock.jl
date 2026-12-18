# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
General ``K``-block (``K \\ge 2``), multi-shock Rational Inattention attention
allocation solver (Maćkowiak & Wiederholt 2009, 2015).

Computes the optimal water-filling allocation of total Shannon capacity
``\\kappa = \\sum_{k=1}^K \\kappa_k(\\omega)`` across ``K`` blocks at a common
shadow cost ``\\omega``, jointly with the general-equilibrium fixed point for
endogenous consensus prices ``p_{k,t} = \\bar{\\mathbb{E}}_t[(1 - r_k) q_{k,t} + r_k p_{k,t}]``
across all fundamental shocks ``1:m_k`` (zero shock-column truncation).
"""

# =============================================================================
# Compact Block Normalization (~45 LOC, replacing 270-LOC _rimw_parse_block)
# =============================================================================

function _as_ri_block(
    ::Type{TW},
    block,
    label::String,
    default_units::Symbol,
) where {TW<:AbstractFloat}
    if block isa RationalInattentionProblem
        size(block.H, 2) == 1 || throw(ArgumentError(
            "$label block must have scalar tracking target (size(H, 2) == 1), got $(size(block.H, 2))"))
        block.B_u === nothing || throw(ArgumentError(
            "$label block cannot have endogenous state feedback B_u !== nothing"))
        return _promote_ri_problem(TW, block)
    elseif block isa Tuple
        if length(block) in (2, 3) &&
           (block[1] isa Real || block[1] isa Tuple || block[1] isa AbstractVector) &&
           block[2] isa Real
            w = length(block) == 3 ? block[3] : one(TW)
            w isa Real || throw(ArgumentError("$label tuple weight must be Real, got $(typeof(w))"))
            return _as_ri_block(TW, (rho=block[1], sigma=block[2], weight=w), label, default_units)
        elseif length(block) in (3, 4)
            nt = length(block) == 3 ?
                (A=block[1], B=block[2], H=block[3]) :
                (A=block[1], B=block[2], H=block[3], M=block[4])
            return _as_ri_block(TW, nt, label, default_units)
        end
        throw(ArgumentError("$label Tuple block must be (rho, sigma[, weight]) or (A, B, H[, M])."))
    elseif block isa NamedTuple
        beta = haskey(block, :beta) ? TW(block.beta) : TW(0.99)
        units = haskey(block, :units) ? Symbol(block.units) : default_units
        aname = [startswith(label, "p_") ? label : "p_$(label)"]
        if haskey(block, :A)
            haskey(block, :H) || throw(ArgumentError("$label matrix block must include :H"))
            A = _ri_to_square_mat(TW, block.A)
            H = _ri_to_colmat(TW, block.H)
            B = if haskey(block, :B)
                _ri_to_colmat(TW, block.B)
            elseif haskey(block, :Q)
                L_Q = _psd_sqrt(TW, _ri_to_square_mat(TW, block.Q))
                haskey(block, :G) ? _ri_to_colmat(TW, block.G) * L_Q : L_Q
            else
                throw(ArgumentError("$label matrix block must specify :B or :Q"))
            end
            M_raw = haskey(block, :M) ? block.M :
                    haskey(block, :R) ? block.R :
                    haskey(block, :weight) ? block.weight :
                    haskey(block, :payoff_weight) ? block.payoff_weight : one(TW)
            M = _ri_to_square_mat(TW, M_raw)
            size(M) == (1, 1) && M[1, 1] > zero(TW) || throw(ArgumentError(
                "$label payoff weight must be positive 1×1, got $M"))
            return RationalInattentionProblem(
                A, B, H; M=M, beta=beta, omega=one(TW), units=units, action_names=aname)
        elseif haskey(block, :rho) && haskey(block, :sigma)
            sig = TW(block.sigma)
            (isfinite(sig) && sig > zero(TW)) || throw(ArgumentError("$label sigma must be finite and > 0, got $sig"))
            wt = TW(haskey(block, :weight) ? block.weight :
                    haskey(block, :payoff_weight) ? block.payoff_weight : one(TW))
            (isfinite(wt) && wt > zero(TW)) || throw(ArgumentError("$label weight must be finite and > 0, got $wt"))
            proc = haskey(block, :process) ? Symbol(block.process) : :level
            proc in (:level, :growth) || throw(ArgumentError("$label process must be :level or :growth, got :$proc"))
            rho_raw = block.rho
            if rho_raw isa Real
                rho = TW(rho_raw)
                if proc === :level
                    A, B, H, sn = fill(rho, 1, 1), fill(sig, 1, 1), ones(TW, 1, 1), ["x1"]
                else
                    A = TW[one(TW) rho; zero(TW) rho]
                    B = reshape(TW[sig, sig], 2, 1)
                    H = reshape(TW[one(TW), zero(TW)], 2, 1)
                    sn = ["level", "growth"]
                end
            elseif rho_raw isa Union{AbstractVector,Tuple} && length(rho_raw) == 2
                r1, r2 = TW(rho_raw[1]), TW(rho_raw[2])
                A = TW[r1 + r2  -r1 * r2; one(TW) zero(TW)]
                B = reshape(TW[sig, zero(TW)], 2, 1)
                H = reshape(TW[one(TW), zero(TW)], 2, 1)
                sn = ["x_t", "x_lag1"]
            else
                throw(ArgumentError("$label rho must be Real or 2-element AR(2) roots"))
            end
            return RationalInattentionProblem(
                A, B, H; M=fill(wt, 1, 1), beta=beta, omega=one(TW), units=units,
                state_names=sn, action_names=aname, shock_names=["w1"])
        end
        throw(ArgumentError("$label NamedTuple block must provide (:rho, :sigma) or (:A, :B/:Q, :H)"))
    end
    throw(ArgumentError("$label block must be a RationalInattentionProblem, NamedTuple, or Tuple; got $(typeof(block))"))
end

# =============================================================================
# MultiBlockRIProblem Constructors
# =============================================================================

function _resolve_mb_r(::Type{T}, r_in, K::Int) where {T<:AbstractFloat}
    if r_in isa Real
        rv = zeros(T, K)
        rv[1] = T(r_in)
        return rv
    elseif r_in isa AbstractVector{<:Real}
        length(r_in) == K || throw(ArgumentError(
            "strategic_complementarity vector must have length K = $K, got $(length(r_in))"))
        return T[T(x) for x in r_in]
    end
    throw(ArgumentError("strategic_complementarity must be a Real or length-$K vector"))
end

"""
    MultiBlockRIProblem(blocks; capacity=nothing, omega=nothing, channel=nothing,
                        units=nothing, strategic_complementarity=0.85, horizon=40,
                        block_names=nothing) -> MultiBlockRIProblem{T}

Construct a ``K``-block (``K \\ge 2``), multi-shock Rational Inattention problem.
`blocks` may be a vector of `Symbol => block` pairs or a vector of block specs
(`RationalInattentionProblem`, `NamedTuple`, or `Tuple`).

# Keyword Arguments
- `capacity::Union{Nothing,Real}=nothing`: total shared Shannon capacity across blocks (mutually exclusive with `omega` and `channel`).
- `omega::Union{Nothing,Real}=nothing`: common marginal shadow cost of attention across blocks.
- `channel::Union{Nothing,Shannon}=nothing`: [`Shannon`](@ref) information channel specifying shared capacity or cost.
- `units::Union{Nothing,Symbol}=nothing`: information units (`:bits` or `:nats`; inferred from `channel` or capacity/cost mode when `nothing`).
- `strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85`: scalar or length-`K` vector of strategic complementarity parameters ``r_k \\in [0, 1)``.
- `horizon::Int=40`: impulse-response truncation horizon for general-equilibrium price feedback.
- `block_names::Union{Nothing,AbstractVector{<:Union{Symbol,AbstractString}}}=nothing`: optional custom names for unnamed block inputs.
"""
function MultiBlockRIProblem(
    blocks::AbstractVector;
    capacity::Union{Nothing,Real}=nothing,
    omega::Union{Nothing,Real}=nothing,
    channel::Union{Nothing,Shannon}=nothing,
    units::Union{Nothing,Symbol}=nothing,
    strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85,
    horizon::Int=40,
    block_names::Union{Nothing,AbstractVector{<:Union{Symbol,AbstractString}}}=nothing,
)
    K = length(blocks)
    K >= 2 || throw(ArgumentError("MultiBlockRIProblem requires at least 2 blocks, got $K"))

    bnames = Vector{Symbol}(undef, K)
    raw_blocks = Vector{Any}(undef, K)
    for k in 1:K
        item = blocks[k]
        if item isa Pair
            bnames[k] = Symbol(item.first)
            raw_blocks[k] = item.second
        else
            bnames[k] = block_names !== nothing ? Symbol(block_names[k]) :
                        (k == 1 ? :agg : k == 2 ? :idio : Symbol("block_", k))
            raw_blocks[k] = item
        end
    end

    # Infer element type T (preserving Float32 when all RationalInattentionProblem inputs are Float32)
    ri_probs = [b for b in raw_blocks if b isa RationalInattentionProblem]
    T = if !isempty(ri_probs) && all(p -> eltype(p.A) === Float32, ri_probs)
        Float32
    elseif !isempty(ri_probs)
        promote_type(Float64, (eltype(p.A) for p in ri_probs)...)
    else
        Float64
    end

    # Resolve shared units across blocks
    explicit_units = if channel !== nothing
        channel.units
    elseif units !== nothing
        units
    else
        first_u = nothing
        for b in raw_blocks
            if b isa RationalInattentionProblem
                first_u = b.units
                break
            elseif b isa NamedTuple && haskey(b, :units)
                first_u = Symbol(b.units)
                break
            end
        end
        first_u === nothing ? :bits : first_u
    end
    explicit_units in (:bits, :nats) || throw(ArgumentError("units must be :bits or :nats, got :$explicit_units"))

    # Check consistency across blocks that explicitly specify units
    block_objs = Vector{RationalInattentionProblem{T}}(undef, K)
    for k in 1:K
        bk = _as_ri_block(T, raw_blocks[k], string(bnames[k]), explicit_units)
        if raw_blocks[k] isa NamedTuple && haskey(raw_blocks[k], :units)
            Symbol(raw_blocks[k].units) === explicit_units || throw(ArgumentError(
                "Block $(bnames[k]) units (:$(raw_blocks[k].units)) must match problem units (:$explicit_units)"))
        elseif raw_blocks[k] isa RationalInattentionProblem && k > 1 && units === nothing && channel === nothing
            bk.units === block_objs[1].units || throw(ArgumentError(
                "Block $(bnames[k]) units (:$(bk.units)) must match first block units (:$(block_objs[1].units))"))
        end
        block_objs[k] = bk
    end

    ch_units = (channel === nothing && units === nothing && omega !== nothing) ? :nats : explicit_units
    cap_T, om_T, _, ch_T = _ri_resolve_channel(T, capacity, omega, channel, ch_units)
    u_eff = explicit_units
    if cap_T !== nothing && !(isfinite(cap_T) && cap_T > zero(T))
        throw(ArgumentError("capacity must be finite and > 0, got $capacity"))
    end
    if om_T !== nothing && !(isfinite(om_T) && om_T > zero(T))
        throw(ArgumentError("omega must be finite and > 0, got $omega"))
    end
    r_vec = _resolve_mb_r(T, strategic_complementarity, K)

    return MultiBlockRIProblem{T}(bnames, block_objs, ch_T, r_vec, horizon, u_eff)
end

# =============================================================================
# Internal Multi-Block K-Block Multi-Shock Helpers
# =============================================================================

function _rimw_nominal_irf(
    A::Matrix{TW},
    B::Matrix{TW},
    H::Matrix{TW},
    L::Int,
) where {TW<:AbstractFloat}
    _, m_a = size(B)
    q_irf = Matrix{TW}(undef, L, m_a)
    for j in 1:m_a
        x = copy(@view B[:, j])
        q_irf[1, j] = dot(@view(H[:, 1]), x)
        for h in 2:L
            x = A * x
            q_irf[h, j] = dot(@view(H[:, 1]), x)
        end
    end
    return q_irf
end

function _rimw_build_aug_static(A::Matrix{TW}, B::Matrix{TW}, L::Int, r::TW) where {TW<:AbstractFloat}
    r == zero(TW) && return (A_aug=A, B_aug=B, use_aug=false)
    n_a, m_a = size(B)
    n_w = m_a * L
    n_aug = n_a + n_w

    A_aug = zeros(TW, n_aug, n_aug)
    @views A_aug[1:n_a, 1:n_a] .= A
    for l in 2:L
        r_idx = n_a + (l - 1) * m_a
        c_idx = n_a + (l - 2) * m_a
        for j in 1:m_a
            A_aug[r_idx + j, c_idx + j] = one(TW)
        end
    end

    B_aug = zeros(TW, n_aug, m_a)
    @views B_aug[1:n_a, :] .= B
    for j in 1:m_a
        B_aug[n_a + j, j] = one(TW)
    end
    return (A_aug=A_aug, B_aug=B_aug, use_aug=true)
end

function _rimw_make_H_aug(
    H::Matrix{TW},
    n_a::Int,
    m_a::Int,
    static_aug,
    y_irf::Matrix{TW},
    r::TW,
    L::Int,
) where {TW<:AbstractFloat}
    !static_aug.use_aug && return H
    n_aug = size(static_aug.A_aug, 1)
    H_aug = zeros(TW, n_aug, 1)
    @views H_aug[1:n_a, 1] .= H[:, 1]
    for l in 1:L
        base = n_a + (l - 1) * m_a
        for j in 1:m_a
            H_aug[base + j, 1] = -r * y_irf[l, j]
        end
    end
    return H_aug
end

function _rimw_consensus_irf_mats(
    A::Matrix{TW},
    B_unit::AbstractMatrix{TW},
    H_col::AbstractMatrix{TW},
    K_gain::Matrix{TW},
    Y_signal::Matrix{TW},
    L::Int,
) where {TW<:AbstractFloat}
    m = size(B_unit, 2)
    n = size(A, 1)
    KY = size(Y_signal, 2) == 0 ? zeros(TW, n, n) : K_gain * Matrix{TW}(Y_signal')
    F = Matrix{TW}(H_col')

    out = Matrix{TW}(undef, L, m)
    for j in 1:m
        x = Matrix{TW}(B_unit)[:, j]
        xbar = KY * x
        out[1, j] = (F * xbar)[1]
        for h in 2:L
            x = A * x
            xbar_prior = A * xbar
            xbar = xbar_prior + KY * (x - xbar_prior)
            out[h, j] = (F * xbar)[1]
        end
    end
    return out
end

function _rimw_try_fp(
    A::Matrix{TW},
    B::Matrix{TW},
    Q::Matrix{TW},
    Obase::Matrix{TW},
    beta::TW,
    omega::TW,
    tol_inner::TW;
    Sigma_uncond::Union{Nothing,Matrix{TW}}=nothing,
    Xi_zero::Union{Nothing,Matrix{TW}}=nothing,
    warm_ref::Ref{Any}=Ref{Any}(nothing),
) where {TW<:AbstractFloat}
    try
        r = _ri_solve_fixed_omega(
            A, B, Q, Obase, beta, omega, :water_filling, tol_inner, 2000;
            Sigma_uncond=Sigma_uncond, Xi_zero=Xi_zero, warm_state=warm_ref[],
        )
        if r.converged
            warm_ref[] = (copy(r.Sigma_post), copy(r.Xi), nothing)
        end
        return r
    catch e
        if e isa ArgumentError && occursin("diverged", e.msg)
            return nothing
        end
        rethrow()
    end
end

function _rimw_solve_kblocks_common_omega(
    A_list::Vector{Matrix{TW}},
    B_scaled_list::Vector{Matrix{TW}},
    Q_scaled_list::Vector{Matrix{TW}},
    beta_list::Vector{TW},
    Obase_list::Vector{Matrix{TW}},
    Su_list::Vector{Union{Nothing,Matrix{TW}}},
    Xz_list::Vector{Union{Nothing,Matrix{TW}}},
    warm_refs::Vector{<:Ref},
    units::Symbol,
    scale_B::TW,
    target_cap::Union{Nothing,TW},
    fixed_omega_nat::Union{Nothing,TW},
    om_hint::TW,
    tol_inner::TW,
    brent_tol::TW;
    warm_bracket::Bool=false,
) where {TW<:AbstractFloat}
    K = length(A_list)

    if fixed_omega_nat !== nothing
        om_s = fixed_omega_nat * (scale_B^2)
        fps = Vector{Any}(undef, K)
        for k in 1:K
            rk = _ri_solve_fixed_omega(
                A_list[k], B_scaled_list[k], Q_scaled_list[k], Obase_list[k],
                beta_list[k], om_s, :water_filling, tol_inner, 2000;
                Sigma_uncond=Su_list[k], Xi_zero=Xz_list[k], warm_state=warm_refs[k][],
            )
            rk.converged && (warm_refs[k][] = (copy(rk.Sigma_post), copy(rk.Xi), nothing))
            fps[k] = rk
        end
        return (omega_scaled=om_s, fps=fps)
    end

    cap_t = target_cap::TW
    cache_fps = Ref{Any}(nothing)
    cache_om = Ref{TW}(TW(NaN))

    function eval_excess(om_s::TW)
        fps_try = Vector{Any}(undef, K)
        total_info = zero(TW)
        for k in 1:K
            rk = _rimw_try_fp(
                A_list[k], B_scaled_list[k], Q_scaled_list[k], Obase_list[k],
                beta_list[k], om_s, tol_inner;
                Sigma_uncond=Su_list[k], Xi_zero=Xz_list[k], warm_ref=warm_refs[k],
            )
            rk === nothing && return TW(NaN)
            fps_try[k] = rk
            total_info += _info_nats_to_units(rk.Inats, units)
        end
        cache_fps[] = fps_try
        cache_om[] = om_s
        return total_info - cap_t
    end

    om_lo, om_hi, f_lo, f_hi = _bracket_decreasing_root(
        eval_excess, om_hint;
        step_up=TW(1.6), step_down=TW(0.5), warm=warm_bracket,
        err_msg="Failed to bracket common shadow cost ω for total capacity = $cap_t $(units).",
    )
    if om_lo == om_hi
        return (omega_scaled=om_lo, fps=cache_fps[])
    end

    om_star, _, _ = _brent_root(
        eval_excess, om_lo, om_hi, f_lo, f_hi;
        tol=brent_tol * max(om_lo, TW(1e-12)), ftol=brent_tol, max_eval=60,
    )
    if abs(cache_om[] - om_star) > eps(TW) * max(one(TW), om_star)
        eval_excess(om_star)
    end
    return (omega_scaled=om_star, fps=cache_fps[])
end

# =============================================================================
# Core K-Block Multi-Shock Solver: solve(::MultiBlockRIProblem) & solve_mw_attention
# =============================================================================

"""
    solve(prob::MultiBlockRIProblem{T}; tol=1e-8, max_iter=200) -> MultiBlockRISolution{T}

Solve a ``K``-block (``K \\ge 2``), multi-shock [`MultiBlockRIProblem`](@ref)
for equilibrium water-filling capacity shares, common shadow cost ``\\omega``,
per-block converged [`SimsKalmanSolution`](@ref)s, and full multi-shock price
and output IRFs (`horizon × m_k`).

# Keyword Arguments
- `tol::Real=1e-8`: convergence tolerance for the outer capacity-allocation and GE price fixed point.
- `max_iter::Int=200`: maximum number of outer equilibrium iterations.
"""
function solve(
    prob::MultiBlockRIProblem{T};
    tol::Real=1e-8,
    max_iter::Int=200,
) where {T<:AbstractFloat}
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be finite and > 0, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))

    TW = T <: Union{Float16, Float32} ? Float64 : T
    K = length(prob.blocks)
    units = prob.units
    horizon = prob.horizon
    r_vec = TW[TW(r) for r in prob.strategic_complementarities]
    has_ge = any(>(zero(TW)), r_vec)

    ch = prob.channel
    cap_target = ch.capacity === nothing ? nothing : _info_nats_to_units(_info_cap_to_nats(TW(ch.capacity), ch.units), units)
    fixed_om_nat = ch.cost === nothing ? nothing : _info_cost_to_per_nat(TW(ch.cost), ch.units)

    blocks_w = [_promote_ri_problem(TW, b) for b in prob.blocks]
    b_scale_ref = maximum(norm(b.B) for b in blocks_w)
    b_scale_ref > zero(TW) || throw(ArgumentError("All blocks have zero shock matrices."))
    scale_B = one(TW) / b_scale_ref

    L_lag = has_ge ? max(horizon, 40) : horizon
    solve_tol = min(TW(tol) * TW(0.05), TW(1e-9))
    brent_tol = min(TW(tol) * TW(0.05), TW(1e-8))

    # Precompute per-block PE & augmented structures
    q_irfs = [_rimw_nominal_irf(b.A, b.B, b.H, L_lag) for b in blocks_w]
    static_pe = [_rimw_build_aug_static(b.A, b.B, L_lag, zero(TW)) for b in blocks_w]
    static_aug = [_rimw_build_aug_static(blocks_w[k].A, blocks_w[k].B, L_lag, r_vec[k]) for k in 1:K]

    A_pe_list = [b.A for b in blocks_w]
    B_pe_scaled = [b.B .* scale_B for b in blocks_w]
    Q_pe_scaled = [_symmetrize(B * B') for B in B_pe_scaled]
    beta_list = TW[b.beta for b in blocks_w]
    Obase_pe_list = [_symmetrize(b.H * b.M * b.H') for b in blocks_w]
    is_stable_list = Bool[maximum(abs, eigvals(b.A); init=zero(TW)) < one(TW) for b in blocks_w]
    for k in 1:K
        is_stable_list[k] || _ri_check_detectable(A_pe_list[k], B_pe_scaled[k], Obase_pe_list[k])
    end
    Su_pe_list = Union{Nothing,Matrix{TW}}[
        is_stable_list[k] ? _symmetrize(solve_lyapunov(A_pe_list[k], B_pe_scaled[k])) : nothing
        for k in 1:K
    ]
    Xz_pe_list = Union{Nothing,Matrix{TW}}[
        is_stable_list[k] ?
            _symmetrize(_dlyap(sqrt(beta_list[k]) * Matrix{TW}(A_pe_list[k]'), Obase_pe_list[k];
                               tol=TW(1e-13), warn_label="solve_mw_attention")) : nothing
        for k in 1:K
    ]
    warm_pe = [Ref{Any}(nothing) for _ in 1:K]

    # Smart shadow-cost hint from highest-variance non-GE block (or block K)
    hint_idx = findlast(k -> r_vec[k] == zero(TW), 1:K)
    hint_idx === nothing && (hint_idx = K)
    om_hint = if fixed_om_nat !== nothing
        fixed_om_nat * (scale_B^2)
    else
        cap_guess = clamp(cap_target * TW(0.8), TW(0.05), cap_target)
        bh = blocks_w[hint_idx]
        p_hint = RationalInattentionProblem(
            bh.A, B_pe_scaled[hint_idx], bh.H;
            M=bh.M, beta=bh.beta, capacity=cap_guess, units=units,
        )
        try
            solve_ri_kalman(p_hint; method=:water_filling, tol=TW(1e-7), max_iter=1000).omega
        catch
            one(TW)
        end
    end

    # Partial-equilibrium solve across all K blocks
    pe_res = _rimw_solve_kblocks_common_omega(
        A_pe_list, B_pe_scaled, Q_pe_scaled, beta_list, Obase_pe_list,
        Su_pe_list, Xz_pe_list, warm_pe,
        units, scale_B, cap_target, fixed_om_nat, om_hint, solve_tol, brent_tol,
    )
    om_cur = pe_res.omega_scaled
    k_cur = TW[_info_nats_to_units(pe_res.fps[k].Inats, units) for k in 1:K]

    p_cur = Vector{Matrix{TW}}(undef, K)
    y_cur = Vector{Matrix{TW}}(undef, K)
    for k in 1:K
        fpk = pe_res.fps[k]
        sig_k = _ri_extract_signals(
            fpk.Sigma_prior, fpk.Sigma_post, fpk.Omega_eff,
            om_cur, :water_filling, fpk.L_env,
        )
        p_cur[k] = _rimw_consensus_irf_mats(
            blocks_w[k].A, blocks_w[k].B, blocks_w[k].H, sig_k.K_gain, sig_k.Y_signal, L_lag,
        )
        y_cur[k] = q_irfs[k] .- p_cur[k]
    end

    converged = all(fp -> fp.converged, pe_res.fps)
    iters = 1

    warm_ge = [r_vec[k] > zero(TW) ? Ref{Any}(nothing) : warm_pe[k] for k in 1:K]
    ge_blocks = findall(>(zero(TW)), r_vec)

    if has_ge
        A_ge_list = [static_aug[k].A_aug for k in 1:K]
        B_ge_scaled = [static_aug[k].B_aug .* scale_B for k in 1:K]
        Q_ge_scaled = [_symmetrize(B * B') for B in B_ge_scaled]
        Su_ge_list = Union{Nothing,Matrix{TW}}[
            !is_stable_list[k] ? nothing :
            (r_vec[k] == zero(TW) ? Su_pe_list[k] :
             _symmetrize(solve_lyapunov(A_ge_list[k], B_ge_scaled[k])))
            for k in 1:K
        ]
        scale_q_ge = max(maximum(maximum(abs, q_irfs[k]) for k in ge_blocks), one(TW))

        p_hist = Vector{TW}[]
        p_resids = Vector{TW}[]
        prev_res_norm = TW(Inf)
        err_prev = TW(1.0)
        damp = TW(0.85)
        converged = false
        iters = 0

        for iter in 1:max_iter
            iters = iter
            tol_k = max(solve_tol, min(TW(1e-5), err_prev * TW(1e-3)))
            btol_k = max(brent_tol, min(TW(1e-5), err_prev * TW(1e-3)))

            H_aug_list = Vector{Matrix{TW}}(undef, K)
            Obase_ge_list = Vector{Matrix{TW}}(undef, K)
            Xz_ge_list = Vector{Union{Nothing,Matrix{TW}}}(undef, K)
            for k in 1:K
                if r_vec[k] > zero(TW)
                    bk = blocks_w[k]
                    H_aug_list[k] = _rimw_make_H_aug(
                        bk.H, size(bk.A, 1), size(bk.B, 2), static_aug[k], y_cur[k], r_vec[k], L_lag)
                    Obase_ge_list[k] = _symmetrize(H_aug_list[k] * bk.M * H_aug_list[k]')
                    is_stable_list[k] || _ri_check_detectable(A_ge_list[k], B_ge_scaled[k], Obase_ge_list[k])
                    Xz_ge_list[k] = is_stable_list[k] ?
                        _symmetrize(_dlyap(sqrt(beta_list[k]) * Matrix{TW}(A_ge_list[k]'), Obase_ge_list[k];
                                           tol=TW(1e-13), warn_label="solve_mw_attention")) : nothing
                else
                    H_aug_list[k] = blocks_w[k].H
                    Obase_ge_list[k] = Obase_pe_list[k]
                    Xz_ge_list[k] = Xz_pe_list[k]
                end
            end

            res_k = _rimw_solve_kblocks_common_omega(
                A_ge_list, B_ge_scaled, Q_ge_scaled, beta_list, Obase_ge_list,
                Su_ge_list, Xz_ge_list, warm_ge,
                units, scale_B, cap_target, fixed_om_nat, om_cur, tol_k, btol_k;
                warm_bracket=(iter > 1),
            )
            om_new = res_k.omega_scaled
            k_new = TW[_info_nats_to_units(res_k.fps[k].Inats, units) for k in 1:K]
            tot_k = max(sum(k_new), one(TW))

            p_new_ge = Dict{Int,Matrix{TW}}()
            err_p = zero(TW)
            for k in ge_blocks
                fpk = res_k.fps[k]
                sig_k = _ri_extract_signals(
                    fpk.Sigma_prior, fpk.Sigma_post, fpk.Omega_eff,
                    om_new, :water_filling, fpk.L_env,
                )
                pk_new = _rimw_consensus_irf_mats(
                    A_ge_list[k], static_aug[k].B_aug, H_aug_list[k],
                    sig_k.K_gain, sig_k.Y_signal, L_lag,
                )
                p_new_ge[k] = pk_new
                err_p = max(err_p, maximum(abs, pk_new .- p_cur[k]) / scale_q_ge)
            end
            err_k = maximum(abs, k_new .- k_cur) / tot_k
            err_cur = max(err_p, err_k)

            om_cur = om_new
            k_cur = k_new

            if err_cur < TW(tol) && tol_k <= solve_tol * TW(1.1)
                for k in ge_blocks
                    p_cur[k] = p_new_ge[k]
                    y_cur[k] = q_irfs[k] .- p_cur[k]
                end
                converged = all(fp -> fp.converged, res_k.fps)
                break
            end

            xk = reduce(vcat, [vec(p_cur[k]) for k in ge_blocks])
            gk = reduce(vcat, [vec(p_new_ge[k]) for k in ge_blocks])
            rk = gk .- xk
            rn = norm(rk)
            if isfinite(prev_res_norm) && rn > TW(2) * prev_res_norm && length(p_hist) >= 2
                empty!(p_hist)
                empty!(p_resids)
            end
            prev_res_norm = rn
            push!(p_hist, xk)
            push!(p_resids, rk)
            if length(p_hist) > 6
                popfirst!(p_hist)
                popfirst!(p_resids)
            end

            vec_next = if length(p_hist) >= 2
                aa = _anderson_accelerate(p_hist, p_resids, 5)
                all(isfinite, aa) ? aa : ((one(TW) - damp) .* xk .+ damp .* gk)
            else
                (one(TW) - damp) .* xk .+ damp .* gk
            end

            offset = 0
            for k in ge_blocks
                len_k = length(p_cur[k])
                p_cur[k] = reshape(vec_next[(offset + 1):(offset + len_k)], size(p_cur[k]))
                y_cur[k] = q_irfs[k] .- p_cur[k]
                offset += len_k
            end
            err_prev = err_cur
        end
    end

    # Recover unscaled omega and unscaled per-block SimsKalmanSolutions (zero shock truncation!)
    omega_true_nat = om_cur / (scale_B^2)
    final_tol = min(TW(tol) * TW(0.05), TW(1e-11))

    block_sols_out = Vector{SimsKalmanSolution{T}}(undef, K)
    price_irfs_out = Vector{Matrix{T}}(undef, K)
    output_irfs_out = Vector{Matrix{T}}(undef, K)
    block_caps_out = Vector{T}(undef, K)

    for k in 1:K
        bk = blocks_w[k]
        n_k, m_k = size(bk.B)
        H_fin = r_vec[k] > zero(TW) ?
            _rimw_make_H_aug(bk.H, n_k, m_k, static_aug[k], y_cur[k], r_vec[k], L_lag) : bk.H
        A_fin = static_aug[k].A_aug
        B_fin = static_aug[k].B_aug
        snames = static_aug[k].use_aug ?
            vcat(bk.state_names, ["w_lag$(l)_$(j)" for l in 1:L_lag for j in 1:m_k]) :
            bk.state_names

        # Store omega per nat in :nats or converted to prob.units cleanly
        om_in_units = units === :bits ? omega_true_nat * log(TW(2)) : omega_true_nat
        prob_k_out = RationalInattentionProblem(
            Matrix{T}(A_fin), Matrix{T}(B_fin), Matrix{T}(H_fin);
            M=Matrix{T}(bk.M), beta=T(bk.beta),
            omega=T(om_in_units), units=units,
            state_names=snames, action_names=bk.action_names, shock_names=bk.shock_names,
        )

        ws_k = warm_ge[k][] === nothing ? nothing :
            (warm_ge[k][][1] ./ (scale_B^2), warm_ge[k][][2], nothing)
        sol_k = _solve_ri_kalman_impl(
            TW, prob_k_out, :water_filling, max(final_tol, TW(10) * eps(TW)), 2000;
            warm_state=ws_k,
        )
        block_sols_out[k] = sol_k

        # Fix Bug 3: preserve ALL m_k shock columns (horizon × m_k) — zero [:, 1] slicing!
        p_mat_k = _rimw_consensus_irf_mats(
            A_fin, B_fin, H_fin,
            Matrix{TW}(sol_k.K_gain), Matrix{TW}(sol_k.Y_signal), horizon,
        )
        y_mat_k = q_irfs[k][1:horizon, :] .- p_mat_k
        price_irfs_out[k] = Matrix{T}(p_mat_k)
        output_irfs_out[k] = Matrix{T}(y_mat_k)
        block_caps_out[k] = units === :bits ? sol_k.capacity_bits : sol_k.capacity_nats
    end

    total_cap_out = sum(block_caps_out)
    return MultiBlockRISolution{T}(
        prob,
        copy(prob.block_names),
        block_caps_out,
        total_cap_out,
        T(omega_true_nat),
        copy(prob.strategic_complementarities),
        units,
        price_irfs_out,
        output_irfs_out,
        block_sols_out,
        converged,
        iters,
    )
end

"""
    solve_mw_attention(agg_block, idio_block;
                       capacity=nothing, omega=nothing, channel=nothing,
                       strategic_complementarity=0.85,
                       horizon=40, tol=1e-8, max_iter=200) -> MultiBlockRISolution
    solve_mw_attention(blocks::AbstractVector; kwargs...) -> MultiBlockRISolution

Solve the Maćkowiak & Wiederholt (2009, 2015) multi-block Rational Inattention
attention-allocation and general-equilibrium pricing problem for 2 or ``K \\ge 2``
multi-shock blocks.

# Keyword Arguments
- `capacity::Union{Nothing,Real}=nothing`: total shared Shannon capacity across blocks.
- `omega::Union{Nothing,Real}=nothing`: common marginal shadow cost of attention.
- `channel::Union{Nothing,Shannon}=nothing`: [`Shannon`](@ref) channel specifying shared capacity or cost.
- `units::Union{Nothing,Symbol}=nothing`: information units (`:bits` or `:nats`; accepted by the vector-of-blocks method).
- `strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85`: scalar or per-block strategic complementarity parameter(s) in `[0, 1)`.
- `horizon::Int=40`: impulse-response truncation horizon for GE price feedback.
- `tol::Real=1e-8`: outer equilibrium convergence tolerance.
- `max_iter::Int=200`: maximum number of outer equilibrium iterations.
"""
function solve_mw_attention(
    agg_block,
    idio_block;
    capacity::Union{Nothing,Real}=nothing,
    omega::Union{Nothing,Real}=nothing,
    channel::Union{Nothing,Shannon}=nothing,
    strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85,
    horizon::Int=40,
    tol::Real=1e-8,
    max_iter::Int=200,
)
    mb = MultiBlockRIProblem(
        [:agg => agg_block, :idio => idio_block];
        capacity=capacity, omega=omega, channel=channel,
        strategic_complementarity=strategic_complementarity,
        horizon=horizon,
    )
    return solve(mb; tol=tol, max_iter=max_iter)
end

function solve_mw_attention(
    blocks::AbstractVector;
    capacity::Union{Nothing,Real}=nothing,
    omega::Union{Nothing,Real}=nothing,
    channel::Union{Nothing,Shannon}=nothing,
    units::Union{Nothing,Symbol}=nothing,
    strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85,
    horizon::Int=40,
    tol::Real=1e-8,
    max_iter::Int=200,
)
    mb = MultiBlockRIProblem(
        blocks;
        capacity=capacity, omega=omega, channel=channel, units=units,
        strategic_complementarity=strategic_complementarity,
        horizon=horizon,
    )
    return solve(mb; tol=tol, max_iter=max_iter)
end

solve_mw_attention(prob::MultiBlockRIProblem; tol::Real=1e-8, max_iter::Int=200) =
    solve(prob; tol=tol, max_iter=max_iter)

# =============================================================================
# Display & Reporting
# =============================================================================

function Base.show(io::IO, r::MultiBlockRISolution{T}) where {T}
    K = length(r.block_names)
    u_lbl = string(r.units)
    rows = Any[
        ["Total capacity κ ($(u_lbl))", _fmt(r.total_kappa)]
    ]
    for k in 1:K
        sh = r.total_kappa > zero(T) ? T(100) * r.block_capacities[k] / r.total_kappa : zero(T)
        push!(rows, ["  Block :$(r.block_names[k]) ($(_fmt(sh; digits=1))%)", _fmt(r.block_capacities[k])])
    end
    peak_val, peak_idx = findmax(abs, r.real_output_irf)
    H = size(r.price_irfs[1], 1)
    push!(rows, ["Common shadow cost ω (/nat)", _fmt(r.omega)])
    push!(rows, ["Strategic complementarity r", join([_fmt(x; digits=2) for x in r.strategic_complementarities], ", ")])
    push!(rows, ["Peak |real output IRF|", "$(_fmt(peak_val)) (h = $(peak_idx - 1))"])
    push!(rows, ["Horizon", H > 0 ? "$H (h = 0..$(H - 1))" : "0"])
    push!(rows, ["Converged", "$(_yesno(r.converged)) ($(r.iterations) iters)"])
    push!(rows, ["Precision", string(T)])

    spec = Matrix{Any}(undef, length(rows), 2)
    for (i, row) in enumerate(rows)
        spec[i, 1] = row[1]
        spec[i, 2] = row[2]
    end
    _pretty_table(io, spec;
        title = "Maćkowiak–Wiederholt (2009) Multi-Block RI Equilibrium",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    return nothing
end

function report(io::IO, r::MultiBlockRISolution{T}) where {T}
    show(io, r)
    H = size(r.price_irfs[1], 1)
    hs = H > 0 ? _irf_horizons(H - 1) : Int[]
    tbl = Matrix{Any}(undef, length(hs), 4)
    for (row, h) in enumerate(hs)
        idx = h + 1
        tbl[row, 1] = h
        tbl[row, 2] = _fmt(r.agg_price_irf[idx])
        tbl[row, 3] = _fmt(r.real_output_irf[idx])
        tbl[row, 4] = _fmt(r.idio_price_irf[idx])
    end
    println(io)
    _pretty_table(io, tbl;
        title = "Equilibrium Impulse Responses (1-s.d. Shocks)",
        column_labels = ["Horizon h", "Agg. Price p_h", "Real Output y_h", "Idio. Price p_h^idio"],
        alignment = [:r, :r, :r, :r],
    )
    return nothing
end
report(r::MultiBlockRISolution) = report(stdout, r)
