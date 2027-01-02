# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Joint `(x_t, x̂_{t|t})` state-space, canonical ABCD, IRF, FEVD, and stochastic
simulation for Pillar 8 Rational Inattention solutions:
- [`SimsKalmanSolution`](@ref)
- [`MultiBlockRISolution`](@ref)
- [`DynamicRISolution`](@ref) (`simulate`)
"""

# =============================================================================
# Internal Joint State-Space Assembly (_riss_*)
# =============================================================================

function _riss_joint_matrices(sol::SimsKalmanSolution{T}) where {T<:AbstractFloat}
    TW = T <: Union{Float16, Float32} ? Float64 : T
    prob = sol.problem
    n = size(prob.A, 1)
    m = size(prob.B, 2)
    d = size(prob.H, 2)
    r_s = sol.signal_rank

    A = Matrix{TW}(prob.A)
    B = Matrix{TW}(prob.B)
    F = Matrix{TW}(sol.F_policy)
    Bu = prob.B_u === nothing ? zeros(TW, n, d) : Matrix{TW}(prob.B_u)
    BuF = Bu * F

    Y = Matrix{TW}(sol.Y_signal)
    K = Matrix{TW}(sol.K_gain)

    KYt = r_s == 0 ? zeros(TW, n, n) : K * Y'
    IKYt = Matrix{TW}(I, n, n) - KYt

    Sigma_psi_half = if r_s == 0
        zeros(TW, 0, 0)
    elseif all(iszero, sol.Sigma_psi)
        zeros(TW, r_s, r_s)
    else
        Spsi = _symmetrize(Matrix{TW}(sol.Sigma_psi))
        Matrix{TW}(safe_cholesky(Spsi; silent=true))
    end
    K_psi_half = r_s == 0 ? zeros(TW, n, 0) : K * Sigma_psi_half

    T_joint = [
        A         BuF;
        KYt * A   IKYt * A + BuF
    ]
    R_joint = [
        B         zeros(TW, n, r_s);
        KYt * B   K_psi_half
    ]

    state_names = vcat(prob.state_names, [nm * "_hat" for nm in prob.state_names])
    fund_names = ["Fundamental: " * nm for nm in prob.shock_names]
    noise_names = ["RI Noise: s$(j)" for j in 1:r_s]
    shock_names = vcat(fund_names, noise_names)

    return (
        T_joint = Matrix{T}(T_joint),
        R_joint = Matrix{T}(R_joint),
        F = Matrix{T}(F),
        Sigma_psi_half = Matrix{T}(Sigma_psi_half),
        state_names = state_names,
        shock_names = shock_names,
        n = n,
        m = m,
        d = d,
        r_s = r_s,
    )
end

function _riss_obs_matrix(sol::SimsKalmanSolution{T}, observables::Symbol) where {T<:AbstractFloat}
    observables in (:actions, :actions_and_states, :all) || throw(ArgumentError(
        "observables must be :actions, :actions_and_states, or :all, got :$observables"))

    prob = sol.problem
    n = size(prob.A, 1)
    d = size(prob.H, 2)
    F = Matrix{T}(sol.F_policy)
    In = Matrix{T}(I, n, n)
    Znn = zeros(T, n, n)
    Zdn = zeros(T, d, n)

    if observables === :actions
        Z_obs = hcat(Zdn, F)
        obs_names = copy(prob.action_names)
    elseif observables === :actions_and_states
        Z_obs = [In Znn; Zdn F]
        obs_names = vcat(prob.state_names, prob.action_names)
    else
        Z_obs = [In Znn; Znn In; Zdn F]
        obs_names = vcat(prob.state_names, [nm * "_hat" for nm in prob.state_names], prob.action_names)
    end
    return (Z = Matrix{T}(Z_obs), obs_names = obs_names)
end

function _riss_multiblock_matrices(r::MultiBlockRISolution{T}, observables::Symbol) where {T<:AbstractFloat}
    K = length(r.block_solutions)
    jms = [_riss_joint_matrices(s) for s in r.block_solutions]
    obss = [_riss_obs_matrix(s, observables) for s in r.block_solutions]

    n_tot = sum(size(j.T_joint, 1) for j in jms)
    s_tot = sum(size(j.R_joint, 2) for j in jms)
    k_tot = sum(size(o.Z, 1) for o in obss)

    T_big = zeros(T, n_tot, n_tot)
    R_big = zeros(T, n_tot, s_tot)
    Z_big = zeros(T, k_tot, n_tot)

    state_names = String[]
    shock_names = String[]
    obs_names = String[]

    r_off = 0
    s_off = 0
    z_off = 0
    for k in 1:K
        bn = string(r.block_names[k])
        jm = jms[k]
        ob = obss[k]
        nj = size(jm.T_joint, 1)
        ns = size(jm.R_joint, 2)
        nz = size(ob.Z, 1)

        T_big[(r_off + 1):(r_off + nj), (r_off + 1):(r_off + nj)] .= jm.T_joint
        R_big[(r_off + 1):(r_off + nj), (s_off + 1):(s_off + ns)] .= jm.R_joint
        Z_big[(z_off + 1):(z_off + nz), (r_off + 1):(r_off + nj)] .= ob.Z

        append!(state_names, ["$(bn):$(nm)" for nm in jm.state_names])
        append!(shock_names, ["$(bn):$(nm)" for nm in jm.shock_names])
        append!(obs_names, ["$(bn):$(nm)" for nm in ob.obs_names])

        r_off += nj
        s_off += ns
        z_off += nz
    end
    return (T_joint=T_big, R_joint=R_big, Z=Z_big,
            state_names=state_names, shock_names=shock_names, obs_names=obs_names)
end

function _riss_build_ssm(
    ::Type{T},
    T_joint::Matrix{T},
    R_joint::Matrix{T},
    Z_obs::Matrix{T},
    init_mode::Union{Nothing,Symbol},
    kappa::Real,
) where {T<:AbstractFloat}
    k = size(Z_obs, 1)
    n_joint = size(T_joint, 1)
    n_shocks = size(R_joint, 2)
    H_obs = zeros(T, k, k)
    Q_shocks = Matrix{T}(I, n_shocks, n_shocks)

    if init_mode === nothing
        rho = maximum(abs, eigvals(Matrix{Float64}(T_joint)); init=0.0)
        if rho < 1.0 - 1e-6
            if T <: Union{Float16, Float32}
                RQR_64 = Matrix{Float64}(R_joint) * Matrix{Float64}(R_joint)'
                P1_64 = _dlyap(Matrix{Float64}(T_joint), _symmetrize(RQR_64);
                               warn_label="to_state_space")
                P1_sym = Matrix{T}(_symmetrize(P1_64))
                return StateSpaceModel(Z_obs, H_obs, T_joint, Q_shocks;
                    R=R_joint, a1=zeros(T, n_joint), P1=P1_sym)
            else
                return StateSpaceModel(Z_obs, H_obs, T_joint, Q_shocks;
                    R=R_joint, init_mode=:stationary)
            end
        else
            return StateSpaceModel(Z_obs, H_obs, T_joint, Q_shocks;
                R=R_joint, init_mode=:kappa, kappa=kappa)
        end
    else
        return StateSpaceModel(Z_obs, H_obs, T_joint, Q_shocks;
            R=R_joint, init_mode=init_mode, kappa=kappa)
    end
end

# =============================================================================
# Public API: to_state_space & to_abcd
# =============================================================================

"""
    to_state_space(sol::SimsKalmanSolution{T}; observables=:all, init_mode=nothing, kappa=1e6) -> StateSpaceModel{T}
    to_state_space(r::MultiBlockRISolution{T}; observables=:all, init_mode=nothing, kappa=1e6) -> StateSpaceModel{T}

Construct a linear-Gaussian [`StateSpaceModel`](@ref) over the joint
``(x_t, \\hat{x}_{t|t})`` state-and-belief vector driven by orthogonal
fundamental and RI processing-noise shocks.

# Keyword Arguments
- `observables::Symbol=:all`: observable selection mode (`:all`, `:actions`, `:states`, or `:beliefs`).
- `init_mode::Union{Nothing,Symbol}=nothing`: state initialization mode forwarded to [`StateSpaceModel`](@ref) (`nothing` auto-selects stationary vs diffuse initialization).
- `kappa::Real=1e6`: diffuse prior variance multiplier used when nonstationary modes require diffuse initialization.
- `state_trunc::Int`: finite moving-average state-space truncation horizon for [`StickyInfoSolution`](@ref) dispatches.
"""
function to_state_space(
    sol::SimsKalmanSolution{T};
    observables::Symbol=:all,
    init_mode::Union{Nothing,Symbol}=nothing,
    kappa::Real=1e6,
) where {T<:AbstractFloat}
    jm = _riss_joint_matrices(sol)
    obs = _riss_obs_matrix(sol, observables)
    return _riss_build_ssm(T, jm.T_joint, jm.R_joint, obs.Z, init_mode, kappa)
end

function to_state_space(
    r::MultiBlockRISolution{T};
    observables::Symbol=:all,
    init_mode::Union{Nothing,Symbol}=nothing,
    kappa::Real=1e6,
) where {T<:AbstractFloat}
    mb = _riss_multiblock_matrices(r, observables)
    return _riss_build_ssm(T, mb.T_joint, mb.R_joint, mb.Z, init_mode, kappa)
end

"""
    to_abcd(sol::SimsKalmanSolution{T}; observables=:actions) -> ABCDSystem{T}
    to_abcd(r::MultiBlockRISolution{T}; observables=:actions) -> ABCDSystem{T}

Convert a steady-state or multi-block Rational Inattention solution into a
canonical [`ABCDSystem`](@ref).
"""
function to_abcd(
    sol::SimsKalmanSolution{T};
    observables::Symbol=:actions,
) where {T<:AbstractFloat}
    jm = _riss_joint_matrices(sol)
    obs = _riss_obs_matrix(sol, observables)
    return ABCDSystem{T}(
        jm.T_joint, jm.R_joint,
        Matrix{T}(obs.Z * jm.T_joint),
        Matrix{T}(obs.Z * jm.R_joint);
        state_names=jm.state_names,
        obs_names=obs.obs_names,
        shock_names=jm.shock_names,
    )
end

function to_abcd(
    r::MultiBlockRISolution{T};
    observables::Symbol=:actions,
) where {T<:AbstractFloat}
    mb = _riss_multiblock_matrices(r, observables)
    return ABCDSystem{T}(
        mb.T_joint, mb.R_joint,
        Matrix{T}(mb.Z * mb.T_joint),
        Matrix{T}(mb.Z * mb.R_joint);
        state_names=mb.state_names,
        obs_names=mb.obs_names,
        shock_names=mb.shock_names,
    )
end

# =============================================================================
# Public API: irf & fevd
# =============================================================================

"""
    irf(sol::SimsKalmanSolution{T}, H::Int=20; observables=:all, ci_method=:none) -> ImpulseResponse{T}
    irf(r::MultiBlockRISolution{T}, H::Int=size(r.price_irfs[1], 1); observables=:all, ci_method=:none) -> ImpulseResponse{T}

Compute analytical impulse response functions from the joint `(x_t, x̂_{t|t})`
state-space representation of a steady-state or multi-block RI solution.

# Keyword Arguments
- `observables::Symbol=:all`: observable selection mode passed to [`to_abcd`](@ref).
- `ci_method::Symbol=:none`: confidence interval option (only `:none` is supported for deterministic RI IRFs; other values throw `ArgumentError`).
"""
function irf(
    sol::SimsKalmanSolution{T},
    H::Int=20;
    observables::Symbol=:all,
    ci_method::Symbol=:none,
) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("Horizon H must be >= 1, got $H"))
    validate_option(ci_method, "ci_method", (:none,))
    sys = to_abcd(sol; observables=observables)
    return irf(sys, H; ci_method=ci_method)
end

function irf(
    r::MultiBlockRISolution{T},
    H::Int=size(r.price_irfs[1], 1);
    observables::Symbol=:all,
    ci_method::Symbol=:none,
) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("Horizon H must be >= 1, got $H"))
    validate_option(ci_method, "ci_method", (:none,))
    sys = to_abcd(r; observables=observables)
    return irf(sys, H; ci_method=ci_method)
end

"""
    fevd(sol::SimsKalmanSolution{T}, H::Int=20; observables=:actions) -> FEVD{T}
    fevd(r::MultiBlockRISolution{T}, H::Int=size(r.price_irfs[1], 1); observables=:actions) -> FEVD{T}

Compute the analytical forecast error variance decomposition partitioning
variance between fundamental shocks and endogenous RI processing noise.

# Keyword Arguments
- `observables::Symbol=:actions`: observable selection mode passed to [`irf`](@ref).
"""
function fevd(
    sol::SimsKalmanSolution{T},
    H::Int=20;
    observables::Symbol=:actions,
) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("Horizon H must be >= 1, got $H"))
    ir = irf(sol, H; observables=observables)
    decomp, props = _fevd_accumulate(ir)
    return FEVD{T}(decomp, props, ir.variables, ir.shocks)
end

function fevd(
    r::MultiBlockRISolution{T},
    H::Int=size(r.price_irfs[1], 1);
    observables::Symbol=:actions,
) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("Horizon H must be >= 1, got $H"))
    ir = irf(r, H; observables=observables)
    decomp, props = _fevd_accumulate(ir)
    return FEVD{T}(decomp, props, ir.variables, ir.shocks)
end

# =============================================================================
# Public API: simulate (Steady-State, Multi-Block & Dynamic Transition RI)
# =============================================================================

"""
    simulate(sol::SimsKalmanSolution{T}, T_sim::Int;
             burn=100, x0=nothing, xhat0=nothing,
             rng=Random.default_rng(), seed=nothing) -> NamedTuple

Simulate `T_sim` periods of `(states, beliefs, signals, actions, fundamental_shocks, ri_noise)`
from a steady-state [`SimsKalmanSolution`](@ref).

# Keyword Arguments
- `burn::Int=100`: number of initial burn-in periods discarded before recording `T_sim` periods.
- `x0::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional length-`n` initial fundamental state vector (`nothing` starts at zeros).
- `xhat0::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional length-`n` initial posterior belief vector (`nothing` starts at zeros).
- `rng::AbstractRNG=Random.default_rng()`: random number generator for fundamental and RI noise draws.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed for reproducible simulation.
"""
function simulate(
    sol::SimsKalmanSolution{T},
    T_sim::Int;
    burn::Int=100,
    x0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    xhat0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
) where {T<:AbstractFloat}
    T_sim >= 1 || throw(ArgumentError("T_sim must be >= 1, got $T_sim"))
    burn >= 0 || throw(ArgumentError("burn must be >= 0, got $burn"))

    prob = sol.problem
    n = size(prob.A, 1)
    m = size(prob.B, 2)
    d = size(prob.H, 2)
    r_s = sol.signal_rank

    if x0 !== nothing
        length(x0) == n || throw(ArgumentError("x0 must have length n = $n, got $(length(x0))"))
        all(isfinite, x0) || throw(ArgumentError("x0 contains non-finite values"))
    end
    if xhat0 !== nothing
        length(xhat0) == n || throw(ArgumentError("xhat0 must have length n = $n, got $(length(xhat0))"))
        all(isfinite, xhat0) || throw(ArgumentError("xhat0 contains non-finite values"))
    end

    rng_use = _resolve_repro_rng(rng, seed)
    TW = T <: Union{Float16, Float32} ? Float64 : T

    A = Matrix{TW}(prob.A)
    B = Matrix{TW}(prob.B)
    F = Matrix{TW}(sol.F_policy)
    Bu = prob.B_u === nothing ? zeros(TW, n, d) : Matrix{TW}(prob.B_u)
    Y = Matrix{TW}(sol.Y_signal)
    K = Matrix{TW}(sol.K_gain)
    Spsi_half = if r_s == 0
        zeros(TW, 0, 0)
    elseif all(iszero, sol.Sigma_psi)
        zeros(TW, r_s, r_s)
    else
        Matrix{TW}(safe_cholesky(_symmetrize(Matrix{TW}(sol.Sigma_psi)); silent=true))
    end

    total_T = burn + T_sim
    W_all = randn(rng_use, TW, total_T, m)
    Psi_std_all = r_s == 0 ? zeros(TW, total_T, 0) : randn(rng_use, TW, total_T, r_s)

    x = x0 === nothing ? zeros(TW, n) : Vector{TW}(x0)
    xhat = xhat0 === nothing ? zeros(TW, n) : Vector{TW}(xhat0)
    u_prev = F * xhat

    states = Matrix{TW}(undef, T_sim, n)
    beliefs = Matrix{TW}(undef, T_sim, n)
    signals = Matrix{TW}(undef, T_sim, r_s)
    actions = Matrix{TW}(undef, T_sim, d)
    fundamental_shocks = Matrix{TW}(undef, T_sim, m)
    ri_noise = Matrix{TW}(undef, T_sim, r_s)

    Yt = Y'
    for t in 1:total_T
        w_t = Vector{TW}(@view W_all[t, :])
        psi_t = r_s == 0 ? zeros(TW, 0) : Spsi_half * @view(Psi_std_all[t, :])

        x = A * x + Bu * u_prev + B * w_t
        xhat_prior = A * xhat + Bu * u_prev
        s_t = r_s == 0 ? zeros(TW, 0) : Yt * x + psi_t
        xhat = r_s == 0 ? xhat_prior : xhat_prior + K * (s_t - Yt * xhat_prior)
        u_t = F * xhat
        u_prev = u_t

        if t > burn
            idx = t - burn
            states[idx, :] .= x
            beliefs[idx, :] .= xhat
            signals[idx, :] .= s_t
            actions[idx, :] .= u_t
            fundamental_shocks[idx, :] .= w_t
            ri_noise[idx, :] .= psi_t
        end
    end

    return (
        states = Matrix{T}(states),
        beliefs = Matrix{T}(beliefs),
        signals = Matrix{T}(signals),
        actions = Matrix{T}(actions),
        fundamental_shocks = Matrix{T}(fundamental_shocks),
        ri_noise = Matrix{T}(ri_noise),
    )
end

"""
    simulate(r::MultiBlockRISolution{T}, T_sim::Int;
             burn=100, rng=Random.default_rng(), seed=nothing) -> NamedTuple

Simulate `T_sim` periods across all ``K`` independent blocks of a
[`MultiBlockRISolution`](@ref), returning horizontally stacked
`(states, beliefs, signals, actions, fundamental_shocks, ri_noise)` plus
per-block results in `blocks::Dict{Symbol,NamedTuple}`.

# Keyword Arguments
- `burn::Int=100`: number of initial burn-in periods discarded per block.
- `rng::AbstractRNG=Random.default_rng()`: random number generator used to seed per-block simulations.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed for reproducible simulation.
"""
function simulate(
    r::MultiBlockRISolution{T},
    T_sim::Int;
    burn::Int=100,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
) where {T<:AbstractFloat}
    T_sim >= 1 || throw(ArgumentError("T_sim must be >= 1, got $T_sim"))
    burn >= 0 || throw(ArgumentError("burn must be >= 0, got $burn"))

    rng_use = _resolve_repro_rng(rng, seed)
    K = length(r.block_solutions)
    block_seeds = rand(rng_use, UInt64, K)
    sims = [simulate(r.block_solutions[k], T_sim; burn=burn, rng=Xoshiro(block_seeds[k])) for k in 1:K]
    bdict = Dict{Symbol,NamedTuple}(r.block_names[k] => sims[k] for k in 1:K)

    return (
        states = reduce(hcat, [s.states for s in sims]),
        beliefs = reduce(hcat, [s.beliefs for s in sims]),
        signals = reduce(hcat, [s.signals for s in sims]),
        actions = reduce(hcat, [s.actions for s in sims]),
        fundamental_shocks = reduce(hcat, [s.fundamental_shocks for s in sims]),
        ri_noise = reduce(hcat, [s.ri_noise for s in sims]),
        blocks = bdict,
    )
end

"""
    simulate(sol::DynamicRISolution{T};
             x0=nothing, xhat0=nothing,
             rng=Random.default_rng(), seed=nothing) -> NamedTuple

Simulate a realization of states, posterior beliefs, time-varying endogenous
signals, optimal actions, fundamental shocks, and RI processing noise along an
Afrouzi–Yang (2021) [`DynamicRISolution`](@ref) transition path (`t = 1:sol.T_path`).

# Keyword Arguments
- `x0::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional length-`n` initial fundamental state vector.
- `xhat0::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional length-`n` initial posterior belief vector.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for shock and signal-noise simulation.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed for reproducible simulation.
"""
function simulate(
    sol::DynamicRISolution{T};
    x0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    xhat0::Union{Nothing,AbstractVector{<:Real}}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
) where {T<:AbstractFloat}
    prob = sol.problem
    Tp = sol.T_path
    TW = T <: Union{Float16, Float32} ? Float64 : T
    lqg = _ri_effective_lqg(TW, prob)
    A = lqg.A
    B = lqg.B
    F = lqg.F_policy
    n, m = size(B)
    d = size(F, 1)
    Bu = lqg.B_u === nothing ? zeros(TW, n, d) : lqg.B_u

    if x0 !== nothing
        length(x0) == n || throw(ArgumentError("x0 must have length n = $n, got $(length(x0))"))
        all(isfinite, x0) || throw(ArgumentError("x0 contains non-finite values"))
    end
    if xhat0 !== nothing
        length(xhat0) == n || throw(ArgumentError("xhat0 must have length n = $n, got $(length(xhat0))"))
        all(isfinite, xhat0) || throw(ArgumentError("xhat0 contains non-finite values"))
    end

    rng_use = _resolve_repro_rng(rng, seed)
    W_all = randn(rng_use, TW, Tp, m)

    x = x0 === nothing ? zeros(TW, n) : Vector{TW}(x0)
    xhat = xhat0 === nothing ? zeros(TW, n) : Vector{TW}(xhat0)
    u_prev = F * xhat

    states = Matrix{TW}(undef, Tp, n)
    beliefs = Matrix{TW}(undef, Tp, n)
    actions = Matrix{TW}(undef, Tp, d)
    fundamental_shocks = Matrix{TW}(undef, Tp, m)
    signals = Vector{Vector{T}}(undef, Tp)
    ri_noise = Vector{Vector{T}}(undef, Tp)

    for t in 1:Tp
        w_t = Vector{TW}(@view W_all[t, :])
        r_t = sol.signal_rank_path[t]

        x = A * x + Bu * u_prev + B * w_t
        xhat_prior = A * xhat + Bu * u_prev

        if r_t == 0
            s_t = zeros(TW, 0)
            psi_t = zeros(TW, 0)
            xhat = xhat_prior
        else
            Yt = Matrix{TW}(sol.Y_path[t])
            Kt = Matrix{TW}(sol.K_path[t])
            Spsi_t = Matrix{TW}(sol.Sigma_psi_path[t])
            Spsi_half = all(iszero, Spsi_t) ? zeros(TW, r_t, r_t) :
                        Matrix{TW}(safe_cholesky(_symmetrize(Spsi_t); silent=true))
            psi_t = Spsi_half * randn(rng_use, TW, r_t)
            s_t = Yt' * x + psi_t
            xhat = xhat_prior + Kt * (s_t - Yt' * xhat_prior)
        end

        u_t = F * xhat
        u_prev = u_t

        states[t, :] .= x
        beliefs[t, :] .= xhat
        actions[t, :] .= u_t
        fundamental_shocks[t, :] .= w_t
        signals[t] = Vector{T}(s_t)
        ri_noise[t] = Vector{T}(psi_t)
    end

    return (
        states = Matrix{T}(states),
        beliefs = Matrix{T}(beliefs),
        signals = signals,
        actions = Matrix{T}(actions),
        fundamental_shocks = Matrix{T}(fundamental_shocks),
        ri_noise = ri_noise,
    )
end
