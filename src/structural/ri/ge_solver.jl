# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
General-Equilibrium Rational Inattention (`GERISolution`) and Exogenous
Dispersed-Information (`DispersedInfo`, `DispersedInfoSolution`) solvers
coupling forward-looking QZ FIRE blocks with multi-block water-filling
(`Shannon`) and Kalman-filtered higher-order belief dynamics (`NoisyChannel`)
(`V2X-05`, #1030).

# References
- Afrouzi, H., & Yang, C. (2021). Dynamic rational inattention and the Phillips
  curve. Working Paper.
- Lorenzoni, G. (2009). A theory of demand shocks. *American Economic Review*,
  99(5), 2050–2084.
- Maćkowiak, B., & Wiederholt, M. (2015). Business cycle dynamics under
  rational inattention. *Review of Economic Studies*, 82(4), 1502–1532.
- Miao, J., Wu, J., & Young, E. R. (2022). Multivariate rational inattention.
  *Econometrica*, 90(2), 907–945.
- Nimark, K. P. (2008). Dynamic pricing and imperfect common knowledge.
  *Journal of Monetary Economics*, 55(2), 365–382.
- Woodford, M. (2003). Imperfect common knowledge and the effects of monetary
  policy. In *Knowledge, Information, and Expectations in Modern Macroeconomics*,
  25–58.
"""

# =============================================================================
# DispersedInfo Solver Struct & Solution Containers
# =============================================================================

"""
    DispersedInfo(; ma_trunc=40, tol=1e-9, max_iter=200,
                    anderson_m=5, fire_method=:gensys) <: AbstractSolver

Solver configuration for exogenous dispersed-information higher-order-belief
models (`NoisyChannel`) in general equilibrium (Woodford 2003; Lorenzoni 2009;
Nimark 2008).

# Fields
- `ma_trunc::Int`: moving-average horizon ``L`` for the outer equilibrium belief fixed point (default `40`).
- `tol::Float64`: sup-norm convergence tolerance on equilibrium MA coefficients (default `1e-9`).
- `max_iter::Int`: maximum outer fixed-point iterations (default `200`).
- `anderson_m::Int`: Anderson acceleration history depth (default `5`).
- `fire_method::Symbol`: full-information QZ solver (`:gensys` or `:klein`, default `:gensys`).

# See Also
[`DispersedInfoSolution`](@ref), [`NoisyChannel`](@ref), [`RationalInattention`](@ref)
"""
struct DispersedInfo <: AbstractSolver
    ma_trunc::Int
    tol::Float64
    max_iter::Int
    anderson_m::Int
    fire_method::Symbol

    function DispersedInfo(;
        ma_trunc::Int=40,
        tol::Real=1e-9,
        max_iter::Int=200,
        anderson_m::Int=5,
        fire_method::Symbol=:gensys,
    )
        ma_trunc >= 8 || throw(ArgumentError("DispersedInfo: `ma_trunc` must be >= 8, got $ma_trunc."))
        tol > 0 || throw(ArgumentError("DispersedInfo: `tol` must be > 0."))
        max_iter >= 1 || throw(ArgumentError("DispersedInfo: `max_iter` must be >= 1."))
        anderson_m >= 0 || throw(ArgumentError("DispersedInfo: `anderson_m` must be >= 0."))
        fire_method in (:gensys, :klein) || throw(ArgumentError(
            "DispersedInfo: `fire_method` must be :gensys or :klein, got :$fire_method."))
        return new(ma_trunc, Float64(tol), max_iter, anderson_m, fire_method)
    end
end

"""
    GERISolution{T<:AbstractFloat} <: AbstractStructuralSolution

General-equilibrium Rational Inattention solution coupling forward-looking FIRE
blocks (solved via QZ) with endogenous `Shannon` attention allocation (single-
or multi-block shared-capacity water-filling) across fundamental and optional
common-noise shocks.

# Fields
- `economy::Any`: parent [`Economy`](@ref).
- `steady_state::Vector{T}`: full solver-scale steady state.
- `original_steady_state::Vector{T}`: user-declared steady state values.
- `orig_indices::Vector{Int}`: indices of user-declared original endogenous variables.
- `T_joint::Matrix{T}`: joint state-transition matrix.
- `R_joint::Matrix{T}`: joint shock impact matrix (fundamental shocks, followed by common RI noise shocks if any).
- `C_obs::Matrix{T}`: full-endogenous observation selector (`n_full × n_state`).
- `D_obs::Matrix{T}`: full-endogenous contemporaneous shock impact (`n_full × n_tot_shocks`).
- `thetas::Vector{Matrix{T}}`: equilibrium fundamental MA(`L`) matrices (`n_full × n_fund_shocks`).
- `channel_solutions::Dict{Symbol,Any}`: per-channel solved `SimsKalmanSolution` or named block-capacity breakdowns.
- `block_capacities::Dict{Symbol,T}`: allocated capacity (in bits) per attention block.
- `total_capacity_bits::T`: total mutual information used across blocks (in bits).
- `total_capacity_nats::T`: total mutual information used across blocks (in nats).
- `omega_per_nat::T`: equilibrium marginal shadow cost of attention (per nat).
- `converged::Bool`: outer fixed-point convergence flag.
- `iterations::Int`: outer iterations performed.
- `residual_norm::T`: final sup-norm fixed-point residual.
- `eu::Vector{Int}`: underlying QZ determinacy flags `[existence, uniqueness]`.
- `varnames::Vector{String}`: user-declared variable names.
- `state_names::Vector{String}`: joint state names.
- `shock_names::Vector{String}`: joint shock names.
- `full_endog::Vector{Symbol}`: all compiled endogenous symbols aligned with rows of `C_obs`.

# See Also
[`RationalInattention`](@ref), [`DispersedInfoSolution`](@ref),
[`to_state_space`](@ref), [`to_abcd`](@ref), [`implied_cg_slope`](@ref)
"""
struct GERISolution{T<:AbstractFloat} <: AbstractStructuralSolution
    economy::Any
    steady_state::Vector{T}
    original_steady_state::Vector{T}
    orig_indices::Vector{Int}
    T_joint::Matrix{T}
    R_joint::Matrix{T}
    C_obs::Matrix{T}
    D_obs::Matrix{T}
    thetas::Vector{Matrix{T}}
    channel_solutions::Dict{Symbol,Any}
    block_capacities::Dict{Symbol,T}
    total_capacity_bits::T
    total_capacity_nats::T
    omega_per_nat::T
    converged::Bool
    iterations::Int
    residual_norm::T
    eu::Vector{Int}
    varnames::Vector{String}
    state_names::Vector{String}
    shock_names::Vector{String}
    full_endog::Vector{Symbol}
end

"""
    DispersedInfoSolution{T<:AbstractFloat} <: AbstractStructuralSolution

General-equilibrium exogenous dispersed-information (`NoisyChannel`) solution
with higher-order belief dynamics (Woodford 2003; Lorenzoni 2009; Nimark 2008).

# Fields
- `economy::Any`: parent [`Economy`](@ref).
- `steady_state::Vector{T}`: full solver-scale steady state.
- `original_steady_state::Vector{T}`: user-declared steady state values.
- `orig_indices::Vector{Int}`: indices of user-declared original endogenous variables.
- `T_joint::Matrix{T}`: joint state-transition matrix.
- `R_joint::Matrix{T}`: joint shock impact matrix.
- `C_obs::Matrix{T}`: full-endogenous observation selector (`n_full × n_state`).
- `D_obs::Matrix{T}`: full-endogenous contemporaneous shock impact (`n_full × n_tot_shocks`).
- `thetas::Vector{Matrix{T}}`: equilibrium fundamental MA(`L`) matrices.
- `kalman_gains::Dict{Symbol,Matrix{T}}`: per-channel steady-state Kalman gain matrices.
- `converged::Bool`: outer fixed-point convergence flag.
- `iterations::Int`: outer iterations performed.
- `residual_norm::T`: final sup-norm fixed-point residual.
- `eu::Vector{Int}`: underlying QZ determinacy flags `[existence, uniqueness]`.
- `varnames::Vector{String}`: user-declared variable names.
- `state_names::Vector{String}`: joint state names.
- `shock_names::Vector{String}`: joint shock names.
- `full_endog::Vector{Symbol}`: all compiled endogenous symbols aligned with rows of `C_obs`.

# See Also
[`DispersedInfo`](@ref), [`NoisyChannel`](@ref), [`GERISolution`](@ref),
[`to_state_space`](@ref), [`to_abcd`](@ref), [`implied_cg_slope`](@ref)
"""
struct DispersedInfoSolution{T<:AbstractFloat} <: AbstractStructuralSolution
    economy::Any
    steady_state::Vector{T}
    original_steady_state::Vector{T}
    orig_indices::Vector{Int}
    T_joint::Matrix{T}
    R_joint::Matrix{T}
    C_obs::Matrix{T}
    D_obs::Matrix{T}
    thetas::Vector{Matrix{T}}
    kalman_gains::Dict{Symbol,Matrix{T}}
    converged::Bool
    iterations::Int
    residual_norm::T
    eu::Vector{Int}
    varnames::Vector{String}
    state_names::Vector{String}
    shock_names::Vector{String}
    full_endog::Vector{Symbol}
end

const _GEInfoSolution{T} = Union{GERISolution{T},DispersedInfoSolution{T}}

is_determined(sol::_GEInfoSolution) = sol.eu[1] == 1 && sol.eu[2] == 1
nvars(sol::_GEInfoSolution) = length(sol.orig_indices)
nshocks(sol::_GEInfoSolution) = length(sol.shock_names)

function Base.show(io::IO, sol::GERISolution{T}) where {T}
    print(io, "GERISolution{$T}(n_vars=", nvars(sol),
          ", n_shocks=", nshocks(sol),
          ", κ=", round(sol.total_capacity_bits; digits=3), " bits",
          ", ω=", round(sol.omega_per_nat; sigdigits=3),
          ", converged=", sol.converged, ")")
end

function Base.show(io::IO, sol::DispersedInfoSolution{T}) where {T}
    print(io, "DispersedInfoSolution{$T}(n_vars=", nvars(sol),
          ", n_shocks=", nshocks(sol),
          ", channels=", length(sol.kalman_gains),
          ", converged=", sol.converged, ")")
end

"""
    report(io::IO, sol::GERISolution; digits=4)
    report(sol::GERISolution; digits=4)

Print a formatted summary of a general-equilibrium Rational Inattention
[`GERISolution`](@ref), including attention allocation across blocks, shadow
cost, and fixed-point convergence diagnostics.

# Arguments
- `io::IO`: output stream (defaults to `stdout` in the one-argument method).
- `sol::GERISolution`: general-equilibrium RI solution.

# Keyword Arguments
- `digits::Int=4`: decimal digits formatted in the summary tables.
"""
function report(io::IO, sol::GERISolution{T}; digits::Int=4) where {T}
    rows = Any[
        "Variables"             nvars(sol);
        "Shocks (joint)"        nshocks(sol);
        "Total Capacity (bits)" _fmt(sol.total_capacity_bits; digits=digits);
        "Total Capacity (nats)" _fmt(sol.total_capacity_nats; digits=digits);
        "Shadow Cost ω (/nat)"  _fmt(sol.omega_per_nat; digits=digits);
        "Converged"             sol.converged ? "Yes ($(sol.iterations) iters)" : "No";
        "Fixed-Point Residual"  _fmt(sol.residual_norm; digits=digits);
    ]
    _pretty_table(io, rows;
                  title="General-Equilibrium Rational Inattention Solution",
                  column_labels=["Property", "Value"],
                  alignment=[:l, :r])

    if !isempty(sol.block_capacities)
        bs = sort(collect(sol.block_capacities); by=first)
        tot = max(sol.total_capacity_bits, T(1e-12))
        bdata = Matrix{Any}(undef, length(bs), 3)
        for (i, (k, v)) in enumerate(bs)
            bdata[i, 1] = string(k)
            bdata[i, 2] = _fmt(v; digits=digits)
            bdata[i, 3] = _fmt(T(100) * v / tot; digits=2) * "%"
        end
        _pretty_table(io, bdata;
                      title="Attention Allocation Across Blocks",
                      column_labels=["Block", "Capacity (bits)", "Share"],
                      alignment=[:l, :r, :r])
    end
    return nothing
end

report(sol::GERISolution; digits::Int=4) = report(stdout, sol; digits=digits)

"""
    report(io::IO, sol::DispersedInfoSolution; digits=4)
    report(sol::DispersedInfoSolution; digits=4)

Print a formatted summary of a general-equilibrium exogenous dispersed-information
[`DispersedInfoSolution`](@ref).

# Arguments
- `io::IO`: output stream (defaults to `stdout` in the one-argument method).
- `sol::DispersedInfoSolution`: dispersed-information equilibrium solution.

# Keyword Arguments
- `digits::Int=4`: decimal digits formatted in the summary tables.
"""
function report(io::IO, sol::DispersedInfoSolution{T}; digits::Int=4) where {T}
    rows = Any[
        "Variables"            nvars(sol);
        "Shocks (joint)"       nshocks(sol);
        "Noisy Channels"       length(sol.kalman_gains);
        "Converged"            sol.converged ? "Yes ($(sol.iterations) iters)" : "No";
        "Fixed-Point Residual" _fmt(sol.residual_norm; digits=digits);
    ]
    _pretty_table(io, rows;
                  title="General-Equilibrium Dispersed-Information Solution",
                  column_labels=["Property", "Value"],
                  alignment=[:l, :r])
    return nothing
end

report(sol::DispersedInfoSolution; digits::Int=4) = report(stdout, sol; digits=digits)

# =============================================================================
# Detection Helpers
# =============================================================================

function _has_ge_ri_spec(econ::Economy)::Bool
    _economy_is_multi_block_dag(econ) && return false
    ce = _ensure_compiled(econ)
    isempty(ce.expectation_aux) && return false
    sh_names = Set{Symbol}(inf.name for inf in ce.information if inf.kind === :shannon)
    isempty(sh_names) && return false
    return any(item -> item[2].info in sh_names, ce.expectation_aux)
end

function _has_dispersed_info_spec(econ::Economy)::Bool
    _economy_is_multi_block_dag(econ) && return false
    ce = _ensure_compiled(econ)
    isempty(ce.expectation_aux) && return false
    nc_names = Set{Symbol}(inf.name for inf in ce.information if inf.kind === :noisy)
    isempty(nc_names) && return false
    return any(item -> item[2].info in nc_names, ce.expectation_aux)
end

# =============================================================================
# Internal Linear Algebra: Minimal Realization, DARE Filter & Anderson Mixing
# =============================================================================

# Realize a `d × m` impulse-response sequence `irfs[1:L]` (lags 0..L-1) as a compact,
# strictly stable state-space system x_t = A x_{t-1} + B ε_t, z_t = H' x_t
# with ZERO contemporaneous feedthrough error (by including lag 0 cleanly in x_t!).
function _ge_ri_realize_ma(irfs::Vector{Matrix{Float64}}; max_rank::Int=10,
                           sv_tol::Float64=1e-9)
    L = length(irfs)
    d, m = size(irfs[1])
    max_norm = maximum(M -> maximum(abs, M; init=0.0), irfs; init=0.0)
    if max_norm <= 1e-14 || m == 0 || d == 0
        return (A=zeros(Float64, 1, 1), B=zeros(Float64, 1, max(m, 1)),
                H=zeros(Float64, 1, max(d, 1)), zero_target=true)
    end

    # Build block Hankel matrix H0 of size (p*d) × (q*m) where H0[i, j] = irfs[i + j - 1]
    p = div(L, 2)
    q = L - p
    H0 = zeros(Float64, p * d, q * m)
    @inbounds for j in 1:q, i in 1:p
        H0[((i - 1) * d + 1):(i * d), ((j - 1) * m + 1):(j * m)] .= irfs[i + j - 1]
    end

    F = svd(H0)
    smax = isempty(F.S) ? 0.0 : F.S[1]
    if smax <= 1e-14
        return (A=zeros(Float64, 1, 1), B=zeros(Float64, 1, m),
                H=zeros(Float64, 1, d), zero_target=true)
    end
    r_raw = count(s -> s > sv_tol * smax, F.S)
    r = clamp(r_raw, 1, min(max_rank, p * d, q * m, length(F.S)))

    U1 = F.U[:, 1:r]
    S_sqrt = sqrt.(F.S[1:r])
    Vt1 = F.Vt[1:r, :]

    O_mat = U1 * Diagonal(S_sqrt)         # (p*d) × r
    C_mat = Diagonal(S_sqrt) * Vt1        # r × (q*m)

    C_out = Matrix{Float64}(O_mat[1:d, :])          # d × r  (z_t = C_out * x_t)
    B_in  = Matrix{Float64}(C_mat[:, 1:m])          # r × m

    # Shift-invariance equation O_top * A = O_bot (or C_left / C_right)
    if p >= 2
        O_top = O_mat[1:((p - 1) * d), :]
        O_bot = O_mat[(d + 1):(p * d), :]
        A_sys = Matrix{Float64}(O_top \ O_bot)
    else
        A_sys = zeros(Float64, r, r)
    end

    # Ensure strict Schur stability for DARE / Lyapunov well-posedness
    evs = eigvals(A_sys)
    rho_a = isempty(evs) ? 0.0 : maximum(abs, evs)
    if rho_a >= 0.9995
        A_sys .*= 0.999 / rho_a
    end

    # Exact H = C_out' (r × d) so H' * x_t = z_t
    return (A=A_sys, B=B_in, H=Matrix{Float64}(C_out'), zero_target=false)
end

# Steady-state filtering DARE for x_t = A x_{t-1} + B ε_t, s_t = C_sig x_t + v_t, v_t ~ N(0, Σ_v)
# Returns (Sigma_prior, Sigma_post, K_gain) where:
#   x̂_{t|t} = (I - K C_sig) A x̂_{t-1|t-1} + K (C_sig x_t + v_t)
function _ge_kalman_filter_dare(A::Matrix{Float64}, B::Matrix{Float64},
                                C_sig::Matrix{Float64}, Sigma_v::Matrix{Float64};
                                tol::Float64=1e-12, max_iter::Int=1000)
    n = size(A, 1)
    k = size(C_sig, 1)
    Q = _symmetrize(B * B')
    R = _symmetrize(Sigma_v)

    # Zero noise fast path: exact observation
    if maximum(abs, R; init=0.0) <= 1e-15 && k >= n
        K_exact = pinv(C_sig)
        return (Sigma_prior=Q, Sigma_post=zeros(Float64, n, n), K_gain=Matrix{Float64}(K_exact))
    end

    # Riccati iteration with doubling / safe symmetrization
    P = copy(Q)
    In = Matrix{Float64}(I, n, n)
    for _ in 1:max_iter
        S = _symmetrize(C_sig * P * C_sig' + R)
        Fs = cholesky(Symmetric(S); check=false)
        K = issuccess(Fs) ? (P * C_sig') / Fs : (P * C_sig') * pinv(S)
        P_post = _symmetrize((In - K * C_sig) * P * (In - K * C_sig)' + K * R * K')
        P_next = _symmetrize(A * P_post * A' + Q)
        if maximum(abs, P_next - P) < tol * max(1.0, maximum(abs, P_next))
            P = P_next
            break
        end
        P = P_next
    end
    S = _symmetrize(C_sig * P * C_sig' + R)
    Fs = cholesky(Symmetric(S); check=false)
    K = issuccess(Fs) ? Matrix{Float64}((P * C_sig') / Fs) : Matrix{Float64}((P * C_sig') * pinv(S))
    P_post = _symmetrize((In - K * C_sig) * P * (In - K * C_sig)' + K * R * K')
    return (Sigma_prior=P, Sigma_post=P_post, K_gain=K)
end

# Compute consensus belief MA(L) impulse response Ē_t[H_t' x_t] for lags k = 0..L-1
# given filter x̄_t = (I - K Y') A x̄_{t-1} + K Y' x_t, where x_t = A x_{t-1} + B ε_t.
function _ge_consensus_belief_ma(A::Matrix{Float64}, B::Matrix{Float64},
                                 H_target::Matrix{Float64}, K::Matrix{Float64},
                                 Y_obs::Matrix{Float64}, L::Int)
    n, m = size(B)
    d = size(H_target, 2)
    KY = K * Y_obs                   # n × n  (note Y_obs is k × n: C_sig for NoisyChannel or Y_signal' for RI)
    F_bel = (Matrix{Float64}(I, n, n) - KY) * A

    out = Vector{Matrix{Float64}}(undef, L)
    x_k = copy(B)                    # x_0 = B
    xbar_k = KY * x_k                # x̄_0 = K Y x_0
    out[1] = Matrix{Float64}(H_target' * xbar_k)
    for k in 2:L
        x_k = A * x_k
        xbar_k = F_bel * xbar_k + KY * x_k
        out[k] = Matrix{Float64}(H_target' * xbar_k)
    end
    return out
end

# Solve linear GE block-tridiagonal system across lags k = 0..L-1 given fixed belief paths
# `belief_ma[aux_row][k+1]` (1 × n_eps) for all non-FIRE expectation auxiliary rows,
# with FIRE QZ tail Θ_L = G1_fire * Θ_{L-1}.
function _ge_close_fire_given_beliefs(
    J_lead::Matrix{Float64},
    J_cur::Matrix{Float64},
    J_lag::Matrix{Float64},
    J_shk::Matrix{Float64},
    G1_fire::Matrix{Float64},
    belief_ma::Dict{Int,Tuple{Int,Vector{Matrix{Float64}}}},   # eq_row => (aux_idx, [1×n_eps for k=0..L-1])
    L::Int,
)
    n = size(J_cur, 1)
    n_eps = size(J_shk, 2)

    # Replace each non-FIRE auxiliary equation row `r` with `y_k[aux_idx] = belief_ma[r][k]`
    A_m = copy(J_lead)
    B_m = copy(J_cur)
    C_m = copy(J_lag)
    for (r, (aux_idx, _)) in belief_ma
        @inbounds for j in 1:n
            A_m[r, j] = 0.0
            C_m[r, j] = 0.0
            B_m[r, j] = (j == aux_idx) ? 1.0 : 0.0
        end
    end

    # Build RHS_k for k = 0..L-1
    R_list = [zeros(Float64, n, n_eps) for _ in 1:L]
    R_list[1] .= -J_shk
    for (r, (_, bvec)) in belief_ma
        for k in 1:L
            R_list[k][r, :] .= bvec[k][1, :]
        end
    end

    # Backward Riccati elimination: Θ_k = P_k * Θ_{k-1} + Q_k
    P_store = Vector{Matrix{Float64}}(undef, L)
    Q_store = Vector{Matrix{Float64}}(undef, L)
    P_next = G1_fire
    Q_next = zeros(Float64, n, n_eps)

    for k in L:-1:1
        B_tilde = B_m + A_m * P_next
        F_lu = lu(B_tilde; check=false)
        if !issuccess(F_lu)
            throw(DSGESolveError(
                "GE information solver: singular block matrix at lag k = $(k - 1)."))
        end
        P_k = -(F_lu \ C_m)
        Q_k = F_lu \ (R_list[k] - A_m * Q_next)
        P_store[k] = P_k
        Q_store[k] = Q_k
        P_next = P_k
        Q_next = Q_k
    end

    thetas = Vector{Matrix{Float64}}(undef, L)
    cur = Q_store[1]
    thetas[1] = cur
    for k in 2:L
        cur = P_store[k] * cur + Q_store[k]
        thetas[k] = cur
    end
    return thetas
end

# Lightweight Anderson acceleration update (returns next iterate x_next)
function _ge_anderson_step!(
    X_hist::Vector{Vector{Float64}},
    F_hist::Vector{Vector{Float64}},
    x_cur::Vector{Float64},
    g_cur::Vector{Float64},
    m_max::Int,
    damping::Float64=0.8,
)
    f_cur = g_cur .- x_cur
    if m_max <= 0
        return x_cur .+ damping .* f_cur
    end
    push!(X_hist, copy(x_cur))
    push!(F_hist, f_cur)
    if length(X_hist) > m_max + 1
        popfirst!(X_hist)
        popfirst!(F_hist)
    end
    mk = length(X_hist) - 1
    if mk == 0
        return x_cur .+ damping .* f_cur
    end
    n = length(x_cur)
    dF = Matrix{Float64}(undef, n, mk)
    dX = Matrix{Float64}(undef, n, mk)
    for j in 1:mk
        dF[:, j] .= F_hist[j + 1] .- F_hist[j]
        dX[:, j] .= X_hist[j + 1] .- X_hist[j]
    end
    # Regularized least squares: min ||dF * gamma - f_cur||_2^2 + reg * ||gamma||^2
    Gram = dF' * dF
    reg = 1e-10 * max(tr(Gram) / mk, 1.0)
    @inbounds for j in 1:mk
        Gram[j, j] += reg
    end
    rhs = dF' * f_cur
    Fg = cholesky(Symmetric(Gram); check=false)
    gamma = issuccess(Fg) ? (Fg \ rhs) : (Gram \ rhs)
    x_aa = (x_cur .- dX * gamma) .+ damping .* (f_cur .- dF * gamma)
    return all(isfinite, x_aa) ? x_aa : (x_cur .+ damping .* f_cur)
end

# Solve shared-capacity multi-block water-filling across K RationalInattentionProblem blocks
# (each block solved via solve_ri_kalman at common shadow cost ω_nat)
function _ge_solve_shared_capacity_blocks(
    probs::Vector{RationalInattentionProblem{Float64}},
    cap_nats::Union{Nothing,Float64},
    omega_nat_fixed::Union{Nothing,Float64},
    method::Symbol,
)
    K = length(probs)
    function _eval_at_omega(om_nat::Float64)
        sols = Vector{SimsKalmanSolution{Float64}}(undef, K)
        tot_nats = 0.0
        for k in 1:K
            pk = probs[k]
            pk_om = RationalInattentionProblem(
                pk.A, pk.B, pk.H;
                M=pk.M, B_u=pk.B_u, beta=pk.beta,
                omega=om_nat, units=:nats,
                state_names=pk.state_names,
                action_names=pk.action_names,
                shock_names=pk.shock_names,
            )
            sk = solve_ri_kalman(pk_om; method=method)
            sols[k] = sk
            tot_nats += Float64(sk.capacity_nats)
        end
        return sols, tot_nats
    end

    if omega_nat_fixed !== nothing
        sols, tot_nats = _eval_at_omega(omega_nat_fixed)
        return sols, omega_nat_fixed, tot_nats
    end

    cap = cap_nats::Float64
    if isinf(cap)
        sols, tot_nats = _eval_at_omega(0.0)
        return sols, 0.0, tot_nats
    elseif cap <= 0.0
        sols, tot_nats = _eval_at_omega(Inf)
        return sols, Inf, 0.0
    end

    # Bracket ω_nat such that I(ω_hi) <= cap <= I(ω_lo)
    om_lo = 1e-6
    om_hi = 1.0
    sols_lo, I_lo = _eval_at_omega(om_lo)
    for _ in 1:25
        I_lo >= cap && break
        om_lo *= 0.1
        om_lo < 1e-14 && break
        sols_lo, I_lo = _eval_at_omega(om_lo)
    end
    sols_hi, I_hi = _eval_at_omega(om_hi)
    for _ in 1:25
        I_hi <= cap && break
        om_hi *= 4.0
        om_hi > 1e12 && break
        sols_hi, I_hi = _eval_at_omega(om_hi)
    end
    if I_lo <= cap
        return sols_lo, om_lo, I_lo
    elseif I_hi >= cap
        return sols_hi, om_hi, I_hi
    end

    # Log-bisection on ω_nat
    log_lo = log(om_lo)
    log_hi = log(om_hi)
    best_sols = sols_lo
    best_om = exp(0.5 * (log_lo + log_hi))
    best_I = I_lo
    for _ in 1:45
        log_mid = 0.5 * (log_lo + log_hi)
        om_mid = exp(log_mid)
        sols_m, I_m = _eval_at_omega(om_mid)
        best_sols, best_om, best_I = sols_m, om_mid, I_m
        abs(I_m - cap) <= 1e-7 * max(1.0, cap) && break
        if I_m > cap
            log_lo = log_mid
        else
            log_hi = log_mid
        end
    end
    return best_sols, best_om, best_I
end

# Build compact joint state space `(T_joint, R_joint, C_obs, D_obs)` from solved
# fundamental MA(L) + optional common-noise shock loadings so `to_state_space`,
# `to_abcd`, `EstimationProblem`, `smoother`, `historical_decomposition`, and
# `implied_cg_slope` work seamlessly.
function _ge_assemble_state_space(
    thetas::Vector{Matrix{Float64}},
    G1_fire::Matrix{Float64},
    n_full::Int,
    n_fund::Int,
    shock_names_fund::Vector{String},
    endog_syms::Vector{Symbol};
    common_noise_cols::Vector{Tuple{String,Vector{Matrix{Float64}}}}=Tuple{String,Vector{Matrix{Float64}}}[],
    ma_keep::Int=min(length(thetas), 30),
)
    L = length(thetas)
    K = clamp(ma_keep, 1, L)
    # Append any common-noise impulse columns cleanly into augmented shock dimension
    n_noise = length(common_noise_cols)
    n_tot_shk = n_fund + n_noise

    aug_thetas = Vector{Matrix{Float64}}(undef, L)
    for k in 1:L
        Mk = zeros(Float64, n_full, n_tot_shk)
        Mk[:, 1:n_fund] .= thetas[k]
        for (j, (_, n_irf)) in enumerate(common_noise_cols)
            if k <= length(n_irf)
                Mk[:, n_fund + j] .= n_irf[k][:, 1]
            end
        end
        aug_thetas[k] = Mk
    end

    has_tail = K < L && maximum(abs, aug_thetas[K + 1]; init=0.0) > 1e-11
    n_tail = has_tail ? n_full : 0
    n_state = n_tail + K * n_tot_shk

    T_joint = zeros(Float64, n_state, n_state)
    R_joint = zeros(Float64, n_state, n_tot_shk)
    C_obs = zeros(Float64, n_full, n_state)
    D_obs = zeros(Float64, n_full, n_tot_shk)

    if has_tail
        T_joint[1:n_full, 1:n_full] .= G1_fire
        last_off = n_tail + (K - 1) * n_tot_shk
        T_joint[1:n_full, (last_off + 1):(last_off + n_tot_shk)] .= aug_thetas[K + 1]
        C_obs[:, 1:n_full] .= Matrix{Float64}(I, n_full, n_full)
    end

    if n_tot_shk > 0
        for j in 1:n_tot_shk
            R_joint[n_tail + j, j] = 1.0
        end
        for k in 1:(K - 1)
            r_off = n_tail + k * n_tot_shk
            c_off = n_tail + (k - 1) * n_tot_shk
            for j in 1:n_tot_shk
                T_joint[r_off + j, c_off + j] = 1.0
            end
        end
        for k in 0:(K - 1)
            c_off = n_tail + k * n_tot_shk
            C_obs[:, (c_off + 1):(c_off + n_tot_shk)] .= aug_thetas[k + 1]
        end
    end

    shock_names = vcat(copy(shock_names_fund), String[nm for (nm, _) in common_noise_cols])
    state_names = String[]
    if has_tail
        append!(state_names, ["tail_" * string(s) for s in endog_syms])
    end
    for k in 0:(K - 1), sn in shock_names
        push!(state_names, k == 0 ? sn : "$(sn)_lag$(k)")
    end

    return (T_joint=T_joint, R_joint=R_joint, C_obs=C_obs, D_obs=D_obs,
            state_names=state_names, shock_names=shock_names)
end

# =============================================================================
# Public Solvers: solve_ge_ri & solve_dispersed_info
# =============================================================================

"""
    solve_ge_ri(econ::Economy, solver::RationalInattention=RationalInattention();
                ss=nothing) -> GERISolution{Float64}

Solve a general-equilibrium linear [`Economy`](@ref) combining full-information
equations (`𝔼[...]`) and endogenous Rational Inattention channels
(`@information :ch => Shannon(...)` or multi-block `@information :ch begin ... end`)
via Anderson-accelerated MA(`L`) fixed-point iteration coupling QZ FIRE closure
with multi-block water-filling / Kalman filtering.
"""
function solve_ge_ri(
    econ::Economy,
    solver::RationalInattention=RationalInattention();
    ss::Union{Nothing,EconomySteadyState}=nothing,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    n = length(ce.endog)
    n_eps = length(ce.exog)
    ε0 = zeros(Float64, n_eps)

    orig_idx = Int[i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i]]
    vnames = String[string(s) for s in ce.original_endog]
    snames_fund = String[string(s) for s in ce.exog]
    orig_ss = Float64[ss_use.original[k] for k in eachindex(orig_idx)]

    # Solve FIRE benchmark via QZ
    spec_fire = _economy_to_compiled_spec(econ, ss_use)
    fire_sol = solve(spec_fire; method=:gensys)
    L = solver.ma_trunc

    if !is_determined(fire_sol)
        z_th = [zeros(Float64, n, n_eps) for _ in 1:L]
        return GERISolution{Float64}(
            econ, copy(ss_use.values), orig_ss, orig_idx,
            zeros(Float64, n, n), zeros(Float64, n, n_eps),
            Matrix{Float64}(I, n, n), zeros(Float64, n, n_eps),
            z_th, Dict{Symbol,Any}(), Dict{Symbol,Float64}(),
            0.0, 0.0, 0.0, false, 0, Inf, copy(fire_sol.eu),
            vnames, [string(s) for s in ce.endog], snames_fund, copy(ce.endog),
        )
    end

    G1_fire = Matrix{Float64}(fire_sol.G1)
    imp_fire = Matrix{Float64}(fire_sol.impact)

    # Identify Shannon channels referenced by expectation_aux
    info_map = Dict{Symbol,InformationDecl}(inf.name => inf for inf in ce.information)
    eqs_lowered = ce.lowered_ir.blocks[1].equations

    # Group expectation auxiliaries by channel name
    chan_aux = Dict{Symbol,Vector{Tuple{Int,Int,SymExpr,ExpectationNode}}}()  # ch => [(eq_row, aux_idx, inner_se, enode)]
    for (aux_name, enode, inner_se) in ce.expectation_aux
        inf = get(info_map, enode.info, nothing)
        (inf !== nothing && inf.kind === :shannon) || continue
        aux_idx = ce.endog_index[aux_name]
        eq_row = findfirst(eq -> eq.defines === aux_name, eqs_lowered)
        eq_row === nothing && continue
        push!(get!(chan_aux, inf.name) do
            Tuple{Int,Int,SymExpr,ExpectationNode}[]
        end, (eq_row, aux_idx, inner_se, enode))
    end

    # Evaluate Shannon channel parameters
    chan_specs = Dict{Symbol,NamedTuple}()
    all_full_info = true
    for (ch_name, _) in chan_aux
        inf = info_map[ch_name]
        sh = _eval_shannon_decl(inf, ce, θ_full)
        β = inf.discount === nothing ? 0.99 : _eval_param_symexpr(inf.discount, ce, θ_full)
        cap_nats = sh.capacity === nothing ? nothing : _info_cap_to_nats(sh.capacity, sh.units)
        om_nat = sh.cost === nothing ? nothing : _info_cost_to_per_nat(sh.cost, sh.units)
        is_fi = (cap_nats !== nothing && isinf(cap_nats)) || (om_nat !== nothing && om_nat == 0.0)
        is_fi || (all_full_info = false)

        # Evaluate optional explicit multi-block tracking targets & weights
        mb_blocks = NamedTuple[]
        for (bname, target_se) in inf.blocks
            tk = compile_tape(SymExpr[target_se], ce.endog_index, ce.exog_index, ce.param_index;
                              n_endog=n, n_exog=n_eps, n_params=length(ce.param_index))
            h_cur = ForwardDiff.gradient(ss_use.values) do yv
                residual(tk, yv, ss_use.values, ss_use.values, ε0, θ_full)[1]
            end
            w_key = Symbol("__weight_", bname)
            w_val = 1.0
            for (pk, pse) in inf.param_bindings
                pk === w_key && (w_val = _eval_param_symexpr(pse, ce, θ_full))
            end
            push!(mb_blocks, (name=bname, h_cur=Float64.(h_cur), weight=w_val))
        end
        chan_specs[ch_name] = (
            cap_nats=cap_nats, om_nat=om_nat, units=sh.units,
            noise=inf.noise, beta=β, mb_blocks=mb_blocks,
        )
    end

    # Initial MA(L) from exact FIRE solution
    thetas = Vector{Matrix{Float64}}(undef, L)
    cur_f = copy(imp_fire)
    thetas[1] = cur_f
    for k in 2:L
        cur_f = G1_fire * cur_f
        thetas[k] = cur_f
    end

    # Full-information fast path: exact FIRE solution (< 1e-12 parity with gensys/klein)
    if isempty(chan_aux) || all_full_info
        return GERISolution{Float64}(
            econ, copy(ss_use.values), orig_ss, orig_idx,
            G1_fire, imp_fire, Matrix{Float64}(I, n, n), zeros(Float64, n, n_eps),
            thetas, Dict{Symbol,Any}(), Dict{Symbol,Float64}(),
            Inf, Inf, 0.0, true, 0, 0.0, copy(fire_sol.eu),
            vnames, [string(s) for s in ce.endog], snames_fund, copy(ce.endog),
        )
    end

    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)
    J_cur = Matrix{Float64}(jacs.J_cur)
    J_lag = Matrix{Float64}(jacs.J_lag)
    J_lead = Matrix{Float64}(jacs.J_lead)
    _, L_eps = shock_covariance(econ; θ_free=ss_use.params)
    J_shk = n_eps > 0 ? Matrix{Float64}(jacs.J_shock * L_eps) : zeros(Float64, n, 0)

    # Extract linear target coefficients (c_lead, c_cur, c_lag, c_shk) for each expectation row
    aux_target_coeffs = Dict{Int,NamedTuple}()
    for (_, alist) in chan_aux
        for (eq_row, aux_idx, _, _) in alist
            c_cur = -copy(J_cur[eq_row, :])
            c_cur[aux_idx] = 0.0
            c_lag = -copy(J_lag[eq_row, :])
            c_lead = -copy(J_lead[eq_row, :])
            c_shk = -copy(J_shk[eq_row, :])
            aux_target_coeffs[eq_row] = (c_cur=c_cur, c_lag=c_lag, c_lead=c_lead, c_shk=c_shk)
        end
    end

    function _pack_thetas(ths::Vector{Matrix{Float64}})
        v = Vector{Float64}(undef, L * n * n_eps)
        off = 0
        for k in 1:L
            len = n * n_eps
            v[(off + 1):(off + len)] .= vec(ths[k])
            off += len
        end
        return v
    end
    function _unpack_thetas(v::Vector{Float64})
        ths = Vector{Matrix{Float64}}(undef, L)
        off = 0
        len = n * n_eps
        for k in 1:L
            ths[k] = reshape(copy(@view v[(off + 1):(off + len)]), n, n_eps)
            off += len
        end
        return ths
    end

    X_hist = Vector{Vector{Float64}}()
    F_hist = Vector{Vector{Float64}}()
    x_cur = _pack_thetas(thetas)

    converged = false
    iters = 0
    rnorm = Inf
    chan_sols = Dict{Symbol,Any}()
    block_caps = Dict{Symbol,Float64}()
    tot_nats_all = 0.0
    last_omega = 0.0
    common_noise_spec = Tuple{String,Vector{Matrix{Float64}}}[]

    for it in 1:solver.max_iter
        iters = it
        belief_ma = Dict{Int,Tuple{Int,Vector{Matrix{Float64}}}}()
        empty!(chan_sols)
        empty!(block_caps)
        tot_nats_all = 0.0
        last_omega = 0.0
        empty!(common_noise_spec)

        # Step A: Solve optimal RI attention for every Shannon channel under current MA(L)
        for (ch_name, alist) in chan_aux
            spec_c = chan_specs[ch_name]
            d_aux = length(alist)
            # Build d_aux × n_eps target IRFs across lags 0..L-1
            aux_irfs = [zeros(Float64, d_aux, n_eps) for _ in 1:L]
            for (ia, (eq_row, _, _, _)) in enumerate(alist)
                tc = aux_target_coeffs[eq_row]
                for k in 1:L
                    Th_k = thetas[k]
                    Th_km1 = k > 1 ? thetas[k - 1] : zeros(Float64, n, n_eps)
                    Th_kp1 = k < L ? thetas[k + 1] : (G1_fire * thetas[L])
                    row_v = tc.c_lead' * Th_kp1 + tc.c_cur' * Th_k + tc.c_lag' * Th_km1
                    if k == 1
                        row_v .+= tc.c_shk'
                    end
                    aux_irfs[ia > 0 ? k : k][ia, :] .= vec(row_v)
                end
            end

            if !isempty(spec_c.mb_blocks)
                # Multi-block shared-capacity water-filling (Maćkowiak & Wiederholt 2015)
                # Block 1..K: each block tracks its declared target; match GE expectation aux rows to block targets
                K_b = length(spec_c.mb_blocks)
                probs = Vector{RationalInattentionProblem{Float64}}(undef, K_b)
                reals = Vector{Any}(undef, K_b)
                for kb in 1:K_b
                    mb = spec_c.mb_blocks[kb]
                    irf_kb = [Matrix{Float64}(mb.h_cur' * thetas[k]) for k in 1:L]
                    rl = _ge_ri_realize_ma(irf_kb; max_rank=8)
                    reals[kb] = rl
                    probs[kb] = RationalInattentionProblem(
                        rl.A, rl.B, rl.H;
                        M=fill(mb.weight, 1, 1), beta=spec_c.beta, omega=1.0, units=:nats,
                    )
                end
                sols_k, om_nat, tot_n = _ge_solve_shared_capacity_blocks(
                    probs, spec_c.cap_nats, spec_c.om_nat, solver.method)
                tot_nats_all += tot_n
                last_omega = om_nat
                bmap = Dict{Symbol,SimsKalmanSolution{Float64}}()
                for kb in 1:K_b
                    bn = spec_c.mb_blocks[kb].name
                    bmap[bn] = sols_k[kb]
                    block_caps[bn] = Float64(sols_k[kb].capacity_bits)
                end
                chan_sols[ch_name] = bmap

                # Map each GE expectation aux of this channel onto its closest matching block
                # (or aggregate block 1 by default)
                for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                    tc = aux_target_coeffs[eq_row]
                    # Pick block with maximum cosine overlap with tc.c_cur
                    best_kb = 1
                    best_ov = -1.0
                    n_tc = norm(tc.c_cur)
                    for kb in 1:K_b
                        hb = spec_c.mb_blocks[kb].h_cur
                        ov = (n_tc > 0 && norm(hb) > 0) ? abs(dot(tc.c_cur, hb)) / (n_tc * norm(hb)) : 0.0
                        if ov > best_ov
                            best_ov = ov
                            best_kb = kb
                        end
                    end
                    rl = reals[best_kb]
                    sk = sols_k[best_kb]
                    b_ma = if sk.signal_rank == 0 || rl.zero_target
                        [zeros(Float64, 1, n_eps) for _ in 1:L]
                    else
                        _ge_consensus_belief_ma(rl.A, rl.B, rl.H, sk.K_gain, Matrix{Float64}(sk.Y_signal'), L)
                    end
                    # Scale if expectation target is a scalar multiple of the block target
                    hb = spec_c.mb_blocks[best_kb].h_cur
                    scale_h = (norm(hb) > 1e-12 && best_ov > 0.999) ? (dot(tc.c_cur, hb) / dot(hb, hb)) : 1.0
                    if abs(scale_h - 1.0) > 1e-10
                        b_ma = [scale_h .* M for M in b_ma]
                    end
                    belief_ma[eq_row] = (aux_idx, b_ma)
                end
            else
                # Single-channel multivariate GE RI (Afrouzi & Yang 2021; Sims / MWY)
                rl = _ge_ri_realize_ma(aux_irfs; max_rank=10)
                if rl.zero_target
                    for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                        belief_ma[eq_row] = (aux_idx, [zeros(Float64, 1, n_eps) for _ in 1:L])
                    end
                    block_caps[ch_name] = 0.0
                    continue
                end
                prob_c = RationalInattentionProblem(
                    rl.A, rl.B, rl.H;
                    M=Matrix{Float64}(I, d_aux, d_aux),
                    beta=spec_c.beta,
                    capacity=spec_c.cap_nats,
                    omega=spec_c.om_nat,
                    units=:nats,
                )
                sk = solve_ri_kalman(prob_c; method=solver.method)
                chan_sols[ch_name] = sk
                block_caps[ch_name] = Float64(sk.capacity_bits)
                tot_nats_all += Float64(sk.capacity_nats)
                last_omega = Float64(sk.omega)

                full_b = if sk.signal_rank == 0
                    [zeros(Float64, d_aux, n_eps) for _ in 1:L]
                else
                    _ge_consensus_belief_ma(rl.A, rl.B, rl.H, sk.K_gain, Matrix{Float64}(sk.Y_signal'), L)
                end
                for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                    belief_ma[eq_row] = (aux_idx, [reshape(copy(@view full_b[k][ia, :]), 1, n_eps) for k in 1:L])
                end

                # If noise === :common, compute equilibrium propagation of aggregate RI noise shocks
                if spec_c.noise === :common && sk.signal_rank > 0 && !all(iszero, sk.Sigma_psi)
                    Spsi_half = Matrix{Float64}(safe_cholesky(_symmetrize(Matrix{Float64}(sk.Sigma_psi)); silent=true))
                    K_psi = sk.K_gain * Spsi_half   # r × r_s
                    F_bel = (Matrix{Float64}(I, size(rl.A, 1), size(rl.A, 1)) - sk.K_gain * sk.Y_signal') * rl.A
                    for j_s in 1:sk.signal_rank
                        # Build noise-shock belief path across lags 0..L-1
                        nb_ma = Dict{Int,Tuple{Int,Vector{Matrix{Float64}}}}()
                        xbar = copy(@view K_psi[:, j_s])
                        n_bel = Vector{Vector{Float64}}(undef, L)
                        n_bel[1] = Vector{Float64}(rl.H' * xbar)
                        for k in 2:L
                            xbar = F_bel * xbar
                            n_bel[k] = Vector{Float64}(rl.H' * xbar)
                        end
                        for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                            nb_ma[eq_row] = (aux_idx, [fill(n_bel[k][ia], 1, 1) for k in 1:L])
                        end
                        n_irf = _ge_close_fire_given_beliefs(
                            J_lead, J_cur, J_lag, zeros(Float64, n, 1), G1_fire, nb_ma, L)
                        push!(common_noise_spec, ("RI Noise $(ch_name)_s$(j_s)", n_irf))
                    end
                end
            end
        end

        # Step B: Close FIRE + structural equations given updated consensus belief paths
        thetas_new = _ge_close_fire_given_beliefs(J_lead, J_cur, J_lag, J_shk, G1_fire, belief_ma, L)
        g_cur = _pack_thetas(thetas_new)
        rnorm = maximum(abs, g_cur .- x_cur; init=0.0)
        if rnorm < solver.tol
            thetas = thetas_new
            converged = true
            break
        end
        x_next = _ge_anderson_step!(X_hist, F_hist, x_cur, g_cur, solver.anderson_m, 0.8)
        x_cur = x_next
        thetas = _unpack_thetas(x_cur)
    end

    ss_pack = _ge_assemble_state_space(
        thetas, G1_fire, n, n_eps, snames_fund, ce.endog;
        common_noise_cols=common_noise_spec, ma_keep=min(L, 30),
    )

    return GERISolution{Float64}(
        econ, copy(ss_use.values), orig_ss, orig_idx,
        ss_pack.T_joint, ss_pack.R_joint, ss_pack.C_obs, ss_pack.D_obs,
        thetas, chan_sols, block_caps,
        tot_nats_all / log(2.0), tot_nats_all, last_omega,
        converged, iters, rnorm, copy(fire_sol.eu),
        vnames, ss_pack.state_names, ss_pack.shock_names, copy(ce.endog),
    )
end

function _eval_noisy_channel_decl(inf::InformationDecl, ce::CompiledEconomy, θ_full::Vector{Float64})
    sig_var = nothing
    prec = nothing
    sig_v = nothing
    for (k, se) in inf.blocks
        if k === :__signal
            if se.kind === :var
                sig_var = (se.val::Tuple{Symbol,Int})[1]
            elseif se.kind === :ident || se.kind === :param
                sig_var = se.val::Symbol
            end
        end
    end
    for (k, se) in inf.param_bindings
        if k === :__signal && (se.kind === :ident || se.kind === :param)
            sig_var = se.val::Symbol
        elseif k === :precision
            prec = _eval_param_symexpr(se, ce, θ_full)
        elseif k === :sigma_v || k === :noise_std
            sig_v = _eval_param_symexpr(se, ce, θ_full)
        end
    end
    H_explicit = nothing
    Sv_explicit = nothing
    if inf.structure isa NoisyChannel
        H_explicit = Matrix{Float64}(inf.structure.H)
        Sv_explicit = Matrix{Float64}(inf.structure.Sigma_v)
    end
    if Sv_explicit === nothing
        if prec !== nothing
            prec > 0 || throw(ArgumentError(
                "solve_dispersed_info: NoisyChannel `precision` for `:$(inf.name)` must be > 0, got $prec."))
            Sv_explicit = fill(1.0 / prec, 1, 1)
        elseif sig_v !== nothing
            sig_v >= 0 || throw(ArgumentError(
                "solve_dispersed_info: NoisyChannel `sigma_v` for `:$(inf.name)` must be >= 0, got $sig_v."))
            Sv_explicit = fill(sig_v^2, 1, 1)
        else
            Sv_explicit = fill(1.0, 1, 1)
        end
    end
    return (H=H_explicit, Sigma_v=Sv_explicit, signal_var=sig_var, noise=inf.noise)
end

"""
    solve_dispersed_info(econ::Economy, solver::DispersedInfo=DispersedInfo();
                         ss=nothing) -> DispersedInfoSolution{Float64}

Solve a linear general-equilibrium [`Economy`](@ref) with exogenous dispersed
information (`@information :ch => NoisyChannel(...)`) and higher-order belief
dynamics via Anderson-accelerated MA(`L`) Kalman-filtering fixed-point
iteration (Woodford 2003; Lorenzoni 2009; Nimark 2008).
"""
function solve_dispersed_info(
    econ::Economy,
    solver::DispersedInfo=DispersedInfo();
    ss::Union{Nothing,EconomySteadyState}=nothing,
)
    ce = _ensure_compiled(econ)
    ss_use = ss === nothing ? steady_state(econ) : ss
    θ_full = Float64.(_build_full_params(ce, ss_use.params))
    n = length(ce.endog)
    n_eps = length(ce.exog)
    ε0 = zeros(Float64, n_eps)

    orig_idx = Int[i for i in eachindex(ce.is_auxiliary) if !ce.is_auxiliary[i]]
    vnames = String[string(s) for s in ce.original_endog]
    snames_fund = String[string(s) for s in ce.exog]
    orig_ss = Float64[ss_use.original[k] for k in eachindex(orig_idx)]

    spec_fire = _economy_to_compiled_spec(econ, ss_use)
    fire_sol = solve(spec_fire; method=solver.fire_method)
    L = solver.ma_trunc

    if !is_determined(fire_sol)
        z_th = [zeros(Float64, n, n_eps) for _ in 1:L]
        return DispersedInfoSolution{Float64}(
            econ, copy(ss_use.values), orig_ss, orig_idx,
            zeros(Float64, n, n), zeros(Float64, n, n_eps),
            Matrix{Float64}(I, n, n), zeros(Float64, n, n_eps),
            z_th, Dict{Symbol,Matrix{Float64}}(),
            false, 0, Inf, copy(fire_sol.eu),
            vnames, [string(s) for s in ce.endog], snames_fund, copy(ce.endog),
        )
    end

    G1_fire = Matrix{Float64}(fire_sol.G1)
    imp_fire = Matrix{Float64}(fire_sol.impact)

    info_map = Dict{Symbol,InformationDecl}(inf.name => inf for inf in ce.information)
    eqs_lowered = ce.lowered_ir.blocks[1].equations

    chan_aux = Dict{Symbol,Vector{Tuple{Int,Int,SymExpr,ExpectationNode}}}()
    for (aux_name, enode, inner_se) in ce.expectation_aux
        inf = get(info_map, enode.info, nothing)
        (inf !== nothing && inf.kind === :noisy) || continue
        aux_idx = ce.endog_index[aux_name]
        eq_row = findfirst(eq -> eq.defines === aux_name, eqs_lowered)
        eq_row === nothing && continue
        push!(get!(chan_aux, inf.name) do
            Tuple{Int,Int,SymExpr,ExpectationNode}[]
        end, (eq_row, aux_idx, inner_se, enode))
    end

    chan_specs = Dict{Symbol,NamedTuple}()
    all_noiseless = true
    for (ch_name, _) in chan_aux
        sp = _eval_noisy_channel_decl(info_map[ch_name], ce, θ_full)
        chan_specs[ch_name] = sp
        if maximum(abs, sp.Sigma_v; init=0.0) > 1e-15
            all_noiseless = false
        end
    end

    thetas = Vector{Matrix{Float64}}(undef, L)
    cur_f = copy(imp_fire)
    thetas[1] = cur_f
    for k in 2:L
        cur_f = G1_fire * cur_f
        thetas[k] = cur_f
    end

    if isempty(chan_aux) || all_noiseless
        return DispersedInfoSolution{Float64}(
            econ, copy(ss_use.values), orig_ss, orig_idx,
            G1_fire, imp_fire, Matrix{Float64}(I, n, n), zeros(Float64, n, n_eps),
            thetas, Dict{Symbol,Matrix{Float64}}(),
            true, 0, 0.0, copy(fire_sol.eu),
            vnames, [string(s) for s in ce.endog], snames_fund, copy(ce.endog),
        )
    end

    jacs = kernel_jacobians(ce, ss_use.values, ε0, ss_use.params)
    J_cur = Matrix{Float64}(jacs.J_cur)
    J_lag = Matrix{Float64}(jacs.J_lag)
    J_lead = Matrix{Float64}(jacs.J_lead)
    _, L_eps = shock_covariance(econ; θ_free=ss_use.params)
    J_shk = n_eps > 0 ? Matrix{Float64}(jacs.J_shock * L_eps) : zeros(Float64, n, 0)

    aux_target_coeffs = Dict{Int,NamedTuple}()
    for (_, alist) in chan_aux
        for (eq_row, aux_idx, _, _) in alist
            c_cur = -copy(J_cur[eq_row, :])
            c_cur[aux_idx] = 0.0
            c_lag = -copy(J_lag[eq_row, :])
            c_lead = -copy(J_lead[eq_row, :])
            c_shk = -copy(J_shk[eq_row, :])
            aux_target_coeffs[eq_row] = (c_cur=c_cur, c_lag=c_lag, c_lead=c_lead, c_shk=c_shk)
        end
    end

    function _pack(ths::Vector{Matrix{Float64}})
        v = Vector{Float64}(undef, L * n * n_eps)
        off = 0
        len = n * n_eps
        for k in 1:L
            v[(off + 1):(off + len)] .= vec(ths[k])
            off += len
        end
        return v
    end
    function _unpack(v::Vector{Float64})
        ths = Vector{Matrix{Float64}}(undef, L)
        off = 0
        len = n * n_eps
        for k in 1:L
            ths[k] = reshape(copy(@view v[(off + 1):(off + len)]), n, n_eps)
            off += len
        end
        return ths
    end

    X_hist = Vector{Vector{Float64}}()
    F_hist = Vector{Vector{Float64}}()
    x_cur = _pack(thetas)

    converged = false
    iters = 0
    rnorm = Inf
    kgains = Dict{Symbol,Matrix{Float64}}()
    common_noise_spec = Tuple{String,Vector{Matrix{Float64}}}[]

    for it in 1:solver.max_iter
        iters = it
        belief_ma = Dict{Int,Tuple{Int,Vector{Matrix{Float64}}}}()
        empty!(kgains)
        empty!(common_noise_spec)

        for (ch_name, alist) in chan_aux
            sp = chan_specs[ch_name]
            d_aux = length(alist)
            # Determine signal rows: either explicit `signal=:var`, explicit H matrix, or first target
            sig_rows_irf = if sp.signal_var !== nothing
                sidx = get(ce.endog_index, sp.signal_var, 0)
                sidx > 0 || throw(SpecificationError(
                    "solve_dispersed_info: signal variable `:$(sp.signal_var)` not found in economy.";
                    context="solve_dispersed_info"))
                [reshape(copy(@view thetas[k][sidx, :]), 1, n_eps) for k in 1:L]
            elseif sp.H !== nothing && size(sp.H, 2) == length(orig_idx)
                [Matrix{Float64}(sp.H * thetas[k][orig_idx, :]) for k in 1:L]
            elseif sp.H !== nothing && size(sp.H, 2) == n
                [Matrix{Float64}(sp.H * thetas[k]) for k in 1:L]
            else
                # Default: noisy observation of the first target expression
                eq_r1 = alist[1][1]
                tc1 = aux_target_coeffs[eq_r1]
                [begin
                    Th_k = thetas[k]
                    Th_km1 = k > 1 ? thetas[k - 1] : zeros(Float64, n, n_eps)
                    Th_kp1 = k < L ? thetas[k + 1] : (G1_fire * thetas[L])
                    rv = tc1.c_lead' * Th_kp1 + tc1.c_cur' * Th_k + tc1.c_lag' * Th_km1
                    k == 1 && (rv .+= tc1.c_shk')
                    reshape(vec(rv), 1, n_eps)
                end for k in 1:L]
            end
            n_sig = size(sig_rows_irf[1], 1)

            # Stack [signal_irfs; aux_target_irfs] into one joint realization so Kalman filter
            # on observed signals s_t = C_sig * z_t + v_t directly filters EVERY expectation target!
            joint_irfs = [zeros(Float64, n_sig + d_aux, n_eps) for _ in 1:L]
            for k in 1:L
                joint_irfs[k][1:n_sig, :] .= sig_rows_irf[k]
            end
            for (ia, (eq_row, _, _, _)) in enumerate(alist)
                tc = aux_target_coeffs[eq_row]
                for k in 1:L
                    Th_k = thetas[k]
                    Th_km1 = k > 1 ? thetas[k - 1] : zeros(Float64, n, n_eps)
                    Th_kp1 = k < L ? thetas[k + 1] : (G1_fire * thetas[L])
                    rv = tc.c_lead' * Th_kp1 + tc.c_cur' * Th_k + tc.c_lag' * Th_km1
                    k == 1 && (rv .+= tc.c_shk')
                    joint_irfs[k][n_sig + ia, :] .= vec(rv)
                end
            end

            rl = _ge_ri_realize_ma(joint_irfs; max_rank=12)
            if rl.zero_target
                for (eq_row, aux_idx, _, _) in alist
                    belief_ma[eq_row] = (aux_idx, [zeros(Float64, 1, n_eps) for _ in 1:L])
                end
                kgains[ch_name] = zeros(Float64, 1, n_sig)
                continue
            end

            C_sig = Matrix{Float64}(rl.H[:, 1:n_sig]')                   # n_sig × r
            H_aux = Matrix{Float64}(rl.H[:, (n_sig + 1):(n_sig + d_aux)]) # r × d_aux
            Sv = size(sp.Sigma_v) == (n_sig, n_sig) ? sp.Sigma_v :
                 Matrix{Float64}(sp.Sigma_v[1, 1] * I, n_sig, n_sig)

            kf = _ge_kalman_filter_dare(rl.A, rl.B, C_sig, Sv)
            K_g = kf.K_gain
            kgains[ch_name] = K_g

            full_b = _ge_consensus_belief_ma(rl.A, rl.B, H_aux, K_g, C_sig, L)
            for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                belief_ma[eq_row] = (aux_idx, [reshape(copy(@view full_b[k][ia, :]), 1, n_eps) for k in 1:L])
            end

            # Common aggregate signal noise propagation when noise === :common
            if sp.noise === :common && maximum(abs, Sv; init=0.0) > 1e-15
                Sv_half = Matrix{Float64}(safe_cholesky(_symmetrize(Sv); silent=true))
                K_v = K_g * Sv_half
                F_bel = (Matrix{Float64}(I, size(rl.A, 1), size(rl.A, 1)) - K_g * C_sig) * rl.A
                for j_s in 1:n_sig
                    nb_ma = Dict{Int,Tuple{Int,Vector{Matrix{Float64}}}}()
                    xbar = copy(@view K_v[:, j_s])
                    n_bel = Vector{Vector{Float64}}(undef, L)
                    n_bel[1] = Vector{Float64}(H_aux' * xbar)
                    for k in 2:L
                        xbar = F_bel * xbar
                        n_bel[k] = Vector{Float64}(H_aux' * xbar)
                    end
                    for (ia, (eq_row, aux_idx, _, _)) in enumerate(alist)
                        nb_ma[eq_row] = (aux_idx, [fill(n_bel[k][ia], 1, 1) for k in 1:L])
                    end
                    n_irf = _ge_close_fire_given_beliefs(
                        J_lead, J_cur, J_lag, zeros(Float64, n, 1), G1_fire, nb_ma, L)
                    push!(common_noise_spec, ("Signal Noise $(ch_name)_s$(j_s)", n_irf))
                end
            end
        end

        thetas_new = _ge_close_fire_given_beliefs(J_lead, J_cur, J_lag, J_shk, G1_fire, belief_ma, L)
        g_cur = _pack(thetas_new)
        rnorm = maximum(abs, g_cur .- x_cur; init=0.0)
        if rnorm < solver.tol
            thetas = thetas_new
            converged = true
            break
        end
        x_next = _ge_anderson_step!(X_hist, F_hist, x_cur, g_cur, solver.anderson_m, 0.8)
        x_cur = x_next
        thetas = _unpack(x_cur)
    end

    ss_pack = _ge_assemble_state_space(
        thetas, G1_fire, n, n_eps, snames_fund, ce.endog;
        common_noise_cols=common_noise_spec, ma_keep=min(L, 30),
    )

    return DispersedInfoSolution{Float64}(
        econ, copy(ss_use.values), orig_ss, orig_idx,
        ss_pack.T_joint, ss_pack.R_joint, ss_pack.C_obs, ss_pack.D_obs,
        thetas, kgains, converged, iters, rnorm, copy(fire_sol.eu),
        vnames, ss_pack.state_names, ss_pack.shock_names, copy(ce.endog),
    )
end

# =============================================================================
# Post-Solution Adapters: to_state_space, to_abcd, _extract_base_ss_info,
# irf, fevd, simulate, implied_cg_slope
# =============================================================================

function to_state_space(sol::_GEInfoSolution{T};
                        init_mode::Union{Nothing,Symbol}=nothing,
                        kappa::Real=1e6) where {T<:AbstractFloat}
    C_orig = Matrix{T}(sol.C_obs[sol.orig_indices, :])
    return _riss_build_ssm(T, sol.T_joint, sol.R_joint, C_orig, init_mode, kappa)
end

function to_abcd(sol::_GEInfoSolution{T}) where {T<:AbstractFloat}
    C_orig = Matrix{T}(sol.C_obs[sol.orig_indices, :])
    D_orig = Matrix{T}(sol.D_obs[sol.orig_indices, :])
    return ABCDSystem{T}(
        sol.T_joint, sol.R_joint,
        Matrix{T}(C_orig * sol.T_joint),
        Matrix{T}(C_orig * sol.R_joint + D_orig);
        state_names=copy(sol.state_names),
        obs_names=copy(sol.varnames),
        shock_names=copy(sol.shock_names),
    )
end

function _extract_base_ss_info(sol::_GEInfoSolution{T}, econ) where {T<:AbstractFloat}
    n_shk = size(sol.R_joint, 2)
    return (
        G1=sol.T_joint,
        impact=sol.R_joint,
        C_map=sol.C_obs,
        D_map=sol.D_obs,
        Q=Matrix{T}(I, n_shk, n_shk),
        var_syms=copy(sol.full_endog),
        ss_vec=copy(sol.steady_state),
        is_ri=false,
        ri_nx=0,
        ri_A=nothing,
    )
end

function irf(sol::_GEInfoSolution{T}, horizon::Int=40;
             shock_size::Real=1.0, ci_method::Symbol=:none) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("irf: horizon must be >= 1, got $horizon."))
    n_out = length(sol.orig_indices)
    n_shk = size(sol.R_joint, 2)
    C_orig = sol.C_obs[sol.orig_indices, :]
    D_orig = sol.D_obs[sol.orig_indices, :]
    scale = T(shock_size)

    vals = zeros(T, horizon, n_out, n_shk)
    S = copy(sol.R_joint)
    Y0 = C_orig * S + D_orig
    @inbounds for j in 1:n_shk, i in 1:n_out
        vals[1, i, j] = scale * Y0[i, j]
    end
    for h in 2:horizon
        S = sol.T_joint * S
        Yh = C_orig * S
        @inbounds for j in 1:n_shk, i in 1:n_out
            vals[h, i, j] = scale * Yh[i, j]
        end
    end

    return ImpulseResponse{T}(
        vals,
        zeros(T, horizon, n_out, n_shk),
        zeros(T, horizon, n_out, n_shk),
        horizon,
        copy(sol.varnames),
        copy(sol.shock_names),
        ci_method,
    )
end

function fevd(sol::_GEInfoSolution{T}, horizon::Int=40) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("fevd: horizon must be >= 1, got $horizon."))
    irf_res = irf(sol, horizon)
    n_out = length(sol.orig_indices)
    n_shk = size(sol.R_joint, 2)
    decomp = zeros(T, n_out, n_shk, horizon)
    props = zeros(T, n_out, n_shk, horizon)
    @inbounds for i in 1:n_out
        for h in 1:horizon
            tot = zero(T)
            for j in 1:n_shk
                prev = h == 1 ? zero(T) : decomp[i, j, h - 1]
                cur = prev + irf_res.values[h, i, j]^2
                decomp[i, j, h] = cur
                tot += cur
            end
            if tot > zero(T)
                for j in 1:n_shk
                    props[i, j, h] = decomp[i, j, h] / tot
                end
            end
        end
    end
    return FEVD{T}(decomp, props, copy(sol.varnames), copy(sol.shock_names))
end

function simulate(sol::_GEInfoSolution{T}, T_periods::Int;
                  burnin::Int=200,
                  rng::AbstractRNG=Random.Xoshiro(42),
                  levels::Bool=true) where {T<:AbstractFloat}
    T_periods >= 1 || throw(ArgumentError("simulate: T_periods must be >= 1, got $T_periods."))
    burnin >= 0 || throw(ArgumentError("simulate: burnin must be >= 0, got $burnin."))
    n_state = size(sol.T_joint, 1)
    n_shk = size(sol.R_joint, 2)
    n_out = length(sol.orig_indices)
    C_orig = sol.C_obs[sol.orig_indices, :]
    D_orig = sol.D_obs[sol.orig_indices, :]

    s = zeros(T, n_state)
    sim = Matrix{T}(undef, T_periods, n_out)
    T_tot = burnin + T_periods
    shocks = n_shk > 0 ? randn(rng, T, n_shk, T_tot) : zeros(T, 0, T_tot)

    for t in 1:T_tot
        e_t = n_shk > 0 ? @view(shocks[:, t]) : zeros(T, 0)
        s = sol.T_joint * s + sol.R_joint * e_t
        if t > burnin
            y_t = C_orig * s + D_orig * e_t
            idx = t - burnin
            @inbounds for i in 1:n_out
                sim[idx, i] = levels ? (sol.original_steady_state[i] + y_t[i]) : y_t[i]
            end
        end
    end
    return sim
end

function implied_cg_slope(sol::GERISolution{T};
                          channel::Union{Nothing,Symbol}=nothing,
                          block::Union{Nothing,Symbol}=nothing,
                          horizon::Int=1) where {T<:AbstractFloat}
    if isempty(sol.channel_solutions)
        return zero(T)
    end
    ch_key = channel === nothing ? first(sort(collect(keys(sol.channel_solutions)))) : channel
    entry = sol.channel_solutions[ch_key]
    if entry isa SimsKalmanSolution
        entry.signal_rank == 0 && return T(Inf)
        v = T(implied_cg_slope(entry; horizon=horizon))
        return isnan(v) ? T(Inf) : v
    elseif entry isa Dict
        bkey = block === nothing ? first(sort(collect(keys(entry)))) : block
        sk = entry[bkey]
        sk.signal_rank == 0 && return T(Inf)
        v = T(implied_cg_slope(sk; horizon=horizon))
        return isnan(v) ? T(Inf) : v
    end
    return zero(T)
end

function implied_cg_slope(sol::DispersedInfoSolution{T};
                          channel::Union{Nothing,Symbol}=nothing) where {T<:AbstractFloat}
    if isempty(sol.kalman_gains)
        return zero(T)
    end
    ch_key = channel === nothing ? first(sort(collect(keys(sol.kalman_gains)))) : channel
    K = sol.kalman_gains[ch_key]
    g = clamp(abs(K[1, 1]), T(1e-12), one(T))
    return (one(T) - g) / g
end

# =============================================================================
# Unified Typed Solver Dispatches
# =============================================================================

function solve(econ::Economy, solver::DispersedInfo;
               ss::Union{Nothing,EconomySteadyState}=nothing, kwargs...)
    return solve_dispersed_info(econ, solver; ss=ss)
end
