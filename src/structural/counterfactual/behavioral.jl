# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — behavioral-expectations operators (CF-09, #389)
#
# Behavioral frictions in sequence space are linear operators transforming a
# rational-expectations Jacobian J into a behavioral one, column-by-column in
# the ANTICIPATION dimension (Gabaix 2020 cognitive discounting; Auclert,
# Rognlie & Straub 2020 sticky expectations; CMW 2025 App. C.2.3,
# add_cognitive_disc.m / add_sticky.m).
#
# These operators apply to PRIVATE-BLOCK expectations: CMW apply them to block
# Jacobians BEFORE the GE closure (household m_d = 1, firm m_f = 0.65 in their
# headline runs — apply selectively per block to `sequence_jacobian` outputs).
# Applying them to an already-GE-closed menu (`behavioral(ce)`) is an
# approximation; the docstring says so.
#
# Column convention (matches CMW 1-based indexing): s = 1 is the UNANTICIPATED
# shock (announcement = arrival, weight 1); column s carries news s−1 periods
# ahead and the Gabaix weight is m^(s−1).

"""
    _fake_news_of(J) -> F

Fake-news decomposition of a sequence-space Jacobian: `F[t, s] = J[t, s] −
J[t−1, s−1]` (zero padding on the first row/column), inverting the SSJ
identity `J[t, s] = J[t−1, s−1] + F[t, s]` (Auclert et al. 2021).
"""
function _fake_news_of(J::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(J)
    F = copyto!(Matrix{T}(undef, n, n), J)
    for s in n:-1:2, t in n:-1:2
        F[t, s] -= J[t-1, s-1]
    end
    return F
end

# Rebuild J from a (possibly reweighted) fake-news matrix.
function _rebuild_from_fake_news(F::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(F)
    J = copyto!(Matrix{T}(undef, n, n), F)
    for s in 2:n, t in 2:n
        J[t, s] += J[t-1, s-1]
    end
    return J
end

"""
    cognitive_discounting(J, m) -> Matrix

Gabaix (2020) cognitive discounting of a `T × T` sequence-space Jacobian:
news about a date `s − 1` periods ahead is down-weighted by `m^(s−1)`
(`s = 1` unanticipated, weight 1). Implemented through the fake-news
decomposition — `F` columns are reweighted and `J` is rebuilt — which is
algebraically identical to CMW's direct recursion (`add_cognitive_disc.m`,
ported as `_cognitive_disc_cmw` and cross-checked in the tests).

`m = 1` returns an exact copy; `m = 0` kills all anticipation (every column
becomes the time-shifted unanticipated response). On an anticipation-free
(backward-looking) Jacobian the operator is the identity for every `m`.
"""
function cognitive_discounting(J::AbstractMatrix{T}, m::Real) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(J)
    0 <= m <= 1 || throw(ArgumentError("m: expected 0 <= m <= 1 (Gabaix weight), got $m"))
    m == 1 && return copy(Matrix{T}(J))
    F = _fake_news_of(J)
    for s in 2:n
        F[:, s] .*= T(m)^(s - 1)
    end
    return _rebuild_from_fake_news(F)
end

# Direct port of CMW add_cognitive_disc.m (solve_model.m:666) — kept as the
# cross-check implementation; tests assert 1e-12 agreement with the primary.
function _cognitive_disc_cmw(J::AbstractMatrix{T}, m::Real) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(J)
    Jcd = zeros(T, n, n)
    Jcd[:, 1] = J[:, 1]
    for j in 2:n
        Jcd[2:end, j] = T(m)^(j - 1) .* (J[2:end, j] .- J[1:end-1, j-1]) .+ Jcd[1:end-1, j-1]
        Jcd[1, j] = T(m)^(j - 1) * J[1, j]
    end
    return Jcd
end

"""
    sticky_expectations(J, theta) -> Matrix

Auclert–Rognlie–Straub sticky expectations on a `T × T` sequence-space
Jacobian: each period agents update their information set with probability
`1 − theta`. Exact port of CMW's `add_sticky.m` recursion (O(T²) running
accumulator):

    J_st[:, 1] = J[:, 1]
    J_st[1, s] = (1 − θ)·J[1, s]                    (s ≥ 2)
    J_st[t, s] = θ·J_st[t−1, s−1] + (1 − θ)·J[t, s] (t, s ≥ 2)

`theta = 0` returns an exact copy. On an anticipation-free Jacobian the
operator is the identity for every `theta` (nothing to be inattentive about);
on anticipation entries it damps by the informed share (e.g. `(1 − θ^t)` for a
one-equation forward model — derived in the tests).
"""
function sticky_expectations(J::AbstractMatrix{T}, theta::Real) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(J)
    0 <= theta <= 1 || throw(ArgumentError(
        "theta: expected 0 <= theta <= 1 (per-period non-update probability), got $theta"))
    theta == 0 && return copy(Matrix{T}(J))
    th = T(theta)
    Jst = zeros(T, n, n)
    Jst[:, 1] = J[:, 1]
    for s in 2:n
        Jst[1, s] = (1 - th) * J[1, s]
    end
    for s in 2:n, t in 2:n
        Jst[t, s] = th * Jst[t-1, s-1] + (1 - th) * J[t, s]
    end
    return Jst
end

"""
    rational_inattention_jacobian(J::AbstractMatrix{T}, kalman_gain_or_kappa::Real;
                                  mode::Symbol=:gain, rho_news::Real=0.8) where {T<:AbstractFloat} -> Matrix{T}

Apply the Auclert, Rognlie & Straub (2020, §II) sequence-space Rational
Inattention expectation operator to a ``T \\times T`` rational-expectations
sequence-space Jacobian ``J``.

Under Sims noisy-information filtering across cohorts ``\\tau = 1, \\dots, \\min(t, s)``,
the consensus expectation weight placed on future date-``s`` news at cohort date ``\\tau``
combines progressive signal updating at Kalman gain ``G \\in [0, 1]`` with
news predictability ``\\rho_{\\text{news}} \\in [0, 1]`` while contemporaneous and past
realizations (``\\tau \\ge s``) are observed without error:

```math
J_{\\text{RI}}[t, s] = \\sum_{\\tau = 1}^{\\min(t, s)} \\Delta w(\\tau, s) \\, J[t - \\tau + 1,\\, s - \\tau + 1], \\qquad
w(\\tau, s) = \\begin{cases} 1, & \\tau \\ge s \\\\ \\bigl(1 - (1 - G)^\\tau\\bigr)\\bigl(G + (1 - G)\\rho_{\\text{news}}^{s - \\tau}\\bigr), & 1 \\le \\tau < s \\end{cases}
```

where:
- ``J`` is the ``T \\times T`` rational-expectations sequence-space Jacobian
- ``G \\in [0, 1]`` is the steady-state scalar Kalman gain (`mode = :gain`) or ``G = 1 - 2^{-2\\kappa}`` (`mode = :capacity`)
- ``\\rho_{\\text{news}} \\in [0, 1]`` governs anticipation signal persistence across distant horizons ``s - \\tau``
- ``\\Delta w(\\tau, s) = w(\\tau, s) - w(\\tau - 1, s)`` (with ``w(0, s) = 0``) is the marginal weight updated at cohort ``\\tau``

Setting `G = 1.0` (`mode = :gain`) or `kappa = Inf` (`mode = :capacity`) returns an
exact `copy(J)`. On an anticipation-free (backward-looking Toeplitz lower-triangular)
Jacobian, `rational_inattention_jacobian(J, G)` acts as the identity for every ``G``.
On forward-looking jump micro Jacobians, it attenuates initial announcement jumps
and generates hump-shaped macroeconomic impulse responses.

# Arguments
- `J::AbstractMatrix{T}`: square ``T \\times T`` rational-expectations sequence-space Jacobian.
- `kalman_gain_or_kappa::Real`: scalar Kalman gain ``G \\in [0, 1]`` (if `mode === :gain`) or Shannon capacity ``\\kappa \\ge 0`` in bits (if `mode === :capacity`).

# Keyword Arguments
- `mode::Symbol=:gain`: parameterization mode (`:gain` or `:capacity`).
- `rho_news::Real=0.8`: anticipation news-persistence factor in ``[0, 1]`` (`rho_news = 1.0` nests sticky expectations with ``\\theta = 1 - G``).
- `units::Symbol=:bits`: information units when `mode === :capacity` (`:bits` or `:nats`).
"""
function rational_inattention_jacobian(
    J::AbstractMatrix{T},
    kalman_gain_or_kappa::Real;
    mode::Symbol=:gain,
    rho_news::Real=0.8,
    units::Symbol=:bits,
) where {T<:AbstractFloat}
    n = LinearAlgebra.checksquare(J)
    mode in (:gain, :capacity) || throw(ArgumentError(
        "mode must be :gain or :capacity, got :$mode"))
    units in (:bits, :nats) || throw(ArgumentError(
        "units must be :bits or :nats, got :$units"))
    (!isnan(rho_news) && 0 <= rho_news <= 1) || throw(ArgumentError(
        "rho_news: expected 0 <= rho_news <= 1, got $rho_news"))
    (!isnan(kalman_gain_or_kappa)) || throw(ArgumentError(
        "kalman_gain_or_kappa cannot be NaN"))

    G = if mode === :gain
        (0 <= kalman_gain_or_kappa <= 1) || throw(ArgumentError(
            "kalman_gain: expected 0 <= G <= 1, got $kalman_gain_or_kappa"))
        T(kalman_gain_or_kappa)
    else
        kalman_gain_or_kappa >= 0 || throw(ArgumentError(
            "capacity: expected kappa >= 0, got $kalman_gain_or_kappa"))
        if isinf(kalman_gain_or_kappa)
            one(T)
        elseif units === :bits
            one(T) - exp2(-T(2) * T(kalman_gain_or_kappa))
        else
            one(T) - exp(-T(2) * T(kalman_gain_or_kappa))
        end
    end

    G == one(T) && return copy(Matrix{T}(J))

    rn = T(rho_news)
    omG = one(T) - G
    Jmat = Matrix{T}(J)
    Jri = zeros(T, n, n)

    # Precompute news-persistence weight factor c[j] = G + (1 - G) * rho_news^(j - 1)
    c = Vector{T}(undef, n)
    rn_pow = one(T)
    @inbounds for j in 1:n
        c[j] = G + omG * rn_pow
        rn_pow *= rn
    end

    # Exact O(T^2) Abel-summation recursion along every diagonal d = t - s:
    #   J_RI[t, s] = 1_{t >= s} * F[t - s + 1, 1] + sum_{j = j0}^s (1 - (1 - G)^(s - j + 1)) * c[j] * F[d + j, j]
    # where F[i, j] = J[i, j] - J[i - 1, j - 1] (zero-padded for i = 0 or j = 0).
    @inbounds for d in 0:(n - 1)
        t1 = 1 + d
        base = Jmat[t1, 1]
        Jri[t1, 1] = base
        S1 = zero(T)
        S2 = zero(T)
        for s in 2:(n - d)
            t = s + d
            Ft = c[s] * (Jmat[t, s] - Jmat[t - 1, s - 1])
            S1 += Ft
            S2 = omG * (S2 + Ft)
            Jri[t, s] = base + S1 - S2
        end
    end
    @inbounds for d in -(n - 1):-1
        s_start = 1 - d
        S1 = zero(T)
        S2 = zero(T)
        for s in s_start:n
            t = s + d
            F_ts = t == 1 ? Jmat[1, s] : (Jmat[t, s] - Jmat[t - 1, s - 1])
            Ft = c[s] * F_ts
            S1 += Ft
            S2 = omG * (S2 + Ft)
            Jri[t, s] = S1 - S2
        end
    end
    return Jri
end

# =============================================================================
# Polymorphic O(T²) Information-Friction Operator (DSL-03 / DSL-07)
# =============================================================================

apply_information(J::AbstractMatrix{T}, ::FullInformation) where {T<:AbstractFloat} =
    copy(Matrix{T}(J))

apply_information(J::AbstractMatrix{T}, info::CognitiveDiscounting) where {T<:AbstractFloat} =
    cognitive_discounting(J, info.m)

function apply_information(J::AbstractMatrix{T}, info::StickyInformation) where {T<:AbstractFloat}
    # StickyInformation stores per-period updating probability λ ∈ [0, 1];
    # sticky_expectations takes non-updating probability θ = 1 - λ.
    return sticky_expectations(J, one(T) - T(info.lambda))
end

function apply_information(J::AbstractMatrix{T}, info::Shannon) where {T<:AbstractFloat}
    rn = T(abs(info.rho_news))
    if info.capacity !== nothing
        return rational_inattention_jacobian(J, info.capacity;
                                             mode=:capacity, rho_news=rn, units=info.units)
    end
    omega_nat = T(information_cost_per_nat(info))
    G = if omega_nat == zero(T)
        one(T)
    elseif isinf(omega_nat)
        zero(T)
    else
        # Exact steady-state scalar AR(1) Gaussian water-filling gain at marginal cost ω_nat
        sigma_post = min(one(T), omega_nat / T(2))
        sigma_prior = rn^2 * sigma_post + (one(T) - rn^2)
        sigma_prior <= zero(T) ? one(T) : clamp(one(T) - sigma_post / sigma_prior, zero(T), one(T))
    end
    return rational_inattention_jacobian(J, G; mode=:gain, rho_news=rn)
end

function apply_information(J::AbstractMatrix{T}, info::NoisyChannel) where {T<:AbstractFloat}
    snr = try
        T(tr(info.H' * (info.Sigma_v \ info.H)))
    catch
        T(tr(info.H' * (pinv(info.Sigma_v) * info.H)))
    end
    G = isfinite(snr) && snr > zero(T) ? clamp(snr / (one(T) + snr), zero(T), one(T)) : zero(T)
    return rational_inattention_jacobian(J, G; mode=:gain, rho_news=T(0.8))
end

function apply_information(J::AbstractMatrix{T}, sol::SimsKalmanSolution) where {T<:AbstractFloat}
    cap_nats = T(sol.capacity_nats)
    G = if !isfinite(cap_nats)
        one(T)
    elseif cap_nats <= zero(T)
        zero(T)
    else
        clamp(one(T) - exp(-T(2) * cap_nats), zero(T), one(T))
    end
    return rational_inattention_jacobian(J, G; mode=:gain, rho_news=T(0.8))
end

"""
    apply_information(J::AbstractMatrix{T}, sol::MultiBlockRISolution;
                      block::Union{Int,Symbol}=1) -> Matrix{T}

Apply the rational-inattention Jacobian operator derived from a selected block of a
[`MultiBlockRISolution`](@ref) to a square sequence-space Jacobian `J`.

# Arguments
- `J::AbstractMatrix{T}`: square ``T \\times T`` rational-expectations sequence-space Jacobian.
- `sol::MultiBlockRISolution`: solved multi-block rational inattention equilibrium.

# Keyword Arguments
- `block::Union{Int,Symbol}=1`: block index or block name selecting which agent block's attention solution is applied.
"""
function apply_information(J::AbstractMatrix{T}, sol::MultiBlockRISolution;
                           block::Union{Int,Symbol}=1) where {T<:AbstractFloat}
    idx = block isa Int ? block : findfirst(==(block), sol.block_names)
    idx === nothing && throw(ArgumentError("block :$block not found in $(sol.block_names)"))
    1 <= idx <= length(sol.block_solutions) || throw(ArgumentError(
        "block index $idx out of range 1:$(length(sol.block_solutions))"))
    return apply_information(J, sol.block_solutions[idx])
end

function apply_information(J::AbstractMatrix{<:Real}, info; kwargs...)
    return apply_information(Matrix{Float64}(J), info; kwargs...)
end

function _cf_decoupled_behavioral_matrix(Mx::AbstractMatrix{T},
                                         Tz_list::Vector{Matrix{T}},
                                         H::Int, f) where {T<:AbstractFloat}
    n_z = length(Tz_list)
    n_s = size(Mx, 2)
    if n_z == 0
        return f(Mx)
    elseif n_z == 1 && n_s == H
        Tz = Tz_list[1]
        Tz == I && return f(Mx)
        kappa = try
            cond(Tz, 1)
        catch
            T(Inf)
        end
        if isfinite(kappa) && kappa <= one(T) / sqrt(eps(T))
            F_lu = lu(Tz; check=false)
            if issuccess(F_lu)
                J_open = Matrix{T}((F_lu' \ Matrix{T}(Mx'))')
                return Matrix{T}(f(J_open) * Tz)
            end
        end
        return f(Mx)
    elseif n_z > 1 && n_s == n_z * H
        Tz_stack = reduce(vcat, Tz_list)
        kappa = try
            cond(Tz_stack, 1)
        catch
            T(Inf)
        end
        if isfinite(kappa) && kappa <= one(T) / sqrt(eps(T))
            F_lu = lu(Tz_stack; check=false)
            if issuccess(F_lu)
                J_open = Matrix{T}((F_lu' \ Matrix{T}(Mx'))')
                J_beh = reduce(hcat, (f(@view(J_open[:, ((k - 1) * H + 1):(k * H)])) for k in 1:n_z))
                return Matrix{T}(J_beh * Tz_stack)
            end
        end
        return reduce(hcat, (f(@view(Mx[:, ((k - 1) * H + 1):(k * H)])) for k in 1:n_z))
    else
        return f(Mx)
    end
end

function _apply_behavioral_op(
    ce::PolicyCausalEffects{T},
    f,
    tag::String;
    decouple::Bool=true,
) where {T<:AbstractFloat}
    is_square(ce) || throw(ArgumentError(
        "behavioral operators apply to model-implied (square) menus; this container is thin (n_s = $(n_shocks(ce)) < H = $(ce.H)) — empirically identified causal effects are already data and must not be behavioralized"))
    H = ce.H
    fx = decouple ?
         [_cf_decoupled_behavioral_matrix(M, ce.Theta_z, H, f) for M in ce.Theta_x] :
         [size(M, 2) == H ? f(M) :
          reduce(hcat, (f(@view(M[:, ((k - 1) * H + 1):(k * H)])) for k in 1:(size(M, 2) ÷ H)))
          for M in ce.Theta_x]
    # Never behaviorally discount the policy-instrument announcement map `Theta_z`
    fz = [copy(M) for M in ce.Theta_z]
    fdx = if ce.Theta_x_draws === nothing
        nothing
    else
        nd = size(ce.Theta_x_draws[1], 3)
        has_zd = ce.Theta_z_draws !== nothing && !isempty(ce.Theta_z_draws)
        [begin
             D2 = similar(D)
             for d in 1:nd
                 if decouple && has_zd
                     Tz_d = [Matrix{T}(@view(ce.Theta_z_draws[k][:, :, d])) for k in eachindex(ce.Theta_z_draws)]
                     D2[:, :, d] = _cf_decoupled_behavioral_matrix(@view(D[:, :, d]), Tz_d, H, f)
                 elseif decouple
                     D2[:, :, d] = _cf_decoupled_behavioral_matrix(@view(D[:, :, d]), ce.Theta_z, H, f)
                 elseif size(D, 2) == H
                     D2[:, :, d] = f(@view(D[:, :, d]))
                 else
                     D2[:, :, d] = reduce(hcat, (f(@view(D[:, ((k - 1) * H + 1):(k * H), d])) for k in 1:(size(D, 2) ÷ H)))
                 end
             end
             D2
         end for D in ce.Theta_x_draws]
    end
    fdz = ce.Theta_z_draws === nothing ? nothing : [copy(D) for D in ce.Theta_z_draws]
    labels = [l * " " * tag for l in ce.shock_labels]
    return PolicyCausalEffects{T}(copy(ce.outcomes), copy(ce.instruments), fx, fz,
                                  fdx, fdz, ce.H, labels, ce.source, ce.manifest)
end

"""
    apply_behavioral(ce::PolicyCausalEffects; m::Real=1.0, theta::Real=0.0,
                     ri_gain::Union{Real,Nothing}=nothing, ri_rho::Real=0.8,
                     decouple::Bool=true) -> PolicyCausalEffects
    apply_behavioral(ce::PolicyCausalEffects, info::Union{AbstractInformationStructure,SimsKalmanSolution,MultiBlockRISolution};
                     decouple::Bool=true) -> PolicyCausalEffects

Apply sequence-space information frictions via [`apply_information`](@ref) to a
**square** model-implied [`PolicyCausalEffects`](@ref) container.

Policy instrument announcement maps `ce.Theta_z` are preserved undiscounted, and
when `decouple=true` (the default) each outcome map is transformed in open-loop
instrument transmission space ``\\tilde{\\Theta}_x = \\mathcal{B}(\\Theta_x \\Theta_z^{-1}) \\Theta_z``
so McKay & Wolf (2023) baseline-rule immateriality continues to hold across
forward-looking and inertial closure rules. Because ``\\mathcal{B}`` acts on the
open-loop Jacobian ``\\Theta_x \\Theta_z^{-1}`` while ``\\Theta_z`` remains
undiscounted, long-horizon columns of ``\\tilde{\\Theta}_x`` on a GE-closed menu
can reverse sign relative to rational expectations for ``m < 1``; pass
`decouple=false` (or apply [`cognitive_discounting`](@ref) directly to
private-sector block Jacobians before GE closure) when direct reduced-form menu
attenuation is desired.

# Keyword Arguments
- `m`: cognitive discounting or behavioral attenuation parameter in `(0, 1]`.
- `ri_gain`: Kalman signal-extraction gain in `(0, 1]` for rational-inattention expectation discounting.
- `ri_rho`: state persistence parameter used in rational-inattention expectation discounting.
- `theta`: sticky-expectations survival probability `θ ∈ [0, 1)` per period.
"""
function apply_behavioral(
    ce::PolicyCausalEffects{T};
    m::Real=1.0,
    theta::Real=0.0,
    ri_gain::Union{Real,Nothing}=nothing,
    ri_rho::Real=0.8,
    decouple::Bool=true,
) where {T<:AbstractFloat}
    if ri_gain !== nothing
        (!isnan(ri_gain) && 0 <= ri_gain <= 1) || throw(ArgumentError(
            "ri_gain: expected 0 <= ri_gain <= 1, got $ri_gain"))
    end
    (!isnan(ri_rho) && 0 <= ri_rho <= 1) || throw(ArgumentError(
        "ri_rho: expected 0 <= ri_rho <= 1, got $ri_rho"))
    cd_info = CognitiveDiscounting(m)
    st_info = StickyInformation(1.0 - theta)
    f(J) = begin
        J1 = apply_information(apply_information(J, cd_info), st_info)
        ri_gain === nothing ? J1 : rational_inattention_jacobian(J1, ri_gain; mode=:gain, rho_news=ri_rho)
    end
    tag = ri_gain === nothing ?
        "(m=$(m), θ=$(theta))" :
        "(m=$(m), θ=$(theta), G_RI=$(ri_gain), ρ_RI=$(ri_rho))"
    return _apply_behavioral_op(ce, f, tag; decouple=decouple)
end

function apply_behavioral(
    ce::PolicyCausalEffects{T},
    info::Union{AbstractInformationStructure,SimsKalmanSolution,MultiBlockRISolution};
    decouple::Bool=true,
) where {T<:AbstractFloat}
    f(J) = apply_information(J, info)
    tag = info isa SimsKalmanSolution ? "(RI κ=$(_fmt(info.capacity_bits; digits=4)))" :
          info isa MultiBlockRISolution ? "(MultiBlockRI κ=$(_fmt(info.total_kappa; digits=4)))" :
          "($(info))"
    return _apply_behavioral_op(ce, f, tag; decouple=decouple)
end
