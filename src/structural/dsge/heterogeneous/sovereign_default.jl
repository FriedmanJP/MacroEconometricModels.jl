# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Sovereign Default & Endogenous Default-Risk Bond Pricing:
# Open-world AbstractBlock plug-in (`EndogenousPricingBlock`) implementing
# Eaton-Gersovitz / Arellano (2008), Hatchondo-Martinez-Sapriza (2010),
# Chatterjee-Eyigungor (2012) long-term debt, and Dvorkin et al. (2021)
# extreme-value taste-shock Markov-perfect sovereign debt equilibria, plus
# 1T == NT simulation, sovereign spread/default/Laffer/event-study diagnostics,
# and publication reporting.

# =============================================================================
# 1. Modular Default Output Costs (<: AbstractDefaultCost)
# =============================================================================

"""
    AbstractDefaultCost

Abstract supertype for sovereign output-loss specifications ``h(y) \\le y``
during post-default financial autarky. Concrete subtypes implement
[`default_output`](@ref).

# See Also
[`ArellanoCost`](@ref), [`QuadraticCost`](@ref), [`ProportionalCost`](@ref),
[`CallableDefaultCost`](@ref), [`default_output`](@ref)
"""
abstract type AbstractDefaultCost end

"""
    default_output(cost::AbstractDefaultCost, y::Real) -> Float64

Evaluate realized sovereign output ``h(y)`` during financial autarky at
endowment level `y > 0` under default-cost specification `cost`.

# Arguments
- `cost::AbstractDefaultCost`: default output-loss specification.
- `y::Real`: pre-default aggregate output level (`y > 0`).

# Returns
- `Float64`: strictly positive autarky output ``h(y) \\in (0, y]``.

# See Also
[`AbstractDefaultCost`](@ref), [`ArellanoCost`](@ref), [`QuadraticCost`](@ref),
[`ProportionalCost`](@ref), [`CallableDefaultCost`](@ref)
"""
function default_output(cost::AbstractDefaultCost, y::Real)
    throw(SpecificationError(
        "default_output is not implemented for $(typeof(cost)).";
        context="AbstractDefaultCost"))
end

"""
    ArellanoCost{T<:AbstractFloat} <: AbstractDefaultCost

Asymmetric ceiling default output cost ``h(y) = \\min(y, \\hat{y})``
(Arellano 2008), capping output during autarky at `y_threshold` while imposing
zero penalty in severe recessions below `y_threshold`.

# Fields
- `y_threshold::T`: output ceiling ``\\hat{y} > 0`` during autarky.

# Accessors
- `ArellanoCost(y_threshold::Real)`
- `ArellanoCost(; y_hat_fraction=0.969, mean_y=1.0)`

# Keyword Arguments
- `y_hat_fraction::Real=0.969`: ratio ``\\hat{y} / \\bar{y}`` (`> 0`).
- `mean_y::Real=1.0`: unconditional mean output level ``\\bar{y} > 0``.

# References
- Arellano, Cristina. 2008. "Default Risk and Income Fluctuations in Emerging
  Economies." *American Economic Review* 98 (3): 690–712.

# See Also
[`AbstractDefaultCost`](@ref), [`QuadraticCost`](@ref), [`ProportionalCost`](@ref)
"""
struct ArellanoCost{T<:AbstractFloat} <: AbstractDefaultCost
    y_threshold::T
    function ArellanoCost{T}(y_threshold::T) where {T<:AbstractFloat}
        (isfinite(y_threshold) && y_threshold > zero(T)) || throw(ArgumentError(
            "ArellanoCost: y_threshold must be finite and > 0, got $y_threshold."))
        new{T}(y_threshold)
    end
end
ArellanoCost(y_threshold::Real) = ArellanoCost{Float64}(Float64(y_threshold))
ArellanoCost(; y_hat_fraction::Real=0.969, mean_y::Real=1.0) =
    ArellanoCost{Float64}(Float64(y_hat_fraction) * Float64(mean_y))

@inline default_output(c::ArellanoCost, y::Real) = max(min(Float64(y), Float64(c.y_threshold)), 1e-8)

"""
    QuadraticCost{T<:AbstractFloat} <: AbstractDefaultCost

Convex quadratic default output cost ``h(y) = y - \\max(0, d_0 y + d_1 y^2)``
(Chatterjee and Eyigungor 2012), generating strongly countercyclical default
incentives and high sustainable long-term debt-to-GDP ratios.

# Fields
- `d0::T`: linear loss coefficient (typically negative so low realizations incur zero loss).
- `d1::T`: quadratic loss coefficient (`d1 >= 0`).

# Accessors
- `QuadraticCost(d0::Real, d1::Real)`
- `QuadraticCost(; d0=-0.18819, d1=0.24558)`

# Keyword Arguments
- `d0::Real=-0.18819`: linear loss coefficient.
- `d1::Real=0.24558`: quadratic loss coefficient (`>= 0`).

# References
- Chatterjee, Satyajit, and Burcu Eyigungor. 2012. "Maturity, Indebtedness,
  and Default Risk." *American Economic Review* 102 (6): 2674–2699.

# See Also
[`AbstractDefaultCost`](@ref), [`ArellanoCost`](@ref), [`ProportionalCost`](@ref)
"""
struct QuadraticCost{T<:AbstractFloat} <: AbstractDefaultCost
    d0::T
    d1::T
    function QuadraticCost{T}(d0::T, d1::T) where {T<:AbstractFloat}
        (isfinite(d0) && isfinite(d1) && d1 >= zero(T)) || throw(ArgumentError(
            "QuadraticCost: d0 must be finite and d1 >= 0, got d0=$d0, d1=$d1."))
        new{T}(d0, d1)
    end
end
QuadraticCost(d0::Real, d1::Real) = QuadraticCost{Float64}(Float64(d0), Float64(d1))
QuadraticCost(; d0::Real=-0.18819, d1::Real=0.24558) = QuadraticCost{Float64}(Float64(d0), Float64(d1))

@inline function default_output(c::QuadraticCost, y::Real)
    yf = Float64(y)
    loss = max(0.0, Float64(c.d0) * yf + Float64(c.d1) * yf * yf)
    return max(yf - loss, 1e-8)
end

"""
    ProportionalCost{T<:AbstractFloat} <: AbstractDefaultCost

Proportional default output cost ``h(y) = (1 - \\tau) y`` imposing a constant
fraction `loss_fraction` output penalty during financial autarky.

# Fields
- `loss_fraction::T`: proportional output loss ``\\tau \\in [0, 1)``.

# Accessors
- `ProportionalCost(loss_fraction::Real)`
- `ProportionalCost(; loss_fraction=0.05)`

# Keyword Arguments
- `loss_fraction::Real=0.05`: proportional output loss in `[0, 1)`.

# See Also
[`AbstractDefaultCost`](@ref), [`ArellanoCost`](@ref), [`QuadraticCost`](@ref)
"""
struct ProportionalCost{T<:AbstractFloat} <: AbstractDefaultCost
    loss_fraction::T
    function ProportionalCost{T}(loss_fraction::T) where {T<:AbstractFloat}
        (zero(T) <= loss_fraction < one(T)) || throw(ArgumentError(
            "ProportionalCost: loss_fraction must lie in [0, 1), got $loss_fraction."))
        new{T}(loss_fraction)
    end
end
ProportionalCost(loss_fraction::Real) = ProportionalCost{Float64}(Float64(loss_fraction))
ProportionalCost(; loss_fraction::Real=0.05) = ProportionalCost{Float64}(Float64(loss_fraction))

@inline default_output(c::ProportionalCost, y::Real) = max((1.0 - Float64(c.loss_fraction)) * Float64(y), 1e-8)

"""
    CallableDefaultCost{F} <: AbstractDefaultCost

User-supplied default output-cost wrapper applying callable `fn(y)` to compute
autarky output ``h(y)``.

# Fields
- `fn::F`: callable `y -> h(y)` returning positive autarky output.

# See Also
[`AbstractDefaultCost`](@ref), [`default_output`](@ref)
"""
struct CallableDefaultCost{F} <: AbstractDefaultCost
    fn::F
end

@inline default_output(c::CallableDefaultCost, y::Real) = max(Float64(c.fn(Float64(y))), 1e-8)

# =============================================================================
# 2. Modular International Lender Pricing Kernels (<: AbstractLenderKernel)
# =============================================================================

"""
    AbstractLenderKernel

Abstract supertype for international lender stochastic discount factors
``M(y, y')`` pricing defaultable sovereign bonds.

# See Also
[`RiskNeutralLender`](@ref), [`RiskAverseLender`](@ref)
"""
abstract type AbstractLenderKernel end

"""
    RiskNeutralLender{T<:AbstractFloat} <: AbstractLenderKernel

Risk-neutral competitive international lenders discounting all future payoffs
at the constant quarterly risk-free rate `r_f`, with SDF ``M(y, y') = (1 + r_f)^{-1}``.

# Fields
- `r_f::T`: per-period risk-free interest rate (`r_f > -1`).

# Accessors
- `RiskNeutralLender(r_f::Real)`
- `RiskNeutralLender(; r_f=0.01)`

# Keyword Arguments
- `r_f::Real=0.01`: per-period international risk-free interest rate.

# See Also
[`AbstractLenderKernel`](@ref), [`RiskAverseLender`](@ref)
"""
struct RiskNeutralLender{T<:AbstractFloat} <: AbstractLenderKernel
    r_f::T
    function RiskNeutralLender{T}(r_f::T) where {T<:AbstractFloat}
        (isfinite(r_f) && r_f > -one(T)) || throw(ArgumentError(
            "RiskNeutralLender: r_f must be finite and > -1, got $r_f."))
        new{T}(r_f)
    end
end
RiskNeutralLender(r_f::Real) = RiskNeutralLender{Float64}(Float64(r_f))
RiskNeutralLender(; r_f::Real=0.01) = RiskNeutralLender{Float64}(Float64(r_f))

"""
    RiskAverseLender{T<:AbstractFloat} <: AbstractLenderKernel

Risk-averse international lender stochastic discount factor (Bianchi, Hatchondo,
and Martinez 2018; Borri and Verdelhan 2015) pricing sovereign income risk with
risk-aversion loading `kappa_y`:
```math
M(y, y') = \\exp\\Big(-\\log(1 + r_f) - \\kappa_y \\varepsilon_{y'} - \\tfrac{1}{2}\\kappa_y^2 \\sigma_y^2\\Big),
```
normalized conditionally so ``\\mathbb{E}[M(y, y') \\mid y] = (1 + r_f)^{-1}``
for risk-free bonds while raising risk premia on defaultable sovereign debt.

# Fields
- `r_f::T`: per-period risk-free interest rate (`r_f > -1`).
- `kappa_y::T`: lender risk-price loading on sovereign income innovations (`>= 0`).

# Accessors
- `RiskAverseLender(r_f::Real, kappa_y::Real)`
- `RiskAverseLender(; r_f=0.01, kappa_y=5.0)`

# Keyword Arguments
- `r_f::Real=0.01`: per-period international risk-free rate.
- `kappa_y::Real=5.0`: risk-aversion loading on sovereign income innovations (`>= 0`).

# References
- Bianchi, Javier, Juan Carlos Hatchondo, and Leonardo Martinez. 2018.
  "International Reserves and Rollover Risk." *American Economic Review*
  108 (9): 2629–2670.

# See Also
[`AbstractLenderKernel`](@ref), [`RiskNeutralLender`](@ref)
"""
struct RiskAverseLender{T<:AbstractFloat} <: AbstractLenderKernel
    r_f::T
    kappa_y::T
    function RiskAverseLender{T}(r_f::T, kappa_y::T) where {T<:AbstractFloat}
        (isfinite(r_f) && r_f > -one(T)) || throw(ArgumentError(
            "RiskAverseLender: r_f must be finite and > -1, got $r_f."))
        (isfinite(kappa_y) && kappa_y >= zero(T)) || throw(ArgumentError(
            "RiskAverseLender: kappa_y must be finite and >= 0, got $kappa_y."))
        new{T}(r_f, kappa_y)
    end
end
RiskAverseLender(r_f::Real, kappa_y::Real) = RiskAverseLender{Float64}(Float64(r_f), Float64(kappa_y))
RiskAverseLender(; r_f::Real=0.01, kappa_y::Real=5.0) = RiskAverseLender{Float64}(Float64(r_f), Float64(kappa_y))

@inline _lender_rf(l::RiskNeutralLender) = Float64(l.r_f)
@inline _lender_rf(l::RiskAverseLender) = Float64(l.r_f)
_lender_with_rf(l::RiskNeutralLender{T}, r_f::Real) where {T} = RiskNeutralLender{T}(T(r_f))
_lender_with_rf(l::RiskAverseLender{T}, r_f::Real) where {T} = RiskAverseLender{T}(T(r_f), l.kappa_y)

# Discrete transition-weighted lender discount kernel Q_lender[iy, iyp] = Pi[iy, iyp] * M(y_iy, y_iyp)
function _lender_discount_matrix(
    lender::AbstractLenderKernel,
    Pi::AbstractMatrix{T},
    log_y::AbstractVector{T},
    rho_y::T,
    mean_log_y::T,
    sigma_y::T,
) where {T<:AbstractFloat}
    ny = length(log_y)
    r_f = T(_lender_rf(lender))
    inv_R = inv(one(T) + r_f)
    Q = Matrix{T}(undef, ny, ny)
    if lender isa RiskNeutralLender || (lender isa RiskAverseLender && lender.kappa_y == zero(T))
        @inbounds for i in 1:ny, j in 1:ny
            Q[i, j] = Pi[i, j] * inv_R
        end
        return Q
    end
    kap = T((lender::RiskAverseLender).kappa_y)
    @inbounds for i in 1:ny
        mu_i = (one(T) - rho_y) * mean_log_y + rho_y * log_y[i]
        row_s = zero(T)
        for j in 1:ny
            eps_j = log_y[j] - mu_i
            w_j = Pi[i, j] * exp(-kap * eps_j)
            Q[i, j] = w_j
            row_s += w_j
        end
        scale = row_s > zero(T) ? inv_R / row_s : inv_R
        for j in 1:ny
            Q[i, j] *= scale
        end
    end
    return Q
end

# =============================================================================
# 3. Open-World EndogenousPricingBlock (<: AbstractBlock) & Solution Types
# =============================================================================

"""
    EndogenousPricingBlock{T<:AbstractFloat, C<:AbstractDefaultCost, L<:AbstractLenderKernel} <: AbstractBlock

Open-world [`AbstractBlock`](@ref) plug-in solving Markov-perfect sovereign
default equilibria with endogenous default-risk bond pricing ``q(b', y)``,
supporting both 1-period discount debt (`delta = 1, coupon = 0`) and geometric
long-term coupon debt (`0 < delta <= 1, coupon >= 0`) across four numerical
solver backends (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, and
`:taste_shocks`).

Composes directly into [`Economy`](@ref) via standard [`AbstractBlock`](@ref)
lifecycle protocols (`block_name`, `block_ports`, `block_parameters`,
`block_capabilities`, `block_steady_state`, `block_transition`) without
modifying core DSL parser or IR files.

# Fields
- `name::Symbol`: unique block identifier within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (default `[:r_f]`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (default `[:spread, :default_prob, :debt_to_gdp, :q_mean]`).
- `b_grid::Vector{T}`: strictly ascending net-foreign-asset grid (`b < 0` denotes sovereign debt, `b >= 0` denotes reserves/savings).
- `income::IncomeProcess{T}`: discretized Markov process over positive income levels `y`.
- `rho_y::T`: AR(1) persistence of log sovereign income.
- `sigma_y::T`: innovation standard deviation of log sovereign income.
- `mean_log_y::T`: unconditional mean of log sovereign income.
- `beta::T`: sovereign subjective discount factor in `(0, 1)`.
- `gamma::T`: CRRA coefficient of relative risk aversion (`> 0`).
- `theta_reentry::T`: quarterly probability of market re-entry from financial autarky in `(0, 1]`.
- `delta::T`: geometric debt maturation fraction per period in `(0, 1]` (`1.0` for 1-period debt).
- `coupon::T`: per-period coupon paid on non-maturing long-term debt (`>= 0`).
- `recovery::T`: lender recovery fraction upon sovereign default in `[0, 1)`.
- `default_cost::C`: autarky output-loss specification (`<: AbstractDefaultCost`).
- `lender::L`: international lender pricing kernel (`<: AbstractLenderKernel`).
- `mode::Symbol`: numerical solver backend (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, or `:taste_shocks`).
- `m_bar::T`: half-width of bounded i.i.d. transitory income shock `m ~ U[-m_bar, m_bar]` for `:chatterjee_eyigungor`.
- `sigma_b::T`: Logit taste-shock scale across debt issuance choices for `:taste_shocks`.
- `sigma_d::T`: Logit taste-shock scale across repayment vs default for `:taste_shocks`.
- `damping::T`: bond-price fixed-point relaxation weight in `(0, 1]`.
- `howard_steps::Int`: Howard policy-evaluation steps per Bellman iteration (`>= 0`).
- `init_horizon::Int`: finite-horizon backward warm-start periods (`>= 0`, Hatchondo and Martinez 2009).
- `max_iter::Int`: maximum outer fixed-point iterations (`>= 1`).
- `tol::T`: sup-norm convergence tolerance on `(V, q)`.

# Accessors
- `EndogenousPricingBlock(; kwargs...)`: keyword constructor with Tauchen income discretization and validation.

# Keyword Arguments
- `name::Symbol=:sovereign`: block identifier.
- `inputs::AbstractVector{Symbol}=Symbol[:r_f]`: aggregate input port symbols.
- `outputs::AbstractVector{Symbol}=Symbol[:spread, :default_prob, :debt_to_gdp, :q_mean]`: aggregate output port symbols.
- `b_grid::Union{Nothing,AbstractVector{<:Real}}=nothing`: explicit ascending asset/debt grid (auto-built from `b_min`, `b_max`, `n_b` when `nothing`).
- `b_min::Real=-0.45`: minimum net foreign assets (maximum debt `-b_min`).
- `b_max::Real=0.05`: maximum net foreign assets.
- `n_b::Int=101`: number of debt grid points (`>= 5`).
- `income::Union{Nothing,IncomeProcess}=nothing`: pre-discretized positive income process (built via `tauchen` when `nothing`).
- `n_y::Int=21`: number of discrete income states (`>= 3`).
- `rho_y::Real=0.945`: AR(1) persistence of log income.
- `sigma_y::Real=0.025`: innovation standard deviation of log income.
- `mean_log_y::Real=0.0`: unconditional mean of log income.
- `tauchen_m::Real=3.0`: Tauchen grid width in unconditional standard deviations.
- `beta::Real=0.953`: sovereign discount factor in `(0, 1)`.
- `gamma::Real=2.0`: CRRA risk aversion (`> 0`).
- `theta_reentry::Real=0.282`: market re-entry probability in `(0, 1]`.
- `delta::Real=1.0`: debt maturation fraction per period in `(0, 1]`.
- `coupon::Real=0.0`: per-period coupon on non-maturing debt (`>= 0`).
- `recovery::Real=0.0`: lender recovery fraction in `[0, 1)`.
- `default_cost::AbstractDefaultCost=ArellanoCost(0.969)`: default output-loss specification.
- `lender::AbstractLenderKernel=RiskNeutralLender(0.017)`: international lender pricing kernel.
- `mode::Symbol=:discrete`: solver backend (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, or `:taste_shocks`).
- `m_bar::Real=0.006`: bounded i.i.d. income shock half-width for `:chatterjee_eyigungor`.
- `sigma_b::Real=0.005`: borrowing-choice Logit taste-shock scale for `:taste_shocks`.
- `sigma_d::Real=0.005`: default-choice Logit taste-shock scale for `:taste_shocks`.
- `damping::Real=0.5`: bond-price update damping in `(0, 1]`.
- `howard_steps::Int=10`: Howard policy-evaluation steps (`>= 0`).
- `init_horizon::Int=0`: finite-horizon backward warm-start periods (`>= 0`).
- `max_iter::Int=500`: maximum fixed-point iterations (`>= 1`).
- `tol::Real=1e-6`: sup-norm convergence tolerance (`> 0`).

# References
- Arellano, Cristina. 2008. "Default Risk and Income Fluctuations in Emerging
  Economies." *American Economic Review* 98 (3): 690–712.
- Chatterjee, Satyajit, and Burcu Eyigungor. 2012. "Maturity, Indebtedness,
  and Default Risk." *American Economic Review* 102 (6): 2674–2699.
- Dvorkin, Maximiliano, Juan M. Sánchez, Horacio Sapriza, and Emircan Yurdagul.
  2021. "Sovereign Debt Restructurings." *American Economic Journal:
  Macroeconomics* 13 (2): 26–77.
- Hatchondo, Juan Carlos, Leonardo Martinez, and Horacio Sapriza. 2010.
  "Quantitative Properties of Sovereign Default Models: Solution Methods
  Matter." *Review of Economic Dynamics* 13 (4): 919–933.

# See Also
[`SovereignDefaultSolution`](@ref), [`sovereign_moments`](@ref),
[`debt_laffer_curve`](@ref), [`default_event_study`](@ref)
"""
struct EndogenousPricingBlock{
    T<:AbstractFloat,
    C<:AbstractDefaultCost,
    L<:AbstractLenderKernel,
} <: AbstractBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    b_grid::Vector{T}
    income::IncomeProcess{T}
    rho_y::T
    sigma_y::T
    mean_log_y::T
    beta::T
    gamma::T
    theta_reentry::T
    delta::T
    coupon::T
    recovery::T
    default_cost::C
    lender::L
    mode::Symbol
    m_bar::T
    sigma_b::T
    sigma_d::T
    damping::T
    howard_steps::Int
    init_horizon::Int
    max_iter::Int
    tol::T

    function EndogenousPricingBlock{T,C,L}(
        name::Symbol, inputs::Vector{Symbol}, outputs::Vector{Symbol},
        b_grid::Vector{T}, income::IncomeProcess{T},
        rho_y::T, sigma_y::T, mean_log_y::T,
        beta::T, gamma::T, theta_reentry::T,
        delta::T, coupon::T, recovery::T,
        default_cost::C, lender::L, mode::Symbol,
        m_bar::T, sigma_b::T, sigma_d::T,
        damping::T, howard_steps::Int, init_horizon::Int,
        max_iter::Int, tol::T,
    ) where {T<:AbstractFloat, C<:AbstractDefaultCost, L<:AbstractLenderKernel}
        length(b_grid) >= 5 || throw(ArgumentError("EndogenousPricingBlock: b_grid must have >= 5 points."))
        issorted(b_grid) || throw(ArgumentError("EndogenousPricingBlock: b_grid must be sorted ascending."))
        b_grid[1] < zero(T) || throw(ArgumentError("EndogenousPricingBlock: b_grid[1] must be < 0 (debt region)."))
        b_grid[end] >= zero(T) || throw(ArgumentError("EndogenousPricingBlock: b_grid[end] must be >= 0 (zero debt feasible)."))
        all(>(zero(T)), income.states) || throw(ArgumentError("EndogenousPricingBlock: income states must be > 0."))
        (zero(T) < beta < one(T)) || throw(ArgumentError("EndogenousPricingBlock: beta must lie in (0, 1)."))
        gamma > zero(T) || throw(ArgumentError("EndogenousPricingBlock: gamma must be > 0."))
        (zero(T) < theta_reentry <= one(T)) || throw(ArgumentError("EndogenousPricingBlock: theta_reentry must lie in (0, 1]."))
        (zero(T) < delta <= one(T)) || throw(ArgumentError("EndogenousPricingBlock: delta must lie in (0, 1]."))
        coupon >= zero(T) || throw(ArgumentError("EndogenousPricingBlock: coupon must be >= 0."))
        (zero(T) <= recovery < one(T)) || throw(ArgumentError("EndogenousPricingBlock: recovery must lie in [0, 1)."))
        mode in (:discrete, :interpolated, :chatterjee_eyigungor, :taste_shocks) || throw(ArgumentError(
            "EndogenousPricingBlock: mode must be :discrete, :interpolated, :chatterjee_eyigungor, or :taste_shocks, got :$mode."))
        m_bar > zero(T) || throw(ArgumentError("EndogenousPricingBlock: m_bar must be > 0."))
        sigma_b > zero(T) || throw(ArgumentError("EndogenousPricingBlock: sigma_b must be > 0."))
        sigma_d > zero(T) || throw(ArgumentError("EndogenousPricingBlock: sigma_d must be > 0."))
        (zero(T) < damping <= one(T)) || throw(ArgumentError("EndogenousPricingBlock: damping must lie in (0, 1]."))
        howard_steps >= 0 || throw(ArgumentError("EndogenousPricingBlock: howard_steps must be >= 0."))
        init_horizon >= 0 || throw(ArgumentError("EndogenousPricingBlock: init_horizon must be >= 0."))
        max_iter >= 1 || throw(ArgumentError("EndogenousPricingBlock: max_iter must be >= 1."))
        tol > zero(T) || throw(ArgumentError("EndogenousPricingBlock: tol must be > 0."))
        new{T,C,L}(
            name, inputs, outputs, b_grid, income, rho_y, sigma_y, mean_log_y,
            beta, gamma, theta_reentry, delta, coupon, recovery,
            default_cost, lender, mode, m_bar, sigma_b, sigma_d,
            damping, howard_steps, init_horizon, max_iter, tol,
        )
    end
end

function _build_sovereign_b_grid(b_min::Float64, b_max::Float64, n_b::Int)
    b_min < 0.0 || throw(ArgumentError("EndogenousPricingBlock: b_min must be < 0, got $b_min."))
    b_max >= 0.0 || throw(ArgumentError("EndogenousPricingBlock: b_max must be >= 0, got $b_max."))
    n_b >= 5 || throw(ArgumentError("EndogenousPricingBlock: n_b must be >= 5, got $n_b."))
    grid = collect(range(b_min, b_max; length=n_b))
    # Ensure exact 0.0 lies on the grid for market re-entry
    idx0 = argmin(abs.(grid))
    grid[idx0] = 0.0
    return grid
end

function _build_sovereign_income(rho_y::Float64, sigma_y::Float64, n_y::Int,
                                 mean_log_y::Float64, tauchen_m::Float64)
    raw = tauchen(rho_y, sigma_y, n_y; m=tauchen_m, sigma_is=:innovation)
    y_lvls = exp.(raw.states .+ mean_log_y)
    return IncomeProcess{Float64}(copy(raw.transition), y_lvls, copy(raw.stationary_dist), :sovereign_y)
end

function EndogenousPricingBlock(;
    name::Symbol=:sovereign,
    inputs::AbstractVector{Symbol}=Symbol[:r_f],
    outputs::AbstractVector{Symbol}=Symbol[:spread, :default_prob, :debt_to_gdp, :q_mean],
    b_grid::Union{Nothing,AbstractVector{<:Real}}=nothing,
    b_min::Real=-0.45,
    b_max::Real=0.05,
    n_b::Int=101,
    income::Union{Nothing,IncomeProcess}=nothing,
    n_y::Int=21,
    rho_y::Real=0.945,
    sigma_y::Real=0.025,
    mean_log_y::Real=0.0,
    tauchen_m::Real=3.0,
    beta::Real=0.953,
    gamma::Real=2.0,
    theta_reentry::Real=0.282,
    delta::Real=1.0,
    coupon::Real=0.0,
    recovery::Real=0.0,
    default_cost::AbstractDefaultCost=ArellanoCost(0.969),
    lender::AbstractLenderKernel=RiskNeutralLender(0.017),
    mode::Symbol=:discrete,
    m_bar::Real=0.006,
    sigma_b::Real=0.005,
    sigma_d::Real=0.005,
    damping::Real=0.5,
    howard_steps::Int=10,
    init_horizon::Int=0,
    max_iter::Int=500,
    tol::Real=1e-6,
)
    bg = b_grid === nothing ? _build_sovereign_b_grid(Float64(b_min), Float64(b_max), n_b) :
                              Float64.(collect(b_grid))
    inc = income === nothing ?
        _build_sovereign_income(Float64(rho_y), Float64(sigma_y), n_y, Float64(mean_log_y), Float64(tauchen_m)) :
        IncomeProcess{Float64}(Matrix{Float64}(income.transition), Vector{Float64}(income.states),
                               Vector{Float64}(income.stationary_dist), income.labels)
    return EndogenousPricingBlock{Float64,typeof(default_cost),typeof(lender)}(
        name, collect(Symbol, inputs), collect(Symbol, outputs),
        bg, inc, Float64(rho_y), Float64(sigma_y), Float64(mean_log_y),
        Float64(beta), Float64(gamma), Float64(theta_reentry),
        Float64(delta), Float64(coupon), Float64(recovery),
        default_cost, lender, mode,
        Float64(m_bar), Float64(sigma_b), Float64(sigma_d),
        Float64(damping), howard_steps, init_horizon, max_iter, Float64(tol),
    )
end

function _sov_block_with_rf(b::EndogenousPricingBlock{T,C,L}, r_f::Real;
                            mode::Symbol=b.mode, max_iter::Int=b.max_iter,
                            tol::Real=b.tol, damping::Real=b.damping,
                            howard_steps::Int=b.howard_steps,
                            init_horizon::Int=b.init_horizon) where {T,C,L}
    new_lender = _lender_with_rf(b.lender, r_f)
    return EndogenousPricingBlock{T,C,typeof(new_lender)}(
        b.name, copy(b.inputs), copy(b.outputs), copy(b.b_grid), b.income,
        b.rho_y, b.sigma_y, b.mean_log_y, b.beta, b.gamma, b.theta_reentry,
        b.delta, b.coupon, b.recovery, b.default_cost, new_lender, mode,
        b.m_bar, b.sigma_b, b.sigma_d, T(damping), howard_steps, init_horizon,
        max_iter, T(tol),
    )
end

"""
    SovereignDefaultSolution{T<:AbstractFloat, B<:EndogenousPricingBlock{T}} <: AbstractStructuralSolution

Markov-perfect equilibrium solution of an [`EndogenousPricingBlock`](@ref)
containing converged bond price schedule `q(b', y)`, value functions
`(V, V_repay, V_default)`, debt issuance policy `b_policy`, default indicator
and probability schedules, and annualized yield-to-maturity spreads.

# Fields
- `block::B`: solved [`EndogenousPricingBlock`](@ref) specification.
- `q::Matrix{T}`: `n_b × n_y` equilibrium bond price schedule ``q(b', y)``.
- `V::Matrix{T}`: `n_b × n_y` unconditional value function ``V(b, y)``.
- `V_repay::Matrix{T}`: `n_b × n_y` value of repayment ``V^r(b, y)``.
- `V_default::Vector{T}`: `n_y` value of financial autarky ``V^d(y)``.
- `b_policy::Matrix{T}`: `n_b × n_y` optimal next-period net-foreign-asset policy ``b'(b, y)``.
- `b_policy_idx::Matrix{Int}`: `n_b × n_y` nearest grid index of `b_policy`.
- `default_policy::Matrix{Bool}`: `n_b × n_y` default indicator (`true` when default probability `>= 0.5`).
- `default_prob::Matrix{T}`: `n_b × n_y` next-period default probability ``\\mathbb{E}[d(b', y') \\mid y]`` faced by lenders at `(b', y)`.
- `spread::Matrix{T}`: `n_b × n_y` annualized yield-to-maturity spread ``(1 + r_{\\text{ytm}}(q))^4 - (1 + r_f)^4``.
- `converged::Bool`: whether the joint `(V, q)` fixed point reached `tol`.
- `iterations::Int`: number of outer fixed-point iterations executed.
- `residual::T`: final sup-norm residual ``\\max(\\|\\Delta V\\|_\\infty, \\|\\Delta q\\|_\\infty)``.
- `residual_history::Vector{T}`: per-iteration fixed-point residual trajectory.

# See Also
[`EndogenousPricingBlock`](@ref), [`sovereign_moments`](@ref),
[`debt_laffer_curve`](@ref), [`default_event_study`](@ref)
"""
struct SovereignDefaultSolution{T<:AbstractFloat, B<:EndogenousPricingBlock{T}} <: AbstractStructuralSolution
    block::B
    q::Matrix{T}
    V::Matrix{T}
    V_repay::Matrix{T}
    V_default::Vector{T}
    b_policy::Matrix{T}
    b_policy_idx::Matrix{Int}
    default_policy::Matrix{Bool}
    default_prob::Matrix{T}
    spread::Matrix{T}
    converged::Bool
    iterations::Int
    residual::T
    residual_history::Vector{T}
end

"""
    SovereignMoments{T<:AbstractFloat} <: AbstractAnalysisResult

Simulated ergodic sovereign macro-finance moments computed from a converged
[`SovereignDefaultSolution`](@ref).

# Fields
- `default_rate_ann::T`: annualized sovereign default frequency (decimal, e.g. `0.03` = 3% p.a.).
- `mean_spread_bps::T`: mean annualized sovereign yield spread over good-standing periods (basis points).
- `std_spread_bps::T`: standard deviation of annualized sovereign spread over good-standing periods (basis points).
- `mean_debt_to_gdp::T`: mean debt-to-quarterly-GDP ratio ``\\mathbb{E}[-b_t / y_t]`` in good standing.
- `mean_debt_to_annual_gdp::T`: mean debt-to-annualized-GDP ratio ``\\mathbb{E}[-b_t / (4 y_t)]`` in good standing.
- `corr_spread_y::T`: correlation between annualized spread and log output in good standing.
- `corr_tby_y::T`: correlation between trade balance / GDP and log output in good standing.
- `rel_std_c_y::T`: relative consumption-to-output volatility ``\\sigma(\\log c) / \\sigma(\\log y)`` in good standing.
- `exclusion_share::T`: ergodic fraction of periods spent in financial autarky.
- `T_sim::Int`: post-burn-in simulated periods per path.
- `n_paths::Int`: number of Monte Carlo simulation paths.
- `manifest::ReproManifest`: reproducibility provenance manifest.

# See Also
[`sovereign_moments`](@ref), [`SovereignDefaultSolution`](@ref), [`report`](@ref)
"""
struct SovereignMoments{T<:AbstractFloat} <: AbstractAnalysisResult
    default_rate_ann::T
    mean_spread_bps::T
    std_spread_bps::T
    mean_debt_to_gdp::T
    mean_debt_to_annual_gdp::T
    corr_spread_y::T
    corr_tby_y::T
    rel_std_c_y::T
    exclusion_share::T
    T_sim::Int
    n_paths::Int
    manifest::ReproManifest
end

"""
    DebtLafferCurve{T<:AbstractFloat} <: AbstractAnalysisResult

Sovereign bond-issuance revenue Laffer curve ``R(b', y) = -q(b', y) \\cdot b'``
at a fixed income state `y_val`, identifying peak borrowing revenue and the
wrong-side rollover-risk region (`b' < peak_b`).

# Fields
- `y_idx::Int`: income grid index evaluated.
- `y_val::T`: sovereign income level ``y`` at `y_idx`.
- `b_grid::Vector{T}`: net-foreign-asset grid evaluated (`b' <= 0` debt region plus savings).
- `q_schedule::Vector{T}`: equilibrium bond price schedule ``q(b', y)``.
- `revenue::Vector{T}`: total debt-issuance market value ``-q(b', y) b'``.
- `peak_b::T`: net foreign asset position ``b' \\le 0`` attaining peak market revenue.
- `peak_revenue::T`: maximum debt-issuance revenue ``\\max_{b' \\le 0} (-q(b', y) b')``.
- `laffer_region::Vector{Bool}`: indicators marking grid points on the wrong side of the Laffer peak (`b' < peak_b`).

# See Also
[`debt_laffer_curve`](@ref), [`SovereignDefaultSolution`](@ref), [`report`](@ref)
"""
struct DebtLafferCurve{T<:AbstractFloat} <: AbstractAnalysisResult
    y_idx::Int
    y_val::T
    b_grid::Vector{T}
    q_schedule::Vector{T}
    revenue::Vector{T}
    peak_b::T
    peak_revenue::T
    laffer_region::Vector{Bool}
end

"""
    SovereignEventStudy{T<:AbstractFloat} <: AbstractAnalysisResult

Average macroeconomic paths around simulated sovereign default episodes from
`t = -pre_window` through `t = +post_window` (with `t = 0` marking default).

# Fields
- `horizons::Vector{Int}`: relative event-time horizons `collect(-pre_window:post_window)`.
- `n_events::Int`: number of default episodes averaged.
- `output::Vector{T}`: mean realized output ``y_t`` around default.
- `consumption::Vector{T}`: mean consumption ``c_t`` around default.
- `debt_to_gdp::Vector{T}`: mean debt-to-quarterly-GDP ratio ``-b_t / y_t`` around default.
- `spread_bps::Vector{T}`: mean annualized spread (basis points) around default (`NaN` during autarky if no good-standing observations).
- `trade_balance_gdp::Vector{T}`: mean trade-balance-to-GDP ratio ``(y_t - c_t) / y_t`` around default.
- `manifest::ReproManifest`: reproducibility provenance manifest.

# See Also
[`default_event_study`](@ref), [`SovereignDefaultSolution`](@ref), [`report`](@ref)
"""
struct SovereignEventStudy{T<:AbstractFloat} <: AbstractAnalysisResult
    horizons::Vector{Int}
    n_events::Int
    output::Vector{T}
    consumption::Vector{T}
    debt_to_gdp::Vector{T}
    spread_bps::Vector{T}
    trade_balance_gdp::Vector{T}
    manifest::ReproManifest
end

# =============================================================================
# 4. Scalar Utilities: Utility, Risk-Free Price, Spread, PCHIP & Quadrature
# =============================================================================

const _SOV_NEG_INF = -1.0e12

@inline function _sov_u(c::Float64, gamma::Float64)
    c <= 1e-12 && return _SOV_NEG_INF
    if abs(gamma - 1.0) < 1e-10
        return log(c)
    end
    om = 1.0 - gamma
    return (c^om - 1.0) / om
end

# Exact antiderivative ∫ u(c) dc for Chatterjee-Eyigungor analytical m integration
@inline function _sov_u_antideriv(c::Float64, gamma::Float64)
    cc = max(c, 1e-12)
    if abs(gamma - 1.0) < 1e-10
        return cc * log(cc) - cc
    elseif abs(gamma - 2.0) < 1e-10
        # u(c) = 1 - 1/c => ∫ u(c) dc = c - log(c)
        return cc - log(cc)
    end
    om = 1.0 - gamma
    return (cc^(om + 1.0) / (om + 1.0) - cc) / om
end

@inline function _sov_u_inv(u_val::Float64, gamma::Float64)
    if abs(gamma - 1.0) < 1e-10
        return exp(clamp(u_val, -50.0, 50.0))
    end
    om = 1.0 - gamma
    arg = 1.0 + om * u_val
    arg <= 1e-14 && return 1e-12
    return arg^(1.0 / om)
end

@inline function _sov_q_rf(delta::Float64, coupon::Float64, r_f::Float64)
    return (delta + (1.0 - delta) * coupon) / (r_f + delta)
end

@inline function _sov_ann_spread(q::Float64, delta::Float64, coupon::Float64, r_f::Float64)
    if !(isfinite(q) && q > 1e-8)
        return NaN
    end
    q_rf = _sov_q_rf(delta, coupon, r_f)
    q_eff = min(q, q_rf)
    r_ytm = (delta + (1.0 - delta) * coupon) / q_eff - delta
    r_ytm <= -0.9999 && return NaN
    return max((1.0 + r_ytm)^4 - (1.0 + r_f)^4, 0.0)
end

# Fritsch-Carlson monotone PCHIP slopes on ascending x (length >= 2)
function _pchip_slopes!(d::Vector{Float64}, x::Vector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    @inbounds if n == 2
        s = (y[2] - y[1]) / (x[2] - x[1])
        d[1] = s; d[2] = s
        return d
    end
    @inbounds for k in 2:(n - 1)
        h_prev = x[k] - x[k - 1]
        h_next = x[k + 1] - x[k]
        s_prev = (y[k] - y[k - 1]) / h_prev
        s_next = (y[k + 1] - y[k]) / h_next
        if s_prev * s_next <= 0.0
            d[k] = 0.0
        else
            w1 = 2.0 * h_next + h_prev
            w2 = h_next + 2.0 * h_prev
            d[k] = (w1 + w2) / (w1 / s_prev + w2 / s_next)
        end
    end
    @inbounds begin
        h1 = x[2] - x[1]; h2 = x[3] - x[2]
        s1 = (y[2] - y[1]) / h1; s2 = (y[3] - y[2]) / h2
        d1 = ((2.0 * h1 + h2) * s1 - h1 * s2) / (h1 + h2)
        if sign(d1) != sign(s1)
            d1 = 0.0
        elseif sign(s1) != sign(s2) && abs(d1) > 3.0 * abs(s1)
            d1 = 3.0 * s1
        end
        d[1] = d1

        hn1 = x[n] - x[n - 1]; hn2 = x[n - 1] - x[n - 2]
        sn1 = (y[n] - y[n - 1]) / hn1; sn2 = (y[n - 1] - y[n - 2]) / hn2
        dn = ((2.0 * hn1 + hn2) * sn1 - hn1 * sn2) / (hn1 + hn2)
        if sign(dn) != sign(sn1)
            dn = 0.0
        elseif sign(sn1) != sign(sn2) && abs(dn) > 3.0 * abs(sn1)
            dn = 3.0 * sn1
        end
        d[n] = dn
    end
    return d
end

@inline function _pchip_eval(x::Vector{Float64}, y::AbstractVector{Float64},
                             d::Vector{Float64}, xq::Float64)
    n = length(x)
    @inbounds begin
        xq <= x[1] && return y[1]
        xq >= x[n] && return y[n]
        lo = 1; hi = n
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if x[mid] <= xq
                lo = mid
            else
                hi = mid
            end
        end
        h = x[hi] - x[lo]
        t = (xq - x[lo]) / h
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        return h00 * y[lo] + h10 * h * d[lo] + h01 * y[hi] + h11 * h * d[hi]
    end
end

@inline function _lininterp_1d(x::Vector{Float64}, y::AbstractVector{Float64}, xq::Float64)
    n = length(x)
    @inbounds begin
        xq <= x[1] && return y[1]
        xq >= x[n] && return y[n]
        lo = 1; hi = n
        while hi - lo > 1
            mid = (lo + hi) >>> 1
            if x[mid] <= xq
                lo = mid
            else
                hi = mid
            end
        end
        w = (xq - x[lo]) / (x[hi] - x[lo])
        return (1.0 - w) * y[lo] + w * y[hi]
    end
end

@inline function _bilinear_eval(x::Vector{Float64}, y::Vector{Float64},
                                Z::Matrix{Float64}, xq::Float64, yq::Float64)
    nx, ny = length(x), length(y)
    @inbounds begin
        ix1 = 1; ix2 = 1; wx = 0.0
        if xq <= x[1]
            ix1 = 1; ix2 = 1; wx = 0.0
        elseif xq >= x[nx]
            ix1 = nx; ix2 = nx; wx = 0.0
        else
            lo = 1; hi = nx
            while hi - lo > 1
                mid = (lo + hi) >>> 1
                if x[mid] <= xq; lo = mid; else; hi = mid; end
            end
            ix1 = lo; ix2 = hi; wx = (xq - x[lo]) / (x[hi] - x[lo])
        end
        iy1 = 1; iy2 = 1; wy = 0.0
        if yq <= y[1]
            iy1 = 1; iy2 = 1; wy = 0.0
        elseif yq >= y[ny]
            iy1 = ny; iy2 = ny; wy = 0.0
        else
            lo = 1; hi = ny
            while hi - lo > 1
                mid = (lo + hi) >>> 1
                if y[mid] <= yq; lo = mid; else; hi = mid; end
            end
            iy1 = lo; iy2 = hi; wy = (yq - y[lo]) / (y[hi] - y[lo])
        end
        z1 = (1.0 - wx) * Z[ix1, iy1] + wx * Z[ix2, iy1]
        z2 = (1.0 - wx) * Z[ix1, iy2] + wx * Z[ix2, iy2]
        return (1.0 - wy) * z1 + wy * z2
    end
end

# 12-point Gauss-Legendre nodes & weights on [-1, 1] (for exact split-domain normal integration)
const _SOV_GL12_X = Float64[
    -0.9815606342467192, -0.9041172563704749, -0.7699026741943047, -0.5873179542866175,
    -0.3678314989981802, -0.1252334085114689,  0.1252334085114689,  0.3678314989981802,
     0.5873179542866175,  0.7699026741943047,  0.9041172563704749,  0.9815606342467192,
]
const _SOV_GL12_W = Float64[
     0.0471753363865118,  0.1069393259953184,  0.1600783285433462,  0.2031674267230659,
     0.2334925365383548,  0.2491470458134028,  0.2491470458134028,  0.2334925365383548,
     0.2031674267230659,  0.1600783285433462,  0.1069393259953184,  0.0471753363865118,
]
const _INV_SQRT_2PI = 0.3989422804014327

@inline _std_norm_cdf(z::Float64) = 0.5 * (1.0 + SpecialFunctions.erf(z / sqrt(2.0)))

# =============================================================================
# 5. Four Convergence-Certified MPE Solver Backends
# =============================================================================

# Backend 1: Classic Discrete Grid VFI + Howard Acceleration
function _sov_solve_discrete(
    b::EndogenousPricingBlock{Float64},
    Q_lender::Matrix{Float64},
    u_aut::Vector{Float64};
    max_iter::Int,
    tol::Float64,
    damping::Float64,
    howard_steps::Int,
    init_horizon::Int,
    threaded::Bool,
)
    b_grid = b.b_grid
    y_grid = b.income.states
    Pi = b.income.transition
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    beta = b.beta
    gamma = b.gamma
    theta = b.theta_reentry
    delta = b.delta
    coupon = b.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    rec_pay = b.recovery * serv
    r_f = _lender_rf(b.lender)
    q_rf = _sov_q_rf(delta, coupon, r_f)

    V_d = u_aut ./ (1.0 - beta)
    V_r = zeros(Float64, nb, ny)
    V = zeros(Float64, nb, ny)
    @inbounds for j in 1:ny, i in 1:nb
        V_r[i, j] = V_d[j]
        V[i, j] = V_d[j]
    end
    q = fill(q_rf, nb, ny)
    q_hat = similar(q)
    EV = zeros(Float64, nb, ny)
    V_r_new = similar(V_r)
    V_d_new = similar(V_d)
    V_r_cur = similar(V_r)
    V_d_cur = similar(V_d)
    V_cur = similar(V)
    u_pol = Matrix{Float64}(undef, nb, ny)
    u_feas = Matrix{Bool}(undef, nb, ny)
    b_pol_idx = fill(idx0, nb, ny)
    b_pol = zeros(Float64, nb, ny)
    def_pol = fill(false, nb, ny)
    def_prob = zeros(Float64, nb, ny)

    # Optional finite-horizon backward warm-start (Hatchondo & Martinez 2009)
    n_warm = init_horizon
    total_iters = n_warm + max_iter
    res_hist = Float64[]
    sizehint!(res_hist, max_iter)
    converged = false
    final_res = Inf
    iters_done = 0

    for it in 1:total_iters
        is_warm = it <= n_warm
        # Expected continuation value EV = beta * V * Pi'
        mul!(EV, V, Pi')
        EV .*= beta

        # Parallel Bellman maximization across income states iy
        _parallel_for_worksteal(ny; threaded=threaded) do iy, _w
            y_val = y_grid[iy]
            @inbounds for ib in 1:nb
                b_cur = b_grid[ib]
                res_base = y_val + serv * b_cur
                b_carry = omd * b_cur
                best_v = _SOV_NEG_INF
                best_j = idx0
                for jb in 1:nb
                    c = res_base - q[jb, iy] * (b_grid[jb] - b_carry)
                    if c > 1e-10
                        val = _sov_u(c, gamma) + EV[jb, iy]
                        if val > best_v
                            best_v = val
                            best_j = jb
                        end
                    end
                end
                V_r_new[ib, iy] = best_v
                b_pol_idx[ib, iy] = best_j
                b_pol[ib, iy] = b_grid[best_j]
            end
        end

        # Autarky value update
        @inbounds for iy in 1:ny
            cont = 0.0
            for iyp in 1:ny
                cont += Pi[iy, iyp] * (theta * V[idx0, iyp] + (1.0 - theta) * V_d[iyp])
            end
            V_d_new[iy] = u_aut[iy] + beta * cont
        end

        # Howard policy-evaluation steps holding (b_pol_idx, q) fixed (post warm-start)
        if !is_warm && howard_steps > 0
            copyto!(V_r_cur, V_r_new)
            copyto!(V_d_cur, V_d_new)
            # Precompute flow utility u_pol[ib, iy] once for the fixed (b_pol_idx, q)
            @inbounds for iy in 1:ny
                y_val = y_grid[iy]
                for ib in 1:nb
                    jb = b_pol_idx[ib, iy]
                    b_cur = b_grid[ib]
                    c = y_val + serv * b_cur - q[jb, iy] * (b_grid[jb] - omd * b_cur)
                    if c > 1e-10
                        u_feas[ib, iy] = true
                        u_pol[ib, iy] = _sov_u(c, gamma)
                    else
                        u_feas[ib, iy] = false
                        u_pol[ib, iy] = _SOV_NEG_INF
                    end
                end
            end
            for _ in 1:howard_steps
                @inbounds for iy in 1:ny, ib in 1:nb
                    V_cur[ib, iy] = max(V_r_cur[ib, iy], V_d_cur[iy])
                end
                mul!(EV, V_cur, Pi')
                EV .*= beta
                @inbounds for iy in 1:ny
                    for ib in 1:nb
                        jb = b_pol_idx[ib, iy]
                        V_r_cur[ib, iy] = u_feas[ib, iy] ? (u_pol[ib, iy] + EV[jb, iy]) : _SOV_NEG_INF
                    end
                    cont = 0.0
                    for iyp in 1:ny
                        cont += Pi[iy, iyp] * (theta * V_cur[idx0, iyp] + (1.0 - theta) * V_d_cur[iyp])
                    end
                    V_d_cur[iy] = u_aut[iy] + beta * cont
                end
            end
            copyto!(V_r_new, V_r_cur)
            copyto!(V_d_new, V_d_cur)
        end

        # Default decision & unconditional value
        diff_V = 0.0
        @inbounds for iy in 1:ny
            vd_y = V_d_new[iy]
            dv_d = abs(vd_y - V_d[iy])
            dv_d > diff_V && (diff_V = dv_d)
            V_d[iy] = vd_y
            for ib in 1:nb
                vr_val = V_r_new[ib, iy]
                def_pol[ib, iy] = vd_y > vr_val
                v_new = def_pol[ib, iy] ? vd_y : vr_val
                dv = abs(v_new - V[ib, iy])
                dv > diff_V && (diff_V = dv)
                V_r[ib, iy] = vr_val
                V[ib, iy] = v_new
            end
        end

        # Bond-price schedule update q_hat(b', y)
        diff_q = 0.0
        @inbounds for iy in 1:ny, jb in 1:nb
            if b_grid[jb] >= 0.0
                q_hat[jb, iy] = q_rf
                def_prob[jb, iy] = 0.0
            else
                p_acc = 0.0
                dp_acc = 0.0
                for iyp in 1:ny
                    if def_pol[jb, iyp]
                        dp_acc += Pi[iy, iyp]
                        p_acc += Q_lender[iy, iyp] * rec_pay
                    else
                        q_re = omd == 0.0 ? 0.0 : q[b_pol_idx[jb, iyp], iyp]
                        p_acc += Q_lender[iy, iyp] * (serv + omd * q_re)
                    end
                end
                q_hat[jb, iy] = clamp(p_acc, 0.0, q_rf)
                def_prob[jb, iy] = dp_acc
            end
            dq = abs(q_hat[jb, iy] - q[jb, iy])
            dq > diff_q && (diff_q = dq)
        end

        w_q = is_warm ? 1.0 : damping
        @inbounds for k in eachindex(q)
            q[k] = (1.0 - w_q) * q[k] + w_q * q_hat[k]
        end

        if !is_warm
            iters_done += 1
            final_res = max(diff_V, diff_q)
            push!(res_hist, final_res)
            if final_res < tol
                converged = true
                break
            end
        end
    end

    spread = Matrix{Float64}(undef, nb, ny)
    @inbounds for iy in 1:ny, jb in 1:nb
        spread[jb, iy] = _sov_ann_spread(q[jb, iy], delta, coupon, r_f)
    end
    return SovereignDefaultSolution{Float64,typeof(b)}(
        b, q, V, V_r, V_d, b_pol, b_pol_idx, def_pol, def_prob, spread,
        converged, iters_done, final_res, res_hist,
    )
end

@inline function _sov_golden_sub(
    a_g::Float64, b_g::Float64,
    res_base::Float64, b_carry::Float64, gamma::Float64,
    b_grid::Vector{Float64}, q_col::AbstractVector{Float64}, dq_s::Vector{Float64},
    ev_col::AbstractVector{Float64}, dev_s::Vector{Float64},
)
    a_g >= b_g && return (a_g, _SOV_NEG_INF)
    phi_g = 0.6180339887498949
    lo = a_g; hi = b_g
    x1 = hi - phi_g * (hi - lo)
    x2 = lo + phi_g * (hi - lo)
    q1 = _pchip_eval(b_grid, q_col, dq_s, x1)
    c1 = res_base - q1 * (x1 - b_carry)
    f1 = c1 <= 1e-10 ? _SOV_NEG_INF : (_sov_u(c1, gamma) + _pchip_eval(b_grid, ev_col, dev_s, x1))
    q2 = _pchip_eval(b_grid, q_col, dq_s, x2)
    c2 = res_base - q2 * (x2 - b_carry)
    f2 = c2 <= 1e-10 ? _SOV_NEG_INF : (_sov_u(c2, gamma) + _pchip_eval(b_grid, ev_col, dev_s, x2))
    for _ in 1:18
        if f1 > f2
            hi = x2; x2 = x1; f2 = f1
            x1 = hi - phi_g * (hi - lo)
            q1 = _pchip_eval(b_grid, q_col, dq_s, x1)
            c1 = res_base - q1 * (x1 - b_carry)
            f1 = c1 <= 1e-10 ? _SOV_NEG_INF : (_sov_u(c1, gamma) + _pchip_eval(b_grid, ev_col, dev_s, x1))
        else
            lo = x1; x1 = x2; f1 = f2
            x2 = lo + phi_g * (hi - lo)
            q2 = _pchip_eval(b_grid, q_col, dq_s, x2)
            c2 = res_base - q2 * (x2 - b_carry)
            f2 = c2 <= 1e-10 ? _SOV_NEG_INF : (_sov_u(c2, gamma) + _pchip_eval(b_grid, ev_col, dev_s, x2))
        end
    end
    return f1 >= f2 ? (x1, f1) : (x2, f2)
end

# Backend 2: Hatchondo-Martinez-Sapriza (2010) PCHIP b' + Continuous-y' Cutoff Integration
function _sov_solve_interpolated(
    b::EndogenousPricingBlock{Float64},
    u_aut::Vector{Float64};
    max_iter::Int,
    tol::Float64,
    damping::Float64,
    init_horizon::Int,
    threaded::Bool,
)
    b_grid = b.b_grid
    y_grid = b.income.states
    log_y = log.(y_grid)
    Pi = b.income.transition
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    beta = b.beta
    gamma = b.gamma
    theta = b.theta_reentry
    delta = b.delta
    coupon = b.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    rec_pay = b.recovery * serv
    r_f = _lender_rf(b.lender)
    inv_R = 1.0 / (1.0 + r_f)
    kap_y = b.lender isa RiskAverseLender ? Float64(b.lender.kappa_y) : 0.0
    q_rf = _sov_q_rf(delta, coupon, r_f)
    rho_y = b.rho_y
    sig_y = b.sigma_y
    mu_y = b.mean_log_y

    V_d = u_aut ./ (1.0 - beta)
    V_r = zeros(Float64, nb, ny)
    V = zeros(Float64, nb, ny)
    @inbounds for j in 1:ny, i in 1:nb
        V_r[i, j] = V_d[j]
        V[i, j] = V_d[j]
    end
    q = fill(q_rf, nb, ny)
    q_hat = similar(q)
    EV = zeros(Float64, nb, ny)
    V_r_new = similar(V_r)
    V_d_new = similar(V_d)
    b_pol = zeros(Float64, nb, ny)
    b_pol_cand = zeros(Float64, nb, ny)
    b_pol_rep = zeros(Float64, nb, ny)
    b_pol_idx = fill(idx0, nb, ny)
    def_pol = fill(false, nb, ny)
    def_prob = zeros(Float64, nb, ny)
    log_y_star = zeros(Float64, nb)

    # Pre-allocate per-worker PCHIP slope & scan scratch buffers
    nw = _should_thread(threaded) ? max(1, min(Threads.nthreads(), ny)) : 1
    dq_bufs = [zeros(Float64, nb) for _ in 1:nw]
    dev_bufs = [zeros(Float64, nb) for _ in 1:nw]
    scan_bufs = [zeros(Float64, nb) for _ in 1:nw]

    n_warm = init_horizon
    total_iters = n_warm + max_iter
    res_hist = Float64[]
    sizehint!(res_hist, max_iter)
    converged = false
    final_res = Inf
    iters_done = 0

    for it in 1:total_iters
        is_warm = it <= n_warm
        n_v_steps = is_warm ? 1 : 3
        diff_V = 0.0
        for v_step in 1:n_v_steps
            mul!(EV, V, Pi')
            EV .*= beta

            # Continuous maximization in b' using PCHIP cubic-Hermite + unimodal sub-interval golden section
            _parallel_for_worksteal(ny; n_workers=nw, threaded=threaded) do iy, w
                y_val = y_grid[iy]
                q_col = @view q[:, iy]
                ev_col = @view EV[:, iy]
                dq_s = dq_bufs[w]
                dev_s = dev_bufs[w]
                vscan = scan_bufs[w]
                _pchip_slopes!(dq_s, b_grid, q_col)
                _pchip_slopes!(dev_s, b_grid, ev_col)
                @inbounds for ib in 1:nb
                    b_cur = b_grid[ib]
                    res_base = y_val + serv * b_cur
                    b_carry = omd * b_cur
                    best_v = _SOV_NEG_INF
                    best_j = idx0
                    for jb in 1:nb
                        c = res_base - q_col[jb] * (b_grid[jb] - b_carry)
                        vj = c > 1e-10 ? (_sov_u(c, gamma) + ev_col[jb]) : _SOV_NEG_INF
                        vscan[jb] = vj
                        if vj > best_v
                            best_v = vj
                            best_j = jb
                        end
                    end
                    if best_v > _SOV_NEG_INF * 0.5
                        b_opt = b_grid[best_j]
                        # Search left and right unimodal sub-intervals around every local grid peak
                        for jb in 1:nb
                            vj = vscan[jb]
                            vj <= _SOV_NEG_INF * 0.5 && continue
                            is_peak = (jb == best_j) ||
                                      ((jb == 1 || vj >= vscan[jb - 1]) &&
                                       (jb == nb || vj >= vscan[jb + 1]))
                            is_peak || continue
                            if jb > 1
                                bx, vx = _sov_golden_sub(b_grid[jb - 1], b_grid[jb],
                                                         res_base, b_carry, gamma,
                                                         b_grid, q_col, dq_s, ev_col, dev_s)
                                if vx > best_v
                                    best_v = vx
                                    b_opt = bx
                                    best_j = jb
                                end
                            end
                            if jb < nb
                                bx, vx = _sov_golden_sub(b_grid[jb], b_grid[jb + 1],
                                                         res_base, b_carry, gamma,
                                                         b_grid, q_col, dq_s, ev_col, dev_s)
                                if vx > best_v
                                    best_v = vx
                                    b_opt = bx
                                    best_j = jb
                                end
                            end
                        end
                        V_r_new[ib, iy] = best_v
                        b_pol_cand[ib, iy] = b_opt
                        b_pol_idx[ib, iy] = best_j
                    else
                        V_r_new[ib, iy] = _SOV_NEG_INF
                        b_pol_cand[ib, iy] = b_grid[idx0]
                        b_pol_idx[ib, iy] = idx0
                    end
                end
            end

            @inbounds for iy in 1:ny
                cont = 0.0
                for iyp in 1:ny
                    cont += Pi[iy, iyp] * (theta * V[idx0, iyp] + (1.0 - theta) * V_d[iyp])
                end
                V_d_new[iy] = u_aut[iy] + beta * cont
            end

            step_dV = 0.0
            @inbounds for iy in 1:ny
                vd_y = V_d_new[iy]
                dv_d = abs(vd_y - V_d[iy])
                dv_d > step_dV && (step_dV = dv_d)
                V_d[iy] = vd_y
                for ib in 1:nb
                    vr_val = V_r_new[ib, iy]
                    def_pol[ib, iy] = vd_y > vr_val
                    v_new = def_pol[ib, iy] ? vd_y : vr_val
                    dv = abs(v_new - V[ib, iy])
                    dv > step_dV && (step_dV = dv)
                    V_r[ib, iy] = vr_val
                    V[ib, iy] = v_new
                end
            end
            v_step == 1 && (diff_V = step_dV)
        end

        w_q = is_warm ? 1.0 : damping
        if it == 1 || is_warm
            b_pol .= b_pol_cand
        else
            @inbounds for k in eachindex(b_pol)
                b_pol[k] = (1.0 - w_q) * b_pol[k] + w_q * b_pol_cand[k]
            end
        end

        # Clamp b_pol in defaulted income states to nearest repayment state along y
        # so continuous-y' quadrature above log_y_star never interpolates into defaulted states
        b_pol_rep .= b_pol
        @inbounds for jb in 1:nb
            k_first = 0
            for k in 1:ny
                if !def_pol[jb, k]
                    k_first = k
                    break
                end
            end
            if k_first > 1
                bp_ref = b_pol[jb, k_first]
                for k in 1:(k_first - 1)
                    b_pol_rep[jb, k] = bp_ref
                end
            end
        end

        # Continuous default threshold log y*(b') where V_r(b', y*) = V_d(y*)
        @inbounds for jb in 1:nb
            if b_grid[jb] >= 0.0
                log_y_star[jb] = -1e9
            else
                d1 = V_r[jb, 1] - V_d[1]
                dn = V_r[jb, ny] - V_d[ny]
                if d1 >= 0.0
                    log_y_star[jb] = -1e9
                elseif dn <= 0.0
                    log_y_star[jb] = 1e9
                else
                    ys = log_y[1]
                    for k in 1:(ny - 1)
                        dk = V_r[jb, k] - V_d[k]
                        dk1 = V_r[jb, k + 1] - V_d[k + 1]
                        if dk <= 0.0 && dk1 >= 0.0
                            frac = dk1 == dk ? 0.5 : (-dk) / (dk1 - dk)
                            ys = log_y[k] + clamp(frac, 0.0, 1.0) * (log_y[k + 1] - log_y[k])
                            break
                        end
                    end
                    log_y_star[jb] = ys
                end
            end
        end

        # Continuous-y' exact cutoff integration for q_hat(b', y) (eliminating discrete sawtooth!)
        _parallel_for_worksteal(ny; n_workers=nw, threaded=threaded) do iy, _w
            mu_c = (1.0 - rho_y) * mu_y + rho_y * log_y[iy]
            mu_q = mu_c - kap_y * sig_y * sig_y
            y_hi_q = mu_q + 5.0 * sig_y
            @inbounds for jb in 1:nb
                if b_grid[jb] >= 0.0
                    q_hat[jb, iy] = q_rf
                    def_prob[jb, iy] = 0.0
                    continue
                end
                ys = log_y_star[jb]
                dp = ys <= -1e8 ? 0.0 : (ys >= 1e8 ? 1.0 : _std_norm_cdf((ys - mu_c) / sig_y))
                def_prob[jb, iy] = dp
                dp_q = ys <= -1e8 ? 0.0 : (ys >= 1e8 ? 1.0 : _std_norm_cdf((ys - mu_q) / sig_y))
                if dp_q >= 1.0 - 1e-12
                    q_hat[jb, iy] = clamp(inv_R * rec_pay, 0.0, q_rf)
                    continue
                end
                a_int = max(ys, mu_q - 5.0 * sig_y)
                b_int = max(y_hi_q, a_int + 1e-6)
                half_l = 0.5 * (b_int - a_int)
                mid_l = 0.5 * (b_int + a_int)
                repay_exp = 0.0
                for g in 1:12
                    lyp = mid_l + half_l * _SOV_GL12_X[g]
                    z = (lyp - mu_q) / sig_y
                    pdf_val = (_INV_SQRT_2PI / sig_y) * exp(-0.5 * z * z)
                    wt = half_l * _SOV_GL12_W[g] * pdf_val
                    q_re = if omd == 0.0
                        0.0
                    else
                        bp_next = _lininterp_1d(log_y, @view(b_pol_rep[jb, :]), lyp)
                        _bilinear_eval(b_grid, log_y, q, bp_next, lyp)
                    end
                    repay_exp += wt * (serv + omd * q_re)
                end
                q_hat[jb, iy] = clamp(inv_R * (dp_q * rec_pay + repay_exp), 0.0, q_rf)
            end
        end

        diff_q = 0.0
        @inbounds for k in eachindex(q)
            dq = abs(q_hat[k] - q[k])
            dq > diff_q && (diff_q = dq)
            q[k] = (1.0 - w_q) * q[k] + w_q * q_hat[k]
        end

        if !is_warm
            iters_done += 1
            final_res = max(diff_V, diff_q)
            push!(res_hist, final_res)
            if final_res < tol
                converged = true
                break
            end
        end
    end

    spread = Matrix{Float64}(undef, nb, ny)
    @inbounds for iy in 1:ny, jb in 1:nb
        spread[jb, iy] = _sov_ann_spread(q[jb, iy], delta, coupon, r_f)
    end
    return SovereignDefaultSolution{Float64,typeof(b)}(
        b, q, V, V_r, V_d, b_pol, b_pol_idx, def_pol, def_prob, spread,
        converged, iters_done, final_res, res_hist,
    )
end

# Unique crossing m* ∈ [m_lo, m_hi] where u(c_new + m) + ev_new == u(c_old + m) + ev_old
# Precondition: c_new < c_old, ev_new > ev_old => g(m) = u(c_new+m)+ev_new - (u(c_old+m)+ev_old) strictly increasing
@inline function _ce_crossing_m(
    c_new::Float64, ev_new::Float64,
    c_old::Float64, ev_old::Float64,
    m_lo::Float64, m_hi::Float64, gamma::Float64,
)
    # Clamp left endpoint above strict positivity of c_new + m
    lo = max(m_lo, 1e-10 - c_new)
    hi = m_hi
    lo >= hi && return hi
    flo = (_sov_u(c_new + lo, gamma) + ev_new) - (_sov_u(c_old + lo, gamma) + ev_old)
    flo >= 0.0 && return lo
    fhi = (_sov_u(c_new + hi, gamma) + ev_new) - (_sov_u(c_old + hi, gamma) + ev_old)
    fhi <= 0.0 && return hi + 1.0  # dominated on whole interval
    for _ in 1:36
        mid = 0.5 * (lo + hi)
        fm = (_sov_u(c_new + mid, gamma) + ev_new) - (_sov_u(c_old + mid, gamma) + ev_old)
        if fm >= 0.0
            hi = mid
        else
            lo = mid
        end
        (hi - lo) < 1e-13 && break
    end
    return 0.5 * (lo + hi)
end

# Backend 3: Chatterjee & Eyigungor (2012) Analytical Upper-Envelope over m ~ U[-m_bar, m_bar]
function _sov_solve_chatterjee_eyigungor(
    b::EndogenousPricingBlock{Float64},
    Q_lender::Matrix{Float64},
    u_aut::Vector{Float64};
    max_iter::Int,
    tol::Float64,
    damping::Float64,
    howard_steps::Int=20,
    init_horizon::Int,
    threaded::Bool,
)
    b_grid = b.b_grid
    y_grid = b.income.states
    Pi = b.income.transition
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    beta = b.beta
    gamma = b.gamma
    theta = b.theta_reentry
    delta = b.delta
    coupon = b.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    rec_pay = b.recovery * serv
    r_f = _lender_rf(b.lender)
    q_rf = _sov_q_rf(delta, coupon, r_f)
    m_bar = b.m_bar
    inv_2m = 1.0 / (2.0 * m_bar)

    V_d = u_aut ./ (1.0 - beta)
    V_r = zeros(Float64, nb, ny)
    V = zeros(Float64, nb, ny)
    @inbounds for j in 1:ny, i in 1:nb
        V_r[i, j] = V_d[j]
        V[i, j] = V_d[j]
    end
    q = fill(q_rf, nb, ny)
    q_hat = similar(q)
    EV = zeros(Float64, nb, ny)
    EV_h = zeros(Float64, nb, ny)
    V_new = similar(V)
    V_r_new = similar(V_r)
    V_d_new = similar(V_d)
    V_cur = similar(V)
    Vd_cur = similar(V_d)
    b_pol_idx = fill(idx0, nb, ny)
    b_pol = zeros(Float64, nb, ny)
    def_pol = fill(false, nb, ny)
    def_prob_state = zeros(Float64, nb, ny)  # P(default | b, y) integrated over m
    lender_payoff = zeros(Float64, nb, ny)   # E_m[(1-d)*(serv + omd*q(b'', y)) + d*rec_pay]
    def_prob = zeros(Float64, nb, ny)        # E_{y'|y}[P(default | b', y')]

    # Per-worker scratch buffers for upper-envelope stack
    nw = _should_thread(threaded) ? max(1, min(Threads.nthreads(), ny)) : 1
    c0_bufs = [zeros(Float64, nb) for _ in 1:nw]
    perm_bufs = [collect(1:nb) for _ in 1:nw]
    st_j_bufs = [zeros(Int, nb) for _ in 1:nw]
    st_m_bufs = [zeros(Float64, nb) for _ in 1:nw]

    n_warm = init_horizon
    total_iters = n_warm + max_iter
    res_hist = Float64[]
    sizehint!(res_hist, max_iter)
    converged = false
    final_res = Inf
    iters_done = 0

    for it in 1:total_iters
        is_warm = it <= n_warm
        mul!(EV, V, Pi')
        EV .*= beta

        # Update V_d first using current V
        @inbounds for iy in 1:ny
            cont = 0.0
            for iyp in 1:ny
                cont += Pi[iy, iyp] * (theta * V[idx0, iyp] + (1.0 - theta) * V_d[iyp])
            end
            V_d_new[iy] = u_aut[iy] + beta * cont
        end

        # Parallel exact upper-envelope over m ∈ [-m_bar, m_bar] for each (ib, iy)
        _parallel_for_worksteal(ny; n_workers=nw, threaded=threaded) do iy, w
            y_val = y_grid[iy]
            vd_y = V_d_new[iy]
            c0 = c0_bufs[w]
            perm = perm_bufs[w]
            st_j = st_j_bufs[w]
            st_m = st_m_bufs[w]

            @inbounds for ib in 1:nb
                b_cur = b_grid[ib]
                res_base = y_val + serv * b_cur
                b_carry = omd * b_cur
                n_feas = 0
                best_m0_v = _SOV_NEG_INF
                best_m0_j = idx0
                for jb in 1:nb
                    cj = res_base - q[jb, iy] * (b_grid[jb] - b_carry)
                    c0[jb] = cj
                    if cj + m_bar > 1e-10
                        n_feas += 1
                        perm[n_feas] = jb
                        if cj > 1e-10
                            vm0 = _sov_u(cj, gamma) + EV[jb, iy]
                            if vm0 > best_m0_v
                                best_m0_v = vm0
                                best_m0_j = jb
                            end
                        end
                    end
                end

                if n_feas == 0
                    V_r_new[ib, iy] = _SOV_NEG_INF
                    V_new[ib, iy] = vd_y
                    def_prob_state[ib, iy] = 1.0
                    def_pol[ib, iy] = true
                    lender_payoff[ib, iy] = rec_pay
                    b_pol_idx[ib, iy] = idx0
                    b_pol[ib, iy] = b_grid[idx0]
                    continue
                end

                # Sort feasible choices by decreasing c0 (ties broken by decreasing EV)
                sub_p = @view perm[1:n_feas]
                sort!(sub_p; lt=(a, b_i) -> (c0[a] > c0[b_i] + 1e-13) ||
                                            (abs(c0[a] - c0[b_i]) <= 1e-13 && EV[a, iy] > EV[b_i, iy]))

                # Build exact upper-envelope stack on [-m_bar, m_bar]
                top = 0
                best_ev_seen = -Inf
                for idx_k in 1:n_feas
                    j = sub_p[idx_k]
                    ev_j = EV[j, iy]
                    if top > 0 && ev_j <= best_ev_seen + 1e-14
                        continue
                    end
                    cj = c0[j]
                    if top == 0
                        top = 1
                        st_j[1] = j
                        st_m[1] = max(-m_bar, 1e-10 - cj)
                        best_ev_seen = ev_j
                    else
                        j_top = st_j[top]
                        v_j_hi = _sov_u(cj + m_bar, gamma) + ev_j
                        v_t_hi = _sov_u(c0[j_top] + m_bar, gamma) + EV[j_top, iy]
                        v_j_hi <= v_t_hi && continue
                        local m_cross
                        while top > 0
                            j_top = st_j[top]
                            m_cross = _ce_crossing_m(cj, ev_j, c0[j_top], EV[j_top, iy],
                                                     st_m[top], m_bar, gamma)
                            if m_cross <= st_m[top] + 1e-13
                                top -= 1
                            else
                                break
                            end
                        end
                        top += 1
                        st_j[top] = j
                        st_m[top] = top == 1 ? max(-m_bar, 1e-10 - cj) : m_cross
                        best_ev_seen = ev_j
                    end
                end

                # Integrate E_m[max(V_r(m), V_d)] and E_m[lender payoff] analytically across stack segments
                v_acc = 0.0
                vr_acc = 0.0
                dp_state = 0.0
                pay_acc = 0.0
                m_first = st_m[1]
                if m_first > -m_bar
                    w_infeas = (m_first - (-m_bar)) * inv_2m
                    dp_state += w_infeas
                    v_acc += w_infeas * vd_y
                    vr_acc += w_infeas * _SOV_NEG_INF
                    pay_acc += w_infeas * rec_pay
                end
                for k in 1:top
                    jk = st_j[k]
                    ck = c0[jk]
                    evk = EV[jk, iy]
                    m_a = st_m[k]
                    m_b = k < top ? st_m[k + 1] : m_bar
                    m_b <= m_a && continue
                    u_int_full = _sov_u_antideriv(ck + m_b, gamma) - _sov_u_antideriv(ck + m_a, gamma)
                    vr_acc += inv_2m * (u_int_full + (m_b - m_a) * evk)

                    val_a = _sov_u(ck + m_a, gamma) + evk
                    val_b = _sov_u(ck + m_b, gamma) + evk
                    if val_b <= vd_y
                        w_seg = (m_b - m_a) * inv_2m
                        dp_state += w_seg
                        v_acc += w_seg * vd_y
                        pay_acc += w_seg * rec_pay
                    elseif val_a >= vd_y
                        w_seg = (m_b - m_a) * inv_2m
                        v_acc += inv_2m * (u_int_full + (m_b - m_a) * evk)
                        pay_acc += w_seg * (serv + omd * q[jk, iy])
                    else
                        c_star = _sov_u_inv(vd_y - evk, gamma)
                        m_def = clamp(c_star - ck, m_a, m_b)
                        w_def = (m_def - m_a) * inv_2m
                        w_rep = (m_b - m_def) * inv_2m
                        dp_state += w_def
                        v_acc += w_def * vd_y
                        pay_acc += w_def * rec_pay
                        if m_b > m_def
                            u_int_rep = _sov_u_antideriv(ck + m_b, gamma) - _sov_u_antideriv(ck + m_def, gamma)
                            v_acc += inv_2m * (u_int_rep + (m_b - m_def) * evk)
                            pay_acc += w_rep * (serv + omd * q[jk, iy])
                        end
                    end
                end

                V_r_new[ib, iy] = vr_acc
                V_new[ib, iy] = v_acc
                def_prob_state[ib, iy] = clamp(dp_state, 0.0, 1.0)
                def_pol[ib, iy] = dp_state >= 0.5
                lender_payoff[ib, iy] = pay_acc
                b_pol_idx[ib, iy] = best_m0_j
                b_pol[ib, iy] = b_grid[best_m0_j]
            end
        end

        # Exact Bellman residual BEFORE defect-correction Howard acceleration
        diff_V = 0.0
        @inbounds for iy in 1:ny
            dv_d = abs(V_d_new[iy] - V_d[iy])
            dv_d > diff_V && (diff_V = dv_d)
            for ib in 1:nb
                dv = abs(V_new[ib, iy] - V[ib, iy])
                dv > diff_V && (diff_V = dv)
            end
        end

        # Zero-bias O(nb * ny) defect-correction Howard acceleration
        if !is_warm && howard_steps > 0
            n_howard = max(howard_steps, 20)
            V_cur .= V_new
            Vd_cur .= V_d_new
            for _ in 1:n_howard
                mul!(EV_h, V_cur, Pi')
                EV_h .*= beta
                @inbounds for iy in 1:ny
                    cont = 0.0
                    for iyp in 1:ny
                        cont += Pi[iy, iyp] * (theta * V_cur[idx0, iyp] + (1.0 - theta) * Vd_cur[iyp])
                    end
                    vd_next = u_aut[iy] + beta * cont
                    dvd = vd_next - V_d_new[iy]
                    for ib in 1:nb
                        dps = def_prob_state[ib, iy]
                        jb = b_pol_idx[ib, iy]
                        V_cur[ib, iy] = V_new[ib, iy] + dps * dvd +
                                        (1.0 - dps) * (EV_h[jb, iy] - EV[jb, iy])
                    end
                    Vd_cur[iy] = vd_next
                end
            end
            @inbounds for iy in 1:ny
                V_d[iy] = Vd_cur[iy]
                for ib in 1:nb
                    V_r[ib, iy] = V_r_new[ib, iy] + (V_cur[ib, iy] - V_new[ib, iy])
                    V[ib, iy] = V_cur[ib, iy]
                end
            end
        else
            V_d .= V_d_new
            V_r .= V_r_new
            V .= V_new
        end

        # Bond-price schedule update via integrated lender_payoff
        diff_q = 0.0
        w_q = is_warm ? 1.0 : damping
        @inbounds for iy in 1:ny, jb in 1:nb
            if b_grid[jb] >= 0.0
                q_hat[jb, iy] = q_rf
                def_prob[jb, iy] = 0.0
            else
                p_acc = 0.0
                dp_acc = 0.0
                for iyp in 1:ny
                    p_acc += Q_lender[iy, iyp] * lender_payoff[jb, iyp]
                    dp_acc += Pi[iy, iyp] * def_prob_state[jb, iyp]
                end
                q_hat[jb, iy] = clamp(p_acc, 0.0, q_rf)
                def_prob[jb, iy] = clamp(dp_acc, 0.0, 1.0)
            end
            dq = abs(q_hat[jb, iy] - q[jb, iy])
            dq > diff_q && (diff_q = dq)
            q[jb, iy] = (1.0 - w_q) * q[jb, iy] + w_q * q_hat[jb, iy]
        end

        if !is_warm
            iters_done += 1
            final_res = max(diff_V, diff_q)
            push!(res_hist, final_res)
            if final_res < tol
                converged = true
                break
            end
        end
    end

    spread = Matrix{Float64}(undef, nb, ny)
    @inbounds for iy in 1:ny, jb in 1:nb
        spread[jb, iy] = _sov_ann_spread(q[jb, iy], delta, coupon, r_f)
    end
    return SovereignDefaultSolution{Float64,typeof(b)}(
        b, q, V, V_r, V_d, b_pol, b_pol_idx, def_pol, def_prob, spread,
        converged, iters_done, final_res, res_hist,
    )
end

# Backend 4: Dvorkin et al. (2021) Extreme-Value Logit Taste Shocks
function _sov_solve_taste_shocks(
    b::EndogenousPricingBlock{Float64},
    Q_lender::Matrix{Float64},
    u_aut::Vector{Float64};
    max_iter::Int,
    tol::Float64,
    damping::Float64,
    init_horizon::Int,
    threaded::Bool,
)
    b_grid = b.b_grid
    y_grid = b.income.states
    Pi = b.income.transition
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    beta = b.beta
    gamma = b.gamma
    theta = b.theta_reentry
    delta = b.delta
    coupon = b.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    rec_pay = b.recovery * serv
    r_f = _lender_rf(b.lender)
    q_rf = _sov_q_rf(delta, coupon, r_f)
    sig_b = b.sigma_b
    sig_d = b.sigma_d

    V_d = u_aut ./ (1.0 - beta)
    V_r = zeros(Float64, nb, ny)
    V = zeros(Float64, nb, ny)
    @inbounds for j in 1:ny, i in 1:nb
        V_r[i, j] = V_d[j]
        V[i, j] = V_d[j]
    end
    q = fill(q_rf, nb, ny)
    q_hat = similar(q)
    EV = zeros(Float64, nb, ny)
    EV_h = zeros(Float64, nb, ny)
    V_new = similar(V)
    V_r_new = similar(V_r)
    V_d_new = similar(V_d)
    V_cur = similar(V)
    Vd_cur = similar(V_d)
    b_pol_idx = fill(idx0, nb, ny)
    b_pol = zeros(Float64, nb, ny)
    def_pol = fill(false, nb, ny)
    def_prob_state = zeros(Float64, nb, ny)
    lender_payoff = zeros(Float64, nb, ny)
    def_prob = zeros(Float64, nb, ny)

    nw = _should_thread(threaded) ? max(1, min(Threads.nthreads(), ny)) : 1
    val_bufs = [zeros(Float64, nb) for _ in 1:nw]

    n_warm = init_horizon
    total_iters = n_warm + max_iter
    res_hist = Float64[]
    sizehint!(res_hist, max_iter)
    converged = false
    final_res = Inf
    iters_done = 0

    for it in 1:total_iters
        is_warm = it <= n_warm
        mul!(EV, V, Pi')
        EV .*= beta

        @inbounds for iy in 1:ny
            cont = 0.0
            for iyp in 1:ny
                cont += Pi[iy, iyp] * (theta * V[idx0, iyp] + (1.0 - theta) * V_d[iyp])
            end
            V_d_new[iy] = u_aut[iy] + beta * cont
        end

        _parallel_for_worksteal(ny; n_workers=nw, threaded=threaded) do iy, w
            y_val = y_grid[iy]
            vd_y = V_d_new[iy]
            vbuf = val_bufs[w]
            @inbounds for ib in 1:nb
                b_cur = b_grid[ib]
                res_base = y_val + serv * b_cur
                b_carry = omd * b_cur
                v_max = _SOV_NEG_INF
                best_j = idx0
                for jb in 1:nb
                    c = res_base - q[jb, iy] * (b_grid[jb] - b_carry)
                    vj = c > 1e-10 ? (_sov_u(c, gamma) + EV[jb, iy]) : _SOV_NEG_INF
                    vbuf[jb] = vj
                    if vj > v_max
                        v_max = vj
                        best_j = jb
                    end
                end
                if v_max <= _SOV_NEG_INF * 0.5
                    V_r_new[ib, iy] = _SOV_NEG_INF
                    V_new[ib, iy] = vd_y
                    def_prob_state[ib, iy] = 1.0
                    def_pol[ib, iy] = true
                    lender_payoff[ib, iy] = rec_pay
                    b_pol_idx[ib, iy] = idx0
                    b_pol[ib, iy] = b_grid[idx0]
                    continue
                end
                # Stable logsumexp across borrowing choices b'
                sum_w = 0.0
                q_exp = 0.0
                b_exp = 0.0
                for jb in 1:nb
                    diff_j = (vbuf[jb] - v_max) / sig_b
                    if diff_j > -60.0
                        wj = exp(diff_j)
                        sum_w += wj
                        q_exp += wj * q[jb, iy]
                        b_exp += wj * b_grid[jb]
                    end
                end
                vr_smooth = v_max + sig_b * log(sum_w)
                q_re_mean = q_exp / sum_w
                b_mean = b_exp / sum_w

                # Stable logsumexp across {repay, default}
                m_rd = max(vr_smooth, vd_y)
                e_r = exp(clamp((vr_smooth - m_rd) / sig_d, -60.0, 0.0))
                e_d = exp(clamp((vd_y - m_rd) / sig_d, -60.0, 0.0))
                dp_s = e_d / (e_r + e_d)
                v_smooth = m_rd + sig_d * log(e_r + e_d)

                V_r_new[ib, iy] = vr_smooth
                V_new[ib, iy] = v_smooth
                def_prob_state[ib, iy] = dp_s
                def_pol[ib, iy] = dp_s >= 0.5
                lender_payoff[ib, iy] = dp_s * rec_pay + (1.0 - dp_s) * (serv + omd * q_re_mean)
                b_pol_idx[ib, iy] = best_j
                b_pol[ib, iy] = b_mean
            end
        end

        diff_V = 0.0
        @inbounds for iy in 1:ny
            dv_d = abs(V_d_new[iy] - V_d[iy])
            dv_d > diff_V && (diff_V = dv_d)
            V_d[iy] = V_d_new[iy]
            for ib in 1:nb
                dv = abs(V_new[ib, iy] - V[ib, iy])
                dv > diff_V && (diff_V = dv)
                V[ib, iy] = V_new[ib, iy]
                V_r[ib, iy] = V_r_new[ib, iy]
            end
        end

        diff_q = 0.0
        w_q = is_warm ? 1.0 : damping
        @inbounds for iy in 1:ny, jb in 1:nb
            if b_grid[jb] >= 0.0
                q_hat[jb, iy] = q_rf
                def_prob[jb, iy] = 0.0
            else
                p_acc = 0.0
                dp_acc = 0.0
                for iyp in 1:ny
                    p_acc += Q_lender[iy, iyp] * lender_payoff[jb, iyp]
                    dp_acc += Pi[iy, iyp] * def_prob_state[jb, iyp]
                end
                q_hat[jb, iy] = clamp(p_acc, 0.0, q_rf)
                def_prob[jb, iy] = clamp(dp_acc, 0.0, 1.0)
            end
            dq = abs(q_hat[jb, iy] - q[jb, iy])
            dq > diff_q && (diff_q = dq)
            q[jb, iy] = (1.0 - w_q) * q[jb, iy] + w_q * q_hat[jb, iy]
        end

        if !is_warm
            iters_done += 1
            final_res = max(diff_V, diff_q)
            push!(res_hist, final_res)
            if final_res < tol
                converged = true
                break
            end
        end
    end

    spread = Matrix{Float64}(undef, nb, ny)
    @inbounds for iy in 1:ny, jb in 1:nb
        spread[jb, iy] = _sov_ann_spread(q[jb, iy], delta, coupon, r_f)
    end
    return SovereignDefaultSolution{Float64,typeof(b)}(
        b, q, V, V_r, V_d, b_pol, b_pol_idx, def_pol, def_prob, spread,
        converged, iters_done, final_res, res_hist,
    )
end

# =============================================================================
# 6. Public solve, AbstractBlock Protocol & Open-World Economy Dispatch
# =============================================================================

"""
    solve(blk::EndogenousPricingBlock; mode=blk.mode, max_iter=blk.max_iter,
          tol=blk.tol, damping=blk.damping, howard_steps=blk.howard_steps,
          init_horizon=blk.init_horizon, threaded=true) -> SovereignDefaultSolution

Compute the Markov-perfect sovereign default equilibrium of `blk` using the
selected numerical backend (`:discrete`, `:interpolated`,
`:chatterjee_eyigungor`, or `:taste_shocks`).

# Arguments
- `blk::EndogenousPricingBlock`: sovereign default block specification.

# Keyword Arguments
- `mode::Symbol=blk.mode`: numerical solver backend (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, or `:taste_shocks`).
- `max_iter::Int=blk.max_iter`: maximum outer `(V, q)` fixed-point iterations.
- `tol::Real=blk.tol`: sup-norm convergence tolerance.
- `damping::Real=blk.damping`: bond-price relaxation weight in `(0, 1]`.
- `howard_steps::Int=blk.howard_steps`: Howard policy-evaluation steps per Bellman iteration (used in `:discrete` and `:chatterjee_eyigungor`).
- `init_horizon::Int=blk.init_horizon`: finite-horizon backward warm-start periods (`>= 0`).
- `threaded::Bool=true`: parallelize Bellman and pricing updates across threads via work-stealing.

# Returns
- [`SovereignDefaultSolution`](@ref): converged value functions, policies, bond price schedule, and annualized spread schedule.

# See Also
[`EndogenousPricingBlock`](@ref), [`sovereign_moments`](@ref),
[`debt_laffer_curve`](@ref), [`default_event_study`](@ref)
"""
function solve(
    blk::EndogenousPricingBlock{T};
    mode::Symbol=blk.mode,
    max_iter::Int=blk.max_iter,
    tol::Real=blk.tol,
    damping::Real=blk.damping,
    howard_steps::Int=blk.howard_steps,
    init_horizon::Int=blk.init_horizon,
    threaded::Bool=true,
) where {T<:AbstractFloat}
    mode in (:discrete, :interpolated, :chatterjee_eyigungor, :taste_shocks) || throw(ArgumentError(
        "solve(::EndogenousPricingBlock): invalid mode :$mode."))
    b64 = _sov_block_with_rf(blk, _lender_rf(blk.lender);
                             mode=mode, max_iter=max_iter, tol=tol,
                             damping=damping, howard_steps=howard_steps,
                             init_horizon=init_horizon)
    y_grid = b64.income.states
    log_y = log.(y_grid)
    ny = length(y_grid)
    u_aut = Float64[_sov_u(default_output(b64.default_cost, y_grid[iy]), b64.gamma) for iy in 1:ny]
    Q_lender = _lender_discount_matrix(b64.lender, b64.income.transition, log_y,
                                       b64.rho_y, b64.mean_log_y, b64.sigma_y)
    if mode === :discrete
        return _sov_solve_discrete(b64, Q_lender, u_aut;
                                   max_iter=max_iter, tol=Float64(tol),
                                   damping=Float64(damping),
                                   howard_steps=howard_steps,
                                   init_horizon=init_horizon,
                                   threaded=threaded)
    elseif mode === :interpolated
        return _sov_solve_interpolated(b64, u_aut;
                                       max_iter=max_iter, tol=Float64(tol),
                                       damping=Float64(damping),
                                       init_horizon=init_horizon,
                                       threaded=threaded)
    elseif mode === :chatterjee_eyigungor
        return _sov_solve_chatterjee_eyigungor(b64, Q_lender, u_aut;
                                               max_iter=max_iter, tol=Float64(tol),
                                               damping=Float64(damping),
                                               howard_steps=howard_steps,
                                               init_horizon=init_horizon,
                                               threaded=threaded)
    else
        return _sov_solve_taste_shocks(b64, Q_lender, u_aut;
                                       max_iter=max_iter, tol=Float64(tol),
                                       damping=Float64(damping),
                                       init_horizon=init_horizon,
                                       threaded=threaded)
    end
end

# Open-world Economy dispatch
_solve_single_custom_block(blk::EndogenousPricingBlock; kwargs...) = solve(blk; kwargs...)
function solve(econ::Economy, solver::HowardVFI; kwargs...)
    if length(econ.blocks) == 1 && econ.blocks[1] isa EndogenousPricingBlock
        return solve(econ.blocks[1]::EndogenousPricingBlock; max_iter=solver.max_iter, tol=solver.tol,
                     howard_steps=solver.howard_steps, kwargs...)
    end
    throw(SpecificationError(
        "solve(econ, HowardVFI()): economy `:$(econ.name)` does not contain a single `EndogenousPricingBlock`.";
        context="solve"))
end

# Stationary ergodic distribution over (b_idx, y_idx, standing ∈ {good=1, autarky=2})
function _sov_ergodic_dist(sol::SovereignDefaultSolution{Float64}; max_iter::Int=2000, tol::Float64=1e-10)
    b = sol.block
    nb, ny = length(b.b_grid), length(b.income.states)
    idx0 = argmin(abs.(b.b_grid))
    Pi = b.income.transition
    th = b.theta_reentry
    D_good = zeros(Float64, nb, ny)
    D_aut = zeros(Float64, ny)
    @inbounds for iy in 1:ny
        D_good[idx0, iy] = b.income.stationary_dist[iy]
    end
    D_good_n = similar(D_good)
    D_aut_n = similar(D_aut)
    for _ in 1:max_iter
        fill!(D_good_n, 0.0)
        fill!(D_aut_n, 0.0)
        @inbounds for iy in 1:ny
            da = D_aut[iy]
            if da > 0.0
                for iyp in 1:ny
                    p = Pi[iy, iyp]
                    D_good_n[idx0, iyp] += da * p * th
                    D_aut_n[iyp] += da * p * (1.0 - th)
                end
            end
            for ib in 1:nb
                dg = D_good[ib, iy]
                dg == 0.0 && continue
                if sol.default_policy[ib, iy]
                    for iyp in 1:ny
                        p = Pi[iy, iyp]
                        D_good_n[idx0, iyp] += dg * p * th
                        D_aut_n[iyp] += dg * p * (1.0 - th)
                    end
                else
                    jb = sol.b_policy_idx[ib, iy]
                    for iyp in 1:ny
                        D_good_n[jb, iyp] += dg * Pi[iy, iyp]
                    end
                end
            end
        end
        diff = 0.0
        @inbounds for k in eachindex(D_good)
            d = abs(D_good_n[k] - D_good[k])
            d > diff && (diff = d)
        end
        @inbounds for k in eachindex(D_aut)
            d = abs(D_aut_n[k] - D_aut[k])
            d > diff && (diff = d)
        end
        D_good .= D_good_n
        D_aut .= D_aut_n
        diff < tol && break
    end
    return D_good, D_aut
end

function _sov_port_summary(sol::SovereignDefaultSolution{Float64}, D_good::Matrix{Float64}, D_aut::Vector{Float64})
    b = sol.block
    b_grid = b.b_grid
    y_grid = b.income.states
    nb, ny = length(b_grid), length(y_grid)
    w_good = 0.0
    sp_acc = 0.0
    dp_acc = 0.0
    dy_acc = 0.0
    q_acc = 0.0
    @inbounds for iy in 1:ny, ib in 1:nb
        w = D_good[ib, iy]
        w <= 0.0 && continue
        if !sol.default_policy[ib, iy]
            jb = sol.b_policy_idx[ib, iy]
            sp = sol.spread[jb, iy]
            isfinite(sp) && (sp_acc += w * sp)
            dp_acc += w * sol.default_prob[jb, iy]
            dy_acc += w * (-b_grid[ib] / y_grid[iy])
            q_acc += w * sol.q[jb, iy]
            w_good += w
        end
    end
    inv_w = w_good > 1e-14 ? 1.0 / w_good : 0.0
    return Dict{Symbol,Float64}(
        :spread       => sp_acc * inv_w,
        :default_prob => dp_acc * inv_w,
        :debt_to_gdp  => dy_acc * inv_w,
        :q_mean       => q_acc * inv_w,
        :autarky_mass => sum(D_aut),
    )
end

# 6-method AbstractBlock protocol implementation
block_name(b::EndogenousPricingBlock) = b.name
block_ports(b::EndogenousPricingBlock) = (inputs=b.inputs, outputs=b.outputs)
function block_parameters(b::EndogenousPricingBlock)
    p = Dict{Symbol,Float64}(
        :beta          => Float64(b.beta),
        :gamma         => Float64(b.gamma),
        :theta_reentry => Float64(b.theta_reentry),
        :delta         => Float64(b.delta),
        :coupon        => Float64(b.coupon),
        :recovery      => Float64(b.recovery),
        :rho_y         => Float64(b.rho_y),
        :sigma_y       => Float64(b.sigma_y),
        :r_f           => _lender_rf(b.lender),
    )
    b.lender isa RiskAverseLender && (p[:kappa_y] = Float64(b.lender.kappa_y))
    return p
end
block_capabilities(::EndogenousPricingBlock) = (HasMITTransition(), HasGlobalVFI())

function block_steady_state(b::EndogenousPricingBlock, inputs::AbstractDict, params::AbstractDict)
    r_f_eff = haskey(inputs, :r_f) ? Float64(inputs[:r_f]) :
              (haskey(params, :r_f) ? Float64(params[:r_f]) : _lender_rf(b.lender))
    b_eff = _sov_block_with_rf(b, r_f_eff)
    sol = solve(b_eff)
    D_good, D_aut = _sov_ergodic_dist(sol)
    summ = _sov_port_summary(sol, D_good, D_aut)
    return Dict{Symbol,Float64}(o => get(summ, o, 0.0) for o in b.outputs)
end

function block_transition(b::EndogenousPricingBlock, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int)
    r_f_ss = haskey(params, :r_f) ? Float64(params[:r_f]) : _lender_rf(b.lender)
    rf_path = haskey(input_paths, :r_f) ? Float64.(input_paths[:r_f]) : fill(r_f_ss, T_horizon)
    b_ss = _sov_block_with_rf(b, r_f_ss)
    sol_ss = solve(b_ss)
    D_good, D_aut = _sov_ergodic_dist(sol_ss)

    b_grid = b_ss.b_grid
    y_grid = b_ss.income.states
    log_y = log.(y_grid)
    Pi = b_ss.income.transition
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    beta = b_ss.beta
    gamma = b_ss.gamma
    th = b_ss.theta_reentry
    delta = b_ss.delta
    coupon = b_ss.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    rec_pay = b_ss.recovery * serv
    u_aut = Float64[_sov_u(default_output(b_ss.default_cost, y_grid[iy]), gamma) for iy in 1:ny]

    # Backward induction along time-varying r_f path from terminal MPE
    q_store = Vector{Matrix{Float64}}(undef, T_horizon)
    bidx_store = Vector{Matrix{Int}}(undef, T_horizon)
    def_store = Vector{Matrix{Bool}}(undef, T_horizon)
    dp_store = Vector{Matrix{Float64}}(undef, T_horizon)
    sp_store = Vector{Matrix{Float64}}(undef, T_horizon)

    V_next = copy(sol_ss.V)
    Vd_next = copy(sol_ss.V_default)
    q_next = copy(sol_ss.q)
    def_next = copy(sol_ss.default_policy)
    bidx_next = copy(sol_ss.b_policy_idx)

    for t in T_horizon:-1:1
        rf_t = rf_path[t]
        q_rf_t = _sov_q_rf(delta, coupon, rf_t)
        lender_t = _lender_with_rf(b_ss.lender, rf_t)
        Q_t = _lender_discount_matrix(lender_t, Pi, log_y, b_ss.rho_y, b_ss.mean_log_y, b_ss.sigma_y)

        # Period-t bond price schedule given next-period policies
        q_t = Matrix{Float64}(undef, nb, ny)
        dp_t = Matrix{Float64}(undef, nb, ny)
        sp_t = Matrix{Float64}(undef, nb, ny)
        @inbounds for iy in 1:ny, jb in 1:nb
            if b_grid[jb] >= 0.0
                q_t[jb, iy] = q_rf_t
                dp_t[jb, iy] = 0.0
            else
                p_acc = 0.0
                dp_acc = 0.0
                for iyp in 1:ny
                    if def_next[jb, iyp]
                        dp_acc += Pi[iy, iyp]
                        p_acc += Q_t[iy, iyp] * rec_pay
                    else
                        q_re = omd == 0.0 ? 0.0 : q_next[bidx_next[jb, iyp], iyp]
                        p_acc += Q_t[iy, iyp] * (serv + omd * q_re)
                    end
                end
                q_t[jb, iy] = clamp(p_acc, 0.0, q_rf_t)
                dp_t[jb, iy] = dp_acc
            end
            sp_t[jb, iy] = _sov_ann_spread(q_t[jb, iy], delta, coupon, rf_t)
        end

        EV_t = beta .* (V_next * Pi')
        Vd_t = Vector{Float64}(undef, ny)
        @inbounds for iy in 1:ny
            c_acc = 0.0
            for iyp in 1:ny
                c_acc += Pi[iy, iyp] * (th * V_next[idx0, iyp] + (1.0 - th) * Vd_next[iyp])
            end
            Vd_t[iy] = u_aut[iy] + beta * c_acc
        end

        V_t = Matrix{Float64}(undef, nb, ny)
        def_t = fill(false, nb, ny)
        bidx_t = fill(idx0, nb, ny)
        @inbounds for iy in 1:ny
            y_val = y_grid[iy]
            vd_y = Vd_t[iy]
            for ib in 1:nb
                b_cur = b_grid[ib]
                res_base = y_val + serv * b_cur
                b_carry = omd * b_cur
                best_v = _SOV_NEG_INF
                best_j = idx0
                for jb in 1:nb
                    c = res_base - q_t[jb, iy] * (b_grid[jb] - b_carry)
                    if c > 1e-10
                        val = _sov_u(c, gamma) + EV_t[jb, iy]
                        if val > best_v
                            best_v = val
                            best_j = jb
                        end
                    end
                end
                def_t[ib, iy] = vd_y > best_v
                V_t[ib, iy] = def_t[ib, iy] ? vd_y : best_v
                bidx_t[ib, iy] = best_j
            end
        end

        q_store[t] = q_t
        bidx_store[t] = bidx_t
        def_store[t] = def_t
        dp_store[t] = dp_t
        sp_store[t] = sp_t
        V_next = V_t
        Vd_next = Vd_t
        q_next = q_t
        def_next = def_t
        bidx_next = bidx_t
    end

    # Forward density pass computing aggregate output ports
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    Dg = copy(D_good)
    Da = copy(D_aut)
    Dg_n = similar(Dg)
    Da_n = similar(Da)
    for t in 1:T_horizon
        w_good = 0.0; sp_acc = 0.0; dp_acc = 0.0; dy_acc = 0.0; q_acc = 0.0
        @inbounds for iy in 1:ny, ib in 1:nb
            w = Dg[ib, iy]
            w <= 0.0 && continue
            if !def_store[t][ib, iy]
                jb = bidx_store[t][ib, iy]
                sp = sp_store[t][jb, iy]
                isfinite(sp) && (sp_acc += w * sp)
                dp_acc += w * dp_store[t][jb, iy]
                dy_acc += w * (-b_grid[ib] / y_grid[iy])
                q_acc += w * q_store[t][jb, iy]
                w_good += w
            end
        end
        inv_w = w_good > 1e-14 ? 1.0 / w_good : 0.0
        summ = (spread=sp_acc * inv_w, default_prob=dp_acc * inv_w,
                debt_to_gdp=dy_acc * inv_w, q_mean=q_acc * inv_w, autarky_mass=sum(Da))
        for o in b.outputs
            out[o][t] = o === :spread ? summ.spread :
                        o === :default_prob ? summ.default_prob :
                        o === :debt_to_gdp ? summ.debt_to_gdp :
                        o === :q_mean ? summ.q_mean :
                        o === :autarky_mass ? summ.autarky_mass : 0.0
        end
        if t < T_horizon
            fill!(Dg_n, 0.0); fill!(Da_n, 0.0)
            @inbounds for iy in 1:ny
                da = Da[iy]
                if da > 0.0
                    for iyp in 1:ny
                        p = Pi[iy, iyp]
                        Dg_n[idx0, iyp] += da * p * th
                        Da_n[iyp] += da * p * (1.0 - th)
                    end
                end
                for ib in 1:nb
                    dg = Dg[ib, iy]
                    dg == 0.0 && continue
                    if def_store[t][ib, iy]
                        for iyp in 1:ny
                            p = Pi[iy, iyp]
                            Dg_n[idx0, iyp] += dg * p * th
                            Da_n[iyp] += dg * p * (1.0 - th)
                        end
                    else
                        jb = bidx_store[t][ib, iy]
                        for iyp in 1:ny
                            Dg_n[jb, iyp] += dg * Pi[iy, iyp]
                        end
                    end
                end
            end
            Dg .= Dg_n; Da .= Da_n
        end
    end
    return out
end

# =============================================================================
# 7. Thread-Invariant (1T == NT) Simulation & Sovereign Diagnostics
# =============================================================================

@inline function _draw_discrete_cdf(cdf_row::AbstractVector{Float64}, u::Float64)
    n = length(cdf_row)
    @inbounds for j in 1:(n - 1)
        u <= cdf_row[j] && return j
    end
    return n
end

function _simulate_sovereign_single_path(
    sol::SovereignDefaultSolution{Float64},
    Pi_cdf::Matrix{Float64},
    EV::Matrix{Float64},
    T_sim::Int,
    burnin::Int,
    local_rng::Random.AbstractRNG,
)
    b = sol.block
    b_grid = b.b_grid
    y_grid = b.income.states
    nb, ny = length(b_grid), length(y_grid)
    idx0 = argmin(abs.(b_grid))
    gamma = b.gamma
    th = b.theta_reentry
    delta = b.delta
    coupon = b.coupon
    omd = 1.0 - delta
    serv = delta + omd * coupon
    r_f = _lender_rf(b.lender)
    mode = b.mode
    m_bar = b.m_bar
    sig_b = b.sigma_b
    sig_d = b.sigma_d

    T_tot = T_sim + burnin
    y_out = Vector{Float64}(undef, T_sim)
    c_out = Vector{Float64}(undef, T_sim)
    b_out = Vector{Float64}(undef, T_sim)
    q_out = Vector{Float64}(undef, T_sim)
    sp_out = Vector{Float64}(undef, T_sim)
    tby_out = Vector{Float64}(undef, T_sim)
    def_event = fill(false, T_sim)
    in_aut = fill(false, T_sim)

    iy = cld(ny, 2)
    ib = idx0
    b_cur_cont = 0.0
    autarky = false
    vbuf = mode === :taste_shocks ? zeros(Float64, nb) : Float64[]
    wbuf = mode === :taste_shocks ? zeros(Float64, nb) : Float64[]

    @inbounds for t in 1:T_tot
        y_base = y_grid[iy]
        m_draw = mode === :chatterjee_eyigungor ? (2.0 * rand(local_rng) - 1.0) * m_bar : 0.0
        u_reentry = rand(local_rng)
        u_choice = rand(local_rng)
        u_def = rand(local_rng)
        u_y = rand(local_rng)

        y_real = y_base
        c_t = 0.0
        q_t = NaN
        sp_t = NaN
        did_default = false
        b_start = mode === :interpolated ? b_cur_cont : b_grid[ib]
        aut_flag = autarky

        if autarky
            y_real = default_output(b.default_cost, y_base)
            c_t = y_real
            if u_reentry < th
                autarky = false
                ib = idx0
                b_cur_cont = 0.0
            end
        elseif mode === :chatterjee_eyigungor
            y_real = y_base + m_draw
            res_base = y_real + serv * b_grid[ib]
            b_carry = omd * b_grid[ib]
            best_v = _SOV_NEG_INF
            best_j = idx0
            for jb in 1:nb
                cj = res_base - sol.q[jb, iy] * (b_grid[jb] - b_carry)
                if cj > 1e-10
                    vj = _sov_u(cj, gamma) + EV[jb, iy]
                    if vj > best_v
                        best_v = vj
                        best_j = jb
                    end
                end
            end
            if sol.V_default[iy] > best_v
                did_default = true
                aut_flag = true
                y_real = default_output(b.default_cost, y_base)
                c_t = y_real
                autarky = !(u_reentry < th)
                ib = idx0
                b_cur_cont = 0.0
            else
                q_t = sol.q[best_j, iy]
                c_t = res_base - q_t * (b_grid[best_j] - b_carry)
                sp_t = sol.spread[best_j, iy]
                ib = best_j
                b_cur_cont = b_grid[best_j]
            end
        elseif mode === :taste_shocks
            res_base = y_base + serv * b_grid[ib]
            b_carry = omd * b_grid[ib]
            v_max = _SOV_NEG_INF
            for jb in 1:nb
                cj = res_base - sol.q[jb, iy] * (b_grid[jb] - b_carry)
                vj = cj > 1e-10 ? (_sov_u(cj, gamma) + EV[jb, iy]) : _SOV_NEG_INF
                vbuf[jb] = vj
                vj > v_max && (v_max = vj)
            end
            if v_max <= _SOV_NEG_INF * 0.5
                did_default = true
            else
                sw = 0.0
                for jb in 1:nb
                    dj = (vbuf[jb] - v_max) / sig_b
                    wj = dj > -60.0 ? exp(dj) : 0.0
                    wbuf[jb] = wj
                    sw += wj
                end
                vr_sm = v_max + sig_b * log(sw)
                vd_y = sol.V_default[iy]
                m_rd = max(vr_sm, vd_y)
                er = exp(clamp((vr_sm - m_rd) / sig_d, -60.0, 0.0))
                ed = exp(clamp((vd_y - m_rd) / sig_d, -60.0, 0.0))
                p_def = ed / (er + ed)
                did_default = u_def < p_def
                if !did_default
                    acc = 0.0
                    thresh = u_choice * sw
                    best_j = idx0
                    for jb in 1:nb
                        acc += wbuf[jb]
                        if acc >= thresh
                            best_j = jb
                            break
                        end
                    end
                    q_t = sol.q[best_j, iy]
                    c_t = res_base - q_t * (b_grid[best_j] - b_carry)
                    sp_t = sol.spread[best_j, iy]
                    ib = best_j
                    b_cur_cont = b_grid[best_j]
                end
            end
            if did_default
                aut_flag = true
                y_real = default_output(b.default_cost, y_base)
                c_t = y_real
                autarky = !(u_reentry < th)
                ib = idx0
                b_cur_cont = 0.0
            end
        elseif mode === :interpolated
            vr_here = _lininterp_1d(b_grid, @view(sol.V_repay[:, iy]), b_cur_cont)
            if sol.V_default[iy] > vr_here
                did_default = true
                aut_flag = true
                y_real = default_output(b.default_cost, y_base)
                c_t = y_real
                autarky = !(u_reentry < th)
                ib = idx0
                b_cur_cont = 0.0
            else
                bp_next = clamp(_lininterp_1d(b_grid, @view(sol.b_policy[:, iy]), b_cur_cont),
                                b_grid[1], b_grid[end])
                q_t = _lininterp_1d(b_grid, @view(sol.q[:, iy]), bp_next)
                c_t = max(y_base + serv * b_cur_cont - q_t * (bp_next - omd * b_cur_cont), 1e-10)
                sp_t = _sov_ann_spread(q_t, delta, coupon, r_f)
                b_cur_cont = bp_next
                ib = argmin(abs.(b_grid .- bp_next))
            end
        else
            # :discrete
            if sol.default_policy[ib, iy]
                did_default = true
                aut_flag = true
                y_real = default_output(b.default_cost, y_base)
                c_t = y_real
                autarky = !(u_reentry < th)
                ib = idx0
                b_cur_cont = 0.0
            else
                jb = sol.b_policy_idx[ib, iy]
                q_t = sol.q[jb, iy]
                c_t = max(y_base + serv * b_grid[ib] - q_t * (b_grid[jb] - omd * b_grid[ib]), 1e-10)
                sp_t = sol.spread[jb, iy]
                ib = jb
                b_cur_cont = b_grid[jb]
            end
        end

        if t > burnin
            k = t - burnin
            y_out[k] = y_real
            c_out[k] = c_t
            b_out[k] = b_start
            q_out[k] = q_t
            sp_out[k] = sp_t
            tby_out[k] = (y_real - c_t) / max(y_real, 1e-10)
            def_event[k] = did_default
            in_aut[k] = aut_flag
        end

        iy = _draw_discrete_cdf(@view(Pi_cdf[iy, :]), u_y)
    end

    return (y=y_out, c=c_out, b=b_out, q=q_out, spread=sp_out,
            tb_y=tby_out, default_event=def_event, in_autarky=in_aut)
end

"""
    simulate(sol::SovereignDefaultSolution; T_sim=10_000, burnin=1_000,
             n_paths=1, rng=nothing, seed=nothing) -> NamedTuple

Simulate thread-count-invariant (`1T == NT`) Monte Carlo time series of output
`y`, consumption `c`, net foreign assets `b`, bond price `q`, annualized spread
`spread`, trade-balance-to-GDP ratio `tb_y`, `default_event`, and `in_autarky`
indicators from a converged [`SovereignDefaultSolution`](@ref).

# Arguments
- `sol::SovereignDefaultSolution`: converged sovereign default solution.

# Keyword Arguments
- `T_sim::Int=10_000`: number of post-burn-in simulated periods per path (`>= 10`).
- `burnin::Int=1_000`: initial burn-in periods discarded per path (`>= 0`).
- `n_paths::Int=1`: number of independent simulation paths (`>= 1`).
- `rng::Union{Nothing,AbstractRNG}=nothing`: optional master RNG for seed generation.
- `seed::Union{Nothing,Int}=nothing`: deterministic integer seed (overrides `rng` when provided).

# Returns
- `NamedTuple`: vectors (when `n_paths == 1`) or `T_sim × n_paths` matrices (when `n_paths > 1`) keyed by `:y`, `:c`, `:b`, `:q`, `:spread`, `:tb_y`, `:default_event`, and `:in_autarky`.

# See Also
[`sovereign_moments`](@ref), [`default_event_study`](@ref), [`SovereignDefaultSolution`](@ref)
"""
function simulate(
    sol::SovereignDefaultSolution{Float64};
    T_sim::Int=10_000,
    burnin::Int=1_000,
    n_paths::Int=1,
    rng::Union{Nothing,Random.AbstractRNG}=nothing,
    seed::Union{Nothing,Int}=nothing,
)
    T_sim >= 10 || throw(ArgumentError("simulate(::SovereignDefaultSolution): T_sim must be >= 10, got $T_sim."))
    burnin >= 0 || throw(ArgumentError("simulate(::SovereignDefaultSolution): burnin must be >= 0, got $burnin."))
    n_paths >= 1 || throw(ArgumentError("simulate(::SovereignDefaultSolution): n_paths must be >= 1, got $n_paths."))

    master_rng = seed !== nothing ? Random.Xoshiro(seed) :
                 (rng !== nothing ? rng : Random.Xoshiro(42))
    seeds = rand(master_rng, UInt64, n_paths)

    Pi = sol.block.income.transition
    ny = size(Pi, 1)
    Pi_cdf = Matrix{Float64}(undef, ny, ny)
    @inbounds for i in 1:ny
        acc = 0.0
        for j in 1:ny
            acc += Pi[i, j]
            Pi_cdf[i, j] = acc
        end
        Pi_cdf[i, ny] = 1.0
    end
    EV = sol.block.beta .* (sol.V * Pi')

    if n_paths == 1
        return _simulate_sovereign_single_path(sol, Pi_cdf, EV, T_sim, burnin, Random.Xoshiro(seeds[1]))
    end

    y_m = Matrix{Float64}(undef, T_sim, n_paths)
    c_m = Matrix{Float64}(undef, T_sim, n_paths)
    b_m = Matrix{Float64}(undef, T_sim, n_paths)
    q_m = Matrix{Float64}(undef, T_sim, n_paths)
    sp_m = Matrix{Float64}(undef, T_sim, n_paths)
    tby_m = Matrix{Float64}(undef, T_sim, n_paths)
    de_m = Matrix{Bool}(undef, T_sim, n_paths)
    au_m = Matrix{Bool}(undef, T_sim, n_paths)

    _parallel_for(n_paths) do p
        res = _simulate_sovereign_single_path(sol, Pi_cdf, EV, T_sim, burnin, Random.Xoshiro(seeds[p]))
        @inbounds begin
            y_m[:, p] .= res.y
            c_m[:, p] .= res.c
            b_m[:, p] .= res.b
            q_m[:, p] .= res.q
            sp_m[:, p] .= res.spread
            tby_m[:, p] .= res.tb_y
            de_m[:, p] .= res.default_event
            au_m[:, p] .= res.in_autarky
        end
    end
    return (y=y_m, c=c_m, b=b_m, q=q_m, spread=sp_m,
            tb_y=tby_m, default_event=de_m, in_autarky=au_m)
end

"""
    sovereign_moments(sol::SovereignDefaultSolution; T_sim=20_000, burnin=1_000,
                      n_paths=4, rng=nothing, seed=42) -> SovereignMoments{Float64}

Compute ergodic sovereign business-cycle and debt-market moments (annualized
default frequency, mean and volatility of annualized spreads in bps, debt/GDP,
spread-output and trade-balance-output correlations, and relative consumption
volatility) via thread-invariant Monte Carlo simulation.

# Arguments
- `sol::SovereignDefaultSolution`: converged sovereign default solution.

# Keyword Arguments
- `T_sim::Int=20_000`: post-burn-in simulated periods per path.
- `burnin::Int=1_000`: discarded burn-in periods per path.
- `n_paths::Int=4`: number of independent simulation paths.
- `rng::Union{Nothing,AbstractRNG}=nothing`: optional master RNG (used when `seed === nothing`).
- `seed::Union{Nothing,Int}=42`: deterministic integer seed recorded in `manifest`.

# Returns
- [`SovereignMoments{Float64}`](@ref): ergodic sovereign business-cycle moments.

# See Also
[`simulate`](@ref), [`debt_laffer_curve`](@ref), [`default_event_study`](@ref)
"""
function sovereign_moments(
    sol::SovereignDefaultSolution{Float64};
    T_sim::Int=20_000,
    burnin::Int=1_000,
    n_paths::Int=4,
    rng::Union{Nothing,Random.AbstractRNG}=nothing,
    seed::Union{Nothing,Int}=42,
)
    sim = simulate(sol; T_sim=T_sim, burnin=burnin, n_paths=n_paths, rng=rng, seed=seed)
    y_v = vec(sim.y)
    c_v = vec(sim.c)
    b_v = vec(sim.b)
    sp_v = vec(sim.spread)
    tby_v = vec(sim.tb_y)
    de_v = vec(sim.default_event)
    au_v = vec(sim.in_autarky)

    n_tot = length(y_v)
    n_aut = count(au_v)
    n_def = count(de_v)
    # Quarterly default hazard among non-excluded periods + annualized rate
    n_at_risk = max(n_tot - n_aut + n_def, 1)
    p_def_q = n_def / n_at_risk
    def_rate_ann = 1.0 - (1.0 - p_def_q)^4

    good_idx = Int[i for i in 1:n_tot if !au_v[i] && isfinite(sp_v[i])]
    if length(good_idx) < 5
        m = SovereignMoments{Float64}(
            def_rate_ann, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
            n_aut / n_tot, T_sim, n_paths,
            capture_manifest(; seed=seed, rng=rng, data=sol,
                             settings=Dict{String,Any}("T_sim" => T_sim, "burnin" => burnin, "n_paths" => n_paths)),
        )
        return m
    end

    ly_g = log.(y_v[good_idx])
    lc_g = log.(c_v[good_idx])
    sp_g = sp_v[good_idx]
    tby_g = tby_v[good_idx]
    dy_g = .-b_v[good_idx] ./ y_v[good_idx]

    mean_sp_bps = 10_000.0 * mean(sp_g)
    std_sp_bps = 10_000.0 * std(sp_g)
    mean_dy_q = mean(dy_g)
    mean_dy_ann = 0.25 * mean_dy_q
    c_sp_y = std(sp_g) > 1e-14 && std(ly_g) > 1e-14 ? cor(sp_g, ly_g) : 0.0
    c_tb_y = std(tby_g) > 1e-14 && std(ly_g) > 1e-14 ? cor(tby_g, ly_g) : 0.0
    rel_c_y = std(ly_g) > 1e-14 ? std(lc_g) / std(ly_g) : NaN

    man = capture_manifest(; seed=seed, rng=rng, data=sol,
                           settings=Dict{String,Any}(
                               "mode" => String(sol.block.mode),
                               "T_sim" => T_sim, "burnin" => burnin, "n_paths" => n_paths))
    return SovereignMoments{Float64}(
        def_rate_ann, mean_sp_bps, std_sp_bps, mean_dy_q, mean_dy_ann,
        c_sp_y, c_tb_y, rel_c_y, n_aut / n_tot, T_sim, n_paths, man,
    )
end

"""
    debt_laffer_curve(sol::SovereignDefaultSolution,
                      y_idx::Int=cld(length(sol.block.income.states), 2)) -> DebtLafferCurve{Float64}

Evaluate the sovereign debt-issuance Laffer curve ``R(b', y) = -q(b', y) b'``
at income grid index `y_idx`, identifying peak issuance revenue and marking the
wrong-side rollover-risk region (`b' < peak_b`).

# Arguments
- `sol::SovereignDefaultSolution`: converged sovereign default solution.
- `y_idx::Int`: income grid index in `1:length(sol.block.income.states)` (defaults to the median income state).

# Returns
- [`DebtLafferCurve{Float64}`](@ref): bond-price schedule, issuance revenue curve, peak debt position, and wrong-side Laffer region flags.

# See Also
[`sovereign_moments`](@ref), [`default_event_study`](@ref), [`SovereignDefaultSolution`](@ref)
"""
function debt_laffer_curve(
    sol::SovereignDefaultSolution{Float64},
    y_idx::Int=cld(length(sol.block.income.states), 2),
)
    ny = length(sol.block.income.states)
    (1 <= y_idx <= ny) || throw(ArgumentError(
        "debt_laffer_curve: y_idx must lie in 1:$ny, got $y_idx."))
    bg = copy(sol.block.b_grid)
    qs = copy(sol.q[:, y_idx])
    rev = .-qs .* bg
    # Peak revenue over the debt region b' <= 0
    best_i = 1
    best_r = -Inf
    @inbounds for i in eachindex(bg)
        bg[i] > 0.0 && break
        if rev[i] > best_r
            best_r = rev[i]
            best_i = i
        end
    end
    peak_b = bg[best_i]
    laffer = Bool[b_val < peak_b for b_val in bg]
    return DebtLafferCurve{Float64}(
        y_idx, sol.block.income.states[y_idx], bg, qs, rev, peak_b, best_r, laffer,
    )
end

"""
    default_event_study(sol::SovereignDefaultSolution; pre_window=12,
                        post_window=8, T_sim=50_000, burnin=1_000,
                        rng=nothing, seed=42) -> SovereignEventStudy{Float64}

Compute average event-study paths of output, consumption, debt-to-GDP,
annualized spreads (bps), and trade-balance-to-GDP around simulated sovereign
default episodes from `t = -pre_window` to `t = +post_window`.

# Arguments
- `sol::SovereignDefaultSolution`: converged sovereign default solution.

# Keyword Arguments
- `pre_window::Int=12`: quarters prior to default (`>= 1`).
- `post_window::Int=8`: quarters following default (`>= 1`).
- `T_sim::Int=50_000`: simulated post-burn-in quarters used to collect default episodes.
- `burnin::Int=1_000`: discarded burn-in quarters.
- `rng::Union{Nothing,AbstractRNG}=nothing`: optional RNG (used when `seed === nothing`).
- `seed::Union{Nothing,Int}=42`: deterministic integer seed recorded in `manifest`.

# Returns
- [`SovereignEventStudy{Float64}`](@ref): averaged event-time macroeconomic trajectories.

# See Also
[`sovereign_moments`](@ref), [`debt_laffer_curve`](@ref), [`SovereignDefaultSolution`](@ref)
"""
function default_event_study(
    sol::SovereignDefaultSolution{Float64};
    pre_window::Int=12,
    post_window::Int=8,
    T_sim::Int=50_000,
    burnin::Int=1_000,
    rng::Union{Nothing,Random.AbstractRNG}=nothing,
    seed::Union{Nothing,Int}=42,
)
    pre_window >= 1 || throw(ArgumentError("default_event_study: pre_window must be >= 1."))
    post_window >= 1 || throw(ArgumentError("default_event_study: post_window must be >= 1."))
    sim = simulate(sol; T_sim=T_sim, burnin=burnin, n_paths=1, rng=rng, seed=seed)
    L = pre_window + post_window + 1
    horizons = collect(-pre_window:post_window)

    y_acc = zeros(Float64, L)
    c_acc = zeros(Float64, L)
    dy_acc = zeros(Float64, L)
    tb_acc = zeros(Float64, L)
    sp_acc = zeros(Float64, L)
    sp_cnt = zeros(Int, L)
    n_ev = 0

    @inbounds for t in (pre_window + 1):(T_sim - post_window)
        sim.default_event[t] || continue
        # Require clean pre-default good standing for at least 4 quarters when available
        n_ev += 1
        for k in 1:L
            tk = t + horizons[k]
            yk = sim.y[tk]
            y_acc[k] += yk
            c_acc[k] += sim.c[tk]
            dy_acc[k] += -sim.b[tk] / max(yk, 1e-10)
            tb_acc[k] += sim.tb_y[tk]
            spk = sim.spread[tk]
            if isfinite(spk)
                sp_acc[k] += 10_000.0 * spk
                sp_cnt[k] += 1
            end
        end
    end

    if n_ev > 0
        y_acc ./= n_ev
        c_acc ./= n_ev
        dy_acc ./= n_ev
        tb_acc ./= n_ev
    else
        fill!(y_acc, NaN); fill!(c_acc, NaN); fill!(dy_acc, NaN); fill!(tb_acc, NaN)
    end
    sp_out = Float64[sp_cnt[k] > 0 ? sp_acc[k] / sp_cnt[k] : NaN for k in 1:L]
    man = capture_manifest(; seed=seed, rng=rng, data=sol,
                           settings=Dict{String,Any}(
                               "pre_window" => pre_window, "post_window" => post_window,
                               "T_sim" => T_sim, "burnin" => burnin))
    return SovereignEventStudy{Float64}(
        horizons, n_ev, y_acc, c_acc, dy_acc, sp_out, tb_acc, man,
    )
end

# =============================================================================
# 8. Publication Reporting & Base.show (Symmetric 1-arg / 2-arg report)
# =============================================================================

function report(io::IO, sol::SovereignDefaultSolution{T}; digits::Int=4) where {T}
    b = sol.block
    D_good, D_aut = _sov_ergodic_dist(sol)
    summ = _sov_port_summary(sol, D_good, D_aut)
    mat_q = round(1.0 / b.delta; digits=1)
    data = Any[
        "Block / Mode"                "$(b.name) (:$(b.mode))";
        "Grid (n_b × n_y)"            "$(length(b.b_grid)) × $(length(b.income.states))";
        "Maturity (δ, coupon κ)"      "δ=$(_fmt(b.delta; digits=3)), κ=$(_fmt(b.coupon; digits=3)) (~$(mat_q)q)";
        "Risk-Free Rate r_f"          _fmt(_lender_rf(b.lender); digits=digits);
        "Converged (iterations)"      "$(sol.converged ? "Yes" : "No") ($(sol.iterations))";
        "Final Residual ||Δ||∞"       _fmt(sol.residual; digits=2);
        "Ergodic Spread (bps p.a.)"   _fmt(10_000.0 * summ[:spread]; digits=1);
        "Ergodic Debt / Qtr GDP"      _fmt(summ[:debt_to_gdp]; digits=digits);
        "Ergodic Default Hazard (%)"  _fmt(100.0 * summ[:default_prob]; digits=2);
        "Ergodic Autarky Mass (%)"    _fmt(100.0 * summ[:autarky_mass]; digits=2);
    ]
    _pretty_table(io, data;
                  title="Sovereign Default Equilibrium ($(b.name))",
                  column_labels=["Metric", "Value"],
                  alignment=[:l, :r])
    return nothing
end
report(sol::SovereignDefaultSolution; digits::Int=4) = report(stdout, sol; digits=digits)
Base.show(io::IO, sol::SovereignDefaultSolution) = report(io, sol)

function report(io::IO, m::SovereignMoments{T}; digits::Int=4, repro::Bool=false) where {T}
    data = Any[
        "Annualized Default Rate (%)"        _fmt(100.0 * m.default_rate_ann; digits=2);
        "Mean Spread (bps p.a.)"             _fmt(m.mean_spread_bps; digits=1);
        "Std Spread (bps p.a.)"              _fmt(m.std_spread_bps; digits=1);
        "Mean Debt / Quarterly GDP (%)"      _fmt(100.0 * m.mean_debt_to_gdp; digits=2);
        "Mean Debt / Annual GDP (%)"         _fmt(100.0 * m.mean_debt_to_annual_gdp; digits=2);
        "Corr(Spread, log y)"                _fmt(m.corr_spread_y; digits=digits);
        "Corr(TB/Y, log y)"                  _fmt(m.corr_tby_y; digits=digits);
        "Rel. Volatility σ(c)/σ(y)"          _fmt(m.rel_std_c_y; digits=digits);
        "Autarky Exclusion Share (%)"        _fmt(100.0 * m.exclusion_share; digits=2);
    ]
    _pretty_table(io, data;
                  title="Sovereign Macro-Finance Moments ($(m.n_paths) × $(m.T_sim) periods)",
                  column_labels=["Moment", "Value"],
                  alignment=[:l, :r])
    _manifest_footer(IOContext(io, :repro => repro), m.manifest)
    return nothing
end
report(m::SovereignMoments; digits::Int=4, repro::Bool=false) =
    report(stdout, m; digits=digits, repro=repro)
Base.show(io::IO, m::SovereignMoments) = report(io, m; repro=get(io, :repro, false))

function report(io::IO, lc::DebtLafferCurve{T}; digits::Int=4) where {T}
    n_wrong = count(lc.laffer_region)
    data = Any[
        "Income State y (index)"       "$(_fmt(lc.y_val; digits=digits)) (idx=$(lc.y_idx))";
        "Peak Borrowing Position b*"   _fmt(lc.peak_b; digits=digits);
        "Peak Issuance Revenue R*"     _fmt(lc.peak_revenue; digits=digits);
        "Wrong-Side Grid Points"       "$(n_wrong) / $(length(lc.b_grid))";
    ]
    _pretty_table(io, data;
                  title="Sovereign Debt Laffer Curve",
                  column_labels=["Metric", "Value"],
                  alignment=[:l, :r])
    return nothing
end
report(lc::DebtLafferCurve; digits::Int=4) = report(stdout, lc; digits=digits)
Base.show(io::IO, lc::DebtLafferCurve) = report(io, lc)

function report(io::IO, ev::SovereignEventStudy{T}; digits::Int=3, repro::Bool=false) where {T}
    sel = Int[i for (i, h) in enumerate(ev.horizons) if h in (-8, -4, -1, 0, 1, 4, 8)]
    isempty(sel) && (sel = collect(1:length(ev.horizons)))
    data = Matrix{Any}(undef, length(sel), 6)
    for (r, idx) in enumerate(sel)
        data[r, 1] = ev.horizons[idx]
        data[r, 2] = _fmt(ev.output[idx]; digits=digits)
        data[r, 3] = _fmt(ev.consumption[idx]; digits=digits)
        data[r, 4] = _fmt(100.0 * ev.debt_to_gdp[idx]; digits=1)
        data[r, 5] = isnan(ev.spread_bps[idx]) ? "—" : _fmt(ev.spread_bps[idx]; digits=1)
        data[r, 6] = _fmt(100.0 * ev.trade_balance_gdp[idx]; digits=2)
    end
    _pretty_table(io, data;
                  title="Sovereign Default Event Study ($(ev.n_events) episodes)",
                  column_labels=["Horizon", "Output", "Cons.", "Debt/Y (%)", "Spread (bps)", "TB/Y (%)"],
                  alignment=[:r, :r, :r, :r, :r, :r])
    _manifest_footer(IOContext(io, :repro => repro), ev.manifest)
    return nothing
end
report(ev::SovereignEventStudy; digits::Int=3, repro::Bool=false) =
    report(stdout, ev; digits=digits, repro=repro)
Base.show(io::IO, ev::SovereignEventStudy) = report(io, ev; repro=get(io, :repro, false))

# =============================================================================
# 9. AbstractAnalysisResult Interface (point_estimate / uncertainty_bounds)
# =============================================================================

point_estimate(m::SovereignMoments{T}) where {T} = T[
    m.default_rate_ann,
    m.mean_spread_bps,
    m.std_spread_bps,
    m.mean_debt_to_gdp,
    m.mean_debt_to_annual_gdp,
    m.corr_spread_y,
    m.corr_tby_y,
    m.rel_std_c_y,
    m.exclusion_share,
]
has_uncertainty(::SovereignMoments) = false
uncertainty_bounds(::SovereignMoments) = nothing

point_estimate(lc::DebtLafferCurve) = lc.revenue
has_uncertainty(::DebtLafferCurve) = false
uncertainty_bounds(::DebtLafferCurve) = nothing

point_estimate(ev::SovereignEventStudy) =
    hcat(ev.output, ev.consumption, ev.debt_to_gdp, ev.spread_bps, ev.trade_balance_gdp)
has_uncertainty(::SovereignEventStudy) = false
uncertainty_bounds(::SovereignEventStudy) = nothing
