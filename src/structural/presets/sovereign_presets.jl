# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Canonical sovereign default and endogenous default-risk bond pricing presets:
# - Presets.arellano_2008: Arellano (2008) 1-period sovereign debt model.
# - Presets.chatterjee_eyigungor_2012: Chatterjee & Eyigungor (2012) 20-quarter long-term debt model.
# - Presets.hatchondo_martinez_2009: Hatchondo & Martinez (2009) long-duration continuous-interpolation benchmark.

"""
    Presets.arellano_2008(; beta=0.953, gamma=2.0, r_f=0.017,
                            theta_reentry=0.282, rho_y=0.945, sigma_y=0.025,
                            y_hat_fraction=0.969, n_b=151, b_min=-0.45,
                            b_max=0.05, n_y=21, mode=:discrete,
                            damping=0.5, howard_steps=10, max_iter=500,
                            tol=1e-6, block_only=false) -> Economy

Arellano (2008) canonical one-period sovereign default economy calibrated to
Argentina, pairing asymmetric ceiling default output costs ([`ArellanoCost`](@ref))
with risk-neutral international lenders ([`RiskNeutralLender`](@ref)) inside an
open-world [`EndogenousPricingBlock`](@ref).

# Keyword Arguments
- `beta::Real=0.953`: sovereign quarterly discount factor in `(0, 1)`.
- `gamma::Real=2.0`: CRRA coefficient of relative risk aversion.
- `r_f::Real=0.017`: quarterly international risk-free interest rate.
- `theta_reentry::Real=0.282`: quarterly market re-entry probability after default.
- `rho_y::Real=0.945`: AR(1) persistence of log sovereign output.
- `sigma_y::Real=0.025`: innovation standard deviation of log sovereign output.
- `y_hat_fraction::Real=0.969`: autarky output ceiling as a fraction of mean output.
- `n_b::Int=151`: number of net-foreign-asset grid points.
- `b_min::Real=-0.45`: lower bound of the net-foreign-asset grid (maximum debt `-b_min`).
- `b_max::Real=0.05`: upper bound of the net-foreign-asset grid.
- `n_y::Int=21`: number of Tauchen discrete income states.
- `mode::Symbol=:discrete`: solver backend (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`, or `:taste_shocks`).
- `damping::Real=0.5`: bond-price fixed-point damping weight in `(0, 1]`.
- `howard_steps::Int=10`: Howard policy-evaluation steps per Bellman iteration.
- `max_iter::Int=500`: maximum outer fixed-point iterations.
- `tol::Real=1e-6`: sup-norm convergence tolerance.
- `block_only::Bool=false`: return only the [`EndogenousPricingBlock`](@ref) instead of wrapping it in [`Economy`](@ref).

# Returns
- [`Economy`](@ref) (or [`EndogenousPricingBlock`](@ref) when `block_only=true`).

# References
- Arellano, Cristina. 2008. "Default Risk and Income Fluctuations in Emerging
  Economies." *American Economic Review* 98 (3): 690–712.

# See Also
[`Presets.chatterjee_eyigungor_2012`](@ref), [`Presets.hatchondo_martinez_2009`](@ref),
[`EndogenousPricingBlock`](@ref)
"""
function arellano_2008(;
    beta::Real=0.953,
    gamma::Real=2.0,
    r_f::Real=0.017,
    theta_reentry::Real=0.282,
    rho_y::Real=0.945,
    sigma_y::Real=0.025,
    y_hat_fraction::Real=0.969,
    n_b::Int=151,
    b_min::Real=-0.45,
    b_max::Real=0.05,
    n_y::Int=21,
    mode::Symbol=:discrete,
    damping::Real=0.5,
    howard_steps::Int=10,
    max_iter::Int=500,
    tol::Real=1e-6,
    block_only::Bool=false,
)
    inc = _build_sovereign_income(Float64(rho_y), Float64(sigma_y), n_y, 0.0, 3.0)
    mean_y = sum(inc.stationary_dist .* inc.states)
    cost = ArellanoCost(; y_hat_fraction=Float64(y_hat_fraction), mean_y=mean_y)
    lender = RiskNeutralLender(Float64(r_f))
    blk = EndogenousPricingBlock(;
        name=:arellano_2008,
        b_min=Float64(b_min), b_max=Float64(b_max), n_b=n_b,
        income=inc, rho_y=Float64(rho_y), sigma_y=Float64(sigma_y),
        beta=Float64(beta), gamma=Float64(gamma),
        theta_reentry=Float64(theta_reentry),
        delta=1.0, coupon=0.0, recovery=0.0,
        default_cost=cost, lender=lender,
        mode=mode, damping=Float64(damping),
        howard_steps=howard_steps, max_iter=max_iter, tol=Float64(tol),
    )
    block_only && return blk
    meta = Pair{Symbol,Any}[
        :ge_exogenous => Dict{Symbol,Float64}(:r_f => Float64(r_f)),
    ]
    return Economy(blk; name=:arellano_2008, metadata=meta)
end

"""
    Presets.chatterjee_eyigungor_2012(; beta=0.954, gamma=2.0, r_f=0.01,
                                        theta_reentry=0.0385, delta=0.05,
                                        coupon=0.03, rho_y=0.9485,
                                        sigma_y=0.0271, d0=-0.18819,
                                        d1=0.24558, m_bar=0.006, n_b=121,
                                        b_min=-1.0, b_max=0.05, n_y=21,
                                        mode=:chatterjee_eyigungor,
                                        damping=0.25, howard_steps=20,
                                        max_iter=600, tol=1e-6,
                                        block_only=false) -> Economy

Chatterjee & Eyigungor (2012) long-term sovereign debt economy (20-quarter
average maturity, `delta = 0.05, coupon = 0.03`) with convex quadratic default
output costs ([`QuadraticCost`](@ref)) and bounded continuous transitory income
shocks ``m \\sim U[-\\bar{m}, \\bar{m}]`` guaranteeing monotone limit-cycle-free
convergence on long-term debt.

# Keyword Arguments
- `beta::Real=0.954`: sovereign quarterly discount factor in `(0, 1)`.
- `gamma::Real=2.0`: CRRA risk aversion.
- `r_f::Real=0.01`: quarterly international risk-free interest rate.
- `theta_reentry::Real=0.0385`: quarterly re-entry probability after default.
- `delta::Real=0.05`: per-quarter debt maturation fraction (`1 / delta = 20` quarters).
- `coupon::Real=0.03`: per-quarter coupon on non-maturing debt.
- `rho_y::Real=0.9485`: AR(1) persistence of persistent log output.
- `sigma_y::Real=0.0271`: innovation standard deviation of persistent log output.
- `d0::Real=-0.18819`: linear parameter of [`QuadraticCost`](@ref).
- `d1::Real=0.24558`: quadratic parameter of [`QuadraticCost`](@ref).
- `m_bar::Real=0.006`: half-width of the bounded i.i.d. transitory income shock `m`.
- `n_b::Int=121`: number of debt grid points.
- `b_min::Real=-1.0`: minimum net foreign assets (maximum debt `-b_min`).
- `b_max::Real=0.05`: maximum net foreign assets.
- `n_y::Int=21`: number of discrete persistent income states.
- `mode::Symbol=:chatterjee_eyigungor`: solver backend (`:chatterjee_eyigungor`, `:taste_shocks`, `:interpolated`, or `:discrete`).
- `damping::Real=0.25`: bond-price relaxation weight in `(0, 1]`.
- `howard_steps::Int=20`: defect-correction Howard acceleration steps per outer iteration.
- `max_iter::Int=600`: maximum fixed-point iterations.
- `tol::Real=1e-6`: sup-norm convergence tolerance.
- `block_only::Bool=false`: return only the [`EndogenousPricingBlock`](@ref) instead of wrapping it in [`Economy`](@ref).

# Returns
- [`Economy`](@ref) (or [`EndogenousPricingBlock`](@ref) when `block_only=true`).

# References
- Chatterjee, Satyajit, and Burcu Eyigungor. 2012. "Maturity, Indebtedness,
  and Default Risk." *American Economic Review* 102 (6): 2674–2699.

# See Also
[`Presets.arellano_2008`](@ref), [`Presets.hatchondo_martinez_2009`](@ref),
[`QuadraticCost`](@ref)
"""
function chatterjee_eyigungor_2012(;
    beta::Real=0.954,
    gamma::Real=2.0,
    r_f::Real=0.01,
    theta_reentry::Real=0.0385,
    delta::Real=0.05,
    coupon::Real=0.03,
    rho_y::Real=0.9485,
    sigma_y::Real=0.0271,
    d0::Real=-0.18819,
    d1::Real=0.24558,
    m_bar::Real=0.006,
    n_b::Int=121,
    b_min::Real=-1.0,
    b_max::Real=0.05,
    n_y::Int=21,
    mode::Symbol=:chatterjee_eyigungor,
    damping::Real=0.25,
    howard_steps::Int=20,
    max_iter::Int=600,
    tol::Real=1e-6,
    block_only::Bool=false,
)
    cost = QuadraticCost(Float64(d0), Float64(d1))
    lender = RiskNeutralLender(Float64(r_f))
    blk = EndogenousPricingBlock(;
        name=:chatterjee_eyigungor_2012,
        b_min=Float64(b_min), b_max=Float64(b_max), n_b=n_b,
        n_y=n_y, rho_y=Float64(rho_y), sigma_y=Float64(sigma_y),
        beta=Float64(beta), gamma=Float64(gamma),
        theta_reentry=Float64(theta_reentry),
        delta=Float64(delta), coupon=Float64(coupon), recovery=0.0,
        default_cost=cost, lender=lender,
        mode=mode, m_bar=Float64(m_bar),
        damping=Float64(damping), howard_steps=howard_steps,
        max_iter=max_iter, tol=Float64(tol),
    )
    block_only && return blk
    meta = Pair{Symbol,Any}[
        :ge_exogenous => Dict{Symbol,Float64}(:r_f => Float64(r_f)),
    ]
    return Economy(blk; name=:chatterjee_eyigungor_2012, metadata=meta)
end

"""
    Presets.hatchondo_martinez_2009(; beta=0.95, gamma=2.0, r_f=0.01,
                                      theta_reentry=1.0, delta=0.05,
                                      coupon=0.03, rho_y=0.90, sigma_y=0.025,
                                      loss_fraction=0.05, n_b=51, b_min=-0.90,
                                      b_max=0.05, n_y=15, mode=:interpolated,
                                      init_horizon=30, damping=0.5,
                                      max_iter=400, tol=1e-6,
                                      block_only=false) -> Economy

Hatchondo & Martinez (2009) / Hatchondo, Martinez & Sapriza (2010) long-duration
sovereign default benchmark solved via continuous PCHIP debt-choice
interpolation, exact continuous default-income threshold integration, and
finite-horizon backward warm-starting (`init_horizon`) to eliminate discrete
sawtooth bond-price artifacts.

# Keyword Arguments
- `beta::Real=0.95`: sovereign discount factor in `(0, 1)`.
- `gamma::Real=2.0`: CRRA risk aversion.
- `r_f::Real=0.01`: quarterly international risk-free interest rate.
- `theta_reentry::Real=1.0`: quarterly market re-entry probability after default (`1.0` matches Hatchondo and Martinez 2009 immediate re-entry with zero debt).
- `delta::Real=0.05`: per-quarter debt maturation fraction.
- `coupon::Real=0.03`: per-quarter coupon on non-maturing debt.
- `rho_y::Real=0.90`: AR(1) persistence of log output.
- `sigma_y::Real=0.025`: innovation standard deviation of log output.
- `loss_fraction::Real=0.05`: proportional autarky output loss passed to [`ProportionalCost`](@ref).
- `n_b::Int=51`: number of debt grid points.
- `b_min::Real=-0.90`: minimum net foreign assets.
- `b_max::Real=0.05`: maximum net foreign assets.
- `n_y::Int=15`: number of discrete income grid nodes.
- `mode::Symbol=:interpolated`: solver backend (`:interpolated`, `:discrete`, `:chatterjee_eyigungor`, or `:taste_shocks`).
- `init_horizon::Int=30`: finite-horizon backward induction warm-start periods.
- `damping::Real=0.5`: bond-price relaxation weight in `(0, 1]`.
- `max_iter::Int=400`: maximum fixed-point iterations after warm-start.
- `tol::Real=1e-6`: sup-norm convergence tolerance.
- `block_only::Bool=false`: return only the [`EndogenousPricingBlock`](@ref) instead of wrapping it in [`Economy`](@ref).

# Returns
- [`Economy`](@ref) (or [`EndogenousPricingBlock`](@ref) when `block_only=true`).

# References
- Hatchondo, Juan Carlos, and Leonardo Martinez. 2009. "Long-Duration Bonds
  and Sovereign Defaults." *Journal of International Economics* 79 (1): 117–125.
- Hatchondo, Juan Carlos, Leonardo Martinez, and Horacio Sapriza. 2010.
  "Quantitative Properties of Sovereign Default Models: Solution Methods
  Matter." *Review of Economic Dynamics* 13 (4): 919–933.

# See Also
[`Presets.arellano_2008`](@ref), [`Presets.chatterjee_eyigungor_2012`](@ref),
[`ProportionalCost`](@ref)
"""
function hatchondo_martinez_2009(;
    beta::Real=0.95,
    gamma::Real=2.0,
    r_f::Real=0.01,
    theta_reentry::Real=1.0,
    delta::Real=0.05,
    coupon::Real=0.03,
    rho_y::Real=0.90,
    sigma_y::Real=0.025,
    loss_fraction::Real=0.05,
    n_b::Int=51,
    b_min::Real=-0.90,
    b_max::Real=0.05,
    n_y::Int=15,
    mode::Symbol=:interpolated,
    init_horizon::Int=30,
    damping::Real=0.5,
    max_iter::Int=400,
    tol::Real=1e-6,
    block_only::Bool=false,
)
    cost = ProportionalCost(Float64(loss_fraction))
    lender = RiskNeutralLender(Float64(r_f))
    blk = EndogenousPricingBlock(;
        name=:hatchondo_martinez_2009,
        b_min=Float64(b_min), b_max=Float64(b_max), n_b=n_b,
        n_y=n_y, rho_y=Float64(rho_y), sigma_y=Float64(sigma_y),
        beta=Float64(beta), gamma=Float64(gamma),
        theta_reentry=Float64(theta_reentry),
        delta=Float64(delta), coupon=Float64(coupon), recovery=0.0,
        default_cost=cost, lender=lender,
        mode=mode, init_horizon=init_horizon,
        damping=Float64(damping), max_iter=max_iter, tol=Float64(tol),
    )
    block_only && return blk
    meta = Pair{Symbol,Any}[
        :ge_exogenous => Dict{Symbol,Float64}(:r_f => Float64(r_f)),
    ]
    return Economy(blk; name=:hatchondo_martinez_2009, metadata=meta)
end
