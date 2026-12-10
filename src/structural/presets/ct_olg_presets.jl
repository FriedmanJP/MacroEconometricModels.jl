# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Continuous-time HJB-KFE and overlapping-generations presets
(`Presets.continuous_aiyagari`, `kmv_two_asset`, `blanchard_olg`, `lifecycle_olg`).
"""

"""
    Presets.continuous_aiyagari(; alpha=0.36, rho=0.05, sigma=2.0, delta=0.05,
                                  Z=1.0, z=[0.1, 0.2], lambda=[0.5, 0.5],
                                  a_min=0.0, a_max=30.0, I=500, dt=0.25,
                                  info=FullInformation(), block_only=false)

Continuous-time one-asset Aiyagari economy solved by implicit upwind HJB-KFE
(Achdou et al. 2022), composed with the shared Cobb–Douglas production block.

# Keyword Arguments
- `alpha::Real=0.36`: capital share.
- `rho::Real=0.05`: household discount rate.
- `sigma::Real=2.0`: CRRA risk aversion.
- `delta::Real=0.05`: capital depreciation rate.
- `Z::Real=1.0`: steady-state aggregate TFP level.
- `z::AbstractVector=[0.1, 0.2]`: two-state Poisson labor productivity levels.
- `lambda::AbstractVector=[0.5, 0.5]`: two-state Poisson switching intensities.
- `a_min::Real=0.0`: lower borrowing limit on wealth.
- `a_max::Real=30.0`: upper bound of the wealth grid.
- `I::Int=500`: number of wealth grid points.
- `dt::Real=0.25`: time step used for continuous-time transition linearization.
- `info::AbstractInformationStructure=FullInformation()`: household expectation / information-friction structure.
- `block_only::Bool=false`: return only the [`ContinuousTimeAgentBlock`](@ref) instead of the composed [`Economy`](@ref).
"""
function continuous_aiyagari(; alpha::Real=0.36, rho::Real=0.05, sigma::Real=2.0,
                             delta::Real=0.05, Z::Real=1.0,
                             z::AbstractVector=[0.1, 0.2],
                             lambda::AbstractVector=[0.5, 0.5],
                             a_min::Real=0.0, a_max::Real=30.0, I::Int=500,
                             dt::Real=0.25,
                             info::AbstractInformationStructure=FullInformation(),
                             block_only::Bool=false)
    m = CTAiyagari(; alpha=alpha, rho=rho, sigma=sigma, delta=delta, Z=Z,
                   z=z, lambda=lambda, a_min=a_min, a_max=a_max, I=I)
    pi1 = m.income.lambda[2] / (m.income.lambda[1] + m.income.lambda[2])
    L_bar = pi1 * m.income.z[1] + (1.0 - pi1) * m.income.z[2]
    params = Dict{Symbol,Float64}(
        :alpha => Float64(alpha), :rho => Float64(rho), :sigma => Float64(sigma),
        :delta => Float64(delta), :Z => Float64(Z), :L_bar => Float64(L_bar),
        :rho_z => 0.85, :sigma_z => 0.01,
    )
    ct_blk = ContinuousTimeAgentBlock(
        :household, Symbol[:r, :w], Symbol[:A, :C], m, params, info, Float64(dt), 1e-4)
    block_only && return ct_blk

    firms = cobb_douglas_firm_block(; alpha=alpha, delta=delta, L=L_bar)
    mkt = asset_market_block()
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K],
        :ge_targets => Symbol[:asset_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => Float64(Z)),
        :shock_rho => 0.85,
        :shock_sigma => 0.01,
    ]
    return Economy(firms, ct_blk, mkt; name=:continuous_aiyagari, metadata=meta)
end

"""
    Presets.kmv_two_asset(; sigma=2.0, rho=0.06, r_a=0.05, r_b=0.02, chi=2.0,
                            w=1.0, z=[0.8, 1.2], lambda=[0.5, 0.5],
                            b_max=20.0, a_max=20.0, Ib=40, Ia=40,
                            cost=:kinked, chi0=0.04383, chi1=0.48236,
                            chi2=0.40176, a_kink=0.0219, alpha=0.36,
                            delta=0.05, Z=1.0, B_supply=1.0, dt=0.25,
                            info=FullInformation(), block_only=false)

Continuous-time two-asset HANK economy (Kaplan, Moll & Violante 2018; Achdou et
al. 2022) with liquid/illiquid wealth and kinked or quadratic adjustment costs.

# Keyword Arguments
- `sigma::Real=2.0`: CRRA risk aversion.
- `rho::Real=0.06`: household discount rate.
- `r_a::Real=0.05`: initial illiquid asset return.
- `r_b::Real=0.02`: initial liquid asset return.
- `chi::Real=2.0`: quadratic adjustment-cost scale (`cost === :quadratic`).
- `w::Real=1.0`: initial wage rate.
- `z::AbstractVector=[0.8, 1.2]`: two-state Poisson labor productivity levels.
- `lambda::AbstractVector=[0.5, 0.5]`: two-state Poisson switching intensities.
- `b_max::Real=20.0`: upper bound of the liquid asset grid.
- `a_max::Real=20.0`: upper bound of the illiquid asset grid.
- `Ib::Int=40`: number of liquid asset grid points.
- `Ia::Int=40`: number of illiquid asset grid points.
- `cost::Symbol=:kinked`: adjustment-cost specification (`:kinked` or `:quadratic`).
- `chi0::Real=0.04383`: linear kinked adjustment-cost parameter.
- `chi1::Real=0.48236`: convex kinked adjustment-cost scale parameter.
- `chi2::Real=0.40176`: convex kinked adjustment-cost exponent parameter.
- `a_kink::Real=0.0219`: illiquid-asset regularization offset in the kinked cost.
- `alpha::Real=0.36`: capital share.
- `delta::Real=0.05`: capital depreciation rate.
- `Z::Real=1.0`: steady-state aggregate TFP level.
- `B_supply::Real=1.0`: net supply of liquid government bonds.
- `dt::Real=0.25`: time step used for continuous-time transition dynamics.
- `info::AbstractInformationStructure=FullInformation()`: household information structure.
- `block_only::Bool=false`: return only the [`ContinuousTimeAgentBlock`](@ref) instead of the composed [`Economy`](@ref).
"""
function kmv_two_asset(; sigma::Real=2.0, rho::Real=0.06, r_a::Real=0.05,
                       r_b::Real=0.02, chi::Real=2.0, w::Real=1.0,
                       z::AbstractVector=[0.8, 1.2],
                       lambda::AbstractVector=[0.5, 0.5],
                       b_max::Real=20.0, a_max::Real=20.0, Ib::Int=40, Ia::Int=40,
                       cost::Symbol=:kinked, chi0::Real=0.04383, chi1::Real=0.48236,
                       chi2::Real=0.40176, a_kink::Real=0.0219,
                       alpha::Real=0.36, delta::Real=0.05, Z::Real=1.0,
                       B_supply::Real=1.0, dt::Real=0.25,
                       info::AbstractInformationStructure=FullInformation(),
                       block_only::Bool=false)
    m = CTTwoAsset(; sigma=sigma, rho=rho, r_a=r_a, r_b=r_b, chi=chi, w=w,
                   z=z, lambda=lambda, b_max=b_max, a_max=a_max, Ib=Ib, Ia=Ia,
                   cost=cost, chi0=chi0, chi1=chi1, chi2=chi2, a_kink=a_kink,
                   alpha=alpha, delta=delta, Z=Z, B_supply=B_supply)
    pi1 = m.income.lambda[2] / (m.income.lambda[1] + m.income.lambda[2])
    L_bar = pi1 * m.income.z[1] + (1.0 - pi1) * m.income.z[2]
    params = Dict{Symbol,Float64}(
        :sigma => Float64(sigma), :rho => Float64(rho), :alpha => Float64(alpha),
        :delta => Float64(delta), :Z => Float64(Z), :B_supply => Float64(B_supply),
        :L_bar => Float64(L_bar),
    )
    ct_blk = ContinuousTimeAgentBlock(
        :household, Symbol[:r_a, :r_b, :w, :tau], Symbol[:A, :B, :C],
        m, params, info, Float64(dt), 1e-4)
    block_only && return ct_blk

    firms = two_asset_firm_block(; alpha=alpha, delta=delta, L=L_bar, B_supply=B_supply)
    mkt = two_asset_market_block(; B_supply=B_supply)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K, :r_b],
        :ge_targets => Symbol[:asset_mkt, :bond_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => Float64(Z)),
    ]
    return Economy(firms, ct_blk, mkt; name=:kmv_two_asset, metadata=meta)
end

"""
    Presets.blanchard_olg(; alpha=0.36, beta=0.96, delta=0.08, gamma=0.98,
                            Z=1.0, b=0.0, rho_z=0.95, sigma_z=0.01) -> Economy

Blanchard (1985) perpetual-youth overlapping-generations economy compiled
natively onto the v2.0 `EquationBlock` / `Economy` IR, reproducing the exact
stationary equilibrium and saddle-path eigenvalue of `BlanchardOLG`.

# Keyword Arguments
- `alpha::Real=0.36`: capital share in `(0, 1)`.
- `beta::Real=0.96`: subjective discount factor in `(0, 1)`.
- `delta::Real=0.08`: capital depreciation rate.
- `gamma::Real=0.98`: per-period survival probability in `(0, 1]` (`1` gives the Ramsey limit).
- `Z::Real=1.0`: steady-state TFP level.
- `b::Real=0.0`: steady-state government debt stock.
- `rho_z::Real=0.95`: AR(1) persistence of the log-TFP shock.
- `sigma_z::Real=0.01`: standard deviation of the TFP innovation.
"""
function blanchard_olg(; alpha::Real=0.36, beta::Real=0.96, delta::Real=0.08,
                       gamma::Real=0.98, Z::Real=1.0, b::Real=0.0,
                       rho_z::Real=0.95, sigma_z::Real=0.01)
    0 < gamma <= 1 || throw(ArgumentError("blanchard_olg: gamma must be in (0, 1], got $gamma."))
    0 < beta < 1 || throw(ArgumentError("blanchard_olg: beta must be in (0, 1), got $beta."))
    0 < alpha < 1 || throw(ArgumentError("blanchard_olg: alpha must be in (0, 1), got $alpha."))

    blk = EquationBlock(
        :blanchard_olg;
        params=[
            :alpha => Float64(alpha),
            :beta => Float64(beta),
            :delta => Float64(delta),
            :gamma => Float64(gamma),
            :Z_bar => Float64(Z),
            :b_debt => Float64(b),
            :rho_z => Float64(rho_z),
            :sigma_z => Float64(sigma_z),
            :lam_olg => :((1.0 - beta * gamma) * (1.0 - gamma) / gamma),
        ],
        variables=[:k, :C, :r, :w, :z],
        shocks=[:eps_z => :sigma_z],
        equations=[
            :euler  => :(C[t + 1] = (1.0 + r[t + 1]) * (beta * C[t] - lam_olg * (k[t] + b_debt))),
            :budget => :(k[t] = (1.0 + r[t]) * k[t - 1] + w[t] - C[t]),
            :mpk    => :(r[t] = alpha * Z_bar * exp(z[t]) * k[t - 1]^(alpha - 1.0) - delta),
            :mpl    => :(w[t] = (1.0 - alpha) * Z_bar * exp(z[t]) * k[t - 1]^alpha),
            :tfp    => :(z[t] = rho_z * z[t - 1] + eps_z[t]),
        ],
    )
    return Economy(blk; name=:blanchard_olg, compile_now=true)
end

"""
    Presets.lifecycle_olg(; J=60, J_retire=45, survival=0.99, earnings=nothing,
                            income=nothing, a_max=60.0, n_a=200, beta=0.97,
                            sigma=2.0, alpha=0.36, delta=0.06, Z=1.0,
                            n_pop=0.0, replacement=0.4, credit_limit=0.0,
                            annuities=true, grid_type=:double_exp,
                            info=FullInformation(), block_only=false)

Finite-age Auerbach–Kotlikoff / İmrohoroğlu–İmrohoroğlu–Joines life-cycle OLG
economy composed with the shared Cobb–Douglas production block.

# Keyword Arguments
- `J::Int=60`: maximum household lifespan in periods.
- `J_retire::Int=45`: first retirement age.
- `survival=0.99`: scalar or length-`J` survival probability vector.
- `earnings=nothing`: optional length-`J` deterministic age-earnings profile (`nothing` uses the default hump profile).
- `income=nothing`: optional [`IncomeProcess`](@ref) in levels (`nothing` uses `lifecycle_income(0.95, 0.2, 5)`).
- `a_max::Real=60.0`: upper bound of the asset grid.
- `n_a::Int=200`: number of asset grid points.
- `beta::Real=0.97`: subjective discount factor.
- `sigma::Real=2.0`: CRRA risk aversion.
- `alpha::Real=0.36`: capital share.
- `delta::Real=0.06`: capital depreciation rate.
- `Z::Real=1.0`: steady-state TFP level.
- `n_pop::Real=0.0`: population growth rate.
- `replacement::Real=0.4`: pay-as-you-go pension replacement ratio.
- `credit_limit::Real=0.0`: lower asset borrowing limit.
- `annuities::Bool=true`: actuarially fair annuities (`true`) or lump-sum accidental bequest rebates (`false`).
- `grid_type::Symbol=:double_exp`: asset grid spacing passed to [`HAGrid`](@ref).
- `info::AbstractInformationStructure=FullInformation()`: household information structure.
- `block_only::Bool=false`: return only the [`LifeCycleAgentBlock`](@ref) instead of the composed [`Economy`](@ref).
"""
function lifecycle_olg(; J::Int=60, J_retire::Int=45, survival=0.99,
                       earnings=nothing, income=nothing, a_max::Real=60.0,
                       n_a::Int=200, beta::Real=0.97, sigma::Real=2.0,
                       alpha::Real=0.36, delta::Real=0.06, Z::Real=1.0,
                       n_pop::Real=0.0, replacement::Real=0.4,
                       credit_limit::Real=0.0, annuities::Bool=true,
                       grid_type::Symbol=:double_exp,
                       info::AbstractInformationStructure=FullInformation(),
                       block_only::Bool=false)
    inc = income === nothing ? lifecycle_income(0.95, 0.2, 5) : income
    m = LifeCycleOLG(; J=J, J_retire=J_retire, survival=survival,
                     earnings=earnings, income=inc, a_max=a_max, n_a=n_a,
                     beta=beta, sigma=sigma, alpha=alpha, delta=delta, Z=Z,
                     n_pop=n_pop, replacement=replacement,
                     credit_limit=credit_limit, annuities=annuities,
                     grid_type=grid_type)
    cohort = _lc_cohort_mass(m)
    L_agg = Float64(_lc_labor(m, cohort))
    params = Dict{Symbol,Float64}(
        :beta => Float64(beta), :sigma => Float64(sigma), :alpha => Float64(alpha),
        :delta => Float64(delta), :Z => Float64(Z), :L_bar => L_agg,
        :rho_z => 0.85, :sigma_z => 0.01,
    )
    lc_blk = LifeCycleAgentBlock(
        :cohorts, Symbol[:r, :w], Symbol[:A, :C], m, params, info, 1e-4)
    block_only && return lc_blk

    firms = cobb_douglas_firm_block(; alpha=alpha, delta=delta, L=L_agg)
    mkt = asset_market_block()
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K],
        :ge_targets => Symbol[:asset_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => Float64(Z)),
        :shock_rho => 0.85,
        :shock_sigma => 0.01,
    ]
    return Economy(firms, lc_blk, mkt; name=:lifecycle_olg, metadata=meta)
end
