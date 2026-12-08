# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Discrete-time heterogeneous-agent, lumpy-firm, intermediary, and DCEGM
presets (`Presets.krusell_smith`, `one_asset_hank`, `two_asset_hank`,
`huggett`, `khan_thomas`, `bewley_banks`, `dcegm_retirement`).
"""

"""
    Presets.krusell_smith(; alpha=0.36, beta=0.99, delta=0.025, sigma=1.0,
                            rho_e=0.966, sd_log_e=0.5, n_e=7, n_a=200,
                            a_min=0.0, a_max=1000.0, rho_z=0.95, sigma_z=0.007,
                            distribution=:young, labor=nothing,
                            info=FullInformation(), block_only=false)

Canonical Krusell & Smith (1998) incomplete-markets production economy sharing
unified `params` and the shared Cobb–Douglas production block. Pass
`block_only=true` to return just the [`DiscreteHAAgentBlock`](@ref).
"""
function krusell_smith(; alpha::Real=0.36, beta::Real=0.99, delta::Real=0.025,
                       sigma::Real=1.0, rho_e::Real=0.966, sd_log_e::Real=0.5,
                       n_e::Int=7, n_a::Int=200, a_min::Real=0.0, a_max::Real=1000.0,
                       rho_z::Real=0.95, sigma_z::Real=0.007,
                       distribution::Symbol=:young, labor=nothing,
                       info::AbstractInformationStructure=FullInformation(),
                       block_only::Bool=false)
    u, up, upi = _crra_utility(Float64(sigma))
    income = _unit_mean_lognormal_income(Float64(rho_e), Float64(sd_log_e), n_e)
    grid = HAGrid(; assets=(Float64(a_min), Float64(a_max), n_a), income_states=n_e,
                    grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, Float64(beta), _ks_budget,
                                    [Float64(a_min)], nothing, 1; labor=labor)
    has_lab = labor !== nothing
    params = Dict{Symbol,Float64}(
        :alpha => Float64(alpha), :beta => Float64(beta), :delta => Float64(delta),
        :sigma => Float64(sigma), :Z => 1.0, :L => 1.0,
        :rho_z => Float64(rho_z), :sigma_z => Float64(sigma_z),
    )
    outs = has_lab ? Symbol[:A, :C, :L_s] : Symbol[:A, :C]
    hh_blk = DiscreteHAAgentBlock(
        :household, Symbol[:r, :w], outs, ip, grid, income, params,
        :aiyagari, distribution, info, 1e-4)
    block_only && return hh_blk

    firms = cobb_douglas_firm_block(; alpha=alpha, delta=delta, endogenous_labor=has_lab)
    mkt = asset_market_block(; endogenous_labor=has_lab)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => (has_lab ? Symbol[:K, :L] : Symbol[:K]),
        :ge_targets => (has_lab ? Symbol[:asset_mkt, :labor_mkt] : Symbol[:asset_mkt]),
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => 1.0),
        :shock_rho => Float64(rho_z),
        :shock_sigma => Float64(sigma_z),
    ]
    return Economy(firms, hh_blk, mkt; name=:krusell_smith, metadata=meta)
end

"""
    Presets.one_asset_hank(; alpha=0.36, beta=0.986, delta=0.025, sigma=1.0,
                             rho_e=0.966, sd_log_e=0.5, n_e=7, n_a=200,
                             a_min=-2.0, a_max=1000.0, rho_z=0.95, sigma_z=0.007,
                             distribution=:young, info=FullInformation(),
                             block_only=false)

One-asset heterogeneous-agent New Keynesian economy with borrowing limit `a_min`.
"""
function one_asset_hank(; alpha::Real=0.36, beta::Real=0.986, delta::Real=0.025,
                        sigma::Real=1.0, rho_e::Real=0.966, sd_log_e::Real=0.5,
                        n_e::Int=7, n_a::Int=200, a_min::Real=-2.0, a_max::Real=1000.0,
                        rho_z::Real=0.95, sigma_z::Real=0.007,
                        distribution::Symbol=:young,
                        info::AbstractInformationStructure=FullInformation(),
                        block_only::Bool=false)
    u, up, upi = _crra_utility(Float64(sigma))
    income = _unit_mean_lognormal_income(Float64(rho_e), Float64(sd_log_e), n_e)
    grid = HAGrid(; assets=(Float64(a_min), Float64(a_max), n_a), income_states=n_e,
                    grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, Float64(beta), _hank1_budget,
                                    [Float64(a_min)], nothing, 1)
    params = Dict{Symbol,Float64}(
        :alpha => Float64(alpha), :beta => Float64(beta), :delta => Float64(delta),
        :sigma_c => Float64(sigma), :Z => 1.0, :L => 1.0,
        :rho_z => Float64(rho_z), :sigma_z => Float64(sigma_z),
    )
    hh_blk = DiscreteHAAgentBlock(
        :household, Symbol[:r, :w], Symbol[:A, :C], ip, grid, income, params,
        :aiyagari, distribution, info, 1e-4)
    block_only && return hh_blk

    firms = cobb_douglas_firm_block(; alpha=alpha, delta=delta)
    mkt = asset_market_block()
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K],
        :ge_targets => Symbol[:asset_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => 1.0),
        :shock_rho => Float64(rho_z),
        :shock_sigma => Float64(sigma_z),
    ]
    return Economy(firms, hh_blk, mkt; name=:one_asset_hank, metadata=meta)
end

"""
    Presets.two_asset_hank(; alpha=0.36, beta=0.986, delta=0.025, sigma=1.0,
                             rho_e=0.966, sd_log_e=0.5, n_e=7, n_liquid=50,
                             n_illiquid=50, B_supply=2.0, rho_z=0.95,
                             sigma_z=0.007, info=FullInformation(),
                             block_only=false)

Discrete-time two-asset HANK economy with liquid bonds, illiquid capital, and
portfolio adjustment costs (Kaplan, Moll & Violante 2018).
"""
function two_asset_hank(; alpha::Real=0.36, beta::Real=0.986, delta::Real=0.025,
                        sigma::Real=1.0, rho_e::Real=0.966, sd_log_e::Real=0.5,
                        n_e::Int=7, n_liquid::Int=50, n_illiquid::Int=50,
                        B_supply::Real=2.0, rho_z::Real=0.95, sigma_z::Real=0.007,
                        info::AbstractInformationStructure=FullInformation(),
                        block_only::Bool=false)
    u, up, upi = _crra_utility(Float64(sigma))
    income = _unit_mean_lognormal_income(Float64(rho_e), Float64(sd_log_e), n_e)
    grid = HAGrid(; liquid=(-2.0, 50.0, n_liquid), illiquid=(0.0, 100.0, n_illiquid),
                    income_states=n_e)
    ip = IndividualProblem{Float64}(u, up, upi, Float64(beta), _hank2_budget,
                                    [-2.0, 0.0], _hank2_adjustment_cost, 2)
    params = Dict{Symbol,Float64}(
        :alpha => Float64(alpha), :beta => Float64(beta), :delta => Float64(delta),
        :sigma_c => Float64(sigma), :Z => 1.0, :L => 1.0,
        :B_supply => Float64(B_supply), :rho_z => Float64(rho_z), :sigma_z => Float64(sigma_z),
    )
    hh_blk = DiscreteHAAgentBlock(
        :household, Symbol[:r_a, :r_b, :w, :tau], Symbol[:A, :B, :C],
        ip, grid, income, params, :two_asset, :young, info, 1e-4)
    block_only && return hh_blk

    firms = two_asset_firm_block(; alpha=alpha, delta=delta, B_supply=B_supply)
    mkt = two_asset_market_block(; B_supply=B_supply)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K, :r_b],
        :ge_targets => Symbol[:asset_mkt, :bond_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => 1.0),
        :shock_rho => Float64(rho_z),
        :shock_sigma => Float64(sigma_z),
    ]
    return Economy(firms, hh_blk, mkt; name=:two_asset_hank, metadata=meta)
end

"""
    Presets.huggett(; credit_limit=-2.0, a_max=4.0, n_a=300, sigma=1.5,
                      beta=0.99322, rho_e=0.90, sigma_e=0.01,
                      distribution=:young, info=FullInformation(),
                      block_only=false)

Huggett (1993) pure-exchange risk-free-bond economy in zero net supply.
"""
function huggett(; credit_limit::Real=-2.0, a_max::Real=4.0, n_a::Int=300,
                 sigma::Real=1.5, beta::Real=0.99322, rho_e::Real=0.90,
                 sigma_e::Real=0.01, distribution::Symbol=:young,
                 info::AbstractInformationStructure=FullInformation(),
                 block_only::Bool=false)
    u, up, upi = _crra_utility(Float64(sigma))
    income = _huggett_income()
    grid = HAGrid(; assets=(Float64(credit_limit), Float64(a_max), n_a), income_states=2)
    ip = IndividualProblem{Float64}(u, up, upi, Float64(beta), _ks_budget,
                                    [Float64(credit_limit)], nothing, 1)
    params = Dict{Symbol,Float64}(
        :sigma_c => Float64(sigma), :beta => Float64(beta),
        :credit_limit => Float64(credit_limit),
        :rho_e => Float64(rho_e), :sigma_e => Float64(sigma_e),
        :Z => 1.0, :L => 1.0, :rho_z => Float64(rho_e), :sigma_z => Float64(sigma_e),
    )
    hh_blk = DiscreteHAAgentBlock(
        :household, Symbol[:r, :w], Symbol[:A, :C], ip, grid, income, params,
        :huggett, distribution, info, 1e-4)
    block_only && return hh_blk

    mkt = bond_market_block(; B_supply=0.0)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:r],
        :ge_targets => Symbol[:bond_mkt],
        :ge_shocks => Symbol[:w],
        :ge_exogenous => Dict{Symbol,Float64}(:w => 1.0),
        :shock_rho => Float64(rho_e),
        :shock_sigma => Float64(sigma_e),
    ]
    return Economy(hh_blk, mkt; name=:huggett, metadata=meta)
end

"""
    Presets.khan_thomas(; n_k=25, n_e=5, alpha=0.256, nu=0.640, delta=0.069,
                          beta=0.977, gamma=1.016, xi_bar=0.0083, b=0.011,
                          phi=2.400, rho_z=0.859, sigma_z=0.014, Z=1.0,
                          info=FullInformation(), block_only=false)

Khan & Thomas (2008) heterogeneous-plant lumpy-investment economy supporting
both standalone `steady_state`/`solve(econ, SSJ())`/`transition` and mixed-agent
composition (`block_only=true`).
"""
function khan_thomas(; n_k::Int=16, n_eps::Int=3, alpha::Real=0.256, nu::Real=0.640,
                     delta::Real=0.069, beta::Real=0.977, gamma::Real=1.016,
                     xi_bar::Real=0.0083, b::Real=0.011, phi::Real=2.400,
                     rho_z::Real=0.859, sigma_z::Real=0.014, Z::Real=1.0,
                     info::AbstractInformationStructure=FullInformation(),
                     block_only::Bool=false)
    fs = khan_thomas_example(; n_k=n_k, n_eps=n_eps, alpha=alpha, nu=nu, delta=delta,
                             beta=beta, gamma=gamma, xi_bar=xi_bar, b=b, phi=phi,
                             rho_z=rho_z, sigma_z=sigma_z, Z=Z)
    params = Dict{Symbol,Float64}(
        :alpha => Float64(alpha), :nu => Float64(nu), :delta => Float64(delta),
        :beta => Float64(beta), :gamma => Float64(gamma), :xi_bar => Float64(xi_bar),
        :b => Float64(b), :phi => Float64(phi), :rho_z => Float64(rho_z),
        :sigma_z => Float64(sigma_z), :Z => Float64(Z),
    )
    firm_blk = LumpyFirmAgentBlock(
        :plants, Symbol[:w, :Z], Symbol[:K, :N, :Y, :I, :C],
        fs, params, info, 1e-3)
    block_only && return firm_blk

    mkt = kt_wage_clearing_block(; phi=phi)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:w],
        :ge_targets => Symbol[:wage_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => Float64(Z)),
        :shock_rho => Float64(rho_z),
        :shock_sigma => Float64(sigma_z),
    ]
    return Economy(firm_blk, mkt; name=:khan_thomas, metadata=meta)
end

"""
    Presets.bewley_banks(; n_n=25, n_xi=3, kappa=1.0, beta=0.99, sigma=0.95,
                           lambda=0.20, zeta1=0.02, zeta2=2.0, R=1.01,
                           rk=0.05, Z=0.25, alpha=0.33, n_enter=nothing,
                           info=FullInformation(), block_only=false)

Jamilov & Monacelli (2026) Bewley Banks heterogeneous-intermediary economy
supporting standalone `steady_state`/`solve(econ, SSJ())`/`transition` and
mixed-agent composition (`block_only=true`).
"""
function bewley_banks(; n_n::Int=25, n_xi::Int=3, kappa::Real=1.0,
                      beta::Real=0.99, sigma::Real=0.95, lambda::Real=0.20,
                      zeta1::Real=0.02, zeta2::Real=2.0, R::Real=1.01,
                      rk::Real=0.05, Z::Real=0.25, alpha::Real=0.33,
                      n_enter::Union{Nothing,Real}=nothing,
                      info::AbstractInformationStructure=FullInformation(),
                      block_only::Bool=false)
    sys = IntermediarySystem(; n_n=n_n, n_xi=n_xi, kappa=kappa, beta=beta,
                             sigma=sigma, lambda=lambda, zeta1=zeta1,
                             zeta2=zeta2, R=R, rk=rk, Z=Z, alpha=alpha,
                             n_enter=n_enter)
    params = Dict{Symbol,Float64}(
        :kappa => Float64(kappa), :beta => Float64(beta), :sigma => Float64(sigma),
        :lambda => Float64(lambda), :zeta1 => Float64(zeta1), :zeta2 => Float64(zeta2),
        :R => Float64(R), :rk => Float64(rk), :Z => Float64(Z), :alpha => Float64(alpha),
        :n_enter => Float64(sys.n_enter), :rho_z => 0.5, :sigma_z => 0.01,
    )
    bank_blk = IntermediaryAgentBlock(
        :banks, Symbol[:R, :rk], Symbol[:L, :N_bank, :B, :Y_bank],
        sys, params, info, 1e-3)
    block_only && return bank_blk

    mkt = credit_market_block(; alpha=alpha)
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:rk],
        :ge_targets => Symbol[:credit_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:R => Float64(R), :Z => Float64(Z)),
        :shock_rho => 0.5,
        :shock_sigma => 0.01,
    ]
    return Economy(bank_blk, mkt; name=:bewley_banks, metadata=meta)
end

"""
    Presets.dcegm_retirement(; n_a=100, n_periods=20, beta=0.98, R=1.0,
                               wage=20.0, disutility=1.0, sigma=0.0,
                               n_shocks=1, pension=0.0, taste_scale=0.0,
                               alpha=0.36, delta=0.06, Z=1.0,
                               info=FullInformation(), block_only=false)

Discrete-continuous retirement economy (Iskhakov et al. 2017). Advertises
`HasMITTransition()` only, so `steady_state` and `transition` work cleanly
while `solve(econ, SSJ())` throws a `SpecificationError` on discrete-choice kinks.
"""
function dcegm_retirement(; n_a::Int=100, n_periods::Int=20, beta::Real=0.98,
                          R::Real=1.0, wage::Real=20.0, disutility::Real=1.0,
                          sigma::Real=0.0, n_shocks::Int=1, pension::Real=0.0,
                          taste_scale::Real=0.0, alpha::Real=0.36,
                          delta::Real=0.06, Z::Real=1.0,
                          info::AbstractInformationStructure=FullInformation(),
                          block_only::Bool=false)
    prob = dcegm_retirement_model(; n_a=n_a, n_periods=n_periods, beta=beta,
                                  R=R, wage=wage, disutility=disutility,
                                  sigma=sigma, n_shocks=n_shocks,
                                  pension=pension, taste_shock_scale=taste_scale)
    firm_cfg = DCEGMFirm(; alpha=Float64(alpha), delta=Float64(delta), Z=Float64(Z))
    params = Dict{Symbol,Float64}(
        :beta => Float64(beta), :sigma => Float64(sigma), :alpha => Float64(alpha),
        :delta => Float64(delta), :Z => Float64(Z),
    )
    dc_blk = DCEGMAgentBlock(
        :retirees, Symbol[:r, :w], Symbol[:A, :C], prob, firm_cfg, params, info)
    block_only && return dc_blk

    firms = cobb_douglas_firm_block(; alpha=alpha, delta=delta)
    mkt = asset_market_block()
    meta = Pair{Symbol,Any}[
        :preset_fast_path => true,
        :ge_unknowns => Symbol[:K],
        :ge_targets => Symbol[:asset_mkt],
        :ge_shocks => Symbol[:Z],
        :ge_exogenous => Dict{Symbol,Float64}(:Z => Float64(Z)),
    ]
    return Economy(firms, dc_blk, mkt; name=:dcegm_retirement, metadata=meta)
end
