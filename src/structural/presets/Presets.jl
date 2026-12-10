# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
    Presets

Modular library of canonical macroeconomic model archetypes built on the unified
v2.0 [`Economy`](@ref) / [`AbstractAgentBlock`](@ref MacroEconometricModels.AbstractAgentBlock) / [`EquationBlock`](@ref)
architecture with shared aggregate blocks and unified parameter storage.

# Available Archetypes
- Discrete-time HA / HANK / Firm / Intermediary / DCEGM:
  [`Presets.krusell_smith`](@ref), [`Presets.one_asset_hank`](@ref),
  [`Presets.two_asset_hank`](@ref), [`Presets.huggett`](@ref),
  [`Presets.khan_thomas`](@ref), [`Presets.bewley_banks`](@ref),
  [`Presets.dcegm_retirement`](@ref)
- Continuous-time HJB-KFE & OLG:
  [`Presets.continuous_aiyagari`](@ref), [`Presets.kmv_two_asset`](@ref),
  [`Presets.blanchard_olg`](@ref), [`Presets.lifecycle_olg`](@ref)
- Representative-Agent DSGE & Rational Inattention:
  [`Presets.smets_wouters_2007`](@ref), [`Presets.sims_2003`](@ref),
  [`Presets.luo_2008`](@ref), [`Presets.mackowiak_wiederholt_2009`](@ref)
- Recursive Epstein–Zin & Macro-Finance:
  [`Presets.caldara_ez_rbc`](@ref), [`Presets.bansal_yaron_2004`](@ref),
  [`Presets.rudebusch_swanson_2012`](@ref), [`Presets.basu_bundick_2017`](@ref)
- Sticky Information & General-Equilibrium Rational Inattention / Dispersed Info:
  [`Presets.mankiw_reis_2002`](@ref), [`Presets.mankiw_reis_2007`](@ref),
  [`Presets.trabandt_2007`](@ref), [`Presets.mackowiak_wiederholt_2015`](@ref),
  [`Presets.afrouzi_yang_2021`](@ref), [`Presets.woodford_2003`](@ref),
  [`Presets.hank_ri`](@ref)
- Search-and-Matching & HANK-SAM Labor Markets:
  [`Presets.dmp_shimer_2005`](@ref), [`Presets.dmp_hagedorn_manovskii_2008`](@ref),
  [`Presets.cet_2016_sam`](@ref), [`Presets.hank_sam_gkn`](@ref)
- Sovereign Default & Endogenous Bond Pricing:
  [`Presets.arellano_2008`](@ref), [`Presets.chatterjee_eyigungor_2012`](@ref),
  [`Presets.hatchondo_martinez_2009`](@ref)
"""
module Presets

import ..MacroEconometricModels:
    AbstractInformationStructure, FullInformation, Shannon, StickyInformation, NoisyChannel,
    EquationBlock, Economy, InformationDecl, OptimizeIR, EpsteinZinIR, ConstraintIR,
    SymExpr, parse_symexpr, sym_const, sym_ident,
    IndividualProblem, HAGrid, IncomeProcess,
    _crra_utility, _unit_mean_lognormal_income, _huggett_income,
    _ks_budget, _hank1_budget, _hank2_budget, _hank2_adjustment_cost, _sam_hh_budget,
    DiscreteHAAgentBlock, ContinuousTimeAgentBlock, LifeCycleAgentBlock,
    DCEGMAgentBlock, LumpyFirmAgentBlock, IntermediaryAgentBlock,
    EndogenousMarkovHAAgentBlock, TwoStateEmployment, discretize_process, block_steady_state,
    cobb_douglas_matching_block, drw_matching_block, dmp_labor_flow_block,
    dmp_job_creation_block, nash_wage_block, cet_alternating_offer_wage_block,
    EndogenousPricingBlock, ArellanoCost, QuadraticCost, ProportionalCost,
    RiskNeutralLender, RiskAverseLender, _build_sovereign_income,
    CTAiyagari, CTTwoAsset, LifeCycleOLG,
    _lc_cohort_mass, _lc_labor,
    DCEGMFirm, dcegm_retirement_model,
    khan_thomas_example, IntermediarySystem, rouwenhorst, lifecycle_income

include("common.jl")
include("ha_presets.jl")
include("ct_olg_presets.jl")
include("ra_ri_presets.jl")
include("ez_presets.jl")
include("sticky_info_presets.jl")
include("ge_ri_presets.jl")
include("sam_presets.jl")
include("sovereign_presets.jl")

export krusell_smith, one_asset_hank, two_asset_hank, huggett,
       khan_thomas, bewley_banks, dcegm_retirement,
       continuous_aiyagari, kmv_two_asset, blanchard_olg, lifecycle_olg,
       smets_wouters_2007, sims_2003, luo_2008, mackowiak_wiederholt_2009,
       caldara_ez_rbc, bansal_yaron_2004, rudebusch_swanson_2012, basu_bundick_2017,
       mankiw_reis_2002, mankiw_reis_2007, trabandt_2007,
       mackowiak_wiederholt_2015, afrouzi_yang_2021, woodford_2003, hank_ri,
       dmp_shimer_2005, dmp_hagedorn_manovskii_2008, cet_2016_sam, hank_sam_gkn,
       arellano_2008, chatterjee_eyigungor_2012, hatchondo_martinez_2009,
       cobb_douglas_firm_block, two_asset_firm_block,
       asset_market_block, bond_market_block, two_asset_market_block,
       kt_wage_clearing_block, credit_market_block

end # module Presets
