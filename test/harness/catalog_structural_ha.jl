# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Contract catalog for :structural_ha pillar (43 serializable types:
# 10 HA + 6 SSJ + 13 DCEGM/Firm/Intermediary + 14 OLG/CT).
# Included inside `module TestFixtures`; lazy closures only.

# Named module-level callables for SimpleBlock / MitBlock (serializes via TestFixtures).
_cat_ssj_identity(x) = [x[1]]
_cat_ssj_asset_mkt(x) = [x[1] - x[2]]
_cat_ssj_mit_eval(paths, Th) = Dict(:A => copy(paths[:r]), :C => 0.5 .* paths[:r])

const _CAT_SSJ_MODEL = Base.OncePerProcess{Any}() do
    b1 = SimpleBlock(_cat_ssj_identity; inputs=[:u], outputs=[:y], ss_inputs=Dict(:u => 1.0), name=:one)
    b2 = SimpleBlock(_cat_ssj_asset_mkt; inputs=[:y, :z], outputs=[:q], ss_inputs=Dict(:y => 1.0, :z => 1.0), name=:two)
    combine_blocks(b1, b2; name=:toy)
end
const _CAT_SSJ_GEJ = Base.OncePerProcess{Any}() do
    ssj_jacobian(_CAT_SSJ_MODEL(); unknowns=[:u], targets=[:q], shocks=[:z], T_horizon=8)
end

const _CAT_DCEGM_PROB = Base.OncePerProcess{Any}(() -> dcegm_retirement_model(
    ; n_periods=5, n_a=20, a_max=40.0, beta=0.96, wage=20.0, pension=2.0, disutility=0.5))
const _CAT_DCEGM_FIRM = Base.OncePerProcess{Any}(() -> DCEGMFirm(; alpha=0.36, delta=0.08, Z=1.0, L=1.0))
const _CAT_DCEGM_EQ = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> dcegm_steady_state(_CAT_DCEGM_PROB(), _CAT_DCEGM_FIRM();
                                                     r_bounds=(0.06, 0.14), tol=1e-3, max_iter=25))
end

const _CAT_KT_FIRM = Base.OncePerProcess{Any}(() -> khan_thomas_example(; n_k=8, n_eps=2))
const _CAT_KT_SS = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> khan_thomas_steady_state(_CAT_KT_FIRM(); max_iter=12, tol=2e-3,
                                                           vfi_tol=1e-4, vfi_max_iter=40))
end

const _CAT_INT_SYS = Base.OncePerProcess{Any}() do
    IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=11, n_xi=2, rho_xi=0.55, sigma_xi=0.08,
                       kappa=1.0, beta=0.99, sigma=0.94, lambda=0.20, zeta1=0.02, zeta2=2.0,
                       R=1.01, rk=0.05, Z=0.25, alpha=0.33)
end
const _CAT_INT_SS = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> intermediary_steady_state(_CAT_INT_SYS(); tol=2e-3, max_iter=12,
                                                            pe_max_iter=60, pe_tol=1e-4))
end

const _CAT_BLANCHARD = Base.OncePerProcess{Any}(() -> BlanchardOLG(; gamma=0.98, beta=0.96, alpha=0.36, delta=0.08, Z=1.0, b=0.05))
const _CAT_BLANCHARD_SS = Base.OncePerProcess{Any}(() -> blanchard_steady_state(_CAT_BLANCHARD()))

const _CAT_LC_OLG = Base.OncePerProcess{Any}() do
    inc = IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income)
    LifeCycleOLG(; J=12, J_retire=9, survival=0.995, income=inc,
                 a_max=30.0, n_a=25, beta=0.97, sigma=2.0, replacement=0.0, n_pop=0.0)
end
const _CAT_LC_SS = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> solve(_CAT_LC_OLG(); r_bounds=(-0.01, 0.15), tol=1e-4, max_iter=25))
end

const _CAT_CT_AIY = Base.OncePerProcess{Any}() do
    CTAiyagari(; I=30, a_max=15.0, sigma=2.0, rho=0.05, delta=0.05, z=[0.1, 0.2], lambda=[0.5, 0.5])
end
const _CAT_CT_SS = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> solve(_CAT_CT_AIY(); tol=1e-4, max_iter=35))
end

const _CAT_CT2 = Base.OncePerProcess{Any}() do
    CTTwoAsset(; Ib=8, Ia=8, a_max=4.0, b_max=3.0, rho=0.08, sigma=2.0, r_a=0.05, r_b=0.02, chi=2.0)
end
const _CAT_CT2_GE = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings(() -> solve(_CAT_CT2(); max_iter=2, tol=1.0, hjb_max_iter=20, hjb_tol=1e-4))
end

# ── HA (10) ──────────────────────────────────────────────────────────────────
register_contract!(:structural_ha, "IndividualProblem", () -> first(values(fixture_ha_huggett().agents)).individual)
register_contract!(:structural_ha, "HouseholdSystem", () -> first(values(fixture_ha_huggett().agents)))
register_contract!(:structural_ha, "HAGrid", () -> HAGrid(; assets=(0.0, 10.0, 5), income_states=2, grid_type=:linear))
register_contract!(:structural_ha, "IncomeProcess", () -> rouwenhorst(0.9, 0.1, 3))
register_contract!(:structural_ha, "HASteadyState", fixture_ha_ss; serial_mode=:full)
register_contract!(:structural_ha, "HADSGESolution", () -> solve(
    fixture_ha_huggett(); method=:reiter, ss=fixture_ha_ss(), n_reduced=4);
    serial_mode=:full)
register_contract!(:structural_ha, "KrusellSmithSolution", () -> solve(
    fixture_ha_huggett(); method=:krusell_smith, ss=fixture_ha_ss(), T_sim=40, T_burn=8, max_outer=1, seed=1))
register_contract!(:structural_ha, "WinberryFamily", () -> begin
    pd = ParametricDensity{Float64}([0.1, 0.2], [1.0, 0.5], 1.0, 0.5, 0.0, true, 3, 1e-8)
    WinberryFamily{Float64}([pd, pd], [0.6, 0.4], 2, [0.0, 1.0], [0.5, 0.5], (0.0, 1.0), true)
end)
register_contract!(:structural_ha, "DenHaanAccuracy", () -> DenHaanAccuracy{Float64}(
    :K, 0.02, 0.01, 0.1, 0.09, [1.0, 1.1, 1.05], [1.0, 1.08, 1.04], 3, 1; source=:plm))
register_contract!(:structural_ha, "HAGridDiagnostics", () -> ha_grid_diagnostics(fixture_ha_ss()))

# ── SSJ (6) ──────────────────────────────────────────────────────────────────
register_contract!(:structural_ha, "SimpleBlock", () -> SimpleBlock(
    _cat_ssj_identity; inputs=[:a], outputs=[:b], ss_inputs=Dict(:a => 1.5), name=:id))
register_contract!(:structural_ha, "HetBlock", () -> HetBlock(
    fixture_ha_huggett(), fixture_ha_ss(); inputs=[:r, :w], outputs=[:A], name=:household))
register_contract!(:structural_ha, "MitBlock", () -> MitBlock(
    _cat_ssj_mit_eval, Float64; inputs=[:r, :w], outputs=[:A, :C],
    ss_inputs=Dict(:r => 0.02, :w => 1.0), ss_outputs=Dict(:A => 0.02, :C => 0.01), name=:lc))
register_contract!(:structural_ha, "SSJModel", _CAT_SSJ_MODEL)
register_contract!(:structural_ha, "SSJGEJacobian", _CAT_SSJ_GEJ; skip_fields=[:H_U_fact])
register_contract!(:structural_ha, "SSJImpulseResponse", () -> ssj_irf(
    _CAT_SSJ_GEJ(), Dict(:z => [0.01 * 0.9^(t - 1) for t in 1:8]); residual=false))

# ── DCEGM / Firms / Intermediary (13) ────────────────────────────────────────
register_contract!(:structural_ha, "DCEGMProblem", _CAT_DCEGM_PROB)
register_contract!(:structural_ha, "DCEGMSolution", () -> _CAT_DCEGM_EQ().solution)
register_contract!(:structural_ha, "DCEGMDistribution", () -> _CAT_DCEGM_EQ().distribution)
register_contract!(:structural_ha, "DCEGMFirm", _CAT_DCEGM_FIRM)
register_contract!(:structural_ha, "DCEGMEquilibrium", _CAT_DCEGM_EQ)
register_contract!(:structural_ha, "DCEGMTransition", () -> begin
    eq = _CAT_DCEGM_EQ()
    Z = [eq.firm.Z * (1 + 0.03 * 0.6^(n - 1)) for n in 1:6]
    dcegm_mit(eq, Z)
end)
register_contract!(:structural_ha, "FirmSystem", _CAT_KT_FIRM)
register_contract!(:structural_ha, "KhanThomasSteadyState", _CAT_KT_SS)
register_contract!(:structural_ha, "KhanThomasTransition", () -> begin
    ss = _CAT_KT_SS()
    Z = [ss.firm.Z * (1 + 0.02 * ss.firm.rho_z^(t - 1)) for t in 1:6]
    khan_thomas_mit(ss, Z)
end)
register_contract!(:structural_ha, "IntermediarySystem", _CAT_INT_SYS)
register_contract!(:structural_ha, "IntermediaryPE", () -> intermediary_pe(
    _CAT_INT_SYS(); R=1.01, rk=0.06, max_iter=60, tol=1e-5))
register_contract!(:structural_ha, "IntermediarySteadyState", _CAT_INT_SS)
register_contract!(:structural_ha, "IntermediaryTransition", () -> begin
    ss = _CAT_INT_SS()
    Z = [ss.system.Z * (1 + 0.02 * 0.5^(t - 1)) for t in 1:6]
    intermediary_mit(ss, Z; pe_max_iter=35, pe_tol=1e-4)
end)

# ── OLG / Continuous-Time (14) ───────────────────────────────────────────────
register_contract!(:structural_ha, "BlanchardOLG", _CAT_BLANCHARD)
register_contract!(:structural_ha, "BlanchardOLGSteadyState", _CAT_BLANCHARD_SS)
register_contract!(:structural_ha, "BlanchardOLGSolution", () -> blanchard_solve(_CAT_BLANCHARD(), _CAT_BLANCHARD_SS()))
register_contract!(:structural_ha, "LifeCycleOLG", _CAT_LC_OLG)
register_contract!(:structural_ha, "LifeCycleSteadyState", _CAT_LC_SS)
register_contract!(:structural_ha, "LifeCycleTransition", () -> lifecycle_transition(
    _CAT_LC_OLG(), 0.9 * _CAT_LC_SS().K; H=5, ss=_CAT_LC_SS(), tol=1e-4, max_iter=20))
register_contract!(:structural_ha, "CTPoissonIncome", () -> CTPoissonIncome{Float64}([0.1, 0.2], [0.5, 0.5]))
register_contract!(:structural_ha, "CTAiyagari", _CAT_CT_AIY)
register_contract!(:structural_ha, "CTSteadyState", _CAT_CT_SS)
register_contract!(:structural_ha, "CTTransition", () -> begin
    m = _CAT_CT_AIY()
    Z = [m.Z * (1 + 0.02 * 0.5^(n - 1)) for n in 1:8]
    ct_mit_shock(m, _CAT_CT_SS(), Z; dt=0.5, max_iter=35, tol=1e-4, damping=0.5)
end)
register_contract!(:structural_ha, "EndogenousMarkovHAAgentBlock", () -> begin
    u, up, upi = _MEM._crra_utility(2.0)
    proc = TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034, u_income=0.4, e_income=1.0)
    grid = HAGrid(; assets=(0.0, 20.0, 15), income_states=2, grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, 0.985, _MEM._sam_hh_budget, [0.0], nothing, 1)
    EndogenousMarkovHAAgentBlock(
        :household, Symbol[:r, :w, :tau, :f, :s], Symbol[:A, :C],
        ip, grid, proc, Dict{Symbol,Float64}(:r_ss => 0.005, :w_ss => 1.0),
        FullInformation(), 1e-4)
end)

const _CAT_SOV_BLK = Base.OncePerProcess{Any}() do
    EndogenousPricingBlock(; name=:sov_cat, n_b=21, b_min=-0.4, b_max=0.05, n_y=5,
                           max_iter=40, tol=1e-4, howard_steps=5)
end
const _CAT_SOV_SOL = Base.OncePerProcess{Any}(() -> solve(_CAT_SOV_BLK()))

register_contract!(:structural_ha, "EndogenousPricingBlock", _CAT_SOV_BLK)
register_contract!(:structural_ha, "SovereignDefaultSolution", _CAT_SOV_SOL)
register_contract!(:structural_ha, "SovereignMoments", () -> sovereign_moments(_CAT_SOV_SOL(); T_sim=400, burnin=50, n_paths=1, seed=1))
register_contract!(:structural_ha, "DebtLafferCurve", () -> debt_laffer_curve(_CAT_SOV_SOL()))
register_contract!(:structural_ha, "SovereignEventStudy", () -> default_event_study(_CAT_SOV_SOL(); pre_window=4, post_window=4, T_sim=800, burnin=50, seed=1))
register_contract!(:structural_ha, "CTTwoAsset", _CAT_CT2)
register_contract!(:structural_ha, "CTTwoAssetSolution", () -> _CAT_CT2_GE().solution)
register_contract!(:structural_ha, "CTTwoAssetGE", _CAT_CT2_GE; serial_mode=:full)
register_contract!(:structural_ha, "CTTwoAssetTransition", () -> begin
    m = _CAT_CT2()
    Z = [m.Z * (1 + 0.02 * 0.5^(n - 1)) for n in 1:6]
    ct_two_asset_mit(m, _CAT_CT2_GE(), Z; dt=0.5, max_iter=18, tol=1e-3, relax_K=0.3, relax_rb=0.05)
end)
