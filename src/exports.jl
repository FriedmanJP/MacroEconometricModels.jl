# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Exports - Types
# =============================================================================

# Input-Output analysis
export IOData, IOExtension, IOMetaData
export technical_coefficients, leontief_inverse, allocation_coefficients, ghosh_inverse
export leontief, ghosh, multipliers, IOMultipliers, linkages, LinkageResult, key_sectors
export sda, SDAResult, hypothetical_extraction
export ras, gras, balance, RASResult
export price_model, PriceModelResult
export impact, ImpactResult
export network_stats, NetworkStatsResult
export ExtractionResult

export add_extension!, intensities, emission_multipliers, footprint, FootprintResult
export aggregate, region_block, region_indices, bilateral_trade, gross_exports
export vertical_specialization, VerticalSpecialization
export export_decomposition, ExportDecomposition
export RegionalFootprintResult
export domar_weights, baqaee_farhi
export ProductionNetwork, production_network
export BFEquilibrium, bf_equilibrium
export BFLocal, BFElasticities, BFShockCurve, BFWedgeDecomp
export bf_elasticities, bf_quadratic, bf_shock_curve
export bf_wedge_decomp, cost_based_domar, revenue_based_domar
export BFMisallocation, bf_misallocation, bf_wedge_quadratic
export list_io_sources, download_io, download_oecd, download_wiod
export download_exiobase3, download_eora26, download_gloria, parse_io
export parse_icio, parse_wiod
export io_file_digest

# Abstract types
export AbstractAnalysisResult, AbstractFrequentistResult, AbstractBayesianResult
export AbstractVARModel, AbstractImpulseResponse, AbstractFEVD, AbstractPrior
export AbstractForecastResult
export point_forecast, lower_bound, upper_bound, forecast_horizon

# VAR types
export VARModel, VARForecast
export ConditionalForecast, ForecastCondition, forecast_condition, conditional_forecast

# IRF types
export ImpulseResponse, BayesianImpulseResponse

# FEVD types
export FEVD, BayesianFEVD, LPFEVD

# Prior types
export MinnesotaHyperparameters

# Factor model types
export AbstractFactorModel, FactorModel, DynamicFactorModel, GeneralizedDynamicFactorModel, FactorForecast

# Nowcasting types
export AbstractNowcastModel
export NowcastDFM, NowcastBVAR, NowcastBridge, NowcastResult, NowcastNews, NowcastForecast

# Nowcasting estimation
export nowcast_dfm, nowcast_bvar, nowcast_bridge

# News decomposition
export nowcast_news

# Nowcast/forecast dispatch
export nowcast

# Panel & series balancing
export balance_panel, balance_series

# =============================================================================
# Exports - DSGE Models
# =============================================================================

# Abstract type
export AbstractDSGEModel
export AbstractStructuralModel, AbstractStructuralSolution, AbstractTransition

# Pillar 1 Information Structures (DSL-01, #997)
export AbstractInformationStructure, AbstractInformationCost, ShannonEntropy
export FullInformation, Shannon, StickyInformation, CognitiveDiscounting, NoisyChannel
export information_capacity_nats, information_cost_per_nat, information_noise

# Pillar 8 Structural DSL Protocols, Multi-Level IR & Kernels (DSL-01, #997)
export AbstractBlock, AbstractAgentBlock, AbstractStochasticProcess
export AbstractGrid, AbstractSolver, AbstractEstimator, AbstractIRPass
export AbstractBlockCapability
export HasFlatResiduals, HasFakeNewsSSJ, HasMitSSJ, HasMITTransition, HasPerturbation
export HasGlobalVFI, HasReiter, HasWinberry, HasInformationFriction, HasRationalInattention
export has_capability
export block_name, block_ports, block_parameters, block_capabilities
export block_steady_state, block_transition, validate_block_dag
export ExpectationNode, SymExpr
export sym_const, sym_var, sym_shock, sym_param, sym_ident, sym_ref, sym_call, sym_expect
export parse_symexpr, to_expr
export ParameterDecl, VariableDecl, ShockDecl, InformationDecl
export EquationIR, ConstraintIR, CalibrationTargetIR, OptimizeIR, AgentStateDecl
export BlockIR, AgentBlockIR, EconomyIR
export EquationBlock, AgentBlock, Economy
export AbstractResidualKernel, TapeOp, TapeKernel, PackedKernel
export ParameterPartition, StructuralSparsity, CompiledEconomy
export ScopePortCheckPass, ExpectationLiftPass, LogScaleTransformPass
export CanonicalLagLeadPass, DependencyAndSparsityPass
export default_passes, compile, residual, residual!
export kernel_jacobians, kernel_hessian
export economy_steady_state, economy_ssj_jacobian
# Pillar 8 Structural DSL Macros, Symbolic FOCs & Unified Solvers (DSL-02, #998)
export @block, @model, sym_diff, OptimizeFOCPass
export EconomySteadyState, steady_state, steady_state_sensitivity
export shock_covariance, transition, extract_lqg_ri
# Pillar 8 Unified @agent Grammar, Pre-GE Information, Typed Solvers & Presets (DSL-03, #999)
export @agent, apply_information, with_information, block_information
export InformationDecoratedBlock, AgentInformationBlock
export RouwenhorstProcess, Rouwenhorst, TauchenProcess, Tauchen
export PoissonJump, DiscreteMarkov, UniformProcess, discretize_process
export DoubleExpGrid, GeometricGrid, UniformGrid, PowerGrid, build_grid
export DiscreteHAAgentBlock, ContinuousTimeAgentBlock, LifeCycleAgentBlock
export DCEGMAgentBlock, LumpyFirmAgentBlock, IntermediaryAgentBlock
export EGM, TwoAssetEGM, DCEGM, HowardVFI, UpwindHJB, LifeCycleEGM
export SSJ, Reiter, KrusellSmith, Perturbation, Projection, PFI, VFI, RationalInattention
export MultiBlockSteadyState, SSJEconomySolution, EconomyTransition
export Presets
# Pillar 8 Orthogonal Empirical Layer: @priors, @observe & EstimationProblem (DSL-04, #1000)
export NormalMS, BetaMS, GammaMS, InvGamma1MS, InvGamma2MS, UniformMS
export JointPrior, PriorSpec, @priors, logprior, sample_prior, prior_mean, to_dsge_prior
export ObsEquationIR, ObservationModel, @observe, bind_data, compile_observation, observation_param_defaults
export EstimationProblem, PartitionedLikelihood
export MLE, SMC, SMC2, RWMH, DSGEVAR, IRFMatching, SMM, AnalyticalGMM
export estimate, estimate_mode, identify, check_invertibility, invertibility, smooth, smoother
export to_state_space_model, to_dsge_state_space

# Types
export HouseholdSystem, FirmSystem, IntermediarySystem
export IntermediarySteadyState, IntermediaryPE, IntermediaryTransition
export intermediary_pe, intermediary_steady_state, intermediary_mit
export KhanThomasSteadyState, KhanThomasTransition
export khan_thomas_example, khan_thomas_steady_state, khan_thomas_mit
export LinearDSGE, DSGESolution, PerturbationSolution, ProjectionSolution, PerfectForesightPath, DSGEEstimation
export DeterminacyMap, PrunedStateSpace
export update_params

# Bayesian DSGE
export BayesianDSGE, BayesianDSGESimulation
export estimate_dsge_bayes, posterior_summary, marginal_likelihood, bayes_factor
export prior_posterior_table, posterior_predictive
export posterior_mode, PosteriorMode
export mcmc_diagnostics, MCMCDiagnostics, trace
export bridge_sampling_ml
export identification_diagnostics, IdentificationDiagnostics
export learning_rate_check, LearningRateCheck
export prior_posterior_overlap, PriorPosteriorOverlap
export prior_predictive, PriorPredictiveResult
export posterior_predictive_check, PosteriorPredictiveCheck
export InverseGamma1
export PrefilterSpec, apply_prefilter, invert_prefilter
export ObservationTrends, observation_trends, detect_trend

# Functions
export compute_steady_state, linearize, solve, gensys, blanchard_kahn, klein, perturbation_solver
export collocation_solver, pfi_solver, perfect_foresight
export simulate, estimate_dsge
export solve_lyapunov, analytical_moments
export determinacy_region, determinacy_boundary, determinacy_label, DETERMINACY_CODES
export pruned_state_space
export evaluate_policy, evaluate_value, physical_nodes, max_euler_error, vfi_solver

# Accessors & ABCD representation
export ABCDSystem, abcd_representation
export InvertibilityResult, poor_mans_invertibility, is_invertible
export InnovationsRepresentation, innovations_representation, to_abcd
export ShockRecoverabilityResult, DSGEVARIRFAudit, shock_recoverability, population_var, compare_dsge_svar_irf
export ObservableSearchResult, search_invertible_observables
export nstates, nobservables
export nshocks, is_determined, is_stable

# OccBin types and functions
export OccBinConstraint, OccBinRegime, OccBinSolution, OccBinIRF
export parse_constraint, occbin_solve, occbin_irf

# Constraint types and helpers
export DSGEConstraint, VariableBound, NonlinearConstraint
export variable_bound, nonlinear_constraint

# DSGE Smoother and HD
export KalmanSmootherResult
export dsge_smoother, dsge_particle_smoother

# Heterogeneous Agent DSGE types
export HAGrid, IncomeProcess, IndividualProblem
export CRRAUtility, CRRAMarginalUtility, CRRAInverseMarginalUtility
export HASteadyState, HADSGESolution, KrusellSmithSolution, DenHaanAccuracy
export HAGridDiagnostics, ha_grid_diagnostics
export adaptive_asset_grid, adapt_ha_grid
export LaborSupply, labor_supply, labor_policy
export rouwenhorst, tauchen
export load_ha_example
export distribution_irf, inequality_irf, simulate_panel, den_haan_test
# Sequence-space block composition (DAG) + second-order SSJ
export AbstractSSJBlock, SimpleBlock, HetBlock, SSJModel
export SSJGEJacobian, SSJImpulseResponse
export combine_blocks, block_jacobian, ssj_jacobian, ssj_irf, ssj_arg_order
# DCEGM — discrete-continuous choice (Iskhakov et al. 2017)
export DCEGMProblem, DCEGMSolution, DCEGMDistribution
export DCEGMUtility, DCEGMIncome
export dcegm_solve, dcegm_policy, dcegm_choice_probabilities, dcegm_threshold
export dcegm_simulate, dcegm_retirement_model
export DCEGMFirm, DCEGMEquilibrium, DCEGMTransition
export dcegm_steady_state, dcegm_capital_demand, dcegm_firm_wage, dcegm_mit
# Winberry (2018) parametric distribution dynamics
export ParametricDensity, WinberryFamily
export fit_parametric_density, parametric_density, parametric_moments
export fit_winberry, winberry_moments, winberry_histogram, winberry_quadrature

# Overlapping generations (Blanchard 1985 perpetual youth)
export BlanchardOLG, BlanchardOLGSteadyState, BlanchardOLGSolution
export blanchard_steady_state, blanchard_solve, blanchard_transition
# True life-cycle OLG (Auerbach-Kotlikoff / Imrohoroglu et al.)
export LifeCycleOLG, LifeCycleSteadyState
export lifecycle_steady_state, lifecycle_policies, lifecycle_distribution
export lifecycle_income, lifecycle_survival
export LifeCycleTransition, lifecycle_transition

# Continuous-time heterogeneous agents (Achdou et al. 2022)
export CTAiyagari, CTPoissonIncome, CTSteadyState, CTTransition
export ct_hjb, ct_kfe, ct_steady_state, ct_mit_shock
export CTTwoAsset, CTTwoAssetSolution, ct_two_asset_solve
export CTTwoAssetGE, CTTwoAssetTransition, ct_two_asset_ge, ct_two_asset_mit
export hand_to_mouth, ceiling_mass, ct_two_asset_stationarity

# Counterfactual module (CF-01, #381)
export PolicyCausalEffects, PolicyRule, PolicyLoss, is_square
# Rule templates + loss builders (CF-02, #382)
export rate_peg_rule, rate_target_rule, inflation_target_rule, output_gap_rule
export ngdp_rule, taylor_rule, custom_rule
export weight_matrix, policy_loss, ait_loss, smoothing_penalty
# Empirical causal-effect adapters (CF-04, #384)
export BaselinePath, WoldRepresentation
export policy_causal_effects, baseline_path, wold_representation
# Forecast adapters (CF-05, #385)
export PolicyForecast, policy_forecast, interp_to_quarterly
# IRF-matching targets + CTW covariance (CF-06, #386)
export stacked_irf_target, ctw_covariance
# Model-implied news menus (CF-07, #387)
export policy_news_matrix
# HA sequence-space policy effects (CF-08, #388)
export sequence_jacobian
# Behavioral-expectations operators (CF-09, #389)
export cognitive_discounting, sticky_expectations, behavioral
# McKay-Wolf rule counterfactuals (CF-10, #390)
export PolicyCounterfactual, policy_counterfactual
# Optimal-policy projection (CF-11, #391)
export optimal_policy, optimal_rule
# Second-moment (Wold) counterfactuals (CF-12, #392)
export CounterfactualMoments, counterfactual_moments
# Barnichon-Mesters OPP (CF-13, #393; inference CF-14, #394)
export OPPResult, opp, estimate_opp
# Constrained OPP (CF-15, #395)
export OPPConstraint, PathFloorConstraint, FunctionConstraint
export constrained_opp, zlb_constraint
# OPP sequences + time consistency (CF-16, #396)
export OPPSequence, opp_sequence, opp_sensitivity, robust_weights
# CMW model bank (CF-17, #397)
export ModelBankMember, irf_match, posterior_model_probs, model_average
# Historical/conditional counterfactuals (CF-18, #398)
export CounterfactualHistory, counterfactual_forecast, counterfactual_history
# Spanning + forecast-sufficiency diagnostics (CF-19, #399)
export SpanningDiagnostic, ForecastSufficiency
export spanning_diagnostic, forecast_sufficiency

# Rational Inattention (Pillar 8 LQG, Dynamic, Multi-Block & Diagnostics; DSL-07, #1031)
export RationalInattentionProblem, SimsKalmanSolution, solve_ri_kalman
export DynamicRISolution, solve_ri_transition
export MultiBlockRIProblem, MultiBlockRISolution, MWAttentionResult, solve_mw_attention
export to_statespace, to_state_space
export RIEstimationResult, CGTestResult, estimate_ri, test_coibion_gorodnichenko, implied_cg_slope
export rational_inattention_jacobian, apply_behavioral
export information_capacity_bits, information_cost_per_bit

# Local Projection types
export AbstractLPModel, AbstractLPImpulseResponse, AbstractCovarianceEstimator
export LPModel, LPImpulseResponse, LPIVModel, SmoothLPModel, StateLPModel, PropensityLPModel
export StructuralLP, LPForecast
export NeweyWestEstimator, WhiteEstimator, DriscollKraayEstimator
export BSplineBasis, StateTransition, PropensityScoreConfig

# GMM types
export AbstractGMMModel, GMMModel, GMMWeighting

# =============================================================================
# Exports - Unit Root Tests
# =============================================================================

# Abstract type
export AbstractUnitRootTest

# Result types
export ADFResult, KPSSResult, PPResult, ZAResult, NgPerronResult
export JohansenResult, VARStationarityResult
export AndrewsResult, BaiPerronResult
export PANICResult, PesaranCIPSResult, MoonPerronResult
export FactorBreakResult
export FourierADFResult, FourierKPSSResult, DFGLSResult
export LMUnitRootResult, ADF2BreakResult, GregoryHansenResult

# Univariate unit root tests
export adf_test, kpss_test, pp_test, za_test, ngperron_test

# Multivariate cointegration test
export johansen_test

# Structural break tests
export andrews_test, bai_perron_test

# Panel unit root tests
export panic_test, pesaran_cips_test, moon_perron_test, panel_unit_root_summary, PanelUnitRootSummary

# First-generation panel unit root tests (EV-20, #428)
export llc_test, ips_test, breitung_panel_test, fisher_panel_test, hadri_test
export LLCResult, IPSResult, BreitungPanelResult, FisherPanelResult, HadriResult

# Panel cointegration tests (EV-21, #429)
export pedroni_test, kao_test, westerlund_test, fisher_johansen_test
export PedroniResult, KaoResult, WesterlundResult, FisherJohansenResult
# Dumitrescu-Hurlin panel Granger non-causality test (EV-24, #432)
export dh_causality_test, DumitrescuHurlinResult
# EDF goodness-of-fit battery (EV-26, #434): KS/Lilliefors/CvM/AD/Watson
export edf_test, EDFTestResult
# Equality-of-distribution + rank-correlation "Basic statistics" battery (EV-34, #442)
export equality_test, cor_test, ttest, anova_test, EqualityTestResult, CorTestResult

# Factor model structural break tests
export factor_break_test

# Extended unit root tests
export fourier_adf_test, fourier_kpss_test, dfgls_test
export lm_unitroot_test, adf_2break_test, gregory_hansen_test
export sadf_test, gsadf_test, BubbleResult   # EV-30 (#438): explosive/bubble detection
# Seasonal unit roots (HEGY) + ERS point-optimal test (EV-29, #437)
export hegy_test, ers_test, HEGYResult, ERSResult

# Residual-based / parameter-stability cointegration tests (EV-11, #419)
export engle_granger_test, phillips_ouliaris_test, hansen_instability_test, park_added_test
export EngleGrangerResult, PhillipsOuliarisResult, HansenInstabilityResult, ParkAddedResult

# Variance-ratio / random-walk tests (EV-27, #435)
export variance_ratio_test, VarianceRatioResult

# Convenience functions
export unit_root_summary, test_all_variables

# Model comparison tests
export LRTestResult, LMTestResult
export lr_test, lm_test

# Granger causality tests
export GrangerCausalityResult
export granger_test, granger_test_all

# VECM types
export VECMModel, VECMForecast, VECMGrangerResult
export VECMRestrictionTest   # EV-38 (#446)

# =============================================================================
# Exports - VAR Estimation
# =============================================================================

export estimate_var
export select_lag_order

# =============================================================================
# Exports - VECM Estimation
# =============================================================================

export estimate_vecm, to_var, select_vecm_rank
export cointegrating_rank, granger_causality_vecm
export identify_svec, SVECResult, permanent_transitory
# EV-38 (#446): Johansen LR restriction tests on the cointegrating structure
export test_beta_restriction, test_alpha_restriction, test_weak_exogeneity
export test_known_beta, test_joint_restriction

# =============================================================================
# Exports - Bayesian Estimation
# =============================================================================

export BVARPosterior, BVARForecast
export TVPVARPosterior, estimate_tvpvar, volatility_path
export MFVARPosterior, estimate_mfvar, latent_path
export optimize_hyperparameters_glp, GLPHyperparameters
export estimate_bvar
export posterior_mean_model
export posterior_median_model
export DSGEVARPrior, DSGEVARLambdaProfile, DSGEVARPosterior, dsge_var_prior, dsge_var_logml, select_dsge_var_lambda, estimate_dsge_var

# =============================================================================
# Exports - Prior Functions
# =============================================================================

export gen_dummy_obs
export log_marginal_likelihood
export optimize_hyperparameters
export optimize_hyperparameters_full

# =============================================================================
# Exports - Structural Identification
# =============================================================================

export identify_cholesky, cholesky_factor
export identify_sign
export identify_narrative
export identify_long_run
export identify_proxy, ProxySVARResult, proxy_ar_band
export estimate_svar, SVARPattern, SVARModel, recursive_pattern
export identify_max_share, MaxShareResult
export a_model_pattern, b_model_pattern, ab_model_pattern, blanchard_quah_pattern
export compute_Q, generate_Q
export compute_irf, compute_structural_shocks
export IdentificationMethod, register_identification!

# Arias et al. (2018) SVAR identification
export AbstractSVARRestriction, is_linear_zero, sign_check
export ZeroRestriction, SignRestriction, SVARRestrictions, AriasSVARResult
export check_identification, IdentificationStatus
export LongRunZeroRestriction, A0ZeroRestriction, AplusZeroRestriction
export A0SignRestriction, AplusSignRestriction
export ElasticityBound, MagnitudeBound, FEVDShareRestriction, CumulativeRestriction
export NarrativeShockRestriction, NarrativeContributionRestriction
export BayesianSetIdentifiedSVAR
export identify_arias, identify_arias_bayesian
export RobustBayesResult, identified_set_bounds, identify_robust_bayes
export zero_restriction, sign_restriction, add_zero!
export a0_zero_restriction, a0_sign_restriction
export aplus_zero_restriction, aplus_sign_restriction
export elasticity_bound, magnitude_bound, fevd_share_restriction, cumulative_restriction
export narrative_shock_restriction, narrative_contribution_restriction
export irf_percentiles, irf_mean

# Sign restriction identified set (Baumeister & Hamilton 2015)
export SignIdentifiedSet, irf_bounds, irf_median
export median_target, modal_model, joint_band, sup_t_band
export structural_shocks, label_shocks

# Mountford & Uhlig (2009) penalty function identification
export UhligSVARResult, identify_uhlig

# =============================================================================
# Exports - IRF and FEVD
# =============================================================================

export irf
export fevd
export generalized_fevd
export lp_fevd

# =============================================================================
# Exports - Historical Decomposition
# =============================================================================

export AbstractHistoricalDecomposition
export HistoricalDecomposition, BayesianHistoricalDecomposition
export historical_decomposition
export contribution, total_shock_contribution, verify_decomposition

# =============================================================================
# Exports - Report, Tables, and Result Interface
# =============================================================================

export report, refs
export long_table, write_csv                 # Tables.jl-compatible tidy exports (#346)
export coef_table                            # Configurable CI coefficient table (#936)
export DEFAULT_CI_MACRO, DEFAULT_CI_MICRO, DEFAULT_QUANTILES_MACRO, DEFAULT_QUANTILES_MICRO, default_ci_level
export ReproManifest, capture_manifest, reproduce, ReproReport   # reproducibility manifest (#345)
export manifest, has_manifest, export_manifest, diff_manifests, repro_script  # Reproducibility v2 (#1009)
export save_model, load_model, model_info, list_bundle_keys, SERIALIZATION_FORMAT_VERSION  # versioned serialization (#347, #785, #1008)
export point_estimate, has_uncertainty, uncertainty_bounds
export set_display_backend, get_display_backend, with_display_backend
export default_abstol, default_reltol
export MacroModelError, ConvergenceError, IdentificationError, SingularSystemError, SerializationError
export SpecificationError, DataValidationError, DSGESolveError, StochasticSingularityError

# =============================================================================
# Exports - Factor Models
# =============================================================================

export estimate_factors
export ic_criteria
export scree_plot_data

# Dynamic Factor Model functions
export estimate_dynamic_factors
export ic_criteria_dynamic
export forecast
export companion_matrix_factors
export is_stationary

# Generalized Dynamic Factor Model functions
export estimate_gdfm
export GDFMNowcastResult, nowcast_gdfm
export FHLZModel, estimate_gdfm_fhlz
export CointegratedGDFM, estimate_gdfm_i1
export BandPassGDFMResult, EurocoinResult, SpectralFEVDResult
export bandpass_gdfm, eurocoin_indicator, spectral_fevd
export ic_criteria_gdfm
export hallin_liska, HallinLiskaResult
export bai_ng_q, BaiNgQResult
export amengual_watson_q, AmengualWatsonResult
export OnatskiQTestResult, AhnHorensteinResult, OnatskiEDResult
export onatski_q_test, onatski_q_select, ahn_horenstein, onatski_ed
export common_variance_share
export spectral_eigenvalue_plot_data
export TimeVaryingGDFM, estimate_tv_gdfm

# Structural DFM types and estimation
export StructuralDFM, estimate_structural_dfm, varindex

# FAVAR types and estimation
export FAVARModel, BayesianFAVAR
export estimate_favar
export favar_panel_irf, favar_panel_forecast, sdfm_panel_irf
export QuantileVARModel, QuantileImpulseResponse, QuantileFAVAR, VBQuantileFAVAR
export estimate_qvar, qirf, estimate_qfavar, qfavar_panel_irf, qfavar_panel_forecast

# Quantile Factor Model types and estimation
export QuantileFactorModel, QFMICResult, estimate_qfm, ic_criteria_qfm
export QuantileFactorGrid, QFMSpanningResult, QFMLoadingConstancyTest
export test_qfm_spanning, test_qfm_loading_constancy
export QuantileFactorPanelModel, estimate_xtqreg_factors

# =============================================================================
# Exports - Utility Functions
# =============================================================================

export get_log_level, set_log_level, with_log_level  # structured-logging facade (#348, #1012, #1024)
export AbstractStateSpaceModel, ReproFieldDiff       # API-02 (#1024)
export robust_inv
export safe_cholesky
export safe_cholesky_jitter
export construct_var_matrices
export extract_ar_coefficients
export companion_matrix

# Type accessor functions
export nvars, nlags, ncoefs, effective_nobs

# =============================================================================
# Exports - Local Projections
# =============================================================================

# Core LP estimation (Jordà 2005)
export estimate_lp, lp_irf, cumulative_irf
export estimate_lp_multi, estimate_lp_cholesky, compare_var_lp
export structural_lp

# HAC covariance estimators
export newey_west, white_vcov, driscoll_kraay, optimal_bandwidth_andrews
export robust_vcov
export register_cov_estimator!

# Long-run variance toolkit (EV-12)
export lrvar, lrcov, lrcov_oneside, varhac, optimal_bandwidth_nw94

# Single-equation cointegrating regression (EV-10, #418): FMOLS/CCR/DOLS
export estimate_cointreg, CointRegModel
export estimate_xtcointreg, PanelCointRegModel   # EV-22 (#430): panel FMOLS/DOLS

# LP-IV (Stock & Watson 2018)
export estimate_lp_iv, lp_iv_irf
export montiel_olea_pflueger_f, lp_iv_ar_band, MontielOleaPfluegerF, LPIVARBand
export weak_instrument_test, sargan_test

# Smooth LP (Barnichon & Brownlees 2019)
export estimate_smooth_lp, smooth_lp_irf
export bspline_basis, cross_validate_lambda, compare_smooth_lp

# State-dependent LP (Auerbach & Gorodnichenko 2013)
export estimate_state_lp, state_irf
export logistic_transition, exponential_transition, indicator_transition
export estimate_transition_params, test_regime_difference

# Propensity score LP (Angrist et al. 2018)
export estimate_propensity_lp, propensity_irf
export estimate_propensity_score, inverse_propensity_weights
export doubly_robust_lp, propensity_diagnostics

# =============================================================================
# Exports - GMM Estimation
# =============================================================================

export estimate_gmm, gmm_objective, gmm_summary
export optimal_weighting_matrix, identity_weighting
export j_test, numerical_gradient
export estimate_lp_gmm, lp_gmm_moments
export linear_gmm_solve, gmm_sandwich_vcov, andrews_lu_mmsc
export ParameterTransform, to_unconstrained, to_constrained, transform_jacobian, log_jacobian
export SMMModel, estimate_smm, autocovariance_moments, autocovariance_moment_contributions

# =============================================================================
# Exports - Panel VAR
# =============================================================================

# Types
export PVARModel, PVARStability, PVARTestResult

# Estimation
export estimate_pvar, estimate_pvar_feols

# Analysis
export pvar_oirf, pvar_girf, pvar_fevd, pvar_stability
# Name-carrying wrappers for plotting (PLT-29)
export pvar_irf, pvar_fevd_result

# Bootstrap
export pvar_bootstrap_irf

# Specification tests
export pvar_hansen_j, pvar_mmsc, pvar_lag_selection, arellano_bond_ar_test

# =============================================================================
# Exports - Panel Regression
# =============================================================================

# Types
export PanelRegModel, PanelIVModel, PanelLogitModel, PanelProbitModel, PanelTestResult

# Estimation
export estimate_xtreg, estimate_xtiv, estimate_xtlogit, estimate_xtprobit
export absorb_fe

# Specification tests
export hausman_test, breusch_pagan_test, f_test_fe
export pesaran_cd_test, wooldridge_ar_test, modified_wald_test

# =============================================================================
# Exports - Difference-in-Differences / Event Study
# =============================================================================

# Types
export DIDResult, EventStudyLP, LPDiDResult, BaconDecomposition
export PretrendTestResult, NegativeWeightResult, HonestDiDResult

# Estimation
export estimate_did, estimate_event_study_lp, estimate_lp_did

# Sensitivity analysis
export honest_did

# Diagnostics
export bacon_decomposition, pretrend_test, negative_weight_check

# =============================================================================
# Exports - ARIMA Models
# =============================================================================

# Abstract type
export AbstractARIMAModel

# Model types
export ARModel, MAModel, ARMAModel, ARIMAModel, SARIMAModel
export ARIMAForecast, ARIMAOrderSelection

# Type accessors
export ar_order, ma_order, diff_order

# Estimation functions
export estimate_ar, estimate_ma, estimate_arma, estimate_arima
export estimate_sarima, auto_sarima

# Order selection
export select_arima_order, auto_arima, ic_table

# ARFIMA — fractional integration (EV-13, #421)
export estimate_arfima, ARFIMAModel
export test_gph, test_local_whittle, GPHResult, LocalWhittleResult

# State-space module (EV-37, #445): public Kalman MLE + TVP regression
export StateSpaceModel, StateSpaceForecast, SteadyStateKalman, steady_state_kalman
export estimate_statespace, estimate_tvp_reg, estimate_local_level, estimate_local_linear_trend

# =============================================================================
# Exports - Non-Gaussian VAR Identification
# =============================================================================

# Abstract types
export AbstractNormalityTest, AbstractNonGaussianSVAR

# Result types
export NormalityTestResult, NormalityTestSuite
export ICASVARResult, NonGaussianMLResult, NonGaussianGMMResult
export LewisTVVResult
export SVSVARResult
export MarkovSwitchingSVARResult, GARCHSVARResult
export SmoothTransitionSVARResult, ExternalVolatilitySVARResult
export IdentifiabilityTestResult

# Normality tests
export jarque_bera_test, mardia_test, doornik_hansen_test
export henze_zirkler_test, normality_test_suite

# ICA-based SVAR identification
export identify_fastica, identify_jade, identify_sobi
export identify_dcov, identify_hsic, identify_cvm

# Non-Gaussian ML SVAR
export identify_student_t, identify_mixture_normal
export identify_pml, identify_skew_normal, identify_nongaussian_ml
export LMSSVARResult, estimate_lms_svar, lms_project_B
export SVARHypothesisTest, NonGaussianDiagnostics
export recursiveness_hypothesis, impact_zero_hypothesis, impact_linear_hypothesis
export long_run_hypothesis, horizon_irf_hypothesis, mixed_svar_hypothesis
export nonlinear_svar_hypothesis, test_svar_hypothesis, diagnose_nongaussian_svar

# Moment-based GMM SVAR
export identify_gmm_moments
export LanneLuotoGMMResult, GMMMomentSelectionResult,
       estimate_lanne_luoto_gmm, select_gmm_moments

# Time-varying-volatility SVAR (Lewis 2021)
export identify_lewis_tvv

# Stochastic-volatility SVAR, EM-ML (Bertsche–Braun 2022)
export identify_sv_svar

# Heteroskedasticity identification
export identify_markov_switching, identify_garch
export identify_smooth_transition, identify_external_volatility

# Identifiability tests
export test_shock_gaussianity
export test_gaussian_vs_nongaussian, test_shock_independence
export test_overidentification, test_label_stability
export test_lambda_distinct, test_restrictions
export test_gaussian_shock_count

# Non-fundamental Strong SVARMA core & estimation (NGID-05 #905, NGID-06 #906, NGID-07 #907)
export SVARMAModel, ssvarma_filter_shocks, fundamentalness_regime, blaschke_representations
export estimate_ssvarma
export FundamentalnessTestResult, SufficientInformationTestResult
export test_fundamentalness, test_sufficient_information

# =============================================================================
# Exports - Volatility Models (ARCH/GARCH/SV)
# =============================================================================

# Abstract type
export AbstractVolatilityModel

# ARCH types and estimation
export ARCHModel, VolatilityForecast
export estimate_arch
export arch_lm_test, ljung_box_squared

# GARCH types and estimation
export GARCHModel, EGARCHModel, GJRGARCHModel
export estimate_garch, estimate_egarch, estimate_gjr_garch
export estimate_garch_midas, GARCHMIDASModel, GARCHMIDASForecast, MGARCHForecast   # EV-02 (#410), API-02 (#1024)
export estimate_figarch, estimate_fiegarch, FIGARCHModel, FIEGARCHModel   # EV-14 (#422): FIGARCH/FIEGARCH
export news_impact_curve
# EV-15 (#423): IGARCH / Component-GARCH / APARCH + volatility misspecification tests
export IGARCHModel, CGARCHModel, APARCHModel
export estimate_igarch, estimate_cgarch, estimate_aparch
export component_variances, test_sign_bias, test_nyblom, SignBiasTestResult, NyblomTestResult

# Multivariate GARCH (EV-16, #424): CCC / DCC / BEKK
export AbstractMGARCHModel, MGARCHModel
export estimate_ccc, estimate_dcc, estimate_bekk
export covariances, correlations, variances

# SV types and estimation
export SVModel
export estimate_sv

# Type accessors
export arch_order, garch_order, persistence, halflife, unconditional_variance

# =============================================================================
# Exports — Nonlinear Time Series (threshold/SETAR)
# =============================================================================

export AbstractNonlinearTSModel
export ThresholdModel, ThresholdForecast, HansenLinearityTest
export estimate_threshold, estimate_setar, test_hansen_linearity
# EV-06: smooth-transition autoregression (STAR/LSTR1/LSTR2/ESTR)
export STARModel, STARForecast
export estimate_star, test_star_linearity, STARLinearityTest
# EV-07: Markov-switching regression / mean-switching AR (Hamilton 1989; Kim 1994)
export MSModel, MSForecast
export estimate_ms, estimate_ms_ar

# =============================================================================
# Exports — Nonparametric regression & density (EV-33, #441)
# =============================================================================
export KernelDensity, KernelRegression, LowessFit
export kernel_density, kernel_reg, lowess

# =============================================================================
# Exports - Spectral Analysis & ACF/PACF
# =============================================================================

# Result types
export ACFResult, SpectralDensityResult, CrossSpectrumResult, TransferFunctionResult

# ACF/PACF/CCF
export acf, pacf, acf_pacf, ccf

# Spectral estimation
export periodogram, spectral_density

# Cross-spectral analysis
export cross_spectrum, coherence, phase, gain

# Spectral diagnostics
export band_power

# Filtering
export filter_bandpass, BandpassFilterResult, transfer_function

# Portmanteau & serial correlation tests
export LjungBoxResult, BoxPierceResult, DurbinWatsonResult
export FisherTestResult, BartlettWhiteNoiseResult
export ljung_box_test, box_pierce_test, durbin_watson_test
export test_fisher, test_bartlett_white_noise
# BDS independence test (EV-28, #436)
export bds_test, BDSResult

# =============================================================================
# Exports - Time Series Filters
# =============================================================================

# Abstract type
export AbstractFilterResult

# Result types
export HPFilterResult, HamiltonFilterResult, BeveridgeNelsonFilterResult
export BaxterKingFilterResult, BoostedHPFilterResult, X13FilterResult

# Filter functions
export filter_hp, filter_hamilton, filter_beveridge_nelson, filter_baxter_king, filter_boosted_hp
export filter_x13

# Accessors
export trend, cycle, seasonal, adjusted

# =============================================================================
# Exports - StatsAPI Interface
# =============================================================================

export fit, coef, vcov, residuals, predict, fitted
export r2, adjr2, aic, bic, dof, dof_residual, nobs
export loglikelihood, nullloglikelihood, deviance, nulldeviance
export confint, stderror, islinear, coefnames, coeftable, isfitted
export modelmatrix, response, responsename, weights
export thresholds, ModelCoefTable

# =============================================================================
# Exports - Data Module
# =============================================================================

# Data types and frequency
export AbstractMacroData, TimeSeriesData, PanelData, CrossSectionData
export Frequency, Daily, Monthly, Quarterly, Yearly, Mixed, Other

# Constructors and accessors
export varnames, frequency, time_index, obs_id, rename_vars!
export set_time_index!, set_obs_id!, desc, vardesc, set_desc!, with_desc, set_vardesc!, dates, set_dates!, with_dates, time_labels
export xtset, isbalanced, groups, ngroups, group_data, PanelSummary, panel_summary
export panel_lag, panel_lead, panel_diff, add_panel_lag, add_panel_lead, add_panel_diff

# Validation
export DataDiagnostic, diagnose, fix, dropna, keeprows, validate_for_model

# Transformations
export apply_tcode, inverse_tcode, apply_filter

# Summary statistics
export DataSummary, describe_data

# Conversion
export to_matrix, to_vector

# Examples
export load_example

# Simulation DGPs (public simulators, ex-test/dgp)
export dgp_var, true_lyapunov_gamma0, true_var_irf, true_var_fevd, true_var_hd
export dgp_nongaussian_var, dgp_heteroskedastic_var, dgp_ssvarma
export dgp_arima, dgp_trend_cycle, dgp_ar2_peak, dgp_lagged_pair, dgp_state_space, dgp_unit_root_pair
export dgp_vecm, dgp_cointreg, dgp_panel_var, dgp_ardl, dgp_nardl, dgp_pmg
export dgp_garch_family, dgp_sv, dgp_mgarch, dgp_midas
export dgp_dynamic_factors, dgp_mixed_frequency_panel, dgp_quantile_factors, dgp_qfavar
export dgp_infinite_gdfm
export dgp_lp_iv, dgp_state_dependent_var, dgp_propensity, dgp_hac
export dgp_cross_section, dgp_panel, dgp_staggered_did
export dgp_regime_switching
export dgp_gmm, dgp_pce_draws, dgp_dsge_observed
export true_arma_spectrum, true_mm_aggregate, true_logit_ame, true_probit_ame

# =============================================================================
# Exports - Cross-Sectional Regression
# =============================================================================

# Types
export RegModel, LogitModel, ProbitModel, MarginalEffects
export OrderedLogitModel, OrderedProbitModel, estimate_ologit, estimate_oprobit
export generalized_residuals   # #507: ordered-model score residual
export MultinomialLogitModel, estimate_mlogit
export RIDiscreteChoiceSolution, RIIIADiagnostic, RILogitModel, solve_ri_discrete, test_ri_iia, estimate_ri_logit

# Estimation
export estimate_reg, estimate_iv, estimate_logit, estimate_probit
export conley_se
export estimate_qreg, QuantileRegModel
export estimate_rdd, RDDResult
export wild_cluster_bootstrap, WildClusterBootstrap
export anderson_rubin_test, anderson_rubin_ci, AndersonRubinTest, AndersonRubinCI

# Penalized regression — EV-03 (#411)
export PenalizedRegModel, estimate_ridge, estimate_lasso, estimate_elastic_net

# Variable selection — EV-04 (#412): stepwise / best-subset / GETS
export select_variables, SelectionResult

# Censored / truncated regression — EV-17 (#425)
export TobitModel, TruncRegModel, estimate_tobit, estimate_truncreg

# Heckman sample-selection model — EV-18 (#426)
export HeckmanModel, estimate_heckman

# Count-data regression — EV-19 (#427)
export PoissonModel, NegBinModel, DispersionTest,
       estimate_poisson, estimate_nbreg, dispersion_test, incidence_rate_ratio

# Robust regression (M / MM estimation) — EV-40 (#448)
export RobustRegModel, estimate_robust

# Systems estimation — SUR / 3SLS (EV-35, #443)
export estimate_sur, estimate_3sls, SURModel, ThreeSLSModel

# Marginal effects, diagnostics, prediction
export marginal_effects, odds_ratio, vif, classification_table, OddsRatio, MultinomialMarginalEffects
export brant_test, hausman_iia

# OLS residual diagnostics — EV-31 (#439)
# Note: `breusch_pagan_test` is ALSO exported for PanelRegModel (src/preg, line ~821);
# these are distinct methods on the same generic — do not deduplicate the symbol.
export white_test, glejser_test, harvey_test, breusch_godfrey_test, reset_test, RegDiagnosticResult

# Stability & influence diagnostics — EV-32 (#440)
export recursive_residuals, cusum_test, cusumsq_test, chow_test, influence_stats,
       StabilityResult, InfluenceStats

# =============================================================================
# Exports — MIDAS Regression (EV-01)
# =============================================================================

export estimate_midas, MIDASModel, MIDASForecast, midas_weights

# =============================================================================
# Exports — ARDL & Bounds Test (EV-08, #416)
# =============================================================================

export estimate_ardl, test_bounds, long_run, ecm_form, ARDLModel, ARDLLongRun, ARDLBoundsTest
# NARDL — nonlinear (asymmetric) ARDL (EV-09, #417)
export estimate_nardl, test_symmetry, dynamic_multipliers,
       NARDLModel, NARDLSymmetryTest, NARDLMultipliers

# =============================================================================
# Exports — Panel ARDL: PMG / MG / DFE (EV-23, #431)
# =============================================================================

export estimate_pmg, PMGModel

# =============================================================================
# Exports — Forecast Evaluation & Combination (EV-39, #447)
# =============================================================================

export forecast_evaluate, test_diebold_mariano, test_clark_west, test_mincer_zarnowitz,
       test_encompassing, combine_forecasts,
       ForecastEvaluation, DMTestResult, ClarkWestResult, MincerZarnowitzResult,
       ForecastEncompassingResult, ForecastCombination

# QFM Distributional Forecasting & Growth-at-Risk (QFM-07, #889)
export GrowthAtRiskResult, growth_at_risk

# =============================================================================
# Exports - Plotting
# =============================================================================

export plot_result, PlotOutput, save_plot, display_plot, render_svg, render_png, render_pdf

# =============================================================================
# Exports - License
# =============================================================================

export warranty, conditions


# Centralized exports consolidated from structural subfiles (J13-09)
export MitBlock
export blanchard_nk_spec

# Non-exported public contract symbols (Julia 1.11+ `public`, J13-09, INFRA-01)
public X13, serial_fields, serial_construct
