# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Universal StatsAPI.jl Conformance (INFRA-04 / #1011)
# =============================================================================
# Centralizes cross-pillar StatsAPI extensions after all model/result structs
# and reporting helpers (`coef_table`, `_coef_nt`, `default_ci_level`) are loaded:
#   1. `ModelCoefTable` & `StatsAPI.coeftable` (Tables.jl-compatible, PrettyTables show)
#   2. Universal `StatsAPI.fitted`, `StatsAPI.coefnames`, `StatsAPI.isfitted`
#   3. Missing `coef` / `vcov` / `stderror` / `confint` / `nobs` / `residuals`
#      on SUR/3SLS, Bayesian posteriors, FAVAR, SVAR, Factor, Nowcast, RDD, DSGE, IO
#   4. Missing `adjr2`, `deviance` / `nulldeviance` / `nullloglikelihood`,
#      `modelmatrix` / `response` / `responsename` / `weights`
#   5. Universal `StatsAPI.fit(ModelType, ...)` delegation

# ─────────────────────────────────────────────────────────────────────────────
# 1. ModelCoefTable & StatsAPI.coeftable
# ─────────────────────────────────────────────────────────────────────────────

"""
    ModelCoefTable

Structured coefficient table returned by `StatsAPI.coeftable`. Implements
the `Tables.jl` source interface (`DataFrame(coeftable(m))`) and pretty-prints
via `PrettyTables`.

# Fields
- `cols::Vector{Vector}` — column vectors (typically estimate, std. error, stat, p-value, CI bounds)
- `colnms::Vector{String}` — column names
- `rownms::Vector{String}` — row (parameter) labels
- `pvalcol::Int` — 1-based column index of p-values (`0` if absent)
- `teststatcol::Int` — 1-based column index of test statistics (`0` if absent)
- `conf_level::Float64` — confidence / credible interval level used
"""
struct ModelCoefTable
    cols::Vector{Vector}
    colnms::Vector{String}
    rownms::Vector{String}
    pvalcol::Int
    teststatcol::Int
    conf_level::Float64
end

default_ci_level(ct::ModelCoefTable) = Float64(ct.conf_level)

function Base.show(io::IO, ct::ModelCoefTable)
    nr = length(ct.rownms)
    nc = length(ct.colnms)
    data = Matrix{Any}(undef, nr, nc + 1)
    for i in 1:nr
        data[i, 1] = ct.rownms[i]
        for j in 1:nc
            v = ct.cols[j][i]
            data[i, j + 1] = v isa AbstractFloat ? _fmt(v) : v
        end
    end
    _pretty_table(io, data;
                  column_labels=vcat([""], ct.colnms),
                  alignment=vcat([:l], fill(:r, nc)))
end
Base.show(io::IO, ::MIME"text/plain", ct::ModelCoefTable) = show(io, ct)

report(ct::ModelCoefTable) = report(stdout, ct)
report(io::IO, ct::ModelCoefTable) = _report_via_show(io, ct)

Tables.istable(::Type{ModelCoefTable}) = true
Tables.columnaccess(::Type{ModelCoefTable}) = true
Tables.rowaccess(::Type{ModelCoefTable}) = true

function Tables.columns(ct::ModelCoefTable)
    col_syms = Symbol[:Name]
    col_vecs = Any[copy(ct.rownms)]
    seen = Set{Symbol}(col_syms)
    for (j, nm) in enumerate(ct.colnms)
        s = Symbol(replace(nm, r"[^A-Za-z0-9_]" => "_"))
        while s in seen
            s = Symbol(s, "_", j)
        end
        push!(seen, s)
        push!(col_syms, s)
        push!(col_vecs, ct.cols[j])
    end
    return NamedTuple{Tuple(col_syms)}(Tuple(col_vecs))
end

Tables.rows(ct::ModelCoefTable) = Tables.rows(Tables.columns(ct))
Tables.schema(ct::ModelCoefTable) = Tables.schema(Tables.columns(ct))

function _nt_to_coeftable(nt::NamedTuple, lv::Float64)
    ks = collect(keys(nt))
    isempty(ks) && return ModelCoefTable(Vector[], String[], String[], 0, 0, lv)
    nrows = length(nt[ks[1]])
    # Identify label columns vs numeric/value columns
    label_keys = Symbol[]
    val_keys = Symbol[]
    for k in ks
        v = nt[k]
        if k in (:term, :parameter, :variable, :equation, :block, :alternative, :regime, :name) ||
           eltype(v) <: AbstractString
            push!(label_keys, k)
        else
            push!(val_keys, k)
        end
    end
    rownms = if isempty(label_keys)
        String["row_$i" for i in 1:nrows]
    elseif length(label_keys) == 1
        String[string(nt[label_keys[1]][i]) for i in 1:nrows]
    else
        String[join((string(nt[k][i]) for k in label_keys), ":") for i in 1:nrows]
    end
    # If all columns were strings, keep them as value columns too
    if isempty(val_keys)
        val_keys = ks
    end
    colnms = String[string(k) for k in val_keys]
    cols = Vector[collect(nt[k]) for k in val_keys]
    pvalcol = something(findfirst(==("p_value"), colnms), 0)
    statcol = something(findfirst(x -> x in ("stat", "t_stat", "z_stat"), colnms), 0)
    return ModelCoefTable(cols, colnms, rownms, pvalcol, statcol, lv)
end

function _build_coeftable(m; level::Real=default_ci_level(m))
    lv = Float64(_validate_conf_level(level))
    nt = coef_table(m; conf_level=lv)
    return _nt_to_coeftable(nt, lv)
end

const _MEM_STAT_MODEL_UNION = Union{
    AbstractVARModel, AbstractFactorModel, AbstractVolatilityModel,
    AbstractMGARCHModel, AbstractNowcastModel, AbstractDSGEModel,
    AbstractNonlinearTSModel, AbstractStateSpaceModel, AbstractStructuralModel,
    AbstractARIMAModel, AbstractLPModel, AbstractGMMModel,
    AbstractBayesianResult, AbstractFrequentistResult,
    RegModel, RobustRegModel, LogitModel, ProbitModel,
    OrderedLogitModel, OrderedProbitModel, MultinomialLogitModel,
    PoissonModel, NegBinModel, TobitModel, TruncRegModel, HeckmanModel,
    PenalizedRegModel, QuantileRegModel,
    PanelRegModel, PanelIVModel, PanelLogitModel, PanelProbitModel,
    PanelCointRegModel, CointRegModel,
    ARDLModel, NARDLModel, PMGModel, MIDASModel,
    SURModel, ThreeSLSModel, PVARModel,
    QuantileFAVAR, QuantileFactorPanelModel,
    RIEstimationResult, RILogitModel,
    LeontiefModel, GhoshModel, SVARModel,
    MIPooledModel,
}

StatsAPI.coeftable(m::_MEM_STAT_MODEL_UNION; level::Real=default_ci_level(m)) =
    _build_coeftable(m; level=level)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Universal StatsAPI.isfitted & StatsAPI.fitted
# ─────────────────────────────────────────────────────────────────────────────

# Already-estimated package model structs are fitted by construction
# (StateSpaceModel overrides this with `ss.method !== :spec && ss.T_obs > 0`).
StatsAPI.isfitted(::_MEM_STAT_MODEL_UNION) = true

# Models storing `.fitted` directly
for MT in (
    :RegModel, :RobustRegModel, :LogitModel, :ProbitModel,
    :PanelRegModel, :PanelIVModel, :PanelLogitModel, :PanelProbitModel,
    :TobitModel, :TruncRegModel, :MultinomialLogitModel, :PenalizedRegModel,
    :ARDLModel, :SURModel, :ThreeSLSModel, :KernelRegression, :LowessFit,
    :ARCHModel, :GARCHModel, :EGARCHModel, :GJRGARCHModel,
    :IGARCHModel, :APARCHModel, :FIGARCHModel, :FIEGARCHModel,
    :CGARCHModel,
)
    @eval StatsAPI.fitted(m::$MT) = m.fitted
end
StatsAPI.fitted(m::GARCHMIDASModel) = fill(m.mu, length(m.ret_idx))

# Models whose 0-arg `predict(m)` returns in-sample fitted values
for MT in (
    :VARModel, :VECMModel, :HeckmanModel, :MGARCHModel,
    :FactorModel, :DynamicFactorModel, :GeneralizedDynamicFactorModel,
    :StructuralDFM, :FHLZModel, :CointegratedGDFM,
    :LPModel, :LPIVModel, :SmoothLPModel, :StateLPModel, :PropensityLPModel,
    :SVModel,
)
    @eval StatsAPI.fitted(m::$MT) = predict(m)
end

StatsAPI.fitted(m::NARDLModel) = fitted(m.ardl)
StatsAPI.predict(m::NARDLModel) = predict(m.ardl)
StatsAPI.fitted(m::FAVARModel) = @view(m.Y[(m.p + 1):end, :]) - m.U
StatsAPI.fitted(m::ThresholdModel) = m.y[(end - length(m.residuals) + 1):end] .- m.residuals
StatsAPI.fitted(m::STARModel) = m.y[(end - length(m.residuals) + 1):end] .- m.residuals
StatsAPI.fitted(m::NowcastDFM) = m.X_sm
StatsAPI.fitted(m::NowcastBVAR) = m.X_sm
StatsAPI.fitted(m::NowcastBridge) = m.Y_nowcast

# ─────────────────────────────────────────────────────────────────────────────
# 3. Missing coef / vcov / stderror / confint / nobs / residuals / dof
# ─────────────────────────────────────────────────────────────────────────────

# --- SURModel & ThreeSLSModel ---
for MT in (:SURModel, :ThreeSLSModel)
    @eval begin
        StatsAPI.coef(m::$MT) = reduce(vcat, m.betas)
        StatsAPI.vcov(m::$MT) = m.vcov_mat
        StatsAPI.stderror(m::$MT) = reduce(vcat, m.ses)
        StatsAPI.nobs(m::$MT) = m.nobs
        StatsAPI.residuals(m::$MT) = m.residuals
        StatsAPI.dof(m::$MT) = sum(om -> count(!, om),
            _infer_system_omitted_masks(m.betas, m.ses, m.vcov_mat;
                                        restricted=(m isa SURModel && m.restricted)))
        StatsAPI.dof_residual(m::$MT) = max(m.nobs * length(m.betas) - dof(m), 0)
        StatsAPI.r2(m::$MT) = m.mcelroy_r2
        StatsAPI.islinear(::$MT) = true
    end
end
StatsAPI.loglikelihood(m::SURModel) = m.loglik

# --- NARDLModel missing StatsAPI methods ---
StatsAPI.stderror(m::NARDLModel) = stderror(m.ardl)
StatsAPI.dof_residual(m::NARDLModel) = dof_residual(m.ardl)
StatsAPI.islinear(::NARDLModel) = true

# --- Nonlinear TS models: explicit stderror & true joint vcov matching coef() (ADR-02) ---
function StatsAPI.stderror(m::ThresholdModel{T}) where {T}
    return vcat(m.se1, m.se2)
end
StatsAPI.vcov(m::ThresholdModel) = _threshold_vcov(m)

function StatsAPI.stderror(m::STARModel{T}) where {T}
    return vcat(m.se_phi1, m.se_phi2, T(m.se_gamma), m.se_c)
end
StatsAPI.vcov(m::STARModel) = _star_vcov(m)

function StatsAPI.stderror(m::MSModel{T}) where {T}
    if m.model_type === :ms_ar
        return vcat(vec(m.se_coefs[1, :]), m.se_ar)
    else
        return vec(m.se_coefs)
    end
end
StatsAPI.vcov(m::MSModel) = _ms_vcov(m)

# --- FAVARModel ---
StatsAPI.coef(m::FAVARModel) = m.B
StatsAPI.nobs(m::FAVARModel) = size(m.Y, 1)
StatsAPI.residuals(m::FAVARModel) = m.U
StatsAPI.dof(m::FAVARModel) = length(m.B)
StatsAPI.dof_residual(m::FAVARModel) = max(size(m.U, 1) - size(m.B, 1), 1)
StatsAPI.loglikelihood(m::FAVARModel) = m.loglik
StatsAPI.aic(m::FAVARModel) = m.aic
StatsAPI.bic(m::FAVARModel) = m.bic
StatsAPI.islinear(::FAVARModel) = true
function StatsAPI.vcov(m::FAVARModel{T}) where {T}
    _, X = construct_var_matrices(m.Y, m.p)
    T_eff, k = size(X, 1), size(X, 2)
    df = T_eff > k ? T_eff - k : T_eff
    Sigma_dof = (m.U' * m.U) / T(df)
    return kron(Sigma_dof, robust_inv(X' * X))
end
StatsAPI.stderror(m::FAVARModel) = _safe_diag_se(vcov(m))
function StatsAPI.confint(m::FAVARModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    b, se = vec(m.B), stderror(m)
    crit = T(quantile(TDist(dof_residual(m)), 1 - (1 - lv) / 2))
    return hcat(b .- crit .* se, b .+ crit .* se)
end

# --- Bayesian Posteriors (BVARPosterior, BayesianFAVARPosterior, MFVARPosterior, DSGEVARPosterior, TVPVARPosterior, VBQuantileFAVARPosterior) ---
function _bdraws_matrix(B_draws::AbstractArray{T,3}, n::Int) where {T}
    # Normalize to (n_draws, n_params) matrix matching column-major vec(B) of (k, n)
    if size(B_draws, 3) == n
        nd, k, _ = size(B_draws)
        M = Matrix{T}(undef, nd, k * n)
        @inbounds for d in 1:nd
            M[d, :] = vec(@view B_draws[d, :, :])
        end
        return M
    else
        k, _, nd = size(B_draws)
        M = Matrix{T}(undef, nd, k * n)
        @inbounds for d in 1:nd
            M[d, :] = vec(@view B_draws[:, :, d])
        end
        return M
    end
end

function _posterior_stats_from_draws(M::AbstractMatrix{T}, level::Real) where {T}
    lv = _validate_conf_level(level)
    a = (1.0 - Float64(lv)) / 2.0
    np = size(M, 2)
    lo = Vector{T}(undef, np)
    hi = Vector{T}(undef, np)
    @inbounds for j in 1:np
        col = @view M[:, j]
        lo[j] = T(quantile(col, a))
        hi[j] = T(quantile(col, 1.0 - a))
    end
    return hcat(lo, hi)
end

for PostT in (:BVARPosterior, :BayesianFAVARPosterior, :MFVARPosterior)
    @eval begin
        StatsAPI.nobs(m::$PostT) = size(m.data, 1)
        function StatsAPI.coef(m::$PostT)
            M = _bdraws_matrix(m.B_draws, m.n)
            return vec(mean(M; dims=1))
        end
        function StatsAPI.vcov(m::$PostT)
            M = _bdraws_matrix(m.B_draws, m.n)
            return cov(M)
        end
        function StatsAPI.stderror(m::$PostT)
            M = _bdraws_matrix(m.B_draws, m.n)
            return vec(std(M; dims=1))
        end
        function StatsAPI.confint(m::$PostT; level::Real=DEFAULT_CI_MACRO)
            M = _bdraws_matrix(m.B_draws, m.n)
            return _posterior_stats_from_draws(M, level)
        end
        StatsAPI.dof(m::$PostT) = length(coef(m))
        StatsAPI.islinear(::$PostT) = true
    end
end

StatsAPI.nobs(m::TVPVARPosterior) = size(m.Y, 1)
function StatsAPI.coef(m::TVPVARPosterior)
    return vec(mean(m.B_draws; dims=1))
end
function StatsAPI.stderror(m::TVPVARPosterior)
    return vec(std(m.B_draws; dims=1))
end
function StatsAPI.vcov(m::TVPVARPosterior{T}) where {T}
    nd = size(m.B_draws, 1)
    M = reshape(m.B_draws, nd, :)
    n_params = size(M, 2)
    if n_params > 2000
        @warn "vcov(::TVPVARPosterior): forming $(n_params)×$(n_params) joint posterior covariance matrix; use stderror(m) for marginal posterior standard deviations on high-dimensional TVP-VARs."
    end
    V = Matrix{T}(cov(M; dims=1))
    return T(0.5) .* (V .+ V')
end
function StatsAPI.confint(m::TVPVARPosterior{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    nd = size(m.B_draws, 1)
    M = reshape(m.B_draws, nd, :)
    return _posterior_stats_from_draws(M, level)
end

StatsAPI.nobs(m::DSGEVARPosterior) = size(m.data, 1)
function StatsAPI.coef(m::DSGEVARPosterior)
    if m.theta_draws !== nothing && !isempty(m.param_names) &&
       size(m.theta_draws, 2) == length(m.param_names)
        return vec(mean(m.theta_draws; dims=1))
    end
    M = _bdraws_matrix(m.B_draws, m.n)
    return vec(mean(M; dims=1))
end
function StatsAPI.vcov(m::DSGEVARPosterior)
    if m.theta_draws !== nothing && !isempty(m.param_names) &&
       size(m.theta_draws, 2) == length(m.param_names)
        return cov(m.theta_draws)
    end
    return cov(_bdraws_matrix(m.B_draws, m.n))
end
function StatsAPI.stderror(m::DSGEVARPosterior)
    return _safe_diag_se(vcov(m))
end
function StatsAPI.confint(m::DSGEVARPosterior; level::Real=DEFAULT_CI_MACRO)
    if m.theta_draws !== nothing && !isempty(m.param_names) &&
       size(m.theta_draws, 2) == length(m.param_names)
        return _posterior_stats_from_draws(m.theta_draws, level)
    end
    return _posterior_stats_from_draws(_bdraws_matrix(m.B_draws, m.n), level)
end

# --- BayesianDSGE & DSGEEstimation ---
StatsAPI.nobs(m::BayesianDSGE) = size(m.data, 2)
StatsAPI.vcov(m::BayesianDSGE) = cov(m.theta_draws)
StatsAPI.confint(m::BayesianDSGE; level::Real=DEFAULT_CI_MACRO) =
    _posterior_stats_from_draws(m.theta_draws, level)
StatsAPI.nobs(m::DSGEEstimation) = m.n_obs

# --- QuantileFAVAR & VBQuantileFAVARPosterior ---
StatsAPI.coef(m::QuantileFAVAR) = reduce(vcat, (vec(L) for L in m.loadings_list))
StatsAPI.coef(m::VBQuantileFAVARPosterior) = reduce(vcat, (vec(L) for L in m.loadings_mean))

# --- SVARModel ---
StatsAPI.coef(m::SVARModel) = vec(m.A \ m.B)
StatsAPI.nobs(m::SVARModel) = nobs(m.model)
StatsAPI.loglikelihood(m::SVARModel) = m.loglik

# --- Factor Models & Nowcast Models ---
StatsAPI.coef(m::FactorModel) = vec(m.loadings)
StatsAPI.coef(m::DynamicFactorModel) = vec(m.loadings)
StatsAPI.vcov(m::StructuralDFM) = vcov(m.factor_var)
StatsAPI.stderror(m::StructuralDFM) = stderror(m.factor_var)
StatsAPI.confint(m::StructuralDFM; level::Real=DEFAULT_CI_MACRO) = confint(m.factor_var; level=level)
StatsAPI.coefnames(m::StructuralDFM) = coefnames(m.factor_var)
StatsAPI.coef(m::QuantileFactorModel) = vec(m.loadings)
StatsAPI.coef(m::NowcastDFM) = vec(m.C)
StatsAPI.coef(m::NowcastBVAR) = vec(m.beta)
StatsAPI.coef(m::NowcastBridge) = reduce(vcat, (vec(c) for c in m.coefficients); init=Float64[])

# --- RDDResult, DIDResult, EventStudyLP, LPDiDResult (ADR-02: never fabricate diagonal vcov) ---
StatsAPI.coef(r::RDDResult{T}) where {T} = T[r.tau_conventional, r.tau_bias_corrected]
StatsAPI.stderror(r::RDDResult{T}) where {T} = T[r.se_conventional, r.se_robust]
function StatsAPI.vcov(::RDDResult)
    throw(ArgumentError(
        "vcov(::RDDResult) is unavailable: conventional and bias-corrected RDD estimators " *
        "do not have an estimated joint cross-estimator covariance (refusing to fabricate a " *
        "zero-off-diagonal matrix). Use stderror(r) for marginal standard errors."))
end
StatsAPI.nobs(r::RDDResult) = r.n_left + r.n_right

function StatsAPI.vcov(::EventStudyLP)
    throw(ArgumentError(
        "vcov(::EventStudyLP) is unavailable: event-study local projections are estimated via " *
        "separate per-horizon regressions without a joint cross-horizon covariance (refusing " *
        "to fabricate a zero-off-diagonal matrix). Use stderror(r) for marginal standard " *
        "errors, or r.vcov[h] for within-horizon covariance at horizon index h."))
end
function StatsAPI.vcov(::LPDiDResult)
    throw(ArgumentError(
        "vcov(::LPDiDResult) is unavailable: LP-DiD horizons are estimated via separate " *
        "per-horizon regressions without a joint cross-horizon covariance (refusing to " *
        "fabricate a zero-off-diagonal matrix). Use stderror(r) for marginal standard errors, " *
        "or r.vcov[h] for within-horizon covariance at horizon index h."))
end

# --- Input-Output Models ---
StatsAPI.nobs(m::LeontiefModel) = length(m.x)
StatsAPI.coef(m::LeontiefModel) = vec(m.A)
StatsAPI.nobs(m::GhoshModel) = length(m.x)
StatsAPI.coef(m::GhoshModel) = vec(m.B)

# --- Missing StatsAPI.islinear dispatches across fitted model types ---
for MT in (
    :PVARModel, :SVARModel, :DSGEVARPosterior, :FactorModel, :DynamicFactorModel,
    :GeneralizedDynamicFactorModel, :StructuralDFM, :NowcastDFM, :NowcastBVAR,
    :NowcastBridge, :DIDResult, :EventStudyLP, :LPDiDResult, :RDDResult,
    :LeontiefModel, :GhoshModel,
)
    @eval StatsAPI.islinear(::$MT) = true
end
for MT in (
    :ThresholdModel, :STARModel, :MSModel, :StateSpaceModel, :TVPVARPosterior,
    :QuantileRegModel, :QuantileFactorModel, :QuantileFAVAR, :VBQuantileFAVARPosterior,
)
    @eval StatsAPI.islinear(::$MT) = false
end

# ─────────────────────────────────────────────────────────────────────────────
# 4. Universal StatsAPI.coefnames (strict length parity with coef(m))
# ─────────────────────────────────────────────────────────────────────────────

for MT in (
    :RegModel, :RobustRegModel, :LogitModel, :ProbitModel,
    :PoissonModel, :NegBinModel, :TobitModel, :TruncRegModel, :PenalizedRegModel,
    :PanelRegModel, :PanelIVModel, :PanelLogitModel, :PanelProbitModel,
)
    @eval StatsAPI.coefnames(m::$MT) = _safe_labels(m.varnames, length(coef(m)), "x")
end

function StatsAPI.coefnames(m::QuantileRegModel)
    k = size(m.beta, 1)
    vns = _safe_labels(m.varnames, k, "x")
    size(m.beta, 2) == 1 && return vns
    return String["tau=$(t):$(v)" for t in m.taus for v in vns]
end

function StatsAPI.coefnames(m::MultinomialLogitModel)
    K = length(m.varnames)
    J_1 = size(m.beta, 2)
    alts = string.(m.categories)
    return String["$(alts[j + 1]):$(m.varnames[i])" for j in 1:J_1 for i in 1:K]
end

StatsAPI.coefnames(m::HeckmanModel) = _safe_labels(m.outcome_names, length(m.beta), "x")
StatsAPI.coefnames(m::ARDLModel) = _safe_labels(m.coefnames, length(m.coef), "x")
StatsAPI.coefnames(m::NARDLModel) = coefnames(m.ardl)
StatsAPI.coefnames(m::PMGModel) = _safe_labels(m.xnames, length(m.theta), "x")
function StatsAPI.coefnames(m::MIDASModel)
    n_coef = length(m.beta) + length(m.theta)
    length(m.varnames) == n_coef && return copy(m.varnames)
    vns = _safe_labels(m.varnames, length(m.beta), "x")
    return vcat(vns, String["theta_$i" for i in eachindex(m.theta)])
end

for MT in (:SURModel, :ThreeSLSModel)
    @eval function StatsAPI.coefnames(m::$MT)
        return String["$(m.eqnames[e]):$(v)" for e in eachindex(m.eqnames) for v in m.varnames[e]]
    end
end

function _var_coefnames(n::Int, p::Int, varnames, k::Int)
    vn = _safe_labels(varnames, n, "y")
    tnames = vcat(["const"], ["L$l.$(vn[v])" for l in 1:p for v in 1:n])
    length(tnames) == k || (tnames = ["coef_$i" for i in 1:k])
    return String["$(vn[j]):$(tnames[c])" for j in 1:n for c in 1:k]
end

StatsAPI.coefnames(m::VARModel) = _var_coefnames(nvars(m), m.p, m.varnames, size(m.B, 1))
StatsAPI.coefnames(m::FAVARModel) = _var_coefnames(size(m.B, 2), m.p, m.varnames, size(m.B, 1))
for PostT in (:BVARPosterior, :BayesianFAVARPosterior, :MFVARPosterior)
    @eval function StatsAPI.coefnames(m::$PostT)
        k = size(m.B_draws, 3) == m.n ? size(m.B_draws, 2) : size(m.B_draws, 1)
        return _var_coefnames(m.n, m.p, m.varnames, k)
    end
end

function StatsAPI.coefnames(m::PVARModel)
    nr, nc = size(m.Phi)
    vn = _safe_labels(m.varnames, nr, "y")
    tn = vcat(["L$l.$(vn[v])" for l in 1:m.p for v in 1:nr],
              String.(m.predet_names), String.(m.exog_names))
    length(tn) == nc || (tn = ["coef_$j" for j in 1:nc])
    return String["$(vn[i]):$(tn[j])" for j in 1:nc for i in 1:nr]
end

function StatsAPI.coefnames(m::QuantileVARModel)
    n = size(m.Y, 2)
    k = isempty(m.B_list) ? 0 : size(m.B_list[1], 1)
    base = _var_coefnames(n, m.p, m.varnames, k)
    length(m.B_list) == 1 && return base
    return String["tau=$(t):$(nm)" for t in m.taus for nm in base]
end

function StatsAPI.coefnames(m::VECMModel)
    n, r = size(m.alpha)
    vn = _safe_labels(m.varnames, n, "y")
    nms = String[]
    for j in 1:r, i in 1:n
        push!(nms, "alpha[$(vn[i]),ec$j]")
    end
    for (l, G) in enumerate(m.Gamma)
        for j in 1:size(G, 2), i in 1:size(G, 1)
            push!(nms, "Gamma$(l)[$(vn[min(i,n)]),$(vn[min(j,n)])]")
        end
    end
    for i in eachindex(m.mu)
        push!(nms, "mu[$(vn[min(i,n)])]")
    end
    return nms
end

function StatsAPI.coefnames(m::SVARMAModel)
    n = length(m.mu)
    vn = _safe_labels(m.varnames, n, "y")
    sn = _safe_labels(m.shock_names, n, "shock")
    nms = String["mu[$(vn[i])]" for i in 1:n]
    for l in 1:size(m.Phi, 3), j in 1:n, i in 1:n
        push!(nms, "Phi$(l)[$(vn[i]),$(vn[j])]")
    end
    for l in 1:size(m.Theta, 3), j in 1:n, i in 1:n
        push!(nms, "Theta$(l)[$(vn[i]),$(sn[j])]")
    end
    for j in 1:n, i in 1:n
        push!(nms, "C[$(vn[i]),$(sn[j])]")
    end
    return nms
end

StatsAPI.coefnames(m::ARModel) = vcat(_has_intercept(m) ? ["const"] : String[], ["ar$i" for i in 1:m.p])
StatsAPI.coefnames(m::MAModel) = vcat(_has_intercept(m) ? ["const"] : String[], ["ma$i" for i in 1:m.q])
StatsAPI.coefnames(m::ARMAModel) = vcat(_has_intercept(m) ? ["const"] : String[],
                                        ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q])
StatsAPI.coefnames(m::ARIMAModel) = vcat(_has_intercept(m) ? ["const"] : String[],
                                         ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q])
StatsAPI.coefnames(m::SARIMAModel) = vcat(_has_intercept(m) ? ["const"] : String[],
                                          ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q],
                                          ["sar$i" for i in 1:m.P], ["sma$i" for i in 1:m.Q])
StatsAPI.coefnames(m::ARFIMAModel) = vcat(["const", "d"], ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q])

StatsAPI.coefnames(m::ARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q])
StatsAPI.coefnames(m::GARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
StatsAPI.coefnames(m::IGARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
StatsAPI.coefnames(m::EGARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                                          ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
StatsAPI.coefnames(m::GJRGARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                                            ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
StatsAPI.coefnames(m::APARCHModel) = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                                          ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p], ["delta"])
StatsAPI.coefnames(m::FIGARCHModel) = vcat(["mu", "omega"], ["phi$i" for i in eachindex(m.phi)],
                                           ["beta$i" for i in eachindex(m.beta)], ["d"])
StatsAPI.coefnames(m::FIEGARCHModel) = vcat(["mu", "omega"], ["theta$i" for i in eachindex(m.theta)],
                                            ["gamma$i" for i in eachindex(m.gamma)],
                                            ["phi$i" for i in eachindex(m.phi)],
                                            ["beta$i" for i in eachindex(m.beta)], ["d"])
StatsAPI.coefnames(::CGARCHModel) = ["mu", "omega", "rho", "phi", "alpha", "beta"]
StatsAPI.coefnames(::GARCHMIDASModel) = ["mu", "alpha", "beta", "m_const", "theta", "w"]
function StatsAPI.coefnames(m::SVModel)
    names = String["mu", "phi", "sigma_eta"]
    m.leverage && !isempty(m.rho_post) && push!(names, "rho")
    m.dist === :student_t && !isempty(m.nu_post) && push!(names, "nu")
    return names
end
StatsAPI.coefnames(m::MGARCHModel) = _safe_labels(m.param_names, length(m.params), "param")

function StatsAPI.coefnames(m::ThresholdModel)
    xn = _safe_labels(m.xnames, length(m.beta1), "x")
    return vcat(["r1:$x" for x in xn], ["r2:$x" for x in xn])
end

function StatsAPI.coefnames(m::STARModel)
    zn = _safe_labels(m.znames, length(m.phi1), "z")
    nc = length(m.c)
    cn = nc == 1 ? ["c"] : ["c_$i" for i in 1:nc]
    return vcat(["lin:$z" for z in zn], ["nl:$z" for z in zn], ["gamma"], cn)
end

function StatsAPI.coefnames(m::MSModel)
    if m.model_type === :ms_ar
        return vcat(["mu_r$r" for r in eachindex(m.mu)], ["ar$l" for l in eachindex(m.ar)])
    else
        k, R = size(m.coefs)
        xn = _safe_labels(m.xnames, k, "x")
        return String["r$r:$(xn[j])" for r in 1:R for j in 1:k]
    end
end

StatsAPI.coefnames(m::GMMModel) = String["theta_$i" for i in 1:m.n_params]
StatsAPI.coefnames(m::SMMModel) = String["theta_$i" for i in 1:m.n_params]
StatsAPI.coefnames(r::DIDResult) = String["e=$e" for e in r.event_times]
StatsAPI.coefnames(r::EventStudyLP) = String["h=$e" for e in r.event_times]
StatsAPI.coefnames(r::LPDiDResult) = String["h=$e" for e in r.event_times]
StatsAPI.coefnames(::RDDResult) = ["Conventional", "Robust (bias-corrected)"]
StatsAPI.coefnames(m::DSGEEstimation) = String[string(s) for s in m.param_names]
StatsAPI.coefnames(m::BayesianDSGE) = String[string(s) for s in m.param_names]
function StatsAPI.coefnames(m::DSGEVARPosterior)
    if m.theta_draws !== nothing && !isempty(m.param_names) &&
       size(m.theta_draws, 2) == length(m.param_names)
        return String[string(s) for s in m.param_names]
    end
    k = size(m.B_draws, 3) == m.n ? size(m.B_draws, 2) : size(m.B_draws, 1)
    return _var_coefnames(m.n, m.p, m.varnames, k)
end
StatsAPI.coefnames(m::TVPVARPosterior) = String["beta[$t,$b]" for b in 1:size(m.B_draws, 3) for t in 1:size(m.B_draws, 2)]
StatsAPI.coefnames(m::SVARModel) = String["B0[$(i),$(j)]" for j in 1:size(m.A, 2) for i in 1:size(m.A, 1)]
StatsAPI.coefnames(m::FactorModel) = String["$(_safe_labels(m.varnames, size(m.loadings,1), "var")[i]):f$k" for k in 1:size(m.loadings,2) for i in 1:size(m.loadings,1)]
StatsAPI.coefnames(m::DynamicFactorModel) = String["var_$i:f$k" for k in 1:size(m.loadings,2) for i in 1:size(m.loadings,1)]
StatsAPI.coefnames(m::QuantileFactorModel) = String["$(_safe_labels(m.varnames, size(m.loadings,1), "var")[i]):f$k" for k in 1:size(m.loadings,2) for i in 1:size(m.loadings,1)]
StatsAPI.coefnames(m::LeontiefModel) = String["A[$(m.io.sectors[i]),$(m.io.sectors[j])]" for j in 1:length(m.x) for i in 1:length(m.x)]
StatsAPI.coefnames(m::GhoshModel) = String["B[$(m.io.sectors[i]),$(m.io.sectors[j])]" for j in 1:length(m.x) for i in 1:length(m.x)]
StatsAPI.coefnames(m::NowcastDFM) = String["C[$i,$j]" for j in 1:size(m.C,2) for i in 1:size(m.C,1)]
StatsAPI.coefnames(m::NowcastBVAR) = String["beta_$i" for i in eachindex(m.beta)]
StatsAPI.coefnames(m::NowcastBridge) = String["bridge_$i" for i in eachindex(coef(m))]
StatsAPI.coefnames(m::QuantileFAVAR) = String["qfavar_$i" for i in eachindex(coef(m))]
StatsAPI.coefnames(m::VBQuantileFAVARPosterior) = String["vbqfavar_$i" for i in eachindex(coef(m))]
StatsAPI.coefnames(m::LPModel) = String["h=$(h-1)" for h in eachindex(m.B)]
StatsAPI.coefnames(m::LPIVModel) = String["h=$(h-1)" for h in eachindex(m.B)]
StatsAPI.coefnames(m::SmoothLPModel) = String["theta_$i" for i in eachindex(m.theta)]
StatsAPI.coefnames(m::PropensityLPModel) = String["h=$(h-1)" for h in eachindex(m.B)]

# ─────────────────────────────────────────────────────────────────────────────
# 5. adjr2, deviance / nulldeviance / nullloglikelihood, modelmatrix / response
# ─────────────────────────────────────────────────────────────────────────────

StatsAPI.adjr2(m::RegModel) = m.adj_r2
StatsAPI.adjr2(m::MIDASModel) = m.adj_r2
function StatsAPI.adjr2(m::PanelRegModel{T}) where {T}
    n = nobs(m); dr = max(dof_residual(m), 1)
    return one(T) - (one(T) - r2(m)) * T(n - 1) / T(dr)
end
function StatsAPI.adjr2(m::PenalizedRegModel{T}) where {T}
    n = nobs(m)
    dr = max(T(n - 1) - T(m.df_star), one(T))
    return one(T) - (one(T) - T(r2(m))) * T(n - 1) / dr
end
function StatsAPI.adjr2(m::ARDLModel{T}) where {T}
    y_eff = @view m.y[(end - m.n + 1):end]
    tss = sum((y_eff .- mean(y_eff)) .^ 2)
    r2_val = tss > zero(T) ? one(T) - m.ssr / tss : zero(T)
    return one(T) - (one(T) - r2_val) * T(m.n - 1) / T(max(dof_residual(m), 1))
end
StatsAPI.adjr2(m::NARDLModel) = adjr2(m.ardl)
function StatsAPI.adjr2(m::VARModel{T}) where {T}
    r2s = r2(m)
    Teff = effective_nobs(m)
    dr = max(dof_residual(m), 1)
    return T[one(T) - (one(T) - r) * T(Teff - 1) / T(dr) for r in r2s]
end

# Pseudo R² for discrete-choice / LDV models storing `.pseudo_r2`
for MT in (:LogitModel, :ProbitModel, :OrderedLogitModel, :OrderedProbitModel, :MultinomialLogitModel)
    @eval StatsAPI.r2(m::$MT) = m.pseudo_r2
end

# Deviance & null log-likelihood across LDV / discrete-choice models
for MT in (:LogitModel, :ProbitModel, :MultinomialLogitModel, :PanelLogitModel, :PanelProbitModel)
    @eval begin
        StatsAPI.nullloglikelihood(m::$MT) = m.loglik_null
        StatsAPI.deviance(m::$MT) = -2 * m.loglik
        StatsAPI.nulldeviance(m::$MT) = -2 * m.loglik_null
    end
end

# modelmatrix / response / responsename / weights
for MT in (
    :RegModel, :RobustRegModel, :LogitModel, :ProbitModel,
    :OrderedLogitModel, :OrderedProbitModel, :MultinomialLogitModel,
    :PoissonModel, :NegBinModel, :TobitModel, :TruncRegModel,
    :HeckmanModel, :PenalizedRegModel, :QuantileRegModel,
    :PanelRegModel, :PanelIVModel, :PanelLogitModel, :PanelProbitModel,
    :ARDLModel, :CointRegModel,
)
    @eval StatsAPI.modelmatrix(m::$MT) = m.X
    @eval StatsAPI.response(m::$MT) = m.y
end

for MT in (
    :ARModel, :MAModel, :ARMAModel, :ARIMAModel, :SARIMAModel, :ARFIMAModel,
    :ARCHModel, :GARCHModel, :EGARCHModel, :GJRGARCHModel, :IGARCHModel,
    :APARCHModel, :FIGARCHModel, :FIEGARCHModel, :CGARCHModel, :GARCHMIDASModel,
    :SVModel, :MIDASModel, :ThresholdModel, :STARModel, :MSModel,
)
    @eval StatsAPI.response(m::$MT) = m.y
end

for MT in (:VARModel, :VECMModel, :FAVARModel, :LPModel, :LPIVModel, :SmoothLPModel, :StateLPModel, :PropensityLPModel)
    @eval StatsAPI.response(m::$MT) = m.Y
end

for MT in (
    :RegModel, :RobustRegModel, :LogitModel, :ProbitModel,
    :OrderedLogitModel, :OrderedProbitModel, :MultinomialLogitModel,
    :PoissonModel, :NegBinModel, :TobitModel, :TruncRegModel,
    :HeckmanModel, :PenalizedRegModel,
    :PanelRegModel, :PanelIVModel, :PanelLogitModel, :PanelProbitModel,
)
    @eval StatsAPI.responsename(m::$MT) = m.depvar
end

for MT in (:ARDLModel, :NARDLModel, :PMGModel, :MSModel)
    @eval StatsAPI.responsename(m::$MT) = m.yname
end

StatsAPI.weights(m::RegModel) = m.weights
StatsAPI.weights(m::RobustRegModel) = m.weights
StatsAPI.weights(m::PropensityLPModel) = m.ipw_weights

# ─────────────────────────────────────────────────────────────────────────────
# 6. Universal StatsAPI.fit(ModelType, ...) delegation
# ─────────────────────────────────────────────────────────────────────────────

const _FIT_DELEGATES = (
    (:RegModel, :estimate_reg),
    (:RobustRegModel, :estimate_robust),
    (:LogitModel, :estimate_logit),
    (:ProbitModel, :estimate_probit),
    (:OrderedLogitModel, :estimate_ologit),
    (:OrderedProbitModel, :estimate_oprobit),
    (:MultinomialLogitModel, :estimate_mlogit),
    (:PoissonModel, :estimate_poisson),
    (:NegBinModel, :estimate_negbin),
    (:TobitModel, :estimate_tobit),
    (:TruncRegModel, :estimate_truncreg),
    (:HeckmanModel, :estimate_heckman),
    (:QuantileRegModel, :estimate_qreg),
    (:PenalizedRegModel, :estimate_elastic_net),
    (:PanelRegModel, :estimate_panel_reg),
    (:PanelIVModel, :estimate_panel_iv),
    (:PanelLogitModel, :estimate_panel_logit),
    (:PanelProbitModel, :estimate_panel_probit),
    (:VECMModel, :estimate_vecm),
    (:BVARPosterior, :estimate_bvar),
    (:FAVARModel, :estimate_favar),
    (:TVPVARPosterior, :estimate_tvpvar),
    (:MFVARPosterior, :estimate_mfvar),
    (:PVARModel, :estimate_pvar),
    (:FactorModel, :estimate_factors),
    (:DynamicFactorModel, :estimate_dynamic_factors),
    (:GeneralizedDynamicFactorModel, :estimate_gdfm),
    (:LPModel, :estimate_lp),
    (:LPIVModel, :estimate_lp_iv),
    (:SmoothLPModel, :estimate_smooth_lp),
    (:StateLPModel, :estimate_state_lp),
    (:ARDLModel, :estimate_ardl),
    (:NARDLModel, :estimate_nardl),
    (:PMGModel, :estimate_pmg),
    (:MIDASModel, :estimate_midas),
    (:CointRegModel, :estimate_cointreg),
    (:ARCHModel, :estimate_arch),
    (:GARCHModel, :estimate_garch),
    (:EGARCHModel, :estimate_egarch),
    (:GJRGARCHModel, :estimate_gjr_garch),
    (:IGARCHModel, :estimate_igarch),
    (:APARCHModel, :estimate_aparch),
    (:FIGARCHModel, :estimate_figarch),
    (:FIEGARCHModel, :estimate_fiegarch),
    (:CGARCHModel, :estimate_cgarch),
    (:GARCHMIDASModel, :estimate_garch_midas),
    (:MGARCHModel, :estimate_dcc),
    (:SVModel, :estimate_sv),
    (:ThresholdModel, :estimate_threshold),
    (:STARModel, :estimate_star),
    (:MSModel, :estimate_ms),
    (:SURModel, :estimate_sur),
    (:ThreeSLSModel, :estimate_3sls),
    (:GMMModel, :estimate_gmm),
    (:SMMModel, :estimate_smm),
    (:StateSpaceModel, :estimate_statespace),
)

for (MT, fn) in _FIT_DELEGATES
    @eval StatsAPI.fit(::Type{$MT}, args...; kwargs...) = $fn(args...; kwargs...)
end

# Also allow `fit(VARModel, d::TimeSeriesData, p::Int; kwargs...)` cleanly without
# colliding with existing `fit(::Type{VARModel}, Y::AbstractMatrix, p::Int)`.
StatsAPI.fit(::Type{VARModel}, d::TimeSeriesData, p::Int; kwargs...) = estimate_var(d, p; kwargs...)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Policy Counterfactual Optimality & Modesty Inference (#1120)
# ─────────────────────────────────────────────────────────────────────────────

StatsAPI.isfitted(::Union{OPPResult,ConstrainedOPPResult,ModestyDiagnostic}) = true
StatsAPI.islinear(::Union{OPPResult,ConstrainedOPPResult}) = false
StatsAPI.coef(r::OPPResult) = r.delta
StatsAPI.coef(cr::ConstrainedOPPResult) = cr.result.delta
StatsAPI.coefnames(r::OPPResult) = r.shock_labels
StatsAPI.coefnames(cr::ConstrainedOPPResult) = cr.result.shock_labels

function StatsAPI.vcov(r::OPPResult)
    w = _opp_wald(r)
    w.Sigma === nothing && throw(ArgumentError(
        "vcov(::OPPResult) requires simulation draws from estimate_opp(...); point-only opp(...) carries no covariance matrix"))
    return w.Sigma
end
StatsAPI.vcov(cr::ConstrainedOPPResult) = StatsAPI.vcov(cr.result)

function StatsAPI.stderror(r::OPPResult{T}) where {T<:AbstractFloat}
    S = StatsAPI.vcov(r)
    return T[sqrt(max(zero(T), S[i, i])) for i in axes(S, 1)]
end
StatsAPI.stderror(cr::ConstrainedOPPResult) = StatsAPI.stderror(cr.result)

StatsAPI.dof(r::OPPResult) = r.wald_df
StatsAPI.dof(cr::ConstrainedOPPResult) = cr.result.wald_df

StatsAPI.pvalue(md::ModestyDiagnostic) = md.mahalanobis_pvalue
StatsAPI.dof(md::ModestyDiagnostic) = md.mahalanobis_df

# ─────────────────────────────────────────────────────────────────────────────
# 7. HypothesisTest StatsAPI Completeness (pvalue / nobs / dof)
# ─────────────────────────────────────────────────────────────────────────────

for TT in (
    :GrangerCausalityResult, :LRTestResult, :LMTestResult,
    :PanelTestResult, :PVARTestResult, :RegDiagnosticResult,
    :VECMRestrictionTest, :IdentifiabilityTestResult,
)
    @eval StatsAPI.pvalue(r::$TT) = r.pvalue
end
StatsAPI.pvalue(r::WildClusterBootstrap) = r.p_value

for TT in (:NormalityTestResult, :MCARTestResult)
    @eval StatsAPI.nobs(r::$TT) = r.n_obs
end
for TT in (:RegDiagnosticResult, :DispersionTest, :ARDLBoundsTest, :StabilityResult)
    @eval StatsAPI.nobs(r::$TT) = r.n
end
for TT in (:ClarkWestResult, :DMTestResult, :ForecastEncompassingResult, :MincerZarnowitzResult)
    @eval StatsAPI.nobs(r::$TT) = r.T_obs
end

for TT in (
    :NormalityTestResult, :PanelTestResult, :PVARTestResult,
    :RegDiagnosticResult, :VECMRestrictionTest, :MCARTestResult,
    :BrantTestResult, :HausmanIIAResult, :HansenJTestResult,
    :PretrendTestResult, :NARDLSymmetryTest, :CorTestResult,
)
    @eval StatsAPI.dof(r::$TT) = r.df
end
StatsAPI.dof(r::AndersonRubinTest) = r.df1
StatsAPI.dof(r::StabilityResult) = r.k
StatsAPI.dof(r::EngleGrangerResult) = r.k
StatsAPI.dof(r::PhillipsOuliarisResult) = r.k
StatsAPI.dof(r::ParkAddedResult) = r.q_add
StatsAPI.dof(r::HansenInstabilityResult) = r.nparam
