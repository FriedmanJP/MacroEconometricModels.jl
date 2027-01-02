# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel VAR types for MacroEconometricModels.jl — PVARModel, PVARStability, PVARTestResult.
"""

# =============================================================================
# PVARModel
# =============================================================================

"""
    PVARModel{T} <: StatsAPI.RegressionModel

Panel VAR model estimated via GMM or FE-OLS.

Stores coefficient matrices, robust standard errors, GMM internals for specification
tests, and panel descriptors. GMM internals (instruments, weighting matrix, residuals)
are retained to support Hansen J-test, bootstrap, and Andrews-Lu MMSC without
re-estimation.

# Fields
- `Phi::Matrix{T}` — m × K coefficient matrix (rows = equations, K = m*p + n_predet + n_exog [+ 1])
- `Sigma::Matrix{T}` — m × m residual covariance (from level residuals)
- `se::Matrix{T}` — same shape as Phi (robust SEs, Windmeijer-corrected for 2-step)
- `pvalues::Matrix{T}` — same shape as Phi
- `m::Int` — number of endogenous variables
- `p::Int` — number of lags
- `n_predet::Int` — number of predetermined variables
- `n_exog::Int` — number of strictly exogenous variables
- `varnames::Vector{String}` — endogenous variable names
- `predet_names::Vector{String}` — predetermined variable names
- `exog_names::Vector{String}` — exogenous variable names
- `method::Symbol` — :fd_gmm, :system_gmm, :fe_ols
- `transformation::Symbol` — :fd, :fod, :demean
- `steps::Symbol` — `:one_step`, `:two_step`, `:m_step`
- `system_constant::Bool` — whether level equation includes a constant
- `min_lag_endo::Int` — minimum instrument lag for endogenous variables
- `max_lag_endo::Int` — maximum instrument lag
- `collapse::Bool` — whether instruments were collapsed
- `pca_instruments::Bool` — whether PCA reduction was applied to instruments
- `pca_max_components::Int` — max PCA components (0 = auto)
- `n_groups::Int` — number of panel groups
- `n_periods::Int` — number of time periods (max)
- `n_obs::Int` — total effective observations
- `obs_per_group::NamedTuple{(:min,:avg,:max), Tuple{Int,Float64,Int}}`
- `instruments::Vector{Matrix{T}}` — per-group instrument matrices
- `residuals_transformed::Vector{Matrix{T}}` — per-group transformed residuals
- `weighting_matrix::Matrix{T}` — final weighting matrix W
- `n_instruments::Int` — number of moment conditions
- `data::PanelData{T}` — original panel data
- `coef_vcov::Vector{Matrix{T}}` — full per-equation `K × K` GMM/FE coefficient covariance matrices
- `weighting_matrices::Vector{Matrix{T}}=Matrix{T}[]` — per-equation GMM weighting matrices (`m` entries for GMM, empty for FE-OLS; also a constructor keyword)
- `boot_irf::Union{Nothing,Array{T,3}}=nothing` — optional cached bootstrap IRF point estimates (also a constructor keyword)
- `boot_lower::Union{Nothing,Array{T,3}}=nothing` — optional cached bootstrap IRF lower confidence bounds (also a constructor keyword)
- `boot_upper::Union{Nothing,Array{T,3}}=nothing` — optional cached bootstrap IRF upper confidence bounds (also a constructor keyword)
- `boot_draws::Union{Nothing,Array{T,4}}=nothing` — optional cached bootstrap IRF draws (also a constructor keyword)
- `dates::Union{Nothing,Vector{String}}=nothing` — optional date labels (also a constructor keyword)
- `active_groups::Vector{Int}` — 1-based group indices in `data` corresponding to the surviving groups retained during estimation (length == `n_groups`)
- `manifest::Union{ReproManifest,Nothing}=nothing` — optional reproducibility manifest (also a constructor keyword)

# References
- Holtz-Eakin, Newey & Rosen (1988), Econometrica 56(6), 1371-1395.
- Arellano & Bond (1991), Review of Economic Studies 58(2), 277-297.
- Blundell & Bond (1998), Journal of Econometrics 87(1), 115-143.
"""
struct PVARModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    # Coefficient matrices
    Phi::Matrix{T}              # m × K
    Sigma::Matrix{T}            # m × m residual covariance
    se::Matrix{T}               # same shape as Phi
    pvalues::Matrix{T}          # same shape as Phi

    # Model specification
    m::Int                      # number of endogenous variables
    p::Int                      # number of lags
    n_predet::Int               # number of predetermined variables
    n_exog::Int                 # number of strictly exogenous variables
    varnames::Vector{String}
    predet_names::Vector{String}
    exog_names::Vector{String}

    # Estimation details
    method::Symbol              # :fd_gmm, :system_gmm, :fe_ols
    transformation::Symbol      # :fd, :fod, :demean
    steps::Symbol               # :one_step, :two_step, :m_step
    system_constant::Bool
    min_lag_endo::Int
    max_lag_endo::Int
    collapse::Bool
    pca_instruments::Bool
    pca_max_components::Int

    # Panel descriptors
    n_groups::Int
    n_periods::Int
    n_obs::Int
    obs_per_group::NamedTuple{(:min,:avg,:max), Tuple{Int,Float64,Int}}

    # GMM internals
    instruments::Vector{Matrix{T}}
    residuals_transformed::Vector{Matrix{T}}
    weighting_matrix::Matrix{T}
    n_instruments::Int

    # Original data
    data::PanelData{T}

    # Full per-equation GMM/FE coefficient covariance (K×K each); empty ⇒ diagonal fallback
    coef_vcov::Vector{Matrix{T}}
    # Per-equation GMM weighting matrices (m entries for GMM, empty for FE-OLS / legacy)
    weighting_matrices::Vector{Matrix{T}}
    # Bootstrap IRF bands (populated by `pvar_bootstrap_irf`; `nothing` otherwise)
    boot_irf::Union{Nothing,Array{T,3}}
    boot_lower::Union{Nothing,Array{T,3}}
    boot_upper::Union{Nothing,Array{T,3}}
    boot_draws::Union{Nothing,Array{T,4}}
    dates::Union{Nothing,Vector{String}}
    active_groups::Vector{Int}
    manifest::Union{ReproManifest,Nothing}
end

PVARModel{T}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
             exog_names, method, transformation, steps, system_constant, min_lag_endo,
             max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
             n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
             weighting_matrix, n_instruments, data, coef_vcov;
             weighting_matrices::Vector{Matrix{T}}=Matrix{T}[],
             boot_irf=nothing, boot_lower=nothing, boot_upper=nothing, boot_draws=nothing,
             dates=nothing, active_groups::Vector{Int}=collect(1:n_groups),
             manifest=nothing) where {T<:AbstractFloat} =
    PVARModel{T}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
                 exog_names, method, transformation, steps, system_constant, min_lag_endo,
                 max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
                 n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
                 weighting_matrix, n_instruments, data, coef_vcov, weighting_matrices,
                 boot_irf, boot_lower, boot_upper, boot_draws, dates, active_groups, manifest)

PVARModel(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
          exog_names, method, transformation, steps, system_constant, min_lag_endo,
          max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
          n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
          weighting_matrix, n_instruments, data, coef_vcov; kwargs...) =
    PVARModel{eltype(Phi)}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
                           exog_names, method, transformation, steps, system_constant, min_lag_endo,
                           max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
                           n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
                           weighting_matrix, n_instruments, data, coef_vcov; kwargs...)

PVARModel{T}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
             exog_names, method, transformation, steps, system_constant, min_lag_endo,
             max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
             n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
             weighting_matrix, n_instruments, data, coef_vcov, weighting_matrices,
             boot_irf, boot_lower, boot_upper, boot_draws, dates,
             manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    PVARModel{T}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
                 exog_names, method, transformation, steps, system_constant, min_lag_endo,
                 max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
                 n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
                 weighting_matrix, n_instruments, data, coef_vcov, weighting_matrices,
                 boot_irf, boot_lower, boot_upper, boot_draws, dates, collect(1:n_groups), manifest)

PVARModel(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
          exog_names, method, transformation, steps, system_constant, min_lag_endo,
          max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
          n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
          weighting_matrix, n_instruments, data, coef_vcov, weighting_matrices,
          boot_irf, boot_lower, boot_upper, boot_draws, dates,
          manifest::Union{ReproManifest,Nothing}) =
    PVARModel{eltype(Phi)}(Phi, Sigma, se, pvalues, m, p, n_predet, n_exog, varnames, predet_names,
                           exog_names, method, transformation, steps, system_constant, min_lag_endo,
                           max_lag_endo, collapse, pca_instruments, pca_max_components, n_groups,
                           n_periods, n_obs, obs_per_group, instruments, residuals_transformed,
                           weighting_matrix, n_instruments, data, coef_vcov, weighting_matrices,
                           boot_irf, boot_lower, boot_upper, boot_draws, dates, manifest)

# StatsAPI interface
StatsAPI.coef(m::PVARModel) = vec(m.Phi)
# Full block-diagonal coefficient covariance (per-equation K×K blocks stacked); falls back
# to the diagonal SE² when coef_vcov is empty (legacy/edge constructions).
StatsAPI.vcov(m::PVARModel) =
    isempty(m.coef_vcov) ? Diagonal(vec(m.se) .^ 2) : cat(m.coef_vcov...; dims=(1, 2))
StatsAPI.nobs(m::PVARModel) = m.n_obs
StatsAPI.dof(m::PVARModel) = m.m * size(m.Phi, 2)
StatsAPI.stderror(m::PVARModel) = vec(m.se)

"""Confidence intervals for PVARModel coefficients (normal distribution, default 68%)."""
function StatsAPI.confint(m::PVARModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    crit = T(_conf_z(lv))
    b = vec(m.Phi)
    s = vec(m.se)
    return hcat(b .- crit .* s, b .+ crit .* s)
end

# =============================================================================
# PVARStability
# =============================================================================

"""
    PVARStability{T} <: Any

Eigenvalue stability analysis for a PVARModel.

# Fields
- `eigenvalues::Vector{Complex{T}}` — eigenvalues of companion matrix
- `moduli::Vector{T}` — moduli |λ|
- `is_stable::Bool` — true if all |λ| < 1
"""
struct PVARStability{T<:AbstractFloat}
    eigenvalues::Vector{Complex{T}}
    moduli::Vector{T}
    is_stable::Bool
end

# =============================================================================
# PVARTestResult
# =============================================================================

"""
    PVARTestResult{T} <: StatsAPI.HypothesisTest

Specification test result for Panel VAR (Hansen J-test, etc.).

# Fields
- `test_name::String` — e.g. "Hansen J-test"
- `statistic::T` — test statistic value
- `pvalue::T` — p-value
- `df::Int` — degrees of freedom
- `n_instruments::Int` — moment conditions entering the statistic, counted over the whole
  system (`m·q` for `m` equations sharing a `q`-column instrument matrix)
- `n_params::Int` — estimated parameters, likewise system-wide (`m·K`), so that
  `df == n_instruments − n_params`
"""
struct PVARTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    test_name::String
    statistic::T
    pvalue::T
    df::Int
    n_instruments::Int
    n_params::Int
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, model::PVARModel{T}) where {T}
    K = size(model.Phi, 2)
    method_str = model.method == :fd_gmm ? "FD-GMM" :
                 model.method == :system_gmm ? "System GMM" : "FE-OLS"
    trans_str = model.transformation == :fd ? "First-Difference" :
                model.transformation == :fod ? "Forward Orthogonal Deviations" : "Within Demeaning"
    steps_str = model.method == :fe_ols ? "—" : string(model.steps)

    left_spec = Pair[
        "Method"              => method_str,
        "Transformation"      => trans_str,
        "Steps"               => steps_str,
        "Endogenous vars"     => join(model.varnames, ", "),
        "Lags"                => model.p,
    ]
    sample_span = if model.dates !== nothing && length(model.dates) >= model.n_periods && model.n_periods > model.p
        "$(model.dates[model.p + 1]) – $(model.dates[model.n_periods])"
    else
        model.n_periods > model.p ? "$(model.p + 1) – $(model.n_periods)" : "1 – $(model.n_periods)"
    end
    right_spec = Pair[
        "Sample (adjusted)"     => sample_span,
        "Groups"                => model.n_groups,
        "Obs/group"             => "$(model.obs_per_group.min)/$(_fmt(model.obs_per_group.avg; digits=1))/$(model.obs_per_group.max)",
        "Included observations" => model.n_obs,
        "Parameters"            => model.m * K,
    ]
    banner = nothing
    if model.method != :fe_ols
        inst_str = "$(model.n_instruments) (groups: $(model.n_groups))"
        push!(right_spec, "Instruments" => inst_str)
        if model.n_instruments > model.n_groups
            banner = "Warning: Instrument count ($(model.n_instruments)) exceeds panel groups ($(model.n_groups)); consider collapsing instruments."
        end
    end

    _estimation_header(io, "Panel VAR($(model.p)) — $method_str", left_spec, right_spec;
                       banner_warning=banner)

    # Coefficient table per equation
    regressor_names = String[]
    for l in 1:model.p
        for v in model.varnames
            push!(regressor_names, "L$l.$v")
        end
    end
    for v in model.predet_names; push!(regressor_names, v); end
    for v in model.exog_names; push!(regressor_names, v); end
    if model.system_constant && K > model.m * model.p + model.n_predet + model.n_exog
        push!(regressor_names, _INTERCEPT_LABEL)
    end
    # Pad if needed
    while length(regressor_names) < K
        push!(regressor_names, "x$(length(regressor_names)+1)")
    end

    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(model)))
    for eq in 1:model.m
        coef_vals = T.(model.Phi[eq, :])
        se_vals = T.(model.se[eq, :])
        _coef_table(io, "Equation: $(model.varnames[eq])", regressor_names, coef_vals, se_vals;
                    dist=:z, level=lv)
    end
    _sig_legend(io)
    _manifest_footer(io, model.manifest)
end

function Base.show(io::IO, s::PVARStability{T}) where {T}
    n = length(s.moduli)
    data = Matrix{Any}(undef, n, 3)
    for i in 1:n
        data[i, 1] = i
        data[i, 2] = _fmt(s.moduli[i])
        data[i, 3] = s.moduli[i] < 1 ? "Inside" : "Outside"
    end
    stable_str = s.is_stable ? "STABLE" : "UNSTABLE"
    _pretty_table(io, data;
        title = "PVAR Stability ($stable_str)",
        column_labels = ["#", "|λ|", "Unit Circle"],
        alignment = [:r, :r, :l],
    )
    max_mod = isempty(s.moduli) ? zero(T) : maximum(s.moduli)
    summary_data = Any[
        "Maximum modulus"  _fmt(max_mod);
        "Stable"           _yesno(s.is_stable);
    ]
    _pretty_table(io, summary_data;
        title = "Summary",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, t::PVARTestResult{T}) where {T}
    is_hansen = occursin("Hansen", t.test_name)
    _hypothesis_test_table(io, t.test_name;
        h0 = (is_hansen ? "All overidentifying moment conditions are valid" : "Null hypothesis holds"),
        h1 = (is_hansen ? "Some moment conditions are invalid" : "Null hypothesis violated"),
        spec_rows = Pair{String,Any}[
            "Instruments (system)" => t.n_instruments,
            "Parameters (system)" => t.n_params,
        ],
        statistic = t.statistic,
        stat_label = "Test Statistic",
        dist_label = "χ²($(t.df))",
        pvalue = t.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => t.df,
        ],
        reject_direction = :greater,
    )
end
