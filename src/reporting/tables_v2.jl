# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Tables.jl v2.0.0 Universal Integration (INFRA-03 / #1010)
# =============================================================================
# First-class Tables.jl source protocol (istable, columnaccess, rowaccess,
# O(1) schema where fixed, columns, rows) across:
#   1. All 6 data containers: TimeSeriesData, PanelData, CrossSectionData,
#      IOData, DataSummary, DataDiagnostic.
#   2. All long_table-backed array & forecast results: ImpulseResponse, FEVD,
#      HistoricalDecomposition, AbstractForecastResult, NowcastForecast, etc.
#   3. All remaining major estimator, filter, spectral, test, and DSGE/HA
#      result types.

@inline function _df_to_nt(df::DataFrame)
    cols = names(df)
    return NamedTuple{Tuple(Symbol.(cols))}(Tuple(df[!, c] for c in cols))
end

@inline function _diag_se(V, k::Int)
    if V isa AbstractMatrix && size(V, 1) >= k && size(V, 2) >= k
        return Float64[sqrt(max(Float64(V[i, i]), 0.0)) for i in 1:k]
    end
    return fill(NaN, k)
end

@inline function _unique_col_syms(raw_names::AbstractVector{<:AbstractString})
    seen = Dict{Symbol,Int}()
    out = Vector{Symbol}(undef, length(raw_names))
    for (i, nm) in enumerate(raw_names)
        base = isempty(nm) ? Symbol("x$i") : Symbol(nm)
        cnt = get(seen, base, 0)
        if cnt == 0
            seen[base] = 1
            out[i] = base
        else
            seen[base] = cnt + 1
            out[i] = Symbol(base, "_", cnt + 1)
        end
    end
    return out
end

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Containers (O(1) Tables.schema + columnaccess + rowaccess)
# ─────────────────────────────────────────────────────────────────────────────

# --- TimeSeriesData ---

Tables.istable(::Type{<:TimeSeriesData}) = true
Tables.columnaccess(::Type{<:TimeSeriesData}) = true
Tables.rowaccess(::Type{<:TimeSeriesData}) = true

function _ts_table_names(d::TimeSeriesData)
    vsyms = _unique_col_syms(d.varnames)
    if isempty(d.dates) && _ts_dates(d) === nothing
        return Tuple(vsyms), false
    end
    date_sym = (:date in vsyms) ? :_date : :date
    return (date_sym, vsyms...), true
end

function Tables.schema(d::TimeSeriesData{T}) where {T}
    nms, has_dt = _ts_table_names(d)
    if has_dt
        dt_type = !isempty(d.dates) ? eltype(d.dates) : String
        types = (dt_type, ntuple(_ -> T, d.n_vars)...)
    else
        types = ntuple(_ -> T, d.n_vars)
    end
    return Tables.Schema(nms, types)
end

function Tables.columns(d::TimeSeriesData{T}) where {T}
    nms, has_dt = _ts_table_names(d)
    if has_dt
        dt_col = !isempty(d.dates) ? copy(d.dates) : (_ts_dates(d)::Vector{String})
        cols = (dt_col, ntuple(j -> d.data[:, j], d.n_vars)...)
    else
        cols = ntuple(j -> d.data[:, j], d.n_vars)
    end
    return NamedTuple{nms}(cols)
end

Tables.rows(d::TimeSeriesData) = Tables.rows(Tables.columns(d))

# --- CrossSectionData ---

Tables.istable(::Type{<:CrossSectionData}) = true
Tables.columnaccess(::Type{<:CrossSectionData}) = true
Tables.rowaccess(::Type{<:CrossSectionData}) = true

function _cs_table_meta(d::CrossSectionData)
    vsyms = _unique_col_syms(d.varnames)
    has_labels = !isempty(d.obs_labels)
    has_weights = d.weights !== nothing
    if !has_labels && !has_weights
        return Tuple(vsyms), false, false
    end
    used = Set(vsyms)
    out = Symbol[]
    if has_labels
        lsym = (:obs_label in used) ? :_obs_label : :obs_label
        push!(used, lsym)
        push!(out, lsym)
    end
    if has_weights
        wsym = (:weight in used) ? :_weight : :weight
        push!(used, wsym)
        push!(out, wsym)
    end
    append!(out, vsyms)
    return Tuple(out), has_labels, has_weights
end

function Tables.schema(d::CrossSectionData{T}) where {T}
    nms, has_labels, has_weights = _cs_table_meta(d)
    vtypes = ntuple(_ -> T, d.n_vars)
    if has_labels && has_weights
        return Tables.Schema(nms, (String, T, vtypes...))
    elseif has_labels
        return Tables.Schema(nms, (String, vtypes...))
    elseif has_weights
        return Tables.Schema(nms, (T, vtypes...))
    else
        return Tables.Schema(nms, vtypes)
    end
end

function Tables.columns(d::CrossSectionData{T}) where {T}
    nms, has_labels, has_weights = _cs_table_meta(d)
    vcols = ntuple(j -> d.data[:, j], d.n_vars)
    if has_labels && has_weights
        return NamedTuple{nms}((copy(d.obs_labels), copy(d.weights), vcols...))
    elseif has_labels
        return NamedTuple{nms}((copy(d.obs_labels), vcols...))
    elseif has_weights
        return NamedTuple{nms}((copy(d.weights), vcols...))
    else
        return NamedTuple{nms}(vcols)
    end
end

Tables.rows(d::CrossSectionData) = Tables.rows(Tables.columns(d))

# --- PanelData ---

Tables.istable(::Type{<:PanelData}) = true
Tables.columnaccess(::Type{<:PanelData}) = true
Tables.rowaccess(::Type{<:PanelData}) = true

function _panel_table_meta(d::PanelData)
    vsyms = _unique_col_syms(d.varnames)
    used = Set(vsyms)
    gsym = (:group in used) ? :_group : :group
    push!(used, gsym)
    tsym = (:time in used) ? :_time : :time
    push!(used, tsym)
    has_cohort = d.cohort_id !== nothing
    if has_cohort
        csym = (:cohort in used) ? :_cohort : :cohort
        return (gsym, tsym, csym, vsyms...), true
    else
        return (gsym, tsym, vsyms...), false
    end
end

function Tables.schema(d::PanelData{T}) where {T}
    nms, has_cohort = _panel_table_meta(d)
    time_type = d.time_labels === nothing ? Int : eltype(d.time_labels)
    if has_cohort
        types = (String, time_type, Int, ntuple(_ -> T, d.n_vars)...)
    else
        types = (String, time_type, ntuple(_ -> T, d.n_vars)...)
    end
    return Tables.Schema(nms, types)
end

function Tables.columns(d::PanelData{T}) where {T}
    nms, has_cohort = _panel_table_meta(d)
    gcol = String[1 <= g <= length(d.group_names) ? d.group_names[g] : string(g)
                  for g in d.group_id]
    tcol = d.time_labels === nothing ? copy(d.time_id) : copy(d.time_labels)
    vcols = ntuple(j -> d.data[:, j], d.n_vars)
    if has_cohort
        cols = (gcol, tcol, copy(d.cohort_id), vcols...)
    else
        cols = (gcol, tcol, vcols...)
    end
    return NamedTuple{nms}(cols)
end

Tables.rows(d::PanelData) = Tables.rows(Tables.columns(d))

# --- IOData ---

Tables.istable(::Type{<:IOData}) = true
Tables.columnaccess(::Type{<:IOData}) = true
Tables.rowaccess(::Type{<:IOData}) = true

function Tables.schema(::IOData{T}) where {T}
    return Tables.Schema(
        (:sector, :intermediate_sales, :final_demand,
         :intermediate_purchases, :value_added, :gross_output),
        (String, T, T, T, T, T),
    )
end

function Tables.columns(d::IOData{T}) where {T}
    return (
        sector=copy(d.sectors),
        intermediate_sales=Vector{T}(vec(sum(d.Z; dims=2))),
        final_demand=Vector{T}(vec(sum(d.Y; dims=2))),
        intermediate_purchases=Vector{T}(vec(sum(d.Z; dims=1))),
        value_added=Vector{T}(vec(sum(d.va; dims=1))),
        gross_output=copy(d.x),
    )
end

Tables.rows(d::IOData) = Tables.rows(Tables.columns(d))

# --- DataSummary ---

const _DATA_SUMMARY_SCHEMA = Tables.Schema(
    (:variable, :n, :mean, :std, :min, :p25, :median, :p75, :max, :skewness, :kurtosis),
    (String, Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64),
)

Tables.istable(::Type{DataSummary}) = true
Tables.columnaccess(::Type{DataSummary}) = true
Tables.rowaccess(::Type{DataSummary}) = true
Tables.schema(::DataSummary) = _DATA_SUMMARY_SCHEMA
function Tables.columns(s::DataSummary)
    return (
        variable=copy(s.varnames),
        n=copy(s.n),
        mean=copy(s.mean),
        std=copy(s.std),
        min=copy(s.min),
        p25=copy(s.p25),
        median=copy(s.median),
        p75=copy(s.p75),
        max=copy(s.max),
        skewness=copy(s.skewness),
        kurtosis=copy(s.kurtosis),
    )
end
Tables.rows(s::DataSummary) = Tables.rows(Tables.columns(s))

# --- DataDiagnostic ---

const _DATA_DIAGNOSTIC_SCHEMA = Tables.Schema(
    (:variable, :n_nan, :n_inf, :is_constant, :is_short, :is_clean),
    (String, Int, Int, Bool, Bool, Bool),
)

Tables.istable(::Type{DataDiagnostic}) = true
Tables.columnaccess(::Type{DataDiagnostic}) = true
Tables.rowaccess(::Type{DataDiagnostic}) = true
Tables.schema(::DataDiagnostic) = _DATA_DIAGNOSTIC_SCHEMA
function Tables.columns(d::DataDiagnostic)
    n = length(d.varnames)
    return (
        variable=copy(d.varnames),
        n_nan=copy(d.n_nan),
        n_inf=copy(d.n_inf),
        is_constant=copy(d.is_constant),
        is_short=fill(d.is_short, n),
        is_clean=fill(d.is_clean, n),
    )
end
Tables.rows(d::DataDiagnostic) = Tables.rows(Tables.columns(d))

# ─────────────────────────────────────────────────────────────────────────────
# 2. Array & Forecast Results (long_table-backed direct Tables.jl source)
# ─────────────────────────────────────────────────────────────────────────────

function _coef_nt(nf::NowcastForecast)
    v = nf.values
    fc_dts = forecast_dates(nf)
    if v isa AbstractVector
        H = length(v)
        vname = (nf.varnames !== nothing && nf.target_var !== nothing &&
                 1 <= nf.target_var <= length(nf.varnames)) ?
            nf.varnames[nf.target_var] : "target"
        if fc_dts !== nothing && length(fc_dts) == H
            return (horizon=collect(1:H), date=copy(fc_dts), variable=fill(vname, H), value=Float64.(collect(v)))
        end
        return (horizon=collect(1:H), variable=fill(vname, H), value=Float64.(collect(v)))
    else
        H, nv = size(v)
        has_dt = fc_dts !== nothing && length(fc_dts) == H
        vns = (nf.varnames !== nothing && length(nf.varnames) == nv) ?
            nf.varnames : ["y$i" for i in 1:nv]
        horizon = Int[]
        date = String[]
        variable = String[]
        value = Float64[]
        for h in 1:H, j in 1:nv
            push!(horizon, h)
            has_dt && push!(date, fc_dts[h])
            push!(variable, vns[j])
            push!(value, Float64(v[h, j]))
        end
        return has_dt ? (horizon=horizon, date=date, variable=variable, value=value) :
                        (horizon=horizon, variable=variable, value=value)
    end
end

long_table(nf::NowcastForecast) = DataFrame(_coef_nt(nf))
long_table(pf::PolicyForecast) = DataFrame(_coef_nt(pf))

const _LONG_TABLE_DIRECT_TYPES = (
    ImpulseResponse, BayesianImpulseResponse, FEVD, BayesianFEVD,
    LPImpulseResponse, LPFEVD, HistoricalDecomposition,
    BayesianHistoricalDecomposition, AbstractForecastResult,
)

for LT in _LONG_TABLE_DIRECT_TYPES
    @eval Tables.istable(::Type{<:$LT}) = true
    @eval Tables.columnaccess(::Type{<:$LT}) = true
    @eval Tables.rowaccess(::Type{<:$LT}) = true
    @eval Tables.columns(x::$LT) = _df_to_nt(long_table(x))
    @eval Tables.rows(x::$LT) = Tables.rows(Tables.columns(x))
    @eval Tables.schema(x::$LT) = Tables.schema(Tables.columns(x))
end

# ─────────────────────────────────────────────────────────────────────────────
# 3. Remaining Regression, Cointegration, ARDL, MIDAS, PMG Estimators
# ─────────────────────────────────────────────────────────────────────────────

function _coef_nt(m::RobustRegModel; level::Real=default_ci_level(m))
    k = length(m.beta)
    dof_r = max(length(m.y) - k, 1)
    return _coef_nt_simple(_safe_labels(m.varnames, k, "x"), m.beta,
                           _diag_se(m.vcov_mat, k), :t, dof_r; level=level)
end

function _coef_nt(m::HeckmanModel; level::Real=default_ci_level(m))
    k_o = length(m.beta)
    k_s = length(m.gamma)
    onames = _safe_labels(m.outcome_names, k_o, "x")
    snames = _safe_labels(m.select_names, k_s, "z")
    names = vcat(onames, snames, ["rho", "sigma", "lambda"])
    est = vcat(Float64.(m.beta), Float64.(m.gamma),
               Float64[m.rho, m.sigma, m.lambda])
    se = vcat(_diag_se(m.vcov_beta, k_o), _diag_se(m.vcov_gamma, k_s),
              Float64[m.rho_se, m.sigma_se, m.lambda_se])
    block = vcat(fill("outcome", k_o), fill("selection", k_s), fill("auxiliary", 3))
    base = _coef_nt_simple(names, est, se, :z, 0; level=level)
    return merge((block=block,), base)
end

function _coef_nt(m::TobitModel; level::Real=default_ci_level(m))
    k = length(m.beta)
    names = vcat(_safe_labels(m.varnames, k, "x"), ["sigma"])
    est = vcat(Float64.(m.beta), [Float64(m.sigma)])
    se = vcat(_diag_se(m.vcov_mat, k), [Float64(m.sigma_se)])
    block = vcat(fill("coef", k), ["scale"])
    base = _coef_nt_simple(names, est, se, :z, 0; level=level)
    return merge((block=block,), base)
end

function _coef_nt(m::TruncRegModel; level::Real=default_ci_level(m))
    k = length(m.beta)
    names = vcat(_safe_labels(m.varnames, k, "x"), ["sigma"])
    est = vcat(Float64.(m.beta), [Float64(m.sigma)])
    se = vcat(_diag_se(m.vcov_mat, k), [Float64(m.sigma_se)])
    block = vcat(fill("coef", k), ["scale"])
    base = _coef_nt_simple(names, est, se, :z, 0; level=level)
    return merge((block=block,), base)
end

function _coef_nt(m::PenalizedRegModel)
    k = length(m.beta)
    vns = _safe_labels(m.varnames, k, "x")
    names = vcat(["(Intercept)"], vns)
    est = vcat([Float64(m.beta0)], Float64.(m.beta))
    act = vcat([true], Bool[i in m.active_set for i in 1:k])
    return (
        term=names,
        estimate=est,
        active=act,
        lambda=fill(Float64(m.lambda), length(names)),
        alpha=fill(Float64(m.alpha), length(names)),
    )
end

function _coef_nt(m::PMGModel; level::Real=default_ci_level(m))
    k_lr = length(m.theta)
    k_sr = length(m.sr)
    lr_names = _safe_labels(m.xnames, k_lr, "x")
    sr_names = _safe_labels(m.srnames, k_sr, "sr")
    names = vcat(lr_names, ["phi"], sr_names)
    est = vcat(Float64.(m.theta), [Float64(m.phi)], Float64.(m.sr))
    se = vcat(Float64.(m.theta_se), [Float64(m.phi_se)], Float64.(m.sr_se))
    block = vcat(fill("long_run", k_lr), ["ec"], fill("short_run", k_sr))
    base = _coef_nt_simple(names, est, se, :z, 0; level=level)
    return merge((block=block,), base)
end

function _coef_nt(m::PanelCointRegModel; level::Real=default_ci_level(m))
    k = length(m.coef)
    return _coef_nt_simple(_safe_labels(m.varnames, k, "x"), m.coef, m.se, :z, 0; level=level)
end

function _coef_nt(m::CointRegModel; level::Real=default_ci_level(m))
    k = length(m.coef)
    return _coef_nt_simple(_safe_labels(m.varnames, k, "x"), m.coef,
                           _diag_se(m.vcov, k), :z, 0; level=level)
end

function _coef_nt(m::ARDLModel; level::Real=default_ci_level(m))
    k = length(m.coef)
    dof_r = max(m.n - k, 1)
    return _coef_nt_simple(_safe_labels(m.coefnames, k, "x"), m.coef,
                           _diag_se(m.vcov, k), :t, dof_r; level=level)
end

_coef_nt(m::NARDLModel; level::Real=default_ci_level(m)) = _coef_nt(m.ardl; level=level)

function _coef_nt(m::MIDASModel; level::Real=default_ci_level(m))
    k = length(m.beta)
    dof_r = max(length(m.y) - k, 1)
    return _coef_nt_simple(_safe_labels(m.varnames, k, "x"), m.beta,
                           _diag_se(m.vcov_mat, k), :t, dof_r; level=level)
end

# ─────────────────────────────────────────────────────────────────────────────
# 4. Time Series (ARIMA, Volatility, Nonlinear) Models
# ─────────────────────────────────────────────────────────────────────────────

function _coef_nt(m::ARModel)
    names = vcat(["const"], ["ar$i" for i in 1:m.p], ["sigma2"])
    est = vcat([Float64(m.c)], Float64.(m.phi), [Float64(m.sigma2)])
    return (term=names, estimate=est)
end

function _coef_nt(m::MAModel)
    names = vcat(["const"], ["ma$i" for i in 1:m.q], ["sigma2"])
    est = vcat([Float64(m.c)], Float64.(m.theta), [Float64(m.sigma2)])
    return (term=names, estimate=est)
end

function _coef_nt(m::ARMAModel)
    names = vcat(["const"], ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q], ["sigma2"])
    est = vcat([Float64(m.c)], Float64.(m.phi), Float64.(m.theta), [Float64(m.sigma2)])
    return (term=names, estimate=est)
end

function _coef_nt(m::ARIMAModel)
    names = vcat(["const"], ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q], ["sigma2"])
    est = vcat([Float64(m.c)], Float64.(m.phi), Float64.(m.theta), [Float64(m.sigma2)])
    return (term=names, estimate=est)
end

function _coef_nt(m::SARIMAModel)
    names = vcat(["const"],
                 ["ar$i" for i in 1:m.p],
                 ["ma$i" for i in 1:m.q],
                 ["sar$i" for i in 1:m.P],
                 ["sma$i" for i in 1:m.Q],
                 ["sigma2"])
    est = vcat([Float64(m.c)], Float64.(m.phi), Float64.(m.theta),
               Float64.(m.Phi), Float64.(m.Theta), [Float64(m.sigma2)])
    return (term=names, estimate=est)
end

function _coef_nt(m::ARFIMAModel)
    names = vcat(["const", "d"], ["ar$i" for i in 1:m.p], ["ma$i" for i in 1:m.q], ["sigma2"])
    est = vcat([Float64(m.c), Float64(m.d)], Float64.(m.phi), Float64.(m.theta), [Float64(m.sigma2)])
    se = vcat([NaN, Float64(m.d_se)], fill(NaN, m.p + m.q + 1))
    return (term=names, estimate=est, std_error=se)
end

function _vol_nt(names::Vector{String}, est::Vector{Float64}, vcov_mat; level::Real=DEFAULT_CI_MACRO)
    k = length(est)
    se = _diag_se(vcov_mat, k)
    return _coef_nt_simple(names, est, se, :z, 0; level=level)
end

function _coef_nt(m::ARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha))
    return _vol_nt(names, est, nothing; level=level)
end

function _coef_nt(m::GARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::EGARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                 ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha),
               Float64.(m.gamma), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::GJRGARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                 ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha),
               Float64.(m.gamma), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::IGARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q], ["beta$i" for i in 1:m.p])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::APARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega"], ["alpha$i" for i in 1:m.q],
                 ["gamma$i" for i in 1:m.q], ["beta$i" for i in 1:m.p], ["delta"])
    est = vcat([Float64(m.mu), Float64(m.omega)], Float64.(m.alpha),
               Float64.(m.gamma), Float64.(m.beta), [Float64(m.delta)])
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::FIGARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega", "d"], ["phi$i" for i in eachindex(m.phi)],
                 ["beta$i" for i in eachindex(m.beta)])
    est = vcat([Float64(m.mu), Float64(m.omega), Float64(m.d)],
               Float64.(m.phi), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::FIEGARCHModel; level::Real=default_ci_level(m))
    names = vcat(["mu", "omega", "d"], ["theta$i" for i in eachindex(m.theta)],
                 ["gamma$i" for i in eachindex(m.gamma)],
                 ["phi$i" for i in eachindex(m.phi)],
                 ["beta$i" for i in eachindex(m.beta)])
    est = vcat([Float64(m.mu), Float64(m.omega), Float64(m.d)],
               Float64.(m.theta), Float64.(m.gamma), Float64.(m.phi), Float64.(m.beta))
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::CGARCHModel; level::Real=default_ci_level(m))
    names = ["mu", "omega", "rho", "phi", "alpha", "beta"]
    est = Float64[m.mu, m.omega, m.rho, m.phi, m.alpha, m.beta]
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::GARCHMIDASModel; level::Real=default_ci_level(m))
    names = ["mu", "alpha", "beta", "m_const", "theta", "w"]
    est = Float64[m.mu, m.alpha, m.beta, m.m_const, m.theta, m.w]
    return _vol_nt(names, est, m.param_vcov; level=level)
end

function _coef_nt(m::MGARCHModel; level::Real=default_ci_level(m))
    k = length(m.params)
    return _vol_nt(_safe_labels(m.param_names, k, "param"),
                   Float64.(m.params), m.param_vcov; level=level)
end

function _coef_nt(m::SVModel; level::Real=default_ci_level(m))
    qs = _conf_level_to_quantiles(level)
    q_lo, q_med, q_hi = qs[1], qs[2], qs[3]
    names = ["mu", "phi", "sigma_eta"]
    draws = (Float64.(m.mu_post), Float64.(m.phi_post), Float64.(m.sigma_eta_post))
    return (
        parameter=names,
        mean=Float64[mean(d) for d in draws],
        std=Float64[std(d) for d in draws],
        ci_lower=Float64[quantile(d, q_lo) for d in draws],
        median=Float64[quantile(d, q_med) for d in draws],
        ci_upper=Float64[quantile(d, q_hi) for d in draws],
    )
end

function _coef_nt(m::MSModel; level::Real=default_ci_level(m))
    regimes = Int[]
    terms = String[]
    est = Float64[]
    se = Float64[]
    for r in 1:m.k_regimes
        if !isempty(m.mu) && r <= length(m.mu)
            push!(regimes, r); push!(terms, "mu")
            push!(est, Float64(m.mu[r])); push!(se, NaN)
        end
        if !isempty(m.coefs) && r <= size(m.coefs, 2)
            k = size(m.coefs, 1)
            xn = _safe_labels(m.xnames, k, "x")
            for j in 1:k
                push!(regimes, r); push!(terms, xn[j])
                push!(est, Float64(m.coefs[j, r]))
                push!(se, (!isempty(m.se_coefs) && j <= size(m.se_coefs, 1) && r <= size(m.se_coefs, 2)) ?
                          Float64(m.se_coefs[j, r]) : NaN)
            end
        end
        if !isempty(m.ar) && r <= size(m.ar, 2)
            for l in 1:size(m.ar, 1)
                push!(regimes, r); push!(terms, "ar$l")
                push!(est, Float64(m.ar[l, r]))
                push!(se, (!isempty(m.se_ar) && l <= size(m.se_ar, 1) && r <= size(m.se_ar, 2)) ?
                          Float64(m.se_ar[l, r]) : NaN)
            end
        end
        if !isempty(m.sigma2) && r <= length(m.sigma2)
            push!(regimes, r); push!(terms, "sigma2")
            push!(est, Float64(m.sigma2[r]))
            push!(se, (!isempty(m.se_sigma2) && r <= length(m.se_sigma2)) ?
                      Float64(m.se_sigma2[r]) : NaN)
        end
    end
    base = _coef_nt_simple(terms, est, se, :z, 0; level=level)
    return merge((regime=regimes,), base)
end

function _coef_nt(m::STARModel; level::Real=default_ci_level(m))
    k = length(m.phi1)
    zn = _safe_labels(m.znames, k, "z")
    nc = length(m.c)
    c_names = nc == 1 ? ["c"] : ["c_$i" for i in 1:nc]
    block = vcat(fill("linear", k), fill("nonlinear", k), fill("transition", 1 + nc))
    names = vcat(zn, zn, ["gamma"], c_names)
    est = vcat(Float64.(m.phi1), Float64.(m.phi2), Float64(m.gamma), Float64.(m.c))
    se = vcat(Float64.(m.se_phi1), Float64.(m.se_phi2), Float64(m.se_gamma), Float64.(m.se_c))
    base = _coef_nt_simple(names, est, se, :t, max(m.n - 2 * k - 1 - nc, 1); level=level)
    return merge((block=block,), base)
end

function _coef_nt(m::ThresholdModel; level::Real=default_ci_level(m))
    k = length(m.beta1)
    xn = _safe_labels(m.xnames, k, "x")
    regime = vcat(fill(1, k), fill(2, k))
    names = vcat(xn, xn)
    est = vcat(Float64.(m.beta1), Float64.(m.beta2))
    se = vcat(Float64.(m.se1), Float64.(m.se2))
    base = _coef_nt_simple(names, est, se, :t, max(m.n - 2 * k, 1); level=level)
    return merge((regime=regime,), base)
end

# ─────────────────────────────────────────────────────────────────────────────
# 5. Multivariate, Factor, LP, SVAR, GMM, SMM, Nowcast, Nonparametric
# ─────────────────────────────────────────────────────────────────────────────

function _coef_nt(m::VECMModel)
    n = size(m.alpha, 1)
    r = m.rank
    vn = _safe_labels(m.varnames, n, "y")
    block = String[]; equation = String[]; term = String[]; estimate = Float64[]
    for j in 1:r, i in 1:n
        push!(block, "alpha"); push!(equation, vn[i]); push!(term, "ec$j")
        push!(estimate, Float64(m.alpha[i, j]))
    end
    for j in 1:r, i in 1:n
        push!(block, "beta"); push!(equation, "ec$j"); push!(term, vn[i])
        push!(estimate, Float64(m.beta[i, j]))
    end
    for (l, Gl) in enumerate(m.Gamma)
        for j in 1:size(Gl, 2), i in 1:size(Gl, 1)
            push!(block, "Gamma$l"); push!(equation, vn[min(i, n)])
            push!(term, "dL$l.$(vn[min(j, n)])")
            push!(estimate, Float64(Gl[i, j]))
        end
    end
    return (block=block, equation=equation, term=term, estimate=estimate)
end

function _bvar_posterior_nt(B_draws::AbstractArray, p::Int, n::Int, varnames, level::Real)
    qs = _conf_level_to_quantiles(level)
    q_lo, q_med, q_hi = qs[1], qs[2], qs[3]
    vn = _safe_labels(varnames, n, "y")
    # B_draws may be (n_draws, k, n) or (k, n, n_draws)
    nd1, d2, d3 = size(B_draws)
    k = d3 == n ? d2 : nd1
    tnames = vcat(["const"], ["L$l.$(vn[v])" for l in 1:p for v in 1:n])
    length(tnames) == k || (tnames = ["coef_$i" for i in 1:k])
    eq = String[]; term = String[]; mn = Float64[]; sd = Float64[]
    lo = Float64[]; med = Float64[]; hi = Float64[]
    for j in 1:n, c in 1:k
        v = d3 == n ? Float64.(vec(B_draws[:, c, j])) : Float64.(vec(B_draws[c, j, :]))
        push!(eq, vn[j]); push!(term, tnames[c])
        push!(mn, mean(v)); push!(sd, std(v))
        push!(lo, quantile(v, q_lo)); push!(med, quantile(v, q_med)); push!(hi, quantile(v, q_hi))
    end
    return (equation=eq, term=term, mean=mn, std=sd, ci_lower=lo, median=med, ci_upper=hi)
end

_coef_nt(m::BVARPosterior; level::Real=default_ci_level(m)) =
    _bvar_posterior_nt(m.B_draws, m.p, m.n, m.varnames, level)
_coef_nt(m::BayesianFAVARPosterior; level::Real=default_ci_level(m)) =
    _bvar_posterior_nt(m.B_draws, m.p, m.n, m.varnames, level)
_coef_nt(m::MFVARPosterior; level::Real=default_ci_level(m)) =
    _bvar_posterior_nt(m.B_draws, m.p, m.n, m.varnames, level)

function _coef_nt(m::FAVARModel)
    k, n = size(m.B)
    vn = _safe_labels(m.varnames, n, "y")
    tnames = vcat(["const"], ["L$l.$(vn[v])" for l in 1:m.p for v in 1:n])
    length(tnames) == k || (tnames = ["coef_$i" for i in 1:k])
    eq = String[]; term = String[]; est = Float64[]
    for j in 1:n, c in 1:k
        push!(eq, vn[j]); push!(term, tnames[c]); push!(est, Float64(m.B[c, j]))
    end
    return (equation=eq, term=term, estimate=est)
end

function _coef_nt(m::TVPVARPosterior; level::Real=default_ci_level(m))
    qs = _conf_level_to_quantiles(level)
    q_lo, q_med, q_hi = qs[1], qs[2], qs[3]
    # B_draws: (n_draws, T_eff, n_beta) or (T_eff, n_beta, n_draws)
    nd, T_eff, n_b = size(m.B_draws)
    time = Int[]; param = Int[]; mn = Float64[]; sd = Float64[]
    lo = Float64[]; med = Float64[]; hi = Float64[]
    for t in 1:T_eff, b in 1:n_b
        v = Float64.(vec(m.B_draws[:, t, b]))
        push!(time, t); push!(param, b)
        push!(mn, mean(v)); push!(sd, std(v))
        push!(lo, quantile(v, q_lo)); push!(med, quantile(v, q_med)); push!(hi, quantile(v, q_hi))
    end
    return (time=time, parameter=param, mean=mn, std=sd, ci_lower=lo, median=med, ci_upper=hi)
end

function _coef_nt(m::PVARModel; level::Real=default_ci_level(m))
    nr, nc = size(m.Phi)
    vn = _safe_labels(m.varnames, nr, "y")
    tnames = vcat(["L$l.$(vn[v])" for l in 1:m.p for v in 1:nr],
                  String.(m.predet_names), String.(m.exog_names))
    length(tnames) == nc || (tnames = ["coef_$j" for j in 1:nc])
    eq = String[]; term = String[]; est = Float64[]; s = Float64[]
    has_se = size(m.se) == size(m.Phi)
    for i in 1:nr, j in 1:nc
        push!(eq, vn[i]); push!(term, tnames[j])
        push!(est, Float64(m.Phi[i, j]))
        push!(s, has_se ? Float64(m.se[i, j]) : NaN)
    end
    base = _coef_nt_simple(term, est, s, :z, 0; level=level)
    return merge((equation=eq,), base)
end

function _coef_nt(m::FactorModel)
    N, r = size(m.loadings)
    vn = _safe_labels(m.varnames, N, "var")
    variable = String[]; factor = Int[]; loading = Float64[]; explained_var = Float64[]
    for k in 1:r, j in 1:N
        push!(variable, vn[j]); push!(factor, k)
        push!(loading, Float64(m.loadings[j, k]))
        push!(explained_var, k <= length(m.explained_variance) ? Float64(m.explained_variance[k]) : NaN)
    end
    return (variable=variable, factor=factor, loading=loading, explained_variance=explained_var)
end

function _coef_nt(m::DynamicFactorModel)
    N, r = size(m.loadings)
    vn = ["var_$i" for i in 1:N]
    variable = String[]; factor = Int[]; loading = Float64[]; explained_var = Float64[]
    for k in 1:r, j in 1:N
        push!(variable, vn[j]); push!(factor, k)
        push!(loading, Float64(m.loadings[j, k]))
        push!(explained_var, k <= length(m.explained_variance) ? Float64(m.explained_variance[k]) : NaN)
    end
    return (variable=variable, factor=factor, loading=loading, explained_variance=explained_var)
end

function _coef_nt(m::GeneralizedDynamicFactorModel)
    T_eff, N = size(m.common_component)
    vn = _safe_labels(m.varnames, N, "var")
    time = Int[]; variable = String[]; common = Float64[]; idiosyncratic = Float64[]
    for j in 1:N, t in 1:T_eff
        push!(time, t); push!(variable, vn[j])
        push!(common, Float64(m.common_component[t, j]))
        push!(idiosyncratic, Float64(m.idiosyncratic[t, j]))
    end
    return (time=time, variable=variable, common=common, idiosyncratic=idiosyncratic)
end

function _lp_coef_nt(m, B_vec, vcov_vec, level::Real)
    H1 = length(B_vec)
    nresp = length(m.response_vars)
    vn = _safe_labels(m.varnames, size(m.Y, 2), "y")
    horizon = Int[]; variable = String[]; est = Float64[]; se = Float64[]
    for h_idx in 1:H1
        Bh = B_vec[h_idx]
        Vh = vcov_vec[h_idx]
        for (ri, rcol) in enumerate(m.response_vars)
            push!(horizon, h_idx - 1)
            push!(variable, 1 <= rcol <= length(vn) ? vn[rcol] : "y$rcol")
            # shock coefficient is row 2 (after intercept) when Bh is matrix
            if Bh isa AbstractMatrix && size(Bh, 1) >= 2 && ri <= size(Bh, 2)
                push!(est, Float64(Bh[2, ri]))
                if Vh isa AbstractVector && ri <= length(Vh) && Vh[ri] isa AbstractMatrix && size(Vh[ri], 1) >= 2
                    push!(se, sqrt(max(Float64(Vh[ri][2, 2]), 0.0)))
                else
                    push!(se, NaN)
                end
            else
                push!(est, NaN); push!(se, NaN)
            end
        end
    end
    base = _coef_nt_simple(variable, est, se, :z, 0; level=level)
    return (horizon=horizon, variable=base.term, estimate=base.estimate,
            std_error=base.std_error, stat=base.stat, p_value=base.p_value,
            ci_lower=base.ci_lower, ci_upper=base.ci_upper)
end

_coef_nt(m::LPModel; level::Real=default_ci_level(m)) = _lp_coef_nt(m, m.B, m.vcov, level)
_coef_nt(m::LPIVModel; level::Real=default_ci_level(m)) = _lp_coef_nt(m, m.B, m.vcov, level)

function _coef_nt(m::SmoothLPModel; level::Real=default_ci_level(m))
    H1, nresp = size(m.irf_values)
    vn = _safe_labels(m.varnames, size(m.Y, 2), "y")
    horizon = Int[]; variable = String[]; est = Float64[]; se = Float64[]
    for h in 1:H1, (ri, rcol) in enumerate(m.response_vars)
        push!(horizon, h - 1)
        push!(variable, 1 <= rcol <= length(vn) ? vn[rcol] : "y$rcol")
        push!(est, Float64(m.irf_values[h, ri]))
        push!(se, Float64(m.irf_se[h, ri]))
    end
    base = _coef_nt_simple(variable, est, se, :z, 0; level=level)
    return (horizon=horizon, variable=base.term, estimate=base.estimate,
            std_error=base.std_error, stat=base.stat, p_value=base.p_value,
            ci_lower=base.ci_lower, ci_upper=base.ci_upper)
end

function _coef_nt(m::StateLPModel; level::Real=default_ci_level(m))
    e_nt = _lp_coef_nt(m, m.B_expansion, m.vcov_expansion, level)
    r_nt = _lp_coef_nt(m, m.B_recession, m.vcov_recession, level)
    return (
        state=vcat(fill("expansion", length(e_nt.horizon)), fill("recession", length(r_nt.horizon))),
        horizon=vcat(e_nt.horizon, r_nt.horizon),
        variable=vcat(e_nt.variable, r_nt.variable),
        estimate=vcat(e_nt.estimate, r_nt.estimate),
        std_error=vcat(e_nt.std_error, r_nt.std_error),
        stat=vcat(e_nt.stat, r_nt.stat),
        p_value=vcat(e_nt.p_value, r_nt.p_value),
        ci_lower=vcat(e_nt.ci_lower, r_nt.ci_lower),
        ci_upper=vcat(e_nt.ci_upper, r_nt.ci_upper),
    )
end

function _coef_nt(m::PropensityLPModel; level::Real=default_ci_level(m))
    H1, nresp = size(m.ate)
    vn = _safe_labels(m.varnames, size(m.Y, 2), "y")
    horizon = Int[]; variable = String[]; est = Float64[]; se = Float64[]
    for h in 1:H1, (ri, rcol) in enumerate(m.response_vars)
        push!(horizon, h - 1)
        push!(variable, 1 <= rcol <= length(vn) ? vn[rcol] : "y$rcol")
        push!(est, Float64(m.ate[h, ri]))
        push!(se, Float64(m.ate_se[h, ri]))
    end
    base = _coef_nt_simple(variable, est, se, :z, 0; level=level)
    return (horizon=horizon, variable=base.term, estimate=base.estimate,
            std_error=base.std_error, stat=base.stat, p_value=base.p_value,
            ci_lower=base.ci_lower, ci_upper=base.ci_upper)
end

long_table(m::StructuralLP) = long_table(m.irf)
_coef_nt(m::StructuralLP) = _df_to_nt(long_table(m.irf))

function _coef_nt(m::SVARModel)
    n = size(m.A, 1)
    vn = _safe_labels(m.varnames, n, "y")
    sn = _safe_labels(m.shock_names, n, "shock")
    matrix = String[]; row = String[]; col = String[]; value = Float64[]
    for j in 1:n, i in 1:n
        push!(matrix, "A"); push!(row, vn[i]); push!(col, vn[j]); push!(value, Float64(m.A[i, j]))
    end
    for j in 1:n, i in 1:n
        push!(matrix, "B"); push!(row, vn[i]); push!(col, sn[j]); push!(value, Float64(m.B[i, j]))
    end
    return (matrix=matrix, row=row, col=col, value=value)
end

function _coef_nt(r::ProxySVARResult)
    n, k = size(r.B0)
    vn = _safe_labels(r.varnames, n, "y")
    sn = _safe_labels(r.shock_names, k, "shock")
    variable = String[]; shock = String[]; impact = Float64[]
    for j in 1:k, i in 1:n
        push!(variable, vn[i]); push!(shock, sn[j]); push!(impact, Float64(r.B0[i, j]))
    end
    return (variable=variable, shock=shock, impact=impact)
end

function _coef_nt(m::GMMModel; level::Real=default_ci_level(m))
    k = length(m.theta)
    return _coef_nt_simple(["theta_$i" for i in 1:k], m.theta, _diag_se(m.vcov, k), :z, 0; level=level)
end

function _coef_nt(m::SMMModel; level::Real=default_ci_level(m))
    k = length(m.theta)
    return _coef_nt_simple(["theta_$i" for i in 1:k], m.theta, _diag_se(m.vcov, k), :z, 0; level=level)
end

function _coef_nt(m::NowcastDFM)
    T_eff, N = size(m.X_sm)
    period = Int[]; variable = String[]; value = Float64[]
    for j in 1:N, t in 1:T_eff
        push!(period, t); push!(variable, "var_$j"); push!(value, Float64(m.X_sm[t, j]))
    end
    return (period=period, variable=variable, smoothed=value)
end

function _coef_nt(m::NowcastBVAR)
    T_eff, N = size(m.X_sm)
    period = Int[]; variable = String[]; value = Float64[]
    for j in 1:N, t in 1:T_eff
        push!(period, t); push!(variable, "var_$j"); push!(value, Float64(m.X_sm[t, j]))
    end
    return (period=period, variable=variable, smoothed=value)
end

function _coef_nt(m::NowcastBridge)
    T_eff = length(m.Y_nowcast)
    return (period=collect(1:T_eff), nowcast=Float64.(collect(m.Y_nowcast)))
end

function _coef_nt(r::NowcastResult)
    return (
        method=[string(r.method)],
        target_index=[r.target_index],
        nowcast=[Float64(r.nowcast)],
        forecast=[Float64(r.forecast)],
    )
end

function _coef_nt(r::NowcastNews)
    n = length(r.impact_news)
    vn = _safe_labels(r.variable_names, n, "var")
    return (
        variable=vn,
        impact_news=Float64.(collect(r.impact_news)),
        old_nowcast=fill(Float64(r.old_nowcast), n),
        new_nowcast=fill(Float64(r.new_nowcast), n),
        impact_revision=fill(Float64(r.impact_revision), n),
        impact_reestimation=fill(Float64(r.impact_reestimation), n),
    )
end

_coef_nt(kd::KernelDensity) = (x=Float64.(collect(kd.x)), density=Float64.(collect(kd.density)))
_coef_nt(kr::KernelRegression) = (x=Float64.(collect(kr.x)), fitted=Float64.(collect(kr.fitted)),
                                  std_error=Float64.(collect(kr.se)))
_coef_nt(lf::LowessFit) = (x=Float64.(collect(lf.x)), fitted=Float64.(collect(lf.fitted)))

# ─────────────────────────────────────────────────────────────────────────────
# 6. Filters & Spectral Analysis
# ─────────────────────────────────────────────────────────────────────────────

function _filter_nt(pvec::Vector{Int}, dts::Union{Nothing,Vector{String}}, trend, cycle)
    tr = Float64.(trend)
    cy = Float64.(cycle)
    if dts !== nothing && length(dts) == length(pvec)
        return (period=pvec, date=copy(dts), trend=tr, cycle=cy)
    end
    return (period=pvec, trend=tr, cycle=cy)
end

function _coef_nt(r::HPFilterResult)
    return _filter_nt(collect(1:r.T_obs), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::HamiltonFilterResult)
    return _filter_nt(collect(r.valid_range), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::BeveridgeNelsonFilterResult)
    return _filter_nt(collect(1:r.T_obs), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::BaxterKingFilterResult)
    return _filter_nt(collect(r.valid_range), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::BoostedHPFilterResult)
    return _filter_nt(collect(1:r.T_obs), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::BandpassFilterResult)
    return _filter_nt(collect(1:r.T_obs), r.dates, r.trend, r.cycle)
end

function _coef_nt(r::SignBiasTestResult)
    return (
        test=["Sign bias", "Negative size bias", "Positive size bias", "Joint LM"],
        statistic=Float64[r.sign_bias_t, r.neg_size_t, r.pos_size_t, r.joint_statistic],
        p_value=Float64[r.sign_bias_p, r.neg_size_p, r.pos_size_p, r.joint_pvalue],
    )
end

function _coef_nt(r::NyblomTestResult)
    return (
        parameter=copy(r.param_names),
        statistic=Float64.(r.individual),
        cv_5pct=fill(Float64(r.cv_individual), r.k),
    )
end

function _coef_nt(r::STARLinearityTest)
    return (
        test=["LM chi2", "F"],
        statistic=Float64[r.stat, r.fstat],
        p_value=Float64[r.pvalue, r.fpvalue],
        df=Int[r.df, r.df],
    )
end

function _coef_nt(r::X13FilterResult)
    pvec = collect(1:r.T_obs)
    if r.dates !== nothing && length(r.dates) == r.T_obs
        return (
            period=pvec,
            date=copy(r.dates),
            original=Float64.(r.original),
            adjusted=Float64.(r.adjusted),
            trend=Float64.(r.trend),
            seasonal=Float64.(r.seasonal),
            irregular=Float64.(r.irregular),
        )
    end
    return (
        period=pvec,
        original=Float64.(r.original),
        adjusted=Float64.(r.adjusted),
        trend=Float64.(r.trend),
        seasonal=Float64.(r.seasonal),
        irregular=Float64.(r.irregular),
    )
end

function _coef_nt(r::ACFResult)
    n = length(r.lags)
    pacf_col = length(r.pacf) == n ? Float64.(r.pacf) : fill(NaN, n)
    q_col = length(r.q_stats) == n ? Float64.(r.q_stats) : fill(NaN, n)
    p_col = length(r.q_pvalues) == n ? Float64.(r.q_pvalues) : fill(NaN, n)
    return (
        lag=Int.(collect(r.lags)),
        acf=Float64.(collect(r.acf)),
        pacf=pacf_col,
        q_stat=q_col,
        p_value=p_col,
    )
end

function _coef_nt(r::SpectralDensityResult)
    return (
        freq=Float64.(collect(r.freq)),
        density=Float64.(collect(r.density)),
        ci_lower=Float64.(collect(r.ci_lower)),
        ci_upper=Float64.(collect(r.ci_upper)),
    )
end

function _coef_nt(r::CrossSpectrumResult)
    return (
        freq=Float64.(collect(r.freq)),
        co_spectrum=Float64.(collect(r.co_spectrum)),
        quad_spectrum=Float64.(collect(r.quad_spectrum)),
        coherence=Float64.(collect(r.coherence)),
        phase=Float64.(collect(r.phase)),
        gain=Float64.(collect(r.gain)),
    )
end

function _coef_nt(r::TransferFunctionResult)
    return (
        freq=Float64.(collect(r.freq)),
        gain=Float64.(collect(r.gain)),
        phase=Float64.(collect(r.phase)),
    )
end

function _coef_nt(r::GPHResult)
    return (test=["GPH"], d=[Float64(r.d)], std_error=[Float64(r.se)],
            t_stat=[Float64(r.tstat)], p_value=[Float64(r.pval)], m=[r.m], n=[r.n])
end

function _coef_nt(r::LocalWhittleResult)
    return (test=["Local Whittle"], d=[Float64(r.d)], std_error=[Float64(r.se)],
            t_stat=[Float64(r.tstat)], p_value=[Float64(r.pval)], m=[r.m], n=[r.n])
end

# ─────────────────────────────────────────────────────────────────────────────
# 7. Remaining Tests, Diagnostics & DSGE / HA Results
# ─────────────────────────────────────────────────────────────────────────────

function _coef_nt(r::ARDLBoundsTest)
    return (
        test=["ARDL Bounds F", "ARDL Bounds t"],
        statistic=[Float64(r.fstat), Float64(r.tstat)],
        decision=[string(r.f_decision), string(r.t_decision)],
        level=[Float64(r.level), Float64(r.level)],
        k=[r.k, r.k],
        n=[r.n, r.n],
    )
end

function _coef_nt(r::ARDLLongRun; level::Real=DEFAULT_CI_MICRO)
    k = length(r.theta)
    return _coef_nt_simple(_safe_labels(r.varnames, k, "x"), r.theta, r.se, :z, 0; level=level)
end

function _coef_nt(r::NARDLSymmetryTest)
    n = length(r.reg_names)
    return (
        variable=String.(collect(r.reg_names)),
        lr_stat=Float64.(collect(r.lr_stat)),
        lr_p_chi2=Float64.(collect(r.lr_p_chi2)),
        lr_p_f=Float64.(collect(r.lr_p_f)),
        sr_stat=Float64.(collect(r.sr_stat)),
        sr_p_chi2=Float64.(collect(r.sr_p_chi2)),
        sr_p_f=Float64.(collect(r.sr_p_f)),
        theta_pos=Float64.(collect(r.theta_pos)),
        theta_neg=Float64.(collect(r.theta_neg)),
    )
end

function _coef_nt(r::VECMRestrictionTest)
    return _test_push!(_new_test_cols(), "VECM $(r.kind): $(r.description)",
                       r.lr_stat, r.pvalue, nothing, :p)
end

function _coef_nt(r::VECMGrangerResult)
    c = _new_test_cols()
    _test_push!(c, "VECM Granger short-run", r.short_run_stat, r.short_run_pvalue, nothing, :p)
    _test_push!(c, "VECM Granger long-run", r.long_run_stat, r.long_run_pvalue, nothing, :p)
    _test_push!(c, "VECM Granger strong", r.strong_stat, r.strong_pvalue, nothing, :p)
    return merge(c, (cause=fill(string(r.cause_var), 3), effect=fill(string(r.effect_var), 3)))
end

function _coef_nt(r::DispersionTest)
    return (
        test=["Cameron-Trivedi NB2", "Cameron-Trivedi NB1"],
        alpha=[Float64(r.nb2.alpha), Float64(r.nb1.alpha)],
        std_error=[Float64(r.nb2.se), Float64(r.nb1.se)],
        t_stat=[Float64(r.nb2.t_stat), Float64(r.nb1.t_stat)],
        p_value=[Float64(r.nb2.p_value), Float64(r.nb1.p_value)],
        n=[r.n, r.n],
    )
end

function _coef_nt(r::AndersonRubinTest)
    return _test_push!(_new_test_cols(), "Anderson-Rubin", r.statistic, r.p_value, nothing, :p)
end

function _coef_nt(r::HansenLinearityTest)
    c = _new_test_cols()
    _test_push!(c, "Hansen sup-LM", r.sup_lm, r.pvalue_lm, nothing, :p)
    _test_push!(c, "Hansen sup-Wald", r.sup_wald, r.pvalue_wald, nothing, :p)
    return merge(c, (gamma_sup=[Float64(r.gamma_sup), Float64(r.gamma_sup)],))
end

function _coef_nt(r::PretrendTestResult)
    return _test_push!(_new_test_cols(), "Pre-trend ($(r.test_type))",
                       r.statistic, r.pvalue, nothing, :p)
end

function _coef_nt(m::BayesianDSGE; level::Real=default_ci_level(m))
    qs = _conf_level_to_quantiles(level)
    q_lo, q_med, q_hi = qs[1], qs[2], qs[3]
    pnames = String[string(s) for s in m.param_names]
    k = length(pnames)
    mn = Float64[]; sd = Float64[]; lo = Float64[]; med = Float64[]; hi = Float64[]
    for j in 1:k
        v = Float64.(vec(m.theta_draws[:, j]))
        push!(mn, mean(v)); push!(sd, std(v))
        push!(lo, quantile(v, q_lo)); push!(med, quantile(v, q_med)); push!(hi, quantile(v, q_hi))
    end
    return (parameter=pnames, mean=mn, std=sd, ci_lower=lo, median=med, ci_upper=hi)
end

function _coef_nt(m::DSGEEstimation; level::Real=default_ci_level(m))
    k = length(m.theta)
    pnames = String[string(s) for s in m.param_names]
    length(pnames) == k || (pnames = ["theta_$i" for i in 1:k])
    return _coef_nt_simple(pnames, m.theta, _diag_se(m.vcov, k), :z, 0; level=level)
end

function _coef_nt(m::PosteriorMode; level::Real=default_ci_level(m))
    k = length(m.mode)
    pnames = String[string(s) for s in m.param_names]
    length(pnames) == k || (pnames = ["theta_$i" for i in 1:k])
    return _coef_nt_simple(pnames, m.mode, _diag_se(m.inv_hessian, k), :z, 0; level=level)
end

function _coef_nt(sol::ProjectionSolution)
    nc, nb = size(sol.coefficients)
    vnames = sol.spec.varnames
    ctrl_names = length(sol.control_indices) == nc ? vnames[sol.control_indices] : ["ctrl_$i" for i in 1:nc]
    equation = String[]; basis = Int[]; coefficient = Float64[]
    for j in 1:nb, i in 1:nc
        push!(equation, ctrl_names[i]); push!(basis, j); push!(coefficient, Float64(sol.coefficients[i, j]))
    end
    return (equation=equation, basis=basis, coefficient=coefficient)
end

_coef_nt(sol::HADSGESolution) = _coef_nt(sol.steady_state)

function _coef_nt(sol::SSJEconomySolution)
    n = length(sol.eigenvalues)
    eigs = Complex{Float64}.(sol.eigenvalues)
    return (
        eigen_index=collect(1:n),
        re=real.(eigs),
        im=imag.(eigs),
        modulus=abs.(eigs),
        n_obs=fill(length(sol.obs_names), n),
        n_shocks=fill(length(sol.shock_names), n),
    )
end

function _coef_nt(irf::SSJImpulseResponse)
    keys_sorted = sort!(collect(keys(irf.paths)))
    period = Int[]; variable = String[]; value = Float64[]
    for k in keys_sorted
        v = irf.paths[k]
        for t in eachindex(v)
            push!(period, t - 1); push!(variable, string(k)); push!(value, Float64(v[t]))
        end
    end
    return (period=period, variable=variable, value=value)
end

function _coef_nt(ss::EconomySteadyState)
    ce = _ensure_compiled(ss.economy)
    n = length(ss.original)
    vnames = length(ce.original_endog) == n ? String.(ce.original_endog) : ["v$i" for i in 1:n]
    return (
        variable=vnames,
        value=Float64.(collect(ss.original)),
        converged=fill(ss.converged, n),
        residual_norm=fill(Float64(ss.residual_norm), n),
    )
end

function _coef_nt(sol::KrusellSmithSolution)
    terms = String[]
    ests = Float64[]
    r2s = Float64[]
    for k in sort!(collect(keys(sol.plm_coefficients)); by=string)
        coefs = sol.plm_coefficients[k]
        r2_k = Float64(get(sol.r_squared, k, NaN))
        for (i, v) in enumerate(coefs)
            push!(terms, "$(k)_plm_$i")
            push!(ests, Float64(v))
            push!(r2s, r2_k)
        end
    end
    return (
        term=terms,
        estimate=ests,
        r_squared=r2s,
        converged=fill(sol.converged, length(terms)),
    )
end

function _coef_nt(ss::StateSpaceModel)
    n = length(ss.theta)
    return (
        term=StatsAPI.coefnames(ss),
        estimate=Float64.(ss.theta),
        loglik=fill(Float64(ss.loglik), n),
        converged=fill(ss.converged, n),
    )
end

function _coef_nt(acc::DenHaanAccuracy)
    return (
        aggregate=[string(acc.aggregate)],
        dh_max=[Float64(acc.dh_max)],
        dh_mean=[Float64(acc.dh_mean)],
        sigma_ref=[Float64(acc.sigma_ref)],
        sigma_plm=[Float64(acc.sigma_plm)],
        T_sim=[acc.T_sim],
        T_burn=[acc.T_burn],
    )
end

const _V200_TABLE_TYPES = (
    NowcastForecast,
    RobustRegModel, HeckmanModel, TobitModel, TruncRegModel, PenalizedRegModel,
    PMGModel, PanelCointRegModel, CointRegModel, ARDLModel, NARDLModel, MIDASModel,
    ARModel, MAModel, ARMAModel, ARIMAModel, SARIMAModel, ARFIMAModel,
    ARCHModel, GARCHModel, EGARCHModel, GJRGARCHModel, IGARCHModel, APARCHModel,
    FIGARCHModel, FIEGARCHModel, CGARCHModel, GARCHMIDASModel, MGARCHModel, SVModel,
    MSModel, STARModel, ThresholdModel, StateSpaceModel,
    VECMModel, BVARPosterior, FAVARModel, BayesianFAVARPosterior, TVPVARPosterior, MFVARPosterior,
    PVARModel, FactorModel, DynamicFactorModel, GeneralizedDynamicFactorModel,
    LPModel, LPIVModel, SmoothLPModel, StateLPModel, PropensityLPModel, StructuralLP,
    SVARModel, ProxySVARResult, GMMModel, SMMModel,
    NowcastDFM, NowcastBVAR, NowcastBridge, NowcastResult, NowcastNews,
    KernelDensity, KernelRegression, LowessFit,
    HPFilterResult, HamiltonFilterResult, BeveridgeNelsonFilterResult, BaxterKingFilterResult,
    BoostedHPFilterResult, BandpassFilterResult, X13FilterResult,
    ACFResult, SpectralDensityResult, CrossSpectrumResult, TransferFunctionResult,
    GPHResult, LocalWhittleResult, SignBiasTestResult, NyblomTestResult, STARLinearityTest,
    ARDLBoundsTest, ARDLLongRun, NARDLSymmetryTest, VECMRestrictionTest, VECMGrangerResult,
    DispersionTest, AndersonRubinTest, HansenLinearityTest, PretrendTestResult,
    BayesianDSGE, DSGEEstimation, PosteriorMode, ProjectionSolution,
    HADSGESolution, SSJEconomySolution, SSJImpulseResponse, EconomySteadyState,
    KrusellSmithSolution, DenHaanAccuracy,
)

for MT in _V200_TABLE_TYPES
    @eval Tables.istable(::Type{<:$MT}) = true
    @eval Tables.columnaccess(::Type{<:$MT}) = true
    @eval Tables.rowaccess(::Type{<:$MT}) = true
    @eval Tables.columns(m::$MT) = _coef_nt(m)
    @eval Tables.rows(m::$MT) = Tables.rows(Tables.columns(m))
    @eval Tables.schema(m::$MT) = Tables.schema(_coef_nt(m))
end
