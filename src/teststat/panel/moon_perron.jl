# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Moon-Perron (2004) panel unit root test.

Uses factor-adjusted t-statistics for testing the unit root null in panels
with cross-sectional dependence. Reports two modified t-statistics (t_a^*
and t_b^*) with bias and variance corrections.

References:
- Moon, H. R., & Perron, B. (2004). Testing for a unit root in panels with
  dynamic factors. Journal of Econometrics, 122(1), 81-126.
"""

# =============================================================================
# Moon-Perron Test
# =============================================================================

"""
    test_moon_perron(X::AbstractMatrix{T}; r=:auto, trend=:constant) -> MoonPerronResult{T}

Moon-Perron (2004) panel unit root test with factor adjustment.

Projects out common factors from panel data, then constructs modified
pooled t-statistics with bias and variance corrections.

# Arguments
- `X`: Panel data matrix (T x N), time in rows, units in columns

# Keyword Arguments
- `var::Union{Int,Symbol,String}=1`: Variable selector when called on a [`PanelData`](@ref)
- `r::Union{Int,Symbol}=:auto`: Number of common factors (`:auto` uses IC criteria)
- `trend::Symbol=:constant`: Deterministic specification (`:none`, `:constant`, or `:trend`).
  `:constant` (default, Moon & Perron 2004 Section 4.1) applies initial-condition GLS
  demeaning (`X .- X[1:1, :]`), eliminating individual fixed effects without Nickell bias;
  `:trend` (Section 4.2) applies OLS linear detrending with exact detrended asymptotic
  bias/variance constants.

# Returns
`MoonPerronResult{T}` with two modified t-statistics (t_a^*, t_b^*) and
their p-values (standard normal under H0).

# Examples
```julia
X = randn(80, 15)
result = test_moon_perron(X; r=1)
result.pvalue_a  # p-value for t_a^* statistic
result.pvalue_b  # p-value for t_b^* statistic
```

# References
- Moon, H. R., & Perron, B. (2004). Journal of Econometrics, 122(1), 81-126.
"""
function test_moon_perron(X::AbstractMatrix{T};
                          r::Union{Int,Symbol}=:auto,
                          trend::Symbol=:constant) where {T<:AbstractFloat}
    T_obs, N = size(X)

    # Validate inputs
    T_obs < 20 && throw(ArgumentError(
        "Time dimension T=$T_obs too small; need at least 20 observations"))
    N < 2 && throw(ArgumentError(
        "Moon-Perron test needs at least N=2 units, got N=$N"))
    trend in (:none, :constant, :trend) || throw(ArgumentError(
        "trend must be :none, :constant, or :trend, got :$trend"))
    any(!isfinite, X) && throw(ArgumentError(
        "Moon-Perron test does not allow NaN or Inf values"))

    # Moon–Perron (2004): estimate factors from first differences (demeaned when
    # trend == :trend to remove individual linear drifts β_i), then de-factor
    # appropriately detrended levels and form bias-corrected pooled t-statistics.
    dX = diff(X; dims=1)                   # (T_obs-1) × N
    dX_pca = trend == :trend ? (dX .- mean(dX; dims=1)) : dX
    Td = size(dX_pca, 1)

    n_factors = if r === :auto
        r_max = min(10, min(Td, N) - 1)
        r_max < 1 && throw(ArgumentError(
            "Panel too small for automatic factor selection"))
        ic = select_factors(dX_pca, r_max; standardize=true)
        max(1, ic.r_IC2)
    else
        r::Int
        r < 1 && throw(ArgumentError("Number of factors r must be >= 1, got r=$r"))
        r > min(Td, N) - 1 && throw(ArgumentError(
            "Number of factors r=$r too large for differenced panel of size ($Td, $N)"))
        r
    end

    # Step 1: PCA on differences → loadings; de-factor levels via Q_⊥ = I − Λ(Λ'Λ)⁻¹Λ'.
    # standardize=false (#582): Q_⊥ is applied to raw-scale levels below, so loadings
    # must span the raw-scale factor space.
    fm = estimate_factors(dX_pca, n_factors; standardize=false)
    Lambda_hat = fm.loadings  # N × r

    LtL = Lambda_hat' * Lambda_hat
    LtL_inv = robust_inv(LtL; silent=true)
    Q_perp = Matrix{T}(I, N, N) - Lambda_hat * LtL_inv * Lambda_hat'

    # Deterministic adjustment before defactoring (Moon & Perron 2004, Section 4):
    # - :none     -> raw levels
    # - :constant -> GLS initial-condition demeaning Y_it - Y_{i,1} (eliminates α_i
    #                with zero Nickell bias under H0 and optimal local power)
    # - :trend    -> OLS detrending against [1, t] per unit
    X_adj = if trend == :none
        Matrix{T}(X)
    elseif trend == :constant
        X .- X[1:1, :]
    else # :trend
        D = hcat(ones(T, T_obs), T.(1:T_obs))
        P_det = D * robust_inv(D' * D) * D'
        X - P_det * X
    end

    # De-factored levels
    X_star = X_adj * Q_perp'

    # Step 2a: First-step pooled AR(1) estimator (Moon & Perron 2004, eq. 14)
    numerator_rho = zero(T)   # tr(Z_{-1} Q Z') = Σ_i Σ_t x*_{i,t-1} x*_{i,t}
    denominator_rho = zero(T) # tr(Z_{-1} Q Z_{-1}') = Σ_i Σ_t x*_{i,t-1}²
    for i in 1:N
        xi = @view X_star[:, i]
        xi_lag = @view xi[1:end-1]
        xi_cur = @view xi[2:end]
        numerator_rho += dot(xi_lag, xi_cur)
        denominator_rho += dot(xi_lag, xi_lag)
    end
    denom = max(denominator_rho, eps(T))
    rho_pool = numerator_rho / denom

    T_eff = T_obs - 1
    # For :trend (OLS detrending), adjust the first-step root by +15/(2 T_eff) when
    # forming nuisance residuals so the finite-sample -7.5/T OLS detrending bias does
    # not shrink σ̂²_i under H0, while remaining consistent (O(1/T)) under H1.
    rho_nuis = trend == :trend ?
        clamp(rho_pool + T(15) / (T(2) * T(T_eff)), T(-0.99), one(T)) :
        rho_pool

    # Step 2b: Per-unit short-run / long-run variances from pooled AR(1) residuals
    # (Moon & Perron 2004, eq. 14 — NOT Δx*, which over-differences stationary series!)
    sigma2_hat = Vector{T}(undef, N)
    omega2_hat = Vector{T}(undef, N)
    lambda_hat = Vector{T}(undef, N)   # one-sided LR cov λ_{e,i}

    for i in 1:N
        xi = @view X_star[:, i]
        ui = xi[2:end] .- rho_nuis .* xi[1:end-1]
        # Center consistently for both γ_0 and LRV so constant offsets (e.g. -e_{i,1}
        # under H1 with :constant GLS demeaning) do not contaminate σ̂² or ω̂².
        ui_c = ui .- mean(ui)
        sigma2_hat[i] = max(dot(ui_c, ui_c) / T(T_eff), eps(T))
        bw = _nw_bandwidth(ui_c)
        omega2_hat[i] = max(_long_run_variance(ui_c, bw; demean=false), eps(T))
        lambda_hat[i] = (omega2_hat[i] - sigma2_hat[i]) / T(2)
    end

    lambda_mean = mean(lambda_hat)                 # λ̂_e
    omega2_mean = max(mean(omega2_hat), eps(T))    # ω̂_e²
    sigma2_mean = max(mean(sigma2_hat), eps(T))    # σ̂_e²
    # φ̂_e⁴ = (1/N) Σ ω_{e,i}⁴   (Assumption 8 / eq. 17)
    phi4_mean = max(mean(ω -> ω^2, omega2_hat), eps(T))

    # Bias-modified pooled estimator & modified t-statistics:
    # - :none / :constant (GLS-demeaned): Theorem 2 (exact zero-start Brownian motion)
    #     ρ̂* = (num - N T λ̂_e) / den
    #     se_a = √(2 φ̂⁴ / ω̂⁴),  t*_b scale = ω̂ / φ̂²
    # - :trend (OLS-detrended): Theorem 4 (detrended Brownian motion W^τ)
    #     E[Σ z_{t-1} Δz_t] = T λ_e - (1/2) T ω²_e = -(1/2) T σ²_e
    #     ρ̂* = (num - N T λ̂_e + (1/2) N T ω̂²_e) / den = (num + (1/2) N T σ̂²_e) / den
    #     se_a = √((15/4) φ̂⁴ / ω̂⁴),  t*_b scale = 2 ω̂ / φ̂²
    if trend == :trend
        rho_star = (numerator_rho + T(0.5) * T(N) * T(T_eff) * sigma2_mean) / denom
        se_a = sqrt(max((T(15) / T(4)) * phi4_mean / (omega2_mean^2), T(1e-10)))
        tb_factor = T(2)
    else
        rho_star = (numerator_rho - T(N) * T(T_eff) * lambda_mean) / denom
        se_a = sqrt(max(T(2) * phi4_mean / (omega2_mean^2), T(1e-10)))
        tb_factor = one(T)
    end

    t_a_star = sqrt(T(N)) * T(T_eff) * (rho_star - one(T)) / se_a

    tr_scale = sqrt(denom / (T(N) * T(T_eff)^2))
    phi2 = sqrt(phi4_mean)
    omega_bar = sqrt(omega2_mean)
    t_b_star = sqrt(T(N)) * T(T_eff) * (rho_star - one(T)) * tr_scale *
               (tb_factor * omega_bar / max(phi2, eps(T)))

    # P-values: left-tailed N(0,1) under H0 (reject for large negative values)
    pvalue_a = T(cdf(Normal(), t_a_star))
    pvalue_b = T(cdf(Normal(), t_b_star))

    MoonPerronResult{T}(
        t_a_star,
        t_b_star,
        pvalue_a,
        pvalue_b,
        n_factors,
        T_obs,
        N
    )
end

# Float64 fallback
test_moon_perron(X::AbstractMatrix; kwargs...) = test_moon_perron(Float64.(X); kwargs...)

# PanelData dispatch
function test_moon_perron(pd::PanelData; var=nothing, kwargs...)
    X = _panel_to_matrix(pd; var=var)
    test_moon_perron(X; kwargs...)
end

# =============================================================================
# Show method
# =============================================================================

function Base.show(io::IO, r::MoonPerronResult{T}) where {T}
    spec_data = Any[
        "H0"          "All units have unit roots (panel non-stationary)";
        "H1"          "Some units are stationary";
        "Factors"      r.n_factors;
        "Units (N)"    r.n_units;
        "Time (T)"     r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "Moon-Perron (2004) Panel Unit Root Test",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    stars_a = _significance_stars(r.pvalue_a)
    stars_b = _significance_stars(r.pvalue_b)
    ta_s = _fmt(r.t_a_statistic; digits=4)
    tb_s = _fmt(r.t_b_statistic; digits=4)
    results_data = Any[
        "t*_a statistic" (isempty(stars_a) ? ta_s : string(ta_s, " ", stars_a)) _format_pvalue(r.pvalue_a);
        "t*_b statistic" (isempty(stars_b) ? tb_s : string(tb_s, " ", stars_b)) _format_pvalue(r.pvalue_b)
    ]
    _pretty_table(io, results_data;
        title = "Modified t-Statistics (N(0,1) under H0)",
        column_labels = ["Statistic", "Value", "P-value"],
        alignment = [:l, :r, :r],
    )

    reject_a = r.pvalue_a < 0.05
    reject_b = r.pvalue_b < 0.05
    conclusion = if reject_a && reject_b
        "Both statistics reject H0: strong evidence against panel unit root"
    elseif reject_a || reject_b
        "One statistic rejects H0: moderate evidence against panel unit root"
    else
        "Fail to reject H0: panel appears non-stationary"
    end
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end

# =============================================================================
# Convenience: Panel Unit Root Summary
# =============================================================================

"""
    PanelUnitRootSummary

Container for the panel unit-root test battery, returned by [`panel_unit_root_summary`](@ref)
so the battery can be composed, re-displayed, and inspected — not just printed once.

Holds both the **second-generation** (cross-sectional-dependence-robust) tests —
PANIC, Pesaran CIPS, Moon-Perron — and the **first-generation**
(cross-sectional-independence) tests: Levin-Lin-Chu, IPS,
Breitung, Fisher, and Hadri. Any sub-test that errors is recorded in `errors` and
skipped. Note Hadri flips the null to *stationarity* (right-tailed).

# Fields
- `panic::Union{PANICResult,Nothing}`: Bai-Ng PANIC test result (or `nothing` if failed)
- `cips::Union{PesaranCIPSResult,Nothing}`: Pesaran CIPS test result (or `nothing` if failed)
- `moon_perron::Union{MoonPerronResult,Nothing}`: Moon-Perron test result (or `nothing` if failed)
- `llc::Union{LLCResult,Nothing}`: Levin-Lin-Chu test result (or `nothing` if failed)
- `ips::Union{IPSResult,Nothing}`: Im-Pesaran-Shin test result (or `nothing` if failed)
- `breitung::Union{BreitungPanelResult,Nothing}`: Breitung panel test result (or `nothing` if failed)
- `fisher::Union{FisherPanelResult,Nothing}`: Fisher-type panel test result (or `nothing` if failed)
- `hadri::Union{HadriResult,Nothing}`: Hadri stationarity test result (or `nothing` if failed)
- `errors::Vector{String}`: Error messages for any sub-tests that failed to run
"""
struct PanelUnitRootSummary
    panic::Union{PANICResult,Nothing}
    cips::Union{PesaranCIPSResult,Nothing}
    moon_perron::Union{MoonPerronResult,Nothing}
    llc::Union{LLCResult,Nothing}
    ips::Union{IPSResult,Nothing}
    breitung::Union{BreitungPanelResult,Nothing}
    fisher::Union{FisherPanelResult,Nothing}
    hadri::Union{HadriResult,Nothing}
    errors::Vector{String}
end

function _build_panel_unit_root_summary(X::AbstractMatrix; r::Union{Int,Symbol}=:auto,
                                        lags::Union{Int,Symbol}=:auto)
    panic = nothing; cips = nothing; mp = nothing
    llc = nothing; ips = nothing; breit = nothing; fish = nothing; had = nothing
    errors = String[]
    try
        panic = test_panic(X; r=r, method=:pooled)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "PANIC test failed: " * sprint(showerror, e))
    end
    try
        cips = test_pesaran_cips(X; lags=lags, trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Pesaran CIPS test failed: " * sprint(showerror, e))
    end
    try
        mp = test_moon_perron(X; r=r)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Moon-Perron test failed: " * sprint(showerror, e))
    end
    try
        llc = test_llc(X; lags=lags, trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Levin-Lin-Chu test failed: " * sprint(showerror, e))
    end
    try
        ips = test_ips(X; lags=lags, trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Im-Pesaran-Shin test failed: " * sprint(showerror, e))
    end
    try
        breit = test_breitung(X; trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Breitung test failed: " * sprint(showerror, e))
    end
    try
        fish = test_fisher_panel(X; base=:adf, combine=:mw, lags=lags, trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Fisher test failed: " * sprint(showerror, e))
    end
    try
        had = test_hadri(X; trend=:constant)
    catch e
        (_is_numerical_fallback_error(e) || e isa ArgumentError || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
        push!(errors, "Hadri test failed: " * sprint(showerror, e))
    end
    return PanelUnitRootSummary(panic, cips, mp, llc, ips, breit, fish, had, errors)
end

"""
    panel_unit_root_summary(X; r=:auto, lags=:auto) -> PanelUnitRootSummary
    panel_unit_root_summary(io::IO, X; r=:auto, lags=:auto) -> PanelUnitRootSummary

Run the full panel unit-root battery (eight tests): first-generation
LLC, IPS, Breitung, Fisher, Hadri; second-generation PANIC (Bai-Ng 2004),
Pesaran CIPS (2007), and Moon-Perron (2004). Returns a
[`PanelUnitRootSummary`](@ref). Pass an `io` first argument to also print the battery.

# Arguments
- `X::AbstractMatrix`: Panel data (T × N)

# Keyword Arguments
- `var::Union{Int,Symbol,String}=1`: Variable selector when called on a [`PanelData`](@ref)
- `r::Union{Int,Symbol}=:auto`: Number of factors for PANIC and Moon-Perron (`:auto` for IC selection)
- `lags::Union{Int,Symbol}=:auto`: Number of lags for CIPS and ADF-based tests (`:auto` for automatic selection)

# Examples
```julia
X = randn(100, 20)
s = panel_unit_root_summary(X; r=1)
```
"""
function panel_unit_root_summary(X::AbstractMatrix; r::Union{Int,Symbol}=:auto,
                                  lags::Union{Int,Symbol}=:auto)
    return _build_panel_unit_root_summary(X; r=r, lags=lags)
end

function panel_unit_root_summary(io::IO, X::AbstractMatrix; r::Union{Int,Symbol}=:auto,
                                  lags::Union{Int,Symbol}=:auto)
    s = _build_panel_unit_root_summary(X; r=r, lags=lags)
    show(io, s)
    return s
end

function Base.show(io::IO, s::PanelUnitRootSummary)
    if get(io, :compact, false)
        n_ok = count(!isnothing, (s.llc, s.ips, s.breitung, s.fisher, s.hadri,
                                  s.panic, s.cips, s.moon_perron))
        print(io, "PanelUnitRootSummary($n_ok tests, $(length(s.errors)) errors)")
        return nothing
    end
    tests = Any[
        s.llc, s.ips, s.breitung, s.fisher, s.hadri,
        s.panic, s.cips, s.moon_perron,
    ]
    spec = Any[
        "Tests completed" count(!isnothing, tests);
        "Errors"          length(s.errors);
    ]
    _pretty_table(io, spec;
        title="Panel Unit Root Test Battery",
        column_labels=["", ""],
        alignment=[:l, :r])
    for t in tests
        t !== nothing && show(io, t)
    end
    for e in s.errors
        _show_note(io, string(e))
    end
    return nothing
end

# PanelData dispatch
function panel_unit_root_summary(pd::PanelData; var=nothing, kwargs...)
    X = _panel_to_matrix(pd; var=var)
    panel_unit_root_summary(X; kwargs...)
end
