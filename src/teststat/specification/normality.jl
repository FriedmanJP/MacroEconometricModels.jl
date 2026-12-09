# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Multivariate normality tests for VAR residuals.

Implements Jarque-Bera (multivariate), Mardia skewness/kurtosis,
Doornik-Hansen, Henze-Zirkler, and a convenience suite that runs all tests.

References:
- Jarque, C. M. & Bera, A. K. (1980). "Efficient tests for normality."
- Mardia, K. V. (1970). "Measures of multivariate skewness and kurtosis."
- Doornik, J. A. & Hansen, H. (2008). "An omnibus test for univariate and multivariate normality."
- Henze, N. & Zirkler, B. (1990). "A class of invariant consistent tests for multivariate normality."
- Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis.
"""


# =============================================================================
# Result Types
# =============================================================================

"""
    NormalityTestResult{T} <: AbstractNormalityTest

Result of a multivariate normality test.

# Fields
- `test_name::Symbol`: `:jarque_bera`, `:mardia_skewness`, `:mardia_kurtosis`, `:doornik_hansen`, or `:henze_zirkler`
- `statistic::T`: test statistic
- `pvalue::T`: p-value
- `df::Int`: degrees of freedom (for chi-squared tests)
- `n_vars::Int`: number of variables
- `n_obs::Int`: number of observations
- `components::Union{Nothing, Vector{T}}`: per-component statistics (for component-wise tests)
- `component_pvalues::Union{Nothing, Vector{T}}`: per-component p-values
"""
struct NormalityTestResult{T<:AbstractFloat} <: AbstractNormalityTest
    test_name::Symbol
    statistic::T
    pvalue::T
    df::Int
    n_vars::Int
    n_obs::Int
    components::Union{Nothing, Vector{T}}
    component_pvalues::Union{Nothing, Vector{T}}
end

function Base.show(io::IO, r::NormalityTestResult{T}) where {T}
    dist_lbl = r.df > 0 ? (r.test_name === :mardia_kurtosis ? "N(0,1)" : "χ²($(r.df))") :
               "Log-normal approx."
    extra = r.df > 0 ? Pair{String,Any}["Degrees of freedom" => r.df] : Pair{String,Any}[]
    _hypothesis_test_table(io, "Normality Test: $(_label(r.test_name))";
        h0 = "Residuals are multivariate normal",
        h1 = "Residuals are non-normal",
        spec_rows = Pair{String,Any}[
            "Variables" => r.n_vars,
            "Observations" => r.n_obs,
        ],
        statistic = r.statistic,
        stat_label = "Test Statistic",
        dist_label = dist_lbl,
        pvalue = r.pvalue,
        extra_rows = extra,
        reject_direction = :greater,
    )
end

# StatsAPI interface
StatsAPI.pvalue(r::NormalityTestResult) = r.pvalue

"""
    NormalityTestSuite{T}

Collection of normality test results from [`normality_summary`](@ref).

# Fields
- `results::Vector{NormalityTestResult{T}}`: individual test results
- `residuals::Matrix{T}`: the residual matrix tested
- `n_vars::Int`: number of variables
- `n_obs::Int`: number of observations
"""
struct NormalityTestSuite{T<:AbstractFloat}
    results::Vector{NormalityTestResult{T}}
    residuals::Matrix{T}
    n_vars::Int
    n_obs::Int
end

# Disambiguate the two Jarque–Bera rows in the suite (multivariate vs component-wise). (V09/T174)
function _normality_test_label(r::NormalityTestResult)
    base = _label(r.test_name)
    r.test_name == :jarque_bera || return base
    return base * (r.components === nothing ? " (multivariate)" : " (component-wise)")
end

function Base.show(io::IO, s::NormalityTestSuite{T}) where {T}
    data = Matrix{Any}(undef, length(s.results), 4)
    for (i, r) in enumerate(s.results)
        stars = _significance_stars(r.pvalue)
        data[i, 1] = _normality_test_label(r)
        data[i, 2] = isempty(stars) ? _fmt(r.statistic) : string(_fmt(r.statistic), " ", stars)
        data[i, 3] = _format_pvalue(r.pvalue)
        data[i, 4] = _graded_test_conclusion(pvalue=r.pvalue)
    end
    _pretty_table(io, data;
        title = "Multivariate Normality Test Suite (n=$(s.n_obs), k=$(s.n_vars))",
        column_labels = ["Test", "Statistic", "P-value", "Conclusion"],
        alignment = [:l, :r, :r, :l],
    )
    _show_note(io, "H₀: Residuals are multivariate normal | H₁: Residuals are non-normal | *** p<0.01, ** p<0.05, * p<0.10")
end

# =============================================================================
# Internal Helpers
# =============================================================================

"""Standardize residuals: Z = P⁻¹ U where Σ = PP'."""
function _standardize_residuals(U::Matrix{T}, Sigma::Matrix{T}) where {T<:AbstractFloat}
    L = safe_cholesky(Sigma)
    (robust_inv(Matrix(L)) * U')'
end

"""Compute Mahalanobis distances: d²ᵢ = uᵢ' Σ⁻¹ uᵢ."""
function _mahalanobis_distances(U::Matrix{T}, Sigma::Matrix{T}) where {T<:AbstractFloat}
    Sigma_inv = robust_inv(Sigma)
    n = size(U, 1)
    d = Vector{T}(undef, n)
    @inbounds for i in 1:n
        u = @view U[i, :]
        d[i] = dot(u, Sigma_inv * u)
    end
    d
end

"""Multivariate skewness: b₁,ₖ = (1/T²) Σᵢⱼ (uᵢ' Σ⁻¹ uⱼ)³."""
function _multivariate_skewness(U::Matrix{T}, Sigma::Matrix{T}) where {T<:AbstractFloat}
    n = size(U, 1)
    Sigma_inv = robust_inv(Sigma)
    V = U * Sigma_inv  # T × k
    G = V * U'         # T × T: G[i,j] = uᵢ' Σ⁻¹ uⱼ
    sum(G .^ 3) / n^2
end

"""Multivariate kurtosis: b₂,ₖ = (1/T) Σᵢ (uᵢ' Σ⁻¹ uᵢ)²."""
function _multivariate_kurtosis(U::Matrix{T}, Sigma::Matrix{T}) where {T<:AbstractFloat}
    d = _mahalanobis_distances(U, Sigma)
    mean(d .^ 2)
end

"""Doornik-Hansen transformation of skewness and kurtosis (Bowman-Shenton)."""
function _doornik_hansen_transform(skew::T, kurt::T, n_obs::Int) where {T<:AbstractFloat}
    n = T(n_obs)

    # Transform skewness
    beta = T(3) * (n^2 + T(27) * n - T(70)) * (n + T(1)) * (n + T(3)) /
           ((n - T(2)) * (n + T(5)) * (n + T(7)) * (n + T(9)))
    w2 = -T(1) + sqrt(T(2) * (beta - T(1)))
    delta = T(1) / sqrt(log(sqrt(w2)))
    y = skew * sqrt((w2 - T(1)) * (n + T(1)) * (n + T(3)) / (T(12) * (n - T(2))))
    z1 = delta * log(y + sqrt(y^2 + T(1)))

    # Transform kurtosis
    delta_kurt = (n - T(3)) * (n + T(1)) * (n^2 + T(15) * n - T(4))
    a = (n - T(2)) * (n + T(5)) * (n + T(7)) * (n^2 + T(27) * n - T(70)) / (T(6) * delta_kurt)
    c = (n - T(7)) * (n + T(5)) * (n + T(7)) * (n^2 + T(2) * n - T(5)) / (T(6) * delta_kurt)
    alpha = a + c * skew^2
    chi = T(2) * (kurt - T(1) - skew^2) * alpha
    chi = max(chi, eps(T))  # avoid negative
    z2 = (cbrt(chi / (T(2) * alpha)) - T(1) + T(1) / (T(9) * alpha)) * sqrt(T(9) * alpha)

    (z1, z2)
end

# =============================================================================
# Public API: Jarque-Bera Test
# =============================================================================

"""
    test_jarque_bera(model::VARModel; method=:multivariate) -> NormalityTestResult
    test_jarque_bera(U::AbstractMatrix; method=:multivariate) -> NormalityTestResult

Multivariate Jarque-Bera test for normality of VAR residuals.

# Keyword Arguments
- `method::Symbol=:multivariate`: Test variant — `:multivariate` (joint test based on multivariate skewness and kurtosis, Lütkepohl 2005) or `:component` (component-wise univariate JB tests on standardized residuals)

# References
- Jarque, C. M., & Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255–259.
- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*, §4.5.
"""
function test_jarque_bera(U::AbstractMatrix{<:Real}; method::Symbol=:multivariate)
    Uf = Matrix{Float64}(U)
    T_obs, k = size(Uf)
    Sigma = cov(Uf)

    if method == :component
        Z = _standardize_residuals(Uf, Sigma)
        comp_stats = Float64[]
        comp_pvals = Float64[]
        for j in 1:k
            z = @view Z[:, j]
            s = mean(z .^ 3)
            kk = mean(z .^ 4) - 3.0
            jb = T_obs * (s^2 / 6.0 + kk^2 / 24.0)
            push!(comp_stats, jb)
            push!(comp_pvals, 1.0 - cdf(Chisq(2), jb))
        end
        stat = sum(comp_stats)
        pval = 1.0 - cdf(Chisq(2k), stat)
        return NormalityTestResult{Float64}(:jarque_bera, stat, pval, 2k, k, T_obs,
                                            comp_stats, comp_pvals)
    else
        # Multivariate JB (Lütkepohl 2005, Eq. 4.5.1)
        b1 = _multivariate_skewness(Uf, Sigma)
        b2 = _multivariate_kurtosis(Uf, Sigma)
        lambda_s = T_obs * b1 / 6.0
        lambda_k = T_obs * (b2 - k * (k + 2))^2 / (24.0 * k)
        stat = lambda_s + lambda_k
        df_val = k * (k + 1) ÷ 2 + 1   # skewness dof + kurtosis dof
        # Standard: 2k degrees of freedom (k for skewness, k for kurtosis)
        df_val = 2k
        pval = 1.0 - cdf(Chisq(df_val), stat)
        return NormalityTestResult{Float64}(:jarque_bera, stat, pval, df_val, k, T_obs,
                                            nothing, nothing)
    end
end

function test_jarque_bera(model::VARModel; method::Symbol=:multivariate)
    test_jarque_bera(model.U; method=method)
end

# =============================================================================
# Public API: Mardia Test
# =============================================================================

"""
    test_mardia(model::VARModel; type=:both) -> NormalityTestResult
    test_mardia(U::AbstractMatrix; type=:both) -> NormalityTestResult

Mardia's tests for multivariate normality based on multivariate skewness and kurtosis.

Under H₀: T·b₁,ₖ/6 ~ χ²(k(k+1)(k+2)/6), (b₂,ₖ - k(k+2)) / √(8k(k+2)/T) ~ N(0,1).

# Keyword Arguments
- `type::Symbol=:both`: Component to test — `:skewness` (multivariate skewness ``b_{1,k}``), `:kurtosis` (multivariate kurtosis ``b_{2,k}``), or `:both` (combined test)

# References
- Mardia, K. V. (1970). Measures of multivariate skewness and kurtosis with applications. *Biometrika*, 57(3), 519–530.
"""
function test_mardia(U::AbstractMatrix{<:Real}; type::Symbol=:both)
    Uf = Matrix{Float64}(U)
    T_obs, k = size(Uf)
    Sigma = cov(Uf)

    b1 = _multivariate_skewness(Uf, Sigma)
    b2 = _multivariate_kurtosis(Uf, Sigma)

    if type == :skewness
        stat = T_obs * b1 / 6.0
        df_val = k * (k + 1) * (k + 2) ÷ 6
        pval = 1.0 - cdf(Chisq(df_val), stat)
        return NormalityTestResult{Float64}(:mardia_skewness, stat, pval, df_val, k, T_obs,
                                            nothing, nothing)
    elseif type == :kurtosis
        z = (b2 - k * (k + 2)) / sqrt(8.0 * k * (k + 2) / T_obs)
        pval = 2.0 * (1.0 - cdf(Normal(), abs(z)))
        return NormalityTestResult{Float64}(:mardia_kurtosis, z, pval, 1, k, T_obs,
                                            nothing, nothing)
    else  # :both
        stat_s = T_obs * b1 / 6.0
        df_s = k * (k + 1) * (k + 2) ÷ 6
        z_k = (b2 - k * (k + 2)) / sqrt(8.0 * k * (k + 2) / T_obs)
        stat = stat_s + z_k^2
        df_val = df_s + 1
        pval = 1.0 - cdf(Chisq(df_val), stat)
        return NormalityTestResult{Float64}(:mardia_both, stat, pval, df_val, k, T_obs,
                                            [stat_s, z_k^2], [1.0 - cdf(Chisq(df_s), stat_s),
                                                               2.0 * (1.0 - cdf(Normal(), abs(z_k)))])
    end
end

function test_mardia(model::VARModel; type::Symbol=:both)
    test_mardia(model.U; type=type)
end

# =============================================================================
# Public API: Doornik-Hansen Test
# =============================================================================

"""
    test_doornik_hansen(model::VARModel) -> NormalityTestResult
    test_doornik_hansen(U::AbstractMatrix) -> NormalityTestResult

Doornik-Hansen omnibus test for multivariate normality.

Applies the Bowman-Shenton transformation to each component's skewness and kurtosis,
then sums z₁² + z₂² across components. Under H₀: DH ~ χ²(2k).

# References
- Doornik, J. A., & Hansen, H. (2008). An omnibus test for univariate and multivariate normality. *Oxford Bulletin of Economics and Statistics*, 70(s1), 927–939.
"""
function test_doornik_hansen(U::AbstractMatrix{<:Real})
    Uf = Matrix{Float64}(U)
    T_obs, k = size(Uf)
    Sigma = cov(Uf)
    Z = _standardize_residuals(Uf, Sigma)

    stat = 0.0
    comp_stats = Float64[]
    comp_pvals = Float64[]

    for j in 1:k
        z = @view Z[:, j]
        s = mean(z .^ 3)
        kk = mean(z .^ 4)
        z1, z2 = _doornik_hansen_transform(s, kk, T_obs)
        jj = z1^2 + z2^2
        push!(comp_stats, jj)
        push!(comp_pvals, 1.0 - cdf(Chisq(2), jj))
        stat += jj
    end

    df_val = 2k
    pval = 1.0 - cdf(Chisq(df_val), stat)
    NormalityTestResult{Float64}(:doornik_hansen, stat, pval, df_val, k, T_obs,
                                  comp_stats, comp_pvals)
end

function test_doornik_hansen(model::VARModel)
    test_doornik_hansen(model.U)
end

# =============================================================================
# Public API: Henze-Zirkler Test
# =============================================================================

"""
    test_henze_zirkler(model::VARModel) -> NormalityTestResult
    test_henze_zirkler(U::AbstractMatrix) -> NormalityTestResult

Henze-Zirkler test for multivariate normality based on the empirical characteristic function.

The test statistic is:
```math
T_{\\beta} = \\frac{1}{n} \\sum_{i,j} e^{-\\beta^2 D_{ij}/2} - 2(1+\\beta^2)^{-k/2} \\sum_i e^{-\\beta^2 d_i^2/(2(1+\\beta^2))} + n(1+2\\beta^2)^{-k/2}
```
where ``D_{ij} = (z_i - z_j)'(z_i - z_j)`` and ``d_i = z_i' z_i``.

# References
- Henze, N., & Zirkler, B. (1990). A class of invariant consistent tests for multivariate normality. *Communications in Statistics - Theory and Methods*, 19(10), 3595–3617.
"""
function test_henze_zirkler(U::AbstractMatrix{<:Real})
    Uf = Matrix{Float64}(U)
    T_obs, k = size(Uf)
    Sigma = cov(Uf)
    Z = _standardize_residuals(Uf, Sigma)

    # Bandwidth parameter (Henze & Zirkler 1990)
    beta = (1.0 / (2k)) * ((2.0 * k + 1.0) * T_obs / 4.0)^(1.0 / (k + 4))

    # Compute test statistic
    b2 = beta^2
    S1 = 0.0
    @inbounds for i in 1:T_obs, j in 1:T_obs
        diff = @view(Z[i, :]) .- @view(Z[j, :])
        D_ij = dot(diff, diff)
        S1 += exp(-b2 * D_ij / 2.0)
    end
    S1 /= T_obs

    S2 = 0.0
    @inbounds for i in 1:T_obs
        di2 = dot(@view(Z[i, :]), @view(Z[i, :]))
        S2 += exp(-b2 * di2 / (2.0 * (1.0 + b2)))
    end
    S2 *= 2.0 * (1.0 + b2)^(-k / 2.0)

    S3 = T_obs * (1.0 + 2.0 * b2)^(-k / 2.0)

    HZ = S1 - S2 + S3

    # Log-normal approximation for p-value (Henze & Zirkler 1990)
    wb = (1.0 + 2.0 * b2)^(-k / 2.0)
    a = 1.0 + 2.0 * b2
    mu = 1.0 - a^(-k / 2.0) * (1.0 + k * b2 / a + k * (k + 2) * b2^2 / (2.0 * a^2))
    si2_term1 = 2.0 * (1.0 + 4.0 * b2)^(-k / 2.0)
    si2_term2 = 2.0 * a^(-k) * (1.0 + 2.0 * k * b2^2 / a^2 + 3.0 * k * (k + 2) * b2^4 / (4.0 * a^4))
    si2_term3 = k * (k + 2) * b2^4 / (a^4)
    si2 = si2_term1 + si2_term2 - 4.0 * wb^2 * (1.0 + k * b2 / (2.0 * a) + k * (k + 2) * b2^2 / (4.0 * a^2))^2

    # Adjust for sample size
    si2 = max(si2, eps()) * 2.0 / T_obs
    mu_log = log(mu / sqrt(1.0 + si2 / mu^2))
    sigma_log = sqrt(log(1.0 + si2 / mu^2))

    if sigma_log > 0
        z = (log(max(HZ, eps())) - mu_log) / sigma_log
        pval = 1.0 - cdf(Normal(), z)
    else
        pval = HZ > mu ? 0.0 : 1.0
    end

    NormalityTestResult{Float64}(:henze_zirkler, HZ, pval, 0, k, T_obs, nothing, nothing)
end

function test_henze_zirkler(model::VARModel)
    test_henze_zirkler(model.U)
end

# =============================================================================
# Public API: Test Suite
# =============================================================================

"""
    normality_summary(model::VARModel) -> NormalityTestSuite
    normality_summary(U::AbstractMatrix)  -> NormalityTestSuite

Run all available multivariate normality tests and return a `NormalityTestSuite`.

Tests included:
1. Multivariate Jarque-Bera
2. Component-wise Jarque-Bera
3. Mardia skewness
4. Mardia kurtosis
5. Mardia combined
6. Doornik-Hansen
7. Henze-Zirkler
"""
function normality_summary(U::AbstractMatrix{<:Real})
    Uf = Matrix{Float64}(U)
    T_obs, k = size(Uf)

    results = NormalityTestResult{Float64}[
        test_jarque_bera(Uf; method=:multivariate),
        test_jarque_bera(Uf; method=:component),
        test_mardia(Uf; type=:skewness),
        test_mardia(Uf; type=:kurtosis),
        test_mardia(Uf; type=:both),
        test_doornik_hansen(Uf),
        test_henze_zirkler(Uf),
    ]

    NormalityTestSuite{Float64}(results, Uf, k, T_obs)
end

function normality_summary(model::VARModel)
    normality_summary(model.U)
end
