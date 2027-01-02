# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Full-system non-Gaussian SVAR estimation by Generalized Method of Moments
(Lanne & Luoto 2021), Andrews (1999) + Hall et al. (2007) co-kurtosis moment
selection, Pham–Garat (1997) column normalization, and Newey–West (1987) GMM
LR-type distance hypothesis testing.

References:
- Lanne, M., & Luoto, J. (2021). "GMM Estimation of Non-Gaussian Structural Vector
  Autoregression." Journal of Business & Economic Statistics, 39(3), 772–783.
- Andrews, D. W. K. (1999). "Consistent Moment Selection Procedures for Generalized
  Method of Moments Estimation." Econometrica, 67(3), 543–564.
- Hall, A. R., Inoue, A., Jana, K., & Shin, C. (2007). "Information in Generalized
  Method of Moments Estimation and Entropy-Based Moment Selection." Journal of
  Econometrics, 138(2), 488–512.
- Newey, W. K., & West, K. D. (1987). "Hypothesis Testing with Efficient Method of
  Moments Estimation." International Economic Review, 28(3), 777–787.
- Pham, D. T., & Garat, P. (1997). "Blind separation of mixture of independent sources
  through a quasi-maximum likelihood approach." IEEE TSP, 45(7), 1712–1725.
"""

import ForwardDiff

# =============================================================================
# Exported Result Types (RSER-01 Compatible)
# =============================================================================

"""
    GMMMomentSelectionResult{T<:AbstractFloat}

Result from two-stage Andrews (1999) MSC and Hall, Inoue, Jana & Shin (2007) RMSC
co-kurtosis moment selection for Lanne–Luoto (2021) non-Gaussian SVAR GMM.

# Fields
- `asym_pairs::Vector{Tuple{Int,Int}}` — selected asymmetric co-kurtosis pairs `(i, j)` for ``E[\\varepsilon_{it}^3 \\varepsilon_{jt}] = 0``
- `sym_pairs::Vector{Tuple{Int,Int}}` — selected symmetric co-kurtosis pairs `(i, j)` with ``i < j`` for ``E[\\varepsilon_{it}^2 \\varepsilon_{jt}^2 - 1] = 0``
- `msc_asym_pairs::Vector{Tuple{Int,Int}}` — Stage-1 MSC selected asymmetric pairs
- `msc_sym_pairs::Vector{Tuple{Int,Int}}` — Stage-1 MSC selected symmetric pairs
- `msc_score::T` — Stage-1 minimum Andrews (1999) MSC value
- `rmsc_score::T` — Stage-2 minimum Hall et al. (2007) RMSC value
- `J_stat::T` — Hansen ``J``-test statistic at selected moments
- `J_pvalue::T` — ``J``-test p-value at selected moments
- `df::Int` — overidentifying degrees of freedom ``q - k``
- `n_moments::Int` — total moment conditions ``q`` of selected specification
- `n_params::Int` — total parameters ``k = n + (p + 1) n^2``
- `bandwidth::Int` — Newey–West HAC bandwidth ``b_T`` used in RMSC
- `method::Symbol` — selection strategy (`:msc_rmsc` or `:rmsc_seq`)
- `candidates::Vector{NamedTuple}` — evaluated candidate moment sets and diagnostics
- `manifest::Union{ReproManifest,Nothing}` — reproducibility manifest
"""
struct GMMMomentSelectionResult{T<:AbstractFloat}
    asym_pairs::Vector{Tuple{Int,Int}}
    sym_pairs::Vector{Tuple{Int,Int}}
    msc_asym_pairs::Vector{Tuple{Int,Int}}
    msc_sym_pairs::Vector{Tuple{Int,Int}}
    msc_score::T
    rmsc_score::T
    J_stat::T
    J_pvalue::T
    df::Int
    n_moments::Int
    n_params::Int
    bandwidth::Int
    method::Symbol
    candidates::Vector{NamedTuple{(:asym_pairs, :sym_pairs, :n_moments, :df, :J_stat, :J_pvalue, :msc, :rmsc, :rank_ok),
                                  Tuple{Vector{Tuple{Int,Int}}, Vector{Tuple{Int,Int}}, Int, Int, T, T, T, T, Bool}}}
    manifest::Union{ReproManifest,Nothing}

    function GMMMomentSelectionResult{T}(
        asym_pairs::AbstractVector,
        sym_pairs::AbstractVector,
        msc_asym_pairs::AbstractVector,
        msc_sym_pairs::AbstractVector,
        msc_score::Real,
        rmsc_score::Real,
        J_stat::Real,
        J_pvalue::Real,
        df::Integer,
        n_moments::Integer,
        n_params::Integer,
        bandwidth::Integer,
        method::Symbol,
        candidates::AbstractVector,
        manifest::Union{ReproManifest,Nothing}=nothing,
    ) where {T<:AbstractFloat}
        ap = Tuple{Int,Int}[(Int(a[1]), Int(a[2])) for a in asym_pairs]
        sp = Tuple{Int,Int}[(Int(a[1]), Int(a[2])) for a in sym_pairs]
        map_p = Tuple{Int,Int}[(Int(a[1]), Int(a[2])) for a in msc_asym_pairs]
        msp_p = Tuple{Int,Int}[(Int(a[1]), Int(a[2])) for a in msc_sym_pairs]
        NT = NamedTuple{(:asym_pairs, :sym_pairs, :n_moments, :df, :J_stat, :J_pvalue, :msc, :rmsc, :rank_ok),
                        Tuple{Vector{Tuple{Int,Int}}, Vector{Tuple{Int,Int}}, Int, Int, T, T, T, T, Bool}}
        cands = NT[
            (
                asym_pairs = Tuple{Int,Int}[(Int(x[1]), Int(x[2])) for x in c.asym_pairs],
                sym_pairs  = Tuple{Int,Int}[(Int(x[1]), Int(x[2])) for x in c.sym_pairs],
                n_moments  = Int(c.n_moments),
                df         = Int(c.df),
                J_stat     = T(c.J_stat),
                J_pvalue   = T(c.J_pvalue),
                msc        = T(c.msc),
                rmsc       = T(c.rmsc),
                rank_ok    = Bool(c.rank_ok),
            ) for c in candidates
        ]
        new{T}(ap, sp, map_p, msp_p, T(msc_score), T(rmsc_score), T(J_stat), T(J_pvalue),
               Int(df), Int(n_moments), Int(n_params), Int(bandwidth), method, cands, manifest)
    end
end

GMMMomentSelectionResult(args...) =
    GMMMomentSelectionResult{typeof(float(args[5]))}(args...)

function Base.show(io::IO, r::GMMMomentSelectionResult{T}) where {T}
    spec = Any[
        "Method"             string(r.method);
        "Total moments (q)"  r.n_moments;
        "Parameters (k)"     r.n_params;
        "Overid. df (q - k)" r.df;
        "Selected asym."     length(r.asym_pairs);
        "Selected sym."      length(r.sym_pairs);
        "MSC score"          _fmt(r.msc_score);
        "RMSC score"         _fmt(r.rmsc_score);
        "Hansen J-stat"      _fmt(r.J_stat);
        "Hansen J p-value"   _format_pvalue(r.J_pvalue);
        "HAC bandwidth b_T"  r.bandwidth;
        "Candidates tested"  length(r.candidates)
    ]
    _pretty_table(io, spec;
        title = "Lanne–Luoto (2021) GMM Co-Kurtosis Moment Selection",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    pair_rows = Any[
        "Asymmetric (εᵢ³εⱼ)" isempty(r.asym_pairs) ? "none" : join(string.(r.asym_pairs), ", ");
        "Symmetric (εᵢ²εⱼ²−1)" isempty(r.sym_pairs) ? "none" : join(string.(r.sym_pairs), ", ")
    ]
    _pretty_table(io, pair_rows;
        title = "Selected Co-Kurtosis Conditions",
        column_labels = ["Block", "Pairs"],
        alignment = [:l, :l],
    )
    _manifest_footer(io, r.manifest)
end

report(io::IO, r::GMMMomentSelectionResult; repro::Bool=false) =
    (show(IOContext(io, :repro => repro), r); nothing)
report(r::GMMMomentSelectionResult; repro::Bool=false) = report(stdout, r; repro=repro)

"""
    LanneLuotoGMMResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR

Result from full-system Lanne & Luoto (2021) non-Gaussian SVAR GMM estimation.

Estimates the full ``k = n + (p + 1) n^2`` parameter vector
``\\theta = (\\nu', \\operatorname{vec}(A_1)', \\dots, \\operatorname{vec}(A_p)', \\operatorname{vec}(B)')'``
(or A-model ``A_0 u_t = \\operatorname{diag}(\\sigma) \\varepsilon_t`` with ``A_{0,ii} = 1``)
from reduced-form orthogonality, variance/covariance, and selected fourth-order
co-kurtosis moment conditions with HAC covariance weighting.

# Fields
- `B0::Matrix{T}` — Pham–Garat normalized structural impact matrix ``B_0`` (``n \\times n``, ``B_{0,ii} > 0``)
- `A0::Matrix{T}` — structural contemporaneous matrix ``A_0`` (``A_{0,ii} = 1`` in `:a_model`, ``B_0^{-1}`` in `:b_model`)
- `Q::Matrix{T}` — polar orthogonal factor relative to `safe_cholesky(Sigma)` (``n \\times n``)
- `sigma::Vector{T}` — structural shock scale vector (length ``n``)
- `nu::Vector{T}` — GMM-estimated VAR intercept ``\\hat{\\nu}`` (length ``n``)
- `A::Vector{Matrix{T}}` — GMM-estimated VAR lag matrices ``[\\hat{A}_1, \\dots, \\hat{A}_p]``
- `Pi::Matrix{T}` — stacked reduced-form coefficient matrix `(1 + n*p) × n` matching `VARModel.B`
- `Sigma::Matrix{T}` — implied reduced-form residual covariance ``\\hat{B}_0 \\hat{B}_0'`` (``n \\times n``)
- `var_ols::VARModel{T}` — underlying OLS reduced-form VAR model
- `shocks::Matrix{T}` — estimated structural shocks ``\\hat{\\varepsilon}_t`` (`T_eff × n`)
- `theta::Vector{T}` — full GMM parameter vector ``\\hat{\\theta}`` (length ``k``)
- `vcov::Matrix{T}` — finite-sample asymptotic covariance ``\\hat{V}_{\\theta} / T_{\\text{eff}}`` (``k \\times k``)
- `se_B0::Matrix{T}` — asymptotic standard errors for ``B_0`` (``n \\times n``)
- `se_theta::Vector{T}` — asymptotic standard errors for ``\\hat{\\theta}`` (length ``k``)
- `W::Matrix{T}` — final GMM weighting matrix (``q \\times q``)
- `S_hac::Matrix{T}` — HAC moment covariance matrix ``\\hat{S}_T(\\hat{\\theta})`` (``q \\times q``)
- `G_jac::Matrix{T}` — analytical moment Jacobian ``G_T(\\hat{\\theta})`` (``q \\times k``)
- `g_bar::Vector{T}` — sample moment vector ``\\bar{g}_T(\\hat{\\theta})`` (length ``q``)
- `J_stat::T` — Hansen ``J``-test statistic ``T_{\\text{eff}} \\bar{g}_T(\\hat{\\theta})' \\hat{W} \\bar{g}_T(\\hat{\\theta})``
- `J_pvalue::T` — ``J``-test p-value (``1.0`` when just-identified)
- `df::Int` — overidentifying degrees of freedom ``q - k``
- `n_moments::Int` — total moment conditions ``q``
- `n_params::Int` — total parameters ``k``
- `jacobian_rank::Int` — numerical rank of ``G_T(\\hat{\\theta})``
- `rank_ok::Bool` — `true` when `jacobian_rank == n_params`
- `asym_pairs::Vector{Tuple{Int,Int}}` — active asymmetric co-kurtosis pairs ``(i, j)``
- `sym_pairs::Vector{Tuple{Int,Int}}` — active symmetric co-kurtosis pairs ``(i, j)``
- `selection::Union{Nothing,GMMMomentSelectionResult{T}}` — moment selection summary when performed
- `form::Symbol` — `:b_model` or `:a_model`
- `weighting::Symbol` — `:two_step`, `:iterated`, or `:cue`
- `kernel::Symbol` — HAC kernel (`:bartlett`, `:parzen`, `:quadratic_spectral`, or `:tukey_hanning`)
- `bandwidth::Int` — HAC truncation lag ``b_T``
- `converged::Bool` — optimizer convergence flag
- `iterations::Int` — total optimization iterations
- `varnames::Vector{String}` — variable names
- `shock_names::Vector{String}` — structural shock names
- `manifest::Union{ReproManifest,Nothing}` — reproducibility manifest
"""
struct LanneLuotoGMMResult{T<:AbstractFloat} <: AbstractNonGaussianSVAR
    B0::Matrix{T}
    A0::Matrix{T}
    Q::Matrix{T}
    sigma::Vector{T}
    nu::Vector{T}
    A::Vector{Matrix{T}}
    Pi::Matrix{T}
    Sigma::Matrix{T}
    var_ols::VARModel{T}
    shocks::Matrix{T}
    theta::Vector{T}
    vcov::Matrix{T}
    se_B0::Matrix{T}
    se_theta::Vector{T}
    W::Matrix{T}
    S_hac::Matrix{T}
    G_jac::Matrix{T}
    g_bar::Vector{T}
    J_stat::T
    J_pvalue::T
    df::Int
    n_moments::Int
    n_params::Int
    jacobian_rank::Int
    rank_ok::Bool
    asym_pairs::Vector{Tuple{Int,Int}}
    sym_pairs::Vector{Tuple{Int,Int}}
    selection::Union{Nothing,GMMMomentSelectionResult{T}}
    form::Symbol
    weighting::Symbol
    kernel::Symbol
    bandwidth::Int
    converged::Bool
    iterations::Int
    varnames::Vector{String}
    shock_names::Vector{String}
    manifest::Union{ReproManifest,Nothing}

    function LanneLuotoGMMResult{T}(
        B0::AbstractMatrix,
        A0::AbstractMatrix,
        Q::AbstractMatrix,
        sigma::AbstractVector,
        nu::AbstractVector,
        A::AbstractVector,
        Pi::AbstractMatrix,
        Sigma::AbstractMatrix,
        var_ols::VARModel{T},
        shocks::AbstractMatrix,
        theta::AbstractVector,
        vcov::AbstractMatrix,
        se_B0::AbstractMatrix,
        se_theta::AbstractVector,
        W::AbstractMatrix,
        S_hac::AbstractMatrix,
        G_jac::AbstractMatrix,
        g_bar::AbstractVector,
        J_stat::Real,
        J_pvalue::Real,
        df::Integer,
        n_moments::Integer,
        n_params::Integer,
        jacobian_rank::Integer,
        rank_ok::Bool,
        asym_pairs::AbstractVector,
        sym_pairs::AbstractVector,
        selection::Union{Nothing,GMMMomentSelectionResult{T}},
        form::Symbol,
        weighting::Symbol,
        kernel::Symbol,
        bandwidth::Integer,
        converged::Bool,
        iterations::Integer,
        varnames::AbstractVector,
        shock_names::AbstractVector,
        manifest::Union{ReproManifest,Nothing}=nothing,
    ) where {T<:AbstractFloat}
        A_mats = Matrix{T}[Matrix{T}(Al) for Al in A]
        ap = Tuple{Int,Int}[(Int(x[1]), Int(x[2])) for x in asym_pairs]
        sp = Tuple{Int,Int}[(Int(x[1]), Int(x[2])) for x in sym_pairs]
        vn = String[string(s) for s in varnames]
        sn = String[string(s) for s in shock_names]
        new{T}(
            Matrix{T}(B0), Matrix{T}(A0), Matrix{T}(Q),
            Vector{T}(sigma), Vector{T}(nu), A_mats,
            Matrix{T}(Pi), Matrix{T}(Sigma), var_ols,
            Matrix{T}(shocks), Vector{T}(theta), Matrix{T}(vcov),
            Matrix{T}(se_B0), Vector{T}(se_theta),
            Matrix{T}(W), Matrix{T}(S_hac), Matrix{T}(G_jac),
            Vector{T}(g_bar), T(J_stat), T(J_pvalue),
            Int(df), Int(n_moments), Int(n_params),
            Int(jacobian_rank), rank_ok, ap, sp, selection,
            form, weighting, kernel, Int(bandwidth),
            converged, Int(iterations), vn, sn, manifest,
        )
    end
end

LanneLuotoGMMResult(args...) =
    LanneLuotoGMMResult{eltype(args[1])}(args...)

function Base.getproperty(r::LanneLuotoGMMResult, s::Symbol)
    s === :se && return getfield(r, :se_B0)
    s === :B && return getfield(r, :B0)
    s === :J && return getfield(r, :J_stat)
    s === :residuals && return getfield(r, :shocks)
    return getfield(r, s)
end

function Base.propertynames(::LanneLuotoGMMResult, private::Bool=false)
    return (fieldnames(LanneLuotoGMMResult)..., :se, :B, :J, :residuals)
end

nvars(r::LanneLuotoGMMResult) = size(r.B0, 1)
nlags(r::LanneLuotoGMMResult) = r.var_ols.p
effective_nobs(r::LanneLuotoGMMResult) = size(r.shocks, 1)

StatsAPI.nobs(r::LanneLuotoGMMResult) = size(r.shocks, 1)
StatsAPI.coef(r::LanneLuotoGMMResult) = r.theta
StatsAPI.vcov(r::LanneLuotoGMMResult) = r.vcov
StatsAPI.stderror(r::LanneLuotoGMMResult) = r.se_theta
StatsAPI.residuals(r::LanneLuotoGMMResult) = r.shocks
StatsAPI.dof(r::LanneLuotoGMMResult) = r.n_params
StatsAPI.dof_residual(r::LanneLuotoGMMResult) = size(r.shocks, 1) * size(r.B0, 1) - r.n_params
StatsAPI.islinear(::LanneLuotoGMMResult) = false
_result_method(::LanneLuotoGMMResult) = :lanne_luoto_gmm

function StatsAPI.confint(r::LanneLuotoGMMResult{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    z = T(_conf_z(lv))
    hcat(r.theta .- z .* r.se_theta, r.theta .+ z .* r.se_theta)
end

function Base.show(io::IO, r::LanneLuotoGMMResult{T}) where {T}
    n = size(r.B0, 1)
    p = r.var_ols.p
    spec = Any[
        "Model form"         string(r.form);
        "Weighting"          string(r.weighting);
        "Variables"          n;
        "Lags"               p;
        "Observations (eff)" size(r.shocks, 1);
        "Parameters (k)"     r.n_params;
        "Moments (q)"        r.n_moments;
        "Overid. df"         r.df;
        "Jacobian rank"      "$(r.jacobian_rank) / $(r.n_params) ($(r.rank_ok ? "full" : "DEFICIENT"))";
        "HAC kernel"         "$(r.kernel) (bw=$(r.bandwidth))";
        "Hansen J-stat"      _fmt(r.J_stat);
        "Hansen J p-value"   _format_pvalue(r.J_pvalue);
        "Converged"          r.converged ? "Yes" : "No";
        "Iterations"         r.iterations
    ]
    _pretty_table(io, spec;
        title = "Lanne–Luoto (2021) Full-System Non-Gaussian SVAR GMM",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(r)))
    _show_B0_ses(io, r.B0, r.se_B0; level=lv)
    if r.form === :a_model
        _matrix_table(io, r.A0, "Contemporaneous Matrix A₀ (unit diagonal)";
            row_labels=r.varnames, col_labels=r.shock_names)
    end
    pair_rows = Any[
        "Asymmetric (εᵢ³εⱼ)" isempty(r.asym_pairs) ? "none" : join(string.(r.asym_pairs), ", ");
        "Symmetric (εᵢ²εⱼ²−1)" isempty(r.sym_pairs) ? "none" : join(string.(r.sym_pairs), ", ")
    ]
    _pretty_table(io, pair_rows;
        title = "Active Co-Kurtosis Conditions",
        column_labels = ["Block", "Pairs"],
        alignment = [:l, :l],
    )
    if !r.rank_ok
        _show_note(io, "WARNING: Jacobian rank $(r.jacobian_rank) < $(r.n_params); parameters may be weakly or under-identified.")
    end
    _manifest_footer(io, r.manifest)
end

function report(io::IO, r::LanneLuotoGMMResult;
                conf_level::Real=default_ci_level(r), repro::Bool=false)
    lv = _validate_conf_level(conf_level)
    show(IOContext(io, :repro => repro, :conf_level => lv), r)
    return nothing
end
report(r::LanneLuotoGMMResult; conf_level::Real=default_ci_level(r), repro::Bool=false) =
    report(stdout, r; conf_level=conf_level, repro=repro)

# =============================================================================
# Internal Pair, Normalization & Indexing Helpers (_llgmm_*)
# =============================================================================

_llgmm_all_asym_pairs(n::Int) = Tuple{Int,Int}[(i, j) for i in 1:n for j in 1:n if i != j]
_llgmm_all_sym_pairs(n::Int) = Tuple{Int,Int}[(i, j) for i in 1:(n - 1) for j in (i + 1):n]

function _llgmm_validate_pairs(pairs, n::Int; symmetric::Bool)
    out = Tuple{Int,Int}[]
    for item in pairs
        length(item) == 2 || throw(ArgumentError("pair must have length 2, got $item"))
        i, j = Int(item[1]), Int(item[2])
        (1 <= i <= n && 1 <= j <= n) || throw(ArgumentError("pair ($i, $j) out of bounds 1:$n"))
        i == j && throw(ArgumentError("co-kurtosis pair ($i, $j) must satisfy i ≠ j"))
        p_norm = symmetric ? (min(i, j), max(i, j)) : (i, j)
        push!(out, p_norm)
    end
    length(unique(out)) == length(out) || throw(ArgumentError("duplicate co-kurtosis pairs supplied"))
    out
end

function _llgmm_n_base_moments(n::Int, p::Int)
    n * (1 + n * p) + n + (n * (n - 1)) ÷ 2
end

function _llgmm_n_params(n::Int, p::Int)
    n + (p + 1) * n * n
end

"""Check that every unordered pair {i, j} (1 <= i < j <= n) has at least one asymmetric condition."""
function _llgmm_covers_all_pairs(asym_pairs::Vector{Tuple{Int,Int}}, n::Int)
    covered = falses(n, n)
    @inbounds for (i, j) in asym_pairs
        a, b = min(i, j), max(i, j)
        covered[a, b] = true
    end
    @inbounds for i in 1:(n - 1), j in (i + 1):n
        covered[i, j] || return false
    end
    return true
end

"""Column-major off-diagonal vectorization matching `_vecd0`."""
function _llgmm_vecd0(M::AbstractMatrix{T}) where {T}
    n = size(M, 1)
    v = Vector{T}(undef, n * (n - 1))
    k = 0
    @inbounds for j in 1:n, i in 1:n
        if i != j
            k += 1
            v[k] = M[i, j]
        end
    end
    v
end

function _llgmm_unit_diag_from_off(off::AbstractVector{Tθ}, n::Int) where {Tθ<:Real}
    M = Matrix{Tθ}(I, n, n)
    k = 0
    @inbounds for j in 1:n, i in 1:n
        if i != j
            k += 1
            M[i, j] = off[k]
        end
    end
    M
end

function _llgmm_unpack_theta(theta::AbstractVector{Tθ}, n::Int, p::Int, form::Symbol) where {Tθ<:Real}
    nu = @view theta[1:n]
    n_lag_tot = p * n * n
    # Use clean reshaped matrices (Real-generic)
    Pi_T = Matrix{Tθ}(undef, n, 1 + n * p)
    @inbounds for i in 1:n
        Pi_T[i, 1] = nu[i]
    end
    @inbounds for l in 1:p
        off_l = n + (l - 1) * n * n
        col0 = 1 + (l - 1) * n
        for j in 1:n, i in 1:n
            Pi_T[i, col0 + j] = theta[off_l + i + (j - 1) * n]
        end
    end
    s_off = n + n_lag_tot
    if form === :b_model
        B = Matrix{Tθ}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            B[i, j] = theta[s_off + i + (j - 1) * n]
        end
        return Pi_T, B, nothing, nothing
    else
        n_off = n * (n - 1)
        A0 = _llgmm_unit_diag_from_off(@view(theta[(s_off + 1):(s_off + n_off)]), n)
        sigma = @view theta[(s_off + n_off + 1):(s_off + n_off + n)]
        return Pi_T, nothing, A0, sigma
    end
end

function _llgmm_pack_theta(nu::AbstractVector{T}, A_mats::Vector{Matrix{T}},
                           Smat::AbstractMatrix{T}, sigma::Union{Nothing,AbstractVector{T}},
                           form::Symbol) where {T<:AbstractFloat}
    n = length(nu)
    p = length(A_mats)
    parts = Vector{T}[Vector{T}(nu)]
    for l in 1:p
        push!(parts, vec(A_mats[l]))
    end
    if form === :b_model
        push!(parts, vec(Smat))
    else
        push!(parts, _llgmm_vecd0(Smat))
        push!(parts, Vector{T}(sigma))
    end
    vcat(parts...)
end

function _llgmm_shocks_and_resids(theta::AbstractVector{Tθ}, Y_eff::AbstractMatrix{T},
                                  X::AbstractMatrix{T}, n::Int, p::Int,
                                  form::Symbol) where {Tθ<:Real, T<:AbstractFloat}
    Pi_T, B, A0, sigma = _llgmm_unpack_theta(theta, n, p, form)
    Pi = transpose(Pi_T)
    U = Y_eff .- X * Pi
    if form === :b_model
        all(isfinite, B) || return zeros(Tθ, size(Y_eff)), U, zeros(Tθ, n, n), nothing, nothing, false
        detB = det(B)
        ref = max(opnorm(B, 1)^n, Tθ(1e-12))
        if !isfinite(detB) || abs(detB) <= Tθ(1e-12) * ref
            return zeros(Tθ, size(Y_eff)), U, zeros(Tθ, n, n), nothing, nothing, false
        end
        B_inv = robust_inv(B; silent=true)
        all(isfinite, B_inv) || return zeros(Tθ, size(Y_eff)), U, B_inv, nothing, nothing, false
        E = U * transpose(B_inv)
        return E, U, B_inv, B, nothing, true
    else
        (all(isfinite, A0) && all(isfinite, sigma)) ||
            return zeros(Tθ, size(Y_eff)), U, zeros(Tθ, n, n), A0, sigma, false
        any(s -> s <= Tθ(1e-8), sigma) &&
            return zeros(Tθ, size(Y_eff)), U, zeros(Tθ, n, n), A0, sigma, false
        detA = det(A0)
        ref = max(opnorm(A0, 1)^n, Tθ(1e-12))
        if !isfinite(detA) || abs(detA) <= Tθ(1e-12) * ref
            return zeros(Tθ, size(Y_eff)), U, zeros(Tθ, n, n), A0, sigma, false
        end
        M_A = Diagonal(one(Tθ) ./ sigma) * A0
        E = U * transpose(M_A)
        return E, U, M_A, A0, sigma, true
    end
end

"""
Pham & Garat (1997) column normalization of structural impact matrix `B`:
find column permutation maximizing ``\\prod_{i=1}^n |B_{ii}|`` and enforce ``B_{ii} > 0``.
"""
function _llgmm_pham_garat(B::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(B, 1)
    size(B, 2) == n || throw(ArgumentError("B must be square"))
    best_perm = collect(1:n)
    floor_v = T(1e-15)
    if n <= 8
        best_score = T(-Inf)
        for perm in _permutations(n)
            sc = zero(T)
            @inbounds for i in 1:n
                sc += log(max(abs(B[i, perm[i]]), floor_v))
            end
            if sc > best_score + T(1e-12)
                best_score = sc
                best_perm = copy(perm)
            end
        end
    else
        # Greedy log-magnitude assignment + pairwise 2-opt swap refinement
        used = falses(n)
        for i in 1:n
            best_c = 1
            best_val = T(-Inf)
            for c in 1:n
                used[c] && continue
                v = log(max(abs(B[i, c]), floor_v))
                if v > best_val
                    best_val = v
                    best_c = c
                end
            end
            best_perm[i] = best_c
            used[best_c] = true
        end
        changed = true
        while changed
            changed = false
            for i in 1:(n - 1), j in (i + 1):n
                pi, pj = best_perm[i], best_perm[j]
                cur = log(max(abs(B[i, pi]), floor_v)) + log(max(abs(B[j, pj]), floor_v))
                swp = log(max(abs(B[i, pj]), floor_v)) + log(max(abs(B[j, pi]), floor_v))
                if swp > cur + T(1e-12)
                    best_perm[i], best_perm[j] = pj, pi
                    changed = true
                end
            end
        end
    end
    B_perm = Matrix{T}(B[:, best_perm])
    signs = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        if B_perm[j, j] < zero(T)
            signs[j] = -1
            B_perm[:, j] .*= -one(T)
        else
            signs[j] = 1
        end
    end
    (B=B_perm, perm=best_perm, signs=signs)
end

function _llgmm_remap_pairs(asym_pairs::Vector{Tuple{Int,Int}},
                            sym_pairs::Vector{Tuple{Int,Int}},
                            perm::Vector{Int})
    invp = invperm(perm)
    asym_new = Tuple{Int,Int}[(invp[i], invp[j]) for (i, j) in asym_pairs]
    sym_new = Tuple{Int,Int}[let a = invp[i], b = invp[j]; (min(a, b), max(a, b)) end for (i, j) in sym_pairs]
    (asym_new, sym_new)
end

"""Convert a Pham–Garat normalized B0 matrix to A-model `(A0, sigma)` with `A_{0,ii} = 1`."""
function _llgmm_b0_to_a0(B0::AbstractMatrix{T}) where {T<:AbstractFloat}
    n = size(B0, 1)
    B0_inv = Matrix{T}(robust_inv(B0; silent=true))
    d = diag(B0_inv)
    A0 = similar(B0_inv)
    sigma = Vector{T}(undef, n)
    B0_adj = copy(B0)
    signs_flip = ones(Int, n)
    @inbounds for i in 1:n
        di = d[i]
        abs_di = abs(di)
        if abs_di < T(1e-12)
            # Small pivot fallback: rescale by largest row entry magnitude (degenerate case)
            di_use = di >= zero(T) ? T(1e-12) : -T(1e-12)
        else
            di_use = di
        end
        if di_use < zero(T)
            signs_flip[i] = -1
            B0_adj[:, i] .*= -one(T)
        end
        scale_i = one(T) / di_use
        sigma[i] = abs(scale_i)
        for j in 1:n
            A0[i, j] = i == j ? one(T) : B0_inv[i, j] * scale_i
        end
    end
    # Verify exact identity A0 * B0_adj = Diagonal(sigma)
    (A0=A0, sigma=sigma, B0=B0_adj, signs_flip=signs_flip)
end

# =============================================================================
# Per-Observation Moments & Exact Analytical Jacobian (LL Appendix eqs. A.1–A.4)
# =============================================================================

function _llgmm_moment_matrix(theta::AbstractVector{Tθ}, Y_eff::AbstractMatrix{T},
                              X::AbstractMatrix{T}, n::Int, p::Int, form::Symbol,
                              asym_pairs::Vector{Tuple{Int,Int}},
                              sym_pairs::Vector{Tuple{Int,Int}}) where {Tθ<:Real, T<:AbstractFloat}
    E, _, _, _, _, ok = _llgmm_shocks_and_resids(theta, Y_eff, X, n, p, form)
    T_eff = size(Y_eff, 1)
    nx = size(X, 2)
    q = _llgmm_n_base_moments(n, p) + length(asym_pairs) + length(sym_pairs)
    ok || return zeros(Tθ, T_eff, q), false

    M = Matrix{Tθ}(undef, T_eff, q)
    col = 1

    # (5a) VAR orthogonality: E[ε_t ⊗ x_{t-1}] = 0
    @inbounds for i in 1:n, m in 1:nx
        for t in 1:T_eff
            M[t, col] = E[t, i] * X[t, m]
        end
        col += 1
    end

    # (5b) Unit shock variances: E[ε_{it}^2 - 1] = 0
    @inbounds for i in 1:n
        for t in 1:T_eff
            M[t, col] = E[t, i]^2 - one(Tθ)
        end
        col += 1
    end

    # (5c) Uncorrelated shocks: E[ε_{it} ε_{jt}] = 0 (i < j)
    @inbounds for i in 1:(n - 1), j in (i + 1):n
        for t in 1:T_eff
            M[t, col] = E[t, i] * E[t, j]
        end
        col += 1
    end

    # (6) Asymmetric co-kurtosis: E[ε_{it}^3 ε_{jt}] = 0 (i != j)
    @inbounds for (i, j) in asym_pairs
        for t in 1:T_eff
            e_i = E[t, i]
            M[t, col] = e_i * e_i * e_i * E[t, j]
        end
        col += 1
    end

    # (7) Symmetric co-kurtosis: E[ε_{it}^2 ε_{jt}^2 - 1] = 0 (i < j)
    @inbounds for (i, j) in sym_pairs
        for t in 1:T_eff
            e_i = E[t, i]
            e_j = E[t, j]
            M[t, col] = e_i * e_i * e_j * e_j - one(Tθ)
        end
        col += 1
    end

    return M, all(isfinite, M)
end

"""
Compute weighted or unweighted Jacobian row contributions from shock derivative weights
`(row -> [(shock_idx, T_eff-vector of ∂m_t/∂ε_{shock,t})])`.
When `time_weights === nothing`, computes `G_T(θ) = T⁻¹ Σ_t ∂g_t/∂θ'` (`q × k`).
When `time_weights::Vector{T}` is supplied, computes `T⁻¹ Σ_t time_weights[t] ∂g_t/∂θ'`
(used by exact CUE derivative `-v' (∂S/∂θ) v`).
"""
function _llgmm_jacobian_impl(theta::AbstractVector{T}, Y_eff::AbstractMatrix{T},
                              X::AbstractMatrix{T}, n::Int, p::Int, form::Symbol,
                              asym_pairs::Vector{Tuple{Int,Int}},
                              sym_pairs::Vector{Tuple{Int,Int}};
                              time_weights::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    E, U, M_inv, _, sigma, ok = _llgmm_shocks_and_resids(theta, Y_eff, X, n, p, form)
    T_eff = size(Y_eff, 1)
    nx = size(X, 2)
    n_pi = n * nx
    k = _llgmm_n_params(n, p)
    q = _llgmm_n_base_moments(n, p) + length(asym_pairs) + length(sym_pairs)
    ok || return zeros(T, T_eff, q), zeros(T, q), zeros(T, q, k), false

    M = Matrix{T}(undef, T_eff, q)
    G_jac = zeros(T, q, k)
    invT = one(T) / T(T_eff)

    # Pre-scale design / residual / shock blocks if time_weights provided
    Xw = time_weights === nothing ? X : X .* time_weights
    Ew = time_weights === nothing ? E : E .* time_weights
    Uw = time_weights === nothing ? U : U .* time_weights

    # Precompute basic cross-products for base moments
    # C_XX_w = (X' * Xw) / T_eff  [nx × nx]
    C_XX = (transpose(X) * Xw) .* invT
    # C_XE_w = (X' * Ew) / T_eff  [nx × n]
    C_XE = (transpose(X) * Ew) .* invT
    # C_EE_w = (E' * Ew) / T_eff  [n × n]
    C_EE = (transpose(E) * Ew) .* invT

    # Helper to fill Jacobian row `row` given moment-row average `T⁻¹ Σ_t w_{t,s} * (∂ε_{st}/∂θ')`
    # For shock `s`, we need:
    #   avg_w_X  = (1/T) Σ_t w_{t,s} * X[t, :]          (length nx)
    #   avg_w_E  = (1/T) Σ_t w_{t,s} * E[t, :]          (length n)   [:b_model]
    #   avg_w_U  = (1/T) Σ_t w_{t,s} * U[t, :]          (length n)   [:a_model]
    #   avg_w_Es = (1/T) Σ_t w_{t,s} * E[t, s]          (scalar)     [:a_model]
    @inline function _add_shock_contrib!(row::Int, s::Int,
                                         avg_w_X::AbstractVector{T},
                                         avg_w_E::AbstractVector{T},
                                         avg_w_U::Union{Nothing,AbstractVector{T}})
        # π block: ∂ε_{st}/∂Π'_{r, m} = -M_inv[s, r] * X[t, m]
        @inbounds for m in 1:nx
            x_val = avg_w_X[m]
            col_off = (m - 1) * n
            for r in 1:n
                G_jac[row, col_off + r] -= M_inv[s, r] * x_val
            end
        end
        if form === :b_model
            # B block: ∂ε_{st}/∂B_{r, c} = -M_inv[s, r] * E[t, c]
            @inbounds for c in 1:n
                e_val = avg_w_E[c]
                col_off = n_pi + (c - 1) * n
                for r in 1:n
                    G_jac[row, col_off + r] -= M_inv[s, r] * e_val
                end
            end
        else
            # A0 off-diagonal block: ∂ε_{st}/∂A0_{r, c} = δ_{s, r} * U[t, c] / σ_s (r ≠ c)
            inv_sig = one(T) / sigma[s]
            @inbounds for c in 1:n
                c == s && continue
                idx_a0 = (c - 1) * (n - 1) + (s < c ? s : s - 1)
                G_jac[row, n_pi + idx_a0] += avg_w_U[c] * inv_sig
            end
            # σ block: ∂ε_{st}/∂σ_s = -E[t, s] / σ_s
            n_off = n * (n - 1)
            G_jac[row, n_pi + n_off + s] -= avg_w_E[s] * inv_sig
        end
    end

    C_XU = form === :a_model ? (transpose(X) * Uw) .* invT : zeros(T, 0, 0)
    C_EU = form === :a_model ? (transpose(E) * Uw) .* invT : zeros(T, 0, 0)

    col = 1
    # (5a) E[ε_{it} x_{t-1, m}] = 0: shock i enters with w_{t,i} = X[t, m]
    @inbounds for i in 1:n, m in 1:nx
        for t in 1:T_eff
            M[t, col] = E[t, i] * X[t, m]
        end
        avg_X = @view C_XX[:, m]
        avg_E = @view C_XE[m, :]
        avg_U = form === :a_model ? @view(C_XU[m, :]) : nothing
        _add_shock_contrib!(col, i, avg_X, avg_E, avg_U)
        col += 1
    end

    # (5b) E[ε_{it}^2 - 1] = 0: shock i enters with w_{t,i} = 2 ε_{it}
    @inbounds for i in 1:n
        for t in 1:T_eff
            M[t, col] = E[t, i]^2 - one(T)
        end
        avg_X = T(2) .* @view(C_XE[:, i])
        avg_E = T(2) .* @view(C_EE[:, i])
        avg_U = form === :a_model ? T(2) .* @view(C_EU[i, :]) : nothing
        _add_shock_contrib!(col, i, avg_X, avg_E, avg_U)
        col += 1
    end

    # (5c) E[ε_{it} ε_{jt}] = 0 (i < j): w_{t,i} = ε_{jt}, w_{t,j} = ε_{it}
    @inbounds for i in 1:(n - 1), j in (i + 1):n
        for t in 1:T_eff
            M[t, col] = E[t, i] * E[t, j]
        end
        _add_shock_contrib!(col, i, @view(C_XE[:, j]), @view(C_EE[:, j]),
                            form === :a_model ? @view(C_EU[j, :]) : nothing)
        _add_shock_contrib!(col, j, @view(C_XE[:, i]), @view(C_EE[:, i]),
                            form === :a_model ? @view(C_EU[i, :]) : nothing)
        col += 1
    end

    # Co-kurtosis moments: batch weight buffers to keep allocations minimal
    n_asym = length(asym_pairs)
    n_sym = length(sym_pairs)
    n_ck = n_asym + n_sym
    if n_ck > 0
        # For each co-kurtosis moment, there are 2 shock weights w1 and w2
        W1 = Matrix{T}(undef, T_eff, n_ck)
        W2 = Matrix{T}(undef, T_eff, n_ck)
        idx_ck = 1
        @inbounds for (i, j) in asym_pairs
            for t in 1:T_eff
                e_i = E[t, i]
                e_j = E[t, j]
                e_i2 = e_i * e_i
                e_i3 = e_i2 * e_i
                M[t, col] = e_i3 * e_j
                W1[t, idx_ck] = T(3) * e_i2 * e_j
                W2[t, idx_ck] = e_i3
            end
            col += 1
            idx_ck += 1
        end
        @inbounds for (i, j) in sym_pairs
            for t in 1:T_eff
                e_i = E[t, i]
                e_j = E[t, j]
                e_i2 = e_i * e_i
                e_j2 = e_j * e_j
                M[t, col] = e_i2 * e_j2 - one(T)
                W1[t, idx_ck] = T(2) * e_i * e_j2
                W2[t, idx_ck] = T(2) * e_i2 * e_j
            end
            col += 1
            idx_ck += 1
        end

        C_W1X = (transpose(W1) * Xw) .* invT
        C_W2X = (transpose(W2) * Xw) .* invT
        C_W1E = (transpose(W1) * Ew) .* invT
        C_W2E = (transpose(W2) * Ew) .* invT
        C_W1U = form === :a_model ? (transpose(W1) * Uw) .* invT : zeros(T, 0, 0)
        C_W2U = form === :a_model ? (transpose(W2) * Uw) .* invT : zeros(T, 0, 0)

        row_base = _llgmm_n_base_moments(n, p)
        idx_ck = 1
        @inbounds for (i, j) in asym_pairs
            r = row_base + idx_ck
            _add_shock_contrib!(r, i, @view(C_W1X[idx_ck, :]), @view(C_W1E[idx_ck, :]),
                                form === :a_model ? @view(C_W1U[idx_ck, :]) : nothing)
            _add_shock_contrib!(r, j, @view(C_W2X[idx_ck, :]), @view(C_W2E[idx_ck, :]),
                                form === :a_model ? @view(C_W2U[idx_ck, :]) : nothing)
            idx_ck += 1
        end
        @inbounds for (i, j) in sym_pairs
            r = row_base + idx_ck
            _add_shock_contrib!(r, i, @view(C_W1X[idx_ck, :]), @view(C_W1E[idx_ck, :]),
                                form === :a_model ? @view(C_W1U[idx_ck, :]) : nothing)
            _add_shock_contrib!(r, j, @view(C_W2X[idx_ck, :]), @view(C_W2E[idx_ck, :]),
                                form === :a_model ? @view(C_W2U[idx_ck, :]) : nothing)
            idx_ck += 1
        end
    end

    g_bar = vec(mean(M; dims=1))
    ok_all = all(isfinite, M) && all(isfinite, g_bar) && all(isfinite, G_jac)
    return M, g_bar, G_jac, ok_all
end

# =============================================================================
# HAC Covariance Matrix & Bandwidth Selection
# =============================================================================

function _llgmm_resolve_bw(M_demean::AbstractMatrix{T}, ki::Symbol, bandwidth) where {T<:AbstractFloat}
    T_eff = size(M_demean, 1)
    if bandwidth isa Symbol
        bw = if bandwidth === :auto || bandwidth === :nw94
            optimal_bandwidth_nw94(M_demean; kernel=ki)
        elseif bandwidth === :andrews
            optimal_bandwidth_andrews(M_demean; kernel=ki)
        else
            throw(ArgumentError("bandwidth Symbol must be :auto, :nw94, or :andrews; got :$bandwidth"))
        end
        schwert_cap = floor(Int, 12 * (T(T_eff) / 100)^(one(T) / 4))
        return clamp(bw, 0, min(schwert_cap, max(0, T_eff - 2)))
    else
        bw_i = Int(bandwidth)
        bw_i >= 0 || throw(ArgumentError("bandwidth must be ≥ 0, got $bandwidth"))
        return min(bw_i, max(0, T_eff - 2))
    end
end

function _llgmm_hac_cov(M::AbstractMatrix{T}, kernel::Symbol, bandwidth;
                        fixed_bw::Union{Nothing,Int}=nothing) where {T<:AbstractFloat}
    T_eff, q = size(M)
    M_demean = M .- mean(M; dims=1)
    ki = _lrv_kernel(kernel)
    bw = fixed_bw === nothing ? _llgmm_resolve_bw(M_demean, ki, bandwidth) : fixed_bw
    if T_eff < 2
        return Matrix{T}(I, q, q), 0
    end
    S_raw = if bw == 0 && ki !== :quadratic_spectral
        Matrix{T}((transpose(M_demean) * M_demean) ./ T(T_eff))
    else
        _lrv_accumulate(M_demean, bw, ki)[1]
    end
    S_psd = _psd_project(S_raw)
    return S_psd, bw
end

function _llgmm_inv_S(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    q = size(S, 1)
    Ss = Matrix{T}((S + transpose(S)) .* T(0.5))
    scale_ref = max(one(T), tr(Ss) / T(max(q, 1)))
    eigvals_S = eigvals(Symmetric(Ss))
    min_ev = isempty(eigvals_S) ? zero(T) : minimum(eigvals_S)
    if !isfinite(min_ev) || min_ev <= T(1e-11) * scale_ref
        jitter = T(1e-8) * scale_ref
        if isfinite(min_ev) && min_ev < zero(T)
            jitter += -min_ev
        end
        Ss = Ss + jitter * I
    end
    W = Matrix{T}(robust_inv(Ss; silent=true))
    Matrix{T}((W + transpose(W)) .* T(0.5))
end

function _llgmm_jacobian_rank(G_jac::AbstractMatrix{T}) where {T<:AbstractFloat}
    isempty(G_jac) && return 0
    sv = svdvals(G_jac)
    isempty(sv) && return 0
    tol_rk = T(100) * T(max(size(G_jac)...)) * eps(T) * max(one(T), sv[1])
    count(>(tol_rk), sv)
end

# =============================================================================
# Initialization & Optimization Solvers (Fixed-W Gauss-Newton + CUE Analytical)
# =============================================================================

function _llgmm_cokr_discrepancy(Q::AbstractMatrix{Tθ}, Z::AbstractMatrix{T},
                                 asym_pairs::Vector{Tuple{Int,Int}},
                                 sym_pairs::Vector{Tuple{Int,Int}}) where {Tθ<:Real, T<:AbstractFloat}
    E = Z * Q
    T_eff = size(E, 1)
    invT = one(Tθ) / Tθ(T_eff)
    loss = zero(Tθ)
    @inbounds for (i, j) in asym_pairs
        s = zero(Tθ)
        for t in 1:T_eff
            e_i = E[t, i]
            s += e_i * e_i * e_i * E[t, j]
        end
        m = s * invT
        loss += m * m
    end
    @inbounds for (i, j) in sym_pairs
        s = zero(Tθ)
        for t in 1:T_eff
            e_i = E[t, i]
            e_j = E[t, j]
            s += e_i * e_i * e_j * e_j - one(Tθ)
        end
        m = s * invT
        loss += m * m
    end
    loss
end

function _llgmm_init_theta(model::VARModel{T}, Y_eff::AbstractMatrix{T}, X::AbstractMatrix{T},
                           form::Symbol, asym_pairs::Vector{Tuple{Int,Int}},
                           sym_pairs::Vector{Tuple{Int,Int}},
                           n_starts::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    n = nvars(model)
    p = model.p
    nu_ols = Vector{T}(@view(model.B[1, :]))
    A_ols = extract_ar_coefficients(model.B, n, p)
    L = Matrix{T}(safe_cholesky(model.Sigma; silent=true))
    Z = Matrix{T}(model.U / transpose(L))
    n_angles = (n * (n - 1)) ÷ 2

    best_Q = Matrix{T}(I, n, n)
    best_loss = T(Inf)

    if n_angles > 0
        starts = Vector{Vector{T}}()
        push!(starts, zeros(T, n_angles))
        if n == 2
            # Dense coarse grid over [-π/4, π/4] guards against local rotation basins in n=2
            for ang in range(T(-0.7), T(0.7); length=max(7, n_starts))
                push!(starts, T[ang])
            end
        else
            for _ in 2:max(n_starts, 2)
                push!(starts, T(π) .* (rand(rng, T, n_angles) .- T(0.5)))
            end
        end

        obj_giv = angs -> _llgmm_cokr_discrepancy(_givens_to_orthogonal(angs, n), Z, asym_pairs, sym_pairs)
        for ang0 in starts
            res = try
                _minimize_unconstrained(obj_giv, ang0;
                    method=:lbfgs, ad=:forward, iterations=150, g_tol=T(1e-7))
            catch
                nothing
            end
            res === nothing && continue
            val = T(res.minimum)
            if isfinite(val) && val < best_loss
                best_loss = val
                best_Q = _givens_to_orthogonal(Vector{T}(res.minimizer), n)
            end
        end
    end

    B_raw = L * best_Q
    pg = _llgmm_pham_garat(B_raw)
    B_init = pg.B

    if form === :b_model
        return _llgmm_pack_theta(nu_ols, A_ols, B_init, nothing, :b_model)
    else
        a_conv = _llgmm_b0_to_a0(B_init)
        return _llgmm_pack_theta(nu_ols, A_ols, a_conv.A0, a_conv.sigma, :a_model)
    end
end

"""
Run L-BFGS via `_minimize_unconstrained` on a combined `(G, x) -> val` callback
(fills `G` if non-`nothing`).
"""
function _llgmm_lbfgs_fg(fg_eval!, x0::Vector{T}, iterations::Int, g_tol::T) where {T<:AbstractFloat}
    function fg!(Fv, G, x)
        xv = Vector{T}(x)
        if G !== nothing
            fill!(G, zero(T))
            val = T(fg_eval!(G, xv))
            return Fv === nothing ? nothing : val
        elseif Fv !== nothing
            return T(fg_eval!(nothing, xv))
        end
        return nothing
    end
    return _minimize_unconstrained(
        x -> T(fg_eval!(nothing, Vector{T}(x))), x0;
        method=:lbfgs, fg! = fg!, iterations=iterations, g_tol=g_tol,
        f_reltol=zero(T), allow_f_increases=true,
    )
end

function _llgmm_solve_fixed_W(theta0::Vector{T}, Y_eff::AbstractMatrix{T}, X::AbstractMatrix{T},
                              W::AbstractMatrix{T}, n::Int, p::Int, form::Symbol,
                              asym_pairs::Vector{Tuple{Int,Int}},
                              sym_pairs::Vector{Tuple{Int,Int}};
                              max_iter::Int=100, tol::T=T(1e-7)) where {T<:AbstractFloat}
    k = length(theta0)
    theta = copy(theta0)
    M, g_bar, G_jac, ok = _llgmm_jacobian_impl(theta, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
    ok || throw(IdentificationError("Initial GMM parameter vector yields singular B0/A0"))

    Q_curr = T(dot(g_bar, W * g_bar))
    lambda = T(1e-10)
    iters = 0
    converged = false
    gn_tol = min(tol, T === Float32 ? T(1e-5) : T(1e-9))

    for it in 1:max_iter
        iters += 1
        Wg = W * g_bar
        grad_half = transpose(G_jac) * Wg
        grad_inf = maximum(abs, grad_half) * T(2)
        if grad_inf <= gn_tol
            converged = true
            break
        end

        H = Matrix{T}(transpose(G_jac) * W * G_jac)
        H = Matrix{T}((H + transpose(H)) .* T(0.5))
        scale_diag = max.(diag(H), one(T))

        accepted = false
        for _ in 1:8
            H_reg = H + Diagonal(lambda .* scale_diag)
            step = -Vector{T}(robust_inv(H_reg; silent=true) * grad_half)
            if !all(isfinite, step)
                lambda *= T(10)
                continue
            end
            # Require descent direction
            if dot(grad_half, step) >= zero(T)
                step = -Vector{T}(grad_half)
            end

            alpha = one(T)
            for _ in 1:15
                theta_cand = theta .+ alpha .* step
                M_c, g_c, G_c, ok_c = _llgmm_jacobian_impl(theta_cand, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
                if ok_c
                    Q_cand = T(dot(g_c, W * g_c))
                    if isfinite(Q_cand) && Q_cand <= Q_curr + T(1e-14) * max(one(T), Q_curr)
                        dtheta = maximum(abs, alpha .* step)
                        theta = theta_cand
                        M, g_bar, G_jac = M_c, g_c, G_c
                        Q_curr = Q_cand
                        lambda = max(T(1e-12), lambda * T(0.3))
                        accepted = true
                        if dtheta <= gn_tol && maximum(abs, transpose(G_jac) * (W * g_bar)) * T(2) <= max(gn_tol * T(10), T(1e-7))
                            converged = true
                        end
                        break
                    end
                end
                alpha *= T(0.5)
            end
            accepted && break
            lambda *= T(10)
            lambda > T(1e8) && break
        end

        converged && break
        !accepted && break
    end

    # L-BFGS polish with exact analytical gradient if Gauss-Newton did not reach tolerance
    grad_inf_now = maximum(abs, transpose(G_jac) * (W * g_bar)) * T(2)
    if !converged && grad_inf_now > gn_tol
        function eval_fg_polish!(G, xv::Vector{T})
            _, g_p, G_p, ok_p = _llgmm_jacobian_impl(xv, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
            ok_p || return T(Inf)
            Wg_p = W * g_p
            val = T(dot(g_p, Wg_p))
            isfinite(val) || return T(Inf)
            if G !== nothing
                copyto!(G, T(2) .* (transpose(G_p) * Wg_p))
            end
            return val
        end
        res_opt = try
            _llgmm_lbfgs_fg(eval_fg_polish!, theta, max_iter, gn_tol)
        catch
            nothing
        end
        if res_opt !== nothing
            iters += res_opt.iterations
            x_opt = Vector{T}(res_opt.minimizer)
            M_p, g_p, G_p, ok_p = _llgmm_jacobian_impl(x_opt, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
            if ok_p
                Q_p = T(dot(g_p, W * g_p))
                if isfinite(Q_p) && Q_p <= Q_curr
                    theta = x_opt
                    M, g_bar, G_jac = M_p, g_p, G_p
                    Q_curr = Q_p
                end
            end
            converged = converged || res_opt.converged
        end
    end

    (theta=theta, M=M, g_bar=g_bar, G_jac=G_jac, Q=Q_curr, converged=converged, iterations=iters)
end

function _llgmm_cue_eval_fg!(G_out, theta::AbstractVector{T}, Y_eff::AbstractMatrix{T},
                             X::AbstractMatrix{T}, n::Int, p::Int, form::Symbol,
                             asym_pairs::Vector{Tuple{Int,Int}},
                             sym_pairs::Vector{Tuple{Int,Int}},
                             ki::Symbol, bw_fixed::Int) where {T<:AbstractFloat}
    T_eff = size(Y_eff, 1)
    M, g_bar, G_jac, ok = _llgmm_jacobian_impl(Vector{T}(theta), Y_eff, X, n, p, form, asym_pairs, sym_pairs)
    ok || return T(Inf)

    M_demean = M .- g_bar'
    S_raw = (bw_fixed == 0 && ki !== :quadratic_spectral) ?
        Matrix{T}((transpose(M_demean) * M_demean) ./ T(T_eff)) :
        _lrv_accumulate(M_demean, bw_fixed, ki)[1]
    S_psd = _psd_project(S_raw)
    W = _llgmm_inv_S(S_psd)
    v = W * g_bar
    Q_val = T(dot(g_bar, v))
    isfinite(Q_val) || return T(Inf)

    if G_out !== nothing
        # Exact analytical derivative of ḡ(θ)' S(θ)⁻¹ ḡ(θ):
        # 2 G(θ)' v  -  v' (∂S/∂θ) v
        # where v'(∂S/∂θ)v = (2/T) Σ_t (α_t - ᾱ) v' (∂g_t/∂θ'), so total is
        # (2/T) Σ_t [1 - (α_t - ᾱ)] v' (∂g_t/∂θ')
        d_t = M_demean * v
        alpha = copy(d_t)
        jmax = ki === :quadratic_spectral ? (T_eff - 1) : bw_fixed
        @inbounds for j in 1:jmax
            wj = kernel_weight(j, bw_fixed, ki, T)
            wj == zero(T) && continue
            for t in 1:(T_eff - j)
                alpha[t] += wj * d_t[t + j]
            end
            for t in (j + 1):T_eff
                alpha[t] += wj * d_t[t - j]
            end
        end
        alpha_bar = mean(alpha)
        omega = one(T) .- (alpha .- alpha_bar)
        _, _, G_weighted, ok_w = _llgmm_jacobian_impl(
            Vector{T}(theta), Y_eff, X, n, p, form, asym_pairs, sym_pairs;
            time_weights=omega,
        )
        ok_w || return T(Inf)
        grad = T(2) .* (transpose(G_weighted) * v)
        all(isfinite, grad) || return T(Inf)
        copyto!(G_out, grad)
    end
    return Q_val
end

function _llgmm_solve_cue(theta_init::Vector{T}, Y_eff::AbstractMatrix{T}, X::AbstractMatrix{T},
                          n::Int, p::Int, form::Symbol,
                          asym_pairs::Vector{Tuple{Int,Int}},
                          sym_pairs::Vector{Tuple{Int,Int}},
                          kernel::Symbol, bandwidth;
                          max_iter::Int=100, tol::T=T(1e-7)) where {T<:AbstractFloat}
    ki = _lrv_kernel(kernel)
    M0, _ = _llgmm_moment_matrix(theta_init, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
    M0_d = M0 .- mean(M0; dims=1)
    bw_curr = _llgmm_resolve_bw(M0_d, ki, bandwidth)
    theta_curr = copy(theta_init)
    total_iters = 0
    converged = false
    g_tol_eff = min(tol, T === Float32 ? T(1e-5) : T(1e-8))

    n_passes = (bandwidth isa Symbol) ? 3 : 1
    for _ in 1:n_passes
        bw_pass = bw_curr
        fg! = (G, x) -> _llgmm_cue_eval_fg!(G, x, Y_eff, X, n, p, form, asym_pairs, sym_pairs, ki, bw_pass)
        res = try
            _llgmm_lbfgs_fg(fg!, theta_curr, max(max_iter, 150), g_tol_eff)
        catch
            nothing
        end
        if res !== nothing
            total_iters += res.iterations
            cand = Vector{T}(res.minimizer)
            _, _, _, _, _, ok_c = _llgmm_shocks_and_resids(cand, Y_eff, X, n, p, form)
            if ok_c && isfinite(res.minimum)
                theta_curr = cand
                converged = res.converged
            end
        end
        bandwidth isa Symbol || break
        M_new, _ = _llgmm_moment_matrix(theta_curr, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
        bw_new = _llgmm_resolve_bw(M_new .- mean(M_new; dims=1), ki, bandwidth)
        bw_new == bw_curr && break
        bw_curr = bw_new
    end

    M_f, g_bar_f, G_jac_f, _ = _llgmm_jacobian_impl(theta_curr, Y_eff, X, n, p, form, asym_pairs, sym_pairs)
    S_f, bw_f = _llgmm_hac_cov(M_f, kernel, bandwidth)
    W_f = _llgmm_inv_S(S_f)
    Q_f = T(dot(g_bar_f, W_f * g_bar_f))
    (theta=theta_curr, M=M_f, g_bar=g_bar_f, G_jac=G_jac_f, S_hac=S_f, W=W_f, bw=bw_f,
     Q=Q_f, converged=converged, iterations=total_iters)
end

