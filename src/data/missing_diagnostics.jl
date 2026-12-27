# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Missing-data taxonomy diagnostics (`diagnose_missing`), Gaussian EM fitting
(`_em_mvn_fit`), and Little's (1988) multivariate MCAR chi-squared test
(`test_mcar`) (#1125).
"""

# =============================================================================
# Internal Helpers: Missingness Gap Taxonomy
# =============================================================================

"""Compute `(n_leading, n_interior, max_interior_gap, n_trailing)` for a boolean missing vector."""
function _missing_run_counts(miss::AbstractVector{Bool})::NTuple{4,Int}
    n = length(miss)
    n == 0 && return (0, 0, 0, 0)
    first_obs = findfirst(!, miss)
    first_obs === nothing && return (n, 0, 0, 0)
    last_obs = findlast(!, miss)::Int
    n_lead = first_obs - 1
    n_trail = n - last_obs
    n_int = 0
    max_gap = 0
    cur_gap = 0
    @inbounds for i in first_obs:last_obs
        if miss[i]
            n_int += 1
            cur_gap += 1
            cur_gap > max_gap && (max_gap = cur_gap)
        else
            cur_gap = 0
        end
    end
    return (n_lead, n_int, max_gap, n_trail)
end

function _classify_var_pattern(n_obs::Int, n_lead::Int, n_int::Int,
                               max_gap::Int, n_trail::Int,
                               has_full_entity_miss::Bool)::Symbol
    n_tot = n_lead + n_int + n_trail
    n_tot == 0 && return :complete
    n_tot == n_obs && return :block_missing
    has_full_entity_miss && return :block_missing
    if n_int == 0
        return n_trail > 0 ? :monotone_ragged : :leading_inception
    end
    block_thresh = max(3, ceil(Int, 0.05 * n_obs))
    if max_gap == n_int && n_int >= block_thresh
        return :block_missing
    end
    return :arbitrary
end

function _classify_overall_pattern(patterns::Vector{Symbol})::Symbol
    isempty(patterns) && return :complete
    all(==(:complete), patterns) && return :complete
    any(==(:arbitrary), patterns) && return :arbitrary
    any(==(:block_missing), patterns) && return :block_missing
    all(p -> p ∈ (:complete, :leading_inception), patterns) && return :leading_inception
    return :monotone_ragged
end

function _missing_row_labels(d::TimeSeriesData)::Vector{String}
    if !isempty(d.dates)
        return String[_format_date(x, d.frequency) for x in d.dates]
    end
    return String[string(t) for t in d.time_index]
end

function _missing_row_labels(d::PanelData)::Vector{String}
    out = Vector{String}(undef, d.T_obs)
    @inbounds for i in 1:d.T_obs
        g = d.group_id[i]
        gn = 1 <= g <= length(d.group_names) ? d.group_names[g] : string(g)
        tl = d.time_labels === nothing ? string(d.time_id[i]) : _format_date(d.time_labels[i], d.frequency)
        out[i] = string(gn, ":", tl)
    end
    return out
end

function _missing_row_labels(d::CrossSectionData)::Vector{String}
    if !isempty(d.obs_labels)
        return copy(d.obs_labels)
    end
    return String[string(id) for id in d.obs_id]
end

# =============================================================================
# diagnose_missing
# =============================================================================

"""
    diagnose_missing(d::AbstractMacroData) -> MissingDiagnostic

Compute a full missingness taxonomy decomposing non-finite (`NaN`/`Inf`) entries
into leading pre-inception counts, interior gaps (plus maximum contiguous gap),
trailing ragged-edge counts, structural pattern tags, pairwise co-missingness,
and (for `PanelData`) per-entity missingness percentages.

# Arguments
- `d::AbstractMacroData`: input `TimeSeriesData`, `PanelData`, or `CrossSectionData` container.

# Returns
- `MissingDiagnostic{T}`: diagnostic summary, pattern tags, `co_missing` matrix, `missing_mask::BitMatrix`, entity percentages (panels), and `row_labels`.

# Examples
```julia
d = TimeSeriesData([NaN 1.0; 2.0 3.0; 4.0 NaN; 5.0 6.0; 7.0 NaN]; varnames=["a", "b"])
md = diagnose_missing(d)
md.overall_pattern
```

# See Also
[`test_mcar`](@ref), [`impute_data`](@ref), [`plot_result`](@ref)
"""
function diagnose_missing(d::AbstractMacroData)
    mat = d.data
    T = eltype(mat)
    n_obs, n_vars = size(mat)
    mask = BitMatrix(undef, n_obs, n_vars)
    @inbounds for j in 1:n_vars, i in 1:n_obs
        mask[i, j] = !isfinite(mat[i, j])
    end

    n_lead = zeros(Int, n_vars)
    n_int = zeros(Int, n_vars)
    max_gap = zeros(Int, n_vars)
    n_trail = zeros(Int, n_vars)
    n_tot = zeros(Int, n_vars)
    pct_miss = zeros(T, n_vars)
    patterns = Vector{Symbol}(undef, n_vars)

    if d isa PanelData
        entity_names = copy(d.group_names)
        entity_pct = zeros(T, d.n_groups, n_vars)
        g_sorted_idx = Vector{Vector{Int}}(undef, d.n_groups)
        for g in 1:d.n_groups
            gidx = findall(==(g), d.group_id)
            perm = sortperm(@view d.time_id[gidx])
            g_sorted_idx[g] = gidx[perm]
        end
        for j in 1:n_vars
            has_full_ent = false
            for g in 1:d.n_groups
                sidx = g_sorted_idx[g]
                isempty(sidx) && continue
                sub_m = @view mask[sidx, j]
                nl, ni, mg, nt = _missing_run_counts(sub_m)
                n_lead[j] += nl
                n_int[j] += ni
                mg > max_gap[j] && (max_gap[j] = mg)
                n_trail[j] += nt
                ng = nl + ni + nt
                entity_pct[g, j] = T(100) * T(ng) / T(length(sidx))
                ng == length(sidx) && (has_full_ent = true)
            end
            n_tot[j] = n_lead[j] + n_int[j] + n_trail[j]
            pct_miss[j] = n_obs == 0 ? zero(T) : T(100) * T(n_tot[j]) / T(n_obs)
            patterns[j] = _classify_var_pattern(n_obs, n_lead[j], n_int[j],
                                                max_gap[j], n_trail[j], has_full_ent)
        end
    else
        entity_names = String[]
        entity_pct = zeros(T, 0, 0)
        for j in 1:n_vars
            nl, ni, mg, nt = _missing_run_counts(@view mask[:, j])
            n_lead[j] = nl
            n_int[j] = ni
            max_gap[j] = mg
            n_trail[j] = nt
            n_tot[j] = nl + ni + nt
            pct_miss[j] = n_obs == 0 ? zero(T) : T(100) * T(n_tot[j]) / T(n_obs)
            patterns[j] = _classify_var_pattern(n_obs, nl, ni, mg, nt, false)
        end
    end

    co_miss = zeros(Int, n_vars, n_vars)
    @inbounds for a in 1:n_vars
        for b in a:n_vars
            cnt = 0
            for i in 1:n_obs
                (mask[i, a] && mask[i, b]) && (cnt += 1)
            end
            co_miss[a, b] = cnt
            co_miss[b, a] = cnt
        end
    end

    overall = _classify_overall_pattern(patterns)
    rlbls = _missing_row_labels(d)

    return MissingDiagnostic{T}(copy(d.varnames), n_obs, n_vars,
                                n_lead, n_int, max_gap, n_trail,
                                n_tot, pct_miss, patterns, overall,
                                co_miss, mask, entity_names, entity_pct, rlbls)
end

# =============================================================================
# Display, report & Tables.jl conformance for MissingDiagnostic
# =============================================================================

function report(io::IO, md::MissingDiagnostic{T}) where {T}
    total_cells = md.n_obs * md.n_vars
    total_miss = sum(md.n_total_missing)
    pct_all = total_cells == 0 ? zero(T) : T(total_miss) / T(total_cells)
    println(io, "Missing-Data Diagnostic ($(md.n_obs) × $(md.n_vars)) — overall pattern: :$(md.overall_pattern)")
    println(io, "  Missing cells: $total_miss / $total_cells ($(_fmt_pct(pct_all)))")
    if !isempty(md.entity_names)
        println(io, "  Entities: $(length(md.entity_names))")
    end
    md.n_vars == 0 && return nothing
    tbl = Matrix{Any}(undef, md.n_vars, 8)
    for j in 1:md.n_vars
        tbl[j, 1] = md.varnames[j]
        tbl[j, 2] = md.n_leading[j]
        tbl[j, 3] = md.n_interior[j]
        tbl[j, 4] = md.max_interior_gap[j]
        tbl[j, 5] = md.n_trailing[j]
        tbl[j, 6] = md.n_total_missing[j]
        tbl[j, 7] = _fmt_pct(md.pct_missing[j] / T(100))
        tbl[j, 8] = string(md.patterns[j])
    end
    _pretty_table(io, tbl;
        column_labels = ["Variable", "Leading", "Interior", "MaxGap", "Trailing", "Total", "Pct", "Pattern"],
        alignment = [:l, :r, :r, :r, :r, :r, :r, :l])
    return nothing
end

report(md::MissingDiagnostic) = report(stdout, md)
Base.show(io::IO, md::MissingDiagnostic) = report(io, md)
Base.show(io::IO, ::MIME"text/plain", md::MissingDiagnostic) = report(io, md)

Tables.istable(::Type{<:MissingDiagnostic}) = true
Tables.columnaccess(::Type{<:MissingDiagnostic}) = true
Tables.rowaccess(::Type{<:MissingDiagnostic}) = true

function Tables.schema(md::MissingDiagnostic{T}) where {T}
    return Tables.Schema(
        (:variable, :n_leading, :n_interior, :max_interior_gap,
         :n_trailing, :n_total_missing, :pct_missing, :pattern),
        (String, Int, Int, Int, Int, Int, T, Symbol),
    )
end

function Tables.columns(md::MissingDiagnostic)
    return (
        variable = copy(md.varnames),
        n_leading = copy(md.n_leading),
        n_interior = copy(md.n_interior),
        max_interior_gap = copy(md.max_interior_gap),
        n_trailing = copy(md.n_trailing),
        n_total_missing = copy(md.n_total_missing),
        pct_missing = copy(md.pct_missing),
        pattern = copy(md.patterns),
    )
end

Tables.rows(md::MissingDiagnostic) = Tables.rows(Tables.columns(md))

# =============================================================================
# Internal Multivariate Gaussian EM Engine (Dempster–Laird–Rubin 1977)
# =============================================================================

struct _MVNPattern
    obs_cols::Vector{Int}
    miss_cols::Vector{Int}
    rows::Vector{Int}
    m::Int
    ybar_obs::Vector{Float64}
    S_obs::Matrix{Float64}
end

"""Ensure `S` is symmetric positive definite, applying eigenvalue floor `min_eig` only when needed."""
function _em_stabilize_cov(S::Matrix{Float64}, min_eig::Float64)::Matrix{Float64}
    K = size(S, 1)
    Sym = Matrix{Float64}(undef, K, K)
    @inbounds for j in 1:K, i in 1:j
        v = 0.5 * (S[i, j] + S[j, i])
        Sym[i, j] = v
        Sym[j, i] = v
    end
    floor_val = max(min_eig, eps(Float64))
    E = eigen(Symmetric(Sym))
    if all(>=(floor_val), E.values)
        return Sym
    end
    vals = max.(E.values, floor_val)
    Out = E.vectors * Diagonal(vals) * E.vectors'
    @inbounds for j in 1:K, i in 1:j
        v = 0.5 * (Out[i, j] + Out[j, i])
        Out[i, j] = v
        Out[j, i] = v
    end
    return Out
end

function _em_build_patterns(Z::Matrix{Float64}, obs_mask::BitMatrix)::Vector{_MVNPattern}
    N, K = size(Z)
    bucket = Dict{Vector{Int},Vector{Int}}()
    for i in 1:N
        oc = Int[]
        @inbounds for j in 1:K
            obs_mask[i, j] && push!(oc, j)
        end
        isempty(oc) && continue
        if haskey(bucket, oc)
            push!(bucket[oc], i)
        else
            bucket[oc] = Int[i]
        end
    end
    keys_sorted = sort!(collect(keys(bucket)); by = oc -> (-length(oc), oc))
    patterns = Vector{_MVNPattern}(undef, length(keys_sorted))
    for (p, oc) in enumerate(keys_sorted)
        rows = bucket[oc]
        m = length(rows)
        kp = length(oc)
        is_obs = falses(K)
        for j in oc
            is_obs[j] = true
        end
        mc = Int[j for j in 1:K if !is_obs[j]]
        ybar = zeros(Float64, kp)
        @inbounds for r in rows, a in 1:kp
            ybar[a] += Z[r, oc[a]]
        end
        ybar ./= m
        S_obs = zeros(Float64, kp, kp)
        if m > 1
            diff = Vector{Float64}(undef, kp)
            @inbounds for r in rows
                for a in 1:kp
                    diff[a] = Z[r, oc[a]] - ybar[a]
                end
                for b in 1:kp
                    db = diff[b]
                    for a in 1:b
                        S_obs[a, b] += diff[a] * db
                    end
                end
            end
            @inbounds for b in 1:kp, a in (b + 1):kp
                S_obs[a, b] = S_obs[b, a]
            end
        end
        patterns[p] = _MVNPattern(oc, mc, rows, m, ybar, S_obs)
    end
    return patterns
end

"""
    _em_mvn_fit(X::AbstractMatrix{<:Real}; max_iter=500, tol=1e-8, ridge=1e-8)

Fit multivariate Gaussian MLE `(mu, sigma)` on `X` (`N × K`, non-finite entries
treated as missing) via sufficient-statistic EM in internally standardized
coordinates for exact scale equivariance and affine invariance. Returns a
`NamedTuple` with fields `(mu, sigma, mu_z, sigma_z, converged, iterations, loglik, loglik_history, patterns, pattern_counts, n_obs, n_vars, m0, s0)`.
"""
function _em_mvn_fit(X::AbstractMatrix{<:Real};
                     max_iter::Int=500,
                     tol::Real=1e-8,
                     ridge::Real=1e-8)
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be finite and > 0, got $tol"))
    (isfinite(ridge) && ridge >= 0) || throw(ArgumentError("ridge must be finite and >= 0, got $ridge"))

    N_raw, K = size(X)
    obs_raw = BitMatrix(undef, N_raw, K)
    keep_rows = Int[]
    @inbounds for i in 1:N_raw
        any_obs = false
        for j in 1:K
            ok = isfinite(X[i, j])
            obs_raw[i, j] = ok
            ok && (any_obs = true)
        end
        any_obs && push!(keep_rows, i)
    end
    isempty(keep_rows) && throw(DataValidationError(
        "No rows with at least one observed value for Gaussian EM"))

    N_eff = length(keep_rows)
    Xf = Matrix{Float64}(undef, N_eff, K)
    obs_mask = BitMatrix(undef, N_eff, K)
    @inbounds for (ii, r) in enumerate(keep_rows), j in 1:K
        obs_mask[ii, j] = obs_raw[r, j]
        Xf[ii, j] = obs_raw[r, j] ? Float64(X[r, j]) : NaN
    end

    # Require every variable to have at least one observed entry
    m0 = zeros(Float64, K)
    s0 = ones(Float64, K)
    for j in 1:K
        cnt = 0
        s = 0.0
        first_v = NaN
        all_same = true
        @inbounds for i in 1:N_eff
            if obs_mask[i, j]
                v = Xf[i, j]
                if cnt == 0
                    first_v = v
                elseif v != first_v
                    all_same = false
                end
                cnt += 1
                s += v
            end
        end
        cnt == 0 && throw(DataValidationError(
            "Column $j has no observed values; Gaussian EM cannot be identified"))
        if all_same
            m0[j] = first_v
            s0[j] = 1.0
        else
            m0[j] = s / cnt
            ss = 0.0
            @inbounds for i in 1:N_eff
                if obs_mask[i, j]
                    d = Xf[i, j] - m0[j]
                    ss += d * d
                end
            end
            sd = sqrt(ss / (cnt - 1))
            s0[j] = (isfinite(sd) && sd > 0.0) ? sd : 1.0
        end
    end

    # Standardize observed entries for exact scale invariance
    Z = zeros(Float64, N_eff, K)
    @inbounds for j in 1:K, i in 1:N_eff
        if obs_mask[i, j]
            Z[i, j] = (Xf[i, j] - m0[j]) / s0[j]
        end
    end

    patterns = _em_build_patterns(Z, obs_mask)
    pat_counts = Int[p.m for p in patterns]
    eff_ridge = Float64(ridge)
    tol_f = Float64(tol)
    log2pi = log(2.0 * pi)

    # Exact closed-form MLE fast path when no values are missing
    if length(patterns) == 1 && isempty(patterns[1].miss_cols)
        pat = patterns[1]
        mu_z = copy(pat.ybar_obs)
        sig_z = _em_stabilize_cov(pat.S_obs ./ N_eff, eff_ridge)
        F = cholesky(Symmetric(sig_z))
        ll = -0.5 * N_eff * (K * log2pi + 2.0 * sum(log, diag(F.U))) -
             0.5 * tr(F \ pat.S_obs)
        mu_hat = m0 .+ s0 .* mu_z
        sig_hat = (s0 * s0') .* sig_z
        @inbounds for j in 1:K, i in 1:j
            v = 0.5 * (sig_hat[i, j] + sig_hat[j, i])
            sig_hat[i, j] = v
            sig_hat[j, i] = v
        end
        return (mu=mu_hat, sigma=sig_hat, mu_z=mu_z, sigma_z=sig_z,
                converged=true, iterations=1, loglik=ll, loglik_history=Float64[ll],
                patterns=patterns, pattern_counts=pat_counts,
                n_obs=N_eff, n_vars=K, m0=m0, s0=s0)
    end

    function _obs_loglik(mu_c::Vector{Float64}, sig_c::Matrix{Float64})::Float64
        ll = 0.0
        for pat in patterns
            O = pat.obs_cols
            kp = length(O)
            SOO = sig_c[O, O]
            F = cholesky(Symmetric(SOO); check=false)
            if !issuccess(F)
                SOO = _em_stabilize_cov(SOO, max(eff_ridge, eps(Float64)))
                F = cholesky(Symmetric(SOO))
            end
            logdet_SOO = 2.0 * sum(log, diag(F.U))
            dO = pat.ybar_obs .- @view(mu_c[O])
            quad_m = pat.m * dot(dO, F \ dO)
            quad_s = tr(F \ pat.S_obs)
            ll += -0.5 * (pat.m * (kp * log2pi + logdet_SOO) + quad_m + quad_s)
        end
        return ll
    end

    mu_z = zeros(Float64, K)
    sig_z = Matrix{Float64}(I, K, K)
    ll_prev = _obs_loglik(mu_z, sig_z)
    ll_hist = Float64[ll_prev]
    converged = false
    iters = 0

    T1 = zeros(Float64, K)
    T2 = zeros(Float64, K, K)

    for iter in 1:max_iter
        iters = iter
        fill!(T1, 0.0)
        fill!(T2, 0.0)

        for pat in patterns
            O = pat.obs_cols
            M = pat.miss_cols
            m = pat.m
            yO = pat.ybar_obs
            SO = pat.S_obs

            # Observed-observed sufficient statistic contribution
            @inbounds for (a, ia) in enumerate(O)
                T1[ia] += m * yO[a]
                for (b, ib) in enumerate(O)
                    T2[ia, ib] += SO[a, b] + m * yO[a] * yO[b]
                end
            end

            if !isempty(M)
                SOO = sig_z[O, O]
                F = cholesky(Symmetric(SOO); check=false)
                if !issuccess(F)
                    SOO = _em_stabilize_cov(SOO, max(eff_ridge, eps(Float64)))
                    F = cholesky(Symmetric(SOO))
                end
                SOM = sig_z[O, M]
                CMO = (F \ SOM)'
                VMM = sig_z[M, M] .- CMO * SOM
                dO = yO .- @view(mu_z[O])
                yM = @view(mu_z[M]) .+ CMO * dO

                CSO = CMO * SO
                CSOC = CSO * CMO'

                @inbounds for (a, ia) in enumerate(M)
                    T1[ia] += m * yM[a]
                    for (b, ib) in enumerate(O)
                        v = CSO[a, b] + m * yM[a] * yO[b]
                        T2[ia, ib] += v
                        T2[ib, ia] += v
                    end
                    for (b, ib) in enumerate(M)
                        T2[ia, ib] += m * VMM[a, b] + CSOC[a, b] + m * yM[a] * yM[b]
                    end
                end
            end
        end

        mu_new = T1 ./ N_eff
        sig_raw = (T2 ./ N_eff) .- (mu_new * mu_new')
        sig_new = _em_stabilize_cov(sig_raw, eff_ridge)
        ll_new = _obs_loglik(mu_new, sig_new)
        push!(ll_hist, ll_new)

        d_mu = maximum(abs, mu_new .- mu_z)
        d_sig = maximum(abs, sig_new .- sig_z)
        d_ll = abs(ll_new - ll_prev) / (1.0 + abs(ll_prev))

        mu_z = mu_new
        sig_z = sig_new
        ll_prev = ll_new

        if max(d_mu, d_sig) < tol_f && d_ll <= tol_f
            converged = true
            break
        end
    end

    mu_hat = m0 .+ s0 .* mu_z
    sig_hat = (s0 * s0') .* sig_z
    @inbounds for j in 1:K, i in 1:j
        v = 0.5 * (sig_hat[i, j] + sig_hat[j, i])
        sig_hat[i, j] = v
        sig_hat[j, i] = v
    end

    return (mu=mu_hat, sigma=sig_hat, mu_z=mu_z, sigma_z=sig_z,
            converged=converged, iterations=iters, loglik=ll_prev,
            loglik_history=ll_hist, patterns=patterns, pattern_counts=pat_counts,
            n_obs=N_eff, n_vars=K, m0=m0, s0=s0)
end

# =============================================================================
# test_mcar — Little's (1988) Multivariate MCAR Test
# =============================================================================

"""
    test_mcar(d::Union{CrossSectionData,TimeSeriesData,PanelData};
              max_iter=500, tol=1e-8, ridge=1e-8) -> MCARTestResult

Perform Little's (1988) global multivariate chi-squared test of the Missing
Completely at Random (MCAR) hypothesis using sufficient-statistic Gaussian EM:

```math
d^2 = \\sum_{p=1}^{P} m_p (\\bar{y}_{\\text{obs},p} - \\hat{\\mu}_{\\text{obs},p})'
      \\hat{\\Sigma}_{\\text{obs},p}^{-1}
      (\\bar{y}_{\\text{obs},p} - \\hat{\\mu}_{\\text{obs},p}),
\\qquad \\text{df} = \\sum_{p=1}^{P} k_p - K.
```

# Arguments
- `d::Union{CrossSectionData,TimeSeriesData,PanelData}`: input data container (`n_vars >= 2`).

# Keyword Arguments
- `max_iter::Int=500`: maximum number of Gaussian EM iterations.
- `tol::Real=1e-8`: convergence tolerance on standardized EM parameter and relative log-likelihood changes.
- `ridge::Real=1e-8`: minimum eigenvalue floor applied in standardized coordinates only when a covariance iterate is singular or ill-conditioned.

# Returns
- `MCARTestResult{T}`: test statistic `d²`, degrees of freedom `df`, asymptotic upper-tail `χ²` p-value, pattern counts, Gaussian EM estimates `(mu_hat, sigma_hat)`, and convergence metadata.

# Throws
- `ArgumentError`: if `max_iter < 1`, `tol <= 0`, or `ridge < 0`.
- `DataValidationError`: if fewer than 2 variables are present, no rows contain observed data, or any variable is completely missing.

# Examples
```julia
d = CrossSectionData([1.0 2.0; 2.0 3.0; 3.0 NaN; 4.0 5.0; 5.0 NaN; 6.0 7.0])
res = test_mcar(d)
res.df
```

# References
Little, Roderick J. A. 1988. "A Test of Missing Completely at Random for Multivariate Data with Missing Values." *Journal of the American Statistical Association* 83 (404): 1198–1202.

Dempster, Arthur P., Nan M. Laird, and Donald B. Rubin. 1977. "Maximum Likelihood from Incomplete Data via the EM Algorithm." *Journal of the Royal Statistical Society: Series B (Methodological)* 39 (1): 1–22.
"""
function test_mcar(d::Union{CrossSectionData,TimeSeriesData,PanelData};
                   max_iter::Int=500,
                   tol::Real=1e-8,
                   ridge::Real=1e-8)
    T = eltype(d.data)
    K = size(d.data, 2)
    K >= 2 || throw(DataValidationError(
        "test_mcar requires at least 2 variables (got n_vars = $K)"))

    fit = _em_mvn_fit(d.data; max_iter=max_iter, tol=tol, ridge=ridge)
    mu_z = fit.mu_z
    sig_z = fit.sigma_z
    patterns = fit.patterns

    # Exclude globally zero-variance (constant) columns from df and quadratic forms.
    # Compare against the first finite entry so non-dyadic IEEE-754 constants (e.g. fill(0.1, n))
    # are detected accurately without scale-dependent tolerances.
    is_const = falses(K)
    for j in 1:K
        cnt = 0
        first_v = NaN
        all_same = true
        @inbounds for i in 1:size(d.data, 1)
            v = Float64(d.data[i, j])
            if isfinite(v)
                if cnt == 0
                    first_v = v
                    cnt = 1
                else
                    cnt += 1
                    if v != first_v
                        all_same = false
                        break
                    end
                end
            end
        end
        is_const[j] = (cnt <= 1 || all_same)
    end
    K_eff = count(!, is_const)

    d2 = 0.0
    sum_kp = 0
    for pat in patterns
        O_eff = Int[j for j in pat.obs_cols if !is_const[j]]
        isempty(O_eff) && continue
        sum_kp += length(O_eff)
        # Align pattern means onto the active non-constant column subset.
        local_pos = Int[findfirst(==(j), pat.obs_cols) for j in O_eff]
        diff = pat.ybar_obs[local_pos] .- @view(mu_z[O_eff])
        SOO = sig_z[O_eff, O_eff]
        F = cholesky(Symmetric(SOO); check=false)
        if issuccess(F)
            d2 += pat.m * dot(diff, F \ diff)
        else
            inv_SOO = robust_inv(SOO; silent=true)
            d2 += pat.m * dot(diff, inv_SOO * diff)
        end
    end
    # Little (1988) unbiased covariance scaling: Sigma_tilde = (n / (n - 1)) * Sigma_hat
    # multiplies the quadratic form by (n - 1) / n.
    unbiased_scale = fit.n_obs > 1 ? (fit.n_obs - 1) / fit.n_obs : 1.0
    d2 = max(0.0, d2 * unbiased_scale)
    df = max(sum_kp - K_eff, 0)
    pval = df <= 0 ? 1.0 : Distributions.ccdf(Distributions.Chisq(df), d2)

    return MCARTestResult{T}(
        T(d2), df, T(pval),
        length(patterns), copy(fit.pattern_counts),
        T.(fit.mu), T.(fit.sigma),
        fit.converged, fit.iterations,
        fit.n_obs, K,
    )
end

StatsAPI.pvalue(r::MCARTestResult) = r.pvalue

function report(io::IO, r::MCARTestResult)
    _hypothesis_test_table(io, "Little's (1988) MCAR Test";
        h0 = "Missing data are Missing Completely at Random (MCAR)",
        h1 = "Missing data deviate from MCAR (MAR or MNAR)",
        statistic = r.statistic,
        stat_label = "d² statistic",
        dist_label = "χ²($(r.df))",
        pvalue = r.pvalue,
        spec_rows = Pair{String,Any}[
            "Observations" => r.n_obs,
            "Variables" => r.n_vars,
            "Missing patterns" => r.n_patterns,
            "Degrees of freedom" => r.df,
            "EM iterations" => r.iterations,
            "EM converged" => r.converged ? "Yes" : "No",
        ],
        note = "*** p<0.01, ** p<0.05, * p<0.10")
    return nothing
end

report(r::MCARTestResult) = report(stdout, r)
Base.show(io::IO, r::MCARTestResult) = report(io, r)
Base.show(io::IO, ::MIME"text/plain", r::MCARTestResult) = report(io, r)
