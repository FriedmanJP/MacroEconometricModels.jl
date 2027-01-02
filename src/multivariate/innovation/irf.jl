# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Impulse Response Functions for frequentist and Bayesian VAR models.
"""


# =============================================================================
# Shared MA / structural-IRF kernels (SID-19)
# =============================================================================

"""
    ma_coefficients(B, n, p, H) -> Vector{Matrix{T}}

Reduced-form moving-average coefficients `Φ_0 = I, Φ_1, …, Φ_{H-1}` of a VAR(p).
"""
function ma_coefficients(B::AbstractMatrix{T}, n::Int, p::Int, H::Int) where {T}
    H >= 1 || throw(ArgumentError("H must be positive, got $H"))
    A = extract_ar_coefficients(B, n, p)
    Phi = [zeros(T, n, n) for _ in 1:H]
    copyto!(Phi[1], I(n))
    scratch = zeros(T, n, n)
    @inbounds for h in 2:H
        for j in 1:min(p, h - 1)
            mul!(scratch, A[j], Phi[h-j])
            Phi[h] .+= scratch
        end
    end
    Phi
end

ma_coefficients(model::VARModel, H::Int) = ma_coefficients(model.B, nvars(model), model.p, H)

"""Stacked MA coefficients as an `H × n × n` array (`Φ_0` in slice 1)."""
function _ma_array(model::VARModel{T}, H::Int) where {T<:AbstractFloat}
    Phi = ma_coefficients(model, H)
    n = nvars(model)
    out = zeros(T, H, n, n)
    @inbounds for h in 1:H
        out[h, :, :] = Phi[h]
    end
    out
end

"""
    structural_irf(Phi, L, Q, H) -> Array{T,3}

Structural IRFs `Θ_h = Φ_h L Q` for `h = 0,…,H-1`. `Phi` is length ≥ `H`.
"""
function structural_irf(Phi::Vector{<:AbstractMatrix{T}}, L::AbstractMatrix{T},
                        Q::AbstractMatrix{T}, H::Int) where {T<:AbstractFloat}
    n = size(L, 1)
    P = L * Q
    irf = zeros(T, H, n, n)
    @inbounds for h in 1:H
        irf[h, :, :] = Phi[h] * P
    end
    irf
end

# =============================================================================
# Frequentist IRF — decoupled set-identified dispatch firewall
# =============================================================================

function _irf_setid_arias(model::VARModel{T}, horizon::Int, method::Symbol,
                          snames::Vector{String}, _check_func, _narrative_check,
                          restrictions, max_draws::Int, conf_level::Real,
                          set_inference::Symbol, apply_unit_effect::Bool,
                          user_norm, shock_size, seed, rng::AbstractRNG, kwargs) where {T<:AbstractFloat}
    isnothing(restrictions) && throw(ArgumentError("arias requires restrictions"))
    haskey(kwargs, :Q) && kwargs[:Q] !== nothing && throw(ArgumentError(
        "irf: cannot supply both custom rotation Q and method=:arias"))
    s = identify_arias(model, restrictions, horizon;
                       _arias_freq_kwargs(max_draws; rng=rng, kwargs...)...)
    alpha = (1 - T(conf_level)) / 2
    pct = irf_percentiles(s; quantiles=Float64[alpha, 0.5, 1 - alpha])
    med = pct[:, :, :, 2]
    lo, hi = pct[:, :, :, 1], pct[:, :, :, 3]
    draws = s.irf_draws
    if apply_unit_effect
        specs = _unit_effect_specs_from_irf(med, model, shock_size)
        med, lo, hi, draws = _scale_setid_irf(med, lo, hi, draws, specs;
                                              conf_level=conf_level, weights=s.weights)
    end
    _norm_s = user_norm === nothing ? nothing : String(user_norm)
    _ss_var = shock_size === nothing ? nothing :
        (first(shock_size) isa Integer ? Int(first(shock_size)) : String(first(shock_size)))
    _ss_val = shock_size === nothing ? nothing : Float64(last(shock_size))
    _arias_set = Dict{String,Any}(
        "method" => String(method), "ci_type" => "identified_set",
        "max_draws" => max_draws, "acceptance_rate" => s.acceptance_rate,
        "set_inference" => String(set_inference),
        "normalize" => _norm_s, "shock_size_var" => _ss_var, "shock_size_val" => _ss_val)
    for _ak in (:compute_weights, :normalize_weights, :n_rotations, :n_draws, :n_narrative_sims)
        if haskey(kwargs, _ak) && kwargs[_ak] !== nothing
            _av = kwargs[_ak]
            _arias_set[String(_ak)] = _av isa Symbol ? String(_av) : _av
        end
    end
    return ImpulseResponse{T}(med, lo, hi, horizon, model.varnames, snames,
                              :identified_set, draws, T(conf_level);
                              _weights=copy(s.weights),
                              manifest=capture_manifest(; seed=seed, rng=rng, data=model, settings=_arias_set))
end

function _irf_setid_sign_or_narrative(model::VARModel{T}, horizon::Int, method::Symbol,
                                      snames::Vector{String}, check_func, narrative_check,
                                      _restrictions, max_draws::Int, conf_level::Real,
                                      set_inference::Symbol, apply_unit_effect::Bool,
                                      user_norm, shock_size, seed, rng::AbstractRNG, kwargs) where {T<:AbstractFloat}
    haskey(kwargs, :Q) && kwargs[:Q] !== nothing && throw(ArgumentError(
        "irf: cannot supply both custom rotation Q and method=:$method"))
    _check_unknown_kwargs("irf(method=:$method)", kwargs, ())
    isnothing(check_func) && throw(ArgumentError(
        method === :narrative ? "Need check_func and narrative_check for narrative" :
                                "Need check_func for sign"))
    method === :narrative && isnothing(narrative_check) &&
        throw(ArgumentError("Need check_func and narrative_check for narrative"))
    s = method === :sign ?
        identify_sign(model, check_func, horizon; max_draws=max_draws, store_all=true, rng=rng) :
        identify_narrative(model, check_func, narrative_check, horizon; max_draws=max_draws, store_all=true, rng=rng)
    med = irf_median(s)
    lo, hi = irf_bounds(s; quantiles=((1 - conf_level)/2, 1 - (1 - conf_level)/2))
    draws = s.irf_draws
    if apply_unit_effect
        specs = _unit_effect_specs_from_irf(med, model, shock_size)
        med, lo, hi, draws = _scale_setid_irf(med, lo, hi, draws, specs;
                                              conf_level=conf_level)
    end
    _norm_s = user_norm === nothing ? nothing : String(user_norm)
    _ss_var = shock_size === nothing ? nothing :
        (first(shock_size) isa Integer ? Int(first(shock_size)) : String(first(shock_size)))
    _ss_val = shock_size === nothing ? nothing : Float64(last(shock_size))
    return ImpulseResponse{T}(med, lo, hi, horizon, model.varnames, snames,
                              :identified_set, draws, T(conf_level);
                              _weights=copy(s.weights),
                              manifest=capture_manifest(; seed=seed, rng=rng, data=model, settings=Dict{String,Any}(
                                  "method" => String(method), "ci_type" => "identified_set",
                                  "max_draws" => max_draws, "acceptance_rate" => s.acceptance_rate,
                                  "set_inference" => String(set_inference),
                                  "normalize" => _norm_s, "shock_size_var" => _ss_var,
                                  "shock_size_val" => _ss_val)))
end

const _IRF_SETID_DISPATCH = Dict{Symbol,Function}(
    :arias     => _irf_setid_arias,
    :sign      => _irf_setid_sign_or_narrative,
    :narrative => _irf_setid_sign_or_narrative,
)

# =============================================================================
# Frequentist IRF
# =============================================================================

"""
    irf(model::VARModel, horizon; method=:cholesky, ci_method=:none, n_boot=200,
        conf_level=DEFAULT_CI_MACRO, ...) -> ImpulseResponse

Compute impulse response functions (IRFs) with optional confidence intervals.

# Arguments
- `model::VARModel{T}`: Estimated VAR model.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `method::Symbol=:cholesky`: Identification method (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:svec`, `:arias`, `:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`, `:student_t`, `:mixture_normal`, `:pml`, `:skew_normal`, `:nongaussian_ml`, `:markov_switching`, `:garch`, `:smooth_transition`, or `:external_volatility`).
- `check_func=nothing`: Sign restriction predicate required for `:sign` or `:narrative`.
- `narrative_check=nothing`: Narrative restriction predicate required for `:narrative`.
- `ci_method::Symbol=:none`: Confidence interval method (`:none`, `:bootstrap`, `:theoretical`, or automatic `:identified_set` for `:sign`/`:narrative`).
- `n_boot::Int=200`: Number of bootstrap replications when `ci_method=:bootstrap`.
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence interval level (default `0.68`).
- `stationary_only::Bool=false`: Reject and redraw bootstrap replications whose companion matrix has `|λmax| ≥ 1`.
- `bootstrap::Symbol=:iid`: Residual resampling scheme (`:iid`, `:wild` Gonçalves & Kilian 2004, or `:block` Brüggemann et al. 2016).
- `block_length::Int=0`: Moving-block length for `bootstrap=:block` (`0` selects `⌈T^{1/3}⌉`).
- `wild_dist::Symbol=:rademacher`: Wild bootstrap weight distribution (`:rademacher` or `:mammen`).
- `dof_adjust::Bool=true`: Center residuals and apply Stine (1987) `sqrt(T_fin / (T_fin - k))` finite-sample degrees-of-freedom rescaling when resampling residuals (never applied to proxy instruments).
- `bias_correct::Bool=false`: Enable Kilian (1998) bootstrap-after-bootstrap small-sample bias correction.
- `bias_reps::Int=0`: Inner bootstrap replications for bias correction (`0` defaults to `n_boot`).
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional labels for the structural shocks.
- `transition_var::Union{Nothing,AbstractVector}=nothing`: Transition variable required for `method=:smooth_transition`.
- `regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing`: Regime indicator required for `method=:external_volatility`.
- `restrictions=nothing`: Structured zero/sign restrictions (`SVARRestrictions`) for `method=:arias`.
- `max_draws::Int=1000`: Maximum Haar rotation draws for `:sign`/`:narrative` (forwarded to `compute_Q`).
- `set_inference::Symbol=:none`: Pass `:bootstrap_x_rotations` to opt into bootstrap-by-rotation bands when `ci_method=:bootstrap` under `:sign`/`:narrative`.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for bootstrap and rotation draws.
- `normalize::Union{Nothing,Symbol}=nothing`: Shock normalization (`:unit_variance` default, or `:unit_effect` scaling the impact on `shock_size`).
- `shock_size::Union{Nothing,Pair}=nothing`: Target `(variable => value)` impact scale when `normalize=:unit_effect`.

Note: `:proxy` requires `instruments` (length `T` or `T_eff`) and is partial when `k < n`
(with `ci_method=:bootstrap`, jointly resamples `(u_t, z_t)` using `:block`, Jentsch & Lunsford 2019);
`:ab` requires `pattern::SVARPattern`; `:max_share` requires `target` and `horizons` (default `0:20`) or `band=(ω₁, ω₂)`;
`:svec` is the structural-VECM route (`identify_svec`).
"""
function irf(model::VARModel{T}, horizon::Int;
    method::Symbol=:cholesky, check_func=nothing, narrative_check=nothing,
    ci_method::Symbol=:none, n_boot::Int=200, conf_level::Real=DEFAULT_CI_MACRO,
    stationary_only::Bool=false,
    bootstrap::Symbol=:iid, block_length::Int=0, wild_dist::Symbol=:rademacher,
    dof_adjust::Bool=true,
    bias_correct::Bool=false, bias_reps::Int=0,
    shock_names::Union{Nothing,Vector{String}}=nothing,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    max_draws::Int=1000,
    set_inference::Symbol=:none,
    seed::Union{Integer,Nothing}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    normalize::Union{Nothing,Symbol}=nothing,
    shock_size::Union{Nothing,Pair}=nothing,
    kwargs...
) where {T<:AbstractFloat}

    # Reproducibility (T246/#345): a `seed` owns the RNG so bootstrap bands can be
    # reproduced bit-for-bit (the per-replication sub-seeding is thread-invariant).
    rng = _resolve_repro_rng(rng, seed)
    _validate_conf_level(conf_level)
    validate_option(ci_method, "ci_method", (:none, :bootstrap, :theoretical))
    _validate_data(model.Sigma, "Sigma")
    _validate_data(model.B, "B")
    _validate_compute_Q_kwargs(method, kwargs; caller="irf", include_common=true)
    user_norm = normalize
    eff_norm = user_norm === nothing ? :unit_variance : user_norm
    eff_norm in (:unit_variance, :unit_effect) || throw(ArgumentError(
        "normalize must be :unit_variance or :unit_effect, got :$eff_norm"))
    apply_unit_effect = (eff_norm === :unit_effect) &&
                        (method !== :proxy || shock_size !== nothing)
    # Kilian bias correction needs the bootstrap machinery to estimate Psi; with
    # any other ci_method it used to be silently ignored, returning the uncorrected
    # point under a kwarg that promised correction (#564).
    if bias_correct && ci_method != :bootstrap
        throw(ArgumentError(
            "bias_correct=true requires ci_method=:bootstrap (Kilian 1998 estimates " *
            "the coefficient bias by bootstrap); got ci_method=:$ci_method"))
    end
    # SID-05/19: set-identified methods return the pointwise median IRF with
    # identified-set bands. Bootstrap×rotations requires an explicit opt-in.
    if _is_set_identified(method)
        ci_method === :bootstrap && set_inference !== :bootstrap_x_rotations &&
            throw(ArgumentError("ci_method=:bootstrap with method=:$method mixes rotations; " *
                                "pass set_inference=:bootstrap_x_rotations to opt in"))
        ci_method === :theoretical &&
            throw(ArgumentError("ci_method=:theoretical with method=:$method: identified-set methods " *
                                "do not have theoretical residual-free coefficient bands; " *
                                "use the default identified-set bands or set_inference=:bootstrap_x_rotations"))
        if ci_method !== :bootstrap
            snames = if shock_names !== nothing
                length(shock_names) == nvars(model) || throw(ArgumentError(
                    "shock_names length ($(length(shock_names))) must match " *
                    "nvars ($(nvars(model)))",
                ))
                Vector{String}(shock_names)
            else
                _default_shock_names(nvars(model))
            end
            handler = get(_IRF_SETID_DISPATCH, method, nothing)
            handler === nothing && throw(ArgumentError("Unsupported set-identified IRF method: :$method"))
            return (handler(model, horizon, method, snames, check_func, narrative_check,
                            restrictions, max_draws, conf_level, set_inference,
                            apply_unit_effect, user_norm, shock_size, seed, rng, kwargs))::ImpulseResponse{T}
        end
    end
    if ci_method === :theoretical && _needs_residuals(method)
        throw(ArgumentError(
            "ci_method=:theoretical uses asymptotic coefficient and covariance distributions; method=:$method " *
            "identifies from residuals — use ci_method=:bootstrap"))
    end
    n = nvars(model)
    p = model.p
    Q = if method === :proxy && user_norm !== nothing
        compute_Q(model, method; horizon=horizon, check_func=check_func,
                  narrative_check=narrative_check, restrictions=restrictions,
                  max_draws=max_draws, transition_var=transition_var,
                  regime_indicator=regime_indicator, rng=rng, kwargs...,
                  normalize=user_norm)
    else
        compute_Q(model, method; horizon=horizon, check_func=check_func,
                  narrative_check=narrative_check, restrictions=restrictions,
                  max_draws=max_draws, transition_var=transition_var,
                  regime_indicator=regime_indicator, rng=rng, kwargs...)
    end

    # Jentsch & Lunsford (2019): i.i.d. residual bootstrap is invalid for proxy SVARs.
    # Rewrite before bands *and* the manifest so recorded `bootstrap` is `:block`.
    if method === :proxy && ci_method === :bootstrap && bootstrap === :iid
        bootstrap = :block
    end

    # Kilian (1998) bias-corrects the coefficient estimate itself, so the reported
    # point IRF must also use the bias-corrected B when bias_correct=true (#564).
    # Psi is estimated once here and reused for the outer bootstrap DGP/corrections.
    model_point = model
    Psi_point = nothing
    if bias_correct && ci_method == :bootstrap
        nb = bias_reps > 0 ? bias_reps : n_boot
        Psi_point = _estimate_var_bias(model, nb, bootstrap, rng;
                                       block_length=block_length, wild_dist=wild_dist,
                                       dof_adjust=dof_adjust)
        B_bc, _ = _kilian_bias_correction(model.B, Psi_point, n, p)
        model_point = VARModel(model.Y, p, B_bc, model.U, model.Sigma,
                               model.aic, model.bic, model.hqic, model.varnames)
        # Re-identify at the bias-corrected coefficients so the point Q matches.
        Q = if method === :proxy && user_norm !== nothing
            compute_Q(model_point, method; horizon=horizon, check_func=check_func,
                      narrative_check=narrative_check, restrictions=restrictions,
                      max_draws=max_draws, transition_var=transition_var,
                      regime_indicator=regime_indicator, rng=rng, kwargs...,
                      normalize=user_norm)
        else
            compute_Q(model_point, method; horizon=horizon, check_func=check_func,
                      narrative_check=narrative_check, restrictions=restrictions,
                      max_draws=max_draws, transition_var=transition_var,
                      regime_indicator=regime_indicator, rng=rng, kwargs...)
        end
    end
    Q_match = Q
    scale_specs = apply_unit_effect ? _unit_effect_specs(Q, model_point, shock_size) : nothing
    Q = _apply_irf_scale(Q, model_point, scale_specs)
    point_irf = compute_irf(model_point, Q, horizon)

    ci_lower, ci_upper = zeros(T, horizon, n, n), zeros(T, horizon, n, n)
    sim_irfs = nothing
    relabeled_frac = zero(T)
    if ci_method == :theoretical && method === :cholesky && !stationary_only && !apply_unit_effect
        # Exact Lütkepohl (2005, Proposition 3.6, §3.7.3) analytical delta-method bands
        # accounting jointly for coefficient (α) and innovation-covariance (vech Σ) uncertainty.
        se_arr = _lutkepohl_cholesky_irf_se(model_point, horizon)
        z = T(quantile(Normal(), 1 - (1 - T(conf_level)) / 2))
        ci_lower = point_irf .- z .* se_arr
        ci_upper = point_irf .+ z .* se_arr
    elseif ci_method != :none
        sim_irfs, relabeled_frac = _simulate_irfs(model, method, horizon, check_func, narrative_check, ci_method, n_boot;
                                  stationary_only=stationary_only,
                                  transition_var=transition_var, regime_indicator=regime_indicator,
                                  restrictions=restrictions,
                                  rng=rng, bootstrap=bootstrap, block_length=block_length,
                                  wild_dist=wild_dist, dof_adjust=dof_adjust,
                                  bias_correct=bias_correct,
                                  bias_reps=bias_reps, Psi_precomputed=Psi_point, Q_ref=Q_match,
                                  max_draws=max_draws, irf_scale=scale_specs, kwargs...)
        alpha = (1 - T(conf_level)) / 2
        @inbounds for h in 1:horizon, v in 1:n, s in 1:n
            d = @view sim_irfs[:, h, v, s]
            ci_lower[h, v, s], ci_upper[h, v, s] = quantile(d, alpha), quantile(d, 1 - alpha)
        end
    end

    snames = if shock_names !== nothing
        length(shock_names) == nvars(model) || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match " *
            "nvars ($(nvars(model)))",
        ))
        Vector{String}(shock_names)
    else
        model.varnames
    end
    cl = ci_method == :none ? zero(T) : T(conf_level)
    # Attach a reproducibility manifest whenever the bands consume randomness.
    _norm_s = user_norm === nothing ? nothing : String(user_norm)
    _ss_var = shock_size === nothing ? nothing :
        (first(shock_size) isa Integer ? Int(first(shock_size)) : String(first(shock_size)))
    _ss_val = shock_size === nothing ? nothing : Float64(last(shock_size))
    manifest = ci_method == :none ? nothing :
        capture_manifest(; seed=seed, rng=rng, data=model, settings=Dict{String,Any}(
            "method" => String(method), "ci_method" => String(ci_method),
            "n_boot" => n_boot, "stationary_only" => stationary_only,
            "bootstrap" => String(bootstrap), "block_length" => block_length,
            "wild_dist" => String(wild_dist), "bias_correct" => bias_correct,
            "bias_reps" => bias_reps, "relabeled_fraction" => relabeled_frac,
            "max_draws" => max_draws, "set_inference" => String(set_inference),
            "normalize" => _norm_s, "shock_size_var" => _ss_var,
            "shock_size_val" => _ss_val))
    ImpulseResponse{T}(point_irf, ci_lower, ci_upper, horizon,
                       model.varnames, snames, ci_method, sim_irfs, cl; manifest=manifest)
end

"""Skip a proxy/set-ID bootstrap draw on identification failure, not genuine bugs."""
function _is_skippable_proxy_boot_error(e::Exception)
    e isa IdentificationError && return true
    e isa ArgumentError && return occursin("too few finite observations", sprint(showerror, e))
    false
end

"""Elimination matrix `L_n` (`m × n²`, `m = n(n+1)÷2`): `vech(M) = L_n * vec(M)`."""
function _elimination_matrix(::Type{T}, n::Int) where {T<:AbstractFloat}
    m = div(n * (n + 1), 2)
    Ln = zeros(T, m, n * n)
    row = 0
    @inbounds for j in 1:n
        for i in j:n
            row += 1
            Ln[row, (j - 1) * n + i] = one(T)
        end
    end
    Ln
end

"""Moore-Penrose pseudoinverse `D_n⁺ = (D_n'D_n)⁻¹D_n'` of the duplication matrix (`m × n²`)."""
function _duplication_pinv(::Type{T}, n::Int) where {T<:AbstractFloat}
    m = div(n * (n + 1), 2)
    Dp = zeros(T, m, n * n)
    row = 0
    half = T(0.5)
    @inbounds for j in 1:n
        for i in j:n
            row += 1
            if i == j
                Dp[row, (j - 1) * n + i] = one(T)
            else
                Dp[row, (j - 1) * n + i] = half
                Dp[row, (i - 1) * n + j] = half
            end
        end
    end
    Dp
end

"""Commutation matrix `K_{nn}` (`n² × n²`): `K_{nn} * vec(M) = vec(M')`."""
function _commutation_matrix(::Type{T}, n::Int) where {T<:AbstractFloat}
    K = zeros(T, n * n, n * n)
    @inbounds for j in 1:n, i in 1:n
        K[(i - 1) * n + j, (j - 1) * n + i] = one(T)
    end
    K
end

"""
    _lutkepohl_cholesky_irf_se(model::VARModel{T}, horizon::Int) -> Array{T,3}

Analytical delta-method standard errors for orthogonalized (Cholesky) VAR impulse
responses following Lütkepohl (2005, Proposition 3.6, §3.7.3). Combines lag-coefficient
uncertainty `Σ_α = [(X'X)⁻¹]_{lags} ⊗ Σ_dof` with innovation-covariance uncertainty
`Σ_σ = (2 / dof_eff) * D_n⁺ (Σ̂ ⊗ Σ̂) D_n⁺'`, giving strictly positive impact (`h = 0`)
standard errors on the lower-triangular Cholesky factor `P`.
"""
function _lutkepohl_cholesky_irf_se(model::VARModel{T}, horizon::Int) where {T<:AbstractFloat}
    n, p = nvars(model), model.p
    _, X = construct_var_matrices(model.Y, p)
    T_eff, k = size(X, 1), size(X, 2)
    dof_eff = T_eff > k ? T_eff - k : T_eff
    XtX_inv = robust_inv(X' * X)

    # α = vec([A_1 … A_p]): Cov(α̂) = [(X'X)⁻¹]_{2:k, 2:k} ⊗ Σ_dof
    Sigma_dof = isempty(model.U) ? model.Sigma : (model.U' * model.U) / T(dof_eff)
    M_lags = XtX_inv[2:k, 2:k]
    Sigma_alpha = kron(M_lags, Sigma_dof)

    # σ = vech(Σ̂_ML): exact Wishart variance at Σ_dof simplifies to (2/dof_eff) D_n⁺ (Σ̂ ⊗ Σ̂) D_n⁺'
    Dp = _duplication_pinv(T, n)
    Sigma_sigma = (T(2) / T(dof_eff)) * (Dp * kron(model.Sigma, model.Sigma) * Dp')

    # H_P = ∂vec(P)/∂vech(Σ)' = L_n' [L_n (I_{n²} + K_{nn}) (P ⊗ I_n) L_n']⁻¹
    P = Matrix{T}(safe_cholesky(model.Sigma))
    Ln = _elimination_matrix(T, n)
    Knn = _commutation_matrix(T, n)
    In = Matrix{T}(I, n, n)
    In2 = Matrix{T}(I, n * n, n * n)
    M_P = Ln * (In2 + Knn) * kron(P, In) * Ln'
    H_P = Ln' * (M_P \ Matrix{T}(I, size(M_P, 1), size(M_P, 1)))

    # Companion matrix F and selector J = [I_n  0_{n × n(p-1)}]
    F = companion_matrix(model.B, n, p)
    Ft = Matrix{T}(F')
    np = n * p
    J = zeros(T, n, np)
    @inbounds for i in 1:n
        J[i, i] = one(T)
    end

    Phi = ma_coefficients(model.B, n, p, horizon)
    JFt = Vector{Matrix{T}}(undef, horizon)
    JFt[1] = copy(J)
    for m in 2:horizon
        JFt[m] = JFt[m - 1] * Ft
    end

    P_t_kron_I = kron(Matrix{T}(P'), In)
    se = zeros(T, horizon, n, n)
    G_h = zeros(T, n * n, n * np)

    for h_idx in 1:horizon
        fill!(G_h, zero(T))
        for m in 1:(h_idx - 1)
            G_h .+= kron(JFt[h_idx - m], Phi[m])
        end
        C_bar = kron(In, Phi[h_idx]) * H_P
        V_h = C_bar * Sigma_sigma * C_bar'
        if h_idx > 1
            C_h = P_t_kron_I * G_h
            V_h .+= C_h * Sigma_alpha * C_h'
        end
        @inbounds for j in 1:n, i in 1:n
            idx = (j - 1) * n + i
            se[h_idx, i, j] = (h_idx == 1 && i < j) ? zero(T) : sqrt(max(V_h[idx, idx], zero(T)))
        end
    end
    se
end

"""Draw `Σ* ~ Wishart_n(ν, (L*L') / ν)` via Bartlett decomposition (`E[Σ*] = L*L'`)."""
function _draw_wishart_cov(rng::AbstractRNG, L::AbstractMatrix{T}, df::Int) where {T<:AbstractFloat}
    n = size(L, 1)
    nu = max(df, n + 1)
    A = zeros(T, n, n)
    @inbounds for i in 1:n
        A[i, i] = sqrt(T(rand(rng, Chisq(nu - i + 1))))
        for j in 1:(i - 1)
            A[i, j] = randn(rng, T)
        end
    end
    M = L * A
    S = (M * M') / T(nu)
    Matrix{T}(Symmetric((S + S') / T(2)))
end

"""Simulate IRFs for confidence intervals (bootstrap or asymptotic).

`Psi_precomputed` optionally supplies a bias matrix already estimated by the caller
(so the point IRF and bands share the same Ψ under `bias_correct=true`; #564).
`Q_ref` is the point-estimate rotation; statistical-ID columns are matched to
`chol(Σ) * Q_ref` before `compute_irf` (SID-04). Returns `(sim_irfs, relabeled_fraction)`.
"""
function _simulate_irfs(model::VARModel{T}, method::Symbol, horizon::Int,
    check_func, narrative_check, ci_type::Symbol, reps::Int;
    stationary_only::Bool=false,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    rng::AbstractRNG=Random.default_rng(),
    bootstrap::Symbol=:iid, block_length::Int=0, wild_dist::Symbol=:rademacher,
    dof_adjust::Bool=true,
    bias_correct::Bool=false, bias_reps::Int=0,
    Psi_precomputed::Union{Nothing,AbstractMatrix}=nothing,
    Q_ref::Union{Nothing,AbstractMatrix}=nothing,
    max_draws::Int=1000,
    irf_scale=nothing,
    kwargs...
) where {T<:AbstractFloat}
    n, p = nvars(model), model.p
    bootstrap in (:iid, :wild, :block) || throw(ArgumentError(
        "bootstrap must be :iid, :wild, or :block; got :$bootstrap"))
    P_ref = (Q_ref !== nothing && _should_match_columns(method)) ?
        Matrix{T}(safe_cholesky(model.Sigma) * Q_ref) : nothing

    if ci_type == :bootstrap
        U, T_eff = model.U, size(model.U, 1)
        U_pool = _bootstrap_residual_pool(U, ncoefs(model); center=true, dof_adjust=dof_adjust)
        Y_init = model.Y[1:p, :]
        Z_eff = nothing
        if method === :proxy
            inst = get(kwargs, :instruments, get(kwargs, :instrument, nothing))
            inst === nothing && throw(ArgumentError(":proxy requires instruments"))
            Z_eff = inst isa AbstractVector ?
                reshape(collect(_align_instrument(inst, size(model.Y, 1), p, T_eff)), :, 1) :
                Matrix{T}(_align_instrument(inst, size(model.Y, 1), p, T_eff))
            Z_eff = _bootstrap_residual_pool(Matrix{T}(Z_eff), 0; center=true, dof_adjust=false)
            bootstrap === :iid && (bootstrap = :block)
        end

        # Kilian (1998) bootstrap-after-bootstrap: estimate the bias once, re-centre the DGP
        # at the corrected coefficients, and correct every outer draw by the same Ψ.
        B_dgp = model.B
        Psi = zeros(T, size(model.B))
        if bias_correct
            if Psi_precomputed !== nothing
                Psi = Matrix{T}(Psi_precomputed)
            else
                nb = bias_reps > 0 ? bias_reps : reps
                Psi = _estimate_var_bias(model, nb, bootstrap, rng;
                                         block_length=block_length, wild_dist=wild_dist,
                                         dof_adjust=dof_adjust)
            end
            B_dgp, _ = _kilian_bias_correction(model.B, Psi, n, p)
        end

        if stationary_only
            # Batched rejection sampling with DETERMINISTIC slot assignment (C-02, #990):
            # pre-draw all `max_iter` seeds upfront, evaluate in batches in ascending index
            # order, and stop as soon as `reps` stationary draws are collected. Bit-identical
            # across JULIA_NUM_THREADS without doing 10x wasted work.
            max_iter = 10 * reps
            seeds = rand(rng, UInt64, max_iter)
            sim_irfs = zeros(T, reps, horizon, n, n)
            n_valid = 0
            n_relabeled = 0
            start_idx = 1
            while n_valid < reps && start_idx <= max_iter
                remaining = reps - n_valid
                b_len = min(max_iter - start_idx + 1,
                            max(ceil(Int, 1.25 * remaining), min(32, max_iter - start_idx + 1)))
                batch_irfs = zeros(T, b_len, horizon, n, n)
                batch_passed = fill(false, b_len)
                batch_relabeled = fill(false, b_len)
                let start_idx = start_idx, batch_irfs = batch_irfs,
                    batch_passed = batch_passed, batch_relabeled = batch_relabeled
                    _parallel_for(b_len; greedy=true) do bi
                        it = start_idx + bi - 1
                        local_rng = Random.Xoshiro(seeds[it])
                        _suppress_warnings() do
                            U_boot, kw_boot = _resample_for_method(U_pool, Z_eff, bootstrap, local_rng, kwargs;
                                                                   block_length=block_length, wild_dist=wild_dist,
                                                                   k=0, center=false, dof_adjust=false)
                            Y_boot = _simulate_var(Y_init, B_dgp, U_boot, T_eff + p)
                            m = estimate_var(Y_boot, p; check_stability=false)
                            m = _apply_boot_bias_correction(m, Psi, n, p, bias_correct)
                            F = companion_matrix(m.B, n, p)
                            maximum(abs.(eigvals(F))) >= one(T) && return  # reject non-stationary draw
                            try
                                Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                                              narrative_check=narrative_check, restrictions=restrictions,
                                              max_draws=max_draws, transition_var=transition_var,
                                              regime_indicator=regime_indicator, rng=local_rng, kw_boot...)
                                Q, was_relabeled = _maybe_match_Q(Q, m, P_ref)
                                Q = _apply_irf_scale(Q, m, irf_scale)
                                batch_irfs[bi, :, :, :] = compute_irf(m, Q, horizon)
                                batch_relabeled[bi] = was_relabeled
                                batch_passed[bi] = true
                            catch e
                                ((method === :proxy && _is_skippable_proxy_boot_error(e)) ||
                                 (method in (:sign, :narrative, :arias) && e isa IdentificationError)) && return
                                rethrow()
                            end
                        end
                    end
                end
                @inbounds for bi in 1:b_len
                    batch_passed[bi] || continue
                    n_valid += 1
                    sim_irfs[n_valid, :, :, :] = @view batch_irfs[bi, :, :, :]
                    n_relabeled += batch_relabeled[bi]
                    n_valid == reps && break
                end
                start_idx += b_len
            end
            n_valid == 0 && throw(ConvergenceError(
                "No stationary bootstrap IRF draws obtained after $max_iter attempts " *
                "(all draws had companion spectral radius ≥ 1 or failed identification); " *
                "set stationary_only=false or re-specify a stationary VAR";
                iters=max_iter, max_iter=max_iter))
            n_valid < reps && @warn "Only $n_valid/$reps stationary bootstrap draws obtained after $max_iter iterations"
            if n_valid < reps
                sim_irfs = sim_irfs[1:n_valid, :, :, :]
            end
            frac = T(n_relabeled) / T(n_valid)
            return sim_irfs, frac
        else
            sim_irfs = zeros(T, reps, horizon, n, n)
            relabeled = fill(false, reps)
            allow_id_skip = method in (:proxy, :sign, :narrative, :arias)
            passed = allow_id_skip ? fill(false, reps) : nothing
            seeds = rand(rng, UInt64, reps)
            _parallel_for(reps; greedy=true) do r
                local_rng = Random.Xoshiro(seeds[r])
                _suppress_warnings() do
                    U_boot, kw_boot = _resample_for_method(U_pool, Z_eff, bootstrap, local_rng, kwargs;
                                                           block_length=block_length, wild_dist=wild_dist,
                                                           k=0, center=false, dof_adjust=false)
                    Y_boot = _simulate_var(Y_init, B_dgp, U_boot, T_eff + p)
                    m = estimate_var(Y_boot, p; check_stability=false)
                    m = _apply_boot_bias_correction(m, Psi, n, p, bias_correct)
                    try
                        Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                                      narrative_check=narrative_check, restrictions=restrictions,
                                      max_draws=max_draws, transition_var=transition_var,
                                      regime_indicator=regime_indicator, rng=local_rng, kw_boot...)
                        Q, was_relabeled = _maybe_match_Q(Q, m, P_ref)
                        Q = _apply_irf_scale(Q, m, irf_scale)
                        sim_irfs[r, :, :, :] = compute_irf(m, Q, horizon)
                        relabeled[r] = was_relabeled
                        passed !== nothing && (passed[r] = true)
                    catch e
                        ((method === :proxy && _is_skippable_proxy_boot_error(e)) ||
                         (method in (:sign, :narrative, :arias) && e isa IdentificationError)) && return
                        rethrow()
                    end
                end
            end
            if passed !== nothing
                kept = findall(passed)
                n_valid = length(kept)
                n_valid == 0 && throw(IdentificationError(
                    "All $reps :$method bootstrap draws failed identification"))
                n_valid < reps && @warn "Only $n_valid/$reps :$method bootstrap draws obtained"
                sim_irfs = sim_irfs[kept, :, :, :]
                return sim_irfs, T(count(relabeled[k] for k in kept)) / T(n_valid)
            end
            return sim_irfs, T(count(relabeled)) / T(reps)
        end
    elseif ci_type == :theoretical
        _, X = construct_var_matrices(model.Y, p)
        T_eff, k = size(X, 1), ncoefs(model)
        dof_eff = T_eff > k ? T_eff - k : T_eff
        Sigma_dof = isempty(model.U) ? model.Sigma : (model.U' * model.U) / T(dof_eff)
        L_V = safe_cholesky(robust_inv(X'X))
        L_S = safe_cholesky(model.Sigma)
        L_S_dof = safe_cholesky(Sigma_dof)

        if stationary_only
            max_iter = 10 * reps
            seeds = rand(rng, UInt64, max_iter)
            sim_irfs = zeros(T, reps, horizon, n, n)
            n_valid = 0
            n_relabeled = 0
            start_idx = 1
            while n_valid < reps && start_idx <= max_iter
                remaining = reps - n_valid
                b_len = min(max_iter - start_idx + 1,
                            max(ceil(Int, 1.25 * remaining), min(32, max_iter - start_idx + 1)))
                batch_irfs = zeros(T, b_len, horizon, n, n)
                batch_passed = fill(false, b_len)
                batch_relabeled = fill(false, b_len)
                let start_idx = start_idx, batch_irfs = batch_irfs,
                    batch_passed = batch_passed, batch_relabeled = batch_relabeled
                    _parallel_for(b_len; greedy=true) do bi
                        it = start_idx + bi - 1
                        local_rng = Random.Xoshiro(seeds[it])
                        _suppress_warnings() do
                            B_star = model.B + L_V * randn(local_rng, T, k, n) * L_S_dof'
                            F = companion_matrix(B_star, n, p)
                            maximum(abs.(eigvals(F))) >= one(T) && return  # reject non-stationary draw
                            Sigma_star = _draw_wishart_cov(local_rng, L_S, dof_eff)
                            # Keep Y so residual-free ID (e.g. :ab) can recover effective_nobs; U stays empty.
                            m = VARModel(model.Y, p, B_star, zeros(T, 0, n), Sigma_star, zero(T), zero(T), zero(T))
                            Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                                          narrative_check=narrative_check, restrictions=restrictions,
                                          max_draws=max_draws, transition_var=transition_var,
                                          regime_indicator=regime_indicator, rng=local_rng, kwargs...)
                            Q, was_relabeled = _maybe_match_Q(Q, m, P_ref)
                            Q = _apply_irf_scale(Q, m, irf_scale)
                            batch_irfs[bi, :, :, :] = compute_irf(m, Q, horizon)
                            batch_relabeled[bi] = was_relabeled
                            batch_passed[bi] = true
                        end
                    end
                end
                @inbounds for bi in 1:b_len
                    batch_passed[bi] || continue
                    n_valid += 1
                    sim_irfs[n_valid, :, :, :] = @view batch_irfs[bi, :, :, :]
                    n_relabeled += batch_relabeled[bi]
                    n_valid == reps && break
                end
                start_idx += b_len
            end
            n_valid == 0 && throw(ConvergenceError(
                "No stationary theoretical IRF draws obtained after $max_iter attempts " *
                "(all draws had companion spectral radius ≥ 1); set stationary_only=false " *
                "or re-specify a stationary VAR";
                iters=max_iter, max_iter=max_iter))
            n_valid < reps && @warn "Only $n_valid/$reps stationary theoretical draws obtained after $max_iter iterations"
            if n_valid < reps
                sim_irfs = sim_irfs[1:n_valid, :, :, :]
            end
            frac = T(n_relabeled) / T(n_valid)
            return sim_irfs, frac
        else
            sim_irfs = zeros(T, reps, horizon, n, n)
            relabeled = fill(false, reps)
            seeds = rand(rng, UInt64, reps)
            _parallel_for(reps; greedy=true) do r
                local_rng = Random.Xoshiro(seeds[r])
                _suppress_warnings() do
                    B_star = model.B + L_V * randn(local_rng, T, k, n) * L_S_dof'
                    Sigma_star = _draw_wishart_cov(local_rng, L_S, dof_eff)
                    # Keep Y so residual-free ID (e.g. :ab) can recover effective_nobs; U stays empty.
                    m = VARModel(model.Y, p, B_star, zeros(T, 0, n), Sigma_star, zero(T), zero(T), zero(T))
                    Q = compute_Q(m, method; horizon=horizon, check_func=check_func,
                                  narrative_check=narrative_check, restrictions=restrictions,
                                  max_draws=max_draws, transition_var=transition_var,
                                  regime_indicator=regime_indicator, rng=local_rng, kwargs...)
                    Q, was_relabeled = _maybe_match_Q(Q, m, P_ref)
                    Q = _apply_irf_scale(Q, m, irf_scale)
                    sim_irfs[r, :, :, :] = compute_irf(m, Q, horizon)
                    relabeled[r] = was_relabeled
                end
            end
            return sim_irfs, T(count(relabeled)) / T(reps)
        end
    end
    throw(ArgumentError(
        "Unsupported simulation ci_type :$ci_type; expected :bootstrap or :theoretical."))
end

"""Simulate VAR data from initial conditions and innovations."""
function _simulate_var(Y_init::AbstractMatrix{T}, B::AbstractMatrix{T},
                       U::AbstractMatrix{T}, T_total::Int) where {T<:AbstractFloat}
    p, n = size(Y_init)
    Y = zeros(T, T_total, n)
    Y[1:p, :] = Y_init

    A = extract_ar_coefficients(B, n, p)
    intercept = @view B[1, :]

    @inbounds for t in (p+1):T_total
        Y[t, :] = intercept
        for i in 1:p
            Y[t, :] .+= A[i] * @view(Y[t-i, :])
        end
        Y[t, :] .+= @view(U[t-p, :])
    end
    Y
end

# =============================================================================
# Bayesian IRF
# =============================================================================

"""
    irf(post::BVARPosterior, horizon; method=:cholesky, data=Matrix{Float64}(undef, 0, 0),
        quantiles=[0.16, 0.5, 0.84], point_estimate=:mean, ...) -> BayesianImpulseResponse

Compute Bayesian IRFs from posterior draws with posterior quantiles.
Uses posterior mean as central tendency by default (pass `point_estimate=:median` for median).

# Arguments
- `post::BVARPosterior`: Posterior draws from [`estimate_bvar`](@ref).
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `method::Symbol=:cholesky`: Identification method (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:arias`, `:fastica`, `:jade`, `:sobi`, `:dcov`, `:hsic`, `:student_t`, `:mixture_normal`, `:pml`, `:skew_normal`, `:nongaussian_ml`, `:markov_switching`, `:garch`, `:smooth_transition`, or `:external_volatility`).
- `data::AbstractMatrix=Matrix{Float64}(undef, 0, 0)`: Optional override data matrix (defaults to `post.data`).
- `check_func=nothing`: Sign restriction predicate for `:sign` or `:narrative`.
- `narrative_check=nothing`: Narrative restriction predicate for `:narrative`.
- `quantiles::Vector{<:Real}=[0.16, 0.5, 0.84]`: Posterior quantile levels for credible bands.
- `threaded::Bool=true`: Parallelize across posterior draws when `Threads.nthreads() > 1`.
- `central::Union{Nothing,Symbol}=nothing`: Canonical central tendency summary (`:mean` or `:median`, overrides `point_estimate` when specified).
- `point_estimate::Symbol=:mean`: Central tendency summary (`:mean` or `:median`, alias for `central`).
- `shock_names::Union{Nothing,Vector{String}}=nothing`: Optional labels for structural shocks.
- `max_draws::Int=1000`: Maximum Haar rotation draws for set-identified methods.
- `transition_var::Union{Nothing,AbstractVector}=nothing`: Transition variable required for `method=:smooth_transition`.
- `regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing`: Regime indicator required for `method=:external_volatility`.
- `restrictions=nothing`: Structured zero/sign restrictions (`SVARRestrictions`) for `method=:arias`.
- `normalize::Union{Nothing,Symbol}=nothing`: Shock normalization (`:unit_variance` or `:unit_effect`).
- `shock_size::Union{Nothing,Pair}=nothing`: Target `(variable => value)` impact scale when `normalize=:unit_effect`.
- `n_draws::Union{Nothing,Int}=nothing`: Optional cap on the number of posterior draws processed (`1:min(n_draws, post.n_draws)`).

Uses `process_posterior_samples` and `compute_posterior_quantiles` from bayesian_utils.jl.
"""
function irf(post::BVARPosterior, horizon::Int;
    method::Symbol=:cholesky, data::AbstractMatrix=Matrix{Float64}(undef, 0, 0),
    check_func=nothing, narrative_check=nothing, quantiles::Vector{<:Real}=[0.16, 0.5, 0.84],
    threaded::Bool=true, point_estimate::Symbol=:mean,
    central::Union{Nothing,Symbol}=nothing,
    shock_names::Union{Nothing,Vector{String}}=nothing,
    max_draws::Int=1000,
    transition_var::Union{Nothing,AbstractVector}=nothing,
    regime_indicator::Union{Nothing,AbstractVector{Int}}=nothing,
    restrictions=nothing,
    normalize::Union{Nothing,Symbol}=nothing,
    shock_size::Union{Nothing,Pair}=nothing,
    n_draws::Union{Nothing,Int}=nothing,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    kwargs...
)
    post = _subsample_bvar_posterior(post, n_draws)
    rng = _resolve_repro_rng(rng, seed)
    est_central = _resolve_bvar_central(point_estimate, central)
    use_data = isempty(data) ? post.data : data
    _validate_narrative_data(method, use_data)
    apply_ue = _unit_effect_requested(normalize)

    n = post.n
    ET = eltype(use_data)

    # Weighted identified-set summary; do not fall through to compute_Q (n_draws=1, unweighted).
    if method === :arias || (method === :narrative && restrictions !== nothing && check_func === nothing)
        rng_a, n_rot, cw, n_nar = _arias_posterior_kwargs(max_draws; rng=rng, kwargs...)
        use_data_a = isempty(data) ? nothing : data
        rset = _arias_from_bvar_posterior(post, restrictions, horizon;
            data=use_data_a, n_rotations=n_rot, quantiles=quantiles,
            rng=rng_a, compute_weights=cw, n_narrative_sims=n_nar)
        bir = irf(rset; quantiles=collect(quantiles), central=est_central)
        snames = isnothing(shock_names) ? bir.shocks : Vector{String}(shock_names)
        if apply_ue
            draws = copy(bir._draws)
            specs = _unit_effect_specs_from_irf(bir.point_estimate, post.varnames, shock_size)
            _scale_irf_draws!(draws, specs)
            H_a, n1, n2 = size(draws, 2), size(draws, 3), size(draws, 4)
            q_vec = bir.quantile_levels
            qarr = zeros(ET, H_a, n1, n2, length(q_vec))
            mean_irf = zeros(ET, H_a, n1, n2)
            w = rset.weights
            @inbounds for h in 1:H_a, i in 1:n1, j in 1:n2
                vals = @view draws[:, h, i, j]
                mean_irf[h, i, j] = est_central === :median ? _weighted_quantile(vals, w, ET(0.5)) : sum(w .* vals)
                for (qi, q) in enumerate(q_vec)
                    qarr[h, i, j, qi] = _weighted_quantile(vals, w, q)
                end
            end
            return BayesianImpulseResponse{ET}(qarr, mean_irf, H_a, bir.variables, snames,
                q_vec, draws, bir.n_requested, bir.n_effective, bir.n_failed;
                _weights=bir._weights, _draw_indices=bir._draw_indices)
        end
        shock_names === nothing && return bir
        return BayesianImpulseResponse{ET}(bir.quantiles, bir.point_estimate, bir.horizon,
            bir.variables, snames, bir.quantile_levels, bir._draws,
            bir.n_requested, bir.n_effective, bir.n_failed;
            _weights=bir._weights, _draw_indices=bir._draw_indices)
    end

    # ADRR (2018) importance-weighted identified-set posterior for :sign / :narrative
    if method === :sign || method === :narrative
        n_nar_sims = Int(get(kwargs, :n_narrative_sims, 200))
        extra_kw = Base.structdiff((; kwargs...), NamedTuple{(:n_narrative_sims,)})
        _validate_compute_Q_kwargs(method, extra_kw; caller="irf(::BVARPosterior)", include_common=true)
        all_irfs, w_norm, valid_idx = _process_bvar_setid_weighted(
            post, method, horizon;
            use_data=use_data, check_func=check_func, narrative_check=narrative_check,
            max_draws=max_draws, n_narrative_sims=n_nar_sims, threaded=threaded, rng=rng)
        samples = length(valid_idx)
        if apply_ue
            irf_ref = Array{ET,3}(undef, horizon, n, n)
            @inbounds for h in 1:horizon, i in 1:n, j in 1:n
                irf_ref[h, i, j] = sum(w_norm .* @view(all_irfs[:, h, i, j]))
            end
            specs = _unit_effect_specs_from_irf(irf_ref, post.varnames, shock_size)
            _scale_irf_draws!(all_irfs, specs)
        end
        q_vec = ET.(quantiles)
        irf_q = zeros(ET, horizon, n, n, length(q_vec))
        irf_m = zeros(ET, horizon, n, n)
        @inbounds for h in 1:horizon, i in 1:n, j in 1:n
            vals = @view all_irfs[:, h, i, j]
            irf_m[h, i, j] = est_central === :median ? _weighted_quantile(vals, w_norm, ET(0.5)) : sum(w_norm .* vals)
            for (qi, q) in enumerate(q_vec)
                irf_q[h, i, j, qi] = _weighted_quantile(vals, w_norm, q)
            end
        end
        snames = isnothing(shock_names) ? post.varnames : shock_names
        n_req = post.n_draws
        return BayesianImpulseResponse{ET}(irf_q, irf_m, horizon, post.varnames, snames, q_vec, all_irfs,
                                          n_req, samples, n_req - samples;
                                          _weights=w_norm, _draw_indices=valid_idx)
    end

    _validate_compute_Q_kwargs(method, kwargs; caller="irf(::BVARPosterior)", include_common=true)

    # Process posterior samples using shared utility (retaining originating draw indices)
    results, samples, valid_idx = _process_posterior_samples_indexed(post,
        (m, Q, h) -> compute_irf(m, Q, h);
        data=use_data, method=method, horizon=horizon,
        check_func=check_func, narrative_check=narrative_check,
        max_draws=max_draws,
        transition_var=transition_var, regime_indicator=regime_indicator,
        restrictions=restrictions, threaded=threaded, rng=rng, kwargs...
    )

    # Stack results into single array
    all_irfs = stack_posterior_results(results, (horizon, n, n), ET)
    if apply_ue
        irf_ref = dropdims(mean(all_irfs; dims=1), dims=1)
        specs = _unit_effect_specs_from_irf(irf_ref, post.varnames, shock_size)
        _scale_irf_draws!(all_irfs, specs)
    end

    # Compute quantiles using shared utility (threaded for large arrays)
    q_vec = ET.(quantiles)
    use_threaded = threaded || (samples * horizon * n * n > 100000)
    irf_q, irf_m = compute_posterior_quantiles(all_irfs, q_vec; threaded=use_threaded, central=est_central)

    snames = isnothing(shock_names) ? post.varnames : shock_names
    # MC honesty (#244): process_posterior_samples drops non-stationary / unidentified draws.
    n_req = post.n_draws
    BayesianImpulseResponse{ET}(irf_q, irf_m, horizon, post.varnames, snames, q_vec, all_irfs,
                                n_req, samples, n_req - samples; _draw_indices=valid_idx)
end

"""
    irf(r::BayesianSetIdentifiedSVAR; quantiles=[0.16, 0.5, 0.84]) -> BayesianImpulseResponse

IRF view of a [`BayesianSetIdentifiedSVAR`](@ref).

Quantiles are always recomputed from draws and importance weights (same as
[`fevd`](@ref)), so requested levels are honored even when they differ from the
stored `irf_quantiles`.

# Keyword Arguments
- `quantiles::Vector{<:Real}=[0.16, 0.5, 0.84]`: Credible-band quantile levels.
- `central::Symbol=:mean`: Weighted central tendency summary (`:mean` or `:median`).
"""
function irf(r::BayesianSetIdentifiedSVAR{T}; quantiles::Vector{<:Real}=[0.16, 0.5, 0.84],
             central::Symbol=:mean) where {T<:AbstractFloat}
    central in (:mean, :median) ||
        throw(ArgumentError("central must be :mean or :median, got :$central"))
    H = size(r.irf_draws, 2)
    n_acc = size(r.irf_draws, 1)
    q_vec = T.(quantiles)
    n1, n2 = size(r.irf_draws, 3), size(r.irf_draws, 4)
    qarr = zeros(T, H, n1, n2, length(q_vec))
    mean_irf = zeros(T, H, n1, n2)
    w = r.weights
    for h in 1:H, i in axes(r.irf_draws, 3), j in axes(r.irf_draws, 4)
        vals = @view r.irf_draws[:, h, i, j]
        mean_irf[h, i, j] = central === :median ? _weighted_quantile(vals, w, T(0.5)) : sum(w .* vals)
        for (qi, q) in enumerate(q_vec)
            qarr[h, i, j, qi] = _weighted_quantile(vals, w, q)
        end
    end
    n_req = n_acc + r.n_unidentified
    didx = isempty(r._draw_indices) ? nothing : copy(r._draw_indices)
    BayesianImpulseResponse{T}(qarr, mean_irf, H, r.varnames, r.varnames, q_vec, r.irf_draws,
                               n_req, n_acc, r.n_unidentified;
                               _weights=copy(w), _draw_indices=didx)
end

# =============================================================================
# Structural LP IRF Accessor
# =============================================================================

"""
    irf(slp::StructuralLP) -> ImpulseResponse

Extract the impulse response object from a structural LP result.
"""
irf(slp::StructuralLP) = slp.irf

function irf(slp::StructuralLP{T}, horizon::Int) where {T<:AbstractFloat}
    H_max = slp.irf.horizon
    (1 <= horizon <= H_max) || throw(ArgumentError(
        "horizon must be in 1:$H_max for StructuralLP, got $horizon"))
    horizon == H_max && return slp.irf
    r = slp.irf
    draws = r._draws === nothing ? nothing : r._draws[:, 1:horizon, :, :]
    ImpulseResponse{T}(
        r.values[1:horizon, :, :], r.ci_lower[1:horizon, :, :], r.ci_upper[1:horizon, :, :],
        horizon, copy(r.variables), copy(r.shocks), r.ci_type, draws, r._conf_level;
        manifest=r.manifest,
    )
end

# =============================================================================
# Local Projection IRF
# =============================================================================

function _slice_lp_irf(res::LPImpulseResponse{T}, horizon::Int) where {T<:AbstractFloat}
    (0 <= horizon <= res.horizon) || throw(ArgumentError(
        "horizon must be in 0:$(res.horizon), got $horizon"))
    horizon == res.horizon && return res
    idx = 1:(horizon + 1)
    cross_cov = res._cross_cov === nothing ? nothing : [S[idx, idx] for S in res._cross_cov]
    LPImpulseResponse{T}(
        res.values[idx, :], res.ci_lower[idx, :], res.ci_upper[idx, :],
        res.se[idx, :], horizon, copy(res.response_vars), res.shock_var,
        res.cov_type, res.conf_level, cross_cov,
    )
end

"""
    irf(model::LPModel{T}; conf_level=DEFAULT_CI_MACRO, ci_method=:analytical, bootstrap=:wild, …)
        -> LPImpulseResponse{T}
    irf(model::LPModel{T}, horizon::Int; ...) -> LPImpulseResponse{T}

Extract impulse response functions with confidence intervals from an LP model.

# Confidence intervals
- `ci_method=:analytical` (default) — HAC (Newey-West or White) standard errors from the
  estimated `vcov`, unchanged from before.
- `ci_method=:bootstrap` — percentile bands from a **fixed-design residual bootstrap**.
  At each horizon the regressor matrix is held fixed and only the errors are resampled:
  `y* = X_h·β̂_h + u*`, refit by OLS. Holding the design fixed is what makes this valid for
  LP, where the regressors are predetermined but the errors are MA(h)-correlated by
  construction.

# Bootstrap options
- `bootstrap::Symbol=:wild` — `:wild` (default here, unlike the VAR, because LP residuals are
  serially correlated *and* often heteroskedastic), `:block`, or `:iid`.
- `block_length::Int=0` — moving-block length; `0` selects `⌈T^{1/3}⌉`.
- `wild_dist::Symbol=:rademacher` — or `:mammen`.
- `dof_adjust::Bool=true` — center horizon residuals and apply Stine (1987) `sqrt(T_h / (T_h - k_h))` rescaling before resampling.
- `n_boot::Int=500`, `rng`/`seed` for reproducibility.

The point estimates and standard errors are the analytical ones in both cases; only the
bands change, so switching `ci_method` never moves the reported IRF.
"""
function irf(model::LPModel{T}; conf_level::Real=DEFAULT_CI_MACRO,
             ci_method::Symbol=:analytical, bootstrap::Symbol=:wild,
             block_length::Int=0, wild_dist::Symbol=:rademacher,
             dof_adjust::Bool=true,
             n_boot::Int=500, seed::Union{Integer,Nothing}=nothing,
             rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    ci_method in (:analytical, :bootstrap) || throw(ArgumentError(
        "ci_method must be :analytical or :bootstrap; got :$ci_method"))
    # Validate BEFORE the threaded bootstrap loop: an ArgumentError raised inside
    # `Threads.@threads` surfaces as a TaskFailedException, which is a worse diagnostic.
    bootstrap in (:iid, :wild, :block) || throw(ArgumentError(
        "bootstrap must be :iid, :wild, or :block; got :$bootstrap"))
    wild_dist in (:rademacher, :mammen) || throw(ArgumentError(
        "wild_dist must be :rademacher or :mammen; got :$wild_dist"))
    irf_data = extract_shock_irf(model.B, model.vcov, model.response_vars, 2;
                                  conf_level=conf_level)

    ci_lower, ci_upper = irf_data.ci_lower, irf_data.ci_upper
    if ci_method == :bootstrap
        rng = _resolve_repro_rng(rng, seed)
        ci_lower, ci_upper = _lp_irf_bootstrap_bands(model, T(conf_level), n_boot, bootstrap,
                                                     block_length, wild_dist, rng;
                                                     dof_adjust=dof_adjust)
    end

    response_names = model.varnames[model.response_vars]
    shock_name = model.varnames[model.shock_var]
    cov_type_sym = _cov_estimator_symbol(model.cov_estimator)
    ctrl = _lp_control_vars(model)
    cross_cov = [_lp_shock_irf_covariance(model.Y, model.shock_var, model.horizon,
                                          model.lags, model.response_vars,
                                          model.cov_estimator, j; control_vars=ctrl)
                 for j in 1:length(model.response_vars)]

    LPImpulseResponse{T}(irf_data.values, ci_lower, ci_upper,
                         irf_data.se, model.horizon, response_names, shock_name,
                         cov_type_sym, T(conf_level), cross_cov)
end

function irf(model::LPModel{T}, horizon::Int; kwargs...) where {T<:AbstractFloat}
    _slice_lp_irf(irf(model; kwargs...), horizon)
end

"""
    _lp_irf_bootstrap_bands(model, conf_level, reps, scheme, block_length, wild_dist, rng)
        → (ci_lower, ci_upper)

Percentile bands for the LP shock coefficient by a fixed-design residual bootstrap, run
horizon by horizon.

The design `X_h` is rebuilt from the model's own data and reused across replications, so the
only randomness is in the resampled errors. Replication seeds are drawn up front and each
result written to its own slot, making the bands invariant to thread scheduling ([T144]).
"""
function _lp_irf_bootstrap_bands(model::LPModel{T}, conf_level::T, reps::Int,
                                 scheme::Symbol, block_length::Int, wild_dist::Symbol,
                                 rng::AbstractRNG; dof_adjust::Bool=true) where {T<:AbstractFloat}
    H = model.horizon
    nr = length(model.response_vars)
    ci_lower = Matrix{T}(undef, H + 1, nr)
    ci_upper = Matrix{T}(undef, H + 1, nr)
    alpha = (1 - conf_level) / 2

    ctrl = _lp_control_vars(model)
    for h in 0:H
        _, X_h, _ = construct_lp_matrices(model.Y, model.shock_var, h, model.lags;
                                          response_vars=model.response_vars,
                                          control_vars=ctrl)
        B_h = model.B[h+1]
        U_h = _bootstrap_residual_pool(model.residuals[h+1], size(X_h, 2);
                                       center=true, dof_adjust=dof_adjust)
        fitted = X_h * B_h
        XtX_inv = _equilibrated_gram_inv(X_h' * X_h)
        eff_bl = block_length > 0 ? block_length : max(_default_block_length(size(U_h, 1)), h + 1)
        draws = zeros(T, reps, nr)
        seeds = rand(rng, UInt64, reps)
        let X_h = X_h, U_h = U_h, fitted = fitted, XtX_inv = XtX_inv, draws = draws, seeds = seeds, eff_bl = eff_bl, h = h
            _parallel_for(reps; greedy=true) do r
                local_rng = Random.Xoshiro(seeds[r])
                U_star = scheme === :wild ?
                    _lp_block_wild_resample(U_h, h, eff_bl, wild_dist, local_rng) :
                    _resample_residuals(U_h, scheme, local_rng;
                                        block_length=eff_bl, wild_dist=wild_dist,
                                        k=0, center=false, dof_adjust=false)
                B_star = XtX_inv * (X_h' * (fitted + U_star))
                @inbounds for j in 1:nr
                    draws[r, j] = B_star[2, j]     # row 2 is the shock coefficient
                end
            end
        end
        @inbounds for j in 1:nr
            d = @view draws[:, j]
            ci_lower[h+1, j] = quantile(d, alpha)
            ci_upper[h+1, j] = quantile(d, 1 - alpha)
        end
    end
    return (ci_lower, ci_upper)
end

# =============================================================================
# Cumulative IRF
# =============================================================================

"""
    cumulative_irf(irf::LPImpulseResponse{T}) -> LPImpulseResponse{T}

Compute cumulative impulse response: Σₛ₌₀ʰ β_s.
"""
function cumulative_irf(irf::LPImpulseResponse{T}) where {T<:AbstractFloat}
    cum_values = cumsum(irf.values, dims=1)
    cum_se = _cumulative_lp_se(irf)

    z = T(quantile(Normal(), 1 - (1 - irf.conf_level) / 2))
    cum_ci_lower = cum_values .- z .* cum_se
    cum_ci_upper = cum_values .+ z .* cum_se

    LPImpulseResponse{T}(cum_values, cum_ci_lower, cum_ci_upper, cum_se, irf.horizon,
                         irf.response_vars, irf.shock_var, irf.cov_type, irf.conf_level)
end

"""
    cumulative_irf(irf_result::ImpulseResponse{T}) -> ImpulseResponse{T}

Compute cumulative impulse response for VAR models: Σₛ₌₀ʰ IRF_s.

When raw bootstrap/simulation draws are available, cumulates each draw first
then extracts quantiles — the statistically correct approach since quantiles
are NOT additive: Q_α(A+B) ≠ Q_α(A) + Q_α(B).
"""
function cumulative_irf(irf_result::ImpulseResponse{T}) where {T<:AbstractFloat}
    cum_values = cumsum(irf_result.values, dims=1)

    if irf_result._draws !== nothing && irf_result._conf_level > zero(T)
        # Correct approach: cumulate each draw, then extract (weighted) quantiles
        cum_draws = cumsum(irf_result._draws, dims=2)
        alpha = (one(T) - irf_result._conf_level) / 2
        horizon, nv, ns = size(cum_values)
        cum_lower = zeros(T, horizon, nv, ns)
        cum_upper = zeros(T, horizon, nv, ns)
        w = _get_irf_weights(irf_result)
        use_w = w !== nothing && length(w) == size(cum_draws, 1)
        is_set_id = irf_result.ci_type === :identified_set
        @inbounds for h in 1:horizon, v in 1:nv, s in 1:ns
            d = @view cum_draws[:, h, v, s]
            if use_w
                cum_lower[h, v, s] = _weighted_quantile(d, w, alpha)
                cum_upper[h, v, s] = _weighted_quantile(d, w, one(T) - alpha)
                is_set_id && (cum_values[h, v, s] = _weighted_quantile(d, w, T(0.5)))
            else
                cum_lower[h, v, s] = quantile(d, alpha)
                cum_upper[h, v, s] = quantile(d, one(T) - alpha)
                is_set_id && (cum_values[h, v, s] = quantile(d, T(0.5)))
            end
        end
    else
        # Fallback for no-CI case (ci_lower/ci_upper are zeros)
        cum_lower = cumsum(irf_result.ci_lower, dims=1)
        cum_upper = cumsum(irf_result.ci_upper, dims=1)
    end

    ImpulseResponse{T}(cum_values, cum_lower, cum_upper, irf_result.horizon,
                       irf_result.variables, irf_result.shocks, irf_result.ci_type)
end

"""
    cumulative_irf(irf_result::BayesianImpulseResponse{T}) -> BayesianImpulseResponse{T}

Compute cumulative Bayesian impulse response: Σₛ₌₀ʰ IRF_s.

When raw posterior draws are available, cumulates each draw first then
extracts (importance-weighted when present) quantiles — the statistically correct approach.
"""
function cumulative_irf(irf_result::BayesianImpulseResponse{T}) where {T<:AbstractFloat}
    cum_pe = cumsum(irf_result.point_estimate, dims=1)

    if irf_result._draws !== nothing
        # Correct approach: cumulate each draw, then extract (weighted) quantiles
        cum_draws = cumsum(irf_result._draws, dims=2)
        q_vec = irf_result.quantile_levels
        horizon, nv, ns = size(cum_pe)
        nq = length(q_vec)
        cum_quantiles = zeros(T, horizon, nv, ns, nq)
        w = _get_irf_weights(irf_result)
        use_w = w !== nothing && length(w) == size(cum_draws, 1)
        @inbounds for h in 1:horizon, v in 1:nv, s in 1:ns
            d = @view cum_draws[:, h, v, s]
            for (qi, q) in enumerate(q_vec)
                cum_quantiles[h, v, s, qi] = use_w ? _weighted_quantile(d, w, q) : quantile(d, q)
            end
        end
    else
        cum_quantiles = cumsum(irf_result.quantiles, dims=1)
    end

    # Cumulation is a deterministic transform of the same draws — propagate the MC counts.
    BayesianImpulseResponse{T}(cum_quantiles, cum_pe, irf_result.horizon,
                               irf_result.variables, irf_result.shocks, irf_result.quantile_levels,
                               nothing, irf_result.n_requested, irf_result.n_effective, irf_result.n_failed)
end

# =============================================================================
# Reproducibility (T246 / #345)
# =============================================================================

"""
    reproduce(ir::ImpulseResponse, model::VARModel;
              restrictions=nothing, check_func=nothing, narrative_check=nothing,
              instruments=nothing, transition_var=nothing, regime_indicator=nothing,
              kwargs...) -> ReproReport

Re-run the bootstrap or set-identification computation that produced `ir` from its
manifest's recorded seed and settings (including `normalize`, `shock_size`, and
`max_draws`) and check the point IRF and bands match bit-for-bit. The source `model`
is passed explicitly (not retained on the IRF result). For methods that depend on
non-serializable callables, structured restrictions, or external series, re-supply
`restrictions` (`:arias`), `check_func` (`:sign`/`:narrative`), `narrative_check`
(`:narrative`), `instruments` (`:proxy`), `transition_var` (`:smooth_transition`), or
`regime_indicator` (`:external_volatility`); omitting a required callable returns a
`ReproReport` with `matched === missing` explaining which keyword to supply.

```julia
model = estimate_var(Y, 2)
ir = irf(model, 20; ci_method=:bootstrap, n_boot=200, seed=20260717)
reproduce(ir, model)   # ReproReport: PASS
```
"""
function reproduce(ir::ImpulseResponse, model::VARModel;
                   restrictions=nothing, check_func=nothing, narrative_check=nothing,
                   instruments=nothing, transition_var=nothing, regime_indicator=nothing,
                   kwargs...)
    m = ir.manifest
    m === nothing && return _no_manifest_report("ImpulseResponse")
    m.seed === nothing && return _no_seed_report(m, "irf(model, H; ci_method=:bootstrap, seed=N)")
    hchk = _verify_repro_source_hash(m, model, "VARModel")
    hchk !== nothing && return hchk
    s = m.settings
    meth = Symbol(get(s, "method", "cholesky"))
    ci_raw = Symbol(get(s, "ci_method", get(s, "ci_type", "bootstrap")))
    ci_m = ci_raw === :identified_set ? :none : ci_raw

    # Non-serializable callables, restrictions, or external series must be re-supplied
    if meth === :sign && check_func === nothing
        return _needs_callable_report("ImpulseResponse (method=:sign)",
            "reproduce(ir, model; check_func=...)")
    elseif meth === :narrative && (check_func === nothing || narrative_check === nothing)
        return _needs_callable_report("ImpulseResponse (method=:narrative)",
            "reproduce(ir, model; check_func=..., narrative_check=...)")
    elseif meth === :arias && restrictions === nothing
        return _needs_callable_report("ImpulseResponse (method=:arias)",
            "reproduce(ir, model; restrictions=...)")
    elseif meth === :proxy && instruments === nothing
        return _needs_callable_report("ImpulseResponse (method=:proxy)",
            "reproduce(ir, model; instruments=...)")
    elseif meth === :smooth_transition && transition_var === nothing
        return _needs_callable_report("ImpulseResponse (method=:smooth_transition)",
            "reproduce(ir, model; transition_var=...)")
    elseif meth === :external_volatility && regime_indicator === nothing
        return _needs_callable_report("ImpulseResponse (method=:external_volatility)",
            "reproduce(ir, model; regime_indicator=...)")
    end

    norm_raw = get(s, "normalize", nothing)
    norm_kw = norm_raw === nothing ? nothing : Symbol(norm_raw)
    ss_var = get(s, "shock_size_var", nothing)
    ss_val = get(s, "shock_size_val", nothing)
    ss_kw = (ss_var === nothing || ss_val === nothing) ? nothing : (ss_var => Float64(ss_val))

    extra = Dict{Symbol,Any}(pairs(kwargs))
    instruments !== nothing && (extra[:instruments] = instruments)
    if meth === :arias
        for _ak in (:compute_weights, :normalize_weights, :n_rotations, :n_draws, :n_narrative_sims)
            if haskey(s, String(_ak)) && !haskey(extra, _ak)
                extra[_ak] = s[String(_ak)]
            end
        end
    end

    fresh = irf(model, ir.horizon;
                method = meth,
                ci_method = ci_m,
                n_boot = Int(get(s, "n_boot", get(s, "reps", ir._draws === nothing ? 0 : size(ir._draws, 1)))),
                conf_level = ir._conf_level > 0 ? ir._conf_level : DEFAULT_CI_MACRO,
                stationary_only = Bool(get(s, "stationary_only", false)),
                bootstrap = Symbol(get(s, "bootstrap", "iid")),
                block_length = Int(get(s, "block_length", 0)),
                wild_dist = Symbol(get(s, "wild_dist", "rademacher")),
                bias_correct = Bool(get(s, "bias_correct", false)),
                bias_reps = Int(get(s, "bias_reps", 0)),
                shock_names = ir.shocks,
                restrictions = restrictions,
                check_func = check_func,
                narrative_check = narrative_check,
                transition_var = transition_var,
                regime_indicator = regime_indicator,
                max_draws = Int(get(s, "max_draws", 1000)),
                set_inference = Symbol(get(s, "set_inference", "none")),
                normalize = norm_kw,
                shock_size = ss_kw,
                seed = m.seed,
                extra...)
    diffs = [_repro_field_diff("values", ir.values, fresh.values),
             _repro_field_diff("ci_lower", ir.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", ir.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, m)
end

# Single-argument form: the source model is required (not retained on the result).
reproduce(::ImpulseResponse) =
    _needs_source_report("bootstrap ImpulseResponse", "reproduce(ir, model)")
