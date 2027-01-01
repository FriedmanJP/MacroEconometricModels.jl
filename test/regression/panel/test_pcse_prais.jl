# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# EV-25 (#433): Beck-Katz panel-corrected SE (PCSE) + Prais-Winsten AR(1) FGLS.
#
# Oracle discipline (external PCSE reference packages are NOT available in this environment):
#   Layer 1 — analytic identity / limiting case (PRIMARY):
#     * the time-by-time PCSE meat equals the block-Kronecker (Σ̂⊗I) sandwich,
#       recomputed independently inside the test on a small balanced panel;
#     * a diagonal, homoskedastic, balanced Σ̂ (no cross-section correlation) makes
#       PCSE SEs ≈ OLS SEs (loose tolerance).
#   Layer 2 — hand recomputation of the AR(1) formula and ρ̂ recovery on a seeded
#     AR(1) panel (ρ̂ ≈ true ρ), and the Prais-Winsten first-obs √(1-ρ̂²) weight is
#     PRESENT (omitting it silently degrades to Cochrane-Orcutt).
#   Layer 3 — self-consistency: :pcse point estimates == :ols point estimates.
# No published external reference numerics are hard-coded;
# where such a value would go, the property/identity oracles above stand in.

using Test, MacroEconometricModels, DataFrames, Random, Statistics, LinearAlgebra
using StatsAPI: coef, vcov, stderror

const MEM = MacroEconometricModels

# Helper: build a balanced panel DataFrame + xtset.
function _balanced_panel(rng, N, T; rho=0.0, beta=(1.5, -0.8), sig=0.4)
    ids = repeat(1:N, inner=T)
    ts = repeat(1:T, N)
    n = N * T
    x1 = randn(rng, n)
    x2 = randn(rng, n)
    alpha = repeat(randn(rng, N), inner=T)
    # AR(1) idiosyncratic error within each unit
    u = zeros(n)
    for i in 1:N
        e = randn(rng, T)
        v = zeros(T)
        v[1] = e[1] / sqrt(1 - rho^2 + 1e-12)
        for t in 2:T
            v[t] = rho * v[t-1] + e[t]
        end
        u[(i-1)*T+1:i*T] .= sig .* v
    end
    y = alpha .+ beta[1] .* x1 .+ beta[2] .* x2 .+ u
    df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
    return xtset(df, :id, :t)
end

@testset "PCSE + Prais-Winsten (EV-25)" begin

    # -------------------------------------------------------------------------
    @testset "End-to-end: :pcse runs, point estimates unchanged vs :ols" begin
        rng = Xoshiro(433)
        pd = _balanced_panel(rng, 10, 40)
        m_ols = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:ols)
        m_pcse = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse)

        @test length(stderror(m_pcse)) == 2
        @test all(stderror(m_pcse) .> 0)
        # :pcse changes ONLY the vcov — point estimates identical to :ols.
        @test coef(m_pcse) ≈ coef(m_ols) atol=1e-10
        # vcov genuinely differs from OLS.
        @test !(vcov(m_pcse) ≈ vcov(m_ols))
        # header advertises Beck-Katz.
        s = sprint(show, m_pcse)
        @test occursin("Panel-corrected", s)
    end

    # -------------------------------------------------------------------------
    @testset "Analytic identity: time-by-time meat == block-Kronecker sandwich" begin
        # Small balanced panel; recompute the Beck-Katz sandwich two ways.
        rng = Xoshiro(7)
        N, T = 4, 12
        pd = _balanced_panel(rng, N, T; rho=0.0)
        m = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse)

        # Reconstruct within-demeaned design + residuals (FE, no intercept).
        y = pd.data[:, findfirst(==("y"), pd.varnames)]
        X = pd.data[:, [findfirst(==("x1"), pd.varnames), findfirst(==("x2"), pd.varnames)]]
        groups = pd.group_id; time_ids = pd.time_id
        ug = sort(unique(groups))
        ydm, _ = MEM._within_demean(y, groups, ug)
        Xdm, _ = MEM._within_demean_matrix(X, groups, ug)
        XtXinv = inv(Xdm' * Xdm)
        beta = XtXinv * (Xdm' * ydm)
        resid = ydm .- Xdm * beta

        V_fun = MEM._panel_pcse_vcov(Xdm, resid, XtXinv, groups, time_ids; unbalanced=:casewise)

        # Independent block-Kronecker recomputation (balanced ⇒ unit-major ordering).
        # E is N×T residual panel; Σ̂ = E E' / T. Ω = kron(Σ̂, I_T) in unit-major order.
        E = zeros(N, T)
        Xum = zeros(N * T, 2)
        rowmap = Dict((g, t) => r for (r, (g, t)) in enumerate(zip(groups, time_ids)))
        for (i, g) in enumerate(ug), (jt, t) in enumerate(sort(unique(time_ids)))
            r = rowmap[(g, t)]
            E[i, jt] = resid[r]
            Xum[(i-1)*T+jt, :] .= Xdm[r, :]
        end
        Sig = (E * E') ./ T
        Omega = kron(Sig, Matrix(1.0I, T, T))
        meat_ref = Xum' * Omega * Xum
        V_ref = XtXinv * meat_ref * XtXinv

        @test V_fun ≈ V_ref atol=1e-9 rtol=1e-8

        # vcov() from the model equals the hand sandwich too.
        @test vcov(m) ≈ V_ref atol=1e-9 rtol=1e-8
    end

    # -------------------------------------------------------------------------
    @testset "Limiting case: diagonal homoskedastic Σ̂ ⇒ PCSE SE ≈ OLS SE" begin
        # Cross-sectionally independent, homoskedastic errors + long T ⇒ Σ̂ → σ²I,
        # so PCSE V → σ²(X'X)⁻¹ ≈ OLS V. Loose tolerance (σ² uses /T vs /(n-k)).
        rng = Xoshiro(2024)
        pd = _balanced_panel(rng, 6, 250; rho=0.0, sig=0.5)
        m_ols = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:ols)
        m_pcse = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse)
        ratio = stderror(m_pcse) ./ stderror(m_ols)
        @test all(abs.(ratio .- 1) .< 0.15)
    end

    # -------------------------------------------------------------------------
    @testset "PCSE meat never inverts Σ̂ — hand check of accumulation" begin
        # Directly verify Σ_t X_t' Σ̂ X_t on a tiny hand example.
        # N=2, T=3 balanced. Build residuals/X and compare to explicit sum.
        groups = [1, 1, 1, 2, 2, 2]
        time_ids = [1, 2, 3, 1, 2, 3]
        resid = Float64[1.0, -0.5, 0.3, 0.2, 0.4, -0.1]
        X = Float64[1.0 0.0; 0.5 1.0; -1.0 0.5; 0.3 -0.2; 0.8 0.1; -0.4 0.7]
        XtXinv = inv(X' * X)
        V = MEM._panel_pcse_vcov(X, resid, XtXinv, groups, time_ids; unbalanced=:casewise)

        # Σ̂ over all 3 (fully-observed) periods.
        E = [resid[1] resid[2] resid[3]; resid[4] resid[5] resid[6]]
        Sig = (E * E') / 3
        meat = zeros(2, 2)
        for t in 1:3
            rows = [t, t + 3]           # unit1 at t, unit2 at t
            Xt = X[rows, :]
            meat .+= Xt' * Sig * Xt
        end
        @test V ≈ XtXinv * meat * XtXinv atol=1e-12
    end

    # -------------------------------------------------------------------------
    @testset "Prais-Winsten ρ̂ recovery ≈ true ρ (:common)" begin
        # Feed an AR(1) residual series with known ρ; the estimator should recover it.
        rng = Xoshiro(99)
        N, T = 12, 300
        rho_true = 0.6
        groups = repeat(1:N, inner=T)
        time_ids = repeat(1:T, N)
        resid = zeros(N * T)
        for i in 1:N
            e = randn(rng, T)
            v = zeros(T); v[1] = e[1]
            for t in 2:T; v[t] = rho_true * v[t-1] + e[t]; end
            resid[(i-1)*T+1:i*T] .= v
        end
        ug = sort(unique(groups))
        rvec = MEM._prais_winsten_rho(resid, groups, time_ids, ug, :common)
        @test all(rvec .== rvec[1])            # common ⇒ constant
        @test isapprox(rvec[1], rho_true; atol=0.05)

        # panel_specific ⇒ per-unit, each near the true ρ.
        rvec_ps = MEM._prais_winsten_rho(resid, groups, time_ids, ug, :panel_specific)
        @test length(rvec_ps) == N
        @test isapprox(mean(rvec_ps), rho_true; atol=0.05)
    end

    # -------------------------------------------------------------------------
    @testset "PW first-obs √(1-ρ²) weight is PRESENT (not Cochrane-Orcutt)" begin
        # 2 units, 4 periods. Known residuals give a specific ρ̂; check first row.
        groups = [1, 1, 1, 1, 2, 2, 2, 2]
        time_ids = [1, 2, 3, 4, 1, 2, 3, 4]
        # simple AR(1)-ish resid so ρ̂ well-defined and nonzero
        resid = Float64[1.0, 0.6, 0.36, 0.2, 0.8, 0.5, 0.3, 0.15]
        y = collect(1.0:8.0)
        X = reshape(collect(11.0:18.0), 8, 1)

        ug = sort(unique(groups))
        rvec = MEM._prais_winsten_rho(resid, groups, time_ids, ug, :common)
        rho = rvec[1]
        @test rho > 0
        w = sqrt(1 - rho^2)

        ypw, Xpw, rho_out = MEM._prais_winsten_transform(y, X, groups, time_ids, resid; ar1=:common)
        @test rho_out ≈ rho

        # Unit 1 first obs (row 1): must be √(1-ρ²)·y₁, NOT dropped and NOT a difference.
        @test ypw[1] ≈ w * y[1] atol=1e-12
        @test Xpw[1, 1] ≈ w * X[1, 1] atol=1e-12
        # It differs from a plain first-difference (Cochrane-Orcutt would drop the first obs
        # entirely; a naive quasi-difference against a zero would give y₁).
        @test !isapprox(ypw[1], y[1]; atol=1e-6)
        # Subsequent obs: quasi-difference y_t - ρ y_{t-1}.
        @test ypw[2] ≈ y[2] - rho * y[1] atol=1e-12
        @test ypw[3] ≈ y[3] - rho * y[2] atol=1e-12
        # Unit 2 restarts its own first-obs weighting.
        @test ypw[5] ≈ w * y[5] atol=1e-12
    end

    # -------------------------------------------------------------------------
    @testset "estimate_panel_reg ar1=:common / :panel_specific run end-to-end" begin
        rng = Xoshiro(101)
        pd = _balanced_panel(rng, 10, 40; rho=0.5)

        m_c = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse, ar1=:common)
        @test m_c.ar1_rho isa Real
        @test -1 < m_c.ar1_rho < 1
        @test all(stderror(m_c) .> 0)

        m_ps = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse, ar1=:panel_specific)
        @test m_ps.ar1_rho isa AbstractVector
        @test length(m_ps.ar1_rho) == 10

        # AR(1) FGLS changes the point estimates (unlike :pcse alone).
        m_plain = estimate_panel_reg(pd, :y, [:x1, :x2]; cov_type=:pcse, ar1=:none)
        @test m_plain.ar1_rho === nothing
        @test !(coef(m_c) ≈ coef(m_plain))

        # ρ̂ appears in report output.
        s = sprint(show, m_c)
        @test occursin("AR(1) rho", s)

        # ar1 rejected for unsupported models.
        @test_throws ArgumentError estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fd, ar1=:common)
    end

    # -------------------------------------------------------------------------
    @testset "Unbalanced: :casewise and :pairwise both run" begin
        rng = Xoshiro(55)
        pd = _balanced_panel(rng, 8, 30)
        # Drop some rows to unbalance (keep every period fully observed for at least casewise).
        df = DataFrame(id=pd.group_id, t=pd.time_id,
                       x1=pd.data[:, findfirst(==("x1"), pd.varnames)],
                       x2=pd.data[:, findfirst(==("x2"), pd.varnames)],
                       y=pd.data[:, findfirst(==("y"), pd.varnames)])
        # remove a scattered handful of (id,t) but never wipe an entire period for casewise:
        drop = falses(nrow(df))
        drop[3] = true; drop[57] = true; drop[120] = true
        df2 = df[.!drop, :]
        pd2 = xtset(df2, :id, :t)

        m_cw = estimate_panel_reg(pd2, :y, [:x1, :x2]; cov_type=:pcse, pcse_unbalanced=:casewise)
        @test all(stderror(m_cw) .> 0)
        m_pw = estimate_panel_reg(pd2, :y, [:x1, :x2]; cov_type=:pcse, pcse_unbalanced=:pairwise)
        @test all(stderror(m_pw) .> 0)
    end

    # -------------------------------------------------------------------------
    @testset "T<N casewise ⇒ warn (no garbage inverse)" begin
        # N=6 units, only T=3 fully-observed periods ⇒ rank-deficient Σ̂.
        rng = Xoshiro(3)
        pd = _balanced_panel(rng, 6, 3)
        y = pd.data[:, findfirst(==("y"), pd.varnames)]
        X = pd.data[:, [findfirst(==("x1"), pd.varnames), findfirst(==("x2"), pd.varnames)]]
        groups = pd.group_id; time_ids = pd.time_id
        ug = sort(unique(groups))
        ydm, _ = MEM._within_demean(y, groups, ug)
        Xdm, _ = MEM._within_demean_matrix(X, groups, ug)
        XtXinv = inv(Xdm' * Xdm)
        beta = XtXinv * (Xdm' * ydm)
        resid = ydm .- Xdm * beta
        V = @test_logs (:warn,) match_mode=:any MEM._panel_pcse_vcov(
            Xdm, resid, XtXinv, groups, time_ids; unbalanced=:casewise)
        @test all(isfinite, V)   # T159 kept: finite, not NaN — Σ̂ never inverted (the comment IS the contract)
    end

    # -------------------------------------------------------------------------
    @testset "Prais-Winsten FE/RE/CRE exact GLS FE annihilation (RP-C3)" begin
        rng = Xoshiro(7301)
        N, Tobs, rho_true = 200, 5, 0.8
        ids = repeat(1:N, inner=Tobs); ts = repeat(1:Tobs, N)
        alpha = repeat(5.0 .* randn(rng, N), inner=Tobs)
        # x strongly correlated with alpha_i (valid FE DGP!)
        x = alpha .+ randn(rng, N * Tobs)
        u = zeros(N * Tobs)
        for i in 1:N
            e = 0.4 .* randn(rng, Tobs); off = (i - 1) * Tobs
            u[off + 1] = e[1] / sqrt(1 - rho_true^2)
            for t in 2:Tobs
                u[off + t] = rho_true * u[off + t - 1] + e[t]
            end
        end
        y = alpha .+ 1.0 .* x .+ u
        pd = xtset(DataFrame(id=ids, t=ts, x=x, y=y), :id, :t)

        m_fe = estimate_panel_reg(pd, :y, [:x]; model=:fe)
        m_pw_fe = estimate_panel_reg(pd, :y, [:x]; model=:fe, ar1=:common)
        # Unbiased recovery (old unweighted demeaning produced ~1.15 biased slope!)
        @test abs(coef(m_fe)[1] - 1.0) < 0.06
        @test abs(coef(m_pw_fe)[1] - 1.0) < 0.06

        # Exact equivalence to explicit GLS dummy OLS on transformed (y_pw, X_pw, d_pw_dummies)
        ug = sort(unique(ids))
        r_hat = m_pw_fe.ar1_rho
        # Recompute PW-transformed y, X and entity-FE weight vector d_pw using exact r_hat
        y_pw = similar(y); X_pw = reshape(copy(x), :, 1); d_pw = zeros(N * Tobs)
        w1 = sqrt(1 - r_hat^2)
        for i in 1:N
            off = (i - 1) * Tobs
            y_pw[off + 1] = w1 * y[off + 1]; X_pw[off + 1, 1] = w1 * x[off + 1]; d_pw[off + 1] = w1
            for t in 2:Tobs
                y_pw[off + t] = y[off + t] - r_hat * y[off + t - 1]
                X_pw[off + t, 1] = x[off + t] - r_hat * x[off + t - 1]
                d_pw[off + t] = 1 - r_hat
            end
        end
        D_pw = zeros(N * Tobs, N)
        for i in 1:N
            off = (i - 1) * Tobs
            D_pw[(off + 1):(off + Tobs), i] .= d_pw[(off + 1):(off + Tobs)]
        end
        b_gls_dum = (hcat(X_pw, D_pw) \ y_pw)[1]
        @test coef(m_pw_fe)[1] ≈ b_gls_dum atol=1e-10

        # Prais-Winsten CRE (Mundlak) and TWFE also eliminate correlated entity effects
        m_pw_cre = estimate_panel_reg(pd, :y, [:x]; model=:cre, ar1=:common)
        @test abs(coef(m_pw_cre)[1] - 1.0) < 0.06
        m_pw_tw = estimate_panel_reg(pd, :y, [:x]; model=:fe, twoway=true, ar1=:common)
        @test abs(coef(m_pw_tw)[1] - 1.0) < 0.06
        # Prais-Winsten RE with exogenous x & large intercept
        x_ex = 5.0 .+ randn(rng, N * Tobs)
        y_re = 50.0 .+ alpha .+ 1.0 .* x_ex .+ u
        pd_re = xtset(DataFrame(id=ids, t=ts, x=x_ex, y=y_re), :id, :t)
        m_pw_re = estimate_panel_reg(pd_re, :y, [:x]; model=:re, ar1=:common)
        @test abs(coef(m_pw_re)[1] - 1.0) < 0.06
    end

    # -------------------------------------------------------------------------
    @testset "Driscoll-Kraay calendar-gap HAC & pairwise PCSE PSD (M-12)" begin
        # Calendar gap: t in [1,2,3,10,11,12] — lag 1 must NOT pair t=3 with t=10
        rng = Xoshiro(7302)
        N = 10
        t_vals = [1, 2, 3, 10, 11, 12]
        Tp = length(t_vals); n = N * Tp
        groups = repeat(1:N, inner=Tp)
        time_ids = repeat(t_vals, N)
        X = randn(rng, n, 2)
        resid = randn(rng, n)
        XtXinv = inv(X' * X)
        V_dk = MEM._panel_driscoll_kraay_vcov(X, resid, XtXinv, groups, time_ids; bandwidth=1)

        # Manual calendar-time lag-1 Bartlett sandwich
        H_map = Dict{Int,Vector{Float64}}()
        for t in t_vals
            idx = findall(==(t), time_ids)
            H_map[t] = X[idx, :]' * resid[idx]
        end
        S_ref = zeros(2, 2)
        for t in t_vals
            S_ref .+= H_map[t] * H_map[t]'
            if haskey(H_map, t - 1)
                G1 = H_map[t] * H_map[t - 1]'
                S_ref .+= 0.5 .* (G1 .+ G1')
            end
        end
        @test V_dk ≈ XtXinv * S_ref * XtXinv atol=1e-12

        # Pairwise PCSE PSD guarantee on unbalanced 3-unit panel with non-PSD raw pairwise correlations
        g3 = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
        t3 = [1, 2, 3, 4, 1, 2, 5, 6, 3, 4, 5, 6]
        # Construct residuals giving pairwise correlations ~ (+1, +1, -1) across pairs -> non-PSD raw Σ
        r3 = Float64[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0]
        X3 = randn(rng, 12, 2)
        V3 = MEM._panel_pcse_vcov(X3, r3, inv(X3' * X3), g3, t3; unbalanced=:pairwise)
        @test all(isfinite, V3)
        @test minimum(eigvals(Symmetric((V3 .+ V3') ./ 2))) >= -1e-12
    end

    # -------------------------------------------------------------------------
    @testset "refs() renders for PanelRegModel (includes PCSE/PW keys)" begin
        io = IOBuffer()
        refs(io, :PanelRegModel; format=:text)
        s = String(take!(io))
        @test occursin("Beck", s)
        @test occursin("Prais", s)
    end

    # -------------------------------------------------------------------------
    @testset "#1177: two-way Prais-Winsten on staggered-start unbalanced panels" begin
        rng = Xoshiro(117702)
        N_s, T_s = 600, 10
        rho_true = 0.7
        delta_t = [3.0 * sin(0.8 * t) + 0.5 * t for t in 1:T_s]
        g_s = Int[]; t_s = Int[]; x_s = Float64[]; y_s = Float64[]
        for i in 1:N_s
            t0 = mod1(i, 4)
            ai = randn(rng)
            e_prev = randn(rng) / sqrt(1.0 - rho_true^2)
            for t in t0:T_s
                u_it = t == t0 ? e_prev : (rho_true * e_prev + randn(rng))
                e_prev = u_it
                x_it = 0.5 * ai + 0.3 * delta_t[t] + randn(rng)
                push!(g_s, i)
                push!(t_s, t)
                push!(x_s, x_it)
                push!(y_s, ai + delta_t[t] + 2.0 * x_it + u_it)
            end
        end
        pd_s = xtset(DataFrame(id=g_s, t=t_s, x=x_s, y=y_s), :id, :t)

        m_tw_pw = @test_logs min_level=Test.Logging.Warn estimate_panel_reg(
            pd_s, :y, [:x]; model=:fe, twoway=true, ar1=:common)
        @test m_tw_pw.hdfe.converged
        # Exact Pillar 1 identity: ar1_rho equals lag-1 autocorrelation of two-way FE residuals
        # (independent dense dummy OLS; finite-T=10 Nickell bias shifts true ρ=0.70 to ~0.42 vs pre-fix 0.10)
        n_s = length(y_s)
        Du_s = zeros(n_s, N_s); Dt_s = zeros(n_s, T_s - 1)
        for row in 1:n_s
            Du_s[row, g_s[row]] = 1.0
            t_s[row] > 1 && (Dt_s[row, t_s[row] - 1] = 1.0)
        end
        b_2w_ref = hcat(x_s, Du_s, Dt_s) \ y_s
        r_2w_ref = y_s .- hcat(x_s, Du_s, Dt_s) * b_2w_ref
        num_r = 0.0; den_r = 0.0
        for row in 2:n_s
            if g_s[row] == g_s[row - 1] && t_s[row] == t_s[row - 1] + 1
                num_r += r_2w_ref[row] * r_2w_ref[row - 1]
                den_r += r_2w_ref[row - 1]^2
            end
        end
        @test isapprox(m_tw_pw.ar1_rho, num_r / den_r; atol=1e-10)
        @test 0.35 < m_tw_pw.ar1_rho < 0.75
        @test isapprox(coef(m_tw_pw)[1], 2.0; atol=0.06)

        # Exact equivalence against dense PW-transformed two-way dummy GLS [X_pw, P(ρ)D_u, P(ρ)D_t]
        # Verify on a compact staggered-start panel for both :common and :panel_specific
        rng = Xoshiro(117703)
        N_c, T_c = 25, 8
        g_c = Int[]; t_c = Int[]; x_c = Float64[]; y_c = Float64[]
        for i in 1:N_c
            t0 = mod1(i, 4)
            ai = randn(rng)
            u_p = randn(rng)
            for t in t0:T_c
                u_it = t == t0 ? u_p : (0.6 * u_p + randn(rng))
                u_p = u_it
                x_it = 0.4 * ai + 0.5 * sin(Float64(t)) + randn(rng)
                push!(g_c, i); push!(t_c, t); push!(x_c, x_it)
                push!(y_c, ai + 2.5 * cos(Float64(t)) + 2.0 * x_it + u_it)
            end
        end
        pd_c = xtset(DataFrame(id=g_c, t=t_c, x=x_c, y=y_c), :id, :t)
        n_c = length(y_c)
        for ar_mode in (:common, :panel_specific)
            m_c = estimate_panel_reg(pd_c, :y, [:x]; model=:fe, twoway=true, ar1=ar_mode)
            r_hat = m_c.ar1_rho
            y_pw = zeros(n_c); x_pw = zeros(n_c)
            Du_pw = zeros(n_c, N_c); Dt_pw = zeros(n_c, T_c - 1)
            for row in 1:n_c
                gi = g_c[row]; ti = t_c[row]
                ri = ar_mode == :common ? r_hat : r_hat[gi]
                w1 = sqrt(max(1.0 - ri^2, 0.0))
                is_first = (row == 1) || (g_c[row - 1] != gi)
                if is_first
                    y_pw[row] = w1 * y_c[row]; x_pw[row] = w1 * x_c[row]
                    Du_pw[row, gi] = w1
                    ti > 1 && (Dt_pw[row, ti - 1] += w1)
                else
                    y_pw[row] = y_c[row] - ri * y_c[row - 1]
                    x_pw[row] = x_c[row] - ri * x_c[row - 1]
                    Du_pw[row, gi] = 1.0 - ri
                    ti > 1 && (Dt_pw[row, ti - 1] += 1.0)
                    t_c[row - 1] > 1 && (Dt_pw[row, t_c[row - 1] - 1] -= ri)
                end
            end
            b_gls = (hcat(x_pw, Du_pw, Dt_pw) \ y_pw)[1]
            @test isapprox(coef(m_c)[1], b_gls; atol=1e-10)
        end
    end
end
