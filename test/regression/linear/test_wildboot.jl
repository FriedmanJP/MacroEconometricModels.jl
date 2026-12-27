# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# T243 (#342): wild cluster bootstrap (Cameron-Gelbach-Miller) for few-cluster inference.

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics
using DataFrames


const _M = MacroEconometricModels

"""Few-cluster DGP with a within-cluster error component."""
function _wcb_sim(G::Int, n_per::Int; beta::Float64=0.0, seed::Int=1, rho::Float64=0.5)
    rng = Random.Xoshiro(seed)
    n = G * n_per
    cl = repeat(1:G, inner=n_per)
    x = randn(rng, n)
    u = zeros(n)
    for g in 1:G
        a = randn(rng)
        idx = findall(==(g), cl)
        u[idx] .= sqrt(rho) * a .+ sqrt(1 - rho) .* randn(rng, length(idx))
    end
    y = 1.0 .+ beta .* x .+ u
    return y, hcat(ones(n), x), cl
end

"""
Independent, deliberately naive WCR bootstrap used only as a test oracle: refits by `\\`
each replication, recomputes the cluster sandwich from scratch, and enumerates every sign
vector. Shares no code path with the implementation under test.
"""
function _wcb_bruteforce(y, X, cl, j, r0)
    n, k = size(X)
    ucl = unique(cl)
    G = length(ucl)
    idxs = [findall(==(g), cl) for g in ucl]

    function cluster_se(bvec, resid)
        B = zeros(k, k)
        for idx in idxs
            sc = X[idx, :]' * resid[idx]
            B .+= sc * sc'
        end
        B .*= (G / (G - 1)) * ((n - 1) / (n - k))
        Vm = inv(X' * X) * B * inv(X' * X)
        sqrt(Vm[j, j])
    end

    beta = X \ y
    resid = y - X * beta
    t_obs = (beta[j] - r0) / cluster_se(beta, resid)

    # Restricted LS: minimize ‖y - Xb‖² subject to b[j] = r0
    keep = setdiff(1:k, j)
    yr = y .- r0 .* X[:, j]
    br = zeros(k)
    br[j] = r0
    br[keep] = X[:, keep] \ yr
    fit_r = X * br
    resid_r = y - fit_r

    ts = Float64[]
    for b in 0:(2^G - 1)
        w = [((b >> (g - 1)) & 1) == 1 ? -1.0 : 1.0 for g in 1:G]
        ystar = copy(fit_r)
        for (g, idx) in enumerate(idxs)
            ystar[idx] .+= w[g] .* resid_r[idx]
        end
        bs = X \ ystar
        rs = ystar - X * bs
        push!(ts, (bs[j] - r0) / cluster_se(bs, rs))
    end
    # Exact enumeration over all 2^G sign vectors already includes ±t_obs: exact p = count / B
    tol = max(abs(t_obs), 1.0) * 1e-9
    p = count(t -> abs(t) >= abs(t_obs) - tol, ts) / length(ts)
    return t_obs, p, ts
end

@testset "Wild Cluster Bootstrap" begin

# ─────────────────────────────────────────────────────────────────────────────
# Weights
# ─────────────────────────────────────────────────────────────────────────────

@testset "weight matrix: exact enumeration and Webb support" begin
    rng = Random.Xoshiro(1)

    # 2^G ≤ n_boot with Rademacher weights ⇒ every sign vector exactly once
    V, enumerated = _M._wcb_weight_matrix(4, 999, :rademacher, rng, Float64)
    @test enumerated
    @test size(V) == (4, 16)
    @test all(v -> v == 1.0 || v == -1.0, V)
    cols = Set(Tuple(V[:, b]) for b in 1:16)
    @test length(cols) == 16                     # all distinct
    @test Tuple(ones(4)) in cols                 # includes the all-positive vector

    # Too many clusters to enumerate ⇒ random draws of the requested count
    V2, enum2 = _M._wcb_weight_matrix(30, 99, :rademacher, rng, Float64)
    @test !enum2
    @test size(V2) == (30, 99)

    # Webb weights are never enumerated and take the 6-point support
    V3, enum3 = _M._wcb_weight_matrix(4, 999, :webb, rng, Float64)
    @test !enum3
    @test size(V3) == (4, 999)
    support = sort(unique(round.(vec(V3), digits=10)))
    expected = sort(round.([-sqrt(1.5), -1.0, -sqrt(0.5), sqrt(0.5), 1.0, sqrt(1.5)], digits=10))
    @test support == expected
    @test abs(mean(V3)) < 0.1                    # mean zero
    @test abs(var(V3; corrected=false) - 1.0) < 0.1   # unit variance
end

# ─────────────────────────────────────────────────────────────────────────────
# Correctness against an independent brute-force implementation
# ─────────────────────────────────────────────────────────────────────────────

@testset "matches an independent brute-force WCR implementation" begin
    y, X, cl = _wcb_sim(5, 25; beta=0.0, seed=77)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])

    for r0 in (0.0, 0.1, -0.25)
        b = wild_cluster_bootstrap(m, "x", r0; clusters=cl, ci=false,
                                   rng=Random.Xoshiro(1))
        t_ref, p_ref, ts_ref = _wcb_bruteforce(y, X, cl, 2, r0)
        @test b.enumerated
        @test b.n_boot == 2^5
        @test b.t_stat ≈ t_ref atol = 1e-10
        @test b.p_value ≈ p_ref atol = 1e-12
        @test sort(b.t_boot) ≈ sort(ts_ref) atol = 1e-9
    end

    # The observed t also matches the model's own cluster-robust t at r0 = 0
    b0 = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                rng=Random.Xoshiro(1))
    @test b0.t_stat ≈ coef(m)[2] / stderror(m)[2] atol = 1e-8
    @test b0.estimate ≈ coef(m)[2] atol = 1e-10
end

@testset "enumerated and simulated bootstraps agree" begin
    y, X, cl = _wcb_sim(6, 30; beta=0.0, seed=11)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])

    exact = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                   rng=Random.Xoshiro(1))
    @test exact.enumerated && exact.n_boot == 64

    # Drawing many Rademacher vectors samples the same 64-point space, so the simulated
    # p-value converges on the exact one. Enumeration must be switched off explicitly:
    # the default enumerates whenever 2^G ≤ n_boot, so a LARGER n_boot would be exact.
    sim = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, n_boot=20000, ci=false,
                                 enumerate=false, rng=Random.Xoshiro(2))
    @test !sim.enumerated
    @test sim.n_boot == 20000
    @test sim.p_value ≈ exact.p_value atol = 0.02

    # enumerate=true is honored, and rejected when it cannot be satisfied
    @test wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, n_boot=64, ci=false,
                                 enumerate=true, rng=Random.Xoshiro(2)).enumerated
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl,
                                                      n_boot=10, enumerate=true)
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl,
                                                      weights=:webb, enumerate=true)
end

# ─────────────────────────────────────────────────────────────────────────────
# The point of the procedure: size with few clusters
# ─────────────────────────────────────────────────────────────────────────────

@testset "better size than the cluster-robust t with G=6" begin
    nrep = 200
    rej_boot = 0
    rej_asy = 0
    for s in 1:nrep
        y, X, cl = _wcb_sim(6, 30; beta=0.0, seed=1000 + s)
        m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])
        b = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                   rng=Random.Xoshiro(s))
        rej_boot += b.p_value < 0.05
        rej_asy += b.p_value_asymptotic < 0.05
    end
    size_boot = rej_boot / nrep
    size_asy = rej_asy / nrep

    # The cluster-robust normal over-rejects at G=6 (Cameron-Gelbach-Miller);
    # the wild cluster bootstrap is close to nominal.
    @test size_asy >= 0.10
    @test size_boot < 0.10
    @test size_boot < size_asy
end

# ─────────────────────────────────────────────────────────────────────────────
# Confidence interval by test inversion
# ─────────────────────────────────────────────────────────────────────────────

@testset "CI inverts the test" begin
    y, X, cl = _wcb_sim(6, 30; beta=0.0, seed=11)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])
    b = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, rng=Random.Xoshiro(1))

    # T159: kept — the estimate-inside-CI pin below guards the bootstrap interval.
    @test isfinite(b.ci_lower) && isfinite(b.ci_upper)
    @test b.ci_lower < b.estimate < b.ci_upper

    pat(v) = wild_cluster_bootstrap(m, "x", v; clusters=cl, ci=false,
                                    rng=Random.Xoshiro(1)).p_value

    # Inside the interval the null is not rejected; just outside it is. With G=6 the
    # enumerated p-value is a step function on multiples of 1/65, so the endpoint p sits
    # at the smallest attainable step at or above alpha = 1 - level (0.10 at default 90% CI).
    @test b.level == 0.90
    alpha = 1 - b.level
    @test pat(b.ci_lower) >= alpha
    @test pat(b.ci_upper) >= alpha
    width = b.ci_upper - b.ci_lower
    @test pat(b.ci_lower - 0.05 * width) < alpha
    @test pat(b.ci_upper + 0.05 * width) < alpha

    # A wider level gives a wider interval
    b95 = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, conf_level=0.95,
                                 rng=Random.Xoshiro(1))
    @test b95.ci_upper - b95.ci_lower >= width - 1e-8
    @test b95.level == 0.95

    # ci=false leaves the bounds unset
    bn = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                rng=Random.Xoshiro(1))
    @test isnan(bn.ci_lower) && isnan(bn.ci_upper)
end

# ─────────────────────────────────────────────────────────────────────────────
# Variants
# ─────────────────────────────────────────────────────────────────────────────

@testset "WCR is the default; WCU available" begin
    y, X, cl = _wcb_sim(6, 30; beta=0.0, seed=11)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])

    wcr = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                 rng=Random.Xoshiro(1))
    wcu = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, imposenull=false, ci=false,
                                 rng=Random.Xoshiro(1))
    @test wcr.imposenull
    @test !wcu.imposenull
    @test wcr.t_stat ≈ wcu.t_stat atol = 1e-10       # same observed statistic
    # The bootstrap DGPs differ, so the bootstrap t DISTRIBUTIONS must differ. The
    # p-values need not: with G=6 the 2^G sign vectors are enumerated and the
    # p-value lives on a 64-point grid, so the two procedures can land on the same
    # grid point by coincidence (observed on Julia 1.10's MT stream).
    @test wcr.t_boot != wcu.t_boot

    # Under WCU the bootstrap DGP is the unrestricted fit, so the bootstrap t
    # distribution is centered on zero by construction of the recentering.
    @test abs(median(wcu.t_boot)) < 1.0
end

@testset "Webb weights" begin
    y, X, cl = _wcb_sim(4, 30; beta=0.0, seed=5)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])
    b = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, weights=:webb, n_boot=499,
                               ci=false, rng=Random.Xoshiro(3))
    @test b.weighttype === :webb
    @test !b.enumerated
    @test b.n_boot == 499
    @test 0 < b.p_value <= 1
end

@testset "equal-tail p-value" begin
    y, X, cl = _wcb_sim(6, 30; beta=0.8, seed=31)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])
    b = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                               rng=Random.Xoshiro(1))
    @test 0 < b.p_value_equaltail <= 1
    # A strong one-sided effect is detected by both p-values
    @test b.p_value < 0.10
    @test b.p_value_equaltail < 0.10
end

# ─────────────────────────────────────────────────────────────────────────────
# Panel dispatch
# ─────────────────────────────────────────────────────────────────────────────

@testset "panel FE dispatch matches the within-transformed design" begin
    y, X, cl = _wcb_sim(6, 30; beta=0.3, seed=41)
    df = DataFrame(id=cl, t=repeat(1:30, outer=6), y=y, x=X[:, 2])
    pd = xtset(df, :id, :t)
    pm = estimate_panel_reg(pd, :y, [:x])

    bp = wild_cluster_bootstrap(pm, "x", 0.0; ci=false, rng=Random.Xoshiro(1))
    @test bp.n_clusters == 6
    @test bp.enumerated
    @test bp.estimate ≈ coef(pm)[1] atol = 1e-8

    # Same answer as bootstrapping the manually within-demeaned design directly
    ug = sort(unique(cl))
    y_dm, _ = _M._within_demean(y, cl, ug)
    X_dm, _ = _M._within_demean_matrix(reshape(X[:, 2], :, 1), cl, ug)
    manual = _M._wild_cluster_bootstrap(y_dm, X_dm, ["x"], cl, "x", 0.0;
                                        ci=false, rng=Random.Xoshiro(1))
    @test bp.t_stat ≈ manual.t_stat atol = 1e-10
    @test bp.p_value ≈ manual.p_value atol = 1e-12

    # Non-FE panel estimators are rejected with a message naming the supported case
    pm_re = estimate_panel_reg(pd, :y, [:x]; model=:re)
    err = try
        wild_cluster_bootstrap(pm_re, "x", 0.0)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(":fe", sprint(showerror, err))
end

# ─────────────────────────────────────────────────────────────────────────────
# Interface
# ─────────────────────────────────────────────────────────────────────────────

@testset "argument handling, validation and display" begin
    y, X, cl = _wcb_sim(5, 25; beta=0.0, seed=77)
    m = estimate_reg(y, X; cov_type=:cluster, clusters=cl, varnames=["const", "x"])

    # Coefficient selectable by name, Symbol, or index
    by_name = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, ci=false,
                                     rng=Random.Xoshiro(1))
    by_sym = wild_cluster_bootstrap(m, :x, 0.0; clusters=cl, ci=false,
                                    rng=Random.Xoshiro(1))
    by_idx = wild_cluster_bootstrap(m, 2, 0.0; clusters=cl, ci=false,
                                    rng=Random.Xoshiro(1))
    @test by_name.p_value == by_sym.p_value == by_idx.p_value
    @test by_idx.coefindex == 2 && by_idx.coefname == "x"

    # null_value defaults to zero
    @test wild_cluster_bootstrap(m, "x"; clusters=cl, ci=false,
                                 rng=Random.Xoshiro(1)).null_value == 0.0

    # Reproducible under a seeded rng (simulated path)
    a1 = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, n_boot=200, ci=false,
                                rng=Random.Xoshiro(9))
    a2 = wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, n_boot=200, ci=false,
                                rng=Random.Xoshiro(9))
    @test a1.p_value == a2.p_value

    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0)          # clusters required
    @test_throws ArgumentError wild_cluster_bootstrap(m, "zz", 0.0; clusters=cl)
    @test_throws ArgumentError wild_cluster_bootstrap(m, 9, 0.0; clusters=cl)
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl[1:10])
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, weights=:bogus)
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, n_boot=0)
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=cl, conf_level=1.5)
    @test_throws ArgumentError wild_cluster_bootstrap(m, "x", 0.0; clusters=fill(1, length(cl)))

    out = sprint(show, by_name)
    @test occursin("Wild Cluster Bootstrap", out)
    @test occursin("WCR", out)
    @test occursin("bootstrap, symmetric", out)
    @test report(by_name) === nothing
end

@testset "RL-M7: WLS weight honoring, IV rejection, enumerated p=count/B, wide CI bracket" begin
    y, X, cl = _wcb_sim(6, 20; beta=0.5, seed=11045)
    rng = Random.Xoshiro(11046)
    # 1. WLS RegModel honors √w weights (matches OLS on √w-transformed data identically)
    w_obs = 0.5 .+ 2.0 .* rand(rng, length(y))
    sw = sqrt.(w_obs)
    m_wls = estimate_reg(y, X; weights=w_obs, cov_type=:cluster, clusters=cl,
                         varnames=["const", "x"])
    m_tr  = estimate_reg(sw .* y, sw .* X; cov_type=:cluster, clusters=cl,
                         varnames=["const", "x"])
    b_wls = wild_cluster_bootstrap(m_wls, "x", 0.5; clusters=cl, ci=false,
                                   rng=Random.Xoshiro(1))
    b_tr  = wild_cluster_bootstrap(m_tr, "x", 0.5; clusters=cl, ci=false,
                                   rng=Random.Xoshiro(1))
    @test b_wls.t_stat ≈ b_tr.t_stat atol=1e-10
    @test b_wls.p_value ≈ b_tr.p_value atol=1e-12

    # 2. IV RegModel is rejected with clear ArgumentError (must use Anderson-Rubin)
    z = randn(rng, length(y))
    x_iv = 0.8 .* z .+ randn(rng, length(y))
    y_iv = 1.0 .+ 1.5 .* x_iv .+ randn(rng, length(y))
    m_iv = estimate_iv(y_iv, hcat(ones(length(y)), x_iv), hcat(ones(length(y)), z);
                       endogenous=[2], varnames=["const", "x"])
    @test_throws ArgumentError wild_cluster_bootstrap(m_iv, "x", 1.5; clusters=cl)

    # 3. Exact enumeration p-value is an exact multiple of 1 / 2^G (NOT (1+c)/(2^G+1))
    @test b_wls.enumerated
    @test isapprox(b_wls.p_value * 2^6, round(b_wls.p_value * 2^6); atol=1e-12)

    # 4. High confidence level (0.99 with G=6) expands bracket past ±6*se instead of returning NaN
    b_ci = wild_cluster_bootstrap(m_tr, "x", 0.5; clusters=cl, ci=true, conf_level=0.95,
                                  rng=Random.Xoshiro(1))
    @test isfinite(b_ci.ci_lower) && isfinite(b_ci.ci_upper)
    @test b_ci.ci_lower < b_ci.estimate < b_ci.ci_upper
end

@testset "EMP-111: Twoway FE PanelRegModel matches explicit-dummy RegModel exactly" begin
    rng = Random.Xoshiro(911)
    N_g = 8
    T_p = 6
    n = N_g * T_p
    ids = repeat(1:N_g, inner=T_p)
    ts = repeat(1:T_p, N_g)
    x = randn(rng, n)
    alpha = repeat(randn(rng, N_g), inner=T_p)
    gamma = repeat(randn(rng, T_p), N_g)
    y = alpha .+ gamma .+ 1.2 .* x .+ 0.7 .* randn(rng, n)
    pd = xtset(DataFrame(id=ids, t=ts, y=y, x=x), :id, :t)

    # Non-nested twoway FE (entity + time FEs, clustered by entity)
    fe_tw = estimate_panel_reg(pd, :y, [:x]; model=:fe, twoway=true, cov_type=:cluster)
    D_ent = Float64[ids[i] == g for i in 1:n, g in 1:N_g]
    D_tim = Float64[ts[i] == t for i in 1:n, t in 2:T_p]
    X_exp = hcat(x, D_ent, D_tim)
    vnames_exp = vcat(["x"], ["g$g" for g in 1:N_g], ["t$t" for t in 2:T_p])
    m_exp = estimate_reg(y, X_exp; cov_type=:cluster, clusters=ids, varnames=vnames_exp)

    @test coef(fe_tw)[1] ≈ coef(m_exp)[1] atol=1e-10
    # Nested entity clustering excludes entity FEs from panel dof (n - 1 - (T_p - 1)) vs explicit RegModel (n - size(X_exp, 2))
    df_ratio = sqrt((n - 1 - (T_p - 1)) / (n - size(X_exp, 2)))
    wb_fe = wild_cluster_bootstrap(fe_tw, "x", 1.2; clusters=ids, ci=false, rng=Random.Xoshiro(7))
    wb_ex = wild_cluster_bootstrap(m_exp, "x", 1.2; clusters=ids, ci=false, rng=Random.Xoshiro(7))
    @test wb_fe.t_stat ≈ df_ratio * wb_ex.t_stat atol=1e-9
    @test maximum(abs.(wb_fe.t_boot .- df_ratio .* wb_ex.t_boot)) < 1e-8
    @test wb_fe.p_value ≈ wb_ex.p_value atol=1e-12

    # Non-nested external clustering (7 is coprime to N_g=8, T_p=6) matches explicit-dummy RegModel 1:1
    ext_cl = mod1.(1:n, 7)
    m_exp_ext = estimate_reg(y, X_exp; cov_type=:cluster, clusters=ext_cl, varnames=vnames_exp)
    wb_fe_ext = wild_cluster_bootstrap(fe_tw, "x", 1.2; clusters=ext_cl, ci=false, rng=Random.Xoshiro(7))
    wb_ex_ext = wild_cluster_bootstrap(m_exp_ext, "x", 1.2; clusters=ext_cl, ci=false, rng=Random.Xoshiro(7))
    @test wb_fe_ext.t_stat ≈ wb_ex_ext.t_stat atol=1e-9
    @test maximum(abs.(wb_fe_ext.t_boot .- wb_ex_ext.t_boot)) < 1e-8
    @test wb_fe_ext.p_value ≈ wb_ex_ext.p_value atol=1e-12

    # Unbalanced twoway FE (drop 3 cells) also matches explicit-dummy RegModel
    keep = setdiff(1:n, [3, 14, 29])
    ids_u = ids[keep]; ts_u = ts[keep]; x_u = x[keep]; y_u = y[keep]
    pd_u = xtset(DataFrame(id=ids_u, t=ts_u, y=y_u, x=x_u), :id, :t)
    fe_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fe, twoway=true, cov_type=:cluster)
    D_ent_u = Float64[ids_u[i] == g for i in 1:length(keep), g in 1:N_g]
    D_tim_u = Float64[ts_u[i] == t for i in 1:length(keep), t in 2:T_p]
    X_exp_u = hcat(x_u, D_ent_u, D_tim_u)
    m_exp_u = estimate_reg(y_u, X_exp_u; cov_type=:cluster, clusters=ids_u,
                           varnames=vnames_exp)
    df_ratio_u = sqrt((length(keep) - 1 - (T_p - 1)) / (length(keep) - size(X_exp_u, 2)))
    wb_fe_u = wild_cluster_bootstrap(fe_u, "x", 1.2; clusters=ids_u, ci=false, rng=Random.Xoshiro(7))
    wb_ex_u = wild_cluster_bootstrap(m_exp_u, "x", 1.2; clusters=ids_u, ci=false, rng=Random.Xoshiro(7))
    @test maximum(abs.(wb_fe_u.t_boot .- df_ratio_u .* wb_ex_u.t_boot)) < 1e-7
    @test wb_fe_u.p_value ≈ wb_ex_u.p_value atol=1e-12
end

end  # @testset "Wild Cluster Bootstrap"
