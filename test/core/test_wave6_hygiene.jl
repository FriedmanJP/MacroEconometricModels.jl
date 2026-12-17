# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 6 (#1113): Export-surface pruning (ADR-01 / J6), dead interface removal (L3),
# cross-pillar bare-catch narrowing (H6), lean precompile workload (J7), and public
# coverage workflow SHA-pinning & hygiene (J8).

using Test
using LinearAlgebra
using Random
using MacroEconometricModels

const _W6_MEM = MacroEconometricModels

function _w6_repo_root()
    test_root = if @isdefined(TEST_ROOT)
        TEST_ROOT
    else
        d = @__DIR__
        while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d
            d = dirname(d)
        end
        d
    end
    return dirname(test_root)
end

# Custom AbstractMatrix wrapper whose getindex throws a chosen programming error,
# used to verify narrowed catch blocks propagate MethodError/UndefVarError/BoundsError
# instead of swallowing them as numerical fallbacks.
struct _W6FaultyMatrix{E<:Exception} <: AbstractMatrix{Float64}
    m::Int
    n::Int
    err::E
end
Base.size(A::_W6FaultyMatrix) = (A.m, A.n)
Base.getindex(A::_W6FaultyMatrix, i::Int, j::Int) = throw(A.err)

@testset "Wave 6 (#1113): API Export Pruning, Exception Safety, Precompile Diet & Coverage CI" begin
    rng = Xoshiro(20260601)

    # =========================================================================
    # 1. L3: Dead Interface Stub Removal (save_result / load_result)
    # =========================================================================
    @testset "L3: Dead save_result / load_result stubs removed" begin
        all_names = Set(names(_W6_MEM; all=true))
        @test !(:save_result in all_names)
        @test !(:load_result in all_names)
        @test !isdefined(_W6_MEM, :save_result)
        @test !isdefined(_W6_MEM, :load_result)

        # Canonical serialization surface remains exported
        pub_names = Set(names(_W6_MEM; all=false))
        for sym in (:save_model, :load_model, :model_info, :list_bundle_keys, :SERIALIZATION_FORMAT_VERSION)
            @test sym in pub_names
        end
    end

    # =========================================================================
    # 2. J6: Export Surface Pruning (ADR-01) & Qualified Internal Access
    # =========================================================================
    @testset "J6: Pruned internal exports stay unexported yet functional via qualified access" begin
        pub_names = Set(names(_W6_MEM; all=false))

        pruned_36 = Symbol[
            :sym_const, :sym_var, :sym_shock, :sym_param, :sym_ident,
            :sym_ref, :sym_call, :sym_expect, :sym_diff, :parse_symexpr, :to_expr,
            :TapeOp, :TapeKernel, :PackedKernel, :OptimizeFOCPass,
            :ScopePortCheckPass, :ExpectationLiftPass, :LogScaleTransformPass,
            :CanonicalLagLeadPass, :DependencyAndSparsityPass,
            :default_passes, :kernel_jacobians, :kernel_hessian,
            :lower_sticky_truncation, :ssj_arg_order,
            :robust_inv, :safe_cholesky, :safe_cholesky_jitter, :numerical_gradient,
            :construct_var_matrices, :extract_ar_coefficients, :gen_dummy_obs,
            :gmm_sandwich_vcov, :linear_gmm_solve, :lms_project_B,
            :ssvarma_filter_shocks,
        ]
        for sym in pruned_36
            @test !(sym in pub_names)
            @test isdefined(_W6_MEM, sym)
        end

        # User-facing estimators, abstract roots, and registries stay exported
        kept_public = Symbol[
            :AbstractResidualKernel, :AbstractIRPass, :Economy, :EconomyIR,
            :CompiledEconomy, :compile, :residual, :residual!,
            :companion_matrix, :estimate_var, :estimate_bvar, :estimate_gmm,
            :estimate_svarma, :estimate_lms_svar, :solve_sticky_info,
            :register_identification!, :register_cov_estimator!,
        ]
        for sym in kept_public
            @test sym in pub_names
        end

        # Live functional checks on qualified internal plumbing helpers
        A_pd = [2.0 0.5; 0.5 1.5]
        A_inv = _W6_MEM.robust_inv(A_pd; silent=true)
        @test A_pd * A_inv ≈ Matrix{Float64}(I, 2, 2) atol=1e-12

        L_pd, j_pd = _W6_MEM.safe_cholesky_jitter(A_pd; silent=true)
        @test j_pd == 0.0
        @test L_pd * L_pd' ≈ A_pd atol=1e-12

        A_psd = [1.0 1.0; 1.0 1.0]
        L_psd, j_psd = _W6_MEM.safe_cholesky_jitter(A_psd; silent=true)
        @test j_psd > 0.0
        @test L_psd * L_psd' ≈ A_psd + j_psd * I atol=1e-10

        sim = dgp_var(rng; A=[0.4 0.1; 0.0 0.3], B0=Matrix{Float64}(I, 2, 2), T=80)
        Y_eff, X_lag = _W6_MEM.construct_var_matrices(sim.Y, 1)
        @test size(Y_eff) == (79, 2)
        @test size(X_lag) == (79, 3)
        B_ols = X_lag \ Y_eff
        A_list = _W6_MEM.extract_ar_coefficients(B_ols, 2, 1)
        @test length(A_list) == 1 && A_list[1] ≈ B_ols[2:3, :]'

        # Symbolic AST differentiation remains accessible qualified
        x_sym = _W6_MEM.sym_var(:x, 0)
        p_sym = _W6_MEM.sym_param(:a)
        expr_sym = _W6_MEM.sym_call(:*, p_sym, _W6_MEM.sym_call(:^, x_sym, _W6_MEM.sym_const(2.0)))
        dx = _W6_MEM.sym_diff(expr_sym, x_sym)
        @test dx isa SymExpr

        # Linear GMM helper & central finite-difference gradient
        J_grad = _W6_MEM.numerical_gradient(v -> [v[1]^2 + v[2], 3.0 * v[1] - v[2]^2], [2.0, -1.0])
        @test J_grad ≈ [4.0 1.0; 3.0 2.0] atol=1e-6
    end

    # =========================================================================
    # 3. H6: Exception Predicate Classification & Non-Swallowing Propagation
    # =========================================================================
    @testset "H6: _is_numerical_fallback_error & _is_optimizer_fallback_error classification" begin
        is_num = _W6_MEM._is_numerical_fallback_error
        is_opt = _W6_MEM._is_optimizer_fallback_error

        numerical_errors = Any[
            LinearAlgebra.SingularException(1),
            LinearAlgebra.PosDefException(1),
            LinearAlgebra.LAPACKException(1),
            LinearAlgebra.ZeroPivotException(1),
            DomainError(-1.0, "sqrt"),
            InexactError(:Int, Int, 1.5),
            OverflowError("overflow"),
            DivideError(),
            ConvergenceError("did not converge"),
            SingularSystemError("singular"),
            IdentificationError("underidentified"),
            DSGESolveError("indeterminate"),
            ArgumentError("matrix contains Infs or NaNs"),
            ArgumentError("invalid argument #4 to LAPACK call"),
        ]
        for err in numerical_errors
            @test is_num(err)
            @test is_opt(err)
        end

        # Generic ArgumentError / ErrorException are NOT strict numerical fallbacks
        # but are permitted in external optimizer multi-start guards
        for err in (ArgumentError("invalid option :bogus"), ErrorException("Linesearch failed"))
            @test !is_num(err)
            @test is_opt(err)
        end

        # Programming bugs & fatal interrupts MUST NEVER be swallowed by either predicate
        programming_errors = Any[
            MethodError(+, (1, "a")),
            UndefVarError(:not_a_real_var),
            BoundsError([1.0, 2.0], 5),
            TypeError(:f, "", Float64, "str"),
            DimensionMismatch("size mismatch"),
            InterruptException(),
            StackOverflowError(),
        ]
        for err in programming_errors
            @test !is_num(err)
            @test !is_opt(err)
        end
    end

    @testset "H6: Programming errors propagate instead of being swallowed" begin
        # 1. safe_cholesky_jitter / safe_cholesky: DimensionMismatch, BoundsError,
        #    MethodError, UndefVarError must propagate; indefinite matrix still throws
        #    SingularSystemError.
        @test_throws DimensionMismatch _W6_MEM.safe_cholesky_jitter(ones(2, 3); silent=true)
        @test_throws SingularSystemError _W6_MEM.safe_cholesky([1.0 0.0; 0.0 -5.0]; silent=true)

        for prog_err in (
            BoundsError([1.0], 99),
            MethodError(sin, ("bad",)),
            UndefVarError(:missing_binding_w6),
        )
            A_bad = _W6FaultyMatrix(2, 2, prog_err)
            @test_throws typeof(prog_err) _W6_MEM.safe_cholesky_jitter(A_bad; silent=true)
            @test_throws typeof(prog_err) _W6_MEM.logdet_safe(A_bad)
        end

        # 2. logdet_safe propagates DimensionMismatch while still handling non-PD matrix
        @test_throws DimensionMismatch _W6_MEM.logdet_safe(ones(2, 3))
        ld_indef = _W6_MEM._suppress_warnings(() -> _W6_MEM.logdet_safe([2.0 0.0; 0.0 -1.0]))
        @test ld_indef ≈ log(2.0) atol=1e-12

        # 3. select_dynamic_factors must NOT swallow BoundsError / MethodError / UndefVarError
        for prog_err in (
            BoundsError([1.0], 42),
            MethodError(+, (1, "nope")),
            UndefVarError(:bogus_dfm_var),
        )
            X_bad = _W6FaultyMatrix(40, 4, prog_err)
            @test_throws typeof(prog_err) select_dynamic_factors(X_bad, 2, 2)
        end

        # 4. panel_unit_root_summary must NOT swallow programming errors into `res.errors`
        for prog_err in (
            BoundsError([1.0], 7),
            MethodError(exp, ("bad",)),
            UndefVarError(:bogus_panel_var),
        )
            X_bad = _W6FaultyMatrix(30, 5, prog_err)
            @test_throws typeof(prog_err) panel_unit_root_summary(X_bad; r=1, lags=1)
        end

        # 5. SMM / GMM weighting & estimation propagate programming bugs from user closures
        iv_sim = dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=80, overid_k=1)
        @test_throws UndefVarError estimate_gmm(
            (th, d) -> throw(UndefVarError(:gmm_bug_sym)), [0.0, 0.0], iv_sim; hac=false)
        @test_throws MethodError estimate_gmm(
            (th, d) -> throw(MethodError(+, (1, "x"))), [0.0, 0.0], iv_sim; hac=false)
        @test_throws BoundsError estimate_gmm(
            (th, d) -> throw(BoundsError(th, 99)), [0.0, 0.0], iv_sim; hac=false)

        # 6. Legitimate numerical selection fallback still works on valid data
        sim_f = dgp_dynamic_factors(rng; T=80, N=6, r=2, p=1)
        sel_dfm = select_dynamic_factors(sim_f.X, 2, 2)
        @test isfinite(sel_dfm.BIC[sel_dfm.r_BIC, sel_dfm.p_BIC])
        @test 1 <= sel_dfm.r_BIC <= 2 && 1 <= sel_dfm.p_BIC <= 2
    end

    @testset "H6: Static AST gate — zero unfiltered bare catch in owned src pillars" begin
        repo_root = _w6_repo_root()
        excluded_files = Set([
            "src/core/statsapi.jl", "src/core/repro.jl", "src/core/repro_methods.jl",
            "src/multivariate/innovation/irf.jl",
            "src/multivariate/lp/types.jl", "src/multivariate/lp/structural.jl",
            "src/multivariate/nongaussian/lanne_luoto_moments.jl",
            "src/multivariate/nongaussian/lms.jl",
            "src/multivariate/factor/quantile_inference.jl",
            "src/multivariate/factor/fhlz.jl",
            "src/multivariate/factor/structural.jl",
            "src/multivariate/factor/gdfm_i1.jl",
            "src/multivariate/bvar/mfvar.jl",
            "src/multivariate/favar/qfavar.jl",
            "src/regression/ldv/ri_discrete.jl",
            "src/regression/causal/did/types.jl",
            "src/regression/causal/did/event_study.jl",
        ])

        function _has_error_filter(ex)::Bool
            ex isa Symbol && return ex in (
                :rethrow, :_is_numerical_fallback_error, :_is_optimizer_fallback_error,
                :_is_recoverable_draw_error, :_is_rejectable_draw_error, :_benign_solve_error,
                :isa, :err_slots, :fatal_slot,
            )
            ex isa Expr || return false
            return any(_has_error_filter, ex.args)
        end

        function _walk_try!(bad::Vector{String}, rel::String, ex, cur_line::Int)
            ex isa Expr || return
            if ex.head === :try && length(ex.args) >= 3 && ex.args[3] !== false
                catch_var = ex.args[2]
                catch_body = ex.args[3]
                if catch_var === false || !_has_error_filter(catch_body)
                    push!(bad, "$(rel):$(cur_line)")
                end
            end
            ln = cur_line
            for a in ex.args
                if a isa LineNumberNode
                    ln = a.line
                else
                    _walk_try!(bad, rel, a, ln)
                end
            end
        end

        bad_catches = String[]
        for pillar in ("multivariate", "timeseries", "regression", "core", "math", "teststat")
            pdir = joinpath(repo_root, "src", pillar)
            for (dir, _, files) in walkdir(pdir)
                for f in sort(files)
                    endswith(f, ".jl") || continue
                    full = joinpath(dir, f)
                    rel = replace(relpath(full, repo_root), '\\' => '/')
                    (rel in excluded_files || startswith(rel, "src/core/serial/")) && continue
                    ast = Meta.parseall(read(full, String); filename=rel)
                    _walk_try!(bad_catches, rel, ast, 1)
                end
            end
        end
        @test isempty(bad_catches)
    end

    # =========================================================================
    # 4. J7: Balanced Precompile Workload, Dispatch Firewalls & Lazy Harness
    # =========================================================================
    @testset "J7: Balanced precompile workload, monolith dispatch firewalls & lazy test fixtures" begin
        repo_root = _w6_repo_root()
        pc_path = joinpath(repo_root, "src", "precompile.jl")
        @test isfile(pc_path)
        pc_txt = read(pc_path, String)
        @test Meta.parseall(pc_txt; filename=pc_path) isa Expr
        pc_code = join([first(split(l, '#'; limit=2)) for l in split(pc_txt, '\n')], '\n')

        # Curated cross-pillar TTFX entry points present
        for kept in ("@compile_workload", "Random.Xoshiro", "estimate_var", "compute_irf",
                     "identify_cholesky", "irf", "fevd", "estimate_bvar", "estimate_lp",
                     "estimate_reg", "estimate_logit", "xtset", "estimate_panel_reg",
                     "DataFrame", "report", "filter_hp", "test_adf", "test_johansen",
                     "@model", "solve")
            @test occursin(kept, pc_code)
        end

        # Ban heavy plotting, disk I/O, HA/MCMC/MadNLP, and non-Gaussian SVAR in precompile.jl
        for banned in ("plot_result", "render_svg", "save_model", "load_model", "write_csv",
                       "estimate_dsge_bayes", "estimate_svar", "identify_arias", "identify_fastica",
                       "estimate_tvpvar", "estimate_mfvar", "perturbation_solver",
                       "collocation_solver", "occbin_solve", "MadNLPCore", "mktemp")
            @test !occursin(banned, pc_code)
        end

        # Structural firewall checks: prevent regression back to static SVAR / DSGE / Optim monoliths
        @test occursin("_BUILTIN_Q_DISPATCH",
            read(joinpath(repo_root, "src", "multivariate", "svar", "identification.jl"), String))
        @test occursin("_IRF_SETID_DISPATCH",
            read(joinpath(repo_root, "src", "multivariate", "innovation", "irf.jl"), String))
        @test occursin("_FEVD_SETID_DISPATCH",
            read(joinpath(repo_root, "src", "multivariate", "innovation", "fevd.jl"), String))
        @test occursin("_ECON_SOLVE_DISPATCH",
            read(joinpath(repo_root, "src", "structural", "dsl", "solvers.jl"), String))
        @test occursin("_COMPILED_SOLVE_DISPATCH",
            read(joinpath(repo_root, "src", "structural", "dsge", "gensys.jl"), String))
        @test occursin("_optimize_with_alg",
            read(joinpath(repo_root, "src", "math", "optimize.jl"), String))

        # Worker-startup hygiene: zero eager top-level @model/@observe/@priors and zero
        # untyped Base.OncePerProcess(...) (which triggers eager Base.promote_op inference)
        for hrel in ("test/harness/fixtures.jl", "test/harness/catalog_structural_dsl_ra.jl")
            htxt = read(joinpath(repo_root, hrel), String)
            @test !occursin(r"^\s*const\s+\w+\s*=\s*@(?:model|observe|priors)\b"m, htxt)
        end
        for hrel in ("test/harness/fixtures.jl",
                     "test/harness/catalog_data_ts.jl",
                     "test/harness/catalog_multivariate.jl",
                     "test/harness/catalog_reg_teststat_io.jl",
                     "test/harness/catalog_structural_dsl_ra.jl",
                     "test/harness/catalog_structural_ha.jl")
            htxt = read(joinpath(repo_root, hrel), String)
            @test !occursin("Base.OncePerProcess(", htxt)
        end
        fix_txt = read(joinpath(repo_root, "test", "harness", "fixtures.jl"), String)
        @test !occursin(r"^\s*include\s*\([^)]*catalog_"m, fix_txt)
    end

    # =========================================================================
    # 5. J8: Public Coverage CI Workflow Hygiene & 40-Char SHA Pinning
    # =========================================================================
    @testset "J8: .github/workflows/Coverage.yml triggers, shards, SHA pins & host hygiene" begin
        cov_path = joinpath(_w6_repo_root(), ".github", "workflows", "Coverage.yml")
        @test isfile(cov_path)
        txt = read(cov_path, String)

        # Required triggers & coverage configuration (strictly scheduled + manual dispatch)
        @test occursin("schedule:", txt)
        @test occursin("cron: '0 18 * * 1'", txt)
        @test occursin("workflow_dispatch:", txt)
        @test !occursin(r"^\s*push:"m, txt)
        @test !occursin(r"^\s*pull_request:"m, txt)
        @test !occursin(r"^\s*release:"m, txt)
        @test occursin("coverage: true", txt)
        @test occursin("check_bounds: 'yes'", txt)
        @test occursin("FORCE_JAVASCRIPT_ACTIONS_TO_NODE24: true", txt)

        # All 4 balanced Ubuntu :integration shards present
        for shard in ("structural-ra", "structural-ha", "multivariate", "econometrics")
            @test occursin("- $(shard)", txt)
        end

        # LCOV processing, public artifact upload, and Codecov upload steps present
        @test occursin("julia-actions/julia-processcoverage@", txt)
        @test occursin("actions/upload-artifact@", txt)
        @test occursin("codecov/codecov-action@", txt)

        # Every `uses:` action must be pinned to a full 40-char lowercase hex commit SHA
        uses_lines = [strip(l) for l in split(txt, '\n') if occursin(r"^\s*-?\s*uses:\s*", l)]
        @test length(uses_lines) >= 8
        for ul in uses_lines
            @test occursin(r"uses:\s+[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}\b", ul)
        end

        # Zero references to external private lab hosts
        @test !occursin(r"fedora|mac-?mini"i, txt)
    end
end
