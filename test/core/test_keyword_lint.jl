# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# INFRA-05 (#1012): Automated canonical keyword & retired-export reflection gate.

using Test
using MacroEconometricModels

@testset "INFRA-05 (#1012): Canonical Keyword & Export Reflection Gate" begin
    banned_kwargs = Set([
        :maxiter, :ci_type, :quantile_levels, :vcov_type,
        :n_samples, :nreps, :reps, :thresh, :quiet,
        :n_burn, :T_burn, :ci_level, :se,
    ])
    level_allowlist = Set([:confint, :coeftable, :plot_result])

    @testset "Zero banned legacy kwargs across all exported functions" begin
        offenders = String[]
        for mod in (MacroEconometricModels, MacroEconometricModels.X13)
            for sym in names(mod; all=false)
                isdefined(mod, sym) || continue
                obj = getfield(mod, sym)
                obj isa Function || continue
                for m in methods(obj)
                    for k in Base.kwarg_decl(m)
                        ks = Symbol(replace(string(k), "..." => ""))
                        if ks in banned_kwargs || (ks === :level && !(sym in level_allowlist))
                            push!(offenders, "$(mod).$(sym) ($(m.file):$(m.line)) -> :$(ks)")
                        end
                    end
                end
            end
        end
        @test isempty(offenders)
    end

    @testset "Canonical keyword spot-checks" begin
        function _all_kwargs(f::Function)
            kws = Set{Symbol}()
            for m in methods(f)
                for k in Base.kwarg_decl(m)
                    push!(kws, Symbol(replace(string(k), "..." => "")))
                end
            end
            return kws
        end

        qreg_kw = _all_kwargs(estimate_qreg)
        @test :conf_level in qreg_kw && :cov_type in qreg_kw && :max_iter in qreg_kw
        @test !(:alpha in qreg_kw) && !(:se in qreg_kw) && !(:maxiter in qreg_kw)

        for fn in (test_bounds, cusum_test, cusumsq_test, chow_test)
            kws = _all_kwargs(fn)
            @test :alpha in kws
            @test !(:level in kws)
        end

        det_kw = _all_kwargs(determinacy_region)
        @test :verbose in det_kw
        @test !(:quiet in det_kw)

        sv_kw = _all_kwargs(estimate_sv)
        @test :n_draws in sv_kw && :quantiles in sv_kw
        @test !(:n_samples in sv_kw) && !(:quantile_levels in sv_kw)

        var_irf_m = which(irf, Tuple{VARModel{Float64}, Int})
        var_irf_kw = Set(Symbol(replace(string(k), "..." => "")) for k in Base.kwarg_decl(var_irf_m))
        @test :ci_method in var_irf_kw && :n_boot in var_irf_kw
        @test !(:ci_type in var_irf_kw) && !(:reps in var_irf_kw)
    end

    @testset "Retired legacy tabular exports & retained core exports" begin
        @test !isdefined(MacroEconometricModels, :table)
        @test !isdefined(MacroEconometricModels, :print_table)

        exported = Set(names(MacroEconometricModels; all=false))
        for sym in (:get_log_level, :set_log_level, :with_log_level,
                    :default_abstol, :default_reltol,
                    :coef_table, :long_table, :write_csv, :report)
            @test sym in exported
        end
    end
end
