# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra

@testset "RAS, GRAS, io_balance, SDA & IO Display (6-Pillar Rigor)" begin
    io0 = load_example(:wiot)

    @testset "1. RAS exactness, zero preservation & convergence honesty" begin
        # Fixed point of already-balanced matrix
        A = [2.0 1.0; 1.0 3.0]
        r0 = ras(A, vec(sum(A; dims=2)), vec(sum(A; dims=1)))
        @test r0.converged && r0.method === :ras
        @test r0.X ≈ A atol=1e-12
        @test maximum(abs, r0.residual_u) < 1e-10 && maximum(abs, r0.residual_v) < 1e-10

        # Non-trivial biproportional scaling + structure preservation
        r = ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]; tol=1e-12)
        @test r.converged
        @test vec(sum(r.X; dims=2)) ≈ [4.0, 5.0] atol=1e-11
        @test vec(sum(r.X; dims=1)) ≈ [3.0, 6.0] atol=1e-11
        @test r.X ≈ Diagonal(r.r) * [2.0 1.0; 1.0 2.0] * Diagonal(r.s) atol=1e-11

        rz = ras([2.0 0.0; 1.0 3.0], [2.0, 4.0], [2.5, 3.5]; tol=1e-12)
        @test rz.converged && rz.X[1, 2] == 0.0
        @test vec(sum(rz.X; dims=2)) ≈ [2.0, 4.0] atol=1e-11
        @test vec(sum(rz.X; dims=1)) ≈ [2.5, 3.5] atol=1e-11

        # Convergence honesty + standardized _warn_nonconvergence at max_iter=1 (Pillar 5 / E4)
        r1 = @test_logs (:warn, r"did not converge") ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0];
                                                         tol=1e-12, max_iter=1)
        @test !r1.converged && r1.iterations == 1

        # Validation & infeasibility errors
        @test_throws ArgumentError ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]; max_iter=0)
        @test_throws ArgumentError ras([-1.0 2.0; 1.0 1.0], [1.0, 2.0], [0.0, 3.0])
        @test_throws ArgumentError ras([1.0 1.0; 1.0 1.0], [-1.0, 3.0], [1.0, 1.0])
        @test_throws ArgumentError ras([1.0 1.0; 1.0 1.0], [3.0, 3.0], [2.0, 2.0])
        @test_throws ArgumentError ras([1.0 1.0; 0.0 0.0], [1.0, 1.0], [1.0, 1.0])
        @test_throws ArgumentError ras([1.0 1.0; 1.0 1.0], [1.0], [1.0, 1.0])
    end

    @testset "2. GRAS: sign preservation, 1e9 scale, infeasibility & cancellation (IO-H4)" begin
        # Fixed point of balanced signed matrix
        As = [-1.0 2.0; 3.0 -1.0]
        rs0 = gras(As, [1.0, 2.0], [2.0, 1.0])
        @test rs0.converged && rs0.method === :gras
        @test rs0.X ≈ As atol=1e-12

        # Mixed-sign J&O-style prior: exact margins + sign & zero preservation
        A0 = [7.0  3.0  5.0  -3.0;
              2.0  9.0  8.0   1.0;
             -2.0  0.0  2.0   1.0]
        u = [15.0, 18.0, 2.0]
        v = [8.0, 10.0, 14.0, 3.0]
        rg = gras(A0, u, v; tol=1e-12)
        @test rg.converged
        @test maximum(abs, rg.residual_u) <= 1e-12
        @test maximum(abs, rg.residual_v) <= 1e-12
        for i in eachindex(A0)
            @test A0[i] == 0 ? rg.X[i] == 0 : sign(rg.X[i]) == sign(A0[i])
        end

        # All-nonnegative prior matches classical RAS
        P = [2.0 1.0; 1.0 2.0]
        @test gras(P, [4.0, 5.0], [3.0, 6.0]; tol=1e-12).X ≈
              ras(P, [4.0, 5.0], [3.0, 6.0]; tol=1e-12).X rtol=1e-10

        # IO-H4 (1): Infeasible negative/zero targets MUST throw ArgumentError (never r=0 + converged=true!)
        @test_throws ArgumentError gras([1.0 1.0; -1.0 1.0], [-2.0, 2.0], [0.0, 0.0])
        @test_throws ArgumentError gras([1.0 1.0; 1.0 1.0; -1.0 -1.0], [-1.0, 2.0, -1.0], [0.0, 0.0])
        @test_throws ArgumentError gras([-1.0 -1.0; 1.0 1.0], [1.0, 1.0], [1.0, 1.0])
        @test_throws ArgumentError gras([-1.0 -1.0; 1.0 1.0], [0.0, 2.0], [1.0, 1.0])
        @test_throws ArgumentError gras([1.0 1.0; 0.0 0.0], [1.0, 1.0], [1.0, 1.0])
        @test_throws ArgumentError gras(A0, [15.0, 18.0, 3.0], v) # sum mismatch

        # IO-H4 (2): 1e9-scaled table never falsely reports converged=true at 0.163!
        A_big = 1e9 .* A0
        u_big = 1e9 .* u
        v_big = 1e9 .* v
        rb = with_log_level(:error) do
            gras(A_big, u_big, v_big; tol=1e-10)
        end
        @test maximum(abs, rb.residual_u) < 1e-4
        @test maximum(abs, rb.residual_v) < 1e-4
        if rb.converged
            @test maximum(abs, rb.residual_u) <= 1e-10
            @test maximum(abs, rb.residual_v) <= 1e-10
        end
        # Scale-equivariance: X_big / 1e9 ≈ rg.X
        @test rb.X ./ 1e9 ≈ rg.X rtol=1e-12
        # Achievable Float64 tol at 1e9 scale converges honestly
        rb_ok = gras(A_big, u_big, v_big; tol=1e-4)
        @test rb_ok.converged
        @test maximum(abs, rb_ok.residual_u) <= 1e-4
        @test maximum(abs, rb_ok.residual_v) <= 1e-4

        # IO-H4 (3): Cancellation-free _gras_mult for extreme negative t with 4pn << t²
        r_ext = MacroEconometricModels._gras_mult(-1e8, 1.0, 1e-4)
        @test r_ext > 0.0
        @test r_ext ≈ 1e-12 rtol=1e-12
        @test (1.0 * r_ext - 1e-4 / r_ext) ≈ -1e8 rtol=1e-12

        # Convergence honesty + standardized _warn_nonconvergence at max_iter=1 (E4)
        rg1 = @test_logs (:warn, r"did not converge") gras(A0, u, v; tol=1e-12, max_iter=1)
        @test !rg1.converged && rg1.iterations == 1
        @test_throws ArgumentError gras(As, [1.0, 2.0], [2.0, 1.0]; max_iter=0)
    end

    @testset "3. io_balance: RAS/GRAS repair & midpoint gap (2e-6, 1e-4] (M-6)" begin
        # Fixed point on balanced :wiot
        b = io_balance(io0; method=:ras)
        @test b.Z ≈ io0.Z atol=1e-10
        @test b.x ≈ io0.x atol=1e-10

        # Perturbed Z repaired while holding published x, Y, va
        Zb = copy(io0.Z); Zb[1, 1] += 50.0
        io_bad = IOData(Zb, io0.Y, io0.x; va=io0.va, sectors=io0.sectors,
                        fd_cats=io0.fd_cats, va_cats=io0.va_cats, check=false)
        add_extension!(io_bad, "CO2", [100.0 300.0]; stressors="CO2", unit="kt")
        fixed = io_balance(io_bad; method=:ras)
        @test fixed.x ≈ vec(sum(fixed.Z; dims=2)) .+ vec(sum(fixed.Y; dims=2)) atol=1e-8
        @test fixed.x ≈ vec(sum(fixed.Z; dims=1)) .+ vec(sum(fixed.va; dims=1)) atol=1e-8
        @test haskey(fixed.extensions, "CO2")

        # Signed intermediate block repaired via GRAS (sign preserved)
        Zs = [10.0 -2.0; 4.0 8.0]
        Ys = reshape([12.0, 10.0], 2, 1)
        vas = reshape([6.0, 16.0], 1, 2)
        ios = IOData(Zs, Ys, vas; sectors=["A", "B"], check=true)
        @test io_balance(ios; method=:gras).Z ≈ Zs atol=1e-10
        Zs2 = copy(Zs); Zs2[2, 2] += 3.0
        fixed_s = io_balance(IOData(Zs2, Ys, ios.x; va=vas, sectors=["A", "B"], check=false);
                             method=:gras)
        @test fixed_s.Z[1, 2] < 0
        @test fixed_s.x ≈ vec(sum(fixed_s.Z; dims=2)) .+ vec(sum(fixed_s.Y; dims=2)) atol=1e-8
        @test fixed_s.x ≈ vec(sum(fixed_s.Z; dims=1)) .+ vec(sum(fixed_s.va; dims=1)) atol=1e-8

        # M-6: gap ∈ (2e-6, 1e-4] must reconcile cleanly with check=true (no ArgumentError!)
        Y_off = copy(io0.Y); Y_off[1, 1] += 0.05   # gap / su ≈ 5.3e-5 ∈ (2e-6, 1e-4]
        io_off = IOData(io0.Z, Y_off, io0.x; va=copy(io0.va), check=false)
        rec = io_balance(io_off; method=:ras)
        @test rec.x ≈ vec(sum(rec.Z; dims=2)) .+ vec(sum(rec.Y; dims=2)) atol=1e-8
        @test rec.x ≈ vec(sum(rec.Z; dims=1)) .+ vec(sum(rec.va; dims=1)) atol=1e-8

        # Large gap > 1e-4 still errors; vacuous zero-Z returns unchanged; bad method errors
        Y_huge = copy(io0.Y); Y_huge[1, 1] += 50.0
        @test_throws ArgumentError io_balance(IOData(io0.Z, Y_huge, io0.x; va=copy(io0.va), check=false))
        io_zeroZ = IOData(zeros(2, 2), reshape([10.0, 20.0], 2, 1), reshape([10.0, 20.0], 1, 2))
        @test io_balance(io_zeroZ).Z == zeros(2, 2)
        @test_throws ArgumentError io_balance(io0; method=:bogus)
    end

    @testset "4. SDA: additive, 2-polar multiplicative, emission & M-8 guards" begin
        Z1 = io0.Z .* 1.1
        Y1 = io0.Y .* 1.2
        io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)

        # Additive 2-factor exact recovery
        r = sda(io0, io1; method=:additive)
        dx = io1.x .- io0.x
        @test r.effects[:technology] .+ r.effects[:final_demand] ≈ dx atol=1e-10
        @test maximum(abs, r.residual) < 1e-10
        @test r.total ≈ dx atol=1e-10
        @test r.on === :output && r.factors == [:technology, :final_demand]
        r_named = sda(io0, io1; factors=[:technology, :final_demand])
        @test r_named.effects[:technology] ≈ r.effects[:technology] rtol=1e-12

        # Genuinely two-polar multiplicative (#517) + alias & order support (M-8)
        Y1_np = copy(io0.Y); Y1_np[1, :] .*= 1.5
        io1_np = IOData(Z1, Y1_np, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)
        rm = sda(io0, io1_np; method=:multiplicative)
        L0 = leontief_inverse(io0); L1 = leontief_inverse(io1_np)
        y0 = vec(sum(io0.Y; dims=2)); y1 = vec(sum(io1_np.Y; dims=2))
        x0 = L0 * y0; x1 = L1 * y1
        L_p1 = (L1 * y0) ./ x0; L_p2 = (L1 * y1) ./ (L0 * y1)
        Y_p1 = (L0 * y1) ./ x0; Y_p2 = (L1 * y1) ./ (L1 * y0)
        @test rm.effects[:technology] ≈ sqrt.(L_p1 .* L_p2) rtol=1e-12
        @test rm.effects[:final_demand] ≈ sqrt.(Y_p1 .* Y_p2) rtol=1e-12
        @test !(rm.effects[:technology] ≈ L_p1)
        @test rm.effects[:technology] .* rm.effects[:final_demand] ≈ rm.total rtol=1e-12
        @test maximum(abs, rm.residual) < 1e-12

        # Alias :fd and reversed factor order work in :multiplicative
        rm_fd = sda(io0, io1_np; method=:multiplicative, factors=[:technology, :fd])
        @test rm_fd.effects[:fd] ≈ rm.effects[:final_demand] rtol=1e-12
        rm_rev = sda(io0, io1_np; method=:multiplicative, factors=[:final_demand, :technology])
        @test rm_rev.effects[:technology] ≈ rm.effects[:technology] rtol=1e-12

        # 3-factor level × mix (proportional => zero mix; non-proportional => nonzero mix)
        r3_prop = sda(io0, io1; factors=[:technology, :fd_level, :fd_mix])
        @test maximum(abs, r3_prop.residual) < 1e-10
        @test maximum(abs, r3_prop.effects[:fd_mix]) < 1e-10
        r3_np = sda(io0, io1_np; factors=[:technology, :fd_level, :fd_mix])
        @test maximum(abs, r3_np.residual) < 1e-10
        @test maximum(abs, r3_np.effects[:fd_mix]) > 1e-6

        # 4-factor fd_destination
        Y0_2 = [300.0 50.0; 1400.0 300.0]
        Y1_2 = [360.0 60.0; 1600.0 400.0]
        io0_2 = IOData(io0.Z, Y0_2, io0.va; sectors=io0.sectors, fd_cats=["C", "G"],
                       va_cats=io0.va_cats, check=false)
        io1_2 = IOData(io0.Z .* 1.05, Y1_2, [330.0 1100.0; 385.0 440.0];
                       sectors=io0.sectors, fd_cats=["C", "G"], va_cats=io0.va_cats, check=false)
        r4 = sda(io0_2, io1_2; factors=[:technology, :fd_level, :fd_mix, :fd_destination])
        @test maximum(abs, r4.residual) < 1e-10
        @test sum(r4.effects[f] for f in r4.factors) ≈ r4.total atol=1e-10

        # Emission SDA (string and symbol `on`)
        io0e = IOData(copy(io0.Z), copy(io0.Y), copy(io0.va); sectors=io0.sectors)
        io1e = IOData(copy(Z1), copy(Y1), [330.0 1100.0; 385.0 440.0];
                      sectors=io0.sectors, check=false)
        add_extension!(io0e, "CO2", [10.0 20.0]; stressors=["CO2"], unit=["kt"])
        add_extension!(io1e, "CO2", [12.0 18.0]; stressors=["CO2"], unit=["kt"])
        re = sda(io0e, io1e; on="CO2")
        e0 = vec(intensities(io0e, "CO2") * leontief_inverse(io0e) * vec(sum(io0e.Y; dims=2)))
        e1 = vec(intensities(io1e, "CO2") * leontief_inverse(io1e) * vec(sum(io1e.Y; dims=2)))
        @test re.total ≈ e1 .- e0 atol=1e-10
        @test maximum(abs, re.residual) < 1e-10
        @test sda(io0e, io1e; on=:CO2).total ≈ re.total atol=1e-12

        # M-8: duplicate alias rejection & zero-sum mixed-sign FD guard
        @test_throws ArgumentError sda(io0, io0; factors=[:technology, :final_demand, :fd])
        @test_throws ArgumentError sda(io0e, io1e; on="CO2",
                                       factors=[:intensity, :emission_intensity, :technology, :final_demand])
        io_zcol = IOData(io0.Z, [350.0 10.0; 1700.0 -10.0], io0.va;
                         sectors=io0.sectors, fd_cats=["C", "Inv"], check=false)
        @test_throws ArgumentError sda(io_zcol, io_zcol;
                                       factors=[:technology, :fd_level, :fd_mix, :fd_destination])

        # Validation error sweep
        @test_throws ArgumentError sda(io0, io0; method=:bogus)
        @test_throws ArgumentError sda(io0, io0; factors=Symbol[])
        @test_throws ArgumentError sda(io0, io0; factors=[:bogus])
        @test_throws ArgumentError sda(io0, io0; factors=[:technology, :fd_level])
        @test_throws ArgumentError sda(io0, io0; factors=[:technology, :fd_mix])
        @test_throws ArgumentError sda(io0, io0; factors=[:final_demand])
        @test_throws ArgumentError sda(io0, io0; factors=[:technology, :final_demand, :fd_level])
        @test_throws ArgumentError sda(io0, io0; factors=[:intensity, :technology, :final_demand])
        @test_throws ArgumentError sda(io0e, io1e; on="CO2", factors=[:technology, :final_demand])
        @test_throws ArgumentError sda(io0, io0; on=123)
        @test_throws ArgumentError sda(io0, io0; method=:multiplicative,
                                       factors=[:technology, :fd_level, :fd_mix])

        # M-02: Multiplicative SDA rejects zero/negative base, target, or counterfactual outputs
        io_zero_sec = IOData([10.0 0.0; 0.0 0.0], reshape([90.0, 0.0], 2, 1),
                             reshape([90.0, 0.0], 1, 2); sectors=io0.sectors)
        @test_throws ArgumentError sda(io_zero_sec, io0; method=:multiplicative)
        @test_throws ArgumentError sda(io0, io_zero_sec; method=:multiplicative)
        # Adversarial counterfactual corner: BOTH x0 > 0 and x1 > 0, yet L0 * y1 has entry < 0
        io_cf_neg = IOData([10.0 50.0; 0.0 10.0], reshape([-30.0, 100.0], 2, 1),
                           [30.0, 110.0]; sectors=io0.sectors, check=true)
        @test all(io_cf_neg.x .> 0)
        @test_throws ArgumentError sda(io0, io_cf_neg; method=:multiplicative)
        @test_throws ArgumentError sda(io_cf_neg, io0; method=:multiplicative)
        # Additive SDA still handles zero-output sectors cleanly
        ra_z = sda(io_zero_sec, io0; method=:additive)
        @test ra_z.total ≈ io0.x .- io_zero_sec.x atol=1e-10
    end

    @testset "5. Tri-backend display (RPT-05 #975), show & refs" begin
        Z2 = [100.0 50.0; 0.0 50.0]
        Y2 = [30.0 20.0; 70.0 80.0]
        io2 = IOData(Z2, Y2, reshape([100.0, 100.0], 1, 2);
                     sectors=["USA_s1", "CHN_s1"], regions=["USA", "CHN"],
                     fd_cats=["USA_fd", "CHN_fd"], va_cats=["VA"])
        add_extension!(io2, "co2", [5.0 8.0]; stressors=["CO2"], unit="Mt")

        net_eff = production_network(io0)
        net_mu = production_network(io0; mu=[1.2, 1.0])
        loc = baqaee_farhi(net_eff; elasticities=true)

        # Multiplicative SDA show displays "Geo. Mean" (not "Sum" of ratios, L-6 / M-02)
        # and uses distinct columns (no duplicate "Mean" header) for n > 8
        rm_disp = sda(io0, IOData(io0.Z .* 1.1, io0.Y .* 1.2, [330.0 1100.0; 385.0 440.0];
                                  sectors=io0.sectors, check=false); method=:multiplicative)
        s_mult = sprint(show, rm_disp)
        @test occursin("Geo. Mean", s_mult) && !occursin("Sum", s_mult)
        @test occursin("—", s_mult)   # residual row has no positive-ratio geometric mean
        Z10_0 = 0.05 .* ones(10, 10)
        Y10_0 = reshape(collect(10.0:10.0:100.0), 10, 1)
        x10_0 = vec(sum(Z10_0; dims=2)) .+ vec(Y10_0)
        io10_0 = IOData(Z10_0, Y10_0, reshape(x10_0 .- vec(sum(Z10_0; dims=1)), 1, 10))
        Z10_1 = 0.06 .* ones(10, 10)
        Y10_1 = 1.15 .* Y10_0
        x10_1 = vec(sum(Z10_1; dims=2)) .+ vec(Y10_1)
        io10_1 = IOData(Z10_1, Y10_1, reshape(x10_1 .- vec(sum(Z10_1; dims=1)), 1, 10))
        s_mult10 = sprint(show, sda(io10_0, io10_1; method=:multiplicative))
        @test occursin("Geo. Mean", s_mult10) && occursin("Mean", s_mult10) && !occursin(r"\bSum\b", s_mult10)
        @test occursin("Multiplicative Ratios", s_mult10)
        # Ensure header does not duplicate "Mean" twice (one "Geo. Mean" + one "Mean")
        hdr10 = first(filter(l -> occursin("Geo. Mean", l), split(s_mult10, '\n')))
        @test length(collect(eachmatch(r"Geo\. Mean", hdr10))) == 1
        @test length(collect(eachmatch(r"(?<!Geo\. )\bMean\b", hdr10))) == 1

        objs = Any[
            io0, leontief(io0), ghosh(io0), io_multipliers(io0), io_linkages(io0),
            sda(io0, io0), sda(io0, io0; method=:multiplicative),
            hypothetical_extraction(io0, 1),
            io_price_model(io0; dva=[0.1, 0.0]),
            io_impact(io0, [1.0, 0.0]),
            io_impact(io0, [10.0, 0.0]; closed=true, fix=Dict(2 => io0.x[2])),
            io_network_stats(io0),
            io_footprint(io0, "CO2"),
            io_footprint(io2, "co2"; by=:region),
            ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]),
            vertical_specialization(io2, "USA"),
            export_decomposition(io2, "USA"),
            net_mu, loc, loc.elasticities,
            bf_shock_curve(net_eff, 1; n_points=3),
            bf_equilibrium(net_mu; dlogA=[0.05, 0.0]),
            bf_wedge_decomp(net_mu; dlogA=[0.05, 0.0]),
            bf_misallocation(net_mu),
            list_io_sources(),
        ]

        for obj in objs
            cstr = sprint(buf -> show(IOContext(buf, :compact => true), obj))
            @test !isempty(strip(cstr)) && !occursin('\n', strip(cstr))
            for be in (:text, :latex, :html)
                s = with_display_backend(be) do
                    sprint(show, obj)
                end
                @test !isempty(strip(s))
                @test !occursin("═", s)
                @test !occursin(r"\b(?:true|false)\b", s)
                @test !occursin(r"\.\d{8,}", s)
                if be === :latex
                    @test occursin("\\begin{tabular}", s)
                elseif be === :html
                    @test occursin("<table", s)
                else
                    @test !occursin("\\begin{tabular}", s) && !occursin("<table", s)
                end
            end
        end

        # References resolution
        @test occursin("Baqaee", sprint(refs, [:baqaee_farhi_2019, :miller_blair_2009]))
        @test occursin("Leontief", sprint(refs, io0))
        @test occursin("Rasmussen", sprint(refs, io_linkages(io0)))
        @test occursin("Baqaee", sprint(refs, loc))
    end
end
