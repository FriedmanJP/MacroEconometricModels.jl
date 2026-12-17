# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra, Statistics
using MacroEconometricModels: nsectors, nregions, _invdiag, _classify, _household_coeffs

@testset "Classical IO & Environmental Accounts (6-Pillar Rigor)" begin
    # ── Shared read-only fixtures ────────────────────────────────────────────
    io_wiot = load_example(:wiot)
    # Miller & Blair Table 2.3: Z=[150 500; 200 100], Y=[350; 1700],
    # va=[300 1000; 350 400], x=[1000, 2000]

    # Pure vertical chain Raw -> Final (asymmetric: exposes transpose / backward bugs)
    io_chain = IOData([0.0 500.0; 0.0 0.0],
                      reshape([0.0, 1000.0], 2, 1),
                      [200.0 300.0; 300.0 200.0];
                      sectors=["Raw", "Final"], va_cats=["comp", "surplus"])

    # Small raw-material upstream supplier (x1=10 -> x2=1000, y=[0, 1000])
    io_up = IOData([0.0 10.0; 0.0 0.0],
                   reshape([0.0, 1000.0], 2, 1),
                   reshape([10.0, 990.0], 1, 2);
                   sectors=["Raw", "Final"])

    # Single-VA-row balanced table (via x-form constructor)
    io_1va = IOData([150.0 500.0; 200.0 100.0],
                    reshape([350.0, 1700.0], 2, 1),
                    [1000.0, 2000.0];
                    sectors=["Agr", "Man"])

    @testset "1. IOData construction, accessors & validation" begin
        @test isdefined(MacroEconometricModels, :IOData)
        @test io_wiot isa IOData{Float64} && io_wiot isa AbstractMacroData
        @test nsectors(io_wiot) == 2 && nregions(io_wiot) == 1
        @test io_wiot.x ≈ [1000.0, 2000.0] atol=1e-12
        @test _invdiag([2.0, 0.0]) == [0.5, 0.0]
        @test labels(io_wiot) == io_wiot.sectors
        @test size(io_wiot) == (2, 1)
        @test nobs(io_wiot) == 2 && nvars(io_wiot) == 2 && varnames(io_wiot) == io_wiot.sectors

        # x-form constructor derives a single value-added row (or accepts explicit va)
        @test io_1va.x ≈ [1000.0, 2000.0] && size(io_1va.va) == (1, 2)
        io_ex = IOData(io_wiot.Z, io_wiot.Y, [1000.0, 2000.0]; va=[650.0 1400.0])
        @test size(io_ex.va) == (1, 2)

        # Float32 parameterization propagation (API-05)
        io32 = IOData(Float32.(io_wiot.Z), Float32.(io_wiot.Y), Float32.(io_wiot.va);
                      sectors=io_wiot.sectors)
        @test io32 isa IOData{Float32} && io32 isa AbstractMacroData
        @test io_multipliers(io32) isa IOMultipliers{Float32}
        @test io_multipliers(io32; closed=true) isa IOMultipliers{Float32}

        # Accounting balance & shape/label validation errors
        @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0, 1.0], 2, 1),
                                          reshape([0.0, 0.0], 1, 2); check=true)
        @test_throws ArgumentError IOData([1.0 2.0 3.0; 4.0 5.0 6.0], reshape([1.0, 1.0], 2, 1),
                                          [0.0 0.0]; check=false)
        @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0], 1, 1),
                                          [0.0 0.0]; check=false)
        @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0, 1.0], 2, 1),
                                          reshape([0.0], 1, 1); check=false)
        @test_throws ArgumentError IOData(io_wiot.Z, io_wiot.Y, io_wiot.va; sectors=["only_one"])
        @test_throws ArgumentError IOData(io_wiot.Z, io_wiot.Y, io_wiot.va; fd_cats=["a", "b"])
        @test_throws ArgumentError IOData(io_wiot.Z, io_wiot.Y, io_wiot.va; va_cats=["only_one"])
    end

    @testset "2. Leontief & Ghosh exact algebra + scale invariance" begin
        A = technical_coefficients(io_wiot)
        L = leontief_inverse(io_wiot)
        B = allocation_coefficients(io_wiot)
        G = ghosh_inverse(io_wiot)

        @test A ≈ [0.15 0.25; 0.20 0.05] atol=1e-12
        @test L ≈ [0.95 0.25; 0.20 0.85] ./ 0.7575 atol=1e-12
        @test leontief(io_wiot).A ≈ A && leontief(io_wiot).L ≈ L
        @test L * vec(sum(io_wiot.Y; dims=2)) ≈ io_wiot.x atol=1e-10

        @test B ≈ Diagonal(1 ./ io_wiot.x) * io_wiot.Z atol=1e-12
        @test G ≈ inv(I - B) atol=1e-12
        @test ghosh(io_wiot).B ≈ B && ghosh(io_wiot).G ≈ G
        # Similarity identity: G = x̂⁻¹ L x̂ and value identity V' G = x'
        @test G ≈ Diagonal(1 ./ io_wiot.x) * L * Diagonal(io_wiot.x) atol=1e-10
        V = vec(sum(io_wiot.va; dims=1))
        @test vec(V' * G) ≈ io_wiot.x atol=1e-10

        # Pillar 2: uniform unit rescaling (100x) leaves A, L, B, G invariant
        io100 = IOData(100.0 .* io_wiot.Z, 100.0 .* io_wiot.Y, 100.0 .* io_wiot.va;
                       sectors=io_wiot.sectors)
        @test technical_coefficients(io100) ≈ A atol=1e-12
        @test leontief_inverse(io100) ≈ L atol=1e-12
        @test allocation_coefficients(io100) ≈ B atol=1e-12
        @test ghosh_inverse(io100) ≈ G atol=1e-12

        # G7: Hawkins-Simon productivity validation (ρ(A) < 1, no silent pinv/negative L)
        io_nonprod = IOData([150.0 0.0; 0.0 50.0], reshape([-50.0, 50.0], 2, 1),
                            [100.0, 100.0]; sectors=["Over", "Ok"])
        io_sing = IOData([100.0 0.0; 0.0 50.0], reshape([0.0, 50.0], 2, 1),
                         [100.0, 100.0]; sectors=["Unit", "Ok"])
        io_coupled_bad = IOData([60.0 50.0; 50.0 60.0], reshape([-10.0, -10.0], 2, 1),
                                [100.0, 100.0]; sectors=["C1", "C2"])
        io_near_sing = IOData([100.0 - 1e-11 0.0; 0.0 50.0], reshape([1e-11, 50.0], 2, 1),
                              [100.0, 100.0]; sectors=["Near", "Ok"])
        io_neg_bad = IOData([-150.0 0.0; 0.0 50.0], reshape([250.0, 50.0], 2, 1),
                            [100.0, 100.0]; sectors=["Neg", "Ok"])

        for bad_io in (io_nonprod, io_sing, io_coupled_bad, io_near_sing, io_neg_bad)
            @test_throws ArgumentError leontief_inverse(bad_io)
            @test_throws ArgumentError leontief(bad_io)
            @test_throws ArgumentError ghosh_inverse(bad_io)
            @test_throws ArgumentError ghosh(bad_io)
            @test_throws ArgumentError io_price_model(bad_io; dva=[0.1, 0.0], mode=:leontief)
            @test_throws ArgumentError io_price_model(bad_io; dva=[0.1, 0.0], mode=:ghosh)
            @test_throws ArgumentError io_impact(bad_io, [1.0, 0.0])
            @test_throws ArgumentError hypothetical_extraction(bad_io, 1)
        end
        # Mixed model checks productivity of A_UU without silent pinv fallback
        @test_throws ArgumentError io_impact(io_nonprod, [1.0, 0.0]; fix=Dict(2 => 100.0))
        @test_throws ArgumentError io_impact(io_sing, [1.0, 0.0]; fix=Dict(2 => 100.0))

        # Double-sided boundary (Pillar 5): ‖A‖₁ >= 1 yet ρ(A) < 1 MUST be accepted
        io_nilp = IOData([0.0 500.0; 0.0 0.0], reshape([-400.0, 100.0], 2, 1),
                         [100.0, 100.0]; sectors=["Up", "Dn"])
        @test leontief_inverse(io_nilp) ≈ [1.0 5.0; 0.0 1.0] atol=1e-12
        io_col1 = IOData([50.0 50.0; 0.0 0.0], reshape([0.0, 50.0], 2, 1),
                         [100.0, 50.0]; sectors=["S1", "S2"])
        @test leontief_inverse(io_col1) ≈ [2.0 2.0; 0.0 1.0] atol=1e-12
        # Signed productive table (ρ(A) < 1) succeeds
        io_signed_ok = IOData([10.0 -2.0; 4.0 8.0], reshape([12.0, 10.0], 2, 1),
                              reshape([6.0, 16.0], 1, 2); sectors=["A", "B"])
        @test leontief_inverse(io_signed_ok) * (I - technical_coefficients(io_signed_ok)) ≈ I atol=1e-12

        # Explicit check_productive=false bypasses productivity on invertible non-productive
        # matrices, yet STILL throws ArgumentError on strictly singular (I - A) (never pinv!)
        @test leontief_inverse(io_nonprod; check_productive=false) ≈ [-2.0 0.0; 0.0 2.0] atol=1e-12
        @test ghosh_inverse(io_nonprod; check_productive=false) ≈ [-2.0 0.0; 0.0 2.0] atol=1e-12
        @test leontief(io_nonprod; check_productive=false).L ≈ [-2.0 0.0; 0.0 2.0] atol=1e-12
        @test ghosh(io_nonprod; check_productive=false).G ≈ [-2.0 0.0; 0.0 2.0] atol=1e-12
        @test io_price_model(io_nonprod; dva=[0.1, 0.2], check_productive=false).dp ≈ [-0.2, 0.4] atol=1e-12
        @test_throws ArgumentError leontief_inverse(io_sing; check_productive=false)
        @test_throws ArgumentError ghosh_inverse(io_sing; check_productive=false)
        @test_throws ArgumentError io_price_model(io_sing; dva=[0.1, 0.0], mode=:leontief, check_productive=false)
        @test_throws ArgumentError io_price_model(io_sing; dva=[0.1, 0.0], mode=:ghosh, check_productive=false)
        @test_throws ArgumentError io_impact(io_sing, [1.0, 0.0]; fix=Dict(2 => 100.0), check_productive=false)
        @test_throws ArgumentError hypothetical_extraction(io_sing, 1; check_productive=false)

        # Non-finite entries rejected cleanly
        io_nan = IOData([NaN 0.0; 0.0 10.0], reshape([10.0, 90.0], 2, 1),
                        [100.0, 100.0]; check=false)
        @test_throws ArgumentError leontief_inverse(io_nan)
    end

    @testset "3. Multipliers: Type I vs Type II & 1-VA-row guard (IO-H1)" begin
        L = leontief_inverse(io_wiot)
        h_inc = vec(io_wiot.va[1, :]) ./ io_wiot.x       # [0.30, 0.50] labor compensation
        s_loop = sum(io_wiot.va[1, :]) / sum(io_wiot.va) # 1300 / 2050 = 0.63414634...

        # Output multipliers: Type II strictly > Type I
        om1 = io_multipliers(io_wiot; kind=:output, closed=false)
        om2 = io_multipliers(io_wiot; kind=:output, closed=true)
        @test om1 isa IOMultipliers{Float64} && om1 isa AbstractIOResult
        @test om1.type === :open && om2.type === :closed
        @test om1.values ≈ [1.5181518151815182, 1.452145214521452] atol=1e-10
        @test all(om2.values .> om1.values .+ 1e-6)

        # Income multipliers use household compensation row va[1,:], NOT total VA (≡ [1,1])
        im1 = io_multipliers(io_wiot; kind=:income, closed=false)
        im2 = io_multipliers(io_wiot; kind=:income, closed=true)
        @test im1.values ≈ vec(L' * h_inc) atol=1e-12
        @test !(im1.values ≈ [1.0, 1.0])
        # Exact Schur-complement closed income ratio: L2[n+1, 1:n] == (1/(1-s)) * (L' h_inc)
        @test im2.values ≈ (1 / (1 - s_loop)) .* im1.values atol=1e-10
        @test all(im2.values .> im1.values .+ 1e-6)

        # Adversarial low-labor-share table (previously gave closed 0.111 < open 1.0!)
        io_low = IOData(zeros(2, 2), reshape([100.0, 100.0], 2, 1),
                        [10.0 10.0; 90.0 90.0]; sectors=["S1", "S2"])
        il1 = io_multipliers(io_low; kind=:income, closed=false)
        il2 = io_multipliers(io_low; kind=:income, closed=true)
        @test il1.values ≈ [0.1, 0.1] atol=1e-12
        @test il2.values ≈ [1.0 / 9.0, 1.0 / 9.0] atol=1e-12
        @test all(il2.values .> il1.values)

        # Employment multipliers: Type II strictly > Type I
        em1 = io_multipliers(io_wiot; kind=:employment, closed=false)
        em2 = io_multipliers(io_wiot; kind=:employment, closed=true)
        @test em1.kind === :employment && em2.kind === :employment
        @test all(em2.values .> em1.values .+ 1e-6)

        # Single-VA-row & zero-leakage closed Leontief must throw ArgumentError (never SingularException)
        @test_throws ArgumentError io_multipliers(io_1va; kind=:output, closed=true)
        @test_throws ArgumentError io_multipliers(io_1va; kind=:income, closed=true)
        io_noleak = IOData(io_wiot.Z, io_wiot.Y, [650.0 1400.0; 0.0 0.0])
        @test_throws ArgumentError io_multipliers(io_noleak; kind=:output, closed=true)

        # Error branches
        @test_throws ArgumentError _household_coeffs(io_wiot, :bogus)
        bare = IOData(io_wiot.Z, io_wiot.Y, io_wiot.va; sectors=io_wiot.sectors)
        @test_throws ArgumentError io_multipliers(bare; kind=:employment)
    end

    @testset "4. Price model: Leontief & Dietzenbacher Ghosh dual (IO-C2)" begin
        L = leontief_inverse(io_wiot)
        v = vec(sum(io_wiot.va; dims=1)) ./ io_wiot.x
        @test v ≈ [0.65, 0.70] atol=1e-12

        # Zero shock -> base prices p == 1 for both modes
        for m in (:leontief, :ghosh)
            r0 = io_price_model(io_wiot; mode=m)
            @test r0.dp ≈ zeros(2) atol=1e-12
            @test r0.p ≈ ones(2) atol=1e-12
            @test r0.mode === m
        end

        # Base-price identity: L' v == x̂⁻¹ G' x̂ v == 1
        @test io_price_model(io_wiot; dva=v, mode=:leontief).dp ≈ ones(2) atol=1e-12
        @test io_price_model(io_wiot; dva=v, mode=:ghosh).dp ≈ ones(2) atol=1e-12

        # Dietzenbacher (1997) equivalence on asymmetric :wiot
        for dv in ([0.10, 0.0], [0.0, 0.10], [0.05, -0.03])
            rl = io_price_model(io_wiot; dva=dv, mode=:leontief)
            rg = io_price_model(io_wiot; dva=dv, mode=:ghosh)
            @test rl.dp ≈ L' * dv atol=1e-12
            @test rg.dp ≈ L' * dv atol=1e-12
            @test rg.dp ≈ rl.dp atol=1e-12
            @test rg.p ≈ ones(2) .+ rg.dp atol=1e-12
        end

        # Pure vertical chain Raw -> Final: forward-only pass-through, ZERO backward leak!
        up_l = io_price_model(io_chain; dva=[0.1, 0.0], mode=:leontief)
        up_g = io_price_model(io_chain; dva=[0.1, 0.0], mode=:ghosh)
        @test up_l.dp ≈ [0.1, 0.05] atol=1e-12
        @test up_g.dp ≈ [0.1, 0.05] atol=1e-12

        dn_l = io_price_model(io_chain; dva=[0.0, 0.1], mode=:leontief)
        dn_g = io_price_model(io_chain; dva=[0.0, 0.1], mode=:ghosh)
        @test dn_l.dp ≈ [0.0, 0.1] atol=1e-12
        @test dn_g.dp ≈ [0.0, 0.1] atol=1e-12

        # Zero-output sector corner: Ghosh guard matches Leontief
        io_z = IOData([10.0 0.0; 0.0 0.0], reshape([90.0, 0.0], 2, 1),
                      reshape([90.0, 0.0], 1, 2); sectors=["Live", "Dead"])
        @test io_price_model(io_z; dva=[0.1, 0.2], mode=:ghosh).dp ≈
              io_price_model(io_z; dva=[0.1, 0.2], mode=:leontief).dp atol=1e-12

        # Dict API, dtax additivity, and validation errors
        r_ref = io_price_model(io_wiot; dva=[0.10, 0.0])
        @test io_price_model(io_wiot; dva=Dict("Agriculture" => 0.10)).dp ≈ r_ref.dp atol=1e-12
        rtax = io_price_model(io_wiot; dva=[0.05, 0.0], dtax=[0.05, 0.0])
        @test rtax.dv ≈ [0.10, 0.0]
        @test rtax.dp ≈ r_ref.dp atol=1e-12
        @test_throws ArgumentError io_price_model(io_wiot; mode=:bogus)
        @test_throws ArgumentError io_price_model(io_wiot; dva=[1.0])
    end

    @testset "5. Hypothetical extraction: strict :forward < :complete (IO-C1)" begin
        rc = hypothetical_extraction(io_wiot, 1; mode=:complete)
        rb = hypothetical_extraction(io_wiot, 1; mode=:backward)
        rf = hypothetical_extraction(io_wiot, 1; mode=:forward)
        rp = hypothetical_extraction(io_wiot, 1; mode=:partial, share=0.5)

        # Exact closed-form oracles on Miller & Blair Table 2.3 (sector 1)
        @test rc.total_loss ≈ 1210.5263157894738 atol=1e-8
        @test rc.sector_loss ≈ [1000.0, 210.52631578947376] atol=1e-8
        @test rc.loss_pct_go ≈ rc.total_loss / sum(io_wiot.x) atol=1e-12
        @test rc.loss_pct_gdp ≈ rc.total_loss / sum(io_wiot.va) atol=1e-12

        # :forward zeroes ONLY row 1 of A (leaves y[1] = 350 intact):
        # x_red[1] = 350, x_red[2] = (1700 + 0.20*350)/0.95 = 1770/0.95
        @test rf.sector_loss ≈ [650.0, 2000.0 - 1770.0 / 0.95] atol=1e-8
        @test rf.total_loss ≈ 650.0 + (2000.0 - 1770.0 / 0.95) atol=1e-8
        # :backward zeroes ONLY col 1 of A: x_red[2] = 1700/0.95, x_red[1] = 350 + 0.25*x_red[2]
        x2_b = 1700.0 / 0.95
        @test rb.sector_loss ≈ [1000.0 - (350.0 + 0.25 * x2_b), 2000.0 - x2_b] atol=1e-8

        # Anti-smoke strict inequalities (catches :forward ≡ :complete!)
        @test 0.0 < rb.total_loss < rc.total_loss - 100.0
        @test 0.0 < rf.total_loss < rc.total_loss - 100.0
        @test !(rf.sector_loss ≈ rc.sector_loss)
        @test 0.0 < rp.total_loss < rc.total_loss - 1e-6
        @test rp.share ≈ 0.5 && rp.mode === :partial

        # Partial forward share=0.5 strictly between 0 and full forward
        rf_half = hypothetical_extraction(io_wiot, 1; mode=:forward, share=0.5)
        @test 0.0 < rf_half.total_loss < rf.total_loss - 1e-6

        # share=1 :partial matches :complete; name & multi-sector extraction
        @test hypothetical_extraction(io_wiot, 1; mode=:partial, share=1.0).total_loss ≈ rc.total_loss atol=1e-10
        @test hypothetical_extraction(io_wiot, "Agriculture").total_loss ≈ rc.total_loss atol=1e-10
        rall = hypothetical_extraction(io_wiot, ["Agriculture", "Manufacturing"])
        @test rall.extracted == [1, 2]
        @test rall.total_loss ≈ sum(io_wiot.x) atol=1e-8

        # Whole-MRIO region extraction
        Z4 = [10.0 4.0 1.0 0.0; 3.0 12.0 0.0 2.0; 1.0 0.0 8.0 3.0; 0.0 2.0 2.0 10.0]
        Y4 = reshape([12.0, 13.0, 11.0, 14.0], 4, 1)
        x4 = vec(sum(Z4; dims=2)) .+ vec(Y4)
        io4 = IOData(Z4, Y4, reshape(x4 .- vec(sum(Z4; dims=1)), 1, 4);
                     sectors=["A", "B", "A", "B"], regions=["North", "South"],
                     fd_cats=["fd"], va_cats=["va"])
        @test hypothetical_extraction(io4, nothing; region="North").extracted == [1, 2]
        @test hypothetical_extraction(io4, "South").extracted == [3, 4]
        @test hypothetical_extraction(io4, nothing; region="North", mode=:forward).total_loss <
              hypothetical_extraction(io4, nothing; region="North", mode=:complete).total_loss

        # Validation errors
        @test_throws ArgumentError hypothetical_extraction(io_wiot, 1; mode=:bogus)
        @test_throws ArgumentError hypothetical_extraction(io_wiot, 1; share=0.0)
        @test_throws ArgumentError hypothetical_extraction(io_wiot, 1; share=1.5)
        @test_throws ArgumentError hypothetical_extraction(io_wiot, "Nonexistent")
        @test_throws ArgumentError hypothetical_extraction(io4, nothing; region="Mars")
    end

    @testset "6. Impact API (open, closed, mixed, VA vs income parity)" begin
        L = leontief_inverse(io_wiot)
        r = io_impact(io_wiot, [1.0, 0.0]; kind=:output)
        @test r isa ImpactResult{Float64}
        @test r.by_sector ≈ L[:, 1] atol=1e-12
        @test r.total ≈ sum(L[:, 1]) atol=1e-12
        @test r.type === :open && isempty(r.fixed)
        @test io_impact(io_wiot, Dict("Agriculture" => 1.0); kind=:output).by_sector ≈ r.by_sector atol=1e-12

        # :va = total value added (== 1 on unit FD); :income = row 1 labor compensation
        @test io_impact(io_wiot, [1.0, 0.0]; kind=:va).total ≈ 1.0 atol=1e-10
        ri_open = io_impact(io_wiot, [1.0, 0.0]; kind=:income, closed=false)
        ri_closed = io_impact(io_wiot, [1.0, 0.0]; kind=:income, closed=true)
        @test ri_open.total ≈ io_multipliers(io_wiot; kind=:income, closed=false).values[1] atol=1e-10
        @test ri_closed.total ≈ io_multipliers(io_wiot; kind=:income, closed=true).values[1] atol=1e-10
        @test ri_closed.total > ri_open.total

        # Employment & satellite extension
        re = io_impact(io_wiot, [1.0, 0.0]; kind=:employment)
        @test re.total ≈ io_multipliers(io_wiot; kind=:employment, closed=false).values[1] atol=1e-10
        rc = io_impact(io_wiot, [1.0, 0.0]; kind=:CO2)
        @test rc.total ≈ emission_multipliers(io_wiot, "CO2")[1, 1] atol=1e-10

        # Closed output strictly > open output; 1-VA-row closed throws ArgumentError
        r2 = io_impact(io_wiot, [1.0, 0.0]; kind=:output, closed=true)
        @test r2.type === :closed && r2.total > r.total + 1e-6
        @test_throws ArgumentError io_impact(io_1va, [1.0, 0.0]; kind=:output, closed=true)

        # Mixed model: fix Manufacturing output at baseline -> zero Mfg output change
        rm = io_impact(io_wiot, [10.0, 0.0]; kind=:output, fix=Dict(2 => io_wiot.x[2]))
        @test rm.type === :mixed && rm.fixed == [2]
        @test abs(rm.by_sector[2]) < 1e-10
        # Exact analytical mixed output: x1_new = (350 + 10 + 0.25*2000) / (1 - 0.15) = 860/0.85
        @test rm.by_sector[1] ≈ (860.0 / 0.85) - 1000.0 atol=1e-10
        # All sectors fixed returns exact x_fix - x
        rm_all = io_impact(io_wiot, [0.0, 0.0]; fix=Dict(1 => 1010.0, 2 => 2000.0))
        @test rm_all.by_sector ≈ [10.0, 0.0] atol=1e-12

        # M-03: Household-closed mixed model (closed=true + fix) exact analytical oracles
        rcm = io_impact(io_wiot, [10.0, 0.0]; kind=:output, closed=true, fix=Dict(2 => io_wiot.x[2]))
        @test rcm.type === :closed_mixed && rcm.fixed == [2]
        @test abs(rcm.by_sector[2]) < 1e-10
        # Exact Schur-closed mixed: det(I - Abar_UU) = 0.85 - 0.30*(7/41) = 32.75/41
        @test rcm.by_sector[1] ≈ 410.0 / 32.75 atol=1e-10
        @test rcm.total > rm.total + 0.5   # induced household consumption strictly amplifies impact

        # Exogenous expansion of fixed sector 2 feeds back via household compensation
        rcm_ex = io_impact(io_wiot, [0.0, 0.0]; kind=:output, closed=true, fix=Dict(2 => 2010.0))
        rm_ex = io_impact(io_wiot, [0.0, 0.0]; kind=:output, closed=false, fix=Dict(2 => 2010.0))
        @test rcm_ex.by_sector[2] ≈ 10.0 atol=1e-12
        @test rcm_ex.by_sector[1] ≈ 137.5 / 32.75 atol=1e-10
        @test rcm_ex.by_sector[1] > rm_ex.by_sector[1] + 1.0
        rcm_inc = io_impact(io_wiot, [0.0, 0.0]; kind=:income, closed=true, fix=Dict(2 => 2010.0))
        @test rcm_inc.total ≈ 205.0 / 32.75 atol=1e-10

        # Closed mixed with all sectors fixed & 1-VA-row rejection
        rcm_all = io_impact(io_wiot, [0.0, 0.0]; closed=true, fix=Dict(1 => 1010.0, 2 => 2000.0))
        @test rcm_all.type === :closed_mixed
        @test rcm_all.by_sector ≈ [10.0, 0.0] atol=1e-12
        @test_throws ArgumentError io_impact(io_1va, [10.0, 0.0]; closed=true, fix=Dict(2 => io_1va.x[2]))

        @test_throws ArgumentError io_impact(io_wiot, [1.0]; kind=:output)
        @test_throws ArgumentError io_impact(io_wiot, [1.0, 0.0]; kind=:bogus)
        @test_throws ArgumentError io_impact(io_wiot, [1.0, 0.0]; fix=[1])
    end

    @testset "7. Network stats, Antràs upstreamness (IO-H6) & Linkages" begin
        ns = io_network_stats(io_wiot)
        L = leontief_inverse(io_wiot)
        G = ghosh_inverse(io_wiot)
        A = technical_coefficients(io_wiot)

        @test ns.domar ≈ domar_weights(io_wiot) atol=1e-12
        @test ns.herfindahl ≈ sum(abs2, ns.domar) atol=1e-12

        # M-03: domar_weights rejects zero or negative total value added (GDP <= 0)
        io_va0 = IOData(io_wiot.Z, io_wiot.Y, zeros(1, 2); check=false)
        io_vaneg = IOData(io_wiot.Z, io_wiot.Y, [-10.0 5.0]; check=false)
        @test_throws ArgumentError domar_weights(io_va0)
        @test_throws ArgumentError domar_weights(io_vaneg)
        @test_throws ArgumentError io_network_stats(io_va0)
        @test ns.multipliers ≈ vec(sum(L; dims=1)) atol=1e-12
        @test ns.multiplier_dispersion ≈ std(ns.multipliers; corrected=true) atol=1e-12
        @test ns.downstreamness ≈ ns.multipliers atol=1e-12
        @test ns.in_degree ≈ vec(sum(A; dims=2)) atol=1e-12
        @test ns.out_degree ≈ vec(sum(A; dims=1)) atol=1e-12

        # IO-H6: Antràs et al. (2012) upstreamness == row sums of Ghosh G (NOT L!)
        @test ns.upstreamness ≈ vec(sum(G; dims=2)) atol=1e-12
        @test !(ns.upstreamness ≈ vec(sum(L; dims=2)))
        # Exact oracle on raw-material supplier (x1=10 -> x2=1000): U == [2.0, 1.0]
        @test io_network_stats(io_up).upstreamness ≈ [2.0, 1.0] atol=1e-12
        # Scale invariance across upstream size α ∈ {10, 500}
        @test io_network_stats(io_chain).upstreamness ≈ [2.0, 1.0] atol=1e-12

        # APL exact formula & zero-linkage branch
        H = L * (L - I)
        for i in 1:2, j in 1:2
            denom = L[i, j] - (i == j ? 1.0 : 0.0)
            @test ns.apl[i, j] ≈ (abs(denom) > 1e-14 ? H[i, j] / denom : 0.0) atol=1e-10
        end
        ns_chain = io_network_stats(io_chain)
        @test ns_chain.apl[2, 1] == 0.0
        @test ns_chain.apl[1, 2] ≈ 1.0 atol=1e-12

        # Linkages & key_sectors(; forward=...)
        lk_g = io_linkages(io_wiot; forward=:ghosh)
        lk_l = io_linkages(io_wiot; forward=:leontief)
        @test isapprox(mean(lk_g.Ui), 1.0; atol=1e-12)
        @test isapprox(mean(lk_g.Uj), 1.0; atol=1e-12)
        @test lk_g.forward ≈ ns.upstreamness atol=1e-12
        @test lk_l.forward ≈ vec(sum(L; dims=2)) atol=1e-12
        @test !(lk_g.forward ≈ lk_l.forward)
        @test key_sectors(io_wiot) == lk_g.classification
        @test key_sectors(io_wiot; forward=:leontief) == lk_l.classification
        @test _classify(1.5, 1.5) == :key && _classify(1.5, 0.5) == :backward
        @test _classify(0.5, 1.5) == :forward && _classify(0.5, 0.5) == :weak
        @test_throws ArgumentError io_linkages(io_wiot; forward=:bogus)
    end

    @testset "8. Environmental extensions & F_Y dimension validation (M-8)" begin
        io_e = IOData(copy(io_wiot.Z), copy(io_wiot.Y), copy(io_wiot.va); sectors=io_wiot.sectors)
        add_extension!(io_e, "CO2", [100.0 300.0]; stressors="CO2", unit="kt")
        S = intensities(io_e, "CO2")
        @test S ≈ [0.10 0.15] atol=1e-12
        M = emission_multipliers(io_e, "CO2")
        @test M ≈ S * leontief_inverse(io_e) atol=1e-12
        fp = io_footprint(io_e, "CO2")
        @test sum(fp.total) ≈ 400.0 atol=1e-10
        @test sum(fp.by_sector) ≈ sum(fp.total) atol=1e-10

        # Nonzero F_Y conservation
        add_extension!(io_e, "land", [5.0 7.0]; stressors=["ha"], unit=["kha"],
                       F_Y=reshape([1.5], 1, 1))
        fpl = io_footprint(io_e, "land")
        @test sum(fpl.total) ≈ 12.0 + 1.5 atol=1e-10

        # M-8: dimension & metadata validation errors
        @test_throws ArgumentError add_extension!(io_e, "bad_fy", [1.0 2.0];
                                                  stressors="s", unit="u", F_Y=[1.0 2.0 3.0])
        @test_throws ArgumentError add_extension!(io_e, "bad_f", [1.0 2.0 3.0];
                                                  stressors=["s"], unit=["u"])
        @test_throws ArgumentError add_extension!(io_e, "bad_s", [1.0 2.0; 3.0 4.0];
                                                  stressors="only_one", unit="u")
        @test_throws ArgumentError add_extension!(io_e, "bad_u", [1.0 2.0; 3.0 4.0];
                                                  stressors=["s1", "s2"], unit=["u1"])
        @test_throws ArgumentError intensities(io_e, "nonexistent")
        @test_throws ArgumentError io_footprint(io_e, "CO2"; by=:bogus)
    end
end
