# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels

@testset "RAS fixed point of already-balanced table" begin
    A = [2.0 1.0; 1.0 3.0]
    u = vec(sum(A, dims=2))
    v = vec(sum(A, dims=1))
    r = ras(A, u, v)
    @test r.converged
    @test r.method === :ras
    @test r.X ≈ A atol=1e-10
    @test maximum(abs, r.residual_u) < 1e-10
    @test maximum(abs, r.residual_v) < 1e-10
end

@testset "RAS hits target margins" begin
    # Hard-coded prior and targets (no RNG)
    A0 = [2.0 1.0; 1.0 2.0]
    u  = [4.0, 5.0]
    v  = [3.0, 6.0]
    @test sum(u) ≈ sum(v)
    r = ras(A0, u, v; tol=1e-12)
    @test r.converged
    @test vec(sum(r.X, dims=2)) ≈ u atol=1e-10
    @test vec(sum(r.X, dims=1)) ≈ v atol=1e-10
    # Structure-preserving: zeros stay zero
    A0z = [2.0 0.0; 1.0 3.0]
    rz = ras(A0z, [2.0, 4.0], [2.5, 3.5]; tol=1e-12)
    @test rz.X[1, 2] == 0.0
    @test vec(sum(rz.X, dims=2)) ≈ [2.0, 4.0] atol=1e-8
    @test vec(sum(rz.X, dims=1)) ≈ [2.5, 3.5] atol=1e-8
end

@testset "RAS rejects negatives and inconsistent margins" begin
    @test_throws ArgumentError ras([-1.0 2.0; 1.0 1.0], [1.0, 2.0], [0.0, 3.0])
    @test_throws ArgumentError ras([1.0 1.0; 1.0 1.0], [3.0, 3.0], [2.0, 2.0])  # 6 ≠ 4
end

@testset "GRAS fixed point of already-balanced signed table" begin
    # Already satisfies margins (including a negative entry)
    A = [-1.0 2.0; 3.0 -1.0]
    u = vec(sum(A, dims=2))   # [1, 2]
    v = vec(sum(A, dims=1))   # [2, 1]
    r = gras(A, u, v)
    @test r.converged
    @test r.method === :gras
    @test r.X ≈ A atol=1e-10
end

@testset "GRAS sign-preserving margin match (J&O-style)" begin
    # Archetypal mixed-sign prior (structure of the Junius–Oosterhaven / Lemelin
    # net-trade toy: positives and a pure-negative column entry). Hard-coded;
    # oracle is margin identities + sign preservation, not a published digit table.
    A0 = [7.0  3.0  5.0  -3.0;
          2.0  9.0  8.0   1.0;
         -2.0  0.0  2.0   1.0]
    u = [15.0, 18.0, 2.0]
    v = [8.0, 10.0, 14.0, 3.0]
    @test sum(u) ≈ sum(v)
    r = gras(A0, u, v; tol=1e-12)
    @test r.converged
    @test vec(sum(r.X, dims=2)) ≈ u atol=1e-9
    @test vec(sum(r.X, dims=1)) ≈ v atol=1e-9
    # Sign preservation (and zeros stay zero)
    for i in eachindex(A0)
        if A0[i] == 0
            @test r.X[i] == 0
        else
            @test sign(r.X[i]) == sign(A0[i])
        end
    end
    # All-nonnegative GRAS reduces to RAS margins
    P = [2.0 1.0; 1.0 2.0]
    uP, vP = [4.0, 5.0], [3.0, 6.0]
    rg = gras(P, uP, vP)
    rr = ras(P, uP, vP)
    @test rg.X ≈ rr.X rtol=1e-8
end

@testset "io_balance(io) fixed point and repair" begin
    io = load_example(:wiot)
    # Already-balanced Miller–Blair table is a fixed point
    b = io_balance(io; method=:ras)
    @test b.Z ≈ io.Z atol=1e-10
    @test b.x ≈ io.x atol=1e-10
    # Row and column identities hold
    @test b.x ≈ vec(sum(b.Z, dims=2)) .+ vec(sum(b.Y, dims=2)) atol=1e-10
    @test b.x ≈ vec(sum(b.Z, dims=1)) .+ vec(sum(b.va, dims=1)) atol=1e-10

    # Perturb Z while holding the published x fixed → breaks both identities
    Zb = copy(io.Z)
    Zb[1, 1] += 50.0
    io_bad = IOData(Zb, io.Y, io.x; va=io.va, sectors=io.sectors,
                    fd_cats=io.fd_cats, va_cats=io.va_cats, check=false)
    @test_throws ArgumentError IOData(Zb, io.Y, io.x; va=io.va, sectors=io.sectors,
                                      check=true)
    fixed = io_balance(io_bad; method=:ras)
    @test fixed.x ≈ vec(sum(fixed.Z, dims=2)) .+ vec(sum(fixed.Y, dims=2)) atol=1e-8
    @test fixed.x ≈ vec(sum(fixed.Z, dims=1)) .+ vec(sum(fixed.va, dims=1)) atol=1e-8
end

@testset "io_balance with GRAS on signed intermediate block" begin
    # Tiny table with a negative intermediate flow (inventory drawdown style)
    Z = [10.0 -2.0; 4.0 8.0]
    Y = reshape([12.0, 10.0], 2, 1)
    # Build a consistent signed table: choose x and va so both identities hold
    # row: x = [10-2+12, 4+8+10] = [20, 22]
    # col need: x_j = colsum(Z)_j + va_j ⇒ va = x - colsum(Z) = [20-14, 22-6] = [6, 16]
    va_ok = reshape([6.0, 16.0], 1, 2)
    io = IOData(Z, Y, va_ok; sectors=["A", "B"], check=true)
    b = io_balance(io; method=:gras)
    @test b.Z ≈ Z atol=1e-10
    # Unbalance Z and repair
    Z2 = copy(Z); Z2[2, 2] += 3.0
    io_bad = IOData(Z2, Y, io.x; va=va_ok, sectors=["A", "B"], check=false)
    fixed = io_balance(io_bad; method=:gras)
    @test fixed.x ≈ vec(sum(fixed.Z, dims=2)) .+ vec(sum(fixed.Y, dims=2)) atol=1e-8
    @test fixed.x ≈ vec(sum(fixed.Z, dims=1)) .+ vec(sum(fixed.va, dims=1)) atol=1e-8
    # Negative cell keeps its sign
    @test fixed.Z[1, 2] < 0
end

@testset "RAS/GRAS show, report, plot, refs" begin
    A0 = [2.0 1.0; 1.0 2.0]
    r = ras(A0, [4.0, 5.0], [3.0, 6.0])
    @test !isempty(sprint(show, r))
    mktemp() do _path, ioh
        redirect_stdout(ioh) do
            report(r)
        end
    end
    p = plot_result(r)
    @test p isa PlotOutput
    @test !isempty(sprint(refs, r))
end

@testset "RASResult serialization" begin
    A0 = [2.0 1.0; 1.0 2.0]
    r = ras(A0, [4.0, 5.0], [3.0, 6.0])
    r2 = MacroEconometricModels._reconstruct_from_container(
        MacroEconometricModels._build_container(r))
    @test r2 isa RASResult
    @test r2.X ≈ r.X
    @test r2.method === r.method
    @test r2.converged == r.converged
end

@testset "SDA decomposition is exact" begin
    io0 = load_example(:wiot)
    # perturb final demand and technology for a second period
    Z1 = io0.Z .* 1.1
    Y1 = io0.Y .* 1.2
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)

    r = sda(io0, io1; method=:additive)
    dx = io1.x .- io0.x
    @test r.effects[:technology] .+ r.effects[:final_demand] ≈ dx atol=1e-8     # additive & exact
    @test all(abs.(r.residual) .< 1e-8)
    @test r.total ≈ dx atol=1e-8
    @test r.on === :output
    @test r.factors == [:technology, :final_demand]

    rm = sda(io0, io1; method=:multiplicative)
    @test haskey(rm.effects, :technology)
    @test haskey(rm.effects, :final_demand)
    @test rm.method == :multiplicative
    # Two-polar geometric mean: product of effects recovers the output ratio.
    @test rm.effects[:technology] .* rm.effects[:final_demand] ≈ rm.total rtol=1e-8
end

@testset "SDA multiplicative is genuinely two-polar (#517)" begin
    # Non-proportional demand change: the two polar decompositions differ, so
    # this discriminates the geometric mean from either single polar — and from
    # the old construction Y_eff := ratio ./ L_eff, under which the product
    # identity held for ANY L_eff. (A proportional Δy makes both polars
    # coincide and the old test vacuous.)
    io0 = load_example(:wiot)
    Z1 = io0.Z .* 1.1
    Y1 = copy(io0.Y)
    Y1[1, :] .*= 1.5                        # sector-1 demand only
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)

    rm = sda(io0, io1; method=:multiplicative)
    L0 = leontief_inverse(io0); L1 = leontief_inverse(io1)
    y0 = vec(sum(io0.Y, dims=2)); y1 = vec(sum(io1.Y, dims=2))
    x0 = L0 * y0; x1 = L1 * y1
    L_p1 = (L1 * y0) ./ x0
    L_p2 = (L1 * y1) ./ (L0 * y1)
    Y_p1 = (L0 * y1) ./ x0
    Y_p2 = (L1 * y1) ./ (L1 * y0)
    @test rm.effects[:technology] ≈ sqrt.(L_p1 .* L_p2) rtol=1e-10
    @test rm.effects[:final_demand] ≈ sqrt.(Y_p1 .* Y_p2) rtol=1e-10
    @test !(rm.effects[:technology] ≈ L_p1)          # ≠ single polar
    @test rm.effects[:technology] .* rm.effects[:final_demand] ≈ rm.total rtol=1e-10
    @test all(abs.(rm.residual) .< 1e-10)
end

@testset "SDA n-factor two-polar residual ≈ 0" begin
    io0 = load_example(:wiot)
    Z1 = io0.Z .* 1.1
    Y1 = io0.Y .* 1.2
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)

    # 3-factor level × mix
    r3 = sda(io0, io1; factors=[:technology, :fd_level, :fd_mix])
    @test all(abs.(r3.residual) .< 1e-10)
    @test r3.factors == [:technology, :fd_level, :fd_mix]
    @test sum(r3.effects[f] for f in r3.factors) ≈ r3.total atol=1e-10
    # Proportional FD scale ⇒ pure level, zero mix
    @test all(abs.(r3.effects[:fd_mix]) .< 1e-10)

    # Non-proportional mix
    Y1b = copy(io0.Y)
    Y1b[1, :] .*= 1.5
    io1b = IOData(Z1, Y1b, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)
    r3b = sda(io0, io1b; factors=[:technology, :fd_level, :fd_mix])
    @test all(abs.(r3b.residual) .< 1e-10)
    @test maximum(abs, r3b.effects[:fd_mix]) > 1e-8
end

@testset "SDA default factors match explicit 2-factor path" begin
    io0 = load_example(:wiot)
    Z1 = io0.Z .* 1.1
    Y1 = io0.Y .* 1.2
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)

    r_default = sda(io0, io1)
    r_named   = sda(io0, io1; factors=[:technology, :final_demand])
    @test r_default.effects[:technology] ≈ r_named.effects[:technology] rtol=1e-12
    @test r_default.effects[:final_demand] ≈ r_named.effects[:final_demand] rtol=1e-12
    @test r_default.total ≈ r_named.total rtol=1e-12
    @test r_default.factors == r_named.factors
end

@testset "SDA emission (extension) decomposition" begin
    io0 = load_example(:wiot)
    Z1 = io0.Z .* 1.1
    Y1 = io0.Y .* 1.2
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)
    add_extension!(io0, "CO2", [10.0 20.0]; stressors=["CO2"], unit=["kt"])
    add_extension!(io1, "CO2", [12.0 18.0]; stressors=["CO2"], unit=["kt"])

    re = sda(io0, io1; on="CO2",
             factors=[:intensity, :technology, :final_demand])
    @test re.on == "CO2"
    @test re.factors == [:intensity, :technology, :final_demand]
    @test length(re.total) == 1
    @test all(abs.(re.residual) .< 1e-10)
    # Explicit total: e = S L y
    e0 = vec(intensities(io0, "CO2") * leontief_inverse(io0) * vec(sum(io0.Y, dims=2)))
    e1 = vec(intensities(io1, "CO2") * leontief_inverse(io1) * vec(sum(io1.Y, dims=2)))
    @test re.total ≈ e1 .- e0 atol=1e-10
end

@testset "SDA fd_destination 4-factor" begin
    io0 = load_example(:wiot)
    Y0 = [300.0 50.0; 1400.0 300.0]
    Y1 = [360.0 60.0; 1600.0 400.0]
    Z1 = io0.Z .* 1.05
    io0b = IOData(io0.Z, Y0, io0.va; sectors=io0.sectors,
                  fd_cats=["C", "G"], va_cats=io0.va_cats, check=false)
    io1b = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors,
                  fd_cats=["C", "G"], va_cats=io0.va_cats, check=false)
    r = sda(io0b, io1b;
            factors=[:technology, :fd_level, :fd_mix, :fd_destination])
    @test all(abs.(r.residual) .< 1e-10)
    @test length(r.factors) == 4
    @test sum(r.effects[f] for f in r.factors) ≈ r.total atol=1e-10
end

@testset "SDA argument errors" begin
    io = load_example(:wiot)
    @test_throws ArgumentError sda(io, io; method=:bogus)
    @test_throws ArgumentError sda(io, io; factors=[:technology, :fd_level])  # mix missing
    @test_throws ArgumentError sda(io, io; factors=[:final_demand])           # no tech
    @test_throws ArgumentError sda(io, io; factors=[:technology, :final_demand, :fd_level])
    @test_throws ArgumentError sda(io, io; factors=[:intensity, :technology, :final_demand])
    @test_throws ArgumentError sda(io, io; method=:multiplicative,
                                    factors=[:technology, :fd_level, :fd_mix])
end

@testset "SDAResult serialization" begin
    io0 = load_example(:wiot)
    Z1 = io0.Z .* 1.1
    Y1 = io0.Y .* 1.2
    io1 = IOData(Z1, Y1, [330.0 1100.0; 385.0 440.0]; sectors=io0.sectors, check=false)
    r = sda(io0, io1)
    r2 = MacroEconometricModels._reconstruct_from_container(
        MacroEconometricModels._build_container(r))
    @test r2 isa SDAResult
    @test r2.effects[:technology] ≈ r.effects[:technology]
    @test r2.effects[:final_demand] ≈ r.effects[:final_demand]
    @test r2.total ≈ r.total
    @test r2.method === r.method
    @test r2.factors == r.factors
end

@testset "IO show, report & tri-backend display" begin
    io = load_example(:wiot)
    objs_smoke = Any[io, leontief(io), ghosh(io), io_multipliers(io), io_linkages(io),
                     sda(io, io), hypothetical_extraction(io, 1),
                     io_price_model(io; dva=[0.1, 0.0]),
                     io_impact(io, [1.0, 0.0]),
                     io_network_stats(io),
                     io_footprint(io, "CO2"),
                     ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0])]

    for obj in objs_smoke
        s = sprint(show, obj)
        @test !isempty(s)
    end
    # report() prints (returns nothing); redirect to a file to keep test output clean
    mktemp() do _path, ioh
        redirect_stdout(ioh) do
            for obj in objs_smoke
                report(obj)
            end
        end
    end
    @test report isa Function

    # RPT-05 IO tri-backend display & invariants (#975)
    Z2 = [100.0 50.0; 0.0 50.0]
    Y2 = [30.0 20.0; 70.0 80.0]
    va2 = reshape([100.0, 100.0], 1, 2)
    io2 = IOData(Z2, Y2, va2; sectors=["USA_s1", "CHN_s1"], regions=["USA", "CHN"],
                 fd_cats=["USA_fd", "CHN_fd"], va_cats=["VA"])
    add_extension!(io2, "co2", [5.0 8.0]; stressors=["CO2"], unit="Mt")

    net = production_network(io; mu=[1.2, 1.0])
    loc = baqaee_farhi(net; elasticities=true)

    objs = Any[
        io,
        leontief(io),
        ghosh(io),
        io_multipliers(io),
        io_linkages(io),
        sda(io, io),
        hypothetical_extraction(io, 1),
        io_price_model(io; dva=[0.1, 0.0]),
        io_impact(io, [1.0, 0.0]),
        io_network_stats(io),
        io_footprint(io, "CO2"),
        io_footprint(io2, "co2"; by=:region),
        ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]),
        vertical_specialization(io2, "USA"),
        export_decomposition(io2, "USA"),
        net,
        loc,
        loc.elasticities,
        bf_shock_curve(net, 1; n_points=3),
        bf_equilibrium(net; dlogA=[0.05, 0.0]),
        bf_wedge_decomp(net; dlogA=[0.05, 0.0]),
        bf_misallocation(net),
        MacroEconometricModels.list_io_sources(),
    ]

    for obj in objs
        cstr = sprint(buf -> show(IOContext(buf, :compact => true), obj))
        @test !isempty(strip(cstr))
        @test !occursin('\n', strip(cstr))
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
                @test !occursin("\\begin{tabular}", s)
                @test !occursin("<table", s)
            end
        end
    end
end

@testset "IO references" begin
    out = sprint(refs, [:baqaee_farhi_2019, :miller_blair_2009])
    @test occursin("Baqaee", out)
    @test occursin("Miller", out)

    # instance dispatch via IO result types
    io = load_example(:wiot)
    @test occursin("Leontief", sprint(refs, io))
    @test occursin("Baqaee", sprint(refs, baqaee_farhi(production_network(io))))
    @test occursin("Rasmussen", sprint(refs, io_linkages(io)))

    # every IO result type resolves references
    for obj in (leontief(io), ghosh(io), io_multipliers(io), sda(io, io),
                ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]),
                hypothetical_extraction(io, 1),
                io_price_model(io; dva=[0.1, 0.0]),
                io_impact(io, [1.0, 0.0]),
                io_network_stats(io),
                io_footprint(io, "CO2"))
        @test !isempty(sprint(refs, obj))
    end
end
