using Test, MacroEconometricModels

@testset "show & report smoke" begin
    io = load_example(:wiot)
    objs = Any[io, leontief(io), ghosh(io), multipliers(io), linkages(io),
               sda(io, io), hypothetical_extraction(io, 1),
               price_model(io; dva=[0.1, 0.0]),
               impact(io, [1.0, 0.0]),
               network_stats(io),
               baqaee_farhi(io), footprint(io, "CO2"),
               ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0])]

    for obj in objs
        s = sprint(show, obj)
        @test !isempty(s)
    end
    # report() prints (returns nothing); redirect to a file to keep test output clean
    mktemp() do _path, ioh
        redirect_stdout(ioh) do
            for obj in objs
                report(obj)
            end
        end
    end
    @test report isa Function
end

@testset "BFMisallocation show" begin
    m = bf_misallocation(production_network(load_example(:wiot); mu=[1.2, 1.1]))
    @test occursin("Misallocation", sprint(show, m)) || occursin("frontier", sprint(show, m))
    mktemp() do _path, ioh
        redirect_stdout(ioh) do
            report(m)
        end
    end
end

@testset "RPT-05 IO tri-backend display & invariants (#975)" begin
    io = load_example(:wiot)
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
        multipliers(io),
        linkages(io),
        sda(io, io),
        hypothetical_extraction(io, 1),
        price_model(io; dva=[0.1, 0.0]),
        impact(io, [1.0, 0.0]),
        network_stats(io),
        baqaee_farhi(io),
        footprint(io, "CO2"),
        footprint(io2, "co2"; by=:region),
        ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0]),
        vertical_specialization(io2, "USA"),
        export_decomposition(io2, "USA"),
        net,
        loc,
        loc.elasticities,
        bf_shock_curve(net, 1; points=3),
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
