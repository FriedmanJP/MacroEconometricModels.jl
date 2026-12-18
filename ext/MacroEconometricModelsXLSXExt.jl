# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

module MacroEconometricModelsXLSXExt

using MacroEconometricModels, XLSX
import MacroEconometricModels: IOData

# Parse an IO table from an Excel sheet's used range. The first `n_sectors`
# columns are Z and the next `n_fd` are final demand; blanks coalesce to zero.
function MacroEconometricModels._parse_xlsx_io_ext(
        path::AbstractString; source=nothing, year=nothing,
        sheet=1, n_sectors::Int=0, n_fd::Int=1,
        sectors=String[], kwargs...)
    raw = MacroEconometricModels._xlsx_sheet_matrix_ext(path; sheet=sheet)
    M = map(v -> v isa Number ? Float64(v) : 0.0, raw)
    ns = n_sectors == 0 ? size(M, 1) : n_sectors
    Z = M[1:ns, 1:ns]
    Y = M[1:ns, ns+1:ns+n_fd]
    src = source === nothing ? "" : String(source)
    IOData(Z, Y, vec(sum(Z, dims=2)) .+ vec(sum(Y, dims=2));
           sectors=sectors, source=src, year=year, check=false)
end

function MacroEconometricModels._xlsx_sheet_matrix_ext(path::AbstractString; sheet=1)
    xf = XLSX.readxlsx(path)
    sname = if sheet isa Integer
        XLSX.sheetnames(xf)[Int(sheet)]
    else
        String(sheet)
    end
    # Used range as a Matrix of values (Any / Missing).
    raw = xf[sname][:]
    # Materialise to Array{Any} so callers can mutate cells (WIOD meta blanking).
    A = Array{Any}(undef, size(raw)...)
    for i in eachindex(raw)
        A[i] = raw[i]
    end
    return A
end

end # module
