# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

module MacroEconometricModelsDistributedExt

using MacroEconometricModels
using Distributed

import MacroEconometricModels:
    _next_dist_session_id,
    _dist_session_init_worker,
    _dist_session_delete!,
    _DistSessionCall,
    _DistSingleBlasCall

# =============================================================================
# Optional Distributed Multi-Process Backend (#1088)
# =============================================================================

MacroEconometricModels._distributed_nworkers_ext() =
    Distributed.nprocs() > 1 ? Distributed.nworkers() : 0

function _resolve_dist_workers(workers::Union{Nothing,AbstractVector{Int}})::Vector{Int}
    if workers === nothing
        return collect(Int, Distributed.workers())
    end
    avail = Set{Int}(Distributed.procs())
    for pid in workers
        pid in avail || throw(ArgumentError(
            "Worker process $pid is not active (available procs: $(sort!(collect(avail))))."))
    end
    return collect(Int, workers)
end

function MacroEconometricModels._distributed_map_ext(
        f, items::AbstractVector,
        workers::Union{Nothing,AbstractVector{Int}})
    wpids = _resolve_dist_workers(workers)
    pool = Distributed.WorkerPool(wpids)
    return Distributed.pmap(_DistSingleBlasCall(f), pool, items)
end

function MacroEconometricModels._distributed_session_open_ext(
        init_fn, init_args::Tuple,
        workers::Union{Nothing,AbstractVector{Int}})
    wpids = _resolve_dist_workers(workers)
    sid = _next_dist_session_id()
    @sync for pid in wpids
        @async Distributed.remotecall_fetch(
            _dist_session_init_worker, pid, sid, init_fn, init_args)
    end
    return (sid, wpids)
end

function MacroEconometricModels._distributed_session_map_ext(
        worker_fn, sid::UInt64, items::AbstractVector, wpids::Vector{Int})
    isempty(items) && return Any[]
    pool = Distributed.WorkerPool(wpids)
    return Distributed.pmap(_DistSessionCall(worker_fn, sid), pool, items)
end

function MacroEconometricModels._distributed_session_close_ext(
        sid::UInt64, wpids::Vector{Int})
    @sync for pid in wpids
        @async try
            Distributed.remotecall_fetch(_dist_session_delete!, pid, sid)
        catch
        end
    end
    return nothing
end

end # module MacroEconometricModelsDistributedExt
