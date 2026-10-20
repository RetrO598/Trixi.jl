module TrixiKrylovExt

using Trixi, Krylov, LinearAlgebra
mutable struct AIMEXNewtonKrylovCache{SchwarzT}
    abstol::Float64
    reltol::Float64
    maxiters::Int
    workspace::Krylov.GmresWorkspace{Float64,Float64,Vector{Float64}}
    work::NTuple{8,Vector{Float64}}
    calls::Int
    builds::Int
    linear_iterations::Int
    reuse::Int
    alpha::Float64
    nonlinear_abstol::Float64
    linear_reltol::Union{Nothing,Float64}
    schwarz::SchwarzT
    preconditioner_valid::Bool
    frozen_jacobian::Bool
    config::Trixi.AIMEXNewtonKrylovStageSolver
end

function Trixi.initialize_aimex_stage_solver(config::Trixi.AIMEXNewtonKrylovStageSolver,
    u::Vector, partition::Trixi.AIMEXPartition)
    eltype(u) == Float64 || throw(ArgumentError("Newton--GMRES requires Float64 states."))
    (config.layout === nothing || partition.implicit_indices == config.indices) ||
        throw(ArgumentError("Newton--GMRES configuration does not match partition."))
    n = length(partition.implicit_indices)
    n == 0 && return config
    schwarz = config.preconditioner == :schwarz_ilu0 ?
              Trixi.create_aimex_schwarz_preconditioner(config, n) : nothing
    return AIMEXNewtonKrylovCache(config.abstol, config.reltol, config.maxiters,
        Krylov.GmresWorkspace(n, n, Vector{Float64}; memory=40),
        ntuple(_ -> zeros(n), 8), 0, 0, 0, config.reuse,
        NaN, config.nonlinear_abstol, config.linear_reltol,
        schwarz, false, config.frozen_jacobian, deepcopy(config))
end

# Already prepared caches are copied only through fresh allocation, never shared.
function Trixi.initialize_aimex_stage_solver(cache::AIMEXNewtonKrylovCache, u, partition)
    config = deepcopy(cache.config)
    return Trixi.initialize_aimex_stage_solver(config, u, partition)
end

function Trixi.prepare_aimex_stage_solver!(s::AIMEXNewtonKrylovCache, alpha)
    if s.alpha != alpha
        s.preconditioner_valid = false
        s.alpha = alpha
    end
    return nothing
end

function apply_stage_preconditioner!(out, s, v)
    if s.schwarz !== nothing
        Trixi.apply_aimex_schwarz!(out, s.schwarz, v)
    else
        copyto!(out, v)
    end
    return out
end

function Trixi.solve_aimex_stage_backend!(y, residual!, s::AIMEXNewtonKrylovCache)
    s.calls += 1
    g, perturbed, gp, _, _, trial, gt, rhs = s.work
    residual!(g, y)
    maximum(abs, g) <= s.nonlinear_abstol && return 0
    if s.schwarz !== nothing &&
        (!s.preconditioner_valid || (s.calls - 1) % s.reuse == 0)
        Trixi.build_aimex_schwarz!(s.schwarz, residual!, y, s.work)
        s.builds += 1
        s.preconditioner_valid = true
        residual!(g, y)
    end
    n = length(y)
    function jvp!(out, v)
        nv = norm(v)
        if nv == 0
            fill!(out, 0)
            return out
        end
        delta = sqrt(eps(Float64)) * (1 + norm(y)) / nv
        @. perturbed = y + delta * v
        residual!(gp, perturbed)
        @. out = (gp - g) / delta
        return out
    end
    J = s.frozen_jacobian ? Trixi.aimex_schwarz_operator(s.schwarz) :
        Trixi.LinearMap{Float64}(jvp!, n; ismutating=true)
    P = Trixi.LinearMap{Float64}((out, v) -> apply_stage_preconditioner!(out, s, v), n;
        ismutating=true)
    for iteration in 1:(s.maxiters)
        gnorm = maximum(abs, g)
        gnorm <= s.nonlinear_abstol && return iteration - 1
        @. rhs = -g
        tolerance = s.linear_reltol === nothing ?
                    max(1e-6, min(1e-3, 0.1 * gnorm)) : s.linear_reltol
        Trixi.TimerOutputs.@timeit Trixi.timer() "AIMEX GMRES" Krylov.gmres!(s.workspace, J,
            rhs; N=P,
            rtol=tolerance,
            atol=1e-15,
            restart=true,
            itmax=320,
            reorthogonalization=true)
        s.linear_iterations += s.workspace.stats.niter
        s.workspace.stats.solved || error("AIMEX GMRES failed: $(s.workspace.stats.status)")
        step = s.workspace.x
        factor = 1.0
        accepted = false
        for backtrack in 0:12
            @. trial = y + factor * step
            finite = true
            try
                residual!(gt, trial)
                finite = all(isfinite, gt)
            catch e
                e isa DomainError || rethrow()
                finite = false
            end
            if finite && maximum(abs, gt) < gnorm
                copyto!(y, trial)
                copyto!(g, gt)
                accepted = true
                break
            end
            factor /= 2
        end
        accepted || error("AIMEX Newton backtracking failed at residual=$gnorm")
        maximum(abs, g) <= s.nonlinear_abstol && return iteration
    end
    error("AIMEX Newton failed: residual=$(maximum(abs,g))")
end

end # module
