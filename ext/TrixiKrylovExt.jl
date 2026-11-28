module TrixiKrylovExt

using Trixi, Krylov, LinearAlgebra
mutable struct AIMEXNewtonKrylovCache{SchwarzT}
    workspace::Krylov.GmresWorkspace{Float64, Float64, Vector{Float64}}
    work::NTuple{8, Vector{Float64}}
    calls::Int
    builds::Int
    linear_iterations::Int
    alpha::Float64
    schwarz::SchwarzT
    preconditioner_valid::Bool
end

function Trixi.initialize_aimex_stage_solver(config::Trixi.AIMEXNewtonKrylovStageSolver,
                                             u::Vector, partition::Trixi.AIMEXPartition)
    eltype(u) == Float64 || throw(ArgumentError("Newton--GMRES requires Float64 states."))
    (config.layout === nothing || partition.implicit_indices == config.indices) ||
        throw(ArgumentError("Newton--GMRES configuration does not match partition."))
    n = length(partition.implicit_indices)
    n == 0 && return nothing
    schwarz = config.preconditioner == :schwarz_ilu0 ?
              Trixi.create_aimex_schwarz_preconditioner(config, n) : nothing
    return AIMEXNewtonKrylovCache(Krylov.GmresWorkspace(n, n, Vector{Float64}; memory = 40),
                                  ntuple(_ -> zeros(n), 8), 0, 0, 0, NaN, schwarz, false)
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

function Trixi.solve_aimex_stage_backend!(y, residual!,
                                          config::Trixi.AIMEXNewtonKrylovStageSolver,
                                          s::AIMEXNewtonKrylovCache)
    s.calls += 1
    g, perturbed, gp, _, _, trial, gt, rhs = s.work
    residual!(g, y)
    maximum(abs, g) <= config.nonlinear_abstol && return 0
    if s.schwarz !== nothing &&
       (!s.preconditioner_valid || (s.calls - 1) % config.reuse == 0)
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
    J = config.frozen_jacobian ? Trixi.aimex_schwarz_operator(s.schwarz) :
        Trixi.LinearMap{Float64}(jvp!, n; ismutating = true)
    P = Trixi.LinearMap{Float64}((out, v) -> apply_stage_preconditioner!(out, s, v), n;
                                 ismutating = true)
    for iteration in 1:(config.maxiters)
        gnorm = maximum(abs, g)
        gnorm <= config.nonlinear_abstol && return iteration - 1
        @. rhs = -g
        tolerance = config.linear_reltol === nothing ?
                    max(1e-6, min(1e-3, 0.1 * gnorm)) : config.linear_reltol
        solve_stage_gmres!(s, J, rhs, P, tolerance)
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
        maximum(abs, g) <= config.nonlinear_abstol && return iteration
    end
    error("AIMEX Newton failed: residual=$(maximum(abs,g))")
end

function solve_stage_gmres!(s, operator, rhs, preconditioner, tolerance)
    Trixi.TimerOutputs.@timeit Trixi.timer() "AIMEX GMRES" Krylov.gmres!(s.workspace,
                                                                         operator, rhs;
                                                                         N = preconditioner,
                                                                         rtol = tolerance,
                                                                         atol = 1e-15,
                                                                         restart = true,
                                                                         itmax = 320,
                                                                         reorthogonalization = true)
    s.linear_iterations += s.workspace.stats.niter
    s.workspace.stats.solved || error("AIMEX GMRES failed: $(s.workspace.stats.status)")
    return nothing
end

function Trixi.prepare_aimex_row_solver!(s::AIMEXNewtonKrylovCache, config,
                                         shifted!, u, indices, alpha, step)
    if s.schwarz !== nothing
        Trixi.prepare_aimex_stage_solver!(s, alpha)
        if !s.preconditioner_valid || step % config.reuse == 0
            base = s.work[1]
            for (j, i) in enumerate(indices)
                base[j] = u[i]
            end
            s.preconditioner_valid = false
            Trixi.build_aimex_schwarz!(s.schwarz, shifted!, base, s.work)
            s.builds += 1
            s.preconditioner_valid = true
        end
        return Trixi.aimex_schwarz_operator(s.schwarz)
    end

    base, plus, gp, minus, gm = s.work
    for (j, i) in enumerate(indices)
        base[j] = u[i]
    end
    scale = cbrt(eps(Float64)) * (1 + norm(base))
    function product!(out, v)
        nv = norm(v)
        iszero(nv) && return fill!(out, 0)
        delta = scale / nv
        @. plus = base + delta * v
        @. minus = base - delta * v
        shifted!(gp, plus)
        shifted!(gm, minus)
        @. out = (gp - gm) / (2 * delta)
        return out
    end
    return Trixi.LinearMap{Float64}(product!, length(indices); ismutating = true)
end

function Trixi.solve_aimex_row_stage!(increment, rhs, operator, config,
                                      s::AIMEXNewtonKrylovCache)
    all(isfinite, rhs) ||
        error("AIMEX-ROW received a nonfinite stage right-hand side before GMRES.")
    P = Trixi.LinearMap{Float64}((out, v) -> apply_stage_preconditioner!(out, s, v),
                                 length(rhs); ismutating = true)
    tolerance = something(config.linear_reltol, 1e-9)
    s.calls += 1
    solve_stage_gmres!(s, operator, rhs, P, tolerance)
    copyto!(increment, s.workspace.x)
    all(isfinite, increment) || error("AIMEX-ROW produced a nonfinite increment.")
    return nothing
end

end # module
