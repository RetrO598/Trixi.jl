# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
@muladd begin
#! format: noindent

include("tableaus.jl")

"""
    AIMEX2(tableau, partition; stage_solver=AIMEXNewtonKrylovStageSolver())

Experimental fixed-step, spatially partitioned second-order AIMEX reference integrator.
Use `AIMEXTableau2(Val(stages); beta)` for 4–10 stages, or `AIMEX4_2()` for
the default four-stage tableau, and `AIMEXPartition` for `partition`.
Both regions use the complete spatial RHS and consistent stage states at their
interface. This prototype evaluates the full RHS, so it is intended to validate
accuracy and conservation, not to demonstrate regional-computation speedups.
Only forward integration on a fixed mesh is supported; AMR, StepsizeCallback,
and continuous callbacks are unsupported. SaveRestartCallback supports restart output.
The algorithm stores stage-solver configuration; each integrator creates its own
runtime workspace in `stage_solver_cache`.
"""
struct AIMEX2{Tableau, Solver} <: AbstractTimeIntegrationAlgorithm
    tableau::Tableau
    partition::AIMEXPartition
    stage_solver::Solver
end

function AIMEX2(tableau::AIMEXTableau2, partition::AIMEXPartition;
                stage_solver = AIMEXNewtonKrylovStageSolver())
    return AIMEX2(tableau, partition, stage_solver)
end

mutable struct AIMEXStatistics
    implicit_stages::Int
    attempted_implicit_stages::Int
    nonlinear_iterations::Int
    rhs_evaluations::Int
end

mutable struct AIMEXOptions{Callback, RealT}
    callback::Callback
    adaptive::Bool
    maxiters::Int
    tstops::Vector{RealT}
end

mutable struct AIMEXIntegrator{RealT, U, P, Sol, F, Alg, StageSolverCache, Options} <:
               AbstractTimeIntegrator
    u::U
    du::U
    u_tmp::U
    k1::U
    k2::U
    ki2::U
    work::U
    y::U
    r::U
    residual::U
    t::RealT
    tdir::RealT
    dt::RealT
    dtcache::RealT
    iter::Int
    p::P
    sol::Sol
    f::F
    alg::Alg
    stage_solver_cache::StageSolverCache
    opts::Options
    finalstep::Bool
    counters::AIMEXStatistics
end

"""
    aimex_statistics(integrator)

Return AIMEX counters, distinguishing attempted/successful implicit stages,
Newton iterations, and RHS evaluations. The RHS counter includes evaluations
for Jacobian assembly and products, but excludes calls made directly by callbacks.
Each mixed step uses two implicit solves for AIMEX2 and AIMEXROW6_2, or four
for AIMEXROS34PW2.
"""
aimex_statistics(integrator::AIMEXIntegrator) = integrator.counters

include("rosenbrock.jl")
include("ros34pw2.jl")

function init(ode::ODEProblem, alg::Union{AIMEX2, AIMEXROW6_2, AIMEXROS34PW2};
              dt, callback::Union{CallbackSet, Nothing} = nothing,
              adaptive = false, maxiters = typemax(Int), kwargs...)
    t, dt = promote(float(first(ode.tspan)), dt)
    if !(isfinite(dt) && dt > 0 && isfinite(t) && isfinite(last(ode.tspan)) &&
         last(ode.tspan) >= t) || adaptive
        throw(ArgumentError("AIMEX requires a finite positive fixed dt and forward time."))
    end
    if !(ode.u0 isa Vector{<:AbstractFloat}) || length(ode.u0) != alg.partition.ndofs
        throw(ArgumentError("AIMEX requires a vector matching the fixed partition."))
    end
    if ode.p isa AbstractSemidiscretization
        ode.p isa
        Union{SemidiscretizationHyperbolic, SemidiscretizationHyperbolicParabolic} ||
            throw(ArgumentError("AIMEX requires a hyperbolic or hyperbolic-parabolic P4est semidiscretization."))
        _aimex_partition_elements(ode.p, alg.partition)
    end
    if callback !== nothing
        isempty(callback.continuous_callbacks) ||
            throw(ArgumentError("AIMEX does not support continuous callbacks."))
        for cb in callback.discrete_callbacks
            if cb.affect! isa Union{AMRCallback, StepsizeCallback}
                throw(ArgumentError("This callback is unsupported by fixed-grid AIMEX."))
            end
        end
    end
    stage_solver_cache = if isempty(alg.partition.implicit_indices) &&
                            alg isa Union{AIMEXROW6_2, AIMEXROS34PW2}
        nothing
    else
        initialize_aimex_stage_solver(alg.stage_solver, ode.u0, alg.partition)
    end
    u = copy(ode.u0)
    ni = length(alg.partition.implicit_indices)
    opts = AIMEXOptions(callback, false, maxiters,
                        [convert(typeof(t), last(ode.tspan))])
    integrator = AIMEXIntegrator(u, zero(u), zero(u), zero(u), zero(u), zero(u),
                                 zero(u), zeros(eltype(u), ni), zeros(eltype(u), ni),
                                 zeros(eltype(u), ni), t, one(t), dt, dt, 0, ode.p,
                                 (prob = ode,), ode.f, alg, stage_solver_cache, opts,
                                 t == last(ode.tspan), AIMEXStatistics(0, 0, 0, 0))
    initialize_callbacks!(callback, integrator)
    return integrator
end

get_tmp_cache(integrator::AIMEXIntegrator) = (integrator.work,)
DiffEqBase.get_tstops_array(integrator::AIMEXIntegrator) = integrator.opts.tstops
derivative_discontinuity!(::AIMEXIntegrator, ::Bool) = false
terminate!(integrator::AIMEXIntegrator) = (integrator.finalstep = true; nothing)

function add_tstop!(integrator::AIMEXIntegrator, t)
    t >= integrator.t || throw(ArgumentError("Cannot add a past time stop."))
    push!(integrator.opts.tstops, t)
    return nothing
end

function aimex_rhs!(integrator, t)
    integrator.f(integrator.du, integrator.u_tmp, integrator.p, t)
    integrator.counters.rhs_evaluations += 1
    return nothing
end

function aimex_implicit_stage!(integrator, stage, dt)
    @unpack alg = integrator
    indices = alg.partition.implicit_indices
    isempty(indices) && return nothing
    gamma = alg.tableau.c[2]
    alpha = gamma * dt
    time = integrator.t + alg.tableau.c[stage] * dt
    for (j, i) in enumerate(indices)
        r = integrator.u[i]
        if stage == length(alg.tableau.c)
            r += dt * (1 - gamma) * integrator.ki2[i]
        end
        integrator.r[j] = r
        integrator.y[j] = r
    end
    # Newton only changes the compact implicit vector. Explicit stage values and
    # the last accepted solution are never part of the nonlinear unknowns.
    function residual!(g, y)
        for (j, i) in enumerate(indices)
            integrator.u_tmp[i] = y[j]
        end
        aimex_rhs!(integrator, time)
        for (j, i) in enumerate(indices)
            g[j] = y[j] - integrator.r[j] - alpha * integrator.du[i]
        end
        return nothing
    end
    integrator.counters.attempted_implicit_stages += 1
    prepare_aimex_stage_solver!(integrator.stage_solver_cache, alpha)
    iterations = solve_aimex_stage_backend!(integrator.y, residual!, alg.stage_solver,
                                            integrator.stage_solver_cache)
    # Reevaluate the converged stage for the componentwise residual check and
    # the stage derivative used by the subsequent updates.
    residual!(integrator.residual, integrator.y)
    solver = alg.stage_solver
    for j in eachindex(integrator.y)
        scale = max(abs(integrator.y[j]), abs(integrator.r[j]))
        if !(abs(integrator.residual[j]) <= solver.abstol + solver.reltol * scale)
            error("AIMEX stage $stage failed at t=$(integrator.t), dt=$dt: " *
                  "residual=$(maximum(abs, integrator.residual))")
        end
    end
    integrator.counters.implicit_stages += 1
    integrator.counters.nonlinear_iterations += iterations
    return nothing
end

function step!(integrator::AIMEXIntegrator)
    integrator.finalstep && return nothing
    integrator.iter < integrator.opts.maxiters || error("AIMEX exceeded maxiters.")
    t_end = last(integrator.sol.prob.tspan)
    next_stop = t_end
    for stop in integrator.opts.tstops
        if stop > integrator.t
            next_stop = min(next_stop, stop)
        end
    end
    dt = min(integrator.dtcache, next_stop - integrator.t)
    # Bound accumulated roundoff from repeated additions, and snap only to the
    # next scheduled stop so no intervening output time can be skipped.
    if isapprox(integrator.t + dt, next_stop;
                rtol = 8 * (integrator.iter + 1) * eps(typeof(integrator.t)),
                atol = zero(dt))
        dt = next_stop - integrator.t
    end
    isfinite(dt) && dt > 0 || throw(ArgumentError("Invalid AIMEX timestep."))
    integrator.t + dt > integrator.t ||
        throw(ArgumentError("AIMEX timestep cannot advance floating-point time."))
    integrator.dt = dt
    aimex_step!(integrator, integrator.alg, dt)
    integrator.t += dt
    integrator.iter += 1
    integrator.finalstep = integrator.t >= t_end
    handle_callbacks!(integrator.opts.callback, integrator)
    return nothing
end

function aimex_step!(integrator, alg::AIMEX2, dt)
    tab = alg.tableau
    ie, ii = alg.partition.explicit_indices, alg.partition.implicit_indices
    copyto!(integrator.u_tmp, integrator.u)
    if !isempty(ie)
        aimex_rhs!(integrator, integrator.t)
        copyto!(integrator.k1, integrator.du)
    end
    # Stage 2: first solve the implicit region, then evaluate the explicit RHS
    # using that converged neighbor state.
    for i in ie
        integrator.u_tmp[i] = integrator.u[i] + dt * tab.c[2] * integrator.k1[i]
    end
    aimex_implicit_stage!(integrator, 2, dt)
    for i in ii
        integrator.ki2[i] = integrator.du[i]
    end
    if !isempty(ie)
        aimex_rhs!(integrator, integrator.t + tab.c[2] * dt)
        copyto!(integrator.k2, integrator.du)
    end
    for stage in 3:length(tab.c)
        for i in ie
            previous = stage == 3 ? integrator.k2[i] : integrator.du[i]
            integrator.u_tmp[i] = integrator.u[i] +
                                  dt *
                                  (tab.a[stage, 1] * integrator.k1[i] +
                                   tab.a[stage, stage - 1] * previous)
        end
        if stage < length(tab.c)
            for i in ii
                integrator.u_tmp[i] = integrator.u[i] +
                                      dt * tab.c[stage] * integrator.ki2[i]
            end
        else
            aimex_implicit_stage!(integrator, stage, dt)
        end
        if !isempty(ie)
            aimex_rhs!(integrator, integrator.t + tab.c[stage] * dt)
        end
    end
    # No accepted state or time is changed before both implicit stages succeed.
    for i in ie
        integrator.u[i] += dt * (tab.b[2] * integrator.k2[i] +
                            tab.b[end] * integrator.du[i])
    end
    for (j, i) in enumerate(ii)
        integrator.u[i] = integrator.y[j]
    end
    return nothing
end

# The generic loop resets finalstep, which would step a zero-length interval.
function solve!(integrator::AIMEXIntegrator)
    while !integrator.finalstep
        step!(integrator)
    end
    finalize_callbacks(integrator)
    prob = integrator.sol.prob
    return TimeIntegratorSolution((first(prob.tspan), integrator.t),
                                  (prob.u0, integrator.u), prob)
end
end # @muladd
