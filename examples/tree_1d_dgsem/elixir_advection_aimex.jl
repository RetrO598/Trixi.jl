using Trixi
using NLsolve

# Reference AIMEX4,2 prototype: a fixed refined region is implicit. The full
# spatial RHS is evaluated, so this example measures accuracy, not acceleration.
equations = LinearScalarAdvectionEquation1D(1.0)
polydeg = 4
surface_flux = flux_lax_friedrichs
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux)

initial_refinement_level = 3
patch = (type = "box", coordinates_min = (-0.25,), coordinates_max = (0.25,))
mesh = TreeMesh((-1.0,), (1.0,), initial_refinement_level = initial_refinement_level,
                refinement_patches = (patch, patch), periodicity = true)

function initial_condition_aimex_advection(x, t, equations)
    return SVector(1 + 0.2 * sin(pi * (x[1] - t)))
end

semi = SemidiscretizationHyperbolic(mesh, equations,
                                    initial_condition_aimex_advection, solver;
                                    boundary_conditions = boundary_condition_periodic)
tspan = (0.0, 0.2)
ode = semidiscretize(semi, tspan)

centers = [sum(semi.cache.elements.node_coordinates[1, :, e]) / (polydeg + 1)
           for e in 1:Trixi.nelements(solver, semi.cache)]
implicit_elements = findall(x -> abs(x) < 0.3, centers)
partition = Trixi.AIMEXPartition(semi; implicit_elements)
ode_algorithm = Trixi.AIMEX2(Trixi.AIMEX4_2(), partition;
                             stage_solver = Trixi.AIMEXNewtonStageSolver())

dt = 0.005
callbacks = CallbackSet(SummaryCallback(), AnalysisCallback(semi, interval = 20))
integrator = Trixi.init(ode, ode_algorithm; dt, callback = callbacks)
sol = Trixi.solve!(integrator)
