using Trixi
using Krylov, ILUZero

# Fixed conforming mesh: one P4est tree per cell, with no refinement or AMR.
# Set stretching > 0 for a static nonuniform grid without changing connectivity.
cells_per_dimension = (40, 40)
stretching = 0.0
function mapping(xi, eta)
    return SVector(10 * (xi - stretching * sinpi(xi) / pi), 10 * eta)
end
mesh = P4estMesh(cells_per_dimension; polydeg = 1, mapping, periodicity = true)
equations = CompressibleEulerEquations2D(1.4)
polydeg = 3
surface_flux = flux_lax_friedrichs
solver = DGSEM(; polydeg, surface_flux)

function initial_condition_aimex_vortex(x, t, equations)
    RealT = eltype(x)
    dx = mod(x[1] - (RealT(-5) + t) + 10, 20) - 10
    dy = mod(x[2] + 10, 20) - 10
    beta = RealT(5)
    r2 = dx^2 + dy^2
    temperature = 1 -
                  (equations.gamma - 1) * beta^2 /
                  (8 * equations.gamma * RealT(pi)^2) * exp(1 - r2)
    rho = temperature^(1 / (equations.gamma - 1))
    factor = beta / (2 * RealT(pi)) * exp((1 - r2) / 2)
    return prim2cons(SVector(rho, 1 - factor * dy, factor * dx,
                             rho^equations.gamma), equations)
end
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_aimex_vortex,
                                    solver;
                                    boundary_conditions = boundary_condition_periodic)
tspan = (0.0, 20.0)
ode = semidiscretize(semi, tspan)

# The vortex has |v-(1,0)| <= beta/(2pi) and c <= sqrt(gamma).
# These global bounds avoid missing a stiff cell as the vortex translates.
# Absolute metric coefficients prevent cancellation on rotated elements.
function aimex_vortex_step_estimates(semi)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    bounds = SVector(1 + 5 / (2pi) + sqrt(equations.gamma),
                     5 / (2pi) + sqrt(equations.gamma))
    estimates = zeros(Trixi.nelements(solver, cache))
    for element in Trixi.eachelement(solver, cache)
        max1 = max2 = 0.0
        for j in Trixi.eachnode(solver), i in Trixi.eachnode(solver)
            g1 = Trixi.get_contravariant_vector(1, cache.elements.contravariant_vectors,
                                                i, j, element)
            g2 = Trixi.get_contravariant_vector(2, cache.elements.contravariant_vectors,
                                                i, j, element)
            inv_j = cache.elements.inverse_jacobian[i, j, element]
            max1 = max(max1, sum(abs.(g1) .* bounds) * inv_j)
            max2 = max(max2, sum(abs.(g2) .* bounds) * inv_j)
        end
        estimates[element] = 2 / (Trixi.nnodes(solver) * (max1 + max2))
    end
    return estimates
end
local_dt_estimates = aimex_vortex_step_estimates(semi)
explicit_target_dt = 0.008
implicit_buffer = 1
# The uniform mesh has no distinguished stiff cells. Use a central square to
# exercise mixed explicit/implicit integration; set this override to nothing to
# select cells using the conservative local-step bounds above.
nx, ny = cells_per_dimension
implicit_elements_override = [i + (j - 1) * nx for j in 1:ny
                              for i in 1:nx
                              if abs(i - (nx + 1) / 2) <= nx / 8 &&
                                 abs(j - (ny + 1) / 2) <= ny / 8]
implicit_elements = if implicit_elements_override === nothing
    let selected = Set(findall(<(explicit_target_dt), local_dt_estimates))
        graph = Trixi._aimex_element_graph(semi)
        for layer in 1:implicit_buffer
            selected = union(selected, (v for e in selected for v in graph.neighbors[e]))
        end
        sort!(collect(selected))
    end
else
    implicit_elements_override
end
partition = Trixi.AIMEXPartition(semi; implicit_elements)
subdomains = 4
overlap = 1
nonlinear_atol = 1e-12
nonlinear_reltol = 1e-10
newton_atol = nonlinear_atol / 4
inner_tolerance = 1e-6
reuse = 20
frozen_jacobian = true
stage_solver = Trixi.AIMEXNewtonKrylovStageSolver(semi, partition;
                                                  preconditioner = :schwarz_ilu0,
                                                  subdomains = min(subdomains,
                                                                   max(1,
                                                                       length(implicit_elements))),
                                                  overlap,
                                                  abstol = nonlinear_atol,
                                                  reltol = nonlinear_reltol,
                                                  nonlinear_abstol = newton_atol,
                                                  linear_reltol = inner_tolerance, reuse,
                                                  frozen_jacobian)
ode_algorithm = Trixi.AIMEX2(Trixi.AIMEX4_2(), partition; stage_solver)
dt = 0.004
callbacks = CallbackSet(SummaryCallback(), AnalysisCallback(semi, interval = 100))
integrator = Trixi.init(ode, ode_algorithm; dt, callback = callbacks)
sol = Trixi.solve!(integrator)
