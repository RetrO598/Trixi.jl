using Trixi
using NLsolve

# A periodic isentropic vortex in a mesh stretched toward x = 0. The central
# small-element strip is implicit; all other elements are explicit. This is a
# correctness prototype with a dense implicit backend and full spatial RHS.
equations = CompressibleEulerEquations2D(1.4)
polydeg = 3
surface_flux = flux_lax_friedrichs
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux)

stretching = 0.95
cells_per_dimension = (8, 4)
function mapping(xi, eta)
    # The minus sign concentrates elements in the center, not at the boundaries.
    return SVector(10 * (xi - stretching * sinpi(xi) / pi), 10 * eta)
end
mesh = StructuredMesh(cells_per_dimension, mapping; periodicity = true)

function initial_condition_aimex_vortex(x, t, equations)
    RealT = eltype(x)
    gamma = equations.gamma
    # A translating periodic image of the classical isentropic vortex.
    dx = mod(x[1] - t + 10, 20) - 10
    dy = mod(x[2] + 10, 20) - 10
    beta = RealT(5)
    r2 = dx^2 + dy^2
    temperature = 1 - (gamma - 1) * beta^2 / (8 * gamma * RealT(pi)^2) * exp(1 - r2)
    rho = temperature^(1 / (gamma - 1))
    velocity_factor = beta / (2 * RealT(pi)) * exp((1 - r2) / 2)
    v1 = 1 - velocity_factor * dy
    v2 = velocity_factor * dx
    p = rho^gamma
    return prim2cons(SVector(rho, v1, v2, p), equations)
end

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_aimex_vortex,
                                    solver;
                                    boundary_conditions = boundary_condition_periodic)
# One complete streamwise traversal, as in the paper's vortex verification.
tspan = (0.0, 20.0)
ode = semidiscretize(semi, tspan)

# StructuredMesh numbers elements with x varying fastest. Select the two central
# columns using logical indices, independent of p and nodal geometry.
nx, ny = cells_per_dimension
implicit_elements = [i + (j - 1) * nx for j in 1:ny
                     for i in 1:nx
                     if abs(i - (nx + 1) / 2) <= 0.5]
partition = Trixi.AIMEXPartition(semi; implicit_elements)
ode_algorithm = Trixi.AIMEX2(Trixi.AIMEX4_2(), partition;
                             stage_solver = Trixi.AIMEXNewtonStageSolver())

dt = 0.02
callbacks = CallbackSet(SummaryCallback(), AnalysisCallback(semi, interval = 10))
integrator = Trixi.init(ode, ode_algorithm; dt, callback = callbacks)
sol = Trixi.solve!(integrator)
