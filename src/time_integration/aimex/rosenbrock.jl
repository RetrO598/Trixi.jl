# Full-precision stage coefficients. The p = 4 row uses the updated experimental
# coefficients. The other rows come from the AIMEX-ROW solver manual's
# coefficients.json (one-dimensional upwind FRDG optimization).
const AIMEX_ROW_COEFFICIENTS = ((0.09047064892134958, 0.15205272595145394,
                                 0.23635801499344733,
                                 0.3638183178056964),
                                (0.09659534906313676, 0.16263476520909323,
                                 0.25162548361933335,
                                 0.38519338726484503),
                                (0.0947098907752948, 0.16086351984475342,
                                 0.25065986896628056,
                                 0.38503514664946703),
                                (0.07729323187928629, 0.14473894576094970,
                                 0.24325697946256797,
                                 0.38447947626569170),
                                (0.09218250452465719, 0.15831013842072653,
                                 0.24923189975995727,
                                 0.3851752770658228),
                                (0.09129215897787926, 0.15735087183015808,
                                 0.2485718403841625,
                                 0.3850693005895104),
                                (0.09057034662877983, 0.1565384146973579,
                                 0.24796409786588106,
                                 0.384908014861757),
                                (0.08998067824970686, 0.1558586999597045,
                                 0.24743263332862997,
                                 0.38473025950129147))

"""
    AIMEXROW6_2(polydeg, partition; stage_solver=AIMEXNewtonKrylovStageSolver(reuse=1))

Experimental six-stage, second-order AIMEX Rosenbrock-W method for autonomous
systems on a fixed spatial partition. Select the explicit coefficients by
`polydeg` (1–8). The optimized one-dimensional FRDG CFL does not prescribe the
timestep on other spatial discretizations.

Both implicit increments solve with the same shifted Jacobian. The implicit
backend requires Float64 states and Krylov.jl. With the graph Schwarz
configuration, also load ILUZero.jl.
The assembled operator and additive Schwarz ILU(0) factors are reused for
`stage_solver.reuse` steps and refreshed when the timestep changes. With identity
preconditioning the operator is matrix-free and linearized at the start of each
step. Only the linear solver configuration is used. `linear_reltol` defaults to
1e-9 for this method. The fixed-step and callback restrictions of
[`AIMEX2`](@ref) also apply. The spatial RHS is evaluated on the full mesh.
"""
struct AIMEXROW6_2 <: AbstractTimeIntegrationAlgorithm
    d::NTuple{4, Float64}
    partition::AIMEXPartition
    stage_solver::AIMEXNewtonKrylovStageSolver

    function AIMEXROW6_2(polydeg::Integer, partition::AIMEXPartition;
                         stage_solver = AIMEXNewtonKrylovStageSolver(reuse = 1))
        1 <= polydeg <= length(AIMEX_ROW_COEFFICIENTS) ||
            throw(ArgumentError("AIMEX-ROW coefficients require polydeg in 1:8."))
        return new(AIMEX_ROW_COEFFICIENTS[polydeg], partition, stage_solver)
    end
end

function prepare_aimex_row_solver! end
function solve_aimex_row_stage! end

function aimex_step!(integrator, alg::AIMEXROW6_2, dt)
    @unpack u, u_tmp, du, k1, k2, y, r, residual, t = integrator
    ie, ii = alg.partition.explicit_indices, alg.partition.implicit_indices
    cache = integrator.stage_solver_cache
    alpha = (1 - inv(sqrt(2.0))) * dt
    copyto!(u_tmp, u)
    aimex_rhs!(integrator, t)
    for i in ie
        k1[i] = dt * du[i]
    end

    if !isempty(ii)
        for (j, i) in enumerate(ii)
            r[j] = dt * du[i]
        end
        # Differentiate v - alpha * G(U^n, v) at V^n, holding U^n fixed.
        function shifted!(out, v)
            copyto!(u_tmp, u)
            for (j, i) in enumerate(ii)
                u_tmp[i] = v[j]
            end
            aimex_rhs!(integrator, t)
            for (j, i) in enumerate(ii)
                out[j] = v[j] - alpha * du[i]
            end
            return out
        end
        integrator.counters.attempted_implicit_stages += 1
        operator = prepare_aimex_row_solver!(cache, alg.stage_solver, shifted!,
                                             u, ii, alpha, integrator.iter)
        solve_aimex_row_stage!(y, r, operator, alg.stage_solver, cache)
        integrator.counters.implicit_stages += 1
    end

    for stage in (isempty(ie) ? 6 : 2):6
        c = (stage - 1) / 5
        d = stage == 2 ? 0.0 : alg.d[stage - 2]
        for i in ie
            previous = stage == 2 ? k1[i] : dt * du[i]
            u_tmp[i] = u[i] + c * k1[i] + d * (previous - k1[i])
        end
        for (j, i) in enumerate(ii)
            u_tmp[i] = u[i] + c * y[j]
        end
        aimex_rhs!(integrator, t + c * dt)
    end

    for i in ie
        k2[i] = dt * du[i]
    end
    if !isempty(ii)
        # Solve for K6^I - 2K1^I to avoid a separate Jacobian-vector product.
        for (j, i) in enumerate(ii)
            r[j] = dt * du[i] - 2 * y[j]
        end
        integrator.counters.attempted_implicit_stages += 1
        solve_aimex_row_stage!(residual, r, operator, alg.stage_solver, cache)
        integrator.counters.implicit_stages += 1
    end
    for i in ie
        u[i] += 0.5f0 * (k1[i] + k2[i])
    end
    for (j, i) in enumerate(ii)
        u[i] += 1.5f0 * y[j] + 0.5f0 * residual[j]
    end
    return nothing
end
