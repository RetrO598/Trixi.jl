# Nonzero explicit stage coefficients from the p = 3 Euler optimization.
# Each row stores the coefficients of E1, E2, E3 and the previous increment.
function ros34pw2_rows(::Val{8})
    ((0.0, 0.0, 0.0, 0.0),
     (0.871733043016918, 0.0, 0.0, 0.0),
     (0.8445706001536942, -0.11299064236484185, 0.0, 0.0),
     (0.7339954776421462, 0.06337966180941357, -0.012111173220477885, 0.0),
     (0.7302826257777979, 0.0, 0.0, 0.10866534889551362),
     (0.7740873419796015, 0.0, 0.0, 0.11854464113593939),
     (0.6736636487464219, 0.0, 0.0, 0.27265234281134854),
     (0.14676183476782367, 0.0, 0.3532381652321763, 0.5))
end
function ros34pw2_rows(::Val{10})
    ((0.0, 0.0, 0.0, 0.0),
     (0.871733043016918, 0.0, 0.0, 0.0),
     (0.8445706001536942, -0.11299064236484185, 0.0, 0.0),
     (0.7388759013713938, 0.035558171160604536, -0.004508394427267678, 0.0),
     (0.7446421317929814, 0.0, 0.0, 0.06362926662762748),
     (0.7515924889084559, 0.0, 0.0, 0.09502462982803128),
     (0.7518562501365624, 0.0, 0.0, 0.1331065889158029),
     (0.7912873074127351, 0.0, 0.0, 0.1320212519555084),
     (0.6919861852543928, 0.0, 0.0, 0.26966809442972894),
     (0.15724482296552544, 0.0, 0.34275517703447456, 0.5))
end

"""
    AIMEXROS34PW2(stages, partition; stage_solver=AIMEXNewtonKrylovStageSolver(reuse=1), coupling=nothing)

Fixed-step third-order spatial AIMEX scheme for autonomous equations. The explicit
tableaus for 8 and 10 stages were optimized for the degree-three Euler GLL-DGSEM.
The implicit partition uses four ROS34PW2 solves per step with the same shifted
Jacobian. The Schwarz backend can lag this matrix across steps via `reuse`.
For ten stages, `coupling` optionally supplies five triples of implicit increment
weights for explicit stages 4–8, in order. Each triple must sum to that stage’s
original abscissa. The four ROS34PW2 solve states use the original coefficients.
As in [`AIMEX2`](@ref), each stage evaluates the spatial RHS on the full mesh.
"""
struct AIMEXROS34PW2{N} <: AbstractTimeIntegrationAlgorithm
    rows::NTuple{N, NTuple{4, Float64}}
    coupling::NTuple{N, NTuple{3, Float64}}
    partition::AIMEXPartition
    stage_solver::AIMEXNewtonKrylovStageSolver

    function AIMEXROS34PW2(stages::Integer, partition::AIMEXPartition;
                           stage_solver = AIMEXNewtonKrylovStageSolver(reuse = 1),
                           coupling = nothing)
        stages in (8, 10) || throw(ArgumentError("ROS34PW2 requires 8 or 10 stages."))
        rows = ros34pw2_rows(Val(Int(stages)))
        if coupling !== nothing && (stages != 10 || length(coupling) != 5)
            throw(ArgumentError("ROS34PW2 custom coupling requires five rows and ten stages."))
        end
        coupling_rows = ntuple(length(rows)) do stage
            c = sum(rows[stage])
            if coupling !== nothing && 4 <= stage <= 8
                row = Tuple(Float64.(coupling[stage - 3]))
                length(row) == 3 && all(isfinite, row) &&
                    isapprox(sum(row), c; atol = 1e-12, rtol = 0) ||
                    throw(ArgumentError("Each ROS34PW2 coupling row must sum to its abscissa."))
                row
            else
                (c, 0.0, 0.0)
            end
        end
        return new{length(rows)}(rows, coupling_rows, partition, stage_solver)
    end
end

function aimex_step!(integrator, alg::AIMEXROS34PW2, dt)
    @unpack u, u_tmp, du, t = integrator
    ii = alg.partition.implicit_indices
    cache = integrator.stage_solver_cache
    gamma = 0.435866521508459
    function shifted!(out, v)
        copyto!(u_tmp, u)
        for (j, i) in enumerate(ii)
            u_tmp[i] = v[j]
        end
        aimex_rhs!(integrator, t)
        for (j, i) in enumerate(ii)
            out[j] = v[j] - gamma * dt * du[i]
        end
        return out
    end
    operator = isempty(ii) ? nothing :
               prepare_aimex_row_solver!(cache, alg.stage_solver, shifted!, u, ii,
                                         gamma * dt, integrator.iter)
    return ros34pw2_stages!(integrator, alg, dt, gamma, operator)
end

function ros34pw2_stages!(integrator, alg, dt, gamma, operator)
    @unpack u, u_tmp, du, k1, k2, ki2, work, y, r, residual, t = integrator
    ie, ii = alg.partition.explicit_indices, alg.partition.implicit_indices
    cache = integrator.stage_solver_cache
    weights = (0.24212380706095346, -1.2232505839045147, 1.545260255335102, gamma)
    n = length(alg.rows)
    for stage in 1:n
        active = stage <= 3 || stage == n
        isempty(ie) && !active && continue
        a1, a2, a3, ap = alg.rows[stage]
        c = a1 + a2 + a3 + ap
        if stage == 1
            copyto!(u_tmp, u)
        else
            for i in ie
                u_tmp[i] = u[i] + a1 * k1[i] + a2 * k2[i] + a3 * ki2[i] + ap * work[i]
            end
            c1, c2, c3 = alg.coupling[stage]
            for i in ii
                u_tmp[i] = if stage == n
                    u[i] + ki2[i]
                elseif stage == 3
                    u[i] + a1 * k1[i] + a2 * k2[i]
                else
                    u[i] + c1 * k1[i] + c2 * k2[i] + c3 * ki2[i]
                end
            end
        end
        aimex_rhs!(integrator, t + c * dt)
        increment = stage == 1 ? k1 : stage == 2 ? k2 : stage == 3 ? ki2 : work
        for i in ie
            increment[i] = dt * du[i]
        end
        if active && !isempty(ii)
            # With q = sum(gamma_rj K_j)/gamma, solve M(K_r + q) = h G_r + q.
            for (j, i) in enumerate(ii)
                q = if stage == 1
                    0.0
                elseif stage == 2
                    -2 * k1[i]
                elseif stage == 3
                    (-0.90338057013044082 * k1[i] + 0.054180672388095326 * k2[i]) / gamma
                else
                    (weights[1] * k1[i] + weights[2] * k2[i] + 0.54526025533510214 * ki2[i]) /
                    gamma
                end
                residual[j] = q
                r[j] = dt * du[i] + q
            end
            integrator.counters.attempted_implicit_stages += 1
            solve_aimex_row_stage!(y, r, operator, alg.stage_solver, cache)
            integrator.counters.implicit_stages += 1
            for (j, i) in enumerate(ii)
                increment[i] = y[j] - residual[j]
            end
        end
    end
    for i in eachindex(u)
        u[i] += weights[1] * k1[i] + weights[2] * k2[i] + weights[3] * ki2[i] +
                gamma * work[i]
    end
    return nothing
end
