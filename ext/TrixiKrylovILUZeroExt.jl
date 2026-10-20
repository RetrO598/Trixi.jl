module TrixiKrylovILUZeroExt

using Trixi, Krylov, ILUZero, SparseArrays, LinearAlgebra
using Trixi: AIMEXNewtonKrylovStageSolver

struct SchwarzSubdomain
    indices::Vector{Int}
    entries::Vector{Int}
    matrix::SparseMatrixCSC{Float64,Int}
    factor::ILUZero.ILU0Precon{Float64,Int,Float64}
    rhs::Vector{Float64}
    solution::Vector{Float64}
end

struct SchwarzILU0Preconditioner
    rows::Vector{Int}
    values::Vector{Float64}
    ranges::Matrix{UnitRange{Int}}
    domains::Vector{SchwarzSubdomain}
    matrix::SparseMatrixCSC{Float64,Int}
    entries::Vector{Int}
    block_size::Int
    groups::Vector{Vector{Int}}
end

# Nodal-line volume coupling and oriented face-node coupling of weak LGL DGSEM.
function graph_pattern(layout)
    nb, bs = length(layout.elements), layout.block_size
    nv, nodes = layout.nvariables, layout.nnodes
    targets = [[Int[] for _ in 1:bs] for _ in 1:nb]
    for b in 1:nb, column in 1:bs
        node = cld(column, nv)
        i, j = mod1(node, nodes), cld(node, nodes)
        for k in 1:nodes, v in 1:nv
            push!(targets[b][column],
                (b - 1) * bs + v + nv * (k - 1) + nv * nodes * (j - 1))
            push!(targets[b][column],
                (b - 1) * bs + v + nv * (i - 1) + nv * nodes * (k - 1))
        end
    end
    # Every oriented interface contributes both directions. LGL surface lifting
    # couples only matching face nodes, even on a rotated/curved physical face.
    for (a, b, sa, sb, increment) in layout.faces
        for k in 1:nodes
            other = increment == 1 ? k : nodes + 1 - k
            ia, ja = Trixi._aimex_face_indices(sa, k, nodes)
            ib, jb = Trixi._aimex_face_indices(sb, other, nodes)
            na, nb_ = ia + nodes * (ja - 1), ib + nodes * (jb - 1)
            for v in 1:nv, w in 1:nv
                ca, cb = v + nv * (na - 1), v + nv * (nb_ - 1)
                push!(targets[a][ca], (b - 1) * bs + w + nv * (nb_ - 1))
                push!(targets[b][cb], (a - 1) * bs + w + nv * (na - 1))
            end
        end
    end
    rows, columns = Int[], Int[]
    ranges = Matrix{UnitRange{Int}}(undef, nb, bs)
    for b in 1:nb, column in 1:bs
        indices = sort!(unique!(targets[b][column]))
        first_ = length(rows) + 1
        append!(rows, indices)
        append!(columns, fill((b - 1) * bs + column, length(indices)))
        ranges[b, column] = first_:length(rows)
    end
    return rows, columns, zeros(length(rows)), ranges
end

# TODO: Replace this with a more sophisticated graph partitioner, e.g. METIS.jl or KaHIP.jl.
function graph_domains(graph, count, overlap)
    nb = length(graph)
    order = Int[]
    visited = falses(nb)
    # Finish each connected component before visiting the next one. Equal-sized
    # chunks of this traversal bound the per-core unknown imbalance by one block.
    for seed in 1:nb
        visited[seed] && continue
        queue = [seed]
        visited[seed] = true
        head = 1
        while head <= length(queue)
            b = queue[head]
            head += 1
            push!(order, b)
            for v in graph[b]
                if !visited[v]
                    visited[v] = true
                    push!(queue, v)
                end
            end
        end
    end
    domains = Vector{Int}[]
    for domain in 1:count
        core = order[(fld((domain-1)*nb, count)+1):fld(domain*nb, count)]
        blocks = Set(core)
        for layer in 1:overlap
            expanded = union(blocks, (v for b in blocks for v in graph[b]))
            expanded == blocks && break
            blocks = expanded
        end
        push!(domains, sort!(collect(blocks)))
    end
    return domains
end

# Color node-column intersections of the actual stencil. Variables at one node
# share support, so expand each node color into nvariables independent groups.
function jacobian_groups(rows, columns, n, nv)
    nodes = div(n, nv)
    sources = [Int[] for _ in 1:nodes]
    targets = [Int[] for _ in 1:nodes]
    for k in eachindex(rows)
        row, column = cld(rows[k], nv), cld(columns[k], nv)
        push!(sources[row], column)
        push!(targets[column], row)
    end
    foreach(v -> sort!(unique!(v)), sources)
    foreach(v -> sort!(unique!(v)), targets)
    colors = fill(-1, nodes)
    for column in 1:nodes
        forbidden = BitSet()
        for row in targets[column], source in sources[row]
            colors[source] >= 0 && push!(forbidden, colors[source])
        end
        color = 0
        while color in forbidden
            color += 1
        end
        colors[column] = color
    end
    all(length(unique(colors[row])) == length(row) for row in sources) ||
        error("Invalid AIMEX nodal Jacobian coloring")
    groups = [Int[] for _ in 1:((maximum(colors)+1)*nv)]
    for node in 1:nodes, v in 1:nv
        push!(groups[colors[node]*nv+v], (node - 1) * nv + v)
    end
    return filter(!isempty, groups)
end

function Trixi.create_aimex_schwarz_preconditioner(config::AIMEXNewtonKrylovStageSolver,
    n::Int)
    bs = config.layout.block_size
    rows, columns, values, ranges = graph_pattern(config.layout)
    domain_blocks = graph_domains(config.graph, config.subdomains, config.overlap)
    groups = jacobian_groups(rows, columns, n, config.layout.nvariables)
    # Keep structural zeros: dropping them would change the ILU(0) fill pattern.
    pattern = sparse(rows, columns, ones(length(rows)), n, n)
    lookup = Dict((rows[k], columns[k]) => k for k in eachindex(rows))
    global_entries = [lookup[(rowvals(pattern)[entry], column)]
                      for column in axes(pattern, 2) for entry in nzrange(pattern, column)]
    domains = SchwarzSubdomain[]
    for blocks in domain_blocks
        indices = Int[]
        for b in blocks
            append!(indices, ((b-1)*bs+1):(b*bs))
        end
        matrix = pattern[indices, indices]
        entries = Int[]
        for column in axes(matrix, 2), entry in nzrange(matrix, column)
            row = rowvals(matrix)[entry]
            push!(entries, lookup[(indices[row], indices[column])])
        end
        factor = ILUZero.ILU0Precon(matrix)
        push!(domains,
            SchwarzSubdomain(indices, entries, matrix, factor,
                zeros(length(indices)), zeros(length(indices))))
    end
    return SchwarzILU0Preconditioner(rows, values, ranges, domains, pattern,
        global_entries, bs, groups)
end

function Trixi.build_aimex_schwarz!(p::SchwarzILU0Preconditioner, residual!, y, work)
    _, plus, gp, minus, gm, _, _, _ = work
    bs = p.block_size
    Trixi.TimerOutputs.@timeit Trixi.timer() "AIMEX Jacobian assembly" begin
        for group in p.groups
            copyto!(plus, y)
            copyto!(minus, y)
            for index in group
                delta = cbrt(eps(Float64)) * max(abs(y[index]), 1.0)
                plus[index] += delta
                minus[index] -= delta
            end
            residual!(gp, plus)
            residual!(gm, minus)
            for index in group
                b, column = cld(index, bs), mod1(index, bs)
                delta = cbrt(eps(Float64)) * max(abs(y[index]), 1.0)
                for entry in p.ranges[b, column]
                    p.values[entry] = (gp[p.rows[entry]] - gm[p.rows[entry]]) / (2delta)
                end
            end
        end
        global_values = nonzeros(p.matrix)
        for k in eachindex(global_values)
            global_values[k] = p.values[p.entries[k]]
        end
    end
    Trixi.TimerOutputs.@timeit Trixi.timer() "AIMEX ILU0 update" begin
        Trixi.@threaded for domain in eachindex(p.domains)
            local_ = p.domains[domain]
            values = nonzeros(local_.matrix)
            for k in eachindex(values)
                values[k] = p.values[local_.entries[k]]
            end
            ILUZero.ilu0!(local_.factor, local_.matrix)
            factor = local_.factor
            if !all(isfinite, factor.l_nzval) || !all(isfinite, factor.u_nzval) ||
                any(i -> iszero(factor.u_nzval[factor.u_colptr[i+1]-1]), 1:(factor.n))
                error("AIMEX Schwarz ILU(0) failed: nonfinite factor or zero pivot")
            end
        end
    end
    return nothing
end

function Trixi.apply_aimex_schwarz!(out, p::SchwarzILU0Preconditioner, v)
    Trixi.TimerOutputs.@timeit Trixi.timer() "AIMEX Schwarz apply" begin
        Trixi.@threaded for domain in eachindex(p.domains)
            local_ = p.domains[domain]
            for k in eachindex(local_.indices)
                local_.rhs[k] = v[local_.indices[k]]
            end
            ldiv!(local_.solution, local_.factor, local_.rhs)
        end
        # Standard additive Schwarz, with no partition-of-unity weighting or RAS.
        # Separate gather/solve from scatter to avoid writes racing in overlap regions.
        fill!(out, 0)
        for local_ in p.domains, k in eachindex(local_.indices)
            out[local_.indices[k]] += local_.solution[k]
        end
    end
    return out
end

Trixi.aimex_schwarz_operator(p::SchwarzILU0Preconditioner) = p.matrix

end # module
