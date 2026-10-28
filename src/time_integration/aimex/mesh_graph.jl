# Solver element IDs and implicit-local unknown IDs are distinct from mesh-file
# IDs. Keep the mapping explicit, including for noncontiguous implicit regions.
struct AIMEXElementLayout
    block_size::Int
    nvariables::Int
    nnodes::Int
    elements::Vector{Int}
    element_to_local::Vector{Int}
    nodal_pattern::Vector{Vector{Int}}
end

function _aimex_element_graph(semi::Union{SemidiscretizationHyperbolic,
                                          SemidiscretizationHyperbolicParabolic})
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    mesh isa P4estMesh{2} ||
        throw(ArgumentError("AIMEX face graphs require P4estMesh{2}."))
    if nmortars(solver, cache) != 0
        throw(ArgumentError("AIMEX face graphs require conforming P4estMesh elements."))
    end
    neighbors = [Int[] for _ in 1:nelements(solver, cache)]
    elements, sides, increment = _aimex_face_connectivity(mesh, cache.interfaces)
    for face in eachinterface(solver, cache)
        a, b = elements[:, face]
        push!(neighbors[a], b)
        push!(neighbors[b], a)
    end
    foreach(v -> sort!(unique!(v)), neighbors)
    return (; neighbors, elements, sides, increment)
end

# Use P4est's native direction convention: -x, +x, -y, +y.
function _aimex_face_connectivity(::P4estMesh{2}, interfaces)
    elements = copy(interfaces.neighbor_ids)
    sides = similar(elements)
    increment = ones(Int, size(elements, 2))
    for face in axes(elements, 2)
        for side in 1:2
            sides[side, face] = indices2direction(interfaces.node_indices[side, face])
        end
        primary = :i_backward in interfaces.node_indices[1, face]
        secondary = :i_backward in interfaces.node_indices[2, face]
        increment[face] = primary == secondary ? 1 : -1
    end
    return elements, sides, increment
end

function _aimex_implicit_graph(layout::AIMEXElementLayout)
    nodes = layout.nnodes^2
    neighbors = [Int[] for _ in layout.elements]
    for (column, rows) in enumerate(layout.nodal_pattern)
        b = cld(column, nodes)
        append!(neighbors[b], (cld(row, nodes) for row in rows if cld(row, nodes) != b))
    end
    foreach(v -> sort!(unique!(v)), neighbors)
    return neighbors
end

# Validate complete-element partitions without assembling a Jacobian stencil.
function _aimex_partition_elements(semi, partition::AIMEXPartition)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    block_size = nvariables(equations) * nnodes(solver)^ndims(mesh)
    elements = unique(cld.(partition.implicit_indices, block_size))
    validated = AIMEXPartition(semi; implicit_elements = elements)
    if partition.ndofs != validated.ndofs ||
       partition.implicit_indices != validated.implicit_indices
        throw(ArgumentError("AIMEX layout requires complete DGSEM elements."))
    end
    return elements
end

function _aimex_element_layout(semi, partition::AIMEXPartition)
    elements = _aimex_partition_elements(semi, partition)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    block_size = nvariables(equations) * nnodes(solver)^ndims(mesh)
    element_to_local = zeros(Int, nelements(solver, cache))
    for (local_, element) in enumerate(elements)
        element_to_local[element] = local_
    end
    graph = _aimex_element_graph(semi)
    nodal_pattern = _aimex_nodal_pattern(semi, graph, nnodes(solver),
                                         elements, element_to_local)
    return AIMEXElementLayout(block_size, nvariables(equations), nnodes(solver),
                              elements, element_to_local,
                              nodal_pattern)
end

# Match the same tangential node on both sides after applying face reversal.
@inline function _aimex_face_indices(direction, node, n)
    direction == 1 && return (1, node)
    direction == 2 && return (n, node)
    direction == 3 && return (node, 1)
    return (node, n)
end

# Build spatial dependencies independently of the variable-level matrix layout.
function _aimex_nodal_pattern(::SemidiscretizationHyperbolic, graph, n,
                              elements, element_to_local)
    stencil = _aimex_first_derivative_stencil(graph, n)
    return _aimex_restrict_nodal_pattern(stencil, n, elements, element_to_local)
end

function _aimex_nodal_pattern(semi::SemidiscretizationHyperbolicParabolic, graph, n,
                              elements, element_to_local)
    return _aimex_nodal_pattern(semi.solver_parabolic, graph, n,
                                elements, element_to_local)
end

# BR1 differentiates twice. Compose the full gradient/divergence stencil before
# restricting to implicit nodes: an explicit middle element can transmit an
# implicit dependency. The stencil includes each node itself, so its square also
# contains the first-derivative hyperbolic dependencies.
function _aimex_nodal_pattern(::ParabolicFormulationBassiRebay1, graph, n,
                              elements, element_to_local)
    stencil = _aimex_first_derivative_stencil(graph, n)
    composed = [sort!(unique!(reduce(vcat, (stencil[middle] for middle in rows))))
                for rows in stencil]
    return _aimex_restrict_nodal_pattern(composed, n, elements, element_to_local)
end

# Nodal-line volume coupling and oriented face-node coupling of weak LGL DGSEM.
function _aimex_first_derivative_stencil(graph, n)
    nodes = n^2
    stencil = [Int[] for _ in 1:(length(graph.neighbors) * nodes)]
    for e in eachindex(graph.neighbors), j in 1:n, i in 1:n
        column = (e - 1) * nodes + i + n * (j - 1)
        for k in 1:n
            push!(stencil[column], (e - 1) * nodes + k + n * (j - 1))
            push!(stencil[column], (e - 1) * nodes + i + n * (k - 1))
        end
    end
    for face in axes(graph.elements, 2), k in 1:n
        a, b = graph.elements[:, face]
        sa, sb = graph.sides[:, face]
        other = graph.increment[face] == 1 ? k : n + 1 - k
        ia, ja = _aimex_face_indices(sa, k, n)
        ib, jb = _aimex_face_indices(sb, other, n)
        ca = (a - 1) * nodes + ia + n * (ja - 1)
        cb = (b - 1) * nodes + ib + n * (jb - 1)
        push!(stencil[ca], cb)
        push!(stencil[cb], ca)
    end
    foreach(v -> sort!(unique!(v)), stencil)
    return stencil
end

function _aimex_restrict_nodal_pattern(stencil, n, elements, element_to_local)
    nodes = n^2
    pattern = Vector{Int}[]
    for e in elements, node in 1:nodes
        column = (e - 1) * nodes + node
        rows = Int[]
        for target in stencil[column]
            target_element = cld(target, nodes)
            local_ = element_to_local[target_element]
            local_ == 0 && continue
            push!(rows, (local_ - 1) * nodes + mod1(target, nodes))
        end
        push!(pattern, sort!(unique!(rows)))
    end
    return pattern
end
