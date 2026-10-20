# Solver element IDs and implicit-local unknown IDs are distinct from mesh-file
# IDs. Keep the mapping explicit, including for noncontiguous implicit regions.
struct AIMEXElementLayout
    block_size::Int
    nvariables::Int
    nnodes::Int
    faces::Vector{NTuple{5, Int}}
    elements::Vector{Int}
    element_to_local::Vector{Int}
    local_to_global::Vector{Int}
end

function _aimex_element_graph(semi::SemidiscretizationHyperbolic)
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

function _aimex_implicit_graph(layout::AIMEXElementLayout, graph)
    return [sort!(unique([layout.element_to_local[v]
                          for v in graph.neighbors[e]
                          if layout.element_to_local[v] != 0])) for e in layout.elements]
end

function _aimex_element_layout(semi, partition::AIMEXPartition)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    block_size = nvariables(equations) * nnodes(solver)^ndims(mesh)
    elements = unique(cld.(partition.implicit_indices, block_size))
    validated = AIMEXPartition(semi; implicit_elements = elements)
    if partition.ndofs != validated.ndofs ||
       partition.implicit_indices != validated.implicit_indices
        throw(ArgumentError("AIMEX layout requires complete DGSEM elements."))
    end
    element_to_local = zeros(Int, nelements(solver, cache))
    for (local_, element) in enumerate(elements)
        element_to_local[element] = local_
    end
    faces = NTuple{5, Int}[]
    graph = _aimex_element_graph(semi)
    for face in eachinterface(solver, cache)
        a, b = graph.elements[:, face]
        la, lb = element_to_local[a], element_to_local[b]
        (la == 0 || lb == 0) && continue
        sa, sb = graph.sides[:, face]
        push!(faces, (la, lb, sa, sb, graph.increment[face]))
    end
    return AIMEXElementLayout(block_size, nvariables(equations), nnodes(solver), faces,
                              elements, element_to_local,
                              copy(partition.implicit_indices))
end

# Match the same tangential node on both sides after applying face reversal.
@inline function _aimex_face_indices(direction, node, n)
    direction == 1 && return (1, node)
    direction == 2 && return (n, node)
    direction == 3 && return (node, 1)
    return (node, n)
end
