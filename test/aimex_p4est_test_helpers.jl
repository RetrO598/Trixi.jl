# Rotated local vertex order forces a reversed interface traversal. All four
# quads remain positively oriented, with physical (nonperiodic) boundaries.
function aimex_rotated_fixture(path; permutation = 1:4)
    points = [(i, j) for j in 0:2 for i in 0:2]
    quads = [(1, 2, 5, 4), (5, 2, 3, 6), (4, 5, 8, 7), (9, 8, 5, 6)]
    open(path, "w") do io
        println(io, "*HEADING\nAIMEX rotated quads\n*NODE")
        for (id, (x, y)) in enumerate(points)
            println(io, "$id, $x, $y, 0")
        end
        println(io, "** ******* E L E M E N T S *************")
        println(io, "*ELEMENT, type=CPS4, ELSET=mesh")
        for (id, quad) in enumerate(quads[permutation])
            println(io, "$id, ", join(quad, ", "))
        end
        println(io, "*ELSET, ELSET=all\n1, 2, 3, 4")
    end
    return path
end

function aimex_reference_ilu0(A)
    F = Matrix(A)
    n = size(A, 1)
    mask = falses(n, n)
    for col in 1:n, entry in nzrange(A, col)
        mask[rowvals(A)[entry], col] = true
    end
    for k in 1:n, i in (k + 1):n
        mask[i, k] || continue
        F[i, k] /= F[k, k]
        for j in (k + 1):n
            mask[i, j] && (F[i, j] -= F[i, k] * F[k, j])
        end
    end
    return UnitLowerTriangular(F), UpperTriangular(F)
end
