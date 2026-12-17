"""Optional numerical overlap at planar contacts during CSG export."""
from copy import deepcopy

import numpy as np


def overlap_planar_contacts(node, relative_overlap):
    """Copy and extend matching end caps, returning the input if unchanged.

    A union joins opposite faces. In a difference, cutter mouths meet faces
    with the same outward direction. Reversing cutter normals also handles
    bosses starting at the floor of a recess.
    """
    from .validation import _node_bounds

    if not np.isfinite(relative_overlap) or not 0 < relative_overlap <= 1e-4:
        raise ValueError("relative overlap must be in (0, 1e-4]")
    result = deepcopy(node)
    lower, upper = _node_bounds(result)
    delta = np.linalg.norm(upper - lower) * relative_overlap
    if not delta:
        return node
    changes = {}

    def faces(n, sign=1):
        op = n["op"]
        if "children" in n:
            for index, child in enumerate(n["children"]):
                yield from faces(child, -sign if index and op == "DIFFERENCE" else sign)
            return
        p = n.get("parameters", {})
        bounds = _node_bounds(n)
        def caps(axis, origin, limits, key, column):
            dim = int(np.argmax(np.abs(axis)))
            if abs(axis[dim]) < 1 - 1e-8:
                return
            for end, value in enumerate(limits):
                direction = int(np.sign(axis[dim])) * (2 * end - 1)
                yield (dim, origin[dim] + axis[dim] * value, sign * direction,
                       bounds, p, key, column, end, sign)
        if op in {"CYLINDER", "EXTRUSION", "SPLINE_EXTRUSION"}:
            yield from caps(p["axis"], p["axis_point"], p["extent"], "extent", None)
        if op in {"EXTRUSION", "SPLINE_EXTRUSION"}:
            # A boss may be seated on the side wall of a prism.
            for j in range(3):
                if abs(p["axis"][j]) < 1e-8:
                    for end in (0, 1):
                        yield (j, bounds[end, j], sign * (2*end-1), bounds, p, None, j, end, sign)
        if op == "CUBE":
            for j, axis in enumerate(np.asarray(p["rotation"]).T):
                yield from caps(axis, p["center"], np.array([-0.5, 0.5])*p["size"][j], "size", j)
        if p.get("clip_bounds") is not None:
            for j, axis in enumerate(np.eye(3)):
                yield from caps(axis, np.zeros(3), np.asarray(p["clip_bounds"])[:, j], "clip_bounds", j)

    def visit(n):
        children = n.get("children", [])
        for child in children:
            visit(child)
        if n["op"] not in {"UNION", "DIFFERENCE"}:
            return
        groups = [list(faces(child)) for child in children]
        cut = n["op"] == "DIFFERENCE"
        for i, group in enumerate(groups):
            for other in groups[:min(i, 1) if cut else i]:
                for a in group:
                    for b in other:
                        dim, pos, direction, bounds = a[:4]
                        if dim != b[0] or direction != (b[2] if cut else -b[2]) or abs(pos-b[1]) > delta/2:
                            continue
                        span = np.minimum(bounds[1], b[3][1]) - np.maximum(bounds[0], b[3][0])
                        if np.min(np.delete(span, dim)) <= delta:
                            continue
                        targets = (a,) if cut else (a, b)
                        # For aligned stepped shafts only the narrower cap
                        # should move. Extending the wide one shifts the
                        # visible shoulder. Tilted caps need overlap on both.
                        if (not cut and a[-1] == b[-1] == 1
                                and all("radius" in f[4] and "axis" in f[4]
                                        and abs(f[4]["axis"][dim]) > 1 - 1e-14 for f in targets)):
                            targets = (min(targets, key=lambda f: f[4]["radius"]),)
                        for face in targets:
                            p, key, column, end, sign = face[4:]
                            if sign > 0 and key is not None:
                                changes[id(p), key, column, end] = (p, 2 if cut else 1)
    visit(result)
    if not changes:
        return node
    for (_, key, column, end), (p, factor) in changes.items():
        shift = (2*end-1) * delta * factor
        if key == "size":
            axis = np.asarray(p["rotation"])[:, column]
            p["center"] = (np.asarray(p["center"]) + axis*shift/2).tolist()
            p[key] = list(p[key])
            p[key][column] += abs(shift)
        elif key == "extent":
            p[key] = list(p[key])
            p[key][end] += shift
        else:
            bounds = np.array(p[key], dtype=float)
            bounds[end, column] += shift
            p[key] = bounds.tolist()
    return result
