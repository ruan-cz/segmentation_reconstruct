"""Export a checked triangle mesh from the CSG boundary."""

import io

import numpy as np
import trimesh

from .step import _brep_candidates, _ocp


def _triangulate(shape, relative_deflection, angular_deflection=0.05):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopTools import TopTools_IndexedMapOfShape

    api = _ocp()
    box = api.Bnd_Box()
    api.BRepBndLib.AddOptimal_s(shape, box)
    if box.IsVoid():
        return None
    lower, upper = np.asarray(box.Get()).reshape(2, 3)
    scale = np.linalg.norm(upper - lower)
    if scale <= 0:
        return None
    mesher = api.BRepMesh_IncrementalMesh(shape, relative_deflection, True, angular_deflection, True)
    if not mesher.IsDone():
        return None

    vertices, triangles = [], []
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    for index in range(1, faces.Extent() + 1):
        face = api.TopoDS.Face_s(faces.FindKey(index))
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None or not mesh.NbTriangles():
            return None
        offset = len(vertices) - 1  # OCCT triangle indices are one-based.
        transform = location.Transformation()
        vertices.extend(mesh.Node(i).Transformed(transform).Coord() for i in range(1, mesh.NbNodes() + 1))
        for i in range(1, mesh.NbTriangles() + 1):
            a, b, c = mesh.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append((offset + a, offset + b, offset + c))

    # Weld nodes duplicated along B-rep face boundaries at model-relative precision.
    surface = trimesh.Trimesh(vertices=(np.asarray(vertices) - lower) / scale, faces=triangles,
                              process=False)
    surface.merge_vertices(digits_vertex=10)
    if not surface.is_volume:
        return None
    surface.vertices = surface.vertices * scale + lower
    return surface


def csg_to_obj(node, path, *, spline_mode="polygon", tolerance=1e-7,
               max_tolerance=None, relative_deflection=0.001, angular_deflection=0.05):
    """Tessellate a valid boundary using the same spline profiles as SCAD by default.

    The relative linear and angular (radian) deflections govern curved faces.
    An OBJ is written only after its triangulation passes the volume check.
    """
    if not np.isfinite(relative_deflection) or relative_deflection <= 0:
        raise ValueError("relative_deflection must be positive and finite")
    if not np.isfinite(angular_deflection) or not 0 < angular_deflection <= np.pi:
        raise ValueError("angular_deflection must be in (0, pi]")
    for shape, _ in _brep_candidates(node, spline_mode=spline_mode, tolerance=tolerance,
                                     max_tolerance=max_tolerance):
        surface = _triangulate(shape, relative_deflection, angular_deflection)
        if surface is None:
            continue
        payload = trimesh.exchange.obj.export_obj(surface, digits=17).encode("utf-8")
        exported = trimesh.load_mesh(io.BytesIO(payload), file_type="obj")
        if not exported.is_volume:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path
    raise ValueError("CSG evaluation produced no watertight OBJ")
