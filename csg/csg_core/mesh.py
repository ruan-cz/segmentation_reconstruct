"""Export a checked triangle mesh from the CSG boundary."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from .step import _brep_candidates, _ocp, csg_to_step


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
        # A collapsed pole or seam can leave triangles with two identical
        # indices after welding. They have no boundary area but contribute
        # spurious edge incidences. Keep every triangle with three vertices.
        a, b, c = surface.faces.T
        keep = (a != b) & (b != c) & (c != a)
        if not keep.all():
            surface.update_faces(keep)
            surface.remove_unreferenced_vertices()
        if not surface.is_volume:
            return None
    surface.vertices = surface.vertices * scale + lower
    return surface


def _checked_obj(shape, relative_deflection, angular_deflection):
    surface = _triangulate(shape, relative_deflection, angular_deflection)
    if surface is None:
        return None
    payload = trimesh.exchange.obj.export_obj(surface, digits=17).encode("utf-8")
    exported = trimesh.load_mesh(io.BytesIO(payload), file_type="obj")
    return payload if exported.is_volume else None


def csg_to_obj(node, path, *, spline_mode="polygon", tolerance=1e-7,
               max_tolerance=None, relative_deflection=0.001, angular_deflection=0.05,
               diagnostics=None):
    """Tessellate the B-rep using the requested linear and angular deflections.

    If direct tessellation fails, retry from a validated STEP exchange shape.
    Only an OBJ that passes the serialized volume check is written.
    """
    if not np.isfinite(relative_deflection) or relative_deflection <= 0:
        raise ValueError("relative_deflection must be positive and finite")
    if not np.isfinite(angular_deflection) or not 0 < angular_deflection <= np.pi:
        raise ValueError("angular_deflection must be in (0, pi]")
    path = Path(path)
    options = dict(spline_mode=spline_mode, tolerance=tolerance, max_tolerance=max_tolerance)
    backend = "validated_brep_tessellation"
    for shape, _ in _brep_candidates(node, **options):
        payload = _checked_obj(shape, relative_deflection, angular_deflection)
        if payload is not None:
            break
    else:
        backend = "validated_step_roundtrip_tessellation"
        api = _ocp()
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".obj-roundtrip-", dir=path.parent) as directory:
            try:
                exchange = csg_to_step(node, Path(directory) / "boundary.step", **options)
            except ValueError as error:
                raise ValueError("CSG evaluation produced no watertight OBJ") from error
            reader = api.STEPControl_Reader()
            payload = None
            if reader.ReadFile(str(exchange)) == api.IFSelect_RetDone:
                reader.SetSystemLengthUnit(1.0)
                if reader.TransferRoots() > 0:
                    payload = _checked_obj(reader.OneShape(), relative_deflection, angular_deflection)
        if payload is None:
            raise ValueError("CSG evaluation produced no watertight OBJ")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    if diagnostics is not None:
        diagnostics["mesh_backend"] = backend
    return path
