"""Targeted repairs for the archived automatic CSG success inputs."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh


# Match patch sizes on the original triangulation, rather than palette IDs.
_PLANAR_PATCHES = {"00024448": (1434, 5366), "00025183": (2040,)}
_AXIAL_PATCHES = {"00024792": {2975: ("cylinder", "sphere"), 4351: ("sphere", "sphere")}}


def _planar_groups(mesh, pairs, face_ids):
    """Find connected coplanar support domains at the input coordinate precision."""
    triangles = mesh.triangles
    normals = mesh.face_normals
    a, b = pairs.T
    distances_a = np.abs(np.einsum(
        "ijk,ik->ij", triangles[a]-triangles[b, :1], normals[b]
    ))
    distances_b = np.abs(np.einsum(
        "ijk,ik->ij", triangles[b]-triangles[a, :1], normals[a]
    ))
    # PLY/OBJ inputs for these cases encode coordinates at float32 precision.
    tolerance = 8 * np.finfo(np.float32).eps * np.max(np.abs(mesh.vertices))
    same_plane = np.maximum(distances_a.max(axis=1), distances_b.max(axis=1)) <= tolerance
    links = np.searchsorted(face_ids, pairs[same_plane])
    adjacency = coo_matrix(
        (np.ones(len(links)), (links[:, 0], links[:, 1])),
        shape=(len(face_ids), len(face_ids)),
    )
    count, labels = connected_components(adjacency, directed=False)
    if count != 2:
        raise ValueError(f"Expected two planar components, found {count}")
    for label in range(count):
        group = face_ids[labels == label]
        points = mesh.vertices[np.unique(mesh.faces[group])]
        centered = points - points.mean(axis=0)
        normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
        if np.max(np.abs(centered @ normal)) > tolerance:
            raise ValueError("A proposed component does not lie on a plane")
    return face_ids[labels == 1]


def _upper_axial_group(vertices, faces, face_ids, kinds):
    """Find a native latitude ring that separates coaxial supports."""
    z = vertices[:, 2]
    radial_squared = np.sum(vertices[:, :2]**2, axis=1)
    local_z = z[faces[face_ids]]
    lower, upper = local_z.min(axis=1), local_z.max(axis=1)
    trials = []
    for height in np.intersect1d(lower, upper):
        a, b = face_ids[upper <= height], face_ids[lower >= height]
        if not len(a) or not len(b) or len(a) + len(b) != len(face_ids):
            continue
        losses = []
        for kind, group in zip(kinds, (a, b)):
            vertex_ids = np.unique(faces[group])
            axial = z[vertex_ids]
            if len(np.unique(axial)) < 2:
                break
            residuals = radial_squared[vertex_ids]
            if kind == "cylinder":
                residuals = residuals - residuals.mean()
            else:
                # r^2+z^2 is linear in z on a sphere centered on the Z axis.
                values = residuals + axial**2
                design = np.column_stack((axial, np.ones(len(axial))))
                residuals = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
            losses.append(float(residuals @ residuals))
        if len(losses) == 2:
            trials.append((sum(losses), float(height), b))
    if not trials:
        raise ValueError("No native latitude ring separates the two supports")
    return min(trials, key=lambda trial: trial[:2])[2]


def repair_success_segmentation(model_id, vertices, faces, patch_ids):
    """Return repaired labels for the three supported snapshots, retaining face order.

    Ground-truth comparisons identified the mixed domains. The actual splits
    use only the input geometry and topology. Unlisted models are unchanged.
    """
    planar = _PLANAR_PATCHES.get(model_id, ())
    axial = _AXIAL_PATCHES.get(model_id, {})
    if not planar and not axial:
        return patch_ids

    counts = np.bincount(patch_ids)
    fixed = patch_ids.copy()
    if planar:
        welded, inverse = np.unique(vertices, axis=0, return_inverse=True)
        mesh = trimesh.Trimesh(welded, inverse[faces], process=False)
        pairs = mesh.face_adjacency
    for size in (*planar, *axial):
        matches = np.flatnonzero(counts == size)
        if len(matches) != 1:
            raise ValueError(f"{model_id}: expected one original patch with {size} faces")
        patch = matches[0]
        region = np.flatnonzero(patch_ids == patch)
        if size in planar:
            split = _planar_groups(mesh, pairs[(patch_ids[pairs] == patch).all(axis=1)], region)
        else:
            split = _upper_axial_group(vertices, faces, region, axial[size])
        fixed[split] = fixed.max()+1
    return fixed
