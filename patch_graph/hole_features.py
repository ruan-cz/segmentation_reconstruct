"""Conservative hole-region certificates on a complete, oriented source solid.

Recognition annotates the graph only. It never changes patch labels, concave
chains, GraphCut, or the user's cut/reference selection.
"""
from utils.seg_timing import timed
from collections import defaultdict

import networkx as nx
import numpy as np

from patch_graph.region_topology import region_topology
from patch_segment.surface_fitting import SurfaceFitter


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / max(float(np.linalg.norm(vector)), 1e-300)


def _solid_reason(pm):
    if any(len(owners) != 2 for owners in pm._edge_faces.values()):
        return 'source mesh has missing faces, open or nonmanifold edges'
    if not np.all(pm.f_area > 0):
        return 'source mesh contains degenerate faces'
    orientation = defaultdict(int)
    for tri in pm.f:
        for a, b in zip(tri, (tri[1], tri[2], tri[0])):
            orientation[tuple(sorted((int(a), int(b))))] += 1 if a < b else -1
    if any(orientation.values()):
        return 'source mesh winding is inconsistent'
    topology = region_topology(pm.f, range(len(pm.f)))
    if not topology['manifold'] or topology['components'] != 1:
        return 'source is not one connected manifold solid'
    points = pm.v[pm.f] - pm.v.mean(0)
    volume = np.einsum('ij,ij->i', points[:, 0],
                       np.cross(points[:, 1], points[:, 2])).sum()/6
    if volume <= 0:
        return 'outward source orientation is not established'
    return None


def _axis(pm, patches):
    reference = pm.graph.nodes[min(patches)]['params']
    return np.asarray(reference[:3]), _unit(reference[3:6])


def _coaxial(a, b, tolerance):
    ca, ua = a
    cb, ub = b
    delta = cb-ca
    return (abs(ua @ ub) > np.cos(np.deg2rad(2)) and
            np.linalg.norm(delta-ua*(delta @ ua)) <= tolerance)


def _ring(pm, vertices, axis, tolerance):
    """Full concentric transverse ring, including angular coverage/order."""
    center, direction = axis
    q = pm.v[np.asarray(vertices)]-center
    z = q @ direction
    radial = q-np.outer(z, direction)
    radii = np.linalg.norm(radial, axis=1)
    radius = float(np.mean(radii))
    if len(vertices) < 6 or radius <= tolerance:
        return None
    if np.ptp(z) > tolerance or np.max(abs(radii-radius)) > max(tolerance, .015*radius):
        return None
    u = _unit(np.cross(direction, np.eye(3)[np.argmin(abs(direction))]))
    angles = np.sort(np.arctan2(radial @ np.cross(direction, u), radial @ u))
    gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
    if gaps.max() >= np.pi/2:
        return None
    return dict(vertices=list(map(int, vertices)), z=float(np.mean(z)), radius=radius)


def _planar_groups(pm, tolerance):
    """Virtual coplanar unions: labels and fitted surfaces are left intact."""
    planes = {p for p, node in pm.graph.nodes(data=True) if node.get('type') == 'Plane'}
    graph = nx.Graph()
    graph.add_nodes_from(planes)
    normals = {p: _unit(np.sum(pm.f_normal[pm.patch2f[p]] *
                              pm.f_area[pm.patch2f[p], None], axis=0)) for p in planes}
    centers = {p: np.mean(pm.f_center[pm.patch2f[p]], axis=0) for p in planes}
    for a, b in pm.graph.edges:
        if (a in planes and b in planes and normals[a] @ normals[b] > .999 and
                abs((centers[a]-centers[b]) @ normals[a]) <= tolerance):
            graph.add_edge(a, b)
    return [(set(group), normals[min(group)]) for group in nx.connected_components(graph)]


@timed('holes')
def annotate_holes(pm, *, source_context=None):
    """Return/attach hole features with blind/through/unknown and their evidence.

    Cylinder/cone inner walls, coaxial annular planar shoulders and inward
    toroidal transitions are supported. Non-axisymmetric, interacting and
    uncertified regions remain unknown. Cut children must use ``cut_part``.
    """
    context = source_context or pm.graph.graph.get('hole_context', 'original')
    pm.graph.graph['hole_context'] = context
    pm.graph.graph['hole_features'] = []
    for _, node in pm.graph.nodes(data=True):
        node['hole_ids'], node['hole_roles'] = [], {}
    for _, _, edge in pm.graph.edges(data=True):
        edge['hole_ids'] = []
    if context != 'original':
        reason = 'cut part: artificial cuts are not certified original hole mouths'
    elif not all(hasattr(pm, key) for key in ('_edge_faces', 'f_normal', 'f_area', 'f2patch')):
        reason = 'complete source topology and oriented surface evidence unavailable'
    else:
        reason = _solid_reason(pm)
    pm.graph.graph['hole_unknown_reason'] = reason
    if reason:
        return []

    scale = float(np.linalg.norm(np.ptp(pm.v, axis=0)))
    tolerance = max(scale*1e-5, np.finfo(float).eps*scale*100)
    walls, curved, axes = set(), set(), {}
    for p, node in pm.graph.nodes(data=True):
        kind, params = node.get('type'), np.asarray(node.get('params', []), dtype=float)
        if kind not in ('Cylinder', 'Cone', 'Torus') or len(params) < 7 or not np.isfinite(params).all():
            continue
        ids = np.asarray(pm.patch2f[p])
        predicted = SurfaceFitter.normals_at(kind, params, pm.f_center[ids])
        predicted /= np.maximum(np.linalg.norm(predicted, axis=1)[:, None], 1e-300)
        alignment = np.einsum('ij,ij->i', predicted, pm.f_normal[ids])
        axis = (params[:3], _unit(params[3:6]))
        q = pm.f_center[ids]-axis[0]
        radial = q-np.outer(q @ axis[1], axis[1])
        radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-300)
        inward = np.einsum('ij,ij->i', radial, pm.f_normal[ids])
        if kind != 'Torus' and np.mean(alignment < -.8) > .9:
            walls.add(p)
            curved.add(p)
            axes[p] = axis
        elif kind == 'Torus' and np.mean(inward < -.05) > .9:
            # A quarter-round bottom/mouth blend is inward radially; the
            # torus's own normal sign varies between its inner/outer branches.
            curved.add(p)
            axes[p] = axis

    topology_cache = {}
    def topology(patches):
        key = tuple(sorted(patches))
        if key not in topology_cache:
            topology_cache[key] = region_topology(pm.f, [f for p in key for f in pm.patch2f[p]])
        return topology_cache[key]

    planes = _planar_groups(pm, tolerance)
    # Connect wall fragments and analytic transitions using ALL adjacencies,
    # including smooth/convex edges. Concavity never controls this expansion.
    composition = nx.Graph()
    composition.add_nodes_from(curved)
    for a, b in pm.graph.edges:
        if a in curved and b in curved and _coaxial(axes[a], axes[b], tolerance):
            composition.add_edge(a, b)
    shoulders = []
    for group, normal in planes:
        topo = topology(group)
        neighbors = set().union(*(set(pm.graph[p]) for p in group))-group
        if not neighbors or not neighbors <= curved:
            continue
        axis = axes[min(neighbors)]
        if (not all(_coaxial(axis, axes[p], tolerance) for p in neighbors) or
                abs(normal @ axis[1]) < .98 or topo['chi'] != 0 or
                len(topo['loops']) != 2 or not topo['manifold'] or topo['components'] != 1 or
                not all(_ring(pm, loop, axis, tolerance) for loop in topo['loops'])):
            continue
        composition.add_nodes_from(group)
        for p in group:
            for n in pm.graph[p]:
                if n in group or n in neighbors:
                    composition.add_edge(p, n)
        shoulders.append(group)

    features = []
    for component in nx.connected_components(composition):
        component = set(component)
        wall_ids = component & walls
        if not wall_ids:
            continue
        axis = _axis(pm, wall_ids)
        region = component.copy()
        bottom = set()
        # A drilled cone ending on the axis is a disk-shaped actual bottom,
        # whereas a countersink joining two finite-radius rings is annular.
        for p in component & walls:
            node = pm.graph.nodes[p]
            topo = topology({p})
            if (node['type'] == 'Cone' and topo['chi'] == 1 and
                    topo['manifold'] and topo['components'] == 1 and len(topo['loops']) == 1 and
                    _ring(pm, topo['loops'][0], axis, tolerance)):
                bottom.add(p)
        wall_ids -= bottom
        for group, normal in planes:
            if group & region:
                continue
            neighbors = set().union(*(set(pm.graph[p]) for p in group))-group
            topo = topology(group)
            if (neighbors and neighbors <= component and abs(normal @ axis[1]) > .98 and
                    topo['chi'] == 1 and len(topo['loops']) == 1 and
                    topo['manifold'] and topo['components'] == 1 and
                    _ring(pm, topo['loops'][0], axis, tolerance)):
                # A connected disk whose entire boundary adjoins this hole is
                # a real cap. Annular shoulders fail this disk certificate.
                region |= group
                bottom |= group

        topo = topology(region)
        all_vertices = np.unique(pm.f[[f for p in region for f in pm.patch2f[p]]])
        z = (pm.v[all_vertices]-axis[0]) @ axis[1]
        mouths, evidence = [], []
        certified = topo['manifold'] and topo['components'] == 1 and topo['closed_boundary']
        for loop in topo['loops']:
            ring = _ring(pm, loop, axis, tolerance)
            if ring is None:
                certified = False
                evidence.append('region boundary is not a full coaxial transverse ring')
                continue
            loop_set = set(loop)
            outside = set()
            for edge in topo['boundary_edges']:
                if set(edge) <= loop_set:
                    outside.update(int(pm.f2patch[f]) for f in pm._edge_faces[tuple(sorted(edge))]
                                   if int(pm.f2patch[f]) not in region)
            # Certify a mouth as an INNER loop of a transverse exterior base
            # face. A sidewall-only blind region's bottom disk fails this.
            base = next(((group, normal) for group, normal in planes if outside and outside <= group), None)
            valid = False
            if base is not None:
                group, normal = base
                base_topo = topology(group)
                base_vertices = np.unique(pm.f[[f for p in group for f in pm.patch2f[p]]])
                q = pm.v[base_vertices]-axis[0]
                radii = np.linalg.norm(q-np.outer(q @ axis[1], axis[1]), axis=1)
                # All base triangles must stay outside the opening; checking
                # centers as well as vertices rejects a disk spanning the hole.
                base_ids = [f for p in group for f in pm.patch2f[p]]
                qc = pm.f_center[base_ids]-axis[0]
                rc = np.linalg.norm(qc-np.outer(qc @ axis[1], axis[1]), axis=1)
                same_loop = any(set(candidate) == loop_set for candidate in base_topo['loops'])
                # Polygonal ring chords are inside the analytic circle.
                clearance = .98*ring['radius']
                axial_out = ((abs(ring['z']-z.max()) <= tolerance and normal @ axis[1] > .98) or
                             (abs(ring['z']-z.min()) <= tolerance and normal @ axis[1] < -.98))
                valid = (base_topo['manifold'] and base_topo['closed_boundary'] and same_loop and
                         len(base_topo['loops']) >= 2 and abs(normal @ axis[1]) > .98 and
                         radii.min() >= clearance and rc.min() >= clearance and axial_out)
            if valid:
                ring['base_patches'] = sorted(outside)
                mouths.append(ring)
            else:
                certified = False
                evidence.append('boundary lacks a verified exterior inner-loop mouth')

        kind = 'unknown'
        if certified and bottom and len(mouths) == 1 and topo['chi'] == 1:
            mouth_z = mouths[0]['z']
            bottom_ids = [f for p in bottom for f in pm.patch2f[p]]
            bottom_z = float(np.mean((pm.f_center[bottom_ids]-axis[0]) @ axis[1]))
            normal = _unit(np.sum(pm.f_normal[bottom_ids]*pm.f_area[bottom_ids, None], axis=0))
            if (abs(mouth_z-bottom_z) > tolerance and
                    (mouth_z-bottom_z)*(normal @ axis[1]) > tolerance):
                kind = 'blind'
        elif certified and not bottom and len(mouths) == 2 and topo['chi'] == 0:
            if abs(mouths[0]['z']-mouths[1]['z']) > tolerance:
                kind = 'through'
        evidence.insert(0, f'{len(mouths)} verified mouth(s), {len(bottom)} bottom patch(es), '
                           f'{len(topo["loops"])} region boundary loop(s), chi={topo["chi"]}')
        if kind == 'unknown':
            evidence.append('region completeness/type is not certified; no inference from line closure')
        shoulder_ids = set().union(*(g for g in shoulders if g <= component)) if shoulders else set()
        feature = dict(id=len(features), type=kind, patches=sorted(region),
                       wall_patches=sorted(wall_ids), bottom_patches=sorted(bottom),
                       shoulder_patches=sorted(shoulder_ids),
                       transition_patches=sorted(component-wall_ids-bottom-shoulder_ids),
                       mouths=mouths, boundary_loops=topo['loops'], chi=topo['chi'],
                       evidence=evidence, source_context=context)
        features.append(feature)
        for p in region:
            node = pm.graph.nodes[p]
            node['hole_ids'].append(feature['id'])
            role = ('wall' if p in wall_ids else 'bottom' if p in bottom else
                    'shoulder' if p in shoulder_ids else 'transition')
            node['hole_roles'][feature['id']] = role
    for a, b, edge in pm.graph.edges(data=True):
        edge['hole_ids'] = sorted(set(pm.graph.nodes[a]['hole_ids']) | set(pm.graph.nodes[b]['hole_ids']))
    pm.graph.graph['hole_features'] = features
    return features


def line_hole_info(pm, vertices):
    """Associate the WHOLE original aggregated chain, independent of closure."""
    if 'hole_features' not in pm.graph.graph:
        annotate_holes(pm)
    reason = pm.graph.graph.get('hole_unknown_reason')
    unknown = dict(type='unknown', hole_id=None, evidence=[reason or 'line is not wholly attributable to one certified hole region'])
    if reason or not hasattr(pm, '_edge_faces'):
        return unknown
    candidates = None
    for a, b in zip(vertices, vertices[1:]):
        owners = pm._edge_faces.get(tuple(sorted((int(a), int(b)))), [])
        ids = set().union(*(set(pm.graph.nodes[int(pm.f2patch[f])].get('hole_ids', [])) for f in owners))
        candidates = ids if candidates is None else candidates & ids
    if not candidates or len(candidates) != 1:
        return unknown
    hid = next(iter(candidates))
    feature = pm.graph.graph['hole_features'][hid]
    return dict(type=feature['type'], hole_id=hid, evidence=list(feature['evidence']))
