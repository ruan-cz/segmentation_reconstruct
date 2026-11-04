"""Conservative hole-region certificates on a complete, oriented source solid.

Recognition annotates the graph only. It never changes patch labels, concave
chains, GraphCut, or the user's cut/reference selection.
"""
from copy import deepcopy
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


def _build_hole_provenance(pm, features):
    certified = [feature for feature in features if feature['type'] in {'blind', 'through'}]
    old_to_new = {feature['id']: index for index, feature in enumerate(certified)}
    inherited = []
    face_hole_ids = [set() for _ in range(len(pm.f))]
    feature_areas = []
    for feature in certified:
        copy = deepcopy(feature)
        copy['id'] = old_to_new[feature['id']]
        inherited.append(copy)
        face_ids = sorted({fid for patch in feature['patches'] for fid in pm.patch2f[patch]})
        feature_areas.append(float(np.sum(pm.f_area[face_ids])))
        for face_id in face_ids:
            face_hole_ids[face_id].add(copy['id'])
    return dict(
        features=inherited,
        face_hole_ids=[tuple(sorted(ids)) for ids in face_hole_ids],
        feature_areas=feature_areas,
    )


def propagate_hole_provenance(parent_pm, child):
    provenance = getattr(parent_pm, '_hole_provenance', None)
    source_faces = child.get('source_faces')
    if provenance is None or source_faces is None:
        return None
    source_faces = np.asarray(source_faces, dtype=int)
    faces = np.asarray(child['f'], dtype=int)
    if (source_faces.shape != (len(faces),) or len(source_faces) == 0 or
            source_faces.min() < 0 or source_faces.max() >= len(provenance['face_hole_ids'])):
        return None

    vertices = np.asarray(child['v'], dtype=float)
    triangles = vertices[faces]
    areas = .5*np.linalg.norm(
        np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]),
        axis=1,
    )
    inherited_face_ids = [provenance['face_hole_ids'][face] for face in source_faces]
    retained = []
    for hole_id, expected in enumerate(provenance['feature_areas']):
        actual = float(sum(area for area, ids in zip(areas, inherited_face_ids) if hole_id in ids))
        tolerance = max(expected*1e-6, np.finfo(float).eps*max(expected, 1.)*1000)
        if expected > 0 and abs(actual-expected) <= tolerance:
            retained.append(hole_id)
    if not retained:
        return None

    remap = {old: new for new, old in enumerate(retained)}
    features = []
    for old in retained:
        feature = deepcopy(provenance['features'][old])
        feature['id'] = remap[old]
        feature['source_context'] = 'inherited_original'
        features.append(feature)
    return dict(
        features=features,
        face_hole_ids=[tuple(remap[old] for old in ids if old in remap)
                       for ids in inherited_face_ids],
        feature_areas=[provenance['feature_areas'][old] for old in retained],
    )


def _apply_hole_provenance(pm, provenance):
    features = deepcopy(provenance['features'])
    face_hole_ids = [tuple(ids) for ids in provenance['face_hole_ids']]
    if len(face_hole_ids) != len(pm.f):
        return None
    pm._hole_provenance = provenance
    pm._hole_face_ids = face_hole_ids
    for patch, node in pm.graph.nodes(data=True):
        ids = sorted(set().union(*(set(face_hole_ids[fid]) for fid in pm.patch2f[patch])))
        node['hole_ids'] = ids
        node['hole_roles'] = {hole_id: 'inherited' for hole_id in ids}
    for first, second, edge in pm.graph.edges(data=True):
        edge['hole_ids'] = sorted(
            set(pm.graph.nodes[first]['hole_ids']) | set(pm.graph.nodes[second]['hole_ids'])
        )
    pm.graph.graph['hole_features'] = features
    pm.graph.graph['hole_unknown_reason'] = None
    pm.graph.graph['hole_provenance'] = 'complete certified original feature surfaces'
    return features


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
    if context == 'original' and hasattr(pm, '_hole_face_ids'):
        del pm._hole_face_ids
    for _, node in pm.graph.nodes(data=True):
        node['hole_ids'], node['hole_roles'] = [], {}
    for _, _, edge in pm.graph.edges(data=True):
        edge['hole_ids'] = []
    provenance = getattr(pm, '_hole_provenance', None)
    if context != 'original' and provenance is not None:
        inherited = _apply_hole_provenance(pm, provenance)
        if inherited is not None:
            return inherited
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
    walls, curved, axes, inward_spheres = set(), set(), {}, {}
    for p, node in pm.graph.nodes(data=True):
        kind, params = node.get('type'), np.asarray(node.get('params', []), dtype=float)
        if kind not in ('Cylinder', 'Cone', 'Torus', 'Sphere') or not np.isfinite(params).all():
            continue
        if kind == 'Sphere':
            if len(params) < 4:
                continue
            ids = np.asarray(pm.patch2f[p])
            predicted = SurfaceFitter.normals_at(kind, params, pm.f_center[ids])
            predicted /= np.maximum(np.linalg.norm(predicted, axis=1)[:, None], 1e-300)
            alignment = np.einsum('ij,ij->i', predicted, pm.f_normal[ids])
            if np.mean(alignment < -.8) > .9:
                curved.add(p)
                inward_spheres[p] = params[:3]
            continue
        if len(params) < 7:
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
        compatible = False
        if a in axes and b in axes:
            compatible = _coaxial(axes[a], axes[b], tolerance)
        elif a in inward_spheres and b in axes:
            center, (origin, direction) = inward_spheres[a], axes[b]
            delta = center-origin
            sphere_radius = float(np.asarray(pm.graph.nodes[a]['params'])[3])
            compatible = np.linalg.norm(delta-direction*(delta @ direction)) <= max(
                tolerance, .02*sphere_radius
            )
        elif b in inward_spheres and a in axes:
            center, (origin, direction) = inward_spheres[b], axes[a]
            delta = center-origin
            sphere_radius = float(np.asarray(pm.graph.nodes[b]['params'])[3])
            compatible = np.linalg.norm(delta-direction*(delta @ direction)) <= max(
                tolerance, .02*sphere_radius
            )
        if compatible:
            composition.add_edge(a, b)
    shoulders = []
    for group, normal in planes:
        topo = topology(group)
        neighbors = set().union(*(set(pm.graph[p]) for p in group))-group
        if not neighbors or not neighbors <= curved:
            continue
        axial_neighbors = [p for p in neighbors if p in axes]
        if not axial_neighbors:
            continue
        axis = axes[min(axial_neighbors)]
        if (not all(_coaxial(axis, axes[p], tolerance) for p in axial_neighbors) or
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
            spherical_cap = bool(neighbors) and neighbors <= set(inward_spheres)
            transverse_cap = (bool(topo['loops']) and abs(normal @ axis[1]) > .98 and
                              _ring(pm, topo['loops'][0], axis, tolerance))
            if (neighbors and neighbors <= component and
                    topo['chi'] == 1 and len(topo['loops']) == 1 and
                    topo['manifold'] and topo['components'] == 1 and
                    (transverse_cap or spherical_cap)):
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
        elif (not bottom and len(wall_ids) == 1 and topo['chi'] == 1 and
              len(topo['loops']) == 1 and
              pm.graph.nodes[next(iter(wall_ids))]['type'] == 'Cylinder'):
            # A side-drilled cylindrical dimple can meet a curved support in a
            # non-transverse loop, so an analytic ring test is inapplicable.
            # Inward orientation, disk topology, one support owner and a
            # concave attachment still provide a complete blind-cavity proof.
            wall = next(iter(wall_ids))
            outside = set()
            loop_set = set(topo['loops'][0])
            for edge in topo['boundary_edges']:
                if set(edge) <= loop_set:
                    outside.update(
                        int(pm.f2patch[f])
                        for f in pm._edge_faces[tuple(sorted(edge))]
                        if int(pm.f2patch[f]) not in region
                    )
            if (len(outside) == 1 and
                    all(pm.graph.has_edge(wall, patch) and
                        pm.graph[wall][patch].get('border_type') == 1
                        for patch in outside)):
                kind = 'blind'
                mouths = [dict(vertices=list(map(int, topo['loops'][0])),
                               base_patches=sorted(outside))]
                certified = True
                evidence.append(
                    'inward cylindrical disk has one concave exterior support boundary'
                )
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

    # Planar prismatic through holes: the inward-facing side planes form a
    # concave cycle whose union is an annulus.  Its two boundary loops must be
    # inner loops of distinct, parallel exterior planes with opposite outward
    # normals.  This covers rectangular/polygonal through holes without
    # treating arbitrary concave grooves as holes.
    plane_nodes = {p for p, node in pm.graph.nodes(data=True)
                   if node.get('type') == 'Plane'}
    concave_planes = nx.Graph()
    for a, b, edge in pm.graph.edges(data=True):
        if a in plane_nodes and b in plane_nodes and edge.get('border_type') == 1:
            concave_planes.add_edge(a, b)
    occupied = set().union(*(set(feature['patches']) for feature in features)) if features else set()
    planar_regions = []
    for component in nx.connected_components(concave_planes):
        component = set(map(int, component))
        planar_regions.append(component)
        # A coplanar mouth/base patch can be concave-adjacent to every wall,
        # joining an otherwise valid wall cycle into a wheel.  Recover the
        # induced neighbor cycle instead of requiring the whole component to
        # be the annulus.
        for hub in component:
            ring = set(map(int, concave_planes.neighbors(hub)))
            graph = concave_planes.subgraph(ring)
            if (len(ring) >= 3 and nx.is_connected(graph) and
                    all(graph.degree[p] == 2 for p in ring)):
                planar_regions.append(ring)

    seen_regions = set()
    for region in planar_regions:
        key = tuple(sorted(region))
        if key in seen_regions or len(region) < 3 or region & occupied:
            continue
        seen_regions.add(key)
        topo = topology(region)
        if not topo['manifold'] or topo['components'] != 1 or not topo['closed_boundary']:
            continue

        # A fully planar concave component may describe a closed blind pocket:
        # its surface is a disk and its only boundary attaches to one exterior
        # support.  Keeping the complete component includes planar transitions
        # as well as its bottom, and certifies all of its internal concave lines.
        if topo['chi'] == 1 and len(topo['loops']) == 1:
            loop = topo['loops'][0]
            outside = set()
            loop_set = set(loop)
            for edge in topo['boundary_edges']:
                if set(edge) <= loop_set:
                    outside.update(
                        int(pm.f2patch[f])
                        for f in pm._edge_faces[tuple(sorted(edge))]
                        if int(pm.f2patch[f]) not in region
                    )
            if len(outside) != 1:
                continue
            feature = dict(
                id=len(features), type='blind', patches=sorted(region),
                wall_patches=sorted(region), bottom_patches=[], shoulder_patches=[],
                transition_patches=[],
                mouths=[dict(vertices=list(map(int, loop)), base_patches=sorted(outside))],
                boundary_loops=topo['loops'], chi=topo['chi'],
                evidence=[
                    f'1 verified polygonal mouth, planar concave disk, chi={topo["chi"]}',
                    'complete planar concave pocket has one exterior support boundary',
                ],
                source_context=context,
            )
            features.append(feature)
            occupied |= region
            for p in region:
                node = pm.graph.nodes[p]
                node['hole_ids'].append(feature['id'])
                node['hole_roles'][feature['id']] = 'wall'
            continue

        if topo['chi'] != 0 or len(topo['loops']) != 2:
            continue

        mouths = []
        valid = True
        for loop in topo['loops']:
            loop_set = set(loop)
            outside = set()
            for edge in topo['boundary_edges']:
                if set(edge) <= loop_set:
                    outside.update(
                        int(pm.f2patch[f])
                        for f in pm._edge_faces[tuple(sorted(edge))]
                        if int(pm.f2patch[f]) not in region
                    )
            base = next(((group, normal) for group, normal in planes
                         if outside and outside <= group), None)
            if base is None:
                valid = False
                break
            group, normal = base
            base_topo = topology(group)
            same_loop = any(set(candidate) == loop_set for candidate in base_topo['loops'])
            if (not base_topo['manifold'] or base_topo['components'] != 1 or
                    not base_topo['closed_boundary'] or len(base_topo['loops']) < 2 or
                    not same_loop):
                valid = False
                break
            mouths.append(dict(vertices=list(map(int, loop)),
                                center=np.mean(pm.v[np.asarray(loop)], axis=0),
                                normal=normal, base_patches=sorted(outside)))
        if not valid or len(mouths) != 2 or mouths[0]['base_patches'] == mouths[1]['base_patches']:
            continue

        axis_delta = mouths[1]['center']-mouths[0]['center']
        axis_length = float(np.linalg.norm(axis_delta))
        if axis_length <= tolerance:
            continue
        axis = axis_delta/axis_length
        if not (mouths[0]['normal'] @ axis < -.98 and mouths[1]['normal'] @ axis > .98):
            continue
        channel_center = .5*(mouths[0]['center']+mouths[1]['center'])
        for p in region:
            ids = np.asarray(pm.patch2f[p])
            normal = _unit(np.sum(pm.f_normal[ids]*pm.f_area[ids, None], axis=0))
            wall_center = np.average(pm.f_center[ids], axis=0, weights=pm.f_area[ids])
            if abs(normal @ axis) > .05 or (channel_center-wall_center) @ normal <= tolerance:
                valid = False
                break
        if not valid:
            continue

        evidence = [f'2 verified polygonal mouths, 0 bottom patches, '
                    f'{len(topo["loops"])} region boundary loops, chi={topo["chi"]}',
                    'planar concave wall cycle with opposite outward exterior mouth planes']
        feature = dict(id=len(features), type='through', patches=sorted(region),
                       wall_patches=sorted(region), bottom_patches=[], shoulder_patches=[],
                       transition_patches=[], mouths=mouths,
                       boundary_loops=topo['loops'], chi=topo['chi'], evidence=evidence,
                       source_context=context)
        features.append(feature)
        occupied |= region
        for p in region:
            node = pm.graph.nodes[p]
            node['hole_ids'].append(feature['id'])
            node['hole_roles'][feature['id']] = 'wall'

    # Faceted countersinks/shoulders can be split into several planar patches.
    # Their internal concave graph is an annulus even though both annulus
    # boundaries meet other surfaces through convex/smooth edges.  Attach such
    # a complete planar annulus to the one certified curved hole on its
    # boundary.  The opposite boundary must be either one exterior support or
    # entirely inward curved walls, which excludes an ordinary open groove.
    for component in nx.connected_components(concave_planes):
        region = set(map(int, component))
        if region & occupied:
            continue
        topo = topology(region)
        if (not topo['manifold'] or topo['components'] != 1 or
                not topo['closed_boundary'] or topo['chi'] != 0 or
                len(topo['loops']) != 2):
            continue
        loop_outside = []
        for loop in topo['loops']:
            loop_set = set(loop)
            outside = set()
            for edge in topo['boundary_edges']:
                if set(edge) <= loop_set:
                    outside.update(
                        int(pm.f2patch[f])
                        for f in pm._edge_faces[tuple(sorted(edge))]
                        if int(pm.f2patch[f]) not in region
                    )
            loop_outside.append(outside)
        matches = []
        for feature in features:
            if feature['type'] not in {'blind', 'through'}:
                continue
            feature_patches = set(feature['patches'])
            for index, outside in enumerate(loop_outside):
                if outside & feature_patches:
                    matches.append((feature, index))
        unique = {(feature['id'], index) for feature, index in matches}
        if len(unique) != 1:
            continue
        feature, feature_loop = matches[0]
        opposite = loop_outside[1-feature_loop]
        if not opposite or not (len(opposite) == 1 or opposite <= walls):
            continue
        feature['patches'] = sorted(set(feature['patches']) | region)
        feature['transition_patches'] = sorted(
            set(feature['transition_patches']) | region
        )
        feature['evidence'].append(
            'complete planar concave annulus attached to one certified hole boundary'
        )
        occupied |= region
        for p in region:
            node = pm.graph.nodes[p]
            node['hole_ids'].append(feature['id'])
            node['hole_roles'][feature['id']] = 'transition'

    for a, b, edge in pm.graph.edges(data=True):
        edge['hole_ids'] = sorted(set(pm.graph.nodes[a]['hole_ids']) | set(pm.graph.nodes[b]['hole_ids']))
    pm.graph.graph['hole_features'] = features
    pm._hole_provenance = _build_hole_provenance(pm, features)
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
        if hasattr(pm, '_hole_face_ids'):
            ids = set().union(*(set(pm._hole_face_ids[f]) for f in owners))
        else:
            ids = set().union(*(set(pm.graph.nodes[int(pm.f2patch[f])].get('hole_ids', [])) for f in owners))
        candidates = ids if candidates is None else candidates & ids
    if not candidates or len(candidates) != 1:
        return unknown
    hid = next(iter(candidates))
    feature = pm.graph.graph['hole_features'][hid]
    return dict(type=feature['type'], hole_id=hid, evidence=list(feature['evidence']))


def is_certified_hole_line(info):
    """Return whether a whole concave chain belongs to a certified hole."""
    return info.get('hole_id') is not None and info.get('type') in {'blind', 'through'}
