"""Face-connected objects, with complete patch ownership and no vertex welding."""
from utils.seg_timing import timed

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def face_components(faces, barriers=()):
    """Connect faces across shared edges; vertex-only contacts stay separate."""
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    if not len(faces):
        return []
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    ordered = edges[order]
    shared = np.flatnonzero(np.all(ordered[1:] == ordered[:-1], axis=1))
    if len(barriers):
        blocked = {tuple(sorted(edge)) for edge in barriers}
        shared = np.asarray([i for i in shared if tuple(ordered[i]) not in blocked], dtype=int)
    first, second = order[shared] // 3, order[shared + 1] // 3
    adjacency = coo_matrix((np.ones(len(first), dtype=np.uint8), (first, second)),
                           shape=(len(faces), len(faces))).tocsr()
    count, labels = connected_components(adjacency, directed=False)
    order = np.argsort(labels, kind='stable')
    return np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1])


@timed('components')
def split_objects(objects):
    """Return every connected component, preserving each object's patch labels."""
    result = []
    for obj in objects:
        faces = np.asarray(obj['f'])
        groups = face_components(faces)
        if len(groups) == 1:
            result.append(obj)
            continue
        entries = obj['patch'].items() if hasattr(obj['patch'], 'items') else enumerate(obj['patch'])
        owners = np.full(len(faces), -1, dtype=int)
        for patch, ids in entries:
            owners[np.asarray(ids, dtype=int)] = patch
        if np.any(owners < 0):
            raise ValueError('Every component face must retain its patch owner')
        for ids in groups:
            used, inverse = np.unique(faces[ids], return_inverse=True)
            patches = defaultdict(list)
            for local, owner in enumerate(owners[ids]):
                patches[int(owner)].append(local)
            component = dict(v=np.asarray(obj['v'])[used].copy(),
                             f=inverse.reshape(-1, 3), patch=list(patches.values()))
            if 'source_faces' in obj:
                component['source_faces'] = np.asarray(obj['source_faces'])[ids].copy()
            result.append(component)
    return result
