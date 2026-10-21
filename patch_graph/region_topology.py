"""Combinatorial certificates for a face region; no geometric hole inference."""
from collections import defaultdict

import networkx as nx
import numpy as np


def region_topology(faces, ids):
    ids = np.asarray(list(ids), dtype=int)
    edges = defaultdict(list)
    vertex_links = defaultdict(list)
    for fid in ids:
        tri = faces[fid]
        for i, vertex in enumerate(tri):
            vertex_links[int(vertex)].append((int(tri[(i+1)%3]), int(tri[(i+2)%3])))
        for a, b in zip(tri, (tri[1], tri[2], tri[0])):
            edges[tuple(sorted((int(a), int(b))))].append(int(fid))
    graph = nx.Graph()
    graph.add_nodes_from(map(int, ids))
    for owners in edges.values():
        if len(owners) == 2:
            graph.add_edge(*owners)
    boundary = nx.Graph()
    boundary.add_edges_from(e for e, owners in edges.items() if len(owners) == 1)
    manifold = all(len(owners) <= 2 for owners in edges.values())
    # Edge incidence alone misses two fans meeting at a pinched vertex.
    for links in vertex_links.values():
        adjacency = defaultdict(set)
        for a, b in links:
            adjacency[a].add(b)
            adjacency[b].add(a)
        seen, pending = set(), [next(iter(adjacency))]
        while pending:
            vertex = pending.pop()
            if vertex not in seen:
                seen.add(vertex)
                pending.extend(adjacency[vertex]-seen)
        degrees = [len(neighbors) for neighbors in adjacency.values()]
        if (len(seen) != len(adjacency) or max(degrees) > 2 or
                sum(degree == 1 for degree in degrees) not in (0, 2)):
            manifold = False
            break
    closed = all(degree == 2 for _, degree in boundary.degree)
    loops = [sorted(c) for c in nx.connected_components(boundary)] if closed else []
    return dict(chi=int(len(np.unique(faces[ids])) - len(edges) + len(ids)),
                components=nx.number_connected_components(graph), manifold=manifold,
                closed_boundary=closed, loops=loops,
                boundary_edges=[tuple(e) for e in boundary.edges])


def signature(faces, ids):
    info = region_topology(faces, ids)
    return (info['chi'], info['components'], info['manifold'],
            info['closed_boundary'], len(info['loops']))
