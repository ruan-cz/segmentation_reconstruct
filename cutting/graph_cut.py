import math
import networkx as nx


def graph_min_cut(G, seeds, convex_edges, 
    alpha=1, beta=0.05):

    if not G:
        return {}
    areas = [float(G.nodes[node]['area']) for node in G]
    if any(not math.isfinite(area) or area < 0 for area in areas):
        raise ValueError('Patch areas must be finite and non-negative')
    max_area = max(areas)
    if max_area == 0:
        raise ValueError('Graph cut requires at least one positive-area patch')

    graph = nx.Graph()
    for node in G.nodes:
        graph.add_node(node)
    for u, v in convex_edges:
        cost = float(G.edges[u, v]['convexity'])
        if not math.isfinite(cost) or cost < 0:
            raise ValueError('Graph-cut capacities must be finite and non-negative')
        graph.add_edge(u, v)

    results = {}

    for seed in seeds:
        dist_map = dict(nx.shortest_path_length(graph, seed))
        force_nodes = {node for node, distance in dist_map.items() if distance <= 1}

        _g = nx.DiGraph()
        source = 's'
        sink = 't'
        _g.add_node(source)
        _g.add_node(sink)
        for node in G.nodes:
            _g.add_node(node)


        for u, v in graph.edges:
            cost = float(G.edges[u, v]['convexity'])
            _g.add_edge(u, v, capacity=cost)
            _g.add_edge(v, u, capacity=cost)
        
        for node in G.nodes:
            Si = max(0, beta - alpha * G.nodes[node]['area'] / max_area)
            Ti = max(0, alpha * G.nodes[node]['area'] / max_area - beta)
            
            
            if node in force_nodes:
                _g.add_edge(source, node, capacity=math.inf)
            else:
                if Si > 0:
                    _g.add_edge(source, node, capacity=Si)
                if Ti > 0:
                    _g.add_edge(node, sink, capacity=Ti)
        
        _, (source_set, _) = nx.minimum_cut(
            _g, source, sink, capacity='capacity'
        )

        raw_source_set = source_set - {source, sink}
        comp_nodes = set()
        if seed in raw_source_set:
            sub_graph = graph.subgraph(raw_source_set)
            for comp in nx.connected_components(sub_graph):
                if seed in comp:
                    comp_nodes = comp
                    break
        else:
            comp_nodes = set()

        results[seed] = comp_nodes

    return results
