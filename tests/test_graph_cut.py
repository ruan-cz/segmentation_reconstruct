import networkx as nx
import pytest

from cutting.graph_cut import graph_min_cut


def test_graph_min_cut_handles_empty_and_rejects_zero_area_graphs():
    assert graph_min_cut(nx.Graph(), [], []) == {}

    graph = nx.Graph()
    graph.add_node(0, area=0.)
    with pytest.raises(ValueError, match='positive-area'):
        graph_min_cut(graph, [0], [])


def test_graph_min_cut_rejects_invalid_capacities():
    graph = nx.Graph()
    graph.add_node(0, area=1.)
    graph.add_node(1, area=1.)
    graph.add_edge(0, 1, convexity=-1.)

    with pytest.raises(ValueError, match='capacities'):
        graph_min_cut(graph, [0], [(0, 1)])
