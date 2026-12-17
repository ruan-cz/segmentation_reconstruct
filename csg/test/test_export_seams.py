"""Regressions for fitted planar contacts and collapsed profile seams."""
from copy import deepcopy

import numpy as np
import pytest

from csg.csg_core.edge_features import closed_profile_segments
from csg.csg_core.openscad import csg_to_openscad
from csg.csg_core.seams import overlap_planar_contacts


def cylinder(lo, hi, radius=1):
    return {"op": "CYLINDER", "parameters": {
        "axis": [0, 0, 1], "axis_point": [0, 0, 0], "radius": radius, "extent": [lo, hi],
    }}


def test_joined_caps_preserve_outer_shoulder_and_input():
    node = {"op": "UNION", "children": [cylinder(0, 1), cylinder(1+1e-9, 2, 0.5)]}
    before = deepcopy(node)
    wide, narrow = overlap_planar_contacts(node, 2e-5)["children"]
    assert wide == before["children"][0]
    assert narrow["parameters"]["extent"][0] < 1
    assert narrow["parameters"]["extent"][1] == 2
    assert node == before
    assert csg_to_openscad(node, seam_overlap=2e-5) != csg_to_openscad(node)


def test_only_open_end_of_blind_bore_is_extended():
    node = {"op": "DIFFERENCE", "children": [cylinder(0, 1), cylinder(0.3, 1, 0.25)]}
    body, tool = overlap_planar_contacts(node, 2e-5)["children"]
    assert body == node["children"][0]
    lo, hi = tool["parameters"]["extent"]
    assert lo == 0.3 and hi > 1


def test_keep_real_gap_and_reject_excessive_overlap():
    node = {"op": "UNION", "children": [cylinder(0, 1), cylinder(1.01, 2)]}
    assert overlap_planar_contacts(node, 2e-5) == node
    with pytest.raises(ValueError):
        overlap_planar_contacts(node, 0.01)


def test_close_narrow_spur_without_changing_real_corner():
    points = [[-1, 0], [0, 1e-7], [1, 0], [1, 1], [0, 1], [0, 0]]
    edges = [[a, b] for a, b in zip(points, points[1:] + points[:1])]
    closed = closed_profile_segments(edges)
    assert len(closed) == 4
    assert all(np.array_equal(a[-1], b[0]) for a, b in zip(closed, closed[1:] + closed[:1]))
    points[1][1] = 0.1
    assert closed_profile_segments(edges) == edges


def test_recess_tool_does_not_cut_the_central_post():
    from types import SimpleNamespace

    from csg.csg_core.shared_patches import _recessed_boss
    from csg.csg_core.validation import csg_contains

    ball = {"op": "SPHERE", "parameters": {"center": [0, 0, 0], "radius": 2}}
    cutter = {"op": "SPHERE", "parameters": {
        "center": [0, 0, 1.7], "radius": 1, "clip_bounds": [[-1, -1, 1.5], [1, 1, 1.9]],
    }}
    node = {"op": "DIFFERENCE", "children": [
        {"op": "UNION", "children": [ball, cylinder(1.5, 2.1, 0.5)]},
        {"op": "UNION", "children": [cutter]},
    ]}
    theta = np.arange(24) * np.pi / 12
    rings = [np.column_stack((r*np.cos(theta), r*np.sin(theta), np.full(24, h)))
             for r, h in [(0.5, 1.5), (0.5, 2.1), (1, 1.5), (1, np.sqrt(3))]]
    mesh = SimpleNamespace(vertices=np.vstack(rings), extents=np.array([4, 4, 4.1]))
    fixed = _recessed_boss(node, mesh)
    probes = np.array([[0, 0, 1.7], [0.75, 0, 1.7], [0.75, 0, 1.4]])
    assert csg_contains(fixed, probes).tolist() == [True, False, True]
    mesh.vertices = np.vstack(rings[:-1])
    assert _recessed_boss(node, mesh) is None
