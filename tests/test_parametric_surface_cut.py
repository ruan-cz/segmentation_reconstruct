"""Experimental parameter-field cuts and exact fallback behavior."""

import numpy as np
import pytest

pytest.importorskip('openmesh')

from cutting.parametric_surface import ParametricSurfaceCut
from cutting.cut import ConcaveCurveCut
from patch_graph.patch_mesh import PatchMesh
from tests.test_surface_cut import reference_case


@pytest.mark.parametrize('kind', ['Plane', 'Cylinder', 'Sphere'])
def test_parametric_route_separates_without_inserting_vertices(kind):
    v, f, guide, params = reference_case(kind)
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    cutter = ParametricSurfaceCut(pm, verbose=False, allow_fallback=False)

    parts = cutter.cut_from_to([(guide[0], guide[-1], guide)], kind, params)

    assert len(parts) == 2 and not cutter.stats['fallback']
    assert sum(len(part['f']) for part in parts) == len(f)
    assert sum(len(part['v']) for part in parts) <= 2*len(v)
    assert cutter.stats['return_edges'] > 0
    np.testing.assert_array_equal(v, pm.v)
    np.testing.assert_array_equal(f, pm.f)


def test_parametric_route_can_fall_back_to_exact_kernel(monkeypatch):
    v, f, guide, params = reference_case('Plane')
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    expected = [dict(v=v, f=f, patch=[list(range(len(f)))],
                     source_faces=np.arange(len(f)))]

    def fail(*args, **kwargs):
        from cutting.surface import SurfaceCutError
        raise SurfaceCutError('parametric_topology', 'expected')

    class Exact:
        def __init__(self, *args, **kwargs):
            self.stats = {'closed': True}

        def cut_from_to(self, *args, **kwargs):
            return expected

    monkeypatch.setattr(ParametricSurfaceCut, '_cut_fast', fail)
    monkeypatch.setattr('cutting.parametric_surface.SurfaceTracingCut', Exact)
    cutter = ParametricSurfaceCut(pm, verbose=False, allow_fallback=True)

    assert cutter.cut_from_to([(guide[0], guide[-1], guide)], 'Plane', params) is expected
    assert cutter.stats['fallback']
    assert cutter.stats['fallback_reason'] == 'parametric_topology'
    assert cutter.stats['exact_stats'] == {'closed': True}


def test_parametric_backend_skips_exact_multi_guide_special_case():
    cutter = ConcaveCurveCut(
        object(), visualize=False, verbose=False,
        surface_cut_backend='parametric',
    )
    assert cutter._try_special_cases() == (False, [])
    assert 'skipped' in cutter.special_case_stats['joint']
