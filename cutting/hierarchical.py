import meshplot as mp
import numpy as np

from patch_graph.patch_mesh import BorderType, InitPatchMesh, PatchMesh
from patch_graph.hole_features import annotate_holes, propagate_hole_provenance
from cutting.surface import SurfaceCutError
from cutting.components import split_objects
from utils.seg_timing import timed, timed_pipeline, stage
from patch_segment.surface_fitting import TERMINAL_FIT_THRESHOLD

@timed_pipeline
def mesh_segment(v, f, patch2f=None, init_patch_file=None, init_region_file=None,
                 *, visualize=True, verbose=True, visualize_selection=True, input_fn=None,
                 visualize_vsa=None, vsa_max_proxies=50, vsa_max_iters=50,
                 cut_mode='auto', timing_stats=None, pre_split_angle_degrees=82.5,
                 primitive_fit_threshold=.9,
                 terminal_fit_threshold=TERMINAL_FIT_THRESHOLD):
    """Cut each part while concave patch borders remain and a cut can succeed.

    Candidate selection is separate from automatic plots. ``input_fn`` may
    replay recorded answers; by default the same prompts use builtins.input.
    There is no per-part confirmation or fixed cut/depth budget.
    VSA and its postprocessing only refine Others patches in parts with no
    concave borders. Failed cuts retain the part without terminal refinement.
    The default open-guide entry tries special cases before manual tracing.
    """
    log = print if verbose else lambda *args, **kwargs: None
    if vsa_max_proxies < 1 or vsa_max_iters < 1:
        raise ValueError('VSA limits must be positive')
    if cut_mode not in {'auto', 'tracing', 'joint'}:
        raise ValueError("cut_mode must be 'auto', 'tracing' or 'joint'")
    if not 0 < pre_split_angle_degrees < 90:
        raise ValueError('pre_split_angle_degrees must lie between 0 and 90')
    if not 0 < primitive_fit_threshold < 1:
        raise ValueError('primitive_fit_threshold must lie between 0 and 1')
    if not 0 < terminal_fit_threshold < 1:
        raise ValueError('terminal_fit_threshold must lie between 0 and 1')
    visualize_vsa = visualize if visualize_vsa is None else visualize_vsa
    read_input = input if input_fn is None else input_fn
    controls = dict(visualize=visualize, verbose=verbose,
                    visualize_selection=visualize_selection, input_fn=read_input)
    objects = []

    @timed('part.finish')
    def finish_part(part, border_type, hole_context, *, allow_refinement=False):
        # A failed cut with concavity is not a terminal surface-recognition case.
        if allow_refinement and any(
            node.get('type') == 'Others'
            for _, node in border_type.patch_mesh.graph.nodes(data=True)
        ):
            refinement_controls = dict(
                visualize=visualize_vsa, max_proxies=vsa_max_proxies,
                max_iters=vsa_max_iters,
            )
            if terminal_fit_threshold != TERMINAL_FIT_THRESHOLD:
                refinement_controls['fit_threshold'] = terminal_fit_threshold
            changed = border_type.refine_unfitted_patches(**refinement_controls)
            if changed:
                border_type.get_all_borders()
                part['patch'] = border_type.patch_mesh.patch2f
                from patch_segment.boundary_optimization import merge_jagged_g1_components
                boundary_stats = merge_jagged_g1_components(
                    border_type, fit_threshold=terminal_fit_threshold
                )
                if boundary_stats['merged_components']:
                    part['patch'] = border_type.patch_mesh.patch2f
                    log(f"Boundary regularization: {boundary_stats}")
        annotate_holes(border_type.patch_mesh, source_context=hole_context)
        objects.append(part)

    # Explicit depth-first worklist avoids imposing Python's recursion limit.
    pending = [(v, f, patch2f, init_patch_file, init_region_file, 'original', None)]
    while pending:
        v, f, patch2f, init_patch_file, init_region_file, hole_context, hole_provenance = pending.pop()

        part, border_type = _prepare_part(
            v, f, patch2f, init_patch_file, init_region_file, controls, log,
            pre_split_angle_degrees, primitive_fit_threshold
        )
        if hole_provenance is not None:
            border_type.patch_mesh._hole_provenance = hole_provenance
        concave_edges = [
            (first, second)
            for first, second, edge in border_type.patch_mesh.graph.edges(data=True)
            if edge["border_type"] == 1
        ]
        if not concave_edges:
            log("No concave edges; finished cutting this part.")
            finish_part(part, border_type, hole_context, allow_refinement=True)
            continue

        # Certify on the complete original solid before either cutting method.
        # Cut children only inherit completely retained certified original holes.
        annotate_holes(border_type.patch_mesh, source_context=hole_context)
        log(f"Concave patch borders: {len(concave_edges)}")

        circle_cut, curve_cut, children = False, False, []
        # A joint family must be cut before graph cuts can scatter its supports
        # over different children. Ordinary tracing keeps its original order.
        if cut_mode == 'joint':
            from cutting.joint import JointSurfaceCut
            cutter = JointSurfaceCut(border_type.patch_mesh, verbose=verbose)
            curve_cut, children = cutter.cut()
            if not curve_cut:
                log(f"[JOINT-CUT] no valid joint circle; {cutter.stats}")
        if not curve_cut:
            circle_cut, children = border_type.cut_by_concave_border()
        if not circle_cut and not curve_cut and cut_mode in {'auto', 'tracing'}:
            try:
                if cut_mode == 'tracing':
                    curve_cut, children = border_type.cut_by_concave_curve(try_special_cases=False)
                else:
                    curve_cut, children = border_type.cut_by_concave_curve()
            except SurfaceCutError as error:
                if error.reason not in {'no_return_path', 'nonseparating_circle',
                                        'path_budget_exhausted'}:
                    raise
                log(f"Surface cut could not close/separate this part: {error}")
                curve_cut, children = False, []
        if not circle_cut and not curve_cut:
            log("Cutting failed with concave edges remaining; preserving this part.")
            finish_part(part, border_type, hole_context)
            continue

        if not children:
            raise ValueError("Cutting reported success but produced no parts")
        children = split_objects(children)
        for child in children:
            child['hole_provenance'] = propagate_hole_provenance(
                border_type.patch_mesh, child
            )
        ordered = children if circle_cut else reversed(children)
        # Each cut part starts again from geometric feature regions, rather
        # than inheriting a previous VSA partition.
        pending.extend((child["v"], child["f"], None, None, None, 'cut_part',
                        child.get('hole_provenance'))
                       for child in ordered)
    return split_objects(objects)


@timed('prepare')
def _prepare_part(v, f, patch2f, init_patch_file, init_region_file, controls, log,
                  pre_split_angle_degrees=82.5, primitive_fit_threshold=.9):
    """Coarse feature regions -> five-surface fitting -> adjacent fitting merge."""
    visualize, verbose = controls["visualize"], controls["verbose"]
    # Hole filling remains disabled.
    if visualize:
        with stage('visualize.part'):
            mp.plot(v, f, np.ones(3), shading={"wireframe": False})

    with stage('mesh.patch'):
        if patch2f is None and init_patch_file is not None:
            patch_mesh = InitPatchMesh(v, f, init_patch_file, init_region_file)
        else:
            if patch2f is None:
                from patch_segment.core import pre_split
                patch2f, _, _ = pre_split(
                    v, f, use_vsa=False, visualize=False, verbose=verbose,
                    feature_angle_degrees=pre_split_angle_degrees,
                    primitive_fit_threshold=primitive_fit_threshold,
                )
            patch_mesh = PatchMesh(v, f, patch2f)

    fitting_control = ({'fit_threshold': primitive_fit_threshold}
                       if primitive_fit_threshold != .9 else {})
    with stage('fit.setup'):
        border_type = BorderType(patch_mesh, **controls, **fitting_control)
    border_type.get_patch_type()
    border_type.get_all_borders()
    border_type.combine_patches_by_fitting(visualize=False)
    border_type.get_all_borders()
    patch2f = border_type.patch_mesh.patch2f
    if patch2f is None:
        patch2f = []
    return {"v": v, "f": f, "patch": patch2f}, border_type
