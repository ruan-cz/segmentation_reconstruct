"""Closed lathed solids with explicit surface truth and independent hole types."""
from pathlib import Path

import numpy as np
import networkx as nx
import pytest

pytest.importorskip('openmesh')
from patch_graph.patch_mesh import PatchMesh, BorderType
from patch_graph.hole_features import (
    annotate_holes, line_hole_info, propagate_hole_provenance,
)
from cutting.cut import ConcaveCurveCut, GraphCut


def rectangular_through_hole():
    """Closed rectangular plate with one rectangular through channel."""
    outer=np.array([[-2.,-2.],[2.,-2.],[2.,2.],[-2.,2.]])
    inner=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    vertices=np.array([[x,y,z] for z in (-1.,1.) for ring in (outer,inner) for x,y in ring])
    ob=np.arange(0,4); ib=np.arange(4,8); ot=np.arange(8,12); it=np.arange(12,16)
    faces=[]; patches={p:[] for p in range(10)}
    def quad(p,a,b,c,d):
        patches[p].extend([len(faces),len(faces)+1]); faces.extend([[a,b,c],[a,c,d]])
    for i in range(4):
        j=(i+1)%4
        quad(0,ot[i],ot[j],it[j],it[i])
        quad(1,ob[i],ib[i],ib[j],ob[j])
        quad(2+i,ob[i],ob[j],ot[j],ot[i])
        quad(6+i,ib[i],it[i],it[j],ib[j])
    return PatchMesh(vertices,np.asarray(faces),patches)


def lathe(profile, sections=32, scale=1.):
    vertices, rings, faces, patches, params = [], [], [], {}, {}
    for radius, z in profile:
        ring=[]
        for theta in (np.arange(sections)*2*np.pi/sections if radius else [0.]):
            ring.append(len(vertices))
            vertices.append([radius*np.cos(theta),radius*np.sin(theta),z])
        rings.append(ring)
    for p,(a,b) in enumerate(zip(profile,profile[1:]+profile[:1])):
        ra,za=a; rb,zb=b
        if ra==rb==0:
            continue
        patches[p]=[]
        for j in range(sections):
            u,w=rings[p][j%len(rings[p])],rings[p][(j+1)%len(rings[p])]
            v,x=rings[(p+1)%len(rings)][j%len(rings[(p+1)%len(rings)])],rings[(p+1)%len(rings)][(j+1)%len(rings[(p+1)%len(rings)])]
            for tri in ([u,v,w],[w,v,x]):
                if len(set(tri))==3:
                    patches[p].append(len(faces)); faces.append(tri)
        if za==zb:
            params[p]=('Plane',np.array([0.,0.,1.,-za*scale]))
        elif ra==rb:
            params[p]=('Cylinder',np.array([0.,0.,0.,0.,0.,1.,ra*scale]))
        else:
            slope=(rb-ra)/(zb-za)
            params[p]=('Cone',np.array([0.,0.,(za-ra/slope)*scale,0.,0.,np.sign(slope),np.arctan(abs(slope))]))
    vertices=np.asarray(vertices)*scale; faces=np.asarray(faces)
    q=vertices[faces]
    if np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()<0:
        faces=faces[:,::-1].copy()
    pm=PatchMesh(vertices,faces,patches)
    for p,(kind,param) in params.items():
        pm.graph.nodes[p].update(type=kind,params=param,fit_rate=1.,fitted_version=0)
    return pm


def hole(kind,step=False,scale=1.):
    profile=[(3,0),(3,3),(1.5 if step else 1,3)]
    if step:
        profile += [(1.5,2),(1,2)]
    if kind=='blind':
        profile += [(1,1),(0,1),(0,0)]
    else:
        profile += [(1,0)]
    return lathe(profile,scale=scale)


@pytest.mark.parametrize('kind',['blind','through'])
@pytest.mark.parametrize('step',[False,True])
@pytest.mark.parametrize('scale',[1.,1e-3])
def test_simple_and_stepped_holes(kind,step,scale):
    pm=hole(kind,step,scale)
    v,f,labels=pm.v.copy(),pm.f.copy(),pm.f2patch.copy()
    graph=pm.graph
    features=annotate_holes(pm)
    assert len(features)==1
    info=features[0]
    assert info['type']==kind
    assert len(info['mouths'])==(1 if kind=='blind' else 2)
    assert len(info['boundary_loops'])==(1 if kind=='blind' else 2)
    assert info['chi']==(1 if kind=='blind' else 0)
    assert bool(info['bottom_patches'])==(kind=='blind')
    assert info['shoulder_patches']==([3] if step else [])
    assert not set(info['shoulder_patches'])&set(info['bottom_patches'])
    assert info['wall_patches']==([2,4] if step else [2])
    np.testing.assert_array_equal(pm.v,v); np.testing.assert_array_equal(pm.f,f)
    np.testing.assert_array_equal(pm.f2patch,labels)
    assert pm.graph is graph
    # The same hole classification applies to a closed line and its open arc.
    loop=info['boundary_loops'][0]
    boundary=[edge for edge in pm._edge_faces if set(edge)<=set(loop)]
    a,b=boundary[0]
    assert line_hole_info(pm,[a,b])['type']==kind
    cycle=nx.cycle_basis(nx.Graph(boundary))[0]
    assert line_hole_info(pm,cycle+[cycle[0]])['type']==kind


def test_complete_hole_provenance_survives_an_open_cut_child():
    pm=hole('blind',step=True)
    feature=annotate_holes(pm)[0]
    hole_faces={fid for patch in feature['patches'] for fid in pm.patch2f[patch]}
    removed=next(fid for fid in range(len(pm.f)) if fid not in hole_faces)
    selected=np.asarray([fid for fid in range(len(pm.f)) if fid!=removed])
    face_map={source:local for local,source in enumerate(selected)}
    patches={patch:[face_map[fid] for fid in ids if fid in face_map]
             for patch,ids in pm.patch2f.items()}
    child=dict(v=pm.v.copy(),f=pm.f[selected].copy(),source_faces=selected)
    provenance=propagate_hole_provenance(pm,child)
    assert provenance is not None

    child_pm=PatchMesh(child['v'],child['f'],patches)
    child_pm._hole_provenance=provenance
    inherited=annotate_holes(child_pm,source_context='cut_part')
    assert len(inherited)==1 and inherited[0]['type']=='blind'
    loop=inherited[0]['boundary_loops'][0]
    boundary=[edge for edge in child_pm._edge_faces if set(edge)<=set(loop)]
    assert line_hole_info(child_pm,list(boundary[0]))['type']=='blind'


def test_cut_hole_surface_is_not_inherited():
    pm=hole('blind',step=True)
    feature=annotate_holes(pm)[0]
    removed=pm.patch2f[feature['wall_patches'][0]][0]
    selected=np.asarray([fid for fid in range(len(pm.f)) if fid!=removed])
    child=dict(v=pm.v.copy(),f=pm.f[selected].copy(),source_faces=selected)
    assert propagate_hole_provenance(pm,child) is None


@pytest.mark.parametrize('damage',['missing_face','reversed_face','inward_mesh','cut_part','unfitted_bottom'])
def test_uncertified_models_and_wall_only_blind_are_unknown(damage):
    pm=hole('blind')
    if damage in ('missing_face','reversed_face','inward_mesh'):
        f=pm.f.copy()
        if damage=='missing_face':
            f=f[:-1]
        elif damage=='reversed_face':
            f[0]=f[0,::-1]
        else:
            f=f[:,::-1].copy()
        nodes={p:dict(node) for p,node in pm.graph.nodes(data=True)}
        pm=PatchMesh(pm.v,f,{p:[fid for fid in ids if fid<len(f)] for p,ids in pm.patch2f.items()})
        for p,node in nodes.items():
            pm.graph.nodes[p].update(type=node['type'],params=node['params'])
    elif damage=='unfitted_bottom':
        pm.graph.nodes[3].update(type='Others',params=np.empty(0))
    annotate_holes(pm,source_context='cut_part' if damage=='cut_part' else 'original')
    owners=next(edge for edge,ids in pm._edge_faces.items()
                if 2 in {int(pm.f2patch[f]) for f in ids})
    assert line_hole_info(pm,owners)['type']=='unknown'
    assert all(feature['type']=='unknown' for feature in pm.graph.graph['hole_features'])
    if damage=='unfitted_bottom':
        # The sidewall still has TWO loops: neither makes the cap a mouth.
        feature=pm.graph.graph['hole_features'][0]
        assert len(feature['boundary_loops'])==2 and len(feature['mouths'])==1


def test_conical_internal_transition_uses_all_adjacency():
    pm=lathe([(3,0),(3,3),(1.5,3),(1,2),(1,0)])
    for _,_,edge in pm.graph.edges(data=True):
        edge['border_type']=3
    info=annotate_holes(pm)[0]
    assert info['type']=='through' and info['wall_patches']==[2,3]
    assert not info['bottom_patches']


def test_exterior_surface_is_not_a_hole():
    pm=lathe([(3,0),(3,3),(0,3),(0,0)])
    assert annotate_holes(pm)==[]
    assert line_hole_info(pm,[0,1])['type']=='unknown'


def test_polygonal_counterbore_certifies_the_exterior_mouth_and_cone_tip():
    from cutting.hierarchical import _prepare_part
    from utils.mesh_utils import read_triangle_mesh

    path = (Path(__file__).resolve().parents[1] / 'example_data' / 'selected' /
            '00023582_9c917172a61b472fb0e6ae3c_trimesh_002.obj')
    v, f = read_triangle_mesh(path)
    controls = dict(visualize=False, verbose=False, visualize_selection=False)
    _, borders = _prepare_part(v, f, None, None, None, controls, print, 83, .95)
    pm = borders.patch_mesh
    feature, = [item for item in annotate_holes(pm) if item['type'] == 'blind'
                and item['shoulder_patches']]
    mouth, = feature['mouths']
    np.testing.assert_allclose(pm.v[mouth['vertices'], 2], v[:, 2].max(), atol=1e-5)
    assert len(feature['bottom_patches']) == 1
    assert sum(pm.graph.nodes[p]['type'] == 'Plane' for p in feature['wall_patches']) == 6
    for p, q, edge in pm.graph.edges(data=True):
        if edge['border_type'] == 1 and {p, q} <= set(feature['patches']):
            assert all(line_hole_info(pm, border)['hole_id'] == feature['id']
                       for border in edge['border_v'])


def test_00025728_certifies_and_keeps_the_four_faceted_conical_bottoms():
    from cutting.hierarchical import _prepare_part
    from utils.mesh_utils import read_triangle_mesh

    path = (Path(__file__).resolve().parents[1] / 'example_data' / 'selected' /
            '00025728_6fe81cf35e2740b3bbde9aa6_trimesh_038.obj')
    v, f = read_triangle_mesh(path)
    controls = dict(visualize=False, verbose=False, visualize_selection=False)
    _, borders = _prepare_part(v, f, None, None, None, controls, print, 83, .95)
    pm = borders.patch_mesh
    features = annotate_holes(pm)
    assert len(features) == 4
    for feature in features:
        assert feature['type'] == 'blind' and feature['chi'] == 1
        assert len(feature['mouths']) == 1
        assert sorted(pm.graph.nodes[p]['type'] for p in feature['bottom_patches']) == [
            'Cone', 'Cone', 'Plane',
        ]
    success, children = borders.cut_by_concave_border()
    assert success and len(children) < 17
    owners = np.empty(len(f), dtype=int)
    for child_id, child in enumerate(children):
        owners[child['source_faces']] = child_id
    for feature in features:
        faces = [fid for p in feature['patches'] for fid in pm.patch2f[p]]
        assert len(set(owners[faces])) == 1


def test_conical_actual_bottom_is_not_a_second_mouth():
    pm=lathe([(3,0),(3,3),(1,3),(1,1.5),(0,1),(0,0)])
    feature=annotate_holes(pm)[0]
    assert feature['type']=='blind' and feature['bottom_patches']==[3]
    assert feature['wall_patches']==[2] and len(feature['mouths'])==1


def test_toroidal_bottom_blend_is_included_across_smooth_edges():
    theta=np.linspace(0,-np.pi/2,7)
    profile=[(3,0),(3,3),(1,3),(1,1.25)]
    profile += [(.75+.25*np.cos(t),1.25+.25*np.sin(t)) for t in theta[1:]]
    profile += [(0,1),(0,0)]
    old=lathe(profile)
    arc_ids=list(range(3,9))
    partition={p:ids for p,ids in old.patch2f.items() if p not in arc_ids}
    partition[3]=[f for p in arc_ids for f in old.patch2f[p]]
    pm=PatchMesh(old.v,old.f,partition)
    for p in partition:
        node=old.graph.nodes[p]
        pm.graph.nodes[p].update(type=node['type'],params=node['params'])
    pm.graph.nodes[3].update(type='Torus',params=np.array([0.,0.,1.25,0.,0.,1.,.75,.25]))
    for _,_,edge in pm.graph.edges(data=True): edge['border_type']=3
    feature=annotate_holes(pm)[0]
    assert feature['type']=='blind' and feature['transition_patches']==[3]
    assert feature['bottom_patches']==[9]


def test_real_fitting_excludes_certified_hole_line_before_selection(monkeypatch,capsys):
    pm=hole('blind',step=True)
    bt=BorderType(pm,visualize=False,verbose=False)
    for _,node in pm.graph.nodes(data=True):
        node['fitted_version']=-1
    bt.get_patch_type(); bt.get_all_borders()
    assert annotate_holes(pm)[0]['type']=='blind'
    selections=[]
    def select(prompt):
        selections.append(prompt)
        pytest.fail('A certified hole line must not be offered for cutting')
    cutter=ConcaveCurveCut(pm,visualize=False,visualize_selection=False,verbose=False,input_fn=select)
    assert cutter.aggrete_all_borders() == (False, [])
    output=capsys.readouterr().out
    assert output == ''
    assert selections==[]
    assert all(line['type']=='blind' for line in cutter.line_hole_features)
    assert cutter.excluded_hole_lines == list(range(len(cutter.line_hole_features)))


def test_graph_cut_keeps_certified_hole_border_connected(monkeypatch):
    pm=hole('blind',step=True)
    bt=BorderType(pm,visualize=False,verbose=False)
    for _,node in pm.graph.nodes(data=True):
        node['fitted_version']=-1
    bt.get_patch_type(); bt.get_all_borders()
    assert annotate_holes(pm)[0]['type']=='blind'
    monkeypatch.setattr('cutting.cut.split_objects',lambda objects: objects)
    success,objects=GraphCut(pm).result(viz=False)
    assert not success and len(objects)==1


def test_hole_only_concavity_allows_terminal_refinement(monkeypatch):
    from cutting import hierarchical

    pm = hole('blind', step=True)
    borders = BorderType(pm, visualize=False, verbose=False, visualize_selection=False)
    borders.get_all_borders()
    pm.graph.nodes[0]['type'] = 'Others'
    refined = []
    monkeypatch.setattr(borders, 'refine_unfitted_patches', lambda **_: refined.append(True))
    monkeypatch.setattr(hierarchical, '_prepare_part',
                        lambda *_: (dict(v=pm.v, f=pm.f, patch=pm.patch2f), borders))
    result = hierarchical.mesh_segment(pm.v, pm.f, visualize=False, verbose=False,
                                       input_fn=lambda prompt: pytest.fail(prompt))
    assert len(result) == 1
    assert refined == [True]


def test_planar_rectangular_through_hole_is_certified_before_line_selection():
    pm=rectangular_through_hole()
    bt=BorderType(pm,visualize=False,verbose=False)
    bt.get_patch_type(); bt.get_all_borders()
    features=annotate_holes(pm)
    through=[feature for feature in features if feature['type']=='through']
    assert len(through)==1
    assert through[0]['wall_patches']==[6,7,8,9]
    assert len(through[0]['mouths'])==2 and through[0]['chi']==0
    for a,b,edge in pm.graph.edges(data=True):
        if a in {6,7,8,9} and b in {6,7,8,9}:
            assert edge['border_type']==1
            assert line_hole_info(pm,edge['border_v'][0])['type']=='through'


def test_child_provenance_remains_unknown_even_when_child_is_closed(monkeypatch):
    from cutting import hierarchical
    states=[]
    def prepare(*args):
        pm=hole('blind')
        bt=BorderType(pm,visualize=False,verbose=False)
        bt.get_all_borders()
        if states:
            nx.set_edge_attributes(pm.graph,3,'border_type')
        else:
            bt.cut_by_concave_border=lambda: (True,[dict(v=pm.v,f=pm.f,patch=pm.patch2f)])
        states.append(pm)
        return dict(v=pm.v,f=pm.f,patch=pm.patch2f),bt
    monkeypatch.setattr(hierarchical,'_prepare_part',prepare)
    pm=hole('blind')
    result=hierarchical.mesh_segment(pm.v,pm.f,visualize=False,verbose=False,
                                    visualize_selection=False,input_fn=lambda _: 'y')
    assert len(result)==1 and len(states)==2
    assert states[0].graph.graph['hole_features'][0]['type']=='blind'
    assert states[1].graph.graph['hole_context']=='cut_part'
    assert states[1].graph.graph['hole_features']==[]
    assert 'artificial cuts' in states[1].graph.graph['hole_unknown_reason']


def test_complete_child_provenance_is_restored_by_hierarchy(monkeypatch):
    from cutting import hierarchical
    states=[]
    def prepare(*args):
        pm=hole('blind')
        bt=BorderType(pm,visualize=False,verbose=False)
        bt.get_all_borders()
        if states:
            nx.set_edge_attributes(pm.graph,3,'border_type')
        else:
            bt.cut_by_concave_border=lambda: (True,[dict(
                v=pm.v,f=pm.f,patch=pm.patch2f,
                source_faces=np.arange(len(pm.f)),
            )])
        states.append(pm)
        return dict(v=pm.v,f=pm.f,patch=pm.patch2f),bt
    monkeypatch.setattr(hierarchical,'_prepare_part',prepare)
    pm=hole('blind')
    result=hierarchical.mesh_segment(pm.v,pm.f,visualize=False,verbose=False,
                                    visualize_selection=False,input_fn=lambda _: 'y')
    assert len(result)==1 and len(states)==2
    assert states[1].graph.graph['hole_context']=='cut_part'
    assert states[1].graph.graph['hole_unknown_reason'] is None
    assert states[1].graph.graph['hole_features'][0]['type']=='blind'
