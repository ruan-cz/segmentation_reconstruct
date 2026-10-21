"""Closed lathed solids with explicit surface truth and independent hole types."""
import numpy as np
import networkx as nx
import pytest

pytest.importorskip('openmesh')
from patch_graph.patch_mesh import PatchMesh, BorderType
from patch_graph.hole_features import annotate_holes, line_hole_info
from cutting.cut import ConcaveCurveCut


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


def test_real_fitting_and_line_display_preserve_selection(monkeypatch,capsys):
    pm=hole('blind',step=True)
    bt=BorderType(pm,visualize=False,verbose=False)
    for _,node in pm.graph.nodes(data=True):
        node['fitted_version']=-1
    bt.get_patch_type(); bt.get_all_borders()
    assert annotate_holes(pm)[0]['type']=='blind'
    selections=[]
    class StopSelection(Exception): pass
    def select(prompt):
        selections.append(prompt)
        raise StopSelection
    cutter=ConcaveCurveCut(pm,visualize=False,visualize_selection=False,verbose=False,input_fn=select)
    with pytest.raises(StopSelection): cutter.aggrete_all_borders()
    output=capsys.readouterr().out
    assert 'Line 0: hole=blind;' in output and 'chi=1' in output
    assert selections==['select line id: ']
    assert all(line['type']=='blind' for line in cutter.line_hole_features)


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
