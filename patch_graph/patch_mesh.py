from utils.seg_timing import timed
import copy
import heapq
from collections import defaultdict

import meshplot as mp
import networkx as nx
import numpy as np
import openmesh as om

from cutting.cut import ConcaveCurveCut, GraphCut
from cutting.graph_cut import graph_min_cut
from patch_graph.hole_features import _ring
from patch_graph.region_topology import region_topology
from patch_segment.surface_fitting import SurfaceFitter, TERMINAL_FIT_THRESHOLD
from primitive_fitting.fitting import PrimitiveFitting
from utils.mesh_utils import (
    colors, connect_edge_to_line, detect_circle_in_edge,
    face_pair_convexity, get_submesh,
)


class InitPatchMesh:
    '''
        INPUT
            - v, f, patch_cluster_file
        OUTPUT
            - mesh attributes: f normal, area, center
            - patch topology: patch2v, patch2f, f2patch
    '''
    def __init__(self, v, f, patch_cluster_file=None, init_region_file=None):
        self.v = v
        self.f = f
        self.patch2f = self.read_cluster(patch_cluster_file)
        
        self.initialize()
        self.construct_graph()
    
    
    '''
        COMPUTE
        - v num, f num
        - f normal, f center, f area
        # - vv_idx, vf_idx
        - patch_num, patch2v: {[]}, patch2f: {[]}, f2patch: []
    '''
    @timed('mesh.initialize')
    def initialize(self):
        self._primitive_fitter = PrimitiveFitting(self.v, self.f)
        self.v, self.f = self._primitive_fitter.v, self._primitive_fitter.f
        self.v_num, self.f_num = len(self.v), len(self.f)
        self.f_normal = self._primitive_fitter.f_normal
        self.f_center = self._primitive_fitter.f_center
        self.f_area = self._primitive_fitter.f_area
        self._om_mesh = None
        self._edge_faces = defaultdict(list)
        self._vertex_faces = defaultdict(list)
        self._vertex_neighbors = defaultdict(set)
        for face_id, triangle in enumerate(self.f):
            for vertex in triangle:
                self._vertex_faces[int(vertex)].append(face_id)
            for i in range(3):
                u, v = int(triangle[i]), int(triangle[(i+1) % 3])
                self._edge_faces[tuple(sorted((u, v)))].append(face_id)
                self._vertex_neighbors[u].add(v)
                self._vertex_neighbors[v].add(u)
        self.set_partition(self.patch2f)

    @property
    def om_mesh(self):
        if self._om_mesh is None:
            self._om_mesh = om.TriMesh(self.v, self.f)
        return self._om_mesh

    @timed('mesh.partition')
    def set_partition(self, patches):
        """Replace a complete partition; reject overlaps and stale face IDs."""
        entries = patches.items() if hasattr(patches, 'items') else enumerate(patches)
        patch2f, patch2v, vertex_sets = {}, {}, {}
        f2patch = np.full(self.f_num, -1, dtype=int)
        v2patch = defaultdict(list)
        for patch_id, face_ids in entries:
            if not isinstance(patch_id, (int, np.integer)) or patch_id < 0:
                raise ValueError('patch IDs must be non-negative integers')
            ids = np.asarray(face_ids)
            if not ids.size:
                continue
            if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
                raise ValueError('patch faces must be an integer vector')
            if ids.min() < 0 or ids.max() >= self.f_num:
                raise ValueError('patch face index out of range')
            if len(np.unique(ids)) != len(ids) or np.any(f2patch[ids] != -1):
                raise ValueError('each face must belong to exactly one patch')
            ids = np.sort(ids).tolist()
            vertices = np.unique(self.f[ids]).tolist()
            patch2f[patch_id], patch2v[patch_id] = ids, vertices
            vertex_sets[patch_id] = set(vertices)
            f2patch[ids] = patch_id
            for vertex in vertices:
                v2patch[vertex].append(patch_id)
        if np.any(f2patch < 0):
            raise ValueError('some mesh faces have no patch')
        self.patch2f, self.patch2v, self._vertex_sets = patch2f, patch2v, vertex_sets
        self.f2patch, self.v2patch = f2patch, v2patch
        self.patch_num = len(patch2f)
        self.partition_generation = getattr(self, 'partition_generation', -1) + 1

    def construct_adjacency(self):
        # Index shared mesh edges once, instead of intersecting all patch pairs.
        interfaces = defaultdict(list)
        for edge, faces in self._edge_faces.items():
            surface_faces = [face for face in faces if self.f_area[face] > 0]
            patches = sorted(set(self.f2patch[surface_faces]))
            for i, first in enumerate(patches):
                for second in patches[i+1:]:
                    interfaces[first, second].append(edge)
        self.p_p_adj = list(interfaces)
        return interfaces

    @timed('mesh.graph')
    def construct_graph(self):
        interfaces = self.construct_adjacency()
        graph = getattr(self, 'graph', nx.Graph())
        graph.clear()
        for patch_id, faces in self.patch2f.items():
            graph.add_node(patch_id, f=faces, v=self.patch2v[patch_id], version=0)
        for (first, second), edges in interfaces.items():
            graph.add_edge(first, second, mesh_edges=edges, dirty=True)
        self.graph = graph

    def read_region_cluster(self, region_file):
        file = open(region_file, 'r')
        lines = file.readlines()
        region2p = {}
        for i in range(len(lines)):
            region2p[i] = lines[i].split(' ')[:-1]
            region2p[i] = [int(pid) for pid in region2p[i]]
        return region2p
    

    def read_cluster(self, patch_cluster_file):
        file = open(patch_cluster_file, 'r')
        lines = file.readlines()
        cluster = {}
        for i in range(len(lines)):
            cluster[i] = []
            for j in lines[i].split():
                cluster[i].append(int(j))
        return cluster

class PatchMesh(InitPatchMesh):
    def __init__(self, v, f, patch2f):
        self.v = v
        self.f = f
        self.patch2f = patch2f
        
        self.initialize()
        self.construct_graph()

class BorderType:
    '''
        INPUT
            - patch mesh with:
                - patch<->f, patch<->v
                - connectivity of patches
                - connectivity of mesh
    '''
    def __init__(self, patch_mesh, *, visualize=True, verbose=True,
                 visualize_selection=True, input_fn=None, fit_threshold=.9,
                 surface_cut_backend='mesh', parametric_fallback=True):
        self.patch_mesh = patch_mesh
        self.visualize = visualize
        self.verbose = verbose
        self.visualize_selection = visualize_selection
        self.input_fn = input_fn
        if surface_cut_backend not in {'mesh', 'parametric'}:
            raise ValueError("surface_cut_backend must be 'mesh' or 'parametric'")
        self.surface_cut_backend = surface_cut_backend
        self.parametric_fallback = bool(parametric_fallback)
        if not 0 < fit_threshold < 1:
            raise ValueError('fit_threshold must lie between 0 and 1')
        self.fit_threshold = fit_threshold
        
        
    
    '''
        fit vertices into to line, by eigen vector of max eigen value
        INPUT
            - indices of vertices
        OUTPUT
            - direction, center
    '''
    def get_line_fitting(self, v_idx):
        v = self.patch_mesh.v[v_idx]
        centroid = np.mean(v, axis=0)
        v_centered = v - centroid
        cov = np.cov(v_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        line_direction = eigenvectors[:, np.argmax(eigenvalues)]
        line_direction /= np.linalg.norm(line_direction)
        return line_direction, centroid


    '''
        get neighbor vertices of vertices in patch
        INPUT
            - indices of vertices, patch id
            - patch2v
            - vv neighbor
        OUTPUT
            - indices of vertices
    '''
    def get_neighbor_v(self, v_border, patch_id):
        border = set(v_border)
        neighbors = set().union(*(self.patch_mesh._vertex_neighbors[int(v)] for v in border))
        return np.array(sorted((neighbors & self.patch_mesh._vertex_sets[patch_id]) - border), dtype=int)

    def get_neighbor_f(self, v_border, patch_id):
        faces = set().union(*(self.patch_mesh._vertex_faces[int(v)] for v in v_border))
        return np.array(sorted(f for f in faces if self.patch_mesh.f2patch[f] == patch_id), dtype=int)

    ''' 
        project vertices into plane
        INPUT
            - plane's normal, center
            - indices of vertices
        OUTPUT
            - projected vertices
    '''
    def projected_v(self, normal, center, v_id):
        v = self.patch_mesh.v[v_id]
        
        line_proj = np.dot(v - center, normal) / np.dot(normal, normal)
        line_proj = line_proj[:, np.newaxis]
        v_proj = v - line_proj * normal
        return v_proj
    
    
    ''' 
        project vector into plane
        INPUT
            - plane's normal
            - vector
        OUTPUT
            - projected vector
    '''
    def projected_vec(self, normal, vec):
        line_proj = np.dot(vec, normal) / np.dot(normal, normal)
        line_proj = line_proj[:, np.newaxis]
        vec_proj = vec - line_proj * normal
        return vec_proj
    

    '''
        get types of all borders
        NEED
            - v, f, type of all patches
            - connectivities of patches
        COMPUTE
            - edge_type: border type of each edge
    '''
    @timed('borders')
    def get_all_borders(self, visualize=False):
        for first, second, edge in self.patch_mesh.graph.edges(data=True):
            if not edge.get('dirty', True):
                continue
            kind, convexity = self.get_border_type(first, second)
            edge.update(border_type=int(kind), convexity=float(convexity),
                        border_v=self.get_patch_border_v(first, second), dirty=False)

    '''
        get border type between two neighbor patches
        INPUT:
            - patch id p1, p2
            - patch<->f, patch->v
            - type of patch
            - vf, vv neighbor
        OUTPUT:
            - border type of p1 and p2
                1: concave
                2: convex
                3: flat
    '''
    def get_border_type(self, p1, p2, G=None):
        if G is not None and G is not self.patch_mesh.graph:
            raise ValueError('Synchronize the supplied graph before classifying borders')

        interface_edges = self._interface_edges(p1, p2)
        edge_weights = defaultdict(float)
        for edge in interface_edges:
            faces = self.patch_mesh._edge_faces[edge]
            kind = (face_pair_convexity(self.patch_mesh.f_center, self.patch_mesh.f_normal, *faces)
                    if len(faces) == 2 else 3)
            edge_weights[kind] += np.linalg.norm(
                self.patch_mesh.v[edge[1]] - self.patch_mesh.v[edge[0]]
            )
        if edge_weights:
            greatest = max(edge_weights.values())
            winners = [kind for kind, weight in edge_weights.items()
                       if np.isclose(weight, greatest)]
            edge_type = winners[0] if len(winners) == 1 else 3
        else:
            edge_type = 3

        def get_single_border_strength(_tmp_border):
            
            # fitted line of border
            line_direction, line_center = self.get_line_fitting(_tmp_border)

            # neighbor v & f
            n_v_1, n_v_2 = self.get_neighbor_v(_tmp_border, p1), self.get_neighbor_v(_tmp_border, p2)
            n_f_1, n_f_2 = self.get_neighbor_f(_tmp_border, p1), self.get_neighbor_f(_tmp_border, p2)
            n_f_n_1, n_f_n_2 = self.patch_mesh.f_normal[n_f_1], self.patch_mesh.f_normal[n_f_2]

            # projected center of n_v in p1, p2
            def center(vertices, faces):
                points = (self.patch_mesh.v[vertices] if len(vertices)
                          else self.patch_mesh.f_center[faces])
                if not len(points):
                    return None
                offset = points - line_center
                return np.mean(points - np.outer(offset @ line_direction, line_direction), axis=0)
            c1, c2 = center(n_v_1, n_f_1), center(n_v_2, n_f_2)
            if c1 is None or c2 is None or np.linalg.norm(c2-c1) <= np.finfo(float).tiny:
                return 0.0
            
            # area-weighted projected normal of n_f in p1, p2
            n1 = self.projected_vec(line_direction, n_f_n_1)
            n1 *= self.patch_mesh.f_area[n_f_1][:, np.newaxis]
            n1 = np.sum(n1, axis=0)
            if np.linalg.norm(n1) <= np.finfo(float).tiny:
                return 0.0
            n1 /= np.linalg.norm(n1)
            n2 = self.projected_vec(line_direction, n_f_n_2)
            n2 *= self.patch_mesh.f_area[n_f_2][:, np.newaxis]
            n2 = np.sum(n2, axis=0)
            if np.linalg.norm(n2) <= np.finfo(float).tiny:
                return 0.0
            n2 /= np.linalg.norm(n2)
            
            
            # metric
            direction = (c2 - c1) / np.linalg.norm(c2 - c1)
            return abs(0.5 * (np.dot(n1, direction) - np.dot(n2, direction)))

        v_border = self.get_patch_border_v(p1, p2)

        all_convexity = []
        for _tmp in v_border:
            # length of border
            length = np.linalg.norm(self.patch_mesh.v[_tmp[-1]] - self.patch_mesh.v[_tmp[0]])
            all_convexity.append(get_single_border_strength(_tmp) * length)

        return edge_type, np.sum(all_convexity)


    def show_all_borders(self):
        from utils.vtk_render import render_mesh_vtk

        # get all edges
        edges_v_id = []
        edges_color = []
        G = self.patch_mesh.graph
        all_endpoints = []
        # for edge in G.edges:
        #     p1, p2 = edge
        #     border_type = G.edges[p1,p2]['border_type']
        #     if (border_type == 1) | (border_type == 2):
        #         v_borders = self.get_patch_border_v(p1, p2)
        #         for single_border in v_borders:
        #             for i in range(len(single_border) - 1):
        #                 edges_v_id.append([single_border[i], single_border[i+1]])
        #                 edges_color.append([1, 0, 0] if border_type == 1 else [0, 0, 1])
        for edge in G.edges:
            p1, p2 = edge
            # if p1 == 8 and p2 == 9:
            v_borders = self.get_patch_border_v(p1, p2)
            for single_border in v_borders:
                all_endpoints.append(self.patch_mesh.v[single_border[0]])
                all_endpoints.append(self.patch_mesh.v[single_border[-1]])

                for i in range(len(single_border) - 1):
                    edges_v_id.append([single_border[i], single_border[i+1]])
                    edges_color.append(colors[92])
        edges_color = np.array(edges_color)
        p_color = colors[92]

        f_colors = np.ones((self.patch_mesh.f.shape[0], 3))
        # f_colors[self.patch_mesh.patch2f[9]] = colors[41]
        # xml_path = '../meshsegment_paper/camera/2/concave_loop.xml'
        xml_path = '../meshsegment_paper/camera/2/raw_borders.xml'
        # xml_path = '../meshsegment_paper/camera/cad16.xml'
        # xml_path = '../meshsegment_paper/camera/140750.xml'
        render_mesh_vtk(
            self.patch_mesh.v, self.patch_mesh.f, xml_path=xml_path,
            # 'render/140750/reference.png',
            # 'render/140750/raw_borders.png',
            # 'render/cad16/raw_borders.png',
            # 'render/2/all_patch_borders.png',
            # 'render/2/concave_loop.png',
            write_img=False, 
            draw_e=True, e = edges_v_id, edge_radius=0.3, _e_color = edges_color, 
            draw_f=True, _f_color=f_colors,
            draw_p=True, _p=all_endpoints,  _p_color=p_color, _p_size=0.7
        )


    def cut_by_convex_concave_border(self):
        # area
        for node in self.patch_mesh.graph.nodes:
            f_ids = self.patch_mesh.graph.nodes[node]['f']
            area = np.sum(self.patch_mesh.f_area[f_ids])
            self.patch_mesh.graph.nodes[node]['area'] = area
        

        seeds = set()
        for edge in self.patch_mesh.graph.edges:
            p1, p2 = edge
            border_type = self.patch_mesh.graph.edges[p1, p2]['border_type']
            if border_type == 1:
                seeds.add(p1)
                seeds.add(p2)

        convex_edges = []
        for edge in self.patch_mesh.graph.edges:
            p1, p2 = edge
            border_type = self.patch_mesh.graph.edges[p1, p2]['border_type']
            if border_type == 2:
                convex_edges.append((p1, p2))
        
        
        results = graph_min_cut(
            self.patch_mesh.graph,
            seeds,
            convex_edges
        )

        # get all edges
        edges_v_id = []
        edges_color = []
        G = self.patch_mesh.graph
        all_endpoints = []
        for edge in G.edges:
            p1, p2 = edge
            border_type = G.edges[p1,p2]['border_type']
            if (border_type == 1) | (border_type == 2):
                v_borders = self.get_patch_border_v(p1, p2)
                for single_border in v_borders:
                    all_endpoints.append(self.patch_mesh.v[single_border[0]])
                    if single_border[0] == single_border[-1]:
                        all_endpoints.append(self.patch_mesh.v[single_border[-1]])
                    else:
                        all_endpoints.append(self.patch_mesh.v[single_border[-2]])

                    for i in range(len(single_border) - 1):
                        edges_v_id.append([single_border[i], single_border[i+1]])
                        edges_color.append([1, 0, 0] if border_type == 1 else [0, 0, 1])
        edges_color = np.array(edges_color)
        

        for seed_id, sub_nodes in results.items():
            print(f'Seed patch {seed_id}:')
            
            f_colors = np.ones((self.patch_mesh.f.shape[0], 3))
            for node in sub_nodes:
                f_ids = self.patch_mesh.graph.nodes[node]['f']
                f_colors[f_ids] = [0, 0, 1]
            f_ids = self.patch_mesh.graph.nodes[seed_id]['f']
            f_colors[f_ids] = [1., 0., 0.]
            mp.plot(self.patch_mesh.v, self.patch_mesh.f, f_colors, shading={
                'wireframe': False
            })
        
            # xml_path = '../meshsegment_paper/camera/cad16.xml'
            # render_mesh_vtk(
            #     self.patch_mesh.v, self.patch_mesh.f,
            #     f'render/cad16/seed{seed_id}.png',
            #     # 'render/2/all_patch_borders.png',
            #     e = edges_v_id, draw_f=True, draw_e=True, _f_color=f_colors, _e_color = edges_color, xml_path=xml_path,
            #     edge_radius=0.007
            #     # draw_p=True, _p=all_endpoints, edge_radius=0.3, _p_size=0.7
            # )

        f_0 = []
        patch2f_0 = []
        for n in results[16]:
            f_0.extend(self.patch_mesh.graph.nodes[n]['f'])
        f_0 = np.array(f_0)
        for n in results[16]:
            cur_f = self.patch_mesh.graph.nodes[n]['f']
            patch2f_0.append(np.array([np.where(f_0 == f_id)[0][0] for f_id in cur_f]))
        
        # rest of self.patch_mesh.f
        f_1 = []
        patch2f_1 = []
        for p_id in self.patch_mesh.graph.nodes():
            if p_id not in results[16]:
                f_1.extend(self.patch_mesh.graph.nodes[p_id]['f'])
        f_1 = np.array(f_1)
        for p_id in self.patch_mesh.graph.nodes():
            if p_id not in results[16]:
                cur_f = self.patch_mesh.graph.nodes[p_id]['f']
                patch2f_1.append(np.array([np.where(f_1 == f_id)[0][0] for f_id in cur_f]))
        
        v0, f0 = get_submesh(self.patch_mesh.v, self.patch_mesh.f, f_0)
        v1, f1 = get_submesh(self.patch_mesh.v, self.patch_mesh.f, f_1)
        
        f_colors_0 = np.ones((f0.shape[0], 3))
        for p_id in range(len(patch2f_0)):
            f_colors_0[patch2f_0[p_id]] = colors[p_id % 500]
        f_colors_1 = np.ones((f1.shape[0], 3))
        for p_id in range(len(patch2f_1)):
            f_colors_1[patch2f_1[p_id]] = colors[p_id % 500]
            
        mp.plot(v0, f0, f_colors_0, shading={'wireframe': False})
        mp.plot(v1, f1, f_colors_1, shading={'wireframe': False})


        return [
            {
                'v': v0,
                'f': f0,
                'patch': patch2f_0
            },
            {
                'v': v1,
                'f': f1,
                'patch': patch2f_1
            }
        ]


    '''
        try cut patches by closed and seperable concave border between patches 
        INPUT
            - border type of all edges
            - patch2f
        OUTPUT
            - is seperable
            - sub objects, if seperable 
    '''
    def cut_by_concave_border(self):
        graph_cut = GraphCut(self.patch_mesh, verbose=self.verbose)
        return graph_cut.result(viz=False)
     

    def show_merged_patch(self, proxy2f_file, merged_file=None):
        proxy2f = {}
        with open(proxy2f_file, 'r') as f0:
            lines = f0.readlines()
            for i in range(len(lines)):
                proxy2f[i] = []
                for j in lines[i].split():
                    proxy2f[i].append(int(j))
        merged_proxy = {}
        with open(merged_file, 'r') as f1:
            lines = f1.readlines()
            for i in range(len(lines)):
                merged_proxy[i] = []
                for j in lines[i].split():
                    merged_proxy[i].append(int(j))
        
        f_color = np.ones((self.patch_mesh.f.shape[0], 3))
        for region in merged_proxy:
            for p_id in merged_proxy[region]:
                f_id = proxy2f[p_id]
                f_color[f_id] = colors[region % 500]
        mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_color, shading={
            'wireframe': False
        })

    
    def show_patch(self):
        patch2f = self.patch_mesh.patch2f
        f_color = np.ones((self.patch_mesh.f.shape[0], 3))
        for p_id in patch2f:
            f_color[patch2f[p_id]] = colors[p_id % 500]
        mp.plot(self.patch_mesh.v, self.patch_mesh.f,
                c=f_color[0] if len(f_color) == 1 else f_color, shading={
            'wireframe': False
        })


    def show_each_patch(self):
        patch2f = self.patch_mesh.patch2f
        for p_id in patch2f:
            print(f"patch {p_id}")
            f_color = np.ones((self.patch_mesh.f.shape[0], 3))
            f_color[patch2f[p_id]] = colors[p_id % 500]
            plot = mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_color, shading={
            'wireframe': False
            })


    def show_single_patch(self, patch_id):
        f_id = self.patch_mesh.graph.nodes[patch_id]['f']
        f_color = np.ones((self.patch_mesh.f.shape[0], 3))
        f_color[f_id] = colors[0]
        mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_color, shading={
            'wireframe': False
        })


    def show_multi_patch(self, patch_list):
        f_color = np.ones((self.patch_mesh.f.shape[0], 3))
        for p_id in patch_list:
            f_id = self.patch_mesh.graph.nodes[p_id]['f']
            f_color[f_id] = colors[p_id % 500]
        mp.plot(self.patch_mesh.v, self.patch_mesh.f, f_color, shading={
            'wirefrace': False
        })

    
    '''
        get type of all patches
        INPUT
            - patch2f
        OUTPUT
            - type of all patches
    '''
    def _get_surface_fitter(self):
        if not hasattr(self, '_surface_fitter'):
            self._surface_fitter = SurfaceFitter(self.patch_mesh.v, self.patch_mesh.f,
                                                 fitter=self.patch_mesh._primitive_fitter,
                                                 threshold=self.fit_threshold)
        return self._surface_fitter

    @timed('fit.patches')
    def get_patch_type(self, *, allow_spline=False):
        fitting = self._get_surface_fitter()
        for _, node in self.patch_mesh.graph.nodes(data=True):
            unstaged_spline = (not allow_spline and node.get('type') == 'SplineExtrusion'
                               and node.get('refined_version') != node.get('version', 0))
            if (node.get('fitted_version') == node.get('version', 0)
                    and not (allow_spline and node.get('type') == 'Others')
                    and not unstaged_spline):
                continue
            node.update(fitting.fit(np.asarray(node['f'], dtype=int), allow_spline=allow_spline))
            node['fitted_version'] = node.get('version', 0)

    def show_patch_type(self):
        f_color = np.ones((len(self.patch_mesh.f), 3))
        # plot = mp.plot(self.patch_mesh.v, self.patch_mesh.f, np.ones((self.patch_mesh.f.shape[0], 3)), shading={
        #     'wireframe': False
        # })
        for p_id in self.patch_mesh.graph.nodes:
            p_type = self.patch_mesh.graph.nodes[p_id]["type"]
            f_id = self.patch_mesh.patch2f[p_id]
            if p_type == "Plane":
                f_color[f_id] = [1., 0., 0.]
            elif p_type == 'Cylinder':
                f_color[f_id] = [0., 1., 0.]
            elif p_type == 'Sphere':
                f_color[f_id] = [1., 1., 0.]
            else:
                f_color[f_id] = [0., 0., 1.]

            # print(p_id)
            # plot.update_object(colors=f_color)    
    
        mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_color, shading={
            'wireframe': False
        })



    '''
        Merge Condition:
            1. same type and nearly same param
            2. diff type: try fitting
    '''
    @timed('fit.merge')
    def combine_patches_by_fitting(self, visualize=False, *, allow_spline=False):
        """Merge adjacent patches with a versioned, small-patch-first queue."""
        if allow_spline:
            self.get_patch_type(allow_spline=True)
        else:
            self.get_patch_type()
        graph = self.patch_mesh.graph
        fitting = self._get_surface_fitter()
        if visualize:
            self.show_patch()
        if getattr(self, '_merge_generation', None) != self.patch_mesh.partition_generation:
            self._merge_generation = self.patch_mesh.partition_generation
            self._merge_scheduled = set()
        queue, scheduled = [], self._merge_scheduled
        stats = dict(attempts=0, merges=0, stale=0, reused_fits=0, rejected_seams=0)
        def enqueue(first, second):
            first, second = sorted((first, second))
            a, b = graph.nodes[first], graph.nodes[second]
            key = (first, second, a.get('version', 0), b.get('version', 0))
            cache_key = (allow_spline, *key)
            if cache_key in scheduled:
                return
            scheduled.add(cache_key)
            n, m = len(a['f']), len(b['f'])
            heapq.heappush(queue, (min(n, m), n+m, *key))
        for first, second in graph.edges:
            enqueue(first, second)
        while queue:
            _, _, first, second, va, vb = heapq.heappop(queue)
            if (not graph.has_edge(first, second)
                    or graph.nodes[first].get('version', 0) != va
                    or graph.nodes[second].get('version', 0) != vb):
                stats['stale'] += 1
                continue
            a, b = graph.nodes[first], graph.nodes[second]
            samples = self._seam_samples(first, second)
            stats['attempts'] += 1
            if (not fitting.accepts_seam(samples)
                    or SurfaceFitter.has_supported_crease(samples, a, b)):
                stats['rejected_seams'] += 1
                continue
            groups = (a['f'], b['f'])
            faces = np.sort(np.r_[groups[0], groups[1]]).astype(int)
            result = None
            spline_merge = allow_spline and a['type'] == b['type'] == 'SplineExtrusion'
            for node in (a, b):
                kind, params = node['type'], node['params']
                if kind == 'SplineExtrusion' and not spline_merge:
                    continue
                rate = fitting.score(kind, params, faces)
                accepts_rate = getattr(fitting, 'accepts_rate', None)
                rate_ok = (accepts_rate(kind, rate) if accepts_rate is not None
                           else rate > fitting.threshold)
                if (rate_ok
                        and all(fitting.accepts(kind, params, group, faces) for group in groups)
                        and fitting.accepts_seam(samples, kind, params)):
                    result = dict(type=kind, params=copy.deepcopy(params), fit_rate=rate)
                    stats['reused_fits'] += 1
                    break
            if result is None:
                result = fitting.fit(faces, preferred=(a['type'], b['type']), groups=groups,
                                     accept=lambda kind, params, samples=samples:
                                     fitting.accepts_seam(samples, kind, params),
                                     allow_spline=spline_merge)
            if result['type'] == 'Others':
                continue
            self.combine_patches([(first, second)], graph)
            graph.nodes[first].update(result, fitted_version=graph.nodes[first]['version'])
            stats['merges'] += 1
            for neighbor in graph.neighbors(first):
                enqueue(first, neighbor)
        self.get_all_borders()
        self.merge_stats = stats
        if self.verbose:
            print(f'Merge: {stats}')
        if visualize:
            self.show_patch()
        return stats

    def _seam_samples(self, first, second):
        points, normals_a, normals_b = [], [], []
        mesh = self.patch_mesh
        for edge in self._interface_edges(first, second):
            faces = mesh._edge_faces[edge]
            a = [f for f in faces if mesh.f2patch[f] == first]
            b = [f for f in faces if mesh.f2patch[f] == second]
            for fa in a:
                for fb in b:
                    points.append(mesh.v[list(edge)].mean(axis=0))
                    normals_a.append(mesh.f_normal[fa]);normals_b.append(mesh.f_normal[fb])
        return tuple(np.asarray(values).reshape(-1, 3) for values in (points, normals_a, normals_b))

    @timed('fit.refine')
    def refine_unfitted_patches(self, *, visualize=False, max_proxies=50, max_iters=50,
                               fit_threshold=TERMINAL_FIT_THRESHOLD):
        """Try analytic VSA decompositions before a whole-region spline fallback.

        Trial partitions are local and never overwrite the parent before
        acceptance. A parameter-count proxy rejects dozens of tiny analytic
        pieces when a compact complete spline support explains the same region.
        Only unresolved Others patches enter a trial. Accepted analytic
        supports remain intact even below the stricter trial-fit threshold.
        """
        from patch_segment.core import VSA
        from patch_segment.surface_fitting import ANALYTIC_METHODS, ANALYTIC_COMPLEXITY, spline_complexity
        if not 0 < fit_threshold < 1:
            raise ValueError('Terminal fit threshold must lie between zero and one')
        unknown = [p for p, node in self.patch_mesh.graph.nodes(data=True)
                   if node['type'] == 'Others'
                   and node.get('refined_version') != node.get('version', 0)]
        stats = dict(vsa_attempts=0, analytic_decompositions=0, spline_fallbacks=0,
                     partial_decompositions=0, unresolved=0, analytic_refits=0,
                     retained_models=0, fit_threshold=fit_threshold, regions=[])
        self.refinement_stats = stats
        if not unknown:
            return 0
        pm = self.patch_mesh
        strict_fitting = SurfaceFitter(pm.v, pm.f, fitter=pm._primitive_fitter, threshold=fit_threshold)
        patches = dict(pm.patch2f)
        models = {tuple(node['f']): dict(type=node['type'], params=copy.deepcopy(node['params']),
                  fit_rate=node['fit_rate'],
                  refined=node.get('refined_version') == node.get('version', 0))
                  for _, node in pm.graph.nodes(data=True)}
        next_id = max(patches, default=-1)+1
        optimization_faces = []
        changed = 0
        for patch_id in unknown:
            face_ids = np.asarray(patches[patch_id], dtype=int)
            baseline = models[tuple(face_ids)]
            v, f = get_submesh(pm.v, pm.f, face_ids)
            _, clusters = VSA(v, f, proxy_num=min(max_proxies, len(f)),
                              max_iters=max_iters).iteration(visualize=visualize, verbose=self.verbose)
            stats['vsa_attempts'] += 1
            groups = {i: np.asarray(ids, dtype=int).tolist()
                      for i, ids in enumerate(clusters.values()) if len(ids)}
            trial_mesh = PatchMesh(v, f, groups)
            trial = BorderType(trial_mesh, visualize=False, verbose=False, visualize_selection=False)
            trial._surface_fitter = SurfaceFitter(v, f, fitter=trial_mesh._primitive_fitter,
                                                 threshold=fit_threshold)
            trial.get_patch_type()
            trial.combine_patches_by_fitting()
            proposed = list(trial_mesh.graph.nodes(data=True))
            region_scale = float(np.linalg.norm(np.ptp(v, axis=0)))
            reliable_cylinders = [
                (patch, node) for patch, node in proposed
                if (node['type'] == 'Cylinder' and node['fit_rate'] > fit_threshold and
                    np.asarray(node['params'])[6] <= region_scale)
            ]
            if (any(node['type'] == 'Others' for _, node in proposed)
                    and len(reliable_cylinders) >= 3):
                region_center = np.average(
                    trial_mesh.f_center, axis=0, weights=trial_mesh.f_area
                )
                arms = []
                for patch, node in reliable_cylinders:
                    ids = np.asarray(node['f'], dtype=int)
                    center = np.average(
                        trial_mesh.f_center[ids], axis=0, weights=trial_mesh.f_area[ids]
                    )
                    axis = np.asarray(node['params'])[3:6]
                    axis /= max(float(np.linalg.norm(axis)), np.finfo(float).tiny)
                    projection = float((center-region_center) @ axis)
                    if abs(projection) <= max(region_scale*1e-8, np.finfo(float).tiny):
                        continue
                    direction = axis*np.sign(projection)
                    arm = next((item for item in arms
                                if item['direction'] @ direction > np.cos(np.deg2rad(5))), None)
                    if arm is None:
                        arms.append(dict(direction=direction, faces=ids.tolist()))
                    else:
                        arm['faces'].extend(ids.tolist())
                if len(arms) >= 3:
                    arm_models = [trial._surface_fitter.fit(
                        arm['faces'], preferred=('Cylinder',), allow_spline=False
                    ) for arm in arms]
                    if all(model['type'] == 'Cylinder' for model in arm_models):
                        from patch_segment.boundary_optimization import _data

                        edge_lengths = [
                            np.linalg.norm(trial_mesh.v[a]-trial_mesh.v[b])
                            for a, b in trial_mesh._edge_faces
                        ]
                        spacing = max(float(np.median(edge_lengths)), np.finfo(float).tiny)
                        all_faces = np.arange(len(f), dtype=int)
                        costs = np.vstack([
                            _data(trial_mesh, model, all_faces, spacing)
                            for model in arm_models
                        ])
                        labels = np.argmin(costs, axis=0)
                        arm_groups = {
                            index: np.flatnonzero(labels == index).tolist()
                            for index in range(len(arm_models))
                        }
                        arm_models = [trial._surface_fitter.fit(
                            arm_groups[index], preferred=('Cylinder',), allow_spline=False
                        ) for index in range(len(arm_models))]
                        if all(model['type'] == 'Cylinder' for model in arm_models):
                            trial_mesh.set_partition(arm_groups)
                            trial_mesh.construct_graph()
                            for index, model in enumerate(arm_models):
                                trial_mesh.graph.nodes[index].update(
                                    model, fitted_version=trial_mesh.graph.nodes[index]['version']
                                )
                            proposed = list(trial_mesh.graph.nodes(data=True))
            complete = bool(proposed) and all(node['type'] in ANALYTIC_METHODS for _, node in proposed)
            parameter_cost = sum(ANALYTIC_COMPLEXITY.get(node['type'], 0) for _, node in proposed)
            boundary_cost = trial_mesh.graph.number_of_edges()
            cost = parameter_cost+boundary_cost
            record = dict(patch_id=int(patch_id), proposed_patches=len(proposed),
                          original_type=baseline['type'], original_fit_rate=baseline['fit_rate'],
                          complete_analytic=complete, analytic_parameters=parameter_cost,
                          analytic_boundaries=boundary_cost, analytic_complexity=cost,
                          spline_complexity=None)
            fallback = None
            # A cubic spline has at least four independent 2-D controls plus
            # its placement/extent parameters: minimum complexity is 15.
            # Compact analytic decompositions need no spline fit at all.
            if not complete or cost > 15:
                fallback = strict_fitting.fit_spline(face_ids)
                if fallback['type'] == 'SplineExtrusion':
                    record['spline_complexity'] = spline_complexity(fallback['params'])
            use_spline = (fallback is not None and fallback['type'] == 'SplineExtrusion'
                          and (not complete or cost >= record['spline_complexity']))
            if use_spline:
                models[tuple(face_ids)] = dict(**fallback, refined=True)
                record['decision'] = 'spline_fallback'
                stats['spline_fallbacks'] += 1
                changed += 1
            elif len(proposed) > 1 or complete:
                del patches[patch_id]
                for _, node in proposed:
                    ids = face_ids[np.asarray(node['f'], dtype=int)].tolist()
                    patches[next_id] = ids
                    models[tuple(ids)] = dict(type=node['type'], params=copy.deepcopy(node['params']),
                                             fit_rate=node['fit_rate'], refined=True)
                    next_id += 1
                optimization_faces.extend(face_ids.tolist())
                record['decision'] = 'analytic_decomposition' if complete else 'partial_decomposition'
                stats['analytic_decompositions' if complete else 'partial_decompositions'] += 1
                changed += 1
            else:
                pm.graph.nodes[patch_id]['refined_version'] = pm.graph.nodes[patch_id].get('version', 0)
                models[tuple(face_ids)]['refined'] = True
                record['decision'] = 'unresolved'
                stats['unresolved'] += 1
            stats['regions'].append(record)
        if changed:
            pm.set_partition(patches)
            pm.construct_graph()
            for _, node in pm.graph.nodes(data=True):
                model = models.get(tuple(node['f']))
                if model is not None:
                    node.update({key: model[key] for key in ('type', 'params', 'fit_rate')})
                    node['fitted_version'] = node['version']
                    if model['refined']:
                        node['refined_version'] = node['version']
            # Analytic models may merge with one another, never via a spline
            # that would erase the accepted decomposition.
            previous_fitting = self._get_surface_fitter()
            self._surface_fitter = strict_fitting
            try:
                self.combine_patches_by_fitting(visualize=visualize)
                from patch_segment.boundary_optimization import optimize_boundaries
                self.boundary_optimization_stats = optimize_boundaries(self, optimization_faces)
            finally:
                self._surface_fitter = previous_fitting
        return changed

    def combine_patches_by_border(self, visualize=False):
        combine_pairs = []
        G = self.patch_mesh.graph
        for edge in G.edges:
            p1, p2 = edge
            border_type = G[p1][p2]["border_type"]
            # if (border_type == 1) | (border_type == 2):
            if (border_type == 1):
                continue
            patch_type1, patch_type2 = G.nodes[p1]["type"], G.nodes[p2]["type"]
            
            # if (patch_type1 == "Plane") & (patch_type2 == "Plane"):
            #     if (np.linalg.norm(G.nodes[p1]["params"] - G.nodes[p2]["params"]) < 1e-2) or (np.linalg.norm(G.nodes[p1]["params"] + G.nodes[p2]["params"]) < 1e-2):
            #         if p2 < p1:
            #             p1, p2 = p2, p1
            #         combine_pairs.append([p1, p2])
            #         continue
                
            if (patch_type1 == "Plane") | (patch_type2 == "Plane"):
                continue
            if p2 < p1:
                p1, p2 = p2, p1
            combine_pairs.append([p1, p2])
        combine_pairs = np.array(combine_pairs)
        # print(combine_pairs.shape)

        for i in range(combine_pairs.shape[0]):
            edge = combine_pairs[i]
            p1, p2 = edge
            if p1 == p2:
                continue
            if p2 < p1:
                p1, p2 = p2, p1
            
            # combine p2 into p1
            # update graph
            for key in G.nodes[p1]:
                if (key == 'f') | (key == 'v'):
                    G.nodes[p1][key].extend(G.nodes[p2][key])
            # update patch2f, f2patch
            
            for f_id in G.nodes[p2]['f']:
                self.patch_mesh.f2patch[f_id] = p1
            # for n_p in list(G.neighbors(p2)):
            #     self.patch_mesh.p_p_adj[p1][n_p].extend(self.patch_mesh.p_p_adj[p2][n_p])
            
            for n_p in list(G.neighbors(p2)):
                if n_p == p1:
                    continue
                G.add_edge(p1, n_p)
                
            G.remove_node(p2)
            combine_pairs[combine_pairs == p2] = p1
        
        # update patch2f
        self.patch_mesh.patch2f = {}
        for p in G.nodes:
            self.patch_mesh.patch2f[p] = G.nodes[p]['f']
        
            
        # update patch-edge v
        update_function = getattr(self.patch_mesh, 'update_graph_edge', None)
        if callable(update_function):
            self.patch_mesh.update_graph_edge()

        if visualize:
            print('after merge:')
            f_colors = np.ones((self.patch_mesh.f.shape[0], 3))
            for p in G.nodes:
                f_colors[self.patch_mesh.patch2f[p]] = colors[p%500]
            mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_colors, shading={'wireframe':False})


    def combine_plane_patches(self, visualize=False):
        G = self.patch_mesh.graph
        combine_pairs = []
        for edge in self.patch_mesh.graph.edges:
            p1, p2 = edge
            if (self.patch_mesh.graph.nodes[p1]["type"] == "Plane") & (self.patch_mesh.graph.nodes[p2]["type"] == "Plane"):
                fitting_primitive = PrimitiveFitting(self.patch_mesh.v, self.patch_mesh.f, self.patch_mesh.f_normal, self.patch_mesh.f_center, self.patch_mesh.f_area)
                f1 = self.patch_mesh.graph.nodes[p1]["f"]
                f2 = self.patch_mesh.graph.nodes[p2]["f"]
                merged_f_set = np.array(list(set(f1).union(set(f2))))
                planar_rate, _ = fitting_primitive.fit_planar(merged_f_set)
                if planar_rate > 0.9:
                    if p2 < p1:
                        p1, p2 = p2, p1
                    combine_pairs.append([p1, p2])

        for pair in combine_pairs:
            p1, p2 = pair
            if p1 == p2:
                continue

            # combine p2 into p1
            # update graph
            for key in G.nodes[p1]:
                if (key == 'f') | (key == 'v'):
                    G.nodes[p1][key].extend(G.nodes[p2][key])
            # update patch2f, f2patch
            for f_id in G.nodes[p2]['f']:
                self.patch_mesh.f2patch[f_id] = p1
            # for n_p in list(G.neighbors(p2)):
            #     self.patch_mesh.p_p_adj[p1][n_p].extend(self.patch_mesh.p_p_adj[p2][n_p])
            
            for n_p in list(G.neighbors(p2)):
                if n_p == p1:
                    continue
                G.add_edge(p1, n_p)
                
            G.remove_node(p2)
        
        # update patch2f
        self.patch_mesh.patch2f = {}
        for p in G.nodes:
            self.patch_mesh.patch2f[p] = G.nodes[p]['f']
        
            
        # update patch-edge v
        update_function = getattr(self.patch_mesh, 'update_graph_edge', None)
        if callable(update_function):
            self.patch_mesh.update_graph_edge()

        if visualize:
            print('after merge:')
            f_colors = np.ones((self.patch_mesh.f.shape[0], 3))
            for p in G.nodes:
                f_colors[self.patch_mesh.patch2f[p]] = colors[p%500]
            mp.plot(self.patch_mesh.v, self.patch_mesh.f, c=f_colors, shading={'wireframe':False})


    '''
        Combine two patches p1, p2, p2 -> p1
        INPUT
            - (p1, p2)
            - node attributes
                - v, f
            - border type
                - patch<->f, patch->v
                - type of patch
                - vf, vv neighbor
        UPDATE
            - node attributes
                - v, f
                - type, params
            - neighbor attributes
                - connectivity: union of old neighbors, excluding p1/p2
                - border_type between p1 and every retained neighbor
            - patch <-> f, patch -> v
    '''
    def combine_patches(self, pairs, G, visualize=False):
        """Update the authoritative graph and all patch maps together, in place."""
        if G is not self.patch_mesh.graph:
            self.patch_mesh.set_partition({p: node['f'] for p, node in G.nodes(data=True)})
            self.patch_mesh.graph = G
        mesh = self.patch_mesh
        for first, second in pairs:
            if not G.has_edge(first, second):
                raise ValueError('Only adjacent live patches can be merged')
            a, b = G.nodes[first], G.nodes[second]
            faces = sorted(a['f'] + b['f'])
            vertices = sorted(set(a['v']) | set(b['v']))
            neighbors = (set(G.neighbors(first)) | set(G.neighbors(second))) - {first, second}
            interfaces = {}
            for neighbor in neighbors:
                edges = []
                for old in (first, second):
                    if G.has_edge(old, neighbor):
                        edges.extend(G.edges[old, neighbor].get('mesh_edges', []))
                interfaces[neighbor] = sorted(set(edges))
            mesh.f2patch[b['f']] = first
            for vertex in b['v']:
                owners = mesh.v2patch[vertex]
                owners.remove(second)
                if first not in owners:
                    owners.append(first)
            a.update(f=faces, v=vertices, version=a.get('version', 0)+1)
            a.pop('fitted_version', None)
            a.update(type='Others', params=np.empty(0), fit_rate=0.)
            G.remove_node(second)
            mesh.patch2f[first], mesh.patch2v[first] = faces, vertices
            mesh._vertex_sets[first] = set(vertices)
            for mapping in (mesh.patch2f, mesh.patch2v, mesh._vertex_sets):
                del mapping[second]
            for neighbor, edges in interfaces.items():
                G.add_edge(first, neighbor)
                G.edges[first, neighbor].clear()
                G.edges[first, neighbor].update(mesh_edges=edges, dirty=True)
        mesh.patch_num, mesh.p_p_adj = len(G), list(G.edges)
        if visualize:
            self.get_all_borders()
            self.show_patch()
        return G

    def small_concave_patch_candidates(self, max_area_ratio):
        """Find opt-in small closures without changing the cutting graph."""
        if not 0 <= max_area_ratio < 1:
            raise ValueError('max_area_ratio must lie in [0, 1)')
        stats = dict(considered=0, candidates=[])
        if max_area_ratio == 0:
            return stats
        mesh, graph = self.patch_mesh, self.patch_mesh.graph
        total_area = float(mesh.f_area.sum())
        if total_area <= 0:
            return stats
        candidates = sorted(
            graph,
            key=lambda patch: (float(mesh.f_area[graph.nodes[patch]['f']].sum()), patch),
        )
        for patch in candidates:
            if patch not in graph:
                continue
            faces = graph.nodes[patch]['f']
            area = float(mesh.f_area[faces].sum())
            if area / total_area > max_area_ratio:
                continue
            stats['considered'] += 1
            interfaces = []
            for neighbor in graph.neighbors(patch):
                edge = graph.edges[patch, neighbor]
                length = sum(
                    np.linalg.norm(mesh.v[first] - mesh.v[second])
                    for first, second in edge.get('mesh_edges', ())
                )
                interfaces.append((float(length), int(neighbor), edge.get('border_type')))
            concave = [item for item in interfaces if item[2] == 1]
            if len(concave) != 1:
                continue
            seam_length, target, _ = concave[0]
            if (not interfaces or seam_length < max(item[0] for item in interfaces)
                    or float(mesh.f_area[graph.nodes[target]['f']].sum()) <= area):
                continue
            if self._is_outward_cylinder_band(graph.nodes[patch]):
                continue
            # The concave target may land in another cut part. A convex
            # neighbor is a real feature boundary even for a small closure.
            fallbacks = [neighbor for _, neighbor, border_type in sorted(interfaces, reverse=True)
                         if neighbor != target and border_type != 2]
            stats['candidates'].append(dict(source=int(patch), target=int(target),
                                             fallback_targets=fallbacks,
                                             area_ratio=area / total_area))
        return stats

    def _is_outward_cylinder_band(self, node):
        """Protect a complete convex cylindrical side from label suppression."""
        if node.get('type') != 'Cylinder':
            return False
        mesh = self.patch_mesh
        faces = np.asarray(node['f'], dtype=int)
        params = np.asarray(node['params'], dtype=float)
        radial = SurfaceFitter.normals_at('Cylinder', params, mesh.f_center[faces])
        radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], np.finfo(float).tiny)
        outward = np.einsum('ij,ij->i', radial, mesh.f_normal[faces]) > .8
        if np.average(outward, weights=mesh.f_area[faces]) < .95:
            return False
        topology = region_topology(mesh.f, faces)
        if (not topology['manifold'] or not topology['closed_boundary'] or
                topology['components'] != 1 or topology['chi'] != 0 or
                len(topology['loops']) != 2):
            return False
        tolerance = 1e-5*float(np.linalg.norm(np.ptp(mesh.v, axis=0)))
        axis = (params[:3], params[3:6])
        first, second = (_ring(mesh, loop, axis, tolerance) for loop in topology['loops'])
        return first is not None and second is not None and abs(first['z']-second['z']) > tolerance

    def _interface_edges(self, first, second):
        edge = self.patch_mesh.graph.edges[first, second]
        if 'mesh_edges' not in edge:
            first_faces = set(self.patch_mesh.graph.nodes[first]['f'])
            second_faces = set(self.patch_mesh.graph.nodes[second]['f'])
            edge['mesh_edges'] = [pair for pair, faces in self.patch_mesh._edge_faces.items()
                                  if first_faces.intersection(faces) and second_faces.intersection(faces)]
        return edge['mesh_edges']

    def detect_patch_border_v_circle(self, p1, p2):
        edges = self._interface_edges(p1, p2)
        return detect_circle_in_edge(edges), edges

    def get_patch_border_v(self, p1, p2):
        edge = self.patch_mesh.graph.edges[p1, p2]
        if 'border_v' not in edge:
            _, edge['border_v'] = connect_edge_to_line(self._interface_edges(p1, p2))
        return edge['border_v']


    def cut_by_concave_curve(self, *, try_special_cases=True, automatic=False):
        concave_curve_cut = ConcaveCurveCut(
            self.patch_mesh, visualize=self.visualize, verbose=self.verbose,
            visualize_selection=self.visualize_selection, input_fn=self.input_fn,
            try_special_cases=try_special_cases,
            surface_cut_backend=self.surface_cut_backend,
            parametric_fallback=self.parametric_fallback,
            automatic=automatic,
        )
        return concave_curve_cut.aggrete_all_borders()
