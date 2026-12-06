from utils.seg_timing import timed
import numpy as np
import igl
import heapq
import meshplot as mp

from utils.mesh_utils import colors, get_submesh, split_feature_regions
from utils.mesh_utils import write_proxy_cluster as _write_proxy_cluster
from patch_segment.surface_fitting import SurfaceFitter

class Distance():
    def __init__(self, v, f):
        self.v = v
        self.f = f
        self.v_num = v.shape[0]
        self.f_num = f.shape[0]
        
        self.initialize(v, f)
        
    
    def initialize(self, v, f):
        self.face_area = igl.doublearea(v, f) / 2.
        self.face_center = np.mean(v[f], axis=1)
        self.face_normal = igl.per_face_normals(v, f, np.array([1., 0., 0.]))
        self.face_normal = np.asarray(self.face_normal).reshape(-1, 3)
        length = np.linalg.norm(self.face_normal, axis=1, keepdims=True)
        self.face_normal = np.divide(self.face_normal, length, out=np.zeros_like(self.face_normal), where=length > 0)

    
    # INPUT
    #   - proxy center, proxy normal, point
    # OUTPUT
    #   - orthogonal distance:
    #       OrthoD(v, plane(center, normal)) =  |dot(v-center, normal)| / len(normal)
    def orthogonal_distance(self, center, normal, v):
        normal_length = np.linalg.norm(normal)
        dist = abs((v - center).dot(normal)) / normal_length
        return dist

    
    # L2 = 1/6 * area * (d1^2 + d2^2 + d3^2 + d1d2 + d2d3 + d3d1)
    def distance_L2(self, f_id, center, normal):
        distances = (self.v[self.f[f_id]] - center) @ normal / np.linalg.norm(normal)
        d1, d2, d3 = distances
        return max(0., self.face_area[f_id] / 6 * (d1*d1+d2*d2+d3*d3+d1*d2+d2*d3+d3*d1))

    # L21: area * ||n(f_id) - normal||^2
    def distance_L21(self, f_id, normal):
        n = np.linalg.norm(self.face_normal[f_id] - normal)
        distance = self.face_area[f_id] * n * n
        return distance
    
    
    def distance(self, f_id, proxy_center, proxy_normal, norme):
        if norme == 0:
            return self.distance_L2(f_id, proxy_center, proxy_normal)
        else:
            return self.distance_L21(f_id, proxy_normal)
    
    
    def distance_error(self, R, proxy_center, proxy_normal, norme):
        errors = self.batch_distance(
            np.arange(self.f_num), proxy_center[R], proxy_normal[R], norme
        )
        return float(np.sum(errors))

    def batch_distance(self, ids, centers, normals, norme):
        ids = np.asarray(ids, dtype=int)
        if norme != 0:
            return self.face_area[ids] * np.linalg.norm(self.face_normal[ids]-normals, axis=1)**2
        distances = np.einsum('nki,ni->nk', self.v[self.f[ids]]-centers[:, None, :], normals)
        distances /= np.linalg.norm(normals, axis=1)[:, None]
        a, b, c = distances.T
        return np.maximum(0., self.face_area[ids]/6*(a*a+b*b+c*c+a*b+b*c+c*a))

    def flattern_error(self, R, proxy_center, proxy_normal, norme):
        del proxy_center, norme
        return float(np.sum(
            self.face_area * np.linalg.norm(proxy_normal[R] - self.face_normal, axis=1)
        ))

class Partition():
    def __init__(self, v, f, _distance):
        self.v = v
        self.f = f
        self.v_num = v.shape[0]
        self.f_num = f.shape[0]
        self.distance = _distance
        
        self.compute_f_f_adjacency()
        self._seed_costs = {}
        self._seed_cost_norme = None
        
        self.n_colors = colors
        self.cur_colors = np.ones((self.f_num, 3), dtype=float)
        # self.mesh = mp.plot(self.v, self.f, c=self.cur_colors)        
        
        
    def draw_proxy_on_face(self, proxy_on_face):
        
        for i in range(proxy_on_face.shape[0]):
            self.cur_colors[proxy_on_face[i]] = self.n_colors[i]

        self.mesh.update_object(colors=self.cur_colors)


    def compute_f_f_adjacency(self):
        self.f_f_adjacency = np.full((self.f_num, 3), -1, dtype=int)
        edges = np.sort(
            self.f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1
        )
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        ordered = edges[order]
        starts = np.r_[0, np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1]
        counts = np.diff(np.r_[starts, len(ordered)])
        if np.any(counts > 2):
            raise ValueError('VSA requires a manifold mesh: an edge has more than two faces')
        shared = starts[counts == 2]
        first, second = order[shared], order[shared + 1]
        first_face, first_slot = first // 3, first % 3
        second_face, second_slot = second // 3, second % 3
        self.f_f_adjacency[first_face, first_slot] = second_face
        self.f_f_adjacency[second_face, second_slot] = first_face
        unseen = set(range(self.f_num))
        self.components = []
        while unseen:
            stack, component = [min(unseen)], []
            while stack:
                face = stack.pop()
                if face not in unseen:
                    continue
                unseen.remove(face)
                component.append(face)
                stack.extend(
                    int(neighbor) for neighbor in self.f_f_adjacency[face]
                    if neighbor >= 0 and neighbor in unseen
                )
            self.components.append(component)
        return self.f_f_adjacency

    def region_growing(self, proxy_on_face, proxy_center, proxy_normal, norme,
                       find_furthest=False, *, seed_costs=None):
        seeds = np.asarray(proxy_on_face, dtype=int)
        if len(np.unique(seeds)) != len(seeds):
            raise ValueError('VSA seeds must be distinct')
        R = np.full(self.f_num, -1, dtype=int)
        queue = []
        for proxy_id, face_id in enumerate(seeds):
            R[face_id] = proxy_id
        def push_neighbors(face_id, proxy_id):
            cached = seed_costs[proxy_id] if seed_costs is not None else None
            for neighbor in self.f_f_adjacency[face_id]:
                if neighbor >= 0 and R[neighbor] < 0:
                    cost = cached.get(neighbor) if cached is not None else None
                    if cost is None:
                        cost = self.distance.distance(neighbor, proxy_center[proxy_id], proxy_normal[proxy_id], norme)
                        if cached is not None:
                            cached[neighbor] = cost
                    heapq.heappush(queue, (cost, int(neighbor), proxy_id))
        for proxy_id, face_id in enumerate(seeds):
            push_neighbors(face_id, proxy_id)
        while queue:
            _, face_id, proxy_id = heapq.heappop(queue)
            if R[face_id] >= 0:
                continue
            R[face_id] = proxy_id
            push_neighbors(face_id, proxy_id)
        if np.any(R < 0):
            raise ValueError('VSA requires a seed in every face-connected component')
        remaining = np.setdiff1d(np.arange(self.f_num), seeds)
        if not len(remaining):
            return R, None
        errors = self.distance.batch_distance(remaining, proxy_center[R[remaining]], proxy_normal[R[remaining]], norme)
        return R, int(remaining[np.argmax(errors)])

    def initial_proxy_random(self, proxy_num):
        if not 0 <= proxy_num <= self.f_num:
            raise ValueError('proxy_num must be between zero and the face count')
        return np.random.choice(self.f_num, size=proxy_num, replace=False)
    
    
    def inital_proxy_uniform(self, proxy_num):
        proxy = []
        for i in range(proxy_num):
            proxy.append(int(i * self.f_num / proxy_num))
        return proxy
    
    
    def find_closest_triangle(self, pre_R, proxy_center, proxy_normal, norme):
        proxy_num = proxy_center.shape[0]
        
        # init as max_float distance
        closest_distance = np.array([np.inf] * proxy_num, dtype=float)
        closest_triangle = np.zeros(proxy_num, dtype=int)
        
        for f_id in range(self.f_num):
            pre_proxy_id = pre_R[f_id]
            d = self.distance.distance(f_id, proxy_center[pre_proxy_id], proxy_normal[pre_proxy_id], norme)
            if d < closest_distance[pre_proxy_id]:
                closest_distance[pre_proxy_id] = d
                closest_triangle[pre_proxy_id] = f_id
        
        return closest_triangle
       
        
    def region_growing_proxy_initialized(self, pre_R, proxy_center, proxy_normal, norme):
        proxy_on_face = self.find_closest_triangle(pre_R, proxy_center, proxy_normal, norme)
        R, _ = self.region_growing_triangle_initialized(proxy_on_face, norme)
        return R
    
    
    def region_growing_triangle_initialized(self, proxy_on_face, norme, find_furthest = False):
        proxy_center = self.distance.face_center[proxy_on_face]
        proxy_normal = self.distance.face_normal[proxy_on_face]
        # A face seed always uses the original triangle center and normal.
        # Existing seeds keep their costs as subsequent iterations add seeds.
        previous = self._seed_costs if self._seed_cost_norme == norme else {}
        self._seed_costs = {seed: previous.get(seed, {}) for seed in proxy_on_face}
        self._seed_cost_norme = norme
        R, max_triangle = self.region_growing(
            proxy_on_face, proxy_center, proxy_normal, norme, find_furthest,
            seed_costs=[self._seed_costs[seed] for seed in proxy_on_face],
        )
        
        return R, max_triangle
    
    
    def initial_partition(self, proxy_num, norme, *, return_furthest=False):
        seeds = [int(np.random.choice(component)) for component in self.components]
        while len(seeds) < min(proxy_num, self.f_num):
            remaining = np.setdiff1d(np.arange(self.f_num), seeds)
            seeds.append(int(np.random.choice(remaining)))
        R, furthest = self.region_growing_triangle_initialized(
            np.asarray(seeds), norme, find_furthest=return_furthest
        )
        return (R, seeds, furthest) if return_furthest else (R, seeds)

    def initial_partition_furthest(self, proxy_num, norme):
        triangle = []
        tri = np.random.randint(0, self.f_num)
        for i in range(proxy_num):
            # print("[Initial Furthest Partition:{}/{}]".format(i, proxy_num), end="\r")
            triangle.append(tri)
            R, tri = self.region_growing_triangle_initialized(np.array(triangle), norme, find_furthest=True)

            # self.draw_proxy_on_face(np.array(triangle))

        return R, triangle
    
    
    def insert_proxy(self, triangle, norme):
        R, face = self.region_growing_triangle_initialized(np.asarray(triangle), norme, find_furthest=True)
        if face is None:
            return R, triangle
        triangle = [*triangle, face]
        R, _ = self.region_growing_triangle_initialized(np.asarray(triangle), norme)
        return R, triangle

    # INPUT: R, proxies of faces, num_f * 1
    # OUTPUT: cluster of proxies, {num_proxy: []}
    def partition_to_cluster(self, R):
        cluster = {}
        for f_id in range(R.shape[0]):
            proxy_id = R[f_id]
            if proxy_id not in cluster.keys():
                cluster[proxy_id] = [f_id]
            else:
                cluster[proxy_id].append(f_id)
                
        return cluster

class Proxy():
    def __init__(self, v, f, _distance):
        self.v = v
        self.f = f
        self.v_num = v.shape[0]
        self.f_num = f.shape[0]
        self.distance = _distance
        
    
    # area, area-weighted center, area-weighted normal of each proxy
    def weights_of_proxy(self, R, proxy_num):
        # sum of area of faces in each proxy
        weight_sum = np.zeros(proxy_num)
        # sum of area-weighted center in each proxy
        weighted_center_sum = np.zeros((proxy_num, 3))
        # sum of area-weighted normal in each proxy
        weighted_normal_sum = np.zeros((proxy_num, 3))

        # load area, normal from distance
        f_area = self.distance.face_area
        f_normal = self.distance.face_normal
        f_center = self.distance.face_center

        np.add.at(weight_sum, R, f_area)
        np.add.at(weighted_center_sum, R, f_area[:, None]*f_center)
        np.add.at(weighted_normal_sum, R, f_area[:, None]*f_normal)

        return weight_sum, weighted_center_sum, weighted_normal_sum
        

    # input: proxy of faces, proxy num
    # eigenvector of smallest eigenvalue of MAT
    # MAT =  \sum( 2 * area / 72 * Mi M_symmetric * Mi^T + area * f_center * f_center^T) - area_sum * new_center * new_center.T
    # Mi = (v2 - v1 | v3 - v1 | 0)
    def new_proxy_L2(self, R, proxy_num):
        new_center = self.weighted_center_sum / self.weight_sum[:, None]
        matrices = np.zeros((proxy_num, 3, 3))
        points = self.v[self.f] - new_center[R, None, :]
        total = points.sum(axis=1)
        covariance = np.einsum('nki,nkj->nij', points, points)
        contribution = self.distance.face_area[:, None, None] / 12 * (
            covariance + np.einsum('ni,nj->nij', total, total)
        )
        np.add.at(matrices, R, contribution)
        _, vectors = np.linalg.eigh(matrices)
        return new_center, vectors[:, :, 0]

    def new_proxy_L21(self):
        new_center = self.weighted_center_sum / self.weight_sum[:, None]
        normals = self.weighted_normal_sum.copy()
        lengths = np.linalg.norm(normals, axis=1)
        for group in np.flatnonzero(lengths <= np.finfo(float).eps):
            face_ids = np.flatnonzero(self._R == group)
            normals[group] = self.distance.face_normal[face_ids[np.argmax(self.distance.face_area[face_ids])]]
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], np.finfo(float).tiny)
        return new_center, normals

    # input: proxy of faces, proxy num, norme
    def new_proxy(self, R, proxy_num, norme):
        self._R = R
        self.weight_sum, self.weighted_center_sum, self.weighted_normal_sum = self.weights_of_proxy(R, proxy_num)
        
        if norme == 0:
            return self.new_proxy_L2(R, proxy_num)
        else:
            return self.new_proxy_L21()

vsa_obj_id = 0

class VSA():
    def __init__(self, v, f, proxy_num=200, norme=1, max_iters=100):
        self.v = v
        self.f = f
        self.norme = norme
        self.proxy_num = proxy_num
        self.f_num = f.shape[0]
        self.v_num = v.shape[0]
        

        self.max_iters = max_iters
        self.iter_diff_radio_threhold = 1 * 1e-3
        self.iter_diff_threhold = 1 * 1e-2
        # self.threshold_convexity = np.cos(87.5 * np.pi / 180)
        
        self.init_modules()
        
        global vsa_obj_id
        vsa_obj_id += 1
    
    
    def init_modules(self):
        self.distance = Distance(self.v, self.f)
        self.partition = Partition(self.v, self.f, self.distance)
        self.proxy = Proxy(self.v, self.f, self.distance)
    

    # OUTPUT:
    #   min_R: proxies of faces, f_num * 1
    #   proxy_cluster: cluster of proxies, {proxy_id: []}
    @timed('vsa')
    def iteration(self, visualize=False, *, verbose=True):
        log = print if verbose else lambda *args, **kwargs: None
        if self.f_num == 0:
            return np.empty(0, dtype=int), {}
        if self.proxy_num < 1 or self.max_iters < 1:
            raise ValueError('VSA proxy_num and max_iters must be positive')
        target = min(self.f_num, max(self.proxy_num, len(self.partition.components)))
        assignments, errors = [], []
        seeds = None
        previous = None
        for iteration in range(self.max_iters):
            if seeds is None:
                current, seeds, furthest = self.partition.initial_partition(
                    1, self.norme, return_furthest=True
                )
            elif furthest is not None:
                # The previous solve already found the next seed. Reusing it
                # avoids growing the same unchanged seed set a second time.
                seeds = [*seeds, furthest]
                current, furthest = self.partition.region_growing_triangle_initialized(
                    np.asarray(seeds), self.norme, find_furthest=True
                )
            center, normal = self.proxy.new_proxy(current, len(seeds), self.norme)
            error = float(self.distance.distance_error(current, center, normal, self.norme))
            if not np.isfinite(error):
                raise ValueError('VSA produced a non-finite error')
            assignments.append(current.copy());errors.append(error)
            self.last_proxy_count, self.last_error = len(seeds), error
            # log(f'[Iteration {iteration+1}/{self.max_iters}] Error: {error}')
            if visualize:
                face_colors = colors[current % len(colors)]
                mp.plot(self.v, self.f, c=face_colors[0] if len(face_colors) == 1 else face_colors,
                        shading={'wireframe': True})
            if error <= np.finfo(float).eps or len(seeds) >= target:
                break
            if previous is not None:
                delta = abs(error - previous)
                relative = delta / max(abs(previous), np.finfo(float).tiny)
                if relative < self.iter_diff_radio_threhold and delta < self.iter_diff_threhold:
                    break
            previous = error
        best_id = int(np.argmin(errors))
        best = assignments[best_id]
        self.last_proxy_count, self.last_error = len(np.unique(best)), errors[best_id]
        if visualize:
            face_colors = colors[best % len(colors)]
            mp.plot(self.v, self.f, c=face_colors[0] if len(face_colors) == 1 else face_colors,
                    shading={'wireframe': True})
        return best, self.partition.partition_to_cluster(best)

    def write_proxy_cluster(self, proxy_cluster, proxy_cluster_file):
        _write_proxy_cluster(proxy_cluster.values(), proxy_cluster_file)

@timed('pre_split')
def pre_split(v, f, use_vsa=False, visualize=False, visualize_part=False, *, verbose=True,
              feature_angle_degrees=82.5, primitive_fit_threshold=.9):
    """Feature regions; optional standalone fitting/VSA, with gated diagnostics."""
    log = print if verbose else lambda *args, **kwargs: None
    f_center = np.mean(v[f], axis=1)
    f_normal = igl.per_face_normals(v, f, np.array([1., 0., 0.]))
    f_normal = np.asarray(f_normal).reshape(-1, 3)
    length = np.linalg.norm(f_normal, axis=1, keepdims=True)
    f_normal = np.divide(f_normal, length, out=np.zeros_like(f_normal), where=length > 0)

    if not 0 < feature_angle_degrees < 90:
        raise ValueError('feature_angle_degrees must lie between 0 and 90')
    if not 0 < primitive_fit_threshold < 1:
        raise ValueError('primitive_fit_threshold must lie between 0 and 1')
    threshold_convexity = np.cos(feature_angle_degrees * np.pi / 180)


    splited_f, convex_count, concave_count = split_feature_regions(
        v, f, f_center, f_normal, threshold_convexity, visualize=visualize
    )
    log(f'convex edges: {convex_count}, concave edges: {concave_count}')
    log(f'{len(splited_f)} regions')

    if not use_vsa:
        clusters = [np.asarray(region, dtype=int) for region in splited_f]
        face_color = np.ones((len(f), 3))
        for region_id, face_ids in enumerate(clusters):
            face_color[face_ids] = colors[region_id % len(colors)]
            if visualize_part:
                cur_v, cur_f = get_submesh(v, f, face_ids)
                mp.plot(cur_v, cur_f, shading={'wireframe': False})
        if visualize:
            mp.plot(v, f, c=face_color[0] if len(face_color) == 1 else face_color,
                    shading={'wireframe': False})
        return clusters, list(range(len(clusters))), face_color
    
    clusters = []
    region_cluster = []

    for i in range(len(splited_f)):
        region_f = np.array(splited_f[i])
        

        cur_v, cur_f = get_submesh(v, f, region_f)
        
        if visualize_part:
            log(f'region {i}')
            mp.plot(cur_v, cur_f, shading={'wireframe': False})
        
        if cur_f.shape[0] == 1:
            log('planar')
            clusters.append(region_f)
            region_cluster.append(len(clusters) - 1)
            continue
        
        surface = SurfaceFitter(cur_v, cur_f, threshold=primitive_fit_threshold)
        # Coarse seeds must not bypass VSA by accepting a flexible extrusion.
        result = surface.fit(np.arange(len(cur_f)), allow_spline=False)
        if result['type'] != 'Others':
            log(f"{result['type']}: {result['fit_rate']}, {result['params']}")
            clusters.append(region_f)
            region_cluster.append(len(clusters) - 1)
            continue

        if use_vsa:
            # Standalone pre_split uses the same staged acceptance as the
            # hierarchical entry, rather than returning every raw VSA shard.
            from patch_graph.patch_mesh import PatchMesh, BorderType
            trial_mesh = PatchMesh(cur_v, cur_f, {0: list(range(len(cur_f)))})
            trial_mesh.graph.nodes[0].update(result, fitted_version=0)
            trial = BorderType(trial_mesh, visualize=False, verbose=verbose,
                               visualize_selection=False)
            trial.refine_unfitted_patches(visualize=visualize, max_proxies=50, max_iters=50)
            raw_region_id = len(clusters)
            for faces in trial_mesh.patch2f.values():
                f_id = np.asarray(faces, dtype=int)
                clusters.append(region_f[f_id])
            region_cluster.append(range(raw_region_id, len(clusters)))
        else:
            clusters.append(region_f)
            region_cluster.append(len(clusters) - 1)

    
    face_color = np.ones((f.shape[0], 3))
    for i in range(len(clusters)):
        cur_color = colors[i%500]
        for f_id in clusters[i]:
            face_color[f_id] = cur_color
    if visualize:
        mp.plot(v, f, c=face_color, shading={"wireframe": False})
    return clusters, region_cluster, face_color
