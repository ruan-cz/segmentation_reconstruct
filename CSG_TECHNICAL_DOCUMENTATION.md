# MeshSegment CSG 重建技术文档

## 2026-12-17 草图表达：现状与待办

现行 [select_sketch_expression](csg/csg_core/sketch_expression.py) 的 quality 分支直接返回原 IR。compact 用参考网格包围盒对角线作为简化尺度，调用 _compact_sketch；参考体未闭合、没有候选或评分不足时保留原 IR。源网格、原 IR、候选 IR 共用联合包围盒。在 48 和 96 两个分辨率上，源 IoU 降幅及 1 − IoU(候选, 原 IR) 均不得超过 max_iou_loss（数值余量 1e-12）。这是整体验收预算，不是邻接曲线相似度阈值。

待实现：从两套 test/00024792/csg.json 核对 extrusion sketch 分段，参考 surface 合并方法，反复重拟合相邻段，直到没有可接受的合并。quality 要求质量不下降；compact 允许小幅下降，局部阈值尚未标定。后续需检查闭环首尾、保留尖角、累计误差和合并前后段数及质量。尚未实现或验证，现有 33 件 × 2 主表不能作为新算法结果。

> 本文档描述从分割后的三角网格（segmented PLY）到 CSG IR、SCAD、STEP 与 OBJ 的技术流程。
> 依据当前代码核实整理（`csg/graph_construct.py`、`primitive_fitting/fitting.py`、`primitive_fitting/geometry_primitive.py`、`csg/csg_core/`、`csg/csg_reconstruction.py`、`csg_process.ipynb`）。
> 2026-12-13 静态核对 HEAD `2d3b85e` 与当前工作区。跨组件支撑复核见第 10.10 节，新版圆角、沉孔和正式几何导出回归见第 10.11 节，逐件来源见 [实验归档](experiments/baseline.md)。

---

## 1. 总体流程

```text
segmented PLY（面片带 RGB segment 颜色）
  │
  ├─ [Step 1] 网格读取与 segment patch 提取        csg/graph_construct.py
  ├─ [Step 2] 单 patch primitive 初步拟合           primitive_fitting/fitting.py + geometry_primitive.py
  ├─ [Step 3] patch 邻接图构造                      csg/graph_construct.py
  │
  ├─ [Step 4] primitive candidate 生成              csg_core/candidates.py
  │     ├─ transition patch 分类（fillet/chamfer）
  │     ├─ cube candidates
  │     ├─ polygon extrusion candidates
  │     ├─ spline extrusion candidates
  │     ├─ curved candidates（cylinder/cone/sphere/torus）
  │     └─ transition curved candidates（clip 后的 cone/torus）
  │
  ├─ [Step 5] ADD / SUBTRACT 分类                   csg_core/boolean.py
  ├─ [Step 6] Boolean hypotheses + beam search 选择  csg_core/boolean.py
  ├─ [Step 7] INTERSECTION 关系推断 + CSG IR 构建    csg_core/boolean.py
  ├─ 跨组件支撑复核与候选验收                     csg_core/shared_patches.py
  │
  ├─ [Step 8] 几何验证（surface + voxel）            csg_core/validation.py
  └─ [Step 9] 输出格式选择                          csg_core/export.py
        ├─ OpenSCAD 代码生成                       csg_core/openscad.py
        ├─ STEP B-rep 构建与写入（可选 OCP）         csg_core/step.py
        └─ B-rep 三角化及 OBJ 回读                  csg_core/mesh.py
```

支持的 primitive 类型：`CUBE`（含旋转 cube）、`CYLINDER`、`CONE`、`SPHERE`、`TORUS`、`INNER_TORUS`（向内圆角的实体）、`EXTRUSION`（多边形线性拉伸）、`SPLINE_EXTRUSION`（B 样条轮廓拉伸）。
支持的 Boolean 节点：`UNION`、`DIFFERENCE`、`INTERSECTION`、`EMPTY`。

整个流程不依赖神经网络，全部基于解析几何与图算法：最小二乘拟合、协方差特征分解、图分割/区域生长、包含性查询、beam search、体素近似验证。

---

## 2. Step 1：网格读取与 segment patch 提取

**文件：`csg/graph_construct.py`**

### 2.1 网格读取

- 入口 `_load_triangle_mesh()`，支持文件路径或已有 `trimesh.Trimesh` 对象。
- 使用 `trimesh.load_mesh(path, process=False)`，**刻意关闭 trimesh 的自动处理**，以保留原始 vertex/face 索引——后续每个 patch 必须用 `face_id` 回指输入模型。
- 若读取结果为 `trimesh.Scene`，用 `trimesh.util.concatenate` 合并其中所有 geometry。
- 强制校验输入必须是三角网格。

### 2.2 按 face color 提取 segment

- `_face_labels()` 读取 `mesh.visual.face_colors[:, :3]`，用 `np.unique(labels, axis=0)` 按唯一 RGB 值对面片分组，每组即一个 segment。
- `_extract_segment_patches()` 对每组面片收集全局 vertex ID，用 `np.unique(..., return_inverse=True)` 建立 patch 局部子网格（默认 `merge_vertices=False`，避免无意的拓扑改动）。
- 每个 patch 的 `metadata` 保存：
  - `patch_index`：算法内部使用的稳定顺序 ID（不依赖 RGB label 数值）；
  - `segment_label`：RGB 颜色，仅作辅助信息；
  - `face_id` / `source_face_ids`：该 patch 在输入 mesh 中的原始面片索引。
- `min_faces` 参数可过滤过小 segment。

---

## 3. Step 2：单 patch primitive 初步拟合

**文件：`csg/graph_construct.py`（`fit_patch_primitives` / `identify_patches`）、`primitive_fitting/fitting.py`、`primitive_fitting/geometry_primitive.py`**

这一步回答的问题是："单个 patch 是否接近某种解析曲面？"——注意它与后续 candidate 阶段"哪些 patch 应组合成同一个完整实体"是两层不同职责。

### 3.1 PrimitiveFitting 预计算

`primitive_fitting.PrimitiveFitting.__init__()` 先验证有限坐标、整数/范围索引和预计算属性，再由 NumPy 叉积计算面法向/面积；相邻面叉积累加得到面积加权顶点法向，面中心为 `mean(v[f], axis=1)`。单三角形及其向量/标量属性规范为 `(1,3)` / `(1,)`，退化面不虚构法向。预计算参数顺序保持 `(v, f, f_normal, f_center, f_area)`。

共享层支持 `f=None` 点云入口和可选 `v_normal`，缺省点云法向由多尺度 PCA 估计；CSG 仍传 mesh。非法输入抛 `ValueError`；低层数值类合法失败仍可返回固定维度NaN向量。2026-10-21核对：`PrimitiveFitting.fit_*`公开wrapper外层保留`(rate, params)`，params现为`FittingParameters`命名字典，含type/valid；旧切片/NumPy视图继续兼容。完整样条须用`as_dict()`保存，不可只序列化其方向视图。完整字段及失败检验见Seg文档6.1，勿把wrapper与下表低层数值类混淆。

### 3.2 各类型底层拟合器

有效 patch（有面片、顶点 ≥ 3、存在非退化面）会依次调用 6 种 fitter，**每种结果都存入 `fits` 字典**而不只保留最优者；某类拟合抛异常或返回非有限值时，仅将该类 `fit_rate` 置 0 并记录 `error`，不中断整体流程。退化 patch 直接返回 `type="invalid"`。

| 拟合类型 | 底层实现 | 核心技术 | inlier 阈值 |
|---|---|---|---|
| plane | `Plane.fit` | 居中点 SVD 求平面法向，几何残差与面法向检验 | 距离 ≤ 1e-2·patch 对角线（有机器精度下限）；面法向夹角 ≤10° |
| cylinder | `Cylinder.fit` | 法向/点 PCA 轴候选、代数圆初值，局部尺度下联合优化轴/圆心/半径，解析 Jacobian | 距离 ≤1%·patch 对角线，法向夹角 ≤20° |
| sphere | `Sphere.fit` | 中心化/尺度归一后代数初值与 soft_l1 几何优化，映回世界坐标 | 距离 ≤1%·patch 对角线，法向夹角 ≤20°；全模型半径过滤见 3.3 |
| cone | `Cone.fit_on_all_points` | 切平面 apex、母线方向协方差轴与几何多初值；联合优化、解析 Jacobian/单位轴/正向域；排除 apex 未定义法向与参数边界解 | 距离 ≤1%·patch 对角线，正向域及法向夹角 ≤20° |
| extrusion | `Extrusion.fit` | 不减均值的法向矩阵零空间，检验过原点大圆 `n·axis=0`，至少两个独立法向；仅返回方向 | abs(n·axis)≤0.05，命中率 >0.9 |
| spline_extrusion | 复用 `Extrusion.fit` | 当前与 extrusion 同实现；真实样条轮廓在 candidate 阶段由边界环恢复 | 同 extrusion |

注：共享 `PrimitiveFitting.fit_torus` 支持环形环面的多初值/联合优化与法向验证，至少9点、`R>r>0`；CSG初步patch methods仍未启用torus，candidate阶段使用独立环面拟合器。低层数值参数维度/公开别名保留，wrapper命名格式以6.1接口为准。早期CSG图构建/重建30 passed（110.15秒）及100点云数据属于历史，本次仅同步共享契约说明，未重跑CSG/Boolean/STEP或重生成附件。

周期B样条轮廓、边界环和挤出参数辅助逻辑已抽取至`primitive_fitting/spline_extrusion.py`，`csg/csg_core/candidates.py`从此导入，与Seg共用；CSG本表初筛的`Extrusion.fit`仍只给方向，candidate阶段恢复完整周期轮廓。Seg的`fit_extrusion/fit_spline_extrusion`则返回完整开/周期轮廓表面，方向假设单独使用`fit_extrusion_direction`。该复用不改变CSG候选/布尔阶段的职责，也不表示已完成Seg到CSG的实体adapter。

最终 patch 的 `type` 由 `_select_best_fit()` 决定：先取 fit rate 最大者；若多个类型 fit rate 持平（≈1.0），按 **RMS 残差**（`_fit_residual_errors()`，按 patch 尺度归一）打破平局——只有残差显著更小（< 0.5×）的类型才能胜出，干净平面因此保持 plane 类型。这对薄环面（螺纹）至关重要：锥面/柱面薄环由于绝对 inlier 阈值宽松都能拿到 plane fit 1.0，只有残差能区分锥面（cone 残差≈0）与平面近似（残差≈环高的一半）。由于 `fits` 保留了全部结果，candidate 阶段仍可读取其他类型作为 seed。

### 3.3 sphere 半径后处理

`prepare_patch_graph()` 末尾调用 `_enforce_model_fit_bounds()`：sphere 拟合半径超过 `maximum_sphere_radius_ratio`（默认 1.0）× 模型 bbox 对角线时，将该 sphere fit 置 0、记录 `rejected_reason="radius_exceeds_model_scale"`，并在原最优类型为 sphere 时改选次优。这防止近似平面的 patch 被拟合成虚假大球。

---

## 4. Step 3：patch 邻接图构造

**文件：`csg/graph_construct.py`（`_build_patch_adjacency`）**

1. `_face_patch_map()` 建立原始面片 → patch 的映射，并校验各 patch 的 `face_id` 不重叠；
2. `_mesh_edge_faces()` 枚举每个三角形的三条无向边，建立 edge → incident faces 映射；
3. 一条边的两侧面片属于不同 patch 时，形成一条 graph edge，记录：
   - `v` / `boundary_v`：原始网格上的两个端点坐标；
   - `length`：边长；
   - `dihedral_angle`：分别取两个 patch 在该边邻域内**所有邻接面法向的均值**（`_patch_normal_on_edge`），计算 `arccos(clip(|dot(n0, n1)|))`，范围 [0, π/2]——取绝对值使其与面片 winding 方向无关；
4. 同时更新两侧 node 的 `boundary_edges` 与 `neighboring_patches`。

一体化入口 `prepare_patch_graph()` 顺序执行：读取网格 → 提取 patch → 初步拟合 → 构造邻接 → 合并拟合结果与图记录，返回 `(mesh, patches, results, patch_graph)`。这是 notebook 与测试的标准预处理入口。

---

## 5. Step 4：primitive candidate 生成

**文件：`csg/csg_core/candidates.py`**

统一入口 `generate_primitive_candidates(results, graph, include_torus=True, min_seed_rate=0.55, include_spline_extrusion=True)`（类接口 `PrimitiveCandidateGenerator`），执行顺序：

```text
classify_transition_patches          # 标记圆角/倒角 patch
→ generate_cube_candidates
→ generate_extrusion_candidates
→ generate_spline_extrusion_candidates
→ generate_curved_candidates         # CYLINDER / CONE / SPHERE [/ TORUS]
→ generate_inner_torus_candidates    # 低柱面拟合率的向内圆角
→ generate_transition_curved_candidates
→ generate_planar_notch_cutters      # 圆柱弦切面盒形刀具
→ generate_pocket_floor_cutters      # 凹槽围出的中心柱刀具
→ _filter_mixed_orientation_extrusions # 剔除同时解释内外朝向面片的伪拉伸体
→ 按 (primitive_type, patch_ids, transition) 去重
→ 按 confidence 降序、fitting error 升序排序
```

输出统一为 `PrimitiveCandidate` dataclass：`primitive_type / parameters / patch_ids / fitting_error / confidence / operation / metadata`。

### 5.1 transition patch 分类（圆角/倒角）

`classify_transition_patches()` 在生成主 candidate 前先标记过渡面：

- `FILLET_OR_CHAMFER`：低质量 sphere patch（径向方向协方差最小/最大特征值之比 < 0.03，即 surface quality 不足的条带）；
- `CHAMFER`：小 plane patch（面积 ≤ 0.35 × 邻居面积中位数，且有曲面邻居）；与曲面邻居的共享边界夹角还须小于 75°，避免把垂直于槽壁的平面槽底误标为倒角。

这些 patch 不参与标准 candidate，而由 5.6 的 transition curved candidate 单独处理。

### 5.2 Cube 重建

Cube 重建**不是**寻找三对相对面、也不要求六个面齐全。核心流程：

```text
plane 法向聚类 → 局部正交坐标系假设 → plane 表面转换到局部坐标
→ 图兼容 region growing → 几何约束校验 → 不相交图划分
→ 从 region bounds 恢复 cube 几何
```

**局部坐标系推断（`_infer_cube_coordinate_systems`）**：

- 用法向面积加权贪心聚类（容差 12°）得到主方向簇；
- identity frame 始终作为 axis-aligned 假设参与评分（保证 axis-aligned 情形不被推翻）；
- 从两组近似正交法向构建前两轴，**Gram-Schmidt 正交化**第二轴，叉积得第三轴，det < 0 时翻转以保证右手系；
- 此外还从**原始法向对**直接构造局部 frame，要求 inlier 面积占比 ≥ 0.12（服务于多旋转块装配体），最多保留 `max_frames=8` 个 frame；
- 按所有 plane 法向与三轴的对齐程度（面积加权）计算 frame score，`_rotation_equivalent`（容差 3°）去除旋转等价 frame。

**plane 表面转换（`_local_plane_surfaces`）**：每个 plane patch 转到候选 frame，记录所属 axis family、支撑位置、局部 AABB、normal error、面积。法向用绝对对齐值，对输入 winding 稳健。

**兼容性检查（`_cube_patch_compatibility`）**：

- 必须有非零公共边界长度；
- 同方向 patch 须接近同一支撑平面（可合并，处理一个 cube 面被分割成多个 patch 的情形）；
- 不同方向 patch 须在剩余公共轴上有切向重叠；
- 二面角接近 90° 是**软性 score 惩罚**而非硬约束：`score = 2 + log1p(boundary_length) − 0.5·angle_error`。

**有效 region 校验（`_valid_cube_region`）**：region 非空、三个局部尺度非退化、每个 axis family 聚类后支撑位置 ≤ 2、每个 patch 位置必须贴近 region 包围盒边界。这允许 3/4/5 面可见的不完整 cube，同时排除"同一轴三个支撑面"或"patch 位于盒内部"等错误扩张。

**不相交图划分（`_partition_cube_surfaces`）**：对每个可用 patch 作为 seed 做 region growing，只从图邻居中加入兼容 patch，每次加入前做增量几何校验；已有 ≥2 个方向后，限制同方向 patch 对切向范围的无依据扩张；比较不同 seed 结果，优先选择 node 多且 `_cube_region_score`（综合 node 数、表面积、内部共享边界长、normal error）高者；确定后从候选集移除，对剩余图重复。输出的 partition 是严格的——不同 cube region 不共享 patch。此外，**落败的 seed trial 也作为备选 region 输出**（跳过完全被胜者覆盖的 trial）：当共面 patch 被更大的相邻 region 吸走导致正确 region 尺寸落败时（例如横梁的平齐侧面同时属于相接的斜臂），正确结构仍能以候选身份进入全局 beam search 裁决，而不是被贪心的尺寸排序永久淘汰。

**几何恢复（`_cube_candidate`）**：从 region 在局部 frame 的总 bounds 恢复 center/size/rotation；Euler 角由 `_matrix_to_euler_xyz`（arcsin/arctan2）给出，供 OpenSCAD 使用。`fitting_error = 平面到盒边界距离误差 + normal error`，`confidence = exp(−8·err) · frame_score · min(1, len/3)`。其他参数：`min_patch_count=3`、plane seed `fit_rate ≥ 0.8`、要求覆盖至少 2 个 axis family。

### 5.3 多边形拉伸（EXTRUSION）重建

处理 cube/cylinder 等无法表达的"多边形平面拉伸体"。

1. 选取高质量 plane patch（fit_rate ≥ 0.8），按 patch 图做 **BFS 连通分量拆分**；分量 < 3 个 patch 拒绝；
2. **多轴假设**（`_extrusion_axis_hypotheses`）：一个 plane 连通分量可能同时包含多个不同轴的棱柱（例如凸台侧壁与槽壁通过 cube 面连通），因此不再只取全局最优轴。轴假设来源为法向协方差**最小特征向量**（`eigh`）+ 任意两非平行法向的叉积，按（法向多样性，侧面积数，−残差）评分并按 12° 聚类去重，返回所有受支持的轴；`_extrusion_axis_from_normals` 是取最优轴的兼容包装；
3. **侧面带拆分**：对每个轴取法向 ⊥ 轴（< 15°）的 patch，再按 patch 图拆成连通侧面带（≥3 个 patch），每条带单独拟合——同一个轴向上互不连通的棱柱（凸台环与槽）各自成 candidate；
4. **轮廓恢复**（`_fit_extrusion_group`）：建立垂直于轴的 2D 正交基，投影侧面顶点到轮廓平面，用 `scipy.spatial.ConvexHull` 求二维凸轮廓，`_simplify_polygon` 删除近共线顶点（容差 1e-4×scale）；全部侧顶点投影到轴上取 `[min, max]` 得 extent；
5. **侧面-轮廓一致性**：迭代剔除顶点不落在轮廓边界上的"侧面"（>50% 顶点距边界 ≤ 2%·profile_scale 才保留），并重新计算 hull——防止"凸台所附着的 cube 面"这类位于 hull 内部的平面被当作棱柱侧壁而撑大轮廓；若**超过一半的原始侧面被剔除**则整体拒绝（螺纹这类"轮廓投影恰好是 screw 剪影"的情形，只有剪影顶/底边缘的 patch 会幸存，并非真实棱柱）；
6. **端盖识别**：法向与轴平行（cos ≥ 12°）、顶点贴近端面（≤ 3%·height）、且投影在轮廓内（`_point_in_polygon` ray casting + 近边界容许）的 patch 记为 `cap_patch_ids`；
7. **端盖对驱动棱柱**（`_cap_pair_extrusion_candidates`）：槽/凹槽常只露出两个端面加少量侧壁，侧面驱动路径（≥3 侧面）无法触发。两枚**平行（≤20°，轴取两法向符号对齐后的均值以抵消拔模）、面积相近（≥0.5×）、互不相邻、轴向站位不同、投影轮廓重叠 ≥50%、且有共同平面侧壁相邻**的 plane patch 定义一个棱柱：端盖轮廓即 profile，端盖对为 caps。侧面同样须经轮廓边界一致性过滤，轴残差同样受 `maximum_error` 门槛限制；
8. **防与 cube 重复**：矩形轮廓（原始 hull 顶点数 = 4）且关联 patch 面积占全部 plane patch 面积 > 0.8 时拒绝；此外在 `generate_primitive_candidates` 汇总后，由 `_drop_cube_covered_rectangles` 丢弃：与某个 cube candidate 的 patch 面积重叠 ≥ 0.9 的矩形 extrusion，以及**表面约一半以上落在 cube 面上（≥0.45）的端盖驱动棱柱**——大矩形实体统一交还给 cube 重建；
9. **质量门槛**：`maximum_error=0.05`，轴残差（法向与轴的平均 |dot|）超过即拒绝——剔除把"法兰顶面 + 倒角面"混作侧壁的伪棱柱；其他拒绝规则：最大侧面积占比 > 0.95 拒绝；侧面数 ≥ 10 且非矩形且 hull 顶点数 > 8 拒绝（防止吞并多特征装配体）；拟合中的 `scipy.spatial.QhullError`（退化共面点集）按失败处理。
10. **面片朝向一致性**：汇总候选时，逐个面片比较观测法向与拉伸体预期法向。若强正向（点积 ≥ 0.8）和强反向（≤ −0.8）的面片各占候选面积 ≥ 8%，则剔除该拉伸体。一个布尔操作无法同时把模型外表面和凹槽内壁解释为同一实体；`00140982` 中连接顶部大平面和两个六角槽底的两条伪拉伸体因此被排除，两个六角槽仍作为 SUBTRACT 拉伸体保留。

**轮廓范围。** 上述基于 patch 的普通候选用凸包近似轮廓，凹角或孔可能被填平。ABC 批跑另有从源网格恢复凹轮廓和孔的复核路径，见第 10.9 节。

**同形缩放的拔模拉伸（`DRAFTED_EXTRUSION`）。** 端盖路径可用两端盖及贯通侧壁拟合平截体。`_fit_drafted_cap_pair` 要求焊接后为单一封闭正体积壳，每个面片贴合外向支撑平面，全部壳顶点位于所有平面的内侧，且这些半空间能独立围成与原壳体积一致的凸体。由两平行端面的对应顶点验证轮廓存在同一正比例缩放与平面内平移后，以 `polygon`、`extent`、`top_scale`、`top_offset` 表示。OpenSCAD 使用带 `scale` 的 `linear_extrude`，STEP 用已验证的凸体半空间构造，IR 支持边界框与占据查询。只通过凸体认证时可保留带支撑裁剪的盒体候选。普通等截面拉伸继续走原路径。

三角截面的 `00003194` 在已归档验证中得到 `DRAFTED_EXTRUSION`，固定域 IoU 与边界正确率均为 1.000。该表示支持平行、同形并按高度线性变化的凸截面。任意轴和不同形状间的一般放样仍搁置。

**带锥度的刀具端面**：端盖对驱动候选仍以固定方向棱柱作为母体，但若观测端面的法向与拉伸轴存在 0.1°–20° 的偏差，IR 后处理会用两端观测平面半空间裁剪棱柱，保留锥度。该约束可表示渐变厚度的十字槽，不需要将错误固定厚度通过扩大槽体来补偿；仍不是任意放样曲面重建。

### 5.4 样条拉伸（SPLINE_EXTRUSION）重建

针对侧表面为自由曲面的拉伸体：

- 选取 `SPLINE_EXTRUSION` 拟合率 ≥ 0.82 且解析曲面拟合率 < 0.82 的 patch 作为侧面种子；
- 按拉伸轴（8° 容差）聚类分组；
- **平直侧面段吸收**（`_grow_planar_spline_sides`）：自由轮廓中的直线段会被分割成 plane patch 而被种子规则排除；将满足 plane 拟合 ≥ 0.8、spline 拟合 ≥ 0.82、法向 ⊥ 轴（< 15°）、且轴向范围不超出组 extent ±10% 的相邻平面 patch 迭代并入侧面组，保证轮廓完整；
- `_mesh_boundary_loops` 提取 patch 边界环；`_spline_profile_loop` 只接受位于 extent 端面附近、且**二维跨度不超过侧面组跨度 1.3 倍**的环（否则退回任意环）——防止选中"凸台所附着的整面 cube 面"的外轮廓；
- `_fit_periodic_bspline` 用 `scipy.interpolate.splprep`（`per=True`，平滑量 = n·(2e-3·scale)²）拟合**周期 B 样条轮廓**，并输出拉伸曲面的控制网参数；
- **cap 轮廓包含校验**：cap patch 顶点投影到轮廓平面后，须 ≥90% 位于样条轮廓内或贴近边界（≤ 2%·profile_scale），否则从 `cap_patch_ids` 剔除——防止整面支撑面被吞为 cap 并与 cube candidate 冲突。

**参数与实际求值的区别**：候选保存周期三次非有理 B 样条的 `spline_degree`、`spline_knots`、`spline_control_points`，以及次数为 `[3,1]` 的拉伸侧面 `surface_control_net`；这些字段进入 CSG IR。与此同时，轮廓默认等参数采样 160 点，作为 `polygon` 供包含性查询和 OpenSCAD 导出使用，二者并不直接求值连续样条。当前每个候选只选一个边界环，未保存外环/内孔环集合；孔需由独立减法实体表达。固定方向的样条拉伸不代表任意双参数自由曲面。

参数说明、规范化曲面公式和 STEP/IGES/BRL-CAD/POV-Ray 等格式对比见本文第 10.1、10.2 节。

### 5.5 曲面 primitive 拟合（cylinder / cone / sphere / torus）

`generate_curved_candidates()`（`min_seed_rate=0.55`、`maximum_error=0.04`）先对兼容 patch 分组，再对每组做整体非线性拟合。

平面种子分数在 0.5–0.8、且参数完整时，额外核实所有顶点到拟合平面的最大距离是否 ≤ `1e-5·patch 对角线`；满足则在 CSG 查询层视作可靠平面，不改写上游原始拟合结果。这样可保留顶点精确共面、但薄三角形法向评分较低的侧面。

普通圆柱候选若半径大于模型对角线则拒绝，防止近乎平面的窄曲面产生远心大半径实体。对已有圆柱，若邻接轴对齐平面覆盖完整柱高、全部观测柱面点位于保留侧、平面点位于圆柱内，则将平面作为 AABB 侧向约束，并关联对应面片；该规则恢复圆盘被四个平面削边的外形，部分高度的弦切槽仍由独立刀具处理。

**采样（`_sample_patch_points`）**：按稳定 `patch_index` 合并多 patch 的顶点与顶点法向，均匀下采样限点数，可选返回每个采样点的来源 patch ID（extrusion 侧/端面法向分类依赖它）。

**分组（`_curved_patch_groups`）**：

- CYLINDER / SPHERE 用 union-find 全对合并，可拼接参数一致的非相邻 patch。圆柱种子的拟合率至少 0.8 时，以面积加权的面法向径向分量识别内外壁，其绝对值至少 0.8 才记为强方向。合并簇保留已知朝向，禁止相反方向的簇合并，即使中间存在无可靠朝向的碎片。薄壁件因此可分别保留外壁和内孔。
- CONE / TORUS 仅沿图邻边扩张，torus 额外生成"边对"小假设组；
- TORUS 种子除旧球面类型外，还纳入拟合率 < 0.82 的柱面/圆锥面，并生成单面片假设；多面片环面误差须 ≤ 1e-4，防止将不同圆角拼成一个母面。环面以观测区间裁剪；若接近世界轴且周向最大未观测角间隙 < 90°，只保留轴向裁剪，补全遮挡区域的回转母面，避免横向观测缺口形成假端面或孤立小体。
- 配对容差：sphere 中心/半径差 ≤ 0.15r；cylinder 轴 12°、半径差 ≤ 4%、轴向区间间隙 ≤ max(0.005·scale, 0.10·r)——计算投影前先将两条 seed 轴的**符号对齐**，否则两段相距很远的同轴段可能因轴符号相反而虚报零间隙；cone 轴 15°、角差 8°、apex 距 ≤ 0.1·scale。

**各类型拟合技术**（全部以 `scipy.optimize.least_squares` 做联合非线性优化，残差按模型尺度归一化为 RMS）：

| 类型 | 初始化 | 优化变量 | 备注 |
|---|---|---|---|
| cylinder | 法向矩阵最小特征向量定轴；2D 投影 + 线性最小二乘拟合圆 | axis point、axis、radius（7 参数，max_nfev=400） | 点投影到轴得有限 extent |
| sphere | 线性 `lstsq` 解球心半径 | center、radius（max_nfev=300） | 见下方过滤 |
| cone | 法向切平面方程 `lstsq` 估计 apex；点协方差的 3 个特征轴经轴向中位数确定符号；radial/axial 中位数 arctan 定初始角（clip [1°, 80°]） | apex、axis、angle（max_nfev=500，角界 [0.5°, 85°]） | 对 apex 反方向的点加 penalty；轴向中位数恰为 0 时保留两个符号假设 |
| torus | 点协方差 + 法向协方差共 6 个轴假设；轴向/径向分解初始化 major/minor | center、axis、major/minor radius（max_nfev=600） | 要求 major > 1.05·minor 过滤退化 |

圆锥的径向残差和反向罚项作为独立残差进入求解，避免符号抵消形成伪低误差。有限锥体的轴向区间限定于正向域。一次候选生成中重复的原语拟合按拟合器与有序 patch ID 复用，候选边界框也在查询中缓存。预处理遇到超时继续上报，便于按阶段归类。

**Sphere 过滤**（两道）：

1. `_valid_sphere_fit`：半径有限为正、半径 ≤ 模型尺度、球心距模型中心 ≤ 2×模型尺度、bbox 与模型重叠——剔除近平面产生的超大半径假球；
2. `_sphere_surface_quality ≥ 0.03`：径向方向协方差最小/最大特征值之比，剔除 fillet 条带假球。**挽救规则**：浅球冠（如螺母球顶）的方向散布与 fillet 条带同样低，但其 torus 拟合会退化为 major_radius ≈ 0——若同一组点上不存在误差更小的有效 torus（`major > 1.05·minor`），则保留为球体，并用 `_sphere_cap_clip_bounds()` 加 `clip_bounds`：**只做轴向裁剪**——侧向球面本身跟随球顶轮廓，AABB 的方形截面会在球体并入圆台的区域灌入角部假体积；轴向边界延伸到"完全位于球冠下沿的体侧邻居 patch"（轮缘等）的位置，而不是切在球冠 patch 的下沿，使球顶实体并入下方主体。

**Cylinder/Cone 端盖附着**（`_attach_planar_caps`）：候选生成后对每个 cylinder/cone 候选收集平面端盖请求——要求 patch 自身类型为 plane、与候选侧面图相邻、法向与轴平行、顶点贴近 extent 端面且径向不超出该端半径；同一 patch 被多个候选请求时全部放弃（例如"立柱顶面与开孔端面"这类共享面保持未分配），无冲突的才并入 `patch_ids`。这使螺母底面、螺杆尖端圆盘等封闭面获得覆盖而不污染候选归属。

此外，若单 patch sphere 假设已被误差小于其一半的多 patch torus candidate 解释，则删除该 sphere。

`confidence = exp(−12·err) · mean(max(seed_rate, 0.25))`。

**向内圆角（`INNER_TORUS`）**：对单 patch 被初判为 `CYLINDER` 或 `CONE`、最佳拟合率 < 0.55、邻接高质量柱面且至少有两个邻居的区域，尝试环面拟合。要求环面误差 ≤ 0.01、管半径 ≤ `0.1·scale`、轴线与邻接柱面夹角 ≤ 8°、观测法向与环面管体外法向平均点积 < −0.8。邻接柱面半径可匹配环面主半径 `R`，也可匹配内侧半径 `R−a`（误差 ≤ `0.05R`）；若初判为 `CONE`，还要求环面误差 < 0.2 × 重新拟合的圆锥误差，以避免将真实倒角改成圆角。它表示短柱体减去圆管管体，横截面满足 `r ≤ R − √(max(0, a² − z²))`（`a` 为管半径）；轴向只覆盖观测圆角带并留极小连接余量。`00023582` 的 patch 24 初判为柱面；`00140710` 的 patch 2 初判为低质量圆锥，但其环面误差约 `5.6×10⁻⁵`，圆锥误差约 `0.0105`，支撑柱半径符合 `R−a`。该额外候选不改变原有区域扩散。

### 5.6 transition curved candidate（圆角/倒角母面）

`generate_transition_curved_candidates()` 对 5.1 标记的 transition patch 拟合**带裁剪边界（clip_bounds）**的 cone/torus 母面：

- `clip_bounds = patch bbox + 1e-4·scale padding`，使 candidate 只覆盖过渡区域而不无限延伸；
- cone 角度限 [3°, 78°]，torus 要求 major > 1.1·minor；
- `confidence = 0.25·exp(−10·err)`（低于标准 candidate，作为补充解释）。

#### 跨组件的解析圆角和沉孔

`refine_component_csg` 在截面包络或投影裁剪获得支持后，从源网格的端盖、截面环和分割确定的候选轴恢复局部几何。它沿用占据、法向两侧探针和共同域 IoU 门禁。高一致性的基础解走原路径。

- `RIM_FILLET_EXTRUSION` 用同半径的内缩端盖和近端盖截面确认整个拉伸边的圆角，保留识别到的孔或盲槽。STEP 在两圈端盖边上调用 OCCT 圆角；SCAD 按圆角截面细分。
- 拉伸 `profile_segments` 记录直线和三点定圆弧。STEP 优先构造解析圆弧边，精确布尔裁剪不稳定时可逐步回退到采样轮廓。SCAD 用圆心、半径和扫角生成圆弧，IR 的占据查询使用存储的采样轮廓。
- `REVOLVED_PROFILE` 跟踪同轴圆截面，拟合圆柱段与圆台段的分界。两个部分用一条子午轮廓旋转生成连续沉孔刀具，可在 STEP 里保留圆柱面和圆锥面。

STEP 导出记录求值后的 B-rep。任意三维边上的局部倒角仍需确认相邻支撑面、边链及倒角宽度。OBJ 优先直接三角化，需要时重试经过 STEP 回读验证的边界，并再次检查序列化后的 OBJ 水密性。[Notebook 33 件回归](experiments/baseline.md#212-解析圆角与沉孔的-notebook-配对回归)

### 5.7 圆柱弦切缺口刀具（planar notch cutters）

`generate_planar_notch_cutters()` 处理"圆柱被平行于其轴的平面削去一段弦"的缺口（D 形平面/盲槽）。这类缺口只露出一个小矩形面（有时加槽底面），现有生成器都无法触发：cube 需要 ≥3 个面且端盖面越界会被 `_valid_cube_region` 拒绝、extrusion 侧面驱动需要 ≥3 个侧面、端盖对驱动要求两枚全等端面。改为从圆柱参数与弦平面**解析构造盒形刀具**：

对每个 cylinder 候选，检查其侧面 patch 的图相邻 plane patch，满足全部条件才生成：

- 平面法向与圆柱轴平行（|n·axis| ≤ sin10°）；
- 平面到轴线的径向距离 < radius（是弦而非切线/外面）；
- patch 全部顶点位于圆柱内（径向 ≤ radius + 容差）且轴向不超出 cylinder extent（±5%）——排除"圆柱贴靠的大基体面"；
- patch 面积 ≤ 0.5 × 圆柱侧面积（缺口面远小于其所切削的柱面）。

刀具盒子：局部坐标系取 x' = axis × 弦面径向、y' = 弦面径向、z' = axis；y' 范围 [弦距, radius + 5%·r]（与圆柱求交恰好得到弦缺 segment）、x' 范围 [−√(r²−d²), +√(r²−d²)]、z' 取缺口面轴向范围（若抵达圆柱端面则延伸穿过）。相邻且被盒子包含（宽容差）的小 plane patch（如盲端槽底）一并并入 `patch_ids`。分类阶段由弦面法向反向 + 被圆柱完全包含判为 SUBTRACT。

### 5.8 凹槽围出的中心 pocket 刀具（pocket floor cutters）

`generate_pocket_floor_cutters()` 处理十字槽类凹陷的中心柱体：N 条槽臂棱柱（端盖对驱动棱柱，见 5.3）只覆盖槽臂区域，中心最深处的方柱（底面 patch + 四周槽壁内侧平面）不在任何棱柱轮廓内。检测：一个 plane patch（槽底）同时与 ≥2 个 extrusion 候选的侧面相邻、且这些棱柱的轴都垂直于槽底法向，则以槽底平面为底、各棱柱 cap 壁的内侧包络为侧界、棱柱顶部为顶，构造中心 cube 刀具。安全守卫：槽壁顶点必须（≥90%）位于槽底平面的同侧（空缺在槽底的一侧）；cap 壁包络必须与槽底 patch 的自身横向范围紧密一致（±30%）——防止普通大平面被误判为槽底。

### 5.9 cube 的边界平面截断（boundary-plane truncation）

`_truncate_cubes_at_boundary_planes()` 是候选生成后的后处理 pass：旋转条/臂类 cube 的可见面在相邻体的某面处齐平终止（例如穿过横梁的臂板与横梁底面齐平），但从 patch 恢复的盒子是完整长方体，其倾斜角部会越过该平面漏入空气。对每个 cube 候选，检查其成员 patch 的图相邻 plane patch 所 evidencing 的平面：

- 平面须世界轴对齐（|n| 主导分量 ≥ cos2°，clip_bounds 是 AABB 只能表达轴对齐裁剪）；
- 平面严格穿过 cube 的 AABB（在边界上的平面是 cube 自己的面，不处理）；
- cube 全部成员 patch 的顶点（容差外）**全部位于平面同侧**——若两侧都有表面证据，说明盒子合法地越过该平面（如插入另一体的 union 重叠），不裁剪。

满足则把 `clip_bounds`（初值为 cube 自身 AABB）在该轴向上收紧到平面位置。CUBE 的 `primitive_contains`/`primitive_bounds`/OpenSCAD 输出（`intersection() { cube; clip_box; }`）均支持 `clip_bounds`，与 transition 的裁剪共用 `_clip_shape`。

**浅角度切削面**：`_attach_oblique_cube_faces()` 在区域扩散完成后检查 cube 相邻、尚未归属的平面 patch。若其法向与 cube 某轴相差 2°–20°、与至少两个 cube 成员相邻、整个 patch 位于 cube 包围体内、cube 已有观测点均在保留半空间，且平面只切去 `5e-4·scale` 到 `0.05·scale` 深度的角部，则把该 patch 记为 cube 的 `clip_planes`。CSG 查询对每个平面执行半空间约束，OpenSCAD 使用足够大的旋转盒与 cube 求交；候选的 `patch_ids` 纳入该斜面。这样保留原有正交区域扩散，再处理其忽略的浅斜面。`00024448` 的 8 个约 10° 斜面分别裁剪四个 cube，每个 cube 两面。

### 5.10 通用几何查询

供 Boolean、validation、OpenSCAD 复用：

- `primitive_bounds(candidate)`：world AABB。cube 用 `abs(rotation) @ half_size`；cylinder/cone 用轴端点加径向范围；torus 用 `major+minor` 保守包围；extrusion 把 2D polygon 放回 world 基再加轴向 extent；支持 `clip_bounds` 裁剪。
- `_primitive_normals(candidate, points, point_patch_ids)`：按参数预测表面法向（cube 取最近局部面、sphere/cylinder/torus 径向、cone 径向与轴角组合、extrusion 取最近轮廓边 2D 法向、端面用 ±axis），用于判断观测法向朝向实体外部还是空腔内部。
- `primitive_contains(operation, parameters, points, tolerance)`：点包含性查询，是 ADD/SUBTRACT 分类、cutter 支持检查、INTERSECTION 推断、体素验证的共同基础；extrusion/spline extrusion 用轴向 extent 测试 + `_point_in_polygon` 二维 ray casting。

---

## 6. Step 5：ADD / SUBTRACT 分类

**文件：`csg/csg_core/boolean.py`（`classify_boolean_operations`）**

分类是**单 candidate 的一元属性**，综合三类证据而非只看法向：

1. **Orientation score**：对 candidate 对应 patch 采样 2500 点，计算 `mean(观测法向 · 预测法向)`。接近 +1 支持 ADD；接近 −1 提示 cavity/cutter 表面；接近 0 证据弱。
2. **Containment coverage**：对所有不共享 patch、orientation 不明显反向（> −0.2）、AABB 相交的其他 candidate，用 `primitive_contains`（容差 1e-4×模型尺度）检查当前 candidate 的表面采样点被覆盖的比例。
3. **Through-hole heuristic**：candidate 在 ≥2 个轴上严格位于容器内部、且在另一个轴上同时接触容器两侧边界时，判为穿孔 cutter 几何特征。

判定规则：`containment_coverage ≥ 0.9` 且（orientation < −0.2 或 through-hole）→ SUBTRACT（score += 0.5 + through_hole）；否则倾向 ADD。要求较高覆盖率是因为输入 winding 可能翻转、开放表面无可靠内外、拟合噪声会导致法向不一致。分类结果与各项分数写入 candidate metadata（`orientation_score / containment_coverage / through_hole_score / operation_scores / operation_confidence` 等），便于 notebook 调试。

---

## 7. Step 6：Boolean hypotheses 与 beam search 选择

**文件：`csg/csg_core/boolean.py`**

### 7.1 Hypotheses 生成

`generate_boolean_hypotheses()`（`relative_score_threshold=0.35`）：若次优 operation 的分数与最优足够接近，则同一 candidate 的 ADD/SUBTRACT 两种拷贝都进入搜索——分类阶段不永久锁死，给结构搜索保留纠错能力；次优拷贝的 confidence 按 `0.5 + 0.5·score/max` 打折。

### 7.2 追加约束

`_can_append_candidate()`：

- 新 candidate 不得与已选 candidate 共享 patch；
- ADD 可直接加入；
- SUBTRACT 必须被当前已选 ADD 几何支持：采样点被 ADD 覆盖 ≥ 0.9，或 cutter bbox 被某 ADD bbox 完整包含。
- 对凹圆角的 `CYLINDER` 刀具，若观测法向强烈朝内（orientation < −0.8）、至少 30% 的采样点落在已选 ADD 内、且其面片与这些 ADD 的面片相邻，也允许加入。圆角曲面可跨越两个母实体的拟合范围，不能要求其整个表面由其中一个母实体覆盖；这一放宽只用于此类有真实交叠和邻接证据的圆柱刀具。

这防止"减去一个与主体完全不相交的大球/柱"这类不改变几何但结构错误的结果。

### 7.3 选择评分

```text
score = patch_coverage（按 patch 面积加权）
      + 0.15 · mean_confidence
      − 0.40 · 面积加权 fitting_error
      − complexity_penalty · primitive_count
```

### 7.4 Beam search

`reconstruct_csg_tree()`（`beam_width=12`、`maximum_primitives=64`、`complexity_penalty=0.025`）：

1. 按 `covered_area · confidence` 排序 hypotheses；
2. 从空选择出发，逐层向现有状态追加一个兼容 candidate；
3. 对等价 candidate ID 集合去重；
4. 按 (coverage, score) 保留最优的 beam_width 个状态；
5. 覆盖率达 1 − 1e-9 或达到最大 primitive 数时停止；
6. 对最优选择调用 `build_csg_ir()`。

当前搜索为同一轮 beam 内的减法可追加性检查缓存两类中间值。刀具缓存最多保存 128 组采样点及容差，刀具与支撑体的包含掩码最多保存 1,024 组。跨状态复用同一对候选的掩码，仍按已有支撑体对刀具采样的覆盖率判断。定向复跑中 `00008866` 从 120 秒超时变为 114.04 秒完成，`00009690` 的 IR 与优化前相同且耗时变化很小。全量耗时与质量尚未复验。[复跑记录](experiments/abc0000_reconstruction/failure_analysis.json)

---

## 8. Step 7：INTERSECTION 推断与 CSG IR 构建

**文件：`csg/csg_core/boolean.py`**

INTERSECTION 不是单 candidate 的属性，而是**多个 ADD candidate 之间的关系**。

### 8.1 配对兼容性（`_intersection_pair_score`）

两个 ADD candidate 需同时满足：

1. 不共享 patch；
2. world AABB 存在真实正体积重叠；
3. 两组可见表面 patch 沿输入模型的实际边界相接——用 `scipy.spatial.cKDTree.query_ball_point` 检测共享边界顶点，**至少 2 个**（避免两个不相邻、仅拟合体重叠的 patch 被误判，例如两个独立球面 patch）；
4. 双向表面覆盖：A 的可见采样点大部分在 B 内、且 B 的大部分在 A 内，默认阈值 `intersection_coverage_threshold=0.85`。

### 8.2 多体 intersection（`infer_intersection_groups`）

不使用简单连通分量（A∼B、B∼C 不蕴含 A∼C），而采用 **clique 式扩张**：贪心选最优 pair 起组，新成员必须与组内**所有**已有成员两两兼容才能加入。

### 8.3 IR 构建（`build_csg_ir`）

1. 已选 candidate 分为 additive / subtractive；
2. additive 中推断 intersection groups，`_build_additive_ir` 将普通 singleton 与 intersection group 组成 base（组内 INTERSECTION、组间 UNION）；
3. transition candidate（clip 的 torus/cone）与其支撑 base primitive 组成 INTERSECTION 项并入 base——但若 clip 后的 transition 与支撑的包围盒**无正体积重叠**（例如恰好卡在两个 base 之间的轮缘带），求交会将其抹除，此时改为独立 ADD 项；
4. 多个 cutter 先组成 UNION，再生成 `DIFFERENCE(base, cutter_union)`；
5. **Additive restoration**：检查 additive candidate 表面是否被 cutter 大量覆盖（≥ 0.9），若是则将其从 base 移出，在 difference 之外重新 UNION 回去——即 `(base − cutters) + restored_parts` 而非 `base − cutters − parts`。覆盖率只在候选的**曲面侧壁点**上采样（不含附着的平面端盖点，端盖属于周围基体会稀释比例）。针对同轴 cylinder 的特殊情形（同轴 8° 内、cutter 半径更大、覆盖率 ∈ [0.5, 0.9)），还会把 cutter extent 重设为 additive candidate 端点在 cutter 轴上的投影，使本应等高的两圆柱高度对齐。

**局部布尔修正**：槽底中心盒刀具与其记录的相邻拉伸刀具在底部相接，但拉伸轮廓的内边界可能随高度外移。`_stitch_pocket_cutters` 只把这些已选刀具的内侧轮廓延伸到盒刀具侧面，并设置 `1e-4·scale` 的重叠；不改变可见外轮廓。`_overlap_coaxial_cutters` 对同轴、端面相接的阶梯孔圆柱刀具设置 `1e-5·scale` 的轴向重叠，消除导出布尔计算中的零厚度接缝。两者只改 CSG IR，不更改候选的 patch 归属。

**内凹圆柱圆角支撑体**：`_concave_cylinder_fillet_supports` 在所选 SUBTRACT 圆柱与所选 ADD 凸圆柱、ADD cube 的顶面均有面片邻接时，检查两圆柱共轴（≤1°）、截面圆外切（圆心距与两半径之和误差 ≤ `5e-4·scale`）、顶面经过凸圆柱轴、凹圆柱轴位于顶面外侧一个凹圆柱半径处。满足条件才计算两圆柱切点，并沿轴向、切点到凹圆柱轴的平面方向、顶面到凹圆柱轴的法向范围形成局部旋转盒；盒向相邻实体内重叠 `1e-4·scale`，但不越过支撑平面的轴向边界。至少 90% 的凹圆柱观测面片采样点须落入盒内。盒并入 ADD base 后，仍由原 SUBTRACT 圆柱裁剪；仅增加已验证的圆角母体积，不修改区域扩散、原候选及 patch 归属。

**加法实体接缝**：`_bridge_additive_cone_seams` 对同轴、半径在接缝处相等、几乎端面相接的圆锥和圆柱，将圆锥向圆柱内延长 `1e-5·scale`，并与圆柱半径约束求交；因此得到正体积重叠，却不在外侧留下径向凸边。`_join_inward_torus_supports` 对内圆角的内侧半径与支撑柱半径相等的情形，去掉圆角候选伸到柱体外端的微小轴向 padding，同时让支撑柱伸入圆角 `1e-4·scale`。这些操作只调整所选 CSG IR。`00141097` 的三处圆锥/圆柱接缝及两处圆角/柱体接缝按此规则处理，但此前只检查了加法体，未检查阶梯孔在局部法兰面上的刀具终点，因此仍可能出现薄封口。

**近同轴一致化**：在连接修正前，长且高质量的圆柱提供公共轴；若所选圆柱/圆锥/环面的轴夹角 ≤ 1e-4 rad、轴心投影位移 ≤ `1e-4·模型对角线`，仅在 IR 副本中统一轴和轴心。匹配的内圆角内半径与支撑柱半径一致化；不同平行孔的轴距远大于该门槛，保持独立。该处理修正独立拟合引入的近相切退化，实际误差仍由完整 IR 的占据及边界检查核实，候选原始拟合误差另行保留。

**凸环面与球冠连接**：仅当局部过渡环面与同轴圆柱的端点、外半径 `R+a` 匹配，且存在同轴球冠时，补入半径 R 的受支撑圆柱内芯，并将球冠在该圆角轴向带内限制于填实的外环面轮廓。普通独立环面不填孔。支撑体与过渡母面求交前还须覆盖其至少 85% 的观测点，单纯 AABB 有微小交叠不足以裁剪真实可见圆角。

**贯通孔端面**：当减法圆柱的观测侧壁在其轴向同时到达模型两端（误差 ≤ `1e-4·scale`），`_extend_through_hole_cutters` 将该刀具越过两端各 `5e-4·scale`。盲孔不满足双端条件，深度不变。`00025063` 的圆角修正把主体端面延长约 `1e-4·scale`，而原中心孔刀具仍止于观测端面，两端因此形成极薄封口；48–128 分辨率的 voxel IoU 约为 1 也无法揭示这一点。端面处的精确 `csg_contains` 采样现用于测试孔确实贯通。

**局部法兰孔口**：`_extend_cutters_at_additive_mouths` 查找减法圆柱侧壁的相邻平面；该平面须属于已选 ADD 体、法向沿刀具轴朝外、平面轴向站位与刀具端点相差不超过 `1e-4·scale`。满足条件时，仅在 CSG IR 中把对应端点向外延长 `5e-4·scale`。这覆盖位于模型整体包围盒内部的法兰孔口，同时保留由 SUBTRACT 面片表示的阶梯孔台肩和盲孔底面。`00141097` 的三个浅孔刀具越过 x≈30.1625 的法兰面，三个深孔刀具越过 x≈42.8625 的法兰面；两段刀具在 x≈36.5125 已有约 0.0017 的轴向交叠。

**端部锥形圆角约束**：若 ADD cone 与 ADD 多边形拉伸体共轴、图上相邻，且观测 cone 顶点投影均位于拉伸轮廓内或距其边界不超过 `1e-4·scale`，`_apply_conical_end_constraints` 将拉伸体沿轴延长到观测端面，并将 cone 向主体内部延长到其半径足以覆盖另一端的轮廓。之后以拉伸体和各端 cone 的 `INTERSECTION` 形成实体，每个端部面片各对应一个约束曲面。此前仅将 cone 与主体求并，即使限制了 cone 的侧向范围，完整拉伸体仍会填满本应由圆角削去的端部棱角；candidate 层的 surface coverage 无法发现这个布尔错误。

CSG IR 节点格式：

```python
# primitive 节点
{"op": "CUBE" | "CYLINDER" | ..., "parameters": {...}, "patch_ids": [...],
 "fitting_error": float, "confidence": float}
# Boolean 节点
{"op": "UNION" | "DIFFERENCE" | "INTERSECTION", "children": [...]}
# DIFFERENCE 的第一个 child 是 base，其余是 cutter
```

---

## 9. Step 8：几何验证

**文件：`csg/csg_core/validation.py`**

### 9.1 递归 occupancy

`csg_contains(node, points)` 递归计算逐点内外：

```text
UNION:         任一 child 包含
INTERSECTION:  所有 child 包含
DIFFERENCE:    base 包含且无任何 cutter 包含
primitive:     primitive_contains(...)
EMPTY:         false
```

`_node_bounds()`：UNION 取子节点包围盒的并、INTERSECTION 取交、DIFFERENCE 只用 base 的包围盒（不让 cutter 错误扩张最终范围）。

### 9.2 表面指标

`validate_csg()` 无论是否提供目标网格都输出：`surface_coverage`（被已选 candidate 覆盖的 patch 面积占比）、`missing_patch_ids`、`mean_fitting_error`。

### 9.3 体素指标

提供 `target_mesh` 时（`voxel_resolution=48`、`maximum_voxels=180000`）：

1. 取 target bounds 与 CSG bounds 的联合范围计算 pitch，体素数超限时按 `pitch *= 1.1` 循环放大；
2. 在体素中心调用 `csg_contains()` 得 CSG occupancy；
3. 对封闭目标网格，按 XY 列发射一条 Z 向射线，依据各列交点的奇偶性填充全部体素中心；只有出现奇数交点的退化列使用 `target_mesh.contains()`。开放网格或射线计算失败时使用 `target_mesh.voxelized(pitch).fill().is_filled`；
4. 输出 `voxel_iou`、`missing_volume_ratio`、`extra_volume_ratio`、`volume_consistency`、`voxel_pitch`。

这些指标用于结果报告与比较，尚未进入 beam search 的目标函数。按列求交与逐点 `contains` 在交线和边界退化处可能有小幅差异。ABC 千件实验通过 `experiments/abc0000_reconstruction/benchmark.py` 的 `pair_scores(..., fixed_box=True)` 使用真值包围盒定义两种方法共用的采样域。按轴设置间距，并在参考占据为空时从每轴 48 格加密到 96 格。该实验的额外体积比例以参考占据为分母，适合报告域内的误加占据。具体协议和有效样本数见 [实验清单](experiments/baseline.md#25-abc-chunk-0000-自动重建实验)。

---

## 10. Step 9：OpenSCAD、STEP 与 OBJ 输出

**文件：`csg/csg_core/openscad.py`**

入口 `csg_to_openscad(node, indent=0, facets=64, preview_render=True)` 或 `OpenSCADExporter.generate(csg_ir)`，对 CSG IR 递归序列化。标量、向量和变换矩阵保留浮点往返精度，避免中心和尺寸分别舍入拆开原有的共面接合。

| IR 节点 | OpenSCAD 输出 |
|---|---|
| UNION / DIFFERENCE / INTERSECTION | `union(){}` / `difference(){}` / `intersection(){}` 递归 |
| EMPTY | 注释行 |
| CUBE | `translate(center) rotate(euler_xyz_degrees) cube(size, center=true)`；有 `clip_planes` 时与各平面半空间旋转盒求交 |
| SPHERE | `translate(center) sphere(r)` |
| CYLINDER | `translate(起点) rotate(a, v) cylinder(h, r)` |
| CONE | `translate rotate cylinder(h, r1, r2)`（半径 = `max(0, extent)·tan(angle)`） |
| TORUS | `translate rotate rotate_extrude() translate([major,0,0]) circle(r=minor)` |
| INNER_TORUS | `difference() { cylinder(r=major); torus(major, minor); }`（有限轴向） |
| EXTRUSION / SPLINE_EXTRUSION | 完整且经几何检查的圆截面用 `cylinder()`。矩形用 `square()` 后拉伸。有解析线圆弧或可复现样条的草图，由脚本中的几何参数在渲染时生成轮廓点 |
| RIM_FILLET_EXTRUSION | 两条圆角圆柱母线经 `rotate_extrude()` 成形后取 `hull()`。双圆圆心、圆半径、厚度和圆角半径保留在源码中 |

**轴旋转（`_axis_rotation`）**：把 OpenSCAD 默认 Z 轴旋转到 candidate 轴——角取 `acos(clip(z·axis))`、轴取 `cross(z, axis)`，平行/反平行退化时用固定 fallback 轴。

**裁剪体（`_clip_shape`）**：带 `clip_bounds` 的 CYLINDER/CONE/TORUS（即 transition 母面）被包装为 `intersection() { 原形状; translate(center) cube(size, center=true); }`，把无限延伸的母面裁到过渡区域内。

Extrusion 的局部 X/Y 基与拉伸轴组成 4×4 变换矩阵，因此拉伸方向不局限于世界坐标轴。

含 `profile_segments` 的草图用线段端点和圆弧的圆心、半径、起始角及有向扫角写入 `.scad`。圆弧在渲染时采样，可随 `$fn` 加密。B 样条在能复现已登记轮廓时用节点、控制点、次数和采样参数在 SCAD 中求值，其他样条沿用既有轮廓。STEP 默认采用 B 样条边。`scad_profile` 保存单独经过渲染验收的简化轮廓，其余导出和 IR 占据查询沿用原实体轮廓。其他格式见第 10.2、10.3 节。

### 10.1 自由曲线与拉伸曲面的内部表示

`_fit_periodic_bspline` 保存 `spline_degree`、`spline_knots`、二维 `spline_control_points` 和 `spline_periodic`。成功路径至少有四个去重后的点，次数为 3；当前无独立有理权重，转换为 NURBS 时可设权重为 1。`sampled_profile` 与 `polygon` 保存默认 160 点的等参数采样轮廓；该采样没有弦误差自适应控制，也没有统一误差上界。

侧面由 `surface_degrees=[3,1]`、`surface_knots_u`、`surface_knots_v=[0,0,1,1]` 和形状为 `(控制点数,2,3)` 的 `surface_control_net` 表示。令 `B=basis`、`o=axis_point`、`a=axis`、`[t0,t1]=extent`，二维曲线为 `C(u)`，则控制网对应：

`S(u,v)=o+B*C(u)+((1-v)*t0+v*t1)*a, 0<=v<=1`。

现有 `surface_parameterization` 字符串 `S(u,v)=C(u)+v*axis` 仅是拉伸形式的简写；规范化曲面的重建应使用控制网、节点向量及 extent。控制网描述侧面，端盖由轮廓区域和轴向范围定义。

`_candidate_to_ir` 保留所有参数并将 NumPy 数组转为列表，因此可 JSON 序列化的自定义 IR 保留了参数模型和布尔树；当前占据判断与 OpenSCAD 输出采用离散轮廓，STEP 默认使用参数样条。固定截面拉伸不包含一般双参数自由曲面、变截面放样或任意路径扫掠。每个候选只选一个边界环，可表达凹轮廓，但未保存外环/内孔环集合。

### 10.2 其他输出格式中的自由曲面

CSG 的叶节点必须有实体内外语义，自由曲线或单张曲面通常需经拉伸、扫掠或缝合为有效实体后才能参加实体布尔运算。格式比较应区分参数几何、有效实体和布尔树；保留最终 B-rep 不等于保留输入树，CSG 树也不等于完整 CAD 特征历史。

| 格式 | 自由曲线/曲面的表示 | 布尔结构与限制 |
|---|---|---|
| OpenSCAD `.scad` | 圆和矩形使用原生基元。直线、圆弧和已核验的 B 样条由几何参数构造，渲染时离散 | 脚本保留布尔构造。[接口](https://files.openscad.org/documentation/manual/CheatSheet.html) |
| STEP `.step/.stp` | B 样条/NURBS 曲面和裁剪边界，通过面、边、壳构成 B-rep 实体 | 相关 schema 有 `csg_solid`、`boolean_result`，操作数可为 `solid_model`；树的交换需核实 AP/schema 和两端读写器，单独输出求值后的 B-rep 不会自动保留树。[曲面](https://www.steptools.com/docs/stp_aim/html/t_b_spline_surface_with_knots.html)、[CSG](https://www.steptools.com/docs/stp_aim/html/t_csg_solid.html)、[操作数](https://www.steptools.com/docs/stp_aim/html/t_boolean_operand.html) |
| IGES `.igs/.iges` | Type 126 有理 B 样条曲线、Type 128 有理 B 样条曲面，结合裁剪边界表示面片 | Type 180 可表示正则化布尔树；仅交换曲面片不等于交换实体 CSG。[曲线/曲面](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir4600.pdf)、[布尔树](https://occt3d.com/dev/doc/refman/html/class_i_g_e_s_solid___boolean_tree.html) |
| BRL-CAD `.g` | 数据库保存 B-rep/NURBS 对象作为实体叶节点 | combination 保存布尔组合层级；保留并查询组合与显式求出新的裁剪 NURBS 边界是不同能力。[数据库格式](https://brl-cad.github.io/docs/specifications/BRL_CAD_g_format_V5.html)、[B-rep 写入](https://brlcad.org/docs/api/df/d02/group__libwdb.html) |
| POV-Ray `.pov` | `bicubic_patch` 保存 4×4 Bézier 控制点，渲染时三角化；也可用封闭网格 | 有 CSG 语法，但单张 patch 无明确实体内部；`mesh/mesh2` 参与实体差/交需封闭且指定 `inside_vector`。[曲面](https://wiki.povray.org/content/Reference%3ABicubic_Patch)、[CSG 条件](https://wiki.povray.org/content/Reference%3AConstructive_Solid_Geometry) |
| STL `.stl` | 曲面离散为三角面片 | 仅保存结果表面，不保存样条参数或 CSG 树。[格式说明](https://www.loc.gov/preservation/digital/formats/fdd/fdd000504.shtml) |

当前 STEP 导出从 IR 的参数构建几何并处理样条闭合缝和端盖，不经过 STL；尚未扩展单候选的多环拓扑。可另存 IR 记录推断的布尔关系，STEP 文件本身保存求值后的 B-rep。

2026-10-12 已有 `test_free_curve_spline_extrusion_candidate_parameters` 单项测试通过（`1 passed`，一条第三方 traitlets 弃用警告），覆盖样条字段、控制网维度、中心点包含性和 OpenSCAD 拉伸输出。未覆盖多环拓扑、采样误差上界、外部格式往返或完整模型回归。

### 10.3 STEP 导出与统一文件接口

**文件**：`csg/csg_core/step.py`（几何构建）、`csg/csg_core/export.py`（格式选择）。公共 API 从 `csg.csg_reconstruction` 导入：

```python
export_csg(csg_ir, "example_results/model.scad")  # 按后缀推断格式
export_csg(csg_ir, "example_results/model.step")
export_csg(csg_ir, "example_results/model.obj")
export_csg(csg_ir, output_path, format="step", spline_mode="bspline", tolerance=1e-7)
# 直接接口：csg_to_step(csg_ir, output_path, **options)
# 类接口：STEPExporter.generate(csg_ir, output_path, **options)
# 内存几何：csg_to_brep(csg_ir, **options) -> OCP TopoDS_Shape
```

文件格式包括 `openscad/scad`、`step/stp` 与 `obj`。文件导出返回 `Path`。直接调用 `csg_to_openscad` 返回源码文本。

**可选依赖**。STEP 和 OBJ 需要 OCP，由 `csg/requirements-step.txt` 登记。OCP 仅在相应导出或 B-rep 功能调用时加载。各阶段环境以各自的报告为准，2026-12-13 定向验证环境见第 10.11 节。

| IR 类型 | STEP 几何构建 |
|---|---|
| CUBE | 中心化盒体 + rotation 矩阵；缺少矩阵时使用 XYZ Euler 角；支持 `clip_planes` 的法向负侧半空间截断 |
| CYLINDER / CONE | 按 axis、extent 和起点构造解析圆柱/截锥，圆锥半径约定与 OpenSCAD 一致 |
| SPHERE / TORUS | 解析球面/环面；支持轴方向 |
| INNER_TORUS | 有限圆柱减去环面 |
| EXTRUSION | 平面轮廓 wire → face → prism。有 `profile_segments` 时优先使用直线和三点定圆弧 |
| SPLINE_EXTRUSION | 有 `profile_segments` 时优先使用解析轮廓。普通样条以 SciPy 节点和控制点构造，对有效参数区间精确截段并夹持端点，再构造闭合 wire 和拉伸实体 |
| RIM_FILLET_EXTRUSION | 从直线和圆弧轮廓拉伸，在两圈端盖边用 `BRepFilletAPI_MakeFillet` 构造圆角 |
| REVOLVED_PROFILE | 构造二维子午轮廓后用 `BRepPrimAPI_MakeRevol` 生成旋转实体 |
| UNION / DIFFERENCE / INTERSECTION | Open CASCADE Fuse / Cut / Common，递归求值；丢弃纯面/边等零体积结果 |

基元的 `clip_bounds` 通过与轴对齐盒求交实现。最终检查 B-rep 有效性和 STEP Transfer/Write 返回状态，在同目录临时文件中写入、回读并复核 B-rep 有效性及实体数量，通过后才替换目标文件。导出失败时清理临时文件、保留已有目标文件，并报告错误。几何验收还包括下文的占据、体积核查和第 10.4 节的整模评分。

**有效性与几何保护**：有效 B-rep 不一定保留了整棵 IR 的实体。后端以固定随机种子的 2048 个包围盒内点，检查构造前后及 STEP 回读的 IR 占据 IoU ≥ 0.995，防止把丢失主体或空结果当作成功。连续样条与 IR 多边形的微小差异仍允许存在。该快速保护是采样检查，最终模型验收还使用第 10.4 节的规则网格及可见边界采样。

**有限重试**。先采用原有 frame，再尝试稳定参考方向下 60°、90°、20° 周期缝。每种缝配置先尝试原始解析轮廓，再尝试将线段和圆弧合计最多的一条 `profile_segments` 改用其已保存的采样轮廓，必要时再用所有对应的采样轮廓。若仍失败，允许 fuzzy tolerance 从 `tolerance` 增至 `max_tolerance`，默认为前者十倍。设置 `max_tolerance=tolerance` 可禁止容差升级。布尔算法使用非破坏模式。STEP 交换失败时可转换为有理 NURBS 再交换。候选须通过拓扑、占据和往返检查。`diagnostics={}` 可接收所用周期缝、实际布尔容差、NURBS 转换及体积核查方式。

OCCT 对小于自身 `Precision.Confusion`（本机 1e-7）的正圆锥顶半径会拒绝构造，因此仅将这种小于内核分辨率的顶半径视作零；普通截锥不变。此处理及有限布尔容差不等于精确几何证明，实际误差须结合模型尺度和验证结果评价。

**体积核查**：优先比较启用样条 span 的 Gauss–Kronrod 体积，要求往返相对误差 < 1e-6。若近相切裁剪面给出不一致积分，使用相对弦偏差 1e-5、3e-6 的两级三角化独立核对体积差；要求差值收敛且最终绝对差不超过 `max(1e-6·V, 4·实际布尔容差·表面积)`。这是工程数值验收预算，不是严格几何误差上界；仅以三角化做核查，输出仍为 CAD B-rep。报告同时保留原积分、核查体积、方法、预算和两级差值，避免掩盖积分异常。

**样条模式**。对普通样条，STEP 的 `spline_mode="bspline"` 默认保留平滑参数曲线，`"polygon"` 使用 IR 的采样轮廓。两种模式均优先使用显式的 `profile_segments`，圆柱、球和环面也使用解析几何。连续样条与 160 点轮廓在边界附近可能产生小量占据差异。

**坐标与精度**：输出坐标数值不缩放，STEP 长度单位固定为毫米；输入为归一化网格时不会自动恢复原 CAD 的物理尺寸。初始布尔 fuzzy tolerance 默认 `1e-7`，单位为输入坐标单位，实际重试值见 diagnostics。STEP 保存最终实体 B-rep，不保存本项目原始 CSG 树或特征历史；有此需要时同时保留 IR。

### 10.4 批量验收、指标与计时

```shell
python -B -m csg.test.batch_success
python -B -m csg.test.batch_success --models 00024792 00025728
python -B -m pytest -p no:cacheprovider csg/test/test_step.py csg/test/test_validation.py csg/test/test_csg_reconstruction.py -q
```

批量脚本从 Notebook `# success` 至 `# not consistent` 之间读取全部 20 条路径，即使输入行被注释也可运行，不改动 Notebook 配置。默认顺序运行；`--models` 只重测指定前缀，`--resume` 跳过已有模型报告，源码变化后应重测而非沿用旧报告。

每个 `example_results/<完整模型名>/` 保存同名 `.scad`、`.step`、IR `.json` 和 `csg_report.json`。根目录 `success_report.json` / `success_report.csv` 汇总指标、阶段计时和输出状态；每完成一个模型即落盘。报告记录输入网格状态、代码 SHA256 和输出文件字节数/哈希；写入失败时保留旧文件，但明确标记本次生成失败，不把旧产物当作本轮成功。

统一记录 patch 关联覆盖率、未关联面片、平均候选拟合误差、IR/网格 IoU、缺失/多余体积比、体积一致性、24/48 网格 STEP/IR 与 STEP/网格 IoU、面积加权法向两侧正确率、各面片正确率及 STEP 往返体积。拟合误差对应初始候选；最终 IR 连接修正通过几何占据另行评价。计时分为预处理、候选生成、布尔搜索、IR 验证、SCAD 写出、STEP 构造与往返、占据及边界检查；`reconstruction_seconds` 为前三项之和，`total_seconds` 包括所有验收步骤，不只是文件写入时间。

工程筛查阈值为 IR/输入网格 IoU ≥ 0.98（默认验证与 24/48 独立网格均检查）、IR 和 STEP 法向两侧正确率 ≥ 0.98，以及 STEP/IR 网格 IoU ≥ 0.995、有效正体积实体及第 10.3 节的体积核查。patch 关联覆盖率单列报告，不用它代替几何质量，也不为提高关联数字强行认领复合面片。这些均是采样验收，不构成精确几何/拓扑等价证明。

网格 STEP 占据使用 OCCT 精确射线列求交；切触、边界、重合交点或奇数交点列退回逐点实体分类，边界附近点也精确分类。已与逐点分类比较并覆盖裁剪、空腔和断开实体，避免复杂环面的逐体素分类拖慢整批运行。输入网格使用现有按列求交。边界每 patch 固定种子抽样最多 64 个三角形中心，沿法向两侧偏移 `0.001·模型对角线`；小于该尺度的特征需另做专门检查。

`00025063` 检查中心孔轴线两端面内外及中部七个位置为空；`00141097` 三条阶梯孔各检查 1008 个轴线位置，并检查 x=`36.5125±0.01`、径向距离 4.4 的台肩环带为 `[有材料, 空]`。单独样例仍可使用 `python -B -m csg.test.verify_step_success --models 00141097 --output-dir example_results/step_validation_00141097`。

### 10.5 20 模型全流程验证结果（2026-10-13）

结果目录清理说明：当前 `example_results` 保留 20 个模型各自的同名 `.json/.scad/.step` 与 `csg_report.json`，共 80 个文件；根目录汇总、baseline 报告、旧对比及渲染附件已清理。本轮只核对已有正式输出哈希，没有重新生成这些附件。下文历史附件路径不代表当前仍存在；验证结论和数值以本文及逐模型报告为准。

首轮曾生成 `example_results/success_baseline.json/.csv` 和各模型的 `csg_report.baseline.json`（已清理）；首轮 11/20 通过筛查，20 个 SCAD 文件写出、16 个 STEP 写出。其余失败或低指标经过针对性修复后，用最终代码顺序重跑全部模型。最终逐模型数据见根目录 逐模型 `csg_report.json`。

历史验证（非本次交接重跑）：Python 3.12 下 STEP、验证器、CSG 重建及 graph 四组回归 `54 passed`（145.72 秒），一条第三方 traitlets 警告；当时 20 模型的 40 个 SCAD/STEP 输出哈希符合正式报告，但没有重新运行全部模型导出。同期独立基元测试曾为 `25 passed, 1 failed`，顶点圆锥率 0.984615 未达旧 0.99 断言；该历史失败后来已修复。当前 Notebook 已改为 py39 / 3.9.23，不能用这组 Python 3.12 结果代替当前内核验收。

本轮关键修复：

- `00023582` / `00025728`：小于 OCCT 分辨率的圆锥顶半径导致构造失败；仅处理近零顶半径。`00023582` 另保留积分异常和收敛三角化核查记录。
- `00025183`：扩展节点域上的非夹持样条端盖导致导出前后体积积分不一致；精确截取有效区间，保持原曲线几何。
- `00140400`：B-rep 结构有效但布尔结果丢失主体，首轮 STEP/IR IoU 仅约 0.026；新增占据保护并统一近同轴拟合，使错误结果被拒绝并恢复实体。
- `00140710`：独立拟合的支撑柱与内圆角轴线产生退化交换拓扑；IR 的近同轴一致化后可输出有效 STEP。其早期失败记录仍保留在前轮目录，不能代表当前最终结果。
- `00140982`：相切体在绝对 1e-7 布尔容差下求并失败，有限容差重试及占据核查恢复输出。
- `00025611`：低质量柱面面片未参与环面拟合，并生成半径约 22.44 的病态大圆柱，使包围盒失真、IoU 为 0。补齐弱曲面种子、拒绝超尺度圆柱、分开拟合两个不同环面并限制轴向作用域。近完整圆环通过遮挡区域补全母面，避免横向 AABB 裁剪制造微小孤立实体。
- `00140553`：顶点精确共面的薄侧面被法向拟合率 0.798 排除；增加顶点到平面的直接残差复核，恢复四个盒体及旋转臂板。
- `00025728`：将外轮廓的圆柱与完整高度侧平面联合为裁剪圆柱，避免盒体填满圆角；弦切刀具中心修正重复轴向偏移，恢复真实槽底。
- `00024792`：对固定厚度棱柱增加观测锥度端面约束，保留渐变十字槽侧壁；过渡母面只有在观测点确由支撑体包含时才求交。凸环面与柱体、球冠连接处补足受支撑内芯，并限制球冠在圆角带中的外伸，保留连续主体和可见圆角。

本轮修复 24792 后重新完整运行：20/20 通过当前工程筛查；20 个 SCAD 和 20 个 STEP 均重新生成，STEP 回读均为有效单实体，20 个 SCAD 实际 OpenSCAD 预览均通过。全批重建合计 99.92 秒，含几何验收合计 197.45 秒；另外预览合计 10.48 秒，不包含在表中的总秒数。上一轮相同批次记录分别为 239.30 / 338.79 秒，尚未进行 SCAD 渲染。所有 24/48 网格 STEP/IR IoU 均为 1；默认 48 网格 IR/输入网格 IoU 最低 0.997758，独立余量网格最低 0.989889，法向两侧正确率最低 0.988420。

| 模型前缀 | patch 关联覆盖率 | 平均拟合误差 | IR/网格 IoU（默认 48） | 法向两侧正确率（IR/STEP 较低值） | 重建秒 | 含验收总秒 |
|---|---:|---:|---:|---:|---:|---:|
| `00023435` | 0.988077 | 1.1e-17 | 1.000000 | 0.999986 | 1.34 | 3.42 |
| `00023471` | 1.000000 | 6.89e-09 | 1.000000 | 1.000000 | 2.08 | 3.48 |
| `00023582` | 1.000000 | 6.41e-07 | 0.997758 | 0.999933 | 12.93 | 32.14 |
| `00023792` | 1.000000 | 1.05e-08 | 1.000000 | 1.000000 | 4.74 | 5.81 |
| `00024036` | 1.000000 | 1.19e-08 | 1.000000 | 1.000000 | 1.02 | 2.39 |
| `00024448` | 1.000000 | 0 | 1.000000 | 1.000000 | 1.78 | 3.47 |
| `00024792` | 1.000000 | 1.6e-07 | 0.999011 | 1.000000 | 12.12 | 28.12 |
| `00025063` | 1.000000 | 6.76e-06 | 1.000000 | 1.000000 | 13.20 | 14.80 |
| `00025183` | 0.988961 | 0.000746 | 0.998937 | 0.998103 | 4.23 | 6.39 |
| `00025611` | 0.999997 | 1.76e-07 | 0.999648 | 0.998521 | 14.45 | 29.14 |
| `00025710` | 1.000000 | 2.01e-08 | 1.000000 | 1.000000 | 0.97 | 2.33 |
| `00025728` | 0.999917 | 7.03e-08 | 0.999810 | 0.999699 | 9.58 | 12.93 |
| `00140400` | 1.000000 | 4.83e-08 | 0.999932 | 1.000000 | 2.70 | 20.07 |
| `00140553` | 0.964125 | 6.72e-08 | 1.000000 | 0.988420 | 1.34 | 2.88 |
| `00140710` | 1.000000 | 1.13e-05 | 0.999761 | 1.000000 | 7.00 | 8.72 |
| `00140750` | 1.000000 | 6.2e-18 | 1.000000 | 1.000000 | 0.82 | 2.07 |
| `00140919` | 1.000000 | 4.01e-08 | 1.000000 | 1.000000 | 0.94 | 2.58 |
| `00140936` | 1.000000 | 1.95e-08 | 0.999714 | 1.000000 | 2.01 | 4.24 |
| `00140982` | 0.908700 | 1.6e-07 | 1.000000 | 1.000000 | 3.17 | 5.56 |
| `00141097` | 1.000000 | 2.73e-08 | 0.999096 | 1.000000 | 3.50 | 6.91 |

`00140982` 的 0.9087 是候选关联面片比例，复合可见面不能归属单个候选；完整 IR 的 IoU 和法向两侧正确率均为 1。`00140553` 仍有约 1.16% 面积加权边界采样偏差，已达到本轮 0.98 筛查门槛，不能称为逐点精确一致。其他非零重建误差及缺失/多余体积比例均保留在 CSV/JSON 中。

### 10.6 24792 显示、薄盖与性能修复（2026-10-13）

上一轮粗网格和法向采样通过，仍漏掉十字槽中的薄盖；因此上一轮的“通过”不能解释为完整几何等价。修复前曾保存对比副本；按用户清理要求现已删除，本文和正式报告保留比较数值。

**SCAD 无显示的直接原因。** 用 [官方 OpenSCAD 2021.01 免安装包](https://openscad.org/downloads.html) 实际复现，日志为 `Normalized tree is growing past 100000 elements. Aborting normalization`，随后 `CSG normalization resulted in an empty tree`，进程退出码却为 0。大量环体与带端面约束的复合刀具做差时，OpenCSG 的补集分配使树展开过大。序列化器现估计补集展开项数，只在需要的复合减法刀具外加 `render(convexity=10)`，避免对整个模型强制 CGAL 求值。最终 24792 预览树为 100 项，CLI 墙钟约 1.42 秒，实际图像非空。

默认 `$fn=64`，避免归一化的小尺寸曲面使用默认 `$fs` 时仅有很少边数；旋转/直线拉伸也设置 `convexity=10`。调用 `csg_to_openscad(ir, facets=128)` 或 `export_csg(ir, path, facets=128)` 可提高 SCAD 细分；`facets=0` 沿用 OpenSCAD 自身的 `$fa/$fs`，`preview_render=False` 输出原始布尔树。STEP 保持解析几何。Notebook 无需更改输出开关，只需重启内核、重新运行更新后的模块。

**槽中薄盖的原因和修复。** 原刀具轮廓将网格的球面交线当成封闭上边界；该交线位于槽侧壁，投影到槽中心后比解析球面更低，残留约 0.001 的材料。仅把轮廓向上拉长仍会在旧槽端留下竖直截断。现在对于已识别中央槽底、且相邻槽臂具有可验证平面壁的刀具，由实际槽底/斜底平面、内侧接缝及锥度端面构造有限半空间交，向开口延伸穿过母面；不再使用曲面交线限制刀具顶部和端部。槽底保留，内侧接缝仍有 `1e-4·模型对角线` 的布尔重叠。

专项验证新增 776 个探针：四臂及旧槽端附近、距解析球面内侧 `1e-6 / 1e-5 / 1e-4 / 5e-4 / 1e-3` 的 360 个点应为空；实际输入的槽底、斜底与锥度侧壁法向两侧另有 416 个点。旧 IR 的 360 个槽口点全部残留材料；新 IR 和 STEP 回读均为 0 个残留、776 点全部符合预期。默认 48 网格 IoU 仍为 0.999011，说明该指标单独不足以识别薄盖；本轮法向面积加权正确率为 1。

**性能原因。** `example_results/24792_profile_before.prof` 为修复前 cProfile：总 88.99 秒（含 profiler 开销），面片圆锥拟合约 45.24 秒、CSG 圆锥拟合约 30.38 秒，主要为数值差分和无效/重复起点优化。现两层圆锥拟合使用解析雅可比；面片顶点最小/最大奇异值比 ≤ `1e-6` 时视为不可辨识的平面退化，不再迭代拟合有限圆锥；CSG 圆锥归一化残差 ≤ `2e-7` 时停止多起点搜索。环面分组在拟合前去重；构造邻接边时复用普通数组形式的顶点/法向，避免逐边触发 trimesh 哈希检查。

以下为不带 profiler 的保存基线与本轮完整批次的墙钟记录；会受硬件与进程负载影响。验收阶段没有被省略。

| 24792 阶段 | 修复前秒 | 本轮秒 |
|---|---:|---:|
| 面片准备/邻接图 | 35.85 | 4.62 |
| 候选生成 | 28.06 | 5.51 |
| 布尔搜索 | 2.00 | 1.99 |
| 重建合计 | 65.91 | 12.12 |
| IR 验证 | 1.07 | 1.06 |
| SCAD 写出 | 0.014 | 0.013 |
| STEP 写出/回读 | 4.26 | 3.80 |
| 占据/边界及专项验收 | 11.58 | 11.13 |
| 全流程（不含 OpenSCAD 预览） | 82.84 | 28.12 |

实际预览：`python -B -m csg.test.batch_success --openscad <openscad.com绝对路径>`，可加 `--models 00024792`。预览图和日志位于各模型目录，结果写入 `csg_report.json` 的 `openscad_preview`；除退出码外，也拒绝空树/展开超限等警告，并检查非背景像素。根目录 CSV/JSON 保存几何指标与分段时间；SCAD 预览时间单列在 JSON，不混入重建时间。

24792 最终文件也通过 OpenSCAD F6 / CGAL 实体渲染，输出 `openscad_render.stl/.log`：37,148 个三角形，闭合、法向一致、单连通体，48 网格 STL/IR IoU 为 0.997133（SCAD 有限细分误差）。本次 F6 约 216.62 秒，期间与 pytest 并行，因此该数字是运行记录，不作为性能比较基线。完整 F6 仍明显慢于预览与解析 STEP 输出；尚未优化这条 CGAL 路径，也未验收外部 CAD GUI。不能用约 1 秒的预览时间代指 F6。


---

### 10.7 Notebook 案例的 SCAD 网格归档

`csg_to_openscad` 序列化布尔树。历史 32 件另用 OpenSCAD 2021.01 CLI 执行完整布尔渲染，经 STL 回读并导出 `csg.obj`。D²CSG 评测中的 `experiments/d2csg_results.py::_render_scad` 提供同一路径的 OpenSCAD 调用与非空网格检查。历史 Ours 原件位于 `/pub/data/ruancz/Ours/notebook_20261130/test`，由 [Notebook 索引](experiments/notebook_baseline_results.json) 定位。

- 27 件复用原 SCAD，另 5 件由 `csg.json` 序列化，按 `normalization.json` 在 SCAD 外层应用 `x_source = scale * x_csg + center`。两批 `csg.obj` 均处于原模型坐标。
- `csg.obj` 的 32 件均已回读，29 件水密。与 B-rep 或占据场得到的 `reconstruction.obj` 分别记录。STEP 归档有 30 件，另 2 件的 B-rep 未通过与 IR 的占据一致性检查，保留其占据场三角化网格。

逐件产物、开放网格列表和配置见 [部署及结果记录](experiments/deployment_status.md#5-ours-的-notebook-结果)。

### 10.8 Success 输入对照与定向修复

2026-11-29 的 27 个自动分割与 13 个人工回放属于历史配对；13 对的基元数、IoU@48/96 及法向两侧正确率一致。`00025633` 和 `00025183` 在当时两路都表现不佳。随后独立归档的 20 对自动／GT 各有 IR、SCAD、报告和 SCAD 渲染得到的 `reconstruction.obj`，不等同于 32 件历史归档的同名网格。[自动／人工协议](experiments/baseline.md#26-success-自动与人工切割配对实验) · [自动／GT 逐件记录](experiments/our_auto_vs_gt/summary.json)

- `00025183` 同时涉及自动分区的混合平面支撑与 CSG 的自由曲面接触表达。`_stitch_spline_extrusions_to_cubes` 只处理有唯一合格相邻盒体的加法样条；用观测到的共面支撑约束轮廓直线段，轴向接触只向盒内微量搭接。占据和 OpenSCAD 多边形沿对应轮廓取样，STEP 的精确样条线框将直线段作为独立边。归档的 762 个接缝周边探针正确率约 0.429→1.000；该结果不是旧人工批次的回归。
- `00140936` 的异常在两种分割输入下都出现，问题位于 CSG 刀具组合／渲染。`_join_countersink_cutters` 把满足同轴及接触条件的沉孔刀具合为连续旋转轮廓，避免独立刀具留下接近重合的环缝。报告用 `before_auto` 对照 `after`：零面积面 4→0，统计的微小面 610→8（前后面积阈值随网格变化），四个受检孔口环均无残留微小面。
- `00025611`、`00140553`、`00140982` 的自动输入差距定位为分割跨支撑混合，归档分别局部拆分环带／孔壁、沿臂梁接触线拆分共面片、恢复凹圆柱条带归属；这些是 GT 辅助的定向归档，不是默认管线的通用修复。`00140553` 对原模型的回退评分仍仅约 0.866（IoU@96）。

### 10.9 ABC 源截面复核与分层拉伸

`csg/csg_core/prismatic.py::prismatic_hypotheses` 在源水密正体积网格上找两端盖，按面面积优先选择主法向，沿有向三角边恢复轮廓，用包含深度与绕向区分外环与孔。侧壁平行性、完整轮廓及体积用于认证。认证不足时可从观测端盖提出近似候选。此前 `refine.py` 针对旧 IR 的 81 条提案属于独立审计，另有 `00000383` 的环面空树恢复记录。[历史协议](experiments/baseline.md#28-abc-iteration_01旧-ir-审计与拉伸假设)

`layered_prismatic_hypothesis` 用最大面积三角形的法向定轴。要求 3–8 个可靠轴向站位跨越原物体两端，斜向面面积至多占 0.5%。取相邻站位中点的闭合截面恢复有序轮廓和孔，再将各段现有拉伸 IR 求并。候选与原网格的较小／较大体积比须至少为 0.97，作为 IoU 的必要上界筛选。相邻站位之间若形变明显，仍由后续采样决定是否接收。

`benchmark.py` 的 `ours` 在分割和 CSG 构建后、剩余时间允许时调用 `refine_csg_with_mesh`，用源网格占据与法向两侧探针复核小范围布尔修改、包围裁剪、空树的加法候选及源截面。先用 20³ 网格和 384 个表面点（种子 13，偏移 0.004 倍对角线），入选候选再用 36³ 和 768 点（种子 29，偏移 0.005）复核。原树两项分数均至少为 0.95 时即保留。分层候选仅在初始 IoU < 0.5 或探针不足且无普通截面提案时尝试。

有效占据格少于 16 或有效法向探针对少于 64 时，源截面候选可加密或缩小两侧偏移。分层和需要自适应探针且未经完整认证的截面，在两套探针上均须达到 IoU 与边界正确率各 0.97。普通修复也要在两套探针上满足改进门槛。该复核和 `ours_profile` 的独立超时复试由 ABC 批跑执行，实验对照分数使用固定域 48／96 与 1,024 个探针。Notebook 在基本搜索之后调用第 10.10 节的 `refine_component_csg`。[执行协议、归档及未完成项](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)

### 10.10 跨组件支撑复核与导出一致性

基础搜索使用整块 patch ID 计算面积并限制重复归属。Notebook 在基础 IR 之后调用 `refine_component_csg`，优先用同名源 OBJ 检查几何。拆分候选使用同标签面上的邻接与共面证据，并为每个面保留唯一归属。重新拟合发生在临时面色标签和 patch 图中，发布的 Seg 文件仍记录该次自动分割。若分层支撑共用端面，沿源网格大面积支持的平面区间构造各层独立轮廓和孔。候选过量时，可用源投影轮廓裁剪原 IR。此分支可使用 `csg/requirements-refinement.txt` 中的 Shapely 2。

验收用源网格两组独立占据和法向探针。默认粗探针为 24 格，确认探针为 54 格，粗 IoU 达到 0.985 保留基础结果。候选需达到两轮 IoU 增益 0.004，法向两侧正确率最多下降 0.01。候选还需在共同等距网格 IoU@96 提升至少 0.002。基线 IoU@96 ≥ 0.98 时保护其免于被分层截面近似替换。射线索引不可用时使用截面交点奇偶规则。这个方法提供受限候选，完整实例归属与精确曲面分解仍以源网格和独立验证为准。[实现](csg/csg_core/shared_patches.py)

`csg_core/mesh.py` 对普通样条默认使用 `polygon`，对显式的直线和圆弧段优先构造解析轮廓。OBJ 优先直接三角化通过占据验证的 Open CASCADE B-rep，默认相对弦偏差 0.001、角偏差 0.05 rad。写出前焊接接缝节点，检查闭合和有向体积，并验证序列化后的 OBJ。直接路径失败时，在目标目录下通过临时 STEP 生成并验证交换边界，回读后重新三角化。`mesh_backend` 记录 `validated_brep_tessellation` 或 `validated_step_roundtrip_tessellation`。实验批处理另有独立的占据场网格后备，逐件报告记录后端和分辨率。

2026-12-08 的实跑中，旧渲染的 `00140400` 和 `00141097` 有反向重合三角面，`00140750` 的共面盒体在 9 位有效数字序列化后产生约 3×10⁻⁸ 模型单位间隙。三件从同一 IR 直接导出的 B-rep 网格均水密。四件定向恢复用过已验证的分片和 GT 辅助标签，随后另从原始 OBJ 重跑全量。该批正式 OBJ 的配对检查拒绝了 `00024132` 的退步候选，保留同批新基线。该批次跨组件定向回归 6 项、导出定向回归 5 项通过，33 件 OBJ 水密，32 个 STEP 回读有效。[配对协议及产物](experiments/baseline.md#210-跨组件-patch-的全新配对回归)

### 10.11 解析圆角、沉孔与 OBJ 导出回归

第 5.6 节的特征提案由源端盖、截面环和候选轴约束，与基础搜索后得到的 IR 一起做占据和边界探针复核。2026-12-13 实跑对冻结 32 件和 `00003194` 重新分割，以同一新分割比较修复前后的正式 OBJ。同输入 IoU@96 有 6 件提升、27 件持平。33 件 OBJ 水密，32 个 STEP 回读有效，`00023582` 两路 STEP 均失败。五件已发布的修复各有一个有效 STEP 实体，`00024132` 和 `00025633` 的正式 OBJ 采用 STEP 回读边界三角化。同源 SCAD 的 Manifold 渲染网格与对应 OBJ 的 IoU@96 为 0.999226–1.000000。逐件导出后端、评分用网格处理及产物路径见 [配对协议](experiments/baseline.md#212-解析圆角与沉孔的-notebook-配对回归)。

本机 `.pytest_cache/feature_reconstruction/` 保留实现阶段的测试日志。py39 细化组 6 项通过，`install`（Python 3.11）STEP／OBJ 定向组 21 项通过、8 项未入定向组。完整 STEP 套件在原提交也复现 8 项失败，涉及 7 项缺少 `igl` 和 1 项样条类型错误。该阶段的 SCAD 验证使用 WASM Manifold。Notebook 图形界面、完整 STEP 套件的成功验收，以及最终代码在 ABC 千件上的端到端回归仍待完成。[历史环境记录](experiments/deployment_status.md#8-2026-12-13-交接核对)

2026-12-14 修复 `00024082` 的终末凸边保护后，两个同轴圆柱槽各自拟合。投影轮廓约束的方盒由一个等截面拉伸体替代，保留圆柱刀具，并以同一组占据和边界探针验收。正式 OBJ 与 SCAD 共格 IoU@96 为 1.000000，STEP 回读为一个有效实体。`00140756` 的 SCAD 用两端圆角旋转体的凸包表达主体，随后减五棱柱。另三件 `00024132`、`00025633`、`00140967` 的线段及圆弧草图也改为参数化 SCAD 构造。五件重新渲染的 SCAD 与正式 OBJ 的共同网格 IoU@96 为 0.999226–1.000000。[质量主表](experiments/our_auto_quality/ours_notebook_quality_report.csv)

### 10.12 草图表达选择与单件网格重导出

[草图选择器](csg/csg_core/sketch_expression.py) 在跨组件细化后运行。质量优先保留该阶段的 IR。简洁优先尝试把普通等截面拉伸的密采样环换成面积匹配的圆柱或更少的直线、圆弧段，保留布尔关系。线弧候选须通过环的自交和双向边界偏差检查。源网格与两版 IR 的联合包围盒各取最长轴 48／96 格，默认要求简洁版对源的绝对 IoU 降幅 ≤0.003，且两版 IR 的相互 IoU ≥0.997。缺少合格候选时沿用质量优先几何。正式配对还回读 OBJ 与 STEP 并渲染 SCAD。[两模式评分协议](experiments/baseline.md#质量优先和简洁优先的草图配对)

`00023582` 的旧网格由 224 格占据场生成，圆柱和圆台因此出现阶梯。单件重导出直接读取已发布 SCAD，由 `@lofcz/openscad-wasm` 0.0.2 的 Manifold 后端生成索引 OFF，再以 libigl 2.6.3 的短边折叠将 8,602 个渲染三角面整理到 6,020 个。正式 OBJ 回读为单个水密实体，在共同 48／96 格上均与 SCAD 渲染占据一致。该路线登记在逐件报告的 `obj_export_verification`，普通 `export_csg(..., format="obj")` 仍走第 10.10 节的 B-rep／STEP 路线，正式目录中仍缺该件 STEP。[逐件报告](experiments/our_auto_quality/test/00023582/report.json)

2026-12-14 实验阶段在 py39 用 `00023576` 执行 Notebook 的重建及两种草图选择路径，使用关闭写出的配置。该阶段在 py39 的组合测试为 40 项通过、26 项跳过，`install` 环境的 STEP 套件为 23 项通过、8 项失败。图形交互和整套 STEP 成功验收仍待完成。[实跑与静态核对](experiments/deployment_status.md#9-2026-12-14-交接核对)

## 11. 公共 API 与运行入口

### 11.1 `csg/csg_reconstruction.py`

纯 facade（77 行），实现全部位于 `csg/csg_core/`，保持 notebook 与旧调用方式不变。

函数式接口：`generate_primitive_candidates`、`classify_boolean_operations`、`generate_boolean_hypotheses`、`infer_intersection_groups`、`reconstruct_csg_tree`、`build_csg_ir`、`validate_csg`、`csg_contains`、`csg_to_openscad`、`csg_to_step`、`csg_to_brep`、`export_csg`，以及各单体生成函数（`generate_cube_candidates`、`generate_extrusion_candidates`、`generate_spline_extrusion_candidates`、`generate_curved_candidates`、`generate_inner_torus_candidates`、`classify_transition_patches`、`generate_transition_curved_candidates`、`generate_planar_notch_cutters`、`generate_pocket_floor_cutters`）与查询函数（`primitive_bounds`、`primitive_contains`）。

类接口：`PrimitiveCandidateGenerator`、`PrimitiveFitter`、`BooleanCSGReconstructor`、`CSGValidator`、`OpenSCADExporter`、`STEPExporter`。

### 11.2 标准调用流程（`csg_process.ipynb`）

```python
target_mesh, patches, patch_results, patch_graph = prepare_patch_graph(ply_path)

primitive_candidates = generate_primitive_candidates(
    patch_results, patch_graph, include_torus=True,
)
classify_boolean_operations(primitive_candidates, patch_results)

csg_ir, selected_primitives, search_report = reconstruct_csg_tree(
    primitive_candidates, patch_results,
)   # infer_intersection_groups 与 build_csg_ir 在其内部调用

# reference_mesh 优先从同名源 OBJ 加载
from csg.csg_core.shared_patches import refine_component_csg
from csg.csg_core.sketch_expression import select_sketch_expression
csg_ir, component_report = refine_component_csg(csg_ir, target_mesh, reference_mesh)
csg_ir, sketch_report = select_sketch_expression(
    csg_ir, reference_mesh, mode=sketch_expression, max_iou_loss=sketch_max_iou_loss,
)
validation_report = validate_csg(
    csg_ir, selected_primitives, patch_results, target_mesh=reference_mesh,
)
openscad_source = csg_to_openscad(csg_ir)
export_csg(csg_ir, output_path, format=output_format, **output_options)
```

配置按 `input_source`、`sample_name` 解析输入和输出；`model_id` 保留第一个 `_` 前的数字及前导零。

| `input_source` | 读入 PLY | 输出目录 |
|---|---|---|
| `gt` | `example_data/final/ply/<sample_name>/gt.ply` | `experiments/our_gt/test/<model_id>/` |
| `our_manual` | `experiments/our_manual/test/<model_id>/seg.ply` | 输入同目录 |
| `our_auto` | `experiments/our_auto_quality/test/<model_id>/seg.ply` | `experiments/our_auto_<sketch_expression>/test/<model_id>/` |

草图模式在跨组件细化后执行。`sketch_expression="quality"` 保留当前拟合。`"compact"` 尝试以直线、圆弧或圆柱简化草图，并按源几何和质量版 IR 在共同 48／96 格上验收，默认最大绝对 IoU 降幅为 0.003。`validation_report["sketch_expression"]` 记录选择结果。正式批量发布另回读 OBJ、STEP 和 SCAD，更新对应质量主表。

第 4 节按 `output_format` 选择 `csg.scad`、`csg.step` 或直接三角化的 `csg.obj`。`output_options` 可传对应导出选项。批处理另保存 IR、报告与 `reconstruction.obj`。使用备选 IR 时，基础搜索的 patch 覆盖、缺失编号和拟合误差保留在 `baseline_*` 字段。相对路径以 Notebook 内核工作目录为准，切换模型后重新执行预处理和重建。

当前保存 `input_source="our_auto"`、`sample_name=()`，运行前需选定完整样本名。历史回归输入 `00003194_2b97354c71234352a346768e_001` 的 `experiments/our_auto_quality/test/00003194/seg.ply` 可读。`min_patch_faces=1`，启用 torus、体素验证和 patch 图。`sketch_expression="quality"`，`sketch_max_iou_loss=0.003`，`export_model=False`，`output_format="openscad"`。2026-12-14 交接核对了配置、输入文件和输出目录。

历史记录（2026-10-13）：当时选用 `00023435_.../gt.ply`，保存配置为 `visualize_patches=True`、`output_format="step"`、`export_model=False`。验证进程关闭绘图并在内存临时开启导出，写出该模型的 STEP（73464 字节）和 SCAD（675 字节），STEP 回读为有效单实体；同时检查了关闭导出的分支及 Notebook 结构。此前四模型验证与 `00140710` 已知限制见第 10.4 节。

---

## 12. 关键数据结构速查

**patch result**（`prepare_patch_graph` 返回的每个 result，拟合信息与图节点信息合并）：

```python
{
    "patch_index": int,            # 稳定算法 ID
    "segment_label": tuple,        # RGB，仅辅助
    "face_id": np.ndarray,         # 回指输入 mesh 的原始面片索引
    "mesh": trimesh.Trimesh, "v": np.ndarray, "f": np.ndarray,
    "type": str,                   # 单 patch 最佳类型
    "fit_rate": float, "params": np.ndarray, "parameter": np.ndarray,
    "fits": dict,                  # 所有启用类型的拟合结果
    "area": float, "boundary_edges": list, "neighboring_patches": list,
}
```

**patch graph**：`{"nodes": [...], "edges": [...]}`，每条 edge = 一条跨 patch 共享边，含 `patch0 / patch1 / v / boundary_v / length / dihedral_angle`。同一对 patch 可有多条边，candidate 阶段由 `_aggregated_graph()` 聚合（累加边界长、长度加权二面角）。

**PrimitiveCandidate**：

```python
PrimitiveCandidate(
    primitive_type,      # CUBE/CYLINDER/CONE/SPHERE/TORUS/EXTRUSION/SPLINE_EXTRUSION/DRAFTED_EXTRUSION
    parameters,          # 类型相关的几何参数（见各节）
    patch_ids,           # 该 candidate 解释的 patch 集合
    fitting_error,       # 归一化几何残差
    confidence,          # 由残差、seed fit rate、约束程度等计算
    operation,           # ADD / SUBTRACT / UNKNOWN
    metadata,            # orientation、containment、frame score、clip_bounds 等诊断信息
)
```

---

## 13. 已知限制

1. **共面面片的实体归属**。基础搜索按 RGB patch 及其面积计分，执行整片端盖约束。第 10.10 节的后置复核支持有连通性或局部平面证据的拆分和源截面候选。完全共面且连通的区域、一般自由曲面、精确实例边界及整实体认证仍需单独处理。[几何反例](SEG_TECHNICAL_DOCUMENTATION.md#10-与-csg-的接口现状和目标)
2. **凹轮廓与放样**。基于 patch 的普通 `EXTRUSION` 候选仍以凸轮廓为主。ABC 源截面复核能恢复有证据的凹轮廓、孔及多外环，现有模型还支持同形缩放的拔模拉伸和少量轴向分层。自由曲线轴与一般变形截面的覆盖率和识别方案仍搁置。
3. **一般仿射变换**：primitive 支持尺寸与旋转，但无统一的非均匀 scale/shear 变换优化。
4. **小曲面欠约束**：曲面 patch 很小或法向分布不足时，轴/中心/半径可能欠约束。
5. **搜索目标**：beam search 优化 patch coverage、拟合误差、置信度与复杂度，voxel IoU 未直接进入每个状态的评分，非全局几何最优。
6. **intersection 保守**：要求双向表面互包含 + 沿真实边界相接；segmentation 未保留交线时可能漏检。
7. **重建误差验证仍为近似**：STEP 导出会执行 Open CASCADE B-rep 布尔运算，但相对于输入网格的重建误差验证仍基于占据采样等近似指标，不构成精确几何等价证明。
8. **无全局参数精化**：各 primitive 独立拟合，共轴、共面、等高等关系只靠 heuristic 修正，CSG 树确定后无联合优化。
9. **局部过渡特征**。现有解析路径覆盖截面圆弧、同半径的整圈拉伸边圆角和圆柱接圆台的沉孔。任意三维边链的倒角、可变半径圆角和 CAD 特征历史的交换仍待实现或验收。STEP 保存求值后的 B-rep，特征参数保存在对应的 CSG IR 中。

---

## 14. 速度与失败分析（2026-10）

### 14.1 已处理的耗时点

- 原体素验证对最多 180000 个体素中心分别调用 `trimesh.contains()`，内部是三角形射线求交；在 `00023435_...`（约 3.2 万面）上，主体重建不足 1 秒，验证却持续几十秒。当前实现按 XY 列查询交点，验证约 0.24 秒。对该模型随机抽取的 2000 个网格中心，按列结果与逐点 `contains` 一致率约 98.8%；此差异只影响报告中的近似体素指标。
- `Cone.fit_on_all_points()` 的残差函数曾在每次数值雅可比评估时重新计算整个 patch 的尺度。现将该不随优化参数变化的量预计算一次，保留原损失函数。
- 候选级 `fit_cone()` 原对每个 PCA 轴的两个符号各运行一次优化，但轴向中位数符号校正使两次起点通常完全相同。现只保留不同起点；中位数恰为 0 时仍保留两个符号。`00024792_...` 的候选生成约从 17.4 秒降到 10.3 秒。
- 单面 patch 上 libigl 返回的一维法向/标量面积曾导致 `AxisError`，现显式整形。Notebook 的输入路径全部注释会触发路径错误；当前仍为Path()，须先启用有效PLY，不将历史默认路径视作当前配置。

### 14.2 仍然会慢或重建不佳的场景

`00024792_...` 含 66 个 patch：最近完整验证预处理 4.62 秒、候选生成 5.51 秒、布尔搜索 1.99 秒（重建共 12.12 秒）、IR 验证 1.06 秒；详见 10.6 的同范围分段数据。逐 patch 的 cone 拟合及多组 curved candidate 的非线性最小二乘仍是主要计算量；在无 GPU 的 CPU 环境下，大量窄小曲面 patch 会放大此成本。这个样例选择 55 个 primitive，`patch_coverage=1.0` 但 `search_score≈−0.228`，说明覆盖率优先的 beam search 可以用许多局部 primitive 拼满面片，却无法保证简洁的 CAD 结构。高体素 IoU 也不能单独证明拓扑和参数关系正确。

此前出现的 `00025611` 环面候选、`00023582` extrusion 选择、`00140553` 第四盒体和 `00025183` 覆盖率断言，已在前轮修复或明确指标语义；当前不再列为待失败回归。独立基元顶点API圆锥率0.984615未达0.99是2026-10-13的历史失败，较早阶段已修复。Windows py39 下的共享拟合/CSG样条单项也属于历史验证；当前 Linux 工作区的完整 CSG 环境和导出链在本次交接未验收。一般失败还可能来自分割面跨 primitive、凹形轮廓被凸包填平、过渡面被错误归类，以及仅按 patch coverage 搜索而未优化几何一致性。

### 14.3 圆角、倒角与薄壁修复的实测结果

以下为 2026-10 局部修复阶段的 20 模型对照，指标和产物见第 10.5 节及逐模型 `csg_report.json`。2026-12-13 的 Notebook 回归见第 10.11 节。

| 模型 | 修复前 surface / voxel IoU | 修复后 surface / voxel IoU | 主要原因与处理 |
|---|---:|---:|---|
| `00024792` 螺丝十字槽 | 1.000 / 0.9867 | 1.000 / 0.9934 | 四个渐变槽刀具与固定宽度中心刀具在上部留缝；只补齐已识别槽臂的内接缝 |
| `00024448` 浅斜面 cube | 0.8581 / 0.9678 | 1.000 / 1.0000 | 四个 cube 各有两个约 10° 斜切平面被原正交分组忽略；在候选生成后加入平面半空间裁剪，8 个斜面法向两侧取样均正确 |
| `00023582` 向内圆角 | 0.9483 / 0.9661 | 1.000 / 0.9970 | patch 24 是内凹环面而非柱面；新增 `INNER_TORUS`，并取消把平面槽底误标为倒角 |
| `00140710` 轴肩圆角 | 1.000 / 0.99865 | 1.000 / 0.99976 | patch 2 的内凹环面被初判为低质量圆锥；允许 `R−a` 与相邻柱面匹配，并要求环面误差显著优于圆锥；圆角面片法向两侧 0.005 距离取样从约 87%/43% 改善至 100%/100% |
| `00025063` 螺帽两端圆角及中心孔 | 1.000 / 0.9458 | 1.000 / 1.0000 | 两端曲面约束六边形主体，贯通孔刀具越过两端，消除体素评估遗漏的薄封口；96/128 分辨率下 voxel IoU 均约 0.99995，端面轴线上精确取样为空 |
| `00141097` 阶梯孔与薄片 | 1.000 / 0.9991 | 1.000 / 0.9991 | 加法体接缝修正后，进一步让六个减法圆柱越过各自局部法兰孔口；该薄封口小于默认体素采样尺度，IoU 不变，另用刀具端点测试验证贯穿 |
| `00140982` 六角凹槽与顶部圆角 | 0.9361 / 0.5583 | 0.9087 / 1.0000 | 拒绝混合外表面和槽底的伪 ADD 拉伸体；恢复主体、两个六角减法槽，并在切触条件成立时给内凹圆柱圆角增加局部母体积 |

这些数据采用默认 `voxel_resolution=48` 的近似验证，不能证明所有更细尺度处完全一致。96 分辨率、最多 100 万体素复核时，`00140982` / `00141097` 的 IoU 分别为 0.99801 / 0.99930。`00140982` 的 surface coverage 是**候选关联面片面积比**，不是重建表面的几何距离：剩余未关联的 patch 6/16 是贯穿主盒与上方圆柱的复合侧端面，单个候选无法认领整片。用各面片三角形中心、沿法向内外各 `0.001·model_scale` 的精确布尔占据测试，圆角 patch 7 的边界正确率由约 0.255 升至 1.000，整模型面积加权边界正确率为 1.000。不能仅把复合侧端面强行挂到盒或圆柱候选上提高关联指标。

## 15. 相邻代码与共享样条影响

Seg主链位于cutting/patch_graph/patch_segment等目录，CSG不直接调用这些切割类；共享 `primitive_fitting/`。当前共享样条使用内容签名的轮廓LRU（4条）和精确局部点投影LRU（32768项），参数原地修改可使缓存失效。少于64点时保留标量精确投影；大批量先用256点采样/KDTree定位局部区间，再执行24轮向量化黄金分割，并批量返回位置、距离、切向、法向和曲率。实现阶段对照的最大位置差约 `1.6e-7`、最大距离差约 `7.2e-11`；24082 Seg 样条阶段约 `11.03s → 0.30s`。这些结果说明共享数值路径接近，但不等于 CSG 候选、占据或导出已端到端验收。

实现阶段此前运行的样条相关分组为7项通过，且 CSG 自由曲线候选单项包含在更早回归中；本次交接未重新运行测试、CSG整模、布尔体素、STEP或外部格式回读。仓库当前无 DeFillet 目录或既有 README，因此没有 DeFillet 文档可更新。
