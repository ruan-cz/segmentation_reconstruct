# Mesh segmentation 技术文档

更新：2026-11-04。按当前提交 `7660185` 的实际代码核对入口、可调阈值、孔来源传承、终末圆柱分组与 G1 接缝处理；本次仅整理文档。现行行为见1–12节，历史验证与本次静态检查见13节；旧测试结果不代表当前提交重新通过。CSG 独立算法见根目录 `CSG_TECHNICAL_DOCUMENTATION.md`。

## 1. 目标与范围

目标流程为：凹凸特征预分割 → 五类基元拟合/patch graph → 闭环切割，非闭合阶段先试特殊面族、再人工选凹线/参考面进行统一沿面切割 → 全部连通分量迭代 → 无可用cut后终末解析细分/样条识别与边界优化 → 输出part-surface一致分块供CSG使用。补洞/正式实体adapter仍有未接通范围。

“part-surface consistent”在此作为待实现的接口与验收目标：part 是实体级分解，surface 是 part 边界上的曲面分块；曲面标签须与可见基元支撑及相交边界一致。切割补出的内部 cap 不能直接当成原模型外表面。每片拟合率高、RGB 标签不同或没有检测到凹线，都不足以单独证明这种一致性。

当前已扩展统一沿面、自动面族、互补切割和终末弱拟合识别，保持输出/交互兼容。未接通分支、分辨率限制和几何风险独立列出，不将无凹线、高拟合率或输出格式完善等同于整体一致性验收。

## 2. 当前入口与主链

```text
mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment
  每个 part：特征分区 → 五类解析拟合（调用方阈值，Torus另有下限）→ 相邻拟合合并
  无凹边：finish_part → 终末识别/必要的 VSA+merge+边界优化 → 锯齿 G1 网络样条归并 → 返回
  有凹边：original 识别孔；cut_part 尝试继承完整原孔
    Continue cutting? (y/n) [y]
    n：保留当前 part，不做终末处理；其他待处理 part 独立继续
    y：使用当前孔注解进行切割
      默认 auto 的 GraphCut 只沿非孔凹边做闭合分割
      未成功 → 聚合凹线，排除认证孔线及归属闭环切割的多段闭环
        无排除孔线且有开放候选时，auto 才试 JointSurfaceCut
        特殊策略未成功 → 候选重编号 → 选线/参考面 → SurfaceTracingCut
      全部切割失败 → 保留 part，终末识别并记录仍有凹边
    成功：拆出全部面连通分量；每个子 part 重新特征分区/拟合/切割
  merge_segmented_objects → 可选 write_seg_ply / write_seg_file
```

调度使用显式深度优先栈，无固定切割次数。终末识别只在没有可继续执行的 cut 时进行；处理 Others 和弱解析拟合（rate≤调用方 terminal_fit_threshold，库默认0.99、Notebook为0.95），按第5节决定解析细分或完整样条挤出。终末 VSA 不重新进入切割，不能借此改变用户确认的阶段顺序。“没有凹线”也不等于 part-surface 一致性已得到证明。

`mesh_segment(..., cut_mode='auto', timing_stats=None)` 返回 `v/f/patch` 字典列表。auto 在非闭合凹线入口先过滤孔线；仅没有排除孔线且仍有开放候选时检查特殊情况；tracing 跳过特殊策略；显式 joint 在 GraphCut 前尝试参考面族，以免先切散参考面，失败仍尝试 GraphCut，但不进入人工 tracing。auto 的人工后备仍需选线/选参考面，尚非 ABC 全自动批处理。

未传初始分区时调用非 VSA pre_split；Notebook 已有分区可以复用。子 part 不沿用旧 VSA 标签。所有切割结果按共享完整边分解，只有顶点接触的面不算连通，一刀可返回三个以上 Object，不只保留两侧大块。

2026-11-04 收尾时静态核实 Notebook 启用输入为 `example_data/selected/00024082_de448e53313b4faa9dff2245_trimesh_049.obj`，该文件在本机存在；注释中的 success/not consistent 是历史分类，不是本次验收。`CUT_MODE=auto`、VSA 50/50；`VISUALIZE_VSA/PARTS=False`、`VISUALIZE_CUTS/SELECTION=True`、`VERBOSE=True`，三个写出开关均为 False。输入使用 `utils.mesh_utils.read_triangle_mesh()` 的 trimesh 保序读取；本次未执行 Notebook、GUI 或写出。

| 参数 | 库默认值 | 当前 Notebook |
|---|---|---|
| `pre_split.feature_angle_degrees` / `mesh_segment.pre_split_angle_degrees` | `82.5°` | `PRE_SPLIT_FEATURE_ANGLE_DEGREES=83` |
| `primitive_fit_threshold` | `0.9` | `PRIMITIVE_FIT_THRESHOLD=0.90` |
| `terminal_fit_threshold` | `TERMINAL_FIT_THRESHOLD=0.99` | `TERMINAL_FIT_THRESHOLD=0.95` |

上述角度必须在 `(0,90)`，拟合阈值必须在 `(0,1)`。Notebook将角度/粗拟合传给预分割，并将三者传给主流程；子 part 重建时继续使用同一预分割/粗拟合设置。终末阈值传给终末细化及锯齿 G1 网络归并，不覆盖 Torus 的独立接受下限。

## 3. 模块职责与重复实现

| 模块 | 当前职责 |
|---|---|
| `patch_segment/core.py` | 特征预分割、VSA与局部子网格 |
| `patch_segment/surface_fitting.py` | 五类解析/样条支持、粗/终末阈值、合并检验与复杂度 |
| `patch_segment/boundary_optimization.py` | 原网格边上的拓扑安全标签优化、平面支持校准、解析 G1 seam 局部正则，以及独立的锯齿 G1 网络样条归并 |
| `patch_graph/patch_mesh.py` | patch映射、图、缓存、拟合合并与终末识别；重复/不可达实验方法已清理 |
| `cutting/hierarchical.py` | 阶段门控、工作栈及全部子分量调度，补洞调用仍禁用 |
| `cutting/cut.py` | GraphCut、参数切割、人工凹线/参考面选择及特殊策略入口 |
| `cutting/surface.py` | 六类参考面、统一求交图、最短可分离闭环与受约束三角化 |
| `cutting/joint.py` | 同参/旋转等价参考面族、环绕凹线连接、互补闭环与共面归属 |
| `cutting/components.py` | 共享边面连通分量及全部Object拆分 |
| `primitive_fitting/parameters.py` | 命名参数字典及旧向量访问兼容 |
| `primitive_fitting/spline_extrusion.py` | Seg/CSG共用B样条轮廓、挤出参数和残差 |
| `utils/seg_timing.py` | 分阶段含子调用/自身耗时，排除人工输入等待 |
| `patch_graph/hole_features.py`、`region_topology.py` | 孔来源注解、区域拓扑证书 |
| `utils/mesh_utils.py` | 凹凸边/链、子网格、分块展示与保序PLY/SEG导出 |

cut.py中旧PlaneTracingCut/CylinderTracingCut类仍可被外部直接调用；默认非闭合分派使用surface.py，不再由旧两类执行。cutting/graph_cut.py中的minimum-cut、GraphCut及参数切割语义仍独立；不能仅因名字相近合并。hole_filling及其他离线/实验入口不等于活动链已统一验收。

按 `mesh_segmentation.ipynb → pre_split/mesh_segment` 的当前递归导入核对，活动源码可达边界为 22 个文件：`cutting/{components,cut,graph_cut,hierarchical,joint,surface}.py`、`geometry/{geometry_computation,geometry_process}.py`、`patch_graph/{hole_features,patch_mesh,region_topology}.py`、`patch_segment/{boundary_optimization,core,surface_fitting}.py`、`primitive_fitting/{fitting,geometry_primitive,parameters,primitives_2d,spline_extrusion}.py`、`utils/{mesh_utils,seg_timing,vtk_render}.py`。禁用的 HoleFilling、注释调用的 CylinderHoleFilling、未使用的 sklearn 及多余 Matplotlib/SciPy 导入不再由活动入口冷启动加载；这不表示对应离线能力已删除或验收。

## 4. 凹凸边检测与初始分割

`get_border_edge` 对相邻三角形中心 c0、c1 和单位法向 n0、n1 计算：

`m = 0.5 * (n0·normalize(c1-c0) + n1·normalize(c0-c1))`。

主阈值为 `tau=cos(theta)`：`m>=tau` 记凹边、`m<=-tau` 记凸边；另有 `abs(n0·n1)<cos(22.5°)` 时按 m 符号分类的分支。它结合了中心/法向方向及二面角信息，不能简写成只有一项二面角阈值。结果行格式为 `[OpenMesh edge_id, vertex0, vertex1]`。

`pre_split` 的 theta 取 `feature_angle_degrees`（库默认82.5°，当前Notebook显式83°），随后把凹、凸 edge_id 都作为阻断边。`split` 批量构造三角形对偶图的 SciPy 稀疏邻接，移除阻断邻接后调用 `scipy.sparse.csgraph.connected_components`；这一步不是优化能量的 minimum-cut。patch graph 的邻接类别使用 `get_single_edge_convexity` 的 82.5° 局部判据，并按界面 mesh edge 的实际长度投票；它与 pre-split 属于不同层级，预分割参数不改变 patch graph 的局部阈值。

`get_border_edge` 使用 OpenMesh `ef_indices/ev_indices` 批量计算上述相同判据；边界边不访问 face_id=-1，`get_boundary=True` 时单独返回。`split` 仅加入有效面与内部邻接，保留孤立单面，输出没有 -1 面。2026-10-22 当前 28,360 面样例中，`split` 微基准约 `0.293s → 0.006s`，完整 `pre_split(use_vsa=False)` 约 `0.355s → 0.048s`，均输出 108 个区域；该单样例数据不代表所有模型或完整 Notebook 同比。`get_single_edge_convexity` 去除等价的 acos→cos 往返，并显式处理边界/重合中心。

## 5. 预分割拟合、终末识别与边界优化

pre_split(use_vsa=False)只做凹凸特征分区；主循环先使用Plane/Cylinder/Sphere/Cone/Torus五类，按 `primitive_fit_threshold`（默认0.9）拟合与合并，再反复cut。完整样条挤出不在粗阶段抢先解释多个平滑连接的解析基元。独立pre_split(use_vsa=True)不是主循环的启用方式。`SurfaceFitter` 对高自由度 Torus 使用`rate > max(调用方阈值, 0.99)` 的接受门槛，终末识别及合并参数复用一致执行；普通解析面仍使用调用方阈值。该规则用于阻止双曲抛物面等被近似 Torus 提前吸收，不表示真实 Torus 必须覆盖任意复杂混合 patch。

finish_part在无凹线或可用cut均失败后调用终末识别。`refine_unfitted_patches(fit_threshold=TERMINAL_FIT_THRESHOLD)` 处理Others及rate≤该阈值且版本尚未细化的解析patch；主流程传入 `terminal_fit_threshold`，当前Notebook为0.95：

1. 弱解析patch先严格尝试整片五类重拟合；成功则保留整片解析支持。
2. 否则局部VSA（默认50代理/50迭代）→ 严格五类拟合/相邻合并，使用父part面ID映回原分区。若仍含Others，且至少3个严格接受、半径不超过局部bbox对角线的Cylinder，尝试按面中心相对区域面积中心确定有向轴，5°内归为同一臂。至少3个方向组且各组均重拟合为Cylinder时，使用 `_data` 的距离/法向代价将所有局部面分配给最低代价圆柱，再逐组重拟合；全为Cylinder才替换试验分区。该分支是启发式，没有额外的连通性/拓扑等价验收或多臂布尔语义证明。
3. 解析复杂度取独立参数数之和加边界数；完整且成本≤15的紧凑分解优先接受。其余情况与样条挤出复杂度（二维独立控制点数×2+7）比较；分解不完整或解析成本≥样条成本时优先样条（相等也选样条）。原弱解析patch不会因不完整或过碎的解析试验被盲目替换；Others可保留有用的部分分解。失败保留原模型或unknown并记录原因。
4. 接受后严格解析合并，并在本次VSA来源域内优化边界。refined_version避免同版本重复细化；终末结果不重新触发cut。用户回答n时不执行本阶段。

VSA不增删几何、不跨part，输出proxy_cluster（全局face簇）、region_cluster及显示用face_color。随机初始代理采用无放回采样，代理数超过面数或参数非正时明确报错；面邻接通过 NumPy 排序/批量填充构造，超过两个面的非流形边明确拒绝。L2 代理矩阵、总体误差和法向误差使用批量 NumPy 计算。组件内部仍保持既有 DFS 遍历顺序，以保留固定随机种子下的历史确定性；实际proxy数受面数、连通分量、迭代/零误差门控影响，不保证固定K。退化几何和噪声输入仍没有普遍质量保证。

`merge_jagged_g1_components` 在 finish_part 的终末细化之后始终尝试，不要求存在VSA来源。候选边须为flat（border_type=3）、两侧均为五类解析面、接缝至少20顶点、无分支、端点数为0或2、局部转角95分位>20°，且拟合法向G1夹角90分位≤15°。仅处理包含至少2条候选接缝的连通网络；网络内所有邻接边还须flat/G1。一个SplineExtrusion须同时在并集和每个原patch上得分严格大于调用方终末阈值，才将整组归并为最小patch ID。该步骤保持v/f，但会减少patch数量、删除内部接缝；与下述保持ID/数量/拓扑的二元窄带优化是不同操作。当前没有相同的区域拓扑/孔语义保护或样条复杂度比较，不能把“锯齿且近G1”当成语义缝必为伪边界的证明。统计为 `boundary_regularization_stats` 的 candidate_seams/attempted_components/merged_components/merged_patches，计时阶段为 `boundary.regularize`。

`optimize_boundaries(border_type, allowed_faces, band_rings=3, length_weight=.35, g1_length_weight=.5, g1_angle_degrees=10., max_passes=2)` 在现有边图上逐对相邻标签做窄带二元min-cut。数据项含固定解析支撑的顶点距离、法向残差、观测与解析主曲率差；长度/距离/面积按中位边长和正面积归一化。非负边代价使用曲率跳跃和主方向置信度，未实现高阶转角项。

对 Plane/Cylinder/Sphere/Cone/Torus 两侧解析模型，在当前 seam 的 mesh-edge 中点计算预测法向；使用绝对点积兼容法向朝向差异，法向夹角90分位不超过 `g1_angle_degrees` 时认证为 G1。SplineExtrusion 不参与该认证。普通 seam 保持 `length_weight=.35`；G1 pair 仅在当前两个标签的二元 band 内使用 `max(length_weight, g1_length_weight)=.5`，与第三个固定 patch 的边仍用普通权重。该约束完全由拟合几何决定，生产实现不读取 ABC GT。

观测曲率先由排除35°尖折的两环法向变化估计。2026-10-21补充平面支持校准：对允许域内已有Plane，从最接近拟合方向的原面法向取种子；要求方向差小（点积≥1−1e−4）且种子到拟合平面距离≤0.1h。以种子平面检查所有允许面：三顶点距面≤1e−6h、法向点积绝对值≥1−1e−8。当前Plane中至少3个面、且面积超过其允许面集一半支持该平面时，将所有符合条件的允许面曲率置零、方向置信度置零、标记可靠。h为中位内部边长。这纠正跨接缝估计把曲面曲率泄漏到平面的偏差，也允许错分给曲面的平面三角形返回；不只依据当前标签置零，不将整个曲面压成平面。校准只改变曲率证据，既有接受后的复拟合负责更新模型参数。

保护非VSA面、非流形邻面、窄带外核心、非空锚点、域内三标签交汇及域内锐边。物理开放边不移动，但相邻允许标签可纠正；VSA端点可沿固定外部端盖移动，受保护锐边的“是否分区边界”状态不变。两个VSA标签加固定端盖不按内部三标签交汇冻结。

候选须严格降低本次固定模型能量，保持区域欧拉数/连通性/边界环/顶点link流形性、patch邻接及交汇，并通过原支持score>0.9检验。必要时做拓扑安全逐面投影，再复验同一能量与完整区域拓扑。接受后原地同步分区/G、复拟合变化面集和重算边界。v/f、patch数量与ID不因本优化改变；方法不创建已被合并删除的分界。

统计保存在boundary_optimization_stats，包含attempts/accepted/moved_faces/topology_projected/rejected_topology/rejected_fit/energy_gain、优化前后内部边界长度、supported_planar_faces及唯一 `g1_pairs` 数。移动数是各次累计，长度统计当前part全部内部patch边界。00140223恢复圆环和00023576消除G1锯齿均为原网格上的标签结果，没有硬套曲线、移动顶点或重网格；不能据此保证所有边界必为解析曲线、G2/同支持语义缝可恢复。

### 5.1 切割前孔区域归属与 Line 分类

`patch_graph/hole_features.py` 的 `annotate_holes(pm, source_context=...)` 只注解图，不改变分区。主流程在切割确认前、以及终末处理后调用；最初输入为 `original`，切割子part为 `cut_part`。子part有完整原孔来源时先继承注解；缺少或不完整时保守unknown，不把人工切口认作原孔口。独立调用默认original，外部调用者必须为切割产物显式传入cut_part；闭合性不能代替来源声明。

首先要求原输入单连通、无缺面/退化面、边和顶点流形、绕向一致且带符号体积为正。识别Cylinder/Cone真实法向与解析外法向相反的内侧壁，沿全部patch邻接扩展同轴内壁和径向向内的Torus过渡，不限于凹边。相邻同向共面patch可作虚拟并集，不改原标签。同轴环形Plane肩面须有两个完整横截面环且全部邻接内壁/过渡面；它加入孔内部区域，不能当封底。实际封底要求完整盘面、一个环、chi=1且全部边界接本孔；支持Plane盘底及收至轴上的Cone钻尖。内向Sphere现可加入相邻轴系的过渡区域：超过90%的面法向与球外法向点积<−0.8，球心到相邻轴线距离≤max(容差,0.02倍球半径)；仅邻接这些球面的单环Plane盘面也可作为底面候选。它仍需后续完整区域/孔口/底朝向检查；这不表示通用球面底或自由曲面孔均已支持。

对整个轴对称内部区域提取全部边界环。每孔口必须是同轴完整横截面环，并对应区域外横向Plane基面的内环；核对外面法向朝孔轴极值外侧，基面在开口外部。盲孔还须一个孔口、实际封底朝向孔口、区域chi=1；贯穿孔须两个不同轴向位置孔口、无封底、区域chi=0。单独侧壁的两环不会绕过基面内环/封底验证。

平面多边形贯穿孔另行认证：内向Plane侧壁必须组成至少三面的凹循环，其并集为单一流形环带、chi=0且恰有两个边界环；两个环分别须为不同外部共面组的内环，两端外面近似平行、法向相反，所有侧壁法向近似垂直孔轴并指向通道内部。该证书覆盖矩形/多边形贯穿孔，同时拒绝普通凹槽和偶然闭合的凹平面链。在此之外还有较宽松的局部规则：单一内向Cylinder区域为单环盘（chi=1）、无已识别底面、唯一外部支持且邻接为concave时可记blind；至少3个平面构成的concave区域为完整单环流形盘、唯一外部支持时也可记blind，底面列表可为空。平面through候选还会从“中心支持+周边循环”的邻接图恢复周边子循环。平面concave环带（chi=0、两环）若唯一关联一个已认证曲孔，另一侧只有一个外部支持或全部为内壁，可作为transition并入该孔。这些附加规则不都执行标准轴对称孔的横截面/外基面/独立底面检查，应视为当前实现的启发式分类，尚非任意凹槽均可排除的严格证书。复杂相交、多出口、自由曲面和证据不足情形仍可能unknown。

图属性 `hole_context/hole_unknown_reason/hole_features` 保存来源、拒绝原因及特征列表；每特征含id/type/patches/wall_patches/shoulder_patches/transition_patches/bottom_patches/mouths/boundary_loops/chi/evidence。节点 `hole_ids/hole_roles`、边 `hole_ids` 关联特征。分区或拟合更新后须重新调用annotate_holes，活动入口已按此顺序调用。

孔来源传承：original认证后 `_build_hole_provenance` 保存blind/through特征、逐面 `face_hole_ids` 与各特征表面积。GraphCut和统一surface/joint分量输出 `source_faces`（每个子面指向直接父part中的面，细分可多对一）；`split_objects` 随分量重排该数组。`propagate_hole_provenance` 只在索引形状/范围有效，且子part保留的该孔面积与原面积差≤max(原面积×1e−6,机器精度×max(原面积,1)×1000)时继承，重新编号并标记 `source_context=inherited_original`。缺失映射或只保留部分孔面不继承。子part通过 `_hole_face_ids` 做整线逐段归属，避免patch重新合并后的宽泛标记误用于所有面。继承特征中的旧patch/边界顶点字段是原孔元数据，不应当作子part当前索引；这仍不是通用原始face/cut_id/generated-cap导出契约，面积检查也没有另作几何等价验证。

`line_hole_info(pm, vertices)` 对完整聚合链逐段取得相邻face的hole_ids（继承时用逐面来源，否则用patch注解），并对全链取交集；只有恰好一个共同feature且类型为blind/through时，`is_certified_hole_line`才允许排除。部分重合、跨多个孔、来源不明或unknown均继续作为非孔候选，Line闭合本身不是孔证据。GraphCut复制patch graph后只删除非孔凹边，保留认证孔边的连通性；ConcaveCurveCut在特殊分派和用户显示之前过滤完整孔线，对剩余候选重新连续编号；仅剩一条时自动选择Line 0，多条时提示编号/孔类型并校验索引范围。闭合且由多条border组成的链归闭环切割，不再交给人工沿面选择。若孔线与普通线共存，不让扫描全图的特殊分派绕过过滤；若全为孔线则直接报告无非孔切割线。历史00023435诊断为7条concave line中4条四边形贯穿孔线排除、3条保留；当前输入/阈值变化后未复测。

上述孔线保护直接作用于GraphCut与ConcaveCurveCut。显式 `cut_mode=joint` 会在GraphCut之前直接调用JointSurfaceCut，不经过ConcaveCurveCut整线过滤；不能把auto的防绕过规则推广为joint模式的同等孔保护。

参考只采用“先组成区域再分类”和完整区域外边界环思想，并增加当前mesh所需完整性/孔口/封底检查：[Lai等2020](https://www.ijmerr.com/uploadfile/2020/0720/20200720015836456.pdf)、[Muraleedharan等，第3.4节，作者稿](https://www.researchgate.net/publication/318598351_Random_cutting_plane_approach_for_identifying_volumetric_features_in_a_CAD_mesh_model)，DOI 10.1016/j.cag.2017.07.025（最终卷期2018，稿件2017）。没有复现两篇论文的全部B-rep/随机截平面流程。

## 6. Patch graph 与基元合并

`PatchMesh` 从内存簇构造，`InitPatchMesh` 从簇文本读取。核心字段：

| 字段 | 含义 |
|---|---|
| `v/f` | 当前 part 的局部顶点与三角形 |
| `patch2f` / `patch2v` | patch 到局部面/顶点索引 |
| `f2patch` | 当前每个面的所属 patch |
| `om_mesh` | OpenMesh 半边拓扑 |
| `graph` | NetworkX Graph；共享完整边才相邻 |
| node `v/f/type/params/fit_rate` | patch 支撑与拟合结果 |
| node `version/fitted_version` | 面集版本与拟合缓存版本 |
| edge `border_type/convexity/border_v/mesh_edges/dirty` | 凹凸类别、评分、边界链、共享边及缓存失效状态 |

`get_patch_type(allow_spline=False)`共用surface_fitting，粗阶段按Plane→Cylinder→Sphere→Cone→Torus首个rate>0.9接受，否则Others；与CSG候选比较策略不同。样条是终末阶段完整表面后备，不参与粗cut前的抢先分类；独立allow_spline接口不能改变主链门控。节点只在版本变化时拟合，复用网格属性和PrimitiveFitting；终末阈值/复杂度见第5节。

`get_border_type` 将真实界面mesh edge逐条交给局部有符号二面角分类，并按edge实际长度投票；并列时保守记flat。由整体边界直线、两侧邻域中心和面积加权patch法向得到的量只取绝对值、作为Graph Cut非负强度，不再决定concave/convex符号。边界类型为整数1=concave、2=convex、3=flat，convexity为独立非负浮点字段。该改动修复00023576中patch pair `(1,2)`、`(2,4)`各154条局部边均为convex却被平均法向翻转的问题；核对时该模型7条patch邻接边均为convex。`get_all_borders` 仅计算dirty边，合并只使受影响邻边失效。

`combine_patches_by_fitting()` 的流程：

1. 真实共享网格边的相邻 patch 全部可候选，包括 Others 和非 flat 边；队列按较小 patch 的面数、并集面数、ID 排序。
2. 接缝中点处两侧实际法向必须能由同一光滑曲面解释。曲面法向容差最大为20°，无向夹角超过40°的接缝不能同时命中。预筛共同可能命中比例需 >`2*0.9-1=0.8`；最终候选对每侧分别要求 >0.9，Plane 容差10°，其余20°。该约束拒绝盒体尖角，允许光滑曲面的凹/凸接缝；不按 border_type 禁止合并。
3. 优先验证现有参数对并集的几何/法向命中率；不成立再重拟合并集。Plane 优先，再试父节点已有类型和剩余类型；已有类型仅影响顺序。
4. 同一参数必须分别通过两侧原 patch 的几何/法向检查，距离尺度取并集；防止小 patch 被总体命中率掩盖。参数复用也执行相同检查。通过后才更新 G 与映射；fit_rate 为实际验证值。
5. 节点版本使旧队列项失效，仅重排受影响邻居；同一节点对/版本的失败不再重试。返回 `attempts/merges/stale/reused_fits/rejected_seams`，同时保存在 `merge_stats`。相同分区重复调用复用失败缓存；重分区使其失效。

`set_partition` 校验非负整数稀疏 patch ID、面范围与每面恰好一次归属，完整校验成功后才替换映射。`construct_graph` 在同一个 G 对象上重建；合并原地同步 graph、patch2f/patch2v、f2patch/v2patch、邻接和缓存，删除失效 ID。ID 不强行连续，列表位置不等于 patch_id。邻接由共享边索引构造，替代全 patch 两两求交。旧实验 `combine_patches_by_border/combine_plane_patches` 不在活动主链，未作为统一五类合并 API 验收。

### 6.1 共享 primitive fitting：输入与命名参数

入口PrimitiveFitting(v, f=None, f_normal=None, f_center=None, f_area=None, *, v_normal=None)验证有限坐标、整数索引/范围、维度及非负面积。单面及其属性规范形状；空面/无f为点云，可提供v_normal或使用多尺度PCA估计法向。fit_*(ids, is_v_id=False)支持整数/一维索引/布尔掩码并去重，非法索引抛异常。

外层仍为 `(float fit_rate, params)`；PrimitiveFitting公开wrapper现在返回FittingParameters（dict子类）。低层geometry_primitive数值求解器仍可保留紧凑向量，不应混淆两层。合法失败用rate=0及无效命名参数表示；必须同时检查rate和parameters_valid，有限参数不等于成功。

| 类型 | 命名字段 |
|---|---|
| Plane | normal、offset；方程normal·x+offset=0 |
| Cylinder | axis_point、axis、radius |
| Sphere | center、radius |
| Cone | apex、axis、half_angle（弧度，正向锥面） |
| Torus | center、axis、major_radius、minor_radius（环形环面） |
| ExtrusionDirection | axis；仅法向零空间假设，不是完整表面 |
| SplineExtrusion | axis_point、axis、basis、extent；spline_degree/knots/control_points/periodic；采样轮廓与控制网等 |

各字段还有type/valid。新调用者按字段名访问；旧整数/切片、np.asarray及tolist仅提供数值兼容视图。完整样条不得通过该视图序列化：使用as_dict()保留轮廓、方向与范围等全部参数。

Plane仍用居中SVD、相对秩和10°法向检验；Cylinder用法向/点PCA轴候选、圆初值及联合轴线优化；Sphere用归一化代数初值和soft_l1几何优化；Cone用切平面apex、母线协方差轴及几何多初值/正向域；Torus用PCA轴、子午圆初值及联合优化，要求至少9点且R>r>0。其余解析面法向阈值20°。默认几何容差约0.01L，数值搜索按局部尺度归一、有限点抽样求解并全选择检验。参数界限/退化拒绝是数值保护，不证明数学上不存在相应曲面。解析fit_rate为唯一顶点几何与法向命中率的较小者，不是面积覆盖率。

fit_extrusion_direction保留不减均值的法向零空间n·axis≈0检验。fit_extrusion/fit_spline_extrusion则恢复端部有序截面、拟合开/周期B样条，并验证位置与法向；仅方向通过不算成功，也不人为封闭开截面或把多环当单环。曲面为：

`S(u,t)=axis_point+basis*C(u)+t*axis，t∈extent`。

primitive_fitting/spline_extrusion.py抽取并共用CSG的轮廓环、周期样条与挤出参数逻辑；Seg也支持合法开轮廓。参数含spline_degree、spline_knots、二维spline_control_points、spline_periodic、polygon采样，以及surface_degree_u/v、surface_knots_u/v、surface_control_net等。CSG仍有自身的特征/候选组织、占据与导出流程，复用拟合表示不等于Seg输出已成为CSG实体。

## 7. 闭环凹线与两类“图割”

cut_by_concave_border直接构造GraphCut；GraphCut复制所需图状态，不深拷贝整个PatchMesh。仅删除不含认证孔border的border_type=1邻接边后取连通分量，当足以分开表面时返回多个part。它不是独立cycle-basis证明；命名中的circle不保证解析意义的圆。

cutting/graph_cut.py的graph_min_cut使用面积一元项与凹凸容量运行minimum-cut，是另一个候选策略。空图直接返回空映射；全零总面积、负数/非有限面积以及负数/非有限容量均明确拒绝，避免除零或把非法权重传给 NetworkX。二者语义不混同。活动GraphCut及全局PlaneCut/CylinderCut不自动封口；所有切割结果再按共享边拆出全部独立分量。

## 8. 非闭环选择与切割策略

BorderType.cut_by_concave_curve通过ConcaveCurveCut分派。auto模式先过滤整条孔线与归属闭环切割的多段闭环；仅没有排除孔线且有开放候选时先检查特殊策略，再进入选线/选参考面；tracing模式用try_special_cases=False绕过特殊策略。凹线仍按拓扑连接为两端点链，包括拐角，不因短边/转角随意拆分。单边最多两侧参考面，多段链最多首尾两段的四侧参考面，重复支持可去重；一个共同patch可作候选，但仍须通过求交/闭合/可分离检查，不能无条件保证可切。

### 8.1 六类统一沿面追踪

`ReferenceSurface`支持Plane/Cylinder/Sphere/Cone/Torus/SplineExtrusion；非闭合候选由`SurfaceTracingCut`沿选定支持面追踪。闭合候选的既有PlaneCut/CylinderCut参数分派保留。旧PlaneTracingCut/CylinderTracingCut不是默认活动分派，旧类直接调用不据此宣称更快或更准。

统一内核在原三角形上构造支持面的零值交线图，缓存支持值/边根/样条采样，必要时自适应细分求交；共面片作为二维区域处理，不把其内部三角边任意当返回路径。默认距离容差2e−6L、曲线容差max(10倍距离容差,2e−4L)、最大深度7；L为bbox对角线。仅受影响的面做受约束三角化，保留来源patch。

移除guide内部与原guide边后，按连接长度枚举返回路径，默认max_paths=32。guide与返回路径的并集必须连通且各顶点度为2；阻断精化面邻接后必须可分离、每条必需guide内部边确实跨分量，且无超过两面的边。按最短可接受闭环优先，并非保证所有几何上可能的闭合路径都已搜索。Torus上闭环可不分离，不能仅靠“找到了环”宣布切割成功。

SurfaceCutError.reason区分无返回路、不分离、路径预算耗尽、求交歧义等。分辨率/路径预算下失败不证明解析解不存在；成功也是容差下离散验收，不承诺任意曲面必闭合或全局最优。传入reference_p_id时，若某个结果分量的全部source_faces仅来自该参考patch，则增加 `reference_only_paths` 并尝试下一条路径，避免只剥出参考面；这不是全局实体体积验收。输出不含cap。

### 8.2 同参/旋转等价参考面族与互补闭环

JointSurfaceCut自动聚合同参Plane/Cylinder/Sphere/Cone/Torus支持；比较时规范轴向、轴点规范自由度和参数容差。旋转等价的平面族构造凸包络场 `F(x)=max_i(n_i·x+d_i)`，各n_i为单位法向；从圆柱或重复平面法向/偏移恢复轴与中心，避免前面闭环切割移走圆柱后失去入口。候选要求参考patch不相邻、支持残差合格、至少两条非分支开guide，并按绕轴角度排序。这里不把一般SplineExtrusion的同参/旋转等价自动推断当成已实现能力。

同一参考patch上的成对guide用共同中心代表一个角位置，`_angular_pattern` 至少需要三个有guide的参考位置；不足三个或投影退化会返回None，并使该joint候选被跳过。通过此门槛后的近似等角只作排序优先项，非等角不构成拒绝条件。非等角但能形成合法分离边界的候选仍可尝试。所有判据由几何生成，不依赖模型ID。

每对连续guide有两个遍历方向；端点组合的连接路在同一求交图上求最短路，循环二状态DP分别从两个初始方向生成至多两个不同简单闭环。去重后统一三角化一次：
- 若两环互补，先尝试在同一轮共同分割，保留原凹线/参考面信息；不等第一刀结束后重新寻找可能已经消失的凹线。
- 直接阻断两环会孤立共面参考片，故先对并集分出的区域按F正负归属。共面片在外法向n处用中央差分估计∂F/∂n；导数为正时实体内侧x−εn属于F<0，导数为负反之。ε=max(曲线容差,10倍距离容差)，导数阈值1e−3。恢复同侧区域间连接，再验guide分离，拒绝只含参考片的独立区域。
- 区域同时有显著正负值、共面归属不一致/不明确、拓扑不合法时，不强制合并，回退按长度优先的单环方案。单环也不成立再走auto的人工后备。

法向归属来自定向实体局部内外关系；只有支持场局部方向可辨且有限差分/分辨率检查通过时成立，不能当成任意非流形/切触输入的通用布尔证明。统计包括closure_mode=single|complementary、closed_circles、connector_lengths、angular_*、分量数及耗时；日志打印闭合模式。

### 8.3 切后全部连通分量

split_face_components保存每个新三角形的来源patch及 `source_faces` 直接父面映射；components.face_components/split_objects按共享完整边拆分所有分量。一次cut允许返回任意多个Object，顶点接触不合并，不能按两侧分组后只留下两个Object。互补切割还须恢复同侧共面片连接，不能把裸双环产生的零厚片直接当实体结果；是否封口与全局体积验收仍是独立问题。

## 9. Hole filling 与切割终止

_prepare_part中的HoleFilling提示、调用和补面追加仍注释。统一沿面和joint均不生成cap；返回的独立表面分量不自动成为闭合B-rep实体。

独立HoleFilling仍有单boundary_loop/多环覆盖限制；CylinderHoleFilling的调用次序翻面问题没有在本迭代统一解决。独立补洞实现存在不等于主链已启用。

无凹边或两类cut都失败时进入finish_part，按第5节终末细化，然后结束该part；失败仍保留“凹边存在”的日志，不能冒充成功。输入n停止当前part且不运行终末VSA。成功但没有返回任何子part时报错，所有子part重新特征分区并独立迭代。无进展检测、通用原始source-face/cap契约、全局封口及实体体积一致性仍有未完成范围；当前仅有第5.1节的局部父面映射与完整原孔继承。

## 10. 与 CSG 的接口现状和目标

当前 CSG `prepare_patch_graph` 消费按面 RGB 标记的 PLY，按唯一 RGB 分组并重新拟合，产生 results 列表和普通 dict 图；segmentation 的 NetworkX 图不能直接传入。`write_ply_file` 当前通过 trimesh 默认处理构造网格，不能保证保持全部原面/顶点索引。

### 10.1 合并 objects 与分离保存 PLY / SEG

Notebook 最终展示/导出单元使用 `INPUT_MESH.stem` 生成 `example_results/abc/{model_name}/`。配置中保留 `WRITE_PLY=False` / `WRITE_PROXY_CLUSTER=False`，但当前Notebook没有引用二者的实际写出分支；`WRITE_FINAL_RESULT=False` 才直接控制最终两个文件保存。本轮保留用户配置，诊断脚本不执行Notebook保存分支。结果展示独立于保存开关。

- `merge_segmented_objects(objects) -> (v, f, face_seg_ids)`：仅合并，不写文件。按 objects 顺序拼接顶点/面，面索引增加累计顶点偏移，不焊接重合顶点、不删面、不重排面。`patch` 支持列表或字典，按列表顺序或字典插入顺序遍历非空 patch，分配连续全局 ID `0..K-1`；不同 object 的相同局部 patch_id 仍分配不同 ID。空 patch 不占编号。缺失/重复面归属、非整数及越界索引报错；不静默修复分区。
- `write_seg_ply(v, f, face_seg_ids, ply_path)`：独立保存 `seg.ply`，通过 `trimesh.Trimesh(..., process=False)` 保留面顺序。第 i 个分块使用公用 `colors[i]`，RGB 按 `(colors[face_seg_ids] * 255).astype(uint8)` 写入面属性。当前调色板有 500 色；ID 超出颜色表时明确报错，不循环复用颜色。
- `write_seg_file(face_seg_ids, seg_path)`：独立保存纯文本 `seg.seg`，无头部，每行一个非负整数。第 j 行对应合并后、以及 PLY 中的第 j 个面；编号从 0 开始。该函数不依赖颜色表，亦可单独调用。两个保存函数各自创建父目录。

```python
seg_v, seg_f, seg_ids = merge_segmented_objects(objects)
output_dir = Path("example_results") / "abc" / INPUT_MESH.stem
write_seg_ply(seg_v, seg_f, seg_ids, output_dir / "seg.ply")
write_seg_file(seg_ids, output_dir / "seg.seg")
```

编号是本次导出时的全局分块标签，不保证不同切割顺序或不同运行间稳定；这两个文件不额外记录 part_id、source_face_ids 或 generated-cap 来源，也不自动滤除内部补面。现有通用 `write_ply_file` 保持原行为，新的保序保证仅适用于 `write_seg_ply`。

2026-10-16：在第 3 节 `# show results` 处调用 `utils.mesh_utils.show_segmentation_results(objects)`。按 object 顺序先打印该 object 的顶点/面/非空 patch 数与三角形面积，再逐 patch 打印局部 patch_id、全局 seg_id、使用的顶点数、面数及面积，随后显示该 object 的 colored mesh。最后打印合并后的简略总数/面积和 `seg_id:faces`，并显示整体 colored mesh。面积是拼接三角形的面积之和，不作重合面去重或实体并集面积解释。

展示与导出共用 `merge_segmented_objects` 的全局编号，颜色均为 `colors[seg_id]`，跨 object 的同号局部 patch 不合并/不重用编号。空 patch 显示 seg_id 为 `-`、计数/面积为 0，不占颜色；单面网格向 meshplot 传一维 RGB，避开其将 `(1,3)` 误解释为单色数组的索引错误。超过调色板容量时明确报错。

函数返回 `(seg_v, seg_f, seg_ids)` 供已有保存分支复用，不写文件、不重新拟合。当前 objects 没有拟合类型/参数元数据，所列 patch info 是实际几何统计；不伪造分类。只有WRITE_FINAL_RESULT为True才分别调用两个保存函数；当前保存单元为False。

历史展示验证（2026-10-16）：两 object、稀疏字典 ID、空 patch 的脚本检查通过，确认详情/绘图顺序、全局配色、数组不变和 False 不进入导出；真实 meshplot 单面控件构造通过。当时默认 00023435 的停止路径（继续输入 n）展示检查通过：1 object、15,982 顶点、31,964 面、17 patch，逐 object/整体共两次绘图调用，颜色与导出标签一致。多 object 与默认模型检查使用绘图替身，单面使用真实控件构造；未进行 Notebook 浏览器中的鼠标交互验收，未重写已有结果文件。

### 10.2 后续 CSG 数据契约

需逐步显式传递的字段如下，当前尚非已实现接口：

| 数据 | 用途 |
|---|---|
| `part_id/surface_id` | 实体层与曲面层分离；稳定 ID 不依赖 RGB |
| 原始 `source_face_ids`、顶点/面重映射 | 当前 `source_faces` 只指向直接父part且不随最终PLY/SEG导出；尚需跨层回指初始输入及一对多关系 |
| `is_generated_cap/cut_id` | 区分人工补面与原有可见曲面 |
| `primitive_type/params/residual/normal_quality` | 候选拟合证据，可供 CSG 复核 |
| 有向边界环、邻接、凸凹符号 | 相交、修剪、孔洞及 Boolean 语义 |
| 坐标变换、长度单位和版本 | 保证几何与参数处于同一参考系 |

应同时验证：面覆盖恰一次、局部/原始索引可追溯、边界链有效、补面法向正确、part 体积组合与原网格一致、表面到基元残差和法向两侧占据、CSG 接口回读。一般曲面允许保留 unknown，不靠强行拟合或合并提高“覆盖率”。

## 11. 调试、计时与性能边界

Notebook分开控制VISUALIZE_VSA/PARTS/CUTS/SELECTION、VERBOSE及三个写出开关；关闭自动图不代替人工选线。mesh_segment支持visualize、verbose、visualize_selection、input_fn、visualize_vsa、vsa_max_proxies/iters、cut_mode、timing_stats及第2节三个几何阈值。统一surface/joint计算不依赖旧tracing可视化块。

`_show_selection_plot` 在Jupyter中构造完整Viewer、添加mesh/红线后显式display渲染器并等待0.5秒；非Jupyter沿用mp.plot。选线与参考面提示及read_answer会刷新stdout，使候选显示尽量早于阻塞输入；本次未进行真实GUI验收。

utils.seg_timing.SegTimings和timed/stage记录调用次数、包含子调用的seconds、自身self_seconds，以及wall_seconds/input_seconds/compute_seconds/status。compute是墙钟减人工输入等待，不是CPU时间；嵌套阶段total不可直接相加。Notebook预分割与导出有各自计时上下文，主流程通过timing_stats接收明细；verbose控制SEG-TIME摘要。

已复用共享边/顶点索引、dirty与失败拟合缓存、子网格索引映射、批量边检测/圆柱分类，并减少深拷贝和静默显示开销。2026-10-22 新增稀疏 `split()`、VSA 邻接/矩阵/误差批量化及活动链冷导入清理。surface/joint继续复用求交与三角化；互补双环没有重复完整求交。当前 14,182 顶点、28,360 面样例的读取约 `0.129s`、pre-split 约 `0.048s`；优化依赖具体输入与阶段，不保证完整 Notebook、全部可达代码或所有 ABC 模型同比提速。

## 12. 环境与验证边界

当前设备为Windows，仓库为 `C:/Users/ruan/Desktop/segmentation_reconstruct`。本次读取依赖元数据确认 `D:/anaconda/envs/py39/python.exe` 为Python 3.9.21，pytest 8.3.4、NumPy 2.0.2、SciPy 1.13.1、libigl 2.5.1、OpenMesh 1.2.1、trimesh 4.6.2、meshplot 0.3.3、NetworkX 3.2.1；此环境没有Ruff包元数据。存在安装记录不等于导入或几何运行已验证。此前Linux py39/pytest 8.4.1/Ruff 0.17.1属于另一设备的历史环境。收尾时Seg的kernelspec为py39/语言版本3.9.21，CSG为base/3.12.3，均不能据此断言实际运行内核。需要运行回归时使用 `-B -m pytest -p no:cacheprovider`，必要时限制BLAS/OpenMP线程并将绘图缓存指向临时目录；本次不安装依赖、不运行算法回归。

验证优先使用同模型分割阶段快照，比较面积、绕向、共享边连通性、patch完整覆盖与拓扑。边界径向误差指顶点相对圆的残差；有限弦段与解析圆之间仍有离散误差，不能把顶点误差当整条折线的Hausdorff上界。最新实验不含完整Notebook/GUI、补洞/STEP或ABC批量质量验收。

## 13. 当前验证与历史记录

2026-11-04本次仅完成代码/配置核对、25个变更Python源码及两个Notebook共11个代码单元的AST语法检查、Notebook JSON解析和文档差异检查；没有运行pytest、几何回放、GUI或正式写出。下表均来自既有2026-10-26交接记录，不是对当前提交 `7660185` 的重新执行；当时测试与现在最终源码是否完全一致未经证明：

| 阶段 | 实际结果与范围 |
|---|---|
| Linux读取/性能及可达函数整理（较早阶段） | `227 passed in 42.76s`；Ruff 0.17.1的`F821/F811/B006/B008/B023`、Notebook JSON和当时`git diff --check`通过。带`vc`样例新旧读取均为14,182顶点、28,360面且顺序逐项一致；读取约`0.129s`，`split`约`0.293s → 0.006s`，pre-split约`0.355s → 0.048s`，仍为108区域 |
| 孔线过滤与局部凸凹修复 | 直接相关测试`40 passed`；00023435为7条凹线中4条孔线排除、3条保留；00023576误判的两个pair恢复convex，核对的7条邻接边均为convex |
| 解析G1边界优化 | `tests/test_boundary_optimization.py tests/test_analytic_priority.py tests/test_segmentation_merge.py`为`38 passed in 37.64s`；最后收紧范围为`5 passed, 4 deselected in 19.92s` |
| 00023576离线质量诊断 | 固定随机种子13；pair `(5,6)`的41点边界最大直线偏差和最大转角均为0，长度`6.4716546052 → 6.4642205099`；ABC GT的`majority_area_error=0`、boundary precision/recall均为1。GT只用于诊断，不进入算法 |
| 旧文件检查 | 旧阶段记录`git diff --check`通过；本次文档检查单独见本节开头，不代表算法通过 |

当前源码中已有孔完整继承/缺面拒绝/层级转发、矩形through过滤、局部凸凹分类、G1法向与锯齿网络归并、reference-only路径拒绝及Jupyter候选显示等回归用例，但本次未运行。锯齿网络归并用例替代了样条拟合器，只覆盖归并调度与分区；新增球面/平面盲腔/平面环带附加规则及多圆柱方向重分组没有看到专门的真实几何回归，不将存在分支写成已验收。

未运行/未验收：当前提交的全量或专项测试、当前83°/0.90/0.95配置下的完整Notebook/GUI、完整人工选线、正式结果写出、ABC批量、全部历史模型、HoleFilling、STEP/体积组合、Seg→CSG回读、CSG与DeFillet。13.1–13.9保留有复现价值的历史记录，其中“本轮/当前”仅指各节当时；例如旧00024082的unknown判定、旧停止提示/编号/固定参数不能视为当前行为，现行以1–12节和本节为准。

### 13.1 2026-10-13 整理验证（历史）

- 整理前后逐项相等：盒体/圆柱和真实 `00023435`（31,964 面、17 个初始簇）的 pre_split 簇、region 映射、RGB；固定随机种子的 VSA 分配及现有输入数组行为；零深度调度返回；真实平面参数切割。圆柱参数切割另外与修改前 HEAD 的同一实现比较，两个 part 为 128 / 304 面，几何数组和面簇完全一致。
- `tests/test_segmentation_controls.py`：py39 **13 passed**（2.99 秒），覆盖关闭/开启绘图、安静文本、VSA、簇写出、真实平面/圆柱切割、真实平面补洞、递归开关传递与人工两侧参考面的回放。补洞用例由 10 面恢复 12 面闭合网格，面分区完整。
- `tests/test_primitive_fitting.py`：py39 **25 passed, 1 failed**（2.81 秒）；既有 `test_vertex_id_api_fits_each_supported_surface` 的圆锥率 0.984615 仍未达到 0.99。共享拟合器本轮未改动；此前默认环境缺 OpenMesh 的另一项测试，在 py39 中通过。
- CSG 四组既有回归：Python 3.12 **54 passed**（145.72 秒）。CSG 算法源码和 CSG Notebook 哈希未变；20 模型的 40 个 SCAD/STEP 文件哈希仍符合各自正式报告。没有重新生成已清理的附件。
- 保留的警告：VSA 首轮误差比除零；补洞后 patch 边界空邻域均值/法向归一化；旧 docstring 转义及第三方 traitlets。前两类列入方案阶段 2，未在调试整理中静默处理。
- 未验证：真实 GUI 交互、所有凹线的完整递归、tracing/对称/多孔策略及最终 part-surface consistent 的端到端 CSG 对接。脚本候选回放使用绘图替身，仅验证调用与选择分派，不等于 GUI 验收。

验证命令：

```powershell
D:\anaconda\envs\py39\python.exe -B -m pytest -p no:cacheprovider tests/test_segmentation_controls.py -q
D:\anaconda\envs\py39\python.exe -B -m pytest -p no:cacheprovider tests/test_primitive_fitting.py -q
D:\anaconda\python.exe -B -m pytest -p no:cacheprovider csg/test/test_step.py csg/test/test_validation.py csg/test/test_csg_reconstruction.py csg/test/test_graph_construct.py -q
```

### 13.2 2026-10-14 凹边驱动迭代

接口改为 `mesh_segment(v, f, patch2f=..., ...)`。旧调用的固定次数位置参数须移除；Notebook 与仓库调用点已同步。补洞/拟合/合并抽出 `_prepare_part` 复用，切割策略及其参数不变。继续询问为 `Continue cutting? (y/n) [y]:`，默认 y；无凹边时不会询问或调用切割器。

当前控制回归 **22 passed**（13.41 秒）：覆盖无凹边直接结束、n/空白/大小写回答、非法输入重问、子 part 独立判断和原有处理顺序、超过旧两层预算仍继续，以及既有绘图/补洞/参数切割控制。真实默认模型取 Notebook 当前未注释的 00023435：15,982 顶点、31,964 面，pre_split 得到 17 簇，拟合合并前后均为 8 条凹 patch 边界。依次出现补洞和继续切割提示，继续提示输入 n 后保留 1 个 part，顶点/三角形数组逐项不变；含预分割检查约 8.79 秒。只验证了该模型的停止路径，没有替用户执行人工选线或重建全部切割结果。本轮未改 CSG 或共享拟合算法，也未生成结果附件。

### 13.3 2026-10-14 合并结果导出

新增独立的合并、PLY 保存、SEG 保存函数与 Notebook 第 3 节。`tests/test_segmentation_export.py`：py39 **9 passed**（10.12 秒），包括不同 object 的同号 patch 不合并、稀疏字典 ID/空 patch、重合几何及面顺序/颜色回读、两种格式独立保存、面覆盖冲突与越界拒绝、SEG 不依赖调色板容量。

执行 Notebook 当前默认 00023435 的停止路径（继续提示输入 n），实际运行新增导出单元并回读：1 个 object、15,982 顶点、31,964 面、17 个全局分块；输出位于 `example_results/abc/00023435_385b221a0d58490b84f3edee_trimesh_000/`。PLY 的面数组、面 RGB 和 SEG 标签逐项一致，顶点在 PLY 浮点精度内一致；分割停止路径 9.37 秒，导出及回读 0.12 秒。未执行完整人工切割或 GUI 验收。

补洞当前已按上一轮请求注释；13.2 的 22 passed 为禁用补洞之前的历史结果，既有补洞/提示次数断言不再代表当前行为，该导出轮未修改或全量复跑该控制测试。下文为随后共享拟合器修改的验证。

### 13.4 2026-10-14 六类拟合与无 GT 验证

修改 `primitive_fitting/fitting.py`、`geometry_primitive.py`、`primitives_2d.py`，新增可重放 `primitive_fitting/verify_fitting.py`，扩展已有拟合测试。调度、补洞禁用与 PLY/SEG 导出保持。

- 拟合 **83 passed**；连同导出共 **92 passed**（3.16 秒）。覆盖单面/scalar ID、mask/重复 ID、非法索引/属性、空集/退化、极小尺度/大平移、圆锥 apex、两法向 extrusion、旋转局部 torus、圆与旧公开入口。此前圆锥顶点接口 0.984615 的失败已修复。
- 分割 pre_split / VSA / 参数切割 / 人工参考面子集 **10 passed / 12 deselected**（3.12 秒），不改补洞禁用后过时的断言。既存 VSA 除零 warning 未混入本轮修复。
- 最终共享 CSG 图构建/重建 **30 passed**（110.15 秒，限制数值库 1 线程）。CSG candidate/Boolean/STEP 算法未改；未重跑 STEP 专项和旧 54 项完整组合。
- 当前 Notebook 默认 00023435 的只读停止路径通过：17 初始/17 最终 patch、31,964 面，9.20 秒；继续提示 n 后几何逐项不变，未重写已有分割结果。

`example_data/fitting_test/pointCloud/` 共 100 个 XYZ 点云（310–8100 点），无面/法向/GT。逐份运行六类，固定 seed=0、最多 256 训练点，前后使用相同样本与同一多尺度 PCA 法向。全量 RMS/P95、留出几何、估计法向一致性、参数和每类耗时见 `example_results/fitting_test/fitting_report.json`。法向从完整输入估计，因此留出几何是参数拟合外检验，法向不是独立 GT。原始四页图与残差四页图均已查看，残差颜色范围为 0–0.03 倍输入对角线。

最终 **600 次调用无异常**；候选按复杂度惩罚的几何残差排序，extrusion 只有方向，不与完整曲面按距离竞争。64 个满足留出几何命中率 ≥0.9 且全量估计法向一致率 ≥0.9；36 个保留不确定。这不是 GT 分类准确率，也不证明真实类型唯一。验证 52.20 秒（不含渲染）；旧求解累计 34.51 秒，新 41.39 秒，多初值/额外校验有成本，不能宣称全面提速。torus 的解析 Jacobian 将首轮修改约 31.68 秒降至 15.51 秒；extrusion 仅两法向时用 full SVD，其余用薄 SVD，避免大 patch 的 N×N U 矩阵。

| 类型 | 旧 rate≥0.9 数量 | 新数量 | 旧/新拟合秒数 |
|---|---:|---:|---:|
| Plane | 15 | 15 | 0.023 / 0.031 |
| Cylinder | 26 | 21 | 1.519 / 1.599 |
| Sphere | 22 | 22 | 0.462 / 0.569 |
| Cone | 27 | 15 | 5.787 / 23.652 |
| Torus | 24 | 17 | 26.693 / 15.507 |
| Extrusion | 33 | 23 | 0.024 / 0.029 |

类型可重叠且判据已修正，不能按高分数量升降判断正确率。代表性修正与剩余问题：

- `pointCloud3` / `59`：旧 torus 的全量 RMS/L 为 0.02157 / 0.00896，后者还给出约 2094 的双半径近柱退化解；新多初值/联合优化得到约 `3.36e-12` / `1.79e-14`，留出几何及估计法向均 1.0，渲染系统残差消除。
- `pointCloud5`：旧 torus 主半径趋零、r≈2.645，退化为球面；现不再高分接受这种 torus，sphere 的 RMS/L≈7.49e-16。`28` 的旧 torus R≈8.07、r≈962.79，不能作为环形环面；plane 的 RMS/L≈0.00189 且满足诊断门槛。
- `pointCloud14` / `100`：旧 cone 趋 0.1°、torus 或半径趋很大以近似圆柱；当前 cylinder 的 RMS/L≈9.95e-16 / 9.63e-15。不能以近退化大参数的高 rate 代替更简单曲面证据。
- `pointCloud1/4/11/49/83` 等渲染有明显散点厚度；`83` 最佳候选 RMS/L≈0.02688、留出命中率≈0.384，保留不确定。`85` 是极窄弧片，柱/近柱锥可在容差内相容，诊断通过不证明类型唯一。未用降低门槛/扩大容差提高通过数。

复跑：

```powershell
D:\anaconda\envs\py39\python.exe -B -m primitive_fitting.verify_fitting --render
D:\anaconda\envs\py39\python.exe -B -m pytest -p no:cacheprovider tests/test_primitive_fitting.py tests/test_segmentation_export.py -q
```

不传 `--baseline/--before-geometry` 时仅生成当前结果；历史修改前指标保存在正式 JSON 的 before 字段。后续优先补类型/参数或噪声标注、法向置信度、可识别性、面积/采样权重与稳健类型选择，不以无 GT 门槛通过率作为唯一验收。

### 13.5 2026-10-16 五类相邻合并、两阶段调度及性能

原四条共面条带只能合并为两片，patch2f仍含四个旧ID，剩余边的border_type为元组；现在完全合并为一片，所有映射同步，G引用保持。新增真实Sphere/Cylinder/Cone/Torus拆片再合并、尖角盒体拒绝、小patch独立命中、稀疏ID、失败缓存、分区原子校验、开放/不连通VSA、绕向不变及零误差回归。真实鞍面Others与独立单三角形Plane组合，局部VSA后鞍面细分并合并为两片近似Torus支撑，单面Plane面集/参数不变；该局部近似不证明鞍面真实类型是Torus。

`tests/test_segmentation_merge.py` 新增18项，与控制22、拟合83、导出9合计 **132 passed**（最终复跑19.18秒；此前9.50秒，墙钟随负载变化）。旧补洞/提示次数断言按当前“补洞禁用”更新，不恢复补洞。拟合测试的圆锥图夹具补齐底面归属，以满足完整分区契约。仅余第三方traitlets及旧docstring转义警告；本轮未重跑CSG大套件或100份无GT点云，未修改共享六类求解器或CSG算法。

默认Notebook模型00023435，31,964面，关闭绘图，在同机临时保存修改前源码基线后比较一次首轮预处理（含pre_split、图、拟合、边界、合并与边界刷新）：

| 阶段 | 修改前秒 | 修改后秒 |
|---|---:|---:|
| 特征预分割 | 4.658 | 0.585 |
| PatchMesh构造 | 0.163 | 0.532 |
| 节点拟合 | 0.038 | 0.307 |
| 首次边界分类 | 2.274 | 0.500 |
| 相邻合并 | 0.067 | 0.035 |
| 合并后边界刷新 | 2.432 | 0.000024 |
| 合计 | 9.632 | 1.958 |

约4.9倍/减少80%墙钟，前后均17patch、8条凹patch边界；与临时源码基线逐项核对，1057条凸边、130条凹边及17个面分区完全相同。图索引构造有额外成本，收益主要来自批量边检测、去除预分割重复拟合和边界缓存。本例45对接缝在法向必要条件预筛中拒绝，不触发曲面重拟合。修改前merge阶段带profiler；表为本机单次诊断，不代表所有模型或人工切割时间。扩展五类后若不预筛，本例会做45次各类曲面尝试，profiler测得merge约10.68秒（其中torus约7.30秒）；已避免该回归。

另以真实默认模型回放 `y → line0 → reference0 → n`：闭环自动切割不成立，转人工分支的脚本选择平面，得到两part（14,364面/10patch、17,766面/11patch），耗时10.56秒；两者重走非VSA特征分区，面覆盖各恰好一次，原f不变，总三角形面积1.162054730795936保持。参数切割插入顶点并细分面，面数可增加；补洞仍禁用。首个只尝试闭环的探针在人工选线处主动中止，不算完整切割通过；随后上述完整回放通过。未做GUI/全部凹线/全部策略验收，未重写example_results已有结果。

复跑：

```powershell
D:\anaconda\envs\py39\python.exe -B -m pytest -p no:cacheprovider tests/test_segmentation_merge.py tests/test_segmentation_controls.py tests/test_primitive_fitting.py tests/test_segmentation_export.py -q
```

下一步在当前模型记录实际人工选择序列、检查剩余凹边与无进展切割；建立补洞/多孔、稳定随机源、尺度化VSA误差与非流形/退化面策略，随后补part/surface/source-face/generated-cap契约。五类合并是容差内光滑支撑的贪心分组，不保证最少patch或part-surface一致性。

### 13.6 2026-10-16 非闭合曲线沿面分派与Line6核对

用户要求仅使用现有cut类型，将非闭合曲线改为沿面切割。活动Plane/Cylinder分派已切换到现有tracing函数；独立参数切割、闭合候选分派与GraphCut不改。启用后发现旧平面求交0.01固定容差在归一化小三角形上使首点无法前进，故只给活动PlaneTracingCut传尺度容差；同时修复无插点数组维度与平行边零分母，保持verbose/viz独立。未增加cut类型、重写圆柱求交或恢复补洞。

原报告模型 `00023435_...000.obj` 的17patch含8条凹patch边界、130条凹网格边，拓扑连接得到7条线，编号0至6。Line6为第七条：patch12/16的29条边与patch12/14的3条边在顶点8430相连，形成90°拐角，两端为8459和11357。短段位于 `y=-0.14260042, z=-0.19576932`，外侧边界为 `y=-0.14328629`，两者相差约0.000686，形成容易在整体视图中忽略的窄平台。短段两侧原始三角形法向为+Z与-Y，OpenMesh有向二面角均为-90°；输入闭合且绕向一致。因此不将短段改成凸边，也不以视觉上很短为由删除。用户进一步确认可连成两端点结构的段应连接，包括拐角；临时切线拆分已撤销，聚合函数与该Line6结构保留原行为。

验证环境py39，实际命令：

```powershell
D:\anaconda\envs\py39\python.exe -B -m pytest -p no:cacheprovider tests/test_segmentation_controls.py tests/test_segmentation_merge.py tests/test_segmentation_export.py tests/test_primitive_fitting.py -q
```

**140 passed**（8.52秒；控制30/合并18/导出9/拟合83，仅traitlets弃用警告）。新增回归覆盖Plane/Cylinder开放分派、闭合分派保持、90°两端点链继续聚合、两种尺度下有/无插点的真实平面追踪（覆盖/面积/绕向/输入保持/关闭显示与日志）及无效参考面拒绝。

原报告模型完整 `mesh_segment` 回放 `y → line6 → reference0 → n`（其余子part无凹边时自行结束）：得到23,794面/14patch与8,320面/5patch，主入口13.087秒；切割插入顶点并细分面，各part覆盖恰好一次，原f不变，总面积1.1620547307959357保持。独立line0/reference0沿面回放也通过，15,643面/10patch与16,487面/10patch。Line6/reference1选择竖直plane16，末端11357不在该平面，现明确报 `Both guide endpoints must lie on the reference plane`；不退回全局参数切割。所有回放关闭绘图且不写结果，不等于GUI/完整人工序列验收。圆柱只有分派回归及小网格可执行性探针，未验收复杂弧采样/几何精度；CSG大套件/100点云未重跑。

工作期间用户将Notebook当前输入改为 `00024082_...049.obj`，配置单元最终语法有效、VSA上限50/50及三个写出False保持；本轮未运行该新模型的切割，以上报告不适用于其结果。

### 13.7 2026-10-16 00024082 line0/surface1圆柱沿面修复

按当前Notebook输入复现：18,883顶点/37,770面，预分割9patch，唯一凹边界连接为Line0，79个顶点、端点9与2446；surface0为Plane patch3，surface1为Cylinder patch6。原实现在起点9报 `No more next vertex found`。圆柱半径约0.245487，支撑patch最大径向残差2.62e-8，起点邻域实际存在约1e-4以上的偏离；固定0.05误将邻面判成共圆柱面，追踪无法起步。

仅缩小容差仍不足以正确切割：旧角度差跨±π会采样几乎整圈，一个被拆三角形的面积曾膨胀至约58,683倍；ve/ev无采样分支漏拆面，使切割边不存在于网格，最终只有一个连通分量。按第8节修正后，边交点准确、短弧及插点映射正确，访问保护也避免补充路径在大弧段探针中循环。单边guide不得作为“直接到达终点”的补充路径。错误信息只报告分量数量，避免打印数万面ID。凹凸分类/线链连接、五类拟合器、补洞禁用和用户配置均不变。

同13.6四文件命令，本轮py39最终 **148 passed**（22.92秒；控制38/合并18/导出9/拟合83，仅traitlets弃用警告）。新增8项回归：两尺度薄棱柱及含采样弧的盒体真实圆柱追踪，校验两part、完整分区、正面积、绕向、每边至多两面、闭合切口、径向残差、面积及输入保持；两尺度精确边交点与跨±π短弧。之前的140项在本轮也重新通过，不沿用其旧耗时。

当前真实模型完整 `mesh_segment` 回放 `y → line0 → surface1`，两个子part随后均按既有规则自行结束，无额外人工切割：

| 输出 | 顶点 | 面 | patch | 面积 | 切口环 |
|---|---:|---:|---:|---:|---:|
| part0 | 2,905 | 5,342 | 5 | 0.1904181037678721 | 1 |
| part1 | 16,831 | 33,202 | 10 | 1.190498053067923 | 1 |

主入口回放51.315秒（同期回归负载，不作性能基准）。每面恰好归属一次、原v/f保持、无退化面、绕向一致、每边至多两面；各切口顶点度为2。总面积1.3809161568357953保持；焊合共享切口后恢复闭合且绕向一致的网格，体积由0.05482733805265263到0.054827338052652635。切割插点/细分增加面数，未补洞或改变实体边界。

全部验证关闭绘图且不写结果；Notebook仍00024082、VSA50/50、三个写出False。未验收真实GUI、其它用户选择/所有模型、对称/多孔策略、CSG或100点云，体积/边界核对不构成完整CAD语义证明。

### 13.8 2026-10-16 VSA边界优化与孔归属验证

本节为上一轮验证记录；当前tracing显示行为与边界末端修复见13.9，不将以下历史数字当成本轮结果。

py39最终相关回归 **172 passed，15.38秒**（边界5、孔19、控制38、合并18、导出9、拟合83）；只有旧docstring转义和traitlets弃用警告。本次运行命令：

```powershell
D:/anaconda/envs/py39/python.exe -B -m pytest -p no:cacheprovider tests/test_boundary_optimization.py tests/test_hole_features.py tests/test_segmentation_controls.py tests/test_segmentation_merge.py tests/test_segmentation_export.py tests/test_primitive_fitting.py -q
D:/anaconda/envs/py39/python.exe -B tests/verify_boundary_model.py
```

边界测试以已知真实平面—圆柱G1接缝、交替偏移的锯齿初始标签为输入：两尺度1与1e-3下，错误标签均60→4，边界长度在尺度1为5.1366517→2.1000039；v/f、patch ID/数量、拓扑和G引用保持。残余误差位于冻结端点/边界附近，不宣称完全恢复GT。另覆盖空允许域、非VSA面保持、真实尖折/开放边界冻结，以及三块交汇/邻接保持。无约束候选在冻结端点附近产生非流形/断开小片时，拓扑投影仍保持严格能量下降及完整区域证书。

当前Notebook模型00024082已核实OBJ与既有gt.ply顶点及面序完全相同，_gt.seg为37770面/15类。验证脚本固定诊断随机种子13，回放 `y → line0 → surface1`，关闭绘图和写出。切割子面中心使用最近候选三角形的平面距离和重心坐标包含检验映射回原面，最大无量纲违背量1.974e-17；未引入正式source-face契约，GT只用于诊断，不参与分割。指标针对实际进行VSA优化的33202面part，边界精确率/召回率按其内部mesh edge长度加权，排除part开放切口；面积误差为各预测patch对GT多数标签的面积不一致率，不是IoU或全数据集准确率。

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 面积多数标签误差 | 1.35226% | 0.08447% |
| 边界精确率 | 80.57646% | 97.62133% |
| 边界召回率 | 75.27683% | 89.95743% |
| 内部patch边界总长度 | 7.3070734 | 7.2074667 |

8个候选中6次接受、累计407面移动，8次候选需要拓扑投影，无最终拓扑/拟合拒绝，能量下降529.472264。同一预优化分区的临时数组快照复验与最终完整入口结果一致；快照可用诊断脚本 `--capture <新的临时.npz>` 独占创建、`--snapshot <该文件>` 只读复跑，不覆盖既有文件/结果。初版缺少曲率数据项曾把圆柱带移向切平面，GT面积误差升至1.77300%；比较四档长度权重未解决，因此补充解析曲率一致性和拓扑投影，上表为修正后的最终实现。

最终完整回放78.486秒（包括GT诊断及同期测试负载，不作性能基准），得到2905顶点/5342面/5patch和16831顶点/33202面/10patch；子part随后按既有规则结束。原入口v/f、优化过程v/f及最终每面一次归属均检查通过。最终Line0显示unknown、候选hole_id=2，依据为0个认证孔口、0个底、1个区域环/chi=1且边界不是完整同轴横截面环；该模型的局部Cylinder不能仅凭凹线认作孔。参考选择仍为Plane patch3/Cylinder patch6，原切割行为和编号保持。

孔19项独立构造闭合且向外定向的旋转实体：简单/阶梯盲孔与贯穿孔在两尺度分别识别blind（实际底+一个孔口、chi=1）及through（无底+两个孔口、chi=0）；阶梯环肩加入内部区域且从不计为底。还覆盖Cone内部过渡与钻尖实际底、Torus底部过渡、缺面/反面/整体反向、外表面、底面Others时仅侧壁两环不误判贯穿、实际曲面拟合后的Line展示与开/闭链关联，以及即使子part几何闭合仍因cut_part来源返回unknown。未改变已有凹线拐角聚合、GraphCut或Plane/Cylinder沿面分派。

本轮未执行Notebook GUI、所有用户选择/模型、CSG、DeFillet或100点云；未改Notebook配置、正式结果或共享求解器。G2/同支撑语义缝、窄圆角/小孔与广泛数据集边界质量仍未验收；孔的非轴对称/复杂相交/球面或自由曲面底、通用自交认证及原始特征向子part传承仍未实现，证据不足保守unknown。以前13.7的体积/焊合数据属于历史，不作为本轮重新测试。

### 13.9 2026-10-16 tracing显示注释与边界末端蔓延修复

按用户要求，仅注释 `PlaneTracingCut` / `CylinderTracingCut` 内8处可视化块（初始模型、逐步追踪线、中间切割网格、结果子part）。viz参数兼容保留，算法、日志、人工候选显示、参数切割和其他阶段显示配置保持。现有两尺度真实Plane/Cylinder几何回归各增加viz=True/False参数，均验证无图、正确拆分/覆盖/面积/绕向及输入保持，不恢复补洞。

末端问题复现于已知G1网格：上轮4个错面全部在两端，600/601靠y=-1、678/679靠y=+1，均保留原错标签。原因不是中间曲率项失效，而是旧逻辑冻结了开放边界/尖锐边所有邻面；最后一个边界三角形不能动，又迫使邻面为保持单扇拓扑绕开它。真实固定端盖处，“两个VSA标签+一个固定端盖”还被误作VSA内部三块交汇冻结。现按第5节区分物理边界保护与标签约束，保护非VSA面及尖锐边分区状态，允许VSA末端在开放边界或固定端盖旁移动；VSA内部三块交汇和尖锐边仍冻结，能量/完整区域拓扑/邻接/拟合复验保持。

同一G1网格两尺度1和1e-3均60→0错面，尺度1边界长度5.1366517→2.000000，无末端残留。新增闭合实体的两尺度固定尖锐端盖用例，也要求顶面真值全部一致、固定外面面集不变及所有尖锐边仍为分区边界，均通过。真实三块VSA交汇/邻接保护仍通过。

本轮命令仍为13.8的六文件pytest与 `python -B tests/verify_boundary_model.py`，使用D:/anaconda/envs/py39/python.exe：**182 passed，14.65秒**（边界7/孔19/控制46/合并18/导出9/拟合83），只有traitlets弃用警告。首次针对旧测试的运行有3项失败，原因是旧断言要求开放边界标签冻结/必须发生拓扑投影；已改为“端点真值全对、几何边界保持、域内尖锐边仍冻结”，未降低几何/拓扑门槛。最终相关回归全部重新通过，未重跑CSG/DeFillet/100点云或GUI。

当前00024082的同一预优化VSA快照及完整 `y → line0 → surface1` 回放结果一致；完整入口63.535秒（含GT诊断/同期负载，非性能基准），仍输出2905顶点/5342面/5patch和16831顶点/33202面/10patch，原v/f与各part面覆盖保持。实际优化part的结果：

| 指标 | 优化前 | 本轮优化后 |
|---|---:|---:|
| 面积多数标签误差 | 1.35226% | 0.01320% |
| 内部边界精确率（边长加权） | 80.57646% | 100.00000% |
| 内部边界召回率（边长加权） | 75.27683% | 90.96988% |
| 内部patch边界总长度 | 7.3070734 | 7.1152141 |

8候选/6次接受/累计433面移动，无拓扑投影或最终拒绝；能量下降565.274165。GT包含映射及指标定义沿用13.8，最大无量纲违背量1.974e-17；GT未进入算法。100%精确率表示当前part内部预测边界不再有GT外的额外蔓延，不等于GT分解完全恢复：patch0仍含优化前已有的101个非VSA GT错面，patch10仍含优化前已有的317个GT细分面，属于原分块缺失细分线的误差；本轮没有新增patch或恢复已删除分界。

Notebook当前输入/50-50/VISUALIZE等设置保持；收尾重新核对用户保存后的源码，WRITE_FINAL_RESULT=False。本轮仅解析源码并运行无写出诊断，未执行保存单元、改写Notebook或覆盖既有结果。孔归属实现与Line0的unknown分类保持，剩余能力限制仍见5.1。
