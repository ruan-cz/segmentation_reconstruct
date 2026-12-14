# Mesh segmentation 技术文档

2026-12-13 静态交接核对基于 HEAD `2d3b85e` 与当前工作区。自动切割和源面邻接见第 2、4 节，超时修复见第 5、8、9 节，实跑和交接记录见第 13 节。CSG 见 [技术文档](CSG_TECHNICAL_DOCUMENTATION.md)。

## 1. 目标与范围

目标流程为：凹凸特征预分割 → 五类基元拟合/patch graph → 闭环切割，非闭合阶段先试可用特殊面族，再尝试凹线及参考面的组合进行统一沿面切割 → 全部连通分量迭代 → 无凹边且存在Others时终末解析细分/样条识别与边界优化 → 输出part-surface一致分块供CSG使用。补洞/正式实体adapter仍有未接通范围。

“part-surface consistent”在此作为待实现的接口与验收目标：part 是实体级分解，surface 是 part 边界上的曲面分块；曲面标签须与可见基元支撑及相交边界一致。切割补出的内部 cap 不能直接当成原模型外表面。每片拟合率高、RGB 标签不同或没有检测到凹线，都不足以单独证明这种一致性。

当前已扩展统一沿面、自动面族、互补切割和终末Others识别，保持输出/交互兼容。未接通分支、分辨率限制和几何风险独立列出，不将无凹线、高拟合率或输出格式完善等同于整体一致性验收。

## 2. 当前入口与主链

```text
mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment
  每个 part：特征分区 → 五类解析拟合 → 相邻拟合合并
  无凹边：finish_part
    仅未拟合成功的 Others：VSA → 解析细分/样条后备 → 必要的边界优化
    细化确实改变分区/模型后，才刷新边界并尝试锯齿 G1 网络归并
    没有 Others：直接保留；已接受的解析面不因低于终末阈值而触发 VSA
  有凹边：original 识别孔；cut_part 尝试继承完整原孔
    original 可只记录小残片候选；不在切割前修改 patch 图
    默认 auto：闭环 GraphCut → 过滤后的特殊策略 → 候选试切与排序
    非闭合 tracing 可选精确 mesh 后端或实验 parametric 后端
    tracing 可人工选线及参考面，auto 可通过 input_fn 回放旧选择
    全部切割失败：保留 part 并记录剩余凹边；无交互 auto 可恢复明确的平行端面标签
    成功：拆出全部面连通分量；每个子 part 重新特征分区/拟合/切割
  merge_segmented_objects → 可选导出 seg.ply / seg.seg / seg.npz
```

调度使用显式深度优先栈，无固定切割次数。根输入的 `source_faces` 在每次切割后通过子结果的直接父面映射逐层组合为 `root_source_faces`，用于终末残片标签合并，尚未随 PLY/SEG 导出。无凹边或剩余凹边全部归属已认证孔时，可细化未拟合成功的 Others；已接受的解析 patch 即使得分低于 `terminal_fit_threshold` 也保持。终末结果不重新进入切割。没有凹线或所有面片已拟合，均不足以证明整体 part-surface 一致性。

`mesh_segment(..., cut_mode='auto', timing_stats=None, max_fragment_area_ratio=0., surface_cut_backend='mesh', parametric_fallback=True)` 返回 `v/f/patch` 字典列表。auto 在非闭合凹线入口先过滤孔线；仅没有排除孔线且仍有开放候选时检查特殊情况；tracing 跳过特殊策略；显式 joint 在 GraphCut 前尝试参考面族，以免先切散参考面，失败仍尝试 GraphCut，但不进入人工 tracing。`surface_cut_backend='parametric'` 时跳过当前只由精确路线支持的 joint 多-guide 特例。auto 在 `input_fn=None` 时全程无交互，显式传入回调时沿用原有选择流程。批处理入口见 [ABC benchmark](experiments/abc0000_reconstruction/benchmark.py)。

`cutting/auto_selection.py` 对凹线及其参考片确定性排序，每个 part 最多试 8 个候选。候选必须保留逐源面的面积与已认证孔的归属，产生合法分量并分离整条 guide。有效候选依次比较最简单子分量的残余凹线数、子分量数、被拆分后新增的解析面份数、拆出原解析面主块的面积比例及剩余凹线总长等。评分使用父面映射，子 part 完整重拟合在选定后进行。GraphCut 同样先验收，再提交分量，要求源三角面一一对应且位置不变、每个已认证孔整体归属同一分量，并拒绝新切出的面积低于当前 part 总面积 `1e-4` 的分量。原本已独立的分量不受该下限限制。无合格候选时保留未切部分并记录失败原因。

未传初始分区时调用非 VSA pre_split；Notebook 已有分区可以复用。子 part 不沿用旧 VSA 标签。所有切割结果按共享完整边分解，只有顶点接触的面不算连通，一刀可返回三个以上 Object，不只保留两侧大块。

配置按 `INPUT_SOURCE` 选择 `example_data/selected/<EXAMPLE_SAMPLE_NAME>.obj` 或 `/pub/data/ruancz/ABC/obj/<ABC_SAMPLE_NAME>.obj`，样本名省略 `.obj`。保存值为 `INPUT_SOURCE="abc"`、`ABC_SAMPLE_NAME=()`，须先选定可读源文件。当前 `tiger10` 上 Notebook 的大写 ABC 目录和用户提供的小写目录均不可读。`COPY_INPUT_TO_EXAMPLE_ABC=True` 在有效输入下把原文件复制到 `example_data/selected/<INPUT_MESH.name>`，遇到已有文件或符号链接即跳过。需求中的 `example_data/abc/` 目的地仍待处理。`WRITE_FINAL_RESULT=True` 和 `OVERWRITE_FINAL_RESULT=True` 控制分割产物的写出与覆盖。

`OUTPUT_MODE="auto"` 对应 `auto`，`"manual"` 对应交互 `tracing`。当前保存 VSA 上限 50/50，切割和候选显示开关均开启。输入用 trimesh 保序读取。冻结的 32 件源 OBJ 可从 [D²CSG 输入索引](experiments/d2csg/manifest.json) 定位。

| 参数 | 库默认值 | 当前 Notebook |
|---|---|---|
| `pre_split.feature_angle_degrees` / `mesh_segment.pre_split_angle_degrees` | `82.5°` | `PRE_SPLIT_FEATURE_ANGLE_DEGREES=83` |
| `primitive_fit_threshold` | `0.9` | `PRIMITIVE_FIT_THRESHOLD=0.95` |
| `terminal_fit_threshold` | `TERMINAL_FIT_THRESHOLD=0.99` | `TERMINAL_FIT_THRESHOLD=0.97` |
| `max_fragment_area_ratio` | `0`（关闭） | `MAX_FRAGMENT_AREA_RATIO=0.03` |
| `surface_cut_backend` | `"mesh"` | `SURFACE_CUT_BACKEND="mesh"` |
| `parametric_fallback` | `True` | `PARAMETRIC_FALLBACK=True` |

上述角度必须在 `(0,90)`，拟合阈值必须在 `(0,1)`。Notebook将角度/粗拟合传给预分割，并将三者传给主流程；子 part 重建时继续使用同一预分割/粗拟合设置。终末阈值传给终末细化及锯齿 G1 网络归并，不覆盖 Torus 的独立接受下限。

## 3. 模块职责与重复实现

| 模块 | 当前职责 |
|---|---|
| `patch_segment/core.py` | 特征预分割、VSA与局部子网格 |
| `patch_segment/surface_fitting.py` | 五类解析/样条支持、粗/终末阈值、合并检验与复杂度 |
| `patch_segment/boundary_optimization.py` | 原网格边上的拓扑安全标签优化、平面支持校准、解析 G1 seam 局部正则，以及独立的锯齿 G1 网络样条归并 |
| `patch_graph/patch_mesh.py` | patch映射、图、缓存、拟合合并、终末识别及小凹闭合残片候选检测 |
| `cutting/hierarchical.py` | 阶段门控、工作栈、根源面追踪、终末残片标签合并及全部子分量调度，补洞调用仍禁用 |
| `cutting/cut.py` | GraphCut、切割后端分派、凹线与参考面选择及特殊策略入口 |
| `cutting/auto_selection.py` | 无交互候选排序、试切结果的源面与几何检查 |
| `cutting/surface.py` | 六类参考面、统一求交图、最短可分离闭环与受约束三角化 |
| `cutting/parametric_surface.py` | 实验性有符号场分类、原网格边返回路径及精确后端回退 |
| `cutting/joint.py` | 同参/旋转等价参考面族、环绕凹线连接、互补闭环与共面归属 |
| `cutting/components.py` | 共享边面连通分量及全部Object拆分 |
| `primitive_fitting/parameters.py` | 命名参数字典及旧向量访问兼容 |
| `primitive_fitting/spline_extrusion.py` | Seg/CSG共用B样条轮廓、挤出参数和残差 |
| `utils/seg_timing.py` | 分阶段含子调用/自身耗时，排除人工输入等待 |
| `patch_graph/hole_features.py`、`region_topology.py` | 孔来源注解、区域拓扑证书 |
| `utils/mesh_utils.py` | 凹凸边/链、子网格、分块展示与保序PLY/SEG导出 |

cut.py中旧PlaneTracingCut/CylinderTracingCut类仍可被外部直接调用；默认非闭合分派使用surface.py，不再由旧两类执行。cutting/graph_cut.py中的minimum-cut、GraphCut及参数切割语义仍独立；不能仅因名字相近合并。hole_filling及其他离线/实验入口不等于活动链已统一验收。

启用参数切割或自动试切时，分别延迟导入 `cutting/parametric_surface.py` 和 `cutting/auto_selection.py`。兼容调用仍可访问延迟构建的 OpenMesh 网格。

## 4. 凹凸边检测与初始分割

`get_border_edge` 对相邻三角形中心 c0、c1 和单位法向 n0、n1 计算：

`m = 0.5 * (n0·normalize(c1-c0) + n1·normalize(c0-c1))`。

主阈值为 `tau=cos(theta)`：`m>=tau` 记凹边、`m<=-tau` 记凸边；另有 `abs(n0·n1)<cos(22.5°)` 时按 m 符号分类的分支。它结合了中心/法向方向及二面角信息，不能简写成只有一项二面角阈值。结果行格式为 `[OpenMesh edge_id, vertex0, vertex1]`。

`pre_split` 将 `feature_angle_degrees` 传给 `split_feature_regions`，库默认 82.5°，Notebook 为 83°。当前活跃流程直接从输入 `v/f` 建立源三角形的共享边邻接，在 SciPy 稀疏对偶图上移除凹凸阻断边，保留原始面索引与孤立单面。patch 边界分类和闭环切割也使用源面关联。边界边只有一个所有者，不能作为双面邻接读取。兼容的 OpenMesh `get_border_edge` / `split` 仍可直接调用。

切换源面邻接是为解决 ABC 中 OpenMesh 构建时遗漏三角面导致的分区错误。两个已复现的例子是 `00007509`（12,022 → 12,007 面）和 `00009339`（15,892 → 15,880 面）。两件经定向复跑已恢复。闭环切割原先还可能把边界的缺失邻面索引 `-1` 误当为末尾三角形。本阶段的旧结果与定向复跑见 [故障记录](experiments/abc0000_reconstruction/failure_analysis.json)。

## 5. 预分割拟合、终末识别与边界优化

pre_split(use_vsa=False)只做凹凸特征分区；主循环先使用Plane/Cylinder/Sphere/Cone/Torus五类，按 `primitive_fit_threshold`（默认0.9）拟合与合并，再反复cut。完整样条挤出不在粗阶段抢先解释多个平滑连接的解析基元。独立pre_split(use_vsa=True)不是主循环的启用方式。`SurfaceFitter` 对高自由度 Torus 使用`rate > max(调用方阈值, 0.99)` 的接受门槛，终末识别及合并参数复用一致执行；普通解析面仍使用调用方阈值。该规则用于阻止双曲抛物面等被近似 Torus 提前吸收，不表示真实 Torus 必须覆盖任意复杂混合 patch。

`finish_part` 的终末 VSA 适用于无凹线或仅剩认证孔线的 part。`refine_unfitted_patches(fit_threshold=TERMINAL_FIT_THRESHOLD)` 仅选择未细化版本的 Others，主流程传入终末阈值（当前 Notebook 为 0.97）。切割失败且剩余非孔凹线时保留几何，自动端面恢复见第 9 节。粗阶段已接受的解析面不进入终末 VSA。

1. 对每个Others运行局部VSA（默认50代理/50迭代），严格五类拟合/相邻合并，再通过父part面ID映回原分区。
2. 若仍含Others且至少3个严格接受、半径不超过局部bbox对角线的Cylinder，按面积中心确定有向轴、5°内分组；至少3个方向组且各组重拟合为Cylinder时，尝试最低距离/法向代价分面及再拟合。该分支没有独立连通/拓扑或布尔语义证明。
3. 完整解析分解以参数数加边界数计复杂度；成本≤15时直接优先。其余与完整样条挤出比较，解析不完整或成本≥样条成本时偏向样条；Others也可接受有用的部分分解，全部失败则保持unresolved。没有旧“弱解析整片严格重拟合”分支；统计字段analytic_refits/retained_models仅保留兼容，值为0。
4. 有实际变化才同步分区、严格解析合并，并在本次VSA来源域内优化边界；refined_version防止同版本重复细化。随后主流程才刷新边界、尝试G1网络归并。

每轮 VSA 区域生长同时返回面标签和下一颗种子。在非种子面中，按各面本轮实际归属的代理计算误差，误差最大者成为候选种子。下一轮保留旧种子并加入该候选，所有非种子面从未分配状态重新生长。旧标签只参与选种子，分区范围可跨旧边界。此前需用同一组种子重跑一次生长来找候选，现在直接使用上一轮返回值。代理、随机数顺序、误差与停止条件保持。VSA不增删几何、不跨part，输出proxy_cluster（全局face簇）、region_cluster及显示用face_color。随机初始代理采用无放回采样，代理数超过面数或参数非正时明确报错；面邻接通过 NumPy 排序/批量填充构造，超过两个面的非流形边明确拒绝。L2 代理矩阵、总体误差和法向误差使用批量 NumPy 计算。组件内部仍保持既有 DFS 遍历顺序，以保留固定随机种子下的历史确定性；实际proxy数受面数、连通分量、迭代/零误差门控影响，不保证固定K。退化几何和噪声输入仍没有普遍质量保证。

`merge_jagged_g1_components` 仅在 finish_part 获准细化且细化确实改变结果后尝试。候选边须为flat（border_type=3）、两侧均为五类解析面、接缝至少20顶点、无分支、端点数为0或2、局部转角95分位>20°，且拟合法向G1夹角90分位≤15°。仅处理包含至少2条候选接缝的连通网络；网络内所有邻接边还须flat/G1。一个SplineExtrusion须同时在并集和每个原patch上得分严格大于调用方终末阈值，才将整组归并为最小patch ID。该步骤保持v/f，但会减少patch数量、删除内部接缝；与下述保持ID/数量/拓扑的二元窄带优化是不同操作。当前没有相同的区域拓扑/孔语义保护或样条复杂度比较，不能把“锯齿且近G1”当成语义缝必为伪边界的证明。统计为 `boundary_regularization_stats` 的 candidate_seams/attempted_components/merged_components/merged_patches，计时阶段为 `boundary.regularize`。

VSA 按种子面缓存固定代理度量下已计算的面代价，新增种子单独计算，沿用原生长和选种顺序。边界优化在同一模型轮次内缓存区域的初始拓扑签名，只有保持该签名的标签移动才会通过拓扑验收。

`optimize_boundaries(border_type, allowed_faces, band_rings=3, length_weight=.35, g1_length_weight=.5, g1_angle_degrees=10., max_passes=2, *, max_model_passes=3)` 在现有边图上逐对相邻标签做窄带二元min-cut。标签优化后重拟合支持，默认最多3个模型轮次；本轮没有接受移动即停止。每个模型轮次内最多2遍标签优化。以24040为例，第一轮按旧Cylinder计算归属，换标签后重新拟合得到Plane。重拟合只更新模型，第二轮才按Plane重算接缝归属。数据项含固定解析支撑的顶点距离、法向残差、观测与解析主曲率差；长度/距离/面积按中位边长和正面积归一化。非负边代价使用曲率跳跃和主方向置信度，未实现高阶转角项。

对 Plane/Cylinder/Sphere/Cone/Torus 两侧解析模型，在当前 seam 的 mesh-edge 中点计算预测法向；使用绝对点积兼容法向朝向差异，法向夹角90分位不超过 `g1_angle_degrees` 时认证为 G1。SplineExtrusion 不参与该认证。普通 seam 保持 `length_weight=.35`；G1 pair 仅在当前两个标签的二元 band 内使用 `max(length_weight, g1_length_weight)=.5`，与第三个固定 patch 的边仍用普通权重。该约束完全由拟合几何决定，生产实现不读取 ABC GT。

观测曲率由排除35°尖折的两环法向变化估计；原始曲率、网格邻接/边长/保护集及归一化只在一次公开优化调用内缓存，各模型轮次复制原始曲率后重新做支持相关校准。已提交的性能改动批量构造切向基并复用35°余弦常量，保留原逐面标量范数、矩阵布局、邻域顺序、lstsq(rcond=1e-6)和eigh，24082快照的曲率/方向/置信度/可靠性四数组逐项相等。2026-10-21补充平面支持校准：对允许域内已有Plane，从最接近拟合方向的原面法向取种子；要求方向差小（点积≥1−1e−4）且种子到拟合平面距离≤0.1h。以种子平面检查所有允许面：三顶点距面≤1e−6h、法向点积绝对值≥1−1e−8。当前Plane中至少3个面、且面积超过其允许面集一半支持该平面时，将所有符合条件的允许面曲率置零、方向置信度置零、标记可靠。h为中位内部边长。这纠正跨接缝估计把曲面曲率泄漏到平面的偏差，也允许错分给曲面的平面三角形返回；不只依据当前标签置零，不将整个曲面压成平面。校准只改变曲率证据，既有接受后的复拟合负责更新模型参数。

保护非VSA面、非流形邻面、窄带外核心、非空锚点、域内三标签交汇及域内锐边。物理开放边不移动，但相邻允许标签可纠正；VSA端点可沿固定外部端盖移动，受保护锐边的“是否分区边界”状态不变。两个VSA标签加固定端盖不按内部三标签交汇冻结。

候选须严格降低本次固定模型能量，保持区域欧拉数/连通性/边界环/顶点link流形性、patch邻接及交汇，并通过原支持score>0.9检验。必要时做拓扑安全逐面投影，再复验同一能量与完整区域拓扑。接受后原地同步分区/G、复拟合变化面集和重算边界。v/f、patch数量与ID不因本优化改变；方法不创建已被合并删除的分界。

统计保存在boundary_optimization_stats，包含attempts/accepted/moved_faces/topology_projected/rejected_topology/rejected_fit/energy_gain、优化前后内部边界长度、supported_planar_faces、model_passes及唯一 `g1_pairs` 数。energy_gain是各固定支持轮次内部的下降量之和，不能视为重拟合前后同一全局能量。移动数是各次累计，长度统计当前part全部内部patch边界。00140223恢复圆环和00023576消除G1锯齿均为原网格上的标签结果，没有硬套曲线、移动顶点或重网格；不能据此保证所有边界必为解析曲线、G2/同支持语义缝可恢复。

**终末小残片标签合并。** `max_fragment_area_ratio` 默认 0，只有显式设为正数才启用。候选只在原始根 part 上检测：面积比例不超过阈值、恰有一条凹界面、该凹界面是该 patch 最长界面，且目标邻片面积更大。检测只保存源面集合、主目标和按界面长度排序的后备目标，不修改 patch 图，因此不会提前擦除用于切割的凹线。每次切割把直接父面映射组合到 `root_source_faces`；`finish_part` 在几何切割和可选终末细化结束后，才把仍存在于该子物体的候选面归入首个可用目标的多数标签。该步骤只改终末 `patch` 归属，不改 `v/f`、切口或对象数。24082 当前阈值 0.03，候选 Plane patch 3 占总面积约 2.9991%，992 面最终并入同侧 2144 面邻片；切割仍返回 2 个对象。该启发式没有一般语义证书，默认关闭，不应推广到任意小 patch。

### 5.1 切割前孔区域归属与 Line 分类

`patch_graph/hole_features.py` 的 `annotate_holes(pm, source_context=...)` 只注解图，不改变分区。主流程在切割确认前、以及终末处理后调用；最初输入为 `original`，切割子part为 `cut_part`。子part有完整原孔来源时先继承注解；缺少或不完整时保守unknown，不把人工切口认作原孔口。独立调用默认original，外部调用者必须为切割产物显式传入cut_part；闭合性不能代替来源声明。

首先要求原输入单连通、无缺面/退化面、边和顶点流形、绕向一致且带符号体积为正。识别Cylinder/Cone真实法向与解析外法向相反的内侧壁，沿全部patch邻接扩展同轴内壁和径向向内的Torus过渡，不限于凹边。相邻同向共面patch可作虚拟并集，不改原标签。同轴环形Plane肩面须有两个完整横截面环且全部邻接内壁/过渡面；它加入孔内部区域，不能当封底。实际封底要求完整盘面、一个环、chi=1且全部边界接本孔；支持Plane盘底及收至轴上的Cone钻尖。内向Sphere现可加入相邻轴系的过渡区域：超过90%的面法向与球外法向点积<−0.8，球心到相邻轴线距离≤max(容差,0.02倍球半径)；仅邻接这些球面的单环Plane盘面也可作为底面候选。它仍需后续完整区域/孔口/底朝向检查；这不表示通用球面底或自由曲面孔均已支持。

对整个轴对称内部区域提取全部边界环。每孔口必须是同轴完整横截面环，并对应区域外横向Plane基面的内环；核对外面法向朝孔轴极值外侧，基面在开口外部。盲孔还须一个孔口、实际封底朝向孔口、区域chi=1；贯穿孔须两个不同轴向位置孔口、无封底、区域chi=0。单独侧壁的两环不会绕过基面内环/封底验证。

带独立平面锥尖的孔可在既有孔口证据上补全。平面盘须封住内向锥面形成的另一条边界，环顶点须落在锥面支持上并包含近轴锥顶，完整区域须成为单口流形盘。`00025728` 的四个盲孔使用此规则。小残片候选还排除外向法向、连通环带及两端完整横截环均成立的凸柱侧壁，以保留 `00023792` 的圆柱标签。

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

统一内核在原三角形上构造支持面的零值交线图，共面片按二维区域处理。`SurfaceTracingCut` 的默认距离容差为 `max(1e-7*L, 100*eps*max(abs(vertices)))`，曲线容差为 `max(10*distance_tolerance, 2e-4*L)`，最大细分深度为 7。L 为包围盒对角线。`JointSurfaceCut` 单独使用 `max(2e-6*L, 1e-12)` 的默认距离容差。

一次求交固定支持面参数，复用标量求值、边根与样条采样。同一支持面的多次兼容试切可复用已准备交线。自适应细分以支撑函数的区间界或距离界排除远离零集的子三角形。圆柱、球、圆锥凸域和平面包络可按整个子三角形的内侧证明剪枝。环面内侧另用子午面 `(rho, z)` 整盒落在管截面内的条件，避免漏掉跨孔折返的交线。

受影响的原三角形才执行约束三角化，并保留来源 patch。原边存在分点时采用已排序的短边链，删除覆盖同一链的冗余长约束。二维坐标含非有限值或重复点时拒绝候选，Triangle 拒绝结果会转为 `SurfaceCutError`。已有面积、连通与 guide 分离验收仍在提交前执行。

移除guide内部与原guide边后，按连接长度枚举返回路径，默认max_paths=32。guide与返回路径的并集必须连通且各顶点度为2；阻断精化面邻接后必须可分离、每条必需guide内部边确实跨分量，且无超过两面的边。按最短可接受闭环优先，并非保证所有几何上可能的闭合路径都已搜索。Torus上闭环可不分离，不能仅靠“找到了环”宣布切割成功。

SurfaceCutError.reason区分无返回路、不分离、路径预算耗尽、求交歧义等。分辨率/路径预算下失败不证明解析解不存在；成功也是容差下离散验收，不承诺任意曲面必闭合或全局最优。传入reference_p_id时，若某个结果分量的全部source_faces仅来自该参考patch，则增加 `reference_only_paths` 并尝试下一条路径，避免只剥出参考面；这不是全局实体体积验收。输出不含cap。

### 8.2 实验参数面切割路线

`surface_cut_backend='parametric'` 将单条开放 guide 分派到独立的 `ParametricSurfaceCut`。它复用 `ReferenceSurface` 计算顶点和面中心的有符号隐式值，以容差处理近零面，并通过非 guide 邻面投票把共面/近零面附着到一侧。随后在两侧标签相反的原网格共享边上建立加权图，移除 guide 边，取 guide 两端之间的最短返回路径；guide 与返回边共同阻断面邻接后，仍使用 `split_face_components` 验证必须得到两个合法 part，且不能只孤立参考 patch。

该路线不做三角形内精确求交、不插入顶点、不执行受约束三角化，适用于后续会重建/重网格、主要关心源面两侧归属的实验。统计包括 `faces_classified`、`ambiguous_faces`、guide/return 边数、`seam_max_abs`、part 数、是否回退及原因。若无返回路径、拓扑不合法或仅剥离参考 patch，`parametric_fallback=True` 时转交精确 `SurfaceTracingCut`；关闭回退则直接抛出对应 `SurfaceCutError`。

当前只支持一条简单开放 mesh-edge guide。参数后端会跳过 joint 多-guide 特例，也不实现 trimmed 参数域、精确交线、cap 或统一重网格。返回路径位于原网格边，`seam_max_abs` 只衡量边中点对隐式面的偏离，不能当成连续 Hausdorff 上界。

### 8.3 同参/旋转等价参考面族与互补闭环

JointSurfaceCut自动聚合同参Plane/Cylinder/Sphere/Cone/Torus支持；比较时规范轴向、轴点规范自由度和参数容差。旋转等价的平面族构造凸包络场 `F(x)=max_i(n_i·x+d_i)`，各n_i为单位法向；从圆柱或重复平面法向/偏移恢复轴与中心，避免前面闭环切割移走圆柱后失去入口。候选要求参考patch不相邻、支持残差合格、至少两条非分支开guide，并按绕轴角度排序。这里不把一般SplineExtrusion的同参/旋转等价自动推断当成已实现能力。

同一参考patch上的成对guide用共同中心代表一个角位置，`_angular_pattern` 至少需要三个有guide的参考位置；不足三个或投影退化会返回None，并使该joint候选被跳过。通过此门槛后的近似等角只作排序优先项，非等角不构成拒绝条件。非等角但能形成合法分离边界的候选仍可尝试。所有判据由几何生成，不依赖模型ID。

每对连续guide有两个遍历方向；端点组合的连接路在同一求交图上求最短路，循环二状态DP分别从两个初始方向生成至多两个不同简单闭环。去重后统一三角化一次：
- 若两环互补，先尝试在同一轮共同分割，保留原凹线/参考面信息；不等第一刀结束后重新寻找可能已经消失的凹线。
- 直接阻断两环会孤立共面参考片，故先对并集分出的区域按F正负归属。共面片在外法向n处用中央差分估计∂F/∂n；导数为正时实体内侧x−εn属于F<0，导数为负反之。ε=max(曲线容差,10倍距离容差)，导数阈值1e−3。恢复同侧区域间连接，再验guide分离，拒绝只含参考片的独立区域。
- 区域同时有显著正负值、共面归属不一致/不明确、拓扑不合法时，不强制合并，回退按长度优先的单环方案。单环也不成立时，auto 按当前输入模式继续候选试切或回放。

法向归属来自定向实体局部内外关系；只有支持场局部方向可辨且有限差分/分辨率检查通过时成立，不能当成任意非流形/切触输入的通用布尔证明。统计包括closure_mode=single|complementary、closed_circles、connector_lengths、angular_*、分量数及耗时；日志打印闭合模式。

### 8.4 切后全部连通分量

split_face_components保存每个新三角形的来源patch及 `source_faces` 直接父面映射；components.face_components/split_objects按共享完整边拆分所有分量。一次cut允许返回任意多个Object，顶点接触不合并，不能按两侧分组后只留下两个Object。互补切割还须恢复同侧共面片连接，不能把裸双环产生的零厚片直接当实体结果；是否封口与全局体积验收仍是独立问题。

## 9. Hole filling 与切割终止

_prepare_part中的HoleFilling提示、调用和补面追加仍注释。统一沿面和joint均不生成cap；返回的独立表面分量不自动成为闭合B-rep实体。

独立HoleFilling仍有单boundary_loop/多环覆盖限制；CylinderHoleFilling的调用次序翻面问题没有在本迭代统一解决。独立补洞实现存在不等于主链已启用。

无凹边或仅剩认证孔线时进入 `finish_part`，按第 5 节的 Others 门控细化后结束。无交互 `auto` 切割失败且仍有非孔凹线时，`recover_planar_ends` 可从混合 Others 中提取法向相反、位于轴向两端的精确平面。每端至少 3 面、面积至少占该 patch 的 5%，并检查所有三角形顶点贴合对应端平面。剩余面按连通分量保留，重建 patch 图并更新孔注解。该分支仅改面标签，原始顶点与三角形保持，并跳过常规终末 VSA。其他切割失败场景保留 part 和剩余凹边日志。

成功切割但未返回子 part 时报错。所有子 part 重新特征分区并独立迭代。残片处理的逐层根源面映射及第 5.1 节的原孔继承尚未形成通用导出契约。无进展检测、切口封盖来源、全局封口和实体体积一致性仍待处理。

## 10. 与 CSG 的接口现状和目标

共面面片可以跨构造实例。凹线切割与逐面拟合完成后，残余块仍可能不属于 cube、cylinder、cone、torus、sphere 或自由曲线 extrusion 中的任何一类。

反例取 `b₁ = {−1 ≤ x ≤ 0, 0 ≤ y ≤ 1, 0 ≤ z ≤ 1 − x²}` 与 `b₂ = {0 ≤ x ≤ 1, 0 ≤ z ≤ 1, 0 ≤ y ≤ 1 − x²}`。它们分别沿 y、z 拉伸，在 x=0 的单位正方形处相接。令 x₊=max(x,0)、x₋=max(−x,0)，其并集满足 `0 ≤ y,z ≤ 1, z+x₋² ≤ 1, y+x₊² ≤ 1`。这些凸约束表明并集没有凹线，z=0 上的连续底面跨两个实例。

若并集可沿同一方向拉伸，该方向必须与所有非平面侧面的法向垂直。两块抛物柱面的法向分别与 (2x,0,1) 和 (2x,1,0) 平行，各自要求拉伸方向平行于 y、z，因而没有共同的非零方向。这些抛物柱面开区域也不属于其余五类的标准曲面。已按方程绘制合并、拆分和底面图，PNG 为本机产物，不随 Git 同步。 [本机渲染图](C:/Users/ruan/.codex/visualizations/2026/11/04/01a1a52c-dee2-7891-bc46-9220e27cde94/orthogonal_extrusions_counterexample.png)。

单实体候选的共同参数需要用整个封闭块的边界与占据检验。当前 CSG 后置复核已经接入连通性／平面证据拆分、源截面和轮廓约束。拆分只构造临时 CSG patch 图，保存的分割仍是原自动切割的面标签。完全共面且连通的归属、一般曲面分解和整实体认证仍需独立处理。[CSG 端实现与验证](CSG_TECHNICAL_DOCUMENTATION.md#1010-跨组件支撑复核与导出一致性)

### 10.1 合并 objects 与分离保存 PLY / SEG

Notebook 取完整样本名首个 `_` 前的数字前缀（保留前导零）作为 `MODEL_ID`。`OUTPUT_MODE="auto"` 写入 `experiments/our_auto_quality/test/<MODEL_ID>/`，两种自动 CSG 草图模式共用该处的分割。`OUTPUT_MODE="manual"` 写入 `experiments/our_manual/test/<MODEL_ID>/`。当前保存的 `WRITE_FINAL_RESULT=True` 与 `OVERWRITE_FINAL_RESULT=True` 会覆盖目标目录中的 `seg.ply`、`seg.seg`、`seg.npz`。将写出开关设为 `False` 可单独查看结果。写出开启且覆盖关闭时，任一同名文件存在即报错。

- `merge_segmented_objects(objects) -> (v, f, face_seg_ids)`：仅合并，不写文件。按 objects 顺序拼接顶点/面，面索引增加累计顶点偏移，不焊接重合顶点、不删面、不重排面。`patch` 支持列表或字典，按列表顺序或字典插入顺序遍历非空 patch，分配连续全局 ID `0..K-1`；不同 object 的相同局部 patch_id 仍分配不同 ID。空 patch 不占编号。缺失/重复面归属、非整数及越界索引报错；不静默修复分区。
- `write_seg_ply(v, f, face_seg_ids, ply_path)`：独立保存 `seg.ply`，通过 `trimesh.Trimesh(..., process=False)` 保留面顺序。第 i 个分块使用公用 `colors[i]`，RGB 按 `(colors[face_seg_ids] * 255).astype(uint8)` 写入面属性。当前调色板有 500 色；ID 超出颜色表时明确报错，不循环复用颜色。
- `write_seg_file(face_seg_ids, seg_path)`：独立保存纯文本 `seg.seg`，无头部，每行一个非负整数。第 j 行对应合并后、以及 PLY 中的第 j 个面；编号从 0 开始。该函数不依赖颜色表，亦可单独调用。两个保存函数各自创建父目录。
- `seg.npz`：按同一面顺序保存 `vertices`、`faces`、`patch_ids` 和逐面 `part_ids`；后者根据每个对象的面数生成。

```python
seg_v, seg_f, seg_ids = merge_segmented_objects(objects)
output_dir = SEG_OUTPUT_DIR  # 例：experiments/our_auto_quality/test/00003194
write_seg_ply(seg_v, seg_f, seg_ids, output_dir / "seg.ply")
write_seg_file(seg_ids, output_dir / "seg.seg")
part_ids = np.repeat(np.arange(len(objects)), [len(obj["f"]) for obj in objects])
np.savez_compressed(output_dir / "seg.npz", vertices=seg_v, faces=seg_f,
                    patch_ids=seg_ids, part_ids=part_ids)
```

编号是本次导出时的全局分块标签，不保证不同切割顺序或不同运行间稳定；这两个文件不额外记录 part_id、source_face_ids 或 generated-cap 来源，也不自动滤除内部补面。现有通用 `write_ply_file` 保持原行为，新的保序保证仅适用于 `write_seg_ply`。

2026-10-16：在第 3 节 `# show results` 处调用 `utils.mesh_utils.show_segmentation_results(objects)`。按 object 顺序先打印该 object 的顶点/面/非空 patch 数与三角形面积，再逐 patch 打印局部 patch_id、全局 seg_id、使用的顶点数、面数及面积，随后显示该 object 的 colored mesh。最后打印合并后的简略总数/面积和 `seg_id:faces`，并显示整体 colored mesh。面积是拼接三角形的面积之和，不作重合面去重或实体并集面积解释。

展示与导出共用 `merge_segmented_objects` 的全局编号，颜色均为 `colors[seg_id]`，跨 object 的同号局部 patch 不合并/不重用编号。空 patch 显示 seg_id 为 `-`、计数/面积为 0，不占颜色；单面网格向 meshplot 传一维 RGB，避开其将 `(1,3)` 误解释为单色数组的索引错误。超过调色板容量时明确报错。

展示函数返回 `(seg_v, seg_f, seg_ids)` 供保存分支复用，本身不写文件、不重新拟合。当前 objects 没有拟合类型/参数元数据，所列 patch info 是实际几何统计；不伪造分类。

历史展示验证（2026-10-16）：两 object、稀疏字典 ID、空 patch 的脚本检查通过，确认详情/绘图顺序、全局配色、数组不变和 False 不进入导出；真实 meshplot 单面控件构造通过。当时默认 00023435 的停止路径（继续输入 n）展示检查通过：1 object、15,982 顶点、31,964 面、17 patch，逐 object/整体共两次绘图调用，颜色与导出标签一致。多 object 与默认模型检查使用绘图替身，单面使用真实控件构造；未进行 Notebook 浏览器中的鼠标交互验收，未重写已有结果文件。

### 10.2 后续 CSG 数据契约

需逐步显式传递的字段如下，当前尚非已实现接口：

| 数据 | 用途 |
|---|---|
| `part_id/surface_id` | 实体层与曲面层分离；稳定 ID 不依赖 RGB |
| 原始 `source_face_ids`、顶点/面重映射 | 切割结果的 `source_faces` 指向直接父part，调度层会组合出供残片处理使用的 `root_source_faces`；二者均未随最终PLY/SEG导出，插点的一对多来源也尚未形成公开契约 |
| `is_generated_cap/cut_id` | 区分人工补面与原有可见曲面 |
| `primitive_type/params/residual/normal_quality` | 候选拟合证据，可供 CSG 复核 |
| 有向边界环、邻接、凸凹符号 | 相交、修剪、孔洞及 Boolean 语义 |
| 坐标变换、长度单位和版本 | 保证几何与参数处于同一参考系 |

应同时验证：面覆盖恰一次、局部/原始索引可追溯、边界链有效、补面法向正确、part 体积组合与原网格一致、表面到基元残差和法向两侧占据、CSG 接口回读。一般曲面允许保留 unknown，不靠强行拟合或合并提高“覆盖率”。

## 11. 调试、计时与性能边界

Notebook分开控制VISUALIZE_VSA/PARTS/CUTS/SELECTION、VERBOSE及写出开关；显示开关与是否自动选线独立，`tracing` 仍接受人工输入。mesh_segment支持visualize、verbose、visualize_selection、input_fn、visualize_vsa、vsa_max_proxies/iters、cut_mode、timing_stats、第2节三个几何阈值，以及 `max_fragment_area_ratio`、`surface_cut_backend`、`parametric_fallback`。统一surface/joint和实验参数路线均不依赖旧tracing可视化块。

`_show_selection_plot` 在Jupyter中构造完整Viewer、添加mesh/红线后显式display渲染器并等待0.5秒；非Jupyter沿用mp.plot。选线与参考面提示及read_answer会刷新stdout，使候选显示尽量早于阻塞输入；本次未进行真实GUI验收。

旧[TIME]文本已移除，运行耗时统一使用[SEG-TIME]。utils.seg_timing.SegTimings和timed/stage记录调用次数、包含子调用的seconds、自身self_seconds，以及wall_seconds/input_seconds/compute_seconds/status。compute是墙钟减人工输入等待，不是CPU时间；嵌套阶段total不可直接相加。Notebook预分割与导出有各自计时上下文，主流程通过timing_stats接收明细；verbose控制SEG-TIME摘要。pipeline覆盖主入口总耗时并归集未单独命名的开销；prepare、part.finish、selection显示、最终展示/写出均有阶段。输入等待由read_answer扣除，total包含子调用，排序分析应使用self而非直接累加total。

已复用共享边/顶点索引、dirty与失败拟合缓存、子网格索引映射、批量边检测/圆柱分类，并减少深拷贝和静默显示开销。2026-10-22 新增稀疏 `split()`、VSA 邻接/矩阵/误差批量化及活动链冷导入清理。surface/joint继续复用求交与三角化；互补双环没有重复完整求交。当前 14,182 顶点、28,360 面样例的读取约 `0.129s`、pre-split 约 `0.048s`；优化依赖具体输入与阶段，不保证完整 Notebook、全部可达代码或所有 ABC 模型同比提速。

精确求交继续使用此前的循环索引、Brent 边方向复用和交点缓存。样条轮廓仍先做 256 点采样和 KDTree 邻域定位；少于 64 点时沿用标量精确投影及 32768 项 LRU，大批量时改用 24 轮向量化局部黄金分割，同时批量计算位置、切向、法向和曲率。对照测试中最大位置差约 `1.6e-7`、最大距离差约 `7.2e-11`；24082 样条阶段约 `11.03s → 0.30s`，固定随机种子的精确路线总时间约 `55.72s → 45.43s`。曾尝试内联 VSA 距离优化，但产生额外 71 面 patch 并使总时间回退，已撤销，不属于当前实现。

固定 NumPy seed 0、使用 Notebook 注释切割参考的 7 例后端对照如下。时间是实现阶段的单次本机墙钟，阶段存在嵌套，不代表普遍加速：

| 模型 | 参数切割阶段/s | 参数总时间/s | 精确切割阶段/s | 精确总时间/s | 输出对象/patch |
|---|---:|---:|---:|---:|---:|
| 23576 | 0.00 | 35.88 | 无切割 | 35.88 | 1 / 6 |
| 24040 | 0.90 | 11.04 | 1.38 | 11.66 | 3 / 17 |
| 24082 | 0.61 | 35.77 | 12.84 | 45.43 | 2 / 14 |
| 24132 | 1.34 | 22.48 | 1.98 | 23.92 | 4 / 20 |
| 24961 | 0.00 | 29.74 | 无切割 | 29.74 | 1 / 3 |
| 25633 | 0.38 | 14.58 | 24.77 | 39.05 | 2 / 9 |
| 25749 | 2.82 | 83.27 | 5.33 | 87.07 | 5 / 38 |

精确路线合计约 272.76s，参数路线约 232.77s，端到端下降约 14.7%；只看发生切割的 5 例，切割阶段合计约 `46.30s → 6.06s`，下降约 86.9%。7 例的对象数和 patch 数一致，参数路线均未回退；24082/25633 的精确路线分别切开 388/91 个源三角形，排除这些面后，两路线 source-face 两侧归属一致率均为 100%，参数切口 `seam_max_abs` 分别约 `3.30e-4`、`4.31e-4`。这些指标不替代 CSG 实体和连续表面验收。

## 12. 环境与验证边界

当前仓库路径为 `/home/ruancz/project/segmentation_reconstruct`。Seg 与 CSG Notebook 保存的内核元数据均为 py39 / Python 3.9.23。

验证优先使用同模型分割阶段快照，比较面积、绕向、共享边连通性、patch完整覆盖、source-face 归属与拓扑。边界顶点或隐式场残差都不是整条离散折线对解析曲面的 Hausdorff 上界。参数后端还需单独验证最终 CSG 占据、表面和法向。

## 13. 验证与交接边界

- 实现阶段此前在本机实跑的相关分组为：参数切割与控制参数 49 项、精确 surface cut 12 项、样条 7 项、分割合并 25 项通过。测试组可能交叉，不机械相加；24082 两种后端及第11节 7 个样例的模型实验也在实现阶段完成。
- 历史 ABC 自动批跑的定向修复恢复了 6 件闭环切割异常与 2 件源面遗漏。若合并的两个 patch 均无所试圆锥或环面类型的支持，每个初值最多执行 64 次残差评估，仍按既有几何与接缝条件验收。[历史实验](experiments/baseline.md#25-abc-chunk-0000-自动重建实验)
- 2026-12-06 的实跑产物包括同一清单的 1,000 件基准、随后复用产物生成的合成对照，以及独立超时和低分复查。跟进阶段的切割相关分组为 32 项通过。`00009187` 修复退化三角化后端到端完成（111.586 s，IoU 约 0.329），`00008552` 推进到 CSG 环面拟合仍超时。`00000407` 在独立复跑中完成（107.827 s，IoU 约 0.961）。最终代码的全量指标仍待实跑。[协议、快照与逐件记录](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)
- 2026-11-29 实跑的 27 个 Success 自动结果均进入 CSG，13 个带标注样本另有人工回放。切割的源面归属对照与 CSG 几何指标层次不同。`00140750` 在未被任一方案切穿的源三角面上，面积加权归属一致率 94.87%，该范围覆盖 98.57% 原始表面积。两种结果的 CSG 配对指标一致。[协议与产物](experiments/baseline.md#26-success-自动与人工切割配对实验)
- 20 件自动／GT 的归档中，`00025611`、`00140553`、`00140982` 的明显差距定位到分割跨支撑混合，依据 GT 对照局部重新归属；`00025183` 同时涉及自动分区与 CSG 样条接触表达。定向方案和已保留的 GT 辅助结果不等于默认分割器解决了这些情况。[逐件来源](experiments/our_auto_vs_gt/summary.json)
- 路径配置实现阶段曾检查四种输入／输出组合及三个临时导出文件。2026-12-14 交接只核对自动／人工目录映射、Notebook 保存配置和已有产物。Notebook 可视化仍缺浏览器验收。
- 参数路线已有 7 样例的离散分区对照，另有 2 件 Notebook 案例用参数路线恢复 CSG 和 SCAD 导出。仍待在同一批输入上按统一设置与精确路线比较实体、多分辨率占据、表面与法向。
- 2026-12-08 跨组件和 2026-12-13 解析圆角回归均从冻结的 32 件源 OBJ 加 `00003194` 重分割。每个批次用同一新分割比较 CSG 变更前后，局部拆分、截面和必要的圆角恢复发生在 CSG 端。2026-12-13 交接读取归档记录和 Notebook 配置，未执行分割、单元测试或几何评分。[跨组件配对](experiments/baseline.md#210-跨组件-patch-的全新配对回归) · [圆角配对](experiments/baseline.md#212-解析圆角与沉孔的-notebook-配对回归)
- `00024082` 的源凸棱在预分割中已正确识别。终末残片合并在首选凹侧邻接面被分到另一部件后，曾回退至凸侧邻居并吞并 992 个面。后备目标现在排除源凸边界。台阶处 72 条可匹配的凸边中，跨边共用标签的数量由 58 降至 0，输出 patch 数由 14 增至 15。[逐件报告](experiments/our_auto_quality/test/00024082/report.json)
- 仍待专项验收：多-guide/trimmed 参数域、cap/封口/体积、全局来源导出、完整 Seg→CSG 数据契约、多圆柱分组、G1 网络归并、孔启发式及连通共面区域的精确归属。

快照、渲染产物与清理范围统一记录在 `PROJECT_CONTEXT.md`。
