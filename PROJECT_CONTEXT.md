# 项目交接摘要

更新：2026-10-26。当前仓库为 `/home/ruancz/project/segmentation_reconstruct`，`HEAD=0829275`；本摘要只覆盖当前未提交的 mesh segmentation 工作。代码和 Git 状态优先于文档，以下未完成项不构成自动执行授权。

## 当前入口与配置

主入口为 `mesh_segmentation.ipynb → utils.mesh_utils.read_triangle_mesh → pre_split(use_vsa=False) → mesh_segment`。Notebook 当前启用输入为 `example_data/final/ply/00023576_35c7024f831f44048104c331_trimesh_000/gt.ply`；`00023435` 仅为注释候选。`CUT_MODE=auto`，VSA 上限 50/50，VSA/part 可视化关闭，cut/selection 可视化和 verbose 开启，`WRITE_PROXY_CLUSTER/WRITE_PLY/WRITE_FINAL_RESULT` 均关闭。本轮没有执行完整 Notebook、GUI 或正式结果写出。

## 已完成

- Linux 读取带大量 `vc` 行的 OBJ 改用 `trimesh.load_mesh(process=False, maintain_order=True)`，并校验有限顶点、三角面及索引范围，避免 `igl` 逐行警告拖慢 Jupyter。`split()` 改用 SciPy 稀疏连通分量；核对样例仍为 14,182 顶点、28,360 面、108 区域，读取约 `0.129s`，`split` 约 `0.293s → 0.006s`，完整 pre-split 约 `0.355s → 0.048s`。这些只是不含完整 Notebook 的单样例局部基准。
- VSA 修复无放回播种、代理数越界、非流形边和邻接/L2/误差批量计算；Graph Cut 增加空图、零总面积、非法面积与容量检查；Torus 终末识别和合并复用至少要求 `0.99` 接受率。活动入口冷导入、闭包绑定、不可达分支、可变默认参数和 `np.integer` 导出兼容等问题已整理。
- 切割前先在完整 `original` part 上认证孔。轴对称盲孔/贯穿孔沿用完整孔口、底面和拓扑证书；新增平面多边形贯穿孔证书。整条聚合 concave line 只有在每段都唯一归属于同一 `blind/through` 特征时才排除；Graph Cut 保持该孔边连通，曲线切割在特殊分派和人工选择前过滤并重编号。`cut_part` 因缺少 source-face/cap 来源继续保守为 `unknown`。
- 模型 `00023435` 的 7 条 concave line 中，4 条四边形贯穿孔线被认证并排除，剩余 3 条保留为 cutting line。
- patch 邻接边的 concave/convex 类别改由界面底层 mesh edge 的局部有符号二面角按实际边长投票；整体边界拟合与 patch 平均法向只保留非负强度用途。模型 `00023576` 中误判的 `(1,2)`、`(2,4)` 各 154 条底层边均恢复为 convex，核对的 7 条 patch 邻接边均为 convex。
- 边界优化新增解析曲面 G1 seam 认证：仅对 Plane/Cylinder/Sphere/Cone/Torus，在界面边中点比较两侧拟合法向，以绝对点积所得夹角的 90 分位 `≤10°` 为准；普通长度权重保持 `0.35`，仅当前 G1 pair 的二元 band 提升到 `0.5`。不读取 GT、不移动顶点、不改三角形，原有拓扑、锐边、拟合及非 VSA 标签保护保持。
- 模型 `00023576` 的 Cylinder/Cylinder pair `(5,6)` 优化后边界 41 点完全共线，最大直线偏差和最大转角均为 `0`；边界长度 `6.4716546052 → 6.4642205099`。固定种子诊断中 ABC GT 的 `majority_area_error=0`、边界 precision/recall 均为 `1.0`；GT 仅用于离线评价，不进入生产算法。

## 实际验证与未运行项

- 2026-10-22 的较早代码阶段：Seg 测试 `227 passed in 42.76s`；Ruff `F821/F811/B006/B008/B023`、Notebook JSON 和当时的 `git diff --check` 通过。这不是最新孔线、局部凸凹及 G1 修改后的全量结果。
- 孔线过滤和凸凹修复阶段：直接相关测试 `40 passed`。
- G1 阶段：`tests/test_boundary_optimization.py tests/test_analytic_priority.py tests/test_segmentation_merge.py` 为 `38 passed in 37.64s`；随后收紧范围复测为 `5 passed, 4 deselected in 19.92s`。本次收尾后的当前工作树 `git diff --check` 通过；文档收尾没有重跑测试。
- 未运行/未验收：最新代码全量测试、完整 Notebook/GUI、完整人工选线、正式写出、ABC 批量、全部历史模型、HoleFilling、STEP/体积组合、Seg→CSG 回读、CSG 与 DeFillet。本轮没有修改或测试 CSG、DeFillet。

## 工作区与同步范围

当前源码、Notebook、测试和三份 Seg 文档均有未提交修改；`tests/test_graph_cut.py` 仍为未跟踪源码并应保留。工作树还有来源混合的已跟踪 `__pycache__/*.pyc` 修改，未逐项确认来源，未删除或恢复。暂存区为空；未提交、未推送，也未修改 `.git` 内部文件。

本次收尾仅删除已确认可重建且未跟踪的仓库根目录 `.pytest_cache/`。未发现 `.ruff_cache/` 或明确的临时文件；仓库根目录当前没有 `.gitignore`，本轮不擅自新增。所有源码、配置、Notebook、测试、数据、结果和快照均保留，未执行 `git clean/reset`。CSG 技术文档和 DeFillet README 未受影响，因此未更新。

## 未完成与下一步

下一步优先在 Linux `py39` 中按当前 Notebook 配置完成一次受控端到端回放，核对实际内核、孔线过滤后的交互编号、最终分割和写出范围；若面向 ABC 批量，再单独设计无交互后备、失败分类和多模型验收。复杂相交/非轴对称孔、球面或自由曲面底、通用 source-face/generated-cap 传承仍未实现；G1 当前是解析拟合法向启发式，G2/同支持语义缝、噪声鲁棒性和广泛模型质量仍无保证。补洞、封口、体积一致性和 Seg→CSG adapter 继续作为未验收接口范围。
