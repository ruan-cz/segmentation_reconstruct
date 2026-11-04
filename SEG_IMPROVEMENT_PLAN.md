# Mesh segmentation 逐步改进方案

更新：2026-10-26。以当前代码、`SEG_TECHNICAL_DOCUMENTATION.md` 和 `PROJECT_CONTEXT.md` 为准；本文只记录已完成范围、未验收项和下一步，不授权自动执行历史待办。

## 当前完成与验证边界

- Linux OBJ 读取已绕过 `igl` 对大量 `vc` 行的逐行警告；保序 trimesh 读取、输入校验、稀疏 `split()`、VSA 数值批量化和活动链冷导入清理已完成。单样例 pre-split 约 `0.355s → 0.048s`，仍为 108 区域，不代表完整 Notebook 或全部模型。
- VSA 代理/非流形检查、Graph Cut 输入合法性、Torus 至少 0.99 的终末接受门槛及若干活动链逻辑问题已修复。
- 切割顺序已改为“完整原始 part 认证孔 → 整条 concave line 映射 → 排除唯一归属已认证 blind/through 孔的线 → 再执行 Graph Cut、特殊策略或人工选择”。新增平面多边形贯穿孔证书；`00023435` 的 7 条凹线中 4 条孔线排除、3 条保留。
- patch 边凸凹类别已改为局部 mesh-edge 有符号二面角的长度投票；`00023576` 的 `(1,2)`、`(2,4)` 不再由整体平均法向翻转为 concave。
- 解析 Plane/Cylinder/Sphere/Cone/Torus seam 可按拟合法向夹角 90 分位 `≤10°` 认证 G1，并仅在当前 pair 的 band 将长度正则从 `0.35` 提升到 `0.5`。`00023576` 的 `(5,6)` 边界 41 点最大直线偏差/最大转角均为 0，GT 离线评价的面积误差为 0、边界 precision/recall 为 1；生产实现不读取 GT。
- 最新代码没有全量复测。实际记录为：较早阶段 `227 passed`；孔/凸凹阶段相关测试 `40 passed`；G1 阶段三文件 `38 passed`，最后收紧范围 `5 passed, 4 deselected`。这些数字对应不同阶段，不合并为一次最新全量通过。

## 阶段 0：入口与环境

已完成：Notebook 使用 `read_triangle_mesh()`；当前启用 `00023576.../gt.ply`，`00023435` 仅为注释候选，`CUT_MODE=auto`、VSA 50/50、三个写出开关关闭。Linux `py39` 中 pytest 8.4.1 原已存在，Ruff 0.17.1 为此前经授权安装。

下一步：受控运行完整 Notebook/GUI，确认内核、输入、过滤后的选线编号、输出和写出范围；未明确需要前不扩大模型组合。

## 阶段 1：结构与性能

已完成：稀疏 `split()`、保序静默读取、活动链冷导入清理、VSA 邻接及数值批量化；GraphCut、minimum-cut、参数切割和沿面切割继续保持独立语义。

剩余：样条求交、孔认证和真实终末 VSA 仍可能是热点。只有在具体模型可复现时再剖析，并使用相同输入、设置和多次测量。

## 阶段 2：切割、孔与拓扑

已完成：Graph Cut 输入检查；VSA 代理数/非流形检查；轴对称与平面多边形孔证书；切割前整线孔过滤；六类沿面追踪、互补闭环和全部连通分量逻辑保持。

剩余：复杂相交、非轴对称孔、多个非简单出口、球面/自由曲面底和通用自交认证仍保守为 `unknown`。切割子 part 缺少 `source_face_ids/cut_id/generated-cap` 传承，不能认证人工切口；有限路径预算、退化求交和无进展 cut 仍需专项验收。HoleFilling 主入口仍禁用。

## 阶段 3：拟合、凸凹与边界

已完成：Torus 终末门槛、局部 mesh-edge 长度投票的凸凹分类、解析 G1 seam 局部正则，以及既有拓扑/锐边/拟合保护。边界优化只移动 face label，不修改网格几何。

剩余：G1 阈值和权重尚未做 ABC 批量校准；噪声/弱法向、G2/同支持语义缝、样条连续性和广泛类型歧义无保证。边图优化不能恢复已被合并删除的分界，也不能只用拟合率、patch 数或无凹线验收 part-surface 一致性。

## 阶段 4：来源与 CSG 契约

保留保序 PLY/SEG 输出。尚缺稳定的 `part_id/surface_id`、一对多原始面映射、有向边界、单位及拟合元数据；封口、体积组合、STEP 和 Seg→CSG adapter 未验收。本轮未修改、未测试 CSG 或 DeFillet。

## 阶段 5：下一轮验证

优先级：当前 Notebook 的完整 Linux 回放 → 明确需要时的 ABC 无交互批量 → source-face/cap/体积与 CSG 回读。最新代码应先运行与本轮修改直接相关的完整 Seg 回归，再根据失败或风险决定是否扩大；历史模型和旧快照只作历史证据。

## 本次收尾范围

已同步本计划、Seg 技术文档和精简 `PROJECT_CONTEXT.md`；未更新未受影响的 CSG 文档与 DeFillet README。仅删除已确认可重建且未跟踪的 `.pytest_cache/`；根目录不存在 `.gitignore`，本轮未新增。来源混合的已跟踪 `.pyc`、未跟踪测试、源码、Notebook、配置、数据、结果、快照和暂存区均保留。未执行 `git clean/reset`，未提交或推送。
