# 项目交接摘要

更新：2026-11-09。当前基线 `HEAD=d116a48`（run speed; boundary refine; progress update）。三处性能改动及 Seg Notebook 更新已进入该提交。交接后待提交的是四份文档。

## 入口与配置

- Seg 入口 `mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment`。当前输入 `example_data/selected/00024082_de448e53313b4faa9dff2245_trimesh_049.obj`，选择1，auto，83°，粗拟合0.95，终末0.97，VSA50/50。cut、selection 图和 verbose 开启，VSA、part 图和三个写出开关关闭。
- CSG 入口 `csg_process.ipynb → prepare_patch_graph → candidates/Boolean → validate/export`。所有 PLY 候选均注释，须选择有效输入。当前为 OpenSCAD，`export_model=False`。
- 此前回放用 `D:/anaconda/envs/py39/python.exe`（3.9.21）。Seg 与 CSG Notebook 元数据分别为 py39/3.9.21、base/3.12.3。当前工作树无 DeFillet 目录或既有 README。

## 已完成与验证

- 切割移除每轮继续询问。仅无凹边且存在未拟合的 Others 时运行终末 VSA。VSA 复用上一轮从实际归属算出的最远种子，再由全部新旧种子重新分配。边界优化与模型重拟合交替，修复 24040 从圆柱重拟合成平面后的接缝锯齿。
- 三处性能改动在 `cutting/surface.py`、`primitive_fitting/spline_extrusion.py`、`patch_segment/boundary_optimization.py`。此前24082选择1的固定设置回放为49.32→41.96秒，最终网格、面标签及关键中间结果逐项相等。此前相关回归201项通过，含24040及CSG样条单项。
- 本次只静态核对实现、Git 差异和 Notebook。已保存的 24082 Notebook 输出显示 2 个子物体、VSA 1 次，分割 compute/input/wall 为46.8268/2.6438/49.4706秒。运行代码版本未记录。本次未重跑回归、Notebook/GUI、整模 CSG、STEP 或导出。
- 共面跨实例分析已完成反例证明和几何渲染。反例由正交拉伸体相接形成，组合体为凸体且不存在共同拉伸方向。PNG 与渲染脚本为本机产物，见下文及 Seg 技术文档第10节。

## 未完成与下一步

- 24040/24082 的共面跨实例归属尚未实现。先明确一致性相对于哪种实体表示，再验证残余块能否用单实体解释。对需多实例的情况，设计共面局部细分、归属及布尔验收。CSG 当前按整块 patch 认领和计分。
- 若继续提速，优先用固定设置复用快照检查求交、样条搜索及 VSA。全局来源映射、封口/体积、Seg→CSG 回读及孔/G1启发式仍需专项验收。

## 工作区与清理

- 本次清理1个渲染用 Matplotlib 字体缓存。仓库内未发现新的缓存或临时文件候选。上次交接删除的113个 `.pyc` 和4个 `.DS_Store` 已由 `d116a48` 记录，该提交也包含 `.gitignore`。
- 保留 Notebook、配置、数据、结果及此前验证快照。性能对照目录为 `C:/Users/ruan/AppData/Local/Temp/seg-speed-ZeRXi9`。其他历史 `seg-*` 目录可能含复用快照，留作后续逐项审查。
- 保留反例 PNG `C:/Users/ruan/.codex/visualizations/2026/11/04/01a1a52c-dee2-7891-bc46-9220e27cde94/orthogonal_extrusions_counterexample.png` 及脚本 `C:/Users/ruan/AppData/Local/Temp/seg-render-13Ap5r/render.py`。本机图和快照不随 Git 同步。
- 更新范围为 Seg 根技术文档及改进计划、CSG 根技术文档与本摘要。暂存区保持原状，未提交或推送。
