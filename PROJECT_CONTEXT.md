# 项目交接摘要

交接核对于 2026-12-10。主仓库 HEAD 为 `feb7725`。工作区含未提交的 CSG、Notebook、文档和逐件产物，以及未跟踪的 CADFit 适配器、跨组件模块和实验表。续接以当前工作区为准，跨设备需同步实际文件并核对数据盘链接。

## 入口与有效配置

- **Seg Notebook**。`mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment`。输入可选 `example_data/selected` 或本机 `/pub/data/ruancz/ABC/obj`。保存配置为 `INPUT_SOURCE="abc"`，`ABC_SAMPLE_NAME` 是空元组，先选择一个样本。`OUTPUT_MODE="auto"`，切割后端 `mesh`，阈值 83°／0.95／0.97，VSA 50／50。复制、保存、覆盖三个开关当前均为 `True`。复制开关实际把输入 OBJ 原名复制到 `example_data/selected/`，已有文件或符号链接时跳过。保存输出为 `experiments/our_{auto,manual}/test/<model_id>/seg.{ply,seg,npz}`。只预览时先关闭复制和写出。[Seg 技术文档](SEG_TECHNICAL_DOCUMENTATION.md)
- **CSG Notebook**。`csg_process.ipynb` 当前为 `our_auto` 和 `00003194_2b97354c71234352a346768e_001`，读 `experiments/our_auto/test/00003194/seg.ply`。基础布尔搜索后执行 `refine_component_csg`，参考优先取同名源 OBJ。Torus、patch 可视化与体素验证打开，`export_model=False`，格式为 `openscad`，可选 `obj` 或 `step`。两本 Notebook 保存内核为 py39／Python 3.9.23。[CSG 技术文档](CSG_TECHNICAL_DOCUMENTATION.md)
- **ABC 批处理**。`experiments/abc0000_reconstruction/benchmark.py` 使用固定清单及单件 120 秒预算。`ours` 执行自动分割、CSG 及带源网格检查的复核。`ours_profile` 独立复试有失败报告的样本。GT 标签从 `/pub/data/ruancz/ABC/seg` 与 `/pub/data/ruancz/ABC/raw/0000/feat` 用于诊断。

## 本阶段实跑与结果入口

- **Ours 全新配对重跑，批次 `20261208`**。冻结 Notebook 32 件加当前 `00003194` 从源 OBJ 自动分割并重建，正式文件覆盖 `experiments/our_auto/test/<id>/`。全 33 件共同网格 OBJ IoU@96 均值从 0.8327 到 0.9878，13 件提升，新跑基线达到 0.98 的 19 件均无下降。`# not consistent` 9 件从 0.6669 到 0.9744，7 件提升。正式产物回读确认 33 个 OBJ 水密，32 个 STEP 有效。跨组件回归 6 项通过。完整汇总和配对表因当时仓库配额存于 `/pub/data/ruancz/Ours/shared_patch_20261208_reports/`。[仓库精简汇总](experiments/our_auto/ours_notebook_quality_report.csv) · [实跑协议](experiments/baseline.md#210-跨组件-patch-的全新配对回归)
- **SCAD／OBJ 导出与定向阶段**。SCAD 保留浮点往返精度，默认 OBJ 与 SCAD 共用采样样条轮廓并直接三角化 B-rep。导出定向回归 5 项通过。四件定向恢复及其来源见技术文档。正式 33 件来自全新配对重跑，`00141097` 的圆角结果使用源 OBJ、70° 预分割角度独立重跑。[导出及定向记录](CSG_TECHNICAL_DOCUMENTATION.md#1010-跨组件支撑复核与导出一致性)
- **CADFit 几何基线**。冻结 32 件中 28 件完成、4 件达到 3600 秒上限。26 件水密 OBJ 的平均 IoU@96 为 0.9812。28 件平均上游耗时 1167.1 秒，平均完整脚本耗时 1176.5 秒。ABC 应用户要求停止，记录的 416 件全部超时。真实项目和 `.venv` 在 `/pub/data/ruancz/CADFit`，2026-12-10 已完成迁移校验、Python 3.10.12 依赖冒烟和实验链接检查。`../csg/CADFit` 为兼容链接。[CADFit 协议](experiments/baseline.md#211-cadfit-几何基线) · [Notebook 汇总](experiments/cadfit/notebook_summary.json)

## 历史实验索引

- **历史 Notebook 32 件与 CADFit 配对**。`/pub/data/ruancz/Ours/notebook_20261130/` 保存原报告、SCAD 渲染的 `csg.obj`（29 件水密）、B-rep／占据场的 `reconstruction.obj`（22 件水密）及 30 件 STEP。仓库的 `experiments/compare/notebook_ours_comparison.csv` 与 `notebook_ours_step_solids.csv` 对应这个历史 Ours 与 CADFit 的 28 件子集。[历史基线索引](experiments/notebook_baseline_results.json)
- **Success 自动／人工**。冻结 27 个自动与 13 个人工回放。13 对的基元数、IoU@48/96 及法向两侧正确率一致。以冻结对照表为准。[自动／人工汇总](experiments/our_manual_vs_auto/summary.json)
- **Success 自动／GT**。冻结的 20 对报告含 GT 辅助及保留标签个例，`00140553` 的共同目标体素回退得分约 0.866。当前 `our_auto/test` 指向新跑产物。[历史协议](experiments/baseline.md#27-success-自动与-gt-输入对照) · [历史汇总](experiments/our_auto_vs_gt/summary.json)
- **ABC 历史配对与旧 IR 审计**。999 件参考可评分，历史 Ours／Point2Cyl 的 746 件有效配对平均 IoU 为 0.762／0.442。独立的 `iteration_01` 在旧 IR 上审计，81 件收录提案。[历史配对](experiments/abc0000_reconstruction/fixed.json) · [旧 IR 审计](experiments/abc0000_reconstruction/iteration_01/audit.json)
- **外部基线**。统一从 [索引](experiments/notebook_baseline_results.json) 与 [部署记录](experiments/deployment_status.md) 查找。Point2Cyl 在 Notebook 上的 IoU 中位数为 0.496，权重与网格加密对照已归档。本地适配器只支持并集，域差异与孔洞填平都影响解释。[Point2Cyl 复核](experiments/point2cyl/geometry_diagnosis.json)
- **NeurCADRecon**。600 步批跑与延长拟合仅用于诊断。已复现并修复 `00024036` 的采样框截断，延长拟合的收益因样本而异。[逐例复核](experiments/neurcadrecon/geometry_recheck.json)
- **2026-12-06 Ours ABC**。首轮全量端到端完成 873／1,000 件，复用与定向阶段的合成结果完成 884 件。按 999 件参考分母计零的平均 IoU 从 0.640 到 0.733。超时与 GT 诊断、可表达性筛查和定向恢复分开归档。历史登记的临时原件在本轮交接中未核实。[协议、快照和逐件索引](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)

## 未完成与验证边界

- 最终源码上的 ABC 千件端到端与定向结果的完整导出链仍待验证。`00001244`、`00001255` 仍为空，`00008263` 缺主体候选，`00008552` 通过三角剖分后仍在 CSG 环面拟合超时，`00006829` 合并版仍超时。`00002855` 的固定域参考占据为零。`00008055` 的主体为自由曲面，暂缓。后续按用户授权优先处理现有 CSG 能表达、可复现实现错误的样本。
- 参数切割已有 7 件离散分区对照与 2 件 Notebook 的 CSG 恢复产物，尚缺与精确路线同设置的完整几何对照。多-guide、trimmed 参数域、cap/封口与全局源面导出仍有未接通范围。[Seg 改进计划](SEG_IMPROVEMENT_PLAN.md)
- 当前 `00023582` 的 STEP 回读未通过，水密 OBJ 来自 224 格占据场。`00024132` 的轮廓裁剪 IR 提升，导出 OBJ 未通过配对检查，正式结果使用本轮新跑基线。`00025633` 的 OBJ IoU@96 为 0.8571。通用跨实例精确归属、复杂自由曲面和最终 ABC 全量质量仍待验证。
- Seg Notebook 的复制目的地仍需与 `example_data/abc/` 需求对齐。两个 Notebook 的可视化仍缺浏览器验收。D²CSG Notebook ID 对齐与 NeurCADRecon 统一预算正式全量仍待完成。
- 当前机器未发现 OpenSCAD 可执行文件，SCAD 画面与新 OBJ 的显示仍缺本机复测。完整 STEP 回归曾遇到混合环境的 `igl` 导入及样条用例错误，导出定向实测单独登记。CADFit 的四个 Notebook 超时件和中止的 ABC 未补跑。

## 2026-12-10 本轮文档核对

核对主仓库和 CADFit Git 状态、Notebook 保存配置、跨组件与导出代码、正式逐件报告、CSV 分母及数据盘链接。本轮仅复核已有记录和文档改动，未重新执行 Notebook、pytest、模型回放、渲染、导出或几何评分。上面的测试、回读和迁移冒烟均为此前阶段实际执行。
