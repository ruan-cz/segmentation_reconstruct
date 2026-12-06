# 项目交接摘要

更新于 2026-12-03。当前为 `main` / `HEAD=64cc88c`，相关代码、Notebook、测试和实验产物尚有未提交或未跟踪文件。历史实验在不同快照上运行，不能视为当前工作树的全量结果。

## 入口与有效配置

- Seg：`mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment`。`INPUT_SOURCE` 可选 `example_data`（`example_data/selected`）或 `abc`（本机 `/pub/data/ruancz/ABC/obj`）；当前最后一次赋值为 `abc`，`00003194_2b97354c71234352a346768e_001.obj` 存在。`OUTPUT_MODE` 选 `auto` 或 `manual`（交互 `tracing`），启用保存后写 `experiments/our_{auto,manual}/test/<model_id>/seg.{seg,ply,npz}`，默认关闭保存和覆盖。ABC 诊断样本全名在 Notebook `ABC_SAMPLE_NAME`。[Seg 技术文档](SEG_TECHNICAL_DOCUMENTATION.md)
- CSG：`csg_process.ipynb` 的 `gt` 输入按完整样本名读 `example_data/final/ply/<sample_name>/gt.ply`，`our_auto`/`our_manual` 按数字前缀读 `experiments/our_{auto,manual}/test/<model_id>/seg.ply`。当前选 `our_auto`，但 `sample_name` 候选全被注释，需解除一个注释才能运行配置。启用导出时仅生成对应目录中的 `csg.scad` 或 `csg.step`，GT 对应 `experiments/our_gt/test/<model_id>/`；当前导出关闭。两本 Notebook 保存的内核元数据均为 py39 / Python 3.9.23。[CSG 技术文档](CSG_TECHNICAL_DOCUMENTATION.md)

## 本阶段实跑与结果入口

- **Notebook 32 件**：历史 Ours 原件及清单位于 `/pub/data/ruancz/Ours/notebook_20261130/`，不再使用仓库内 `experiments/ours`。32 件均有 IR、SCAD、SCAD 渲染的 `csg.obj`（29 件水密），及 B-rep/占据场三角化的 `reconstruction.obj`（22 件水密）；30 件有 STEP。与当前 Success 下同名文件的来源不同。[Notebook 索引](experiments/notebook_baseline_results.json)
- **Success 自动／人工**：11 月 29 日的 27 自动、13 人工均完成 IR 和 SCAD，13 对的基元数、IoU@48/96、法向两侧正确率一致；自动组 14/27 同时达到三项 0.98。当前逐件分割分别归档在 `our_auto/test` 和 `our_manual/test`，历史报告与配对表集中在 [our_manual_vs_auto](experiments/our_manual_vs_auto)。不把更新后的自动结果混入历史配对。
- **Success 自动／GT**：CSG Notebook 清单的另一批 20 个模型，`our_auto/test` 与 `our_gt/test` 各有 20 组 IR、SCAD、报告和渲染 OBJ；自动侧另外有 7 件仅分割。20 对的 IR 在报告的 @96 域内相同，但部分自动结果有 GT 辅助或沿用已人工核对的标签，不是纯自动成绩。`00140553` 的共同目标评分使用体素回退，IoU@96 为约 0.866。[协议](experiments/baseline.md#27-success-自动与-gt-输入对照) · [结果](experiments/our_auto_vs_gt/summary.json)
- **ABC 千件**：旧固定域复评分复用历史产物，999/1,000 件进入统计，746 件配对有效，平均体积 IoU 为 Ours 0.762、Point2Cyl 0.442。[固定域汇总](experiments/abc0000_reconstruction/fixed.json)；后续 Ours 单方法 [iteration_01](experiments/abc0000_reconstruction/iteration_01/audit.json) 复用旧 IR，763 件可评分，81 件收录改进提案。20 个 Success 对照均未替换，5 个选例有渲染记录。这不是新版千件端到端重跑，提案未覆盖旧结果。[实验口径](experiments/baseline.md#28-abc-iteration_01旧-ir-审计与拉伸假设)
- **外部基线**。统一从 [索引](experiments/notebook_baseline_results.json) 与 [部署记录](experiments/deployment_status.md) 查找。Point2Cyl 在 Notebook 上的 IoU 中位数为 0.496，权重与网格加密对照已归档。本地适配器只支持并集，域差异与孔洞填平都影响解释。[Point2Cyl 复核](experiments/point2cyl/geometry_diagnosis.json)
- **NeurCADRecon**。600 步批跑与延长拟合仅用于诊断。已复现并修复 `00024036` 的采样框截断，延长拟合的收益因样本而异。[逐例复核](experiments/neurcadrecon/geometry_recheck.json)

## 未完成与验证边界

- 历史 ABC 20 件定向复跑恢复 6 件闭环切割异常与 2 件源面遗漏；该轮 4 件空树仍失败，之后 `00000383_239bbf0e92974a32bd214366_004` 单独恢复了环面。其他空树、超时、混合支撑误拟合及 `00002855_86a580f378754e7ea677bb55_000` 的薄体评分仍待处理或复验。[故障分析](experiments/abc0000_reconstruction/failure_analysis.json)。两端盖拉伸提案尚未接入默认入口，未全量重跑新版两阶段方法。
- 参数切割已有 7 件离散分区对照与 2 件 Notebook 的 CSG 恢复产物，尚缺与精确路线同设置的完整几何对照。多-guide、trimmed 参数域、cap/封口与全局源面导出仍有未接通范围。[Seg 改进计划](SEG_IMPROVEMENT_PLAN.md)
- `00025183` 的共面接触已做定向验证，不回填旧人工配对；`00025633` 当前仅有分割归档，`00025749` 也尚无新版 CSG 结果。GT 辅助的 `00025611`、`00140553`、`00140982` 尚缺纯自动复现；`00141097` 保留既有 GT 辅助标签。
- CSG Notebook 需先选模型；将 ABC 原始 OBJ 保留完整文件名复制到 `example_data/abc/` 的功能尚未实现，该目录本轮核对为空。两项均未在交接中改代码。D²CSG Notebook ID 对齐与 NeurCADRecon 统一预算正式全量仍待完成。

## 2026-12-03 文档核对

核对了 Git 状态（含未跟踪文件）、相关实现、两个 Notebook 的配置段、实验汇总和本机归档入口；只执行了提取出来的纯路径配置和既有报告的计数/读取。未启动 Notebook 内核或 GUI、未运行 pytest、模型回放、渲染或重评分。只改交接文档，未清理、改暂存区、提交或推送。跨设备须重新核对未跟踪产物、`../csg`、ABC 数据盘及 `test/` 链接。
