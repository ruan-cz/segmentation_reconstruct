# 新对话与跨设备交接提示词

> 12 月 17 日续接：先查 [交接摘要](PROJECT_CONTEXT.md) 和 [迁移索引](experiments/test_result_locations.json)。旧主机缺件记录按日期解读。CADFit 两版 Notebook 32 件已完成，直接读 [配对表](experiments/cadfit/learned_vs_geometry.csv)，不重复批跑。Ours 00024792 相邻曲线迭代合并仍待实现，未经新任务授权不续跑、不覆盖两套正式结果。

更新于 2026-12-17。在实际仓库根目录开启新对话，复制第 1 节并填写任务。同设备或跨设备续接均以当前文件与代码为准。

## 1. 开始新对话时复制（必用）

> 首次进入仓库时阅读 `agent.md` 和 `resume_prompt.md`；续接任务时按需读取 `PROJECT_CONTEXT.md` 的相关段落。交接和技术文档可能滞后，不能代替当前代码事实，也不要假设能看到旧对话或其他设备上的对话。核实本机路径、依赖和任务涉及的 Notebook 输入及控制参数，不把历史待办当作新授权。
>
> 1. 保留现有未提交改动、未跟踪文件、配置和结果，不擅自提交、推送或清理。明确说明未验证项，历史测试不能写成本轮重新通过。
> 2. 外部 CSG／CAD baseline 默认在同级 `../csg/<project>/`，用户指定的数据盘路径优先。从 `experiments/baseline.md` 核对实验协议及归档，区分 Notebook 32 件、Success 自动／人工与自动／GT 对照、ABC 千件固定域评分与定向审计。核对产物链接、生成方式和配置后复用已有结果。未明确要求部署时不自动下载、安装或运行。
> 3. ABC 续接先区分全量端到端、快照或 IR 复用、定向复跑与独立轮廓后备。对失败或低分件，先判断现有 CSG 能否表达主体，再定位分割或重建的实现错误。GT 只用于诊断和对照，自由曲面占优且现有操作难以表达的样本暂缓。改动按实际影响核对成功对照。
> 4. 项目文件、日志和临时产物限定在 `~/` 与 `/pub/data/ruancz/`，检查符号链接的实际目标。Ours 自动逐件产物按草图模式放在 `experiments/our_auto_quality/test/<model_id>/` 或 `experiments/our_auto_compact/test/<model_id>/`，跨方法汇总放在 `experiments/compare/`。仓库配额受限时登记数据盘实址。要求干净重跑时，以新运行的同输入结果对照前后，并复核正式导出的几何。
> 5. 修复重建时保护既有成功结果。除非另有指定，更新后从原始输入重跑重建回归集的全部样例，用相同口径比较前后结果并回读正式导出。单件定向重导出须记录复用的 IR 或 SCAD、导出后端和验证范围。确认成功件无退化后再发布，记录未完成的验证。
> 6. 每次更新 Ours Notebook 正式产物都必须在同一轮同步更新质量主 CSV。验收后直接覆盖正式文件和 `report.json`，对每个受影响模式运行 `python -m experiments.publish_ours_quality --mode <quality|compact>`，仅更新 SCAD 时加 `--scad-only`。回读对应主 CSV 核对指标及 `report_path`，比较两种草图模式时使用同批 `sketch_obj_iou_48/96` 和 SCAD 字段。配对评分写入逐件报告，已有配对表时用 `--comparison` 关联已评估模型。
> 7. D²CSG 续接从基线索引定位现用批次和原件，核对计时来源及分母。历史权重重导出、从头训练、保留先导分别引用各自结果。已停止的比较任务按交接记录的状态保留，等用户重新授权后续接。
>
> 本次任务：〔填写具体任务；若续接，引用 PROJECT_CONTEXT.md 中本次要处理的事项〕

## 2. 人工触发后的文档分工

以下分工仅用于用户明确要求的交接或文档收尾。更新受影响的现有文档，按 `agent.md` 核对 Git 状态。文件清理与 Git 同步分别由用户授权。

将阶段实跑及其参数、输入来源、指标分母和产物入口记入对应实验节。将本轮静态核对及未运行项单独记在交接摘要。仅整理文档时使用已有报告核实结果，记录报告对应的源码快照和逐件原件位置。

| 文件 | 更新时机与内容 |
|---|---|
| `PROJECT_CONTEXT.md` | 精简记录当前状态/入口、有效配置、实际验证、未完成和下一步；替换过时摘要，不累积会话日志 |
| `SEG_TECHNICAL_DOCUMENTATION.md` / `SEG_IMPROVEMENT_PLAN.md` | 整理 segmentation 变更时同步更新实现说明、完成项与剩余问题 |
| `CSG_TECHNICAL_DOCUMENTATION.md` | 整理 CSG 变更；使用根目录文件 |
| `experiments/baseline.md` / `experiments/deployment_status.md` | 维护实验协议、当前结果、部署配置与逐件产物入口 |
| `fillet_detector/README.md` | 整理 DeFillet 变更 |
| `agent.md` / `resume_prompt.md` | 按人工指令维护长期开发/续接约定，不记录逐轮算法日志 |
| `todo.md` | 仅整理受影响的研究推导，不替代交接摘要 |

## 3. 整理文档/切换对话时发送

需要整理文档或切换对话时，可发送下面的交接指令。

> 准备交接，请停止扩展任务，更新受影响的提示词、实验文档、技术文档与 `PROJECT_CONTEXT.md`。以当前代码和产物为准，记录实验协议、归档位置、实际验证与未完成项。将本阶段实验和本轮文档核对分别记录，避免重复运行已有实验。

## 4. 跨设备使用注意

新对话需要读到本次工作的实际文件。每次切换设备前，按实际Git状态确认有无未提交改动及未跟踪的源码、测试、技术文档和结果；仅切换对话或同步已有Git提交不会自动带上这些文件。跨设备前须确认所需文件已通过用户选择的方式同步；本提示词不授权自动提交、推送或清理。

`../csg` 与 `/pub/data/ruancz` 中的原件独立于主仓库。切换设备时核对链接目标、Notebook 输入和写出开关。自动分割由两个 CSG 模式共用，入口是 `experiments/our_auto_quality/test/<model_id>/seg.ply`。现用纯自动结果从 [质量优先 33 件](experiments/our_auto_quality/ours_notebook_quality_report.csv) 或 [简洁优先 33 件](experiments/our_auto_compact/ours_notebook_quality_report.csv) 的 `report_path` 定位。查看 `score_protocol` 和逐件报告的 `mesh_backend`，配对报告的后端也可能位于 `after`。

截至 2026-12-14，`tiger10` 上的历史 Ours 数据盘原件、CADFit 兼容链接目标和登记的 ABC OBJ 目录均不可读。历史 Ours 32 件从 [基线索引](experiments/notebook_baseline_results.json) 定位，Success 两组对照沿用各自的冻结表。路径核对见 [本机交接记录](experiments/deployment_status.md#9-2026-12-14-交接核对)。

D²CSG 的现用结果包含 31 件从头训练和 `00023435` 先导，运行快照在同级项目，新增训练检查点和续跑原件在数据盘。[D²CSG 归档及计时](experiments/d2csg/README.md)

ABC 的汇总、逐件表和源码摘要见 [实验清单](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)。Ours／CADFit 无学习版的 100 件对照已停止于路径核对，6 件候选只记录 Ours 指标。[任务状态](experiments/baseline.md#215-abc-100-件-ourscadfit-对照状态)
