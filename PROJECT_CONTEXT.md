# 项目交接摘要

## 2026-12-17 交接
阶段实跑：CADFit 32 件几何／学习成功 28／26，[协议与配对](experiments/baseline.md)。D²CSG 24 件缺 72 链接。
本轮只核对 Git、归档、配对统计和两套主表。00024792 邻曲线合并未实现，见 [CSG](CSG_TECHNICAL_DOCUMENTATION.md)。

## 12 月 14 日历史快照

2026-12-14 在 `tiger10.ios.ac.cn` 核对。仓库为 `/home/ruancz/project/segmentation_reconstruct`，文档编辑前 HEAD 为 `ea041e1`（`fix bugs & sketch geometry`），Git 工作区干净。跨设备续接时，另核对同级项目、数据盘和本机实验缓存的实际位置。

## 当前入口与本机配置

- **Seg Notebook**。`mesh_segmentation.ipynb` 保存为 `INPUT_SOURCE="abc"`、`ABC_SAMPLE_NAME=()`、`OUTPUT_MODE="auto"`。运行前需选定完整样本名。预分割角 83°，基础／终末拟合阈值 0.95／0.97，VSA 上限 50 个代理、50 轮，残片面积比 0.03，`mesh` 切割并启用参数回退。复制、写出、覆盖均为 `True`。源文件复制到 `example_data/selected/`，分割写入 `experiments/our_auto_quality/test/<model_id>/`，人工模式写入 `experiments/our_manual/test/<model_id>/`。[Seg 技术文档](SEG_TECHNICAL_DOCUMENTATION.md)
- **CSG Notebook**。`csg_process.ipynb` 保存为 `input_source="our_auto"`、`sample_name=()`。选定完整样本名后从质量优先目录读取 `seg.ply`，用可读的同名源 OBJ 做几何复核。配置为 `min_patch_faces=1`，启用 torus、体素验证和 patch 图，`sketch_expression="quality"`，简洁模式默认绝对 IoU 降幅上限为 0.003，`export_model=False`，格式为 `openscad`。两本 Notebook 的内核元数据均为 py39／Python 3.9.23。[CSG 技术文档](CSG_TECHNICAL_DOCUMENTATION.md#112-标准调用流程csg_processipynb)
- **Ours 正式产物与发布**。质量优先和简洁优先各保存一套 33 件结果。续接时由每套主表的 `report_path` 找现用报告。每次覆盖产物后运行 `python -m experiments.publish_ours_quality --mode <quality|compact>` 同步对应主表。已有批次配对表使用 `--comparison`，仅更新 SCAD 时用 `--scad-only`。历史 `experiments/our_auto/` 的正式文件已迁入质量优先目录。[质量优先](experiments/our_auto_quality/ours_notebook_quality_report.csv) · [简洁优先](experiments/our_auto_compact/ours_notebook_quality_report.csv)
- **ABC 批处理**。`experiments/abc0000_reconstruction/benchmark.py` 的 `ours` 在自动 Seg→CSG 后、剩余预算允许时用 `refine_csg_with_mesh`。历史单件预算 120 秒，`ours_profile` 用于独立源轮廓复试。ABC 固定域是源 AABB 每轴两侧各外扩该轴长的 25%，每轴 48 格，参考占据为空时用 96 格。[冻结清单与协议](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)

## 本阶段实跑与正式结果

- **Ours 圆角与凸棱回归**。2026-12-13 圆角／沉孔批次使用冻结 32 件加 `00003194`，从源 OBJ 重分割后按同输入配对；`00141097` 用 70° 路线。OBJ IoU@96 有 6 件提升、27 件持平，5 件指定产物后来发布。12 月 14 日凸棱修复的 33 件回归中，`00024082` 改为单个等截面拉伸配圆柱刀具，正式 OBJ IoU@96 达 1.000000，其余 32 件持平。后续 8 件 SCAD 的参数化草图更新以正式导出和 48／96 格渲染核验。[历史配对和发布口径](experiments/baseline.md#212-解析圆角与沉孔的-notebook-配对回归)
- **Ours 草图两模式**。基础链另从源 OBJ 重跑 33 件。正式模式配对使用同一套现用自动分割和已验收的 CSG，在源与参评输出的联合域采用等距 48／96 格。简洁优先的 7 件采用简化草图，26 件沿用质量优先几何。两套各有 33 个水密 OBJ、33 个可评分 SCAD、32 个有效 STEP。`00023576` 的简洁版用 5 段圆弧构成外轮廓，SCAD IoU@96 为 0.999652 → 0.999050，OBJ 为 0.999652 → 0.999960。同批比较用 `sketch_obj_iou_48/96` 和 SCAD 指标。模式间端到端耗时尚未实测。[草图评分协议和分母](experiments/baseline.md#质量优先和简洁优先的草图配对)
- **`00023582` 定向 OBJ 更新**。源 OBJ 定向重跑用于核对基础链，正式重导出复用现用 SCAD。OpenSCAD Manifold 索引 OFF 经 libigl 短边折叠后写 OBJ，取代旧的 224 格占据场网格。两套正式 OBJ 回读均为单个水密实体，6,020 面，IoU@96 对源从 0.974074 升至 0.989871，48／96 格与 SCAD 的相互 IoU 均为 1。正式目录缺 STEP。记录和校验摘要见两份逐件报告。[质量优先](experiments/our_auto_quality/test/00023582/report.json) · [简洁优先](experiments/our_auto_compact/test/00023582/report.json)
- **Ours 测试记录**。草图模式阶段以 `00023576` 在 py39 跑过 Notebook 重建及两种选择配置，正式写出关闭。py39 组合测试 40 项通过、26 项跳过。Python 3.11 的 STEP 套件 23 项通过、8 项失败，其中 7 项环境缺 `igl`，1 项触发既有 B 样条列表输入错误。实现阶段的早期测试与本机缓存另见技术文档。[导出与验证边界](CSG_TECHNICAL_DOCUMENTATION.md#1012-草图表达选择与单件网格重导出)
- **D²CSG Notebook**。现用原生结果为保留的 `00023435` 新训练先导加其余 31 件从头训练，32 件中 8 件可做实体评分。31 件占据场复核中 30 件可做体积评分，其 IoU@96 中位数 0.8944。31 件平均训练／测试／原生导出为 649.61／9.80／22.34 秒，单件总墙钟均值 686.25 秒。首次启动至结束 3 小时 58 分 25 秒，各段实际运行时间合计 3 小时 6 分 48 秒。历史权重重导出和对应占据场复核各 32 件，另行引用。准备快照在同级项目，新增训练原件在数据盘。[档案、计时口径与分母](experiments/d2csg/README.md)

## 未完成项与冻结档案

- **Notebook 与常规几何导出**。两本 Notebook 的图形交互、完整 STEP 套件的成功验收、`00023582` 的正式 STEP 和其常规 OBJ 导出链上的再现验收待完成。任意三维边链的通用倒角仍待验证。参数切割已有 7 件离散分区对照及 2 件 Notebook 恢复产物，统一设置下的实体几何配对、多参考线与裁剪域、封口体积和全局源面导出待验收。[分割验证边界](SEG_TECHNICAL_DOCUMENTATION.md#13-验证与交接边界)
- **ABC 与 CADFit**。Ours 2026-12-06 首轮全量端到端完成 873 件，复用和定向补跑后的合并结果完成 884 件。最终源码的千件端到端验证仍待完成。Ours／CADFit 无学习版 100 件质量和耗时对照已按用户要求停止于路径核对，6 件候选只有 Ours 指标。当前主机的 CADFit 兼容链接目标及 ABC 登记路径不可读，恢复依赖本机原件和用户授权。[冻结结果与停止记录](experiments/baseline.md#215-abc-100-件-ourscadfit-对照状态)
- **历史 Ours 和 Success 对照**。2026-11-30 的 32 件历史渲染与 2026-12-08 跨组件配对分别按各自协议引用。本机缺少历史 Ours 数据盘原件，仓库内的主表和论文冻结材料可查。Success 自动／人工与自动／GT 继续引用各自冻结表。部分冻结自动／GT 结果带人工或 GT 辅助归属。[基线索引](experiments/notebook_baseline_results.json) · [自动／人工](experiments/our_manual_vs_auto/summary.json) · [自动／GT](experiments/our_auto_vs_gt/summary.json)

## 12 月 14 日文档核对

仅核对 Git、Notebook 保存配置、导出和发布入口、66 条 Ours 主表记录及模型文件，并比对 `00023582` 报告记录的 IR、SCAD 和 OBJ 摘要。核对 D²CSG 现用和历史入口、源码摘要与计时字段，核对 ABC 清单、可读源路径和 CADFit 链接。上节几何回读、评分、训练和测试均引用此前实验，本轮未重复运行。[本机路径与静态核对](experiments/deployment_status.md#9-2026-12-14-交接核对)
