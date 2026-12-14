# 项目交接摘要

2026-12-13 在 `tiger10.ios.ac.cn` 核对。主仓库 HEAD 为 `2d3b85e`。工作区含未提交的 CSG 源码、测试、提示词和文档，以及未跟踪的圆角模块、Ours 质量发布入口、D²CSG 适配器、逐件结果和对照表。跨设备续接须同步这些文件及外部原件，并复核链接目标。

## 当前入口与本机配置

- **Seg Notebook**。`mesh_segmentation.ipynb` 保存为 `INPUT_SOURCE="abc"`、`ABC_SAMPLE_NAME=()`、`OUTPUT_MODE="auto"`。预分割和终末阈值为 83°／0.95／0.97，VSA 50／50，使用 `mesh` 切割并启用参数回退。复制、写出、覆盖三个开关均为 `True`。源文件复制到 `example_data/selected/`，分割写入 `experiments/our_{auto,manual}/test/<model_id>/seg.{ply,seg,npz}`。预览时关闭复制和写出。[Seg 技术文档](SEG_TECHNICAL_DOCUMENTATION.md)
- **CSG Notebook**。`csg_process.ipynb` 保存为 `input_source="our_auto"`、`sample_name=()`。选定完整样本名后读对应 `seg.ply`，并优先用同名源 OBJ 调用 `refine_component_csg`。当前 `min_patch_faces=1`，启用 torus、体素验证和 patch 图，`export_model=False`，格式为 `openscad`，`sketch_expression="quality"`，可切换到 `"compact"`。两本 Notebook 保存内核为 py39／Python 3.9.23。本机可读的 `00003194` 源 OBJ 和分割属于历史及回归输入。[CSG 技术文档](CSG_TECHNICAL_DOCUMENTATION.md)
- **ABC 批处理**。`experiments/abc0000_reconstruction/benchmark.py` 标准 `ours` 入口在自动 Seg→CSG 后执行 `refine_csg_with_mesh`，原批次单件预算 120 秒。`ours_profile` 为独立源轮廓复试。ABC 历史固定域使用参考 AABB 每轴两侧外扩 25%，每轴 48 格，参考占据为空时用 96 格。当前主机的 `/pub/data/ruancz/ABC/obj` 和用户提供的 `/pub/data/ruancz/abc/obj` 均不可读。[ABC 协议与归档](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)

## 本阶段实跑、发布与归档

- **Ours Notebook，批次 `20261213`**。冻结 32 件加 `00003194` 共 33 件从源 OBJ 重分割并在同一新分割上配对重建。`00141097` 采用独立 70° 路线。同输入共同网格 OBJ IoU@96 有 6 件提升、27 件持平，33 个 OBJ 水密，32 个 STEP 有效。`00023582` 两路 STEP 均失败。`00023582`、`00025611`、`00025728` 本轮两路分数相同，略低于各自历史归档。2026-12-14 将指定的 5 件已验收重建直接覆盖到各自模型根目录，33 行的 `report_path` 均指向模型根目录的报告。覆盖后回读了这 5 件的正式 OBJ 和 STEP，分别为水密实体和有效单实体。后续通过 `python -m experiments.publish_ours_quality` 指定模式并直接更新对应主 CSV。[质量主报告](experiments/our_auto_quality/ours_notebook_quality_report.csv)
- **Ours 圆角与导出验证**。新版恢复解析轮廓圆弧、整圈端盖圆角和圆柱接圆台的沉孔。OBJ 直接三角化失败时可从验证后的 STEP 边界重试。五件正式 STEP 各回读为单实体，同源 SCAD 的 Manifold 渲染网格与 OBJ 的 IoU@96 为 0.999226–1.000000。实现阶段 py39 的细化测试 6 项、Python 3.11 的 STEP／OBJ 定向组 21 项通过。完整 STEP 套件同一环境下有 8 项失败，在原提交复现，分别涉及 7 项缺少 `igl` 和 1 项样条类型错误。[导出实现与验证边界](CSG_TECHNICAL_DOCUMENTATION.md#1011-解析圆角沉孔与-obj-导出回归)
- **2026-12-14 凸棱与参数化草图复核**。`00024082` 修复终末残片合并跨越凸棱的问题，正式重建为单个等截面拉伸减圆柱刀具，OBJ IoU@96 为 1.000000。33 件从源 OBJ 重跑，对照的其余 32 件持平，全部 OBJ 水密，32 件 STEP 有效。`00140756` 的 SCAD 主体改为两个带圆角旋转体的凸包，保留五棱柱刀具；另三件的 SCAD 改为用线段和圆弧参数生成轮廓。5 件模型的正式文件已回读，当前质量记录在 Ours 主表。[质量主表](experiments/our_auto_quality/ours_notebook_quality_report.csv)
- **SCAD 草图后续更新**。8 件已发布 SCAD 重新渲染并按 48／96 格对源复核，两档均无 IoU 下降。4 件中的 6 个圆形截面改用原生圆柱，`00025183` 输出 B 样条参数，另有 7 个通过几何验收的线圆弧或直边草图。正式 OBJ／STEP 回读通过，导出文件沿用原件。8 件的渲染质量字段随逐件报告同步到 Ours 主表。以后每次更新正式产物均执行该同步。[质量主表](experiments/our_auto_quality/ours_notebook_quality_report.csv)
- **自动重建草图两种模式**。自动分割输入仍共用质量优先目录。两组各自保存模型、逐件报告和主 CSV，逐件状态见 `sketch_status`，同批导出评分见 `sketch_obj_iou_48/96` 和 SCAD 指标。[质量优先](experiments/our_auto_quality/ours_notebook_quality_report.csv) · [简洁优先](experiments/our_auto_compact/ours_notebook_quality_report.csv)
- **D²CSG Notebook**。隔离快照保留上游 `43e78ea` 及本地改动，已完成 32 件历史权重重导出，以及 `00023435` 先导加 31 件从头训练。现用 32 个原生 OBJ 中 8 个水密，31 件新训练的占据场复核中 30 件可评体积，IoU@96 中位数 0.8944。平均单件训练／测试／原生导出为 649.61／9.80／22.34 秒，平均单件总耗时 686.25 秒。批次墙钟 3 小时 58 分 25 秒，实际运行 3 小时 6 分 48 秒。运行快照在 `../csg/D2CSG/notebook_20261213/prepared`，续跑检查点和模型在 `/pub/data/ruancz/D2CSG/notebook_20261213/`，逐件报告随主仓库保存。[归档与复现](experiments/d2csg/README.md) · [逐件结果](experiments/d2csg/fresh_train/results.csv) · [质量与计时](experiments/d2csg/fresh_train/summary.json)

## 冻结实验与未完成项

- **CADFit 几何基线**。历史 `e225bbc` geometry-only Notebook 32 件中 28 件完成，26 件水密 OBJ 的公共 IoU@96 均值 0.9812。历史 ABC 千件试跑登记 416 件超时。当前主机的 `../csg/CADFit` 指向缺失的 `/pub/data/ruancz/CADFit`。后续 100 件配对任务应用户要求停止于路径核对，未启动两种方法的批跑。六个 ABC 候选只记录 Ours 指标，CADFit 分数留空。[历史协议](experiments/baseline.md#211-cadfit-几何基线) · [已停止的 100 件对照](experiments/baseline.md#215-abc-100-件-ourscadfit-对照状态) · [候选表](experiments/compare/abc1000_ours_candidates_for_cadfit.csv)
- **Ours ABC 历史结果**。2026-11-30 的固定域配对对象为 Point2Cyl。2026-12-06 Ours 首轮全量端到端完成 873 件，复用及定向阶段的合并结果完成 884 件。最终源码上的千件端到端与定向导出链仍待验证。`00001244`、`00001255` 为空，`00008263` 缺主体候选，`00008552` 和 `00006829` 存在超时，`00002855` 固定域参考占据为零，`00008055` 自由曲面占优。[历史配对](experiments/abc0000_reconstruction/fixed.json) · [Ours 首轮与合并结果](experiments/baseline.md#29-2026-12-06-abc-千件重跑与后续定向验证)
- **Notebook 与 Success 冻结报告**。2026-12-08 的跨组件对照和 2026-11-30 的历史 SCAD 网格对照保留各自的结果。Success 自动／人工、自动／GT 分开登记。两本 Notebook 的图形交互仍待验收。早期分割的复制目的地为 `example_data/selected/`，与提出的 `example_data/abc/` 尚未对齐。任意三维边链的通用倒角及最终 ABC 源码全量验证仍待完成。[基线索引](experiments/notebook_baseline_results.json) · [自动／人工](experiments/our_manual_vs_auto/summary.json) · [自动／GT](experiments/our_auto_vs_gt/summary.json)
- **分割后续验证**。参数切割已有 7 件离散分区对照、2 件 Notebook 恢复产物。同设置下与精确路线的实体几何对照、多参考线与裁剪参数域、封口体积、全局源面导出仍待完成。[分割验证边界](SEG_TECHNICAL_DOCUMENTATION.md#13-验证与交接边界)

## 本轮文档核对

静态核对 Git 状态、两本 Notebook 保存配置、CSG 候选与导出代码、质量发布入口及归档。检查 33 条 Ours 主报告及配对关联，逐件核对 5 条新版指标与文件。检查 D²CSG 现用 32 条原生和 31 条占据场结果、逐件报告及文件链接，核对检查点路径、准备快照源码摘要及计时字段。核对 ABC 固定清单、可访问的源路径、CADFit 兼容链接及 6 条候选的空白配对分数。以上几何回读、模型评分和测试计数均来自本阶段已有报告。本轮只读取文件、核对记录与链接并更新文档。[本机核对记录](experiments/deployment_status.md#8-2026-12-13-交接核对)
