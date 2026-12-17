# Baseline 部署与结果登记

## 2026-12-17 现用归档

阶段迁移：[索引](test_result_locations.json) 保留 8 个仓库内目录，包括五种外部方法 test、CADFit 几何 Notebook 和 Ours 两组历史归档。原路径为兼容入口，旧主机记录按日期解读。已清理 CADFit 三个先导目录、NeurCADRecon 两个复核目录、Point2Cyl diagnosis 和 D²CSG 中断首轮目录，保留诊断与首轮汇总。CADFit 学习版另存 [learned](cadfit/learned)，运行依赖 ../csg/CADFit、数据盘 learned_runtime 和本地生成的流水线，跨机须另核对。结果与源码不一定随 Git 同步。

本轮文档核对：HEAD d09b2ee，工作树有修改，含 csg_process.ipynb 和 CADFit 适配器；learned.py、配对 CSV 和迁移索引未跟踪。读取学习汇总及 32 行配对表，复算共同有效 20／23／19 件的三项均值，见 [实验协议](baseline.md)。核对两套 Ours 主表各 33 行与 00024792 文件名、草图选择分支和 D²CSG 失效链接。未重跑训练、推理、渲染、几何回读、评分或测试，未发布 Ours 新产物。

本文件登记外部 baseline 的本机状态和统一案例产物。第三方源码、环境、checkpoint 与逐样本原件存放在 `../csg/` 或 `/pub/data/ruancz/`。仓库内各方法的 `test/` 提供原件入口。

## 1. 状态口径

| 状态 | 含义 |
|---|---|
| 未开始 | 本机未发现对应项目目录 |
| 已存在／未核实 | 已有源码、数据或结果，但本轮未验证环境和推理 |
| 环境可用 | 已在记录的环境中完成最小依赖检查 |
| 推理可用 | 已用固定样例完成官方推理并保存命令与输出 |
| 评测可用 | 已接入统一输入、导出和指标统计 |

部署状态与实验结果必须分开记录。历史文件、旧日志或已有输出不能写成本轮重新通过。

## 2. 项目与历史归档

本节保留各方法的实跑和历史部署记录。`tiger10` 最近一次路径核对见第 9 节。

| 项目 | 本机路径 | 源码／Git | 数据或结果 | 验证记录 | 当前状态 |
|---|---|---|---|---|---|
| D²CSG | `../csg/D2CSG` | `43e78ea`，保留本地改动并隔离运行 | [现用原生导出](d2csg/fresh_train/results.csv) · [占据场复核](d2csg/fresh_train_field/results.csv) | 31 件从头训练及导出，含先导的 32 个原生 OBJ 中 8 件水密，31 件复核中 30 件水密 | [导出与计时审计](d2csg/fresh_train/audit.json) |
| CAPRI-Net | `../csg/CAPRI-Net` | 未发现 | 未发现 | 未运行 | 未开始 |
| SECAD-Net | `/pub/data/ruancz/secad-net` | `29a9d4e`，官方预训练权重 | [测试结果](secad-net/test) | Notebook 32/32 输出 OBJ，0 件水密 | 预训练直推已验证，开放网格不进入实体评分 |
| Point2Cyl | `../csg/point2cyl` | `6a6b67e`，有 PyTorch 特征分解兼容修改 | [测试结果](point2cyl/test)，[ABC 固定域评测](abc0000_reconstruction/fixed.json) | Notebook 32/32 输出 OBJ，32 件水密，体积 IoU 中位数 0.496 | 本地 Point2Cyl + IGR 并集适配与诊断已归档 |
| CAD-Recode | `/pub/data/ruancz/cad-recode` | `03e3262`，官方 v1.5 权重 | [逐案例结果](cad-recode/results.csv) | Notebook 31/32 导出 OBJ 与 STEP，26 件 OBJ 水密 | 点云推理已验证，`00023576` 的圆弧构造失败 |
| cadrille | `/pub/data/ruancz/cadrille` | `d72acc6`，官方 RL 权重 | [逐案例结果](cadrille/results.csv) | Notebook 32/32 导出 OBJ 与 STEP，32 件 OBJ 水密 | 点云推理已验证 |
| CADFit | 历史目标 `/pub/data/ruancz/CADFit`，`../csg/CADFit` 为兼容链接 | `e225bbca0a27edab55794996eaaad777feb0a739`，Python 3.10.12 的 `.venv` 随项目迁移 | [Notebook 逐件表](cadfit/notebook_results.csv) · [历史汇总](cadfit/notebook_summary.json) | 无学习配置的 Notebook 28/32 完成，26 件网格水密，4 件超时。ABC 千件试跑历史登记 416 件超时 | 当前主机缺少链接目标和环境，ABC 100 件对照已停止于路径核对 |
| Point2CAD | `../csg/point2cad` | 未发现 | 未发现 | 未运行 | 未开始 |
| Split-and-Fit / NVDNet | `../csg/NVDNet` | 未发现 | 未发现 | 未运行 | 未开始 |
| NeurCADRecon | `/pub/data/ruancz/NeurCADRecon` | `794a102`，逐件拟合 | [旧批跑](neurcadrecon/test)，[几何复核](neurcadrecon/geometry_recheck.json) | 600 步试跑导出 32 件，31 件水密。复核有 10 件 IoU 低于 0.75 | 短预算结果仅供排查 |
| CSG-Stump | `../csg/CSGStumpNet` | 未发现 | 未发现 | 未运行 | 未开始 |
| ExtrudeNet | `../csg/ExtrudeNet` | 未发现 | 未发现 | 未运行 | 未开始 |

FR-CSG 与 CAD-SIGNet 当前不列入部署表：本次检索未确认官方可运行代码。DeepCAD 作为数据集和序列表示基础，不作为统一点云／网格输入的独立重建部署项目。

Notebook 的历史统一输入清单登记在 `point2cyl/test/manifest.json`，仓库内可读的同批 32 件源 OBJ 清单见 [D²CSG 输入索引](d2csg/manifest.json)。部署版本、检查点和运行参数见 [结果索引](notebook_baseline_results.json)。CAD-Recode 和 cadrille 共用 PyTorch 2.5.1+cu121 环境，在 V100 上使用 FP16 与 SDPA。Point2Cyl 曾使用项目内 `.venv`，复用 `d2csg` 的 Python 3.7 和 PyTorch 1.13.1+cu117，Chamfer CUDA 扩展安装在该 `.venv` 中。

CADFit 的 [几何版](cadfit/geometry/notebook) 和 [学习版](cadfit/learned/notebook) 分开存放。先导样本 [00025183](cadfit/geometry/notebook/00025183) 已并入几何版。[先导配置](cadfit/deployment.json) · [几何版汇总](cadfit/notebook_summary.json) · [学习版汇总](cadfit/learned/summary.json)

## 3. NeurCADRecon 几何复核

旧批跑每件使用 600 步、每步 2,048 个表面点，官方默认分别为 10,000 步和 20,000 点。旧记录中的 32/32 表示 OBJ 导出完成。几何复核使用参考包围盒两侧各扩展 25% 的固定域，每轴 48 格，参考占据为空时加密到 96 格。31 件水密网格有体积 IoU，范围为 0.222–0.995，中位数为 0.940，其中 10 件低于 0.75。逐件结果见 [geometry_recheck.json](neurcadrecon/geometry_recheck.json)。

| 复核项目 | 样本 | 结果 |
|---|---|---|
| 等值面提取域 | `00024036` | 旧网格的 188 条开放边均位于采样框的 Y 正侧。沿穿过零等值面的边界扩展采样域并保留原步长，600 步复跑得到水密网格，IoU 为 0.490。 |
| 600 步与 3,600 步对照 | `00023435` | IoU 由 0.915 降至 0.902。 |
| 600 步与 3,600 步对照 | `00024082` | IoU 由 0.957 升至 0.990。 |
| 600 步与 3,600 步对照 | `00025611` | IoU 由 0.222 升至 0.286，缺失体素仍占参考体素约 71.1%，连通分量由 1 个增加至 10 个。 |

采样域扩展修复了已复现的截断问题。延长拟合的收益因样本而异，短预算结果登记为诊断数据，正式对比需要按确定的拟合协议复核全量。两组复跑数据见[几何复核汇总](neurcadrecon/geometry_recheck.json)。

## 4. Point2Cyl 几何诊断

Notebook 归档采用 Fusion Gallery 主干、独立预训练 IGR、8,192 个表面点、192 格草图与 128 格三维网格。官方可视化默认载入同一检查点中的草图网络，也支持独立 IGR。轴拟合已与官方辅助实现对照。旧网格在参考包围盒每侧扩展 25% 的域内评分，使用每轴 48 个体素中心，参考占据为空时改为 96。共 32 件有网格 IoU，均值 0.475，中位数 0.496，16 件低于 0.5。

| 对照 | 观测 |
|---|---|
| 4 件固定采样，替换主干及草图权重组合 | 配套 Fusion 权重的隐式占据 IoU 下降 4/4。配套 DeepCAD 权重提升 1/4。比较固定本地并集规则。 |
| `00023435` 固定草图及拉伸参数，三维网格 128 → 256 | 网格 IoU 为 0.172374 → 0.172468。 |
| 相同 Fusion 主干，8 件 Fusion Gallery 与 4 件 ABC | 逐件平均无向法向角误差的中位数分别为 7.39° 和 10.16°。两组沿用各自点采样方式。 |

本地适配器只支持并集。参考模型的减法孔洞可能被填平，`00025063` 的轴向射线复核观察到这一现象。域差异和输出规则均影响结果，现有小样本对照无法确定边界模糊的单一原因。论文报告应注明使用本地并集适配版本。逐件分数见[诊断汇总](point2cyl/geometry_diagnosis.json)。官方权重与可视化流程见 [项目源码](https://github.com/mikacuy/point2cyl/blob/main/visualizer.py)。

## 5. Ours 的 Notebook 结果

32 件均有 `csg.json`、`csg.scad`、`csg.obj` 和 `reconstruction.obj`，30 件有 STEP。27 件复用自动切割归档，5 件补跑。补跑中 `00140923` 关闭终末边界优化并使用参数切割，`00140967` 使用参数切割，两件均关闭精确回退。补跑 IR 使用归一化坐标，`normalization.json` 记录逆变换，SCAD 与网格均对应原模型坐标。

| 文件 | 来源与验证 |
|---|---|
| `csg.obj` | OpenSCAD 2021.01 渲染 `csg.scad` 为 STL 后转 OBJ。32/32 可读取，29 件水密。开放网格为 `00140400`、`00140750`、`00141097`。 |
| `reconstruction.obj` | 30 件由通过 IR 占据一致性检查的 B-rep 三角化并输出 STEP。`00025183` 和 `00024961` 由占据场三角化。合计 32 件、22 件水密。 |

以上为 2026-11-30 的 32 件历史批次，实际归档位于 `/pub/data/ruancz/Ours/notebook_20261130/test`，逐件 `manifest.json` 在其父目录。由 [Notebook 基线索引](notebook_baseline_results.json) 的 `methods.ours` 定位数据盘；仓库内已无 `experiments/ours/`，历史 32 件不是当前 GT 测试目录。

[质量优先目录](our_auto_quality/test) 和 [简洁优先目录](our_auto_compact/test) 的模型根目录各保存 33 件的正式几何及逐件报告。自动分割的现用入口在质量优先目录。主 CSV 的 `report_path` 定位逐件报告，`score_protocol` 标记评分口径。两组各有 33 件水密 OBJ、33 件可评分 SCAD 渲染和 32 件正式 STEP。`00023582` 的两套 OBJ 由同一现用 SCAD 定向重导出。[质量优先汇总](our_auto_quality/ours_notebook_quality_report.csv) · [简洁优先汇总](our_auto_compact/ours_notebook_quality_report.csv) · [配对协议](baseline.md#质量优先和简洁优先的草图配对)

历史 40 组自动／人工和 20 对自动／GT 的分母、标签来源及 SCAD 导出方式保存在各自冻结表中。当前 `our_auto_quality/test` 已发布后续纯自动结果。[自动／人工](our_manual_vs_auto/summary.json) · [自动／GT](our_auto_vs_gt/summary.json)

## 6. 单次运行登记字段

每次产生可用于论文统计的结果时，在 `experiments/` 下增加或更新汇总表，至少记录：

| 字段 | 内容 |
|---|---|
| run_id | 唯一运行编号 |
| method | 方法及版本 |
| source_state | commit；工作区是否 dirty |
| environment | 环境名、Python、PyTorch、CUDA 及关键几何依赖 |
| dataset | 数据集、split 和固定样本 ID 文件 |
| input_adapter | mesh → point cloud／voxel 等转换及参数 |
| checkpoint | checkpoint 名称或相对路径 |
| command_config | 命令、配置文件和关键覆盖参数 |
| output_path | 原始结果位置和仓库内可访问的测试目录 |
| metrics | 汇总指标及有效样本数 |
| failures | 失败数量、阶段和原因 |
| runtime | 硬件、总时间及峰值内存口径 |
| verified_at | 实际运行日期；未运行不得填写 |

## 7. 其余部署计划

后续外部基线按实验优先级推进 CAPRI-Net、Point2CAD、NVDNet、CSG-Stump 和 ExtrudeNet。

## 8. 2026-12-13 交接核对

在 `tiger10.ios.ac.cn` 检查了 Git 工作区、Notebook 保存开关、已登记环境目录、质量和计时报告以及归档链接。Ours 的 33 条现用报告及 5 条新发布指标均可追溯。D²CSG 的 32 条现用原生记录、31 条现用占据场记录及两组 32 条历史重导出记录都能打开逐件报告和模型链接。准备快照的源码摘要与清单一致，31 个新训练检查点路径均指向数据盘。D²CSG 用于运行的隔离准备目录在同级项目，几何同时分布在同级项目和数据盘。[D²CSG 归档](d2csg/README.md)

当前主机缺少 `/pub/data/ruancz/CADFit` 和其 `.venv`。ABC 清单登记的 1000 个源 OBJ 路径本机均不可读，用户提供的小写目录 `/pub/data/ruancz/abc/obj` 也缺失。`example_data/selected/` 有 3 个与清单散列相符的源文件。仓库内保留 CADFit Notebook 表、ABC Ours／Point2Cyl 冻结评分和 6 个 Ours 复评候选。100 件 Ours／CADFit 对照已按用户要求停止于路径核对。部署表中 SECAD-Net、Point2Cyl、NeurCADRecon 的历史 `test/` 原件链接及其定向诊断目录在本机不可读，统计沿用已存汇总。[未启动的对照](baseline.md#215-abc-100-件-ourscadfit-对照状态)

12 月 13 日交接为静态核对。部署冒烟、模型训练、评分、渲染、几何回读和单元测试均引用原阶段记录。

## 9. 2026-12-14 交接核对

- **本机与代码**。在 `tiger10.ios.ac.cn` 核对，文档编辑前主仓库 HEAD 为 `ea041e1`，工作区干净。两本 Notebook 保存内核为 py39／Python 3.9.23。两本均需选定完整样本名。Seg 默认选择 ABC，复制、写出、覆盖开关均开启。CSG 默认读取质量优先分割，草图模式为 `quality`，导出开关关闭。检查了 py39 与 `install` 环境的解释器路径。[Notebook 配置](../PROJECT_CONTEXT.md#当前入口与本机配置)
- **仓库内正式结果**。核对两个 Ours CSV 的 66 条 `report_path`、模式、评分协议和模型文件，确认 33 个 ID 完全相同，`00023582` 的 OBJ、SCAD 和 IR 摘要与逐件报告一致。水密和评分来自实验阶段的回读记录。草图配对日志在本机 `.pytest_cache/sketch_preference_20261214/`，单件重导出日志、对照和诊断 STEP 在 `.pytest_cache/obj_00023582/`。跨设备以仓库中的正式产物和逐件报告为入口。[Ours 配对及重导出](baseline.md#质量优先和简洁优先的草图配对)
- **本机归档**。D²CSG 原生现用 32 条、占据场现用 31 条和两组历史 32 条均可定位逐件报告和链接，`../csg/D2CSG/notebook_20261213/prepared/code` 的 11 份源码摘要与清单一致。从头训练的首轮与续跑目录分别是 `/pub/data/ruancz/D2CSG/notebook_20261213/fresh_train_31` 和同级的 `fresh_train_resume`。[批次与计时](d2csg/README.md)
- **不可读的历史原件**。`../csg/CADFit` 指向本机缺失的 `/pub/data/ruancz/CADFit`。历史 Ours 32 件和跨组件完整报表登记在 `/pub/data/ruancz/Ours/`，该目录本机缺失。SECAD-Net、Point2Cyl 和 NeurCADRecon 的历史 `test/` 链接目标也不可读。仓库内冻结汇总继续作为历史引用入口。[结果索引](notebook_baseline_results.json)
- **ABC 任务状态**。清单中的 1,000 个源 OBJ 登记路径本机均不可读，小写数据目录 `/pub/data/ruancz/abc/obj` 也缺失。仓库 `example_data/selected/` 中有 3 件与清单源散列一致。6 件 Ours 复评候选的 CADFit 配对分数留空，100 件对照保持停止于路径核对。[固定清单](abc0000_reconstruction/manifest.json) · [停止记录](baseline.md#215-abc-100-件-ourscadfit-对照状态)

本节只记录静态核对。本轮复用了原阶段的实验、评分、渲染、回读和测试记录。
