# Baseline 部署与结果登记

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

## 2. 本机项目清单

核对日期为 2026-12-10。本节逐方法保留各自已归档的运行结果。

| 项目 | 本机路径 | 源码／Git | 数据或结果 | 验证记录 | 当前状态 |
|---|---|---|---|---|---|
| D²CSG | `../csg/D2CSG` | 独立 Git 仓库，有本地改动 | 处理数据、quick-test 与 CSG 原始产物 | 既有结果中没有与 Notebook 32 件匹配的样本 | 尚无 Notebook 结果 |
| CAPRI-Net | `../csg/CAPRI-Net` | 未发现 | 未发现 | 未运行 | 未开始 |
| SECAD-Net | `/pub/data/ruancz/secad-net` | `29a9d4e`，官方预训练权重 | [测试结果](secad-net/test) | Notebook 32/32 输出 OBJ，0 件水密 | 预训练直推已验证，开放网格不进入实体评分 |
| Point2Cyl | `../csg/point2cyl` | `6a6b67e`，有 PyTorch 特征分解兼容修改 | [测试结果](point2cyl/test)，[ABC 固定域评测](abc0000_reconstruction/fixed.json) | Notebook 32/32 输出 OBJ，32 件水密，体积 IoU 中位数 0.496 | 本地 Point2Cyl + IGR 并集适配与诊断已归档 |
| CAD-Recode | `/pub/data/ruancz/cad-recode` | `03e3262`，官方 v1.5 权重 | [逐案例结果](cad-recode/results.csv) | Notebook 31/32 导出 OBJ 与 STEP，26 件 OBJ 水密 | 点云推理已验证，`00023576` 的圆弧构造失败 |
| cadrille | `/pub/data/ruancz/cadrille` | `d72acc6`，官方 RL 权重 | [逐案例结果](cadrille/results.csv) | Notebook 32/32 导出 OBJ 与 STEP，32 件 OBJ 水密 | 点云推理已验证 |
| CADFit | `/pub/data/ruancz/CADFit`，`../csg/CADFit` 为兼容链接 | `e225bbca0a27edab55794996eaaad777feb0a739`，Python 3.10.12 的 `.venv` 随项目迁移 | [批量原件](cadfit/full_20261207)，[先导原件](cadfit/test)，[逐案例结果](cadfit/notebook_results.csv) | 非学习配置运行 Notebook，28/32 完成，26 件网格水密，4 件超时 | 迁移后的依赖和实验入口已验证，ABC 试跑已中止 |
| Point2CAD | `../csg/point2cad` | 未发现 | 未发现 | 未运行 | 未开始 |
| Split-and-Fit / NVDNet | `../csg/NVDNet` | 未发现 | 未发现 | 未运行 | 未开始 |
| NeurCADRecon | `/pub/data/ruancz/NeurCADRecon` | `794a102`，逐件拟合 | [旧批跑](neurcadrecon/test)，[几何复核](neurcadrecon/geometry_recheck.json) | 600 步试跑导出 32 件，31 件水密。复核有 10 件 IoU 低于 0.75 | 短预算结果仅供排查 |
| CSG-Stump | `../csg/CSGStumpNet` | 未发现 | 未发现 | 未运行 | 未开始 |
| ExtrudeNet | `../csg/ExtrudeNet` | 未发现 | 未发现 | 未运行 | 未开始 |

FR-CSG 与 CAD-SIGNet 当前不列入部署表：本次检索未确认官方可运行代码。DeepCAD 作为数据集和序列表示基础，不作为统一点云／网格输入的独立重建部署项目。

Notebook 的统一输入清单见 [manifest.json](point2cyl/test/manifest.json)，部署版本、检查点和运行参数见 [结果索引](notebook_baseline_results.json)。CAD-Recode 和 cadrille 共用 PyTorch 2.5.1+cu121 环境，在 V100 上使用 FP16 与 SDPA。Point2Cyl 使用项目内 `.venv`，复用本机 `d2csg` 的 Python 3.7 和 PyTorch 1.13.1+cu117，Chamfer CUDA 扩展安装在该 `.venv` 中。表中其他方法沿用已归档的运行记录。

CADFit 在 2026-12-10 从旧同级目录完整迁移。迁移阶段对比了原件和副本的文件内容及链接，核验了 HEAD、Git 状态、Python 3.10.12、`cadquery`、`OCP`、`trimesh` 与本地 CADFit 模块导入。`cadfit/full_20261207` 实际指向 `/pub/data/ruancz/CADFit/bench_20261207`，`cadfit/test` 指向 `/pub/data/ruancz/CADFit/test_00025183`。先导配置中保留原命令路径以记录运行历史。[先导配置](cadfit/deployment.json) · [批量汇总](cadfit/notebook_summary.json) · [协议与计时口径](baseline.md#211-cadfit-几何基线)

## 3. NeurCADRecon 几何复核

旧批跑每件使用 600 步、每步 2,048 个表面点，官方默认分别为 10,000 步和 20,000 点。旧记录中的 32/32 表示 OBJ 导出完成。几何复核使用参考包围盒两侧各扩展 25% 的固定域，每轴 48 格，参考占据为空时加密到 96 格。31 件水密网格有体积 IoU，范围为 0.222–0.995，中位数为 0.940，其中 10 件低于 0.75。逐件结果见 [geometry_recheck.json](neurcadrecon/geometry_recheck.json)。

| 复核项目 | 样本 | 结果 |
|---|---|---|
| 等值面提取域 | `00024036` | 旧网格的 188 条开放边均位于采样框的 Y 正侧。沿穿过零等值面的边界扩展采样域并保留原步长，600 步复跑得到水密网格，IoU 为 0.490。 |
| 600 步与 3,600 步对照 | `00023435` | IoU 由 0.915 降至 0.902。 |
| 600 步与 3,600 步对照 | `00024082` | IoU 由 0.957 升至 0.990。 |
| 600 步与 3,600 步对照 | `00025611` | IoU 由 0.222 升至 0.286，缺失体素仍占参考体素约 71.1%，连通分量由 1 个增加至 10 个。 |

采样域扩展修复了已复现的截断问题。延长拟合的收益因样本而异，短预算结果登记为诊断数据，正式对比需要按确定的拟合协议复核全量。复跑文件分别位于 [采样域对照](neurcadrecon/test_clip_recheck) 和 [拟合预算对照](neurcadrecon/test_budget_recheck)。

## 4. Point2Cyl 几何诊断

Notebook 归档采用 Fusion Gallery 主干、独立预训练 IGR、8,192 个表面点、192 格草图与 128 格三维网格。官方可视化默认载入同一检查点中的草图网络，也支持独立 IGR。轴拟合已与官方辅助实现对照。旧网格在参考包围盒每侧扩展 25% 的域内评分，使用每轴 48 个体素中心，参考占据为空时改为 96。共 32 件有网格 IoU，均值 0.475，中位数 0.496，16 件低于 0.5。

| 对照 | 观测 |
|---|---|
| 4 件固定采样，替换主干及草图权重组合 | 配套 Fusion 权重的隐式占据 IoU 下降 4/4。配套 DeepCAD 权重提升 1/4。比较固定本地并集规则。 |
| `00023435` 固定草图及拉伸参数，三维网格 128 → 256 | 网格 IoU 为 0.172374 → 0.172468。 |
| 相同 Fusion 主干，8 件 Fusion Gallery 与 4 件 ABC | 逐件平均无向法向角误差的中位数分别为 7.39° 和 10.16°。两组沿用各自点采样方式。 |

本地适配器只支持并集。参考模型的减法孔洞可能被填平，`00025063` 的轴向射线复核观察到这一现象。域差异和输出规则均影响结果，现有小样本对照无法确定边界模糊的单一原因。论文报告应注明使用本地并集适配版本。逐件分数与对照网格见 [geometry_diagnosis.json](point2cyl/geometry_diagnosis.json) 和 [诊断产物](point2cyl/diagnosis)。官方权重与可视化流程见 [项目源码](https://github.com/mikacuy/point2cyl/blob/main/visualizer.py)。

## 5. Ours 的 Notebook 结果

32 件均有 `csg.json`、`csg.scad`、`csg.obj` 和 `reconstruction.obj`，30 件有 STEP。27 件复用自动切割归档，5 件补跑。补跑中 `00140923` 关闭终末边界优化并使用参数切割，`00140967` 使用参数切割，两件均关闭精确回退。补跑 IR 使用归一化坐标，`normalization.json` 记录逆变换，SCAD 与网格均对应原模型坐标。

| 文件 | 来源与验证 |
|---|---|
| `csg.obj` | OpenSCAD 2021.01 渲染 `csg.scad` 为 STL 后转 OBJ。32/32 可读取，29 件水密。开放网格为 `00140400`、`00140750`、`00141097`。 |
| `reconstruction.obj` | 30 件由通过 IR 占据一致性检查的 B-rep 三角化并输出 STEP。`00025183` 和 `00024961` 由占据场三角化。合计 32 件、22 件水密。 |

以上为 2026-11-30 的 32 件历史批次，实际归档位于 `/pub/data/ruancz/Ours/notebook_20261130/test`，逐件 `manifest.json` 在其父目录。由 [Notebook 基线索引](notebook_baseline_results.json) 的 `methods.ours` 定位数据盘；仓库内已无 `experiments/ours/`，历史 32 件不是当前 GT 测试目录。

当前 [our_auto/test](our_auto/test) 的正式自动产物覆盖冻结 32 件和 `00003194`。每件有 `seg.{ply,seg,npz}`、`normalization.json`、`csg.json`、`csg.scad`、`reconstruction.obj` 和 `report.json`，32 件另有 `reconstruction.step`。请按报告的 `mesh_backend` 查看 OBJ 来源。30 件采用 B-rep 三角化，3 件采用 224 格占据场。保留的 `notebook_20261130.*` 和定向修正产物按各自的文件名及报告溯源。[精简汇总](our_auto/ours_notebook_quality_report.csv) · [正式实验协议](baseline.md#210-跨组件-patch-的全新配对回归)

历史 40 组自动／人工和 20 对自动／GT 的分母、标签来源及 SCAD 导出方式保存在各自冻结表中。当前 `our_auto/test` 已发布后续纯自动结果。[自动／人工](our_manual_vs_auto/summary.json) · [自动／GT](our_auto_vs_gt/summary.json)

2026-12-10 文档核对读取了上述配置、归档、逐件报告与链接目标。未重新部署或执行推理、渲染、导出、评分及测试。CADFit 环境的冒烟检查属于迁移阶段。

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

后续仍需对齐 D²CSG 的样本与结果索引，并按实验优先级推进 CAPRI-Net、Point2CAD、NVDNet、CSG-Stump 和 ExtrudeNet。
