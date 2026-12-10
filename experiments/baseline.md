# Baseline 与实验清单

本文统一管理分割、CSG／程序重建及消融实验。所有方法必须采用相同的输入、尺度归一化、表面采样、占据网格和计时口径；不适用的指标记为 `N/A`，不得记为 0。

> 进度约定：`0%` 表示尚未开始部署；已有本地工作区但本轮未运行的项目记为“已有／未核实”，不能按历史文件推断完成比例。部署完成不等于实验完成。

### 工作区与结果归档约定

- 第三方项目默认部署在同级 `../csg/<project>/`。CADFit、SECAD-Net、CAD-Recode、cadrille 与 NeurCADRecon 的实际目录在 `/pub/data/ruancz`，各项目保留独立 Git 仓库。`../csg/CADFit` 为兼容链接。
- checkpoint、数据集缓存与逐样本原件保留在独立工作区或数据盘。Notebook 逐件结果通过 `experiments/<method>/test/` 访问。
- `experiments/deployment_status.md` 记录部署状态、输入适配、环境、数据、结果位置及本轮验证情况；本文件保留实验设计、需求指标和数学定义。
- 可复现实验的样本 ID、配置索引及汇总表放在 `experiments/`。统计必须记录项目 commit、工作区是否有差异、数据集 split、输入转换、checkpoint、命令／配置、失败数和原始结果相对路径。
- Ours 逐件产物放在 `our_auto/test/<model_id>/`，单方法汇总放在 `our_auto/`，配对和跨方法对照放在 `compare/`。配额限制时登记数据盘实址。
- 外部项目已有修改或结果时只登记，不覆盖、清理或据此声称本轮验证通过。

## 1. 实验分类与评价指标

### 1.1 分割结果对比

**参评方法**：PartField、SAMesh、Part2Surf（待核实）、SEG-MAT、SAMPart3D（待核实）、Ours。

| 编号 | 指标类别 | 具体指标 | 目标 |
|---|---|---|---|
| S1 | 边界质量 | Boundary Precision / Recall / F1 | 越高越好 |
| S2 | 区域质量 | 匹配区域 mIoU | 越高越好 |
| S3 | 分割错误 | 过分割率、欠分割率 | 越低越好 |
| S4 | 实例纯度 | 跨实例混合面积率 | 越低越好 |
| S5 | 特征证据 | 特征关系 P/R/F1、壁—底关系保持率 | 越高越好 |
| S6 | 拟合覆盖 | 未拟合面积率 | 越低越好 |
| S7 | 结构规模 | 区域数、patch 数、碎片数 | 描述复杂度，结合质量判断 |
| S8 | 完成与效率 | 完成率、运行时间、人工操作量 | 完成率越高，其余越低越好 |

### 1.2 固定 CSG 后端的分割对比

固定候选词汇、拟合规则、布尔角色判断、搜索预算及评价采样，只替换分割前端。

| 编号 | 指标类别 | 具体指标 |
|---|---|---|
| B1 | 候选质量 | 实体召回率、候选数量、patch 面积覆盖率 |
| B2 | 最终几何 | 多分辨率 IoU、缺失／额外材料率、双向表面距离、法向一致性 |
| B3 | 边界与特征 | 面积加权边界正确率、孔口连通率、孔底位置误差、薄特征保持率 |
| B4 | 有效性 | 可执行率、非空率、闭合率、有效实体率 |
| B5 | 程序规模 | 叶节点数、布尔操作数、树深 |
| B6 | 效率与失败 | 分阶段／总时间、峰值内存、失败率及失败阶段 |

### 1.3 CSG、草图／拉伸程序及几何重建对比

- **CSG**：D2CSG、CAPRI-Net、CSG-Stump；FR-CSG 仅作相关工作引用，当前未确认官方可运行代码。
- **草图／拉伸／程序**：CAD-Recode、SECAD-Net、cadrille、Point2Cyl、ExtrudeNet；CAD-SIGNet 当前未确认官方代码，DeepCAD 作为数据集与序列表示基础，不进入统一输入主表。
- **几何参照**：Point2CAD、Split-and-Fit、NeurCADRecon。

| 编号 | 指标类别 | 具体指标 | 适用范围 |
|---|---|---|---|
| C1 | 体几何 | 多分辨率 IoU、缺失／额外材料率 | 闭合几何输出 |
| C2 | 表面几何 | 双向表面距离均值／95 分位、法向一致性 | 表面输出 |
| C3 | 局部结构 | 边界正确率、孔口连通率、孔底误差、薄特征保持率 | 含对应特征的样本 |
| C4 | 输出有效性 | 可执行率、非空率、闭合率、有效实体率 | 按输出类型选择 |
| C5 | 表达规模 | 叶节点数、操作数、树深 | 显式程序／CSG |
| C6 | 计算效率 | 分阶段／总时间、峰值内存 | 全部方法 |
| C7 | 鲁棒性 | 分辨率、噪声、薄特征、圆角、轮廓中断下的质量下降与失败率 | 全部方法 |

原始输入不同的方法必须记录“统一观测输入 → 方法输入”的转换路径；无法公平转换时单列结果，不参与主表排序。

### 1.4 消融实验

| 编号 | 消融项目 | 对照变量 | 主要指标 |
|---|---|---|---|
| A1 | 切割后端：精细求交与隐式场 | 仅替换切割实现 | 成功率、区域／patch 数、面数变化率、面积误差、切口偏差、源面归属一致率、回退率、时间 |
| A2 | 终末残片处理 | 开关或替换归属规则 | 残片数／面积率、重归属面数／面积率、patch 数、误合并率、区域／引导保持率、下游误差 |
| A3 | 孔保护 | 开关孔关系约束 | 孔关系 P/R/F1、壁—底保持率、错误切割率、孔口连通率、孔底误差、IoU、边界正确率 |
| A4 | 开放引导补全 | 开关或替换补全策略 | 路径成功率、有效分离率、未解决引导率、错误切割率、人工量、下游质量、时间 |
| A5 | 终末 VSA 重拟合与边界优化 | 分别关闭两个模块 | 未拟合面积率、拟合误差、patch 数、过／欠分割率、Boundary F1、下游质量、时间 |
| A6 | 阈值与预算 | 单变量扫描 | 分割质量、失败率、特征保持、下游几何、分阶段时间 |
| A7 | 布尔角色判断 | 替换或移除模块 | IoU、边界正确率、孔特征保持率、角色准确率／覆盖率、程序规模 |
| A8 | 搜索宽度与实体预算 | 扫描 beam width／实体上限 | 几何质量、有效率、覆盖率、选中实体数、扩展状态数、搜索时间 |
| A9 | 特征关系与来源信息 | 分别移除两类信息 | 候选召回率、范围误差、归属冲突率、最终几何、特征保持率 |
| A10 | 候选面域细分 | 开关或替换策略 | 覆盖／重叠面积误差、混合面积率、正确候选保留率、归属歧义率、布尔可见率、最终几何、时间 |
| A11 | 小规模穷举参照 | 相同候选集与目标函数 | 可表示样例找回率、最优性差距、失败类型、扩展状态数、时间 |

## 2. 项目、需求指标与当前进度

### 2.1 分割方法

| 项目 | 部署与输出要求 | 需求指标 | 进度 |
|---|---|---|---:|
| PartField | 跑通官方推理；输出逐面／逐点区域标签及时间 | S1–S8；固定后端时增加 B1–B6 | 0% |
| SAMesh | 跑通官方推理；输出网格分割标签及时间 | S1–S8；固定后端时增加 B1–B6 | 0% |
| Part2Surf（待核实） | 核实名称、论文和代码；统一输出区域标签 | S1–S8；固定后端时增加 B1–B6 | 0% |
| SEG-MAT | 跑通官方推理；输出区域标签及时间 | S1–S8；固定后端时增加 B1–B6 | 0% |
| SAMPart3D（待核实） | 核实代码和输入适配；输出区域／实例标签 | S1–S8；固定后端时增加 B1–B6 | 0% |

`Ours` 为本仓库被测方法，不计入外部部署进度；实验时同样报告 S1–S8 和 B1–B6。

### 2.2 CSG 与程序重建方法

| 项目 | 类型 | 部署与输出要求 | 需求指标 | 进度 |
|---|---|---|---|---:|
| Ours | 自动分割 → CSG | OBJ 输入，归档分割、CSG IR、SCAD、B-rep 或占据场 OBJ 与可验证 STEP | C1–C7 | 新跑冻结 32 件和当前示例共 33 件，33 个水密 OBJ，32 件 STEP |
| CADFit | 几何草图／拉伸及 CSG | 原始 OBJ 转 STL，输出程序、OBJ 和 STEP | C1–C7 | Notebook 28/32 完成，26 件 OBJ 水密，4 件超时 |
| D2CSG | CSG | 先核实现有工作区，再导出可执行 CSG 树与实体 | C1–C7 | 已有／未核实 |
| CAPRI-Net | CSG | 导出 primitive、布尔关系与实体 | C1–C7 | 0% |
| CSG-Stump | CSG | 导出可执行程序与实体 | C1–C7 | 0% |
| FR-CSG | CSG | 未确认官方可运行代码；仅作相关工作引用 | N/A | N/A |
| CAD-Recode | CAD 程序 | 点云输入，导出 CadQuery、OBJ、STEP | C1–C7 | Notebook 31/32 导出，26 件 OBJ 水密 |
| SECAD-Net | 草图／拉伸 | 输入体素，导出隐式场网格与基元参数 | C1–C7 | 预训练直推 32/32 导出，全部为开放网格 |
| cadrille | CAD 程序 | 点云输入，导出 CadQuery、OBJ、STEP | C1–C7 | Notebook 32/32 导出且 OBJ 水密 |
| CAD-SIGNet | CAD 程序 | 名称已确认，但未确认官方可运行代码；暂不部署 | N/A | N/A |
| Point2Cyl | primitive 程序 | 导出草图场、拉伸参数与组合网格 | C1–C7 | Notebook 32/32 导出且 OBJ 水密，网格 IoU 中位数 0.496 |
| ExtrudeNet | 草图／拉伸 | 导出草图、拉伸参数与实体 | C1–C7 | 0% |
| DeepCAD | CAD 序列／数据集 | 用作数据集、序列表示基础或 sequence oracle，不作为统一输入重建方法 | N/A | N/A |

### 2.3 几何参照方法

| 项目 | 部署与输出要求 | 需求指标 | 进度 |
|---|---|---|---:|
| Point2CAD | 导出曲面／B-Rep 或可评价实体 | C1–C4、C6–C7；C5 为 N/A | 0% |
| Split-and-Fit | 导出分割曲面与组合几何 | C1–C4、C6–C7；C5 为 N/A | 0% |
| NeurCADRecon | 点云逐件拟合并导出零等值面 | C1–C4、C6–C7；C5 为 N/A | 32 件短预算试跑已审计，仅用于诊断 |

### 2.4 Notebook 32 件回归集

共同输入为 `mesh_segmentation.ipynb` 的 32 个模型，已冻结在 [输入清单](point2cyl/test/manifest.json)。导出完成率、网格水密率和几何精度独立记录。历史 Ours 的 `csg.obj` 是 SCAD 渲染产物，`reconstruction.obj` 来自 B-rep 或占据场；归档含两件定向恢复配置。当前纯自动 Ours 重跑见 2.10，CADFit 见 2.11。各批评分使用对应的逐件网格和清单。[历史基线索引](notebook_baseline_results.json) · [部署记录](deployment_status.md)

NeurCADRecon 的 600 步批跑用于排查。旧结果有 31 件水密，体积 IoU 中位数为 0.940，10 件低于 0.75。采样域修复和 3,600 步定向对照见 [几何复核](deployment_status.md#3-neurcadrecon-几何复核)，内容包含仍未解决的几何缺失。

### 2.5 ABC chunk 0000 自动重建实验

ABC v00 chunk `0000` 中固定抽取 1,000 个有限、正体积、水密、单连通且不超过 20,000 面的网格，覆盖 541 个源文档。Ours 使用无交互自动分割与 CSG 重建，单件运行预算 120 秒。Point2Cyl 使用本地 Fusion Gallery 主干、独立 IGR 与并集适配。固定域复评分对相同重建产物应用同一参考包围盒，两侧各扩展对应轴长的 25%。每轴先用 48 格，参考占据为空时加密到 96 格。Ours 在 CSG IR 上查询占据，Point2Cyl 在水密网格上查询占据。

| 指标 | Ours | Point2Cyl |
|---|---:|---:|
| 完成重建（共 1,000 件） | 764，另有 224 超时、12 失败 | 995，另有 5 失败 |
| 有效占据评分件数 | 763 | 972 |
| 配对有效的 746 件平均体积 IoU | 0.762 | 0.442 |
| 999 件已进入评分的样本，重建或评分无效记零的平均体积 IoU | 0.582 | 0.397 |

配对平均 IoU 差值为 0.320，按源文档聚类自举的 95% 置信区间为 [0.294, 0.344]。还有 1 件共用评分失败，未进入 999 件分母。固定域指标仅覆盖评分域内的占据，远离参考包围盒的误加体积需独立排查。论文初稿采用 [固定域汇总](abc0000_reconstruction/fixed.json) 和 [逐件 CSV](abc0000_reconstruction/fixed.csv)。样本与版本见 [输入清单](abc0000_reconstruction/manifest.json) 和 [运行记录](abc0000_reconstruction/run_metadata.json)。

历史批跑中，Ours 超时堆栈最常落在 patch 拟合与合并（93 件）、自动切割（49 件）、终末 VSA（39 件）。另有 41 件有效 IoU 低于 0.1，局部缺失与误加体素包围盒已保存。当时定向复跑恢复了 6 件闭环切割异常和 2 件源面遗漏，4 件空 CSG 仍失败。12 月 6 日的 Ours 单方法重跑单列于第 2.9 节。[历史错误与复跑](abc0000_reconstruction/failure_analysis.json)

原始批跑与固定域复评分的逐件原件存于同级 `../csg/abc0000_pair_20261130/`。协议、运行预算和版本分别以输入清单、运行记录中的源码摘要及结果表为准。固定域评分复用原重建产物，定向复跑的 20 件单独统计。

### 2.6 Success 自动与人工切割配对实验

2026-11-29 固定 Notebook 的 27 个 `success` OBJ。全部无交互自动切割，其中 13 个按原数字注释回放人工选择，14 个空标注只归档自动结果。两种路线共用 GraphCut、特殊分派、精确 `mesh` 后端、83° / 0.95 / 0.97 阈值、VSA 50/50、残片比例 0.03 与分割随机种子 13。CSG 从逐面彩色 PLY 读取分区，合并重合顶点，`min_patch_faces=1`，启用 torus，共用候选生成、布尔分类与搜索。

评分目标为原 OBJ。同一模型的自动与人工共享由参考和两种预测包围盒定义的网格，外扩原模型最大轴长的 1%，按最大轴使用 48、96 两档分辨率。报告中的正式结果使用射线占据，体素填充初算值保存在各自的 `voxel_fallback`。法向两侧检查在原 OBJ 上以面积加权采样 4,096 个面，每侧偏移为包围盒对角线的 0.001，固定采样随机种子 42。该协议和 ABC 千件的固定域协议分别使用。

40 组均生成分割和 CSG IR／SCAD，并完成两档 IoU 与法向两侧检查。13 对的基元数、两档 IoU 与边界正确率均一致。`00140750` 的切割归属有差别，两种 IR 均使用 4 个基元，两档 IoU 均为 1。以两档 IoU 与边界正确率均 ≥0.98 为门槛，自动组 14/27，配对的两种模式各 5/13；自动组 IoU@96 中位数为 0.9960。`00025633`（0.0011）和 `00025183`（0.2197）在两种模式中均有明显几何误差。此批未做 STEP 或 SCAD 实际渲染。

归档入口：[输入参数](our_manual_vs_auto/manifest.json) · [逐件结果](our_manual_vs_auto/results.csv) · [配对对照](our_manual_vs_auto/auto_vs_manual.csv) · [汇总](our_manual_vs_auto/summary.json)。分割产物按数字前缀放在 `our_manual/test/<model_id>/`（13 件）与 `our_auto/test/<model_id>/`（27 件，部分后来更新），均含 `seg.seg`、`seg.ply`、`seg.npz`。配对表描述历史批次，不由当前 `our_auto/test/` 重新计算。Notebook 32 件归档复用了当时的 27 组自动结果，另行记录补跑、归一化和渲染来源。

### 2.7 Success 自动与 GT 输入对照

范围为 `csg_process.ipynb` 的 20 个 `# success` 模型，与 2.6 的 27/13 组不同。自动分割用精确 `mesh` 切割、种子 13、83° / 0.95 / 0.97、VSA 50/50、残片比例 0.03。CSG 两路都精确焊接同坐标顶点，`min_patch_faces=1`、启用 torus、种子 13。两路 IR 按同一个参考包围盒外扩 1% 的域，以 48/96 两档体积 IoU 对原模型及相互对比；在原表面采样 4,096 点（种子 42，法向双侧偏移为包围盒对角线的 0.001），另用 64 分辨率扩大域检查多余占据。目标射线评分异常时保留回退来源。筛选结果时保留未回归的旧结果；诊断时的局部修复触发量为 IoU 损失 0.02、边界正确率损失 0.04 或额外体积比 0.01，不是默认分割器判据。

20 对最终 IR 的相互 IoU@96 均为 1；对原模型的两组 IoU@96 中位数均约 0.99973。`00140553` 的目标后端记录为 `voxel: ValueError`（射线失败后回退），两组对原模型的 IoU@96 均约 0.86585；配对一致不代表与目标完全一致。`00025611`、`00140553`、`00140982` 的最终 auto 归档含 GT 指导的局部重新归属；`00141097` 沿用既有 GT 辅助自动标签。另有 `00024448`、`00024792`、`00025183` 的定向分区脚本与保留的已核查标签，故不能把整个归档称为全自动端到端结果。逐件选择及来源见 [汇总](our_auto_vs_gt/summary.json) 和 [结果表](our_auto_vs_gt/results.csv)。

该批冻结时，auto 和 GT 各归档 20 套 IR、SCAD、报告及 SCAD 渲染的 OBJ，auto 另有 7 件仅分割。`our_auto/test/<model_id>/` 现已发布后续纯自动重跑的产物。历史对照以本节冻结表中的输入来源和指标为准。`our_manual/test/` 属于独立分割归档。

### 2.8 ABC iteration_01：旧 IR 审计与拉伸假设

只看 Ours：复用 2.5 的 1,000 件输入和旧 CSG IR，不重跑分割，不加入 Point2Cyl 或 GT 分割。按固定参考盒评分；表面 IoU 指同一占据网格中具有至少一个空面邻居的边界体素 IoU，不是连续表面或 Chamfer 指标。低 IoU 仅用于选择待试样本。截面提案要求粗网格的体积、表面 IoU 均严格提高，分辨率加倍后两项均不退化，且参考表面的法向双侧探针不退化。[实验代码](abc0000_reconstruction/refine.py)

[审计](abc0000_reconstruction/iteration_01/audit.json) 共 1,000 行：763 件可评分，保留旧超时 224 件、失败 12 件，另有 1 件因参考占据在 48/96 均为空而无法评分。仅 81 件写入 `iteration_01/proposals/<完整模型名>/csg.json`，其中 1 件被标记为几何认证的双端盖拉伸；其余为通过评分门禁的近似候选。只在这 81 件上，粗网格平均体积 IoU 从 0.265 升至 0.813，边界体素 IoU 从 0.237 升至 0.766，不是 1,000 件的总体成绩。20 个 Success 对照保持原 CSG，均未接受提案；另有定向环面恢复，以及 5 个选例的水密渲染记录。[对照](abc0000_reconstruction/iteration_01/controls.json) · [渲染](abc0000_reconstruction/iteration_01/render.json)。`verified/` 仅保存两个选例的 IR 和 SCAD；未覆盖旧归档，亦不代表提案全量渲染或新版端到端验收。

当时观察到混合支撑丢失候选边界、布尔树缺主体、大尺度刀具引入误加或误减，以及薄体漏采。后续定向定位和修复见第 2.9 节。[历史逐件记录](abc0000_reconstruction/failure_analysis.json)

### 2.9 2026-12-06 ABC 千件重跑与后续定向验证

**协议与入口。** 沿用第 2.5 节的固定 [1,000 件清单](abc0000_reconstruction/manifest.json)，覆盖 541 个源文档，首轮只重跑 Ours。输入 OBJ 焊接重合顶点后以包围盒中心为原点、对角线为尺度。按种子 13 执行自动 Seg→CSG，预分割角度 83°，粗拟合与终末阈值为 0.95／0.97，VSA 上限 50 个代理和 50 轮，残片比例 0.03，沿面切割后端为 `mesh`。主流程单件墙钟预算 120 秒。`benchmark.py` 的 `ours_profile` 是针对已有失败报告的独立源轮廓复试，按自己的单件预算运行。

**固定域评分。** 参考域为归一化源网格的 AABB，每轴两侧各外扩该轴长度的 25%。每轴先用 48 格，参考占据为空时使用 96 格。参考网格用射线占据，预测用 CSG IR 的包含查询。额外体积比例以参考占据为分母。边界正确率在参考网格上用种子 42 面积加权采样 1,024 点，两侧各偏移 0.005 倍包围盒对角线，只统计能验证一内一外的采样对。1 件参考网格在两档固定网格上均无占据，计零均值的分母为其余 999 件。

| 指标 | 首轮全量端到端 | 合并复用与复试 |
|---|---:|---:|
| 重建完成／超时／失败 | 873／122／5 | 884／112／4 |
| 可评分输出／网格上非空 | 872／870 | 883／883 |
| IoU 与边界正确率均 ≥ 0.95 | 394 | 512 |
| 平均 IoU（失败、超时等无结果记零） | 0.6400 | 0.7328 |
| 平均边界正确率（无结果记零） | 0.7012 | 0.7763 |

合并结果保留首轮可用结果。309 棵旧 IR 采用经复核的替代树，体积 IoU 均未下降，`00004950` 的边界正确率下降约 1.86 个百分点。24 件定向端到端复跑新增 3 件完成，127 件独立轮廓复试恢复 8 件。两件退化圆锥的 IoU 从零升至约 0.506。首轮用 48 个 worker，24 件复跑用 28 个。源码快照以 `64cc88c` 为基底并包含当时工作区改动。初版与验证版以源码散列区分。[汇总](abc0000_reconstruction/ours_20261206/summary.json) · [千件表](abc0000_reconstruction/ours_20261206/cases.csv) · [源码散列](abc0000_reconstruction/ours_20261206/source_hashes.json)

**超时与 GT 定向复核。** 对上述 112 件超时归类为曲面拟合 43 件、CSG 28 件、切割 16 件、边界优化或支撑重拟合 12 件、原先未定位 13 件。对 135 件 IoU < 0.5 的分割按源面面积与 ABC GT 标签对照，51 件混合、22 件主要为碎分、62 件整体对齐。15 件用 GT 标签进入同一 CSG 阶段做对照诊断。GT 取自本机 `ABC/seg` 与 `ABC/raw/0000/feat`，用于比对面归属和曲面类型。自动结果仍使用自动分割和源几何。切割修复使 `00009187` 在 111.6 秒完成。VSA 与边界优化修复后，`00000407` 在 107.8 秒完成且 IoU 约 0.961。`00008552` 通过原先卡住的三角剖分后在 CSG 环面拟合超时，`00006829` 仅在单独验证切割加速时完成，合并版仍超时。混合块端盖恢复使 `00003150` 的 IoU 从 0.007 升至 0.388。薄壁内外圆柱分组修复使 `00005358`、`00008914`、`00000262` 分别达到 1.000、0.891、0.818。[超时堆栈](abc0000_reconstruction/ours_20261206_followup/timeouts.csv) · [低分件 GT 对照](abc0000_reconstruction/ours_20261206_followup/low_quality_gt.csv) · [定向结果](abc0000_reconstruction/ours_20261206_followup/targeted_validation.csv)

**按可表达性筛查。** 135 件低分与 4 件失败的 GT 表面按面积筛为解析或显式扫掠组 99 件、混合自由曲面组 34 件、自由曲面占优组 6 件。该筛查只用于排序，整件的 CSG 可表达性由几何证据和验证确定。定向端到端复跑中，`00002032` 从空树恢复至 IoU 0.997，`00007836`、`00008639`、`00009724` 和 `00000172` 达 1.000，`00001990` 达 0.997，`00009555` 达 0.975。`00009555` 的边界正确率从 0.978 降至 0.966。`00001244`、`00001255` 复跑仍为空，B 样条占主导的 `00008055` 暂缓，`00008263` 仍缺少能表达主体的候选。三个成功对照 `00003194`、`00005358`、`00008510` 的 IR 逐字节一致。[筛查和复跑表](abc0000_reconstruction/ours_20261206_supported/triage.csv) · [汇总](abc0000_reconstruction/ours_20261206_supported/summary.json)

**实际验证与归档。** 实现阶段的最终分组分别记录了 48 项相关回归、随后 32 项切割回归、最后 9 项截面与验证回归通过。各组会重叠，按阶段保留。两轮后续定向结果独立归档，合并千件表保持生成当时的口径。最终源码上的千件端到端情况仍待验收，定向结果使用固定域 IR 占据评分。

| 阶段 | 运行主机上的逐件原件 |
|---|---|
| 千件首轮、快照复核、定向复跑、独立轮廓 | `/tmp/abc-ours-20261206.9SvvOB/` 中的 `baseline/`、`final_reuse/`、`released/`、`direct/` |
| 超时和 GT 审计 | `/tmp/abc-gt-cut-review.3kg2bV/` 中的 `profile/`、`gt_before/`、`gt_low_all/`、`quality_after/`、`vsa_after/`、`cut_order/` |
| 可表达性与截面恢复 | `/tmp/abc-supported-csg.E7mcc3/` 中的 `failures/`、`final/`、`layers/`、`layer_check/` |

仓库保存清单、源码摘要及 CSV／JSON 结果。运行主机的临时目录保存 CSG、快照、报告和堆栈，跨设备需要单独核对。

**本轮文档核对。** 对照当前代码、清单散列、报告、逐件表及本机归档路径更新本节。该记录对应静态核对，实验数据、状态和测试计数来自上述实现阶段。

### 2.10 跨组件 patch 的全新配对回归

批次 `20261208` 从冻结清单的 32 件源 OBJ 加 `csg_process.ipynb` 当前的 `00003194` 重新分割。基础配置为 bbox 对角线归一化、自动切割、种子 13、预分割 83°、拟合阈值 0.95／0.97、VSA 50／50、残片比例 0.03、`mesh` 后端、启用参数回退、`min_patch_faces=1` 与 torus。同一批新分割用于既有 CSG 与跨组件 CSG 配对。`00141097` 另从源 OBJ 以 70° 独立重跑，作为保留解析圆角的补充路线，逐件报告记录该配置。两路都来自本阶段新求值。实现基于 `feb7725` 加当时工作区改动，完整批次没有独立的源码提交号。

跨组件策略按连通性和沿边平面证据提出临时分片，用源网格的实测截面提出候选，并在需要时用投影轮廓限制过量占据。候选通过两组探针和共同域 IoU@96 复核才进入导出。实际 OBJ 再与新跑基线配对，用参考及两输出联合包围盒上的等距网格，最长轴 96 格。候选 OBJ 退步时发布本轮新跑的基线产物。发布后从正式文件重新计算 IoU、表面距离，检查水密与 STEP 回读。历史已修模型、GT 辅助标签和旧输出单独存档。

| 配对范围 | 样本 | IR 平均 IoU@96 | OBJ 平均 IoU@96 | OBJ 提升件数 | STEP |
|---|---:|---:|---:|---:|---:|
| 冻结 Notebook | 32 | 0.8300 → 0.9872 | 0.8274 → 0.9874 | 13 | 31 |
| `csg_process` 的 `# not consistent` | 9 | 0.6744 → 0.9734 | 0.6669 → 0.9744 | 7 | 9 |
| `# free surface/body & not consistent` | 3 | 0.4930 → 0.9604 | 0.4937 → 0.9604 | 3 | 3 |
| 含当前示例的全量 | 33 | 0.8351 → 0.9876 | 0.8327 → 0.9878 | 13 | 32 |

提升件数按 OBJ IoU 增益大于 0.0001 统计。全量新基线中 IoU ≥ 0.98 的 19 件均无下降，`00003194` 两路均为 1.0000。33 个 OBJ 水密，其中 30 个由验证过的 B-rep 三角化，3 个由 224 格占据场生成。`00024132` 的候选 IR 从 0.9446 升至 0.9994，候选 OBJ 未达配对门槛，发布基线 0.9446。`00025633` 的最终 OBJ 为 0.8571。`00023582` 的 STEP 回读未通过。6 项跨组件定向测试通过。

正式逐件产物和 `report.json` 位于 [our_auto/test](our_auto/test)，仓库有 [精简汇总](our_auto/ours_notebook_quality_report.csv)。仓库配额限制期间，完整表保存在 `/pub/data/ruancz/Ours/shared_patch_20261208_reports/ours_notebook_quality_report.csv`，配对表为同目录 `ours_shared_patches_20261208.csv`。历史 Ours／CADFit 配对仍使用 2.11 对应的冻结输出。

### 2.11 CADFit 几何基线

CADFit `e225bbca0a27edab55794996eaaad777feb0a739` 以 geometry-only 配置运行。适配器读原始 OBJ、焊接重合顶点、写原坐标 STL；上游对最长边归一化，输出 OBJ 和 STEP 后恢复原坐标，程序坐标的逆变换存入 `transform.json`。随机种子 0、最大迭代 1、关闭 sketch filter 和 fillet/chamfer，几何路线关闭学习模块。Notebook 批量参数为 5 个样本并行、每件内部 12 worker、3600 秒上限。复用独立先导 `00025183`（内部 24 worker），批量早期与 ABC 部分并行，计时按样本墙钟记录。

Notebook 32 件均有结局，28 件导出程序、OBJ 与可验证 STEP，4 件超时（`00140982`、`00141097`、`00024082`、`00025633`）。26 件水密 OBJ 的公共体素 IoU@96 均值 0.9812，中位数 0.9907。另两件 `00024448`、`00024792` 的 OBJ 不水密，体积评分留空。含先导的 28 件平均上游耗时 1167.1 秒，平均完整脚本耗时 1176.5 秒。原批次汇总的耗时统计另按新跑的 27 件给出。ABC 千件试跑按用户要求停止，现存记录为 416 件超时，未形成完整千件成绩。CADFit 原生 IoU 与公共网格 IoU 分列。

历史 Ours（2026-11-30 的 SCAD 导出 OBJ）与 CADFit 相同 28 件的对照中，Ours 分割加 CSG 平均 39.1 秒，CADFit 上游平均 1167.1 秒。24 件双方均水密，共同网格平均 IoU@96 为 0.7730／0.9798。在双方都有 STEP 的 26 件上，STEP 回读实体总数为 34／110。这两张表对应历史 Ours 的几何和计时口径。[质量与耗时](compare/notebook_ours_comparison.csv) · [实体计数](compare/notebook_ours_step_solids.csv)

CADFit 真实目录为 `/pub/data/ruancz/CADFit`，兼容入口为 `../csg/CADFit`。适配器用 `TemporaryDirectory` 隔离每件模型的固定临时文件名，获授权重跑时将 `TMPDIR` 指向家目录或数据盘允许范围内的可写目录。[适配器](notebook_baselines/cadfit.py) · [先导配置](cadfit/deployment.json) · [批量报告](cadfit/notebook_summary.json) · [逐件 CSV](cadfit/notebook_results.csv) · [批量原件](cadfit/full_20261207) · [先导原件](cadfit/test)

## 3. 指标的数学定义

### 3.1 统一符号与统计

- 真值表面为 \(M\)，面积为 \(A(M)\)；真值区域为 \(G=\{G_i\}\)，预测区域为 \(R=\{R_j\}\)。
- 真值／预测实体为 \(V_G,V_P\)，体积记作 \(|V|\)；对应表面采样为 \(X_G,X_P\)。
- \(d(x,Y)=\min_{y\in Y}\|x-y\|_2\)，\(\mathbf1[\cdot]\) 为示性函数。
- 数据集有 \(N\) 个样本。除总时间外，先逐样本计算，再报告宏平均 \(\bar x=N^{-1}\sum_nx_n\)、标准差和有效样本数。
- Precision、Recall、F1 通式：
  \[
  P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F1=\frac{2PR}{P+R}.
  \]

### 3.2 分割指标（S1–S8）

**S1 边界 P/R/F1。** 预测／真值边界采样为 \(B_P,B_G\)，容差为 \(\delta\)：
\[
P_B=\frac{\sum_{p\in B_P}\mathbf1[d(p,B_G)\le\delta]}{|B_P|},\quad
R_B=\frac{\sum_{g\in B_G}\mathbf1[d(g,B_P)\le\delta]}{|B_G|},
\quad F1_B=\frac{2P_BR_B}{P_B+R_B}.
\]

**S2 匹配区域 mIoU。** \(IoU_{ij}=A(G_i\cap R_j)/A(G_i\cup R_j)\)。求最大权一一匹配 \(\pi\)，未匹配区域计 0：
\[
mIoU_{region}=\frac{\sum_{(i,j)\in\pi}IoU_{ij}}{\max(|G|,|R|)}.
\]

**S3 过／欠分割率。** 给定显著重叠阈值 \(\tau\)：
\[
k_i=\sum_j\mathbf1[A(G_i\cap R_j)/A(G_i)\ge\tau],\quad
l_j=\sum_i\mathbf1[A(G_i\cap R_j)/A(R_j)\ge\tau],
\]
\[
OS=\frac{\sum_i\max(k_i-1,0)}{\sum_i\max(k_i,1)},\qquad
US=\frac{\sum_j\max(l_j-1,0)}{\sum_j\max(l_j,1)}.
\]

**S4 混合面积率。**
\[
Mix=\frac{\sum_j[A(R_j)-\max_iA(R_j\cap G_i)]}{A(M)}.
\]

**S5 特征关系。** 将壁—底等关系记为边集合 \(E_G,E_P\)，匹配后的交集、预测差集、真值差集分别构成 TP、FP、FN；关系保持率为
\[
R_{relation}=|E_P\cap E_G|/|E_G|.
\]

**S6 未拟合面积率。** 若有效 patch 覆盖表面 \(M_{fit}\)：
\[
U_{area}=1-A(M_{fit})/A(M).
\]

**S7 规模。** 区域数 \(|R|\)、有效 patch 数直接计数；面积阈值 \(a_f\) 下的碎片数为
\[
n_{frag}=\sum_j\mathbf1[A(R_j)<a_f].
\]

**S8 完成与效率。** 若 \(z_n=1\) 表示样本在预算内产生合法输出：
\[
Completion=N^{-1}\sum_nz_n.
\]
运行时间 \(T=t_{end}-t_{start}\)，且 \(T_{total}=\sum_sT_s+T_{overhead}\)。人工量同时报告交互次数 \(n_{human}\) 与人工分钟数 \(T_{human}\)。

### 3.3 候选、几何与局部特征（B1–B3，C1–C3）

**候选召回率与数量。** 真值／候选实体集为 \(Q_G,Q_P\)：
\[
Recall_{cand}=\frac{\sum_{q\in Q_G}\mathbf1[\exists\hat q\in Q_P:\operatorname{match}(q,\hat q)]}{|Q_G|}.
\]
候选数量为 \(|Q_P|\)，选中实体数为最终程序实际使用的候选数。

**patch／候选覆盖率。** 若支持域并集为 \(M_Q\)：
\[
Coverage=A(M\cap M_Q)/A(M).
\]

**多分辨率体素 IoU。** 分辨率 \(r\) 下的占据体素集为 \(O_G^{(r)},O_P^{(r)}\)：
\[
IoU^{(r)}=\frac{|O_G^{(r)}\cap O_P^{(r)}|}{|O_G^{(r)}\cup O_P^{(r)}|}.
\]
逐个报告预先固定的全部 \(r\)，不得只选最优结果。

**缺失／额外材料率。**
\[
E_{miss}=\frac{|V_G\setminus V_P|}{|V_G|},\qquad
E_{extra}=\frac{|V_P\setminus V_G|}{|V_G|}.
\]

**双向表面距离。**
\[
D_{mean}=\frac12\left(\frac{\sum_{p\in X_P}d(p,X_G)}{|X_P|}
+\frac{\sum_{g\in X_G}d(g,X_P)}{|X_G|}\right),
\]
\[
D_{95}=Q_{0.95}(\{d(p,X_G)\}_{p\in X_P}\cup\{d(g,X_P)\}_{g\in X_G}).
\]

**法向一致性。** 令 \(q(x)\) 为另一表面最近点：
\[
NC=\frac12\left(\frac{\sum_{p\in X_P}|n(p)\cdot n(q(p))|}{|X_P|}
+\frac{\sum_{g\in X_G}|n(g)\cdot n(q(g))|}{|X_G|}\right).
\]

**面积加权边界正确率。** 对真值特征边界 \(b_k\)，以其相邻真值面面积 \(w_k\) 加权；若预测存在容差内且类型一致的边界则 \(c_k=1\)：
\[
BC_{area}=\frac{\sum_kw_kc_k}{\sum_kw_k}.
\]

**孔口连通率。** 若第 \(h\) 个重建孔口拓扑连通且连接对应孔腔则 \(c_h=1\)：
\[
R_{hole}=N_h^{-1}\sum_hc_h.
\]

**孔底位置误差。** 以包围盒对角线 \(L\) 归一化：
\[
E_{bottom}=\frac1{N_h^{match}}\sum_h\frac{|(c_h^P-c_h^G)\cdot a_h|}{L},
\]
其中 \(c_h^P,c_h^G\) 为孔底中心，\(a_h\) 为真值孔轴单位向量。

**薄特征保持率。** 若对应特征连通且厚度相对误差不超过 \(\epsilon_t\)，则记为保持：
\[
R_{thin}=|F_{thin}|^{-1}\sum_{f\in F_{thin}}\mathbf1[\operatorname{preserved}(f)].
\]

### 3.4 有效性、规模、效率与鲁棒性（B4–B6，C4–C7）

对样本定义：程序可执行 \(e_n\)、输出非空 \(u_n\)、输出闭合 \(c_n\)、通过几何内核检查 \(v_n\)。相应比率均为示性变量的样本均值，例如
\[
R_{exec}=N^{-1}\sum_ne_n,\quad R_{nonempty}=N^{-1}\sum_nu_n,\quad
R_{closed}=N^{-1}\sum_nc_n,\quad R_{valid}=N^{-1}\sum_nv_n.
\]

叶节点数 \(n_{leaf}\)、操作数 \(n_{op}\)、树深 \(d_{tree}\) 从可执行程序直接计数。峰值内存为 \(M_{peak}=\max_tRSS(t)\)。失败率及阶段失败率为
\[
R_{fail}=N_{fail}/N=1-Completion,\qquad R_{fail,s}=N_{fail,s}/N.
\]

对扰动类型 \(u\)、等级 \(\lambda\) 和“越高越好”的质量指标 \(Q\)：
\[
Drop_Q(u,\lambda)=\frac{Q(u,0)-Q(u,\lambda)}{|Q(u,0)|+\varepsilon}.
\]
对“越低越好”的误差指标交换分子两项，并同时报告各扰动等级的失败率。

### 3.5 消融专用指标（A1–A11）

前述 IoU、边界、覆盖率、时间和有效率定义保持不变。

| 指标 | 数学定义 |
|---|---|
| 切割／路径成功率 | \(R_{success}=N_{success}/N_{attempt}\) |
| 面数变化率 | \(\Delta_F=(F_{after}-F_{before})/\max(F_{before},1)\) |
| 面积误差 | \(E_A=|A_{pred}-A_{ref}|/\max(A_{ref},\varepsilon)\) |
| 切口偏差 | \(D_{cut}=|B_{cut}|^{-1}\sum_{x\in B_{cut}}d(x,B_{ref})\) |
| 源面归属一致率 | \(R_{source}=N_{correct\ source}/N_{assigned}\) |
| 回退率 | \(R_{fallback}=N_{fallback}/N_{attempt}\) |
| 残片面积率 | \(R_{frag-area}=\sum_{j:A(R_j)<a_f}A(R_j)/A(M)\) |
| 重归属面数／面积率 | \(N_{reassigned}/N_F\)；\(A_{reassigned}/A(M)\) |
| 误合并率 | \(R_{wrong-merge}=N_{wrong\ merge}/\max(N_{merge},1)\) |
| 区域／引导保持率 | \(R_{keep}=N_{preserved}/N_{before}\)，两者分别统计 |
| 拟合误差 | \(E_{fit}=|X|^{-1}\sum_{x\in X}d(x,S_{fit})\) |
| 有效分离率 | \(R_{separate}=N_{correct\ separation}/N_{attempt}\) |
| 未解决引导率 | \(R_{unresolved}=N_{unresolved}/N_{guide}\) |
| 错误切割率 | \(R_{wrong-cut}=N_{wrong\ cut}/\max(N_{cut},1)\) |
| 角色准确率／覆盖率 | \(N_{correct\ role}/N_{labeled\ role}\)；\(N_{labeled\ role}/N_{required\ role}\) |
| 扩展状态数 | 搜索中实际出队或展开的状态总数 \(N_{expanded}\) |
| 范围估计误差 | \(E_{range}=(|l_P-l_G|+|u_P-u_G|)/(2L)\) |
| 归属冲突率 | \(R_{conflict}=N_{multi-assigned}/N_{assigned}\) |
| 覆盖／重叠面积误差 | \(A(M\setminus M_Q)/A(M)\)；\(\sum_{i<j}A(Q_i\cap Q_j)/A(M)\) |
| 正确候选保留率 | \(R_{retain}=N_{correct\ retained}/N_{correct\ before}\) |
| 归属歧义率 | \(R_{ambiguous}=N_{ambiguous}/N_{assigned}\) |
| 布尔可见率 | \(R_{visible}=N_{visible\ candidate}/N_{selected\ candidate}\) |
| 可表示样例找回率 | \(R_{recover}=N_{recovered}/N_{representable}\) |
| 最优性差距 | 最小化目标下 \(Gap=(J_{method}-J_{opt})/(|J_{opt}|+\varepsilon)\) |

所有阈值（\(\delta,\tau,a_f,\epsilon_t\)）、体素分辨率、采样数、扰动等级和预算必须在实验前固定，并随结果一同记录。
