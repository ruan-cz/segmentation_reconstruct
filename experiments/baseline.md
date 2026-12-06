# Baseline 与实验清单

本文统一管理分割、CSG／程序重建及消融实验。所有方法必须采用相同的输入、尺度归一化、表面采样、占据网格和计时口径；不适用的指标记为 `N/A`，不得记为 0。

> 进度约定：`0%` 表示尚未开始部署；已有本地工作区但本轮未运行的项目记为“已有／未核实”，不能按历史文件推断完成比例。部署完成不等于实验完成。

### 工作区与结果归档约定

- 第三方项目默认部署在同级 `../csg/<project>/`。SECAD-Net、CAD-Recode、cadrille 与 NeurCADRecon 部署在 `/pub/data/ruancz`，各项目保留独立 Git 仓库。
- checkpoint、数据集缓存与逐样本原件保留在独立工作区或数据盘。Notebook 逐件结果通过 `experiments/<method>/test/` 访问。
- `experiments/deployment_status.md` 记录部署状态、输入适配、环境、数据、结果位置及本轮验证情况；本文件保留实验设计、需求指标和数学定义。
- 可复现实验的样本 ID、配置索引及汇总表放在 `experiments/`。统计必须记录项目 commit、工作区是否有差异、数据集 split、输入转换、checkpoint、命令／配置、失败数和原始结果相对路径。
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
| Ours | 自动分割 → CSG | OBJ 输入，归档 CSG IR、SCAD、OpenSCAD OBJ 和可验证 STEP | C1–C7 | Notebook 32/32 SCAD 与 OBJ，29 件 SCAD 网格水密，30 件 STEP |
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

共同输入为 `mesh_segmentation.ipynb` 的 32 个模型，已冻结在 [输入清单](point2cyl/test/manifest.json)。导出完成率、网格水密率和几何精度独立记录。Ours 的 `csg.obj` 是 SCAD 渲染产物，`reconstruction.obj` 来自 B-rep 或占据场。汇总评测时先固定使用的网格版本，保留两个定向恢复案例的配置。逐件结果见 [Notebook 基线索引](notebook_baseline_results.json) 与 [部署记录](deployment_status.md)。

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

历史批跑中，Ours 超时堆栈最常落在 patch 拟合与合并（93 件）、自动切割（49 件）、终末 VSA（39 件）。另有 41 件有效 IoU 低于 0.1，局部缺失与误加体素包围盒已保存。定向复跑中，6 件闭环切割异常和 2 件源面遗漏均恢复；4 件空 CSG 仍失败。修正后的方法尚未按固定协议重跑全量。[逐件错误、位置与复跑](abc0000_reconstruction/failure_analysis.json)

原始批跑与固定域复评分的逐件原件存于同级 `../csg/abc0000_pair_20261130/`。协议、运行预算和版本分别以输入清单、运行记录中的源码摘要及结果表为准。固定域评分复用原重建产物，定向复跑的 20 件单独统计。

### 2.6 Success 自动与人工切割配对实验

2026-11-29 固定 Notebook 的 27 个 `success` OBJ。全部无交互自动切割，其中 13 个按原数字注释回放人工选择，14 个空标注只归档自动结果。两种路线共用 GraphCut、特殊分派、精确 `mesh` 后端、83° / 0.95 / 0.97 阈值、VSA 50/50、残片比例 0.03 与分割随机种子 13。CSG 从逐面彩色 PLY 读取分区，合并重合顶点，`min_patch_faces=1`，启用 torus，共用候选生成、布尔分类与搜索。

评分目标为原 OBJ。同一模型的自动与人工共享由参考和两种预测包围盒定义的网格，外扩原模型最大轴长的 1%，按最大轴使用 48、96 两档分辨率。报告中的正式结果使用射线占据，体素填充初算值保存在各自的 `voxel_fallback`。法向两侧检查在原 OBJ 上以面积加权采样 4,096 个面，每侧偏移为包围盒对角线的 0.001，固定采样随机种子 42。该协议和 ABC 千件的固定域协议分别使用。

40 组均生成分割和 CSG IR／SCAD，并完成两档 IoU 与法向两侧检查。13 对的基元数、两档 IoU 与边界正确率均一致。`00140750` 的切割归属有差别，两种 IR 均使用 4 个基元，两档 IoU 均为 1。以两档 IoU 与边界正确率均 ≥0.98 为门槛，自动组 14/27，配对的两种模式各 5/13；自动组 IoU@96 中位数为 0.9960。`00025633`（0.0011）和 `00025183`（0.2197）在两种模式中均有明显几何误差。此批未做 STEP 或 SCAD 实际渲染。

归档入口：[输入参数](our_manual_vs_auto/manifest.json) · [逐件结果](our_manual_vs_auto/results.csv) · [配对对照](our_manual_vs_auto/auto_vs_manual.csv) · [汇总](our_manual_vs_auto/summary.json)。分割产物按数字前缀放在 `our_manual/test/<model_id>/`（13 件）与 `our_auto/test/<model_id>/`（27 件，部分后来更新），均含 `seg.seg`、`seg.ply`、`seg.npz`。配对表描述历史批次，不由当前 `our_auto/test/` 重新计算。Notebook 32 件归档复用了当时的 27 组自动结果，另行记录补跑、归一化和渲染来源。

### 2.7 Success 自动与 GT 输入对照

范围为 `csg_process.ipynb` 的 20 个 `# success` 模型，与 2.6 的 27/13 组不同。自动分割用精确 `mesh` 切割、种子 13、83° / 0.95 / 0.97、VSA 50/50、残片比例 0.03。CSG 两路都精确焊接同坐标顶点，`min_patch_faces=1`、启用 torus、种子 13。两路 IR 按同一个参考包围盒外扩 1% 的域，以 48/96 两档体积 IoU 对原模型及相互对比；在原表面采样 4,096 点（种子 42，法向双侧偏移为包围盒对角线的 0.001），另用 64 分辨率扩大域检查多余占据。目标射线评分异常时保留回退来源。筛选结果时保留未回归的旧结果；诊断时的局部修复触发量为 IoU 损失 0.02、边界正确率损失 0.04 或额外体积比 0.01，不是默认分割器判据。

20 对最终 IR 的相互 IoU@96 均为 1；对原模型的两组 IoU@96 中位数均约 0.99973。`00140553` 的目标后端记录为 `voxel: ValueError`（射线失败后回退），两组对原模型的 IoU@96 均约 0.86585；配对一致不代表与目标完全一致。`00025611`、`00140553`、`00140982` 的最终 auto 归档含 GT 指导的局部重新归属；`00141097` 沿用既有 GT 辅助自动标签。另有 `00024448`、`00024792`、`00025183` 的定向分区脚本与保留的已核查标签，故不能把整个归档称为全自动端到端结果。逐件选择及来源见 [汇总](our_auto_vs_gt/summary.json) 和 [结果表](our_auto_vs_gt/results.csv)。

`our_auto/test/<model_id>/` 和 `our_gt/test/<model_id>/` 各有 20 套 `csg.json`、`csg.scad`、`report.json`、SCAD 渲染的 `reconstruction.obj`；auto 另有 7 件仅分割：`00023576`、`00024040`、`00024082`、`00024132`、`00024961`、`00025633`、`00025749`。`our_manual/test/` 保留分割，不属于本批 CSG 对照。这里的 `reconstruction.obj` 与 32 件旧归档里同名的 B-rep／占据场网格不是同一路径或格式来源。

### 2.8 ABC iteration_01：旧 IR 审计与拉伸假设

只看 Ours：复用 2.5 的 1,000 件输入和旧 CSG IR，不重跑分割，不加入 Point2Cyl 或 GT 分割。按固定参考盒评分；表面 IoU 指同一占据网格中具有至少一个空面邻居的边界体素 IoU，不是连续表面或 Chamfer 指标。低 IoU 仅用于选择待试样本。截面提案要求粗网格的体积、表面 IoU 均严格提高，分辨率加倍后两项均不退化，且参考表面的法向双侧探针不退化。[实验代码](abc0000_reconstruction/refine.py)

[审计](abc0000_reconstruction/iteration_01/audit.json) 共 1,000 行：763 件可评分，保留旧超时 224 件、失败 12 件，另有 1 件因参考占据在 48/96 均为空而无法评分。仅 81 件写入 `iteration_01/proposals/<完整模型名>/csg.json`，其中 1 件被标记为几何认证的双端盖拉伸；其余为通过评分门禁的近似候选。只在这 81 件上，粗网格平均体积 IoU 从 0.265 升至 0.813，边界体素 IoU 从 0.237 升至 0.766，不是 1,000 件的总体成绩。20 个 Success 对照保持原 CSG，均未接受提案；另有定向环面恢复，以及 5 个选例的水密渲染记录。[对照](abc0000_reconstruction/iteration_01/controls.json) · [渲染](abc0000_reconstruction/iteration_01/render.json)。`verified/` 仅保存两个选例的 IR 和 SCAD；未覆盖旧归档，亦不代表提案全量渲染或新版端到端验收。

剩余共性：Seg 跨构造件混合支撑会丢失 CSG 的候选边界；CSG 无封闭轮廓、缺主体或不当大尺度刀具须分别查候选支撑和布尔组合；薄体被采样网格漏掉首先是评分限制。具体历史失败见 [逐件记录](abc0000_reconstruction/failure_analysis.json)，用于复现的完整模型名在 [Seg Notebook](../mesh_segmentation.ipynb) 的 `ABC_SAMPLE_NAME` 列表。文档交接仅核对记录，未重跑评分或几何实验。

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
