# 项目交接摘要

更新：2026-11-04。按本机仓库 `C:/Users/ruan/Desktop/segmentation_reconstruct`、代码基线 `HEAD=7660185` 核实。本次执行 `resume_prompt.md` 第3节文档收尾，不扩展算法。开工时工作树与暂存区均为空；此前Linux路径、未提交源码及未跟踪测试的描述已过时。以下下一步不构成自动执行授权。

## 当前入口与有效配置

- Seg：`mesh_segmentation.ipynb → read_triangle_mesh → pre_split(use_vsa=False) → mesh_segment`。当前输入为 `example_data/selected/00024082_de448e53313b4faa9dff2245_trimesh_049.obj`，本机存在。`CUT_MODE=auto`、VSA 50/50，预分割角度83°、粗拟合0.90、终末0.95；库默认分别为82.5°/0.9/0.99，Torus始终要求rate>max(调用阈值,0.99)。VSA/part图关闭，cut/selection图及verbose开启。三个写出开关均False，其中WRITE_PLY/WRITE_PROXY_CLUSTER当前没有实际写出分支；最终写出由WRITE_FINAL_RESULT控制。
- CSG：`csg_process.ipynb → prepare_patch_graph → candidates/Boolean search → validate_csg → export_csg`。当前所有PLY候选均被注释，`ply_path=Path()` 实际为当前目录，运行前须启用有效分割PLY。`output_format=openscad`、`export_model=False`；torus/voxel验证/patch图开启。本次未修改Notebook；整理期间外部保存的改动已保留。
- 本机存在 `D:/anaconda/envs/py39/python.exe`（Python3.9.21）；元数据为pytest8.3.4、NumPy2.0.2、SciPy1.13.1、libigl2.5.1、OpenMesh1.2.1、trimesh4.6.2、meshplot0.3.3、NetworkX3.2.1；该环境无Ruff元数据。本次未验证这些几何包实际导入。收尾时Seg内核标签为py39/3.9.21，CSG为base/3.12.3；这些元数据不证明实际内核或依赖导入。

## 代码已实现范围

- 保序trimesh读取与输入校验、稀疏split、VSA无放回播种/代理及非流形检查、邻接与数值批量化、Graph minimum-cut合法性检查；局部mesh-edge有符号凸凹按实际长度投票。
- original在切割前识别孔；轴对称与平面多边形through规则之外，已有内向Sphere过渡、圆柱盘状盲腔、平面盲腔及附着孔的平面环带规则。这些附加规则有局部启发式条件，不能概括为通用孔洞严格证明。整线唯一归属blind/through才被排除，GraphCut保持相应孔边连接；auto在过滤后没有排除孔线且有开放候选时才尝试joint，剩一条时自动选Line0，多条仍交互。显式joint直接调用JointSurfaceCut，不具备同一整线过滤路径。
- GraphCut、统一surface/joint输出直接父面 `source_faces`，split_objects随分量重排；完整孔面面积在容差内保留的子part可继承逐面原孔标记，部分孔/无来源仍unknown。此映射不等于稳定的初始面/cap/导出契约，继承特征中的旧patch/顶点索引也不是子part当前索引。
- 终末VSA后增加多圆柱方向组的代价分配/重拟合；解析与样条复杂度相等时偏向样条。该多圆柱分支没有独立拓扑等价证明。统一沿面会跳过仅剥出参考patch的返回路径；joint候选至少需3个有guide的参考位置，角度是否等间隔只影响排序。
- G1二元窄带优化使用10°法向90分位阈值、0.35/0.5长度权重，保持几何、patch ID/数量及受保护拓扑。另有finish_part末尾的锯齿G1网络归并：flat/G1≤15°、至少20顶点且转角95分位>20°、至少2条候选缝，样条并集及逐原patch得分均过终末阈值才归并。后者会减少patch数量，不具有前者的全部拓扑保护，不能混为一个步骤。
- Jupyter候选图先完整构造再display；提示前刷新stdout。补洞主链仍禁用，auto仍有人工后备。

## 实际验证与未运行

本次仅核对代码/Notebook配置/输入路径和本机依赖元数据，解析两个Notebook JSON及代码单元、对相对0829275变更的25个Python文件及11个Notebook代码单元做AST语法检查，并检查文档差异与Git状态。未运行pytest、几何诊断、Notebook/GUI、正式写出、CSG或DeFillet。

既有交接记载的历史结果：较早Linux阶段227 passed；孔/凸凹相关40 passed；G1三文件38 passed，最后收紧5 passed/4 deselected。旧00023576的41点直线边界及GT离线误差0属于当时模型/参数，不适用于当前输入、终末0.95及新增分支。没有足够执行记录把这些数字认作7660185的测试结果；详细历史见Seg技术文档第13节。

现有测试包含孔继承、孔线过滤、局部凸凹、G1法向、reference-only路径及候选显示等用例，本次均未执行。锯齿网络测试使用样条拟合替身；新增孔附加规则和多圆柱分组缺少专门真实几何回归证据。当前提交全量测试、完整人工序列、ABC批量、补洞/封口/体积、STEP和Seg→CSG回读仍未验收。

## 工作区与收尾范围

整理期间检测到外部Notebook修改：Seg输入由00024040切换为00024082、版本元数据改为3.9.21；CSG内核标签改为base、版本为3.12.3。本次均保留并以最终文件更新上述配置；两份Notebook差异不是文档整理写入。

已同步既有PROJECT_CONTEXT、Seg技术文档/改进计划、受Notebook配置影响的CSG技术文档，以及resume_prompt中的失效引用和过时同步说明；DeFillet README与研究todo未受影响，保留。

本次未发现未跟踪文件、`.pytest_cache/`、`.ruff_cache/` 或明确临时快照；没有删除文件。根目录无.gitignore，保持现状。Git已跟踪130个.pyc、8个.DS_Store及6个egg-info元数据文件：列为后续清理候选，未删除、未移除索引。源码、测试（含已跟踪test_graph_cut.py）、Notebook、配置、数据、结果和快照保留；未改暂存区、未维护.git内部数据库、未执行git clean/reset，未提交/推送。

## 未完成与下一步

先在实际内核确认当前00024082输入与83°/0.90/0.95配置，运行直接相关回归并受控回放，重点检查新增孔规则是否误排凹槽、子part完整孔继承、reference-only拒绝及过滤后的交互编号。多圆柱重分组与锯齿网络归并需真实拟合、连通/拓扑和边界语义验证；不以拟合率或patch减少替代正确性。CSG运行前启用有效PLY。全局source-face/generated-cap、封口/体积、CSG adapter、ABC无交互及多模型验收仍待单独任务。
