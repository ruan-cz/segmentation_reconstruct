# 项目交接摘要

更新：2026-11-07。本机 `C:/Users/ruan/Desktop/segmentation_reconstruct`，`HEAD=ce11806`（remove feature & debug），本轮优化尚未提交。代码事实优先；以下下一步候选不是自动执行授权。

## 当前入口与配置

- Seg：`mesh_segmentation.ipynb → pre_split(use_vsa=False) → mesh_segment`。输入 `example_data/selected/00024082_de448e53313b4faa9dff2245_trimesh_049.obj`；83°/粗拟合0.95/终末0.97、auto、VSA50/50。VSA/part图False、cut/selection图及verbose True，三个写出False；WRITE_PLY/WRITE_PROXY_CLUSTER当前无实际写出分支。库默认82.5°/0.9/0.99，Torus另有严格>0.99下限。
- CSG：`csg_process.ipynb → prepare_patch_graph → candidates/Boolean → validate/export`；当前所有PLY候选仍注释，Path()不是有效输入。openscad、export_model=False；完整CSG本轮未运行。
- Python：`D:/anaconda/envs/py39/python.exe`（3.9.21）已用于本轮回放与pytest，几何依赖已在相关路径实际导入。Notebook标签Seg为py39/3.9.21、CSG为base/3.12.3，不代表实际运行内核。
- 当前HEAD已移除DeFillet目录/README；本轮未重建或修改该项目。

## 已实现与本轮修改

- 每轮Continue cutting/y-n判断已删除，人工选线/参考面保留。VSA仅无凹边且存在Others时触发；已接受的解析面不因低于终末阈值进入VSA，切割失败仍有凹边则保留。细化实际改变结果后才运行边界刷新/G1网络归并。
- 24040锯齿修复：标签优化与支持重拟合最多交替3轮，无接受移动停止；固定网格几何与原始曲率按调用缓存，模型相关校准重算。二元窄带保持几何/ID/数量/拓扑，独立G1网络归并会减少patch且没有同等语义保证。
- 已有加速：VSA单轮生长复用最远种子；样条轮廓/精确局部点投影缓存；求交三角形边及参数缓存；边界固定几何复用。SEG-TIME统一覆盖主入口及嵌套阶段，total不可累加，输入等待单独扣除。
- 本轮只改3个源码：`patch_segment/boundary_optimization.py` 批量构造曲率切向基/复用阈值；`primitive_fitting/spline_extrusion.py` 批量法向叉积、无符号残差跳过符号、减少sum包装；`cutting/surface.py` 复用循环索引及根求解方向。求解规则、精度和质量门控保持。

## 本轮实际验证

- 直接相关已有回归201 passed，34.59秒，1条第三方traitlets警告；范围为spline_fitting/surface_cut/joint_cut/boundary_optimization/analytic_priority/segmentation_merge/segmentation_controls/primitive_fitting八文件及CSG的free_curve_spline_extrusion_candidate_parameters单项。包含真实24040 seed13、选择0,0;1的锯齿与拓扑保护回归。
- 24082选择1、seed13、83°/0.95/0.97、单线程、无图/写出，优化前后各一次：compute49.3191→41.9551秒（约少14.9%）；求交11.8547→10.1133、样条10.6149→8.6485、曲率7.5379→3.7291秒。单组对照，不直接比较用户含绘图日志或推广所有模型。
- 输出仍为2905v/5342f/5patch、16835v/33210f/10patch；求交图/归属、边界模型与统计、最终v/f/标签、样条快照逐项相等。曲率四数组逐项相等，有符号样条/曲率抽样与旧实现相等。
- 较早对话的109/134/86/201等测试是历史结果，不计本轮通过。未运行全仓、独立计时专项、GUI/完整Notebook、正式导出、ABC批量、补洞/STEP/体积或完整CSG。

## 未完成与下一步候选

- 24040/24082共面跨实例问题仅分析，未修改算法。无凹线/逐面可拟合不推出残余块属于六类单实体；仍需整实体认证或实体假设下局部细分/归属，不能宣称已普遍得到一致性分割。构造历史GT与几何等价重建表示需要分别定义。
- 后续若授权加速，优先剩余求交/样条搜索/VSA，复用快照、固定设置比较，保持精度。多圆柱分区、G1网络真实拟合与语义/孔保护、新增孔启发式仍缺专项验收；未锁随机种子的跨运行一致性无保证。
- 原source_faces仅直接父part且不导出；全局原始来源、实例/面片归属、generated-cap、封口及Seg→CSG adapter未完成。补洞主链禁用；CSG需要先启用有效PLY。

## 工作区、快照与清理

保留开工时唯一已有修改 `mesh_segmentation.ipynb`；本轮3个源码、Seg两份文档、CSG根技术文档、PROJECT_CONTEXT及.gitignore改动均未提交。agent/resume_prompt长期规则未变，未新增技术文档；DeFillet README不存在，未重建。

实际删除113个有对应源码的.pyc及4个.DS_Store，仅工作树；新增.gitignore忽略字节码、pytest/ruff缓存和.DS_Store。暂存区未改；未触碰.git数据库、未git clean/reset、未提交/推送。源码、配置、数据、结果、用户Notebook及所有快照保留。

本轮可复用对照脚本/快照/日志：`C:/Users/ruan/AppData/Local/Temp/seg-speed-ZeRXi9`（before/after、baseline源码、compare_numeric/full.py、tests.log）。原有 `seg-cache-k88uFs`、`seg-vsa-reuse-zangiM`、`seg-jagged-NH0ZE5` 等临时快照也保留；均不随Git同步，跨设备须由用户另行选择保留方式。清理未扩展至范围不明的结果/临时快照或安装元数据。
