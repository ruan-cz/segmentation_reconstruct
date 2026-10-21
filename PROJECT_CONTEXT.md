# 项目交接摘要

更新：2026-10-21。仓库C:/Users/ruan/Desktop/segmentation_reconstruct，本次只读HEAD为7cfcaf7。保留大量既有未提交、未跟踪和删除状态；禁止擅自reset/clean/提交/推送、修改暂存区或覆盖结果。首次读agent.md/resume_prompt.md；当前代码优先于旧交接，不假设可见旧设备/会话。

## 当前状态与完成

本次迭代完成Seg命名参数/完整样条复用、六类统一沿面追踪、同参/旋转等价参考面族特殊入口、互补双环、全部切后连通分量、终末严格识别及00140223圆边界修复。技术接口/限制见SEG_TECHNICAL_DOCUMENTATION.md 2/5/6.1/8/11，计划按当前状态整理，历史不自动授权。

主链：每part非VSA特征分区→五类粗拟合(rate>0.9)→merge→cut循环。默认auto先GraphCut，未成功的非闭合入口先JointSurfaceCut特殊族，再人工选线/参考面统一SurfaceTracingCut。tracing跳过特殊族；显式joint在GraphCut之前尝试，失败无人工tracing。成功后拆出所有共享边连通分量（可>2），子part重新特征分区。无凹线或可用cut都失败，才对Others和rate≤0.99弱解析patch做严格解析重拟合/VSA+merge、必要时完整样条后备及边界优化；终末VSA不重新进入cut。n只停当前part且不做终末细化。补洞仍禁用。

PrimitiveFitting外层(rate,params)保留，params为FittingParameters命名字典；旧数值访问仅兼容。ExtrusionDirection仅方向，SplineExtrusion保存B样条+轴/基/范围与控制网；完整序列化用as_dict()。共享模块primitive_fitting/spline_extrusion.py被Seg/CSG复用。粗阶段只用五类解析；不让样条先吸收多个平滑连接基元。

surface.py支持Plane/Cylinder/Sphere/Cone/Torus/SplineExtrusion，缓存求交/受约束三角化，要求guide+返回路是简单且分离的闭环。默认深度7/路径32下并非解析存在性保证；Torus闭环可不分离。旧cut.py的PlaneTracingCut/CylinderTracingCut不在默认分派，直接调用仍可能使用。patch_mesh重复/不可达实验方法已清理。

joint.py同轮生成互补两环并复用一次求交/三角化。直接双环会孤立参考面片，故按支持场F的正负及外法向内侧归属，恢复同侧连接；归属不明回退单环，guide必须仍分离。等角性仅排序优先、成对凹线按参考patch合并角代表；没有圆柱时可由重复平面恢复轴，不依赖模型ID。

边界优化校准允许域已有Plane的多数原始共面支持，修正曲率跨界泄漏；保持能量下降、拓扑/邻接/锐边与固定外标签，不移动v/f、不硬套圆。仍只调整已有边界，缺失分界/G2语义缝无保证。SegTimings记录阶段total/self，compute墙钟排除人工等待；自动入口仍有人工后备，未完成ABC全自动批量。

## 实际验证与未验证

此次文档整理没有运行测试；下列是本次迭代中已有的执行结果，分阶段记录，不能相加作去重测试总数。
- 互补闭环最终相关joint/surface/controls/segmentation_merge四文件：87 passed。00140316非闭合阶段快照得到25分量（主体+24齿），面积/绕向/独立连通/面归属通过，无孤立平面；再粗拟合无凹边/弱拟合，24齿均5个Plane。这不是完整Notebook最终Object总数。00140223对应阶段仍single，7135/22813面，面积保持。
- 最终边界修复boundary_optimization/analytic_priority/segmentation_merge/spline_fitting四文件：41 passed，23.14秒。新用例含偏移初始平面与已存在圆接缝，并保持G1/端点/锐边/交汇/拓扑测试。
- 00140223初始4398面弱Sphere(rate≈0.9054)能终末细分。首次优化前快照复验，265面标签纠正后为Plane2452面+Sphere1946面，恢复112边、z=16.7、R=8.950000105圆环，顶点径向残差最大约6.38e−7；原v/f、9外Cylinder标签、区域拓扑/每面一次归属保持。边界总长121.4713253→113.3784577，拟合率均>0.99。顶点拟圆误差不等于连续折线的Hausdorff上界。
- 未完整重跑Notebook/GUI、正式写出、补洞/STEP/体积组合、CSG/DeFillet、100点云或ABC批量。早期182项/00024082完整回放等为历史，见技术文档13.1–13.9，不能当成本轮重过。

## 本机入口与复用证据

2026-10-21仅静态核实Notebook：obj_path=example_data/selected/00140223_5374ce893909eddbc7536b71_trimesh_000.obj；CUT_MODE=auto，VSA_MAX_PROXIES/ITERS=50/50，VISUALIZE_VSA/PARTS=False、CUTS/SELECTION=True、VERBOSE=True；WRITE_PLY/WRITE_PROXY_CLUSTER/WRITE_FINAL_RESULT=False。未修改配置/执行保存单元，未核验运行中内核。

Seg使用D:/anaconda/envs/py39/python.exe；测试命令-B -m pytest -q -x -p no:cacheprovider。无依赖安装/升级。普通exec沙箱账户启动失败；已授权require_escalated命令可用。中文写文档用apply_patch/UTF8文件，避免依赖Python stdin编码。

可复用本机临时目录C:/Users/ruan/AppData/Local/Temp/seg_joint_ki3lg_md：
- 00140223/00140316_auto_entry.pkl：非闭合阶段(v,f,patch2f,graph)。
- 00140316_cycle_comparison.pkl：两闭环、共享精化网格与来源，适合几何诊断。
- 00140223/00140316_complementary.pkl：(objects,stats)，前者实际single。
- 00140223_top_before_vsa.pkl：终末细分前；top_boundary_before_opt_v2.pkl：首次优化前(v,f,patch2f,graph,allowed_faces)。
- 00140223_top_boundary_fixed.pkl：修复后(v,f,patch2f,graph,stats)；top_boundary_current.pkl名称虽含current，实为修复前旧边界，勿误认最新。
这些是本机诊断快照，不是正式输出，也不保证跨设备存在。对照图在允许visualizations目录00140223_boundary_circle.png；不依赖图片继续算法。优先快照，避免重复完整回放。

## 后续边界与约定

没有新的默认开发任务；后续按用户具体问题推进。重点未验收范围为更多曲面/族与失败拓扑、ABC无交互后备、cap/source-face正式契约、整体封口/体积及Seg→CSG adapter，不能从少数快照声称全部解决。孔识别保留保守original/cut_part来源区分；复杂/自由曲面底与特征向child传承等仍unknown。CSG的Boolean/STEP和DeFillet未在本轮修改或重跑。

节省用量模式继续：仅必要读取/直接测试，文档由用户明确收尾触发。用户新增收尾清理要求已写入agent/resume：清理经过确认的无用可复现缓存/临时文件，检查Git同步范围；.git只用正常Git维护，不手删内部数据，不激进prune，不改暂存区/丢源码、配置、数据结果与快照，不自动提交推送。本次只更新规则，未删除文件或维护.git。
