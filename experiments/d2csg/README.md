# D²CSG Notebook 32 件

## 2026-12-17 归档可用性

[迁移清单](../test_result_locations.json) 记录已实体化 117 个文件。fresh_train 与 fresh_train_field 仍有 24 件共 72 个链接失效，本轮静态复核仍为 72。历史得分与计时可查，不能据此断言原件可复现。待找回同批原件；不要用历史权重结果替代。保留 00023435 先导及其余 31 件报告，[首轮中断摘要](fresh_train/first_attempt_summary.json) 已迁入正式批次目录。本轮未训练或重导出。

[输入清单与源码摘要](manifest.json) · [本轮逐件结果](fresh_train/results.csv) · [本轮计时汇总](fresh_train/summary.json) · [历史权重重导出](test/results.csv) · [历史权重占据场复核](field_recheck/results.csv) · [单件新训练先导](fresh_pilot/00023435/)

本批用 cadrille 的源 OBJ 清单恢复 Notebook 32 件，并与 CADFit 和 Ours 的 ID 集合交叉核对。逐件比较了旧 D²CSG 输入和当前源 OBJ 的顶点、面索引。旧处理缓存来自 `abc_selected` 的 11 件和 `abc_selected_1` 的 21 件。新批把旧缓存的 256 格量化坐标转为体素中心坐标，将其与占据标签拼成训练读取器所需的四通道，并逐件记录原缓存行号及源 OBJ 摘要。

上游版本和复制后的 Python 文件摘要见清单。隔离运行副本保留上游工作区的本地改动，修正网格采样的整数坐标、跨阶段恢复 latent code 时 Adam 的张量引用，以及空正体积的导出判定。原生导出保存实际使用的二次曲面参数、布尔连边和活动组件。导出阶段固定 NumPy 与 PyTorch 种子为 0。

`test/` 用历史 phase-3 权重重新导出，逐件记录权重摘要。历史训练过程缺少完整命令和计时记录。`fresh_pilot/` 在相同预处理输入上从随机初始化训练 `00023435`。训练按本地代码的四阶段预算推进，最多 500、500、500、1000 个 epoch，每个 epoch 40 次更新，阶段 3 支持原来的提前停止。两个批次的训练来源和耗时分别记录。新训练先导的输出另经 [占据场回读](fresh_pilot_field/00023435/report.json)。

原生 OBJ 由上游 PyMesh 布尔导出。`field_recheck/` 在同一份已导出的 CSG 程序上求值，有界域为归一化后的 `[-0.5, 0.5]^3`，每轴 192 格，使用 Lewiner marching cubes。两种网格都恢复到源 OBJ 坐标并回读。体素 IoU 采用源和输出的联合域，最长轴 48／96 格，只有两侧都通过实体检查才计算。开放网格保留表面距离及法向一致性。

逐件 `report.json`、日志和汇总随结果写入主仓库。历史权重重导出的几何和准备快照位于同级 `../csg/D2CSG/notebook_20261213/`。从头训练的几何按首轮与续跑分别归档到同级项目和 `/pub/data/ruancz/D2CSG/notebook_20261213/`，逐件目录中的链接指向对应文件。

## 2026-12-13 从头训练批次

保留 `00023435` 的先导结果，其他 31 件使用已归档的预处理数据从随机初始化训练。以 [现用结果](fresh_train/results.csv) 和 [批次汇总](fresh_train/summary.json) 查看每件和整批时间。训练、phase-3 测试、原生导出、评分及占据场复核分别计时。单件总墙钟包含准备和回读，整批墙钟包含并行任务重叠。先导的历史测试与导出时间合计单列。[本轮占据场结果](fresh_train_field/results.csv)

该批首段因家目录配额而中断。已完成的 7 件保留，检查点已迁至 `/pub/data/ruancz/D2CSG/notebook_20261213/fresh_train_31`。剩余 24 件在同一数据盘的 `fresh_train_resume` 重跑。汇总的 `batch.wall_seconds` 从首次启动开始计算，`batch.active_wall_seconds` 为各次任务实际运行时间之和。[第一次运行记录](fresh_train/first_attempt_summary.json)

实验阶段已回读全部 32 个原生网格及 31 个新训练程序的占据场网格。新训练 31 件中 7 件原生 OBJ 可做体积评分，占据场复核中 30 件可做体积评分。`00140710` 的占据场网格开放，报告保存表面指标。[回读与计时审计](fresh_train/audit.json)

逐件 CSV 和 `report.json` 保存每个阶段及单件总耗时。批次汇总的 `mean_case_seconds` 为单件总耗时的平均值，`timing_means` 为各阶段的单件平均耗时。31 件平均训练 649.61 秒、测试 9.80 秒、原生导出 22.34 秒，平均单件总耗时 686.25 秒。批次墙钟为 3 小时 58 分 25 秒，分段实际运行时间之和为 3 小时 6 分 48 秒。各项分母见 `timing_totals` 的 `cases`，缺少实测的阶段保留空值。`00023435` 先导的计时单独保存。[逐件耗时](fresh_train/results.csv) · [耗时汇总](fresh_train/summary.json)

## 复现

从主仓库根目录执行。预处理和上游训练使用已有的 D²CSG Python 3.7 环境。评分运行器使用带 NumPy、SciPy、Trimesh 和 Rtree 的环境。`D2CSG_RUN` 指向独立的准备目录或已归档的 `../csg/D2CSG/notebook_20261213/prepared`。训练和重导出使用独立的 `--work` 与 `--output`。

```sh
export D2CSG_RUN="$PWD/.pytest_cache/d2csg_notebook"
"$D2CSG_PYTHON" -m experiments.d2csg.prepare
python -m experiments.d2csg.run --mode cache --gpu 1 --python "$D2CSG_PYTHON" \
    --output experiments/d2csg/cache_replay --work ../csg/D2CSG/notebook_cache_replay
python -m experiments.d2csg.recheck --manifest experiments/d2csg/manifest.json \
    --native experiments/d2csg/cache_replay --output experiments/d2csg/field_replay \
    --scratch .pytest_cache/d2csg_field --python "$D2CSG_PYTHON"
```

需要重新训练的批次使用 `--mode train`。可多次传 `--sample` 执行选定模型，省略时运行全部 32 件。完整的逐件报告会自动更新对应的 `results.csv` 与 `summary.json`。
