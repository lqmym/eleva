# 电梯统一决策实验

已整合为6类目录，原实验代码只修改路径、CSV压缩读写及训练ID的读取方式；公式、场景、权重搜索和模型实现未改。日期：2026-12-02。

## 目录

```text
eleva/
├── code/          原有仿真、训练、比较、消融、布局及绘图代码
├── data/          问卷、布局反事实库、候选几何、训练/交叉验证划分
├── results/
│   ├── queue/       原60场总流程/排队耗时、模型与消融
│   ├── station/     独立站位NDCG@3、Top-1、基线及消融
│   ├── evaluation/  冻结跨门距、10%/20%/50%/100%训练量
│   ├── transfer/    冻结到2/4梯
│   └── adaptation/  新布局重新训练权重与所有学习模型
├── figures/       当前耗时比较、站位比较和系统图
├── docs/          公式、现实布局依据、整合验证记录
├── README.md
└── requirements.txt
```

另有 `vendor/`（约12 MB），仅为现有脚本使用的本地LightGBM等依赖。不是数据集。

## 为什么之前有200 MB

之前混放了约27 MB的旧模型（实际只需其中的训练ID）、约45 MB可再生成的模型缓存，以及大量重复且未压缩的预测明细。此次：

- 用已有JSON训练ID记录替代旧27 MB模型；已与10次当前模型内的训练ID逐一核对。
- 移出站位折模型和新布局适配模型的可再生成缓存，保留对应预测、参数选择记录和重训代码。
- 大明细CSV改为 `.csv.gz`，脚本直接读写，无损压缩，不改数值。
- 保留冻结推理需要的当前排队模型和训练比例模型。

当前总计约49 MB：代码不足1 MB、数据约5 MB、结果约29 MB、当前图片约2 MB、本地依赖约12 MB。结果目录还包括模型、逐次预测与交叉验证记录，不是只有汇总表。

## 运行入口

所有命令从本目录运行；主要脚本的资源路径也支持从其他工作目录启动。

```bash
cd /media/wenke/SanDisk/eleva
python -m pip install -r requirements.txt

# 当前论文主图：排队只画总耗时，站位保留两个指标
python code/plot_three_car_time_only.py
python code/plot_station_preference_compact_v2.py
python code/plot_illustrated_system_framework.py

# 站位正式模型、六类学习模型和完整消融
python code/evaluate_button_origin_station.py --distance-mode button-euclidean --phase all --workers 4

# 当前跨门距、训练量曲线、严格消融及统计
python code/build_current_paper_results.py --phase analysis --workers 4

# 冻结到2/4梯；新布局重新适配
python code/evaluate_queue_car_count_transfer.py
python code/refit_queue_target_layouts.py --workers 4

# 原60场物理重跑、排队训练与完整消融
python code/rerun_unified_framework_60.py --phase all --workers 4
```

只从缓存重建站位报告：`python code/evaluate_button_origin_station.py --phase report`。
只汇总新布局适配结果：`python code/refit_queue_target_layouts.py --collect-only`。

原代码有缓存则复用，不能把再次启动解释为重新训练。要从头重训，应先备份并移走相应结果缓存；不要随意删除原始数据和划分。缺少的可选模型缓存会在需要拟合且相应预测不存在时重新生成。

### 各代码负责什么

| 原有代码 | 作用 |
|---|---|
| `simulate_integrated_elevator_benchmark.py` | 底层排队、乘客进出、运行、登梯和站位候选、回放；直接使用默认参数不等于60场正式协议 |
| `rerun_unified_framework_60.py` | 60场正式排队物理场景、Ours、学习基线、全部消融；保留原来的入口路径站位对照，不作为正式站位成绩 |
| `evaluate_button_origin_station.py` | 正式按钮欧氏距离站位评价，布局分组交叉验证、学习基线、完整消融 |
| `build_current_paper_results.py` | 当前输入协议的跨门距、训练数据比例、严格消融、统计和原版绘图函数 |
| `evaluate_queue_car_count_transfer.py` | 原模型冻结，测试2/4梯 |
| `refit_queue_target_layouts.py` | 每个新布局开发集重训Ours和六类学习模型；只以耗时评价 |
| 三个 `plot_*.py` | 当前主图，输出至 `figures/` |

另外4个原有模块为源布局生成及其几何/策略依赖：
`search_manufacturer_training_layout.py`、`evaluate_manufacturer_layout_transfer.py`、
`evaluate_queue_canonical_generalization.py`、`evaluate_fixed_layout_all_strategies.py`。
用于保留源场景生成方法；其旧版完整主程序不属于本精简包支持的正式入口，相关历史模型/结果没有全部复制。当前布局评价用上述transfer、adaptation和evaluation入口。

六类学习模型：Ridge、Random Forest、HistGradientBoosting、MLP、Linear pairwise LTR、LambdaMART。实现见正式排队和站位脚本的 `fit_model` 等函数。没有新写另一套算法。

## 结果和数据索引

- 公式：[docs/MODEL.md](docs/MODEL.md)。
- 排队：`results/queue/queue_summary.csv`、`queue_paired.csv`、`queue_outcomes.csv`；包含Ours、基线和各消融。Ours=71.9467 s。
- 站位：[正式报告](results/station/REPORT.md)，`summary.csv`、`paired.csv`、`formula_folds/`、`strict_folds/`、`model_folds/`。Ours NDCG@3=0.9323、Top-1=80.92%。
- 跨门距：`results/evaluation/analysis/per_layout_summary.csv`、`spacing_transfer_summary.csv`。
- 训练量：同一analysis目录的 `training_fraction_summary.csv`，10%/20%/50%/100%，10次训练记录。
- 2/4梯冻结：`results/transfer/per_layout_summary.csv`、`summary_by_count.csv`。
- 新布局重训：`results/adaptation/weights_and_test_times.csv`、`all_policy_times.csv`。
- 原始问卷：`data/survey.csv`；候选源表：`data/station/source_terms.csv`。
- 布局库：`data/queue/counterfactual_bank.csv`；现实尺寸元数据：`data/layout_sources.json`。
- 划分：`data/splits/station/`（布局分组5折）、`data/splits/queue/training/`（120场训练ID）、`fractions/`（训练比例子集）。

主实验为3梯、3.0226 m门中心距，150场训练池中每次120场训练，60场独立测试，重复10次。跨门距共用相同60组客流，不能算300组独立客流。站位为38布局、76场景、354可达候选，重复10次5折按布局分组。

排队当前只采用**目标楼层总耗时**；原始明细和部分历史输出仍有社交暴露列及其平局逻辑，这是保留原实验实现，不作为当前主评价，也没有为了文件整理重训。站位NDCG@3、Top-1用于评价问卷偏好匹配，不等同于真实乘客体验试验。

## 现实布局依据

详细页码和尺寸推导：[docs/LAYOUT_REFERENCES.md](docs/LAYOUT_REFERENCES.md)。PDF仍在原项目，不重复保存。

| 厂家 | 原文链接 | 本地PDF |
|---|---|---|
| KONE | [规划资料](https://www.kone.ee/Images/KONE%20MonoSpace%204%20DX%20Core%20and%20Pro%20planning%20guide_tcm142-142190.pdf) | `/media/wenke/SanDisk/elevator/manufacturer_layout_transfer_results_v1/sources/kone_monospace_planning.pdf` |
| Otis | [Gen2资料](https://assets.otiscreate.com/iaastorage/ProductDirectory/Translation/Brochure/CL_39/P_77/Gen2_Brochure_taiwann.pdf) | `/media/wenke/SanDisk/elevator/manufacturer_layout_transfer_results_v1/sources/otis_gen2_taiwan.pdf` |
| Mitsubishi | [Diamond-Trac资料](https://www.mitsubishielevator.com/uploads/files/pdf/elevators/machine-room-less/2015_DT_brochure.pdf) | `/media/wenke/SanDisk/elevator/manufacturer_layout_transfer_results_v1/sources/mitsubishi_diamond_trac.pdf` |

3.0226 m是三菱并列图几何推导，不是门间净空或通用标准。KONE/Otis的0.2 m隔墙是仿真假设；参考几何不等于复现厂家容量或整套运行参数。

## 整合验证和恢复

已执行的验证见 [docs/VALIDATION.md](docs/VALIDATION.md)，不是仅查看文件存在。未重训全部模型或重跑全部物理场景，未执行哈希验证。

本次整合前代码及移出缓存：`/media/wenke/SanDisk/eleva_before_merge_20261202`。
前一轮冗余备份：`/media/wenke/SanDisk/eleva_redundant_backup_20261202`。
原项目 `/media/wenke/SanDisk/elevator` 未修改。备份在eleva外，不计入当前约49 MB。
