# 布局尺寸的现实参考与边界

本文件整理本地已有厂家材料，不是此次重新联网核查。门距均指**相邻电梯门中心距**，不是门之间净空，也不是走廊宽度。

原始资料在原项目：`/media/wenke/SanDisk/elevator/manufacturer_layout_transfer_results_v1/sources/`，eleva不重复复制PDF。下列sources/相对路径均相对此原项目资料目录的上级。
逐布局来源、页码、计算过程和证据等级：本项目的 `data/layout_sources.json`。

| 配置 | 中心距 m | 厂家及计算依据 | 证据边界 |
|---|---:|---|---|
| K1 | 1.8000 | KONE MonoSpace，井道宽1.600 + 隔墙0.200 | 井道宽有厂家依据，0.200 m隔墙为仿真假设 |
| K2 | 1.9500 | KONE MonoSpace，井道宽1.750 + 隔墙0.200 | 同上 |
| O1 | 2.2500 | Otis Gen2，井道宽2.050 + 隔墙0.200 | 井道宽有厂家依据，0.200 m隔墙为仿真假设 |
| M1 | 2.3876 | Mitsubishi Diamond-Trac，7 ft 6 in + 4 in | 厂家并列组图支持，英寸转米 |
| M2 | 2.6924 | Mitsubishi Diamond-Trac，8 ft 6 in + 4 in | 同上 |
| M3 | 3.0226 | Mitsubishi Diamond-Trac，9 ft 7 in + 4 in =119 in | 当前训练布局尺寸参考；并非通用电梯尺寸标准 |

## 原件索引

- KONE：`sources/kone_monospace_planning.pdf`、对应TXT、`kone_compact_dimensions.png`。PDF第5页；[原链接](https://www.kone.ee/Images/KONE%20MonoSpace%204%20DX%20Core%20and%20Pro%20planning%20guide_tcm142-142190.pdf)。
- Otis：`sources/otis_gen2_taiwan.pdf`、对应TXT、`otis_technical-11.png`、`otis_technical-12.png`。PDF第12页，印刷页21–22；[原链接](https://assets.otiscreate.com/iaastorage/ProductDirectory/Translation/Brochure/CL_39/P_77/Gen2_Brochure_taiwann.pdf)。
- Mitsubishi：`sources/mitsubishi_diamond_trac.pdf`、对应TXT、`mitsubishi_group_dimensions.png`、`mitsubishi_group_plans.png`。PDF第8–9页，印刷页13–16；[原链接](https://www.mitsubishielevator.com/uploads/files/pdf/elevators/machine-room-less/2015_DT_brochure.pdf)。

M3参考4000 lb前开门规格：井道宽9 ft 7 in，隔墙4 in；AH2=19 ft 6 in、AH3=29 ft 5 in。仿真借用其几何尺寸，**不代表仿真容量9人与该厂家4000 lb额定容量一致**。不能将尺寸参考说成复现整套厂家电梯参数。

Mitsubishi图的明确组图依据覆盖2梯、3梯。若在4梯场景中沿用其中心距，应表述为重复该几何单元的扩展仿真，不是厂家已给出相同4梯布置的证明。KONE/Otis的隔墙假设也必须在正文或补充材料中说明。

当前3梯模型在M3中心距训练，冻结后测试1.8000、1.9500、2.2500、2.3876、2.6924 m；详见 `results/evaluation/analysis/per_layout_summary.csv`。2梯/4梯的冻结和重新适配分别看 `results/transfer/` 和 `results/adaptation/`，勿把两种协议合并。
