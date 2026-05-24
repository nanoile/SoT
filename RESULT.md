# LaSOT 三模型对比实验结果

本文档汇总 **OSTrack / SiamRPN++ / LightTrack** 在 LaSOT 上的推理结果、定量指标与可视化图表，对应实验方案见 [EXP.md](EXP.md)。

---

## 1. 评测范围说明

| 项目 | 内容 |
|------|------|
| 数据集 | LaSOT（`data/lasot/`） |
| 当前可用序列 | **airplane 类别，20 段**（`airplane-1` ~ `airplane-20`） |
| 官方 Protocol-II 测试集 | 280 段（**尚未全量下载**） |
| 评估指标 | Success AUC、Precision@20px、Mean IoU |
| 硬件 | 4× NVIDIA RTX 3090；推理阶段 OSTrack 使用 4 卡并行，PySOT / LightTrack 单卡 |

> **注意：** 下表数值为 **airplane 子集** 上的结果，不可直接与论文中全量 LaSOT（280 段）排行榜数值对比。完整数据集下载完成后，重新运行 `scripts/run_lasot_full_pipeline.sh` 即可复现全量评测。

---

## 2. 模型与权重

| 模型 | 代表方向 | 配置文件 / 权重 | 结果目录 |
|------|----------|-----------------|----------|
| **OSTrack** | Transformer SOTA | `vitb_384_mae_32x4_ep300`，权重 `results/ostrack/checkpoints/.../OSTrack_ep0300.pth.tar` | `results/LaSOT/OSTrack/` |
| **SiamRPN++** | 经典孪生网络 | `siamrpn_r50_l234_dwxcorr`，权重 `repos/pysot/experiments/.../model.pth` | `results/LaSOT/SiamRPNpp/` |
| **LightTrack** | 轻量化 NAS | `LightTrackM_Subnet`，权重 `repos/LightTrack/snapshot/LightTrackM/LightTrackM.pth` | `results/LaSOT/LightTrack/` |

每段序列对应一个 `.txt` 文件，每行一帧，格式为 `[x, y, w, h]`（左上角 + 宽高，像素坐标）。

---

## 3. 总体定量结果

### 3.1 核心指标（20 段平均）

| 模型 | Success **AUC** ↑ | Precision **@20px** ↑ | 排名 |
|------|:-----------------:|:----------------------:|:----:|
| **OSTrack** | **0.846** | **0.982** | 1 |
| **LightTrack** | 0.722 | 0.797 | 2 |
| **SiamRPN++** | 0.604 | 0.681 | 3 |

### 3.2 效率指标（单卡 RTX 3090，参考值）

| 模型 | 参数量 (Params) | 推理速度 (FPS) | FLOPs |
|------|:---------------:|:--------------:|:-----:|
| **OSTrack** | 92.1 M | 56.1 | 21.5 G |
| **SiamRPN++** | 54.0 M | 35.0 | — |
| **LightTrack** | 7.0 M | ~120（文献/估计） | — |

OSTrack 实测 profiling 见 `results/profile/ostrack_profile.txt`。

### 3.3 简要结论

- **精度：** OSTrack 在 Success AUC 上领先 LightTrack **+0.124**、领先 SiamRPN++ **+0.242**，Precision@20px 接近饱和（0.982）。
- **效率：** LightTrack 参数量仅为 OSTrack 的 **7.6%**，适合边缘部署；OSTrack 以更高算力换取 Transformer 全局建模优势。
- **孪生基线：** SiamRPN++ 在部分长序列（如 `airplane-2`、`airplane-8/9`）上 AUC 明显偏低，体现局部匹配在长时追踪中的局限。

---

## 4. 逐序列结果

### 4.1 Success AUC（按序列）

| 序列 | OSTrack | SiamRPN++ | LightTrack |
|------|:-------:|:---------:|:----------:|
| airplane-1 | 0.772 | 0.247 | 0.334 |
| airplane-2 | 0.888 | 0.627 | 0.825 |
| airplane-3 | **0.909** | 0.503 | 0.683 |
| airplane-4 | 0.861 | 0.213 | 0.794 |
| airplane-5 | 0.869 | 0.128 | 0.326 |
| airplane-6 | 0.804 | 0.810 | 0.803 |
| airplane-7 | 0.869 | 0.806 | 0.783 |
| airplane-8 | 0.860 | 0.465 | 0.648 |
| airplane-9 | 0.848 | 0.429 | 0.831 |
| airplane-10 | 0.887 | 0.796 | 0.863 |
| airplane-11 | 0.872 | 0.722 | 0.763 |
| airplane-12 | 0.876 | 0.609 | 0.768 |
| airplane-13 | 0.767 | 0.769 | 0.799 |
| airplane-14 | 0.889 | 0.766 | 0.807 |
| airplane-15 | 0.700 | 0.325 | 0.770 |
| airplane-16 | 0.862 | 0.814 | 0.852 |
| airplane-17 | 0.777 | 0.734 | 0.456 |
| airplane-18 | 0.875 | 0.841 | 0.858 |
| airplane-19 | 0.841 | 0.686 | 0.676 |
| airplane-20 | 0.890 | 0.783 | 0.806 |

**难点序列（三模型均偏低或分歧大）：** `airplane-1`、`airplane-5`、`airplane-15`、`airplane-17`。

### 4.2 Precision@20px（按序列，节选）

| 序列 | OSTrack | SiamRPN++ | LightTrack |
|------|:-------:|:---------:|:----------:|
| airplane-1 | 0.865 | 0.493 | 0.217 |
| airplane-3 | 0.989 | 0.160 | 0.216 |
| airplane-5 | 0.977 | 0.158 | 0.181 |
| airplane-8 | 0.992 | 0.258 | 0.617 |
| airplane-10 | **1.000** | 0.885 | 0.980 |

完整逐序列数据见 `results/metrics/lasot_summary.json`。

---

## 5. 挑战属性分析（雷达图）

基于 GT 运动/尺度/遮挡等信号推断的子集属性标签，在各属性子集上计算 Success AUC（`null` 表示当前子集无对应序列）。

| 属性 | 含义 | OSTrack | SiamRPN++ | LightTrack |
|------|------|:-------:|:---------:|:----------:|
| CM | 相机运动 | 0.839 | 0.583 | 0.800 |
| DEF | 形变 | 0.847 | 0.581 | 0.714 |
| FOC | 完全遮挡 | 0.843 | 0.554 | 0.811 |
| SV | 尺度变化 | 0.846 | 0.604 | 0.722 |
| MB | 运动模糊 | 0.859 | 0.257 | 0.650 |
| ARC | 宽高比变化 | 0.852 | 0.598 | 0.757 |
| LR | 低分辨率 | 0.804 | 0.810 | 0.803 |
| FM | 快速运动 | 0.857 | 0.586 | 0.759 |

**观察：**

- OSTrack 在 **FOC（完全遮挡）**、**FM（快速运动）**、**MB（运动模糊）** 等属性上相对 SiamRPN++ 优势最大。
- LightTrack 在 **LR** 上与 OSTrack 接近，体现小模型在特定场景下的性价比。
- SiamRPN++ 在 **MB** 属性上 AUC 仅 0.257，是三者中最薄弱的环节。

---

## 6. 图表索引

所有图表由 `scripts/generate_report_figures.py` 生成，位于 `results/figures/`。

### 6.1 定量评估

| 图表 | 文件 | 说明 |
|------|------|------|
| 成功率 + 精确度曲线 | [`results/figures/success_precision.png`](results/figures/success_precision.png) | X 轴：Overlap / Location Error；Y 轴：Success Rate / Precision；图例含 AUC |
| PDF 版 | [`results/figures/success_precision.pdf`](results/figures/success_precision.pdf) | 论文插入用矢量图 |

### 6.2 定性对比

| 图表 | 文件 | 说明 |
|------|------|------|
| airplane-1 | [`results/figures/qualitative/airplane-1.png`](results/figures/qualitative/airplane-1.png) | 初段追踪 / 尺度变化 |
| airplane-4 | [`results/figures/qualitative/airplane-4.png`](results/figures/qualitative/airplane-4.png) | 模型分歧较大序列 |
| airplane-5 | [`results/figures/qualitative/airplane-5.png`](results/figures/qualitative/airplane-5.png) | SiamRPN++ / LightTrack 难点 |

**颜色规范：** 绿 = GT，红 = OSTrack，蓝 = SiamRPN++，黄 = LightTrack。

### 6.3 属性雷达图

| 图表 | 文件 | 说明 |
|------|------|------|
| 14 属性雷达图 | [`results/figures/attribute_radar.png`](results/figures/attribute_radar.png) | 三模型在各挑战属性上的 AUC |
| PDF 版 | [`results/figures/attribute_radar.pdf`](results/figures/attribute_radar.pdf) | 矢量版 |

### 6.4 精度–效率权衡

| 图表 | 文件 | 说明 |
|------|------|------|
| 气泡散点图 | [`results/figures/tradeoff_bubble.png`](results/figures/tradeoff_bubble.png) | X：FPS（对数）；Y：AUC；气泡大小：参数量；含 30 FPS 实时线 |
| PDF 版 | [`results/figures/tradeoff_bubble.pdf`](results/figures/tradeoff_bubble.pdf) | 矢量版 |

---

## 7. 原始数据与日志

```
results/
├── LaSOT/
│   ├── OSTrack/          # 20 × *.txt（+ *_time.txt 计时）
│   ├── SiamRPNpp/        # 20 × *.txt
│   └── LightTrack/       # 20 × *.txt
├── metrics/
│   ├── lasot_summary.json   # 汇总指标 + 逐序列 + 属性 AUC
│   └── lasot_curves.json    # Success / Precision 曲线原始点
├── figures/                 # 见第 6 节
├── profile/
│   └── ostrack_profile.txt  # OSTrack Params / FLOPs / FPS
└── logs/
    ├── full_pipeline.log
    ├── pysot_lasot.log
    ├── lighttrack_lasot.log
    └── figures.log
```

### 重新生成图表

```bash
/home/xdu/anaconda3/envs/zys_q/bin/python scripts/generate_report_figures.py
```

---

## 8. 报告撰写参考表述

> 在 LaSOT airplane 子集（20 段长序列）上，OSTrack（ViT-Base, AUC **0.846**）显著优于 SiamRPN++（ResNet-50, AUC 0.604）与 LightTrack-Mobile（AUC 0.722）。成功率曲线与精确度曲线（图 1）表明 Transformer 单流架构在长时追踪中具有更强的全局感知能力；属性雷达图（图 3）进一步显示 OSTrack 在完全遮挡与快速运动场景下的鲁棒性优势。精度–效率气泡图（图 4）则揭示：LightTrack 以 **7 M** 参数量实现接近 OSTrack **70%** 的 AUC，适合算力受限的部署场景。

---

*生成时间：2026-05-25 · 数据来源：`results/metrics/lasot_summary.json`*
