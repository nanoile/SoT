# SoT

**S**ingle **o**bject **T**racking benchmark comparing three representative trackers on LaSOT.

| | OSTrack | SiamRPN++ | LightTrack |
|---|:---:|:---:|:---:|
| Paradigm | Transformer | Siamese + RPN | Lightweight NAS |
| Backbone | ViT-Base (MAE) | ResNet-50 | MobileNetV2-NAS |
| Params | 92.1 M | 54.0 M | 7.0 M |
| FPS (3090) | 56 | 35 | ~120 |

## Results (LaSOT airplane subset, 20 seq)

| Tracker | Success AUC | Precision@20px |
|---------|:-----------:|:----------------:|
| **OSTrack** | **0.846** | **0.982** |
| LightTrack | 0.722 | 0.797 |
| SiamRPN++ | 0.604 | 0.681 |

> Evaluated on the **airplane** category (20 sequences) currently available locally. Full LaSOT Protocol-II uses 280 test sequences — see [RESULT.md](RESULT.md) for details and per-sequence breakdown.

### Figures

| Figure | Path |
|--------|------|
| Success & Precision plots | [results/figures/success_precision.png](results/figures/success_precision.png) |
| Attribute radar chart | [results/figures/attribute_radar.png](results/figures/attribute_radar.png) |
| Accuracy vs efficiency | [results/figures/tradeoff_bubble.png](results/figures/tradeoff_bubble.png) |
| Qualitative comparison | [results/figures/qualitative/](results/figures/qualitative/) |

## Reproduction

### Requirements

- Ubuntu 20.04+, CUDA 11.8+, Python 3.10+
- 4× GPU recommended for OSTrack inference
- ~250 GB disk for full LaSOT (subset runs on ~3 GB)

### Setup

```bash
git clone git@github.com:nanoile/SoT.git && cd SoT

# Clone OSTrack / LightTrack / PySOT and install deps
bash scripts/00_setup_all.sh

# Download LaSOT & pretrained weights (see script output for mirrors)
bash scripts/04_download_data.sh
bash scripts/05_download_weights.sh
```

### Evaluate on LaSOT

```bash
export PYTHON=/path/to/your/python   # PyTorch 2.x + CUDA
bash scripts/run_lasot_full_pipeline.sh
```

This runs inference for all three trackers (4-GPU OSTrack) and generates figures under `results/figures/`.

To regenerate plots from existing `.txt` results:

```bash
python scripts/generate_report_figures.py
```

### Upstream repositories

| Tracker | Repository |
|---------|------------|
| OSTrack | [botp/OSTrack](https://github.com/botp/OSTrack) |
| SiamRPN++ | [STVision/PySOT](https://github.com/STVision/PySOT) |
| LightTrack | [thuhcsi/LightTrack](https://github.com/thuhcsi/LightTrack) |

## Project layout

```
SoT/
├── README.md
├── RESULT.md              # Full metrics & analysis
├── scripts/                 # Setup, eval, visualization
│   ├── run_lasot_full_pipeline.sh
│   ├── generate_report_figures.py
│   └── ...
└── results/
    ├── figures/             # Paper-ready plots (PNG/PDF)
    └── metrics/             # lasot_summary.json, lasot_curves.json
```

## Citation

If you use this benchmark setup, please cite the original tracker papers:

```bibtex
@inproceedings{ye2022ostrack,
  title={Joint Feature Learning and Relation Modeling for Tracking: A One-Stream Framework},
  author={Ye, Botao and others},
  booktitle={ECCV},
  year={2022}
}

@inproceedings{li2019siamrpnpp,
  title={SiamRPN++: Evolution of Siamese Visual Tracking with Very Deep Networks},
  author={Li, Bo and others},
  booktitle={CVPR},
  year={2019}
}

@inproceedings{yan2021lighttrack,
  title={LightTrack: Finding Lightweight Neural Networks for Object Tracking via One-Shot Architecture Search},
  author={Yan, Zheng and others},
  booktitle={CVPR},
  year={2021}
}
```

## License

Code in `scripts/` is released under MIT. Tracker implementations and weights follow their respective upstream licenses.
