# AIC380 Lab Assignment 3: Automated Multi-Class Skin Lesion & Melanoma Classification (HAM10000)

Modular, leakage-free PyTorch pipeline for 7-class dermatoscopic skin lesion classification on **HAM10000** (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).

## Repository Structure

```text
aic380-lab3-ham10000/
├── configs/config.yaml              # Deterministic hyperparameters, paths, and split ratios (70/15/15)
├── data/raw/                        # HAM10000_metadata.csv + HAM10000_images_part_1 & part_2 (gitignored)
├── scripts/download_ham10000.py     # Dataset downloader (kagglehub / Harvard Dataverse)
├── src/
│   ├── data_pipeline.py             # Module 1: Lesion-grouped StratifiedGroupKFold + train-only stats
│   ├── metrics.py                   # Module 3: Locked Test evaluation, plots, latency benchmarking
│   └── baselines/
│       ├── __init__.py
│       ├── models.py                # Factory for resnet50, mobilenet_v2, densenet121, efficientnet_b0
│       └── train_baselines.py       # Module 2: Weighted CrossEntropy, AMP, early stopping on Macro-F1
├── saved_models/
│   ├── preprocessors/               # class_map.json, split_indices.json, norm_stats.json, class_weights.json
│   ├── baselines/                   # *_best.pt checkpoints
│   └── weights_manifest.json        # Checkpoint metadata manifest
├── experiments/                     # lab3_baselines_table.csv, per_class_f1_breakdown.csv, plots
├── verify_reload.py                 # Standalone 5-minute viva check-off script
└── requirements.txt                 # Pinned Python dependencies
```

---

## Quickstart (Google Colab T4 GPU Training)

1. **Clone & install dependencies**:
   ```bash
   git clone <YOUR_REPO_URL>
   cd aic380-lab3-ham10000
   pip install -r requirements.txt kagglehub
   ```

2. **Download HAM10000 into `data/raw/`**:
   ```bash
   # Uses kagglehub if authenticated, otherwise falls back to Harvard Dataverse automatically
   python scripts/download_ham10000.py
   # Or force Harvard Dataverse (no API key required):
   python scripts/download_ham10000.py --source dataverse
   ```

3. **Module 1 — Data Pipeline, Leakage Check & Preprocessor Artifacts**:
   ```bash
   python src/data_pipeline.py --config configs/config.yaml
   ```
   Verifies all 10,015 images across `part_1` and `part_2`, asserts zero `lesion_id` overlap across Train/Val/Test (`70/15/15`), prints per-split class distributions, and writes `saved_models/preprocessors/*.json`.

4. **Module 2 — Train All 4 ImageNet Baselines (with automatic CUDA AMP)**:
   ```bash
   python src/baselines/train_baselines.py --config configs/config.yaml
   ```
   Trains `resnet50`, `mobilenet_v2`, `densenet121`, and `efficientnet_b0` under identical settings (`seed=42`, `AdamW lr=1e-4`, `ReduceLROnPlateau`, class-weighted `CrossEntropyLoss`, early stopping patience `5` on Validation Macro-F1). Saves best `.pt` checkpoints, `saved_models/weights_manifest.json`, and `experiments/learning_curves_*.png`.

   *(Optional single-model run: `python src/baselines/train_baselines.py --models resnet50 mobilenet_v2`)*

5. **Module 3 — Locked Held-Out Test Evaluation & Benchmarking**:
   ```bash
   python src/metrics.py --config configs/config.yaml
   ```
   Outputs:
   - `experiments/lab3_baselines_table.csv` (Accuracy, Macro/Weighted Precision & Recall, Macro-F1, OvR ROC-AUC, OvR PR-AUC, Parameter Count (M), Inference Latency ms/sample)
   - `experiments/per_class_f1_breakdown.csv`
   - `experiments/confusion_matrix_<model>_raw.png` and `experiments/confusion_matrix_<model>_normalized.png`

---

## Local Live Viva Check-Off (`verify_reload.py`)

After copying `saved_models/` (and `experiments/`) from Colab back into your local repository:

```powershell
# Activate the local CPU .venv
.\.venv\Scripts\Activate.ps1

# Verify all 4 checkpoints reload cleanly and pass Test-set batch inference
python verify_reload.py --config configs/config.yaml
```
