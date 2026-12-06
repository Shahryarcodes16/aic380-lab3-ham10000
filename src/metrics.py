"""Module 3: Shared multi-metric evaluation, confusion matrices, and latency benchmarking.

Loads each saved checkpoint strictly from saved_models/baselines/, evaluates on
the locked held-out Test split, benchmarks single-sample inference latency, and
exports experiments/lab3_baselines_table.csv, per_class_f1_breakdown.csv, and
raw + normalized confusion matrix PNGs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.models import (  # noqa: E402
    SUPPORTED_BASELINES,
    count_parameters,
    get_checkpoint_filename,
    load_baseline_checkpoint,
)
from src.data_pipeline import (  # noqa: E402
    build_dataloaders,
    load_config,
    resolve_project_path,
    set_seed,
)


@torch.inference_mode()
def predict_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred, y_prob)."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, targets in tqdm(loader, desc="Evaluating test set", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)
    return y_true, y_pred, y_prob


@torch.inference_mode()
def benchmark_inference_latency(
    model: nn.Module,
    image_size: int,
    device: torch.device,
    warmup_runs: int = 10,
    num_runs: int = 100,
) -> float:
    """Measure average inference latency (ms/sample) over num_runs passes."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    for _ in range(warmup_runs):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_runs):
        _ = model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start

    return (elapsed_sec / num_runs) * 1000.0


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """Compute required multi-class classification, OvR ROC-AUC, and OvR PR-AUC."""
    labels = list(range(num_classes))
    y_true_bin = label_binarize(y_true, classes=labels)

    acc = accuracy_score(y_true, y_pred)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    ovr_roc_auc = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        average="macro",
        labels=labels,
    )
    ovr_pr_auc = average_precision_score(
        y_true_bin,
        y_prob,
        average="macro",
    )

    return {
        "Accuracy": round(float(acc), 6),
        "Macro Precision": round(float(macro_prec), 6),
        "Weighted Precision": round(float(weighted_prec), 6),
        "Macro Recall": round(float(macro_rec), 6),
        "Weighted Recall": round(float(weighted_rec), 6),
        "Macro-F1": round(float(macro_f1), 6),
        "OvR ROC-AUC": round(float(ovr_roc_auc), 6),
        "OvR PR-AUC": round(float(ovr_pr_auc), 6),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    output_path: Path,
    normalize: bool,
) -> None:
    """Save either raw count or row-normalized percentage confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        plot_data = np.divide(cm.astype(np.float64), row_sums, where=row_sums != 0)
        fmt = ".2f"
        cmap = "Blues"
    else:
        plot_data = cm
        fmt = "d"
        cmap = "Blues"

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        plot_data,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_all_baselines(
    config_path: str | Path = "configs/config.yaml",
    models_subset: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate saved baseline checkpoints on the locked held-out Test set."""
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, preprocessors = build_dataloaders(config_path=config_path)
    test_loader = loaders["test"]

    class_map = preprocessors["class_map"]
    class_names: List[str] = class_map["classes"]
    num_classes = int(class_map["num_classes"])
    image_size = int(cfg["data"]["image_size"])
    dropout = float(cfg["model"]["dropout"])

    baselines_dir = resolve_project_path(cfg["paths"]["baselines_dir"])
    experiments_dir = resolve_project_path(cfg["paths"]["experiments_dir"])
    experiments_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg.get("evaluation", {})
    warmup_runs = int(eval_cfg.get("latency_warmup_runs", 10))
    num_runs = int(eval_cfg.get("latency_num_runs", 100))

    target_models = models_subset if models_subset else list(cfg["model"]["baselines"])
    summary_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []

    for arch_name in target_models:
        ckpt_filename = get_checkpoint_filename(arch_name, cfg)
        ckpt_path = baselines_dir / ckpt_filename
        model, ckpt_meta = load_baseline_checkpoint(
            arch_name=arch_name,
            checkpoint_path=ckpt_path,
            device=device,
            num_classes=num_classes,
            dropout=dropout,
        )

        _, _, total_params_m, trainable_params_m = count_parameters(model)
        y_true, y_pred, y_prob = predict_on_loader(model, test_loader, device)
        metrics = compute_multiclass_metrics(y_true, y_pred, y_prob, num_classes)
        latency_ms = benchmark_inference_latency(
            model=model,
            image_size=image_size,
            device=device,
            warmup_runs=warmup_runs,
            num_runs=num_runs,
        )

        summary_rows.append(
            {
                "Model": arch_name,
                "Checkpoint": ckpt_filename,
                "Fine-Tune Mode": str(ckpt_meta.get("fine_tune_mode", "full")),
                "Best Val Epoch": int(ckpt_meta.get("best_epoch", -1)),
                **metrics,
                "Parameter Count (M)": round(total_params_m, 4),
                "Trainable Params (M)": round(trainable_params_m, 4),
                "Inference Latency (ms/sample)": round(latency_ms, 4),
            }
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for dx in class_names:
            cls_metrics = report[dx]
            per_class_rows.append(
                {
                    "Model": arch_name,
                    "Class": dx,
                    "Full Name": class_map["full_names"].get(dx, dx),
                    "Precision": round(float(cls_metrics["precision"]), 6),
                    "Recall": round(float(cls_metrics["recall"]), 6),
                    "F1-Score": round(float(cls_metrics["f1-score"]), 6),
                    "Support": int(cls_metrics["support"]),
                }
            )

        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        save_confusion_matrix_plot(
            cm=cm,
            class_names=class_names,
            title=f"{arch_name} - Confusion Matrix (Raw Counts)",
            output_path=experiments_dir / f"confusion_matrix_{arch_name}_raw.png",
            normalize=False,
        )
        save_confusion_matrix_plot(
            cm=cm,
            class_names=class_names,
            title=f"{arch_name} - Confusion Matrix (Row-Normalized)",
            output_path=experiments_dir / f"confusion_matrix_{arch_name}_normalized.png",
            normalize=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_csv = experiments_dir / "lab3_baselines_table.csv"
    per_class_csv = experiments_dir / "per_class_f1_breakdown.csv"
    summary_df.to_csv(summary_csv, index=False)
    per_class_df.to_csv(per_class_csv, index=False)

    print("\n" + "=" * 90)
    print("LOCKED TEST SET EVALUATION SUMMARY (MODULE 3)")
    print("=" * 90)
    print(summary_df.to_string(index=False))
    print("\nPer-class F1 breakdown saved to:", per_class_csv)
    print("Summary table saved to          :", summary_csv)
    print("=" * 90)

    return summary_df, per_class_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved HAM10000 baseline checkpoints on Test set (Module 3)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=list(SUPPORTED_BASELINES),
        help="Optional subset of baseline architectures to evaluate.",
    )
    args = parser.parse_args()

    evaluate_all_baselines(config_path=args.config, models_subset=args.models)


if __name__ == "__main__":
    main()
