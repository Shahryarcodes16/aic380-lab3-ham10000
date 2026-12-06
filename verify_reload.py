"""Standalone 5-minute viva check-off script for AIC380 Lab 3.

Reads saved_models/weights_manifest.json, cleanly reloads all 4 .pt checkpoints,
verifies parameter counts, and runs a quick test-set batch inference check.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.models import count_parameters, load_baseline_checkpoint  # noqa: E402
from src.data_pipeline import (  # noqa: E402
    build_dataloaders,
    load_config,
    load_json,
    resolve_project_path,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify checkpoint reloading and test-batch inference for all 4 baselines."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = resolve_project_path(cfg["paths"]["weights_manifest"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"weights_manifest.json not found at '{manifest_path}'. "
            "Run src/baselines/train_baselines.py first."
        )

    manifest = load_json(manifest_path)
    models_meta = manifest.get("models", [])
    if len(models_meta) != 4:
        print(
            f"[WARN] Expected 4 models in weights_manifest.json, found {len(models_meta)}."
        )

    loaders, preprocessors = build_dataloaders(config_path=args.config)
    test_loader = loaders["test"]
    class_names = preprocessors["class_map"]["classes"]
    num_classes = int(preprocessors["class_map"]["num_classes"])
    dropout = float(cfg["model"]["dropout"])

    images, targets = next(iter(test_loader))
    images_dev = images.to(device)
    targets_dev = targets.to(device)

    print("=" * 84)
    print("AIC380 LAB 3 - VIVA CHECKPOINT RELOAD & TEST BATCH VERIFICATION")
    print("=" * 84)
    print(f"Device             : {device}")
    print(f"Manifest           : {manifest_path}")
    print(f"Test batch shape   : {tuple(images.shape)} (locked Test split)")
    print(f"Classes ({num_classes})        : {class_names}")
    print("-" * 84)

    all_passed = True
    for entry in models_meta:
        arch_name = entry["model_name"]
        ckpt_path = resolve_project_path(entry["path"])
        expected_total_m = float(entry.get("total_params_M", entry.get("parameter_count_M", 0.0)))
        expected_trainable_m = float(entry.get("trainable_params_M", expected_total_m))

        model, ckpt_meta = load_baseline_checkpoint(
            arch_name=arch_name,
            checkpoint_path=ckpt_path,
            device=device,
            num_classes=num_classes,
            dropout=dropout,
        )
        _, _, actual_total_m, actual_trainable_m = count_parameters(model)
        params_match = (
            abs(actual_total_m - expected_total_m) < 1e-3
            and abs(actual_trainable_m - expected_trainable_m) < 1e-3
        )

        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(images_dev)
            if device.type == "cuda":
                torch.cuda.synchronize()
            preds = logits.argmax(dim=1)
        batch_ms = (time.perf_counter() - t0) * 1000.0

        batch_acc = float((preds == targets_dev).float().mean().item())
        status = "PASS" if (params_match and logits.shape == (images.size(0), num_classes)) else "FAIL"
        if status != "PASS":
            all_passed = False

        print(
            f"[{status}] {arch_name:<15} | File: {entry['filename']:<23} | "
            f"Params: {actual_trainable_m:.3f}M/{actual_total_m:.3f}M | "
            f"BestValF1: {entry['best_val_macro_f1']:.4f} @ E{entry['best_val_epoch']:02d} | "
            f"TestBatchAcc: {batch_acc:.3f} ({batch_ms:.1f} ms)"
        )

    print("-" * 84)
    if not all_passed or len(models_meta) == 0:
        raise SystemExit("Verification FAILED.")
    print("ALL RELOADED CHECKPOINTS VERIFIED SUCCESSFULLY.")
    print("=" * 84)


if __name__ == "__main__":
    main()
