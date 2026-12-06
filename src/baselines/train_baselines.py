"""Module 2: Unified training loop for the 4 HAM10000 baseline models.

Trains resnet50, mobilenet_v2, densenet121, and efficientnet_b0 under identical
deterministic settings with class-weighted CrossEntropyLoss, AdamW,
ReduceLROnPlateau, early stopping on Validation Macro-F1, learning curve plots,
and auto-generated saved_models/weights_manifest.json.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.models import (  # noqa: E402
    SUPPORTED_BASELINES,
    build_baseline_model,
    count_parameters,
    extract_backbone_features,
    get_checkpoint_filename,
    get_classifier_head,
)
from src.data_pipeline import (  # noqa: E402
    HAM10000Dataset,
    build_dataloaders,
    get_transforms,
    load_config,
    load_json,
    resolve_project_path,
    save_json,
    set_seed,
)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    desc: str = "",
) -> Tuple[float, float]:
    """Execute one train or eval epoch and return (mean_loss, macro_f1)."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    context = torch.enable_grad() if is_train else torch.inference_mode()
    with context:
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    mean_loss = total_loss / max(total_samples, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return mean_loss, macro_f1


def plot_learning_curves(
    history_df: pd.DataFrame,
    arch_name: str,
    best_epoch: int,
    output_path: Path,
) -> None:
    """Plot Train/Val Loss and Train/Val Macro-F1 curves for a single baseline."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = history_df["epoch"]

    axes[0].plot(epochs, history_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", label="Val Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{arch_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_df["train_macro_f1"], marker="o", label="Train Macro-F1")
    axes[1].plot(epochs, history_df["val_macro_f1"], marker="s", label="Val Macro-F1")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{arch_name} - Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"Learning Curves: {arch_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_combined_learning_curves(
    histories: Dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    """Plot Validation Loss and Validation Macro-F1 comparison across baselines."""
    if not histories:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for arch_name, df in histories.items():
        axes[0].plot(df["epoch"], df["val_loss"], marker="o", markersize=3, label=arch_name)
        axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", markersize=3, label=arch_name)

    axes[0].set_title("Validation Loss Across Baselines")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Macro-F1 Across Baselines")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("HAM10000 Baselines Validation Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def _extract_cached_feature_loaders(
    model: nn.Module,
    arch_name: str,
    cfg: Dict[str, Any],
    preprocessors: Dict[str, Any],
    device: torch.device,
) -> Dict[str, DataLoader]:
    """Run one frozen backbone pass over Train/Val to cache 1D features in RAM."""
    model.eval()
    splits = preprocessors["split_indices"]["splits"]
    norm_stats = preprocessors["norm_stats"]
    eval_tf = get_transforms(norm_stats, cfg, is_train=False)

    bs = int(cfg["training"]["batch_size"])
    nw = int(cfg["data"]["num_workers"])
    pin_mem = bool(cfg["data"].get("pin_memory", True)) and torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))

    feature_loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val"):
        ds = HAM10000Dataset(records=splits[split_name], transform=eval_tf)
        img_loader = DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin_mem,
        )
        feats_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []
        for images, targets in tqdm(
            img_loader, desc=f"{arch_name} [Extract {split_name}]", leave=False
        ):
            images = images.to(device, non_blocking=True)
            feats = extract_backbone_features(model, arch_name, images)
            feats_list.append(feats.cpu())
            labels_list.append(targets)

        all_feats = torch.cat(feats_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        tensor_ds = TensorDataset(all_feats, all_labels)
        is_train = split_name == "train"
        feature_loaders[split_name] = DataLoader(
            tensor_ds,
            batch_size=bs,
            shuffle=is_train,
            generator=generator if is_train else None,
        )
        print(
            f"  Cached {split_name} features for {arch_name}: "
            f"{tuple(all_feats.shape)}"
        )

    return feature_loaders


def train_single_baseline(
    arch_name: str,
    cfg: Dict[str, Any],
    loaders: Dict[str, DataLoader],
    preprocessors: Dict[str, Any],
    class_weights_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Train one baseline architecture and persist best checkpoint + curves."""
    seed = int(cfg["seed"])
    set_seed(seed)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    num_classes = int(model_cfg["num_classes"])
    dropout = float(model_cfg["dropout"])
    pretrained = bool(model_cfg["pretrained"])
    fine_tune_mode = str(model_cfg.get("fine_tune_mode", "full"))

    model = build_baseline_model(
        arch_name=arch_name,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
        fine_tune_mode=fine_tune_mode,
    ).to(device)

    total_params, trainable_params, total_params_m, trainable_params_m = count_parameters(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    trainable_iter = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_iter,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=str(train_cfg.get("scheduler_mode", "max")),
        factor=float(train_cfg.get("scheduler_factor", 0.5)),
        patience=int(train_cfg.get("scheduler_patience", 2)),
    )

    max_epochs = int(train_cfg["max_epochs"])
    es_patience = int(train_cfg["early_stopping_patience"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    baselines_dir = resolve_project_path(cfg["paths"]["baselines_dir"])
    baselines_dir.mkdir(parents=True, exist_ok=True)
    ckpt_filename = get_checkpoint_filename(arch_name, cfg)
    ckpt_path = baselines_dir / ckpt_filename

    experiments_dir = resolve_project_path(cfg["paths"]["experiments_dir"])
    experiments_dir.mkdir(parents=True, exist_ok=True)

    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history_rows: List[Dict[str, Any]] = []

    print(f"\n{'=' * 72}")
    print(
        f"Training Baseline: {arch_name} | Mode: {fine_tune_mode} | "
        f"Params: {trainable_params_m:.3f}M / {total_params_m:.3f}M | "
        f"Device: {device} | AMP: {use_amp}"
    )
    print(f"{'=' * 72}")

    if fine_tune_mode == "frozen_head":
        active_module = get_classifier_head(model, arch_name)
        active_loaders = _extract_cached_feature_loaders(
            model=model,
            arch_name=arch_name,
            cfg=cfg,
            preprocessors=preprocessors,
            device=device,
        )
    else:
        active_module = model
        active_loaders = loaders

    for epoch in range(1, max_epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_f1 = run_epoch(
            active_module,
            active_loaders["train"],
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            desc=f"{arch_name} E{epoch:02d} [Train]",
        )
        val_loss, val_f1 = run_epoch(
            active_module,
            active_loaders["val"],
            criterion,
            device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
            desc=f"{arch_name} E{epoch:02d} [Val]  ",
        )

        scheduler.step(val_f1)

        history_rows.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_macro_f1": round(train_f1, 6),
                "val_macro_f1": round(val_f1, 6),
            }
        )

        improved = val_f1 > best_val_macro_f1
        if improved:
            best_val_macro_f1 = val_f1
            best_epoch = epoch
            best_val_loss = val_loss
            patience_counter = 0

            # Keep checkpoint payload restricted to primitives + tensors for weights_only=True.
            payload = {
                "model_name": str(arch_name),
                "num_classes": int(num_classes),
                "dropout": float(dropout),
                "fine_tune_mode": str(fine_tune_mode),
                "best_epoch": int(best_epoch),
                "best_val_macro_f1": float(best_val_macro_f1),
                "best_val_loss": float(best_val_loss),
                "total_params": int(total_params),
                "trainable_params": int(trainable_params),
                "total_params_M": float(total_params_m),
                "trainable_params_M": float(trainable_params_m),
                "seed": int(seed),
                "model_state_dict": model.state_dict(),
            }
            tmp_ckpt_path = ckpt_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_ckpt_path)
            os.replace(tmp_ckpt_path, ckpt_path)
            marker = " *BEST*"
        else:
            patience_counter += 1
            marker = f" (patience {patience_counter}/{es_patience})"

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | LR={current_lr:.2e} | "
            f"Train Loss={train_loss:.4f} F1={train_f1:.4f} | "
            f"Val Loss={val_loss:.4f} F1={val_f1:.4f}{marker}"
        )

        if patience_counter >= es_patience:
            print(f"Early stopping triggered for {arch_name} at epoch {epoch}.")
            break

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(experiments_dir / f"history_{arch_name}.csv", index=False)

    plot_learning_curves(
        history_df=history_df,
        arch_name=arch_name,
        best_epoch=best_epoch,
        output_path=experiments_dir / f"learning_curves_{arch_name}.png",
    )

    file_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 4)
    manifest_entry = {
        "model_name": arch_name,
        "filename": ckpt_filename,
        "path": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "fine_tune_mode": fine_tune_mode,
        "total_params_M": round(total_params_m, 4),
        "trainable_params_M": round(trainable_params_m, 4),
        "file_size_MB": file_size_mb,
        "framework": "PyTorch",
        "best_val_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 6),
    }
    return manifest_entry, history_df


def update_weights_manifest(
    manifest_path: Path,
    new_entries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge trained baseline entries into saved_models/weights_manifest.json."""
    existing_models: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        old = load_json(manifest_path)
        for item in old.get("models", []):
            existing_models[item["model_name"]] = item

    for entry in new_entries:
        existing_models[entry["model_name"]] = entry

    ordered = [
        existing_models[name]
        for name in SUPPORTED_BASELINES
        if name in existing_models
    ]
    manifest = {
        "framework": "PyTorch",
        "num_models": len(ordered),
        "models": ordered,
    }
    save_json(manifest, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train all 4 HAM10000 baseline models (Module 2)."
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
        help="Optional subset of baseline architectures to train.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, preprocessors = build_dataloaders(config_path=args.config)

    weights_list = preprocessors["class_weights"]["weights"]
    class_weights_tensor = torch.tensor(weights_list, dtype=torch.float32)

    target_models = args.models if args.models else list(cfg["model"]["baselines"])
    manifest_path = resolve_project_path(cfg["paths"]["weights_manifest"])
    manifest: Dict[str, Any] = {"framework": "PyTorch", "num_models": 0, "models": []}
    histories: Dict[str, pd.DataFrame] = {}

    for arch_name in target_models:
        entry, hist_df = train_single_baseline(
            arch_name=arch_name,
            cfg=cfg,
            loaders=loaders,
            preprocessors=preprocessors,
            class_weights_tensor=class_weights_tensor,
            device=device,
        )
        manifest = update_weights_manifest(manifest_path, [entry])
        histories[arch_name] = hist_df

    experiments_dir = resolve_project_path(cfg["paths"]["experiments_dir"])
    plot_combined_learning_curves(
        histories, experiments_dir / "learning_curves_all_baselines.png"
    )

    print("\nTraining complete. Weights manifest updated at:", manifest_path)
    for item in manifest["models"]:
        print(
            f"  - {item['model_name']:<16} | {item['filename']:<24} | "
            f"Trainable={item['trainable_params_M']:>5.2f}M / {item['total_params_M']:>5.2f}M | "
            f"{item['file_size_MB']:>6.2f} MB | "
            f"Best Epoch={item['best_val_epoch']:02d} | Val Macro-F1={item['best_val_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
