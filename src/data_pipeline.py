"""Module 1: Leakage-free data pipeline for HAM10000 skin lesion classification.

Handles dataset path discovery, lesion-grouped stratified 70/15/15 splitting,
training-only normalization and inverse-frequency class-weight computation,
preprocessor artifact persistence, and deterministic PyTorch DataLoaders.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DX_FULL_NAMES: Dict[str, str] = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """Load YAML configuration, resolving relative paths from project root."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _seed_worker(worker_id: int) -> None:
    """Ensure deterministic NumPy/Python RNG state inside DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def discover_dataset(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Parse HAM10000_metadata.csv and map every image_id across part_1 and part_2."""
    data_cfg = cfg["data"]
    raw_dir = resolve_project_path(data_cfg["raw_dir"])
    metadata_path = raw_dir / data_cfg["metadata_file"]

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at '{metadata_path}'. "
            f"Expected HAM10000_metadata.csv and image folders inside '{raw_dir}'."
        )

    df = pd.read_csv(metadata_path)
    required_cols = {"lesion_id", "image_id", "dx"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing_cols)}")

    image_index: Dict[str, Path] = {}
    dir_counts: Dict[str, int] = {}

    for dir_name in data_cfg["image_dirs"]:
        img_dir = raw_dir / dir_name
        if not img_dir.exists():
            raise FileNotFoundError(
                f"Expected image directory not found: '{img_dir}'."
            )
        count = 0
        for file_path in img_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in VALID_IMAGE_EXTS:
                image_id = file_path.stem
                if image_id in image_index:
                    raise ValueError(
                        f"Duplicate image_id '{image_id}' found at '{file_path}' "
                        f"and '{image_index[image_id]}'."
                    )
                image_index[image_id] = file_path
                count += 1
        dir_counts[dir_name] = count

    missing_images: List[str] = []
    rel_paths: List[str] = []
    for image_id in df["image_id"].astype(str):
        img_path = image_index.get(image_id)
        if img_path is None:
            missing_images.append(image_id)
            rel_paths.append("")
        else:
            rel_paths.append(img_path.relative_to(PROJECT_ROOT).as_posix())

    if missing_images:
        preview = ", ".join(missing_images[:5])
        raise FileNotFoundError(
            f"{len(missing_images)} image(s) listed in metadata were not found in "
            f"{data_cfg['image_dirs']}. Examples: {preview}"
        )

    df = df.copy()
    df["rel_path"] = rel_paths
    return df, dir_counts


def build_class_map(df: pd.DataFrame) -> Dict[str, Any]:
    """Create deterministic class-to-index and index-to-class mappings."""
    classes = sorted(df["dx"].unique().tolist())
    label_to_idx = {dx: idx for idx, dx in enumerate(classes)}
    idx_to_label = {str(idx): dx for idx, dx in enumerate(classes)}
    full_names = {dx: DX_FULL_NAMES.get(dx, dx) for dx in classes}
    return {
        "num_classes": len(classes),
        "classes": classes,
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "full_names": full_names,
    }


def _verify_zero_leakage(
    splits: Dict[str, pd.DataFrame],
    total_rows: int,
    num_classes: int,
) -> Dict[str, Any]:
    """Assert strict lesion_id and image_id disjointness across train/val/test."""
    train_lesions = set(splits["train"]["lesion_id"])
    val_lesions = set(splits["val"]["lesion_id"])
    test_lesions = set(splits["test"]["lesion_id"])

    tv_lesion_overlap = train_lesions & val_lesions
    tt_lesion_overlap = train_lesions & test_lesions
    vt_lesion_overlap = val_lesions & test_lesions

    assert len(tv_lesion_overlap) == 0, f"Train/Val lesion leakage: {len(tv_lesion_overlap)}"
    assert len(tt_lesion_overlap) == 0, f"Train/Test lesion leakage: {len(tt_lesion_overlap)}"
    assert len(vt_lesion_overlap) == 0, f"Val/Test lesion leakage: {len(vt_lesion_overlap)}"

    train_images = set(splits["train"]["image_id"])
    val_images = set(splits["val"]["image_id"])
    test_images = set(splits["test"]["image_id"])
    assert train_images.isdisjoint(val_images), "Train/Val image_id overlap detected"
    assert train_images.isdisjoint(test_images), "Train/Test image_id overlap detected"
    assert val_images.isdisjoint(test_images), "Val/Test image_id overlap detected"

    accounted = sum(len(part) for part in splits.values())
    assert accounted == total_rows, f"Split row mismatch: {accounted} != {total_rows}"

    for split_name, part in splits.items():
        present_classes = set(part["label"].unique().tolist())
        assert len(present_classes) == num_classes, (
            f"Split '{split_name}' missing classes: "
            f"{set(range(num_classes)) - present_classes}"
        )

    return {
        "lesion_overlap_verified": True,
        "train_unique_lesions": len(train_lesions),
        "val_unique_lesions": len(val_lesions),
        "test_unique_lesions": len(test_lesions),
        "train_val_lesion_overlap": 0,
        "train_test_lesion_overlap": 0,
        "val_test_lesion_overlap": 0,
    }


def create_lesion_grouped_splits(
    df: pd.DataFrame,
    class_map: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Split dataset 70/15/15 grouped strictly by lesion_id via StratifiedGroupKFold."""
    seed = int(cfg["seed"])
    split_ratios = cfg["data"]["splits"]
    expected = (
        round(float(split_ratios["train"]), 4),
        round(float(split_ratios["val"]), 4),
        round(float(split_ratios["test"]), 4),
    )
    if expected != (0.70, 0.15, 0.15):
        raise ValueError(
            f"Expected 70/15/15 splits in config, got {expected}."
        )

    df = df.copy()
    df["label"] = df["dx"].map(class_map["label_to_idx"]).astype(int)

    # 20 stratified lesion-grouped folds give 5% per fold: 14 train / 3 val / 3 test.
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_assignments = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(df, df["label"].values, df["lesion_id"].values)
    ):
        fold_assignments[test_idx] = fold_idx

    if (fold_assignments < 0).any():
        raise RuntimeError("Some samples were not assigned to any fold.")

    df["fold"] = fold_assignments
    splits_df = {
        "train": df[df["fold"] < 14].reset_index(drop=True),
        "val": df[(df["fold"] >= 14) & (df["fold"] < 17)].reset_index(drop=True),
        "test": df[df["fold"] >= 17].reset_index(drop=True),
    }

    leakage_report = _verify_zero_leakage(
        splits_df, total_rows=len(df), num_classes=class_map["num_classes"]
    )

    records_by_split: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, part in splits_df.items():
        records_by_split[split_name] = [
            {
                "image_id": str(row.image_id),
                "lesion_id": str(row.lesion_id),
                "dx": str(row.dx),
                "label": int(row.label),
                "rel_path": str(row.rel_path),
            }
            for row in part.itertuples(index=False)
        ]

    return records_by_split, leakage_report


def compute_train_norm_stats(
    train_records: List[Dict[str, Any]],
    image_size: int,
) -> Dict[str, Any]:
    """Compute per-channel RGB mean and std strictly from training images."""
    resize_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for rec in tqdm(train_records, desc="Computing train norm stats", leave=False):
        img_path = resolve_project_path(rec["rel_path"])
        with Image.open(img_path) as img:
            tensor = resize_tf(img.convert("RGB")).to(torch.float64)
        _, h, w = tensor.shape
        channel_sum += tensor.sum(dim=(1, 2))
        channel_sq_sum += (tensor ** 2).sum(dim=(1, 2))
        total_pixels += h * w

    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - (mean ** 2)
    std = torch.sqrt(torch.clamp(var, min=1e-12))

    return {
        "mean": [round(float(x), 6) for x in mean.tolist()],
        "std": [round(float(x), 6) for x in std.tolist()],
        "image_size": int(image_size),
        "num_train_images": len(train_records),
        "computed_on": "train_split_only",
    }


def compute_train_class_weights(
    train_records: List[Dict[str, Any]],
    class_map: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute inverse-frequency balanced class weights strictly from training split."""
    num_classes = int(class_map["num_classes"])
    counts = np.zeros(num_classes, dtype=np.int64)
    for rec in train_records:
        counts[int(rec["label"])] += 1

    if (counts == 0).any():
        raise ValueError(f"Zero training samples found for a class: {counts.tolist()}")

    total_train = int(counts.sum())
    weights = total_train / (num_classes * counts.astype(np.float64))

    by_class: Dict[str, Dict[str, Any]] = {}
    for idx in range(num_classes):
        dx = class_map["idx_to_label"][str(idx)]
        by_class[dx] = {
            "label": idx,
            "train_count": int(counts[idx]),
            "weight": round(float(weights[idx]), 6),
        }

    return {
        "formula": "N_train / (num_classes * count_c)",
        "computed_on": "train_split_only",
        "total_train_images": total_train,
        "weights": [round(float(w), 6) for w in weights.tolist()],
        "by_class": by_class,
    }


def save_json(data: Any, path: Path) -> None:
    """Write formatted JSON artifact creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Any:
    """Read JSON artifact from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prepare_data_artifacts(
    config_path: str | Path = "configs/config.yaml",
    force: bool = False,
) -> Dict[str, Any]:
    """Run full Module 1 pipeline and persist preprocessor artifacts."""
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))

    prep_dir = resolve_project_path(cfg["paths"]["preprocessors_dir"])
    class_map_path = prep_dir / "class_map.json"
    split_path = prep_dir / "split_indices.json"
    norm_path = prep_dir / "norm_stats.json"
    weights_path = prep_dir / "class_weights.json"

    all_exist = all(
        p.exists() for p in (class_map_path, split_path, norm_path, weights_path)
    )
    if all_exist and not force:
        return load_preprocessors(config_path)

    df, dir_counts = discover_dataset(cfg)
    class_map = build_class_map(df)
    splits, leakage_report = create_lesion_grouped_splits(df, class_map, cfg)
    norm_stats = compute_train_norm_stats(
        splits["train"], image_size=int(cfg["data"]["image_size"])
    )
    class_weights = compute_train_class_weights(splits["train"], class_map)

    split_payload = {
        "seed": int(cfg["seed"]),
        "split_ratios": cfg["data"]["splits"],
        "total_images": len(df),
        "source_dir_counts": dir_counts,
        "leakage_check": leakage_report,
        "splits": splits,
    }

    save_json(class_map, class_map_path)
    save_json(split_payload, split_path)
    save_json(norm_stats, norm_path)
    save_json(class_weights, weights_path)

    return {
        "class_map": class_map,
        "split_indices": split_payload,
        "norm_stats": norm_stats,
        "class_weights": class_weights,
    }


def load_preprocessors(
    config_path: str | Path = "configs/config.yaml",
) -> Dict[str, Any]:
    """Load saved preprocessor artifacts from saved_models/preprocessors/."""
    cfg = load_config(config_path)
    prep_dir = resolve_project_path(cfg["paths"]["preprocessors_dir"])
    return {
        "class_map": load_json(prep_dir / "class_map.json"),
        "split_indices": load_json(prep_dir / "split_indices.json"),
        "norm_stats": load_json(prep_dir / "norm_stats.json"),
        "class_weights": load_json(prep_dir / "class_weights.json"),
    }


class HAM10000Dataset(Dataset):
    """PyTorch Dataset backed by leakage-free pre-computed split records."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img_path = resolve_project_path(rec["rel_path"])
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(rec["label"])


def get_transforms(
    norm_stats: Dict[str, Any],
    cfg: Dict[str, Any],
    is_train: bool,
) -> transforms.Compose:
    """Build deterministic transforms; augmentations are applied to training only."""
    image_size = int(cfg["data"]["image_size"])
    mean = norm_stats["mean"]
    std = norm_stats["std"]

    if is_train:
        aug = cfg["augmentation"]
        cj = aug["color_jitter"]
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=float(aug["horizontal_flip_p"])),
                transforms.RandomVerticalFlip(p=float(aug["vertical_flip_p"])),
                transforms.RandomRotation(degrees=float(aug["rotation_degrees"])),
                transforms.ColorJitter(
                    brightness=float(cj["brightness"]),
                    contrast=float(cj["contrast"]),
                    saturation=float(cj["saturation"]),
                    hue=float(cj["hue"]),
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_dataloaders(
    config_path: str | Path = "configs/config.yaml",
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    """Build train, val, and test DataLoaders along with loaded preprocessors."""
    cfg = load_config(config_path)
    preprocessors = prepare_data_artifacts(config_path=config_path, force=False)

    splits = preprocessors["split_indices"]["splits"]
    norm_stats = preprocessors["norm_stats"]

    bs = int(batch_size if batch_size is not None else cfg["training"]["batch_size"])
    nw = int(num_workers if num_workers is not None else cfg["data"]["num_workers"])
    pin_mem = bool(cfg["data"].get("pin_memory", True)) and torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))

    loaders: Dict[str, DataLoader] = {}
    for split_name in ("train", "val", "test"):
        is_train = split_name == "train"
        ds = HAM10000Dataset(
            records=splits[split_name],
            transform=get_transforms(norm_stats, cfg, is_train=is_train),
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=is_train,
            num_workers=nw,
            pin_memory=pin_mem,
            worker_init_fn=_seed_worker if nw > 0 else None,
            generator=generator if is_train else None,
            drop_last=False,
        )

    return loaders, preprocessors


def print_split_summary(
    cfg: Dict[str, Any],
    preprocessors: Dict[str, Any],
) -> None:
    """Print dataset verification, lesion_id overlap check, and class distributions."""
    class_map = preprocessors["class_map"]
    split_payload = preprocessors["split_indices"]
    norm_stats = preprocessors["norm_stats"]
    class_weights = preprocessors["class_weights"]
    splits = split_payload["splits"]
    leakage = split_payload["leakage_check"]

    print("=" * 78)
    print("HAM10000 DATA PIPELINE SUMMARY (MODULE 1)")
    print("=" * 78)
    print(f"Raw directory      : {resolve_project_path(cfg['data']['raw_dir'])}")
    print(f"Total images       : {split_payload['total_images']}")
    print(f"Image dir counts   : {split_payload['source_dir_counts']}")
    print(f"Seed               : {split_payload['seed']}")
    print("-" * 78)
    print("LESION_ID OVERLAP VERIFICATION:")
    print(f"  Unique lesions   : train={leakage['train_unique_lesions']}, "
          f"val={leakage['val_unique_lesions']}, test={leakage['test_unique_lesions']}")
    print(f"  Train ^ Val      : {leakage['train_val_lesion_overlap']} (asserted 0)")
    print(f"  Train ^ Test     : {leakage['train_test_lesion_overlap']} (asserted 0)")
    print(f"  Val   ^ Test     : {leakage['val_test_lesion_overlap']} (asserted 0)")
    print("-" * 78)

    classes = class_map["classes"]
    header = f"{'Class':<8} {'Train (n / %)':>18} {'Val (n / %)':>18} {'Test (n / %)':>18} {'Train Weight':>14}"
    print("CLASS DISTRIBUTIONS:")
    print(header)
    print("-" * len(header))

    totals = {s: len(splits[s]) for s in ("train", "val", "test")}
    for dx in classes:
        cells = []
        for s in ("train", "val", "test"):
            cnt = sum(1 for r in splits[s] if r["dx"] == dx)
            pct = 100.0 * cnt / max(totals[s], 1)
            cells.append(f"{cnt:4d} ({pct:5.2f}%)")
        w = class_weights["by_class"][dx]["weight"]
        print(f"{dx:<8} {cells[0]:>18} {cells[1]:>18} {cells[2]:>18} {w:>14.4f}")

    print("-" * len(header))
    total_all = max(sum(totals.values()), 1)
    total_cells = [
        f"{totals[s]} ({100 * totals[s] / total_all:.1f}%)"
        for s in ("train", "val", "test")
    ]
    print(
        f"{'TOTAL':<8} "
        f"{total_cells[0]:>18} "
        f"{total_cells[1]:>18} "
        f"{total_cells[2]:>18}"
    )
    print("-" * 78)
    print(f"Train Norm Mean    : {norm_stats['mean']} (computed on train split only)")
    print(f"Train Norm Std     : {norm_stats['std']} (computed on train split only)")
    print(f"Artifacts saved in : {resolve_project_path(cfg['paths']['preprocessors_dir'])}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run HAM10000 leakage-free data pipeline (Module 1)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite saved preprocessor artifacts.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    preprocessors = prepare_data_artifacts(config_path=args.config, force=args.force)
    print_split_summary(cfg, preprocessors)


if __name__ == "__main__":
    main()
