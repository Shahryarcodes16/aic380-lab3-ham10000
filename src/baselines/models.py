"""Factory for 4 distinct ImageNet-pretrained CNN baselines on HAM10000."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


CHECKPOINT_FILENAMES: Dict[str, str] = {
    "resnet50": "resnet50_best.pt",
    "mobilenet_v2": "mobilenetv2_best.pt",
    "densenet121": "densenet121_best.pt",
    "efficientnet_b0": "efficientnet_b0_best.pt",
}

_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "resnet50": {
        "builder": models.resnet50,
        "weights": models.ResNet50_Weights.IMAGENET1K_V2,
        "head_attr": "fc",
        "last_block_getter": lambda m: [m.layer4, m.fc],
    },
    "mobilenet_v2": {
        "builder": models.mobilenet_v2,
        "weights": models.MobileNet_V2_Weights.IMAGENET1K_V1,
        "head_attr": "classifier",
        "last_block_getter": lambda m: [m.features[-2], m.features[-1], m.classifier],
    },
    "densenet121": {
        "builder": models.densenet121,
        "weights": models.DenseNet121_Weights.IMAGENET1K_V1,
        "head_attr": "classifier",
        "last_block_getter": lambda m: [
            m.features.denseblock4,
            m.features.norm5,
            m.classifier,
        ],
    },
    "efficientnet_b0": {
        "builder": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "head_attr": "classifier",
        "last_block_getter": lambda m: [m.features[-2], m.features[-1], m.classifier],
    },
}

SUPPORTED_BASELINES = tuple(_MODEL_REGISTRY.keys())
SUPPORTED_FINE_TUNE_MODES = ("full", "last_block")


def _extract_in_features(head_module: nn.Module) -> int:
    """Extract input feature dimension from a torchvision classification head."""
    if isinstance(head_module, nn.Linear):
        return head_module.in_features
    if isinstance(head_module, nn.Sequential):
        for layer in reversed(list(head_module)):
            if isinstance(layer, nn.Linear):
                return layer.in_features
    raise TypeError(f"Unsupported head module type: {type(head_module)}")


def get_checkpoint_filename(arch_name: str, cfg: Dict[str, Any] | None = None) -> str:
    """Return the canonical checkpoint filename for a baseline architecture."""
    if cfg is not None:
        custom = cfg.get("model", {}).get("checkpoint_names", {})
        if arch_name in custom:
            return str(custom[arch_name])
    if arch_name not in CHECKPOINT_FILENAMES:
        raise ValueError(
            f"Unknown baseline '{arch_name}'. Supported: {SUPPORTED_BASELINES}"
        )
    return CHECKPOINT_FILENAMES[arch_name]


def build_baseline_model(
    arch_name: str,
    num_classes: int = 7,
    dropout: float = 0.3,
    pretrained: bool = True,
    fine_tune_mode: str = "full",
) -> nn.Module:
    """Instantiate a torchvision baseline with a custom Dropout + Linear head."""
    if arch_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported baseline '{arch_name}'. Choose from {SUPPORTED_BASELINES}."
        )
    if fine_tune_mode not in SUPPORTED_FINE_TUNE_MODES:
        raise ValueError(
            f"Unsupported fine_tune_mode '{fine_tune_mode}'. "
            f"Choose from {SUPPORTED_FINE_TUNE_MODES}."
        )

    spec = _MODEL_REGISTRY[arch_name]
    builder: Callable[..., nn.Module] = spec["builder"]
    weights = spec["weights"] if pretrained else None
    model = builder(weights=weights)

    head_attr: str = spec["head_attr"]
    original_head = getattr(model, head_attr)
    in_features = _extract_in_features(original_head)
    custom_head = nn.Sequential(
        nn.Dropout(p=float(dropout)),
        nn.Linear(in_features, int(num_classes)),
    )
    setattr(model, head_attr, custom_head)

    if fine_tune_mode == "last_block":
        for param in model.parameters():
            param.requires_grad = False
        for mod in spec["last_block_getter"](model):
            for param in mod.parameters():
                param.requires_grad = True

    return model


def count_parameters(model: nn.Module) -> Tuple[int, int, float, float]:
    """Return (total_params, trainable_params, total_params_M, trainable_params_M)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, round(total / 1e6, 4), round(trainable / 1e6, 4)


def load_baseline_checkpoint(
    arch_name: str,
    checkpoint_path: str | Path,
    device: torch.device,
    num_classes: int = 7,
    dropout: float = 0.3,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Reload a trained baseline checkpoint cleanly with pretrained=False."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    ckpt_num_classes = int(checkpoint.get("num_classes", num_classes))
    ckpt_dropout = float(checkpoint.get("dropout", dropout))
    ckpt_ft_mode = str(checkpoint.get("fine_tune_mode", "full"))

    model = build_baseline_model(
        arch_name=arch_name,
        num_classes=ckpt_num_classes,
        dropout=ckpt_dropout,
        pretrained=False,
        fine_tune_mode=ckpt_ft_mode,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint
