"""Export the ConvNeXtV2 license-plate type classifier checkpoint to ONNX."""

from __future__ import annotations

from pathlib import Path

import torch


MODEL_NAME = "convnextv2_femto"
NUM_CLASSES = 5
IMG_SIZE = 224

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "1"
CHECKPOINT_PATH = "/home/fil/thanhpt/classification-deployment/pt-to-engine/weights/convnextv2_femto_plate_best.pth"
ONNX_PATH = "model.onnx"


def normalize_state_dict(checkpoint: object) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")

    state_dict = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("model."):
            key = key[len("model.") :]
        state_dict[key] = value

    return state_dict


def build_model() -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required to export convnextv2_femto. "
            "Install it in this environment before running convert.py."
        ) from exc

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
    state_dict = normalize_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.load_state_dict(state_dict)
    model.eval()
    return model


def export_onnx() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model()
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
        dynamic_axes={
            "images": {0: "batch"},
            "output0": {0: "batch"},
        },
    )
    return ONNX_PATH


if __name__ == "__main__":
    print(export_onnx())