# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import RTDETR, YOLO

from src.device import configure_cuda_runtime, resolve_device
from src.utils import ensure_dir, load_config, project_root, save_json


def _load_model(model_key: str, weights: str):
    if model_key == "yolo":
        return YOLO(weights)
    if model_key == "rtdetr":
        return RTDETR(weights)
    raise ValueError(f"unknown model_key: {model_key}")


def evaluate_model(
    model_key: str,
    weights: str,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    data = cfg["data"]["yaml"]
    tcfg = cfg["train"]
    mcfg = cfg["models"][model_key]

    configure_cuda_runtime()
    device = resolve_device(tcfg.get("device", "auto"))

    model = _load_model(model_key, weights)
    metrics = model.val(
        data=data,
        imgsz=tcfg["imgsz"],
        batch=tcfg["batch"],
        device=device,
        split="val",
        verbose=False,
        half=str(device) != "cpu",
    )

    box = metrics.box
    result = {
        "model_key": model_key,
        "label": mcfg["label"],
        "type": mcfg["type"],
        "weights": str(Path(weights).resolve()),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "params_m": _count_params_m(model),
    }
    return result


def _count_params_m(model) -> float:
    try:
        n = sum(p.numel() for p in model.model.parameters())
        return round(n / 1e6, 2)
    except Exception:
        return 0.0


def evaluate_from_meta(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    ensure_dir(project_root() / "results")
    results = []
    for key in ("yolo", "rtdetr"):
        meta_path = project_root() / "results" / f"{key}_train_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"缺少 {meta_path.name}，请先运行: python scripts/train.py --model {key}"
            )
        import json

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        results.append(evaluate_model(key, meta["weights"], cfg))

    save_json({"models": results}, project_root() / "results" / "eval_metrics.json")
    return results
