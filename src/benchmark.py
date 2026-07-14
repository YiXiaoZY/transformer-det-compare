# -*- coding: utf-8 -*-
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import RTDETR, YOLO

from src.datasets import collect_benchmark_images
from src.device import configure_cuda_runtime, resolve_device
from src.utils import Timer, ensure_dir, load_config, project_root, save_json


def _collect_images(cfg: dict[str, Any]) -> list[Path]:
    return collect_benchmark_images(cfg)


def _load_model(model_key: str, weights: str):
    if model_key == "yolo":
        return YOLO(weights)
    return RTDETR(weights)


def benchmark_model(
    model_key: str,
    weights: str,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    bcfg = cfg["benchmark"]
    imgs = _collect_images(cfg)
    model = _load_model(model_key, weights)

    # 选一张图做测速
    img_path = random.choice(imgs)
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"无法读取图片: {img_path}")

    configure_cuda_runtime()
    device = resolve_device(cfg["train"].get("device", "auto"))
    use_gpu = str(device) != "cpu"

    imgsz = bcfg["imgsz"]
    warmup = bcfg["warmup"]
    repeats = bcfg["repeats"]

    timer = Timer()
    predict_kwargs = {"imgsz": imgsz, "verbose": False, "device": device}
    if use_gpu:
        predict_kwargs["half"] = True

    for _ in range(warmup):
        model.predict(img, **predict_kwargs)

    for _ in range(repeats):
        timer.run(model.predict, img, **predict_kwargs)

    return {
        "model_key": model_key,
        "weights": str(Path(weights).resolve()),
        "sample_image": str(img_path.resolve()),
        "device": str(device),
        "imgsz": imgsz,
        "latency_ms": round(timer.mean_ms, 2),
        "fps": round(timer.fps, 2),
        "repeats": repeats,
    }


def benchmark_from_meta(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    ensure_dir(project_root() / "results")
    out = []
    import json

    for key in ("yolo", "rtdetr"):
        meta_path = project_root() / "results" / f"{key}_train_meta.json"
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        out.append(benchmark_model(key, meta["weights"], cfg))

    save_json({"models": out}, project_root() / "results" / "benchmark_latency.json")
    return out
