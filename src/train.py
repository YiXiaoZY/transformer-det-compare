# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics import RTDETR, YOLO

from src.device import build_train_options, gpu_info, resolve_device
from src.utils import ensure_dir, load_config, project_root, save_json


def _resolve_data_yaml(data_yaml: str) -> str:
    p = Path(data_yaml)
    if p.exists():
        return str(p.resolve())
    return data_yaml


def _log_device(prefix: str = "") -> None:
    info = gpu_info()
    if info["available"]:
        print(
            f"{prefix}[GPU] {info['name']} | {info['memory_gb']} GB | "
            f"PyTorch {info['torch']} cu{info['cuda']}"
        )
    else:
        print(f"{prefix}[CPU] 未检测到 CUDA，将使用 CPU（较慢）")
        print("      请安装 GPU 版 PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")


def _train(model, cfg: dict[str, Any], model_key: str, name: str) -> dict[str, Any]:
    tcfg = cfg["train"]
    data = _resolve_data_yaml(cfg["data"]["yaml"])
    opts = build_train_options(tcfg, model_key)

    _log_device("[Train] ")
    print(f"[Train] model={model_key} device={opts['device']} batch={opts['batch']} amp={opts['amp']}")

    train_kwargs = {
        "data": data,
        "epochs": tcfg["epochs"],
        "imgsz": tcfg["imgsz"],
        "batch": opts["batch"],
        "device": opts["device"],
        "workers": opts["workers"],
        "seed": tcfg["seed"],
        "patience": tcfg["patience"],
        "project": str(project_root() / tcfg["project"]),
        "name": name,
        "exist_ok": True,
        "verbose": True,
        "amp": opts["amp"],
        "cache": opts["cache"],
    }
    if opts.get("compile"):
        train_kwargs["compile"] = True

    results = model.train(**train_kwargs)

    best = Path(results.save_dir) / "weights" / "best.pt"
    mcfg = cfg["models"][model_key]
    out = {
        "model_key": model_key,
        "label": mcfg["label"],
        "type": mcfg["type"],
        "weights": str(best.resolve()),
        "save_dir": str(Path(results.save_dir).resolve()),
        "device": str(opts["device"]),
        "batch": opts["batch"],
        "amp": opts["amp"],
    }
    save_json(out, project_root() / "results" / f"{model_key}_train_meta.json")
    return out


def train_yolo(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    return _train(YOLO(cfg["models"]["yolo"]["name"]), cfg, "yolo", "yolov8n")


def train_rtdetr(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    return _train(RTDETR(cfg["models"]["rtdetr"]["name"]), cfg, "rtdetr", "rtdetr-l")


def train_all(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    ensure_dir(project_root() / "results")
    return [train_yolo(cfg), train_rtdetr(cfg)]
