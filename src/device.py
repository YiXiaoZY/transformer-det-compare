# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any

import torch


def cuda_available() -> bool:
    return torch.cuda.is_available()


def resolve_device(config_device: str | int | None = "auto") -> str | int:
    """解析训练/推理设备。config 可为 auto / 0 / cuda:0 / cpu。"""
    if config_device is None:
        config_device = "auto"

    text = str(config_device).strip().lower()
    if text in ("", "auto", "null", "none"):
        return 0 if cuda_available() else "cpu"
    if text == "cpu":
        return "cpu"
    if text.isdigit():
        return int(text)
    return config_device


def configure_cuda_runtime() -> None:
    """启用常见 CUDA 加速选项。"""
    if not cuda_available():
        return
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True


def gpu_info() -> dict[str, Any]:
    if not cuda_available():
        return {
            "available": False,
            "device": "cpu",
            "name": None,
            "memory_gb": None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    idx = 0
    props = torch.cuda.get_device_properties(idx)
    return {
        "available": True,
        "device": idx,
        "name": torch.cuda.get_device_name(idx),
        "memory_gb": round(props.total_memory / (1024**3), 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def suggest_batch(base_batch: int, model_key: str, device: str | int) -> int:
    """根据 GPU 显存对 batch 做简单建议。"""
    if str(device) == "cpu":
        return max(2, base_batch // 2)

    info = gpu_info()
    mem = info.get("memory_gb") or 8
    if model_key == "rtdetr":
        if mem >= 12:
            return min(16, base_batch)
        if mem >= 8:
            return min(8, base_batch)
        return 4
    # yolo
    if mem >= 12:
        return max(base_batch, 32)
    if mem >= 8:
        return max(base_batch, 16)
    return base_batch


def build_train_options(tcfg: dict[str, Any], model_key: str) -> dict[str, Any]:
    device = resolve_device(tcfg.get("device", "auto"))
    configure_cuda_runtime()
    use_gpu = str(device) != "cpu"
    batch = suggest_batch(int(tcfg.get("batch", 8)), model_key, device)
    if model_key == "rtdetr":
        batch = max(4, batch // 2)

    opts = {
        "device": device,
        "batch": batch,
        "workers": int(tcfg.get("workers", 4)),
        "amp": bool(tcfg.get("amp", True)) and use_gpu,
        "cache": tcfg.get("cache", "disk") if use_gpu else False,
    }
    if tcfg.get("compile") and use_gpu and hasattr(torch, "compile"):
        opts["compile"] = True
    return opts
