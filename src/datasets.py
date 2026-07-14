# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils import load_config, project_root


def resolve_dataset_image_dir(cfg: dict[str, Any] | None = None) -> Path:
    """从 Ultralytics 数据集配置解析图片目录（必要时自动下载）。"""
    cfg = cfg or load_config()
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(cfg["data"]["yaml"], autodownload=True)
    base = Path(data["path"])

    for key in ("val", "train", "test"):
        split = data.get(key)
        if not split:
            continue
        split_path = Path(split)
        if not split_path.is_absolute():
            split_path = base / split_path
        if split_path.is_dir():
            return split_path

    raise FileNotFoundError(f"数据集中未找到图片目录: {data}")


def collect_benchmark_images(cfg: dict[str, Any] | None = None, limit: int = 20) -> list[Path]:
    cfg = cfg or load_config()
    bcfg = cfg.get("benchmark", {})

    # 1. 用户指定目录
    if bcfg.get("sample_dir"):
        root = Path(bcfg["sample_dir"])
        if root.is_dir():
            imgs = sorted(root.glob("*.jpg")) + sorted(root.glob("*.png"))
            if imgs:
                return imgs[:limit]

    # 2. Ultralytics 数据集 yaml（与训练/评估一致）
    try:
        img_dir = resolve_dataset_image_dir(cfg)
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        if imgs:
            return imgs[:limit]
    except Exception:
        pass

    # 3. 常见缓存路径
    for c in (
        project_root() / "datasets" / "coco128" / "images" / "train2017",
        Path.home() / "datasets" / "coco128" / "images" / "train2017",
        Path("D:/yolov5/datasets/coco128/images/train2017"),
    ):
        if c.is_dir():
            imgs = sorted(c.glob("*.jpg"))
            if imgs:
                return imgs[:limit]

    # 4. 训练产物兜底（batch 可视化图）
    for name in ("yolov8n", "rtdetr-l"):
        run_dir = project_root() / "runs" / "train" / name
        if run_dir.is_dir():
            imgs = sorted(run_dir.glob("val_batch*_pred.jpg")) or sorted(
                run_dir.glob("train_batch*.jpg")
            )
            if imgs:
                return imgs[: min(5, limit)]

    raise FileNotFoundError(
        "未找到 benchmark 图片。可设置 config.yaml -> benchmark.sample_dir，"
        "或确认 coco128 数据集可访问。"
    )
