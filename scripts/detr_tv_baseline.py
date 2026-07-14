# -*- coding: utf-8 -*-
"""
可选：TorchVision 预训练 DETR (ResNet50) 零样本推理测速。
注意：原版 DETR 训练成本高，本脚本仅用于 COCO 预训练权重的推理对比参考。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
import torchvision.transforms as T
from torchvision.models.detection import detr_resnet50, Detr_ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--score-thresh", type=float, default=0.7)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Detr_ResNet50_Weights.DEFAULT
    model = detr_resnet50(weights=weights).to(device).eval()

    transform = weights.transforms()

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(args.image)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = transform(img_rgb).to(device)

    with torch.inference_mode():
        for _ in range(args.warmup):
            model([tensor])

        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            outputs = model([tensor])
            times.append(time.perf_counter() - t0)

    scores = outputs[0]["scores"].detach().cpu()
    keep = (scores >= args.score_thresh).sum().item()
    mean_ms = sum(times) / len(times) * 1000

    out = {
        "model": "DETR-R50 (TorchVision pretrained)",
        "type": "transformer",
        "image": str(Path(args.image).resolve()),
        "latency_ms": round(mean_ms, 2),
        "fps": round(1000 / mean_ms, 2),
        "detections_above_thresh": int(keep),
        "score_thresh": args.score_thresh,
        "note": "COCO 预训练零样本推理，未在本项目数据集上微调",
    }

    out_dir = ensure_dir(ROOT / "results")
    save_json(out, out_dir / "detr_tv_baseline.json")
    print(out)


if __name__ == "__main__":
    main()
