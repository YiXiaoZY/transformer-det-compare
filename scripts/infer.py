# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import RTDETR, YOLO


def main():
    parser = argparse.ArgumentParser(description="单张图片推理可视化")
    parser.add_argument("--model", choices=["yolo", "rtdetr"], required=True)
    parser.add_argument("--weights", required=True, help="模型权重 .pt")
    parser.add_argument("--source", required=True, help="图片/文件夹/视频路径")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save-dir", default="results/infer")
    args = parser.parse_args()

    model = YOLO(args.weights) if args.model == "yolo" else RTDETR(args.weights)
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        save=True,
        project=str(out),
        name=args.model,
        exist_ok=True,
        verbose=True,
    )
    print(f"[OK] 结果保存在 {out / args.model}")


if __name__ == "__main__":
    main()
