# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import train_all, train_rtdetr, train_yolo


def main():
    parser = argparse.ArgumentParser(description="训练 YOLOv8 或 RT-DETR")
    parser.add_argument(
        "--model",
        choices=["yolo", "rtdetr", "all"],
        default="all",
        help="选择训练的模型",
    )
    args = parser.parse_args()

    if args.model == "yolo":
        meta = train_yolo()
    elif args.model == "rtdetr":
        meta = train_rtdetr()
    else:
        metas = train_all()
        for m in metas:
            print(f"[OK] {m['label']} -> {m['weights']}")
        return

    print(f"[OK] {meta['label']} -> {meta['weights']}")


if __name__ == "__main__":
    main()
