# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate_from_meta, evaluate_model


def main():
    parser = argparse.ArgumentParser(description="在验证集上评估模型")
    parser.add_argument("--model", choices=["yolo", "rtdetr", "all"], default="all")
    parser.add_argument("--weights", default="", help="可选：直接指定权重路径")
    args = parser.parse_args()

    if args.weights:
        results = [evaluate_model(args.model if args.model != "all" else "yolo", args.weights)]
    else:
        results = evaluate_from_meta()

    for r in results:
        print(
            f"{r['label']}: mAP50={r['map50']:.4f}, mAP50-95={r['map50_95']:.4f}, "
            f"P={r['precision']:.4f}, R={r['recall']:.4f}"
        )


if __name__ == "__main__":
    main()
