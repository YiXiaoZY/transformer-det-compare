# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import benchmark_from_meta
from src.compare_report import generate_report
from src.evaluate import evaluate_from_meta
from src.train import train_all


def main():
    parser = argparse.ArgumentParser(description="一键：训练 -> 评估 -> 测速 -> 报告")
    parser.add_argument("--skip-train", action="store_true", help="跳过训练，使用已有权重")
    args = parser.parse_args()

    if not args.skip_train:
        print("=== 1/4 训练 YOLOv8n & RT-DETR-L ===")
        train_all()

    print("=== 2/4 验证集评估 ===")
    evaluate_from_meta()

    print("=== 3/4 推理延迟测速 ===")
    benchmark_from_meta()

    print("=== 4/4 生成对比报告 ===")
    report = generate_report()
    print(f"[DONE] {report}")


if __name__ == "__main__":
    main()
