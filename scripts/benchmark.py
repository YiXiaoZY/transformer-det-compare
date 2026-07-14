# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import benchmark_from_meta, benchmark_model


def main():
    parser = argparse.ArgumentParser(description="单帧推理延迟测速")
    parser.add_argument("--model", choices=["yolo", "rtdetr", "all"], default="all")
    parser.add_argument("--weights", default="")
    args = parser.parse_args()

    if args.weights:
        key = args.model if args.model != "all" else "yolo"
        out = benchmark_model(key, args.weights)
        print(out)
    else:
        outs = benchmark_from_meta()
        for o in outs:
            print(f"{o['model_key']}: {o['latency_ms']} ms, {o['fps']} FPS")


if __name__ == "__main__":
    main()
