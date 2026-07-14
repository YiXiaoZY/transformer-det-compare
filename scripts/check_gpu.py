# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.device import gpu_info, resolve_device


def main():
    info = gpu_info()
    device = resolve_device("auto")
    print("=== GPU 环境检查 ===")
    print(f"CUDA 可用: {info['available']}")
    print(f"解析设备: {device}")
    if info["available"]:
        print(f"显卡: {info['name']}")
        print(f"显存: {info['memory_gb']} GB")
        print(f"PyTorch: {info['torch']} (CUDA {info['cuda']})")
        print("\n建议: config.yaml 中 device: auto, amp: true")
    else:
        print(f"PyTorch: {info['torch']}")
        print("\n当前为 CPU 版 PyTorch，训练会很慢。请安装 GPU 版:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")


if __name__ == "__main__":
    main()
