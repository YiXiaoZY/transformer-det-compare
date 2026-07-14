# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compare_report import generate_report


def main():
    report = generate_report()
    print(f"[OK] 报告已生成: {report}")


if __name__ == "__main__":
    main()
