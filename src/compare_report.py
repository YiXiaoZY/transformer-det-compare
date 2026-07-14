# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.utils import ensure_dir, load_config, load_json, project_root, save_json


def _try_load(path: Path) -> dict[str, Any] | None:
    return load_json(path) if path.exists() else None


def build_comparison_table(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    root = project_root() / "results"
    eval_data = _try_load(root / "eval_metrics.json")
    bench_data = _try_load(root / "benchmark_latency.json")

    if not eval_data:
        raise FileNotFoundError("缺少 results/eval_metrics.json，请先运行 evaluate.py")

    rows = []
    bench_map = {}
    if bench_data:
        for m in bench_data["models"]:
            bench_map[m["model_key"]] = m

    for m in eval_data["models"]:
        key = m["model_key"]
        row = {
            "模型": m["label"],
            "架构类型": m["type"],
            "mAP@0.5": round(m["map50"], 4),
            "mAP@0.5:0.95": round(m["map50_95"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "参数量(M)": m.get("params_m", "-"),
        }
        if key in bench_map:
            row["延迟(ms)"] = bench_map[key]["latency_ms"]
            row["FPS"] = bench_map[key]["fps"]
        rows.append(row)

    return pd.DataFrame(rows)


def plot_charts(df: pd.DataFrame, out_dir: Path) -> None:
    ensure_dir(out_dir)

    # mAP 对比
    fig, ax = plt.subplots(figsize=(8, 4))
    x = df["模型"]
    width = 0.35
    ax.bar([i - width / 2 for i in range(len(x))], df["mAP@0.5"], width, label="mAP@0.5")
    ax.bar([i + width / 2 for i in range(len(x))], df["mAP@0.5:0.95"], width, label="mAP@0.5:0.95")
    ax.set_xticks(range(len(x)))
    ax.set_xticklabels(x.tolist(), rotation=15)
    ax.set_ylabel("mAP")
    ax.set_title("YOLO vs RT-DETR 精度对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "map_compare.png", dpi=150)
    plt.close(fig)

    if "延迟(ms)" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(df["模型"], df["延迟(ms)"], color=["#4C72B0", "#DD8452"])
        ax.set_ylabel("Latency (ms)")
        ax.set_title("单帧推理延迟对比")
        fig.tight_layout()
        fig.savefig(out_dir / "latency_compare.png", dpi=150)
        plt.close(fig)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join([header, sep, *rows])


def write_markdown_report(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# Transformer 目标检测对比实验报告",
        "",
        "## 实验说明",
        "",
        "- **CNN 基线**：YOLOv8n（Ultralytics / PyTorch）",
        "- **Transformer 检测器**：RT-DETR-L（Real-Time DETR，Ultralytics / PyTorch）",
        "- 在同一数据集、相同输入分辨率下对比 **精度（mAP）** 与 **推理延迟（ms/FPS）**",
        "",
        "## 指标对比",
        "",
        _df_to_markdown_table(df),
        "",
        "## 简要结论（请根据你的实验结果补充）",
        "",
        "1. RT-DETR 作为 Transformer 检测器，通常在全局建模上更强，但参数量与延迟可能高于 YOLOv8n。",
        "2. YOLOv8n 更适合边缘端实时场景；RT-DETR 适合对精度更敏感、算力更充足的场景。",
        "3. 可将本实验作为简历项目：**PyTorch 训练 + Transformer 检测器 + 对比评估**。",
        "",
        "## 图表",
        "",
        "- `map_compare.png`",
        "- `latency_compare.png`",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_report(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    out_dir = ensure_dir(project_root() / cfg["compare"]["output_dir"])
    df = build_comparison_table(cfg)

    csv_path = out_dir / "comparison_table.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    plot_charts(df, out_dir)
    report_path = out_dir / f"{cfg['compare']['report_name']}.md"
    write_markdown_report(df, report_path)

    save_json({"table": df.to_dict(orient="records")}, out_dir / "comparison_summary.json")
    return report_path
