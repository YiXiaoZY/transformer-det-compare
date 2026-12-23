# Transformer Object Detection Comparison (YOLOv8 vs. RT-DETR)

English | [简体中文](README.zh-CN.md)

An object detection comparison project based on **PyTorch + Ultralytics**, covering:

| Model | Type | Description |
|------|------|------|
| **YOLOv8n** | CNN | Real-time detection baseline |
| **RT-DETR-L** | Transformer | Real-Time DETR, a Transformer detector |
| **DETR-R50** (optional) | Transformer | TorchVision, COCO-pretrained, for inference speed reference only |

Suitable as a resume project: **PyTorch training, Transformer detection, accuracy / latency evaluation**.

---

## Environment

```bash
cd transformer-det-compare
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Requires **Python 3.10+**. An **NVIDIA GPU + CUDA build of PyTorch** is recommended.

### GPU check (recommended before training)

```bash
python scripts/check_gpu.py
```

You should see `CUDA 可用: True` (CUDA available) and the name of your GPU (such as RTX 4060).  
In the training log, `GPU_mem` should be **greater than 0G**; `0G` means the CPU is being used.

If it reports CPU, reinstall the GPU build of PyTorch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### GPU acceleration settings (`config.yaml`)

```yaml
train:
  device: auto    # use GPU 0 automatically
  amp: true       # mixed precision, much faster
  batch: 16       # on a 4060: about 16 (YOLO) / 8 (RT-DETR)
  cache: disk     # cache the dataset to reduce I/O waits
```

---

## Quick start (full experiment)

```bash
python scripts/run_all.py
```

Steps: `train YOLO + RT-DETR` → `validation mAP` → `inference latency` → `generate report`

Outputs:

- `results/comparison_table.csv`
- `results/comparison_report.md`
- `results/map_compare.png`
- `results/latency_compare.png`

---

## Step by step

```bash
# 1. Train (coco128 by default, downloaded automatically)
python scripts/train.py --model all
python scripts/train.py --model yolo
python scripts/train.py --model rtdetr

# 2. Evaluate mAP
python scripts/evaluate.py

# 3. Benchmark speed
python scripts/benchmark.py

# 4. Generate the comparison report
python scripts/compare.py

# 5. Run inference on a single image
python scripts/infer.py --model yolo --weights runs/train/yolov8n/weights/best.pt --source path/to.jpg

# 6. (Optional) Benchmark the pretrained TorchVision DETR
python scripts/detr_tv_baseline.py --image path/to.jpg
```

---

## Configuration

Edit `config.yaml`:

```yaml
train:
  epochs: 30
  imgsz: 640
  batch: 8
  device: ""    # set to cpu if there is no GPU

data:
  yaml: ultralytics/cfg/datasets/coco128.yaml
  # or: datasets/custom/data.yaml
```

For custom datasets, see `datasets/README.md`.

---

## Project structure

```
transformer-det-compare/
├── config.yaml
├── requirements.txt
├── src/
│   ├── train.py           # YOLO / RT-DETR training
│   ├── evaluate.py        # mAP evaluation
│   ├── benchmark.py       # latency / FPS
│   └── compare_report.py  # report and charts
├── scripts/
│   ├── run_all.py         # full pipeline
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark.py
│   ├── compare.py
│   ├── infer.py
│   └── detr_tv_baseline.py
├── datasets/
└── results/               # experiment outputs (created at run time)
```

---

## Example resume bullets

- Compared the mAP and inference latency of **YOLOv8n** and **RT-DETR-L** on the same dataset with **PyTorch (Ultralytics)**
- Implemented training, validation, benchmarking and an **automated comparison report** (CSV / Markdown / charts)
- Understand the accuracy-speed trade-off between **Transformer detectors (DETR / RT-DETR)** and CNN detectors (YOLO)

---

## Notes

- **RT-DETR** is a real-time improvement on DETR. In practice it is easier to compare fairly with YOLO, since both use the same Ultralytics training / evaluation interface.
- Fully training the **original DETR** is expensive. This project provides `detr_tv_baseline.py`, which runs inference with COCO-pretrained weights for reference; it is not part of the main training pipeline.

---

## License

For learning and research purposes.
