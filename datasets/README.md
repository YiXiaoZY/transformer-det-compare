# 数据集说明

## 默认：COCO128（推荐快速跑通）

首次训练时 Ultralytics 会自动下载 **coco128**（128 张 COCO 图片子集），无需手动准备。

`config.yaml` 中默认：

```yaml
data:
  yaml: ultralytics/cfg/datasets/coco128.yaml
```

## 自定义数据集（工业缺陷等）

1. 按 YOLO 格式组织：

```
datasets/custom/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

2. 修改 `datasets/custom/data.yaml` 中的 `names` 与 `path`

3. 修改 `config.yaml`：

```yaml
data:
  yaml: datasets/custom/data.yaml
```

## 建议

- **简历/demo**：COCO128 足够展示流程
- **工业缺陷方向**：使用 NEU-DET / MVTec 转 YOLO 格式后替换 `data.yaml`
