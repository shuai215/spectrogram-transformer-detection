# Pre-Data Framework Usage

Before real spectrogram data arrives, the framework can be checked with synthetic or small sample data.

## Install

```powershell
python -m pip install -e .[dev]
```

For model import checks later:

```powershell
python -m pip install -e .[dev,ml]
```

## Convert YOLO Labels To COCO

```powershell
python scripts/convert_yolo_to_coco.py `
  --image-dir data/raw/images `
  --label-dir data/raw/labels `
  --classes data/raw/classes.txt `
  --output data/processed/annotations.json
```

## Draw Label Overlays

```powershell
python scripts/check_dataset.py `
  --image-dir data/raw/images `
  --label-dir data/raw/labels `
  --classes data/raw/classes.txt `
  --output-dir outputs/overlays `
  --limit 10
```

## DETR Config Smoke Check

```powershell
python scripts/train_detr.py --config configs/base.yaml
```

Expected output:

```text
DETR config OK: facebook/detr-resnet-50, classes=1
Full training starts after real spectrogram data and verified COCO annotations are available.
```
