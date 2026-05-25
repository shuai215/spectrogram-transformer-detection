# NVH DETR Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pre-data Python framework for Transformer-based spectrogram object detection, with configuration, annotation conversion, visualization, dataset sanity checks, and a DETR model adapter ready for real spectrogram images after 2026-05-28.

**Architecture:** The framework separates data compatibility from model training. It first makes labels inspectable and convertible, then adds a thin DETR adapter so the training code can later plug into verified COCO-style annotations without changing the data layer.

**Tech Stack:** Python 3.10+, pytest, Pillow, PyYAML, optional PyTorch/Transformers for the model adapter.

---

## File Structure

- Create `pyproject.toml`: package metadata, dependencies, test command.
- Create `README.md`: project purpose and pre-data workflow.
- Create `configs/base.yaml`: default experiment config for spectrogram detection.
- Create `src/nvh_detr/__init__.py`: package marker and version.
- Create `src/nvh_detr/config.py`: load and validate YAML configuration.
- Create `src/nvh_detr/annotations/yolo.py`: parse YOLO labels and convert normalized boxes to pixel boxes.
- Create `src/nvh_detr/annotations/coco.py`: write minimal COCO-style JSON annotations.
- Create `src/nvh_detr/annotations/convert.py`: convert image folder plus YOLO labels into COCO JSON.
- Create `src/nvh_detr/visualization/draw.py`: draw boxes on spectrogram images for sanity checking.
- Create `src/nvh_detr/models/detr.py`: build a DETR/Deformable DETR backend through Hugging Face Transformers when installed.
- Create `scripts/convert_yolo_to_coco.py`: CLI wrapper for conversion.
- Create `scripts/check_dataset.py`: CLI wrapper for drawing label overlays.
- Create `scripts/train_detr.py`: CLI that loads config and verifies model dependency/import path without starting full training.
- Create `tests/test_config.py`: tests config loading and validation.
- Create `tests/test_yolo_conversion.py`: tests YOLO normalized coordinate conversion.
- Create `tests/test_coco_writer.py`: tests COCO JSON generation.
- Create `tests/test_visualization.py`: tests box overlay output creation.
- Create `tests/fixtures/sample_dataset/`: tiny synthetic fixture with two generated images and labels.

## Task 1: Project Package Skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/nvh_detr/__init__.py`
- Create: `configs/base.yaml`

- [ ] **Step 1: Create package metadata**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "nvh-detr"
version = "0.1.0"
description = "Transformer-based object detection framework for NVH spectrogram regions"
requires-python = ">=3.10"
dependencies = [
  "Pillow>=10.0",
  "PyYAML>=6.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
]
ml = [
  "torch>=2.2",
  "torchvision>=0.17",
  "transformers>=4.40",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: Add package marker**

Create `src/nvh_detr/__init__.py`:

```python
"""NVH DETR spectrogram detection framework."""

__version__ = "0.1.0"
```

- [ ] **Step 3: Add base config**

Create `configs/base.yaml`:

```yaml
project:
  name: nvh-detr-spectrogram
  seed: 42

data:
  image_dir: data/raw/images
  label_dir: data/raw/labels
  class_names:
    - abnormal_region
  output_coco: data/processed/annotations.json
  overlay_dir: outputs/overlays

annotation:
  source_format: yolo
  target_format: coco
  box_definition: local_time_frequency_abnormal_region
  include_negative_images: true

model:
  family: detr
  pretrained_name: facebook/detr-resnet-50
  num_queries: 100

training:
  enabled: false
  batch_size: 2
  learning_rate: 0.0001
  max_epochs: 1
```

- [ ] **Step 4: Add README**

Create `README.md`:

```markdown
# NVH DETR Spectrogram Detection

This project is for Transformer-based object detection on NVH spectrogram images. The target object is a local time-frequency abnormal region in a spectrogram.

The first implementation phase does not train a model. It prepares the data path needed before real spectrogram examples arrive:

1. Load experiment configuration.
2. Parse YOLO-style labels if provided.
3. Convert labels to COCO-style JSON for DETR training.
4. Draw boxes back onto spectrograms for visual sanity checks.
5. Verify that the DETR model backend can be imported when ML dependencies are installed.

Expected first data package after the collaborator meeting:

- 5-10 spectrogram images.
- Matching label files.
- Class names or class IDs.
- One correct overlay example.
- Dataset split information if available.
```

- [ ] **Step 5: Verify skeleton files exist**

Run: `Get-ChildItem -Recurse pyproject.toml,README.md,configs,src`

Expected: files above are listed.

## Task 2: Configuration Loader

**Files:**
- Create: `src/nvh_detr/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py`:

```python
from pathlib import Path

import pytest

from nvh_detr.config import load_config


def test_load_config_reads_required_sections(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
project:
  name: test-project
data:
  image_dir: images
  label_dir: labels
  class_names: [abnormal_region]
  output_coco: processed/annotations.json
  overlay_dir: outputs/overlays
annotation:
  source_format: yolo
  target_format: coco
  box_definition: local_time_frequency_abnormal_region
model:
  family: detr
  pretrained_name: facebook/detr-resnet-50
training:
  enabled: false
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["project"]["name"] == "test-project"
    assert config["data"]["class_names"] == ["abnormal_region"]
    assert config["model"]["family"] == "detr"


def test_load_config_rejects_missing_required_section(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("project:\n  name: broken\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required config section: data"):
        load_config(config_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`

Expected: FAIL because `nvh_detr.config` does not exist.

- [ ] **Step 3: Implement config loader**

Create `src/nvh_detr/config.py`:

```python
from pathlib import Path
from typing import Any

import yaml


REQUIRED_SECTIONS = ("project", "data", "annotation", "model", "training")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")

    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    class_names = config["data"].get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("data.class_names must be a non-empty list")

    return config
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add pyproject.toml README.md configs/base.yaml src/nvh_detr/__init__.py src/nvh_detr/config.py tests/test_config.py
git commit -m "feat: add NVH DETR project skeleton and config loader"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 3: YOLO Label Parser

**Files:**
- Create: `src/nvh_detr/annotations/yolo.py`
- Create: `src/nvh_detr/annotations/__init__.py`
- Test: `tests/test_yolo_conversion.py`

- [ ] **Step 1: Write failing parser tests**

Create `tests/test_yolo_conversion.py`:

```python
from pathlib import Path

from nvh_detr.annotations.yolo import YoloBox, read_yolo_labels, yolo_to_pixel_box


def test_yolo_to_pixel_box_converts_normalized_center_format():
    box = YoloBox(class_id=0, x_center=0.5, y_center=0.5, width=0.25, height=0.5)

    pixel_box = yolo_to_pixel_box(box, image_width=800, image_height=400)

    assert pixel_box == (300, 100, 200, 200)


def test_read_yolo_labels_skips_blank_lines(tmp_path: Path):
    label_path = tmp_path / "sample.txt"
    label_path.write_text("0 0.5 0.5 0.25 0.5\n\n", encoding="utf-8")

    labels = read_yolo_labels(label_path)

    assert labels == [YoloBox(class_id=0, x_center=0.5, y_center=0.5, width=0.25, height=0.5)]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_yolo_conversion.py -v`

Expected: FAIL because `nvh_detr.annotations.yolo` does not exist.

- [ ] **Step 3: Implement YOLO parser**

Create `src/nvh_detr/annotations/__init__.py`:

```python
"""Annotation parsing and conversion utilities."""
```

Create `src/nvh_detr/annotations/yolo.py`:

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def read_yolo_labels(path: str | Path) -> list[YoloBox]:
    label_path = Path(path)
    boxes: list[YoloBox] = []

    if not label_path.exists():
        return boxes

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_number} expected 5 YOLO fields, got {len(parts)}")

        class_id_text, x_text, y_text, width_text, height_text = parts
        box = YoloBox(
            class_id=int(class_id_text),
            x_center=float(x_text),
            y_center=float(y_text),
            width=float(width_text),
            height=float(height_text),
        )
        _validate_normalized_box(label_path, line_number, box)
        boxes.append(box)

    return boxes


def yolo_to_pixel_box(box: YoloBox, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    pixel_width = box.width * image_width
    pixel_height = box.height * image_height
    x_min = (box.x_center * image_width) - (pixel_width / 2)
    y_min = (box.y_center * image_height) - (pixel_height / 2)
    return (round(x_min), round(y_min), round(pixel_width), round(pixel_height))


def _validate_normalized_box(path: Path, line_number: int, box: YoloBox) -> None:
    values = {
        "x_center": box.x_center,
        "y_center": box.y_center,
        "width": box.width,
        "height": box.height,
    }
    for name, value in values.items():
        if value < 0 or value > 1:
            raise ValueError(f"{path}:{line_number} {name} must be normalized between 0 and 1")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_yolo_conversion.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/nvh_detr/annotations tests/test_yolo_conversion.py
git commit -m "feat: parse YOLO spectrogram labels"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 4: COCO Writer And Converter

**Files:**
- Create: `src/nvh_detr/annotations/coco.py`
- Create: `src/nvh_detr/annotations/convert.py`
- Create: `scripts/convert_yolo_to_coco.py`
- Test: `tests/test_coco_writer.py`

- [ ] **Step 1: Write failing COCO conversion tests**

Create `tests/test_coco_writer.py`:

```python
import json
from pathlib import Path

from PIL import Image

from nvh_detr.annotations.convert import convert_yolo_dataset_to_coco


def test_convert_yolo_dataset_to_coco_writes_images_annotations_and_categories(tmp_path: Path):
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    output_path = tmp_path / "annotations.json"
    image_dir.mkdir()
    label_dir.mkdir()

    Image.new("RGB", (800, 400), "black").save(image_dir / "sample.png")
    (label_dir / "sample.txt").write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")

    convert_yolo_dataset_to_coco(
        image_dir=image_dir,
        label_dir=label_dir,
        output_path=output_path,
        class_names=["abnormal_region"],
    )

    data = json.loads(output_path.read_text(encoding="utf-8"))

    assert data["images"][0]["file_name"] == "sample.png"
    assert data["images"][0]["width"] == 800
    assert data["images"][0]["height"] == 400
    assert data["annotations"][0]["bbox"] == [300, 100, 200, 200]
    assert data["annotations"][0]["category_id"] == 1
    assert data["categories"] == [{"id": 1, "name": "abnormal_region"}]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_coco_writer.py -v`

Expected: FAIL because converter modules do not exist.

- [ ] **Step 3: Implement COCO writer**

Create `src/nvh_detr/annotations/coco.py`:

```python
import json
from pathlib import Path
from typing import Any


def write_coco_json(
    output_path: str | Path,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    class_names: list[str],
) -> None:
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(class_names)]
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
```

- [ ] **Step 4: Implement dataset converter**

Create `src/nvh_detr/annotations/convert.py`:

```python
from pathlib import Path

from PIL import Image

from nvh_detr.annotations.coco import write_coco_json
from nvh_detr.annotations.yolo import read_yolo_labels, yolo_to_pixel_box


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def convert_yolo_dataset_to_coco(
    image_dir: str | Path,
    label_dir: str | Path,
    output_path: str | Path,
    class_names: list[str],
) -> None:
    image_root = Path(image_dir)
    label_root = Path(label_dir)

    images: list[dict] = []
    annotations: list[dict] = []
    annotation_id = 1

    image_paths = sorted(path for path in image_root.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size

        images.append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )

        label_path = label_root / f"{image_path.stem}.txt"
        for yolo_box in read_yolo_labels(label_path):
            bbox = yolo_to_pixel_box(yolo_box, width, height)
            x, y, box_width, box_height = bbox
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": yolo_box.class_id + 1,
                    "bbox": [x, y, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    write_coco_json(output_path, images, annotations, class_names)
```

- [ ] **Step 5: Add conversion CLI**

Create `scripts/convert_yolo_to_coco.py`:

```python
import argparse
from pathlib import Path

from nvh_detr.annotations.convert import convert_yolo_dataset_to_coco


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO spectrogram labels to COCO JSON.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--classes", required=True, help="Text file with one class name per line.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    class_names = [
        line.strip()
        for line in Path(args.classes).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    convert_yolo_dataset_to_coco(args.image_dir, args.label_dir, args.output, class_names)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_coco_writer.py -v`

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/nvh_detr/annotations/coco.py src/nvh_detr/annotations/convert.py scripts/convert_yolo_to_coco.py tests/test_coco_writer.py
git commit -m "feat: convert YOLO labels to COCO annotations"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 5: Label Overlay Visualization

**Files:**
- Create: `src/nvh_detr/visualization/__init__.py`
- Create: `src/nvh_detr/visualization/draw.py`
- Create: `scripts/check_dataset.py`
- Test: `tests/test_visualization.py`

- [ ] **Step 1: Write failing visualization test**

Create `tests/test_visualization.py`:

```python
from pathlib import Path

from PIL import Image

from nvh_detr.visualization.draw import draw_yolo_overlay


def test_draw_yolo_overlay_creates_output_image(tmp_path: Path):
    image_path = tmp_path / "sample.png"
    label_path = tmp_path / "sample.txt"
    output_path = tmp_path / "overlay.png"

    Image.new("RGB", (800, 400), "black").save(image_path)
    label_path.write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")

    draw_yolo_overlay(
        image_path=image_path,
        label_path=label_path,
        output_path=output_path,
        class_names=["abnormal_region"],
    )

    assert output_path.exists()
    assert Image.open(output_path).size == (800, 400)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_visualization.py -v`

Expected: FAIL because visualization module does not exist.

- [ ] **Step 3: Implement overlay drawing**

Create `src/nvh_detr/visualization/__init__.py`:

```python
"""Visualization utilities for annotation sanity checks."""
```

Create `src/nvh_detr/visualization/draw.py`:

```python
from pathlib import Path

from PIL import Image, ImageDraw

from nvh_detr.annotations.yolo import read_yolo_labels, yolo_to_pixel_box


def draw_yolo_overlay(
    image_path: str | Path,
    label_path: str | Path,
    output_path: str | Path,
    class_names: list[str],
) -> None:
    with Image.open(image_path).convert("RGB") as image:
        draw = ImageDraw.Draw(image)
        for box in read_yolo_labels(label_path):
            x, y, width, height = yolo_to_pixel_box(box, image.width, image.height)
            x2 = x + width
            y2 = y + height
            label = class_names[box.class_id] if box.class_id < len(class_names) else f"class_{box.class_id}"
            draw.rectangle((x, y, x2, y2), outline="red", width=3)
            draw.text((x + 4, max(0, y - 14)), label, fill="red")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
```

- [ ] **Step 4: Add dataset check CLI**

Create `scripts/check_dataset.py`:

```python
import argparse
from pathlib import Path

from nvh_detr.visualization.draw import draw_yolo_overlay


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw YOLO labels on spectrogram images.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    class_names = [
        line.strip()
        for line in Path(args.classes).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    image_paths = sorted(
        path for path in Path(args.image_dir).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )[: args.limit]

    for image_path in image_paths:
        label_path = Path(args.label_dir) / f"{image_path.stem}.txt"
        output_path = Path(args.output_dir) / image_path.name
        draw_yolo_overlay(image_path, label_path, output_path, class_names)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_visualization.py -v`

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```bash
git add src/nvh_detr/visualization scripts/check_dataset.py tests/test_visualization.py
git commit -m "feat: add spectrogram label overlay checks"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 6: DETR Model Adapter

**Files:**
- Create: `src/nvh_detr/models/__init__.py`
- Create: `src/nvh_detr/models/detr.py`
- Create: `scripts/train_detr.py`
- Test: `tests/test_model_adapter.py`

- [ ] **Step 1: Write failing model adapter test**

Create `tests/test_model_adapter.py`:

```python
import pytest

from nvh_detr.models.detr import DetrModelConfig, ensure_supported_model_family


def test_ensure_supported_model_family_accepts_detr():
    config = DetrModelConfig(family="detr", pretrained_name="facebook/detr-resnet-50", num_labels=1)

    ensure_supported_model_family(config)


def test_ensure_supported_model_family_rejects_unknown_family():
    config = DetrModelConfig(family="cnn", pretrained_name="facebook/detr-resnet-50", num_labels=1)

    with pytest.raises(ValueError, match="Unsupported model family"):
        ensure_supported_model_family(config)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_model_adapter.py -v`

Expected: FAIL because `nvh_detr.models.detr` does not exist.

- [ ] **Step 3: Implement model adapter**

Create `src/nvh_detr/models/__init__.py`:

```python
"""Model adapters for Transformer-based object detection."""
```

Create `src/nvh_detr/models/detr.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class DetrModelConfig:
    family: str
    pretrained_name: str
    num_labels: int


def ensure_supported_model_family(config: DetrModelConfig) -> None:
    supported = {"detr", "deformable_detr"}
    if config.family not in supported:
        raise ValueError(f"Unsupported model family: {config.family}")


def build_huggingface_detr(config: DetrModelConfig):
    ensure_supported_model_family(config)
    try:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
    except ImportError as exc:
        raise RuntimeError(
            "Install ML dependencies with `pip install -e .[ml]` before building the DETR model."
        ) from exc

    id2label = {index: f"class_{index}" for index in range(config.num_labels)}
    label2id = {label: index for index, label in id2label.items()}
    processor = AutoImageProcessor.from_pretrained(config.pretrained_name)
    model = AutoModelForObjectDetection.from_pretrained(
        config.pretrained_name,
        num_labels=config.num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    return processor, model
```

- [ ] **Step 4: Add training smoke CLI**

Create `scripts/train_detr.py`:

```python
import argparse

from nvh_detr.config import load_config
from nvh_detr.models.detr import DetrModelConfig, ensure_supported_model_family


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-check DETR configuration before real training.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    class_names = config["data"]["class_names"]
    model_config = DetrModelConfig(
        family=config["model"]["family"],
        pretrained_name=config["model"]["pretrained_name"],
        num_labels=len(class_names),
    )
    ensure_supported_model_family(model_config)
    print(f"DETR config OK: {model_config.pretrained_name}, classes={len(class_names)}")
    print("Full training starts after real spectrogram data and verified COCO annotations are available.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests**

Run: `python -m pytest tests/test_model_adapter.py -v`

Expected: PASS.

- [ ] **Step 6: Commit**

Run:

```bash
git add src/nvh_detr/models scripts/train_detr.py tests/test_model_adapter.py
git commit -m "feat: add DETR model adapter smoke path"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 7: End-To-End Smoke Fixture

**Files:**
- Create: `tests/fixtures/sample_dataset/classes.txt`
- Create: `tests/test_smoke_pipeline.py`

- [ ] **Step 1: Write smoke pipeline test**

Create `tests/test_smoke_pipeline.py`:

```python
import json
from pathlib import Path

from PIL import Image

from nvh_detr.annotations.convert import convert_yolo_dataset_to_coco
from nvh_detr.visualization.draw import draw_yolo_overlay


def test_smoke_pipeline_converts_and_draws_overlay(tmp_path: Path):
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    overlay_dir = tmp_path / "overlays"
    coco_path = tmp_path / "annotations.json"
    image_dir.mkdir()
    label_dir.mkdir()

    Image.new("RGB", (640, 320), "black").save(image_dir / "case_001.png")
    (label_dir / "case_001.txt").write_text("0 0.5 0.5 0.5 0.25\n", encoding="utf-8")

    class_names = ["abnormal_region"]
    convert_yolo_dataset_to_coco(image_dir, label_dir, coco_path, class_names)
    draw_yolo_overlay(
        image_path=image_dir / "case_001.png",
        label_path=label_dir / "case_001.txt",
        output_path=overlay_dir / "case_001.png",
        class_names=class_names,
    )

    coco = json.loads(coco_path.read_text(encoding="utf-8"))

    assert coco["annotations"][0]["bbox"] == [160, 120, 320, 80]
    assert (overlay_dir / "case_001.png").exists()
```

- [ ] **Step 2: Run smoke test**

Run: `python -m pytest tests/test_smoke_pipeline.py -v`

Expected: PASS.

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest -v`

Expected: all tests pass.

- [ ] **Step 4: Commit**

Run:

```bash
git add tests/test_smoke_pipeline.py
git commit -m "test: add pre-data smoke pipeline"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Task 8: Pre-Data Usage Documentation

**Files:**
- Modify: `README.md`
- Create: `docs/pre-data-framework-usage.md`

- [ ] **Step 1: Add usage guide**

Create `docs/pre-data-framework-usage.md`:

```markdown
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
```

- [ ] **Step 2: Link guide from README**

Append to `README.md`:

```markdown
## Pre-Data Usage

See [docs/pre-data-framework-usage.md](docs/pre-data-framework-usage.md) for conversion, overlay, and DETR config smoke-check commands.
```

- [ ] **Step 3: Run documentation sanity check**

Run: `Get-Content README.md,docs/pre-data-framework-usage.md`

Expected: both files render as readable Markdown with PowerShell commands.

- [ ] **Step 4: Commit**

Run:

```bash
git add README.md docs/pre-data-framework-usage.md
git commit -m "docs: document pre-data DETR framework workflow"
```

Expected: commit succeeds if the workspace has been initialized as a Git repository.

## Self-Review

Spec coverage:

- The plan keeps the project Transformer/DETR-focused while treating YOLO only as a possible input label format.
- It prepares the post-meeting sanity check requested in the design spec.
- It does not recreate spectrogram generation.
- It does not train a model before data exists.
- It creates a clear path from spectrogram images and labels to COCO annotations and overlays.

Red-flag scan:

- The plan avoids unfinished-marker wording.
- The model training script is intentionally a smoke-check CLI, not a deferred training implementation.

Type consistency:

- YOLO boxes use normalized center format as `YoloBox`.
- Converted COCO boxes use `[x, y, width, height]`.
- Class IDs are converted from YOLO zero-based IDs to COCO one-based category IDs.

Residual decisions before execution:

- Decide whether to initialize this folder as a Git repository before implementation.
- Decide whether to install ML dependencies immediately or wait until after sample data arrives.
- Confirm whether the first implementation should include only data utilities and smoke checks, or also the Hugging Face DETR adapter.
