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
