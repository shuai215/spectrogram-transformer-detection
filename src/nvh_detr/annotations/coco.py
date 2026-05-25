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
