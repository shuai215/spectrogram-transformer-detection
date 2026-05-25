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
