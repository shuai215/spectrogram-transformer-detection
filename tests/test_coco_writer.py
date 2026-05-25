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
