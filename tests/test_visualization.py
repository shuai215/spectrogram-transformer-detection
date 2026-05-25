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
