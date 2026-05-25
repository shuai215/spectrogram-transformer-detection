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
