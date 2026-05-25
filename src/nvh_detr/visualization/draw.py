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
