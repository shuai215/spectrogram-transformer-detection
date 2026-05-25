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
