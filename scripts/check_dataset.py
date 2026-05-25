import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
