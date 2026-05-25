import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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
