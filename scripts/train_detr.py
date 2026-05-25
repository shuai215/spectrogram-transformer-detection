import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvh_detr.config import load_config
from nvh_detr.models.detr import DetrModelConfig, ensure_supported_model_family


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-check DETR configuration before real training.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    class_names = config["data"]["class_names"]
    model_config = DetrModelConfig(
        family=config["model"]["family"],
        pretrained_name=config["model"]["pretrained_name"],
        num_labels=len(class_names),
    )
    ensure_supported_model_family(model_config)
    print(f"DETR config OK: {model_config.pretrained_name}, classes={len(class_names)}")
    print("Full training starts after real spectrogram data and verified COCO annotations are available.")


if __name__ == "__main__":
    main()
