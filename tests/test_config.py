from pathlib import Path

import pytest

from nvh_detr.config import load_config


def test_load_config_reads_required_sections(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
project:
  name: test-project
data:
  image_dir: images
  label_dir: labels
  class_names: [abnormal_region]
  output_coco: processed/annotations.json
  overlay_dir: outputs/overlays
annotation:
  source_format: yolo
  target_format: coco
  box_definition: local_time_frequency_abnormal_region
model:
  family: detr
  pretrained_name: facebook/detr-resnet-50
training:
  enabled: false
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config["project"]["name"] == "test-project"
    assert config["data"]["class_names"] == ["abnormal_region"]
    assert config["model"]["family"] == "detr"


def test_load_config_rejects_missing_required_section(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("project:\n  name: broken\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required config section: data"):
        load_config(config_path)
