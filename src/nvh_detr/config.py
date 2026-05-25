from pathlib import Path
from typing import Any

import yaml


REQUIRED_SECTIONS = ("project", "data", "annotation", "model", "training")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")

    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    class_names = config["data"].get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("data.class_names must be a non-empty list")

    return config
