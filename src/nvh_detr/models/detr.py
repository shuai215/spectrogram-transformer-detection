from dataclasses import dataclass


@dataclass(frozen=True)
class DetrModelConfig:
    family: str
    pretrained_name: str
    num_labels: int


def ensure_supported_model_family(config: DetrModelConfig) -> None:
    supported = {"detr", "deformable_detr"}
    if config.family not in supported:
        raise ValueError(f"Unsupported model family: {config.family}")


def build_huggingface_detr(config: DetrModelConfig):
    ensure_supported_model_family(config)
    try:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
    except ImportError as exc:
        raise RuntimeError(
            "Install ML dependencies with `pip install -e .[ml]` before building the DETR model."
        ) from exc

    id2label = {index: f"class_{index}" for index in range(config.num_labels)}
    label2id = {label: index for index, label in id2label.items()}
    processor = AutoImageProcessor.from_pretrained(config.pretrained_name)
    model = AutoModelForObjectDetection.from_pretrained(
        config.pretrained_name,
        num_labels=config.num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    return processor, model
