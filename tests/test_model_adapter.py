import pytest

from nvh_detr.models.detr import DetrModelConfig, ensure_supported_model_family


def test_ensure_supported_model_family_accepts_detr():
    config = DetrModelConfig(family="detr", pretrained_name="facebook/detr-resnet-50", num_labels=1)

    ensure_supported_model_family(config)


def test_ensure_supported_model_family_rejects_unknown_family():
    config = DetrModelConfig(family="cnn", pretrained_name="facebook/detr-resnet-50", num_labels=1)

    with pytest.raises(ValueError, match="Unsupported model family"):
        ensure_supported_model_family(config)
