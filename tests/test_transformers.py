from pathlib import Path

import pytest
import torch
from hugging_face_account import HubSettings
from transformers import ResNetConfig, ResNetModel, ViTImageProcessor

from model_loader.transformers import TransformersLoader


@pytest.fixture
def model() -> ResNetModel:
    config: ResNetConfig = ResNetConfig(embedding_size=4, hidden_sizes=[4, 8], depths=[1, 1], layer_type="basic")
    return ResNetModel(config)


def _loader(directory: Path, *, is_pickle_allowed: bool = False) -> TransformersLoader:
    return TransformersLoader(HubSettings().pretrained_keywords(str(directory)), is_pickle_allowed=is_pickle_allowed)


def test_loads_the_parts_of_a_checkpoint(model: ResNetModel, tmp_path: Path) -> None:
    model.save_pretrained(tmp_path)
    loader: TransformersLoader = _loader(tmp_path)
    assert loader.location == str(tmp_path)
    assert loader.load_model_type() == "resnet"
    assert loader.load_configuration()["hidden_sizes"] == [4, 8]
    torch.testing.assert_close(loader.load_model(ResNetModel).state_dict(), model.state_dict())
    assert not loader.is_image_processor_included
    ViTImageProcessor(size={"height": 16, "width": 8}).save_pretrained(tmp_path)
    assert loader.is_image_processor_included
    assert loader.load_image_processor().to_dict()["size"] == {"height": 16, "width": 8}


def test_reads_pickled_weights_only_when_allowed(model: ResNetModel, tmp_path: Path) -> None:
    model.config.save_pretrained(tmp_path)
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    with pytest.raises(OSError):
        _loader(tmp_path).load_model(ResNetModel)
    loaded: ResNetModel = _loader(tmp_path, is_pickle_allowed=True).load_model(ResNetModel)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict())


def test_refuses_a_configuration_without_an_architecture(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="model_type"):
        _loader(tmp_path).load_model_type()
