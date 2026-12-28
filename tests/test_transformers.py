import builtins
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from hugging_face_account import HubSettings
from transformers import (
    DPTConfig,
    DPTForDepthEstimation,
    PreTrainedModel,
    ResNetConfig,
    ResNetModel,
    SwinBackbone,
    SwinConfig,
    SwinPreTrainedModel,
    ViTImageProcessor,
)
from transformers.modeling_outputs import DepthEstimatorOutput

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


def test_refuses_a_checkpoint_lacking_weights_unless_allowed(model: ResNetModel, tmp_path: Path) -> None:
    state: dict[str, torch.Tensor] = dict(model.state_dict())
    del state["embedder.embedder.convolution.weight"]
    model.save_pretrained(tmp_path, state_dict=state)
    with pytest.raises(ValueError, match=r"lacks 1 weights of ResNetModel: \['embedder"):
        _loader(tmp_path).load_model(ResNetModel)
    allowing: TransformersLoader = replace(_loader(tmp_path), is_incomplete_allowed=True)
    assert isinstance(allowing.load_model(ResNetModel), ResNetModel)


def test_finds_the_image_processor_of_a_processor_configuration(tmp_path: Path) -> None:
    image_processor: dict[str, object] = ViTImageProcessor(size={"height": 16, "width": 8}).to_dict()
    (tmp_path / "config.json").write_text('{"model_type": "vit"}')
    (tmp_path / "processor_config.json").write_text("{}")
    assert not _loader(tmp_path).is_image_processor_included
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": image_processor}))
    loader: TransformersLoader = _loader(tmp_path)
    assert loader.is_image_processor_included
    assert loader.load_image_processor().to_dict()["size"] == {"height": 16, "width": 8}


def test_never_runs_or_asks_to_run_code_of_the_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    questions: list[str] = []

    def agree(question: str = "") -> str:
        questions.append(question)
        return "n"

    monkeypatch.setattr(builtins, "input", agree)
    (tmp_path / "config.json").write_text('{"model_type": "unknown"}')
    (tmp_path / "code.py").write_text("raise AssertionError('the code ran')")
    (tmp_path / "preprocessor_config.json").write_text(
        '{"image_processor_type": "Own", "auto_map": {"AutoImageProcessor": "code.Own"}}'
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "Own", "auto_map": {"AutoTokenizer": [null, "code.Own"]}}'
    )
    for load in (_loader(tmp_path).load_image_processor, _loader(tmp_path).load_tokenizer):
        with pytest.raises(ValueError, match="custom code"):
            load()
    assert questions == []


class _NestedBackbone(SwinPreTrainedModel):
    # Holds the backbone in a plain module, as Mask2Former does.
    base_model_prefix = ""

    def __init__(self, config: SwinConfig) -> None:
        super().__init__(config)
        self.level: torch.nn.Sequential = torch.nn.Sequential(SwinBackbone(config))
        SwinPreTrainedModel.post_init(self)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        features: torch.Tensor = self.level(pixels).feature_maps[-1]
        return features


def _nested_backbone() -> PreTrainedModel:
    return _NestedBackbone(
        SwinConfig(image_size=32, patch_size=4, embed_dim=4, depths=[1, 1], num_heads=[1, 1], window_size=2)
    )


def _dpt() -> PreTrainedModel:
    model: DPTForDepthEstimation = DPTForDepthEstimation(
        DPTConfig(
            hidden_size=8,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=8,
            image_size=32,
            patch_size=16,
            backbone_out_indices=[0, 1, 2, 3],
            neck_hidden_sizes=[4, 4, 4, 4],
            fusion_hidden_size=4,
            initializer_range=0.5,
        )
    )
    # Without it the last ReLU may cut every depth to zero.
    torch.nn.init.ones_(model.get_parameter("head.head.4.bias"))
    return model


def _values(output: torch.Tensor | DepthEstimatorOutput) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    assert output.predicted_depth is not None
    return output.predicted_depth


@pytest.mark.parametrize(
    ("create", "unused", "count", "used"),
    [
        # Intel/dpt-large lacks these four.
        (
            _dpt,
            "neck.fusion_stage.layers.0.residual_layer1.",
            4,
            "neck.fusion_stage.layers.1.residual_layer1.convolution1.weight",
        ),
        # The checkpoints facebook/mask2former-swin-* lack these two.
        (_nested_backbone, "level.0.swin.layernorm.", 2, "level.0.swin.embeddings.norm.weight"),
    ],
)
def test_weights_the_model_never_uses_may_be_missing(
    create: Callable[[], PreTrainedModel], unused: str, count: int, used: str, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    model: PreTrainedModel = create().eval()
    state: dict[str, torch.Tensor] = {
        name: values for name, values in model.state_dict().items() if not name.startswith(unused)
    }
    assert len(model.state_dict()) - len(state) == count
    # Saving empties the dictionary it is given.
    model.save_pretrained(tmp_path, state_dict=dict(state))
    loaded: PreTrainedModel = _loader(tmp_path).load_model(type(model)).eval()
    pixels: torch.Tensor = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        expected: torch.Tensor = _values(model(pixels))
        assert expected.std() > 0
        torch.testing.assert_close(_values(loaded(pixels)), expected)
    del state[used]
    model.save_pretrained(tmp_path, state_dict=state)
    with pytest.raises(ValueError, match=rf"lacks 1 weights .*{re.escape(used)}"):
        _loader(tmp_path).load_model(type(model))
