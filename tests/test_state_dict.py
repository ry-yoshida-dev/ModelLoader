import pickle
from pathlib import Path

import pytest
import torch

from model_loader import StateDictLoader


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "checkpoint.pth"


def test_reads_nested_and_plain_parameters(path: Path) -> None:
    weight: torch.Tensor = torch.rand(2, 3)
    for content in ({"state_dict": {"module.weight": weight}, "epoch": 3}, {"module.weight": weight}):
        torch.save(content, path)
        torch.testing.assert_close(StateDictLoader().load(path), {"weight": weight})


def test_requires_the_key_when_told(path: Path) -> None:
    loader: StateDictLoader = StateDictLoader(state_key="model_pos", is_state_key_required=True)
    torch.save({"model_pos": {"weight": torch.ones(1)}}, path)
    assert set(loader.load(path)) == {"weight"}
    torch.save({"weight": torch.ones(1)}, path)
    with pytest.raises(KeyError, match="model_pos"):
        loader.load(path)


def test_keeps_names_without_a_prefix_to_remove(path: Path) -> None:
    torch.save({"module.weight": torch.ones(1)}, path)
    assert set(StateDictLoader(state_key=None, removed_prefix="").load(path)) == {"module.weight"}


@pytest.mark.parametrize("content", [[torch.ones(1)], {"state_dict": [1]}, {"weight": 1.0}, {1: torch.ones(1)}])
def test_refuses_what_is_not_names_to_tensors(content: object, path: Path) -> None:
    torch.save(content, path)
    with pytest.raises(TypeError):
        StateDictLoader().load(path)


def test_unpickles_tensors_only(path: Path) -> None:
    torch.save({"weight": Path("/")}, path)
    for is_legacy_format_allowed in (False, True):
        with pytest.raises(pickle.UnpicklingError):
            StateDictLoader(is_legacy_format_allowed=is_legacy_format_allowed).load(path)


def test_reads_the_format_before_pytorch_1_6_when_allowed(path: Path) -> None:
    state: dict[str, torch.Tensor] = dict(torch.nn.BatchNorm1d(2).state_dict())
    torch.save(state, path, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError):
        StateDictLoader().load(path)
    loader: StateDictLoader = StateDictLoader(is_legacy_format_allowed=True)
    torch.testing.assert_close(loader.load(path), state)
    torch.save({"weight": Path("/")}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError, match="only hold tensors"):
        loader.load(path)


def test_missing_file_is_not_found(path: Path) -> None:
    for is_legacy_format_allowed in (False, True):
        with pytest.raises(FileNotFoundError):
            StateDictLoader(is_legacy_format_allowed=is_legacy_format_allowed).load(path)
