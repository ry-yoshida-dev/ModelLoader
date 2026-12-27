"""Loads PyTorch model weights from files, without running code from them."""

from .state_dict import StateDictLoader

__all__: list[str] = ["StateDictLoader"]
