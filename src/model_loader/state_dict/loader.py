import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import IO, ClassVar, cast

import torch

from .legacy_unpickler import LegacyUnpickler


@dataclass(frozen=True, kw_only=True)
class StateDictLoader:
    """
    Reads the parameters of a network from a file written by ``torch.save``, admitting tensors in plain containers only.

    Files are unpickled with ``weights_only=True``. ``torch.load`` refuses that option for the format of PyTorch before
    1.6 since PyTorch 2.16; those files go through ``LegacyUnpickler``, which admits NumPy arrays beside
    them but no more, and only with ``is_legacy_format_allowed``. Otherwise they are refused, whichever PyTorch is
    installed.

    Attributes
    ----------
    state_key : str | None
        Key training checkpoints nest the parameters under, beside optimizer states and the like; None when the file
        holds the parameters themselves.
    is_state_key_required : bool
        Whether a file without ``state_key`` is refused; otherwise the file itself is then taken as the parameters.
    removed_prefix : str
        Start removed from every parameter name that has it; ``module.`` is what ``DataParallel`` adds, and an empty
        string removes nothing.
    is_legacy_format_allowed : bool
        Whether files in the format of PyTorch before 1.6 are read.
    """

    state_key: str | None = "state_dict"
    is_state_key_required: bool = False
    removed_prefix: str = "module."
    is_legacy_format_allowed: bool = False
    ZIP_SIGNATURE: ClassVar[bytes] = b"PK\x03\x04"

    def load(self, path: Path) -> dict[str, torch.Tensor]:
        """
        Read the parameters of a file.

        Parameters
        ----------
        path : Path
            File written by ``torch.save``.

        Returns
        -------
        dict[str, torch.Tensor]
            Parameters by name, on the CPU.

        Raises
        ------
        FileNotFoundError
            If there is no such file.
        pickle.UnpicklingError
            If the file holds more than tensors, or is in the format before PyTorch 1.6 and that is not allowed.
        KeyError
            If ``state_key`` is required and missing.
        TypeError
            If the parameters are not a mapping of names to tensors.
        ValueError
            If two parameters have the same name once ``removed_prefix`` is removed.
        """
        state: object = self._read(path)
        if self.state_key is not None:
            entries: Mapping[object, object] = self._mapping(state, str(path))
            if self.state_key in entries:
                state = entries[self.state_key]
            elif self.is_state_key_required:
                raise KeyError(f"{path} has no {self.state_key!r} state.")
        parameters: dict[str, torch.Tensor] = {}
        for name, value in self._mapping(state, f"the state of {path}").items():
            if not isinstance(name, str) or not isinstance(value, torch.Tensor):
                raise TypeError(f"{path} must map names to tensors. got {type(value).__name__} for {name!r}")
            parameter_name: str = name.removeprefix(self.removed_prefix)
            if parameter_name in parameters:
                raise ValueError(f"{path} has {parameter_name!r} both with and without {self.removed_prefix!r}.")
            parameters[parameter_name] = value
        return parameters

    def _read(self, path: Path) -> object:
        if not path.is_file():
            raise FileNotFoundError(f"there is no file {path}.")
        content: object
        # Told by the first bytes, as torch.load does: zipfile.is_zipfile also takes a pickle with an archive behind it.
        with path.open("rb") as file:
            is_zip: bool = file.read(len(self.ZIP_SIGNATURE)) == self.ZIP_SIGNATURE
        if is_zip:
            content = torch.load(path, map_location="cpu", weights_only=True)
        elif self.is_legacy_format_allowed:
            content = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
                pickle_module=SimpleNamespace(
                    __name__=LegacyUnpickler.__name__, Unpickler=LegacyUnpickler, load=self._load_legacy
                ),
            )
        else:
            raise pickle.UnpicklingError(
                f"{path} is not in the zip format of PyTorch 1.6 and later. If you trust the file, load it with "
                + "torch.load and save it again with torch.save."
            )
        return content

    @staticmethod
    def _load_legacy(file: IO[bytes], encoding: str) -> object:
        content: object = LegacyUnpickler(file, encoding=encoding).load()
        return content

    @staticmethod
    def _mapping(value: object, description: str) -> Mapping[object, object]:
        if not isinstance(value, Mapping):
            raise TypeError(f"{description} must be a mapping. got {type(value).__name__}")
        return cast(Mapping[object, object], value)
