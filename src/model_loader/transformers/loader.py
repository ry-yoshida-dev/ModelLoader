import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import transformers.utils.hub
from hugging_face_account import PretrainedKeywords
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    BaseImageProcessor,
    PreTrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.utils import IMAGE_PROCESSOR_NAME, PROCESSOR_NAME


@dataclass(frozen=True)
class TransformersLoader:
    """
    Loads the parts of one checkpoint in the folder layout of Hugging Face ``transformers``.

    Only classes of ``transformers`` itself are used: Python files a checkpoint brings along are never run, nor is the
    user asked whether to.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache and offline mode of every ``from_pretrained`` call, as
        ``HubSettings.pretrained_keywords`` gives them.
    is_pickle_allowed : bool
        Whether weights without a safetensors file are read from their pickle, unpickling tensors only.
    is_incomplete_allowed : bool
        Whether a model is returned although the checkpoint lacks some of its weights, which then hold random numbers.
    """

    keywords: PretrainedKeywords
    is_pickle_allowed: bool = False
    is_incomplete_allowed: bool = False

    @property
    def location(self) -> str:
        """
        Where the checkpoint loads from, for messages.

        Returns
        -------
        str
            Hub repository id or local folder.
        """
        return self.keywords["pretrained_model_name_or_path"]

    @property
    def is_image_processor_included(self) -> bool:
        """
        Whether the checkpoint says how its images are prepared.

        Returns
        -------
        bool
            False when neither ``preprocessor_config.json`` nor ``processor_config.json`` has an image processor, as in
            some CLIP conversions.
        """
        if self._cached_file(IMAGE_PROCESSOR_NAME) is not None:
            return True
        processor: Path | None = self._cached_file(PROCESSOR_NAME)
        return processor is not None and "image_processor" in json.loads(processor.read_text(encoding="utf-8"))

    def _cached_file(self, name: str) -> Path | None:
        """
        Find a file of the checkpoint, downloading it if necessary.

        Parameters
        ----------
        name : str
            Name of the file.

        Returns
        -------
        Path | None
            Path of the file, or None if the checkpoint does not have it.
        """
        path: str | None = transformers.utils.hub.cached_file(
            self.location,
            name,
            revision=self.keywords["revision"],
            token=self.keywords["token"],
            cache_dir=self.keywords["cache_dir"],
            local_files_only=self.keywords["local_files_only"],
            _raise_exceptions_for_missing_entries=False,
        )
        return None if path is None else Path(path)

    def load_configuration(self) -> dict[str, object]:
        """
        Read ``config.json`` without loading weights.

        Returns
        -------
        dict[str, object]
            Fields of the configuration, open to every architecture of ``transformers``.

        Raises
        ------
        OSError
            If the checkpoint has no configuration.
        """
        values: dict[str, object] = PreTrainedConfig.get_config_dict(**self.keywords)[0]
        return values

    def load_model_type(self) -> str:
        """
        Read the architecture ``config.json`` names.

        Returns
        -------
        str
            ``model_type`` of the configuration.

        Raises
        ------
        OSError
            If the checkpoint has no configuration.
        ValueError
            If the configuration names no architecture.
        """
        model_type: object = self.load_configuration().get("model_type")
        if not isinstance(model_type, str):
            raise ValueError(f"the configuration of {self.location} has no model_type.")
        return model_type

    def load_model[ModelT: PreTrainedModel](self, model_class: type[ModelT], **options: object) -> ModelT:
        """
        Load the model on the CPU.

        Parameters
        ----------
        model_class : type[ModelT]
            Model class for the architecture of the checkpoint.
        **options : object
            Further arguments of ``from_pretrained``, such as those of the constructor of the class.

        Returns
        -------
        ModelT
            Loaded model.

        Raises
        ------
        OSError
            If the checkpoint has no weights, or only pickled ones and ``is_pickle_allowed`` is False.
        ValueError
            If the checkpoint lacks weights of the model and ``is_incomplete_allowed`` is False.
        """
        from_pretrained: Callable[..., tuple[ModelT, Mapping[str, Collection[str]]]] = cast(
            Callable[..., tuple[ModelT, Mapping[str, Collection[str]]]], model_class.from_pretrained
        )
        # None prefers safetensors and else reads the pickle, which transformers opens with weights_only=True.
        model, loading_info = from_pretrained(
            use_safetensors=None if self.is_pickle_allowed else True,
            output_loading_info=True,
            **options,
            **self.keywords,
        )
        missing: list[str] = sorted(loading_info["missing_keys"])
        if missing and not self.is_incomplete_allowed:
            raise ValueError(f"{self.location} lacks {len(missing)} weights of {model_class.__name__}: {missing[:5]}")
        return model

    def load_image_processor(self) -> BaseImageProcessor:
        """
        Load the image processor of ``preprocessor_config.json`` or ``processor_config.json``.

        Returns
        -------
        BaseImageProcessor
            Image processor of the checkpoint.

        Raises
        ------
        OSError
            If the checkpoint has no image processor.
        ValueError
            If its image processor is Python code of the checkpoint.
        """
        return cast(BaseImageProcessor, AutoImageProcessor.from_pretrained(trust_remote_code=False, **self.keywords))

    def load_tokenizer(self) -> PreTrainedTokenizerBase:
        """
        Load the tokenizer.

        Returns
        -------
        PreTrainedTokenizerBase
            Tokenizer of the checkpoint.

        Raises
        ------
        OSError
            If the checkpoint has no tokenizer.
        ValueError
            If its tokenizer is Python code of the checkpoint.
        """
        return cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(trust_remote_code=False, **self.keywords))
