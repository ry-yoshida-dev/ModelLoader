from collections.abc import Callable
from dataclasses import dataclass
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
from transformers.utils import IMAGE_PROCESSOR_NAME


@dataclass(frozen=True)
class TransformersLoader:
    """
    Loads the parts of one checkpoint in the folder layout of Hugging Face ``transformers``.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache and offline mode of every ``from_pretrained`` call, as
        ``HubSettings.pretrained_keywords`` gives them.
    is_pickle_allowed : bool
        Whether weights without a safetensors file are read from their pickle, unpickling tensors only.
    """

    keywords: PretrainedKeywords
    is_pickle_allowed: bool = False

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
            False when ``preprocessor_config.json`` is missing, as in some CLIP conversions.
        """
        path: str | None = transformers.utils.hub.cached_file(
            self.location,
            IMAGE_PROCESSOR_NAME,
            revision=self.keywords["revision"],
            token=self.keywords["token"],
            cache_dir=self.keywords["cache_dir"],
            local_files_only=self.keywords["local_files_only"],
            _raise_exceptions_for_missing_entries=False,
        )
        return path is not None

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
        """
        from_pretrained: Callable[..., ModelT] = cast(Callable[..., ModelT], model_class.from_pretrained)
        # None prefers safetensors and else reads the pickle, which transformers opens with weights_only=True.
        return from_pretrained(use_safetensors=None if self.is_pickle_allowed else True, **options, **self.keywords)

    def load_image_processor(self) -> BaseImageProcessor:
        """
        Load the image processor of ``preprocessor_config.json``.

        Returns
        -------
        BaseImageProcessor
            Image processor of the checkpoint.

        Raises
        ------
        OSError
            If the checkpoint has no image processor.
        """
        return cast(BaseImageProcessor, AutoImageProcessor.from_pretrained(**self.keywords))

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
        """
        return cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(**self.keywords))
