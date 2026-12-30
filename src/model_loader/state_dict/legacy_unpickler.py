import pickle
from typing import ClassVar, override


class LegacyUnpickler(pickle.Unpickler):
    """
    Unpickles checkpoints saved before PyTorch 1.6, admitting tensors and NumPy arrays in plain containers only.

    ``torch.load`` refuses ``weights_only=True`` for that format since PyTorch 2.16, and without it runs whatever a
    pickle names. Given this unpickler, it can only call the few functions below, which build tensors and arrays.
    Training checkpoints hold arrays beside the parameters, such as the keypoint colors in those of OpenMMLab.
    """

    ALLOWED_NAMES: ClassVar[frozenset[str]] = frozenset(
        {
            "_codecs.encode",
            "collections.OrderedDict",
            "numpy._core.multiarray._reconstruct",
            "numpy.core.multiarray._reconstruct",
            "numpy.dtype",
            "numpy.ndarray",
            "torch._utils._rebuild_parameter",
            "torch._utils._rebuild_tensor_v2",
            "torch.FloatStorage",
            "torch.LongStorage",
        }
    )

    @override
    def find_class(self, module_name: str, global_name: str, /) -> object:
        """
        Look up a name the pickle asks for.

        Parameters
        ----------
        module_name : str
            Module of the name.
        global_name : str
            Function or class.

        Returns
        -------
        object
            The function or class.

        Raises
        ------
        pickle.UnpicklingError
            If the name is not one of ``ALLOWED_NAMES``.
        """
        name: str = f"{module_name}.{global_name}"
        if name not in self.ALLOWED_NAMES:
            raise pickle.UnpicklingError(f"checkpoints may only hold tensors and arrays, but this one names {name}.")
        found: object = super().find_class(module_name, global_name)
        return found
