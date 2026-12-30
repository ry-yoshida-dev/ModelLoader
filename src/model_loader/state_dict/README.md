# state_dict

## Overview

Pickled `.pth` files of parameters by name, opened admitting tensors only, and NumPy arrays beside them in the format before PyTorch 1.6.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `StateDictLoader`, the tensors of a file by parameter name. |
| [legacy_unpickler.py](./legacy_unpickler.py) | `LegacyUnpickler`, which reads files saved before PyTorch 1.6. |
