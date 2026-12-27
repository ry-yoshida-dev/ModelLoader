# model_loader

## Overview

One folder per format of weights. `model_loader` itself needs PyTorch only; `model_loader.transformers` needs the `transformers` extra.

## Components

| Component | Description |
| --------- | ----------- |
| [state_dict/](./state_dict/README.md) | `.pth` files of parameters by name. |
| [transformers/](./transformers/README.md) | Checkpoints of Hugging Face `transformers`. |
