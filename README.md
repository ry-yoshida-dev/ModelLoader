# ModelLoader

## Overview

`model_loader` turns weight files into PyTorch parameters and models, without running code the files may carry. It neither downloads weights nor checks their licenses: [ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader) does that before.

| Loader | Reads | Returns |
| ------ | ----- | ------- |
| `StateDictLoader` | `.pth` files written by `torch.save` | Tensors by parameter name |
| `TransformersLoader` | Checkpoints of Hugging Face `transformers`, a local folder or a Hub repository | Models, image processors, tokenizers and configurations |

Details are in [src/model_loader/](./src/model_loader/README.md).

## Installation

```bash
uv add model-loader --index ry-yoshida-dev=https://ry-yoshida-dev.github.io/python-index/simple/
# TransformersLoader: model-loader[transformers]
```

## Usage

```python
from pathlib import Path

from model_loader import StateDictLoader

network.load_state_dict(StateDictLoader().load(Path("osnet.pth")))
```

```python
from hugging_face_account import HubSettings
from transformers import CLIPModel

from model_loader.transformers import TransformersLoader

loader = TransformersLoader(HubSettings().pretrained_keywords("openai/clip-vit-base-patch16"))
model = loader.load_model(CLIPModel)
image_processor = loader.load_image_processor()
```
