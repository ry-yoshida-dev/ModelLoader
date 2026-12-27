# tests

## Overview

Tests on small files written by the tests, without network access.

## Components

| Component | Description |
| --------- | ----------- |
| [test_state_dict.py](./test_state_dict.py) | Nested and plain parameters, prefixes, the format before PyTorch 1.6, and refusal of anything but tensors. |
| [test_transformers.py](./test_transformers.py) | The parts of a local checkpoint folder, and refusal of pickled weights. |
