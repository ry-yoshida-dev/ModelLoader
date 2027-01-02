# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.2.1] - 2026-12-30

### Fixed

- `StateDictLoader` reads files in the format before PyTorch 1.6 that hold NumPy arrays beside the parameters, such as
  the checkpoints of RTMW3D.

## [0.2.0] - 2026-12-29

### Changed

- **Breaking:** `TransformersLoader.load_model` refuses a checkpoint that lacks weights the model computes with,
  whose place `transformers` fills with random numbers after a mere warning. `is_incomplete_allowed` keeps the former
  behavior. Weights that never enter the computation may be missing, as in `facebook/mask2former-swin-*` and
  `Intel/dpt-large`.
- **Breaking:** `StateDictLoader.load` refuses a file with a parameter both with and without `removed_prefix`, of which
  one replaced the other.

### Fixed

- `TransformersLoader` never runs Python code of a checkpoint. It asked on the terminal whether to run the code of an
  image processor or tokenizer, and ran it when told so.
- `TransformersLoader.is_image_processor_included` finds image processors saved in `processor_config.json`, as
  `transformers` 5 saves them.
- `StateDictLoader` reads files in the format before PyTorch 1.6 that hold `torch.nn.Parameter` objects.
- `StateDictLoader` tells the format of a file by its first bytes, as `torch.load` does, so an archive appended to a
  pickle no longer hides that the file is in the format before PyTorch 1.6.

## [0.1.1] - 2026-12-28

### Fixed

- `StateDictLoader` refuses the format before PyTorch 1.6 with every PyTorch version unless `is_legacy_format_allowed`,
  not only since 2.16.

## [0.1.0] - 2026-12-27

### Added

- `StateDictLoader`, which reads the tensors of `.pth` files without running code from them, those saved before
  PyTorch 1.6 included.
- `TransformersLoader`, which loads the models, image processors, tokenizers and configurations of `transformers`
  checkpoints.
