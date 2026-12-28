# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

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
