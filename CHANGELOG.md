# Changelog

All notable changes to PixelQ are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First public release. Rebuilt from a course assignment trained for about 190k steps; its analysis is kept in docs/.

### Added

- Double DQN, dueling head, prioritized replay and 3-step returns
- Frame-efficient replay buffer (one frame per transition)
- Raw-score evaluation with sticky actions and no-op starts
- Resumable checkpoints and TensorBoard logging; 20 tests including real Amidar training
