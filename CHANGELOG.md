# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Added

- Gaia20 URDF, MJCF, current mass/inertia parameters, and CAD collision meshes.
- Pantheon15Q URDF, MJCF, meshes, training configuration, and evaluation support.
- Gaia20 sim-to-real deployment through the PyPI `handsdk` package.

### Changed

- Renamed the project and Python package to `stella-reorientation` and `stella_reorientation`.
- Renamed Gaia public APIs and task IDs to Gaia20.
- Consolidated robot models and meshes into self-contained package directories.

### Removed

- Legacy robot bindings and hardware SDK integration unrelated to Gaia20 and Pantheon15Q.
- Vendored Hand SDK lookup and obsolete experiment history.
