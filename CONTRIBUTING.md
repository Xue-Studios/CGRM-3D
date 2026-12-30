# Contributing to CGRM-3D

Thank you for your interest in contributing to **CGRM-3D**, an open-source deterministic 3D CAD coprocessor maintained by **Xue Studios LLC** (`https://xuestudios.com`).

## Development Guidelines

1. **Zero external runtime dependencies:** Keep SDF evaluation, watertight meshing, STL/GLB/OBJ export, and multi-view raymarching 100% pure Rust (`float64`) without requiring OpenGL, Blender, OpenSCAD, or system fonts.
2. **Watertight & bit-exact guarantees:** Extracted meshes must preserve strict watertightness (`open_boundary_edges == 0`) and identical `STL SHA-256` hashes across repeated runs.
3. **Tests & zero warnings:** Before opening a Pull Request, ensure:
   ```bash
   cargo test
   cargo build --release
   ```
   pass cleanly with zero compiler warnings.
4. **No private or binary clutter:** Never commit local paths, secrets, API keys, or generated `.stl`/`.glb`/`.obj` artifacts outside curated `docs/assets/` previews.

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch.
2. Add unit tests for every new 3D primitive, CSG operator, geometric diagnostic, or bug fix.
3. Use clear, conventional commit messages (`feat:`, `fix:`, `docs:`, `test:`).

## Licensing & Contributor Agreement

By submitting a Pull Request or other contribution to this repository, you agree that:

1. Your contribution is your original work (or you have the legal right to submit it).
2. Your contribution is licensed under the **Apache License, Version 2.0** (matching `LICENSE`).
3. You grant **Xue Studios LLC** a perpetual, worldwide, non-exclusive, irrevocable license to use, sublicense, distribute, and incorporate your contribution in both open-source releases and commercial/educational software products developed by Xue Studios LLC.
