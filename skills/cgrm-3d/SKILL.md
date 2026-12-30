---
name: cgrm-3d
description: Design parametric 3D mechanical CAD parts and scientific 3D models using the deterministic CGRM-3D CSG/SDF JSON IR, exporting watertight .STL/.OBJ meshes, exact physical diagnostics, and 4-view studio PNGs.
---

# CGRM-3D Parametric Modeling Skill

Use `cgrm-3d` to turn compact CSG JSON trees (`~150-400` tokens) into watertight 3D-printable `.stl` / `.obj` meshes, exact physical diagnostics (`volume_cm3`, `dimensions_mm`, `watertight`, `estimated_mass_g`), and `1600x900` 4-view studio sheets.

## Primitives (millimeters, Y-up)
- `box`: `size: [sx, sy, sz]`, optional `round`
- `sphere`: `radius`
- `cylinder`: `radius`, `height`, optional `round`
- `cone`: `radius_bottom`, `radius_top`, `height`
- `torus`: `major_radius`, `minor_radius`
- `capsule`: `radius`, `height`
- `hex_prism`: `radius`, `height`

## Boolean & Parametric Operations
- `union`, `subtract`, `intersect` (all support optional `smooth_k` fillet radius in mm)
- `polar_array` (`count`, `array_radius`, `axis`)
- `mirror` (`axis`)
- `shell` (`thickness`)
