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
- `capsule`: `radius`, `height` (without the round ends: the whole is `height + 2 * radius`)
- `hex_prism`: `radius` (center to flat side), `height`
- `strut`: `from: [x, y, z]`, `to: [x, y, z]`, `radius`

## Boolean & Parametric Operations
- `union`, `subtract`, `intersect` (all support optional `smooth_k` fillet radius in mm)
- `polar_array` (`count`, `array_radius`, `axis`)
- `linear_array` (`count`, `step: [dx, dy, dz]`, `centered`)
- `mirror` (`axis`): keeps the child and adds its reflection
- `shell` (`thickness`; half of the wall goes outside the child, so a 40 mm box with a 2 mm wall measures 41)

## Request
`{"title": "...", "material": "aluminum_6061", "resolution": 80, "root": {"op": "box", "size": [40, 20, 10]}}`, sent with `cgrm-3d build --stdin`. Use `parts: [{"name", "material", "root"}]` in place of `root` for an assembly. `cgrm-3d spec` prints the whole format.

- Every measure a shape lists is required, and a misspelt or extra field is an error. The error says how to fix the request.
- Volume, mass and size are those of the exact shape, with `volume_uncertainty_pct` as margin. The files (STL, GLB, OBJ) are its mesh: `mesh_volume_error_pct` and `warnings` say when it falls short.
- One part gives its SI quantities in `sci_handoff`, an assembly in `assembly.sci_handoff`.
- Read `warnings` before using the numbers. A request refused for thin details says which `resolution` it needs (up to 256).
- Between parts, `TOUCHING` means within 0.01 mm. `min_signed_gap_mm` is the gap, or minus the overlap.
