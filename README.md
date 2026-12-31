# CGRM-3D

> **Deterministic `float64` parametric 3D CSG/SDF CAD engine, watertight Binary `.STL`/`.GLB`/`.OBJ` mesher, multi-material assembly collision/clearance/physics analyzer, `CGRM-Sci` SI handoff, and multi-view studio raymarcher for LLMs.**

`CGRM-3D` v0.2.0 is a modular, zero-eval, pure-Rust 3D geometry & physical assembly coprocessor (`~785 KB` release binary) built by **Xue Studios LLC** to plug cleanly into any local or cloud LLM pipeline (including `CGRM-Lab`, MCP servers, or standalone CLIs). An LLM emits a compact parametric CSG or multi-part `assembly` JSON tree, and `CGRM-3D` compiles it deterministically in IEEE-754 `float64` millimeters into:

1. **Watertight Binary `.STL`, Colored Binary glTF 2.0 `.GLB`, and Wavefront `.OBJ`** via 6-tetrahedron Kuhn Marching Tetrahedra with **Simulation of Simplicity** + exact grid-edge topological keys (`0` seam cracks, same `SHA-256` on every run).
2. **`1600×900` 4-View Studio Engineering Sheet `.PNG`** (Hero 3/4 isometric perspective with PBR lighting, soft shadows & 5-tap SDF AO + Front/Top/Side orthographic views).
3. **Physical Diagnostics & Multi-Material Assembly Audit ("3D Calipers + Physics"):** `volume_cm3`, `surface_area_mm2`, `dimensions_mm`, `center_of_mass_mm`, `inertia_diagonal_kg_m2`, `voxel_size_mm`, `watertight`, `connected_components` (external solids) vs `internal_cavities`, `thin_wall_warning`, `volume_uncertainty_pct`, `mesh_volume_error_pct`, `warnings`, 13 built-in engineering materials (`aluminum_6061`, `steel_304`, `titanium_ti64`, `copper`, `pla`, `carbon_fiber`, etc.), pairwise **`COLLISION` / `TOUCHING` / `CLEARANCE`** audit (`penetration_mm`, `interference_mm3`, `clearance_mm`), `tipping_stable`, and canonical SI **`sci_handoff`** quantities ready for the core `CGRM` physics/chemistry kernel.

---

## Visual Showcase (100% Pure-Rust Raymarched Output — Zero GPU/Blender)

### Parametric 14-Tooth Spur Gear with Keyed Hub (`111,076` watertight tris · `66.8 ms` mesh)
![Parametric 14-Tooth Spur Gear 4-View Studio Sheet](docs/assets/gear.png)

### Bearing Mounting Flange with Smooth-Filleted Gussets (`159,712` watertight tris · `98.5 ms` mesh)
![Bearing Mounting Flange 4-View Studio Sheet](docs/assets/flange.png)

### Benzene `C6H6` 3D Molecular Model with Aromatic π-Rings (`52,676` watertight tris · `35.5 ms` mesh)
![Benzene C6H6 3D Molecular Model](docs/assets/benzene.png)

### CSG Gyroscopic Cage & Core (`323,768` watertight tris · `0` open edges)
![CSG Gyroscopic Cage 4-View Studio Sheet](docs/assets/gyro_core.png)

### Live Zero-Shot Local 7B LLM Generation — M16 Flanged Hex Nut (`196` output tokens · `2.48 s` LLM + `62 ms` Rust)
![Zero-Shot Local 7B M16 Flanged Hex Nut](docs/assets/ab_nut_7b.png)

### Extruded Aluminum CPU Heatsink — `linear_array` + Exact Corner Bores (`v0.2.0` · `50×25×50 mm`)
![Aluminum CPU Heatsink 4-View Studio Sheet](docs/assets/heatsink.png)

### Bi-Material Housing + Steel Shaft Assembly — `0.500 mm` Clearance Audit & Weighted COM (`v0.2.0`)
![Bi-Material Housing and Shaft Assembly](docs/assets/shaft_assembly.png)

---

## Pure-Rust Precision & Assembly Stress Tests (v0.2.0)

| Benchmark | Exact Reference | `CGRM-3D v0.2.0` Measured | Result |
| :--- | :--- | :--- | :--- |
| **Hollow Cylinder (`R=20, r=5, H=20 mm`, `res=144`)** | `23,561.94 mm³`, `[40, 20, 40] mm` | `23,556.92 mm³` (**`0.021%` error**), `[40, 20, 40] mm` | `watertight: true` (`0` open edges, `221.6 ms`) |
| **3 Disconnected Solids (Box-on-Grid SoS)** | `3` external solids, `0` open edges | `external_solids: 3`, `watertight: true`, `floating_warn: true` | `0` seam cracks |
| **Closed `shell` (`1.0 mm` wall, `res=144`)** | `1` solid, `1` cavity (NOT floating) | `external_solids: 1`, `internal_cavities: 1`, `floating_warn: false` | Exact cavity classification + `thin_wall_warning` |
| **Off-Axis `polar_array` (4× `R=4, H=10 mm`)** | `2,010.6 mm³` | `1,995.4 mm³` (`0.76%` error, `0%` sector clipping) | Fixed multi-instance evaluation |
| **Bi-Material `shaft_assembly` (Al 6061 + Steel 304)** | `0.500 mm` radial clearance | `CLEARANCE = 0.500 mm`, `185.89 g`, `tipping_stable: true` | Full `sci_handoff` SI output |

Volume, mass, center of mass, inertia, surface and size are measured on the shape itself and not on its mesh, which cuts edges and tips short. `volume_uncertainty_pct` is the margin of the volume, usually a few hundredths of a percent. `mesh_volume_error_pct` says how much the files (STL, GLB, OBJ) lose, and `warnings` says it when it matters, as with the tip of a cone. When the mesh would be off by over 10%, or a piece is thinner than one cell, the request is refused with the resolution it needs. A misspelt field, a missing size or an unknown material is an error too, and a cutter that cuts nothing is a warning.

---

## Head-to-Head A/B Benchmark (Local 7B Model — M16 Flanged Hex Nut)

| Metric | Without `CGRM-3D` (Raw `.OBJ`) | With `CGRM-3D` Backpack | Gain |
| :--- | :---: | :---: | :---: |
| Output tokens generated | `877 tok` | **`196 tok`** | **4.5× fewer output tokens** |
| Local LLM latency | `12.67 s` | **`2.48 s`** (+`62 ms` Rust) | **5.0× faster** |
| Valid 3D triangles | `12` (`18` invalid refs) | **`102,248`** | **8,520× geometry resolution** |
| Watertight / 3D-printable | No (`16` open edges) | **Yes (`0` open, `1` part)** | **Print-ready manifold** |
| Measured volume | `311.65 mm³` (96% error) | **`8,035.06 mm³` (`63.1 g`)** | **Exact engineering volume** |

## Quick Start

```bash
cargo test
cargo build --release

# Build built-in CAD & scientific 3D presets (.stl + colored .glb + .obj + 4-view .png)
./target/release/cgrm-3d preset gear --stl renders/gear.stl --glb renders/gear.glb --png renders/gear.png
./target/release/cgrm-3d preset flange --stl renders/flange.stl --glb renders/flange.glb --png renders/flange.png
./target/release/cgrm-3d preset benzene --stl renders/benzene.stl --glb renders/benzene.glb --png renders/benzene.png
./target/release/cgrm-3d preset gyro_core --stl renders/gyro_core.stl --glb renders/gyro_core.glb --png renders/gyro_core.png
./target/release/cgrm-3d preset heatsink --stl renders/heatsink.stl --glb renders/heatsink.glb --png renders/heatsink.png
./target/release/cgrm-3d preset shaft_assembly --stl renders/shaft_assembly.stl --glb renders/shaft_assembly.glb --png renders/shaft_assembly.png

# Build custom LLM JSON model
./target/release/cgrm-3d build --in examples/gear.json --stl out.stl --glb out.glb --png out.png

# Print compact LLM system prompt
./target/release/cgrm-3d spec
```

## Governance, Security & License

- **License:** [Apache License, Version 2.0](LICENSE) — see [NOTICE](NOTICE).
- **Security:** See [SECURITY.md](SECURITY.md) (`security@xuestudios.com`).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Copyright 2026 **Xue Studios LLC** ([xuestudios.com](https://xuestudios.com)).
