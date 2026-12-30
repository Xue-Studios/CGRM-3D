# CGRM-3D

> **Deterministic `float64` parametric 3D CSG/SDF CAD engine, guaranteed-watertight Binary `.STL`/`.GLB`/`.OBJ` mesher, multi-view studio raymarcher, and exact geometric diagnostics for LLMs.**

`CGRM-3D` is a modular, zero-eval, pure-Rust 3D geometry coprocessor built by **Xue Studios LLC** to plug cleanly into any local or cloud LLM pipeline (including `CGRM-Lab`, MCP servers, or standalone CLIs). An LLM emits a compact parametric CSG JSON tree (`~190–450` tokens), and `CGRM-3D` compiles it deterministically in IEEE-754 `float64` millimeters into:

1. **Watertight Binary `.STL`, Colored Binary glTF 2.0 `.GLB`, and Wavefront `.OBJ`** via 6-tetrahedron Kuhn Marching Tetrahedra (`0` ambiguous cracks, bit-exact `SHA-256`).
2. **`1600×900` 4-View Studio Engineering Sheet `.PNG`** (Hero 3/4 isometric perspective with PBR lighting, soft shadows & 5-tap SDF AO + Front/Top/Side orthographic views).
3. **Exact Geometric Diagnostics JSON ("3D Calipers"):** `volume_cm3`, `surface_area_mm2`, `dimensions_mm`, `center_of_mass_mm`, `watertight`, `open_boundary_edges`, `connected_components`, `floating_parts_warning`, `estimated_mass_g`, `stl_sha256`.

---

## Visual Showcase (100% Pure-Rust Raymarched Output — Zero GPU/Blender)

### Parametric 14-Tooth Spur Gear with Keyed Hub (`102,888` watertight tris · `66.8 ms` mesh)
![Parametric 14-Tooth Spur Gear 4-View Studio Sheet](docs/assets/gear.png)

### Bearing Mounting Flange with Smooth-Filleted Gussets (`162,176` watertight tris · `98.5 ms` mesh)
![Bearing Mounting Flange 4-View Studio Sheet](docs/assets/flange.png)

### Benzene `C6H6` 3D Molecular Model with Aromatic π-Rings (`53,204` watertight tris · `35.5 ms` mesh)
![Benzene C6H6 3D Molecular Model](docs/assets/benzene.png)

### CSG Gyroscopic Cage & Core (`323,768` watertight tris · `0` open edges)
![CSG Gyroscopic Cage 4-View Studio Sheet](docs/assets/gyro_core.png)

### Live Zero-Shot Local 7B LLM Generation — M16 Flanged Hex Nut (`196` output tokens · `2.48 s` LLM + `62 ms` Rust)
![Zero-Shot Local 7B M16 Flanged Hex Nut](docs/assets/ab_nut_7b.png)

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
