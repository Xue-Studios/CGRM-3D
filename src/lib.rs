//! CGRM-3D: Deterministic pure-Rust float64 parametric CSG/SDF CAD engine,
//! guaranteed-watertight Binary STL / OBJ mesher, and multi-view studio raymarcher.

pub mod mesh;
pub mod render;
pub mod scene;

use std::time::Instant;

pub use mesh::{extract_mesh, ExtractedMesh, GeometryDiagnostics};
pub use render::render_studio_sheet_png;
pub use scene::{compile_node, CompiledNode, NodeSpec, Scene3DSpec};

pub struct BuiltModel {
    pub compiled: CompiledNode,
    pub mesh: ExtractedMesh,
    pub studio_png: Option<Vec<u8>>,
}

/// Compile a `Scene3DSpec` into a watertight STL/OBJ mesh, exact diagnostics, and optional 4-view PNG.
pub fn build_scene(spec: &Scene3DSpec, render_png: bool) -> Result<BuiltModel, String> {
    let compiled = compile_node(&spec.root, 0)?;
    let mut mesh = extract_mesh(&compiled, &spec.title, spec.resolution, spec.density_g_cm3)?;
    let studio_png = if render_png {
        let t0 = Instant::now();
        let png = render_studio_sheet_png(&compiled, &mesh.diagnostics)?;
        mesh.diagnostics.render_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Some(png)
    } else {
        None
    };
    Ok(BuiltModel { compiled, mesh, studio_png })
}

/// Compact system prompt (<450 tokens) teaching any local or cloud LLM to emit
/// valid deterministic `CGRM-3D` parametric CAD / scientific 3D JSON.
pub const LLM_3D_SYSTEM_PROMPT: &str = r##"You are a deterministic 3D CAD & scientific geometry engineer using CGRM-3D (units: millimeters, Y-up).
Output ONLY a valid JSON object matching this exact schema (no prose outside JSON):
{
  "title": "Short English Title",
  "resolution": 76,
  "density_g_cm3": 1.24,
  "root": {
    "op": "subtract",
    "children": [
      { "op": "cylinder", "radius": 24, "height": 10, "round": 1.2, "color": "#38BDF8" },
      { "op": "cylinder", "radius": 8, "height": 16, "color": "#F59E0B" },
      {
        "op": "polar_array",
        "count": 6,
        "array_radius": 16,
        "axis": "y",
        "children": [{ "op": "cylinder", "radius": 2.6, "height": 16 }]
      }
    ]
  }
}
Primitives (all support optional translate:[x,y,z], rotate_deg:[rx,ry,rz], scale, color:"#RRGGBB"):
- "box": size:[sx,sy,sz], round?
- "sphere": radius
- "cylinder": radius, height, round? (along Y axis; rotate_deg:[90,0,0] for Z or [0,0,90] for X)
- "cone": radius_bottom, radius_top, height
- "torus": major_radius, minor_radius
- "capsule": radius, height
- "hex_prism": radius, height (hexagonal nut/bolt/prism along Y)
Operations:
- "union": children:[...], smooth_k? (smooth fillet blend in mm)
- "subtract": children:[base, cutter1, ...], smooth_k? (cutters must extend slightly beyond base walls for clean through-holes)
- "intersect": children:[a, b, ...], smooth_k?
- "polar_array": count (2..64), array_radius, axis:"x"|"y"|"z", children:[single_child]
- "mirror": axis:"x"|"y"|"z", children:[single_child]
- "shell": thickness, children:[single_child]"##;

pub fn list_presets() -> &'static [&'static str] {
    &["gear", "flange", "benzene", "gyro_core"]
}

fn node(op: &str) -> NodeSpec {
    NodeSpec {
        op: op.into(),
        translate: [0.0; 3],
        rotate_deg: [0.0; 3],
        scale: 1.0,
        color: None,
        size: None,
        radius: None,
        radius_bottom: None,
        radius_top: None,
        major_radius: None,
        minor_radius: None,
        height: None,
        round: None,
        smooth_k: 0.0,
        count: None,
        array_radius: None,
        axis: None,
        thickness: None,
        children: Vec::new(),
    }
}

pub fn preset_spec(name: &str) -> Result<Scene3DSpec, String> {
    match name.to_ascii_lowercase().as_str() {
        // 1. Precision 14-Tooth Parametric Spur Gear (Mechanical CAD)
        "gear" => {
            let mut body = node("cylinder");
            body.radius = Some(26.0);
            body.height = Some(10.0);
            body.round = Some(1.0);
            body.color = Some("#38BDF8".into());

            let mut hub = node("cylinder");
            hub.radius = Some(12.0);
            hub.height = Some(16.0);
            hub.round = Some(1.2);
            hub.color = Some("#0EA5E9".into());

            let mut tooth = node("box");
            tooth.size = Some([7.5, 9.6, 5.2]);
            tooth.round = Some(0.9);
            tooth.color = Some("#7DD3FC".into());

            let mut teeth = node("polar_array");
            teeth.count = Some(14);
            teeth.array_radius = Some(27.0);
            teeth.axis = Some("y".into());
            teeth.children = vec![tooth];

            let mut base = node("union");
            base.smooth_k = 0.8;
            base.children = vec![body, hub, teeth];

            // Center shaft bore + keyway slot + 6 weight-reduction holes
            let mut shaft = node("cylinder");
            shaft.radius = Some(5.5);
            shaft.height = Some(24.0);
            shaft.color = Some("#F59E0B".into());

            let mut keyway = node("box");
            keyway.size = Some([3.0, 24.0, 3.0]);
            keyway.translate = [5.5, 0.0, 0.0];
            keyway.color = Some("#F59E0B".into());

            let mut hole = node("cylinder");
            hole.radius = Some(3.6);
            hole.height = Some(16.0);
            hole.color = Some("#94A3B8".into());

            let mut holes = node("polar_array");
            holes.count = Some(6);
            holes.array_radius = Some(18.0);
            holes.axis = Some("y".into());
            holes.children = vec![hole];

            let mut root = node("subtract");
            root.children = vec![base, shaft, keyway, holes];

            Ok(Scene3DSpec {
                title: "PARAMETRIC 14-TOOTH SPUR GEAR (KEYED HUB)".into(),
                resolution: 88,
                density_g_cm3: 7.85, // Steel
                root,
            })
        }

        // 2. Aerospace Bearing Flange Bracket (Smooth Fillets + Bolt Circle + Gussets)
        "flange" => {
            let mut plate = node("box");
            plate.size = Some([56.0, 7.0, 56.0]);
            plate.round = Some(2.5);
            plate.translate = [0.0, -14.0, 0.0];
            plate.color = Some("#3B82F6".into());

            let mut boss = node("cylinder");
            boss.radius = Some(15.0);
            boss.height = Some(32.0);
            boss.round = Some(1.6);
            boss.translate = [0.0, 2.0, 0.0];
            boss.color = Some("#60A5FA".into());

            let mut collar = node("torus");
            collar.major_radius = Some(15.5);
            collar.minor_radius = Some(2.6);
            collar.translate = [0.0, 14.5, 0.0];
            collar.color = Some("#93C5FD".into());

            let mut rib = node("box");
            rib.size = Some([12.0, 18.0, 4.0]);
            rib.round = Some(0.8);
            rib.translate = [15.5, -5.0, 0.0];
            rib.color = Some("#2563EB".into());

            let mut ribs = node("polar_array");
            ribs.count = Some(4);
            ribs.array_radius = Some(0.0);
            ribs.axis = Some("y".into());
            ribs.children = vec![rib];

            let mut solid = node("union");
            solid.smooth_k = 2.8;
            solid.children = vec![plate, boss, collar, ribs];

            // Precision bearing bore + 4 corner mounting holes
            let mut bore = node("cylinder");
            bore.radius = Some(9.0);
            bore.height = Some(50.0);
            bore.color = Some("#F59E0B".into());

            let mut bolt = node("cylinder");
            bolt.radius = Some(3.2);
            bolt.height = Some(18.0);
            bolt.translate = [0.0, -14.0, 0.0];
            bolt.color = Some("#FBBF24".into());

            let mut bolts = node("polar_array");
            bolts.count = Some(4);
            bolts.array_radius = Some(28.5);
            bolts.axis = Some("y".into());
            bolts.rotate_deg = [0.0, 45.0, 0.0];
            bolts.children = vec![bolt];

            let mut root = node("subtract");
            root.children = vec![solid, bore, bolts];

            Ok(Scene3DSpec {
                title: "BEARING MOUNTING FLANGE (FILLETED GUSSETS)".into(),
                resolution: 84,
                density_g_cm3: 2.70, // 6061 Aluminum
                root,
            })
        }

        // 3. Benzene C6H6 Molecular Model (Scientific 3D Chemistry — CPK Colors + Pi-Ring)
        "benzene" => {
            let mut carbon = node("sphere");
            carbon.radius = Some(5.2);
            carbon.color = Some("#334155".into()); // CPK Carbon slate

            let mut c_ring = node("polar_array");
            c_ring.count = Some(6);
            c_ring.array_radius = Some(15.0);
            c_ring.axis = Some("y".into());
            c_ring.children = vec![carbon];

            let mut hydrogen = node("sphere");
            hydrogen.radius = Some(3.4);
            hydrogen.color = Some("#E2E8F0".into()); // CPK Hydrogen white

            let mut h_ring = node("polar_array");
            h_ring.count = Some(6);
            h_ring.array_radius = Some(26.5);
            h_ring.axis = Some("y".into());
            h_ring.children = vec![hydrogen];

            let mut ch_bond = node("capsule");
            ch_bond.radius = Some(1.65);
            ch_bond.height = Some(11.0);
            ch_bond.rotate_deg = [0.0, 0.0, 90.0];
            ch_bond.translate = [20.5, 0.0, 0.0];
            ch_bond.color = Some("#94A3B8".into());

            let mut ch_bonds = node("polar_array");
            ch_bonds.count = Some(6);
            ch_bonds.array_radius = Some(0.0);
            ch_bonds.axis = Some("y".into());
            ch_bonds.children = vec![ch_bond];

            // Aromatic C-C hexagonal backbone + delocalized pi-electron torus
            let mut cc_ring = node("torus");
            cc_ring.major_radius = Some(14.6);
            cc_ring.minor_radius = Some(2.1);
            cc_ring.color = Some("#64748B".into());

            let mut pi_upper = node("torus");
            pi_upper.major_radius = Some(11.8);
            pi_upper.minor_radius = Some(1.1);
            pi_upper.translate = [0.0, 4.8, 0.0];
            pi_upper.color = Some("#38BDF8".into());

            let mut pi_lower = node("torus");
            pi_lower.major_radius = Some(11.8);
            pi_lower.minor_radius = Some(1.1);
            pi_lower.translate = [0.0, -4.8, 0.0];
            pi_lower.color = Some("#38BDF8".into());

            let mut root = node("union");
            root.smooth_k = 0.6;
            root.children = vec![c_ring, h_ring, ch_bonds, cc_ring, pi_upper, pi_lower];

            Ok(Scene3DSpec {
                title: "BENZENE C6H6 MOLECULAR MODEL (AROMATIC PI-RINGS)".into(),
                resolution: 86,
                density_g_cm3: 1.24,
                root,
            })
        }

        // 4. CSG Torture Test — Hollowed Intersected Cube-Sphere + 3 Orthogonal Bores + Core
        "gyro_core" => {
            let mut cube = node("box");
            cube.size = Some([36.0, 36.0, 36.0]);
            cube.round = Some(2.0);
            cube.color = Some("#14B8A6".into());

            let mut sph = node("sphere");
            sph.radius = Some(23.5);
            sph.color = Some("#2DD4BF".into());

            let mut outer = node("intersect");
            outer.children = vec![cube, sph];

            let mut bore_y = node("cylinder");
            bore_y.radius = Some(11.0);
            bore_y.height = Some(50.0);
            bore_y.color = Some("#0F766E".into());

            let mut bore_x = node("cylinder");
            bore_x.radius = Some(11.0);
            bore_x.height = Some(50.0);
            bore_x.rotate_deg = [0.0, 0.0, 90.0];
            bore_x.color = Some("#0F766E".into());

            let mut bore_z = node("cylinder");
            bore_z.radius = Some(11.0);
            bore_z.height = Some(50.0);
            bore_z.rotate_deg = [90.0, 0.0, 0.0];
            bore_z.color = Some("#0F766E".into());

            let mut cage = node("subtract");
            cage.children = vec![outer, bore_y, bore_x, bore_z];

            let mut core = node("sphere");
            core.radius = Some(9.2);
            core.color = Some("#F59E0B".into());

            let mut ring_x = node("torus");
            ring_x.major_radius = Some(13.2);
            ring_x.minor_radius = Some(1.8);
            ring_x.rotate_deg = [90.0, 0.0, 0.0];
            ring_x.color = Some("#FBBF24".into());

            let mut ring_z = node("torus");
            ring_z.major_radius = Some(13.2);
            ring_z.minor_radius = Some(1.8);
            ring_z.rotate_deg = [0.0, 0.0, 90.0];
            ring_z.color = Some("#FBBF24".into());

            let mut root = node("union");
            root.smooth_k = 0.7;
            root.children = vec![cage, core, ring_x, ring_z];

            Ok(Scene3DSpec {
                title: "CSG GYROSCOPIC CAGE & FLOATING CORE".into(),
                resolution: 84,
                density_g_cm3: 1.24,
                root,
            })
        }

        other => Err(format!(
            "Unknown 3D preset '{other}'. Available presets: {}",
            list_presets().join(", ")
        )),
    }
}
