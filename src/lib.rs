//! CGRM-3D: Deterministic pure-Rust float64 parametric CSG/SDF CAD engine,
//! watertight Binary STL / GLB / OBJ mesher, multi-material assembly
//! collision/clearance/physics analyzer, and multi-view studio raymarcher.

pub mod assembly;
pub mod materials;
pub mod measure;
pub mod mesh;
pub mod render;
pub mod scene;

use std::time::Instant;

pub use assembly::{analyze_assembly, AssemblyReport, PairInteraction, PartSummary, SciQuantity};
pub use materials::{lookup_material, resolve_material, MaterialProps, MATERIALS};
pub use mesh::{extract_mesh, ExtractedMesh, GeometryDiagnostics};
pub use render::render_studio_sheet_png;
pub use scene::{compile_node, CompiledNode, NodeSpec, PartSpec, Scene3DSpec};

pub struct BuiltModel {
    pub compiled: CompiledNode,
    pub mesh: ExtractedMesh,
    pub studio_png: Option<Vec<u8>>,
}

/// Shapes, copies included, that the picture can hold.
const MAX_SHEET_SHAPES: f64 = 400.0;

/// Compile a `Scene3DSpec` (single-part `root` OR multi-part `parts` assembly)
/// into a watertight STL/GLB/OBJ mesh, exact physical diagnostics, collision/clearance audit, and optional 4-view PNG.
pub fn build_scene(spec: &Scene3DSpec, render_png: bool) -> Result<BuiltModel, String> {
    let density = spec.density_g_cm3;
    let no_material = "No material was given: the mass is for a density of 1.24 g/cm3 (PLA).";
    let mut guessed = false;
    let mut yield_mpa = 0.0;
    let (effective_root, assembly_opt, mat_name, eff_density) = if !spec.parts.is_empty() {
        if spec.root.is_some() {
            return Err("Give either 'root' (one part) or 'parts' (an assembly), not both.".into());
        }
        // A part with no material of its own takes the one of the scene.
        let mut parts = spec.parts.clone();
        for ps in parts.iter_mut().filter(|p| p.material.is_none() && p.density_g_cm3.is_none()) {
            ps.material = spec.material.clone();
            ps.density_g_cm3 = density;
            guessed |= ps.material.is_none() && density.is_none();
        }
        let asm = analyze_assembly(&parts, spec.resolution)?;
        let mut children = Vec::with_capacity(parts.len());
        for ps in &parts {
            let mat = resolve_material(ps.material.as_deref(), ps.density_g_cm3)?;
            let mut ch = ps.root.clone();
            if ch.color.is_none() {
                ch.color = Some(mat.default_color);
            }
            children.push(ch);
        }
        let mut union_root = node("union");
        union_root.children = children;
        let avg_rho = if asm.total_volume_cm3 > 1e-9 {
            asm.total_mass_g / asm.total_volume_cm3
        } else {
            1.24
        };
        (union_root, Some(asm), "multi_material_assembly".to_string(), avg_rho)
    } else if let Some(ref r) = spec.root {
        let mat = resolve_material(spec.material.as_deref(), density)?;
        guessed = spec.material.is_none() && density.is_none();
        yield_mpa = mat.yield_strength_mpa;
        (r.clone(), None, mat.name, mat.density_g_cm3)
    } else {
        return Err("Scene3DSpec must define either 'root' (single part) or non-empty 'parts' (assembly).".into());
    };

    let compiled = compile_node(&effective_root, 0)?;
    let mut mesh = extract_mesh(&compiled, &spec.title, spec.resolution, eff_density)?;
    mesh.diagnostics.material_name = mat_name;
    if let Some(asm) = assembly_opt {
        // Override global mass & weighted COM with exact multi-material values
        mesh.diagnostics.estimated_mass_g = asm.total_mass_g;
        mesh.diagnostics.center_of_mass_mm = asm.weighted_center_of_mass_mm;
        mesh.diagnostics.inertia_diagonal_kg_m2 = asm.inertia_diagonal_kg_m2;
        // What was said about a part is not said again about the whole.
        mesh.diagnostics.warnings.retain(|w| !asm.warnings.iter().any(|a| a.ends_with(w.as_str())));
        mesh.diagnostics.warnings.extend(asm.warnings.iter().cloned());
        mesh.diagnostics.assembly = Some(asm);
    } else {
        let d = &mesh.diagnostics;
        let mut si = vec![
            ("mass", d.estimated_mass_g * 1e-3, "kg"),
            ("volume", d.volume_mm3 * 1e-9, "m^3"),
            ("density", d.density_g_cm3 * 1e3, "kg/m^3"),
            ("surface_area", d.surface_area_mm2 * 1e-6, "m^2"),
        ];
        let com = mesh.mass_props.com;
        si.extend([("center_of_mass_x", com.x), ("center_of_mass_y", com.y), ("center_of_mass_z", com.z)].map(|(n, v)| (n, (v * 1e3).round() * 1e-6, "m")));
        let i = d.inertia_diagonal_kg_m2;
        si.extend([("inertia_xx", i[0], "kg*m^2"), ("inertia_yy", i[1], "kg*m^2"), ("inertia_zz", i[2], "kg*m^2")]);
        if yield_mpa > 0.0 {
            si.push(("yield_strength", yield_mpa * 1e6, "Pa"));
        }
        mesh.diagnostics.sci_handoff = si.into_iter().map(|(n, v, u)| (n.to_string(), SciQuantity { value: mesh::sig7(v), unit: u.into() })).collect();
    }

    if guessed {
        mesh.diagnostics.warnings.push(no_material.into());
    }

    // Each pixel of the sheet walks through the scene, so it costs far more than the mesh.
    let too_heavy = compiled.cost() > MAX_SHEET_SHAPES;
    if render_png && too_heavy {
        mesh.diagnostics.warnings.push(format!(
            "The picture was not drawn: the scene has {:.0} shapes, copies included, and the limit is {MAX_SHEET_SHAPES}. The model and its numbers are complete.",
            compiled.cost()
        ));
    }

    let studio_png = if render_png && !too_heavy {
        let t0 = Instant::now();
        let png = render_studio_sheet_png(&compiled, &mesh.diagnostics)?;
        mesh.diagnostics.render_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        Some(png)
    } else {
        None
    };
    Ok(BuiltModel { compiled, mesh, studio_png })
}

/// Anti-anchoring system prompt teaching any local or cloud LLM to emit exact deterministic
/// `CGRM-3D` v0.2 parametric CAD, molecular models, and multi-material collision-checked assemblies.
pub const LLM_3D_SYSTEM_PROMPT: &str = r##"You translate the USER'S EXACT 3D engineering or scientific request into ONE valid JSON object for CGRM-3D v0.2 (units: millimeters, Y-up).
NEVER copy placeholder values; ALWAYS use the user's exact dimensions, counts, materials, and positions. Output ONLY valid JSON.
Give every measure a shape lists: a missing, misspelt or extra field is an error. resolution (20..256, default 76) must leave several cells across the thinnest wall.

Schema A — Single solid part:
{"title":"<SHORT_TITLE>","resolution":80,"material":"<pla|petg|abs|aluminum_6061|steel_304|titanium_ti64|copper|brass|carbon_fiber|oak_wood|glass|water|silicon>","root":{ ... }}

Schema B — Multi-part assembly (computes per-part mass, COLLISION/CLEARANCE gaps, weighted COM, tipping stability & CGRM-Sci SI handoff):
{"title":"<SHORT_TITLE>","resolution":76,"parts":[{"name":"<PART_1>","material":"aluminum_6061","root":{...}},{"name":"<PART_2>","material":"steel_304","root":{...}}]}

Primitives (all accept optional translate:[x,y,z], rotate_deg:[rx,ry,rz], scale, color:"#RRGGBB"):
- "box": size:[sx,sy,sz], round?
- "sphere": radius
- "cylinder": radius, height, round? (along Y; rotate_deg:[90,0,0] for Z, [0,0,90] for X)
- "cone": radius_bottom, radius_top, height
- "torus": major_radius, minor_radius
- "capsule": radius, height (the round ends add radius at each side)
- "hex_prism": radius (center to flat side, half the wrench size), height
- "strut": from:[x1,y1,z1], to:[x2,y2,z2], radius (connects any two 3D points with ZERO Euler angles — ideal for chemical bonds, trusses, legs! its round ends reach radius beyond each point)

Operations:
- "union": children:[...], smooth_k?
- "subtract": children:[base, cutter1, ...], smooth_k? (cutters should extend slightly beyond walls for clean through-holes)
- "intersect": children:[a, b, ...], smooth_k?
- "polar_array": count (1..64), array_radius, axis:"x"|"y"|"z", children:[child] (every copy is whole, also off-axis)
- "linear_array": count (1..64), step:[dx,dy,dz], centered:true|false, children:[child] (ideal for heatsink fins, grids, bolt rows!)
- "mirror": axis:"x"|"y"|"z", children:[child] (keeps the child and adds its reflection)
- "shell": thickness, children:[child] (half of the wall goes outside the child)
Every primitive is centered on its translate. After building, read `warnings`: a hole that misses the piece is said there."##;

pub fn list_presets() -> &'static [&'static str] {
    &["gear", "flange", "benzene", "gyro_core", "heatsink", "shaft_assembly"]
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
        from: None,
        to: None,
        smooth_k: 0.0,
        count: None,
        array_radius: None,
        step: None,
        centered: true,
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
                material: Some("steel_304".into()),
                density_g_cm3: Some(7.93),
                root: Some(root),
                parts: vec![],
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
                material: Some("aluminum_6061".into()),
                density_g_cm3: Some(2.70),
                root: Some(root),
                parts: vec![],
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
                material: Some("pla".into()),
                density_g_cm3: Some(1.24),
                root: Some(root),
                parts: vec![],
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
                material: Some("pla".into()),
                density_g_cm3: Some(1.24),
                root: Some(root),
                parts: vec![],
            })
        }

        // 5. Extruded Aluminum CPU Heatsink (v0.2 linear_array fins + corner mounting bores)
        "heatsink" => {
            let mut base = node("box");
            base.size = Some([50.0, 6.0, 50.0]);
            base.round = Some(1.0);
            base.translate = [0.0, 3.0, 0.0];
            base.color = Some("#94A3B8".into());

            let mut fin = node("box");
            fin.size = Some([2.6, 20.0, 46.0]);
            fin.round = Some(0.5);
            fin.translate = [0.0, 15.0, 0.0];
            fin.color = Some("#CBD5E1".into());

            let mut fins = node("linear_array");
            fins.count = Some(7);
            fins.step = Some([5.4, 0.0, 0.0]);
            fins.centered = true;
            fins.children = vec![fin];

            let mut body = node("union");
            body.smooth_k = 0.6;
            body.children = vec![base, fins];

            let mut hole = node("cylinder");
            hole.radius = Some(2.2);
            hole.height = Some(14.0);
            hole.translate = [20.5, 3.0, 20.5];
            hole.color = Some("#F59E0B".into());

            let mut holes = node("polar_array");
            holes.count = Some(4);
            holes.array_radius = Some(0.0);
            holes.axis = Some("y".into());
            holes.children = vec![hole];

            let mut root = node("subtract");
            root.children = vec![body, holes];

            Ok(Scene3DSpec {
                title: "ALUMINUM CPU HEATSINK (7 LINEAR FINS)".into(),
                resolution: 88,
                material: Some("aluminum_6061".into()),
                density_g_cm3: Some(2.70),
                root: Some(root),
                parts: vec![],
            })
        }

        // 6. Bi-Material Mechanical Shaft-in-Housing Assembly (Exact Clearance + Weighted COM + Stability)
        "shaft_assembly" => {
            let mut block = node("box");
            block.size = Some([44.0, 24.0, 44.0]);
            block.round = Some(2.0);
            block.color = Some("#38BDF8".into());

            let mut bore = node("cylinder");
            bore.radius = Some(8.5);
            bore.height = Some(34.0);
            bore.color = Some("#0EA5E9".into());

            let mut housing = node("subtract");
            housing.children = vec![block, bore];

            let mut shaft = node("cylinder");
            shaft.radius = Some(8.0); // 0.50 mm radial clearance!
            shaft.height = Some(48.0);
            shaft.round = Some(0.8);
            shaft.translate = [0.0, 6.0, 0.0];
            shaft.color = Some("#F59E0B".into());

            Ok(Scene3DSpec {
                title: "BI-MATERIAL HOUSING + SHAFT CLEARANCE ASSEMBLY".into(),
                resolution: 76,
                material: None,
                density_g_cm3: Some(2.70),
                root: None,
                parts: vec![
                    PartSpec {
                        name: "aluminum_housing".into(),
                        material: Some("aluminum_6061".into()),
                        density_g_cm3: None,
                        root: housing,
                    },
                    PartSpec {
                        name: "steel_shaft".into(),
                        material: Some("steel_304".into()),
                        density_g_cm3: None,
                        root: shaft,
                    },
                ],
            })
        }

        other => Err(format!(
            "Unknown 3D preset '{other}'. Available presets: {}",
            list_presets().join(", ")
        )),
    }
}
