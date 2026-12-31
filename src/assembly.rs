//! Multi-Part Assembly Engine: Exact SDF Collision / Interference / Clearance Audit,
//! Multi-Material Weighted Center of Mass, Static Tipping Stability, and CGRM-Sci SI Handoff.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::materials::{lookup_material, MaterialProps};
use crate::mesh::{extract_mesh, ExtractedMesh};
use crate::scene::{compile_node, CompiledNode, PartSpec, Vec3};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartSummary {
    pub name: String,
    pub material: MaterialProps,
    pub volume_mm3: f64,
    pub volume_cm3: f64,
    pub mass_g: f64,
    pub center_of_mass_mm: [f64; 3],
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub watertight: bool,
    pub external_solids: usize,
    pub internal_cavities: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairInteraction {
    pub part_a: String,
    pub part_b: String,
    /// "COLLISION" | "TOUCHING" | "CLEARANCE"
    pub status: String,
    /// Positive = minimum clearance gap (mm); Negative = maximum penetration depth (mm).
    pub min_signed_gap_mm: f64,
    pub penetration_mm: f64,
    pub clearance_mm: f64,
    pub interference_mm3: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact_point_mm: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SciQuantity {
    pub value: f64,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyReport {
    pub part_count: usize,
    pub total_volume_cm3: f64,
    pub total_mass_g: f64,
    pub weighted_center_of_mass_mm: [f64; 3],
    pub support_footprint_xz_mm: [f64; 4], // [min_x, max_x, min_z, max_z]
    pub tipping_stable: bool,
    pub any_collision: bool,
    pub parts: Vec<PartSummary>,
    pub interactions: Vec<PairInteraction>,
    /// Canonical SI quantities ready to assert directly into the core `CGRM` physics/chemistry engine.
    pub sci_handoff: BTreeMap<String, SciQuantity>,
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Evaluate exact interaction (collision penetration + volume, touching, or clearance gap)
/// between two compiled SDF parts and their extracted surface vertices.
fn analyze_pair(
    name_a: &str,
    node_a: &CompiledNode,
    mesh_a: &ExtractedMesh,
    name_b: &str,
    node_b: &CompiledNode,
    mesh_b: &ExtractedMesh,
) -> PairInteraction {
    let mut min_gap = f64::INFINITY;
    let mut best_pt = Vec3::default();

    // 1. Sample surface vertices of A against exact SDF of B (and vice versa)
    for tri in &mesh_a.triangles {
        for &v in &[tri.v0, tri.v1, tri.v2] {
            let db = node_b.eval_dist(v);
            if db < min_gap {
                min_gap = db;
                best_pt = v;
            }
        }
    }
    for tri in &mesh_b.triangles {
        for &v in &[tri.v0, tri.v1, tri.v2] {
            let da = node_a.eval_dist(v);
            if da < min_gap {
                min_gap = da;
                best_pt = v;
            }
        }
    }

    // 2. Check AABB overlap region for deep interior penetration & exact interference volume
    let ov_min = node_a.bounds_min.max_comp(node_b.bounds_min);
    let ov_max = node_a.bounds_max.min_comp(node_b.bounds_max);
    let mut interference_mm3 = 0.0_f64;

    if ov_min.x < ov_max.x && ov_min.y < ov_max.y && ov_min.z < ov_max.z {
        let span = ov_max.sub(ov_min);
        let max_s = span.x.max(span.y).max(span.z).max(0.5);
        let step = (max_s / 36.0).clamp(0.15, 2.0);
        let nx = ((span.x / step).ceil() as usize).clamp(2, 48);
        let ny = ((span.y / step).ceil() as usize).clamp(2, 48);
        let nz = ((span.z / step).ceil() as usize).clamp(2, 48);
        let dx = span.x / nx as f64;
        let dy = span.y / ny as f64;
        let dz = span.z / nz as f64;
        let voxel_vol = dx * dy * dz;

        let mut hit_count = 0usize;
        for iz in 0..nz {
            let z = ov_min.z + (iz as f64 + 0.5) * dz;
            for iy in 0..ny {
                let y = ov_min.y + (iy as f64 + 0.5) * dy;
                for ix in 0..nx {
                    let x = ov_min.x + (ix as f64 + 0.5) * dx;
                    let p = Vec3::new(x, y, z);
                    let da = node_a.eval_dist(p);
                    if da >= 0.0 {
                        continue;
                    }
                    let db = node_b.eval_dist(p);
                    if db < 0.0 {
                        hit_count += 1;
                        let pen = da.max(db); // negative; more negative = deeper inside both solids
                        if pen < min_gap {
                            min_gap = pen;
                            best_pt = p;
                        }
                    }
                }
            }
        }
        interference_mm3 = hit_count as f64 * voxel_vol;
    }

    let (status, penetration_mm, clearance_mm) = if min_gap < -0.05 || interference_mm3 > 0.05 {
        ("COLLISION", (-min_gap).max(0.0), 0.0)
    } else if min_gap <= 0.15 {
        ("TOUCHING", 0.0, min_gap.max(0.0))
    } else {
        ("CLEARANCE", 0.0, min_gap)
    };

    PairInteraction {
        part_a: name_a.into(),
        part_b: name_b.into(),
        status: status.into(),
        min_signed_gap_mm: round3(min_gap),
        penetration_mm: round3(penetration_mm),
        clearance_mm: round3(clearance_mm),
        interference_mm3: round2(interference_mm3),
        contact_point_mm: if min_gap.is_finite() {
            Some([round2(best_pt.x), round2(best_pt.y), round2(best_pt.z)])
        } else {
            None
        },
    }
}

pub fn analyze_assembly(parts_spec: &[PartSpec], resolution: usize) -> Result<AssemblyReport, String> {
    if parts_spec.is_empty() {
        return Err("Assembly 'parts' list is empty.".into());
    }
    if parts_spec.len() > 16 {
        return Err("Assembly supports up to 16 named parts.".into());
    }

    let part_res = resolution.clamp(28, 108);
    let mut compiled_parts: Vec<(String, MaterialProps, CompiledNode, ExtractedMesh)> = Vec::with_capacity(parts_spec.len());

    for ps in parts_spec {
        let mat = lookup_material(ps.material.as_deref(), ps.density_g_cm3.unwrap_or(1.24));
        let mut root_spec = ps.root.clone();
        if root_spec.color.is_none() {
            root_spec.color = Some(mat.default_color.clone());
        }
        let node = compile_node(&root_spec, 0)?;
        let mesh = extract_mesh(&node, &ps.name, part_res, mat.density_g_cm3)?;
        compiled_parts.push((ps.name.clone(), mat, node, mesh));
    }

    let mut total_mass_g = 0.0_f64;
    let mut total_vol_cm3 = 0.0_f64;
    let mut com_acc = Vec3::default();
    let mut global_min_y = f64::INFINITY;
    let mut max_voxel = 0.5_f64;
    let mut part_summaries = Vec::with_capacity(compiled_parts.len());

    for (name, mat, _, mesh) in &compiled_parts {
        let d = &mesh.diagnostics;
        let mass = d.volume_cm3 * mat.density_g_cm3;
        total_mass_g += mass;
        total_vol_cm3 += d.volume_cm3;
        com_acc = com_acc.add(Vec3::new(
            d.center_of_mass_mm[0] * mass,
            d.center_of_mass_mm[1] * mass,
            d.center_of_mass_mm[2] * mass,
        ));
        global_min_y = global_min_y.min(d.bbox_min_mm[1]);
        max_voxel = max_voxel.max(d.voxel_size_mm);

        part_summaries.push(PartSummary {
            name: name.clone(),
            material: mat.clone(),
            volume_mm3: d.volume_mm3,
            volume_cm3: d.volume_cm3,
            mass_g: round2(mass),
            center_of_mass_mm: d.center_of_mass_mm,
            bbox_min_mm: d.bbox_min_mm,
            bbox_max_mm: d.bbox_max_mm,
            watertight: d.watertight,
            external_solids: d.connected_components,
            internal_cavities: d.internal_cavities,
        });
    }

    let weighted_com = if total_mass_g > 1e-9 {
        com_acc.mul(1.0 / total_mass_g)
    } else {
        Vec3::default()
    };

    // Support footprint XZ: bounding box of all vertices touching the bottom support plane
    let support_tol = global_min_y + (max_voxel * 1.6).max(0.5);
    let mut fx_min = f64::INFINITY;
    let mut fx_max = f64::NEG_INFINITY;
    let mut fz_min = f64::INFINITY;
    let mut fz_max = f64::NEG_INFINITY;
    for (_, _, _, mesh) in &compiled_parts {
        for tri in &mesh.triangles {
            for &v in &[tri.v0, tri.v1, tri.v2] {
                if v.y <= support_tol {
                    fx_min = fx_min.min(v.x);
                    fx_max = fx_max.max(v.x);
                    fz_min = fz_min.min(v.z);
                    fz_max = fz_max.max(v.z);
                }
            }
        }
    }
    let tipping_stable = fx_min.is_finite()
        && weighted_com.x >= fx_min
        && weighted_com.x <= fx_max
        && weighted_com.z >= fz_min
        && weighted_com.z <= fz_max;

    // Pairwise collision / clearance checks
    let mut interactions = Vec::new();
    for i in 0..compiled_parts.len() {
        for j in (i + 1)..compiled_parts.len() {
            let (ref na, _, ref ca, ref ma) = compiled_parts[i];
            let (ref nb, _, ref cb, ref mb) = compiled_parts[j];
            interactions.push(analyze_pair(na, ca, ma, nb, cb, mb));
        }
    }
    let any_collision = interactions.iter().any(|p| p.status == "COLLISION");

    // Canonical SI quantities ready for CGRM-Sci exact physics/chemistry handoff
    let mut sci_handoff = BTreeMap::new();
    sci_handoff.insert("total_mass".into(), SciQuantity { value: (total_mass_g * 1e-3 * 1e6).round() / 1e6, unit: "kg".into() });
    sci_handoff.insert("total_volume".into(), SciQuantity { value: (total_vol_cm3 * 1e-6 * 1e9).round() / 1e9, unit: "m^3".into() });
    if total_vol_cm3 > 1e-9 {
        let eff_rho_kg_m3 = (total_mass_g / total_vol_cm3) * 1000.0;
        sci_handoff.insert("effective_density".into(), SciQuantity { value: round2(eff_rho_kg_m3), unit: "kg/m^3".into() });
    }
    for (idx, p) in part_summaries.iter().enumerate() {
        let key = format!("part{}_mass", idx + 1);
        sci_handoff.insert(key, SciQuantity { value: (p.mass_g * 1e-3 * 1e6).round() / 1e6, unit: "kg".into() });
        if p.material.yield_strength_mpa > 0.0 {
            sci_handoff.insert(
                format!("part{}_yield_strength", idx + 1),
                SciQuantity { value: p.material.yield_strength_mpa * 1e6, unit: "Pa".into() },
            );
        }
    }

    Ok(AssemblyReport {
        part_count: part_summaries.len(),
        total_volume_cm3: round3(total_vol_cm3),
        total_mass_g: round2(total_mass_g),
        weighted_center_of_mass_mm: [round2(weighted_com.x), round2(weighted_com.y), round2(weighted_com.z)],
        support_footprint_xz_mm: if fx_min.is_finite() {
            [round2(fx_min), round2(fx_max), round2(fz_min), round2(fz_max)]
        } else {
            [0.0; 4]
        },
        tipping_stable,
        any_collision,
        parts: part_summaries,
        interactions,
        sci_handoff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset_spec;

    #[test]
    fn test_assembly_clearance_and_weighted_com() {
        let spec = preset_spec("shaft_assembly").unwrap();
        let asm = analyze_assembly(&spec.parts, 64).unwrap();
        assert_eq!(asm.part_count, 2);
        assert!(!asm.any_collision, "0.5mm radial clearance shaft must NOT collide");
        assert_eq!(asm.interactions.len(), 1);
        assert_eq!(asm.interactions[0].status, "CLEARANCE");
        assert!(
            (asm.interactions[0].clearance_mm - 0.5).abs() < 0.15,
            "Expected ~0.5mm clearance, got {}",
            asm.interactions[0].clearance_mm
        );
        assert!(asm.tipping_stable);
        assert!(asm.sci_handoff.contains_key("total_mass"));
        assert!(asm.total_mass_g > 100.0);
    }

    #[test]
    fn test_assembly_detects_exact_collision_interference() {
        let mut spec = preset_spec("shaft_assembly").unwrap();
        // Make shaft radius 9.5mm inside an 8.5mm bore -> 1.0mm radial interference!
        spec.parts[1].root.radius = Some(9.5);
        let asm = analyze_assembly(&spec.parts, 60).unwrap();
        assert!(asm.any_collision);
        assert_eq!(asm.interactions[0].status, "COLLISION");
        assert!(asm.interactions[0].penetration_mm > 0.5);
        assert!(asm.interactions[0].interference_mm3 > 500.0);
    }
}
