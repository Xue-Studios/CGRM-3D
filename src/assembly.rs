//! Multi-Part Assembly Engine: Exact SDF Collision / Interference / Clearance Audit,
//! Multi-Material Weighted Center of Mass, Static Tipping Stability, and CGRM-Sci SI Handoff.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::measure::{measure, Local};
use crate::materials::{resolve_material, MaterialProps};
use crate::mesh::{extract, sig7, ExtractedMesh, Triangle, MAX_MESH_WORK};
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
    /// "COLLISION" (overlap over 0.01 mm) | "TOUCHING" (within 0.01 mm) | "CLEARANCE"
    pub status: String,
    /// Positive = minimum clearance gap (mm); Negative = maximum penetration depth (mm).
    pub min_signed_gap_mm: f64,
    pub penetration_mm: f64,
    pub clearance_mm: f64,
    /// Volume that both parts occupy, counted on a grid: good to a few percent.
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
    /// About the center of mass, each part with its own density.
    pub inertia_diagonal_kg_m2: [f64; 3],
    pub support_footprint_xz_mm: [f64; 4], // [min_x, max_x, min_z, max_z]
    /// The center of mass falls inside the outline of what rests on the ground, and the
    /// assembly can lean at least one degree before it falls.
    pub tipping_stable: bool,
    pub any_collision: bool,
    pub warnings: Vec<String>,
    pub parts: Vec<PartSummary>,
    pub interactions: Vec<PairInteraction>,
    /// Canonical SI quantities ready to assert directly into the core `CGRM` physics/chemistry engine.
    pub sci_handoff: BTreeMap<String, SciQuantity>,
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Name, material, shape and mesh of a part.
type BuiltPart = (String, MaterialProps, CompiledNode, ExtractedMesh);

/// Two parts closer than this, or overlapping by less, are touching.
const CONTACT_MM: f64 = 0.01;

/// Walks from `p` to where `f` is smallest nearby.
fn descend(f: impl Fn(Vec3) -> f64, mut p: Vec3, mut step: f64) -> (f64, Vec3) {
    let mut best = f(p);
    while step > 1e-4 {
        let before = best;
        for (x, y, z) in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] {
            for side in [step, -step] {
                let q = p.add(Vec3::new(x, y, z).mul(side));
                let v = f(q);
                if v < best {
                    best = v;
                    p = q;
                }
            }
        }
        if best >= before - 1e-9 {
            step *= 0.5;
        }
    }
    (best, p)
}

/// Convex outline of the points (x, z), in order.
fn outline(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    let turn = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let half = |it: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut h: Vec<[f64; 2]> = Vec::new();
        for p in it {
            while h.len() > 1 && turn(h[h.len() - 2], h[h.len() - 1], p) <= 0.0 {
                h.pop();
            }
            h.push(p);
        }
        h.pop();
        h
    };
    let mut hull = half(&mut pts.iter().copied());
    hull.extend(half(&mut pts.iter().rev().copied()));
    hull
}

/// How far `p` is inside the outline (negative: outside).
fn margin(hull: &[[f64; 2]], p: [f64; 2]) -> f64 {
    if hull.len() < 3 {
        return -1.0;
    }
    (0..hull.len())
        .map(|i| {
            let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            (dx * (p[1] - a[1]) - dz * (p[0] - a[0])) / dx.hypot(dz)
        })
        .fold(f64::INFINITY, f64::min)
}

/// What rests on the ground: the outline of the points of the parts just above their
/// lowest height, and that height.
fn footprint(parts: &[BuiltPart]) -> (Vec<[f64; 2]>, f64) {
    let solid = |p: Vec3| parts.iter().map(|(_, _, node, _)| node.eval_dist(p)).fold(f64::INFINITY, f64::min);
    let points = || parts.iter().flat_map(|(_, _, _, m)| m.triangles.iter().flat_map(|t| [t.v0, t.v1, t.v2]));
    let cell = parts.iter().map(|(_, _, _, m)| m.diagnostics.voxel_size_mm).fold(0.0, f64::max);
    let low = points().min_by(|a, b| a.y.total_cmp(&b.y)).unwrap_or_default();
    // The mesh cuts round undersides a little short: look for the real lowest height.
    let height = |x: f64, z: f64| {
        let mut y = low.y - cell;
        for _ in 0..200 {
            let d = solid(Vec3::new(x, y, z));
            if d < 1e-6 || y > low.y + cell {
                break;
            }
            y += d;
        }
        y
    };
    let (ground, _) = descend(|p| height(p.x, p.z), low, cell);
    // Just above the ground, in proportion to the size: a flat base shows whole and a ball
    // shows hardly more than its point.
    let top = parts.iter().map(|(_, _, node, _)| node.bounds_max.y).fold(ground, f64::max);
    let level = ground + (1e-5 * (top - ground)).max(1e-5);
    let rests = |x: f64, z: f64| solid(Vec3::new(x, level, z)) <= 0.0;

    let near: Vec<[f64; 2]> = points().filter(|v| v.y < ground + 0.3 * cell).map(|v| [v.x, v.z]).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &near {
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    const N: usize = 160;
    let grid = (0..=N * N + 2 * N).map(|k| {
        let at = |i: usize, n: usize| lo[i] + (hi[i] - lo[i]) * n as f64 / N as f64;
        [at(0, k % (N + 1)), at(1, k / (N + 1))]
    });
    let pts: Vec<[f64; 2]> = near.iter().copied().chain(grid).collect();
    let kept: Vec<Option<[f64; 2]>> = pts.into_par_iter().map(|p| if rests(p[0], p[1]) { Some(p) } else { None }).collect();
    (outline(kept.into_iter().flatten().collect()), ground)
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
    // Outside both parts the two distances add up to at least the gap, and exactly to it
    // on the shortest line between them. Where the parts overlap, the sum is minus the
    // depth of the overlap. So the smallest sum answers both.
    let both = |p: Vec3| node_a.eval_dist(p) + node_b.eval_dist(p);

    // 1. Start from the closest point of either mesh
    let nearer = |a: (f64, Vec3), b: (f64, Vec3)| if b.0 < a.0 { b } else { a };
    let far = (f64::INFINITY, Vec3::default());
    let cell = mesh_a.diagnostics.voxel_size_mm.max(mesh_b.diagnostics.voxel_size_mm);
    let center = |t: &Triangle| t.v0.add(t.v1).add(t.v2).mul(1.0 / 3.0);
    let closest = |mesh: &ExtractedMesh, other: &CompiledNode| {
        // A first look at a few triangles gives a distance to beat. The others are only
        // measured when the box around the other part is not farther than that.
        let first = mesh.triangles.iter().step_by(97).map(|t| (both(center(t)), center(t))).fold(far, nearer);
        let to_box = |p: Vec3| {
            let d = other.bounds_min.sub(p).max_comp(p.sub(other.bounds_max)).max_comp(Vec3::default());
            d.len() - cell
        };
        mesh.triangles.iter().map(center).filter(|p| to_box(*p) <= first.0).map(|p| (both(p), p)).fold(first, nearer)
    };
    let (ca, cb) = (closest(mesh_a, node_b), closest(mesh_b, node_a));
    let (mut min_gap, mut best_pt) = if ca.0 <= cb.0 { ca } else { cb };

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
                        if da + db < min_gap {
                            min_gap = da + db;
                            best_pt = p;
                        }
                    }
                }
            }
        }
        // The space that both fill, measured like any other solid.
        let shared = |c: Vec3, r: f64| {
            let (a, b) = (node_a.near(c, r)?, node_b.near(c, r)?);
            Some(Local { cost: a.cost + b.cost, dist: move |p: Vec3| (a.dist)(p).max((b.dist)(p)) })
        };
        interference_mm3 = measure(&shared, ov_min, ov_max, 2e7).volume;
    }

    // 3. From there, walk to the exact place
    let (gap, pt) = descend(both, best_pt, cell);
    if gap < min_gap {
        (min_gap, best_pt) = (gap, pt);
    }

    let (status, penetration_mm, clearance_mm) = if min_gap < -CONTACT_MM {
        ("COLLISION", -min_gap, 0.0)
    } else if min_gap <= CONTACT_MM {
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
    if let Some(p) = parts_spec.iter().enumerate().find_map(|(i, p)| parts_spec[..i].iter().any(|q| q.name == p.name).then_some(p)) {
        return Err(format!("Two parts are called '{}', and the report could not tell them apart. Give each its own name.", p.name));
    }

    let max_work = MAX_MESH_WORK / parts_spec.len() as f64;
    let build = |ps: &PartSpec| {
        let mat = resolve_material(ps.material.as_deref(), ps.density_g_cm3)?;
        let mut root_spec = ps.root.clone();
        if root_spec.color.is_none() {
            root_spec.color = Some(mat.default_color.clone());
        }
        let node = compile_node(&root_spec, 0)?;
        let mesh = extract(&node, &ps.name, resolution, mat.density_g_cm3, false, max_work)?;
        Ok((ps.name.clone(), mat, node, mesh))
    };
    // All of them run before looking at errors, so the one reported is always the first.
    let built: Vec<Result<BuiltPart, String>> = parts_spec.par_iter().map(build).collect();
    let mut compiled_parts: Vec<BuiltPart> = Vec::with_capacity(parts_spec.len());
    for (ps, part) in parts_spec.iter().zip(built) {
        compiled_parts.push(part.map_err(|e| format!("Part '{}': {e}", ps.name))?);
    }

    let mut total_mass_g = 0.0_f64;
    let mut total_vol_cm3 = 0.0_f64;
    let mut com_acc = Vec3::default();
    let mut warnings = Vec::new();
    let mut part_summaries = Vec::with_capacity(compiled_parts.len());

    for (name, mat, _, mesh) in &compiled_parts {
        let d = &mesh.diagnostics;
        let mass = mesh.mass_props.volume / 1000.0 * mat.density_g_cm3;
        total_mass_g += mass;
        total_vol_cm3 += mesh.mass_props.volume / 1000.0;
        com_acc = com_acc.add(mesh.mass_props.com.mul(mass));
        warnings.extend(d.warnings.iter().map(|w| format!("Part '{name}': {w}")));

        part_summaries.push(PartSummary {
            name: name.clone(),
            material: mat.clone(),
            volume_mm3: d.volume_mm3,
            volume_cm3: d.volume_cm3,
            mass_g: sig7(mass),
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

    // Each part turns about its own center plus its mass times the distance squared.
    let mut inertia = [0.0_f64; 3];
    for (_, mat, _, mesh) in &compiled_parts {
        let m = mesh.mass_props;
        let kg = m.volume * 1e-6 * mat.density_g_cm3;
        let r = m.com.sub(weighted_com).mul(1e-3);
        let far = [r.y * r.y + r.z * r.z, r.x * r.x + r.z * r.z, r.x * r.x + r.y * r.y];
        for i in 0..3 {
            inertia[i] += m.inertia[i] + kg * far[i];
        }
    }

    let (hull, ground) = footprint(&compiled_parts);
    let span = |i: usize| hull.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0.min(p[i]), a.1.max(p[i])));
    let (fx, fz) = (span(0), span(1));
    let lean = margin(&hull, [weighted_com.x, weighted_com.z]) / (weighted_com.y - ground).max(1e-6);
    let tipping_stable = lean >= 1f64.to_radians().tan();

    // Pairwise collision / clearance checks: every part is measured against every other
    let load = |f: fn(&BuiltPart) -> f64| compiled_parts.iter().map(f).sum::<f64>();
    let work = load(|p| p.3.triangles.len() as f64) * load(|p| p.2.cost());
    if work > MAX_MESH_WORK {
        return Err("The assembly is too heavy to measure every part against the others. Use fewer copies, fewer parts or a lower resolution.".into());
    }
    let n = compiled_parts.len();
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    let interactions: Vec<PairInteraction> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let ((na, _, ca, ma), (nb, _, cb, mb)) = (&compiled_parts[i], &compiled_parts[j]);
            analyze_pair(na, ca, ma, nb, cb, mb)
        })
        .collect();
    let any_collision = interactions.iter().any(|p| p.status == "COLLISION");

    if any_collision {
        warnings.push("Some parts overlap: total mass, volume and inertia count the shared space twice.".into());
    }

    // Canonical SI quantities ready for CGRM-Sci exact physics/chemistry handoff
    let mut sci_handoff = BTreeMap::new();
    sci_handoff.insert("total_mass".into(), SciQuantity { value: sig7(total_mass_g * 1e-3), unit: "kg".into() });
    sci_handoff.insert("total_volume".into(), SciQuantity { value: sig7(total_vol_cm3 * 1e-6), unit: "m^3".into() });
    if total_vol_cm3 > 1e-9 {
        let eff_rho_kg_m3 = (total_mass_g / total_vol_cm3) * 1000.0;
        sci_handoff.insert("effective_density".into(), SciQuantity { value: round2(eff_rho_kg_m3), unit: "kg/m^3".into() });
    }
    for (n, mm) in [("center_of_mass_x", weighted_com.x), ("center_of_mass_y", weighted_com.y), ("center_of_mass_z", weighted_com.z)] {
        sci_handoff.insert(n.into(), SciQuantity { value: sig7((mm * 1e3).round() * 1e-6), unit: "m".into() });
    }
    for (n, v) in ["inertia_xx", "inertia_yy", "inertia_zz"].into_iter().zip(inertia) {
        sci_handoff.insert(n.into(), SciQuantity { value: sig7(v), unit: "kg*m^2".into() });
    }
    for (idx, p) in part_summaries.iter().enumerate() {
        let key = format!("part{}_mass", idx + 1);
        sci_handoff.insert(key, SciQuantity { value: sig7(p.mass_g * 1e-3), unit: "kg".into() });
        if p.material.yield_strength_mpa > 0.0 {
            sci_handoff.insert(
                format!("part{}_yield_strength", idx + 1),
                SciQuantity { value: p.material.yield_strength_mpa * 1e6, unit: "Pa".into() },
            );
        }
    }

    Ok(AssemblyReport {
        part_count: part_summaries.len(),
        total_volume_cm3: sig7(total_vol_cm3),
        total_mass_g: sig7(total_mass_g),
        weighted_center_of_mass_mm: [round2(weighted_com.x), round2(weighted_com.y), round2(weighted_com.z)],
        inertia_diagonal_kg_m2: inertia.map(sig7),
        support_footprint_xz_mm: if hull.is_empty() { [0.0; 4] } else { [round2(fx.0), round2(fx.1), round2(fz.0), round2(fz.1)] },
        tipping_stable,
        any_collision,
        warnings,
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
