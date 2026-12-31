//! Guaranteed-watertight deterministic pure-Rust 3D mesh extraction using
//! 6-tetrahedron Kuhn Marching Tetrahedra, exact geometric diagnostics
//! (signed volume, surface area, center of mass, watertight manifold audit),
//! and canonical Binary STL + Wavefront OBJ exporters.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::assembly::AssemblyReport;
use crate::scene::{CompiledNode, Vec3};

#[derive(Debug, Clone)]
pub struct Triangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub normal: Vec3,
    /// Exact grid-edge topological keys for crack-free, quantization-free watertightness!
    pub edge_keys: [(usize, usize); 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryDiagnostics {
    pub title: String,
    pub resolution: usize,
    pub voxel_size_mm: f64,
    pub triangles: usize,
    pub vertices: usize,
    pub volume_mm3: f64,
    pub volume_cm3: f64,
    pub surface_area_mm2: f64,
    pub bbox_min_mm: [f64; 3],
    pub bbox_max_mm: [f64; 3],
    pub dimensions_mm: [f64; 3],
    pub center_of_mass_mm: [f64; 3],
    pub inertia_diagonal_kg_m2: [f64; 3],
    pub watertight: bool,
    pub open_boundary_edges: usize,
    pub connected_components: usize,
    pub internal_cavities: usize,
    pub floating_parts_warning: bool,
    pub thin_wall_warning: bool,
    pub material_name: String,
    pub density_g_cm3: f64,
    pub estimated_mass_g: f64,
    pub stl_sha256: String,
    pub mesh_ms: f64,
    pub render_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assembly: Option<AssemblyReport>,
}

#[derive(Debug, Clone)]
pub struct ExtractedMesh {
    pub triangles: Vec<Triangle>,
    pub stl_bytes: Vec<u8>,
    pub glb_bytes: Vec<u8>,
    pub obj_text: String,
    pub diagnostics: GeometryDiagnostics,
}

/// 6-tetrahedron Kuhn decomposition of a unit cube (0..7 corner indices).
/// All 6 tetrahedra share the main diagonal (0 -> 7) and have identical positive orientation,
/// guaranteeing 100% crack-free, watertight manifold meshes across adjacent cubes!
/// Corner indexing: bit0 = +x, bit1 = +y, bit2 = +z.
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 7, 5],
    [0, 5, 7, 4],
    [0, 4, 7, 6],
    [0, 6, 7, 2],
    [0, 2, 7, 3],
];

#[inline]
fn interp(p0: Vec3, d0: f64, p1: Vec3, d1: f64) -> Vec3 {
    let denom = d1 - d0;
    let t = if denom.abs() > 1e-12 {
        (-d0 / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    Vec3::new(
        p0.x + (p1.x - p0.x) * t,
        p0.y + (p1.y - p0.y) * t,
        p0.z + (p1.z - p0.z) * t,
    )
}

#[inline]
fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

#[inline]
fn push_oriented_tri(
    out: &mut Vec<Triangle>,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    ka: (usize, usize),
    kb: (usize, usize),
    kc: (usize, usize),
    ref_dir: Vec3,
) {
    let e1 = b.sub(a);
    let e2 = c.sub(a);
    let n = e1.cross(e2);
    let l = n.len();
    let unit_n = if l > 1e-18 {
        n.mul(1.0 / l)
    } else {
        ref_dir.normalize()
    };
    if n.dot(ref_dir) >= 0.0 {
        out.push(Triangle { v0: a, v1: b, v2: c, normal: unit_n, edge_keys: [ka, kb, kc] });
    } else {
        out.push(Triangle { v0: a, v1: c, v2: b, normal: unit_n.mul(-1.0), edge_keys: [ka, kc, kb] });
    }
}

/// Polygonize one tetrahedron `(pts[0..4], vals[0..4], gids[0..4])` where inside is `val < 0.0`.
/// Because grid SDF values apply Simulation of Simplicity (never exact 0.0), every cut edge is
/// strictly interior and uniquely keyed by `(min(gid_a, gid_b), max(gid_a, gid_b))`.
#[inline]
fn polygonize_tet(pts: [Vec3; 4], vals: [f64; 4], gids: [usize; 4], out: &mut Vec<Triangle>) {
    let mut inside = [0usize; 4];
    let mut outside = [0usize; 4];
    let mut n_in = 0usize;
    let mut n_out = 0usize;
    for i in 0..4 {
        if vals[i] < 0.0 {
            inside[n_in] = i;
            n_in += 1;
        } else {
            outside[n_out] = i;
            n_out += 1;
        }
    }
    if n_in == 0 || n_in == 4 {
        return;
    }

    if n_in == 1 {
        let i0 = inside[0];
        let o0 = outside[0];
        let o1 = outside[1];
        let o2 = outside[2];
        let p0 = interp(pts[i0], vals[i0], pts[o0], vals[o0]);
        let p1 = interp(pts[i0], vals[i0], pts[o1], vals[o1]);
        let p2 = interp(pts[i0], vals[i0], pts[o2], vals[o2]);
        let k0 = edge_key(gids[i0], gids[o0]);
        let k1 = edge_key(gids[i0], gids[o1]);
        let k2 = edge_key(gids[i0], gids[o2]);
        let out_c = pts[o0].add(pts[o1]).add(pts[o2]).mul(1.0 / 3.0).sub(pts[i0]);
        push_oriented_tri(out, p0, p1, p2, k0, k1, k2, out_c);
    } else if n_in == 3 {
        let o0 = outside[0];
        let i0 = inside[0];
        let i1 = inside[1];
        let i2 = inside[2];
        let p0 = interp(pts[i0], vals[i0], pts[o0], vals[o0]);
        let p1 = interp(pts[i1], vals[i1], pts[o0], vals[o0]);
        let p2 = interp(pts[i2], vals[i2], pts[o0], vals[o0]);
        let k0 = edge_key(gids[i0], gids[o0]);
        let k1 = edge_key(gids[i1], gids[o0]);
        let k2 = edge_key(gids[i2], gids[o0]);
        let in_c = pts[i0].add(pts[i1]).add(pts[i2]).mul(1.0 / 3.0);
        let out_dir = pts[o0].sub(in_c);
        push_oriented_tri(out, p0, p1, p2, k0, k1, k2, out_dir);
    } else {
        // n_in == 2, n_out == 2 -> quad split into 2 triangles
        let i0 = inside[0];
        let i1 = inside[1];
        let o0 = outside[0];
        let o1 = outside[1];
        let p00 = interp(pts[i0], vals[i0], pts[o0], vals[o0]);
        let p01 = interp(pts[i0], vals[i0], pts[o1], vals[o1]);
        let p10 = interp(pts[i1], vals[i1], pts[o0], vals[o0]);
        let p11 = interp(pts[i1], vals[i1], pts[o1], vals[o1]);
        let k00 = edge_key(gids[i0], gids[o0]);
        let k01 = edge_key(gids[i0], gids[o1]);
        let k10 = edge_key(gids[i1], gids[o0]);
        let k11 = edge_key(gids[i1], gids[o1]);
        let out_dir = pts[o0].add(pts[o1]).sub(pts[i0].add(pts[i1]));
        push_oriented_tri(out, p00, p01, p11, k00, k01, k11, out_dir);
        push_oriented_tri(out, p00, p11, p10, k00, k11, k10, out_dir);
    }
}

/// Extract watertight triangle mesh, binary STL, OBJ, and exact physical diagnostics.
pub fn extract_mesh(
    root: &CompiledNode,
    title: &str,
    resolution: usize,
    density_g_cm3: f64,
) -> Result<ExtractedMesh, String> {
    let t0 = Instant::now();
    let res = resolution.clamp(20, 144);
    let span = root.bounds_max.sub(root.bounds_min);
    let max_span = span.x.max(span.y).max(span.z).max(1.0);
    let pad = max_span * 0.06 + 1.5;

    let g_min = root.bounds_min.sub(Vec3::new(pad, pad, pad));
    let g_max = root.bounds_max.add(Vec3::new(pad, pad, pad));
    let g_span = g_max.sub(g_min);
    let step = g_span.x.max(g_span.y).max(g_span.z) / res as f64;

    let nx = ((g_span.x / step).ceil() as usize).max(4) + 1;
    let ny = ((g_span.y / step).ceil() as usize).max(4) + 1;
    let nz = ((g_span.z / step).ceil() as usize).max(4) + 1;

    // Sample SDF grid deterministically in parallel by Z slice with Simulation of Simplicity
    // (exact zeros are perturbed to +1e-9 so iso-surface never degenerates on grid vertices!)
    let slices: Vec<Vec<f64>> = (0..nz)
        .into_par_iter()
        .map(|iz| {
            let z = g_min.z + iz as f64 * step;
            let mut slice = vec![0.0_f64; nx * ny];
            for iy in 0..ny {
                let y = g_min.y + iy as f64 * step;
                let row_off = iy * nx;
                for ix in 0..nx {
                    let x = g_min.x + ix as f64 * step;
                    let d = root.eval_dist(Vec3::new(x, y, z));
                    slice[row_off + ix] = if d.abs() < 1e-9 {
                        if d.is_sign_negative() { -1e-9 } else { 1e-9 }
                    } else {
                        d
                    };
                }
            }
            slice
        })
        .collect();

    // Polygonize Z slabs in parallel, then flatten in strict Z order for bit-exact determinism
    let slab_stride = nx * ny;
    let slab_tris: Vec<Vec<Triangle>> = (0..(nz - 1))
        .into_par_iter()
        .map(|iz| {
            let mut tris = Vec::new();
            let s0 = &slices[iz];
            let s1 = &slices[iz + 1];
            let z0 = g_min.z + iz as f64 * step;
            let z1 = z0 + step;
            let g0_base = iz * slab_stride;
            let g1_base = (iz + 1) * slab_stride;

            for iy in 0..(ny - 1) {
                let y0 = g_min.y + iy as f64 * step;
                let y1 = y0 + step;
                let r0 = iy * nx;
                let r1 = (iy + 1) * nx;

                for ix in 0..(nx - 1) {
                    let d = [
                        s0[r0 + ix],
                        s0[r0 + ix + 1],
                        s0[r1 + ix],
                        s0[r1 + ix + 1],
                        s1[r0 + ix],
                        s1[r0 + ix + 1],
                        s1[r1 + ix],
                        s1[r1 + ix + 1],
                    ];
                    // Fast reject: all corners strictly outside or strictly inside
                    let any_in = d.iter().any(|&v| v < 0.0);
                    let any_out = d.iter().any(|&v| v >= 0.0);
                    if !any_in || !any_out {
                        continue;
                    }
                    let x0 = g_min.x + ix as f64 * step;
                    let x1 = x0 + step;
                    let c = [
                        Vec3::new(x0, y0, z0),
                        Vec3::new(x1, y0, z0),
                        Vec3::new(x0, y1, z0),
                        Vec3::new(x1, y1, z0),
                        Vec3::new(x0, y0, z1),
                        Vec3::new(x1, y0, z1),
                        Vec3::new(x0, y1, z1),
                        Vec3::new(x1, y1, z1),
                    ];
                    let g = [
                        g0_base + r0 + ix,
                        g0_base + r0 + ix + 1,
                        g0_base + r1 + ix,
                        g0_base + r1 + ix + 1,
                        g1_base + r0 + ix,
                        g1_base + r0 + ix + 1,
                        g1_base + r1 + ix,
                        g1_base + r1 + ix + 1,
                    ];
                    for tet in &KUHN_TETS {
                        polygonize_tet(
                            [c[tet[0]], c[tet[1]], c[tet[2]], c[tet[3]]],
                            [d[tet[0]], d[tet[1]], d[tet[2]], d[tet[3]]],
                            [g[tet[0]], g[tet[1]], g[tet[2]], g[tet[3]]],
                            &mut tris,
                        );
                    }
                }
            }
            tris
        })
        .collect();

    let total_tris: usize = slab_tris.iter().map(|v| v.len()).sum();
    if total_tris == 0 {
        return Err("Scene produced an empty 3D mesh (no interior volume found).".into());
    }
    let mut triangles = Vec::with_capacity(total_tris);
    for slab in slab_tris {
        triangles.extend(slab);
    }

    // Deduplicate vertices by EXACT grid-edge topological key (zero float-rounding seam cracks!)
    let mut vmap: HashMap<(usize, usize), usize> = HashMap::with_capacity(triangles.len());
    let mut unique_verts: Vec<Vec3> = Vec::with_capacity(triangles.len() / 2);
    let mut face_indices: Vec<[usize; 3]> = Vec::with_capacity(triangles.len());
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::with_capacity(triangles.len() * 2);

    let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut signed_vol6 = 0.0_f64;
    let mut com_num = Vec3::default();
    let mut surface_area = 0.0_f64;

    for tri in &triangles {
        let mut idx = [0usize; 3];
        for (slot, (&v, &ekey)) in [tri.v0, tri.v1, tri.v2].iter().zip(tri.edge_keys.iter()).enumerate() {
            bmin = bmin.min_comp(v);
            bmax = bmax.max_comp(v);
            let vid = *vmap.entry(ekey).or_insert_with(|| {
                let id = unique_verts.len();
                unique_verts.push(v);
                id
            });
            idx[slot] = vid;
        }
        face_indices.push(idx);

        // Undirected edge incidence count (watertight manifold => every edge appears even times, typically 2)
        for (a, b) in [(idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])] {
            if a == b {
                continue;
            }
            let e = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(e).or_insert(0) += 1;
        }

        // Exact signed tetrahedron volume (v0 . (v1 x v2)) / 6 and center of mass
        let v6 = tri.v0.dot(tri.v1.cross(tri.v2));
        signed_vol6 += v6;
        let centroid = tri.v0.add(tri.v1).add(tri.v2).mul(0.25);
        com_num = com_num.add(centroid.mul(v6));
        surface_area += 0.5 * tri.v1.sub(tri.v0).cross(tri.v2.sub(tri.v0)).len();
    }

    let volume_mm3 = (signed_vol6 / 6.0).abs();
    let volume_cm3 = volume_mm3 / 1000.0;
    let com = if signed_vol6.abs() > 1e-9 {
        com_num.mul(1.0 / signed_vol6)
    } else {
        bmin.add(bmax).mul(0.5)
    };

    // Exact diagonal inertia tensor (kg*m^2) about Center of Mass via signed tetrahedron integration
    let density = density_g_cm3.clamp(0.1, 25.0);
    let rho_kg_mm3 = density * 1e-6; // 1 g/cm^3 = 1e-6 kg/mm^3
    let (mut ixx_mm5, mut iyy_mm5, mut izz_mm5) = (0.0_f64, 0.0_f64, 0.0_f64);
    for tri in &triangles {
        let p0 = tri.v0.sub(com);
        let p1 = tri.v1.sub(com);
        let p2 = tri.v2.sub(com);
        let dv = p0.dot(p1.cross(p2)) / 6.0;
        let sx2 = p0.x * p0.x + p1.x * p1.x + p2.x * p2.x + p0.x * p1.x + p1.x * p2.x + p2.x * p0.x;
        let sy2 = p0.y * p0.y + p1.y * p1.y + p2.y * p2.y + p0.y * p1.y + p1.y * p2.y + p2.y * p0.y;
        let sz2 = p0.z * p0.z + p1.z * p1.z + p2.z * p2.z + p0.z * p1.z + p1.z * p2.z + p2.z * p0.z;
        ixx_mm5 += dv * (sy2 + sz2) / 10.0;
        iyy_mm5 += dv * (sx2 + sz2) / 10.0;
        izz_mm5 += dv * (sx2 + sy2) / 10.0;
    }
    // Convert kg*mm^2 -> kg*m^2 (1 mm^2 = 1e-6 m^2)
    let i_scale = rho_kg_mm3 * 1e-6;
    let round_sci = |v: f64| (v.abs() * 1e9).round() / 1e9;
    let inertia_diagonal_kg_m2 = [
        round_sci(ixx_mm5 * i_scale),
        round_sci(iyy_mm5 * i_scale),
        round_sci(izz_mm5 * i_scale),
    ];

    let open_boundary_edges = edge_counts.values().filter(|&&c| c % 2 != 0).count();
    let watertight = open_boundary_edges == 0;

    // Classify connected surface shells by signed volume:
    // Positive volume = external solid body; Negative volume = internal hollow cavity (e.g. inside `shell`).
    let (external_solids, internal_cavities) = classify_components(unique_verts.len(), &face_indices, &triangles);
    let floating_parts_warning = external_solids > 1;
    let thin_wall_warning = root.min_shell_thickness().map(|t| t < step * 1.5).unwrap_or(false);

    // Encode canonical Binary STL (80-byte header + u32 count + 50 bytes/triangle)
    let mut stl = Vec::with_capacity(84 + triangles.len() * 50);
    let mut header = [0u8; 80];
    let tag = b"CGRM-3D deterministic float64 watertight binary STL";
    header[..tag.len()].copy_from_slice(tag);
    stl.extend_from_slice(&header);
    stl.extend_from_slice(&(triangles.len() as u32).to_le_bytes());

    for tri in &triangles {
        for v in [tri.normal, tri.v0, tri.v1, tri.v2] {
            stl.extend_from_slice(&(v.x as f32).to_le_bytes());
            stl.extend_from_slice(&(v.y as f32).to_le_bytes());
            stl.extend_from_slice(&(v.z as f32).to_le_bytes());
        }
        stl.extend_from_slice(&0u16.to_le_bytes());
    }

    let mut hasher = Sha256::new();
    hasher.update(&stl);
    let stl_sha256 = format!("{:x}", hasher.finalize());

    // Encode canonical colored Binary glTF 2.0 (.GLB) with per-vertex POSITION, NORMAL, COLOR_0
    let glb_bytes = encode_colored_glb(root, &triangles, bmin, bmax);

    // Build clean Wavefront OBJ text
    let mut obj = String::with_capacity(unique_verts.len() * 34 + face_indices.len() * 24);
    obj.push_str("# CGRM-3D Deterministic Parametric Mesh (units: mm)\n");
    for v in &unique_verts {
        obj.push_str(&format!("v {:.5} {:.5} {:.5}\n", v.x, v.y, v.z));
    }
    for f in &face_indices {
        obj.push_str(&format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1));
    }

    let dims = bmax.sub(bmin);
    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let mesh_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let diagnostics = GeometryDiagnostics {
        title: title.into(),
        resolution: res,
        voxel_size_mm: (step * 1000.0).round() / 1000.0,
        triangles: triangles.len(),
        vertices: unique_verts.len(),
        volume_mm3: round2(volume_mm3),
        volume_cm3: (volume_cm3 * 1000.0).round() / 1000.0,
        surface_area_mm2: round2(surface_area),
        bbox_min_mm: [round2(bmin.x), round2(bmin.y), round2(bmin.z)],
        bbox_max_mm: [round2(bmax.x), round2(bmax.y), round2(bmax.z)],
        dimensions_mm: [round2(dims.x), round2(dims.y), round2(dims.z)],
        center_of_mass_mm: [round2(com.x), round2(com.y), round2(com.z)],
        inertia_diagonal_kg_m2,
        watertight,
        open_boundary_edges,
        connected_components: external_solids,
        internal_cavities,
        floating_parts_warning,
        thin_wall_warning,
        material_name: "custom".into(),
        density_g_cm3: density,
        estimated_mass_g: round2(volume_cm3 * density),
        stl_sha256,
        mesh_ms: round2(mesh_ms),
        render_ms: 0.0,
        assembly: None,
    };

    Ok(ExtractedMesh {
        triangles,
        stl_bytes: stl,
        glb_bytes,
        obj_text: obj,
        diagnostics,
    })
}

fn classify_components(num_verts: usize, faces: &[[usize; 3]], triangles: &[Triangle]) -> (usize, usize) {
    if num_verts == 0 || faces.is_empty() {
        return (0, 0);
    }
    let mut parent: Vec<usize> = (0..num_verts).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn unite(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    for f in faces {
        unite(&mut parent, f[0], f[1]);
        unite(&mut parent, f[1], f[2]);
    }
    let mut comp_vol: HashMap<usize, f64> = HashMap::new();
    for (f, tri) in faces.iter().zip(triangles.iter()) {
        let root = find(&mut parent, f[0]);
        let v6 = tri.v0.dot(tri.v1.cross(tri.v2));
        *comp_vol.entry(root).or_insert(0.0) += v6;
    }
    let mut external = 0usize;
    let mut cavities = 0usize;
    for &vol6 in comp_vol.values() {
        if vol6 >= 0.0 {
            external += 1;
        } else {
            cavities += 1;
        }
    }
    (external, cavities)
}

/// Encode a standards-compliant glTF 2.0 Binary (.glb) with per-vertex POSITION, NORMAL, and linear COLOR_0.
/// Scales coordinates from millimeters to meters (0.001x) per glTF 2.0 specification.
fn encode_colored_glb(root: &CompiledNode, triangles: &[Triangle], bmin: Vec3, bmax: Vec3) -> Vec<u8> {
    let vert_count = triangles.len() * 3;
    let bytes_per_attr = vert_count * 12; // VEC3 f32
    let bin_len = bytes_per_attr * 3;
    let mut bin = Vec::with_capacity(bin_len);

    // 1. POSITION (meters, Y-up)
    for tri in triangles {
        for v in [tri.v0, tri.v1, tri.v2] {
            bin.extend_from_slice(&((v.x * 0.001) as f32).to_le_bytes());
            bin.extend_from_slice(&((v.y * 0.001) as f32).to_le_bytes());
            bin.extend_from_slice(&((v.z * 0.001) as f32).to_le_bytes());
        }
    }
    // 2. NORMAL
    for tri in triangles {
        let n = tri.normal;
        for _ in 0..3 {
            bin.extend_from_slice(&(n.x as f32).to_le_bytes());
            bin.extend_from_slice(&(n.y as f32).to_le_bytes());
            bin.extend_from_slice(&(n.z as f32).to_le_bytes());
        }
    }
    // 3. COLOR_0 (linear RGB sampled from exact SDF surface material per triangle centroid)
    let tri_colors: Vec<[f32; 3]> = triangles
        .par_iter()
        .map(|tri| {
            let c = tri.v0.add(tri.v1).add(tri.v2).mul(1.0 / 3.0);
            let (_, rgb) = root.eval_root(c);
            // Convert sRGB-authored hex colors into linear RGB for glTF 2.0 PBR viewers
            [
                (rgb[0].clamp(0.0, 1.0).powf(2.2)) as f32,
                (rgb[1].clamp(0.0, 1.0).powf(2.2)) as f32,
                (rgb[2].clamp(0.0, 1.0).powf(2.2)) as f32,
            ]
        })
        .collect();
    for rgb in &tri_colors {
        for _ in 0..3 {
            bin.extend_from_slice(&rgb[0].to_le_bytes());
            bin.extend_from_slice(&rgb[1].to_le_bytes());
            bin.extend_from_slice(&rgb[2].to_le_bytes());
        }
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let json_val = serde_json::json!({
        "asset": { "version": "2.0", "generator": "CGRM-3D v0.1.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "CGRM_3D_Model" }],
        "materials": [{
            "name": "CGRM_VertexColor_PBR",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.18,
                "roughnessFactor": 0.42
            },
            "doubleSided": false
        }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "COLOR_0": 2
                },
                "material": 0,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": bytes_per_attr, "target": 34962 },
            { "buffer": 0, "byteOffset": bytes_per_attr, "byteLength": bytes_per_attr, "target": 34962 },
            { "buffer": 0, "byteOffset": bytes_per_attr * 2, "byteLength": bytes_per_attr, "target": 34962 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": vert_count,
                "type": "VEC3",
                "min": [bmin.x * 0.001, bmin.y * 0.001, bmin.z * 0.001],
                "max": [bmax.x * 0.001, bmax.y * 0.001, bmax.z * 0.001]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": vert_count,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": vert_count,
                "type": "VEC3"
            }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&json_val).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20); // space padding required by glTF 2.0 spec
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    glb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{compile_node, NodeSpec};

    #[test]
    fn test_watertight_sphere_volume_accuracy_and_determinism() {
        let r = 15.0;
        let spec = NodeSpec {
            op: "sphere".into(),
            radius: Some(r),
            translate: [0.0; 3],
            rotate_deg: [0.0; 3],
            scale: 1.0,
            color: None,
            size: None,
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
            children: vec![],
        };
        let node = compile_node(&spec, 0).unwrap();
        let m1 = extract_mesh(&node, "Sphere Test", 48, 1.24).unwrap();
        let m2 = extract_mesh(&node, "Sphere Test", 48, 1.24).unwrap();

        assert_eq!(m1.diagnostics.stl_sha256, m2.diagnostics.stl_sha256);
        assert!(m1.diagnostics.watertight, "Mesh must be strictly watertight");
        assert_eq!(m1.diagnostics.open_boundary_edges, 0);
        assert_eq!(m1.diagnostics.connected_components, 1);
        assert!(!m1.diagnostics.floating_parts_warning);
        assert_eq!(&m1.glb_bytes[0..4], b"glTF");

        let exact_vol = (4.0 / 3.0) * std::f64::consts::PI * r * r * r; // ~14137.17 mm^3
        let rel_err = (m1.diagnostics.volume_mm3 - exact_vol).abs() / exact_vol;
        assert!(rel_err < 0.015, "Expected <1.5% volume error, got {:.4}", rel_err);
    }

    #[test]
    fn test_floating_part_detector_flags_two_disconnected_spheres() {
        let make_sph = |x: f64| NodeSpec {
            op: "sphere".into(),
            radius: Some(6.0),
            translate: [x, 0.0, 0.0],
            rotate_deg: [0.0; 3],
            scale: 1.0,
            color: Some("#38BDF8".into()),
            size: None,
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
            children: vec![],
        };
        let spec = NodeSpec {
            op: "union".into(),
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
            children: vec![make_sph(-12.0), make_sph(12.0)],
        };
        let node = compile_node(&spec, 0).unwrap();
        let m = extract_mesh(&node, "Floating Test", 40, 1.24).unwrap();
        assert_eq!(m.diagnostics.connected_components, 2);
        assert!(m.diagnostics.floating_parts_warning);
    }
}
