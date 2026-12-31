//! Deterministic float64 3D CSG / Signed Distance Field (SDF) scene graph.
//!
//! Units are canonical millimeters (`mm`). Every node evaluates exact signed
//! distance `d(x, y, z) -> (distance_mm, rgb_color)` with zero `eval()` and
//! zero non-deterministic state.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::measure::{overlap, Local};

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    #[inline]
    pub fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
    #[inline]
    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self.mul(1.0 / l)
        } else {
            Self::new(0.0, 1.0, 0.0)
        }
    }
    #[inline]
    pub fn min_comp(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    #[inline]
    pub fn max_comp(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartSpec {
    pub name: String,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub density_g_cm3: Option<f64>,
    pub root: NodeSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene3DSpec {
    #[serde(default = "def_title")]
    pub title: String,
    /// Optional explicit mesh resolution (voxels along longest axis, 20..256, default 76)
    #[serde(default = "def_res")]
    pub resolution: usize,
    /// Optional named engineering material (e.g. "aluminum_6061", "steel_304", "pla", "copper")
    #[serde(default)]
    pub material: Option<String>,
    /// Material density in g/cm^3, instead of a named material (1.24, that of PLA, when neither is given)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_g_cm3: Option<f64>,
    /// Single-part root node (standard CAD mode). Omit when using `parts` multi-part assembly mode.
    #[serde(default)]
    pub root: Option<NodeSpec>,
    /// Multi-part assembly with per-part materials, collision/clearance analysis, and weighted physics.
    #[serde(default)]
    pub parts: Vec<PartSpec>,
}

fn def_title() -> String { "CGRM-3D Parametric Model".into() }
fn def_res() -> usize { 76 }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    /// Primitives: "box" | "sphere" | "cylinder" | "cone" | "torus" | "capsule" | "hex_prism" | "strut"
    /// Operations: "union" | "subtract" | "intersect" | "polar_array" | "linear_array" | "mirror" | "shell"
    pub op: String,
    #[serde(default)]
    pub translate: [f64; 3],
    #[serde(default)]
    pub rotate_deg: [f64; 3],
    #[serde(default = "def_scale")]
    pub scale: f64,
    #[serde(default)]
    pub color: Option<String>,

    // Primitive parameters (mm)
    #[serde(default)]
    pub size: Option<[f64; 3]>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub radius_bottom: Option<f64>,
    #[serde(default)]
    pub radius_top: Option<f64>,
    #[serde(default)]
    pub major_radius: Option<f64>,
    #[serde(default)]
    pub minor_radius: Option<f64>,
    #[serde(default)]
    pub height: Option<f64>,
    #[serde(default)]
    pub round: Option<f64>,
    #[serde(default)]
    pub from: Option<[f64; 3]>,
    #[serde(default)]
    pub to: Option<[f64; 3]>,

    // CSG / modifier parameters
    #[serde(default)]
    pub smooth_k: f64,
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub array_radius: Option<f64>,
    #[serde(default)]
    pub step: Option<[f64; 3]>,
    #[serde(default = "def_centered")]
    pub centered: bool,
    #[serde(default)]
    pub axis: Option<String>,
    #[serde(default)]
    pub thickness: Option<f64>,
    #[serde(default)]
    pub children: Vec<NodeSpec>,
}

fn def_scale() -> f64 { 1.0 }
fn def_centered() -> bool { true }

/// Compiled immutable 3D SDF node with precomputed rotation trig and conservative AABB.
#[derive(Debug, Clone)]
pub struct CompiledNode {
    kind: NodeKind,
    translate: Vec3,
    rot_inv: [[f64; 3]; 3],
    has_rot: bool,
    scale: f64,
    color: Option<[f64; 3]>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

#[derive(Debug, Clone)]
enum NodeKind {
    Box { half: Vec3, round: f64 },
    Sphere { r: f64 },
    Cylinder { r: f64, half_h: f64, round: f64 },
    Cone { r1: f64, r2: f64, half_h: f64 },
    Torus { major: f64, minor: f64 },
    Capsule { r: f64, half_h: f64 },
    HexPrism { r: f64, half_h: f64 },
    Strut { a: Vec3, b: Vec3, r: f64 },
    Union { smooth_k: f64, children: Vec<CompiledNode> },
    Subtract { smooth_k: f64, children: Vec<CompiledNode> },
    Intersect { smooth_k: f64, children: Vec<CompiledNode> },
    PolarArray { radius: f64, axis: u8, cos_sin: Vec<(f64, f64)>, child: Box<CompiledNode> },
    LinearArray { offsets: Vec<Vec3>, child: Box<CompiledNode> },
    Mirror { axis: u8, child: Box<CompiledNode> },
    Shell { thickness: f64, child: Box<CompiledNode> },
}

pub fn parse_hex_color(hex: &str) -> Option<[f64; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()? as f64 / 255.0;
    let g = u8::from_str_radix(&s[2..4], 16).ok()? as f64 / 255.0;
    let b = u8::from_str_radix(&s[4..6], 16).ok()? as f64 / 255.0;
    Some([r, g, b])
}

/// Build inverse Euler XYZ rotation matrix (transpose of Rz * Ry * Rx).
fn euler_inv_matrix(deg: [f64; 3]) -> ([[f64; 3]; 3], bool) {
    if deg[0].abs() < 1e-9 && deg[1].abs() < 1e-9 && deg[2].abs() < 1e-9 {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], false);
    }
    let (sx, cx) = (deg[0] * PI / 180.0).sin_cos();
    let (sy, cy) = (deg[1] * PI / 180.0).sin_cos();
    let (sz, cz) = (deg[2] * PI / 180.0).sin_cos();
    // Forward R = Rz * Ry * Rx
    let r = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ];
    // Transpose = inverse
    let inv = [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ];
    (inv, true)
}

#[inline]
fn mat_mul_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn mat_transpose_mul_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
        m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
        m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
    )
}

fn transform_aabb(bmin: Vec3, bmax: Vec3, scale: f64, rot_inv: &[[f64; 3]; 3], has_rot: bool, tr: Vec3) -> (Vec3, Vec3) {
    let corners = [
        Vec3::new(bmin.x, bmin.y, bmin.z),
        Vec3::new(bmax.x, bmin.y, bmin.z),
        Vec3::new(bmin.x, bmax.y, bmin.z),
        Vec3::new(bmax.x, bmax.y, bmin.z),
        Vec3::new(bmin.x, bmin.y, bmax.z),
        Vec3::new(bmax.x, bmin.y, bmax.z),
        Vec3::new(bmin.x, bmax.y, bmax.z),
        Vec3::new(bmax.x, bmax.y, bmax.z),
    ];
    let mut out_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut out_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for c in corners {
        let mut p = c.mul(scale);
        if has_rot {
            p = mat_transpose_mul_vec(rot_inv, p);
        }
        p = p.add(tr);
        out_min = out_min.min_comp(p);
        out_max = out_max.max_comp(p);
    }
    (out_min, out_max)
}

fn parse_axis(s: Option<&str>) -> Result<u8, String> {
    match s.unwrap_or("y").to_ascii_lowercase().as_str() {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        other => Err(format!("axis '{other}' is not valid. Use \"x\", \"y\" or \"z\".")),
    }
}

/// Largest size or position accepted, in mm. Past it, rounding would show in the result.
const MAX_MM: f64 = 100_000.0;
const MAX_COPIES: usize = 64;

/// A size the request must give: a missing one used to become a default measure that
/// nobody had asked for.
fn dim(op: &str, name: &str, v: Option<f64>) -> Result<f64, String> {
    let v = v.ok_or_else(|| format!("'{op}' needs {name} (mm)."))?;
    if v.is_finite() && v > 0.0 && v <= MAX_MM {
        Ok(v)
    } else {
        Err(format!("'{op}': {name} is {v:?}. It must be over 0 and up to {MAX_MM} mm."))
    }
}

fn place(op: &str, name: &str, v: [f64; 3]) -> Result<Vec3, String> {
    match v.iter().find(|c| !c.is_finite() || c.abs() > MAX_MM) {
        Some(bad) => Err(format!("'{op}': {name} has {bad:?}. It must be between -{MAX_MM} and {MAX_MM}.")),
        None => Ok(Vec3::new(v[0], v[1], v[2])),
    }
}

fn rounding(op: &str, v: Option<f64>, smallest_half: f64) -> Result<f64, String> {
    let v = v.unwrap_or(0.0);
    if (0.0..=smallest_half).contains(&v) {
        Ok(v)
    } else {
        Err(format!("'{op}': round is {v:?}. It must be between 0 and {smallest_half} (half of the smallest side)."))
    }
}

fn blend(op: &str, v: f64) -> Result<f64, String> {
    if (0.0..=40.0).contains(&v) { Ok(v) } else { Err(format!("'{op}': smooth_k is {v:?}. It must be between 0 and 40 mm.")) }
}

fn copies(op: &str, v: Option<usize>) -> Result<usize, String> {
    match v {
        Some(n) if (1..=MAX_COPIES).contains(&n) => Ok(n),
        Some(n) => Err(format!("'{op}': count is {n}. It must be between 1 and {MAX_COPIES}. For more copies, put one array inside another.")),
        None => Err(format!("'{op}' needs count (how many copies).")),
    }
}

/// A measure that the shape does not use is an error: ignoring it would build something
/// other than what was asked.
fn only_uses(spec: &NodeSpec, op: &str, uses: &[&str]) -> Result<(), String> {
    let given = [
        ("size", spec.size.is_some()),
        ("radius", spec.radius.is_some()),
        ("radius_bottom", spec.radius_bottom.is_some()),
        ("radius_top", spec.radius_top.is_some()),
        ("major_radius", spec.major_radius.is_some()),
        ("minor_radius", spec.minor_radius.is_some()),
        ("height", spec.height.is_some()),
        ("round", spec.round.is_some()),
        ("from", spec.from.is_some()),
        ("to", spec.to.is_some()),
        ("smooth_k", spec.smooth_k != 0.0),
        ("count", spec.count.is_some()),
        ("array_radius", spec.array_radius.is_some()),
        ("step", spec.step.is_some()),
        ("axis", spec.axis.is_some()),
        ("thickness", spec.thickness.is_some()),
        ("children", !spec.children.is_empty()),
    ];
    if let Some((name, _)) = given.iter().find(|(name, there)| *there && !uses.contains(name)) {
        return Err(format!("'{op}' does not use {name}. It uses: {}.", uses.join(", ")));
    }
    if !spec.centered && op != "linear_array" {
        return Err(format!("'{op}' is always centred on its translate: centered is only for linear_array. Move it with translate."));
    }
    // Two names of the same measure: only the first was read.
    for (long, short) in [("radius_bottom", "radius"), ("major_radius", "radius"), ("array_radius", "radius")] {
        let there = |name: &str| given.iter().any(|(n, there)| n == &name && *there);
        if uses.contains(&long) && there(long) && there(short) {
            return Err(format!("'{op}' got both {long} and {short}, which are the same measure. Give only {long}."));
        }
    }
    Ok(())
}

pub fn compile_node(spec: &NodeSpec, depth: usize) -> Result<CompiledNode, String> {
    if depth > 24 {
        return Err("Scene nesting depth limit (24) exceeded.".into());
    }
    let op = spec.op.to_ascii_lowercase();
    let op = op.as_str();
    let scale = spec.scale;
    if !(0.01..=100.0).contains(&scale) {
        return Err(format!("'{op}': scale is {scale:?}. It must be between 0.01 and 100."));
    }
    let translate = place(op, "translate", spec.translate)?;
    place(op, "rotate_deg", spec.rotate_deg)?;
    let (rot_inv, has_rot) = euler_inv_matrix(spec.rotate_deg);
    let color = match spec.color.as_deref() {
        Some(c) => Some(parse_hex_color(c).ok_or_else(|| format!("'{op}': color '{c}' is not valid. Write it as \"#RRGGBB\"."))?),
        None => None,
    };

    let (kind, local_min, local_max) = match op {
        "box" | "cube" => {
            only_uses(spec, op, &["size", "round"])?;
            let side = |i: usize| dim(op, "size: [x, y, z]", spec.size.map(|s| s[i]));
            let half = Vec3::new(side(0)? * 0.5, side(1)? * 0.5, side(2)? * 0.5);
            let round = rounding(op, spec.round, half.x.min(half.y).min(half.z))?;
            (
                NodeKind::Box { half, round },
                Vec3::new(-half.x, -half.y, -half.z),
                half,
            )
        }
        "sphere" => {
            only_uses(spec, op, &["radius"])?;
            let r = dim(op, "radius", spec.radius)?;
            (NodeKind::Sphere { r }, Vec3::new(-r, -r, -r), Vec3::new(r, r, r))
        }
        "cylinder" | "cyl" => {
            only_uses(spec, op, &["radius", "height", "round"])?;
            let r = dim(op, "radius", spec.radius)?;
            let half_h = dim(op, "height", spec.height)? * 0.5;
            let round = rounding(op, spec.round, r.min(half_h))?;
            (
                NodeKind::Cylinder { r, half_h, round },
                Vec3::new(-r, -half_h, -r),
                Vec3::new(r, half_h, r),
            )
        }
        "cone" | "frustum" => {
            only_uses(spec, op, &["radius_bottom", "radius_top", "radius", "height"])?;
            // Either end can be a point (0), not both.
            let end = |name: &str, v: f64| if v == 0.0 { Ok(0.0) } else { dim(op, name, Some(v)) };
            let r1 = end("radius_bottom", spec.radius_bottom.or(spec.radius).ok_or("'cone' needs radius_bottom (mm).")?)?;
            let r2 = end("radius_top", spec.radius_top.unwrap_or(0.0))?;
            let half_h = dim(op, "height", spec.height)? * 0.5;
            let rmax = r1.max(r2);
            if rmax == 0.0 {
                return Err("'cone': radius_bottom and radius_top are both 0.".into());
            }
            (
                NodeKind::Cone { r1, r2, half_h },
                Vec3::new(-rmax, -half_h, -rmax),
                Vec3::new(rmax, half_h, rmax),
            )
        }
        "torus" => {
            only_uses(spec, op, &["major_radius", "radius", "minor_radius"])?;
            let major = dim(op, "major_radius", spec.major_radius.or(spec.radius))?;
            let minor = dim(op, "minor_radius", spec.minor_radius)?;
            let ext = major + minor;
            (
                NodeKind::Torus { major, minor },
                Vec3::new(-ext, -minor, -ext),
                Vec3::new(ext, minor, ext),
            )
        }
        "capsule" => {
            only_uses(spec, op, &["radius", "height"])?;
            let r = dim(op, "radius", spec.radius)?;
            let half_h = dim(op, "height", spec.height)? * 0.5;
            let hy = half_h + r;
            (
                NodeKind::Capsule { r, half_h },
                Vec3::new(-r, -hy, -r),
                Vec3::new(r, hy, r),
            )
        }
        "hex_prism" | "hex" => {
            only_uses(spec, op, &["radius", "height"])?;
            let r = dim(op, "radius", spec.radius)?;
            let half_h = dim(op, "height", spec.height)? * 0.5;
            let ext = r * 1.16;
            (
                NodeKind::HexPrism { r, half_h },
                Vec3::new(-ext, -half_h, -ext),
                Vec3::new(ext, half_h, ext),
            )
        }
        "strut" | "segment" | "bond" => {
            only_uses(spec, op, &["from", "to", "radius"])?;
            let a = place(op, "from", spec.from.ok_or("'strut' needs from: [x, y, z].")?)?;
            let b = place(op, "to", spec.to.ok_or("'strut' needs to: [x, y, z].")?)?;
            let r = dim(op, "radius", spec.radius)?;
            let pad = Vec3::new(r, r, r);
            (
                NodeKind::Strut { a, b, r },
                a.min_comp(b).sub(pad),
                a.max_comp(b).add(pad),
            )
        }
        "union" => {
            only_uses(spec, op, &["children", "smooth_k"])?;
            if spec.children.is_empty() {
                return Err("'union' requires at least 1 child.".into());
            }
            let children: Vec<CompiledNode> = spec
                .children
                .iter()
                .map(|c| compile_node(c, depth + 1))
                .collect::<Result<_, _>>()?;
            let mut bmin = children[0].bounds_min;
            let mut bmax = children[0].bounds_max;
            for c in &children[1..] {
                bmin = bmin.min_comp(c.bounds_min);
                bmax = bmax.max_comp(c.bounds_max);
            }
            let k = blend(op, spec.smooth_k)?;
            let pad = Vec3::new(k * 0.5, k * 0.5, k * 0.5);
            (NodeKind::Union { smooth_k: k, children }, bmin.sub(pad), bmax.add(pad))
        }
        "subtract" | "diff" | "difference" => {
            only_uses(spec, op, &["children", "smooth_k"])?;
            if spec.children.len() < 2 {
                return Err("'subtract' requires at least 2 children (base minus cutters).".into());
            }
            let children: Vec<CompiledNode> = spec
                .children
                .iter()
                .map(|c| compile_node(c, depth + 1))
                .collect::<Result<_, _>>()?;
            let bmin = children[0].bounds_min;
            let bmax = children[0].bounds_max;
            let k = blend(op, spec.smooth_k)?;
            (NodeKind::Subtract { smooth_k: k, children }, bmin, bmax)
        }
        "intersect" | "intersection" => {
            only_uses(spec, op, &["children", "smooth_k"])?;
            if spec.children.len() < 2 {
                return Err("'intersect' requires at least 2 children.".into());
            }
            let children: Vec<CompiledNode> = spec
                .children
                .iter()
                .map(|c| compile_node(c, depth + 1))
                .collect::<Result<_, _>>()?;
            let mut bmin = children[0].bounds_min;
            let mut bmax = children[0].bounds_max;
            for c in &children[1..] {
                bmin = bmin.max_comp(c.bounds_min);
                bmax = bmax.min_comp(c.bounds_max);
            }
            // Fallback if overlapping conservatively
            if bmin.x >= bmax.x || bmin.y >= bmax.y || bmin.z >= bmax.z {
                bmin = children[0].bounds_min;
                bmax = children[0].bounds_max;
            }
            let k = blend(op, spec.smooth_k)?;
            (NodeKind::Intersect { smooth_k: k, children }, bmin, bmax)
        }
        "polar_array" => {
            only_uses(spec, op, &["count", "array_radius", "radius", "axis", "children"])?;
            if spec.children.len() != 1 {
                return Err("'polar_array' requires exactly 1 child.".into());
            }
            let child = compile_node(&spec.children[0], depth + 1)?;
            let count = copies(op, spec.count)?;
            let radius = spec.array_radius.or(spec.radius).unwrap_or(0.0);
            if !(0.0..=MAX_MM).contains(&radius) {
                return Err(format!("'polar_array': array_radius is {radius:?}. It must be between 0 and {MAX_MM} mm."));
            }
            let axis = parse_axis(spec.axis.as_deref())?;
            let mut cos_sin = Vec::with_capacity(count);
            for k in 0..count {
                let ang = std::f64::consts::TAU * (k as f64) / (count as f64);
                cos_sin.push((ang.cos(), ang.sin()));
            }
            // Farthest corner of the copy from the axis, so a turned copy never leaves the box.
            let far = |lo: f64, hi: f64| lo.abs().max(hi.abs());
            let (lo, hi) = (child.bounds_min, child.bounds_max);
            let (u, v) = match axis {
                0 => (far(radius + lo.y, radius + hi.y), far(lo.z, hi.z)),
                2 => (far(radius + lo.x, radius + hi.x), far(lo.y, hi.y)),
                _ => (far(radius + lo.x, radius + hi.x), far(lo.z, hi.z)),
            };
            let r_tot = u.hypot(v);
            let (bmin, bmax) = match axis {
                0 => (Vec3::new(child.bounds_min.x, -r_tot, -r_tot), Vec3::new(child.bounds_max.x, r_tot, r_tot)),
                2 => (Vec3::new(-r_tot, -r_tot, child.bounds_min.z), Vec3::new(r_tot, r_tot, child.bounds_max.z)),
                _ => (Vec3::new(-r_tot, child.bounds_min.y, -r_tot), Vec3::new(r_tot, child.bounds_max.y, r_tot)),
            };
            (NodeKind::PolarArray { radius, axis, cos_sin, child: Box::new(child) }, bmin, bmax)
        }
        "linear_array" => {
            only_uses(spec, op, &["count", "step", "children"])?;
            if spec.children.len() != 1 {
                return Err("'linear_array' requires exactly 1 child.".into());
            }
            let child = compile_node(&spec.children[0], depth + 1)?;
            let count = copies(op, spec.count)?;
            let step_v = place(op, "step", spec.step.ok_or("'linear_array' needs step: [x, y, z] (mm between copies).")?)?;
            let half_span = if spec.centered { (count as f64 - 1.0) * 0.5 } else { 0.0 };
            let mut offsets = Vec::with_capacity(count);
            let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for k in 0..count {
                let off = step_v.mul(k as f64 - half_span);
                bmin = bmin.min_comp(child.bounds_min.add(off));
                bmax = bmax.max_comp(child.bounds_max.add(off));
                offsets.push(off);
            }
            (NodeKind::LinearArray { offsets, child: Box::new(child) }, bmin, bmax)
        }
        "mirror" => {
            only_uses(spec, op, &["axis", "children"])?;
            if spec.children.len() != 1 {
                return Err("'mirror' requires exactly 1 child.".into());
            }
            let child = compile_node(&spec.children[0], depth + 1)?;
            let axis = parse_axis(spec.axis.as_deref())?;
            let mut bmin = child.bounds_min;
            let mut bmax = child.bounds_max;
            match axis {
                0 => { let m = bmin.x.abs().max(bmax.x.abs()); bmin.x = -m; bmax.x = m; }
                1 => { let m = bmin.y.abs().max(bmax.y.abs()); bmin.y = -m; bmax.y = m; }
                _ => { let m = bmin.z.abs().max(bmax.z.abs()); bmin.z = -m; bmax.z = m; }
            }
            (NodeKind::Mirror { axis, child: Box::new(child) }, bmin, bmax)
        }
        "shell" => {
            only_uses(spec, op, &["thickness", "children"])?;
            if spec.children.len() != 1 {
                return Err("'shell' requires exactly 1 child.".into());
            }
            let child = compile_node(&spec.children[0], depth + 1)?;
            let thickness = dim(op, "thickness", spec.thickness)?;
            let pad = Vec3::new(thickness, thickness, thickness);
            let bmin = child.bounds_min.sub(pad);
            let bmax = child.bounds_max.add(pad);
            (NodeKind::Shell { thickness, child: Box::new(child) }, bmin, bmax)
        }
        other => {
            return Err(format!(
                "Unknown 3D op '{other}'. Use one of: box, sphere, cylinder, cone, torus, capsule, hex_prism, strut, union, subtract, intersect, polar_array, linear_array, mirror, shell."
            ))
        }
    };

    let (bounds_min, bounds_max) = transform_aabb(local_min, local_max, scale, &rot_inv, has_rot, translate);

    Ok(CompiledNode {
        kind,
        translate,
        rot_inv,
        has_rot,
        scale,
        color,
        bounds_min,
        bounds_max,
    })
}

#[inline]
fn smin_color(d1: f64, c1: [f64; 3], d2: f64, c2: [f64; 3], k: f64) -> (f64, [f64; 3]) {
    if k <= 1e-6 {
        if d1 <= d2 { (d1, c1) } else { (d2, c2) }
    } else {
        let h = (0.5 + 0.5 * (d2 - d1) / k).clamp(0.0, 1.0);
        let d = d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h);
        let c = [
            c2[0] * (1.0 - h) + c1[0] * h,
            c2[1] * (1.0 - h) + c1[1] * h,
            c2[2] * (1.0 - h) + c1[2] * h,
        ];
        (d, c)
    }
}

#[inline]
fn smax_sub(d1: f64, c1: [f64; 3], d2: f64, c2: [f64; 3], k: f64) -> (f64, [f64; 3]) {
    // Subtract d2 from d1 => max(d1, -d2)
    let neg_d2 = -d2;
    if k <= 1e-6 {
        if d1 >= neg_d2 { (d1, c1) } else { (neg_d2, c2) }
    } else {
        let h = (0.5 - 0.5 * (d1 + d2) / k).clamp(0.0, 1.0);
        let d = d1 * (1.0 - h) + neg_d2 * h + k * h * (1.0 - h);
        let c = [
            c1[0] * (1.0 - h) + c2[0] * h,
            c1[1] * (1.0 - h) + c2[1] * h,
            c1[2] * (1.0 - h) + c2[2] * h,
        ];
        (d, c)
    }
}

#[inline]
fn smax_inter(d1: f64, c1: [f64; 3], d2: f64, c2: [f64; 3], k: f64) -> (f64, [f64; 3]) {
    if k <= 1e-6 {
        if d1 >= d2 { (d1, c1) } else { (d2, c2) }
    } else {
        let h = (0.5 - 0.5 * (d2 - d1) / k).clamp(0.0, 1.0);
        let d = d2 * (1.0 - h) + d1 * h + k * h * (1.0 - h);
        let c = [
            c2[0] * (1.0 - h) + c1[0] * h,
            c2[1] * (1.0 - h) + c1[1] * h,
            c2[2] * (1.0 - h) + c1[2] * h,
        ];
        (d, c)
    }
}

const DEFAULT_COLOR: [f64; 3] = [0.28, 0.72, 0.88]; // Technical anodized cyan-steel

/// The point as one copy of a polar array sees it.
#[inline]
fn polar_local(p: Vec3, axis: u8, radius: f64, (ca, sa): (f64, f64)) -> Vec3 {
    let (u, v, w) = match axis {
        0 => (p.y, p.z, p.x),
        2 => (p.x, p.y, p.z),
        _ => (p.x, p.z, p.y),
    };
    // Inverse-rotate (u, v) by the angle of the copy, then shift by -radius along local U
    let ru = u * ca + v * sa - radius;
    let rv = -u * sa + v * ca;
    match axis {
        0 => Vec3::new(w, ru, rv),
        2 => Vec3::new(ru, rv, w),
        _ => Vec3::new(ru, w, rv),
    }
}

impl CompiledNode {
    /// Evaluate signed distance (mm) and surface RGB color `[0..1]`.
    #[inline]
    pub fn eval(&self, world_p: Vec3, inherited_color: [f64; 3]) -> (f64, [f64; 3]) {
        let mut p = world_p.sub(self.translate);
        if self.has_rot {
            p = mat_mul_vec(&self.rot_inv, p);
        }
        if (self.scale - 1.0).abs() > 1e-9 {
            p = p.mul(1.0 / self.scale);
        }
        let col = self.color.unwrap_or(inherited_color);

        let (d_local, c_out) = match &self.kind {
            NodeKind::Box { half, round } => {
                let b = Vec3::new(half.x - round, half.y - round, half.z - round);
                let q = Vec3::new(p.x.abs() - b.x, p.y.abs() - b.y, p.z.abs() - b.z);
                let out = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).len();
                let ins = q.x.max(q.y.max(q.z)).min(0.0);
                (out + ins - round, col)
            }
            NodeKind::Sphere { r } => (p.len() - r, col),
            NodeKind::Cylinder { r, half_h, round } => {
                let d_rad = p.x.hypot(p.z) - (r - round);
                let d_y = p.y.abs() - (half_h - round);
                let out = d_rad.max(0.0).hypot(d_y.max(0.0));
                let ins = d_rad.max(d_y).min(0.0);
                (out + ins - round, col)
            }
            NodeKind::Cone { r1, r2, half_h } => {
                // Exact capped cone / frustum (IQ formula)
                let qx = p.x.hypot(p.z);
                let qy = p.y;
                let k1x = *r2;
                let k1y = *half_h;
                let k2x = r2 - r1;
                let k2y = 2.0 * half_h;
                let ca_x = qx - qx.min(if qy < 0.0 { *r1 } else { *r2 });
                let ca_y = qy.abs() - half_h;
                let t = (((k1x - qx) * k2x + (k1y - qy) * k2y) / (k2x * k2x + k2y * k2y)).clamp(0.0, 1.0);
                let cb_x = qx - k1x + k2x * t;
                let cb_y = qy - k1y + k2y * t;
                let s = if cb_x < 0.0 && ca_y < 0.0 { -1.0 } else { 1.0 };
                let d = s * (ca_x * ca_x + ca_y * ca_y).min(cb_x * cb_x + cb_y * cb_y).sqrt();
                (d, col)
            }
            NodeKind::Torus { major, minor } => {
                let qx = p.x.hypot(p.z) - major;
                (qx.hypot(p.y) - minor, col)
            }
            NodeKind::Capsule { r, half_h } => {
                let py = p.y - p.y.clamp(-half_h, *half_h);
                (Vec3::new(p.x, py, p.z).len() - r, col)
            }
            NodeKind::HexPrism { r, half_h } => {
                // Exact hexagonal prism along Y axis
                let kx = -0.866_025_403_784_438_6;
                let ky = 0.5;
                let kz = 0.577_350_269_189_625_7;
                let mut px = p.x.abs();
                let mut pz = p.z.abs();
                let dot = 2.0 * (kx * px + ky * pz).min(0.0);
                px -= dot * kx;
                pz -= dot * ky;
                let d_hex = (px - px.clamp(-kz * r, kz * r)).hypot(pz - r) * (pz - r).signum();
                let d_y = p.y.abs() - half_h;
                let d = d_hex.max(d_y).min(0.0) + d_hex.max(0.0).hypot(d_y.max(0.0));
                (d, col)
            }
            NodeKind::Strut { a, b, r } => {
                // Exact 3D capsule segment from point A to point B (zero Euler angles needed!)
                let pa = p.sub(*a);
                let ba = b.sub(*a);
                let denom = ba.dot(ba);
                let h = if denom > 1e-12 { (pa.dot(ba) / denom).clamp(0.0, 1.0) } else { 0.0 };
                (pa.sub(ba.mul(h)).len() - r, col)
            }
            NodeKind::Union { smooth_k, children } => {
                let (mut d, mut c) = children[0].eval(p, col);
                for ch in &children[1..] {
                    let (d2, c2) = ch.eval(p, col);
                    let res = smin_color(d, c, d2, c2, *smooth_k);
                    d = res.0;
                    c = res.1;
                }
                (d, c)
            }
            NodeKind::Subtract { smooth_k, children } => {
                let (mut d, mut c) = children[0].eval(p, col);
                for ch in &children[1..] {
                    let (d2, c2) = ch.eval(p, col);
                    let res = smax_sub(d, c, d2, c2, *smooth_k);
                    d = res.0;
                    c = res.1;
                }
                (d, c)
            }
            NodeKind::Intersect { smooth_k, children } => {
                let (mut d, mut c) = children[0].eval(p, col);
                for ch in &children[1..] {
                    let (d2, c2) = ch.eval(p, col);
                    let res = smax_inter(d, c, d2, c2, *smooth_k);
                    d = res.0;
                    c = res.1;
                }
                (d, c)
            }
            NodeKind::PolarArray { radius, axis, cos_sin, child } => {
                // Every copy is evaluated: folding space into one sector would cut off
                // any piece that crosses into its neighbour's.
                let mut best_d = f64::INFINITY;
                let mut best_c = col;
                for &cs in cos_sin {
                    let (d2, c2) = child.eval(polar_local(p, *axis, *radius, cs), col);
                    if d2 < best_d {
                        best_d = d2;
                        best_c = c2;
                    }
                }
                (best_d, best_c)
            }
            NodeKind::LinearArray { offsets, child } => {
                let mut best_d = f64::INFINITY;
                let mut best_c = col;
                for &off in offsets {
                    let (d2, c2) = child.eval(p.sub(off), col);
                    if d2 < best_d {
                        best_d = d2;
                        best_c = c2;
                    }
                }
                (best_d, best_c)
            }
            NodeKind::Mirror { axis, child } => {
                // The piece and its reflection, on whichever side it was placed.
                let q = match axis {
                    0 => Vec3::new(-p.x, p.y, p.z),
                    1 => Vec3::new(p.x, -p.y, p.z),
                    _ => Vec3::new(p.x, p.y, -p.z),
                };
                let (a, b) = (child.eval(p, col), child.eval(q, col));
                if a.0 <= b.0 { a } else { b }
            }
            NodeKind::Shell { thickness, child } => {
                let (d, c) = child.eval(p, col);
                (d.abs() - thickness * 0.5, c)
            }
        };

        (d_local * self.scale, c_out)
    }

    #[inline]
    pub fn eval_dist(&self, p: Vec3) -> f64 {
        self.eval(p, DEFAULT_COLOR).0
    }

    #[inline]
    pub fn eval_root(&self, p: Vec3) -> (f64, [f64; 3]) {
        self.eval(p, DEFAULT_COLOR)
    }

    /// The smallest measure of any piece (mm, scales included) and what it belongs to.
    pub fn thinnest(&self) -> (f64, &'static str) {
        let of = |list: &[CompiledNode]| {
            list.iter().map(CompiledNode::thinnest).fold((f64::INFINITY, ""), |a, b| if b.0 < a.0 { b } else { a })
        };
        let (d, name) = match &self.kind {
            NodeKind::Box { half, .. } => (2.0 * half.x.min(half.y).min(half.z), "box"),
            NodeKind::Sphere { r } => (2.0 * r, "sphere"),
            NodeKind::Cylinder { r, half_h, .. } => (2.0 * r.min(*half_h), "cylinder"),
            NodeKind::Cone { r1, r2, half_h } => (2.0 * r1.max(*r2).min(*half_h), "cone"),
            NodeKind::Torus { minor, .. } => (2.0 * minor, "torus"),
            NodeKind::Capsule { r, .. } => (2.0 * r, "capsule"),
            NodeKind::HexPrism { r, half_h } => (2.0 * r.min(*half_h), "hex_prism"),
            NodeKind::Strut { r, .. } => (2.0 * r, "strut"),
            NodeKind::Union { children, .. } | NodeKind::Subtract { children, .. } | NodeKind::Intersect { children, .. } => of(children),
            NodeKind::PolarArray { child, .. } | NodeKind::LinearArray { child, .. } | NodeKind::Mirror { child, .. } => child.thinnest(),
            NodeKind::Shell { thickness, child } => {
                let inner = child.thinnest();
                if *thickness <= inner.0 { (*thickness, "shell") } else { inner }
            }
        };
        (d * self.scale, name)
    }

    fn name(&self) -> &'static str {
        match &self.kind {
            NodeKind::Box { .. } => "box",
            NodeKind::Sphere { .. } => "sphere",
            NodeKind::Cylinder { .. } => "cylinder",
            NodeKind::Cone { .. } => "cone",
            NodeKind::Torus { .. } => "torus",
            NodeKind::Capsule { .. } => "capsule",
            NodeKind::HexPrism { .. } => "hex_prism",
            NodeKind::Strut { .. } => "strut",
            NodeKind::Union { .. } => "union",
            NodeKind::Subtract { .. } => "subtract",
            NodeKind::Intersect { .. } => "intersect",
            NodeKind::PolarArray { .. } => "polar_array",
            NodeKind::LinearArray { .. } => "linear_array",
            NodeKind::Mirror { .. } => "mirror",
            NodeKind::Shell { .. } => "shell",
        }
    }

    /// What of the node matters inside a ball, for a scene of thousands of pieces to cost
    /// there what a few cost. Nearer than `3 * r` the distance is the same as before.
    fn prune(&self, center: Vec3, r: f64) -> Option<CompiledNode> {
        let gap = |lo: Vec3, hi: Vec3, c: Vec3| lo.sub(c).max_comp(c.sub(hi)).max_comp(Vec3::default()).len();
        if gap(self.bounds_min, self.bounds_max, center) >= 4.0 * r {
            return None;
        }
        let mut p = center.sub(self.translate);
        if self.has_rot {
            p = mat_mul_vec(&self.rot_inv, p);
        }
        p = p.mul(1.0 / self.scale);
        let r = r / self.scale;
        // A blend reaches farther than the pieces it joins.
        let kept = |list: &[CompiledNode], k: f64| -> Vec<CompiledNode> { list.iter().filter_map(|c| c.prune(p, r + 0.25 * k)).collect() };
        let kind = match &self.kind {
            NodeKind::Union { smooth_k, children } => {
                let children = kept(children, *smooth_k);
                if children.is_empty() {
                    return None;
                }
                NodeKind::Union { smooth_k: *smooth_k, children }
            }
            NodeKind::Subtract { smooth_k, children } => {
                let mut list = vec![children[0].prune(p, r + 0.25 * smooth_k)?];
                list.extend(kept(&children[1..], *smooth_k));
                NodeKind::Subtract { smooth_k: *smooth_k, children: list }
            }
            NodeKind::LinearArray { offsets, child } => {
                let offsets: Vec<Vec3> = offsets.iter().copied().filter(|o| gap(child.bounds_min, child.bounds_max, p.sub(*o)) < 4.0 * r).collect();
                if offsets.is_empty() {
                    return None;
                }
                // One copy left: look inside it as well.
                match offsets[..] {
                    [only] => {
                        let child = Box::new(child.prune(p.sub(only), r)?);
                        NodeKind::LinearArray { offsets, child }
                    }
                    _ => NodeKind::LinearArray { offsets, child: child.clone() },
                }
            }
            NodeKind::PolarArray { radius, axis, cos_sin, child } => {
                let cos_sin: Vec<(f64, f64)> =
                    cos_sin.iter().copied().filter(|cs| gap(child.bounds_min, child.bounds_max, polar_local(p, *axis, *radius, *cs)) < 4.0 * r).collect();
                match cos_sin[..] {
                    [] => return None,
                    [only] => {
                        let child = Box::new(child.prune(polar_local(p, *axis, *radius, only), r)?);
                        NodeKind::PolarArray { radius: *radius, axis: *axis, cos_sin, child }
                    }
                    _ => NodeKind::PolarArray { radius: *radius, axis: *axis, cos_sin, child: child.clone() },
                }
            }
            other => other.clone(),
        };
        Some(CompiledNode { kind, ..self.shell_of() })
    }

    /// The same place, turn, scale and color, with nothing inside.
    fn shell_of(&self) -> CompiledNode {
        CompiledNode {
            kind: NodeKind::Sphere { r: 0.0 },
            translate: self.translate,
            rot_inv: self.rot_inv,
            has_rot: self.has_rot,
            scale: self.scale,
            color: self.color,
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
        }
    }

    /// The node seen from inside a ball, as `measure` asks for it.
    pub fn near(&self, center: Vec3, r: f64) -> Option<Local<impl Fn(Vec3) -> f64>> {
        let node = self.prune(center, r)?;
        let cost = node.cost();
        Some(Local { dist: move |p: Vec3| node.eval_dist(p).min(3.0 * r), cost })
    }

    /// Cutters that remove nothing. A hole placed off the piece used to give a solid
    /// block, and nothing in the report said that the hole was not there.
    pub fn idle_cutters(&self) -> Vec<String> {
        let mut found = Vec::new();
        let children: Vec<&CompiledNode> = match &self.kind {
            NodeKind::Union { children, .. } | NodeKind::Subtract { children, .. } | NodeKind::Intersect { children, .. } => children.iter().collect(),
            NodeKind::PolarArray { child, .. } | NodeKind::LinearArray { child, .. } | NodeKind::Mirror { child, .. } | NodeKind::Shell { child, .. } => vec![child],
            _ => Vec::new(),
        };
        if let NodeKind::Subtract { children, .. } = &self.kind {
            let base = &children[0];
            for (i, cutter) in children.iter().enumerate().skip(1) {
                let (lo, hi) = (base.bounds_min.max_comp(cutter.bounds_min), base.bounds_max.min_comp(cutter.bounds_max));
                if !overlap(&|p| base.eval_dist(p), &|p| cutter.eval_dist(p), lo, hi, (2e7 / (base.cost() + cutter.cost())).min(2e5)) {
                    let c = cutter.bounds_min.add(cutter.bounds_max).mul(0.5);
                    found.push(format!(
                        "'subtract' removes nothing with its piece {} ('{}', centred at {:.1}, {:.1}, {:.1}): it does not reach the '{}'. Check its translate and size.",
                        i + 1, cutter.name(), c.x, c.y, c.z, base.name()
                    ));
                }
            }
        }
        for child in children {
            found.extend(child.idle_cutters());
        }
        found
    }

    /// Shapes evaluated for each point of space, copies included.
    pub fn cost(&self) -> f64 {
        1.0 + match &self.kind {
            NodeKind::Union { children, .. } | NodeKind::Subtract { children, .. } | NodeKind::Intersect { children, .. } => {
                children.iter().map(CompiledNode::cost).sum()
            }
            NodeKind::PolarArray { cos_sin, child, .. } => cos_sin.len() as f64 * child.cost(),
            NodeKind::LinearArray { offsets, child } => offsets.len() as f64 * child.cost(),
            NodeKind::Mirror { child, .. } => 2.0 * child.cost(),
            NodeKind::Shell { child, .. } => child.cost(),
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_sphere_and_subtract_sdf() {
        let spec = NodeSpec {
            op: "subtract".into(),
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
            children: vec![
                NodeSpec {
                    op: "sphere".into(),
                    radius: Some(10.0),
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
                },
                NodeSpec {
                    op: "cylinder".into(),
                    radius: Some(4.0),
                    height: Some(30.0),
                    translate: [0.0; 3],
                    rotate_deg: [0.0; 3],
                    scale: 1.0,
                    color: None,
                    size: None,
                    radius_bottom: None,
                    radius_top: None,
                    major_radius: None,
                    minor_radius: None,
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
                },
            ],
        };
        let compiled = compile_node(&spec, 0).unwrap();
        // Origin is inside subtracted bore -> positive (outside solid)
        assert!((compiled.eval_dist(Vec3::new(0.0, 0.0, 0.0)) - 4.0).abs() < 1e-9);
        // Point at (7, 0, 0) is inside solid shell (4..10) -> negative (-3.0)
        assert!((compiled.eval_dist(Vec3::new(7.0, 0.0, 0.0)) + 3.0).abs() < 1e-9);
    }
}
