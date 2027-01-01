//! Pure-Rust deterministic multi-view 3D studio raymarcher (`1600×900` PNG).
//!
//! Layout:
//! - Left (1020×804): Hero 3/4 Isometric Perspective PBR Studio Render with soft shadows,
//!   5-tap SDF ambient occlusion, and grounded millimeter blueprint floor.
//! - Right (480×804): 3 stacked orthographic engineering views: FRONT (+Z), TOP (+Y), SIDE (+X).
//! - Header & Telemetry HUD: Crisp embedded 5×7 scientific font (zero external font deps).

use std::io::BufWriter;

use rayon::prelude::*;

use crate::mesh::GeometryDiagnostics;
use crate::scene::{CompiledNode, Vec3};

const W: usize = 1600;
const H: usize = 900;

fn set_px(buf: &mut [u8], x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
        return;
    }
    let idx = (y as usize * W + x as usize) * 3;
    buf[idx] = rgb[0];
    buf[idx + 1] = rgb[1];
    buf[idx + 2] = rgb[2];
}

fn fill_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for y in y0.max(0)..y1.min(H as i32) {
        for x in x0.max(0)..x1.min(W as i32) {
            set_px(buf, x, y, rgb);
        }
    }
}

fn stroke_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for x in x0..=x1 {
        set_px(buf, x, y0, rgb);
        set_px(buf, x, y1, rgb);
    }
    for y in y0..=y1 {
        set_px(buf, x0, y, rgb);
        set_px(buf, x1, y, rgb);
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        _ => [0; 7],
    }
}

fn draw_text(buf: &mut [u8], x: i32, y: i32, text: &str, scale: i32, rgb: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            set_px(buf, cx + col * scale + sx, y + row as i32 * scale + sy, rgb);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

#[inline]
fn estimate_normal(root: &CompiledNode, p: Vec3, eps: f64) -> Vec3 {
    // Tetrahedron normal (4 SDF taps instead of 6)
    let k1 = Vec3::new(1.0, -1.0, -1.0);
    let k2 = Vec3::new(-1.0, -1.0, 1.0);
    let k3 = Vec3::new(-1.0, 1.0, -1.0);
    let k4 = Vec3::new(1.0, 1.0, 1.0);
    let d1 = root.eval_dist(p.add(k1.mul(eps)));
    let d2 = root.eval_dist(p.add(k2.mul(eps)));
    let d3 = root.eval_dist(p.add(k3.mul(eps)));
    let d4 = root.eval_dist(p.add(k4.mul(eps)));
    k1.mul(d1).add(k2.mul(d2)).add(k3.mul(d3)).add(k4.mul(d4)).normalize()
}

/// Whether the surface at distance `h` from `p` has material behind it. A cut as long as its piece leaves a place where
/// the distance is 0 and nothing is solid, and that isn't a surface.
fn is_solid_behind(root: &CompiledNode, p: Vec3, h: f64, eps: f64) -> bool {
    // The taps stay on this side of it, because on both sides of a place without material the distance grows.
    let to_it = estimate_normal(root, p, (h * 0.4).clamp(1e-7, eps)).mul(-1.0);
    [0.05, 0.3, 1.0].iter().any(|k| root.eval_dist(p.add(to_it.mul(h + eps * k))) < 0.0)
}

#[inline]
fn soft_shadow(root: &CompiledNode, ro: Vec3, rd: Vec3, t_min: f64, t_max: f64, k: f64) -> f64 {
    let mut res = 1.0_f64;
    let mut t = t_min;
    for _ in 0..40 {
        let h = root.eval_dist(ro.add(rd.mul(t)));
        if h < -1e-9 {
            return 0.08;
        }
        // Only what would make it darker is looked at, so that a picture takes as long as before.
        let light = k * h / t;
        if light < res && is_solid_behind(root, ro.add(rd.mul(t)), h, t_min * 0.25) {
            res = light;
        }
        t += h.max(t_min * 0.5);
        if t > t_max {
            break;
        }
    }
    res.clamp(0.08, 1.0)
}

#[inline]
fn calc_ao(root: &CompiledNode, p: Vec3, n: Vec3, scale: f64, eps: f64) -> f64 {
    let mut occ = 0.0_f64;
    let mut sca = 1.0_f64;
    for i in 1..=5 {
        let h = scale * 0.022 * i as f64;
        let q = p.add(n.mul(h));
        let d = root.eval_dist(q);
        if d < h * 0.98 && is_solid_behind(root, q, d.max(0.0), eps) {
            occ += (h - d) * sca;
        }
        sca *= 0.72;
    }
    (1.0 - 2.4 * occ / scale.max(1.0)).clamp(0.18, 1.0)
}

#[inline]
fn shade_ray(
    root: &CompiledNode,
    ro: Vec3,
    rd: Vec3,
    floor_y: Option<f64>,
    scene_scale: f64,
    max_dist: f64,
) -> [u8; 3] {
    let eps = (scene_scale * 0.0007).clamp(0.003, 0.08);
    let mut t = 0.0_f64;
    let mut hit_obj = false;
    let mut obj_col = [0.5, 0.7, 0.9];

    // It hits where it goes in, and not where it comes near: see `is_solid_behind`.
    let mut outside = 0.0_f64;
    for _ in 0..240 {
        let (d, c) = root.eval_root(ro.add(rd.mul(t)));
        if d < -1e-9 {
            hit_obj = true;
            obj_col = c;
            for _ in 0..24 {
                let middle = 0.5 * (outside + t);
                if root.eval_dist(ro.add(rd.mul(middle))) < 0.0 {
                    t = middle;
                } else {
                    outside = middle;
                }
            }
            break;
        }
        outside = t;
        t += d.max(eps * 0.7);
        if t > max_dist {
            break;
        }
    }

    // Check studio floor plane intersection
    let mut hit_floor = false;
    let mut t_floor = max_dist + 1.0;
    if let Some(fy) = floor_y {
        if rd.y < -1e-6 {
            let tf = (fy - ro.y) / rd.y;
            if tf > 0.0 && tf < max_dist && (!hit_obj || tf < t) {
                hit_floor = true;
                t_floor = tf;
            }
        }
    }

    let l_key = Vec3::new(0.58, 0.74, 0.35).normalize();
    let l_fill = Vec3::new(-0.65, 0.35, -0.55).normalize();
    let l_rim = Vec3::new(-0.2, 0.5, -0.84).normalize();

    let rgb_f = if hit_floor {
        let p = ro.add(rd.mul(t_floor));
        let n = Vec3::new(0.0, 1.0, 0.0);
        let grid_step = (scene_scale / 5.0).max(5.0);
        let gx = ((p.x / grid_step).fract().abs() - 0.5).abs();
        let gz = ((p.z / grid_step).fract().abs() - 0.5).abs();
        let line = if gx > 0.475 || gz > 0.475 { 1.0 } else { 0.0 };
        let base = [0.06 + 0.06 * line, 0.085 + 0.08 * line, 0.12 + 0.11 * line];
        let sh = soft_shadow(root, p.add(n.mul(eps * 3.0)), l_key, eps * 4.0, scene_scale * 3.0, 10.0);
        let fade = (-(p.x.hypot(p.z) / (scene_scale * 2.2)).powi(2)).exp();
        let bg = [0.055, 0.075, 0.105];
        [
            bg[0] + (base[0] * (0.35 + 0.65 * sh) - bg[0]) * fade,
            bg[1] + (base[1] * (0.35 + 0.65 * sh) - bg[1]) * fade,
            bg[2] + (base[2] * (0.35 + 0.65 * sh) - bg[2]) * fade,
        ]
    } else if hit_obj {
        let p = ro.add(rd.mul(t));
        let n = estimate_normal(root, p, eps * 1.4);
        let view = rd.mul(-1.0);
        let ao = calc_ao(root, p, n, scene_scale, eps);
        let sh = soft_shadow(root, p.add(n.mul(eps * 3.5)), l_key, eps * 4.0, scene_scale * 2.5, 12.0);

        let diff_key = n.dot(l_key).max(0.0) * sh;
        let diff_fill = n.dot(l_fill).max(0.0) * 0.28;
        let hemi = (0.5 + 0.5 * n.y) * 0.24;

        let half_v = l_key.add(view).normalize();
        let spec = n.dot(half_v).max(0.0).powf(42.0) * 0.55 * sh;
        let rim = (1.0 - n.dot(view).max(0.0)).powf(3.0) * n.dot(l_rim).max(0.0) * 0.35;

        [
            obj_col[0] * (diff_key * 0.92 + diff_fill * 0.75 + hemi) * ao + spec * 1.0 + rim * 0.45,
            obj_col[1] * (diff_key * 0.90 + diff_fill * 0.88 + hemi) * ao + spec * 0.98 + rim * 0.75,
            obj_col[2] * (diff_key * 0.88 + diff_fill * 1.05 + hemi * 1.15) * ao + spec * 0.95 + rim * 1.0,
        ]
    } else {
        // Subtle vertical gradient studio backdrop
        let g = (0.5 + 0.5 * rd.y).clamp(0.0, 1.0);
        [0.045 + 0.03 * g, 0.062 + 0.04 * g, 0.092 + 0.055 * g]
    };

    // Reinhard tone map + gamma 2.2
    let tm = |c: f64| -> u8 {
        let m = (c.max(0.0) / (1.0 + c.max(0.0))).powf(1.0 / 2.2);
        (m.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [tm(rgb_f[0]), tm(rgb_f[1]), tm(rgb_f[2])]
}

struct Viewport {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    label: &'static str,
    cam_pos: Vec3,
    target: Vec3,
    up_hint: Vec3,
    ortho_half_h: Option<f64>,
    floor_y: Option<f64>,
}

fn render_viewport(img: &mut [u8], root: &CompiledNode, vp: &Viewport, scene_scale: f64) {
    let fwd = vp.target.sub(vp.cam_pos).normalize();
    let right = fwd.cross(vp.up_hint).normalize();
    let up = right.cross(fwd).normalize();
    let aspect = vp.w as f64 / vp.h as f64;
    let max_dist = scene_scale * 7.5;

    let rows: Vec<Vec<[u8; 3]>> = (0..vp.h)
        .into_par_iter()
        .map(|py| {
            let v = 1.0 - 2.0 * ((py as f64 + 0.5) / vp.h as f64);
            let mut row = Vec::with_capacity(vp.w);
            for px in 0..vp.w {
                let u = 2.0 * ((px as f64 + 0.5) / vp.w as f64) - 1.0;
                let (ro, rd) = if let Some(oh) = vp.ortho_half_h {
                    let offset = right.mul(u * oh * aspect).add(up.mul(v * oh));
                    (vp.cam_pos.add(offset), fwd)
                } else {
                    let fov = 0.62; // crisp studio telephoto perspective
                    let dir = fwd
                        .add(right.mul(u * aspect * fov))
                        .add(up.mul(v * fov))
                        .normalize();
                    (vp.cam_pos, dir)
                };
                row.push(shade_ray(root, ro, rd, vp.floor_y, scene_scale, max_dist));
            }
            row
        })
        .collect();

    for (py, row) in rows.iter().enumerate() {
        let gy = vp.y0 + py;
        for (px, &rgb) in row.iter().enumerate() {
            let gx = vp.x0 + px;
            let idx = (gy * W + gx) * 3;
            img[idx] = rgb[0];
            img[idx + 1] = rgb[1];
            img[idx + 2] = rgb[2];
        }
    }

    stroke_rect(
        img,
        vp.x0 as i32,
        vp.y0 as i32,
        (vp.x0 + vp.w - 1) as i32,
        (vp.y0 + vp.h - 1) as i32,
        [38, 52, 72],
    );
    fill_rect(img, vp.x0 as i32 + 10, vp.y0 as i32 + 10, vp.x0 as i32 + 10 + (vp.label.len() as i32) * 12 + 14, vp.y0 as i32 + 34, [15, 23, 34]);
    draw_text(img, vp.x0 as i32 + 17, vp.y0 as i32 + 15, vp.label, 2, [203, 213, 225]);
}

/// Render a `1600×900` 4-view studio engineering sheet PNG.
pub fn render_studio_sheet_png(root: &CompiledNode, diag: &GeometryDiagnostics) -> Result<Vec<u8>, String> {
    let mut img = vec![0u8; W * H * 3];
    fill_rect(&mut img, 0, 0, W as i32, H as i32, [11, 15, 20]);

    // Header HUD
    fill_rect(&mut img, 0, 0, W as i32, 72, [16, 22, 31]);
    fill_rect(&mut img, 0, 71, W as i32, 73, [30, 41, 59]);
    draw_text(&mut img, 24, 14, &diag.title, 3, [226, 232, 240]);
    let wt = if diag.watertight { "YES" } else { "NO" };
    let stats = format!(
        "CGRM-3D F64 | {:.1}X{:.1}X{:.1}MM | VOL {:.2}CM3 ({:.1}G) | TRIS {} | PARTS {} | WT {} | SHA {}",
        diag.dimensions_mm[0],
        diag.dimensions_mm[1],
        diag.dimensions_mm[2],
        diag.volume_cm3,
        diag.estimated_mass_g,
        diag.triangles,
        diag.connected_components,
        wt,
        &diag.stl_sha256[..8]
    );
    draw_text(&mut img, 24, 46, &stats, 2, [148, 163, 184]);

    let bmin = Vec3::new(diag.bbox_min_mm[0], diag.bbox_min_mm[1], diag.bbox_min_mm[2]);
    let bmax = Vec3::new(diag.bbox_max_mm[0], diag.bbox_max_mm[1], diag.bbox_max_mm[2]);
    let center = bmin.add(bmax).mul(0.5);
    let span = bmax.sub(bmin);
    let radius = (span.len() * 0.5).max(5.0);
    let dist = radius * 2.15;
    let ortho_h = radius * 1.02;

    let hero = Viewport {
        x0: 20,
        y0: 88,
        w: 1050,
        h: 792,
        label: "PERSPECTIVE STUDIO (3/4 ISO)",
        cam_pos: center.add(Vec3::new(dist * 0.72, dist * 0.56, dist * 0.78)),
        target: center,
        up_hint: Vec3::new(0.0, 1.0, 0.0),
        ortho_half_h: None,
        floor_y: Some(bmin.y - 0.15),
    };
    let front = Viewport {
        x0: 1090,
        y0: 88,
        w: 490,
        h: 254,
        label: "FRONT (+Z)",
        cam_pos: center.add(Vec3::new(0.0, 0.0, dist * 1.4)),
        target: center,
        up_hint: Vec3::new(0.0, 1.0, 0.0),
        ortho_half_h: Some(ortho_h),
        floor_y: None,
    };
    let top = Viewport {
        x0: 1090,
        y0: 357,
        w: 490,
        h: 254,
        label: "TOP (+Y)",
        cam_pos: center.add(Vec3::new(0.0, dist * 1.4, 0.001)),
        target: center,
        up_hint: Vec3::new(0.0, 0.0, -1.0),
        ortho_half_h: Some(ortho_h),
        floor_y: None,
    };
    let side = Viewport {
        x0: 1090,
        y0: 626,
        w: 490,
        h: 254,
        label: "SIDE (+X)",
        cam_pos: center.add(Vec3::new(dist * 1.4, 0.0, 0.0)),
        target: center,
        up_hint: Vec3::new(0.0, 1.0, 0.0),
        ortho_half_h: Some(ortho_h),
        floor_y: None,
    };

    for vp in [&hero, &front, &top, &side] {
        render_viewport(&mut img, root, vp, radius * 2.0);
    }

    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(BufWriter::new(&mut out), W as u32, H as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("PNG header error: {e}"))?;
        writer.write_image_data(&img).map_err(|e| format!("PNG write error: {e}"))?;
    }
    Ok(out)
}
