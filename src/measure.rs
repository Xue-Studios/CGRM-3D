//! Volume, center of mass, inertia, surface and extent of the exact shape, with a margin.
//!
//! The mesh is not used for the numbers: it cuts every edge a little short, so a block
//! weighed 0.4% less than it should and a cone lost its tip. Here space is divided into
//! cubes, and a cube is divided again wherever the surface inside it bends or folds.

use std::collections::BinaryHeap;

use rayon::prelude::*;

use crate::scene::Vec3;

#[derive(Debug, Clone, Copy, Default)]
pub struct Measured {
    pub volume: f64,
    pub com: Vec3,
    /// Integral of x^2, y^2 and z^2 over the solid, from the center of mass (mm^5).
    pub second: [f64; 3],
    pub area: f64,
    /// How far the volume can be from the true one (mm^3).
    pub margin: f64,
}

/// Sums of 1, p and p^2 over the solid, the surface and the doubt.
#[derive(Clone, Copy, Default)]
struct Sums {
    v: f64,
    m: Vec3,
    s: Vec3,
    area: f64,
    margin: f64,
    evals: f64,
}

impl Sums {
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            m: self.m.add(o.m),
            s: self.s.add(o.s),
            area: self.area + o.area,
            margin: self.margin + o.margin,
            evals: self.evals + o.evals,
        }
    }

    /// A tetrahedron, with its sign.
    fn tet(&mut self, p: [Vec3; 4], sign: f64) {
        let v = sign * p[1].sub(p[0]).dot(p[2].sub(p[0]).cross(p[3].sub(p[0]))).abs() / 6.0;
        let sum = p[0].add(p[1]).add(p[2]).add(p[3]);
        let sq = p.iter().fold(sum_sq(sum), |a, q| a.add(sum_sq(*q)));
        self.v += v;
        self.m = self.m.add(sum.mul(0.25 * v));
        self.s = self.s.add(sq.mul(0.05 * v));
    }
}

fn sum_sq(p: Vec3) -> Vec3 {
    Vec3::new(p.x * p.x, p.y * p.y, p.z * p.z)
}

fn corner(c: Vec3, h: f64, i: usize) -> Vec3 {
    let side = |bit: usize| if i >> bit & 1 == 1 { h } else { -h };
    Vec3::new(c.x + side(0), c.y + side(1), c.z + side(2))
}

const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 1, 7, 5], [0, 5, 7, 4], [0, 4, 7, 6], [0, 6, 7, 2], [0, 2, 7, 3]];

/// A surface that leaves its flat piece by less than this part of the cube is smooth.
const SMOOTH: f64 = 0.02;

struct Walk<'a, F> {
    f: &'a F,
    depth: usize,
}

impl<F: Fn(Vec3) -> f64> Walk<'_, F> {
    /// The part of the solid inside the cube of center `c` and half side `h`.
    fn cube(&self, c: Vec3, h: f64, level: usize, out: &mut Sums) {
        let dc = (self.f)(c);
        out.evals += 1.0;
        let reach = h * 3f64.sqrt();
        if dc >= reach {
            return;
        }
        if dc <= -reach {
            return full(c, h, out);
        }
        // The first levels only look for the surface.
        if level < 1 {
            return self.split(c, h, level, out);
        }
        let d: [f64; 8] = std::array::from_fn(|i| {
            let v = (self.f)(corner(c, h, i));
            if v == 0.0 { 1e-300 } else { v }
        });
        out.evals += 8.0;
        let inside = d.iter().filter(|v| **v < 0.0).count();
        let bend = (0..4).map(|i| (0.5 * (d[i] + d[7 - i]) - dc).abs()).fold(0.0, f64::max);
        if inside == 0 || inside == 8 {
            if bend > SMOOTH * h && level < self.depth {
                return self.split(c, h, level, out);
            }
            if bend > SMOOTH * h && dc.abs() < reach {
                out.margin += 0.1 * h * h * h; // something small may be here
            }
            if inside == 8 {
                full(c, h, out);
            }
            return;
        }
        let mut here = Sums::default();
        let mut worst = 0.0_f64;
        for t in &TETS {
            let p = t.map(|i| corner(c, h, i));
            worst = worst.max(self.tet(p, t.map(|i| d[i]), &mut here));
            if worst > SMOOTH * h && level < self.depth {
                out.evals += here.evals;
                return self.split(c, h, level, out);
            }
        }
        if worst > SMOOTH * h {
            // An edge or a corner that was not divided any further.
            here.margin += here.area * worst * 0.5;
        }
        *out = out.add(here);
    }

    fn split(&self, c: Vec3, h: f64, level: usize, out: &mut Sums) {
        for i in 0..8 {
            self.cube(corner(c, 0.5 * h, i), 0.5 * h, level + 1, out);
        }
    }

    /// The solid inside a tetrahedron, taking the surface as flat and then correcting by
    /// how far that flat piece is from the real one. Gives back the largest such distance.
    fn tet(&self, p: [Vec3; 4], d: [f64; 4], out: &mut Sums) -> f64 {
        let (mut ins, mut outs) = ([0; 4], [0; 4]);
        let (mut ni, mut no) = (0, 0);
        for i in 0..4 {
            if d[i] < 0.0 {
                ins[ni] = i;
                ni += 1;
            } else {
                outs[no] = i;
                no += 1;
            }
        }
        let cut = |a: usize, b: usize| p[a].add(p[b].sub(p[a]).mul(d[a] / (d[a] - d[b])));
        match ni {
            0 => 0.0,
            4 => {
                out.tet(p, 1.0);
                0.0
            }
            1 => {
                let q = [0, 1, 2].map(|k| cut(ins[0], outs[k]));
                out.tet([p[ins[0]], q[0], q[1], q[2]], 1.0);
                self.skin(q, out)
            }
            3 => {
                let q = [0, 1, 2].map(|k| cut(outs[0], ins[k]));
                out.tet(p, 1.0);
                out.tet([p[outs[0]], q[0], q[1], q[2]], -1.0);
                self.skin(q, out)
            }
            _ => {
                let (a, b) = (p[ins[0]], p[ins[1]]);
                let (a0, a1) = (cut(ins[0], outs[0]), cut(ins[0], outs[1]));
                let (b0, b1) = (cut(ins[1], outs[0]), cut(ins[1], outs[1]));
                out.tet([a, a0, a1, b], 1.0);
                out.tet([a0, a1, b, b1], 1.0);
                out.tet([a0, b, b0, b1], 1.0);
                self.skin([a0, a1, b1], out).max(self.skin([a0, b1, b0], out))
            }
        }
    }

    fn skin(&self, q: [Vec3; 3], out: &mut Sums) -> f64 {
        let area = 0.5 * q[1].sub(q[0]).cross(q[2].sub(q[0])).len();
        out.area += area;
        if area <= 0.0 {
            return 0.0;
        }
        let mut worst = 0.0_f64;
        // The middles of the sides weigh a curve of second degree exactly.
        for k in 0..3 {
            let m = q[k].add(q[(k + 1) % 3]).mul(0.5);
            let off = (self.f)(m);
            worst = worst.max(off.abs());
            let dv = -off * area / 3.0;
            out.v += dv;
            out.m = out.m.add(m.mul(dv));
            out.s = out.s.add(sum_sq(m).mul(dv));
            out.margin += 0.03 * dv.abs();
        }
        out.evals += 3.0;
        worst
    }
}

fn full(c: Vec3, h: f64, out: &mut Sums) {
    let v = 8.0 * h * h * h;
    let own = h * h / 3.0;
    out.v += v;
    out.m = out.m.add(c.mul(v));
    out.s = out.s.add(sum_sq(c).add(Vec3::new(own, own, own)).mul(v));
}

/// The solid seen from one place: how far a point is from it, and what asking costs.
pub struct Local<G> {
    pub dist: G,
    pub cost: f64,
}

/// Measures a solid inside a box. `near(center, radius)` gives what of it matters inside
/// that ball, or `None` when nothing is there. Its distance must never be larger than the
/// real one. `max_work` counts work and not seconds, so the same request always gets the
/// same answer.
pub fn measure<G: Fn(Vec3) -> f64>(near: &(impl Fn(Vec3, f64) -> Option<Local<G>> + Sync), lo: Vec3, hi: Vec3, max_work: f64) -> Measured {
    let span = hi.sub(lo);
    let longest = span.x.max(span.y).max(span.z).max(1e-9);
    // An odd shift keeps flat faces off the sides of the cubes.
    let h = 0.5 * longest * 1.003 / 20.0;
    let from = lo.sub(Vec3::new(0.137 * h, 0.119 * h, 0.151 * h));
    let count = |s: f64| ((s + 0.16 * h) / (2.0 * h)).floor() as usize + 1;
    let (nx, ny, nz) = (count(span.x), count(span.y), count(span.z));
    let run = |depth: usize| -> Sums {
        // Added up in the same order whatever the number of processors.
        let slabs: Vec<Sums> = (0..nz * ny)
            .into_par_iter()
            .map(|k| {
                let mut out = Sums::default();
                for ix in 0..nx {
                    let at = Vec3::new(ix as f64, (k % ny) as f64, (k / ny) as f64).mul(2.0 * h);
                    let c = from.add(at).add(Vec3::new(h, h, h));
                    if let Some(local) = near(c, h * 3f64.sqrt()) {
                        let mut here = Sums::default();
                        Walk { f: &local.dist, depth }.cube(c, h, 0, &mut here);
                        here.evals *= local.cost;
                        out = out.add(here);
                    }
                }
                out
            })
            .collect();
        slabs.into_iter().fold(Sums::default(), Sums::add)
    };
    let mut depth = 1;
    let mut got = run(1);
    let mut before = Sums::default();
    while depth < 8 && (got.margin > 1e-4 * got.v.abs() || (got.area - before.area).abs() > 3e-3 * got.area) && got.evals * 4.0 < max_work {
        depth += 1;
        (before, got) = (got, run(depth));
    }
    // Along the edges the surface comes out short in proportion to the cube, so the last
    // step tells how much is still missing.
    let area = if depth > 2 { got.area + (got.area - before.area) } else { got.area };
    if got.v <= 0.0 {
        return Measured { margin: got.margin, ..Default::default() };
    }
    let com = got.m.mul(1.0 / got.v);
    let own = sum_sq(com).mul(got.v);
    let second = [got.s.x - own.x, got.s.y - own.y, got.s.z - own.z];
    Measured { volume: got.v, com, second, area, margin: 2.0 * got.margin }
}

/// A cube that may hold solid farther along a direction than what was found so far.
struct Ahead(f64, Vec3, f64);

impl PartialEq for Ahead {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for Ahead {}
impl PartialOrd for Ahead {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ahead {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// How far the solid `f < 0` reaches along `dir`, one of the axes. `None` when it is empty.
fn reach(f: &(impl Fn(Vec3) -> f64 + Sync), lo: Vec3, hi: Vec3, dir: Vec3, max_evals: f64) -> Option<f64> {
    let span = hi.sub(lo);
    let h = 0.5 * span.x.max(span.y).max(span.z).max(1e-9);
    let mid = lo.add(hi).mul(0.5);
    // The cube starts level with the box, whose side is often the answer.
    let half = 0.5 * span.dot(Vec3::new(dir.x.abs(), dir.y.abs(), dir.z.abs()));
    let start = mid.add(dir.mul(half - h));
    let top = |c: Vec3, h: f64| c.dot(dir) + h;
    let mut open = BinaryHeap::from([Ahead(top(start, h), start, h)]);
    let mut best = f64::NEG_INFINITY;
    let mut evals = 0.0;
    while let Some(Ahead(bound, c, half)) = open.pop() {
        if bound <= best + 1e-6 * h || evals > max_evals {
            break;
        }
        for i in 0..8 {
            let q = corner(c, 0.5 * half, i);
            let d = f(q);
            evals += 1.0;
            if d >= 0.5 * half * 3f64.sqrt() {
                continue;
            }
            // From a point inside, walk forward: `d` says how far it is safe to go. From one
            // outside, first step to the nearest solid: a tip is thinner than any cube.
            let (mut p, mut d) = (q, d);
            if d >= 0.0 {
                let e = 1e-4 * half;
                let slope = |dx: f64, dy: f64, dz: f64| f(q.add(Vec3::new(dx, dy, dz))) - f(q.sub(Vec3::new(dx, dy, dz)));
                let down = Vec3::new(slope(e, 0.0, 0.0), slope(0.0, e, 0.0), slope(0.0, 0.0, e)).normalize();
                p = q.sub(down.mul(d + 1e-3 * half));
                d = f(p);
                evals += 7.0;
                if d < 0.0 {
                    best = best.max(p.dot(dir));
                }
            }
            for _ in 0..60 {
                if d >= -1e-9 * h {
                    break;
                }
                p = p.add(dir.mul(-d));
                best = best.max(p.dot(dir));
                d = f(p);
                evals += 1.0;
            }
            if top(q, 0.5 * half) > best + 1e-6 * h && half > 1e-7 * h {
                open.push(Ahead(top(q, 0.5 * half), q, 0.5 * half));
            }
        }
    }
    best.is_finite().then_some(best)
}

/// Lowest and highest corner of the solid.
pub fn extent(f: &(impl Fn(Vec3) -> f64 + Sync), lo: Vec3, hi: Vec3, max_evals: f64) -> Option<(Vec3, Vec3)> {
    let dirs = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)];
    let r: Vec<Option<f64>> = dirs.par_iter().map(|d| reach(f, lo, hi, Vec3::new(d.0, d.1, d.2), max_evals / 6.0)).collect();
    let r: Vec<f64> = r.into_iter().collect::<Option<_>>()?;
    Some((Vec3::new(-r[3], -r[4], -r[5]), Vec3::new(r[0], r[1], r[2])))
}

/// Whether two solids share any space, looking for it down to a thousandth of their size.
pub fn overlap(a: &impl Fn(Vec3) -> f64, b: &impl Fn(Vec3) -> f64, lo: Vec3, hi: Vec3, max_looks: f64) -> bool {
    let span = hi.sub(lo);
    if span.x <= 0.0 || span.y <= 0.0 || span.z <= 0.0 {
        return false;
    }
    let h = 0.5 * span.x.max(span.y).max(span.z);
    let mut open = vec![(lo.add(hi).mul(0.5), h)];
    let mut looked = 0.0;
    while let Some((c, half)) = open.pop() {
        let d = a(c).max(b(c));
        if d < -1e-6 * h {
            return true;
        }
        looked += 1.0;
        if d >= half * 3f64.sqrt() || half < 1e-3 * h {
            continue;
        }
        if looked > max_looks {
            return true; // not settled: say nothing rather than something false
        }
        open.extend((0..8).map(|i| (corner(c, 0.5 * half, i), 0.5 * half)));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn check(name: &str, f: impl Fn(Vec3) -> f64 + Sync, size: f64, volume: f64, area: f64, second_y: f64) {
        let b = Vec3::new(size, size, size);
        let m = measure(&|_, _| Some(Local { dist: &f, cost: 1.0 }), b.mul(-1.0), b, 2e7);
        let off = (m.volume / volume - 1.0).abs();
        println!("{name}: volume {:.3e} margin {:.1e} area {:.1e} second {:.1e}", m.volume / volume - 1.0, m.margin / volume, m.area / area - 1.0, m.second[1] / second_y - 1.0);
        assert!(off < 1e-4, "{name}: {} against {volume}", m.volume);
        assert!((m.volume - volume).abs() <= m.margin + 1e-9 * volume, "{name}: margin {} and error {}", m.margin, m.volume - volume);
        assert!((m.area / area - 1.0).abs() < 2e-3, "{name}: area {} against {area}", m.area);
        assert!((m.second[1] / second_y - 1.0).abs() < 1e-3, "{name}: {} against {second_y}", m.second[1]);
        assert!(m.com.len() < 1e-3 * size, "{name}: {:?}", m.com);
    }

    #[test]
    fn a_solid_reaches_as_far_as_its_tips() {
        // A thin cone, turned: its tip is finer than any cube.
        let (s, c) = 0.7_f64.sin_cos();
        let cone = |p: Vec3| {
            let q = Vec3::new(c * p.x + s * p.y, c * p.y - s * p.x, p.z);
            let side = (q.x.hypot(q.z) - 0.05 * (50.0 - q.y)) / 1.0_f64.hypot(0.05);
            side.max(q.y - 50.0).max(-50.0 - q.y)
        };
        let b = Vec3::new(60.0, 60.0, 60.0);
        let (lo, hi) = extent(&cone, b.mul(-1.0), b, 3e5).unwrap();
        // The tip is at -50 sin, 50 cos; the foot, a disc of radius 5, at the other end.
        for (got, want) in [(lo.x, -50.0 * s), (hi.y, 50.0 * c), (hi.x, 50.0 * s + 5.0 * c), (lo.y, -50.0 * c - 5.0 * s), (hi.z, 5.0), (lo.z, -5.0)] {
            assert!((got - want).abs() < 0.01, "{got} against {want}");
        }
        assert!(extent(&|p: Vec3| p.len() + 1.0, b.mul(-1.0), b, 3e4).is_none());
    }

    #[test]
    fn known_solids_are_measured_within_the_margin() {
        let block = |a: f64, b: f64, c: f64| {
            move |p: Vec3| {
                let q = Vec3::new(p.x.abs() - a, p.y.abs() - b, p.z.abs() - c);
                q.max_comp(Vec3::default()).len() + q.x.max(q.y).max(q.z).min(0.0)
            }
        };
        check("block", block(15.0, 8.0, 42.0), 43.0, 40_320.0, 8688.0, 40_320.0 * 256.0 / 12.0);
        let turned = move |p: Vec3| {
            let (s, c) = 0.5_f64.sin_cos();
            block(15.0, 8.0, 12.0)(Vec3::new(c * p.x + s * p.z, p.y, c * p.z - s * p.x))
        };
        check("turned block", turned, 25.0, 11_520.0, 3168.0, 11_520.0 * 256.0 / 12.0);
        check("ball", |p: Vec3| p.len() - 20.0, 21.0, 4.0 / 3.0 * PI * 8000.0, 1600.0 * PI, 4.0 / 15.0 * PI * 20f64.powi(5));
        let ring = |p: Vec3| (p.x.hypot(p.z) - 20.0).hypot(p.y) - 5.0;
        let v = 2.0 * PI * PI * 20.0 * 25.0;
        check("ring", ring, 26.0, v, 4.0 * PI * PI * 100.0, v * 25.0 / 4.0);
        let tube = |p: Vec3| (p.x.hypot(p.z) - 12.0).max(9.0 - p.x.hypot(p.z)).max(p.y.abs() - 15.0);
        let v = PI * (144.0 - 81.0) * 30.0;
        check("tube", tube, 16.0, v, 2.0 * PI * 21.0 * 30.0 + 2.0 * PI * 63.0, v * 900.0 / 12.0);
    }
}
