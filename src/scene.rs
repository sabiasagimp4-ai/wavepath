//! Scene = media + objects + lights + a detector.  Objects are pure geometry
//! and matter; they carry no hint about what picture they should produce.
use crate::math::*;
use crate::physics::interface::Film;
use crate::physics::medium::Medium;
use crate::physics::mie::MiePhase;
use crate::spectrum::Spectrum;
use serde::Deserialize;
use std::collections::BTreeMap;

// ---------------------------------------------------------------- shapes

#[derive(Clone, Debug)]
pub enum Shape {
    /// Conic of revolution about z: rho^2 + (1+k) z^2 - 2 R z = 0; r=0: plane.
    Conic { z: f64, r: f64, k: f64, ap: f64 },
    Annulus { z: f64, r0: f64, r1: f64 },
    Sphere { c: V3, r: f64 },
    /// o + a u + b v with a,b in [0,1]; `tri` keeps a+b<=1.
    Patch { o: V3, u: V3, v: V3, tri: bool },
    /// Side of a cylinder: from `c` along the unit vector `a` for a length h.
    Tube { c: V3, a: V3, r: f64, h: f64 },
    /// Flat ring (r0 = 0: disc) about `c`.
    Disc { c: V3, n: V3, r0: f64, r1: f64 },
    Fibers(FiberSet),
}

/// Bundle of curved cylinders (hair), each a polyline of capsules.
#[derive(Clone, Debug, Default)]
pub struct FiberSet {
    pub fibers: Vec<Vec<(V3, f64)>>,
    bounds: Vec<(V3, f64)>,
    all: (V3, f64),
}
fn bound(p: &[(V3, f64)]) -> (V3, f64) {
    let c = p.iter().fold(V3::default(), |a, b| a + b.0) * (1.0 / p.len() as f64);
    (c, p.iter().map(|q| (q.0 - c).len() + q.1).fold(0.0, f64::max))
}
impl FiberSet {
    pub fn new(fibers: Vec<Vec<(V3, f64)>>) -> FiberSet {
        let bounds: Vec<_> = fibers.iter().map(|f| bound(f)).collect();
        let all = bound(&bounds);
        FiberSet { fibers, bounds, all }
    }
}

#[derive(Clone, Copy)]
pub struct Hit {
    pub t: f64,
    pub p: V3,
    /// Normal, oriented to the object's `pos` side.
    pub n: V3,
}

pub fn hit_ball(c: V3, r: f64, o: V3, d: V3) -> bool {
    let q = o - c;
    let b = q.dot(d);
    let h = q.dot(q) - r * r;
    h < 0.0 || (b < 0.0 && b * b > h)
}
fn capsule(a: V3, b: V3, r: f64, o: V3, d: V3) -> Option<f64> {
    let (ba, oa) = (b - a, o - a);
    let (bb, bd, bo) = (ba.dot(ba), ba.dot(d), ba.dot(oa));
    let qa = bb - bd * bd;
    let qb = bb * d.dot(oa) - bo * bd;
    let qc = bb * oa.dot(oa) - bo * bo - r * r * bb;
    let h = qb * qb - qa * qc;
    if h < 0.0 {
        return None;
    }
    let t = (-qb - h.sqrt()) / qa;
    let y = bo + t * bd;
    if y > 0.0 && y < bb {
        return Some(t);
    }
    let oc = if y <= 0.0 { oa } else { o - b };
    let e = oc.dot(d);
    let h = e * e - (oc.dot(oc) - r * r);
    (h > 0.0).then(|| -e - h.sqrt())
}

impl Shape {
    /// Nearest intersection beyond `tmin`.
    pub fn hit(&self, o: V3, d: V3, tmin: f64) -> Option<Hit> {
        match self {
            Shape::Conic { ap, .. } => {
                let mut best: Option<Hit> = None;
                for h in self.conic_roots(o, d).into_iter().flatten() {
                    if h.t > tmin
                        && h.p.x * h.p.x + h.p.y * h.p.y <= ap * ap
                        && best.is_none_or(|b| h.t < b.t)
                    {
                        best = Some(h);
                    }
                }
                best
            }
            Shape::Annulus { z, r0, r1 } => {
                let t = (z - o.z) / d.z;
                if !(t > tmin) || !t.is_finite() {
                    return None;
                }
                let p = o + d * t;
                let r2 = p.x * p.x + p.y * p.y;
                (r2 > r0 * r0 && r2 < r1 * r1).then_some(Hit { t, p, n: v3(0., 0., 1.) })
            }
            Shape::Sphere { c, r } => {
                let q = o - *c;
                let b = q.dot(d);
                // Distance of the line from c first: exact for far origins too.
                let m = q - d * b;
                let h = r * r - m.dot(m);
                if h < 0.0 {
                    return None;
                }
                let h = h.sqrt();
                let t = if -b - h > tmin { -b - h } else { -b + h };
                let p = o + d * t;
                (t > tmin).then(|| Hit { t, p, n: (p - *c).unit() })
            }
            Shape::Patch { o: q, u, v, tri } => {
                let n = u.cross(*v);
                let t = (*q - o).dot(n) / d.dot(n);
                if !(t > tmin) || !t.is_finite() {
                    return None;
                }
                let p = o + d * t;
                let w = p - *q;
                let nn = n.dot(n);
                let a = w.cross(*v).dot(n) / nn;
                let b = u.cross(w).dot(n) / nn;
                let ok = a >= 0. && b >= 0. && if *tri { a + b <= 1. } else { a <= 1. && b <= 1. };
                ok.then(|| Hit { t, p, n: n.unit() })
            }
            Shape::Tube { c, a, r, h } => {
                let q = o - *c;
                let (qa, da) = (q.dot(*a), d.dot(*a));
                let (q, w) = (q - *a * qa, d - *a * da);
                let (k, b) = (w.dot(w), q.dot(w));
                let e = b * b - k * (q.dot(q) - r * r);
                if e < 0.0 || k < 1e-18 {
                    return None;
                }
                let e = e.sqrt();
                [(-b - e) / k, (-b + e) / k].into_iter().find(|&t| t > tmin && (0.0..=*h).contains(&(qa + t * da))).map(|t| Hit {
                    t,
                    p: o + d * t,
                    n: (q + w * t).unit(),
                })
            }
            Shape::Disc { c, n, r0, r1 } => {
                let t = (*c - o).dot(*n) / d.dot(*n);
                if !(t > tmin) || !t.is_finite() {
                    return None;
                }
                let p = o + d * t;
                let r2 = (p - *c).dot(p - *c);
                (r2 >= r0 * r0 && r2 < r1 * r1).then_some(Hit { t, p, n: *n })
            }
            Shape::Fibers(f) => {
                if !hit_ball(f.all.0, f.all.1, o, d) {
                    return None;
                }
                let mut best = f64::INFINITY;
                let mut n = V3::default();
                for (fib, b) in f.fibers.iter().zip(&f.bounds) {
                    if !hit_ball(b.0, b.1, o, d) {
                        continue;
                    }
                    for s in fib.windows(2) {
                        let r = 0.5 * (s[0].1 + s[1].1);
                        if let Some(t) = capsule(s[0].0, s[1].0, r, o, d) {
                            if t > tmin && t < best {
                                best = t;
                                let (p, ba) = (o + d * t, s[1].0 - s[0].0);
                                let y = ((p - s[0].0).dot(ba) / ba.dot(ba)).clamp(0., 1.);
                                n = (p - s[0].0 - ba * y).unit();
                            }
                        }
                    }
                }
                best.is_finite().then(|| Hit { t: best, p: o + d * best, n })
            }
        }
    }
    /// Curvature where the normal is `n`: the surface leaves its tangent plane
    /// by n/2 k(x, x) at tangential distance x.  None: not known.
    pub fn curvature(&self, n: V3) -> Option<impl Fn(V3, V3) -> f64> {
        // Everything here curves about at most two directions.
        let (k, axis) = match self {
            Shape::Sphere { r, .. } => (-1.0 / r, None),
            Shape::Tube { a, r, .. } => (-1.0 / r, Some(n.cross(*a))),
            Shape::Patch { .. } | Shape::Disc { .. } | Shape::Annulus { .. } => (0.0, None),
            Shape::Conic { .. } | Shape::Fibers(_) => return None,
        };
        Some(move |x: V3, y: V3| k * axis.map_or(x.dot(y), |b| x.dot(b) * y.dot(b)))
    }
    /// Enclosing ball.
    pub fn bound(&self) -> (V3, f64) {
        match self {
            Shape::Conic { z, r, k, ap } => {
                let s = if *r == 0.0 { 0.0 } else { ap * ap / (r * (1.0 + (1.0 - (1.0 + k) * ap * ap / (r * r)).max(0.0).sqrt())) };
                (v3(0., 0., z + 0.5 * s), ap.hypot(0.5 * s))
            }
            Shape::Annulus { z, r1, .. } => (v3(0., 0., *z), *r1),
            Shape::Sphere { c, r } => (*c, *r),
            Shape::Patch { o, u, v, .. } => (*o + (*u + *v) * 0.5, 0.5 * (*u + *v).len().max((*u - *v).len())),
            Shape::Tube { c, a, r, h } => (*c + *a * (0.5 * h), r.hypot(0.5 * h)),
            Shape::Disc { c, r1, .. } => (*c, *r1),
            Shape::Fibers(f) => f.all,
        }
    }
    fn conic_roots(&self, o: V3, d: V3) -> [Option<Hit>; 2] {
        let Shape::Conic { z, r, k, .. } = *self else { return [None; 2] };
        if r == 0.0 {
            let t = (z - o.z) / d.z;
            return [t.is_finite().then(|| Hit { t, p: o + d * t, n: v3(0., 0., 1.) }), None];
        }
        // Advance to the vertex plane first: keeps full precision for distant sources.
        let t0 = if d.z != 0.0 { (z - o.z) / d.z } else { 0.0 };
        let q = o + d * t0;
        let (oz, c1) = (q.z - z, 1.0 + k);
        let a = d.x * d.x + d.y * d.y + c1 * d.z * d.z;
        let b = q.x * d.x + q.y * d.y + c1 * oz * d.z - r * d.z;
        let c = q.x * q.x + q.y * q.y + c1 * oz * oz - 2.0 * r * oz;
        let h = b * b - a * c;
        if h < 0.0 {
            return [None; 2];
        }
        let w = -(b + b.signum() * h.sqrt());
        [w / a, c / w].map(|t| {
            if !t.is_finite() {
                return None;
            }
            let p = q + d * t;
            let nz = r - c1 * (p.z - z);
            (nz * r > 0.0)
                .then(|| Hit { t: t + t0, p, n: (v3(-p.x, -p.y, nz) * r.signum()).unit() })
        })
    }
    /// Intersection with the analytically continued surface (no rim), used when
    /// a wavefront is sampled along a fixed event sequence.
    pub fn hit_extended(&self, o: V3, d: V3) -> Option<Hit> {
        match self {
            Shape::Conic { .. } => {
                let rho = |h: &Hit| h.p.x * h.p.x + h.p.y * h.p.y;
                match self.conic_roots(o, d) {
                    [Some(a), Some(b)] => Some(if rho(&a) < rho(&b) { a } else { b }),
                    [a, b] => a.or(b),
                }
            }
            Shape::Patch { o: q, u, v, .. } => {
                let n = u.cross(*v);
                let t = (*q - o).dot(n) / d.dot(n);
                t.is_finite().then(|| Hit { t, p: o + d * t, n: n.unit() })
            }
            _ => self.hit(o, d, 1e-9),
        }
    }
    /// Position relative to the rim (1 = on the rim).
    pub fn rim(&self, p: V3) -> f64 {
        match self {
            Shape::Conic { ap, .. } => (p.x * p.x + p.y * p.y).sqrt() / ap,
            Shape::Patch { o, u, v, tri } => {
                let n = u.cross(*v);
                let w = p - *o;
                let a = w.cross(*v).dot(n) / n.dot(n);
                let b = u.cross(w).dot(n) / n.dot(n);
                let (x, y) = ((2.0 * a - 1.0).abs(), (2.0 * b - 1.0).abs());
                let m = x.max(y);
                if *tri { m.max(a + b) } else { m }
            }
            _ => 0.0,
        }
    }
}

// ------------------------------------------------- thin diffracting bodies

/// Matter thin along the ray.  In the ray limit it blocks, or passes; in the
/// wave picture it multiplies the field by a complex transmittance.
#[derive(Clone, Debug)]
pub enum Screen {
    /// Opaque plate with a polygonal hole (iris diaphragm). `bow` = 0 straight
    /// blades, 1 circular.
    Polygon { blades: usize, radius: f64, rot: f64, bow: f64 },
    /// Opaque plate with a nearly circular hole; harmonics (order, relative
    /// amplitude, phase) describe the margin.
    Pupil { radius: f64, center: P2, harmonics: Vec<[f64; 3]> },
    /// Upper / lower eyelid margins, parabolic arcs y = y0 -+ x^2/2rc, with a
    /// concave tear meniscus of the given radius resting on each.
    Lids { upper: P2, lower: P2, meniscus: f64, liquid: usize },
    /// Film of liquid with thickness variation of given rms (mm) and
    /// correlation length (mm).
    Ripple { rms: f64, corr: f64, liquid: usize, seed: u64 },
    /// Random monolayer of spheres: areal density per mm^2.
    Spheres { radius_nm: f64, index: usize, host: usize, per_mm2: f64, seed: u64 },
    /// Radially arranged fibre cells: `rows` cells round the circumference,
    /// separated by membranes of thickness `wall` (mm) and depth `depth` (mm).
    RadialCells { rows: usize, wall: f64, depth: f64, jitter: f64, membrane: usize, host: usize, r0: f64, seed: u64 },
    /// Slice of a fibre bundle: (point, point, radius).
    Hair { segs: Vec<(V3, V3, f64)>, fiber: usize },
    /// Opaque plate with slits: [x centre, width, height].
    Slits(Vec<[f64; 3]>),
    /// Nothing: a bookkeeping plane.
    Empty,
}
impl Screen {
    /// Signed clearance to the nearest opaque edge (mm, >0 = open).
    pub fn clearance(&self, p: P2) -> f64 {
        let [x, y] = p;
        match self {
            Screen::Polygon { blades, radius, rot, bow } => {
                let r = x.hypot(y);
                let w = 2.0 * PI / *blades as f64;
                let a = (y.atan2(x) - rot).rem_euclid(w) - 0.5 * w;
                let apothem = radius * (0.5 * w).cos();
                // Blade edge: circle through the corners with curvature bow/radius.
                if *bow <= 1e-9 {
                    apothem - r * a.cos()
                } else {
                    let rb = radius / bow;
                    let h = (rb * rb - (radius * (0.5 * w).sin()).powi(2)).sqrt();
                    let cx = apothem - h;
                    rb - (r * a.cos() - cx).hypot(r * a.sin())
                }
            }
            Screen::Pupil { radius, center, harmonics } => {
                let (x, y) = (x - center[0], y - center[1]);
                let a = y.atan2(x);
                let m: f64 = harmonics.iter().map(|h| h[1] * (h[0] * a + h[2]).cos()).sum();
                radius * (1.0 + m) - x.hypot(y)
            }
            Screen::Lids { upper, lower, .. } => {
                let [a, b] = Self::lid_heights(upper, lower, p);
                a.min(b)
            }
            Screen::Slits(s) => s
                .iter()
                .map(|s| (0.5 * s[1] - (x - s[0]).abs()).min(0.5 * s[2] - y.abs()))
                .fold(f64::NEG_INFINITY, f64::max),
            _ => f64::INFINITY,
        }
    }
    /// Distances above the lower and below the upper lid margin.
    pub fn lid_heights(upper: &P2, lower: &P2, p: P2) -> [f64; 2] {
        let q = 0.5 * p[0] * p[0];
        [upper[0] - q / upper[1] - p[1], p[1] - lower[0] - q / lower[1]]
    }
    /// Smallest dimension of an opening, which a lattice has to resolve.
    pub fn feature(&self) -> f64 {
        match self {
            Screen::Polygon { radius, .. } | Screen::Pupil { radius, .. } => *radius,
            Screen::Slits(s) => s.iter().map(|s| s[1].min(s[2])).fold(f64::INFINITY, f64::min),
            _ => f64::INFINITY,
        }
    }
    pub fn is_opaque_plate(&self) -> bool {
        matches!(self, Screen::Polygon { .. } | Screen::Pupil { .. } | Screen::Slits(_))
    }
}

// --------------------------------------------------------------- materials

#[derive(Clone, Debug)]
pub enum Material {
    /// Boundary between two media, optionally carrying thin films, listed from
    /// the neg side to the pos side: (medium, thickness nm).
    Interface(Vec<(usize, f64)>),
    Absorber,
    Lambert(Spectrum),
    /// Ideal linear polariser with the given transmission axis.
    Polarizer(V3),
    Screen(Screen),
    /// Lambertian emitter: luminance cd/m^2 and spectrum.
    Emitter(Spectrum, f64),
}
#[derive(Clone, Debug)]
pub struct Object {
    pub name: String,
    pub shape: Shape,
    pub neg: usize,
    pub pos: usize,
    pub material: Material,
    /// Slices of a body already present in ray space; invisible to the path
    /// integrator, seen only by the wave integrator.
    pub wave_only: bool,
    /// Part of a lens stack (as opposed to a body in the scene).
    pub stacked: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Light {
    pub position: [f64; 3],
    /// Luminous intensity in candela.
    pub candela: f64,
    pub spectrum: Spectrum,
    /// Radius of the source in mm; its points are mutually incoherent.
    #[serde(default)]
    pub radius: f64,
    /// A boxed-in lamp: every ray that leaves the box passes this ball
    /// (centre, radius).  Guides sampling only.
    #[serde(default)]
    pub through: Option<([f64; 3], f64)>,
}
#[derive(Clone, Debug, Deserialize)]
pub struct Sensor {
    pub z: f64,
    pub width: f64,
    pub height: f64,
    pub nx: usize,
    pub ny: usize,
    #[serde(default)]
    pub center: [f64; 2],
    pub medium: String,
}
/// Discs that guide sampling only (they do not affect expectations as long as
/// they cover the first / last clear aperture).
#[derive(Clone, Debug, Deserialize)]
pub struct Aim {
    pub front_z: f64,
    pub front_radius: f64,
    pub back_z: f64,
    pub back_radius: f64,
}

/// Consecutive objects with a common enclosing ball, to skip them together.
pub struct Group {
    pub range: std::ops::Range<usize>,
    pub ball: (V3, f64),
}
pub struct Scene {
    pub groups: Vec<Group>,
    /// Enclosing balls of the specular bodies outside lens stacks.
    pub optics: Vec<(V3, f64)>,
    pub media: Vec<Medium>,
    pub names: Vec<String>,
    pub objects: Vec<Object>,
    pub lights: Vec<Light>,
    pub sensor: Sensor,
    pub sensor_medium: usize,
    pub ambient: usize,
    pub aim: Aim,
}

// -------------------------------------------------------------- file format

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileScene {
    media: BTreeMap<String, Medium>,
    ambient: String,
    elements: Vec<Element>,
    #[serde(default)]
    lights: Vec<Light>,
    sensor: Sensor,
    aim: Aim,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Element {
    Stack(Stack),
    Sphere { c: [f64; 3], r: f64, inside: String, outside: String, material: Mat },
    Quad { o: [f64; 3], u: [f64; 3], v: [f64; 3], material: Mat },
    Box { min: [f64; 3], max: [f64; 3], #[serde(default)] inside: Option<String>, material: Mat },
    /// Side of a cylinder from c to c + axis.
    Tube { c: [f64; 3], axis: [f64; 3], r: f64, inside: String, outside: String, material: Mat },
    /// Flat ring with normal n, which points to the medium `above`.
    Disc { c: [f64; 3], n: [f64; 3], #[serde(default)] r0: f64, r1: f64, above: String, below: String, material: Mat },
    /// Triangular prism: triangle (a,b,c) extruded by e.
    Prism { a: [f64; 3], b: [f64; 3], c: [f64; 3], e: [f64; 3], inside: String, outside: String },
    Eyelashes(Lashes),
    Hair { points: Vec<[f64; 3]>, diameter_um: f64, medium: String, slices: usize },
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mat {
    Interface(Vec<(String, f64)>),
    Absorber,
    Lambert(Spectrum),
    Polarizer([f64; 3]),
    Emitter(Spectrum, f64),
}
#[derive(Deserialize)]
struct Stack {
    z0: f64,
    medium: String,
    rows: Vec<Row>,
    /// Outer radius of the opaque mount around each clear aperture.
    #[serde(default)]
    mount: f64,
}
/// One row of a lens prescription.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    #[serde(default)]
    r: f64,
    #[serde(default)]
    k: f64,
    /// Distance to the next vertex.
    t: f64,
    /// Clear diameter.
    d: f64,
    /// Medium after the surface; absent for thin bodies.
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    films: Vec<(String, f64)>,
    #[serde(default)]
    screen: Option<Scr>,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Scr {
    Polygon { blades: usize, radius: f64, #[serde(default)] rot_deg: f64, #[serde(default)] bow: f64 },
    Pupil { radius: f64, #[serde(default)] center: P2, #[serde(default)] harmonics: Vec<[f64; 3]> },
    Lids { upper: P2, lower: P2, meniscus: f64, liquid: String },
    Ripple { rms_nm: f64, corr: f64, liquid: String, seed: u64 },
    Spheres { radius_nm: f64, index: String, per_mm2: f64, seed: u64 },
    RadialCells { rows: usize, wall_nm: f64, depth_um: f64, jitter: f64, membrane: String, r0: f64, seed: u64 },
    Slits(Vec<[f64; 3]>),
    Empty,
}
#[derive(Deserialize)]
struct Lashes {
    count: usize,
    /// Lid margin: y = y0 -+ x^2 / 2rc, for |x| < half_width.
    y0: f64,
    rc: f64,
    half_width: f64,
    /// Depth of the lid margin at x = 0 and radius of the globe it wraps.
    z0: f64,
    globe: f64,
    /// Mean and standard deviation.
    length: P2,
    diameter_um: P2,
    /// Elevation of the hair in degrees at root and tip (positive = away from
    /// the opening), with a common spread.
    root_deg: f64,
    tip_deg: f64,
    spread_deg: f64,
    /// Horizontal splay in degrees per mm of x.
    splay: f64,
    /// +1 upper lid, -1 lower lid.
    side: f64,
    medium: String,
    slices: usize,
    seed: u64,
}

fn grow_lashes(l: &Lashes) -> Vec<Vec<(V3, f64)>> {
    let mut g = Rng::new(l.seed);
    (0..l.count)
        .map(|i| {
            let x = l.half_width * (2.0 * (i as f64 + 0.2 + 0.6 * g.f()) / l.count as f64 - 1.0);
            let y = l.y0 - l.side * x * x / (2.0 * l.rc);
            let z = l.z0 + x * x / (2.0 * l.globe);
            let len = (l.length[0] + l.length[1] * g.normal()).max(1.0);
            let dia = (l.diameter_um[0] + l.diameter_um[1] * g.normal()).max(15.0) * 1e-3;
            let a0 = l.root_deg + l.spread_deg * g.normal();
            let a1 = l.tip_deg + l.spread_deg * g.normal();
            let az = (l.splay * x + 0.5 * l.spread_deg * g.normal()).to_radians();
            const N: usize = 16;
            let mut p = v3(x, y, z);
            let mut out = vec![];
            for s in 0..=N {
                let f = s as f64 / N as f64;
                // Hair tapers to a fine tip over its distal part.
                let r = 0.5 * dia * (1.0 - f.powi(3)).max(0.08);
                out.push((p, r));
                let el = (a0 + (a1 - a0) * f).to_radians();
                let dir = v3(el.cos() * az.sin(), l.side * el.sin(), -el.cos() * az.cos());
                p = p + dir * (len / N as f64);
            }
            out
        })
        .collect()
}

impl Scene {
    pub fn load(path: &str) -> Result<Scene, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        Scene::parse(&s).map_err(|e| format!("{path}: {e}"))
    }
    pub fn parse(json: &str) -> Result<Scene, String> {
        let f: FileScene = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let names: Vec<String> = f.media.keys().cloned().collect();
        let media: Vec<Medium> = f.media.values().cloned().collect();
        let id = |s: &str| {
            names.iter().position(|n| n == s).ok_or_else(|| format!("unknown medium '{s}'"))
        };
        let mat = |m: Mat| -> Result<Material, String> {
            Ok(match m {
                Mat::Interface(f) => Material::Interface(
                    f.into_iter().map(|(n, t)| Ok((id(&n)?, t))).collect::<Result<_, String>>()?,
                ),
                Mat::Absorber => Material::Absorber,
                Mat::Lambert(s) => Material::Lambert(s),
                Mat::Polarizer(a) => Material::Polarizer(v3(a[0], a[1], a[2]).unit()),
                Mat::Emitter(s, l) => Material::Emitter(s, l),
            })
        };
        let ambient = id(&f.ambient)?;
        let mut objects = vec![];
        let v = |a: [f64; 3]| v3(a[0], a[1], a[2]);
        let (mut groups, mut optics) = (vec![], vec![]);
        for e in f.elements {
            let first = objects.len();
            let is_stack = matches!(e, Element::Stack(_));
            let mut add = |name: String, shape, neg, pos, material| {
                objects.push(Object { name, shape, neg, pos, material, wave_only: false, stacked: false })
            };
            match e {
                Element::Stack(st) => {
                    let (mut z, mut med) = (st.z0, id(&st.medium)?);
                    let last = st.rows.len() - 1;
                    for (i, r) in st.rows.into_iter().enumerate() {
                        // Coincident surfaces would be stepped over by a ray.
                        if r.t < 1e-5 && i < last {
                            return Err(format!("row {i}: spacing must be at least 1e-5 mm"));
                        }
                        let ap = 0.5 * r.d;
                        let shape = Shape::Conic { z, r: r.r, k: r.k, ap };
                        let (name, after, m) = if let Some(s) = r.screen {
                            let (tag, s) = match s {
                                Scr::Polygon { blades, radius, rot_deg, bow } => ("iris", Screen::Polygon { blades, radius, rot: rot_deg.to_radians(), bow }),
                                Scr::Pupil { radius, center, harmonics } => ("pupil", Screen::Pupil { radius, center, harmonics }),
                                Scr::Lids { upper, lower, meniscus, liquid } => ("lids", Screen::Lids { upper, lower, meniscus, liquid: id(&liquid)? }),
                                Scr::Ripple { rms_nm, corr, liquid, seed } => ("ripple", Screen::Ripple { rms: rms_nm * 1e-6, corr, liquid: id(&liquid)?, seed }),
                                Scr::Spheres { radius_nm, index, per_mm2, seed } => ("spheres", Screen::Spheres { radius_nm, index: id(&index)?, host: med, per_mm2, seed }),
                                Scr::RadialCells { rows, wall_nm, depth_um, jitter, membrane, r0, seed } => ("cells", Screen::RadialCells { rows, wall: wall_nm * 1e-6, depth: depth_um * 1e-3, jitter, membrane: id(&membrane)?, host: med, r0, seed }),
                                Scr::Slits(s) => ("slits", Screen::Slits(s)),
                                Scr::Empty => ("plane", Screen::Empty),
                            };
                            (format!("{i}:{tag}"), med, Material::Screen(s))
                        } else {
                            let n = r.n.ok_or_else(|| format!("row {i}: medium missing"))?;
                            (format!("{i}"), id(&n)?, mat(Mat::Interface(r.films))?)
                        };
                        add(name, shape, med, after, m);
                        if st.mount > ap {
                            let sag = if r.r == 0.0 { 0.0 } else {
                                ap * ap / (r.r * (1.0 + (1.0 - (1.0 + r.k) * ap * ap / (r.r * r.r)).max(0.0).sqrt()))
                            };
                            add(format!("{i}:mount"), Shape::Annulus { z: z + sag, r0: ap, r1: st.mount }, med, after, Material::Absorber);
                        }
                        med = after;
                        z += r.t;
                    }
                }
                Element::Sphere { c, r, inside, outside, material } => {
                    add("sphere".into(), Shape::Sphere { c: v(c), r }, id(&inside)?, id(&outside)?, mat(material)?)
                }
                Element::Quad { o, u, v: w, material } => {
                    add("quad".into(), Shape::Patch { o: v(o), u: v(u), v: v(w), tri: false }, ambient, ambient, mat(material)?)
                }
                Element::Tube { c, axis, r, inside, outside, material } => {
                    let h = v(axis).len();
                    add("tube".into(), Shape::Tube { c: v(c), a: v(axis).unit(), r, h }, id(&inside)?, id(&outside)?, mat(material)?)
                }
                Element::Disc { c, n, r0, r1, above, below, material } => {
                    add("disc".into(), Shape::Disc { c: v(c), n: v(n).unit(), r0, r1 }, id(&below)?, id(&above)?, mat(material)?)
                }
                Element::Box { min, max, inside, material } => {
                    let inside = inside.map_or(Ok(ambient), |s| id(&s))?;
                    let (a, b) = (v(min), v(max));
                    let d = b - a;
                    let (x, y, z) = (v3(d.x, 0., 0.), v3(0., d.y, 0.), v3(0., 0., d.z));
                    let m = mat(material)?;
                    for (o, p, q) in [(a, y, x), (a, x, z), (a, z, y), (b, -x, -y), (b, -z, -x), (b, -y, -z)] {
                        add("box".into(), Shape::Patch { o, u: p, v: q, tri: false }, inside, ambient, m.clone())
                    }
                }
                Element::Prism { a, b, c, e, inside, outside } => {
                    let (a, b, c, e) = (v(a), v(b), v(c), v(e));
                    // Orient so that face normals point outwards.
                    let (b, c) = if (b - a).cross(c - a).dot(e) < 0.0 { (b, c) } else { (c, b) };
                    let (i, o) = (id(&inside)?, id(&outside)?);
                    let m = Material::Interface(vec![]);
                    add("prism".into(), Shape::Patch { o: a, u: b - a, v: c - a, tri: true }, i, o, m.clone());
                    add("prism".into(), Shape::Patch { o: a + e, u: c - a, v: b - a, tri: true }, i, o, m.clone());
                    for (p, q) in [(a, b), (b, c), (c, a)] {
                        add("prism".into(), Shape::Patch { o: p, u: e, v: q - p, tri: false }, i, o, m.clone());
                    }
                }
                Element::Eyelashes(l) => {
                    let fib = grow_lashes(&l);
                    let m = id(&l.medium)?;
                    add_fibers(&mut objects, fib, m, ambient, l.slices, "lashes");
                }
                Element::Hair { points, diameter_um, medium, slices } => {
                    let r = diameter_um * 0.5e-3;
                    let fib = vec![points.into_iter().map(|p| (v(p), r)).collect()];
                    let m = id(&medium)?;
                    add_fibers(&mut objects, fib, m, ambient, slices, "hair");
                }
            }
            objects[first..].iter_mut().for_each(|o| o.stacked = is_stack);
            let new = &objects[first..];
            let balls: Vec<_> = new.iter().map(|o| o.shape.bound()).collect();
            if balls.is_empty() {
                continue;
            }
            let c = balls.iter().fold(V3::default(), |a, b| a + b.0) * (1.0 / balls.len() as f64);
            let r = balls.iter().map(|b| (b.0 - c).len() + b.1).fold(0.0, f64::max);
            let ball = (c, r * (1.0 + 1e-6));
            if !is_stack && new.iter().any(|o| matches!(o.material, Material::Interface(_) | Material::Polarizer(_)) && !matches!(o.shape, Shape::Fibers(_))) {
                optics.push(ball);
            }
            groups.push(Group { range: first..objects.len(), ball });
        }
        let sensor_medium = id(&f.sensor.medium)?;
        Ok(Scene { media, names, objects, lights: f.lights, sensor: f.sensor, sensor_medium, ambient, aim: f.aim, groups, optics })
    }

    /// Everything that depends on wavelength only, evaluated once.
    pub fn at(&self, nm: f64) -> Spectral {
        let n: Vec<C64> = self.media.iter().map(|m| m.index(nm)).collect();
        let films = |rev: bool| {
            self.objects
                .iter()
                .map(|o| match &o.material {
                    Material::Interface(f) => {
                        let mut v: Vec<Film> = f.iter().map(|&(m, t)| (n[m], t)).collect();
                        if rev {
                            v.reverse();
                        }
                        v
                    }
                    _ => vec![],
                })
                .collect()
        };
        let phase = self
            .media
            .iter()
            .enumerate()
            .map(|(i, m)| {
                m.particles.as_ref().map(|p| {
                    let ph = MiePhase::new(p.radius_nm, n[i].re, p.index.at(nm).into(), nm);
                    (ph.sigma_t * p.per_mm3, ph)
                })
            })
            .collect();
        let layers = self
            .objects
            .iter()
            .map(|o| match &o.material {
                Material::Screen(Screen::Spheres { radius_nm, index, host, per_mm2, .. }) => {
                    let ph = MiePhase::new(*radius_nm, n[*host].re, n[*index], nm);
                    Some((ph.sigma_t * per_mm2, ph))
                }
                _ => None,
            })
            .collect();
        Spectral {
            nm,
            layers,
            k: 2.0 * PI / (nm * 1e-6),
            absorb: self.media.iter().map(|m| m.absorption(nm)).collect(),
            films_fwd: films(false),
            films_rev: films(true),
            phase,
            n,
        }
    }
}

fn add_fibers(objects: &mut Vec<Object>, fib: Vec<Vec<(V3, f64)>>, m: usize, ambient: usize, slices: usize, name: &str) {
    let zs = fib.iter().flatten().map(|p| p.0.z);
    let (z0, z1) = (zs.clone().fold(f64::MAX, f64::min), zs.fold(f64::MIN, f64::max));
    let dz = (z1 - z0).max(1e-6) / slices as f64;
    let mut bins = vec![vec![]; slices];
    for s in fib.iter().flat_map(|f| f.windows(2)) {
        let mid = 0.5 * (s[0].0.z + s[1].0.z);
        bins[(((mid - z0) / dz) as usize).min(slices - 1)].push((s[0].0, s[1].0, 0.5 * (s[0].1 + s[1].1)));
    }
    let mk = |name: String, shape, material, wave_only| Object { name, shape, neg: m, pos: ambient, material, wave_only, stacked: false };
    objects.push(mk(name.into(), Shape::Fibers(FiberSet::new(fib)), Material::Interface(vec![]), false));
    for (i, segs) in bins.into_iter().enumerate() {
        let shape = Shape::Conic { z: z0 + (i as f64 + 0.5) * dz, r: 0.0, k: 0.0, ap: 1e9 };
        let mut o = mk(format!("{name}/{i}"), shape, Material::Screen(Screen::Hair { segs, fiber: m }), true);
        o.neg = ambient;
        objects.push(o);
    }
}

pub struct Spectral {
    pub nm: f64,
    /// Vacuum wavenumber, 1/mm.
    pub k: f64,
    pub n: Vec<C64>,
    pub absorb: Vec<f64>,
    pub films_fwd: Vec<Vec<Film>>,
    pub films_rev: Vec<Vec<Film>>,
    /// Extinction per mm and phase function of scattering media.
    pub phase: Vec<Option<(f64, MiePhase)>>,
    /// Optical depth and phase function of thin particle layers, per object.
    pub layers: Vec<Option<(f64, MiePhase)>>,
}
impl Spectral {
    pub fn lambda(&self) -> f64 {
        self.nm * 1e-6
    }
}
