//! Waves on matter.  The field that specular bodies throw on any surface,
//! caustics included.
//!
//! The spherical wave of a source point is split into narrow Gaussian windows
//! of direction.  Each window travels along an ordinary ray (the same
//! `Carrier` and interface amplitudes as everywhere else) together with the
//! complex 2x2 matrices Q, P that hold its width and curvature.  Where the
//! windows land they are added as amplitudes, all of them, whatever way they
//! came, and squared once.  A window never becomes infinitely narrow, so a
//! caustic needs no special treatment.  Derivation: docs/THEORY.md.
use crate::math::*;
use crate::scene::*;
use crate::transport::carrier::*;
use crate::transport::families::nearest;
use rayon::prelude::*;

/// Complex 2x2 matrix.
#[derive(Clone, Copy, Debug)]
pub struct Cm([[C64; 2]; 2]);
impl Cm {
    fn unit(a: C64) -> Cm {
        let o = C64::from(0.0);
        Cm([[a, o], [o, a]])
    }
    fn lin(self, o: Cm, s: f64) -> Cm {
        Cm(std::array::from_fn(|i| std::array::from_fn(|j| self.0[i][j] + o.0[i][j] * s)))
    }
    fn det(self) -> C64 {
        self.0[0][0] * self.0[1][1] - self.0[0][1] * self.0[1][0]
    }
    fn inv(self) -> Cm {
        let (m, d) = (self.0, 1.0 / self.det());
        Cm([[m[1][1] * d, -m[0][1] * d], [-m[1][0] * d, m[0][0] * d]])
    }
    fn mul(self, o: Cm) -> Cm {
        Cm(std::array::from_fn(|i| std::array::from_fn(|j| self.0[i][0] * o.0[0][j] + self.0[i][1] * o.0[1][j])))
    }
    /// Real matrix from the left.
    fn left(self, m: M2) -> Cm {
        Cm(std::array::from_fn(|i| std::array::from_fn(|j| self.0[0][j] * m.0[i][0] + self.0[1][j] * m.0[i][1])))
    }
    fn part(self, f: impl Fn(C64) -> f64) -> M2 {
        M2(self.0.map(|r| r.map(&f)))
    }
    fn form(self, x: P2) -> C64 {
        let m = self.0;
        m[0][0] * (x[0] * x[0]) + (m[0][1] + m[1][0]) * (x[0] * x[1]) + m[1][1] * (x[1] * x[1])
    }
}
fn eig(m: Cm) -> [C64; 2] {
    let h = 0.5 * (m.0[0][0] + m.0[1][1]);
    let s = (h * h - m.det()).sqrt();
    [h + s, h - s]
}
fn norm(m: M2) -> f64 {
    m.0.iter().flatten().map(|v| v * v).sum::<f64>().sqrt()
}

/// One window under way.  Phase about the ray: k (n z + 1/2 x.P Q^-1 x),
/// x in the frame `f`; amplitude det(Q)^-1/2 with a continuous phase.
#[derive(Clone, Copy)]
struct Window {
    c: Carrier,
    f: [V3; 2],
    q: Cm,
    p: Cm,
    /// Q and P refer to this far ahead of the carrier.
    back: f64,
    /// Phase of det Q, followed without jumps.
    arg: f64,
    /// Share of the launched power kept by the branches taken so far.
    share: f64,
    /// Length of the last straight stretch.
    leg: f64,
    bent: bool,
}
impl Window {
    fn advance(&mut self, t: f64, sp: &Spectral) {
        let n = sp.n[self.c.med].re;
        // det(Q + t P/n) = det Q * (1 + t l1)(1 + t l2): no factor can circle 0.
        let s = (t - self.back) / n;
        self.back = 0.0;
        self.leg = t;
        for l in eig(self.q.inv().mul(self.p)) {
            self.arg += (1.0 + l * s).arg();
        }
        self.q = self.q.lin(self.p, s);
        self.c.advance(t, sp);
    }
    fn interact(&mut self, sc: &Scene, sp: &Spectral, i: usize, n: V3, reflect: bool) -> bool {
        let ob = &sc.objects[i];
        let (d1, n1, p1) = (self.c.d, sp.n[self.c.med].re, self.c.power());
        if !self.c.interact(sc, sp, i, n, reflect) || !(p1 > 0.0) {
            return false;
        }
        self.share *= self.c.power() / p1;
        if !matches!(ob.material, Material::Interface(_)) {
            return true;
        }
        let Some(curv) = ob.shape.curvature(n) else { return false };
        let (d2, n2) = (self.c.d, sp.n[self.c.med].re);
        let s = crate::physics::interface::s_axis(d1, n);
        let t = [s, n.cross(s)];
        let on = |f: [V3; 2]| M2([[f[0].dot(t[0]), f[0].dot(t[1])], [f[1].dot(t[0]), f[1].dot(t[1])]]);
        let a = on(self.f);
        let mut f2 = [s, d2.cross(s)];
        if on(f2).det() * a.det() < 0.0 {
            f2[1] = -f2[1];
        }
        let b = on(f2);
        // Phases agree along the surface, up to second order in position.
        let g = n1 * d1.dot(n) - n2 * d2.dot(n);
        let k = M2([0, 1].map(|i| [0, 1].map(|j| g * curv(t[i], t[j]))));
        if a.det().abs() < 1e-6 || b.det().abs() < 1e-6 {
            return false; // grazing
        }
        let on_surface = self.q.left(a.inv());
        self.p = self.p.left(a.t()).lin(on_surface.left(k), 1.0).left(b.t().inv());
        self.q = on_surface.left(b);
        self.f = f2;
        true
    }
}

/// A window where it meets matter.
pub struct Landed {
    pub p: V3,
    pub d: V3,
    pub obj: usize,
    pub med: usize,
    f: [V3; 2],
    /// Field for two input polarisations, everything but the Gaussian.
    e: [CV3; 2],
    /// P Q^-1 at p, and what it takes to move along the ray.
    m: Cm,
    q: Cm,
    pp: Cm,
    lam: [C64; 2],
    n: f64,
    leg: f64,
    /// k Im(P Q^-1): |field|^2 falls as exp(-x.g x).
    g: M2,
    /// Half sides of the box that encloses the footprint.
    ext: V3,
}
/// Windows are cut where their amplitude has fallen to exp(-CUT/2).
const CUT: f64 = 14.0;
impl Landed {
    /// Position across the beam, and along it.
    fn local(&self, y: V3) -> (P2, f64) {
        let r = y - self.p;
        ([r.dot(self.f[0]), r.dot(self.f[1])], r.dot(self.d))
    }
    /// Optical path to the point (x, z), less that to the landing point.  The
    /// window left the last interface narrow, so it reaches the point as a
    /// spherical wave from there: true distance and direction sines, where the
    /// quadratic form alone would have a paraboloid and direction tangents.
    fn phase(&self, m: Cm, x: P2, z: f64) -> C64 {
        let (t, x2) = (self.leg + z, x[0] * x[0] + x[1] * x[1]);
        if t * t < x2 || t <= 0.0 {
            return 0.5 * m.form(x) + self.n * z;
        }
        let r = (t * t + x2).sqrt();
        let c = t / r;
        // r - t - c^2 x^2 / 2t, without cancellation.
        let u = x2 * (1.0 / (r + t) - 0.5 * c * c / t);
        0.5 * c * c * m.form(x) + self.n * (z + u)
    }
    /// a, b with x.g x = (r.a)^2 + (r.b)^2 for the point p + r.
    fn axes(&self) -> (V3, V3) {
        let m = self.g.0;
        let l = m[0][0].sqrt();
        let c = m[0][1] / l;
        (self.f[0] * l + self.f[1] * c, self.f[1] * (m[1][1] - c * c).max(0.0).sqrt())
    }
}

/// How the source is cut into windows.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    /// Radius of the sphere on which windows are cut, and their spacing, mm.
    pub radius: f64,
    pub step: f64,
    /// Branches carrying less than this share are left to the ray tracer.
    pub floor: f64,
}
/// Window width (standard deviation of amplitude) over spacing: the windows
/// then add up to a constant within 1e-5.
const OVERLAP: f64 = 0.8;
/// Branches with a smaller share of the power are left to the ray tracer.
pub const FLOOR: f64 = 0.01;
/// Longest chain of interfaces followed as waves.
pub const MAX_EVENTS: usize = 24;

/// Directions worth looking at: cones (axis, cos of half angle).
pub type Cones = [(V3, f64)];

fn chart(cones: &Cones) -> (V3, f64) {
    let c = cones.iter().fold(V3::default(), |a, k| a + k.0);
    let axis = if c.len() > 1e-6 { c.unit() } else { cones[0].0 };
    let far = cones.iter().map(|k| k.0.dot(axis).clamp(-1., 1.).acos() + k.1.clamp(-1., 1.).acos()).fold(0.0, f64::max);
    (axis, far.min(PI))
}
/// Equal-area chart of the sphere about `axis`.
fn unchart(axis: V3, a: P2) -> V3 {
    let r2 = a[0] * a[0] + a[1] * a[1];
    let x = axis.perp();
    let s = (1.0 - 0.25 * r2).max(0.0).sqrt();
    (axis * (1.0 - 0.5 * r2) + (x * a[0] + axis.cross(x) * a[1]) * s).unit()
}

/// A window of amplitude width `w` on the sphere of radius `r` about the source.
/// (Cutting there and not at the source itself lets windows be narrow where
/// they meet matter however far the source is.)
fn start(sc: &Scene, sp: &Spectral, src: V3, d: V3, r: f64, w: f64) -> Window {
    let c = Carrier::launch(src, d, sc.ambient);
    let n = sp.n[sc.ambient].re;
    let x = d.perp();
    let p = C64::new(n / r, 1.0 / (sp.k * w * w));
    Window { c, f: [x, d.cross(x)], q: Cm::unit(1.0.into()), p: Cm::unit(p), back: r, arg: 0.0, share: 1.0, leg: 0.0, bent: false }
}

/// Follows a window through everything it can do, in order of events.
fn follow_all(sc: &Scene, sp: &Spectral, w: Window, floor: f64, at: &mut impl FnMut(&Window, usize, V3, bool)) {
    let mut todo = vec![(w, 0)];
    while let Some((mut w, depth)) = todo.pop() {
        let Some((i, h)) = nearest(sc, w.c.p, w.c.d, false) else { continue };
        w.advance(h.t, sp);
        let ob = &sc.objects[i];
        if ob.stacked || matches!(ob.shape, Shape::Fibers(_)) {
            continue;
        }
        match &ob.material {
            Material::Lambert(_) => {
                if w.bent {
                    at(&w, i, h.n, true);
                }
            }
            Material::Interface(_) | Material::Polarizer(_) if depth < MAX_EVENTS => {
                at(&w, i, h.n, false);
                for r in [false, true] {
                    let mut v = w;
                    v.bent = true;
                    if v.interact(sc, sp, i, h.n, r) && v.share >= floor {
                        todo.push((v, depth + 1));
                    }
                }
            }
            _ => {}
        }
    }
}

fn look(cones: &Cones, weigh: &(dyn Fn(V3) -> f64 + Sync), g: &mut Rng) -> Vec<V3> {
    let mut pick = || {
        let (axis, cm) = cones[(g.f() * cones.len() as f64) as usize];
        let r = (2.0 * g.f() * (1.0 - cm)).sqrt();
        let a = 2.0 * PI * g.f();
        unchart(axis, [r * a.cos(), r * a.sin()])
    };
    (0..600).map(|_| pick()).filter(|&d| weigh(d) > 0.0).collect()
}
/// Distance to the first body met.
fn first_body(sc: &Scene, src: V3, dirs: &[V3]) -> f64 {
    dirs.iter().filter_map(|&d| nearest(sc, src, d, false).map(|h| h.1.t)).fold(f64::INFINITY, f64::min)
}
impl Cut {
    /// The same spacing for another source point.  The radius must follow: a
    /// window is only narrow close to the sphere on which it was cut.
    pub fn from(self, sc: &Scene, src: V3, cones: &Cones, weigh: &(dyn Fn(V3) -> f64 + Sync), g: &mut Rng) -> Option<Cut> {
        let radius = if cones.is_empty() { f64::INFINITY } else { first_body(sc, src, &look(cones, weigh, g)) };
        radius.is_finite().then_some(Cut { radius, ..self })
    }
}

/// Cuts just before the nearest body, with a spacing that keeps windows narrow
/// where they land, given how far diffraction spreads them, and narrow against
/// every curved surface.
/// None: no light from here reaches matter by way of a specular body.
pub fn plan(sc: &Scene, sp: &Spectral, src: V3, cones: &Cones, weigh: &(dyn Fn(V3) -> f64 + Sync), g: &mut Rng) -> Option<Cut> {
    if cones.is_empty() {
        return None;
    }
    let floor = FLOOR;
    let dirs = look(cones, weigh, g);
    let radius = first_body(sc, src, &dirs);
    let (mut land, mut skin) = (vec![], vec![]);
    for d in dirs {
        // With 1/(k w^2) = 1: Q = (ray map from the sphere) + i B.
        follow_all(sc, sp, start(sc, sp, src, d, radius, sp.k.powf(-0.5)), floor, &mut |w, i, n0, end| {
            let (a, b) = (norm(w.q.part(|z| z.re)), norm(w.q.part(|z| z.im)));
            if end {
                land.push((b / (sp.k * a.max(1e-9))).sqrt());
            } else if let Some(c) = sc.objects[i].shape.curvature(n0) {
                let x = n0.perp();
                let y = n0.cross(x);
                let k = c(x, x).abs().max(c(y, y).abs());
                if k > 0.0 {
                    skin.push((0.3 / (k * k * sp.k)).cbrt() / a.max(1e-9));
                }
            }
        });
    }
    if land.is_empty() {
        return None;
    }
    let low = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 4).copied().unwrap_or(f64::INFINITY)
    };
    // The window that is narrowest on landing is still wide in direction.  1.4
    // times that balances both errors (Mie rainbow, spheres of 0.5 and 2 mm).
    // The edge of a beam, cut by a hole or by the cone itself, comes out as an
    // error function of this width, which costs 2 w / (sqrt(pi) R) of the power.
    let beam = cones.iter().map(|k| (1.0 - k.1 * k.1).max(0.0).sqrt() * radius).fold(f64::MAX, f64::min);
    let w = (1.4 * low(&mut land)).min(low(&mut skin)).min(0.03 * beam).min(0.02 * radius);
    Some(Cut { radius, step: w / OVERLAP, floor })
}

/// Cuts the light of a source point (1 W/sr, times `weigh(direction)`) into
/// windows and follows them until they meet diffuse matter.
pub fn throw(sc: &Scene, sp: &Spectral, src: V3, cones: &Cones, cut: Cut, weigh: &(dyn Fn(V3) -> f64 + Sync), g: &mut Rng) -> Vec<Landed> {
    if cones.is_empty() {
        return vec![];
    }
    let h = cut.step / cut.radius;
    let (axis, far) = chart(cones);
    let r = 2.0 * (0.5 * far).sin() + h;
    let m = (r / h).ceil() as i64;
    let off = [g.f(), g.f()];
    // Windows overlap; their sum must be the spherical wave itself.
    let share = 1.0 / (2.0 * PI * OVERLAP * OVERLAP) / cut.radius;
    (-m..=m)
        .into_par_iter()
        .flat_map_iter(|j| {
            let mut v = vec![];
            for i in -m..=m {
                let a = [(i as f64 + off[0]) * h, (j as f64 + off[1]) * h];
                if a[0] * a[0] + a[1] * a[1] >= 4.0 {
                    continue;
                }
                let d = unchart(axis, a);
                if !cones.iter().any(|k| d.dot(k.0) >= k.1) {
                    continue;
                }
                let amp = share * weigh(d).max(0.0).sqrt();
                if amp == 0.0 {
                    continue;
                }
                follow_all(sc, sp, start(sc, sp, src, d, cut.radius, OVERLAP * cut.step), cut.floor, &mut |w, i, n, end| {
                    if end {
                        v.extend(land(sc, sp, w, i, n, amp));
                    }
                });
            }
            v
        })
        .collect()
}
fn land(sc: &Scene, sp: &Spectral, w: &Window, obj: usize, nrm: V3, amp: f64) -> Option<Landed> {
    let qi = w.q.inv();
    let m = w.p.mul(qi);
    let g = m.part(|z| z.im * sp.k).sym();
    let n = sp.n[w.c.med].re;
    if !(g.0[0][0] > 0.0 && g.det() > 0.0) {
        return None;
    }
    // The oblique cut of the beam by the surface, plus the sag of the surface.
    let cos = w.c.d.dot(nrm);
    let cos = if cos.abs() < 0.02 { 0.02f64.copysign(cos) } else { cos };
    let v = w.f.map(|f| f - w.c.d * (nrm.dot(f) / cos));
    let gi = g.inv();
    let side = |a: P2| (CUT * (a[0] * gi.ap(a)[0] + a[1] * gi.ap(a)[1])).sqrt();
    let e = v3(side([v[0].x, v[1].x]), side([v[0].y, v[1].y]), side([v[0].z, v[1].z]));
    let x = nrm.perp();
    let bend = sc.objects[obj].shape.curvature(nrm).map_or(0.0, |c| c(x, x).abs() + c(nrm.cross(x), nrm.cross(x)).abs());
    let sag = bend * e.dot(e) + 1e-6 * (1.0 + e.len());
    let ext = v3(e.x + sag, e.y + sag, e.z + sag);
    let turns = sp.k * w.c.opl - 0.5 * w.arg;
    let c = C64::from_polar(amp / w.q.det().norm().sqrt(), turns);
    let e = w.c.e.map(|e| CV3 { x: e.x * c, y: e.y * c, z: e.z * c });
    Some(Landed {
        p: w.c.p, d: w.c.d, obj, med: w.c.med, f: w.f, e, m, q: w.q, pp: w.p, n, g, leg: w.leg,
        lam: eig(qi.mul(w.p)).map(|l| l / n),
        ext,
    })
}

/// Box trees over the footprints.
pub struct Sheet {
    pub w: Vec<Landed>,
    k: f64,
    /// Expected number of samples drawn from each window.
    quota: Vec<f64>,
    nodes: Vec<(V3, V3, u32, u32)>,
    /// What it takes to see that a point is outside a footprint, kept apart
    /// from the bulky rest: landing point and `axes`.
    near: Vec<(V3, V3, V3)>,
}
impl Sheet {
    pub fn new(mut w: Vec<Landed>, sc: &Scene, sp: &Spectral, samples: usize) -> Sheet {
        let mut nodes = vec![];
        if !w.is_empty() {
            // One tree per octave of size: a few huge footprints would spoil it.
            let size = |l: &Landed| l.ext.len().log2().floor() as i64;
            let mut key: Vec<(i64, Landed)> = w.into_par_iter().map(|l| (size(&l), l)).collect();
            key.par_sort_by_key(|k| k.0);
            let ends: Vec<usize> = (1..=key.len()).filter(|&i| i == key.len() || key[i].0 != key[i - 1].0).collect();
            w = key.into_iter().map(|k| k.1).collect();
            let mut from = 0;
            for to in ends {
                split(&mut w, from, to, &mut nodes);
                from = to;
            }
        }
        let power = |l: &Landed| {
            let Material::Lambert(rho) = &sc.objects[l.obj].material else { return 0.0 };
            (l.e[0].norm2() + l.e[1].norm2()) * rho.at(sp.nm) / l.g.det().sqrt()
        };
        let mut quota: Vec<f64> = w.iter().map(power).collect();
        let t: f64 = quota.iter().sum();
        quota.iter_mut().for_each(|q| *q *= samples as f64 / t.max(1e-300));
        let near = w.iter().map(|l| (l.p, l.axes().0, l.axes().1)).collect();
        Sheet { w, k: sp.k, quota, nodes, near }
    }
    /// The ray limit: where each window's ray lands, on what, with what power.
    pub fn rays(&self) -> impl Iterator<Item = (V3, usize, f64)> {
        // Windows overlap, so their energies do not just add up: factor.
        let c = 4.0 * PI * OVERLAP * OVERLAP;
        self.w.iter().map(move |l| (l.p, l.obj, c * 0.5 * (l.e[0].norm2() + l.e[1].norm2()) * PI / l.g.det().sqrt()))
    }
    /// Irradiance at `y` on object `obj` for light arriving against `n`, and
    /// the expected number of samples per unit area there.
    pub fn at(&self, y: V3, n: V3, obj: usize) -> (f64, f64) {
        let mut u = [CV3::default(); 2];
        let mut pdf = 0.0;
        let mut i = 0;
        while i < self.nodes.len() {
            let (lo, hi, a, b) = self.nodes[i];
            let inside = y.x >= lo.x && y.x <= hi.x && y.y >= lo.y && y.y <= hi.y && y.z >= lo.z && y.z <= hi.z;
            // b = 0: inner node, `a` is where to go on when it is missed.
            if b == 0 {
                i = if inside { i + 1 } else { a as usize };
                continue;
            }
            i += 1;
            if !inside {
                continue;
            }
            for j in a as usize..b as usize {
                let (p, a, b) = &self.near[j];
                let q = y - *p;
                let (a, b) = (q.dot(*a), q.dot(*b));
                let f = a * a + b * b;
                if f > CUT {
                    continue;
                }
                let l = &self.w[j];
                let c = -l.d.dot(n);
                if l.obj != obj || c <= 0.0 {
                    continue;
                }
                let (x, z) = l.local(y);
                pdf += self.quota[j] * l.g.det().sqrt() / PI * (-f).exp() * c;
                let m = if z.abs() < 1e-9 { l.m } else { l.pp.mul(l.q.lin(l.pp, z / l.n).inv()) };
                let gouy = (1.0 + l.lam[0] * z).sqrt() * (1.0 + l.lam[1] * z).sqrt();
                let a = (I * self.k * l.phase(m, x, z)).exp() / gouy * c.sqrt();
                for (u, e) in u.iter_mut().zip(&l.e) {
                    *u = *u + CV3 { x: e.x * a, y: e.y * a, z: e.z * a };
                }
            }
        }
        (0.5 * (u[0].norm2() + u[1].norm2()), pdf)
    }
    /// Points on matter with probability `pdf`, each with irradiance / pdf.
    pub fn sample(&self, sc: &Scene, seed: u64) -> Vec<Lit> {
        let mut acc = Rng::new(seed).f();
        let mut from = Vec::with_capacity(self.w.len());
        for (j, q) in self.quota.iter().enumerate() {
            acc += q;
            for _ in 0..acc as usize {
                from.push(j);
            }
            acc = acc.fract();
        }
        from.par_chunks(256)
            .enumerate()
            .flat_map_iter(|(c, js)| {
                let mut g = Rng::new(seed ^ ((c as u64 + 1) << 24));
                let mut out = vec![];
                for &j in js {
                    let l = &self.w[j];
                    // x = L^-T z / sqrt 2 for g = L L^T.
                    let m = l.g.0;
                    let a = m[0][0].sqrt();
                    let b = m[0][1] / a;
                    let c = (m[1][1] - b * b).sqrt();
                    let z = [g.normal(), g.normal()].map(|v| v * 0.5f64.sqrt());
                    if z[0] * z[0] + z[1] * z[1] > CUT {
                        continue;
                    }
                    let x1 = z[1] / c;
                    let x = [(z[0] - b * x1) / a, x1];
                    let o = l.p + l.f[0] * x[0] + l.f[1] * x[1];
                    // The surface near the landing point, on either side of it.
                    let sh = &sc.objects[l.obj].shape;
                    let fwd = sh.hit(o, l.d, 0.0).map(|h| (h.t, h));
                    let back = sh.hit(o, -l.d, 0.0).map(|h| (h.t, h));
                    let h = match (fwd, back) {
                        (Some(a), Some(b)) => if a.0 < b.0 { a.1 } else { b.1 },
                        (Some(a), None) | (None, Some(a)) => a.1,
                        _ => continue,
                    };
                    let n = if h.n.dot(l.d) < 0.0 { h.n } else { -h.n };
                    let (e, pdf) = self.at(h.p, n, l.obj);
                    if pdf > 0.0 {
                        out.push(Lit { p: h.p, n, obj: l.obj, med: l.med, power: e / pdf });
                    }
                }
                out
            })
            .collect()
    }
}
pub struct Lit {
    pub p: V3,
    pub n: V3,
    pub obj: usize,
    pub med: usize,
    pub power: f64,
}
fn split(w: &mut [Landed], at: usize, end: usize, nodes: &mut Vec<(V3, V3, u32, u32)>) {
    let s = &mut w[at..end];
    let (mut lo, mut hi) = (v3(f64::MAX, f64::MAX, f64::MAX), v3(f64::MIN, f64::MIN, f64::MIN));
    for l in s.iter() {
        let (a, b) = (l.p - l.ext, l.p + l.ext);
        lo = v3(lo.x.min(a.x), lo.y.min(a.y), lo.z.min(a.z));
        hi = v3(hi.x.max(b.x), hi.y.max(b.y), hi.z.max(b.z));
    }
    let me = nodes.len();
    if s.len() <= 6 {
        nodes.push((lo, hi, at as u32, end as u32));
        return;
    }
    nodes.push((lo, hi, 0, 0));
    let e = hi - lo;
    let key = |l: &Landed| if e.x >= e.y && e.x >= e.z { l.p.x } else if e.y >= e.z { l.p.y } else { l.p.z };
    let mid = s.len() / 2;
    s.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)));
    split(w, at, at + mid, nodes);
    split(w, at + mid, end, nodes);
    nodes[me].2 = nodes.len() as u32;
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Q and P must say where, and in which direction, a neighbouring ray goes.
    #[test]
    fn matrices_predict_the_neighbouring_ray() {
        let sc = Scene::parse(r#"{"media":{"air":{"n":{"constant":1}},"glass":{"n":{"constant":1.5}}},"ambient":"air","elements":[
          {"sphere":{"c":[0.3,0.2,0],"r":5,"inside":"glass","outside":"air","material":{"interface":[]}}},
          {"tube":{"c":[-20,3,14],"axis":[40,3,2],"r":4,"inside":"glass","outside":"air","material":{"interface":[]}}},
          {"quad":{"o":[-900,-900,40],"u":[1800,0,0],"v":[0,1800,90],"material":{"lambert":{"constant":1}}}},
          {"sphere":{"c":[0,0,0],"r":300,"inside":"air","outside":"air","material":{"lambert":{"constant":1}}}}],
          "sensor":{"z":100,"width":1,"height":1,"nx":1,"ny":1,"medium":"air"},"aim":{"front_z":0,"front_radius":1,"back_z":0,"back_radius":1}}"#).unwrap();
        let sp = sc.at(550.0);
        let src = v3(3., -2., -60.);
        let go = |d: V3| {
            let mut v = vec![];
            follow_all(&sc, &sp, start(&sc, &sp, src, d, 50.0, 1e6), 1e-4, &mut |w, i, _, end| if end { v.push((*w, i)) });
            v
        };
        let d0 = (v3(1.0, 0.5, -2.0) - src).unit();
        let a = go(d0);
        assert!(a.len() > 6, "{}", a.len());
        let (x, y) = (d0.perp(), d0.cross(d0.perp()));
        let h = 1e-6;
        for (e, s) in [(x, [1.0, 0.0]), (y, [0.0, 1.0])] {
            let (b, c) = (go((d0 + e * h).unit()), go((d0 - e * h).unit()));
            assert_eq!((a.len(), a.len()), (b.len(), c.len()));
            for (((u, i), (v, j)), (w, k)) in a.iter().zip(&b).zip(&c) {
                assert_eq!((i, i), (j, k));
                let n = sp.n[u.c.med].re;
                // Neighbours carried back to the plane across the ray at u.
                let on = |v: &Window| {
                    let r = v.c.p - u.c.p;
                    let t = r.dot(u.c.d) / v.c.d.dot(u.c.d);
                    let r = r - v.c.d * t;
                    (u.f.map(|f| f.dot(r)), u.f.map(|f| f.dot(v.c.d) * n), v.c.opl - n * t)
                };
                let (v, w) = (on(v), on(w));
                let s = s.map(|s| s * 50.0 * h);
                let (q, p) = (u.q.part(|z| z.re).ap(s), u.p.part(|z| z.re).ap(s));
                let tol = |a: P2| 1e-4 * (a[0].abs() + a[1].abs());
                for k in 0..2 {
                    let (dx, dp) = (0.5 * (v.0[k] - w.0[k]), 0.5 * (v.1[k] - w.1[k]));
                    assert!((q[k] - dx).abs() < tol(q), "position {q:?} {dx:?}");
                    assert!((p[k] - dp).abs() < tol(p), "direction {p:?} {dp:?}");
                }
                // Phase: 1/2 x.P Q^-1 x = 1/2 x.p for the neighbour at x.
                let phase = 0.5 * (q[0] * p[0] + q[1] * p[1]);
                let opl = 0.5 * (v.2 + w.2) - u.c.opl;
                assert!((phase - opl).abs() < 1e-2 * phase.abs() + 1e-12, "phase {phase:e} {opl:e}");
            }
        }
        // A window keeps its energy: |amplitude|^2 times its area.
        let mut v = vec![];
        follow_all(&sc, &sp, start(&sc, &sp, src, d0, 50.0, 0.05), 1e-4, &mut |w, i, n, end| if end { v.push(land(&sc, &sp, w, i, n, 1.0).unwrap()) });
        for (l, (u, _)) in v.iter().zip(&a) {
            let area = |g: M2| PI / g.det().sqrt();
            let e = 0.5 * (l.e[0].norm2() + l.e[1].norm2()) * area(l.g);
            let e0 = PI * 0.05 * 0.05 * u.share;
            assert!((e / e0 - 1.0).abs() < 1e-6, "energy {e} {e0}");
        }
    }
}

