//! The other half of the incoherent limit: light traced forwards from point
//! lights, for what the backward tracer cannot reach, because a random path
//! never finds a point.
//!
//! A path belongs here if its first non-specular event, counted from the
//! light, is a volume scattering, or a diffuse surface reached through at
//! least one specular one.  (Diffuse surfaces lit directly belong to
//! `path`; point light -> specular -> detector belongs to the wave
//! integrator.)  For extended emitters only paths that begin with a specular
//! event are followed; the rest is easy for `path`.  Every non-specular vertex is joined to a random point of the
//! camera's front element, and the light is followed through the real lens.
//!
//! A vertex seen through another glass body is not joined.  For emitters
//! `path` keeps those paths; for point lights they are missing.
use super::families::nearest;
use crate::film::*;
use crate::math::*;
use crate::physics::interface::*;
use crate::physics::polarization::*;
use crate::scene::*;
use crate::spectrum::*;
use rayon::prelude::*;

/// A pencil of light: position, direction, power as a Stokes vector with the
/// x axis `rf`, and the medium it is in.
#[derive(Clone, Copy)]
struct Beam {
    p: V3,
    d: V3,
    s: Stokes,
    rf: V3,
    med: usize,
}
impl Beam {
    fn frame(&mut self, x: V3) {
        self.s = Mueller::frame(self.d, self.rf, x).ap(self.s);
        self.rf = x;
    }
    fn scale(&mut self, f: f64) {
        self.s = self.s.map(|v| v * f);
    }
    /// Meets object `i` with specular matter; picks one branch.  False: gone.
    fn interface(&mut self, sc: &Scene, sp: &Spectral, i: usize, n: V3, floor: f64, g: &mut Rng) -> bool {
        let ob = &sc.objects[i];
        if matches!(ob.shape, Shape::Fibers(_)) {
            return false;
        }
        let from_pos = self.d.dot(n) < 0.0;
        let n = if from_pos { n } else { -n };
        let (m1, m2) = if from_pos { (ob.pos, ob.neg) } else { (ob.neg, ob.pos) };
        let f = if from_pos { &sp.films_rev[i] } else { &sp.films_fwd[i] };
        let (n1, n2) = (sp.n[m1].re, sp.n[m2]);
        let a = amplitudes(n1, n2, f, -self.d.dot(n), sp.nm);
        let r = 0.5 * (a.rs.norm_sqr() + a.rp.norm_sqr());
        let t = 0.5 * (a.ts.norm_sqr() + a.tp.norm_sqr());
        let open = a.cos_t.is_some() && n2.im <= 1e-2;
        let pr = if open { (r / (r + t)).clamp(floor, 1.0 - floor) } else { 1.0 };
        self.frame(s_axis(self.d, n));
        if g.f() < pr {
            self.s = Mueller::diag(a.rs, a.rp).ap(self.s);
            self.scale(1.0 / pr);
            self.d = reflect(self.d, n);
        } else {
            self.s = Mueller::diag(a.ts, a.tp).ap(self.s);
            self.scale(1.0 / (1.0 - pr));
            self.d = refract(self.d, n, n1 / n2.re, a.cos_t.unwrap());
            self.med = m2;
        }
        true
    }
    fn polarizer(&mut self, ax: V3) {
        self.frame((ax - self.d * ax.dot(self.d)).unit());
        self.s = Mueller::diag(1.0.into(), 0.0.into()).ap(self.s);
    }
    /// Loss per mm by absorption and scattering together.
    fn loss(&self, sp: &Spectral) -> f64 {
        sp.absorb[self.med] + sp.phase[self.med].as_ref().map_or(0.0, |p| p.0)
    }

    /// Through the camera onto the detector plane.
    fn arrive(mut self, sc: &Scene, sp: &Spectral, g: &mut Rng) -> Option<(P2, Stokes)> {
        for _ in 0..64 {
            let ts = (sc.sensor.z - self.p.z) / self.d.z;
            let h = nearest(sc, self.p, self.d, false);
            let t = h.as_ref().map_or(f64::INFINITY, |h| h.1.t);
            let k = self.loss(sp);
            if ts > 0.0 && t > ts {
                let q = self.p + self.d * ts;
                self.scale((-k * ts).exp());
                let x = v3(1., 0., 0.);
                self.frame((x - self.d * x.dot(self.d)).unit());
                return Some(([q.x, q.y], self.s));
            }
            let (i, h) = h?;
            self.scale((-k * h.t).exp());
            self.p = h.p;
            match &sc.objects[i].material {
                Material::Interface(_) => {
                    if !self.interface(sc, sp, i, h.n, 0.0, g) {
                        return None;
                    }
                }
                Material::Screen(s) if s.clearance([h.p.x, h.p.y]) >= 0.0 => {}
                Material::Polarizer(ax) => self.polarizer(*ax),
                _ => return None,
            }
        }
        None
    }
}

/// Directions worth sampling: cones round every specular body outside the
/// lens stacks, plus the full sphere where the air itself scatters.
struct Aimer {
    cones: Vec<(V3, f64)>,
    all: f64,
}
impl Aimer {
    fn new(sc: &Scene, src: V3, through: Option<([f64; 3], f64)>, fog: bool) -> Aimer {
        let balls = match through {
            Some((c, r)) => vec![(v3(c[0], c[1], c[2]), r)],
            None => sc.optics.clone(),
        };
        let cones: Vec<_> = balls
            .iter()
            .map(|&(c, r)| {
                let w = c - src;
                let s = (r / w.len()).min(1.0);
                (w.unit(), if s >= 1.0 { -1.0 } else { (1.0 - s * s).sqrt() })
            })
            .collect();
        let foggy = fog && sc.media[sc.ambient].particles.is_some();
        let all = if through.is_some() { 0.0 } else if cones.is_empty() { 1.0 } else if foggy { 0.1 } else { 0.0 };
        Aimer { cones, all }
    }
    fn sample(&self, g: &mut Rng) -> (V3, f64) {
        let (axis, cm) = if g.f() < self.all {
            (v3(0., 0., 1.), -1.0)
        } else {
            self.cones[(g.f() * self.cones.len() as f64) as usize]
        };
        let c = 1.0 - g.f() * (1.0 - cm);
        let (s, a) = ((1.0 - c * c).max(0.0).sqrt(), 2.0 * PI * g.f());
        let x = axis.perp();
        let d = (axis * c + x * (s * a.cos()) + axis.cross(x) * (s * a.sin())).unit();
        let q: f64 = self.cones.iter().filter(|k| d.dot(k.0) >= k.1).map(|k| 1.0 / (2.0 * PI * (1.0 - k.1))).sum();
        (d, self.all / (4.0 * PI) + (1.0 - self.all) * q / self.cones.len().max(1) as f64)
    }
}

/// Joins a vertex to the camera.  `rad(dl)`: Stokes vector per steradian sent
/// towards `dl`, and its x axis.
fn join(sc: &Scene, sp: &Spectral, p: V3, med: usize, g: &mut Rng, rad: impl Fn(V3) -> Option<(Stokes, V3)>) -> Option<(P2, Stokes)> {
    let a = &sc.aim;
    let u = g.disk().map(|x| x * a.front_radius);
    let w = v3(u[0], u[1], a.front_z) - p;
    let r = w.len();
    let d = w * (1.0 / r);
    if d.z <= 0.0 {
        return None;
    }
    let (s, rf) = rad(d)?;
    if nearest(sc, p, d, false).is_some_and(|h| h.1.t < r) {
        return None;
    }
    let mut b = Beam { p: p + w, d, s, rf, med };
    b.scale(d.z / (r * r) * PI * a.front_radius.powi(2) * (-b.loss(sp) * r).exp());
    b.arrive(sc, sp, g)
}

/// `n`: number of light paths per point light, and for all emitters together.
pub fn render(sc: &Scene, n: usize, seed: u64) -> Image {
    const NL: usize = 175;
    let sps: Vec<Spectral> =
        (0..NL).map(|i| sc.at(LMIN + (i as f64 + 0.5) * (LMAX - LMIN) / NL as f64)).collect();
    let s = &sc.sensor;
    let parts = 4 * rayon::current_num_threads();
    let per = n / parts;
    let k = LUX * (LMAX - LMIN) / (per * parts) as f64 * (s.nx * s.ny) as f64 / (s.width * s.height);
    // Everything that starts light: point lights, then emitters taken together.
    let run = |salt: u64, shoot: &(dyn Fn(&Spectral, &mut Rng) -> Option<(V3, V3, f64)> + Sync), point: bool| {
        (0..parts)
            .into_par_iter()
            .map(|part| {
                let mut im = Image::new(s.nx, s.ny);
                let mut g = Rng::new(seed.wrapping_mul(0x1000003) ^ ((salt << 20) + part as u64) ^ 0x11647);
                for q in 0..per {
                    let sp = &sps[(q + part) % NL];
                    let Some((p, d, w)) = shoot(sp, &mut g) else { continue };
                    let mut put = |v: Option<(P2, Stokes)>| {
                        let Some((x, st)) = v else { return };
                        let i = ((x[0] - s.center[0]) / s.width + 0.5) * s.nx as f64;
                        let j = ((x[1] - s.center[1]) / s.height + 0.5) * s.ny as f64;
                        if i >= 0.0 && j >= 0.0 && i < s.nx as f64 && j < s.ny as f64 {
                            add(&mut im.px[j as usize * s.nx + i as usize], st.map(|v| v * k), &cmf(sp.nm));
                        }
                    };
                    trace(sc, sp, p, d, w, point, &mut g, &mut put);
                }
                im
            })
            .reduce_with(|mut a, b| {
                a.merge(&b, 1.0);
                a
            })
            .unwrap()
    };
    let mut im = Image::new(s.nx, s.ny);
    for (li, l) in sc.lights.iter().enumerate() {
        let c = v3(l.position[0], l.position[1], l.position[2]);
        let aim = Aimer::new(sc, c, l.through, true);
        let lum = l.candela * l.spectrum.per_lumen();
        let shoot = |sp: &Spectral, g: &mut Rng| {
            let mut p = c;
            if l.radius > 0.0 {
                p = p + v3(g.normal(), g.normal(), g.normal()).unit() * (l.radius * g.f().cbrt());
            }
            let (d, pdf) = aim.sample(g);
            Some((p, d, lum * l.spectrum.at(sp.nm) / pdf))
        };
        im.merge(&run(li as u64, &shoot, true), 1.0);
    }
    // Emitters: (shape, spectrum, radiance scale, area), picked by power.
    let lamps: Vec<_> = sc
        .objects
        .iter()
        .filter_map(|o| match (&o.material, &o.shape) {
            (Material::Emitter(e, l), Shape::Sphere { r, .. }) => Some((&o.shape, e, l * 1e-6 * e.per_lumen(), 4.0 * PI * r * r, *l)),
            (Material::Emitter(e, l), Shape::Patch { u, v, tri: false, .. }) => Some((&o.shape, e, l * 1e-6 * e.per_lumen(), u.cross(*v).len(), *l)),
            _ => None,
        })
        .collect();
    if !lamps.is_empty() && !sc.optics.is_empty() {
        let total: f64 = lamps.iter().map(|l| l.3 * l.4).sum();
        let shoot = |sp: &Spectral, g: &mut Rng| {
            let mut u = g.f() * total;
            let l = lamps.iter().find(|l| { u -= l.3 * l.4; u <= 0.0 }).unwrap_or(&lamps[0]);
            let (p, n) = match l.0 {
                Shape::Sphere { c, r } => {
                    let n = v3(g.normal(), g.normal(), g.normal()).unit();
                    (*c + n * (r + 1e-7), Some(n))
                }
                Shape::Patch { o, u, v, .. } => (*o + *u * g.f() + *v * g.f(), None),
                _ => return None,
            };
            let (d, pdf) = Aimer::new(sc, p, None, false).sample(g);
            let cos = match (n, l.0) {
                (Some(n), _) => d.dot(n), // the inside of a lamp is not seen
                (None, Shape::Patch { u, v, .. }) => d.dot(u.cross(*v).unit()).abs(), // shines both ways
                _ => 0.0,
            };
            (cos > 0.0).then(|| (p + d * 1e-7, d, l.2 * l.1.at(sp.nm) * cos * l.3 / (l.3 * l.4 / total) / pdf))
        };
        im.merge(&run(1 << 10, &shoot, false), 1.0);
    }
    im
}

#[allow(clippy::too_many_arguments)]
fn trace(sc: &Scene, sp: &Spectral, p: V3, d: V3, start: f64, point: bool, g: &mut Rng, put: &mut impl FnMut(Option<(P2, Stokes)>)) {
    let mut b = Beam { p, d, s: [start, 0., 0., 0.], rf: d.perp(), med: sc.ambient };
    let (mut spec, mut free) = (false, false);
    for depth in 0..100 {
        let hit = nearest(sc, b.p, b.d, false);
        let len = hit.as_ref().map_or(f64::INFINITY, |h| h.1.t);
        if let Some((ext, ph)) = &sp.phase[b.med] {
            // Thin smoke is forced to scatter in half of the samples.
            let q = if len.is_finite() { 0.5 } else { 1.0 };
            let all = b.loss(sp);
            if g.f() < q {
                if !(point || spec || free) {
                    return;
                }
                let albedo = ph.sigma_s / ph.sigma_t;
                let t = if len.is_finite() {
                    let t = g.f() * len;
                    b.scale(ext * albedo * (-all * t).exp() * len / q);
                    t
                } else {
                    let t = -(1.0 - g.f()).ln() / all;
                    b.scale(ext * albedo / all);
                    t
                };
                b.p = b.p + b.d * t;
                put(join(sc, sp, b.p, b.med, g, |dl| {
                    let mut o = b;
                    let x = s_axis(b.d, dl);
                    o.frame(x);
                    Some((ph.mueller(b.d.dot(dl)).ap(o.s), x))
                }));
                let mu = ph.sample(g.f());
                let a = 2.0 * PI * g.f();
                let (x, st) = (b.d.perp(), (1.0 - mu * mu).max(0.0).sqrt());
                let d2 = (b.d * mu + x * (st * a.cos()) + b.d.cross(x) * (st * a.sin())).unit();
                b.frame(s_axis(b.d, d2));
                b.s = ph.mueller(mu).ap(b.s);
                b.scale(1.0 / ph.pdf(mu));
                b.d = d2;
                free = true;
                if !survive(&mut b, start, depth, g) {
                    return;
                }
                continue;
            }
            b.scale((-all * len).exp() / (1.0 - q));
        } else {
            b.scale((-b.loss(sp) * len.min(1e12)).exp());
        }
        let Some((i, h)) = hit else { return };
        b.p = h.p;
        match &sc.objects[i].material {
            Material::Interface(_) => {
                if !b.interface(sc, sp, i, h.n, 0.05, g) {
                    return;
                }
                spec |= !sc.objects[i].stacked;
            }
            Material::Polarizer(ax) => {
                b.polarizer(*ax);
                spec |= !sc.objects[i].stacked;
            }
            Material::Screen(s) => {
                if s.clearance([h.p.x, h.p.y]) < 0.0 {
                    return;
                }
            }
            Material::Lambert(rho) => {
                if !(spec || free) {
                    return;
                }
                free = true;
                let n = if b.d.dot(h.n) < 0.0 { h.n } else { -h.n };
                b.s = [b.s[0] * rho.at(sp.nm), 0., 0., 0.];
                put(join(sc, sp, b.p + n * 1e-7, b.med, g, |dl| {
                    let c = dl.dot(n);
                    (c > 0.0).then(|| ([b.s[0] * c / PI, 0., 0., 0.], dl.perp()))
                }));
                let [x, y] = g.disk();
                let a = n.perp();
                b.d = (a * x + n.cross(a) * y + n * (1.0 - x * x - y * y).max(0.0).sqrt()).unit();
                b.rf = b.d.perp();
            }
            _ => return,
        }
        if !survive(&mut b, start, depth, g) {
            return;
        }
    }
}

/// Russian roulette on what is left of the starting power.
fn survive(b: &mut Beam, start: f64, depth: usize, g: &mut Rng) -> bool {
    if depth < 6 {
        return b.s[0] > 0.0;
    }
    let q = (b.s[0] / start).clamp(0.05, 1.0);
    b.scale(1.0 / q);
    g.f() < q
}
