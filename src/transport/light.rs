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
use crate::wave::beams;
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
    /// Share of the launched power left by the branches taken: the same
    /// number, by the same rule, as the wave windows carry.
    share: f64,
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
        let had = self.s[0];
        let pick = g.f() < pr;
        if pick {
            self.s = Mueller::diag(a.rs, a.rp).ap(self.s);
            self.scale(1.0 / pr);
            self.d = reflect(self.d, n);
        } else {
            self.s = Mueller::diag(a.ts, a.tp).ap(self.s);
            self.scale(1.0 / (1.0 - pr));
            self.d = refract(self.d, n, n1 / n2.re, a.cos_t.unwrap());
            self.med = m2;
        }
        if had > 0.0 {
            self.share *= self.s[0] / had * if pick { pr } else { 1.0 - pr };
        }
        true
    }
    fn polarizer(&mut self, ax: V3) {
        self.frame((ax - self.d * ax.dot(self.d)).unit());
        let had = self.s[0];
        self.s = Mueller::diag(1.0.into(), 0.0.into()).ap(self.s);
        if had > 0.0 {
            self.share *= self.s[0] / had;
        }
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
    let mut b = Beam { p: p + w, d, s, rf, med, share: 0.0 };
    b.scale(d.z / (r * r) * PI * a.front_radius.powi(2) * (-b.loss(sp) * r).exp());
    b.arrive(sc, sp, g)
}

/// Every light path as rays.  `n`: number of light paths per point light, and
/// for all emitters together.
pub fn render(sc: &Scene, n: usize, seed: u64) -> Image {
    rays(sc, n, seed, None)
}

/// The same light, but whatever specular bodies throw on matter arrives as a
/// wave.  `waves`: source points (each with its own wavelength) per point
/// light; `samples`: points on matter for each.  `lamps`: treat emitters the
/// same way, point by point.  Not the default because it is slow and seldom
/// matters: a lamp seen under a wider angle than the fringes washes them out.
pub fn render_waves(sc: &Scene, n: usize, waves: usize, samples: usize, lamps: bool, seed: u64, verbose: bool) -> Image {
    let mut im = rays(sc, n, seed, Some((beams::FLOOR, lamps)));
    let mut g = Rng::new(seed ^ 0xbea35);
    let s = &sc.sensor;
    let k = LUX * (LMAX - LMIN) / waves as f64 * (s.nx * s.ny) as f64 / (s.width * s.height);
    let mut run = |source: &mut dyn FnMut(&Spectral, &mut Rng) -> (V3, Vec<(V3, f64)>, Box<dyn Fn(V3) -> f64 + Sync>)| {
        let mut cut = None;
        for q in 0..waves {
            let sp = sc.at(LMIN + (q as f64 + g.f()) * (LMAX - LMIN) / waves as f64);
            let (src, cones, weigh) = source(&sp, &mut g);
            // One spacing does for all points of a lamp; it goes as lambda^1/2.
            if cut.is_none() {
                cut = beams::plan(sc, &sp, src, &cones, &*weigh, &mut g).map(|c| beams::Cut { step: c.step / sp.nm.sqrt(), ..c });
            }
            let Some(mut c) = cut.and_then(|c| c.from(sc, src, &cones, &*weigh, &mut g)) else { continue };
            c.step *= sp.nm.sqrt();
            let sheet = beams::Sheet::new(beams::throw(sc, &sp, src, &cones, c, &*weigh, &mut g), sc, &sp, samples);
            let lit = sheet.sample(sc, g.next());
            if verbose && q == 0 {
                eprintln!("{} windows, {:.3} mm apart at {:.0} mm; {} points on matter", sheet.w.len(), c.step, c.radius, lit.len());
            }
            let seed = g.next();
            let c = cmf(sp.nm);
            let hits: Vec<(usize, Stokes)> = lit
                .par_chunks(512)
                .enumerate()
                .flat_map_iter(|(i, lit)| {
                    let mut g = Rng::new(seed ^ ((i as u64) << 24));
                    let mut out = vec![];
                    let mut put = |v: Option<(P2, Stokes)>| {
                        if let Some((i, st)) = v.and_then(|(x, st)| Some((pixel(s, x)?, st))) {
                            out.push((i, st));
                        }
                    };
                    for l in lit {
                        let mut b = Beam { p: l.p, d: -l.n, s: [l.power, 0., 0., 0.], rf: l.n.perp(), med: l.med, share: 0.0 };
                        let Material::Lambert(rho) = &sc.objects[l.obj].material else { continue };
                        matte(sc, &sp, &mut b, l.n, rho.at(sp.nm), &mut g, &mut put);
                        trace(sc, &sp, b, l.power, Been { spec: true, free: true, ..Been::default() }, None, &mut g, &mut put);
                    }
                    out
                })
                .collect();
            for (i, st) in hits {
                im.add(i, st.map(|v| v * k), &c);
            }
        }
    };
    let cones = |c: V3, through| Aimer::new(sc, c, through, false).cones;
    for l in &sc.lights {
        let c = v3(l.position[0], l.position[1], l.position[2]);
        let lum = l.candela * l.spectrum.per_lumen();
        run(&mut |sp, g| {
            let p = if l.radius > 0.0 { c + v3(g.normal(), g.normal(), g.normal()).unit() * (l.radius * g.f().cbrt()) } else { c };
            let i = lum * l.spectrum.at(sp.nm);
            (p, cones(p, l.through), Box::new(move |_| i))
        });
    }
    let all = Lamps::new(sc);
    if lamps && all.any() && !sc.optics.is_empty() {
        run(&mut |sp, g| {
            let (p, side, i) = all.point(sp, g);
            (p, cones(p, None), Box::new(move |d| i * side.cos(d)))
        });
    }
    im
}

/// Which way a point of a lamp shines.
#[derive(Clone, Copy)]
enum Side {
    One(V3),
    Both(V3),
}
impl Side {
    fn cos(self, d: V3) -> f64 {
        match self {
            Side::One(n) => d.dot(n).max(0.0),
            Side::Both(n) => d.dot(n).abs(),
        }
    }
}
/// Emitters: shape, spectrum, radiance scale, area, luminance.
struct Lamps<'a>(Vec<(&'a Shape, &'a Spectrum, f64, f64, f64)>);
impl<'a> Lamps<'a> {
    fn new(sc: &'a Scene) -> Self {
        let of = |o: &'a Object| {
            let Material::Emitter(e, l) = &o.material else { return None };
            let area = match &o.shape {
                Shape::Sphere { r, .. } => 4.0 * PI * r * r,
                Shape::Patch { u, v, tri: false, .. } => u.cross(*v).len(),
                _ => return None,
            };
            Some((&o.shape, e, l * 1e-6 * e.per_lumen(), area, *l))
        };
        Lamps(sc.objects.iter().filter_map(of).collect())
    }
    fn any(&self) -> bool {
        !self.0.is_empty()
    }
    /// A point picked by power, and its intensity (per unit cosine) over the
    /// probability of picking it.
    fn point(&self, sp: &Spectral, g: &mut Rng) -> (V3, Side, f64) {
        let total: f64 = self.0.iter().map(|l| l.3 * l.4).sum();
        let mut u = g.f() * total;
        let l = self.0.iter().find(|l| { u -= l.3 * l.4; u <= 0.0 }).unwrap_or(&self.0[0]);
        let (p, side) = match l.0 {
            Shape::Sphere { c, r } => {
                let n = v3(g.normal(), g.normal(), g.normal()).unit();
                (*c + n * (r + 1e-7), Side::One(n))
            }
            Shape::Patch { o, u, v, .. } => (*o + *u * g.f() + *v * g.f(), Side::Both(u.cross(*v).unit())),
            _ => unreachable!(),
        };
        (p, side, l.2 * l.1.at(sp.nm) * total / l.4)
    }
}

fn pixel(s: &Sensor, x: P2) -> Option<usize> {
    let i = ((x[0] - s.center[0]) / s.width + 0.5) * s.nx as f64;
    let j = ((x[1] - s.center[1]) / s.height + 0.5) * s.ny as f64;
    (i >= 0.0 && j >= 0.0 && i < s.nx as f64 && j < s.ny as f64).then(|| j as usize * s.nx + i as usize)
}

fn rays(sc: &Scene, n: usize, seed: u64, waves: Option<(f64, bool)>) -> Image {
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
                        if let Some((i, st)) = v.and_then(|(x, st)| Some((pixel(s, x)?, st))) {
                            add(&mut im.px[i], st.map(|v| v * k), &cmf(sp.nm));
                        }
                    };
                    let b = Beam { p, d, s: [w, 0., 0., 0.], rf: d.perp(), med: sc.ambient, share: 1.0 };
                    trace(sc, sp, b, w, Been { point, ..Been::default() }, waves.filter(|w| point || w.1).map(|w| w.0), &mut g, &mut put);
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
    let lamps = Lamps::new(sc);
    if lamps.any() && !sc.optics.is_empty() {
        let shoot = |sp: &Spectral, g: &mut Rng| {
            let (p, side, i) = lamps.point(sp, g);
            let (d, pdf) = Aimer::new(sc, p, None, false).sample(g);
            let cos = side.cos(d);
            (cos > 0.0).then(|| (p + d * 1e-7, d, i * cos / pdf))
        };
        im.merge(&run(1 << 10, &shoot, false), 1.0);
    }
    im
}

/// Diffuse reflection at b.p: a share to the camera, then on in a new direction.
fn matte(sc: &Scene, sp: &Spectral, b: &mut Beam, n: V3, rho: f64, g: &mut Rng, put: &mut impl FnMut(Option<(P2, Stokes)>)) {
    b.s = [b.s[0] * rho, 0., 0., 0.];
    put(join(sc, sp, b.p + n * 1e-7, b.med, g, |dl| {
        let c = dl.dot(n);
        (c > 0.0).then(|| ([b.s[0] * c / PI, 0., 0., 0.], dl.perp()))
    }));
    let [x, y] = g.disk();
    let a = n.perp();
    b.d = (a * x + n.cross(a) * y + n * (1.0 - x * x - y * y).max(0.0).sqrt()).unit();
    b.rf = b.d.perp();
}

/// What a light path has met so far.
#[derive(Clone, Copy, Default)]
struct Been {
    /// It started from a point light.
    point: bool,
    /// Specular matter outside lens stacks; any diffuse or scattering matter.
    spec: bool,
    free: bool,
}

/// `waves`: leave out what the wave windows with this floor bring to matter.
#[allow(clippy::too_many_arguments)]
fn trace(sc: &Scene, sp: &Spectral, mut b: Beam, start: f64, been: Been, waves: Option<f64>, g: &mut Rng, put: &mut impl FnMut(Option<(P2, Stokes)>)) {
    let Been { point, mut spec, mut free } = been;
    let (mut rays_only, mut events) = (false, 0);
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
                // Shapes without a curvature here are beyond the wave windows.
                rays_only |= sc.objects[i].stacked || sc.objects[i].shape.curvature(h.n).is_none();
                events += 1;
            }
            Material::Polarizer(ax) => {
                b.polarizer(*ax);
                spec |= !sc.objects[i].stacked;
                rays_only |= sc.objects[i].stacked;
                events += 1;
            }
            Material::Screen(s) => {
                rays_only = true;
                if s.clearance([h.p.x, h.p.y]) < 0.0 {
                    return;
                }
            }
            Material::Lambert(rho) => {
                if !(spec || free) {
                    return;
                }
                if waves.is_some_and(|f| !free && !rays_only && events <= beams::MAX_EVENTS && b.share >= f) {
                    return; // arrives as a wave
                }
                free = true;
                let n = if b.d.dot(h.n) < 0.0 { h.n } else { -h.n };
                matte(sc, sp, &mut b, n, rho.at(sp.nm), g, put);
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
