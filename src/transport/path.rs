//! Incoherent limit: backward Monte Carlo path tracing of Stokes vectors.
//! Each path has one wavelength (so dispersion is exact) and accumulates the
//! product of Mueller matrices from the detector outwards.
//!
//! Extended emitters are found both by aiming at them from diffuse surfaces
//! and smoke, and by chance; the two are combined by the balance heuristic.
//!
//! Paths from a *point* light that meet only specular surfaces are measure
//! zero here; they belong to the wave integrator, so the two images add.
use super::families::nearest;
use crate::film::*;
use crate::math::*;
use crate::physics::interface::*;
use crate::physics::mie::MiePhase;
use crate::physics::polarization::*;
use crate::scene::*;
use crate::spectrum::*;
use rayon::prelude::*;

struct Walk<'a> {
    sc: &'a Scene,
    sp: &'a Spectral,
    li: &'a [f64],
    /// Radiance of every emitter at this wavelength (0 for other objects).
    glow: &'a [f64],
    emitters: &'a [usize],
    /// Leave out what `light` covers.
    split: bool,
}

impl Walk<'_> {
    /// Unoccluded spectral irradiance (normal incidence) from light `i` at p.
    fn light(&self, i: usize, p: V3, med: usize, g: &mut Rng) -> Option<(V3, f64)> {
        let l = &self.sc.lights[i];
        let mut q = v3(l.position[0], l.position[1], l.position[2]);
        if l.radius > 0.0 {
            q = q + v3(g.normal(), g.normal(), g.normal()).unit() * (l.radius * g.f().cbrt());
        }
        let w = q - p;
        let r = w.len();
        let d = w * (1.0 / r);
        if nearest(self.sc, p, d, false).is_some_and(|h| h.1.t < r) {
            return None;
        }
        let ext = self.sp.absorb[med] + self.sp.phase[med].as_ref().map_or(0.0, |p| p.0);
        Some((d, self.li[i] / (r * r) * (-ext * r).exp()))
    }

    /// Direction to a random point of an emitter: (direction, object, pdf).
    fn aim(&self, p: V3, g: &mut Rng) -> Option<(V3, usize, f64)> {
        let i = self.emitters[(g.f() * self.emitters.len() as f64) as usize];
        let d = match &self.sc.objects[i].shape {
            Shape::Sphere { c, r } => {
                let w = *c - p;
                let q = 1.0 - r * r / w.dot(w);
                if q <= 0.0 {
                    return None;
                }
                let ct = 1.0 - g.f() * (1.0 - q.sqrt());
                let (st, a) = ((1.0 - ct * ct).max(0.0).sqrt(), 2.0 * PI * g.f());
                let w = w.unit();
                let x = w.perp();
                (w * ct + x * (st * a.cos()) + w.cross(x) * (st * a.sin())).unit()
            }
            Shape::Patch { o, u, v, tri: false } => (*o + *u * g.f() + *v * g.f() - p).unit(),
            _ => return None,
        };
        Some((d, i, self.aim_pdf(p, d, i)))
    }
    /// Density per steradian with which `aim` at p yields d towards emitter i.
    fn aim_pdf(&self, p: V3, d: V3, i: usize) -> f64 {
        let q = match &self.sc.objects[i].shape {
            Shape::Sphere { c, r } => {
                let q = 1.0 - r * r / (*c - p).dot(*c - p);
                if q <= 0.0 { 0.0 } else { 1.0 / (2.0 * PI * (1.0 - q.sqrt())) }
            }
            Shape::Patch { o, u, v, tri: false } => {
                let n = u.cross(*v);
                let t = (*o - p).dot(n) / d.dot(n);
                t * t / d.dot(n).abs()
            }
            _ => 0.0,
        };
        q / self.emitters.len() as f64
    }

    /// Mueller matrix, to the frame (x axis `rf`) of light leaving along `-d`,
    /// of scattering from incoming light direction `-d2`; returns new x axis.
    fn scatter(ph: &MiePhase, d: V3, rf: V3, d2: V3) -> (Mueller, V3) {
        let (din, dout) = (-d2, -d);
        let s = s_axis(din, dout);
        (Mueller::frame(dout, s, rf).mul(&ph.mueller(din.dot(dout))), s)
    }

    /// Stokes radiance arriving at `o` from direction `d`, x axis `rf`.
    fn radiance(&self, mut o: V3, mut d: V3, mut med: usize, mut rf: V3, g: &mut Rng) -> Stokes {
        let (sc, sp) = (self.sc, self.sp);
        let mut m = Mueller::ID;
        let mut out = [0.0; 4];
        let mut add = |m: &Mueller, s: Stokes| {
            let r = m.ap(s);
            (0..4).for_each(|i| out[i] += r[i]);
        };
        // Last vertex and its direction density, if nothing but free
        // flight has happened since.
        let mut last: Option<(V3, f64)> = None;
        // Has the path met a non-specular vertex; did it reach the first one
        // straight from the camera; has it met a glass body since the last?
        let (mut met, mut clear, mut bent) = (false, true, false);
        for depth in 0..160 {
            let hit = nearest(sc, o, d, false);
            let t_hit = hit.as_ref().map_or(f64::INFINITY, |h| h.1.t);
            // Volume scattering.
            let mut site: Option<(&MiePhase, V3)> = None;
            let mut layer = false;
            if let Some((ext, ph)) = &sp.phase[med] {
                let t = -(1.0 - g.f()).ln() / ext;
                if t < t_hit {
                    m = m.scale(ph.sigma_s / ph.sigma_t * (-sp.absorb[med] * t).exp());
                    site = Some((ph, o + d * t));
                }
            }
            if site.is_none() {
                let Some((i, h)) = hit else { break };
                m = m.scale((-sp.absorb[med] * h.t).exp());
                o = h.p;
                let ob = &sc.objects[i];
                match &ob.material {
                    Material::Absorber => break,
                    Material::Emitter(..) => {
                        if self.split && met && clear && bent {
                            break;
                        }
                        let w = last.map_or(1.0, |(p, q)| q / (q + self.aim_pdf(p, d, i)));
                        add(&m, [w * self.glow[i], 0., 0., 0.]);
                        break;
                    }
                    Material::Lambert(rho) => {
                        let n = if d.dot(h.n) < 0.0 { h.n } else { -h.n };
                        m = m.mul(&Mueller::depolarizer(rho.at(sp.nm)));
                        for l in 0..sc.lights.len() {
                            if let Some((dl, e)) = self.light(l, o + n * 1e-7, med, g) {
                                add(&m, [e * dl.dot(n).max(0.0) / PI, 0., 0., 0.]);
                            }
                        }
                        (clear, met, bent) = (clear && (met || !bent), true, false);
                        let at = o + n * 1e-7;
                        if !self.emitters.is_empty() {
                            if let Some((dl, i, q)) = self.aim(at, g) {
                                let c = dl.dot(n) / PI;
                                if c > 0.0 {
                                    if let Some((k, h)) = nearest(sc, at, dl, false) {
                                        if k == i {
                                            let ext = sp.absorb[med] + sp.phase[med].as_ref().map_or(0.0, |p| p.0);
                                            add(&m, [self.glow[i] * c / (q + c) * (-ext * h.t).exp(), 0., 0., 0.]);
                                        }
                                    }
                                }
                            }
                        }
                        let [x, y] = g.disk();
                        let a = n.perp();
                        d = (a * x + n.cross(a) * y + n * (1.0 - x * x - y * y).max(0.0).sqrt()).unit();
                        last = (!self.emitters.is_empty()).then(|| (at, d.dot(n) / PI));
                        rf = d.perp();
                    }
                    Material::Polarizer(ax) => {
                        last = None;
                        bent |= !ob.stacked;
                        let dl = -d;
                        let x = (*ax - dl * ax.dot(dl)).unit();
                        m = m.mul(&Mueller::frame(dl, x, rf)).mul(&Mueller::diag(1.0.into(), 0.0.into()));
                        rf = x;
                    }
                    Material::Screen(s) => {
                        last = None;
                        if s.clearance([o.x, o.y]) < 0.0 {
                            break;
                        }
                        if let Some((tau, ph)) = &sp.layers[i] {
                            if g.f() < 1.0 - (-tau / d.dot(h.n).abs()).exp() {
                                m = m.scale(ph.sigma_s / ph.sigma_t);
                                site = Some((ph, o));
                                layer = true;
                            }
                        }
                    }
                    Material::Interface(_) => {
                        last = None;
                        bent |= !ob.stacked;
                        let from_pos = d.dot(h.n) < 0.0;
                        let n = if from_pos { h.n } else { -h.n };
                        let (m1, m2) = if from_pos { (ob.pos, ob.neg) } else { (ob.neg, ob.pos) };
                        let f = if from_pos { &sp.films_rev[i] } else { &sp.films_fwd[i] };
                        let (n1, n2) = (sp.n[m1].re, sp.n[m2]);
                        let a = amplitudes(n1, n2, f, -d.dot(n), sp.nm);
                        let r = 0.5 * (a.rs.norm_sqr() + a.rp.norm_sqr());
                        let t = 0.5 * (a.ts.norm_sqr() + a.tp.norm_sqr());
                        // Matter in which light dies within the body.
                        let sink = n2.im > 1e-2 || matches!(ob.shape, Shape::Fibers(_));
                        let open = a.cos_t.is_some() && !sink;
                        let pr = if open { (r / (r + t)).clamp(0.05, 0.95) } else { 1.0 };
                        let s = s_axis(d, n);
                        m = m.mul(&Mueller::frame(-d, s, rf));
                        rf = s;
                        if g.f() < pr {
                            m = m.mul(&Mueller::diag(a.rs, a.rp)).scale(1.0 / pr);
                            d = reflect(d, n);
                        } else {
                            // Radiance scales with n^2 across a boundary.
                            m = m.mul(&Mueller::diag(a.ts, a.tp)).scale((n1 / n2.re).powi(2) / (1.0 - pr));
                            d = refract(d, n, n1 / n2.re, a.cos_t.unwrap());
                            med = m2;
                        }
                    }
                }
            }
            if let Some((ph, p)) = site {
                o = p;
                last = None;
                (clear, met, bent) = (clear && (met || !bent), true, false);
                // Point light -> thin particle layer is the wave integrator's.
                for l in 0..if layer || self.split { 0 } else { sc.lights.len() } {
                    if let Some((dl, e)) = self.light(l, o, med, g) {
                        let (q, _) = Self::scatter(ph, d, rf, dl);
                        add(&m.mul(&q), [e, 0., 0., 0.]);
                    }
                }
                let aimed = !layer && !self.emitters.is_empty();
                if aimed {
                    if let Some((dl, i, q)) = self.aim(o, g) {
                        if let Some((k, h)) = nearest(sc, o, dl, false) {
                            if k == i {
                                let ext = sp.absorb[med] + sp.phase[med].as_ref().map_or(0.0, |p| p.0);
                                let (f, _) = Self::scatter(ph, d, rf, dl);
                                add(&m.mul(&f), [self.glow[i] / (q + ph.pdf(d.dot(dl))) * (-ext * h.t).exp(), 0., 0., 0.]);
                            }
                        }
                    }
                }
                let mu = ph.sample(g.f());
                if aimed {
                    last = Some((o, ph.pdf(mu)));
                }
                let a = 2.0 * PI * g.f();
                let (x, st) = (d.perp(), (1.0 - mu * mu).max(0.0).sqrt());
                let d2 = (d * mu + x * (st * a.cos()) + d.cross(x) * (st * a.sin())).unit();
                let (q, s) = Self::scatter(ph, d, rf, d2);
                m = m.mul(&q).scale(1.0 / ph.pdf(mu));
                d = d2;
                rf = s;
            }
            if depth > 24 {
                let q = m.0[0][0].clamp(0.05, 0.98);
                if g.f() > q {
                    break;
                }
                m = m.scale(1.0 / q);
            }
        }
        out
    }
}

pub fn render(sc: &Scene, spp: usize, seed: u64) -> Image {
    render_part(sc, spp, seed, false)
}
/// `split`: leave out the paths that `light::render` covers.
pub fn render_part(sc: &Scene, spp: usize, seed: u64, split: bool) -> Image {
    const NL: usize = 175;
    let dl = (LMAX - LMIN) / NL as f64;
    let sps: Vec<Spectral> = (0..NL).map(|i| sc.at(LMIN + (i as f64 + 0.5) * dl)).collect();
    let pl: Vec<f64> = sc.lights.iter().map(|l| l.candela * l.spectrum.per_lumen()).collect();
    let li: Vec<Vec<f64>> =
        sps.iter().map(|s| sc.lights.iter().zip(&pl).map(|(l, p)| p * l.spectrum.at(s.nm)).collect()).collect();
    // cd/m^2 -> W/sr/mm^2/nm.
    let per: Vec<f64> = sc.objects.iter().map(|o| if let Material::Emitter(s, lum) = &o.material { lum * 1e-6 * s.per_lumen() } else { 0.0 }).collect();
    let glow: Vec<Vec<f64>> = sps
        .iter()
        .map(|s| sc.objects.iter().zip(&per).map(|(o, p)| if let Material::Emitter(e, _) = &o.material { p * e.at(s.nm) } else { 0.0 }).collect())
        .collect();
    let emitters: Vec<usize> = (0..sc.objects.len()).filter(|&i| per[i] > 0.0).collect();
    let s = &sc.sensor;
    let mut im = Image::new(s.nx, s.ny);
    let dz = sc.aim.back_z - s.z;
    const TILES: usize = 24;
    let mid = &sps[NL / 2];
    let pupils: Vec<Option<(P2, f64)>> =
        (0..TILES * TILES).into_par_iter().map(|t| exit_pupil(sc, mid, t % TILES, t / TILES, TILES)).collect();
    im.px.par_chunks_mut(s.nx).enumerate().for_each(|(j, row)| {
        let mut g = Rng::new(seed.wrapping_mul(0x1000003) ^ j as u64);
        for (i, px) in row.iter_mut().enumerate() {
            let off = g.f();
            for q in 0..spp {
                // Stratify wavelength over the samples of a pixel.
                let l = (((q as f64 + off) / spp as f64 * NL as f64) as usize).min(NL - 1);
                let sp = &sps[l];
                let o = v3(
                    s.center[0] + ((i as f64 + g.f()) / s.nx as f64 - 0.5) * s.width,
                    s.center[1] + ((j as f64 + g.f()) / s.ny as f64 - 0.5) * s.height,
                    s.z,
                );
                // Mixture of the full aim disc and the pilot's exit pupil.
                let ra = sc.aim.back_radius;
                let tile = pupils[(j * TILES / s.ny) * TILES + i * TILES / s.nx];
                let (u, pdf) = match tile {
                    None => (g.disk().map(|x| x * ra), 1.0 / (PI * ra * ra)),
                    Some((c, r)) => {
                        let u = if g.f() < 0.9 {
                            let d = g.disk();
                            [c[0] + r * d[0], c[1] + r * d[1]]
                        } else {
                            g.disk().map(|x| x * ra)
                        };
                        if u[0].hypot(u[1]) > ra {
                            continue;
                        }
                        let near = (u[0] - c[0]).hypot(u[1] - c[1]) <= r;
                        (u, 0.1 / (PI * ra * ra) + if near { 0.9 / (PI * r * r) } else { 0.0 })
                    }
                };
                let w = v3(u[0], u[1], sc.aim.back_z) - o;
                let r2 = w.dot(w);
                let d = w * (1.0 / r2.sqrt());
                let rf = detector_axis(-d);
                let mut st = Walk { sc, sp, li: &li[l], glow: &glow[l], emitters: &emitters, split }.radiance(o, d, sc.sensor_medium, rf, &mut g);
                let cos2 = dz * dz / r2;
                let k = LUX / pdf * cos2 / r2 * (LMAX - LMIN) / spp as f64;
                st.iter_mut().for_each(|v| *v *= k);
                add(px, st, &cmf(sp.nm));
            }
        }
    });
    im
}

/// Detector frame: projection of the lab x axis.
fn detector_axis(d: V3) -> V3 {
    let x = v3(1., 0., 0.);
    (x - d * x.dot(d)).unit()
}

/// Where on the aim disc do rays from this part of the detector pass every
/// diaphragm by refraction alone?  Guides sampling; carries no radiometry.
fn exit_pupil(sc: &Scene, sp: &Spectral, tx: usize, ty: usize, tiles: usize) -> Option<(P2, f64)> {
    if !sc.objects.iter().any(|o| matches!(&o.material, Material::Screen(s) if s.is_opaque_plate())) {
        return None;
    }
    let s = &sc.sensor;
    let mut g = Rng::new(0xA1 + (ty * tiles + tx) as u64);
    let mut ok = vec![];
    for _ in 0..6000 {
        let o = v3(
            s.center[0] + ((tx as f64 + g.f()) / tiles as f64 - 0.5) * s.width,
            s.center[1] + ((ty as f64 + g.f()) / tiles as f64 - 0.5) * s.height,
            s.z,
        );
        let u = g.disk().map(|x| x * sc.aim.back_radius);
        let mut p = o;
        let mut d = (v3(u[0], u[1], sc.aim.back_z) - o).unit();
        for _ in 0..64 {
            let Some((i, h)) = nearest(sc, p, d, false) else { break };
            p = h.p;
            let ob = &sc.objects[i];
            match &ob.material {
                Material::Interface(_) => {
                    let from_pos = d.dot(h.n) < 0.0;
                    let n = if from_pos { h.n } else { -h.n };
                    let (m1, m2) = if from_pos { (ob.pos, ob.neg) } else { (ob.neg, ob.pos) };
                    let (n1, n2) = (sp.n[m1].re, sp.n[m2]);
                    let Some(ct) = amplitudes(n1, n2, &[], -d.dot(n), sp.nm).cos_t else { break };
                    d = refract(d, n, n1 / n2.re, ct);
                }
                Material::Screen(s) => {
                    if s.clearance([p.x, p.y]) < 0.0 {
                        break;
                    }
                    if s.is_opaque_plate() {
                        ok.push(u);
                    }
                }
                _ => break,
            }
        }
    }
    if ok.len() < 20 {
        return None;
    }
    let n = ok.len() as f64;
    let c = [ok.iter().map(|p| p[0]).sum::<f64>() / n, ok.iter().map(|p| p[1]).sum::<f64>() / n];
    let r = ok.iter().map(|p| (p[0] - c[0]).hypot(p[1] - c[1])).fold(0.0, f64::max);
    Some((c, 1.1 * r))
}
