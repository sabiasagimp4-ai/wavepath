//! Turns path families into light on the detector.
//!
//! For each wavelength, source point and family the amplitude is summed over
//! the wavefront; intensities are added over wavelength, source points and
//! input polarisation (which are mutually incoherent), and over families whose
//! path difference exceeds the coherence length.
use super::fft::*;
use super::map::*;
use super::screens::*;
use crate::film::*;
use crate::math::*;
use crate::physics::polarization::stokes_of;
use crate::scene::*;
use crate::spectrum::*;
use crate::transport::carrier::Event;
use crate::transport::families::*;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Options {
    /// Wavelength samples (stratified, jittered).
    pub lambdas: usize,
    /// Detector samples per pixel and axis.
    pub oversample: usize,
    /// Rays used to discover path families.
    pub discover: usize,
    /// Families below this fraction of the entering power are dropped.
    pub floor: f64,
    /// Largest lattice (per axis) before falling back to the ray limit.
    pub max_n: usize,
    /// Rays per wavelength for families in the ray limit.
    pub splat: usize,
    /// Never use waves: every family in the ray limit.
    pub geometric: bool,
    /// Coarse ray lattice per axis.
    pub nodes: usize,
    pub seed: u64,
    pub verbose: bool,
    /// Only families with this number of reflections.
    pub only: Option<usize>,
}
impl Default for Options {
    fn default() -> Self {
        Options {
            lambdas: 48, oversample: 2, discover: 4_000_000, floor: 1e-9, max_n: 32768, splat: 200_000,
            geometric: false, nodes: 49, seed: 1, verbose: false, only: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Wave,
    Ray,
}
/// What happened to one family at one wavelength.
#[derive(Clone, Debug)]
pub struct Report {
    pub method: Method,
    pub why: &'static str,
    /// Lattice size.
    pub n: [usize; 2],
    /// Width of the finest diffraction feature on the detector, mm.
    pub fringe: f64,
    /// Fraction of light on the launch disc that reaches the detector.
    pub flux: f64,
}

/// Field of one family on the detector lattice, or splatted irradiance.
pub struct Patch {
    /// First lattice index and size.
    pub i0: [i64; 2],
    pub n: [usize; 2],
    /// Stokes irradiance per lattice point (unit source intensity).
    pub s: Vec<[f32; 4]>,
}

/// The lattice: detector coordinate = lo + (i + jitter) * step.
#[derive(Clone, Copy, Debug)]
pub struct Lattice {
    pub lo: P2,
    pub step: P2,
    pub jitter: P2,
}
impl Lattice {
    pub fn new(s: &Sensor, os: usize, jitter: P2) -> Lattice {
        Lattice {
            lo: [s.center[0] - 0.5 * s.width, s.center[1] - 0.5 * s.height],
            step: [s.width / (s.nx * os) as f64, s.height / (s.ny * os) as f64],
            jitter,
        }
    }
}

/// Coherent evaluation of a family. Err(reason) if the ray limit should be used.
/// `wide`: resolve the diffracted tail over the whole detector.
pub fn coherent(tr: &Tracer, seeds: &[P2], lat: &Lattice, wide: bool, o: &Options) -> Result<(Patch, Report), &'static str> {
    let sc = tr.sc;
    let lam = tr.sp.lambda();
    let (sv, _) = survivors(tr, seeds, 2500, false);
    if sv.len() < 40 {
        return Err("no aperture");
    }
    let nc = tr.cross.len();
    let active: Vec<usize> = (0..nc).filter(|&c| !matches!(tr.screen(c), Screen::Empty)).collect();
    // Bodies other than plates with holes modulate the wavefront in depth.
    let chain = active.len() > 1 && active.iter().any(|&c| !tr.screen(c).is_opaque_plate());
    let last = nc.checked_sub(1);

    // --- kernel curvature from the last crossing ---------------------------
    let cen = |f: &dyn Fn(&Member) -> P2| Bounds::of(sv.iter().map(f)).mid();
    let mid = cen(&|m| m.u);
    let chief = sv.iter().min_by(|a, b| {
        let d = |m: &Member| (m.u[0] - mid[0]).hypot(m.u[1] - mid[1]);
        d(a).total_cmp(&d(b))
    });
    let chief = chief.unwrap().u;
    let (_, b, dd) = tr.wavelet(chief, last).ok_or("chief ray lost")?;
    if b.det().abs() < 1e-12 {
        return Err("aperture imaged on detector");
    }
    let gam = dd.mul(b.inv()).sym();

    // --- detector window ----------------------------------------------------
    let xb = Bounds::of(sv.iter().map(|m| m.xg()));
    let xc = xb.mid();
    let stop: Vec<P2> = sv.iter().map(|m| last.map_or(m.u, |l| m.at[l])).collect();
    let (_, _, a) = affine(&stop, &sv.iter().map(|m| m.xg()).collect::<Vec<_>>());
    let bs = b.det().abs().sqrt();
    let dstop = Bounds::of(stop.iter().copied()).size();
    let fringe = (lam * a.det().abs().sqrt() * bs).sqrt().max(lam * bs / dstop[0].max(dstop[1]));
    if !wide && fringe < 0.4 * lat.step[0].max(lat.step[1]) {
        return Err("fringes below pixel");
    }
    let s = &sc.sensor;
    let sb = Bounds { lo: lat.lo, hi: [lat.lo[0] + s.width, lat.lo[1] + s.height] };
    // The lattice cell at the last crossing is |B| lambda / period.
    let feature = active.iter().map(|&c| tr.screen(c).feature()).fold(f64::INFINITY, f64::min);
    let min_period = 16.0 * bs * lam / feature;
    let mut np = [0usize; 2];
    let mut i0 = [0i64; 2];
    for q in 0..2 {
        let half = 0.5 * xb.size()[q] + 8.0 * fringe;
        let period = if wide {
            let far = (sb.hi[q] - xc[q]).max(xc[q] - sb.lo[q]);
            (2.5 * far).max(2.5 * half)
        } else {
            2.5 * half
        }
        .max(min_period);
        np[q] = good_size((period / lat.step[q]).ceil().max(16.0) as usize);
        i0[q] = ((xc[q] - lat.lo[q]) / lat.step[q]).round() as i64 - np[q] as i64 / 2;
    }
    let dxi = [lam / (np[0] as f64 * lat.step[0]), lam / (np[1] as f64 * lat.step[1])];

    // --- wavefront on a xi lattice ------------------------------------------
    let xi = |m: &Member| {
        let (d, x) = (m.dir(tr.n_det), m.xg());
        let c = gam.ap([xc[0] - x[0], xc[1] - x[1]]);
        [d[0] + c[0], d[1] + c[1]]
    };
    let mut bx = Bounds::of(sv.iter().map(xi)).grow(1.0 + 4.0 / (sv.len() as f64).sqrt(), 0.0);
    let mut n = [0, 0];
    if chain {
        // Leave room for everything that earlier bodies can diffract into the
        // last plane at angles the detector window still sees.
        let l = last.unwrap();
        let reach = active
            .iter()
            .filter(|&&c| c != l)
            .filter_map(|&c| tr.wavelet(chief, Some(c)).map(|w| w.0[l - c - 1].det().abs().sqrt()))
            .fold(0.0, f64::max);
        let angle = 0.5 * (np[0] as f64 * lat.step[0]).max(np[1] as f64 * lat.step[1]) / bs;
        let (_, _, dxi_dp) = affine(&stop, &sv.iter().map(xi).collect::<Vec<_>>());
        bx = bx.grow(1.05, reach * angle * dxi_dp.det().abs().sqrt());
    }
    for q in 0..2 {
        n[q] = (bx.size()[q] / dxi[q]).ceil() as usize + 2;
        if chain {
            n[q] = good_size(n[q]);
        }
    }
    if n[0].max(n[1]) > if chain { o.max_n.min(12288) } else { o.max_n } {
        return Err("lattice too fine");
    }
    let mut fl = Field { nx: n[0], ny: n[1], lo: [0.0; 2], d: dxi, m: vec![] };
    let m = bx.mid();
    fl.lo = [m[0] - 0.5 * (n[0] - 1) as f64 * dxi[0], m[1] - 0.5 * (n[1] - 1) as f64 * dxi[1]];
    let box_n = Bounds { lo: fl.lo, hi: [fl.lo[0] + (n[0] - 1) as f64 * dxi[0], fl.lo[1] + (n[1] - 1) as f64 * dxi[1]] };
    let nd = Nodes::build(tr, &sv, gam, xc, box_n.grow(1.0 + 1e-9, 0.0), o.nodes);
    if nd.filled > nd.g * nd.g / 2 {
        return Err("wavefront folded");
    }

    // --- diffracting bodies in depth ------------------------------------------
    if chain {
        fl.m = vec![C32::new(1.0, 0.0); n[0] * n[1]];
        let mut prev: Option<usize> = None;
        for &c in &active {
            if let Some(p) = prev {
                let (later, _, _) = tr.wavelet(chief, Some(p)).ok_or("chief ray lost")?;
                let z = nd.dpos(c).inv().mul(later[c - p - 1]).mul(nd.dpos(p).inv().t());
                fl.propagate(z, lam);
            }
            let ob = &sc.objects[tr.cross[c].1];
            let cx = Ctx { nodes: &nd, sp: tr.sp, c, a: nd.dpos(c), host: tr.sp.n[ob.neg].re };
            fl.apply(tr.screen(c), &cx);
            prev = Some(c);
        }
        // Wavelets start from the last crossing whether or not it is active.
        if let (Some(p), Some(l)) = (prev, last) {
            if p != l {
                let (later, _, _) = tr.wavelet(chief, Some(p)).ok_or("chief ray lost")?;
                let z = nd.dpos(l).inv().mul(later[l - p - 1]).mul(nd.dpos(p).inv().t());
                fl.propagate(z, lam);
            }
        }
    }

    // --- fold onto the detector lattice and transform -------------------------
    let plates: Vec<(usize, f64)> = if chain {
        vec![]
    } else {
        active.iter().map(|&c| (c, 1.0 / (nd.dpos(c).det().abs() * dxi[0] * dxi[1]).sqrt())).collect()
    };
    let rim_cell = nd.rim_slope() * (dxi[0] * dxi[1]).sqrt();
    let ref_psi = nd.sample(m);
    let k = tr.sp.k;
    // x_j = xc + y0 + j*step
    let y0 = [0, 1].map(|q| lat.lo[q] + (i0[q] as f64 + lat.jitter[q]) * lat.step[q] - xc[q]);
    let scale = dxi[0] * dxi[1] / lam;
    let (w, h) = (np[0], np[1]);
    let mut out = vec![C32::default(); 4 * w * h];
    let fluxes: Vec<f64> = out
        .par_chunks_mut(4 * w)
        .enumerate()
        .map(|(r, line)| {
            let mut e = 0.0;
            for j in (r..n[1]).step_by(h) {
                let ey = fl.lo[1] + j as f64 * dxi[1];
                let row = nd.row(ey);
                for i in 0..n[0] {
                    let ex = fl.lo[0] + i as f64 * dxi[0];
                    let st = row.stencil(ex);
                    let mut a = cover((1.0 - row.get(&st, 1)) / rim_cell);
                    if a == 0.0 {
                        continue;
                    }
                    for &(c, ic) in &plates {
                        let p = [row.get(&st, CH_P + 2 * c), row.get(&st, CH_P + 2 * c + 1)];
                        a *= cover(tr.screen(c).clearance(p) * ic);
                    }
                    if a == 0.0 {
                        continue;
                    }
                    // A partly covered cell transmits power a, not a^2.
                    let e_edge = 1.0 / a;
                    let mut g = C64::from(a * scale);
                    if chain {
                        let v = fl.m[j * n[0] + i];
                        g *= C64::new(v.re as f64, v.im as f64);
                    }
                    if g.norm_sqr() == 0.0 {
                        continue;
                    }
                    let ph = k * (row.get(&st, 0) - ref_psi + ex * y0[0] + ey * y0[1]);
                    let (s, c) = ph.sin_cos();
                    g *= C64::new(c, s);
                    let q = &mut line[4 * (i % w)..4 * (i % w) + 4];
                    for z in 0..4 {
                        let v = g * C64::new(row.get(&st, CH_J + 2 * z), row.get(&st, CH_J + 2 * z + 1));
                        e += v.norm_sqr() * e_edge;
                        q[z] += C32::new(v.re as f32, v.im as f32);
                    }
                }
            }
            e
        })
        .collect();
    // Parseval: 1/2 (two input states) * sum |g|^2 / (scale^2) * dxi^2.
    let flux = 0.5 * fluxes.iter().sum::<f64>() / scale / scale * dxi[0] * dxi[1];
    let comp: Vec<Vec<C32>> = (0..4)
        .into_par_iter()
        .map(|z| {
            let c: Vec<C32> = out.iter().skip(z).step_by(4).copied().collect();
            let t = fft2_t(c, w, true);
            transpose(&t, h)
        })
        .collect();
    drop(out);
    let st = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let c = |z: usize| C64::new(comp[z][i].re as f64, comp[z][i].im as f64);
            let (a, b) = (stokes_of(c(0), c(1)), stokes_of(c(2), c(3)));
            std::array::from_fn(|q| (0.5 * (a[q] + b[q])) as f32)
        })
        .collect();
    Ok((
        Patch { i0, n: np, s: st },
        Report { method: Method::Wave, why: if chain { "chain" } else { "single" }, n, fringe, flux },
    ))
}

/// Ray limit of the same family: members carry their power where they land.
pub fn incoherent(tr: &Tracer, seeds: &[P2], n: usize, seed: u64, im: &mut [[f64; 4]]) -> Report {
    let s = &tr.sc.sensor;
    let mut rep = Report { method: Method::Ray, why: "", n: [0, 0], fringe: 0.0, flux: 0.0 };
    let (sv, b) = survivors(tr, seeds, 2500, false);
    if sv.is_empty() {
        return rep;
    }
    let area = b.size()[0] * b.size()[1];
    let w = area / n as f64;
    let parts: Vec<Vec<(usize, [f64; 4])>> = (0..64u64)
        .into_par_iter()
        .map(|c| {
            let mut g = Rng::new(seed ^ (c << 32));
            let mut v = vec![];
            for _ in 0..n / 64 {
                let u = [b.lo[0] + g.f() * b.size()[0], b.lo[1] + g.f() * b.size()[1]];
                let Some(m) = tr.trace(u) else { continue };
                if !tr.open(&m, true) {
                    continue;
                }
                let j = m.jones();
                let (p, q) = (stokes_of(j[0][0], j[1][0]), stokes_of(j[0][1], j[1][1]));
                let st = std::array::from_fn(|i| 0.5 * (p[i] + q[i]) * m.flux * w);
                let x = m.xg();
                let i = ((x[0] - s.center[0]) / s.width + 0.5) * s.nx as f64;
                let k = ((x[1] - s.center[1]) / s.height + 0.5) * s.ny as f64;
                let px = if i >= 0.0 && k >= 0.0 && i < s.nx as f64 && k < s.ny as f64 {
                    k as usize * s.nx + i as usize
                } else {
                    usize::MAX
                };
                v.push((px, st));
            }
            v
        })
        .collect();
    let ia = (s.nx * s.ny) as f64 / (s.width * s.height);
    for (px, st) in parts.into_iter().flatten() {
        rep.flux += st[0];
        if px != usize::MAX {
            for q in 0..4 {
                im[px][q] += st[q] * ia;
            }
        }
    }
    rep
}

fn source_point(l: &Light, g: &mut Rng) -> V3 {
    let p = v3(l.position[0], l.position[1], l.position[2]);
    if l.radius > 0.0 {
        let [x, y] = g.disk();
        let z = -p.unit();
        let a = z.perp();
        return p + (a * x + z.cross(a) * y) * l.radius;
    }
    p
}

/// Forward image of all point lights through specular and diffracting matter.
pub fn render(sc: &Scene, o: &Options) -> Image {
    let s = &sc.sensor;
    let mut im = Image::new(s.nx, s.ny);
    let mut g = Rng::new(o.seed);
    let dl = (LMAX - LMIN) / o.lambdas as f64;
    let os = o.oversample;
    for l in &sc.lights {
        let src = v3(l.position[0], l.position[1], l.position[2]);
        let mut fam = discover(sc, src, 550.0, o.discover, o.floor);
        if let Some(r) = o.only {
            fam.retain(|f| f.reflections() == r);
        }
        if fam.is_empty() {
            eprintln!("no light path reaches the detector");
            continue;
        }
        let top = fam[0].power;
        if o.verbose {
            eprintln!("{} path families discovered from {} random walks", fam.len(), o.discover);
        }
        let norm = l.candela * l.spectrum.per_lumen() * dl;
        for (fi, f) in fam.iter().enumerate() {
            // Weak families need fewer wavelengths for the same absolute noise.
            let wide = f.power > 1e-2 * top;
            let t0 = std::time::Instant::now();
            let stride = if wide { 1 } else { (o.lambdas / 48).max(1) };
            let mut first: Option<Report> = None;
            for li in (0..o.lambdas).step_by(stride) {
                let nm = LMIN + (li as f64 + stride as f64 * g.f()) * dl;
                if nm >= LMAX {
                    continue;
                }
                let sp = sc.at(nm);
                let tr = Tracer::new(sc, &sp, source_point(l, &mut g), &f.seq);
                let c = cmf(nm).map(|v| v * norm * l.spectrum.at(nm) * stride as f64 * LUX);
                let lat = Lattice::new(s, os, [g.f(), g.f()]);
                let res = if o.geometric { Err("requested") } else { coherent(&tr, &f.seeds, &lat, wide, o) };
                let rep = match res {
                    Ok((p, rep)) => {
                        let q = 1.0 / (os * os) as f64;
                        im.px.par_chunks_mut(s.nx).enumerate().for_each(|(j, row)| {
                            for a in 0..os {
                                let y = (j * os + a) as i64 - p.i0[1];
                                if y < 0 || y >= p.n[1] as i64 {
                                    continue;
                                }
                                for i in 0..s.nx * os {
                                    let x = i as i64 - p.i0[0];
                                    if x >= 0 && x < p.n[0] as i64 {
                                        let v = p.s[y as usize * p.n[0] + x as usize];
                                        add(&mut row[i / os], v.map(|v| v as f64 * q), &c);
                                    }
                                }
                            }
                        });
                        rep
                    }
                    Err(why) => {
                        let mut tmp = vec![[0.0; 4]; s.nx * s.ny];
                        let mut r = incoherent(&tr, &f.seeds, o.splat, g.next(), &mut tmp);
                        r.why = why;
                        for (a, b) in im.px.iter_mut().zip(&tmp) {
                            add(a, *b, &c);
                        }
                        r
                    }
                };
                if first.is_none() && nm > 540.0 {
                    first = Some(rep);
                }
            }
            if let (true, Some(r)) = (o.verbose, first) {
                eprintln!(
                    "{fi:3} {:24} power {:.2e}  {:?} ({}) lattice {}x{} fringe {:.1} um  {:.1}s",
                    f.label(sc), f.power, r.method, r.why, r.n[0], r.n[1], r.fringe * 1e3, t0.elapsed().as_secs_f64()
                );
            }
        }
    }
    im
}

/// Number of crossings of the diaphragm etc. in a sequence.
pub fn crossings(seq: &[Event]) -> usize {
    seq.iter().filter(|e| matches!(e, Event::Cross(_))).count()
}
