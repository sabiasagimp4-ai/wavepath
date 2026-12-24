//! Complex transmittance of thin bodies, applied to a field modulation that is
//! sampled on a lattice in the ray label xi.
use super::fft::*;
use super::map::*;
use crate::math::*;
use crate::scene::*;
use rayon::prelude::*;

/// Relative modulation of the undiffracted wavefront.
pub struct Field {
    pub nx: usize,
    pub ny: usize,
    pub lo: P2,
    pub d: P2,
    pub m: Vec<C32>,
    pub tmp: Vec<C32>,
}
pub struct Ctx<'a> {
    pub nodes: &'a Nodes,
    pub sp: &'a Spectral,
    /// Index of the crossing.
    pub c: usize,
    /// d(position)/d(xi) at this crossing and its inverse.
    pub a: M2,
    /// Index of the medium surrounding the body.
    pub host: f64,
}

/// Half width, in cells, of the low-pass kernel for features finer than a cell.
pub const EDGE: f64 = 3.0;
/// Lanczos kernel: flat over the band used, unit area to 1 %.
fn kernel(s: f64) -> f64 {
    let q = |x: f64| if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
    if s.abs() >= EDGE { 0.0 } else { q(s) * q(s / EDGE) }
}
static LINE_LUT: std::sync::LazyLock<Vec<f64>> =
    std::sync::LazyLock::new(|| (0..=1537).map(|i| kernel(i as f64 / 512.0)).collect());
fn line(s: f64) -> f64 {
    let t = s.abs() * 512.0;
    if t >= 1536.0 {
        return 0.0;
    }
    let i = t as usize;
    LINE_LUT[i] + (t - i as f64) * (LINE_LUT[i + 1] - LINE_LUT[i])
}
static EDGE_LUT: std::sync::LazyLock<Vec<f64>> = std::sync::LazyLock::new(|| {
    let k = kernel;
    let n = 6144;
    let h = 2.0 * EDGE / n as f64;
    let mut v = vec![0.0];
    for i in 0..n {
        let s = -EDGE + i as f64 * h;
        v.push(v[i] + h * (k(s) + 4.0 * k(s + 0.5 * h) + k(s + h)) / 6.0);
    }
    let t = v[n];
    v.iter_mut().for_each(|x| *x /= t);
    v
});
/// Opaque edge at signed distance s (cells, >0 open), low-passed to the
/// lattice band: flat response over the detector, and nothing folds back from
/// beyond it.  (Area coverage would dim diffraction spikes outwards and wrap
/// them round the detector.)
#[inline]
pub fn cover(s: f64) -> f64 {
    if s <= -EDGE {
        return 0.0;
    }
    if s >= EDGE {
        return 1.0;
    }
    let l = &*EDGE_LUT;
    let t = (s + EDGE) / (2.0 * EDGE) * (l.len() - 1) as f64;
    let i = (t as usize).min(l.len() - 2);
    l[i] + (t - i as f64) * (l[i + 1] - l[i])
}
fn cis(p: f64) -> C32 {
    let (s, c) = p.sin_cos();
    C32::new(c as f32, s as f32)
}

impl Field {
    pub fn ones(b: Bounds, d: P2, nx: usize, ny: usize) -> Field {
        let m = b.mid();
        let lo = [m[0] - 0.5 * nx as f64 * d[0], m[1] - 0.5 * ny as f64 * d[1]];
        Field { nx, ny, lo, d, m: vec![C32::new(1.0, 0.0); nx * ny], tmp: vec![] }
    }
    fn pos_rows(&mut self, cx: &Ctx, f: impl Fn(&mut C32, P2) + Sync) {
        let (nx, lo, d) = (self.nx, self.lo, self.d);
        self.m.par_chunks_mut(nx).enumerate().for_each(|(j, r)| {
            let row = cx.nodes.row(lo[1] + j as f64 * d[1]);
            for (i, m) in r.iter_mut().enumerate() {
                let s = row.stencil(lo[0] + i as f64 * d[0]);
                f(m, [row.get(&s, CH_P + 2 * cx.c), row.get(&s, CH_P + 2 * cx.c + 1)]);
            }
        });
    }
    /// Drop lattice rows and columns that a stop has made dark, keeping room
    /// for light to spread by `pad` label units.
    pub fn crop(&mut self, pad: f64) {
        let (nx, ny) = (self.nx, self.ny);
        let lit = |v: &C32| v.norm_sqr() > 1e-10;
        let y: Vec<usize> = (0..ny).filter(|j| self.m[j * nx..(j + 1) * nx].iter().any(lit)).collect();
        let x: Vec<usize> = (0..nx).filter(|i| (0..ny).step_by(8).any(|j| lit(&self.m[j * nx + i]))).collect();
        let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) = (x.first(), x.last(), y.first(), y.last()) else { return };
        let fit = |a: usize, b: usize, n: usize, d: f64| {
            let p = (pad / d).ceil() as usize + 8;
            let m = good_size(b - a + 1 + 2 * p);
            if m >= n { (0, n) } else { (((a + b) / 2).saturating_sub(m / 2).min(n - m), m) }
        };
        let ((ox, mx), (oy, my)) = (fit(x0, x1, nx, self.d[0]), fit(y0, y1, ny, self.d[1]));
        if std::env::var_os("WAVEPATH_TIMES").is_some() {
            eprintln!("    crop {nx}x{ny} -> {mx}x{my} (lit {x0}..{x1}, {y0}..{y1}, pad {:.0})", pad / self.d[0]);
        }
        if mx * my * 10 > nx * ny * 9 {
            return;
        }
        self.m = (oy..oy + my).flat_map(|j| &self.m[j * nx + ox..j * nx + ox + mx]).copied().collect();
        self.lo = [self.lo[0] + ox as f64 * self.d[0], self.lo[1] + oy as f64 * self.d[1]];
        (self.nx, self.ny) = (mx, my);
    }
    /// Carry the modulation from one crossing to the next.  In label space a
    /// modulation of frequency f shears by lambda Z f: this is Fresnel
    /// diffraction with the effective distance supplied by the rays.
    pub fn propagate(&mut self, z: M2, lambda: f64) {
        let (nx, ny, d) = (self.nx, self.ny, self.d);
        // Films a few um apart: the largest phase of the kernel is negligible.
        let f2 = 0.25 / (d[0] * d[0]) + 0.25 / (d[1] * d[1]);
        if PI * lambda * z.0.iter().flatten().map(|v| v * v).sum::<f64>().sqrt() * f2 < 0.2 {
            return;
        }
        fft2_swap(&mut self.m, &mut self.tmp, nx, false);
        let q = z.sym().0;
        let s = 1.0 / (nx * ny) as f32;
        self.m.par_chunks_mut(ny).enumerate().for_each(|(i, col)| {
            let fx = freq(i, nx) / (nx as f64 * d[0]);
            for (j, v) in col.iter_mut().enumerate() {
                let fy = freq(j, ny) / (ny as f64 * d[1]);
                let p = q[0][0] * fx * fx + 2.0 * q[0][1] * fx * fy + q[1][1] * fy * fy;
                *v *= cis(-PI * lambda * p) * s;
            }
        });
        fft2_swap(&mut self.m, &mut self.tmp, ny, true);
    }

    pub fn apply(&mut self, scr: &Screen, cx: &Ctx) {
        let sp = cx.sp;
        let lam = sp.lambda();
        let cell = (cx.a.det().abs() * self.d[0] * self.d[1]).sqrt();
        // Largest optical direction change representable on the lattice; light
        // bent further than this leaves the simulated field of view.
        let bend = 0.5 * lam / cell;
        match scr {
            Screen::Empty => {}
            Screen::Polygon { .. } | Screen::Pupil { .. } | Screen::Slits(_) => {
                self.pos_rows(cx, |m, p| *m *= cover(scr.clearance(p) / cell) as f32)
            }
            Screen::Lids { upper, lower, meniscus, liquid } => {
                let dn = sp.n[*liquid].re - cx.host;
                let r = *meniscus;
                self.pos_rows(cx, |m, p| {
                    for s in Screen::lid_heights(upper, lower, p) {
                        *m *= cover(s / cell) as f32;
                        // Concave meniscus: circular profile tangent to the
                        // tear film at distance r from the margin.
                        if s > 0.0 && s < r {
                            let q = r - s;
                            let w = (r * r - q * q).sqrt();
                            if dn * q / w > bend {
                                *m = C32::default();
                            } else {
                                *m *= cis(sp.k * dn * (r - w));
                            }
                        }
                    }
                });
            }
            Screen::Ripple { rms, corr, liquid, seed } => {
                let dn = sp.n[*liquid].re - cx.host;
                let mut g = Rng::new(*seed);
                const NM: usize = 160;
                let modes: Vec<[f64; 4]> = (0..NM)
                    .map(|_| [g.normal() / corr, g.normal() / corr, 2.0 * PI * g.f(), rms * (2.0 / NM as f64).sqrt()])
                    .collect();
                // The film varies slowly: tabulate, then interpolate.
                let n = 257;
                let b = self.extent(cx).grow(1.02, 0.0);
                let h = [b.size()[0] / (n - 1) as f64, b.size()[1] / (n - 1) as f64];
                let tab: Vec<f64> = (0..n * n)
                    .into_par_iter()
                    .map(|i| {
                        let (x, y) = (b.lo[0] + (i % n) as f64 * h[0], b.lo[1] + (i / n) as f64 * h[1]);
                        modes.iter().map(|m| m[3] * (m[0] * x + m[1] * y + m[2]).cos()).sum()
                    })
                    .collect();
                let nd = Nodes { g: n, lo: b.lo, h, nch: 1, v: tab, real: vec![] };
                self.pos_rows(cx, |m, p| *m *= cis(sp.k * dn * nd.sample(p)));
            }
            Screen::RadialCells { rows, wall, depth, jitter, membrane, host, r0, seed } => {
                let step = 2.0 * PI / *rows as f64;
                let mut g = Rng::new(*seed);
                let off: Vec<f64> = (0..*rows).map(|_| jitter * g.normal().clamp(-2.0, 2.0) * step).collect();
                // Light diffracts around a wall much thinner than
                // sqrt(lambda * depth) while passing it, so what counts is the
                // index averaged over that width, not a phase screen per wall.
                // Deep structures must be given as several slices.
                let ph = sp.k * (sp.n[*membrane].re - sp.n[*host].re) * depth * wall / cell;
                self.pos_rows(cx, |m, p| {
                    let r = p[0].hypot(p[1]);
                    if r < *r0 {
                        return;
                    }
                    let a = p[1].atan2(p[0]).rem_euclid(2.0 * PI);
                    let i = (a / step).round() as i64;
                    let mut c = 0.0;
                    let near = ((EDGE * cell / (r * step)) as i64 + 1).min(6);
                    for q in i - near..=i + near {
                        let w = q.rem_euclid(*rows as i64) as usize;
                        let s = r * (a - (q as f64 * step + off[w])) / cell;
                        c += line(s);
                    }
                    *m *= cis(ph * c);
                });
            }
            Screen::Hair { segs, fiber } => self.hair(segs, sp.n[*fiber], cx, cell, bend),
            Screen::Spheres { per_mm2, host, index, radius_nm, seed } => {
                let nh = sp.n[*host].re;
                let mie = crate::physics::mie::Mie::new(2.0 * PI * radius_nm * nh / sp.nm, sp.n[*index] / nh);
                self.spheres(&mie, *per_mm2, nh, *seed, cx);
            }
        }
    }
    /// Bounding box of the lattice in real space at this crossing.
    fn extent(&self, cx: &Ctx) -> Bounds {
        let g = cx.nodes;
        Bounds::of((0..g.g * g.g).map(|i| [g.v[i * g.nch + CH_P + 2 * cx.c], g.v[i * g.nch + CH_P + 2 * cx.c + 1]]))
    }
    /// Approximate lattice coordinates of a real-space point, refined twice.
    fn locate(&self, cx: &Ctx, ai: M2, p: P2) -> P2 {
        let mut q = [self.lo[0] + 0.5 * self.nx as f64 * self.d[0], self.lo[1] + 0.5 * self.ny as f64 * self.d[1]];
        for _ in 0..3 {
            let x = cx.nodes.pos(q, cx.c);
            let e = ai.ap([p[0] - x[0], p[1] - x[1]]);
            q = [q[0] + e[0], q[1] + e[1]];
        }
        [(q[0] - self.lo[0]) / self.d[0], (q[1] - self.lo[1]) / self.d[1]]
    }

    fn hair(&mut self, segs: &[(V3, V3, f64)], n: C64, cx: &Ctx, cell: f64, bend: f64) {
        let ai = cx.a.inv();
        let k = cx.sp.k;
        let dn = n.re - cx.host;
        // Bin capsules by lattice row.
        let boxes: Vec<_> = segs
            .iter()
            .map(|s| {
                let a = self.locate(cx, ai, [s.0.x, s.0.y]);
                let b = self.locate(cx, ai, [s.1.x, s.1.y]);
                let pad = s.2 / cell * 1.5 + 6.0;
                (a[1].min(b[1]) - pad, a[1].max(b[1]) + pad, a[0].min(b[0]) - pad, a[0].max(b[0]) + pad)
            })
            .collect();
        let (nx, lo, d) = (self.nx, self.lo, self.d);
        self.m.par_chunks_mut(nx).enumerate().for_each(|(j, r)| {
            let y = j as f64;
            let mut row = None;
            // Nearest axis wins where segments of one hair overlap.
            let mut done: Vec<(usize, f64, f64, f64, bool)> = vec![];
            for (s, b) in segs.iter().zip(&boxes) {
                if y < b.0 || y > b.1 || b.3 < 0.0 || b.2 > nx as f64 {
                    continue;
                }
                let row = row.get_or_insert_with(|| cx.nodes.row(lo[1] + y * d[1]));
                let v = s.1 - s.0;
                let l2 = v.x * v.x + v.y * v.y;
                let sing = (l2 / v.dot(v)).sqrt().max(1e-3);
                for i in b.2.max(0.0) as usize..(b.3 as usize + 1).min(nx) {
                    let st = row.stencil(lo[0] + i as f64 * d[0]);
                    let p = [row.get(&st, CH_P + 2 * cx.c), row.get(&st, CH_P + 2 * cx.c + 1)];
                    let (px, py) = (p[0] - s.0.x, p[1] - s.0.y);
                    let t = (px * v.x + py * v.y) / l2.max(1e-30);
                    let tc = t.clamp(0.0, 1.0);
                    let rho = (px - tc * v.x).hypot(py - tc * v.y);
                    if rho < s.2 + EDGE * cell {
                        done.push((i, rho, s.2, sing, t == tc));
                    }
                }
            }
            done.sort_by(|a, b| a.0.cmp(&b.0).then((a.1 - a.2).total_cmp(&(b.1 - b.2))));
            done.dedup_by_key(|q| q.0);
            for (i, rho, a, sing, side) in done {
                let shade = cover((a - rho) / cell);
                let mut thru = C32::default();
                if side && rho < a {
                    let w = (a * a - rho * rho).sqrt();
                    // Refraction angle of the cylinder at this height.
                    if 2.0 * dn * rho / (w * sing) < bend {
                        let l = 2.0 * w / sing;
                        thru = cis(k * dn * l) * (-k * n.im * l).exp() as f32;
                    }
                }
                r[i] *= thru * shade as f32 + (1.0 - shade) as f32;
            }
        });
    }

    /// Coherent single scattering by identical spheres at random positions:
    /// each adds its Mie wave, so extinction appears by interference with the
    /// incident field (optical theorem) and is not put in by hand.
    fn spheres(&mut self, mie: &crate::physics::mie::Mie, per_mm2: f64, nh: f64, seed: u64, cx: &Ctx) {
        let ai = cx.a.inv();
        // The random cloud lives in real space, independent of wavelength.
        let side = 16.0;
        let count = (per_mm2 * side * side).round() as usize;
        let mut g = Rng::new(seed);
        let (nx, ny) = (self.nx, self.ny);
        let mut comb = vec![C32::default(); nx * ny];
        let w3 = |f: f64| {
            let g = 1.0 - f;
            [g * g * g / 6.0, (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0, (4.0 - 6.0 * g * g + 3.0 * g * g * g) / 6.0, f * f * f / 6.0]
        };
        let e = self.extent(cx);
        let cloud: Vec<P2> = (0..count).map(|_| [(g.f() - 0.5) * side, (g.f() - 0.5) * side]).collect();
        let at: Vec<P2> = cloud
            .par_iter()
            .filter(|p| p[0] > e.lo[0] && p[0] < e.hi[0] && p[1] > e.lo[1] && p[1] < e.hi[1])
            .map(|&p| self.locate(cx, ai, p))
            .filter(|q| q[0] >= 1.0 && q[1] >= 1.0 && q[0] + 2.0 < nx as f64 && q[1] + 2.0 < ny as f64)
            .filter(|q| self.m[q[1] as usize * nx + q[0] as usize].norm_sqr() > 1e-12)
            .collect();
        for q in at {
            let (i, j) = (q[0].floor(), q[1].floor());
            let (wx, wy) = (w3(q[0] - i), w3(q[1] - j));
            let (i, j) = (i as usize - 1, j as usize - 1);
            // Incident amplitude at the particle.
            let mut a = C32::default();
            for y in 0..4 {
                for x in 0..4 {
                    a += self.m[(j + y) * nx + i + x] * (wx[x] * wy[y]) as f32;
                }
            }
            for y in 0..4 {
                for x in 0..4 {
                    comb[(j + y) * nx + i + x] += a * (wx[x] * wy[y]) as f32;
                }
            }
        }
        let area = cx.a.det().abs() * self.d[0] * self.d[1];
        let k = cx.sp.k * nh;
        let lam = cx.sp.lambda();
        let mut t = fft2_t(comb, nx, false);
        const NT: usize = 4096;
        let lut: Vec<C64> = (0..=NT)
            .map(|i| {
                let c = (1.0 - (i as f64 / NT as f64 * 0.95).powi(2)).sqrt();
                let (a, b) = mie.s(c);
                -(a + b) * 0.5 / c.sqrt() * (2.0 * PI / (k * k * area)) / (nx * ny) as f64
            })
            .collect();
        let b = cx.a.inv().t();
        let sinc4 = |u: f64| if u == 0.0 { 1.0 } else { ((PI * u).sin() / (PI * u)).powi(4) };
        let (d, sc) = (self.d, NT as f64 / 0.95);
        let wy: Vec<f64> = (0..ny).map(|j| 1.0 / sinc4(freq(j, ny) / ny as f64)).collect();
        t.par_chunks_mut(ny).enumerate().for_each(|(i, col)| {
            let ux = freq(i, nx) / nx as f64;
            let wx = 1.0 / sinc4(ux);
            for (j, v) in col.iter_mut().enumerate() {
                let uy = freq(j, ny) / ny as f64;
                let f = b.ap([ux / d[0], uy / d[1]]);
                let s = lam * f[0].hypot(f[1]) / nh * sc;
                let q = s as usize;
                if q >= NT {
                    *v = C32::default();
                    continue;
                }
                let w = s - q as f64;
                let h = (lut[q] * (1.0 - w) + lut[q + 1] * w) * (wx * wy[j]);
                *v *= C32::new(h.re as f32, h.im as f32);
            }
        });
        let t = fft2_t(t, ny, true);
        self.m.par_iter_mut().zip(&t).for_each(|(a, b)| *a += b);
    }
}
impl Nodes {
    pub fn pos(&self, xi: P2, c: usize) -> P2 {
        [self.channel(xi, CH_P + 2 * c), self.channel(xi, CH_P + 2 * c + 1)]
    }
    /// Channel 0 at a point, for scalar tables.
    pub fn sample(&self, p: P2) -> f64 {
        self.channel(p, 0)
    }
    fn channel(&self, p: P2, ch: usize) -> f64 {
        let (i, wx) = Self::weights((p[0] - self.lo[0]) / self.h[0], self.g);
        let (j, wy) = Self::weights((p[1] - self.lo[1]) / self.h[1], self.g);
        let mut s = 0.0;
        for b in 0..4 {
            for a in 0..4 {
                s += wx[a] * wy[b] * self.v[((j + b) * self.g + i + a) * self.nch + ch];
            }
        }
        s
    }
}
