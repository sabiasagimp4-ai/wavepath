//! Sampling one path family as a wavefront.
//!
//! Theory (docs/THEORY.md): behind the last diffracting body p the field is
//!   U(x) = 1/(i lambda) Int a(p) |det B|^-1/2 exp(i k V(p,x)) d2p ,
//! V being Hamilton's point characteristic of the remaining optics.  Around
//! the actual ray through p, which lands on x_g with optical direction d,
//!   V = OPL + d.(x-x_g) + 1/2 (x-x_g)^T G (x-x_g) + O(3),  G = D B^-1,
//! where B, D are the ray differentials of the optics behind p.  With
//! xi = d - G x_g the integral becomes a Fourier integral over xi whose
//! integrand is known from ordinary ray tracing.  Aberrations are exact: at
//! every x the stationary point is the true ray.
use crate::math::*;
use crate::scene::*;
use crate::transport::carrier::*;
use crate::transport::families::*;
use rayon::prelude::*;

/// One traced member of a family.
#[derive(Clone, Debug)]
pub struct Member {
    pub u: P2,
    pub end: Carrier,
    /// Position at each screen crossing.
    pub at: Vec<P2>,
    pub flux: f64,
}
impl Member {
    pub fn xg(&self) -> P2 {
        [self.end.p.x, self.end.p.y]
    }
    pub fn dir(&self, n: f64) -> P2 {
        [self.end.d.x * n, self.end.d.y * n]
    }
    pub fn jones(&self) -> [[C64; 2]; 2] {
        jones(&self.end)
    }
}
/// Jones matrix (rows: detector x,y; columns: input states), obtained by
/// rotating the ray onto the detector normal.
pub fn jones(c: &Carrier) -> [[C64; 2]; 2] {
    let d = c.d;
    let e = |i: usize| {
        // Minimal rotation taking d to z.
        let v = c.e[i];
        let w = 1.0 / (1.0 + d.z);
        let dv = v.x * d.x + v.y * d.y;
        [v.x - d.x * v.z - d.x * w * dv, v.y - d.y * v.z - d.y * w * dv]
    };
    let (a, b) = (e(0), e(1));
    [[a[0], b[0]], [a[1], b[1]]]
}

pub struct Tracer<'a> {
    pub sc: &'a Scene,
    pub sp: &'a Spectral,
    pub src: V3,
    pub seq: &'a [Event],
    /// Sequence index and object of each crossing.
    pub cross: Vec<(usize, usize)>,
    pub n_det: f64,
}
impl<'a> Tracer<'a> {
    pub fn new(sc: &'a Scene, sp: &'a Spectral, src: V3, seq: &'a [Event]) -> Self {
        let cross = seq
            .iter()
            .enumerate()
            .filter_map(|(j, e)| if let Event::Cross(i) = e { Some((j, *i)) } else { None })
            .collect();
        Tracer { sc, sp, src, seq, cross, n_det: sp.n[sc.sensor_medium].re }
    }
    pub fn screen(&self, c: usize) -> &Screen {
        match &self.sc.objects[self.cross[c].1].material {
            Material::Screen(s) => s,
            _ => unreachable!(),
        }
    }
    pub fn trace(&self, u: P2) -> Option<Member> {
        let mut c = launch(self.sc, self.src, u);
        let r2 = (c.p - self.src).dot(c.p - self.src);
        // Phase origin on the launch disc must follow the incoming wavefront.
        c.opl = r2.sqrt() * self.sp.n[self.sc.ambient].re;
        let flux = c.d.z.abs() / r2;
        let mut at = Vec::with_capacity(self.cross.len());
        let end = follow(self.sc, self.sp, c, self.seq, |_, c| at.push([c.p.x, c.p.y]))?;
        Some(Member { u, end, at, flux })
    }
    /// Does the ray survive every hard edge (ray optics)?
    pub fn open(&self, m: &Member, hair: bool) -> bool {
        m.end.rim < 1.0
            && self.cross.iter().enumerate().all(|(c, _)| match self.screen(c) {
                s if s.is_opaque_plate() => s.clearance(m.at[c]) > 0.0,
                Screen::Lids { .. } if hair => self.screen(c).clearance(m.at[c]) > 0.0,
                Screen::Hair { segs, .. } if hair => !segs.iter().any(|s| in_capsule(s, m.at[c])),
                _ => true,
            })
    }

    /// Differentials seen by a wavelet leaving crossing `c` (None: the launch
    /// disc) of member u: d(position at each later crossing), d(x_det) and
    /// d(dir_det) with respect to optical direction at the crossing.
    pub fn wavelet(&self, u: P2, c: Option<usize>) -> Option<(Vec<M2>, M2, M2)> {
        let mut start = launch(self.sc, self.src, u);
        let mut from = 0;
        if let Some(c) = c {
            let j = self.cross[c].0;
            let mut got = None;
            follow(self.sc, self.sp, start, self.seq, |i, w| {
                if i == j {
                    got = Some(*w)
                }
            })?;
            start = got?;
            from = j + 1;
        }
        let n = self.sp.n[start.med].re;
        let h = 1e-5;
        let run = |dx: f64, dy: f64| {
            let mut w = start;
            let (x, y) = (w.d.x + dx / n, w.d.y + dy / n);
            w.d = v3(x, y, (1.0 - x * x - y * y).sqrt() * w.d.z.signum());
            let mut at = vec![];
            let e = follow(self.sc, self.sp, w, &self.seq[from..], |_, c| at.push([c.p.x, c.p.y]))?;
            Some((at, [e.p.x, e.p.y], [e.d.x * self.n_det, e.d.y * self.n_det]))
        };
        let (xp, xm, yp, ym) = (run(h, 0.)?, run(-h, 0.)?, run(0., h)?, run(0., -h)?);
        let diff = |f: &dyn Fn(&(Vec<P2>, P2, P2)) -> P2| {
            let (a, b, c, d) = (f(&xp), f(&xm), f(&yp), f(&ym));
            let q = 0.5 / h;
            M2([[(a[0] - b[0]) * q, (c[0] - d[0]) * q], [(a[1] - b[1]) * q, (c[1] - d[1]) * q]])
        };
        let later = (0..xp.0.len()).map(|i| diff(&|r| r.0[i])).collect();
        Some((later, diff(&|r| r.1), diff(&|r| r.2)))
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub lo: P2,
    pub hi: P2,
}
impl Bounds {
    pub fn empty() -> Bounds {
        Bounds { lo: [f64::MAX; 2], hi: [f64::MIN; 2] }
    }
    pub fn of(p: impl Iterator<Item = P2>) -> Bounds {
        p.fold(Bounds::empty(), |mut b, p| {
            for i in 0..2 {
                b.lo[i] = b.lo[i].min(p[i]);
                b.hi[i] = b.hi[i].max(p[i]);
            }
            b
        })
    }
    pub fn mid(&self) -> P2 {
        [0.5 * (self.lo[0] + self.hi[0]), 0.5 * (self.lo[1] + self.hi[1])]
    }
    pub fn size(&self) -> P2 {
        [self.hi[0] - self.lo[0], self.hi[1] - self.lo[1]]
    }
    pub fn grow(&self, f: f64, pad: f64) -> Bounds {
        let (m, s) = (self.mid(), self.size());
        let h = [0.5 * s[0] * f + pad, 0.5 * s[1] * f + pad];
        Bounds { lo: [m[0] - h[0], m[1] - h[1]], hi: [m[0] + h[0], m[1] + h[1]] }
    }
}

/// Members that pass all hard edges, sampled over a tight launch-disc box.
pub fn survivors(tr: &Tracer, seeds: &[P2], n: usize, hair: bool) -> (Vec<Member>, Bounds) {
    let mut b = Bounds::of(seeds.iter().copied());
    let r = tr.sc.aim.front_radius;
    let mut v: Vec<Member> = vec![];
    for round in 0..6 {
        let bx = b.grow(1.15, if round < 3 { 0.03 * r } else { 0.0 });
        let m = (if round < 5 { 0.25 * n as f64 } else { n as f64 }).sqrt() as usize;
        v = (0..m * m)
            .into_par_iter()
            .filter_map(|i| {
                let f = [(i % m) as f64 + 0.5, (i / m) as f64 + 0.5];
                let u = [0, 1].map(|a| bx.lo[a] + (bx.hi[a] - bx.lo[a]) * f[a] / m as f64);
                tr.trace(u).filter(|q| tr.open(q, hair))
            })
            .collect();
        if v.is_empty() {
            break;
        }
        b = Bounds::of(v.iter().map(|q| q.u));
    }
    let s = b.size();
    let pad = 0.1 * s[0].max(s[1]);
    (v, b.grow(1.0, pad))
}

/// Least-squares affine map q ~ c + M p; returns (mean p, mean q, M).
pub fn affine(p: &[P2], q: &[P2]) -> (P2, P2, M2) {
    let n = p.len() as f64;
    let mean = |a: &[P2]| [a.iter().map(|v| v[0]).sum::<f64>() / n, a.iter().map(|v| v[1]).sum::<f64>() / n];
    let (mp, mq) = (mean(p), mean(q));
    let mut s = [[0.0; 2]; 2];
    let mut c = [[0.0; 2]; 2];
    for (a, b) in p.iter().zip(q) {
        for i in 0..2 {
            for j in 0..2 {
                s[i][j] += (a[i] - mp[i]) * (a[j] - mp[j]);
                c[i][j] += (b[i] - mq[i]) * (a[j] - mp[j]);
            }
        }
    }
    (mp, mq, M2(c).mul(M2(s).inv()))
}

/// Is xi(u) one-to-one over the members?  A fold (caustic of the label map)
/// shows as a change of sign of its Jacobian.
pub fn folded(tr: &Tracer, sv: &[Member], gam: M2) -> bool {
    let h = 1e-4;
    let xi = |x: f64, y: f64| {
        tr.trace([x, y]).map(|m| {
            let (g, d) = (gam.ap(m.xg()), m.dir(tr.n_det));
            [d[0] - g[0], d[1] - g[1]]
        })
    };
    let neg = sv
        .par_iter()
        .step_by(2)
        .filter_map(|m| {
            let [x, y] = m.u;
            let (a, b, c, d) = (xi(x + h, y)?, xi(x - h, y)?, xi(x, y + h)?, xi(x, y - h)?);
            Some(M2([[a[0] - b[0], c[0] - d[0]], [a[1] - b[1], c[1] - d[1]]]).det() < 0.0)
        })
        .filter(|&n| n)
        .count();
    let n = sv.len().div_ceil(2);
    neg.min(n - neg) * 500 > n
}

// ---------------------------------------------------------- node lattice

/// Smooth quantities of a family tabulated on a uniform lattice in xi.
/// Channels: 0 psi, 1 rim, 2..10 Jones*amplitude, 10.. screen positions.
pub struct Nodes {
    pub g: usize,
    pub lo: P2,
    pub h: P2,
    pub nch: usize,
    pub v: Vec<f64>,
    /// Nodes where a real ray was found (the rest are extrapolated).
    pub real: Vec<bool>,
}
pub const CH_J: usize = 2;
pub const CH_P: usize = 10;

impl Nodes {
    /// Solve xi(u) = target at every node by Newton iteration on real rays.
    pub fn build(tr: &Tracer, start: &[Member], gam: M2, xc: P2, b: Bounds, g: usize) -> Nodes {
        let n = tr.n_det;
        let xi_of = |m: &Member| {
            let (d, x) = (m.dir(n), m.xg());
            let c = gam.ap([xc[0] - x[0], xc[1] - x[1]]);
            [d[0] + c[0], d[1] + c[1]]
        };
        let tab: Vec<(P2, P2)> = start.iter().map(|m| (xi_of(m), m.u)).collect();
        let (mx, mu, k) = affine(&tab.iter().map(|t| t.0).collect::<Vec<_>>(), &tab.iter().map(|t| t.1).collect::<Vec<_>>());
        let ub = Bounds::of(tab.iter().map(|t| t.1)).size();
        let hstep = 1e-4 * ub[0].max(ub[1]);
        let nch = CH_P + 2 * tr.cross.len();
        let h = [b.size()[0] / (g - 1) as f64, b.size()[1] / (g - 1) as f64];
        let scale = b.size()[0].max(b.size()[1]);
        let mut v = vec![f64::NAN; g * g * nch];
        v.par_chunks_mut(nch).enumerate().for_each(|(i, out)| {
            let t = [b.lo[0] + (i % g) as f64 * h[0], b.lo[1] + (i / g) as f64 * h[1]];
            let guess = k.ap([t[0] - mx[0], t[1] - mx[1]]);
            let near = tab
                .iter()
                .min_by(|a, b| {
                    let d = |q: &P2| (q[0] - t[0]).powi(2) + (q[1] - t[1]).powi(2);
                    d(&a.0).total_cmp(&d(&b.0))
                })
                .unwrap();
            let near = {
                let e = k.ap([t[0] - near.0[0], t[1] - near.0[1]]);
                [near.1[0] + e[0], near.1[1] + e[1]]
            };
            for u0 in [near, [mu[0] + guess[0], mu[1] + guess[1]]] {
                let mut u = u0;
                for _ in 0..12 {
                    let q = |du: P2| tr.trace([u[0] + du[0], u[1] + du[1]]);
                    let (Some(m), Some(a), Some(bb), Some(c), Some(d)) =
                        (q([0., 0.]), q([hstep, 0.]), q([-hstep, 0.]), q([0., hstep]), q([0., -hstep]))
                    else {
                        break;
                    };
                    let (a, bb, c, d) = (xi_of(&a), xi_of(&bb), xi_of(&c), xi_of(&d));
                    let f = 0.5 / hstep;
                    let j = M2([[(a[0] - bb[0]) * f, (c[0] - d[0]) * f], [(a[1] - bb[1]) * f, (c[1] - d[1]) * f]]);
                    let ji = j.inv();
                    let x = xi_of(&m);
                    let r = [t[0] - x[0], t[1] - x[1]];
                    if r[0].hypot(r[1]) < 1e-9 * scale {
                        let xg = m.xg();
                        let e = [xc[0] - xg[0], xc[1] - xg[1]];
                        let ge = gam.ap(e);
                        let dd = m.dir(n);
                        out[0] = m.end.opl + dd[0] * e[0] + dd[1] * e[1] + 0.5 * (e[0] * ge[0] + e[1] * ge[1]);
                        out[1] = m.end.rim;
                        let amp = (m.flux * ji.det().abs()).sqrt();
                        let jn = m.jones();
                        for (q, z) in [jn[0][0], jn[1][0], jn[0][1], jn[1][1]].iter().enumerate() {
                            out[CH_J + 2 * q] = z.re * amp;
                            out[CH_J + 2 * q + 1] = z.im * amp;
                        }
                        for (q, p) in m.at.iter().enumerate() {
                            out[CH_P + 2 * q] = p[0];
                            out[CH_P + 2 * q + 1] = p[1];
                        }
                        return;
                    }
                    let s = ji.ap(r);
                    u = [u[0] + s[0], u[1] + s[1]];
                }
            }
        });
        let real = v.iter().step_by(nch).map(|x| !x.is_nan()).collect();
        let mut nd = Nodes { g, lo: b.lo, h, nch, v, real };
        nd.fill();
        nd
    }
    /// No ray was found at some nodes: total reflection, a missed sphere, or
    /// labels beyond a fold.  `covers` tells whether that matters.  Give
    /// them zero amplitude, and continue positions affinely from the nearest
    /// real node so that they keep moving outwards.
    fn fill(&mut self) {
        let (g, n) = (self.g, self.nch);
        let real: Vec<usize> = (0..g * g).filter(|&i| self.real[i]).collect();
        if real.is_empty() {
            self.v.fill(0.0);
            return;
        }
        let xy = |i: usize| [(i % g) as f64 * self.h[0], (i / g) as f64 * self.h[1]];
        let pts: Vec<P2> = real.iter().map(|&i| xy(i)).collect();
        let slopes: Vec<M2> = (CH_P..n)
            .step_by(2)
            .map(|c| affine(&pts, &real.iter().map(|&i| [self.v[i * n + c], self.v[i * n + c + 1]]).collect::<Vec<_>>()).2)
            .collect();
        let mid = Bounds::of(pts.iter().copied()).mid();
        for i in (0..g * g).filter(|&i| !self.real[i]).collect::<Vec<_>>() {
            let p = xy(i);
            let dist = |q: &P2| (q[0] - p[0]).hypot(q[1] - p[1]);
            let k = (0..pts.len()).min_by(|&a, &b| dist(&pts[a]).total_cmp(&dist(&pts[b]))).unwrap();
            let (q, near) = (pts[k], real[k] * n);
            let e = [p[0] - q[0], p[1] - q[1]];
            let out = (q[0] - mid[0]).hypot(q[1] - mid[1]).max(1e-300);
            self.v[i * n] = self.v[near];
            self.v[i * n + 1] = self.v[near + 1] * (1.0 + e[0].hypot(e[1]) / out);
            self.v[i * n + CH_J..i * n + CH_P].fill(0.0);
            for (c, m) in slopes.iter().enumerate() {
                let d = m.ap(e);
                self.v[i * n + CH_P + 2 * c] = self.v[near + CH_P + 2 * c] + d[0];
                self.v[i * n + CH_P + 2 * c + 1] = self.v[near + CH_P + 2 * c + 1] + d[1];
            }
        }
    }
    /// Is the table interpolated from real rays alone at this label?  Next to
    /// a fold it is not: the amplitude diverges there and no ray lies beyond.
    pub fn covers(&self, p: P2) -> bool {
        let (i, _) = Self::weights((p[0] - self.lo[0]) / self.h[0], self.g);
        let (j, _) = Self::weights((p[1] - self.lo[1]) / self.h[1], self.g);
        (0..16).all(|q| self.real[(j + q / 4) * self.g + i + q % 4])
    }
    pub(super) fn weights(t: f64, g: usize) -> (usize, [f64; 4]) {
        let i = (t.floor() as i64).clamp(1, g as i64 - 3) as usize;
        let f = t - i as f64;
        let (a, b, c, d) = (f + 1.0, f, f - 1.0, f - 2.0);
        (i - 1, [-b * c * d / 6.0, a * c * d / 2.0, -a * b * d / 2.0, a * b * c / 6.0])
    }
    /// Coarse row (all channels) at ordinate y: collapses the y direction.
    pub fn row(&self, y: f64) -> Row<'_> {
        let (j, w) = Self::weights((y - self.lo[1]) / self.h[1], self.g);
        let s = self.g * self.nch;
        let mut v = vec![0.0; s];
        for (q, w) in w.iter().enumerate() {
            for (a, b) in v.iter_mut().zip(&self.v[(j + q) * s..(j + q + 1) * s]) {
                *a += w * b;
            }
        }
        Row { nd: self, v }
    }
    /// d(position at crossing c)/d(xi) near the lattice centre.
    pub fn dpos(&self, c: usize) -> M2 {
        let m = self.g / 2;
        let at = |i: usize, j: usize, q: usize| self.v[(j * self.g + i) * self.nch + CH_P + 2 * c + q];
        let (hx, hy) = (0.5 / self.h[0], 0.5 / self.h[1]);
        M2([
            [(at(m + 1, m, 0) - at(m - 1, m, 0)) * hx, (at(m, m + 1, 0) - at(m, m - 1, 0)) * hy],
            [(at(m + 1, m, 1) - at(m - 1, m, 1)) * hx, (at(m, m + 1, 1) - at(m, m - 1, 1)) * hy],
        ])
    }
    /// Largest |grad rim| over real rays inside or near the rim.
    pub fn rim_slope(&self) -> f64 {
        let g = self.g;
        let mut s = 0.0f64;
        for j in 0..g - 1 {
            for i in 0..g - 1 {
                let q = [j * g + i, j * g + i + 1, (j + 1) * g + i];
                let r = q.map(|q| self.v[q * self.nch + 1]);
                if q.iter().all(|&q| self.real[q]) && r[0] < 1.2 {
                    s = s.max(((r[1] - r[0]) / self.h[0]).hypot((r[2] - r[0]) / self.h[1]));
                }
            }
        }
        s
    }
}
pub struct Row<'a> {
    nd: &'a Nodes,
    v: Vec<f64>,
}
impl Row<'_> {
    /// Lattice ordinate where the coarse cell containing x ends.
    pub fn cell_end(&self, x: f64) -> f64 {
        let (i, _) = Nodes::weights((x - self.nd.lo[0]) / self.nd.h[0], self.nd.g);
        if i + 4 >= self.nd.g { f64::INFINITY } else { self.nd.lo[0] + (i + 2) as f64 * self.nd.h[0] }
    }
    /// Cubics c0 + c1 t + c2 t^2 + c3 t^3 of all channels, valid in the coarse
    /// cell containing x0, with t counted in units of `step` from x0.
    pub fn cubics(&self, x0: f64, step: f64, out: &mut Vec<[f64; 4]>) {
        let (i, _) = Nodes::weights((x0 - self.nd.lo[0]) / self.nd.h[0], self.nd.g);
        let n = self.nd.nch;
        let s = step / self.nd.h[0];
        let f = (x0 - self.nd.lo[0]) / self.nd.h[0] - (i + 1) as f64;
        out.clear();
        for ch in 0..n {
            let v: [f64; 4] = std::array::from_fn(|q| self.v[(i + q) * n + ch]);
            // Monomial form about node i+1, then shifted to f.
            let c0 = v[1];
            let c1 = -v[0] / 3.0 - v[1] / 2.0 + v[2] - v[3] / 6.0;
            let c2 = 0.5 * (v[0] + v[2]) - v[1];
            let c3 = (v[3] - v[0]) / 6.0 + 0.5 * (v[1] - v[2]);
            out.push([
                c0 + f * (c1 + f * (c2 + f * c3)),
                (c1 + f * (2.0 * c2 + 3.0 * f * c3)) * s,
                (c2 + 3.0 * f * c3) * s * s,
                c3 * s * s * s,
            ]);
        }
    }
    pub fn stencil(&self, x: f64) -> (usize, [f64; 4]) {
        let (i, w) = Nodes::weights((x - self.nd.lo[0]) / self.nd.h[0], self.nd.g);
        (i * self.nd.nch, w)
    }
    #[inline]
    pub fn get(&self, s: &(usize, [f64; 4]), ch: usize) -> f64 {
        let n = self.nd.nch;
        let b = s.0 + ch;
        s.1[0] * self.v[b] + s.1[1] * self.v[b + n] + s.1[2] * self.v[b + 2 * n] + s.1[3] * self.v[b + 3 * n]
    }
}
