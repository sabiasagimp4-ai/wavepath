//! Reflection and refraction at an interface that may carry a stack of thin
//! films.  The stack is solved exactly (Abeles transfer matrix), so anti-
//! reflection coatings, soap films and tear lipid layers are one phenomenon.
use crate::math::*;

/// Amplitudes normalised to *flux*: |r|^2 and |t|^2 are power fractions.
/// Polarisation basis: s = unit(d x n), p(d) = d x s for each ray direction d.
#[derive(Clone, Copy, Debug)]
pub struct Amplitudes {
    pub rs: C64,
    pub rp: C64,
    pub ts: C64,
    pub tp: C64,
    /// Cosine of refraction angle; None under total internal reflection.
    pub cos_t: Option<f64>,
}

/// Film: complex index and thickness in nm.
pub type Film = (C64, f64);

/// cos(theta) in a layer, on the branch that decays into the layer.
fn cos_in(n: C64, kx: f64) -> C64 {
    let s = C64::from(kx) / n;
    let mut c = (C64::from(1.0) - s * s).sqrt();
    if (n * c).im < 0.0 || ((n * c).im == 0.0 && c.re < 0.0) {
        c = -c;
    }
    c
}

/// `cos_i` > 0.  `films` are ordered from the incident side.
pub fn amplitudes(n1: f64, n2: C64, films: &[Film], cos_i: f64, nm: f64) -> Amplitudes {
    let kx = n1 * (1.0 - cos_i * cos_i).max(0.0).sqrt();
    let ct = cos_in(n2, kx);
    let one = C64::from(1.0);
    let mut out = [(one, one); 2];
    for (pol, o) in out.iter_mut().enumerate() {
        // Tangential admittance eta = H/E.
        let adm = |n: C64, c: C64| if pol == 0 { n * c } else { n / c };
        let e0 = adm(n1.into(), cos_i.into());
        let et = adm(n2, ct);
        let (mut b, mut c) = (one, et);
        for &(n, d) in films.iter().rev() {
            let cl = cos_in(n, kx);
            let del = n * cl * (2.0 * PI * d / nm);
            let e = adm(n, cl);
            let (cd, sd) = (del.cos(), del.sin());
            (b, c) = (cd * b - I * sd / e * c, -I * e * sd * b + cd * c);
        }
        let den = e0 * b + c;
        let r = (e0 * b - c) / den;
        let t = 2.0 * e0 / den;
        *o = (r, t * (et.re / e0.re).max(0.0).sqrt());
    }
    let tir = n2.im == 0.0 && kx >= n2.re;
    Amplitudes {
        rs: out[0].0,
        // r is defined for the tangential field; p(d) flips it on reflection.
        rp: -out[1].0,
        ts: out[0].1,
        tp: out[1].1,
        cos_t: if tir { None } else { Some(cos_snell(n1, n2.re, cos_i)) },
    }
}
fn cos_snell(n1: f64, n2: f64, c: f64) -> f64 {
    (1.0 - (n1 / n2).powi(2) * (1.0 - c * c)).max(0.0).sqrt()
}

pub fn reflect(d: V3, n: V3) -> V3 {
    d - n * (2.0 * d.dot(n))
}
/// `n` must face the incident ray (d.n < 0).
pub fn refract(d: V3, n: V3, eta: f64, cos_t: f64) -> V3 {
    let ci = -d.dot(n);
    (d * eta + n * (eta * ci - cos_t)).unit()
}
/// Unit vector normal to the plane of incidence.
pub fn s_axis(d: V3, n: V3) -> V3 {
    let s = d.cross(n);
    let l = s.len();
    if l < 1e-9 { d.perp() } else { s * (1.0 / l) }
}
/// Apply diag(as, ap) while turning the ray from d to d2.
pub fn turn(e: CV3, s: V3, d: V3, d2: V3, a_s: C64, a_p: C64) -> CV3 {
    let es = e.dot_real(s);
    let ep = e.dot_real(d.cross(s));
    CV3::along(s, es * a_s) + CV3::along(d2.cross(s), ep * a_p)
}
