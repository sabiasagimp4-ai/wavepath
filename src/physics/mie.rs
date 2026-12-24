//! Exact scattering by a homogeneous sphere (Lorenz-Mie; Bohren & Huffman).
//! Rayleigh scattering is its small-radius limit and is not special-cased.
use crate::math::*;
use crate::physics::polarization::Mueller;

#[derive(Clone)]
pub struct Mie {
    pub x: f64,
    a: Vec<C64>,
    b: Vec<C64>,
    /// Efficiencies.
    pub q_ext: f64,
    pub q_sca: f64,
}
impl Mie {
    /// x = 2 pi r n_medium / lambda, m = n_sphere / n_medium.
    pub fn new(x: f64, m: C64) -> Mie {
        let nstop = (x + 4.0 * x.cbrt() + 2.0).ceil().max(3.0) as usize;
        let mx = m * x;
        // Logarithmic derivative by downward recurrence.  An error in the start
        // value dies out only above the turning point n = |mx|, over some
        // |mx|^(1/3) orders; starting too low leaves a phase error in large spheres.
        let nmx = nstop.max((mx.norm() + 8.0 * mx.norm().cbrt()) as usize) + 16;
        let mut d = vec![C64::default(); nmx + 1];
        for n in (1..=nmx).rev() {
            let e = n as f64 / mx;
            d[n - 1] = e - 1.0 / (d[n] + e);
        }
        // psi by downward recurrence as well (upward is unstable for n > x).
        let mut ratio = vec![0.0; nmx + 1]; // psi_n / psi_{n-1}
        ratio[nmx] = x / (2 * nmx + 1) as f64;
        for n in (1..nmx).rev() {
            ratio[n] = 1.0 / ((2 * n + 1) as f64 / x - ratio[n + 1]);
        }
        // psi_0 = sin x can vanish; anchor on whichever of psi_0, psi_1 is safe.
        let psi1_true = x.sin() / x - x.cos();
        let (mut chi0, mut chi1) = (-x.sin(), x.cos()); // chi_{-1}, chi_0
        let mut psi_prev = x.sin();
        let (mut a, mut b) = (vec![], vec![]);
        let (mut se, mut ss) = (0.0, 0.0);
        for n in 1..=nstop {
            let fnn = n as f64;
            let psi = if n == 1 {
                if x < 0.1 { psi_prev * ratio[1] } else { psi1_true }
            } else {
                psi_prev * ratio[n]
            };
            let chi = (2.0 * fnn - 1.0) / x * chi1 - chi0;
            let xi = C64::new(psi, -chi);
            let xi_prev = C64::new(psi_prev, -chi1);
            let ta = d[n] / m + fnn / x;
            let tb = d[n] * m + fnn / x;
            let an = (ta * psi - psi_prev) / (ta * xi - xi_prev);
            let bn = (tb * psi - psi_prev) / (tb * xi - xi_prev);
            se += (2.0 * fnn + 1.0) * (an + bn).re;
            ss += (2.0 * fnn + 1.0) * (an.norm_sqr() + bn.norm_sqr());
            a.push(an);
            b.push(bn);
            (chi0, chi1) = (chi1, chi);
            psi_prev = psi;
        }
        let f = 2.0 / (x * x);
        Mie { x, a, b, q_ext: f * se, q_sca: f * ss }
    }
    /// Amplitude functions (S1 perpendicular, S2 parallel to the scattering
    /// plane) at cos(theta) = mu.
    pub fn s(&self, mu: f64) -> (C64, C64) {
        let (mut p0, mut p1) = (0.0, 1.0);
        let (mut s1, mut s2) = (C64::default(), C64::default());
        for i in 0..self.a.len() {
            let n = (i + 1) as f64;
            let tau = n * mu * p1 - (n + 1.0) * p0;
            let w = (2.0 * n + 1.0) / (n * (n + 1.0));
            s1 += (self.a[i] * p1 + self.b[i] * tau) * w;
            s2 += (self.a[i] * tau + self.b[i] * p1) * w;
            let p2 = ((2.0 * n + 1.0) * mu * p1 - (n + 1.0) * p0) / n;
            (p0, p1) = (p1, p2);
        }
        (s1, s2)
    }
}

/// Tabulated phase function with importance sampling, for path tracing.
#[derive(Clone)]
pub struct MiePhase {
    cdf: Vec<f64>,
    s: Vec<(C64, C64)>,
    norm: f64,
    /// Cross sections in mm^2.
    pub sigma_s: f64,
    pub sigma_t: f64,
}
const NT: usize = 2048;
/// Nodes crowd toward the forward direction, where large spheres peak.
fn node(i: usize) -> f64 {
    PI * (i as f64 / NT as f64).powi(3)
}
impl MiePhase {
    pub fn new(radius_nm: f64, n_med: f64, n_sph: C64, nm: f64) -> MiePhase {
        let mie = Mie::new(2.0 * PI * radius_nm * n_med / nm, n_sph / n_med);
        let s: Vec<_> = (0..=NT).map(|i| mie.s(node(i).cos())).collect();
        let i11 = |i: usize| 0.5 * (s[i].0.norm_sqr() + s[i].1.norm_sqr());
        let mut cdf = vec![0.0];
        for i in 0..NT {
            let w = 0.5 * (i11(i) + i11(i + 1)) * (node(i).cos() - node(i + 1).cos());
            cdf.push(cdf[i] + 2.0 * PI * w);
        }
        let norm = cdf[NT];
        cdf.iter_mut().for_each(|c| *c /= norm);
        let area = PI * (radius_nm * 1e-6).powi(2);
        MiePhase { cdf, s, norm, sigma_s: mie.q_sca * area, sigma_t: mie.q_ext * area }
    }
    /// Phase Mueller matrix (per steradian; element 00 integrates to one) in
    /// the frame whose x axis is perpendicular to the scattering plane.
    pub fn mueller(&self, mu: f64) -> Mueller {
        let t = mu.clamp(-1.0, 1.0).acos();
        let f = ((t / PI).cbrt() * NT as f64).min(NT as f64 - 1e-9);
        let i = f as usize;
        let w = ((t - node(i)) / (node(i + 1) - node(i))).clamp(0.0, 1.0);
        let l = |a: C64, b: C64| a * (1.0 - w) + b * w;
        let (p, q) = (self.s[i], self.s[i + 1]);
        Mueller::diag(l(p.0, q.0), l(p.1, q.1)).scale(1.0 / self.norm)
    }
    /// Samples cos(theta) from the unpolarised phase function.
    pub fn sample(&self, u: f64) -> f64 {
        let i = self.cdf.partition_point(|&c| c <= u).clamp(1, NT) - 1;
        let w = (u - self.cdf[i]) / (self.cdf[i + 1] - self.cdf[i]).max(1e-300);
        let (a, b) = (node(i).cos(), node(i + 1).cos());
        a + (b - a) * w
    }
    /// Density per steradian of `sample`.
    pub fn pdf(&self, mu: f64) -> f64 {
        let t = mu.clamp(-1.0, 1.0).acos();
        let i = (((t / PI).cbrt() * NT as f64) as usize).min(NT - 1);
        (self.cdf[i + 1] - self.cdf[i]) / (2.0 * PI * (node(i).cos() - node(i + 1).cos()))
    }
}
