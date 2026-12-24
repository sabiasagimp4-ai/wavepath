//! Bulk media: dispersion n(lambda) + i kappa(lambda), and embedded particles.
use crate::math::*;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dispersion {
    Constant(f64),
    /// n = sum c_i / lambda^(2i), lambda in nm.
    Cauchy(Vec<f64>),
    /// Sellmeier: ([B1,B2,B3],[C1,C2,C3]) with C in um^2.
    Sellmeier([f64; 3], [f64; 3]),
    /// Optical glass known only by (n_d, V_d), as patents give it.  The third
    /// constraint is the Schott "normal line" P_gF = 0.6438 - 0.001682 V_d.
    Glass { nd: f64, vd: f64 },
    /// [nm, n] table.
    Table(Vec<[f64; 2]>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct Particles {
    /// Sphere radius in nm.
    pub radius_nm: f64,
    pub index: Dispersion,
    /// Number density per mm^3.
    pub per_mm3: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Medium {
    pub n: Dispersion,
    /// Extinction coefficient kappa as [nm, kappa]; absent = lossless.
    #[serde(default)]
    pub kappa: Vec<[f64; 2]>,
    /// Suspended spheres: the medium then scatters (Mie).
    #[serde(default)]
    pub particles: Option<Particles>,
}

fn lerp_table(v: &[[f64; 2]], x: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    if x <= v[0][0] {
        return v[0][1];
    }
    for w in v.windows(2) {
        if x <= w[1][0] {
            let f = (x - w[0][0]) / (w[1][0] - w[0][0]);
            return w[0][1] + f * (w[1][1] - w[0][1]);
        }
    }
    v[v.len() - 1][1]
}

impl Dispersion {
    pub fn at(&self, nm: f64) -> f64 {
        match self {
            Dispersion::Constant(n) => *n,
            Dispersion::Cauchy(c) => {
                let q = 1.0 / (nm * nm);
                c.iter().rev().fold(0.0, |a, &b| a * q + b)
            }
            Dispersion::Sellmeier(b, c) => {
                let l2 = (nm * 1e-3).powi(2);
                (1.0 + (0..3).map(|i| b[i] * l2 / (l2 - c[i])).sum::<f64>()).sqrt()
            }
            Dispersion::Glass { nd, vd } => {
                // Solve A + B q + C q^2 through n_d, n_F-n_C, n_g-n_F.
                let q = |l: f64| 1e6 / (l * l);
                let (g, f, d, c) = (q(435.834), q(486.133), q(587.562), q(656.273));
                let nfc = (nd - 1.0) / vd;
                let ngf = nfc * (0.6438 - 0.001682 * vd);
                let m = M2([[f - c, f * f - c * c], [g - f, g * g - f * f]]);
                let [b, cc] = m.inv().ap([nfc, ngf]);
                let x = q(nm);
                nd + b * (x - d) + cc * (x * x - d * d)
            }
            Dispersion::Table(v) => lerp_table(v, nm),
        }
    }
}
impl Medium {
    pub fn index(&self, nm: f64) -> C64 {
        C64::new(self.n.at(nm), lerp_table(&self.kappa, nm))
    }
    /// Absorption coefficient (power) per mm.
    pub fn absorption(&self, nm: f64) -> f64 {
        4.0 * PI * lerp_table(&self.kappa, nm) / (nm * 1e-6)
    }
}
