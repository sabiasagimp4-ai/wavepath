//! Colorimetry and source spectra.
use serde::Deserialize;
use std::sync::LazyLock;

pub const LMIN: f64 = 380.0;
pub const LMAX: f64 = 730.0;

static CMF: LazyLock<Vec<[f64; 3]>> = LazyLock::new(|| {
    include_str!("../data/cie1931_2deg_5nm.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [v[1], v[2], v[3]]
        })
        .collect()
});

/// CIE 1931 colour matching functions, linearly interpolated.
pub fn cmf(nm: f64) -> [f64; 3] {
    let t = (nm - 380.0) / 5.0;
    if t < 0.0 || t >= (CMF.len() - 1) as f64 {
        return [0.0; 3];
    }
    let i = t as usize;
    let f = t - i as f64;
    std::array::from_fn(|c| CMF[i][c] * (1.0 - f) + CMF[i + 1][c] * f)
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Spectrum {
    Constant(f64),
    /// Planck radiator, temperature in kelvin.
    Blackbody(f64),
    /// Piecewise linear [nm, value] table, constant outside.
    Table(Vec<[f64; 2]>),
    /// Narrow Gaussian line [centre nm, fwhm nm].
    Line([f64; 2]),
}
impl Spectrum {
    pub fn at(&self, nm: f64) -> f64 {
        match self {
            Spectrum::Constant(v) => *v,
            Spectrum::Blackbody(t) => {
                let l = nm * 1e-9;
                1e-30 / l.powi(5) / ((1.438776877e-2 / (l * t)).exp() - 1.0)
            }
            Spectrum::Table(v) => {
                if nm <= v[0][0] {
                    return v[0][1];
                }
                for w in v.windows(2) {
                    if nm <= w[1][0] {
                        let f = (nm - w[0][0]) / (w[1][0] - w[0][0]);
                        return w[0][1] * (1.0 - f) + w[1][1] * f;
                    }
                }
                v[v.len() - 1][1]
            }
            Spectrum::Line([c, w]) => (-4.0 * 2f64.ln() * ((nm - c) / w).powi(2)).exp(),
        }
    }
    /// Factor that converts at() to spectral power per photometric unit, so
    /// that 683 * integral(ybar * at * factor) = 1.
    pub fn per_lumen(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..3500 {
            let l = LMIN + (i as f64 + 0.5) * 0.1;
            s += cmf(l)[1] * self.at(l) * 0.1;
        }
        1.0 / (683.0 * s)
    }
}

/// CIE XYZ (D65 white) to linear sRGB.
pub fn xyz_to_rgb(c: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = c;
    [
        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
        -0.9692660 * x + 1.8760108 * y + 0.0415560 * z,
        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
    ]
}
pub fn srgb_encode(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// lm/W and mm^-2 -> m^-2: turns W/mm^2/nm integrals into lux.
pub const LUX: f64 = 683.0e6;
