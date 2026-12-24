//! Detector accumulation: CIE XYZ plus luminance-weighted Stokes parameters.
use crate::spectrum::*;
use std::io::{Read, Write};

/// Channels: X Y Z S1 S2 S3.  Y is photometric (lux on the sensor).
pub const CH: usize = 6;
#[derive(Clone)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f64; CH]>,
}
impl Image {
    pub fn new(w: usize, h: usize) -> Image {
        Image { w, h, px: vec![[0.0; CH]; w * h] }
    }
    /// Add spectral irradiance (Stokes) `s`, already multiplied by d-lambda.
    pub fn add(&mut self, i: usize, s: [f64; 4], c: &[f64; 3]) {
        add(&mut self.px[i], s, c);
    }
    pub fn merge(&mut self, o: &Image, k: f64) {
        assert_eq!((self.w, self.h), (o.w, o.h), "image sizes differ");
        for (a, b) in self.px.iter_mut().zip(&o.px) {
            for c in 0..CH {
                a[c] += b[c] * k;
            }
        }
    }
    pub fn save_raw(&self, path: &str) -> std::io::Result<()> {
        let mut b = Vec::with_capacity(16 + self.px.len() * 4 * CH);
        b.extend(b"WPIMG001");
        b.extend((self.w as u32).to_le_bytes());
        b.extend((self.h as u32).to_le_bytes());
        for v in self.px.iter().flatten() {
            b.extend((*v as f32).to_le_bytes());
        }
        std::fs::File::create(path)?.write_all(&b)
    }
    pub fn load_raw(path: &str) -> std::io::Result<Image> {
        let mut b = vec![];
        std::fs::File::open(path)?.read_to_end(&mut b)?;
        let bad = || std::io::Error::other("not a wavepath image");
        if b.len() < 16 || &b[..8] != b"WPIMG001" {
            return Err(bad());
        }
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let mut im = Image::new(u(8), u(12));
        if b.len() != 16 + im.px.len() * 4 * CH {
            return Err(bad());
        }
        for (i, c) in b[16..].chunks_exact(4).enumerate() {
            im.px[i / CH][i % CH] = f32::from_le_bytes(c.try_into().unwrap()) as f64;
        }
        Ok(im)
    }
    /// Plain exposure and sRGB encoding.  `log` instead maps the given number
    /// of decades below saturation to the display range, at constant hue.
    /// `flip` undoes the inversion of a camera image, as seen by someone
    /// standing at the camera (row order already runs top to bottom).
    pub fn develop(&self, path: &str, exposure: f64, log: Option<f64>, flip: bool, mode: &str) -> std::io::Result<()> {
        let mut out = Vec::with_capacity(self.px.len() * 3);
        for i in 0..self.px.len() {
            let (row, col) = (i / self.w, i % self.w);
            let p = &self.px[if flip { row * self.w + self.w - 1 - col } else { i }];
            let xyz = match mode {
                "dolp" => {
                    let d = (p[3].hypot(p[4])).hypot(p[5]) / p[1].max(1e-300);
                    [0.9505 * d / exposure, d / exposure, 1.089 * d / exposure]
                }
                _ => [p[0], p[1], p[2]],
            };
            let mut c = xyz_to_rgb(xyz.map(|v| v * exposure));
            // Colours the display cannot show (spectral ones are outside sRGB,
            // bright ones above its white) lose saturation at constant
            // luminance until they fit.
            let y = (xyz[1] * exposure).max(0.0);
            let fit = |c: [f64; 3], t: f64| c.map(|v| y + (v - y) * t.clamp(0.0, 1.0));
            let lo = c[0].min(c[1]).min(c[2]);
            if lo < 0.0 {
                c = fit(c, y / (y - lo));
            }
            let hi = c[0].max(c[1]).max(c[2]);
            if log.is_none() && hi > 1.0 {
                c = fit(c, (1.0 - y) / (hi - y));
            }
            if let Some(dec) = log {
                let m = c.iter().fold(1e-300f64, |a, &b| a.max(b));
                let v = (1.0 + m.log10() / dec).clamp(0.0, 1.0);
                c = c.map(|x| (x / m).max(0.0) * v * v);
            }
            for v in c {
                out.push((srgb_encode(v) * 255.0 + 0.5) as u8);
            }
        }
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut e = png::Encoder::new(f, self.w as u32, self.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()?.write_image_data(&out)?;
        Ok(())
    }
}
pub fn add(p: &mut [f64; CH], s: [f64; 4], c: &[f64; 3]) {
    p[0] += s[0] * c[0];
    p[1] += s[0] * c[1];
    p[2] += s[0] * c[2];
    p[3] += s[1] * c[1];
    p[4] += s[2] * c[1];
    p[5] += s[3] * c[1];
}
