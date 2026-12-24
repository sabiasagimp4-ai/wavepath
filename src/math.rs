use num_complex::Complex64;
use std::ops::*;
pub type C64 = Complex64;
pub const PI: f64 = std::f64::consts::PI;
pub const I: C64 = C64::new(0.0, 1.0);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}
pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}
impl V3 {
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> V3 {
        self * (1.0 / self.len())
    }
    /// Any unit vector perpendicular to self (self must be unit length).
    pub fn perp(self) -> V3 {
        let a = if self.x.abs() < 0.8 { v3(1., 0., 0.) } else { v3(0., 1., 0.) };
        (a - self * a.dot(self)).unit()
    }
}
impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    fn mul(self, s: f64) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}

/// Complex field vector in the laboratory frame.  Using a 3-vector instead of
/// a pair of numbers means no polarisation-frame bookkeeping along a ray.
#[derive(Clone, Copy, Debug, Default)]
pub struct CV3 {
    pub x: C64,
    pub y: C64,
    pub z: C64,
}
impl CV3 {
    pub fn real(v: V3) -> CV3 {
        CV3 { x: v.x.into(), y: v.y.into(), z: v.z.into() }
    }
    pub fn dot_real(self, v: V3) -> C64 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }
    pub fn norm2(self) -> f64 {
        self.x.norm_sqr() + self.y.norm_sqr() + self.z.norm_sqr()
    }
    pub fn along(v: V3, a: C64) -> CV3 {
        CV3 { x: a * v.x, y: a * v.y, z: a * v.z }
    }
}
impl Add for CV3 {
    type Output = CV3;
    fn add(self, o: CV3) -> CV3 {
        CV3 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
}
impl Mul<f64> for CV3 {
    type Output = CV3;
    fn mul(self, s: f64) -> CV3 {
        CV3 { x: self.x * s, y: self.y * s, z: self.z * s }
    }
}

pub type P2 = [f64; 2];
/// Real 2x2 matrix [[a,b],[c,d]] used for ray differentials.
#[derive(Clone, Copy, Debug, Default)]
pub struct M2(pub [[f64; 2]; 2]);
impl M2 {
    pub fn det(self) -> f64 {
        self.0[0][0] * self.0[1][1] - self.0[0][1] * self.0[1][0]
    }
    pub fn inv(self) -> M2 {
        let d = 1.0 / self.det();
        let m = self.0;
        M2([[m[1][1] * d, -m[0][1] * d], [-m[1][0] * d, m[0][0] * d]])
    }
    pub fn t(self) -> M2 {
        let m = self.0;
        M2([[m[0][0], m[1][0]], [m[0][1], m[1][1]]])
    }
    pub fn mul(self, o: M2) -> M2 {
        let (a, b) = (self.0, o.0);
        let mut r = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
            }
        }
        M2(r)
    }
    pub fn ap(self, p: P2) -> P2 {
        let m = self.0;
        [m[0][0] * p[0] + m[0][1] * p[1], m[1][0] * p[0] + m[1][1] * p[1]]
    }
    /// Symmetric part.  Optical curvature matrices are symmetric; the
    /// antisymmetric residue is finite-difference noise.
    pub fn sym(self) -> M2 {
        let m = self.0;
        let o = 0.5 * (m[0][1] + m[1][0]);
        M2([[m[0][0], o], [o, m[1][1]]])
    }
}

/// xoshiro256++ seeded by splitmix64.
#[derive(Clone)]
pub struct Rng([u64; 4]);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03;
        let mut s = [0; 4];
        for v in &mut s {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            *v = x ^ (x >> 31);
        }
        Rng(s)
    }
    pub fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    pub fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.f()).ln()).sqrt() * (2.0 * PI * self.f()).cos()
    }
    pub fn disk(&mut self) -> P2 {
        let r = self.f().sqrt();
        let a = 2.0 * PI * self.f();
        [r * a.cos(), r * a.sin()]
    }
}
