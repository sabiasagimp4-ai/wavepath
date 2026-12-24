//! Stokes vectors and Mueller matrices, always *derived* from amplitudes:
//! M_ij = 1/2 tr(sigma_i J sigma_j J^dagger).
use crate::math::*;
pub type Jones = [[C64; 2]; 2];
pub type Stokes = [f64; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mueller(pub [[f64; 4]; 4]);

/// S = <E^dagger sigma E>, S3 = 2 Im(Ex* Ey), basis (x, y = d x x).
pub fn stokes_of(ex: C64, ey: C64) -> Stokes {
    let c = ex.conj() * ey;
    [ex.norm_sqr() + ey.norm_sqr(), ex.norm_sqr() - ey.norm_sqr(), 2.0 * c.re, 2.0 * c.im]
}

impl Mueller {
    pub const ID: Mueller =
        Mueller([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]);
    pub fn depolarizer(a: f64) -> Mueller {
        let mut m = [[0.0; 4]; 4];
        m[0][0] = a;
        Mueller(m)
    }
    pub fn from_jones(j: &Jones) -> Mueller {
        // Columns: response to each of the four Pauli "input coherencies".
        let o = C64::from(1.0);
        let z = C64::from(0.0);
        let sig = [[[o, z], [z, o]], [[o, z], [z, -o]], [[z, o], [o, z]], [[z, -I], [I, z]]];
        let mul = |a: &Jones, b: &Jones| -> Jones {
            std::array::from_fn(|i| std::array::from_fn(|k| a[i][0] * b[0][k] + a[i][1] * b[1][k]))
        };
        let jd: Jones = [[j[0][0].conj(), j[1][0].conj()], [j[0][1].conj(), j[1][1].conj()]];
        let mut m = [[0.0; 4]; 4];
        for q in 0..4 {
            let c = mul(&mul(j, &sig[q]), &jd);
            for p in 0..4 {
                let t = mul(&sig[p], &c);
                m[p][q] = 0.5 * (t[0][0] + t[1][1]).re;
            }
        }
        Mueller(m)
    }
    /// Closed form of from_jones for diag(a, b).
    pub fn diag(a: C64, b: C64) -> Mueller {
        let (p, q) = (0.5 * (a.norm_sqr() + b.norm_sqr()), 0.5 * (a.norm_sqr() - b.norm_sqr()));
        let c = a.conj() * b;
        Mueller([[p, q, 0., 0.], [q, p, 0., 0.], [0., 0., c.re, -c.im], [0., 0., c.im, c.re]])
    }
    /// Re-expresses a Stokes vector in the frame rotated by angle a (x toward y).
    pub fn rotation(a: f64) -> Mueller {
        let (s, c) = (2.0 * a).sin_cos();
        Mueller([[1., 0., 0., 0.], [0., c, s, 0.], [0., -s, c, 0.], [0., 0., 0., 1.]])
    }
    /// Change of frame for light travelling along d, from x-axis `a` to `b`.
    pub fn frame(d: V3, a: V3, b: V3) -> Mueller {
        Mueller::rotation(b.dot(d.cross(a)).atan2(b.dot(a)))
    }
    pub fn mul(&self, o: &Mueller) -> Mueller {
        let mut r = [[0.0; 4]; 4];
        for i in 0..4 {
            for k in 0..4 {
                for j in 0..4 {
                    r[i][j] += self.0[i][k] * o.0[k][j];
                }
            }
        }
        Mueller(r)
    }
    pub fn scale(&self, s: f64) -> Mueller {
        Mueller(self.0.map(|r| r.map(|v| v * s)))
    }
    pub fn ap(&self, s: Stokes) -> Stokes {
        std::array::from_fn(|i| (0..4).map(|j| self.0[i][j] * s[j]).sum())
    }
}
