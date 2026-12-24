use crate::math::*;
use crate::physics::interface::*;
use crate::scene::*;

/// A piece of wavefront: position, direction, field for two orthogonal input
/// polarisations, and optical path length.  |e|^2 is the *power* of the tube
/// (flux normalisation), so refraction needs no extra solid-angle factors.
#[derive(Clone, Copy, Debug)]
pub struct Carrier {
    pub p: V3,
    pub d: V3,
    pub e: [CV3; 2],
    pub opl: f64,
    pub med: usize,
    /// Largest normalised distance from the axis at any rim met so far.
    pub rim: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Event {
    Transmit(usize),
    Reflect(usize),
    /// Crossing of a thin screen.
    Cross(usize),
}

impl Carrier {
    pub fn launch(p: V3, d: V3, med: usize) -> Carrier {
        let a = d.perp();
        // Transport of the lab x axis, so neighbouring rays share a frame.
        let x = v3(1., 0., 0.);
        let a = if d.x.abs() < 0.9 { (x - d * x.dot(d)).unit() } else { a };
        Carrier { p, d, e: [CV3::real(a), CV3::real(d.cross(a))], opl: 0.0, med, rim: 0.0 }
    }
    pub fn power(&self) -> f64 {
        0.5 * (self.e[0].norm2() + self.e[1].norm2())
    }
    pub fn advance(&mut self, t: f64, sp: &Spectral) {
        self.p = self.p + self.d * t;
        self.opl += t * sp.n[self.med].re;
        // Absorption, plus light scattered out of the coherent beam.
        let a = sp.absorb[self.med] + sp.phase[self.med].as_ref().map_or(0.0, |p| p.0);
        if a > 0.0 {
            let f = (-0.5 * a * t).exp();
            self.e = self.e.map(|e| e * f);
        }
    }
    /// Scatter off object `i` at a hit already advanced to. False if the
    /// requested branch does not exist (total reflection, opaque medium).
    pub fn interact(&mut self, sc: &Scene, sp: &Spectral, i: usize, n: V3, reflect_it: bool) -> bool {
        let o = &sc.objects[i];
        match &o.material {
            Material::Interface(_) => {
                let from_pos = self.d.dot(n) < 0.0;
                let nf = if from_pos { n } else { -n };
                let (m1, m2) = if from_pos { (o.pos, o.neg) } else { (o.neg, o.pos) };
                let films = if from_pos { &sp.films_rev[i] } else { &sp.films_fwd[i] };
                let a = amplitudes(sp.n[m1].re, sp.n[m2], films, -self.d.dot(nf), sp.nm);
                let s = s_axis(self.d, nf);
                let (d2, x, y) = if reflect_it {
                    (reflect(self.d, nf), a.rs, a.rp)
                } else {
                    let Some(ct) = a.cos_t else { return false };
                    self.med = m2;
                    (refract(self.d, nf, sp.n[m1].re / sp.n[m2].re, ct), a.ts, a.tp)
                };
                self.e = self.e.map(|e| turn(e, s, self.d, d2, x, y));
                self.d = d2;
                true
            }
            Material::Polarizer(ax) => {
                if reflect_it {
                    return false;
                }
                let t = (*ax - self.d * ax.dot(self.d)).unit();
                self.e = self.e.map(|e| CV3::along(t, e.dot_real(t)));
                true
            }
            Material::Screen(_) => !reflect_it,
            _ => false,
        }
    }
}

/// Follows a prescribed event sequence on analytically continued surfaces.
/// `on_cross` receives (position in sequence, carrier) at every screen.
/// Returns the carrier on the sensor plane.
pub fn follow(
    sc: &Scene,
    sp: &Spectral,
    mut c: Carrier,
    seq: &[Event],
    mut on_cross: impl FnMut(usize, &Carrier),
) -> Option<Carrier> {
    for (j, ev) in seq.iter().enumerate() {
        let (i, refl) = match *ev {
            Event::Transmit(i) | Event::Cross(i) => (i, false),
            Event::Reflect(i) => (i, true),
        };
        let sh = &sc.objects[i].shape;
        let h = sh.hit_extended(c.p, c.d)?;
        c.advance(h.t, sp);
        c.rim = c.rim.max(sh.rim(h.p));
        if !c.interact(sc, sp, i, h.n, refl) {
            return None;
        }
        if let Event::Cross(_) = ev {
            on_cross(j, &c);
        }
    }
    let t = (sc.sensor.z - c.p.z) / c.d.z;
    if !(t > 0.0) || !t.is_finite() {
        return None;
    }
    c.advance(t, sp);
    Some(c)
}
