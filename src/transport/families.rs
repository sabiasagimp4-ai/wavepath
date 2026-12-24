//! Discovery of path families.  Rays are thrown from the source and at every
//! interface *randomly* reflect or refract.  Whatever reaches the sensor is
//! grouped by its event sequence.  "The image", "a ghost" or "a Purkinje
//! reflection" are therefore results of a random walk, never inputs.
use super::carrier::*;
use crate::math::*;
use crate::scene::*;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Debug)]
pub struct Family {
    pub seq: Vec<Event>,
    /// Power reaching the sensor plane, relative to power entering the aim disc.
    pub power: f64,
    /// Launch-disc coordinates of some members.
    pub seeds: Vec<P2>,
}
impl Family {
    pub fn reflections(&self) -> usize {
        self.seq.iter().filter(|e| matches!(e, Event::Reflect(_))).count()
    }
    pub fn label(&self, sc: &Scene) -> String {
        let r: Vec<_> = self
            .seq
            .iter()
            .filter_map(|e| if let Event::Reflect(i) = e { Some(sc.objects[*i].name.clone()) } else { None })
            .collect();
        if r.is_empty() { "direct".into() } else { format!("R[{}]", r.join(",")) }
    }
}

/// Is p inside the projection of a fibre segment?
pub fn in_capsule(s: &(V3, V3, f64), p: P2) -> bool {
    let (ax, ay, bx, by) = (s.0.x, s.0.y, s.1.x - s.0.x, s.1.y - s.0.y);
    let (px, py) = (p[0] - ax, p[1] - ay);
    let t = ((px * bx + py * by) / (bx * bx + by * by).max(1e-30)).clamp(0.0, 1.0);
    (px - t * bx).hypot(py - t * by) < s.2
}

/// Point on the launch disc -> ray from the source.
pub fn launch(sc: &Scene, src: V3, u: P2) -> Carrier {
    let q = v3(u[0], u[1], sc.aim.front_z);
    Carrier::launch(q, (q - src).unit(), sc.ambient)
}

pub fn nearest(sc: &Scene, o: V3, d: V3, wave: bool) -> Option<(usize, Hit)> {
    let mut best: Option<(usize, Hit)> = None;
    for i in sc.groups.iter().filter(|k| k.range.len() < 2 || hit_ball(k.ball.0, k.ball.1, o, d)).flat_map(|k| k.range.clone()) {
        let ob = &sc.objects[i];
        if ob.wave_only != wave && (ob.wave_only || matches!(ob.shape, Shape::Fibers(_))) {
            continue;
        }
        if let Some(h) = ob.shape.hit(o, d, 1e-7) {
            if best.as_ref().is_none_or(|b| h.t < b.1.t) {
                best = Some((i, h));
            }
        }
    }
    best
}

const P_REFLECT: f64 = 0.2;
const MAX_EVENTS: usize = 96;

/// Random walk with wave-only slices standing in for the bodies they slice.
/// Unless `block`, hair and lids do not stop the walk: whether light gets past
/// them is for the wave integrator to decide.
fn walk(sc: &Scene, sp: &Spectral, src: V3, u: P2, g: &mut Rng, block: bool) -> Option<(Vec<Event>, f64, Carrier)> {
    let mut c = launch(sc, src, u);
    let mut seq = vec![];
    let mut w = 1.0;
    for _ in 0..MAX_EVENTS {
        let ts = (sc.sensor.z - c.p.z) / c.d.z;
        let h = nearest(sc, c.p, c.d, true);
        if ts > 0.0 && h.as_ref().is_none_or(|h| h.1.t > ts) {
            c.advance(ts, sp);
            let q = c.p;
            let s = &sc.sensor;
            let inside = (q.x - s.center[0]).abs() < 0.5 * s.width && (q.y - s.center[1]).abs() < 0.5 * s.height;
            return inside.then(|| (seq, w, c));
        }
        let (i, h) = h?;
        c.advance(h.t, sp);
        match &sc.objects[i].material {
            Material::Interface(_) => {
                let r = g.f() < P_REFLECT;
                if !c.interact(sc, sp, i, h.n, r) {
                    return None;
                }
                w /= if r { P_REFLECT } else { 1.0 - P_REFLECT };
                seq.push(if r { Event::Reflect(i) } else { Event::Transmit(i) });
            }
            Material::Polarizer(_) => {
                c.interact(sc, sp, i, h.n, false);
                seq.push(Event::Transmit(i));
            }
            Material::Screen(s) => {
                let p = [h.p.x, h.p.y];
                if (block || s.is_opaque_plate()) && s.clearance(p) < 0.0 {
                    return None;
                }
                if let (true, Screen::Hair { segs, .. }) = (block, s) {
                    if segs.iter().any(|s| in_capsule(s, p)) {
                        return None;
                    }
                }
                seq.push(Event::Cross(i));
            }
            _ => return None,
        }
    }
    None
}

pub fn discover(sc: &Scene, src: V3, nm: f64, n: usize, floor: f64) -> Vec<Family> {
    let sp = sc.at(nm);
    let chunks = 64;
    let mut map: BTreeMap<Vec<Event>, (f64, Vec<P2>)> = BTreeMap::new();
    let parts: Vec<_> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let mut g = Rng::new(0x5eed + c as u64);
            let mut m: BTreeMap<Vec<Event>, (f64, Vec<P2>)> = BTreeMap::new();
            for _ in 0..n / chunks {
                let u = g.disk().map(|x| x * sc.aim.front_radius);
                if let Some((s, w, c)) = walk(sc, &sp, src, u, &mut g, false) {
                    let e = m.entry(s).or_default();
                    e.0 += w * c.power();
                    if e.1.len() < 64 {
                        e.1.push(u);
                    }
                }
            }
            m
        })
        .collect();
    for p in parts {
        for (s, (w, u)) in p {
            let e = map.entry(s).or_default();
            e.0 += w;
            e.1.extend(u);
        }
    }
    let norm = 1.0 / n as f64;
    let mut f: Vec<_> = map
        .into_iter()
        .map(|(seq, (w, seeds))| Family { seq, power: w * norm, seeds })
        .filter(|f| f.power > floor)
        .collect();
    f.sort_by(|a, b| b.power.total_cmp(&a.power));
    f
}

/// Ray-limit light carried by every family *not* in `known`: the long tail of
/// multiple reflections, too weak to follow one by one but not negligible in
/// sum.  Calls back with (detector position, weight, carrier).
pub fn tail(sc: &Scene, sp: &Spectral, src: V3, n: usize, seed: u64, known: &HashSet<Vec<Event>>) -> Vec<(P2, f64, Carrier)> {
    let area = PI * sc.aim.front_radius.powi(2);
    (0..64u64)
        .into_par_iter()
        .flat_map_iter(|c| {
            let mut g = Rng::new(seed ^ (c << 40));
            let mut v = vec![];
            for _ in 0..n / 64 {
                let u = g.disk().map(|x| x * sc.aim.front_radius);
                if let Some((s, w, c)) = walk(sc, sp, src, u, &mut g, true) {
                    if !known.contains(&s) {
                        let q = launch(sc, src, u);
                        let r2 = (q.p - src).dot(q.p - src);
                        v.push(([c.p.x, c.p.y], w * q.d.z.abs() / r2 * area / n as f64, c));
                    }
                }
            }
            v
        })
        .collect()
}
