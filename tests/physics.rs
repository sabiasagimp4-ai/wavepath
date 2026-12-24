//! Laws of matter against textbook values.
use wavepath::math::*;
use wavepath::physics::{interface::*, medium::*, mie::*, polarization::*};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}
fn c(x: f64) -> C64 {
    C64::from(x)
}

#[test]
fn fresnel_normal_brewster_and_total_reflection() {
    let a = amplitudes(1.0, c(1.5), &[], 1.0, 550.0);
    close(a.rs.re, -0.2, 1e-12); // half-wave loss
    close(a.rs.norm_sqr() + a.ts.norm_sqr(), 1.0, 1e-12);
    let b = (1.5f64).atan().cos();
    assert!(amplitudes(1.0, c(1.5), &[], b, 550.0).rp.norm() < 1e-12);
    let t = amplitudes(1.5, c(1.0), &[], 0.5, 550.0);
    assert!(t.cos_t.is_none());
    close(t.rs.norm(), 1.0, 1e-12);
    close(t.rp.norm(), 1.0, 1e-12);
    // Phase difference between s and p under TIR (Fresnel rhomb formula).
    let (ci, si) = (0.5f64, 0.75f64.sqrt());
    let want = 2.0 * (ci * (si * si - 1.0 / 2.25).sqrt() / (si * si)).atan();
    let got = (t.rp / t.rs).arg().abs();
    // r_p here is referred to p = d x s, which adds pi at reflection.
    close((PI - got).abs().min(got), want, 1e-9);
}

#[test]
fn films_conserve_energy_and_obey_reciprocity() {
    let st = [(c(1.38), 99.6), (c(2.1), 60.0), (c(1.46), 210.0)];
    let rev: Vec<_> = st.iter().rev().copied().collect();
    for i in 1..40 {
        let ci = i as f64 / 40.0;
        let a = amplitudes(1.0, c(1.6), &st, ci, 480.0);
        close(a.rs.norm_sqr() + a.ts.norm_sqr(), 1.0, 1e-12);
        close(a.rp.norm_sqr() + a.tp.norm_sqr(), 1.0, 1e-12);
        let b = amplitudes(1.6, c(1.0), &rev, a.cos_t.unwrap(), 480.0);
        assert!((a.ts - b.ts).norm() < 1e-12 && (a.tp - b.tp).norm() < 1e-12);
    }
}

#[test]
fn quarter_wave_coating() {
    let a = amplitudes(1.0, c(1.67), &[(c(1.38), 550.0 / 4.0 / 1.38)], 1.0, 550.0);
    close(a.rs.norm_sqr(), ((1.38f64.powi(2) - 1.67) / (1.38f64.powi(2) + 1.67)).powi(2), 1e-12);
}

/// Interference is not a special rule: summing the amplitudes of the zig-zag
/// paths inside a film gives the transfer-matrix result.
#[test]
fn film_equals_sum_over_paths() {
    let (n, d, nm, ci) = (1.45, 430.0, 500.0, 0.8);
    let a = amplitudes(1.0, c(n), &[], ci, nm);
    let ct = a.cos_t.unwrap();
    let b = amplitudes(n, c(1.7), &[], ct, nm);
    let back = amplitudes(n, c(1.0), &[], ct, nm);
    let phase = (I * 2.0 * PI * n * d * ct / nm).exp();
    for (t1, r2, r1, t2, want) in [
        (a.ts, b.rs, back.rs, b.ts, amplitudes(1.0, c(1.7), &[(c(n), d)], ci, nm).ts),
        (a.tp, b.rp, back.rp, b.tp, amplitudes(1.0, c(1.7), &[(c(n), d)], ci, nm).tp),
    ] {
        let mut sum = C64::default();
        let mut w = t1 * phase;
        for _ in 0..60 {
            sum += w * t2;
            w *= r2 * r1 * phase * phase;
        }
        assert!((sum - want).norm() < 1e-12, "{sum} {want}");
    }
}

#[test]
fn mueller_from_jones() {
    let j = [[C64::new(0.3, 0.2), C64::new(-0.1, 0.7)], [C64::new(0.5, 0.0), C64::new(0.2, -0.4)]];
    let m = Mueller::from_jones(&j);
    for (x, y) in [(c(1.), c(0.)), (c(0.6), I * 0.8), (C64::new(0.1, 0.4), C64::new(-0.3, 0.2))] {
        let o = stokes_of(j[0][0] * x + j[0][1] * y, j[1][0] * x + j[1][1] * y);
        let p = m.ap(stokes_of(x, y));
        (0..4).for_each(|i| close(o[i], p[i], 1e-12));
    }
    let (a, b) = (C64::new(0.3, 0.2), C64::new(-0.6, 0.1));
    let (p, q) = (Mueller::from_jones(&[[a, c(0.)], [c(0.), b]]), Mueller::diag(a, b));
    for i in 0..4 {
        (0..4).for_each(|k| close(p.0[i][k], q.0[i][k], 1e-12));
    }
    // Frame rotation agrees with rotating the field.
    let (x, y, t) = (C64::new(0.2, 0.5), C64::new(0.7, -0.1), 0.4f64);
    let r = stokes_of(x * t.cos() + y * t.sin(), y * t.cos() - x * t.sin());
    let s = Mueller::rotation(t).ap(stokes_of(x, y));
    (0..4).for_each(|i| close(r[i], s[i], 1e-12));
}

#[test]
fn mie_reference_values() {
    // Bohren & Huffman, appendix A: x = 3, m = 1.33 + 1e-8 i.
    let m = Mie::new(3.0, C64::new(1.33, 1e-8));
    close(m.q_ext, 1.75339, 2e-5);
    close(m.q_sca, 1.75339, 2e-5);
    // BHMIE sample case: radius 0.525, lambda 0.6328, m = 1.55.
    let m = Mie::new(2.0 * PI * 0.525 / 0.6328, c(1.55));
    close(m.q_ext, 3.10543, 1e-5);
    let (s1, _) = m.s(-1.0);
    close(4.0 / m.x.powi(2) * s1.norm_sqr(), 2.92534, 1e-5);
    // Large spheres, against the same series summed in 420-digit arithmetic.
    close(Mie::new(300.0, c(1.333)).q_ext, 2.0704797519, 1e-9);
    close(Mie::new(1000.0, c(1.333)).q_ext, 2.0228114332, 1e-9);
    // Optical theorem.
    close(4.0 / m.x.powi(2) * m.s(1.0).0.re, m.q_ext, 1e-9);
    // Rayleigh limit: Q = 8/3 x^4 |(m^2-1)/(m^2+2)|^2, fully polarised at 90 deg.
    let x = 0.01;
    let r = Mie::new(x, c(1.5));
    let q: f64 = (2.25 - 1.0) / (2.25 + 2.0);
    close(r.q_sca / (8.0 / 3.0 * x.powi(4) * q * q), 1.0, 1e-3);
    let (a, b) = r.s(0.0);
    assert!(b.norm() < 1e-3 * a.norm());
}

#[test]
fn mie_phase_function_is_normalised_and_sampled() {
    let p = MiePhase::new(700.0, 1.40, c(1.46), 550.0);
    let mut g = Rng::new(3);
    let n = 200_000;
    let mean: f64 = (0..n).map(|_| p.sample(g.f())).sum::<f64>() / n as f64;
    let (mut t, mut m) = (0.0, 0.0);
    let k = 200_000;
    for i in 0..k {
        let th = PI * (i as f64 + 0.5) / k as f64;
        let w = p.mueller(th.cos()).0[0][0] * 2.0 * PI * th.sin() * PI / k as f64;
        t += w;
        m += w * th.cos();
    }
    close(t, 1.0, 2e-3);
    close(mean, m, 2e-3);
}

#[test]
fn glass_model_reproduces_catalogue_glass() {
    let bk7 = Dispersion::Sellmeier(
        [1.03961212, 0.231792344, 1.01046945],
        [0.00600069867, 0.0200179144, 103.560653],
    );
    close(bk7.at(587.562), 1.51680, 1e-5);
    let g = Dispersion::Glass { nd: 1.5168, vd: 64.17 };
    for l in [404.7, 435.8, 486.1, 546.1, 656.3, 706.5] {
        close(g.at(l), bk7.at(l), 1.5e-3);
    }
    close((g.at(486.133) - g.at(656.273)) * 64.17, 0.5168, 1e-9);
}
