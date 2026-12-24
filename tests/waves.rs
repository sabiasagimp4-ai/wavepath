//! The coherent integrator against exact diffraction theory, and against the
//! ray and Mie limits of the very same scenes.
use wavepath::math::*;
use wavepath::scene::*;
use wavepath::transport::families::*;
use wavepath::wave::integrator::*;
use wavepath::wave::map::Tracer;

const MEDIA: &str = r#""media":{"air":{"n":{"constant":1.0}},"glass":{"n":{"constant":1.5}},"bead":{"n":{"constant":1.2}}},"ambient":"air""#;

/// Irradiance relative to the unobstructed flux density on the launch disc.
struct Mono {
    e: Vec<f64>,
    nx: usize,
    ny: usize,
    rep: Report,
    ray_flux: f64,
}
fn mono(json: &str, nm: f64) -> Mono {
    let sc = Scene::parse(json).unwrap();
    let l = sc.lights[0].position;
    let src = v3(l[0], l[1], l[2]);
    let fam = discover(&sc, src, nm, 100_000, 1e-9);
    assert_eq!(fam[0].reflections(), 0);
    let sp = sc.at(nm);
    let tr = Tracer::new(&sc, &sp, src, &fam[0].seq);
    let o = Options::default();
    let lat = Lattice::new(&sc.sensor, 1, [0.5, 0.5]);
    let (p, rep) = coherent(&tr, &fam[0].seeds, &lat, true, &o).unwrap();
    let r = (src.z - sc.aim.front_z).abs();
    let (nx, ny) = (sc.sensor.nx, sc.sensor.ny);
    let mut e = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (x, y) = (i as i64 - p.i0[0], j as i64 - p.i0[1]);
            e[j * nx + i] = p.s[y as usize * p.n[0] + x as usize][0] as f64 * r * r;
        }
    }
    let mut im = vec![[0.0; 4]; nx * ny];
    let ray = incoherent(&tr, &fam[0].seeds, 400_000, 5, &mut im);
    Mono { e, nx, ny, rep: Report { flux: rep.flux * r * r, ..rep }, ray_flux: ray.flux * r * r }
}
fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b} (tol {tol})");
}
fn stack(rows: &str, extra: &str) -> String {
    format!(r#"{{{MEDIA},"elements":[{{"stack":{{"z0":0,"medium":"air","rows":[{rows}]}}}}],{extra}}}"#)
}
fn sensor(z: f64, w: f64, n: usize, med: &str) -> String {
    format!(r#""sensor":{{"z":{z},"width":{w},"height":{w},"nx":{n},"ny":{n},"medium":"{med}"}}"#)
}
fn light(z: f64) -> String {
    format!(r#""lights":[{{"position":[0,0,{z}],"candela":1,"spectrum":{{"constant":1}}}}]"#)
}
const AIM: &str = r#""aim":{"front_z":-0.001,"front_radius":1.5,"back_z":0.0,"back_radius":1}"#;

#[test]
fn fresnel_zones_on_the_axis_of_a_hole() {
    // Exact on-axis Fresnel result: I/I0' = 4 sin^2(pi N / 2).
    let (r0, z, a, nm) = (800.0, 150.0, 0.5, 550.0);
    let s = stack(
        &format!(r#"{{"screen":{{"pupil":{{"radius":{a}}}}},"t":1,"d":4}}"#),
        &format!("{},{},{AIM}", light(-r0), sensor(z, 2.0, 201, "air")),
    );
    for nm in [nm, 480.0, 633.0] {
        let m = mono(&s, nm);
        let n = a * a / (nm * 1e-6) * (1.0 / r0 + 1.0 / z);
        let want = 4.0 * (PI * n / 2.0).sin().powi(2) * (r0 / (r0 + z)).powi(2);
        close(m.e[100 * m.nx + 100], want, 0.04, "on-axis irradiance");
        close(m.rep.flux / m.ray_flux, 1.0, 0.01, "energy");
    }
}

#[test]
fn stigmatic_surface_gives_the_airy_pattern() {
    // Ellipsoid k = -1/n^2 focuses a collimated beam perfectly in glass.
    let (a, r) = (1.0, 20.0);
    let f = 1.5 * r / 0.5;
    let s = stack(
        &format!(
            r#"{{"screen":{{"pupil":{{"radius":{a}}}}},"t":1,"d":4}},{{"r":{r},"k":{},"t":{f},"d":6,"n":"glass"}}"#,
            -1.0 / 2.25
        ),
        &format!("{},{},{AIM}", light(-1e6), sensor(1.0 + f, 0.2, 401, "glass")),
    );
    let nm = 550.0;
    let m = mono(&s, nm);
    let lam = nm * 1e-6;
    let c = 200;
    let peak = m.e[c * m.nx + c];
    // E0 (pi a^2)^2 n^2 / (lambda f)^2 times Fresnel transmission 0.96.
    let want = 0.96 * (PI * a * a * 1.5 / (lam * f)).powi(2);
    close(peak / want, 1.0, 0.01, "Strehl");
    let j1 = |x: f64| {
        let n = 2000;
        (0..n).map(|i| PI * (i as f64 + 0.5) / n as f64).map(|t| (t - x * t.sin()).cos()).sum::<f64>() / n as f64
    };
    for i in [5usize, 10, 20, 30, 45, 60, 90] {
        let v = 2.0 * PI * a * 1.5 * (i as f64 * 0.2 / 401.0) / (lam * f);
        close(m.e[c * m.nx + c + i] / peak, (2.0 * j1(v) / v).powi(2), 1.5e-3, "Airy profile");
    }
    close(m.rep.flux / m.ray_flux, 1.0, 0.01, "energy");
}

fn slits(extra: &str) -> String {
    stack(
        &format!(r#"{{"screen":{{"slits":[[-0.2,0.05,0.6],[0.2,0.05,0.6]]}},"t":30,"d":4}}{extra}"#),
        &format!("{},{},{AIM}", light(-1e5), sensor(400.0, 4.0, 401, "air")),
    )
}
#[test]
fn double_slit_and_plane_by_plane_propagation() {
    let nm = 600.0;
    let m = mono(&slits(""), nm);
    let mid = 200 * m.nx;
    let row = &m.e[mid..mid + m.nx];
    // Fringe period lambda z / s = 0.6 mm: dark at 0.3, bright at 0.6.
    let at = |x: f64| row[(200.0 + x * 401.0 / 4.0).round() as usize];
    assert!(at(0.3) < 0.02 * at(0.0), "dark fringe {} {}", at(0.3), at(0.0));
    assert!(at(0.6) > 0.8 * at(0.0));
    // The same field carried through an extra, perfectly flat liquid film.
    let q = mono(&slits(r#",{"screen":{"ripple":{"rms_nm":0,"corr":1,"liquid":"bead","seed":1}},"t":1,"d":4}"#), nm);
    assert_eq!(q.rep.why, "chain");
    let top = at(0.0);
    let err = (m.e.iter().zip(&q.e).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / m.e.len() as f64).sqrt();
    assert!(err < 0.01 * top, "rms difference {err} of {top}");
    assert_eq!(m.ny, q.ny);
}

#[test]
fn many_beads_average_to_mie_scattering() {
    // Random spheres in front of a perfect lens: the speckle averages to the
    // Mie cross-section, though only fields are added.
    let (a, r, nm) = (1.0, 20.0, 550.0);
    let f = 1.5 * r / 0.5;
    let (rad, dens) = (3000.0, 2000.0);
    let scene = |dens: f64| stack(
        &format!(
            r#"{{"screen":{{"pupil":{{"radius":{a}}}}},"t":0.5,"d":4}},
               {{"screen":{{"spheres":{{"radius_nm":{rad},"index":"bead","per_mm2":{dens},"seed":4}}}},"t":0.5,"d":4}},
               {{"r":{r},"k":{},"t":{f},"d":6,"n":"glass"}}"#,
            -1.0 / 2.25
        ),
        &format!("{},{},{AIM}", light(-1e6), sensor(1.0 + f, 8.0, 801, "glass")),
    );
    let m = mono(&scene(dens), nm);
    // The hole itself diffracts too; random phases make the two add in power.
    let bare = mono(&scene(0.0), nm);
    let mie = wavepath::physics::mie::Mie::new(2.0 * PI * rad / nm, C64::from(1.2));
    let k = 2.0 * PI / (nm * 1e-6);
    let tau = mie.q_ext * PI * (rad * 1e-6_f64).powi(2) * dens;
    for (lo, hi) in [(0.6, 0.9), (1.2, 1.6), (2.0, 2.4), (3.0, 3.4)] {
        let (mut sum, mut want, mut n) = (0.0, 0.0, 0.0);
        for j in 0..801 {
            for i in 0..801 {
                let p = 8.0 / 801.0 * ((i as f64 - 400.0).hypot(j as f64 - 400.0));
                if p > lo && p < hi {
                    let th = (1.5 * p / f).asin();
                    let (s1, s2) = mie.s(th.cos());
                    let ds = 0.5 * (s1.norm_sqr() + s2.norm_sqr()) / (k * k);
                    want += 0.96 * PI * a * a * dens * ds * (1.5 / f).powi(2);
                    want += bare.e[j * 801 + i] * (1.0 - tau);
                    sum += m.e[j * 801 + i];
                    n += 1.0;
                }
            }
        }
        println!("tau {tau:.3} ring {lo}-{hi}: wave/Mie = {} ({n} samples)", sum / want);
        close(sum / want, 1.0, 0.03, "scattered irradiance");
    }
}

/// Every reflection of a real lens, wave against ray: averaged over a
/// few fringes the two must agree.  Families whose wavefront folds have to be
/// refused by `coherent`; if they are not, this fails at the fold.
#[test]
fn ghosts_of_a_real_lens_average_to_their_ray_images() {
    let mut sc = Scene::load(concat!(env!("CARGO_MANIFEST_DIR"), "/scenes/lens_uncoated.json")).unwrap();
    (sc.sensor.nx, sc.sensor.ny) = (450, 300);
    let (nx, ny) = (sc.sensor.nx, sc.sensor.ny);
    let l = sc.lights[0].position;
    let src = v3(l[0], l[1], l[2]);
    let fam = discover(&sc, src, 550.0, 500_000, 1e-9);
    let sp = sc.at(550.0);
    let lat = Lattice::new(&sc.sensor, 1, [0.5, 0.5]);
    let o = Options { max_n: 6000, ..Options::default() };
    let mut waves = 0;
    for f in fam.iter().filter(|f| f.reflections() == 2).take(16) {
        let tr = Tracer::new(&sc, &sp, src, &f.seq);
        let Ok((p, rep)) = coherent(&tr, &f.seeds, &lat, false, &o) else { continue };
        if rep.fringe < 1.5 * lat.step[0] {
            continue; // nearly focused: diffraction rightly dominates
        }
        waves += 1;
        let mut im = vec![[0.0; 4]; nx * ny];
        incoherent(&tr, &f.seeds, 400_000, 3, &mut im);
        let mut wave = vec![0.0; nx * ny];
        for (i, v) in wave.iter_mut().enumerate() {
            let (x, y) = ((i % nx) as i64 - p.i0[0], (i / nx) as i64 - p.i0[1]);
            if x >= 0 && y >= 0 && x < p.n[0] as i64 && y < p.n[1] as i64 {
                *v = p.s[y as usize * p.n[0] + x as usize][0] as f64;
            }
        }
        let ray: Vec<f64> = im.iter().map(|v| v[0]).collect();
        // Averages over squares two fringes wide must agree.
        let r = (rep.fringe / lat.step[0]).round().max(1.0) as i64;
        let smooth = |a: &[f64], dx: i64, dy: i64| -> Vec<f64> {
            (0..nx * ny)
                .map(|i| {
                    let (x, y) = ((i % nx) as i64, (i / nx) as i64);
                    let at = |k: i64| {
                        let (x, y) = (x + k * dx, y + k * dy);
                        if x >= 0 && y >= 0 && x < nx as i64 && y < ny as i64 { a[y as usize * nx + x as usize] } else { 0.0 }
                    };
                    (-r..=r).map(at).sum::<f64>() / (2 * r + 1) as f64
                })
                .collect()
        };
        let [a, b] = [&wave, &ray].map(|v| smooth(&smooth(v, 1, 0), 0, 1));
        let peak = b.iter().fold(0.0f64, |m, &v| m.max(v));
        let worst = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / peak;
        println!("{} fringe {r} px  worst {worst:.3}", f.label(&sc));
        assert!(worst < 0.15, "{}: off by {worst:.2} of the peak", f.label(&sc));
    }
    assert!(waves >= 5, "only {waves} families followed as waves");
}
