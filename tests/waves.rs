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

/// The rainbow of a water ball is a caustic with an exact solution.  Every
/// fringe must be in place: the wide ones of the fold, and the fine ones where
/// light reflected by the front meets light that went through.  What error is
/// left must shrink as the ball grows.
#[test]
fn rainbow_of_a_drop_agrees_with_mie_theory() {
    // How the windows happen to lie matters, so average over six layouts.
    let mean = |r: f64| {
        let v: Vec<_> = (1..=6).map(|q| rainbow(r, q)).collect();
        let m = [0, 1].map(|w| (v.iter().map(|a| a[w].0).sum::<f64>() / 6.0, v.iter().map(|a| a[w].1).sum::<f64>() / 6.0));
        println!("r {r}: fold, ripple (rms error, mean ratio) {m:.3?}");
        m
    };
    let (small, large) = (mean(0.5), mean(2.0));
    for (w, tol) in [(0, 0.08), (1, 0.13)] {
        assert!(large[w].0 < tol && (large[w].1 - 1.0).abs() < 0.06);
        assert!(large[w].0 < 0.65 * small[w].0);
    }
}
/// Rms error and mean ratio over the fold and over the fine ripple beside it.
fn rainbow(r: f64, seed: u64) -> [(f64, f64); 2] {
    use wavepath::physics::mie::Mie;
    use wavepath::wave::beams::*;
    let (n, away, far) = (1.333, 1e6 * r, 2e6 * r * r);
    let mid = 141f64.to_radians();
    let (to, side) = (v3(mid.sin(), 0., mid.cos()), v3(mid.cos(), 0., -mid.sin()));
    let half = 0.6 * far;
    let (o, u) = (to * far - side * half - v3(0., half, 0.), side * (2.0 * half));
    let sc = Scene::parse(&format!(
        r#"{{"media":{{"air":{{"n":{{"constant":1}}}},"water":{{"n":{{"constant":{n}}}}}}},"ambient":"air","elements":[
        {{"sphere":{{"c":[0,0,0],"r":{r},"inside":"water","outside":"air","material":{{"interface":[]}}}}}},
        {{"quad":{{"o":[{},{},{}],"u":[{},0,{}],"v":[0,{},0],"material":{{"lambert":{{"constant":1}}}}}}}}],
        "sensor":{{"z":100,"width":1,"height":1,"nx":1,"ny":1,"medium":"air"}},"aim":{{"front_z":0,"front_radius":1,"back_z":0,"back_radius":1}}}}"#,
        o.x, o.y, o.z, u.x, u.z, 2.0 * half
    ))
    .unwrap();
    let sp = sc.at(550.0);
    let src = v3(0., 0., -away);
    let cones = [(v3(0., 0., 1.), (1.0 - (r / away).powi(2)).sqrt())];
    let mut g = Rng::new(seed);
    let cut = plan(&sc, &sp, src, &cones, &|_| 1.0, &mut g).unwrap();
    let w = throw(&sc, &sp, src, &cones, Cut { floor: 1e-5, ..cut }, &|_| 1.0, &mut g);
    let sheet = Sheet::new(w, &sc, &sp, 1000);
    let mie = Mie::new(sp.k * r, n.into());
    // Scattering angles in degrees; the ripple gets finer as 1/r.
    let many = (500.0 * r) as usize;
    [("fold", 135.3, 11.7), ("ripple", 142.7, 0.6)].map(|(_, from, range)| {
        let (mut d, mut e, mut a, mut b) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..many {
            let p = to * far + side * ((from + range * i as f64 / many as f64 - 141.0f64).to_radians().tan() * far);
            let l = p.len();
            let (s1, s2) = mie.s(p.z / l);
            let exact = 0.5 * (s1.norm_sqr() + s2.norm_sqr()) / (sp.k * away * l).powi(2) * (far / l);
            let got = sheet.at(p, -to, 1).0;
            d += (got - exact).powi(2);
            e += exact * exact;
            a += got;
            b += exact;
        }
        ((d / e).sqrt(), a / b)
    })
}

/// Averaged over many fringes, the waves behind a ball lens carry the light to
/// the places where rays carry it.
#[test]
fn caustic_waves_average_to_rays() {
    use wavepath::wave::beams::*;
    let sc = Scene::parse(
        r#"{"media":{"air":{"n":{"constant":1}},"glass":{"n":{"constant":1.5}}},"ambient":"air","elements":[
        {"quad":{"o":[-90,-90,-60],"u":[180,0,0],"v":[0,180,0],"material":{"lambert":{"constant":0.5}}}},
        {"sphere":{"c":[-52,0,-15],"r":12,"inside":"glass","outside":"air","material":{"interface":[]}}}],
        "sensor":{"z":100,"width":1,"height":1,"nx":1,"ny":1,"medium":"air"},"aim":{"front_z":0,"front_radius":1,"back_z":0,"back_radius":1}}"#,
    )
    .unwrap();
    let sp = sc.at(550.0);
    let src = v3(-75., 0., 25.);
    let (c, r) = sc.optics[0];
    let w = c - src;
    let cones = [(w.unit(), (1.0 - (r / w.len()).powi(2)).sqrt())];
    let mut g = Rng::new(3);
    let cut = plan(&sc, &sp, src, &cones, &|_| 1.0, &mut g).unwrap();
    let sheet = Sheet::new(throw(&sc, &sp, src, &cones, cut, &|_| 1.0, &mut g), &sc, &sp, 60_000);
    // Bins of 10 mm along the wall.
    let bin = |p: V3| ((p.x + 90.0) / 10.0) as usize;
    let (mut a, mut b) = ([0.0; 18], [0.0; 18]);
    sheet.rays().for_each(|(p, _, e)| a[bin(p)] += e);
    sheet.sample(&sc, 5).iter().for_each(|l| b[bin(l.p)] += l.power);
    let (ta, tb) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
    println!("waves / rays {:.4}", tb / ta);
    assert!((tb / ta - 1.0).abs() < 0.03);
    for i in 0..18 {
        println!("{:5} {:.3e} {:.3e}", i as f64 * 10.0 - 85.0, a[i], b[i]);
        assert!((a[i] - b[i]).abs() < 0.02 * ta);
    }
}
