//! The Stokes path tracer against closed-form radiometry.
use wavepath::film::*;
use wavepath::scene::*;
use wavepath::transport::path;

const MEDIA: &str = r#""media":{"air":{"n":{"constant":1.0}},"glass":{"n":{"constant":1.5}},"mgf2":{"n":{"constant":1.38}},
 "gas":{"n":{"constant":1.0},"particles":{"radius_nm":20,"index":{"constant":1.5},"per_mm3":4e10}}}"#;
fn run(ambient: &str, elements: &str, lights: &str, back: (f64, f64), spp: usize) -> [f64; CH] {
    let s = format!(
        r#"{{{MEDIA},"ambient":"{ambient}","elements":[{elements}],"lights":[{lights}],
        "sensor":{{"z":100,"width":1,"height":1,"nx":16,"ny":16,"medium":"{ambient}"}},
        "aim":{{"front_z":0,"front_radius":1,"back_z":{},"back_radius":{}}}}}"#,
        back.0, back.1
    );
    let im = path::render(&Scene::parse(&s).unwrap(), spp, 7);
    let mut m = [0.0; CH];
    im.px.iter().for_each(|p| (0..CH).for_each(|c| m[c] += p[c] / 256.0));
    m
}
fn rel(a: f64, b: f64, tol: f64) {
    assert!((a / b - 1.0).abs() < tol, "{a} vs {b}");
}
const PANEL: &str = r#"{"quad":{"o":[-500,-500,0],"u":[1000,0,0],"v":[0,1000,0],"material":{"emitter":[{"constant":1},100]}}}"#;

#[test]
fn irradiance_of_a_uniform_panel_and_malus_law() {
    // Disc of luminance L and half angle theta: E = pi L sin^2 theta.
    let e = |x: &str| run("air", &format!("{PANEL}{x}"), "", (50.0, 5.0), 256);
    let open = e("");
    rel(open[1], std::f64::consts::PI * 100.0 * (25.0 / (2500.0 + 25.0)), 5e-3);
    let pol = |z: f64, a: f64| {
        format!(
            r#",{{"quad":{{"o":[-90,-90,{z}],"u":[180,0,0],"v":[0,180,0],"material":{{"polarizer":[{},{},0]}}}}}}"#,
            a.to_radians().cos(),
            a.to_radians().sin()
        )
    };
    let one = e(&pol(60.0, 0.0));
    rel(one[1], 0.5 * open[1], 5e-3);
    rel(one[3], one[1], 5e-3); // fully polarised along x
    let two = e(&(pol(60.0, 0.0) + &pol(70.0, 60.0)));
    rel(two[1], 0.5 * open[1] * 0.25, 1e-2);
    // Crossed pair opened by a third one between: 1/8, not 0.
    let three = e(&(pol(60.0, 0.0) + &pol(70.0, 45.0) + &pol(80.0, 90.0)));
    rel(three[1], open[1] / 8.0, 1e-2);
}

#[test]
fn closed_cavity_is_uniform_regardless_of_contents() {
    // Everything visible has radiance L, so a lossless coated ball is invisible.
    let shell = r#"{"sphere":{"c":[0,0,50],"r":400,"inside":"air","outside":"air","material":{"emitter":[{"constant":1},100]}}}"#;
    let ball = r#",{"sphere":{"c":[0,0,50],"r":20,"inside":"glass","outside":"air","material":{"interface":[["mgf2",99.6]]}}}"#;
    let (a, b) = (run("air", shell, "", (60.0, 8.0), 256), run("air", &format!("{shell}{ball}"), "", (60.0, 8.0), 512));
    rel(b[1], a[1], 5e-3);
    assert!(b[3].abs() < 5e-3 * b[1], "spurious polarisation {}", b[3] / b[1]);
}

#[test]
fn rayleigh_sky_is_blue_and_polarised_at_right_angles() {
    // Lamp far to the side along +x, looking along z: S1 = |Ex|^2-|Ey|^2 < 0.
    let lamp = r#"{"position":[1e4,0,50],"candela":1e12,"spectrum":{"constant":1}}"#;
    // Optically thin all the way to the lamp, so that single scattering dominates.
    let wall = r#"{"quad":{"o":[-50,-50,0],"u":[100,0,0],"v":[0,100,0],"material":"absorber"}}"#;
    let g = run("gas", wall, "", (60.0, 0.5), 4);
    assert_eq!(g[1], 0.0);
    let s = format!(
        r#"{{{},"ambient":"gas","elements":[{wall}],"lights":[{lamp}],
        "sensor":{{"z":100,"width":1,"height":1,"nx":16,"ny":16,"medium":"gas"}},
        "aim":{{"front_z":0,"front_radius":1,"back_z":60,"back_radius":0.5}}}}"#,
        MEDIA.replace("4e10", "1e4")
    );
    let im = path::render(&Scene::parse(&s).unwrap(), 256, 7);
    let mut m = [0.0; CH];
    im.px.iter().for_each(|p| (0..CH).for_each(|c| m[c] += p[c]));
    assert!(m[3] / m[1] < -0.97, "polarisation {}", m[3] / m[1]);
    assert!(m[2] > 1.5 * m[1], "not blue: {:?}", m);
}
