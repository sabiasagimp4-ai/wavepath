//! The Stokes path tracer against closed-form radiometry.
use wavepath::film::*;
use wavepath::scene::*;
use wavepath::transport::{light, path};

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

fn image(ambient: &str, elements: &str, lights: &str, sensor: &str, aim: &str) -> Scene {
    Scene::parse(&format!(
        r#"{{{MEDIA},"ambient":"{ambient}","elements":[{elements}],"lights":[{lights}],"sensor":{sensor},"aim":{aim}}}"#
    ))
    .unwrap()
}
fn total(im: &Image) -> [f64; CH] {
    let mut m = [0.0; CH];
    im.px.iter().for_each(|p| (0..CH).for_each(|c| m[c] += p[c] / im.px.len() as f64));
    m
}
const EYE: &str = r#"{"z":100,"width":4,"height":4,"nx":4,"ny":4,"medium":"air"}"#;

#[test]
fn wall_lit_by_a_sphere_lamp() {
    // Irradiance from a sphere of luminance L: pi L (R/D)^2 cos; the wall
    // sends back rho E / pi in all directions.
    let wall = r#"{"quad":{"o":[-900,-900,-10],"u":[1800,0,0],"v":[0,1800,0],"material":{"lambert":{"constant":0.5}}}}"#;
    let lamp = r#"{"sphere":{"c":[300,0,390],"r":30,"inside":"air","outside":"air","material":{"emitter":[{"constant":1},1000]}}}"#;
    let sc = image("air", &format!("{wall},{lamp}"), "", EYE, r#"{"front_z":0,"front_radius":1,"back_z":50,"back_radius":1}"#);
    let got = total(&path::render(&sc, 4000, 3))[1];
    let (d2, pi) = (300f64.powi(2) + 400f64.powi(2), std::f64::consts::PI);
    let e = pi * 1000.0 * 900.0 / d2 * (400.0 / d2.sqrt());
    rel(got, 0.5 * e / pi * pi * (1.0 / 2501.0), 1e-2);
}

#[test]
fn point_light_through_glass_agrees_with_a_small_lamp() {
    // A ball lens throws a caustic on a wall. Forward: a point light.
    // Backward: a ball lamp of the same intensity, met by chance.
    // Ball and lamp are outside the field of view: only their light is seen.
    let wall = r#"{"quad":{"o":[-90,-90,-60],"u":[180,0,0],"v":[0,180,0],"material":{"lambert":{"constant":0.5}}}}"#;
    let ball = r#"{"sphere":{"c":[-52,0,-15],"r":12,"inside":"glass","outside":"air","material":{"interface":[]}}}"#;
    let see = r#"{"z":100,"width":40,"height":40,"nx":8,"ny":8,"medium":"air"}"#;
    let aim = r#"{"front_z":40,"front_radius":4,"back_z":40,"back_radius":4}"#;
    let pt = image("air", &format!("{wall},{ball}"), r#"{"position":[-75,0,25],"candela":100,"spectrum":{"constant":1},"radius":0}"#, see, aim);
    // Same lamp, as an emitting ball of radius 5: I = pi R^2 L.
    let l = 100.0 / (std::f64::consts::PI * 25.0) * 1e6;
    let lamp = format!(r#"{{"sphere":{{"c":[-75,0,25],"r":5,"inside":"air","outside":"air","material":{{"emitter":[{{"constant":1}},{l}]}}}}}}"#);
    let em = image("air", &format!("{wall},{ball},{lamp}"), "", see, aim);
    let mut a = light::render(&pt, 6_000_000, 1);
    let caustic = total(&a)[1];
    a.merge(&path::render_part(&pt, 4000, 2, true), 1.0);
    let b = total(&path::render(&em, 100_000, 3))[1];
    let a = total(&a)[1];
    println!("caustic share {:.3}, forward {a:.4e}, by chance {b:.4e}", caustic / a);
    rel(a, b, 2e-2);
    // The big lamp again, now split between the two tracers.
    let mut c = light::render(&em, 3_000_000, 4);
    c.merge(&path::render_part(&em, 4000, 5, true), 1.0);
    println!("emitter split {:.4e}", total(&c)[1]);
    rel(total(&c)[1], b, 2e-2);
}

#[test]
fn smoke_lit_by_a_point_light_forwards_and_backwards() {
    let box_ = r#"{"sphere":{"c":[0,0,0],"r":400,"inside":"thin","outside":"thin","material":{"lambert":{"constant":0.3}}}}"#;
    let s = |m: &str| {
        format!(
            r#"{{{},"ambient":"thin","elements":[{box_}],"lights":[{{"position":[150,20,-20],"candela":100,"spectrum":{{"constant":1}}}}],
            "sensor":{{"z":100,"width":40,"height":40,"nx":4,"ny":4,"medium":"thin"}},
            "aim":{{"front_z":50,"front_radius":4,"back_z":50,"back_radius":4}}}}"#,
            MEDIA.replace(r#""gas""#, m).replace("4e10", "4e6")
        )
    };
    let sc = Scene::parse(&s(r#""thin""#)).unwrap();
    let whole = total(&path::render(&sc, 40_000, 1));
    let mut sum = light::render(&sc, 3_000_000, 2);
    let fwd = total(&sum)[1];
    sum.merge(&path::render_part(&sc, 40_000, 3, true), 1.0);
    let sum = total(&sum);
    println!("light share {:.3}  {:?}  {:?}", fwd / sum[1], whole, sum);
    rel(sum[1], whole[1], 2e-2);
    for i in 3..6 {
        assert!((sum[i] - whole[i]).abs() < 1e-2 * whole[1], "S{}: {} vs {}", i - 2, sum[i], whole[i]);
    }
    // The point light swapped for a ball lamp of equal intensity.
    let l = 100.0 / (std::f64::consts::PI * 25.0) * 1e6;
    let lamp = format!(r#"{box_},{{"sphere":{{"c":[150,20,-20],"r":5,"inside":"thin","outside":"thin","material":{{"emitter":[{{"constant":1}},{l}]}}}}}}"#);
    let j = s(r#""thin""#).replace(box_, &lamp);
    let a = j.find(r#""lights""#).unwrap();
    let b = a + j[a..].find("}}],").unwrap() + 4;
    let ball = total(&path::render(&Scene::parse(&(j[..a].to_string() + &j[b..])).unwrap(), 40_000, 5));
    println!("ball lamp {ball:?}");
    rel(ball[1], whole[1], 2e-2);
}
