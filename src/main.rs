use wavepath::film::Image;
use wavepath::scene::Scene;
use wavepath::{transport::light, transport::path, wave::integrator};

const USAGE: &str = "usage:
  wavepath wave  scene.json out.wp [--lambdas N] [--oversample N] [--geometric] [--max-n N] [--only-reflections K]
  wavepath path  scene.json out.wp [--spp N] [--with-light]   (leaves out what `light` covers)
  wavepath light scene.json out.wp [--paths N] [--waves N] [--samples N] [--lamps] [--geometric]
                                    through glass onto matter and smoke (--lamps: large lamps as waves too)
  wavepath develop out.png a.wp [b.wp ...] [--exposure E] [--log DECADES] [--camera] [--dolp]
  (--res W,H --size W,H --seed N override the scene's detector)";

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| a.iter().any(|x| x == n);
    let opt = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let num = |n: &str, d: f64| -> Result<f64, String> {
        opt(n).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{n}: not a number: {v}")))
    };
    let io = |e: std::io::Error| e.to_string();
    let load = |p: &str| -> Result<Scene, String> {
        let mut s = Scene::load(p)?;
        let pair = |v: String| -> Result<(f64, f64), String> {
            let q: Vec<f64> = v.split(',').filter_map(|x| x.parse().ok()).collect();
            if q.len() == 2 { Ok((q[0], q[1])) } else { Err(format!("expected W,H: {v}")) }
        };
        if let Some(v) = opt("--res") {
            let (w, h) = pair(v)?;
            (s.sensor.nx, s.sensor.ny) = (w as usize, h as usize);
        }
        if let Some(v) = opt("--size") {
            (s.sensor.width, s.sensor.height) = pair(v)?;
        }
        Ok(s)
    };
    match a.first().map(|s| s.as_str()) {
        Some("wave") if a.len() >= 3 => {
            let sc = load(&a[1])?;
            let d = integrator::Options::default();
            let o = integrator::Options {
                lambdas: num("--lambdas", d.lambdas as f64)? as usize,
                oversample: num("--oversample", d.oversample as f64)? as usize,
                max_n: num("--max-n", d.max_n as f64)? as usize,
                discover: num("--discover", d.discover as f64)? as usize,
                splat: num("--splat", d.splat as f64)? as usize,
                walks: num("--walks", d.walks as f64)? as usize,
                floor: num("--floor", d.floor)?,
                seed: num("--seed", 1.0)? as u64,
                geometric: flag("--geometric"),
                only: opt("--only-reflections").and_then(|v| v.parse().ok()),
                rank: opt("--rank").and_then(|v| v.parse().ok()),
                verbose: true,
                ..d
            };
            integrator::render(&sc, &o).save_raw(&a[2]).map_err(io)
        }
        Some("path") if a.len() >= 3 => {
            let sc = load(&a[1])?;
            path::render_part(&sc, num("--spp", 64.0)? as usize, num("--seed", 1.0)? as u64, flag("--with-light")).save_raw(&a[2]).map_err(io)
        }
        Some("light") if a.len() >= 3 => {
            let sc = load(&a[1])?;
            let (n, seed) = (num("--paths", 1e7)? as usize, num("--seed", 1.0)? as u64);
            let im = if flag("--geometric") {
                light::render(&sc, n, seed)
            } else {
                light::render_waves(&sc, n, num("--waves", 350.0)? as usize, num("--samples", 2e5)? as usize, flag("--lamps"), seed, true)
            };
            im.save_raw(&a[2]).map_err(io)
        }
        Some("develop") if a.len() >= 3 => {
            let files: Vec<&String> = a[2..].iter().take_while(|x| !x.starts_with("--")).collect();
            let mut im = Image::load_raw(files[0]).map_err(io)?;
            for f in &files[1..] {
                im.merge(&Image::load_raw(f).map_err(io)?, 1.0);
            }
            let log = opt("--log").and_then(|v| v.parse().ok());
            let mode = if flag("--dolp") { "dolp" } else { "xyz" };
            im.develop(&a[1], num("--exposure", 1.0)?, log, flag("--camera"), mode).map_err(io)
        }
        _ => Err(USAGE.into()),
    }
}
