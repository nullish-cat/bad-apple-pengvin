//! Renders single moments without the game: `preview FILM OUT_DIR WIDTH HEIGHT MODE FRAME...`
//! where MODE is `film` or `stage:YAW:PITCH`. Writes PPM files; `bench` as MODE times the frames.
use bad_apple_3d::{film::Film, gpu::{Gpu, Shown}, view::{Eye, Stage}};
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let t = Instant::now();
    let film = Film::load(a[1].as_ref())?;
    let load = t.elapsed();
    let mut gpu = Gpu::new(&film)?;
    eprintln!("load {load:?}, card {} {:?}", gpu.name, t.elapsed());
    let size: [u32; 2] = [a[3].parse().unwrap(), a[4].parse().unwrap()];
    let aspect = size[0] as f32 / size[1] as f32;
    let mode: Vec<&str> = a[5].split(':').collect();
    let num = |i: usize, or: f32| mode.get(i).and_then(|v| v.parse().ok()).unwrap_or(or);
    let stage = || {
        let (yaw, pitch) = (num(1, 35.0).to_radians(), num(2, 12.0).to_radians());
        let c = [0.0, 0.0, -0.27];
        let r = 1.75;
        let at = [c[0] + r * yaw.sin() * pitch.cos(), r * pitch.sin(), c[2] + r * yaw.cos() * pitch.cos()];
        let mut s = Stage::placed(&Eye::looking(at, c, [0.0, 1.0, 0.0], 0.62), aspect, [0.0; 3], 1.0, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        s.sky = [0.10, 0.11, 0.15, 1.0];
        s
    };
    if mode[0] == "bench" {
        let stage = (mode.len() > 1).then(stage);
        let mut all = Vec::new();
        for f in (1..=film.frames()).step_by(a[6].parse().unwrap()) {
            let t = Instant::now();
            gpu.render(&film, f64::from(f - 1) / 60.0, size, stage.as_ref().map_or(Shown::Film, Shown::Stage))?;
            all.push((t.elapsed().as_secs_f64() * 1e3, f));
        }
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let at = |q: f64| all[((all.len() - 1) as f64 * q) as usize];
        println!("{} frames: mean {:.2} ms, median {:.2}, 95% {:.2}, 99% {:.2}, worst {:?}", all.len(),
            all.iter().map(|v| v.0).sum::<f64>() / all.len() as f64, at(0.5).0, at(0.95).0, at(0.99).0, at(1.0));
        return Ok(());
    }
    for f in &a[6..] {
        let frame: i32 = f.parse().unwrap();
        let s = stage();
        let shown = if mode[0] == "film" { Shown::Film } else { Shown::Stage(&s) };
        let px = gpu.render(&film, f64::from(frame - 1) / 60.0, size, shown)?;
        let mut out = format!("P6\n{} {}\n255\n", size[0], size[1]).into_bytes();
        out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(format!("{}/{frame:05}.ppm", a[2]), out).map_err(|e| e.to_string())?;
    }
    Ok(())
}
