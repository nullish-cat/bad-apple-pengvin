//! Bad Apple!! as live 3D geometry.
//!
//! [`film`] holds the scenes (meshes, shape keys, transforms, cameras) and [`gpu`] draws them on a
//! small Vulkan device of the mod's own. A thread here renders one picture ahead of the game's
//! present, which takes it through the host's external overlay. The stage in the world is not an
//! overlay: [`inside`] draws it into the game's own frame while the game records it. [`menu`] is how
//! it is all worked. Nothing is loaded or drawn until the film is started there.

pub mod film;
pub mod gpu;
pub mod inside;
pub mod menu;
pub mod view;

use std::ffi::CStr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use film::Film;
use gpu::{Gpu, Shown};
use inside::{Frame, Inside, Scenery};
use menu::{Act, Menu, Row};
use pengvin_mod::actions::{ActionId, KeyChord};
use pengvin_mod::events::PreUpscaleFrame;
use pengvin_mod::gpu::ExternalOverlayFrame;
use pengvin_mod::hooks::Regs;
use pengvin_mod::input::{Pad, VK_DOWN, VK_F6, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RIGHT, VK_UP};
use pengvin_mod::overlay::Overlay;
use pengvin_mod::title::Scene;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};
use view::{Eye, Stage, V3};

const SLOT: u32 = 0;
const GAIN: f32 = 0.85;
const SOUND_RATE: u32 = 48_000;
const LENGTH: f64 = 219.1;
/// How long the film stays in memory after it was stopped.
const KEPT: Duration = Duration::from_secs(20);
const UP: V3 = [0.0, 0.0, 1.0];
/// Without a script tick for this long the game is paused or loading.
const STALE: Duration = Duration::from_millis(400);

/// How wide the stage in the world is, in metres.
const WIDTHS: [f32; 3] = [6.0, 12.0, 24.0];
/// From the camera, and to its right, in stage widths: the whole stage fits the usual view, beside
/// the player.
const WORLD_AWAY: f32 = 2.08;
const WORLD_ASIDE: f32 = 0.42;
/// From the player's middle down to the feet.
const FEET: f32 = 1.0;
/// Ground this much higher or lower than the player's is a roof or a pit, not where the stage goes.
const LEVEL: f32 = 5.0;
/// Farther than this from the player, after a trip or a load, the stage is set up again.
const WORLD_LEFT: f32 = 200.0;

/// `MISC::_GET_PAUSE_STATE_FLAGS`: more than 0 in the pause menu, behind which scripts go on.
const PAUSE_FLAGS: u64 = 0x720E_1FEE_B8C2_F549;
const LOADING: u64 = 0x6F9A_64F3_8E2B_40A7;
const GROUND: u64 = 0x9CE6_1954_D5D6_3565;

/// Where the title sends a frame to be upscaled, and the function it calls there, from its base on.
const UPSCALE_CALL: usize = 0x028f_03d0;
const UPSCALE: usize = 0x00df_e240;
/// In that call's description: the frame's jitter, and further on its size.
const JITTER_AT: usize = 0x168;
/// How long the game's frames may stay away before the stage is drawn over the picture instead.
const PATIENCE: Duration = Duration::from_millis(1500);
/// And once it has been drawn inside them: the game may stutter that long.
const STUTTER: Duration = Duration::from_secs(4);
/// The jitter and size of the frame the title is about to have upscaled.
static JITTER: Mutex<Option<([f32; 2], [u32; 2])>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
enum View {
    World,
    Film,
    Orbit,
}

impl View {
    const NAMES: [&str; 3] = ["In the world", "The film", "Around the stage"];

    fn of(i: u32) -> Self {
        [Self::World, Self::Film, Self::Orbit][i.min(2) as usize]
    }
}

/// The film's own clock. The sound starts from it, so both keep real time.
#[derive(Clone, Copy)]
struct Clock {
    base: f64,
    since: Option<Instant>,
}

impl Clock {
    fn now(&self) -> f64 {
        self.base + self.since.map_or(0.0, |s| s.elapsed().as_secs_f64())
    }

    fn stop(&mut self) {
        self.base = self.now();
        self.since = None;
    }
}

#[derive(Clone, Copy)]
struct Place {
    /// Under the middle of the stage's opening, on the ground.
    at: V3,
    toward: V3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Play {
    /// Nothing is loaded, drawn or heard: so it is until the menu starts the film.
    Stopped,
    Playing,
    Paused,
}

/// What the script tick last knew.
struct Game {
    ticked: Option<Instant>,
    play: Play,
    /// Nothing is shown, or heard, while this is off: it is stopped, or the game is in a menu.
    live: bool,
    clock: Clock,
    sounding: bool,
    view: View,
    height: u32,
    eye: Option<Eye>,
    place: Option<Place>,
    width: f32,
    orbit: Orbit,
    /// Since when it is shown, and in this view.
    since: Instant,
}

#[derive(Clone, Copy)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    away: f32,
    /// When a key last turned it; some seconds later it moves by itself again.
    touched: Option<Instant>,
}

impl Orbit {
    const START: Self = Self { yaw: 0.0, pitch: 0.12, away: 1.5, touched: None };
}

#[derive(Default)]
struct Picture {
    pixels: Vec<u8>,
    size: [u32; 2],
    generation: u64,
}

#[derive(Default)]
struct Handoff {
    /// Rendered and not yet taken by a present.
    ready: Option<Picture>,
    /// What the host copies from; only the present thread replaces it.
    front: Picture,
    spare: Vec<Picture>,
    output: [u32; 2],
    /// A present took a picture, so the next one may be drawn.
    wanted: bool,
}

/// The game's device, and the size of the frames it has upscaled.
#[derive(Clone, Copy)]
struct Card {
    device: usize,
    physical: usize,
    load: pengvin_mod::events::VkGetDeviceProcAddr,
    size: [u32; 2],
    /// The last time a frame's camera was found.
    at: Instant,
}

/// Why the stage cannot be drawn inside the game's frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
enum Bar {
    None,
    /// PengVIn hands out no frames: no external upscaler is on.
    Upscaler,
    Version,
    Camera,
    /// The renderer refused; the log has its words.
    Refused,
}

impl Bar {
    fn of(i: u32) -> Self {
        [Self::None, Self::Upscaler, Self::Version, Self::Camera, Self::Refused][i.min(4) as usize]
    }

    /// For the player, when the stage is not shown because of it.
    fn text(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Upscaler => "Turn on FSR, DLSS or XeSS to see the stage, or choose another view",
            Self::Version => "Not made for this version of the game: choose another view",
            Self::Camera => "Can't find the game's camera: choose another view",
            Self::Refused => "Can't draw in the game's picture: see the mod's log",
        }
    }
}

struct Shared {
    host: Host,
    dir: PathBuf,
    /// The film and its sound are in memory, and the clock may run.
    ready: AtomicBool,
    sound: Mutex<Vec<f32>>,
    /// The stage's renderer on the game's device. It is only drawn with while this is locked.
    inside: Mutex<Option<Arc<Inside>>>,
    card: Mutex<Option<Card>>,
    /// The stage is being drawn inside the game's frames.
    within: AtomicBool,
    missed: AtomicU32,
    /// The title's own upscaling call is watched, which tells each frame's jitter.
    watched: bool,
    /// The last time the game recorded an upscaling while the stage was to be seen.
    upscaled: Mutex<Option<Instant>>,
    /// The [`Bar`] that keeps the stage out of the game's frames.
    bar: AtomicU32,
    /// The player wants the stage over the picture where it cannot be inside.
    over: AtomicBool,
    game: Mutex<Game>,
    handoff: Mutex<Handoff>,
    wake: Condvar,
    quit: AtomicBool,
    failed: AtomicBool,
}

impl Shared {
    fn log(&self, text: &str) {
        self.host.log(LogLevel::Info, text);
    }

    fn silence(&self, game: &mut Game) {
        if std::mem::take(&mut game.sounding) {
            self.host.audio().stop_clip(SLOT);
        }
    }

    fn bar(&self) -> Bar {
        Bar::of(self.bar.load(Ordering::Acquire))
    }

    /// Notes what keeps the stage out of the game's frames, and says so once.
    fn set_bar(&self, bar: Bar) {
        if self.bar.swap(bar as u32, Ordering::AcqRel) == bar as u32 || bar == Bar::None {
            return;
        }
        let over = self.over.load(Ordering::Acquire);
        self.log(&format!("bad-apple-3d: the stage cannot be inside the world ({bar:?}): {}", if over { "drawn over the picture" } else { "not shown" }));
        if !over {
            self.host.toast(&format!("Bad Apple 3D: {}", bar.text()), 7000);
        }
    }

    /// Whether the film waits because its stage cannot be shown.
    fn waits(&self, view: View) -> bool {
        view == View::World && !self.over.load(Ordering::Acquire) && self.bar() != Bar::None
    }

    /// Whether the picture should be on screen now; stops clock and sound while the game is paused.
    fn showing(&self, game: &mut Game) -> bool {
        if game.live && game.ticked.is_none_or(|t| t.elapsed() > STALE) {
            game.live = false;
            game.clock.stop();
            self.silence(game);
        }
        game.live
    }

    fn provide(&self, w: u32, h: u32, out: &mut ExternalOverlayFrame) -> bool {
        let showing = {
            let mut game = lock(&self.game);
            // Inside the game's own frame it needs no overlay, and otherwise only if the player wants one.
            let inside = self.within.load(Ordering::Acquire) || !self.over.load(Ordering::Acquire);
            self.showing(&mut game) && !(game.view == View::World && inside)
        };
        let mut hand = lock(&self.handoff);
        hand.output = [w, h];
        hand.wanted = true;
        self.wake.notify_one();
        if !showing {
            // Nothing old may flash up when it shows again.
            if let Some(old) = hand.ready.take() {
                hand.spare.push(old);
            }
            hand.front.generation = 0;
            return false;
        }
        if let Some(new) = hand.ready.take() {
            let old = std::mem::replace(&mut hand.front, new);
            hand.spare.push(old);
        }
        let front = &hand.front;
        if front.generation == 0 {
            return false;
        }
        out.width = front.size[0];
        out.height = front.size[1];
        out.generation = front.generation;
        out.rgba_ptr = front.pixels.as_ptr();
        out.rgba_len = front.pixels.len();
        out.placement = [0.0, 0.0, 1.0, 1.0];
        true
    }

    /// Reads the game's own state.
    fn scene<T>(&self, look: impl FnOnce(&Scene) -> Option<T>) -> Option<T> {
        let memory = self.host.memory();
        let read = |at: usize, out: &mut [u8]| memory.read(at, out);
        look(&Scene { base: self.host.title_base(), read: &read, write: &|_, _| false })
    }

    /// Adds the stage to the frame the game is recording. On the game's render thread.
    ///
    /// # Safety
    /// `frame` is the host's, for a command buffer being recorded outside a render pass.
    unsafe fn enter(&self, frame: &PreUpscaleFrame) {
        let told = lock(&JITTER).take();
        let place = {
            let mut game = lock(&self.game);
            if self.showing(&mut game) && game.view == View::World { game.place.map(|p| (p, game.width)) } else { None }
        };
        let Some((place, width)) = place else {
            if let Some(inside) = &*lock(&self.inside) {
                inside.rest();
            }
            return;
        };
        *lock(&self.upscaled) = Some(Instant::now());
        let size = [frame.color_width, frame.color_height];
        let (Some(load), Some((jitter, of))) = (frame.get_device_proc_addr, told) else { return };
        if of != size || size.contains(&0) || [frame.color_image, frame.depth_image, frame.motion_image].contains(&0) || frame.cmd == 0 {
            return;
        }
        let read = |at: usize, out: &mut [u8]| self.host.memory().read(self.host.title_base() + at, out);
        let Some(sight) = inside::sight(read, jitter, size) else {
            self.missed.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let new = Card { device: frame.device, physical: frame.physical_device, load, size, at: Instant::now() };
        *lock(&self.card) = Some(new);
        let mut centre = place.at;
        centre[2] += (0.375 + gpu::FRAME_BAR) * width;
        let scenery = Scenery { centre, width, toward: place.toward, sun: inside::sun(read) };
        let target = Frame {
            cmd: vk::Handle::from_raw(frame.cmd as u64),
            color: vk::Handle::from_raw(frame.color_image),
            depth: vk::Handle::from_raw(frame.depth_image),
            motion: vk::Handle::from_raw(frame.motion_image),
            size,
        };
        if let Some(inside) = lock(&self.inside).as_ref().filter(|i| i.device() == vk::Handle::from_raw(frame.device as u64)) {
            // SAFETY: as this function's; `suits` looks at the images first.
            unsafe { inside.draw(&target, &sight, &scenery) };
        }
    }

    /// Brings the renderer inside the game's frame up to `seconds` of the film.
    fn ready_inside(&self, film: &Film, card: &Card, seconds: f64, posed: &mut i32, bent: &mut [Vec<[f32; 3]>; 2]) -> Result<(), String> {
        let device: vk::Device = vk::Handle::from_raw(card.device as u64);
        let old = lock(&self.inside).clone().filter(|i| i.device() == device);
        let inside = match old {
            Some(inside) => inside,
            None => {
                let load = |name: &CStr| {
                    // SAFETY: the host's function for its live device.
                    unsafe { (card.load)(card.device, name.as_ptr()) }.map_or(std::ptr::null(), |f| f as *const _)
                };
                // SAFETY: the handles are those of the frame the game last recorded.
                let new = unsafe {
                    let memory = gpu::memory_of(vk::Handle::from_raw(card.physical as u64))?;
                    Arc::new(Inside::new(load, device, memory, film)?)
                };
                self.log(&format!("bad-apple-3d: drawing inside the game's frames of {}x{}", card.size[0], card.size[1]));
                *posed = 0;
                // What belonged to another device went with it.
                *lock(&self.inside) = Some(Arc::clone(&new));
                new
            }
        };
        if inside.refused() {
            return Err("the game's images are not of the known kinds".into());
        }
        inside.prepare(card.size)?;
        let frame = Inside::film_frame(film, seconds);
        if *posed != frame && inside.pose(film, frame, bent)? {
            *posed = frame;
        }
        Ok(())
    }

    fn leave(&self) {
        self.within.store(false, Ordering::Release);
        let inside = lock(&self.inside).take();
        // SAFETY: only the holder of the lock draws with it, and it is gone from there.
        if inside.is_some_and(|i| !unsafe { i.close() }) {
            self.host.log(LogLevel::Warn, "bad-apple-3d: the card kept the stage's memory");
        }
    }

    fn work(&self) {
        let (mut posed, mut bent, mut barred) = (0, <[Vec<[f32; 3]>; 2]>::default(), false);
        let mut film: Option<Film> = None;
        let mut gpu: Option<Gpu> = None;
        let mut stopped = Instant::now();
        let mut since_said = Instant::now();
        let mut tries = 0;
        let mut generation = 0;
        let (mut spent, mut drawn, mut since) = (Duration::ZERO, 0u32, Instant::now());
        while !self.quit.load(Ordering::Acquire) {
            let (output, picture) = {
                let mut hand = lock(&self.handoff);
                if !hand.wanted || hand.ready.is_some() {
                    let (guard, _) =
                        self.wake.wait_timeout(hand, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner());
                    hand = guard;
                }
                if !hand.wanted || hand.ready.is_some() || hand.output[0] == 0 {
                    continue;
                }
                hand.wanted = false;
                (hand.output, hand.spare.pop().unwrap_or_default())
            };
            let started = Instant::now();
            let aspect = output[0] as f32 / output[1] as f32;
            let (seconds, size, stage) = {
                let mut game = lock(&self.game);
                if game.play != Play::Stopped {
                    stopped = Instant::now();
                }
                if !self.showing(&mut game) {
                    // The next Play may try again.
                    barred &= game.play != Play::Stopped;
                    drop(game);
                    // What was in the making is old by the time it shows again.
                    if gpu.as_mut().is_some_and(|card| card.settle().is_err()) {
                        gpu = None;
                    }
                    if film.is_some() && stopped.elapsed() > KEPT {
                        self.leave();
                        self.ready.store(false, Ordering::Release);
                        (film, gpu) = (None, None);
                        *lock(&self.sound) = Vec::new();
                        lock(&self.handoff).spare.clear();
                        self.log("bad-apple-3d: put away");
                    }
                    continue;
                }
                if film.is_none() {
                    drop(game);
                    match Film::load(&self.dir.join("assets/film.zst")) {
                        Ok(loaded) => film = Some(loaded),
                        Err(why) => return self.fail(&why),
                    }
                    match read_sound(&self.dir.join("assets/audio.s16")) {
                        Ok(sound) => *lock(&self.sound) = sound,
                        Err(why) => self.host.log(LogLevel::Warn, &format!("bad-apple-3d: no music: {why}")),
                    }
                    continue;
                }
                let seconds = game.clock.now().clamp(0.0, LENGTH);
                if game.view == View::World && !barred {
                    let since = game.since;
                    let patience = if self.within.load(Ordering::Acquire) { STUTTER } else { PATIENCE };
                    let card = lock(&self.card).filter(|c| c.at.elapsed() < patience);
                    if let Some(card) = card {
                        drop(game);
                        lock(&self.handoff).spare.push(picture);
                        let Some(film) = &film else { continue };
                        match self.ready_inside(film, &card, seconds, &mut posed, &mut bent) {
                            Ok(()) => {
                                self.within.store(true, Ordering::Release);
                                self.set_bar(Bar::None);
                                if since.elapsed() > KEPT {
                                    gpu = None;
                                }
                                self.ready.store(true, Ordering::Release);
                            }
                            Err(why) => {
                                barred = true;
                                self.leave();
                                self.host.log(LogLevel::Warn, &format!("bad-apple-3d: not inside the game's frame: {why}"));
                            }
                        }
                        if since_said.elapsed() > Duration::from_secs(10) {
                            let drawn = lock(&self.inside).as_ref().map_or(0, |i| i.drawn.swap(0, Ordering::Relaxed));
                            let missed = self.missed.swap(0, Ordering::Relaxed);
                            self.log(&format!(
                                "bad-apple-3d: inside {:.1} frames a second, {missed} missed, film at {seconds:.1} s",
                                f64::from(drawn) / since_said.elapsed().as_secs_f64()
                            ));
                            since_said = Instant::now();
                        }
                        continue;
                    }
                    // Longer where the player would be told off for a mere hitch.
                    if since.elapsed() < if self.over.load(Ordering::Acquire) { PATIENCE } else { PATIENCE * 2 } {
                        continue;
                    }
                }
                self.within.store(false, Ordering::Release);
                if game.view == View::World {
                    let lately = |at: &Mutex<Option<Instant>>| lock(at).is_some_and(|t| t.elapsed() < PATIENCE);
                    let bar = match () {
                        () if barred => Bar::Refused,
                        () if !self.watched => Bar::Version,
                        () if lately(&self.upscaled) => Bar::Camera,
                        () => Bar::Upscaler,
                    };
                    self.set_bar(bar);
                    if !self.over.load(Ordering::Acquire) {
                        continue;
                    }
                } else {
                    self.set_bar(Bar::None);
                }
                let height = game.height.min(output[1]).max(16) & !1;
                let size = [(height as f32 * aspect).round() as u32 & !1, height];
                let stage = match game.view {
                    View::Film => None,
                    View::Orbit => Some(orbit_stage(&game.orbit, seconds, aspect)),
                    View::World => match (game.eye, game.place) {
                        (Some(eye), Some(place)) => {
                            let mut centre = place.at;
                            centre[2] += (0.375 + gpu::FRAME_BAR) * game.width;
                            Some(Stage::placed(&eye, aspect, centre, game.width, place.toward, UP))
                        }
                        _ => continue,
                    },
                };
                (seconds, size, stage)
            };
            let Some(film) = &film else { continue };
            let card = match &mut gpu {
                Some(card) => card,
                empty => match Gpu::new(film) {
                    Ok(card) => {
                        self.log(&format!("bad-apple-3d: drawing on {}", card.name));
                        empty.insert(card)
                    }
                    Err(why) => return self.fail(&why),
                },
            };
            self.ready.store(true, Ordering::Release);
            let mut picture = picture;
            match card.next(film, seconds, size, stage.as_ref().map_or(Shown::Film, Shown::Stage)) {
                Ok(None) => {
                    lock(&self.handoff).wanted = true;
                    continue;
                }
                Ok(Some(pixels)) => {
                    picture.pixels.clear();
                    picture.pixels.extend_from_slice(pixels);
                }
                Err(why) => {
                    tries += 1;
                    if tries > 3 {
                        return self.fail(&why);
                    }
                    self.host.log(LogLevel::Warn, &format!("bad-apple-3d: {why}; starting the renderer again"));
                    gpu = None;
                    std::thread::sleep(Duration::from_secs(1));
                    continue;
                }
            }
            generation += 1;
            (picture.size, picture.generation) = (size, generation);
            lock(&self.handoff).ready = Some(picture);
            spent += started.elapsed();
            drawn += 1;
            if since.elapsed() > Duration::from_secs(10) {
                self.log(&format!(
                    "bad-apple-3d: {:.1} pictures a second at {}x{}, {:.2} ms each, film at {seconds:.1} s",
                    f64::from(drawn) / since.elapsed().as_secs_f64(),
                    size[0],
                    size[1],
                    spent.as_secs_f64() * 1e3 / f64::from(drawn),
                ));
                (spent, drawn, since) = (Duration::ZERO, 0, Instant::now());
            }
        }
    }

    fn fail(&self, why: &str) {
        self.failed.store(true, Ordering::Release);
        self.host.log(LogLevel::Error, &format!("bad-apple-3d: stopped: {why}"));
        self.host.toast("Bad Apple 3D can't draw. See its log.", 6000);
        let mut game = lock(&self.game);
        game.live = false;
        self.silence(&mut game);
    }
}

/// The stage seen by a camera that sways round it, or one the arrow keys hold.
fn orbit_stage(orbit: &Orbit, seconds: f64, aspect: f32) -> Stage {
    let (yaw, pitch) = match orbit.touched {
        Some(_) => (orbit.yaw, orbit.pitch),
        None => {
            let t = seconds as f32;
            (0.62 * (t * 0.33).sin(), 0.13 + 0.09 * (t * 0.21).sin())
        }
    };
    let centre = [0.0, -0.01, -0.22];
    let away = orbit.away * (16.0 / 9.0 / aspect).max(1.0);
    let at = [
        centre[0] + away * yaw.sin() * pitch.cos(),
        centre[1] + away * pitch.sin(),
        centre[2] + away * yaw.cos() * pitch.cos(),
    ];
    let up = [0.0, 1.0, 0.0];
    let mut stage = Stage::placed(&Eye::looking(at, centre, up, 0.62), aspect, [0.0; 3], 1.0, [0.0, 0.0, 1.0], up);
    stage.sky = [0.050, 0.052, 0.070, 1.0];
    stage
}

struct BadApple {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    settings: [AtomicU32; 5],
    menu: Mutex<Menu>,
    /// What the menu asked for; the script tick does it.
    asked: Mutex<Vec<Act>>,
    menu_action: AtomicU32,
    frame_hook: AtomicU64,
    fov_native: std::sync::OnceLock<u64>,
}

const SOUND: usize = 0;
const VIEW: usize = 1;
const SIZE: usize = 2;
const DETAIL: usize = 3;
const OVER: usize = 4;
const HEIGHTS: [u32; 3] = [720, 1080, 1440];
const HEIGHT_NAMES: [&str; 3] = ["720", "1080", "1440"];
const WIDTH_NAMES: [&str; 3] = ["Small (6 m)", "Medium (12 m)", "Large (24 m)"];

fn read_sound(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes.as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0).collect())
}

impl BadApple {
    fn setting(&self, i: usize) -> u32 {
        self.settings[i].load(Ordering::Acquire)
    }

    /// A native without arguments. Only for the script tick.
    fn ask(&self, native: u64) -> Option<u64> {
        // SAFETY: called from the script tick, for natives that take no arguments and only read.
        unsafe { self.shared.host.natives().call::<1>(native, &[]) }.map(|[v]| v)
    }

    /// Whether the game is behind a menu: its own pause menu, a loading screen, or another mod's.
    fn in_menu(&self) -> bool {
        self.ask(PAUSE_FLAGS).is_some_and(|flags| flags as i32 > 0)
            || self.ask(LOADING).is_some_and(|yes| yes & 0xFF != 0)
            || self.shared.host.input_ext().focus_held()
    }

    /// The game's camera, and the player's place.
    fn look(&self) -> Option<(Eye, V3)> {
        let (camera, player) = self.shared.scene(|scene| Some((scene.camera()?, scene.player_pose()?)))?;
        let fov = f32::from_bits(self.ask(*self.fov_native.get()?)? as u32);
        let [right, forward, up] = camera.rows;
        let sound = |v: &V3| v.iter().all(|x| x.is_finite());
        ((5.0..150.0).contains(&fov) && [right, forward, up, camera.position, player.position].iter().all(sound)).then_some((
            Eye { at: camera.position, right, up, forward, fov: fov.to_radians() },
            player.position,
        ))
    }

    /// The ground at a place, looked for from just above the player's level.
    fn ground(&self, [x, y, z]: V3) -> Option<f32> {
        #[repr(C, align(16))]
        struct Out([f32; 4]);
        let (mut height, mut normal) = (Out([0.0; 4]), Out([0.0; 4]));
        let place = [u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32, u64::from((z + LEVEL).to_bits())];
        let out = [&raw mut height as u64, &raw mut normal as u64];
        // SAFETY: called from the script tick; both results are written during the call.
        let [found] = unsafe { self.shared.host.natives().call::<1>(GROUND, &[place[0], place[1], out[0], out[1]]) }?;
        (found & 1 == 1 && (height.0[0] - z).abs() < LEVEL).then_some(height.0[0])
    }

    /// Where the stage goes: ahead of the camera and beside the player, on the ground.
    fn place(&self, eye: &Eye, player: V3, width: f32) -> Place {
        let ahead = view::unit([eye.forward[0], eye.forward[1], 0.0]);
        let aside = [ahead[1], -ahead[0], 0.0];
        let mut at = view::add(view::add(eye.at, ahead, WORLD_AWAY * width), aside, WORLD_ASIDE * width);
        let toward = view::unit([eye.at[0] - at[0], eye.at[1] - at[1], 0.0]);
        let along = [toward[1], -toward[0], 0.0];
        let feet = player[2] - FEET;
        // On a slope the highest ground under the opening decides, so that none of it is buried.
        at[2] = [-0.5, -0.25, 0.0, 0.25, 0.5]
            .into_iter()
            .filter_map(|k| {
                let [x, y, _] = view::add(at, along, k * width);
                self.ground([x, y, feet])
            })
            .reduce(f32::max)
            .unwrap_or(feet);
        Place { at, toward }
    }

    /// Carries out what the menu asked for.
    fn act(&self, game: &mut Game, (row, step): Act) {
        let cfg = self.shared.host.config();
        let turn = |setting: usize, count: usize| {
            let now = cfg.get_choice(self.setting(setting)) as i32;
            cfg.set_choice(self.setting(setting), (now + step).rem_euclid(count as i32) as u32);
        };
        match row {
            Row::Play => game.play = if game.play == Play::Playing { Play::Paused } else { Play::Playing },
            Row::Restart | Row::Stop => {
                game.play = if row == Row::Restart { Play::Playing } else { Play::Stopped };
                game.clock = Clock { base: 0.0, since: None };
                self.shared.silence(game);
            }
            Row::Place => game.place = None,
            Row::View => turn(VIEW, View::NAMES.len()),
            Row::Size => turn(SIZE, WIDTHS.len()),
            Row::Detail => turn(DETAIL, HEIGHTS.len()),
            Row::Music => {
                cfg.set_bool(self.setting(SOUND), !cfg.get_bool(self.setting(SOUND)));
            }
        }
        if row == Row::Play || row == Row::Restart || row == Row::Stop {
            self.shared.log(&format!("bad-apple-3d: {:?} at {:.1} s", game.play, game.clock.now()));
        }
    }

    fn turn(&self, orbit: &mut Orbit, dt: f32) {
        let (input, ext) = (self.shared.host.input(), self.shared.host.input_ext());
        if !input.window_focused() {
            return;
        }
        let held = |key: u8| {
            // The title's own use of the keys rests while they steer the view.
            ext.block_key(key);
            f32::from(u8::from(input.is_key_down(key)))
        };
        let (x, y) = (held(VK_RIGHT) - held(VK_LEFT), held(VK_UP) - held(VK_DOWN));
        let z = held(VK_NEXT) - held(VK_PRIOR);
        if x != 0.0 || y != 0.0 || z != 0.0 {
            if orbit.touched.is_none() {
                (orbit.yaw, orbit.pitch) = (0.0, 0.12);
            }
            orbit.touched = Some(Instant::now());
            orbit.yaw = (orbit.yaw + x * 1.4 * dt).rem_euclid(std::f32::consts::TAU);
            orbit.pitch = (orbit.pitch + y * 1.0 * dt).clamp(-1.3, 1.45);
            orbit.away = (orbit.away * (1.0 + z * 0.9 * dt)).clamp(0.45, 4.0);
        } else if orbit.touched.is_some_and(|t| t.elapsed() > Duration::from_secs(12)) {
            *orbit = Orbit::START;
        }
    }
}

impl NativeMod for BadApple {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        let dir = PathBuf::from(host.mod_dir());
        let game = Game {
            ticked: None,
            play: Play::Stopped,
            live: false,
            clock: Clock { base: 0.0, since: None },
            sounding: false,
            view: View::World,
            height: 1080,
            eye: None,
            place: None,
            width: WIDTHS[1],
            orbit: Orbit::START,
            since: Instant::now(),
        };
        let base = host.title_base();
        // SAFETY: the host checks that this very call is there; `jitter` lives as long as the process.
        let watched = unsafe { host.hooks().stage_call(base + UPSCALE_CALL, base + UPSCALE, Some(jitter), None, 0, None, false) };
        if !watched {
            host.log(LogLevel::Warn, "bad-apple-3d: another version of the game: the stage cannot stand in its world");
        }
        Ok(Self {
            shared: Arc::new(Shared {
                host,
                dir,
                ready: AtomicBool::new(false),
                sound: Mutex::default(),
                inside: Mutex::new(None),
                card: Mutex::new(None),
                within: AtomicBool::new(false),
                missed: AtomicU32::new(0),
                watched,
                upscaled: Mutex::new(None),
                bar: AtomicU32::new(0),
                over: AtomicBool::new(false),
                game: Mutex::new(game),
                handoff: Mutex::default(),
                wake: Condvar::new(),
                quit: AtomicBool::new(false),
                failed: AtomicBool::new(false),
            }),
            worker: Mutex::new(None),
            settings: Default::default(),
            menu: Mutex::default(),
            asked: Mutex::default(),
            menu_action: AtomicU32::new(0),
            frame_hook: AtomicU64::new(0),
            fov_native: std::sync::OnceLock::new(),
        })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        let user = std::ptr::from_ref(self) as usize;
        let cfg = host.config();
        let ids = [
            cfg.register_bool("sound", "Music", "Plays the music with the film.", true, None, user),
            cfg.register_choice(
                "view",
                "View",
                "In the world: a stage in front of the player to walk around. The film: the original's framing over the whole screen. Around the stage: a camera that circles it.",
                &View::NAMES,
                0,
                None,
                user,
            ),
            cfg.register_choice("size", "Stage size", "How wide the stage in the world is.", &WIDTH_NAMES, 1, None, user),
            cfg.register_choice("detail", "Resolution", "Lines the scene is drawn with.", &HEIGHT_NAMES, 1, None, user),
            cfg.register_bool(
                "overlay",
                "Stage over the picture",
                "The stage can only stand inside the world with FSR, DLSS or XeSS. Without them it is not shown, unless this is on: then it is drawn over everything, without the world's light.",
                false,
                None,
                user,
            ),
        ];
        for (slot, id) in self.settings.iter().zip(ids) {
            slot.store(id.ok_or("a setting was refused")?, Ordering::Release);
        }
        let action = host
            .actions()
            .action("ba3d_menu", "Bad Apple 3D menu")
            .description("Opens or closes the menu that starts the film and sets how it is shown.")
            .default_key(KeyChord::key(VK_F6))
            .on_trigger(on_menu, user)
            .ok_or("the menu's key was refused")?;
        self.menu_action.store(action, Ordering::Release);
        if let Some(hash) = host.natives().resolve("CAMERA::GET_FINAL_RENDERED_CAM_FOV") {
            let _ = self.fov_native.set(hash);
        }

        let shared = Arc::clone(&self.shared);
        let worker = std::thread::Builder::new().name("bad-apple-3d".into()).spawn(move || {
            if catch_unwind(AssertUnwindSafe(|| shared.work())).is_err() {
                shared.fail("the renderer panicked");
            }
        });
        *lock(&self.worker) = Some(worker.map_err(|e| e.to_string())?);
        if self.shared.watched {
            let hook = host.world().register_pre_upscale(upscaling, Arc::as_ptr(&self.shared) as usize);
            self.frame_hook.store(hook.unwrap_or(0), Ordering::Release);
        }
        // SAFETY: `shared` lives in `self`, and `shutdown` clears the provider first.
        unsafe { host.gpu_ext().set_external_overlay(Some(provide), Arc::as_ptr(&self.shared) as usize) };
        Ok(())
    }

    fn tick(&self, _frame: u32, dt: f64, player_ready: bool) {
        let shared = &self.shared;
        let host = shared.host;
        let cfg = host.config();
        let away = !player_ready || self.in_menu();
        if away {
            lock(&self.menu).close();
            lock(&self.asked).clear();
        }
        let asked = std::mem::take(&mut *lock(&self.asked));

        let mut game = lock(&shared.game);
        let game = &mut *game;
        for act in asked {
            self.act(game, act);
        }
        shared.over.store(cfg.get_bool(self.setting(OVER)), Ordering::Release);
        let view = View::of(cfg.get_choice(self.setting(VIEW)));
        game.ticked = Some(Instant::now());
        game.height = HEIGHTS[cfg.get_choice(self.setting(DETAIL)).min(2) as usize];
        if game.view != view {
            game.view = view;
            game.orbit = Orbit::START;
            game.since = Instant::now();
        }
        let width = WIDTHS[cfg.get_choice(self.setting(SIZE)).min(2) as usize];
        if game.width != width {
            game.width = width;
            game.place = None;
        }
        let live = !away && game.play != Play::Stopped && !shared.failed.load(Ordering::Acquire);
        if live && view == View::World
            && let Some((eye, player)) = self.look()
        {
            game.eye = Some(eye);
            let far = |p: &Place| view::dot(view::sub(p.at, player), view::sub(p.at, player)) > WORLD_LEFT * WORLD_LEFT;
            if game.place.as_ref().is_none_or(far) {
                game.place = Some(self.place(&eye, player, width));
            }
        }
        if live && view == View::Orbit && !lock(&self.menu).open {
            self.turn(&mut game.orbit, (dt as f32).clamp(0.0, 0.1));
        }
        if live != game.live {
            game.since = Instant::now();
            shared.log(&format!("bad-apple-3d: {} at {:.1} s", if live { "shown" } else { "hidden" }, game.clock.now()));
        }
        game.live = live;
        if game.clock.now() >= LENGTH {
            self.act(game, (Row::Stop, 0));
        }
        let playing = live && game.play == Play::Playing && shared.ready.load(Ordering::Acquire) && !shared.waits(view);
        if playing && game.clock.since.is_none() {
            game.clock.since = Some(Instant::now());
        } else if !playing && game.clock.since.is_some() {
            game.clock.stop();
        }
        if !playing || !cfg.get_bool(self.setting(SOUND)) {
            shared.silence(game);
        } else if !game.sounding {
            // Marked first: a refused clip is not asked for again every tick.
            game.sounding = true;
            let from = (game.clock.now() * f64::from(SOUND_RATE)) as usize * 2;
            if let Some(rest) = lock(&shared.sound).get(from..).filter(|rest| !rest.is_empty())
                && !host.audio().play_pcm(SLOT, SOUND_RATE, 2, rest, GAIN)
            {
                host.log(LogLevel::Warn, "bad-apple-3d: the music was refused");
            }
        }
    }

    fn on_key(&self, vk: u8, down: bool, _repeats: u16, _modifiers: u8) -> bool {
        if !down {
            return false;
        }
        let (taken, act) = lock(&self.menu).key(vk);
        lock(&self.asked).extend(act);
        taken
    }

    fn on_gamepad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        if slot != 0 || !connected {
            return 0;
        }
        let (kept, act) = lock(&self.menu).buttons(pad.buttons);
        lock(&self.asked).extend(act);
        pad.buttons &= !kept;
        kept
    }

    fn overlay(&self, surface: &Overlay) {
        let menu = lock(&self.menu);
        if !menu.open || surface.height < 240.0 {
            return;
        }
        let (play, view, now) = {
            let game = lock(&self.shared.game);
            (game.play, game.view, game.clock.now() as u32)
        };
        let time = format!("{}:{:02} / 3:39", now / 60, now % 60);
        let status = match play {
            _ if self.shared.failed.load(Ordering::Acquire) => "Stopped working: see the mod's log".to_owned(),
            Play::Stopped => "Stopped".to_owned(),
            Play::Playing if self.shared.waits(view) => format!("Waiting   {time}"),
            Play::Playing if !self.shared.ready.load(Ordering::Acquire) => "Loading".to_owned(),
            Play::Playing => format!("Playing   {time}"),
            Play::Paused => format!("Paused   {time}"),
        };
        let note = match self.shared.bar() {
            _ if view != View::World || play == Play::Stopped => None,
            Bar::None => None,
            Bar::Upscaler if !self.shared.waits(view) => Some("Turn on FSR, DLSS or XeSS to have the stage stand inside the world"),
            bar => Some(bar.text()),
        };
        let key = self.shared.host.actions_ext().format_binding(self.menu_action.load(Ordering::Acquire));
        let foot = format!("Arrows and Enter   {} closes", key.as_deref().unwrap_or("Esc"));
        let cfg = self.shared.host.config();
        let name = |names: &[&str; 3], i: usize| names[cfg.get_choice(self.setting(i)).min(2) as usize].to_owned();
        menu.draw(surface, &status, note, &foot, |row| match row {
            Row::Play => (["Play", "Pause", "Resume"][play as usize], String::new()),
            Row::Restart => ("Start again", String::new()),
            Row::Stop => ("Stop", String::new()),
            Row::View => ("View", name(&View::NAMES, VIEW)),
            Row::Place => ("Put the stage here", String::new()),
            Row::Size => ("Stage size", name(&WIDTH_NAMES, SIZE)),
            Row::Music => ("Music", if cfg.get_bool(self.setting(SOUND)) { "On" } else { "Off" }.to_owned()),
            Row::Detail => ("Resolution", name(&HEIGHT_NAMES, DETAIL)),
        });
    }

    fn shutdown(&self) {
        let shared = &self.shared;
        // SAFETY: clearing needs nothing to stay valid.
        unsafe { shared.host.gpu_ext().set_external_overlay(None, 0) };
        let hook = self.frame_hook.swap(0, Ordering::AcqRel);
        if hook != 0 {
            shared.host.world().unregister_pre_upscale(hook);
        }
        shared.quit.store(true, Ordering::Release);
        shared.wake.notify_all();
        if let Some(worker) = lock(&self.worker).take() {
            let _ = worker.join();
        }
        shared.silence(&mut lock(&shared.game));
        shared.log("bad-apple-3d: stopped");
    }
}

unsafe extern "C" fn provide(user: usize, width: u32, height: u32, out: *mut ExternalOverlayFrame) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` is the `Shared` registered above, `out` the host's own frame.
        let (shared, out) = unsafe { (&*(user as *const Shared), &mut *out) };
        width >= 64 && height >= 64 && shared.provide(width, height, out)
    }))
    .unwrap_or(false)
}

fn with(user: usize, act: impl FnOnce(&BadApple)) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` is the mod registered in `register`, which lives until after `shutdown`.
        act(unsafe { &*(user as *const BadApple) });
    }));
}

unsafe extern "C" fn on_menu(user: usize, _: ActionId) {
    with(user, |m| lock(&m.menu).toggle());
}

unsafe extern "C" fn upscaling(user: usize, frame: *const PreUpscaleFrame) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` is the `Shared` given with this hook, `frame` the host's for this call.
        unsafe {
            let (shared, frame) = (&*(user as *const Shared), &*frame);
            if frame.size as usize >= size_of::<PreUpscaleFrame>() {
                shared.enter(frame);
            }
        }
    }));
}

/// Before the title's call to upscale a frame: notes the frame's jitter and size.
unsafe extern "C" fn jitter(_: usize, regs: *mut Regs) {
    // SAFETY: the call's first argument is its description, which is much longer than this.
    let words: [u32; 6] = unsafe {
        let about = (*regs).rcx as usize;
        if about == 0 {
            return;
        }
        std::ptr::read_unaligned((about + JITTER_AT) as *const _)
    };
    *lock(&JITTER) = Some(([f32::from_bits(words[0]), f32::from_bits(words[1])], [words[4], words[5]]));
}

declare_mod!(BadApple);
