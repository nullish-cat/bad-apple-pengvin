//! Bad Apple!! as a live 3D model in the game's world.
//!
//! [`film`] holds the scenes (meshes, shape keys, transforms, cameras) and [`solid`] builds each
//! moment of them, on a stage, from the clusters of triangles that the game's renderer takes.
//! [`body`] keeps those in the game's memory in place of a prop's model, [`stage`] has the game make
//! that prop, and [`paint`] is what it is painted with. The game draws it like anything else in its
//! world: nothing is drawn over its picture but [`menu`], by which it is all worked. Nothing is
//! loaded until the film is started there.

pub mod body;
pub mod film;
pub mod game;
pub mod menu;
pub mod paint;
pub mod solid;
pub mod space;
pub mod stage;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use body::{Body, SETS};
use film::Film;
use game::{Camera, Title};
use menu::{Act, Menu, Row};
use pengvin_mod::actions::{ActionId, KeyChord};
use pengvin_mod::input::{Pad, VK_DOWN, VK_F6, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RIGHT, VK_UP};
use pengvin_mod::overlay::Overlay;
use pengvin_mod::title::Scene;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};
use solid::{Bodies, Build, Set};
use space::{BAR, HALF, V3, add, cross, dot, scale, sub, unit};
use stage::Stage;

const SLOT: u32 = 0;
const GAIN: f32 = 0.85;
const SOUND_RATE: u32 = 48_000;
const LENGTH: f64 = 219.1;
/// Moments of the film a second. It was made with as many pictures.
const RATE: f64 = 30.0;
/// How long the film stays in memory after it was stopped.
const KEPT: Duration = Duration::from_secs(20);
const UP: V3 = [0.0, 0.0, 1.0];
/// Without a script tick for this long the game is paused or loading.
const STALE: Duration = Duration::from_millis(400);
/// Ticks until the card is surely done with what was shown before.
const REST: u32 = 4;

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
/// The film alone is shown on a stage this wide, this far above the ground, by a camera this many
/// widths in front of it.
const FILM_WIDE: f32 = 12.0;
const FILM_LIFT: f32 = 30.0;
const FILM_AWAY: f32 = 2.0;
/// The lamp: how far before the stage it hangs, how high, and how far it reaches, in widths of the
/// stage.
const LAMP_AWAY: f32 = 1.1;
const LAMP_HIGH: f32 = 0.5;
const LAMP_REACH: f32 = 3.0;
/// How strong it is for a square metre of the stage: in the world, where it should not outshine
/// what is around, and where nothing but the film is in view.
const LAMP: f32 = 7.0;
const LAMP_FILM: f32 = 50.0;

/// `MISC::_GET_PAUSE_STATE_FLAGS`: more than 0 in the pause menu, behind which scripts go on.
const PAUSE_FLAGS: u64 = 0x720E_1FEE_B8C2_F549;
const LOADING: u64 = 0x6F9A_64F3_8E2B_40A7;
const GROUND: u64 = 0x9CE6_1954_D5D6_3565;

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

/// Where a camera is, and which way it looks.
#[derive(Clone, Copy)]
struct Eye {
    at: V3,
    forward: V3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Play {
    /// Nothing is loaded, shown or heard: so it is until the menu starts the film.
    Stopped,
    Playing,
    Paused,
}

/// What the script tick last knew.
struct Game {
    ticked: Option<Instant>,
    ticks: u32,
    play: Play,
    clock: Clock,
    sounding: bool,
    view: View,
    place: Option<Place>,
    width: f32,
    orbit: Orbit,
    stage: Stage,
    camera: Camera,
    /// Until this tick the game's own camera is waited for.
    settling: u32,
    tries: u32,
    failed: Option<&'static str>,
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

/// What one of the [`Body`]'s sets is doing. Moments of the film are counted from its start.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Reel {
    #[default]
    Free,
    Writing(i64),
    Written(i64),
    Shown(i64),
    /// No longer shown since this tick.
    Resting(u32),
}

/// Between the script tick, which shows sets, and the worker, which writes them.
#[derive(Default)]
struct Desk {
    reels: [Reel; SETS],
    /// The film is to be loaded, or stay so.
    needed: bool,
    want: Option<(i64, Set, Arc<Body>)>,
}

impl Desk {
    /// Whether nothing is being written.
    fn idle(&self) -> bool {
        !self.reels.iter().any(|r| matches!(r, Reel::Writing(_)))
    }

    /// Finds the set to show at `now`, if it is not shown already, and what is to be written next.
    fn turn(&mut self, now: i64, next: i64, tick: u32) -> (Option<usize>, Option<i64>) {
        let due = |r: &Reel| match r {
            Reel::Written(m) if *m <= now => Some(*m),
            _ => None,
        };
        let new = (0..SETS).filter(|&i| due(&self.reels[i]).is_some()).max_by_key(|&i| due(&self.reels[i]));
        for (i, reel) in self.reels.iter_mut().enumerate() {
            *reel = match *reel {
                Reel::Written(m) if Some(i) == new => Reel::Shown(m),
                Reel::Shown(_) if new.is_some() => Reel::Resting(tick),
                Reel::Written(m) if m <= now || m > next => Reel::Free,
                Reel::Resting(since) if tick.wrapping_sub(since) >= REST => Reel::Free,
                other => other,
            };
        }
        let there = self.reels.iter().any(|r| matches!(r, Reel::Writing(m) | Reel::Written(m) | Reel::Shown(m) if *m == next));
        (new, (!there).then_some(next))
    }
}

struct Shared {
    host: Host,
    dir: PathBuf,
    /// The film and its sound are in memory.
    loaded: AtomicBool,
    sound: Mutex<Vec<f32>>,
    game: Mutex<Game>,
    desk: Mutex<Desk>,
    wake: Condvar,
    quit: AtomicBool,
    /// The worker gave up.
    broken: AtomicBool,
}

impl Shared {
    fn log(&self, text: &str) {
        self.host.log(LogLevel::Info, &format!("bad-apple-3d: {text}"));
    }

    fn warn(&self, text: &str) {
        self.host.log(LogLevel::Warn, &format!("bad-apple-3d: {text}"));
    }

    fn silence(&self, game: &mut Game) {
        if std::mem::take(&mut game.sounding) {
            self.host.audio().stop_clip(SLOT);
        }
    }

    /// Reads the game's own state.
    fn scene<T>(&self, look: impl FnOnce(&Scene) -> Option<T>) -> Option<T> {
        let memory = self.host.memory();
        let read = |at: usize, out: &mut [u8]| memory.read(at, out);
        look(&Scene { base: self.host.title_base(), read: &read, write: &|_, _| false })
    }

    fn load(&self) -> Result<(Film, Bodies), String> {
        let started = Instant::now();
        let film = Film::load(&self.dir.join("assets/film.zst"))?;
        let bodies = Bodies::new(&film);
        match read_sound(&self.dir.join("assets/audio.s16")) {
            Ok(sound) => *lock(&self.sound) = sound,
            Err(why) => self.warn(&format!("no music: {why}")),
        }
        self.log(&format!("loaded in {:.1} s", started.elapsed().as_secs_f32()));
        Ok((film, bodies))
    }

    fn work(&self) {
        let title = Title(self.host);
        let mut film: Option<(Film, Bodies)> = None;
        let mut build = Build::default();
        let mut words = Vec::new();
        let mut needed = Instant::now();
        let (mut spent, mut worst, mut count, mut since) = (Duration::ZERO, Duration::ZERO, 0u32, Instant::now());
        while !self.quit.load(Ordering::Acquire) {
            {
                // While the game does not tick, it is paused or loading: the film waits with it.
                let mut game = lock(&self.game);
                if game.clock.since.is_some() && game.ticked.is_none_or(|t| t.elapsed() > STALE) {
                    game.clock.stop();
                    self.silence(&mut game);
                }
            }
            let mut desk = lock(&self.desk);
            if desk.needed {
                needed = Instant::now();
            }
            let free = desk.reels.iter().position(|r| *r == Reel::Free);
            let (Some(set), true) = (free, desk.want.is_some() || desk.needed && film.is_none()) else {
                let slept = self.wake.wait_timeout(desk, Duration::from_millis(100));
                drop(slept);
                if film.is_some() && needed.elapsed() > KEPT {
                    self.loaded.store(false, Ordering::Release);
                    film = None;
                    build = Build::default();
                    *lock(&self.sound) = Vec::new();
                    self.log("put away");
                }
                continue;
            };
            let Some((film, bodies)) = &film else {
                drop(desk);
                match self.load() {
                    Ok(loaded) => film = Some(loaded),
                    Err(why) => return self.fail(&why),
                }
                self.loaded.store(true, Ordering::Release);
                continue;
            };
            let Some((moment, how, body)) = desk.want.take() else { continue };
            desk.reels[set] = Reel::Writing(moment);
            drop(desk);
            let started = Instant::now();
            let frame = (moment as f64 * 60.0 / RATE + 1.0).min(f64::from(film.frames())) as f32;
            build.frame(film, bodies, frame, how);
            let written = body.write(title, set, &build.parts, &mut words);
            lock(&self.desk).reels[set] = Reel::Written(moment);
            if !written {
                return self.fail("the game's memory is closed");
            }
            (spent, worst, count) = (spent + started.elapsed(), worst.max(started.elapsed()), count + 1);
            if since.elapsed() > Duration::from_secs(20) {
                self.log(&format!(
                    "{:.1} moments a second, {:.1} ms each, {:.1} at most; at {:.1} s, {} triangles",
                    f64::from(count) / since.elapsed().as_secs_f64(),
                    spent.as_secs_f64() * 1e3 / f64::from(count),
                    worst.as_secs_f64() * 1e3,
                    moment as f64 / RATE,
                    build.triangles(),
                ));
                (spent, worst, count, since) = (Duration::ZERO, Duration::ZERO, 0, Instant::now());
            }
        }
    }

    fn fail(&self, why: &str) {
        self.broken.store(true, Ordering::Release);
        self.host.log(LogLevel::Error, &format!("bad-apple-3d: stopped: {why}"));
    }
}

struct BadApple {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    settings: [AtomicU32; 3],
    menu: Mutex<Menu>,
    /// What the menu asked for; the script tick does it.
    asked: Mutex<Vec<Act>>,
    menu_action: AtomicU32,
    /// Whether this is the version of the game the mod knows.
    known: OnceLock<bool>,
}

const SOUND: usize = 0;
const VIEW: usize = 1;
const SIZE: usize = 2;
const WIDTH_NAMES: [&str; 3] = ["Small (6 m)", "Medium (12 m)", "Large (24 m)"];
const BROKEN: &str = "Stopped working: see the mod's log";

fn read_sound(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes.as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0).collect())
}

/// Where the camera that circles the stage is, and what it looks at.
fn circling(orbit: &Orbit, seconds: f64, place: &Place, width: f32) -> (V3, V3) {
    let (yaw, pitch) = match orbit.touched {
        Some(_) => (orbit.yaw, orbit.pitch),
        None => {
            let t = seconds as f32;
            (0.62 * (t * 0.33).sin(), 0.13 + 0.09 * (t * 0.21).sin())
        }
    };
    let across = cross(UP, place.toward);
    let middle = add(add(place.at, UP, (HALF[1] + BAR - 0.01) * width), place.toward, -0.22 * width);
    let level = add(scale(place.toward, yaw.cos()), across, yaw.sin());
    let mut at = add(add(middle, level, orbit.away * pitch.cos() * width), UP, orbit.away * pitch.sin() * width);
    at[2] = at[2].max(place.at[2] + 0.4);
    (at, middle)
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
        let [_, forward, _] = camera.rows;
        let sound = |v: &V3| v.iter().all(|x| x.is_finite());
        [forward, camera.position, player.position]
            .iter()
            .all(sound)
            .then_some((Eye { at: camera.position, forward }, player.position))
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
        let ahead = unit([eye.forward[0], eye.forward[1], 0.0]);
        let aside = [ahead[1], -ahead[0], 0.0];
        let mut at = add(add(eye.at, ahead, WORLD_AWAY * width), aside, WORLD_ASIDE * width);
        let toward = unit([eye.at[0] - at[0], eye.at[1] - at[1], 0.0]);
        let along = [toward[1], -toward[0], 0.0];
        let feet = player[2] - FEET;
        // On a slope the highest ground under the opening decides, so that none of it is buried.
        at[2] = [-0.5, -0.25, 0.0, 0.25, 0.5]
            .into_iter()
            .filter_map(|k| {
                let [x, y, _] = add(at, along, k * width);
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
            Row::Music => {
                cfg.set_bool(self.setting(SOUND), !cfg.get_bool(self.setting(SOUND)));
            }
        }
        if row == Row::Play || row == Row::Restart || row == Row::Stop {
            self.shared.log(&format!("{:?} at {:.1} s", game.play, game.clock.now()));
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
            orbit.pitch = (orbit.pitch + y * 1.0 * dt).clamp(-0.2, 1.45);
            orbit.away = (orbit.away * (1.0 + z * 0.9 * dt)).clamp(0.8, 4.0);
        } else if orbit.touched.is_some_and(|t| t.elapsed() > Duration::from_secs(12)) {
            *orbit = Orbit::START;
        }
    }

    /// Takes the stage out of the world, step by step. Nothing to do once it is gone.
    fn strike(&self, title: Title, game: &mut Game) {
        game.camera.end(title);
        let mut desk = lock(&self.shared.desk);
        desk.want = None;
        if desk.idle() {
            desk.reels = Default::default();
            drop(desk);
            game.stage.strike(title, true);
        }
    }

    /// The stage in the world: sets it up, and shows the film's moment on it.
    fn show(&self, title: Title, game: &mut Game, running: bool) -> Result<(), String> {
        let shared = &self.shared;
        if game.place.is_none() {
            // Seen from the game's own camera.
            if game.camera.is_on() {
                game.camera.end(title);
                game.settling = game.ticks.wrapping_add(10);
            }
            if game.ticks < game.settling {
                return Ok(());
            }
            let Some((eye, player)) = self.look() else { return Ok(()) };
            game.place = Some(self.place(&eye, player, game.width));
        }
        let Some(place) = game.place else { return Ok(()) };
        let film = game.view == View::Film;
        let set = if film { Set { wide: FILM_WIDE, away: FILM_AWAY } } else { Set { wide: game.width, away: 0.0 } };
        let at = if film { add(place.at, UP, FILM_LIFT) } else { place.at };

        let mut desk = lock(&shared.desk);
        if game.stage.set().is_some_and(|was| was != set) {
            desk.want = None;
            if !desk.idle() {
                return Ok(());
            }
            desk.reels = Default::default();
            game.stage.refit(title);
        }
        if game.stage.body().is_none() {
            desk.want = None;
        }
        drop(desk);
        if let Some(said) = game.stage.build(title, at, scale(place.toward, -1.0), set)? {
            shared.log(&said);
        }
        if let Some(body) = game.stage.body()
            && shared.loaded.load(Ordering::Acquire)
        {
            let now = (game.clock.now().clamp(0.0, LENGTH) * RATE) as i64;
            let mut desk = lock(&shared.desk);
            let ahead = i64::from(running && game.stage.is_up());
            let (new, next) = desk.turn(now, now + ahead, game.ticks);
            desk.want = next.map(|moment| (moment, set, body));
            drop(desk);
            shared.wake.notify_one();
            if let Some(new) = new {
                game.stage.show(title, new)?;
            }
        }
        if !game.stage.is_up() {
            return Ok(());
        }
        // A lamp before the stage, for the night: beside the sun it is next to nothing.
        let lamp = add(add(at, place.toward, LAMP_AWAY * set.wide), UP, LAMP_HIGH * set.wide);
        let power = if film { LAMP_FILM } else { LAMP } * set.wide * set.wide;
        title.light(lamp, LAMP_REACH * set.wide, power);
        match game.view {
            View::World => game.camera.end(title),
            View::Film => {
                let middle = add(at, UP, (HALF[1] + BAR) * set.wide);
                let fov = 2.0 * (HALF[1] * 0.995 / FILM_AWAY).atan().to_degrees();
                game.camera.look(title, add(middle, place.toward, FILM_AWAY * set.wide), middle, fov);
            }
            View::Orbit => {
                let (eye, target) = circling(&game.orbit, game.clock.now(), &place, game.width);
                game.camera.look(title, eye, target, 0.62f32.to_degrees());
            }
        }
        Ok(())
    }
}

impl NativeMod for BadApple {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        let game = Game {
            ticked: None,
            ticks: 0,
            play: Play::Stopped,
            clock: Clock { base: 0.0, since: None },
            sounding: false,
            view: View::World,
            place: None,
            width: WIDTHS[1],
            orbit: Orbit::START,
            stage: Stage::new(),
            camera: Camera::default(),
            settling: 0,
            tries: 0,
            failed: None,
        };
        Ok(Self {
            shared: Arc::new(Shared {
                host,
                dir: PathBuf::from(host.mod_dir()),
                loaded: AtomicBool::new(false),
                sound: Mutex::default(),
                game: Mutex::new(game),
                desk: Mutex::default(),
                wake: Condvar::new(),
                quit: AtomicBool::new(false),
                broken: AtomicBool::new(false),
            }),
            worker: Mutex::new(None),
            settings: Default::default(),
            menu: Mutex::default(),
            asked: Mutex::default(),
            menu_action: AtomicU32::new(0),
            known: OnceLock::new(),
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
                "In the world: a stage in front of the player to walk around. The film: the original's framing. Around the stage: a camera that circles it.",
                &View::NAMES,
                0,
                None,
                user,
            ),
            cfg.register_choice("size", "Stage size", "How wide the stage in the world is.", &WIDTH_NAMES, 1, None, user),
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

        let shared = Arc::clone(&self.shared);
        let worker = std::thread::Builder::new().name("bad-apple-3d".into()).spawn(move || {
            if catch_unwind(AssertUnwindSafe(|| shared.work())).is_err() {
                shared.fail("the worker panicked");
            }
        });
        *lock(&self.worker) = Some(worker.map_err(|e| e.to_string())?);
        Ok(())
    }

    fn tick(&self, _frame: u32, dt: f64, player_ready: bool) {
        let shared = &self.shared;
        let host = shared.host;
        let title = Title(host);
        let cfg = host.config();
        let away = !player_ready || self.in_menu();
        if away {
            lock(&self.menu).close();
            lock(&self.asked).clear();
        }
        let asked = std::mem::take(&mut *lock(&self.asked));
        // The menu is never locked while the game is: it is drawn on another thread, which needs both.
        let in_hand = lock(&self.menu).open;

        let mut game = lock(&shared.game);
        let game = &mut *game;
        for act in asked {
            if act.0 == Row::Play || act.0 == Row::Restart {
                game.tries = 0;
            }
            self.act(game, act);
        }
        game.ticked = Some(Instant::now());
        game.ticks = game.ticks.wrapping_add(1);
        let view = View::of(cfg.get_choice(self.setting(VIEW)));
        if game.view != view {
            game.view = view;
            game.orbit = Orbit::START;
        }
        let width = WIDTHS[cfg.get_choice(self.setting(SIZE)).min(2) as usize];
        if game.width != width {
            game.width = width;
            game.place = None;
        }
        if game.clock.now() >= LENGTH {
            self.act(game, (Row::Stop, 0));
        }
        if shared.broken.load(Ordering::Acquire) {
            game.failed = Some(BROKEN);
        }
        if game.play != Play::Stopped && !*self.known.get_or_init(|| title.known()) {
            game.failed = Some("Not made for this version of the game");
        }
        if game.failed.is_some() && game.play != Play::Stopped {
            self.act(game, (Row::Stop, 0));
            host.toast(&format!("Bad Apple 3D: {}", game.failed.unwrap_or_default()), 6000);
        }
        let on = game.play != Play::Stopped;
        lock(&shared.desk).needed = on;
        let running = on && !away && game.play == Play::Playing;
        if !on {
            self.strike(title, game);
        } else if player_ready {
            if let Some((_, player)) = self.look() {
                let far = |p: &Place| {
                    let d = sub(p.at, player);
                    dot(d, d) > WORLD_LEFT * WORLD_LEFT
                };
                if game.place.as_ref().is_some_and(far) {
                    game.place = None;
                }
            }
            if view == View::Orbit && !away && !in_hand {
                self.turn(&mut game.orbit, (dt as f32).clamp(0.0, 0.1));
            }
            if let Err(why) = self.show(title, game, running) {
                game.tries += 1;
                shared.warn(&format!("no stage: {why}"));
                if game.tries > 3 {
                    game.failed = Some(BROKEN);
                }
            }
        } else {
            game.camera.end(title);
        }

        let playing = running && game.stage.is_up();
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
                shared.warn("the music was refused");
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
        let open = lock(&self.menu).open;
        if !open || surface.height < 240.0 {
            return;
        }
        let (play, up, failed, now) = {
            let game = lock(&self.shared.game);
            (game.play, game.stage.is_up(), game.failed, game.clock.now() as u32)
        };
        let time = format!("{}:{:02} / 3:39", now / 60, now % 60);
        let status = match play {
            Play::Stopped => failed.unwrap_or("Stopped").to_owned(),
            Play::Playing if !up => "Loading".to_owned(),
            Play::Playing => format!("Playing   {time}"),
            Play::Paused => format!("Paused   {time}"),
        };
        let key = self.shared.host.actions_ext().format_binding(self.menu_action.load(Ordering::Acquire));
        let foot = format!("Arrows and Enter   {} closes", key.as_deref().unwrap_or("Esc"));
        let cfg = self.shared.host.config();
        let name = |names: &[&str; 3], i: usize| names[cfg.get_choice(self.setting(i)).min(2) as usize].to_owned();
        lock(&self.menu).draw(surface, &status, &foot, |row| match row {
            Row::Play => (["Play", "Pause", "Resume"][play as usize], String::new()),
            Row::Restart => ("Start again", String::new()),
            Row::Stop => ("Stop", String::new()),
            Row::View => ("View", name(&View::NAMES, VIEW)),
            Row::Place => ("Put the stage here", String::new()),
            Row::Size => ("Stage size", name(&WIDTH_NAMES, SIZE)),
            Row::Music => ("Music", if cfg.get_bool(self.setting(SOUND)) { "On" } else { "Off" }.to_owned()),
        });
    }

    fn shutdown(&self) {
        let shared = &self.shared;
        shared.quit.store(true, Ordering::Release);
        shared.wake.notify_all();
        if let Some(worker) = lock(&self.worker).take() {
            let _ = worker.join();
        }
        let mut game = lock(&shared.game);
        shared.silence(&mut game);
        game.stage.strike(Title(shared.host), false);
        shared.log("stopped");
    }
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

declare_mod!(BadApple);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moments_are_shown_in_time_and_rest_before_they_are_written_again() {
        let mut desk = Desk::default();
        assert_eq!(desk.turn(0, 0, 1), (None, Some(0)));
        desk.reels[0] = Reel::Written(0);
        assert_eq!(desk.turn(0, 0, 2), (Some(0), None));
        assert_eq!(desk.turn(0, 1, 3), (None, Some(1)));
        desk.reels[1] = Reel::Written(1);
        assert_eq!(desk.turn(0, 1, 4), (None, None), "not before its time");
        assert_eq!(desk.turn(1, 2, 5), (Some(1), Some(2)));
        assert_eq!(desk.reels[0], Reel::Resting(5));
        desk.turn(1, 2, 5 + REST);
        assert_eq!(desk.reels[0], Reel::Free);
        // Back to the start: what was ahead is of no use.
        desk.reels[2] = Reel::Written(2);
        assert_eq!(desk.turn(0, 0, 20), (None, Some(0)));
        assert_eq!(desk.reels[2], Reel::Free);
    }
}
