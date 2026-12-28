//! The prop that is the stage: made by the game, dressed in the mod's [`Body`], and taken away again.
//! Everything here belongs to the script tick.

use std::sync::Arc;

use crate::body::{Body, Worn, loaded, materials};
use crate::game::{Making, Thing, Title};
use crate::paint::Paint;
use crate::solid::Set;
use crate::space::V3;

/// A placeholder of the game's designers, of one geometry: hardly to be met anywhere in the world.
const PROP: &str = "prop_am_ld_assetplace_01a";
/// Ticks the game may take to make it, and to load it.
const PATIENCE: u32 = 1200;

enum State {
    None,
    Making(Making, u32),
    Made(Thing, u32),
    /// Dressed, but not yet seen as the stage.
    Ready(Thing, Worn),
    Up(Thing, Worn),
}

pub struct Stage {
    state: State,
    paint: Option<Paint>,
    body: Option<Arc<Body>>,
    set: Option<Set>,
    at: Option<(V3, V3)>,
}

impl Stage {
    pub const fn new() -> Self {
        Self { state: State::None, paint: None, body: None, set: None, at: None }
    }

    pub fn is_up(&self) -> bool {
        matches!(self.state, State::Up(..))
    }

    /// Where the stage's frames go, once there is room for them.
    pub fn body(&self) -> Option<Arc<Body>> {
        matches!(self.state, State::Ready(..) | State::Up(..)).then(|| self.body.clone()).flatten()
    }

    /// One step towards a stage at `at` whose back is `ahead`. Says what it did, if that is worth a word.
    pub fn build(&mut self, t: Title, at: V3, ahead: V3, set: Set) -> Result<Option<String>, String> {
        if let State::Ready(thing, worn) | State::Up(thing, worn) = &self.state {
            let entity = t.entity(*thing);
            if entity == 0 {
                worn.take_off(t);
                self.state = State::None;
                (self.at, self.set) = (None, None);
                return Ok(Some("the prop is gone; making another".into()));
            }
            if self.at != Some((at, ahead)) {
                t.place(*thing, at, ahead);
                self.at = Some((at, ahead));
            }
            return Ok(None);
        }
        if self.paint.is_none() {
            self.paint = Some(Paint::new(t)?);
        }
        match &mut self.state {
            State::None => self.state = State::Making(t.make(PROP, at)?, 0),
            State::Making(making, ticks) => {
                *ticks += 1;
                match t.made(making) {
                    Ok(Some(thing)) => {
                        t.settle(thing);
                        t.place(thing, at, ahead);
                        self.at = Some((at, ahead));
                        self.state = State::Made(thing, 0);
                    }
                    Ok(None) if *ticks > PATIENCE => {
                        t.drop_making(making);
                        self.state = State::None;
                        return Err("the game never made the prop".into());
                    }
                    Ok(None) => {}
                    Err(why) => {
                        self.state = State::None;
                        return Err(why);
                    }
                }
            }
            State::Made(thing, ticks) => {
                *ticks += 1;
                let (thing, ticks) = (*thing, *ticks);
                let entity = t.entity(thing);
                if entity == 0 {
                    self.state = State::None;
                    return Ok(None);
                }
                let drawable = t.ptr(t.ptr(entity + 0x28) + 0x08);
                let painted = |paint: &Option<Paint>| paint.as_ref().map_or(Ok(false), |p| p.put_on(t, materials(t, drawable)));
                if ticks < 10 || !loaded(t, drawable) || !painted(&self.paint)? {
                    if ticks > PATIENCE {
                        t.remove(thing);
                        self.state = State::None;
                        return Err("the prop's model never loaded".into());
                    }
                    return Ok(None);
                }
                let (body, said) = match &self.body {
                    Some(body) => (Arc::clone(body), None),
                    None => {
                        let body = Arc::new(Body::new(t, drawable)?);
                        let said = format!("room for the stage: {:.1} MB", body.bytes() as f64 / 1e6);
                        (body, Some(said))
                    }
                };
                let worn = Worn::new(t, drawable, entity, &body, &set.frame())?;
                let said = if worn.is_told() { said } else { Some("the game's note of the prop's size was not found".into()) };
                (self.body, self.set) = (Some(body), Some(set));
                self.state = State::Ready(thing, worn);
                return Ok(said);
            }
            State::Ready(..) | State::Up(..) => {}
        }
        Ok(None)
    }

    /// The stage is to be built in another way: it is dressed again, once the card is done with what
    /// it shows now.
    pub fn refit(&mut self, t: Title) {
        self.state = match std::mem::replace(&mut self.state, State::None) {
            State::Ready(thing, worn) | State::Up(thing, worn) => {
                worn.take_off(t);
                State::Made(thing, 0)
            }
            other => other,
        };
        self.set = None;
    }

    /// How the stage is built, once it is.
    pub fn set(&self) -> Option<Set> {
        self.set
    }

    /// Shows a set that was written.
    pub fn show(&mut self, t: Title, which: usize) -> Result<(), String> {
        if let Some(body) = &self.body {
            body.show(which);
        }
        self.state = match std::mem::replace(&mut self.state, State::None) {
            State::Ready(thing, worn) => {
                if !worn.put_on(t) {
                    worn.take_off(t);
                    t.remove(thing);
                    return Err("the prop's model cannot be changed".into());
                }
                // The game sorts it into its world anew, as big as it is now.
                self.at = None;
                State::Up(thing, worn)
            }
            other => other,
        };
        Ok(())
    }

    /// Takes the prop away, now or in one of the next ticks. `ticking` is off when the mod goes, outside
    /// the script tick.
    pub fn strike(&mut self, t: Title, ticking: bool) {
        (self.at, self.set) = (None, None);
        let thing = match std::mem::replace(&mut self.state, State::None) {
            State::None => return,
            State::Making(mut making, ticks) => {
                // It comes all the same, and only then can it be taken away.
                match t.made(&mut making) {
                    _ if !ticking => return,
                    Ok(Some(thing)) => thing,
                    Ok(None) if ticks < PATIENCE => {
                        self.state = State::Making(making, ticks + 1);
                        return;
                    }
                    Ok(None) => return t.drop_making(&mut making),
                    Err(_) => return,
                }
            }
            State::Made(thing, _) => thing,
            State::Ready(thing, worn) | State::Up(thing, worn) => {
                worn.take_off(t);
                thing
            }
        };
        if ticking && t.entity(thing) != 0 {
            t.remove(thing);
        }
    }
}
