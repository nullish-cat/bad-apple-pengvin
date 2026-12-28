//! The game's memory and script functions, as this mod uses them. All places are those of game
//! version 1.0.2.1; [`Title::known`] checks for it.

use pengvin_mod::Host;

use crate::paint;
use crate::space::V3;

/// `sgaBuffer* Create(count, stride, memory, init, flags, u8, format, u8, name)`.
pub const BUFFER_CREATE: usize = 0x006E_BAA0;
/// `void* Allocate(kind, memory, size, align)`: memory that both the processor and the card see.
pub const CARD_ALLOCATE: usize = 0x0247_4690;
/// `CEntity* (const handle*)`.
const ENTITY_OF: usize = 0x0035_0170;
const TASK_HOLD: usize = 0x0381_A110;
const TASK_LET_GO: usize = 0x0205_D410;

/// The first bytes of the functions the mod calls, by which it knows this version of the game.
const KNOWN: [(usize, [u8; 12]); 10] = [
    (BUFFER_CREATE, [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]),
    (CARD_ALLOCATE, [0x4d, 0x85, 0xc0, 0x74, 0x2d, 0xf6, 0xc1, 0x01, 0x74, 0x18, 0x49, 0x83]),
    (ENTITY_OF, [0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x56, 0x71, 0x0e, 0x00, 0x48, 0x85]),
    (TASK_HOLD, [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec]),
    (TASK_LET_GO, [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec]),
    (paint::REQUEST, [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x48]),
    (paint::STRING_ASSIGN, [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec]),
    (paint::STRING_FREE, [0x56, 0x48, 0x83, 0xec, 0x20, 0x80, 0x79, 0x0f, 0x00, 0x48, 0x89, 0xce]),
    (paint::HASH, [0x89, 0xc8, 0x48, 0x8b, 0x0d, 0x27, 0x85, 0xa9, 0x04, 0x48, 0x6b, 0xc0]),
    (paint::SET_TEXTURE, [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83]),
];

const SPAWN: u64 = 0xB5D9_3148_0F97_5EE7;
const SPAWN_TYPE: u64 = 0x5A67_CA80_1EB4_3EC7;
const LIGHT: u64 = 0xF206_D80B_2D26_1FB3;
const DELETE: u64 = 0x42E6_5B68_B32C_7387;
const MISSION: u64 = 0xF7D1_A791_23E6_3D77;
const FREEZE: u64 = 0x294E_68AB_8261_0485;
const COLLIDE: u64 = 0xF6BA_C473_0990_7DF6;
const MOVE: u64 = 0xA3DF_0FC3_F6E7_1CA9;
const LOD_DISTANCE: u64 = 0x5837_8840_A04B_F80F;

/// The game's memory, read and written so that a wrong place is an error and not a crash.
#[derive(Clone, Copy)]
pub struct Title(pub Host);

/// A game object, by the handle its scripts use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Thing(pub [u64; 2]);

/// An object the game is making.
pub struct Making {
    hold: Box<[u64; 4]>,
}

pub fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: used for plain numbers without gaps only.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

fn two(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32
}
fn one(a: f32) -> u64 {
    u64::from(a.to_bits())
}

impl Title {
    pub fn get<T: Copy + Default>(&self, at: usize) -> T {
        if at < 0x1_0000 {
            return T::default();
        }
        // SAFETY: only used for plain numbers, for which every bit pattern is valid.
        unsafe { self.0.memory().read_val(at) }.unwrap_or_default()
    }

    /// A pointer, or 0 if there is none.
    pub fn ptr(&self, at: usize) -> usize {
        let p: usize = self.get(at);
        if (0x1_0000..0x7FFF_FFFF_0000).contains(&p) && p & 7 == 0 { p } else { 0 }
    }

    pub fn put<T: Copy>(&self, at: usize, value: T) -> bool {
        // SAFETY: the callers know the place, and that a `T` belongs there.
        unsafe { self.0.memory().write(at, bytes_of(&[value])) }
    }

    /// Calls a function of the game's, given from its base on.
    pub fn call(&self, at: usize, args: &[u64]) -> usize {
        // SAFETY: the callers pass what the function takes; a fault in it is caught.
        unsafe { self.0.memory().call_win64(self.0.title_base() + at, args) }.unwrap_or(0) as usize
    }

    /// Whether this is the version of the game whose places these are.
    pub fn known(&self) -> bool {
        KNOWN.iter().all(|(at, bytes)| self.get::<[u8; 12]>(self.0.title_base() + at) == *bytes)
    }

    fn script(&self, native: u64, args: &[u64]) -> bool {
        // SAFETY: only called from the script tick, with what the function takes.
        unsafe { self.0.natives().call_void(native, args) }
    }

    /// The number that says "an object" to [`SPAWN`], from the running script's own types.
    fn spawn_type(&self) -> Option<u32> {
        let program = self.ptr(self.ptr(self.0.natives().script_thread() + 0x48) + 8);
        let (table, count): (usize, u32) = (self.ptr(program + 0x148), self.get(program + 0x144));
        (0..count.min(64) as usize).filter(|_| table != 0).find_map(|i| {
            let entry = table + 24 * i;
            let records = self.ptr(self.ptr(entry) + 0x30);
            let (from, to): (u32, u32) = (self.get(entry + 0x10), self.get(entry + 0x14));
            if records == 0 || to.saturating_sub(from) > 200_000 {
                return None;
            }
            (from..to).find(|t| self.get::<u64>(records + 136 * (t - from) as usize + 0x10) == SPAWN_TYPE)
        })
    }

    /// Asks for a prop to be made. The game loads its model first.
    pub fn make(&self, model: &str, at: V3) -> Result<Making, String> {
        let kind = self.spawn_type().ok_or("the script has no type for objects")?;
        let args = [key(model), two(at[0], at[1]), one(at[2]), 0, 1, 0, 0, 0, 0, 0, u64::from(kind)];
        // SAFETY: called from the script tick with what the function takes.
        let task = unsafe { self.0.natives().call::<1>(SPAWN, &args) }.map_or(0, |[t]| t);
        let mut hold = Box::new([0u64; 4]);
        if task > 0x1_0000 {
            self.call(TASK_HOLD, &[&raw mut *hold as u64, task]);
        }
        if hold[0] as u32 == 0 { Err("the game would not make a prop".into()) } else { Ok(Making { hold }) }
    }

    /// The prop asked for, once it is there.
    pub fn made(&self, making: &mut Making) -> Result<Option<Thing>, String> {
        let heap = self.ptr(self.0.memory().title_tls_block() + 0x1470);
        let (slots, stride) = (self.ptr(heap + 0x1610), self.get::<u32>(heap + 0x161C) as usize);
        let slot = (making.hold[0] >> 4 & 0xFF_FFFF) as usize;
        let at = (self.get::<u64>(slots + slot * stride) & 0x00FF_FFFF_FFFF_FFFF) as usize;
        if self.get::<u64>(at + 16) >> 16 & 0xFF != 5 {
            return Ok(None);
        }
        let (error, thing): (u64, [u64; 2]) = (self.get(at + 32), self.get(at + 40));
        self.drop_making(making);
        if error != 0 || thing == [0; 2] {
            return Err(format!("the game made no prop ({error:#x})"));
        }
        Ok(Some(Thing(thing)))
    }

    pub fn drop_making(&self, making: &mut Making) {
        self.call(TASK_LET_GO, &[&raw mut *making.hold as u64, 0]);
    }

    /// The object behind a handle, 0 once it is gone.
    pub fn entity(&self, thing: Thing) -> usize {
        let e = self.call(ENTITY_OF, &[&raw const thing as u64]);
        if e > 0x1_0000 && self.get::<u8>(e + 0x30) == 4 { e } else { 0 }
    }

    /// Fixes a prop where it is, out of everyone's way, and to be seen from afar.
    pub fn settle(&self, Thing([a, b]): Thing) {
        self.script(MISSION, &[a, b, 1, 1]);
        self.script(FREEZE, &[a, b, 1]);
        self.script(COLLIDE, &[a, b, 0, 0, 0]);
        self.script(LOD_DISTANCE, &[a, b, 1000]);
    }

    /// `ahead` is where its y axis points.
    pub fn place(&self, Thing([a, b]): Thing, at: V3, ahead: V3) {
        let heading = (-ahead[0]).atan2(ahead[1]);
        self.script(MOVE, &[a, b, two(at[0], at[1]), one(at[2]), one(heading), 0, 0, 0]);
    }

    /// White light from a point, for the frame at hand.
    pub fn light(&self, at: V3, reach: f32, power: f32) {
        self.script(LIGHT, &[two(at[0], at[1]), one(at[2]), 255, 255, 255, one(reach), one(power)]);
    }

    pub fn remove(&self, thing: Thing) {
        let own = Box::new(thing);
        self.script(DELETE, &[&raw const *own as u64]);
    }
}

/// What the game files a model under: half of MurmurHash3's 128 bits of its name.
fn key(name: &str) -> u64 {
    let (c1, c2) = (0x87C3_7B91_1142_53D5u64, 0x4CF5_AD43_2745_937Fu64);
    let first = |k: u64| k.wrapping_mul(c1).rotate_left(31).wrapping_mul(c2);
    let second = |k: u64| k.wrapping_mul(c2).rotate_left(33).wrapping_mul(c1);
    let words = |b: &[u8; 16]| {
        let w = u128::from_le_bytes(*b);
        (w as u64, (w >> 64) as u64)
    };
    let (blocks, rest) = name.as_bytes().as_chunks::<16>();
    let (mut a, mut b) = (0u64, 0u64);
    for block in blocks {
        let (k1, k2) = words(block);
        a = (a ^ first(k1)).rotate_left(27).wrapping_add(b).wrapping_mul(5).wrapping_add(0x52DC_E729);
        b = (b ^ second(k2)).rotate_left(31).wrapping_add(a).wrapping_mul(5).wrapping_add(0x3849_5AB5);
    }
    let mut tail = [0u8; 16];
    tail[..rest.len()].copy_from_slice(rest);
    let (k1, k2) = words(&tail);
    a ^= first(k1) ^ name.len() as u64;
    b ^= second(k2) ^ name.len() as u64;
    a = a.wrapping_add(b);
    b = b.wrapping_add(a);
    let last = |mut k: u64| {
        k = (k ^ k >> 33).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        k = (k ^ k >> 33).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        k ^ k >> 33
    };
    last(a).wrapping_add(last(b))
}

/// A camera of the mod's own, in place of the game's.
#[derive(Default)]
pub struct Camera(Option<u64>);

const CAM_KIND: u64 = 0x0192_86A9;
const CAM_CREATE: u64 = 0xD81D_29F4_6746_6460;
const CAM_AT: u64 = 0x611B_6219_0611_82BE;
const CAM_TURN: u64 = 0xF528_78E6_9C20_597E;
const CAM_FOV: u64 = 0x7726_2BD6_D899_91A6;
const CAM_SHOW: u64 = 0x1B6B_D1B0_CCD7_EE98;
const CAM_DESTROY: u64 = 0x2802_AEBA_B198_1F49;

impl Camera {
    /// Looks from `at` to `target`, with this field of view up and down, in degrees.
    pub fn look(&mut self, t: Title, at: V3, target: V3, fov: f32) -> bool {
        let d = crate::space::sub(target, at);
        let pitch = d[2].atan2(d[0].hypot(d[1]));
        let yaw = (-d[0]).atan2(d[1]);
        let (place, turn) = ([two(at[0], at[1]), one(at[2])], [two(pitch, 0.0), one(yaw)]);
        let Some(cam) = self.0 else {
            let args = [CAM_KIND, place[0], place[1], turn[0], turn[1], one(fov), 1, 2];
            // SAFETY: called from the script tick with what the function takes.
            let made = unsafe { t.0.natives().call::<1>(CAM_CREATE, &args) }.map_or(-1, |[c]| c as i32);
            if made < 0 {
                return false;
            }
            self.0 = Some(made as u32 as u64);
            t.script(CAM_SHOW, &[1, 0, 0, 1, 0, 0]);
            return true;
        };
        t.script(CAM_AT, &[cam, place[0], place[1], 0]);
        t.script(CAM_TURN, &[cam, turn[0], turn[1], 2, 0]);
        t.script(CAM_FOV, &[cam, one(fov)]);
        true
    }

    pub const fn is_on(&self) -> bool {
        self.0.is_some()
    }

    /// Back to the game's own.
    pub fn end(&mut self, t: Title) {
        if let Some(cam) = self.0.take() {
            t.script(CAM_SHOW, &[0, 0, 0, 1, 0, 0]);
            t.script(CAM_DESTROY, &[cam, 0]);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn models_are_filed_under_their_names() {
        assert_eq!(super::key("prop_am_con_container_02a"), 0x30C4_EDFF_75B2_2870);
    }
}
