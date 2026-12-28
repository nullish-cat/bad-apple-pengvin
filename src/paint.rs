//! Pictures of the mod's own on a prop's materials.

use crate::game::{Title, bytes_of};
use crate::solid::{DARK, GREYS, WHITE};

pub const MANAGER: usize = 0x078D_5450;
pub const REQUEST: usize = 0x0274_DD60;
const STORE: usize = 0x0AB4_2E88;
pub const STRING_ASSIGN: usize = 0x001B_D1F0;
pub const STRING_FREE: usize = 0x003C_9020;
pub const HASH: usize = 0x04F6_6800;
pub const SET_TEXTURE: usize = 0x0029_3E90;

/// A material's pictures by what they are for: its colour, its relief, and how it shines.
const COLOUR: [u32; 2] = [0xC8E8_C282, 0x0149_D3C3];
const RELIEF: [u32; 3] = [0xD7C3_8241, 0x0CD2_7763, 0x7C00_55B9];
const SHINE: [u32; 1] = [0xC1C0_1CC4];

/// A picture as a DDS file of plain RGBA.
fn dds(wide: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
    let mut words = [0u32; 32];
    words[0] = u32::from_le_bytes(*b"DDS ");
    words[1..6].copy_from_slice(&[124, 0x100F, pixels.len() as u32 / wide, wide, wide * 4]);
    words[7] = 1;
    words[19..27].copy_from_slice(&[32, 0x41, 0, 32, 0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000]);
    words[27] = 0x1000;
    let mut file = bytes_of(&words).to_vec();
    file.extend(pixels.iter().flatten());
    file
}

/// A picture handed to the game, which makes a texture of it within some frames.
struct Picture(i32);

impl Picture {
    fn new(t: Title, name: &str, wide: u32, pixels: &[[u8; 4]]) -> Result<Self, String> {
        let manager = t.ptr(t.0.title_base() + MANAGER);
        if manager == 0 {
            return Err("the game takes no pictures yet".into());
        }
        // The game reads it when it gets to it, and may again.
        let file: &'static [u8] = dds(wide, pixels).leak();
        let named = [name.as_bytes(), &[0]].concat();
        let mut ask = [0u64; 8];
        ask[0] = t.call(HASH, &[2, named.as_ptr() as u64]) as u64;
        let string = &raw mut ask as u64 + 8;
        t.call(STRING_ASSIGN, &[string, named.as_ptr() as u64, name.len() as u64]);
        ask[3] = file.as_ptr() as u64;
        ask[4] = file.len() as u64 | 1 << 32;
        ask[5] = 1;
        let mut id = -1i32;
        let said = t.call(REQUEST, &[manager as u64, &raw mut id as u64, &raw mut ask as u64]) as u32;
        t.call(STRING_FREE, &[string]);
        if said != 4 || id < 0 { Err(format!("the game refused a picture ({said}, {id})")) } else { Ok(Self(id)) }
    }

    /// The texture, once it is made.
    fn texture(&self, t: Title) -> Result<Option<usize>, String> {
        let manager = t.ptr(t.0.title_base() + MANAGER);
        let record = t.ptr(manager + 15264) + 264 * self.0 as usize;
        match t.get::<u32>(record) {
            9 => {}
            6 | 7 | 10 => return Err("the game could not read a picture".into()),
            _ => return Ok(None),
        }
        let slot = (t.get::<u32>(record + 144) & 0x3F_FFFF) as usize;
        let store = t.0.title_base() + STORE;
        let entry = t.ptr(store + 56) + slot * t.get::<u32>(store + 64) as usize;
        let dictionary = t.ptr(entry);
        Ok(Some(t.ptr(t.ptr(dictionary + 0x30))).filter(|&p| p != 0))
    }
}

/// The stage's paint: matt greys from black to white, by the place across the picture.
pub struct Paint([Picture; 3]);

impl Paint {
    pub fn new(t: Title) -> Result<Self, String> {
        // Its values are light, not the steps of a screen.
        let grey = |i: u32| ((DARK + (WHITE - DARK) * i as f32 / (GREYS - 1) as f32) * 255.0 + 0.5) as u8;
        let greys: Vec<_> = (0..GREYS * GREYS).map(|i| [[grey(i % GREYS); 3].as_slice(), &[255]].concat().try_into().unwrap_or_default()).collect();
        let plain = |pixel: [u8; 4]| vec![pixel; (GREYS * GREYS) as usize];
        Ok(Self([
            Picture::new(t, "badapple_greys", GREYS, &greys)?,
            Picture::new(t, "badapple_flat", GREYS, &plain([128, 128, 255, 255]))?,
            Picture::new(t, "badapple_matt", GREYS, &plain([0, 235, 0, 255]))?,
        ]))
    }

    /// Puts it on all of a prop's materials: false until the game has made the textures.
    pub fn put_on(&self, t: Title, materials: usize) -> Result<bool, String> {
        let [Some(greys), Some(flat), Some(matt)] = [self.0[0].texture(t)?, self.0[1].texture(t)?, self.0[2].texture(t)?] else {
            return Ok(false);
        };
        for (slots, texture) in [(&COLOUR[..], greys), (&RELIEF, flat), (&SHINE, matt)] {
            for slot in slots {
                t.call(SET_TEXTURE, &[materials as u64, u64::from(*slot), texture as u64]);
            }
        }
        Ok(true)
    }
}
