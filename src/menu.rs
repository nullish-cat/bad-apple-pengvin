//! The mod's own menu: one key opens it, arrows and Enter (or a pad's d-pad, A and B) work it.

use pengvin_mod::input::{
    PAD_A, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT, PAD_DPAD_RIGHT, PAD_DPAD_UP, VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_RETURN,
    VK_RIGHT, VK_UP,
};
use pengvin_mod::overlay::Overlay;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Row {
    Play,
    Restart,
    Stop,
    View,
    Place,
    Size,
    Music,
    Detail,
}

pub const ROWS: [Row; 8] = [Row::Play, Row::Restart, Row::Stop, Row::View, Row::Place, Row::Size, Row::Music, Row::Detail];

impl Row {
    /// Whether left and right change it.
    pub fn turns(self) -> bool {
        matches!(self, Self::View | Self::Size | Self::Music | Self::Detail)
    }
}

/// A row that was pressed (0), or turned left (-1) or right (1).
pub type Act = (Row, i32);

#[derive(Default)]
pub struct Menu {
    pub open: bool,
    at: usize,
    pad: u32,
    /// Pad buttons that were down when the menu closed: the game gets them once they are let go.
    latched: u32,
}

const PAD_KEYS: [(u32, u8); 6] = [
    (PAD_DPAD_UP, VK_UP),
    (PAD_DPAD_DOWN, VK_DOWN),
    (PAD_DPAD_LEFT, VK_LEFT),
    (PAD_DPAD_RIGHT, VK_RIGHT),
    (PAD_A, VK_RETURN),
    (PAD_B, VK_ESCAPE),
];

impl Menu {
    pub fn toggle(&mut self) {
        self.open = !self.open;
        self.latched = self.pad;
    }

    pub fn close(&mut self) {
        if self.open {
            self.toggle();
        }
    }

    /// One key press: whether the menu took it, and what it asks for.
    pub fn key(&mut self, vk: u8) -> (bool, Option<Act>) {
        if !self.open {
            return (false, None);
        }
        let row = ROWS[self.at];
        let act = match vk {
            VK_UP => {
                self.at = (self.at + ROWS.len() - 1) % ROWS.len();
                None
            }
            VK_DOWN => {
                self.at = (self.at + 1) % ROWS.len();
                None
            }
            VK_LEFT => row.turns().then_some((row, -1)),
            VK_RIGHT => row.turns().then_some((row, 1)),
            VK_RETURN => Some((row, i32::from(row.turns()))),
            VK_ESCAPE | VK_BACK => {
                self.close();
                None
            }
            _ => return (false, None),
        };
        (true, act)
    }

    /// A pad's buttons now: those the game must not see, and what the menu asks for.
    pub fn buttons(&mut self, now: u32) -> (u32, Option<Act>) {
        let all = PAD_KEYS.iter().fold(0, |all, (b, _)| all | b);
        let pressed = now & all & !self.pad;
        self.pad = now & all;
        self.latched &= now;
        let was_open = self.open;
        let mut act = None;
        for (_, vk) in PAD_KEYS.iter().filter(|(b, _)| pressed & b != 0) {
            act = act.or(self.key(*vk).1);
        }
        (if was_open { all } else { self.latched }, act)
    }

    /// `value` gives a row's label and, where it has one, its setting.
    pub fn draw(&self, s: &Overlay, status: &str, note: Option<&str>, foot: &str, value: impl Fn(Row) -> (&'static str, String)) {
        let h = s.height;
        let (big, mid, small) = (s.text_scale(0.026), s.text_scale(0.018), s.text_scale(0.0135));
        let (pad, line) = (h * 0.022, h * 0.036);
        let width = (h * 0.46)
            .max(s.measure(foot, small).0 + 2.0 * pad)
            .max(note.map_or(0.0, |n| s.measure(n, small).0 + 2.0 * pad));
        let notes = f32::from(u8::from(note.is_some())) * h * 0.026;
        let height = h * 0.085 + line * ROWS.len() as f32 + notes + h * 0.045;
        let (x, y) = (h * 0.05, (h - height) * 0.5);
        s.rect(x, y, width, height, [0.02, 0.02, 0.025, 0.90], h * 0.010);
        s.rect(x, y, width, h * 0.004, [0.78, 0.10, 0.16, 1.0], 0.0);
        s.text(x + pad, y + h * 0.018, "Bad Apple!! in 3D", big, [1.0; 4], 0);
        s.text(x + pad, y + h * 0.052, status, small, [0.70, 0.70, 0.75, 1.0], 0);
        let top = y + h * 0.085;
        for (i, row) in ROWS.into_iter().enumerate() {
            let (label, set) = value(row);
            let (ry, on) = (top + line * i as f32, i == self.at);
            if on {
                s.rect(x + pad * 0.4, ry, width - pad * 0.8, line * 0.94, [0.95, 0.95, 0.97, 1.0], h * 0.005);
            }
            let ink = if on { [0.03, 0.03, 0.04, 1.0] } else { [0.88, 0.88, 0.91, 1.0] };
            s.text(x + pad, ry + line * 0.20, label, mid, ink, 0);
            if !set.is_empty() {
                let set = if on && row.turns() { format!("<  {set}  >") } else { set };
                s.text(x + width - pad - s.measure(&set, mid).0, ry + line * 0.20, &set, mid, ink, 0);
            }
        }
        let mut below = top + line * ROWS.len() as f32 + h * 0.010;
        if let Some(note) = note {
            s.text(x + pad, below, note, small, [0.95, 0.72, 0.35, 1.0], 0);
            below += notes;
        }
        s.text(x + pad, below, foot, small, [0.58, 0.58, 0.63, 1.0], 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_reach_the_game_unless_the_menu_is_open() {
        let mut m = Menu::default();
        assert_eq!(m.key(VK_RETURN), (false, None));
        m.toggle();
        assert_eq!(m.key(VK_RETURN), (true, Some((Row::Play, 0))));
        assert_eq!(m.key(b'W'), (false, None));
        for _ in 0..3 {
            m.key(VK_DOWN);
        }
        assert_eq!(m.key(VK_LEFT), (true, Some((Row::View, -1))));
        assert_eq!(m.key(VK_ESCAPE), (true, None));
        assert!(!m.open);
    }

    #[test]
    fn the_button_that_closes_the_menu_stays_from_the_game_until_let_go() {
        let mut m = Menu::default();
        assert_eq!(m.buttons(PAD_A), (0, None));
        m.toggle();
        assert_eq!(m.buttons(0).1, None);
        assert_eq!(m.buttons(PAD_A).1, Some((Row::Play, 0)));
        assert_eq!(m.buttons(PAD_A).1, None);
        assert!(m.buttons(PAD_B).0 & PAD_B != 0 && !m.open);
        assert_eq!(m.buttons(PAD_B).0, PAD_B);
        assert_eq!(m.buttons(0).0, 0);
        assert_eq!(m.buttons(PAD_B).0, 0);
    }
}
