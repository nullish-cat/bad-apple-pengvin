//! Vectors, and the film's gate as a box in space: one unit wide, its opening at z = 0, its depth
//! along -z.

use crate::film::Lens;

pub type V3 = [f32; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn add(a: V3, b: V3, k: f32) -> V3 {
    std::array::from_fn(|i| a[i] + b[i] * k)
}
pub fn scale(a: V3, k: f32) -> V3 {
    a.map(|v| v * k)
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn unit(a: V3) -> V3 {
    let n = dot(a, a).sqrt().max(1e-12);
    a.map(|v| v / n)
}

/// How deep the stage is, for a width of 1.
pub const DEPTH: f32 = 0.55;
/// Half the opening's width and height.
pub const HALF: [f32; 2] = [0.5, 0.375];
/// How thick the frame round the opening is.
pub const BAR: f32 = 0.012;

/// From distances before the film's camera to places on the stage: `a * d + b`, over `d` in
/// perspective. True proportions while the shot fits the stage's depth.
pub fn depth_map(lens: &Lens, near: f32, far: f32) -> [f32; 2] {
    let margin = 0.02;
    let room = DEPTH - 2.0 * margin;
    let span = (far - near).max(1e-4);
    if lens.near > 0.0 {
        let mid = 0.5 * (near + far);
        let deep = room.min(span * lens.scale[0] / (2.0 * mid));
        let b = deep / (1.0 / near.max(1e-3) - 1.0 / far.max(near + 1e-3));
        [-b / near.max(1e-3) - margin, b]
    } else {
        let k = (lens.scale[0] * 0.5).min(room / span);
        [-k, k * near - margin]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_keeps_true_proportions_until_the_stage_is_full() {
        let flat = Lens { scale: [1.0, 4.0 / 3.0], near: 0.0, far: 0.0 };
        let [a, b] = depth_map(&flat, 10.0, 10.4);
        assert!((a + 0.5).abs() < 1e-6 && (a * 10.0 + b + 0.02).abs() < 1e-5);
        let [a, b] = depth_map(&flat, 10.0, 60.0);
        assert!((a * 60.0 + b + DEPTH - 0.02).abs() < 1e-4);
    }
}
