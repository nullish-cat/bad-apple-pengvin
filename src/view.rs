//! Cameras for the stage: the film's gate as a box in space, one unit wide, its opening at z = 0
//! and its depth along -z.

use crate::film::Lens;

/// Column-major, as GLSL reads it.
pub type Mat4 = [[f32; 4]; 4];
pub type V3 = [f32; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn add(a: V3, b: V3, k: f32) -> V3 {
    std::array::from_fn(|i| a[i] + b[i] * k)
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn unit(a: V3) -> V3 {
    let n = dot(a, a).sqrt().max(1e-9);
    a.map(|v| v / n)
}

pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
    std::array::from_fn(|c| std::array::from_fn(|r| (0..4).map(|k| a[k][r] * b[c][k]).sum()))
}

/// Where a camera is and which way it looks.
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub at: V3,
    pub right: V3,
    pub up: V3,
    pub forward: V3,
    /// Vertical field of view, in radians.
    pub fov: f32,
}

impl Eye {
    pub fn looking(at: V3, target: V3, up: V3, fov: f32) -> Self {
        let forward = unit(sub(target, at));
        let right = unit(cross(forward, up));
        Self { at, right, up: cross(right, forward), forward, fov }
    }

    /// Reversed, endless depth.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        let k = 1.0 / (self.fov * 0.5).tan();
        let (r, u, f) = (self.right, self.up, self.forward);
        let near = 0.02;
        let (x, y) = (k / aspect, -k);
        [
            [r[0] * x, u[0] * y, 0.0, f[0]],
            [r[1] * x, u[1] * y, 0.0, f[1]],
            [r[2] * x, u[2] * y, 0.0, f[2]],
            [-dot(r, self.at) * x, -dot(u, self.at) * y, near, -dot(f, self.at)],
        ]
    }
}

pub struct Stage {
    pub vp: Mat4,
    pub world: Mat4,
    pub eye: V3,
    /// How deep the stage is, for a width of 1.
    pub depth: f32,
    pub alpha: f32,
    /// What is behind it, premultiplied.
    pub sky: [f32; 4],
}

impl Stage {
    /// A stage `width` wide whose opening is centred on `centre` and faces `toward`.
    pub fn placed(eye: &Eye, aspect: f32, centre: V3, width: f32, toward: V3, up: V3) -> Self {
        // Relative to the camera, so that places far from the world's origin stay exact.
        let near = Eye { at: [0.0; 3], ..*eye };
        let c = sub(centre, eye.at);
        let z = unit(toward);
        let x = unit(cross(up, z));
        let y = cross(z, x);
        let col = |v: V3| [v[0] * width, v[1] * width, v[2] * width, 0.0];
        let world = [col(x), col(y), col(z), [c[0], c[1], c[2], 1.0]];
        Self { vp: mul(&near.projection(aspect), &world), world, eye: [0.0; 3], depth: 0.55, alpha: 1.0, sky: [0.0; 4] }
    }

    /// `a, b` of the shader's `zmap`: true proportions while the shot fits the stage's depth.
    pub fn depth_map(&self, lens: &Lens, near: f32, far: f32) -> [f32; 4] {
        let margin = 0.02;
        let room = self.depth - 2.0 * margin;
        let span = (far - near).max(1e-4);
        if lens.near > 0.0 {
            let mid = 0.5 * (near + far);
            let deep = room.min(span * lens.scale[0] / (2.0 * mid));
            let b = deep / (1.0 / near.max(1e-3) - 1.0 / far.max(near + 1e-3));
            [-b / near.max(1e-3) - margin, b, near, far]
        } else {
            let k = (lens.scale[0] * 0.5).min(room / span);
            [-k, k * near - margin, near, far]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_faces_the_eye_and_keeps_its_opening_in_front() {
        let eye = Eye::looking([0.0, 0.0, 10.0], [0.0; 3], [0.0, 1.0, 0.0], 1.0);
        let s = Stage::placed(&eye, 16.0 / 9.0, [0.0; 3], 4.0, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let at = |p: [f32; 4]| -> [f32; 4] { std::array::from_fn(|r| (0..4).map(|c| s.vp[c][r] * p[c]).sum()) };
        let (front, back, top) = (at([0.0, 0.0, 0.0, 1.0]), at([0.0, 0.0, -0.5, 1.0]), at([0.5, 0.3, 0.0, 1.0]));
        assert!((front[3] - 10.0).abs() < 1e-4 && (back[3] - 12.0).abs() < 1e-4);
        assert!(front[2] / front[3] > back[2] / back[3]);
        assert!(top[0] > 0.0 && top[1] < 0.0, "x to the right, y up: {top:?}");
    }

    #[test]
    fn depth_keeps_true_proportions_until_the_stage_is_full() {
        let s = Stage::placed(&Eye::looking([0.0, 0.0, 1.0], [0.0; 3], [0.0, 1.0, 0.0], 1.0), 1.0, [0.0; 3], 1.0, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let flat = Lens { scale: [1.0, 4.0 / 3.0], near: 0.0, far: 0.0 };
        let [a, b, ..] = s.depth_map(&flat, 10.0, 10.4);
        assert!((a + 0.5).abs() < 1e-6 && (a * 10.0 + b + 0.02).abs() < 1e-5);
        let [a, b, ..] = s.depth_map(&flat, 10.0, 60.0);
        assert!((a * 60.0 + b + s.depth - 0.02).abs() < 1e-4);
    }
}
