//! The film's frames as bodies for the game's renderer.
//!
//! That renderer takes a mesh as clusters of at most 128 triangles and 128 corners. [`Bodies`] has
//! every mesh of the film cut into such clusters, once. [`Build`] puts those of a frame on the stage:
//! moved, clipped to its opening, and with their grey for that moment.

use std::ops::Range;

use crate::film::{Draw, Film, Lens, POST, Source, normals};
use crate::space::{BAR, DEPTH, HALF, V3, add, cross, depth_map, dot, scale, sub, unit};

/// The most corners, and the most triangles, of a cluster.
const MOST: usize = 128;
/// Parts of a frame, and the most corners, triangles and clusters in each.
pub const PARTS: usize = 5;
pub const CORNERS: usize = 48 * 1024;
pub const TRIANGLES: usize = 0xFFFF;
pub const CLUSTERS: usize = 2048;
/// Normals farther apart than this (as a cosine) meet at an edge, not on a rounding.
const ROUND: f32 = 0.65;
const SMOOTH: u32 = u32::MAX;

/// A vertex as one of its triangles sees it.
#[derive(Clone, Copy)]
struct Corner {
    vertex: u32,
    /// [`SMOOTH`], or the triangle (by its first index) whose own normal it has.
    face: u32,
}

#[derive(Clone)]
struct Cluster {
    corners: Range<u32>,
    triangles: Range<u32>,
    /// The other side of an open surface.
    back: bool,
}

#[derive(Default)]
struct Cut {
    corners: Vec<Corner>,
    /// Three numbers of 7 bits.
    triangles: Vec<u32>,
    clusters: Vec<Cluster>,
}

pub struct Bodies {
    cut: Cut,
    /// The clusters of each mesh.
    of: Vec<Range<u32>>,
    /// The film's triangles, all with their outside out.
    indices: Vec<u32>,
    /// Of the meshes at rest.
    normals: Vec<V3>,
}

fn pack3(t: [u32; 3]) -> u32 {
    t[0] | t[1] << 7 | t[2] << 14
}

/// Turns the closed pieces of a mesh so that their outside is out, and tells which triangles belong
/// to a piece with an edge, which has two sides.
fn turn_out(places: &[V3], indices: &mut [u32]) -> Vec<bool> {
    // Vertices at one place are one.
    let mut order: Vec<u32> = (0..places.len() as u32).collect();
    let key = |v: u32| places[v as usize].map(|x| (x + 0.0).to_bits());
    order.sort_unstable_by_key(|&v| key(v));
    let mut place = vec![0u32; places.len()];
    let mut count = 0u32;
    for (i, &v) in order.iter().enumerate() {
        count += u32::from(i > 0 && key(order[i - 1]) != key(v));
        place[v as usize] = count;
    }
    let mut piece: Vec<u32> = (0..=count).collect();
    fn root(piece: &mut [u32], mut a: u32) -> u32 {
        while piece[a as usize] != a {
            piece[a as usize] = piece[piece[a as usize] as usize];
            a = piece[a as usize];
        }
        a
    }
    let mut edges = Vec::with_capacity(indices.len());
    for t in indices.as_chunks::<3>().0 {
        let p = t.map(|v| place[v as usize]);
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            if a != b {
                edges.push((a.min(b), a.max(b), if a < b { 1 } else { -1 }));
                let (x, y) = (root(&mut piece, a), root(&mut piece, b));
                piece[x as usize] = y;
            }
        }
    }
    edges.sort_unstable();
    let (mut open, mut volume) = (vec![false; piece.len()], vec![0f64; piece.len()]);
    for same in edges.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        if same.iter().map(|e| e.2).sum::<i32>() != 0 {
            open[root(&mut piece, same[0].0) as usize] = true;
        }
    }
    let of = |piece: &mut [u32], t: &[u32; 3]| root(piece, place[t[0] as usize]) as usize;
    let middle = places.first().copied().unwrap_or_default();
    for t in indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|v| sub(places[v as usize], middle));
        volume[of(&mut piece, t)] += f64::from(dot(a, cross(b, c)));
    }
    let mut sides = Vec::with_capacity(indices.len() / 3);
    for t in indices.as_chunks_mut::<3>().0 {
        let i = of(&mut piece, t);
        if !open[i] && volume[i] < 0.0 {
            t.swap(1, 2);
        }
        sides.push(open[i]);
    }
    sides
}

/// Spreads the low 10 bits, for an order in which near things are near.
fn spread(x: u32) -> u32 {
    let mut x = x & 0x3FF;
    x = (x | x << 16) & 0x0300_00FF;
    x = (x | x << 8) & 0x0300_F00F;
    x = (x | x << 4) & 0x030C_30C3;
    (x | x << 2) & 0x0924_9249
}

impl Cut {
    /// Cuts a mesh whose triangles start at `first` in the film's indices.
    fn add(&mut self, places: &[V3], indices: &[u32], first: u32, lean: &[V3], open: &[bool]) {
        let faces = indices.as_chunks::<3>().0;
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for &p in places {
            for k in 0..3 {
                (low[k], high[k]) = (low[k].min(p[k]), high[k].max(p[k]));
            }
        }
        let wide = (0..3).map(|k| high[k] - low[k]).fold(1e-9, f32::max);
        let mut order: Vec<(u32, u32)> = faces
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let sum = t.iter().fold([0.0; 3], |sum, &v| add(sum, places[v as usize], 1.0 / 3.0));
                let at = [0, 1, 2].map(|k| spread(((sum[k] - low[k]) / wide * 1023.0) as u32));
                (at[0] | at[1] << 1 | at[2] << 2, i as u32)
            })
            .collect();
        order.sort_unstable();
        // Each triangle's corners by vertex and, at an edge, the way they face.
        let keys: Vec<Option<[(u32, u32); 3]>> = faces
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| places[v as usize]);
                let n = cross(sub(b, a), sub(c, a));
                (dot(n, n) > 0.0).then(|| {
                    let n = unit(n);
                    let way = n.iter().fold(0, |w, x| w << 10 | ((x + 1.0) * 500.0) as u32);
                    t.map(|v| (v, if dot(lean[v as usize], n) > ROUND { SMOOTH } else { way }))
                })
            })
            .collect();
        // The triangles at each vertex.
        let mut from = vec![0u32; places.len() + 1];
        faces.iter().flatten().for_each(|&v| from[v as usize + 1] += 1);
        (0..places.len()).for_each(|v| from[v + 1] += from[v]);
        let (mut at_vertex, mut fill) = (vec![0u32; indices.len()], from.clone());
        for (i, t) in faces.iter().enumerate() {
            for &v in t {
                at_vertex[fill[v as usize] as usize] = i as u32;
                fill[v as usize] += 1;
            }
        }
        let (mut c0, mut t0) = (self.corners.len(), self.triangles.len());
        let mut here: Vec<(u32, u32)> = Vec::with_capacity(MOST);
        let mut rim: Vec<u32> = Vec::new();
        for back in [false, true] {
            let mut done: Vec<bool> = (0..faces.len()).map(|i| keys[i].is_none() || back && !open[i]).collect();
            let mut order = order.iter().map(|o| o.1);
            loop {
                // The triangle that brings the fewest corners of those along the rim, or else the
                // next one of the mesh.
                let new = |here: &[(u32, u32)], i: u32| keys[i as usize].iter().flatten().filter(|k| !here.contains(k)).count();
                rim.retain(|&i| !done[i as usize]);
                let best = rim.iter().map(|&i| (new(&here, i), i)).min_by_key(|b| b.0);
                let Some((_, i)) = best.or_else(|| order.find(|&i| !done[i as usize]).map(|i| (3, i))) else { break };
                let Some(own) = keys[i as usize] else { continue };
                if here.len() + new(&here, i) > MOST || self.triangles.len() - t0 == MOST {
                    self.close(&mut c0, &mut t0, back);
                    here.clear();
                    rim.clear();
                }
                let at = own.map(|k| {
                    here.iter().position(|h| *h == k).unwrap_or_else(|| {
                        here.push(k);
                        let face = if k.1 == SMOOTH { SMOOTH } else { first + 3 * i };
                        self.corners.push(Corner { vertex: k.0, face });
                        for &n in &at_vertex[from[k.0 as usize] as usize..from[k.0 as usize + 1] as usize] {
                            if !done[n as usize] && n != i && !rim.contains(&n) {
                                rim.push(n);
                            }
                        }
                        here.len() - 1
                    }) as u32
                });
                done[i as usize] = true;
                self.triangles.push(pack3(if back { [at[0], at[2], at[1]] } else { at }));
            }
            self.close(&mut c0, &mut t0, back);
            here.clear();
            rim.clear();
        }
    }

    fn close(&mut self, c0: &mut usize, t0: &mut usize, back: bool) {
        let (c, t) = (self.corners.len(), self.triangles.len());
        if t > *t0 {
            self.clusters.push(Cluster { corners: *c0 as u32..c as u32, triangles: *t0 as u32..t as u32, back });
        }
        (*c0, *t0) = (c, t);
    }
}

impl Bodies {
    pub fn new(film: &Film) -> Self {
        let places = film.vertices().as_chunks::<3>().0;
        let mut indices = film.indices().to_vec();
        let mut lean = vec![[0.0; 3]; places.len()];
        let mut open = Vec::with_capacity(film.meshes() as usize);
        for i in 0..film.meshes() {
            let m = film.mesh(i);
            let own = m.first_vertex as usize..(m.first_vertex + m.vertices) as usize;
            let mine = m.first_index as usize..(m.first_index + m.indices) as usize;
            open.push(turn_out(&places[own.clone()], &mut indices[mine.clone()]));
            normals(&places[own.clone()], &indices[mine], &mut lean[own.clone()]);
            lean[own].iter_mut().for_each(|n| *n = unit(*n));
        }
        // Shared out among a few threads, in runs of about as many triangles.
        let (total, threads) = (indices.len() / 3, 4);
        let mut runs = vec![0..0; threads];
        let (mut run, mut sum) = (0, 0);
        for i in 0..film.meshes() {
            sum += film.mesh(i).indices as usize / 3;
            runs[run].end = i + 1;
            if sum > (run + 1) * total / threads && run + 1 < threads {
                run += 1;
                runs[run] = i + 1..i + 1;
            }
        }
        let (indices_, lean_, open_) = (&indices, &lean, &open);
        let cuts: Vec<(Cut, Vec<u32>)> = std::thread::scope(|scope| {
            let started: Vec<_> = runs
                .into_iter()
                .map(|run| {
                    scope.spawn(move || {
                        let (mut cut, mut ends) = (Cut::default(), Vec::new());
                        for i in run {
                            let m = film.mesh(i);
                            let own = m.first_vertex as usize..(m.first_vertex + m.vertices) as usize;
                            let mine = m.first_index as usize..(m.first_index + m.indices) as usize;
                            cut.add(&places[own.clone()], &indices_[mine], m.first_index, &lean_[own], &open_[i as usize]);
                            ends.push(cut.clusters.len() as u32);
                        }
                        (cut, ends)
                    })
                })
                .collect();
            started.into_iter().map(|t| t.join().unwrap_or_default()).collect()
        });
        let mut cut = Cut::default();
        let mut of = Vec::with_capacity(film.meshes() as usize);
        for (more, ends) in cuts {
            let (c, t, k) = (cut.corners.len() as u32, cut.triangles.len() as u32, cut.clusters.len() as u32);
            cut.clusters.extend(more.clusters.into_iter().map(|own| Cluster {
                corners: own.corners.start + c..own.corners.end + c,
                triangles: own.triangles.start + t..own.triangles.end + t,
                back: own.back,
            }));
            cut.corners.extend(more.corners);
            cut.triangles.extend(more.triangles);
            for end in ends {
                of.push(of.last().map_or(0, |l: &Range<u32>| l.end)..end + k);
            }
        }
        Self { cut, of, indices, normals: lean }
    }
}

/// A box that all places of a frame lie in: they are stored as fractions of it.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub low: V3,
    pub size: V3,
}

impl Frame {
    /// 24, 24 and 16 bits.
    fn pack(&self, p: V3) -> [u32; 2] {
        let q = |i: usize, most: f32| ((p[i] - self.low[i]) / self.size[i] * most + 0.5).clamp(0.0, most) as u32;
        let (x, y, z) = (q(0, 16_777_215.0), q(1, 16_777_215.0), q(2, 65_535.0));
        [x << 8 | y & 0xFF, y >> 8 | z << 16]
    }
}

/// A normal as the game's materials read it: folded onto a square, 10 bits each way.
fn pack_normal(n: V3) -> u32 {
    let sum = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let (mut u, mut v) = (n[0] / sum, n[1] / sum);
    if n[2] < 0.0 {
        let one = |x: f32| if x >= 0.0 { 1.0 } else { -1.0 };
        (u, v) = ((1.0 - v.abs()) * one(u), (1.0 - u.abs()) * one(v));
    }
    let q = |x: f32| ((x + 1.0) * 511.5 + 0.5) as u32 & 0x3FF;
    1 << 31 | 512 << 20 | q(v) << 10 | q(u)
}

/// How many greys the picture on the stage's material has, from [`DARK`] to [`WHITE`].
pub const GREYS: u32 = 64;
pub const DARK: f32 = 0.012;
pub const WHITE: f32 = 0.90;

/// Where that picture has this grey, given as the light it returns.
fn pack_grey(light: f32) -> u32 {
    let at = ((light - DARK) / (WHITE - DARK)).clamp(0.0, 1.0);
    let u = (at * (GREYS - 1) as f32 + 0.5) / GREYS as f32;
    (u * 32767.0) as u32 | 16383 << 16
}

/// Vertices and clusters of a frame, as the game's memory has them.
#[derive(Default)]
pub struct Part {
    pub places: Vec<[u32; 2]>,
    pub normals: Vec<u32>,
    pub greys: Vec<u32>,
    pub heads: Vec<[u32; 4]>,
    pub triangles: Vec<u32>,
}

impl Part {
    fn clear(&mut self) {
        self.places.clear();
        self.normals.clear();
        self.greys.clear();
        self.heads.clear();
        self.triangles.clear();
    }

    /// The clusters' buffer into `words`, and its short form for the geometry. `like` is the first
    /// word of the prop's own.
    pub fn clusters(&self, like: u32, words: &mut Vec<u32>) -> u64 {
        let (n, nt, nc) = (self.heads.len() as u32, self.triangles.len() as u32, self.places.len() as u32);
        words.clear();
        words.extend([like & !0x7FFF | n, nt, nc]);
        words.extend(self.heads.iter().flatten());
        words.extend(&self.triangles);
        // Every corner is a vertex of its own.
        words.extend((0..nc).step_by(2).map(|i| i | (i + 1).min(nc.saturating_sub(1)) << 16));
        u64::from(n) | u64::from(nt) << 16 | u64::from(nc) << 40
    }
}

#[derive(Clone, Copy, Default)]
struct Point {
    /// Before the film's camera, and then on the stage.
    at: V3,
    normal: V3,
}

/// Which side of what a point is on.
const NEAR: u8 = 1 << 4;
const CUTS: u8 = 7 << 5;

/// What the light does at a moment, from the film's own values.
struct Grey<'a> {
    post: &'a [f32; POST],
    noise: &'a [f32],
    /// Lines across which the film turns white to black: `a x + b y + c`.
    cuts: Vec<V3>,
}

fn ramp(t: f32, a: f32, b: f32) -> f32 {
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}
fn mix(a: f32, b: f32, u: f32) -> f32 {
    a + (b - a) * u
}

impl<'a> Grey<'a> {
    fn new(film: &'a Film, post: &'a [f32; POST]) -> Self {
        let mut cuts = Vec::new();
        let (split, slant) = (post[0], post[4]);
        if split > 0.0 && split < 1.0 {
            cuts.push([1.0, 0.0, 0.5 - split]);
        }
        if slant > -0.83 && slant < 1.01 {
            for edge in [0.0, 1.0] {
                // `wiped` is 0, and 1, along these.
                let k = 34.0 / 512.0 * 4.0 / 3.0;
                cuts.push([-0.535 * 4.0 / 3.0 / k, -1.0 / 0.75 / k, (0.5 - slant - 0.535 * 4.0 / 3.0 * 0.5) / k + 0.5 - edge]);
            }
        }
        Self { post, noise: film.noise(), cuts }
    }

    fn side(&self, x: f32, y: f32) -> u8 {
        self.cuts.iter().enumerate().fold(0, |s, (i, c)| s | u8::from(c[0] * x + c[1] * y + c[2] >= 0.0) << (5 + i))
    }

    /// The film's `invert`, for a place known to be right or left of the split.
    fn invert(&self, mut v: f32, x: f32, y: f32, right: bool) -> f32 {
        if right {
            v = 1.0 - v;
        }
        let slant = self.post[4];
        if slant >= 1.01 {
            v = 1.0 - v;
        } else if slant > -0.83 {
            let (u, w) = (x + 0.5, 0.5 - y / 0.75);
            let m = ((w - slant - 0.535 * u * 4.0 / 3.0) / (34.0 / 512.0 * 4.0 / 3.0) + 0.5).clamp(0.0, 1.0);
            v = v * m + (1.0 - v) * (1.0 - m);
        }
        v
    }

    fn cell(&self, x: i32, y: i32) -> f32 {
        self.noise[((y & 255) * 256 + (x & 255)) as usize]
    }

    fn grain(&self, x: f32, y: f32) -> f32 {
        let (a, b) = (x.floor(), y.floor());
        let (u, v, i, j) = (x - a, y - b, a as i32, b as i32);
        mix(mix(self.cell(i, j), self.cell(i + 1, j), u), mix(self.cell(i, j + 1), self.cell(i + 1, j + 1), u), v)
    }

    fn fire(&self, value: f32, g: [f32; 2], c: V3, phase: f32, t: f32) -> f32 {
        let r = c[2];
        if r < 0.3 || g[1] < c[1] - 6.0 * r || g[1] > c[1] + 0.62 * r || (g[0] - c[0]).abs() > 2.1 * r {
            return value;
        }
        let one = |x: f32| x.clamp(0.0, 1.0);
        let (nt, raw) = (phase + t * 3.27, (g[0] - c[0]) / r);
        let edge = 2.1 - raw.abs();
        let strength = 0.39 * (1.0 - 0.61 * ramp(t, 91.27, 92.29) + 0.06 * ramp(t, 92.41, 93.01));
        let v = (c[1] - g[1]) / r;
        let u = raw + 0.14 * self.grain(raw + phase + nt * 0.42, v - nt) * v;
        let d = (u * 1.12) * (u * 1.12) + ((v - 1.22) * 0.57) * ((v - 1.22) * 0.57);
        let turb = self.grain(u * 2.0 + nt * 0.19, v * 1.2 - nt * 1.3)
            + 0.58 * self.grain(u * 4.0 - nt * 0.51, v * 2.1 - nt * 2.86)
            + 0.32 * self.grain(u * 11.0 + nt * 0.35, v * 5.0 - nt * 6.5);
        let m = (v - 0.74).min(0.0) * 1.52;
        let base = 1.13 - u * u - m * m;
        let energy = (1.12 - d * 0.77 + turb * (1.0 + 0.359 * v) * strength).max(base * one(2.08 - 1.38 * v));
        let lower = v + 0.059 - 0.311 * u * u + turb * 0.18;
        let solid = one(energy * 1.48) * one(lower * (3.3 - 1.7 * ramp(t, 90.0, 91.0))) * one(edge * 2.31);
        let halo = (-d * 0.84).exp() * 0.34 * one((lower + 0.60) * 1.55) * one(edge * 1.3);
        value.max(solid + (1.0 - solid) * halo)
    }

    /// The film's candles (1), and its glowing moon (2).
    fn lunar(&self, v: f32, x: f32, y: f32) -> f32 {
        let post = self.post;
        let g = [(x + 0.5) * 512.0, (0.5 - y / 0.75) * 384.0];
        match self.glows() {
            0 => v,
            1 => {
                let lit = (0..2).fold(v, |v, s| {
                    self.fire(v, g, [post[25 + 3 * s], post[26 + 3 * s], post[27 + 3 * s]], (s * 144) as f32, post[23])
                });
                lit.max(post[24])
            }
            _ => {
                let d = ((g[0] - post[25]).hypot(g[1] - post[26]) - post[27]).max(0.0);
                let near = (-d / 99.0).exp() * 46.0 + (-d / 17.0).exp() * 112.0 + (-d / 3.0).exp() * 93.0;
                let glow = near + post[28] * ((-d / 188.0).exp() * 78.0 + (-d / 42.0).exp() * 48.0);
                v.max(glow.min(255.0) * post[24] / 255.0)
            }
        }
    }

    fn glows(&self) -> u32 {
        (self.post[22] + 0.5) as u32
    }

    /// `dark` is what black returns.
    fn at(&self, tone: f32, x: f32, y: f32, right: bool, dark: f32) -> u32 {
        pack_grey(mix(dark, WHITE, self.lunar(self.invert(tone, x, y, right), x, y).clamp(0.0, 1.0)))
    }

    fn right(&self, x: f32) -> bool {
        x + 0.5 >= self.post[0].max(0.0)
    }
}

/// How the stage is built.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Set {
    /// In metres.
    pub wide: f32,
    /// To be seen only from this far in front of its middle, in widths: from there it looks just as
    /// the film was framed, with nothing beside it. 0 is a stage to walk around.
    pub away: f32,
}

impl Set {
    /// From the gate's space to the prop's own, in metres: x to the right, y into the stage, z up.
    fn local(&self, p: V3) -> V3 {
        let k = if self.away > 0.0 { 1.0 - p[2] / self.away } else { 1.0 };
        [p[0] * k * self.wide, -p[2] * self.wide, (p[1] * k + HALF[1] + BAR) * self.wide]
    }

    /// The box all of it is in.
    pub fn frame(&self) -> Frame {
        let (side, low, high) = if self.away > 0.0 { (0.5 + WINGS, 0.17, 1.12) } else { (HALF[0] + BAR + 0.01, 0.01, 0.80) };
        Frame {
            low: [-side * self.wide, -0.02 * self.wide, -low * self.wide],
            size: [2.0 * side * self.wide, 0.68 * self.wide, high * self.wide],
        }
    }
}

/// How wide the black beside the opening is where only the film is to be seen.
const WINGS: f32 = 0.6;

/// Builds frames, one after another.
#[derive(Default)]
pub struct Build {
    pub parts: [Part; PARTS],
    now: usize,
    /// Triangles that did not fit.
    pub lost: usize,
    draws: Vec<Draw>,
    bent: Vec<V3>,
    lean: Vec<V3>,
    points: Vec<Point>,
    sides: Vec<u8>,
    loose: Loose,
}

/// Cut triangles on their way into a cluster.
#[derive(Default)]
struct Loose {
    at: Vec<V3>,
    normals: Vec<u32>,
    greys: Vec<u32>,
    triangles: Vec<u32>,
}

impl Loose {
    fn clear(&mut self) {
        self.at.clear();
        self.normals.clear();
        self.greys.clear();
        self.triangles.clear();
    }
}

/// The part of a polygon where `a x + b y + c z + d >= 0`.
fn clip(from: &[Point], to: &mut Vec<Point>, plane: [f32; 4]) {
    to.clear();
    let away = |p: &Point| dot([plane[0], plane[1], plane[2]], p.at) + plane[3];
    for (i, a) in from.iter().enumerate() {
        let b = &from[(i + 1) % from.len()];
        let (x, y) = (away(a), away(b));
        if x >= 0.0 {
            to.push(*a);
        }
        if (x >= 0.0) != (y >= 0.0) {
            let k = x / (x - y);
            to.push(Point { at: add(scale(a.at, 1.0 - k), b.at, k), normal: add(scale(a.normal, 1.0 - k), b.normal, k) });
        }
    }
}

/// From the film's camera to the stage.
#[derive(Clone, Copy)]
struct Gate {
    lens: Lens,
    map: [f32; 2],
}

impl Gate {
    fn deep(&self) -> bool {
        self.lens.near > 0.0
    }

    fn place(&self, v: V3) -> V3 {
        let (d, [sx, sy], [a, b]) = (-v[2], self.lens.scale, self.map);
        if self.deep() {
            return [v[0] * sx * HALF[0] / d, v[1] * sy * HALF[1] / d, a + b / d];
        }
        // What is too far back or front is pressed against the stage's ends.
        let over = DEPTH * 0.12;
        let mut z = a * d + b;
        if z < -DEPTH {
            let x = -DEPTH - z;
            z = -DEPTH - over * x / (x + 1.0);
        }
        if z > 0.0 {
            z = over * z / (z + 1.0);
        }
        [v[0] * sx * HALF[0], v[1] * sy * HALF[1], z]
    }

    /// The rows that turn an object's normals to the stage's, for a vertex at `v` before the camera.
    fn lean(&self, m: &[f32; 12], v: V3) -> [V3; 3] {
        let row = |i: usize| [m[4 * i], m[4 * i + 1], m[4 * i + 2]];
        let (a, b, c) = (row(0), row(1), row(2));
        let [sx, sy] = self.lens.scale;
        let (x, y, z) = if self.deep() {
            let d = -v[2];
            (add(scale(a, d), c, v[0]), add(scale(b, d), c, v[1]), scale(c, self.map[1]))
        } else {
            (a, b, scale(c, -self.map[0]))
        };
        let (x, y) = (scale(x, sx * HALF[0]), scale(y, sy * HALF[1]));
        [cross(y, z), cross(z, x), cross(x, y)]
    }
}

/// A cluster's record: its counts, and where its triangles and corners start. The rest is a ball around
/// it, by which the renderer drops it when it is out of sight: here one larger than any stage, or
/// clusters would go missing from some places. Out of sight, the stage is dropped as a whole.
fn head(corners: usize, triangles: usize, t0: usize, c0: usize) -> [u32; 4] {
    const RADIUS: u32 = 0x5C00; // 256 m as a half float.
    let counts = (corners - 1) as u32 | ((triangles - 1) as u32) << 7;
    [counts | RADIUS << 16, (t0 as u32) << 16 | c0 as u32, 0x007F_F7FF, 0x7DF0_0809]
}

impl Build {
    /// The stage at a frame of the film (60 a second).
    pub fn frame(&mut self, film: &Film, bodies: &Bodies, frame: f32, set: Set) {
        self.parts.iter_mut().for_each(Part::clear);
        (self.now, self.lost) = (0, 0);
        let shot = film.shot(frame.round() as i32);
        let lens = film.lens(shot, frame);
        let post = film.post(shot, frame.round() as i32);
        let gate = Gate { lens, map: depth_map(&lens, post[34], post[35]) };
        let grey = Grey::new(film, post);
        let space = set.frame();
        let mut draws = std::mem::take(&mut self.draws);
        draws.clear();
        self.bent.clear();
        film.pose(shot, frame, &mut draws, &mut self.bent);
        self.lean.clear();
        self.lean.resize(self.bent.len(), [0.0; 3]);
        self.set(&grey, post[1], &space, set);
        for draw in &draws {
            self.draw(film, bodies, draw, &gate, &grey, &space, set);
        }
        self.draws = draws;
        self.flush(&space);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(&mut self, film: &Film, bodies: &Bodies, draw: &Draw, gate: &Gate, grey: &Grey, space: &Frame, set: Set) {
        let mesh = film.mesh(draw.mesh);
        let count = mesh.vertices as usize;
        let mine = &bodies.indices[mesh.first_index as usize..][..mesh.indices as usize];
        let (places, lean): (&[V3], &[V3]) = match draw.source {
            Source::Still(v) => {
                (&film.vertices().as_chunks::<3>().0[v as usize..][..count], &bodies.normals[v as usize..][..count])
            }
            Source::Posed(v) => {
                let own = v as usize..v as usize + count;
                normals(&self.bent[own.clone()], mine, &mut self.lean[own.clone()]);
                (&self.bent[own.clone()], &self.lean[own])
            }
        };
        let m = &draw.matrix;
        let turned = |p: V3| [0, 1, 2].map(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]);
        let flat = (!gate.deep()).then(|| gate.lean(m, [0.0; 3]));
        // On the stage already, but in perspective: there a triangle may have to be cut before.
        self.points.clear();
        self.sides.clear();
        let (mut all, mut any) = (0xFF, 0);
        for (p, n) in places.iter().zip(lean) {
            let v = turned(*p);
            let near = -v[2] < gate.lens.near.max(1e-4);
            let at = if gate.deep() && near { v } else { gate.place(v) };
            let rows = flat.unwrap_or_else(|| gate.lean(m, v));
            let side = if near {
                NEAR
            } else {
                u8::from(at[0] > HALF[0])
                    | u8::from(at[0] < -HALF[0]) << 1
                    | u8::from(at[1] > HALF[1]) << 2
                    | u8::from(at[1] < -HALF[1]) << 3
                    | grey.side(at[0], at[1])
            };
            (all, any) = (all & side, any | side);
            self.points.push(Point { at, normal: unit(rows.map(|r| dot(r, *n))) });
            self.sides.push(side);
        }
        if all & !CUTS != 0 || count == 0 {
            return;
        }
        let axes = |i: usize| [m[4 * i], m[4 * i + 1], m[4 * i + 2]];
        let mirrored = dot(axes(0), cross(axes(1), axes(2))) < 0.0;
        // A face's own normal, for corners at an edge.
        let facing = |points: &[Point], face: u32| {
            let t = &bodies.indices[face as usize..][..3];
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| places[i as usize]);
            let rows = flat.unwrap_or_else(|| gate.lean(m, turned(a)));
            let _ = points;
            unit(rows.map(|r| dot(r, cross(sub(b, a), sub(c, a)))))
        };
        let plain = any & !CUTS == 0 && grey.cuts.is_empty();
        let clusters = bodies.of[draw.mesh as usize].clone();
        for cluster in &bodies.cut.clusters[clusters.start as usize..clusters.end as usize] {
            let corners = &bodies.cut.corners[cluster.corners.start as usize..cluster.corners.end as usize];
            let triangles = &bodies.cut.triangles[cluster.triangles.start as usize..cluster.triangles.end as usize];
            let (mut all, mut any) = (0xFF, 0);
            if !plain {
                for c in corners {
                    let side = self.sides[c.vertex as usize];
                    (all, any) = (all & side, any | side);
                }
                if all & !CUTS != 0 {
                    continue;
                }
            }
            let turn = mirrored != cluster.back;
            let sign = if turn { -1.0 } else { 1.0 };
            let normal = |c: &Corner| {
                let n = if c.face == SMOOTH { self.points[c.vertex as usize].normal } else { facing(&self.points, c.face) };
                scale(n, sign)
            };
            if plain || (any & !CUTS == 0 && all & CUTS == any & CUTS) {
                // Whole, and of one light.
                let Some(part) = room(&mut self.parts, &mut self.now, corners.len(), triangles.len()) else {
                    self.lost += triangles.len();
                    continue;
                };
                let (c0, t0) = (part.places.len(), part.triangles.len());
                let first = self.points[corners[0].vertex as usize].at;
                let right = grey.right(first[0]);
                let even = grey.glows() == 0 && grey.cuts.len() < 2;
                let same = grey.at(draw.tone, first[0], first[1], right, 0.028);
                for c in corners {
                    let p = self.points[c.vertex as usize].at;
                    part.places.push(space.pack(set.local(p)));
                    part.normals.push(pack_normal(outward(normal(c))));
                    part.greys.push(if even { same } else { grey.at(draw.tone, p[0], p[1], right, 0.028) });
                }
                part.heads.push(head(corners.len(), triangles.len(), t0, c0));
                // The clusters of a back are wound already; only a mirror turns them again.
                if mirrored {
                    part.triangles.extend(triangles.iter().map(|t| t & 0x7F | (t >> 14 & 0x7F) << 7 | (t >> 7 & 0x7F) << 14));
                } else {
                    part.triangles.extend(triangles);
                }
                continue;
            }
            for t in triangles {
                let mut of = [t & 0x7F, t >> 7 & 0x7F, t >> 14 & 0x7F].map(|i| corners[i as usize]);
                if mirrored {
                    of.swap(1, 2);
                }
                let sides = of.map(|c| self.sides[c.vertex as usize]);
                if sides[0] & sides[1] & sides[2] & !CUTS != 0 {
                    continue;
                }
                let mut points = of.map(|c| Point { at: self.points[c.vertex as usize].at, normal: normal(&c) }).to_vec();
                let mut next = Vec::with_capacity(8);
                if gate.deep() && (sides[0] | sides[1] | sides[2]) & NEAR != 0 {
                    for (p, c) in points.iter_mut().zip(of) {
                        p.at = turned(places[c.vertex as usize]);
                    }
                    clip(&points, &mut next, [0.0, 0.0, -1.0, -gate.lens.near]);
                    next.iter_mut().for_each(|p| p.at = gate.place(p.at));
                    std::mem::swap(&mut points, &mut next);
                }
                for (k, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)] {
                    let mut plane = [0.0, 0.0, 0.0, HALF[k]];
                    plane[k] = -sign;
                    clip(&points, &mut next, plane);
                    std::mem::swap(&mut points, &mut next);
                }
                let mut pieces = vec![points];
                for c in &grey.cuts {
                    pieces = pieces
                        .into_iter()
                        .flat_map(|piece| {
                            let mut two = [Vec::new(), Vec::new()];
                            clip(&piece, &mut two[0], [c[0], c[1], 0.0, c[2]]);
                            clip(&piece, &mut two[1], [-c[0], -c[1], 0.0, -c[2]]);
                            two
                        })
                        .filter(|p| p.len() > 2)
                        .collect();
                }
                for piece in pieces.iter().filter(|p| p.len() > 2) {
                    if self.loose.at.len() + piece.len() > MOST || self.loose.triangles.len() + piece.len() > MOST {
                        flush(&mut self.loose, &mut self.parts, &mut self.now, &mut self.lost, space);
                    }
                    let middle = piece.iter().map(|p| p.at[0]).sum::<f32>() / piece.len() as f32;
                    let first = self.loose.at.len() as u32;
                    for p in piece {
                        self.loose.at.push(set.local(p.at));
                        self.loose.normals.push(pack_normal(outward(p.normal)));
                        self.loose.greys.push(grey.at(draw.tone, p.at[0], p.at[1], grey.right(middle), 0.028));
                    }
                    for i in 1..piece.len() as u32 - 1 {
                        self.loose.triangles.push(pack3([first, first + i, first + i + 1]));
                    }
                }
            }
        }
    }

    /// The stage itself: a wall behind the film, and a frame round its opening.
    fn set(&mut self, grey: &Grey, background: f32, space: &Frame, set: Set) {
        self.flush(space);
        let back = -DEPTH * 1.13;
        let (bar, [w, h]) = (BAR, HALF);
        let e = if set.away > 0.0 { WINGS - 0.01 } else { bar };
        // Fine enough for the light that plays on it, and cut along the film's lines.
        let cells = match grey.glows() {
            0 => [4, 3],
            1 => [192, 144],
            _ => [64, 48],
        };
        let step = [2.0 * w / cells[0] as f32, 2.0 * h / cells[1] as f32];
        let block = 8;
        for by in (0..cells[1]).step_by(block) {
            for bx in (0..cells[0]).step_by(block) {
                let (nx, ny) = (block.min(cells[0] - bx), block.min(cells[1] - by));
                let corner = |i: usize, j: usize| [-w + step[0] * (bx + i) as f32, -h + step[1] * (by + j) as f32, back];
                let whole = {
                    let s = [corner(0, 0), corner(nx, 0), corner(0, ny), corner(nx, ny)].map(|p| grey.side(p[0], p[1]));
                    s.iter().all(|x| *x == s[0])
                };
                if whole {
                    self.flush(space);
                    let right = grey.right(corner(nx, 0)[0] - step[0] * 0.5);
                    for j in 0..=ny {
                        for i in 0..=nx {
                            let p = corner(i, j);
                            self.point(p, [0.0, 0.0, 1.0], grey.at(background, p[0], p[1], right, DARK), set);
                        }
                    }
                    let row = nx as u32 + 1;
                    for j in 0..ny as u32 {
                        for i in 0..nx as u32 {
                            let a = j * row + i;
                            self.loose.triangles.extend([[a, a + 1, a + row], [a + 1, a + row + 1, a + row]].map(pack3));
                        }
                    }
                    self.flush(space);
                    continue;
                }
                for (i, j) in (0..ny).flat_map(|j| (0..nx).map(move |i| (i, j))) {
                    let around = [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)];
                    let mut pieces = vec![around.map(|at| Point { at, normal: [0.0, 0.0, 1.0] }).to_vec()];
                    for c in &grey.cuts {
                        pieces = pieces
                            .into_iter()
                            .flat_map(|piece| {
                                let mut two = [Vec::new(), Vec::new()];
                                clip(&piece, &mut two[0], [c[0], c[1], 0.0, c[2]]);
                                clip(&piece, &mut two[1], [-c[0], -c[1], 0.0, -c[2]]);
                                two
                            })
                            .filter(|p| p.len() > 2)
                            .collect();
                    }
                    for piece in &pieces {
                        if self.loose.at.len() + piece.len() > MOST {
                            self.flush(space);
                        }
                        let middle = piece.iter().map(|p| p.at[0]).sum::<f32>() / piece.len() as f32;
                        let first = self.loose.at.len() as u32;
                        for p in piece {
                            self.point(p.at, p.normal, grey.at(background, p.at[0], p.at[1], grey.right(middle), DARK), set);
                        }
                        for i in 1..piece.len() as u32 - 1 {
                            self.loose.triangles.push(pack3([first, first + i, first + i + 1]));
                        }
                    }
                }
            }
        }
        self.flush(space);
        let (deep, black) = (back - 0.014, pack_grey(if set.away > 0.0 { DARK } else { 0.045 }));
        let floor = if set.away > 0.0 { -bar } else { deep };
        // The wall's back, and the frame. The lower bar reaches back as the stage's floor.
        for (low, high, front) in [
            ([-w, -h, deep], [w, h, back], false),
            ([-w - e, -h - bar, floor], [w + e, -h, 0.004], true),
            ([-w - e, h, -bar], [w + e, h + bar, 0.004], true),
            ([-w - e, -h, -bar], [-w, h, 0.004], true),
            ([w, -h, -bar], [w + e, h, 0.004], true),
        ] {
            for axis in 0..3 {
                for end in [false, true] {
                    if axis == 2 && end && !front {
                        continue;
                    }
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    let mut normal = [0.0; 3];
                    normal[axis] = if end { 1.0 } else { -1.0 };
                    let first = self.loose.at.len() as u32;
                    for (a, b) in [(false, false), (true, false), (true, true), (false, true)] {
                        let mut p = [0.0; 3];
                        p[axis] = if end { high[axis] } else { low[axis] };
                        p[u] = if a { high[u] } else { low[u] };
                        p[v] = if b { high[v] } else { low[v] };
                        self.point(p, normal, black, set);
                    }
                    for t in [[0, 1, 2], [0, 2, 3]] {
                        let t = if end { t } else { [t[0], t[2], t[1]] };
                        self.loose.triangles.push(pack3(t.map(|i| first + i)));
                    }
                }
            }
        }
    }

    fn point(&mut self, p: V3, normal: V3, grey: u32, set: Set) {
        self.loose.at.push(set.local(p));
        self.loose.normals.push(pack_normal(outward(normal)));
        self.loose.greys.push(grey);
    }

    fn flush(&mut self, space: &Frame) {
        flush(&mut self.loose, &mut self.parts, &mut self.now, &mut self.lost, space);
    }

    pub fn triangles(&self) -> usize {
        self.parts.iter().map(|p| p.triangles.len()).sum()
    }
}

fn outward(n: V3) -> V3 {
    [n[0], -n[2], n[1]]
}

/// The part that has room for this much more.
fn room<'a>(parts: &'a mut [Part; PARTS], now: &mut usize, corners: usize, triangles: usize) -> Option<&'a mut Part> {
    let full = |p: &Part| {
        p.places.len() + corners > CORNERS || p.triangles.len() + triangles > TRIANGLES || p.heads.len() == CLUSTERS
    };
    if full(&parts[*now]) {
        if *now + 1 == PARTS {
            return None;
        }
        *now += 1;
    }
    Some(&mut parts[*now])
}

fn flush(loose: &mut Loose, parts: &mut [Part; PARTS], now: &mut usize, lost: &mut usize, space: &Frame) {
    if !loose.triangles.is_empty() {
        match room(parts, now, loose.at.len(), loose.triangles.len()) {
            Some(part) => {
                part.heads.push(head(loose.at.len(), loose.triangles.len(), part.triangles.len(), part.places.len()));
                part.places.extend(loose.at.iter().map(|&p| space.pack(p)));
                part.normals.extend(&loose.normals);
                part.greys.extend(&loose.greys);
                part.triangles.extend(&loose.triangles);
            }
            None => *lost += loose.triangles.len(),
        }
    }
    loose.clear();
}
