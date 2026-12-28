//! The film as data: meshes, shape keys, and per-frame transforms, cameras and post values.
//!
//! `film.zst` holds what Blender evaluated for each 60 Hz frame of the v8 project: one matrix per
//! moving object, one weight per active shape key. [`Film::pose`] turns a moment into a draw list.

use std::ops::Range;
use std::path::Path;

pub const POST: usize = 40;
pub const RATE: f64 = 60.0;

struct Sections {
    words: Vec<u32>,
    table: Vec<([u8; 4], Range<usize>)>,
}

impl Sections {
    fn range(&self, tag: &[u8; 4]) -> Result<Range<usize>, String> {
        self.table
            .iter()
            .find(|(t, _)| t == tag)
            .map(|(_, r)| r.clone())
            .ok_or_else(|| format!("film data lacks {}", String::from_utf8_lossy(tag)))
    }
}

struct Strip {
    /// Frame number of the first baked frame, which lies a little before `first` for the echoes.
    start: i32,
    frames: usize,
    first: i32,
    last: i32,
    objects: Range<usize>,
    /// Where this strip's rows start in the camera and post tables.
    rows: usize,
}

#[derive(Clone, Copy)]
pub struct Mesh {
    pub first_vertex: u32,
    pub vertices: u32,
    pub first_index: u32,
    pub indices: u32,
}

/// Adds each triangle's normal, as long as its area, to its corners' in `out`.
pub fn normals(places: &[[f32; 3]], corners: &[u32], out: &mut [[f32; 3]]) {
    use crate::view::{add, cross, sub};
    for t in corners.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| places[i as usize]);
        let n = cross(sub(b, a), sub(c, a));
        for &i in t {
            out[i as usize] = add(out[i as usize], n, 1.0);
        }
    }
}

/// Where a draw's vertices are.
#[derive(Clone, Copy, PartialEq)]
pub enum Source {
    Still(u32),
    /// Offset, in vertices, into the posed vertices.
    Posed(u32),
}

#[derive(Clone, Copy)]
pub struct Draw {
    pub first_index: u32,
    pub indices: u32,
    pub source: Source,
    /// Object to film camera, three rows.
    pub matrix: [f32; 12],
    pub tone: f32,
    /// Part of a glowing sword arc.
    pub arc: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// Camera x and y to -1..1 across the gate (over distance in perspective).
    pub scale: [f32; 2],
    /// 0 for an orthographic camera.
    pub near: f32,
    pub far: f32,
}

pub struct Film {
    data: Sections,
    strips: Vec<Strip>,
    vert: Range<usize>,
    indx: Range<usize>,
    mesh: Range<usize>,
    keyt: Range<usize>,
    keyi: Range<usize>,
    keyd: Range<usize>,
    objs: Range<usize>,
    okey: Range<usize>,
    visb: Range<usize>,
    mats: Range<usize>,
    wgts: Range<usize>,
    cams: Range<usize>,
    camp: Range<usize>,
    post: Range<usize>,
    nois: Range<usize>,
}

fn floats(words: &[u32]) -> &[f32] {
    // SAFETY: `u32` and `f32` have one size and alignment, and every bit pattern is a valid `f32`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len()) }
}

fn lerp(a: &[f32], b: &[f32], u: f32) -> [f32; 12] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u)
}

fn compose(a: &[f32; 12], b: &[f32; 12]) -> [f32; 12] {
    std::array::from_fn(|i| {
        let (r, c) = (i / 4 * 4, i % 4);
        let sum = f64::from(a[r]) * f64::from(b[c])
            + f64::from(a[r + 1]) * f64::from(b[4 + c])
            + f64::from(a[r + 2]) * f64::from(b[8 + c]);
        (sum + if c == 3 { f64::from(a[r + 3]) } else { 0.0 }) as f32
    })
}

impl Film {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bad = |what: &str| format!("{}: {what}", path.display());
        let packed = std::fs::read(path).map_err(|e| bad(&e.to_string()))?;
        let raw = zstd::stream::decode_all(&packed[..]).map_err(|e| bad(&e.to_string()))?;
        drop(packed);
        let words: Vec<u32> =
            raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        if words.len() < 3 || words[0].to_le_bytes() != *b"BA3D" || words[1] != 1 {
            return Err(bad("not film data of this version"));
        }
        let count = words[2] as usize;
        let mut at = 3 + 2 * count;
        let mut table = Vec::new();
        for i in 0..count {
            let size = *words.get(4 + 2 * i).ok_or_else(|| bad("cut short"))? as usize;
            table.push((words[3 + 2 * i].to_le_bytes(), at..at + size));
            at += size;
        }
        if at != words.len() {
            return Err(bad("cut short"));
        }
        let data = Sections { words, table };
        let strips = data.words[data.range(b"STRP")?]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|s| Strip {
                start: s[0] as i32,
                frames: s[1] as usize,
                first: s[2] as i32,
                last: s[3] as i32,
                objects: s[4] as usize..(s[4] + s[5]) as usize,
                rows: s[6] as usize,
            })
            .collect();
        Ok(Self {
            strips,
            vert: data.range(b"VERT")?,
            indx: data.range(b"INDX")?,
            mesh: data.range(b"MESH")?,
            keyt: data.range(b"KEYT")?,
            keyi: data.range(b"KEYI")?,
            keyd: data.range(b"KEYD")?,
            objs: data.range(b"OBJS")?,
            okey: data.range(b"OKEY")?,
            visb: data.range(b"VISB")?,
            mats: data.range(b"MATS")?,
            wgts: data.range(b"WGTS")?,
            cams: data.range(b"CAMS")?,
            camp: data.range(b"CAMP")?,
            post: data.range(b"POST")?,
            nois: data.range(b"NOIS")?,
            data,
        })
    }

    fn u(&self, r: &Range<usize>) -> &[u32] {
        &self.data.words[r.clone()]
    }

    fn f(&self, r: &Range<usize>) -> &[f32] {
        floats(self.u(r))
    }

    pub fn vertices(&self) -> &[f32] {
        self.f(&self.vert)
    }

    pub fn indices(&self) -> &[u32] {
        self.u(&self.indx)
    }

    pub fn noise(&self) -> &[f32] {
        self.f(&self.nois)
    }

    pub fn frames(&self) -> i32 {
        self.strips.last().map_or(1, |s| s.last)
    }

    fn mesh(&self, i: u32) -> Mesh {
        let m = &self.u(&self.mesh)[6 * i as usize..][..6];
        Mesh { first_vertex: m[0], vertices: m[1], first_index: m[2], indices: m[3] }
    }

    /// The normals of all vertices as they are before shape keys bend them, of any length.
    pub fn still_normals(&self) -> Vec<[f32; 3]> {
        let places = self.vertices().as_chunks::<3>().0;
        let mut all = vec![[0.0; 3]; places.len()];
        for i in 0..self.mesh.len() as u32 / 6 {
            let m = self.mesh(i);
            let own = m.first_vertex as usize..(m.first_vertex + m.vertices) as usize;
            let corners = &self.indices()[m.first_index as usize..][..m.indices as usize];
            normals(&places[own.clone()], corners, &mut all[own]);
        }
        all
    }

    /// The shot showing at `frame` (1-based, 60 a second).
    pub fn shot(&self, frame: i32) -> usize {
        self.strips.iter().rposition(|s| s.first <= frame).unwrap_or(0)
    }

    fn row(&self, shot: usize, frame: f32) -> (usize, usize, f32) {
        let s = &self.strips[shot];
        let at = (frame - s.start as f32).clamp(0.0, (s.frames - 1) as f32);
        let a = at as usize;
        (a, (a + 1).min(s.frames - 1), at - a as f32)
    }

    pub fn post(&self, shot: usize, frame: i32) -> &[f32; POST] {
        let (a, ..) = self.row(shot, frame as f32);
        let at = (self.strips[shot].rows + a) * POST;
        self.f(&self.post)[at..at + POST].try_into().unwrap()
    }

    pub fn lens(&self, shot: usize, frame: f32) -> Lens {
        let (a, b, u) = self.row(shot, frame);
        let rows = self.strips[shot].rows;
        let camp = self.f(&self.camp);
        let get = |i: usize| {
            let (x, y) = (camp[8 * (rows + a) + i], camp[8 * (rows + b) + i]);
            x + (y - x) * u
        };
        if get(0) > 0.0 {
            let half = 0.5 * get(3).abs() / get(2);
            Lens { scale: [1.0 / half, 4.0 / 3.0 / half], near: get(6), far: get(7) }
        } else {
            let half = 0.5 * get(1);
            Lens { scale: [1.0 / half, 4.0 / 3.0 / half], near: 0.0, far: 0.0 }
        }
    }

    /// Adds everything the film camera sees at `frame` (which may lie between two) to `draws`, in
    /// the project's object order, and the vertices bent by shape keys to `posed`.
    pub fn pose(&self, shot: usize, frame: f32, draws: &mut Vec<Draw>, posed: &mut Vec<[f32; 3]>) {
        let s = &self.strips[shot];
        let (a, b, u) = self.row(shot, frame);
        let cams = self.f(&self.cams);
        let cam = |i: usize| &cams[12 * (s.rows + i)..][..12];
        let view = lerp(cam(a), cam(b), u);
        let (mats, wgts, visb) = (self.f(&self.mats), self.f(&self.wgts), self.u(&self.visb));
        let (okey, keyt, vert) = (self.u(&self.okey), self.u(&self.keyt), self.vertices());
        let (keyi, keyd) = (self.u(&self.keyi), self.f(&self.keyd));
        let seen = |bit: usize| visb[bit / 32] >> (bit % 32) & 1 != 0;
        for o in self.u(&self.objs)[8 * s.objects.start..8 * s.objects.end].as_chunks::<8>().0 {
            let (first, count) = (o[2] as usize, o[3] as usize);
            if a < first || a >= first + count {
                continue;
            }
            let (i, j) = (a - first, (b - first).min(count - 1));
            if !seen(o[7] as usize + i) && !(u > 0.0 && seen(o[7] as usize + j)) {
                continue;
            }
            let still = o[1] >> 9 & 1 != 0;
            let mat = |k: usize| &mats[12 * (o[4] as usize + if still { 0 } else { k })..][..12];
            let model = lerp(mat(i), mat(j), u);
            let mesh = self.mesh(o[0]);
            let mut source = Source::Still(mesh.first_vertex);
            if o[6] != 0 {
                let base = posed.len();
                let mut bent = false;
                for key in okey[2 * o[5] as usize..][..2 * o[6] as usize].as_chunks::<2>().0 {
                    let (x, y) = (wgts[key[1] as usize + i], wgts[key[1] as usize + j]);
                    let w = x + (y - x) * u;
                    if w.abs() < 1e-6 {
                        continue;
                    }
                    if !bent {
                        bent = true;
                        let from = &vert[3 * mesh.first_vertex as usize..][..3 * mesh.vertices as usize];
                        posed.extend_from_slice(from.as_chunks::<3>().0);
                    }
                    let (at, n) = (keyt[2 * key[0] as usize] as usize, keyt[2 * key[0] as usize + 1] as usize);
                    let deltas = keyd[3 * at..3 * (at + n)].as_chunks::<3>().0;
                    for (&v, d) in keyi[at..at + n].iter().zip(deltas) {
                        let p = &mut posed[base + v as usize];
                        for c in 0..3 {
                            p[c] += w * d[c];
                        }
                    }
                }
                if bent {
                    source = Source::Posed(base as u32);
                }
            }
            draws.push(Draw {
                first_index: mesh.first_index,
                indices: mesh.indices,
                source,
                matrix: compose(&view, &model),
                tone: (o[1] & 0xff) as f32 / 255.0,
                arc: o[1] >> 8 & 1 != 0,
            });
        }
    }
}
