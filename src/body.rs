//! The stage as a model of the game's.
//!
//! The game draws a prop from its drawable: materials, levels of detail, and geometries of packed
//! vertices and small clusters of triangles. [`Body`] is a set of geometries of the mod's own, in
//! memory the game's renderer reads. While the stage is up they stand in for those of one prop's
//! model. There are several sets: one is shown while the next moment of the film is written to another.

use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use crate::game::{BUFFER_CREATE, CARD_ALLOCATE, Title, bytes_of};
use crate::solid::{CLUSTERS, CORNERS, Frame, PARTS, Part, TRIANGLES};
use crate::space::V3;

/// Moments of the film in memory: one shown, one written, and those the card may still draw.
pub const SETS: usize = 4;

// A drawable, and what hangs from it.
const MATERIALS: usize = 0x10;
const BOUNDS: usize = 0x20;
const LODS: usize = 0x50;
const LOD_FAR: usize = 0x70;
const LOD_MASKS: usize = 0x80;
/// Its bounds and levels of detail: what is exchanged, in words of 8 bytes.
const SHAPE: usize = (0x90 - BOUNDS) / 8;

/// Room for a part's vertices' header, before its channels.
const HEADER: usize = 128;
const CLUSTER_ROOM: usize = 12 + 16 * CLUSTERS + 4 * TRIANGLES + 2 * CORNERS + 4;

/// Memory for the mod's own copies of the game's records. It is never freed: the game may still
/// look at it long after the mod let go.
fn room(len: usize) -> usize {
    vec![0u128; len.div_ceil(16)].leak().as_mut_ptr() as usize
}

/// Writes into one of those copies.
fn set<T: Copy>(at: usize, value: T) {
    // SAFETY: only used on addresses inside what `room` gave.
    unsafe { (at as *mut T).write_unaligned(value) };
}

impl Title {
    fn copy(&self, from: usize, len: usize, whole: usize) -> Result<usize, String> {
        let own = room(whole.max(len));
        // SAFETY: `own` was just made at least this long.
        let to = unsafe { std::slice::from_raw_parts_mut(own as *mut u8, len) };
        if from == 0 || !self.0.memory().read(from, to) {
            return Err(format!("nothing to copy at {from:#x}"));
        }
        Ok(own)
    }
}

/// Memory of the game's that its renderer draws from.
#[derive(Clone, Copy)]
struct Store {
    at: usize,
    len: usize,
}

impl Store {
    fn new(t: Title, len: usize, memory: u64) -> Result<Self, String> {
        let len = len.next_multiple_of(256);
        let at = t.call(CARD_ALLOCATE, &[0, memory, len as u64, 256]);
        if at < 0x1_0000 || at >> 40 != 0 || !t.0.memory().is_readable(at, len) {
            return Err(format!("the game gave no {len} bytes ({at:#x})"));
        }
        Ok(Self { at, len })
    }

    fn write<T: Copy>(&self, t: Title, offset: usize, values: &[T]) -> bool {
        let bytes = bytes_of(values);
        // SAFETY: inside memory this mod was given.
        offset + bytes.len() <= self.len && unsafe { t.0.memory().write(self.at + offset, bytes) }
    }

    /// The game's own description of this memory as a buffer, made after `like`'s.
    fn buffer(&self, t: Title, like: usize) -> Result<usize, String> {
        #[repr(C)]
        struct Init(*const u8, usize, usize, [u64; 2]);
        type Create = unsafe extern "win64" fn(u64, u64, u64, *const Init, u64, u64, u64, u64, *const u8) -> usize;
        let (kind, flags): (u16, u16) = (t.get(like + 0x10), t.get(like + 0x0E));
        let (kind, nothing) = (u64::from(kind), [0u8; 256]);
        let init = Init(nothing.as_ptr(), nothing.len(), 0, [0; 2]);
        // A small buffer of the game's, for its place in the card's table.
        // SAFETY: the function at this place takes these; a fault in it is caught.
        let made = t.0.memory_ext().run_guarded(|| unsafe {
            let create: Create = std::mem::transmute(t.0.title_base() + BUFFER_CREATE);
            create(64, 4, kind & 3, &raw const init, u64::from(flags), kind >> 3 & 3, kind >> 7 & 0x3F, 0, std::ptr::null())
        });
        let made = made.unwrap_or(0);
        let record = t.ptr(t.ptr(made + 0x28) + 0x18);
        let from = t.ptr(t.ptr(like + 0x28) + 0x18);
        let mut words: [u32; 4] = t.get(from);
        if record == 0 || record == from || words[1] >> 16 & 0x3FFF != 0 {
            return Err(format!("no record for a buffer ({made:#x}, {words:x?})"));
        }
        let own = t.copy(like, 0x48, 0x60)?;
        let view = t.copy(t.ptr(like + 0x28), 0x20, 0x20)?;
        words[0] = self.at as u32;
        words[1] = words[1] & !0xFFFF | (self.at >> 32) as u32;
        words[2] = self.len as u32;
        if !t.put(record, words) {
            return Err("the card's table is closed".into());
        }
        set(view + 0x08, own);
        set(view + 0x18, record);
        set(own + 0x08, (self.len / 4) as u32);
        set(own + 0x18, self.at);
        set(own + 0x20, 0usize);
        set(own + 0x28, view);
        set(own + 0x38, self.at);
        Ok(own)
    }
}

/// What a prop's first geometry looks like in memory.
struct Pattern {
    drawable: usize,
    lod: usize,
    model: usize,
    geometry: usize,
    vertices: usize,
    layout: usize,
    header: [u32; 32],
    channels: Vec<Channel>,
    clusters: usize,
    /// The first word of its clusters, whose upper bits say how its vertices are moved.
    like: u32,
    material: u16,
}

/// One thing that its vertices have.
#[derive(Clone, Copy)]
struct Channel {
    id: usize,
    format: u8,
    /// Bytes a vertex, and where they start in the prop's own buffer.
    stride: usize,
    from: usize,
}

impl Pattern {
    fn of(t: Title, drawable: usize) -> Result<Self, String> {
        let lod = t.ptr(drawable + LODS);
        let model = t.ptr(t.ptr(lod));
        let geometry = t.ptr(t.ptr(model + 0x08));
        let (vertices, declared) = (t.ptr(geometry + 0x08), t.ptr(geometry + 0x20));
        let layout = t.ptr(vertices + 0x40);
        let clusters = t.ptr(t.ptr(geometry + 0x40));
        if [lod, model, geometry, vertices, declared, layout, clusters].contains(&0) {
            return Err(format!("not a prop's drawable: {drawable:#x}"));
        }
        let mask: u64 = t.get(declared + 0x08);
        let channels = (0..52)
            .filter(|c| mask >> c & 1 != 0)
            .map(|id| Channel {
                id,
                format: t.get(declared + 0x18 + id),
                stride: t.get::<u8>(layout + 0xD0 + id).into(),
                from: t.get::<u32>(layout + 4 * id) as usize,
            })
            .collect();
        Ok(Self {
            drawable,
            lod,
            model,
            geometry,
            vertices,
            layout,
            header: t.get(t.get(vertices + 0x18)),
            channels,
            clusters,
            like: t.get(t.get(clusters + 0x18)),
            material: t.get(t.ptr(model + 0x20)),
        })
    }

    /// The value most of its vertices have in a channel: where the mod has nothing to say, its own
    /// have this one.
    fn usual(&self, t: Title, c: &Channel) -> Result<Vec<u8>, String> {
        let count = (t.get::<u32>(self.layout + 0x138) >> 10) as usize;
        let mut all = vec![0u8; count.min(1 << 20) * c.stride];
        if c.stride == 0 || all.is_empty() || !t.0.memory().read(t.get::<usize>(self.vertices + 0x18) + c.from, &mut all) {
            return Err(format!("nothing in channel {}", c.id));
        }
        let mut values: Vec<&[u8]> = all.chunks_exact(c.stride).collect();
        values.sort_unstable();
        let most = values.chunk_by(|a, b| a == b).max_by_key(|same| same.len());
        Ok(most.map(|same| same[0].to_vec()).unwrap_or_default())
    }
}

/// A part of the stage in the game's memory.
struct Piece {
    vertices: Store,
    clusters: Store,
    /// The game's descriptions of these two.
    buffers: [usize; 2],
}

pub struct Body {
    pieces: Vec<[Piece; PARTS]>,
    /// Where each channel lies in a piece's vertices.
    offsets: Vec<(Channel, usize)>,
    like: u32,
    /// Of each set: its model, and its geometries' triangles. Made anew for every prop.
    models: [AtomicUsize; SETS],
    meshes: [[AtomicUsize; PARTS]; SETS],
    lod: AtomicUsize,
}

// What a material reads a vertex's place, normal and place on its pictures from.
const PLACE: usize = 0;
const NORMAL: usize = 4;
const PICTURE: std::ops::RangeInclusive<usize> = 28..=31;

impl Body {
    /// Makes room for the stage, for geometries like those of `drawable`. Once: the game's memory
    /// for the card cannot be given back.
    pub fn new(t: Title, drawable: usize) -> Result<Self, String> {
        let p = Pattern::of(t, drawable)?;
        let kind = |buffer: usize| u64::from(t.get::<u16>(buffer + 0x10) & 3);
        let mut len = HEADER;
        let mut offsets = Vec::new();
        for c in &p.channels {
            let known = match c.id {
                PLACE => c.stride == 8,
                NORMAL => (c.format, c.stride) == (41, 4),
                id if PICTURE.contains(&id) => (c.format, c.stride) == (38, 4),
                _ => true,
            };
            if !known {
                return Err(format!("channel {} has the unknown format {}", c.id, c.format));
            }
            offsets.push((*c, len));
            len = (len + CORNERS * c.stride).next_multiple_of(16);
        }
        if !offsets.iter().any(|(c, _)| c.id == PLACE) {
            return Err("the prop's vertices have no place".into());
        }
        let mut constant = Vec::new();
        for (c, at) in &offsets {
            if ![PLACE, NORMAL].contains(&c.id) && !PICTURE.contains(&c.id) {
                constant.push((*at, p.usual(t, c)?.repeat(CORNERS)));
            }
        }
        let piece = || {
            let vertices = Store::new(t, len, kind(p.vertices))?;
            let clusters = Store::new(t, CLUSTER_ROOM, kind(p.clusters))?;
            if !constant.iter().all(|(at, values)| vertices.write(t, *at, values)) {
                return Err("the game's memory is closed".to_owned());
            }
            let buffers = [vertices.buffer(t, p.vertices)?, clusters.buffer(t, p.clusters)?];
            Ok(Piece { vertices, clusters, buffers })
        };
        let mut pieces = Vec::with_capacity(SETS);
        for _ in 0..SETS {
            pieces.push([piece()?, piece()?, piece()?, piece()?, piece()?]);
        }
        Ok(Self {
            pieces,
            offsets,
            like: p.like,
            models: Default::default(),
            meshes: Default::default(),
            lod: AtomicUsize::new(0),
        })
    }

    /// How much of the game's memory it has.
    pub fn bytes(&self) -> usize {
        self.pieces.iter().flatten().map(|p| p.vertices.len + p.clusters.len).sum()
    }

    /// Makes the records by which this prop's drawable would draw the stage, `frame` big.
    fn records(&self, t: Title, p: &Pattern, frame: &Frame) -> Result<(), String> {
        let corner = |k: f32| std::array::from_fn::<f32, 3, _>(|i| frame.low[i] + k * frame.size[i]);
        let ([a, b, c], [d, e, f]) = (corner(0.0), corner(1.0));
        // Beside its corners a box has how far it reaches at most.
        let most = [a, b, c, d, e, f].into_iter().fold(0.0, |most: f32, x| most.max(x.abs()));
        let boxes = vec![[a, b, c, -most, d, e, f, most]; PARTS + 1].leak().as_ptr() as usize;
        let shaders = vec![p.material; PARTS + 1].leak().as_ptr() as usize;
        let mut header = p.header;
        for word in header[..23].iter_mut().filter(|w| **w != 0) {
            let was = (*word >> 8) as usize * 2;
            let (_, to) = self.offsets.iter().find(|(c, _)| c.from == was).ok_or("an unknown channel")?;
            *word = (*to as u32 >> 1) << 8 | *word & 0xFF;
        }
        for k in 0..3 {
            header[24 + k] = frame.low[k].to_bits();
            header[28 + k] = (frame.size[k] / if k == 2 { 65_535.0 } else { 16_777_215.0 }).to_bits();
        }
        // x, y, z in this order; and places on pictures from 0 to 1.
        header[27] = 2;
        header[31] = 1.0f32.to_bits();
        for (s, pieces) in self.pieces.iter().enumerate() {
            let table = room(8 * (PARTS + 1));
            for (i, piece) in pieces.iter().enumerate() {
                if !piece.vertices.write(t, 0, &header) {
                    return Err("the game's memory is closed".into());
                }
                let layout = t.copy(p.layout, 0x13C, 0x140)?;
                for (c, at) in &self.offsets {
                    set(layout + 4 * c.id, *at as u32);
                }
                set(layout + 0x138, (CORNERS as u32) << 10 | t.get::<u32>(p.layout + 0x138) & 0x3FF);
                set(piece.buffers[0] + 0x40, layout);
                let mesh = t.copy(t.ptr(p.geometry + 0x40), 0x20, 0x30)?;
                set(mesh, piece.buffers[1]);
                let geometry = t.copy(p.geometry, 0x50, 0x80)?;
                set(geometry + 0x08, piece.buffers[0]);
                set(geometry + 0x40, mesh);
                set(table + 8 * i, geometry);
                self.meshes[s][i].store(mesh, Ordering::Release);
            }
            let model = t.copy(p.model, 0x40, 0x60)?;
            set(model + 0x08, table);
            set(model + 0x18, boxes);
            set(model + 0x20, shaders);
            let models = room(16);
            set(models, model);
            self.models[s].store(models, Ordering::Release);
        }
        let lod = t.copy(p.lod, 0x10, 0x20)?;
        set(lod + 0x08, 1u16);
        self.lod.store(lod, Ordering::Release);
        Ok(())
    }

    /// Writes a moment of the film into a set that is not shown. Not only for the game's thread.
    pub fn write(&self, t: Title, set_: usize, parts: &[Part], words: &mut Vec<u32>) -> bool {
        let mut used = 0u16;
        for (i, part) in parts.iter().enumerate().filter(|(_, p)| !p.heads.is_empty()) {
            let piece = &self.pieces[set_][i];
            let header = part.clusters(self.like, words);
            let fine = piece.clusters.write(t, 0, words)
                && self.offsets.iter().all(|(c, at)| match c.id {
                    PLACE => piece.vertices.write(t, *at, &part.places),
                    NORMAL => piece.vertices.write(t, *at, &part.normals),
                    id if PICTURE.contains(&id) => piece.vertices.write(t, *at, &part.greys),
                    _ => true,
                });
            if !fine {
                return false;
            }
            set(self.meshes[set_][i].load(Ordering::Acquire) + 0x08, header);
            used = i as u16 + 1;
        }
        // SAFETY: the set's own list, of one model.
        let model = unsafe { *(self.models[set_].load(Ordering::Acquire) as *const usize) };
        for count in [0x10, 0x12, 0x36] {
            set(model + count, used);
        }
        true
    }

    /// Has the game draw this set from now on.
    pub fn show(&self, set_: usize) {
        // SAFETY: the level of detail's first word, its list of models, which the game reads whole.
        let list = unsafe { AtomicUsize::from_ptr(self.lod.load(Ordering::Acquire) as *mut usize) };
        list.store(self.models[set_].load(Ordering::Acquire), Ordering::Release);
    }
}

/// A prop's drawable that shows the stage, and what it showed before.
pub struct Worn {
    drawable: usize,
    /// How big the prop is to the game, and how big the stage is.
    extent: Option<Extent>,
    big: Size,
    before: [u64; SHAPE],
    ours: [u64; SHAPE],
}

/// A lowest and a highest corner, and a ball around the middle.
type Size = (V3, V3, [f32; 4]);

/// The game's note of how big one prop is. By it the game knows whether the prop is in view, and
/// draws nothing of it if not. It is made with the prop, after the size of the prop's own model.
struct Extent {
    at: usize,
    entity: usize,
    small: Size,
}

/// The class of those notes, and the bytes from one to the next.
const EXTENT: usize = 0x656_13D0;
const EXTENT_STEP: usize = 0x50;
/// Where the game has its table of them, unless this process turned out to be different.
static EXTENTS: AtomicUsize = AtomicUsize::new(0x1_3800_0000);
/// How far around a note the others are looked for.
const EXTENTS_REACH: usize = 0x4_0000;

impl Extent {
    fn find(t: Title, entity: usize) -> Option<Self> {
        let known = EXTENTS.load(Ordering::Relaxed);
        let at = Self::seek(t, entity, known.saturating_sub(EXTENTS_REACH), known + EXTENTS_REACH).or_else(|| {
            // It takes a moment, but only once: afterwards the place is known.
            let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
            maps.lines().find_map(|line| {
                let (range, rest) = line.split_once(' ')?;
                let (from, to) = range.split_once('-')?;
                let (from, to) = (usize::from_str_radix(from, 16).ok()?, usize::from_str_radix(to, 16).ok()?);
                let games = from >= 0x1_0000_0000 && to <= 0x2_0000_0000 && rest.starts_with("rw");
                games.then(|| Self::seek(t, entity, from, to)).flatten()
            })
        })?;
        EXTENTS.store(at & !0xFFFF, Ordering::Relaxed);
        let small = (t.get(at + 0x20), t.get(at + 0x30), t.get(at + 0x40));
        Some(Self { at, entity, small })
    }

    fn seek(t: Title, entity: usize, from: usize, to: usize) -> Option<usize> {
        const PAGE: usize = 0x1_0000;
        let head = [t.0.title_base() + EXTENT, entity];
        let mut page = vec![0u8; PAGE + 16];
        (from..to).step_by(PAGE).find_map(|start| {
            let len = (to - start).min(PAGE);
            if !t.0.memory().read(start, &mut page[..len]) {
                return None;
            }
            let i = page[..len].chunks_exact(16).position(|c| c == bytes_of(&head))?;
            (start + i * 16 + EXTENT_STEP <= to).then_some(start + i * 16)
        })
    }

    fn put(&self, t: Title, (low, high, ball): &Size) {
        if t.get::<[usize; 2]>(self.at) == [t.0.title_base() + EXTENT, self.entity] {
            t.put(self.at + 0x20, *low);
            t.put(self.at + 0x30, *high);
            t.put(self.at + 0x40, *ball);
        }
    }
}

/// How many functions a drawable's class may have.
const VIRTUALS: usize = 64;

/// The drawable that wears the stage, for [`unload`].
struct Coat {
    drawable: usize,
    class: usize,
    before: [u64; SHAPE],
    /// The class as the mod changed it, with [`unload`] in the first place.
    ours: [usize; VIRTUALS],
}

static COAT: AtomicPtr<Coat> = AtomicPtr::new(std::ptr::null_mut());

/// Stands in for the destructor of the one drawable that wears the stage: the game must free what
/// was its own, and not the mod's.
unsafe extern "win64" fn unload(drawable: usize, how: usize) -> usize {
    // SAFETY: the coat is never freed, and the drawable is there until its destructor is done. Its
    // class is the game's, whose first function takes these.
    unsafe {
        let coat = &*COAT.load(Ordering::Acquire);
        if drawable == coat.drawable {
            let shape = (drawable + BOUNDS) as *mut u64;
            coat.before.iter().enumerate().for_each(|(i, w)| shape.add(i).write_volatile(*w));
        }
        (drawable as *mut usize).write_volatile(coat.class);
        let own: unsafe extern "win64" fn(usize, usize) -> usize = std::mem::transmute(*(coat.class as *const usize));
        own(drawable, how)
    }
}

/// The prop's materials.
pub fn materials(t: Title, drawable: usize) -> usize {
    t.ptr(drawable + MATERIALS)
}

/// Whether a prop's model is loaded.
pub fn loaded(t: Title, drawable: usize) -> bool {
    Pattern::of(t, drawable).is_ok()
}

impl Worn {
    /// Gets `body` ready for this prop. [`Self::put_on`] then shows it.
    pub fn new(t: Title, drawable: usize, entity: usize, body: &Body, frame: &Frame) -> Result<Self, String> {
        let p = Pattern::of(t, drawable)?;
        body.records(t, &p, frame)?;
        let before: [u64; SHAPE] = t.get(p.drawable + BOUNDS);
        let own = t.copy(p.drawable, 0x110, 0x110)?;
        let lod = body.lod.load(Ordering::Acquire);
        for k in 0..4 {
            set(own + LODS + 8 * k, lod);
            set(own + LOD_FAR + 4 * k, 9998.0f32);
            set(own + LOD_MASKS + 4 * k, t.get::<u32>(p.drawable + LOD_MASKS));
        }
        set(own + BOUNDS, sphere(frame));
        set(own + BOUNDS + 0x10, frame.low);
        let high: V3 = std::array::from_fn(|k| frame.low[k] + frame.size[k]);
        set(own + BOUNDS + 0x20, high);
        // SAFETY: inside the copy just made.
        let ours = unsafe { ((own + BOUNDS) as *const [u64; SHAPE]).read() };
        let extent = Extent::find(t, entity);
        // By its box the game knows whether the stage is in view. By the ball it takes a thing for big
        // enough to be in the scene that rays are traced in, and that would cost too much: it builds
        // its tree of the stage's triangles anew for each moment of the film. So the ball stays small.
        let [x, y, z, _] = sphere(frame);
        let ball = [x, y, z, extent.as_ref().map_or(0.0, |e| e.small.2[3])];
        Ok(Self { drawable, extent, big: (frame.low, high, ball), before, ours })
    }

    /// Whether the game was told how big the stage is. If not, it draws it only while its foot is in view.
    pub fn is_told(&self) -> bool {
        self.extent.is_some()
    }

    fn write(&self, t: Title, words: &[u64; SHAPE]) -> bool {
        words.iter().enumerate().all(|(i, w)| t.put(self.drawable + BOUNDS + 8 * i, *w))
    }

    pub fn put_on(&self, t: Title) -> bool {
        let class = t.get::<usize>(self.drawable);
        let mut ours: [usize; VIRTUALS] = [0; VIRTUALS];
        for (i, f) in ours.iter_mut().enumerate() {
            *f = t.get(class + 8 * i);
        }
        if ours[0] < 0x1_0000 {
            return false;
        }
        ours[0] = unload as *const () as usize;
        let coat = Box::leak(Box::new(Coat { drawable: self.drawable, class, before: self.before, ours }));
        let class = coat.ours.as_ptr() as usize;
        COAT.store(coat, Ordering::Release);
        if let Some(extent) = &self.extent {
            extent.put(t, &self.big);
        }
        t.put(self.drawable, class) && self.write(t, &self.ours)
    }

    /// The prop looks as it did before. Nothing happens if its drawable is gone.
    pub fn take_off(&self, t: Title) {
        if let Some(extent) = &self.extent {
            extent.put(t, &extent.small);
        }
        // SAFETY: a coat is never freed.
        let Some(coat) = (unsafe { COAT.load(Ordering::Acquire).as_ref() }) else { return };
        if coat.drawable == self.drawable && t.get::<usize>(self.drawable) == coat.ours.as_ptr() as usize {
            self.write(t, &self.before);
            t.put(self.drawable, coat.class);
        }
    }
}

/// The middle of a box, and how far it reaches from there.
fn sphere(frame: &Frame) -> [f32; 4] {
    let half = frame.size.map(|s| s * 0.5);
    let r = half.iter().map(|h| h * h).sum::<f32>().sqrt();
    [frame.low[0] + half[0], frame.low[1] + half[1], frame.low[2] + half[2], r]
}
