//! The stage as part of the game's own frame.
//!
//! PengVIn calls the mod while the game records its upscaling: the frame is drawn and lit, but has not
//! been smoothed, exposed or toned yet. [`Inside::draw`] adds the stage there, on the game's own
//! device and into its command buffer: with the frame's camera and sub-pixel jitter, against its
//! depth, and with its motion, light and shadow. From then on it is treated like the rest of the
//! world. The figures are posed by another thread ([`Inside::pose`]), a few in turn.

use std::ffi::CStr;
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Mutex, MutexGuard};

use ash::vk;
use pengvin_mod::title::unpack;

use crate::film::{Draw, Film, Lens, POST, RATE, Source, normals};
use crate::gpu::{self, CUBE, CUBE_INDICES, FrameData, bytes, vk_err};
use crate::view::{Eye, Mat4, Stage, V3, add, cross, dot, mul, sub, unit};

type Res<T> = Result<T, String>;

const COLOR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const MOTION: vk::Format = vk::Format::R16G16_SFLOAT;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const SHADOW: vk::Format = vk::Format::D32_SFLOAT;
const SHADOW_SIZE: u32 = 2048;
/// The most vertices one frame of the film bends is 130,682.
const ROOM: usize = 160_000;
/// Poses, and frames in the making, at a time.
const TURNS: usize = 6;
const EXTRA_AT: u64 = 1024;
const UP: V3 = [0.0, 0.0, 1.0];

/// The game's camera for one frame.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub eye: Eye,
    /// The projection's x and y.
    pub scale: [f32; 2],
    pub near: f32,
    /// In pixels, right and down.
    pub jitter: [f32; 2],
}

/// Where the stage stands, and the light on it.
#[derive(Clone, Copy, Debug)]
pub struct Scenery {
    pub centre: V3,
    pub width: f32,
    pub toward: V3,
    /// Toward the sun, if it is known.
    pub sun: Option<V3>,
}

/// The images of the frame being recorded, all in `GENERAL`.
#[derive(Clone, Copy)]
pub struct Frame {
    pub cmd: vk::CommandBuffer,
    pub color: vk::Image,
    pub depth: vk::Image,
    pub motion: vk::Image,
    pub size: [u32; 2],
}

#[derive(Clone, Copy)]
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    map: *mut u8,
}

#[derive(Clone, Copy, Default)]
struct Image {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

#[derive(Default)]
struct Pose {
    frame: i32,
    shot: usize,
    draws: Vec<Draw>,
    lens: Option<Lens>,
    post: Option<[f32; POST]>,
}

struct Targets {
    size: [u32; 2],
    color: Image,
    motion: Image,
    depth: Image,
    /// The game's depth as it was, for the shaders to read.
    seen: Image,
    fresh: bool,
}

struct State {
    targets: Option<Targets>,
    newest: Option<usize>,
    /// The pose, camera and scenery of the last frame.
    last: Option<(usize, Sight, Scenery)>,
    /// The frame each pose was last drawn in.
    used: [u32; TURNS],
    number: u32,
    shadow_fresh: bool,
    /// Whether the game's images of this size are of the known kind.
    known: Option<([u32; 2], bool)>,
}

pub struct Inside {
    device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    sets: Vec<vk::DescriptorSet>,
    sampler: vk::Sampler,
    stage_pipe: vk::Pipeline,
    sun_pipe: vk::Pipeline,
    shade_pipe: vk::Pipeline,
    level_pipe: vk::Pipeline,
    still: Buffer,
    still_normals: Buffer,
    index: Buffer,
    noise: Buffer,
    level: Buffer,
    posed: Vec<Buffer>,
    values: Vec<Buffer>,
    /// The number of the last frame the card is done with.
    done: Buffer,
    shadow: Image,
    cube: (u32, u32),
    poses: Vec<Mutex<Pose>>,
    state: Mutex<State>,
    pub drawn: AtomicU32,
}

// SAFETY: the mapped memory is written only while its turn is free (see `State`).
unsafe impl Send for Inside {}
unsafe impl Sync for Inside {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Extra {
    still: Mat4,
    tosun: Mat4,
    fromeye: Mat4,
    sun: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    size: [f32; 4],
    lenswas: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    matrix: [f32; 12],
    lens: [f32; 4],
    misc: [f32; 4],
    was: [f32; 12],
}

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!("../shaders/", $name, ".spv"))
    };
}

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Places relative to the camera to clip space, as the game draws: reversed, endless depth.
fn projection(sight: &Sight, size: [u32; 2], jitter: bool) -> Mat4 {
    let (r, u, f) = (sight.eye.right, sight.eye.up, sight.eye.forward);
    let [x, y] = sight.scale;
    let j: [f32; 2] = std::array::from_fn(|i| if jitter { 2.0 * sight.jitter[i] / size[i] as f32 } else { 0.0 });
    let col = |i: usize| [r[i] * x + f[i] * j[0], -u[i] * y + f[i] * j[1], 0.0, f[i]];
    [col(0), col(1), col(2), [0.0, 0.0, sight.near, 0.0]]
}

/// Places relative to the camera to the shadow map, which looks along the light at the whole stage.
fn sun_map(scenery: &Scenery, stage: &Stage, sun: V3) -> Mat4 {
    let mid: V3 = std::array::from_fn(|i| stage.world[3][i] - 0.28 * stage.world[2][i]);
    let reach = 0.80 * scenery.width;
    let a = unit(cross(if sun[2].abs() < 0.95 { UP } else { [1.0, 0.0, 0.0] }, sun));
    let b = cross(sun, a);
    let col = |i: usize| [a[i] / reach, b[i] / reach, -sun[i] / (2.0 * reach), 0.0];
    [col(0), col(1), col(2), [-dot(a, mid) / reach, -dot(b, mid) / reach, 0.5 + dot(sun, mid) / (2.0 * reach), 1.0]]
}

impl Inside {
    /// # Safety
    /// `load` finds the functions of the live `device`, which outlives this and has dynamic rendering
    /// and clip distances switched on; `memory` describes its card.
    pub unsafe fn new(
        load: impl FnMut(&CStr) -> *const std::ffi::c_void,
        device: vk::Device,
        memory: vk::PhysicalDeviceMemoryProperties,
        film: &Film,
    ) -> Res<Self> {
        unsafe {
            let device = ash::Device::load_with(load, device);
            let sampler = device.create_sampler(&vk::SamplerCreateInfo::default(), None).map_err(vk_err("vkCreateSampler"))?;
            let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
            let (texture, storage) = (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_BUFFER);
            let bindings = [(0, texture), (1, texture), (4, texture), (2, storage), (3, storage), (6, storage), (7, storage)]
                .map(|(i, kind)| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(kind).descriptor_count(1).stage_flags(all));
            let set_layout = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .map_err(vk_err("vkCreateDescriptorSetLayout"))?;
            let sizes = [(texture, 3), (storage, 4)]
                .map(|(ty, n)| vk::DescriptorPoolSize { ty, descriptor_count: n * TURNS as u32 });
            let pool = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(TURNS as u32).pool_sizes(&sizes), None)
                .map_err(vk_err("vkCreateDescriptorPool"))?;
            let sets = device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout; TURNS]))
                .map_err(vk_err("vkAllocateDescriptorSets"))?;
            let ranges = [vk::PushConstantRange { stage_flags: all, offset: 0, size: size_of::<Push>() as u32 }];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&ranges),
                    None,
                )
                .map_err(vk_err("vkCreatePipelineLayout"))?;
            let none = || Buffer { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), map: std::ptr::null_mut() };
            let mut new = Self {
                device,
                memory,
                set_layout,
                pool,
                layout,
                sets,
                sampler,
                stage_pipe: vk::Pipeline::null(),
                sun_pipe: vk::Pipeline::null(),
                shade_pipe: vk::Pipeline::null(),
                level_pipe: vk::Pipeline::null(),
                still: none(),
                still_normals: none(),
                index: none(),
                noise: none(),
                level: none(),
                posed: Vec::new(),
                values: Vec::new(),
                done: none(),
                shadow: Image::default(),
                cube: ((film.vertices().len() / 3) as u32, film.indices().len() as u32),
                poses: (0..TURNS).map(|_| Mutex::default()).collect(),
                state: Mutex::new(State { targets: None, newest: None, last: None, used: [0; TURNS], number: 0, shadow_fresh: true, known: None }),
                drawn: AtomicU32::new(0),
            };
            new.stage_pipe = new.graphics(spv!("inside.vert"), Some(spv!("inside.frag")), &[COLOR, MOTION], DEPTH, 3, false)?;
            new.sun_pipe = new.graphics(spv!("sun.vert"), None, &[], SHADOW, 1, false)?;
            new.shade_pipe = new.graphics(spv!("shade.vert"), Some(spv!("shade.frag")), &[COLOR], vk::Format::UNDEFINED, 0, true)?;
            new.level_pipe = new.compute(spv!("level.comp"))?;

            use vk::BufferUsageFlags as U;
            new.still = new.filled(U::VERTEX_BUFFER, &[bytes(film.vertices()), bytes(&CUBE)])?;
            new.still_normals = new.filled(U::VERTEX_BUFFER, &[bytes(&film.still_normals()), &[0; size_of_val(&CUBE)]])?;
            new.index = new.filled(U::INDEX_BUFFER, &[bytes(film.indices()), bytes(&CUBE_INDICES)])?;
            new.noise = new.filled(U::STORAGE_BUFFER, &[bytes(film.noise())])?;
            new.level = new.filled(U::STORAGE_BUFFER, &[&[0; 32]])?;
            new.done = new.filled(U::TRANSFER_DST, &[&[0; 16]])?;
            use vk::ImageUsageFlags as I;
            new.shadow = new.image([SHADOW_SIZE; 2], SHADOW, I::DEPTH_STENCIL_ATTACHMENT | I::SAMPLED)?;
            for i in 0..TURNS {
                new.posed.push(new.buffer((ROOM * 24) as u64, U::VERTEX_BUFFER)?);
                new.values.push(new.buffer(EXTRA_AT + size_of::<Extra>() as u64, U::STORAGE_BUFFER)?);
                let part = |buffer, offset, range| [vk::DescriptorBufferInfo { buffer, offset, range }];
                let values = new.values[i].buffer;
                for (binding, info) in [
                    (2, part(values, 0, size_of::<FrameData>() as u64)),
                    (3, part(new.noise.buffer, 0, vk::WHOLE_SIZE)),
                    (6, part(values, EXTRA_AT, size_of::<Extra>() as u64)),
                    (7, part(new.level.buffer, 0, vk::WHOLE_SIZE)),
                ] {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(new.sets[i])
                        .dst_binding(binding)
                        .descriptor_type(storage)
                        .buffer_info(&info);
                    new.device.update_descriptor_sets(&[write], &[]);
                }
                new.show(i, 4, &new.shadow);
            }
            Ok(new)
        }
    }

    unsafe fn show(&self, set: usize, binding: u32, image: &Image) {
        let info = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: image.view, image_layout: vk::ImageLayout::GENERAL }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.sets[set])
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info);
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };
    }

    unsafe fn allocate(&self, need: vk::MemoryRequirements, wants: &[vk::MemoryPropertyFlags]) -> Res<vk::DeviceMemory> {
        let kinds = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let mut why = "no fitting memory".to_owned();
        for want in wants {
            for (i, _) in kinds
                .iter()
                .enumerate()
                .filter(|(i, k)| need.memory_type_bits >> i & 1 != 0 && k.property_flags.contains(*want))
            {
                let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(i as u32);
                match unsafe { self.device.allocate_memory(&info, None) } {
                    Ok(memory) => return Ok(memory),
                    Err(e) => why = format!("vkAllocateMemory: {e}"),
                }
            }
        }
        Err(why)
    }

    /// A buffer the processor writes, on the card itself where that is possible.
    unsafe fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Res<Buffer> {
        use vk::MemoryPropertyFlags as M;
        let host = M::HOST_VISIBLE | M::HOST_COHERENT;
        unsafe {
            let d = &self.device;
            let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(vk_err("vkCreateBuffer"))?;
            let wants = if usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
                [host | M::HOST_CACHED, host]
            } else {
                [host | M::DEVICE_LOCAL, host]
            };
            let memory = self.allocate(d.get_buffer_memory_requirements(buffer), &wants)?;
            d.bind_buffer_memory(buffer, memory, 0).map_err(vk_err("vkBindBufferMemory"))?;
            let map = d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(vk_err("vkMapMemory"))?.cast();
            Ok(Buffer { buffer, memory, map })
        }
    }

    unsafe fn filled(&self, usage: vk::BufferUsageFlags, parts: &[&[u8]]) -> Res<Buffer> {
        unsafe {
            let new = self.buffer(parts.iter().map(|p| p.len() as u64).sum(), usage)?;
            let mut at = 0;
            for part in parts {
                std::ptr::copy_nonoverlapping(part.as_ptr(), new.map.add(at), part.len());
                at += part.len();
            }
            Ok(new)
        }
    }

    unsafe fn image(&self, [width, height]: [u32; 2], format: vk::Format, usage: vk::ImageUsageFlags) -> Res<Image> {
        unsafe {
            let d = &self.device;
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            let image = d.create_image(&info, None).map_err(vk_err("vkCreateImage"))?;
            let memory = self.allocate(d.get_image_memory_requirements(image), &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
            d.bind_image_memory(image, memory, 0).map_err(vk_err("vkBindImageMemory"))?;
            let depth = format == DEPTH || format == SHADOW;
            let aspect_mask = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask, level_count: 1, layer_count: 1, ..Default::default() });
            let view = d.create_image_view(&info, None).map_err(vk_err("vkCreateImageView"))?;
            Ok(Image { image, memory, view })
        }
    }

    unsafe fn module(&self, code: &[u8]) -> Res<vk::ShaderModule> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code)).map_err(|e| e.to_string())?;
        unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(vk_err("vkCreateShaderModule"))
    }

    unsafe fn compute(&self, code: &[u8]) -> Res<vk::Pipeline> {
        unsafe {
            let module = self.module(code)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout);
            let made = self.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            self.device.destroy_shader_module(module, None);
            made.map(|p| p[0]).map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
        }
    }

    /// `streams`: how many vertex buffers with a place each. `keep` multiplies the picture.
    unsafe fn graphics(&self, vert: &[u8], frag: Option<&[u8]>, colors: &[vk::Format], depth: vk::Format, streams: u32, keep: bool) -> Res<vk::Pipeline> {
        unsafe {
            let mut stages = Vec::new();
            for (code, stage) in [(Some(vert), vk::ShaderStageFlags::VERTEX), (frag, vk::ShaderStageFlags::FRAGMENT)] {
                if let Some(code) = code {
                    stages.push(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(self.module(code)?).name(c"main"));
                }
            }
            let binds: Vec<_> = (0..streams).map(|i| vk::VertexInputBindingDescription { binding: i, stride: 12, ..Default::default() }).collect();
            let places: Vec<_> = (0..streams)
                .map(|i| vk::VertexInputAttributeDescription { location: i, binding: i, format: vk::Format::R32G32B32_SFLOAT, offset: 0 })
                .collect();
            let input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&binds).vertex_attribute_descriptions(&places);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0)
                // The shadow map keeps a little off what casts into it.
                .depth_bias_enable(depth == SHADOW)
                .depth_bias_constant_factor(2.0)
                .depth_bias_slope_factor(2.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let some = depth != vk::Format::UNDEFINED;
            let order = if depth == SHADOW { vk::CompareOp::LESS } else { vk::CompareOp::GREATER };
            let depth_state = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(some).depth_write_enable(some).depth_compare_op(order);
            let blends: Vec<_> = colors
                .iter()
                .map(|_| {
                    // The game's alpha stays.
                    let rgb = vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B;
                    let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(rgb);
                    if !keep {
                        return state;
                    }
                    state
                        .blend_enable(true)
                        .src_color_blend_factor(vk::BlendFactor::ZERO)
                        .dst_color_blend_factor(vk::BlendFactor::SRC_COLOR)
                        .color_blend_op(vk::BlendOp::ADD)
                })
                .collect();
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            let moving = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let moving = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&moving);
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(colors).depth_attachment_format(depth);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&blend)
                .dynamic_state(&moving)
                .layout(self.layout)
                .push_next(&mut rendering);
            let made = self.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            for stage in &stages {
                self.device.destroy_shader_module(stage.module, None);
            }
            made.map(|p| p[0]).map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        }
    }

    fn finished(&self) -> u32 {
        // SAFETY: live mapped memory; the card writes the word after each frame.
        let done = unsafe { self.done.map.cast::<u32>().read_volatile() };
        fence(Ordering::Acquire);
        done
    }

    /// Waits until the card is done with every frame drawn so far.
    fn settled(&self) -> bool {
        let last = held(&self.state).number;
        for _ in 0..200 {
            if self.finished() >= last {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        false
    }

    unsafe fn discard(&self, images: impl Iterator<Item = Image>) {
        for i in images {
            unsafe {
                self.device.destroy_image_view(i.view, None);
                self.device.destroy_image(i.image, None);
                self.device.free_memory(i.memory, None);
            }
        }
    }

    /// Gives everything back; `false` if the card still needs it, and it all stays.
    ///
    /// # Safety
    /// The game's device is alive, and nothing calls [`Self::draw`] any more.
    pub unsafe fn close(&self) -> bool {
        if !self.settled() {
            return false;
        }
        let targets = held(&self.state).targets.take();
        unsafe {
            self.discard(targets.iter().flat_map(|t| [t.color, t.motion, t.depth, t.seen]).chain([self.shadow]));
            let d = &self.device;
            let singles = [self.still, self.still_normals, self.index, self.noise, self.level, self.done];
            for b in singles.iter().chain(&self.posed).chain(&self.values) {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            for p in [self.stage_pipe, self.sun_pipe, self.shade_pipe, self.level_pipe] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
        }
        true
    }

    pub fn device(&self) -> vk::Device {
        self.device.handle()
    }

    /// Whether the game's images are of the kinds the copies expect. Vulkan does not tell an image's
    /// format, but the memory it takes does.
    unsafe fn suits(&self, frame: &Frame) -> bool {
        use vk::ImageUsageFlags as U;
        let [width, height] = frame.size;
        let texels = u64::from(width) * u64::from(height);
        unsafe {
            let needs = |image| self.device.get_image_memory_requirements(image).size;
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(DEPTH)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST | U::DEPTH_STENCIL_ATTACHMENT);
            let Ok(probe) = self.device.create_image(&info, None) else { return false };
            let like = needs(probe);
            self.device.destroy_image(probe, None);
            let wide = |size: u64, bytes: u64| size >= texels * bytes && size < texels * bytes * 3 / 2 + (1 << 20);
            needs(frame.depth) == like && wide(needs(frame.color), 8) && wide(needs(frame.motion), 4)
        }
    }

    /// Whether frames of this size were looked at and cannot be drawn into.
    pub fn refused(&self) -> bool {
        held(&self.state).known.is_some_and(|k| !k.1)
    }

    /// Whether the picture's working images are there for frames of `size`; makes them if not.
    pub fn prepare(&self, size: [u32; 2]) -> Res<()> {
        if held(&self.state).targets.as_ref().is_some_and(|t| t.size == size) {
            return Ok(());
        }
        use vk::ImageUsageFlags as I;
        let copied = I::TRANSFER_SRC | I::TRANSFER_DST | I::SAMPLED;
        // SAFETY: plain creation on a live device.
        let new = unsafe {
            Targets {
                size,
                color: self.image(size, COLOR, copied | I::COLOR_ATTACHMENT)?,
                motion: self.image(size, MOTION, copied | I::COLOR_ATTACHMENT)?,
                depth: self.image(size, DEPTH, copied | I::DEPTH_STENCIL_ATTACHMENT)?,
                seen: self.image(size, DEPTH, copied)?,
                fresh: true,
            }
        };
        let gone = {
            let mut state = held(&self.state);
            state.last = None;
            state.targets.take()
        };
        // The descriptors and images are in use until the card has caught up.
        if gone.is_some() && !self.settled() {
            return Err("the card did not finish the last frames".into());
        }
        // SAFETY: no frame in the making uses them any more, and none starts without `targets`.
        unsafe {
            for i in 0..TURNS {
                self.show(i, 0, &new.seen);
                self.show(i, 1, &new.color);
            }
            self.discard(gone.iter().flat_map(|t| [t.color, t.motion, t.depth, t.seen]));
        }
        held(&self.state).targets = Some(new);
        Ok(())
    }

    /// The frame of the film shown at `seconds`.
    pub fn film_frame(film: &Film, seconds: f64) -> i32 {
        (1 + (seconds * RATE + 1e-4) as i32).clamp(1, film.frames())
    }

    /// Poses one frame of the film for the game's next frames. `false` while every turn is busy.
    pub fn pose(&self, film: &Film, frame: i32, [bent, lean]: &mut [Vec<[f32; 3]>; 2]) -> Res<bool> {
        let done = self.finished();
        let turn = {
            let state = held(&self.state);
            let busy = |i: usize| state.newest == Some(i) || state.last.is_some_and(|l| l.0 == i) || state.used[i] > done;
            (0..TURNS).find(|&i| !busy(i))
        };
        let Some(turn) = turn else { return Ok(false) };
        let mut pose = held(&self.poses[turn]);
        let shot = film.shot(frame);
        pose.draws.clear();
        bent.clear();
        film.pose(shot, frame as f32, &mut pose.draws, bent);
        if bent.len() > ROOM {
            return Err(format!("frame {frame}: {} bent vertices are too many", bent.len()));
        }
        lean.clear();
        lean.resize(bent.len(), [0.0; 3]);
        for draw in &pose.draws {
            if let Source::Posed(first) = draw.source {
                let corners = &film.indices()[draw.first_index as usize..][..draw.indices as usize];
                normals(&bent[first as usize..], corners, &mut lean[first as usize..]);
            }
        }
        // SAFETY: the turn is free, and has room for twice `ROOM`, the second half for the normals.
        unsafe {
            let to = self.posed[turn].map.cast::<[f32; 3]>();
            std::ptr::copy_nonoverlapping(bent.as_ptr(), to, bent.len());
            std::ptr::copy_nonoverlapping(lean.as_ptr(), to.add(ROOM), lean.len());
        }
        (pose.frame, pose.shot) = (frame, shot);
        pose.lens = Some(film.lens(shot, frame as f32));
        pose.post = Some(*film.post(shot, frame));
        drop(pose);
        held(&self.state).newest = Some(turn);
        Ok(true)
    }

    /// The stage goes away: when it comes back, nothing has moved from where it was.
    pub fn rest(&self) {
        held(&self.state).last = None;
    }

    /// Adds the stage to the frame being recorded; `false` if it is not ready to.
    ///
    /// # Safety
    /// `frame.cmd` is being recorded for the graphics queue, outside a render pass. Its images have
    /// [`COLOR`], [`DEPTH`] and [`MOTION`] as formats and can be copied from and to.
    pub unsafe fn draw(&self, frame: &Frame, sight: &Sight, scenery: &Scenery) -> bool {
        let mut state = held(&self.state);
        let state = &mut *state;
        let (Some(turn), done) = (state.newest, self.finished()) else { return false };
        let number = state.number + 1;
        let place = number as usize % TURNS;
        if number > done + TURNS as u32 - 1 {
            return false;
        }
        let fits = match state.known {
            Some((size, fits)) if size == frame.size => fits,
            // SAFETY: as this function's.
            _ => unsafe { self.suits(frame) },
        };
        state.known = Some((frame.size, fits));
        if !fits {
            return false;
        }
        let Some(t) = state.targets.as_mut().filter(|t| t.size == frame.size) else { return false };
        let pose = held(&self.poses[turn]);
        let (Some(lens), Some(post)) = (pose.lens, pose.post) else { return false };

        let aspect = sight.scale[1] / sight.scale[0];
        let stage = Stage::placed(&sight.eye, aspect, scenery.centre, scenery.width, scenery.toward, UP);
        let last = state.last.filter(|(_, _, s)| s.centre == scenery.centre && s.width == scenery.width && s.toward == scenery.toward);
        // What moved since the last frame: the camera, and within a shot also the figures.
        let (was_turn, was_sight) = last.map_or((turn, *sight), |(turn, sight, _)| (turn, sight));
        let was_stage = Stage::placed(&was_sight.eye, aspect, scenery.centre, scenery.width, scenery.toward, UP);
        let was_pose = (was_turn != turn).then(|| held(&self.poses[was_turn])).filter(|was| {
            let same = |a: &Draw, b: &Draw| a.first_index == b.first_index && a.source == b.source;
            was.shot == pose.shot
                && (pose.frame - was.frame).abs() <= 6
                && was.draws.len() == pose.draws.len()
                && was.draws.iter().zip(&pose.draws).all(|(a, b)| same(a, b))
        });
        let was = was_pose.as_deref().unwrap_or(&pose);
        let was_buffer = if was_pose.is_some() { was_turn } else { turn };
        let (was_lens, was_post) = (was.lens.unwrap_or(lens), was.post.unwrap_or(post));

        let zmap = stage.depth_map(&lens, post[34], post[35]);
        let data = FrameData {
            vp: mul(&projection(sight, frame.size, true), &stage.world),
            world: stage.world,
            eye: [0.0, 0.0, 0.0, 1.0],
            zmap,
            look: [stage.depth, 1.0, 1.0, f32::from(u8::from(last.is_none()))],
            was: mul(&projection(&was_sight, frame.size, false), &was_stage.world),
            zwas: stage.depth_map(&was_lens, was_post[34], was_post[35]),
            post,
        };
        let sun = scenery.sun.map_or([0.0, 0.0, 1.0], unit);
        // It fades out toward the horizon.
        let share = scenery.sun.map_or(0.0, |s| ((unit(s)[2] - 0.06) / 0.16).clamp(0.0, 1.0));
        let map = sun_map(scenery, &stage, sun);
        let axis = |v: V3, k: f32, w: f32| [v[0] * k, v[1] * k, v[2] * k, w];
        let extra = Extra {
            still: mul(&projection(sight, frame.size, false), &stage.world),
            tosun: mul(&map, &stage.world),
            fromeye: map,
            sun: axis(sun, 1.0, share),
            right: axis(sight.eye.right, 1.0 / sight.scale[0], 0.0),
            up: axis(sight.eye.up, 1.0 / sight.scale[1], 0.0),
            ahead: axis(sight.eye.forward, 1.0, sight.near),
            size: [frame.size[0] as f32, frame.size[1] as f32, sight.jitter[0], sight.jitter[1]],
            lenswas: [was_lens.scale[0], was_lens.scale[1], was_lens.near, was_lens.far],
        };
        const { assert!(size_of::<FrameData>() as u64 <= EXTRA_AT) };
        let walls = gpu::walls(stage.depth, post[1]);
        // SAFETY: as this function's; the turn's memory is free, as the card is done with its last frame.
        unsafe {
            let values = self.values[place].map;
            values.cast::<FrameData>().write_unaligned(data);
            values.add(EXTRA_AT as usize).cast::<Extra>().write_unaligned(extra);

            let (d, cmd) = (&self.device, frame.cmd);
            self.begin(cmd, t, &mut state.shadow_fresh);
            for point in [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE] {
                d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[self.sets[place]], &[]);
            }
            let (tint, deep) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH);
            for (from, to, aspect) in [
                (frame.color, t.color.image, tint),
                (frame.motion, t.motion.image, tint),
                (frame.depth, t.depth.image, deep),
                (frame.depth, t.seen.image, deep),
            ] {
                self.copy(cmd, from, to, aspect, t.size);
            }
            self.barrier(cmd);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.level_pipe);
            d.cmd_dispatch(cmd, 1, 1, 1);
            self.barrier(cmd);

            let figures = |streams: bool| {
                self.figures(cmd, &pose.draws, &was.draws, &lens, [turn, was_buffer], streams);
                for &(matrix, wall, tone) in &walls {
                    let push = Push { matrix, lens: [1.0, 1.0, 0.0, 0.0], misc: [tone, 0.0, wall, 0.0], was: matrix };
                    self.streams(cmd, None, streams);
                    self.push(cmd, &push);
                    d.cmd_draw_indexed(cmd, CUBE_INDICES.len() as u32, 1, self.cube.1, self.cube.0 as i32, 0);
                }
            };
            if share > 0.0 {
                self.pass(cmd, [SHADOW_SIZE; 2], &[], Some((&self.shadow, Some(1.0))), self.sun_pipe);
                figures(false);
                d.cmd_end_rendering(cmd);
                self.barrier(cmd);
                self.pass(cmd, t.size, &[&t.color], None, self.shade_pipe);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
                self.barrier(cmd);
            }
            self.pass(cmd, t.size, &[&t.color, &t.motion], Some((&t.depth, None)), self.stage_pipe);
            figures(true);
            d.cmd_end_rendering(cmd);
            self.barrier(cmd);
            for (from, to, aspect) in
                [(t.color.image, frame.color, tint), (t.motion.image, frame.motion, tint), (t.depth.image, frame.depth, deep)]
            {
                self.copy(cmd, from, to, aspect, t.size);
            }
            self.barrier(cmd);
            d.cmd_fill_buffer(cmd, self.done.buffer, 0, 4, number);
            self.barrier(cmd);
        }
        drop(was_pose);
        drop(pose);
        state.number = number;
        state.used[turn] = number;
        state.used[was_buffer] = number;
        state.last = Some((turn, *sight, *scenery));
        self.drawn.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Waits for the game's passes, and readies images used for the first time.
    unsafe fn begin(&self, cmd: vk::CommandBuffer, t: &mut Targets, shadow_fresh: &mut bool) {
        let mut news = Vec::new();
        if std::mem::take(&mut t.fresh) {
            let deep = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            news.extend([
                (t.color.image, vk::ImageAspectFlags::COLOR),
                (t.motion.image, vk::ImageAspectFlags::COLOR),
                (t.depth.image, deep),
                (t.seen.image, deep),
            ]);
        }
        if std::mem::take(shadow_fresh) {
            news.push((self.shadow.image, vk::ImageAspectFlags::DEPTH));
        }
        let news: Vec<_> = news
            .into_iter()
            .map(|(image, aspect_mask)| {
                vk::ImageMemoryBarrier::default()
                    .image(image)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask, level_count: 1, layer_count: 1, ..Default::default() })
            })
            .collect();
        self.wait(cmd, &news);
    }

    fn barrier(&self, cmd: vk::CommandBuffer) {
        self.wait(cmd, &[]);
    }

    fn wait(&self, cmd: vk::CommandBuffer, images: &[vk::ImageMemoryBarrier<'_>]) {
        let memory = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        let every = vk::PipelineStageFlags::ALL_COMMANDS;
        // SAFETY: only called while `cmd` is being recorded, outside a pass.
        unsafe {
            self.device.cmd_pipeline_barrier(cmd, every, every | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &memory, &[], images);
        }
    }

    unsafe fn copy(&self, cmd: vk::CommandBuffer, from: vk::Image, to: vk::Image, aspect_mask: vk::ImageAspectFlags, [width, height]: [u32; 2]) {
        let layer = vk::ImageSubresourceLayers { aspect_mask, layer_count: 1, ..Default::default() };
        let region = [vk::ImageCopy {
            src_subresource: layer,
            dst_subresource: layer,
            extent: vk::Extent3D { width, height, depth: 1 },
            ..Default::default()
        }];
        let general = vk::ImageLayout::GENERAL;
        unsafe { self.device.cmd_copy_image(cmd, from, general, to, general, &region) };
    }

    /// Begins a pass over what is there; a depth given with a value is cleared to it.
    unsafe fn pass(&self, cmd: vk::CommandBuffer, [width, height]: [u32; 2], colors: &[&Image], depth: Option<(&Image, Option<f32>)>, pipe: vk::Pipeline) {
        let onto = |image: &Image| {
            vk::RenderingAttachmentInfo::default()
                .image_view(image.view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let colors: Vec<_> = colors.iter().map(|i| onto(i)).collect();
        let depth = depth.map(|(image, clear)| match clear {
            Some(depth) => onto(image)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 } }),
            None => onto(image),
        });
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width, height } };
        let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
        if let Some(depth) = &depth {
            info = info.depth_attachment(depth);
        }
        unsafe {
            let d = &self.device;
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            let viewport = vk::Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 };
            d.cmd_set_viewport(cmd, 0, &[viewport]);
            d.cmd_set_scissor(cmd, 0, &[area]);
            d.cmd_bind_index_buffer(cmd, self.index.buffer, 0, vk::IndexType::UINT32);
        }
    }

    unsafe fn push(&self, cmd: vk::CommandBuffer, push: &Push) {
        let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        unsafe { self.device.cmd_push_constants(cmd, self.layout, all, 0, bytes(std::slice::from_ref(push))) };
    }

    /// Binds places now, places a frame ago and normals, or just the first: those of two turns' bent
    /// vertices, or of the unbent ones.
    unsafe fn streams(&self, cmd: vk::CommandBuffer, turns: Option<[usize; 2]>, all: bool) {
        let (from, at) = match turns {
            Some([now, was]) => ([now, was, now].map(|t| self.posed[t].buffer), [0, 0, (ROOM * 12) as u64]),
            None => ([self.still.buffer, self.still.buffer, self.still_normals.buffer], [0; 3]),
        };
        let n = if all { 3 } else { 1 };
        unsafe { self.device.cmd_bind_vertex_buffers(cmd, 0, &from[..n], &at[..n]) };
    }

    unsafe fn figures(&self, cmd: vk::CommandBuffer, draws: &[Draw], was: &[Draw], lens: &Lens, turns: [usize; 2], all: bool) {
        let mut bound = None;
        for (draw, was) in draws.iter().zip(was) {
            let (posed, first) = match draw.source {
                Source::Still(v) => (false, v),
                Source::Posed(v) => (true, v),
            };
            unsafe {
                if bound != Some(posed) {
                    bound = Some(posed);
                    self.streams(cmd, posed.then_some(turns), all);
                }
                let lens = [lens.scale[0], lens.scale[1], lens.near, lens.far];
                self.push(cmd, &Push { matrix: draw.matrix, lens, misc: [draw.tone, 0.0, 0.0, 0.0], was: was.matrix });
                self.device.cmd_draw_indexed(cmd, draw.indices, 1, draw.first_index, first as i32, 0);
            }
        }
    }
}

fn packed(p: [f32; 4]) -> [u8; 16] {
    std::array::from_fn(|i| p[i / 4].to_le_bytes()[i % 4])
}

/// The game's double-buffered view for the frame that is upscaled with `jitter`: `read` reads its
/// memory from its base on.
pub fn sight(read: impl Fn(usize, &mut [u8]) -> bool, jitter: [f32; 2], size: [u32; 2]) -> Option<Sight> {
    const VIEWS: usize = 0x0a94_bbb0;
    const VIEW_BYTES: usize = 0x730;
    const PROJECTION: usize = 0x3c0;
    const PLACE: usize = 0x400;
    const CAMERAS: usize = 0x0a94_d870;
    const CAMERA_BYTES: usize = 0xb0;
    let floats = |at: usize| {
        let mut raw = [0u8; 64];
        read(at, &mut raw).then(|| std::array::from_fn::<f32, 16, _>(|i| f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap())))
    };
    (0..2).find_map(|i| {
        let p = floats(VIEWS + i * VIEW_BYTES + PROJECTION)?;
        let own = [-p[8] * size[0] as f32 * 0.5, p[9] * size[1] as f32 * 0.5];
        if (0..2).any(|k| (own[k] - jitter[k]).abs() > 2e-3) || p[11] != -1.0 {
            return None;
        }
        let place = floats(VIEWS + i * VIEW_BYTES + PLACE)?;
        let c = floats(CAMERAS + i * CAMERA_BYTES)?;
        // Metres within a cell of the map, and which cell.
        let world = |p: &[f32]| unpack(&packed([p[0], p[1], p[2], p[3]]));
        let v = |k: usize| [c[k], c[k + 1], c[k + 2]];
        let (right, forward, up, at) = (v(0), v(4), v(8), world(&c[12..]));
        let straight = |a: V3, b: V3, want: f32| (dot(a, b) - want).abs() < 2e-3;
        let apart = sub(at, world(&place));
        let near = -p[14];
        let sound = straight(right, right, 1.0)
            && straight(up, up, 1.0)
            && straight(forward, forward, 1.0)
            && straight(right, up, 0.0)
            && straight(sub(cross(right, forward), up), UP, 0.0)
            && dot(apart, apart) < 1e-4
            && p[0] > 0.1
            && p[5] > 0.1
            && (0.001..5.0).contains(&near);
        sound.then_some(Sight { eye: Eye { at, right, up, forward, fov: 2.0 * (1.0 / p[5]).atan() }, scale: [p[0], p[5]], near, jitter })
    })
}

/// Toward the sun or the moon, whichever lights the game's world.
pub fn sun(read: impl Fn(usize, &mut [u8]) -> bool) -> Option<V3> {
    const LIGHT: usize = 0x084d_cea0;
    let mut raw = [0u8; 48];
    if !read(LIGHT, &mut raw) {
        return None;
    }
    let f: [f32; 12] = std::array::from_fn(|i| f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()));
    // The rows hold the light's own axes in their columns; it shines along the third.
    let along = [f[8], f[9], f[10]];
    let whole = (dot(along, along) - 1.0).abs() < 1e-2 && along[2] < -0.01;
    whole.then(|| unit(add([0.0; 3], along, -1.0)))
}
